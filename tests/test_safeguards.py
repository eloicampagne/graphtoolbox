"""What the package prevents, signals or leaves to the user, one test per statement of the table of safeguards.

A test named `..._is_not_detected` records a limit. Update the table when it fails.
"""
import copy
import functools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.nn import GATv2Conv, GCNConv, conv

from graphtoolbox.aggregation import Aggregation
from graphtoolbox.data import DataClass, GraphBuilder, GraphDataset
from graphtoolbox.data.preprocessing import time_steps
from graphtoolbox.evaluation import diebold_mariano
from graphtoolbox.models import AdditiveGraphModel, myGNN
from graphtoolbox.training import Trainer, set_device
from graphtoolbox.training.online import ReplayEngine
from graphtoolbox.utils.reproducibility import dataset_fingerprints, save_result, set_seed, stored_result

sys.path.insert(0, str(Path(__file__).parent))
from test_adapter_equivalence import N, NATIVE, ONES, OPERATORS, W, WEIGHT, graph  # noqa: E402

H, FEATURES = 24, ["wind"] + [f"demand_l{k}" for k in range(1, 25)]


@pytest.fixture(autouse=True)
def cpu():
    """Two trainings are equal bit for bit on CPU only."""
    set_device("cpu")


def table(change=None):
    """Hourly demand of three stations. `change=(start, factor)` multiplies the demand from a date on."""
    dates = pd.date_range("2020-01-01", "2020-03-31 23:00", freq="h")
    rng = np.random.default_rng(0)
    f = pd.concat([pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d %H:%M:%S"), "station": s, "wind": rng.normal(size=len(dates)),
        "demand": 100 * (i + 1) + 10 * np.sin(2 * np.pi * dates.hour / 24 + i) + rng.normal(size=len(dates))})
        for i, s in enumerate("abc")])
    if change:
        late = f.date >= change[0]
        f.loc[late, "demand"] = f.loc[late, "demand"] * change[1] + 50 * rng.normal(size=late.sum())
    return f


def splits(folder, frame=None, features=FEATURES, lags=(1, H), graph="full"):
    (folder / "graphs/full").mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "graphs/full/W.txt", np.array([[1, .9, .2], [.9, 1, .5], [.2, .5, 1]]))
    frame = table() if frame is None else frame
    data = DataClass(frame[frame.date < "2020-03-01"], frame[frame.date >= "2020-03-01"], folder_config=str(folder),
                     data_kwargs={"node_var": "station", "features_to_lag": {"demand": lags},
                                  "day_inf_train": "2020-01-02", "day_sup_train": "2020-02-01",
                                  "day_inf_val": "2020-02-01", "day_sup_val": "2020-03-01",
                                  "day_inf_test": "2020-03-01", "day_sup_test": "2020-04-01"})
    options = dict(dataset_kwargs={"features_base": list(features), "target_base": "demand", "adj_matrix": graph},
                   graph_folder=str(folder / "graphs"), out_channels=H)
    train = GraphDataset(data, "train", **options)
    fitted = dict(scalers_feat=train.scalers_feat, scalers_target=train.scalers_target)
    return data, options, train, GraphDataset(data, "val", **fitted, **options), GraphDataset(data, "test", **fitted, **options)


def fit(train, val, test, folder, **kwargs):
    set_seed(0)
    model = myGNN(train.num_node_features, 1, 8, H, conv_class=GCNConv)
    trainer = Trainer(model, train, val, test, 8, model_kwargs={"lr": 1e-2, "num_epochs": 2}, reconcile=False)
    trainer.train(force_training=True, saving_directory=str(folder), **kwargs)
    return [p.detach().clone() for p in model.parameters()]


# Scaling
def test_validation_and_test_need_the_training_scalers(tmp_path):
    data, options, train, val, test = splits(tmp_path)
    for period in ("val", "test"):
        with pytest.raises(AssertionError, match="scaler not set"):
            GraphDataset(data, period, **options)
    late = splits(tmp_path, table(("2020-02-01", 3)))[2]
    for node in train.nodes:                                    # later values do not enter the scalers
        assert np.array_equal(train.scalers_feat[node].data_max_, late.scalers_feat[node].data_max_)
        assert np.array_equal(train.scalers_target[node].data_max_, late.scalers_target[node].data_max_)


@pytest.mark.parametrize("compact", [False, True])
def test_feature_erased_by_the_scaling_of_each_node_warns(tmp_path, compact):
    frame = table()
    frame["is_b"] = (frame.station == "b").astype(float)        # tells the stations apart
    frame["flat"] = 1.0                                         # tells nothing: no warning
    data, options, *_ = splits(tmp_path, frame)
    options["dataset_kwargs"]["features_base"] = FEATURES + ["is_b", "flat"]
    with pytest.warns(UserWarning, match="different between nodes: is_b. ") as caught:
        train = GraphDataset(data, "train", compact=compact, **options)
    assert sum("different between nodes" in str(w.message) for w in caught) == 1
    assert all(float(train[i].x[:, len(FEATURES)].abs().max()) == 0 for i in range(len(train)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        options["dataset_kwargs"]["features_base"] = FEATURES + ["flat"]
        GraphDataset(data, "train", compact=compact, **options)


# Graph
def test_graph_in_another_node_order_is_refused(tmp_path):
    data, options, train, *_ = splits(tmp_path)
    names = tmp_path / "graphs/full/nodes.txt"
    names.write_text("a\nb\nc\n")
    same = GraphDataset(data, "train", **options)
    assert torch.equal(same.edge_weight, train.edge_weight) and torch.equal(same[0].x, train[0].x)
    names.write_text("a\nc\nb\n")
    with pytest.raises(ValueError, match="do not follow the nodes"):
        GraphDataset(data, "train", **options)


def test_graph_in_another_node_order_without_names_is_not_detected(tmp_path):
    data, options, *_ = splits(tmp_path)
    P = [0, 2, 1]
    W3 = np.loadtxt(tmp_path / "graphs/full/W.txt")
    np.savetxt(tmp_path / "graphs/full/W.txt", W3[P][:, P])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        GraphDataset(data, "train", **options)


# Information available at the forecast origin
def test_target_among_the_features_warns(tmp_path):
    with pytest.warns(UserWarning, match="Data-leakage"):
        splits(tmp_path, features=FEATURES + ["demand"])


@pytest.mark.parametrize("lag", [0, -3])
def test_lag_of_the_target_known_too_late_is_refused(tmp_path, lag):
    with pytest.raises(ValueError, match="not known at the forecast origin"):
        splits(tmp_path, features=FEATURES + [f"demand_l{lag}"], lags=(-3, H))


def test_future_values_under_another_name_are_not_detected(tmp_path):
    f = table()
    f["wind"] = f.groupby("station")["demand"].shift(-3).fillna(0)
    assert signalled(tmp_path, f) == []


def test_future_lag_of_a_covariate_is_accepted(tmp_path):
    data = splits(tmp_path)[0]
    kwargs = {**data.data_kwargs, "features_to_lag": {"demand": (1, H), "wind": (-(H - 1), -1)}}
    f = table()
    data = DataClass(f[f.date < "2020-03-01"], f[f.date >= "2020-03-01"], folder_config=str(tmp_path), data_kwargs=kwargs)
    GraphDataset(data, "train", dataset_kwargs={"features_base": FEATURES + ["wind_l-3"], "target_base": "demand",
                                                "adj_matrix": "full"}, graph_folder=str(tmp_path / "graphs"), out_channels=H)


# Regularity of the time steps
def signalled(folder, frame):
    """Which of the two checks (lags, windows) warn when the datasets are built."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        splits(folder, frame)
    text = " ".join(str(w.message) for w in seen)
    return [k for k, m in (("lags", "The lags are shifts in rows"), ("windows", "The windows of the")) if m in text]


def test_regular_steps_give_no_warning(tmp_path):
    assert signalled(tmp_path, table()) == []


def test_irregular_steps_are_signalled(tmp_path):
    f = table()
    hours = f.date.between("2020-03-05 03:00:00", "2020-03-05 05:00:00")
    day = f.date.between("2020-03-05", "2020-03-05 23:00:00")
    both = ["lags", "windows"]
    assert signalled(tmp_path, f[~hours]) == both                             # three hours missing everywhere
    assert signalled(tmp_path, f[~(hours & (f.station == "b"))]) == both      # at one station
    assert signalled(tmp_path, pd.concat([f, f[hours]])) == both              # repeated rows
    assert signalled(tmp_path, f[~day]) == ["lags"]                           # a whole day: no window is broken


@pytest.mark.parametrize("freq", ["30min", "D", "B", "MS"])
def test_calendar_frequencies_are_regular(freq):
    dates = pd.date_range("2020-01-01", periods=60, freq=freq).strftime("%Y-%m-%d %H:%M:%S")
    assert len(time_steps(dates)[1]) == 0
    if freq in ("30min", "D"):
        assert list(time_steps(dates.delete(20))[1]) == [20]


def test_unsorted_rows_without_lags_are_signalled(tmp_path):
    f = table().sample(frac=1, random_state=0)
    data = DataClass(f[f.date < "2020-03-01"], f[f.date >= "2020-03-01"], folder_config=str(tmp_path),
                     data_kwargs={**splits(tmp_path)[0].data_kwargs, "features_to_lag": None})
    with pytest.warns(UserWarning, match="not the dates of the split in order"):
        GraphDataset(data, "train", dataset_kwargs={"features_base": ["wind"], "target_base": "demand", "adj_matrix": "full"},
                     graph_folder=str(tmp_path / "graphs"), out_channels=H)


# Shared scalers
@pytest.mark.parametrize("compact", [False, True])
def test_from_splits_equals_the_manual_construction(tmp_path, compact):
    data, options, *_ = splits(tmp_path)
    options = {**options, "compact": compact}
    train = GraphDataset(data, "train", **options)
    fitted = dict(scalers_feat=train.scalers_feat, scalers_target=train.scalers_target)
    manual = [train] + [GraphDataset(data, p, **fitted, **options) for p in ("val", "test")]
    built = GraphDataset.from_splits(data, **options)
    for a, b in zip(manual, built):
        assert a.period == b.period and len(a) == len(b) and a.features == b.features
        for s, t in zip(a.pyg_data, b.pyg_data):
            assert s.keys() == t.keys() and all(torch.equal(s[k], t[k]) for k in s.keys())
    assert all(d.scalers_feat is built[0].scalers_feat and d.scalers_target is built[0].scalers_target for d in built)


# Graph
@pytest.mark.parametrize("algo", ["correlation", "dtw"])
def test_graph_builder_reads_the_training_split_only(tmp_path, algo):
    built = [GraphBuilder(*splits(tmp_path, f)[2:], reduce_method="target", folder_config=None).build_graph(algo).numpy()
         for f in (table(), table(("2020-02-01", 3)))]
    assert np.array_equal(*built)


def test_missing_graph_becomes_the_identity_with_a_warning(tmp_path):
    with pytest.warns(UserWarning, match="No graph file"):
        train = splits(tmp_path, graph="absent")[2]
    assert torch.equal(train.edge_index[0], train.edge_index[1])


# Edge weights
def test_edge_weights_change_the_forecast_only_when_they_are_read():
    x, ei = torch.randn(3, 5), torch.tensor([[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]])
    a, b = torch.ones(6), torch.arange(1., 7)

    def same(cls, **kwargs):
        set_seed(0)
        model = myGNN(5, 1, 8, H, conv_class=cls, **kwargs).eval()
        with torch.no_grad():
            return torch.equal(model(x, ei, edge_weight=a), model(x, ei, edge_weight=b))

    with pytest.warns(UserWarning, match="ignores the edge weights"):
        assert same(GATv2Conv, heads=2)                         # default: the weights change nothing
    assert not same(GATv2Conv, heads=2, edge_weight_as_attr=True)
    assert not same(GCNConv)


@pytest.mark.parametrize("name", OPERATORS)
def test_ignored_weights_warn_once(name):
    """A warning when the weights differ between edges and the operator does not read them, and only then."""
    x, _, ei, w = graph(0, .6)
    ei = torch.cat([ei, torch.arange(N).repeat(2, 1)], 1)       # self-loops, whose weight does not count
    loops = torch.full((N,), 2.)

    def count(weights, **kwargs):
        model = myGNN(W, 2, 16, 4, conv_class=getattr(conv, name), heads=2, **kwargs).eval()
        with warnings.catch_warnings(record=True) as seen, torch.no_grad():
            warnings.simplefilter("always")
            for _ in range(2):
                model(x, ei, edge_weight=weights)
        return sum("ignores the edge weights" in str(m.message) for m in seen)

    varied, constant = torch.cat([w, loops]), torch.cat([torch.ones_like(w), loops])
    inputs = NATIVE[name][1]
    assert count(varied) == (WEIGHT not in inputs)
    assert count(constant) == 0
    assert count(varied, edge_weight_as_attr=True) == (WEIGHT not in inputs and ONES not in inputs)


# Comparison of operators
def test_unknown_operator_option_is_refused():
    with pytest.raises(TypeError):
        myGNN(5, 1, 8, H, conv_class=GCNConv, conv_kwargs={"K": 3})


# Test period
def test_training_does_not_read_the_test_targets(tmp_path):
    runs = [fit(*splits(tmp_path, f)[2:], tmp_path / name)
            for name, f in (("a", table()), ("b", table(("2020-03-01", 3))))]
    assert all(torch.equal(p, q) for p, q in zip(*runs))


# Checkpoints
def reload(sets, **kwargs):
    set_seed(1)
    model = myGNN(sets[0].num_node_features, 1, 8, H, conv_class=GCNConv)
    trainer = Trainer(model, *sets, 8, model_kwargs={"lr": 1e-2, "num_epochs": 2}, reconcile=False)
    trainer.train(**kwargs)
    return trainer, [p.detach().clone() for p in model.parameters()]


def same(a, b):
    return all(torch.equal(p, q) for p, q in zip(a, b))


def other_graph(folder, sets):
    """The same data and graph name, one weight changed in the file."""
    W = np.loadtxt(folder / "graphs/full/W.txt")
    W[0, 1] = W[1, 0] = .8
    np.savetxt(folder / "graphs/full/W.txt", W)
    data, options = sets[:2]
    return GraphDataset.from_splits(data, **options)


def other_value(split_date):
    """The same table, one demand of one station changed."""
    f = table()
    f.loc[(f.station == "a") & (f.date == split_date), "demand"] += 1
    return f


@pytest.mark.parametrize("change", ["graph", "2020-01-15 07:00:00", "2020-02-15 07:00:00"])
def test_checkpoint_of_another_graph_or_other_data_is_refused(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    sets = splits(tmp_path)
    mine = str(tmp_path / "mine")
    first = reload(sets[2:], saving_directory=mine)[1]
    default = reload(sets[2:])[0].saving_directory
    assert same(reload(splits(tmp_path)[2:], saving_directory=mine)[1], first)         # rebuilt alike: loaded
    new = other_graph(tmp_path, sets) if change == "graph" else splits(tmp_path, other_value(change))[2:]
    word = "graph" if change == "graph" else "data"
    with pytest.raises(ValueError, match=f"other values of the {word}\\."):
        reload(new, saving_directory=mine)
    with pytest.warns(UserWarning, match="It is loaded"):
        assert same(reload(new, saving_directory=mine, allow_unverified=True)[1], first)
    with pytest.warns(UserWarning, match="It is not used"):                             # default folder: a folder of its own
        assert reload(new)[0].saving_directory != default


def test_new_test_period_keeps_the_checkpoint(tmp_path):
    first = reload(splits(tmp_path)[2:], saving_directory=str(tmp_path / "mine"))[1]
    new = splits(tmp_path, table(("2020-03-01", 3)))[2:]
    assert same(reload(new, saving_directory=str(tmp_path / "mine"))[1], first)


def test_checkpoint_without_fingerprints_is_refused(tmp_path):
    sets, mine = splits(tmp_path)[2:], tmp_path / "mine"
    first = reload(sets, saving_directory=str(mine))[1]
    record = tmp_path / "mine.json"
    settings = json.loads(record.read_text())
    del settings["fingerprints"]
    record.write_text(json.dumps(settings))
    for _ in range(2):                                          # settings without fingerprints, then no settings
        with pytest.raises(ValueError, match="does not record the fingerprints"):
            reload(sets, saving_directory=str(mine))
        with pytest.warns(UserWarning, match="It is loaded"):
            assert same(reload(sets, saving_directory=str(mine), allow_unverified=True)[1], first)
        record.unlink(missing_ok=True)


def test_other_environment_is_recorded_and_signalled(tmp_path):
    sets, mine = splits(tmp_path)[2:], str(tmp_path / "mine")
    first = reload(sets, saving_directory=mine)[1]
    record = json.loads((tmp_path / "mine.json").read_text())["environment"]
    assert set(record) == {"python", "torch", "torch_geometric", "numpy", "graphtoolbox", "device", "threads"}
    assert None not in (record["torch_geometric"], record["device"])
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(n + 1)
        with pytest.warns(UserWarning, match=f"threads: {n} -> {n + 1}"):
            assert same(reload(sets, saving_directory=mine)[1], first)
    finally:
        torch.set_num_threads(n)


def gatv2(sets, folder=None, seed=1, **kwargs):
    set_seed(seed)
    model = myGNN(sets[0].num_node_features, 1, 8, H, conv_class=GATv2Conv, heads=2, **kwargs)
    trainer = Trainer(model, *sets, 8, model_kwargs={"lr": 1e-2, "num_epochs": 2}, reconcile=False)
    return trainer, trainer.train(saving_directory=folder)[0] if folder else trainer.train()[0]


def test_weights_given_as_attributes_are_a_setting(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sets = splits(tmp_path)[2:]
    a, without = gatv2(sets)
    b, with_weights = gatv2(sets, edge_weight_as_attr=True)
    assert a.saving_directory != b.saving_directory and not torch.equal(without, with_weights)
    for option, first in ((False, without), (True, with_weights)):
        capsys.readouterr()
        assert torch.equal(gatv2(sets, edge_weight_as_attr=option)[1], first)
        assert "Loading pretrained" in capsys.readouterr().out
    gatv2(sets, str(tmp_path / "mine"))
    with pytest.warns(UserWarning, match="other settings \\(model_config\\)"):
        gatv2(sets, str(tmp_path / "mine"), edge_weight_as_attr=True)


@pytest.mark.parametrize("seeding", [set_seed, torch.manual_seed])
def test_another_seed_trains_another_model(tmp_path, monkeypatch, capsys, seeding):
    monkeypatch.chdir(tmp_path)
    sets = splits(tmp_path)[2:]

    def run(seed):
        seeding(seed)
        model = myGNN(sets[0].num_node_features, 1, 8, H, conv_class=GCNConv)
        out = Trainer(model, *sets, 8, model_kwargs={"lr": 1e-2, "num_epochs": 2}, reconcile=False).train()[0]
        return out, "Training model" in capsys.readouterr().out
    first = [run(s) for s in (0, 1, 2)]
    assert all(trained for _, trained in first)
    assert not any(torch.equal(first[i][0], first[j][0]) for i, j in ((0, 1), (0, 2), (1, 2)))
    again = [run(s) for s in (0, 1, 2)]
    assert not any(trained for _, trained in again) and all(torch.equal(a[0], b[0]) for a, b in zip(first, again))


def test_cost_is_measured_and_stored(tmp_path):
    sets, mine = splits(tmp_path)[2:], str(tmp_path / "mine")
    trainer, _ = reload(sets, saving_directory=mine)
    cost = trainer.cost
    assert json.loads((tmp_path / "mine.json").read_text())["cost"] == cost
    assert cost["parameters"] == sum(p.numel() for p in trainer.model.parameters()) and cost["epochs"] == 2
    assert cost["seconds_per_epoch"] == cost["training_seconds"] / 2 and min(cost.values()) > 0
    again = reload(sets, saving_directory=mine)[0].cost
    assert {**again, "inference_ms": 0} == {**cost, "inference_ms": 0}


def test_every_model_records_its_arguments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data, options, *_ = splits(tmp_path)
    groups = {"w": ["wind"], "past": FEATURES[1:]}
    sets = GraphDataset.from_splits(data, **{**options, "dataset_kwargs": {**options["dataset_kwargs"], "feature_groups": groups}})

    def folder(optimizer=None, **kwargs):
        set_seed(0)
        model = AdditiveGraphModel(sets[0].feature_group_dims, 1, 8, H, **kwargs)
        trainer = Trainer(model, *sets, 8, model_kwargs={"lr": 1e-2, "num_epochs": 1}, reconcile=False)
        trainer.train(**({"optimizer": optimizer(model.parameters(), lr=1e-2)} if optimizer else {}))
        return trainer.saving_directory
    appnp = dict(conv_class=conv.APPNP)
    seen = [folder(**appnp, conv_kwargs={"alpha": a}) for a in (.1, .5)]
    seen += [folder(functools.partial(torch.optim.Adam, weight_decay=d), **appnp, conv_kwargs={"alpha": .1}) for d in (.1, .2)]
    assert len(set(seen)) == 4
    assert folder(**appnp, conv_kwargs={"alpha": .5}) == seen[1]


class Interrupted(Exception):
    pass


@pytest.mark.parametrize("explicit", [True, False])
def test_interrupted_training_is_not_reloaded(tmp_path, monkeypatch, explicit):
    monkeypatch.chdir(tmp_path)
    sets = splits(tmp_path)[2:]
    where = {"saving_directory": str(tmp_path / "mine")} if explicit else {}
    first, _ = reload(sets, **where)
    run, calls = Trainer._run_epoch, []

    def stop(self, *args, **kwargs):                             # after the weights of the first epoch are written
        calls.append(1)
        if len(calls) == 3:
            raise Interrupted
        return run(self, *args, **kwargs)
    monkeypatch.setattr(Trainer, "_run_epoch", stop)
    with pytest.raises(Interrupted):
        reload(sets, force_training=True, **where)
    folder = Path(first.saving_directory)
    assert list(folder.glob("*.params")) and not folder.with_name(folder.name + ".json").exists()
    monkeypatch.setattr(Trainer, "_run_epoch", run)
    if explicit:
        with pytest.raises(ValueError, match="interrupted"):
            reload(sets, **where)
        return
    with pytest.warns(UserWarning, match="It is not used"):
        own = Path(reload(sets)[0].saving_directory)
    own.with_name(own.name + ".json").unlink()                   # the folder of its own is interrupted in turn
    epochs = []
    monkeypatch.setattr(Trainer, "_run_epoch", lambda self, o, mode, *a, **k: epochs.append(mode) or run(self, o, mode, *a, **k))
    assert Path(reload(sets)[0].saving_directory).name == own.name
    assert "train" in epochs


def test_fingerprint_reads_the_date_of_a_graph_change(tmp_path):
    train = splits(tmp_path)[2]
    A, B = (train.edge_index, torch.ones(train.edge_index.shape[1])), (train.edge_index, torch.zeros(train.edge_index.shape[1]))

    def of(graphs):
        samples = [copy.copy(train[i]) for i in range(len(graphs))]
        for s, (ei, w) in zip(samples, graphs):
            s.edge_index, s.edge_weight = ei.clone(), w.clone()
        return dataset_fingerprints(samples)["graph"]
    assert len({of(g) for g in ([A, A, B], [A, B, B], [A, B, A], [A, A, A])}) == 4
    assert of([A, A, B]) == of([A, A, B])


# Samples of a batch
def spy(monkeypatch, name):
    """Record the graph of each node and the number of nodes that a neighbour search receives."""
    cls, seen = getattr(conv, name), []
    forward = cls.forward

    def wrapped(self, x, batch=None):
        seen.append((len(x), None if batch is None else batch.tolist()))
        return forward(self, x, batch)
    monkeypatch.setattr(cls, "forward", wrapped)
    return cls, seen


@pytest.mark.parametrize("name", ["DynamicEdgeConv", "GravNetConv"])
def test_neighbour_search_stays_inside_a_sample(tmp_path, monkeypatch, name):
    pytest.importorskip("torch_cluster")
    train, val, test = splits(tmp_path)[2:]
    cls, seen = spy(monkeypatch, name)
    set_seed(0)
    model = myGNN(train.num_node_features, 1, 8, H, conv_class=cls)
    trainer = Trainer(model, train, val, test, 8, model_kwargs={"lr": 1e-2, "num_epochs": 1}, reconcile=False)
    trainer.train(force_training=True, saving_directory=str(tmp_path / "w"))
    one, many = (torch.as_tensor(trainer.predict(test, batch_size=b)) for b in (1, 16))
    assert torch.allclose(one, many, atol=1e-4)
    samples = [train[i] for i in range(len(train))]
    engine = ReplayEngine(model, samples, 3, batch_size=16, replay_steps=1)
    engine.update()
    alone = np.concatenate([engine.predict([s]) for s in samples[:5]])
    assert np.allclose(engine.predict(samples[:5]), alone, atol=1e-5)
    assert max(n for n, _ in seen) > 3
    assert all(b == [i // 3 for i in range(n)] for n, b in seen)


@pytest.mark.parametrize("name", ["DynamicEdgeConv", "GravNetConv"])
def test_neighbour_search_stays_inside_a_feature_group(monkeypatch, name):
    pytest.importorskip("torch_cluster")
    cls, seen = spy(monkeypatch, name)
    torch.manual_seed(0)
    model = AdditiveGraphModel({"a": 2, "b": 3}, num_layers=1, hidden_channels=8, out_channels=2, conv_class=cls).eval()
    x, ei = torch.randn(6, 5), torch.tensor([[0, 1, 3, 4], [1, 2, 4, 5]])
    both = model(x, ei, batch=torch.tensor([0, 0, 0, 1, 1, 1]))
    assert seen[-1] == (12, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    alone = torch.cat([model(x[i:i + 3], ei[:, :2]) for i in (0, 3)])
    assert torch.allclose(both, alone, atol=1e-5)


# Stored forecasts
def test_stored_result_is_reused_only_with_its_key(tmp_path):
    path, key = tmp_path / "GCNConv__dtw__s0.pt", {"graph": "a", "seed": 0, "conv": GCNConv}
    assert not stored_result(path, key)
    save_result(path, torch.arange(3), key)
    assert stored_result(path, key) and torch.equal(torch.load(path), torch.arange(3))
    with pytest.raises(ValueError, match="graph"):
        stored_result(path, {**key, "graph": "b"})
    path.with_name(path.name + ".json").unlink()
    with pytest.raises(ValueError, match="no record"):
        stored_result(path, key)


# Online aggregation
def test_aggregation_uses_past_blocks_only_if_the_block_is_given():
    rng = np.random.default_rng(0)
    y = rng.normal(size=10 * H)
    X = y[:, None] + rng.normal(size=(10 * H, 3)) * [.5, 1, 2]
    later = y.copy()
    later[5 * H:] += 10                                         # block 5 is observed after its forecast
    w = [Aggregation("MLpol").run(X, t, block_size=H).weights_[:6 * H] for t in (y, later)]
    assert np.array_equal(*w)
    w = [Aggregation("MLpol").run(X, t).weights_[:6 * H] for t in (y, later)]
    assert not np.allclose(*w)                                  # the default, block_size=1, is not signalled


# Significance
def test_default_test_ignores_serial_correlation():
    rng = np.random.default_rng(0)
    e = np.repeat(rng.normal(size=60), H)                       # errors constant within a day
    y = np.zeros(60 * H)
    p1, pH = (diebold_mariano(1 + .3 * e, 1.02 + 0 * e, y, h=h).pvalue for h in (1, H))
    assert p1 < pH
