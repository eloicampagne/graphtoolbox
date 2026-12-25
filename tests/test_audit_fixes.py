"""One regression test per defect found in the December 2026 audit."""
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (APPNP, ChebConv, GATConv, GatedGraphConv, GCNConv, SAGEConv, TAGConv,
                                TransformerConv)

from graphtoolbox.aggregation import Aggregation
from graphtoolbox.data import DataClass, GraphDataset, extract_dummies
from graphtoolbox.data.builder import GraphBuilder
from graphtoolbox.data.preprocessing import dummy_categories
from graphtoolbox.evaluation.significance import model_confidence_set
from graphtoolbox.models import AdditiveGraphModel, lag_sequence_indices, myGNN
from graphtoolbox.training import RollingTrainer, Trainer, set_device
from graphtoolbox.utils.helper_functions import build_adjacency_matrix, load_kwargs, update_config

H, NODES = 4, list("ABC")
LAGS = [f"load_l{i}" for i in range(1, H + 1)]


def _frame(start, days, seed, cats=3):
    rng, d = np.random.default_rng(seed), pd.date_range(start, periods=H * days, freq=f"{24 // H}h")
    return pd.concat([pd.DataFrame({
        "date": d.strftime("%Y-%m-%d %H:%M:%S"), "node": n, "z": rng.normal(size=len(d)),
        "cat": d.dayofweek % cats, "a": rng.normal(size=len(d)),
        "load": 10 * (i + 1) + np.sin(np.arange(len(d))) + rng.normal(size=len(d)),
    }) for i, n in enumerate(NODES)])


DATA = {"node_var": "node", "features_to_lag": {"load": (1, H)}, "dummies": ["cat"],
        "day_inf_train": "2020-01-02", "day_sup_train": "2020-02-10", "day_inf_val": "2020-02-10",
        "day_sup_val": "2020-03-01", "day_inf_test": "2020-03-01", "day_sup_test": "2020-03-13"}


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    set_device("cpu")

    def build(data_kwargs=None, **dataset_kwargs):
        data = DataClass(_frame("2020-01-01", 60, 0), _frame("2020-03-01", 13, 1), ".",
                         data_kwargs=data_kwargs or DATA)
        dk = {"features_base": ["z", "cat", "a"] + LAGS, "target_base": "load", "adj_matrix": "none",
              **dataset_kwargs}
        train = GraphDataset(data, "train", dataset_kwargs=dk, out_channels=H)
        return (train, *(GraphDataset(data, p, dataset_kwargs=dk, out_channels=H, scalers_feat=train.scalers_feat,
                                      scalers_target=train.scalers_target) for p in ("val", "test")))
    return build


def _model(ds, seed=0, **kw):
    torch.manual_seed(seed)
    return myGNN(in_channels=ds.num_node_features, num_layers=1, hidden_channels=8, out_channels=H,
                 **{"conv_class": GCNConv, **kw})


def _trainer(sets, model, lr=1e-2, epochs=2, **kw):
    return Trainer(model, *sets, batch_size=8, model_kwargs={"lr": lr, "num_epochs": epochs},
                   **{"reconcile": False, **kw})


# ------------------------------------------------------------------ convolutions
@pytest.mark.parametrize("cls,kw,read", [
    (APPNP, {"K": 9, "alpha": .5}, lambda c: (c.K, c.alpha) == (9, .5)),
    (ChebConv, {"K": 5}, lambda c: len(c.lins) == 5),
    (ChebConv, {"K": 1, "add_self_loops": False}, lambda c: len(c.lins) == 1),
    (TAGConv, {"K": 5}, lambda c: c.K == 5),
    (GatedGraphConv, {"num_layers": 5}, lambda c: c.num_layers == 5),
    (SAGEConv, {"aggr": "max", "project": True}, lambda c: c.aggr == "max" and c.project),
    (GCNConv, {"improved": True}, lambda c: c.improved),
    (GATConv, {"heads": 4, "dropout": .5}, lambda c: (c.heads, c.dropout) == (4, .5)),
    (TransformerConv, {"heads": 4, "add_self_loops": False}, lambda c: c.heads == 4),
    (GATConv, {"heads": 2, "concat": False}, lambda c: not c.concat),
])
def test_conv_kwargs_reach_the_convolution(cls, kw, read):
    model = myGNN(5, 2, 16, 4, conv_class=cls, conv_kwargs=kw).eval()
    assert all(read(layer.conv.conv) for layer in model.layers)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    assert model(torch.randn(4, 5), edges, edge_weight=torch.rand(4)).shape == (4, 4)


def test_conv_defaults_are_unchanged():
    conv = lambda c: myGNN(5, 1, 16, 4, conv_class=c).layers[0].conv.conv
    assert (conv(APPNP).K, conv(APPNP).alpha) == (4, .9)
    assert len(conv(ChebConv).lins) == 3 and conv(GatedGraphConv).num_layers == 2 and conv(GATConv).heads == 1


@pytest.mark.parametrize("cls,kw", [(GCNConv, {"K": 3}), (SAGEConv, {"agrr": "max"}), (GCNConv, {"heads": 2}),
                                    (SAGEConv, {"add_self_loops": True}), (GCNConv, {"out_channels": 3})])
def test_unknown_conv_kwargs_raise(cls, kw):
    with pytest.raises(TypeError):
        myGNN(5, 1, 16, 4, conv_class=cls, conv_kwargs=kw)


def test_contradictory_heads_raise():
    with pytest.raises(ValueError):
        myGNN(5, 1, 16, 4, conv_class=GATConv, heads=2, conv_kwargs={"heads": 4})


# ------------------------------------------------------------------ additive model
def test_additive_attention_path_gives_the_same_forecast():
    model = AdditiveGraphModel({"a": 2, "b": 3, "c": 4}, 1, 8, 2, conv_class=GATConv, conv_kwargs={"heads": 4}).eval()
    x, edges = torch.randn(3, 9), torch.tensor([[0, 1, 2], [1, 2, 0]])
    assert torch.allclose(model(x, edges), model(x, edges, return_attention=True)[0], atol=1e-5)
    assert model.gnn_branch.layers[0].conv.conv.heads == 4


def test_feature_groups_read_their_own_columns(make):
    groups = {"lags": LAGS, "cov": ["z", "a"], "cal": ["cat"]}
    train, *_ = make(feature_groups=groups)
    model = AdditiveGraphModel(train.feature_group_dims, 1, 8, H)
    read = {g: train.features[s] for g, s in model.group_index_map.items()}
    assert read == {"lags": LAGS, "cov": ["z", "a"], "cal": ["cat_1", "cat_2"]}
    plain, *_ = make()
    j, k = train.features.index("a"), plain.features.index("a")
    assert torch.equal(train[3].x[:, j], plain[3].x[:, k])


# ------------------------------------------------------------------ trainer
@pytest.mark.parametrize("batch_size", [2, 5, 64])
def test_predict_does_not_depend_on_the_batch_size(make, batch_size):
    sets = make()
    trainer = _trainer(sets, _model(sets[0]))
    loss, pred, target = trainer._predict(DataLoader(sets[2], batch_size=1))
    loss_b, pred_b, target_b = trainer._predict(DataLoader(sets[2], batch_size=batch_size))
    assert torch.allclose(pred, pred_b, atol=1e-4) and torch.equal(target, target_b)
    assert loss == pytest.approx(loss_b, rel=1e-5)


def test_group_outputs_do_not_depend_on_the_batch_size(make):
    sets = make(feature_groups={"lags": LAGS, "cov": ["z", "a"], "cal": ["cat"]})
    trainer = _trainer(sets, AdditiveGraphModel(sets[0].feature_group_dims, 1, 8, H), return_group_outputs=True)
    trainer._predict(DataLoader(sets[2], batch_size=1))
    one = trainer.group_outputs_test
    _, pred, _ = trainer._predict(DataLoader(sets[2], batch_size=5))
    assert all(torch.allclose(one[g], trainer.group_outputs_test[g], atol=1e-4) for g in one)
    total = sum(trainer.group_outputs_test.values()) + trainer.group_intercept_test[:, None]
    assert torch.allclose(total, pred, atol=1e-3)


def test_checkpoint_of_other_settings_is_neither_loaded_nor_overwritten(make, capsys):
    sets = make()
    run = lambda **kw: (_trainer(sets, _model(sets[0]), **kw).train()[0], "Training model" in capsys.readouterr().out)
    first, trained = run(lr=1e-3)
    assert trained
    other, trained = run(lr=1e-1)
    assert trained and not torch.equal(first, other)
    for lr, expected in ((1e-3, first), (1e-1, other)):
        pred, trained = run(lr=lr)
        assert not trained and torch.equal(pred, expected)
    assert run(lr=1e-3, seed=3)[1] and run(lr=1e-3, lam_national=.1)[1]


def test_unrecorded_checkpoint(make, tmp_path, capsys):
    sets = make()
    trainer = _trainer(sets, _model(sets[0]))
    first = trainer.train()[0]
    next(tmp_path.glob("checkpoints/*/*.json")).unlink()        # as written up to 0.3.4
    capsys.readouterr()
    again = _trainer(sets, _model(sets[0], 5))
    with pytest.warns(UserWarning, match="does not record"):
        assert not torch.equal(again.train()[0], first)
    assert "Training model" in capsys.readouterr().out and again.saving_directory != trainer.saving_directory
    with pytest.warns(UserWarning, match="It is loaded"):
        assert torch.equal(_trainer(sets, _model(sets[0], 5)).train(allow_unverified=True)[0], first)


def test_user_folder_keeps_its_other_files_and_warns(make, tmp_path):
    sets, mine = make(), tmp_path / "mine"
    mine.mkdir()
    (mine / "notes.txt").write_text("keep")
    _trainer(sets, _model(sets[0])).train(saving_directory=str(mine), force_training=True)
    assert (mine / "notes.txt").read_text() == "keep"
    with pytest.warns(UserWarning, match="lr"):
        _trainer(sets, _model(sets[0]), lr=1e-4).train(saving_directory=str(mine))


@pytest.mark.parametrize("window,step", [(8, 8), (8, 4)])
def test_rolling_retrain_updates_every_window_without_leakage(make, monkeypatch, window, step):
    train, val, test = make()
    weights, overlaps, sizes, original = [], [], [], Trainer.train

    def spy(self, **kw):
        out = original(self, **kw)
        weights.append(torch.cat([p.detach().flatten().clone() for p in self.model.parameters()]))
        overlaps.append(set(self.dataset_train.dataframe.date) & set(self.dataset_test.dataframe.date))
        sizes.append((len(self.dataset_train.dataframe), self.dataset_train.dataframe.duplicated(["date", "node"]).any()))
        return out
    monkeypatch.setattr(Trainer, "train", spy)
    RollingTrainer(train, val, test, myGNN,
                   dict(in_channels=train.num_node_features, num_layers=1, hidden_channels=8, out_channels=H,
                        conv_class=GCNConv), window, step, reconcile=False, num_epochs_initial=2,
                   num_epochs_update=2, trainer_kwargs={"seed": 0, "lr": 1e-2}).run()
    assert len(weights) > 3
    assert not any(torch.equal(a, b) for a, b in zip(weights, weights[1:]))
    assert not any(overlaps) and not any(dup for _, dup in sizes)
    n0 = sizes[0][0]
    assert [n for n, _ in sizes] == [n0 + k * step * len(NODES) for k in range(len(sizes))]


@pytest.mark.parametrize("covariance", ["diag", "shrink"])
def test_mint_covariance_ignores_missing_targets(make, covariance):
    sets = make()
    trainer = _trainer(sets, _model(sets[0]), reconcile=True, top_level_model=None, reconcile_covariance=covariance)
    full = trainer._compute_validation_error_covariance()
    for g in sets[1].pyg_data[:3]:                  # three days without the load of node 0
        g.mask_y[0] = 0
        g.y[0] = 0
    masked = trainer._compute_validation_error_covariance()
    assert torch.isfinite(masked).all()
    assert masked[0, 0] < 2 * full[0, 0]            # counting them as zeros multiplies it


# ------------------------------------------------------------------ data
def test_dummies_have_the_columns_of_the_reference_split():
    ref = pd.DataFrame({"d": [0, 1, 2]})
    cats = dummy_categories(ref, ["d"])
    assert list(extract_dummies(ref, ["d"], categories=cats)) == list(extract_dummies(ref, ["d"]))
    part = extract_dummies(pd.DataFrame({"d": [1., 2.]}), ["d"], categories=cats)
    assert list(part) == ["d_1", "d_2"] and part.to_numpy().tolist() == [[1, 0], [0, 1]]
    with pytest.warns(UserWarning, match="absent"):
        assert extract_dummies(pd.DataFrame({"d": [7]}), ["d"], categories=cats).to_numpy().tolist() == [[0, 0]]


def test_dataset_without_dummies(make):
    train, *_ = make(data_kwargs={k: v for k, v in DATA.items() if k != "dummies"}, features_base=["z", "a"])
    assert train.features == ["z", "a"]


# ------------------------------------------------------------------ graphs
def test_graph_builder_target_series(make):
    train, val, test = make()
    builder = GraphBuilder(train, val, test, reduce_method="target", folder_config=None)
    series = builder.reduce_signal()
    assert series.shape == (len(NODES), len(train) * H)
    frame = train.dataframe
    load = frame[frame.node == "B"].load.to_numpy(dtype=float)
    assert np.allclose(series[1], (load - load.mean()) / load.std())
    assert all(torch.isfinite(builder.build_graph(a)).all() for a in ("correlation", "precision", "dtw"))


def test_precision_weights_grow_with_the_partial_correlation(make):
    builder = GraphBuilder(*make(), folder_config=None)
    P = np.eye(4) * 2
    P[0, 1] = P[1, 0] = -1.6                        # partial correlation +0.8
    P[2, 3] = P[3, 2] = 1.6                         # partial correlation -0.8
    noise = np.random.default_rng(0).normal(size=(4, 20000))
    builder.reduce_signal = lambda **k: np.einsum("ij,jt->it", np.linalg.cholesky(np.linalg.inv(P)), noise)
    W = builder.build_graph("precision").numpy()
    assert np.allclose(W, W.T) and W[0, 1] > W[0, 2] > W[2, 3] and np.allclose(np.diag(W), 1)


def test_residual_iteration_runs_and_restores_the_graph(make):
    train, val, test = make()
    builder = GraphBuilder(train, val, test, reduce_method="resiter", folder_config=None)
    with pytest.raises(ValueError, match="df_pos"):
        builder.build_graph("correlation")
    builder.df_pos = pd.DataFrame({"LONGITUDE": [2.3, 4.8, 5.4], "LATITUDE": [48.9, 45.8, 43.3]})
    before = train[0].edge_index.clone()
    W = builder.build_graph("correlation", k_max=2, num_epochs=1, hidden_channels=8, num_layers=1)
    assert W.shape == (3, 3) and torch.isfinite(W).all() and torch.equal(train[0].edge_index, before)


# ------------------------------------------------------------------ the rest
@pytest.mark.parametrize("model", ["EWA", "BOA", "MLpol"])
@pytest.mark.parametrize("block", [1, 48])
def test_aggregation_never_reads_the_future(model, block):
    rng = np.random.default_rng(0)
    y = rng.normal(size=480) + 10
    X = np.column_stack([y + rng.normal(size=480) * s for s in (.3, 1, 2)])
    late = y.copy()
    late[240:] += 5
    a, b = Aggregation(model=model).run(X, y, block), Aggregation(model=model).run(X, late, block)
    assert np.array_equal(a.prediction_[:240], b.prediction_[:240])
    assert np.allclose(a.prediction_, (a.weights_ * X).sum(1)) and np.allclose(a.weights_.sum(1), 1)
    assert np.mean((a.prediction_[240:] - y[240:]) ** 2) < np.mean((X.mean(1)[240:] - y[240:]) ** 2)


def test_model_confidence_set_gives_every_pvalue():
    rng = np.random.default_rng(0)
    preds = {f"m{i}": rng.normal(size=960) * s for i, s in enumerate((1, 1.01, 1.02, 3))}
    res = model_confidence_set(preds, np.zeros(960), n_boot=300)
    assert res.eliminated_order == ["m3"] and (res.pvalues == 1).sum() == 1
    assert set(res.included) == {k for k, p in res.pvalues.items() if p >= res.alpha}


def test_config_is_read_from_its_own_folder(tmp_path):
    for name, v in (("a", 1), ("b", 2)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.py").write_text(f"kw = {{\n    'v': {v},\n}}\n")
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert (load_kwargs(a, "kw"), load_kwargs(b, "kw")) == ({"v": 1}, {"v": 2})
    update_config(a, "kw", {"v": 3})
    assert load_kwargs(a, "kw") == {"v": 3} and load_kwargs(b, "kw") == {"v": 2}


def test_lags_of_load_exclude_netload():
    assert lag_sequence_indices(["load_l1", "load_l2", "netload_l1", "t"], "load") == ([1, 0], [2, 3])


def test_adjacency_with_isolated_nodes():
    assert build_adjacency_matrix(torch.tensor([[0, 2], [2, 0]]), torch.ones(2)).shape == (3, 3)
    assert build_adjacency_matrix(torch.tensor([[0, 1], [1, 0]]), torch.ones(2), num_nodes=4).shape == (4, 4)


def test_edge_explanations_use_the_edge_weights():
    from graphtoolbox.interpretability.diagnostics import RegressionExplanationWrapper
    model = myGNN(5, 1, 8, 2, conv_class=GCNConv).eval()
    x, edges, w = torch.randn(3, 5), torch.tensor([[0, 1, 2], [1, 2, 0]]), torch.tensor([.1, 2., 1.])
    assert torch.equal(RegressionExplanationWrapper(model)(x, edges, edge_weight=w), model(x, edges, edge_weight=w))


def test_optimizer_does_not_send_lr_to_the_convolution(make):
    import optuna
    from graphtoolbox.optim import Optimizer
    train, val, _ = make()
    trial = optuna.trial.FixedTrial({"num_layers": 1, "hidden_channels": 8, "lr": 1e-3, "K": 7, "alpha": .6})
    opt = Optimizer(myGNN, train, val, out_channels=H, conv_class=APPNP, optim_kwargs={
        "num_layers": (1, 2), "hidden_channels": (8, 16), "lr": (1e-4, 1e-2), "K": (1, 10), "alpha": (.5, 1.)})
    conv = opt._define_model(trial).layers[0].conv.conv
    assert (conv.K, conv.alpha, opt.lr) == (7, .6, 1e-3)
    with pytest.warns(UserWarning, match="batch_size"):
        assert Optimizer(myGNN, train, val, out_channels=H, optim_kwargs={"batch_size": (256, 512)}).lr == 1e-3
