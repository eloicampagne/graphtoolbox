"""The example given to coding agents in llms.txt must run as written."""
import re
from pathlib import Path

import numpy as np


TEXT = (Path(__file__).parents[1] / "llms.txt").read_text()
BLOCKS = re.findall(r"```python\n(.*?)```", TEXT, re.S)


def test_every_block_runs_in_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ns = {}
    for k, block in enumerate(BLOCKS):
        exec(compile(block, f"llms.txt, block {k + 1}", "exec"), ns)
    T, H = 30 * 24, 24
    assert ns["pred"].shape == ns["target"].shape == (3, T)
    assert ns["val_pred"].shape == ns["val"].Y_node.shape
    # The dates of `out` are those of the forecasts: the target read back by date is the one returned by train().
    truth = ns["frame"].merge(ns["out"], on=["date", "station"]).sort_values(["station", "date"])
    assert len(truth) == 3 * T
    np.testing.assert_allclose(truth["demand"].to_numpy().reshape(3, -1), ns["target"].numpy(), rtol=1e-5)
    # Aggregation: weights constant within a block, first block uniform.
    w = ns["weights"].reshape(-1, H, 3)
    assert np.ptp(w, axis=1).max() == 0 and np.allclose(w[0], 1 / 3) and not np.allclose(w[-1], 1 / 3)
    # Significance: sign convention, tables.
    gap = np.mean((ns["total"]["MLpol"] - ns["y"]) ** 2) - np.mean((ns["total"]["GCN"] - ns["y"]) ** 2)
    assert np.isclose(ns["dm"].mean_loss_diff, gap) and ns["dm"].better == ("MLpol" if gap < 0 else "GCN")
    assert {"statistic", "pvalue_adjusted"} <= set(ns["pairs"]) and len(ns["intervals"]) == 4 and ns["mcs"].included
    # Interpretability.
    assert ns["alpha"].shape == (30, 2, ns["edges"].shape[1]) and ns["influence"].shape == (30, 3, 3)
    assert set(ns["contributions"]) == set(ns["groups"])
    assert all(c.shape == (3, T) for c in ns["contributions"].values())
    assert ns["ale"]["group"] == "weather" and ns["ale"]["ale"].shape == (H, len(ns["ale"]["edges"]))
    # Graph, search, rolling.
    assert ns["W"].shape == (3, 3) and "num_layers" in ns["best"] and "adj_matrix" in ns["best"]
    assert sum(r["preds"].shape[1] for r in ns["windows"]) == T


def test_rules(tmp_path, monkeypatch):
    """Statements of the section on rules: lag names, lag orientation, first-step features."""
    code = BLOCKS[0].split("set_seed(0)")[0].replace('"features_to_lag": {', '"features_to_lag": {"wind": (-(H - 1), -1), ')
    monkeypatch.chdir(tmp_path)
    ns = {}
    exec(compile(code, "llms.txt", "exec"), ns)
    df = ns["data"].df_test
    a = df[df.station == "a"].reset_index(drop=True)
    assert a["wind_l-23"][0] == a["wind"][23] and a["wind_l-1"][0] == a["wind"][1]
    assert a["demand_l1"][1] == a["demand"][0]
    last = ns["frame"][(ns["frame"].station == "a") & (ns["frame"].date < "2020-04-01")]["demand"].iloc[-1]
    assert np.isclose(a["demand_l1"][0], last)
    test, k = ns["test"], ns["test"].features.index("demand_l1")
    assert np.isclose(float(test.X_node[0, 24, k]), a["demand_l1"][24])
    assert len(test) == 30
