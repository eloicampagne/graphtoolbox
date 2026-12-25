"""The examples of the README and of the documentation run as written, on a small synthetic data set."""
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from graphtoolbox.training import set_device

ROOT = Path(__file__).parents[1]
README = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), re.S)
DOCS = [textwrap.dedent(b).strip() + "\n" for b in re.findall(
    r"\.\. code-block:: python\n\n((?:   .*\n|\n)+)", (ROOT / "docs/source/index.rst").read_text())]
SHORTER = {"2015-01-01": "2018-10-01", "2018-01-01": "2018-11-01", '"num_epochs": 300': '"num_epochs": 1'}


def block(text):
    found = [b for b in DOCS if text in b]
    assert len(found) == 1, text
    for a, b in SHORTER.items():
        found[0] = found[0].replace(a, b)
    return found[0]


def test_readme_and_documentation_show_the_same_example():
    assert len(README) == 1 and README[0] in DOCS


def test_examples_run(tmp_path, monkeypatch):
    set_device("cpu")
    (tmp_path / "graph_representations/dtw").mkdir(parents=True)
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path / "run")
    np.savetxt("../graph_representations/dtw/W.txt", [[1, .9, .2], [.9, 1, .5], [.2, .5, 1]])
    dates, rng = pd.date_range("2018-10-01", "2019-01-20 23:30", freq="30min"), np.random.default_rng(0)
    frame = pd.concat([pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d %H:%M:%S"), "Region": r, "Instant": 2 * dates.hour + dates.minute // 30,
        "JourSemaine": dates.dayofweek, **{c: rng.normal(size=len(dates)) for c in ("temp", "nebu", "wind")},
        "load": 100 + 10 * np.sin(2 * np.pi * dates.hour / 24) + rng.normal(size=len(dates))}) for r in "abc"])
    frame[frame.date < "2019-01-01"].to_csv("train.csv", index=False)
    frame[frame.date >= "2019-01-01"].to_csv("test.csv", index=False)

    ns = {}
    exec(block("GraphDataset.from_splits"), ns)
    assert ns["pred"].shape == ns["target"].shape == (3, 20 * 48)
    exec(block("reconcile_covariance"), ns)
    exec(block("stored_result"), ns)
    exec(block("stored_result"), ns)                            # second time: the forecast is reused
    y = ns["target"].sum(0).numpy()
    ns.update(y=y, totals={k: y + rng.normal(size=y.size) for k in "uv"},
              a=y + rng.normal(size=(3, y.size)), b=y + 2 * rng.normal(size=(3, y.size)))
    exec(block("seed_time_uncertainty"), ns)
    assert ns["gap"].estimate < 0
    exec(block("OnlineForecaster").split("for day in stream")[0], ns)
    ns.update(base=np.ones((3, 9)), top=np.full(9, 4.), base_errors_val=rng.normal(size=(3, 50)),
              top_errors_val=rng.normal(size=50))
    exec(block("import reconcile"), ns)
    np.testing.assert_allclose(np.asarray(ns["coherent"])[:-1].sum(0), ns["total"], rtol=1e-5)


def test_aggregation_examples_run():
    ns, first = {}, next(i for i, b in enumerate(DOCS) if "Toy example" in b)
    for b in DOCS[first:first + 4]:
        assert "agg" in b
        exec(b, ns)
