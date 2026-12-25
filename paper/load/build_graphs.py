"""Rebuild every load graph from the 2015-2017 training period only. No row of 2018 or 2019 is read.

    python paper/load/build_graphs.py OUT_DIR

dtw, correlation, precision, gl3sr: GraphBuilder(reduce_method="target"), the regional load series standardized per
region. distsplines: L2 distance between the cubic-spline responses of the standardized load to temperature, over the
range covered by every region. space: geodesic kernel on the positions of config.py. complete, eye: controls.
Writes OUT_DIR/<graph>/W.txt and OUT_DIR/provenance.json (period, rows, input hash).
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LSQUnivariateSpline

from graphtoolbox.data.builder import GraphBuilder
from graphtoolbox.utils.helper_functions import get_exponential_similarity, load_kwargs

HERE, START, END = Path(__file__).resolve().parent, "2015-01-01", "2018-01-01"


class TrainingFrame:
    """The part of GraphDataset that GraphBuilder reads."""
    target_base, features = "load", ["load"]

    def __init__(self, frame):
        self.dataframe, self.nodes = frame, np.sort(frame.Region.unique())
        self.num_nodes, self.data = len(self.nodes), type("Data", (), {"node_var": "Region"})()


def spline_graph(frame):
    lo = frame.groupby("Region").temp.quantile(.005).max()
    hi = frame.groupby("Region").temp.quantile(.995).min()
    grid, curves = np.linspace(lo, hi, 400), []
    for _, d in frame.groupby("Region"):                       # alphabetical, like the nodes
        x, y = d.temp.to_numpy(float), d.load.to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], (y[ok] - y[ok].mean()) / y[ok].std()
        order = np.argsort(x, kind="stable")
        curves.append(LSQUnivariateSpline(x[order], y[order], np.linspace(lo, hi, 8)[1:-1], k=3)(grid))
    C = np.array(curves)
    D = np.sqrt(((C[:, None] - C[None]) ** 2).mean(-1) * (hi - lo))
    return get_exponential_similarity(D, bandwidth=np.median(D), threshold=0.0)


def main(out):
    frame = pd.read_csv(HERE / "train.csv", usecols=["date", "Region", "load", "temp"])
    frame = frame[(frame.date >= START) & (frame.date < END)].sort_values(["Region", "date"]).reset_index(drop=True)
    data = TrainingFrame(frame)
    builder = GraphBuilder(data, None, None, reduce_method="target", folder_config=None)
    builder.df_pos = load_kwargs(str(HERE), "df_pos")
    graphs = {"eye": np.eye(data.num_nodes), "complete": np.ones((data.num_nodes,) * 2),
              "distsplines": spline_graph(frame)}
    for name in ("space", "correlation", "precision", "dtw", "gl3sr"):
        t = time.time()
        kw = {"threshold": 0.7} if name == "space" else {}       # 14 pairs, the spatial graph of the paper
        graphs[name] = builder.build_graph(name, **kw).numpy()
        print(name, f"{time.time() - t:.0f}s", flush=True)
    for name, W in graphs.items():
        assert W.shape == (data.num_nodes,) * 2 and np.isfinite(W).all() and np.allclose(W, W.T, atol=1e-8), name
        os.makedirs(out / name, exist_ok=True)
        np.savetxt(out / name / "W.txt", W, fmt="%.10g")
    json.dump({"period": [frame.date.min(), frame.date.max()], "rows": len(frame), "nodes": list(data.nodes),
               "input_sha1": hashlib.sha1(pd.util.hash_pandas_object(frame).to_numpy().tobytes()).hexdigest()},
              open(out / "provenance.json", "w"), indent=1)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
