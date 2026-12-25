"""Error as a function of the input graph, on French regional load (defense deck).

Extends ``identity_graph_ablation.py``: same data, same strictly common configuration
(2 layers, width 64, lr 1e-3, 4 heads, 300 epochs, patience 30, no reconciliation),
2019 test year, national RMSE of the sum of the regional forecasts. Each operator is
trained on each graph below, for several seeds.

Graphs (12 regions, self-loops of weight 1 except where stated):
  space        thresholded Gaussian kernel on geodesic distance (28 directed pairs)
  dtw          DTW between load series (130 pairs)
  correlation  correlation between series (132 pairs)
  precision    rebuilt here: GraphBuilder's precision formula on the 2015-2017 regional
               load series (the file shipped in graph_representations/precision is a copy
               of the correlation graph)
  distsplines  L2 distance between temperature-response splines (132 pairs)
  gl3sr        GL3SR (132 pairs, near-uniform off-diagonal weights 0.002, diagonal 0.98)
  complete     every pair, weight 1 (control)
  rewired      degree-preserving random rewiring of the spatial graph, spatial weights
               shuffled over the new edges, one draw per seed (control)
  eye          identity graph, no edge (control)

    python examples/load/graph_sweep.py --conv GCNConv --seeds 42 0 1 --out results_v035

A finished run is skipped only if its forecast was computed from the same graph, data, model,
settings and environment, recorded in a .json next to it. Otherwise the script stops, without
overwriting: start a new campaign in another folder with --out.
"""
from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric import seed_everything
from torch_geometric.nn import conv as pyg_conv

from graphtoolbox.data import DataClass, GraphDataset
from graphtoolbox.models import myGNN
from graphtoolbox.training import Trainer, set_device
from graphtoolbox.utils.reproducibility import dataset_fingerprints, environment, save_result, stored_result

import identity_graph_ablation as base

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "graph_representations"
OUT = HERE / "results_graph_sweep"
GRAPHS = OUT / "graphs"
N = 12


def write(name, W):
    (GRAPHS / name).mkdir(parents=True, exist_ok=True)
    np.savetxt(GRAPHS / name / "W.txt", W)


def similarity(D):
    # get_exponential_similarity of GraphBuilder with threshold 0
    bw = np.median(D)
    return np.exp(-(D ** 2) / (bw ** 2))


def prepare_graphs(seeds):
    for g in ("space", "dtw", "correlation", "distsplines", "gl3sr", "eye"):
        if not (GRAPHS / g / "W.txt").exists():
            (GRAPHS / g).mkdir(parents=True, exist_ok=True)
            shutil.copy(SRC / g / "W.txt", GRAPHS / g / "W.txt")
        elif (SRC / g / "W.txt").read_bytes() != (GRAPHS / g / "W.txt").read_bytes():
            raise SystemExit(f"{SRC / g} changed since the campaign of {OUT}. Use another folder (--out).")
    if not (GRAPHS / "precision" / "W.txt").exists():
        df = pd.read_csv(HERE / "train.csv", usecols=["date", "Region", "load"])
        df = df[(df.date >= "2015-01-01") & (df.date < "2018-01-01")]
        # DataClass numbers the regions in alphabetical order, as pivot_table sorts them.
        Y = df.pivot_table(index="date", columns="Region", values="load").sort_index(axis=1)
        Y = Y.dropna().to_numpy().T
        prec = np.linalg.pinv(np.cov(Y))
        prec = 1 - (prec - prec.min()) / (prec.max() - prec.min())
        write("precision", similarity(prec))
    if not (GRAPHS / "complete" / "W.txt").exists():
        write("complete", np.ones((N, N)))
    S = np.loadtxt(GRAPHS / "space" / "W.txt")
    for s in seeds:
        if (GRAPHS / f"rewired_s{s}" / "W.txt").exists():
            continue
        G = nx.from_numpy_array((S > 0) & ~np.eye(N, dtype=bool))
        w = S[np.triu_indices(N, 1)]
        w = w[w > 0]
        H = G.copy()
        nx.double_edge_swap(H, nswap=10 * H.number_of_edges(), max_tries=10_000, seed=s)
        rng = np.random.default_rng(s)
        W = np.eye(N)
        for (i, j), x in zip(H.edges(), rng.permutation(w)):
            W[i, j] = W[j, i] = x
        write(f"rewired_s{s}", W)


def main():
    global OUT, GRAPHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    ap.add_argument("--graphs", nargs="+",
                    default=["space", "dtw", "correlation", "precision", "distsplines", "gl3sr",
                             "complete", "rewired", "eye"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, help="folder of the campaign, relative to examples/load")
    args = ap.parse_args()
    if args.out:
        OUT = HERE / args.out
        GRAPHS = OUT / "graphs"
    torch.set_num_threads(args.threads)
    set_device("cpu")
    prepare_graphs(args.seeds)

    data = DataClass(path_train=HERE / "train.csv", path_test=HERE / "test.csv",
                     data_kwargs=base.DATA_KWARGS, folder_config=HERE)
    common = dict(graph_folder=GRAPHS, dataset_kwargs=base.DATASET_KWARGS, out_channels=48)
    train = GraphDataset(data=data, period="train", **common)
    val = GraphDataset(data=data, period="val", scalers_feat=train.scalers_feat,
                       scalers_target=train.scalers_target, **common)
    test = GraphDataset(data=data, period="test", scalers_feat=train.scalers_feat,
                        scalers_target=train.scalers_target, **common)
    cls = getattr(pyg_conv, args.conv)
    rows_path = OUT / f"rows_{args.conv}.csv"
    for g in args.graphs:
        for s in args.seeds:
            gname = f"rewired_s{s}" if g == "rewired" else g
            pred_path = OUT / f"{args.conv}__{g}__s{s}.pt"
            for ds in (train, val, test):
                ds._set_adj_matrix(adj_matrix=gname)
            seed_everything(s)
            gc.collect()
            model = myGNN(in_channels=train.num_node_features, num_layers=2, hidden_channels=64,
                          out_channels=48, conv_class=cls, conv_kwargs=None, heads=4)
            fit = dict(batch_size=32, model_kwargs={"lr": 1e-3, "num_epochs": 300})
            key = {**dataset_fingerprints(train, val, test), "model": model.init_config, "conv": args.conv,
                   "graph_name": gname, "seed": s, "fit": fit, "patience": 30, "environment": environment("cpu")}
            if stored_result(pred_path, key):
                continue
            trainer = Trainer(model=model, dataset_train=train, dataset_val=val, dataset_test=test, **fit,
                              reconcile=False)
            pred, target = trainer.train(force_training=True, save=False, patience=30,
                                         saving_directory=OUT / "checkpoints" / f"{args.conv}_{g}_s{s}")[:2]
            pred = pred.detach().cpu()
            y = target.sum(dim=0).cpu().numpy()
            if not (OUT / "target.pt").exists():
                torch.save(torch.tensor(y), OUT / "target.pt")
            elif not np.array_equal(torch.load(OUT / "target.pt", weights_only=False).numpy(), y):
                raise SystemExit(f"The test target differs from {OUT / 'target.pt'}. Use another folder (--out).")
            save_result(pred_path, pred, key)
            r = float(np.sqrt(np.mean((pred.sum(dim=0).numpy() - y) ** 2)))
            pd.DataFrame([{"conv": args.conv, "graph": g, "seed": s, "rmse_mw": r}]).to_csv(
                rows_path, mode="a", header=not rows_path.exists(), index=False)
            print(f"{args.conv:<18} {g:<12} s{s:<3} RMSE={r:8.1f} MW", flush=True)


if __name__ == "__main__":
    main()
