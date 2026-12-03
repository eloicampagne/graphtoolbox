"""GraphDataset(compact=True) keeps the block-start rows only and builds the same samples."""
import numpy as np
import pandas as pd
import pytest
import torch

from graphtoolbox.data import DataClass, GraphDataset

H = 8


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-01-01", periods=H * 40, freq="3h")
    rows = []
    for k, node in enumerate(["A", "B", "C"]):
        d = dates if node != "C" else dates[:-5]          # a shorter node is padded with NaN
        rows.append(pd.DataFrame({"date": d, "node": node, "y": rng.normal(100 + 10 * k, 5, len(d)),
                                  "temp": rng.normal(10, 3, len(d)), "lag": rng.normal(0, 1, len(d)),
                                  "dow": d.dayofweek}))
    df = pd.concat(rows, ignore_index=True)
    df.loc[17, "temp"] = np.nan                           # missing feature inside a block
    df.loc[H * 3, "lag"] = np.nan                         # missing feature on a block start
    df.loc[H * 5 + 1, "y"] = np.nan                       # missing target
    kwargs = {"node_var": "node", "dummies": ["dow"],
              "day_inf_train": "2025-01-01", "day_sup_train": "2025-01-25",
              "day_inf_val": "2025-01-25", "day_sup_val": "2025-02-02",
              "day_inf_test": "2025-02-02", "day_sup_test": "2025-02-11"}
    return DataClass(path_train=df, path_test=df, folder_config=".", data_kwargs=kwargs)


def _datasets(data, compact):
    dsk = {"features_base": ["temp", "lag", "dow"], "target_base": "y", "adj_matrix": "none"}
    ds = {}
    for period in ("train", "val", "test"):
        scalers = {} if period == "train" else {"scalers_feat": ds["train"].scalers_feat,
                                                "scalers_target": ds["train"].scalers_target}
        ds[period] = GraphDataset(data=data, period=period, dataset_kwargs=dsk, out_channels=H,
                                  compact=compact, graph_folder="/nonexistent", **scalers)
    return ds


def test_compact_samples_match_full_mode(data):
    full, compact = _datasets(data, False), _datasets(data, True)
    for period in ("train", "val", "test"):
        a, b = full[period], compact[period]
        assert len(a) == len(b) > 0
        for u, v in zip(a.pyg_data, b.pyg_data):
            for key in ("x", "y", "y_scaled", "mask_X", "mask_y"):
                assert torch.equal(getattr(u, key), getattr(v, key)), (period, key)
        for node in a.scalers_feat:
            assert np.array_equal(a.scalers_feat[node].scale_, b.scalers_feat[node].scale_)
            assert np.array_equal(a.scalers_feat[node].min_, b.scalers_feat[node].min_)


def test_compact_keeps_block_starts_and_key_columns(data):
    ds = _datasets(data, True)["train"]
    assert ds.X is None and ds.X_scaled is None
    assert ds.X_scaled_starts.shape[:2] == (ds.num_nodes, len(ds))
    assert list(ds.dataframe.columns) == ["node", "nodeInt", "date", "y"]


def test_dataclass_accepts_frames_without_modifying_them(data):
    assert data.df_train_original is data.df_test_original
    assert "nodeInt" not in data.df_train_original.columns
