# Examples

| Notebook | Content | Without the data |
|---|---|---|
| [`load.ipynb`](load.ipynb) | Start here. Day-ahead load of the 12 French regions: data, training, several seeds, hyperparameter search, additive model, occlusion, daily updates, then aggregation and tests on the 46 convolutions of the paper | Part 2 runs |
| [`net_load.ipynb`](net_load.ipynb) | Load minus wind and solar production: one direct model against one model per component, with controls of equal size | Part 2 runs |
| [`pyg_comparison.ipynb`](pyg_comparison.ipynb) | The same experiment written with GraphToolbox, then with PyTorch Geometric alone. Both give the same forecasts | needs the data |

The notebooks are stored with their outputs, so they can be read without running them.

```sh
pip install "graphtoolbox[notebook,maps]"
jupyter lab
```

Run them from this folder. They read the configuration, the graphs and the stored forecasts of the paper in [`../paper/`](../paper/). Training also needs `train.csv` and `test.csv` in `../paper/load/` and `../paper/netload/`, which are too large for the repository. `pyg_comparison.ipynb` needs PyTorch Geometric Temporal for its second part, and graphs estimated on the training period only:

```sh
python ../paper/load/build_graphs.py ../paper/load/results_pilot_v035/graphs
```

The README and the [documentation](https://eloicampagne.fr/graphtoolbox) have shorter examples that run on synthetic data.
