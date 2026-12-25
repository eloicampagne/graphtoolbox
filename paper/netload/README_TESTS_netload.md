# Net-load test suite (mirror of the load example)

The same battery of tests run for `paper/load` is reproduced here for net-load,
on the same DTW graph, the same reconciliation, and the same 2019 test year.

## Data pipeline
`netload_pipeline.py`: feature engineering and dataset construction shared by these scripts.
`../../examples/net_load.ipynb` builds its own data since version 0.3.5.

## Tests

| # | Test | Runner | Output |
|---|------|--------|--------|
| 1 | Significance of the convolution sweep (block-bootstrap SE, Diebold-Mariano vs best, Model Confidence Set) | `../../examples/net_load.ipynb`, part 2 | printed table |
| 2 | Significance of the aggregation rows (bootstrap CI, MCS, paired DM) | `../../examples/net_load.ipynb`, part 2 | printed table |
| 3 | Temporal convolutions (GConvGRU, DCRNN, TGCN, A3TGCN) | `train_temporal_netload.py` | `results_temporal_netload/*.pt` |
| 4 | SOTA benchmark (fair + recurrent regime, block-bootstrap CIs) | `benchmark_sota_netload.py --mode both` | `benchmark_sota_netload*.csv/.npz` |
| 5 | Optuna HPO (APPNP, GATConv, LEConv) | `optimize_netload.py` | `results_optim_{Conv}/myGNN_best.json` |
| 6 | Additive graph model + ALE feature importance | `train_additive_ale_netload.py` | `results_additive_netload/` |
| 7 | Attention matrices (GATConv, GATv2Conv) | `extract_attention_netload.py` | `attention_matrix/{model}_dtw/` |
| 8 | Convolution sweep | `../load/hpo_v030/netload_sweep_v030.py --leads` | `../load/hpo_v030/netload_v030/` |

## Run everything (resumable, cache-aware)
```bash
./run_all_tests_netload.sh                                   # full rigour (Optuna 200, SOTA 500 epochs)
OPTUNA_TRIALS=50 SOTA_EPOCHS=300 ./run_all_tests_netload.sh  # cheaper, documented settings
```
Each step skips work already cached, so the chain can be stopped and resumed.

## Notes
- Solar production is zero at night, so the RMSE is the main metric.
- CPU beats MPS by ~5x for the recurrent temporal cells on this 12-node graph; the temporal
  and attention scripts force CPU via `set_device('cpu')`.
- Significance tests read cached predictions and run in seconds — no retraining.
