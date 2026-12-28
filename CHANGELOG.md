# Changelog

## 0.3.5 — 2026-12-25

### Fixed

- `conv_kwargs` reach the convolution. Up to 0.3.4 almost all of them (`K`, `alpha`, `aggr`, `dropout`,
  `heads`, `num_layers`...) were silently ignored: `APPNP` always ran with `K=4, alpha=0.9`, `ChebConv`
  and `TAGConv` with `K=3`, `GatedGraphConv` with `num_layers=2`, and attention convolutions with the
  `heads` argument of the model only. The defaults are unchanged. **Models that passed `conv_kwargs` were
  not the ones requested, and their results change.** A name the convolution does not accept raises a
  `TypeError`; `add_self_loops=False` is accepted by every convolution.
- `Trainer._predict` gives the same forecasts for every batch size. With more than one graph per batch it
  mixed nodes and days, silently when the shapes allowed it.
- `Trainer.train` no longer loads, from its default folder, a checkpoint trained with other settings
  (learning rate, loss, seed, features, dates...). The settings are written in a `.json` file next to the
  folder. A folder given by `saving_directory` is still loaded, with a warning when these settings differ,
  and its files other than `*.params` are no longer deleted.
- **A checkpoint is tied to the values of its graph and data.** Its settings hold fingerprints of the edges
  and weights, and of the training and validation samples and scalers. A graph rebuilt under the same name,
  or corrected data with the same dates, was silently given the old weights. In the default folder the run
  now gets a folder of its own; in `saving_directory`, `train()` raises a `ValueError`. Checkpoints written
  before 0.3.5 have no fingerprints and are treated the same way. `train(allow_unverified=True)` loads
  them with a warning, which code that forecasts new data with stored weights now needs. The test split
  does not count, because the weights do not depend on it.
- The settings of a checkpoint hold every argument of the model and the options of the optimizer.
  The seed in effect when the weights are drawn is one of them: with `set_seed(1)` after `set_seed(0)`, the
  default folder gave the forecasts of the first seed.
  `edge_weight_as_attr`, the convolution of `AdditiveGraphModel` or a weight decay could change and the
  old weights were still loaded.
- An interrupted training no longer leaves new weights next to the settings of an earlier one. Weights
  without settings are not reloaded.
- `GraphDataset` refuses the lags of the target that are not known at the forecast origin (`<target>_l0`,
  `<target>_l-1`...).
- `RollingTrainer(update="retrain")` refits every window. Without `force_training`, windows after the
  second reloaded the previous weights. Overlapping windows no longer put test dates in the training set.
- `torch` is limited to versions before 2.16, with which PyTorch Geometric 2.8.1 cannot be imported.
- `DynamicEdgeConv`, `GravNetConv` and `XConv` search the neighbours of a node inside its own sample. `Trainer`,
  `OnlineForecaster`, `RollingTrainer` and `Optimizer` did not give them the sample of each node, so that they
  linked the samples of a batch, later dates included. `AdditiveGraphModel` linked its feature groups in the
  same way. **Models trained with these operators must be trained again.** The test forecasts of
  `Trainer.train`, computed one sample at a time, did not mix dates.
- MinT ignores missing validation targets, which counted as zeros in the error variances.
- `AdditiveGraphModel` averages its groups with `return_attention=True` too, and `GraphDataset` orders the
  features by `feature_groups`, so that each group reads its own columns.
- Dummy variables have the same columns in every split: the categories are those of the training split.
  `GraphDataset` works without a `dummies` key.
- `GraphBuilder`: `precision` weights grow with the partial correlation (they decreased with it);
  `resiter` runs; a node variable listed in `dummies` is accepted.
- `Aggregation`: the automatic learning rate of EWA and BOA is chosen on past blocks only. It was
  chosen on the whole series, future included.
- `model_confidence_set` returns the p-value of every model, instead of 1 for the models kept.
- Edge explanations use the edge weights the model reads, and `explainer_reproducibility` compares every
  pair of runs.
- `load_kwargs` reads the `config.py` of the folder it is given, `update_config` works,
  `lag_sequence_indices("load")` excludes `netload`, `build_adjacency_matrix` accepts isolated nodes, and
  `GRAPHTOOLBOX_DEVICE` applies to the `Optimizer`, which no longer needs `lr` in the search space.

### Added

- `myGNN` warns once when the weights of the graph differ between edges and its convolution ignores them,
  as SAGEConv does, or GATv2Conv without `edge_weight_as_attr=True`. `GraphDataset` warns, instead of
  printing, when the graph file is missing and the identity graph replaces it. No forecast changes.
- `GraphDataset` compares its nodes with the file `nodes.txt` placed next to `W.txt`, if there is one, and
  raises a `ValueError` when the order differs. Without this file, a graph whose rows follow another order is
  read as it is.
- `GraphDataset` warns when the scaling of each node sets to 0 a feature that differs between nodes only,
  such as an indicator of the node. No forecast changes.
- `GraphDataset.from_splits(data, **options)` returns the training, validation and test datasets, with the
  scalers of the training split. The datasets are those of three separate calls, bit for bit.
- `seed_time_uncertainty` (`graphtoolbox.evaluation`) gives the standard error of a metric averaged over
  training seeds, or of the difference between two models, with the parts due to the seeds and to the test
  period. The other tests treat the trained models as fixed.
- `Trainer.cost` holds the number of parameters, the epochs, the training time, the time of one forecast and
  the peak memory. It is stored with the checkpoint.
- `save_result` and `stored_result` (`graphtoolbox.utils.reproducibility`), for scripts that skip finished
  runs: a stored forecast is reused only if it was computed from the same graph, data and settings.
  `paper/load/graph_sweep.py` uses them.
- `DataClass` warns when the lags, which are shifts in rows, cross missing or repeated dates. `GraphDataset`
  warns when a window contains an irregular time step or when the nodes do not have the same dates.
- The settings stored with a checkpoint hold the versions of Python, PyTorch, PyTorch Geometric, NumPy and
  GraphToolbox, the device and the number of CPU threads. Loading it in another environment gives a warning.
- `llms.txt`, a guide for coding assistants. The test suite runs its code blocks, and the examples of the
  README and of the documentation (`tests/test_docs.py`).
- `tests/test_adapter_equivalence.py` compares the 53 supported operators with direct PyG calls, and
  `tests/test_safeguards.py` checks what the package prevents, signals or leaves to the user.
- `GraphBuilder(reduce_method="target")` compares the target series of the nodes,
  standardized per node. The default `"svd"`
  compares the time averages of the features; it is unchanged, and its documentation now says so.

### Changed

- `pip install graphtoolbox` no longer installs `jupyter`, `optuna-dashboard`, `umap-learn` and `cvxopt`. The
  extras `notebook`, `dashboard`, `umap` and `gl3sr` install them, and `baselines` installs statsmodels, XGBoost,
  pyGAM and Chronos. A feature whose library is missing raises an error that names the extra. **Code that uses
  `Optimizer.run_on_server`, `umap_analysis_attention`, `animate_grouped_attention` or the `gl3sr` graph
  needs the matching extra.**
- The scripts, configurations and stored forecasts of the paper move from `examples/` to `paper/`, and
  `examples/` holds three notebooks: `load.ipynb`, `net_load.ipynb` and `pyg_comparison.ipynb`. The two first are
  rewritten for this version. The former net-load notebook read temperatures in kelvins as degrees Celsius.
- `LICENSE` holds the text of the GPL alone, which GitHub recognizes. `CITATION.cff` and `CONTRIBUTING.md` are new.

## 0.3.4 — 2026-12-03

### Added

- `GraphDataset(..., compact=True)` keeps the features of the block-start rows only, the only
  rows a sample reads. Samples, scalers and targets are unchanged bit for bit, and the feature
  memory is divided by `out_channels` (by 96 for daily blocks of 15 minutes). `X`, `X_node` and
  `X_scaled` are then not kept, so the ALE of `graphtoolbox.interpretability` needs the default
  `compact=False`, and `dataframe` keeps only the node, date and target columns.
- `DataClass` accepts two DataFrames in place of the two file paths. The frames are not
  modified, and their float32 columns are not read back as float64 through a file.

### Changed

- `DataClass` and its helpers make fewer copies of the data. `extract_dataframe` copied the
  whole frame before filtering it and again in `reset_index`; `extract_dummies` made three copies
  (it takes `inplace=True` for frames the caller owns); the float32 conversion copied each split
  through `select_dtypes`; `GraphDataset` copied its split twice even when every node was kept.
  Outputs are unchanged. On two years of regional load at 15 minutes (1.3 million rows, 172
  variables), the memory allocated while building the datasets goes from 4.5 GB to 2.0 GB.

## 0.3.3 — 2026-11-19

### Added

- `Aggregation.observe(experts, y)`: feeds a block of observations, as the `update` of `opera`,
  and refreshes `coefficients_`, so that `predict` and `observe` aggregate a stream block by
  block. The weights advance one step at a time inside the block. A call continues the
  statistics of `run` or of an earlier `observe`, skips the steps whose target is NaN and keeps
  no history, so the memory of the mixture stays constant.

### Changed

- `requires-python` drops the upper bound `<3.13`, which no incompatibility motivated, and the CI
  also runs on Python 3.13 and 3.14. The test suite passes on Python 3.14 with torch 2.15,
  torch-geometric 2.8.1 and pandas 3.1.

## 0.3.2 — 2026-11-18

### Added

- `Trainer.predict(dataset)`: forecasts of any `GraphDataset` in target units, without the mask
  of observed targets that sets the test predictions of `train()` to zero where the target is
  NaN, so that future timestamps can be forecast. A forecast of the total, when given, is
  reconciled with the MinT projection fitted on the validation set.
- `graphtoolbox.training.OnlineForecaster`: forecasts a stream of raw rows block by block
  (`forecast`) and updates the model by replay when the observations arrive (`update`). Lags,
  computed features and dummies are derived as in `DataClass` from a buffer of past rows; the
  scalers and the graph stay those of the training set.
  The buffer holds every node at every date, so that a missing row leaves an empty row instead
  of shifting the lags, and it keeps the lags of every date forecast and not yet updated, so
  that late observations are prepared like timely ones. Dummies are matched to the training
  columns by value (`1`, `1.0` and `"1"` encode the same category), including the
  `<node_var>Int` column that `DataClass` derives. A missing covariate raises an error, and
  zeroed block-start rows, misaligned blocks and blocks updated twice raise warnings. The
  replay runs on the device of the model (or `device=`); `to(device)` moves a forecaster
  restored with `torch.load`.
- `graphtoolbox.training.ReplayEngine`: the replay update shared by `OnlineForecaster` and
  `RollingTrainer(update="replay")`.

### Changed

- `RollingTrainer(update="replay")` indexes a pool stored in preallocated tensors instead of
  collating each mini-batch with `Batch.from_data_list`. Its forecasts are unchanged bit for
  bit; assembling a mini-batch of 32 graphs takes 0.07 ms instead of 0.60 ms.

## 0.3.1 — 2026-11-06

### Added

- `graphtoolbox.training.reconciliation`: MinT reconciliation of node forecasts with a forecast of
  their total, from held-out errors, usable on cached forecasts (`reconcile`). The weight matrix
  holds either the error variances (`"diag"`) or the full error covariance shrunk toward its
  diagonal with the intensity of Schafer and Strimmer (`"shrink"`, `shrinkage_intensity`).
  `Trainer(reconcile_covariance="shrink")` uses the second estimator; the default stays `"diag"`.
- `graphtoolbox.interpretability.additive_ale` and `additive_ale_from_dataset`: first-order
  accumulated local effects (Apley and Zhu, 2020) of an input feature of an
  `AdditiveGraphModel`, evaluated through the model. The feature of one node is moved across
  each quantile bin, the other inputs keep their observed values, and the change of the
  prediction is summed over the nodes. `AdditiveGraphModel.group_output` returns the output of
  one feature group.
- `Trainer(lam_national=...)`: adds the squared error of the national sum, with each node
  weighted by the slope of its target scaler, to the per-node loss, which ignores the
  covariance of the node errors that the national score depends on.
- `RollingTrainer(update="replay")`: after each window, `replay_steps` Adam steps on
  mini-batches that join the `replay_recent` most recent samples to samples drawn from the
  whole history, for a daily online update without refitting. `initial_model` starts from a
  trained model, and `warmup_on_val=True` first rolls through the validation samples.
- `myGNN(edge_weight_as_attr=True)` passes the graph weights as a one-dimensional
  edge attribute to the convolutions that take one (GATConv, GATv2Conv,
  TransformerConv, ...), which otherwise receive a constant attribute; `myGNN`
  now also forwards a user-supplied `edge_attr` to its layers. Off by default,
  so forecasts are unchanged.
- `myGNN(..., return_attention=True)` also returns `per_graph` (`[graphs, edges,
  heads]` per layer) and `edge_index`; the number of graphs is read from
  `num_graphs` (or `batch_size`) when no batch vector is passed.
- `graphtoolbox.interpretability`: `attention_by_snapshot` (attention of every
  layer on every snapshot, matched to edges), `occlusion_influence` (change of
  each node's forecast when the inputs of another node are replaced by a
  baseline), `target_unit_scale` (influence in target units),
  `neighbourhood_deviation` (deviation of an edge from the uniform share of its
  receiver) and `sender_variance_share` (share of the variance of per-edge
  values explained by the sender).

### Fixed

- `RollingTrainer` trains window k on the training set and every past test window; it kept
  only the previous window, so the test data of windows 0 to k-2 left the history. Every
  window also keeps the scalers and the graph of `dataset_train_0`: the warm-started weights
  were updated under refitted scalers, and the window datasets fell back to the default graph
  folder, hence to the identity graph when the graph was stored elsewhere.
- `GraphDataset(period="train")` keeps the scalers it is given instead of refitting them.
- The top-level model that `Trainer` fits for MinT reads the national mean of the covariates
  of the dataset at each step (`top_level_covariates=True` by default), weather included; it
  read only the lags and calendar of the aggregate series, so its forecasts ignored the
  weather that every other model of the pipeline reads.
- `Trainer` estimates the validation error variances of the MinT weights per node: the rows
  of a batch stack its graphs one after the other, and the former reshape mixed nodes and
  graphs, which degraded the reconciled forecasts.
- `Trainer` returns the group contributions of `AdditiveGraphModel` in target units as
  `slope * Y_g / G`, with the intercept in `group_intercept_test`, so that they sum to the
  prediction. They were unscaled as full forecasts (`slope * Y_g + offset`), which made the
  effect curves `G` times too large and mixed the per-node offsets into the binned means.
- The convolution coverage table counts the operators of
  `torch_geometric.nn.conv.__all__`: 53 of 65 run in `myGNN` (APPNP, PointTransformerConv
  and WLConvContinuous were missing, and the alias ECConv of NNConv was counted twice).
  `examples/convolution_coverage.py` reproduces the count.
- Attention of a batch of several graphs is matched to its edges. GATConv and
  GATv2Conv remove the self-loops of their input and append new ones after every
  other edge of the batch, so the former reshape of the weights into
  `[graphs, edges]` attached them to the wrong edges and mixed graphs. `myGNN`
  now matches each weight through the edge index the convolution returns
  (`graphtoolbox.models.gnn.attention_per_graph`).
- `Trainer(return_attention=True)` with `save=True` writes the attention files it
  announced; it previously wrote none.
- `dump_attention_batches` and both `load_attention_batches` share one cache
  format (`format == "per_graph"`: one `[graphs, edges, heads]` tensor per layer
  and the edge index it refers to). Legacy caches holding several graphs per
  file are refused, since their order cannot be recovered.

### Removed

- `Trainer(lam_reg=...)`: its pairwise penalty compared rows of the reshaped batch that were
  not nodes, and it pulled the forecasts of all nodes toward each other whatever the graph.
  A nonzero value now raises an error.

## 0.3.0 — 2026-11-02

### Added

- `graphtoolbox.utils.set_seed(seed, deterministic=False)` seeds Python, NumPy and
  PyTorch and can request deterministic kernels.
- `seed` and `deterministic` arguments for `Trainer` (training loader, dropout)
  and `Optimizer` (TPE sampler, and trial `n` under `seed + n`).
- `RollingTrainer` honours `trainer_kwargs={"seed": ...}`, including the initial
  weights of the model it builds.
- `fused_adam` argument for `Trainer` and `Optimizer` (default False): the fused
  Adam kernel shortens a CPU epoch by up to a sixth, but its rounding differs
  from the default kernel in the last digits.
- `Optimizer` stops a trial after `patience` epochs (default 20) without a
  validation loss lower by `min_delta`; `patience=None` restores fixed-length
  trials. Each trial records `epochs` and `best_epoch` as user attributes.
- `Optimizer.optimize(pruner=...)` sets the Optuna pruner (default unchanged,
  `MedianPruner`).

### Changed

- Faster epochs, with results identical to 0.2.0 to the last digit: evaluation
  runs without autograd, batch losses are read from the device once per epoch,
  batches are tested for NaNs or empty targets only when the dataset holds some,
  and edge weights are loaded as float32. On the French load example, an MPS
  epoch is a quarter shorter, and validation 40 % shorter.
- `Optimizer` keeps the best weights of a trial in memory and writes them once,
  when the trial completes, instead of at every improvement; pruned trials
  write nothing.
- `Optimizer.optimize` warns when `timeout` stops the study before `n_trials`,
  and when no trial completed, where it used to fail on `study.best_trial`.

### Fixed

- `Optimizer` trained and validated every epoch on a single batch: the return
  of its epoch loop sat inside the loop. Hyperparameter searches run with 0.1.0
  to 0.2.0 selected their configurations on these truncated epochs. Trials now
  see the whole training set, and take correspondingly longer.
- `Optimizer` offers the candidate graphs in sorted order and ignores stray files
  in `graph_folder` (such as `.DS_Store`): the `os.listdir` order made a seeded
  search depend on the filesystem.
- `Trainer.train` falls back to `lr=1e-3` when `model_kwargs` has no `lr`, so a
  `RollingTrainer` without an explicit `lr` no longer fails with `KeyError`.

## 0.2.0 — 2026-09-15

### Added

- Reusable ARIMA-X, GAM, LSTM, XGBoost, Chronos-Bolt, and Chronos-2 forecasting
  baselines.
- Edge-type support for RGCN, FastRGCN, and RGAT convolutions.
- Reusable attention, GNNExplainer, and grouped-ALE diagnostic helpers.
- Load and net-load benchmark, ablation, attribution, and significance workflows.
- Cached forecasts and scripts for reproducing the paper's reported statistics.

### Changed

- Prevented within-horizon leakage by freezing exponentially weighted features
  at each forecast origin.
- Centralized top-level tabular baseline fitting in
  `graphtoolbox.models.baseline`.

## 0.1.1 — 2026-07-10

- Restricted supported Python versions to 3.10–3.12.
- Improved installation and GPU-support documentation.

## 0.1.0

- Initial release.
