import colorama
from datetime import timedelta
from graphtoolbox.data.preprocessing import *
from graphtoolbox.data.preprocessing import _naive_times
from graphtoolbox.training.metrics import *
from graphtoolbox.utils.helper_functions import *
import numpy as np
import os
import re
import pandas as pd
pd.options.mode.chained_assignment = None
from sklearn.preprocessing import MinMaxScaler
import torch
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
from typing import List
import warnings

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
class DataClass:
    """
    DataClass handles the loading, preprocessing, and temporal segmentation of graph-based datasets
    used for machine learning and graph neural networks.

    This class automates several common data preparation steps for graph-based time series:
    - Reading training and test datasets (CSV or Parquet format).
    - Creating lagged versions of numerical features.
    - Splitting data into train, validation, and test sets based on time boundaries.
    - Encoding categorical variables into dummy features.
    - Ensuring consistent node indexing across splits.

    Attributes
    ----------
    df_train_original : pandas.DataFrame
        Original training DataFrame as loaded from disk.
    df_test_original : pandas.DataFrame
        Original test DataFrame as loaded from disk.
    df_train, df_val, df_test : pandas.DataFrame
        Preprocessed train/validation/test sets ready for model input.
    node_var : str
        Column name identifying graph nodes.
    nodes : numpy.ndarray
        Sorted array of unique node identifiers.
    features_to_lag : dict or None
        Dictionary describing temporal lags to apply on selected features.
        Format: ``{'feature': (min_lag, max_lag)}``.
    dummies : dict or None
        Mapping of categorical features to be one-hot encoded.
    day_inf_train, day_sup_train, day_inf_val, day_sup_val, day_inf_test, day_sup_test : str
        Date boundaries for temporal splits.
    folder_config : str
        Path to the configuration folder containing data preprocessing parameters.
    data_kwargs : dict
        Loaded data-related configuration options.

    Parameters
    ----------
    path_train : str
        Path to the training dataset (CSV or Parquet file).
    path_test : str
        Path to the test dataset (CSV or Parquet file).
    folder_config : str
        Path to the folder containing configuration files (used by ``load_kwargs``).
    data_kwargs : dict, optional
        Custom dictionary of preprocessing arguments. If not provided, it is loaded
        from the configuration folder.
    col0 : bool, optional
        Whether to treat the first column as the index column. Default is False.
    csv : bool, optional
        Whether the files are CSVs (if False, Parquet is assumed). Default is True.
    node_var : str, optional
        Name of the column identifying nodes. If not provided, retrieved from ``data_kwargs``.
    computed_features : dict, optional
        Mapping of ``{column_name: callable}`` for derived features.  Each callable
        receives the full sorted dataframe (all splits concatenated, including any
        lag columns already added) and must return a same-length Series or array.
        Example::

            data_kwargs['computed_features'] = {
                'heat_deg': lambda df: (15 - df['temp']).clip(lower=0),
                'cool_deg': lambda df: (df['temp'] - 18).clip(lower=0),
            }

        The resulting columns are appended before train/val/test splitting and
        can be referenced in ``dataset_kwargs['features_base']`` like any raw column.
    features_to_lag : dict, optional
        Temporal lags to compute, e.g. ``{'temperature': (1, 3)}`` to add columns
        ``temperature_l1``, ``temperature_l2``, ``temperature_l3``.
    get_dummies : bool, optional
        Whether to apply one-hot encoding on categorical variables. Default is True.
    **kwargs :
        Additional keyword arguments passed to internal preprocessing utilities.

    Raises
    ------
    AssertionError
        If mandatory columns ('date', node variable, lagged features) are missing.
    ValueError
        If invalid lag intervals are specified.

    Examples
    --------
    >>> data = DataClass(
    ...     path_train="data/train.csv",
    ...     path_test="data/test.csv",
    ...     folder_config="config/",
    ... )
    >>> data.df_train.shape
    (12000, 45)
    >>> list(data.df_train.columns[:5])
    ['node_id', 'date', 'feature1', 'feature1_l1', 'feature1_l2']
    """
    def __init__(self, path_train: str, 
                 path_test: str,
                 folder_config: str,
                 data_kwargs: Optional[Dict] = None,
                 **kwargs):
        
        col0 = kwargs.get('col0', False)
        csv = kwargs.get('csv', True)
        if isinstance(path_train, pd.DataFrame) or isinstance(path_test, pd.DataFrame):
            # Frames already in memory: no file round trip, which also kept float32 columns
            # from being read back as float64. The frames are not modified.
            assert isinstance(path_train, pd.DataFrame) and isinstance(path_test, pd.DataFrame), \
                "path_train and path_test must both be paths or both be DataFrames."
            self.df_train_original, self.df_test_original = path_train, path_test
        elif col0:
            if csv:
                self.df_train_original = pd.read_csv(path_train, index_col=0)
                self.df_test_original = pd.read_csv(path_test, index_col=0)
            else:
                self.df_train_original = pd.read_parquet(path_train, index_col=0)
                self.df_test_original = pd.read_parquet(path_test, index_col=0)
        else:
            if csv:
                self.df_train_original = pd.read_csv(path_train)
                self.df_test_original = pd.read_csv(path_test)
            else:
                self.df_train_original = pd.read_parquet(path_train)
                self.df_test_original = pd.read_parquet(path_test)
        assert 'date' in self.df_train_original.columns, "Column 'date' is not in the DataFrame!"
            
        self.folder_config = folder_config
        if data_kwargs is None:
            data_kwargs = load_kwargs(folder_config=folder_config, kwargs='data_kwargs')
        self.data_kwargs = data_kwargs
        
        node_var = None
        if 'node_var' in self.data_kwargs:
            node_var = self.data_kwargs['node_var']     
        self.node_var = kwargs.get('node_var', node_var)
        assert (self.node_var is not None) and (self.node_var in self.df_train_original.columns), f"'{self.node_var}' is either None or not in the DataFrame!"
        self.nodes = np.sort(self.df_train_original[self.node_var].unique())

        features_to_lag = None
        if 'features_to_lag' in self.data_kwargs:
            features_to_lag = self.data_kwargs['features_to_lag']
        self.features_to_lag = kwargs.get('features_to_lag', features_to_lag)
        
        if self.features_to_lag is not None:
            df_concat = pd.concat([self.df_train_original, self.df_test_original], axis=0)
            df_concat = df_concat.sort_values([self.node_var, 'date'])
            warn_irregular_lags(df_concat, self.node_var)
            lagged_cols = []
            for feature, (min_shift, max_shift) in self.features_to_lag.items():
                assert feature in df_concat.columns, f"Column '{feature}' is not in the DataFrame!"
                min_shift, max_shift = int(min_shift), int(max_shift)
                assert min_shift <= max_shift, f"min_shift ({min_shift}) > max_shift ({max_shift})"

                for s in range(min_shift, max_shift + 1):
                    lagged = df_concat.groupby(self.node_var)[feature].shift(s)
                    lagged.name = f'{feature}_l{s}'
                    lagged_cols.append(lagged)

            lagged_df = pd.concat(lagged_cols, axis=1)
            df_concat = pd.concat([df_concat.reset_index(drop=True), lagged_df.reset_index(drop=True)], axis=1)
            self.df_train_original = df_concat[df_concat['date'].isin(self.df_train_original['date'])]
            self.df_test_original = df_concat[df_concat['date'].isin(self.df_test_original['date'])]

        # Computed features: arbitrary callables that receive the full sorted
        # dataframe and return a same-length Series / array.  Applied after lags
        # so they can reference lag columns if needed.
        # Example entry: {'heat_deg': lambda df: (18 - df['temp']).clip(lower=0)}
        computed_features = self.data_kwargs.get('computed_features', None)
        if computed_features:
            _df = pd.concat(
                [self.df_train_original, self.df_test_original], axis=0
            ).sort_values([self.node_var, 'date']).reset_index(drop=True)
            for col_name, fn in computed_features.items():
                _df[col_name] = fn(_df).values
            _train_dates = set(self.df_train_original['date'])
            _test_dates  = set(self.df_test_original['date'])
            self.df_train_original = _df[_df['date'].isin(_train_dates)].reset_index(drop=True)
            self.df_test_original  = _df[_df['date'].isin(_test_dates)].reset_index(drop=True)

        day_cut = str(pd.to_datetime(self.df_train_original.date).max() - timedelta(days=365))
        self.day_sup_train = day_cut
        if 'day_inf_train' in self.data_kwargs.keys():
            self.day_inf_train = self.data_kwargs['day_inf_train']
        if 'day_sup_train' in self.data_kwargs.keys():
            self.day_sup_train = self.data_kwargs['day_sup_train']
        self.day_inf_val = day_cut
        if 'day_inf_val' in self.data_kwargs.keys():
            self.day_inf_val = self.data_kwargs['day_inf_val']
        if 'day_sup_val' in self.data_kwargs.keys():
            self.day_sup_val = self.data_kwargs['day_sup_val']
        if 'day_inf_test' in self.data_kwargs.keys():
            self.day_inf_test = self.data_kwargs['day_inf_test']
        if 'day_sup_test' in self.data_kwargs.keys():
            self.day_sup_test = self.data_kwargs['day_sup_test']
        
        df_train_ = extract_dataframe(self.df_train_original, day_inf=self.day_inf_train, day_sup=self.day_sup_train)
        df_val_ = extract_dataframe(self.df_train_original, day_inf=self.day_inf_val, day_sup=self.day_sup_val)
        df_test_ = extract_dataframe(self.df_test_original, day_inf=self.day_inf_test, day_sup=self.day_sup_test)

        node_int = {node_name: float(i) for i, node_name in enumerate(self.nodes)}
        for df_ in (df_train_, df_val_, df_test_):
            df_[f'{self.node_var}Int'] = df_[self.node_var].map(node_int)

        get_dummies = kwargs.get('get_dummies', True)
        dummies = None
        if ('dummies' in self.data_kwargs) and get_dummies:
            dummies = self.data_kwargs['dummies']
        self.dummies = dummies
        if self.dummies is not None:
            # The splits are DataClass's own copies: the dummies are added to them in place.
            # The categories of the training split give every split the same columns.
            ref = next((d for d in (df_train_, df_val_, df_test_) if len(d)), df_train_)
            cats = dummy_categories(ref, self.dummies)
            self.df_train = extract_dummies(df_train_, self.dummies, inplace=True, categories=cats)
            self.df_val = extract_dummies(df_val_, self.dummies, inplace=True, categories=cats)
            self.df_test = extract_dummies(df_test_, self.dummies, inplace=True, categories=cats)
        else:
            self.df_train = df_train_
            self.df_val = df_val_
            self.df_test = df_test_
            
        for df_attr in ["df_train", "df_val", "df_test"]:
            df = getattr(self, df_attr)
            # Column by column, and only the columns not yet in float32: select_dtypes and a
            # multi-column assignment each copied the whole split.
            for c, t in df.dtypes.items():
                if (pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t)) and t != np.float32:
                    df[c] = df[c].astype("float32")
            setattr(self, df_attr, df)
                        
class GraphDataset:
    """
    GraphDataset organizes time-dependent node features and targets into
    graph-structured tensors compatible with PyTorch Geometric.

    This class acts as the bridge between tabular time series data and graph neural
    network inputs. It handles:
    - feature and target extraction from the preprocessed `DataClass` object,
    - normalization per node using train-based MinMax scaling,
    - construction of temporal tensors (node × time × features),
    - association with graph topology (`edge_index`, `edge_weight`),
    - packaging of graph snapshots as `torch_geometric.data.Data` objects.

    Parameters
    ----------
    data : DataClass
        Preprocessed data container including train/val/test splits.
    period : str
        Dataset split to use, one of ``{'train', 'val', 'test'}``.
    scalers_feat : dict, optional
        Dictionary of fitted feature scalers per node (from training phase).
        Required for validation and test datasets.
    scalers_target : dict, optional
        Dictionary of fitted target scalers per node (from training phase).
    dataset_kwargs : dict, optional
        Dataset-level configuration (loaded via ``load_kwargs`` if not provided).
        Must include keys like ``'features_base'`` and ``'target_base'``.
    out_channels : int, default 1
        Number of temporal steps grouped per graph sample (sliding window width).
    **kwargs :
        Additional options such as:

        - ``graph_folder`` (str): path to saved adjacency matrices. A file ``nodes.txt`` next to
          ``W.txt``, one node name per line in the order of the rows, is compared with the nodes
          of the dataset, which are sorted by name.
        - ``adj_matrix`` (str): graph construction algorithm (default: `'space'`).
        - ``get_dummies`` (bool): whether to expand categorical dummy variables.
        - ``compact`` (bool, default False): keep the features of the block-start rows only,
          the only rows a sample reads (``x`` of sample ``b`` is row ``b * out_channels``).
          The samples, scalers and targets are unchanged bit for bit, while the feature
          memory is divided by ``out_channels``. ``X``, ``X_node`` and ``X_scaled`` are then
          not kept (the ALE of ``graphtoolbox.interpretability`` needs ``compact=False``),
          and ``dataframe`` keeps only the node, date and target columns.

    Attributes
    ----------
    dataframe : pandas.DataFrame
        Subset of data corresponding to the specified period.
    features_base : list of str
        List of input feature column names.
    feature_groups : dict or None
        Optional mapping of feature groups for grouped GNN inputs.
    target_base : str
        Name of the prediction target column.
    X_scaled : torch.Tensor
        Normalized feature tensor of shape ``[num_nodes, T, num_features]``.
    Y_scaled : torch.Tensor
        Normalized target tensor of shape ``[num_nodes, T, 1]``.
    mask_X, mask_Y : torch.BoolTensor
        Boolean masks indicating valid (non-NaN) temporal positions.
    edge_index : torch.LongTensor
        Graph connectivity in COO format for PyTorch Geometric.
    edge_weight : torch.FloatTensor
        Edge weights (typically similarities).
    pyg_data : list[torch_geometric.data.Data]
        List of graph snapshots ready for batching or iteration.
    num_nodes : int
        Number of graph nodes.
    num_node_features : int
        Number of input features per node.

    Raises
    ------
    AssertionError
        If expected columns or scalers are missing.
    ValueError
        If ``nodes.txt`` does not list the nodes of the dataset in their order.

    Examples
    --------
    >>> dataset = GraphDataset(data=data, period='train', out_channels=3)
    >>> len(dataset)
    120  # number of temporal graph snapshots
    >>> sample = dataset[0]
    >>> sample.x.shape, sample.y.shape
    (torch.Size([N, F]), torch.Size([N, 3]))
    >>> sample.edge_index.shape
    torch.Size([2, E])
    """
    def __init__(self, data, period: str, scalers_feat=None, scalers_target=None,
                 dataset_kwargs: Optional[Dict] = None,
                 out_channels: int = 1, **kwargs):

        self.data = data
        assert period in ['train', 'val', 'test'], f"{period} should be in ['train', 'val', 'test']"
        self.period = period

        self.graph_folder = kwargs.get('graph_folder', './graph_representations')
        self.folder_config = self.data.folder_config

        self.data_kwargs = self.data.data_kwargs
        if dataset_kwargs is None:
            dataset_kwargs = load_kwargs(folder_config=self.folder_config, kwargs='dataset_kwargs')
        self.dataset_kwargs = dataset_kwargs

        self.adj_matrix = kwargs.get('adj_matrix', self.dataset_kwargs.get('adj_matrix', 'space'))
        self.dataframe = getattr(self.data, f'df_{period}')
        self.nodes = np.sort(kwargs.get('nodes', self.dataframe[self.data.node_var].unique()))
        keep = self.dataframe[self.data.node_var].isin(self.nodes)
        if not (keep.all() and isinstance(self.dataframe.index, pd.RangeIndex)
                and self.dataframe.index.start == 0 and self.dataframe.index.step == 1):
            # Filtering then reset_index copied the frame twice even when every node was kept.
            self.dataframe = self.dataframe[keep].reset_index(drop=True)

        dummies = list(self.data_kwargs.get('dummies') or [])
        self.features_base = [f for f in self.dataset_kwargs['features_base'] if f not in dummies]
        if kwargs.get('get_dummies', True):
            for dummy in dummies:
                self.features_base += [c for c in self.dataframe.columns
                                       if str(c).startswith(f'{dummy}_') and c not in self.features_base]

        self.feature_groups = dataset_kwargs.get('feature_groups', None)
        if self.feature_groups:
            self._order_features_by_group()
        self.target_base = self.dataset_kwargs['target_base']

        self.scalers_feat = scalers_feat
        self.scalers_target = scalers_target

        self.out_channels = out_channels
        self.compact = bool(kwargs.get('compact', False))

        self._init_nodes()
        self._check_target_lags()
        self._check_windows()
        self._init_data()
        if self.compact:
            keep = [c for c in (self.data.node_var, f'{self.data.node_var}Int', 'date', self.target_base)
                    if c in self.dataframe.columns]
            self.dataframe = self.dataframe[keep]

    @classmethod
    def from_splits(cls, data, **options):
        """
        Training, validation and test datasets of a `DataClass`, with the scalers of the training one.

        Parameters
        ----------
        data : DataClass
            Preprocessed data container.
        **options :
            Arguments of ``GraphDataset`` shared by the three datasets, all but ``period``.
            Scalers given here replace those fitted on the training split.

        Returns
        -------
        tuple of GraphDataset
            ``(train, val, test)``, identical to three separate calls.

        Examples
        --------
        >>> train, val, test = GraphDataset.from_splits(data, graph_folder="graphs", out_channels=48)
        """
        train = cls(data, 'train', **options)
        options = {**options, 'scalers_feat': train.scalers_feat, 'scalers_target': train.scalers_target}
        return train, cls(data, 'val', **options), cls(data, 'test', **options)

    def _check_target_lags(self):
        """Refuse the lags of the target that hold its value at the forecast origin or later."""
        lag = re.compile(re.escape(str(self.target_base)) + r'_l(-\d+|0)')
        future = [f for f in self.features_base if lag.fullmatch(str(f))]
        if future:
            raise ValueError(f"Data leakage: {future[:5]} hold values of the target '{self.target_base}' that are "
                             "not known at the forecast origin. Lags of the target start at 1.")

    def _check_windows(self):
        """
        Warn when a window of ``out_channels`` rows is not a window of consecutive dates.

        Rows are cut by position, node by node. A missing date shifts the following rows, and
        a node with other dates than the rest is read at other dates in the same sample.
        A gap that falls between two windows breaks none of them and is not reported here.
        """
        H, dates = self.out_channels, self.dataframe['date']
        if not len(dates) or H < 1:
            return
        times, irregular = time_steps(dates)
        rows = times.get_indexer(_naive_times(dates))
        by_node = self.dataframe.groupby(self.data.node_var, sort=False).indices
        order = np.arange(len(times))
        other = [n for n in self.nodes if not np.array_equal(rows[by_node.get(n, [])], order)]
        problems = []
        if other:
            problems.append(f"the rows of the nodes {other[:5]}{'...' if len(other) > 5 else ''} are not the dates "
                            "of the split in order (missing, repeated or unsorted dates)")
        inside = irregular[(irregular % H != 0) & (irregular < len(times) // H * H)]
        if len(inside):
            problems.append(f"{len(np.unique(inside // H))} windows contain an irregular time step, the first between "
                            f"{times[inside[0] - 1]} and {times[inside[0]]}")
        if problems:
            warnings.warn(f"The windows of the '{self.period}' split are cut by rows and do not follow the dates: "
                          + "; ".join(problems) + ".", UserWarning, stacklevel=3)

    def _order_features_by_group(self):
        """
        Put the features in the order of ``feature_groups``.

        ``AdditiveGraphModel`` reads each group as a block of consecutive columns, in the
        order of the groups. Features that belong to no group come last. Nothing changes
        when the features already follow the groups.
        """
        ordered = []
        for group_name, names in self.feature_groups.items():
            for name in names:
                found = [name] if name in self.features_base else [f for f in self.features_base
                                                                   if f.startswith(name + '_')]
                twice = [f for f in found if f in ordered]
                if twice:
                    raise ValueError(f"[GraphDataset] {twice} listed twice in feature_groups "
                                     f"(again in '{group_name}').")
                ordered += found
        self.features_base = ordered + [f for f in self.features_base if f not in set(ordered)]

    def _init_nodes(self):
        """Initialize node count (`num_nodes`) based on the unique node identifiers."""
        self.num_nodes = len(self.nodes)

    def _init_data(self):
        """
        Initialize dataset internals:
        - set features and targets,
        - build graph connectivity,
        - prepare PyTorch Geometric data objects.
        """
        self._set_features(self.features_base)
        self._set_target(self.target_base)
        self.edge_index, self.edge_weight = self._get_edge_info()
        self._prepare_graph_data()

    def _set_features(self, features: List[str]):
        """
        Define feature variables and prepare feature tensors.

        Checks feature existence, warns against data leakage if a target is included,
        and builds the 3D tensor `[num_nodes, T, num_features]`.

        Parameters
        ----------
        features : list of str
            Names of the input feature columns.
        """
        self.features = features
        for feat in features:
            assert feat in self.dataframe.columns, f"{feat} not in dataframe."
            if feat == self.target_base:
                warnings.warn(colorama.Fore.RED + f"Data-leakage: {feat} is also the target!" + colorama.Style.RESET_ALL)

        self.num_node_features = len(self.features)
        fitted_here = self.period == 'train' and self.scalers_feat is None
        if self.compact:
            self._set_features_compact()
        else:
            self.X = self.dataframe[self.features].to_numpy()
            self.X_node = self._get_nodewise(self.features)
            self._init_feat_scalers()
            self._normalize_features()
        if fitted_here:
            self._check_erased_features()

    def _check_erased_features(self):
        """Warn when the scaling of each node erases a feature that differs between nodes only."""
        low = np.stack([self.scalers_feat[n].data_min_ for n in self.nodes])
        high = np.stack([self.scalers_feat[n].data_max_ for n in self.nodes])
        erased = (low == high).all(axis=0) & (low != low[0]).any(axis=0)
        names = [f for f, e in zip(self.features, erased) if e]
        if names:
            shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
            warnings.warn(f"Constant for each node, different between nodes: {shown}. The scaling of each node sets "
                          "them to 0, so the model cannot use them to tell the nodes apart. To keep them, append them "
                          "to `x` of each sample after the dataset is built.", UserWarning, stacklevel=2)

    def _set_features_compact(self):
        """
        Features of the block-start rows only (``compact=True``).

        For each node, the rows are those of ``_get_nodewise`` (padded with NaN to the
        longest node) taken every ``out_channels`` rows over the full blocks; the scalers
        are fitted on all the rows of the node, as in the full mode, and applied row by row,
        so the scaled values are the same.
        """
        H = self.out_channels
        by_node = self.dataframe.groupby(self.data.node_var, sort=False).indices
        lengths = {node: len(by_node.get(node, [])) for node in self.nodes}
        n_blocks = max(lengths.values()) // H if H > 0 else 0
        fit = self.period == 'train' and self.scalers_feat is None
        if fit:
            self.scalers_feat = {}
        else:
            assert self.scalers_feat is not None, 'Feature scaler not set!'
        F = len(self.features)
        starts = np.full((len(self.nodes), n_blocks, F), np.nan, dtype=np.float32)
        scaled = np.full((len(self.nodes), n_blocks, F), np.nan, dtype=np.float32)
        mask = np.zeros((len(self.nodes), n_blocks), dtype=bool)
        for i, node in enumerate(self.nodes):
            rows = by_node.get(node, np.array([], dtype=int))
            if fit:                                  # the node's rows only, never the whole frame
                values = self.dataframe.take(rows)[self.features].to_numpy()
                self.scalers_feat[node] = MinMaxScaler().fit(values[~np.isnan(values).any(axis=1)])
                del values
            first = rows[0:n_blocks * H:H]
            starts[i, :len(first)] = self.dataframe.take(first)[self.features].to_numpy()
            ok = ~np.isnan(starts[i]).any(axis=1)
            mask[i] = ok
            if ok.any():
                scaled[i, ok] = torch.tensor(self.scalers_feat[node].transform(starts[i, ok]),
                                             dtype=torch.float32).numpy()
        self.X = self.X_node = self.X_scaled = None
        self.X_node_starts = torch.from_numpy(starts)
        self.X_scaled_starts = torch.from_numpy(scaled)
        self.mask_X = torch.from_numpy(mask)

    def _set_target(self, target: str):
        """
        Define target variable and prepare target tensors.

        Parameters
        ----------
        target : str
            Name of the column to predict.
        """
        assert target in self.dataframe.columns, f"{target} not in dataframe."
        self.target = target
        self.Y = self.dataframe[self.target].to_numpy().reshape(-1, 1)
        self.Y_node = self._get_nodewise([self.target]).squeeze()
        self._init_target_scalers()
        self._normalize_targets()

    def _init_feat_scalers(self):
        """
        Fit or load feature scalers (MinMax per node).

        - During training: fits a new scaler for each node, unless scalers are
          provided (a rolling update keeps the scalers of its first window).
        - During validation/test: checks that scalers are provided.
        """
        if self.period == 'train' and self.scalers_feat is None:
            self.scalers_feat = {}
            for node in self.nodes:
                values = self.dataframe[self.dataframe[self.data.node_var] == node][self.features].values
                values = values[~np.isnan(values).any(axis=1)] 
                self.scalers_feat[node] = MinMaxScaler().fit(values)
        else:
            assert self.scalers_feat is not None, 'Feature scaler not set!'

    def _init_target_scalers(self):
        """
        Fit or load target scalers (MinMax per node).

        - During training: fits a new scaler for each node, unless scalers are
          provided (a rolling update keeps the scalers of its first window).
        - During validation/test: requires existing scalers.
        """
        if self.period == 'train' and self.scalers_target is None:
            self.scalers_target = {}
            for node in self.nodes:
                values = self.dataframe[self.dataframe[self.data.node_var] == node][self.target].values.reshape(-1, 1)
                values = values[~np.isnan(values).any(axis=1)]
                self.scalers_target[node] = MinMaxScaler().fit(values)
        else:
            assert self.scalers_target is not None, 'Target scaler not set!'
    
    def _get_nodewise(self, cols):
        """
        Convert feature columns into a node-wise padded tensor.

        Groups samples by node and pads sequences with NaNs to equal length.

        Parameters
        ----------
        cols : list of str
            Feature or target column names.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``[num_nodes, T_max, len(cols)]``.
        """
        grouped = []
        max_len = 0
        for node in self.nodes:
            values = self.dataframe[self.dataframe[self.data.node_var] == node][cols].values
            grouped.append(values)
            max_len = max(max_len, len(values))

        padded = []
        for g in grouped:
            if len(g) < max_len:
                pad_width = ((0, max_len - len(g)), (0, 0))
                g = np.pad(g, pad_width, constant_values=np.nan)
            padded.append(g)

        tensor = torch.tensor(np.stack(padded), dtype=torch.float32)  # [num_nodes, Tmax, features]
        return tensor

    def _normalize_features(self):
        """
        Normalize feature tensors per node using fitted scalers.

        Produces:
        - `X_scaled`: normalized tensor of shape `[num_nodes, T, features]`,
        - `mask_X`: boolean mask for valid (non-NaN) entries.
        """
        shape = self.X_node.shape  # (num_nodes, time, features)
        X_scaled = torch.full(shape, float('nan'), dtype=torch.float32)
        mask_X = torch.zeros((shape[0], shape[1]), dtype=torch.bool)

        for i, node in enumerate(self.nodes):
            x_node = self.X_node[i, :, :]  # [T, F]
            mask = (~torch.isnan(x_node).any(dim=1))  # [T]
            mask_X[i] = mask
            if mask.sum() > 0:
                scaled = torch.tensor(
                    self.scalers_feat[node].transform(x_node[mask, :].numpy()),
                    dtype=torch.float32
                )
                X_scaled[i, mask, :] = scaled

        self.X_scaled = X_scaled
        self.mask_X = mask_X

    def _normalize_targets(self):
        """
        Normalize target tensors per node using fitted scalers.

        Produces:
        - `Y_scaled`: normalized target tensor `[num_nodes, T, 1]`,
        - `mask_Y`: boolean mask for valid entries.
        """
        ...
        shape = self.Y_node.shape
        Y_scaled = torch.full(shape, float('nan'), dtype=torch.float32)
        mask_Y = torch.zeros_like(self.Y_node, dtype=torch.bool)

        for i, node in enumerate(self.nodes):
            y_node = self.Y_node[i, :]
            mask = (~torch.isnan(y_node))
            mask_Y[i] = mask
            if mask.sum() > 0:
                scaled = torch.tensor(
                    self.scalers_target[node].transform(y_node[mask].numpy().reshape(-1, 1)).flatten(),
                    dtype=torch.float32
                )
                Y_scaled[i, mask] = scaled

        self.Y_scaled = Y_scaled
        self.Y_node = self.Y_node.float()
        self.mask_Y = mask_Y

    def _get_edge_info(self):
        """
        Load the adjacency matrix and return its sparse representation.

        Returns
        -------
        tuple of (torch.LongTensor, torch.FloatTensor)
            Edge index and edge weights for the graph.

        Notes
        -----
        If the specified adjacency file is missing, warns and uses an identity matrix instead.
        If ``nodes.txt`` is next to it, the order of the nodes is checked.
        """
        adj_path = os.path.join(self.graph_folder, self.adj_matrix, 'W.txt')
        if not os.path.exists(adj_path):
            warnings.warn(f"No graph file at {adj_path}: the identity graph is used, so no node reads another one.",
                          UserWarning, stacklevel=2)
            return dense_to_sparse(torch.eye(self.num_nodes))
        names_path = os.path.join(self.graph_folder, self.adj_matrix, 'nodes.txt')
        if os.path.exists(names_path):
            with open(names_path, encoding='utf-8') as f:
                names = [line.strip() for line in f if line.strip()]
            nodes = [str(n) for n in self.nodes]
            if names != nodes:
                raise ValueError(f"The rows of {adj_path} do not follow the nodes of the dataset. "
                                 f"Graph: {names}. Dataset: {nodes}. Reorder the rows and columns of W.txt, or "
                                 "correct nodes.txt if only the names differ.")
        # float32, the dtype of training: float64 weights were cast at every batch.
        A = torch.tensor(np.loadtxt(adj_path, delimiter=' ', usecols=range(self.num_nodes)),
                         dtype=torch.float32)
        return dense_to_sparse(A)
    
    def _infer_group_dims(self):
        """
        Compute feature_group_dims = {group_name: num_features_in_group}.
        Called after _set_features() and before model creation.
        """

        if not self.feature_groups:
            self.feature_group_dims = None
            return

        feature_group_dims = {}

        for group_name, feature_names in self.feature_groups.items():
            count = 0

            for name in feature_names:
                # Exact feature match
                if name in self.features_base:
                    count += 1
                    continue

                # Dummy encoding expansion
                matched = [f for f in self.features_base if f.startswith(name + "_")]
                count += len(matched)

            if count == 0:
                raise KeyError(
                    f"[GraphDataset] Group '{group_name}' matched 0 features "
                    f"(check feature names or dummy expansion)."
                )

            feature_group_dims[group_name] = count

        self.feature_group_dims = feature_group_dims

    def _prepare_graph_data(self):
        """
        Prepare graph snapshots (PyG Data) for each time step.

        If feature_groups is provided:
            - builds Data.<group_name> for each group
            - still includes Data.x (all features)

        Otherwise:
            - same behavior as original.
        """

        if self.compact:
            # Sample b reads row b * out_channels, stored at position b.
            T = self.X_scaled_starts.shape[1] * self.out_channels
            X_all = self.X_scaled_starts
        else:
            T = self.X_scaled.shape[1]
            X_all = self.X_scaled
        Y_scaled = self.Y_scaled
        Y_raw = self.Y_node
        edge_index, edge_weight = self.edge_index, self.edge_weight

        group_index_map = {}
        if self.feature_groups:
            for group_name, feature_names in self.feature_groups.items():
                idxs = []

                for name in feature_names:

                    # Exact match
                    if name in self.features_base:
                        idxs.append(self.features_base.index(name))
                        continue

                    # Prefix match for dummies
                    matched = [i for i, f in enumerate(self.features_base)
                            if f.startswith(name + "_")]
                    if matched:
                        idxs.extend(matched)
                        continue

                    raise KeyError(
                        f"[GraphDataset] Feature '{name}' in group '{group_name}' "
                        f"not found among features_base."
                    )

                group_index_map[group_name] = idxs

        self.pyg_data = []

        max_start = T - self.out_channels
        if max_start < 0:
            return

        for t in range(0, max_start + 1, self.out_channels):
            start, end = t, t + self.out_channels  # always full horizon

            x_t = X_all[:, start // self.out_channels] if self.compact else X_all[:, start]  # [N, F]
            y_t = Y_scaled[:, start:end]     # [N, out_channels]
            y_raw_t = Y_raw[:, start:end]

            mask_x = (~torch.isnan(x_t)).float()
            mask_y = (~torch.isnan(y_t)).float()

            x_t = torch.nan_to_num(x_t, nan=0)
            y_t = torch.nan_to_num(y_t, nan=0)
            y_raw_t = torch.nan_to_num(y_raw_t, nan=0)

            data_kwargs = {
                "edge_index": edge_index,
                "edge_weight": edge_weight,
                "mask_X": mask_x,
                "mask_y": mask_y,
                "y_scaled": y_t,
                "y": y_raw_t,
            }

            if not self.feature_groups:
                data_kwargs["x"] = x_t
                self.pyg_data.append(Data(**data_kwargs))
                continue

            data_kwargs["x"] = x_t
            data_kwargs["all"] = x_t

            for group_name, idxs in group_index_map.items():
                data_kwargs[group_name] = x_t[:, idxs]

            data = Data(**data_kwargs)
            self.pyg_data.append(data)

        if self.feature_groups:
            self._infer_group_dims()


    def _set_adj_matrix(self, adj_matrix):
        """
        Update the adjacency matrix and rebuild the corresponding graph data.

        Parameters
        ----------
        adj_matrix : str
            Name or path of the new adjacency matrix to load.
        """
        self.adj_matrix = adj_matrix
        self.edge_index, self.edge_weight = self._get_edge_info()
        self._prepare_graph_data()

    def __getitem__(self, idx):
        """
        Retrieve a temporal graph snapshot.

        Parameters
        ----------
        idx : int
            Index of the graph snapshot (time step group).

        Returns
        -------
        torch_geometric.data.Data
            Graph object containing node features, targets, and connectivity.
        """
        return self.pyg_data[idx]

    def __len__(self):
        """
        Compute the number of graph samples in the dataset.

        Returns
        -------
        int
            Number of temporal graph windows (floor(T / out_channels)).
        """
        return len(self.pyg_data)