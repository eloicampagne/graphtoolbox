import tempfile

from fastdtw import fastdtw
from graphtoolbox.data.preprocessing import *
from graphtoolbox.models.gnn import myGNN
from graphtoolbox.training.metrics import *
from graphtoolbox.training.trainer import Trainer
from graphtoolbox.utils import GL_3SR
from graphtoolbox.utils.helper_functions import *
from scipy.linalg import pinv
from scipy.spatial.distance import pdist, squareform
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import dense_to_sparse
from tqdm import tqdm

class GraphBuilder:
    """
    Constructs graph representations from tabular or temporal datasets,
    combining feature reduction and graph construction algorithms.

    This class provides a unified interface for transforming time series or feature
    datasets into adjacency matrices suitable for graph neural networks. It can:

    - Reduce temporal or feature signals (e.g., via SVD or RESITER)
    - Build graphs based on spatial distance, correlation, precision matrices, GL-3SR,
      or dynamic time warping (DTW)
    - Optionally reuse previously computed signals or graphs from disk

    Parameters
    ----------
    graph_dataset_train : Dataset
        Dataset containing training graph data (with features, nodes, etc.).
    graph_dataset_val : Dataset
        Dataset for validation.
    graph_dataset_test : Dataset
        Dataset for testing.
    model_vgae : object, optional
        Pre-trained VGAE (Variational Graph AutoEncoder) model to initialize
        the graph builder.
    load_graph : bool, default=False
        If True, load a previously saved adjacency matrix instead of recomputing it.
    load_signal : bool, default=False
        If True, load a pre-computed reduced signal representation from disk.
    reduce_method : str, default='svd'
        Method to reduce the signal before graph construction.
        Options are ``'svd'`` or ``'resiter'``.
    folder_config : str, optional
        Path to a configuration folder (used to load positional data and parameters
        via ``load_kwargs``).
    **kwargs
        Additional keyword arguments (e.g., algorithm hyperparameters or model options).

    Attributes
    ----------
    model_vgae : object or None
        VGAE model instance, if provided.
    load_graph : bool
        Whether an existing graph should be loaded instead of generated.
    load_signal : bool
        Whether to reuse a pre-computed reduced signal.
    reduce_method : str
        Signal compared by the data-driven graphs, see :meth:`reduce_signal`:
        ``'target'`` keeps the training series of the target, standardized per node, so that ``'dtw'``,
        ``'correlation'`` and ``'precision'`` compare the series themselves;
        ``'svd'`` (default) and ``'identity'`` both keep the time average of each
        feature of the node, so the graphs then compare vectors of averages and
        no singular value decomposition is involved; ``'resiter'`` keeps the
        validation residuals of a GNN refitted on its own residual graph.
    folder_config : str or None
        Folder path containing saved positional or configuration data.
    df_pos : pandas.DataFrame or None
        Positional data for nodes (longitude, latitude) loaded from configuration.
    graph_dataset_train : Dataset
        Dataset used for training.
    graph_dataset_val : Dataset
        Dataset used for validation.
    graph_dataset_test : Dataset
        Dataset used for testing.
    dataframe : pandas.DataFrame
        The raw DataFrame from the training dataset.
    data : DataFrame-like
        The training dataset’s data container.

    Notes
    -----
    The :meth:`build_graph` method always calls :meth:`reduce_signal` before constructing
    an adjacency matrix, unless ``load_graph=True``. The resulting graph can be
    fed into GNNs (e.g., GCN, GraphSAGE).

    Examples
    --------
    >>> gb = GraphBuilder(train_set, val_set, test_set, reduce_method='svd')
    >>> W = gb.build_graph(algo='space', threshold=0.1)
    >>> W.shape
    torch.Size([N, N])
    """

    def __init__(self, graph_dataset_train, graph_dataset_val, graph_dataset_test, **kwargs):
        self.model_vgae = kwargs.get('model_vgae', None)
        self.load_graph = kwargs.get('load_graph', False)
        self.load_signal = kwargs.get('load_signal', False)
        self.reduce_method = kwargs.get('reduce_method', 'svd')
        self.folder_config = kwargs.get('folder_config', '.')
        if self.folder_config is not None:
            self.df_pos = load_kwargs(folder_config=self.folder_config, kwargs='df_pos')
        else:
            self.df_pos = None
        self.graph_dataset_train = graph_dataset_train
        self.graph_dataset_val = graph_dataset_val
        self.graph_dataset_test = graph_dataset_test
        self.dataframe = self.graph_dataset_train.dataframe
        self.data = self.graph_dataset_train.data

    def build_graph(self, algo, **kwargs):
        """
        Build or load an adjacency matrix using a specified graph construction algorithm.

        Parameters
        ----------
        algo : str
            Graph construction method. Options: ``'space'``, ``'correlation'``,
            ``'precision'``, ``'gl3sr'``, or ``'dtw'``.
        **kwargs : dict
            Algorithm-specific hyperparameters (e.g., threshold, alpha, beta).

        Returns
        -------
        torch.Tensor
            Adjacency matrix of shape (N, N).

        Raises
        ------
        NotImplementedError
            If the specified algorithm is not supported.
        """
        print(f"Algorithm to build graph: {algo}")
        if self.load_graph:
            file = os.path.join("graph_representations", algo, "W.txt")
            W = np.loadtxt(file)
            print(f"Loaded graph file {file}.")
        else:
            # The spatial graph reads the positions only.
            Y = np.zeros((1, 1)) if algo == "space" else np.asarray(self.reduce_signal(**kwargs), float)
            bad_mask = ~np.isfinite(Y)
            if bad_mask.any():
                print(f"[GraphBuilder] Warning: found {bad_mask.sum()} non-finite entries in Y, setting to 0.")
                Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
            N = self.graph_dataset_train.num_nodes
            if algo == "space":
                W = self._space_graph(kwargs.get("threshold", 0.0))
            elif algo == "correlation":
                corr = 1 - np.corrcoef(Y)
                bandwidth = np.median(corr)
                W = get_exponential_similarity(corr, bandwidth=bandwidth, threshold=0.0)
            elif algo == "precision":
                cov = np.cov(Y)
                # guard again in case cov picks up numerical issues
                if not np.isfinite(cov).all():
                    print("[GraphBuilder] Warning: non-finite entries in cov, nan_to_num.")
                    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
                prec = pinv(cov)
                # Partial correlation of two nodes given the others: -P_ij / sqrt(P_ii P_jj).
                scale = np.sqrt(np.clip(np.diag(prec), 1e-300, None))
                partial = np.clip(-prec / np.outer(scale, scale), -1.0, 1.0)
                np.fill_diagonal(partial, 1.0)
                dist = 1 - partial
                W = get_exponential_similarity(dist, bandwidth=np.median(dist), threshold=0.0)
            elif algo == "gl3sr":
                a = kwargs.get("a", 0.98)
                alpha = kwargs.get("alpha", 1e-4)
                beta = kwargs.get("beta", 1500)
                gl3sr = GL_3SR.FGL_3SR(trace=N, beta=beta, alpha=alpha,
                                       maxit=100, verbose=True, cv_crit=1e-11)
                gl3sr.fit(Y.astype(np.double))
                X, H, lbd, err = gl3sr.get_coeffs()
                Lpred = X.dot(np.diag(lbd)).dot(X.T)
                Wpred = np.diag(np.diag(Lpred)) - Lpred
                Wpred = (Wpred + Wpred.T) / 2
                W = a * np.eye(N) + (1 - a) * Wpred
            elif algo == "dtw":
                l2_norm = lambda x, y: (x - y) ** 2
                mat = np.zeros((N, N), dtype=float)
                for i in tqdm(range(N)):
                    for k in range(N - i):
                        j = k + i
                        a, b = Y[i], Y[j]
                        distance, _ = fastdtw(a, b, dist=l2_norm)
                        mat[i, j] += distance
                mat += mat.T
                bandwidth = np.median(mat)
                W = get_exponential_similarity(mat, bandwidth=bandwidth, threshold=0.0)
            else:
                raise NotImplementedError(f"Algorithm {algo} not implemented.")
        return torch.tensor(W)

    def reduce_signal(self, **kwargs):
        """
        Compute or load a reduced signal representation from the dataset.
        
        Parameters
        ----------
        **kwargs : dict
            Method-specific parameters (e.g., ``k_max``, ``model_base``, ``num_epochs``).

        Returns
        -------
        np.ndarray
            Reduced feature matrix of shape (num_nodes, num_features).
        """
        if self.load_signal:
            file = os.path.join("signal_representations", self.reduce_method, "Y.txt")
            reduced_signal = np.loadtxt(file)
            print(f"Loaded signal file {file}.")
        else:
            if self.reduce_method.lower() in ("svd", "identity"):
                reduced_signal = np.concatenate([
                    v.mean(axis=0, keepdims=True) if len(v) else np.zeros((1, v.shape[1]))
                    for v in self._node_values(self.graph_dataset_train.features)
                ], axis=0)
            elif self.reduce_method.lower() == "target":
                series = [v[:, 0].astype(float) for v in self._node_values([self.graph_dataset_train.target_base])]
                if len({len(v) for v in series}) != 1:
                    raise ValueError("reduce_method='target' needs the same dates for every node.")
                reduced_signal = np.stack(series)
                reduced_signal = reduced_signal[:, np.isfinite(reduced_signal).all(axis=0)]
                # One scale for every node: DTW then compares shapes, not consumption levels.
                reduced_signal -= reduced_signal.mean(axis=1, keepdims=True)
                reduced_signal /= np.maximum(reduced_signal.std(axis=1, keepdims=True), 1e-12)
            elif self.reduce_method.lower() == "resiter":
                reduced_signal = self._residual_iteration(**kwargs)
            else:
                raise NotImplementedError(f"Reduction method {self.reduce_method} not implemented.")
        return reduced_signal

    def _node_values(self, columns):
        """Training rows of each node, in the order of the nodes of the dataset."""
        node_var = self.data.node_var
        return [self.dataframe.loc[self.dataframe[node_var] == node, columns].to_numpy()
                for node in self.graph_dataset_train.nodes]

    def _space_graph(self, threshold=0.0):
        """Gaussian kernel of the geodesic distance between the nodes, with self-loops."""
        if self.df_pos is None or len(self.df_pos) == 0:
            raise ValueError("The spatial graph needs `df_pos` in the config.py of folder_config.")
        dist = pdist(self.df_pos[["LONGITUDE", "LATITUDE"]].to_numpy(), metric=get_geodesic_distance)
        W = squareform(get_exponential_similarity(dist, np.median(dist), threshold))
        return W + np.eye(self.graph_dataset_train.num_nodes)

    def _residual_iteration(self, k_max=10, threshold=0.71, model_base="sage", hidden_channels=128,
                            num_layers=3, num_epochs=10, batch_size=32, lr=1e-3, **_):
        """
        Validation residuals of a GNN whose graph is refitted on its own residuals.

        The first graph is spatial; each later one holds the positive correlations of the
        residuals of the previous step. The graphs of the datasets are restored at the end.
        """
        convs = {"sage": (SAGEConv, {"project": True}), "gcn": (GCNConv, {})}
        if model_base.lower() not in convs:
            raise NotImplementedError("Only GCN and SAGE are implemented!")
        conv, conv_kwargs = convs[model_base.lower()]
        train, val = self.graph_dataset_train, self.graph_dataset_val
        model = myGNN(in_channels=train.num_node_features, num_layers=num_layers,
                      hidden_channels=hidden_channels, out_channels=train.out_channels,
                      conv_class=conv, conv_kwargs=conv_kwargs)
        saved = [(ds, ds.edge_index, ds.edge_weight) for ds in (train, val)]
        W = self._space_graph(threshold)
        try:
            for _k in range(k_max):
                edge_index, edge_weight = dense_to_sparse(torch.tensor(W, dtype=torch.float32))
                for ds in (train, val):
                    ds.edge_index, ds.edge_weight = edge_index, edge_weight
                    ds._prepare_graph_data()
                trainer = Trainer(model=model, dataset_train=train, dataset_val=val, dataset_test=val,
                                  batch_size=batch_size, reconcile=False,
                                  model_kwargs={"lr": lr, "num_epochs": num_epochs})
                with tempfile.TemporaryDirectory() as tmp:
                    pred, target, *_rest = trainer.train(force_training=True,
                                                         saving_directory=os.path.join(tmp, "resiter"))
                residuals = (target.cpu() - pred.cpu()).numpy()
                W_next = np.clip(np.nan_to_num(np.corrcoef(residuals)), 0.0, None)
                print(f"distance between matrices: {np.linalg.norm(W_next - W)}")
                W = W_next
        finally:
            for ds, edge_index, edge_weight in saved:
                ds.edge_index, ds.edge_weight = edge_index, edge_weight
                ds._prepare_graph_data()
        return residuals
