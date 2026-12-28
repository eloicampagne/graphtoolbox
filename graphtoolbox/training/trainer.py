import copy
import hashlib
import json
import re
import tempfile
import time
import warnings
from inspect import signature
from graphtoolbox.data.dataset import GraphDataset
import graphtoolbox.training.metrics as _metrics
from graphtoolbox.utils.helper_functions import *
from graphtoolbox.utils.reproducibility import dataset_fingerprints, environment, loader_generator, peak_memory_mb, plain, set_seed, write_json
from graphtoolbox.utils.visualizations import *
import numpy as np
import os
import torch
from torch_geometric.loader import DataLoader as PyGDataLoader
from tqdm import tqdm
from typing import List, Tuple, Type, Union


def _resolve_device() -> torch.device:
    """Resolve the training device.

    The ``GRAPHTOOLBOX_DEVICE`` environment variable takes precedence (e.g.
    ``GRAPHTOOLBOX_DEVICE=cpu``); otherwise the fallback order is CUDA, then
    MPS, then CPU. On small graphs (tens of nodes) CPU is often faster than
    MPS because kernel-launch overhead dominates; use ``set_device('cpu')``
    or the environment variable to override in that regime.
    """
    env = os.environ.get("GRAPHTOOLBOX_DEVICE")
    if env:
        return torch.device(env)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = _resolve_device()


def set_device(device) -> torch.device:
    """Override the device used by trainers created afterwards.

    Parameters
    ----------
    device : str or torch.device
        Target device, e.g. ``'cpu'``, ``'cuda'``, ``'mps'``.

    Returns
    -------
    torch.device
        The resolved device now in effect.
    """
    global DEVICE
    DEVICE = torch.device(device)
    return DEVICE
class EarlyStopping:
    """
    Implements early stopping to terminate training when validation loss stops improving.

    Parameters
    ----------
    patience : int, default=10
        Number of epochs with no improvement after which training will be stopped.
    min_delta : float, default=0.0
        Minimum change in validation loss to qualify as an improvement.

    Attributes
    ----------
    counter : int
        Number of consecutive epochs without improvement.
    best_loss : float
        Lowest recorded validation loss.
    early_stop : bool
        Whether the early stopping condition has been met.

    Examples
    --------
    >>> stopper = EarlyStopping(patience=5, min_delta=0.01)
    >>> for epoch in range(100):
    ...     val_loss = compute_validation_loss()
    ...     stopper(val_loss)
    ...     if stopper.early_stop:
    ...         print("Stopped early at epoch", epoch)
    """
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        """
        Update early stopping state with the latest validation loss.

        Parameters
        ----------
        val_loss : float
            Current validation loss for this epoch.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

def _checkpoint_file(directory: str) -> Optional[str]:
    """Weights file of a checkpoint folder, or None."""
    if not os.path.isdir(directory):
        return None
    files = sorted(f for f in os.listdir(directory) if f.endswith('.params'))
    return os.path.join(directory, files[-1]) if files else None


def _clear_checkpoints(directory: str) -> None:
    """Remove the weights files of a folder; other files are left alone."""
    for f in os.listdir(directory):
        if f.endswith('.params'):
            os.remove(os.path.join(directory, f))


def _settings_file(directory: str) -> str:
    """File, next to the checkpoint folder, that holds the settings of its training."""
    return os.path.normpath(directory) + '.json'


def _read_settings(directory: str) -> Tuple[Optional[Dict], Optional[Dict]]:
    """Settings and environment of the training of a checkpoint, None when not recorded."""
    try:
        with open(_settings_file(directory)) as f:
            settings = json.load(f)
    except (OSError, ValueError):
        return None, None
    settings.pop('cost', None)
    return settings, settings.pop('environment', None)


def _read_cost(directory: str) -> Dict:
    """Cost of the training of a checkpoint, empty when not recorded."""
    try:
        with open(_settings_file(directory)) as f:
            return json.load(f).get('cost', {})
    except (OSError, ValueError):
        return {}


def _unverified(known: Optional[Dict], settings: Dict) -> Optional[str]:
    """Why a checkpoint cannot be tied to the current graph and data, or None when it is."""
    if known is None or 'fingerprints' not in known:
        return "does not record the fingerprints of its graph and data (interrupted training, or written before GraphToolbox 0.3.5)"
    changed = [k for k, v in settings['fingerprints'].items() if known['fingerprints'].get(k) != v]
    return f"was trained with other values of the {' and the '.join(changed)}" if changed else None


class Trainer:
    """
    Train, validate, and evaluate a graph neural network model on temporal graph datasets.

    This class handles the full training loop, including:
    - batched training with PyTorch Geometric loaders,
    - validation and early stopping,
    - checkpointing and loss tracking,
    - optional attention collection and saving,
    - optional per-group outputs for additive models (sum to final prediction),
    - inference and hierarchical reconciliation (MinT).

    Parameters
    ----------
    model : torch.nn.Module
        Graph neural network model to train.
    dataset_train : GraphDataset
        Training dataset.
    dataset_val : GraphDataset
        Validation dataset.
    dataset_test : GraphDataset
        Test dataset.
    batch_size : int
        Number of graph samples per batch.
    model_kwargs : dict, optional
        Dictionary of model hyperparameters (loaded from config if None).
    reconcile : bool, default=True
        Whether to apply MinT reconciliation to predictions.
    **kwargs :
        Optional keyword-only arguments:
            - edge_index (torch.Tensor[2, E])
            - edge_weight (torch.Tensor[E]) or None
            - return_attention (bool): collect attention during validation/test.
            - return_group_outputs (bool): ask additive models to return group-wise contributions.
            - lam_reg: removed in 0.3.1. Its penalty compared rows of the batch that were not
              nodes and pulled the forecasts of all nodes toward each other; a nonzero value
              raises an error. Use lam_national to penalize the error of the national sum.
            - reconcile_covariance ({"diag", "shrink"}, default "diag"): estimator of the MinT
              weight matrix from the validation errors of the nodes and of the top level. "diag"
              keeps their variances (WLS); "shrink" keeps the full error covariance, shrunk toward
              its diagonal with the intensity of Schafer and Strimmer (see
              graphtoolbox.training.reconciliation).
            - top_level_covariates (bool, default True): the top-level model fitted for MinT
              also reads the national mean of the covariates of the dataset at each step
              (weather and calendar indicators, without lagged or lead columns).
            - lam_national (float): weight of the squared error of the national sum, added to
              the per-node loss. The nodes enter the sum with the slopes of their target
              scalers, so that it is the error of the summed forecast in target units, up to
              one constant; the per-node loss ignores the covariance of the node errors,
              which the national error depends on.
            - seed (int): seeds the global generators and the training loader. The
              initial weights are drawn when the model is built, so seed them with
              graphtoolbox.utils.set_seed before building it.
            - deterministic (bool): with seed, request deterministic kernels (CPU, CUDA).
            - fused_adam (bool): fused Adam kernel, faster but not bitwise equal to
              the default one (see graphtoolbox.utils.helper_functions.make_adam).
              Default False.

    Attributes
    ----------
    is_trained : bool
        Whether the model has been trained.
    cost : dict
        Set by ``train`` and stored with the checkpoint: ``parameters``, ``epochs`` run,
        ``training_seconds`` (validation included), ``seconds_per_epoch``,
        ``inference_ms`` (one forecast of all nodes, reconciliation included) and
        ``peak_memory_mb`` (see ``graphtoolbox.utils.reproducibility.peak_memory_mb``).
        For a reloaded checkpoint, the values are those of its training, except
        ``inference_ms``, measured again.
    train_loader, val_loader, test_loader : PyGDataLoader
        Dataloaders for training, validation, and test.
    saving_directory : str
        Path to saved model checkpoints.
    S, G, P : torch.Tensor
        Matrices for hierarchical MinT reconciliation.
    nodes : list[str]
        Node names (order used by the model).
    num_nodes : int
        Number of base nodes.

    Notes
    -----
    When the model class name is 'AdditiveGraphModel' and return_group_outputs is not set,
    Trainer will auto-enable group output collection.
    """
    def __init__(self, model, dataset_train, dataset_val, dataset_test, batch_size,
                 model_kwargs: Optional[Dict] = None, reconcile: bool = True,
                 top_forecasts_train: Optional[torch.Tensor] = None,
                 top_forecasts_val: Optional[torch.Tensor] = None,
                 top_forecasts_test: Optional[torch.Tensor] = None,
                 top_level_model: Optional[str] = 'ridge',
                 **kwargs):
        self.edge_index = kwargs.get('edge_index', None)
        self.edge_weight = kwargs.get('edge_weight', None)
        self.return_attention = kwargs.get('return_attention', False)
        self.return_group_outputs = kwargs.get('return_group_outputs', False)
        if kwargs.get('lam_reg', 0):
            raise ValueError("lam_reg was removed in 0.3.1: its penalty compared rows of the batch "
                             "that were not nodes. Use lam_national to penalize the national error.")
        self.reconcile_covariance = kwargs.get('reconcile_covariance', 'diag')
        if self.reconcile_covariance not in ('diag', 'shrink'):
            raise ValueError("reconcile_covariance must be 'diag' or 'shrink'.")
        self.top_level_covariates = bool(kwargs.get('top_level_covariates', True))
        self.lam_national = float(kwargs.get('lam_national', 0) or 0)
        self._national_w = None
        self.loss_fn = kwargs.get('loss_fn', 'mse')  # 'mse' or 'nmae'
        self.fused_adam = kwargs.get('fused_adam', False)
        # The model is built before the Trainer, so this seed fixes the batch
        # order, dropout and the internal fits below, not the initial weights:
        # call set_seed() before building the model for those.
        self.seed = kwargs.get('seed', None)
        # Read before set_seed below: the seed with which the weights were drawn.
        self.init_seed = getattr(model, 'init_seed', torch.initial_seed())
        if self.seed is not None:
            set_seed(self.seed, deterministic=kwargs.get('deterministic', False))

        self.model = model.to(DEVICE)
        self.dataset_train = dataset_train
        self.dataset_val = dataset_val
        self.dataset_test = dataset_test
        self.reconcile = reconcile
        self.nodes = self.dataset_train.nodes
        self.num_nodes = self.dataset_train.num_nodes
        self.folder_config = dataset_train.data.folder_config

        self.top_forecasts_train = top_forecasts_train.to(DEVICE) if top_forecasts_train is not None else None
        self.top_forecasts_val = top_forecasts_val.to(DEVICE) if top_forecasts_val is not None else None
        self.top_forecasts_test = top_forecasts_test.to(DEVICE) if top_forecasts_test is not None else None

        dataset_kwargs = dataset_train.dataset_kwargs
        if dataset_kwargs is None:
            dataset_kwargs = load_kwargs(folder_config=self.folder_config, kwargs='dataset_kwargs')
        self.dataset_kwargs = dataset_kwargs

        if model_kwargs is None:
            model_kwargs = load_kwargs(folder_config=self.folder_config, kwargs='model_kwargs')
        self.model_kwargs = model_kwargs
        self.is_trained = False

        self.batch_size = batch_size
        self.train_loader = PyGDataLoader(dataset_train, batch_size=self.batch_size, shuffle=True,
                                          generator=loader_generator(self.seed))
        self.val_loader = PyGDataLoader(dataset_val, batch_size=self.batch_size, shuffle=False)
        self.test_loader = PyGDataLoader(dataset_test, shuffle=False, drop_last=False)

        self._build_summing_matrix()
        # Use identity W at init (model not yet trained); recomputed with error covariance after training.
        self._compute_min_trace_projection(W=torch.eye(self.S.shape[0], device=DEVICE))

        if self.reconcile:
            if any(f is not None for f in [self.top_forecasts_train, self.top_forecasts_val, self.top_forecasts_test]):
                print("[Trainer] Using external top-level forecasts for MinT reconciliation.")
            elif top_level_model is not None:
                self._fit_top_level_model(top_level_model)

    def train(self, **kwargs) -> Tuple:
        """
        Train the model and optionally evaluate during training.

        Supports early stopping, checkpoint saving, attention visualization and
        (for additive models) returning per-group outputs.

        Parameters
        ----------
        num_epochs : int, optional
            Number of epochs to train (default: from model_kwargs).
        optimizer : torch.optim.Optimizer, optional
            Optimizer (default: Adam with model_kwargs['lr'], 1e-3 if absent).
        patience : int, default=20
            Early stopping patience.
        min_delta : float, default=0.0
            Minimum delta to count as improvement.
        force_training : bool, default=False
            If True, retrains from scratch even if a checkpoint exists.
            If False (default), the trainer first looks for a completed
            checkpoint at the requested epoch count and loads it directly.
            When only a shorter checkpoint is found (e.g. 100 epochs exist
            but 200 are requested), training resumes from that checkpoint
            for the remaining epochs without restarting from scratch.
            The settings of a training (learning rate, loss, seed, patience,
            arguments of the model, features, dates, fingerprints of the graph and of the training and
            validation data...) are written next to its folder, with the versions,
            the device and the number of threads. In the default folder, a checkpoint
            trained with other settings, without fingerprints or interrupted is neither
            loaded nor overwritten: the run gets a folder of its own. A checkpoint trained in
            another environment is loaded with a warning.
        saving_directory : str, optional
            Folder to store model weights. An existing checkpoint is loaded from it,
            with a warning when its settings differ. It raises an error when the values
            of the graph or of the data differ, or when their fingerprints are missing.
        allow_unverified : bool, default=False
            If True, such a checkpoint is loaded with a warning, for instance to
            forecast new data with stored weights.
        plot_loss : bool, optional
            If True, plots training/validation curves.
        dynamic_graph : bool, optional
            Enable dynamic adjacency matrix updates per epoch.
        save : bool, optional
            If True, saves attention maps.

        Returns
        -------
        Tuple
            If return_attention is False and return_group_outputs is False:
                (preds, targets, edge_index, edge_weight)
            If return_attention is True:
                (preds, targets, edge_index, attention_mats)
            If return_group_outputs is True and return_attention is False:
                (preds, targets, edge_index, edge_weight, group_outputs)
            If both are True:
                (preds, targets, edge_index, attention_mats, group_outputs)

            Where:
            - preds : torch.Tensor[num_nodes, T] in original units (reconciled if enabled)
            - targets : torch.Tensor[num_nodes, T] in original units
            - attention_mats : dict[str, list[torch.Tensor]] if collected
            - group_outputs : dict[str, torch.Tensor[num_nodes, T]] if collected
        
        Notes
        -----
        - Adds lam_national times the squared error of the national sum when it is set.
        - Uses early stopping with best-checkpoint saving.
        """
        self.num_epochs = kwargs.get('num_epochs', self.model_kwargs['num_epochs'])
        optimizer = kwargs.get('optimizer') or make_adam(self.model.parameters(), lr=self.model_kwargs.get('lr', 1e-3),
                                                             fused=self.fused_adam)
        force_training = kwargs.get('force_training', False)
        patience = kwargs.get('patience', 20)
        min_delta = kwargs.get('min_delta', 0.0)
        self.dynamic_graph = kwargs.get('dynamic_graph', False)
        save = kwargs.get('save', False)

        # Auto-enable group outputs for additive model if not explicitly set
        if (self.model.__class__.__name__ == 'AdditiveGraphModel') and not getattr(self, 'return_group_outputs', False):
            self.return_group_outputs = True
        
        early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)

        if hasattr(self.model, 'conv_class'):
            self.model_name = self.model.conv_class.__name__
        else:
            self.model_name = self.model.__class__.__name__
        self.hidden_channels = self.model.hidden_channels
        self.num_layers = self.model.num_layers
        self.adj_matrix = self.dataset_train.adj_matrix
        Lattention_mat = []
        try:
            self.heads = self.model.heads
        except:
            self.heads = 0
        explicit_directory = kwargs.get('saving_directory') is not None
        saving_directory = kwargs.get('saving_directory',
                                    f'./checkpoints/{self.model_name}_{self.adj_matrix}/batch{self.batch_size}_hidden{self.hidden_channels}_layers{self.num_layers}_epochs{self.num_epochs}')
        saving_directory = os.fspath(saving_directory)
        # Multi-head convolutions change architecture (and state-dict shapes) with
        # the head count, so encode it in the checkpoint path. Without this a
        # heads=4 run would resolve to the heads=1 checkpoint, either loading the
        # wrong weights silently or failing on a shape mismatch. Only convolutions
        # that actually take a 'heads' argument get the suffix, so non-attention
        # checkpoints keep their existing paths.
        _conv_cls = getattr(self.model, 'conv_class', None)
        if _conv_cls is not None:
            try:
                _supports_heads = 'heads' in signature(_conv_cls).parameters
            except (ValueError, TypeError):
                _supports_heads = False
            if _supports_heads:
                saving_directory += f'_heads{self.heads}'
        if hasattr(self.model, 'conv_kwargs'):
                for k, v in self.model.conv_kwargs.items():
                    saving_directory += f'_{k}{v}'
        settings = self._training_settings(optimizer, patience, min_delta)
        retrain = force_training
        if not force_training and _checkpoint_file(saving_directory):
            known, _ = _read_settings(saving_directory)
            reason = _unverified(known, settings)
            if reason and kwargs.get('allow_unverified', False):
                warnings.warn(f"The checkpoint of {saving_directory} {reason}. It is loaded (allow_unverified=True).")
            elif reason and explicit_directory:
                raise ValueError(f"The checkpoint of {saving_directory} {reason}. Use force_training=True to retrain "
                                 "and replace it, or allow_unverified=True to load it.")
            elif explicit_directory:
                if known != settings:
                    changed = sorted(k for k in set(known) | set(settings) if known.get(k) != settings.get(k))
                    warnings.warn(f"The checkpoint of {saving_directory} was trained with other settings "
                                  f"({', '.join(changed)}). It is loaded; use force_training=True to retrain.")
            elif known != settings:
                digest = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
                own = saving_directory + f'_cfg{digest}'
                if reason and _checkpoint_file(own) is None:
                    warnings.warn(f"The checkpoint of {saving_directory} {reason}. It is not used: "
                                  f"this run is stored in {own}.")
                saving_directory = own
                # Weights without their settings are those of an interrupted training.
                retrain = _read_settings(own)[0] != settings
        self.saving_directory = saving_directory
        env = environment(DEVICE)

        # Resume from a partial checkpoint (fewer epochs, same other hyperparams)
        start_epoch = 0
        if not force_training and _checkpoint_file(saving_directory) is None:
            parent_dir = os.path.dirname(saving_directory)
            dir_name   = os.path.basename(saving_directory)
            m = re.match(r'^(.*_epochs)(\d+)(.*?)$', dir_name)
            if m and os.path.isdir(parent_dir):
                prefix, target_epochs, suffix = m.group(1), int(m.group(2)), m.group(3)
                candidates = []
                for d in os.listdir(parent_dir):
                    dm = re.match(rf'^{re.escape(prefix)}(\d+){re.escape(suffix)}$', d)
                    if dm:
                        n = int(dm.group(1))
                        full = os.path.join(parent_dir, d)
                        if n < target_epochs and _read_settings(full)[0] == settings and _checkpoint_file(full):
                            candidates.append((n, full))
                if candidates:
                    best_n, best_path = max(candidates, key=lambda x: x[0])
                    ckpt = _checkpoint_file(best_path)
                    print(f"Resuming from {best_n}-epoch checkpoint: {ckpt}")
                    self._warn_environment(best_path, env)
                    self.model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
                    start_epoch = best_n

        trained = True
        if retrain or _checkpoint_file(saving_directory) is None:
            print("Training model...")
            os.makedirs(saving_directory, exist_ok=True)
            # The settings go first and come back last: an interruption leaves weights
            # without settings, never with those of an earlier training.
            if os.path.exists(_settings_file(saving_directory)):
                os.remove(_settings_file(saving_directory))
            _clear_checkpoints(saving_directory)
            train_losses = []
            val_losses = []
            best_loss = float('inf')
            num_epochs_final = self.num_epochs
            if DEVICE.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(DEVICE)
            started = time.perf_counter()
            for epoch in tqdm(range(start_epoch, self.num_epochs)):
                params_filename = 'epoch{}.params'.format(epoch)
                train_loss = self._run_epoch(optimizer, 'train', self.train_loader, return_attention=False)
                if self.return_attention:
                    val_loss, attention_mat = self._run_epoch(optimizer, 'eval', self.val_loader, return_attention=self.return_attention)
                    Lattention_mat.append(attention_mat)
                else:
                    val_loss = self._run_epoch(optimizer, 'eval', self.val_loader)
                train_losses.append(train_loss)
                val_losses.append(val_loss)

                if val_loss < best_loss:
                    best_loss = val_loss
                    _clear_checkpoints(saving_directory)
                    torch.save(self.model.state_dict(), os.path.join(saving_directory, params_filename))

                early_stopping(val_loss)
                if early_stopping.early_stop:
                    print(f"Early stopping at epoch {epoch}")
                    num_epochs_final = epoch + 1
                    break

            seconds, epochs = time.perf_counter() - started, len(train_losses)
            self.cost = {'parameters': sum(p.numel() for p in self.model.parameters()), 'epochs': epochs,
                         'training_seconds': seconds, 'seconds_per_epoch': seconds / epochs if epochs else None,
                         'peak_memory_mb': peak_memory_mb(DEVICE)}
            write_json(_settings_file(saving_directory), {**settings, 'environment': env, 'cost': self.cost})

            # Reload the best checkpoint. The model in memory is at the last epoch, not the best.
            self.model.load_state_dict(torch.load(_checkpoint_file(saving_directory), map_location=DEVICE))

            if kwargs.get('plot_loss', False):
                plot_losses(num_epochs_final, train_losses, val_losses, start_epoch=start_epoch)
        else:
            print("Loading pretrained model.")
            self._warn_environment(saving_directory, env)
            self.cost = _read_cost(saving_directory)
            trained = False
            self.model.load_state_dict(torch.load(_checkpoint_file(saving_directory), map_location=DEVICE))

        # Refit WLS projection with validation error variances (diagonal covariance).
        # Diagonal W is always invertible and naturally downweights a noisy top-level
        # model without requiring the full, often near-singular, covariance matrix.
        if self.reconcile:
            _W = self._compute_validation_error_covariance()
            self._compute_min_trace_projection(W=_W)

        self.batch_size_save = kwargs.get('batch_size_save', self.batch_size)
        self.test_loader = PyGDataLoader(self.dataset_test, shuffle=False, drop_last=False)
        if self.return_attention and save:
            self.val_loader = PyGDataLoader(self.dataset_val, batch_size=self.batch_size_save, shuffle=False)
            self.train_loader = PyGDataLoader(self.dataset_train, batch_size = self.batch_size_save, shuffle=False)
            _ = self._run_epoch(optimizer, 'eval', self.train_loader, return_attention=self.return_attention, save=True, dataset_name='train')
            _ = self._run_epoch(optimizer, 'eval', self.val_loader, return_attention=self.return_attention, save=True, dataset_name='val')
            _ = self._run_epoch(optimizer, 'eval', self.test_loader, return_attention=self.return_attention, save=True, dataset_name='test')

        started = time.perf_counter()
        _, preds, targets = self._predict(self.test_loader, split='test')
        if len(self.dataset_test):
            self.cost['inference_ms'] = 1000 * (time.perf_counter() - started) / len(self.dataset_test)
        if trained:
            write_json(_settings_file(saving_directory), {**settings, 'environment': env, 'cost': self.cost})
        output_groups = getattr(self, 'group_outputs_test', None) if self.return_group_outputs else None

        self.is_trained = True
        if self.return_attention:
            self.return_attention = False
            if self.return_group_outputs:
                return (preds, targets, self.edge_index, Lattention_mat, output_groups)
            else:
                return (preds, targets, self.edge_index, Lattention_mat)
        else:
            if self.return_group_outputs:
                return (preds, targets, self.edge_index, self.edge_weight, output_groups)
            else:
                return (preds, targets, self.edge_index, self.edge_weight)

    @staticmethod
    def _warn_environment(directory: str, env: Dict) -> None:
        """Warn when a checkpoint was trained in another environment. It stays valid."""
        known = _read_settings(directory)[1]
        if known is None:
            return                                  # an unverified checkpoint, already signalled
        changed = [f"{k}: {known.get(k)} -> {v}" for k, v in env.items() if known.get(k) != v]
        if changed:
            warnings.warn(f"The checkpoint of {directory} was trained in another environment ({', '.join(changed)}). "
                          "It is loaded; a new training may give other forecasts.")

    def _training_settings(self, optimizer, patience, min_delta) -> Dict:
        """What a checkpoint depends on, besides the epoch count, which names its folder."""
        ds = self.dataset_train
        frame = getattr(ds, 'dataframe', None)
        dates = frame['date'] if frame is not None and 'date' in frame.columns else None
        settings = {
            'model': self.model.__class__.__name__, 'conv': self.model_name,
            'model_config': getattr(self.model, 'init_config', None) or repr(self.model),
            'conv_kwargs': dict(getattr(self.model, 'conv_kwargs', None) or {}),
            'hidden_channels': self.hidden_channels, 'num_layers': self.num_layers, 'heads': self.heads,
            'batch_size': self.batch_size, 'lr': [g['lr'] for g in optimizer.param_groups],
            'optimizer': optimizer.__class__.__name__,
            'optimizer_options': [{k: g[k] or 0 for k in ('betas', 'eps', 'weight_decay', 'momentum', 'dampening',
                                                          'alpha', 'amsgrad', 'nesterov', 'fused') if k in g}
                                  for g in optimizer.param_groups],
            'loss_fn': self.loss_fn,
            'lam_national': self.lam_national, 'patience': patience, 'min_delta': min_delta,
            'seed': self.seed, 'init_seed': self.init_seed, 'adj_matrix': self.adj_matrix, 'target': getattr(ds, 'target_base', None),
            'features': list(ds.features), 'out_channels': ds.out_channels, 'samples': len(ds),
            'dates': None if dates is None or dates.empty else [str(dates.min()), str(dates.max())],
            # The test split does not count: the weights do not depend on it.
            'fingerprints': dataset_fingerprints(ds, self.dataset_val),
        }
        return json.loads(json.dumps(plain(settings)))

    def _run_epoch(self, optimizer, mode: str, loader: PyGDataLoader, return_attention: bool = False, save: bool = False, dataset_name: str = 'test') -> float:
        """
        Run a single training or evaluation epoch.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            Optimizer used for parameter updates (only when mode='train').
        mode : {'train', 'eval'}
            Whether to update weights or evaluate.
        loader : PyGDataLoader
            DataLoader providing batched graph data.
        return_attention : bool, default=False
            Whether to collect and return attention weights.
        save : bool, default=False
            Whether to save attention maps on disk.
        dataset_name : str, default='test'
            Dataset label for saved outputs.

        Returns
        -------
        float or (float, dict)
            - If return_attention is False: average epoch loss (float).
            - If return_attention is True: (average loss, dict of aggregated attention).

        Notes
        -----
        - Converts batch attributes ['x','y_scaled','y','edge_weight','mask_y'] to float32 on DEVICE.
        - Loss = MSE over masked targets + lam_national * squared error of the national sum.
        - For additive models with attention, averages attention across batches in eval.
        """
        assert mode in ['train', 'eval']
        num_nodes = self.dataset_train.num_nodes
        self.model.train() if mode == 'train' else self.model.eval()
        # Batch losses stay on the device and are read once per epoch (epoch_mean):
        # a .item() per batch would wait for the accelerator at every step.
        batch_losses, batch_sizes = [], []
        has_nan, has_empty = self._batch_guards(loader.dataset)

        if save: 
            save_path = f"./attention_matrix/{self.model_name}_{self.adj_matrix}/{dataset_name}_batch{self.batch_size}_hidden{self.hidden_channels}_layers{self.num_layers}_epochs{self.num_epochs}_heads{self.heads}"
            self.save_path_MA = save_path
            if not os.path.exists(save_path):
                os.makedirs(save_path, exist_ok=True)
            clean_dir(save_path)

        tot_dict_attention = None
        attention_batches = 0

        # TODO: add dynamic graph condition
        # Gradients only in training: evaluation without them builds no autograd
        # graph, which saves memory and the time to record it.
        with torch.set_grad_enabled(mode == 'train'):
            for i, batch in enumerate(loader):
                for attr in ['x', 'y_scaled', 'y', 'edge_weight', 'mask_y']:
                    if getattr(batch, attr, None) is not None:
                        setattr(batch, attr, getattr(batch, attr).to(torch.float32))
                batch = batch.to(DEVICE)
                if has_nan and (torch.isnan(batch.x).any() or torch.isnan(batch.y_scaled).any()):
                    print(f"[WARN] NaN detected in batch {i}. Skipping batch.")
                    continue

                if (mode == 'eval') and return_attention:
                    if save:
                        save_path = f"./attention_matrix/{self.model_name}_{self.adj_matrix}/{dataset_name}_batch{self.batch_size}_hidden{self.hidden_channels}_layers{self.num_layers}_epochs{self.num_epochs}_heads{self.heads}/num_batch{i}.pt"
                        model_out = self.model(
                            batch.x,
                            batch.edge_index,
                            edge_weight=getattr(batch, 'edge_weight', None),
                            batch=getattr(batch, 'batch', None),
                            mask=getattr(batch, 'mask_y', None),
                            return_attention=True,
                            return_group_outputs=self.return_group_outputs,
                            num_graphs=batch.num_graphs,
                        )
                        # Forward contract:
                        # (y_hat) or (y_hat, attention) or (y_hat, group_outputs, attention)
                        if isinstance(model_out, tuple):
                            out = model_out[0]
                            attention_per_group = model_out[-1]
                            if isinstance(attention_per_group, dict) and attention_per_group.get("per_graph"):
                                torch.save({"attention_weights": attention_per_group["per_graph"],
                                            "edge_idx": attention_per_group["edge_index"][0],
                                            "num_graphs": int(batch.num_graphs),
                                            "format": "per_graph"}, save_path)
                        else:
                            out = model_out
                        out = out.squeeze().view(-1, num_nodes).T
                    else:
                        same_size = (getattr(batch, 'num_graphs', None) == self.batch_size)
                        if same_size:
                            model_out = self.model(
                                batch.x,
                                batch.edge_index,
                                edge_weight=getattr(batch, 'edge_weight', None),
                                batch=getattr(batch, 'batch', None),
                                mask=getattr(batch, 'mask_y', None),
                                return_attention=True,
                                return_group_outputs=self.return_group_outputs,
                                num_graphs=batch.num_graphs
                            )
                            if isinstance(model_out, tuple):
                                out = model_out[0]
                                dict_attention = model_out[-1]  # attention_per_group
                            else:
                                out = model_out
                                dict_attention = {}
                            out = out.squeeze().view(-1, num_nodes).T

                            # Only the per-edge summaries are averaged over batches; the
                            # edge index is kept from the first batch.
                            dict_attention = {k: v for k, v in dict_attention.items()
                                              if k in ("first_graph", "mean", "std", "edge_index")}
                            if tot_dict_attention is None:
                                tot_dict_attention = {k: [v_i.clone() if torch.is_tensor(v_i) else v_i
                                                          for v_i in v] for k, v in dict_attention.items()}
                                attention_batches = 1
                            else:
                                for k in tot_dict_attention.keys():
                                    if k == "edge_index":
                                        continue
                                    for j in range(len(tot_dict_attention[k])):
                                        a = tot_dict_attention[k][j]
                                        b = dict_attention.get(k, [None]*len(tot_dict_attention[k]))[j]
                                        if (a is None) or (b is None):
                                            continue
                                        if torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape:
                                            tot_dict_attention[k][j] = a + b
                                attention_batches += 1
                        else:
                            # Fallback: no attention aggregation for irregular batch size
                            model_out = self.model(
                                batch.x,
                                batch.edge_index,
                                edge_weight=getattr(batch, 'edge_weight', None),
                                batch=getattr(batch, 'batch', None),
                                mask=getattr(batch, 'mask_y', None),
                                return_attention=False,
                                return_group_outputs=False
                            )
                            out = model_out.squeeze().view(-1, num_nodes).T
                else:
                    # Standard forward (training or eval without attention)
                    model_out = self.model(
                        batch.x,
                        batch.edge_index,
                        edge_weight=getattr(batch, 'edge_weight', None),
                        batch=getattr(batch, 'batch', None),
                        mask=getattr(batch, 'mask_y', None),
                        return_attention=False,
                        return_group_outputs=False
                    )
                    out = model_out.squeeze().view(-1, num_nodes).T
 
                y_s = batch.y_scaled.view(-1, num_nodes).T
                mask = batch.mask_y.view(-1, num_nodes).T  
                if has_empty and mask.sum() == 0:
                    print(f"[WARN] Skipping batch {i}: no valid target")
                    continue
                if self.loss_fn == 'nmae':
                    base_loss = (torch.sum(torch.abs(out - y_s) * mask)
                                 / (torch.sum(torch.abs(y_s) * mask) + 1e-6))
                else:
                    base_loss = torch.sum(((out - y_s) ** 2) * mask) / mask.sum()
                loss = base_loss
                if self.lam_national:
                    # out, y_s and mask hold the flattened [graphs, nodes, horizon] batch under a
                    # reshape that does not group nodes, so undo it before summing over nodes.
                    B = batch.num_graphs
                    o = out.T.reshape(B, num_nodes, -1)
                    t = y_s.T.reshape(B, num_nodes, -1)
                    mk = mask.T.reshape(B, num_nodes, -1)
                    if self._national_w is None:
                        slopes = [float(np.ravel(self.dataset_train.scalers_target[n].data_range_)[0])
                                  for n in self.dataset_train.nodes]
                        w = torch.tensor(slopes, dtype=torch.float32)
                        self._national_w = (w / w.mean()).to(o.device)
                    e = ((o - t) * mk * self._national_w[None, :, None]).sum(dim=1) / num_nodes
                    loss = loss + self.lam_national * (e ** 2).mean()
                del y_s
                if mode == 'train':
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                    optimizer.step()
                    optimizer.zero_grad()
 
                batch_losses.append(loss.detach())
                batch_sizes.append(batch.num_graphs)

        mean_loss = epoch_mean(batch_losses, batch_sizes)

        # Finalize attention averaging using only the number of aggregated batches
        if (mode == 'eval') and (return_attention) and (not save) and (tot_dict_attention is not None) and (attention_batches > 0):
            for k in tot_dict_attention.keys():
                if k == "edge_index":
                    continue
                for j in range(len(tot_dict_attention[k])):
                    v = tot_dict_attention[k][j]
                    if torch.is_tensor(v):
                        tot_dict_attention[k][j] = v / attention_batches

        if (return_attention) and (not save):
            return (mean_loss, tot_dict_attention if tot_dict_attention is not None else {})
        else:
            return mean_loss

    def _batch_guards(self, dataset) -> Tuple[bool, bool]:
        """``batch_guards(dataset)``, cached per dataset."""
        cache = self.__dict__.setdefault('_batch_guard_cache', {})
        if id(dataset) not in cache:
            cache[id(dataset)] = batch_guards(dataset)
        return cache[id(dataset)]

    def _predict(self, loader: PyGDataLoader, split: str = 'test') -> Tuple[float, torch.Tensor, torch.Tensor]:
        """
        Inference over a loader and compute loss against ground truth (sum over nodes).

        Parameters
        ----------
        loader : PyGDataLoader
            DataLoader for the split to predict.
        split : str, default='test'
            Which split is being predicted ('train', 'val', or 'test').
            Used to select the appropriate top-level forecasts for MinT reconciliation.

        Returns
        -------
        loss : float
            RMSE between summed predictions and summed targets (in original units).
        preds : torch.Tensor
            Predictions in original units with shape [num_nodes, T]; reconciled if enabled.
        targets : torch.Tensor
            Ground-truth targets with shape [num_nodes, T].

        Side Effects
        ------------
        - When return_group_outputs is True, populates self.group_outputs_test as:
          dict[group_name] -> torch.Tensor[num_nodes, T] of group contributions in target units,
          and self.group_intercept_test as the per-node intercept, so that the two sum to the
          unreconciled prediction.

        Notes
        -----
        - Predictions are inverse-transformed per node using dataset_train.scalers_target.
        - If reconcile=True, performs MinT reconciliation using external top forecasts if provided,
          otherwise uses the sum of base predictions.
        """
        self.model.eval()
        num_nodes = self.dataset_train.num_nodes
        y_preds, y_targets = [], []
        collect_groups = self.return_group_outputs
        group_outputs_list = []

        def by_node(values, batch):
            # A batch stacks its graphs one after the other: [B * N, H] -> [N, B * H].
            return values.reshape(batch.num_graphs, num_nodes, -1).permute(1, 0, 2).reshape(num_nodes, -1)

        with torch.no_grad():
            for batch in loader:
                for attr in ['x', 'y_scaled', 'y', 'edge_weight', 'mask_y']:
                    if getattr(batch, attr, None) is not None:
                        setattr(batch, attr, getattr(batch, attr).to(torch.float32))
                batch = batch.to(DEVICE)
                if hasattr(batch, 'edge_weight') and batch.edge_weight is not None:
                    batch.edge_weight = batch.edge_weight.float()

                if collect_groups:
                    y_hat, group_outputs = self.model(
                        batch.x,
                        batch.edge_index,
                        edge_weight=getattr(batch, 'edge_weight', None),
                        batch=getattr(batch, 'batch', None),
                        mask=getattr(batch, 'mask_y', None),
                        return_group_outputs=True,
                        return_attention=False
                    )
                    group_outputs_list.append({g: by_node(v, batch) for g, v in group_outputs.items()})
                else:
                    y_hat = self.model(
                        batch.x,
                        batch.edge_index,
                        edge_weight=getattr(batch, 'edge_weight', None),
                        batch=getattr(batch, 'batch', None),
                        mask=getattr(batch, 'mask_y', None),
                        return_group_outputs=False,
                        return_attention=False
                    )

                y_preds.append(by_node(y_hat, batch))
                y_targets.append(by_node(batch.y, batch).cpu().detach())
        y_targets = torch.hstack(y_targets)
        y_preds = torch.hstack(y_preds)[:, :y_targets.shape[1]]
        pred_rescaled = self._rescale_predictions(y_preds).cpu().detach()
        del y_preds

        top_forecast = {'train': self.top_forecasts_train, 'val': self.top_forecasts_val, 'test': self.top_forecasts_test}.get(split)

        if self.reconcile:
            pred_rescaled = self._min_trace_reconciliation(
                preds=pred_rescaled, top_forecast=top_forecast
            ).cpu().detach()
            # Strip appended national node if reconciliation added it.
            if pred_rescaled.shape[0] == self.num_nodes + 1:
                pred_rescaled = pred_rescaled[:-1]

        dataset_split = {'train': self.dataset_train, 'val': self.dataset_val, 'test': self.dataset_test}.get(split, self.dataset_test)
        if hasattr(dataset_split, 'mask_Y') and dataset_split.mask_Y is not None:
            mask = dataset_split.mask_Y  # [num_nodes, T] or [num_nodes, T, 1]
            T_pred = pred_rescaled.shape[1]
            m = mask[:, :T_pred]
            if m.dim() == 3:
                m = m.squeeze(-1)
            pred_rescaled = pred_rescaled * m.float().to(pred_rescaled.device)

        loss = _metrics.RMSE(
            preds=pred_rescaled.cpu().detach().sum(dim=0),
            targets=y_targets.sum(dim=0)
        ).item()

        if collect_groups:
            group_concat = {}  # final dict[group] = [num_nodes, T_full]
            group_names = list(group_outputs_list[0].keys())
            for g in group_names:
                group_concat[g] = []

            for group_dict in group_outputs_list:
                for gname, g_tensor in group_dict.items():
                    group_concat[gname].append(g_tensor.cpu())

            for gname in group_names:
                group_concat[gname] = torch.cat(group_concat[gname], dim=1)  # [num_nodes, T]

            # The model predicts b + (1/G) * sum_g Y_g in scaled units. With a linear target
            # scaler s(z) = a * z + c, the contribution of group g in target units is
            # a * Y_g / G, and the intercept s(b) holds the bias and the scaler offset, so
            # the contributions and the intercept sum to the unreconciled prediction.
            n_groups = len(group_names)
            bias = float(getattr(self.model, 'bias', torch.zeros(1)).detach().cpu().reshape(-1)[0])
            unscaled_groups, intercepts = {}, []
            for node_idx, node in enumerate(self.nodes):
                scaler = self.dataset_train.scalers_target[node]
                offset = float(scaler.inverse_transform(np.zeros((1, 1)))[0, 0])
                slope = float(scaler.inverse_transform(np.ones((1, 1)))[0, 0]) - offset
                intercepts.append(slope * bias + offset)
                for gname, g_mat in group_concat.items():   # g_mat: [num_nodes, T]
                    unscaled_groups.setdefault(gname, []).append(slope * g_mat[node_idx].float() / n_groups)
            self.group_outputs_test = {g: torch.stack(v, dim=0).to(DEVICE) for g, v in unscaled_groups.items()}
            self.group_intercept_test = torch.tensor(intercepts, dtype=torch.float32)  # [num_nodes]
        return loss, pred_rescaled, y_targets

    def predict(self, dataset: "GraphDataset", batch_size: int = 256,
                top_forecast: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forecast every sample of ``dataset`` with the current model.

        Unlike the test predictions of :meth:`train`, the forecasts are not multiplied by
        the mask of observed targets, so ``dataset`` may hold future timestamps whose
        target is NaN. Build it with the scalers of ``dataset_train`` (for instance
        ``GraphDataset(data, period="test", scalers_feat=..., scalers_target=...)``).
        For forecasts on a stream of raw rows, see
        :class:`graphtoolbox.training.OnlineForecaster`.

        Parameters
        ----------
        dataset : GraphDataset
            Samples to forecast, on the nodes of ``dataset_train``.
        batch_size : int, default=256
            Graphs per forward pass.
        top_forecast : torch.Tensor, optional
            Forecast of the total ``[T]``. With ``reconcile=True`` the node forecasts are
            reconciled with it by the MinT projection fitted on the validation set.
            Without it no reconciliation is applied: the node forecasts and their sum are
            already coherent, and the projection leaves a coherent vector unchanged.

        Returns
        -------
        torch.Tensor
            Forecasts ``[num_nodes, len(dataset) * out_channels]`` in target units, on CPU.
        """
        from graphtoolbox.training.online import NodeScaler
        if getattr(self, "_target_scaler", None) is None:
            self._target_scaler = NodeScaler(self.dataset_train.scalers_target, self.nodes)
        self.model.eval()
        N, outs = self.num_nodes, []
        loader = PyGDataLoader(dataset, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(DEVICE)
                ew = getattr(batch, 'edge_weight', None)
                y_hat = self.model(batch.x.float(), batch.edge_index,
                                   edge_weight=None if ew is None else ew.float(),
                                   batch=getattr(batch, 'batch', None),
                                   mask=getattr(batch, 'mask_y', None),
                                   return_group_outputs=False, return_attention=False)
                outs.append(y_hat.view(batch.num_graphs, N, -1).cpu())
        if not outs:
            return torch.empty((N, 0))
        z = torch.cat(outs).permute(1, 0, 2).reshape(N, -1).numpy()
        preds = torch.from_numpy(self._target_scaler.inverse_transform(z))
        if self.reconcile and top_forecast is not None:
            preds = self._min_trace_reconciliation(preds.to(DEVICE), top_forecast=top_forecast)
            preds = preds[:N].cpu()
        return preds

    def evaluate(self, losses: Union[List[str], str] = ['mape', 'rmse']):
        """
        Evaluate trained model on test set using given metrics.

        Parameters
        ----------
        losses : str or list of str, default=['mape', 'rmse']
            Metrics to compute. Supported: 'mape', 'rmse'.

        Returns
        -------
        None
            Prints evaluation metrics.
        """
        if not self.is_trained:
            print("You need to train the model first!")
            return

        _, preds, targets = self._predict(self.test_loader, split='test')

        if isinstance(losses, str):
            losses = [losses]

        for loss in losses:
            try:
                eps = 1e-6
                loss_fn = getattr(_metrics, loss.upper())
                result = loss_fn(preds=preds.cpu().detach().sum(dim=0) + eps, targets=targets.sum(dim=0).cpu().detach() + eps)
                unit = "%" if loss.lower() == 'mape' else "MW"
                val = result.item() * 100 if loss.lower() == 'mape' else result.item()
                print(f"{loss.upper()} on test set: {val:.4f} {unit}")
            except AttributeError:
                print(f"Loss function {loss} not found.")
        
    def _rescale_predictions(self, preds: torch.Tensor) -> torch.Tensor:
        """
        Inverse-transform model predictions using stored target scalers.

        Parameters
        ----------
        preds : torch.Tensor
            Normalized predictions (num_nodes × T).

        Returns
        -------
        torch.Tensor
            Rescaled predictions (num_nodes × T) in original units (float32).
        """
        preds_rescaled = []
        for node_idx, node in enumerate(self.nodes):
            scaler = self.dataset_train.scalers_target[node]
            pred_np = preds[node_idx].detach().cpu().numpy().reshape(-1, 1)
            pred_rescaled_np = scaler.inverse_transform(pred_np).reshape(-1)
            preds_rescaled.append(torch.as_tensor(pred_rescaled_np, dtype=torch.float32))
        return torch.stack(preds_rescaled, dim=0).to(dtype=torch.float32, device=preds.device)
            
    def _build_summing_matrix(self) -> torch.Tensor:
        """
        Build the summing matrix S for hierarchical aggregation.

        Returns
        -------
        torch.Tensor
            Structure matrix combining base and total nodes.
        """
        I = torch.eye(self.num_nodes)  
        total = torch.ones((1, self.num_nodes))
        self.S = torch.cat([I, total], dim=0).to(DEVICE)
    
    def _compute_min_trace_projection(self, W: torch.Tensor = None) -> torch.Tensor:
        """
        Compute the MinT projection matrix for hierarchical reconciliation.

        Parameters
        ----------
        W : torch.Tensor, optional
            Weight matrix. Defaults to the identity (OLS / ordinary reconciliation).
            Pass a custom W to use WLS or full MinT, but beware that the full error
            covariance can be near-singular for highly correlated series.

        Returns
        -------
        torch.Tensor
            Projection matrix P such that reconciled forecasts = S @ G @ forecasts.
        """
        if W is None:
            W = torch.eye(self.S.shape[0], device=DEVICE)
        self.W = W.to(DEVICE)

        if W.shape[0] == W.shape[1] and torch.allclose(W, torch.diag(torch.diagonal(W))):
            W_inv = torch.diag(1.0 / torch.diagonal(W))
        else:
            W_inv = torch.inverse(W)

        S_t = self.S.T
        middle = torch.inverse(S_t @ W_inv @ self.S)
        self.G = middle @ S_t @ W_inv
        self.P = self.S @ self.G

    def _compute_validation_error_covariance(self) -> torch.Tensor:
        """
        Estimate the forecast error weight matrix on the validation set.

        With ``reconcile_covariance="diag"`` (default), W holds the error variance of
        each series (WLS / variance scaling). With ``"shrink"``, W is the full error
        covariance shrunk toward its diagonal (Schafer-Strimmer intensity), which keeps
        it invertible when the regional errors are strongly correlated.

        When an external top-level forecast is available (``top_forecasts_val``),
        the top row/column of W is set to the external model's validation error
        variance, not the GNN national-sum variance, so that a poor top-level
        model is naturally downweighted in the MinT projection.

        Returns
        -------
        torch.Tensor
            W of shape [num_nodes+1, num_nodes+1].
        """
        self.model.eval()
        num_nodes = self.dataset_train.num_nodes
        base_errors_list = []
        national_true_list = []

        with torch.no_grad():
            for batch in self.val_loader:
                for attr in ['x', 'y_scaled', 'y', 'edge_weight', 'mask_y']:
                    if getattr(batch, attr, None) is not None:
                        setattr(batch, attr, getattr(batch, attr).to(torch.float32))
                batch = batch.to(DEVICE)

                y_hat = self.model(
                    batch.x,
                    batch.edge_index,
                    edge_weight=getattr(batch, 'edge_weight', None),
                    batch=getattr(batch, 'batch', None),
                    mask=getattr(batch, 'mask_y', None),
                    return_group_outputs=False,
                    return_attention=False
                )

                # A batch stacks its graphs one after the other, so regroup the rows by node
                # before measuring per-node errors and national sums.
                n_graphs = batch.num_graphs
                y_hat = y_hat.reshape(n_graphs, num_nodes, -1).permute(1, 0, 2).reshape(num_nodes, -1)
                y_true = batch.y.reshape(n_graphs, num_nodes, -1).permute(1, 0, 2).reshape(num_nodes, -1)

                y_hat_rescaled = self._rescale_predictions(y_hat)
                errors = y_hat_rescaled.cpu() - y_true.cpu()
                mask = getattr(batch, 'mask_y', None)
                if mask is not None:          # a missing target is stored as 0: not an error
                    observed = mask.reshape(n_graphs, num_nodes, -1).permute(1, 0, 2).reshape(num_nodes, -1)
                    errors = errors.masked_fill(observed.cpu() == 0, float('nan'))
                base_errors_list.append(errors)
                national_true_list.append(y_true.sum(dim=0).cpu())

        all_base_errors = torch.cat(base_errors_list, dim=1)   # [num_nodes, T_val]
        complete = ~torch.isnan(all_base_errors).any(dim=0)     # [T_val], every node observed
        if complete.sum() < 2:
            raise ValueError("MinT needs at least two validation steps with every node observed.")
        base_vars = torch.stack([e[~torch.isnan(e)].var() for e in all_base_errors]).clamp(min=1e-6)  # [num_nodes]

        if self.top_forecasts_val is not None:
            all_national_true = torch.cat(national_true_list)   # [T_val]
            T_common = min(len(all_national_true), self.top_forecasts_val.shape[0])
            top_err = self.top_forecasts_val[:T_common].cpu() - all_national_true[:T_common]
        else:
            T_common = all_base_errors.shape[1]
            top_err = all_base_errors.sum(dim=0)
        complete = complete[:T_common]
        top_err = top_err[complete]
        top_var = max(top_err.var().item(), 1e-6)

        if self.reconcile_covariance == 'shrink':
            from graphtoolbox.training.reconciliation import error_covariance
            E = torch.cat([all_base_errors[:, :T_common][:, complete], top_err.reshape(1, -1)]).double().numpy()
            W = error_covariance(E, 'shrink')
            return torch.tensor(W, dtype=torch.float32, device=DEVICE)

        W_diag = torch.cat([base_vars, base_vars.new_tensor([top_var])])
        return torch.diag(W_diag).to(DEVICE)

    def _min_trace_reconciliation(self, preds: torch.Tensor,
                                   top_forecast: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply MinT reconciliation to hierarchical forecasts.

        Parameters
        ----------
        preds : torch.Tensor
            Base-level forecasts [num_nodes, T].
        top_forecast : torch.Tensor, optional
            External top-level forecast [1, T] or [T]. If None, uses the sum of
            base predictions as the top-level constraint.

        Returns
        -------
        torch.Tensor
            Reconciled forecasts [num_nodes+1, T].
        """
        if top_forecast is not None:
            if top_forecast.dim() == 1:
                top_forecast = top_forecast.unsqueeze(0)
            T = min(preds.shape[1], top_forecast.shape[1])
            preds = preds[:, :T]
            top_forecast = top_forecast[:, :T]
            y_combined = torch.cat([preds, top_forecast.to(preds.device)], dim=0)
        else:
            national_pred = preds.sum(dim=0, keepdim=True)
            y_combined = torch.cat([preds, national_pred], dim=0)

        return self.S @ self.G @ y_combined.to(DEVICE)

    def _fit_top_level_model(self, model_type: str = 'ridge') -> None:
        """
        Fit a univariate model on the national-level (aggregated) target to produce
        top-level forecasts for MinT reconciliation when none are provided externally.

        Parameters
        ----------
        model_type : {'ridge', 'rf', 'xgb', 'gam', 'gcn'}
            Model family to use.
            - 'ridge' : RidgeCV (fast, smooth, good default).
            - 'rf'    : Random Forest (non-linear, no external dependency).
            - 'xgb'   : XGBoost (fast, accurate; requires ``pip install xgboost``).
            - 'gam'   : Generalised Additive Model (interpretable; requires ``pip install pygam``).
            - 'gcn'   : 2-layer GCN trained on graph batches; node forecasts are summed
                        to form the national aggregate. Uses the same edge structure as
                        the main model.

        Notes
        -----
        Features: lag-48 (1-day), lag-336 (7-day), EWM-48, EWM-336, cyclical
        encodings of hour-of-day, day-of-week, and month, and, with
        ``top_level_covariates`` (default), the national mean of each covariate of
        the dataset at the forecast step (weather and calendar indicators; lagged and
        lead columns are left out, as are one-hot dummies).  All features are
        computed on the chronologically concatenated train+val+test series so that
        lag values at split boundaries are correct.  Every feature is restricted to
        the information set available at the origin of the forecast block: the two
        lags are longer than the horizon by construction, and the two EWMs are held
        at the value they take at that origin.  Predictions are stored in
        ``self.top_forecasts_train``, ``self.top_forecasts_val``, and
        ``self.top_forecasts_test``.
        """
        import pandas as pd
        import numpy as np
        from sklearn.preprocessing import StandardScaler

        print(f"[Trainer] Fitting top-level model ({model_type}) for MinT reconciliation...")

        target_col = self.dataset_kwargs.get('target_base', 'load')

        def aggregate(dataset) -> pd.Series:
            # Use the dataframe that GraphDataset itself was built from so that
            # the number of dates matches len(dataset) exactly.
            df = dataset.dataframe
            return df.groupby('date')[target_col].sum().sort_index()

        s_train = aggregate(self.dataset_train)
        s_val   = aggregate(self.dataset_val)   if self.dataset_val   is not None else None
        s_test  = aggregate(self.dataset_test)

        # Infer temporal resolution from the training index.
        train_idx = pd.to_datetime(s_train.index)
        delta_hours = (train_idx[1] - train_idx[0]).total_seconds() / 3600
        steps_per_day  = max(1, round(24 / delta_hours))
        steps_per_week = steps_per_day * 7

        # Concatenate chronologically so lag features span across split boundaries.
        # Deduplicate by INDEX (not by value) so dates that happen to share the same
        # national sum are not silently dropped, which would misalign X and y.
        s_full = pd.concat([s for s in [s_train, s_val, s_test] if s is not None])
        s_full = s_full.sort_index()
        s_full = s_full[~s_full.index.duplicated(keep='first')]

        # EWM must be computed on past values only (shift by 1) and span must be
        # ≥ 2 to avoid alpha=1 (which would set ewm[t] = y[t], i.e. leakage).
        ewm_day_span  = max(2, steps_per_day)
        ewm_week_span = max(2, steps_per_week)

        # Freeze EWMs at each forecast origin to avoid within-horizon leakage.
        horizon = int(getattr(self.dataset_train, 'out_channels', 1) or 1)

        def make_features(s: pd.Series) -> pd.DataFrame:
            df = pd.DataFrame({'y': s.values}, index=s.index)
            df['lag_day']  = df['y'].shift(steps_per_day)
            df['lag_week'] = df['y'].shift(steps_per_week)
            ewm_day  = df['y'].shift(1).ewm(span=ewm_day_span,  adjust=False).mean()
            ewm_week = df['y'].shift(1).ewm(span=ewm_week_span, adjust=False).mean()
            if horizon > 1:
                block = np.arange(len(df)) // horizon
                ewm_day  = ewm_day.groupby(block).transform('first')
                ewm_week = ewm_week.groupby(block).transform('first')
            df['ewm_day']  = ewm_day
            df['ewm_week'] = ewm_week
            idx = pd.to_datetime(s.index)
            hour = idx.hour + idx.minute / 60
            df['hour_sin']  = np.sin(2 * np.pi * hour / 24)
            df['hour_cos']  = np.cos(2 * np.pi * hour / 24)
            df['dow_sin']   = np.sin(2 * np.pi * idx.dayofweek / 7)
            df['dow_cos']   = np.cos(2 * np.pi * idx.dayofweek / 7)
            df['month_sin'] = np.sin(2 * np.pi * idx.month / 12)
            df['month_cos'] = np.cos(2 * np.pi * idx.month / 12)
            return df

        FEAT = ['lag_day', 'lag_week', 'ewm_day', 'ewm_week',
                'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos']

        feat_full = make_features(s_full)
        if self.top_level_covariates:
            # National mean of the covariates at each step, read like every other model of the
            # pipeline reads them; lagged and lead columns (suffix _l<k>) and dummies are left out.
            dummies = tuple(f"{d}_" for d in (getattr(self.dataset_train.data, 'dummies', None) or []))
            exog = [c for c in self.dataset_train.features
                    if not re.search(r'_l-?\d+$', c) and not c.startswith(dummies)
                    and c != target_col and c in self.dataset_train.dataframe.columns]
            ex = pd.concat([ds.dataframe.groupby('date')[exog].mean()
                            for ds in (self.dataset_train, self.dataset_val, self.dataset_test) if ds is not None])
            ex = ex[~ex.index.duplicated(keep='first')].add_prefix('exog_')
            feat_full = feat_full.join(ex)
            FEAT = FEAT + list(ex.columns)

        def get_X_y(s: pd.Series):
            # Both X and y are sliced from feat_full so they are always the same length.
            mask = feat_full.index.isin(s.index)
            X = feat_full.loc[mask, FEAT].bfill().fillna(0).values
            y = feat_full.loc[mask, 'y'].values
            return X, y

        X_train, y_train = get_X_y(s_train)
        X_val,   y_val   = get_X_y(s_val)  if s_val  is not None else (None, None)
        X_test,  y_test  = get_X_y(s_test)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s   = scaler.transform(X_val)  if X_val  is not None else None
        X_test_s  = scaler.transform(X_test)

        if model_type in {'ridge', 'rf', 'xgb', 'gam'}:
            from graphtoolbox.models.baseline import fit_tabular_baseline

            mdl, pred_train, pred_val, pred_test = fit_tabular_baseline(
                model_type, X_train_s, y_train, X_test_s,
                x_validation=X_val_s, y_validation=y_val)

        elif model_type == 'gcn':
            # Small 2-layer GCN trained end-to-end: each node produces a forecast,
            # node outputs are summed to the national aggregate.
            from torch_geometric.nn import GCNConv
            import torch.nn as nn

            _in_ch  = self.dataset_train[0].x.shape[-1]
            _out_ch = self.dataset_train[0].y.shape[-1]
            _N      = self.num_nodes

            class _GCNNational(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv1 = GCNConv(_in_ch, 64)
                    self.conv2 = GCNConv(64, _out_ch)

                def forward(self, x, edge_index, edge_weight=None):
                    x = torch.relu(self.conv1(x, edge_index, edge_weight))
                    return self.conv2(x, edge_index, edge_weight)  # [N_total, out_ch]

            _gcn = _GCNNational().to(DEVICE)
            _opt = make_adam(_gcn.parameters(), lr=1e-3, weight_decay=1e-4,
                             fused=self.fused_adam)

            _bs = min(32, len(self.dataset_train))
            _tr_loader  = PyGDataLoader(self.dataset_train, batch_size=_bs, shuffle=True,
                                        generator=loader_generator(self.seed))
            _val_loader = PyGDataLoader(self.dataset_val,   batch_size=_bs, shuffle=False) \
                          if self.dataset_val is not None else None

            _best_val, _best_state, _no_imp = float('inf'), None, 0
            _patience_gcn = 10

            def _prep(b):
                # Cast all floating-point attributes to float32 on CPU before
                # moving to device, since MPS rejects float64 tensors outright.
                for _attr in ['x', 'y', 'edge_weight']:
                    _t = getattr(b, _attr, None)
                    if _t is not None and _t.is_floating_point():
                        setattr(b, _attr, _t.float())
                return b.to(DEVICE)

            def _ew(b):
                ew = getattr(b, 'edge_weight', None)
                return ew if ew is not None else None  # already float32 after _prep

            for _ep in range(100):
                _gcn.train()
                for _b in _tr_loader:
                    _b = _prep(_b)
                    _B = _b.num_graphs
                    # batch.y: [N*B, out_ch] → sum over nodes → [B, out_ch]
                    _y_nat  = _b.y.view(_B, _N, _out_ch).sum(dim=1)
                    _out    = _gcn(_b.x, _b.edge_index, _ew(_b))
                    _o_nat  = _out.view(_B, _N, _out_ch).sum(dim=1)
                    _l = torch.nn.functional.mse_loss(_o_nat, _y_nat)
                    _opt.zero_grad(); _l.backward(); _opt.step()

                if _val_loader is not None:
                    _gcn.eval()
                    _vl = 0.0
                    with torch.no_grad():
                        for _b in _val_loader:
                            _b = _prep(_b)
                            _B = _b.num_graphs
                            _y_nat = _b.y.view(_B, _N, _out_ch).sum(dim=1)
                            _o     = _gcn(_b.x, _b.edge_index, _ew(_b))
                            _o_nat = _o.view(_B, _N, _out_ch).sum(dim=1)
                            _vl   += torch.nn.functional.mse_loss(_o_nat, _y_nat).item()
                    if _vl < _best_val - 1e-6:
                        _best_val   = _vl
                        _best_state = {k: v.clone() for k, v in _gcn.state_dict().items()}
                        _no_imp     = 0
                    else:
                        _no_imp += 1
                        if _no_imp >= _patience_gcn:
                            print(f"[Trainer] GCN early stop at epoch {_ep + 1}.")
                            break

            if _best_state is not None:
                _gcn.load_state_dict(_best_state)

            def _gcn_predict(dataset):
                _loader = PyGDataLoader(dataset, batch_size=_bs, shuffle=False)
                _gcn.eval()
                _preds = []
                with torch.no_grad():
                    for _b in _loader:
                        _b   = _prep(_b)
                        _B   = _b.num_graphs
                        _out = _gcn(_b.x, _b.edge_index, _ew(_b))
                        _o_nat = _out.view(_B, _N, _out_ch).sum(dim=1).cpu()  # [B, out_ch]
                        _preds.append(_o_nat)
                return torch.cat(_preds, dim=0).flatten().numpy()  # [T * out_ch]

            pred_train = _gcn_predict(self.dataset_train)
            pred_val   = _gcn_predict(self.dataset_val) if self.dataset_val is not None else None
            pred_test  = _gcn_predict(self.dataset_test)

        else:
            raise ValueError(
                f"Unknown top_level_model='{model_type}'. "
                "Choose from 'ridge', 'rf', 'xgb', 'gam', 'gcn', or None."
            )

        def _rmse(p, t): return np.sqrt(np.mean((p - t) ** 2))
        def _mape(p, t): return np.mean(np.abs((p - t) / np.where(np.abs(t) < 1e-8, 1e-8, t))) * 100
        def _nmae(p, t): return np.mean(np.abs(p - t)) / (np.mean(np.abs(t)) + 1e-8) * 100

        header = f"{'split':<6} {'RMSE':>12} {'MAPE%':>10} {'nMAE%':>10}"
        rows = [header, "-" * len(header)]
        for tag, p, t in [("train", pred_train, y_train),
                           ("val",   pred_val,   y_val),
                           ("test",  pred_test,  y_test)]:
            if p is None or t is None:
                continue
            rows.append(f"{tag:<6} {_rmse(p,t):>12.2f} {_mape(p,t):>10.2f} {_nmae(p,t):>10.2f}")
        print(f"[Trainer] Top-level {model_type} national aggregate errors:\n" + "\n".join(rows))

        self.top_forecasts_train = torch.tensor(pred_train, dtype=torch.float32).to(DEVICE)
        self.top_forecasts_val   = torch.tensor(pred_val,   dtype=torch.float32).to(DEVICE) \
                                   if pred_val is not None else None
        self.top_forecasts_test  = torch.tensor(pred_test,  dtype=torch.float32).to(DEVICE)

class RollingTrainer:
    """
    Warm-start rolling forecast over the test period without future leakage.

    Every window is forecast before its observations are used, then the model is
    updated with them and the next window starts from the updated weights. The
    scalers and the graph stay those of ``dataset_train_0``.

    Two update rules are available.

    ``update="retrain"`` (default) refits through a ``Trainer``:

    - Window 0: train on ``df_train_base``, validate on ``df_val_base``, and
      forecast the first test window.
    - Window k >= 1: always refit, on ``df_train_base`` and the dates of test
      windows 0, ..., k-1 that precede window k (expanding history), for ``num_epochs_update`` epochs, with the early
      stopping of the Trainer on ``df_val_base``, then forecast test window k.
    - Last window: if fewer than ``window_size`` timestamps remain, the final
      window holds them.

    ``update="replay"`` takes ``replay_steps`` Adam steps (learning rate
    ``replay_lr``, gradient clipping of the Trainer) after each window, on
    mini-batches that join the ``replay_recent`` most recent samples to samples
    drawn uniformly from all earlier ones (the training set, then every past
    window), so that the update follows recent data without forgetting the
    history. Windows must then tile the test set in whole samples
    (``window_size == step_size``, a multiple of ``out_channels``), and
    ``warmup_on_val=True`` first rolls through the validation samples, updating
    without scoring, so that the first test window is forecast by a model that
    has seen the validation period like a model refitted before the test.

    ``initial_model`` starts from a trained model instead of fitting window 0
    for ``num_epochs_initial`` epochs; it is updated in place.

    Reproducibility: ``trainer_kwargs={'seed': s}`` seeds the initial weights
    of the window-0 model and, through each window's Trainer, its batch order
    and dropout (``'deterministic': True`` is forwarded as well). In replay mode
    the same seed draws the replayed samples.
    """

    def __init__(
        self,
        dataset_train_0: "GraphDataset",
        dataset_val_0: "GraphDataset",
        dataset_test_full: "GraphDataset",
        model_class: Type[torch.nn.Module],
        model_kwargs: Dict[str, Any],
        window_size: int,
        step_size: int,
        batch_size: int = 32,
        reconcile: bool = True,
        trainer_kwargs: Optional[Dict[str, Any]] = None,
        num_epochs_initial: int = 50,
        num_epochs_update: int = 5,
        update: str = "retrain",
        initial_model: Optional[torch.nn.Module] = None,
        replay_steps: int = 10,
        replay_lr: float = 1e-4,
        replay_recent: int = 7,
        warmup_on_val: bool = False,
    ):
        self.ds_train_0 = dataset_train_0
        self.ds_val_0 = dataset_val_0
        self.ds_test_full = dataset_test_full

        self.model_class = model_class
        self.model_kwargs = model_kwargs
        self.batch_size = batch_size
        self.reconcile = reconcile
        self.trainer_kwargs = trainer_kwargs or {}
        self.num_epochs_initial = int(num_epochs_initial)
        self.num_epochs_update = int(num_epochs_update)

        if update not in ("retrain", "replay"):
            raise ValueError("update must be 'retrain' or 'replay'.")
        self.update = update
        self.initial_model = initial_model
        self.replay_steps = int(replay_steps)
        self.replay_lr = float(replay_lr)
        self.replay_recent = int(replay_recent)
        self.warmup_on_val = bool(warmup_on_val)
        if self.update == "replay" and not 0 < self.replay_recent < self.batch_size:
            raise ValueError("replay_recent must lie in (0, batch_size).")

        self.window_size = int(window_size)
        self.step_size = int(step_size)

        # Base DataClass and splits
        self.base_data = self.ds_train_0.data
        self.df_train_base = self.base_data.df_train.copy()
        self.df_val_base   = self.base_data.df_val.copy()
        df_test_full       = self.ds_test_full.data.df_test.copy()

        # Normalize all date columns to naive datetime64[ns]
        def normalize(df: pd.DataFrame) -> pd.DataFrame:
            df = df.copy()
            df["date"] = pd.to_datetime(df["date"], utc=False)
            return df

        self.df_train_base = normalize(self.df_train_base)
        self.df_val_base   = normalize(self.df_val_base)
        self.df_test_full  = normalize(df_test_full)

        # Unique test timestamps
        self.dates = np.sort(self.df_test_full["date"].unique())
        self.num_time = len(self.dates)

        if self.window_size <= 0 or self.window_size > self.num_time:
            raise ValueError(f"Invalid window_size={self.window_size} for num_time={self.num_time}.")
        if self.step_size <= 0:
            raise ValueError("step_size must be > 0.")

        # Dataset config / nodes
        self.dataset_kwargs = getattr(self.ds_train_0, "dataset_kwargs", None)
        self.out_channels   = getattr(self.ds_train_0, "out_channels", None)
        if self.dataset_kwargs is None or self.out_channels is None:
            raise AttributeError("dataset_train_0 must expose dataset_kwargs and out_channels.")
        if self.update == "replay" and (self.window_size != self.step_size
                                        or self.step_size % self.out_channels):
            raise ValueError("replay windows must tile the test set: window_size == step_size, "
                             "a multiple of out_channels.")

        self.nodes = self.ds_train_0.nodes
        self.num_nodes = self.ds_train_0.num_nodes

    def _iter_windows(self) -> List[Tuple[int, int]]:
        """
        Return list of (start_idx, end_idx) over self.dates.

        Windows:
          - [t, t + window_size)
          - step_size between successive windows
          - if trailing timestamps remain (< window_size), add a final tail window:
                (t, num_time)
        """
        windows: List[Tuple[int, int]] = []
        t = 0
        while t + self.window_size <= self.num_time:
            windows.append((t, t + self.window_size))
            t += self.step_size

        # Tail window: remaining timestamps if any
        if t < self.num_time:
            windows.append((t, self.num_time))

        return windows

    def _make_datasets(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Tuple["GraphDataset", "GraphDataset", "GraphDataset"]:
        """
        Build GraphDataset(train / val / test) for this window.

        - train_df : training rows for this window
        - test_df  : test rows for this window
        - val_df   : always df_val_base
        """
        DatasetCls = self.ds_train_0.__class__

        data_w = copy.copy(self.base_data)
        data_w.df_train = train_df
        data_w.df_val   = self.df_val_base
        data_w.df_test  = test_df

        # Every window keeps the scalers of window 0, which the warm-started
        # weights were fitted under, and its graph.
        common = dict(
            scalers_feat=self.ds_train_0.scalers_feat,
            scalers_target=self.ds_train_0.scalers_target,
            out_channels=self.out_channels,
            nodes=self.nodes,
            dataset_kwargs=self.dataset_kwargs,
            graph_folder=self.ds_train_0.graph_folder,
            adj_matrix=self.ds_train_0.adj_matrix,
        )
        ds_train = DatasetCls(data_w, period="train", **common)
        ds_val = DatasetCls(data_w, period="val", **common)
        ds_test = DatasetCls(data_w, period="test", **common)
        return ds_train, ds_val, ds_test

    # -------------------------------------------------------------
    def run(self) -> List[Dict[str, Any]]:
        """
        Run the rolling training + evaluation.

        Returns
        -------
        list of dict
            One entry per rolling window, each holding the keys::

                {
                    "window_index": int,
                    "window_start": Timestamp,
                    "window_end":   Timestamp,
                    "preds":   Tensor[num_nodes, T_eff],
                    "targets": Tensor[num_nodes, T_eff],
                }
        """
        results: List[Dict[str, Any]] = []
        windows = self._iter_windows()

        print(f"[RollingTrainer] total windows={len(windows)} "
              f"(window_size={self.window_size}, step_size={self.step_size})")

        if self.update == "replay":
            return self._run_replay()

        current_model: Optional[torch.nn.Module] = self.initial_model
        past_test_dfs: List[pd.DataFrame] = []

        # Split Trainer kwargs into:
        #  - init_kwargs: passed to Trainer(...)
        #  - train_kwargs: passed to trainer.train(...)
        exclude_train_keys = {
            "num_epochs", "patience", "min_delta", "force_training", "allow_unverified",
            "saving_directory", "plot_loss", "dynamic_graph", "save", "batch_size_save",
        }
        init_kwargs  = {k: v for k, v in self.trainer_kwargs.items() if k not in exclude_train_keys}
        train_kwargs = {k: v for k, v in self.trainer_kwargs.items()}

        for w_id, (t0, t1) in enumerate(windows):
            win_dates = self.dates[t0:t1]
            win_start, win_end = win_dates[0], win_dates[-1]

            # Slice test df for this window
            test_mask = (
                (self.df_test_full["date"] >= win_start) &
                (self.df_test_full["date"] <= win_end)
            )
            test_df_w = self.df_test_full.loc[test_mask].copy()
            if test_df_w.empty:
                print(f"[RollingTrainer] Window {w_id}: empty test slice, skipping.")
                continue

            # Build TRAIN df:
            if w_id == 0:
                # Window 0: pure historical training
                train_df = self.df_train_base.copy()
                desc = "historical train"
            else:
                # Windows k >= 1: base train + every past test window
                # Overlapping windows (step_size < window_size) share dates with each other
                # and with this window: keep each past row once, before the window starts.
                past = pd.concat(past_test_dfs, axis=0)
                past = past[past["date"] < win_start]
                past = past.drop_duplicates(["date", self.base_data.node_var])
                train_df = pd.concat([self.df_train_base, past], axis=0).sort_values("date")
                desc = f"historical + {len(past_test_dfs)} past test window(s)"

            ds_train, ds_val, ds_test = self._make_datasets(train_df, test_df_w)

            num_epochs = self.num_epochs_initial if w_id == 0 else self.num_epochs_update

            if w_id == 0:
                print(
                    f"[RollingTrainer] Window 0 | "
                    f"train='{desc}' (rows={len(train_df)}), "
                    f"test={win_start} → {win_end} (rows={len(test_df_w)}), "
                    f"epochs={num_epochs}"
                )
                # The model is built here, before any Trainer, so its initial
                # weights are seeded here; each window's Trainer reseeds the rest.
                if current_model is None:
                    if init_kwargs.get('seed') is not None:
                        set_seed(init_kwargs['seed'],
                                 deterministic=init_kwargs.get('deterministic', False))
                    current_model = self.model_class(**self.model_kwargs)
            else:
                print(
                    f"[RollingTrainer] Window {w_id} | "
                    f"train='{desc}' (rows={len(train_df)}), "
                    f"test={win_start} → {win_end} (rows={len(test_df_w)}), "
                    f"epochs={num_epochs}"
                )
                if current_model is None:
                    raise RuntimeError("current_model is None for w_id >= 1.")

            trainer_model_kwargs: Dict[str, Any] = {"num_epochs": num_epochs}
            if "lr" in self.trainer_kwargs:
                trainer_model_kwargs["lr"] = self.trainer_kwargs["lr"]

            trainer = Trainer(
                model=current_model,
                dataset_train=ds_train,
                dataset_val=ds_val,
                dataset_test=ds_test,
                batch_size=self.batch_size,
                reconcile=self.reconcile,
                model_kwargs=trainer_model_kwargs,
                **init_kwargs,
            )

            if w_id == 0:
                out = trainer.train(**train_kwargs)
            else:
                # An update never reuses a checkpoint, and must not overwrite that of window 0.
                with tempfile.TemporaryDirectory() as tmp:
                    base = train_kwargs.get("saving_directory")
                    folder = f"{os.path.normpath(base)}_window{w_id}" if base else os.path.join(tmp, "window")
                    out = trainer.train(**{**train_kwargs, "force_training": True, "saving_directory": folder})
            preds, targets = out[0], out[1]

            print(
                f"[RollingTrainer] Window {w_id} | "
                f"preds.shape={preds.shape}, targets.shape={targets.shape}"
            )

            current_model = trainer.model
            past_test_dfs.append(test_df_w)

            results.append(
                {
                    "window_index": w_id,
                    "window_start": win_start,
                    "window_end": win_end,
                    "preds": preds,
                    "targets": targets,
                }
            )

        return results

    # -------------------------------------------------------------
    def _run_replay(self) -> List[Dict[str, Any]]:
        """Forecast each window, then take replay steps on recent and past samples."""
        seed = self.trainer_kwargs.get("seed")
        model = self.initial_model
        if model is None:
            print(f"[RollingTrainer] Window 0 model: {self.num_epochs_initial} epochs on the training set")
            init_kwargs = {k: v for k, v in self.trainer_kwargs.items()
                           if k not in {"num_epochs", "patience", "min_delta", "force_training", "allow_unverified",
                                        "saving_directory", "plot_loss", "dynamic_graph", "save",
                                        "batch_size_save"}}
            if seed is not None:
                set_seed(seed, deterministic=init_kwargs.get('deterministic', False))
            model_kwargs = {"num_epochs": self.num_epochs_initial}
            if "lr" in self.trainer_kwargs:
                model_kwargs["lr"] = self.trainer_kwargs["lr"]
            trainer = Trainer(model=self.model_class(**self.model_kwargs), dataset_train=self.ds_train_0,
                              dataset_val=self.ds_val_0, dataset_test=self.ds_test_full,
                              batch_size=self.batch_size, reconcile=False, model_kwargs=model_kwargs,
                              **init_kwargs)
            trainer.train(**self.trainer_kwargs)
            model = trainer.model
        from graphtoolbox.training.online import NodeScaler, ReplayEngine
        engine = ReplayEngine(model, self.ds_train_0.pyg_data, self.num_nodes, self.batch_size,
                              self.replay_steps, self.replay_lr, self.replay_recent, seed,
                              device=DEVICE)
        N = self.num_nodes

        def roll(samples, score):
            preds = []
            for start in range(0, len(samples), per_window):
                window = samples[start:start + per_window]
                if score:
                    preds.append(engine.predict(window))
                engine.observe(window)
            return preds

        per_window = self.step_size // self.out_channels
        if self.warmup_on_val:
            print(f"[RollingTrainer] Replay warm-up on {len(self.ds_val_0.pyg_data)} validation samples")
            roll(self.ds_val_0.pyg_data, score=False)
        test = self.ds_test_full.pyg_data
        preds = roll(test, score=True)
        print(f"[RollingTrainer] Replay: {len(preds)} windows of {per_window} sample(s), "
              f"{self.replay_steps} step(s) at lr={self.replay_lr:g} after each")
        # Window labels come from the test timestamps when they cover the samples.
        label = (lambda i: self.dates[i]) if len(test) * self.out_channels <= self.num_time else (lambda i: None)
        scaler = NodeScaler(self.ds_train_0.scalers_target, self.nodes)
        results = []
        for w_id, (p, start) in enumerate(zip(preds, range(0, len(test), per_window))):
            y = np.stack([d.y.numpy() for d in test[start:start + per_window]])
            stop = min(start + per_window, len(test))
            results.append({
                "window_index": w_id,
                "window_start": label(start * self.out_channels),
                "window_end": label(stop * self.out_channels - 1),
                "preds": torch.from_numpy(scaler.inverse_transform(
                    p.transpose(1, 0, 2).reshape(N, -1))),
                "targets": torch.as_tensor(y.transpose(1, 0, 2).reshape(N, -1), dtype=torch.float32),
            })
        return results
