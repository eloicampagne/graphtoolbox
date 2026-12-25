"""Random seeds and deterministic kernels.

A run is reproducible only if every source of randomness is fixed before it is
used: the weight initialization (when the model is built), the order of the
training mini-batches (when the loader is iterated), dropout, and the sampler of
a hyperparameter search. ``set_seed`` fixes the global generators of Python,
NumPy and PyTorch; ``loader_generator`` gives a training loader its own
generator, so that its shuffling does not depend on what else consumed the
global one.

Fixing seeds is not sufficient on an accelerator: several CUDA reductions are
nondeterministic, and MPS offers no deterministic mode. ``deterministic=True``
asks PyTorch for deterministic kernels where they exist (CUDA, CPU) and warns
where they do not. Bitwise reproducibility is guaranteed on CPU only.
"""

import functools
import hashlib
import inspect
import json
import os
import platform
import random
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> int:
    """Seed Python, NumPy and PyTorch, optionally with deterministic kernels.

    Call it before building the model: the weights are drawn at construction,
    so a seed set afterwards (for instance by ``Trainer(seed=...)``) only fixes
    the batch order and dropout.

    Parameters
    ----------
    seed : int
        Seed for every global generator.
    deterministic : bool, default=False
        If True, request deterministic algorithms from PyTorch
        (``torch.use_deterministic_algorithms(True, warn_only=True)``), disable
        cuDNN autotuning and set ``CUBLAS_WORKSPACE_CONFIG``. Some operators are
        slower in this mode. These settings are process-wide and persist: a
        later call with ``deterministic=False`` does not undo them. cuBLAS reads
        ``CUBLAS_WORKSPACE_CONFIG`` when CUDA starts, so on GPU call this before
        anything touches CUDA.

    Notes
    -----
    ``PYTHONHASHSEED`` is exported for subprocesses only; the hash seed of the
    running interpreter is fixed at startup.

    Returns
    -------
    int
        The seed, for logging.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def loader_generator(seed: Optional[int]) -> Optional[torch.Generator]:
    """A CPU generator for a shuffling loader, or None when no seed is given."""
    if seed is None:
        return None
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def _digest(arrays) -> str:
    """Hash of a sequence of tensors or arrays: values, dtypes and shapes."""
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def dataset_fingerprints(*datasets) -> Dict[str, str]:
    """Fingerprints of the graph and of the data that a model reads in some datasets.

    ``"graph"`` covers the edges and their weights. ``"data"`` covers the inputs,
    targets and masks of every sample, and the scalers. Both depend on the values
    only, not on the name of the graph, the dates or the paths. A value that no
    sample and no scaler reads does not count.
    """
    def edges():
        for ds in datasets:
            previous = None                         # a graph counts with the position where it starts
            for i in range(len(ds)):
                s = ds[i]
                pair = (s.edge_index, getattr(s, "edge_weight", None))
                if previous is None or any(a is not b for a, b in zip(pair, previous)):
                    # Samples usually share one graph, or hold equal copies of it.
                    if previous is None or not all(a is b or (a is not None and b is not None and torch.equal(a, b))
                                                   for a, b in zip(pair, previous)):
                        yield np.array(i)
                        yield from (np.empty(0) if a is None else a for a in pair)
                    previous = pair

    def values():
        for ds in datasets:
            for i in range(len(ds)):
                s = ds[i]
                yield from (getattr(s, k) for k in ("x", "y_scaled", "y", "mask_y") if getattr(s, k, None) is not None)
            for scalers in (getattr(ds, "scalers_feat", None), getattr(ds, "scalers_target", None)):
                for node in getattr(ds, "nodes", ()) if scalers else ():
                    yield from (getattr(scalers[node], k) for k in ("scale_", "min_") if hasattr(scalers[node], k))

    return {"graph": _digest(edges()), "data": _digest(values())}


def environment(device=None) -> Dict[str, object]:
    """Versions, device and number of CPU threads of the current run.

    The number of threads changes the order of the floating-point sums, so two runs
    with the same seed and different thread counts can give different forecasts.
    """
    def of(package):
        try:
            return version(package)
        except PackageNotFoundError:
            return None

    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "torch_geometric": of("torch-geometric"), "numpy": np.__version__,
            "graphtoolbox": of("GraphToolbox"), "device": None if device is None else str(device),
            "threads": torch.get_num_threads()}


def plain(value: Any) -> Any:
    """A description of a setting made of JSON types, equal for equal settings.

    Classes give their name and arrays a fingerprint. An object without a stable
    description, such as a lambda, never equals the one of another run.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if torch.is_tensor(value) or isinstance(value, np.ndarray):
        return f"array {_digest([value])}"
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, range)):
        return [plain(v) for v in value]
    return repr(value)


def records_arguments(init):
    """Decorate the ``__init__`` of a model: its arguments, defaults included, are kept in ``init_config``.

    A subclass with its own ``__init__`` does not get ``init_config``, which would miss its arguments.
    ``init_seed`` keeps the seed in effect when the weights are drawn.
    """
    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        seed = torch.initial_seed()
        init(self, *args, **kwargs)
        self.init_seed = seed
        if type(self).__init__ is wrapper:
            bound = inspect.signature(init).bind(self, *args, **kwargs)
            bound.apply_defaults()
            self.init_config = plain({k: v for k, v in list(bound.arguments.items())[1:]})
    return wrapper


def peak_memory_mb(device=None) -> Optional[float]:
    """Peak memory in MB: of PyTorch on a CUDA device, of the whole process otherwise (None on Windows).

    The peak of a process never decreases, and includes the data. To compare models on
    CPU, train each one in its own process.
    """
    if device is not None and torch.device(device).type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2 ** 20
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2 ** 20 if platform.system() == "Darwin" else 2 ** 10)       # bytes on macOS, KB elsewhere


def _key_file(path) -> str:
    return os.fspath(path) + ".json"


def _as_json(key: Dict) -> Dict:
    return json.loads(json.dumps(plain(key)))


def stored_result(path, key: Dict) -> bool:
    """Whether ``path`` holds the result described by ``key``, for scripts that skip finished runs.

    ``key`` holds what the result depends on, for example ``dataset_fingerprints(train, val, test)``,
    ``model.init_config``, the seed and the training settings. Returns False when there is no
    file. A file without a record, or recorded with another key, raises a ``ValueError``: it is
    neither reused nor overwritten.
    """
    if not os.path.exists(path):
        return False
    try:
        with open(_key_file(path)) as f:
            known = json.load(f)
    except (OSError, ValueError):
        raise ValueError(f"{path} has no record of what it was computed from. Use another folder, or move it away.") from None
    key = _as_json(key)
    changed = sorted(k for k in set(known) | set(key) if known.get(k) != key.get(k))
    if changed:
        raise ValueError(f"{path} was computed with other values of: {', '.join(changed)}. "
                         "Use another folder, or move it away.")
    return True


def save_result(path, result, key: Dict) -> None:
    """Save ``result`` with ``torch.save``, and ``key`` next to it, for ``stored_result``.

    The key is written first and the result appears at once, so that an interruption never
    leaves a result with a missing or an older key.
    """
    write_json(_key_file(path), _as_json(key))
    torch.save(result, os.fspath(path) + ".tmp")
    os.replace(os.fspath(path) + ".tmp", path)


def write_json(path, content: Dict) -> None:
    """Write a JSON file that appears complete or not at all."""
    with open(os.fspath(path) + ".tmp", "w") as f:
        json.dump(content, f, indent=1, sort_keys=True)
    os.replace(os.fspath(path) + ".tmp", path)
