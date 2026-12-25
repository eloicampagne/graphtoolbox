"""Import of the optional dependencies, declared as extras in ``pyproject.toml``."""

from importlib import import_module


def require(module, extra):
    """
    Import an optional dependency when a function needs it.

    Parameters
    ----------
    module : str
        Name of the module to import.
    extra : str
        Extra of GraphToolbox that installs it.

    Returns
    -------
    module
        The imported module.

    Raises
    ------
    ImportError
        If the module is not installed. The message gives the command that installs it.
    """
    try:
        return import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"This feature requires `{module}`, an optional dependency. "
            f"Install it with `pip install GraphToolbox[{extra}]`."
        ) from exc
