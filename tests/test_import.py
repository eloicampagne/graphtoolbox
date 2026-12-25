"""Smoke tests: the package and its public API import without heavy data."""

import subprocess
import sys


def test_package_version():
    import graphtoolbox
    assert isinstance(graphtoolbox.__version__, str) and graphtoolbox.__version__


def test_public_symbols_import():
    from graphtoolbox.models import (
        AdditiveGraphModel, ConvAdapter, CovariateSeq2Seq, TemporalGNN,
        arimax_forecast, myGNN,
    )
    from graphtoolbox.training import Trainer, MAPE, RMSE, set_device
    from graphtoolbox.evaluation import (
        diebold_mariano, bootstrap_metric, model_confidence_set, pairwise_dm,
    )
    # reference them so linters do not flag unused imports
    assert all(obj is not None for obj in (
        myGNN, ConvAdapter, TemporalGNN, AdditiveGraphModel,
        CovariateSeq2Seq, arimax_forecast,
        Trainer, MAPE, RMSE, set_device,
        diebold_mariano, bootstrap_metric, model_confidence_set, pairwise_dm,
    ))


def test_import_without_optional_dependencies():
    """Every module imports, and a feature names its extra, when the extras are not installed."""
    code = """
import importlib, pkgutil, sys
for name in ("optuna_dashboard", "umap", "cvxopt", "IPython", "mpl_toolkits.basemap",
             "statsmodels", "xgboost", "pygam", "chronos"):
    sys.modules[name] = None
import graphtoolbox
for module in pkgutil.walk_packages(graphtoolbox.__path__, "graphtoolbox."):
    importlib.import_module(module.name)
from graphtoolbox.utils.GL_3SR import FGL_3SR
import numpy as np
try:
    FGL_3SR(verbose=False).fit(np.random.default_rng(0).normal(size=(4, 20)))
except ImportError as error:
    assert "GraphToolbox[gl3sr]" in str(error), error
else:
    raise AssertionError("cvxopt is hidden, so GL-3SR should not run")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
