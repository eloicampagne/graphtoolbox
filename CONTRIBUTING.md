# Contributing to GraphToolbox

Report a bug or ask for a feature in the [issues](https://github.com/EDF-Lab/GraphToolbox/issues). For a bug, give a short script that reproduces it and the versions of Python, PyTorch, PyTorch Geometric and GraphToolbox.

## Set up

```sh
git clone https://github.com/EDF-Lab/GraphToolbox.git
cd GraphToolbox
pip install -e ".[dev]"
pytest
```

## Before a pull request

- Add a test in `tests/` for a new feature, and for a bug a test that fails without the fix. The tests use synthetic data and need no download.
- Run the checks of the CI: `pytest` and `flake8 graphtoolbox --select=E9,F63,F7,F82`.
- Update the docstrings and `docs/source/index.rst` if the interface changes. The test suite runs the code blocks of `README.md`, `llms.txt` and the documentation.
- Describe the change in `CHANGELOG.md`, and say so if it modifies forecasts.
- Import an optional dependency inside the function that needs it, with `graphtoolbox._optional.require`, and declare it as an extra in `pyproject.toml`.

## Layout

| Folder | Content |
|---|---|
| `graphtoolbox/` | the package |
| `tests/` | the test suite |
| `docs/` | the documentation (`pip install -e ".[docs]"`, then `sphinx-build docs/source docs/build`) |
| `examples/` | three notebooks that show how to use the package |
| `paper/` | the scripts, configurations and stored forecasts of the paper |

## License

Contributions are distributed under the GPL, version 3 or later, as the rest of the package.
