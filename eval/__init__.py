"""Offline evaluation tooling for DocuMind AI."""

import importlib
from typing import Any


class _RunEvalProxy:
    """Lazy proxy for the run_eval submodule.

    Accessing any attribute on `run_eval` will import the heavy `eval.run_eval`
    module on demand. This avoids executing side-effectful import-time code
    when tests only need to import `run_eval` for isolation.
    """

    def __getattr__(self, name: str) -> Any:
        module = importlib.import_module(".run_eval", __name__)
        return getattr(module, name)


# Provide a package-level name `run_eval` so callers doing
# `from eval import run_eval` receive a lightweight proxy object that only
# imports the real module when its attributes are used.
run_eval = _RunEvalProxy()

__all__ = ["run_eval"]
