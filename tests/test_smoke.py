"""Minimal smoke tests to verify the project layout and test environment."""

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CORE_MODULES = [
    "src",
    "src.data_prep",
    "src.market_basket",
    "src.warehouse",
    "src.simulator",
    "src.optimizer",
    "src.evaluation",
]


def test_python_version() -> None:
    """Verify the runtime satisfies Python 3.11+."""
    assert sys.version_info >= (3, 11)


def test_core_modules_importable() -> None:
    """Verify all placeholder core modules import cleanly with docstrings."""
    for module_name in CORE_MODULES:
        module = importlib.import_module(module_name)
        assert module.__doc__, f"Missing module docstring in {module_name}"


def test_expected_directories_exist() -> None:
    """Verify the standard repository directories are present."""
    for rel_dir in ("data/raw", "data/processed", "src", "notebooks", "tests", "app"):
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"
