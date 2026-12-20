"""Smoke test: every module imports and documents its job."""

import importlib

import pytest

MODULES = [
    "data_loader",
    "web_data",
    "pit",
    "stats_tests",
    "fair_value",
    "signals",
    "backtest",
    "metrics",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    module = importlib.import_module(f"usdmxn.{name}")
    assert module.__doc__
