"""Pytest configuration ensuring thread-safe headless Matplotlib rendering."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True)
def _cleanup_matplotlib_figures():
    """Close any Matplotlib figures created during a test to avoid resource leaks."""
    yield
    plt.close("all")
