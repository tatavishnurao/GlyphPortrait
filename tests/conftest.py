import os

import pytest

# Tests never download models. A test that needs a cached model fails loudly instead.
os.environ.setdefault("GLYPHPORTRAIT_OFFLINE", "1")


def pytest_collection_modifyitems(items):
    """Hosted CI runners have changing CPUs, and the ``cpu_exact`` tests compare results that depend on the CPU."""
    if os.environ.get("GLYPHPORTRAIT_SKIP_CPU_EXACT") != "1":
        return
    skip = pytest.mark.skip(reason="cpu_exact: result depends on the CPU type; run it on a local machine")
    for item in items:
        if item.get_closest_marker("cpu_exact"):
            item.add_marker(skip)
