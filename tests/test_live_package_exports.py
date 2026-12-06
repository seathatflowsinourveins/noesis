"""Public import contract of `tier0_sota.live` with `performance` loaded on first access."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

PUBLIC_NAMES = [
    "ALPACA_LANE_PROFILES",
    "DEFAULT_PIN_SYMBOLS",
    "IBKR_PAPER_ACCOUNT",
    "PAPER_ALPACA_ENDPOINT",
    "AlpacaPaperLane",
    "CrossLaneSymbolLock",
    "ExtremeMoverScanner",
    "IbkrPaperAdapter",
    "PaperFarmCoordinator",
    "PaperPerformanceAggregator",
    "aggregate_finra_trf_ratios",
    "aggregate_paper_farm_performance",
    "build_finos_openbb_export",
    "lookup_alpaca_paper_borrow",
    "scan_extreme_movers",
    "select_short_or_inverse_fallback",
]
PERFORMANCE_NAMES = (
    "PaperPerformanceAggregator",
    "aggregate_paper_farm_performance",
    "build_finos_openbb_export",
)


def test_all_names_and_identities_are_unchanged() -> None:
    live = importlib.import_module("tier0_sota.live")
    paper_farm = importlib.import_module("tier0_sota.live.paper_farm")
    scanner = importlib.import_module("tier0_sota.live.scanner")
    assert live.__all__ == PUBLIC_NAMES
    performance = importlib.import_module("tier0_sota.live.performance")
    for name in PUBLIC_NAMES:
        owner = (
            performance
            if name in PERFORMANCE_NAMES
            else paper_farm
            if hasattr(paper_farm, name)
            else scanner
        )
        assert getattr(live, name) is getattr(owner, name), name
    assert live.performance is performance
    assert set(PUBLIC_NAMES) | {"performance"} <= set(dir(live))


def test_from_package_access_star_import_and_unknown_names() -> None:
    from tier0_sota.live import (
        PaperPerformanceAggregator,
        aggregate_paper_farm_performance,
        build_finos_openbb_export,
        performance,
    )

    assert PaperPerformanceAggregator is performance.PaperPerformanceAggregator
    assert aggregate_paper_farm_performance is performance.aggregate_paper_farm_performance
    assert build_finos_openbb_export is performance.build_finos_openbb_export
    namespace: dict[str, object] = {}
    exec("from tier0_sota.live import *", namespace)  # noqa: S102
    assert sorted(k for k in namespace if not k.startswith("__")) == sorted(PUBLIC_NAMES)
    live = importlib.import_module("tier0_sota.live")
    with pytest.raises(AttributeError, match="no_such_name_505"):
        _ = live.no_such_name_505
    assert not hasattr(live, "no_such_name_505")


def test_default_runner_and_submodule_imports() -> None:
    from tier0_sota.live import execution, merit, runner, scanner

    assert runner.__name__ == "tier0_sota.live.runner"
    assert execution.__name__ == "tier0_sota.live.execution"
    assert merit.__name__ == "tier0_sota.live.merit"
    assert scanner.__name__ == "tier0_sota.live.scanner"


_NO_PROMETHEUS = """
import importlib.abc, json, sys
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "prometheus_client" or name.startswith("prometheus_client."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None
sys.meta_path.insert(0, _Block())
sys.path[:0] = ["src"]
import tier0_sota.live as live
from tier0_sota.live import ALPACA_LANE_PROFILES, scanner
from tier0_sota.live.compounding_feedback import read_json_retry
out = {"all": len(live.__all__), "performance_loaded": "tier0_sota.live.performance" in sys.modules}
for label, code in (
    ("attribute", "live.performance"),
    ("from_import", "from tier0_sota.live import performance"),
    ("export", "from tier0_sota.live import build_finos_openbb_export"),
    ("direct", "import tier0_sota.live.performance"),
):
    try:
        exec(code)
        out[label] = None
    except ModuleNotFoundError as exc:
        out[label] = [type(exc).__name__, exc.name]
try:
    live.no_such_name_505
    out["unknown"] = None
except AttributeError:
    out["unknown"] = "AttributeError"
print(json.dumps(out))
"""


def test_package_imports_without_prometheus_and_performance_names_it() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _NO_PROMETHEUS],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    import json

    out = json.loads(proc.stdout.strip().splitlines()[-1])
    missing = ["ModuleNotFoundError", "prometheus_client"]
    assert out == {
        "all": 16,
        "performance_loaded": False,
        "attribute": missing,
        "from_import": missing,
        "export": missing,
        "direct": missing,
        "unknown": "AttributeError",
    }
