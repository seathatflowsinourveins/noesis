"""Clean Tier-0 24/5 live Paper Farm automation package (`paper_only=True`).

`performance` and its three re-exports load on first access (PEP 562), not when the package
is imported: `performance` needs `prometheus_client` from the observability dependency group,
and every other submodule (for example `compounding_feedback`, which the read-only manifest
tools use) must stay importable without it. With the group installed, every name resolves to
the same object as before. Without it, the first access to `performance` or one of its names
raises the `ModuleNotFoundError` that names `prometheus_client`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tier0_sota.live.paper_farm import (
    ALPACA_LANE_PROFILES,
    IBKR_PAPER_ACCOUNT,
    PAPER_ALPACA_ENDPOINT,
    AlpacaPaperLane,
    CrossLaneSymbolLock,
    IbkrPaperAdapter,
    PaperFarmCoordinator,
    select_short_or_inverse_fallback,
)
from tier0_sota.live.scanner import (
    DEFAULT_PIN_SYMBOLS,
    ExtremeMoverScanner,
    aggregate_finra_trf_ratios,
    lookup_alpaca_paper_borrow,
    scan_extreme_movers,
)

if TYPE_CHECKING:
    from tier0_sota.live import performance as performance
    from tier0_sota.live.performance import (
        PaperPerformanceAggregator,
        aggregate_paper_farm_performance,
        build_finos_openbb_export,
    )

_PERFORMANCE_EXPORTS = frozenset(
    {
        "PaperPerformanceAggregator",
        "aggregate_paper_farm_performance",
        "build_finos_openbb_export",
    }
)

__all__ = [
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


def __getattr__(name: str) -> Any:
    """Load `performance` and its three re-exports on first access (PEP 562)."""
    if name != "performance" and name not in _PERFORMANCE_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # A plain import statement: it binds the submodule on this package before returning.
    import tier0_sota.live.performance as perf

    if name == "performance":
        return perf
    exports = {
        "PaperPerformanceAggregator": perf.PaperPerformanceAggregator,
        "aggregate_paper_farm_performance": perf.aggregate_paper_farm_performance,
        "build_finos_openbb_export": perf.build_finos_openbb_export,
    }
    globals().update(exports)
    return exports[name]


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, "performance"})
