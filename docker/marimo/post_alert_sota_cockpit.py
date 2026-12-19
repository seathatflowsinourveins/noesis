"""RETIRED Marimo Post-Alert Cockpit (Delete-to-Add Grand Reset 2026).

Live Marimo cockpit serving has been retired in favor of the native OpenBB/FINOS
Operate-mode dashboards. Read-only data and contract builders remain available in
``tier0_sota.tv.post_alert_sota_cockpit`` for offline governance tests.
"""

from __future__ import annotations

from typing import Final

RETIRED_MARIMO_COCKPIT: Final[bool] = True
REPLACEMENT_SURFACE: Final[str] = "OpenBB/FINOS Operate-mode native dashboards"
RETIREMENT_REASON: Final[str] = (
    "Marimo cockpit serving hooks retired under Delete-to-Add; "
    "use OpenBB/FINOS Operate-mode native dashboards."
)


def main() -> None:
    """Fail closed when invoked as a retired Marimo cockpit entrypoint."""
    raise SystemExit(RETIREMENT_REASON)


if __name__ == "__main__":
    main()
