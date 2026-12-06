"""Observe the in-memory watchlist payload received by a real ticket-pack consumer."""

from typing import Any
from unittest.mock import patch

from tier0_sota.tv import tickets


def refresh_with_payload(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    with patch.object(
        tickets,
        "build_tv_alert_and_screener_blueprints",
        wraps=tickets.build_tv_alert_and_screener_blueprints,
    ) as blueprints:
        doc = tickets.refresh_tickets_from_paths(**kwargs)
    blueprints.assert_called_once()
    return doc, blueprints.call_args.kwargs["watchlist_payload"]
