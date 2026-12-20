"""Observe the in-memory watchlist payload received by a real ticket-pack consumer."""

import json
from datetime import UTC, datetime
from pathlib import Path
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


def available_scan(doc: dict[str, Any], now: Any = None) -> dict[str, Any]:
    """Supply the v2 scanner's successful generation metadata for synthetic entries."""
    stamp = now.isoformat() if now is not None else doc["generated_at_utc"]
    return {
        **doc,
        **scan_clock(stamp),
        "schema_version": "tier0.whole-market-movers.v2",
        "ranked_count": len(doc["entries"]),
    }


def scan_clock(stamp: str) -> dict[str, Any]:
    digest = "a" * 64
    return {
        "generated_at_utc": stamp,
        "market_data_feed": "sip",
        "scan_code_digest": digest,
        "scan_clock_evidence": {"generated_at_utc": stamp, "scan_code_digest": digest},
    }


def scan_json(doc: dict[str, Any], **kwargs: Any) -> str:
    return json.dumps(available_scan(doc), **kwargs)


def complete_pack(pack: Path, now: datetime | None = None) -> None:
    """Seed current local evidence for dashboards with synthetic ticket data."""
    if not tickets.sync_pine_scripts_to_pack(pack):
        raise AssertionError("Could not seed the committed Pine script in the test pack")
    for key in (
        "live_half_auto_tickets",
        "tv_compounding_manifest",
        "finos_tv_cockpit",
        "staged_scan_presets",
        "tv_upstream_sota_convergence_manifest",
        "tv_alert_and_screener_blueprints",
    ):
        path = pack / f"{key}.json"
        if not path.exists():
            empty = {
                "live_half_auto_tickets": {"tickets": [], "standby_presets": []},
                "staged_scan_presets": {"presets": []},
            }
            path.write_text(json.dumps(empty.get(key, {})))
    (pack / "tv_mcp_sync_receipt.json").write_text(
        json.dumps(
            {
                "ok": True,
                "complete": True,
                "pack_id": "fixture",
                "coordination_written": (pack / "tv_engine_coordination_manifest.json").exists(),
                "pine_destination_parity_ok": True,
                "generated_at_utc": (now or datetime.now(UTC)).isoformat(),
            }
        )
    )
