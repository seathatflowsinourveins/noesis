"""Offline checks on the committed TradingView ta/14 companion."""

import json
import re
from importlib.util import find_spec
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_PINE_PATH = REPO_ROOT / "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine"


def test_retired_tv_surfaces_are_absent() -> None:
    for module in ("post_alert_sota_cockpit", "tv_indicator_layout_manifest", "cv_e2e_verifier"):
        assert find_spec(f"tier0_sota.tv.{module}") is None
    assert not (REPO_ROOT / "docker/marimo/post_alert_sota_cockpit.py").exists()

    layer = (REPO_ROOT / "docs/ARCHITECTURE_LAYER_MANIFEST.md").read_text()
    assert "The cockpit checks the publisher manifest" not in layer
    for adr in ("0027", "0044"):
        history = (REPO_ROOT / f"docs/adr/ADR-{adr}.md").read_text()
        amendment = history.split("**Amendment, 2026-12-20.**", 1)
        assert len(amendment) == 2
        assert "11 tools" in amendment[1].split("\n\n", 1)[0]


def test_v2_pine_companion_loc_slots_imports_causality_and_alerts() -> None:
    raw_src = V2_PINE_PATH.read_text(encoding="utf-8")
    assert raw_src.startswith("//@version=6")
    assert len(raw_src.splitlines()) < 150
    assert len(re.findall(r"(?m)^(?:plot|plotshape|alertcondition)\(", raw_src)) == 13
    assert re.findall(r"(?m)^import (\S+) as ", raw_src) == [
        "TradingView/ta/14",
        "TradingView/TechnicalRating/3",
        "TradingView/RelativeValue/3",
        "PineCoders/Time/5",
    ]
    assert "barmerge.lookahead_on" not in raw_src
    assert "barmerge.lookahead_off" in raw_src

    alert_msgs = re.findall(r'alertcondition\([^\n]*message="((?:\\.|[^"\\])*)"\)', raw_src)
    assert len(alert_msgs) == 3
    for raw_msg in alert_msgs:
        unescaped = raw_msg.replace('\\"', '"')
        rendered = unescaped.replace("{{ticker}}", "NVDA").replace("{{close}}", "142.50")
        payload = json.loads(rendered)
        assert payload["schema_version"] == "tier0.tv-display-alert.v1"
        assert payload["bar_confirmed"] is True
        assert payload["qty"] == 1
        assert payload["paper_only"] is True
        assert payload["semi_auto_confirmed"] is False
        assert payload["order_eligible"] is False
