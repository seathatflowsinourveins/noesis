import hashlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from tests.alpaca_sim import DEFAULT_START_UTC, FaultInjectingAlpacaSim
from tests.test_tv_automation import _valid_alert

from tier0_sota.engine import LIVE_TIERED_VENUE_ID
from tier0_sota.live import execution, paper_farm
from tier0_sota.tv.bridge import PresetOrigin, staged_contract, validate_tv_alert_payload

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


@pytest.fixture
def staged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str, str]:
    monkeypatch.setattr(execution.runner, "verify_live_environment", lambda: False)
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    payload = _valid_alert(
        venue="ALPACA",
        venue_profile=LIVE_TIERED_VENUE_ID,
        ts_utc_ms=int(DEFAULT_START_UTC.timestamp() * 1000),
        session="RTH",
        order_type="STOP_MARKET",
        limit_collar_bps=0,
        data_source="alpaca_sip",
    )
    row = validate_tv_alert_payload(payload, venue="ALPACA")
    row["staged_at_utc"] = DEFAULT_START_UTC.isoformat()
    alert_id = row["alert_id"]
    digest = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
    contract = staged_contract(row, origin=PresetOrigin.SCAN)
    doc = {
        "presets": [dict(reversed(row.items()))],
        "preset_contracts_by_alert_id": {alert_id: contract},
    }
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "staged_tv_presets.json").write_text(json.dumps(doc), encoding="utf-8")
    return shared, alert_id, digest


def test_live_preview_reordered_or_omitted(staged: tuple[Path, str, str], tmp_path: Path) -> None:
    shared, alert_id, digest = staged
    sim = FaultInjectingAlpacaSim.for_live_branch(session="RTH")
    sim.set_price("NVDA", "140.00")
    farm = paper_farm.AlpacaLiveVenueCoordinator(tmp_path / "live", trading_client=sim)
    data = Mock()
    data.get_stock_latest_quote.return_value = {
        "NVDA": SimpleNamespace(bid_price=139.98, ask_price=140.02, timestamp=sim.now)
    }
    preview = partial(
        execution.submit_confirmed_tv_preset_live,
        shared,
        alert_id=alert_id,
        live_manifest_dir=tmp_path / "live",
        dry_run=True,
        now_utc=sim.now,
        farm=farm,
        data_client=data,
    )
    with patch.object(execution, "cost_calibration_allows_entry", return_value=True):
        for result in (preview(expected_preset_sha256=digest), preview()):
            assert result["ok"] is True and result["dry_run"] is True
        assert sim.mutating_call_count == 0


@pytest.mark.parametrize("dry_run", [True, False])
def test_refusal_before_broker(
    staged: tuple[Path, str, str], tmp_path: Path, dry_run: bool, subtests: pytest.Subtests
) -> None:
    shared, alert_id, digest = staged
    live = partial(
        execution.submit_confirmed_tv_preset_live,
        shared,
        alert_id=alert_id,
        live_manifest_dir=tmp_path / "live",
        dry_run=dry_run,
        now_utc=DEFAULT_START_UTC,
    )
    invalid = ("", "   ", "not-hex", "0" * 63, "0" * 65, "g" * 64, 123, True)
    with (
        patch.object(execution, "cost_calibration_allows_entry") as cost,
        patch.object(execution, "build_live_venue_coordinator") as build,
        patch.object(execution, "PaperFarmCoordinator") as paper,
        patch.object(paper_farm.AlpacaPaperLane, "broker_submit") as submit,
    ):
        for value in (*invalid, digest.upper(), f" {digest} ", f"{digest}\n"):
            with (
                subtests.test(value=value),
                pytest.raises(PermissionError, match="invalid expected_preset_sha256"),
            ):
                live(expected_preset_sha256=value)  # ty: ignore[invalid-argument-type]
        for malformed in ("", digest.upper()):
            with pytest.raises(PermissionError, match="invalid expected_preset_sha256"):
                execution.submit_confirmed_tv_preset_paper(
                    shared, alert_id=alert_id, dry_run=dry_run, expected_preset_sha256=malformed
                )
        path = shared / "staged_tv_presets.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["presets"][0]["stop_price"] = 139.0
        path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(PermissionError, match="preset_sha256 mismatch"):
            live(expected_preset_sha256=digest)
        for downstream in (cost, build, paper, submit):
            downstream.assert_not_called()
