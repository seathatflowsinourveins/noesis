"""Offline CLI coverage for the TradingView confirmation digest."""

import hashlib
import json
import sys
from decimal import Decimal
from functools import partial
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from tests.alpaca_sim import DEFAULT_START_UTC, FaultInjectingAlpacaSim
from tests.test_tv_automation import _valid_alert

from tier0_sota.engine import LIVE_TIERED_VENUE_ID
from tier0_sota.live import execution, paper_farm, runner
from tier0_sota.tv.bridge import PresetOrigin, staged_contract, validate_tv_alert_payload

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

PAPER = "--confirm-tv-alert"
LIVE = "--confirm-tv-alert-live"
DIGEST = "--expected-preset-sha256"
PRICE = "--price-limit"


@pytest.mark.parametrize(
    ("mode", "handler"),
    [(PAPER, "submit_confirmed_tv_preset_paper"), (LIVE, "submit_confirmed_tv_preset_live")],
)
@pytest.mark.parametrize("digest", [None, "ab" * 32, " AbC ", ""])
def test_confirm_forwards_digest_verbatim(
    monkeypatch: pytest.MonkeyPatch, mode: str, handler: str, digest: str | None
) -> None:
    options = [] if digest is None else [DIGEST, digest]
    monkeypatch.setattr(sys, "argv", ["runner", mode, "aa00000000000001", "--dry-run", *options])
    confirm = signature(getattr(execution, handler))
    with patch.object(execution, handler, return_value={}) as submit:
        runner.main()
    submit.assert_called_once()
    call = confirm.bind(*submit.call_args.args, **submit.call_args.kwargs)
    call.apply_defaults()
    assert call.arguments["expected_preset_sha256"] == digest


@pytest.mark.parametrize(
    "mode",
    [
        ("--observe",),
        ("--confirm-paper",),
        ("--ibkr-health",),
        ("--supervise-live",),
        ("--live-self-check",),
        ("--live-tier3-status",),
        ("--resolve-parked-fills", "ALPACA_PA1"),
        ("--backfill-since-anchor", "ALPACA_PA1"),
    ],
    ids=lambda mode: mode[0],
)
@pytest.mark.parametrize(("option", "value"), [(DIGEST, "ab" * 32), (DIGEST, ""), (PRICE, "140")])
def test_non_tv_mode_rejects_digest_before_setup(
    monkeypatch: pytest.MonkeyPatch, mode: tuple[str, ...], option: str, value: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["runner", *mode, option, value])
    forbidden = Mock(side_effect=AssertionError("mode setup before digest guard"))
    for name in (
        "default_manifest_dir",
        "_run_resolve_parked_fills_cli",
        "_run_backfill_since_anchor_cli",
        "live_manifest_dir_for",
        "verify_live_environment",
        "IbkrPaperAdapter",
        "run_cycle",
    ):
        monkeypatch.setattr(runner, name, forbidden)
    monkeypatch.setattr(execution, "run_execution", forbidden)
    with pytest.raises(ValueError, match=f"{option} is only supported with"):
        runner.main()
    forbidden.assert_not_called()


def test_price_limit_is_a_price_for_the_live_confirmation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["runner", LIVE, "aa00000000000001", PRICE]
    with patch.object(execution, "submit_confirmed_tv_preset_live", return_value={}) as submit:
        for typo in ("abc", "12,50", "", "nan", "Infinity", "0", "-5", "140_50", "150.e4"):
            monkeypatch.setattr(sys, "argv", [*argv, typo])
            with pytest.raises(SystemExit, match="2"):
                runner.main()
            assert f"{PRICE} needs a positive price, got {typo!r}" in capsys.readouterr().err
        monkeypatch.setattr(sys, "argv", ["runner", PAPER, "aa00000000000001", PRICE, "140.31"])
        with pytest.raises(ValueError, match="--price-limit is only supported with"):
            runner.main()
        submit.assert_not_called()
        monkeypatch.setattr(sys, "argv", [*argv, "140.31"])
        runner.main()
    assert submit.call_args.kwargs["price_limit"] == Decimal("140.31")


@pytest.mark.parametrize("mode", [PAPER, LIVE])
def test_empty_alert_id_reaches_confirmation_validation(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(runner, "verify_live_environment", lambda: False)
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(sys, "argv", ["runner", mode, "", DIGEST, "ab" * 32, "--dry-run"])
    with (
        patch.object(runner, "run_cycle", side_effect=AssertionError("fell through to observe")),
        patch.object(execution, "run_execution", side_effect=AssertionError("started supervisor")),
        pytest.raises(ValueError, match="alert_id must be a non-empty"),
    ):
        runner.main()


def _stage(shared: Path, venue_profile: str) -> tuple[str, str]:
    payload = _valid_alert(
        venue="ALPACA",
        venue_profile=venue_profile,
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
    shared.mkdir()
    (shared / "staged_tv_presets.json").write_text(json.dumps(doc), encoding="utf-8")
    return alert_id, digest


@pytest.mark.parametrize("mode", [PAPER, LIVE])
def test_dry_run_verifies_staged_preset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    subtests: pytest.Subtests,
    mode: str,
) -> None:
    shared = tmp_path / "shared"
    profile = LIVE_TIERED_VENUE_ID if mode == LIVE else "ALPACA_PAPER_1000"
    alert_id, digest = _stage(shared, profile)
    argv = ["runner", mode, alert_id, "--manifest-dir", str(shared), "--dry-run", DIGEST]
    monkeypatch.setattr(runner, "verify_live_environment", lambda: False)
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)

    with (
        patch.object(execution, "build_live_venue_coordinator") as build,
        patch.object(execution, "PaperFarmCoordinator") as paper,
    ):
        for invalid in ("", digest.upper(), f" {digest} ", digest[:-1], digest + "0", "g" * 64):
            monkeypatch.setattr(sys, "argv", [*argv, invalid])
            with (
                subtests.test(value=invalid),
                pytest.raises(PermissionError, match="invalid expected_preset_sha256"),
            ):
                runner.main()
        monkeypatch.setattr(sys, "argv", [*argv, "0" * 64])
        with pytest.raises(PermissionError, match="preset_sha256 mismatch"):
            runner.main()
        build.assert_not_called()
        paper.assert_not_called()

    data = Mock()
    data.get_stock_latest_quote.return_value = {
        "NVDA": SimpleNamespace(bid_price=139.98, ask_price=140.02, timestamp=DEFAULT_START_UTC)
    }
    if mode == LIVE:
        sim = FaultInjectingAlpacaSim.for_live_branch(session="RTH")
        sims = [sim]
        live = paper_farm.AlpacaLiveVenueCoordinator(
            runner.live_manifest_dir_for(shared), trading_client=sim
        )
        monkeypatch.setattr(
            execution,
            "submit_confirmed_tv_preset_live",
            partial(
                execution.submit_confirmed_tv_preset_live,
                now_utc=sim.now,
                farm=live,
                data_client=data,
            ),
        )
    else:
        clients = {
            acct: FaultInjectingAlpacaSim(session="RTH") for acct in paper_farm.ALPACA_LANE_PROFILES
        }
        sims = list(clients.values())
        farm = paper_farm.PaperFarmCoordinator(shared, alpaca_clients=clients)
        monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
        monkeypatch.setattr(
            execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=data)
        )
        monkeypatch.setattr(
            execution,
            "submit_confirmed_tv_preset_paper",
            partial(execution.submit_confirmed_tv_preset_paper, now_utc=DEFAULT_START_UTC),
        )
    for client in sims:
        client.set_price("NVDA", "140.00")
    monkeypatch.setattr(sys, "argv", [*argv, digest])
    with patch.object(execution, "cost_calibration_allows_entry", return_value=True):
        runner.main()
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True and result["dry_run"] is True
    assert result["alert_id"] == alert_id
    assert all(client.mutating_call_count == 0 for client in sims)
