"""Wave 5 Sentinel R2 regressions for the surviving counterexamples.

4. SIP capture: Sep 15 historical alert with caller `now_utc=alert_ts` invoking live `get_asset()`.
5. SIP capture: `EntrySipQuote` bool coercion of `(1, 0, "true")` bypassing strict SHORT checks.
6. SIP capture: missing/premature `graded_at` reaching optuna_ready + Oct 19 retro quarantine.
7. SIP capture: mixed missing classification erasing chase count + 3x -150 bps unclassified loss.
8. SIP capture (DuckDB): legacy pre-`classification` `alert_sip_outcomes` idempotent migration.
9. Catalyst research: explicit `omniroute-direct` accepting `"omniroute"`/`"changeme"` keys.
10. Lane wiring: `echo test`, unpinned image + `echo` digest, and `LOCKED_UPSTREAM_PINS = {}`.
11. DSPy CLI: Google Hydrogen & Anthropic Sonnet invocations verify requested `--model`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pandas_market_calendars as mcal
import pytest
from evals.lane_upstream_wiring.verify_lane_wiring import (
    _verify_promptfoo_workflow_yaml,
    _verify_terminal_manifest_ast_pin,
)
from pydantic import ValidationError

from tier0_sota.catalyst_research import (
    OMNIROUTE_EMERGENCY_FALLBACK_ENV,
    OmniRouteDirectPolicyError,
    resolve_omniroute_direct_config,
    run_catalyst_dspy_reflection,
)
from tier0_sota.tv import sip_alert_outcome_capture as sip

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubObj:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


class _StubDataClient:
    def __init__(
        self,
        *,
        quotes: dict[str, list[Any]],
        trades: dict[str, list[Any]],
        daily_bars: dict[str, list[Any]],
        bars: dict[str, list[Any]],
    ) -> None:
        self._quotes = quotes
        self._trades = trades
        self._daily_bars = daily_bars
        self._bars = bars

    def get_stock_quotes(self, req: Any) -> dict[str, list[Any]]:
        sym = req.symbol_or_symbols
        return {sym: list(self._quotes.get(sym, []))}

    def get_stock_trades(self, req: Any) -> dict[str, list[Any]]:
        sym = req.symbol_or_symbols
        return {sym: list(self._trades.get(sym, []))}

    def get_stock_bars(self, req: Any) -> dict[str, list[Any]]:
        sym = req.symbol_or_symbols
        tf_str = str(getattr(req, "timeframe", "")).lower()
        if "day" in tf_str:
            return {sym: list(self._daily_bars.get(sym, []))}
        return {sym: list(self._bars.get(sym, []))}


class _RecordingTradingClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_asset(self, symbol: str) -> Any:
        self.calls.append(symbol)
        return _StubObj(symbol=symbol, shortable=True, easy_to_borrow=True)


# --- #4: Historical Sep 15 alert with caller now_utc=alert_ts refuses live get_asset() ---------


def test_r2_p1_04_historical_alert_with_caller_now_utc_refuses_live_get_asset() -> None:
    """Historical Sep 15 alert never calls live `get_asset()` even if `now_utc=alert_ts`."""
    alert_ts = datetime(2026, 9, 15, 14, 30, 0, tzinfo=UTC)
    daily_bars = [
        _StubObj(
            timestamp=datetime(2026, 9, d, 20, 0, tzinfo=UTC),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1_000_000,
        )
        for d in (1, 2, 3, 4, 8, 9, 10, 11, 14)
    ]
    data_stub = _StubDataClient(
        quotes={
            "NVDA": [
                _StubObj(
                    bid_price=99.98,
                    ask_price=100.02,
                    timestamp=alert_ts - timedelta(seconds=2),
                )
            ]
        },
        trades={"NVDA": [_StubObj(price=100.00, timestamp=alert_ts - timedelta(seconds=1))]},
        daily_bars={"NVDA": daily_bars},
        bars={
            "NVDA": [
                _StubObj(
                    timestamp=datetime(2026, 9, 15, 14, 25, 0, tzinfo=UTC),
                    open=100.0,
                    high=101.0,
                    low=99.5,
                    close=100.5,
                    volume=50_000,
                )
            ]
        },
    )
    trading_stub = _RecordingTradingClient()
    clock_t = [1000.0]
    adapter = sip.AlpacaSipCaptureAdapter(
        data_client=data_stub,
        trading_client=trading_stub,
        token_bucket=sip.AlpacaReadTokenBucket(
            max_rpm=Decimal("10"),
            clock_fn=lambda: clock_t[0],
            sleep_fn=lambda s: clock_t.__setitem__(0, clock_t[0] + s),
        ),
    )
    quote = adapter.capture_entry_sip_quote(
        event_id="e" * 64,
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        include_borrow_status=True,
        now_utc=alert_ts,  # caller attempts to forge now_utc == alert_ts!
    )
    assert trading_stub.calls == []
    assert quote.shortable is None
    assert quote.easy_to_borrow is None


# --- #5: EntrySipQuote rejects non-bool (1, 0, "true") strictly at construction ----------------


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("shortable", 1),
        ("ssr_active", 0),
        ("easy_to_borrow", "true"),
        ("shortable", "1"),
    ],
)
def test_r2_p1_05_entry_sip_quote_rejects_non_bool_coercion(
    field_name: str, bad_value: Any
) -> None:
    """`EntrySipQuote` rejects int/str bool coercion on shortable/ssr_active/easy_to_borrow."""
    kwargs: dict[str, Any] = {
        "event_id": "a" * 64,
        "feed": "sip",
        "bid": Decimal("100.00"),
        "ask": Decimal("100.04"),
        "mid": Decimal("100.020000"),
        "spread_bps": Decimal("3.9992"),
        "quote_age_sec": Decimal("1.0000"),
        "quote_book_state": "TWO_SIDED_VALID",
        "quote_ts_utc": datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
        field_name: bad_value,
    }
    with pytest.raises(ValidationError, match="strict bool"):
        sip.EntrySipQuote(**kwargs)


# --- #6: Missing/premature graded_at & Oct 19 retrospective quarantine blocked -----------------


def test_r2_p1_06_missing_or_premature_graded_at_and_retrospective_quarantine_blocked() -> None:
    """Missing/premature graded_at fails closed; Oct 19 grades block Oct 1 retro quarantine."""
    nyse_22 = [
        ts.date()
        for ts in mcal.get_calendar("NYSE").valid_days(
            start_date="2026-08-03", end_date="2026-09-30"
        )
    ][:22]

    # Case A: 32 rows missing graded_at -> optuna_ready=False
    missing_rows: list[dict[str, Any]] = [
        {
            "event_id": f"{i:064x}",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": datetime(
                nyse_22[i % 22].year,
                nyse_22[i % 22].month,
                nyse_22[i % 22].day,
                15,
                i % 60,
                tzinfo=UTC,
            ),
            "maturity_state": "MATURE_GRADED",
            "classification": "TRUE_EARLY_META_TREND",
            "net_return_bps": Decimal("90"),
        }
        for i in range(32)
    ]
    v_missing = sip.evaluate_per_track_readiness(
        missing_rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.15},
    )[sip.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_missing.optuna_ready is False
    assert v_missing.mature_n == 0
    assert "MISSING_OR_PREMATURE_GRADED_AT" in v_missing.failure_reasons

    # Case B: 32 prematurely graded rows (graded_at = fired + 5m on 15m horizon) -> fail closed
    premature_rows = [
        {
            **r,
            "graded_at": r["fired_at_utc"] + timedelta(minutes=5),
        }
        for r in missing_rows
    ]
    v_premature = sip.evaluate_per_track_readiness(
        premature_rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.15},
    )[sip.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_premature.optuna_ready is False
    assert v_premature.mature_n == 0
    assert "MISSING_OR_PREMATURE_GRADED_AT" in v_premature.failure_reasons

    # Case C: Oct 1 alerts graded on Oct 19 MUST NOT trigger retrospective quarantine on Oct 1!
    oct1_fired = datetime(2026, 10, 1, 14, 30, tzinfo=UTC)
    oct19_graded = datetime(2026, 10, 19, 15, 0, tzinfo=UTC)
    retro_outcomes = [
        {
            "event_id": f"{100 + i:064x}",
            "symbol": "TOXIC",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": oct1_fired + timedelta(minutes=i * 5),
            "graded_at": oct19_graded,
            "maturity_state": "MATURE_GRADED",
            "classification": "POST_INCENTIVE_CHASE_TRAP",
            "net_return_bps": Decimal("-180"),
            "stopped_out_before_be": True,
        }
        for i in range(3)
    ]
    q_oct1 = sip.evaluate_symbol_quarantines(
        retro_outcomes,
        horizon="15m",
        as_of_utc=datetime(2026, 10, 1, 18, 0, tzinfo=UTC),
    )
    assert q_oct1 == ()


# --- #7: Mixed missing classification preserves chase count + unclassified losses quarantined --


def test_r2_p1_07_mixed_classification_preserves_chase_and_quarantines_unclassified_losses() -> (
    None
):
    """Observed chase count is preserved when other rows lack classification; losses quarantine."""
    nyse_22 = [
        ts.date()
        for ts in mcal.get_calendar("NYSE").valid_days(
            start_date="2026-08-03", end_date="2026-09-30"
        )
    ][:22]
    mixed_rows: list[dict[str, Any]] = []
    for i in range(30):
        d = nyse_22[i % 22]
        fired = datetime(d.year, d.month, d.day, 15, i % 60, tzinfo=UTC)
        row: dict[str, Any] = {
            "event_id": f"{200 + i:064x}",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": fired,
            "graded_at": fired + timedelta(minutes=20),
            "maturity_state": "MATURE_GRADED",
            "net_return_bps": Decimal("60"),
        }
        if i < 15:
            row["classification"] = "POST_INCENTIVE_CHASE_TRAP"
        # rows 15..29 omit classification intentionally
        mixed_rows.append(row)

    v_mixed = sip.evaluate_per_track_readiness(
        mixed_rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.15},
    )[sip.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_mixed.optuna_ready is False
    assert v_mixed.chase_count == 15  # NEVER erased to 0!
    assert "MISSING_OR_INVALID_CLASSIFICATION" in v_mixed.failure_reasons

    # 3x -150 bps missing-classification outcomes MUST trigger symbol quarantine!
    t0 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    unclassified_loss_rows = [
        {
            "event_id": f"{300 + i:064x}",
            "symbol": "LOSSY",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": t0 + timedelta(minutes=i * 5),
            "graded_at": t0 + timedelta(minutes=i * 5 + 20),
            "maturity_state": "MATURE_GRADED",
            "classification": None,
            "net_return_bps": Decimal("-150"),
        }
        for i in range(3)
    ]
    entries = sip.evaluate_symbol_quarantines(
        unclassified_loss_rows,
        horizon="15m",
        as_of_utc=t0 + timedelta(hours=1),
    )
    assert len(entries) == 1
    assert entries[0].symbol == "LOSSY"
    assert "HIGH_ADVERSE_FAILURE_RATE" in entries[0].reasons


# --- #8 (CRITICAL): DuckDB legacy table migration adds `classification` idempotently -----------


def test_r2_p1_08_duckdb_legacy_table_migrates_classification_column_idempotently() -> None:
    """Pre-existing DuckDB `alert_sip_outcomes` without `classification` migrates cleanly."""
    con = duckdb.connect(":memory:")
    try:
        # Execute the first 3 DDLs (events, quotes, forward bars) and create a LEGACY
        # `alert_sip_outcomes` table WITHOUT the `classification` column.
        for ddl in sip._DUCKDB_DDL[:-1]:
            con.execute(ddl)
        con.execute(
            """
            CREATE TABLE alert_sip_outcomes (
                event_id VARCHAR(64) NOT NULL REFERENCES alert_events_canonical(event_id),
                horizon VARCHAR NOT NULL,
                maturity_state VARCHAR NOT NULL,
                bars_evaluated INTEGER NOT NULL DEFAULT 0,
                expected_bars INTEGER NOT NULL DEFAULT 0,
                fwd_return_bps DECIMAL(12, 4),
                mfe_bps DECIMAL(12, 4),
                mae_bps DECIMAL(12, 4),
                eff_spread_bps DECIMAL(12, 4),
                borrow_cost_bps DECIMAL(12, 4),
                net_return_bps DECIMAL(12, 4),
                execution_state VARCHAR,
                unfilled_collar_exposure BOOLEAN NOT NULL DEFAULT FALSE,
                ffill_no_trade BOOLEAN NOT NULL DEFAULT FALSE,
                graded_at TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (event_id, horizon)
            )
            """
        )
        cols_before = {
            row[1] for row in con.execute("PRAGMA table_info('alert_sip_outcomes')").fetchall()
        }
        assert "classification" not in cols_before

        # Instantiating SipCaptureStore twice verifies idempotent ALTER TABLE migration.
        store = sip.SipCaptureStore(con)
        sip.SipCaptureStore(con)
        cols_after = {
            row[1] for row in con.execute("PRAGMA table_info('alert_sip_outcomes')").fetchall()
        }
        assert "classification" in cols_after

        fired = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
        ev = sip.CanonicalAlertEvent(
            event_id="f" * 64,
            source="tv_cloud_alerts_live_cache",
            symbol="NVDA",
            side="LONG",
            track=1,
            fired_at_utc=fired,
            data_origin="LIVE_SIP_PROSPECTIVE",
        )
        store.upsert_alert_event(ev)
        rec = sip.SipHorizonOutcomeRecord(
            event_id=ev.event_id,
            horizon="15m",
            maturity_state="MATURE_GRADED",
            bars_evaluated=15,
            expected_bars=15,
            fwd_return_bps=Decimal("100.0000"),
            mfe_bps=Decimal("120.0000"),
            mae_bps=Decimal("-10.0000"),
            eff_spread_bps=Decimal("4.0000"),
            borrow_cost_bps=Decimal("0.0000"),
            net_return_bps=Decimal("96.0000"),
            execution_state="HELD_TO_HORIZON",
            classification="TRUE_EARLY_META_TREND",
            graded_at=fired + timedelta(minutes=20),
        )
        store.upsert_sip_outcome(rec)
        stored = con.execute(
            "SELECT classification FROM alert_sip_outcomes WHERE event_id = ?",
            [ev.event_id],
        ).fetchone()
        assert stored == ("TRUE_EARLY_META_TREND",)
    finally:
        con.close()


# --- #9: Explicit omniroute-direct rejects placeholder keys before reachability probe ----------


@pytest.mark.parametrize("placeholder_key", ["omniroute", "changeme", "dummy", "placeholder"])
def test_r2_p1_09_explicit_omniroute_direct_rejects_placeholder_keys(
    placeholder_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit `omniroute-direct` refuses placeholder keys unconditionally before socket probe."""
    env = {OMNIROUTE_EMERGENCY_FALLBACK_ENV: "false"}
    with pytest.raises(OmniRouteDirectPolicyError, match="placeholder"):
        resolve_omniroute_direct_config(api_key=placeholder_key, env=env)

    probe_called = False

    def _forbid_probe(*_args: Any, **_kwargs: Any) -> bool:
        nonlocal probe_called
        probe_called = True
        return True

    import evals.catalyst_research_eval as cat_eval

    monkeypatch.setattr(cat_eval, "endpoint_reachable", _forbid_probe)
    with pytest.raises(OmniRouteDirectPolicyError, match="placeholder"):
        run_catalyst_dspy_reflection(
            "earnings catalyst",
            offline=False,
            transport_mode="omniroute-direct",
            api_key=placeholder_key,
            env=env,
        )
    assert probe_called is False


# --- #10: Lane wiring rejects echo-wrapped CLI, unpinned image + echo digest, AST overwrite ----


def test_r2_p1_10_lane_wiring_rejects_echo_bypass_unpinned_image_and_ast_overwrite() -> None:
    """Promptfoo YAML check and terminal manifest AST check defeat adversarial spoof payloads."""
    real_wf = (REPO_ROOT / ".github/workflows/t4-promptfoo.yml").read_text(encoding="utf-8")
    assert (
        _verify_promptfoo_workflow_yaml(real_wf, package="promptfoo", pinned_version="0.127.0")
        is True
    )

    # Counterexample A: echo-wrapped `test "$(promptfoo --version)" = "0.127.0"`
    echo_cli_wf = real_wf.replace(
        'test "$(promptfoo --version)" = "0.127.0"',
        'echo test "$(promptfoo --version)" = "0.127.0"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(echo_cli_wf, package="promptfoo", pinned_version="0.127.0")
        is False
    )

    # Counterexample B: unpinned docker image paired with a separate `echo ...@sha256:...`
    digest_ref = (
        "ghcr.io/promptfoo/promptfoo@sha256:"
        "814334a8184f5b8513660c0aa0f297484d73fe118a86e9d59bfe353cedab7018"
    )
    unpinned_plus_echo_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    container:\n"
        "      image: ghcr.io/promptfoo/promptfoo:latest\n"
        "    steps:\n"
        "      - run: |\n"
        f"          echo {digest_ref}\n"
        '          test "$(promptfoo --version)" = "0.127.0"\n'
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            unpinned_plus_echo_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    unpinned_docker_run_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - run: |\n"
        f"          echo {digest_ref}\n"
        "          docker run --rm ghcr.io/promptfoo/promptfoo:latest /bin/sh -ec '\n"
        '            test "$(promptfoo --version)" = "0.127.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            unpinned_docker_run_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    # Counterexample A2 (R3 P1 #2a): quoted `;` inside echo must not spoof standalone `test`
    quoted_semicolon_echo_wf = real_wf.replace(
        'test "$(promptfoo --version)" = "0.127.0"',
        'echo "skip; test $(promptfoo --version) = 0.127.0 ;"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            quoted_semicolon_echo_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    # Counterexample B2 (R3 P1 #2b): shell override reassigning pinned image variable to `:latest`
    # after echoing its digest MUST fail closed!
    reassigned_image_var_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - env:\n"
        f"          PROMPTFOO_IMAGE: {digest_ref}\n"
        "        run: |\n"
        '          echo "$PROMPTFOO_IMAGE"\n'
        '          PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"\n'
        '          docker run --rm --entrypoint /bin/sh "$PROMPTFOO_IMAGE" -ec \'\n'
        '            test "$(promptfoo --version)" = "0.127.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            reassigned_image_var_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    export_override_wf = reassigned_image_var_wf.replace(
        'PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"',
        'export PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            export_override_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    # R4 P1 #2a: Trailing comment before variable override MUST preserve newline boundary!
    comment_before_override_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - env:\n"
        f"          PROMPTFOO_IMAGE: {digest_ref}\n"
        "        run: |\n"
        '          echo "$PROMPTFOO_IMAGE" # log digest\n'
        '          PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"\n'
        '          docker run --rm --entrypoint /bin/sh "$PROMPTFOO_IMAGE" -ec \'\n'
        '            test "$(promptfoo --version)" = "0.127.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            comment_before_override_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    # R4 P1 #2b: Appending `|| true` / `|| :` neutralizes the version check -> MUST fail closed!
    for neutralized_tail in ("|| true", "|| :"):
        neutralized_wf = real_wf.replace(
            'test "$(promptfoo --version)" = "0.127.0"',
            f'test "$(promptfoo --version)" = "0.127.0" {neutralized_tail}',
        )
        assert (
            _verify_promptfoo_workflow_yaml(
                neutralized_wf, package="promptfoo", pinned_version="0.127.0"
            )
            is False
        )

    # Counterexample C: subsequent `LOCKED_UPSTREAM_PINS = {}`, `.clear()`, nested `del`,
    # tuple unpacking, and chained `.get().pop()` MUST all fail closed!
    real_manifest = (REPO_ROOT / "src/tier0_sota/terminal/manifest.py").read_text(encoding="utf-8")
    assert (
        _verify_terminal_manifest_ast_pin(
            real_manifest, package="lightweight-charts", pinned_version="5.3.0"
        )
        is True
    )
    for bad_mutation in (
        "\nLOCKED_UPSTREAM_PINS = {}\n",
        "\nLOCKED_UPSTREAM_PINS.clear()\n",
        '\ndel LOCKED_UPSTREAM_PINS["lightweight-charts"]["version"]\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"]["version"] = "0.0.0"\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"].pop("version")\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"]["version"], = ("0",)\n',
        '\nLOCKED_UPSTREAM_PINS.get("lightweight-charts").pop("version")\n',
    ):
        assert (
            _verify_terminal_manifest_ast_pin(
                real_manifest + bad_mutation, package="lightweight-charts", pinned_version="5.3.0"
            )
            is False
        )


# --- #11 (P2): DSPy CLI verifies the exact requested --provider / --model ----------------------


@pytest.mark.parametrize(
    ("provider", "model", "expected_direct_model", "expected_api_base"),
    [
        (
            "google",
            "gemini-4-hydrogen",
            "gemini/gemini-4-hydrogen",
            "https://generativelanguage.googleapis.com/v1beta",
        ),
        (
            "anthropic",
            "claude-sonnet-5-5",
            "anthropic/claude-sonnet-5-5",
            "https://api.anthropic.com",
        ),
    ],
)
def test_r2_p2_11_dspy_cli_verifies_requested_provider_and_model(
    provider: str,
    model: str,
    expected_direct_model: str,
    expected_api_base: str,
) -> None:
    """DSPy CLI wires `--provider`/`--model` into verified LM target & API base."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals/dspy_self_reflect.py"),
            "--provider",
            provider,
            "--model",
            model,
            "--daily-budget-usd",
            "20.00",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["provider"] == provider
    assert payload["model"] == model
    assert payload["direct_model"] == expected_direct_model
    assert payload["direct_api_base"] == expected_api_base
