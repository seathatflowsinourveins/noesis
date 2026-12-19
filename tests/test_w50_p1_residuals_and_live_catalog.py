"""Wave 50 Track A contract tests: P1/P2 residuals, live `:20128` catalog, and TV bridge parity.

Covers all 6 Wave-49-hunted residuals strictly offline, deterministically, and under both normal
and `python -O` execution:
- GAP-REPO-1: `judge_rubrics.py` explicit frontier default and fail-closed `:20128` allowlist.
- GAP-REPO-2: `orca_account_failover.py` zero `auto/*`/`combo/*` stock defaults/allowlist.
- GAP-OMNI-1: live `:20128` wire ID alignment (`gemini/gemini-4-neon`, `claude-fable-5-2-xhigh`,
  and separation of Antigravity IDE effort aliases from OmniRoute wire slugs).
- GAP-TV-1 & GAP-TV-3: executable `tv_console.sh` (`100755`), Mac tunnel ports + env overrides,
  clean `shellcheck`, and fail-closed broker/CDP port rejection.
- GAP-TV-4: read-only `tier0.tv-display-alert.v1` support in `src/tier0_sota/tv/bridge.py`
  without weakening `TvAlertV1` order safety or touching immutable `src/tier0_sota/risk.py`.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import inspect
import io
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Any

import pytest
from evals import dspy_self_reflect as dsr
from evals import sota_frameworks_power_router as pr
from evals import tier0_inspect_eval as inspect_eval
from evals import tiers_review_policy as trp
from scripts import orca_account_failover as failover
from scripts import sync_manifest
from tests.e2e_catalyst.fixtures import judge_rubrics

from tier0_sota.tv import bridge

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
PURE_UPSTREAM_PINE = REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
TV_CONSOLE_SH = REPO_ROOT / "scripts" / "tv_console.sh"

_OMNI_ENV: dict[str, str] = {
    "BANKED_API_TRANSPORT": "omniroute-direct",
    "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128/v1",
    "OMNIROUTE_MASTER_API_KEY": "test-synthetic-local-token",
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
}


class _FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._stream = io.BytesIO(body)
        self.status = status

    def read(self, max_bytes: int | None = None) -> bytes:
        return self._stream.read() if max_bytes is None else self._stream.read(max_bytes)

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _extract_pure_upstream_display_alerts(
    symbol: str = "NVDA",
    price: str = "142.35",
) -> list[dict[str, Any]]:
    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    raw_msgs = re.findall(r'alertcondition\([^\n]*message="((?:\\.|[^"\\])*)"', src)
    alerts: list[dict[str, Any]] = []
    for raw_msg in raw_msgs:
        expanded = json.loads(f'"{raw_msg}"')
        expanded = expanded.replace("{{ticker}}", symbol).replace("{{close}}", price)
        alerts.append(json.loads(expanded))
    return alerts


# ---------------------------------------------------------------------------
# GAP-REPO-1: judge_rubrics.py explicit frontier default & fail-closed guard
# ---------------------------------------------------------------------------


def test_gap_repo_1_judge_rubrics_defaults_to_frontier_carbon_and_rejects_auto_combo() -> None:
    sig = inspect.signature(judge_rubrics.probe_omniroute_llm_judge)
    assert judge_rubrics.DEFAULT_OMNIROUTE_JUDGE_MODEL == "gemini/gemini-4-carbon"
    assert sig.parameters["model"].default == "gemini/gemini-4-carbon"
    assert sig.parameters["max_tokens"].default == 8192

    offline = judge_rubrics.probe_omniroute_llm_judge({"weighted_score": 95.0}, live_enabled=False)
    assert offline.status == "skipped_offline"
    assert offline.llm_score is None
    assert offline.model is None

    for banned in (
        "auto/best-reasoning",
        "AUTO/best-coding",
        "combo/default",
        "openai/auto/best-reasoning",
        "combo:gemini/gemini-4-carbon",
        "auto",
        "combo",
        "google/gemini-4-neon",
        "anthropic/claude-fable-5-2-max",
        "anthropic/claude-fable-5-2",
        "openai/gpt-6.2-astra",
        "gemini/gemini-4-neon-xhigh",
        "",
        "   ",
    ):
        with pytest.raises(ValueError):
            judge_rubrics.probe_omniroute_llm_judge(
                {"weighted_score": 95.0},
                live_enabled=False,
                model=banned,
            )

    for bad_tokens in (0, -1, True, False):
        with pytest.raises(ValueError, match="max_tokens"):
            judge_rubrics.probe_omniroute_llm_judge(
                {"weighted_score": 95.0},
                live_enabled=False,
                max_tokens=bad_tokens,  # type: ignore[arg-type]
            )

    captured_payloads: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            captured_payloads.append(json.loads(body))
            resp = json.dumps(
                {
                    "model": "gemini/gemini-4-carbon",
                    "choices": [
                        {"message": {"content": json.dumps({"score": 94.5, "rationale": "ok"})}}
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = judge_rubrics.probe_omniroute_llm_judge(
            {"weighted_score": 95.0},
            live_enabled=True,
            host="127.0.0.1",
            port=server.server_port,
            timeout_s=5.0,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    assert res.status == "scored_live"
    assert res.model == "gemini/gemini-4-carbon"
    assert res.llm_score == 94.5
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["model"] == "gemini/gemini-4-carbon"
    assert captured_payloads[0]["max_tokens"] == 8192


# ---------------------------------------------------------------------------
# GAP-REPO-2: orca_account_failover.py zero auto/* / combo/* stock defaults
# ---------------------------------------------------------------------------


def test_gap_repo_2_orca_failover_rejects_banned_auto_and_combo_slugs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert failover.SOTA_STOCK_COMBOS == ()
    assert not failover._ALLOWLISTED_STOCK_COMBOS
    assert failover.DEFAULT_NOESIS_CODING_COMBO == "noesis/coding-sota"

    for banned_slug in (
        "auto/best-coding",
        "auto/pro-coding",
        "auto/best-reasoning",
        "auto/best-free",
        "auto/best-fast",
        "auto/best-vision",
        "combo/default",
        "auto",
        "combo",
    ):
        assert failover._is_allowlisted_combo_id(banned_slug) is False

    assert failover._is_allowlisted_combo_id("noesis/coding-sota") is True

    only_banned_body = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "auto/best-coding", "owned_by": "combo"},
                {"id": "auto/pro-coding", "owned_by": "combo"},
                {"id": "auto/best-reasoning", "owned_by": "combo"},
                {"id": "combo/default", "owned_by": "combo"},
                {"id": "openai/gpt-6.3-astra", "owned_by": "openai"},
                {"id": "anthropic/claude-opus-5-5", "owned_by": "anthropic"},
            ],
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        failover,
        "_gateway_open",
        lambda _req, *, timeout=3.0: _FakeHttpResponse(only_banned_body, status=200),
    )
    res_banned = failover.probe_omniroute_health("http://127.0.0.1:20128")
    assert res_banned["healthy"] is True
    assert res_banned["combos"] == []
    assert res_banned["sota_combos_present"] == []
    assert res_banned["noesis_combos_present"] == []
    assert res_banned["rejected_combo_ids_count"] == 4
    assert res_banned["default_coding_combo_available"] is False


# ---------------------------------------------------------------------------
# GAP-OMNI-1: exact live `:20128` model-ID alignment across catalog & routers
# ---------------------------------------------------------------------------


def test_gap_omni_1_opencode_and_sync_manifest_use_live_gemini_prefix_for_20128() -> None:
    opencode_cfg = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    omni_models = opencode_cfg["providers"]["omniroute"]["models"]
    assert (
        opencode_cfg["providers"]["omniroute"]["settings"]["baseURL"] == "http://127.0.0.1:20128/v1"
    )
    assert "google/gemini-4-neon" not in omni_models
    assert "gemini/gemini-4-neon" in omni_models
    assert "openai/gpt-6.3-astra" in omni_models
    assert "anthropic/claude-opus-5-5" in omni_models

    sync_models = sync_manifest._OPENCODE_DEFAULT_PROVIDERS["omniroute"]["models"]
    assert sync_models == omni_models


def test_gap_omni_1_fable_max_maps_to_live_xhigh_wire_slug_across_policy_dspy_and_inspect() -> None:
    assert "anthropic/claude-fable-5-2-max" not in trp.OMNIROUTE_LIVE_FABLE_WIRE_MODELS
    assert "anthropic/claude-fable-5-2-xhigh" in trp.OMNIROUTE_LIVE_FABLE_WIRE_MODELS
    assert (
        trp.normalize_paid_api_fable_model("anthropic/claude-fable-5-2-max")
        == "claude-fable-5-2-xhigh"
    )
    assert trp.resolve_paid_api_fable_min_output_tokens("anthropic/claude-fable-5-2-max") == 16_384
    assert trp.resolve_provider_family("anthropic/claude-fable-5-2-max") == "anthropic"

    plan = trp.resolve_tier_s_review_plan(
        "google",
        channel="paid_api_omniroute",
        allow_paid_api_fable=True,
        fable_effort="max",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
    )
    assert plan.secondary is not None
    assert plan.secondary.wire_model == "anthropic/claude-fable-5-2-xhigh"
    assert plan.secondary.default_effort == "max"
    assert plan.secondary.min_output_tokens == 16_384

    # DSPy and Inspect AI both emit live `:20128` `-xhigh` wire model while preserving effort="max".
    dspy_lm = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        fable_effort="max",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
        env=_OMNI_ENV,
    )
    assert dspy_lm.model == "openai/anthropic/claude-fable-5-2-xhigh"
    assert dspy_lm.kwargs["reasoning_effort"] == "max"

    inspect_cfg = inspect_eval.build_tier_s_review_inspect_solver(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        fable_effort="max",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
        env=_OMNI_ENV,
    )
    assert inspect_cfg["model"] == "openai-api/omniroute/anthropic/claude-fable-5-2-xhigh"
    assert inspect_eval.resolve_inspect_eval_kwargs(inspect_cfg)["effort"] == "max"

    # Direct DSPy model validator also normalizes `-max` -> `-xhigh` on `:20128` when opted in.
    provider, canonical, wire, tokens = dsr.validate_frontier_model_and_tokens(
        "anthropic/claude-fable-5-2-max",
        transport_mode="omniroute-direct",
        max_tokens=16_384,
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
    )
    assert provider == "anthropic"
    assert canonical == "claude-fable-5-2-xhigh"
    assert wire == "anthropic/claude-fable-5-2-xhigh"
    assert tokens == 16_384


def test_gap_omni_1_power_router_separates_ide_effort_aliases_from_omniroute_wire_slugs() -> None:
    assert "gemini-4-neon-xhigh" in pr.IDE_ONLY_EFFORT_MODEL_IDS
    assert "gemini-4-hydrogen-high" in pr.IDE_ONLY_EFFORT_MODEL_IDS
    with pytest.raises(pr.ForbiddenTransportError):
        pr.format_omniroute_model_slug(pr.VendorFamily.GOOGLE, "gemini-4-neon-xhigh")

    reg = pr.build_dec17_2026_pool_registry(as_of_utc="2026-12-17T02:00:00Z")
    pools = {p.pool_id: p for p in reg.pools}
    assert pr._select_reviewer_model_for_pool(pools["OMNI-GEMINI-5X"]) == "gemini-4-neon"
    assert pr._select_reviewer_model_for_pool(pools["MAC-AGY-ULTRA"]) == "gemini-4-neon-xhigh"


# ---------------------------------------------------------------------------
# GAP-TV-1 & GAP-TV-3: tv_console.sh executable mode + Mac tunnel ports
# ---------------------------------------------------------------------------


def test_gap_tv_1_and_tv_3_tv_console_executable_ports_and_env_overrides() -> None:
    if os.name == "nt":
        pytest.skip("POSIX executable mode and bash tests are Unix-only")

    mode = TV_CONSOLE_SH.stat().st_mode
    assert mode & stat.S_IXUSR, f"scripts/tv_console.sh must be executable (mode={oct(mode)})"

    # Direct invocation (without `bash` prefix) proves GAP-TV-1 is fixed.
    proc = subprocess.run(
        [str(TV_CONSOLE_SH), "portals"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "http://127.0.0.1:4213/" in out
    assert "http://127.0.0.1:12718/" in out
    assert ":12736" not in out
    assert "Operate Cockpit :" in out
    if sys.platform == "darwin":
        assert "http://localhost:1420/" in out
        assert "http://127.0.0.1:6900/widgets.json" in out
        assert "http://127.0.0.1:3000/" in out
        assert "http://127.0.0.1:3001/" in out
        assert "http://127.0.0.1:8793/tv_sota_pack/" in out
    else:
        assert "http://localhost:11420/" in out
        assert "http://127.0.0.1:16900/widgets.json" in out
        assert "http://127.0.0.1:13000/" in out
        assert "http://127.0.0.1:13001/" in out
        assert "http://127.0.0.1:18793/tv_sota_pack/" in out

    # Env-var overrides must take precedence cleanly on every OS.
    override_env = {
        **os.environ,
        "TIER0_FINOS_PORT": "15555",
        "TIER0_OPENBB_PORT": "16666",
        "TIER0_DAGSTER_PORT": "17777",
        "TIER0_GRAFANA_PORT": "18888",
        "TIER0_DUCKDB_UI_PORT": "19999",
        "TIER0_CADDY_PACK_PORT": "20001",
        "TIER0_WSL_MARIMO_PORT": "20002",
    }
    override_env.pop("TIER0_FINOS_URL", None)
    ov_proc = subprocess.run(
        [str(TV_CONSOLE_SH), "portals"],
        env=override_env,
        capture_output=True,
        text=True,
        check=True,
    )
    ov_out = ov_proc.stdout
    for expected in (
        "http://localhost:15555/",
        "http://127.0.0.1:16666/widgets.json",
        "http://127.0.0.1:17777/",
        "http://127.0.0.1:18888/",
        "http://127.0.0.1:19999/",
        "http://127.0.0.1:20001/tv_sota_pack/",
        "http://127.0.0.1:20002/",
    ):
        assert expected in ov_out, f"Missing overridden portal {expected!r} in:\n{ov_out}"

    sc_bin = shutil.which("shellcheck")
    if sc_bin is not None:
        sc = subprocess.run(
            [sc_bin, str(TV_CONSOLE_SH)], capture_output=True, text=True, check=False
        )
        assert sc.returncode == 0, sc.stdout + sc.stderr

    # Astra P1-2: forbidden live broker/CDP/retired ports and non-loopback FINOS URLs fail closed.
    for bad_port in (
        "4001",
        "7496",
        "8796",
        "8798",
        "9223",
        "2719",
        "12736",
        "80",
        "70000",
        "01420",
        "bad",
    ):
        bad_env = {**os.environ, "TIER0_OPENBB_PORT": bad_port}
        bad_proc = subprocess.run(
            [str(TV_CONSOLE_SH), "portals"],
            env=bad_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode == 2, f"Expected exit 2 for TIER0_OPENBB_PORT={bad_port!r}"

    for bad_url in (
        "https://evil.example/",
        "http://192.168.1.5:1420/",
        "http://localhost:4001/",
        "http://127.0.0.1:9223/",
        "http://user@localhost:1420/",
    ):
        bad_url_env = {**os.environ, "TIER0_FINOS_URL": bad_url}
        bad_url_proc = subprocess.run(
            [str(TV_CONSOLE_SH), "portals"],
            env=bad_url_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_url_proc.returncode == 2, f"Expected exit 2 for TIER0_FINOS_URL={bad_url!r}"


# ---------------------------------------------------------------------------
# GAP-TV-4: tier0.tv-display-alert.v1 read-only schema support in bridge.py
# ---------------------------------------------------------------------------


def test_gap_tv_4_display_alert_v1_validates_all_pine_templates_and_stays_non_executing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    alerts = _extract_pure_upstream_display_alerts(symbol="nvda", price="142.35")
    assert len(alerts) == 3

    for raw in alerts:
        assert bridge.is_tv_display_alert_payload(raw) is True
        validated = bridge.validate_tv_display_alert_payload(raw)
        assert validated["schema_version"] == "tier0.tv-display-alert.v1"
        assert validated["symbol"] == "NVDA"
        assert validated["paper_only"] is True
        assert validated["semi_auto_confirmed"] is False
        assert validated["order_eligible"] is False
        assert validated["live_execution_enabled"] is False
        assert validated["read_only_display"] is True
        assert validated["stageable"] is False
        assert re.fullmatch(r"[0-9a-f]{16}", validated["display_alert_id"]) is not None

        # Order-staging paths MUST continue rejecting display alerts fail-closed.
        with pytest.raises(ValueError, match="Invalid TV alert schema"):
            bridge.validate_tv_alert_payload(raw, venue="IBKR", live_intake=False)
        staged_path = tmp_path / "staged_tv_presets.json"
        with pytest.raises(ValueError, match="Invalid TV alert schema"):
            bridge.stage_tv_alert_preset(raw, staged_path=staged_path, venue="IBKR")
        assert not staged_path.exists()

    # Negative fail-closed validation matrix on TvDisplayAlertV1.
    base = dict(alerts[0])
    bad_mutations: list[dict[str, Any]] = [
        {**base, "order_eligible": True},
        {**base, "paper_only": False},
        {**base, "semi_auto_confirmed": True},
        {**base, "bar_confirmed": False},
        {**base, "qty": 2},
        {**base, "qty": True},
        {**base, "trigger_price": 0},
        {**base, "trigger_price": -10.0},
        {**base, "trigger_price": True},
        {**base, "trigger_price": float("nan")},
        {**base, "side": "SELL"},  # mismatch for EARLY_IGNITION_LONG
        {**base, "extra_field": "forbid_me"},
        {**base, "signal": None},
        {**base, "symbol": "api.alpaca.markets"},
        {**base, "data_source": "http://127.0.0.1:4001"},
        # Astra P1-4 + W78-OCR-BRIDGE-01 regressions: underflow/huge decimals fail closed fast.
        {**base, "trigger_price": "1e-325"},
        {**base, "trigger_price": "1e-50000"},
        {**base, "trigger_price": "999999999.999999999"},
    ]
    for mutated in bad_mutations:
        with pytest.raises(ValueError):
            bridge.validate_tv_display_alert_payload(mutated)
    with pytest.raises(ValueError, match="1e-50000"):
        bridge.validate_tv_display_alert_payload({**base, "trigger_price": "1e-50000"})
    with pytest.raises(ValueError, match="timezone-aware"):
        bridge.validate_tv_alert_payload(base, now_utc=dt.datetime(2026, 12, 18, 15, 0))
    # P1-5: 29-sig-digit Decimals stay distinct without context rounding collapse.
    d_a = bridge.validate_tv_display_alert_payload(
        {**base, "trigger_price": "1.0000000000000000000000000001"}
    )
    d_b = bridge.validate_tv_display_alert_payload(
        {**base, "trigger_price": "1.0000000000000000000000000002"}
    )
    assert d_a["trigger_price_decimal"] != d_b["trigger_price_decimal"]
    assert d_a["display_alert_id"] != d_b["display_alert_id"]
    # P1-5: CLI JSON decoding preserves exact Decimal precision.
    cli_hp = tmp_path / "hp_display.json"
    cli_hp.write_text(
        '[{"schema_version":"tier0.tv-display-alert.v1",'
        '"signal":"PURE_UPSTREAM_EARLY_IGNITION_LONG","symbol":"NVDA",'
        '"bar_confirmed":true,"side":"BUY","trigger_price":100.0000000000000001,'
        '"qty":1,"paper_only":true,"semi_auto_confirmed":false,"order_eligible":false,'
        '"data_source":"tradingview_pine_v6"},'
        '{"schema_version":"tier0.tv-display-alert.v1",'
        '"signal":"PURE_UPSTREAM_EARLY_IGNITION_LONG","symbol":"NVDA",'
        '"bar_confirmed":true,"side":"BUY","trigger_price":100.0000000000000002,'
        '"qty":1,"paper_only":true,"semi_auto_confirmed":false,"order_eligible":false,'
        '"data_source":"tradingview_pine_v6"}]',
        encoding="utf-8",
    )
    bridge.main(["--validate-display-alert", str(cli_hp)])
    hp_out = json.loads(capsys.readouterr().out)["display_alerts"]
    assert hp_out[0]["trigger_price_decimal"] == "100.0000000000000001"
    assert hp_out[1]["trigger_price_decimal"] == "100.0000000000000002"
    assert hp_out[0]["display_alert_id"] != hp_out[1]["display_alert_id"]
    dup_key_file = tmp_path / "dup_display.json"
    dup_key_file.write_text(
        '{"schema_version":"tier0.tv-display-alert.v1","order_eligible":true,"order_eligible":false}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        bridge.main(["--validate-display-alert", str(dup_key_file)])

    # Astra P1-4 regression: distinct high-precision Decimals keep distinct IDs & lossless string.
    hp_a = bridge.validate_tv_display_alert_payload(
        {**base, "trigger_price": "100.0000000000000001"}
    )
    hp_b = bridge.validate_tv_display_alert_payload(
        {**base, "trigger_price": "100.0000000000000002"}
    )
    assert hp_a["trigger_price_decimal"] == "100.0000000000000001"
    assert hp_b["trigger_price_decimal"] == "100.0000000000000002"
    assert hp_a["display_alert_id"] != hp_b["display_alert_id"]

    # CLI `--validate-display-alert` and `--ingest-stdin` handle display alerts read-only
    # without writing staged_tv_presets.json or DuckDB.
    staged_file = tmp_path / "should_not_exist_staged.json"
    disp_file = tmp_path / "display_alerts.json"
    disp_file.write_text(json.dumps(alerts), encoding="utf-8")

    bridge.main(["--validate-display-alert", str(disp_file)])
    out_val = json.loads(capsys.readouterr().out)
    assert out_val["ok"] is True
    assert out_val["mode"] == "read_only_display_alert"
    assert out_val["staged_count"] == 0
    assert out_val["display_alert_count"] == 3
    assert out_val["order_eligible"] is False
    assert out_val["paper_only"] is True
    assert not staged_file.exists()

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(alerts[0])))
    bridge.main(["--ingest-stdin", "--staged-path", str(staged_file), "--venue", "IBKR"])
    out_stdin = json.loads(capsys.readouterr().out)
    assert out_stdin["ok"] is True
    assert out_stdin["mode"] == "read_only_display_alert"
    assert out_stdin["staged_count"] == 0
    assert out_stdin["display_alert_count"] == 1
    assert out_stdin["order_eligible"] is False
    assert not staged_file.exists()

    # `--live-intake` MUST refuse read-only display alerts fail-closed.
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(alerts[0])))
    with pytest.raises(ValueError, match="read-only display telemetry"):
        bridge.main(
            [
                "--ingest-stdin",
                "--live-intake",
                "--staged-path",
                str(staged_file),
                "--venue",
                "IBKR",
            ]
        )

    # Mixed batch (display alert + non-display alert) MUST fail closed.
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps([alerts[0], {"schema_version": "tier0.tv-alert.v1"}])),
    )
    with pytest.raises(ValueError, match="Cannot mix"):
        bridge.main(["--ingest-stdin", "--staged-path", str(staged_file), "--venue", "IBKR"])
    assert not staged_file.exists()

    # Astra P1-3 regression: `--ingest-file` reads once and stages the exact parsed batch without
    # re-opening the file via `ingest_alerts_file()` (zero file-reopen TOCTOU).
    stageable_file = tmp_path / "stageable_batch.json"
    stageable_item = {"schema_version": "tier0.tv-alert.v1", "symbol": "NVDA"}
    stageable_file.write_text(json.dumps(stageable_item), encoding="utf-8")
    staged_calls: list[dict[str, Any]] = []

    def _forbid_reopen(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ingest_alerts_file must not reopen --ingest-file (TOCTOU)")

    def _fake_stage(item: Any, **_kwargs: Any) -> dict[str, Any]:
        staged_calls.append(dict(item))
        return {"alert_id": "0123456789abcdef", "symbol": "NVDA", "semi_auto_confirmed": False}

    monkeypatch.setattr(bridge, "ingest_alerts_file", _forbid_reopen)
    monkeypatch.setattr(bridge, "stage_tv_alert_preset", _fake_stage)
    bridge.main(["--ingest-file", str(stageable_file), "--staged-path", str(staged_file)])
    out_file_stage = json.loads(capsys.readouterr().out)
    assert out_file_stage["ok"] is True
    assert out_file_stage["staged_count"] == 1
    assert staged_calls == [stageable_item]


# ---------------------------------------------------------------------------
# Immutable risk.py & zero runtime `assert` guards (safe under `python -O`)
# ---------------------------------------------------------------------------


def test_w50_zero_runtime_asserts_and_immutable_risk_kernel_sha256() -> None:
    actual_risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert actual_risk_sha == EXPECTED_RISK_SHA256

    modified_runtime_files = (
        "src/tier0_sota/tv/bridge.py",
        "evals/tiers_review_policy.py",
        "evals/dspy_self_reflect.py",
        "evals/sota_frameworks_power_router.py",
        "scripts/orca_account_failover.py",
        "scripts/sync_manifest.py",
    )
    for rel in modified_runtime_files:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert asserts == [], f"Runtime assert statement found in {rel} at lines {asserts}"
