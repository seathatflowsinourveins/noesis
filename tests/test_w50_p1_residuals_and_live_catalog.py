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

import argparse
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
    assert "http://127.0.0.1:12736/" in out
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
        "TIER0_MAC_MARIMO_PORT": "20003",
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
        "http://127.0.0.1:20003/",
    ):
        assert expected in ov_out, f"Missing overridden portal {expected!r} in:\n{ov_out}"

    sc_bin = shutil.which("shellcheck")
    if sc_bin is not None:
        sc = subprocess.run(
            [sc_bin, str(TV_CONSOLE_SH)], capture_output=True, text=True, check=False
        )
        assert sc.returncode == 0, sc.stdout + sc.stderr

    # Astra P1-2: forbidden live broker/CDP ports and non-loopback FINOS URLs fail closed.
    for bad_port in ("4001", "7496", "8796", "8798", "9223", "80", "70000", "01420", "bad"):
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
        # Astra P1-4 regressions: float underflow to 0.0 and float rounding up to 1e9 fail closed.
        {**base, "trigger_price": "1e-325"},
        {**base, "trigger_price": "999999999.999999999"},
    ]
    for mutated in bad_mutations:
        with pytest.raises(ValueError):
            bridge.validate_tv_display_alert_payload(mutated)

    # W78-OCR-BRIDGE-01 + W86 ASTRA P2-1/P2-2 regression: run peak-memory probe in a clean minimal
    # subprocess with explicit -B, matching -O optimize level, stripped PYTHONTRACEMALLOC, tracing
    # started after imports, incremental peak delta, and explicit timeout.
    import os
    from decimal import localcontext

    probe_code = (
        "import json, sys, tracemalloc\n"
        "from tier0_sota.tv import bridge\n"
        f"base = {base!r}\n"
        "if tracemalloc.is_tracing():\n"
        "    tracemalloc.stop()\n"
        "tracemalloc.start()\n"
        "cur_before, _ = tracemalloc.get_traced_memory()\n"
        "err = ''\n"
        "try:\n"
        "    bridge.validate_tv_display_alert_payload({**base, 'trigger_price': '1e-999999'})\n"
        "except ValueError as exc:\n"
        "    err = str(exc)\n"
        "_, peak_after = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "print(json.dumps({'err': err, 'peak_delta': peak_after - cur_before, "
        "'opt': sys.flags.optimize}))\n"
    )
    clean_env = {
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    child_cmd = [sys.executable, "-B", *(["-O"] * sys.flags.optimize), "-c", probe_code]
    sub = subprocess.run(
        child_cmd,
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    probe_out = json.loads(sub.stdout)
    assert probe_out["opt"] == sys.flags.optimize
    assert "cannot be represented within (0, 1e9)" in probe_out["err"]
    assert len(probe_out["err"]) <= 200
    assert probe_out["peak_delta"] < 250_000

    # W86 ASTRA Finding 3: large numeric coefficients fail closed in O(1) before digit expansion.
    for huge_tok in ("1." + "0" * 100_000, "1." + "1" * 100_000):
        with pytest.raises(ValueError, match="512"):
            bridge.validate_tv_display_alert_payload({**base, "trigger_price": huge_tok})
        with pytest.raises(ValueError, match="512"):
            bridge._loads_strict_json(
                json.dumps({**base, "trigger_price": "__H__"}).replace('"__H__"', huge_tok),
                preserve_decimal_floats=True,
            )

    # Astra P1-4 + W86 P2-2: exact decimal formatting ignores ambient context precision and
    # supports finite subnormals like 3.3e-324 while rejecting >64 significant digits.
    hp_a = bridge.validate_tv_display_alert_payload(
        {**base, "trigger_price": "100.0000000000000001"}
    )
    hp_b = bridge.validate_tv_display_alert_payload(
        {**base, "trigger_price": "100.0000000000000002"}
    )
    assert hp_a["trigger_price_decimal"] == "100.0000000000000001"
    assert hp_b["trigger_price_decimal"] == "100.0000000000000002"
    assert hp_a["display_alert_id"] != hp_b["display_alert_id"]

    hp_28_a = bridge.validate_tv_display_alert_payload(
        {**base, "trigger_price": Decimal("1.0000000000000000000000000001")}
    )
    hp_28_b = bridge.validate_tv_display_alert_payload(
        {**base, "trigger_price": Decimal("1.0000000000000000000000000002")}
    )
    assert hp_28_a["trigger_price_decimal"] == "1.0000000000000000000000000001"
    assert hp_28_b["trigger_price_decimal"] == "1.0000000000000000000000000002"
    assert hp_28_a["display_alert_id"] != hp_28_b["display_alert_id"]

    hp_sub = bridge.validate_tv_display_alert_payload({**base, "trigger_price": "3.3e-324"})
    assert hp_sub["trigger_price"] > 0.0

    with localcontext() as ctx:
        ctx.prec = 3
        hp_p3 = bridge.validate_tv_display_alert_payload(
            {**base, "trigger_price": Decimal("999999999")}
        )
    assert hp_p3["trigger_price_decimal"] == "999999999"

    # W86 ASTRA P1 + Finding 1 & Finding 2 CLI regressions:
    # (a) strict JSON rejects duplicate keys & NaN before dispatch (0 stage calls),
    # (b) display alerts preserve exact Decimal floats without leaking Decimal into stageable meta,
    # (c) stageable BUY trigger/stop float-collapse and nested momentum_trigger_reason stay sound.
    base_json = json.dumps(base)
    dup_paper = base_json.replace(
        '"paper_only": true', '"paper_only": false, "paper_only": true', 1
    )
    nan_paper = base_json.replace('"paper_only": true', '"paper_only": NaN, "paper_only": true', 1)
    dup_schema = base_json.replace(
        f'"schema_version": "{bridge.TV_DISPLAY_ALERT_SCHEMA_VERSION}"',
        f'"schema_version": "{bridge.TV_DISPLAY_ALERT_SCHEMA_VERSION}", '
        '"schema_version": "tier0.tv-alert.v1"',
        1,
    )
    import io

    stage_calls = 0

    def _boom_stager(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal stage_calls
        stage_calls += 1
        raise AssertionError("stage_tv_alert_preset must never be called on invalid strict JSON")

    with monkeypatch.context() as mp:
        mp.setattr(bridge, "stage_tv_alert_preset", _boom_stager)
        bad_file = tmp_path / "bad_strict.json"
        for bad_raw in (dup_paper, nan_paper, dup_schema):
            bad_file.write_text(bad_raw, encoding="utf-8")
            for argv in (
                ["bridge.py", "--validate-display-alert", str(bad_file)],
                ["bridge.py", "--ingest-file", str(bad_file)],
            ):
                mp.setattr(sys, "argv", argv)
                with pytest.raises(ValueError):
                    bridge.main()
            mp.setattr(sys, "argv", ["bridge.py", "--ingest-stdin"])
            mp.setattr(sys, "stdin", io.StringIO(bad_raw))
            with pytest.raises(ValueError):
                bridge.main()
    assert stage_calls == 0

    # Stageable JSON preserves finite float in nested metadata (Finding 2) & collapses/rejects
    # BUY trigger=139.00000000000000001 vs stop=139, 999999999.99999999, natr_pct=1e-9999.
    stageable_meta = bridge._loads_strict_json(
        '{"momentum_trigger_reason": {"avwap_price": 139.25}}',
        preserve_decimal_floats=False,
    )
    assert type(stageable_meta["momentum_trigger_reason"]["avwap_price"]) is float
    assert json.dumps(stageable_meta, allow_nan=False)
    real_alert = {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": "NVDA",
        "ts_utc_ms": 1_792_098_000_000,
        "bar_confirmed": True,
        "side": "BUY",
        "qty": 1,
        "venue": "IBKR",
        "session": "PRE_MARKET",
        "order_type": "STOP_LIMIT",
        "trigger_price": 140.0,
        "stop_price": 138.25,
        "limit_collar_bps": 35.0,
        "trailing_schedule": "tight_near_lossless",
        "natr_pct": 0.012,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
        "macro_regime": 1,
        "rvol": 3.4,
        "is_leveraged_or_inverse": False,
        "data_source": "tradingview_pine_v6",
        "momentum_trigger_reason": {"avwap_price": 139.25},
    }
    staged_file = tmp_path / "staged_meta.json"
    ok_staged = bridge.stage_tv_alert_preset(
        bridge._loads_strict_json(json.dumps(real_alert), preserve_decimal_floats=False),
        staged_path=staged_file,
        watchlist_path=tmp_path / "no_wl.json",
    )
    assert ok_staged["momentum_trigger_reason"]["avwap_price"] == 139.25
    assert staged_file.is_file()
    cli_ok_file = tmp_path / "cli_meta_ok.json"
    cli_ok_file.write_text(json.dumps(real_alert), encoding="utf-8")
    cli_staged = tmp_path / "cli_staged.json"
    with monkeypatch.context() as mp:
        mp.setattr(
            sys,
            "argv",
            [
                "bridge.py",
                "--ingest-file",
                str(cli_ok_file),
                "--staged-path",
                str(cli_staged),
                "--watchlist-path",
                str(tmp_path / "no_wl.json"),
            ],
        )
        bridge.main()
    cli_ingest_out = json.loads(capsys.readouterr().out)
    assert cli_ingest_out["ok"] is True
    assert cli_ingest_out["staged_count"] == 1
    assert cli_staged.is_file()
    replayed = json.loads(cli_staged.read_text(encoding="utf-8"))
    assert replayed["presets"][0]["momentum_trigger_reason"]["avwap_price"] == 139.25

    # Pre-commit JSON serializability check MUST reject before touching DuckDB or JSON.
    with monkeypatch.context() as mp:
        called = False

        def _tripwire(*args: Any, **kwargs: Any) -> Any:
            nonlocal called
            called = True
            raise AssertionError(
                "persist_staged_preset_record must not run on non-serializable preset"
            )

        mp.setattr(bridge, "persist_staged_preset_record", _tripwire)
        non_ser_path = tmp_path / "non_ser_staged.json"
        with pytest.raises(ValueError, match="not strictly JSON-serializable"):
            bridge.stage_tv_alert_preset(
                {**real_alert, "momentum_trigger_reason": {"bad": Decimal("1.5")}},
                staged_path=non_ser_path,
                watchlist_path=tmp_path / "no_wl.json",
            )
        assert not called
        assert not non_ser_path.exists()

    for bad_alert in (
        {**real_alert, "trigger_price": "139.00000000000000001", "stop_price": 139},
        {**real_alert, "trigger_price": "999999999.99999999", "stop_price": 999999999},
        {**real_alert, "natr_pct": "1e-9999"},
    ):
        with pytest.raises(ValueError):
            bridge.stage_tv_alert_preset(
                bad_alert,
                staged_path=tmp_path / "rejected.json",
                watchlist_path=tmp_path / "no_wl.json",
            )
    unq_bad_raw = json.dumps({**real_alert, "trigger_price": "__T__", "stop_price": 139}).replace(
        '"__T__"', "139.00000000000000001"
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            sys,
            "argv",
            [
                "bridge.py",
                "--ingest-stdin",
                "--staged-path",
                str(tmp_path / "unq_rej.json"),
                "--watchlist-path",
                str(tmp_path / "no_wl.json"),
            ],
        )
        mp.setattr(sys, "stdin", io.StringIO(unq_bad_raw))
        with pytest.raises(ValueError):
            bridge.main()

    raw_tpl = json.dumps({**base, "trigger_price": "__PRICE__"})
    unq_a = bridge.validate_tv_display_alert_payload(
        bridge._loads_strict_json(
            raw_tpl.replace('"__PRICE__"', "100.0000000000000001"),
            preserve_decimal_floats=True,
        )
    )
    unq_b = bridge.validate_tv_display_alert_payload(
        bridge._loads_strict_json(
            raw_tpl.replace('"__PRICE__"', "100.0000000000000002"),
            preserve_decimal_floats=True,
        )
    )
    assert unq_a["trigger_price_decimal"] == "100.0000000000000001"
    assert unq_b["trigger_price_decimal"] == "100.0000000000000002"
    assert unq_a["display_alert_id"] != unq_b["display_alert_id"]

    # CLI --ingest-stdin preserves high-precision unquoted display alert decimals without staging.
    cli_unq_ids: list[str] = []
    for raw_p in ("100.0000000000000001", "100.0000000000000002"):
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stdin", io.StringIO(raw_tpl.replace('"__PRICE__"', raw_p)))
            bridge.main(["--ingest-stdin", "--staged-path", str(tmp_path / "unq_disp_staged.json")])
        cli_unq_out = json.loads(capsys.readouterr().out)
        assert cli_unq_out["display_alerts"][0]["trigger_price_decimal"] == raw_p
        cli_unq_ids.append(cli_unq_out["display_alerts"][0]["display_alert_id"])
    assert cli_unq_ids[0] != cli_unq_ids[1]
    assert not (tmp_path / "unq_disp_staged.json").exists()

    # W87 ASTRA R3 regressions:
    # (1) Display roundtrip of 1e-127 (len 129) & 3.3e-324 (len 327) exact decimal strings
    for tiny_tok in ("1e-127", "3.3e-324"):
        d1 = bridge.validate_tv_display_alert_payload({**base, "trigger_price": tiny_tok})
        d2 = bridge.validate_tv_display_alert_payload(
            {**base, "trigger_price": d1["trigger_price_decimal"]}
        )
        assert d2["trigger_price_decimal"] == d1["trigger_price_decimal"]
        assert d2["display_alert_id"] == d1["display_alert_id"]

    # (2) O(1) constant-memory rejection of prebuilt 1M-digit Decimal, 100k spaces, 129-digit int
    with pytest.raises(ValueError):
        bridge.validate_tv_display_alert_payload({**base, "trigger_price": " " * 100_000 + "1"})
    big_dec = Decimal("1." + "0" * 100_000)
    with pytest.raises(ValueError):
        bridge.validate_tv_display_alert_payload({**base, "trigger_price": big_dec})
    with pytest.raises(ValueError):
        bridge._loads_strict_json(f'{{"avwap_price": {"9" * 129}}}')

    # (3) Stageable precision, exact Fraction 2% cap, tick grid, and natr_pct > 1 rejection
    for raw_bad_json in (
        json.dumps({**real_alert, "trigger_price": "__T__", "stop_price": 98}).replace(
            '"__T__"', "100.00000000000000001"
        ),
        json.dumps(
            {
                **real_alert,
                "trigger_price": "100." + "0" * 32 + "1",
                "stop_price": 98,
            }
        ),
        json.dumps(
            {
                **real_alert,
                "trailing_schedule": "wide_natr_adaptive",
                "natr_pct": "__N__",
            }
        ).replace('"__N__"', "1.00000000000000001"),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stdin", io.StringIO(raw_bad_json))
            with pytest.raises(ValueError):
                bridge.main(
                    [
                        "--ingest-stdin",
                        "--staged-path",
                        str(tmp_path / "r3_prec_rej.json"),
                        "--watchlist-path",
                        str(tmp_path / "no_wl.json"),
                    ]
                )
    assert not (tmp_path / "r3_prec_rej.json").exists()

    # (4) --no-stage refused on --ingest-stdin (no silent writes), empty [] refused,
    #     partial-batch [R, {}] leaves ZERO writes, non-str dict key {1:'one','1':'two'} refused,
    #     preseeded qty=999 / NaN rejected before DB write, bogus hex --resolve-symbol refused
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdin", io.StringIO(json.dumps(real_alert)))
        with pytest.raises(ValueError, match="--no-stage"):
            bridge.main(
                [
                    "--ingest-stdin",
                    "--no-stage",
                    "--staged-path",
                    str(tmp_path / "r3_nostage.json"),
                    "--watchlist-path",
                    str(tmp_path / "no_wl.json"),
                ]
            )
    assert not (tmp_path / "r3_nostage.json").exists()

    for empty_cmd in (["--ingest-stdin"], ["--ingest-decision11", "-"]):
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stdin", io.StringIO("[]"))
            with pytest.raises(ValueError):
                bridge.main(empty_cmd)

    partial_staged = tmp_path / "r3_partial" / "staged_tv_presets.json"
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdin", io.StringIO(json.dumps([real_alert, {}])))
        with pytest.raises(ValueError):
            bridge.main(
                [
                    "--ingest-stdin",
                    "--staged-path",
                    str(partial_staged),
                    "--watchlist-path",
                    str(tmp_path / "no_wl.json"),
                ]
            )
    assert not partial_staged.exists()
    assert not (partial_staged.parent / "tv_half_auto_audit.duckdb").exists()

    with pytest.raises(ValueError, match="Non-string mapping key"):
        bridge.stage_tv_alert_preset(
            {**real_alert, "momentum_trigger_reason": {"nested": {1: "one", "1": "two"}}},
            staged_path=tmp_path / "r3_nonstr.json",
            watchlist_path=tmp_path / "no_wl.json",
        )

    dup_file = tmp_path / "r3_dup_ingest.json"
    dup_file.write_text(
        json.dumps(real_alert)[:-1]
        + ', "semi_auto_confirmed": true, "semi_auto_confirmed": false}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        bridge.ingest_alerts_file(
            dup_file,
            staged_path=tmp_path / "r3_dup_staged.json",
            watchlist_path=tmp_path / "no_wl.json",
        )

    bad_prior_dir = tmp_path / "r3_bad_prior"
    bad_prior_dir.mkdir()
    bad_prior = bad_prior_dir / "staged_tv_presets.json"
    bad_prior.write_text(
        json.dumps({"presets": [{"alert_id": "a" * 16, "qty": 999, "semi_auto_confirmed": True}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="qty=1"):
        bridge.stage_tv_alert_preset(
            real_alert,
            staged_path=bad_prior,
            watchlist_path=tmp_path / "no_wl.json",
        )
    assert not (bad_prior_dir / "tv_half_auto_audit.duckdb").exists()

    with pytest.raises(ValueError, match="not found"):
        bridge.resolve_or_stage_symbol_alert(
            "a" * 16,
            staged_path=tmp_path / "r3_no_store" / "staged_tv_presets.json",
            watchlist_path=tmp_path / "no_wl.json",
        )

    # (5) Off-grid stop_price (>= $1.00 sub-penny), synthetic 9p mountinfo refusal,
    #     O(1) peak-memory prebuilt 100k-digit Decimal probe, and bare {} movers refusal.
    with pytest.raises(ValueError, match="Rule-612"):
        bridge.validate_tv_alert_payload(
            {**real_alert, "stop_price": "138.251"},
            venue="IBKR",
        )

    mem_probe_code = (
        "import json, tracemalloc\n"
        "from decimal import Decimal\n"
        "from tier0_sota.tv import bridge\n"
        f"base = {base!r}\n"
        "big_d = Decimal('1.' + '0' * 100_000)\n"
        "if tracemalloc.is_tracing(): tracemalloc.stop()\n"
        "tracemalloc.start()\n"
        "c0, _ = tracemalloc.get_traced_memory()\n"
        "err = ''\n"
        "try:\n"
        "    bridge.validate_tv_display_alert_payload({**base, 'trigger_price': big_d})\n"
        "except ValueError as exc:\n"
        "    err = str(exc)\n"
        "_, p1 = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "print(json.dumps({'err': err, 'peak_delta': p1 - c0}))\n"
    )
    sub_big = subprocess.run(
        [sys.executable, "-B", *(["-O"] * sys.flags.optimize), "-c", mem_probe_code],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    big_out = json.loads(sub_big.stdout)
    assert "exceeds supported exact decimal size" in big_out["err"]
    assert big_out["peak_delta"] < 50_000

    mi_root = tmp_path / "mi_test"
    mi_9p = mi_root / "mnt_9p"
    mi_9p.mkdir(parents=True)
    mi_file = tmp_path / "fake_mountinfo"
    mi_file.write_text(
        f"1 0 8:1 / / rw - ext4 /dev/sda1 rw\n2 1 0:42 / {mi_9p.resolve()} rw - 9p drvfs rw\n",
        encoding="utf-8",
    )
    with monkeypatch.context() as mp:
        mp.setenv("TIER0_MOUNTINFO_PATH", str(mi_file))
        with pytest.raises(ValueError, match="redirected diagnostic path"):
            bridge.stage_tv_alert_preset(
                real_alert,
                staged_path=mi_9p / "staged_tv_presets.json",
                watchlist_path=tmp_path / "no_wl.json",
            )

    from tier0_sota.tv import tickets as tv_tickets

    bare_movers = tmp_path / "bare_movers.json"
    bare_movers.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="entries/movers"):
        tv_tickets.refresh_tickets_from_paths(
            movers_path=bare_movers,
            out_dir=tmp_path / "bare_out",
        )

    # (6) _stage_validated_decision11_batch rejects legacy qty=999 prior store,
    #     resolve_or_stage_symbol_alert requires paper_only=True & valid BUY/SELL stop order,
    #     and --ingest-decision11 unreceipted rejects duplicate JSON keys & 9p movers_path.
    d11_bad_dir = tmp_path / "r3_d11_bad_prior"
    d11_bad_dir.mkdir()
    d11_staged = d11_bad_dir / "staged_tv_presets.json"
    d11_staged.write_text(
        json.dumps({"presets": [{"alert_id": "b" * 16, "qty": 999, "semi_auto_confirmed": True}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="qty=1"):
        bridge._stage_validated_decision11_batch(
            [({"accepted": True}, {**bridge.validate_tv_alert_payload(real_alert, venue="IBKR")})],
            staged_path=d11_staged,
        )
    assert not (d11_bad_dir / "tv_half_auto_audit.duckdb").exists()

    no_paper_dir = tmp_path / "r3_no_paper_resolve"
    no_paper_dir.mkdir()
    valid_p = bridge.validate_tv_alert_payload(real_alert, venue="IBKR")
    (no_paper_dir / "staged_tv_presets.json").write_text(
        json.dumps({"presets": [valid_p]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not found"):
        bridge.resolve_or_stage_symbol_alert(
            valid_p["alert_id"],
            staged_path=no_paper_dir / "staged_tv_presets.json",
            watchlist_path=tmp_path / "no_wl.json",
        )

    dup_movers = tmp_path / "r3_dup_movers.json"
    dup_movers.write_text('{"entries": [], "entries": []}', encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdin", io.StringIO(json.dumps({"event_id": "x"})))
        with pytest.raises(ValueError, match="Duplicate JSON key"):
            bridge.main(
                [
                    "--ingest-decision11",
                    "-",
                    "--movers-path",
                    str(dup_movers),
                    "--intake-db-path",
                    str(tmp_path / "d11_dup.duckdb"),
                ]
            )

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

    # Round 4 blind Codex remediation checks (PR #515 — 8 P1 + 4 P2).
    # (R4-New-P2) Nested momentum_trigger_reason.trigger_price stays JSON-float (no Decimal leak).
    nested_trig_file = tmp_path / "r4_nested_trig.json"
    nested_trig_file.write_text(
        json.dumps({**real_alert, "momentum_trigger_reason": {"trigger_price": 12.34}}),
        encoding="utf-8",
    )
    nested_staged = tmp_path / "r4_nested_staged.json"
    res_nested = bridge.ingest_alerts_file(
        nested_trig_file,
        staged_path=nested_staged,
        watchlist_path=tmp_path / "no_wl.json",
    )
    assert res_nested[0]["momentum_trigger_reason"]["trigger_price"] == 12.34

    # (R4-P2-1) Valid 512-char `1.` + 510 zeros passes exact decimal & precision gates.
    exact_512 = "1." + ("0" * 510)
    disp_512 = bridge.validate_tv_display_alert_payload({**base, "trigger_price": exact_512})
    assert disp_512["trigger_price"] == 1.0 and disp_512["trigger_price_decimal"] == "1"
    raw_512 = json.dumps({**real_alert, "trigger_price": "__TP__", "stop_price": 0.99}).replace(
        '"__TP__"', exact_512
    )
    parsed_512 = bridge._loads_strict_json(raw_512, exact_governed_fields=True)
    ok_512 = bridge.validate_tv_alert_payload(parsed_512, venue="IBKR")
    assert ok_512["trigger_price"] == 1.0

    # (R4-P2-2) Quoted SELL trigger "1e-100000" fails in O(1) memory before Fraction expansion.
    sell_exp_probe = (
        "import json, tracemalloc\n"
        "from tier0_sota.tv import bridge\n"
        f"alert = {real_alert!r}\n"
        "alert['side'] = 'SELL'\n"
        "alert['trigger_price'] = '1e-100000'\n"
        "alert['stop_price'] = '1.01'\n"
        "if tracemalloc.is_tracing(): tracemalloc.stop()\n"
        "tracemalloc.start()\n"
        "c0, _ = tracemalloc.get_traced_memory()\n"
        "err = ''\n"
        "try:\n"
        "    bridge.validate_tv_alert_payload(alert, venue='IBKR')\n"
        "except ValueError as exc:\n"
        "    err = str(exc)\n"
        "_, p1 = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "print(json.dumps({'err': err, 'peak_delta': p1 - c0}))\n"
    )
    sub_exp = subprocess.run(
        [sys.executable, "-B", *(["-O"] * sys.flags.optimize), "-c", sell_exp_probe],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    exp_out = json.loads(sub_exp.stdout)
    assert "cannot be represented within (0, 1e9)" in exp_out["err"]
    assert exp_out["peak_delta"] < 50_000

    # (R4-New-P1) 65-digit int & >10MB rendered staged JSON refused BEFORE DuckDB/JSON write.
    int65_staged = tmp_path / "r4_int65_dir" / "staged_tv_presets.json"
    with pytest.raises(ValueError, match="64-digit"):
        bridge.stage_tv_alert_preset(
            {**real_alert, "momentum_trigger_reason": {"big_int": 10**64}},
            staged_path=int65_staged,
            watchlist_path=tmp_path / "no_wl.json",
        )
    assert not int65_staged.exists()

    big_str_staged = tmp_path / "r4_10mb_dir" / "staged_tv_presets.json"
    with pytest.raises(ValueError, match="exceeds max"):
        bridge.stage_tv_alert_preset(
            {
                **real_alert,
                "momentum_trigger_reason": {"pad1": "x" * 5_200_000, "pad2": "y" * 5_200_000},
            },
            staged_path=big_str_staged,
            watchlist_path=tmp_path / "no_wl.json",
        )
    assert not (big_str_staged.parent / "tv_half_auto_audit.duckdb").exists()

    # (R4-P1-4) Duplicate shortable key in watchlist refused; nested non-str key under overwritten
    # field refused BEFORE payload normalization.
    dup_wl = tmp_path / "r4_dup_wl.json"
    dup_wl.write_text(
        '{"entries": [{"symbol": "NVDA", "shortable": false, "shortable": true, '
        '"easy_to_borrow": true}]}',
        encoding="utf-8",
    )
    sell_ok = {**real_alert, "side": "SELL", "trigger_price": 140.0, "stop_price": 141.4}
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        bridge.stage_tv_alert_preset(
            sell_ok,
            staged_path=tmp_path / "r4_sell_dup_wl.json",
            watchlist_path=dup_wl,
        )
    with pytest.raises(ValueError, match="Non-string mapping key"):
        bridge.validate_tv_alert_payload(
            {**real_alert, "momentum_trigger_reason": {"calibrated_category": {1: "bad"}}},
            venue="IBKR",
        )

    # (R4-P1-5 & P1-3) Prior store rejects unsafe top-level flags, off-grid stops, and bad
    # contract safety fields; multi-row batch failure leaves 0 DuckDB/Parquet/JSON writes.
    valid_existing = bridge.validate_tv_alert_payload(real_alert, venue="IBKR")
    bad_top_dir = tmp_path / "r4_bad_top"
    bad_top_dir.mkdir()
    (bad_top_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "paper_only": False,
                "presets": [valid_existing],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="paper-only"):
        bridge.stage_tv_alert_preset(
            real_alert,
            staged_path=bad_top_dir / "staged_tv_presets.json",
            watchlist_path=tmp_path / "no_wl.json",
        )
    bad_stop_dir = tmp_path / "r4_bad_stop_prior"
    bad_stop_dir.mkdir()
    (bad_stop_dir / "staged_tv_presets.json").write_text(
        json.dumps({"presets": [{**valid_existing, "stop_price": 138.251}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Rule-612"):
        bridge.stage_tv_alert_preset(
            real_alert,
            staged_path=bad_stop_dir / "staged_tv_presets.json",
            watchlist_path=tmp_path / "no_wl.json",
        )
    bad_contract_dir = tmp_path / "r4_bad_contract_prior"
    bad_contract_dir.mkdir()
    (bad_contract_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [valid_existing],
                "preset_contracts_by_alert_id": {
                    valid_existing["alert_id"]: {
                        "qty": 999,
                        "order_eligible": True,
                        "semi_auto_confirmed": False,
                        "live_execution_enabled": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="qty=1"):
        bridge._stage_validated_decision11_batch(
            [({"accepted": True}, valid_existing)],
            staged_path=bad_contract_dir / "staged_tv_presets.json",
        )
    batch_dir = tmp_path / "r4_atomic_batch"
    batch_dir.mkdir()
    batch_staged = batch_dir / "staged_tv_presets.json"
    bad_second = {**valid_existing, "alert_id": "c" * 16, "symbol": "MSFT"}
    batch_db = batch_dir / "tv_half_auto_audit.duckdb"
    # Fail inside the DuckDB transaction (after INSERT executemany) to prove SQL ROLLBACK
    (batch_dir / "tv_staged_presets.parquet").mkdir()
    with pytest.raises(OSError):
        bridge._persist_staged_preset_batch_locked(
            batch_staged, [valid_existing, bad_second], source="tv_bridge"
        )
    assert not batch_staged.exists()
    if batch_db.exists():
        import duckdb as _duck_rb

        with _duck_rb.connect(str(batch_db), read_only=True) as rb_conn:
            rb_row = rb_conn.execute("SELECT COUNT(*) FROM tv_staged_presets").fetchone()
            assert rb_row is not None and rb_row[0] == 0

    # (R4-P1-6) resolve_or_stage_symbol_alert refuses forged alert_id, IBKR_LIVE_3000, loose stop.
    reuse_dir = tmp_path / "r4_reuse_guard"
    reuse_dir.mkdir()
    reuse_staged = reuse_dir / "staged_tv_presets.json"
    import time

    now_ms_r = int(time.time() * 1000)
    fresh_ms_r = now_ms_r - (now_ms_r % 60_000)

    def _rehash_row(r: dict[str, Any]) -> dict[str, Any]:
        tp_t = bridge._format_decimal_hash_token(Decimal(str(r["trigger_price"])))
        sp_t = bridge._format_decimal_hash_token(Decimal(str(r["stop_price"])))
        dsrc = (
            f"{r['symbol']}:{r['ts_utc_ms']}:{r['side']}:{r['session']}:"
            f"{tp_t}:{sp_t}:{r['trailing_schedule']}"
        )
        return {**r, "alert_id": hashlib.sha256(dsrc.encode("utf-8")).hexdigest()[:16]}

    for forged_row in (
        {**valid_existing, "alert_id": "f" * 16, "ts_utc_ms": fresh_ms_r},
        _rehash_row({**valid_existing, "venue_profile": "IBKR_LIVE_3000", "ts_utc_ms": fresh_ms_r}),
        _rehash_row(
            {**valid_existing, "trigger_price": 140.0, "stop_price": 1.001, "ts_utc_ms": fresh_ms_r}
        ),
    ):
        reuse_staged.write_text(
            json.dumps(
                {
                    "schema_version": "tier0.staged-tv-presets.v1",
                    "paper_only": True,
                    "semi_auto_confirmed": False,
                    "live_execution_enabled": False,
                    "presets": [forged_row],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="not found"):
            bridge.resolve_or_stage_symbol_alert(
                str(forged_row["alert_id"]),
                staged_path=reuse_staged,
                watchlist_path=tmp_path / "no_wl.json",
            )

    # (R4-P1-8) Symlinked parent directory & direct Decision-11 9p DB path rejected before mkdir.
    real_sub = tmp_path / "r4_real_sub"
    real_sub.mkdir()
    sym_parent = tmp_path / "r4_sym_parent"
    sym_parent.symlink_to(real_sub, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        bridge._require_native_bridge_path(sym_parent / "staged_tv_presets.json")
    with monkeypatch.context() as mp:
        mp.setenv("TIER0_MOUNTINFO_PATH", str(mi_file))
        d11_9p_db = mi_9p / "direct_d11.duckdb"
        with pytest.raises(ValueError, match="redirected diagnostic path"):
            bridge.ingest_decision11_intake_event({}, intake_db_path=d11_9p_db)
        assert not d11_9p_db.exists()

    # (R4-P2-4) refresh_tickets_from_paths rejects symlinks & receipts refuse legacy 357054653.
    real_movers = tmp_path / "r4_real_movers.json"
    real_movers.write_text('{"entries": []}', encoding="utf-8")
    sym_movers = tmp_path / "r4_sym_movers.json"
    sym_movers.symlink_to(real_movers)
    with pytest.raises(ValueError, match="symlink"):
        tv_tickets.refresh_tickets_from_paths(movers_path=sym_movers, out_dir=tmp_path / "sym_out")
    with pytest.raises(ValueError, match="357054653"):
        tv_tickets._summarize_tv_cloud_mcp_sync({"cloud_watchlist": {"watchlist_id": "357054653"}})

    # (R4-P1-1) --ingest-decision11 preserves exact Decimal on payload governed fields & rejects
    # off-grid 140.4400000000000000000001 instead of collapsing to 140.44.
    d11_offgrid_json = json.dumps(
        {
            "event_disposition": "ENTRY",
            "paper_route": "IBKR_PAPER_4002",
            "payload": {
                **real_alert,
                "side": "SELL",
                "trigger_price": 140.0,
                "stop_price": "__OFFGRID__",
            },
        }
    ).replace('"__OFFGRID__"', "140.4400000000000000000001")
    d11_offgrid_file = tmp_path / "r4_d11_offgrid.json"
    d11_offgrid_file.write_text(d11_offgrid_json, encoding="utf-8")
    with pytest.raises(ValueError, match="Rule-612"):
        bridge.main(
            [
                "--ingest-decision11",
                str(d11_offgrid_file),
                "--intake-db-path",
                str(tmp_path / "r4_d11_offgrid.duckdb"),
                "--staged-path",
                str(tmp_path / "r4_d11_offgrid_staged.json"),
            ]
        )

    # (R4-P1-7) Receipted empty Decision-11 publication rejects missing held movers even with
    # matching source_file_sha256, and rejects future/inconsistent receiver_clock_evidence.

    empty_pub_path = tmp_path / "r4_empty_pub.json"
    empty_pub_bytes = json.dumps(
        {
            "schema_version": "tier0.tv-alert-publication.v1",
            "publication": {"published_at_utc": "2026-12-18T15:00:00+00:00", "max_age_secs": 900},
            "source_scan": {"source_file_sha256": "a" * 64},
            "alerts": [],
        }
    ).encode("utf-8")
    empty_pub_path.write_bytes(empty_pub_bytes)
    with monkeypatch.context() as mp:
        mp.setattr(
            bridge, "_verify_alert_manifest_receipt", lambda *a, **kw: json.loads(empty_pub_bytes)
        )
        with pytest.raises(ValueError, match="Held movers artifact"):
            bridge.ingest_decision11_publisher_manifest(
                empty_pub_path,
                movers_sha256="a" * 64,
                intake_db_path=tmp_path / "r4_empty_d11.duckdb",
            )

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

    with monkeypatch.context() as mp_stage:
        mp_stage.setattr(bridge, "ingest_alerts_file", _forbid_reopen)
        mp_stage.setattr(bridge, "stage_tv_alert_preset", _fake_stage)
        bridge.main(["--ingest-file", str(stageable_file), "--staged-path", str(staged_file)])
        out_file_stage = json.loads(capsys.readouterr().out)
    assert out_file_stage["ok"] is True
    assert out_file_stage["staged_count"] == 1
    assert staged_calls == [stageable_item]

    # W78-OCR-BRIDGE-02 regression: empty-string CLI symbol flags MUST enter their action branches
    # (`is not None`) and fail closed with ValueError rather than falling through to `staged`
    # UnboundLocalError; an action-less fallthrough raises ValueError("No bridge action flag...").
    for empty_flag in ("--quote-symbol", "--stage-symbol"):
        with pytest.raises(ValueError, match="Invalid symbol"):
            bridge.main([empty_flag, ""])
    with pytest.raises(ValueError, match="symbol_or_alert_id must be non-empty"):
        bridge.main(["--resolve-symbol", ""])

    empty_ns = argparse.Namespace(
        ingest_file=None,
        ingest_stdin=False,
        validate_display_alert=None,
        ingest_decision11=None,
        prune_stale=False,
        quote_symbol=None,
        stage_symbol=None,
        resolve_symbol=None,
        stage_first_hint_top=None,
    )
    with monkeypatch.context() as mp_empty:
        mp_empty.setattr(
            argparse.ArgumentParser,
            "parse_args",
            lambda _self, _argv=None: empty_ns,
        )
        with pytest.raises(ValueError, match="No bridge action flag specified"):
            bridge.main([])

    # Round 5 PR #515 regressions (12 P1 + 4 P2, folded into existing node_id -> 0 duration drift)
    # R5-P1-1 + R5-P2-4: manifest["alerts"][i]["payload"] keeps Decimal + limit_collar_bps
    d11_man_offgrid = json.dumps(
        {
            "schema_version": "tier0.tv-alert-publication.v1",
            "alerts": [
                {
                    "payload": {
                        **real_alert,
                        "session": "OVERNIGHT",
                        "order_type": "STOP_LIMIT",
                        "limit_collar_bps": "__COL_OFFGRID__",
                    }
                }
            ],
        }
    ).replace('"__COL_OFFGRID__"', "50.0000000000000000000001")
    parsed_man = bridge._loads_strict_json(
        d11_man_offgrid, preserve_decimal_floats=False, exact_decision11_payload=True
    )
    col_val = parsed_man["alerts"][0]["payload"]["limit_collar_bps"]
    assert isinstance(col_val, Decimal)
    assert str(col_val) == "50.0000000000000000000001"
    with pytest.raises(ValueError, match="limit_collar_bps"):
        bridge.validate_tv_alert_payload(parsed_man["alerts"][0]["payload"])
    tiny_collar_wire = {
        **real_alert,
        "session": "RTH",
        "order_type": "STOP_MARKET",
        "limit_collar_bps": Decimal("1e-21"),
        "calibrated_category": "EARLY_EP_MOMENTUM_BURST",
    }
    with pytest.raises(ValueError, match="limit_collar_bps"):
        bridge._validate_governed_publisher_wire(
            tiny_collar_wire,
            symbol=real_alert["symbol"],
            side="BUY",
            bar_close_utc_ms=real_alert["ts_utc_ms"],
            alert_type="EARLY_EP_MOMENTUM_BURST",
            paper_route="IBKR_PAPER_4002",
        )

    # R5-P1-2: Decision-11 publisher wire rejects BUY stop >= trigger and SELL stop <= trigger
    bad_wire = {
        **real_alert,
        "side": "BUY",
        "trigger_price": Decimal("100.00"),
        "stop_price": Decimal("101.00"),
        "calibrated_category": "EARLY_EP_MOMENTUM_BURST",
    }
    with pytest.raises(ValueError, match="BUY stop"):
        bridge._validate_governed_publisher_wire(
            bad_wire,
            symbol=real_alert["symbol"],
            side="BUY",
            bar_close_utc_ms=real_alert["ts_utc_ms"],
            alert_type="EARLY_EP_MOMENTUM_BURST",
            paper_route="IBKR_PAPER_4002",
        )

    # R5-P1-3: Ordinary batch crash recovery cleans tv_staged_pending_publications atomically
    rec_dir = tmp_path / "r5_ord_recover"
    rec_dir.mkdir()
    rec_staged = rec_dir / "staged_tv_presets.json"
    rec_db = rec_dir / "tv_half_auto_audit.duckdb"
    with monkeypatch.context() as mp:
        mp.setattr(
            bridge,
            "_atomic_write_json",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("simulated crash after db")),
        )
        with pytest.raises(OSError, match="simulated crash after db"):
            bridge._persist_staged_preset_batch_locked(
                rec_staged, [valid_existing], source="tv_bridge"
            )
    assert rec_db.is_file()
    assert not rec_staged.exists()
    _a_ids, _ar_ids, pend_ids = bridge._load_audit_staged_state(rec_db)
    assert valid_existing["alert_id"] in pend_ids
    bridge._persist_staged_preset_batch_locked(rec_staged, [valid_existing], source="tv_bridge")
    _a_ids2, _ar_ids2, pend_ids2 = bridge._load_audit_staged_state(rec_db)
    assert pend_ids2 == set()
    assert rec_staged.is_file()

    # R5 P1-02: interrupted replacement with SAME alert_id (JSON=IBKR, DB+pending=ALPACA)
    # is NOT cleared by unrelated staging and Decision-11 retry republishes ALPACA into JSON!
    alp_row = bridge.validate_tv_alert_payload(
        {**real_alert, "venue": "ALPACA", "venue_profile": "ALPACA_PAPER_200"},
        venue="ALPACA",
    )
    alp_row["alert_id"] = valid_existing["alert_id"]
    other_row = bridge.validate_tv_alert_payload({**real_alert, "symbol": "AMD"}, venue="IBKR")
    bridge.persist_tv_presets_duckdb(
        rec_db,
        [alp_row],
        source="tv_decision11_intake",
        pending_publication_alert_ids=[alp_row["alert_id"]],
    )
    bridge._persist_staged_preset_batch_locked(rec_staged, [other_row], source="tv_bridge")
    _a3, _ar3, pend3 = bridge._load_audit_staged_state(rec_db)
    assert alp_row["alert_id"] in pend3
    d11_repub = bridge._stage_validated_decision11_batch(
        [({"outcome": "ACCEPTED_FIRST_RECEIPT", "actionable_preset_emitted": True}, alp_row)],
        staged_path=rec_staged,
    )
    assert len(d11_repub) == 1
    repaired_doc = json.loads(rec_staged.read_text(encoding="utf-8"))
    by_aid_rep = {p["alert_id"]: p for p in repaired_doc["presets"]}
    assert by_aid_rep[alp_row["alert_id"]]["venue"] == "ALPACA"

    # R5-P1-4 + P1-6: prune checks prior store BEFORE DuckDB (contracts/dups/qty)
    prune_tamper_dir = tmp_path / "r5_prune_tamper"
    prune_tamper_dir.mkdir()
    pt_staged = prune_tamper_dir / "staged_tv_presets.json"
    pt_db = prune_tamper_dir / "tv_half_auto_audit.duckdb"
    expired_row = {
        **valid_existing,
        "session": "OVERNIGHT",
        "order_type": "STOP_LIMIT",
        "limit_collar_bps": 50.0,
        "staged_at_utc": "2026-11-27T02:00:00+00:00",
    }
    for bad_store in (
        {
            "schema_version": "tier0.staged-tv-presets.v1",
            "semi_auto_confirmed": True,
            "presets": [expired_row],
        },
        {
            "schema_version": "tier0.staged-tv-presets.v1",
            "presets": [expired_row, dict(expired_row)],
        },
        {
            "schema_version": "tier0.staged-tv-presets.v1",
            "presets": [expired_row],
            "preset_contracts_by_alert_id": {
                expired_row["alert_id"]: {
                    "alert_id": expired_row["alert_id"],
                    "symbol": "WRONG_SYM",
                    "qty": 1,
                    "semi_auto_confirmed": False,
                    "live_execution_enabled": False,
                }
            },
        },
    ):
        pt_staged.write_text(json.dumps(bad_store), encoding="utf-8")
        with pytest.raises(ValueError):
            bridge.prune_and_archive_staged_presets(
                staged_path=pt_staged,
                duckdb_path=pt_db,
                active_session="RTH",
            )
        assert not pt_db.exists()

    # R5-P1-5: _build_symbol_order_card keeps exact Decimal stop BEFORE Rule-612
    sub_row = {
        "symbol": "PENNY",
        "side": "BUY",
        "session": "RTH",
        "live_price": "101.00",
        "stop_now": "100.00001",
        "natr_pct": "0.020",
        "venue": "IBKR",
        "venue_profile": "IBKR_PAPER_4002",
    }
    card_sub = tv_tickets._build_symbol_order_card(sub_row, card_kind="ACTIVE_STAGED", venue="IBKR")
    assert card_sub["stop_trigger_price"] == pytest.approx(100.01, abs=1e-6)

    # R5-P1-6 + R7 P2-3 off-hours reuse: valid OVERNIGHT baseline succeeds; STOP_MARKET fails
    ovn_now_r5 = dt.datetime(2026, 12, 18, 6, 0, 5, tzinfo=dt.UTC)
    bar_r5 = int(dt.datetime(2026, 12, 18, 6, 0, 0, tzinfo=dt.UTC).timestamp() * 1000)
    ovn_good = bridge.validate_tv_alert_payload(
        {
            **real_alert,
            "session": "OVERNIGHT",
            "order_type": "STOP_LIMIT",
            "limit_collar_bps": 50.0,
            "stop_price": 138.60,
            "data_source": "alpaca_sip",
            "ts_utc_ms": bar_r5,
        },
        venue="IBKR",
        now_ms=int(ovn_now_r5.timestamp() * 1000),
    )
    on_bad_collar: dict[str, Any] = {
        **ovn_good,
        "order_type": "STOP_MARKET",
        "limit_collar_bps": 0.0,
    }
    on_bad_collar_sop = dict(on_bad_collar["session_order_presets"])
    on_bad_collar_sop["OVERNIGHT"] = {
        **on_bad_collar_sop["OVERNIGHT"],
        "order_mode": "STOP_MARKET",
        "collar_bps": 0.0,
        "stop_limit_price": None,
    }
    on_bad_collar["session_order_presets"] = on_bad_collar_sop
    col_staged = tmp_path / "r5_offhours_reuse.json"
    col_staged.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "paper_only": True,
                "semi_auto_confirmed": False,
                "live_execution_enabled": False,
                "presets": [ovn_good],
            }
        ),
        encoding="utf-8",
    )
    reused_ovn = bridge.resolve_or_stage_symbol_alert(
        ovn_good["alert_id"],
        staged_path=col_staged,
        watchlist_path=tmp_path / "no_wl2.json",
        now_utc=ovn_now_r5,
    )
    assert reused_ovn["reused"] is True and reused_ovn["alert_id"] == ovn_good["alert_id"]
    col_staged.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "paper_only": True,
                "semi_auto_confirmed": False,
                "live_execution_enabled": False,
                "presets": [on_bad_collar],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not found"):
        bridge.resolve_or_stage_symbol_alert(
            on_bad_collar["alert_id"],
            staged_path=col_staged,
            watchlist_path=tmp_path / "no_wl2.json",
            now_utc=ovn_now_r5,
        )

    # R5-P1-7: IBKR_LIVE_3000 excluded from ACTIVE_STAGED in DuckDB
    with pytest.raises(ValueError, match="non-paper venue_profile"):
        bridge.persist_tv_presets_duckdb(
            tmp_path / "r5_live_vp.duckdb",
            [{**valid_existing, "venue_profile": "IBKR_LIVE_3000"}],
            status="ACTIVE_STAGED",
        )

    # R5-P1-7/8 + P2-06: Genuine minimal RTH IBKR preset (ref=10.003 -> entry=10.00, stop=9.80,
    # where |10.003 - 9.80| > 2% trigger but |10.00 - 9.80| <= 2% limit) reloads & prunes!
    min_dir = tmp_path / "r5_min_reload"
    min_dir.mkdir()
    min_staged = min_dir / "staged_tv_presets.json"
    min_row = {
        "alert_id": "a" * 16,
        "symbol": "AAPL",
        "side": "BUY",
        "qty": 1,
        "venue": "IBKR",
        "venue_profile": "IBKR_PAPER_4002",
        "session": "RTH",
        "order_type": "STOP_MARKET",
        "trigger_price": 10.003,
        "stop_price": 9.80,
        "limit_collar_bps": 0.0,
        "trailing_schedule": "baseline",
        "natr_pct": 0.02,
        "semi_auto_confirmed": False,
        "session_order_presets": {
            "RTH": {
                "entry_limit_price": 10.00,
                "initial_stop_price": 9.80,
            }
        },
    }
    bridge._persist_staged_preset_batch_locked(
        min_staged, [min_row], source="mcp_minimal", input_form="minimal"
    )
    loaded_p, _loaded_c = bridge._load_and_validate_existing_staged_store(min_staged)
    assert min_row["alert_id"] in loaded_p
    prune_min = bridge.prune_and_archive_staged_presets(
        staged_path=min_staged, active_session="RTH"
    )
    assert prune_min["kept_count"] == 1
    # R9 P2-02: Order-card refresh handles minimal off-grid trigger 10.003 & limit 10.00
    min_cards_doc = tv_tickets.build_tv_order_presets(
        {
            "active_session": "RTH",
            "venue": "IBKR",
            "venue_profile": "IBKR_PAPER_4002",
            "tickets": [],
            "standby_presets": [],
        },
        manual_staged_presets=[loaded_p[min_row["alert_id"]]],
    )
    assert min_cards_doc["symbol_order_cards"][0]["entry_limit_price"] == 10.0

    # R5-P1-9: Zero-alert held clock must match source_scan digest & reject future receiver clock
    zero_dir = tmp_path / "r5_zero_alert"
    zero_dir.mkdir()
    zero_movers = zero_dir / "movers.json"
    zero_movers.write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-12-18T15:00:00+00:00",
                "entries": [],
                "scan_clock_evidence": {
                    "observer_id": "prod",
                    "wall_utc": "2026-12-18T15:00:00+00:00",
                    "generated_at_utc": "2026-12-18T15:00:00+00:00",
                    "scan_code_digest": "e" * 64,
                    "monotonic_ns": 1_000_000,
                    "timebase_id": "tb1",
                },
            }
        ),
        encoding="utf-8",
    )
    zero_m_sha = hashlib.sha256(zero_movers.read_bytes()).hexdigest()
    zero_pub = zero_dir / "pub.json"
    zero_pub.write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-alert-publication.v1",
                "publication": {
                    "published_at_utc": "2026-12-18T15:00:00+00:00",
                    "max_age_secs": 900,
                },
                "source_scan": {
                    "source_file_sha256": zero_m_sha,
                    "scan_generated_at_utc": "2026-12-18T15:00:00+00:00",
                    "scan_code_digest": "d" * 64,
                },
                "alerts": [],
            }
        ),
        encoding="utf-8",
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            bridge,
            "_verify_alert_manifest_receipt",
            lambda *a, **kw: json.loads(zero_pub.read_text(encoding="utf-8")),
        )
        with pytest.raises(ValueError, match="does not match source_scan"):
            bridge.ingest_decision11_publisher_manifest(
                zero_pub,
                movers_path=zero_movers,
                movers_sha256=zero_m_sha,
                intake_db_path=zero_dir / "d11.duckdb",
                receiver_clock_evidence={
                    "observer_id": "recv",
                    "wall_utc": "2026-12-18T15:01:00+00:00",
                    "monotonic_ns": 61_000_000_000,
                    "timebase_id": "tb1",
                },
                now_utc=dt.datetime(2026, 12, 18, 15, 1, 0, tzinfo=dt.UTC),
            )
    # R5 P1-13: separate source freshness vs pub age, enforce scan <= pub <= recv <= now
    scan_dt_z = dt.datetime(2026, 12, 18, 15, 0, 0, tzinfo=dt.UTC)
    scan_ns_z = int(scan_dt_z.timestamp() * 1_000_000_000)
    zero_movers_ok = zero_dir / "movers_ok.json"
    zero_movers_ok.write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": scan_dt_z.isoformat(),
                "entries": [],
                "scan_clock_evidence": {
                    "observer_id": "prod",
                    "wall_utc": scan_dt_z.isoformat(),
                    "wall_ns": scan_ns_z,
                    "generated_at_utc": scan_dt_z.isoformat(),
                    "scan_code_digest": "e" * 64,
                    "boot_id": "b1",
                    "boottime_ns": 1_000_000_000,
                    "monotonic_ns": 1_000_000_000,
                    "clock_resolution_us": 2,
                    "timebase_id": "tb1",
                    "host_clock_read": True,
                },
            }
        ),
        encoding="utf-8",
    )
    zero_m_ok_sha = hashlib.sha256(zero_movers_ok.read_bytes()).hexdigest()
    zero_pub_late = zero_dir / "pub_late.json"
    zero_pub_late_doc = {
        "schema_version": "tier0.tv-alert-publication.v1",
        "publication": {"published_at_utc": "2026-12-18T15:02:30+00:00", "max_age_secs": 60},
        "source_scan": {
            "source_file_sha256": zero_m_ok_sha,
            "scan_generated_at_utc": scan_dt_z.isoformat(),
            "scan_code_digest": "e" * 64,
        },
        "alerts": [],
    }
    zero_pub_late.write_text(json.dumps(zero_pub_late_doc), encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(bridge, "_verify_alert_manifest_receipt", lambda *a, **kw: zero_pub_late_doc)
        # Valid causal order scan(00s) <= pub(150s) <= recv(151s) < now(165s) accepted!
        rc_mod = bridge._rc
        offset_ev_z = rc_mod.ClockOffsetEvidence(
            bound_evidence_kind=rc_mod.BOUND_KIND_PAIRED_TWO_WAY_EXCHANGE,
            bound_provenance="ptp-two-way-paired-exchange",
            bound_record_sha256="f" * 64,
            measurement_start_utc="2026-12-18T14:55:00+00:00",
            measurement_end_utc="2026-12-18T14:55:01+00:00",
            bound_valid_from_utc="2026-12-18T14:55:00+00:00",
            bound_valid_until_utc="2026-12-18T15:10:00+00:00",
            bound_validity_clock="observer_wall_utc",
            includes_drift_and_resolution=True,
            offset_lo_us=-500,
            offset_hi_us=500,
        )
        recv_ok_dt = dt.datetime(2026, 12, 18, 15, 2, 31, tzinfo=dt.UTC)
        ok_z = bridge.ingest_decision11_publisher_manifest(
            zero_pub_late,
            movers_path=zero_movers_ok,
            movers_sha256=zero_m_ok_sha,
            intake_db_path=zero_dir / "d11_ok.duckdb",
            receiver_clock_evidence={
                "observer_id": "recv",
                "wall_utc": recv_ok_dt.isoformat(),
                "wall_ns": int(recv_ok_dt.timestamp() * 1_000_000_000),
                "boot_id": "b1",
                "boottime_ns": 152_000_000_000,
                "monotonic_ns": 152_000_000_000,
                "clock_resolution_us": 2,
                "timebase_id": "tb1",
                "host_clock_read": True,
            },
            clock_offset_evidence=offset_ev_z,
            now_utc=dt.datetime(2026, 12, 18, 15, 2, 45, tzinfo=dt.UTC),
        )
        assert ok_z["accepted_count"] == 0
        # Pre-publication receipt recv(05s) < pub(150s) rejected fail-closed!
        recv_early_dt = dt.datetime(2026, 12, 18, 15, 0, 5, tzinfo=dt.UTC)
        with pytest.raises(ValueError, match="causal clock order"):
            bridge.ingest_decision11_publisher_manifest(
                zero_pub_late,
                movers_path=zero_movers_ok,
                movers_sha256=zero_m_ok_sha,
                intake_db_path=zero_dir / "d11_bad.duckdb",
                receiver_clock_evidence={
                    "observer_id": "recv",
                    "wall_utc": recv_early_dt.isoformat(),
                    "wall_ns": int(recv_early_dt.timestamp() * 1_000_000_000),
                    "boot_id": "b1",
                    "boottime_ns": 6_000_000_000,
                    "monotonic_ns": 6_000_000_000,
                    "clock_resolution_us": 2,
                    "timebase_id": "tb1",
                    "host_clock_read": True,
                },
                now_utc=dt.datetime(2026, 12, 18, 15, 3, 29, tzinfo=dt.UTC),
            )

    # R5-P1-10: Minimal session path preflights huge exponent tokens before Decimal/Fraction
    with pytest.raises(ValueError, match="underflow or upper-bound overflow"):
        bridge.validate_session_preset_contract(
            session="RTH",
            side="BUY",
            venue="IBKR",
            qty=1,
            natr_pct="1e9999999",
        )

    # R5-P1-11: Bounded 10MB cap before read on files and stdin
    over_file = tmp_path / "r5_over10mb.json"
    over_file.write_bytes(b" " * (bridge._MAX_JSON_PAYLOAD_BYTES + 5))
    with pytest.raises(ValueError, match="exceeds max"):
        bridge._read_regular_bytes_nofollow(over_file)
    import io as _io_r5

    with monkeypatch.context() as mp_in:
        mp_in.setattr(
            bridge.sys,
            "stdin",
            _io_r5.StringIO(" " * (bridge._MAX_JSON_PAYLOAD_BYTES + 16)),
        )
        with pytest.raises(ValueError, match="exceeds max"):
            bridge.main(["--validate-display-alert", "-"])
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        bridge._loads_strict_json('{"a": 1, "a": 2}')

    # R5-P1-12 + P2-3: Strict optional JSON rejects symlinks/duplicates; float 357054653.0 rejected
    opt_target = tmp_path / "r5_opt_real.json"
    opt_target.write_text('{"ok": true}', encoding="utf-8")
    opt_sym = tmp_path / "r5_opt_sym.json"
    opt_sym.symlink_to(opt_target)
    with pytest.raises(ValueError, match="symlink"):
        tv_tickets._read_json_optional(opt_sym)
    with pytest.raises(ValueError, match="357054653"):
        tv_tickets._reject_legacy_tv_watchlist_id({"wid": 357054653.0}, context="r5_float_wid")

    # R5-P2-1: Decimal canonical hashing trailing-zero parity (138.20 vs 138.2)
    h_20 = bridge._canonical_json_sha256({"p": Decimal("138.20"), "bad": Decimal("-1.00")})
    h_2 = bridge._canonical_json_sha256({"p": Decimal("138.2"), "bad": Decimal("-1")})
    assert h_20 == h_2

    # R5-P1-7 + P2-2: IBKR_LIVE_3000 preview never stages ACTIVE_STAGED; snapshot has paper flags
    snap_root = tmp_path / "r5_snap_flags"
    snap_root.mkdir()
    snap_movers = snap_root / "movers.json"
    snap_movers.write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-12-18T15:00:00+00:00",
                "feed_sources": ["alpaca_screener", "alpaca_sip"],
                "entries": [
                    {
                        "mtf_aligned_count": 5,
                        "vol_buildup_ratio": 2.0,
                        "symbol": "NVDA",
                        "side": "BUY",
                        "bar_close_utc": "2026-12-18T15:00:00+00:00",
                        "extreme_mover_eligible": True,
                        "last_price": 140.0,
                        "dollar_vol": 500_000_000.0,
                        "spread_bps": 3.0,
                        "session_move_pct": 5.5,
                        "daily_change_pct": 4.2,
                        "rvol": 3.5,
                        "rvol_normalized": 3.5,
                        "natr_pct": 0.02,
                        "shortable": True,
                        "easy_to_borrow": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    shared_out = snap_root / "shared_pack_out"
    paper_pack = tv_tickets.refresh_tickets_from_paths(
        movers_path=snap_movers,
        out_dir=shared_out,
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        now_utc=dt.datetime(2026, 12, 18, 15, 0, 5, tzinfo=dt.UTC),
    )
    assert paper_pack["staged_count"] >= 1
    snap_json = json.loads((shared_out / "staged_scan_presets.json").read_text(encoding="utf-8"))
    assert snap_json["paper_only"] is True
    assert snap_json["live_execution_enabled"] is False
    assert len(snap_json["presets"]) >= 1

    # Same directory under IBKR_LIVE_3000 removes prior paper staged_scan_presets.json!
    live_pack = tv_tickets.refresh_tickets_from_paths(
        movers_path=snap_movers,
        out_dir=shared_out,
        venue="IBKR",
        venue_profile="IBKR_LIVE_3000",
        now_utc=dt.datetime(2026, 12, 18, 15, 0, 5, tzinfo=dt.UTC),
    )
    assert live_pack["staged_count"] == 0
    assert not (shared_out / "staged_scan_presets.json").exists()

    # R5 round-final regressions: P1-01, P1-03, P1-04, P1-06, P1-08..12, P1-14..16, P2-01..05
    # P1-01: EXECUTED_ARCHIVED alert_id cannot be reactivated; corrupt exec status fails closed
    ex_dir = tmp_path / "r5f_exec_arch"
    ex_dir.mkdir()
    ex_staged = ex_dir / "staged_tv_presets.json"
    ex_db = ex_dir / "tv_half_auto_audit.duckdb"
    bridge.persist_tv_presets_duckdb(
        ex_db, [valid_existing], source="tv_bridge", status="EXECUTED_ARCHIVED"
    )
    with pytest.raises(ValueError, match="EXECUTED_ARCHIVED"):
        bridge._persist_staged_preset_batch_locked(ex_staged, [valid_existing], source="tv_bridge")
    corrupt_exec = ex_dir / "paper_farm_execution_status.json"
    corrupt_exec.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        bridge._collect_executed_tv_alert_ids(ex_dir)

    # P1-03 + R7 P2-4: input fits under cap; merged rendered JSON exceeds cap BEFORE DuckDB commit
    big_p_dir = tmp_path / "r5f_big_prune"
    big_p_dir.mkdir()
    big_p_staged = big_p_dir / "staged_tv_presets.json"
    big_p_db = big_p_dir / "tv_half_auto_audit.duckdb"
    _r9_w_ms = int(dt.datetime(2026, 12, 18, 15, 0, 5, tzinfo=dt.UTC).timestamp() * 1000)
    prune_kept_rth = bridge.validate_tv_alert_payload(
        {
            **real_alert,
            "session": "RTH",
            "order_type": "STOP_MARKET",
            "limit_collar_bps": 0.0,
            "data_source": "alpaca_sip",
            "ts_utc_ms": int(dt.datetime(2026, 12, 18, 15, 0, 0, tzinfo=dt.UTC).timestamp() * 1000),
        },
        venue="IBKR",
        now_ms=_r9_w_ms,
    )
    prune_exp_pm = bridge.validate_tv_alert_payload(
        {
            **real_alert,
            "symbol": "AMD",
            "session": "PRE_MARKET",
            "order_type": "STOP_LIMIT",
            "limit_collar_bps": 35.0,
            "data_source": "alpaca_sip",
            "ts_utc_ms": int(dt.datetime(2026, 12, 18, 13, 0, 0, tzinfo=dt.UTC).timestamp() * 1000),
        },
        venue="IBKR",
        now_ms=_r9_w_ms,
    )
    compact_in = json.dumps(
        {
            "schema_version": "tier0.staged-tv-presets.v1",
            "paper_only": True,
            "semi_auto_confirmed": False,
            "live_execution_enabled": False,
            "presets": [prune_kept_rth],
        },
        separators=(",", ":"),
    )
    big_p_staged.write_text(compact_in, encoding="utf-8")
    input_bytes_len = len(compact_in.encode("utf-8"))
    rendered_cap = input_bytes_len + 64
    assert prune_exp_pm["session"] == "PRE_MARKET"
    decode_calls: list[int] = []
    render_entered: list[bool] = []
    orig_loads_strict = bridge._loads_strict_json
    orig_render_strict = bridge._render_strict_json_text

    def _spy_loads(text: str, **kw: Any) -> Any:
        decode_calls.append(len(text.encode("utf-8")))
        return orig_loads_strict(text, **kw)

    def _spy_render(obj: Any) -> str:
        render_entered.append(True)
        return orig_render_strict(obj)

    with monkeypatch.context() as mp_cap:
        mp_cap.setattr(bridge, "_MAX_JSON_PAYLOAD_BYTES", rendered_cap)
        mp_cap.setattr(bridge, "_loads_strict_json", _spy_loads)
        mp_cap.setattr(bridge, "_render_strict_json_text", _spy_render)
        with pytest.raises(ValueError, match=r"Rendered JSON payload.*exceeds max"):
            bridge.prune_and_archive_staged_presets(
                staged_path=big_p_staged,
                duckdb_path=big_p_db,
                active_session="RTH",
                always_write=True,
                now_utc=dt.datetime(2026, 12, 18, 15, 0, 5, tzinfo=dt.UTC),
            )
    assert decode_calls and max(decode_calls) <= rendered_cap
    assert render_entered == [True]
    assert not big_p_db.exists()

    # P1-04: _allow_kept_revalidation_defer=True still refuses live_execution_enabled=True
    def_dir = tmp_path / "r5f_defer_safety"
    def_dir.mkdir()
    def_staged = def_dir / "staged_tv_presets.json"
    unsafe_kept_min = {
        **valid_existing,
        "ts_utc_ms": int(dt.datetime(2026, 12, 18, 15, 0, 0, tzinfo=dt.UTC).timestamp() * 1000),
        "session": "RTH",
        "order_type": "STOP_MARKET",
        "limit_collar_bps": 0.0,
        "staged_at_utc": "2026-12-18T15:00:00+00:00",
        "session_order_presets": {},
        "live_execution_enabled": True,
        "paper_only": False,
    }
    def_staged.write_text(json.dumps({"presets": [unsafe_kept_min]}), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable safety/paper lock"):
        bridge.prune_and_archive_staged_presets(
            staged_path=def_staged,
            now_utc=dt.datetime(2026, 12, 18, 15, 0, 5, tzinfo=dt.UTC),
            active_session="RTH",
            _allow_kept_revalidation_defer=True,
        )

    # P1-06: tier0.tv-alert.v1 BUY trigger=100 stop=50 + minimal contract rejected on reload
    v1_hack_dir = tmp_path / "r5f_v1_hack"
    v1_hack_dir.mkdir()
    v1_hack_staged = v1_hack_dir / "staged_tv_presets.json"
    v1_hack_row = {
        **valid_existing,
        "trigger_price": 100.0,
        "stop_price": 50.0,
        "session_order_presets": {"RTH": {"entry_limit_price": 50.0, "initial_stop_price": 50.0}},
    }
    v1_hack_staged.write_text(
        json.dumps(
            {
                "presets": [v1_hack_row],
                "preset_contracts_by_alert_id": {
                    v1_hack_row["alert_id"]: {
                        "alert_id": v1_hack_row["alert_id"],
                        "input_form": "minimal",
                        "symbol": v1_hack_row["symbol"],
                        "side": "BUY",
                        "qty": 1,
                        "semi_auto_confirmed": False,
                        "live_execution_enabled": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="minimal"):
        bridge._load_and_validate_existing_staged_store(v1_hack_staged)

    # P1-08: Staged store JSON rejects 138.25000000000000001 instead of float-rounding
    prec_dir = tmp_path / "r5f_prec"
    prec_dir.mkdir()
    prec_staged = prec_dir / "staged_tv_presets.json"
    prec_staged.write_text(
        json.dumps({"presets": [{**valid_existing, "stop_price": "__BAD__"}]}).replace(
            '"__BAD__"', "138.25000000000000001"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="loses precision"):
        bridge._load_and_validate_existing_staged_store(prec_staged)

    # P1-09: persist_tv_presets_duckdb rejects missing venue_profile & IBKR with ALPACA profile
    with pytest.raises(ValueError, match="non-paper venue_profile"):
        bridge.persist_tv_presets_duckdb(
            tmp_path / "r5f_p1_09.duckdb",
            [{k: v for k, v in valid_existing.items() if k != "venue_profile"}],
            source="direct",
            status="ACTIVE_STAGED",
        )
    with pytest.raises(ValueError, match="non-paper venue_profile"):
        bridge.persist_tv_presets_duckdb(
            tmp_path / "r5f_p1_09b.duckdb",
            [{**valid_existing, "venue": "IBKR", "venue_profile": "ALPACA_PAPER_200"}],
            source="direct",
            status="ACTIVE_STAGED",
        )
    with pytest.raises(ValueError, match="ACTIVE_STAGED"):
        bridge._persist_staged_preset_batch_locked(
            tmp_path / "r5f_leg.json", [valid_existing], source="s", status="LEGACY_PRUNED"
        )

    # P1-10: MCP minimal rejects 100.00000000000000001 & contract rejects off-grid 97.999999999
    from scripts import nautilus_mcp_server as mcp_srv

    with pytest.raises(ValueError, match="loses precision"):
        mcp_srv._stage_minimal_order_preset(
            {
                "symbol": "NVDA",
                "side": "BUY",
                "session": "RTH",
                "trigger_price": "100.00000000000000001",
            },
            staged_path=None,
            venue="IBKR",
        )
    with pytest.raises(ValueError, match="Rule-612"):
        bridge.validate_session_preset_contract(
            session="RTH",
            side="BUY",
            venue="IBKR",
            qty=1,
            natr_pct="0.02",
            wire_fields={"stop_price": "97.999999999"},
            ref_price=Decimal("100"),
            validate_local_stop_price=True,
        )

    # P1-11 + P1-12: D11 ALPACA_PAPER_200 pins omitted wire profile & stale recv clock fails closed
    # P1-12: Stale receiver clock > ceiling rejected fail-closed
    recv_stale_z = dt.datetime(2026, 12, 18, 15, 2, 31, tzinfo=dt.UTC)
    env_stub = bridge.Decision11IntakeEnvelope.model_construct(
        generated_at_utc="2026-12-18T15:02:30+00:00",
        scan_code_digest="e" * 64,
        bar_close_utc_ms=1_797_606_120_000,
        bar_timeframe="1m",
    )
    _fr_stale, err_stale = bridge._resolve_and_verify_receipt_freshness(
        env_stub,
        bar_eval={},
        mtf_inventory=None,
        scan_clock_evidence={
            "observer_id": "prod",
            "wall_utc": "2026-12-18T15:02:30+00:00",
            "generated_at_utc": "2026-12-18T15:02:30+00:00",
            "scan_code_digest": "e" * 64,
        },
        ranking_doc={},
        movers_doc={},
        governing_gate={"rank": 1},
        receiver_clock_evidence={"observer_id": "recv", "wall_utc": recv_stale_z.isoformat()},
        clock_offset_evidence=None,
        explicit_relative_error_bound_us=None,
        bound_provenance=None,
        cached_gate_only=False,
        now_utc=dt.datetime(2026, 12, 19, 15, 2, 31, tzinfo=dt.UTC),
    )
    assert err_stale == "RECEIPT_FRESHNESS_STALE_RECEIVER_CLOCK"
    # P1-14: resolve_or_stage_symbol_alert rejects cross-session & wrong venue_profile reuse
    reuse14_s = tmp_path / "r5f_p1_14_reuse.json"
    reuse14_wl = tmp_path / "r5f_p1_14_wl.json"
    reuse14_now = dt.datetime(2026, 12, 18, 15, 0, 5, tzinfo=dt.UTC)  # RTH
    reuse14_now_ms = int(reuse14_now.timestamp() * 1000)
    reuse14_wl.write_text(
        json.dumps({"generated_at_utc": "2026-12-18T15:00:00Z", "entries": []}),
        encoding="utf-8",
    )
    pm_row = bridge.validate_tv_alert_payload(
        {
            **real_alert,
            "session": "PRE_MARKET",
            "order_type": "STOP_LIMIT",
            "limit_collar_bps": 35.0,
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_200",
            "data_source": "alpaca_sip",
            "ts_utc_ms": int(dt.datetime(2026, 12, 18, 14, 0, 0, tzinfo=dt.UTC).timestamp() * 1000),
        },
        venue="ALPACA",
        now_ms=reuse14_now_ms,
    )
    rth_200 = bridge.validate_tv_alert_payload(
        {
            **real_alert,
            "symbol": "AMD",
            "session": "RTH",
            "order_type": "STOP_MARKET",
            "limit_collar_bps": 0.0,
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_200",
            "data_source": "alpaca_sip",
            "ts_utc_ms": int(
                dt.datetime(2026, 12, 18, 14, 59, 0, tzinfo=dt.UTC).timestamp() * 1000
            ),
        },
        venue="ALPACA",
        now_ms=reuse14_now_ms,
    )
    reuse14_s.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "semi_auto_confirmed": False,
                "presets": [pm_row, rth_200],
            }
        ),
        encoding="utf-8",
    )
    rth_200_ok = bridge.resolve_or_stage_symbol_alert(
        rth_200["alert_id"],
        staged_path=reuse14_s,
        watchlist_path=reuse14_wl,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_200",
        now_utc=reuse14_now,
    )
    assert rth_200_ok["reused"] is True and json.dumps(rth_200_ok)
    with pytest.raises(ValueError, match="not found"):
        bridge.resolve_or_stage_symbol_alert(
            pm_row["alert_id"],
            staged_path=reuse14_s,
            watchlist_path=reuse14_wl,
            now_utc=reuse14_now,
        )
    with pytest.raises(ValueError, match="not found"):
        bridge.resolve_or_stage_symbol_alert(
            rth_200["alert_id"],
            staged_path=reuse14_s,
            watchlist_path=reuse14_wl,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            now_utc=reuse14_now,
        )

    d11_pin = bridge._validate_decision11_staged_preset(
        {
            "paper_route": "ALPACA_PAPER_200",
            "payload": {
                **{k: v for k, v in real_alert.items() if k != "venue_profile"},
                "venue": "ALPACA",
            },
        }
    )
    assert d11_pin["venue_profile"] == "ALPACA_PAPER_200"

    # P1-15: Strict affirmative borrow rejects missing/incomplete watchlist evidence; non-live
    # watchlist entries require strict booleans + fresh timestamps when present.
    wl_incomplete = tmp_path / "r5f_wl_incomplete.json"
    wl_incomplete.write_text(json.dumps({"entries": [{"symbol": "NVDA"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="borrow gate"):
        bridge.stage_tv_alert_preset(
            {**real_alert, "side": "SELL", "trigger_price": 140.0, "stop_price": 141.4},
            staged_path=tmp_path / "r5f_sell_nobl.json",
            watchlist_path=tmp_path / "missing_wl.json",
            require_affirmative_borrow=True,
        )
    with pytest.raises(ValueError, match="borrow gate"):
        bridge.stage_tv_alert_preset(
            {**real_alert, "side": "SELL", "trigger_price": 140.0, "stop_price": 141.4},
            staged_path=tmp_path / "r5f_sell_incomplete.json",
            watchlist_path=wl_incomplete,
        )
    with pytest.raises(ValueError, match="borrow gate"):
        mcp_srv._stage_minimal_order_preset(
            {"symbol": "NVDA", "side": "SELL", "session": "RTH", "trigger_price": "100.00"},
            staged_path=None,
            venue="IBKR",
            watchlist_path=str(tmp_path / "missing_wl.json"),
            require_affirmative_borrow=True,
        )
    with pytest.raises(ValueError, match="borrow gate"):
        mcp_srv._stage_minimal_order_preset(
            {"symbol": "NVDA", "side": "SELL", "session": "RTH", "trigger_price": "100.00"},
            staged_path=None,
            venue="IBKR",
            watchlist_path=str(wl_incomplete),
        )
    with pytest.raises(ValueError, match="borrow gate"):
        bridge._validate_decision11_staged_preset(
            {
                "paper_route": "IBKR_PAPER_4002",
                "payload": {
                    **real_alert,
                    "side": "SELL",
                    "trigger_price": 140.0,
                    "stop_price": 141.4,
                },
            },
            watchlist_manifest={"entries": []},
        )

    # P1-16: Order card rejects off-grid live_price, off-grid override & malformed string
    for bad_card in (
        {"symbol": "AAPL", "side": "BUY", "session": "RTH", "live_price": "101.00001"},
        {
            "symbol": "AAPL",
            "side": "BUY",
            "session": "RTH",
            "live_price": "100.00",
            "entry_limit_price": "100.001",
        },
        {"symbol": "AAPL", "side": "BUY", "session": "RTH", "live_price": "bad_price"},
    ):
        with pytest.raises(ValueError):
            tv_tickets._build_symbol_order_card(bad_card, card_kind="ACTIVE_STAGED", venue="IBKR")

    # P2-02..05: Extreme Decimal hash, 1e9 string == int, 0357054653, FIFO O_NONBLOCK
    h_ext = bridge._canonical_json_sha256({"x": Decimal("1e500000")})
    assert len(h_ext) == 64
    with pytest.raises(ValueError, match="overflow"):
        bridge._parse_strict_finite_decimal("1000000000", "stop_price")
    for alias_id in ("357054653.00", "0357054653", "watchlist:357054653.0"):
        with pytest.raises(ValueError, match="357054653"):
            tv_tickets._reject_legacy_tv_watchlist_id({"wid": alias_id}, context="r5_alias")
    fifo_p = tmp_path / "r5f_fifo"
    import os as _os_f

    _os_f.mkfifo(str(fifo_p))
    with pytest.raises(ValueError, match="Non-regular file"):
        bridge._read_regular_bytes_nofollow(fifo_p)

    # R7 regressions folded in-place (zero new pytest node IDs)
    # R7 P1-1: alert_id family blocks reactivating legacy ID after EXECUTED_ARCHIVED
    r7_ts = 1_797_606_000_000
    leg_row = {
        **prune_kept_rth,
        "ts_utc_ms": r7_ts,
        "trigger_price": 140.0,
        "stop_price": 138.25,
    }
    leg_digest = hashlib.sha256(
        f"NVDA:{r7_ts}:BUY:RTH:140.0:138.25:{leg_row['trailing_schedule']}".encode()
    ).hexdigest()[:16]
    norm_digest = hashlib.sha256(
        f"NVDA:{r7_ts}:BUY:RTH:140:138.25:{leg_row['trailing_schedule']}".encode()
    ).hexdigest()[:16]
    leg_row["alert_id"] = leg_digest
    norm_row = {**leg_row, "alert_id": norm_digest}
    assert leg_digest in bridge._preset_alert_id_family(norm_row)
    r7_db = tmp_path / "r7_exec_fam.duckdb"
    bridge.persist_tv_presets_duckdb(r7_db, [leg_row], status="EXECUTED_ARCHIVED")
    with pytest.raises(ValueError, match="EXECUTED_ARCHIVED"):
        bridge.persist_tv_presets_duckdb(r7_db, [norm_row], status="ACTIVE_STAGED")

    # R7 P1-7 & P1-8: extended entry-limit >2% stop cap & forged minimal entry_limit
    with pytest.raises(ValueError, match="entry_limit_price|exceeds"):
        bridge.validate_tv_alert_payload(
            {
                **real_alert,
                "session": "PRE_MARKET",
                "order_type": "STOP_LIMIT",
                "limit_collar_bps": 35.0,
                "trigger_price": 100.0,
                "stop_price": 98.0,
                "venue": "IBKR",
                "venue_profile": "IBKR_PAPER_4002",
                "data_source": "alpaca_sip",
            },
            venue="IBKR",
        )
    with pytest.raises(ValueError):
        bridge._validate_staged_price_stop_contract(
            {
                **valid_existing,
                "schema_version": None,
                "input_form": None,
                "trigger_price": 100.0,
                "stop_price": 50.0,
                "entry_limit_price": 51.001,
            },
            label="r7_p1_8",
            allow_entry_limit_base=True,
        )

    # R7 P1-9 & P1-15: mutated nested live_execution_enabled, prior-day RTH & cross-venue reuse
    bad_nested = json.loads(json.dumps(rth_200))
    bad_nested["session_order_presets"]["RTH"]["live_execution_enabled"] = True
    r7_s9 = tmp_path / "r7_p1_9.json"
    r7_s9.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "semi_auto_confirmed": False,
                "presets": [bad_nested],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not found"):
        bridge.resolve_or_stage_symbol_alert(
            bad_nested["alert_id"],
            staged_path=r7_s9,
            watchlist_path=reuse14_wl,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_200",
            now_utc=reuse14_now,
        )
    with pytest.raises(ValueError, match="not found"):
        bridge.resolve_or_stage_symbol_alert(
            rth_200["alert_id"],
            staged_path=reuse14_s,
            watchlist_path=reuse14_wl,
            venue="IBKR",
            side="SELL",
            now_utc=reuse14_now,
        )
    with pytest.raises(ValueError, match="not found"):
        bridge.resolve_or_stage_symbol_alert(
            rth_200["alert_id"],
            staged_path=reuse14_s,
            watchlist_path=reuse14_wl,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_200",
            now_utc=reuse14_now + dt.timedelta(hours=23),
        )
    # R9 P1-02/03/04/06/07/08/12/13/14/15/16/P2-01/P2-03 additional assertions
    from scripts import nautilus_mcp_server as r9_mcp

    # P1-02 trailing zero stop 98.00/98.10 variants recognized against 98.0/98.1
    _, leg_9800 = bridge._legacy_and_canonical_alert_ids_v1(
        symbol="NVDA",
        ts_utc_ms=reuse14_now_ms,
        side="BUY",
        session="RTH",
        trigger_price=100.0,
        stop_price=98.0,
        trailing_schedule="baseline",
    )
    assert (
        hashlib.sha256(f"NVDA:{reuse14_now_ms}:BUY:RTH:100.00:98.00:baseline".encode()).hexdigest()[
            :16
        ]
        in leg_9800
    )
    _, leg_9810 = bridge._legacy_and_canonical_alert_ids_v1(
        symbol="NVDA",
        ts_utc_ms=reuse14_now_ms,
        side="BUY",
        session="RTH",
        trigger_price=100.0,
        stop_price=98.1,
        trailing_schedule="baseline",
    )
    assert (
        hashlib.sha256(f"NVDA:{reuse14_now_ms}:BUY:RTH:100.00:98.10:baseline".encode()).hexdigest()[
            :16
        ]
        in leg_9810
    )
    # P1-07 writable stage_tv_alert_preset refuses require_affirmative_borrow=False
    with pytest.raises(ValueError, match="require_affirmative_borrow"):
        bridge.stage_tv_alert_preset(
            real_alert,
            staged_path=reuse14_s,
            watchlist_path=reuse14_wl,
            require_affirmative_borrow=False,
        )
    with pytest.raises(ValueError, match="require_affirmative_borrow"):
        r9_mcp._stage_minimal_order_preset(
            {"symbol": "AAPL", "side": "BUY", "session": "RTH"},
            staged_path=str(reuse14_s),
            venue="IBKR",
            watchlist_path=str(reuse14_wl),
            require_affirmative_borrow=False,
        )
    # P1-08 duplicate normalized symbol & string ssr_state_corrupt / ssr_active
    dup_wl = {
        "ssr_state_corrupt": "true",
        "entries": [
            {
                "symbol": "NVDA",
                "shortable": True,
                "easy_to_borrow": True,
                "borrow_source": "ibkr_paper_4002",
                "borrow_as_of_utc": reuse14_now.isoformat(),
            },
            {"symbol": "nvda", "shortable": False, "ssr_active": True},
        ],
    }
    with pytest.raises(ValueError):
        bridge._check_manifest_ssr_not_active_or_corrupt(
            "NVDA", dup_wl, dup_wl["entries"][0], now_ms=reuse14_now_ms
        )
    dup_wl_entry = bridge._lookup_watchlist_entry({"entries": dup_wl["entries"]}, "NVDA")
    assert dup_wl_entry is not None and dup_wl_entry["shortable"] is False
    from tier0_sota.live.paper_farm import is_row_ssr_active as _r9_is_row_ssr_active

    assert _r9_is_row_ssr_active({"ssr_active": "true"}, symbol="NVDA", now_utc=reuse14_now) is True
    # P1-12 IBKR RTH rejects 140.00/140.07/137.20 (>2% executable limit)
    with pytest.raises(ValueError, match="risk cap"):
        bridge.validate_rth_oto_stop_feasibility(
            venue="IBKR",
            session="RTH",
            route_side="LONG",
            ref_price=Decimal("140.00"),
            entry_limit_price=Decimal("140.07"),
            stop_price=Decimal("137.20"),
        )
    # P1-13 order card rejects BUY ref=100 entry=98 stop=99 & stop_limit=50
    with pytest.raises(ValueError, match="causal"):
        tv_tickets._build_symbol_order_card(
            {
                "symbol": "AAPL",
                "side": "BUY",
                "session": "RTH",
                "live_price": "100.00",
                "stop_now": "99.00",
                "entry_limit_price": "98.00",
            },
            card_kind="ACTIVE_STAGED",
            venue="IBKR",
            ts_utc=reuse14_now,
        )
    with pytest.raises(ValueError, match="collar"):
        tv_tickets._build_symbol_order_card(
            {
                "symbol": "AAPL",
                "side": "BUY",
                "session": "RTH",
                "live_price": "100.00",
                "stop_now": "99.00",
                "stop_limit_price": "50.00",
            },
            card_kind="ACTIVE_STAGED",
            venue="IBKR",
            ts_utc=reuse14_now,
        )
    # P1-15 cross-session 08:02 ET labeled RTH at 10:02 ET refused
    assert (
        bridge._is_same_session_instance(
            dt.datetime(2026, 12, 18, 13, 2, 0, tzinfo=dt.UTC),
            dt.datetime(2026, 12, 18, 15, 2, 0, tzinfo=dt.UTC),
            "RTH",
        )
        is False
    )
    # P1-16 single valid mover no longer masks causal future bar violation
    with pytest.raises(ValueError, match="Causal violation"):
        tv_tickets._check_movers_bars_causal(
            {
                "entries": [
                    {"symbol": "A", "bar_close_utc": "2026-12-18T15:00:00Z"},
                    {"symbol": "B", "bar_close_utc": "2026-12-18T15:05:00Z"},
                ]
            },
            dt.datetime(2026, 12, 18, 15, 0, 0, tzinfo=dt.UTC),
        )
    # P1-03 / P1-04 / P1-06 / P1-14 / P2-01 additional R9 assertions
    # P1-14: inactive OVERNIGHT/active RTH/broker nested safety locks rejected
    bad_nest_rows = [
        {
            **rth_200,
            "session_order_presets": {
                **rth_200["session_order_presets"],
                "OVERNIGHT": {
                    **rth_200["session_order_presets"]["OVERNIGHT"],
                    "live_execution_enabled": True,
                    "qty": 99,
                },
            },
        },
        {
            **rth_200,
            "session_order_presets": {
                **rth_200["session_order_presets"],
                "RTH": {
                    **rth_200["session_order_presets"]["RTH"],
                    "qty": 100,
                    "order_eligible": True,
                },
            },
        },
        {
            **rth_200,
            "broker_entry_order": {**rth_200["broker_entry_order"], "live_execution_enabled": True},
        },
    ]
    for bn in bad_nest_rows:
        with pytest.raises(ValueError, match="lock"):
            bridge._validate_existing_staged_preset_row(bn)
    # P1-04: unsafe/symlink audit DB fails closed on reuse
    sym_dir = tmp_path / "r9_bad_audit"
    sym_dir.mkdir()
    sym_s = sym_dir / "staged_tv_presets.json"
    sym_s.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "semi_auto_confirmed": False,
                "presets": [rth_200],
            }
        ),
        encoding="utf-8",
    )
    (sym_dir / "tv_half_auto_audit.duckdb").symlink_to(tmp_path / "missing_target.duckdb")
    with pytest.raises(ValueError, match="symlink"):
        bridge.resolve_or_stage_symbol_alert(
            rth_200["alert_id"], staged_path=sym_s, watchlist_path=reuse14_wl, now_utc=reuse14_now
        )
    # P1-03: family merge deduplicates legacy+canonical & prunes canonical by legacy alias
    leg_id_98 = hashlib.sha256(
        f"NVDA:{reuse14_now_ms}:BUY:RTH:100.00:98.00:baseline".encode()
    ).hexdigest()[:16]
    canon_v1_98 = bridge.validate_tv_alert_payload(
        {
            **real_alert,
            "symbol": "NVDA",
            "session": "RTH",
            "order_type": "STOP_MARKET",
            "limit_collar_bps": 0.0,
            "trigger_price": 100.0,
            "stop_price": 98.0,
            "venue": "IBKR",
            "venue_profile": "IBKR_PAPER_4002",
            "data_source": "alpaca_sip",
            "ts_utc_ms": reuse14_now_ms,
        },
        venue="IBKR",
        now_ms=reuse14_now_ms,
    )
    fam_dir = tmp_path / "r9_fam_merge"
    fam_dir.mkdir()
    fam_s = fam_dir / "staged_tv_presets.json"
    fam_s.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "semi_auto_confirmed": False,
                "presets": [{**canon_v1_98, "alert_id": leg_id_98}],
            }
        ),
        encoding="utf-8",
    )
    bridge.persist_staged_preset_record(fam_s, canon_v1_98, source="tv_bridge")
    fam_after = json.loads(fam_s.read_text(encoding="utf-8"))["presets"]
    assert [r["alert_id"] for r in fam_after] == [canon_v1_98["alert_id"]]
    # P1-06: empty recovery digest refuses stale JSON retention
    p6_dir = tmp_path / "r9_p106_nodig"
    p6_dir.mkdir()
    p6_s = p6_dir / "staged_tv_presets.json"
    p6_db = p6_dir / "tv_half_auto_audit.duckdb"
    stale_ibkr_row = bridge.validate_tv_alert_payload(
        {
            **real_alert,
            "symbol": "AMD",
            "session": "RTH",
            "order_type": "STOP_MARKET",
            "limit_collar_bps": 0.0,
            "venue": "IBKR",
            "venue_profile": "IBKR_PAPER_4002",
            "data_source": "alpaca_sip",
            "ts_utc_ms": reuse14_now_ms,
        },
        venue="IBKR",
        now_ms=reuse14_now_ms,
    )
    repl_alp_row = bridge.validate_tv_alert_payload(
        {
            **real_alert,
            "symbol": "AMD",
            "session": "RTH",
            "order_type": "STOP_MARKET",
            "limit_collar_bps": 0.0,
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "data_source": "alpaca_sip",
            "ts_utc_ms": reuse14_now_ms,
        },
        venue="ALPACA",
        now_ms=reuse14_now_ms,
    )
    repl_alp_row["alert_id"] = stale_ibkr_row["alert_id"]
    p6_s.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "semi_auto_confirmed": False,
                "presets": [stale_ibkr_row],
            }
        ),
        encoding="utf-8",
    )
    bridge.persist_tv_presets_duckdb(
        p6_db,
        [stale_ibkr_row],
        source="tv_bridge",
        pending_publication_alert_ids=[stale_ibkr_row["alert_id"]],
    )
    import duckdb as _r9_duckdb

    with _r9_duckdb.connect(str(p6_db)) as conn:
        conn.execute(
            "UPDATE tv_staged_pending_publications SET content_sha256 = '' WHERE alert_id = ?",
            [stale_ibkr_row["alert_id"]],
        )
    with pytest.raises(ValueError, match="Pending publication digest mismatch"):
        bridge.persist_staged_preset_record(p6_s, repl_alp_row, source="tv_bridge")
    # P2-01: omitted ts_utc_ms minimal preset retry 1ms later matches pending content sha256
    m_p1 = r9_mcp._stage_minimal_order_preset(
        {"symbol": "AAPL", "side": "BUY", "session": "RTH"}, staged_path=None, venue="IBKR"
    )
    m_p2 = dict(
        m_p1, ts_utc_ms=int(m_p1["ts_utc_ms"]) + 1, staged_at_utc="2026-12-18T15:00:01+00:00"
    )
    assert bridge._preset_pending_content_sha256(m_p1) == bridge._preset_pending_content_sha256(
        m_p2
    )

    # R7 P1-10: Order card rejects 10% stop distance, PRE_MARKET 0 collar & off-grid lock/target
    for bad_c in (
        {
            "symbol": "AAPL",
            "side": "BUY",
            "session": "RTH",
            "live_price": "100.00",
            "stop_now": "90.00",
        },
        {
            "symbol": "AAPL",
            "side": "BUY",
            "session": "PRE_MARKET",
            "live_price": "100.00",
            "limit_collar_bps": "0",
        },
        {
            "symbol": "AAPL",
            "side": "BUY",
            "session": "RTH",
            "live_price": "100.00",
            "stop_now": "99.00",
            "lock_at_1r": "101.011",
        },
        {
            "symbol": "AAPL",
            "side": "BUY",
            "session": "RTH",
            "live_price": "100.00",
            "stop_now": "99.00",
            "target_1r": "103.011",
        },
    ):
        with pytest.raises(ValueError):
            tv_tickets._build_symbol_order_card(bad_c, card_kind="ACTIVE_STAGED", venue="IBKR")

    # R7 P1-11: SSR null manifest fails closed even with fresh borrow
    wl_ssr_null = {
        "ssr_active_symbols": None,
        "entries": [
            {
                "symbol": "NVDA",
                "shortable": True,
                "easy_to_borrow": True,
                "borrow_source": "alpaca_paper_asset",
                "borrow_as_of_utc": dt.datetime(2026, 12, 18, 15, 0, 0, tzinfo=dt.UTC).isoformat(),
            }
        ],
    }
    with pytest.raises(ValueError, match="SSR"):
        bridge._check_non_live_short_borrow(
            "NVDA",
            venue="ALPACA",
            wl_entry=wl_ssr_null["entries"][0],
            now_ms=int(dt.datetime(2026, 12, 18, 15, 0, 5, tzinfo=dt.UTC).timestamp() * 1000),
            require_affirmative_borrow=True,
            watchlist_manifest=wl_ssr_null,
        )

    # Same-millisecond microsecond skew passes while >=1ms future borrow fails closed.
    same_ms_base = dt.datetime(2026, 12, 18, 15, 0, 5, 900_000, tzinfo=dt.UTC)
    same_ms_obs = dt.datetime(2026, 12, 18, 15, 0, 5, 900_900, tzinfo=dt.UTC)
    same_ms_now = int(same_ms_base.timestamp() * 1000)
    bridge._parse_borrow_observation_utc(same_ms_obs.isoformat(), now_ms=same_ms_now)
    with pytest.raises(ValueError, match="future"):
        bridge._parse_borrow_observation_utc(
            (same_ms_obs + dt.timedelta(milliseconds=1)).isoformat(),
            now_ms=same_ms_now,
        )

    # R7 P1-12: over-2% ALPACA RTH BUY refused independently of staged_path
    with pytest.raises(ValueError):
        bridge._validate_decision11_staged_preset(
            {
                "paper_route": "ALPACA_PAPER_1000",
                "payload": {
                    **real_alert,
                    "session": "RTH",
                    "order_type": "STOP_MARKET",
                    "limit_collar_bps": 0.0,
                    "venue": "ALPACA",
                    "venue_profile": "ALPACA_PAPER_1000",
                    "trigger_price": 125.0,
                    "stop_price": 122.5,
                },
            }
        )

    # R7 P2-1 & P2-5: mixed-case alert_id normalization & zero docstring occurrences of legacy ID
    mix_a = {**prune_kept_rth, "alert_id": prune_kept_rth["alert_id"].upper()}
    mix_db = tmp_path / "r7_mix.duckdb"
    bridge.persist_tv_presets_duckdb(mix_db, [mix_a], status="ACTIVE_STAGED")
    assert prune_kept_rth["alert_id"].lower() in bridge._load_audit_staged_state_full(mix_db)[0]
    t_tree = ast.parse(
        (REPO_ROOT / "src" / "tier0_sota" / "tv" / "tickets.py").read_text(encoding="utf-8")
    )
    doc_hits = [
        ast.get_docstring(n)
        for n in ast.walk(t_tree)
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and "357054653" in (ast.get_docstring(n) or "")
    ]
    assert doc_hits == []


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
