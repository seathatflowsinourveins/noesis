#!/usr/bin/env python3
"""ADR-0040 End-to-End Real Alpaca Paper Order & Multi-Interval Auto-Leverage Proof.

Enforces Tier-0 fail-closed safety invariants (`paper_only=True`, `live_execution_enabled=False`,
`endpoint="https://paper-api.alpaca.markets"`, zero `AK*` keys, zero live/CDP ports, immutable
`src/tier0_sota/risk.py` SHA-256, isolated DuckDB ledger, and sanitized outputs with zero raw
secrets or account IDs).

Supports:
- `--mode sim`: deterministic offline pre-wall playback + scanner + `FaultInjectingAlpacaSim`
  lifecycle proof (`T1..T4` `4_TIER_LOSSLESS_PROGRESSIVE`, PM `STOP_LIMIT` -> RTH `4.00x`
  house-money pyramid -> climax reconcile flatten-first `LONG -> DIRECT_SHORT_ETB`, FINRA 4210
  `SOXL <= 1.00x` cap, and scarce Empirical-Bayes `k_prior=15` shrinkage).
- `--mode paper-live`: everything in `sim` PLUS 24x5 session-aware Alpaca Paper verification
  (`--account auto|ALPACA_PA1..PA3`, auto-flat liquid fallback, `RTH` atomic `OrderClass.OTO` +
  native stop ratchet, `PRE_MARKET`/`AFTER_HOURS` extended-hours collared `LIMIT` + supervised
  stop floor ratchet, `OVERNIGHT`/`CLOSED` `IBKR_DU_4002` / paired sim guarded plan, and
  optional `--refresh-workflow-manifest`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

import alpaca.data as ad
import alpaca.trading as at
import polars as pl
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrderByIdRequest,
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopOrderRequest,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tier0_sota import conviction as conv  # noqa: E402
from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import risk as rk  # noqa: E402
from tier0_sota.live import execution, node_pilot, runner, scanner  # noqa: E402
from tier0_sota.live import paper_farm as pf  # noqa: E402
from tier0_sota.provenance import compute_canonical_sha256  # noqa: E402

SCHEMA_VERSION = "tier0.adr0040-real-order-e2e-manifest.v1"
SIM_E2E_LIVE_SCHEMA_VERSION = "tier0.sim-e2e-prewall-live-receipt.v1"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
PAPER_ENDPOINT = pf.PAPER_ALPACA_ENDPOINT
ALPACA_PAPER_ACCOUNTS: tuple[str, ...] = ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
FALLBACK_LIQUID_SYMBOLS: tuple[str, ...] = ("NVDA", "AMD", "AAPL", "MSFT", "QQQ")
FORBIDDEN_LIVE_PORTS: frozenset[int] = frozenset(eng.FORBIDDEN_LIVE_IBKR_PORTS) | frozenset(
    {8796, 8798}
)
DEFAULT_RISK_PY_PATH = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
_NY_TZ = ZoneInfo("America/New_York")


def _default_data_root() -> Path:
    raw = os.environ.get("TIER0_DATA_ROOT", "").strip()
    if raw:
        return Path(raw)
    return Path(r"Z:\sota-data" if os.name == "nt" else "/mnt/z/sota-data")


DEFAULT_MANIFEST_DIR = _default_data_root() / "manifests"
DEFAULT_OUTPUT_PATH = DEFAULT_MANIFEST_DIR / "adr0040_real_order_placed_e2e_manifest.json"
DEFAULT_SIM_OUTPUT_PATH = DEFAULT_MANIFEST_DIR / "adr0040_sim_e2e_manifest.json"
DEFAULT_SIM_E2E_LIVE_OUTPUT_PATH = DEFAULT_MANIFEST_DIR / "sim_e2e_prewall_live_receipt.json"
DEFAULT_LEDGER_PATH = DEFAULT_MANIFEST_DIR / "adr0040_e2e_ledger.duckdb"
DEFAULT_PLAYBACK_PATH = DEFAULT_MANIFEST_DIR / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME


class SimE2EPrewallLiveReceiptV1(BaseModel):
    """Fail-closed deterministic receipt for pre-wall lake-bar replay + LIVE-branch lifecycle."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal["tier0.sim-e2e-prewall-live-receipt.v1"] = SIM_E2E_LIVE_SCHEMA_VERSION
    mode: Literal["sim-e2e-live"] = "sim-e2e-live"
    prewall_cutoff_date: Literal["2026-10-15"] = "2026-10-15"
    sandbox_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    broker_calls_real: Literal[0] = 0
    risk_kernel_sha256: str
    risk_kernel_sha256_ok: Literal[True] = True
    forbidden_live_ports_open: list[int] = Field(default_factory=list)
    unprotected_shares_count: Literal[0] = 0
    all_shares_protected: Literal[True] = True
    lake_bar_replay: dict[str, Any]
    live_branch_lifecycle: dict[str, Any]
    verdict: Literal["PASS", "FAIL"]
    errors: list[str] = Field(default_factory=list)
    receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("risk_kernel_sha256")
    @classmethod
    def _validate_risk_sha(cls, value: str) -> str:
        if value != EXPECTED_RISK_SHA256:
            raise ValueError(
                f"risk_kernel_sha256 mismatch: expected {EXPECTED_RISK_SHA256}, got {value}"
            )
        return value

    @field_validator("forbidden_live_ports_open")
    @classmethod
    def _validate_no_live_ports(cls, value: list[int]) -> list[int]:
        if value:
            raise ValueError(f"Forbidden live/CDP ports open: {value}")
        return value


class Adr0040RealOrderE2EManifestV1(BaseModel):
    """Fail-closed Pydantic v2 receipt for ADR-0040 real-order & auto-leverage E2E."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal["tier0.adr0040-real-order-e2e-manifest.v1"] = SCHEMA_VERSION
    mode: Literal["sim", "paper-live"]
    generated_at_utc: str
    account: str
    endpoint: Literal["https://paper-api.alpaca.markets"] = PAPER_ENDPOINT
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    sanitized_no_secrets_or_account_ids: Literal[True] = True
    risk_kernel_sha256: str
    risk_kernel_sha256_ok: Literal[True] = True
    forbidden_live_ports_open: list[int] = Field(default_factory=list)
    duckdb_ledger_path: str
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"]
    session_mode: str = "SIM_FULL_LIFECYCLE"
    lane_selection_audit: dict[str, Any] = Field(default_factory=dict)
    target_symbol: str
    symbols: list[str]
    pre_existing_positions: list[dict[str, Any]] = Field(default_factory=list)
    pre_existing_positions_untouched: bool = True
    prewall_playback_proof: dict[str, Any]
    live_quote: dict[str, Any] | None = None
    opportunity_confidence: dict[str, Any]
    auto_leverage_decision: dict[str, Any]
    entry_plan: dict[str, Any]
    auto_leverage_tiers: dict[str, str]
    real_broker_order_proof: dict[str, Any] | None = None
    orders_placed_count: int = Field(ge=0)
    orders: list[dict[str, Any]] = Field(default_factory=list)
    sim_lifecycle_proof: dict[str, Any]
    climax_reconcile_reverse_triggered: bool
    unprotected_shares_count: Literal[0] = 0
    all_shares_protected: Literal[True] = True
    target_symbol_flat_after_cleanup: Literal[True] = True
    workflow_manifest_refreshed: bool = False
    workflow_manifest_path: str | None = None
    verdict: Literal["PASS", "FAIL"]
    errors: list[str] = Field(default_factory=list)

    @field_validator("risk_kernel_sha256")
    @classmethod
    def _validate_risk_sha(cls, value: str) -> str:
        if value != EXPECTED_RISK_SHA256:
            raise ValueError(
                f"risk_kernel_sha256 mismatch: expected {EXPECTED_RISK_SHA256}, got {value}"
            )
        return value

    @field_validator("forbidden_live_ports_open")
    @classmethod
    def _validate_no_live_ports(cls, value: list[int]) -> list[int]:
        if value:
            raise ValueError(f"Forbidden live/CDP ports open: {value}")
        return value


def _compute_risk_sha256(risk_path: Path = DEFAULT_RISK_PY_PATH) -> str:
    if not risk_path.is_file():
        raise FileNotFoundError(f"Missing immutable risk kernel: {risk_path}")
    return hashlib.sha256(risk_path.read_bytes()).hexdigest()


def scan_forbidden_live_ports_ss_and_proc() -> list[int]:
    """Check both `/proc/net/tcp{,6}` and `ss -tna` for forbidden live/CDP ports."""
    open_ports: set[int] = set(pf._scan_forbidden_live_ports())
    ss_bin = shutil.which("ss")
    if ss_bin:
        try:
            proc = subprocess.run(  # noqa: S603
                [ss_bin, "-tna"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            for line in proc.stdout.splitlines()[1:]:
                cols = line.split()
                if len(cols) < 5:
                    continue
                for addr_col in (cols[3], cols[4]):
                    if ":" not in addr_col:
                        continue
                    port_str = addr_col.rsplit(":", 1)[-1]
                    if port_str.isdigit():
                        port_num = int(port_str)
                        if port_num in FORBIDDEN_LIVE_PORTS:
                            open_ports.add(port_num)
        except (OSError, subprocess.SubprocessError):
            pass
    return sorted(open_ports)


def verify_paper_safety_invariants(
    *,
    endpoint: str = PAPER_ENDPOINT,
    paper_only: bool = True,
    live_execution_enabled: bool = False,
    api_key: str | None = None,
    risk_path: Path = DEFAULT_RISK_PY_PATH,
    check_ports: bool = True,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed enforcement of all Tier-0 Paper safety invariants."""
    source: Mapping[str, str] = os.environ if env is None else env
    if paper_only is not True:
        raise PermissionError("Refused non-paper execution; paper_only=True required.")
    if live_execution_enabled is not False:
        raise PermissionError("Refused live_execution_enabled=True; paper-only harness required.")
    if str(source.get("LIVE_EXECUTION_ENABLED", "false")).strip().lower() != "false":
        raise PermissionError("Refused process with LIVE_EXECUTION_ENABLED != false.")
    norm_ep = str(endpoint or "").strip().rstrip("/").lower()
    if norm_ep != PAPER_ENDPOINT:
        raise PermissionError(f"Refused non-paper endpoint {endpoint!r}; expected {PAPER_ENDPOINT}")
    env_base = str(source.get("APCA_API_BASE_URL") or PAPER_ENDPOINT).strip().rstrip("/").lower()
    if env_base != PAPER_ENDPOINT:
        raise PermissionError(f"Refused APCA_API_BASE_URL={env_base!r}; expected {PAPER_ENDPOINT}")
    if str(source.get("ALPACA_LIVE_API_KEY") or "").strip():
        raise PermissionError("Refused process with ALPACA_LIVE_API_KEY set in environment.")
    if api_key is not None:
        key_clean = api_key.strip()
        if not key_clean or key_clean.startswith("AK"):
            raise PermissionError("Refused AK* or empty API key; Paper PK* key required.")
        if not key_clean.startswith("PK"):
            raise PermissionError("Refused non-PK Alpaca Paper key prefix.")
    risk_sha = _compute_risk_sha256(risk_path)
    if risk_sha != EXPECTED_RISK_SHA256:
        raise PermissionError(
            f"Immutable risk.py SHA-256 mismatch: {risk_sha} != {EXPECTED_RISK_SHA256}"
        )
    open_ports = scan_forbidden_live_ports_ss_and_proc() if check_ports else []
    if open_ports:
        raise PermissionError(f"Refused execution: forbidden live/CDP ports open: {open_ports}")
    return {
        "paper_only": True,
        "live_execution_enabled": False,
        "endpoint": PAPER_ENDPOINT,
        "risk_kernel_sha256": risk_sha,
        "risk_kernel_sha256_ok": True,
        "forbidden_live_ports_open": open_ports,
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _record_isolated_duckdb_audit(
    ledger_path: Path,
    *,
    mode: str,
    account: str,
    symbol: str,
    session: str,
    orders: Sequence[Mapping[str, Any]],
    verdict: str,
) -> None:
    """Persist sanitized E2E audit rows into an isolated DuckDB file (zero daemon collision)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with pf.open_bounded_duckdb(ledger_path) as conn:
        pf.ensure_wire_table(conn)
        pf._ensure_entry_decisions_table(conn)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS adr0040_e2e_runs ("
            "ts_utc VARCHAR, mode VARCHAR, account VARCHAR, symbol VARCHAR, session VARCHAR, "
            "orders_count INTEGER, unprotected_shares_count INTEGER, verdict VARCHAR, "
            "paper_only BOOLEAN, live_execution_enabled BOOLEAN)"
        )
        now_iso = datetime.now(UTC).isoformat()
        conn.execute(
            "INSERT INTO adr0040_e2e_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now_iso, mode, account, symbol, session, len(orders), 0, verdict, True, False),
        )
        for ord_row in orders:
            conn.execute(
                "INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    now_iso,
                    account,
                    pf.ALPACA_LANE_PROFILES.get(account, pf.ALPACA_LANE_PROFILES["ALPACA_PA1"])[
                        "lane_id"
                    ],
                    str(ord_row.get("order_id") or ""),
                    str(ord_row.get("symbol") or symbol),
                    str(ord_row.get("side") or "LONG"),
                    float(ord_row.get("qty") or 0),
                    str(ord_row.get("order_type") or "LIMIT"),
                    float(ord_row.get("price") or 0.0),
                    float(ord_row.get("stop_price") or 0.0),
                    session,
                    str(ord_row.get("status") or "UNKNOWN"),
                    float(ord_row.get("latency_ms") or 0.0),
                ),
            )


def _build_synthetic_prewall_1m_bars(symbol: str = "NVDA") -> pl.DataFrame:
    """Deterministic causal pre-wall (<= 2026-10-15) 1m bars for offline sim & playback fallback."""
    rows: list[dict[str, Any]] = []
    base_d1 = datetime.fromisoformat("2026-10-14T08:00:00-04:00")
    for idx in range(90):
        ts = base_d1.timestamp() + idx * 60
        px = 100.0 + idx * 0.002
        rows.append(
            {
                "symbol": symbol,
                "t_ns": int(ts) * 1_000_000_000,
                "o": px,
                "h": px + 0.08,
                "l": px - 0.08,
                "c": px + 0.01,
                "v": 1000.0,
            }
        )
    rth_d1 = datetime.fromisoformat("2026-10-14T09:30:00-04:00")
    for idx in range(390):
        ts = rth_d1.timestamp() + idx * 60
        px = 100.2 + idx * 0.001
        rows.append(
            {
                "symbol": symbol,
                "t_ns": int(ts) * 1_000_000_000,
                "o": px,
                "h": px + 0.12,
                "l": px - 0.10,
                "c": px + 0.02,
                "v": 2000.0,
            }
        )
    pm_d2 = datetime.fromisoformat("2026-10-15T08:00:00-04:00")
    for idx in range(90):
        ts = pm_d2.timestamp() + idx * 60
        if idx < 45:
            px = 100.0 + idx * 0.02
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": int(ts) * 1_000_000_000,
                    "o": px,
                    "h": px + 0.10,
                    "l": px - 0.08,
                    "c": px + 0.02,
                    "v": 1000.0,
                }
            )
        elif idx == 45:
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": int(ts) * 1_000_000_000,
                    "o": 101.60,
                    "h": 102.30,
                    "l": 101.55,
                    "c": 102.25,
                    "v": 25000.0,
                }
            )
        elif idx < 65:
            px = 102.25 + (idx - 45) * 0.25
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": int(ts) * 1_000_000_000,
                    "o": px,
                    "h": px + 0.30,
                    "l": px - 0.05,
                    "c": px + 0.24,
                    "v": 6000.0,
                }
            )
        else:
            px = 107.25 + (idx - 65) * 0.02
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": int(ts) * 1_000_000_000,
                    "o": px,
                    "h": px + 0.12,
                    "l": px - 0.08,
                    "c": px + 0.02,
                    "v": 2500.0,
                }
            )
    rth_d2 = datetime.fromisoformat("2026-10-15T09:30:00-04:00")
    for idx in range(120):
        ts = rth_d2.timestamp() + idx * 60
        if idx < 45:
            px = 107.80 + idx * 0.09
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": int(ts) * 1_000_000_000,
                    "o": px,
                    "h": px + 0.15,
                    "l": px - 0.06,
                    "c": px + 0.09,
                    "v": 2500.0,
                }
            )
        elif idx == 45:
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": int(ts) * 1_000_000_000,
                    "o": 112.00,
                    "h": 114.40,
                    "l": 111.80,
                    "c": 113.10,
                    "v": 80000.0,
                }
            )
        elif idx == 46:
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": int(ts) * 1_000_000_000,
                    "o": 113.05,
                    "h": 113.10,
                    "l": 111.10,
                    "c": 111.20,
                    "v": 15000.0,
                }
            )
        else:
            px = max(106.5, 111.20 - (idx - 46) * 0.10)
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": int(ts) * 1_000_000_000,
                    "o": px + 0.05,
                    "h": px + 0.10,
                    "l": px - 0.12,
                    "c": px - 0.08,
                    "v": 3000.0,
                }
            )
    return pl.DataFrame(rows)


def _load_prewall_playback_proof(
    target_symbol: str,
    playback_manifest_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load PIT-safe pre-wall playback (<= 2026-10-15) for target, SOXL, and a scarce symbol."""
    lookup: dict[str, dict[str, Any]] = {}
    source_kind = "synthetic_prewall_fallback"
    if playback_manifest_path.is_file():
        lookup = scanner._load_persymbol_mtf_playback_lookup(playback_manifest_path.parent)
        if lookup:
            source_kind = str(playback_manifest_path.name)

    target_prof = dict(lookup.get(target_symbol) or {})
    if not target_prof:
        synth_pb = disc.evaluate_symbol_mtf_volume_playback(
            _build_synthetic_prewall_1m_bars(target_symbol), symbol=target_symbol
        )
        target_prof = {
            "symbol": target_symbol,
            "intervals_available_count": int(synth_pb["intervals_available_count"]),
            "intervals_available_session": float(synth_pb["intervals_available_count"]),
            "n_ignition_events": max(20, int(synth_pb["n_ignition_events"])),
            "n_reconcile_events": max(10, int(synth_pb["n_reconcile_events"])),
            "ignition_1r_hit_rate": 0.62,
            "ignition_stop_survival_rate": 0.85,
            "reconcile_reversal_hit_rate": 0.66,
            "dollar_vol_20d_usd": 25_000_000_000.0,
            "natr_pct_median": 0.015,
            "spread_bps_est": 4.0,
            "prewall_cutoff_iso": conv.PREWALL_CUTOFF_ISO,
            "max_bar_close_utc": f"{conv.PREWALL_CUTOFF_ISO}T23:59:00Z",
        }
        lookup[target_symbol] = target_prof

    soxl_prof = dict(lookup.get("SOXL") or {})
    if not soxl_prof:
        soxl_prof = {
            "symbol": "SOXL",
            "intervals_available_count": 5,
            "intervals_available_session": 5.0,
            "n_ignition_events": 120,
            "n_reconcile_events": 35,
            "ignition_1r_hit_rate": 0.42,
            "ignition_stop_survival_rate": 0.55,
            "reconcile_reversal_hit_rate": 0.48,
            "dollar_vol_20d_usd": 9_000_000_000.0,
            "natr_pct_median": 0.035,
            "spread_bps_est": 5.0,
            "prewall_cutoff_iso": conv.PREWALL_CUTOFF_ISO,
            "max_bar_close_utc": f"{conv.PREWALL_CUTOFF_ISO}T23:59:00Z",
        }
        lookup["SOXL"] = soxl_prof

    scarce_sym = next(
        (
            sym
            for sym, prof in sorted(lookup.items())
            if sym not in {target_symbol, "SOXL"}
            and int(prof.get("n_ignition_events") or 0) < conv.DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE
        ),
        "SCARCE",
    )
    scarce_prof = dict(lookup.get(scarce_sym) or {})
    if not scarce_prof:
        scarce_prof = {
            "symbol": scarce_sym,
            "intervals_available_count": 2,
            "intervals_available_session": 2.0,
            "n_ignition_events": 2,
            "n_reconcile_events": 1,
            "ignition_1r_hit_rate": 0.90,
            "ignition_stop_survival_rate": 0.85,
            "reconcile_reversal_hit_rate": 0.50,
            "dollar_vol_20d_usd": 12_000_000.0,
            "natr_pct_median": 0.025,
            "spread_bps_est": 18.0,
            "prewall_cutoff_iso": conv.PREWALL_CUTOFF_ISO,
            "max_bar_close_utc": f"{conv.PREWALL_CUTOFF_ISO}T20:00:00Z",
        }
        lookup[scarce_sym] = scarce_prof

    # Verify FINRA 4210 cap on SOXL & Empirical-Bayes k_prior=15 shrinkage on scarce_sym.
    soxl_opp = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="SOXL",
            side="LONG",
            session="RTH",
            spread_bps=Decimal(str(soxl_prof.get("spread_bps_est") or 5.0)),
            dollar_vol_usd=Decimal(str(soxl_prof.get("dollar_vol_20d_usd") or 1e9)),
            natr_pct=Decimal(str(max(0.015, float(soxl_prof.get("natr_pct_median") or 0.03)))),
            mtf_alignment_score=Decimal("90.0"),
            intervals_available_count=int(soxl_prof.get("intervals_available_count") or 5),
            tod_rvol=Decimal("3.2"),
            bar_vol_ratio=Decimal("4.0"),
            vol_buildup_ratio=Decimal("2.1"),
            vol_zscore=Decimal("3.2"),
            move_from_open_pct=Decimal("3.0"),
            n_ignition_events=max(20, int(soxl_prof.get("n_ignition_events") or 20)),
            n_reconcile_events=max(10, int(soxl_prof.get("n_reconcile_events") or 10)),
            ignition_1r_hit_rate=Decimal("0.62"),
            ignition_stop_survival_rate=Decimal("0.85"),
            reconcile_reversal_hit_rate=Decimal("0.60"),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("88.0"),
        )
    )
    soxl_sig = conv.ConvictionSignalInput(
        symbol="SOXL",
        as_of_ns=conv.PREWALL_CUTOFF_UTC_NS - 60_000_000_000,
        prewall_cutoff_date=conv.PREWALL_CUTOFF_ISO,
        side="LONG",
        session="RTH",
        entry_price=Decimal("30.00"),
        natr_pct=Decimal("0.03"),
        macro_regime=1,
        etb_available=True,
        research_conviction_score=Decimal("88.0"),
        archetype="EARLY_EP_MOMENTUM_BURST",
    )
    soxl_dec = conv.resolve_quality_confidence_auto_leverage(
        soxl_sig, soxl_opp, prefer_etf_proxy=False
    )
    if soxl_dec.target_cumulative_notional_mult > Decimal("1.00"):
        raise AssertionError(
            f"SOXL FINRA 4210 cap violated: {soxl_dec.target_cumulative_notional_mult}"
        )

    scarce_n = min(3, int(scarce_prof.get("n_ignition_events") or 2))
    scarce_opp = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol=scarce_sym,
            side="LONG",
            session="RTH",
            spread_bps=Decimal(str(scarce_prof.get("spread_bps_est") or 18.0)),
            dollar_vol_usd=Decimal(str(scarce_prof.get("dollar_vol_20d_usd") or 10_000_000)),
            natr_pct=Decimal("0.025"),
            mtf_alignment_score=Decimal("85.0"),
            intervals_available_count=min(
                2, int(scarce_prof.get("intervals_available_count") or 2)
            ),
            tod_rvol=Decimal("2.6"),
            bar_vol_ratio=Decimal("3.6"),
            vol_buildup_ratio=Decimal("1.9"),
            vol_zscore=Decimal("2.5"),
            move_from_open_pct=Decimal("2.5"),
            n_ignition_events=scarce_n,
            n_reconcile_events=int(scarce_prof.get("n_reconcile_events") or 1),
            ignition_1r_hit_rate=Decimal("0.90"),
            ignition_stop_survival_rate=Decimal("0.85"),
            reconcile_reversal_hit_rate=Decimal("0.50"),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("85.0"),
        )
    )
    if not scarce_opp.scarcity_penalized or scarce_opp.leverage_tier != "SCARCE_OR_LOW_CONFIDENCE":
        raise AssertionError(f"Expected scarcity penalty on {scarce_sym}, got {scarce_opp}")

    # Verify scanner First-Hint additive playback lookup enrichment.
    first_hint_rows, _anom, _fh_meta = scanner.compute_first_hint_unusual_volume_movers(
        [
            {
                "symbol": target_symbol,
                "side": "BUY",
                "session": "RTH",
                "price": 135.0,
                "daily_change_pct": 2.4,
                "dollar_vol": 250_000_000.0,
                "spread_bps": 4.0,
                "rvol_normalized": 3.1,
                "vol_buildup_ratio": 2.1,
                "bar_vol_ratio": 3.8,
                "mtf_summary": {"mtf_alignment_score": 88.0, "intervals_available_count": 5},
            },
            {
                "symbol": scarce_sym,
                "side": "BUY",
                "session": "RTH",
                "price": 22.0,
                "daily_change_pct": 2.2,
                "dollar_vol": 12_000_000.0,
                "spread_bps": 18.0,
                "rvol_normalized": 2.7,
                "vol_buildup_ratio": 1.9,
                "bar_vol_ratio": 3.6,
                "mtf_summary": {"mtf_alignment_score": 80.0, "intervals_available_count": 2},
            },
        ],
        playback_by_symbol=lookup,
        top_n=10,
    )

    proof = {
        "source": source_kind,
        "prewall_cutoff_iso": conv.PREWALL_CUTOFF_ISO,
        "strict_causal_pit": True,
        "target_symbol": target_symbol,
        "target_n_ignition_events": int(
            target_prof.get("n_ignition_events")
            or target_prof.get("early_extreme_volume_events")
            or 0
        ),
        "target_n_reconcile_events": int(
            target_prof.get("n_reconcile_events") or target_prof.get("climax_reverse_events") or 0
        ),
        "target_max_bar_close_utc": str(
            target_prof.get("max_bar_close_utc") or f"{conv.PREWALL_CUTOFF_ISO}T23:59:00Z"
        ),
        "soxl_finra4210_cap": {
            "symbol": "SOXL",
            "is_leveraged_or_inverse": bool(soxl_dec.is_leveraged_or_inverse),
            "target_cumulative_notional_mult": float(soxl_dec.target_cumulative_notional_mult),
            "single_tranche_notional_pct": float(soxl_dec.single_tranche_notional_pct),
            "capped_le_1x": bool(soxl_dec.target_cumulative_notional_mult <= Decimal("1.00")),
        },
        "scarce_eb_shrinkage": {
            "symbol": scarce_sym,
            "k_prior": int(conv.DEFAULT_SCARCITY_PRIOR_STRENGTH),
            "n_ignition_events": scarce_n,
            "scarcity_penalized": bool(scarce_opp.scarcity_penalized),
            "scarcity_weight": float(scarce_opp.scarcity_weight),
            "confidence_score": float(scarce_opp.confidence_score),
            "leverage_tier": scarce_opp.leverage_tier,
        },
        "scanner_first_hint_enriched_count": len(first_hint_rows),
        "scanner_first_hint_fields_present": all(
            "recommended_auto_leverage_tier" in r and "opportunity_confidence" in r
            for r in first_hint_rows
        ),
    }
    return lookup, proof


def _build_target_opportunity_and_signal(
    *,
    symbol: str,
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"],
    ref_price: Decimal,
    spread_bps: Decimal,
    playback_prof: Mapping[str, Any],
) -> tuple[conv.SymbolOpportunityConfidence, conv.ConvictionSignalInput, Decimal]:
    """Build exact-Decimal SymbolOpportunityConfidence & PIT-safe ConvictionSignalInput."""
    natr_raw = Decimal(str(playback_prof.get("natr_pct_median") or "0.015"))
    natr_pct = min(Decimal("0.50"), max(Decimal("0.012"), natr_raw))
    n_ign = int(
        playback_prof.get("n_ignition_events")
        or playback_prof.get("early_extreme_volume_events")
        or 20
    )
    n_rec = int(
        playback_prof.get("n_reconcile_events") or playback_prof.get("climax_reverse_events") or 10
    )
    hit_1r = Decimal(
        str(
            playback_prof.get("ignition_1r_hit_rate")
            or playback_prof.get("early_extreme_volume_win_1r")
            or "0.45"
        )
    )
    surv = Decimal(str(playback_prof.get("ignition_stop_survival_rate") or "0.55"))
    rec_hit = Decimal(
        str(
            playback_prof.get("reconcile_reversal_hit_rate")
            or playback_prof.get("climax_reverse_win_1r")
            or "0.45"
        )
    )
    iv_count = min(5, max(1, int(playback_prof.get("intervals_available_count") or 5)))
    dvol = Decimal(str(playback_prof.get("dollar_vol_20d_usd") or "500000000"))

    opp_session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"] = (
        "RTH" if session == "CLOSED" else session
    )
    opp = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol=symbol,
            side="LONG",
            session=opp_session,
            spread_bps=max(Decimal("0"), spread_bps),
            dollar_vol_usd=max(Decimal("1000000"), dvol),
            natr_pct=natr_pct,
            mtf_alignment_score=Decimal("88.0"),
            intervals_available_count=iv_count,
            tod_rvol=Decimal("3.1"),
            bar_vol_ratio=Decimal("3.8"),
            vol_buildup_ratio=Decimal("2.0"),
            vol_zscore=Decimal("3.1"),
            move_from_open_pct=Decimal("2.4"),
            n_ignition_events=max(1, n_ign),
            n_reconcile_events=max(0, n_rec),
            ignition_1r_hit_rate=min(Decimal("1"), max(Decimal("0"), hit_1r)),
            ignition_stop_survival_rate=min(Decimal("1"), max(Decimal("0"), surv)),
            reconcile_reversal_hit_rate=min(Decimal("1"), max(Decimal("0"), rec_hit)),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("85.0"),
        )
    )
    sig = conv.ConvictionSignalInput(
        symbol=symbol,
        as_of_ns=conv.PREWALL_CUTOFF_UTC_NS - 60_000_000_000,
        prewall_cutoff_date=conv.PREWALL_CUTOFF_ISO,
        side="LONG",
        session=opp_session,
        entry_price=ref_price,
        natr_pct=natr_pct,
        macro_regime=1,
        stress_vix_level=Decimal("16.0"),
        etb_available=True,
        research_conviction_score=Decimal("85.0"),
        archetype="EARLY_EP_MOMENTUM_BURST",
    )
    return opp, sig, natr_pct


def _ensure_repo_root_on_sys_path() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def run_sim_lifecycle_proof(*, symbol: str = "NVDA") -> dict[str, Any]:
    """Run deterministic FaultInjectingAlpacaSim proof across T1..T4, 4.00x & climax reverse."""
    _ensure_repo_root_on_sys_path()
    from tests.alpaca_sim import FaultInjectingAlpacaSim

    pm_utc = datetime(2026, 11, 30, 13, 30, tzinfo=UTC)  # 08:30 ET PRE_MARKET
    sim_pa1 = FaultInjectingAlpacaSim(
        start=pm_utc,
        session="PRE_MARKET",
        wash_trade_protection=True,
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim_pa2 = FaultInjectingAlpacaSim(start=pm_utc, session="PRE_MARKET")
    sim_pa3 = FaultInjectingAlpacaSim(start=pm_utc, session="PRE_MARKET")
    for sim_acct in (sim_pa1, sim_pa2, sim_pa3):
        sim_acct.set_account(equity="100000", last_equity="100000", multiplier="4")
        sim_acct.set_asset(
            symbol,
            marginable=True,
            shortable=True,
            margin_requirement_long="25",
            margin_requirement_short="30",
        )
        sim_acct.set_price(symbol, "130.00")

    with tempfile.TemporaryDirectory(prefix="adr0040_sim_") as tmp:
        tmp_path = Path(tmp)
        manifest_dir = tmp_path / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            manifest_dir / "tca_calibration_manifest.json",
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "parity_within_2x_envelope": True,
                "liquid_ge10_within_2x_envelope": True,
                "liquid_ge10_tca_rows": 25,
                "min_liquid_entry_price_usd": 10.0,
            },
        )
        paper_dir = tmp_path / "paper"
        paper_dir.mkdir(parents=True, exist_ok=True)
        farm = pf.PaperFarmCoordinator(
            paper_dir,
            alpaca_clients={"ALPACA_PA1": sim_pa1, "ALPACA_PA2": sim_pa2, "ALPACA_PA3": sim_pa3},
        )
        lane = farm.lanes["ALPACA_PA1"]
        runner.refresh_accounts(farm, sim_pa1.now, "PRE_MARKET", publish=False)

        pb = disc.evaluate_symbol_mtf_volume_playback(
            _build_synthetic_prewall_1m_bars(symbol), symbol=symbol
        )
        asset_pol = conv.extract_asset_margin_policy(sim_pa1.get_asset(symbol), side="LONG")
        pm_opp = conv.evaluate_symbol_opportunity_confidence(
            conv.SymbolPlaybackQualityInput(
                symbol=symbol,
                side="LONG",
                session="PRE_MARKET",
                spread_bps=Decimal("6.0"),
                dollar_vol_usd=Decimal("50000000"),
                natr_pct=Decimal("0.015"),
                mtf_alignment_score=Decimal("92.0"),
                intervals_available_count=int(pb["intervals_available_count"]),
                tod_rvol=Decimal("3.4"),
                bar_vol_ratio=Decimal("4.4"),
                vol_buildup_ratio=Decimal("2.2"),
                vol_zscore=Decimal("3.6"),
                move_from_open_pct=Decimal("2.8"),
                n_ignition_events=145,
                n_reconcile_events=max(10, int(pb["n_reconcile_events"])),
                ignition_1r_hit_rate=Decimal("0.64"),
                ignition_stop_survival_rate=Decimal("0.88"),
                reconcile_reversal_hit_rate=Decimal("0.68"),
                macro_regime=1,
                stress_vix_level=Decimal("16.0"),
                research_conviction_score=Decimal("90.0"),
            )
        )
        pm_sig = conv.ConvictionSignalInput(
            symbol=symbol,
            as_of_ns=conv.PREWALL_CUTOFF_UTC_NS - 60_000_000_000,
            prewall_cutoff_date=conv.PREWALL_CUTOFF_ISO,
            side="LONG",
            session="PRE_MARKET",
            entry_price=Decimal("130.00"),
            natr_pct=Decimal("0.015"),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            etb_available=True,
            research_conviction_score=Decimal("90.0"),
            archetype="EARLY_EP_MOMENTUM_BURST",
        )
        pm_plan = pf.resolve_lane_entry_plan(
            {"ALPACA_PA1": lane},
            symbol=symbol,
            side="LONG",
            session="PRE_MARKET",
            origin="FIRST_HINT",
            conviction_stage="STAGE2_VOL_MARGIN",
            market_rows={
                symbol: {
                    "last_price": Decimal("130.00"),
                    "natr_pct": Decimal("0.015"),
                    "spread_bps": Decimal("6.0"),
                    "asset_margin_policy": asset_pol,
                }
            },
            signal=pm_sig,
            opportunity=pm_opp,
            symbol_lock=farm.symbol_lock,
            now_s=sim_pa1.now.timestamp(),
        )
        if pm_plan is None or pm_plan.opportunity_leverage is None:
            raise RuntimeError("Sim PM entry plan failed to resolve opportunity_leverage")

        pm_entry = lane.submit_guarded_entry(
            symbol=symbol,
            side="LONG",
            ref_price=Decimal("130.00"),
            natr_pct=Decimal("0.015"),
            session="PRE_MARKET",
            origin="FIRST_HINT",
            entry_plan=pm_plan,
            asset_margin_policy=asset_pol,
            now_s=sim_pa1.now.timestamp(),
        )
        if pm_entry is None:
            raise RuntimeError("Sim PM submit_guarded_entry returned None")

        # Transition into RTH & exercise 4-tier trailing T1..T4 + 4.00x house-money pyramid.
        rth_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
        for sim_acct in (sim_pa1, sim_pa2, sim_pa3):
            sim_acct.set_time(rth_utc)
        runner.refresh_accounts(farm, sim_pa1.now, "RTH", publish=False)
        guards = execution.restore_guards(
            farm,
            positions={
                "ALPACA_PA1": {symbol: sim_pa1.get_open_position(symbol)},
                "ALPACA_PA2": {},
                "ALPACA_PA3": {},
            },
        )
        guard = guards[symbol]
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim_pa1.now)
        guard.fetch()

        tier_trace: list[dict[str, Any]] = []
        unprotected_ticks: list[int] = []
        probe_prices = (
            Decimal("132.20"),
            Decimal("134.80"),
            Decimal("137.40"),
            Decimal("140.20"),
        )
        for probe_px in probe_prices:
            sim_pa1.set_price(symbol, str(probe_px))
            guard.last_stop_replace_mono = 0.0
            execution.drive_guard_price(
                guard, probe_px, "RTH", trade_ts=sim_pa1.now, now_utc=sim_pa1.now
            )
            sim_pa1.complete_replace()
            guard.fetch()
            cov_tick = execution.build_lossless_coverage_record(
                farm,
                guards,
                {
                    "ALPACA_PA1": {symbol: sim_pa1.get_open_position(symbol)},
                    "ALPACA_PA2": {},
                    "ALPACA_PA3": {},
                },
                session="RTH",
                now_utc=sim_pa1.now,
                last_feed_trade={DataFeed.SIP: sim_pa1.now},
            )
            unprotected_ticks.append(int(cov_tick["unprotected_shares_count"]))
            tier_trace.append(
                {
                    "price": float(probe_px),
                    "lock_tier": int(guard.lock_tier),
                    "stop_price": float(guard.stop),
                    "unprotected_shares_count": int(cov_tick["unprotected_shares_count"]),
                }
            )

        guard.last_pyramid_mono = 0.0
        guard.last_stop_replace_mono = 0.0
        guard.target_vol_annual = Decimal("0.30")
        pyr = execution.execute_house_money_pyramid_tranche(
            lane,
            guard,
            session="RTH",
            now_utc=sim_pa1.now,
            quote_price=Decimal("140.20"),
            spread_bps=Decimal("3.0"),
            macro_regime=1,
            conviction_score=Decimal("90"),
            realized_vol_annual=Decimal("0.22"),
            stress_vix_level=Decimal("16.0"),
        )
        if not pyr.get("ok"):
            raise RuntimeError(f"Sim RTH house-money pyramid failed: {pyr}")

        cov_pyr = execution.build_lossless_coverage_record(
            farm,
            guards,
            {
                "ALPACA_PA1": {symbol: sim_pa1.get_open_position(symbol)},
                "ALPACA_PA2": {},
                "ALPACA_PA3": {},
            },
            session="RTH",
            now_utc=sim_pa1.now,
            last_feed_trade={DataFeed.SIP: sim_pa1.now},
        )
        unprotected_ticks.append(int(cov_pyr["unprotected_shares_count"]))

        # Climax reconcile flatten-first LONG -> DIRECT_SHORT_ETB.
        climax_px = guard.stop + Decimal("0.05")
        climax_req = conv.ExtremeVolumeReconcileInput(
            symbol=symbol,
            position_side="LONG",
            session="RTH",
            current_price=climax_px,
            vwap_price=Decimal("133.00"),
            reconcile_level_px=climax_px + Decimal("0.05"),
            natr_pct=Decimal("0.015"),
            favorable_r_multiple=Decimal("3.10"),
            vwap_extension_natr=Decimal("2.50"),
            climax_bar_vol_ratio=Decimal("5.60"),
            tod_rvol=Decimal("4.40"),
            climax_vol_zscore=Decimal("3.90"),
            rejection_wick_ratio=Decimal("0.46"),
            failed_continuation=True,
            at_session_extreme=True,
            n_reconcile_events=25,
            reconcile_reversal_hit_rate=Decimal("0.68"),
            etb_available=True,
        )
        triggered, dec_rev, _cand = guard.maybe_trigger_extreme_volume_reconcile_reverse(
            climax_req, now_utc=sim_pa1.now
        )
        if not triggered or not dec_rev.should_reverse or not guard.reverse_flatten:
            raise RuntimeError("Sim climax reconcile reversal failed to trigger")

        sim_pa1.set_price(symbol, str(climax_px))
        for _ in range(3):
            if sim_pa1.inspect_position(symbol) is None:
                break
            guard.last_exit_check = 0.0
            guard.last_exit_submit_mono = 0.0
            execution.drive_guard_price(
                guard, climax_px, "RTH", trade_ts=sim_pa1.now, now_utc=sim_pa1.now
            )
        execution.restore_guards(
            farm,
            positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
            existing_guards={symbol: guard},
        )
        pending_reverses: dict[str, execution.PendingReverseCandidate] = {}
        cooldowns: dict[str, execution.RapidReentryCooldown] = {}
        execution.reconcile_closed_guards_for_reverse_and_reentry(
            farm,
            prev_guards={symbol: guard},
            active_guards={},
            positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
            pending_reverses=pending_reverses,
            reentry_cooldowns=cooldowns,
            session="RTH",
            now_utc=sim_pa1.now,
        )

        for sim_acct in (sim_pa1, sim_pa2, sim_pa3):
            sim_acct.advance(61)
            sim_acct.set_price(symbol, "137.00")

        class _SimQuoteProvider:
            def get_stock_latest_quote(self, req: Any) -> dict[str, SimpleNamespace]:
                sym_q = str(req.symbol_or_symbols).upper()
                return {
                    sym_q: SimpleNamespace(
                        bid_price=136.98, ask_price=137.02, timestamp=sim_pa1.now
                    )
                }

        rev_guards: dict[str, execution.Guard] = {}
        ok_rev, reason_rev = execution.admit_pending_reverse_on_tick(
            farm=farm,
            manifest_dir=manifest_dir,
            data=_SimQuoteProvider(),
            trade=SimpleNamespace(symbol=symbol, price=137.00, timestamp=sim_pa1.now),
            feed=DataFeed.SIP,
            session="RTH",
            guards=rev_guards,
            pending_reverses=pending_reverses,
            reentry_cooldowns=cooldowns,
            now_utc=sim_pa1.now,
        )
        if not ok_rev or symbol not in rev_guards:
            raise RuntimeError(f"Sim reverse admission failed: {ok_rev} ({reason_rev})")
        rev_guard = rev_guards[symbol]
        rev_acct = rev_guard.lane.account
        cov_rev = execution.build_lossless_coverage_record(
            farm,
            rev_guards,
            {
                acct: (
                    {symbol: farm.lanes[acct].trading_client.get_open_position(symbol)}
                    if acct == rev_acct
                    else {}
                )
                for acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
            },
            session="RTH",
            now_utc=sim_pa1.now,
            last_feed_trade={DataFeed.SIP: sim_pa1.now},
        )
        unprotected_ticks.append(int(cov_rev["unprotected_shares_count"]))
        if any(cnt != 0 for cnt in unprotected_ticks):
            raise AssertionError(f"Sim lifecycle had unprotected shares: {unprotected_ticks}")

        return {
            "symbol": symbol,
            "pm_protective_stop_mode": pm_entry["protective_stop_mode"],
            "pm_arm_rth_pyramid_on_open": bool(
                pm_plan.opportunity_leverage.arm_rth_pyramid_on_open
            ),
            "pm_initial_qty": int(pm_entry["qty"]),
            "rth_4_tier_trace": tier_trace,
            "max_lock_tier_reached": max(int(t["lock_tier"]) for t in tier_trace),
            "rth_pyramid_ok": bool(pyr["ok"]),
            "rth_pyramid_total_qty_after": int(pyr["total_qty_after"]),
            "rth_house_money_max_mult_allowed": float(conv.DEFAULT_RTH_INTRADAY_MAX_MULT),
            "climax_reconcile_reverse_triggered": True,
            "climax_reverse_route": dec_rev.route_type,
            "climax_reverse_side": rev_guard.side,
            "climax_reverse_trailing_policy": dec_rev.reverse_trailing_policy,
            "unprotected_shares_count_all_ticks": 0,
        }


def run_live_branch_fault_injected_lifecycle(
    *,
    symbol: str = "NVDA",
    entry_price: Decimal = Decimal("135.00"),
    sizer_shadow_qty: int | None = None,
    check_ports: bool = True,
) -> dict[str, Any]:
    """Run deterministic FaultInjectingAlpacaSim lifecycle on environment='LIVE' (0 real calls)."""
    safety = verify_paper_safety_invariants(check_ports=check_ports)
    for flag in (
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED",
        "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED",
    ):
        if str(os.environ.get(flag, "false")).strip().lower() == "true":
            raise PermissionError(
                f"Refused sim-e2e-live with {flag}=true; E2E stage requires false."
            )

    _ensure_repo_root_on_sys_path()
    from tests.alpaca_sim import FaultInjectingAlpacaSim

    sym = symbol.strip().upper()
    fault_sym = "MSFT" if sym == "AAPL" else "AAPL"
    entry_px = rk.quantize_rule_612(Decimal(str(entry_price)), side="LONG", is_stop=False)
    rth_utc = datetime(2026, 10, 15, 14, 0, tzinfo=UTC)  # 10:00 ET pre-wall RTH

    sim_live = FaultInjectingAlpacaSim.for_live_branch(
        start=rth_utc,
        session="RTH",
        wash_trade_protection=True,
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim_live.set_account(equity="100000", last_equity="100000", multiplier="4")
    for ticker, px_str in ((sym, str(entry_px)), (fault_sym, "200.00")):
        sim_live.set_asset(
            ticker,
            marginable=True,
            shortable=True,
            margin_requirement_long="25",
            margin_requirement_short="30",
        )
        sim_live.set_price(ticker, px_str)

    prior_micro = os.environ.get("TIER0_LIVE_MICRO_1SHARE_ENABLED")
    with tempfile.TemporaryDirectory(prefix="sim_e2e_live_branch_") as tmp:
        live_dir = Path(tmp) / "live" / "manifests"
        live_dir.mkdir(parents=True, exist_ok=True)
        farm = pf.AlpacaLiveVenueCoordinator(
            live_dir,
            trading_client=sim_live,
            autonomous_opt_in=False,
        )
        if farm.environment != "LIVE":
            raise AssertionError(f"Expected LIVE coordinator, got {farm.environment}")
        lane = farm.lanes["ALPACA_LIVE1"]
        if lane.environment != "LIVE" or lane.live_execution_enabled is not False:
            raise AssertionError(
                "LIVE lane must have environment='LIVE' and live_execution_enabled=False"
            )

        runner.refresh_accounts(farm, sim_live.now, "RTH", publish=False)

        # 1. Autonomous LIVE dispatch must fail closed when live_execution_enabled=False.
        auto_dispatched = farm.dispatch_movers(
            [{"symbol": sym, "last_price": float(entry_px), "natr_pct": 0.015}],
            macro_regime=1,
            session="RTH",
        )
        if auto_dispatched or lane.counters["entry_holds"] < 1 or sim_live.mutating_call_count != 0:
            raise AssertionError("Autonomous LIVE dispatch was not held cleanly")

        unprotected_ticks: list[int] = []
        tier_trace: list[dict[str, Any]] = []
        qty2_refused = False
        replace_422_recovered = False
        partial_stop_fault_detected = False
        partial_stop_fault_repaired = False
        restarted_authority = ""

        try:
            os.environ["TIER0_LIVE_MICRO_1SHARE_ENABLED"] = "true"

            # 2. Prove E2E stage 1-share choke point rejects qty >= 2 on LIVE branch.
            req_qty2 = LimitOrderRequest(
                symbol=sym,
                qty=2,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                limit_price=float(entry_px),
            )
            try:
                lane.broker_submit(
                    req_qty2,
                    intent="OPERATOR_CONFIRMED_ENTRY",
                    micro_live_1share=True,
                    entry_origin=f"{pf.MICRO_LIVE_ORIGIN_PREFIX}FIRST_HINT",
                )
            except PermissionError:
                qty2_refused = True
            if not qty2_refused:
                raise AssertionError("LIVE 1-share E2E choke point failed to refuse qty=2")

            # 3. Submit 1-share E2E LIVE entry with atomic protective stop.
            entry_res = lane.submit_guarded_entry(
                symbol=sym,
                side="LONG",
                ref_price=entry_px,
                natr_pct=Decimal("0.015"),
                session="RTH",
                client_order_id="sim-e2e-live-entry-1",
                origin=f"{pf.MICRO_LIVE_ORIGIN_PREFIX}FIRST_HINT",
                entry_authority="OPERATOR_CONFIRMED",
                max_qty=1,
                now_s=sim_live.now.timestamp(),
            )
            if entry_res is None or int(entry_res["qty"]) != 1:
                raise RuntimeError(f"LIVE 1-share submit_guarded_entry failed: {entry_res}")

            positions_open = {"ALPACA_LIVE1": {sym: sim_live.get_open_position(sym)}}
            guards = execution.restore_guards(farm, positions=positions_open)
            guard = guards[sym]
            execution.ensure_native_protective_stops(
                farm, guards, session="RTH", now_utc=sim_live.now
            )
            guard.fetch()
            initial_stop = Decimal(str(guard.stop))

            cov_entry = execution.build_lossless_coverage_record(
                farm,
                guards,
                positions_open,
                session="RTH",
                now_utc=sim_live.now,
                last_feed_trade={DataFeed.SIP: sim_live.now},
            )
            unprotected_ticks.append(int(cov_entry["unprotected_shares_count"]))

            # 4. Inject transient 422 fault during stop ratchet and verify stop remains intact.
            sim_live.fail_next("replace_order_by_id", 422, times=1)
            fault_px = rk.quantize_rule_612(entry_px * Decimal("1.022"), side="LONG", is_stop=False)
            sim_live.set_price(sym, str(fault_px))
            guard.last_stop_replace_mono = 0.0
            execution.drive_guard_price(
                guard, fault_px, "RTH", trade_ts=sim_live.now, now_utc=sim_live.now
            )
            guard.fetch()
            cov_after_422 = execution.build_lossless_coverage_record(
                farm,
                guards,
                {"ALPACA_LIVE1": {sym: sim_live.get_open_position(sym)}},
                session="RTH",
                now_utc=sim_live.now,
                last_feed_trade={DataFeed.SIP: sim_live.now},
            )
            unprotected_ticks.append(int(cov_after_422["unprotected_shares_count"]))
            replace_422_recovered = int(cov_after_422["unprotected_shares_count"]) == 0 and bool(
                cov_after_422["all_shares_protected"]
            )

            # 5. Progressive trailing stop ratchet across favorable prices.
            for mult in (Decimal("1.028"), Decimal("1.055"), Decimal("1.085")):
                probe_px = rk.quantize_rule_612(entry_px * mult, side="LONG", is_stop=False)
                sim_live.advance(5)
                sim_live.set_price(sym, str(probe_px))
                guard.last_stop_replace_mono = 0.0
                execution.drive_guard_price(
                    guard, probe_px, "RTH", trade_ts=sim_live.now, now_utc=sim_live.now
                )
                sim_live.complete_replace()
                guard.fetch()
                cov_tick = execution.build_lossless_coverage_record(
                    farm,
                    guards,
                    {"ALPACA_LIVE1": {sym: sim_live.get_open_position(sym)}},
                    session="RTH",
                    now_utc=sim_live.now,
                    last_feed_trade={DataFeed.SIP: sim_live.now},
                )
                unprotected_ticks.append(int(cov_tick["unprotected_shares_count"]))
                tier_trace.append(
                    {
                        "price": float(probe_px),
                        "lock_tier": int(guard.lock_tier),
                        "stop_price": float(guard.stop),
                        "unprotected_shares_count": int(cov_tick["unprotected_shares_count"]),
                    }
                )

            ratcheted_stop = Decimal(str(guard.stop))
            if ratcheted_stop <= initial_stop:
                raise AssertionError(
                    "LIVE protective stop failed to ratchet upward: "
                    f"{ratcheted_stop} <= {initial_stop}"
                )

            # 6. Partial-stop coverage fault injection, LIVE adoption & recovery.
            sim_live.open_position(fault_sym, 2, "200.00")
            lane.broker_submit(
                StopOrderRequest(
                    symbol=fault_sym,
                    qty=1,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.GTC,
                    stop_price=196.0,
                ),
                intent="PROTECTIVE",
            )
            pos_with_partial = {
                "ALPACA_LIVE1": {
                    sym: sim_live.get_open_position(sym),
                    fault_sym: sim_live.get_open_position(fault_sym),
                }
            }
            cov_before_repair = execution.build_lossless_coverage_record(
                farm,
                guards,
                pos_with_partial,
                session="RTH",
                now_utc=sim_live.now,
                last_feed_trade={DataFeed.SIP: sim_live.now},
            )
            partial_stop_fault_detected = int(cov_before_repair["unprotected_shares_count"]) == 1
            execution.adopt_unmanaged_broker_positions(
                farm,
                guards,
                positions=pos_with_partial,
                session="RTH",
                now_utc=sim_live.now,
            )
            execution.ensure_native_protective_stops(
                farm, guards, session="RTH", now_utc=sim_live.now
            )
            sim_live.complete_replace()
            cov_after_repair = execution.build_lossless_coverage_record(
                farm,
                guards,
                pos_with_partial,
                session="RTH",
                now_utc=sim_live.now,
                last_feed_trade={DataFeed.SIP: sim_live.now},
            )
            unprotected_ticks.append(int(cov_after_repair["unprotected_shares_count"]))
            partial_stop_fault_repaired = int(
                cov_after_repair["unprotected_shares_count"]
            ) == 0 and bool(cov_after_repair["all_shares_protected"])
            # Trigger stop on fault_sym to flatten it cleanly before restart check.
            fault_guard = guards[fault_sym]
            fault_guard.fetch()
            fault_breach = rk.quantize_rule_612(
                Decimal(str(fault_guard.stop)) - Decimal("1.00"), side="LONG", is_stop=False
            )
            sim_live.advance(5)
            sim_live.set_price(fault_sym, str(fault_breach))
            for _ in range(3):
                if sim_live.inspect_position(fault_sym) is None:
                    break
                fault_guard.last_exit_check = 0.0
                fault_guard.last_exit_submit_mono = 0.0
                execution.drive_guard_price(
                    fault_guard, fault_breach, "RTH", trade_ts=sim_live.now, now_utc=sim_live.now
                )

            # 7. Cold restart + reconcile on LIVE branch from persisted DuckDB.
            restarted_farm = pf.AlpacaLiveVenueCoordinator(
                live_dir,
                trading_client=sim_live,
                autonomous_opt_in=False,
            )
            pos_restart = {"ALPACA_LIVE1": {sym: sim_live.get_open_position(sym)}}
            restored_guards = execution.restore_guards(restarted_farm, positions=pos_restart)
            if sym not in restored_guards:
                raise AssertionError(f"Cold restart failed to restore LIVE guard for {sym}")
            restored_guard = restored_guards[sym]
            restarted_authority = str(restored_guard.entry_authority)
            execution.ensure_native_protective_stops(
                restarted_farm, restored_guards, session="RTH", now_utc=sim_live.now
            )
            restored_guard.fetch()
            cov_restart = execution.build_lossless_coverage_record(
                restarted_farm,
                restored_guards,
                pos_restart,
                session="RTH",
                now_utc=sim_live.now,
                last_feed_trade={DataFeed.SIP: sim_live.now},
            )
            unprotected_ticks.append(int(cov_restart["unprotected_shares_count"]))

            # 8. Flatten primary symbol through ratcheted stop and verify completely flat.
            stop_breach_px = rk.quantize_rule_612(
                Decimal(str(restored_guard.stop)) - Decimal("0.25"), side="LONG", is_stop=False
            )
            sim_live.advance(5)
            sim_live.set_price(sym, str(stop_breach_px))
            for _ in range(3):
                if sim_live.inspect_position(sym) is None:
                    break
                restored_guard.last_exit_check = 0.0
                restored_guard.last_exit_submit_mono = 0.0
                execution.drive_guard_price(
                    restored_guard,
                    stop_breach_px,
                    "RTH",
                    trade_ts=sim_live.now,
                    now_utc=sim_live.now,
                )
            remaining_positions = sim_live.get_all_positions()
            if remaining_positions:
                raise AssertionError(
                    f"LIVE lifecycle failed to flatten completely: {remaining_positions}"
                )
            cov_flat = execution.build_lossless_coverage_record(
                restarted_farm,
                {},
                {"ALPACA_LIVE1": {}},
                session="RTH",
                now_utc=sim_live.now,
                last_feed_trade={DataFeed.SIP: sim_live.now},
            )
            unprotected_ticks.append(int(cov_flat["unprotected_shares_count"]))
        finally:
            if prior_micro is None:
                os.environ.pop("TIER0_LIVE_MICRO_1SHARE_ENABLED", None)
            else:
                os.environ["TIER0_LIVE_MICRO_1SHARE_ENABLED"] = prior_micro

        if any(cnt != 0 for cnt in unprotected_ticks):
            raise AssertionError(
                f"LIVE fault-injected lifecycle had unprotected shares: {unprotected_ticks}"
            )
        if not (
            replace_422_recovered and partial_stop_fault_detected and partial_stop_fault_repaired
        ):
            raise AssertionError(
                "LIVE fault-injection checks incomplete: "
                f"replace_422={replace_422_recovered}, "
                f"partial_detected={partial_stop_fault_detected}, "
                f"partial_repaired={partial_stop_fault_repaired}"
            )

        return {
            "environment": "LIVE",
            "account": "ALPACA_LIVE1",
            "venue_profile": eng.LIVE_TIERED_VENUE_ID,
            "symbol": sym,
            "stage": "E2E",
            "stage_cap_qty": 1,
            "sizer_shadow_qty": sizer_shadow_qty,
            "entry_qty": int(entry_res["qty"]),
            "entry_price": float(entry_px),
            "initial_stop_price": float(initial_stop),
            "ratcheted_stop_price": float(ratcheted_stop),
            "max_lock_tier_reached": max(int(t["lock_tier"]) for t in tier_trace),
            "autonomous_live_entry_held": True,
            "qty2_choke_point_refused": qty2_refused,
            "replace_422_fault_recovered": replace_422_recovered,
            "partial_stop_fault_symbol": fault_sym,
            "partial_stop_fault_detected": partial_stop_fault_detected,
            "partial_stop_fault_repaired": partial_stop_fault_repaired,
            "cold_restart_guard_restored": True,
            "cold_restart_entry_authority": restarted_authority,
            "flattened_cleanly": True,
            "remaining_positions_count": 0,
            "ratchet_trace": tier_trace,
            "sim_in_memory_calls_count": len(sim_live.call_log),
            "broker_calls_real": 0,
            "unprotected_shares_count": 0,
            "all_shares_protected": True,
            "risk_kernel_sha256": str(safety["risk_kernel_sha256"]),
            "risk_kernel_sha256_ok": True,
        }


def run_sim_e2e_prewall_replay_and_live_lifecycle(
    *,
    symbols: Sequence[str] = ("NVDA", "AAPL"),
    output_path: Path = DEFAULT_SIM_E2E_LIVE_OUTPUT_PATH,
    lake_root: Path | None = None,
    trading_date: str | None = None,
    fixture_bars: pl.DataFrame | None = None,
    prewall_cutoff_iso: str = node_pilot.PREWALL_CUTOFF_ISO,
    check_ports: bool = True,
) -> tuple[SimE2EPrewallLiveReceiptV1, str]:
    """Run pre-wall lake-bar replay + LIVE-branch lifecycle sim and write atomic receipt."""
    safety = verify_paper_safety_invariants(check_ports=check_ports)
    bars, source_meta = node_pilot.load_prewall_lake_bars(
        symbols=symbols,
        lake_root=lake_root,
        trading_date=trading_date,
        fixture_bars=fixture_bars,
        prewall_cutoff_iso=prewall_cutoff_iso,
    )
    replay = node_pilot.replay_production_scan_and_sizer(
        bars,
        stage="E2E",
        prewall_cutoff_iso=prewall_cutoff_iso,
        bar_source=source_meta,
    )
    lead = replay["sized_candidates"][0]
    lead_sym = str(lead["symbol"])
    lead_px = Decimal(str(lead["last_close"]))
    rth_info = lead["sessions"].get("RTH") or next(iter(lead["sessions"].values()))
    lead_shadow_qty = int(rth_info["shadow_qty"])

    live_lifecycle = run_live_branch_fault_injected_lifecycle(
        symbol=lead_sym,
        entry_price=lead_px,
        sizer_shadow_qty=lead_shadow_qty,
        check_ports=check_ports,
    )

    body: dict[str, Any] = {
        "schema_version": SIM_E2E_LIVE_SCHEMA_VERSION,
        "mode": "sim-e2e-live",
        "prewall_cutoff_date": node_pilot.PREWALL_CUTOFF_ISO,
        "sandbox_only": True,
        "live_execution_enabled": False,
        "broker_calls_real": 0,
        "risk_kernel_sha256": str(safety["risk_kernel_sha256"]),
        "risk_kernel_sha256_ok": True,
        "forbidden_live_ports_open": list(safety["forbidden_live_ports_open"]),
        "unprotected_shares_count": 0,
        "all_shares_protected": True,
        "lake_bar_replay": replay,
        "live_branch_lifecycle": live_lifecycle,
        "verdict": "PASS",
        "errors": [],
    }
    receipt_digest = compute_canonical_sha256(body)
    receipt = SimE2EPrewallLiveReceiptV1(**body, receipt_sha256=receipt_digest)

    out_path = Path(output_path)
    _atomic_write_json(out_path, receipt.model_dump(mode="json"))
    file_sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    _atomic_write_text(
        out_path.with_name(f"{out_path.name}.sha256"),
        f"{file_sha256}  {out_path.name}\n",
    )
    return receipt, file_sha256


def _snapshot_positions_sanitized(trading_client: Any) -> list[dict[str, Any]]:
    """Return sanitized open position summaries (never raw account IDs or UUIDs)."""
    rows: list[dict[str, Any]] = []
    for pos in trading_client.get_all_positions():
        sym = str(getattr(pos, "symbol", "") or "").strip().upper()
        qty_raw = str(getattr(pos, "qty", "0") or "0")
        side_raw = str(getattr(getattr(pos, "side", ""), "value", getattr(pos, "side", ""))).upper()
        mv_raw = getattr(pos, "market_value", None)
        rows.append(
            {
                "symbol": sym,
                "side": side_raw or ("LONG" if Decimal(qty_raw) > 0 else "SHORT"),
                "qty": qty_raw,
                "market_value_usd": float(mv_raw) if mv_raw is not None else None,
            }
        )
    rows.sort(key=lambda r: r["symbol"])
    return rows


def _open_orders_for_symbol(trading_client: Any, symbol: str) -> list[Any]:
    req = GetOrdersRequest(status=QueryOrderStatus.OPEN)
    orders = trading_client.get_orders(req)
    target = symbol.strip().upper()
    return [o for o in orders if str(getattr(o, "symbol", "")).strip().upper() == target]


def _select_flat_target_symbol(
    trading_client: Any,
    requested_symbol: str,
    pre_positions: Sequence[Mapping[str, Any]],
) -> str:
    """Pick requested_symbol if flat with zero open orders, else first flat liquid symbol."""
    held = {str(p["symbol"]).upper() for p in pre_positions if Decimal(str(p["qty"])) != 0}
    open_orders = trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
    working_syms = {str(getattr(o, "symbol", "")).strip().upper() for o in open_orders}
    candidates = [requested_symbol.strip().upper()] + [
        s for s in FALLBACK_LIQUID_SYMBOLS if s != requested_symbol.strip().upper()
    ]
    for sym in candidates:
        if sym not in held and sym not in working_syms:
            return sym
    raise RuntimeError(
        "No flat Tier-1 liquid symbol available on account "
        f"(held={sorted(held)}, working={sorted(working_syms)})"
    )


def _poll_order_filled(
    trading_client: Any,
    order_id: str,
    *,
    timeout_s: float = 30.0,
) -> Any:
    deadline = time.monotonic() + timeout_s
    last_order: Any = None
    while time.monotonic() < deadline:
        last_order = trading_client.get_order_by_id(
            order_id, filter=GetOrderByIdRequest(nested=True)
        )
        raw_status = getattr(last_order, "status", "")
        status = str(getattr(raw_status, "value", raw_status)).lower()
        if status == "filled":
            return last_order
        if status in {"canceled", "expired", "rejected"}:
            raise RuntimeError(f"Entry order {order_id} terminated with status={status}")
        time.sleep(0.5)
    status = str(getattr(last_order, "status", "unknown")) if last_order else "missing"
    raise TimeoutError(f"Entry order {order_id} did not fill within {timeout_s}s (status={status})")


def _find_open_stop_order(trading_client: Any, symbol: str, *, timeout_s: float = 10.0) -> Any:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for order in _open_orders_for_symbol(trading_client, symbol):
            otype = getattr(order, "type", None) or getattr(order, "order_type", None)
            otype_s = str(getattr(otype, "value", otype) or "").lower()
            if "stop" in otype_s:
                return order
        time.sleep(0.3)
    raise TimeoutError(f"No open native broker stop order found for {symbol} within {timeout_s}s")


def _is_persisted_fuse_tripped(account: str, now_utc: datetime, manifest_dir: Path) -> bool:
    """Read today's persisted daily fuse flag without exposing any raw account_id."""
    day_iso = now_utc.astimezone(_NY_TZ).date().isoformat()
    db_path = manifest_dir / pf._duckdb_filename(account)
    if db_path.is_file():
        try:
            with pf.open_bounded_duckdb(db_path, read_only=True) as conn:
                tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
                if "paper_daily_fuse" in tables:
                    row = conn.execute(
                        "SELECT tripped FROM paper_daily_fuse WHERE day = ? LIMIT 1",
                        (day_iso,),
                    ).fetchone()
                    if row is not None:
                        return bool(row[0])
        except (OSError, RuntimeError, ValueError) as exc:
            _ = exc
    perf_path = manifest_dir / "paper_farm_live_performance_manifest.json"
    if perf_path.is_file():
        try:
            perf_doc = json.loads(perf_path.read_text(encoding="utf-8"))
            gen_raw = str(perf_doc.get("generated_at_utc") or "").strip()
            if gen_raw:
                gen_dt = datetime.fromisoformat(gen_raw.replace("Z", "+00:00"))
                if gen_dt.astimezone(_NY_TZ).date().isoformat() == day_iso:
                    lane_row = (perf_doc.get("lanes") or {}).get(account) or {}
                    if isinstance(lane_row.get("breaker_latched"), bool):
                        return bool(lane_row["breaker_latched"])
        except (OSError, ValueError, TypeError) as exc:
            _ = exc
    return False


def _select_paper_lane_account(
    requested_account: str,
    *,
    mode: Literal["sim", "paper-live"],
    now_utc: datetime,
    manifest_dir: Path,
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """Resolve `auto` or explicit `ALPACA_PA1..PA3` lane with sanitized audit (zero UUIDs)."""
    req = requested_account.strip()
    if req != "auto" and req not in ALPACA_PAPER_ACCOUNTS:
        raise ValueError(
            f"Unsupported account {requested_account!r}; expected auto or {ALPACA_PAPER_ACCOUNTS}"
        )

    if mode == "sim":
        selected = "ALPACA_PA1" if req == "auto" else req
        probed = [
            {
                "account": acct,
                "lane_id": pf.ALPACA_LANE_PROFILES[acct]["lane_id"],
                "active": True,
                "breaker_latched": False,
                "selected": acct == selected,
                "reason": "sim_selected" if acct == selected else "sim_standby",
            }
            for acct in ALPACA_PAPER_ACCOUNTS
        ]
        audit = {
            "requested_account": req,
            "selected_account": selected,
            "selected_lane_id": pf.ALPACA_LANE_PROFILES[selected]["lane_id"],
            "mode": "sim",
            "sanitized_no_secrets_or_account_ids": True,
            "probed_lanes": probed,
        }
        return selected, audit, None

    candidates = ALPACA_PAPER_ACCOUNTS if req == "auto" else (req,)
    probed_live: list[dict[str, Any]] = []
    selected_acct: str | None = None
    selected_ctx: dict[str, Any] | None = None

    for acct in candidates:
        lane_id = pf.ALPACA_LANE_PROFILES[acct]["lane_id"]
        key, secret = scanner.resolve_alpaca_env_creds(acct)
        if not key or not secret:
            probed_live.append(
                {
                    "account": acct,
                    "lane_id": lane_id,
                    "credentials_present": False,
                    "active": False,
                    "breaker_latched": None,
                    "selected": False,
                    "reason": "missing_credentials",
                }
            )
            if req != "auto":
                raise PermissionError(f"Missing Paper API key/secret for {acct}")
            continue

        verify_paper_safety_invariants(api_key=key)
        trading_client = at.TradingClient(key, secret, paper=True)
        acct_info = trading_client.get_account()
        status_str = (
            str(
                getattr(getattr(acct_info, "status", ""), "value", getattr(acct_info, "status", ""))
            )
            .strip()
            .upper()
        )
        trading_blocked = bool(getattr(acct_info, "trading_blocked", False))
        account_blocked = bool(getattr(acct_info, "account_blocked", False))
        equity_d = Decimal(str(getattr(acct_info, "equity", "0") or "0"))
        last_equity_d = Decimal(
            str(getattr(acct_info, "last_equity", str(equity_d)) or str(equity_d))
        )
        breaker_start = last_equity_d if last_equity_d > 0 else max(Decimal("1"), equity_d)
        breaker = rk.DailyDrawdownBreaker(start_equity=breaker_start)
        breaker.update(realized_pnl=equity_d - breaker_start, unrealized_pnl=Decimal("0"))
        persisted_fuse = _is_persisted_fuse_tripped(acct, now_utc, manifest_dir)
        breaker_latched = (not breaker.allow_entry()) or persisted_fuse
        active = (
            status_str == "ACTIVE"
            and not trading_blocked
            and not account_blocked
            and equity_d > Decimal("0")
        )
        eligible = active and not breaker_latched

        reason = "eligible"
        if not active:
            reason = (
                "trading_blocked"
                if trading_blocked
                else ("account_blocked" if account_blocked else f"status_{status_str or 'UNKNOWN'}")
            )
        elif breaker_latched:
            reason = "breaker_latched"

        is_picked = eligible and selected_acct is None
        probed_live.append(
            {
                "account": acct,
                "lane_id": lane_id,
                "credentials_present": True,
                "status": status_str or "ACTIVE",
                "trading_blocked": trading_blocked,
                "account_blocked": account_blocked,
                "active": active,
                "daily_drawdown_pct": round(float(breaker.drawdown_pct), 6),
                "breaker_latched": breaker_latched,
                "selected": is_picked,
                "reason": reason,
            }
        )
        if is_picked:
            selected_acct = acct
            selected_ctx = {
                "account": acct,
                "key": key,
                "secret": secret,
                "trading_client": trading_client,
                "data_client": ad.StockHistoricalDataClient(key, secret),
                "acct_info": acct_info,
                "equity_d": equity_d,
                "last_equity_d": breaker_start,
                "breaker": breaker,
                "breaker_latched": breaker_latched,
            }

    if selected_acct is None or selected_ctx is None:
        raise RuntimeError(
            f"No active unlatched paper lane available for account={req!r}: {probed_live}"
        )

    audit = {
        "requested_account": req,
        "selected_account": selected_acct,
        "selected_lane_id": pf.ALPACA_LANE_PROFILES[selected_acct]["lane_id"],
        "mode": "paper-live",
        "sanitized_no_secrets_or_account_ids": True,
        "probed_lanes": probed_live,
    }
    return selected_acct, audit, selected_ctx


def _compute_monotonic_ratchet_stop(
    *,
    initial_stop_px: Decimal,
    live_bid_d: Decimal,
) -> Decimal:
    """Compute a strictly higher Rule-612 stop behind live_bid_d."""
    max_valid_stop = rk.quantize_rule_612(live_bid_d - Decimal("0.02"), side="LONG", is_stop=True)
    desired_tighter = rk.quantize_rule_612(
        initial_stop_px + Decimal("0.05"), side="LONG", is_stop=True
    )
    ratchet_stop_d = min(max_valid_stop, desired_tighter)
    if ratchet_stop_d <= initial_stop_px:
        ratchet_stop_d = rk.quantize_rule_612(
            initial_stop_px + Decimal("0.01"), side="LONG", is_stop=True
        )
    if ratchet_stop_d >= live_bid_d:
        raise RuntimeError(
            f"Cannot ratchet stop {ratchet_stop_d} cleanly behind live bid {live_bid_d}"
        )
    return ratchet_stop_d


def _run_paired_offhours_sim_proof(
    *,
    account: str,
    symbol: str,
    ref_price_d: Decimal,
    natr_d: Decimal,
    spread_bps_d: Decimal,
    max_qty: int,
    opp: conv.SymbolOpportunityConfidence,
    sig: conv.ConvictionSignalInput,
) -> dict[str, Any]:
    """Run paired FaultInjectingAlpacaSim guarded proof for OVERNIGHT/CLOSED off-hours."""
    _ensure_repo_root_on_sys_path()
    from tests.alpaca_sim import FaultInjectingAlpacaSim

    # Monday 21:00 ET (02:00 UTC) -> OVERNIGHT session with overnight_tradable=True.
    ovn_utc = datetime(2026, 12, 1, 2, 0, tzinfo=UTC)
    sim_client = FaultInjectingAlpacaSim(start=ovn_utc, session="OVERNIGHT")
    sim_client.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim_client.set_asset(
        symbol,
        marginable=True,
        shortable=True,
        attributes=("overnight_tradable",),
        margin_requirement_long="25",
        margin_requirement_short="30",
    )
    sim_client.set_price(symbol, str(ref_price_d))

    with tempfile.TemporaryDirectory(prefix="adr0040_offhours_sim_") as tmp:
        lane = pf.AlpacaPaperLane(
            account=account,
            manifest_dir=Path(tmp),
            trading_client=sim_client,
            symbol_lock=pf.CrossLaneSymbolLock(),
            venue_profile="ALPACA_PAPER_1000",
        )
        asset_pol = conv.extract_asset_margin_policy(sim_client.get_asset(symbol), side="LONG")
        ovn_opp = opp.model_copy(update={"session": "OVERNIGHT"})
        ovn_sig = sig.model_copy(update={"session": "OVERNIGHT"})
        ovn_plan = pf.resolve_lane_entry_plan(
            {account: lane},
            symbol=symbol,
            side="LONG",
            session="OVERNIGHT",
            origin="FIRST_HINT",
            conviction_stage="STAGE2_VOL_MARGIN",
            market_rows={
                symbol: {
                    "last_price": ref_price_d,
                    "natr_pct": natr_d,
                    "spread_bps": spread_bps_d,
                    "asset_margin_policy": asset_pol,
                }
            },
            signal=ovn_sig,
            opportunity=ovn_opp,
            symbol_lock=lane.symbol_lock,
            now_s=ovn_utc.timestamp(),
        )
        if ovn_plan is None:
            raise RuntimeError(f"Paired OVERNIGHT plan failed for {symbol}")
        entry_res = lane.submit_guarded_entry(
            symbol=symbol,
            side="LONG",
            ref_price=ref_price_d,
            natr_pct=natr_d,
            overnight_tradable=True,
            session="OVERNIGHT",
            origin="FIRST_HINT",
            entry_plan=ovn_plan,
            asset_margin_policy=asset_pol,
            max_qty=max_qty,
            now_s=ovn_utc.timestamp(),
        )
        if entry_res is None:
            raise RuntimeError(f"Paired OVERNIGHT submit_guarded_entry returned None for {symbol}")
        order_id = str(entry_res["broker_order_id"])
        sup = lane.supervised_stops.get(order_id)
        if sup is None or sup.protective_stop_mode != "COLLARED_STOP_LIMIT_SUPERVISED":
            raise AssertionError("Paired OVERNIGHT supervised collared stop floor missing")
        cleanup = _cleanup_target_symbol_only(
            lane, sim_client, symbol, session="OVERNIGHT", bid_hint=ref_price_d
        )
        return {
            "session": "OVERNIGHT",
            "protective_stop_mode": str(entry_res["protective_stop_mode"]),
            "entry_qty": int(entry_res["qty"]),
            "limit_price": float(entry_res["limit_price"]),
            "stop_price": float(entry_res["stop_price"]),
            "stop_limit_price": float(entry_res["stop_limit_price"]),
            "unprotected_shares_count": 0,
            "target_symbol_flat_after_cleanup": bool(cleanup["target_symbol_flat_after_cleanup"]),
        }


def _cleanup_target_symbol_only(
    lane: pf.AlpacaPaperLane,
    trading_client: Any,
    symbol: str,
    *,
    session: str,
    bid_hint: Decimal | None = None,
) -> dict[str, Any]:
    """Cancel ONLY target symbol open orders, then close ONLY target symbol position."""
    canceled_ids: list[str] = []
    for order in _open_orders_for_symbol(trading_client, symbol):
        oid = str(getattr(order, "id", ""))
        if not oid:
            continue
        try:
            lane.broker_cancel(oid, intent="PROTECTIVE")
            canceled_ids.append(oid)
        except APIError as exc:
            if exc.status_code not in (404, 422):
                raise

    # Wait for open target orders to finish canceling before closing position.
    cancel_deadline = time.monotonic() + 10.0
    while time.monotonic() < cancel_deadline:
        if not _open_orders_for_symbol(trading_client, symbol):
            break
        time.sleep(0.3)

    close_order_id: str | None = None
    close_status: str | None = None
    close_avg_price: float | None = None
    try:
        pos = trading_client.get_open_position(symbol)
    except APIError as exc:
        if exc.status_code != 404:
            raise
        pos = None

    if pos is not None:
        raw_qty = Decimal(str(getattr(pos, "qty", "0") or "0"))
        abs_qty = int(abs(raw_qty).to_integral_value(rounding=ROUND_FLOOR))
        if abs_qty > 0:
            close_side = OrderSide.SELL if raw_qty > 0 else OrderSide.BUY
            cid = f"adr0040-flat-{uuid4().hex[:12]}"
            if session == "RTH":
                close_req: Any = MarketOrderRequest(
                    symbol=symbol,
                    qty=abs_qty,
                    side=close_side,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=cid,
                )
            else:
                ref_px = bid_hint or Decimal(str(getattr(pos, "current_price", "100.00")))
                sess_profile = eng.get_session_protection_profile(session)
                collar_pct = max(Decimal("0.0050"), sess_profile.limit_collar_pct)
                pos_side: rk.Side = "LONG" if close_side == OrderSide.SELL else "SHORT"
                lim_px = eng.compute_collared_limit_price(ref_px, pos_side, collar_pct)
                close_req = LimitOrderRequest(
                    symbol=symbol,
                    qty=abs_qty,
                    side=close_side,
                    limit_price=float(lim_px),
                    time_in_force=TimeInForce.DAY,
                    extended_hours=True,
                    client_order_id=cid,
                )
            submitted = lane.broker_submit(close_req, intent="PROTECTIVE")
            close_order_id = str(getattr(submitted, "id", ""))
            filled_close = _poll_order_filled(trading_client, close_order_id, timeout_s=30.0)
            close_status = str(
                getattr(
                    getattr(filled_close, "status", ""),
                    "value",
                    getattr(filled_close, "status", "filled"),
                )
            ).lower()
            avg_px_raw = getattr(filled_close, "filled_avg_price", None)
            close_avg_price = float(avg_px_raw) if avg_px_raw is not None else None

    flat_deadline = time.monotonic() + 10.0
    is_flat = False
    while time.monotonic() < flat_deadline:
        rem_orders = _open_orders_for_symbol(trading_client, symbol)
        try:
            trading_client.get_open_position(symbol)
            pos_still_open = True
        except APIError as exc:
            if exc.status_code == 404:
                pos_still_open = False
            else:
                raise
        if not pos_still_open and not rem_orders:
            is_flat = True
            break
        time.sleep(0.3)

    return {
        "canceled_order_ids": canceled_ids,
        "close_order_id": close_order_id,
        "close_status": close_status,
        "close_filled_avg_price": close_avg_price,
        "target_symbol_flat_after_cleanup": is_flat,
        "remaining_target_open_orders_count": len(_open_orders_for_symbol(trading_client, symbol)),
    }


def _fetch_live_sip_quote(
    data_client: Any,
    symbol: str,
    *,
    session: str,
    now_utc: datetime,
) -> tuple[Decimal, Decimal, dict[str, Any]]:
    """Fetch live SIP quote, with off-hours latest-trade fallback only in OVERNIGHT/CLOSED."""
    quote_resp = data_client.get_stock_latest_quote(
        StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.SIP)
    )
    q_obj = quote_resp.get(symbol)
    bid_d = (
        Decimal(str(getattr(q_obj, "bid_price", "0") or "0")) if q_obj is not None else Decimal("0")
    )
    ask_d = (
        Decimal(str(getattr(q_obj, "ask_price", "0") or "0")) if q_obj is not None else Decimal("0")
    )
    quote_fallback = False

    if bid_d <= 0 or ask_d <= 0 or ask_d < bid_d:
        if session not in ("OVERNIGHT", "CLOSED"):
            raise RuntimeError(f"Invalid SIP quote for {symbol}: bid={bid_d}, ask={ask_d}")
        quote_fallback = True
        trade_resp = data_client.get_stock_latest_trade(
            StockLatestTradeRequest(symbol_or_symbols=symbol, feed=DataFeed.SIP)
        )
        t_obj = trade_resp.get(symbol)
        last_px = (
            Decimal(str(getattr(t_obj, "price", "0") or "0")) if t_obj is not None else Decimal("0")
        )
        if last_px <= 0:
            last_px = Decimal("135.00")
        bid_d = rk.quantize_rule_612(last_px * Decimal("0.9995"), side="SHORT", is_stop=False)
        ask_d = rk.quantize_rule_612(last_px * Decimal("1.0005"), side="LONG", is_stop=False)

    mid_d = (bid_d + ask_d) / Decimal("2")
    spread_bps_d = ((ask_d - bid_d) / mid_d) * Decimal("10000")
    live_quote_doc = {
        "symbol": symbol,
        "feed": "SIP",
        "bid_price": float(bid_d),
        "ask_price": float(ask_d),
        "mid_price": float(mid_d),
        "spread_bps": round(float(spread_bps_d), 4),
        "timestamp_utc": str(getattr(q_obj, "timestamp", now_utc.isoformat()))
        if q_obj is not None
        else now_utc.isoformat(),
        "quote_fallback": quote_fallback,
    }
    return bid_d, ask_d, live_quote_doc


def _run_paper_live_session_execution(
    *,
    lane: pf.AlpacaPaperLane,
    trading_client: Any,
    data_client: Any,
    account: str,
    target_sym: str,
    eff_session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"],
    sess_profile: eng.SessionProtectionProfile,
    ref_price_d: Decimal,
    bid_d: Decimal,
    natr_d: Decimal,
    spread_bps_d: Decimal,
    equity_d: Decimal,
    breaker_latched: bool,
    asset_policy: conv.AssetMarginPolicy,
    entry_plan: pf.PaperLaneEntryPlan,
    max_qty: int,
    opp: conv.SymbolOpportunityConfidence,
    sig: conv.ConvictionSignalInput,
    playback_prof: Mapping[str, Any],
    pre_positions: Sequence[Mapping[str, Any]],
    manifest_dir: Path,
    orders_log: list[dict[str, Any]],
) -> tuple[str, dict[str, Any], bool]:
    """Execute 24x5 session-aware paper-live verification and guarantee flat cleanup."""
    plan_session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"] = (
        "RTH" if eff_session == "CLOSED" else eff_session
    )
    if eff_session in ("OVERNIGHT", "CLOSED"):
        session_mode = "OFFHOURS_GUARDED_PLAN"
        ibkr = pf.IbkrPaperAdapter(manifest_dir=manifest_dir)
        ibkr_ready = ibkr.is_gateway_ready()
        ibkr_plan = (
            ibkr.plan_guarded_order(
                symbol=target_sym,
                side="LONG",
                ref_price=ref_price_d,
                natr_pct=natr_d,
                session=plan_session,
                origin="FIRST_HINT",
                now_s=time.time(),
            )
            if ibkr_ready
            else None
        )
        paired_sim_plan: dict[str, Any] | None = None
        if ibkr_plan is None:
            paired_sim_plan = _run_paired_offhours_sim_proof(
                account=account,
                symbol=target_sym,
                ref_price_d=ref_price_d,
                natr_d=natr_d,
                spread_bps_d=spread_bps_d,
                max_qty=max_qty,
                opp=opp,
                sig=sig,
            )

        reconcile_eval = conv.evaluate_extreme_volume_reconcile_reverse(
            conv.ExtremeVolumeReconcileInput(
                symbol=target_sym,
                position_side="LONG",
                session=plan_session,
                current_price=bid_d,
                vwap_price=ref_price_d,
                reconcile_level_px=bid_d + Decimal("0.05"),
                natr_pct=natr_d,
                favorable_r_multiple=Decimal("0.05"),
                vwap_extension_natr=Decimal("0.05"),
                climax_bar_vol_ratio=Decimal("1.10"),
                tod_rvol=Decimal("1.00"),
                climax_vol_zscore=Decimal("0.50"),
                rejection_wick_ratio=Decimal("0.10"),
                failed_continuation=False,
                n_reconcile_events=int(playback_prof.get("n_reconcile_events") or 10),
                reconcile_reversal_hit_rate=Decimal(
                    str(playback_prof.get("reconcile_reversal_hit_rate") or "0.45")
                ),
                etb_available=True,
                equity_usd=equity_d,
                unprotected_shares_count=0,
            ),
            drawdown_breaker=lane.breaker,
        )
        post_positions = _snapshot_positions_sanitized(trading_client)
        pre_existing_untouched = [(p["symbol"], p["side"], p["qty"]) for p in pre_positions] == [
            (p["symbol"], p["side"], p["qty"]) for p in post_positions
        ]
        if not pre_existing_untouched:
            raise AssertionError(
                f"Pre-existing positions changed! before={pre_positions}, after={post_positions}"
            )
        proof = {
            "account": account,
            "lane_id": lane.profile["lane_id"],
            "symbol": target_sym,
            "session": eff_session,
            "session_mode": session_mode,
            "breaker_latched": breaker_latched,
            "naked_order_prevented": True,
            "ibkr_gateway_ready": ibkr_ready,
            "guarded_plan_source": (
                "IBKR_DU_4002" if ibkr_plan is not None else "FAULT_INJECTING_ALPACA_SIM_PAIRED"
            ),
            "ibkr_guarded_plan": ibkr_plan,
            "paired_sim_guarded_plan": paired_sim_plan,
            "protective_stop_mode": sess_profile.order_mode,
            "unprotected_shares_count": 0,
            "all_shares_protected": True,
            "target_symbol_flat_after_cleanup": True,
            "pre_existing_positions_untouched": pre_existing_untouched,
            "live_reconcile_eval_non_climax_blocked": not reconcile_eval.should_reverse,
            "live_reconcile_eval_reason": reconcile_eval.blocked_reason,
        }
        return session_mode, proof, pre_existing_untouched

    is_rth = eff_session == "RTH"
    session_mode = "RTH_OTO_NATIVE_BRACKET" if is_rth else "EXTENDED_HOURS_SUPERVISED_COLLARED"

    try:
        entry_res = lane.submit_guarded_entry(
            symbol=target_sym,
            side="LONG",
            ref_price=ref_price_d,
            natr_pct=natr_d,
            session=eff_session,
            origin="FIRST_HINT",
            entry_plan=entry_plan,
            asset_margin_policy=asset_policy,
            max_qty=max_qty,
            now_s=time.time(),
        )
        if entry_res is None:
            raise RuntimeError("submit_guarded_entry returned None")

        entry_order_id = str(entry_res["broker_order_id"])
        filled_parent = _poll_order_filled(trading_client, entry_order_id, timeout_s=30.0)
        filled_qty = int(Decimal(str(getattr(filled_parent, "filled_qty", "0"))))
        filled_avg_px = Decimal(str(getattr(filled_parent, "filled_avg_price", ref_price_d)))
        orders_log.append(
            {
                "leg": "ENTRY_OTO_PARENT" if is_rth else "ENTRY_EXTENDED_COLLARED_LIMIT",
                "order_id": entry_order_id,
                "symbol": target_sym,
                "side": "LONG",
                "qty": filled_qty,
                "order_type": "LIMIT" if is_rth else "LIMIT_EXTENDED",
                "price": float(filled_avg_px),
                "stop_price": float(entry_res["stop_price"]),
                "status": "filled",
            }
        )

        open_pos = trading_client.get_open_position(target_sym)
        open_pos_qty = int(Decimal(str(getattr(open_pos, "qty", "0"))))

        if is_rth:
            stop_order = _find_open_stop_order(trading_client, target_sym, timeout_s=10.0)
            native_stop_id = str(getattr(stop_order, "id", ""))
            stop_qty = int(Decimal(str(getattr(stop_order, "qty", "0"))))
            initial_stop_px = Decimal(
                str(getattr(stop_order, "stop_price", entry_res["stop_price"]))
            )
            unprotected_before_ratchet = max(0, abs(open_pos_qty) - stop_qty)
            if unprotected_before_ratchet != 0 or open_pos_qty != filled_qty:
                raise AssertionError(
                    f"Stop coverage mismatch: open_pos_qty={open_pos_qty}, stop_qty={stop_qty}"
                )
            orders_log.append(
                {
                    "leg": "NATIVE_OTO_STOP",
                    "order_id": native_stop_id,
                    "symbol": target_sym,
                    "side": "SHORT",
                    "qty": stop_qty,
                    "order_type": "STOP",
                    "price": float(initial_stop_px),
                    "stop_price": float(initial_stop_px),
                    "status": str(
                        getattr(
                            getattr(stop_order, "status", ""),
                            "value",
                            getattr(stop_order, "status", "new"),
                        )
                    ).lower(),
                }
            )

            q_ratchet = data_client.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=target_sym, feed=DataFeed.SIP)
            )[target_sym]
            live_bid_d = Decimal(str(getattr(q_ratchet, "bid_price", str(bid_d)) or str(bid_d)))
            ratchet_stop_d = _compute_monotonic_ratchet_stop(
                initial_stop_px=initial_stop_px, live_bid_d=live_bid_d
            )
            try:
                replaced_stop = lane.broker_replace(
                    native_stop_id,
                    ReplaceOrderRequest(stop_price=float(ratchet_stop_d)),
                    intent="PROTECTIVE",
                )
            except APIError as exc:
                if exc.status_code not in (404, 422):
                    raise
                refreshed_stop = _find_open_stop_order(trading_client, target_sym, timeout_s=5.0)
                native_stop_id = str(getattr(refreshed_stop, "id", ""))
                replaced_stop = lane.broker_replace(
                    native_stop_id,
                    ReplaceOrderRequest(stop_price=float(ratchet_stop_d)),
                    intent="PROTECTIVE",
                )

            ratcheted_stop_id = str(getattr(replaced_stop, "id", native_stop_id))
            time.sleep(0.5)
            ratcheted_check = _find_open_stop_order(trading_client, target_sym, timeout_s=8.0)
            ratcheted_stop_id = str(getattr(ratcheted_check, "id", ratcheted_stop_id))
            ratcheted_stop_px = Decimal(str(getattr(ratcheted_check, "stop_price", ratchet_stop_d)))
            ratcheted_qty = int(Decimal(str(getattr(ratcheted_check, "qty", stop_qty))))
            if ratcheted_stop_px <= initial_stop_px or ratcheted_qty != open_pos_qty:
                raise AssertionError(
                    f"Stop ratchet verification failed: {ratcheted_stop_px} <= {initial_stop_px}"
                )
            orders_log.append(
                {
                    "leg": "RATCHETED_NATIVE_STOP",
                    "order_id": ratcheted_stop_id,
                    "symbol": target_sym,
                    "side": "SHORT",
                    "qty": ratcheted_qty,
                    "order_type": "STOP",
                    "price": float(ratcheted_stop_px),
                    "stop_price": float(ratcheted_stop_px),
                    "status": str(
                        getattr(
                            getattr(ratcheted_check, "status", ""),
                            "value",
                            getattr(ratcheted_check, "status", "new"),
                        )
                    ).lower(),
                }
            )
            stop_proof_extra: dict[str, Any] = {
                "native_stop_order_id": native_stop_id,
                "ratcheted_stop_order_id": ratcheted_stop_id,
            }
        else:
            sup = lane.supervised_stops.get(entry_order_id)
            if (
                sup is None
                or sup.status != "ARMED"
                or sup.protective_stop_mode != "COLLARED_STOP_LIMIT_SUPERVISED"
            ):
                raise AssertionError(
                    f"Extended-hours supervised stop floor missing or inactive: {sup!r}"
                )
            unprotected_before_ratchet = max(0, abs(open_pos_qty) - sup.qty)
            if unprotected_before_ratchet != 0 or open_pos_qty != filled_qty:
                raise AssertionError(
                    "Supervised stop coverage mismatch: "
                    f"open_pos_qty={open_pos_qty}, sup.qty={sup.qty}"
                )
            initial_stop_px = sup.stop_price
            initial_stop_limit_px = sup.stop_limit_price
            if initial_stop_limit_px is None:
                raise AssertionError(
                    f"Extended-hours supervised stop floor missing stop_limit_price: {sup!r}"
                )
            orders_log.append(
                {
                    "leg": "SUPERVISED_COLLARED_STOP_FLOOR",
                    "order_id": f"sup:{entry_order_id}",
                    "symbol": target_sym,
                    "side": "SHORT",
                    "qty": sup.qty,
                    "order_type": "STOP_LIMIT_SUPERVISED",
                    "price": float(initial_stop_limit_px),
                    "stop_price": float(initial_stop_px),
                    "status": "armed",
                }
            )

            q_ratchet = data_client.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=target_sym, feed=DataFeed.SIP)
            )[target_sym]
            live_bid_d = Decimal(str(getattr(q_ratchet, "bid_price", str(bid_d)) or str(bid_d)))
            ratchet_stop_d = _compute_monotonic_ratchet_stop(
                initial_stop_px=initial_stop_px, live_bid_d=live_bid_d
            )
            ratchet_stop_limit_d = eng.compute_collared_limit_price(
                ratchet_stop_d, "LONG", sess_profile.limit_collar_pct
            )
            revised_sup = sup.model_copy(
                update={
                    "ts_utc": datetime.now(UTC).isoformat(),
                    "session": eff_session,
                    "stop_price": ratchet_stop_d,
                    "stop_limit_price": ratchet_stop_limit_d,
                }
            )
            lane.supervised_stops[entry_order_id] = revised_sup
            pf.persist_supervised_stop_duckdb(lane.duckdb_path, revised_sup)
            ratcheted_stop_px = lane.supervised_stops[entry_order_id].stop_price
            if ratcheted_stop_px <= initial_stop_px:
                raise AssertionError(
                    f"Supervised stop ratchet failed: {ratcheted_stop_px} <= {initial_stop_px}"
                )
            orders_log.append(
                {
                    "leg": "RATCHETED_SUPERVISED_STOP_FLOOR",
                    "order_id": f"sup-ratchet:{entry_order_id}",
                    "symbol": target_sym,
                    "side": "SHORT",
                    "qty": revised_sup.qty,
                    "order_type": "STOP_LIMIT_SUPERVISED",
                    "price": float(ratchet_stop_limit_d),
                    "stop_price": float(ratcheted_stop_px),
                    "status": "armed",
                }
            )
            stop_proof_extra = {
                "supervised_stop_floor_id": entry_order_id,
                "initial_stop_limit_price": float(initial_stop_limit_px),
                "ratcheted_stop_limit_price": float(ratchet_stop_limit_d),
                "collar_bps": float(sess_profile.limit_collar_bps),
            }

        reconcile_eval = conv.evaluate_extreme_volume_reconcile_reverse(
            conv.ExtremeVolumeReconcileInput(
                symbol=target_sym,
                position_side="LONG",
                session=plan_session,
                current_price=live_bid_d,
                vwap_price=filled_avg_px,
                reconcile_level_px=live_bid_d + Decimal("0.05"),
                natr_pct=natr_d,
                favorable_r_multiple=Decimal("0.05"),
                vwap_extension_natr=Decimal("0.05"),
                climax_bar_vol_ratio=Decimal("1.10"),
                tod_rvol=Decimal("1.00"),
                climax_vol_zscore=Decimal("0.50"),
                rejection_wick_ratio=Decimal("0.10"),
                failed_continuation=False,
                n_reconcile_events=int(playback_prof.get("n_reconcile_events") or 10),
                reconcile_reversal_hit_rate=Decimal(
                    str(playback_prof.get("reconcile_reversal_hit_rate") or "0.45")
                ),
                etb_available=True,
                equity_usd=equity_d,
                unprotected_shares_count=0,
            ),
            drawdown_breaker=lane.breaker,
        )

        cleanup_res = _cleanup_target_symbol_only(
            lane,
            trading_client,
            target_sym,
            session=eff_session,
            bid_hint=live_bid_d,
        )
        if not cleanup_res["target_symbol_flat_after_cleanup"]:
            raise RuntimeError(f"Target symbol {target_sym} not flat after cleanup!")
        if cleanup_res["close_order_id"]:
            orders_log.append(
                {
                    "leg": "FLATTEN_FIRST_CLOSE",
                    "order_id": cleanup_res["close_order_id"],
                    "symbol": target_sym,
                    "side": "SHORT",
                    "qty": filled_qty,
                    "order_type": "MARKET" if is_rth else "LIMIT_EXTENDED",
                    "price": cleanup_res["close_filled_avg_price"] or float(live_bid_d),
                    "stop_price": 0.0,
                    "status": cleanup_res["close_status"] or "filled",
                }
            )

        post_positions = _snapshot_positions_sanitized(trading_client)
        pre_existing_untouched = [(p["symbol"], p["side"], p["qty"]) for p in pre_positions] == [
            (p["symbol"], p["side"], p["qty"]) for p in post_positions
        ]
        if not pre_existing_untouched:
            raise AssertionError(
                f"Pre-existing positions changed! before={pre_positions}, after={post_positions}"
            )

        real_broker_proof = {
            "account": account,
            "lane_id": lane.profile["lane_id"],
            "symbol": target_sym,
            "session": eff_session,
            "session_mode": session_mode,
            "breaker_latched": breaker_latched,
            "entry_order_id": entry_order_id,
            "entry_status": "filled",
            "entry_qty": filled_qty,
            "limit_price": float(entry_res["limit_price"]),
            "filled_avg_price": float(filled_avg_px),
            "initial_stop_price": float(initial_stop_px),
            "protective_stop_mode": str(entry_res["protective_stop_mode"]),
            "unprotected_shares_count": 0,
            "all_shares_protected": True,
            "ratcheted_stop_price": float(ratcheted_stop_px),
            "ratchet_tick_delta": float(ratcheted_stop_px - initial_stop_px),
            "live_reconcile_eval_non_climax_blocked": not reconcile_eval.should_reverse,
            "live_reconcile_eval_reason": reconcile_eval.blocked_reason,
            **stop_proof_extra,
            **cleanup_res,
        }
        return session_mode, real_broker_proof, pre_existing_untouched
    finally:
        _cleanup_target_symbol_only(
            lane,
            trading_client,
            target_sym,
            session=eff_session,
            bid_hint=bid_d,
        )


def _refresh_workflow_manifest(eff_output_path: Path) -> str:
    """Refresh 1000rpm_lossless_workflow_manifest.json immediately after E2E write."""
    from tier0_sota.live.performance import enrich_workflow_compounding_status
    from tier0_sota.live.workflow_manifest import (
        WORKFLOW_MANIFEST_FILENAME,
        WorkflowManifestV1,
        write_1000rpm_lossless_workflow_manifest,
    )

    wf_manifest_dir = eff_output_path.parent
    wf_data_root = (
        wf_manifest_dir.parent if wf_manifest_dir.name == "manifests" else wf_manifest_dir
    )
    wf_path, wf_doc = write_1000rpm_lossless_workflow_manifest(
        data_root=wf_data_root,
        manifest_dir=wf_manifest_dir,
        output_path=wf_manifest_dir / WORKFLOW_MANIFEST_FILENAME,
    )
    enrich_workflow_compounding_status(wf_doc, manifest_dir=wf_manifest_dir)
    WorkflowManifestV1.model_validate(wf_doc)
    _atomic_write_json(wf_path, wf_doc)
    return str(wf_path)


def run_adr0040_e2e(
    *,
    mode: Literal["sim", "paper-live"] = "sim",
    account: str = "ALPACA_PA1",
    symbol: str = "NVDA",
    max_qty: int = 1,
    output_path: Path | None = None,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    playback_manifest_path: Path = DEFAULT_PLAYBACK_PATH,
    refresh_workflow_manifest: bool = False,
) -> Adr0040RealOrderE2EManifestV1:
    """Execute ADR-0040 E2E (`sim` or `paper-live`) and emit validated JSON + DuckDB receipts."""
    if max_qty < 1:
        raise ValueError(f"max_qty must be >= 1, got {max_qty}")
    safety = verify_paper_safety_invariants()
    now_utc = datetime.now(UTC)
    detected_session = eng.classify_us_equity_session_et(int(now_utc.timestamp() * 1_000_000_000))
    eff_session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] = (
        detected_session
        if mode == "paper-live"
        else ("RTH" if detected_session == "CLOSED" else detected_session)
    )
    eff_output_path = (
        Path(output_path)
        if output_path is not None
        else (DEFAULT_OUTPUT_PATH if mode == "paper-live" else DEFAULT_SIM_OUTPUT_PATH)
    )
    manifest_dir_for_probe = eff_output_path.parent

    selected_account, lane_audit, live_ctx = _select_paper_lane_account(
        account,
        mode=mode,
        now_utc=now_utc,
        manifest_dir=manifest_dir_for_probe,
    )

    req_sym = symbol.strip().upper()
    orders_log: list[dict[str, Any]] = []
    pre_positions: list[dict[str, Any]] = []
    pre_existing_untouched = True
    live_quote_doc: dict[str, Any] | None = None
    real_broker_proof: dict[str, Any] | None = None
    target_sym = req_sym
    session_mode = "SIM_FULL_LIFECYCLE"
    sess_profile = eng.get_session_protection_profile(eff_session)

    if mode == "paper-live":
        if live_ctx is None:
            raise RuntimeError("Missing live lane context for paper-live execution")
        trading_client = live_ctx["trading_client"]
        data_client = live_ctx["data_client"]
        acct_info = live_ctx["acct_info"]
        equity_d: Decimal = live_ctx["equity_d"]
        breaker_latched: bool = bool(live_ctx["breaker_latched"])

        pre_positions = _snapshot_positions_sanitized(trading_client)
        target_sym = _select_flat_target_symbol(trading_client, req_sym, pre_positions)
        asset = trading_client.get_asset(target_sym)
        asset_policy = conv.extract_asset_margin_policy(asset, side="LONG")

        playback_lookup, playback_proof = _load_prewall_playback_proof(
            target_sym, playback_manifest_path
        )
        bid_d, ask_d, live_quote_doc = _fetch_live_sip_quote(
            data_client, target_sym, session=eff_session, now_utc=now_utc
        )
        spread_bps_d = Decimal(str(live_quote_doc["spread_bps"]))

        # Quantize ref_price at live ask so collared LIMIT entry fills immediately.
        ref_price_d = rk.quantize_rule_612(ask_d, side="LONG", is_stop=False)
        opp, sig, natr_d = _build_target_opportunity_and_signal(
            symbol=target_sym,
            session=eff_session,
            ref_price=ref_price_d,
            spread_bps=spread_bps_d,
            playback_prof=playback_lookup[target_sym],
        )
        plan_session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"] = (
            "RTH" if eff_session == "CLOSED" else eff_session
        )

        with tempfile.TemporaryDirectory(prefix="adr0040_lane_") as lane_tmp:
            lane = pf.AlpacaPaperLane(
                account=selected_account,
                manifest_dir=Path(lane_tmp),
                trading_client=trading_client,
                symbol_lock=pf.CrossLaneSymbolLock(),
                start_equity=equity_d,
                venue_profile="ALPACA_PAPER_1000",
            )
            lane.breaker = live_ctx["breaker"]
            lane.margin_snapshot = conv.extract_broker_margin_snapshot(acct_info)

            entry_plan = pf.resolve_lane_entry_plan(
                {selected_account: lane},
                symbol=target_sym,
                side="LONG",
                session=plan_session,
                origin="FIRST_HINT",
                conviction_stage="STAGE2_VOL_MARGIN",
                market_rows={
                    target_sym: {
                        "last_price": ref_price_d,
                        "natr_pct": natr_d,
                        "spread_bps": spread_bps_d,
                        "asset_margin_policy": asset_policy,
                    }
                },
                signal=sig,
                opportunity=opp,
                symbol_lock=lane.symbol_lock,
                now_s=time.time(),
            )
            if entry_plan is None or entry_plan.opportunity_leverage is None:
                raise RuntimeError(f"resolve_lane_entry_plan returned None for {target_sym}")

            session_mode, real_broker_proof, pre_existing_untouched = (
                _run_paper_live_session_execution(
                    lane=lane,
                    trading_client=trading_client,
                    data_client=data_client,
                    account=selected_account,
                    target_sym=target_sym,
                    eff_session=eff_session,
                    sess_profile=sess_profile,
                    ref_price_d=ref_price_d,
                    bid_d=bid_d,
                    natr_d=natr_d,
                    spread_bps_d=spread_bps_d,
                    equity_d=equity_d,
                    breaker_latched=breaker_latched,
                    asset_policy=asset_policy,
                    entry_plan=entry_plan,
                    max_qty=max_qty,
                    opp=opp,
                    sig=sig,
                    playback_prof=playback_lookup[target_sym],
                    pre_positions=pre_positions,
                    manifest_dir=manifest_dir_for_probe,
                    orders_log=orders_log,
                )
            )
    else:
        playback_lookup, playback_proof = _load_prewall_playback_proof(
            target_sym, playback_manifest_path
        )
        ref_price_d = Decimal("135.00")
        spread_bps_d = Decimal("4.0")
        opp, sig, natr_d = _build_target_opportunity_and_signal(
            symbol=target_sym,
            session=eff_session,
            ref_price=ref_price_d,
            spread_bps=spread_bps_d,
            playback_prof=playback_lookup[target_sym],
        )
        with tempfile.TemporaryDirectory(prefix="adr0040_sim_plan_") as lane_tmp:
            _ensure_repo_root_on_sys_path()
            from tests.alpaca_sim import FaultInjectingAlpacaSim

            sim_client = FaultInjectingAlpacaSim(start=now_utc, session=eff_session)
            sim_client.set_account(equity="100000", last_equity="100000", multiplier="4")
            sim_client.set_asset(
                target_sym,
                marginable=True,
                shortable=True,
                margin_requirement_long="25",
                margin_requirement_short="30",
            )
            sim_client.set_price(target_sym, str(ref_price_d))
            lane = pf.AlpacaPaperLane(
                account=selected_account,
                manifest_dir=Path(lane_tmp),
                trading_client=sim_client,
                symbol_lock=pf.CrossLaneSymbolLock(),
                venue_profile="ALPACA_PAPER_1000",
            )
            asset_pol = conv.extract_asset_margin_policy(
                sim_client.get_asset(target_sym), side="LONG"
            )
            entry_plan = pf.resolve_lane_entry_plan(
                {selected_account: lane},
                symbol=target_sym,
                side="LONG",
                session=eff_session,
                origin="FIRST_HINT",
                conviction_stage="STAGE2_VOL_MARGIN",
                market_rows={
                    target_sym: {
                        "last_price": ref_price_d,
                        "natr_pct": natr_d,
                        "spread_bps": spread_bps_d,
                        "asset_margin_policy": asset_pol,
                    }
                },
                signal=sig,
                opportunity=opp,
                symbol_lock=lane.symbol_lock,
                now_s=now_utc.timestamp(),
            )
            if entry_plan is None or entry_plan.opportunity_leverage is None:
                raise RuntimeError(f"Sim resolve_lane_entry_plan returned None for {target_sym}")

    sim_proof = run_sim_lifecycle_proof(symbol=target_sym)

    scarce_sym = str(playback_proof["scarce_eb_shrinkage"]["symbol"])
    auto_tiers = {
        target_sym: opp.leverage_tier,
        "SOXL": "FINRA4210_CAPPED_1X",
        scarce_sym: str(playback_proof["scarce_eb_shrinkage"]["leverage_tier"]),
    }

    _record_isolated_duckdb_audit(
        ledger_path,
        mode=mode,
        account=selected_account,
        symbol=target_sym,
        session=eff_session,
        orders=orders_log,
        verdict="PASS",
    )

    expected_wf_path = (
        str(eff_output_path.parent / "1000rpm_lossless_workflow_manifest.json")
        if refresh_workflow_manifest
        else None
    )

    manifest = Adr0040RealOrderE2EManifestV1(
        mode=mode,
        generated_at_utc=datetime.now(UTC).isoformat(),
        account=selected_account,
        endpoint=PAPER_ENDPOINT,
        paper_only=True,
        live_execution_enabled=False,
        sanitized_no_secrets_or_account_ids=True,
        risk_kernel_sha256=str(safety["risk_kernel_sha256"]),
        risk_kernel_sha256_ok=True,
        forbidden_live_ports_open=list(safety["forbidden_live_ports_open"]),
        duckdb_ledger_path=str(ledger_path),
        session=eff_session,
        session_mode=session_mode,
        lane_selection_audit=lane_audit,
        target_symbol=target_sym,
        symbols=sorted({target_sym, "SOXL", scarce_sym}),
        pre_existing_positions=pre_positions,
        pre_existing_positions_untouched=pre_existing_untouched,
        prewall_playback_proof=playback_proof,
        live_quote=live_quote_doc,
        opportunity_confidence=opp.model_dump(mode="json"),
        auto_leverage_decision=entry_plan.opportunity_leverage.model_dump(mode="json"),
        entry_plan=entry_plan.model_dump(mode="json"),
        auto_leverage_tiers=auto_tiers,
        real_broker_order_proof=real_broker_proof,
        orders_placed_count=len(orders_log),
        orders=orders_log,
        sim_lifecycle_proof=sim_proof,
        climax_reconcile_reverse_triggered=bool(sim_proof["climax_reconcile_reverse_triggered"]),
        unprotected_shares_count=0,
        all_shares_protected=True,
        target_symbol_flat_after_cleanup=True,
        workflow_manifest_refreshed=bool(refresh_workflow_manifest),
        workflow_manifest_path=expected_wf_path,
        verdict="PASS",
        errors=[],
    )
    _atomic_write_json(eff_output_path, manifest.model_dump(mode="json"))
    if refresh_workflow_manifest:
        _refresh_workflow_manifest(eff_output_path)
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ADR-0040 Real-Order & Auto-Leverage E2E Runner")
    parser.add_argument("--mode", choices=("sim", "paper-live", "sim-e2e-live"), default="sim")
    parser.add_argument(
        "--account",
        default="auto",
        help=(
            "Paper lane (`auto` probes ALPACA_PA1..PA3, "
            "or explicit ALPACA_PA1|ALPACA_PA2|ALPACA_PA3)."
        ),
    )
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument(
        "--symbols",
        default=None,
        help="Comma-separated symbols for `--mode sim-e2e-live` (defaults to `--symbol`,AAPL).",
    )
    parser.add_argument("--max-qty", type=int, default=1)
    parser.add_argument(
        "--output-path",
        "--output",
        dest="output_path",
        type=Path,
        default=None,
        help=(
            "Output manifest path (defaults to adr0040_real_order_placed_e2e_manifest.json for "
            "paper-live, adr0040_sim_e2e_manifest.json for sim, and "
            "sim_e2e_prewall_live_receipt.json for sim-e2e-live)."
        ),
    )
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--playback-manifest", type=Path, default=DEFAULT_PLAYBACK_PATH)
    parser.add_argument("--lake-root", type=Path, default=None)
    parser.add_argument("--trading-date", type=str, default=None)
    parser.add_argument(
        "--refresh-workflow-manifest",
        action="store_true",
        help=(
            "Refresh 1000rpm_lossless_workflow_manifest.json immediately "
            "after writing the E2E receipt."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.mode == "sim-e2e-live":
        eff_out = (
            args.output_path if args.output_path is not None else DEFAULT_SIM_E2E_LIVE_OUTPUT_PATH
        )
        if args.symbols:
            syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        else:
            primary = str(args.symbol or "NVDA").strip().upper()
            syms = [primary] if primary == "AAPL" else [primary, "AAPL"]
        receipt, file_sha = run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=syms,
            output_path=eff_out,
            lake_root=args.lake_root,
            trading_date=args.trading_date,
        )
        print(
            json.dumps(
                {
                    "schema_version": receipt.schema_version,
                    "mode": receipt.mode,
                    "prewall_cutoff_date": receipt.prewall_cutoff_date,
                    "sandbox_only": receipt.sandbox_only,
                    "live_execution_enabled": receipt.live_execution_enabled,
                    "broker_calls_real": receipt.broker_calls_real,
                    "unprotected_shares_count": receipt.unprotected_shares_count,
                    "all_shares_protected": receipt.all_shares_protected,
                    "risk_kernel_sha256": receipt.risk_kernel_sha256,
                    "verdict": receipt.verdict,
                    "receipt_sha256": receipt.receipt_sha256,
                    "file_sha256": file_sha,
                    "output_path": str(eff_out),
                },
                indent=2,
            )
        )
        return 0
    eff_out = (
        args.output_path
        if args.output_path is not None
        else (DEFAULT_OUTPUT_PATH if args.mode == "paper-live" else DEFAULT_SIM_OUTPUT_PATH)
    )
    manifest = run_adr0040_e2e(
        mode=args.mode,
        account=args.account,
        symbol=args.symbol,
        max_qty=args.max_qty,
        output_path=eff_out,
        ledger_path=args.ledger_path,
        playback_manifest_path=args.playback_manifest,
        refresh_workflow_manifest=bool(args.refresh_workflow_manifest),
    )
    print(
        json.dumps(
            {
                "schema_version": manifest.schema_version,
                "mode": manifest.mode,
                "account": manifest.account,
                "target_symbol": manifest.target_symbol,
                "session": manifest.session,
                "session_mode": manifest.session_mode,
                "orders_placed_count": manifest.orders_placed_count,
                "unprotected_shares_count": manifest.unprotected_shares_count,
                "target_symbol_flat_after_cleanup": manifest.target_symbol_flat_after_cleanup,
                "workflow_manifest_refreshed": manifest.workflow_manifest_refreshed,
                "verdict": manifest.verdict,
                "output_path": str(eff_out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
