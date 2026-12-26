"""Unified 1000 RPM Lossless Workflow Manifest schema, fail-closed builder & atomic writer.

Synthesizes ``tier0.1000rpm-lossless-workflow.v1`` strictly from in-process SSOT
(``engine.py`` + ``risk.py`` SHA-256) and local Disk-Z manifests with zero network/HTTP/broker
calls (compliant with ``rules/zero_self_invention.yml``).
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tier0_sota import engine as eng
from tier0_sota import risk as rk
from tier0_sota.live import paper_farm as pf
from tier0_sota.live.compounding_feedback import atomic_write_json, read_json_retry

WORKFLOW_MANIFEST_SCHEMA = "tier0.1000rpm-lossless-workflow.v1"
WORKFLOW_MANIFEST_FILENAME = "1000rpm_lossless_workflow_manifest.json"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_MAX_FUTURE_CLOCK_SKEW_SECS = 60.0

_DEFAULT_RISK_PATH = Path(__file__).resolve().parents[1] / "risk.py"
_ALPACA_PAPER_LANE_IDS: dict[str, str] = {
    "ALPACA_PA1": "L1_ORB_BURST",
    "ALPACA_PA2": "L2_STRUCTURAL_TREND",
    "ALPACA_PA3": "L3_AVWAP_TIGHT_LOCK",
}
_OPENBB_FINOS_BINDINGS: dict[str, str] = {
    "finos_workspace_url": "http://127.0.0.1:11420/",
    "openbb_widgets_url": "http://127.0.0.1:16900/widgets.json",
    "live_tier1_endpoint": "http://127.0.0.1:16900/tier0/live-tier1-stream",
    "paper_farm_endpoint": "http://127.0.0.1:16900/tier0/paper-farm-live",
    "duckdb_ui_url": "http://127.0.0.1:4213/",
    "caddy_manifests_url": "http://127.0.0.1:18793/",
}
_CORE_RUNTIME_KEYS: tuple[str, ...] = (
    "live_lossless_coverage",
    "paper_lossless_coverage",
    "live_execution_status",
    "paper_execution_status",
)
_OPTIONAL_RUNTIME_KEYS: tuple[str, ...] = (
    "live_promotion_state",
    "live_account_tier1_telemetry",
    "live_lane_performance",
    "paper_performance",
    "ibkr_status",
    "tv_compounding_manifest",
    "staged_tv_presets",
    "whole_market_movers",
    "grand_market_ranking",
    "multi_interval_sota_decision",
    "h119_prewall_dossier",
    "nonstop_compounding_loop",
    "adr0040_real_order_e2e",
)
_DEFAULT_MTF_INTERVALS: tuple[str, ...] = ("1m", "5m", "15m", "1h", "1D")
_QUALITY_TIER_KEYS: tuple[str, ...] = (
    "TIER_1_MEGA_FLAGSHIP_LIQUID",
    "TIER_2_MID_INSTITUTIONAL_LIQUID",
    "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
    "UNCLASSIFIED",
)
_CONFIDENCE_TIER_KEYS: tuple[str, ...] = (
    "DECISIVE_TIER_S",
    "CONFIDENT_TIER_A",
    "MICRO_WATCH",
    "DISARMED_FALSE_ALARM",
)
_AUTO_LEVERAGE_TIER_KEYS: tuple[str, ...] = (
    "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
    "STANDARD_CONVICTION",
    "SCARCE_OR_LOW_CONFIDENCE",
)


class SessionInfoV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    active_session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"]
    order_mode: Literal["STOP_MARKET", "STOP_LIMIT"]
    limit_collar_bps: float
    outside_rth: bool
    calendar_consistent: bool
    calendar_source: Literal["upstream", "fallback"]
    offhours_exit_note: str


class AccountRateUtilizationV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    account: str
    environment: Literal["LIVE", "PAPER"]
    lane_id: str | None = None
    venue_profile: str
    ready: bool
    max_rpm: int
    exit_reserve_rpm: int
    entry_modify_rpm_budget: int
    used_rpm_60s: int | None = None
    utilization_pct: float | None = None
    telemetry_available: bool
    broker_ratelimit_limit: int | None = None
    broker_ratelimit_remaining: int | None = None
    utilization_vs_broker_limit_pct: float | None = None


class VenuesBudgetSummaryV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    live_profile: str
    live_max_rpm: int
    live_exit_reserve_rpm: int
    live_used_rpm_60s: int | None = None
    live_utilization_pct: float | None = None
    live_broker_ratelimit_limit: int | None = None
    live_broker_ratelimit_remaining: int | None = None
    live_utilization_vs_broker_limit_pct: float | None = None
    live_rpm_governor_mode: str | None = None
    live_rate_limit_tier_mismatch: bool = False
    paper_alpaca_profile: str
    paper_ibkr_profile: str
    paper_combined_max_rpm: int
    paper_combined_exit_reserve_rpm: int
    paper_alpaca_used_rpm_60s: int | None = None
    paper_alpaca_utilization_pct: float | None = None
    ibkr_gateway_ready: bool
    per_account: dict[str, AccountRateUtilizationV1]


class AutoGainLockTiersV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    be_fee_protected_count: int
    tier_0_initial_count: int
    tier_1_be_fee_count: int
    tier_2_1r_lock_count: int
    tier_3_2r_lock_count: int
    tier_4_3r_lock_count: int
    r_lock_thresholds: dict[str, dict[str, float]]


class ProtectedPositionSummaryV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    environment: Literal["LIVE", "PAPER"]
    account: str
    symbol: str
    side: Literal["LONG", "SHORT"]
    qty: float
    entry_price: float | None = None
    initial_stop: float | None = None
    active_stop: float | None = None
    peak_favorable_px: float | None = None
    lock_tier: int
    be_fee_protected: bool
    trailing_schedule: str
    execution_mechanism: str
    coverage_mode: str
    fast_sell_armed: bool = False
    peak_reverse_armed: bool = False
    reverse_trigger_px: float | None = None
    rapid_reentry_ready: bool = False
    reentry_eligible_after_utc: str | None = None
    adverse_below_entry_cut_armed: bool = False
    adverse_below_entry_trigger_px: float | None = None
    effective_non_noise_min_trail_pct: float | None = None
    protection_fault_code: str | None = None
    protection_fault_count: int = 0


class LosslessTrailingSummaryV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    be_fee_protected_count: int
    auto_gain_lock_tiers: AutoGainLockTiersV1
    protected_positions: list[ProtectedPositionSummaryV1]
    unprotected_shares_count: int
    all_shares_protected: bool
    reentry_cooldowns_active_count: int
    reentry_cooldowns: dict[str, dict[str, Any]]
    reverse_candidates_count: int
    auto_reverses_dispatched_total: int
    rapid_reentries_admitted_total: int
    reentry_cooldown_blocks_total: int
    adverse_below_entry_cuts_total: int = 0
    adverse_below_entry_armed_count: int = 0


class LaneCoverageSnapshotV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    available: bool
    stale: bool
    complete: bool
    environment: Literal["LIVE", "PAPER"]
    execution_status: str | None = None
    all_shares_protected: bool
    position_shares_total: int
    natively_protected_shares: int
    synthetically_supervised_shares: int
    native_stop_waiting_for_price_shares: int
    native_stop_waiting_source: Literal["explicit", "inferred_offhours_fault", "none"]
    unprotected_shares_count: int
    fractional_unprotected_qty: str
    entry_hold: dict[str, Any]
    protection_faults: dict[str, Any]


class CoverageSectionV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    live: LaneCoverageSnapshotV1
    paper: LaneCoverageSnapshotV1


class FeedEndpointTelemetryV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    feed: Literal["boats", "sip"]
    last_trade_utc: str | None = None
    age_secs: float | None = None
    active_in_session: bool
    reference_price: float | None = None
    source: str | None = None


class FeedsTelemetryV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    boats: FeedEndpointTelemetryV1
    sip: FeedEndpointTelemetryV1
    delta_bps: float | None = None
    delta_usd: float | None = None
    delta_status: Literal["COMPUTED", "UNAVAILABLE_SINGLE_FEED", "STALE"]
    streams_configured: list[str]
    openbb_finos_bindings: dict[str, str]


class TiersStateV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    tier1_protective: dict[str, Any]
    tier2_tv_half_auto: dict[str, Any]
    tier3_merit_gate: dict[str, Any]


class SourceManifestRefV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    path: str
    present: bool
    fresh: bool
    generated_at_utc: str | None = None
    age_secs: float | None = None
    schema_version: str | None = None


def _default_grand_ranking_track_policies() -> dict[str, dict[str, Any]]:
    return {
        "landscape_extreme_movers": {
            "lane_id": "L1_ORB_BURST",
            "account": "ALPACA_PA1",
            "venue_profile": "ALPACA_PAPER_1000",
            "max_rpm": 1000,
            "exit_reserve_rpm": 100,
            "ratchet_cadence_secs": 0.60,
            "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
            "size_cap_policy": "TIER_3_CAP_AND_LIVE_QTY_1",
            "unprotected_shares_count": 0,
        },
        "lossless_high_liq_mid_large_caps": {
            "lane_id": "L2_STRUCTURAL_TREND",
            "account": "ALPACA_PA2",
            "venue_profile": "ALPACA_PAPER_1000",
            "max_rpm": 1000,
            "exit_reserve_rpm": 100,
            "ratchet_cadence_secs": 0.75,
            "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
            "size_cap_policy": "SCALED_CASH_AND_SCARCITY_AUTO_LEVERAGE",
            "unprotected_shares_count": 0,
        },
        "mega_trend_mtf_unanimous": {
            "lane_id": "L1_ORB_BURST",
            "account": "ALPACA_PA1",
            "venue_profile": "ALPACA_PAPER_1000",
            "max_rpm": 1000,
            "exit_reserve_rpm": 100,
            "ratchet_cadence_secs": 0.60,
            "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
            "size_cap_policy": "MTF_5_OF_5_GATED_BY_LIQUIDITY",
            "unprotected_shares_count": 0,
        },
    }


class GrandRankingGainProtectV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    available: bool = False
    schema_version: str | None = None
    source: Literal["grand_market_ranking_manifest", "whole_market_movers", "unavailable"] = (
        "unavailable"
    )
    mega_trend_unanimous_count: int = Field(default=0, ge=0)
    landscape_extreme_movers_count: int = Field(default=0, ge=0)
    lossless_high_liq_mid_large_caps_count: int = Field(default=0, ge=0)
    landscape_rocket_cadence_secs: float = Field(default=0.60, gt=0.0)
    mid_large_cap_cadence_secs: float = Field(default=0.75, gt=0.0)
    exit_reserve_rpm: int = Field(default=100, ge=100)
    unprotected_shares_count: int = Field(default=0, ge=0)
    top_mega_trend_symbols: list[str] = Field(default_factory=list)
    top_landscape_extreme_symbols: list[str] = Field(default_factory=list)
    top_high_liq_mid_large_symbols: list[str] = Field(default_factory=list)
    per_track_policies: dict[str, dict[str, Any]] = Field(
        default_factory=_default_grand_ranking_track_policies
    )


class DecisionQualityScarcitySummaryV1(BaseModel):
    """Typed fail-closed Decision-Making Quality Under Scarcity summary (ADR-0041)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    live_active_slots_count: int = Field(default=0, ge=0)
    paper_active_slots_count: int = Field(default=0, ge=0)
    total_active_slots_count: int = Field(default=0, ge=0)
    live_rpm_budget_max: int = Field(default=1000, ge=0)
    live_rpm_entry_modify_budget: int = Field(default=900, ge=0)
    live_rpm_exit_reserve: int = Field(default=100, ge=0)
    live_rpm_used_60s: int | None = Field(default=None, ge=0)
    live_rpm_utilization_pct: float | None = Field(default=None, ge=0.0)
    live_rpm_headroom_per_active_slot: float | None = Field(default=None, ge=0.0)
    paper_combined_rpm_budget_max: int = Field(default=0, ge=0)
    paper_alpaca_rpm_used_60s: int | None = Field(default=None, ge=0)
    live_rpm_governor_mode: str | None = None
    entry_hold_active_lanes_count: int = Field(default=0, ge=0)
    rotation_queue_depth: int = Field(default=0, ge=0)
    liquidity_foundation_distribution: dict[str, int] = Field(
        default_factory=lambda: {k: 0 for k in _QUALITY_TIER_KEYS}
    )
    active_positions_foundation_distribution: dict[str, int] = Field(
        default_factory=lambda: {k: 0 for k in _QUALITY_TIER_KEYS}
    )
    decisive_confidence_tier_distribution: dict[str, int] = Field(
        default_factory=lambda: {k: 0 for k in _CONFIDENCE_TIER_KEYS}
    )
    decisive_confidence_score_min: float | None = Field(default=None, ge=0.0, le=100.0)
    decisive_confidence_score_median: float | None = Field(default=None, ge=0.0, le=100.0)
    decisive_confidence_score_max: float | None = Field(default=None, ge=0.0, le=100.0)
    disarmed_false_alarms_manifest_count: int = Field(default=0, ge=0)
    disarmed_false_alarms_runtime_total: int = Field(default=0, ge=0)
    mtf_manifest_present: bool = False
    mtf_manifest_fresh: bool = False
    mtf_intervals: list[str] = Field(default_factory=lambda: list(_DEFAULT_MTF_INTERVALS))
    mtf_sync_state: str = "UNAVAILABLE"
    mtf_long_bias_score: float | None = None
    mtf_short_bias_score: float | None = None
    mtf_symbols_evaluated_count: int = Field(default=0, ge=0)
    mtf_decisive_candidates_count: int = Field(default=0, ge=0)
    mtf_reversal_ready_count: int = Field(default=0, ge=0)
    early_stage_ignition_ready_count: int = Field(default=0, ge=0)
    dynamic_ratchet_cadence_secs: dict[str, float] = Field(default_factory=dict)
    fastest_ratchet_cadence_secs: float | None = Field(default=None, gt=0.0)
    subsecond_reaction_ready: bool = False
    live_cash_utilization_pct: float | None = Field(default=None, ge=0.0)
    paper_cash_utilization_pct: float | None = Field(default=None, ge=0.0)
    live_dynamic_confidence_sizing_enabled: bool = False
    live_auto_leverage_high_confidence_enabled: bool = False
    pyramid_tranches_executed_total: int = Field(default=0, ge=0)
    confidence_scaled_entries_total: int = Field(default=0, ge=0)
    recommended_auto_leverage_tiers: dict[str, int] = Field(
        default_factory=lambda: {k: 0 for k in _AUTO_LEVERAGE_TIER_KEYS}
    )
    scarcity_penalized_candidates_count: int = Field(default=0, ge=0)
    active_lane_posture: dict[str, dict[str, Any]] = Field(default_factory=dict)


class WorkflowManifestV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal["tier0.1000rpm-lossless-workflow.v1"]
    generated_at_utc: str
    manifest_health: Literal["OK", "DEGRADED", "INCOMPLETE"]
    degraded_reasons: list[str]
    paper_only_enforced: bool
    live_execution_enabled: bool
    micro_live_1share_enabled: bool = False
    micro_live_max_qty: int = 1
    session: SessionInfoV1
    venues: VenuesBudgetSummaryV1
    lossless_trailing: LosslessTrailingSummaryV1
    coverage: CoverageSectionV1
    feeds: FeedsTelemetryV1
    tiers: TiersStateV1
    decision_quality_scarcity: DecisionQualityScarcitySummaryV1 = Field(
        default_factory=DecisionQualityScarcitySummaryV1
    )
    movers_summary: dict[str, Any] = Field(default_factory=dict)
    compounding_status: dict[str, Any] = Field(default_factory=dict)
    adr0040_real_order_e2e: dict[str, Any] | None = None
    grand_ranking_gain_protect: GrandRankingGainProtectV1 = Field(
        default_factory=GrandRankingGainProtectV1
    )
    live_lane_performance: dict[str, Any] = Field(default_factory=dict)
    unified_performance_scoreboard: dict[str, Any] = Field(default_factory=dict)
    manifests: dict[str, SourceManifestRefV1]
    risk_kernel_sha256: str


# Sealed Item 495 R4 rsync flag profiles:
# WSL2 9p/drvfs raises EPERM (rsync exit 23) on chgrp/chown/chmod/utimensat,
# so ext4 -> 9p copies drop metadata-preservation flags while keeping checksums.
RSYNC_EXT4_TO_9P_ROOT_FLAGS: tuple[str, ...] = (
    "-rl",
    "--no-perms",
    "--no-owner",
    "--no-group",
    "--no-times",
    "--omit-dir-times",
    "--delete",
    "--checksum",
)
RSYNC_EXT4_TO_9P_PUBLIC_FLAGS: tuple[str, ...] = (
    "-rl",
    "--no-perms",
    "--no-owner",
    "--no-group",
    "--no-times",
    "--omit-dir-times",
    "--checksum",
)
RSYNC_EXT4_TO_EXT4_ROOT_FLAGS: tuple[str, ...] = ("-aH", "--delete", "--checksum")
RSYNC_EXT4_TO_EXT4_PUBLIC_FLAGS: tuple[str, ...] = ("-a", "--checksum")

_FORBIDDEN_9P_RSYNC_LONG_FLAGS: frozenset[str] = frozenset(
    {
        "--archive",
        "--hard-links",
        "--perms",
        "--owner",
        "--group",
        "--times",
        "--devices",
        "--specials",
    }
)
_FORBIDDEN_9P_RSYNC_SHORT_CHARS: frozenset[str] = frozenset({"a", "H", "p", "o", "g", "t", "D"})
_MISE_CONFIG_FILENAMES: frozenset[str] = frozenset({"mise.toml", ".mise.toml", "mise.local.toml"})
_FORBIDDEN_OPERATIONAL_FSTYPES: frozenset[str] = frozenset(
    {"9p", "drvfs", "cifs", "smb3", "fuse.9p"}
)
_ALLOWED_OPERATIONAL_FSTYPES: frozenset[str] = frozenset(
    {"ext4", "xfs", "btrfs", "tmpfs", "overlay"}
)
_DARWIN_FORBIDDEN_OPERATIONAL_FSTYPES: frozenset[str] = _FORBIDDEN_OPERATIONAL_FSTYPES | frozenset(
    {"smbfs", "nfs", "afpfs", "webdav", "autofs"}
)
_DARWIN_ALLOWED_OPERATIONAL_FSTYPES: frozenset[str] = frozenset({"apfs", "hfs", "tmpfs"})
_DEFAULT_LINUX_MOUNTINFO_PATH: Path = Path("/proc/self/mountinfo")
DEFAULT_EXT4_TO_9P_ALLOWED_DST_ROOTS: tuple[Path, ...] = (
    Path("/mnt/z/sota-data"),
    Path("/mnt/z/noesis-backups"),
)


def _resolve_with_deepest_ancestor(path: Path | str) -> str:
    """Resolve symlinks even when the target leaf does not yet exist."""
    raw = str(path).strip().replace("\\", "/")
    cur = Path(os.path.normpath(raw))
    suffix_parts: list[str] = []
    while not cur.exists() and not cur.is_symlink() and cur != cur.parent:
        suffix_parts.append(cur.name)
        cur = cur.parent
    real_base = Path(os.path.realpath(str(cur)))
    for part in reversed(suffix_parts):
        real_base = real_base / part
    return _normalize_posix_path(str(real_base))


def _lookup_mount_fstype(
    resolved_path: str,
    *,
    mountinfo_path: Path = Path("/proc/self/mountinfo"),
) -> tuple[str | None, str | None, str | None]:
    """Return (mount_point, fstype, error) for resolved_path from Linux mountinfo."""
    try:
        lines = mountinfo_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return (None, None, f"mountinfo_unreadable:{exc}")
    best_mp: str | None = None
    best_fs: str | None = None
    norm_target = resolved_path.rstrip("/") or "/"
    for line in lines:
        if " - " not in line:
            continue
        left, right = line.split(" - ", 1)
        left_fields = left.split()
        right_fields = right.split()
        if len(left_fields) < 5 or not right_fields:
            continue
        raw_mp = left_fields[4].replace("\\040", " ").replace("\\011", "\t")
        mp = raw_mp.rstrip("/") or "/"
        fstype = right_fields[0].strip().lower()
        matches = (mp == "/") or (norm_target == mp) or norm_target.startswith(f"{mp}/")
        if matches and (best_mp is None or len(mp) >= len(best_mp)):
            best_mp = mp
            best_fs = fstype
    if best_mp is None or best_fs is None:
        return (None, None, "mount_entry_not_found")
    return (best_mp, best_fs, None)


def _read_darwin_mount_output() -> tuple[str | None, str | None]:
    """Read raw mount table output from macOS ``/sbin/mount`` without invoking a shell."""
    try:
        proc = subprocess.run(  # noqa: S603
            ["/sbin/mount"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (None, f"darwin_mount_unreadable:{exc}")
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()
        return (None, f"darwin_mount_unreadable:{detail}")
    return (proc.stdout, None)


def _canonicalize_darwin_path(resolved_path: str) -> str:
    """Resolve canonical component capitalization on Darwin via F_GETPATH when available."""
    norm = _normalize_posix_path(resolved_path)
    try:
        import fcntl
    except ImportError:
        return norm
    f_getpath = getattr(fcntl, "F_GETPATH", None)
    if not isinstance(f_getpath, int):
        return norm
    cur = Path(norm)
    suffix_parts: list[str] = []
    while not cur.exists() and cur != cur.parent:
        suffix_parts.append(cur.name)
        cur = cur.parent
    if not cur.exists():
        return norm
    fd: int | None = None
    try:
        fd = os.open(str(cur), os.O_RDONLY)
        raw_buf = fcntl.fcntl(fd, f_getpath, b"\x00" * 1024)
        canon_base = os.fsdecode(raw_buf.split(b"\x00", 1)[0])
        if not canon_base:
            return norm
        out = Path(canon_base)
        for part in reversed(suffix_parts):
            out = out / part
        return _normalize_posix_path(str(out))
    except (OSError, ValueError):
        return norm
    finally:
        if fd is not None:
            from contextlib import suppress

            with suppress(OSError):
                os.close(fd)


def _parse_darwin_mount_output(
    resolved_path: str,
    mount_output: str,
) -> tuple[str | None, str | None, str | None]:
    """Return (mount_point, fstype, error) for resolved_path from BSD/macOS ``mount`` output.

    Canonicalizes existing path components on Darwin (``F_GETPATH``) and performs
    Unicode-NFC case-insensitive mount matching with ``st_dev`` disambiguation so
    mixed-case paths on case-insensitive macOS volumes cannot bypass forbidden mounts
    while distinct mounts on case-sensitive volumes remain accurately separated.
    """
    import unicodedata

    canon_target = _canonicalize_darwin_path(resolved_path)
    norm_target = canon_target.rstrip("/") or "/"
    norm_target_cf = unicodedata.normalize("NFC", norm_target).casefold()

    ancestor = Path(norm_target)
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    ancestor_str = str(ancestor).rstrip("/") or "/"
    ancestor_cf = unicodedata.normalize("NFC", ancestor_str).casefold()
    target_dev: int | None = None
    try:
        target_dev = os.stat(ancestor_str).st_dev
    except OSError:
        target_dev = None

    best_mp: str | None = None
    best_fs: str | None = None
    best_rank: tuple[int, int] = (-1, -1)
    for line in mount_output.splitlines():
        if " on /" not in line or " (" not in line or not line.rstrip().endswith(")"):
            continue
        left, opts_part = line.rstrip().rsplit(" (", 1)
        if " on /" not in left:
            continue
        _, raw_mp_tail = left.split(" on /", 1)
        mp = ("/" + raw_mp_tail).rstrip("/") or "/"
        fstype = opts_part[:-1].split(",", 1)[0].strip().lower()
        if not fstype:
            continue
        mp_cf = unicodedata.normalize("NFC", mp).casefold()
        exact_match = (mp == "/") or (norm_target == mp) or norm_target.startswith(f"{mp}/")
        ci_match = (
            (mp_cf == "/") or (norm_target_cf == mp_cf) or norm_target_cf.startswith(f"{mp_cf}/")
        )
        if not exact_match and not ci_match:
            continue
        if (
            ci_match
            and not exact_match
            and target_dev is not None
            and len(ancestor_cf) >= len(mp_cf)
        ):
            try:
                if os.stat(mp).st_dev != target_dev:
                    continue
            except OSError:
                pass
        rank = (len(mp_cf), 1 if exact_match else 0)
        if rank >= best_rank:
            best_rank = rank
            best_mp = mp
            best_fs = fstype
    if best_mp is None or best_fs is None:
        return (None, None, "mount_entry_not_found")
    return (best_mp, best_fs, None)


def _lookup_darwin_mount_fstype(resolved_path: str) -> tuple[str | None, str | None, str | None]:
    """Return (mount_point, fstype, error) for resolved_path using macOS ``/sbin/mount``."""
    raw_output, err = _read_darwin_mount_output()
    if err is not None or raw_output is None:
        return (None, None, err or "darwin_mount_unreadable:empty_output")
    return _parse_darwin_mount_output(resolved_path, raw_output)


def validate_operational_data_root_filesystem(
    target: Path | str,
    *,
    mountinfo_path: Path | None = None,
    allowed_fstypes: frozenset[str] = _ALLOWED_OPERATIONAL_FSTYPES,
) -> dict[str, Any]:
    """Fail-closed check ensuring an active operational data root is on a native local FS.

    On Linux/WSL2 (and whenever ``mountinfo_path`` or ``TIER0_MOUNTINFO_PATH`` is explicitly
    provided), strictly validates against ``/proc/self/mountinfo`` (ext4-only family, refusing
    9p/drvfs/cifs/smb3). On macOS/Darwin without an explicit mountinfo override, validates via
    native ``/sbin/mount`` (apfs/hfs/tmpfs only, refusing smbfs/nfs/afpfs/9p/autofs).
    """
    raw = str(target).strip()
    if not raw or "\x00" in raw:
        return {
            "ok": False,
            "reason": "empty_or_invalid_path",
            "target": raw,
            "resolved_path": "",
            "mount_point": None,
            "fstype": None,
        }
    resolved = _resolve_with_deepest_ancestor(raw)
    env_mi = os.environ.get("TIER0_MOUNTINFO_PATH", "").strip()
    explicit_mountinfo = mountinfo_path is not None or bool(env_mi)

    if sys.platform == "darwin" and not explicit_mountinfo:
        mp, fstype, err = _lookup_darwin_mount_fstype(resolved)
        eff_forbidden = _DARWIN_FORBIDDEN_OPERATIONAL_FSTYPES
        eff_allowed = (
            _DARWIN_ALLOWED_OPERATIONAL_FSTYPES
            if allowed_fstypes is _ALLOWED_OPERATIONAL_FSTYPES
            else allowed_fstypes
        )
    else:
        if mountinfo_path is not None:
            eff_mountinfo = mountinfo_path
        elif env_mi:
            eff_mountinfo = Path(env_mi)
        else:
            eff_mountinfo = _DEFAULT_LINUX_MOUNTINFO_PATH
        mp, fstype, err = _lookup_mount_fstype(resolved, mountinfo_path=eff_mountinfo)
        eff_forbidden = _FORBIDDEN_OPERATIONAL_FSTYPES
        eff_allowed = allowed_fstypes

    if err is not None or fstype is None:
        return {
            "ok": False,
            "reason": err or "fstype_unknown",
            "target": raw,
            "resolved_path": resolved,
            "mount_point": mp,
            "fstype": fstype,
        }
    if fstype in eff_forbidden or fstype not in eff_allowed:
        return {
            "ok": False,
            "reason": f"non_native_operational_filesystem:{fstype}",
            "target": raw,
            "resolved_path": resolved,
            "mount_point": mp,
            "fstype": fstype,
        }
    return {
        "ok": True,
        "reason": "ok",
        "target": raw,
        "resolved_path": resolved,
        "mount_point": mp,
        "fstype": fstype,
    }


def default_native_data_root() -> Path:
    """Return the canonical native ext4 data root on POSIX or Z:/sota-data on Windows."""
    return Path("Z:/sota-data") if os.name == "nt" else Path.home() / "sota-data"


def resolve_data_root(data_root: Path | None = None) -> Path:
    if data_root is not None:
        return Path(data_root)
    raw_env = os.environ.get("TIER0_DATA_ROOT", "").strip()
    if raw_env:
        return Path(raw_env)
    return default_native_data_root()


def validate_ext4_to_9p_rsync_flags(
    flags: Sequence[str],
    *,
    mirrored: bool = True,
) -> tuple[bool, list[str]]:
    """Verify rsync flags match the sealed Item 495 R4 ext4->9p contract."""
    expected = RSYNC_EXT4_TO_9P_ROOT_FLAGS if mirrored else RSYNC_EXT4_TO_9P_PUBLIC_FLAGS
    errors: list[str] = []
    flag_tuple = tuple(flags)
    for flag in flag_tuple:
        if flag in _FORBIDDEN_9P_RSYNC_LONG_FLAGS:
            errors.append(f"forbidden_9p_flag:{flag}")
        elif flag.startswith("-") and not flag.startswith("--") and len(flag) > 1:
            bad_chars = sorted(ch for ch in flag[1:] if ch in _FORBIDDEN_9P_RSYNC_SHORT_CHARS)
            if bad_chars:
                errors.append(f"forbidden_9p_short_flag:{flag}({''.join(bad_chars)})")
    if flag_tuple != expected:
        errors.append(f"flag_profile_mismatch:expected={list(expected)} got={list(flag_tuple)}")
    return (len(errors) == 0, errors)


def build_ext4_to_9p_rsync_args(
    src: Path | str,
    dst: Path | str,
    *,
    mirrored: bool = True,
    allowed_dst_roots: Sequence[Path | str] = DEFAULT_EXT4_TO_9P_ALLOWED_DST_ROOTS,
    require_trailing_slash: bool = True,
    verify_filesystems: bool = True,
    mountinfo_path: Path | None = None,
) -> list[str]:
    """Construct the sealed Item 495 R4 ext4->9p rsync argv list with destination scoping."""
    src_str = str(src).strip()
    dst_str = str(dst).strip()
    for label, raw in (("src", src_str), ("dst", dst_str)):
        if not raw or "\x00" in raw or "\n" in raw or "\r" in raw or raw.startswith("-"):
            raise ValueError(f"Unsafe rsync {label} path: {raw!r}")
        if not raw.replace("\\", "/").startswith("/"):
            raise ValueError(f"Rsync {label} path must be absolute: {raw!r}")
    if require_trailing_slash and not (src_str.endswith("/") and dst_str.endswith("/")):
        raise ValueError(
            "Directory rsync requires trailing '/' on both src and dst to prevent "
            f"nested-directory drift under --delete: src={src_str!r}, dst={dst_str!r}"
        )
    if src_str.endswith("/") != dst_str.endswith("/"):
        raise ValueError(f"Mismatched trailing slash between src={src_str!r} and dst={dst_str!r}")

    src_real = _resolve_with_deepest_ancestor(src_str)
    dst_real = _resolve_with_deepest_ancestor(dst_str)
    allowed_prefixes = tuple(sorted({_resolve_with_deepest_ancestor(r) for r in allowed_dst_roots}))
    if not allowed_prefixes or not _path_matches_prefixes(dst_real, allowed_prefixes):
        raise ValueError(
            f"Refusing rsync destination outside authorized cold-backup scope: {dst_real!r} "
            f"(allowed: {list(allowed_prefixes)})"
        )
    if _path_matches_prefixes(src_real, allowed_prefixes) or _path_matches_prefixes(
        src_real, ("/mnt/z",)
    ):
        raise ValueError(f"Refusing cold/9p source path for ext4->9p rsync: {src_real!r}")
    if _path_matches_prefixes(dst_real, (src_real,)) or _path_matches_prefixes(
        src_real, (dst_real,)
    ):
        raise ValueError(
            f"Refusing overlapping rsync src/dst paths: src={src_real!r}, dst={dst_real!r}"
        )

    eff_mountinfo = (
        mountinfo_path
        if mountinfo_path is not None
        else Path(os.environ.get("TIER0_MOUNTINFO_PATH", "").strip() or "/proc/self/mountinfo")
    )
    if verify_filesystems:
        src_fs = validate_operational_data_root_filesystem(src_real, mountinfo_path=eff_mountinfo)
        if not src_fs["ok"]:
            raise ValueError(f"Rsync src is not native ext4: {src_fs['reason']} ({src_real})")
        _mp, dst_fstype, dst_err = _lookup_mount_fstype(dst_real, mountinfo_path=eff_mountinfo)
        if dst_err is not None or dst_fstype not in _FORBIDDEN_OPERATIONAL_FSTYPES:
            raise ValueError(
                f"Rsync dst is not mounted on 9p/drvfs: fstype={dst_fstype!r} err={dst_err!r}"
            )

    flags = RSYNC_EXT4_TO_9P_ROOT_FLAGS if mirrored else RSYNC_EXT4_TO_9P_PUBLIC_FLAGS
    return ["rsync", *flags, "--", src_str, dst_str]


def _normalize_posix_path(raw: str) -> str:
    return os.path.normpath(raw.replace("\\", "/"))


def validate_narrow_mise_trust_path(
    target: Path | str,
    *,
    home_dir: Path | None = None,
    require_exists: bool = False,
) -> tuple[bool, str]:
    """Fail-closed guard ensuring `mise trust` targets only a single concrete checkout/config."""
    raw = str(target).strip()
    if not raw or "\x00" in raw or "\n" in raw or "\r" in raw:
        return (False, "empty_or_control_char")
    if raw.startswith("-"):
        return (False, "flag_injection_rejected")
    if any(tok in raw for tok in ("*", "?", "[", "]", "~")):
        return (False, "wildcard_or_unexpanded_tilde_rejected")
    unix_raw = raw.replace("\\", "/")
    if not unix_raw.startswith("/"):
        return (False, "relative_path_rejected")
    raw_parts = [part for part in unix_raw.split("/") if part]
    if ".." in raw_parts or "." in raw_parts:
        return (False, "dot_traversal_rejected")

    norm = _normalize_posix_path(unix_raw)
    home_path = _normalize_posix_path(str(home_dir if home_dir is not None else Path.home()))
    broad_roots: set[str] = {
        "/",
        "/home",
        "/mnt",
        "/mnt/z",
        "/mnt/z/workspaces",
        "/mnt/z/workspaces/noesis",
        _normalize_posix_path(tempfile.gettempdir()),
        "/var",
        "/etc",
        home_path,
        f"{home_path}/workspaces",
        f"{home_path}/workspaces/noesis",
        f"{home_path}/orca",
        f"{home_path}/orca/workspaces",
        f"{home_path}/.config",
        f"{home_path}/.config/mise",
    }

    norm_path = Path(norm)
    is_config_leaf = norm_path.name in _MISE_CONFIG_FILENAMES
    effective_dir = _normalize_posix_path(str(norm_path.parent)) if is_config_leaf else norm
    if norm in broad_roots or effective_dir in broad_roots:
        return (False, f"broad_ancestor_trust_rejected:{effective_dir}")

    # Under container roots (e.g. $HOME/orca/workspaces/<group>/<wt>), require a concrete leaf.
    for container in (f"{home_path}/orca/workspaces",):
        prefix = f"{container}/"
        if effective_dir.startswith(prefix):
            rel_parts = [p for p in effective_dir[len(prefix) :].split("/") if p]
            if len(rel_parts) < 2:
                return (False, f"broad_workspace_group_rejected:{effective_dir}")

    if require_exists:
        if not norm_path.exists():
            return (False, f"target_missing:{norm}")
        real_target = _normalize_posix_path(os.path.realpath(norm))
        real_dir = (
            _normalize_posix_path(str(Path(real_target).parent))
            if Path(real_target).name in _MISE_CONFIG_FILENAMES
            else real_target
        )
        if real_target in broad_roots or real_dir in broad_roots:
            return (False, f"symlink_escapes_to_broad_root:{real_target}")
        if norm_path.is_symlink() and real_dir != effective_dir:
            return (False, f"symlink_target_mismatch:{real_target}")
        if is_config_leaf and not norm_path.is_file():
            return (False, f"config_target_not_file:{norm}")
        if not is_config_leaf and not norm_path.is_dir():
            return (False, f"checkout_target_not_dir:{norm}")

    return (True, "ok")


def build_narrow_mise_trust_command(
    target: Path | str,
    *,
    home_dir: Path | None = None,
    require_exists: bool = False,
) -> list[str]:
    """Build a fail-closed narrow `mise trust` command for one concrete checkout/config."""
    ok, reason = validate_narrow_mise_trust_path(
        target,
        home_dir=home_dir,
        require_exists=require_exists,
    )
    if not ok:
        raise ValueError(f"Refusing non-narrow mise trust target {target!r}: {reason}")
    return ["mise", "trust", str(target).strip()]


def _path_matches_prefixes(candidate: str, prefixes: tuple[str, ...]) -> bool:
    norm = candidate.rstrip("/") or "/"
    for prefix in prefixes:
        clean = prefix.rstrip("/") or "/"
        if norm == clean or norm.startswith(f"{clean}/"):
            return True
    return False


def _resolve_git_metadata_dirs_readonly(target_path: Path) -> tuple[bool, list[Path], list[str]]:
    """Resolve repo, worktree, and common Git metadata via read-only `git rev-parse`.

    Fail-closed: rejects missing targets, empty `.git` dirs, broken `.git` pointers,
    missing `commondir` in linked worktrees, and any non-zero `git rev-parse` exit.
    """
    if not target_path.is_dir():
        return (False, [], [f"target_not_directory:{target_path}"])

    git_exe = shutil.which("git")
    if git_exe is None:
        return (False, [], ["git_binary_missing"])

    # Explicitly check broken linked-worktree pointers before rev-parse can climb upward.
    dot_git = target_path / ".git"
    is_linked_worktree = False
    try:
        if dot_git.is_file():
            is_linked_worktree = True
            lines = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()
            if not lines or not lines[0].startswith("gitdir:"):
                return (False, [], [f"invalid_gitdir_file:{dot_git}"])
            raw_gitdir = lines[0].split(":", 1)[1].strip()
            if not raw_gitdir:
                return (False, [], [f"empty_gitdir_pointer:{dot_git}"])
            resolved_ptr = (target_path / raw_gitdir).resolve(strict=False)
            if not resolved_ptr.is_dir():
                return (False, [], [f"missing_gitdir_target:{resolved_ptr}"])
            commondir_file = resolved_ptr / "commondir"
            if not commondir_file.is_file():
                return (False, [], [f"missing_worktree_commondir:{commondir_file}"])
            raw_common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
            if not raw_common:
                return (False, [], [f"empty_worktree_commondir:{commondir_file}"])
            resolved_common_ptr = (resolved_ptr / raw_common).resolve(strict=False)
            if not resolved_common_ptr.is_dir():
                return (False, [], [f"missing_commondir_target:{resolved_common_ptr}"])
        elif dot_git.is_dir():
            if not (dot_git / "HEAD").is_file() or not (dot_git / "objects").is_dir():
                return (False, [], [f"incomplete_git_dir:{dot_git}"])
        elif not ((target_path / "HEAD").is_file() and (target_path / "objects").is_dir()):
            return (False, [], [f"not_a_git_repository:{target_path}"])
    except OSError as exc:
        return (False, [], [f"git_metadata_unreadable:{exc}"])

    real_target = os.path.realpath(str(target_path))
    ro_env = {
        **os.environ,
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
    }
    proc = subprocess.run(  # noqa: S603
        [
            git_exe,
            "-C",
            str(target_path),
            "-c",
            f"safe.directory={real_target}",
            "-c",
            f"safe.directory={target_path}",
            "rev-parse",
            "--git-dir",
            "--git-common-dir",
        ],
        env=ro_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout).strip().splitlines()[:1]
        detail = err_msg[0] if err_msg else f"exit_{proc.returncode}"
        return (False, [], [f"git_rev_parse_failed:{proc.returncode}:{detail}"])

    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(out_lines) != 2:
        return (False, [], [f"git_rev_parse_unexpected_output:{len(out_lines)}"])

    resolved_dirs: list[Path] = []
    for raw_dir in out_lines:
        cand = Path(raw_dir)
        if not cand.is_absolute():
            cand = target_path / cand
        cand_real = Path(os.path.realpath(str(cand)))
        if not cand_real.is_dir():
            return (False, [], [f"missing_discovered_git_dir:{cand_real}"])
        resolved_dirs.append(cand_real)

    git_dir, common_dir = resolved_dirs[0], resolved_dirs[1]
    if not (git_dir / "HEAD").is_file() or not (common_dir / "objects").is_dir():
        return (False, [], [f"incomplete_discovered_git_metadata:{git_dir}:{common_dir}"])
    if is_linked_worktree and git_dir == common_dir:
        return (False, [], [f"linked_worktree_missing_distinct_commondir:{git_dir}"])

    deduped = list(dict.fromkeys((git_dir, common_dir)))
    return (True, deduped, [])


def _discover_git_lockfiles_readonly(git_dirs: Sequence[Path]) -> tuple[bool, list[str], list[str]]:
    """Recursively inspect ALL *.lock entries under common & per-worktree Git metadata RO."""
    found: list[str] = []
    scan_errors: list[str] = []

    def _on_walk_error(exc: OSError) -> None:
        scan_errors.append(f"git_walk_error:{exc}")

    for gdir in git_dirs:
        if not gdir.is_dir():
            scan_errors.append(f"missing_git_metadata_dir:{gdir}")
            continue
        for dirpath, dirnames, filenames in os.walk(
            gdir, topdown=True, onerror=_on_walk_error, followlinks=False
        ):
            for name in filenames:
                if name.endswith(".lock"):
                    found.append(os.path.join(dirpath, name))
            for dname in dirnames:
                if dname.endswith(".lock"):
                    found.append(os.path.join(dirpath, dname))
    return (len(scan_errors) == 0, sorted(set(found)), scan_errors)


def inspect_git_open_handles_readonly(
    target_root: Path | str,
    *,
    proc_root: Path = Path("/proc"),
    self_pid: int | None = None,
) -> dict[str, Any]:
    """Read-only preflight inspecting open /proc handles and Git lockfiles before drain.

    Strictly fail-closed & read-only: never signals/kills processes, never mutates target_root,
    verifies immutable risk.py SHA-256, rejects missing/non-Git targets, recursively checks all
    common & worktree *.lock files (including ref-locks), and fails closed whenever any live
    PID's /proc/<pid>/{cwd,fd} cannot be inspected.
    """
    risk_sha = verify_risk_kernel_sha256()
    raw_target = str(target_root).strip()
    if not raw_target or "\x00" in raw_target:
        raise ValueError(f"Invalid target_root: {target_root!r}")

    target_path = Path(raw_target)
    valid_git_repo, git_dirs, fail_closed_reasons = _resolve_git_metadata_dirs_readonly(target_path)

    prefixes_set = {_normalize_posix_path(raw_target)}
    try:
        if target_path.exists():
            prefixes_set.add(_normalize_posix_path(os.path.realpath(raw_target)))
        for gdir in git_dirs:
            prefixes_set.add(_normalize_posix_path(str(gdir)))
            if gdir.exists():
                prefixes_set.add(_normalize_posix_path(os.path.realpath(str(gdir))))
    except OSError as exc:
        fail_closed_reasons.append(f"prefix_resolve_error:{exc}")
    prefixes = tuple(sorted(prefixes_set))

    skip_pid = os.getpid() if self_pid is None else self_pid
    open_handles: list[dict[str, Any]] = []
    incomplete_proc_pids: list[dict[str, Any]] = []
    proc_scan_ok = proc_root.is_dir()
    if not proc_scan_ok:
        fail_closed_reasons.append(f"proc_root_missing:{proc_root}")

    if proc_scan_ok:
        try:
            proc_entries = sorted(proc_root.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            proc_entries = []
            proc_scan_ok = False
            fail_closed_reasons.append(f"proc_root_unreadable:{exc}")

        for entry in proc_entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if skip_pid >= 0 and pid == skip_pid:
                continue

            comm = ""
            cmdline_args: list[str] = []
            try:
                comm_path = entry / "comm"
                if comm_path.is_file():
                    comm = comm_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
            try:
                cmd_path = entry / "cmdline"
                if cmd_path.is_file():
                    raw_cmd = cmd_path.read_bytes()
                    cmdline_args = [
                        tok.decode("utf-8", errors="replace")
                        for tok in raw_cmd.split(b"\x00")
                        if tok
                    ]
            except OSError:
                pass

            is_git_proc = comm == "git" or any(Path(arg).name == "git" for arg in cmdline_args[:2])

            # 1. Process current working directory (fail closed on unreadable live PID).
            cwd_link = entry / "cwd"
            try:
                cwd_target = os.readlink(cwd_link)
            except FileNotFoundError:
                if entry.exists():
                    incomplete_proc_pids.append({"pid": pid, "reason": "cwd_missing", "comm": comm})
                continue
            except OSError as exc:
                if entry.exists():
                    incomplete_proc_pids.append(
                        {"pid": pid, "reason": f"cwd_unreadable:{exc.errno}", "comm": comm}
                    )
                cwd_target = ""
            if cwd_target:
                deleted = cwd_target.endswith(" (deleted)")
                clean_cwd = cwd_target[: -len(" (deleted)")] if deleted else cwd_target
                if _path_matches_prefixes(clean_cwd, prefixes):
                    open_handles.append(
                        {
                            "pid": pid,
                            "kind": "cwd",
                            "path": clean_cwd,
                            "deleted": deleted,
                            "is_git_process": is_git_proc,
                            "comm": comm,
                        }
                    )

            # 2. Open file descriptors under /proc/<pid>/fd/* (fail closed on unreadable live PID).
            fd_dir = entry / "fd"
            try:
                fd_entries = sorted(fd_dir.iterdir(), key=lambda p: p.name)
            except FileNotFoundError:
                if entry.exists():
                    incomplete_proc_pids.append(
                        {"pid": pid, "reason": "fd_dir_missing", "comm": comm}
                    )
                continue
            except OSError as exc:
                if entry.exists():
                    incomplete_proc_pids.append(
                        {"pid": pid, "reason": f"fd_dir_unreadable:{exc.errno}", "comm": comm}
                    )
                continue
            for fd_entry in fd_entries:
                try:
                    fd_target = os.readlink(fd_entry)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    if entry.exists():
                        incomplete_proc_pids.append(
                            {
                                "pid": pid,
                                "reason": f"fd_link_unreadable:{fd_entry.name}:{exc.errno}",
                                "comm": comm,
                            }
                        )
                    continue
                deleted = fd_target.endswith(" (deleted)")
                clean_fd = fd_target[: -len(" (deleted)")] if deleted else fd_target
                if _path_matches_prefixes(clean_fd, prefixes):
                    open_handles.append(
                        {
                            "pid": pid,
                            "kind": "fd",
                            "fd": fd_entry.name,
                            "path": clean_fd,
                            "deleted": deleted,
                            "is_git_process": is_git_proc,
                            "comm": comm,
                        }
                    )

    if valid_git_repo:
        lockfile_scan_ok, git_lockfiles, lock_errors = _discover_git_lockfiles_readonly(git_dirs)
        fail_closed_reasons.extend(lock_errors)
    else:
        lockfile_scan_ok = False
        git_lockfiles = []

    if incomplete_proc_pids:
        fail_closed_reasons.append(f"incomplete_proc_inspection:{len(incomplete_proc_pids)}")

    blocking_pids = sorted({int(h["pid"]) for h in open_handles})
    inspection_complete = (
        valid_git_repo and proc_scan_ok and lockfile_scan_ok and len(incomplete_proc_pids) == 0
    )
    drain_safe = inspection_complete and len(open_handles) == 0 and len(git_lockfiles) == 0
    return {
        "schema_version": "tier0.git-open-handle-drain-preflight.v1",
        "read_only": True,
        "target_root": _normalize_posix_path(raw_target),
        "valid_git_repo": valid_git_repo,
        "git_metadata_dirs": [str(g) for g in git_dirs],
        "matched_prefixes": list(prefixes),
        "proc_scan_ok": proc_scan_ok,
        "lockfile_scan_ok": lockfile_scan_ok,
        "complete": inspection_complete,
        "inspection_complete": inspection_complete,
        "incomplete_proc_pids": incomplete_proc_pids,
        "fail_closed_reasons": fail_closed_reasons,
        "drain_safe": drain_safe,
        "open_handle_count": len(open_handles),
        "git_lockfile_count": len(git_lockfiles),
        "blocking_pids": blocking_pids,
        "open_handles": open_handles,
        "git_lockfiles": git_lockfiles,
        "risk_kernel_sha256": risk_sha,
    }


def default_workflow_manifest_path(
    data_root: Path | None = None,
    *,
    manifest_dir: Path | None = None,
) -> Path:
    m_dir = (
        Path(manifest_dir)
        if manifest_dir is not None
        else resolve_data_root(data_root) / "manifests"
    )
    return m_dir / WORKFLOW_MANIFEST_FILENAME


def verify_risk_kernel_sha256(risk_path: Path | None = None) -> str:
    """Fail closed if immutable ``src/tier0_sota/risk.py`` is missing or modified."""
    target = Path(risk_path) if risk_path is not None else _DEFAULT_RISK_PATH
    if not target.is_file():
        raise RuntimeError(f"Missing immutable risk kernel: {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != EXPECTED_RISK_SHA256:
        raise RuntimeError(
            f"Risk kernel SHA-256 mismatch for {target}: "
            f"got {digest}, expected {EXPECTED_RISK_SHA256}"
        )
    return digest


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        try:
            return int(val.strip())
        except ValueError:
            return None
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return None


def _opt_str(val: Any) -> str | None:
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _coalesce_int(*vals: int | None, default: int) -> int:
    for v in vals:
        if v is not None:
            return v
    return default


def _coalesce_float(*vals: float | None, default: float) -> float:
    for v in vals:
        if v is not None:
            return v
    return default


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_json_value(v) for v in val]
    return val


def _sanitize_json_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {str(k): _sanitize_json_value(v) for k, v in mapping.items()}


def _read_json_with_meta(
    path: Path,
    *,
    now_utc: datetime,
    max_age_secs: float,
) -> tuple[dict[str, Any] | None, SourceManifestRefV1, str | None]:
    # A source rewritten every few seconds is, on the manifest mount, briefly absent or empty
    # while its writer replaces it. Only a file that stays that way is missing or corrupt.
    try:
        raw = read_json_retry(path)
    except FileNotFoundError:
        return (
            None,
            SourceManifestRefV1(path=str(path), present=False, fresh=False),
            "missing",
        )
    except (OSError, ValueError):
        return (
            None,
            SourceManifestRefV1(path=str(path), present=True, fresh=False),
            "corrupt",
        )
    return _source_meta(path, raw, now_utc=now_utc, max_age_secs=max_age_secs)


def _source_meta(
    path: Path, raw: Any, *, now_utc: datetime, max_age_secs: float
) -> tuple[dict[str, Any] | None, SourceManifestRefV1, str | None]:
    if not isinstance(raw, dict):
        return (
            None,
            SourceManifestRefV1(path=str(path), present=True, fresh=False),
            "corrupt",
        )

    ts_raw = (
        raw.get("generated_at_utc")
        or raw.get("updated_at_utc")
        or raw.get("updated_at")
        or raw.get("completed_at_utc")
        or raw.get("generated_at_et")
    )
    ts_dt = _parse_iso_dt(ts_raw)
    age_secs: float | None = None
    fresh = False
    err_kind: str | None = "stale"
    if ts_dt is not None:
        raw_delta = (now_utc - ts_dt).total_seconds()
        if raw_delta < -_MAX_FUTURE_CLOCK_SKEW_SECS:
            age_secs = round(raw_delta, 3)
            fresh = False
            err_kind = "future_clock_skew"
        else:
            age_secs = round(max(0.0, raw_delta), 3)
            fresh = age_secs <= max_age_secs
            err_kind = None if fresh else "stale"
    schema_ver = _opt_str(raw.get("schema_version") or raw.get("schema"))
    ref = SourceManifestRefV1(
        path=str(path),
        present=True,
        fresh=fresh,
        generated_at_utc=ts_dt.isoformat() if ts_dt is not None else _opt_str(ts_raw),
        age_secs=age_secs,
        schema_version=schema_ver,
    )
    return raw, ref, err_kind


def _reconcile_failing_error_type(exec_doc: Mapping[str, Any] | None) -> str | None:
    """The error type a supervisor reports while its scanner reconcile keeps failing, else None.

    The supervisor publishes ``reconcile_health`` with every execution status and keeps writing
    the status while passes raise, so a failing reconcile is named here with its cause. Such
    passes used to write nothing, and the only trace was ``stale:<lane>_execution_status``. A
    status without the key (an older supervisor) reads as healthy.
    """
    health = (exec_doc or {}).get("reconcile_health")
    if not isinstance(health, Mapping) or health.get("status") != "FAILING":
        return None
    return _opt_str(health.get("last_error_type")) or "UNKNOWN"


def _extract_native_waiting_shares(
    cov_doc: Mapping[str, Any] | None,
    exec_doc: Mapping[str, Any] | None,
    session_name: str,
) -> tuple[int, Literal["explicit", "inferred_offhours_fault", "none"]]:
    explicit_sum = 0
    saw_explicit = False
    for row in (cov_doc or {}).get("share_protection_table") or ():
        if not isinstance(row, Mapping):
            continue
        if "native_stop_waiting_for_price" in row:
            saw_explicit = True
            if row.get("native_stop_waiting_for_price") is True:
                whole = _opt_int(row.get("whole_shares"))
                if whole is None:
                    whole = int(_opt_float(row.get("position_qty")) or 0)
                explicit_sum += max(0, whole)
    if not saw_explicit:
        for pos in (exec_doc or {}).get("active_positions") or ():
            if not isinstance(pos, Mapping):
                continue
            if "native_stop_waiting_for_price" in pos:
                saw_explicit = True
                if pos.get("native_stop_waiting_for_price") is True:
                    explicit_sum += max(0, int(_opt_float(pos.get("qty")) or 0))
    if saw_explicit:
        return explicit_sum, "explicit"

    inferred_sum = 0
    saw_inferred = False
    is_offhours = session_name in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT")
    for row in (cov_doc or {}).get("share_protection_table") or ():
        if not isinstance(row, Mapping):
            continue
        whole = _opt_int(row.get("whole_shares"))
        if whole is None:
            whole = int(_opt_float(row.get("position_qty")) or 0)
        resting = _opt_int(row.get("resting_stop_shares")) or 0
        fault_code = _opt_str(row.get("protection_fault_code"))
        mode = _opt_str(row.get("mode")) or ""
        if fault_code == "STOP_AT_OR_THROUGH_BROKER_PRICE" or (
            is_offhours and mode == "SYNTHETIC_TICK_SUPERVISED" and resting < whole
        ):
            saw_inferred = True
            inferred_sum += max(0, whole - resting)
    if saw_inferred:
        return inferred_sum, "inferred_offhours_fault"
    return 0, "none"


def _build_lane_coverage(
    *,
    environment: Literal["LIVE", "PAPER"],
    cov_doc: Mapping[str, Any] | None,
    cov_ref: SourceManifestRefV1,
    exec_doc: Mapping[str, Any] | None,
    session_name: str,
) -> LaneCoverageSnapshotV1:
    exec_status = _opt_str((exec_doc or {}).get("status"))
    if cov_doc is None:
        return LaneCoverageSnapshotV1(
            available=False,
            stale=not cov_ref.fresh,
            complete=False,
            environment=environment,
            execution_status=exec_status,
            all_shares_protected=False,
            position_shares_total=0,
            natively_protected_shares=0,
            synthetically_supervised_shares=0,
            native_stop_waiting_for_price_shares=0,
            native_stop_waiting_source="none",
            unprotected_shares_count=0,
            fractional_unprotected_qty="0",
            entry_hold={"held": True, "cause": "COVERAGE_MANIFEST_UNAVAILABLE"},
            protection_faults={},
        )

    complete = bool(cov_doc.get("complete", True))
    unprot_cnt = _opt_int(cov_doc.get("unprotected_shares_count"))
    if unprot_cnt is None or unprot_cnt < 0:
        unprot_cnt = 0
        complete = False
    frac_unprot = str(cov_doc.get("fractional_unprotected_qty") or "0")
    raw_all_prot = cov_doc.get("all_shares_protected")
    all_prot = bool(raw_all_prot is True and complete and unprot_cnt == 0)

    raw_hold = cov_doc.get("entry_hold")
    if not isinstance(raw_hold, Mapping):
        raw_hold = (exec_doc or {}).get("entry_hold")
    entry_hold: dict[str, Any] = (
        _sanitize_json_mapping(raw_hold) if isinstance(raw_hold, Mapping) else {"held": False}
    )
    raw_detail = (exec_doc or {}).get("hold_reason_detail")
    hold_detail: dict[str, Any] | str | None
    if isinstance(raw_detail, Mapping):
        hold_detail = _sanitize_json_mapping(raw_detail)
    else:
        hold_detail = _opt_str(raw_detail)
    if hold_detail is not None and entry_hold.get("hold_reason_detail") is None:
        entry_hold["hold_reason_detail"] = hold_detail

    waiting_shares, waiting_src = _extract_native_waiting_shares(cov_doc, exec_doc, session_name)
    faults: dict[str, Any] = {}
    for row in cov_doc.get("share_protection_table") or ():
        if not isinstance(row, Mapping):
            continue
        code = _opt_str(row.get("protection_fault_code"))
        cnt = _opt_int(row.get("protection_fault_count")) or 0
        if code or cnt > 0:
            sym_key = f"{row.get('account', '')}:{row.get('symbol', '')}"
            faults[sym_key] = _sanitize_json_mapping(
                {"code": code, "count": cnt, "mode": row.get("mode")}
            )

    return LaneCoverageSnapshotV1(
        available=True,
        stale=not cov_ref.fresh,
        complete=complete,
        environment=environment,
        execution_status=exec_status,
        all_shares_protected=all_prot,
        position_shares_total=max(0, _opt_int(cov_doc.get("position_shares_total")) or 0),
        natively_protected_shares=max(0, _opt_int(cov_doc.get("natively_protected_shares")) or 0),
        synthetically_supervised_shares=max(
            0, _opt_int(cov_doc.get("synthetically_supervised_shares")) or 0
        ),
        native_stop_waiting_for_price_shares=waiting_shares,
        native_stop_waiting_source=waiting_src,
        unprotected_shares_count=unprot_cnt,
        fractional_unprotected_qty=frac_unprot,
        entry_hold=entry_hold,
        protection_faults=faults,
    )


def _extract_account_utilization(
    *,
    account: str,
    environment: Literal["LIVE", "PAPER"],
    lane_id: str | None,
    venue_profile: str,
    ready: bool,
    default_max_rpm: int,
    cov_doc: Mapping[str, Any] | None,
    exec_doc: Mapping[str, Any] | None,
    perf_lane: Mapping[str, Any] | None = None,
    live_t1_doc: Mapping[str, Any] | None = None,
    degraded_reasons: list[str] | None = None,
) -> AccountRateUtilizationV1:
    """Extract and validate per-account RPM utilization and broker X-Ratelimit-Limit headroom."""
    cov_rb_raw = cov_doc.get("rate_budget") if isinstance(cov_doc, Mapping) else None
    cov_rb = cov_rb_raw.get(account) if isinstance(cov_rb_raw, Mapping) else None
    raw_exec_rb_root = (
        exec_doc.get("rate_budget_live_rpm") if isinstance(exec_doc, Mapping) else None
    )
    exec_rb_root: Mapping[str, Any] = (
        raw_exec_rb_root if isinstance(raw_exec_rb_root, Mapping) else {}
    )
    raw_exec_per_acct = exec_rb_root.get("per_account")
    exec_rb = raw_exec_per_acct.get(account) if isinstance(raw_exec_per_acct, Mapping) else None
    raw_t1_rb = (
        live_t1_doc.get("rate_budget_utilization")
        if environment == "LIVE" and isinstance(live_t1_doc, Mapping)
        else None
    )
    t1_rb: Mapping[str, Any] = raw_t1_rb if isinstance(raw_t1_rb, Mapping) else {}
    cov_m: Mapping[str, Any] = cov_rb if isinstance(cov_rb, Mapping) else {}
    exec_m: Mapping[str, Any] = exec_rb if isinstance(exec_rb, Mapping) else {}
    perf_m: Mapping[str, Any] = perf_lane if isinstance(perf_lane, Mapping) else {}

    resolved_vp = (
        _opt_str(exec_m.get("venue_profile"))
        or _opt_str(perf_m.get("venue_profile"))
        or venue_profile
    )
    resolved_lane = _opt_str(exec_m.get("lane_id")) or _opt_str(perf_m.get("lane_id")) or lane_id
    corrupt_reason = f"corrupt_rate_budget:{account}"

    raw_max_rpm = _coalesce_int(
        _opt_int(cov_m.get("max_rpm")),
        _opt_int(exec_m.get("max_rpm")),
        _opt_int(perf_m.get("rate_budget_max_rpm")),
        default=default_max_rpm,
    )
    if raw_max_rpm < 0 and degraded_reasons is not None:
        degraded_reasons.append(corrupt_reason)
    max_rpm = max(0, raw_max_rpm)

    raw_exit_res = _coalesce_int(
        _opt_int(cov_m.get("exit_reserve_rpm")),
        _opt_int(exec_m.get("exit_reserve_rpm")),
        _opt_int(perf_m.get("exit_reserve_rpm")),
        default=max(0, (max_rpm + 9) // 10) if max_rpm > 0 else 0,
    )
    if raw_exit_res < 0 and degraded_reasons is not None:
        degraded_reasons.append(corrupt_reason)
    exit_res = max(0, raw_exit_res)

    raw_entry_budget = _coalesce_int(
        _opt_int(cov_m.get("entry_modify_rpm_budget")),
        _opt_int(exec_m.get("entry_modify_budget_rpm")),
        default=max(0, max_rpm - exit_res),
    )
    if raw_entry_budget < 0 and degraded_reasons is not None:
        degraded_reasons.append(corrupt_reason)
    entry_budget = max(0, raw_entry_budget)

    used_rpm = _opt_int(exec_m.get("used_rpm_60s"))
    if used_rpm is None:
        used_rpm = _opt_int(cov_m.get("used_rpm_60s"))
    if used_rpm is None:
        used_rpm = _opt_int(perf_m.get("live_used_rpm_60s"))
    if used_rpm is None and environment == "LIVE":
        used_rpm = _opt_int(t1_rb.get("used_rpm_60s"))
    if used_rpm is not None and used_rpm < 0:
        if degraded_reasons is not None:
            degraded_reasons.append(corrupt_reason)
        used_rpm = 0

    util_pct = _opt_float(exec_m.get("utilization_pct"))
    if util_pct is None:
        util_pct = _opt_float(perf_m.get("live_rpm_utilization_pct"))
    if util_pct is None and environment == "LIVE":
        util_pct = _opt_float(t1_rb.get("utilization_pct"))
    if util_pct is not None and util_pct < 0.0:
        if degraded_reasons is not None:
            degraded_reasons.append(corrupt_reason)
        util_pct = 0.0
    if util_pct is None and used_rpm is not None and max_rpm > 0:
        util_pct = round((used_rpm / float(max_rpm)) * 100.0, 2)

    raw_broker_limit = _coalesce_int(
        _opt_int(exec_m.get("broker_ratelimit_limit")),
        _opt_int(exec_m.get("x_ratelimit_limit")),
        _opt_int(cov_m.get("broker_ratelimit_limit")),
        _opt_int(t1_rb.get("broker_ratelimit_limit")),
        default=-999_999,
    )
    broker_limit: int | None
    if raw_broker_limit == -999_999:
        broker_limit = None
    elif raw_broker_limit < 0:
        if degraded_reasons is not None:
            degraded_reasons.append(corrupt_reason)
        broker_limit = None
    else:
        broker_limit = raw_broker_limit

    raw_broker_rem = _coalesce_int(
        _opt_int(exec_m.get("broker_ratelimit_remaining")),
        _opt_int(exec_m.get("x_ratelimit_remaining")),
        _opt_int(cov_m.get("broker_ratelimit_remaining")),
        _opt_int(t1_rb.get("broker_ratelimit_remaining")),
        default=-999_999,
    )
    broker_remaining: int | None
    if raw_broker_rem == -999_999:
        broker_remaining = None
    elif raw_broker_rem < 0:
        if degraded_reasons is not None:
            degraded_reasons.append(corrupt_reason)
        broker_remaining = 0
    else:
        broker_remaining = raw_broker_rem

    util_vs_broker: float | None = None
    if used_rpm is not None and broker_limit is not None and broker_limit > 0:
        util_vs_broker = round((used_rpm / float(broker_limit)) * 100.0, 2)

    return AccountRateUtilizationV1(
        account=account,
        environment=environment,
        lane_id=resolved_lane,
        venue_profile=resolved_vp,
        ready=ready,
        max_rpm=max_rpm,
        exit_reserve_rpm=exit_res,
        entry_modify_rpm_budget=entry_budget,
        used_rpm_60s=used_rpm,
        utilization_pct=util_pct,
        telemetry_available=used_rpm is not None,
        broker_ratelimit_limit=broker_limit,
        broker_ratelimit_remaining=broker_remaining,
        utilization_vs_broker_limit_pct=util_vs_broker,
    )


def _r_lock_thresholds_dict() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for trig, lock_r, mult, floor in eng.DEFAULT_R_LOCK_TIERS:
        trig_f = float(trig)
        label = f"+{int(trig_f)}R" if trig_f.is_integer() else f"+{trig_f}R"
        out[label] = {
            "r_trigger": trig_f,
            "r_lock": float(lock_r),
            "trail_mult": float(mult),
            "min_trail_floor_pct": float(floor),
        }
    return out


def _collect_trailing_and_positions(
    *,
    live_cov: Mapping[str, Any] | None,
    paper_cov: Mapping[str, Any] | None,
    live_exec: Mapping[str, Any] | None,
    paper_exec: Mapping[str, Any] | None,
    live_cov_snap: LaneCoverageSnapshotV1,
    paper_cov_snap: LaneCoverageSnapshotV1,
) -> LosslessTrailingSummaryV1:
    cov_rows: dict[tuple[Literal["LIVE", "PAPER"], str, str], Mapping[str, Any]] = {}
    for env_name, doc in (("LIVE", live_cov), ("PAPER", paper_cov)):
        env_lit: Literal["LIVE", "PAPER"] = "LIVE" if env_name == "LIVE" else "PAPER"
        for row in (doc or {}).get("share_protection_table") or ():
            if not isinstance(row, Mapping):
                continue
            acct = _opt_str(row.get("account")) or ""
            sym = (_opt_str(row.get("symbol")) or "").upper()
            if acct and sym:
                cov_rows[(env_lit, acct, sym)] = row

    positions: list[ProtectedPositionSummaryV1] = []
    seen_keys: set[tuple[Literal["LIVE", "PAPER"], str, str]] = set()
    for env_name, doc in (("LIVE", live_exec), ("PAPER", paper_exec)):
        env_lit = "LIVE" if env_name == "LIVE" else "PAPER"
        for pos in (doc or {}).get("active_positions") or ():
            if not isinstance(pos, Mapping):
                continue
            sym = (_opt_str(pos.get("symbol")) or "").upper()
            acct = _opt_str(pos.get("account")) or ("ALPACA_LIVE1" if env_lit == "LIVE" else "")
            if not sym or not acct:
                continue
            key = (env_lit, acct, sym)
            seen_keys.add(key)
            cov_r = cov_rows.get(key, {})
            raw_side = (_opt_str(pos.get("side")) or _opt_str(cov_r.get("side")) or "LONG").upper()
            side_lit: Literal["LONG", "SHORT"] = "SHORT" if raw_side == "SHORT" else "LONG"
            lock_tier = max(0, _opt_int(pos.get("lock_tier")) or 0)
            positions.append(
                ProtectedPositionSummaryV1(
                    environment=env_lit,
                    account=acct,
                    symbol=sym,
                    side=side_lit,
                    qty=_coalesce_float(
                        _opt_float(pos.get("qty")),
                        _opt_float(cov_r.get("position_qty")),
                        default=0.0,
                    ),
                    entry_price=_opt_float(pos.get("entry_price")),
                    initial_stop=_opt_float(pos.get("initial_stop")),
                    active_stop=_opt_float(pos.get("active_stop")),
                    peak_favorable_px=_opt_float(pos.get("peak_favorable_px")),
                    lock_tier=lock_tier,
                    be_fee_protected=lock_tier >= 1,
                    trailing_schedule=_opt_str(pos.get("trailing_schedule")) or "baseline",
                    execution_mechanism=_opt_str(pos.get("execution_mechanism"))
                    or _opt_str(cov_r.get("mode"))
                    or "UNKNOWN",
                    coverage_mode=_opt_str(cov_r.get("mode"))
                    or _opt_str(pos.get("execution_mechanism"))
                    or "UNKNOWN",
                    fast_sell_armed=bool(pos.get("fast_sell_armed")),
                    peak_reverse_armed=bool(pos.get("peak_reverse_armed")),
                    reverse_trigger_px=_opt_float(pos.get("reverse_trigger_px")),
                    rapid_reentry_ready=bool(pos.get("rapid_reentry_ready")),
                    reentry_eligible_after_utc=_opt_str(pos.get("reentry_eligible_after_utc")),
                    adverse_below_entry_cut_armed=bool(
                        pos.get("adverse_below_entry_cut_armed")
                        or pos.get("adverse_below_entry_armed")
                    ),
                    adverse_below_entry_trigger_px=_opt_float(
                        pos.get("adverse_below_entry_trigger_px")
                    ),
                    effective_non_noise_min_trail_pct=_coalesce_float(
                        _opt_float(pos.get("effective_non_noise_min_trail_pct")),
                        _opt_float(pos.get("non_noise_min_trail_pct")),
                        _opt_float(pos.get("min_trailing_pct")),
                        default=-1.0,
                    )
                    if (
                        _opt_float(pos.get("effective_non_noise_min_trail_pct")) is not None
                        or _opt_float(pos.get("non_noise_min_trail_pct")) is not None
                        or _opt_float(pos.get("min_trailing_pct")) is not None
                    )
                    else None,
                    protection_fault_code=_opt_str(
                        cov_r.get("protection_fault_code") or pos.get("protection_fault_code")
                    ),
                    protection_fault_count=max(
                        _opt_int(cov_r.get("protection_fault_count")) or 0,
                        _opt_int(pos.get("protection_fault_count")) or 0,
                    ),
                )
            )

    for key, cov_r in cov_rows.items():
        if key in seen_keys:
            continue
        env_lit, acct, sym = key
        raw_side = (_opt_str(cov_r.get("side")) or "LONG").upper()
        side_lit = "SHORT" if raw_side == "SHORT" else "LONG"
        mode_s = _opt_str(cov_r.get("mode")) or "UNKNOWN"
        positions.append(
            ProtectedPositionSummaryV1(
                environment=env_lit,
                account=acct,
                symbol=sym,
                side=side_lit,
                qty=_coalesce_float(_opt_float(cov_r.get("position_qty")), default=0.0),
                lock_tier=0,
                be_fee_protected=False,
                trailing_schedule="unknown",
                execution_mechanism=mode_s,
                coverage_mode=mode_s,
                protection_fault_code=_opt_str(cov_r.get("protection_fault_code")),
                protection_fault_count=_opt_int(cov_r.get("protection_fault_count")) or 0,
            )
        )

    t0 = sum(1 for p in positions if p.lock_tier == 0)
    t1 = sum(1 for p in positions if p.lock_tier == 1)
    t2 = sum(1 for p in positions if p.lock_tier == 2)
    t3 = sum(1 for p in positions if p.lock_tier == 3)
    t4 = sum(1 for p in positions if p.lock_tier >= 4)
    be_cnt = sum(1 for p in positions if p.be_fee_protected)

    cooldowns: dict[str, dict[str, Any]] = {}
    rev_candidates = 0
    rev_dispatched = 0
    reentries_admitted = 0
    cooldown_blocks = 0
    adverse_cuts_total = 0
    for prefix, doc in (("LIVE", live_exec), ("PAPER", paper_exec)):
        if not isinstance(doc, Mapping):
            continue
        raw_cd = doc.get("reentry_cooldowns")
        if isinstance(raw_cd, Mapping):
            for sym_k, cd_v in raw_cd.items():
                if isinstance(cd_v, Mapping):
                    cooldowns[f"{prefix}:{sym_k}"] = _sanitize_json_mapping(cd_v)
        raw_rev = doc.get("reverse_candidates")
        if isinstance(raw_rev, (list, dict)):
            rev_candidates += len(raw_rev)
        rev_dispatched += _opt_int(doc.get("auto_reverses_dispatched_total")) or 0
        reentries_admitted += _opt_int(doc.get("rapid_reentries_admitted_total")) or 0
        cooldown_blocks += _opt_int(doc.get("reentry_cooldown_blocks_total")) or 0
        doc_adv = _opt_int(doc.get("adverse_below_entry_cuts_total"))
        if doc_adv is not None:
            adverse_cuts_total += max(0, doc_adv)
        else:
            per_acct_rb = (
                doc.get("rate_budget_live_rpm", {}).get("per_account")
                if isinstance(doc.get("rate_budget_live_rpm"), Mapping)
                else None
            )
            if isinstance(per_acct_rb, Mapping):
                for acct_info in per_acct_rb.values():
                    if isinstance(acct_info, Mapping) and isinstance(
                        acct_info.get("counters"), Mapping
                    ):
                        adverse_cuts_total += max(
                            0, _opt_int(acct_info["counters"].get("adverse_below_entry_cuts")) or 0
                        )

    adverse_armed_cnt = sum(1 for p in positions if p.adverse_below_entry_cut_armed)
    unprot_total = live_cov_snap.unprotected_shares_count + paper_cov_snap.unprotected_shares_count
    all_prot = (
        live_cov_snap.available
        and paper_cov_snap.available
        and live_cov_snap.all_shares_protected
        and paper_cov_snap.all_shares_protected
        and unprot_total == 0
    )

    return LosslessTrailingSummaryV1(
        be_fee_protected_count=be_cnt,
        auto_gain_lock_tiers=AutoGainLockTiersV1(
            be_fee_protected_count=be_cnt,
            tier_0_initial_count=t0,
            tier_1_be_fee_count=t1,
            tier_2_1r_lock_count=t2,
            tier_3_2r_lock_count=t3,
            tier_4_3r_lock_count=t4,
            r_lock_thresholds=_r_lock_thresholds_dict(),
        ),
        protected_positions=positions,
        unprotected_shares_count=unprot_total,
        all_shares_protected=all_prot,
        reentry_cooldowns_active_count=len(cooldowns),
        reentry_cooldowns=cooldowns,
        reverse_candidates_count=rev_candidates,
        auto_reverses_dispatched_total=rev_dispatched,
        rapid_reentries_admitted_total=reentries_admitted,
        reentry_cooldown_blocks_total=cooldown_blocks,
        adverse_below_entry_cuts_total=adverse_cuts_total,
        adverse_below_entry_armed_count=adverse_armed_cnt,
    )


def _pick_freshest_feed_ts(
    feed: Literal["boats", "sip"],
    docs: tuple[Mapping[str, Any] | None, ...],
) -> tuple[str | None, datetime | None]:
    best_dt: datetime | None = None
    best_iso: str | None = None
    for doc in docs:
        if not isinstance(doc, Mapping):
            continue
        for key in ("last_feed_trade_utc", "last_trade_utc"):
            mapping = doc.get(key)
            if isinstance(mapping, Mapping):
                raw_ts = mapping.get(feed)
                dt = _parse_iso_dt(raw_ts)
                if dt is not None and (best_dt is None or dt > best_dt):
                    best_dt = dt
                    best_iso = dt.isoformat()
    return best_iso, best_dt


def _build_feeds_telemetry(
    *,
    now_utc: datetime,
    max_age_secs: float,
    live_cov: Mapping[str, Any] | None,
    paper_cov: Mapping[str, Any] | None,
    live_exec: Mapping[str, Any] | None,
    paper_exec: Mapping[str, Any] | None,
    staged_tv: Mapping[str, Any] | None,
) -> FeedsTelemetryV1:
    docs = (live_cov, paper_cov, live_exec, paper_exec)
    boats_iso, boats_dt = _pick_freshest_feed_ts("boats", docs)
    sip_iso, sip_dt = _pick_freshest_feed_ts("sip", docs)

    boats_raw_delta = (now_utc - boats_dt).total_seconds() if boats_dt else None
    sip_raw_delta = (now_utc - sip_dt).total_seconds() if sip_dt else None
    boats_future_skew = (
        boats_raw_delta is not None and boats_raw_delta < -_MAX_FUTURE_CLOCK_SKEW_SECS
    )
    sip_future_skew = sip_raw_delta is not None and sip_raw_delta < -_MAX_FUTURE_CLOCK_SKEW_SECS
    boats_age = (
        round(boats_raw_delta, 3)
        if boats_future_skew and boats_raw_delta is not None
        else (round(max(0.0, boats_raw_delta), 3) if boats_raw_delta is not None else None)
    )
    sip_age = (
        round(sip_raw_delta, 3)
        if sip_future_skew and sip_raw_delta is not None
        else (round(max(0.0, sip_raw_delta), 3) if sip_raw_delta is not None else None)
    )

    streams_set: list[str] = []
    for doc in (live_exec, paper_exec):
        raw_streams = (doc or {}).get("streams")
        if isinstance(raw_streams, list):
            for s in raw_streams:
                s_str = _opt_str(s)
                if s_str and s_str not in streams_set:
                    streams_set.append(s_str)

    boats_ref: float | None = None
    sip_ref: float | None = None
    delta_bps: float | None = None
    delta_usd: float | None = None
    boats_src: str | None = "alpaca_boats" if boats_iso else None
    sip_src: str | None = "alpaca_sip" if sip_iso else None

    presets_raw = (staged_tv or {}).get("presets")
    presets = presets_raw if isinstance(presets_raw, list) else []
    for item in presets:
        if not isinstance(item, Mapping):
            continue
        q_map = item.get("quote") if isinstance(item.get("quote"), Mapping) else {}
        cand_sip = _opt_float(item.get("sip_reference_price"))
        if cand_sip is None:
            cand_sip = _opt_float(q_map.get("sip_reference_price"))
        cand_delta_bps = _opt_float(item.get("boats_vs_sip_delta_bps"))
        if cand_delta_bps is None:
            cand_delta_bps = _opt_float(q_map.get("boats_vs_sip_delta_bps"))
        cand_delta_usd = _opt_float(item.get("boats_vs_sip_delta_usd"))
        if cand_delta_usd is None:
            cand_delta_usd = _opt_float(q_map.get("boats_vs_sip_delta_usd"))
        cand_trig = _opt_float(q_map.get("entry_ref"))
        if cand_trig is None:
            cand_trig = _opt_float(item.get("trigger_price"))
        src = _opt_str(item.get("data_source")) or ""
        if src == "alpaca_boats" and cand_trig is not None and boats_ref is None:
            boats_ref = cand_trig
            boats_src = src
        elif src == "alpaca_sip" and cand_trig is not None and sip_ref is None:
            sip_ref = cand_trig
            sip_src = src
        if cand_sip is not None and sip_ref is None:
            sip_ref = cand_sip
        if cand_delta_bps is not None and delta_bps is None:
            delta_bps = cand_delta_bps
        if cand_delta_usd is not None and delta_usd is None:
            delta_usd = cand_delta_usd

    if delta_bps is None and boats_ref is not None and sip_ref is not None and sip_ref > 0.0:
        delta_usd = round(boats_ref - sip_ref, 4)
        delta_bps = round(((boats_ref - sip_ref) / sip_ref) * 10_000.0, 2)

    boats_fresh = boats_age is not None and not boats_future_skew and boats_age <= max_age_secs
    sip_fresh = sip_age is not None and not sip_future_skew and sip_age <= max_age_secs
    if delta_bps is not None:
        delta_status: Literal["COMPUTED", "UNAVAILABLE_SINGLE_FEED", "STALE"] = (
            "COMPUTED" if (boats_fresh or sip_fresh) else "STALE"
        )
    else:
        delta_status = "UNAVAILABLE_SINGLE_FEED"

    return FeedsTelemetryV1(
        boats=FeedEndpointTelemetryV1(
            feed="boats",
            last_trade_utc=boats_iso,
            age_secs=boats_age,
            active_in_session=(
                boats_fresh
                or ("boats" in streams_set and boats_iso is not None and not boats_future_skew)
            ),
            reference_price=boats_ref,
            source=boats_src,
        ),
        sip=FeedEndpointTelemetryV1(
            feed="sip",
            last_trade_utc=sip_iso,
            age_secs=sip_age,
            active_in_session=(
                sip_fresh or ("sip" in streams_set and sip_iso is not None and not sip_future_skew)
            ),
            reference_price=sip_ref,
            source=sip_src,
        ),
        delta_bps=delta_bps,
        delta_usd=delta_usd,
        delta_status=delta_status,
        streams_configured=streams_set,
        openbb_finos_bindings=dict(_OPENBB_FINOS_BINDINGS),
    )


def _summarize_movers_by_side(movers_doc: Mapping[str, Any] | None) -> dict[str, Any]:
    """Summarize early Long/Short and extreme-mover counts from live_whole_market_movers."""
    if not isinstance(movers_doc, Mapping):
        return {
            "present": False,
            "ranked_count": 0,
            "early_stage_ignition_count": 0,
            "early_long_count": 0,
            "early_short_count": 0,
            "eligible_long_count": 0,
            "eligible_short_count": 0,
            "extreme_mover_eligible_count": 0,
            "macro_regime": None,
            "macro_regime_label": None,
        }
    entries = [r for r in (movers_doc.get("entries") or ()) if isinstance(r, Mapping)]
    early_rows = [
        r for r in (movers_doc.get("early_stage_ignition_movers") or ()) if isinstance(r, Mapping)
    ]
    full_rows = [
        r for r in (movers_doc.get("full_market_top_movers") or ()) if isinstance(r, Mapping)
    ]
    by_sym: dict[str, dict[str, Any]] = {}
    for row in (*full_rows, *early_rows, *entries):
        sym = _opt_str(row.get("symbol"))
        if not sym:
            continue
        cur = by_sym.setdefault(sym.upper(), {})
        cur.update(dict(row))

    early_long = 0
    early_short = 0
    eligible_long = 0
    eligible_short = 0
    for row in by_sym.values():
        side_up = (_opt_str(row.get("side")) or "BUY").upper()
        is_short = side_up in {"SELL", "SHORT"}
        stage_up = (
            (_opt_str(row.get("stage")) or "")
            + " "
            + (_opt_str(row.get("setup_archetype")) or "")
            + " "
            + (_opt_str(row.get("potential_category")) or "")
        ).upper()
        is_early = bool(
            row.get("early_ignition_detected")
            or row.get("premarket_ignition")
            or "EARLY" in stage_up
            or "IGNITION" in stage_up
            or "REVERSAL" in stage_up
            or "AVWAP" in stage_up
        )
        if is_early:
            if is_short:
                early_short += 1
            else:
                early_long += 1
        if row.get("extreme_mover_eligible") is True:
            if is_short:
                eligible_short += 1
            else:
                eligible_long += 1

    macro = movers_doc.get("macro_regime")
    macro_m = macro if isinstance(macro, Mapping) else {}
    return {
        "present": True,
        "generated_at_utc": _opt_str(movers_doc.get("generated_at_utc")),
        "ranked_count": _coalesce_int(
            _opt_int(movers_doc.get("ranked_count")), default=len(entries)
        ),
        "early_stage_ignition_count": len(early_rows),
        "early_long_count": early_long,
        "early_short_count": early_short,
        "eligible_long_count": eligible_long,
        "eligible_short_count": eligible_short,
        "extreme_mover_eligible_count": eligible_long + eligible_short,
        "macro_regime": _opt_int(macro_m.get("regime")),
        "macro_regime_label": _opt_str(macro_m.get("regime_label")),
    }


def _summarize_compounding_loop(
    comp_doc: Mapping[str, Any] | None,
    comp_ref: SourceManifestRefV1,
    expected_risk_sha: str,
) -> dict[str, Any]:
    """Summarize multi-hour nonstop compounding status without leaking workstation paths."""
    if not isinstance(comp_doc, Mapping):
        return {"present": False, "fresh": False, "overall_verdict": None, "cycles_completed": 0}
    totals = comp_doc.get("compounding_totals")
    tot = totals if isinstance(totals, Mapping) else {}
    risk_sha_ok = comp_doc.get("risk_kernel_sha256_ok")
    if risk_sha_ok is None and _opt_str(comp_doc.get("risk_kernel_sha256")) is not None:
        risk_sha_ok = comp_doc.get("risk_kernel_sha256") == expected_risk_sha
    return {
        "present": True,
        "fresh": bool(comp_ref.fresh),
        "schema_version": _opt_str(comp_doc.get("schema_version")),
        "completed_at_utc": _opt_str(comp_doc.get("completed_at_utc")),
        "next_scheduled_utc": _opt_str(comp_doc.get("next_scheduled_utc")),
        "interval_secs": _opt_int(comp_doc.get("interval_secs")),
        "iteration": _opt_int(comp_doc.get("iteration")) or 0,
        "overall_verdict": _opt_str(comp_doc.get("overall_verdict")),
        "cycles_completed": _opt_int(tot.get("cycles_completed")) or 0,
        "early_mover_calibration_runs": _opt_int(tot.get("early_mover_calibration_runs")) or 0,
        "optuna_trials_total": _opt_int(tot.get("optuna_trials_total")) or 0,
        "mlflow_runs_logged": _opt_int(tot.get("mlflow_runs_logged")) or 0,
        "tca_rows_calibrated": _opt_int(tot.get("tca_rows_calibrated")) or 0,
        "xerj_lessons_pushed": _opt_int(tot.get("xerj_lessons_pushed")) or 0,
        "risk_kernel_sha256_ok": bool(risk_sha_ok) if isinstance(risk_sha_ok, bool) else None,
    }


def _extract_track_symbols(rows: Any, *, limit: int = 20) -> list[str]:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in rows:
        sym: str | None = None
        if isinstance(item, str):
            sym = _opt_str(item)
        elif isinstance(item, Mapping):
            sym = _opt_str(item.get("symbol"))
        if not sym:
            continue
        sym_u = sym.upper()
        if sym_u in seen:
            continue
        seen.add(sym_u)
        out.append(sym_u)
        if len(out) >= limit:
            break
    return out


def _cadence_from_track(rows: Any, default_secs: float) -> float:
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        for item in rows:
            if not isinstance(item, Mapping):
                continue
            plan = item.get("lossless_1000rpm_plan")
            if isinstance(plan, Mapping):
                cad = _opt_float(plan.get("ratchet_cadence_secs"))
                if cad is not None and cad > 0.0:
                    return round(cad, 4)
    return default_secs


def _summarize_grand_ranking_gain_protect(
    grand_ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    *,
    expected_risk_sha: str,
    exit_reserve_rpm: int,
    unprotected_shares_count: int,
) -> tuple[GrandRankingGainProtectV1, str | None]:
    """Summarize Wave-3 grand-market-ranking 1000 RPM gain-protect state fail-closed."""
    eff_reserve = max(100, int(exit_reserve_rpm))
    eff_unprot = max(0, int(unprotected_shares_count))

    src: Literal["grand_market_ranking_manifest", "whole_market_movers", "unavailable"] = (
        "unavailable"
    )
    doc: Mapping[str, Any] | None = None
    if isinstance(grand_ranking_doc, Mapping) and grand_ranking_doc:
        doc = grand_ranking_doc
        src = "grand_market_ranking_manifest"
    elif isinstance(movers_doc, Mapping) and isinstance(
        movers_doc.get("grand_market_ranking"), Mapping
    ):
        doc = movers_doc["grand_market_ranking"]
        src = "whole_market_movers"

    if doc is None:
        return (
            GrandRankingGainProtectV1(
                available=False,
                source="unavailable",
                exit_reserve_rpm=eff_reserve,
                unprotected_shares_count=eff_unprot,
            ),
            None,
        )

    sha_doc = _opt_str(doc.get("risk_kernel_sha256"))
    if (
        doc.get("paper_only") is False
        or doc.get("live_execution_enabled") is True
        or (sha_doc is not None and sha_doc != expected_risk_sha)
    ):
        return (
            GrandRankingGainProtectV1(
                available=False,
                schema_version=_opt_str(doc.get("schema_version")),
                source="unavailable",
                exit_reserve_rpm=eff_reserve,
                unprotected_shares_count=eff_unprot,
            ),
            "grand_market_ranking_safety_mismatch",
        )

    raw_summary = doc.get("summary")
    summary: Mapping[str, Any] = raw_summary if isinstance(raw_summary, Mapping) else {}
    raw_tracks = doc.get("tracks")
    tracks: Mapping[str, Any] = raw_tracks if isinstance(raw_tracks, Mapping) else {}
    top_candidates = [r for r in (doc.get("top_candidates") or ()) if isinstance(r, Mapping)]

    mega_rows = tracks.get("mega_trend_mtf_unanimous")
    if mega_rows is None:
        mega_rows = doc.get("mega_trend_mtf_unanimous")
    if mega_rows is None:
        mega_rows = [
            r
            for r in top_candidates
            if (
                isinstance(r.get("mtf_mega_trend"), Mapping)
                and r["mtf_mega_trend"].get("aligned") is True
                and (_opt_int(r["mtf_mega_trend"].get("aligned_intervals_count")) or 0) >= 5
            )
            or "mega_trend_mtf_unanimous" in (r.get("list_memberships") or ())
        ]

    landscape_rows = doc.get("landscape_extreme_movers")
    if landscape_rows is None:
        landscape_rows = tracks.get("landscape_extreme_movers")
    if landscape_rows is None:
        landscape_rows = [
            r
            for r in top_candidates
            if r.get("early_momentum_rocket") is True
            or "landscape_extreme_movers" in (r.get("list_memberships") or ())
        ]

    high_liq_rows = doc.get("lossless_high_liq_mid_large_caps")
    if high_liq_rows is None:
        high_liq_rows = tracks.get("lossless_high_liq_mid_large_caps")
    if high_liq_rows is None:
        high_liq_rows = [
            r
            for r in top_candidates
            if "lossless_high_liq_mid_large_caps" in (r.get("list_memberships") or ())
        ]

    top_mega = _extract_track_symbols(mega_rows)
    top_landscape = _extract_track_symbols(landscape_rows)
    top_high_liq = _extract_track_symbols(high_liq_rows)

    mega_count = max(
        0,
        _coalesce_int(
            _opt_int(summary.get("mega_trend_unanimous_count")),
            default=len(mega_rows) if isinstance(mega_rows, Sequence) else 0,
        ),
    )
    landscape_count = max(
        0,
        _coalesce_int(
            _opt_int(summary.get("landscape_extreme_movers_count")),
            default=len(landscape_rows) if isinstance(landscape_rows, Sequence) else 0,
        ),
    )
    high_liq_count = max(
        0,
        _coalesce_int(
            _opt_int(summary.get("lossless_high_liq_mid_large_caps_count")),
            default=len(high_liq_rows) if isinstance(high_liq_rows, Sequence) else 0,
        ),
    )

    landscape_cadence = _cadence_from_track(landscape_rows, 0.60)
    mid_large_cadence = _cadence_from_track(high_liq_rows, 0.75)

    doc_reserve = _opt_int(summary.get("exit_reserve_rpm"))
    if doc_reserve is not None:
        eff_reserve = max(eff_reserve, doc_reserve)
    doc_unprot = _opt_int(doc.get("unprotected_shares_count"))
    if doc_unprot is None:
        doc_unprot = _opt_int(summary.get("unprotected_shares_count"))
    if doc_unprot is not None:
        eff_unprot = max(eff_unprot, doc_unprot)

    policies = _default_grand_ranking_track_policies()
    policies["landscape_extreme_movers"].update(
        {
            "count": landscape_count,
            "ratchet_cadence_secs": landscape_cadence,
            "exit_reserve_rpm": eff_reserve,
            "unprotected_shares_count": eff_unprot,
            "top_symbols": top_landscape,
        }
    )
    policies["lossless_high_liq_mid_large_caps"].update(
        {
            "count": high_liq_count,
            "ratchet_cadence_secs": mid_large_cadence,
            "exit_reserve_rpm": eff_reserve,
            "unprotected_shares_count": eff_unprot,
            "top_symbols": top_high_liq,
        }
    )
    policies["mega_trend_mtf_unanimous"].update(
        {
            "count": mega_count,
            "ratchet_cadence_secs": landscape_cadence,
            "exit_reserve_rpm": eff_reserve,
            "unprotected_shares_count": eff_unprot,
            "top_symbols": top_mega,
        }
    )

    return (
        GrandRankingGainProtectV1(
            available=True,
            schema_version=_opt_str(doc.get("schema_version")),
            source=src,
            mega_trend_unanimous_count=mega_count,
            landscape_extreme_movers_count=landscape_count,
            lossless_high_liq_mid_large_caps_count=high_liq_count,
            landscape_rocket_cadence_secs=landscape_cadence,
            mid_large_cap_cadence_secs=mid_large_cadence,
            exit_reserve_rpm=eff_reserve,
            unprotected_shares_count=eff_unprot,
            top_mega_trend_symbols=top_mega,
            top_landscape_extreme_symbols=top_landscape,
            top_high_liq_mid_large_symbols=top_high_liq,
            per_track_policies=policies,
        ),
        None,
    )


def _summarize_adr0040_real_order_e2e(
    e2e_doc: Mapping[str, Any] | None,
    e2e_ref: SourceManifestRefV1 | None,
    expected_risk_sha: str,
) -> dict[str, Any]:
    """Summarize ADR-0040 real-order E2E receipt without leaking workstation paths or secrets."""
    if not isinstance(e2e_doc, Mapping):
        return {"present": False}
    risk_sha_ok = e2e_doc.get("risk_kernel_sha256_ok")
    if risk_sha_ok is None and _opt_str(e2e_doc.get("risk_kernel_sha256")) is not None:
        risk_sha_ok = e2e_doc.get("risk_kernel_sha256") == expected_risk_sha
    raw_orders = e2e_doc.get("orders")
    orders_default = len(raw_orders) if isinstance(raw_orders, list) else 0
    raw_symbols = e2e_doc.get("symbols")
    symbols = (
        [str(s).strip().upper() for s in raw_symbols if isinstance(s, str) and s.strip()]
        if isinstance(raw_symbols, list)
        else []
    )
    raw_tiers = e2e_doc.get("auto_leverage_tiers")
    return {
        "present": True,
        "fresh": bool(e2e_ref.fresh) if e2e_ref is not None else False,
        "schema_version": _opt_str(e2e_doc.get("schema_version") or e2e_doc.get("schema")),
        "generated_at_utc": _opt_str(
            e2e_doc.get("generated_at_utc")
            or e2e_doc.get("completed_at_utc")
            or e2e_doc.get("updated_at_utc")
        ),
        "session": _opt_str(e2e_doc.get("session")),
        "paper_only": (
            bool(e2e_doc.get("paper_only")) if isinstance(e2e_doc.get("paper_only"), bool) else None
        ),
        "live_execution_enabled": (
            bool(e2e_doc.get("live_execution_enabled"))
            if isinstance(e2e_doc.get("live_execution_enabled"), bool)
            else None
        ),
        "risk_kernel_sha256_ok": bool(risk_sha_ok) if isinstance(risk_sha_ok, bool) else None,
        "unprotected_shares_count": _opt_int(e2e_doc.get("unprotected_shares_count")),
        "orders_placed_count": _coalesce_int(
            _opt_int(e2e_doc.get("orders_placed_count")),
            _opt_int(e2e_doc.get("orders_submitted_count")),
            default=orders_default,
        ),
        "symbols": symbols,
        "verdict": _opt_str(
            e2e_doc.get("verdict") or e2e_doc.get("overall_verdict") or e2e_doc.get("status")
        ),
        "auto_leverage_tiers": (
            _sanitize_json_mapping(raw_tiers) if isinstance(raw_tiers, Mapping) else None
        ),
        "climax_reconcile_reverse_triggered": (
            bool(e2e_doc.get("climax_reconcile_reverse_triggered"))
            if isinstance(e2e_doc.get("climax_reconcile_reverse_triggered"), bool)
            else None
        ),
    }


def _normalize_quality_tier(raw: Any) -> str:
    txt = (_opt_str(raw) or "").upper()
    if txt in (
        "TIER_1_MEGA_FLAGSHIP_LIQUID",
        "TIER_2_MID_INSTITUTIONAL_LIQUID",
        "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
    ):
        return txt
    if txt == "TIER_1":
        return "TIER_1_MEGA_FLAGSHIP_LIQUID"
    if txt == "TIER_2":
        return "TIER_2_MID_INSTITUTIONAL_LIQUID"
    if txt == "TIER_3":
        return "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    return "UNCLASSIFIED"


def _resolve_symbol_foundation_tier(
    symbol: str,
    row_meta: Mapping[str, Any] | None = None,
    persymbol_profiles: Mapping[str, Any] | None = None,
) -> str:
    """Resolve liquidity foundation tier before falling back to `UNCLASSIFIED`."""
    meta_in = row_meta if isinstance(row_meta, Mapping) else {}
    explicit = _normalize_quality_tier(meta_in.get("symbol_quality_tier"))
    if explicit != "UNCLASSIFIED":
        return explicit

    sym = (_opt_str(symbol) or "").upper()
    if not sym:
        return "UNCLASSIFIED"

    from tier0_sota.live.scanner import (
        FLAGSHIP_LIQUID_SYMBOLS,
        classify_symbol_liquidity_quality,
    )

    meta: dict[str, Any] = {str(k): v for k, v in meta_in.items()}
    meta["symbol"] = sym
    ps_prof = (
        persymbol_profiles.get(sym)
        if isinstance(persymbol_profiles, Mapping)
        and isinstance(persymbol_profiles.get(sym), Mapping)
        else None
    )
    if ps_prof is not None:
        if (
            meta.get("dollar_vol") is None
            and meta.get("cum_dollar_volume_m") is None
            and meta.get("dollar_volume_m") is None
            and ps_prof.get("dollar_vol_20d_usd") is not None
        ):
            meta["dollar_vol"] = ps_prof.get("dollar_vol_20d_usd")
        if meta.get("spread_bps") is None and ps_prof.get("spread_bps_est") is not None:
            meta["spread_bps"] = ps_prof.get("spread_bps_est")

    adverse = bool(meta.get("adverse_selection_watch") or meta.get("adverse_selection_blocked"))
    px = _opt_float(
        meta.get("last_price")
        or meta.get("price")
        or meta.get("trigger_price")
        or meta.get("entry_price")
        or meta.get("entry_ref_price")
    )
    sp = _opt_float(meta.get("spread_bps"))
    if sym in FLAGSHIP_LIQUID_SYMBOLS:
        meta.setdefault("is_flagship_liquid", True)
        if adverse or (sp is not None and sp > 18.0) or (px is not None and px < 10.0):
            return "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
        has_dvol = any(
            meta.get(k) is not None
            for k in ("dollar_vol", "cum_dollar_volume_m", "dollar_volume_m")
        )
        if not has_dvol:
            if px is None or px >= 20.0:
                return "TIER_1_MEGA_FLAGSHIP_LIQUID"
            return "TIER_2_MID_INSTITUTIONAL_LIQUID"

    if px is not None:
        tier, _, _ = classify_symbol_liquidity_quality(meta)
        return tier

    if ps_prof is not None:
        dv = _opt_float(ps_prof.get("dollar_vol_20d_usd"))
        if not adverse and dv is not None and dv >= 100_000_000.0 and (sp is None or sp <= 8.0):
            return "TIER_1_MEGA_FLAGSHIP_LIQUID"
        if not adverse and dv is not None and dv >= 15_000_000.0 and (sp is None or sp <= 18.0):
            return "TIER_2_MID_INSTITUTIONAL_LIQUID"
        return "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"

    return "UNCLASSIFIED"


def _merge_candidate_rows_for_scarcity(
    movers_doc: Mapping[str, Any] | None,
    mtf_doc: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    by_sym: dict[str, dict[str, Any]] = {}

    def _absorb(row: Mapping[str, Any], fallback_sym: str | None = None) -> None:
        sym = (_opt_str(row.get("symbol")) or _opt_str(fallback_sym) or "").upper()
        if not sym:
            return
        cur = by_sym.setdefault(sym, {"symbol": sym})
        for k, v in row.items():
            if v is not None or k not in cur:
                cur[str(k)] = v
        cur["symbol"] = sym

    if isinstance(movers_doc, Mapping):
        for list_key in (
            "full_market_top_movers",
            "early_stage_ignition_movers",
            "entries",
            "first_hint_unusual_volume_movers",
        ):
            raw_list = movers_doc.get(list_key)
            if isinstance(raw_list, list):
                for item in raw_list:
                    if isinstance(item, Mapping):
                        _absorb(item)

    if isinstance(mtf_doc, Mapping):
        raw_decs = mtf_doc.get("symbol_mtf_decisions")
        if isinstance(raw_decs, Mapping):
            for sym_k, item in raw_decs.items():
                if isinstance(item, Mapping):
                    _absorb(item, fallback_sym=str(sym_k))
        elif isinstance(raw_decs, list):
            for item in raw_decs:
                if isinstance(item, Mapping):
                    _absorb(item)

    return by_sym


def _sum_exec_counter(
    docs: tuple[Mapping[str, Any] | None, ...],
    top_key: str,
    counter_keys: tuple[str, ...],
) -> int:
    total = 0
    for doc in docs:
        if not isinstance(doc, Mapping):
            continue
        top_val = _opt_int(doc.get(top_key))
        if top_val is not None:
            total += max(0, top_val)
            continue
        rb = doc.get("rate_budget_live_rpm")
        per_acct = rb.get("per_account") if isinstance(rb, Mapping) else None
        if isinstance(per_acct, Mapping):
            for info in per_acct.values():
                if isinstance(info, Mapping) and isinstance(info.get("counters"), Mapping):
                    for ck in counter_keys:
                        total += max(0, _opt_int(info["counters"].get(ck)) or 0)
    return total


def _extract_dynamic_ratchet_cadences(
    live_exec: Mapping[str, Any] | None,
    paper_exec: Mapping[str, Any] | None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for doc in (live_exec, paper_exec):
        if not isinstance(doc, Mapping):
            continue
        rb = doc.get("rate_budget_live_rpm")
        per_acct = rb.get("per_account") if isinstance(rb, Mapping) else None
        if isinstance(per_acct, Mapping):
            for acct_k, info in per_acct.items():
                if not isinstance(info, Mapping):
                    continue
                cad = _opt_float(info.get("dynamic_ratchet_cadence_secs"))
                if cad is not None and cad > 0.0:
                    out[str(acct_k)] = round(cad, 4)
        top_cad = doc.get("dynamic_ratchet_cadence_secs")
        if isinstance(top_cad, Mapping):
            for acct_k, raw_v in top_cad.items():
                cad = _opt_float(raw_v)
                if cad is not None and cad > 0.0:
                    out[str(acct_k)] = round(cad, 4)
    return dict(sorted(out.items()))


def _build_decision_quality_scarcity_summary(
    *,
    venues_summary: VenuesBudgetSummaryV1,
    lossless_trailing: LosslessTrailingSummaryV1,
    live_cov_snap: LaneCoverageSnapshotV1,
    paper_cov_snap: LaneCoverageSnapshotV1,
    live_exec: Mapping[str, Any] | None,
    paper_exec: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    mtf_doc: Mapping[str, Any] | None,
    mtf_ref: SourceManifestRefV1,
    paper_perf: Mapping[str, Any] | None,
    live_lane_perf_doc: Mapping[str, Any] | None,
    live_perf_summary_out: Mapping[str, Any],
    unified_scoreboard_out: Mapping[str, Any],
    persymbol_profiles: Mapping[str, Any] | None = None,
) -> DecisionQualityScarcitySummaryV1:
    """Synthesize fail-closed Decision-Making Quality Under Scarcity telemetry (ADR-0041)."""
    live_slots = sum(1 for p in lossless_trailing.protected_positions if p.environment == "LIVE")
    paper_slots = sum(1 for p in lossless_trailing.protected_positions if p.environment == "PAPER")
    total_slots = live_slots + paper_slots

    live_acct = venues_summary.per_account["ALPACA_LIVE1"]
    live_headroom_per_slot: float | None = None
    if live_acct.used_rpm_60s is not None:
        rem_entry = max(0, live_acct.entry_modify_rpm_budget - live_acct.used_rpm_60s)
        live_headroom_per_slot = round(rem_entry / float(max(1, live_slots)), 2)

    entry_hold_lanes = int(live_cov_snap.entry_hold.get("held") is True) + int(
        paper_cov_snap.entry_hold.get("held") is True
    )
    rotation_depth = 0
    for doc in (live_exec, paper_exec):
        raw_q = (doc or {}).get("next_mover_rotation_queue")
        if isinstance(raw_q, list):
            rotation_depth += len(raw_q)

    candidates = _merge_candidate_rows_for_scarcity(movers_doc, mtf_doc)
    foundation_dist: dict[str, int] = {k: 0 for k in _QUALITY_TIER_KEYS}
    conf_dist: dict[str, int] = {k: 0 for k in _CONFIDENCE_TIER_KEYS}
    lev_dist: dict[str, int] = {k: 0 for k in _AUTO_LEVERAGE_TIER_KEYS}
    scores: list[float] = []
    disarmed_manifest_n = 0
    mtf_reversal_ready_n = 0
    early_ignition_ready_n = 0
    scarcity_penalized_n = 0

    for sym_k, row in candidates.items():
        foundation_dist[
            _resolve_symbol_foundation_tier(
                str(row.get("symbol") or sym_k), row, persymbol_profiles
            )
        ] += 1

        sc = _opt_float(row.get("decisive_confidence_score"))
        if sc is not None:
            sc = max(0.0, min(100.0, sc))
            scores.append(sc)
        raw_tier = (_opt_str(row.get("confidence_tier")) or "").upper()
        raw_mode = (_opt_str(row.get("decisive_setup_mode")) or "").upper()
        raw_disarm = row.get("disarm_reasons")
        has_disarm_reasons = isinstance(raw_disarm, list) and len(raw_disarm) > 0
        has_conf_meta = sc is not None or bool(raw_tier) or bool(raw_mode) or has_disarm_reasons

        is_disarmed = False
        if has_conf_meta:
            if (
                raw_tier == "DISARMED_FALSE_ALARM"
                or raw_mode == "DISARMED_FALSE_ALARM"
                or has_disarm_reasons
                or (sc is not None and sc < 65.0)
            ):
                conf_dist["DISARMED_FALSE_ALARM"] += 1
                disarmed_manifest_n += 1
                is_disarmed = True
            elif raw_tier in _CONFIDENCE_TIER_KEYS:
                conf_dist[raw_tier] += 1
            elif sc is not None:
                if sc >= 85.0:
                    conf_dist["DECISIVE_TIER_S"] += 1
                elif sc >= 70.0:
                    conf_dist["CONFIDENT_TIER_A"] += 1
                else:
                    conf_dist["MICRO_WATCH"] += 1

        raw_lev = (
            _opt_str(row.get("recommended_auto_leverage_tier"))
            or _opt_str(row.get("leverage_tier"))
            or ""
        ).upper()
        if raw_lev in _AUTO_LEVERAGE_TIER_KEYS:
            lev_dist[raw_lev] += 1
        if row.get("scarcity_penalized") is True:
            scarcity_penalized_n += 1

        if not is_disarmed:
            cat_up = (
                (_opt_str(row.get("potential_category")) or "")
                + " "
                + (_opt_str(row.get("setup_archetype")) or "")
                + " "
                + raw_mode
            ).upper()
            stage_up = (
                (_opt_str(row.get("stage")) or "")
                + " "
                + (_opt_str(row.get("potential_category")) or "")
            ).upper()
            if (
                row.get("peak_confirmed") is True
                or row.get("oversold_climax_confirmed") is True
                or "REVERSE" in raw_mode
                or "REVERSAL" in cat_up
            ):
                mtf_reversal_ready_n += 1
            if (
                row.get("early_stage_opportunity") is True
                or row.get("early_ignition_detected") is True
                or row.get("early_extreme_volume_confirmed") is True
                or "IGNITION" in stage_up
                or "FIRST_HINT" in stage_up
            ):
                early_ignition_ready_n += 1

    if sum(conf_dist.values()) == 0:
        fh_sum = (movers_doc or {}).get("first_hint_summary")
        fh_sum_m = fh_sum if isinstance(fh_sum, Mapping) else {}
        explicit_dis = _coalesce_int(
            _opt_int((mtf_doc or {}).get("disarmed_false_alarms_count")),
            _opt_int(fh_sum_m.get("disarmed_false_alarms_count")),
            default=0,
        )
        disarmed_manifest_n = max(0, explicit_dis)

    raw_pos_by_key: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for env_lbl, doc in (("LIVE", live_exec), ("PAPER", paper_exec)):
        for pos in (doc or {}).get("active_positions") or ():
            if not isinstance(pos, Mapping):
                continue
            sym = (_opt_str(pos.get("symbol")) or "").upper()
            acct = _opt_str(pos.get("account")) or ("ALPACA_LIVE1" if env_lbl == "LIVE" else "")
            if sym and acct:
                raw_pos_by_key[(env_lbl, acct, sym)] = pos

    active_pos_foundation_dist: dict[str, int] = {k: 0 for k in _QUALITY_TIER_KEYS}
    for p in lossless_trailing.protected_positions:
        raw_p = raw_pos_by_key.get((p.environment, p.account, p.symbol), {})
        cand_p = candidates.get(p.symbol) or {}
        merged_meta: dict[str, Any] = dict(cand_p)
        merged_meta.update(raw_p)
        if merged_meta.get("entry_price") is None and p.entry_price is not None:
            merged_meta["entry_price"] = p.entry_price
        active_pos_foundation_dist[
            _resolve_symbol_foundation_tier(p.symbol, merged_meta, persymbol_profiles)
        ] += 1

    disarmed_runtime_total = _sum_exec_counter(
        (live_exec, paper_exec),
        "disarmed_false_alarms_total",
        ("disarmed_false_alarms",),
    )

    mtf_present = mtf_doc is not None
    mtf_fresh = bool(mtf_present and mtf_ref.fresh)
    raw_ivs = (mtf_doc or {}).get("intervals")
    if isinstance(raw_ivs, list):
        parsed_ivs = [s for item in raw_ivs if (s := _opt_str(item))]
        mtf_intervals = parsed_ivs if parsed_ivs else list(_DEFAULT_MTF_INTERVALS)
    else:
        mtf_intervals = list(_DEFAULT_MTF_INTERVALS)

    sync_src = (mtf_doc or {}).get("market_indicator_mtf_sync")
    if not isinstance(sync_src, Mapping):
        sync_src = (movers_doc or {}).get("market_indicator_mtf_sync")
    sync_map: Mapping[str, Any] = sync_src if isinstance(sync_src, Mapping) else {}
    mtf_sync_state = _opt_str(sync_map.get("mtf_sync_state")) or "UNAVAILABLE"
    mtf_long_bias = _opt_float(sync_map.get("long_bias_score"))
    mtf_short_bias = _opt_float(sync_map.get("short_bias_score"))

    raw_sym_decs = (mtf_doc or {}).get("symbol_mtf_decisions")
    mtf_syms_eval = len(raw_sym_decs) if isinstance(raw_sym_decs, (Mapping, list)) else 0
    if sum(conf_dist.values()) > 0:
        mtf_decisive_n = (
            conf_dist["DECISIVE_TIER_S"] + conf_dist["CONFIDENT_TIER_A"] + conf_dist["MICRO_WATCH"]
        )
    else:
        mtf_decisive_n = max(0, _opt_int((mtf_doc or {}).get("decisive_candidates_count")) or 0)

    dyn_cadences = _extract_dynamic_ratchet_cadences(live_exec, paper_exec)
    fastest_cad = min(dyn_cadences.values()) if dyn_cadences else None
    subsecond_ready = bool(fastest_cad is not None and fastest_cad < 1.0)

    sb_live = unified_scoreboard_out.get("live")
    sb_live_m: Mapping[str, Any] = sb_live if isinstance(sb_live, Mapping) else {}
    sb_paper = unified_scoreboard_out.get("paper")
    sb_paper_m: Mapping[str, Any] = sb_paper if isinstance(sb_paper, Mapping) else {}

    raw_live_cu = (
        _opt_float(live_perf_summary_out.get("cash_utilization_pct"))
        if _opt_float(live_perf_summary_out.get("cash_utilization_pct")) is not None
        else (
            _opt_float(sb_live_m.get("cash_utilization_pct"))
            if _opt_float(sb_live_m.get("cash_utilization_pct")) is not None
            else _opt_float((live_lane_perf_doc or {}).get("cash_utilization_pct"))
        )
    )
    live_cash_util = (
        round(raw_live_cu, 2) if (raw_live_cu is not None and raw_live_cu >= 0.0) else None
    )

    raw_paper_cu = _opt_float(sb_paper_m.get("cash_utilization_pct"))
    paper_lanes_m: Mapping[str, Any] = (
        paper_perf["per_lane"]
        if isinstance(paper_perf, Mapping) and isinstance(paper_perf.get("per_lane"), Mapping)
        else {}
    )
    if raw_paper_cu is None and paper_lanes_m:
        eq_sum = 0.0
        cash_sum = 0.0
        matched_lanes = 0
        for acct_k, lane_v in paper_lanes_m.items():
            if not isinstance(lane_v, Mapping):
                continue
            eq = _opt_float(lane_v.get("equity"))
            if eq is None or eq <= 0.0:
                continue
            c = _opt_float(lane_v.get("cash"))
            if c is None:
                lane_mv = sum(
                    abs(p.qty * (p.entry_price or 0.0))
                    for p in lossless_trailing.protected_positions
                    if p.environment == "PAPER" and p.account == str(acct_k)
                )
                c = max(0.0, eq - lane_mv)
            eq_sum += eq
            cash_sum += c
            matched_lanes += 1
        if eq_sum > 0.0 and matched_lanes > 0:
            raw_paper_cu = max(0.0, (eq_sum - cash_sum) / eq_sum * 100.0)
    paper_cash_util = (
        round(raw_paper_cu, 2) if (raw_paper_cu is not None and raw_paper_cu >= 0.0) else None
    )

    live_dyn_sizing_on = bool(
        (live_exec or {}).get("dynamic_confidence_sizing_enabled") is True
        or live_perf_summary_out.get("dynamic_confidence_sizing_enabled") is True
    )
    live_auto_lev_on = bool(
        (live_exec or {}).get("auto_leverage_high_confidence_enabled") is True
        or live_perf_summary_out.get("auto_leverage_high_confidence_enabled") is True
    )
    pyramid_total = _sum_exec_counter(
        (live_exec, paper_exec),
        "pyramid_tranches_executed_total",
        ("pyramid_tranches_executed",),
    )
    conf_scaled_total = _sum_exec_counter(
        (live_exec, paper_exec),
        "confidence_scaled_entries_total",
        ("confidence_scaled_entries", "confidence_scaled_live_entries"),
    )

    exec_rb_by_acct: dict[str, Mapping[str, Any]] = {}
    for doc in (live_exec, paper_exec):
        rb = (doc or {}).get("rate_budget_live_rpm")
        per_acct = rb.get("per_account") if isinstance(rb, Mapping) else None
        if isinstance(per_acct, Mapping):
            for acct_k, info in per_acct.items():
                if isinstance(info, Mapping):
                    exec_rb_by_acct[str(acct_k)] = info

    active_lane_posture: dict[str, dict[str, Any]] = {}
    for acct_name, acct_util in venues_summary.per_account.items():
        lane_pos = [p for p in lossless_trailing.protected_positions if p.account == acct_name]
        prof: Mapping[str, Any] = (
            pf.ALPACA_LIVE_LANE_PROFILES.get(acct_name)
            or pf.ALPACA_LANE_PROFILES.get(acct_name)
            or {}
        )
        rb_info = exec_rb_by_acct.get(acct_name, {})
        lane_cu: float | None = None
        if acct_name == "ALPACA_LIVE1":
            lane_cu = live_cash_util
        elif isinstance(paper_lanes_m.get(acct_name), Mapping):
            l_cu = _opt_float(paper_lanes_m[acct_name].get("cash_utilization_pct"))
            if l_cu is not None and l_cu >= 0.0:
                lane_cu = round(l_cu, 2)
            else:
                l_eq = _opt_float(paper_lanes_m[acct_name].get("equity"))
                l_cash = _opt_float(paper_lanes_m[acct_name].get("cash"))
                if l_eq is not None and l_eq > 0.0:
                    if l_cash is None:
                        lane_mv = sum(abs(p.qty * (p.entry_price or 0.0)) for p in lane_pos)
                        l_cash = max(0.0, l_eq - lane_mv)
                    lane_cu = round(max(0.0, (l_eq - l_cash) / l_eq * 100.0), 2)
        active_lane_posture[acct_name] = _sanitize_json_mapping(
            {
                "environment": acct_util.environment,
                "lane_id": acct_util.lane_id,
                "ready": acct_util.ready,
                "active_slots_count": len(lane_pos),
                "max_rpm": acct_util.max_rpm,
                "used_rpm_60s": acct_util.used_rpm_60s,
                "rpm_utilization_pct": acct_util.utilization_pct,
                "rpm_governor_mode": _opt_str(rb_info.get("rpm_governor_mode")),
                "dynamic_ratchet_cadence_secs": dyn_cadences.get(acct_name),
                "handbook_variant": _opt_str(prof.get("handbook_variant")),
                "max_notional_pct": _opt_float(prof.get("max_notional_pct")),
                "risk_per_trade_pct": _opt_float(prof.get("risk_per_trade_pct")),
                "cash_utilization_pct": lane_cu,
                "highest_lock_tier": max((p.lock_tier for p in lane_pos), default=None),
            }
        )

    return DecisionQualityScarcitySummaryV1(
        live_active_slots_count=live_slots,
        paper_active_slots_count=paper_slots,
        total_active_slots_count=total_slots,
        live_rpm_budget_max=live_acct.max_rpm,
        live_rpm_entry_modify_budget=live_acct.entry_modify_rpm_budget,
        live_rpm_exit_reserve=live_acct.exit_reserve_rpm,
        live_rpm_used_60s=live_acct.used_rpm_60s,
        live_rpm_utilization_pct=live_acct.utilization_pct,
        live_rpm_headroom_per_active_slot=live_headroom_per_slot,
        paper_combined_rpm_budget_max=venues_summary.paper_combined_max_rpm,
        paper_alpaca_rpm_used_60s=venues_summary.paper_alpaca_used_rpm_60s,
        live_rpm_governor_mode=venues_summary.live_rpm_governor_mode,
        entry_hold_active_lanes_count=entry_hold_lanes,
        rotation_queue_depth=rotation_depth,
        liquidity_foundation_distribution=foundation_dist,
        active_positions_foundation_distribution=active_pos_foundation_dist,
        decisive_confidence_tier_distribution=conf_dist,
        decisive_confidence_score_min=round(min(scores), 2) if scores else None,
        decisive_confidence_score_median=(
            round(float(statistics.median(scores)), 2) if scores else None
        ),
        decisive_confidence_score_max=round(max(scores), 2) if scores else None,
        disarmed_false_alarms_manifest_count=disarmed_manifest_n,
        disarmed_false_alarms_runtime_total=disarmed_runtime_total,
        mtf_manifest_present=mtf_present,
        mtf_manifest_fresh=mtf_fresh,
        mtf_intervals=mtf_intervals,
        mtf_sync_state=mtf_sync_state,
        mtf_long_bias_score=mtf_long_bias,
        mtf_short_bias_score=mtf_short_bias,
        mtf_symbols_evaluated_count=mtf_syms_eval,
        mtf_decisive_candidates_count=mtf_decisive_n,
        mtf_reversal_ready_count=mtf_reversal_ready_n,
        early_stage_ignition_ready_count=early_ignition_ready_n,
        dynamic_ratchet_cadence_secs=dyn_cadences,
        fastest_ratchet_cadence_secs=fastest_cad,
        subsecond_reaction_ready=subsecond_ready,
        live_cash_utilization_pct=live_cash_util,
        paper_cash_utilization_pct=paper_cash_util,
        live_dynamic_confidence_sizing_enabled=live_dyn_sizing_on,
        live_auto_leverage_high_confidence_enabled=live_auto_lev_on,
        pyramid_tranches_executed_total=pyramid_total,
        confidence_scaled_entries_total=conf_scaled_total,
        recommended_auto_leverage_tiers=lev_dist,
        scarcity_penalized_candidates_count=scarcity_penalized_n,
        active_lane_posture=active_lane_posture,
    )


def build_1000rpm_lossless_workflow_manifest(
    *,
    data_root: Path | None = None,
    manifest_dir: Path | None = None,
    live_manifest_dir: Path | None = None,
    now_utc: datetime | None = None,
    max_age_secs: float = 300.0,
    risk_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate ``tier0.1000rpm-lossless-workflow.v1`` fail-closed from Disk-Z."""
    risk_sha = verify_risk_kernel_sha256(risk_path)

    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    root = resolve_data_root(data_root)
    m_dir = Path(manifest_dir) if manifest_dir is not None else root / "manifests"
    l_dir = (
        Path(live_manifest_dir) if live_manifest_dir is not None else root / "live" / "manifests"
    )

    source_paths: dict[str, Path] = {
        "live_lossless_coverage": l_dir / "lossless_coverage_manifest.json",
        "live_execution_status": l_dir / "paper_farm_execution_status.json",
        "live_promotion_state": l_dir / "live_promotion_state.json",
        "live_account_tier1_telemetry": m_dir / "live_account_tier1_telemetry_manifest.json",
        "live_lane_performance": m_dir / "live_lane_performance_manifest.json",
        "paper_lossless_coverage": m_dir / "lossless_coverage_manifest.json",
        "paper_execution_status": m_dir / "paper_farm_execution_status.json",
        "paper_performance": m_dir / "paper_farm_live_performance_manifest.json",
        "ibkr_status": m_dir / "ibkr_du_4002_live_automation_status.json",
        "tv_compounding_manifest": m_dir / "tv_sota_pack" / "tv_compounding_manifest.json",
        "staged_tv_presets": m_dir / "tv_sota_pack" / "staged_tv_presets.json",
        "whole_market_movers": m_dir / "live_whole_market_movers_manifest.json",
        "grand_market_ranking": m_dir / "grand_market_ranking_manifest.json",
        "multi_interval_sota_decision": m_dir / "multi_interval_sota_decision_manifest.json",
        "h119_prewall_dossier": m_dir / "h119_prewall_dossier.json",
        "nonstop_compounding_loop": m_dir / "nonstop_compounding_loop_status.json",
        "adr0040_real_order_e2e": m_dir / "adr0040_real_order_placed_e2e_manifest.json",
    }

    docs: dict[str, dict[str, Any] | None] = {}
    refs: dict[str, SourceManifestRefV1] = {}
    degraded_reasons: list[str] = []
    missing_or_corrupt_core = False

    from tier0_sota.tv.tickets import pack_error, read_ticket_pack

    pack = m_dir / "tv_sota_pack"
    try:
        state, checked = read_ticket_pack(pack, now_utc=now)
    except (Exception, SystemExit) as exc:
        # A failed observer must not interrupt the independent paper cycle.
        state, checked = {"available": False, "reason": pack_error(exc), "age_secs": None}, {}
    for key, path in source_paths.items():
        if path.parent == pack:
            if key not in checked:
                docs[key] = None
                refs[key] = SourceManifestRefV1(path=str(path), present=False, fresh=False)
                degraded_reasons.append(f"{state['reason'] or 'missing'}:{key}")
                continue
            doc, ref, err_kind = _source_meta(
                path, checked[key], now_utc=now, max_age_secs=max_age_secs
            )
        else:
            doc, ref, err_kind = _read_json_with_meta(path, now_utc=now, max_age_secs=max_age_secs)
        docs[key] = doc
        refs[key] = ref
        if err_kind in ("missing", "corrupt"):
            if not (
                key
                in {
                    "nonstop_compounding_loop",
                    "adr0040_real_order_e2e",
                    "grand_market_ranking",
                    "live_lane_performance",
                    "multi_interval_sota_decision",
                }
                and err_kind == "missing"
            ):
                degraded_reasons.append(f"{err_kind}:{key}")
            if key in _CORE_RUNTIME_KEYS:
                missing_or_corrupt_core = True
        elif err_kind == "future_clock_skew":
            degraded_reasons.append(f"future_clock_skew:{key}")
        elif err_kind == "stale" and key in _CORE_RUNTIME_KEYS:
            degraded_reasons.append(f"stale:{key}")

    live_cov = docs["live_lossless_coverage"]
    live_exec = docs["live_execution_status"]
    live_promo = docs["live_promotion_state"]
    live_t1 = docs["live_account_tier1_telemetry"]
    paper_cov = docs["paper_lossless_coverage"]
    paper_exec = docs["paper_execution_status"]
    paper_perf = docs["paper_performance"]
    ibkr_doc = docs["ibkr_status"]
    tv_comp = docs["tv_compounding_manifest"]
    staged_tv = docs["staged_tv_presets"]
    h119_doc = docs["h119_prewall_dossier"]

    now_ns = int(now.timestamp() * 1_000_000_000)
    raw_sess = (
        _opt_str((live_cov or {}).get("session"))
        or _opt_str((paper_cov or {}).get("session"))
        or _opt_str((live_exec or {}).get("active_session"))
        or _opt_str((paper_exec or {}).get("active_session"))
        or eng.classify_us_equity_session_et(now_ns)
    )
    sess_upper = raw_sess.upper()
    active_sess: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"]
    if sess_upper in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"):
        active_sess = sess_upper  # type: ignore[assignment]
    else:
        active_sess = "CLOSED"

    sess_prof = eng.get_session_protection_profile(active_sess)
    cal = eng.session_calendar_consistency(now.date())
    cal_consistent = bool(cal.get("consistent"))
    cal_source: Literal["upstream", "fallback"] = (
        "upstream" if cal.get("source") == "upstream" else "fallback"
    )
    if not cal_consistent:
        degraded_reasons.append("calendar_fallback_or_mismatch")

    offhours_note = (
        _opt_str((live_cov or {}).get("offhours_exit_note"))
        or _opt_str((paper_cov or {}).get("offhours_exit_note"))
        or (
            "RTH native STOP_MARKET protection"
            if active_sess == "RTH"
            else "Off-hours collared STOP_LIMIT + synthetic tick supervision active"
        )
    )
    session_info = SessionInfoV1(
        active_session=active_sess,
        order_mode=sess_prof.order_mode,
        limit_collar_bps=float(sess_prof.limit_collar_bps),
        outside_rth=bool(sess_prof.outside_rth),
        calendar_consistent=cal_consistent,
        calendar_source=cal_source,
        offhours_exit_note=offhours_note,
    )

    live_acct_util = _extract_account_utilization(
        account="ALPACA_LIVE1",
        environment="LIVE",
        lane_id="LV1_LOSSLESS_TRAIL",
        venue_profile=eng.LIVE_TIERED_VENUE_ID,
        ready=live_cov is not None or live_exec is not None,
        default_max_rpm=eng.EXECUTION_VENUE_PROFILES[eng.LIVE_TIERED_VENUE_ID].max_rpm,
        cov_doc=live_cov,
        exec_doc=live_exec,
        live_t1_doc=live_t1,
        degraded_reasons=degraded_reasons,
    )

    paper_alpaca_vp = (
        _opt_str((paper_perf or {}).get("alpaca_venue_profile")) or "ALPACA_PAPER_1000"
    )
    if paper_alpaca_vp not in eng.EXECUTION_VENUE_PROFILES:
        paper_alpaca_vp = "ALPACA_PAPER_1000"
    paper_default_rpm = eng.EXECUTION_VENUE_PROFILES[paper_alpaca_vp].max_rpm

    per_account: dict[str, AccountRateUtilizationV1] = {"ALPACA_LIVE1": live_acct_util}
    paper_perf_lanes: dict[str, Any] = (
        dict(paper_perf["per_lane"])
        if isinstance(paper_perf, Mapping) and isinstance(paper_perf.get("per_lane"), Mapping)
        else {}
    )
    for acct, lane_id in _ALPACA_PAPER_LANE_IDS.items():
        raw_lane = paper_perf_lanes.get(acct)
        per_account[acct] = _extract_account_utilization(
            account=acct,
            environment="PAPER",
            lane_id=lane_id,
            venue_profile=paper_alpaca_vp,
            ready=paper_cov is not None or paper_exec is not None or acct in paper_perf_lanes,
            default_max_rpm=paper_default_rpm,
            cov_doc=paper_cov,
            exec_doc=paper_exec,
            perf_lane=raw_lane if isinstance(raw_lane, Mapping) else None,
            degraded_reasons=degraded_reasons,
        )

    ibkr_ready = bool(
        isinstance(ibkr_doc, Mapping)
        and ibkr_doc.get("ready") is True
        and refs["ibkr_status"].fresh
    )
    ibkr_prof = eng.EXECUTION_VENUE_PROFILES["IBKR_PAPER_4002"]
    raw_ibkr_max = _opt_int((ibkr_doc or {}).get("rate_budget_max_rpm"))
    if raw_ibkr_max is not None and raw_ibkr_max < 0:
        degraded_reasons.append("corrupt_ibkr_rate_budget")
    ibkr_max_rpm = max(0, _coalesce_int(raw_ibkr_max, default=ibkr_prof.max_rpm))

    raw_ibkr_res = _opt_int((ibkr_doc or {}).get("exit_reserve_rpm"))
    if raw_ibkr_res is not None and raw_ibkr_res < 0:
        degraded_reasons.append("corrupt_ibkr_rate_budget")
    ibkr_res_rpm = (
        max(0, raw_ibkr_res)
        if raw_ibkr_res is not None
        else (
            rk.ProtectiveExitRateBudget(
                ibkr_max_rpm, ibkr_prof.min_exit_reserve_fraction
            ).exit_reserve_rpm
            if ibkr_max_rpm > 0
            else 0
        )
    )

    raw_ibkr_entry = _opt_int((ibkr_doc or {}).get("entry_modify_rpm_budget"))
    if raw_ibkr_entry is not None and raw_ibkr_entry < 0:
        degraded_reasons.append("corrupt_ibkr_rate_budget")
    ibkr_entry_rpm = max(
        0,
        _coalesce_int(
            raw_ibkr_entry,
            default=max(0, ibkr_max_rpm - ibkr_res_rpm),
        ),
    )
    per_account["IBKR_DU_4002"] = AccountRateUtilizationV1(
        account="IBKR_DU_4002",
        environment="PAPER",
        lane_id="IBKR_SMART_24X5",
        venue_profile="IBKR_PAPER_4002",
        ready=ibkr_ready,
        max_rpm=ibkr_max_rpm,
        exit_reserve_rpm=ibkr_res_rpm,
        entry_modify_rpm_budget=ibkr_entry_rpm,
        used_rpm_60s=None,
        utilization_pct=None,
        telemetry_available=False,
    )

    paper_alpaca_used: int | None = None
    paper_alpaca_util: float | None = None
    alpaca_used_vals = [
        per_account[a].used_rpm_60s
        for a in _ALPACA_PAPER_LANE_IDS
        if per_account[a].used_rpm_60s is not None
    ]
    alpaca_max_sum = sum(per_account[a].max_rpm for a in _ALPACA_PAPER_LANE_IDS)
    if alpaca_used_vals:
        paper_alpaca_used = sum(int(v) for v in alpaca_used_vals if v is not None)
        if alpaca_max_sum > 0:
            paper_alpaca_util = round((paper_alpaca_used / float(alpaca_max_sum)) * 100.0, 2)

    paper_combined_max = sum(v.max_rpm for v in per_account.values() if v.environment == "PAPER")
    paper_combined_res = sum(
        v.exit_reserve_rpm for v in per_account.values() if v.environment == "PAPER"
    )

    raw_live_rb_v = (
        live_exec.get("rate_budget_live_rpm") if isinstance(live_exec, Mapping) else None
    )
    raw_live_pa_v = raw_live_rb_v.get("per_account") if isinstance(raw_live_rb_v, Mapping) else None
    live_rb_v = raw_live_pa_v.get("ALPACA_LIVE1") if isinstance(raw_live_pa_v, Mapping) else None
    live_rb_map_v: Mapping[str, Any] = live_rb_v if isinstance(live_rb_v, Mapping) else {}
    venues_summary = VenuesBudgetSummaryV1(
        live_profile=eng.LIVE_TIERED_VENUE_ID,
        live_max_rpm=live_acct_util.max_rpm,
        live_exit_reserve_rpm=live_acct_util.exit_reserve_rpm,
        live_used_rpm_60s=live_acct_util.used_rpm_60s,
        live_utilization_pct=live_acct_util.utilization_pct,
        live_broker_ratelimit_limit=live_acct_util.broker_ratelimit_limit,
        live_broker_ratelimit_remaining=live_acct_util.broker_ratelimit_remaining,
        live_utilization_vs_broker_limit_pct=live_acct_util.utilization_vs_broker_limit_pct,
        live_rpm_governor_mode=_opt_str(live_rb_map_v.get("rpm_governor_mode")),
        live_rate_limit_tier_mismatch=bool(live_rb_map_v.get("rate_limit_tier_mismatch")),
        paper_alpaca_profile=paper_alpaca_vp,
        paper_ibkr_profile="IBKR_PAPER_4002",
        paper_combined_max_rpm=paper_combined_max,
        paper_combined_exit_reserve_rpm=paper_combined_res,
        paper_alpaca_used_rpm_60s=paper_alpaca_used,
        paper_alpaca_utilization_pct=paper_alpaca_util,
        ibkr_gateway_ready=ibkr_ready,
        per_account=per_account,
    )

    live_cov_snap = _build_lane_coverage(
        environment="LIVE",
        cov_doc=live_cov,
        cov_ref=refs["live_lossless_coverage"],
        exec_doc=live_exec,
        session_name=active_sess,
    )
    paper_cov_snap = _build_lane_coverage(
        environment="PAPER",
        cov_doc=paper_cov,
        cov_ref=refs["paper_lossless_coverage"],
        exec_doc=paper_exec,
        session_name=active_sess,
    )
    coverage_section = CoverageSectionV1.model_validate(
        {"live": live_cov_snap, "paper": paper_cov_snap}
    )

    if live_cov_snap.available and not live_cov_snap.all_shares_protected:
        degraded_reasons.append("live_unprotected_shares")
    if paper_cov_snap.available and not paper_cov_snap.all_shares_protected:
        degraded_reasons.append("paper_unprotected_shares")
    if live_cov_snap.entry_hold.get("held") is True:
        degraded_reasons.append("live_entry_held")
    if paper_cov_snap.entry_hold.get("held") is True:
        degraded_reasons.append("paper_entry_held")
    for lane_name, exec_doc in (("live", live_exec), ("paper", paper_exec)):
        failing = _reconcile_failing_error_type(exec_doc)
        if failing is not None:
            degraded_reasons.append(f"{lane_name}_reconcile_failing:{failing}")

    lossless_trailing = _collect_trailing_and_positions(
        live_cov=live_cov,
        paper_cov=paper_cov,
        live_exec=live_exec,
        paper_exec=paper_exec,
        live_cov_snap=live_cov_snap,
        paper_cov_snap=paper_cov_snap,
    )

    feeds_telemetry = _build_feeds_telemetry(
        now_utc=now,
        max_age_secs=max_age_secs,
        live_cov=live_cov,
        paper_cov=paper_cov,
        live_exec=live_exec,
        paper_exec=paper_exec,
        staged_tv=staged_tv,
    )

    cov_live_exec = (live_cov or {}).get("live_execution_enabled")
    exec_live_exec = (live_exec or {}).get("live_execution_enabled")
    live_exec_enabled = bool(cov_live_exec is True or exec_live_exec is True)
    if (
        isinstance(cov_live_exec, bool)
        and isinstance(exec_live_exec, bool)
        and cov_live_exec != exec_live_exec
    ):
        degraded_reasons.append("live_execution_enabled_mismatch")

    paper_only_enforced = bool(
        not live_exec_enabled
        and (paper_cov is None or paper_cov.get("paper_only") is not False)
        and (paper_exec is None or paper_exec.get("paper_only") is not False)
        and (paper_cov is None or paper_cov.get("live_execution_enabled") is not True)
        and (paper_exec is None or paper_exec.get("live_execution_enabled") is not True)
    )
    if not paper_only_enforced:
        degraded_reasons.append("paper_only_not_enforced")

    raw_exec_lineage = (live_exec or {}).get("owner_lineage_enabled")
    raw_cov_lineage = (live_cov or {}).get("owner_lineage_enabled")
    code_lineage_enabled = getattr(pf, "LIVE_LINEAGE_ENTRIES_ENABLED", False) is True
    if live_cov is None or live_exec is None:
        owner_lineage_enabled = False
    elif isinstance(raw_exec_lineage, bool):
        owner_lineage_enabled = bool(raw_exec_lineage and raw_cov_lineage is not False)
    elif isinstance(raw_cov_lineage, bool):
        owner_lineage_enabled = raw_cov_lineage
    else:
        owner_lineage_enabled = code_lineage_enabled

    raw_exec_micro = (live_exec or {}).get("micro_live_1share_enabled")
    raw_cov_micro = (live_cov or {}).get("micro_live_1share_enabled")
    raw_t1_micro = (
        ((live_t1 or {}).get("micro_live_1share") or {}).get("enabled")
        if isinstance((live_t1 or {}).get("micro_live_1share"), Mapping)
        else None
    )
    if isinstance(raw_exec_micro, bool):
        micro_live_1share_enabled = raw_exec_micro
    elif isinstance(raw_cov_micro, bool):
        micro_live_1share_enabled = raw_cov_micro
    elif isinstance(raw_t1_micro, bool):
        micro_live_1share_enabled = raw_t1_micro
    else:
        micro_live_1share_enabled = False
    micro_live_max_qty = max(
        1,
        _coalesce_int(
            _opt_int((live_exec or {}).get("micro_live_max_qty")),
            _opt_int((live_cov or {}).get("micro_live_max_qty")),
            default=1,
        ),
    )
    raw_live_rb = live_exec.get("rate_budget_live_rpm") if isinstance(live_exec, Mapping) else None
    raw_live_pa = raw_live_rb.get("per_account") if isinstance(raw_live_rb, Mapping) else None
    live_rb_acct = raw_live_pa.get("ALPACA_LIVE1") if isinstance(raw_live_pa, Mapping) else None
    raw_live_cnt = live_rb_acct.get("counters") if isinstance(live_rb_acct, Mapping) else None
    live_acct_cnt: Mapping[str, Any] = raw_live_cnt if isinstance(raw_live_cnt, Mapping) else {}
    live_1share_counters = {
        "entries_submitted": max(
            0,
            _coalesce_int(
                _opt_int((live_exec or {}).get("orders_submitted_total")),
                _opt_int(live_acct_cnt.get("orders_submitted")),
                default=0,
            ),
        ),
        "fills_confirmed": max(
            0,
            _coalesce_int(
                _opt_int((live_exec or {}).get("fills_confirmed_total")),
                _opt_int(live_acct_cnt.get("fills")),
                default=0,
            ),
        ),
        "auto_reverses_dispatched": max(
            0,
            _coalesce_int(
                _opt_int((live_exec or {}).get("auto_reverses_dispatched_total")),
                _opt_int(live_acct_cnt.get("reverses")),
                default=0,
            ),
        ),
        "rapid_reentries_admitted": max(
            0,
            _coalesce_int(
                _opt_int((live_exec or {}).get("rapid_reentries_admitted_total")),
                _opt_int(live_acct_cnt.get("reentries")),
                default=0,
            ),
        ),
        "reentry_cooldown_blocks": max(
            0, _opt_int((live_exec or {}).get("reentry_cooldown_blocks_total")) or 0
        ),
        "adverse_below_entry_cuts": max(
            0,
            _coalesce_int(
                _opt_int((live_exec or {}).get("adverse_below_entry_cuts_total")),
                _opt_int(live_acct_cnt.get("adverse_below_entry_cuts")),
                default=0,
            ),
        ),
    }

    movers_summary = _summarize_movers_by_side(docs.get("whole_market_movers"))
    compounding_status = _summarize_compounding_loop(
        docs.get("nonstop_compounding_loop"),
        refs["nonstop_compounding_loop"],
        risk_sha,
    )
    adr0040_real_order_e2e = _summarize_adr0040_real_order_e2e(
        docs.get("adr0040_real_order_e2e"),
        refs["adr0040_real_order_e2e"],
        risk_sha,
    )
    paper_exit_reserves = [
        v.exit_reserve_rpm for v in venues_summary.per_account.values() if v.environment == "PAPER"
    ]
    grand_ranking_gp, grand_ranking_err = _summarize_grand_ranking_gain_protect(
        docs.get("grand_market_ranking"),
        docs.get("whole_market_movers"),
        expected_risk_sha=risk_sha,
        exit_reserve_rpm=min(paper_exit_reserves) if paper_exit_reserves else 100,
        unprotected_shares_count=lossless_trailing.unprotected_shares_count,
    )
    if grand_ranking_err is not None:
        degraded_reasons.append(grand_ranking_err)

    live_orders_raw = (live_t1 or {}).get("open_orders")
    live_orders_count = len(live_orders_raw) if isinstance(live_orders_raw, list) else 0
    live_open_positions_count = _coalesce_int(
        _opt_int((live_t1 or {}).get("live_open_positions_count")),
        default=len([p for p in lossless_trailing.protected_positions if p.environment == "LIVE"]),
    )
    tier1_state = {
        "enabled": True,
        "venue_profile": eng.LIVE_TIERED_VENUE_ID,
        "owner_lineage_enabled": owner_lineage_enabled,
        "micro_live_1share_enabled": micro_live_1share_enabled,
        "micro_live_max_qty": micro_live_max_qty,
        "execution_status": live_cov_snap.execution_status,
        "live_open_positions_count": live_open_positions_count,
        "dormant_or_pending_orders_count": live_orders_count,
        "live_1share_counters": live_1share_counters,
    }

    raw_cloud = tv_comp.get("tv_cloud_mcp_sync_summary") if isinstance(tv_comp, Mapping) else None
    tv_cloud: dict[str, Any] = dict(raw_cloud) if isinstance(raw_cloud, Mapping) else {}
    raw_lanes = tv_comp.get("paper_farm_lanes_summary") if isinstance(tv_comp, Mapping) else None
    tv_lanes: dict[str, Any] = dict(raw_lanes) if isinstance(raw_lanes, Mapping) else {}
    tier2_state = {
        "reason": state["reason"],
        "venue_profile": _opt_str((tv_comp or {}).get("venue_profile")) or paper_alpaca_vp,
        "semi_auto_confirmed": bool((tv_comp or {}).get("semi_auto_confirmed") is True),
        "micro_live_1share_enabled": micro_live_1share_enabled,
        "micro_live_max_qty": micro_live_max_qty,
        "tickets_count": _opt_int((tv_comp or {}).get("tickets_count")),
        "ready_tickets_count": _opt_int((tv_comp or {}).get("ready_tickets_count")),
        "staged_presets_total": _opt_int((tv_comp or {}).get("staged_presets_total")),
        "coordination_ready_count": _opt_int(tv_lanes.get("ready_for_operator_confirm_count")),
        "cloud_watchlist_symbol_count": _opt_int(tv_cloud.get("cloud_watchlist_symbol_count")),
        "tv_compounding_generated_at_et": _opt_str((tv_comp or {}).get("generated_at_et")),
        "early_movers_summary": movers_summary,
    }

    # Local pack completeness is independent of a TradingView cloud observation.
    required_counts = (
        "tickets_count",
        "ready_tickets_count",
        "staged_presets_total",
        "coordination_ready_count",
    )
    if any(tier2_state[key] is None for key in required_counts):
        tier2_state["reason"] = state["reason"] or "MISSING_TV_FIGURES"

    raw_legs = live_promo.get("legs") if isinstance(live_promo, Mapping) else None
    legs_map: dict[str, Any] = dict(raw_legs) if isinstance(raw_legs, Mapping) else {}
    raw_long = legs_map.get("LONG")
    long_leg: dict[str, Any] = dict(raw_long) if isinstance(raw_long, Mapping) else {}
    raw_short = legs_map.get("SHORT")
    short_leg: dict[str, Any] = dict(raw_short) if isinstance(raw_short, Mapping) else {}
    h119_verdict = _opt_str((h119_doc or {}).get("verdict"))
    h119_per_leg = (
        {str(k): str(v) for k, v in h119_doc["per_leg_verdict"].items()}
        if isinstance(h119_doc, Mapping) and isinstance(h119_doc.get("per_leg_verdict"), Mapping)
        else None
    )
    h119_ready = bool(
        h119_doc is not None
        and h119_verdict == "PROMOTE"
        and h119_doc.get("risk_kernel_sha256") == risk_sha
        and h119_doc.get("unprotected_shares_count") == 0
    )
    cap_step = long_leg.get("capital_step")
    tier3_state = {
        "live_execution_enabled": live_exec_enabled,
        "long_status": _opt_str(long_leg.get("status")) or "UNKNOWN",
        "short_status": _opt_str(short_leg.get("status")) or "UNKNOWN",
        "long_hold_reasons": _sanitize_json_value(list(long_leg.get("hold_reasons") or [])),
        "short_hold_reasons": _sanitize_json_value(list(short_leg.get("hold_reasons") or [])),
        "capital_step": _sanitize_json_mapping(cap_step) if isinstance(cap_step, Mapping) else {},
        "h119_regime_gate": {
            "present": h119_doc is not None,
            "hypothesis_id": _opt_str((h119_doc or {}).get("hypothesis_id")),
            "verdict": h119_verdict,
            "per_leg_verdict": h119_per_leg,
            "prewall_cutoff_iso": _opt_str((h119_doc or {}).get("prewall_cutoff_iso")),
            "ready_for_tier3": h119_ready,
        },
    }

    manifest_health: Literal["OK", "DEGRADED", "INCOMPLETE"]
    if missing_or_corrupt_core:
        manifest_health = "INCOMPLETE"
    elif degraded_reasons:
        manifest_health = "DEGRADED"
    else:
        manifest_health = "OK"

    live_lane_perf_doc = docs.get("live_lane_performance")
    live_perf_summary_out: dict[str, Any] = {}
    unified_scoreboard_out: dict[str, Any] = {}
    if isinstance(live_lane_perf_doc, Mapping):
        if isinstance(live_lane_perf_doc.get("live_summary"), Mapping):
            live_perf_summary_out = _sanitize_json_mapping(live_lane_perf_doc["live_summary"])
        if isinstance(live_lane_perf_doc.get("unified_performance_scoreboard"), Mapping):
            unified_scoreboard_out = _sanitize_json_mapping(
                live_lane_perf_doc["unified_performance_scoreboard"]
            )

    persymbol_profiles: Mapping[str, Any] | None = None
    ps_path = m_dir / "persymbol_mtf_volume_playback_quality_manifest.json"
    if ps_path.is_file():
        try:
            ps_raw = read_json_retry(ps_path)
            if isinstance(ps_raw, Mapping) and isinstance(
                ps_raw.get("per_symbol_profiles"), Mapping
            ):
                persymbol_profiles = ps_raw["per_symbol_profiles"]
        except (OSError, ValueError):
            persymbol_profiles = None

    decision_quality_scarcity = _build_decision_quality_scarcity_summary(
        venues_summary=venues_summary,
        lossless_trailing=lossless_trailing,
        live_cov_snap=live_cov_snap,
        paper_cov_snap=paper_cov_snap,
        live_exec=live_exec,
        paper_exec=paper_exec,
        movers_doc=docs.get("whole_market_movers"),
        mtf_doc=docs.get("multi_interval_sota_decision"),
        mtf_ref=refs["multi_interval_sota_decision"],
        paper_perf=paper_perf,
        live_lane_perf_doc=live_lane_perf_doc,
        live_perf_summary_out=live_perf_summary_out,
        unified_scoreboard_out=unified_scoreboard_out,
        persymbol_profiles=persymbol_profiles,
    )

    model = WorkflowManifestV1(
        schema_version=WORKFLOW_MANIFEST_SCHEMA,
        generated_at_utc=now.isoformat(),
        manifest_health=manifest_health,
        degraded_reasons=sorted(set(degraded_reasons)),
        paper_only_enforced=paper_only_enforced,
        live_execution_enabled=live_exec_enabled,
        micro_live_1share_enabled=micro_live_1share_enabled,
        micro_live_max_qty=micro_live_max_qty,
        session=session_info,
        venues=venues_summary,
        lossless_trailing=lossless_trailing,
        coverage=coverage_section,
        feeds=feeds_telemetry,
        tiers=TiersStateV1(
            tier1_protective=tier1_state,
            tier2_tv_half_auto=tier2_state,
            tier3_merit_gate=tier3_state,
        ),
        decision_quality_scarcity=decision_quality_scarcity,
        movers_summary=movers_summary,
        compounding_status=compounding_status,
        adr0040_real_order_e2e=adr0040_real_order_e2e,
        grand_ranking_gain_protect=grand_ranking_gp,
        live_lane_performance=live_perf_summary_out,
        unified_performance_scoreboard=unified_scoreboard_out,
        manifests=refs,
        risk_kernel_sha256=risk_sha,
    )
    return model.model_dump(mode="json")


def write_1000rpm_lossless_workflow_manifest(
    *,
    data_root: Path | None = None,
    manifest_dir: Path | None = None,
    live_manifest_dir: Path | None = None,
    output_path: Path | None = None,
    now_utc: datetime | None = None,
    max_age_secs: float = 300.0,
    risk_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build, validate, and atomically write ``1000rpm_lossless_workflow_manifest.json``."""
    payload = build_1000rpm_lossless_workflow_manifest(
        data_root=data_root,
        manifest_dir=manifest_dir,
        live_manifest_dir=live_manifest_dir,
        now_utc=now_utc,
        max_age_secs=max_age_secs,
        risk_path=risk_path,
    )
    target = (
        Path(output_path)
        if output_path is not None
        else default_workflow_manifest_path(data_root, manifest_dir=manifest_dir)
    )
    atomic_write_json(target, payload, allow_nan=False)
    return target, payload


__all__ = [
    "AccountRateUtilizationV1",
    "AutoGainLockTiersV1",
    "CoverageSectionV1",
    "DecisionQualityScarcitySummaryV1",
    "EXPECTED_RISK_SHA256",
    "FeedEndpointTelemetryV1",
    "FeedsTelemetryV1",
    "GrandRankingGainProtectV1",
    "LaneCoverageSnapshotV1",
    "LosslessTrailingSummaryV1",
    "ProtectedPositionSummaryV1",
    "SessionInfoV1",
    "SourceManifestRefV1",
    "TiersStateV1",
    "VenuesBudgetSummaryV1",
    "WORKFLOW_MANIFEST_FILENAME",
    "WORKFLOW_MANIFEST_SCHEMA",
    "WorkflowManifestV1",
    "build_1000rpm_lossless_workflow_manifest",
    "default_workflow_manifest_path",
    "resolve_data_root",
    "verify_risk_kernel_sha256",
    "write_1000rpm_lossless_workflow_manifest",
]
