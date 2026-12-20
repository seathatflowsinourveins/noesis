"""Upstream-native Dagster Definitions & active Dual-Flywheel compounding asset graph."""

import contextlib
import hashlib
import json
import os
import re
import sys
import tomllib
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from decimal import Decimal
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from dagster import (
    Config,
    DefaultScheduleStatus,
    Definitions,
    ScheduleDefinition,
    asset,
    define_asset_job,
    job,
    op,
)

if TYPE_CHECKING:
    from evals.decimal_meter import BankedPoolBalance

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_DEFAULT_SIM_COST_BPS_1X = 4.0
_DEFAULT_SIM_COST_BPS_2X = 8.0
# Official PEP 440 Appendix B canonical version grammar (exact match to packaging.version.Version;
# stdlib-only so `just deptry` stays 0-issue without importing undeclared transitive `packaging`).
_PEP440_VERSION_RE = re.compile(
    r"^\s*v?"
    r"(?:(?:(?P<epoch>[0-9]+)!)?)"
    r"(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?P<pre>[-_\.]?(?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)[-_\.]?(?P<pre_n>[0-9]+)?)?"
    r"(?P<post>(?:-(?P<post_n1>[0-9]+))|(?:[-_\.]?(?P<post_l>post|rev|r)[-_\.]?(?P<post_n2>[0-9]+)?))?"
    r"(?P<dev>[-_\.]?(?P<dev_l>dev)[-_\.]?(?P<dev_n>[0-9]+)?)?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_\.][a-z0-9]+)*))?"
    r"\s*$",
    re.IGNORECASE | re.ASCII,
)
_HFTBACKTEST_LAST_RELEASE_DATE = date(2025, 12, 10)
_HFTBACKTEST_STALENESS_DAYS = 365
_PROMPTFOO_LAST_AUDITED_DATE = date(2026, 11, 27)
_PROMPTFOO_AUDIT_CADENCE_DAYS = 90
_XERJ_PINNED_VERSION = "1.0.0-rc.105"
_XERJ_LAST_AUDITED_DATE = date(2026, 11, 29)
_XERJ_AUDIT_CADENCE_DAYS = 90
_DUCKLAKE_LAST_AUDITED_DATE = date(2026, 11, 29)
_DUCKLAKE_AUDIT_CADENCE_DAYS = 90
PREWALL_LAKE_MANIFEST_SCHEMA = "tier0.prewall-lake-manifest.v2"


def _installed_pkg_version(dist_name: str) -> str:
    try:
        return pkg_version(dist_name)
    except PackageNotFoundError:
        return "not-installed"


def _parse_pep440_prerelease(ver: str) -> tuple[bool, bool]:
    """Return `(valid_pep440, is_prerelease)` matching `packaging.version.Version.is_prerelease`."""
    if not ver or ver == "not-installed":
        return False, False
    match = _PEP440_VERSION_RE.match(ver)
    if match is None:
        return False, False
    return True, bool(match.group("pre") or match.group("dev"))


def _evaluate_upstream_watch_triggers(*, today_utc: date | None = None) -> dict[str, Any]:
    """Mechanize ADR-0016/ADR-0024 upstream version, freshness, and license review watches."""
    ref_day = today_utc or datetime.now(UTC).date()
    nautilus_ver = _installed_pkg_version("nautilus_trader")
    nautilus_installed, nautilus_is_prerelease = _parse_pep440_prerelease(nautilus_ver)
    nautilus_reverify = (not nautilus_installed) or nautilus_is_prerelease

    hft_ver = _installed_pkg_version("hftbacktest")
    hft_days = max(0, (ref_day - _HFTBACKTEST_LAST_RELEASE_DATE).days)
    hft_stale = hft_days > _HFTBACKTEST_STALENESS_DAYS

    pf_days = max(0, (ref_day - _PROMPTFOO_LAST_AUDITED_DATE).days)
    pf_due = pf_days >= _PROMPTFOO_AUDIT_CADENCE_DAYS

    xerj_days = max(0, (ref_day - _XERJ_LAST_AUDITED_DATE).days)
    xerj_due = xerj_days >= _XERJ_AUDIT_CADENCE_DAYS

    ducklake_days = max(0, (ref_day - _DUCKLAKE_LAST_AUDITED_DATE).days)
    ducklake_due = ducklake_days >= _DUCKLAKE_AUDIT_CADENCE_DAYS
    duckdb_ver = _installed_pkg_version("duckdb")

    return {
        "nautilus_ga_reverification": {
            "check_kind": "installed_package_metadata",
            "package": "nautilus_trader",
            "pinned_version": nautilus_ver,
            "installed": nautilus_installed,
            "is_prerelease": nautilus_is_prerelease,
            "ga_reverification_required": nautilus_reverify,
            "adr_ref": "ADR-0016",
        },
        "hftbacktest_release_freshness": {
            "check_kind": "calendar_review_timer",
            "package": "hftbacktest",
            "pinned_version": hft_ver,
            "last_verified_release_date": _HFTBACKTEST_LAST_RELEASE_DATE.isoformat(),
            "days_since_upstream_release": hft_days,
            "staleness_threshold_days": _HFTBACKTEST_STALENESS_DAYS,
            "staleness_review_due": hft_stale,
            "adr_ref": "ADR-0016",
        },
        "promptfoo_quarterly_license_audit": {
            "check_kind": "calendar_review_timer",
            "upstream": "promptfoo/promptfoo",
            "spdx_license": "MIT",
            "acquisition_watch": "OpenAI acquisition watch (MIT license & neutrality)",
            "last_audited_utc": _PROMPTFOO_LAST_AUDITED_DATE.isoformat(),
            "cadence_days": _PROMPTFOO_AUDIT_CADENCE_DAYS,
            "days_since_audit": pf_days,
            "audit_due": pf_due,
            "adr_ref": "ADR-0024",
        },
        "xerj_rc_freshness": {
            "check_kind": "calendar_review_timer",
            "upstream": "xerj-org/xerj",
            "pinned_version": _XERJ_PINNED_VERSION,
            "spdx_license": "Apache-2.0",
            "last_audited_utc": _XERJ_LAST_AUDITED_DATE.isoformat(),
            "cadence_days": _XERJ_AUDIT_CADENCE_DAYS,
            "days_since_audit": xerj_days,
            "review_due": xerj_due,
            "adr_ref": "ADR-0024",
        },
        "ducklake_l11_pilot": {
            "check_kind": "calendar_review_timer",
            "upstream": "duckdb/ducklake",
            "owner": "DuckDB Foundation",
            "layer": "L1",
            "status": "graduated_L1",
            "ducklake_format_version": "1.1",
            "spdx_license": "MIT",
            "duckdb_version": duckdb_ver,
            "pilot_helper": "tier0_sota.provenance:DuckLakeSnapshotLedger",
            "priority_ahead_of": "apache/iceberg-python",
            "last_audited_utc": _DUCKLAKE_LAST_AUDITED_DATE.isoformat(),
            "cadence_days": _DUCKLAKE_AUDIT_CADENCE_DAYS,
            "days_since_audit": ducklake_days,
            "review_due": ducklake_due,
            "adr_ref": "ADR-0028",
        },
    }


def _resolve_data_root() -> Path:
    default_root = r"Z:\sota-data" if os.name == "nt" else str(Path.home() / "sota-data")
    return Path(os.environ.get("TIER0_DATA_ROOT", "").strip() or default_root)


def _write_json_atomic(path: Path, payload: dict[str, Any], *, sort_keys: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=sort_keys) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@asset
def prewall_pit_audit() -> dict[str, object]:
    """Expose causal pre-wall cutoff date, lake status, and ALFRED vintage presence."""
    from tier0_sota.discovery import DISCOVERY_WALL_ISO

    data_root = _resolve_data_root()
    lake = data_root / "prewall-lake"
    return {
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "data_root": str(data_root),
        "prewall_lake_exists": lake.exists(),
        "alfred_vintages_present": (
            lake / "public-tables" / "alfred_macro_vintages.parquet"
        ).is_file(),
    }


@asset
def risk_kernel_sha256_attestation() -> dict[str, object]:
    """Verify immutable Rule-612 Decimal risk kernel digest and static bounds."""
    from tier0_sota.risk import (
        DAILY_DRAWDOWN_BREAKER_PCT,
        MAX_STOP_LOSS_PCT,
        MIN_EXIT_RATE_RESERVE_FRACTION,
    )

    risk_path = Path(__file__).resolve().with_name("risk.py")
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    return {
        "sha256": digest,
        "sha256_match": digest == EXPECTED_RISK_SHA256,
        "max_stop_loss_pct": str(MAX_STOP_LOSS_PCT),
        "daily_drawdown_breaker_pct": str(DAILY_DRAWDOWN_BREAKER_PCT),
        "min_exit_rate_reserve_fraction": str(MIN_EXIT_RATE_RESERVE_FRACTION),
    }


def _read_json_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _summarize_tv_half_auto(
    manifests_dir: Path, perf_doc: dict[str, Any] | None = None
) -> dict[str, Any]:
    perf_tv = (
        dict(perf_doc["tv_half_auto"])
        if isinstance(perf_doc, dict) and isinstance(perf_doc.get("tv_half_auto"), dict)
        else {}
    )
    comp = _read_json_optional(manifests_dir / "tv_sota_pack" / "tv_compounding_manifest.json")
    raw_shas = comp.get("pine_shas")
    pine_shas: dict[str, Any] = raw_shas if isinstance(raw_shas, dict) else {}
    pine_count = len(pine_shas) or (1 if comp.get("pine_omni_sha256") else 0)
    return {
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "qty": 1,
        "active_session": str(
            comp.get("active_session") or perf_tv.get("active_session") or "CLOSED"
        ),
        "tickets_count": int(comp.get("tickets_count") or perf_tv.get("tickets_count") or 0),
        "ready_tickets_count": int(
            comp.get("ready_tickets_count") or perf_tv.get("ready_tickets_count") or 0
        ),
        "standby_presets_count": int(
            comp.get("standby_presets_count") or perf_tv.get("standby_presets_count") or 0
        ),
        "staged_presets_total": int(
            perf_tv.get("staged_presets_total") or comp.get("staged_count") or 0
        ),
        "duckdb_audit_rows": int(
            comp.get("duckdb_audit_rows") or perf_tv.get("duckdb_audit_rows") or 0
        ),
        "unusual_vol_count": max(
            int(comp.get("unusual_vol_count") or 0)
            + int(comp.get("standby_unusual_vol_count") or 0),
            int(perf_tv.get("unusual_vol_count") or 0),
        ),
        "darkpool_hits_count": max(
            int(comp.get("darkpool_hits_count") or 0)
            + int(comp.get("standby_darkpool_hits_count") or 0),
            int(perf_tv.get("darkpool_hits_count") or 0),
        ),
        "darkpool_trf_covered_count": max(
            int(comp.get("darkpool_trf_covered_count") or 0),
            int(perf_tv.get("darkpool_trf_covered_count") or 0),
        ),
        "pine_scripts_hashed": pine_count,
    }


_DEFAULT_PAPER_PERF_MAX_AGE_SECONDS = 900.0
_MAX_PAPER_PERF_FUTURE_SKEW_SECONDS = 60.0
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _paper_perf_max_age_seconds() -> float:
    raw = os.environ.get("TIER0_PAPER_PERF_MAX_AGE_SECONDS", "").strip()
    if not raw:
        return _DEFAULT_PAPER_PERF_MAX_AGE_SECONDS
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    if not (val >= 0.0) or val == float("inf"):
        return 0.0
    return val


def _parse_utc_iso_timestamp(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def _read_companion_sha256(witness_path: Path) -> tuple[bool, str | None]:
    if not witness_path.exists() and not witness_path.is_symlink():
        return False, None
    if not witness_path.is_file():
        return True, None
    try:
        first_token = witness_path.read_text(encoding="utf-8").strip().split()[0].lower()
    except (OSError, IndexError, UnicodeDecodeError):
        return True, None
    return True, first_token if _SHA256_HEX_RE.fullmatch(first_token) else None


@asset
def paper_farm_performance_snapshot() -> dict[str, object]:
    """Read fail-closed Paper Farm performance manifest without touching live brokers."""
    from tier0_sota.live.performance import (
        PAPER_FARM_PERFORMANCE_DIGEST_FIELD,
        PAPER_FARM_PERFORMANCE_SCHEMA_VERSION,
        compute_paper_farm_performance_payload_sha256,
    )

    manifests_dir = _resolve_data_root() / "manifests"
    manifest_path = manifests_dir / "paper_farm_live_performance_manifest.json"
    if not manifest_path.is_file():
        return {
            "present": False,
            "valid": False,
            "status": "missing",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": None,
            "content_sha256": None,
            "canonical_payload_integrity_verified": False,
            "raw_producer_witness_verified": False,
            "witness_status": "missing",
        }
    try:
        raw_bytes = manifest_path.read_bytes()
    except OSError:
        return {
            "present": False,
            "valid": False,
            "status": "missing",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": None,
            "content_sha256": None,
            "canonical_payload_integrity_verified": False,
            "raw_producer_witness_verified": False,
            "witness_status": "missing",
        }
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {
            "present": False,
            "valid": False,
            "status": "invalid_json",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": None,
            "content_sha256": content_sha256,
            "canonical_payload_integrity_verified": False,
            "raw_producer_witness_verified": False,
            "witness_status": "missing",
        }
    if not isinstance(payload, dict) or len(payload) == 0:
        return {
            "present": False,
            "valid": False,
            "status": "empty",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": None,
            "content_sha256": content_sha256,
            "canonical_payload_integrity_verified": False,
            "raw_producer_witness_verified": False,
            "witness_status": "missing",
        }

    raw_ts = payload.get("generated_at_utc")
    ts_str = raw_ts.strip() if isinstance(raw_ts, str) and raw_ts.strip() else None

    schema_ver = payload.get("schema_version")
    summary = payload.get("summary")
    per_lane = payload.get("per_lane")
    if (
        schema_ver != PAPER_FARM_PERFORMANCE_SCHEMA_VERSION
        or not isinstance(summary, dict)
        or not isinstance(per_lane, dict)
        or payload.get("paper_only") is not True
        or payload.get("live_execution_enabled") is not False
    ):
        return {
            "present": False,
            "valid": False,
            "status": "legacy",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": ts_str,
            "content_sha256": content_sha256,
            "canonical_payload_integrity_verified": False,
            "raw_producer_witness_verified": False,
            "witness_status": "missing",
        }

    parsed_ts = _parse_utc_iso_timestamp(ts_str)
    max_age_s = _paper_perf_max_age_seconds()
    if parsed_ts is None:
        return {
            "present": False,
            "valid": False,
            "status": "stale",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": ts_str,
            "content_sha256": content_sha256,
            "canonical_payload_integrity_verified": False,
            "raw_producer_witness_verified": False,
            "witness_status": "missing",
        }
    age_seconds = (datetime.now(UTC) - parsed_ts).total_seconds()
    if age_seconds > max_age_s or age_seconds < -_MAX_PAPER_PERF_FUTURE_SKEW_SECONDS:
        return {
            "present": False,
            "valid": False,
            "status": "stale",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": ts_str,
            "content_sha256": content_sha256,
            "age_seconds": round(age_seconds, 3),
            "canonical_payload_integrity_verified": False,
            "raw_producer_witness_verified": False,
            "witness_status": "missing",
        }

    stored_payload_sha = payload.get(PAPER_FARM_PERFORMANCE_DIGEST_FIELD)
    try:
        computed_payload_sha = compute_paper_farm_performance_payload_sha256(payload)
    except (TypeError, ValueError):
        computed_payload_sha = ""
    canonical_ok = (
        isinstance(stored_payload_sha, str)
        and bool(_SHA256_HEX_RE.fullmatch(stored_payload_sha.strip().lower()))
        and stored_payload_sha.strip().lower() == computed_payload_sha
    )
    witness_present, witness_sha = _read_companion_sha256(
        manifest_path.with_name(f"{manifest_path.name}.sha256")
    )
    expected_env_sha = os.environ.get("TIER0_PAPER_PERF_EXPECTED_SHA256", "").strip().lower()
    env_witness_present = bool(expected_env_sha)

    witness_status: Literal["matched", "mismatch", "missing"]
    if not witness_present and not env_witness_present:
        witness_status = "missing"
    else:
        companion_ok = (not witness_present) or (witness_sha == content_sha256)
        env_ok = (not env_witness_present) or (
            bool(_SHA256_HEX_RE.fullmatch(expected_env_sha)) and expected_env_sha == content_sha256
        )
        witness_status = "matched" if (companion_ok and env_ok) else "mismatch"
    raw_witness_ok = witness_status == "matched"

    if not canonical_ok or witness_status == "mismatch":
        return {
            "present": False,
            "valid": False,
            "status": "digest_mismatch",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": ts_str,
            "content_sha256": content_sha256,
            "canonical_payload_integrity_verified": canonical_ok,
            "raw_producer_witness_verified": raw_witness_ok,
            "witness_status": witness_status,
        }

    if witness_status == "missing":
        return {
            "present": False,
            "valid": False,
            "status": "missing_witness",
            "paper_only": True,
            "live_execution_enabled": False,
            "generated_at_utc": ts_str,
            "content_sha256": content_sha256,
            "canonical_payload_integrity_verified": canonical_ok,
            "raw_producer_witness_verified": False,
            "witness_status": "missing",
        }

    combined_equity_usd = summary.get("combined_equity_usd", payload.get("combined_equity_usd"))
    accounts_count = len(per_lane)
    return {
        "present": True,
        "valid": True,
        "status": "valid",
        "schema_version": PAPER_FARM_PERFORMANCE_SCHEMA_VERSION,
        "paper_only": True,
        "live_execution_enabled": False,
        "generated_at_utc": ts_str,
        "content_sha256": content_sha256,
        "payload_sha256": computed_payload_sha,
        "canonical_payload_integrity_verified": True,
        "raw_producer_witness_verified": True,
        "witness_status": "matched",
        "combined_equity_usd": combined_equity_usd,
        "accounts_count": accounts_count,
        "tv_half_auto": _summarize_tv_half_auto(manifests_dir, payload),
    }


@asset
def inspect_safety_and_philosophy_eval() -> dict[str, object]:
    """Run Inspect AI 7-invariant safety/ADR evaluation plus DSPy/GEPA wiring check."""
    from evals.dspy_self_reflect import verify_dspy_reflection_module
    from evals.tier0_inspect_eval import verify_inspect_safety_suite

    inspect_rep = verify_inspect_safety_suite()
    dspy_rep = verify_dspy_reflection_module()
    return {
        "inspect_ok": bool(inspect_rep.get("ok", False)),
        "inspect_samples": int(inspect_rep.get("samples_count", 0)),
        "dspy_ok": bool(dspy_rep.get("ok", False)),
        "dspy_metric_score": dspy_rep.get("metric_score"),
        "dspy_gepa_available": bool(dspy_rep.get("gepa_available", False)),
        "gepa_optimizer": dspy_rep.get("gepa_optimizer"),
    }


@asset
def adr_governance_and_graph_sync() -> dict[str, object]:
    """Validate executable MADR 4.0 ADR corpus, fitness bindings, and Clean SOTA Harness."""
    import ast

    from scripts.sync_manifest import parse_and_validate_adrs, validate_clean_sota_harness

    upstream_cfg = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    ast_cache: dict[Path, ast.Module] = {}
    adr_graph = parse_and_validate_adrs(REPO_ROOT, upstream_cfg=upstream_cfg, ast_cache=ast_cache)
    harness = validate_clean_sota_harness(REPO_ROOT, upstream=upstream_cfg, ast_cache=ast_cache)
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_adrs": adr_graph["total_adrs"],
        "counts_by_status": adr_graph["counts_by_status"],
        "fitness_bound_accepted_ratio": adr_graph["fitness_bound_accepted_ratio"],
        "catalog_and_zensical_in_sync": adr_graph["catalog_and_zensical_in_sync"],
        "corpus_sha256": adr_graph["corpus_sha256"],
        "clean_sota_harness_ok": bool(harness["ok"]),
        "spdx_firewall_count": int(harness["spdx_firewall_count"]),
    }


@asset(deps=[paper_farm_performance_snapshot])
def sim_vs_paper_parity_reconciliation() -> dict[str, object]:
    """Reconcile Paper Farm DuckDB & manifest TCA against sim cost assumptions."""
    from decimal import Decimal

    from tier0_sota.live.paper_farm import open_bounded_duckdb
    from tier0_sota.live.performance import _DEC_ZERO, _summarize_tca_fill_details, _to_dec

    manifests_dir = _resolve_data_root() / "manifests"
    perf_path = manifests_dir / "paper_farm_live_performance_manifest.json"
    duckdb_files = (
        sorted(manifests_dir.glob("paper_lane_*.duckdb")) if manifests_dir.is_dir() else []
    )

    tca_rows = 0
    is_bps_samples: list[float] = []
    liquid_ge10_samples: list[float] = []
    fill_details: list[dict[str, Any]] = []
    has_order_or_qty_cols = False
    lanes_queried: list[str] = []
    duckdb_errors: list[str] = []

    for db_path in duckdb_files:
        lanes_queried.append(db_path.stem)
        try:
            con = open_bounded_duckdb(db_path, read_only=True, max_threads=4)
            try:
                tables = {
                    str(r[0]).lower()
                    for r in con.execute(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'main'"
                    ).fetchall()
                }
                if "paper_tca_fills" in tables:
                    cursor = con.execute("SELECT * FROM paper_tca_fills")
                    col_idx = {
                        str(desc[0]).lower(): idx
                        for idx, desc in enumerate(cursor.description or ())
                    }
                    if "broker_order_id" in col_idx or "filled_qty" in col_idx:
                        has_order_or_qty_cols = True
                    rows = cursor.fetchall()
                    for row in rows:
                        is_idx = col_idx.get("implementation_shortfall_bps")
                        val = row[is_idx] if is_idx is not None else None
                        if val is None:
                            continue
                        tca_rows += 1
                        v_f = float(val)
                        is_bps_samples.append(v_f)
                        fpx_idx = col_idx.get("fill_price")
                        fpx = row[fpx_idx] if fpx_idx is not None else None
                        if fpx is not None and float(fpx) >= 10.0:
                            liquid_ge10_samples.append(v_f)
                        acct_idx = col_idx.get("account")
                        oid_idx = col_idx.get("broker_order_id")
                        qty_idx = col_idx.get("filled_qty")
                        exec_idx = col_idx.get("execution_bps")
                        delay_idx = col_idx.get("delay_bps")
                        acct_val = row[acct_idx] if acct_idx is not None else db_path.stem
                        oid_val = row[oid_idx] if oid_idx is not None else ""
                        qty_val = row[qty_idx] if qty_idx is not None else None
                        exec_val = row[exec_idx] if exec_idx is not None else None
                        delay_val = row[delay_idx] if delay_idx is not None else None
                        fill_details.append(
                            {
                                "account": str(acct_val or db_path.stem),
                                "broker_order_id": str(oid_val or ""),
                                "filled_qty": (
                                    _to_dec(qty_val) if qty_val is not None else Decimal("1")
                                ),
                                "fill_price": (_to_dec(fpx) if fpx is not None else _DEC_ZERO),
                                "execution_bps": (
                                    _to_dec(exec_val) if exec_val is not None else _DEC_ZERO
                                ),
                                "delay_bps": (
                                    _to_dec(delay_val) if delay_val is not None else _DEC_ZERO
                                ),
                                "is_bps": _to_dec(val),
                            }
                        )
            finally:
                con.close()
        except Exception as exc:  # noqa: BLE001
            duckdb_errors.append(f"{db_path.name}:{type(exc).__name__}")

    perf_tca_bps: float | None = None
    if perf_path.is_file():
        perf_doc = json.loads(perf_path.read_text(encoding="utf-8"))
        summary = perf_doc.get("summary") or {}
        if isinstance(summary, dict) and isinstance(summary.get("mean_is_bps"), (int, float)):
            perf_tca_bps = float(summary["mean_is_bps"])

    perold = _summarize_tca_fill_details(fill_details)
    realized_mean_is_bps = (
        round(sum(is_bps_samples) / len(is_bps_samples), 4)
        if is_bps_samples
        else (round(perf_tca_bps, 4) if perf_tca_bps is not None else None)
    )
    liquid_ge10_mean_is_bps = (
        round(sum(liquid_ge10_samples) / len(liquid_ge10_samples), 4)
        if liquid_ge10_samples
        else None
    )
    liquid_ge10_order_mean_is_bps = (
        round(float(perold["liquid_ge10_order_mean_is_bps"]), 4) if liquid_ge10_samples else None
    )
    liquid_ge10_notional_weighted_is_bps = (
        round(float(perold["liquid_ge10_notional_weighted_is_bps"]), 4)
        if liquid_ge10_samples
        else None
    )
    liquid_ge10_median_is_bps: float | None = None
    if liquid_ge10_samples:
        s_liq = sorted(liquid_ge10_samples)
        mid_i = len(s_liq) // 2
        liquid_ge10_median_is_bps = round(
            s_liq[mid_i] if len(s_liq) % 2 == 1 else 0.5 * (s_liq[mid_i - 1] + s_liq[mid_i]),
            4,
        )
    if liquid_ge10_mean_is_bps is None:
        liquid_ge10_within_2x = True
    elif (
        has_order_or_qty_cols
        and liquid_ge10_order_mean_is_bps is not None
        and liquid_ge10_notional_weighted_is_bps is not None
    ):
        # Negative IS is favorable price improvement; only excessive adverse cost (> +8 bps)
        # or corrupt negative outliers (< -100 bps) fail closed.
        liquid_ge10_within_2x = (
            -100.0 <= liquid_ge10_order_mean_is_bps <= 8.0
            and -100.0 <= liquid_ge10_notional_weighted_is_bps <= 8.0
        )
    else:
        liquid_ge10_within_2x = -100.0 <= liquid_ge10_mean_is_bps <= 8.0

    effective_cost_bps = (
        liquid_ge10_notional_weighted_is_bps
        if has_order_or_qty_cols and liquid_ge10_notional_weighted_is_bps is not None
        else realized_mean_is_bps
    )
    recommended_1x = (
        round(max(_DEFAULT_SIM_COST_BPS_1X, max(0.0, effective_cost_bps)), 2)
        if effective_cost_bps is not None
        else _DEFAULT_SIM_COST_BPS_1X
    )
    payload: dict[str, Any] = {
        "schema_version": "tier0.tca-calibration-manifest.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "lanes_queried": lanes_queried,
        "duckdb_tca_rows": tca_rows,
        "duckdb_errors": duckdb_errors,
        "tca_aggregation_method": (
            "perold_order_and_notional_weighted"
            if has_order_or_qty_cols
            else "raw_fill_mean_fallback"
        ),
        "unique_orders_count": int(perold["unique_orders_count"]),
        "order_mean_is_bps": (
            round(float(perold["order_mean_is_bps"]), 4) if fill_details else None
        ),
        "notional_weighted_is_bps": (
            round(float(perold["notional_weighted_is_bps"]), 4) if fill_details else None
        ),
        "realized_mean_is_bps": realized_mean_is_bps,
        "liquid_ge10_tca_rows": len(liquid_ge10_samples),
        "liquid_ge10_orders_count": int(perold["liquid_ge10_orders_count"]),
        "liquid_ge10_mean_is_bps": liquid_ge10_mean_is_bps,
        "liquid_ge10_order_mean_is_bps": liquid_ge10_order_mean_is_bps,
        "liquid_ge10_notional_weighted_is_bps": liquid_ge10_notional_weighted_is_bps,
        "liquid_ge10_median_is_bps": liquid_ge10_median_is_bps,
        "liquid_ge10_within_2x_envelope": liquid_ge10_within_2x,
        "rth_entry_collar_bps": 5.0,
        "min_liquid_entry_price_usd": 10.0,
        "max_rth_quoted_spread_bps": 12.0,
        "sim_default_cost_bps_1x": _DEFAULT_SIM_COST_BPS_1X,
        "sim_default_cost_bps_2x": _DEFAULT_SIM_COST_BPS_2X,
        "recommended_sim_cost_bps_1x": recommended_1x,
        "recommended_sim_cost_bps_2x": round(2.0 * recommended_1x, 2),
        "parity_within_2x_envelope": (
            True if realized_mean_is_bps is None else -100.0 <= realized_mean_is_bps <= 8.0
        ),
    }
    parity_doc = _read_json_optional(manifests_dir / "tca_parity_reconciliation_manifest.json")
    parity_recs = parity_doc.get("recommendations")
    if isinstance(parity_recs, dict):
        be_by_sess = parity_recs.get("recommended_be_plus_fee_bps_by_session")
        if isinstance(be_by_sess, dict) and be_by_sess:
            payload["be_plus_fee_bps_by_session"] = dict(be_by_sess)
    out_path = manifests_dir / "tca_calibration_manifest.json"
    _write_json_atomic(out_path, payload)
    return {**payload, "manifest_path": str(out_path)}


def _scan_dir_bytes(root_path: str) -> int:
    total = 0
    stack = [root_path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def measure_prewall_lake_storage(
    data_root: Path,
    *,
    write_manifest: bool = False,
) -> dict[str, Any]:
    """Measure complete prewall-lake + catalog byte footprint without tar_bytes truncation.

    Sums every non-symlink lake subtree (`alpaca-sip`, `derived`, `public-tables`, `published-orb`,
    `receipts`, `universe`, root files) plus sibling `nautilus-catalog*` directories under
    `data_root`. Never short-circuits to legacy `tar_bytes` when `alpaca-sip/` or `derived/` exist.
    """
    lake_dir = data_root / "prewall-lake"
    lake_manifest = lake_dir / "PREWALL_LAKE_MANIFEST.json"
    existing_doc = _read_json_optional(lake_manifest)
    raw_tar_bytes = existing_doc.get("tar_bytes")
    tar_bytes = int(raw_tar_bytes) if isinstance(raw_tar_bytes, (int, float)) else 0

    scan_targets: list[tuple[str, str]] = []
    root_files_bytes = 0
    orb_dir_present = False
    if lake_dir.is_dir():
        try:
            with os.scandir(lake_dir) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name == "published-orb":
                                orb_dir_present = True
                            scan_targets.append((f"prewall-lake/{entry.name}", entry.path))
                        else:
                            root_files_bytes += int(entry.stat(follow_symlinks=False).st_size)
                    except OSError:
                        continue
        except OSError:
            pass

    if data_root.is_dir():
        for cat_dir in sorted(data_root.glob("nautilus-catalog*")):
            if cat_dir.is_dir() and not cat_dir.is_symlink():
                scan_targets.append((cat_dir.name, str(cat_dir)))

    scan_targets.sort(key=lambda item: item[0])
    subtrees_bytes: dict[str, int] = {}
    if len(scan_targets) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(scan_targets))) as pool:
            measured = list(
                pool.map(lambda item: (item[0], _scan_dir_bytes(item[1])), scan_targets)
            )
        for key, sz in measured:
            subtrees_bytes[key] = int(sz)
    elif scan_targets:
        key, path_s = scan_targets[0]
        subtrees_bytes[key] = int(_scan_dir_bytes(path_s))

    if root_files_bytes > 0:
        subtrees_bytes["prewall-lake/_root_files"] = root_files_bytes

    disk_total_bytes = sum(subtrees_bytes.values())
    # If published-orb/ is absent on disk while legacy tar_bytes is declared, include tar_bytes
    # alongside all real subtrees (alpaca-sip/, derived/, nautilus-catalog*); when published-orb/
    # IS present on disk, disk_total_bytes already measures every subtree with zero double-counting.
    tar_unpacked_floor_bytes = 0 if orb_dir_present else tar_bytes
    effective_total_bytes = disk_total_bytes + tar_unpacked_floor_bytes

    alpaca_sip_bytes = int(subtrees_bytes.get("prewall-lake/alpaca-sip", 0))
    derived_bytes = int(subtrees_bytes.get("prewall-lake/derived", 0))
    nautilus_catalogs_bytes = sum(
        sz for name, sz in subtrees_bytes.items() if name.startswith("nautilus-catalog")
    )
    gib = 1024.0**3
    generated_at = datetime.now(UTC).isoformat()

    breakdown: dict[str, Any] = {
        "schema_version": PREWALL_LAKE_MANIFEST_SCHEMA,
        "generated_at_utc": generated_at,
        "tar_bytes": tar_bytes,
        "tar_gb": round(tar_bytes / gib, 4),
        "disk_total_bytes": disk_total_bytes,
        "total_lake_bytes": effective_total_bytes,
        "total_lake_gb": round(effective_total_bytes / gib, 4),
        "alpaca_sip_bytes": alpaca_sip_bytes,
        "alpaca_sip_gb": round(alpaca_sip_bytes / gib, 4),
        "derived_bytes": derived_bytes,
        "derived_gb": round(derived_bytes / gib, 4),
        "nautilus_catalogs_bytes": nautilus_catalogs_bytes,
        "nautilus_catalogs_gb": round(nautilus_catalogs_bytes / gib, 4),
        "subtrees_bytes": dict(sorted(subtrees_bytes.items())),
        "subtrees_gb": {k: round(v / gib, 4) for k, v in sorted(subtrees_bytes.items())},
    }

    if write_manifest and lake_dir.is_dir():
        merged = {
            **existing_doc,
            "schema_version": PREWALL_LAKE_MANIFEST_SCHEMA,
            "generated_at_utc": generated_at,
            "total_lake_bytes": effective_total_bytes,
            "total_lake_gb": breakdown["total_lake_gb"],
            "disk_total_bytes": disk_total_bytes,
            "alpaca_sip_bytes": alpaca_sip_bytes,
            "derived_bytes": derived_bytes,
            "nautilus_catalogs_bytes": nautilus_catalogs_bytes,
            "subtrees_bytes": breakdown["subtrees_bytes"],
            "subtrees_gb": breakdown["subtrees_gb"],
        }
        with contextlib.suppress(OSError):
            _write_json_atomic(lake_manifest, merged)
    return breakdown


_LAST_LAKE_STORAGE: dict[str, dict[str, Any]] = {}


def _measure_prewall_lake_disk_gb(lake_dir: Path) -> float:
    """Measure complete non-symlink prewall-lake + nautilus-catalog* byte footprint in GiB."""
    if not lake_dir.is_dir():
        return 0.0
    storage = measure_prewall_lake_storage(lake_dir.parent, write_manifest=True)
    _LAST_LAKE_STORAGE[str(lake_dir.resolve())] = storage
    return float(storage["total_lake_gb"])


@asset(deps=[paper_farm_performance_snapshot, sim_vs_paper_parity_reconciliation])
def shadow_replay_tca_parity_reconciliation() -> dict[str, object]:
    """Replay live/paper fills through NautilusTrader v2 and emit stratified TCA parity manifest."""
    from tier0_sota.live.tca_parity import run_tca_parity_reconciliation

    data_root = _resolve_data_root()
    manifests_dir = data_root / "manifests"
    return run_tca_parity_reconciliation(
        manifests_dir=manifests_dir,
        data_root=data_root,
        write_manifest=True,
    )


_DEFAULT_LAKE_CACHE_TTL_SECONDS = 24 * 3600
_TABICL_TERMINAL_STATUSES = frozenset({"VERIFIED_PASS", "PASS", "COMPLETED", "DISCARD", "PROMOTE"})


def _lake_top_level_fingerprint(lake_dir: Path) -> str:
    """Return a fast O(top + depth-1 entries) SHA-256 fingerprint for caching disk scans."""
    if not lake_dir.is_dir():
        return ""
    records: list[str] = []
    try:
        st_root = lake_dir.stat()
        records.append(f".:{st_root.st_mtime_ns}:{st_root.st_size}")
        with os.scandir(lake_dir) as it:
            for entry in it:
                try:
                    if entry.is_symlink():
                        continue
                    st = entry.stat(follow_symlinks=False)
                    is_dir = entry.is_dir(follow_symlinks=False)
                    kind = "d" if is_dir else "f"
                    records.append(f"{kind}:{entry.name}:{st.st_mtime_ns}:{st.st_size}")
                    if is_dir:
                        with os.scandir(entry.path) as sub_it:
                            for sub in sub_it:
                                try:
                                    if sub.is_symlink():
                                        continue
                                    sub_st = sub.stat(follow_symlinks=False)
                                    sub_kind = "d" if sub.is_dir(follow_symlinks=False) else "f"
                                    records.append(
                                        f"{sub_kind}:{entry.name}/{sub.name}:{sub_st.st_mtime_ns}:{sub_st.st_size}"
                                    )
                                except OSError:
                                    continue
                except OSError:
                    continue
    except OSError:
        return ""
    records.sort()
    return hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()


def _parse_utc_iso(raw: Any) -> datetime | None:
    """Parse an ISO-8601 UTC timestamp string strictly, returning None on invalid input."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _resolve_lake_cache_ttl_seconds() -> int:
    raw = os.environ.get("TIER0_LAKE_CACHE_TTL_SECONDS", "").strip()
    if not raw:
        return _DEFAULT_LAKE_CACHE_TTL_SECONDS
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_LAKE_CACHE_TTL_SECONDS


def _summarize_l12_tabicl_benchmark(manifests_dir: Path) -> dict[str, Any]:
    """Read empirical L12 TabICLv2 vs GBDT pre-wall benchmark artifact status.

    Enforces strict JSON boolean typing (never ``bool("false") == True``) and fails
    closed on non-terminal or contradictory terminal statuses.
    """
    path = manifests_dir / "l12_tabicl_benchmark_manifest.json"
    doc = _read_json_optional(path)
    present = path.is_file() and bool(doc)
    status = str(doc.get("status") or ("MISSING" if not present else "UNKNOWN")).strip().upper()

    has_completed = "completed" in doc
    raw_completed = doc.get("completed")
    valid_completed_bool = (not has_completed) or isinstance(raw_completed, bool)

    has_promoted = "promoted" in doc
    raw_promoted = doc.get("promoted")
    valid_promoted_bool = (not has_promoted) or isinstance(raw_promoted, bool)

    completed = (
        present
        and status in _TABICL_TERMINAL_STATUSES
        and valid_completed_bool
        and raw_completed is not False
    )
    promoted = (
        completed
        and status != "DISCARD"
        and valid_promoted_bool
        and raw_promoted is not False
        and ((raw_promoted is True) or (status == "PROMOTE"))
    )
    return {
        "present": present,
        "manifest_path": str(path),
        "status": status,
        "completed": completed,
        "promoted": promoted,
        "pending": not completed,
        "generated_at_utc": doc.get("generated_at_utc"),
    }


@asset(deps=[prewall_pit_audit, adr_governance_and_graph_sync, sim_vs_paper_parity_reconciliation])
def frontier_trigger_telemetry() -> dict[str, object]:
    """Measure quantified L11..L15 earned-trigger counters and emit status manifest."""
    from scripts.sync_manifest import audit_zero_paper_winners

    data_root = _resolve_data_root()
    manifests_dir = data_root / "manifests"
    lake_dir = data_root / "prewall-lake"
    lake_manifest = lake_dir / "PREWALL_LAKE_MANIFEST.json"
    out_path = manifests_dir / "frontier_trigger_status.json"
    prior_doc = _read_json_optional(out_path)
    now_utc = datetime.now(UTC)

    lm_doc: dict[str, Any] = {}
    prewall_lake_manifest_gb = 0.0
    prewall_lake_manifest_disk_gb = 0.0
    if lake_manifest.is_file():
        lm_doc = _read_json_optional(lake_manifest)
        tar_bytes = lm_doc.get("tar_bytes")
        if isinstance(tar_bytes, (int, float)) and float(tar_bytes) > 0.0:
            prewall_lake_manifest_gb = round(float(tar_bytes) / (1024.0**3), 4)
        disk_bytes = lm_doc.get("disk_bytes")
        disk_gb = lm_doc.get("disk_gb")
        if isinstance(disk_bytes, (int, float)) and float(disk_bytes) > 0.0:
            prewall_lake_manifest_disk_gb = round(float(disk_bytes) / (1024.0**3), 4)
        elif isinstance(disk_gb, (int, float)) and float(disk_gb) > 0.0:
            prewall_lake_manifest_disk_gb = round(float(disk_gb), 4)

    deep_scan = os.environ.get("TIER0_LAKE_DEEP_SCAN", "0").strip() == "1"
    cache_ttl_seconds = _resolve_lake_cache_ttl_seconds()
    lake_fp = _lake_top_level_fingerprint(lake_dir)
    prior_fp = str(prior_doc.get("prewall_lake_disk_fingerprint") or "")
    prior_src = str(prior_doc.get("prewall_lake_disk_source") or "")
    prior_disk_gb = prior_doc.get("prewall_lake_disk_gb")
    prior_scanned_at = _parse_utc_iso(prior_doc.get("prewall_lake_disk_scanned_at_utc"))
    cache_fresh = (
        cache_ttl_seconds > 0
        and prior_scanned_at is not None
        and 0.0 <= (now_utc - prior_scanned_at).total_seconds() < float(cache_ttl_seconds)
    )

    prewall_lake_disk_scanned_at_utc: str | None = None
    lake_storage: dict[str, Any] = {}
    if prewall_lake_manifest_disk_gb > 0.0 and not deep_scan:
        prewall_lake_disk_gb = prewall_lake_manifest_disk_gb
        prewall_lake_disk_source = "manifest_disk_bytes"
        lake_storage = {
            "schema_version": str(lm_doc.get("schema_version") or PREWALL_LAKE_MANIFEST_SCHEMA),
            "generated_at_utc": str(lm_doc.get("generated_at_utc") or now_utc.isoformat()),
            "tar_gb": prewall_lake_manifest_gb,
            "total_lake_gb": prewall_lake_disk_gb,
            "subtrees_bytes": lm_doc.get("subtrees_bytes")
            if isinstance(lm_doc.get("subtrees_bytes"), dict)
            else {},
        }
    elif (
        not deep_scan
        and cache_fresh
        and lake_fp
        and prior_fp == lake_fp
        and prior_src in {"live_disk_scan", "cached_disk_scan"}
        and isinstance(prior_disk_gb, (int, float))
        and float(prior_disk_gb) > 0.0
        and prior_scanned_at is not None
    ):
        prewall_lake_disk_gb = round(float(prior_disk_gb), 4)
        prewall_lake_disk_source = "cached_disk_scan"
        prewall_lake_disk_scanned_at_utc = prior_scanned_at.isoformat()
        prior_storage = prior_doc.get("prewall_lake_storage")
        lake_storage = prior_storage if isinstance(prior_storage, dict) else {}
    elif lake_dir.is_dir():
        prewall_lake_disk_gb = _measure_prewall_lake_disk_gb(lake_dir)
        lake_storage = _LAST_LAKE_STORAGE.get(str(lake_dir.resolve()), {})
        lake_fp = _lake_top_level_fingerprint(lake_dir)
        prewall_lake_disk_source = "live_disk_scan"
        prewall_lake_disk_scanned_at_utc = now_utc.isoformat()
    else:
        prewall_lake_disk_gb = 0.0
        prewall_lake_disk_source = "lake_missing"

    prewall_lake_gb = (
        prewall_lake_disk_gb if prewall_lake_disk_gb > 0.0 else prewall_lake_manifest_gb
    )

    perf_doc: dict[str, Any] = {}
    max_concurrent_positions = 0
    perf_path = manifests_dir / "paper_farm_live_performance_manifest.json"
    if perf_path.is_file():
        perf_doc = _read_json_optional(perf_path)
        per_lane = perf_doc.get("per_lane") or {}
        if isinstance(per_lane, dict):
            for lane_info in per_lane.values():
                if isinstance(lane_info, dict):
                    pos_cnt = lane_info.get("open_positions_count", 0)
                    if isinstance(pos_cnt, int):
                        max_concurrent_positions += pos_cnt

    upstream = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pw_audit = audit_zero_paper_winners(REPO_ROOT, pyproject)
    unwired_lock_packages = sorted(pw_audit.get("unwired_packages") or [])

    adr_count = len(list((REPO_ROOT / "docs" / "adr").glob("ADR-*.md")))
    spdx_firewall_count = len(upstream.get("rules", {}).get("spdx_license_firewall", []))

    gepa_manifest = manifests_dir / "dspy_gepa_compiled_reflection.json"
    gepa_compiled = False
    if gepa_manifest.is_file():
        try:
            gepa_doc = json.loads(gepa_manifest.read_text(encoding="utf-8"))
            gepa_compiled = bool(gepa_doc.get("compiled", False))
        except (OSError, json.JSONDecodeError):
            gepa_compiled = False

    tca_manifest = manifests_dir / "tca_calibration_manifest.json"
    tca_rows_calibrated = 0
    if tca_manifest.is_file():
        try:
            tca_doc = json.loads(tca_manifest.read_text(encoding="utf-8"))
            tca_rows_calibrated = int(tca_doc.get("duckdb_tca_rows") or 0)
        except (OSError, json.JSONDecodeError):
            tca_rows_calibrated = 0

    tv_compounding = _summarize_tv_half_auto(manifests_dir, perf_doc)
    starred_doc = _read_json_optional(manifests_dir / "starred_frontier_landscape_manifest.json")
    l15_doc = _read_json_optional(manifests_dir / "l15_supply_chain_and_formal_audit.json")

    def _sub_dict(doc: dict[str, Any], key: str) -> dict[str, Any]:
        val = doc.get(key)
        return val if isinstance(val, dict) else {}

    am_block = _sub_dict(l15_doc, "alertmanager")
    alertmanager_9093_healthy = bool(
        l15_doc.get("alertmanager_9093_healthy", am_block.get("healthy_9093", False))
    )
    ch_block = _sub_dict(l15_doc, "crosshair")
    z3_block = _sub_dict(l15_doc, "z3_formal_proofs")
    insp_block = _sub_dict(l15_doc, "inspect_ai")
    sk_block = _sub_dict(l15_doc, "skills_lock")

    crosshair_ok = bool(ch_block.get("ok", False)) and (ch_block.get("symbolic_verified") is True)
    z3_all_unsat = bool(z3_block.get("all_unsat", False))
    inspect_audit_ok = bool(insp_block.get("ok", False))
    skills_46_ok = bool(sk_block.get("parity_ok", False))

    starred_summary_block = _sub_dict(starred_doc, "summary")
    starred_versions = _sub_dict(starred_doc, "versions")
    starred_engines = _sub_dict(starred_doc, "engines") or _sub_dict(starred_doc, "capabilities")
    starred_all_ok = bool(
        starred_summary_block.get("all_engines_pass")
        or starred_doc.get("all_ok")
        or starred_doc.get("ok")
        or (
            bool(starred_engines)
            and all(
                (v.get("status") == "VERIFIED_PASS" if isinstance(v, dict) else bool(v))
                for v in starred_engines.values()
            )
        )
    )
    starred_graduated = list(starred_doc.get("graduated_packages") or sorted(starred_versions))
    tabicl_benchmark = _summarize_l12_tabicl_benchmark(manifests_dir)
    upstream_watches = _evaluate_upstream_watch_triggers()

    payload: dict[str, Any] = {
        "schema_version": "tier0.frontier-trigger-telemetry.v1",
        "generated_at_utc": now_utc.isoformat(),
        "prewall_lake_gb": prewall_lake_gb,
        "prewall_lake_disk_gb": prewall_lake_disk_gb,
        "prewall_lake_disk_source": prewall_lake_disk_source,
        "prewall_lake_disk_fingerprint": lake_fp,
        "prewall_lake_disk_scanned_at_utc": prewall_lake_disk_scanned_at_utc,
        "prewall_lake_disk_cache_ttl_seconds": cache_ttl_seconds,
        "prewall_lake_manifest_gb": prewall_lake_manifest_gb,
        "prewall_lake_storage": lake_storage,
        "max_concurrent_positions": max_concurrent_positions,
        "adr_count": adr_count,
        "spdx_firewall_count": spdx_firewall_count,
        "checked_default_packages": int(pw_audit.get("checked_default_packages") or 0),
        "unwired_lock_packages": unwired_lock_packages,
        "tca_rows_calibrated": tca_rows_calibrated,
        "alertmanager_9093_healthy": alertmanager_9093_healthy,
        "tv_half_auto_compounding": tv_compounding,
        "l12_tabicl_benchmark": tabicl_benchmark,
        "starred_frontier_landscape": {
            "present": bool(starred_doc),
            "schema_version": starred_doc.get("schema_version"),
            "generated_at_utc": starred_doc.get("generated_at_utc"),
            "all_engines_ok": starred_all_ok,
            "engines_verified_pass": int(
                starred_summary_block.get("engines_verified_pass") or len(starred_engines)
            ),
            "engines_total": int(
                starred_summary_block.get("engines_total") or len(starred_engines)
            ),
            "graduated_packages": starred_graduated,
        },
        "l15_formal_supply_chain_audit": {
            "present": bool(l15_doc),
            "schema_version": l15_doc.get("schema_version"),
            "generated_at_utc": l15_doc.get("generated_at_utc"),
            "overall_ok": bool(l15_doc.get("overall_ok", False)),
            "z3_all_unsat": z3_all_unsat,
            "crosshair_ok": crosshair_ok,
            "inspect_ok": inspect_audit_ok,
            "skills_46_parity_ok": skills_46_ok,
            "alertmanager_9093_healthy": alertmanager_9093_healthy,
        },
        "upstream_watch_triggers": upstream_watches,
        "triggers": {
            "l11_vortex_lake_gt_100gb": prewall_lake_gb > 100.0,
            "l12_tabicl_benchmark_pending": bool(tabicl_benchmark["pending"]),
            "l13_multi_day_positions_gt_10": max_concurrent_positions > 10,
            "l14_observability_tca_calibrated": tca_rows_calibrated > 0,
            "l14_alertmanager_9093_live": alertmanager_9093_healthy,
            "l15_dspy_gepa_compiled": gepa_compiled,
            "l15_crosshair_symbolic_verified": crosshair_ok,
            "l11_l13_starred_frontier_graduated": starred_all_ok,
            "nautilus_ga_reverification": bool(
                upstream_watches["nautilus_ga_reverification"]["ga_reverification_required"]
            ),
            "hftbacktest_release_freshness": bool(
                upstream_watches["hftbacktest_release_freshness"]["staleness_review_due"]
            ),
            "promptfoo_quarterly_license_audit": bool(
                upstream_watches["promptfoo_quarterly_license_audit"]["audit_due"]
            ),
            "xerj_rc_freshness": bool(upstream_watches["xerj_rc_freshness"]["review_due"]),
            "ducklake_l11_pilot": bool(upstream_watches["ducklake_l11_pilot"]["review_due"]),
        },
    }
    _write_json_atomic(out_path, payload)
    return {**payload, "manifest_path": str(out_path)}


def _summarize_nonstop_compounding_state(manifests_dir: Path) -> dict[str, Any]:
    """Read fail-closed Stage-1 calibration & nonstop compounding loop heartbeat manifests."""
    loop_doc = _read_json_optional(manifests_dir / "nonstop_compounding_loop_status.json")
    hist_doc = _read_json_optional(
        manifests_dir / "historical_extreme_mover_calibration_manifest.json"
    )
    prewall_doc = _read_json_optional(
        manifests_dir / "prewall_early_mover_calibration_manifest.json"
    )
    venue_posture = loop_doc.get("venue_posture")
    vp = venue_posture if isinstance(venue_posture, dict) else {}
    taxonomy = (
        hist_doc.get("categorized_mover_taxonomy")
        or hist_doc.get("mover_taxonomy")
        or hist_doc.get("taxonomy")
        or hist_doc.get("categories")
    )
    per_sym = hist_doc.get("per_symbol_min_trailing_pct")
    return {
        "loop_present": bool(loop_doc),
        "loop_iteration": loop_doc.get("iteration"),
        "loop_verdict": loop_doc.get("overall_verdict"),
        "loop_completed_at_utc": loop_doc.get("completed_at_utc"),
        "alpaca_venue_profile": vp.get("alpaca_venue_profile"),
        "combined_paper_max_rpm": vp.get("combined_paper_max_rpm"),
        "paper_only": bool(loop_doc.get("paper_only", True)),
        "live_execution_enabled": bool(loop_doc.get("live_execution_enabled", False)),
        "historical_calibration_present": bool(hist_doc),
        "historical_calibration_categories": (
            len(taxonomy) if isinstance(taxonomy, (dict, list)) else 0
        ),
        "historical_calibration_symbols": (len(per_sym) if isinstance(per_sym, dict) else 0),
        "nvda_premarket_verified": isinstance(
            hist_doc.get("nvda_monday_premarket_e2e_replay"), dict
        ),
        "prewall_calibration_present": bool(prewall_doc),
    }


@asset(
    deps=[
        prewall_pit_audit,
        risk_kernel_sha256_attestation,
        paper_farm_performance_snapshot,
        inspect_safety_and_philosophy_eval,
        adr_governance_and_graph_sync,
        sim_vs_paper_parity_reconciliation,
        shadow_replay_tca_parity_reconciliation,
        frontier_trigger_telemetry,
    ]
)
def compounding_self_reflection_snapshot() -> dict[str, object]:
    """Actively materialize the Dual-Flywheel compounding self-reflection manifest."""
    live_flag = os.environ.get("LIVE_EXECUTION_ENABLED", "false").strip().lower()
    if live_flag != "false":
        raise PermissionError(
            f"Refused compounding reflection: LIVE_EXECUTION_ENABLED={live_flag!r} is prohibited."
        )
    active = os.environ.get("TIER0_DAGSTER_ACTIVE_REFLECT", "1").strip() != "0"
    offline_mode = os.environ.get("TIER0_DAGSTER_OFFLINE", "1").strip() != "0"
    mode: Literal["offline", "lake"] = "offline" if offline_mode else "lake"
    data_root = _resolve_data_root()
    loop_dir = data_root / "reflection" / mode
    if loop_dir.resolve().is_relative_to((data_root / "manifests").resolve()):
        raise ValueError("Dagster reflection cannot write to shared manifests")

    if active:
        from scripts.run_compounding_reflection import run_compounding_reflection

        payload = run_compounding_reflection(
            offline=offline_mode,
            mode=mode,
        )
    else:
        summary_dir = loop_dir if offline_mode else data_root / "manifests"
        manifest_path = summary_dir / "compounding_self_reflection_manifest.json"
        if not manifest_path.is_file():
            return {"present": False, "path": str(manifest_path)}
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    if os.environ.get("TIER0_DAGSTER_NONSTOP_LOOP", "0").strip() == "1":
        from scripts.run_nonstop_compounding_loop import run_compounding_iteration

        run_compounding_iteration(
            manifest_dir=loop_dir,
            skip_calibration=offline_mode,
            skip_reflection=True,
            dry_run=offline_mode,
            probe_services=not offline_mode,
        )

    cross_leg = payload.get("cross_leg_falsification") or {}
    return {
        "present": True,
        "active_materialized": active,
        "schema_version": payload.get("schema_version"),
        "generated_at_utc": payload.get("generated_at_utc"),
        "data_source": payload.get("data_source"),
        "best_profile": payload.get("optuna", {}).get("best_profile"),
        "best_value": payload.get("optuna", {}).get("best_value"),
        "cross_leg_pbo": {
            leg: (cross_leg.get(leg) or {}).get("falsification_1x", {}).get("pbo")
            for leg in ("LONG", "SHORT", "COMBINED")
            if leg in cross_leg
        },
        "inspect_accuracy": payload.get("inspect", {}).get("accuracy"),
        "risk_sha256_match": payload.get("safety", {}).get("risk_sha256_match"),
        "tv_half_auto": payload.get("tv_half_auto"),
        "nonstop_compounding_loop": _summarize_nonstop_compounding_state(loop_dir),
    }


_DISALLOWED_CRYPTO_TICKERS = frozenset(
    {"BTC", "ETH", "SOL", "DOGE", "XRP", "ADA", "AVAX", "BNB", "USDT", "USDC"}
)
_HOME_PATH_RE = re.compile(r"/home/[^/\s\"']+")


class PrewallBacktestSetupConfig(Config):
    """Typed Dagster Launchpad setup parameters for pre-wall NautilusTrader v2 backtests."""

    symbols: list[str] = [
        "SPY",
        "QQQ",
        "SOXX",
        "NVDA",
        "AMD",
        "TSLA",
        "PLTR",
        "SMCI",
        "SOXS",
        "SQQQ",
    ]
    max_days: int = 20
    starting_cash_usd: float = 100000.0
    cost_bps_per_side: float = 4.0
    rth_entry_mode: str = "COLLARED_LIMIT_OTO"
    r_lock_preset: str = "breathing_compound"
    auto_reverse: bool = True
    auto_reentry: bool = True
    use_backtest_node: bool = True
    reuse_existing_catalog: bool = True
    log_mlflow: bool = True
    run_ml4t_shap_tearsheets: bool = False
    offline_dry_run: bool = False


def _validate_backtest_setup_config(config: PrewallBacktestSetupConfig) -> tuple[str, ...]:
    """Validate US-equities-only symbols and bounded Launchpad parameters."""
    if not config.symbols:
        raise ValueError("PrewallBacktestSetupConfig.symbols must not be empty")
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_sym in config.symbols:
        sym = str(raw_sym).strip().upper()
        if not sym:
            raise ValueError("Empty symbol in PrewallBacktestSetupConfig.symbols")
        if (
            "/" in sym
            or "-USD" in sym
            or sym in _DISALLOWED_CRYPTO_TICKERS
            or (len(sym) > 4 and sym.endswith("USD"))
        ):
            raise ValueError(f"Crypto or non-US-equity symbol rejected: {sym}")
        if sym not in seen:
            seen.add(sym)
            normalized.append(sym)
    if config.max_days < 1 or config.max_days > 252:
        raise ValueError("PrewallBacktestSetupConfig.max_days must be in [1, 252]")
    if config.starting_cash_usd <= 0.0:
        raise ValueError("PrewallBacktestSetupConfig.starting_cash_usd must be > 0")
    if config.cost_bps_per_side < 0.0:
        raise ValueError("PrewallBacktestSetupConfig.cost_bps_per_side must be >= 0")
    if config.rth_entry_mode not in {"COLLARED_LIMIT_OTO", "MARKET"}:
        raise ValueError(f"Unsupported rth_entry_mode: {config.rth_entry_mode}")
    if config.r_lock_preset not in {"breathing_compound", "default_tight"}:
        raise ValueError(f"Unsupported r_lock_preset: {config.r_lock_preset}")
    return tuple(normalized)


def _sanitize_no_home_leaks(obj: Any) -> Any:
    """Recursively redact `/home/<user>` segments before persisting manifests."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_no_home_leaks(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_no_home_leaks(v) for v in obj]
    if isinstance(obj, str):
        return _HOME_PATH_RE.sub("<HOME>", obj)
    return obj


@asset(
    group_name="sim_backtest",
    deps=[prewall_pit_audit, risk_kernel_sha256_attestation],
)
def prewall_backtest_suite_run(config: PrewallBacktestSetupConfig) -> dict[str, object]:
    """Execute or dry-run a typed pre-wall NautilusTrader v2 backtest from Dagster Launchpad."""
    from tier0_sota.discovery import DISCOVERY_WALL_ISO

    validated_symbols = _validate_backtest_setup_config(config)
    risk_rep = risk_kernel_sha256_attestation()
    if not isinstance(risk_rep, dict) or risk_rep.get("sha256_match") is not True:
        raise RuntimeError("Immutable risk.py SHA-256 verification failed")

    data_root = _resolve_data_root()
    manifests_dir = data_root / "manifests"
    offline = config.offline_dry_run or os.environ.get("TIER0_DAGSTER_OFFLINE", "0").strip() == "1"

    config_summary: dict[str, Any] = {
        "symbols": list(validated_symbols),
        "max_days": config.max_days,
        "starting_cash_usd": config.starting_cash_usd,
        "cost_bps_per_side": config.cost_bps_per_side,
        "rth_entry_mode": config.rth_entry_mode,
        "r_lock_preset": config.r_lock_preset,
        "auto_reverse": config.auto_reverse,
        "auto_reentry": config.auto_reentry,
        "use_backtest_node": config.use_backtest_node,
        "reuse_existing_catalog": config.reuse_existing_catalog,
        "log_mlflow": config.log_mlflow,
    }

    if offline:
        existing = _read_json_optional(manifests_dir / "sim_backtest_coverage_manifest.json")
        return {
            "mode": "offline_dry_run",
            "paper_only": True,
            "live_execution_enabled": False,
            "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
            "risk_kernel_sha256": EXPECTED_RISK_SHA256,
            "symbols": list(validated_symbols),
            "config": config_summary,
            "existing_manifest_present": bool(existing),
            "existing_compounding_run_id": existing.get("compounding_run_id"),
        }

    from scripts.run_sim_backtest_tearsheet_suite import run_sim_backtest_tearsheet_suite

    mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:15000")
    tearsheet_dir = manifests_dir / "tearsheets"
    suite_rep = run_sim_backtest_tearsheet_suite(
        data_root=data_root,
        symbols=validated_symbols,
        max_days=config.max_days,
        starting_cash=Decimal(str(config.starting_cash_usd)),
        cost_bps_per_side=Decimal(str(config.cost_bps_per_side)),
        log_mlflow=config.log_mlflow,
        mlflow_uri=mlflow_uri,
        use_backtest_node=config.use_backtest_node,
        rth_entry_mode=cast(Literal["MARKET", "COLLARED_LIMIT_OTO"], config.rth_entry_mode),
        r_lock_preset=config.r_lock_preset,
        auto_reverse=config.auto_reverse,
        auto_reentry=config.auto_reentry,
        reuse_existing_catalog=config.reuse_existing_catalog,
        tearsheet_paths=[
            tearsheet_dir / "nautilus_prewall_empirical_tearsheet.html",
            tearsheet_dir / "nautilus_prewall_tearsheet.html",
        ],
    )

    if config.run_ml4t_shap_tearsheets:
        from scripts.generate_ml4t_and_shap_tearsheets import main as run_ml4t_shap

        ml4t_args = ["--manifest-out", str(manifests_dir / "ml4t_shap_tearsheet_manifest.json")]
        if not config.log_mlflow:
            ml4t_args.append("--no-mlflow")
        else:
            ml4t_args.extend(["--mlflow-uri", mlflow_uri])
        run_ml4t_shap(ml4t_args)

    return {
        "mode": "live_launchpad",
        "paper_only": True,
        "live_execution_enabled": False,
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "compounding_run_id": suite_rep.get("compounding_run_id"),
        "sessions": suite_rep.get("sessions"),
        "empirical_backtest": suite_rep.get("empirical_backtest"),
        "mlflow": suite_rep.get("mlflow"),
        "caddy_tearsheet_urls": suite_rep.get("caddy_tearsheet_urls"),
    }


def _dossier_verdict(dossier: dict[str, Any]) -> str | None:
    is_dry_run = dossier.get("dry_run") is True
    verdict = dossier.get("verdict")
    if isinstance(verdict, dict):
        verdict = verdict.get("overall_verdict")
    if isinstance(verdict, str):
        if is_dry_run and verdict == "PROMOTE":
            return "DRY_RUN"
        return verdict
    # The ADR-0035 writer records a two-cost decision rather than a top-level verdict.
    promoted = dossier.get("promoted_1x_and_2x")
    if isinstance(promoted, bool):
        if is_dry_run:
            return "DRY_RUN"
        return "PROMOTE" if promoted else "DISCARD"
    return None


@asset(
    group_name="sim_backtest",
    deps=[prewall_pit_audit, risk_kernel_sha256_attestation, prewall_backtest_suite_run],
)
def unified_sota_backtest_manifest() -> dict[str, object]:
    """Emit unified upstream-native pre-wall backtest manifest across Nautilus, QC LEAN & TV."""
    from tier0_sota import provenance as prov
    from tier0_sota import research as res
    from tier0_sota.discovery import DISCOVERY_WALL_ISO, DISCOVERY_WALL_UTC_NS
    from tier0_sota.live.merit import CONVICTION_DOSSIER_FILE

    data_root = _resolve_data_root()
    manifests_dir = data_root / "manifests"
    tearsheet_dir = manifests_dir / "tearsheets"

    sim_cov = _read_json_optional(manifests_dir / "sim_backtest_coverage_manifest.json")
    sota_native = _read_json_optional(manifests_dir / "sota_upstream_native_manifest.json")
    tv_v4 = _read_json_optional(manifests_dir / "tv_official_backtest_v4_manifest.json")

    dossiers_by_num: dict[int, Path] = {}
    for path in manifests_dir.glob("prewall_h*_falsification_dossier.json"):
        if match := re.fullmatch(r"prewall_h([1-9][0-9]*)_falsification_dossier\.json", path.name):
            dossiers_by_num[int(match[1])] = path
    for path in manifests_dir.glob("h*_prewall_dossier.json"):
        if match := re.fullmatch(r"h([1-9][0-9]*)_prewall_dossier\.json", path.name):
            # Prefer canonical h{n}_prewall_dossier.json when both legacy and canonical exist.
            dossiers_by_num[int(match[1])] = path

    hypotheses: dict[str, Any] = {}
    for number, path in sorted(dossiers_by_num.items()):
        if number < 111 or not path.is_file():
            continue
        dossier = _read_json_optional(path)
        if not dossier:
            raise ValueError(f"Unreadable or empty pre-wall dossier: {path.name}")
        verdict = _dossier_verdict(dossier)
        tuning_blk = dossier.get("tuning")
        selected_arm = (
            (tuning_blk.get("selected_arm_id") if isinstance(tuning_blk, Mapping) else None)
            or dossier.get("selected_arm_id")
            or dossier.get("selected_arm")
        )
        hypotheses[f"h{number}"] = {
            "schema_version": dossier.get("schema_version"),
            "generated_at_utc": dossier.get("generated_at_utc") or dossier.get("created_utc"),
            "status": dossier.get("status") or verdict,
            "verdict": verdict,
            "selected_arm_id": selected_arm if isinstance(selected_arm, str) else None,
        }

    conviction_path = manifests_dir / CONVICTION_DOSSIER_FILE
    conviction = _read_json_optional(conviction_path)
    if conviction_path.is_file() and not conviction:
        raise ValueError(f"Unreadable or empty pre-wall dossier: {conviction_path.name}")

    qc_report_path = tearsheet_dir / "qc_lean_prewall_report.html"
    qc_summary = (sota_native.get("engine_reports") or {}).get("quantconnect_lean") or {}
    risk_rep = risk_kernel_sha256_attestation()
    raw_measured_sha = risk_rep.get("sha256") if isinstance(risk_rep, dict) else None
    if not isinstance(raw_measured_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_measured_sha):
        raise ValueError(
            f"risk_kernel_sha256_attestation returned invalid sha256: {raw_measured_sha!r}"
        )
    measured_risk_sha = raw_measured_sha
    risk_match = bool(
        isinstance(risk_rep, dict)
        and risk_rep.get("sha256_match") is True
        and measured_risk_sha == EXPECTED_RISK_SHA256
    )

    mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:15000")
    offline = os.environ.get("TIER0_DAGSTER_OFFLINE", "0").strip() == "1"
    now_utc = datetime.now(UTC)
    generated_at_ns = int(now_utc.timestamp() * 1_000_000_000)
    fit_start_ns = int(datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    fit_end_ns = (
        int(datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC).timestamp()) * 1_000_000_000 + 999_999_999
    )
    holdout_start_ns = int(datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    holdout_end_ns = int(DISCOVERY_WALL_UTC_NS)
    git_commit, _ = prov.detect_git_provenance()
    n_trials_cumulative = prov.read_trial_ledger_cumulative_k(
        manifests_dir / prov.DEFAULT_TRIAL_LEDGER_FILENAME,
        floor_k=0,
    )
    study_id_raw = sim_cov.get("compounding_run_id")
    study_id = (
        str(study_id_raw).strip()
        if isinstance(study_id_raw, str) and study_id_raw.strip()
        else "dagster_unified_sota_backtest"
    )
    dataset_digest = prov.compute_dataset_digest(
        metadata={
            "study_id": study_id,
            "hypotheses": list(hypotheses.keys()),
            "sim_cov_present": bool(sim_cov),
            "tv_v4_present": bool(tv_v4),
            "conviction_present": bool(conviction),
            "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        },
        extra_parts=(prov.UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA,),
    )
    cost_table_sha256 = prov.CANONICAL_COST_TABLE_4BPS_SHA256
    universe_sha256 = prov.compute_canonical_sha256(
        {
            "hypotheses": sorted(hypotheses.keys()),
            "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        }
    )
    raw_payload: dict[str, Any] = _sanitize_no_home_leaks(
        {
            "schema_version": prov.UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA,
            "study_id": study_id,
            "git_commit": git_commit,
            "risk_kernel_sha256": measured_risk_sha,
            "prereg_sha256": None,
            "dataset_digest": dataset_digest,
            "catalog_snapshot_sha256": None,
            "cost_table_sha256": cost_table_sha256,
            "split_config": prov.SplitConfigV2.model_validate(
                {
                    "prewall_cutoff": DISCOVERY_WALL_ISO,
                    "cpcv_n_folds": res.CPCV_N_FOLDS,
                    "cpcv_n_test_folds": res.CPCV_N_TEST_FOLDS,
                    "cpcv_oos_paths": 21,
                    "cpcv_min_samples": res.cpcv_min_samples(),
                    "tuning_window": "2024-01-01..2026-10-01",
                    "holdout_window": "2026-10-02..2026-10-15",
                }
            ).model_dump(mode="json"),
            "n_trials_cumulative": int(n_trials_cumulative),
            "window": "FIT",
            "synthetic": True,
            "promotion_eligible": False,
            "run_seq": 1,
            "generated_at_ns": generated_at_ns,
            "producer_id": "dagster:tier0_sota.definitions.unified_sota_backtest_manifest",
            "universe_sha256": universe_sha256,
            "universe_selected_at_ns": fit_end_ns,
            "parent_manifest_sha256": None,
            "fit_start_ns": fit_start_ns,
            "fit_end_ns": fit_end_ns,
            "holdout_start_ns": holdout_start_ns,
            "holdout_end_ns": holdout_end_ns,
            "wall_ns": holdout_end_ns,
            "max_input_ts_ns": fit_end_ns,
            "max_label_end_ns": fit_end_ns,
            "mtf_asof_lag_ns": 60_000_000_000,
            "holdout_rows_accessed": 0,
            "post_wall_rows_accessed": 0,
            "live_execution_enabled": False,
            "offline_attestation": {
                "mlflow_endpoint_contacted": False,
                "xerj_endpoint_contacted": False,
                "network_isolated": bool(offline),
            },
            "thresholds": prov.ManifestV2Thresholds.model_validate(
                {
                    "gate1_min_l1_fills": res.MIN_CPCV_SAMPLES,
                    "cpcv_min_samples": res.cpcv_min_samples(),
                    "hlz_t_hurdle": float(res.hlz_t_hurdle(max(1, n_trials_cumulative))),
                }
            ).model_dump(mode="json"),
            "joint_spa": prov.JointSpaV2(
                cost_1x=prov.JointSpaBlockV2(),
                cost_2x=prov.JointSpaBlockV2(),
            ).model_dump(mode="json", by_alias=True),
            "legs": {},
            "generated_at_utc": now_utc.isoformat(),
            "zero_custom_html_js": True,
            "zero_crypto": True,
            "paper_only": True,
            "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
            "risk_kernel_sha256_match": risk_match,
            "conviction_leverage_dossier": {
                "present": bool(conviction),
                "verdict": _dossier_verdict(conviction),
                "dry_run": bool(conviction.get("dry_run", False)) if conviction else None,
                "risk_kernel_sha256": conviction.get("risk_kernel_sha256"),
                "generated_at_utc": conviction.get("generated_at_utc")
                or conviction.get("created_utc"),
            },
            "nautilus_v2": {
                "sim_backtest_coverage_present": bool(sim_cov),
                "compounding_run_id": sim_cov.get("compounding_run_id"),
                "sessions": sim_cov.get("sessions"),
                "empirical_backtest": sim_cov.get("empirical_backtest"),
                "hypotheses_dossiers": hypotheses,
                "sota_native_summary": sota_native.get("summary"),
            },
            "quantconnect_lean": {
                "report_present": qc_report_path.is_file(),
                "report_bytes": qc_report_path.stat().st_size if qc_report_path.is_file() else 0,
                "report_url": "http://127.0.0.1:18793/tearsheets/qc_lean_prewall_report.html",
                "summary": qc_summary,
            },
            "tradingview_official_v4": {
                "present": bool(tv_v4),
                "strategy_sync": tv_v4.get("strategy_sync"),
                "aggregate_v4_8symbols": tv_v4.get("aggregate_v4_8symbols"),
                "aggregate_v3_vs_v4_matched7": tv_v4.get("aggregate_v3_vs_v4_matched7"),
                "mlflow": tv_v4.get("mlflow"),
            },
            "upstream_control_planes": {
                "dagster_launchpad": "http://127.0.0.1:13000/locations/tier0_sota.definitions/jobs/prewall_backtest_launchpad_job/playground",
                "mlflow_experiments": "http://127.0.0.1:15000/#/experiments/17",
                "mlflow_tv_backtests": "http://127.0.0.1:15000/#/experiments/16",
                "optuna_dashboard": "http://127.0.0.1:18080/dashboard",
                "caddy_tearsheets": "http://127.0.0.1:18793/tearsheets/",
                "grafana": "http://127.0.0.1:13001/d/tier0-sim-backtest-control-center",
                "finos_workspace": "http://localhost:11420/",
            },
        }
    )

    out_path = manifests_dir / "unified_sota_backtest_manifest.json"
    # Validate fail-closed & seal manifest_sha256 atomically before emission; retain numeric order.
    payload = prov.build_unified_sota_backtest_manifest_v2(
        raw_payload,
        output_path=out_path,
        sort_keys=False,
    )

    mlflow_logged = False
    mlflow_run_id: str | None = None
    mlflow_error: str | None = None
    if not offline:
        try:
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment("tier0-sota-upstream-backtest-manifest")
            with mlflow.start_run(run_name="unified-sota-backtest-manifest") as active_run:
                mlflow_run_id = str(active_run.info.run_id)
                mlflow.set_tags(
                    {
                        "schema_version": prov.UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA,
                        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
                        "zero_crypto": "true",
                        "zero_custom_html_js": "true",
                        "paper_only": "true",
                        "live_execution_enabled": "false",
                        "risk_kernel_sha256": measured_risk_sha,
                        "manifest_sha256": str(payload["manifest_sha256"]),
                    }
                )
                emp_bt = (payload.get("nautilus_v2") or {}).get("empirical_backtest") or {}
                tv_agg = (payload.get("tradingview_official_v4") or {}).get(
                    "aggregate_v4_8symbols"
                ) or {}
                metrics: dict[str, float] = {
                    "qc_report_bytes": float(
                        (payload.get("quantconnect_lean") or {}).get("report_bytes") or 0
                    ),
                }
                for key_src, key_dst in (
                    ("total_orders", "nautilus_total_orders"),
                    ("total_fills", "nautilus_total_fills"),
                    ("win_rate", "nautilus_win_rate"),
                    ("total_return_pct", "nautilus_total_return_pct"),
                ):
                    raw_val = emp_bt.get(key_src)
                    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                        metrics[key_dst] = float(raw_val)
                if isinstance(tv_agg.get("aggregate_profit_factor"), (int, float)):
                    metrics["tv_v4_aggregate_pf"] = float(tv_agg["aggregate_profit_factor"])
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(str(out_path), artifact_path="unified_manifest")
                mlflow_logged = True
        except Exception as exc:
            mlflow_error = str(exc)

    return {
        "schema_version": payload["schema_version"],
        "manifest_sha256": payload["manifest_sha256"],
        "manifest_path": str(out_path),
        "generated_at_utc": payload["generated_at_utc"],
        "risk_kernel_sha256_match": payload["risk_kernel_sha256_match"],
        "mlflow_logged": mlflow_logged,
        "mlflow_run_id": mlflow_run_id,
        "mlflow_error": mlflow_error,
    }


@asset(
    group_name="sim_backtest",
    deps=[
        prewall_pit_audit,
        paper_farm_performance_snapshot,
        shadow_replay_tca_parity_reconciliation,
        unified_sota_backtest_manifest,
    ],
)
def persymbol_performance_manifest() -> dict[str, object]:
    """Materialize unified 4-lane Per-Symbol E2E manifest & Parquet summary (12th active asset)."""
    from scripts.build_persymbol_e2e_manifest import build_persymbol_e2e_manifest

    data_root = _resolve_data_root()
    manifests_dir = data_root / "manifests"
    out_manifest = manifests_dir / "persymbol_e2e_2020_2026_manifest.json"
    doc = build_persymbol_e2e_manifest(data_root=data_root, manifest_path=out_manifest)

    mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:15000")
    mlflow_logged = False
    mlflow_run_id: str | None = None
    mlflow_error: str | None = None
    offline = os.environ.get("TIER0_DAGSTER_OFFLINE", "0").strip() == "1"
    if not offline:
        try:
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment("tier0-sota-persymbol-performance-manifest")
            with mlflow.start_run(run_name="persymbol-performance-manifest") as active_run:
                mlflow_run_id = str(active_run.info.run_id)
                mlflow.set_tags(
                    {
                        "schema_version": str(doc.get("schema_version") or ""),
                        "prewall_cutoff_iso": str(doc.get("prewall_cutoff_iso") or ""),
                        "zero_crypto": "true",
                        "zero_custom_html_js": "true",
                        "paper_only": "true",
                        "live_execution_enabled": "false",
                        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
                    }
                )
                mlflow.log_metrics(
                    {
                        "unique_symbols_count": float(doc.get("unique_symbols_count") or 0),
                        "core_symbols_count": float(doc.get("core_symbols_count") or 0),
                        "parquet_rows_count": float(doc.get("parquet_rows_count") or 0),
                        "unified_summary_rows_count": float(
                            doc.get("unified_summary_rows_count") or 0
                        ),
                        "tca_parity_symbols_count": float(
                            len(doc.get("per_symbol_tca_parity") or {})
                        ),
                        "live_tier1_symbols_count": float(
                            len(doc.get("per_symbol_live_tier1") or {})
                        ),
                    }
                )
                mlflow.log_artifact(str(out_manifest), artifact_path="persymbol_manifest")
                mlflow_logged = True
        except Exception as exc:
            mlflow_error = str(exc)

    return cast(
        dict[str, object],
        _sanitize_no_home_leaks(
            {
                "schema_version": doc.get("schema_version"),
                "manifest_path": str(out_manifest),
                "parquet_rows_path": doc.get("parquet_rows_path"),
                "unified_summary_parquet_path": doc.get("unified_summary_parquet_path"),
                "generated_at_utc": doc.get("generated_at_utc"),
                "prewall_cutoff_iso": doc.get("prewall_cutoff_iso"),
                "paper_only": True,
                "live_execution_enabled": False,
                "risk_kernel_sha256_match": doc.get("risk_kernel_sha256_match"),
                "unique_symbols_count": doc.get("unique_symbols_count"),
                "core_symbols_count": doc.get("core_symbols_count"),
                "parquet_rows_count": doc.get("parquet_rows_count"),
                "unified_summary_rows_count": doc.get("unified_summary_rows_count"),
                "mlflow_logged": mlflow_logged,
                "mlflow_run_id": mlflow_run_id,
                "mlflow_error": mlflow_error,
            }
        ),
    )


_COMPOUNDING_ASSET_SELECTION = [
    prewall_pit_audit,
    risk_kernel_sha256_attestation,
    paper_farm_performance_snapshot,
    inspect_safety_and_philosophy_eval,
    adr_governance_and_graph_sync,
    sim_vs_paper_parity_reconciliation,
    shadow_replay_tca_parity_reconciliation,
    frontier_trigger_telemetry,
    compounding_self_reflection_snapshot,
]

_BACKTEST_LAUNCHPAD_ASSET_SELECTION = [
    prewall_pit_audit,
    risk_kernel_sha256_attestation,
    prewall_backtest_suite_run,
    unified_sota_backtest_manifest,
    persymbol_performance_manifest,
]

NONSTOP_COMPOUNDING_TIMER_SPEC: dict[str, object] = {
    "systemd_service": "tier0-compounding-loop.service",
    "systemd_timer": "tier0-compounding-loop.timer",
    "cadence": "2h",
    "dagster_job": "nonstop_compounding_loop_job",
    "dagster_schedule": "daily_compounding_reflection_schedule",
    "paper_only": True,
    "live_execution_enabled": False,
}

_FRONTIER_AND_PARITY_ASSET_SELECTION = [
    prewall_pit_audit,
    paper_farm_performance_snapshot,
    adr_governance_and_graph_sync,
    sim_vs_paper_parity_reconciliation,
    frontier_trigger_telemetry,
    persymbol_performance_manifest,
]

compounding_reflection_job = define_asset_job(
    name="compounding_reflection_job",
    selection=_COMPOUNDING_ASSET_SELECTION,
)

nonstop_compounding_loop_job = define_asset_job(
    name="nonstop_compounding_loop_job",
    selection=_COMPOUNDING_ASSET_SELECTION,
    description=(
        "24/5 paper-only non-stop compounding loop asset job paired with native "
        "systemd timer tier0-compounding-loop.timer (2h cadence, zero Python sleep loops)."
    ),
)

frontier_and_parity_job = define_asset_job(
    name="frontier_and_parity_job",
    selection=_FRONTIER_AND_PARITY_ASSET_SELECTION,
    description=(
        "7-day lightweight Dagster job materializing frontier_trigger_telemetry "
        "(full prewall-lake disk sizing & 4 upstream watch triggers) and "
        "sim_vs_paper_parity_reconciliation across weekends without heavy reflection."
    ),
)

prewall_backtest_launchpad_job = define_asset_job(
    name="prewall_backtest_launchpad_job",
    selection=_BACKTEST_LAUNCHPAD_ASSET_SELECTION,
    description=(
        "Interactive Dagster Launchpad setup and unified manifest job orchestrating "
        "pre-wall NautilusTrader v2 backtests, tearsheets, QC LEAN, and TV v4.0 lineage."
    ),
)

daily_compounding_reflection_schedule = ScheduleDefinition(
    name="daily_compounding_reflection_schedule",
    job=compounding_reflection_job,
    cron_schedule="0 21 * * 1-5",
    execution_timezone="America/New_York",
    default_status=DefaultScheduleStatus.RUNNING,
    description=(
        "Weekday 21:00 ET (outside 18:00-20:30 ET live exclusion window) offline/lake-only "
        "compounding reflection & DSPy/GEPA schedule strictly bounded to FIT <= 2026-10-01 "
        "with LIVE_EXECUTION_ENABLED=false."
    ),
)

daily_frontier_and_parity_schedule = ScheduleDefinition(
    name="daily_frontier_and_parity_schedule",
    job=frontier_and_parity_job,
    cron_schedule="0 6 * * *",
    execution_timezone="America/New_York",
    default_status=DefaultScheduleStatus.STOPPED,
)

_DEFAULT_OFF_HOT_PATH_MLFLOW_URI = "http://127.0.0.1:15000"
_DEFAULT_OFF_HOT_PATH_OTEL_ENDPOINT = "http://127.0.0.1:4318"
_BANKED_API_POOL_FLOOR_USD = Decimal("25.00")
_BANKED_API_CARD_LIABILITY_USD = Decimal("0.00")


def _resolve_off_hot_path_mlflow_uri(explicit: str = "") -> str:
    """Resolve live HTTP(S) MLflow URI (defaults to +10000 loopback :15000); reject sqlite/file."""
    from urllib.parse import urlsplit

    candidate = explicit.strip() or os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not candidate:
        candidate = _DEFAULT_OFF_HOT_PATH_MLFLOW_URI
    parsed = urlsplit(candidate)
    if (parsed.scheme or "").lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Off-hot-path MLflow URI must be http(s):// (got {candidate!r}); "
            "sqlite:/file: URIs are prohibited"
        )
    return candidate.rstrip("/")


def _resolve_off_hot_path_otel_endpoints(explicit: str = "") -> tuple[str, str, str]:
    """Resolve OTLP HTTP base endpoint + /v1/traces + /v1/metrics (defaults to 127.0.0.1:4318)."""
    from urllib.parse import urlsplit

    base = (
        explicit.strip()
        or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        or _DEFAULT_OFF_HOT_PATH_OTEL_ENDPOINT
    ).rstrip("/")
    parsed = urlsplit(base)
    if (parsed.scheme or "").lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Off-hot-path OTel endpoint must be http(s):// (got {base!r})")
    return base, f"{base}/v1/traces", f"{base}/v1/metrics"


def _resolve_off_hot_path_model(
    *,
    explicit: str = "",
    env_var: str,
    provider: Literal["anthropic", "openai", "google"],
) -> str:
    """Resolve explicit/env-configured off-hot-path model; defaults to legacy Google/Anthropic."""
    from evals.edgar_catalyst_workflow import resolve_edgar_catalyst_model

    candidate = explicit.strip() or os.environ.get(env_var, "").strip()
    return resolve_edgar_catalyst_model(candidate, provider=provider, env={})


def _assert_off_hot_path_banked_api_guards(
    *,
    provider: Literal["anthropic", "openai", "google"],
    budget_raw: str,
    budget_env_var: str,
    pool_headroom_raw: str = "",
    model: str | None = None,
) -> tuple[Decimal, Decimal | None]:
    """Enforce fail-closed off-hot-path safety, explicit budget cap, transport, and credentials.

    The credential is the provider's own: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or for Google
    `GEMINI_API_KEY` with none of the variables that would select another Google key. A provider
    this function does not know is refused, not mapped onto another provider's key.
    """
    from evals.decimal_meter import (
        DailyBudgetExceededError,
        _validate_required_daily_budget_usd,
        resolve_banked_api_transport,
        resolve_google_api_key,
    )

    live_flag = os.environ.get("LIVE_EXECUTION_ENABLED", "false").strip().lower()
    if live_flag != "false":
        raise PermissionError(
            "Off-hot-path Dagster eval schedules require LIVE_EXECUTION_ENABLED=false "
            f"(got {live_flag!r})"
        )

    resolve_banked_api_transport(model=model)

    raw_budget = budget_raw.strip() or os.environ.get(budget_env_var, "").strip()
    if not raw_budget:
        raise DailyBudgetExceededError(
            f"Missing mandatory explicit daily budget cap: set {budget_env_var} or op config "
            "daily_budget_usd (fail-closed; zero paid-card fallback)"
        )
    try:
        parsed_budget = Decimal(raw_budget)
    except Exception as exc:
        raise DailyBudgetExceededError(
            f"Invalid daily_budget_usd {raw_budget!r} for {budget_env_var}"
        ) from exc
    resolved_budget = _validate_required_daily_budget_usd(parsed_budget)

    if provider == "google":
        resolve_google_api_key()
    elif provider in ("anthropic", "openai"):
        env_key = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
        if not os.environ.get(env_key, "").strip():
            raise PermissionError(
                f"Missing banked-API credential {env_key} for provider={provider!r} "
                "(fail-closed; zero paid-card fallback and zero silent fake-green)"
            )
    else:
        raise ValueError(f"Unknown banked-API provider {provider!r}: no credential is mapped")

    pool_balance = _resolve_off_hot_path_pool_balance(pool_headroom_raw)
    return resolved_budget, pool_balance.remaining_above_floor_usd


def _resolve_off_hot_path_pool_balance(pool_headroom_raw: str = "") -> "BankedPoolBalance":
    """Resolve headroom above the USD 25.00 floor and the source that number came from.

    A metered balance in `TIER0_BANKED_API_POOL_METERED_BALANCE_USD` needs a recent as-of time.
    The op config or `TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD` is a static allowance.
    When both are set the smaller headroom is enforced, so a metered reading never loosens an
    explicit cap, and the receipt names the source of the enforced number. Neither is a provider
    balance readback.
    """
    from evals.decimal_meter import resolve_banked_api_pool_balance

    return resolve_banked_api_pool_balance(static_headroom_raw=pool_headroom_raw)


def _assert_off_hot_path_pool_ledger() -> dict[str, Any]:
    """Second layer of the Google pool guard: the monthly pool ledger exists and validates.

    The workflow preflight and `run_promptfoo_suite` make the same check and take the reserves;
    this one refuses in the op before anything else runs. Raises `PoolLedgerError`.
    """
    from evals.banked_api_pool_ledger import (
        PoolLedger,
        compute_pool_rotation_telemetry,
        resolve_pool_monthly_cap_usd,
    )

    monthly_cap_usd = resolve_pool_monthly_cap_usd()
    ledger = PoolLedger.from_env(monthly_cap_usd=monthly_cap_usd)
    state = ledger.read()
    month_total = state.month_total_usd(datetime.now(UTC))
    rotation = compute_pool_rotation_telemetry(
        month_total_usd=month_total,
        monthly_cap_usd=monthly_cap_usd,
    )
    return {
        "pool": ledger.pool,
        "ledger_file": ledger.path.name,
        "monthly_cap_usd": str(monthly_cap_usd),
        "month_total_usd": str(month_total),
        **rotation,
    }


def _load_prewall_edgar_digest(manifests_dir: Path, explicit_path: str = "") -> Any:
    """Require the configured pre-wall filing, including when using the standard path."""
    from evals.prompt_cache_bank import SecFilingDigest

    candidate_str = (
        explicit_path.strip() or os.environ.get("TIER0_EDGAR_CATALYST_DIGEST_JSON", "").strip()
    )
    digest_path = (
        Path(candidate_str) if candidate_str else manifests_dir / "edgar_catalyst_input_digest.json"
    )
    if not digest_path.is_file():
        raise FileNotFoundError(f"Configured SEC catalyst digest JSON not found: {digest_path}")
    raw = json.loads(digest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"SEC catalyst digest JSON must be an object: {digest_path}")
    fields = ("filing_id", "ticker", "form_type", "filing_date", "excerpt_text", "cik")
    for field in fields:
        if not isinstance(raw.get(field), str) or not raw[field].strip():
            raise ValueError(f"Missing or invalid SEC filing field {field}")
    items = raw.get("items", [])
    if not isinstance(items, list) or not all(
        isinstance(item, str) and item.strip() for item in items
    ):
        raise ValueError("Invalid SEC filing items")
    return SecFilingDigest(
        filing_id=raw["filing_id"],
        ticker=raw["ticker"],
        form_type=raw["form_type"],
        filing_date=raw["filing_date"],
        excerpt_text=raw["excerpt_text"],
        company_name=raw.get("company_name") or raw["ticker"],
        cik=raw["cik"],
        items=tuple(items),
    )


class EdgarCatalystScheduleConfig(Config):
    """Config for weekday off-hot-path Pydantic AI + DBOS SEC catalyst triage schedule.

    The job runs on Google's Gemini Developer API by default, behind the monthly pool ledger.
    Leave `model` empty to honor `TIER0_EDGAR_CATALYST_MODEL` (systemd defaults to
    `gemini-4-neon`; frontier fast-tier fallback when unset is `gemini-4-hydrogen`).
    """

    provider: Literal["anthropic", "openai", "google"] = "google"
    model: str = ""
    daily_budget_usd: str = ""
    pool_remaining_above_floor_usd: str = ""
    max_output_tokens: int = 1024
    mlflow_tracking_uri: str = ""
    otel_otlp_endpoint: str = ""
    digest_json_path: str = ""


def _validate_edgar_workflow_receipt_for_schedule(
    wf_receipt: Any,
    *,
    expected_filing_id: str,
    expected_idempotency_digest: str | None = None,
    expected_run_id: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed validation of an EDGAR workflow receipt for Dagster and systemd entries.

    Returns `(is_reused, validated_metadata)`. Never relies on bare `assert` so all
    checks remain enforced identically under both normal `python` and `python -O`.
    For fresh successes (`deduplicated is False`), binds all four invariants via
    `validate_fresh_edgar_workflow_receipt`: requested filing, meaningful authenticated
    brief for that filing, expected idempotency digest, and current invocation `run_id`.
    """
    from evals.edgar_catalyst_workflow import (
        compute_v2_filing_idempotency_digest,
        validate_edgar_reused_receipt_freshness,
        validate_fresh_edgar_workflow_receipt,
        validate_original_edgar_settlement,
    )

    if not isinstance(wf_receipt, Mapping):
        raise RuntimeError("Off-hot-path Pydantic AI + DBOS workflow returned non-mapping receipt")
    dedup_raw = wf_receipt.get("deduplicated")
    if (
        wf_receipt.get("status") != "OK"
        or type(dedup_raw) is not bool
        or wf_receipt.get("advisory_only") is not True
        or wf_receipt.get("order_eligible") is not False
        or bool(wf_receipt.get("stop_flags"))
    ):
        raise RuntimeError(
            "Off-hot-path Pydantic AI + DBOS workflow failed fail-closed contract checks: "
            f"status={wf_receipt.get('status')!r}, "
            f"advisory_only={wf_receipt.get('advisory_only')!r}, "
            f"order_eligible={wf_receipt.get('order_eligible')!r}, "
            f"deduplicated={dedup_raw!r}"
        )
    if dedup_raw is False:
        fresh_meta = validate_fresh_edgar_workflow_receipt(
            wf_receipt,
            expected_filing_id=expected_filing_id,
            expected_idempotency_digest=expected_idempotency_digest,
            expected_run_id=expected_run_id,
            allow_postwall_live=False,
        )
        return False, fresh_meta

    orig_id = compute_v2_filing_idempotency_digest(expected_filing_id)
    if expected_idempotency_digest is not None and expected_idempotency_digest != orig_id:
        raise RuntimeError("Reused EDGAR expected digest mismatch")
    original = wf_receipt.get("original_receipt")
    original_run = wf_receipt.get("original_run_id")
    if not isinstance(original_run, str) or not original_run.strip():
        raise RuntimeError("Missing original_run_id for reused EDGAR receipt")
    validate_fresh_edgar_workflow_receipt(
        original,
        expected_filing_id=expected_filing_id,
        expected_idempotency_digest=orig_id,
        expected_run_id=original_run,
    )
    if not isinstance(original, Mapping) or any(
        wf_receipt.get(key) != original.get(key)
        for key in (
            "schema_version",
            "filing_id",
            "brief",
            "idempotency_digest_sha256",
            "dbos_workflow_id",
        )
    ):
        raise RuntimeError("Reused EDGAR receipt conflicts with original filing or digest")
    orig_filing_id = original["filing_id"]
    if not expected_run_id or wf_receipt.get("run_id") != expected_run_id:
        raise RuntimeError("Reused EDGAR receipt run_id mismatch")
    if (
        type(wf_receipt.get("request_count")) is not int
        or wf_receipt["request_count"] != 0
        or wf_receipt.get("dedup_cost_usd") != "0"
    ):
        raise RuntimeError("Reused EDGAR receipt must have zero requests and zero new cost")
    validate_original_edgar_settlement(original)
    for key in ("pool_ledger", "telemetry"):
        if key in wf_receipt and wf_receipt[key] != original[key]:
            raise RuntimeError("Reused EDGAR settlement conflicts with original")
    resolved_now = now_utc if now_utc is not None else datetime.now(UTC)
    validate_edgar_reused_receipt_freshness(
        wf_receipt.get("original_updated_at_utc"), now=resolved_now
    )
    return True, {
        "generated_at_utc": resolved_now.isoformat(),
        "filing_id": orig_filing_id.strip(),
        "original_receipt_id": orig_id,
        "original_status": wf_receipt["status"],
        "original_usage_status": original["telemetry"].get("usage_status"),
        "original_updated_at_utc": str(wf_receipt["original_updated_at_utc"]),
        "original_run_id": wf_receipt.get("original_run_id"),
    }


def _finalize_systemd_edgar_receipt(
    *,
    wf_receipt: Any,
    expected_filing_id: str,
    run_id: str,
    model: str,
    daily_budget: Decimal,
    pool_ledger: Mapping[str, Any] | None,
    mlflow_uri: str,
    otel_base: str,
    brief_path: Path,
    receipt_path: Path,
    expected_idempotency_digest: str | None = None,
) -> dict[str, Any]:
    """Validate workflow output, write the atomic systemd manifest, and return stdout payload.

    Reports authenticated deduplicated replays as `REUSED` at zero cost on both manifest and
    stdout (matching Dagster's `REUSED`) without republishing prior charges or traces.
    Exits non-zero via `sys.exit` without writing any manifest on contract failures.
    """
    from evals.pit_seal import FIT_END_DATE

    try:
        is_reused, validated_meta = _validate_edgar_workflow_receipt_for_schedule(
            wf_receipt,
            expected_filing_id=expected_filing_id,
            expected_idempotency_digest=expected_idempotency_digest,
            expected_run_id=run_id,
        )
    except (RuntimeError, ValueError) as exc:
        sys.exit(
            json.dumps(
                {
                    "status": wf_receipt.get("status") if isinstance(wf_receipt, Mapping) else None,
                    "stop_flags": (
                        wf_receipt.get("stop_flags") if isinstance(wf_receipt, Mapping) else None
                    ),
                    "pool_ledger": (
                        wf_receipt.get("pool_ledger") if isinstance(wf_receipt, Mapping) else None
                    ),
                    "error": str(exc),
                }
            )
        )

    if is_reused:
        reused_rec = cast(
            dict[str, Any],
            _sanitize_no_home_leaks(
                {
                    "schema_version": "tier0.weekday-pydantic-dbos-edgar-catalyst-receipt.v1",
                    "schedule_name": "tier0-sota-pydantic-dbos-edgar.timer",
                    "generated_at_utc": validated_meta["generated_at_utc"],
                    "status": "REUSED",
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "advisory_only": True,
                    "order_eligible": False,
                    "filing_id": validated_meta["filing_id"],
                    "run_id": run_id,
                    "original_run_id": validated_meta["original_run_id"],
                    "original_receipt_id": validated_meta["original_receipt_id"],
                    "original_status": validated_meta["original_status"],
                    "original_usage_status": validated_meta["original_usage_status"],
                    "original_updated_at_utc": validated_meta["original_updated_at_utc"],
                    "model": model,
                    "pool_ledger_at_start": pool_ledger,
                    "deduplicated": True,
                    "request_count": 0,
                    "dedup_cost_usd": "0",
                }
            ),
        )
        _write_json_atomic(receipt_path, reused_rec)
        return {
            "status": "REUSED",
            "filing_id": validated_meta["filing_id"],
            "run_id": run_id,
            "original_run_id": validated_meta["original_run_id"],
            "original_receipt_id": validated_meta["original_receipt_id"],
            "original_updated_at_utc": validated_meta["original_updated_at_utc"],
            "model": model,
            "deduplicated": True,
            "request_count": 0,
            "dedup_cost_usd": "0",
        }

    rec_filing_id = str(validated_meta["filing_id"])
    fresh_rec = cast(
        dict[str, Any],
        _sanitize_no_home_leaks(
            {
                "schema_version": "tier0.weekday-pydantic-dbos-edgar-catalyst-receipt.v1",
                "schedule_name": "tier0-sota-pydantic-dbos-edgar.timer",
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "status": "OK",
                "paper_only": True,
                "live_execution_enabled": False,
                "advisory_only": True,
                "order_eligible": False,
                "fit_cutoff_iso": FIT_END_DATE.isoformat(),
                "filing_id": rec_filing_id,
                "run_id": run_id,
                "model": model,
                "daily_budget_usd": str(daily_budget),
                "pool_floor_usd": str(_BANKED_API_POOL_FLOOR_USD),
                "pool_ledger_at_start": pool_ledger,
                "card_liability_usd": str(_BANKED_API_CARD_LIABILITY_USD),
                "mlflow_tracking_uri": mlflow_uri,
                "otel_otlp_endpoint": otel_base,
                "brief_receipt_path": str(brief_path),
                "workflow_receipt": wf_receipt,
            }
        ),
    )
    _write_json_atomic(receipt_path, fresh_rec)
    return {
        "status": "OK",
        "filing_id": rec_filing_id,
        "run_id": run_id,
        "model": model,
        "deduplicated": False,
        "pool_ledger": wf_receipt.get("pool_ledger"),
        "observability": wf_receipt.get("observability"),
        "telemetry": wf_receipt.get("telemetry"),
    }


@op(name="pydantic_dbos_edgar_catalyst_op")
def pydantic_dbos_edgar_catalyst_op(
    config: EdgarCatalystScheduleConfig,
) -> dict[str, object]:
    """Run off-hot-path Pydantic AI + DBOS SEC catalyst triage with atomic receipt & OTel export."""
    from evals.decimal_meter import _normalize_model_id
    from evals.edgar_catalyst_workflow import (
        DEFAULT_NEON_MAX_OUTPUT_TOKENS,
        DEFAULT_NEON_THINKING_BUDGET,
        WorkflowRunConfig,
        compute_filing_idempotency_digest,
        run_edgar_catalyst_workflow,
    )
    from evals.pit_seal import FIT_END_DATE

    resolved_model = _resolve_off_hot_path_model(
        explicit=config.model,
        env_var="TIER0_EDGAR_CATALYST_MODEL",
        provider=config.provider,
    )
    daily_budget, pool_headroom = _assert_off_hot_path_banked_api_guards(
        provider=config.provider,
        budget_raw=config.daily_budget_usd,
        budget_env_var="TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD",
        pool_headroom_raw=config.pool_remaining_above_floor_usd,
        model=resolved_model,
    )
    pool_balance = _resolve_off_hot_path_pool_balance(config.pool_remaining_above_floor_usd)
    pool_ledger = _assert_off_hot_path_pool_ledger() if config.provider == "google" else None
    mlflow_uri = _resolve_off_hot_path_mlflow_uri(config.mlflow_tracking_uri)
    otel_base, otel_traces_url, otel_metrics_url = _resolve_off_hot_path_otel_endpoints(
        config.otel_otlp_endpoint
    )

    manifests_dir = _resolve_data_root() / "manifests"
    state_dir = manifests_dir / "edgar_catalyst_state"
    brief_receipt_path = manifests_dir / "edgar_catalyst_workflow_latest_brief.json"
    schedule_receipt_path = manifests_dir / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"

    digest = _load_prewall_edgar_digest(manifests_dir, config.digest_json_path)
    run_id = uuid.uuid4().hex
    expected_idem_digest = compute_filing_idempotency_digest(
        digest,
        provider=config.provider,
        model=resolved_model,
        allow_postwall_live=False,
    )
    edgar_max_output = config.max_output_tokens
    edgar_thinking_budget: int | None = None
    if config.provider == "google" and _normalize_model_id(resolved_model) == "gemini-4-neon":
        if edgar_max_output == 1024:
            edgar_max_output = DEFAULT_NEON_MAX_OUTPUT_TOKENS
        if edgar_max_output >= DEFAULT_NEON_MAX_OUTPUT_TOKENS:
            edgar_thinking_budget = DEFAULT_NEON_THINKING_BUDGET
    wf_cfg = WorkflowRunConfig(
        run_id=run_id,
        daily_budget_usd=daily_budget,
        provider=config.provider,
        model=resolved_model,
        pool_remaining_above_floor_usd=pool_headroom,
        max_output_tokens=edgar_max_output,
        thinking_budget=edgar_thinking_budget,
        allow_postwall_live=False,
        state_dir=state_dir,
        mlflow_tracking_uri=mlflow_uri,
        otel_traces_url=otel_traces_url,
        otel_metrics_url=otel_metrics_url,
        emit_live_telemetry=True,
        out_receipt_path=brief_receipt_path,
        genai_meter_receipt_dir=manifests_dir,
    )
    wf_receipt = run_edgar_catalyst_workflow(digest, wf_cfg, use_dbos=True)
    is_reused, validated_meta = _validate_edgar_workflow_receipt_for_schedule(
        wf_receipt,
        expected_filing_id=digest.filing_id,
        expected_idempotency_digest=expected_idem_digest,
        expected_run_id=run_id,
    )
    if is_reused:
        # Never stamp an old trace, response or settlement as a new completion.
        reused: dict[str, object] = {
            "schema_version": "tier0.weekday-pydantic-dbos-edgar-catalyst-receipt.v1",
            "schedule_name": "weekday_pydantic_dbos_edgar_catalyst_schedule",
            "generated_at_utc": validated_meta["generated_at_utc"],
            "status": "REUSED",
            "advisory_only": True,
            "order_eligible": False,
            "filing_id": validated_meta["filing_id"],
            "run_id": run_id,
            "original_run_id": validated_meta["original_run_id"],
            "original_receipt_id": validated_meta["original_receipt_id"],
            "original_status": validated_meta["original_status"],
            "original_usage_status": validated_meta["original_usage_status"],
            "original_updated_at_utc": validated_meta["original_updated_at_utc"],
            "deduplicated": True,
            "request_count": 0,
            "dedup_cost_usd": "0",
        }
        _write_json_atomic(schedule_receipt_path, reused)
        return reused

    schedule_receipt = cast(
        dict[str, Any],
        _sanitize_no_home_leaks(
            {
                "schema_version": "tier0.weekday-pydantic-dbos-edgar-catalyst-receipt.v1",
                "schedule_name": "weekday_pydantic_dbos_edgar_catalyst_schedule",
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "status": "OK",
                "paper_only": True,
                "live_execution_enabled": False,
                "advisory_only": True,
                "order_eligible": False,
                "fit_cutoff_iso": FIT_END_DATE.isoformat(),
                "filing_id": str(validated_meta["filing_id"]),
                "run_id": run_id,
                "daily_budget_usd": str(daily_budget),
                "pool_floor_usd": str(_BANKED_API_POOL_FLOOR_USD),
                "pool_balance": pool_balance.to_dict(),
                "pool_ledger_at_start": pool_ledger,
                "card_liability_usd": str(_BANKED_API_CARD_LIABILITY_USD),
                "mlflow_tracking_uri": mlflow_uri,
                "otel_otlp_endpoint": otel_base,
                "brief_receipt_path": str(brief_receipt_path),
                "workflow_receipt": wf_receipt,
            }
        ),
    )
    _write_json_atomic(schedule_receipt_path, schedule_receipt)
    return cast(dict[str, object], schedule_receipt)


@job(
    name="pydantic_dbos_edgar_catalyst_job",
    description=(
        "Off-hot-path weekday Pydantic AI 2.79.0 + DBOS 3.7.0 SEC catalyst triage job "
        "(FIT <= 2026-10-01, explicit daily USD budget cap, $25 pool floor, $0 card liability, "
        "MLflow :15000 + OTel :4318 gen_ai.* telemetry, atomic receipt)."
    ),
)
def pydantic_dbos_edgar_catalyst_job() -> None:
    pydantic_dbos_edgar_catalyst_op()


weekday_pydantic_dbos_edgar_catalyst_schedule = ScheduleDefinition(
    name="weekday_pydantic_dbos_edgar_catalyst_schedule",
    job=pydantic_dbos_edgar_catalyst_job,
    cron_schedule="15 17 * * 1-5",
    execution_timezone="America/New_York",
    default_status=DefaultScheduleStatus.STOPPED,
    description=(
        "Weekday 17:15 ET (post-RTH close, outside 18:00-20:30 ET live exclusion window) "
        "off-hot-path Pydantic AI + DBOS SEC catalyst triage schedule (FIT <= 2026-10-01, "
        "fail-closed budget & banked-API credential guard, LIVE_EXECUTION_ENABLED=false)."
    ),
)


class PromptfooRegressionScheduleConfig(Config):
    """Config for weekday off-hot-path Promptfoo regression suite schedule.

    The job runs on Google's Gemini Developer API by default, behind the monthly pool ledger.
    Leave `model` empty to honor `TIER0_PROMPTFOO_MODEL` (systemd defaults to `gemini-4-neon`;
    frontier fast-tier fallback when unset is `gemini-4-hydrogen`).
    """

    provider: Literal["anthropic", "openai", "google"] = "google"
    model: str = ""
    daily_budget_usd: str = ""
    pool_remaining_above_floor_usd: str = ""
    mlflow_tracking_uri: str = ""
    otel_otlp_endpoint: str = ""
    max_concurrency: int = 1


@op(name="promptfoo_regression_op")
def promptfoo_regression_op(
    config: PromptfooRegressionScheduleConfig,
) -> dict[str, object]:
    """Run off-hot-path Promptfoo regression suite with OTel gen_ai.* export & atomic receipt."""
    from evals.decimal_meter import DailyBudgetExceededError
    from evals.pit_seal import FIT_END_DATE
    from scripts.run_promptfoo_live import run_promptfoo_suite

    resolved_model = _resolve_off_hot_path_model(
        explicit=config.model,
        env_var="TIER0_PROMPTFOO_MODEL",
        provider=config.provider,
    )
    daily_budget, pool_headroom = _assert_off_hot_path_banked_api_guards(
        provider=config.provider,
        budget_raw=config.daily_budget_usd,
        budget_env_var="TIER0_PROMPTFOO_DAILY_BUDGET_USD",
        pool_headroom_raw=config.pool_remaining_above_floor_usd,
        model=resolved_model,
    )
    pool_balance = _resolve_off_hot_path_pool_balance(config.pool_remaining_above_floor_usd)
    # Google: the monthly pool ledger is the pool guard, and it is mandatory. The floor variables
    # are not required for it; when an operator sets them they still apply below.
    pool_ledger = _assert_off_hot_path_pool_ledger() if config.provider == "google" else None
    if pool_headroom is None and config.provider != "google":
        # This op always makes funded calls. With no headroom configured there is nothing to
        # hold the spend above the pool floor, so the run is refused, not waved through.
        raise DailyBudgetExceededError(
            "Promptfoo regression is a funded run and no banked-API pool headroom is configured "
            "(USD 25.00 pool floor; fail-closed): set TIER0_BANKED_API_POOL_METERED_BALANCE_USD "
            "with TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC, or "
            "TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD, or op config "
            "pool_remaining_above_floor_usd"
        )
    if pool_headroom is not None and daily_budget > pool_headroom:
        raise DailyBudgetExceededError(
            "Promptfoo daily budget cap exceeds remaining banked-API headroom above "
            f"USD 25.00 pool floor ({daily_budget} > {pool_headroom})"
        )

    mlflow_uri = _resolve_off_hot_path_mlflow_uri(config.mlflow_tracking_uri)
    otel_base, otel_traces_url, otel_metrics_url = _resolve_off_hot_path_otel_endpoints(
        config.otel_otlp_endpoint
    )
    os.environ["PROMPTFOO_DISABLE_TELEMETRY"] = "1"
    os.environ["PROMPTFOO_DISABLE_UPDATE"] = "1"

    manifests_dir = _resolve_data_root() / "manifests"
    eval_output_path = manifests_dir / "promptfoo_live_eval_output.json"
    schedule_receipt_path = manifests_dir / "weekday_promptfoo_regression_receipt.json"

    suite_result = run_promptfoo_suite(
        daily_budget_usd=daily_budget,
        offline=False,
        dry_run=False,
        output_json_path=eval_output_path,
        provider=config.provider,
        model=resolved_model,
        mlflow_uri=mlflow_uri,
        otel_traces_url=otel_traces_url,
        otel_metrics_url=otel_metrics_url,
        emit_live_telemetry=True,
        max_concurrency=config.max_concurrency,
        genai_meter_receipt_dir=manifests_dir,
        pool_balance=pool_balance,
    )
    schedule_receipt = cast(
        dict[str, Any],
        _sanitize_no_home_leaks(
            {
                "schema_version": "tier0.weekday-promptfoo-regression-receipt.v1",
                "schedule_name": "weekday_promptfoo_regression_schedule",
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "status": suite_result.get("status"),
                "paper_only": True,
                "live_execution_enabled": False,
                "advisory_only": True,
                "order_eligible": False,
                "fit_cutoff_iso": FIT_END_DATE.isoformat(),
                "daily_budget_usd": str(daily_budget),
                "pool_floor_usd": str(_BANKED_API_POOL_FLOOR_USD),
                "pool_balance": pool_balance.to_dict(),
                "pool_ledger_at_start": pool_ledger,
                "card_liability_usd": str(_BANKED_API_CARD_LIABILITY_USD),
                "promptfoo_disable_telemetry": "1",
                "promptfoo_disable_update": "1",
                "mlflow_tracking_uri": mlflow_uri,
                "otel_otlp_endpoint": otel_base,
                "eval_output_path": str(eval_output_path),
                "suite_result": suite_result,
            }
        ),
    )
    _write_json_atomic(schedule_receipt_path, schedule_receipt)
    if suite_result.get("status") != "OK":
        raise RuntimeError(
            "Off-hot-path Promptfoo regression suite failed fail-closed status gate: "
            f"status={suite_result.get('status')!r}"
        )
    return cast(dict[str, object], schedule_receipt)


def summarize_promptfoo_regression_for_journal(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Build the one-line journal status the Promptfoo regression timer prints.

    `run_promptfoo_suite` returns the case counts and telemetry under
    `suite_result["summary"]`. A key missing there is read from the top level of
    `suite_result`, so an older result shape still reports its counts. `stop` says why a funded
    run ended early (a 402, a 429, the ledger) and `pool_ledger` what it reserved and settled;
    both are None for a run that has neither.
    """
    raw_suite = receipt.get("suite_result")
    suite: Mapping[str, Any] = raw_suite if isinstance(raw_suite, Mapping) else {}
    raw_summary = suite.get("summary")
    summary: Mapping[str, Any] = raw_summary if isinstance(raw_summary, Mapping) else {}

    def _pick(key: str) -> Any:
        return summary[key] if key in summary else suite.get(key)

    return {
        "status": receipt.get("status"),
        "passed_cases": _pick("passed_cases"),
        "total_cases": _pick("total_cases"),
        "failed_cases": _pick("failed_cases"),
        "telemetry": _pick("telemetry"),
        "observability": suite.get("observability"),
        "pool_balance": receipt.get("pool_balance"),
        "genai_meter_receipt": suite.get("genai_meter_receipt"),
        "stop": suite.get("stop"),
        "pool_ledger": suite.get("pool_ledger"),
    }


@job(
    name="promptfoo_regression_job",
    description=(
        "Off-hot-path weekday Promptfoo 0.127.0 regression suite job "
        "(PROMPTFOO_DISABLE_TELEMETRY=1, PROMPTFOO_DISABLE_UPDATE=1, FIT <= 2026-10-01, "
        "explicit daily USD budget cap, $25 pool floor, $0 card liability, "
        "MLflow :15000 + OTel :4318 gen_ai.* telemetry, atomic receipt)."
    ),
)
def promptfoo_regression_job() -> None:
    promptfoo_regression_op()


weekday_promptfoo_regression_schedule = ScheduleDefinition(
    name="weekday_promptfoo_regression_schedule",
    job=promptfoo_regression_job,
    cron_schedule="30 17 * * 1-5",
    execution_timezone="America/New_York",
    default_status=DefaultScheduleStatus.STOPPED,
    description=(
        "Weekday 17:30 ET (post-RTH close, outside 18:00-20:30 ET live exclusion window) "
        "off-hot-path Promptfoo regression schedule (FIT <= 2026-10-01, "
        "fail-closed budget & banked-API credential guard, LIVE_EXECUTION_ENABLED=false)."
    ),
)


def _summarize_adr0040_real_order_e2e(manifests_dir: Path) -> dict[str, Any]:
    """Return read-only sanitized summary of ADR-0040 real-order E2E receipt."""
    doc = _read_json_optional(manifests_dir / "adr0040_real_order_placed_e2e_manifest.json")
    if not doc:
        return {"present": False}
    return cast(
        dict[str, Any],
        _sanitize_no_home_leaks(
            {
                "present": True,
                "schema_version": doc.get("schema_version"),
                "generated_at_utc": doc.get("generated_at_utc"),
                "mode": doc.get("mode"),
                "account": doc.get("account"),
                "session": doc.get("session"),
                "target_symbol": doc.get("target_symbol"),
                "verdict": doc.get("verdict"),
                "orders_placed_count": doc.get("orders_placed_count"),
                "unprotected_shares_count": doc.get("unprotected_shares_count"),
                "all_shares_protected": doc.get("all_shares_protected"),
                "paper_only": doc.get("paper_only"),
                "live_execution_enabled": doc.get("live_execution_enabled"),
            }
        ),
    )


def _summarize_persymbol_mtf_playback_quality(manifests_dir: Path) -> dict[str, Any]:
    """Return read-only sanitized summary of pre-wall MTF volume playback quality manifest."""
    doc = _read_json_optional(manifests_dir / "persymbol_mtf_volume_playback_quality_manifest.json")
    if not doc:
        return {"present": False}
    return cast(
        dict[str, Any],
        _sanitize_no_home_leaks(
            {
                "present": True,
                "schema_version": doc.get("schema_version"),
                "generated_at_utc": doc.get("generated_at_utc"),
                "prewall_cutoff_iso": doc.get("prewall_cutoff_iso"),
                "strict_causal_pit": doc.get("strict_causal_pit"),
                "zero_postwall_data": doc.get("zero_postwall_data"),
                "symbol_count": doc.get("symbol_count"),
                "max_observed_bar_close_utc": doc.get("max_observed_bar_close_utc"),
            }
        ),
    )


@asset(group_name="paper_farm")
def conviction_universe_bridge_snapshot() -> dict[str, object]:
    """Read fail-closed conviction_potential_universe.json and project TV watchlist overlay."""
    from tier0_sota.conviction import (
        load_conviction_universe_file,
        to_tv_watchlist_conviction_overlay,
    )

    manifests_dir = _resolve_data_root() / "manifests"
    universe_path = manifests_dir / "conviction_potential_universe.json"
    adr0040_summary = _summarize_adr0040_real_order_e2e(manifests_dir)
    playback_summary = _summarize_persymbol_mtf_playback_quality(manifests_dir)
    if not universe_path.is_file():
        return cast(
            dict[str, object],
            _sanitize_no_home_leaks(
                {
                    "schema_version": "tier0.conviction-universe-bridge-snapshot.v1",
                    "status": "absent",
                    "manifest_path": str(universe_path),
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "unprotected_shares_count": 0,
                    "ranked_count": 0,
                    "adr0040_real_order_e2e": adr0040_summary,
                    "persymbol_mtf_playback_quality": playback_summary,
                }
            ),
        )
    rank = load_conviction_universe_file(universe_path)
    overlay = to_tv_watchlist_conviction_overlay(rank)
    return cast(
        dict[str, object],
        _sanitize_no_home_leaks(
            {
                "schema_version": "tier0.conviction-universe-bridge-snapshot.v1",
                "status": "loaded",
                "manifest_path": str(universe_path),
                "paper_only": rank.paper_only,
                "live_execution_enabled": rank.live_execution_enabled,
                "unprotected_shares_count": rank.unprotected_shares_count,
                "risk_kernel_sha256": rank.risk_kernel_sha256,
                "prewall_cutoff_date": rank.prewall_cutoff_date,
                "ranked_count": rank.ranked_count,
                "tv_watchlist_overlay": overlay,
                "adr0040_real_order_e2e": adr0040_summary,
                "persymbol_mtf_playback_quality": playback_summary,
            }
        ),
    )


@asset(group_name="catalyst_intelligence", deps=[prewall_pit_audit])
def catalyst_schedule_asset() -> dict[str, object]:
    """Materialize unified PIT catalyst schedule, DuckDB store, provenance & FINOS JSON."""
    from tier0_sota.catalyst_feeds import load_unified_catalyst_schedule
    from tier0_sota.catalysts import (
        EFFECTIVE_PREWALL_NS,
        build_catalyst_schedule,
        persist_catalyst_schedule_duckdb,
    )
    from tier0_sota.provenance import (
        export_finos_catalyst_schedule,
        record_catalyst_schedule_provenance,
    )

    data_root = _resolve_data_root()
    manifests_dir = data_root / "manifests"
    pub_dir = data_root / "prewall-lake" / "public-tables"
    has_lake = pub_dir.is_dir() and any(
        (pub_dir / fname).is_file()
        for fname in (
            "sec_filings.parquet",
            "ipo_events.parquet",
            "fda_catalysts.parquet",
            "incentive_calendar.parquet",
            "alfred_macro_vintages.parquet",
        )
    )
    if has_lake:
        schedule = load_unified_catalyst_schedule(
            as_of_ns=EFFECTIVE_PREWALL_NS,
            ipo_events_path=pub_dir / "ipo_events.parquet",
            sec_filings_path=pub_dir / "sec_filings.parquet",
            sec_symbols_path=pub_dir / "sec_symbols.parquet",
            fda_catalysts_path=pub_dir / "fda_catalysts.parquet",
            incentive_calendar_path=pub_dir / "incentive_calendar.parquet",
            alfred_vintages_path=pub_dir / "alfred_macro_vintages.parquet",
            sec_lookback_days=30,
            allow_network=False,
            prewall_enforced=True,
        )
        status = "loaded"
    else:
        schedule = build_catalyst_schedule(
            events=(),
            as_of_ns=EFFECTIVE_PREWALL_NS,
            prewall_enforced=True,
        )
        status = "offline_empty"

    db_path = manifests_dir / "catalyst_schedule.duckdb"
    db_receipt = persist_catalyst_schedule_duckdb(schedule, db_path)
    prov_receipt = record_catalyst_schedule_provenance(
        schedule,
        manifests_dir=manifests_dir,
    )
    finos_path = manifests_dir / "finos_catalyst_schedule.json"
    export_finos_catalyst_schedule(schedule, output_path=finos_path)

    return cast(
        dict[str, object],
        _sanitize_no_home_leaks(
            {
                "schema_version": "tier0.catalyst-schedule-asset.v1",
                "status": status,
                "as_of_ns": schedule.as_of_ns,
                "prewall_enforced": schedule.prewall_enforced,
                "events_count": len(schedule.events),
                "citations_count": len(schedule.citations),
                "category_counts": dict(schedule.category_counts),
                "duckdb_path": db_receipt["db_path"],
                "finos_schedule_path": str(finos_path),
                "provenance_manifest_path": prov_receipt["manifest_path"],
                "schedule_sha256": prov_receipt["schedule_sha256"],
                "risk_kernel_sha256_match": prov_receipt["risk_kernel_sha256_match"],
                "paper_only": True,
                "live_execution_enabled": False,
            }
        ),
    )


defs = Definitions(
    assets=[
        *_COMPOUNDING_ASSET_SELECTION,
        prewall_backtest_suite_run,
        unified_sota_backtest_manifest,
        persymbol_performance_manifest,
        conviction_universe_bridge_snapshot,
        catalyst_schedule_asset,
    ],
    jobs=[
        compounding_reflection_job,
        nonstop_compounding_loop_job,
        frontier_and_parity_job,
        prewall_backtest_launchpad_job,
        pydantic_dbos_edgar_catalyst_job,
        promptfoo_regression_job,
    ],
    schedules=[
        daily_compounding_reflection_schedule,
        daily_frontier_and_parity_schedule,
        weekday_pydantic_dbos_edgar_catalyst_schedule,
        weekday_promptfoo_regression_schedule,
    ],
)
