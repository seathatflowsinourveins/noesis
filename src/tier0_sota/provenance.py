"""Unified backtest run provenance, MLflow dataset/artifact lineage & OSI DuckLake snapshot ledger.

Provides strict Pydantic v2 provenance contracts (`BacktestRunManifestV1`, `ProvenanceBundleV1`),
Nautilus ParquetDataCatalog directory fingerprinting, canonical `manifests/dossiers/` output,
unified `prewall_trial_ledger.jsonl` cumulative K accounting, fail-loud MLflow 3 dataset/artifact
logging (`mlflow.log_input` + `mlflow.log_artifact`), and an OSI `DuckLake` (`MIT`) time-travel
snapshot ledger helper (`AT (VERSION => n)`) with graceful offline DuckDB fallback.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Annotated, Any, ClassVar, Final, Literal

import duckdb
import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback without POSIX fcntl
    fcntl = None  # type: ignore[assignment]

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
EXPECTED_RISK_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)
BACKTEST_RUN_MANIFEST_SCHEMA: Final[str] = "tier0.backtest_run_manifest.v1"
PROVENANCE_BUNDLE_SCHEMA: Final[str] = "tier0.provenance_bundle.v1"
CATALOG_SNAPSHOT_SCHEMA: Final[str] = "tier0.nautilus_catalog_snapshot.v1"
DUCKLAKE_SNAPSHOT_SCHEMA: Final[str] = "tier0.ducklake_snapshot_ledger.v1"
CATALYST_PROVENANCE_SCHEMA: Final[str] = "tier0.catalyst_schedule_provenance.v1"
FINOS_CATALYST_SCHEDULE_SCHEMA: Final[str] = "tier0.finos-catalyst-schedule.v1"
UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA: Final[str] = "tier0.unified-sota-backtest-manifest.v2"
UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA_PATH: Final[Path] = (
    REPO_ROOT / "schemas" / "unified_sota_backtest_manifest.v2.schema.json"
)
PREWALL_FIT_START_UTC_NS: Final[int] = 1_704_067_200_000_000_000
PREWALL_FIT_MAX_UTC_NS: Final[int] = 1_790_899_199_999_999_999
PREWALL_HOLDOUT_START_UTC_NS: Final[int] = 1_790_899_200_000_000_000
PREWALL_WALL_UTC_NS: Final[int] = 1_792_108_799_999_999_999
PREWALL_MAX_DATE: Final[date] = date(2026, 10, 15)
PREWALL_FIT_MAX_DATE: Final[date] = date(2026, 10, 1)
CANONICAL_PREWALL_CUTOFF_ISO: Final[str] = "2026-10-15"
CANONICAL_TUNING_WINDOW_ISO: Final[str] = "2024-01-01..2026-10-01"
CANONICAL_HOLDOUT_WINDOW_ISO: Final[str] = "2026-10-02..2026-10-15"
# P1-10: cumulative study trial ledgers are unbounded in practice (H110 preregisters K >= 1746;
# the repository records K = 3794). Python binds the exact HLZ hurdle for every JSON-safe K;
# the standalone Draft 2020-12 schema binds it exactly for K <= HLZ_EXACT_SCHEMA_MAX_K and
# brackets it monotonically (h(257) <= hurdle <= h(10**9)) beyond that. 10**9 keeps the HLZ tail
# probability far above float64 resolution of `1 - 0.00135 / K`.
MAX_SUPPORTED_CUMULATIVE_TRIALS: Final[int] = 1_000_000_000
# R6 F8: Draft 2020-12 binds the exact HLZ hurdle for every K in [0, HLZ_EXACT_SCHEMA_MAX_K];
# promotion beyond that ceiling fails closed on all four interfaces (truthful non-promoting
# failure receipts stay valid at any supported K).
HLZ_EXACT_SCHEMA_MAX_K: Final[int] = 4096
# P2-1: documented stricter-policy ladders (Draft 2020-12 binds each rung exactly).
GATE1_MIN_L1_FILLS_POLICIES: Final[tuple[int, ...]] = (16, 20, 24, 32, 48, 64)
SPA_ALPHA_POLICIES: Final[tuple[float, ...]] = (0.05, 0.025, 0.02, 0.01, 0.005, 0.001)
# P1-7 / R5 C: usable replay provenance required on every passing (promoted) L1 receipt.
L1_PROMOTED_ENGINE: Final[str] = "hftbacktest"
L1_ENGINE_VERSION_PATTERN: Final[str] = r"^[0-9]+\.[0-9]+(\.[0-9]+)?([.+-][0-9A-Za-z.+-]+)?$"
L1_QUEUE_MODEL_PATTERN: Final[str] = (
    r"^(RiskAdverseQueueModel|LogProbQueueModel|PowerProbQueueModel\(n=[0-9]+(\.[0-9]+)?\))$"
)
L1_LATENCY_MODEL_PATTERN: Final[str] = r"^(IntpOrderLatency|ConstantLatency)\([0-9]+ns/[0-9]+ns\)$"
L1_EXCHANGE_MODELS: Final[tuple[str, ...]] = ("NoPartialFillExchange", "PartialFillExchange")
L1_REPLAY_STAGES: Final[tuple[str, ...]] = ("initial_elapse", "order_submission", "final_elapse")
# Mirror of `tier0_sota.research.GATE1_INELIGIBLE_REASONS` (kept import-free; equality is tested).
GATE1_INELIGIBLE_REASONS_V2: Final[tuple[str, ...]] = (
    "missing_replay_evidence",
    "entry_outside_tape",
    "unknown_exchange_model",
    "no_markout_horizon_requested",
    "invalid_markout_horizon",
    "missing_return_code:initial_elapse",
    "missing_return_code:order_submission",
    "missing_return_code:final_elapse",
    "end_of_data:initial_elapse",
    "end_of_data:final_elapse",
    "engine_error:initial_elapse",
    "engine_error:order_submission",
    "engine_error:final_elapse",
    "missing_replay_clock",
    "requested_endpoint_mismatch",
    "shortened_horizon",
    "invalid_horizon_book",
    "order_receipt_count_mismatch",
    "order_horizon_mismatch",
    "order_exchange_model_mismatch",
    "order_receipt_fill_mismatch",
)
# --- Platform-independent HLZ hurdle (R6) -----------------------------------------------------
# `statistics.NormalDist.inv_cdf` delegates to a C accelerator whose result can differ in the last
# ulp between platforms (compiler FMA contraction, libm `log`), which broke exact equality against
# the frozen Draft 2020-12 per-K hurdle table on Linux CI. The same Wichura AS241 approximation is
# evaluated here in plain Python float arithmetic with a correctly rounded `Decimal.ln` and IEEE
# `sqrt`, so every platform produces bit-identical hurdles.
HLZ_TAIL_ALPHA: Final[float] = 0.00135


def _ln_correctly_rounded(x: float) -> float:
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal(x).ln())


def _upper_tail_inv_cdf(p: float) -> float:
    """AS241 inverse standard-normal CDF for 0.925 <= p < 1 (upper-tail branch only)."""
    q = p - 0.5
    if not (q > 0.425 and p < 1.0):
        raise ValueError(f"HLZ hurdle requires 0.925 < p < 1, got {p!r}")
    r = math.sqrt(-_ln_correctly_rounded(1.0 - p))
    if r <= 5.0:
        r = r - 1.6
        num = (
            (
                (
                    (
                        (
                            (7.7454501427834140764e-4 * r + 2.27238449892691845833e-2) * r
                            + 2.41780725177450611770e-1
                        )
                        * r
                        + 1.27045825245236838258e0
                    )
                    * r
                    + 3.64784832476320460504e0
                )
                * r
                + 5.76949722146069140550e0
            )
            * r
            + 4.63033784615654529590e0
        ) * r + 1.42343711074968357734e0
        den = (
            (
                (
                    (
                        (
                            (1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r
                            + 1.51986665636164571966e-2
                        )
                        * r
                        + 1.48103976427480074590e-1
                    )
                    * r
                    + 6.89767334985100004550e-1
                )
                * r
                + 1.67638483018380384940e0
            )
            * r
            + 2.05319162663775882187e0
        ) * r + 1.0
    else:
        r = r - 5.0
        num = (
            (
                (
                    (
                        (
                            (2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r
                            + 1.24266094738807843860e-3
                        )
                        * r
                        + 2.65321895265761230930e-2
                    )
                    * r
                    + 2.96560571828504891230e-1
                )
                * r
                + 1.78482653991729133580e0
            )
            * r
            + 5.46378491116411436990e0
        ) * r + 6.65790464350110377720e0
        den = (
            (
                (
                    (
                        (
                            (2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r
                            + 1.84631831751005468180e-5
                        )
                        * r
                        + 7.86869131145613259100e-4
                    )
                    * r
                    + 1.48753612908506148525e-2
                )
                * r
                + 1.36929880922735805310e-1
            )
            * r
            + 5.99832206555887937690e-1
        ) * r + 1.0
    return num / den


def hlz_t_hurdle_exact(n_trials_cumulative: int) -> float:
    """Exact, platform-independent HLZ critical value `Phi^-1(1 - 0.00135 / max(1, K))`."""
    return _upper_tail_inv_cdf(1.0 - HLZ_TAIL_ALPHA / max(1, int(n_trials_cumulative)))


_CANONICAL_HLZ_FLOOR_K1: Final[float] = hlz_t_hurdle_exact(1)
_CPCV_8_3_MAX_SPLITS: Final[int] = 56
_CPCV_8_3_MAX_OOS_PATHS: Final[int] = 21
_CPCV_8_3_MIN_TEST_FRAC: Final[float] = 0.25
_CPCV_8_3_MAX_TEST_FRAC: Final[float] = 0.375
_MIN_PINNED_1X_COST_BPS_PER_SIDE: Final[Decimal] = Decimal("4.0")
_RISK_MAX_STOP_LOSS_PCT: Final[Decimal] = Decimal("0.0200")
_RISK_DAILY_DRAWDOWN_BREAKER_PCT: Final[Decimal] = Decimal("0.0150")
_RISK_MIN_EXIT_RATE_RESERVE_FRACTION: Final[Decimal] = Decimal("0.10")
_RISK_MAX_EXIT_RATE_RESERVE_FRACTION: Final[Decimal] = Decimal("1")
CANONICAL_DOSSIERS_DIRNAME: Final[str] = "dossiers"
DEFAULT_TRIAL_LEDGER_FILENAME: Final[str] = "prewall_trial_ledger.jsonl"

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_DECIMAL_STR_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATE_RANGE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})$")
_DEFAULT_ENGINE_PACKAGES: Final[tuple[str, ...]] = (
    "nautilus_trader",
    "hftbacktest",
    "duckdb",
    "polars",
    "skfolio",
)


class EngineVersionsV1(BaseModel):
    """Exact installed versions of core upstream backtest & statistical engines."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nautilus_trader: str
    hftbacktest: str
    duckdb: str
    polars: str
    skfolio: str


class SplitConfigV1(BaseModel):
    """Pre-wall cutoff and skfolio CombinatorialPurgedCV (8/3) split specification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prewall_cutoff: str = "2026-10-15"
    cpcv_n_folds: int = Field(default=8, ge=2)
    cpcv_n_test_folds: int = Field(default=3, ge=1)
    cpcv_oos_paths: int = Field(default=21, ge=1)
    cpcv_min_samples: int = Field(default=48, ge=1)
    tuning_window: str | None = None
    holdout_window: str | None = None
    purge_gap_trading_days: int | None = None


class CatalogDirectoryFingerprintV1(BaseModel):
    """Deterministic inventory fingerprint for a single `nautilus-catalog*` directory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    path: str
    exists: bool
    file_count: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    snapshot_sha256: str


class NautilusCatalogSnapshotManifestV1(BaseModel):
    """Versioned snapshot manifest across all `nautilus-catalog*` directories under data root."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.nautilus_catalog_snapshot.v1"] = CATALOG_SNAPSHOT_SCHEMA
    generated_at_utc: str
    data_root: str
    catalogs: list[CatalogDirectoryFingerprintV1] = Field(default_factory=list)
    aggregate_snapshot_sha256: str


class BacktestRunManifestV1(BaseModel):
    """Unified provenance contract cross-joining MLflow, Optuna, DuckDB/DuckLake, XERJ & JSON."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tier0.backtest_run_manifest.v1"] = BACKTEST_RUN_MANIFEST_SCHEMA
    compounding_run_id: str = Field(default_factory=lambda: str(uuid.uuid4()), min_length=8)
    study_id: str = Field(min_length=1)
    generated_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_commit: str = Field(min_length=1)
    git_dirty: bool
    uv_lock_sha256: str = Field(min_length=1)
    risk_kernel_sha256: str = Field(min_length=64, max_length=64)
    engine_versions: EngineVersionsV1
    prereg_sha256: str | None = None
    dataset_digest: str = Field(min_length=16)
    catalog_snapshot_sha256: str | None = None
    fill_model: str = Field(min_length=1)
    latency_model: str = Field(min_length=1)
    cost_table_sha256: str = Field(min_length=64, max_length=64)
    split_config: SplitConfigV1
    seed: int
    claim_ceiling: str = Field(min_length=1)
    n_trials_cumulative: int = Field(ge=0)
    paper_only: bool = True
    live_execution_enabled: bool = False
    mlflow_run_id: str | None = None
    optuna_study_name: str | None = None
    ducklake_snapshot_version: int | None = None
    xerj_doc_id: str | None = None


class ProvenanceBundleV1(BaseModel):
    """Complete provenance bundle pairing `BacktestRunManifestV1` with catalog & cost context."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tier0.provenance_bundle.v1"] = PROVENANCE_BUNDLE_SCHEMA
    manifest: BacktestRunManifestV1
    catalog_snapshot: NautilusCatalogSnapshotManifestV1 | None = None
    cost_table: dict[str, Any] = Field(default_factory=dict)
    dataset_metadata: dict[str, Any] = Field(default_factory=dict)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", "utf-8")
    os.replace(tmp, path)


def compute_canonical_sha256(obj: Any) -> str:
    """Return canonical deterministic SHA-256 hex digest of any JSON-serializable object."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_cost_table_sha256(cost_table: Mapping[str, Any]) -> str:
    """Return canonical SHA-256 hex digest of a simulation cost/slippage table."""
    return compute_canonical_sha256(dict(cost_table))


CANONICAL_COST_TABLE_4BPS: Final[dict[str, str]] = {
    "cost_1x_bps_per_side": "4.00",
    "cost_2x_bps_per_side": "8.00",
}
CANONICAL_COST_TABLE_TCA: Final[dict[str, str]] = {
    "cost_1x_bps_per_side": "6.87",
    "cost_2x_bps_per_side": "13.74",
}
CANONICAL_COST_TABLE_4BPS_SHA256: Final[str] = compute_cost_table_sha256(CANONICAL_COST_TABLE_4BPS)
CANONICAL_COST_TABLE_TCA_SHA256: Final[str] = compute_cost_table_sha256(CANONICAL_COST_TABLE_TCA)
# Canonical mapping from sealed cost_table_sha256 -> (1x_side, 1x_rt, 2x_side, 2x_rt).
CANONICAL_COST_SCHEDULES_V2: Final[dict[str, tuple[str, str, str, str]]] = {
    CANONICAL_COST_TABLE_4BPS_SHA256: ("4.00", "8.00", "8.00", "16.00"),
    CANONICAL_COST_TABLE_TCA_SHA256: ("6.87", "13.74", "13.74", "27.48"),
}


def compute_dataset_digest(
    *,
    frame: pl.DataFrame | None = None,
    metadata: Mapping[str, Any] | None = None,
    extra_parts: Sequence[str] = (),
) -> str:
    """Compute a deterministic cryptographic SHA-256 digest over dataset content and metadata."""
    hasher = hashlib.sha256()
    if frame is not None:
        schema_desc = [(str(k), str(v)) for k, v in frame.schema.items()]
        hasher.update(
            json.dumps(
                {"height": int(frame.height), "width": int(frame.width), "schema": schema_desc},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        if frame.height > 0:
            try:
                row_hashes = frame.hash_rows(seed=0)
                h_sum = int(row_hashes.sum())
                h_head = [int(x) for x in row_hashes.head(16).to_list()]
                h_tail = [int(x) for x in row_hashes.tail(16).to_list()]
                hasher.update(
                    json.dumps(
                        {"sum": h_sum, "head": h_head, "tail": h_tail},
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
            except Exception:  # noqa: BLE001
                sample = frame.head(32).to_dicts() + frame.tail(32).to_dicts()
                hasher.update(
                    json.dumps(sample, sort_keys=True, separators=(",", ":"), default=str).encode(
                        "utf-8"
                    )
                )
    if metadata:
        hasher.update(
            json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"), default=str).encode(
                "utf-8"
            )
        )
    for part in extra_parts:
        hasher.update(str(part).encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.hexdigest()


def _run_git(repo_root: Path, *args: str) -> str | None:
    git_exe = shutil.which("git")
    if git_exe is None or not (repo_root / ".git").exists():
        return None
    proc = subprocess.run(  # noqa: S603
        [git_exe, "-c", f"safe.directory={repo_root.resolve().as_posix()}", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def detect_git_provenance(repo_root: Path | None = None) -> tuple[str, bool]:
    """Return `(git_commit_sha, git_dirty)` for the active repository checkout."""
    root = repo_root or REPO_ROOT
    commit_out = _run_git(root, "rev-parse", "HEAD")
    commit = commit_out.strip() if commit_out and commit_out.strip() else "unknown"
    status_out = _run_git(root, "status", "--porcelain")
    dirty = bool(status_out and status_out.strip())
    return commit, dirty


def compute_uv_lock_sha256(repo_root: Path | None = None) -> str:
    """Return exact SHA-256 hex digest of `uv.lock`."""
    lock_path = (repo_root or REPO_ROOT) / "uv.lock"
    if not lock_path.is_file():
        return "missing"
    return hashlib.sha256(lock_path.read_bytes()).hexdigest()


def compute_risk_kernel_sha256(repo_root: Path | None = None) -> str:
    """Return exact SHA-256 hex digest of immutable `src/tier0_sota/risk.py`."""
    risk_path = (repo_root or REPO_ROOT) / "src" / "tier0_sota" / "risk.py"
    if not risk_path.is_file():
        return EXPECTED_RISK_SHA256
    return hashlib.sha256(risk_path.read_bytes()).hexdigest()


def _installed_version(dist_name: str) -> str:
    try:
        return pkg_version(dist_name)
    except PackageNotFoundError:
        return "not-installed"


def collect_engine_versions() -> EngineVersionsV1:
    """Collect installed package versions for core quantitative upstream engines."""
    versions = {pkg: _installed_version(pkg) for pkg in _DEFAULT_ENGINE_PACKAGES}
    return EngineVersionsV1(**versions)


def _fingerprint_directory(dir_path: Path) -> CatalogDirectoryFingerprintV1:
    if not dir_path.is_dir():
        empty_sha = hashlib.sha256(f"missing:{dir_path.name}".encode()).hexdigest()
        return CatalogDirectoryFingerprintV1(
            name=dir_path.name,
            path=str(dir_path),
            exists=False,
            file_count=0,
            total_bytes=0,
            snapshot_sha256=empty_sha,
        )
    entries: list[tuple[str, int, int]] = []
    total_bytes = 0
    stack = [str(dir_path)]
    root_str = str(dir_path)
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
                            st = entry.stat(follow_symlinks=False)
                            rel = os.path.relpath(entry.path, root_str).replace("\\", "/")
                            entries.append((rel, int(st.st_size), int(st.st_mtime_ns)))
                            total_bytes += int(st.st_size)
                    except OSError:
                        continue
        except OSError:
            continue
    entries.sort(key=lambda item: item[0])
    hasher = hashlib.sha256()
    hasher.update(dir_path.name.encode("utf-8"))
    for rel, size_b, mtime_ns in entries:
        hasher.update(f"\n{rel}|{size_b}|{mtime_ns}".encode())
    return CatalogDirectoryFingerprintV1(
        name=dir_path.name,
        path=str(dir_path),
        exists=True,
        file_count=len(entries),
        total_bytes=total_bytes,
        snapshot_sha256=hasher.hexdigest(),
    )


def snapshot_nautilus_catalog_manifest(
    data_root: Path,
    *,
    write_path: Path | None = None,
) -> NautilusCatalogSnapshotManifestV1:
    """Fingerprint all `nautilus-catalog*` directories under `data_root`."""
    catalog_dirs = (
        sorted(p for p in data_root.glob("nautilus-catalog*") if p.is_dir() and not p.is_symlink())
        if data_root.is_dir()
        else []
    )
    catalogs = [_fingerprint_directory(cdir) for cdir in catalog_dirs]
    agg_hasher = hashlib.sha256()
    for cat in catalogs:
        agg_hasher.update(f"{cat.name}:{cat.snapshot_sha256}\n".encode())
    if not catalogs:
        agg_hasher.update(b"no-nautilus-catalogs")
    manifest = NautilusCatalogSnapshotManifestV1(
        generated_at_utc=datetime.now(UTC).isoformat(),
        data_root=str(data_root),
        catalogs=catalogs,
        aggregate_snapshot_sha256=agg_hasher.hexdigest(),
    )
    if write_path is not None:
        _write_json_atomic(write_path, manifest.model_dump(mode="json"))
    return manifest


def build_provenance_bundle(
    *,
    study_id: str,
    fill_model: str,
    latency_model: str,
    cost_table: Mapping[str, Any],
    seed: int = 0,
    claim_ceiling: str = "PREWALL_FALSIFICATION_PAPER_ONLY",
    n_trials_cumulative: int = 0,
    prereg_sha256: str | None = None,
    dataset_frame: pl.DataFrame | None = None,
    dataset_metadata: Mapping[str, Any] | None = None,
    dataset_digest: str | None = None,
    data_root: Path | None = None,
    catalog_dir: Path | None = None,
    split_config: SplitConfigV1 | None = None,
    compounding_run_id: str | None = None,
    optuna_study_name: str | None = None,
    mlflow_run_id: str | None = None,
    xerj_doc_id: str | None = None,
    repo_root: Path | None = None,
) -> ProvenanceBundleV1:
    """Build a validated `ProvenanceBundleV1` (`BacktestRunManifestV1` + catalog & cost context)."""
    git_commit, git_dirty = detect_git_provenance(repo_root)
    uv_lock_sha = compute_uv_lock_sha256(repo_root)
    risk_sha = compute_risk_kernel_sha256(repo_root)
    engine_versions = collect_engine_versions()
    cost_dict = dict(cost_table)
    cost_sha = compute_cost_table_sha256(cost_dict)
    meta_dict = dict(dataset_metadata or {})
    resolved_digest = dataset_digest or compute_dataset_digest(
        frame=dataset_frame,
        metadata=meta_dict,
        extra_parts=(study_id,),
    )

    catalog_snapshot: NautilusCatalogSnapshotManifestV1 | None = None
    catalog_sha: str | None = None
    if catalog_dir is not None and catalog_dir.is_dir():
        fp = _fingerprint_directory(catalog_dir)
        catalog_snapshot = NautilusCatalogSnapshotManifestV1(
            generated_at_utc=datetime.now(UTC).isoformat(),
            data_root=str(catalog_dir.parent),
            catalogs=[fp],
            aggregate_snapshot_sha256=fp.snapshot_sha256,
        )
        catalog_sha = fp.snapshot_sha256
    elif data_root is not None and data_root.is_dir():
        catalog_snapshot = snapshot_nautilus_catalog_manifest(data_root)
        catalog_sha = catalog_snapshot.aggregate_snapshot_sha256

    manifest = BacktestRunManifestV1(
        compounding_run_id=compounding_run_id or str(uuid.uuid4()),
        study_id=study_id,
        generated_at_utc=datetime.now(UTC).isoformat(),
        git_commit=git_commit,
        git_dirty=git_dirty,
        uv_lock_sha256=uv_lock_sha,
        risk_kernel_sha256=risk_sha,
        engine_versions=engine_versions,
        prereg_sha256=prereg_sha256,
        dataset_digest=resolved_digest,
        catalog_snapshot_sha256=catalog_sha,
        fill_model=fill_model,
        latency_model=latency_model,
        cost_table_sha256=cost_sha,
        split_config=split_config or SplitConfigV1(),
        seed=int(seed),
        claim_ceiling=claim_ceiling,
        n_trials_cumulative=max(0, int(n_trials_cumulative)),
        paper_only=True,
        live_execution_enabled=False,
        mlflow_run_id=mlflow_run_id,
        optuna_study_name=optuna_study_name,
        xerj_doc_id=xerj_doc_id,
    )
    return ProvenanceBundleV1(
        manifest=manifest,
        catalog_snapshot=catalog_snapshot,
        cost_table=cost_dict,
        dataset_metadata=meta_dict,
    )


def read_trial_ledger_cumulative_k(ledger_path: Path, floor_k: int = 0) -> int:
    """Read cumulative counted K from `prewall_trial_ledger.jsonl` without undercounting."""
    if not ledger_path.is_file():
        return max(0, int(floor_k))
    k_freeze = 0
    k_counted_sum = 0
    k_post_freeze = 0
    k_max_after = 0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        txt = line.strip()
        if not txt:
            continue
        try:
            rec = json.loads(txt)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("K_counted_at_freeze") is not None:
            k_freeze = max(k_freeze, int(rec["K_counted_at_freeze"]))
        if rec.get("cumulative_K_after") is not None:
            k_max_after = max(k_max_after, int(rec["cumulative_K_after"]))
        if rec.get("counted_in_K") is True:
            ev = int(rec.get("trials_evaluated") or rec.get("n_trials_added") or 0)
            k_counted_sum += ev
            if rec.get("is_trial") is True:
                k_post_freeze += ev
    return max(int(floor_k), k_counted_sum, k_freeze + k_post_freeze, k_max_after)


def append_trial_ledger_entry(
    ledger_path: Path,
    *,
    study_id: str,
    trials_evaluated: int,
    prior_k: int,
    compounding_run_id: str,
    hypothesis_id: str | None = None,
    objective_kind: str = "RETURN",
    registered_hypothesis: bool = True,
    prereg_path: Path | None = None,
    prereg_sha256: str | None = None,
    headline_arm: str | None = None,
    mlflow_run_id: str | None = None,
    verdict: Mapping[str, Any] | str | None = None,
    prewall_cutoff_iso: str = "2026-10-15",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Append an audited cumulative-K trial record to `prewall_trial_ledger.jsonl`."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    added = max(0, int(trials_evaluated))
    prior_int = max(0, int(prior_k))
    overall_verdict: str | None
    per_leg: dict[str, Any] | None = None
    if isinstance(verdict, Mapping):
        overall_verdict = str(verdict.get("overall_verdict", "DISCARD"))
        per_leg = {
            "LONG": verdict.get("long_verdict"),
            "SHORT": verdict.get("short_verdict"),
            "COMBINED": verdict.get("combined_verdict"),
        }
    elif isinstance(verdict, str):
        overall_verdict = verdict
    else:
        overall_verdict = None

    with ledger_path.open("a+", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            current_k = read_trial_ledger_cumulative_k(ledger_path, floor_k=prior_int)
            effective_prior = max(prior_int, current_k)
            record: dict[str, Any] = {
                "row_type": "TRIAL",
                "study_id": study_id,
                "hypothesis_id": hypothesis_id,
                "compounding_run_id": compounding_run_id,
                "is_trial": True,
                "counted_in_K": True,
                "registered_hypothesis": bool(registered_hypothesis),
                "objective_kind": objective_kind,
                "trials_evaluated": added,
                "prior_cumulative_K": effective_prior,
                "cumulative_K_after": effective_prior + added,
                "headline_arm": headline_arm,
                "prereg_path": str(prereg_path) if prereg_path is not None else None,
                "prereg_sha256": prereg_sha256,
                "risk_kernel_sha256": compute_risk_kernel_sha256(),
                "prewall_cutoff_iso": prewall_cutoff_iso,
                "mlflow_run_id": mlflow_run_id,
                "verdict": overall_verdict,
                "per_leg_verdict": per_leg,
                "recorded_at_utc": datetime.now(UTC).isoformat(),
            }
            if extra:
                for k, v in extra.items():
                    record.setdefault(str(k), v)
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return {"appended": True, "ledger_path": str(ledger_path), "record": record}


def canonical_dossier_path(manifests_dir: Path, study_slug: str) -> Path:
    """Return canonical `<manifests_dir>/dossiers/<study_slug>_prewall_dossier.json` path."""
    slug = re.sub(r"[^a-z0-9_]+", "_", study_slug.strip().lower()).strip("_")
    if not slug:
        raise ValueError("study_slug must be a non-empty alphanumeric identifier")
    return manifests_dir / CANONICAL_DOSSIERS_DIRNAME / f"{slug}_prewall_dossier.json"


def write_canonical_dossier(
    dossier: Mapping[str, Any],
    *,
    manifests_dir: Path,
    study_slug: str,
    legacy_path: Path | None = None,
) -> dict[str, str]:
    """Write dossier atomically to canonical `manifests/dossiers/` and backward-compatible copy."""
    canon_path = canonical_dossier_path(manifests_dir, study_slug)
    _write_json_atomic(canon_path, dossier)
    written: dict[str, str] = {"canonical_path": str(canon_path)}
    if legacy_path is not None and legacy_path.resolve() != canon_path.resolve():
        _write_json_atomic(legacy_path, dossier)
        written["legacy_path"] = str(legacy_path)
    return written


def _frame_to_bounded_pandas(frame: pl.DataFrame, max_rows: int = 2000) -> Any:
    if frame.height > max_rows:
        half = max_rows // 2
        bounded = pl.concat([frame.head(half), frame.tail(max_rows - half)])
        return bounded.to_pandas()
    return frame.to_pandas()


def log_mlflow_run_provenance(
    bundle: ProvenanceBundleV1,
    *,
    dataset_frame: pl.DataFrame | None = None,
    dataset_name: str | None = None,
    dataset_context: str = "prewall_backtest",
    dossier: Mapping[str, Any] | None = None,
    prereg: Mapping[str, Any] | None = None,
    prereg_path: Path | None = None,
    cost_table: Mapping[str, Any] | None = None,
    trades_df: pl.DataFrame | None = None,
    equity_curve_df: pl.DataFrame | None = None,
    extra_artifacts: Sequence[tuple[Path, str]] = (),
) -> dict[str, Any]:
    """Log dataset lineage (`mlflow.log_input`) and provenance artifacts on the active MLflow run.

    Intentionally does NOT swallow `OSError` around `mlflow.log_artifact`: artifact logging
    failures propagate loudly whenever MLflow tracking is active.
    """
    import mlflow
    from mlflow.data import pandas_dataset

    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError(
            "log_mlflow_run_provenance requires an active MLflow run "
            "(use `with mlflow.start_run()`)"
        )

    m = bundle.manifest
    mlflow.set_tags(
        {
            "provenance_schema_version": m.schema_version,
            "compounding_run_id": m.compounding_run_id,
            "study_id": m.study_id,
            "git_commit": m.git_commit,
            "git_dirty": str(m.git_dirty).lower(),
            "uv_lock_sha256": m.uv_lock_sha256,
            "risk_kernel_sha256": m.risk_kernel_sha256,
            "dataset_digest": m.dataset_digest,
            "catalog_snapshot_sha256": m.catalog_snapshot_sha256 or "none",
            "cost_table_sha256": m.cost_table_sha256,
            "fill_model": m.fill_model,
            "latency_model": m.latency_model,
            "claim_ceiling": m.claim_ceiling,
            "paper_only": str(m.paper_only).lower(),
            "live_execution_enabled": str(m.live_execution_enabled).lower(),
        }
    )
    mlflow.log_params(
        {
            "provenance_seed": int(m.seed),
            "provenance_n_trials_cumulative": int(m.n_trials_cumulative),
            "provenance_prewall_cutoff": m.split_config.prewall_cutoff,
            "provenance_cpcv_config": (
                f"{m.split_config.cpcv_n_folds}/{m.split_config.cpcv_n_test_folds}"
            ),
            "provenance_nautilus_version": m.engine_versions.nautilus_trader,
            "provenance_hftbacktest_version": m.engine_versions.hftbacktest,
            "provenance_duckdb_version": m.engine_versions.duckdb,
            "provenance_polars_version": m.engine_versions.polars,
            "provenance_skfolio_version": m.engine_versions.skfolio,
        }
    )

    resolved_dataset_name = dataset_name or f"{m.study_id}_prewall_dataset"
    if dataset_frame is not None and dataset_frame.height > 0:
        pd_df = _frame_to_bounded_pandas(dataset_frame)
    else:
        pd_df = pl.DataFrame(
            [
                {
                    "study_id": m.study_id,
                    "compounding_run_id": m.compounding_run_id,
                    "dataset_digest": m.dataset_digest,
                    "prewall_cutoff": m.split_config.prewall_cutoff,
                    "n_trials_cumulative": int(m.n_trials_cumulative),
                }
            ]
        ).to_pandas()

    mlflow_ds = pandas_dataset.from_pandas(
        pd_df,
        name=resolved_dataset_name,
        digest=m.dataset_digest[:16],
    )
    mlflow.log_input(mlflow_ds, context=dataset_context)

    artifacts_logged: list[str] = []
    with tempfile.TemporaryDirectory(prefix="tier0-mlflow-prov-") as tmp_dir:
        tmp_root = Path(tmp_dir)

        manifest_file = tmp_root / "backtest_run_manifest.json"
        _write_json_atomic(manifest_file, bundle.model_dump(mode="json"))
        mlflow.log_artifact(str(manifest_file), artifact_path="provenance")
        artifacts_logged.append("provenance/backtest_run_manifest.json")

        resolved_cost = dict(cost_table) if cost_table is not None else dict(bundle.cost_table)
        cost_file = tmp_root / "cost_table.json"
        _write_json_atomic(cost_file, resolved_cost)
        mlflow.log_artifact(str(cost_file), artifact_path="provenance")
        artifacts_logged.append("provenance/cost_table.json")

        if dossier is not None:
            dossier_file = tmp_root / "dossier.json"
            _write_json_atomic(dossier_file, dossier)
            mlflow.log_artifact(str(dossier_file), artifact_path="provenance")
            artifacts_logged.append("provenance/dossier.json")

        if prereg is not None:
            prereg_file = tmp_root / "prereg.json"
            _write_json_atomic(prereg_file, prereg)
            mlflow.log_artifact(str(prereg_file), artifact_path="provenance")
            artifacts_logged.append("provenance/prereg.json")
        elif prereg_path is not None and prereg_path.is_file():
            mlflow.log_artifact(str(prereg_path), artifact_path="provenance")
            artifacts_logged.append(f"provenance/{prereg_path.name}")

        if trades_df is not None:
            trades_file = tmp_root / "trades.parquet"
            trades_df.write_parquet(trades_file)
            mlflow.log_artifact(str(trades_file), artifact_path="provenance")
            artifacts_logged.append("provenance/trades.parquet")

        if equity_curve_df is not None:
            eq_file = tmp_root / "equity_curve.parquet"
            equity_curve_df.write_parquet(eq_file)
            mlflow.log_artifact(str(eq_file), artifact_path="provenance")
            artifacts_logged.append("provenance/equity_curve.parquet")

    for art_path, art_subdir in extra_artifacts:
        if art_path.is_file():
            mlflow.log_artifact(str(art_path), artifact_path=art_subdir)
            rel_art = f"{art_subdir}/{art_path.name}" if art_subdir else art_path.name
            artifacts_logged.append(rel_art)

    return {
        "logged": True,
        "run_id": str(active_run.info.run_id),
        "compounding_run_id": m.compounding_run_id,
        "dataset_input_logged": True,
        "dataset_name": resolved_dataset_name,
        "dataset_digest": m.dataset_digest,
        "artifacts_logged": artifacts_logged,
    }


def _validate_sql_identifier(name: str) -> str:
    if not _SQL_IDENT_RE.fullmatch(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


class DuckLakeSnapshotLedger:
    """OSI DuckLake (`MIT`) time-travel provenance ledger with graceful offline DuckDB fallback.

    Uses `INSTALL ducklake; LOAD ducklake;` and native `AT (VERSION => n)` time-travel snapshots
    when the DuckDB `ducklake` extension is cached or installable, and degrades cleanly to a
    versioned local DuckDB table when offline without the extension.
    """

    _FALLBACK_LOCKS_GUARD: ClassVar[threading.Lock] = threading.Lock()
    _FALLBACK_LOCKS: ClassVar[dict[Path, threading.Lock]] = {}

    @classmethod
    def _get_fallback_thread_lock(cls, catalog_dir: Path) -> threading.Lock:
        resolved = catalog_dir.resolve()
        with cls._FALLBACK_LOCKS_GUARD:
            lock = cls._FALLBACK_LOCKS.get(resolved)
            if lock is None:
                lock = threading.Lock()
                cls._FALLBACK_LOCKS[resolved] = lock
            return lock

    @contextlib.contextmanager
    def _serialize_fallback_commit(self) -> Any:
        """Serialize in-process threads & multi-process fallback DuckDB snapshot commits."""
        lock_file = self.catalog_dir / ".snapshot_ledger_fallback.lock"
        tlock = self._get_fallback_thread_lock(self.catalog_dir)
        with tlock:
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            with lock_file.open("a+", encoding="utf-8") as fh:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def __init__(
        self,
        catalog_dir: Path,
        *,
        alias: str = "tier0_dl",
        allow_install: bool = True,
        force_fallback: bool = False,
    ) -> None:
        self.catalog_dir = Path(catalog_dir)
        self.alias = _validate_sql_identifier(alias)
        self.allow_install = bool(allow_install)
        self.force_fallback = bool(force_fallback)
        self.metadata_path = self.catalog_dir / "provenance.ducklake"
        self.data_path = self.catalog_dir / "data"
        self.fallback_db_path = self.catalog_dir / "provenance_fallback.duckdb"
        self.backend: Literal["ducklake", "duckdb_fallback"] = "duckdb_fallback"
        self.ducklake_available: bool = False
        self.ducklake_format_version: str | None = None
        self.fallback_reason: str | None = None

    def _open_connection(self) -> duckdb.DuckDBPyConnection:
        self.catalog_dir.mkdir(parents=True, exist_ok=True)
        self.data_path.mkdir(parents=True, exist_ok=True)

        if not self.force_fallback:
            con = duckdb.connect(":memory:")
            try:
                try:
                    con.execute("LOAD ducklake")
                except duckdb.Error:
                    if not self.allow_install:
                        raise
                    con.execute("INSTALL ducklake")
                    con.execute("LOAD ducklake")
                meta_sql = self.metadata_path.as_posix().replace("'", "''")
                data_sql = self.data_path.as_posix().replace("'", "''")
                con.execute(
                    f"ATTACH 'ducklake:{meta_sql}' AS {self.alias} (DATA_PATH '{data_sql}')"
                )
                self.backend = "ducklake"
                self.ducklake_available = True
                self.fallback_reason = None
                try:
                    ver_row = con.execute(
                        "SELECT value FROM ducklake_options(?) WHERE option_name = 'version'",
                        [self.alias],
                    ).fetchone()
                    self.ducklake_format_version = (
                        str(ver_row[0]) if ver_row and ver_row[0] is not None else None
                    )
                except duckdb.Error:
                    self.ducklake_format_version = None
                return con
            except duckdb.Error as exc:
                con.close()
                self.backend = "duckdb_fallback"
                self.ducklake_available = False
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
        else:
            self.backend = "duckdb_fallback"
            self.ducklake_available = False
            self.fallback_reason = "force_fallback"

        return duckdb.connect(str(self.fallback_db_path))

    @staticmethod
    def _ensure_fallback_version_table(con: duckdb.DuckDBPyConnection) -> None:
        con.execute(
            "CREATE TABLE IF NOT EXISTS snapshot_ledger_versions ("
            "snapshot_id BIGINT PRIMARY KEY, "
            "snapshot_time_utc VARCHAR, "
            "compounding_run_id VARCHAR)"
        )
        # Migrate legacy tables created without a PRIMARY KEY so duplicate snapshot_id is blocked.
        con.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_snapshot_ledger_versions_snapshot_id "
            "ON snapshot_ledger_versions (snapshot_id)"
        )

    def _ensure_table(self, con: duckdb.DuckDBPyConnection, table_name: str) -> str:
        ident = _validate_sql_identifier(table_name)
        if self.backend == "ducklake":
            qualified = f"{self.alias}.{ident}"
            con.execute(
                f"CREATE TABLE IF NOT EXISTS {qualified} ("
                "compounding_run_id VARCHAR, "
                "study_id VARCHAR, "
                "generated_at_utc VARCHAR, "
                "git_commit VARCHAR, "
                "dataset_digest VARCHAR, "
                "cost_table_sha256 VARCHAR, "
                "n_trials_cumulative BIGINT, "
                "claim_ceiling VARCHAR, "
                "manifest_json VARCHAR)"
            )
            return qualified
        self._ensure_fallback_version_table(con)
        con.execute(
            f"CREATE TABLE IF NOT EXISTS {ident} ("
            "snapshot_version BIGINT, "
            "compounding_run_id VARCHAR, "
            "study_id VARCHAR, "
            "generated_at_utc VARCHAR, "
            "git_commit VARCHAR, "
            "dataset_digest VARCHAR, "
            "cost_table_sha256 VARCHAR, "
            "n_trials_cumulative BIGINT, "
            "claim_ceiling VARCHAR, "
            "manifest_json VARCHAR)"
        )
        return ident

    def record_snapshot(
        self,
        manifest: BacktestRunManifestV1,
        *,
        table_name: str = "backtest_run_ledger",
        extra_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a `BacktestRunManifestV1` snapshot row and return versioned receipt."""
        # Always serialize backend detection through commit on this local catalog directory.
        with self._serialize_fallback_commit():
            return self._record_snapshot_unlocked(
                manifest, table_name=table_name, extra_payload=extra_payload
            )

    def _record_snapshot_unlocked(
        self,
        manifest: BacktestRunManifestV1,
        *,
        table_name: str,
        extra_payload: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        con = self._open_connection()
        try:
            qualified = self._ensure_table(con, table_name)
            payload_doc = manifest.model_dump(mode="json")
            if extra_payload:
                payload_doc["extra"] = dict(extra_payload)
            payload_json = json.dumps(payload_doc, sort_keys=True, default=str)

            if self.backend == "ducklake":
                con.execute(
                    f"INSERT INTO {qualified} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",  # noqa: S608
                    [
                        manifest.compounding_run_id,
                        manifest.study_id,
                        manifest.generated_at_utc,
                        manifest.git_commit,
                        manifest.dataset_digest,
                        manifest.cost_table_sha256,
                        int(manifest.n_trials_cumulative),
                        manifest.claim_ceiling,
                        payload_json,
                    ],
                )
                row = con.execute(
                    "SELECT max(snapshot_id) FROM ducklake_snapshots(?)",
                    [self.alias],
                ).fetchone()
                version = int(row[0]) if row and row[0] is not None else 0
            else:
                now_iso = datetime.now(UTC).isoformat()
                con.execute("BEGIN TRANSACTION")
                try:
                    prev_row = con.execute(
                        "SELECT coalesce(max(snapshot_id), 0) FROM snapshot_ledger_versions"
                    ).fetchone()
                    version = (int(prev_row[0]) if prev_row and prev_row[0] is not None else 0) + 1
                    con.execute(
                        "INSERT INTO snapshot_ledger_versions VALUES (?, ?, ?)",
                        [version, now_iso, manifest.compounding_run_id],
                    )
                    con.execute(
                        f"INSERT INTO {qualified} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",  # noqa: S608
                        [
                            version,
                            manifest.compounding_run_id,
                            manifest.study_id,
                            manifest.generated_at_utc,
                            manifest.git_commit,
                            manifest.dataset_digest,
                            manifest.cost_table_sha256,
                            int(manifest.n_trials_cumulative),
                            manifest.claim_ceiling,
                            payload_json,
                        ],
                    )
                    con.execute("COMMIT")
                except Exception:
                    con.execute("ROLLBACK")
                    raise
            return {
                "schema_version": DUCKLAKE_SNAPSHOT_SCHEMA,
                "backend": self.backend,
                "ducklake_available": self.ducklake_available,
                "ducklake_format_version": self.ducklake_format_version,
                "fallback_reason": self.fallback_reason,
                "snapshot_version": version,
                "compounding_run_id": manifest.compounding_run_id,
                "study_id": manifest.study_id,
                "table_name": table_name,
                "catalog_dir": str(self.catalog_dir),
            }
        finally:
            con.close()

    def query_at_version(
        self,
        version: int,
        *,
        table_name: str = "backtest_run_ledger",
    ) -> list[dict[str, Any]]:
        """Query ledger rows as of exact snapshot `version` via DuckLake `AT (VERSION => n)`."""
        ver_int = int(version)
        if ver_int < 0:
            raise ValueError(f"Snapshot version must be >= 0, got {ver_int}")
        con = self._open_connection()
        try:
            qualified = self._ensure_table(con, table_name)
            if self.backend == "ducklake":
                cursor = con.execute(
                    f"SELECT compounding_run_id, study_id, generated_at_utc, git_commit, "  # noqa: S608
                    f"dataset_digest, cost_table_sha256, n_trials_cumulative, claim_ceiling, "
                    f"manifest_json FROM {qualified} AT (VERSION => {ver_int}) "
                    "ORDER BY generated_at_utc, compounding_run_id"
                )
            else:
                cursor = con.execute(
                    f"SELECT compounding_run_id, study_id, generated_at_utc, git_commit, "  # noqa: S608
                    f"dataset_digest, cost_table_sha256, n_trials_cumulative, claim_ceiling, "
                    f"manifest_json FROM {qualified} WHERE snapshot_version <= ? "
                    "ORDER BY snapshot_version, compounding_run_id",
                    [ver_int],
                )
            cols = [str(d[0]) for d in (cursor.description or ())]
            return [dict(zip(cols, r, strict=True)) for r in cursor.fetchall()]
        finally:
            con.close()

    _ALERT_RANK_COLUMNS = (
        "snapshot_batch_id, generated_at_utc, mode, symbol, watched_alert_identity, "
        "watched_seq, scan_id, feed, pool, stage, case_id, side, grand_rank_score, "
        "open_alert_mtm_bps, row_json"
    )

    @staticmethod
    def _project_alert_rank_row(row: Mapping[str, Any]) -> dict[str, Any]:
        """Use today's manifest fields on both sides of the history boundary."""
        from tier0_sota.live.after_alert_manifest import AfterAlertLiveRankRowV1

        return {
            key: value for key, value in row.items() if key in AfterAlertLiveRankRowV1.model_fields
        }

    def _ensure_alert_live_rank_table(self, con: duckdb.DuckDBPyConnection, table_name: str) -> str:
        ident = _validate_sql_identifier(table_name)
        if self.backend == "ducklake":
            qualified = f"{self.alias}.{ident}"
            con.execute(
                f"CREATE TABLE IF NOT EXISTS {qualified} ("
                "snapshot_batch_id VARCHAR, "
                "generated_at_utc VARCHAR, "
                "mode VARCHAR, "
                "symbol VARCHAR, "
                "watched_alert_identity VARCHAR, "
                "watched_seq BIGINT, "
                "scan_id VARCHAR, "
                "feed VARCHAR, "
                "pool VARCHAR, "
                "stage VARCHAR, "
                "case_id VARCHAR, "
                "side VARCHAR, "
                "grand_rank_score DOUBLE, "
                "open_alert_mtm_bps VARCHAR, "
                "row_json VARCHAR)"
            )
            return qualified
        self._ensure_fallback_version_table(con)
        con.execute(
            f"CREATE TABLE IF NOT EXISTS {ident} ("
            "snapshot_version BIGINT, "
            "snapshot_batch_id VARCHAR, "
            "generated_at_utc VARCHAR, "
            "mode VARCHAR, "
            "symbol VARCHAR, "
            "watched_alert_identity VARCHAR, "
            "watched_seq BIGINT, "
            "scan_id VARCHAR, "
            "feed VARCHAR, "
            "pool VARCHAR, "
            "stage VARCHAR, "
            "case_id VARCHAR, "
            "side VARCHAR, "
            "grand_rank_score DOUBLE, "
            "open_alert_mtm_bps VARCHAR, "
            "row_json VARCHAR)"
        )
        return ident

    def record_alert_live_rank_snapshot(
        self,
        *,
        snapshot_batch_id: str,
        generated_at_utc: str,
        mode: str,
        rows: Sequence[Mapping[str, Any]],
        table_name: str = "after_alert_live_rank_snapshots",
    ) -> dict[str, Any]:
        """Atomically commit alert/outcome/live-rank rows as one ACID DuckLake 1.1 snapshot."""
        rows = [self._project_alert_rank_row(row) for row in rows]
        # Always serialize backend detection through commit on this local catalog directory.
        with self._serialize_fallback_commit():
            return self._record_alert_live_rank_snapshot_unlocked(
                snapshot_batch_id=snapshot_batch_id,
                generated_at_utc=generated_at_utc,
                mode=mode,
                rows=rows,
                table_name=table_name,
            )

    def _record_alert_live_rank_snapshot_unlocked(
        self,
        *,
        snapshot_batch_id: str,
        generated_at_utc: str,
        mode: str,
        rows: Sequence[Mapping[str, Any]],
        table_name: str,
    ) -> dict[str, Any]:
        con = self._open_connection()
        try:
            qualified = self._ensure_alert_live_rank_table(con, table_name)
            if self.backend == "ducklake":
                batches_qualified = f"{qualified}_batches"
                con.execute(
                    f"CREATE TABLE IF NOT EXISTS {batches_qualified} ("  # noqa: S608
                    "snapshot_batch_id VARCHAR, "
                    "generated_at_utc VARCHAR, "
                    "mode VARCHAR, "
                    "row_count BIGINT)"
                )
                con.execute("BEGIN TRANSACTION")
                try:
                    # Persist batch metadata inside the same DuckLake transaction so even empty
                    # commits atomically advance snapshot_id monotonically (never reusing prior ID).
                    con.execute(
                        f"INSERT INTO {batches_qualified} VALUES (?, ?, ?, ?)",  # noqa: S608
                        [snapshot_batch_id, generated_at_utc, mode, len(rows)],
                    )
                    for row in rows:
                        con.execute(
                            f"INSERT INTO {qualified} ({self._ALERT_RANK_COLUMNS}) "  # noqa: S608
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [
                                snapshot_batch_id,
                                generated_at_utc,
                                mode,
                                str(row.get("symbol") or ""),
                                row.get("watched_alert_identity"),
                                row.get("watched_seq"),
                                row.get("scan_id"),
                                row.get("feed"),
                                row.get("pool"),
                                row.get("stage"),
                                row.get("case_id"),
                                str(row.get("side") or "LONG"),
                                (
                                    float(row["grand_rank_score"])
                                    if row.get("grand_rank_score") is not None
                                    else None
                                ),
                                (
                                    str(row["open_alert_mtm_bps"])
                                    if row.get("open_alert_mtm_bps") is not None
                                    else None
                                ),
                                json.dumps(dict(row), sort_keys=True, default=str),
                            ],
                        )
                    con.execute("COMMIT")
                except Exception:
                    con.execute("ROLLBACK")
                    raise
                ver_row = con.execute(
                    "SELECT * FROM ducklake_last_committed_snapshot(?)",
                    [self.alias],
                ).fetchone()
                if not ver_row or ver_row[0] is None:
                    raise RuntimeError("DuckLake attachment did not report a committed snapshot_id")
                version = int(ver_row[0])
            else:
                con.execute("BEGIN TRANSACTION")
                try:
                    prev_row = con.execute(
                        "SELECT coalesce(max(snapshot_id), 0) FROM snapshot_ledger_versions"
                    ).fetchone()
                    version = (int(prev_row[0]) if prev_row and prev_row[0] is not None else 0) + 1
                    con.execute(
                        "INSERT INTO snapshot_ledger_versions VALUES (?, ?, ?)",
                        [version, generated_at_utc, snapshot_batch_id],
                    )
                    for row in rows:
                        con.execute(
                            f"INSERT INTO {qualified} "  # noqa: S608
                            f"(snapshot_version, {self._ALERT_RANK_COLUMNS}) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [
                                version,
                                snapshot_batch_id,
                                generated_at_utc,
                                mode,
                                str(row.get("symbol") or ""),
                                row.get("watched_alert_identity"),
                                row.get("watched_seq"),
                                row.get("scan_id"),
                                row.get("feed"),
                                row.get("pool"),
                                row.get("stage"),
                                row.get("case_id"),
                                str(row.get("side") or "LONG"),
                                (
                                    float(row["grand_rank_score"])
                                    if row.get("grand_rank_score") is not None
                                    else None
                                ),
                                (
                                    str(row["open_alert_mtm_bps"])
                                    if row.get("open_alert_mtm_bps") is not None
                                    else None
                                ),
                                json.dumps(dict(row), sort_keys=True, default=str),
                            ],
                        )
                    con.execute("COMMIT")
                except Exception:
                    con.execute("ROLLBACK")
                    raise
            return {
                "schema_version": DUCKLAKE_SNAPSHOT_SCHEMA,
                "backend": self.backend,
                "ducklake_available": self.ducklake_available,
                "ducklake_format_version": self.ducklake_format_version,
                "fallback_reason": self.fallback_reason,
                "snapshot_version": version,
                "snapshot_batch_id": snapshot_batch_id,
                "rows_committed": len(rows),
                "table_name": table_name,
                "catalog_dir": str(self.catalog_dir),
            }
        finally:
            con.close()

    def query_alert_live_rank_at_version(
        self,
        version: int,
        *,
        table_name: str = "after_alert_live_rank_snapshots",
    ) -> list[dict[str, Any]]:
        """Query alert/outcome/live-rank rows as of snapshot `version` via `AT (VERSION => n)`."""
        ver_int = int(version)
        if ver_int < 0:
            raise ValueError(f"Snapshot version must be >= 0, got {ver_int}")
        con = self._open_connection()
        try:
            qualified = self._ensure_alert_live_rank_table(con, table_name)
            cols_sql = self._ALERT_RANK_COLUMNS
            if self.backend == "ducklake":
                cursor = con.execute(
                    f"SELECT {cols_sql} FROM {qualified} AT (VERSION => {ver_int}) "  # noqa: S608
                    "ORDER BY generated_at_utc, symbol, coalesce(watched_seq, -1)"
                )
            else:
                cursor = con.execute(
                    f"SELECT {cols_sql} FROM {qualified} WHERE snapshot_version <= ? "  # noqa: S608
                    "ORDER BY snapshot_version, symbol, coalesce(watched_seq, -1)",
                    [ver_int],
                )
            cols = [str(d[0]) for d in (cursor.description or ())]
            rows = [dict(zip(cols, r, strict=True)) for r in cursor.fetchall()]
            for row in rows:
                current = self._project_alert_rank_row(json.loads(row["row_json"]))
                row["row_json"] = json.dumps(current, sort_keys=True)
            return rows
        finally:
            con.close()

    def list_snapshots(self) -> list[dict[str, Any]]:
        """List all recorded snapshot versions and timestamps."""
        con = self._open_connection()
        try:
            if self.backend == "ducklake":
                rows = con.execute(
                    "SELECT snapshot_id, CAST(snapshot_time AS VARCHAR) "
                    "FROM ducklake_snapshots(?) ORDER BY snapshot_id",
                    [self.alias],
                ).fetchall()
            else:
                con.execute(
                    "CREATE TABLE IF NOT EXISTS snapshot_ledger_versions ("
                    "snapshot_id BIGINT PRIMARY KEY, "
                    "snapshot_time_utc VARCHAR, "
                    "compounding_run_id VARCHAR)"
                )
                rows = con.execute(
                    "SELECT snapshot_id, snapshot_time_utc "
                    "FROM snapshot_ledger_versions ORDER BY snapshot_id"
                ).fetchall()
            return [
                {"snapshot_id": int(r[0]), "snapshot_time": str(r[1])}
                for r in rows
                if r and r[0] is not None
            ]
        finally:
            con.close()


def record_catalyst_schedule_provenance(
    schedule: Any,
    *,
    manifests_dir: Path,
    ledger_dir: Path | None = None,
    study_id: str = "adr0043_catalyst_schedule",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Record deterministic provenance manifest and optional DuckLake snapshot for a schedule."""
    from tier0_sota.catalysts import CatalystScheduleV1

    sched = (
        schedule
        if isinstance(schedule, CatalystScheduleV1)
        else CatalystScheduleV1.model_validate(schedule)
    )
    sched_dump = sched.model_dump(mode="json")
    schedule_sha256 = compute_canonical_sha256(sched_dump)
    git_commit, git_dirty = detect_git_provenance(repo_root)
    uv_lock_sha = compute_uv_lock_sha256(repo_root)
    risk_sha = compute_risk_kernel_sha256(repo_root)
    dataset_digest = compute_dataset_digest(
        metadata={
            "as_of_ns": sched.as_of_ns,
            "prewall_enforced": sched.prewall_enforced,
            "category_counts": dict(sched.category_counts),
            "schedule_sha256": schedule_sha256,
        },
        extra_parts=(study_id,),
    )
    record: dict[str, Any] = {
        "schema_version": CATALYST_PROVENANCE_SCHEMA,
        "study_id": study_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "as_of_ns": int(sched.as_of_ns),
        "prewall_enforced": bool(sched.prewall_enforced),
        "events_count": len(sched.events),
        "citations_count": len(sched.citations),
        "category_counts": dict(sched.category_counts),
        "citation_ids": [cit.citation_id for cit in sched.citations],
        "schedule_sha256": schedule_sha256,
        "dataset_digest": dataset_digest,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "uv_lock_sha256": uv_lock_sha,
        "risk_kernel_sha256": risk_sha,
        "risk_kernel_sha256_match": risk_sha == EXPECTED_RISK_SHA256,
        "paper_only": True,
        "live_execution_enabled": False,
    }

    manifest_path = Path(manifests_dir) / "catalyst_schedule_provenance.json"
    if ledger_dir is not None:
        ledger = DuckLakeSnapshotLedger(Path(ledger_dir), allow_install=False)
        bundle = build_provenance_bundle(
            study_id=study_id,
            fill_model="nautilus_tca_default",
            latency_model="nautilus_default",
            cost_table={"schema": "catalyst_schedule", "events": len(sched.events)},
            dataset_digest=dataset_digest,
            repo_root=repo_root,
        )
        snap_receipt = ledger.record_snapshot(
            bundle.manifest,
            table_name="catalyst_schedule_ledger",
            extra_payload={"schedule_sha256": schedule_sha256, "as_of_ns": sched.as_of_ns},
        )
        record["ducklake_snapshot"] = snap_receipt

    _write_json_atomic(manifest_path, record)
    record["manifest_path"] = str(manifest_path)
    return record


def export_finos_catalyst_schedule(
    schedule: Any,
    *,
    output_path: Path,
    factors: Sequence[Any] = (),
    research_insights: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Export `tier0.finos-catalyst-schedule.v1` JSON atomically via provenance layer."""
    from tier0_sota.catalysts import CatalystScheduleV1, build_finos_catalyst_schedule_payload

    sched = (
        schedule
        if isinstance(schedule, CatalystScheduleV1) or schedule is None
        else CatalystScheduleV1.model_validate(schedule)
    )
    payload = build_finos_catalyst_schedule_payload(
        sched,
        factors=factors,
        research_insights=research_insights,
    )
    _write_json_atomic(Path(output_path), payload)
    return payload


def _require_decimal_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not _DECIMAL_STR_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a canonical exact Decimal string, got {value!r}")
    try:
        dec = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{field_name} is not a valid Decimal string: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be a finite Decimal string, got {value!r}")
    return value


def _require_finite_float(
    value: Any,
    *,
    field_name: str,
    allow_none: bool = False,
    ge: float | None = None,
    gt: float | None = None,
    le: float | None = None,
) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} must be a finite number, got None")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number (not bool), got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if ge is not None and val < ge:
        raise ValueError(f"{field_name} must be >= {ge}, got {val}")
    if gt is not None and val <= gt:
        raise ValueError(f"{field_name} must be > {gt}, got {val}")
    if le is not None and val > le:
        raise ValueError(f"{field_name} must be <= {le}, got {val}")
    return val


def _require_finite_float_strict(
    value: Any,
    *,
    field_name: str,
    ge: float | None = None,
    gt: float | None = None,
    le: float | None = None,
) -> float:
    res = _require_finite_float(
        value,
        field_name=field_name,
        allow_none=False,
        ge=ge,
        gt=gt,
        le=le,
    )
    if res is None:  # pragma: no cover - defensive narrowing
        raise ValueError(f"{field_name} must be a finite number")
    return res


def _require_sha256_hex(value: Any, *, field_name: str, allow_none: bool = False) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} must be a 64-hex SHA-256 string, got None")
    if not isinstance(value, str) or not _SHA256_HEX_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be lowercase 64-hex SHA-256, got {value!r}")
    return value


def _require_sha256_hex_strict(value: Any, *, field_name: str) -> str:
    res = _require_sha256_hex(value, field_name=field_name, allow_none=False)
    if res is None:  # pragma: no cover - defensive narrowing
        raise ValueError(f"{field_name} must be a 64-hex SHA-256 string")
    return res


def _require_sha1_hex(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA1_HEX_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be lowercase 40-hex git SHA, got {value!r}")
    return value


def _require_prewall_iso_date(
    value: Any, *, field_name: str, allow_none: bool = False
) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} must be a pre-wall YYYY-MM-DD date, got None")
    if not isinstance(value, str) or not _ISO_DATE_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be YYYY-MM-DD ISO date, got {value!r}")
    parsed = date.fromisoformat(value)
    if parsed > PREWALL_MAX_DATE:
        raise ValueError(
            f"{field_name} ({value}) exceeds pre-wall cutoff ({PREWALL_MAX_DATE.isoformat()})"
        )
    return value


def _require_prewall_iso_date_strict(value: Any, *, field_name: str) -> str:
    res = _require_prewall_iso_date(value, field_name=field_name, allow_none=False)
    if res is None:  # pragma: no cover - defensive narrowing
        raise ValueError(f"{field_name} must be a pre-wall YYYY-MM-DD date")
    return res


def _canonical_hlz_t_hurdle(n_trials_cumulative: int) -> float:
    """Canonical project HLZ one-sided Bonferroni normal critical value for cumulative trials."""
    return hlz_t_hurdle_exact(n_trials_cumulative)


def _utc_day_start_ns(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, 0, 0, 0, tzinfo=UTC).timestamp()) * (
        1_000_000_000
    )


def _utc_day_end_ns(day: date) -> int:
    return (
        int(datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=UTC).timestamp())
        * 1_000_000_000
        + 999_999_999
    )


def _parse_iso_date_range(
    value: Any, *, field_name: str, max_end_date: date
) -> tuple[date, date] | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a YYYY-MM-DD..YYYY-MM-DD string, got {value!r}")
    match = _ISO_DATE_RANGE_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"{field_name} must match YYYY-MM-DD..YYYY-MM-DD, got {value!r}")
    start_d = date.fromisoformat(match.group(1))
    end_d = date.fromisoformat(match.group(2))
    if start_d > end_d:
        raise ValueError(f"{field_name} start ({start_d}) exceeds end ({end_d})")
    if end_d > max_end_date:
        raise ValueError(
            f"{field_name} end ({end_d.isoformat()}) exceeds allowed cutoff "
            f"({max_end_date.isoformat()})"
        )
    return start_d, end_d


def _require_exact_bool(value: Any, *, expected: bool, path: str) -> None:
    if type(value) is not bool or value is not expected:
        raise ValueError(f"Expected exact boolean {expected!r} at {path}, got {value!r}")


def _require_exact_int(value: Any, *, expected: int, path: str) -> None:
    if type(value) is not int or value != expected:
        raise ValueError(f"Expected exact integer {expected!r} at {path}, got {value!r}")


def _require_exact_str(value: Any, *, expected: str, path: str) -> None:
    if type(value) is not str or value != expected:
        raise ValueError(f"Expected exact string {expected!r} at {path}, got {value!r}")


def _assert_finite_wire_tree(obj: Any, *, path: str = "$") -> None:
    """Recursively reject non-finite in-memory floats (`NaN`, `±Inf`) across any wire tree."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} disallowed at {path}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Non-string JSON object key {k!r} at {path}")
            _assert_finite_wire_tree(v, path=f"{path}.{k}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_finite_wire_tree(item, path=f"{path}[{idx}]")
        return
    raise ValueError(f"Unsupported wire JSON type {type(obj).__name__} at {path}")


_MANIFEST_V2_REQUIRED_TOP_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "study_id",
    "git_commit",
    "risk_kernel_sha256",
    "prereg_sha256",
    "dataset_digest",
    "catalog_snapshot_sha256",
    "cost_table_sha256",
    "split_config",
    "n_trials_cumulative",
    "window",
    "synthetic",
    "promotion_eligible",
    "run_seq",
    "generated_at_ns",
    "producer_id",
    "universe_sha256",
    "universe_selected_at_ns",
    "parent_manifest_sha256",
    "fit_start_ns",
    "fit_end_ns",
    "holdout_start_ns",
    "holdout_end_ns",
    "wall_ns",
    "max_input_ts_ns",
    "max_label_end_ns",
    "mtf_asof_lag_ns",
    "holdout_rows_accessed",
    "post_wall_rows_accessed",
    "live_execution_enabled",
    "offline_attestation",
    "thresholds",
    "joint_spa",
    "legs",
)
_SPLIT_CONFIG_V2_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "prewall_cutoff",
    "cpcv_n_folds",
    "cpcv_n_test_folds",
    "cpcv_oos_paths",
    "cpcv_min_samples",
    "tuning_window",
    "holdout_window",
)
_CAUSALITY_COUNTER_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "checked",
    "unchecked",
    "violations",
)
_L1_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "side",
    "engine",
    "engine_version",
    "queue_model",
    "exchange_model",
    "latency_model",
    "passive_order_submitted",
    "markout_bps",
    "mean_markout_bps",
    "median_markout_bps",
    "coverage_ratio",
    "events_replayed",
    "replay_audit",
)
_L1_REPLAY_AUDIT_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "markout_horizon_ns",
    "order_outcomes",
    "gate1_ineligible_reasons",
    "set_gate1_eligible",
)
L1_ORDER_STATUSES: Final[tuple[str, ...]] = ("filled", "submitted_unfilled", "unsubmitted")
# R8 P1-3: each stage-specific or category reason is bound to its failure flag (and, for engine
# errors / end of data, to the exact failing stage); simultaneous genuine flags are retained.
L1_REASON_CATEGORY_BINDINGS: Final[dict[str, tuple[str, str | None]]] = {
    "engine_error:initial_elapse": ("engine_error", "initial_elapse"),
    "engine_error:order_submission": ("engine_error", "order_submission"),
    "engine_error:final_elapse": ("engine_error", "final_elapse"),
    "end_of_data:initial_elapse": ("end_of_data", "initial_elapse"),
    "end_of_data:final_elapse": ("end_of_data", "final_elapse"),
    "missing_return_code:initial_elapse": ("missing_return_code", None),
    "missing_return_code:order_submission": ("missing_return_code", None),
    "missing_return_code:final_elapse": ("missing_return_code", None),
    "shortened_horizon": ("shortened_horizon", None),
    "no_markout_horizon_requested": ("no_horizon", None),
    "invalid_markout_horizon": ("no_horizon", None),
    "invalid_horizon_book": ("invalid_horizon_book", None),
}


def _l1_stage_history_signatures() -> dict[
    str | None, frozenset[tuple[str | None, bool, bool, bool]]
]:
    """R9 P1-3: every reachable `(failing_stage, engine_error, end_of_data, missing_return_code)`.

    Enumerates the three-call replay state machine -- `initial_elapse` and `final_elapse` in
    {ok, end of data (rc 1), engine error, missing code}, `order_submission` in {ok, engine error,
    missing code} -- and keys each projection by the return-code reason the shared verifier
    reports for that history (missing codes first in stage order, then the first non-zero code;
    `None` when all three calls returned 0). The 64 raw code triples `{0, 1, 14, None}^3` form
    `4 x 3 x 4 = 48` stage-class histories (submission codes 1 and 14 share the engine-error
    class) and project onto exactly 25 reachable signatures, including the clean one (R10 NB-1).
    """
    classes = (("ok", "eod", "err", "missing"), ("ok", "err", "missing"))
    signatures: dict[str | None, set[tuple[str | None, bool, bool, bool]]] = {}
    for history in itertools.product(classes[0], classes[1], classes[0]):
        staged = list(zip(L1_REPLAY_STAGES, history, strict=True))
        first = next(((st, c) for st, c in staged if c in ("eod", "err")), None)
        missing = next((st for st, c in staged if c == "missing"), None)
        reason: str | None = None
        if missing is not None:
            reason = f"missing_return_code:{missing}"
        elif first is not None:
            reason = f"{'end_of_data' if first[1] == 'eod' else 'engine_error'}:{first[0]}"
        signatures.setdefault(reason, set()).add(
            (
                first[0] if first is not None else None,
                "err" in history,
                "eod" in history,
                missing is not None,
            )
        )
    return {k: frozenset(v) for k, v in signatures.items()}


L1_STAGE_HISTORY_SIGNATURES: Final[
    dict[str | None, frozenset[tuple[str | None, bool, bool, bool]]]
] = _l1_stage_history_signatures()
# Reasons the verifier only reports once all three calls returned 0 (clock, book, fill evidence).
L1_ALL_STAGES_OK_REASONS: Final[tuple[str, ...]] = (
    "missing_replay_clock",
    "requested_endpoint_mismatch",
    "shortened_horizon",
    "invalid_horizon_book",
    "order_receipt_fill_mismatch",
)
# R10 P1-3: aggregate-only reasons -- produced solely by the set/aggregate verifier from the
# relation BETWEEN orders (count, horizon, exchange model); never an individual order's reason.
L1_SET_ONLY_REASONS: Final[tuple[str, ...]] = (
    "order_receipt_count_mismatch",
    "order_horizon_mismatch",
    "order_exchange_model_mismatch",
)
# R10 P1-3: reasons the set/aggregate verifier can also report with no order carrying them
# (empty or mis-sided sequences, aggregate fill-count mismatch, and the set-only reasons). Every
# other reason in `gate1_ineligible_reasons` is per-order-only and needs a backing order outcome.
L1_SET_LEVEL_REASONS: Final[tuple[str, ...]] = (
    "missing_replay_evidence",
    *L1_SET_ONLY_REASONS,
    "order_receipt_fill_mismatch",
)
L1_PER_ORDER_ONLY_REASONS: Final[tuple[str, ...]] = tuple(
    r for r in GATE1_INELIGIBLE_REASONS_V2 if r not in L1_SET_LEVEL_REASONS
)
# R9 P1-3: the exact stage projections each per-order ineligible reason can carry. Return-code
# reasons take their own reachable histories; reasons decided after three 0 codes carry no stage
# failure; the remaining evidence reasons (decided before the codes) may carry any reachable
# history, never an impossible one. R10 P1-3: set-only reasons admit no per-order history at all.
L1_REASON_STAGE_SIGNATURES: Final[dict[str, frozenset[tuple[str | None, bool, bool, bool]]]] = {
    reason: (
        frozenset()
        if reason in L1_SET_ONLY_REASONS
        else L1_STAGE_HISTORY_SIGNATURES[reason]
        if reason in L1_STAGE_HISTORY_SIGNATURES
        else L1_STAGE_HISTORY_SIGNATURES[None]
        if reason in L1_ALL_STAGES_OK_REASONS
        else frozenset().union(*L1_STAGE_HISTORY_SIGNATURES.values())
    )
    for reason in GATE1_INELIGIBLE_REASONS_V2
}
_L1_ORDER_FAILURE_FLAGS: Final[tuple[str, ...]] = (
    "engine_error",
    "end_of_data",
    "missing_return_code",
    "shortened_horizon",
    "invalid_horizon_book",
    "no_horizon",
)
_THRESHOLDS_V2_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "gate1_min_l1_fills",
    "gate1_markout_floor_bps",
    "cpcv_min_samples",
    "cpcv_min_oos_paths",
    "dsr_min",
    "pbo_max",
    "spa_alpha",
    "hlz_t_hurdle",
    "max_stop_loss_pct",
    "max_session_drawdown_pct",
)
_JOINT_SPA_BLOCK_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "spa_panel_unit",
    "spa_n_dates",
    "spa_p_upper",
    "spa_p_consistent_to_upper_ratio",
    "spa_p_lower_to_consistent_ratio",
    "spa_variance_estimator",
    "spa_bootstrap",
    "spa_block_size",
    "spa_reps",
    "spa_seed",
    "spa_studentize",
    "spa_nested",
)
_LEG_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "definition_id",
    "source_sha256",
    "params_sha256",
    "truth_definition_id",
    "timeframes",
    "bar_source",
    "all_triggers_scored",
    "by_trigger_timeframe",
    "causality_counts",
    "gate1_wrapper",
    "l1",
    "cpcv",
    "falsification_1x",
    "falsification_2x",
    "gates",
    "risk_invariants",
    "early_entry_control",
    "stress_regimes",
    "eb_calibration",
    "shadow",
    "joint_spa_member_1x",
    "joint_spa_member_2x",
    "promotion_eligible",
)
_GATE1_WRAPPER_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "passed",
    "min_l1_fills",
    "markout_floor_bps",
    "fail_closed_reason",
)
_CPCV_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "n_groups",
    "n_test_groups",
    "n_oos_paths",
    "purge_observations",
    "embargo_observations",
    "purge_min_ns",
    "embargo_min_ns",
    "label_horizon_ns",
    "refit_per_fold",
    "params_fitted",
    "min_test_fold_obs_fraction",
    "cpcv_min_samples",
    "cpcv_min_samples_scope",
    "observed_splits",
    "observed_oos_paths",
)
_FALS_COST_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "sharpe",
    "sharpe_unit",
    "n_obs",
    "skew",
    "kurtosis",
    "dsr",
    "dsr_trial_variance",
    "dsr_trial_variance_source",
    "sr_trials_std",
    "min_trl_obs_ratio",
    "min_trl_unit",
    "pbo",
    "pbo_method",
    "spa_p_consistent",
    "spa_p_upper",
    "spa_variance_estimator",
    "spa_bootstrap",
    "spa_block_size",
    "spa_reps",
    "spa_seed",
    "hac_t_minus_hlz_hurdle",
    "hac_lags",
    "cost_bps_per_side",
    "cost_bps_round_trip",
    "cost_table_source",
    "borrow_cost_bps",
    "locate_model",
    "fill_assumption",
    "halt_handling",
    "gap_through_stop_handling",
)
_RISK_INV_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "stop_distance_unit",
    "stop_frac",
    "max_session_drawdown_pct",
    "protective_exit_rate_reserve_pct",
)
_STRESS_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "status",
    "vixcls_vintage",
    "baml_hy_oas_vintage",
    "regimes",
)
_EB_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "k_prior",
    "min_events",
    "thin_history_max_scale",
    "applied",
)
_SHADOW_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "engine",
    "version",
    "mode",
    "harmful_shift_detected",
    "coverage_target",
    "empirical_coverage",
)


def _require_policy_int(value: Any, *, allowed: Sequence[int], path: str) -> None:
    if type(value) is not int or value not in allowed:
        raise ValueError(f"Expected strict integer in {tuple(allowed)} at {path}, got {value!r}")


def _require_keys_present(obj: Any, keys: Sequence[str], *, path: str) -> None:
    if not isinstance(obj, Mapping):
        raise ValueError(f"Expected JSON object at {path}, got {type(obj).__name__}")
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"Missing required key(s) at {path}: {missing}")


def _assert_strict_wire_manifest_v2(
    payload: Mapping[str, Any], *, require_manifest_sha256: bool = True
) -> None:
    """Enforce Draft 2020-12 key presence, exact scalar types, and finite wire trees.

    Note (NB-1 lexical convention): producers MUST serialize exact JSON integer `0` for
    `post_wall_rows_accessed` (never float `0.0`). Draft 2020-12 numeric equality treats
    `0` and `0.0` as equal per JSON Schema Core §4.2.1, while this wire validator enforces
    strict Python `type(v) is int`.
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping for manifest v2, got {type(payload).__name__}")
    _assert_finite_wire_tree(payload)
    top_keys = (
        (*_MANIFEST_V2_REQUIRED_TOP_KEYS, "manifest_sha256")
        if require_manifest_sha256
        else _MANIFEST_V2_REQUIRED_TOP_KEYS
    )
    _require_keys_present(payload, top_keys, path="$")
    _require_exact_str(
        payload["schema_version"],
        expected=UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA,
        path="$.schema_version",
    )
    _require_exact_bool(
        payload["live_execution_enabled"],
        expected=False,
        path="$.live_execution_enabled",
    )
    _require_exact_int(
        payload["post_wall_rows_accessed"],
        expected=0,
        path="$.post_wall_rows_accessed",
    )
    _require_exact_int(
        payload["fit_start_ns"], expected=PREWALL_FIT_START_UTC_NS, path="$.fit_start_ns"
    )
    _require_exact_int(payload["fit_end_ns"], expected=PREWALL_FIT_MAX_UTC_NS, path="$.fit_end_ns")
    _require_exact_int(
        payload["holdout_start_ns"],
        expected=PREWALL_HOLDOUT_START_UTC_NS,
        path="$.holdout_start_ns",
    )
    _require_exact_int(
        payload["holdout_end_ns"], expected=PREWALL_WALL_UTC_NS, path="$.holdout_end_ns"
    )
    _require_exact_int(payload["wall_ns"], expected=PREWALL_WALL_UTC_NS, path="$.wall_ns")
    split_cfg = payload["split_config"]
    _require_keys_present(split_cfg, _SPLIT_CONFIG_V2_REQUIRED_KEYS, path="$.split_config")
    _require_exact_str(
        split_cfg["prewall_cutoff"],
        expected=CANONICAL_PREWALL_CUTOFF_ISO,
        path="$.split_config.prewall_cutoff",
    )
    _require_exact_str(
        split_cfg["tuning_window"],
        expected=CANONICAL_TUNING_WINDOW_ISO,
        path="$.split_config.tuning_window",
    )
    _require_exact_str(
        split_cfg["holdout_window"],
        expected=CANONICAL_HOLDOUT_WINDOW_ISO,
        path="$.split_config.holdout_window",
    )
    _require_exact_int(split_cfg["cpcv_n_folds"], expected=8, path="$.split_config.cpcv_n_folds")
    _require_exact_int(
        split_cfg["cpcv_n_test_folds"], expected=3, path="$.split_config.cpcv_n_test_folds"
    )
    _require_exact_int(
        split_cfg["cpcv_oos_paths"], expected=21, path="$.split_config.cpcv_oos_paths"
    )
    _require_exact_int(
        split_cfg["cpcv_min_samples"], expected=48, path="$.split_config.cpcv_min_samples"
    )
    th_obj = payload["thresholds"]
    _require_keys_present(th_obj, _THRESHOLDS_V2_REQUIRED_KEYS, path="$.thresholds")
    _require_policy_int(
        th_obj["gate1_min_l1_fills"],
        allowed=GATE1_MIN_L1_FILLS_POLICIES,
        path="$.thresholds.gate1_min_l1_fills",
    )
    _require_exact_int(
        th_obj["cpcv_min_samples"], expected=48, path="$.thresholds.cpcv_min_samples"
    )
    _require_exact_int(
        th_obj["cpcv_min_oos_paths"], expected=16, path="$.thresholds.cpcv_min_oos_paths"
    )
    _require_keys_present(payload["joint_spa"], ("1x", "2x"), path="$.joint_spa")
    for cost_k in ("1x", "2x"):
        jblock = payload["joint_spa"][cost_k]
        jpath = f"$.joint_spa.{cost_k}"
        _require_keys_present(jblock, _JOINT_SPA_BLOCK_REQUIRED_KEYS, path=jpath)
        _require_exact_bool(jblock["spa_studentize"], expected=True, path=f"{jpath}.spa_studentize")
        _require_exact_bool(jblock["spa_nested"], expected=False, path=f"{jpath}.spa_nested")
        _require_exact_int(jblock["spa_block_size"], expected=2, path=f"{jpath}.spa_block_size")
        _require_exact_int(jblock["spa_reps"], expected=300, path=f"{jpath}.spa_reps")
        _require_exact_int(jblock["spa_seed"], expected=42, path=f"{jpath}.spa_seed")
    legs_obj = payload["legs"]
    if not isinstance(legs_obj, Mapping):
        raise ValueError("$.legs must be a JSON object")
    for kind, matrix in legs_obj.items():
        _require_keys_present(matrix, ("LONG", "SHORT", "COMBINED"), path=f"$.legs.{kind}")
        for direction in ("LONG", "SHORT", "COMBINED"):
            leg = matrix[direction]
            lpath = f"$.legs.{kind}.{direction}"
            _require_keys_present(leg, _LEG_REQUIRED_KEYS, path=lpath)
            cc_obj = leg["causality_counts"]
            _require_keys_present(
                cc_obj,
                ("bar_close", "finra_t1_lag", "sec_acceptance"),
                path=f"{lpath}.causality_counts",
            )
            for ckey in ("bar_close", "finra_t1_lag", "sec_acceptance"):
                _require_keys_present(
                    cc_obj[ckey],
                    _CAUSALITY_COUNTER_REQUIRED_KEYS,
                    path=f"{lpath}.causality_counts.{ckey}",
                )
            gw_obj = leg["gate1_wrapper"]
            _require_keys_present(
                gw_obj, _GATE1_WRAPPER_REQUIRED_KEYS, path=f"{lpath}.gate1_wrapper"
            )
            _require_policy_int(
                gw_obj["min_l1_fills"],
                allowed=GATE1_MIN_L1_FILLS_POLICIES,
                path=f"{lpath}.gate1_wrapper.min_l1_fills",
            )
            if leg["l1"] is not None:
                _require_keys_present(leg["l1"], _L1_REQUIRED_KEYS, path=f"{lpath}.l1")
                _require_keys_present(
                    leg["l1"]["replay_audit"],
                    _L1_REPLAY_AUDIT_REQUIRED_KEYS,
                    path=f"{lpath}.l1.replay_audit",
                )
            cpcv_blk = leg["cpcv"]
            _require_keys_present(cpcv_blk, _CPCV_REQUIRED_KEYS, path=f"{lpath}.cpcv")
            _require_exact_int(cpcv_blk["n_groups"], expected=8, path=f"{lpath}.cpcv.n_groups")
            _require_exact_int(
                cpcv_blk["n_test_groups"], expected=3, path=f"{lpath}.cpcv.n_test_groups"
            )
            _require_exact_int(
                cpcv_blk["n_oos_paths"], expected=21, path=f"{lpath}.cpcv.n_oos_paths"
            )
            _require_exact_int(
                cpcv_blk["purge_observations"], expected=2, path=f"{lpath}.cpcv.purge_observations"
            )
            _require_exact_int(
                cpcv_blk["embargo_observations"],
                expected=2,
                path=f"{lpath}.cpcv.embargo_observations",
            )
            _require_exact_int(
                cpcv_blk["cpcv_min_samples"], expected=48, path=f"{lpath}.cpcv.cpcv_min_samples"
            )
            for fkey in ("falsification_1x", "falsification_2x"):
                fblk = leg[fkey]
                fpath = f"{lpath}.{fkey}"
                _require_keys_present(fblk, _FALS_COST_REQUIRED_KEYS, path=fpath)
                _require_exact_int(
                    fblk["spa_block_size"], expected=2, path=f"{fpath}.spa_block_size"
                )
                _require_exact_int(fblk["spa_reps"], expected=300, path=f"{fpath}.spa_reps")
                _require_exact_int(fblk["spa_seed"], expected=42, path=f"{fpath}.spa_seed")
                if fblk["borrow_cost_bps"] is not None:
                    raise ValueError(
                        f"Expected null at {fpath}.borrow_cost_bps, got {fblk['borrow_cost_bps']!r}"
                    )
            _require_keys_present(
                leg["risk_invariants"], _RISK_INV_REQUIRED_KEYS, path=f"{lpath}.risk_invariants"
            )
            _require_keys_present(
                leg["stress_regimes"], _STRESS_REQUIRED_KEYS, path=f"{lpath}.stress_regimes"
            )
            _require_keys_present(
                leg["eb_calibration"], _EB_REQUIRED_KEYS, path=f"{lpath}.eb_calibration"
            )
            _require_keys_present(leg["shadow"], _SHADOW_REQUIRED_KEYS, path=f"{lpath}.shadow")


NonNegInt = Annotated[StrictInt, Field(ge=0)]
PosInt = Annotated[StrictInt, Field(ge=1)]


class SplitConfigV2(BaseModel):
    """Strict non-coercing canonical pre-wall split specification for manifest v2."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    prewall_cutoff: Literal["2026-10-15"]
    cpcv_n_folds: Literal[8]
    cpcv_n_test_folds: Literal[3]
    cpcv_oos_paths: Literal[21]
    cpcv_min_samples: Literal[48]
    tuning_window: Literal["2024-01-01..2026-10-01"]
    holdout_window: Literal["2026-10-02..2026-10-15"]
    # XNYS sessions left out between the last FIT label and the first HOLDOUT decision, as in the
    # H109-H115 preregistrations. It says nothing about the purge inside CPCV; null claims no gap.
    purge_gap_trading_days: NonNegInt | None = None

    @model_validator(mode="before")
    @classmethod
    def _val_raw_split_ints(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            for fld, expected in (
                ("cpcv_n_folds", 8),
                ("cpcv_n_test_folds", 3),
                ("cpcv_oos_paths", 21),
                ("cpcv_min_samples", 48),
            ):
                if fld in data:
                    _require_exact_int(data[fld], expected=expected, path=f"$.split_config.{fld}")
        return data


class OfflineAttestationV2(BaseModel):
    """Offline/network-isolation attestation for pre-wall backtest manifest v2."""

    model_config = ConfigDict(extra="forbid", strict=True)

    mlflow_endpoint_contacted: StrictBool
    xerj_endpoint_contacted: StrictBool
    network_isolated: StrictBool

    @model_validator(mode="after")
    def _validate_isolation(self) -> OfflineAttestationV2:
        if self.network_isolated and (
            self.mlflow_endpoint_contacted or self.xerj_endpoint_contacted
        ):
            raise ValueError(
                "network_isolated=True forbids mlflow_endpoint_contacted or xerj_endpoint_contacted"
            )
        return self


class ManifestV2Thresholds(BaseModel):
    """Canonical pinned 6-gate statistical & exact Decimal risk thresholds."""

    model_config = ConfigDict(extra="forbid", strict=True)

    gate1_min_l1_fills: StrictInt = 16
    gate1_markout_floor_bps: float = -20.0
    cpcv_min_samples: Literal[48] = 48
    cpcv_min_oos_paths: Literal[16] = 16
    dsr_min: float = 0.95
    pbo_max: float = 0.50
    spa_alpha: float = 0.05
    hlz_t_hurdle: float = _CANONICAL_HLZ_FLOOR_K1
    max_stop_loss_pct: Literal["0.0200"] = "0.0200"
    max_session_drawdown_pct: Literal["-0.0150"] = "-0.0150"

    @model_validator(mode="before")
    @classmethod
    def _val_raw_threshold_ints(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            if "gate1_min_l1_fills" in data:
                _require_policy_int(
                    data["gate1_min_l1_fills"],
                    allowed=GATE1_MIN_L1_FILLS_POLICIES,
                    path="$.thresholds.gate1_min_l1_fills",
                )
            for fld, expected in (
                ("cpcv_min_samples", 48),
                ("cpcv_min_oos_paths", 16),
            ):
                if fld in data:
                    _require_exact_int(data[fld], expected=expected, path=f"$.thresholds.{fld}")
        return data

    @field_validator("gate1_markout_floor_bps", mode="before")
    @classmethod
    def _val_markout_floor(cls, v: Any) -> float:
        val = _require_finite_float_strict(v, field_name="gate1_markout_floor_bps")
        if val != -20.0:
            raise ValueError(
                f"thresholds.gate1_markout_floor_bps must equal canonical -20.0, got {val}"
            )
        return val

    @field_validator("dsr_min", mode="before")
    @classmethod
    def _val_dsr_min(cls, v: Any) -> float:
        val = _require_finite_float_strict(v, field_name="dsr_min")
        if val != 0.95:
            raise ValueError(f"thresholds.dsr_min must equal canonical 0.95, got {val}")
        return val

    @field_validator("pbo_max", mode="before")
    @classmethod
    def _val_pbo_max(cls, v: Any) -> float:
        val = _require_finite_float_strict(v, field_name="pbo_max")
        if val != 0.50:
            raise ValueError(f"thresholds.pbo_max must equal canonical 0.50, got {val}")
        return val

    @field_validator("spa_alpha", mode="before")
    @classmethod
    def _val_spa_alpha(cls, v: Any) -> float:
        val = _require_finite_float_strict(v, field_name="spa_alpha")
        if val not in SPA_ALPHA_POLICIES:
            raise ValueError(
                f"thresholds.spa_alpha must be a documented policy rung {SPA_ALPHA_POLICIES} "
                f"(canonical 0.05; stricter rungs allowed), got {val}"
            )
        return val

    @field_validator("hlz_t_hurdle", mode="before")
    @classmethod
    def _val_hlz(cls, v: Any) -> float:
        return _require_finite_float_strict(
            v, field_name="hlz_t_hurdle", ge=_CANONICAL_HLZ_FLOOR_K1
        )


class JointSpaBlockV2(BaseModel):
    """Study-level Gate 5 Hansen Joint Multi-Model SPA via arch stationary-bootstrap kernel LRV.

    Explicitly distinct from Gate 6 Newey-West HAC (`hac_lags`). Panel membership is stored once,
    on each leg (`joint_spa_member_1x` / `joint_spa_member_2x`), so the model count and distinct
    cell ids are derived rather than duplicated. The arch SPA ordering
    `lower <= consistent <= upper` is stored natively as the upper bound plus two non-negative
    fractions in [0, 1] (consistent = upper * ratio, lower = consistent * ratio), so every valid
    Draft 2020-12 document satisfies 0 <= lower <= consistent <= upper <= 1 (R6 F7).
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    spa_panel_unit: Literal["ET_TRADE_DATE"] = "ET_TRADE_DATE"
    spa_n_dates: NonNegInt = 0
    spa_p_upper: float | None = None
    spa_p_consistent_to_upper_ratio: float | None = None
    spa_p_lower_to_consistent_ratio: float | None = None
    spa_variance_estimator: Literal["arch_kernel_lrv_stationary_bootstrap"] = (
        "arch_kernel_lrv_stationary_bootstrap"
    )
    spa_bootstrap: Literal["stationary"] = "stationary"
    spa_block_size: Literal[2] = 2
    spa_reps: Literal[300] = 300
    spa_seed: Literal[42] = 42
    spa_studentize: Literal[True] = True
    spa_nested: Literal[False] = False

    @model_validator(mode="before")
    @classmethod
    def _val_raw_joint_spa_literals(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            if "spa_studentize" in data:
                _require_exact_bool(
                    data["spa_studentize"], expected=True, path="$.joint_spa.spa_studentize"
                )
            if "spa_nested" in data:
                _require_exact_bool(
                    data["spa_nested"], expected=False, path="$.joint_spa.spa_nested"
                )
            for fld, expected in (("spa_block_size", 2), ("spa_reps", 300), ("spa_seed", 42)):
                if fld in data:
                    _require_exact_int(data[fld], expected=expected, path=f"$.joint_spa.{fld}")
        return data

    @field_validator(
        "spa_p_upper",
        "spa_p_consistent_to_upper_ratio",
        "spa_p_lower_to_consistent_ratio",
        mode="before",
    )
    @classmethod
    def _val_pvals(cls, v: Any) -> float | None:
        return _require_finite_float(v, field_name="spa_p", allow_none=True, ge=0.0, le=1.0)

    @property
    def spa_p_consistent(self) -> float | None:
        if self.spa_p_upper is None or self.spa_p_consistent_to_upper_ratio is None:
            return None
        return self.spa_p_upper * self.spa_p_consistent_to_upper_ratio

    @property
    def spa_p_lower(self) -> float | None:
        cons = self.spa_p_consistent
        if cons is None or self.spa_p_lower_to_consistent_ratio is None:
            return None
        return cons * self.spa_p_lower_to_consistent_ratio

    @model_validator(mode="after")
    def _validate_spa_ordering(self) -> JointSpaBlockV2:
        vals = (
            self.spa_p_upper,
            self.spa_p_consistent_to_upper_ratio,
            self.spa_p_lower_to_consistent_ratio,
        )
        if any(v is None for v in vals) and not all(v is None for v in vals):
            raise ValueError(
                "joint_spa p-values must be all null or all present (spa_p_upper, "
                "spa_p_consistent_to_upper_ratio, spa_p_lower_to_consistent_ratio)"
            )
        return self


class JointSpaV2(BaseModel):
    """Study-level Joint Multi-Model SPA across 1x and 2x transaction cost regimes."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, strict=True)

    cost_1x: JointSpaBlockV2 = Field(alias="1x")
    cost_2x: JointSpaBlockV2 = Field(alias="2x")


class CausalityCounterV2(BaseModel):
    """Non-redundant PIT causality verification counter ({checked, unchecked, violations}).

    `eligible` is derived (`checked + unchecked`) so standalone Draft 2020-12 enforces
    complete coverage (`unchecked == 0`) with zero between-boundary gaps.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    checked: NonNegInt
    unchecked: NonNegInt
    violations: NonNegInt

    @property
    def eligible(self) -> int:
        return int(self.checked) + int(self.unchecked)

    @model_validator(mode="after")
    def _validate_counter_bounds(self) -> CausalityCounterV2:
        if self.violations > self.checked:
            raise ValueError(
                f"causality counter violations ({self.violations}) cannot exceed "
                f"checked ({self.checked})"
            )
        return self


class CausalityCountsV2(BaseModel):
    """Required PIT causality counters across bar close, FINRA T-1, and SEC acceptance."""

    model_config = ConfigDict(extra="forbid", strict=True)

    bar_close: CausalityCounterV2
    finra_t1_lag: CausalityCounterV2
    sec_acceptance: CausalityCounterV2

    @property
    def total_violations(self) -> int:
        return (
            int(self.bar_close.violations)
            + int(self.finra_t1_lag.violations)
            + int(self.sec_acceptance.violations)
        )

    @property
    def has_complete_coverage(self) -> bool:
        return bool(
            self.bar_close.checked >= 1
            and self.bar_close.unchecked == 0
            and self.bar_close.violations == 0
            and self.finra_t1_lag.unchecked == 0
            and self.finra_t1_lag.violations == 0
            and self.sec_acceptance.unchecked == 0
            and self.sec_acceptance.violations == 0
        )


class Gate1WrapperV2(BaseModel):
    """Fail-closed Gate 1 wrapper summary (fill counts are stored once, on the L1 receipt)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    passed: StrictBool
    min_l1_fills: StrictInt = 16
    markout_floor_bps: float = -20.0
    fail_closed_reason: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _val_raw_gw_ints(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "min_l1_fills" in data:
            _require_policy_int(
                data["min_l1_fills"],
                allowed=GATE1_MIN_L1_FILLS_POLICIES,
                path="$.gate1_wrapper.min_l1_fills",
            )
        return data

    @field_validator("markout_floor_bps", mode="before")
    @classmethod
    def _val_floor(cls, v: Any) -> float:
        val = _require_finite_float_strict(v, field_name="markout_floor_bps")
        if val != -20.0:
            raise ValueError(
                f"gate1_wrapper.markout_floor_bps must equal canonical -20.0, got {val}"
            )
        return val

    @model_validator(mode="after")
    def _validate_reason(self) -> Gate1WrapperV2:
        if self.passed and self.fail_closed_reason is not None:
            raise ValueError(
                "gate1_wrapper.passed=True requires fail_closed_reason=null, got "
                f"{self.fail_closed_reason!r}"
            )
        return self


class L1OrderOutcomeV2(BaseModel):
    """One evaluated order of a replay audit (R7 P1-4): its partition status and Gate-1 verdict.

    Every audit count (fills, submitted-unfilled, unsubmitted, ineligible and per-category
    failures) is derived from these records, so a count exceeding the evaluated population or a
    positive ineligible count without a recorded reason is unrepresentable on the wire.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["filled", "submitted_unfilled", "unsubmitted"]
    gate1_eligible: StrictBool
    ineligible_reason: str | None
    failing_stage: Literal["initial_elapse", "order_submission", "final_elapse"] | None
    engine_error: StrictBool
    end_of_data: StrictBool
    missing_return_code: StrictBool
    shortened_horizon: StrictBool
    invalid_horizon_book: StrictBool
    no_horizon: StrictBool

    @model_validator(mode="after")
    def _validate_outcome(self) -> L1OrderOutcomeV2:
        if self.gate1_eligible:
            if self.ineligible_reason is not None:
                raise ValueError("order_outcomes: an eligible order carries no ineligible_reason")
            if self.status == "unsubmitted":
                raise ValueError("order_outcomes: an unsubmitted order is never Gate-1 eligible")
            if self.failing_stage is not None or any(
                getattr(self, f) for f in _L1_ORDER_FAILURE_FLAGS
            ):
                raise ValueError("order_outcomes: an eligible order carries no failure category")
        elif self.ineligible_reason not in GATE1_INELIGIBLE_REASONS_V2:
            raise ValueError(
                "order_outcomes: an ineligible order requires a closed-vocabulary reason"
            )
        if (self.failing_stage is not None) is not (self.engine_error or self.end_of_data):
            raise ValueError(
                "order_outcomes: failing_stage is set exactly when engine_error or end_of_data"
            )
        if self.failing_stage == "order_submission" and not self.engine_error:
            # A non-zero submission code is always an engine error (never end of data).
            raise ValueError("order_outcomes: an order_submission failure is an engine_error")
        binding = L1_REASON_CATEGORY_BINDINGS.get(self.ineligible_reason or "")
        if binding is not None:
            flag, stage = binding
            if getattr(self, flag) is not True:
                raise ValueError(
                    f"order_outcomes: reason {self.ineligible_reason!r} requires {flag}=true"
                )
            if stage is not None and self.failing_stage != stage:
                raise ValueError(
                    f"order_outcomes: reason {self.ineligible_reason!r} requires "
                    f"failing_stage={stage!r}"
                )
        if self.ineligible_reason in L1_SET_ONLY_REASONS:
            raise ValueError(
                f"order_outcomes: {self.ineligible_reason!r} is a set-only reason and never an "
                "individual order's reason"
            )
        if not self.gate1_eligible:
            # R9 P1-3: the stage fields must be a history reachable under this reason.
            stage_sig = (
                self.failing_stage,
                self.engine_error,
                self.end_of_data,
                self.missing_return_code,
            )
            if stage_sig not in L1_REASON_STAGE_SIGNATURES.get(
                self.ineligible_reason or "", frozenset()
            ):
                raise ValueError(
                    f"order_outcomes: reason {self.ineligible_reason!r} cannot carry "
                    f"failing_stage={self.failing_stage!r}, engine_error={self.engine_error}, "
                    f"end_of_data={self.end_of_data}, "
                    f"missing_return_code={self.missing_return_code} (unreachable stage history)"
                )
        return self


class L1ReplayAuditV2(BaseModel):
    """Three-call hftbacktest replay audit stored as one outcome record per evaluated order.

    R7 P1-4: `order_outcomes` is the evaluated population; the filled / submitted-unfilled /
    unsubmitted partition, the Gate-1 ineligible count and every failure-category count are
    derived from it, so none can exceed the evaluated orders and standalone Draft 2020-12 enforces
    the same invariants on every audit (primary, alternate and failure receipts). The shared
    `verify_gate1_fixed_horizon_eligibility` verdicts are retained per order and for the set.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    markout_horizon_ns: PosInt | None
    order_outcomes: list[L1OrderOutcomeV2]
    gate1_ineligible_reasons: list[str]
    set_gate1_eligible: StrictBool

    @model_validator(mode="after")
    def _validate_audit(self) -> L1ReplayAuditV2:
        if len(set(self.gate1_ineligible_reasons)) != len(self.gate1_ineligible_reasons):
            raise ValueError("replay_audit.gate1_ineligible_reasons must be unique")
        if any(r not in GATE1_INELIGIBLE_REASONS_V2 for r in self.gate1_ineligible_reasons):
            raise ValueError("replay_audit.gate1_ineligible_reasons must use the closed vocabulary")
        if self.set_gate1_eligible and (
            not self.order_outcomes or self.gate1_ineligible_orders != 0
        ):
            raise ValueError(
                "replay_audit.set_gate1_eligible=True requires a non-empty, fully eligible set"
            )
        if self.set_gate1_eligible and self.gate1_ineligible_reasons:
            raise ValueError("replay_audit.set_gate1_eligible=True carries no ineligible reasons")
        if not self.set_gate1_eligible and not self.gate1_ineligible_reasons:
            raise ValueError("replay_audit: an ineligible set requires its recorded reasons")
        missing = {
            o.ineligible_reason
            for o in self.order_outcomes
            if o.ineligible_reason is not None
            and o.ineligible_reason not in self.gate1_ineligible_reasons
        }
        if missing:
            raise ValueError(
                f"replay_audit.gate1_ineligible_reasons omits per-order reasons {sorted(missing)}"
            )
        # R10 P1-3: a per-order-only reason (stage, clock, book, horizon, tape, exchange-model
        # evidence) is recorded for the set only when some order outcome actually carries it.
        carried = {o.ineligible_reason for o in self.order_outcomes}
        unbacked = [
            r
            for r in self.gate1_ineligible_reasons
            if r in L1_PER_ORDER_ONLY_REASONS and r not in carried
        ]
        if unbacked:
            raise ValueError(
                f"replay_audit.gate1_ineligible_reasons {unbacked} are per-order reasons that no "
                "order outcome carries"
            )
        # R11 P1-3: one verifier call yields at most ONE aggregate verdict; every other recorded
        # reason must be an individually observed order outcome. Two distinct unbacked
        # (set-level) diagnoses are mutually exclusive.
        unbacked_set = [r for r in self.gate1_ineligible_reasons if r not in carried]
        if len(unbacked_set) > 1:
            raise ValueError(
                f"replay_audit.gate1_ineligible_reasons {unbacked_set} record more than one "
                "aggregate diagnosis that no order outcome carries"
            )
        if self.markout_horizon_ns is not None and self.no_horizon_orders:
            raise ValueError(
                "replay_audit.markout_horizon_ns is set, so no order can be a no-horizon run"
            )
        return self

    def _count(self, pred: Any) -> int:
        return sum(1 for o in self.order_outcomes if pred(o))

    @property
    def orders_evaluated(self) -> int:
        return len(self.order_outcomes)

    @property
    def filled_orders(self) -> int:
        return self._count(lambda o: o.status == "filled")

    @property
    def unfilled_submitted_orders(self) -> int:
        return self._count(lambda o: o.status == "submitted_unfilled")

    @property
    def unsubmitted_orders(self) -> int:
        return self._count(lambda o: o.status == "unsubmitted")

    @property
    def gate1_ineligible_orders(self) -> int:
        return self._count(lambda o: not o.gate1_eligible)

    @property
    def engine_error_orders(self) -> int:
        return self._count(lambda o: o.engine_error)

    @property
    def end_of_data_orders(self) -> int:
        return self._count(lambda o: o.end_of_data)

    @property
    def missing_return_code_orders(self) -> int:
        return self._count(lambda o: o.missing_return_code)

    @property
    def shortened_horizon_orders(self) -> int:
        return self._count(lambda o: o.shortened_horizon)

    @property
    def invalid_horizon_book_orders(self) -> int:
        return self._count(lambda o: o.invalid_horizon_book)

    @property
    def no_horizon_orders(self) -> int:
        return self._count(lambda o: o.no_horizon)

    @property
    def failing_stages(self) -> list[str]:
        stages = {o.failing_stage for o in self.order_outcomes if o.failing_stage is not None}
        return [st for st in L1_REPLAY_STAGES if st in stages]

    @property
    def fixed_horizon_clean(self) -> bool:
        return bool(
            self.markout_horizon_ns is not None
            and self.set_gate1_eligible
            and self.order_outcomes
            and all(o.gate1_eligible for o in self.order_outcomes)
            and not self.gate1_ineligible_reasons
            and self.unsubmitted_orders == 0
            and not self.failing_stages
        )


class L1QueueMarkoutV2(BaseModel):
    """Rust hftbacktest L1 queue-markout execution receipt with explicit directional lineage."""

    model_config = ConfigDict(extra="forbid", strict=True)

    side: Literal["BUY", "SELL"]
    engine: str = Field(min_length=1)
    engine_version: str = Field(min_length=1)
    queue_model: str = Field(min_length=1)
    exchange_model: str = Field(min_length=1)
    latency_model: str = Field(min_length=1)
    passive_order_submitted: StrictBool
    markout_bps: float | None
    mean_markout_bps: float | None
    median_markout_bps: float | None
    coverage_ratio: float
    events_replayed: NonNegInt
    replay_audit: L1ReplayAuditV2

    @field_validator("coverage_ratio", mode="before")
    @classmethod
    def _val_ratio(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="ratio", ge=0.0, le=1.0)

    @field_validator("markout_bps", "mean_markout_bps", "median_markout_bps", mode="before")
    @classmethod
    def _val_markout(cls, v: Any) -> float | None:
        return _require_finite_float(v, field_name="markout_bps", allow_none=True)

    @model_validator(mode="after")
    def _validate_l1_consistency(self) -> L1QueueMarkoutV2:
        if self.passive_order_submitted is True and self.events_replayed < 1:
            raise ValueError(
                "L1 receipt cannot report passive_order_submitted=True with events_replayed == 0"
            )
        if self.passive_fills > 0 and self.events_replayed < 1:
            raise ValueError("L1 receipt cannot report filled orders with events_replayed == 0")
        if self.passive_order_submitted is not (self.orders_submitted >= 1):
            raise ValueError(
                "L1 receipt passive_order_submitted must equal (any filled or submitted-unfilled "
                "order in replay_audit.order_outcomes)"
            )
        return self

    @property
    def passive_fills(self) -> int:
        """R7 P1-4: the filled count is derived from the per-order outcome records."""
        return self.replay_audit.filled_orders

    @property
    def orders_submitted(self) -> int:
        return self.passive_fills + self.replay_audit.unfilled_submitted_orders

    @property
    def orders_evaluated(self) -> int:
        return self.replay_audit.orders_evaluated

    @property
    def fill_rate(self) -> float:
        sub = self.orders_submitted
        return self.passive_fills / sub if sub else 0.0

    @property
    def usable_replay_provenance(self) -> bool:
        """P1-7: concrete, non-placeholder replay provenance with positive coverage."""
        return bool(
            self.engine == L1_PROMOTED_ENGINE
            and re.fullmatch(L1_ENGINE_VERSION_PATTERN, self.engine_version) is not None
            and re.fullmatch(L1_QUEUE_MODEL_PATTERN, self.queue_model) is not None
            and self.exchange_model in L1_EXCHANGE_MODELS
            and re.fullmatch(L1_LATENCY_MODEL_PATTERN, self.latency_model) is not None
            and self.coverage_ratio > 0.0
        )


class CpcvSpecV2(BaseModel):
    """Canonical skfolio 8/3 CPCV (<=56 splits, <=21 OOS paths, 48-sample total_input_trades)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    n_groups: Literal[8] = 8
    n_test_groups: Literal[3] = 3
    n_oos_paths: Literal[21] = 21
    purge_observations: Literal[2] = 2
    embargo_observations: Literal[2] = 2
    purge_min_ns: NonNegInt
    embargo_min_ns: NonNegInt
    label_horizon_ns: NonNegInt
    refit_per_fold: StrictBool
    params_fitted: list[str]
    min_test_fold_obs_fraction: float
    cpcv_min_samples: Literal[48] = 48
    cpcv_min_samples_scope: Literal["total_input_trades"] = "total_input_trades"
    observed_splits: Annotated[StrictInt, Field(ge=0, le=_CPCV_8_3_MAX_SPLITS)]
    observed_oos_paths: Annotated[StrictInt, Field(ge=0, le=_CPCV_8_3_MAX_OOS_PATHS)]

    @model_validator(mode="before")
    @classmethod
    def _val_raw_cpcv_literals(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            for fld, expected in (
                ("n_groups", 8),
                ("n_test_groups", 3),
                ("n_oos_paths", 21),
                ("purge_observations", 2),
                ("embargo_observations", 2),
                ("cpcv_min_samples", 48),
            ):
                if fld in data:
                    _require_exact_int(data[fld], expected=expected, path=f"$.cpcv.{fld}")
        return data

    @field_validator("min_test_fold_obs_fraction", mode="before")
    @classmethod
    def _val_fold_frac(cls, v: Any) -> float:
        return _require_finite_float_strict(
            v, field_name="min_test_fold_obs_fraction", ge=0.0, le=_CPCV_8_3_MAX_TEST_FRAC
        )

    @model_validator(mode="after")
    def _validate_split_path_partition(self) -> CpcvSpecV2:
        # P1-8: each 8/3 split fills n_test_groups (3) held-out group slots and every completed
        # OOS path needs n_groups (8) of them (skfolio `n_splits * n_test_folds ==
        # n_paths * n_folds`), so completed paths can never exceed floor(3 * splits / 8).
        if self.n_groups * self.observed_oos_paths > self.n_test_groups * self.observed_splits:
            raise ValueError(
                f"Fail-closed CPCV invariant: {self.observed_oos_paths} completed OOS paths "
                f"require >= ceil(8 * paths / 3) splits, got {self.observed_splits}"
            )
        return self


class FalsificationCostBlockV2(BaseModel):
    """R6 F8: the Gate-6 HAC statistic is stored as its excess over the study hurdle
    (`hac_t_minus_hlz_hurdle`, hac_t = thresholds.hlz_t_hurdle + excess); the hurdle itself is
    stored once, in `thresholds`, and bound exactly to K.

    Per-leg 1x/2x falsification stats distinguishing Gate-5 arch SPA from Gate-6 HAC."""

    model_config = ConfigDict(extra="forbid", strict=True)

    sharpe: float
    sharpe_unit: Literal["PER_TRADE"] = "PER_TRADE"
    n_obs: NonNegInt
    skew: float | None
    kurtosis: float | None
    dsr: float
    dsr_trial_variance: float
    dsr_trial_variance_source: str = Field(min_length=1)
    sr_trials_std: float
    min_trl_obs_ratio: float | None
    min_trl_unit: Literal["FRACTION_OF_N_OBS"] = "FRACTION_OF_N_OBS"
    pbo: float | None
    pbo_method: Literal["cpcv_split_mean_return_rank_ml4t"] = "cpcv_split_mean_return_rank_ml4t"
    spa_p_consistent: float
    spa_p_upper: float
    spa_variance_estimator: Literal["arch_kernel_lrv_stationary_bootstrap"] = (
        "arch_kernel_lrv_stationary_bootstrap"
    )
    spa_bootstrap: Literal["stationary"] = "stationary"
    spa_block_size: Literal[2] = 2
    spa_reps: Literal[300] = 300
    spa_seed: Literal[42] = 42
    hac_t_minus_hlz_hurdle: float
    hac_lags: PosInt
    cost_bps_per_side: str
    cost_bps_round_trip: str
    cost_table_source: str = Field(min_length=1)
    borrow_cost_bps: None = None
    locate_model: Literal["UNMODELED"] = "UNMODELED"
    fill_assumption: str = Field(min_length=1)
    halt_handling: str = Field(min_length=1)
    gap_through_stop_handling: str = Field(min_length=1)

    @property
    def min_trl(self) -> float | None:
        if self.min_trl_obs_ratio is None:
            return None
        return float(self.min_trl_obs_ratio) * float(self.n_obs)

    @field_validator("sharpe", "hac_t_minus_hlz_hurdle", mode="before")
    @classmethod
    def _val_finite(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="stat_value")

    @field_validator("skew", "kurtosis", mode="before")
    @classmethod
    def _val_moment(cls, v: Any) -> float | None:
        return _require_finite_float(v, field_name="moment", allow_none=True)

    @field_validator("dsr", "spa_p_consistent", "spa_p_upper", mode="before")
    @classmethod
    def _val_prob(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="probability", ge=0.0, le=1.0)

    @field_validator("pbo", mode="before")
    @classmethod
    def _val_pbo(cls, v: Any) -> float | None:
        return _require_finite_float(v, field_name="pbo", allow_none=True, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _val_raw_fals_literals(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            for fld, expected in (("spa_block_size", 2), ("spa_reps", 300), ("spa_seed", 42)):
                if fld in data:
                    _require_exact_int(data[fld], expected=expected, path=f"$.falsification.{fld}")
            if "borrow_cost_bps" in data and data["borrow_cost_bps"] is not None:
                raise ValueError(f"Expected null borrow_cost_bps, got {data['borrow_cost_bps']!r}")
        return data

    @field_validator("dsr_trial_variance", mode="before")
    @classmethod
    def _val_pos_float(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="dsr_trial_variance", gt=0.0)

    @field_validator("sr_trials_std", mode="before")
    @classmethod
    def _val_nonneg_float(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="sr_trials_std", ge=0.0)

    @field_validator("min_trl_obs_ratio", mode="before")
    @classmethod
    def _val_min_trl_ratio(cls, v: Any) -> float | None:
        return _require_finite_float(v, field_name="min_trl_obs_ratio", allow_none=True, ge=0.0)

    @field_validator("cost_bps_per_side", "cost_bps_round_trip", mode="before")
    @classmethod
    def _val_cost_dec(cls, v: Any) -> str:
        return _require_decimal_str(v, field_name="cost_bps")

    @model_validator(mode="after")
    def _validate_costs(self) -> FalsificationCostBlockV2:
        per_side = Decimal(self.cost_bps_per_side)
        round_trip = Decimal(self.cost_bps_round_trip)
        if per_side <= Decimal("0") or round_trip != Decimal("2") * per_side:
            raise ValueError(
                f"Invalid cost_bps bounds: require per_side > 0 and round_trip == 2*per_side, "
                f"got per_side={per_side}, round_trip={round_trip}"
            )
        return self


class SixGateBooleansV2(BaseModel):
    """Fail-closed 6-gate boolean vector."""

    model_config = ConfigDict(extra="forbid", strict=True)

    gate1: StrictBool
    gate2: StrictBool
    gate3: StrictBool
    gate4: StrictBool
    gate5: StrictBool
    gate6: StrictBool
    all_passed: StrictBool

    @model_validator(mode="after")
    def _validate_conjunction(self) -> SixGateBooleansV2:
        expected = bool(
            self.gate1 and self.gate2 and self.gate3 and self.gate4 and self.gate5 and self.gate6
        )
        if self.all_passed is not expected:
            raise ValueError(
                f"gates.all_passed ({self.all_passed}) must equal logical AND of gate1..gate6 "
                f"({expected})"
            )
        return self


class DecimalRiskInvariantsV2(BaseModel):
    """Exact Decimal-string risk invariants matching immutable src/tier0_sota/risk.py."""

    model_config = ConfigDict(extra="forbid", strict=True)

    stop_distance_unit: Literal["USD_PER_SHARE"] = "USD_PER_SHARE"
    stop_frac: str
    max_session_drawdown_pct: str
    protective_exit_rate_reserve_pct: str = "0.1000"

    @field_validator(
        "stop_frac",
        "max_session_drawdown_pct",
        "protective_exit_rate_reserve_pct",
        mode="before",
    )
    @classmethod
    def _val_dec(cls, v: Any) -> str:
        return _require_decimal_str(v, field_name="risk_invariant_decimal")

    @model_validator(mode="after")
    def _validate_risk_bounds(self) -> DecimalRiskInvariantsV2:
        sf = Decimal(self.stop_frac)
        dd = Decimal(self.max_session_drawdown_pct)
        res = Decimal(self.protective_exit_rate_reserve_pct)
        if not (Decimal("0") < sf <= _RISK_MAX_STOP_LOSS_PCT):
            raise ValueError(
                f"stop_frac must satisfy 0 < stop_frac <= {_RISK_MAX_STOP_LOSS_PCT}, got {sf}"
            )
        if not (-_RISK_DAILY_DRAWDOWN_BREAKER_PCT <= dd < Decimal("0")):
            raise ValueError(
                f"max_session_drawdown_pct must satisfy "
                f"-{_RISK_DAILY_DRAWDOWN_BREAKER_PCT} <= dd < 0, got {dd}"
            )
        if not (
            _RISK_MIN_EXIT_RATE_RESERVE_FRACTION <= res <= _RISK_MAX_EXIT_RATE_RESERVE_FRACTION
        ):
            raise ValueError(
                f"protective_exit_rate_reserve_pct must satisfy "
                f"[{_RISK_MIN_EXIT_RATE_RESERVE_FRACTION}, "
                f"{_RISK_MAX_EXIT_RATE_RESERVE_FRACTION}], got {res}"
            )
        return self


class StressRegimesV2(BaseModel):
    """Macro stress regime block (UNAVAILABLE_NO_FIT_VINTAGE allowed until FIT vintage exists)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["AVAILABLE", "UNAVAILABLE_NO_FIT_VINTAGE"]
    vixcls_vintage: str | None = None
    baml_hy_oas_vintage: str | None = None
    regimes: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _val_finite_regimes(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            _assert_finite_wire_tree(data, path="$.stress_regimes")
        return data


class EmpiricalBayesCalibrationV2(BaseModel):
    """Empirical-Bayes scarcity shrinkage calibration metadata (ADR-0041)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    k_prior: PosInt = 15
    min_events: PosInt = 8
    thin_history_max_scale: str = "0.50"
    applied: StrictBool = True

    @field_validator("thin_history_max_scale", mode="before")
    @classmethod
    def _val_scale(cls, v: Any) -> str:
        val = _require_decimal_str(v, field_name="thin_history_max_scale")
        dec = Decimal(val)
        if not (Decimal("0") < dec <= Decimal("1")):
            raise ValueError(f"thin_history_max_scale must be in (0, 1], got {dec}")
        return val


class MapieShadowBlockV2(BaseModel):
    """Conformal prediction shift-monitoring block (mapie 1.6.0 SHADOW_ONLY)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    engine: Literal["mapie"] = "mapie"
    version: str = Field(default="1.6.0", min_length=1)
    mode: Literal["SHADOW_ONLY"] = "SHADOW_ONLY"
    harmful_shift_detected: StrictBool
    coverage_target: float | None = None
    empirical_coverage: float | None = None

    @field_validator("coverage_target", "empirical_coverage", mode="before")
    @classmethod
    def _val_cov(cls, v: Any) -> float | None:
        return _require_finite_float(v, field_name="coverage", allow_none=True, ge=0.0, le=1.0)


class LegEvaluationV2(BaseModel):
    """Single directional leg entry (LONG, SHORT, or COMBINED) inside legs.<kind>.<direction>."""

    model_config = ConfigDict(extra="forbid", strict=True)

    definition_id: str = Field(min_length=1)
    source_sha256: str
    params_sha256: str
    truth_definition_id: str | None = None
    timeframes: list[str] = Field(min_length=1)
    bar_source: str = Field(min_length=1)
    all_triggers_scored: StrictBool
    by_trigger_timeframe: dict[str, NonNegInt]
    causality_counts: CausalityCountsV2
    gate1_wrapper: Gate1WrapperV2
    l1: L1QueueMarkoutV2 | None
    cpcv: CpcvSpecV2
    falsification_1x: FalsificationCostBlockV2
    falsification_2x: FalsificationCostBlockV2
    gates: SixGateBooleansV2
    risk_invariants: DecimalRiskInvariantsV2
    early_entry_control: dict[str, Any] | None = None
    stress_regimes: StressRegimesV2
    eb_calibration: EmpiricalBayesCalibrationV2
    shadow: MapieShadowBlockV2
    joint_spa_member_1x: StrictBool
    joint_spa_member_2x: StrictBool
    promotion_eligible: StrictBool

    @model_validator(mode="before")
    @classmethod
    def _val_finite_leg(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            _assert_finite_wire_tree(data, path="$.leg")
        return data

    @field_validator("source_sha256", "params_sha256", mode="before")
    @classmethod
    def _val_hashes(cls, v: Any) -> str:
        return _require_sha256_hex_strict(v, field_name="leg_sha256")

    @model_validator(mode="after")
    def _validate_leg_invariants(self) -> LegEvaluationV2:
        if any(not isinstance(tf, str) or not tf for tf in self.timeframes):
            raise ValueError("timeframes must contain non-empty strings")
        c1_side = Decimal(self.falsification_1x.cost_bps_per_side)
        c2_side = Decimal(self.falsification_2x.cost_bps_per_side)
        c1_rt = Decimal(self.falsification_1x.cost_bps_round_trip)
        c2_rt = Decimal(self.falsification_2x.cost_bps_round_trip)
        if c1_side < _MIN_PINNED_1X_COST_BPS_PER_SIDE:
            raise ValueError(
                f"Fail-closed 1x cost invariant: falsification_1x.cost_bps_per_side "
                f"({c1_side} bps) must be >= pinned cost floor "
                f"({_MIN_PINNED_1X_COST_BPS_PER_SIDE} bps)"
            )
        if c2_side < Decimal("2") * c1_side or c2_rt < Decimal("2") * c1_rt:
            raise ValueError(
                f"Fail-closed 2x cost invariant: falsification_2x costs "
                f"({c2_side}/{c2_rt} bps) must be >= 2x falsification_1x costs "
                f"({c1_side}/{c1_rt} bps)"
            )
        if self.falsification_1x.cost_table_source != self.falsification_2x.cost_table_source:
            raise ValueError(
                "Fail-closed cost table invariant: falsification_1x.cost_table_source "
                f"({self.falsification_1x.cost_table_source!r}) != "
                f"falsification_2x.cost_table_source "
                f"({self.falsification_2x.cost_table_source!r})"
            )
        self._validate_gate1_evidence()
        if self.gates.gate3 and not (
            1 <= self.cpcv.observed_splits <= _CPCV_8_3_MAX_SPLITS
            and 16 <= self.cpcv.observed_oos_paths <= _CPCV_8_3_MAX_OOS_PATHS
            and _CPCV_8_3_MIN_TEST_FRAC
            <= self.cpcv.min_test_fold_obs_fraction
            <= _CPCV_8_3_MAX_TEST_FRAC
        ):
            raise ValueError(
                "Fail-closed CPCV invariant: gates.gate3=True requires 1<=splits<=56, "
                "16<=paths<=21, and 0.25<=min_test_fold_obs_fraction<=0.375"
            )
        if self.shadow.harmful_shift_detected and self.promotion_eligible:
            raise ValueError(
                "Fail-closed shadow invariant: harmful_shift_detected=True blocks promotion"
            )
        if self.causality_counts.total_violations > 0 and self.promotion_eligible:
            raise ValueError("Fail-closed PIT invariant: causality violations > 0 blocks promotion")
        if self.promotion_eligible and not self.causality_counts.has_complete_coverage:
            raise ValueError(
                "Fail-closed PIT invariant: incomplete causal check coverage blocks promotion"
            )
        if not self.gates.all_passed and self.promotion_eligible:
            raise ValueError("Fail-closed 6-gate invariant: all_passed=False blocks promotion")
        if self.promotion_eligible:
            # NB-1: a promoted leg must have scored every trigger (positive per-timeframe counts).
            if self.all_triggers_scored is not True:
                raise ValueError(
                    "Fail-closed trigger invariant: promotion requires all_triggers_scored"
                )
            if not self.by_trigger_timeframe or any(
                int(v) < 1 for v in self.by_trigger_timeframe.values()
            ):
                raise ValueError(
                    "Fail-closed trigger invariant: promotion requires non-empty "
                    "by_trigger_timeframe with positive scored counts"
                )
            if not (self.joint_spa_member_1x and self.joint_spa_member_2x):
                raise ValueError(
                    "Fail-closed joint SPA invariant: a promoted cell must be a joint SPA panel "
                    "member at both 1x and 2x costs"
                )
        return self

    def _validate_gate1_evidence(self) -> None:
        """Directional (LONG/SHORT) Gate 1: a passing wrapper needs a fully valid receipt."""
        l1 = self.l1
        l1_valid = bool(
            l1 is not None
            and l1.passive_order_submitted is True
            and l1.passive_fills > 0
            and l1.events_replayed >= 1
            and l1.passive_fills >= self.gate1_wrapper.min_l1_fills
            and l1.fill_rate > 0.0
            and l1.markout_bps is not None
            and math.isfinite(l1.markout_bps)
            and l1.markout_bps >= self.gate1_wrapper.markout_floor_bps
            and (
                l1.mean_markout_bps is None
                or l1.mean_markout_bps >= self.gate1_wrapper.markout_floor_bps
            )
            and l1.usable_replay_provenance
            and l1.replay_audit.fixed_horizon_clean
        )
        if not l1_valid and (self.gate1_wrapper.passed or self.gates.gate1):
            raise ValueError(
                "Fail-closed Gate 1 violation: absent or invalid L1 (counts, markout, replay "
                "provenance/coverage, or fixed-horizon three-call audit) cannot pass Gate 1"
            )


class CombinedLegEvaluationV2(LegEvaluationV2):
    """COMBINED leg: no own L1 receipt; Gate 1 is derived from the LONG and SHORT receipts.

    Storing COMBINED fills/events once (as the sum of the two directional receipts) keeps every
    count authoritative and Draft 2020-12 enforceable without unlinked duplicate integers.
    """

    @model_validator(mode="after")
    def _validate_no_combined_receipt(self) -> CombinedLegEvaluationV2:
        if self.l1 is not None:
            raise ValueError(
                "Fail-closed directional L1 invariant: COMBINED stores no own L1 receipt "
                "(l1 must be null; counts derive from the LONG and SHORT receipts)"
            )
        return self

    def _validate_gate1_evidence(self) -> None:
        return None


class LegKindMatrixV2(BaseModel):
    """Per-kind directional matrix requiring independent LONG, SHORT, and COMBINED legs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    LONG: LegEvaluationV2
    SHORT: LegEvaluationV2
    COMBINED: CombinedLegEvaluationV2

    @model_validator(mode="after")
    def _validate_combined_constituents(self) -> LegKindMatrixV2:
        if self.LONG.l1 is not None and self.LONG.l1.side != "BUY":
            raise ValueError(
                f"Fail-closed directional L1 invariant: LONG.l1.side must be 'BUY', "
                f"got {self.LONG.l1.side!r}"
            )
        if self.SHORT.l1 is not None and self.SHORT.l1.side != "SELL":
            raise ValueError(
                f"Fail-closed directional L1 invariant: SHORT.l1.side must be 'SELL', "
                f"got {self.SHORT.l1.side!r}"
            )
        both = bool(self.LONG.gates.gate1 and self.SHORT.gates.gate1)
        if self.COMBINED.gates.gate1 is not both:
            raise ValueError(
                "Fail-closed directional Gate 1 invariant: COMBINED.gates.gate1 must equal "
                "LONG.gates.gate1 AND SHORT.gates.gate1 (derived from the BUY and SELL receipts)"
            )
        return self

    @property
    def combined_passive_fills(self) -> int:
        return sum(leg.l1.passive_fills for leg in (self.LONG, self.SHORT) if leg.l1 is not None)

    @property
    def combined_events_replayed(self) -> int:
        return sum(leg.l1.events_replayed for leg in (self.LONG, self.SHORT) if leg.l1 is not None)


class UnifiedSotaBacktestManifestV2(BaseModel):
    """Canonical `tier0.unified-sota-backtest-manifest.v2` fail-closed manifest contract."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal["tier0.unified-sota-backtest-manifest.v2"]
    # All 9 BacktestRunManifestV1 provenance field names reused verbatim (zero aliases):
    study_id: str = Field(min_length=1)
    git_commit: str
    risk_kernel_sha256: str
    prereg_sha256: str | None = None
    dataset_digest: str = Field(min_length=64, max_length=64)
    catalog_snapshot_sha256: str | None = None
    cost_table_sha256: str
    split_config: SplitConfigV2
    n_trials_cumulative: Annotated[StrictInt, Field(ge=0, le=MAX_SUPPORTED_CUMULATIVE_TRIALS)]

    # Required top-level PIT & provenance fields:
    window: Literal["FIT", "HOLDOUT"]
    synthetic: StrictBool
    promotion_eligible: StrictBool
    run_seq: PosInt
    generated_at_ns: PosInt
    producer_id: str = Field(min_length=1)
    universe_sha256: str
    universe_selected_at_ns: PosInt
    parent_manifest_sha256: str | None = None
    fit_start_ns: Literal[1704067200000000000]
    fit_end_ns: Literal[1790899199999999999]
    holdout_start_ns: Literal[1790899200000000000]
    holdout_end_ns: Literal[1792108799999999999]
    wall_ns: Literal[1792108799999999999]
    max_input_ts_ns: NonNegInt
    max_label_end_ns: NonNegInt
    mtf_asof_lag_ns: NonNegInt
    holdout_rows_accessed: NonNegInt
    # NB-1: Producers MUST serialize exact JSON integer `0` (never float `0.0`).
    post_wall_rows_accessed: Literal[0]
    live_execution_enabled: Literal[False]
    offline_attestation: OfflineAttestationV2
    thresholds: ManifestV2Thresholds
    joint_spa: JointSpaV2
    legs: dict[str, LegKindMatrixV2]
    manifest_sha256: str

    # Optional Dagster control-plane companion sections (backward-compatible with live/performance):
    generated_at_utc: str | None = None
    prewall_cutoff_iso: str | None = None
    zero_custom_html_js: StrictBool | None = None
    zero_crypto: StrictBool | None = None
    paper_only: StrictBool | None = None
    risk_kernel_sha256_match: StrictBool | None = None
    conviction_leverage_dossier: dict[str, Any] | None = None
    nautilus_v2: dict[str, Any] | None = None
    quantconnect_lean: dict[str, Any] | None = None
    tradingview_official_v4: dict[str, Any] | None = None
    upstream_control_planes: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _validate_raw_wire_contract(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            _assert_strict_wire_manifest_v2(data, require_manifest_sha256=True)
        return data

    @field_validator("git_commit", mode="before")
    @classmethod
    def _val_git_commit(cls, v: Any) -> str:
        return _require_sha1_hex(v, field_name="git_commit")

    @field_validator("prewall_cutoff_iso", mode="before")
    @classmethod
    def _val_prewall_cutoff_iso(cls, v: Any) -> str | None:
        return _require_prewall_iso_date(v, field_name="prewall_cutoff_iso", allow_none=True)

    @field_validator(
        "risk_kernel_sha256",
        "dataset_digest",
        "cost_table_sha256",
        "universe_sha256",
        "manifest_sha256",
        mode="before",
    )
    @classmethod
    def _val_required_sha256(cls, v: Any) -> str:
        return _require_sha256_hex_strict(v, field_name="required_sha256")

    @field_validator(
        "prereg_sha256",
        "catalog_snapshot_sha256",
        "parent_manifest_sha256",
        mode="before",
    )
    @classmethod
    def _val_optional_sha256(cls, v: Any) -> str | None:
        return _require_sha256_hex(v, field_name="optional_sha256", allow_none=True)

    @model_validator(mode="after")
    def _validate_manifest_invariants(self) -> UnifiedSotaBacktestManifestV2:
        if self.cost_table_sha256 not in CANONICAL_COST_SCHEDULES_V2:
            raise ValueError(
                f"Untrusted cost_table_sha256 ({self.cost_table_sha256!r}): must match a pinned "
                f"canonical cost schedule ({sorted(CANONICAL_COST_SCHEDULES_V2)})"
            )
        exp_1x_side, exp_1x_rt, exp_2x_side, exp_2x_rt = CANONICAL_COST_SCHEDULES_V2[
            self.cost_table_sha256
        ]
        if not (PREWALL_FIT_START_UTC_NS <= self.universe_selected_at_ns <= PREWALL_FIT_MAX_UTC_NS):
            raise ValueError(
                f"universe_selected_at_ns ({self.universe_selected_at_ns}) must lie within "
                f"canonical FIT window [{PREWALL_FIT_START_UTC_NS}, {PREWALL_FIT_MAX_UTC_NS}]"
            )
        if self.risk_kernel_sha256_match is not None:
            actual_match = self.risk_kernel_sha256 == EXPECTED_RISK_SHA256
            if self.risk_kernel_sha256_match is not actual_match:
                raise ValueError(
                    f"risk_kernel_sha256_match ({self.risk_kernel_sha256_match}) contradicts "
                    f"risk_kernel_sha256 ({self.risk_kernel_sha256})"
                )

        if self.window == "FIT":
            if self.holdout_rows_accessed != 0:
                raise ValueError(
                    f"FIT window forbids holdout access (holdout_rows_accessed="
                    f"{self.holdout_rows_accessed})"
                )
            if not (PREWALL_FIT_START_UTC_NS <= self.max_input_ts_ns <= PREWALL_FIT_MAX_UTC_NS):
                raise ValueError(
                    "FIT window requires fit_start_ns <= max_input_ts_ns <= fit_end_ns"
                )
            if not (PREWALL_FIT_START_UTC_NS <= self.max_label_end_ns <= PREWALL_FIT_MAX_UTC_NS):
                raise ValueError(
                    "FIT window requires fit_start_ns <= max_label_end_ns <= fit_end_ns"
                )
        else:
            if self.parent_manifest_sha256 is None:
                raise ValueError("HOLDOUT window requires non-null parent_manifest_sha256")
            if self.holdout_rows_accessed < 1:
                raise ValueError(
                    "HOLDOUT window requires holdout_rows_accessed >= 1 "
                    "(cannot claim HOLDOUT with zero HOLDOUT rows)"
                )
            if not (PREWALL_HOLDOUT_START_UTC_NS <= self.max_input_ts_ns <= PREWALL_WALL_UTC_NS):
                raise ValueError(
                    "HOLDOUT window requires holdout_start_ns <= max_input_ts_ns <= holdout_end_ns"
                )
            if not (PREWALL_HOLDOUT_START_UTC_NS <= self.max_label_end_ns <= PREWALL_WALL_UTC_NS):
                raise ValueError(
                    "HOLDOUT window requires holdout_start_ns <= max_label_end_ns <= holdout_end_ns"
                )

        if not self.synthetic and self.prereg_sha256 is None:
            raise ValueError("Admitted non-synthetic runs require non-null prereg_sha256")
        if self.synthetic and self.promotion_eligible:
            raise ValueError("Synthetic runs cannot be promotion_eligible")

        th = self.thresholds
        canonical_hlz = _canonical_hlz_t_hurdle(self.n_trials_cumulative)
        if th.hlz_t_hurdle != canonical_hlz:
            raise ValueError(
                f"thresholds.hlz_t_hurdle ({th.hlz_t_hurdle!r}) must equal exact canonical HLZ "
                f"hurdle ({canonical_hlz!r}) for n_trials_cumulative={self.n_trials_cumulative}"
            )
        any_harmful_shift = False
        any_causality_violation = False
        any_kind_fully_promoted = False
        for kind, matrix in self.legs.items():
            for direction, leg in (
                ("LONG", matrix.LONG),
                ("SHORT", matrix.SHORT),
                ("COMBINED", matrix.COMBINED),
            ):
                loc = f"legs.{kind}.{direction}"
                f1, f2 = leg.falsification_1x, leg.falsification_2x
                if (
                    f1.cost_bps_per_side != exp_1x_side
                    or f1.cost_bps_round_trip != exp_1x_rt
                    or f2.cost_bps_per_side != exp_2x_side
                    or f2.cost_bps_round_trip != exp_2x_rt
                ):
                    raise ValueError(
                        f"{loc} charged costs (1x={f1.cost_bps_per_side}/{f1.cost_bps_round_trip}, "
                        f"2x={f2.cost_bps_per_side}/{f2.cost_bps_round_trip}) do not match "
                        f"pinned cost_table_sha256 schedule "
                        f"(1x={exp_1x_side}/{exp_1x_rt}, 2x={exp_2x_side}/{exp_2x_rt})"
                    )
                if leg.gate1_wrapper.min_l1_fills != th.gate1_min_l1_fills:
                    raise ValueError(
                        f"{loc}.gate1_wrapper.min_l1_fills ({leg.gate1_wrapper.min_l1_fills}) "
                        f"must equal thresholds.gate1_min_l1_fills ({th.gate1_min_l1_fills})"
                    )
                if (
                    direction != "COMBINED"
                    and leg.gates.gate1
                    and (
                        leg.l1 is None
                        or leg.l1.passive_order_submitted is not True
                        or leg.l1.passive_fills < th.gate1_min_l1_fills
                        or leg.l1.events_replayed < 1
                        or leg.l1.fill_rate <= 0.0
                        or leg.l1.markout_bps is None
                        or leg.l1.markout_bps < -20.0
                        or (leg.l1.mean_markout_bps is not None and leg.l1.mean_markout_bps < -20.0)
                    )
                ):
                    raise ValueError(
                        f"{loc}.gates.gate1=True contradicts L1 receipt or study thresholds"
                    )
                if leg.gates.gate2 and not (
                    f1.n_obs >= 16 and f2.n_obs >= 16 and f1.sharpe > 0.0 and f2.sharpe > 0.0
                ):
                    raise ValueError(
                        f"{loc}.gates.gate2=True contradicts 1x/2x n_obs or positive sharpe"
                    )
                if leg.gates.gate3 and not (
                    f1.n_obs >= 48
                    and f2.n_obs >= 48
                    and 16 <= leg.cpcv.observed_oos_paths <= _CPCV_8_3_MAX_OOS_PATHS
                    and 1 <= leg.cpcv.observed_splits <= _CPCV_8_3_MAX_SPLITS
                    and _CPCV_8_3_MIN_TEST_FRAC
                    <= leg.cpcv.min_test_fold_obs_fraction
                    <= _CPCV_8_3_MAX_TEST_FRAC
                ):
                    raise ValueError(f"{loc}.gates.gate3=True contradicts CPCV sample/path floor")
                if leg.gates.gate4:
                    for cost_lbl, fb in (("1x", f1), ("2x", f2)):
                        if (
                            fb.dsr < 0.95
                            or fb.min_trl_obs_ratio is None
                            or fb.min_trl_obs_ratio > 1.0
                            or fb.pbo is None
                            or fb.pbo >= 0.50
                        ):
                            raise ValueError(
                                f"{loc}.gates.gate4=True contradicts falsification_{cost_lbl} "
                                f"DSR/MinTRL/PBO against study thresholds"
                            )
                if leg.gates.gate5:
                    for cost_lbl, fb in (("1x", f1), ("2x", f2)):
                        if fb.spa_p_consistent >= th.spa_alpha or fb.spa_p_upper >= th.spa_alpha:
                            raise ValueError(
                                f"{loc}.gates.gate5=True contradicts falsification_{cost_lbl} "
                                f"SPA p-values against study thresholds.spa_alpha "
                                f"({th.spa_alpha})"
                            )
                if leg.gates.gate6:
                    for cost_lbl, fb in (("1x", f1), ("2x", f2)):
                        if fb.hac_t_minus_hlz_hurdle < 0.0:
                            raise ValueError(
                                f"{loc}.gates.gate6=True contradicts falsification_{cost_lbl} "
                                f"HAC excess over the canonical HLZ hurdle "
                                f"({fb.hac_t_minus_hlz_hurdle!r} < 0; hurdle {canonical_hlz!r})"
                            )

            leg_entries = (matrix.LONG, matrix.SHORT, matrix.COMBINED)
            if any(leg.shadow.harmful_shift_detected for leg in leg_entries):
                any_harmful_shift = True
            if any(leg.causality_counts.total_violations > 0 for leg in leg_entries):
                any_causality_violation = True
            if all(leg.promotion_eligible for leg in leg_entries):
                any_kind_fully_promoted = True

        if any_harmful_shift and self.promotion_eligible:
            raise ValueError(
                "Fail-closed shadow invariant: harmful_shift_detected=True in any leg blocks "
                "manifest promotion_eligible"
            )
        if any_causality_violation and self.promotion_eligible:
            raise ValueError(
                "Fail-closed PIT invariant: causality violation in any leg blocks "
                "manifest promotion_eligible"
            )
        if self.promotion_eligible:
            if self.n_trials_cumulative < 1:
                raise ValueError("promotion_eligible=True requires n_trials_cumulative >= 1")
            if self.n_trials_cumulative > HLZ_EXACT_SCHEMA_MAX_K:
                raise ValueError(
                    f"promotion_eligible=True requires n_trials_cumulative <= "
                    f"{HLZ_EXACT_SCHEMA_MAX_K} (exact HLZ hurdle binding in every interface)"
                )
            if self.risk_kernel_sha256 != EXPECTED_RISK_SHA256:
                raise ValueError("promotion_eligible=True requires immutable risk_kernel_sha256")
            if self.prereg_sha256 is None:
                raise ValueError("promotion_eligible=True requires non-null prereg_sha256")
            if not self.legs or not any_kind_fully_promoted:
                raise ValueError(
                    "promotion_eligible=True requires at least one leg kind with LONG, SHORT, "
                    "and COMBINED all promotion_eligible=True"
                )
            for cost_lbl, jblock in (
                ("1x", self.joint_spa.cost_1x),
                ("2x", self.joint_spa.cost_2x),
            ):
                if (
                    self.joint_spa_n_models(cost_lbl) < 1
                    or jblock.spa_n_dates < 1
                    or jblock.spa_p_upper is None
                    or jblock.spa_p_upper >= th.spa_alpha
                ):
                    raise ValueError(
                        f"promotion_eligible=True requires passing joint_spa.{cost_lbl} "
                        f"(n_models>=1, n_dates>=1, p_lower<=p_consistent<=p_upper < "
                        f"{th.spa_alpha})"
                    )
        return self

    def joint_spa_cell_ids(self, cost: Literal["1x", "2x"]) -> list[str]:
        """Distinct joint SPA panel cells derived from per-leg membership (stored once)."""
        attr = "joint_spa_member_1x" if cost == "1x" else "joint_spa_member_2x"
        return [
            f"{kind}:{direction}"
            for kind, matrix in self.legs.items()
            for direction, leg in (
                ("LONG", matrix.LONG),
                ("SHORT", matrix.SHORT),
                ("COMBINED", matrix.COMBINED),
            )
            if getattr(leg, attr) is True
        ]

    def joint_spa_n_models(self, cost: Literal["1x", "2x"]) -> int:
        return len(self.joint_spa_cell_ids(cost))


def _l1_order_outcome(order: Any, verdict: tuple[bool, str | None]) -> dict[str, Any]:
    """Reduce ONE unmodified per-order receipt and its shared-verifier verdict to a wire record."""
    o: Mapping[str, Any] = order if isinstance(order, Mapping) else {}
    ok, reason = verdict
    filled = o.get("passive_filled") is True
    submitted = o.get("passive_order_submitted") is True
    rc_keys = ("initial_elapse_rc", "order_submit_rc", "final_elapse_rc")
    codes = [(stage, o.get(key)) for stage, key in zip(L1_REPLAY_STAGES, rc_keys, strict=True)]
    failing_stage: str | None = None
    engine_err = eod = False
    # R9 P1-3: the same strict-int code test as the shared verifier (`bool` is never a code).
    present = [isinstance(rc, int) and not isinstance(rc, bool) for _st, rc in codes]
    for (stage, rc), ok_code in zip(codes, present, strict=True):
        if not ok_code or rc == 0:
            continue
        failing_stage = failing_stage or stage
        if rc == 1 and stage != "order_submission":
            eod = True
        else:
            engine_err = True
    horizon = o.get("markout_horizon_ns")
    # R7 P2-2: only strict positive integers are horizons (unhashable or malformed values are
    # recorded as no-horizon here and keep their primary `invalid_markout_horizon` reason).
    has_horizon = type(horizon) is int and horizon >= 1
    req_end, clock_end = o.get("requested_horizon_end_ns"), o.get("replay_clock_end_ns")
    shortened = has_horizon and not (
        type(req_end) is int and type(clock_end) is int and clock_end >= req_end
    )
    bid, ask = o.get("horizon_best_bid"), o.get("horizon_best_ask")
    try:
        book_ok = bool(
            isinstance(bid, (int, float))
            and isinstance(ask, (int, float))
            and not isinstance(bid, bool)
            and not isinstance(ask, bool)
            and math.isfinite(float(bid))
            and math.isfinite(float(ask))
            and 0.0 < float(bid) <= float(ask)
        )
    except (OverflowError, ValueError, TypeError):
        book_ok = False
    return {
        "status": "filled" if filled else ("submitted_unfilled" if submitted else "unsubmitted"),
        "gate1_eligible": bool(ok),
        "ineligible_reason": None if ok else str(reason),
        "failing_stage": failing_stage,
        "engine_error": engine_err,
        "end_of_data": eod,
        "missing_return_code": not all(present),
        "shortened_horizon": bool(shortened),
        "invalid_horizon_book": bool(has_horizon and not book_ok),
        "no_horizon": not has_horizon,
    }


def build_l1_replay_audit_v2(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Project a research hftbacktest receipt onto the manifest v2 `l1.replay_audit` block.

    Accepts aggregate receipts (`evaluate_hftbacktest_multi_order_markout`, carrying
    `order_receipts`) or single-order receipts (`evaluate_hftbacktest_queue_markout`). The shared
    `tier0_sota.research.verify_gate1_fixed_horizon_eligibility` validator runs on EVERY
    unmodified order receipt (R7 P2-1) and on the full receipt; each order becomes one
    `order_outcomes` record (R7 P1-4), and every distinct per-order reason plus the set-level
    reason is retained. Non-mapping order entries are kept as ineligible unsubmitted records,
    never dropped, so a clean wire audit can never be produced from failing evidence.
    """
    from tier0_sota.research import verify_gate1_fixed_horizon_eligibility as _verify

    orders_raw = receipt.get("order_receipts")
    is_single = not (isinstance(orders_raw, Sequence) and not isinstance(orders_raw, (str, bytes)))
    orders: list[Any] = [receipt] if is_single else list(orders_raw)
    # R10 P1-3: an entry carrying its own `order_receipts` is an aggregate, never one order; it is
    # malformed per-order evidence (`missing_replay_evidence`), exactly as the set verifier sees it.
    verdicts = [
        _verify(receipt)
        if is_single
        else (_verify(o) if isinstance(o, Mapping) and "order_receipts" not in o else None)
        for o in orders
    ]
    # R10 P1-3: a set-only verdict on one order entry (e.g. a nested aggregate standing in for an
    # order) is not an individual order's reason; that entry is malformed per-order evidence.
    verdicts = [
        (False, "missing_replay_evidence")
        if v is None or (not v[0] and v[1] in L1_SET_ONLY_REASONS)
        else v
        for v in verdicts
    ]
    outcomes = [_l1_order_outcome(o, v) for o, v in zip(orders, verdicts, strict=True)]
    reasons = {o["ineligible_reason"] for o in outcomes if o["ineligible_reason"] is not None}
    set_ok, set_reason = _verify(receipt)
    if not set_ok:
        reasons.add(str(set_reason))
    horizons = [o.get("markout_horizon_ns") if isinstance(o, Mapping) else None for o in orders]
    common = horizons[0] if horizons else None
    uniform = bool(horizons) and all(type(h) is int and h >= 1 and h == common for h in horizons)
    return {
        "markout_horizon_ns": common if uniform else None,
        "order_outcomes": outcomes,
        "gate1_ineligible_reasons": [r for r in GATE1_INELIGIBLE_REASONS_V2 if r in reasons],
        "set_gate1_eligible": bool(set_ok and all(o["gate1_eligible"] for o in outcomes)),
    }


def load_unified_sota_backtest_manifest_v2_schema() -> dict[str, Any]:
    """Load the canonical `schemas/unified_sota_backtest_manifest.v2.schema.json` document."""
    return dict(json.loads(UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA_PATH.read_text("utf-8")))


def compute_unified_manifest_v2_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over a raw v2 manifest payload with `manifest_sha256` omitted."""
    body = {str(k): v for k, v in payload.items() if str(k) != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_unified_sota_backtest_manifest_v2(
    payload: Mapping[str, Any],
    *,
    verify_manifest_sha256: bool = True,
    expected_dataset_digest: str | None = None,
    expected_cost_table_sha256: str | None = None,
    expected_prereg_sha256: str | None = None,
) -> UnifiedSotaBacktestManifestV2:
    """Validate a raw `tier0.unified-sota-backtest-manifest.v2` wire mapping fail-closed."""
    _assert_strict_wire_manifest_v2(payload, require_manifest_sha256=True)
    model = UnifiedSotaBacktestManifestV2.model_validate(payload)
    if verify_manifest_sha256:
        # Seal MUST match the raw supplied wire payload, NEVER a defaulted/coerced reconstruction.
        expected_sha = compute_unified_manifest_v2_sha256(payload)
        if model.manifest_sha256 != expected_sha:
            raise ValueError(
                f"manifest_sha256 mismatch: expected {expected_sha}, got {model.manifest_sha256}"
            )
    if expected_dataset_digest is not None and model.dataset_digest != expected_dataset_digest:
        raise ValueError(
            f"dataset_digest mismatch: expected {expected_dataset_digest}, "
            f"got {model.dataset_digest}"
        )
    if (
        expected_cost_table_sha256 is not None
        and model.cost_table_sha256 != expected_cost_table_sha256
    ):
        raise ValueError(
            f"cost_table_sha256 mismatch: expected {expected_cost_table_sha256}, "
            f"got {model.cost_table_sha256}"
        )
    if expected_prereg_sha256 is not None and model.prereg_sha256 != expected_prereg_sha256:
        raise ValueError(
            f"prereg_sha256 mismatch: expected {expected_prereg_sha256}, got {model.prereg_sha256}"
        )
    return model


def build_unified_sota_backtest_manifest_v2(
    payload: Mapping[str, Any],
    *,
    output_path: Path | None = None,
    sort_keys: bool = False,
) -> dict[str, Any]:
    """Build, seal (`manifest_sha256`), fail-closed validate, and optionally write a v2 manifest."""
    working = dict(payload)
    _assert_strict_wire_manifest_v2(working, require_manifest_sha256=False)
    working["manifest_sha256"] = "0" * 64
    prelim = UnifiedSotaBacktestManifestV2.model_validate(working)
    dumped = prelim.model_dump(mode="json", by_alias=True)
    dumped["manifest_sha256"] = compute_unified_manifest_v2_sha256(dumped)
    validate_unified_sota_backtest_manifest_v2(dumped, verify_manifest_sha256=True)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(
            json.dumps(dumped, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, out)
    return dumped


# --- Causal provenance v2 ---------------------------------------------------------------------
# The v2 manifest records what a study claims. The contracts below check those claims against the
# decisions and raw filings behind them. Digests are compared with anchors the caller must read
# from trusted custody: a digest an applicant computes over its own evidence proves nothing.
CAUSAL_PROVENANCE_V2_SCHEMA: Final[str] = "tier0.causal-provenance.v2"
CAUSAL_DECISION_LEDGER_V2_SCHEMA: Final[str] = "tier0.causal-decision-ledger.v2"
EDGAR_POPULATION_V2_SCHEMA: Final[str] = "tier0.edgar-filing-population.v2"
PROMOTION_LEGS_V2: Final[tuple[str, ...]] = ("LONG", "SHORT", "COMBINED")
# FIT is the discovery window and HOLDOUT the validation window.
PROMOTION_WINDOW_BOUNDS_V2: Final[dict[str, tuple[int, int]]] = {
    "FIT": (PREWALL_FIT_START_UTC_NS, PREWALL_FIT_MAX_UTC_NS),
    "HOLDOUT": (PREWALL_HOLDOUT_START_UTC_NS, PREWALL_WALL_UTC_NS),
}


class CausalProvenanceError(ValueError):
    """Causal evidence is missing, unsealed, look-ahead, or contradicts its manifest."""


class EdgarFilingIdentityV2(BaseModel):
    """One raw EDGAR filing with both of its clocks and the content that a signal reads.

    `form_type` and `items` decide the direction of a catalyst (8-K item 2.02 is LONG, 3.02 is
    SHORT), so they belong to the sealed identity. `items` lists distinct sorted item numbers.
    `disseminated_at_ns` is when EDGAR made the filing public and is the only clock a decision is
    compared with. There is no filing-date field: EDGAR dates most submissions begun after 17:30 ET
    to the next business day, and a date cannot order a filing against an intraday decision.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    accession_number: str = Field(pattern=r"^[0-9]{10}-[0-9]{2}-[0-9]{6}$")
    cik: PosInt
    form_type: str = Field(pattern=r"^[^\sa-z]([^a-z]*[^\sa-z])?$")
    items: str
    accepted_at_ns: PosInt
    disseminated_at_ns: PosInt

    @model_validator(mode="after")
    def _validate_items(self) -> EdgarFilingIdentityV2:
        items = self.items.split(",") if self.items else []
        if items != sorted(set(items)) or any(re.search(r"^$|\s", item) for item in items):
            raise ValueError(f"{self.accession_number} items are not distinct and sorted")
        if self.form_type in ("8-K", "8-K/A") and not (
            items and all(re.fullmatch(r"[1-9]\.[0-9]{2}", item) for item in items)
        ):
            raise ValueError(f"{self.accession_number} is an 8-K without valid items")
        return self

    @model_validator(mode="after")
    def _validate_clock_order(self) -> EdgarFilingIdentityV2:
        if self.disseminated_at_ns < self.accepted_at_ns:
            raise ValueError(
                f"{self.accession_number} was disseminated ({self.disseminated_at_ns}) before "
                f"EDGAR accepted it ({self.accepted_at_ns})"
            )
        return self

    @property
    def key(self) -> tuple[str, int]:
        """One accession can belong to several registrants, so the CIK is part of the identity."""
        return self.accession_number, self.cik

    @property
    def submission(self) -> tuple[str, str, int, int]:
        """What every registrant's copy of one accession must agree on."""
        return self.form_type, self.items, self.accepted_at_ns, self.disseminated_at_ns


class EdgarFilingPopulationV2(BaseModel):
    """Every raw filing of a universe's issuers that became public inside one window.

    One accession is one submission: its copies may differ in the registrant and in nothing else.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal["tier0.edgar-filing-population.v2"]
    window: Literal["FIT", "HOLDOUT"]
    universe_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    window_start_ns: PosInt
    window_end_ns: PosInt
    # Symbol -> registrant CIK; null marks an instrument that has no registrant filings.
    issuers: dict[str, PosInt | None] = Field(min_length=1)
    filings: list[EdgarFilingIdentityV2]

    @model_validator(mode="after")
    def _validate_population(self) -> EdgarFilingPopulationV2:
        if not (
            self.window_start_ns <= self.window_end_ns <= PROMOTION_WINDOW_BOUNDS_V2[self.window][1]
        ):
            raise ValueError(f"EDGAR population bounds are invalid for the {self.window} window")
        order = [(f.disseminated_at_ns, *f.key) for f in self.filings]
        if order != sorted(order) or len({f.key for f in self.filings}) != len(self.filings):
            raise ValueError("EDGAR filings must be unique and sorted by dissemination time")
        ciks = set(self.issuers.values())
        submissions: dict[str, tuple[str, str, int, int]] = {}
        for f in self.filings:
            if f.cik not in ciks:
                raise ValueError(f"{f.accession_number} belongs to CIK {f.cik}, not the universe")
            if submissions.setdefault(f.accession_number, f.submission) != f.submission:
                raise ValueError(f"{f.accession_number} has conflicting copies")
            if not self.window_start_ns <= f.disseminated_at_ns <= self.window_end_ns:
                raise ValueError(f"{f.accession_number} became public outside the window")
        return self


class CausalDecisionV2(BaseModel):
    """One realized decision: its clocks, fills, costed returns, and the filings known at the time.

    Both returns are net returns on the entry notional of the same two average fill prices, so
    each must equal the gross return less the manifest's pinned round-trip cost. They are rounded
    copies for the reader: every score is computed from `net_return`, never from them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    decision_id: str = Field(min_length=1)
    strategy_id: str = Field(min_length=1)
    leg: Literal["LONG", "SHORT"]
    symbol: str = Field(min_length=1)
    decision_ts_ns: PosInt
    label_end_ts_ns: PosInt
    # End of the last training label behind the parameters in force; null when nothing was fitted.
    params_fit_end_ns: PosInt | None
    entry_fill_price: str
    exit_fill_price: str
    return_1x: float
    return_2x: float
    filings: list[EdgarFilingIdentityV2]

    @field_validator("return_1x", "return_2x", mode="before")
    @classmethod
    def _val_returns(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="causal return")

    @field_validator("entry_fill_price", "exit_fill_price", mode="before")
    @classmethod
    def _val_fill_prices(cls, v: Any) -> str:
        if Decimal(_require_decimal_str(v, field_name="fill price")) <= 0:
            raise ValueError(f"fill prices must be positive, got {v}")
        return v

    @property
    def gross_return(self) -> Fraction:
        entry, exit_ = Fraction(self.entry_fill_price), Fraction(self.exit_fill_price)
        return (exit_ - entry if self.leg == "LONG" else entry - exit_) / entry

    def net_return(self, round_trip_bps: str) -> float:
        """The return its own fills give after costs, rounded once, to the nearest float."""
        return float(self.gross_return - Fraction(round_trip_bps) / 10_000)

    @model_validator(mode="after")
    def _validate_clocks(self) -> CausalDecisionV2:
        if self.label_end_ts_ns <= self.decision_ts_ns:
            raise ValueError(f"{self.decision_id}: the label must end after the decision")
        if self.params_fit_end_ns is not None and self.params_fit_end_ns > self.decision_ts_ns:
            raise ValueError(f"{self.decision_id}: parameters were fitted on later labels")
        return self


class CausalDecisionLedgerV2(BaseModel):
    """Every decision of every preregistered arm in one window.

    COMBINED is never supplied. It is always the union of the LONG and SHORT decisions, so a pooled
    average cannot be reported separately from the legs it pools.

    Order-dependent statistics follow the ledger order. Simultaneous decisions are therefore listed
    by arm, leg and symbol: a `decision_id` is a free label, and renaming one must change nothing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal["tier0.causal-decision-ledger.v2"]
    study_id: str = Field(min_length=1)
    window: Literal["FIT", "HOLDOUT"]
    universe_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    filing_lookback_ns: PosInt
    decisions: list[CausalDecisionV2] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_ledger(self) -> CausalDecisionLedgerV2:
        order = [(d.decision_ts_ns, d.strategy_id, d.leg, d.symbol) for d in self.decisions]
        if order != sorted(order) or len({d.decision_id for d in self.decisions}) != len(order):
            raise ValueError(
                "decisions must have unique ids and be sorted by decision time, arm, leg and symbol"
            )
        # Positions are netted per symbol, so a repeated entry is one trade counted twice.
        if len(set(order)) != len(order):
            raise ValueError("an arm enters the same symbol and direction twice at one instant")
        start, end = PROMOTION_WINDOW_BOUNDS_V2[self.window]
        for d in self.decisions:
            if d.decision_ts_ns < start or d.label_end_ts_ns > end:
                raise ValueError(f"{d.decision_id} or its label lies outside {self.window}")
        return self


class CausalTrustAnchorsV2(BaseModel):
    """Digests of one window's evidence, read by the caller from trusted custody."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision_ledger_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    edgar_population_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def compute_causal_document_sha256(
    document: CausalDecisionLedgerV2 | EdgarFilingPopulationV2,
) -> str:
    """Digest a validated ledger or population over its complete canonical JSON."""
    return compute_canonical_sha256(document.model_dump(mode="json"))


def reconcile_edgar_population_v2(
    ledger: Mapping[str, Any],
    population: Mapping[str, Any],
    *,
    trusted_decision_ledger_sha256: str,
    trusted_edgar_population_sha256: str,
) -> dict[str, Any]:
    """Check the filings each decision used against an independently sealed raw population.

    Every decision must cite exactly the sealed filings of its issuer that were public within the
    lookback at that instant. A post-decision filing, an altered or unsealed identity, another
    issuer's filing, an omission, and a duplicate all refuse the ledger. The decision ledger needs
    its own anchor because moving a decision timestamp would make a late filing look known.
    """
    led = CausalDecisionLedgerV2.model_validate(ledger)
    pop = EdgarFilingPopulationV2.model_validate(population)
    for name, doc, trusted in (
        ("decision ledger", led, trusted_decision_ledger_sha256),
        ("EDGAR population", pop, trusted_edgar_population_sha256),
    ):
        anchor = _require_sha256_hex_strict(trusted, field_name=f"trusted {name} digest")
        actual = compute_causal_document_sha256(doc)
        if actual != anchor:
            raise CausalProvenanceError(f"unsealed {name}: digest {actual}, trusted {anchor}")
    if (led.window, led.universe_sha256) != (pop.window, pop.universe_sha256):
        raise CausalProvenanceError("ledger and EDGAR population cover different windows/universes")
    if (
        led.decisions[0].decision_ts_ns - led.filing_lookback_ns < pop.window_start_ns
        or led.decisions[-1].decision_ts_ns > pop.window_end_ns
    ):
        raise CausalProvenanceError("the EDGAR population does not cover every decision's lookback")

    sealed = {f.key: f for f in pop.filings}
    by_cik: dict[int, list[EdgarFilingIdentityV2]] = {}
    for f in pop.filings:
        by_cik.setdefault(f.cik, []).append(f)
    checked: dict[str, dict[str, int]] = {}
    for d in led.decisions:
        if d.symbol not in pop.issuers:
            raise CausalProvenanceError(
                f"{d.decision_id}: {d.symbol} is not in the sealed universe"
            )
        cik = pop.issuers[d.symbol]
        for f in d.filings:
            if sealed.get(f.key) != f:
                raise CausalProvenanceError(
                    f"{d.decision_id}: filing {f.accession_number} is unsealed or altered"
                )
            if f.cik != cik:
                raise CausalProvenanceError(
                    f"{d.decision_id}: filing {f.accession_number} belongs to another issuer"
                )
            if f.disseminated_at_ns > d.decision_ts_ns:
                raise CausalProvenanceError(
                    f"{d.decision_id}: filing {f.accession_number} became public after the decision"
                )
        known = {
            f.key
            for f in (by_cik.get(cik, []) if cik is not None else [])
            if d.decision_ts_ns - led.filing_lookback_ns <= f.disseminated_at_ns <= d.decision_ts_ns
        }
        cited = [f.key for f in d.filings]
        if len(cited) != len(known) or set(cited) != known:
            raise CausalProvenanceError(
                f"{d.decision_id}: cites {sorted(cited)} but the sealed filings known at the "
                f"decision are {sorted(known)}"
            )
        legs = checked.setdefault(d.strategy_id, dict.fromkeys(PROMOTION_LEGS_V2, 0))
        legs[d.leg] += len(cited)
        legs["COMBINED"] += len(cited)
    return {
        "decision_ledger_sha256": trusted_decision_ledger_sha256,
        "edgar_population_sha256": trusted_edgar_population_sha256,
        "n_decisions": len(led.decisions),
        "n_sealed_filings": len(pop.filings),
        "filing_lookback_ns": led.filing_lookback_ns,
        "filings_checked": checked,
    }


def _cost_panel_failures(panel: FalsificationCostBlockV2, th: ManifestV2Thresholds) -> list[str]:
    """Name every Gate 2-6 statistic of one leg that misses its threshold at one cost."""
    checks = {
        "n_obs": panel.n_obs >= th.cpcv_min_samples,
        "sharpe": panel.sharpe > 0.0,
        "dsr": panel.dsr >= th.dsr_min,
        "min_trl": panel.min_trl_obs_ratio is not None and panel.min_trl_obs_ratio <= 1.0,
        "pbo": panel.pbo is not None and panel.pbo < th.pbo_max,
        "spa": max(panel.spa_p_consistent, panel.spa_p_upper) < th.spa_alpha,
        "hac": panel.hac_t_minus_hlz_hurdle >= 0.0,
    }
    return [name for name, ok in checks.items() if not ok]


def evaluate_selected_leg_eligibility_v2(
    manifests: Mapping[str, UnifiedSotaBacktestManifestV2 | None],
    *,
    selected_strategy_id: str,
    selected_legs: Sequence[str],
) -> dict[str, Any]:
    """Decide eligibility from the selected strategy's own legs, windows, and cost panels.

    This reads what the manifests claim; `build_causal_provenance_v2` checks the claims first.
    A v2 manifest is `promotion_eligible` when any arm passes, so that flag is necessary here but
    never sufficient. Promotion covers a whole strategy: LONG, SHORT and COMBINED must all be
    selected and must each pass at 1x and 2x costs in FIT and HOLDOUT. Another arm, an unselected
    leg, or a passing COMBINED average never compensates for a failed selected leg.
    """
    legs = list(selected_legs)
    if not legs or len(set(legs)) != len(legs) or not set(legs) <= set(PROMOTION_LEGS_V2):
        raise CausalProvenanceError(
            f"selected_legs must name distinct legs of {PROMOTION_LEGS_V2}, got {selected_legs!r}"
        )
    reasons = [f"{leg}:not_selected" for leg in PROMOTION_LEGS_V2 if leg not in legs]
    table: dict[str, dict[str, dict[str, bool]]] = {}
    for window in PROMOTION_WINDOW_BOUNDS_V2:
        manifest = manifests.get(window)
        if manifest is None:
            reasons.append(f"{window}:manifest_missing")
            continue
        if manifest.window != window:
            raise CausalProvenanceError(f"{window} evidence holds a {manifest.window} manifest")
        if not manifest.promotion_eligible:
            reasons.append(f"{window}:manifest_not_promotable")
        matrix = manifest.legs.get(selected_strategy_id)
        if matrix is None:
            reasons.append(f"{window}:selected_strategy_missing")
            continue
        rows: dict[str, dict[str, bool]] = {}
        for leg_name in legs:
            leg: LegEvaluationV2 = getattr(matrix, leg_name)
            row: dict[str, bool] = {}
            for cost, panel in (("1x", leg.falsification_1x), ("2x", leg.falsification_2x)):
                failed = _cost_panel_failures(panel, manifest.thresholds)
                row[cost] = not failed
                reasons.extend(f"{window}:{leg_name}:{cost}:{name}" for name in failed)
            if not leg.gates.gate1:
                reasons.append(f"{window}:{leg_name}:gate1")
            if not leg.promotion_eligible:
                reasons.append(f"{window}:{leg_name}:leg_not_eligible")
            row["eligible"] = bool(row["1x"] and row["2x"] and leg.promotion_eligible)
            rows[leg_name] = row
        table[window] = rows
    return {
        "selected_strategy_id": selected_strategy_id,
        "selected_legs": [leg for leg in PROMOTION_LEGS_V2 if leg in legs],
        "windows": table,
        "eligible": not reasons,
        "reasons": reasons,
    }


def _require_known_stress_vintages(
    stress: StressRegimesV2, manifest: UnifiedSotaBacktestManifestV2, loc: str
) -> None:
    """Refuse stress evidence that is half present, or that the study's inputs cannot contain.

    A vintage is an input, and no input is later than `max_input_ts_ns`, which the window's cutoff
    and `generated_at_ns` bound in turn. A vintage older than FIT holds no observation of the study.
    A vintage date counts from 12:30 UTC, the release time that the catalyst feed gives ALFRED
    vintages.
    """
    vintages = {
        "vixcls_vintage": stress.vixcls_vintage,
        "baml_hy_oas_vintage": stress.baml_hy_oas_vintage,
    }
    present = [bool(stress.regimes), *(value is not None for value in vintages.values())]
    if present != [stress.status == "AVAILABLE"] * len(present):
        raise CausalProvenanceError(f"{loc} stress_regimes contradicts its status {stress.status}")
    for name, value in vintages.items():
        if value is None:
            continue
        day = date.fromisoformat(_require_prewall_iso_date_strict(value, field_name=name))
        if _utc_day_start_ns(day) < PREWALL_FIT_START_UTC_NS:
            raise CausalProvenanceError(f"{loc} {name} {value} is older than the study")
        if _utc_day_start_ns(day) + 45_000 * 10**9 > manifest.max_input_ts_ns:
            raise CausalProvenanceError(
                f"{loc} {name} {value} was not public by max_input_ts_ns "
                f"({manifest.max_input_ts_ns})"
            )


def _bind_ledger_to_manifest(
    ledger: CausalDecisionLedgerV2,
    population: EdgarFilingPopulationV2,
    frame: pl.DataFrame,
    manifest: UnifiedSotaBacktestManifestV2,
    filings_checked: Mapping[str, Mapping[str, int]],
) -> None:
    """Refuse a manifest whose population, clocks, costs or samples do not come from the ledger."""
    from tier0_sota.discovery import _ny_date_expr
    from tier0_sota.research import measure_cpcv_separation

    def require(ok: bool, what: str) -> None:
        if not ok:
            raise CausalProvenanceError(f"{ledger.window} manifest and ledger disagree: {what}")

    require(manifest.window == ledger.window, "window")
    require(manifest.study_id == ledger.study_id, "study_id")
    require(manifest.universe_sha256 == ledger.universe_sha256, "universe_sha256")
    require(
        manifest.universe_selected_at_ns <= ledger.decisions[0].decision_ts_ns,
        "the universe was selected after the first decision",
    )
    last_label_ns = max(d.label_end_ts_ns for d in ledger.decisions)
    require(last_label_ns <= manifest.max_label_end_ns, "max_label_end_ns")
    require(ledger.decisions[-1].decision_ts_ns <= manifest.max_input_ts_ns, "max_input_ts_ns")
    # A complete filing population exists only once its window has ended.
    require(
        manifest.generated_at_ns
        >= max(manifest.max_input_ts_ns, manifest.max_label_end_ns, population.window_end_ns),
        "generated_at_ns is earlier than evidence the manifest contains",
    )
    _, round_trip_1x, _, round_trip_2x = CANONICAL_COST_SCHEDULES_V2[manifest.cost_table_sha256]
    for d in ledger.decisions:
        for cost, net, bps in (
            ("1x", d.return_1x, round_trip_1x),
            ("2x", d.return_2x, round_trip_2x),
        ):
            require(
                math.isclose(net, d.net_return(bps), rel_tol=0.0, abs_tol=1e-9),
                f"{d.decision_id} return_{cost} is not its fills less the pinned {bps} bps",
            )
    n_dates = frame.select(_ny_date_expr("decision_ts_ns", "et_date").n_unique()).item()
    for cost, block in (("1x", manifest.joint_spa.cost_1x), ("2x", manifest.joint_spa.cost_2x)):
        require(block.spa_n_dates == n_dates, f"joint SPA {cost} spa_n_dates is not {n_dates}")
    require(set(manifest.legs) == set(frame["strategy_id"].unique()), "the set of arms")
    require(
        manifest.n_trials_cumulative >= len(manifest.legs),
        "n_trials_cumulative counts fewer trials than there are arms",
    )
    for kind, matrix in manifest.legs.items():
        arm = frame.filter(pl.col("strategy_id") == kind)
        for leg_name in PROMOTION_LEGS_V2:
            leg: LegEvaluationV2 = getattr(matrix, leg_name)
            rows = arm if leg_name == "COMBINED" else arm.filter(pl.col("leg") == leg_name)
            loc = f"{kind}.{leg_name}"
            _require_known_stress_vintages(leg.stress_regimes, manifest, f"{ledger.window} {loc}")
            for cost, panel in (("1x", leg.falsification_1x), ("2x", leg.falsification_2x)):
                require(panel.n_obs == rows.height, f"{loc} {cost} n_obs")
            # A symmetric CPCV split fits on folds that come after its test fold.
            require(not leg.cpcv.refit_per_fold, f"{loc} refits inside symmetric CPCV")
            if ledger.window == "HOLDOUT":
                require(not leg.cpcv.params_fitted, f"{loc} fits parameters on HOLDOUT")
            if leg_name != "COMBINED":  # The pooled leg can mix fitted and fixed directions.
                fitted = rows["params_fit_end_ns"].is_not_null()
                require(
                    bool(fitted.all() if leg.cpcv.params_fitted else not fitted.any()),
                    f"{loc} params_fitted and the decisions' params_fit_end_ns",
                )
            horizon = rows.select(
                (pl.col("label_end_ts_ns") - pl.col("decision_ts_ns")).max()
            ).item()
            require(horizon is None or horizon <= leg.cpcv.label_horizon_ns, f"{loc} label horizon")
            measured = measure_cpcv_separation(
                rows["decision_ts_ns"].to_numpy(), rows["label_end_ts_ns"].to_numpy()
            )
            for name, value in measured.items():
                claimed = getattr(leg.cpcv, name)
                require(
                    claimed == value
                    if isinstance(value, int)
                    else math.isclose(claimed, value, rel_tol=0.0, abs_tol=1e-6),
                    f"{loc} CPCV {name} is {claimed}, measured {value}",
                )
            require(
                measured["observed_splits"] == 0
                or (
                    leg.cpcv.purge_min_ns >= leg.cpcv.label_horizon_ns
                    and leg.cpcv.embargo_min_ns > 0
                ),
                f"{loc} CPCV purge is shorter than the label horizon, or has no embargo",
            )
            require(
                leg.joint_spa_member_1x and leg.joint_spa_member_2x,
                f"{loc} is missing from the joint SPA population",
            )
            counter = leg.causality_counts.sec_acceptance
            require(
                (counter.checked, counter.unchecked, counter.violations)
                == (filings_checked.get(kind, {}).get(leg_name, 0), 0, 0),
                f"{loc} sec_acceptance counts",
            )


def _share_behind(claimed: float, count: int, what: str, *, slack: float = 0.0) -> float:
    """The multiple of 1/`count` that a four-decimal claim rounds; refuse a claim that has none.

    `slack` is the further rounding error of a claim that is not reported directly.
    """
    share = round(claimed * count) / count
    if not math.isclose(claimed, share, rel_tol=0.0, abs_tol=5e-5 + slack):
        raise CausalProvenanceError(f"{what}={claimed}, which is no whole number out of {count}")
    return share


def _recompute_leg_statistics(
    frame: pl.DataFrame, manifest: UnifiedSotaBacktestManifestV2, window: str
) -> None:
    """Refuse per-leg statistics or gates that the canonical falsification does not reproduce.

    `dsr_trial_variance`, `pbo` and `n_trials_cumulative` describe tuning trials that are not in
    the ledger, and the joint SPA p-values have no canonical producer. For their values the
    manifest's trusted digest is the only evidence, but they must still be possible: `pbo` counts
    CPCV splits, so it is a multiple of 1/56, an SPA p-value counts bootstrap replications, and
    `sr_trials_std` is the root of the variance. Thresholds read those counts, not their rounding.
    """
    from tier0_sota.research import falsify_trade_returns, newey_west_lags, return_moments

    for cost, block in (("1x", manifest.joint_spa.cost_1x), ("2x", manifest.joint_spa.cost_2x)):
        upper, consistent, lower = block.spa_p_upper, block.spa_p_consistent, block.spa_p_lower
        if upper is None or consistent is None or lower is None:
            continue
        claims = f"{window} joint SPA {cost} claims spa_p"
        p_upper = _share_behind(upper, block.spa_reps, f"{claims}_upper")
        if manifest.promotion_eligible and p_upper >= manifest.thresholds.spa_alpha:
            raise CausalProvenanceError(f"{claims}_upper={upper}, which rounds a failing value")
        # The other two are products with one and two ratios, each reported to two decimals.
        _share_behind(consistent, block.spa_reps, f"{claims}_consistent", slack=0.005 * upper)
        _share_behind(lower, block.spa_reps, f"{claims}_lower", slack=0.01 * upper)

    for (kind, matrix), leg_name in itertools.product(manifest.legs.items(), PROMOTION_LEGS_V2):
        leg: LegEvaluationV2 = getattr(matrix, leg_name)
        rows = frame.filter(pl.col("strategy_id") == kind)
        if leg_name != "COMBINED":
            rows = rows.filter(pl.col("leg") == leg_name)
        for cost, panel in (("1x", leg.falsification_1x), ("2x", leg.falsification_2x)):
            loc = f"{window} {kind}.{leg_name} {cost}"
            returns = rows[f"return_{cost}"].to_numpy()
            std = float(returns.std(ddof=1)) if rows.height > 1 else 0.0
            # A constant sample has no Sharpe ratio, so none may be claimed for it.
            sharpe = float(returns.mean()) / std if std > 1e-12 else 0.0
            pbo = (
                None
                if panel.pbo is None
                else _share_behind(panel.pbo, _CPCV_8_3_MAX_SPLITS, f"{loc} claims pbo")
            )
            # Both numbers are reported to six decimals, and the variance is at least 1e-6.
            trials_std, trials_var = panel.sr_trials_std, panel.dsr_trial_variance
            if trials_var < 1e-6 or (
                abs(trials_std * trials_std - trials_var) > 1e-6 * (1.0 + 2.0 * trials_std)
            ):
                raise CausalProvenanceError(
                    f"{loc} claims sr_trials_std={trials_std}, but its dsr_trial_variance is "
                    f"{trials_var}"
                )
            actual = falsify_trade_returns(
                returns,
                n_trials_total=manifest.n_trials_cumulative,
                variance_trials=trials_var,
                pbo=pbo,
            )
            skewness, excess_kurtosis = return_moments(returns)
            min_trl = None if actual["min_trl"] is None else actual["min_trl"] / rows.height
            hac_excess = actual["hac_t_raw"] - actual["hlz_t_hurdle_raw"]
            # The tolerances admit the rounding of `falsify_trade_returns` and nothing more.
            for name, claimed, value, tolerance in (
                ("sharpe", panel.sharpe, sharpe, 1e-5 + 1e-4 * abs(sharpe)),
                ("skew", panel.skew, skewness, 1e-4 * (1.0 + abs(skewness or 0.0))),
                (
                    "kurtosis",
                    panel.kurtosis,
                    excess_kurtosis,
                    1e-4 * (1.0 + abs(excess_kurtosis or 0.0)),
                ),
                ("hac_lags", panel.hac_lags, newey_west_lags(rows.height), 0.0),
                ("dsr", panel.dsr, actual["dsr"], 1e-4),
                ("min_trl_obs_ratio", panel.min_trl_obs_ratio, min_trl, 1e-4),
                ("spa_p_consistent", panel.spa_p_consistent, actual["spa_p"], 1e-4),
                ("spa_p_upper", panel.spa_p_upper, actual["spa_p_upper"], 1e-4),
                ("hac_t_minus_hlz_hurdle", panel.hac_t_minus_hlz_hurdle, hac_excess, 1e-4),
            ):
                if (
                    claimed != value
                    if claimed is None or value is None
                    else not math.isclose(claimed, value, rel_tol=0.0, abs_tol=tolerance)
                ):
                    raise CausalProvenanceError(
                        f"{loc} claims {name}={claimed}, but its decisions give {value}"
                    )
            for name, passed in actual["gate_checks"].items():
                if getattr(leg.gates, f"gate{name[0]}") and not passed:
                    raise CausalProvenanceError(f"{loc} claims gate {name}, which its returns fail")
            # The gates above use the canonical limits. A study can preregister a stricter one, and
            # a claim inside the rounding tolerance must not pass where the measured value fails.
            measured = panel.model_copy(
                update={
                    "sharpe": sharpe,
                    "dsr": actual["dsr"],
                    "min_trl_obs_ratio": min_trl,
                    "pbo": pbo,
                    "spa_p_consistent": actual["spa_p"],
                    "spa_p_upper": actual["spa_p_upper"],
                    "hac_t_minus_hlz_hurdle": hac_excess,
                }
            )
            hidden = set(_cost_panel_failures(measured, manifest.thresholds)) - set(
                _cost_panel_failures(panel, manifest.thresholds)
            )
            if hidden:
                raise CausalProvenanceError(f"{loc} rounds failing {sorted(hidden)} to a pass")


# What a window measures. Every other leg field defines the study and must not change, so a field
# added to the manifest later is frozen until it is listed here.
_MEASURED_PANEL_FIELDS_V2: Final[set[str]] = {
    "sharpe",
    "n_obs",
    "skew",
    "kurtosis",
    "dsr",
    "dsr_trial_variance",
    "sr_trials_std",
    "min_trl_obs_ratio",
    "pbo",
    "spa_p_consistent",
    "spa_p_upper",
    "hac_t_minus_hlz_hurdle",
    "hac_lags",
}
_MEASURED_LEG_FIELDS_V2: Final[dict[str, Any]] = {
    "all_triggers_scored": True,
    "by_trigger_timeframe": True,
    "causality_counts": True,
    "gate1_wrapper": {"passed", "fail_closed_reason"},
    "l1": True,
    "cpcv": {
        "params_fitted",
        "purge_min_ns",
        "embargo_min_ns",
        "min_test_fold_obs_fraction",
        "observed_splits",
        "observed_oos_paths",
    },
    "falsification_1x": _MEASURED_PANEL_FIELDS_V2,
    "falsification_2x": _MEASURED_PANEL_FIELDS_V2,
    "gates": True,
    "stress_regimes": True,
    "shadow": {"harmful_shift_detected", "empirical_coverage"},
    "promotion_eligible": True,
}


def _leg_definition(leg: LegEvaluationV2) -> dict[str, Any]:
    definition = leg.model_dump(exclude=_MEASURED_LEG_FIELDS_V2)
    return definition | {"trigger_timeframes": sorted(leg.by_trigger_timeframe)}


def _unshared_filings(fit: EdgarFilingPopulationV2, holdout: EdgarFilingPopulationV2) -> list[str]:
    """Name what the two populations disagree about in the part of FIT that HOLDOUT looks back on.

    The FIT population must reach over that whole part, or a filing removed from HOLDOUT there
    would have nothing to be missed against.
    """
    start, end = holdout.window_start_ns, PREWALL_FIT_MAX_UTC_NS
    if start <= end and not (fit.window_start_ns <= start and fit.window_end_ns == end):
        return ["FIT filing coverage"]
    shared, repeated = (
        {f.key: f for f in population.filings if start <= f.disseminated_at_ns <= end}
        for population in (fit, holdout)
    )
    # A submission that is public in one window only must not reappear in the other as another one.
    known = {f.accession_number: f.submission for f in fit.filings}
    changed = {key[0] for key in shared.keys() | repeated if shared.get(key) != repeated.get(key)}
    changed |= {
        f.accession_number
        for f in holdout.filings
        if known.get(f.accession_number, f.submission) != f.submission
    }
    return [f"filing {accession}" for accession in sorted(changed)[:5]]


def _require_frozen_holdout(
    manifests: Mapping[str, UnifiedSotaBacktestManifestV2],
    ledgers: Mapping[str, CausalDecisionLedgerV2],
    populations: Mapping[str, EdgarFilingPopulationV2],
) -> None:
    """HOLDOUT must rerun the exact FIT study, arms, data and definitions, after FIT was sealed."""
    fit, holdout = manifests["FIT"], manifests["HOLDOUT"]
    same = (
        "study_id",
        "git_commit",
        "prereg_sha256",
        "cost_table_sha256",
        "universe_sha256",
        "universe_selected_at_ns",
        "mtf_asof_lag_ns",
        "risk_kernel_sha256",
        "split_config",
    )
    changed = [name for name in same if getattr(fit, name) != getattr(holdout, name)]
    if ledgers["FIT"].filing_lookback_ns != ledgers["HOLDOUT"].filing_lookback_ns:
        changed.append("filing_lookback_ns")
    if populations["FIT"].issuers != populations["HOLDOUT"].issuers:
        changed.append("issuers")
    changed += _unshared_filings(populations["FIT"], populations["HOLDOUT"])
    if holdout.parent_manifest_sha256 != fit.manifest_sha256:
        changed.append("parent_manifest_sha256")
    if holdout.generated_at_ns <= fit.generated_at_ns:
        changed.append("generated_at_ns")
    if holdout.n_trials_cumulative < fit.n_trials_cumulative:
        changed.append("n_trials_cumulative")
    # The HLZ hurdle follows the cumulative trial count and is bound to it by the manifest.
    if fit.thresholds.model_dump(exclude={"hlz_t_hurdle"}) != holdout.thresholds.model_dump(
        exclude={"hlz_t_hurdle"}
    ):
        changed.append("thresholds")
    if set(fit.legs) != set(holdout.legs):
        changed.append("arms")
    for kind in sorted(set(fit.legs) & set(holdout.legs)):
        for leg_name in PROMOTION_LEGS_V2:
            before: LegEvaluationV2 = getattr(fit.legs[kind], leg_name)
            after: LegEvaluationV2 = getattr(holdout.legs[kind], leg_name)
            old, new = _leg_definition(before), _leg_definition(after)
            # Without a receipt in both windows Gate 1 fails, and there is no engine to compare.
            if before.l1 is not None and after.l1 is not None:
                engine = {"side", "engine", "engine_version", "queue_model", "exchange_model"}
                for row, l1 in ((old, before.l1), (new, after.l1)):
                    row["l1"] = l1.model_dump(include=engine | {"latency_model"})
                    row["l1"]["markout_horizon_ns"] = l1.replay_audit.markout_horizon_ns
            # Canonical JSON keeps `true`, `1` and `1.0` apart, which Python equality does not.
            changed += [
                f"{kind}.{leg_name}.{name}"
                for name in old
                if compute_canonical_sha256(old[name]) != compute_canonical_sha256(new[name])
            ]
    if changed:
        raise CausalProvenanceError(f"HOLDOUT is not a frozen rerun of FIT: {changed}")


def _require_purge_gap(
    manifest: UnifiedSotaBacktestManifestV2, ledgers: Mapping[str, CausalDecisionLedgerV2]
) -> None:
    """Refuse a purge gap longer than the XNYS sessions that FIT and HOLDOUT leave between them.

    A session counts when it opens after the last FIT label ends and closes before the first
    HOLDOUT decision. Until HOLDOUT is admitted, that decision can be as late as the window's end.
    """
    from tier0_sota.discovery import get_xnys_calendar

    claimed = manifest.split_config.purge_gap_trading_days
    if claimed is None:
        return
    last_label = max(d.label_end_ts_ns for d in ledgers["FIT"].decisions)
    holdout = ledgers.get("HOLDOUT")
    first = PREWALL_WALL_UTC_NS if holdout is None else holdout.decisions[0].decision_ts_ns
    calendar = get_xnys_calendar()
    between = (calendar.opens_nanos >= last_label) & (calendar.closes_nanos <= first)
    if claimed > (available := int(between.sum())):
        raise CausalProvenanceError(
            f"split_config claims purge_gap_trading_days={claimed}, but only {available} "
            "session(s) lie between the last FIT label and the first HOLDOUT decision"
        )


def build_causal_provenance_v2(
    windows: Mapping[str, Mapping[str, Any]],
    *,
    trusted_anchors: Mapping[str, Mapping[str, str]],
    trusted_prereg_sha256: str,
    selected_strategy_id: str,
    selected_legs: Sequence[str],
) -> dict[str, Any]:
    """Recompute the causal evidence for one selected strategy and seal the resulting report.

    `windows` maps FIT, and HOLDOUT once its custody admits it, to `manifest`, `decision_ledger`
    and `edgar_population` documents. Evidence that is missing, unsealed, look-ahead or
    inconsistent raises. Sound evidence that does not support promotion returns
    `promotion_eligible=False` with reasons. Without HOLDOUT the report is never eligible.

    `trusted_anchors` and `trusted_prereg_sha256` must come from custody the applicant cannot
    write, such as a registry on the base branch. This function cannot establish their origin.
    """
    from tier0_sota.research import mean_return_bps
    from tier0_sota.research import symmetric_cpcv_selection_diagnostic as _cpcv_diagnostic
    from tier0_sota.research import walk_forward_oos_validation as _walk_forward

    if "FIT" not in windows or not set(windows) <= set(PROMOTION_WINDOW_BOUNDS_V2):
        raise CausalProvenanceError(f"windows must be FIT and optionally HOLDOUT: {list(windows)}")
    if set(trusted_anchors) != set(windows):
        raise CausalProvenanceError("every window needs its own trusted anchors")
    prereg = _require_sha256_hex_strict(trusted_prereg_sha256, field_name="trusted prereg digest")
    manifests: dict[str, UnifiedSotaBacktestManifestV2] = {}
    ledgers: dict[str, CausalDecisionLedgerV2] = {}
    populations: dict[str, EdgarFilingPopulationV2] = {}
    reconciliation: dict[str, Any] = {}
    frames: dict[str, pl.DataFrame] = {}
    for window, evidence in windows.items():
        _require_keys_present(
            evidence, ("manifest", "decision_ledger", "edgar_population"), path=f"$.{window}"
        )
        anchors = CausalTrustAnchorsV2.model_validate(trusted_anchors[window])
        manifest = validate_unified_sota_backtest_manifest_v2(
            evidence["manifest"], expected_prereg_sha256=prereg
        )
        if manifest.manifest_sha256 != anchors.manifest_sha256:
            raise CausalProvenanceError(f"unsealed {window} manifest: {manifest.manifest_sha256}")
        reconciliation[window] = reconcile_edgar_population_v2(
            evidence["decision_ledger"],
            evidence["edgar_population"],
            trusted_decision_ledger_sha256=anchors.decision_ledger_sha256,
            trusted_edgar_population_sha256=anchors.edgar_population_sha256,
        )
        ledgers[window] = CausalDecisionLedgerV2.model_validate(evidence["decision_ledger"])
        populations[window] = EdgarFilingPopulationV2.model_validate(evidence["edgar_population"])
        _, trip_1x, _, trip_2x = CANONICAL_COST_SCHEDULES_V2[manifest.cost_table_sha256]
        # Every score below reads the net returns of the fills. The reported returns only have to
        # match them within rounding, which must not decide whether an edge is positive.
        frames[window] = pl.DataFrame(
            [
                d.model_dump(exclude={"filings"})
                | {"return_1x": d.net_return(trip_1x), "return_2x": d.net_return(trip_2x)}
                for d in ledgers[window].decisions
            ],
            schema_overrides={"params_fit_end_ns": pl.Int64},
        )
        _bind_ledger_to_manifest(
            ledgers[window],
            populations[window],
            frames[window],
            manifest,
            reconciliation[window]["filings_checked"],
        )
        manifests[window] = manifest
    if "HOLDOUT" in manifests:
        _require_frozen_holdout(manifests, ledgers, populations)
    _require_purge_gap(manifests["FIT"], ledgers)
    for window, frame in frames.items():
        _recompute_leg_statistics(frame, manifests[window], window)

    eligibility = evaluate_selected_leg_eligibility_v2(
        manifests, selected_strategy_id=selected_strategy_id, selected_legs=selected_legs
    )
    reasons = list(eligibility["reasons"])
    # Every selected leg must have made money after costs, whatever its ratios say.
    realized: dict[str, dict[str, dict[str, float | None]]] = {}
    for window, frame in frames.items():
        selected = frame.filter(pl.col("strategy_id") == selected_strategy_id)
        realized[window] = {}
        for leg_name in eligibility["selected_legs"]:
            rows = selected if leg_name == "COMBINED" else selected.filter(leg=leg_name)
            bps: dict[str, float | None] = {}
            for cost in ("1x", "2x"):
                mean = mean_return_bps(rows[f"return_{cost}"].to_numpy()) if rows.height else None
                bps[cost] = mean
                if mean is None or not mean > 0.0:
                    reasons.append(f"{window}:{leg_name}:{cost}:realized_mean")
            realized[window][leg_name] = bps
    walk_forward: dict[str, Any] = {}
    cpcv: dict[str, Any] = {}
    # HOLDOUT is itself forward in time and is never split or refitted.
    for leg_name in eligibility["selected_legs"]:
        rows = frames["FIT"]
        if leg_name != "COMBINED":
            rows = rows.filter(pl.col("leg") == leg_name)
        walk_forward[leg_name] = _walk_forward(
            rows.filter(pl.col("strategy_id") == selected_strategy_id),
            window_end_ns=PREWALL_FIT_MAX_UTC_NS,
        )
        cpcv[leg_name] = _cpcv_diagnostic(
            rows, arms=sorted(manifests["FIT"].legs), window_end_ns=PREWALL_FIT_MAX_UTC_NS
        )
        if not walk_forward[leg_name]["passed"]:
            reasons.append(f"FIT:{leg_name}:walk_forward_oos")
        if not cpcv[leg_name]["passed"]:
            reasons.append(f"FIT:{leg_name}:cpcv_selection_stability")
    report: dict[str, Any] = {
        "schema_version": CAUSAL_PROVENANCE_V2_SCHEMA,
        "study_id": manifests["FIT"].study_id,
        "prereg_sha256": prereg,
        "trusted_anchors": {window: dict(trusted_anchors[window]) for window in manifests},
        "edgar_reconciliation": reconciliation,
        "realized_mean_bps": realized,
        "walk_forward": walk_forward,
        "cpcv_selection_diagnostic": cpcv,
        "leg_eligibility": eligibility,
        "promotion_eligible": not reasons,
        "reasons": reasons,
    }
    report["report_sha256"] = compute_canonical_sha256(report)
    return report
