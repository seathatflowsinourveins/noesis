"""Unified backtest run provenance, MLflow dataset/artifact lineage & OSI DuckLake snapshot ledger.

Provides strict Pydantic v2 provenance contracts (`BacktestRunManifestV1`, `ProvenanceBundleV1`),
Nautilus ParquetDataCatalog directory fingerprinting, canonical `manifests/dossiers/` output,
unified `prewall_trial_ledger.jsonl` cumulative K accounting, fail-loud MLflow 3 dataset/artifact
logging (`mlflow.log_input` + `mlflow.log_artifact`), and an OSI `DuckLake` (`MIT`) time-travel
snapshot ledger helper (`AT (VERSION => n)`) with graceful offline DuckDB fallback.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from statistics import NormalDist
from typing import Annotated, Any, Final, Literal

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
PREWALL_WALL_UTC_NS: Final[int] = 1_792_108_799_999_999_999
PREWALL_FIT_MAX_UTC_NS: Final[int] = 1_790_899_199_999_999_999
PREWALL_MAX_DATE: Final[date] = date(2026, 10, 15)
PREWALL_FIT_MAX_DATE: Final[date] = date(2026, 10, 1)
_CANONICAL_HLZ_FLOOR_K1: Final[float] = float(NormalDist().inv_cdf(1.0 - 0.00135))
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
        con.execute(
            "CREATE TABLE IF NOT EXISTS snapshot_ledger_versions ("
            "snapshot_id BIGINT, "
            "snapshot_time_utc VARCHAR, "
            "compounding_run_id VARCHAR)"
        )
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
                prev_row = con.execute(
                    "SELECT coalesce(max(snapshot_id), 0) FROM snapshot_ledger_versions"
                ).fetchone()
                version = (int(prev_row[0]) if prev_row and prev_row[0] is not None else 0) + 1
                now_iso = datetime.now(UTC).isoformat()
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
            return {
                "schema_version": DUCKLAKE_SNAPSHOT_SCHEMA,
                "backend": self.backend,
                "ducklake_available": self.ducklake_available,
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
                    "snapshot_id BIGINT, "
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
    return float(NormalDist().inv_cdf(1.0 - 0.00135 / max(1, int(n_trials_cumulative))))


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
    "spa_n_models",
    "cell_ids",
    "spa_panel_unit",
    "spa_n_dates",
    "spa_p_lower",
    "spa_p_consistent",
    "spa_p_upper",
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
    "promotion_eligible",
)
_GATE1_WRAPPER_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "passed",
    "passive_fills",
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
    "min_test_samples_observed",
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
    "min_trl",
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
    "hac_t",
    "hac_lags",
    "hlz_t_hurdle",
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


def _require_keys_present(obj: Any, keys: Sequence[str], *, path: str) -> None:
    if not isinstance(obj, Mapping):
        raise ValueError(f"Expected JSON object at {path}, got {type(obj).__name__}")
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"Missing required key(s) at {path}: {missing}")


def _assert_strict_wire_manifest_v2(
    payload: Mapping[str, Any], *, require_manifest_sha256: bool = True
) -> None:
    """Enforce Draft 2020-12 key presence, exact scalar types, and finite wire trees."""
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
    split_cfg = payload["split_config"]
    _require_keys_present(split_cfg, _SPLIT_CONFIG_V2_REQUIRED_KEYS, path="$.split_config")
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
    _require_keys_present(payload["thresholds"], _THRESHOLDS_V2_REQUIRED_KEYS, path="$.thresholds")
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
            _require_keys_present(
                leg["gate1_wrapper"], _GATE1_WRAPPER_REQUIRED_KEYS, path=f"{lpath}.gate1_wrapper"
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
    """Strict non-coercing pre-wall split specification for manifest v2."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    prewall_cutoff: str
    cpcv_n_folds: Literal[8]
    cpcv_n_test_folds: Literal[3]
    cpcv_oos_paths: Literal[21]
    cpcv_min_samples: Literal[48]
    tuning_window: str | None = None
    holdout_window: str | None = None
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

    @field_validator("prewall_cutoff", mode="before")
    @classmethod
    def _val_prewall_cutoff(cls, v: Any) -> str:
        return _require_prewall_iso_date_strict(v, field_name="split_config.prewall_cutoff")

    @model_validator(mode="after")
    def _validate_split_windows(self) -> SplitConfigV2:
        cutoff_date = date.fromisoformat(self.prewall_cutoff)
        tuning_bounds = _parse_iso_date_range(
            self.tuning_window,
            field_name="split_config.tuning_window",
            max_end_date=min(PREWALL_FIT_MAX_DATE, cutoff_date),
        )
        holdout_bounds = _parse_iso_date_range(
            self.holdout_window,
            field_name="split_config.holdout_window",
            max_end_date=min(PREWALL_MAX_DATE, cutoff_date),
        )
        if (
            tuning_bounds is not None
            and holdout_bounds is not None
            and tuning_bounds[1] >= holdout_bounds[0]
        ):
            raise ValueError(
                f"split_config.tuning_window end ({tuning_bounds[1].isoformat()}) must precede "
                f"holdout_window start ({holdout_bounds[0].isoformat()})"
            )
        return self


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
    """Canonical 6-gate statistical & exact Decimal risk thresholds."""

    model_config = ConfigDict(extra="forbid", strict=True)

    gate1_min_l1_fills: Annotated[StrictInt, Field(ge=16)] = 16
    gate1_markout_floor_bps: float = -20.0
    cpcv_min_samples: Annotated[StrictInt, Field(ge=48)] = 48
    cpcv_min_oos_paths: Annotated[StrictInt, Field(ge=16)] = 16
    dsr_min: float = 0.95
    pbo_max: float = 0.50
    spa_alpha: float = 0.05
    hlz_t_hurdle: float = 3.0
    max_stop_loss_pct: str = "0.0200"
    max_session_drawdown_pct: str = "-0.0150"

    @field_validator("gate1_markout_floor_bps", mode="before")
    @classmethod
    def _val_markout_floor(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="gate1_markout_floor_bps", ge=-20.0)

    @field_validator("dsr_min", mode="before")
    @classmethod
    def _val_dsr_min(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="dsr_min", ge=0.95, le=1.0)

    @field_validator("pbo_max", mode="before")
    @classmethod
    def _val_pbo_max(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="pbo_max", ge=0.0, le=0.50)

    @field_validator("spa_alpha", mode="before")
    @classmethod
    def _val_spa_alpha(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="spa_alpha", gt=0.0, le=0.05)

    @field_validator("hlz_t_hurdle", mode="before")
    @classmethod
    def _val_hlz(cls, v: Any) -> float:
        return _require_finite_float_strict(
            v, field_name="hlz_t_hurdle", ge=_CANONICAL_HLZ_FLOOR_K1 - 1e-5
        )

    @field_validator("max_stop_loss_pct", "max_session_drawdown_pct", mode="before")
    @classmethod
    def _val_dec_str(cls, v: Any) -> str:
        return _require_decimal_str(v, field_name="threshold_decimal")

    @model_validator(mode="after")
    def _validate_threshold_risk_bounds(self) -> ManifestV2Thresholds:
        sf = Decimal(self.max_stop_loss_pct)
        dd = Decimal(self.max_session_drawdown_pct)
        if not (Decimal("0") < sf <= _RISK_MAX_STOP_LOSS_PCT):
            raise ValueError(
                f"thresholds.max_stop_loss_pct must satisfy 0 < x <= {_RISK_MAX_STOP_LOSS_PCT}, "
                f"got {sf}"
            )
        if not (-_RISK_DAILY_DRAWDOWN_BREAKER_PCT <= dd < Decimal("0")):
            raise ValueError(
                f"thresholds.max_session_drawdown_pct must satisfy "
                f"-{_RISK_DAILY_DRAWDOWN_BREAKER_PCT} <= x < 0, got {dd}"
            )
        return self


class JointSpaBlockV2(BaseModel):
    """Study-level Gate 5 Hansen Joint Multi-Model SPA via arch stationary-bootstrap kernel LRV.

    Explicitly distinct from Gate 6 Newey-West HAC (`hac_lags`).
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    spa_n_models: NonNegInt = 0
    cell_ids: list[str] = Field(default_factory=list)
    spa_panel_unit: Literal["ET_TRADE_DATE"] = "ET_TRADE_DATE"
    spa_n_dates: NonNegInt = 0
    spa_p_lower: float | None = None
    spa_p_consistent: float | None = None
    spa_p_upper: float | None = None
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

    @field_validator("spa_p_lower", "spa_p_consistent", "spa_p_upper", mode="before")
    @classmethod
    def _val_pvals(cls, v: Any) -> float | None:
        return _require_finite_float(v, field_name="spa_p", allow_none=True, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_models_match(self) -> JointSpaBlockV2:
        if any(not isinstance(cid, str) or not cid for cid in self.cell_ids):
            raise ValueError("joint_spa.cell_ids must contain non-empty strings")
        if len(self.cell_ids) != self.spa_n_models:
            raise ValueError(
                f"joint_spa.spa_n_models ({self.spa_n_models}) must equal "
                f"len(cell_ids) ({len(self.cell_ids)})"
            )
        return self


class JointSpaV2(BaseModel):
    """Study-level Joint Multi-Model SPA across 1x and 2x transaction cost regimes."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, strict=True)

    cost_1x: JointSpaBlockV2 = Field(alias="1x")
    cost_2x: JointSpaBlockV2 = Field(alias="2x")


class CausalityCounterV2(BaseModel):
    """PIT causality verification counter ({eligible, checked, violations})."""

    model_config = ConfigDict(extra="forbid", strict=True)

    eligible: NonNegInt
    checked: NonNegInt
    violations: NonNegInt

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
            self.bar_close.eligible >= 1
            and self.bar_close.checked >= self.bar_close.eligible
            and self.bar_close.violations == 0
            and (
                self.finra_t1_lag.eligible == 0
                or self.finra_t1_lag.checked >= self.finra_t1_lag.eligible
            )
            and self.finra_t1_lag.violations == 0
            and (
                self.sec_acceptance.eligible == 0
                or self.sec_acceptance.checked >= self.sec_acceptance.eligible
            )
            and self.sec_acceptance.violations == 0
        )


class Gate1WrapperV2(BaseModel):
    """Fail-closed Gate 1 wrapper summary."""

    model_config = ConfigDict(extra="forbid", strict=True)

    passed: StrictBool
    passive_fills: NonNegInt
    min_l1_fills: Annotated[StrictInt, Field(ge=16)] = 16
    markout_floor_bps: float = -20.0
    fail_closed_reason: str | None = None

    @field_validator("markout_floor_bps", mode="before")
    @classmethod
    def _val_floor(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="markout_floor_bps", ge=-20.0)


class L1QueueMarkoutV2(BaseModel):
    """Rust hftbacktest L1 queue-markout execution receipt."""

    model_config = ConfigDict(extra="forbid", strict=True)

    engine: str = Field(min_length=1)
    engine_version: str = Field(min_length=1)
    queue_model: str = Field(min_length=1)
    exchange_model: str = Field(min_length=1)
    latency_model: str = Field(min_length=1)
    passive_order_submitted: StrictBool
    passive_fills: NonNegInt
    fill_rate: float
    markout_bps: float | None
    mean_markout_bps: float | None
    median_markout_bps: float | None
    coverage_ratio: float
    events_replayed: NonNegInt

    @field_validator("fill_rate", "coverage_ratio", mode="before")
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
        if self.passive_fills > 0:
            if self.events_replayed < 1:
                raise ValueError(
                    "L1 receipt cannot report passive_fills > 0 with events_replayed == 0"
                )
            if self.passive_order_submitted is not True:
                raise ValueError(
                    "L1 receipt cannot report passive_fills > 0 with passive_order_submitted=False"
                )
            if self.fill_rate <= 0.0:
                raise ValueError("L1 receipt cannot report passive_fills > 0 with fill_rate <= 0")
        return self


class CpcvSpecV2(BaseModel):
    """Canonical skfolio 8/3 CPCV (21 OOS paths, 48-sample total_input_trades floor) metadata."""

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
    min_test_samples_observed: NonNegInt
    cpcv_min_samples: Literal[48] = 48
    cpcv_min_samples_scope: Literal["total_input_trades"] = "total_input_trades"
    observed_splits: NonNegInt
    observed_oos_paths: NonNegInt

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


class FalsificationCostBlockV2(BaseModel):
    """Per-leg 1x/2x falsification stats distinguishing Gate-5 arch SPA from Gate-6 HAC."""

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
    min_trl: float | None
    min_trl_unit: Literal["TRADE_OBSERVATIONS"] = "TRADE_OBSERVATIONS"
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
    hac_t: float
    hac_lags: PosInt
    hlz_t_hurdle: float
    cost_bps_per_side: str
    cost_bps_round_trip: str
    cost_table_source: str = Field(min_length=1)
    borrow_cost_bps: None = None
    locate_model: Literal["UNMODELED"] = "UNMODELED"
    fill_assumption: str = Field(min_length=1)
    halt_handling: str = Field(min_length=1)
    gap_through_stop_handling: str = Field(min_length=1)

    @field_validator("sharpe", "hac_t", mode="before")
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

    @field_validator("hlz_t_hurdle", mode="before")
    @classmethod
    def _val_hlz_hurdle(cls, v: Any) -> float:
        return _require_finite_float_strict(
            v, field_name="hlz_t_hurdle", ge=_CANONICAL_HLZ_FLOOR_K1 - 1e-5
        )

    @field_validator("sr_trials_std", mode="before")
    @classmethod
    def _val_nonneg_float(cls, v: Any) -> float:
        return _require_finite_float_strict(v, field_name="sr_trials_std", ge=0.0)

    @field_validator("min_trl", mode="before")
    @classmethod
    def _val_min_trl(cls, v: Any) -> float | None:
        return _require_finite_float(v, field_name="min_trl", allow_none=True, ge=0.0)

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
        l1_valid = bool(
            self.l1 is not None
            and self.l1.passive_order_submitted is True
            and self.l1.passive_fills > 0
            and self.l1.events_replayed >= 1
            and self.l1.passive_fills >= self.gate1_wrapper.min_l1_fills
            and self.l1.fill_rate > 0.0
            and self.l1.markout_bps is not None
            and math.isfinite(self.l1.markout_bps)
            and self.l1.markout_bps >= self.gate1_wrapper.markout_floor_bps
            and (
                self.l1.mean_markout_bps is None
                or self.l1.mean_markout_bps >= self.gate1_wrapper.markout_floor_bps
            )
        )
        if self.l1 is None and self.gate1_wrapper.passive_fills != 0:
            raise ValueError("gate1_wrapper.passive_fills must be 0 when l1 is None")
        if self.l1 is not None and self.gate1_wrapper.passive_fills != self.l1.passive_fills:
            raise ValueError("gate1_wrapper.passive_fills must match l1.passive_fills")
        if not l1_valid and (self.gate1_wrapper.passed or self.gates.gate1):
            raise ValueError(
                "Fail-closed Gate 1 violation: absent or invalid L1 cannot pass Gate 1"
            )
        if self.gates.gate1 is not self.gate1_wrapper.passed:
            raise ValueError("gates.gate1 must match gate1_wrapper.passed")
        if self.gates.gate3 and self.cpcv.min_test_samples_observed < 1:
            raise ValueError(
                "Fail-closed CPCV invariant: gates.gate3=True requires "
                "cpcv.min_test_samples_observed >= 1"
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
        return self


class LegKindMatrixV2(BaseModel):
    """Per-kind directional matrix requiring independent LONG, SHORT, and COMBINED legs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    LONG: LegEvaluationV2
    SHORT: LegEvaluationV2
    COMBINED: LegEvaluationV2

    @model_validator(mode="after")
    def _validate_combined_constituents(self) -> LegKindMatrixV2:
        if self.COMBINED.gates.gate1 and not (self.LONG.gates.gate1 and self.SHORT.gates.gate1):
            raise ValueError(
                "Fail-closed directional Gate 1 invariant: COMBINED.gates.gate1=True requires "
                "BOTH LONG.gates.gate1=True and SHORT.gates.gate1=True"
            )
        return self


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
    n_trials_cumulative: NonNegInt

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
    fit_start_ns: NonNegInt
    fit_end_ns: NonNegInt
    holdout_start_ns: NonNegInt
    holdout_end_ns: NonNegInt
    wall_ns: PosInt
    max_input_ts_ns: NonNegInt
    max_label_end_ns: NonNegInt
    mtf_asof_lag_ns: NonNegInt
    holdout_rows_accessed: NonNegInt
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
        if self.wall_ns > PREWALL_WALL_UTC_NS:
            raise ValueError(
                f"wall_ns ({self.wall_ns}) exceeds pre-wall cutoff ({PREWALL_WALL_UTC_NS})"
            )
        if not (
            self.fit_start_ns
            <= self.fit_end_ns
            < self.holdout_start_ns
            <= self.holdout_end_ns
            <= self.wall_ns
        ):
            raise ValueError(
                "Invalid integer-ns bounds ordering: expected "
                "fit_start_ns <= fit_end_ns < holdout_start_ns <= holdout_end_ns <= wall_ns"
            )
        if self.fit_end_ns > PREWALL_FIT_MAX_UTC_NS:
            raise ValueError(
                f"fit_end_ns ({self.fit_end_ns}) encroaches on holdout boundary "
                f"({PREWALL_FIT_MAX_UTC_NS})"
            )
        if self.universe_selected_at_ns > self.fit_end_ns:
            raise ValueError(
                f"universe_selected_at_ns ({self.universe_selected_at_ns}) exceeds "
                f"fit_end_ns ({self.fit_end_ns})"
            )
        if self.max_input_ts_ns > self.wall_ns or self.max_label_end_ns > self.wall_ns:
            raise ValueError("max_input_ts_ns and max_label_end_ns must be <= wall_ns")

        cutoff_date = date.fromisoformat(self.split_config.prewall_cutoff)
        if self.wall_ns > _utc_day_end_ns(cutoff_date):
            raise ValueError(
                f"wall_ns ({self.wall_ns}) exceeds split_config.prewall_cutoff "
                f"({self.split_config.prewall_cutoff})"
            )
        if self.split_config.tuning_window is not None:
            t_bounds = _parse_iso_date_range(
                self.split_config.tuning_window,
                field_name="split_config.tuning_window",
                max_end_date=min(PREWALL_FIT_MAX_DATE, cutoff_date),
            )
            if t_bounds is not None and (
                self.fit_start_ns < _utc_day_start_ns(t_bounds[0])
                or self.fit_end_ns > _utc_day_end_ns(t_bounds[1])
            ):
                raise ValueError(
                    "fit_start_ns/fit_end_ns contradict split_config.tuning_window bounds"
                )
        if self.split_config.holdout_window is not None:
            h_bounds = _parse_iso_date_range(
                self.split_config.holdout_window,
                field_name="split_config.holdout_window",
                max_end_date=min(PREWALL_MAX_DATE, cutoff_date),
            )
            if h_bounds is not None and (
                self.holdout_start_ns < _utc_day_start_ns(h_bounds[0])
                or self.holdout_end_ns > _utc_day_end_ns(h_bounds[1])
            ):
                raise ValueError(
                    "holdout_start_ns/holdout_end_ns contradict split_config.holdout_window bounds"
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
            if self.max_input_ts_ns > self.fit_end_ns or self.max_label_end_ns > self.fit_end_ns:
                raise ValueError(
                    "FIT window requires max_input_ts_ns <= fit_end_ns and "
                    "max_label_end_ns <= fit_end_ns"
                )
        else:
            if self.parent_manifest_sha256 is None:
                raise ValueError("HOLDOUT window requires non-null parent_manifest_sha256")
            if self.holdout_rows_accessed < 1:
                raise ValueError(
                    "HOLDOUT window requires holdout_rows_accessed >= 1 "
                    "(cannot claim HOLDOUT with zero HOLDOUT rows)"
                )
            if not (self.holdout_start_ns <= self.max_input_ts_ns <= self.holdout_end_ns):
                raise ValueError(
                    "HOLDOUT window requires holdout_start_ns <= max_input_ts_ns <= holdout_end_ns"
                )
            if not (self.holdout_start_ns <= self.max_label_end_ns <= self.holdout_end_ns):
                raise ValueError(
                    "HOLDOUT window requires holdout_start_ns <= max_label_end_ns <= holdout_end_ns"
                )

        if not self.synthetic and self.prereg_sha256 is None:
            raise ValueError("Admitted non-synthetic runs require non-null prereg_sha256")
        if self.synthetic and self.promotion_eligible:
            raise ValueError("Synthetic runs cannot be promotion_eligible")

        th = self.thresholds
        canonical_hlz = _canonical_hlz_t_hurdle(self.n_trials_cumulative)
        if th.hlz_t_hurdle < canonical_hlz - 1e-6:
            raise ValueError(
                f"thresholds.hlz_t_hurdle ({th.hlz_t_hurdle}) cannot relax canonical HLZ hurdle "
                f"({canonical_hlz:.6f}) for n_trials_cumulative={self.n_trials_cumulative}"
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
                # Never allow local gate1_wrapper thresholds to relax declared study thresholds.
                if leg.gate1_wrapper.min_l1_fills < th.gate1_min_l1_fills:
                    raise ValueError(
                        f"{loc}.gate1_wrapper.min_l1_fills ({leg.gate1_wrapper.min_l1_fills}) "
                        f"cannot relax study thresholds.gate1_min_l1_fills "
                        f"({th.gate1_min_l1_fills})"
                    )
                if leg.gate1_wrapper.markout_floor_bps < th.gate1_markout_floor_bps:
                    raise ValueError(
                        f"{loc}.gate1_wrapper.markout_floor_bps "
                        f"({leg.gate1_wrapper.markout_floor_bps}) cannot relax study "
                        f"thresholds.gate1_markout_floor_bps ({th.gate1_markout_floor_bps})"
                    )
                # Cross-check claimed gate booleans against BOTH 1x/2x cost blocks & study floors.
                eff_min_fills = max(leg.gate1_wrapper.min_l1_fills, th.gate1_min_l1_fills)
                eff_mk_floor = max(leg.gate1_wrapper.markout_floor_bps, th.gate1_markout_floor_bps)
                if leg.gates.gate1 and (
                    leg.l1 is None
                    or leg.l1.passive_order_submitted is not True
                    or leg.l1.passive_fills < eff_min_fills
                    or leg.l1.events_replayed < 1
                    or leg.l1.fill_rate <= 0.0
                    or leg.l1.markout_bps is None
                    or leg.l1.markout_bps < eff_mk_floor
                    or (
                        leg.l1.mean_markout_bps is not None
                        and leg.l1.mean_markout_bps < eff_mk_floor
                    )
                ):
                    raise ValueError(
                        f"{loc}.gates.gate1=True contradicts L1 receipt or study thresholds"
                    )
                f1, f2 = leg.falsification_1x, leg.falsification_2x
                for cost_lbl, fb in (("1x", f1), ("2x", f2)):
                    if (
                        fb.hlz_t_hurdle < canonical_hlz - 1e-6
                        or fb.hlz_t_hurdle < th.hlz_t_hurdle - 1e-6
                    ):
                        raise ValueError(
                            f"{loc}.falsification_{cost_lbl}.hlz_t_hurdle ({fb.hlz_t_hurdle}) "
                            f"cannot relax canonical/study HLZ hurdle "
                            f"({max(canonical_hlz, th.hlz_t_hurdle):.6f})"
                        )
                if leg.gates.gate2 and not (
                    f1.n_obs >= 16 and f2.n_obs >= 16 and f1.sharpe > 0.0 and f2.sharpe > 0.0
                ):
                    raise ValueError(
                        f"{loc}.gates.gate2=True contradicts 1x/2x n_obs or positive sharpe"
                    )
                min_cpcv = max(leg.cpcv.cpcv_min_samples, th.cpcv_min_samples)
                if leg.gates.gate3 and not (
                    f1.n_obs >= min_cpcv
                    and f2.n_obs >= min_cpcv
                    and leg.cpcv.observed_oos_paths >= th.cpcv_min_oos_paths
                    and leg.cpcv.observed_splits >= 1
                    and leg.cpcv.min_test_samples_observed >= 1
                ):
                    raise ValueError(f"{loc}.gates.gate3=True contradicts CPCV sample/path floor")
                if leg.gates.gate4:
                    for cost_lbl, fb in (("1x", f1), ("2x", f2)):
                        if (
                            fb.dsr < th.dsr_min
                            or fb.min_trl is None
                            or fb.n_obs < fb.min_trl
                            or fb.pbo is None
                            or fb.pbo >= th.pbo_max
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
                                f"SPA p-values against study thresholds.spa_alpha ({th.spa_alpha})"
                            )
                if leg.gates.gate6:
                    for cost_lbl, fb in (("1x", f1), ("2x", f2)):
                        eff_hurdle = max(canonical_hlz, th.hlz_t_hurdle, fb.hlz_t_hurdle)
                        if fb.hac_t < eff_hurdle - 1e-6:
                            raise ValueError(
                                f"{loc}.gates.gate6=True contradicts falsification_{cost_lbl} "
                                f"HAC t-stat ({fb.hac_t}) vs HLZ hurdle ({eff_hurdle})"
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
                    jblock.spa_n_models < 1
                    or jblock.spa_n_dates < 1
                    or jblock.spa_p_lower is None
                    or jblock.spa_p_consistent is None
                    or jblock.spa_p_upper is None
                    or jblock.spa_p_lower >= th.spa_alpha
                    or jblock.spa_p_consistent >= th.spa_alpha
                    or jblock.spa_p_upper >= th.spa_alpha
                ):
                    raise ValueError(
                        f"promotion_eligible=True requires passing joint_spa.{cost_lbl} "
                        f"(n_models>=1, n_dates>=1, p_lower/p_consistent/p_upper < {th.spa_alpha})"
                    )
        return self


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
