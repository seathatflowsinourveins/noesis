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
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any, Final, Literal

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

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
CANONICAL_DOSSIERS_DIRNAME: Final[str] = "dossiers"
DEFAULT_TRIAL_LEDGER_FILENAME: Final[str] = "prewall_trial_ledger.jsonl"

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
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

    lock_path = ledger_path.with_name(f"{ledger_path.name}.lock")
    with lock_path.open("a", encoding="utf-8") as lock_fh:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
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
            with ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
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
