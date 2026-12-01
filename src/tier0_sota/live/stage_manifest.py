"""Packaged ADR-0045 stage manifest contract and ADR-0046 scan/release digest resolver."""

from __future__ import annotations

import hashlib
import json
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TypeGuard

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tier0_sota.release_digest import release_code_digest

Stage = Literal["E2E", "AUTOMATIC_SIZING"]
LIVE: Final[str] = "LIVE_EXECUTION_ENABLED"
MICRO: Final[str] = "TIER0_LIVE_MICRO_1SHARE_ENABLED"
DYNAMIC: Final[str] = "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED"
LEVERAGE: Final[str] = "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED"
CHECKLIST_IDS: Final[tuple[Literal["record", "shared_sizer", "sim_e2e", "protection"], ...]] = (
    "record",
    "shared_sizer",
    "sim_e2e",
    "protection",
)

SCAN_CODE_DIGEST_FIELD: Final[str] = "scan_code_digest"
RELEASE_MANIFEST_FILENAME: Final[str] = "RELEASE_MANIFEST.sha256"
SCAN_ROW_COLLECTION_KEYS: Final[tuple[str, ...]] = (
    "entries",
    "rows",
    "early_stage_ignition_movers",
    "full_market_top_movers",
    "first_hint_unusual_volume_movers",
    "unusual_volume_anomalies",
)
_HEX_DIGITS: Final[frozenset[str]] = frozenset("0123456789abcdef")

ScanDigestStatus = Literal[
    "MATCH",
    "MISSING_SCAN_DIGEST",
    "INVALID_SCAN_DIGEST",
    "INCONSISTENT_SCAN_DIGEST",
    "RELEASE_DIGEST_UNAVAILABLE",
    "MISMATCH",
]


@dataclass(frozen=True)
class StageContract:
    scanner_entry_max_qty: int | None
    sizing: Literal["true", "false"]
    requires_exit_checklist: bool

    @property
    def flags(self) -> dict[str, str]:
        return {LIVE: "false", MICRO: "true", DYNAMIC: self.sizing, LEVERAGE: self.sizing}


STAGES: dict[Stage, StageContract] = {
    "E2E": StageContract(1, "false", False),
    "AUTOMATIC_SIZING": StageContract(None, "true", True),
}


class Evidence(BaseModel):
    """A hand-entered pointer for a later verifier to resolve."""

    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["test", "artifact", "commit", "mlflow_run"]
    ref: str = Field(min_length=3)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _artifact_needs_digest(self) -> Evidence:
        if self.kind == "artifact" and self.sha256 is None:
            raise ValueError("artifact evidence requires a sha256")
        return self


class ChecklistItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: Literal["record", "shared_sizer", "sim_e2e", "protection"]
    requirement: str = Field(min_length=20)
    passed: bool
    evidence: list[Evidence]

    @model_validator(mode="after")
    def _passed_needs_evidence(self) -> ChecklistItem:
        if self.passed and not self.evidence:
            raise ValueError(f"checklist item {self.id!r} passed without evidence")
        return self


class LiveE2EStageManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["tier0.live_e2e_stage.v1"]
    adr: Literal["ADR-0045"]
    stage: Stage
    scanner_entry_max_qty: int | None
    launch_flags: dict[str, Literal["true", "false"]]
    exit_checklist: list[ChecklistItem]
    exit_checklist_passed: bool

    @model_validator(mode="after")
    def _truth_table(self) -> LiveE2EStageManifest:
        contract = STAGES[self.stage]
        if self.launch_flags != contract.flags:
            raise ValueError(f"launch_flags must match the four governed flags for {self.stage}")
        if self.scanner_entry_max_qty != contract.scanner_entry_max_qty:
            raise ValueError(f"invalid scanner entry quantity for {self.stage}")
        if tuple(item.id for item in self.exit_checklist) != CHECKLIST_IDS:
            raise ValueError(f"exit_checklist ids must be exactly {CHECKLIST_IDS}")
        if self.exit_checklist_passed != all(item.passed for item in self.exit_checklist):
            raise ValueError("exit_checklist_passed must equal the conjunction of the items")
        if contract.requires_exit_checklist and not self.exit_checklist_passed:
            raise ValueError(f"{self.stage} requires the completed exit checklist")
        return self


class InvalidScanDigestError(ValueError):
    """Raised when a scan payload carries a malformed scan_code_digest value."""


class InconsistentScanDigestError(ValueError):
    """Raised when top-level and row scan_code_digest stamps disagree."""


@dataclass(frozen=True)
class ScanDigestComparison:
    """Structured fail-closed comparison between a scan artifact and a release digest."""

    status: ScanDigestStatus
    scan_code_digest: str | None
    release_code_digest: str | None
    ok: bool
    detail: str


def is_valid_sha256_hex(value: object) -> TypeGuard[str]:
    """Return True iff value is a 64-character lowercase hexadecimal SHA-256 digest."""
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_DIGITS for ch in value)


def _require_real_src_dir(root: Path) -> Path:
    src_dir = root / "src"
    src_stat = src_dir.lstat()
    if not stat.S_ISDIR(src_stat.st_mode):
        raise NotADirectoryError(f"Release src path is not a real directory: {src_dir}")
    return src_dir


def resolve_running_code_root() -> Path:
    """Resolve the enclosing code root (editable checkout or frozen live release)."""
    abs_here = Path(__file__).absolute()
    if len(abs_here.parents) < 4 or abs_here.parents[2].name != "src":
        raise FileNotFoundError(
            f"Running module path is not inside a src/tier0_sota tree: {abs_here}"
        )
    _require_real_src_dir(abs_here.parents[3])
    resolved_here = Path(__file__).resolve()
    if len(resolved_here.parents) < 4 or resolved_here.parents[2].name != "src":
        raise FileNotFoundError(
            f"Resolved module path is not inside a src/tier0_sota tree: {resolved_here}"
        )
    resolved_root = resolved_here.parents[3]
    _require_real_src_dir(resolved_root)
    if not (resolved_root / "src" / "tier0_sota").is_dir():
        raise FileNotFoundError(f"Resolved code root missing src/tier0_sota: {resolved_root}")
    return resolved_root


def resolve_running_code_digest(root: Path | str | None = None) -> str:
    """Compute the canonical release_code_digest for the running tree or explicit root."""
    code_root = resolve_running_code_root() if root is None else Path(root)
    _require_real_src_dir(code_root)
    return release_code_digest(code_root)


def _read_release_manifest_digest(manifest_path: Path) -> tuple[str, list[str]]:
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    headers = [
        line.removeprefix("# files_sha256=").strip()
        for line in lines
        if line.startswith("# files_sha256=")
    ]
    if len(headers) != 1:
        raise ValueError(
            f"{RELEASE_MANIFEST_FILENAME} must contain exactly one '# files_sha256=' header "
            f"(found {len(headers)}): {manifest_path}"
        )
    recorded = headers[0]
    if not is_valid_sha256_hex(recorded):
        raise ValueError(
            f"{RELEASE_MANIFEST_FILENAME} has invalid files_sha256 digest: {recorded!r}"
        )
    body_lines = [line for line in lines if not line.startswith("#")]
    if body_lines == [""]:
        body_lines = []
    return recorded, body_lines


def resolve_release_digest(release_root: Path | str) -> str:
    """Compute release_code_digest and verify RELEASE_MANIFEST.sha256 agreement if present."""
    root = Path(release_root)
    _require_real_src_dir(root)
    computed = release_code_digest(root)
    manifest_path = root / RELEASE_MANIFEST_FILENAME
    try:
        manifest_stat = manifest_path.lstat()
    except FileNotFoundError:
        return computed
    if not stat.S_ISREG(manifest_stat.st_mode):
        raise ValueError(f"{RELEASE_MANIFEST_FILENAME} must be a regular file: {manifest_path}")
    recorded, body_lines = _read_release_manifest_digest(manifest_path)
    if recorded != computed:
        raise ValueError(
            f"{RELEASE_MANIFEST_FILENAME} files_sha256 mismatch: "
            f"manifest={recorded} computed={computed}"
        )
    if body_lines:
        body_digest = hashlib.sha256(
            b"\n".join(line.encode("utf-8") for line in body_lines) + b"\n"
        ).hexdigest()
        if body_digest != computed:
            raise ValueError(
                f"{RELEASE_MANIFEST_FILENAME} file-list digest mismatch: "
                f"manifest_body={body_digest} computed={computed}"
            )
    return computed


def _inspect_scan_code_digest(
    scan_payload: Mapping[str, Any],
) -> tuple[Literal["VALID", "MISSING", "INVALID", "INCONSISTENT"], str | None, str]:
    if not isinstance(scan_payload, Mapping):
        return "INVALID", None, "Scan payload must be a mapping"

    observed: list[tuple[str, Any]] = []
    partial_collections: list[str] = []

    if SCAN_CODE_DIGEST_FIELD in scan_payload:
        observed.append(("top-level", scan_payload[SCAN_CODE_DIGEST_FIELD]))

    for key in SCAN_ROW_COLLECTION_KEYS:
        if key not in scan_payload:
            continue
        rows = scan_payload[key]
        if rows is None:
            continue
        if not isinstance(rows, (list, tuple)):
            return "INVALID", None, f"{key} must be a sequence of row mappings"
        stamped_in_collection = 0
        unstamped_in_collection = 0
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                return "INVALID", None, f"{key}[{idx}] must be a mapping"
            if SCAN_CODE_DIGEST_FIELD in row:
                observed.append((f"{key}[{idx}]", row[SCAN_CODE_DIGEST_FIELD]))
                stamped_in_collection += 1
            else:
                unstamped_in_collection += 1
        if stamped_in_collection > 0 and unstamped_in_collection > 0:
            partial_collections.append(key)

    if not observed or all(val is None for _, val in observed):
        return "MISSING", None, f"Missing {SCAN_CODE_DIGEST_FIELD} on scan payload and rows"

    for loc, val in observed:
        if val is not None and not is_valid_sha256_hex(val):
            return (
                "INVALID",
                None,
                f"Invalid {SCAN_CODE_DIGEST_FIELD} at {loc}: "
                "expected 64-char lowercase SHA-256 hex",
            )

    null_locs = [loc for loc, val in observed if val is None]
    if null_locs:
        return (
            "INCONSISTENT",
            None,
            f"Inconsistent {SCAN_CODE_DIGEST_FIELD}: null at {', '.join(null_locs)} "
            "alongside stamped values",
        )

    if partial_collections:
        return (
            "INCONSISTENT",
            None,
            f"Inconsistent {SCAN_CODE_DIGEST_FIELD}: partially stamped row collection(s): "
            f"{', '.join(partial_collections)}",
        )

    distinct = list(dict.fromkeys(str(val) for _, val in observed))
    if len(distinct) > 1:
        sample = ", ".join(f"{loc}={str(val)[:12]}" for loc, val in observed[:4])
        return (
            "INCONSISTENT",
            None,
            f"Inconsistent {SCAN_CODE_DIGEST_FIELD} across scan payload/rows "
            f"({len(distinct)} distinct digests: {sample})",
        )

    return "VALID", distinct[0], "valid"


def extract_scan_code_digest(scan_payload: Mapping[str, Any]) -> str | None:
    """Extract and validate scan_code_digest across top-level payload and scan rows."""
    state, digest, detail = _inspect_scan_code_digest(scan_payload)
    if state == "VALID":
        return digest
    if state == "MISSING":
        return None
    if state == "INVALID":
        raise InvalidScanDigestError(detail)
    raise InconsistentScanDigestError(detail)


def _resolve_expected_release_digest(
    *,
    release_root: Path | str | None,
    expected_digest: str | None,
) -> tuple[str | None, str | None]:
    if expected_digest is not None:
        if not is_valid_sha256_hex(expected_digest):
            return None, "expected_digest must be a 64-char lowercase SHA-256 hex string"
        if release_root is not None:
            try:
                computed = resolve_release_digest(release_root)
            except (OSError, ValueError) as exc:
                return None, f"Release digest unavailable: {exc}"
            if computed != expected_digest:
                return (
                    None,
                    f"Release root digest {computed} disagrees with expected_digest "
                    f"{expected_digest}",
                )
        return expected_digest, None
    try:
        computed = (
            resolve_release_digest(release_root)
            if release_root is not None
            else resolve_running_code_digest()
        )
    except (OSError, ValueError) as exc:
        return None, f"Release digest unavailable: {exc}"
    return computed, None


def compare_scan_and_release_digests(
    scan_payload: Mapping[str, Any],
    *,
    release_root: Path | str | None = None,
    expected_digest: str | None = None,
) -> ScanDigestComparison:
    """Compare a scan payload's scan_code_digest against a release tree or expected digest."""
    release_digest, release_err = _resolve_expected_release_digest(
        release_root=release_root,
        expected_digest=expected_digest,
    )
    scan_state, scan_digest, scan_detail = _inspect_scan_code_digest(scan_payload)
    if scan_state == "MISSING":
        return ScanDigestComparison(
            status="MISSING_SCAN_DIGEST",
            scan_code_digest=None,
            release_code_digest=release_digest,
            ok=False,
            detail=scan_detail,
        )
    if scan_state == "INVALID":
        return ScanDigestComparison(
            status="INVALID_SCAN_DIGEST",
            scan_code_digest=None,
            release_code_digest=release_digest,
            ok=False,
            detail=scan_detail,
        )
    if scan_state == "INCONSISTENT":
        return ScanDigestComparison(
            status="INCONSISTENT_SCAN_DIGEST",
            scan_code_digest=None,
            release_code_digest=release_digest,
            ok=False,
            detail=scan_detail,
        )
    if release_digest is None:
        return ScanDigestComparison(
            status="RELEASE_DIGEST_UNAVAILABLE",
            scan_code_digest=scan_digest,
            release_code_digest=None,
            ok=False,
            detail=release_err or "Release digest unavailable",
        )
    if scan_digest != release_digest:
        return ScanDigestComparison(
            status="MISMATCH",
            scan_code_digest=scan_digest,
            release_code_digest=release_digest,
            ok=False,
            detail=f"Scan digest {scan_digest} != release digest {release_digest}",
        )
    return ScanDigestComparison(
        status="MATCH",
        scan_code_digest=scan_digest,
        release_code_digest=release_digest,
        ok=True,
        detail="Scan code digest matches release code digest",
    )


def load_and_compare_scan_artifact(
    scan_path: Path | str,
    *,
    release_root: Path | str | None = None,
    expected_digest: str | None = None,
) -> ScanDigestComparison:
    """Read a JSON scan artifact from disk and compare its scan_code_digest fail-closed."""
    path = Path(scan_path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        release_digest, _ = _resolve_expected_release_digest(
            release_root=release_root,
            expected_digest=expected_digest,
        )
        return ScanDigestComparison(
            status="MISSING_SCAN_DIGEST",
            scan_code_digest=None,
            release_code_digest=release_digest,
            ok=False,
            detail=f"Failed to read scan artifact {path}: {exc}",
        )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        release_digest, _ = _resolve_expected_release_digest(
            release_root=release_root,
            expected_digest=expected_digest,
        )
        return ScanDigestComparison(
            status="INVALID_SCAN_DIGEST",
            scan_code_digest=None,
            release_code_digest=release_digest,
            ok=False,
            detail=f"Invalid JSON in scan artifact {path}: {exc}",
        )
    if not isinstance(payload, Mapping):
        release_digest, _ = _resolve_expected_release_digest(
            release_root=release_root,
            expected_digest=expected_digest,
        )
        return ScanDigestComparison(
            status="INVALID_SCAN_DIGEST",
            scan_code_digest=None,
            release_code_digest=release_digest,
            ok=False,
            detail=f"Scan artifact {path} root must be a JSON object",
        )
    return compare_scan_and_release_digests(
        payload,
        release_root=release_root,
        expected_digest=expected_digest,
    )


__all__ = [
    "CHECKLIST_IDS",
    "DYNAMIC",
    "LEVERAGE",
    "LIVE",
    "MICRO",
    "RELEASE_MANIFEST_FILENAME",
    "SCAN_CODE_DIGEST_FIELD",
    "SCAN_ROW_COLLECTION_KEYS",
    "STAGES",
    "ChecklistItem",
    "Evidence",
    "InconsistentScanDigestError",
    "InvalidScanDigestError",
    "LiveE2EStageManifest",
    "ScanDigestComparison",
    "ScanDigestStatus",
    "Stage",
    "StageContract",
    "compare_scan_and_release_digests",
    "extract_scan_code_digest",
    "is_valid_sha256_hex",
    "load_and_compare_scan_artifact",
    "resolve_release_digest",
    "resolve_running_code_digest",
    "resolve_running_code_root",
]
