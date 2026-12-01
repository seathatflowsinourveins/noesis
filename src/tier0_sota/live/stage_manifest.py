"""Packaged ADR-0045 stage manifest contract and ADR-0046 scan/release digest resolver."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Iterator, Mapping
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
FROZEN_RELEASES_DIR_NAME: Final[str] = "tier0-live-releases"
_RELEASE_DIR_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{12}$")
SCAN_ROW_COLLECTION_KEYS: Final[tuple[str, ...]] = (
    "entries",
    "rows",
    "early_stage_ignition_movers",
    "full_market_top_movers",
    "first_hint_unusual_volume_movers",
    "unusual_volume_anomalies",
)
GRAND_RANKING_ROW_COLLECTION_KEYS: Final[tuple[str, ...]] = (
    "top_candidates",
    "landscape_extreme_movers",
    "lossless_high_liq_mid_large_caps",
    "disarmed_candidates",
)
SYMBOL_DECISION_COLLECTION_KEYS: Final[tuple[str, ...]] = (
    "symbol_mtf_decisions",
    "per_symbol_decisions",
)
NESTED_GRAND_RANKING_KEYS: Final[tuple[str, ...]] = (
    "grand_market_ranking",
    "grand_ranking",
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


def _assert_only_regular_files_and_dirs(root_dir: Path, *, label: str) -> None:
    """Fail closed if any descendant under root_dir is a symlink, FIFO, socket, or device."""
    stack = [root_dir]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for entry in it:
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(st.st_mode):
                    stack.append(Path(entry.path))
                elif stat.S_ISREG(st.st_mode):
                    continue
                else:
                    raise ValueError(
                        f"Non-regular, non-directory entry under {label}: {entry.path}"
                    )


def _iter_canonical_source_files(path: Path) -> Iterator[Path]:
    st = path.lstat()
    if stat.S_ISDIR(st.st_mode) and path.name != "__pycache__":
        for child in path.iterdir():
            yield from _iter_canonical_source_files(child)
    elif stat.S_ISREG(st.st_mode) and not path.name.endswith(".pyc"):
        yield path


def _iter_all_regular_files(path: Path) -> Iterator[Path]:
    """Yield every regular file under path without excluding bytecode or __pycache__."""
    st = path.lstat()
    if stat.S_ISDIR(st.st_mode):
        for child in path.iterdir():
            yield from _iter_all_regular_files(child)
    elif stat.S_ISREG(st.st_mode):
        yield path


def _manifest_lines_for_files(
    base_root: Path,
    files: Iterable[Path],
    *,
    logical_prefix: str = "",
) -> list[bytes]:
    """Compute canonical sha256sum lines sorted in C-locale byte order."""
    lines: list[bytes] = []
    ordered_files = sorted(
        files,
        key=lambda p: os.fsencode(f"{logical_prefix}{p.relative_to(base_root).as_posix()}"),
    )
    for path in ordered_files:
        name = os.fsencode(f"{logical_prefix}{path.relative_to(base_root).as_posix()}")
        if b"\n" in name:
            raise ValueError(f"newline in a release source path: {path!r}")
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest().encode("ascii")
        escaped = name.replace(b"\\", b"\\\\").replace(b"\r", b"\\r")
        prefix = b"\\" if escaped != name else b""
        lines.append(prefix + checksum + b"  " + escaped)
    return lines


def _canonical_source_manifest_lines(
    base_root: Path,
    subtree_dir: Path,
    *,
    logical_prefix: str = "",
) -> list[bytes]:
    """Compute canonical sha256sum lines matching release_digest.release_code_digest."""
    return _manifest_lines_for_files(
        base_root,
        _iter_canonical_source_files(subtree_dir),
        logical_prefix=logical_prefix,
    )


def _digest_manifest_lines(lines: list[bytes]) -> str:
    return hashlib.sha256(b"\n".join(lines) + b"\n").hexdigest()


def _installed_package_code_digest(pkg_dir: Path) -> str:
    """Compute canonical #209 src/tier0_sota/... digest for an installed wheel package."""
    pkg_stat = pkg_dir.lstat()
    if not stat.S_ISDIR(pkg_stat.st_mode):
        raise NotADirectoryError(f"Installed package path is not a real directory: {pkg_dir}")
    if pkg_dir.name != "tier0_sota":
        raise FileNotFoundError(f"Expected installed tier0_sota package directory, got: {pkg_dir}")
    init_stat = (pkg_dir / "__init__.py").lstat()
    if not stat.S_ISREG(init_stat.st_mode):
        raise FileNotFoundError(f"Installed package missing regular __init__.py: {pkg_dir}")
    _assert_only_regular_files_and_dirs(pkg_dir, label=f"installed package ({pkg_dir})")
    lines = _canonical_source_manifest_lines(pkg_dir.parent, pkg_dir, logical_prefix="src/")
    if not lines:
        raise FileNotFoundError(f"Installed package contains no source files: {pkg_dir}")
    return _digest_manifest_lines(lines)


def _lstat_exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _is_regular_file(path: Path) -> bool:
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(st.st_mode)


def _is_git_metadata_entry(path: Path) -> bool:
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)


def _is_frozen_release_root(code_root: Path) -> bool:
    """Return True when a src/-bearing code root must be verified as a frozen release."""
    abs_root = code_root.absolute()
    resolved_root = code_root.resolve()
    if (
        _lstat_exists(code_root / RELEASE_MANIFEST_FILENAME)
        or _lstat_exists(resolved_root / RELEASE_MANIFEST_FILENAME)
        or FROZEN_RELEASES_DIR_NAME in abs_root.parts
        or FROZEN_RELEASES_DIR_NAME in resolved_root.parts
        or _RELEASE_DIR_NAME_RE.fullmatch(resolved_root.name) is not None
    ):
        return True
    has_pyproject = _is_regular_file(resolved_root / "pyproject.toml")
    has_git_checkout = has_pyproject and _is_git_metadata_entry(resolved_root / ".git")
    has_packaged_source_layout = has_pyproject and _is_regular_file(resolved_root / "uv.lock")
    return not (has_git_checkout or has_packaged_source_layout)


def resolve_running_code_root() -> Path:
    """Resolve the enclosing code root (editable checkout, frozen live release, or wheel pkg)."""
    abs_here = Path(__file__).absolute()
    resolved_here = Path(__file__).resolve()
    if len(abs_here.parents) >= 4 and abs_here.parents[2].name == "src":
        _require_real_src_dir(abs_here.parents[3])
        if len(resolved_here.parents) < 4 or resolved_here.parents[2].name != "src":
            raise FileNotFoundError(
                f"Resolved module path is not inside a src/tier0_sota tree: {resolved_here}"
            )
        resolved_root = resolved_here.parents[3]
        _require_real_src_dir(resolved_root)
        if not (resolved_root / "src" / "tier0_sota").is_dir():
            raise FileNotFoundError(f"Resolved code root missing src/tier0_sota: {resolved_root}")
        return resolved_root

    if (
        len(abs_here.parents) >= 3
        and abs_here.parents[0].name == "live"
        and abs_here.parents[1].name == "tier0_sota"
    ):
        abs_pkg = abs_here.parents[1]
        if not stat.S_ISDIR(abs_pkg.lstat().st_mode):
            raise NotADirectoryError(f"Installed package path is not a real directory: {abs_pkg}")
        if (
            len(resolved_here.parents) < 3
            or resolved_here.parents[0].name != "live"
            or resolved_here.parents[1].name != "tier0_sota"
        ):
            raise FileNotFoundError(
                f"Resolved module path is not inside tier0_sota/live: {resolved_here}"
            )
        resolved_pkg = resolved_here.parents[1]
        if not stat.S_ISDIR(resolved_pkg.lstat().st_mode):
            raise NotADirectoryError(
                f"Resolved package path is not a real directory: {resolved_pkg}"
            )
        init_stat = (resolved_pkg / "__init__.py").lstat()
        if not stat.S_ISREG(init_stat.st_mode):
            raise FileNotFoundError(
                f"Resolved installed package missing regular __init__.py: {resolved_pkg}"
            )
        return resolved_pkg

    raise FileNotFoundError(
        f"Running module path is neither inside src/tier0_sota nor an installed "
        f"tier0_sota package: {abs_here}"
    )


def resolve_running_code_digest(root: Path | str | None = None) -> str:
    """Compute canonical running-source digest (producer path; independent of release receipt)."""
    code_root = resolve_running_code_root() if root is None else Path(root)
    if _lstat_exists(code_root / "src"):
        _require_real_src_dir(code_root)
        return release_code_digest(code_root)
    if code_root.name == "tier0_sota":
        return _installed_package_code_digest(code_root)
    _require_real_src_dir(code_root)
    return release_code_digest(code_root)


def _resolve_running_verification_digest() -> str:
    """Resolve the verified digest of the running tree for scan-vs-release comparison."""
    code_root = resolve_running_code_root()
    if _lstat_exists(code_root / "src"):
        _require_real_src_dir(code_root)
        if _is_frozen_release_root(code_root):
            return resolve_release_digest(code_root)
        return release_code_digest(code_root)
    if code_root.name == "tier0_sota":
        return _installed_package_code_digest(code_root)
    _require_real_src_dir(code_root)
    return release_code_digest(code_root)


def _read_release_manifest_lines(manifest_path: Path) -> tuple[str, list[bytes]]:
    raw_bytes = manifest_path.read_bytes()
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{RELEASE_MANIFEST_FILENAME} is not valid UTF-8: {manifest_path}"
        ) from exc
    if not raw_bytes:
        raise ValueError(f"{RELEASE_MANIFEST_FILENAME} is empty: {manifest_path}")
    raw_lines = raw_bytes[:-1].split(b"\n") if raw_bytes.endswith(b"\n") else raw_bytes.split(b"\n")
    headers: list[str] = []
    body_lines: list[bytes] = []
    seen_body = False
    for line in raw_lines:
        if line.startswith(b"#"):
            if seen_body:
                raise ValueError(
                    f"{RELEASE_MANIFEST_FILENAME} contains comment line after file checksums: "
                    f"{manifest_path}"
                )
            text_line = line.decode("utf-8")
            if text_line.startswith("# files_sha256="):
                headers.append(text_line.removeprefix("# files_sha256=").strip())
        else:
            seen_body = True
            body_lines.append(line)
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
    if not body_lines:
        raise ValueError(
            f"{RELEASE_MANIFEST_FILENAME} is missing its file-checksum list: {manifest_path}"
        )
    return recorded, body_lines


def resolve_release_digest(release_root: Path | str) -> str:
    """Verify a frozen release's src/ tree and RELEASE_MANIFEST.sha256 receipt fail-closed."""
    root = Path(release_root)
    src_dir = _require_real_src_dir(root)
    _assert_only_regular_files_and_dirs(src_dir, label=f"release src ({src_dir})")
    all_regular_files = list(_iter_all_regular_files(src_dir))
    if not all_regular_files:
        raise ValueError(f"Release src tree contains no source files: {src_dir}")
    manifest_path = root / RELEASE_MANIFEST_FILENAME
    try:
        manifest_stat = manifest_path.lstat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Frozen release is missing required {RELEASE_MANIFEST_FILENAME}: {manifest_path}"
        ) from exc
    if not stat.S_ISREG(manifest_stat.st_mode):
        raise ValueError(f"{RELEASE_MANIFEST_FILENAME} must be a regular file: {manifest_path}")
    top_entries = sorted(entry.name for entry in os.scandir(root))
    if top_entries != [RELEASE_MANIFEST_FILENAME, "src"]:
        raise ValueError(
            f"Unexpected top-level entries beside src/ and {RELEASE_MANIFEST_FILENAME} "
            f"in {root}: {top_entries}"
        )
    recorded, body_lines = _read_release_manifest_lines(manifest_path)
    present_lines = _manifest_lines_for_files(root, all_regular_files)
    computed = release_code_digest(root)
    if recorded != computed:
        raise ValueError(
            f"{RELEASE_MANIFEST_FILENAME} files_sha256 mismatch: "
            f"manifest={recorded} computed={computed}"
        )
    if body_lines != present_lines:
        raise ValueError(
            f"{RELEASE_MANIFEST_FILENAME} file-checksum list does not match release src/ "
            f"(manifest_entries={len(body_lines)} present_entries={len(present_lines)})"
        )
    if _digest_manifest_lines(present_lines) != computed:
        raise ValueError(
            f"Frozen release src/ contains non-canonical or bytecode files rejected by "
            f"release_code_digest: {src_dir}"
        )
    return computed


def _collect_digest_slots(
    doc: Mapping[str, Any],
    *,
    prefix: str,
    slots: list[tuple[str, bool, Any]],
) -> str | None:
    env_loc = (
        f"{prefix}top-level" if not prefix else f"{prefix.rstrip('.')}.{SCAN_CODE_DIGEST_FIELD}"
    )
    if SCAN_CODE_DIGEST_FIELD in doc:
        slots.append((env_loc, True, doc[SCAN_CODE_DIGEST_FIELD]))
    else:
        slots.append((env_loc, False, None))

    row_keys = (
        (*SCAN_ROW_COLLECTION_KEYS, *GRAND_RANKING_ROW_COLLECTION_KEYS)
        if not prefix
        else (*GRAND_RANKING_ROW_COLLECTION_KEYS, *SCAN_ROW_COLLECTION_KEYS)
    )
    for key in row_keys:
        if key not in doc or doc[key] is None:
            continue
        rows = doc[key]
        if not isinstance(rows, (list, tuple)):
            return f"{prefix}{key} must be a sequence of row mappings"
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                return f"{prefix}{key}[{idx}] must be a mapping"
            loc = f"{prefix}{key}[{idx}]"
            if SCAN_CODE_DIGEST_FIELD in row:
                slots.append((loc, True, row[SCAN_CODE_DIGEST_FIELD]))
            else:
                slots.append((loc, False, None))

    for dec_key in SYMBOL_DECISION_COLLECTION_KEYS:
        if dec_key not in doc or doc[dec_key] is None:
            continue
        decisions = doc[dec_key]
        if not isinstance(decisions, Mapping):
            return f"{prefix}{dec_key} must be a mapping of symbol decisions"
        for sym_key, decision in decisions.items():
            if not isinstance(decision, Mapping):
                return f"{prefix}{dec_key}[{sym_key!r}] must be a mapping"
            loc = f"{prefix}{dec_key}[{sym_key!r}]"
            if SCAN_CODE_DIGEST_FIELD in decision:
                slots.append((loc, True, decision[SCAN_CODE_DIGEST_FIELD]))
            else:
                slots.append((loc, False, None))

    if "tracks" in doc and doc["tracks"] is not None:
        tracks = doc["tracks"]
        if not isinstance(tracks, Mapping):
            return f"{prefix}tracks must be a mapping of track name to row sequence"
        for track_name, track_rows in tracks.items():
            if track_rows is None:
                continue
            if not isinstance(track_rows, (list, tuple)):
                return f"{prefix}tracks[{track_name!r}] must be a sequence of row mappings"
            for idx, row in enumerate(track_rows):
                if not isinstance(row, Mapping):
                    return f"{prefix}tracks[{track_name!r}][{idx}] must be a mapping"
                loc = f"{prefix}tracks[{track_name!r}][{idx}]"
                if SCAN_CODE_DIGEST_FIELD in row:
                    slots.append((loc, True, row[SCAN_CODE_DIGEST_FIELD]))
                else:
                    slots.append((loc, False, None))

    if not prefix:
        for gr_key in NESTED_GRAND_RANKING_KEYS:
            if gr_key not in doc or doc[gr_key] is None:
                continue
            gr_doc = doc[gr_key]
            if not isinstance(gr_doc, Mapping):
                return f"{gr_key} must be a mapping"
            if not gr_doc:
                continue
            err = _collect_digest_slots(gr_doc, prefix=f"{gr_key}.", slots=slots)
            if err is not None:
                return err

    return None


def _inspect_scan_code_digest(
    scan_payload: Mapping[str, Any],
) -> tuple[Literal["VALID", "MISSING", "INVALID", "INCONSISTENT"], str | None, str]:
    if not isinstance(scan_payload, Mapping):
        return "INVALID", None, "Scan payload must be a mapping"

    slots: list[tuple[str, bool, Any]] = []
    shape_err = _collect_digest_slots(scan_payload, prefix="", slots=slots)
    if shape_err is not None:
        return "INVALID", None, shape_err

    for loc, key_present, val in slots:
        if key_present and val is not None and not is_valid_sha256_hex(val):
            return (
                "INVALID",
                None,
                f"Invalid {SCAN_CODE_DIGEST_FIELD} at {loc}: "
                "expected 64-char lowercase SHA-256 hex",
            )

    valid_slots = [
        (loc, str(val)) for loc, key_present, val in slots if key_present and val is not None
    ]
    null_locs = [loc for loc, key_present, val in slots if key_present and val is None]
    absent_locs = [loc for loc, key_present, _ in slots if not key_present]

    if not valid_slots:
        missing_locs = [loc for loc, _, _ in slots]
        sample = ", ".join(missing_locs[:5])
        suffix = f" (+{len(missing_locs) - 5} more)" if len(missing_locs) > 5 else ""
        return (
            "MISSING",
            None,
            f"Missing {SCAN_CODE_DIGEST_FIELD} at {sample}{suffix}",
        )

    if null_locs or absent_locs:
        parts: list[str] = []
        if null_locs:
            sample_null = ", ".join(null_locs[:5])
            suffix_null = f" (+{len(null_locs) - 5} more)" if len(null_locs) > 5 else ""
            parts.append(f"null at {sample_null}{suffix_null}")
        if absent_locs:
            sample_abs = ", ".join(absent_locs[:5])
            suffix_abs = f" (+{len(absent_locs) - 5} more)" if len(absent_locs) > 5 else ""
            parts.append(f"missing at {sample_abs}{suffix_abs}")
        return (
            "INCONSISTENT",
            None,
            f"Inconsistent {SCAN_CODE_DIGEST_FIELD}: {'; '.join(parts)} alongside stamped values",
        )

    distinct = list(dict.fromkeys(val for _, val in valid_slots))
    if len(distinct) > 1:
        sample = ", ".join(f"{loc}={val[:12]}" for loc, val in valid_slots[:4])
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
            else _resolve_running_verification_digest()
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
    except UnicodeDecodeError as exc:
        release_digest, _ = _resolve_expected_release_digest(
            release_root=release_root,
            expected_digest=expected_digest,
        )
        return ScanDigestComparison(
            status="INVALID_SCAN_DIGEST",
            scan_code_digest=None,
            release_code_digest=release_digest,
            ok=False,
            detail=f"Invalid UTF-8 in scan artifact {path}: {exc}",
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
    "GRAND_RANKING_ROW_COLLECTION_KEYS",
    "LEVERAGE",
    "LIVE",
    "MICRO",
    "NESTED_GRAND_RANKING_KEYS",
    "RELEASE_MANIFEST_FILENAME",
    "SCAN_CODE_DIGEST_FIELD",
    "SCAN_ROW_COLLECTION_KEYS",
    "STAGES",
    "SYMBOL_DECISION_COLLECTION_KEYS",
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
