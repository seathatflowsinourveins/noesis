"""Content-free status of the TV bridge audit store (`tier0.tv-bridge-audit-status.v1`).

TV-META 509 specification v1 with Clarifications 01 and 02, served read-only by the Item 505
loopback entry `noesis-nautilus-readonly`. `scripts/nautilus_mcp_server.py` builds one
`TvBridgeAuditProjection` with its server object, registers the tool and delegates here. The
projection returns counts under fixed labels, three aggregate instants, the serving code's
release identity and receipt status UNAVAILABLE / NO_RECEIPT_SOURCE. It never returns a
symbol, alert id, price, path, stored label or exception text, never writes, and never calls
a broker.

Source class (C1): a server built with a synthetic data root serves ORIGINAL_SYNTHETIC from
that root only; one built without it is LOCAL_BRIDGE_AUDIT, which v1 ships with no
activation switch (C3) and answers UNAVAILABLE_UNAUTHORIZED before touching the store.

Clarifications 02 words used strictly here: to *resolve* a path is `Path.resolve`; to *probe*
it is `os.stat`; to *open* is to open the store. The synthetic class first passes the gate of
C31 (the synthetic root is disjoint from all three production roots, by path and by identity),
then C32 resolves and contains every path strictly inside `<root>/manifests` before probing it.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ORIGINAL_SYNTHETIC = "ORIGINAL_SYNTHETIC"
LOCAL_BRIDGE_AUDIT = "LOCAL_BRIDGE_AUDIT"
RELEASE_DIGEST_UNAVAILABLE = "RELEASE_DIGEST_UNAVAILABLE"
# The engine's built-in data root, spelled as `_resolve_data_root()` in the engine script spells
# it for this operating system (C31 (1) (b)).
BUILTIN_DATA_ROOT = Path("Z:/sota-data") if os.name == "nt" else (Path.home() / "sota-data")
# The three production roots, unresolved: (a) this call's engine data root, (b) the built-in
# default, (c) the bridge's import-time root (C31 (1), C39). A test can replace the provider.
type ProductionRootsProvider = Callable[[], Sequence[Any]]
# Shape of `verify_release_code_digest`: (digest or None, failure) (C37).
type DigestProvider = Callable[[], tuple[Any, Any]]


def _utc_instant(value: datetime) -> str:
    """UTC instant with six decimals and an explicit ``+00:00`` (the 509 v1 format)."""
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


TV_BRIDGE_AUDIT_SCHEMA = "tier0.tv-bridge-audit-status.v1"
_BRIDGE_PRESETS_TABLE = "tv_staged_presets"
_BRIDGE_CONTRACTS_TABLE = "tv_staged_preset_contracts"
_BRIDGE_STORE_FILENAME = "tv_half_auto_audit.duckdb"
_BRIDGE_PARQUET_FILENAME = "tv_staged_presets.parquet"
_BRIDGE_STATUS_LABELS = ("ACTIVE_STAGED", "EXECUTED_ARCHIVED", "LEGACY_PRUNED", "EXPIRED_SESSION")
_BRIDGE_SOURCE_LABELS = (
    "tv_bridge",
    "tv_bridge_prune",
    "mcp_minimal",
    "scanner_tickets",
    "scanner_early_ignition",
)
_BRIDGE_INPUT_FORM_LABELS = ("tv_alert_v1", "minimal")
_BRIDGE_CONTRACT_VERSION_LABELS = ("tier0.staged-preset-contract.v1",)
# The columns 509 section 3 needs, with the types the bridge DDL gives them (C14). Only base
# tables of the store's own `main` schema count; a view of the same name counts as absent.
_BRIDGE_PRESET_TYPES = {
    "alert_id": "VARCHAR",
    "status": "VARCHAR",
    "source": "VARCHAR",
    "staged_at_utc": "VARCHAR",
    "semi_auto_confirmed": "BOOLEAN",
    "qty": "INTEGER",
}
_BRIDGE_CONTRACT_TYPES = {
    "alert_id": "VARCHAR",
    "input_form": "VARCHAR",
    "contract_schema_version": "VARCHAR",
    "updated_at_utc": "VARCHAR",
}
_BRIDGE_BASE_TABLES_SQL = (
    "SELECT table_name FROM information_schema.tables WHERE table_catalog = current_database() "
    "AND table_schema = 'main' AND table_type = 'BASE TABLE'"
)
_BRIDGE_COLUMNS_SQL = (
    "SELECT column_name, data_type FROM information_schema.columns "
    "WHERE table_catalog = current_database() AND table_schema = 'main' AND table_name = ? "
    "ORDER BY ordinal_position"
)
# Applied right after the read-only open: no file outside the store, no extension load.
_BRIDGE_SESSION_LOCKDOWN = (
    "SET enable_external_access = false",
    "SET autoload_known_extensions = false",
    "SET autoinstall_known_extensions = false",
    "SET lock_configuration = true",
)
# Only the columns 509 section 3 names are ever selected, plus `alert_id` for the id check of
# C34 and the join of C12. The join, the distinct count and the label counts compare the
# fetched texts in this process, so no column collation can merge two spellings (C35).
_BRIDGE_SELECT_PRESETS = (
    "SELECT alert_id, status, source, staged_at_utc, semi_auto_confirmed, qty "
    "FROM tv_staged_presets"
)
_BRIDGE_SELECT_CONTRACTS = (
    "SELECT alert_id, input_form, contract_schema_version, updated_at_utc "
    "FROM tv_staged_preset_contracts"
)
# C18: the one accepted spelling of a stored instant, ASCII digits, upper-case T and Z.
_BRIDGE_STORED_INSTANT = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(Z|[+-][0-9]{2}:[0-9]{2})"
)

_PUB_RECEIPT_SCHEMA = "tier0.tv-publication-receipt.v1"
_PUB_RECEIPT_FILENAMES = (
    "tier0_sota_tv_watchlists_live.txt.receipt.json",
    "tv_watchlist_sync_payload.json.receipt.json",
    "live_tv_alert_manifest.json.receipt.json",
    "live_meta_trend_manifest.json.receipt.json",
)
_INTAKE_DB_FILENAME = "tv_decision11_intake.duckdb"
_INTAKE_RECEIPTS_TABLE = "tv_intake_receipts"
_INTAKE_DISPOSITION_LABELS = ("ENTRY", "DIAGNOSTIC")
_INTAKE_SELECT_RECEIPTS = (
    "SELECT event_disposition, actionable_preset_emitted, received_at_utc FROM tv_intake_receipts"
)
_INTAKE_RECEIPT_TYPES = {
    "event_disposition": "VARCHAR",
    "actionable_preset_emitted": "BOOLEAN",
    "received_at_utc": "VARCHAR",
}


@dataclass(frozen=True, slots=True)
class BridgeAuditSource:
    """The projection's source class, fixed when the server object is built (509 C1).

    Built with `synthetic_root`, the server is in the ORIGINAL_SYNTHETIC class over that root.
    Built without `synthetic_root`, the server is in the LOCAL_BRIDGE_AUDIT class, which stays
    fail-closed (UNAVAILABLE_UNAUTHORIZED) by default unless constructed via explicit operator
    opt-in `opt_in_local_bridge_audit_source()` (`local_bridge_audit_opt_in=True`).
    """

    synthetic_root: Path | None = None
    local_bridge_audit_opt_in: bool = False

    @property
    def source_class(self) -> str:
        return ORIGINAL_SYNTHETIC if self.synthetic_root is not None else LOCAL_BRIDGE_AUDIT


@dataclass(frozen=True, slots=True)
class ReleaseIdentity:
    """Release identity of the code that builds the result, read once when the server starts."""

    digest: str | None
    reason: str | None


def serving_code_root() -> Path:
    """The engine's running code root, after checking that this module lies in what it covers.

    The root is `stage_manifest.resolve_running_code_root()`: the checkout root of an editable
    install, or the installed `tier0_sota` package of a non-editable wheel. The digest covers
    `<root>/src` in the first case and the package itself in the second (C37 (1)). A module
    loaded from anywhere else raises, so the identity fails closed rather than naming code
    that does not serve the call.
    """
    import tier0_sota.live  # noqa: F401  (package first, as `_open_store` explains)
    from tier0_sota.live.stage_manifest import resolve_running_code_root

    root = resolve_running_code_root()
    try:
        (root / "src").lstat()
        covered = root / "src"
    except FileNotFoundError:
        covered = root
    if not Path(__file__).resolve().is_relative_to(covered.resolve()):
        raise FileNotFoundError("the serving module lies outside the digest's code root")
    return root


def release_identity_from(provider: DigestProvider) -> ReleaseIdentity:
    """The identity a digest provider gives (C37): 64 lower-case hex characters, or null.

    Every `Exception` the provider raises, and a first element that is no digest, give null
    with RELEASE_DIGEST_UNAVAILABLE; no reason or text passes through.
    """
    try:
        digest = provider()[0]
    except Exception:
        return ReleaseIdentity(None, RELEASE_DIGEST_UNAVAILABLE)
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        return ReleaseIdentity(None, RELEASE_DIGEST_UNAVAILABLE)
    return ReleaseIdentity(digest, None)


def serving_tree_digest() -> tuple[str | None, str | None]:
    """The default digest provider: the engine verifier `verify_release_code_digest()` (C37).

    It is the same function and the same digest the engine and the stage manifest use, on an
    editable checkout and on an installed wheel alike, and it covers this module (checked by
    `serving_code_root`), so it changes when this module does (MASTER 505/e7935). Its own
    failure is `(None, reason)`; either way `release_identity_from` gives null.
    """
    serving_code_root()
    from tier0_sota.live.ranking_contract import verify_release_code_digest

    return verify_release_code_digest()


def read_release_identity() -> ReleaseIdentity:
    """Release identity of the code serving this module (C22, C37)."""
    return release_identity_from(serving_tree_digest)


def default_production_roots() -> tuple[Path, Path, Path]:
    """The three production roots of C31 (1), unresolved, read at each call (C39).

    (a) The engine's data root by `_resolve_data_root()`'s rule: `TIER0_DATA_ROOT` after
    `str.strip()`, otherwise the built-in default. (b) The built-in default itself. (c) The
    bridge's import-time root, `Path(bridge.DEFAULT_MANIFEST_DIR).parent`, read from the imported
    module at each call; it is only compared and never locates a store. A bridge module that
    cannot be imported or lacks the constant raises here, and the gate answers UNAUTHORIZED.
    """
    from tier0_sota.tv import bridge

    env_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
    engine_root = Path(env_root) if env_root else BUILTIN_DATA_ROOT
    return engine_root, BUILTIN_DATA_ROOT, Path(bridge.DEFAULT_MANIFEST_DIR).parent


def production_bridge_audit_source() -> BridgeAuditSource:
    return BridgeAuditSource()


def synthetic_bridge_audit_source(data_root: Path) -> BridgeAuditSource:
    return BridgeAuditSource(data_root)


def opt_in_local_bridge_audit_source() -> BridgeAuditSource:
    """Explicit operator opt-in activating LOCAL_BRIDGE_AUDIT on loopback :16906."""
    return BridgeAuditSource(synthetic_root=None, local_bridge_audit_opt_in=True)


def _bridge_result(
    source: BridgeAuditSource, release: ReleaseIdentity, **fields: Any
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema_version": TV_BRIDGE_AUDIT_SCHEMA,
        "ok": False,
        "read_only": True,
        "broker_calls": 0,
        "paper_only": True,
        "live_execution_enabled": False,
        "observed_at_utc": None,
        "source_class": source.source_class,
        "unavailable_reason": None,
        "store_present": None,
        "store_location": None,
        "second_store_present": None,
        "parquet_snapshot_present": None,
        "tables_present": None,
        "column_count": None,
        "rows_total": None,
        "rows_by_status": None,
        "rows_by_source": None,
        "rows_by_input_form": None,
        "rows_without_contract": None,
        "contract_schema_versions": None,
        "staged_at_utc_min": None,
        "staged_at_utc_max": None,
        "staged_at_utc_unusable": None,
        "contracts_updated_at_utc_max": None,
        "invariant_violations": None,
        "release_identity": release.digest,
        "release_identity_reason": release.reason,
        "receipt_status": "UNAVAILABLE",
        "receipt_status_reason": "NO_RECEIPT_SOURCE",
    }
    receipt_counts = fields.pop("receipt_counts", None)
    unknown = set(fields) - set(result)
    if unknown:
        raise KeyError(f"unknown bridge audit fields: {sorted(unknown)}")
    result.update(fields)
    if receipt_counts is not None:
        result["receipt_counts"] = receipt_counts
    return result


def _label_counts(values: Sequence[Any], labels: Sequence[str]) -> dict[str, int]:
    """Exact-match counts under fixed labels; null is `unset`, anything else is `other`."""
    counts = dict.fromkeys(labels, 0) | {"unset": 0, "other": 0}
    for value in values:
        if value is None:
            counts["unset"] += 1
        elif isinstance(value, str) and value in labels:
            counts[value] += 1
        else:
            counts["other"] += 1
    return counts


def _usable_instant(raw: Any, observed: datetime) -> datetime | None:
    """A stored instant under 509 C18, in UTC, or None when it is unusable.

    Exactly `YYYY-MM-DDThh:mm:ss[.f{1,6}](Z|+hh:mm|-hh:mm)` with nothing around it; a real
    date; hour 00-23, minute and second 00-59; offset hours 00-23 and minutes 00-59; years
    0001-9999 once in UTC; not later than `observed`. SQL NULL and anything else are unusable.
    The fraction is padded to six digits, never rounded.
    """
    if not isinstance(raw, str):
        return None
    match = _BRIDGE_STORED_INSTANT.fullmatch(raw)
    if match is None:
        return None
    year, month, day, hour, minute, second = (int(group) for group in match.groups()[:6])
    fraction, offset = match.group(7) or "", match.group(8)
    if hour > 23 or minute > 59 or second > 59:
        return None
    shift = timedelta(0)
    if offset != "Z":
        off_hours, off_minutes = int(offset[1:3]), int(offset[4:6])
        if off_hours > 23 or off_minutes > 59:
            return None
        shift = timedelta(hours=off_hours, minutes=off_minutes)
        if offset[0] == "-":
            shift = -shift
    try:
        local = datetime(year, month, day, hour, minute, second, int(fraction.ljust(6, "0")))
        instant = (local - shift).replace(tzinfo=UTC)
    except (ValueError, OverflowError):
        return None
    return instant if instant <= observed else None


def _bridge_columns(conn: Any, table: str) -> list[tuple[str, str]]:
    return [(str(r[0]), str(r[1])) for r in conn.execute(_BRIDGE_COLUMNS_SQL, [table]).fetchall()]


def _has_typed_columns(columns: list[tuple[str, str]], needed: Mapping[str, str]) -> bool:
    found = dict(columns)
    return all(found.get(name) == kind for name, kind in needed.items())


# Absence, not failure: strict resolution or a probe that says the path does not exist (C33).
_ABSENT = (FileNotFoundError, NotADirectoryError)
_PRESENCE_ABSENT = {
    "store_present": False,
    "second_store_present": False,
    "parquet_snapshot_present": False,
}


def _resolve(path: Path) -> tuple[Path, bool]:
    """C31 (2): the strict resolution and True, or for a missing path its non-strict form and
    False. Any other failure (a loop, a NUL, an unsearchable folder) raises."""
    try:
        return path.resolve(strict=True), True
    except _ABSENT:
        return path.resolve(strict=False), False


def _identity(path: Path) -> tuple[int, int] | None:
    """C31 (4): `(st_dev, st_ino)` from `os.stat`, None when the path does not exist."""
    try:
        found = os.stat(path)
    except _ABSENT:
        return None
    return found.st_dev, found.st_ino


def _strictly_inside(path: Path, folder: Path) -> bool:
    return path != folder and path.is_relative_to(folder)


def _synthetic_gate(
    synthetic_root: Any, roots: ProductionRootsProvider
) -> tuple[Path, bool] | None:
    """C31: the resolved synthetic root and whether it exists, or None for UNAUTHORIZED.

    Resolves the roots and stats them and their ancestors; nothing below the synthetic root is
    resolved or probed except a production root that lies there (C31 (5)). No exception leaves.
    """
    try:
        candidate = Path(synthetic_root)
        if not candidate.is_absolute():
            return None
        production = [Path(root) for root in roots()]
        real_root, exists = _resolve(candidate)
        resolved = [_resolve(root)[0] for root in production]
        for real in resolved:  # (3) by path, either direction, equality included
            if real_root.is_relative_to(real) or real.is_relative_to(real_root):
                return None
        # (4) by identity, in both directions: every stat is made, so any failure other than
        # "does not exist" refuses (C31 (4)).
        own, *ancestors = [_identity(path) for path in (real_root, *real_root.parents)]
        lineage = {identity for identity in (own, *ancestors) if identity is not None}
        for real in resolved:
            root_id, *root_ancestors = [_identity(path) for path in (real, *real.parents)]
            if root_id is not None and root_id in lineage:
                return None
            if own is not None and own in root_ancestors:
                return None
    except Exception:
        return None
    return real_root, exists


def _probe(path: Path) -> os.stat_result | None:
    try:
        return os.stat(path)
    except _ABSENT:
        return None


def _contained_probe(path: Path, allowed: Path) -> os.stat_result | None:
    """C32 (4): resolve, contain strictly inside the allowed folder, then probe; else None."""
    real, exists = _resolve(path)
    if not exists or not _strictly_inside(real, allowed):
        return None
    return _probe(real)


def _is_regular(found: os.stat_result | None) -> bool:
    return found is not None and stat.S_ISREG(found.st_mode)


def _locate_synthetic_store(
    root: Path, root_exists: bool
) -> tuple[str | None, dict[str, Any], Path | None]:
    """C32 below the gate: (reason or None, presence fields, resolved store path).

    Every probe and the open are on a resolved path strictly inside A, the resolved
    `<root>/manifests`, which lies strictly inside the resolved synthetic root. A path that
    does not exist is never probed. Raises on a resolution or probe that fails otherwise.
    """
    if not root_exists:
        return "UNAVAILABLE_MISSING", dict(_PRESENCE_ABSENT), None
    allowed, allowed_exists = _resolve(root / "manifests")  # (1)
    if not _strictly_inside(allowed, root):
        return "UNAVAILABLE_PATH_REFUSED", {}, None
    if not allowed_exists:
        return "UNAVAILABLE_MISSING", dict(_PRESENCE_ABSENT), None
    pack, pack_exists = _resolve(allowed / "tv_sota_pack")  # (2)
    if not _strictly_inside(pack, allowed):
        return "UNAVAILABLE_PATH_REFUSED", {}, None
    pack_found = _probe(pack) if pack_exists else None
    in_pack = pack_found is not None and stat.S_ISDIR(pack_found.st_mode)
    chosen = pack if in_pack else allowed
    store, store_exists = _resolve(chosen / _BRIDGE_STORE_FILENAME)  # (3)
    if not _strictly_inside(store, allowed):
        return "UNAVAILABLE_PATH_REFUSED", {}, None
    store_found = _probe(store) if store_exists else None
    # (4) The other location is spelled from A, not from the pack folder's resolved form.
    other = (
        allowed / _BRIDGE_STORE_FILENAME
        if in_pack
        else allowed / "tv_sota_pack" / _BRIDGE_STORE_FILENAME
    )
    other_found = _contained_probe(other, allowed)
    snapshot_found = _contained_probe(chosen / _BRIDGE_PARQUET_FILENAME, allowed)
    second = (
        other_found is not None
        and stat.S_ISREG(other_found.st_mode)
        and not (
            _is_regular(store_found)
            and store_found is not None
            and (other_found.st_dev, other_found.st_ino) == (store_found.st_dev, store_found.st_ino)
        )
    )
    located: dict[str, Any] = {
        "second_store_present": second,
        "parquet_snapshot_present": _is_regular(snapshot_found),
    }
    if store_found is None or not _is_regular(store_found):  # (5) a folder is no store (C8)
        return "UNAVAILABLE_MISSING", {"store_present": False, **located}, None
    if store_found.st_nlink != 1:  # (6) a second name somewhere
        return "UNAVAILABLE_PATH_REFUSED", {}, None
    location = "PACK_DIR" if in_pack else "MANIFEST_DIR"
    return None, {"store_present": True, "store_location": location, **located}, store


def _unique_ids(rows: Sequence[Sequence[Any]]) -> bool:
    """C34: as many rows as distinct non-null `alert_id` texts, compared exactly (C35)."""
    ids = [row[0] for row in rows]
    return all(isinstance(alert_id, str) for alert_id in ids) and len(set(ids)) == len(ids)


def _open_store(path: Path) -> Any:
    """The module's bounded read-only open with the call's own limits (C17).

    `tier0_sota.live` is imported package first: after a failed package `__init__` (an
    environment without the observability group), its already-loaded submodules stay in
    `sys.modules`, and a direct import would then succeed or fail depending on call order.
    """
    importlib.import_module("tier0_sota.live")
    paper_farm = importlib.import_module("tier0_sota.live.paper_farm")
    return paper_farm.open_bounded_duckdb(
        path, read_only=True, lock_attempts=6, lock_retry_base_sec=0.05
    )


def _try_resolve(path: Path) -> tuple[Path, bool] | None:
    try:
        return _resolve(path)
    except Exception:
        return None


def _try_probe(path: Path) -> os.stat_result | None:
    try:
        return _probe(path)
    except Exception:
        return None


def _try_read_intake_db(real_db: Path) -> list[Sequence[Any]] | None:
    try:
        with _open_store(real_db) as iconn:
            for statement in _BRIDGE_SESSION_LOCKDOWN:
                iconn.execute(statement)
            itables = {str(row[0]) for row in iconn.execute(_BRIDGE_BASE_TABLES_SQL).fetchall()}
            if _INTAKE_RECEIPTS_TABLE in itables and _has_typed_columns(
                _bridge_columns(iconn, _INTAKE_RECEIPTS_TABLE), _INTAKE_RECEIPT_TYPES
            ):
                return list(iconn.execute(_INTAKE_SELECT_RECEIPTS).fetchall())
    except Exception:
        return None
    return None


def _read_content_free_receipts(
    *,
    root: Path,
    store_dir: Path,
    observed: datetime,
    inline_intake_rows: Sequence[Sequence[Any]] | None = None,
    inline_intake_present: bool = False,
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Read real content-free publisher receipts + Decision-11 tv_intake_receipts.

    Strictly contained under `<root>/manifests`; returns only integer counts, fixed enum
    labels, and bounded UTC instants — zero symbols, alert IDs, prices, paths, or errors.
    """
    try:
        allowed, allowed_exists = _resolve(root / "manifests")
    except Exception:
        return "UNAVAILABLE", "NO_RECEIPT_SOURCE", None
    if not allowed_exists or not _strictly_inside(allowed, root):
        return "UNAVAILABLE", "NO_RECEIPT_SOURCE", None

    search_dirs: list[Path] = []
    for cand_dir in (store_dir, allowed / "tv_sota_pack", allowed):
        resolved_dir = _try_resolve(cand_dir)
        if resolved_dir is None:
            continue
        real_dir, exists = resolved_dir
        if (
            exists
            and (real_dir == allowed or _strictly_inside(real_dir, allowed))
            and real_dir not in search_dirs
        ):
            search_dirs.append(real_dir)

    # 1. Read publisher.py `*.receipt.json` files (strictly contained, regular, st_nlink == 1)
    pub_present = 0
    pub_invalid = 0
    pub_alerts_total = 0
    pub_suppressed_total = 0
    pub_instants: list[datetime] = []
    seen_receipt_names: set[str] = set()

    for directory in search_dirs:
        for fname in _PUB_RECEIPT_FILENAMES:
            if fname in seen_receipt_names:
                continue
            resolved_f = _try_resolve(directory / fname)
            if resolved_f is None:
                continue
            real_f, f_exists = resolved_f
            if not f_exists or not _strictly_inside(real_f, allowed):
                continue
            st = _try_probe(real_f)
            if not _is_regular(st) or st is None or st.st_nlink != 1:
                continue
            seen_receipt_names.add(fname)
            try:
                from tier0_sota.tv.publisher import _pinned_receipt

                raw_doc = json.loads(real_f.read_bytes().decode("utf-8"))
                expected_output = fname.removesuffix(".receipt.json")
                if not isinstance(raw_doc, dict):
                    pub_invalid += 1
                    continue
                # R8 #7: Delegate strictly to canonical publisher._pinned_receipt validator
                # (enforces schema pins, readback==document digest, ranking_status, counts, etc.).
                receipt = _pinned_receipt(raw_doc)
                pub_dt = _usable_instant(receipt.published_at_utc, observed)
                conf_dt = _usable_instant(receipt.confirmed_at_utc, observed)
                if (
                    receipt.output != expected_output
                    or pub_dt is None
                    or conf_dt is None
                    or conf_dt < pub_dt
                ):
                    pub_invalid += 1
                    continue
                pub_present += 1
                pub_instants.append(pub_dt)
                if receipt.alert_counts is not None:
                    pub_alerts_total += receipt.alert_counts.alerts
                    pub_suppressed_total += (
                        receipt.alert_counts.suppressed_unavailable
                        + receipt.alert_counts.suppressed_disarmed
                        + receipt.alert_counts.suppressed_uncalibrated
                        + receipt.alert_counts.suppressed_payload_changed
                    )
            except Exception:
                pub_invalid += 1

    # 2. Read Decision-11 `tv_intake_receipts` (inline in audit store or contained intake DuckDB)
    intake_present = bool(inline_intake_present)
    intake_rows: list[Sequence[Any]] = list(inline_intake_rows or ())
    if not intake_present:
        for directory in search_dirs:
            resolved_db = _try_resolve(directory / _INTAKE_DB_FILENAME)
            if resolved_db is None:
                continue
            real_db, db_exists = resolved_db
            if not db_exists or not _strictly_inside(real_db, allowed):
                continue
            st = _try_probe(real_db)
            if not _is_regular(st) or st is None or st.st_nlink != 1:
                continue
            fetched_intake = _try_read_intake_db(real_db)
            if fetched_intake is not None:
                intake_present = True
                intake_rows = fetched_intake
                break

    if pub_present == 0 and pub_invalid == 0 and not intake_present:
        return "UNAVAILABLE", "NO_RECEIPT_SOURCE", None

    valid_intake_rows: list[Sequence[Any]] = []
    intake_instants: list[datetime] = []
    intake_invalid_rows = 0
    for row in intake_rows:
        inst = _usable_instant(row[2], observed)
        if inst is None or not isinstance(row[0], str) or not isinstance(row[1], bool):
            intake_invalid_rows += 1
            continue
        valid_intake_rows.append(row)
        intake_instants.append(inst)

    intake_valid = intake_present and intake_invalid_rows == 0
    counts: dict[str, Any] = {
        "publication_receipts_present": pub_present,
        "publication_receipts_invalid": pub_invalid,
        "publication_alerts_total": pub_alerts_total,
        "publication_suppressed_total": pub_suppressed_total,
        "publication_observed_at_utc_max": (
            _utc_instant(max(pub_instants)) if pub_instants else None
        ),
        "intake_table_present": intake_present,
        "intake_receipts_total": len(valid_intake_rows),
        "intake_actionable_emitted_total": sum(1 for row in valid_intake_rows if row[1] is True),
        "intake_receipts_by_disposition": _label_counts(
            [row[0] for row in valid_intake_rows], _INTAKE_DISPOSITION_LABELS
        ),
        "intake_received_at_utc_max": (
            _utc_instant(max(intake_instants)) if intake_instants else None
        ),
    }

    if pub_present > 0 and intake_valid and pub_invalid == 0:
        return "AVAILABLE", None, counts
    if pub_present > 0 and not intake_present and pub_invalid == 0:
        return "PARTIAL", "PUBLICATION_ONLY", counts
    if intake_valid and pub_present == 0 and pub_invalid == 0:
        return "PARTIAL", "INTAKE_ONLY", counts
    if pub_present > 0 or len(valid_intake_rows) > 0:
        return "PARTIAL", "RECEIPT_INVALID", counts
    return "UNAVAILABLE", "RECEIPT_INVALID", counts


def _locate_production_root(roots: ProductionRootsProvider) -> tuple[Path, bool] | None:
    """Resolve the engine's own production data root (roots()[0]) safely for opt-in audit."""
    try:
        prod_roots = list(roots())
        if not prod_roots:
            return None
        candidate = Path(prod_roots[0])
        if not candidate.is_absolute():
            return None
        return _resolve(candidate)
    except Exception:
        return None


def project_tv_bridge_audit_status(
    source: BridgeAuditSource,
    release: ReleaseIdentity,
    *,
    production_roots: ProductionRootsProvider = default_production_roots,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Content-free status of the TV bridge audit store: 509 v1, Clarifications 01 and 02.

    Reads only; the connection is opened and closed inside the call. `production_roots` gives
    the three production roots at each call (C31 (1), C39). `now_utc` is a test seam for the
    host clock; no tool argument reaches it. The checks run in the C5 order, with the gate of
    C31 and the containment of C32 before any probe. No exception leaves the call (C33).
    """

    def observed() -> datetime:
        return (now_utc or datetime.now(UTC)).astimezone(UTC)

    def refuse(reason: str, **fields: Any) -> dict[str, Any]:
        return _bridge_result(
            source,
            release,
            unavailable_reason=reason,
            observed_at_utc=_utc_instant(observed()),
            **fields,
        )

    # (1) Class and authorisation, before anything is looked at.
    if source.synthetic_root is None:
        if not source.local_bridge_audit_opt_in:
            return refuse("UNAVAILABLE_UNAUTHORIZED")
        gate = _locate_production_root(production_roots)
        if gate is None:
            return refuse("UNAVAILABLE_UNAUTHORIZED")
    else:
        gate = _synthetic_gate(source.synthetic_root, production_roots)  # C31, replaces C2
        if gate is None:
            return refuse("UNAVAILABLE_UNAUTHORIZED")
    # (2)-(4) Resolve and contain before any probe (C32); a failure refuses (C33).
    try:
        reason, located, store = _locate_synthetic_store(*gate)
    except Exception:
        return refuse("UNAVAILABLE_PATH_REFUSED")
    if reason is not None or store is None:
        return refuse(reason or "UNAVAILABLE_PATH_REFUSED", **located)
    try:
        # (5) The bounded open of the resolved path with the call's own limits (C17), then (6)
        # tables, columns and the id check (C14, C34).
        with _open_store(store) as conn:
            for statement in _BRIDGE_SESSION_LOCKDOWN:
                conn.execute(statement)
            base_tables = {str(row[0]) for row in conn.execute(_BRIDGE_BASE_TABLES_SQL).fetchall()}
            tables_present = {
                _BRIDGE_PRESETS_TABLE: _BRIDGE_PRESETS_TABLE in base_tables,
                _BRIDGE_CONTRACTS_TABLE: _BRIDGE_CONTRACTS_TABLE in base_tables,
            }
            if not tables_present[_BRIDGE_PRESETS_TABLE]:
                invalid: dict[str, Any] = {"tables_present": tables_present, "column_count": None}
            else:
                preset_columns = _bridge_columns(conn, _BRIDGE_PRESETS_TABLE)
                has_contracts = tables_present[_BRIDGE_CONTRACTS_TABLE]
                valid = _has_typed_columns(preset_columns, _BRIDGE_PRESET_TYPES) and (
                    not has_contracts
                    or _has_typed_columns(
                        _bridge_columns(conn, _BRIDGE_CONTRACTS_TABLE), _BRIDGE_CONTRACT_TYPES
                    )
                )
                invalid = {"tables_present": tables_present, "column_count": len(preset_columns)}
                if valid:
                    # (7) The queries return the stored texts unchanged (C19).
                    rows = conn.execute(_BRIDGE_SELECT_PRESETS).fetchall()
                    contract_rows = (
                        conn.execute(_BRIDGE_SELECT_CONTRACTS).fetchall() if has_contracts else []
                    )
                    inline_intake_present = False
                    inline_intake_rows: list[Any] = []
                    if _INTAKE_RECEIPTS_TABLE in base_tables and _has_typed_columns(
                        _bridge_columns(conn, _INTAKE_RECEIPTS_TABLE), _INTAKE_RECEIPT_TYPES
                    ):
                        inline_intake_present = True
                        inline_intake_rows = conn.execute(_INTAKE_SELECT_RECEIPTS).fetchall()
                    if _unique_ids(rows) and _unique_ids(contract_rows):
                        invalid = {}
    except Exception:
        # C15, C33: from the open on, also while closing; counts read are dropped, the
        # exception text is never returned and table fields stay unreported.
        return refuse("UNAVAILABLE_UNREADABLE", **located)
    if invalid:
        return refuse("UNAVAILABLE_INVALID", **located, **invalid)
    # (8) Closed; read the clock once, then join by exact text (C12, C35) and bound the times.
    at = observed()
    contracts = {row[0]: row for row in contract_rows}
    joined = [(row, contracts.get(row[0])) for row in rows]
    contracted = [contract for _row, contract in joined if contract is not None]
    staged = [_usable_instant(row[3], at) for row in rows]
    usable = [instant for instant in staged if instant is not None]
    updated = [
        instant for row in contracted if (instant := _usable_instant(row[3], at)) is not None
    ]
    try:
        receipt_status, receipt_reason, receipt_counts = _read_content_free_receipts(
            root=gate[0],
            store_dir=store.parent,
            observed=at,
            inline_intake_rows=inline_intake_rows,
            inline_intake_present=inline_intake_present,
        )
    except Exception:
        receipt_status, receipt_reason, receipt_counts = "UNAVAILABLE", "RECEIPT_INVALID", None
    return _bridge_result(
        source,
        release,
        ok=True,
        observed_at_utc=_utc_instant(at),
        receipt_status=receipt_status,
        receipt_status_reason=receipt_reason,
        receipt_counts=receipt_counts,
        **located,
        tables_present=tables_present,
        column_count=len(preset_columns),
        rows_total=len(rows),
        rows_by_status=_label_counts([row[1] for row in rows], _BRIDGE_STATUS_LABELS),
        rows_by_source=_label_counts([row[2] for row in rows], _BRIDGE_SOURCE_LABELS),
        rows_by_input_form=_label_counts([row[1] for row in contracted], _BRIDGE_INPUT_FORM_LABELS),
        rows_without_contract=len(rows) - len(contracted),
        contract_schema_versions=_label_counts(
            [row[2] for row in contracted], _BRIDGE_CONTRACT_VERSION_LABELS
        ),
        staged_at_utc_min=_utc_instant(min(usable)) if usable else None,
        staged_at_utc_max=_utc_instant(max(usable)) if usable else None,
        staged_at_utc_unusable=len(rows) - len(usable),
        contracts_updated_at_utc_max=_utc_instant(max(updated)) if updated else None,
        invariant_violations={  # C11: NULL counts (IS DISTINCT FROM)
            "semi_auto_confirmed_not_false": sum(1 for row in rows if row[4] is not False),
            "qty_not_one": sum(1 for row in rows if not (type(row[5]) is int and row[5] == 1)),
        },
    )


class TvBridgeAuditProjection:
    """The projection object of C37, built once together with the server object.

    It fixes the source class, the release identity (read once here from the digest provider,
    never failing the build) and the production-roots provider; each call returns the
    projection with that identity. The engine script always builds it with the default
    providers (C39); tests replace them.
    """

    __slots__ = ("production_roots", "release", "source")

    def __init__(
        self,
        source: BridgeAuditSource,
        *,
        release: ReleaseIdentity | None = None,
        digest_provider: DigestProvider = serving_tree_digest,
        production_roots: ProductionRootsProvider = default_production_roots,
    ) -> None:
        self.source = source
        self.release = release if release is not None else release_identity_from(digest_provider)
        self.production_roots = production_roots

    def __call__(self, *, now_utc: datetime | None = None) -> dict[str, Any]:
        return project_tv_bridge_audit_status(
            self.source, self.release, production_roots=self.production_roots, now_utc=now_utc
        )
