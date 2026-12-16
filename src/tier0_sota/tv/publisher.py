"""Governed local TradingView publication from a single scanner snapshot."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import cache
from pathlib import Path
from time import monotonic_ns
from typing import Annotated, Any, Literal, Self
from zoneinfo import ZoneInfo

import duckdb
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from tier0_sota.engine import us_equity_session_bounds_et
from tier0_sota.live.stage_manifest import (
    GRAND_RANKING_ROW_COLLECTION_KEYS,
)
from tier0_sota.live.xs_ranker import classify_h128_advisory_band
from tier0_sota.tv.bridge import TvAlertV1
from tier0_sota.tv.tickets import (
    OVERNIGHT_24X5_LEADERS,
    _build_grand_rank_candidate_alert,
    _format_tv_row_symbol,
    _opt_float,
    current_et_session,
    resolve_tv_exchange_symbol,
)

HEADINGS = (
    "###01_MACRO_REGIME_BREADTH",
    "###02_CRASH_DEFENSIVE_HEDGES",
    "###03_LIVE_MOVERS_TOP15",
    "###04_DARKPOOL_UNUSUAL_VOL",
    "###05_BIDIRECTIONAL_PAIRS",
    "###06_OVERNIGHT_24X5_LEADERS",
)
MACRO = ("AMEX:SPY", "NASDAQ:QQQ", "AMEX:IWM", "AMEX:RSP", "NASDAQ:SOXX", "CBOE:VIX", "NASDAQ:TLT")
HEDGES = ("AMEX:SOXS", "NASDAQ:SQQQ", "AMEX:SPXS", "AMEX:SDOW")
PAIRS = ("AMEX:SOXL", "AMEX:SOXS", "NASDAQ:TQQQ", "NASDAQ:SQQQ", "AMEX:UPRO", "AMEX:SPXS")
TV_SYMBOL = re.compile(r"[A-Z0-9_]+:[A-Z0-9][A-Z0-9.!_-]*")


# Pre-release wire bytes. The reviewed schema and its pin move together.
SCHEMA_PINS = {
    "tv_subminute_alert_receipt.v1.schema.json": (
        "91e30fc255b5e99f1bcde45dcd8d6c7331fbd34f764a3779c65d598ee5f1fe6d"
    ),
    "live_meta_trend_manifest.v1.schema.json": (
        "0838b1d86c35d09f7e43b578841aae3f7229468d4cf8cdbe76e0626c74b030ae"
    ),
    "tv_alert_publication.v1.schema.json": (
        "f2234782ceb848ff06620735b99b1bdd0d57110ddd48fd3688fced34636eacf2"
    ),
    "tv_watchlist_sync_payload.v2.schema.json": (
        "7d9e4353581b4dee7e82e3dd703c0c173d8d97f24632e6df57c280511d0ba411"
    ),
    "tv_publication_receipt.v1.schema.json": (
        "8e47c91db3f01c8d3a04060fb23088a2e3b96652b9bfc52805028da51c99d8f5"
    ),
}


def verify_schema_pins(directory: Path) -> None:
    for filename, expected in SCHEMA_PINS.items():
        if _sha((directory / filename).read_bytes()) != expected:
            raise ValueError("publisher schema digest mismatch")


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key")
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("non-finite JSON number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _read_object(data: bytes) -> dict[str, Any]:
    result = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_invalid_constant,
        parse_float=_finite_float,
    )
    if not isinstance(result, dict):
        raise ValueError("expected JSON object")
    return result


@dataclass(frozen=True)
class ScanInput:
    """One immutable file read. All later parsing and hashes use these bytes."""

    data: bytes | None
    document: dict[str, Any]
    sha256: str | None
    reason: str | None

    @classmethod
    def read(cls, path: Path) -> Self:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return cls(None, {}, None, "UNAVAILABLE_MISSING")
        except OSError:
            return cls(None, {}, None, "UNAVAILABLE_INVALID")
        digest = _sha(data)
        try:
            parsed = _read_object(data)
        except (ValueError, RecursionError):
            return cls(data, {}, digest, "UNAVAILABLE_INVALID")
        return cls(data, parsed, digest, None)


@dataclass(frozen=True)
class Generation:
    movers: ScanInput
    standalone: ScanInput | None
    calibration: ScanInput | None
    calibration_sha256: str | None

    @classmethod
    def read(
        cls,
        movers: Path,
        ranking: Path | None,
        calibration: Path | None,
        calibration_sha256: str | None,
    ) -> Self:
        if (calibration is None) != (calibration_sha256 is None):
            raise ValueError("calibration requires both artifact and pin")
        return cls(
            ScanInput.read(movers),
            ScanInput.read(ranking) if ranking is not None else None,
            ScanInput.read(calibration) if calibration is not None else None,
            calibration_sha256,
        )

    @property
    def embedded(self) -> dict[str, Any] | None:
        ranking = self.movers.document.get("grand_market_ranking")
        return ranking if isinstance(ranking, dict) else None

    def gate_arguments(self, *, observed_clock: Mapping[str, Any], release: Path) -> dict[str, Any]:
        return dict(
            ranking_doc=self.embedded,
            movers_doc=self.movers.document or None,
            standalone_ranking_doc=self.standalone.document if self.standalone else None,
            expected_code_digest=None,
            release_dir=release,
            observed_clock=observed_clock,
            source_ceiling_seconds=180,
            calibration_pin=self.calibration.document
            if self.calibration and not self.calibration.reason
            else None,
            calibration_raw_bytes=self.calibration.data if self.calibration else None,
            calibration_expected_sha256=self.calibration_sha256,
        )


def _utc_instant(value: object) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)", value
    ):
        raise ValueError("expected UTC timestamp at microsecond precision or coarser")
    return datetime.fromisoformat(value)


@dataclass(frozen=True)
class MembershipProjection:
    """Ordered local and cloud sections, with one-based local section numbers."""

    local: tuple[tuple[str, ...], ...]
    projected: tuple[tuple[str, ...], ...]
    memberships: dict[str, tuple[int, ...]]
    disarmed_excluded: int
    unresolved_exchange: int


def project_memberships(
    sections: Sequence[Sequence[str]], *, disarmed: Set[str]
) -> MembershipProjection:
    """Project resolved display symbols in governed order, applying scanner exclusions."""
    if len(sections) != 6:
        raise ValueError("expected six governed sections")
    local = []
    projected = []
    memberships: dict[str, list[int]] = {}
    excluded = unresolved = 0
    for number, section in enumerate(sections, start=1):
        members = []
        first = []
        for symbol in dict.fromkeys(section):
            ticker = symbol.rsplit(":", 1)[-1]
            if ticker in disarmed or symbol in disarmed:
                excluded += 1
                continue
            if len(symbol) > 40 or not TV_SYMBOL.fullmatch(symbol):
                unresolved += 1
                continue
            if number == 3 and len(members) == 15:
                continue
            members.append(symbol)
            if symbol not in memberships:
                memberships[symbol] = []
                first.append(symbol)
            memberships[symbol].append(number)
        local.append(tuple(members))
        projected.append(tuple(first))
    return MembershipProjection(
        tuple(local),
        tuple(projected),
        {s: tuple(numbers) for s, numbers in memberships.items()},
        excluded,
        unresolved,
    )


def darkpool_unusual_volume(row: Mapping[str, Any]) -> bool:
    """Mirror the display predicate in tickets.render_tv_watchlist (lines 3685–3707)."""
    relative = row.get("rvol")
    if relative is None:
        relative = row.get("rvol_normalized")
    return (
        (_opt_float(row.get("darkpool_trf_ratio"), min_val=0) or 0) >= 0.35
        or row.get("unusual_volume_buildup") is True
        or str(row.get("watch_tier") or "").strip().upper() == "UV_DARKPOOL_BUILDUP"
        or (_opt_float(relative, min_val=0) or 0) >= 2.0
        or (_opt_float(row.get("hidden_volume_ratio"), min_val=0) or 0) >= 1.15
    )


def darkpool_members(
    rows: Sequence[Mapping[str, Any]],
    *,
    resolve_identity: Callable[[Mapping[str, Any]], Any],
    excluded: set[str] | None = None,
) -> list[str]:
    """Select same-generation display signals using the shared canonical identity."""
    members = []
    seen_symbols: set[str] = set()
    for row in rows:
        identity = resolve_identity(row)
        canonical = identity.canonical_symbol
        if identity.malformed_reason or not canonical or not darkpool_unusual_volume(row):
            continue
        display = _format_tv_row_symbol({**row, "symbol": canonical}, exchange_map={})
        reasons = row.get("disarm_reasons")
        marked = (
            row.get("disarmed") is True
            or any(
                str(row.get(k) or "").strip().upper() == "DISARMED"
                for k in ("opportunity_track", "status")
            )
            or any(
                str(row.get(k) or "").strip().upper() == "DISARMED_FALSE_ALARM"
                for k in ("confidence_tier", "decisive_setup_mode")
            )
            or (
                isinstance(reasons, Sequence)
                and not isinstance(reasons, (str, bytes))
                and bool(reasons)
            )
        )
        if marked:
            if excluded is not None:
                excluded.add(display)
            continue
        if canonical not in seen_symbols and display.rsplit(":", 1)[-1] == canonical:
            members.append(display)
            seen_symbols.add(canonical)
    return members


def build_sections(
    meta_rows: Sequence[Mapping[str, Any]],
    darkpool_symbols: Sequence[str],
    *,
    disarmed: Set[str],
    source_available: bool,
) -> MembershipProjection:
    """Use ranked Meta-Trend rows and same-scan, identity-checked section four candidates."""
    eligible = sorted(
        (row for row in meta_rows if source_available and row["eligible"] is True),
        key=lambda row: (row["grand_rank"] is None, row["grand_rank"]),
    )
    live = tuple(row["tv_symbol"] or row["symbol"] for row in eligible)
    overnight = tuple(resolve_tv_exchange_symbol(sym) for sym in OVERNIGHT_24X5_LEADERS)
    return project_memberships(
        (MACRO, HEDGES, live, darkpool_symbols if source_available else (), PAIRS, overnight),
        disarmed=disarmed,
    )


def render_watchlist(projection: MembershipProjection) -> bytes:
    lines = [
        line
        for header, members in zip(HEADINGS, projection.local, strict=True)
        for line in (header, *members)
    ]
    return ("\n".join(lines) + "\n").encode("ascii")


META_FILE = "live_meta_trend_manifest.json"
ALERT_FILE = "live_tv_alert_manifest.json"
WATCH_FILE = "tier0_sota_tv_watchlists_live.txt"
PAYLOAD_FILE = "tv_watchlist_sync_payload.json"
OUTPUTS = (META_FILE, ALERT_FILE, WATCH_FILE, PAYLOAD_FILE)

LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS tv_publications (
    output                         VARCHAR NOT NULL,
    published_at_utc_text          VARCHAR NOT NULL,

    published_at_utc               TIMESTAMPTZ NOT NULL,
    schema_version                 VARCHAR NOT NULL,
    companion_published_at_utc_text VARCHAR,
    scan_generated_at_utc_text     VARCHAR,
    scan_code_digest               VARCHAR,
    ranking_status                 VARCHAR NOT NULL,
    unavailable_reason             VARCHAR,
    source_file_sha256             VARCHAR,
    source_age_secs                DOUBLE,
    max_source_age_secs            DOUBLE NOT NULL,
    publisher_code_digest          VARCHAR NOT NULL,
    document_sha256                VARCHAR NOT NULL,
    rows_total                     INTEGER NOT NULL,
    eligible_total                 INTEGER NOT NULL,
    eligible_disarmed              INTEGER NOT NULL CHECK (eligible_disarmed = 0),

    receipt_context JSON NOT NULL,
    CHECK (output IN (
        'live_meta_trend_manifest.json', 'live_tv_alert_manifest.json',
        'tier0_sota_tv_watchlists_live.txt', 'tv_watchlist_sync_payload.json')),
    CHECK (published_at_utc = CAST(published_at_utc_text AS TIMESTAMPTZ)),
    CHECK ((output = 'live_meta_trend_manifest.json') = (companion_published_at_utc_text IS NULL)),
    UNIQUE (output, published_at_utc_text, document_sha256),
    PRIMARY KEY (output, published_at_utc_text)
);

CREATE TABLE IF NOT EXISTS tv_publication_receipts (
    output                 VARCHAR NOT NULL,
    published_at_utc_text  VARCHAR NOT NULL,
    readback_sha256        VARCHAR NOT NULL,
    confirmed_at_utc       TIMESTAMPTZ NOT NULL,
    confirmed_by           VARCHAR NOT NULL CHECK (confirmed_by IN ('SAME_TICK', 'NEXT_TICK')),
    CHECK (confirmed_at_utc >= CAST(published_at_utc_text AS TIMESTAMPTZ)),
    PRIMARY KEY (output, published_at_utc_text),

    FOREIGN KEY (output, published_at_utc_text, readback_sha256)
        REFERENCES tv_publications (output, published_at_utc_text, document_sha256)
);

CREATE TABLE IF NOT EXISTS tv_alert_events (
    event_id                          VARCHAR PRIMARY KEY,
    alert_type                        VARCHAR NOT NULL,
    symbol                            VARCHAR NOT NULL,
    side                              VARCHAR NOT NULL,
    bar_timeframe                     VARCHAR NOT NULL,
    bar_close_utc_ms                  BIGINT  NOT NULL,
    wire_alert_id                     VARCHAR,
    first_committed_at_utc_text       VARCHAR NOT NULL,
    first_scan_generated_at_utc_text  VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS tv_alert_publication_events (
    output                 VARCHAR NOT NULL,
    published_at_utc_text  VARCHAR NOT NULL,
    event_id               VARCHAR NOT NULL,
    payload_sha256         VARCHAR NOT NULL,
    CHECK (output = 'live_tv_alert_manifest.json'),
    PRIMARY KEY (output, published_at_utc_text, event_id),
    FOREIGN KEY (output, published_at_utc_text)
        REFERENCES tv_publications (output, published_at_utc_text),
    FOREIGN KEY (event_id) REFERENCES tv_alert_events (event_id)
);

CREATE TABLE IF NOT EXISTS tv_alert_publication_counts (
    output                     VARCHAR NOT NULL CHECK (output = 'live_tv_alert_manifest.json'),
    published_at_utc_text      VARCHAR NOT NULL,
    alerts                     INTEGER NOT NULL,
    suppressed_disarmed        INTEGER NOT NULL,
    suppressed_unavailable     INTEGER NOT NULL,
    suppressed_uncalibrated    INTEGER NOT NULL,
    suppressed_payload_changed INTEGER NOT NULL,
    PRIMARY KEY (output, published_at_utc_text),
    FOREIGN KEY (output, published_at_utc_text)
        REFERENCES tv_publications (output, published_at_utc_text)
);

CREATE TABLE IF NOT EXISTS tv_publication_symbols (
    output                 VARCHAR NOT NULL CHECK (output = 'live_meta_trend_manifest.json'),
    published_at_utc_text  VARCHAR NOT NULL,
    symbol                 VARCHAR NOT NULL,
    eligible               BOOLEAN NOT NULL,
    disarmed               BOOLEAN NOT NULL,
    unavailable_reason     VARCHAR,
    CHECK (NOT (eligible AND disarmed)),
    CHECK (NOT (eligible AND unavailable_reason IS NOT NULL)),
    PRIMARY KEY (output, published_at_utc_text, symbol),
    FOREIGN KEY (output, published_at_utc_text)
        REFERENCES tv_publications (output, published_at_utc_text)
);
"""


def _json_bytes(document: Mapping[str, Any]) -> bytes:
    return (json.dumps(document, indent=2, allow_nan=False) + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _replace_bytes(path: Path, data: bytes, *, deadline_ns: int | None = None) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            if deadline_ns is not None and monotonic_ns() > deadline_ns:
                raise TimeoutError("publication window expired")
            os.replace(temporary, path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def publisher_ledger(out: Path, state: Path) -> Generator[duckdb.DuckDBPyConnection]:
    """Serialize one publisher across output, private durable state, and reconciliation."""
    import fcntl

    for directory in (out, state):
        if not directory.is_dir() or directory.is_symlink() or directory.stat().st_mode & 0o077:
            raise ValueError("expected existing owner-private directory")
        if directory.stat().st_uid != os.geteuid():
            raise ValueError("publisher must own its private directory")
    if out.samefile(state) or any("tv_sota_pack" in p.resolve().parts for p in (out, state)):
        raise ValueError("distinct private publisher directories required")
    fd = os.open(state / "tv_publisher.lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    with os.fdopen(fd, "r+b"):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        database = state / "tv_publisher_ledger.duckdb"
        if database.is_symlink():
            raise ValueError("invalid ledger path")
        with duckdb.connect(
            str(database),
            config={"threads": 1, "temp_directory": str(state / "tv_publisher_ledger.duckdb.tmp")},
        ) as db:
            db.execute(LEDGER_SCHEMA)
            yield db


def _commit_output(
    db: duckdb.DuckDBPyConnection,
    proof: Mapping[str, Any],
    content: bytes,
    document: Mapping[str, Any],
    *,
    first_digests: Mapping[str, str | None] | None = None,
) -> None:
    """Commit proposed visible bytes and all symbol/event dependencies atomically."""
    output = proof["output"]
    stamp = proof["published_at_utc"]
    source = proof["source_scan"]
    counts = proof["counts"]
    total, eligible = counts["rows_total"], counts["eligible_total"]
    context = _receipt_context(proof, content)
    db.execute("BEGIN")
    try:
        db.execute(
            "INSERT INTO tv_publications VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                output,
                stamp,
                stamp,
                document["schema_version"],
                proof["companion_published_at_utc"],
                source["scan_generated_at_utc"],
                source["scan_code_digest"],
                proof["ranking_status"],
                proof["unavailable_reason"],
                source["source_file_sha256"],
                proof["source_age_secs"],
                180,
                proof["publisher_code_digest"],
                context["document_sha256"],
                total,
                eligible,
                0,
                json.dumps(context, allow_nan=False),
            ],
        )
        if output == META_FILE and document["rows"]:
            db.executemany(
                "INSERT INTO tv_publication_symbols VALUES (?,?,?,?,?,?)",
                [
                    (
                        output,
                        stamp,
                        r["symbol"],
                        r["eligible"],
                        r["disarmed"],
                        r["unavailable_reason"],
                    )
                    for r in document["rows"]
                ],
            )
        if output == ALERT_FILE:
            if (
                first_digests is not None
                and _first_digests(db, tuple(first_digests)) != first_digests
            ):
                raise PublicationFailure("evaluation")
            for event in document["alerts"]:
                event_id = event["event_id"]
                body_digest = _sha(_json_bytes(event["payload"]))
                if _payload_conflicts(db, event_id, body_digest):
                    raise ValueError("event payload conflict")
                db.execute(
                    "INSERT INTO tv_alert_events VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                    [
                        event_id,
                        event["alert_type"],
                        event["symbol"],
                        event["side"],
                        event["bar_timeframe"],
                        event["bar_close_utc_ms"],
                        event["payload"].get("alert_id"),
                        stamp,
                        source["scan_generated_at_utc"],
                    ],
                )
                db.execute(
                    "INSERT INTO tv_alert_publication_events VALUES (?,?,?,?)",
                    [output, stamp, event_id, body_digest],
                )
            ac = document["counts"]
            db.execute(
                "INSERT INTO tv_alert_publication_counts VALUES (?,?,?,?,?,?,?)",
                [
                    output,
                    stamp,
                    ac["alerts"],
                    ac["suppressed_disarmed"],
                    ac["suppressed_unavailable"],
                    ac["suppressed_uncalibrated"],
                    ac["suppressed_payload_changed"],
                ],
            )
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


def _first_digests(
    db: duckdb.DuckDBPyConnection, event_ids: Sequence[str]
) -> dict[str, str | None]:
    if len(event_ids) != len(set(event_ids)):
        raise PublicationFailure("evaluation")
    first: dict[str, str | None] = dict.fromkeys(event_ids)
    if event_ids:
        first.update(
            db.execute(
                "SELECT event_id, arg_min(payload_sha256,published_at_utc_text) "
                "FROM tv_alert_publication_events WHERE event_id IN (SELECT unnest(?)) "
                "GROUP BY event_id",
                [list(event_ids)],
            ).fetchall()
        )
    return first


def _payload_conflicts(db: duckdb.DuckDBPyConnection, event_id: str, body_digest: str) -> bool:
    return (
        db.execute(
            "SELECT 1 FROM tv_alert_publication_events WHERE event_id=? AND payload_sha256<>?"
            " LIMIT 1",
            [event_id, body_digest],
        ).fetchone()
        is not None
    )


@dataclass
class _Timeline:
    last: datetime | None = None

    def mark(self, instant: datetime) -> None:
        if self.last is not None and instant < self.last:
            raise PublicationFailure("clock-stepped-back")
        self.last = instant


def _confirm(
    db: duckdb.DuckDBPyConnection,
    out: Path,
    proof: dict[str, Any],
    *,
    mode: str,
    timeline: _Timeline | None = None,
) -> None:
    output = proof["output"]
    stamp = proof["published_at_utc"]
    if output not in OUTPUTS or (out / output).is_symlink():
        raise ValueError("invalid visible output path")
    visible = (out / output).read_bytes()
    if len(visible) != proof["byte_length"] or _sha(visible) != proof["document_sha256"]:
        raise ReadbackMismatch("visible output disagrees with publication")
    if output != WATCH_FILE:
        model = {META_FILE: MetaManifest, ALERT_FILE: AlertManifest, PAYLOAD_FILE: DisplayPayload}[
            output
        ]
        document = model.model_validate(_read_object(visible))
        if document.publication.published_at_utc != stamp:
            raise ValueError("readback publication instant differs")
    row = db.execute(
        "SELECT confirmed_at_utc, confirmed_by FROM tv_publication_receipts "
        "WHERE output=? AND published_at_utc_text=?",
        [output, stamp],
    ).fetchone()
    if row is None:
        confirmed = _wall_now()
        if timeline is not None:
            timeline.mark(confirmed)
    else:
        confirmed, mode = row
    receipt = {
        **proof,
        "confirmed_by": mode,
        "confirmed_at_utc": confirmed.astimezone(UTC).isoformat(timespec="microseconds"),
        "readback_sha256": proof["document_sha256"],
    }
    path = out / (output + ".receipt.json")
    if path.is_symlink():
        raise ValueError("invalid receipt path")
    valid = _pinned_receipt(receipt)
    if output != WATCH_FILE:
        _check_document_receipt(document, valid)
    sealed = _json_bytes(valid.model_dump())
    previous = path.read_bytes() if path.exists() else None
    db.execute("BEGIN")
    try:
        if row is None:
            db.execute(
                "INSERT INTO tv_publication_receipts VALUES (?,?,?,?,?)",
                [output, stamp, proof["document_sha256"], confirmed, mode],
            )
        if previous != sealed:
            _replace_bytes(path, sealed)
        if path.read_bytes() != sealed:
            raise ReadbackMismatch("receipt readback mismatch")
        db.execute("COMMIT")
    except BaseException:
        try:
            db.execute("ROLLBACK")
        finally:
            if path.exists() and path.read_bytes() != previous:
                if previous is None:
                    path.unlink()
                    _sync_directory(out)
                else:
                    _replace_bytes(path, previous)
        raise


def _reconcile(
    db: duckdb.DuckDBPyConnection, out: Path, *, timeline: _Timeline | None = None
) -> set[str]:
    skipped: set[str] = set()
    for output, stamp, digest, context in db.execute(
        "SELECT output, published_at_utc_text, document_sha256, receipt_context "
        "FROM tv_publications "
        "QUALIFY row_number() OVER (PARTITION BY output ORDER BY published_at_utc DESC)=1"
    ).fetchall():
        proof = json.loads(context)
        if (proof.get("output"), proof.get("published_at_utc"), proof.get("document_sha256")) != (
            output,
            stamp,
            digest,
        ) or output not in OUTPUTS:
            raise ValueError("ledger output identity mismatch")
        path = out / output
        try:
            if path.is_symlink():
                raise OSError("invalid visible output path")
            visible = path.read_bytes()
        except FileNotFoundError:
            continue
        except OSError:
            skipped.add(output)
            continue
        if _sha(visible) == proof["document_sha256"]:
            _confirm(db, out, proof, mode="NEXT_TICK", timeline=timeline)
    return skipped


LEDGER_TABLES = (
    "tv_publications",
    "tv_publication_receipts",
    "tv_alert_events",
    "tv_alert_publication_events",
    "tv_alert_publication_counts",
    "tv_publication_symbols",
)
SNAPSHOT_NAME = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z")


def _export_snapshot(
    db: duckdb.DuckDBPyConnection, state: Path, *, timeline: _Timeline | None = None
) -> None:
    snapshots = state / "snapshots"
    snapshots.mkdir(mode=0o700, exist_ok=True)
    if snapshots.is_symlink():
        raise ValueError("invalid snapshot directory")
    now = _wall_now()
    if timeline is not None:
        timeline.mark(now)
    name = now.strftime("%Y%m%dT%H%M%S.%fZ")
    existing = sorted(
        p
        for p in snapshots.iterdir()
        if SNAPSHOT_NAME.fullmatch(p.name) and p.is_dir() and not p.is_symlink()
    )
    if existing and name <= existing[-1].name:
        raise ValueError("snapshot clock must advance")
    temp = Path(tempfile.mkdtemp(prefix=f".tmp-{os.getpid()}-", dir=snapshots))
    try:
        tables = {}
        for table in LEDGER_TABLES:
            path = temp / (table + ".parquet")
            relation = db.table(table)
            relation.write_parquet(str(path))
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                os.fsync(stream.fileno())
            tables[table] = {"file": path.name, "rows": len(relation), "sha256": digest}
        latest = dict.fromkeys(OUTPUTS)
        latest.update(
            db.execute(
                "SELECT output, max(published_at_utc_text) FROM tv_publication_receipts "
                "GROUP BY output"
            ).fetchall()
        )
        manifest = {
            "schema_version": "tier0.tv-publisher-ledger-snapshot.v1",
            "exported_at_utc": now.isoformat(timespec="microseconds"),
            "latest_receipted": latest,
            "tables": tables,
        }
        _replace_bytes(temp / "manifest.json", _json_bytes(manifest))
        os.rename(temp, snapshots / name)
        _sync_directory(snapshots)
        for old in [*existing[:-1], *snapshots.glob(".tmp-*")]:
            if old.is_dir() and not old.is_symlink():
                shutil.rmtree(old)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def _wall_now() -> datetime:
    return datetime.now(UTC)


class _WireModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", hide_input_in_errors=True, allow_inf_nan=False
    )

    # Literal equality in Pydantic otherwise accepts JSON false or 0.0 for the integer zero.
    @field_validator(
        "ceiling_us",
        "eligible_disarmed",
        "max_source_age_secs",
        "max_age_secs",
        "qty",
        "total_intervals",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def _integer_literal(cls, value: Any) -> int:
        if type(value) is not int:
            raise ValueError("expected a JSON integer")
        return value

    @field_validator(
        "host_clock_read",
        "order_eligible",
        "paper_only",
        "live_execution_enabled",
        "semi_auto_confirmed",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def _boolean_literal(cls, value: Any) -> bool:
        if type(value) is not bool:
            raise ValueError("expected a JSON boolean")
        return value


Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$", min_length=64, max_length=64)]
Count = Annotated[int, Field(ge=0)]
RankingStatus = Literal[
    "CURRENT",
    "UNAVAILABLE_MISSING",
    "UNAVAILABLE_INVALID",
    "UNAVAILABLE_STALE",
    "UNAVAILABLE_DIGEST_MISMATCH",
    "UNAVAILABLE_CLOCK_UNVERIFIED",
]
Reason = Literal[
    "UNAVAILABLE_MISSING",
    "UNAVAILABLE_INVALID",
    "UNAVAILABLE_STALE",
    "UNAVAILABLE_DIGEST_MISMATCH",
    "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH",
    "UNAVAILABLE_CLOCK_UNVERIFIED",
]


class SourceIdentity(_WireModel):
    scan_generated_at_utc: str | None
    scan_code_digest: Digest | None
    unavailable_reason: Reason | None

    @model_validator(mode="after")
    def _source(self) -> Self:
        if self.scan_generated_at_utc is not None:
            _source_stamp(self.scan_generated_at_utc)
        if self.unavailable_reason is None and (
            self.scan_generated_at_utc is None or self.scan_code_digest is None
        ):
            raise ValueError("current source lacks identity")
        return self


class _PublicationTime(_WireModel):
    published_at_utc: str
    publisher_code_digest: Digest

    @field_validator("published_at_utc")
    @classmethod
    def _published_at(cls, value: str) -> str:
        if _utc_instant(value).isoformat(timespec="microseconds") != value:
            raise ValueError("invalid publication instant")
        return value


class DisplayPublication(_PublicationTime):
    output: Literal["tv_watchlist_sync_payload.json"]


class WatchlistFile(_WireModel):
    output: Literal["tier0_sota_tv_watchlists_live.txt"]
    sha256: Digest
    byte_length: Count


class Section(_WireModel):
    index: int
    header: str
    kind: Literal["STATIC", "DYNAMIC"]
    members: list[str]
    projected_members: list[str]


class Overlap(_WireModel):
    tv_symbol: str
    section_indexes: list[int]
    projected_section_index: int


class DisplayCounts(_WireModel):
    members_total: Count
    projected_total: Count
    overlap_symbols: Count
    unresolved_exchange: Count
    disarmed_excluded: Count


def _section_records(projection: MembershipProjection) -> list[Section]:
    return [
        Section(
            index=i,
            header=header,
            kind="DYNAMIC" if i in (3, 4) else "STATIC",
            members=list(members),
            projected_members=list(projected),
        )
        for i, (header, members, projected) in enumerate(
            zip(HEADINGS, projection.local, projection.projected, strict=True), 1
        )
    ]


def _overlap_records(projection: MembershipProjection) -> list[Overlap]:
    return [
        Overlap(tv_symbol=s, section_indexes=list(indexes), projected_section_index=indexes[0])
        for s, indexes in projection.memberships.items()
        if len(indexes) > 1
    ]


class DisplayPayload(_WireModel):
    schema_version: Literal["tier0.tv-watchlist-sync-payload.v2"]
    publication: DisplayPublication
    source_scan: SourceIdentity
    watchlist_file: WatchlistFile
    sections: list[Section]
    overlaps: list[Overlap]
    counts: DisplayCounts

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        projection = project_memberships([row.members for row in self.sections], disarmed=set())
        if self.sections != _section_records(projection) or self.overlaps != _overlap_records(
            projection
        ):
            raise ValueError("section membership mapping mismatch")
        if self.source_scan.unavailable_reason and any(projection.local[2:4]):
            raise ValueError("dynamic membership on unavailable scan")
        if self.source_scan.unavailable_reason is None and (
            self.source_scan.scan_code_digest != self.publication.publisher_code_digest
            or self.source_scan.scan_generated_at_utc is None
            or _utc_instant(self.source_scan.scan_generated_at_utc)
            > _utc_instant(self.publication.published_at_utc)
        ):
            raise ValueError("release identity mismatch")
        if (sum(map(len, projection.local)), len(projection.memberships), len(self.overlaps)) != (
            self.counts.members_total,
            self.counts.projected_total,
            self.counts.overlap_symbols,
        ):
            raise ValueError("section count mismatch")
        data = render_watchlist(projection)
        if self.watchlist_file.sha256 != _sha(data) or self.watchlist_file.byte_length != len(data):
            raise ValueError("watchlist bytes mismatch")
        return self


def build_display_payload(
    projection: MembershipProjection, publication: DisplayPublication, source: SourceIdentity
) -> DisplayPayload:
    data = render_watchlist(projection)
    overlaps = _overlap_records(projection)
    return DisplayPayload(
        schema_version="tier0.tv-watchlist-sync-payload.v2",
        publication=publication,
        source_scan=source,
        watchlist_file=WatchlistFile(
            output="tier0_sota_tv_watchlists_live.txt", sha256=_sha(data), byte_length=len(data)
        ),
        sections=_section_records(projection),
        overlaps=overlaps,
        counts=DisplayCounts(
            members_total=sum(map(len, projection.local)),
            projected_total=len(projection.memberships),
            overlap_symbols=len(overlaps),
            unresolved_exchange=projection.unresolved_exchange,
            disarmed_excluded=projection.disarmed_excluded,
        ),
    )


class ReceiptSource(_WireModel):
    scan_generated_at_utc: str | None
    scan_code_digest: Digest | None
    source_file_sha256: Digest | None
    ranking_source: Literal["EMBEDDED", "STANDALONE"] | None
    ranking_file_sha256: Digest | None

    @model_validator(mode="after")
    def _ranking(self) -> Self:
        if (self.ranking_source == "STANDALONE") != (self.ranking_file_sha256 is not None):
            raise ValueError("ranking byte receipt mismatch")
        if self.scan_generated_at_utc is not None:
            _source_stamp(self.scan_generated_at_utc)
        return self


class _ClockInstants(_WireModel):
    @field_validator(
        "generated_at_utc",
        "wall_utc",
        "produced_wall_utc",
        "observed_wall_utc",
        "bound_measured_at_utc",
        "bound_valid_from_utc",
        "bound_valid_until_utc",
        "bound_expires_at_utc",
        check_fields=False,
    )
    @classmethod
    def _calendar(cls, value: str | None) -> str | None:
        if value is not None:
            _utc_instant(value)
        return value


class PublisherClock(_ClockInstants):
    observer_id: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[^\n\r]+$")] | None
    wall_utc: str
    wall_ns: Count
    boot_id: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[^\n\r]+$")] | None
    boottime_ns: Count | None
    monotonic_ns: Count | None
    clock_resolution_us: Count | None
    timebase_id: Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[^\n\r]+$")] | None
    relative_error_bound_us: Count | None
    bound_provenance: (
        Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[^\n\r]+$")] | None
    )
    bound_measured_at_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    bound_valid_for_seconds: Count | None
    bound_expires_at_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    host_clock_read: Literal[True]


class ProducerClock(_ClockInstants):
    generated_at_utc: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")]
    scan_code_digest: Digest
    wall_utc: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    wall_ns: Count | None
    boot_id: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[^\n\r]+$")] | None
    boottime_ns: Count | None
    monotonic_ns: Count | None
    clock_resolution_us: Count | None
    timebase_id: Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[^\n\r]+$")] | None
    relative_error_bound_us: Count | None
    bound_provenance: (
        Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[^\n\r]+$")] | None
    )
    bound_measured_at_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    bound_valid_for_seconds: Count | None
    bound_expires_at_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    host_clock_read: bool


class ClockBracket(_WireModel):
    boottime_before_ns: Count | None
    boottime_after_ns: Count | None


class SourceFreshness(_ClockInstants):
    available: bool
    verdict: Literal[
        "AVAILABLE",
        "UNAVAILABLE_CLOCK_UNVERIFIED",
        "UNAVAILABLE_MISSING",
        "UNAVAILABLE_INVALID",
        "UNAVAILABLE_STALE",
    ]
    reason: Literal[
        None,
        "UNAVAILABLE_CLOCK_UNVERIFIED",
        "UNAVAILABLE_MISSING",
        "UNAVAILABLE_INVALID",
        "UNAVAILABLE_STALE",
    ]
    unavailable_reason: Literal[
        None,
        "UNAVAILABLE_CLOCK_UNVERIFIED",
        "UNAVAILABLE_MISSING",
        "UNAVAILABLE_INVALID",
        "UNAVAILABLE_STALE",
    ]
    observed_age_us: int | None
    bound_us: Count | None
    lower_bound_us: int | None
    upper_bound_us: int | None
    ceiling_us: Literal[180000000]
    same_timebase: bool
    bound_provenance: (
        Annotated[str, Field(min_length=1, max_length=512, pattern=r"^[^\n\r]+$")] | None
    )
    produced_timebase_id: (
        Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[^\n\r]+$")] | None
    )
    observed_timebase_id: (
        Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[^\n\r]+$")] | None
    )
    local_clock_name: Literal["wall_utc"]
    offset_convention: Literal["producer_wall_minus_reader_wall"]
    produced_wall_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    observed_wall_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    produced_local_us: int | None
    observed_local_us: int | None
    raw_age_us: int | None
    offset_mode: Literal[
        "same_timebase",
        "absolute_bound",
        "signed_offset_interval",
        "corrected_midpoint_radius",
        "unverified",
    ]
    offset_lo_us: int | None
    offset_hi_us: int | None
    offset_midpoint_us: int | None
    residual_radius_us: Count | None
    drift_resolution_us: Count | None
    includes_drift_and_resolution: bool | None
    bound_evidence_kind: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    bound_record_sha256: (
        Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[^\n\r]+$")] | None
    )
    bound_measured_at_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    bound_valid_for_seconds: int | None
    bound_valid_from_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    bound_valid_until_utc: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )

    @model_validator(mode="after")
    def _valid_interval(self) -> Self:
        low, high = self.lower_bound_us, self.upper_bound_us
        if self.available != (self.verdict == "AVAILABLE") or (
            self.reason,
            self.unavailable_reason,
        ) != ((None, None) if self.available else (self.verdict, self.verdict)):
            raise ValueError("freshness reason and verdict disagree")
        if low is not None and high is not None:
            if low > high:
                raise ValueError("inverted freshness interval")
            expected = (
                "UNAVAILABLE_INVALID"
                if high < 0
                else "UNAVAILABLE_STALE"
                if low >= self.ceiling_us
                else "AVAILABLE"
                if low >= 0 and high < self.ceiling_us
                else "UNAVAILABLE_CLOCK_UNVERIFIED"
            )
            if self.verdict != expected:
                raise ValueError("freshness interval contradicts verdict")
        elif self.verdict in ("AVAILABLE", "UNAVAILABLE_STALE"):
            raise ValueError("missing decisive freshness interval")
        if self.offset_mode in ("signed_offset_interval", "corrected_midpoint_radius"):
            self._validate_signed_evidence()
        return self

    def _validate_signed_evidence(self) -> None:
        if (
            self.same_timebase
            or not re.fullmatch(r"[a-f0-9]{64}", self.bound_record_sha256 or "")
            or self.bound_evidence_kind
            not in ("PAIRED_TWO_WAY_EXCHANGE", "SYMMETRIC_MEASURED_BOUND")
            or not self.bound_provenance
            or not self.bound_valid_from_utc
            or not self.bound_valid_until_utc
            or any(
                value is None
                for value in (
                    self.produced_wall_utc,
                    self.observed_wall_utc,
                    self.raw_age_us,
                    self.offset_lo_us,
                    self.offset_hi_us,
                    self.offset_midpoint_us,
                    self.residual_radius_us,
                    self.includes_drift_and_resolution,
                )
            )
        ):
            raise ValueError("signed interval lacks measured evidence")
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        produced = _utc_instant(self.produced_wall_utc)
        observed = _utc_instant(self.observed_wall_utc)
        unit = timedelta(microseconds=1)
        if (self.produced_local_us, self.observed_local_us, self.raw_age_us) != (
            (produced - epoch) // unit,
            (observed - epoch) // unit,
            (observed - produced) // unit,
        ):
            raise ValueError("signed raw clock readings disagree with retained stamps")
        if _utc_instant(self.bound_valid_from_utc) > _utc_instant(self.bound_valid_until_utc):
            raise ValueError("inverted signed evidence validity span")


class Acquisition(_WireModel):
    entitled_source_present: bool
    market_data_feed: (
        Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\n\r]+$")] | None
    )
    feed_sources_count: Count | None
    universe_scanned: Count | None


class LedgerCounts(_WireModel):
    rows_total: Count
    eligible_total: Count
    eligible_disarmed: Literal[0]


class ReceiptAlerts(_WireModel):
    alerts: Count
    suppressed_unavailable: Count
    suppressed_disarmed: Count
    suppressed_uncalibrated: Count
    suppressed_payload_changed: Count


class SideCounts(_WireModel):
    evidence_id: str | None
    evidence_sha256: Digest | None
    status: Literal["QUALIFIED", "NOT_QUALIFIED", "UNAVAILABLE"]
    reason: (
        Literal[
            "NO_QUALIFYING_ENTRY_RULE",
            "CALIBRATION_EVIDENCE_NOT_SUPPLIED",
            "CALIBRATION_EVIDENCE_INVALID",
        ]
        | None
    )
    qualified_count: Count | None
    cohort_count: Count | None

    @model_validator(mode="after")
    def _calibration(self) -> Self:
        if (self.evidence_id is None, self.evidence_sha256 is None) != (
            self.status == "UNAVAILABLE",
            self.status == "UNAVAILABLE",
        ):
            raise ValueError("invalid calibration identity")
        if self.status == "UNAVAILABLE":
            if (
                self.qualified_count is not None
                or self.cohort_count is not None
                or self.reason
                not in ("CALIBRATION_EVIDENCE_NOT_SUPPLIED", "CALIBRATION_EVIDENCE_INVALID")
            ):
                raise ValueError("invalid unavailable calibration")
        elif (
            self.cohort_count is None
            or self.qualified_count is None
            or self.cohort_count < 1
            or self.qualified_count > self.cohort_count
            or (self.qualified_count > 0) != (self.status == "QUALIFIED")
            or self.reason != (None if self.status == "QUALIFIED" else "NO_QUALIFYING_ENTRY_RULE")
        ):
            raise ValueError("invalid calibration counts")
        return self


class ReceiptCalibration(_WireModel):
    LONG: SideCounts
    SHORT: SideCounts


class MetaCounts(_WireModel):
    rows: Count
    eligible: Count
    disarmed: Count
    eligible_disarmed: Literal[0]
    unavailable: Count


class WatchCounts(_WireModel):
    section_line_counts: Annotated[list[Count], Field(min_length=6, max_length=6)]
    overlap_symbols: Count
    unresolved_exchange: Count
    disarmed_excluded: Count


def qualified_freshness(result: Mapping[str, Any] | None, *, ceiling_us: int) -> str:
    """Check the shared evaluator's verdict against its exact interval at this stage."""
    if (
        not result
        or type(result.get("ceiling_us")) is not int
        or result["ceiling_us"] != ceiling_us
    ):
        return "UNAVAILABLE_CLOCK_UNVERIFIED"
    low, high = result.get("lower_bound_us"), result.get("upper_bound_us")
    if type(low) is not int or type(high) is not int or low > high:
        return "UNAVAILABLE_CLOCK_UNVERIFIED"
    verdict = result.get("verdict")
    if verdict == "UNAVAILABLE_INVALID" and high < 0:
        return verdict
    if verdict == "UNAVAILABLE_STALE" and low >= ceiling_us:
        return verdict
    if verdict == "AVAILABLE" and result.get("available") is True and 0 <= low <= high < ceiling_us:
        return verdict
    return "UNAVAILABLE_CLOCK_UNVERIFIED"


OUTPUT_SCHEMAS = {
    META_FILE: ("tier0.live-meta-trend.v1", "live_meta_trend_manifest.v1.schema.json"),
    ALERT_FILE: ("tier0.tv-alert-publication.v1", "tv_alert_publication.v1.schema.json"),
    WATCH_FILE: ("tier0.six-section-watchlist-text.v1", None),
    PAYLOAD_FILE: (
        "tier0.tv-watchlist-sync-payload.v2",
        "tv_watchlist_sync_payload.v2.schema.json",
    ),
}


class PublicationReceipt(_WireModel):
    output_schema_version: str
    output_schema_sha256: Digest | None
    publisher_clock_bracket: ClockBracket
    acquisition_evidence: Acquisition | None
    bar_close_to_publication: Literal["UNAVAILABLE"]
    meta_trend_counts: MetaCounts
    alert_counts: ReceiptAlerts | None
    alert_candidate_source: Literal["BOUND", "NOT_BOUND"] | None
    schema_version: Literal["tier0.tv-publication-receipt.v1"]
    output: Literal[
        "live_meta_trend_manifest.json",
        "live_tv_alert_manifest.json",
        "tier0_sota_tv_watchlists_live.txt",
        "tv_watchlist_sync_payload.json",
    ]
    byte_length: Annotated[int, Field(gt=0)]
    document_sha256: Digest
    readback_sha256: Digest
    published_at_utc: str
    companion_published_at_utc: str | None
    confirmed_at_utc: str
    confirmed_by: Literal["SAME_TICK", "NEXT_TICK"]
    source_scan: ReceiptSource
    publisher_code_digest: Digest
    ranking_status: RankingStatus
    unavailable_reason: Reason | None
    source_age_secs: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    max_source_age_secs: Literal[180]
    max_age_secs: Literal[60]
    source_freshness: SourceFreshness | None
    producer_clock: ProducerClock | None
    publisher_clock: PublisherClock
    calibration: ReceiptCalibration
    counts: LedgerCounts
    watchlist: WatchCounts | None

    def verify_source_evidence(self, record: Mapping[str, Any] | None) -> None:
        """Replay the original bound record in its declared clock before publication."""
        fresh = self.source_freshness
        if fresh is None:
            return
        if fresh.offset_mode == "unverified":
            if fresh.lower_bound_us is not None or fresh.upper_bound_us is not None:
                raise PublicationFailure("evaluation")
            return
        if record is None and fresh.offset_mode in ("same_timebase", "absolute_bound"):
            return
        if record is None or self.producer_clock is None:
            raise PublicationFailure("evaluation")
        # The record retains the validity clock and exchange anchors omitted from the frozen wire.
        result = _gate_functions().evaluate_clock_freshness(
            self.producer_clock.model_dump(),
            self.publisher_clock.model_dump(),
            ceiling_seconds=self.max_source_age_secs,
            offset_evidence=record,
        )
        if result != fresh.model_dump():
            raise PublicationFailure("evaluation")

    @model_validator(mode="after")
    def _qualified(self) -> Self:
        published = _utc_instant(self.published_at_utc)
        if (
            published.isoformat(timespec="microseconds") != self.published_at_utc
            or _utc_instant(self.confirmed_at_utc).isoformat(timespec="microseconds")
            != self.confirmed_at_utc
            or _utc_instant(self.confirmed_at_utc) < published
        ):
            raise ValueError("invalid receipt instants")
        clock = self.publisher_clock
        before, after = (
            self.publisher_clock_bracket.boottime_before_ns,
            self.publisher_clock_bracket.boottime_after_ns,
        )
        if (
            before is not None
            and after is not None
            and (
                before > after
                or clock.boottime_ns is not None
                and not before <= clock.boottime_ns <= after
            )
        ):
            raise ValueError("invalid publication clock bracket")
        if self.published_at_utc != clock.wall_utc or clock.wall_ns // 1000 != (
            published - datetime(1970, 1, 1, tzinfo=UTC)
        ) // timedelta(microseconds=1):
            raise ValueError("publication clock refers to another instant")
        version, schema = OUTPUT_SCHEMAS[self.output]
        if self.output_schema_version != version or (schema is None) != (
            self.output_schema_sha256 is None
        ):
            raise ValueError("invalid output schema identity")
        if (self.acquisition_evidence is None) != (self.source_freshness is None):
            raise ValueError("freshness and acquisition presence differ")
        mc = self.meta_trend_counts
        if mc.eligible + max(mc.unavailable, mc.disarmed) > mc.rows or (
            self.unavailable_reason and (mc.eligible or mc.unavailable != mc.rows)
        ):
            raise ValueError("invalid companion row counts")
        if (self.alert_counts is None) != (self.output != ALERT_FILE) or (
            self.alert_candidate_source is None
        ) != (self.output != ALERT_FILE):
            raise ValueError("invalid alert receipt")
        if self.alert_counts and (
            self.alert_candidate_source == "NOT_BOUND"
            and any(self.alert_counts.model_dump().values())
            or self.unavailable_reason
            and self.alert_counts.alerts
            or self.alert_counts.alerts
            and not mc.eligible
        ):
            raise ValueError("invalid alert counts")
        if self.watchlist and (
            self.watchlist.section_line_counts[2] > 15
            or self.unavailable_reason
            and any(self.watchlist.section_line_counts[2:4])
        ):
            raise ValueError("invalid display counts")
        total = (
            mc.rows
            if self.output == META_FILE
            else self.alert_counts.alerts
            if self.alert_counts
            else sum(self.watchlist.section_line_counts[2:4])
            if self.watchlist
            else 0
        )
        if (self.counts.rows_total, self.counts.eligible_total) != (
            total,
            mc.eligible if self.output == META_FILE else total,
        ):
            raise ValueError("ledger counts disagree")
        if not self.unavailable_reason and (
            not self.acquisition_evidence or not self.acquisition_evidence.entitled_source_present
        ):
            raise ValueError("missing acquisition evidence")
        if self.ranking_status == "UNAVAILABLE_STALE" and (
            self.source_age_secs is None or self.source_age_secs < 180
        ):
            raise ValueError("missing stale age")
        if self.ranking_status in ("UNAVAILABLE_STALE", "UNAVAILABLE_CLOCK_UNVERIFIED") and (
            self.source_freshness is None or self.source_freshness.verdict != self.ranking_status
        ):
            raise ValueError("freshness verdict mismatch")
        scan_time = self.source_scan.scan_generated_at_utc
        observed = _utc_instant(scan_time) if scan_time is not None else None
        producer = self.producer_clock
        if (
            producer
            and observed
            and (
                producer.scan_code_digest != self.source_scan.scan_code_digest
                or _utc_instant(producer.generated_at_utc) != observed
            )
        ):
            raise ValueError("producer clock names a different scan")
        fresh_result = self.source_freshness
        if fresh_result and (
            fresh_result.available
            and (self.source_age_secs is None or self.source_age_secs >= 180)
            or fresh_result.verdict == "UNAVAILABLE_STALE"
            and (self.source_age_secs is None or self.source_age_secs < 180)
        ):
            raise ValueError("freshness verdict cannot be represented with the stated wall age")
        if fresh_result and (
            fresh_result.produced_wall_utc is not None
            and observed is not None
            and _utc_instant(fresh_result.produced_wall_utc) != observed
            or fresh_result.observed_wall_utc is not None
            and _utc_instant(fresh_result.observed_wall_utc) != published
        ):
            raise ValueError("freshness names a different observation")
        if self.source_age_secs != (
            (published - observed).total_seconds() if observed and observed <= published else None
        ):
            raise ValueError("source age does not match the retained scan and publication instants")
        if self.document_sha256 != self.readback_sha256:
            raise ValueError("receipt digest mismatch")
        if (self.output == META_FILE) != (self.companion_published_at_utc is None):
            raise ValueError("missing or invalid companion")
        if self.companion_published_at_utc is not None and (
            _utc_instant(self.companion_published_at_utc) > published
            or _utc_instant(self.companion_published_at_utc).isoformat(timespec="microseconds")
            != self.companion_published_at_utc
        ):
            raise ValueError("future companion")
        display = self.output in (WATCH_FILE, PAYLOAD_FILE)
        if display != (self.watchlist is not None) or (
            display and self.companion_published_at_utc != self.published_at_utc
        ):
            raise ValueError("invalid display companion")
        if self.unavailable_reason and self.meta_trend_counts.eligible:
            raise ValueError("unavailable source has eligible rows")
        if self.ranking_status == "CURRENT":
            fresh = self.source_freshness.model_dump() if self.source_freshness else {}
            if (
                self.unavailable_reason not in (None, "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH")
                or not self.producer_clock
                or qualified_freshness(fresh, ceiling_us=180_000_000) != "AVAILABLE"
                or self.source_age_secs is None
                or self.source_age_secs >= 180
                or not all(
                    (
                        self.source_scan.scan_generated_at_utc,
                        self.source_scan.scan_code_digest,
                        self.source_scan.source_file_sha256,
                        self.source_scan.ranking_source,
                    )
                )
                or (
                    (self.unavailable_reason == "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH")
                    != (self.source_scan.scan_code_digest != self.publisher_code_digest)
                )
            ):
                raise ValueError("current publication lacks source evidence")
        elif self.unavailable_reason is None or (
            self.ranking_status != self.unavailable_reason
            and (self.ranking_status, self.unavailable_reason)
            != ("UNAVAILABLE_INVALID", "UNAVAILABLE_DIGEST_MISMATCH")
        ):
            raise ValueError("status and unavailable reason disagree")
        return self


def _pinned_receipt(data: Mapping[str, Any]) -> PublicationReceipt:
    receipt = PublicationReceipt.model_validate(data)
    _, schema = OUTPUT_SCHEMAS[receipt.output]
    if receipt.output_schema_sha256 != (SCHEMA_PINS[schema] if schema else None):
        raise ValueError("receipt output schema pin mismatch")
    return receipt


def _source_stamp(value: str) -> str:
    _utc_instant(value)
    if not value.endswith("+00:00"):
        raise ValueError("expected source UTC offset")
    return value


SourceStamp = Annotated[str, AfterValidator(_source_stamp)]
Vote = Annotated[int, Field(ge=-1, le=1)] | None
WIRE_SYMBOL = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,15}$")
Symbol = Annotated[str, Field(pattern=WIRE_SYMBOL.pattern)]
SourceRef = Annotated[str, Field(min_length=1, max_length=128)]


def _date_text(value: str) -> str:
    date.fromisoformat(value)
    return value


DateText = Annotated[
    str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"), AfterValidator(_date_text)
]
AlertType = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")]


class _ManifestTime(_PublicationTime):
    published_at_et: str
    max_age_secs: Literal[60]

    @model_validator(mode="after")
    def _local_publication(self) -> Self:
        et = _utc_instant(self.published_at_utc).astimezone(ZoneInfo("America/New_York"))
        if et.isoformat(timespec="microseconds") != self.published_at_et:
            raise ValueError("publication instants disagree")
        return self


class ManifestPublication(_ManifestTime):
    output: Literal["live_meta_trend_manifest.json"]


class AlertPublication(_ManifestTime):
    output: Literal["live_tv_alert_manifest.json"]
    companion_meta_trend_published_at_utc: SourceStamp


class ManifestSource(ReceiptSource):
    scan_generated_at_utc: SourceStamp | None
    risk_kernel_sha256: Digest | None
    movers_schema_version: Literal["tier0.whole-market-movers.v2"] | None
    ranking_schema_version: Literal["tier0.grand-market-ranking.v1"] | None
    ranking_status: RankingStatus
    unavailable_reason: Reason | None
    source_age_secs: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    max_source_age_secs: Literal[180]
    active_session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] | None

    @model_validator(mode="after")
    def _availability(self) -> Self:
        if self.ranking_status == "CURRENT":
            if (
                self.unavailable_reason not in (None, "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH")
                or self.source_age_secs is None
                or self.source_age_secs >= 180
                or not all(
                    (
                        self.scan_generated_at_utc,
                        self.scan_code_digest,
                        self.risk_kernel_sha256,
                        self.movers_schema_version,
                        self.ranking_schema_version,
                        self.source_file_sha256,
                        self.active_session,
                        self.ranking_source,
                    )
                )
            ):
                raise ValueError("current scan lacks valid identity and age")
        elif self.unavailable_reason is None or (
            self.ranking_status != self.unavailable_reason
            and (self.ranking_status, self.unavailable_reason)
            != ("UNAVAILABLE_INVALID", "UNAVAILABLE_DIGEST_MISMATCH")
        ):
            raise ValueError("scan status disagrees with reason")
        if self.ranking_status == "UNAVAILABLE_STALE" and (
            self.scan_generated_at_utc is None
            or self.source_age_secs is None
            or self.source_age_secs < 180
        ):
            raise ValueError("missing stale scan evidence")
        return self


class CalibrationSide(_WireModel):
    status: Literal["UNAVAILABLE", "NOT_QUALIFIED", "QUALIFIED"]
    evidence_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")] | None
    evidence_sha256: Digest | None
    data_cutoff_date: DateText | None
    reason: (
        Literal[
            "CALIBRATION_EVIDENCE_NOT_SUPPLIED",
            "CALIBRATION_EVIDENCE_INVALID",
            "NO_QUALIFYING_ENTRY_RULE",
        ]
        | None
    )
    qualified_count: Count | None = None
    cohort_count: Count | None = None

    @model_validator(mode="after")
    def _pin(self) -> Self:
        pin = (self.evidence_id, self.evidence_sha256, self.data_cutoff_date)
        if self.status == "UNAVAILABLE":
            if any(pin) or self.reason not in (
                "CALIBRATION_EVIDENCE_NOT_SUPPLIED",
                "CALIBRATION_EVIDENCE_INVALID",
            ):
                raise ValueError("invalid unavailable calibration")
        elif not all(pin) or self.reason != (
            None if self.status == "QUALIFIED" else "NO_QUALIFYING_ENTRY_RULE"
        ):
            raise ValueError("inconsistent calibration")
        if {"qualified_count", "cohort_count"} & self.model_fields_set:
            SideCounts.model_validate(self.model_dump(include=set(SideCounts.model_fields)))
        return self


class Calibration(_WireModel):
    LONG: CalibrationSide
    SHORT: CalibrationSide


class Safety(_WireModel):
    paper_only: Literal[True]
    live_execution_enabled: Literal[False]


class PreviewSafety(Safety):
    semi_auto_confirmed: Literal[False]
    qty: Literal[1]


class Intraday(_WireModel):
    vote: Vote
    source_vote: Vote
    bar_state: Literal["CLOSED", "FORMING", "UNAVAILABLE"]
    bar_close_utc: SourceStamp | None
    source: SourceRef | None
    source_bar_close_utc: SourceStamp | None = None
    unavailable_reason: str | None

    @model_validator(mode="after")
    def _bar(self) -> Self:
        if self.unavailable_reason == "SOURCE_SLOT_NOT_ACCOUNTED" and self.source_vote is not None:
            raise ValueError("unaccounted vote")
        closed = self.bar_state == "CLOSED"
        if (self.bar_close_utc is not None) != closed or (self.source is not None) != closed:
            raise ValueError("invalid counted close")
        if closed:
            if self.vote != self.source_vote or self.unavailable_reason != (
                None if self.vote is not None else "SOURCE_VOTE_MISSING"
            ):
                raise ValueError("invalid closed vote")
        elif self.vote is not None or self.unavailable_reason not in (
            ("SOURCE_BAR_FORMING",)
            if self.bar_state == "FORMING"
            else (
                "SOURCE_BAR_CLOSE_NOT_PUBLISHED",
                "SOURCE_BAR_CLOSE_INVALID",
                "SOURCE_BAR_FINALITY_NOT_ATTESTED",
                "SOURCE_SLOT_NOT_ACCOUNTED",
            )
        ):
            raise ValueError("invalid unattested vote")
        if (self.source_bar_close_utc is not None) != (
            self.unavailable_reason == "SOURCE_BAR_FINALITY_NOT_ATTESTED"
        ):
            raise ValueError("invalid observed close")
        return self


class Daily(_WireModel):
    vote: Vote
    source_vote: Vote
    vote_basis: Literal["LAST_CLOSED_1M_VS_PRIOR_EXTENDED_SESSION_CLOSE"]
    prior_bar_state: Literal["CLOSED", "UNAVAILABLE"]
    prior_session_date: DateText | None
    prior_close_utc: SourceStamp | None
    current_bar_state: Literal["PENDING", "CLOSED", "UNAVAILABLE"]
    current_session_date: DateText | None
    source: SourceRef | None
    unavailable_reason: str | None

    @model_validator(mode="after")
    def _prior(self) -> Self:
        if self.unavailable_reason == "SOURCE_SLOT_NOT_ACCOUNTED" and (
            self.current_bar_state != "UNAVAILABLE"
            or self.prior_bar_state != "UNAVAILABLE"
            or self.source_vote is not None
        ):
            raise ValueError("invalid unaccounted daily slot")
        closed = self.prior_bar_state == "CLOSED"
        if any(
            (val is not None) != closed
            for val in (self.source, self.prior_session_date, self.prior_close_utc)
        ):
            raise ValueError("invalid prior session")
        if (self.current_session_date is None) != (self.current_bar_state == "UNAVAILABLE"):
            raise ValueError("invalid current session")
        if self.vote is not None:
            if self.unavailable_reason is not None or not closed:
                raise ValueError("invalid daily vote")
        else:
            allowed = (
                ("SOURCE_VOTE_MISSING", "SOURCE_PRIOR_CLOSE_FALLBACK_USED")
                if closed
                else ("SOURCE_PRIOR_SESSION_NOT_PUBLISHED", "SOURCE_BAR_CLOSE_INVALID")
            )
            if self.unavailable_reason not in (
                *allowed,
                "DEPENDS_ON_1M_UNAVAILABLE",
                "SOURCE_SLOT_NOT_ACCOUNTED",
            ):
                raise ValueError("invalid daily reason")
        return self


class Timeframes(_WireModel):
    minute: Intraday = Field(alias="1m")
    five: Intraday = Field(alias="5m")
    fifteen: Intraday = Field(alias="15m")
    hour: Intraday = Field(alias="1h")
    daily: Daily = Field(alias="1D")


class Trend(_WireModel):
    status: Literal["SUBSTANTIATED", "UNAVAILABLE"]
    mega_trend_tier: (
        Literal["UNANIMOUS_5_OF_5_MEGA_TREND", "STRONG_4_OF_5_MEGA_TREND", "MIXED_MTF"] | None
    )
    direction: Vote
    inventory_complete: bool = True
    substantiated_count: Annotated[int, Field(ge=0, le=5)] | None
    aligned_intervals_count: Annotated[int, Field(ge=0, le=5)] | None
    total_intervals: Literal[5]
    unavailable_reason: Literal["TIMEFRAME_EVIDENCE_INCOMPLETE"] | None


def project_inventory(inventory: Mapping[str, Any]) -> tuple[Timeframes, Trend]:
    """Project the shared finality result. Restricted raw timestamp diagnostics stay at source."""
    slots = inventory["slots"]
    frames = {}
    for label in ("1m", "5m", "15m", "1h", "1D"):
        slot = slots[label]
        projected = {
            "vote": slot["vote"],
            "source_vote": slot["source_vote"],
            "source": slot["source_ref"]
            if slot.get("prior_bar_state" if label == "1D" else "bar_state") == "CLOSED"
            else None,
            "unavailable_reason": slot["reason"],
        }
        if label == "1D":
            projected.update(
                {
                    field: slot[field]
                    for field in (
                        "prior_bar_state",
                        "prior_session_date",
                        "prior_close_utc",
                        "current_bar_state",
                        "current_session_date",
                    )
                }
            )
            projected["vote_basis"] = "LAST_CLOSED_1M_VS_PRIOR_EXTENDED_SESSION_CLOSE"
        else:
            projected.update(
                bar_state=slot["bar_state"],
                bar_close_utc=slot["bar_close_utc"],
                source_bar_close_utc=slot.get("source_bar_close_utc"),
            )
        if label in inventory["unaccounted_slots"]:
            projected.update(
                vote=None,
                source_vote=None,
                source=None,
                unavailable_reason="SOURCE_SLOT_NOT_ACCOUNTED",
            )
            if label == "1D":
                projected.update(
                    prior_bar_state="UNAVAILABLE",
                    current_bar_state="UNAVAILABLE",
                    prior_session_date=None,
                    current_session_date=None,
                    prior_close_utc=None,
                )
            else:
                projected.update(
                    bar_state="UNAVAILABLE", bar_close_utc=None, source_bar_close_utc=None
                )
        elif (
            label != "1D"
            and slot["bar_state"] == "CLOSED"
            and (
                slot.get("bar_complete") is not True
                or not slot["source_ref"]
                or not slot["bar_close_utc"]
            )
        ):
            raise ValueError("inconsistent finality of decided slot")
        frames[label] = projected
    complete = inventory["inventory_complete"]
    count = inventory["substantiated_count"]
    if (count is None) == complete:
        raise ValueError("decided count disagrees with inventory completeness")
    substantiated = count == 5
    tier = None
    if substantiated:
        if inventory["mega_trend_unanimous"]:
            tier = "UNANIMOUS_5_OF_5_MEGA_TREND"
        elif inventory["four_of_five_observed"]:
            tier = "STRONG_4_OF_5_MEGA_TREND"
        else:
            tier = "MIXED_MTF"
    return Timeframes.model_validate(frames), Trend.model_validate(
        dict(
            inventory_complete=complete,
            substantiated_count=count,
            status="SUBSTANTIATED" if substantiated else "UNAVAILABLE",
            mega_trend_tier=tier,
            direction=inventory["direction"] if substantiated else None,
            aligned_intervals_count=inventory["aligned_intervals_count"] if substantiated else None,
            total_intervals=inventory["total_intervals"],
            unavailable_reason=None if substantiated else "TIMEFRAME_EVIDENCE_INCOMPLETE",
        )
    )


class MetaRow(_WireModel):
    symbol: Symbol
    tv_symbol: (
        Annotated[str, Field(pattern=r"^[A-Z0-9_]+:[A-Z0-9][A-Z0-9.!_-]*$", max_length=40)] | None
    )
    grand_rank: Annotated[int, Field(gt=0)] | None
    disarmed: bool
    disarm_reasons: list[SourceRef]
    unavailable_reason: Reason | None
    source_extreme_mover_eligible: bool | None
    eligible: bool
    timeframes: Timeframes
    meta_trend: Trend

    @model_validator(mode="after")
    def _votes(self) -> Self:
        if (
            self.disarm_reasons
            and not self.disarmed
            or self.eligible
            and (
                self.disarmed
                or self.unavailable_reason
                or self.source_extreme_mover_eligible is not True
            )
        ):
            raise ValueError("invalid eligible row")
        t = self.timeframes
        if t.daily.unavailable_reason != "SOURCE_SLOT_NOT_ACCOUNTED" and (
            t.minute.vote is None
        ) != (t.daily.unavailable_reason == "DEPENDS_ON_1M_UNAVAILABLE"):
            raise ValueError("daily vote lacks its minute")
        votes = [
            slot.vote
            for slot in (t.minute, t.five, t.fifteen, t.hour, t.daily)
            if slot.vote is not None
        ]
        trend = self.meta_trend
        missing = any(
            frame.unavailable_reason == "SOURCE_SLOT_NOT_ACCOUNTED"
            for frame in (t.minute, t.five, t.fifteen, t.hour, t.daily)
        )
        if missing == trend.inventory_complete:
            raise ValueError("inventory completeness disagrees with slots")
        if trend.substantiated_count != (len(votes) if trend.inventory_complete else None):
            raise ValueError("vote count mismatch")
        if not trend.inventory_complete or len(votes) < 5:
            if (
                trend.status,
                trend.mega_trend_tier,
                trend.direction,
                trend.aligned_intervals_count,
                trend.unavailable_reason,
            ) != ("UNAVAILABLE", None, None, None, "TIMEFRAME_EVIDENCE_INCOMPLETE"):
                raise ValueError("incomplete votes claim a trend")
        else:
            aligned = max(votes.count(1), votes.count(-1))
            tier = {5: "UNANIMOUS_5_OF_5_MEGA_TREND", 4: "STRONG_4_OF_5_MEGA_TREND"}.get(
                aligned, "MIXED_MTF"
            )
            direction = (1 if votes.count(1) == aligned else -1) if aligned >= 4 else 0
            if (
                trend.status,
                trend.mega_trend_tier,
                trend.direction,
                trend.aligned_intervals_count,
                trend.unavailable_reason,
            ) != ("SUBSTANTIATED", tier, direction, aligned, None):
                raise ValueError("trend disagrees with votes")
        return self


def _check_source_time(
    source: ManifestSource, pub: _ManifestTime
) -> tuple[datetime, datetime | None]:
    publication = _utc_instant(pub.published_at_utc)
    scan = _utc_instant(source.scan_generated_at_utc) if source.scan_generated_at_utc else None
    age = (publication - scan).total_seconds() if scan and scan <= publication else None
    if age != source.source_age_secs:
        raise ValueError("source age does not equal publication minus scan")
    if source.ranking_status == "CURRENT":
        mismatch = source.scan_code_digest != pub.publisher_code_digest
        if mismatch != (source.unavailable_reason == "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"):
            raise ValueError("publisher digest reason disagrees with release")
    return publication, scan


def _check_bar_times(row: MetaRow, publication: datetime, scan: datetime | None) -> None:
    cutoff = min(publication, scan) if scan else publication
    frames = row.timeframes
    for slot, seconds in (
        (frames.minute, 60),
        (frames.five, 300),
        (frames.fifteen, 900),
        (frames.hour, 3600),
    ):
        for raw in (slot.bar_close_utc, slot.source_bar_close_utc):
            if raw is not None:
                instant = _utc_instant(raw)
                if instant > cutoff or (instant - datetime(1970, 1, 1, tzinfo=UTC)) % timedelta(
                    seconds=seconds
                ):
                    raise ValueError(
                        "bar close exceeds scan or publication instant or is off its grid"
                    )
    day = frames.daily
    if day.prior_close_utc is not None:
        instant = _utc_instant(day.prior_close_utc)
        local = instant.astimezone(ZoneInfo("America/New_York"))
        session = us_equity_session_bounds_et(local.date())
        if (
            instant > cutoff
            or day.prior_session_date != local.date().isoformat()
            or session is None
            or not session.pre_open < local <= session.post_close
        ):
            raise ValueError("prior daily close outside its extended session")
    if day.current_session_date is not None:
        current = date.fromisoformat(day.current_session_date)
        session = us_equity_session_bounds_et(current)
        if session is None or (
            day.prior_session_date is not None
            and day.prior_session_date >= day.current_session_date
        ):
            raise ValueError("invalid daily session order")
        local = publication.astimezone(ZoneInfo("America/New_York"))
        expected_date = local.date()
        if current_et_session(local) == "OVERNIGHT" and local.hour >= 20:
            expected_date += timedelta(days=1)
        expected_state = "PENDING" if local < session.post_close else "CLOSED"
        if expected_date != current or day.current_bar_state != expected_state:
            raise ValueError("daily current session disagrees with publication instant")


class MetaManifest(_WireModel):
    schema_version: Literal["tier0.live-meta-trend.v1"]
    publication: ManifestPublication
    source_scan: ManifestSource
    calibration: Calibration
    safety: Safety
    counts: MetaCounts
    rows: list[MetaRow]

    @model_validator(mode="after")
    def _rows(self) -> Self:
        published, scan = _check_source_time(self.source_scan, self.publication)
        for row in self.rows:
            _check_bar_times(row, published, scan)
        if any(r.unavailable_reason != self.source_scan.unavailable_reason for r in self.rows):
            raise ValueError("row and source reason mismatch")
        expected = MetaCounts(
            rows=len(self.rows),
            eligible=sum(r.eligible for r in self.rows),
            disarmed=sum(r.disarmed for r in self.rows),
            eligible_disarmed=0,
            unavailable=sum(r.unavailable_reason is not None for r in self.rows),
        )
        if self.counts != expected or len(set(r.symbol for r in self.rows)) != len(self.rows):
            raise ValueError("invalid row inventory")
        return self


def _preview_order(wire: TvAlertV1) -> TvAlertV1:
    if wire.session != "RTH" and (wire.order_type != "STOP_LIMIT" or wire.limit_collar_bps <= 0):
        raise ValueError("invalid off-hours order type")
    return wire


PreviewWire = Annotated[TvAlertV1, AfterValidator(_preview_order)]


_STAGED_WIRE_METADATA = frozenset(
    {
        "broker_entry_order",
        "broker_protective_order",
        "market_data_source_policy",
        "protective_order_mechanism",
    }
)
_WIRE_SCHEMA_DIGEST = "f78dcb144641f3b4eedba5b2cbb7fda6524d34b5aa134923829121a91cbbe5ce"


@cache
def _wire_properties() -> dict[str, Any]:
    raw = Path(__file__).with_name("schema_v1.json").read_bytes()
    if _sha(raw) != _WIRE_SCHEMA_DIGEST:
        raise ValueError("nested wire schema digest mismatch")
    return _read_object(raw)["properties"]


def _reject_wire_annotations(value: object) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {
                "annotation",
                "annotations",
                "event_id",
                "published_at_utc",
                "published_at_et",
                "companion_published_at_utc",
                "publication",
            }:
                raise ValueError("governance annotation inside wire metadata")
            _reject_wire_annotations(child)
    elif isinstance(value, list):
        for child in value:
            _reject_wire_annotations(child)


def _check_wire_mapping(value: Any) -> Any:
    # Legacy model coercions and optional nulls do not widen the frozen wire types.
    if not isinstance(value, dict):
        raise ValueError("expected a wire object")
    properties = _wire_properties()
    types = {
        "number": (int, float),
        "integer": (int,),
        "boolean": (bool,),
        "string": (str,),
        "object": (dict,),
    }
    for key, item in value.items():
        if key not in properties:
            raise ValueError("unknown wire property")
        rule = properties[key]
        if (
            ("const" in rule and type(item) is not type(rule["const"]))
            or ("type" in rule and type(item) not in types[rule["type"]])
            or (isinstance(item, float) and not math.isfinite(item))
        ):
            raise ValueError("invalid wire property type")
        if isinstance(item, dict):
            _reject_wire_annotations(item)
    return value


def _project_staged_wire(staged: dict[str, Any]) -> dict[str, Any]:
    # Validate staged alert_id, the value shape of each of the four extras, and unknown keys first.
    TvAlertV1.model_validate(staged)
    return {key: value for key, value in staged.items() if key not in _STAGED_WIRE_METADATA}


class Preview(_WireModel):
    event_id: Digest
    event_disposition: Literal["DIAGNOSTIC", "ENTRY"]
    alert_type: AlertType
    symbol: Symbol
    side: Literal["BUY", "SELL"]
    bar_timeframe: Literal["1m"]
    bar_close_utc: SourceStamp
    bar_close_utc_ms: Annotated[int, Field(ge=0, multiple_of=60_000)]
    payload: PreviewWire

    @field_validator("payload", mode="before")
    @classmethod
    def _declared_wire(cls, value: Any, info: ValidationInfo) -> Any:
        wire = _check_wire_mapping(value)
        # TvAlertV1 normalizes symbols, while publication seals the original mapping.
        if wire.get("symbol") != info.data.get("symbol"):
            raise ValueError("wire symbol differs from canonical event symbol")
        return wire

    @model_validator(mode="after")
    def _wire(self) -> Self:
        expected = _gate_functions().compute_tv_alert_event_id(
            alert_type=self.alert_type,
            symbol=self.symbol,
            side=self.side,
            bar_timeframe=self.bar_timeframe,
            bar_close_utc_ms=self.bar_close_utc_ms,
            event_disposition=self.event_disposition,
        )
        if expected != self.event_id:
            raise ValueError("event ID does not recompute")
        wire = self.payload
        close = _utc_instant(self.bar_close_utc) - datetime(1970, 1, 1, tzinfo=UTC)
        if (wire.side, wire.symbol, wire.ts_utc_ms, wire.calibrated_category) != (
            self.side,
            self.symbol,
            self.bar_close_utc_ms,
            self.alert_type,
        ) or close != timedelta(milliseconds=self.bar_close_utc_ms):
            raise ValueError("nested alert identity mismatch")
        return self


class AlertCounts(_WireModel):
    alerts: Count
    by_alert_type: dict[AlertType, Count]
    suppressed_disarmed: Count
    suppressed_unavailable: Count
    suppressed_uncalibrated: Count
    suppressed_payload_changed: Count


def ranked_preview(
    candidate: Mapping[str, Any],
    row: MetaRow,
    *,
    alert_type: str,
    disposition: Literal["ENTRY", "DIAGNOSTIC"],
    session: str,
    venue: str,
    profile: str,
    macro: int,
    compute_event_id: Callable[..., str],
) -> dict[str, Any] | None:
    """Bind the unchanged ranked-row wire producer to the verified event and minute close."""
    minute = row.timeframes.minute
    if (
        not row.eligible
        or row.disarmed
        or row.unavailable_reason
        or minute.bar_state != "CLOSED"
        or not minute.bar_close_utc
        or candidate.get("symbol") != row.symbol
        or candidate.get("side") not in ("BUY", "SELL")
        or (venue, profile)
        not in {
            ("IBKR", "IBKR_PAPER_4002"),
            ("ALPACA", "ALPACA_PAPER_1000"),
            ("ALPACA", "ALPACA_PAPER_200"),
        }
    ):
        return None
    close = _utc_instant(minute.bar_close_utc)
    if close.second or close.microsecond or current_et_session(close) != session:
        return None
    rev = candidate.get("reversal_convergence")
    volume = candidate.get("volume_breakpoint")
    supported = {
        "EARLY_EXTREME_VOL_BREAKPOINT": isinstance(volume, Mapping)
        and volume.get("extreme_early_vol_breakpoint") is True,
        "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE": isinstance(rev, Mapping)
        and rev.get("reversal_stage") == "AT_DECISIVE_REVERSAL",
        "APPROACHING_REVERSAL_EARLY_WARN": isinstance(rev, Mapping)
        and rev.get("reversal_stage") == "APPROACHING_REVERSAL_POINT",
        "MEGA_TREND_MTF_UNANIMOUS": row.meta_trend.mega_trend_tier == "UNANIMOUS_5_OF_5_MEGA_TREND"
        and row.meta_trend.direction == (1 if candidate["side"] == "BUY" else -1),
    }
    if not supported.get(alert_type):
        return None
    built = _build_grand_rank_candidate_alert(
        candidate,
        active_sess=session,
        vu=venue,
        vp=profile,
        macro_int=macro,
        ts_utc=close,
        exchange_map=None,
        force_alert_type=alert_type,
    )
    wire = _project_staged_wire(built["payload"])
    if built["alert_type"] != alert_type or (
        built["payload"].get("venue"),
        built["payload"].get("venue_profile"),
    ) != (venue, profile):
        return None
    identity = dict(
        alert_type=alert_type,
        symbol=row.symbol,
        side=candidate["side"],
        bar_timeframe="1m",
        bar_close_utc_ms=(close - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(milliseconds=1),
        event_disposition=disposition,
    )
    result = {
        **identity,
        "event_id": compute_event_id(**identity),
        "bar_close_utc": minute.bar_close_utc,
        "payload": wire,
    }
    Preview.model_validate(result)
    return result


class AlertManifest(_WireModel):
    schema_version: Literal["tier0.tv-alert-publication.v1"]
    publication: AlertPublication
    source_scan: ManifestSource
    calibration: Calibration
    safety: PreviewSafety
    evidence_class: Literal["SCHEMA_VALID_PREVIEW"]
    counts: AlertCounts
    alerts: list[Preview]

    @model_validator(mode="after")
    def _alerts(self) -> Self:
        published, scan = _check_source_time(self.source_scan, self.publication)
        if _utc_instant(self.publication.companion_meta_trend_published_at_utc) > published:
            raise ValueError("companion instant follows alert publication")
        if self.source_scan.unavailable_reason and self.alerts:
            raise ValueError("unavailable source published alerts")
        if (
            len({a.event_id for a in self.alerts}) != len(self.alerts)
            or self.counts.alerts != len(self.alerts)
            or self.counts.by_alert_type != Counter(a.alert_type for a in self.alerts)
        ):
            raise ValueError("alert inventory mismatch")
        for a in self.alerts:
            if scan is None or _utc_instant(a.bar_close_utc) > min(scan, published):
                raise ValueError("alert close exceeds scan or publication instant")
            side = self.calibration.LONG if a.side == "BUY" else self.calibration.SHORT
            if a.event_disposition == "ENTRY" and side.status != "QUALIFIED":
                raise ValueError("uncalibrated entry")
        return self


def _check_document_receipt(
    document: MetaManifest | AlertManifest | DisplayPayload,
    receipt: PublicationReceipt,
) -> None:
    if (document.publication.published_at_utc, document.publication.publisher_code_digest) != (
        receipt.published_at_utc,
        receipt.publisher_code_digest,
    ):
        raise ValueError("publication and receipt have different release digests")
    if isinstance(document, DisplayPayload):
        if receipt.watchlist != _watch_counts(document):
            raise ValueError("display receipt count mismatch")
        identity = document.source_scan
        if (
            identity.scan_generated_at_utc,
            identity.scan_code_digest,
            identity.unavailable_reason,
        ) != (
            receipt.source_scan.scan_generated_at_utc,
            receipt.source_scan.scan_code_digest,
            receipt.unavailable_reason,
        ):
            raise ValueError("display receipt names another scan")
        return
    source = document.source_scan
    if (
        source.model_dump(include=set(ReceiptSource.model_fields)),
        source.ranking_status,
        source.unavailable_reason,
        source.source_age_secs,
    ) != (
        receipt.source_scan.model_dump(),
        receipt.ranking_status,
        receipt.unavailable_reason,
        receipt.source_age_secs,
    ):
        raise ValueError("manifest receipt names another source")
    sides = {
        side: getattr(document.calibration, side).model_dump(include=set(SideCounts.model_fields))
        for side in ("LONG", "SHORT")
    }
    if sides != receipt.calibration.model_dump():
        raise ValueError("manifest receipt calibration mismatch")
    if isinstance(document, MetaManifest):
        if document.counts != receipt.meta_trend_counts:
            raise ValueError("manifest receipt row counts mismatch")
    elif (
        document.publication.companion_meta_trend_published_at_utc
        != receipt.companion_published_at_utc
        or receipt.alert_counts is None
        or receipt.alert_counts.model_dump()
        != document.counts.model_dump(exclude={"by_alert_type"})
    ):
        raise ValueError("alert receipt companion or counts mismatch")


def _watch_counts(display: DisplayPayload) -> WatchCounts:
    return WatchCounts(
        section_line_counts=[len(row.members) for row in display.sections],
        **display.counts.model_dump(exclude={"members_total", "projected_total"}),
    )


def verify_display_bytes(
    watchlist: bytes, payload: bytes, watch_receipt: bytes, payload_receipt: bytes
) -> DisplayPayload:
    """Verify four retained byte strings. The reader must separately prove age at completed read."""
    verify_schema_pins(Path(__file__).parent)
    parsed = DisplayPayload.model_validate(_read_object(payload))
    receipts = [_pinned_receipt(_read_object(data)) for data in (watch_receipt, payload_receipt)]
    for receipt, name, content in zip(
        receipts, (WATCH_FILE, PAYLOAD_FILE), (watchlist, payload), strict=True
    ):
        if (receipt.output, receipt.document_sha256, receipt.byte_length) != (
            name,
            _sha(content),
            len(content),
        ):
            raise ValueError("display output receipt mismatch")
    watch, sync = receipts
    per_file = {
        "output",
        "byte_length",
        "document_sha256",
        "readback_sha256",
        "confirmed_at_utc",
        "confirmed_by",
        "output_schema_version",
        "output_schema_sha256",
    }
    if watch.model_dump(exclude=per_file) != sync.model_dump(exclude=per_file):
        raise ValueError("mixed publication receipts")
    if (
        watch.published_at_utc,
        watch.publisher_code_digest,
        watch.unavailable_reason,
        watch.source_scan.scan_generated_at_utc,
        watch.source_scan.scan_code_digest,
        watch.document_sha256,
        watch.byte_length,
    ) != (
        parsed.publication.published_at_utc,
        parsed.publication.publisher_code_digest,
        parsed.source_scan.unavailable_reason,
        parsed.source_scan.scan_generated_at_utc,
        parsed.source_scan.scan_code_digest,
        parsed.watchlist_file.sha256,
        parsed.watchlist_file.byte_length,
    ):
        raise ValueError("display receipt refers to different generation")
    if watch.watchlist != _watch_counts(parsed):
        raise ValueError("display receipt count mismatch")
    return parsed


def _read_regular_bytes_nofollow(path: Path, *, dir_fd: int | None = None) -> bytes:
    """Open and read a regular file without following symlinks or Windows reparse points."""
    if dir_fd is None and not hasattr(os, "O_NOFOLLOW"):
        try:
            lst = os.lstat(os.fspath(path))
        except OSError as exc:
            raise ValueError(f"missing or inaccessible artifact: {path.name}") from exc
        if not stat.S_ISREG(lst.st_mode) or (
            getattr(lst, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ValueError(f"symlink or reparse artifact refused: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    target = path.name if dir_fd is not None else os.fspath(path)
    try:
        fd = os.open(target, flags, dir_fd=dir_fd)
    except OSError as exc:
        raise ValueError(f"missing or symlinked artifact: {path.name}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"non-regular artifact: {path.name}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def verify_alert_bytes(
    alert_bytes: bytes,
    receipt_bytes: bytes,
    *,
    expected_companion_published_at_utc: str | None = None,
    expected_publisher_code_digest: str | None = None,
) -> tuple[AlertManifest, PublicationReceipt]:
    """Fail-closed validation of live_tv_alert_manifest.json bytes against its pinned receipt."""
    verify_schema_pins(Path(__file__).parent)
    raw_doc = _read_object(alert_bytes)
    safety = raw_doc.get("safety")
    if (
        not isinstance(safety, Mapping)
        or safety.get("paper_only") is not True
        or safety.get("live_execution_enabled") is not False
        or safety.get("semi_auto_confirmed") is not False
        or type(safety.get("qty")) is not int
        or safety.get("qty") != 1
    ):
        raise ValueError("alert manifest failed fail-closed safety invariants")
    document = AlertManifest.model_validate(raw_doc)
    receipt = _pinned_receipt(_read_object(receipt_bytes))
    digest = _sha(alert_bytes)
    if (
        receipt.output,
        receipt.document_sha256,
        receipt.readback_sha256,
        receipt.byte_length,
    ) != (ALERT_FILE, digest, digest, len(alert_bytes)):
        raise ValueError("alert output receipt mismatch")
    _check_document_receipt(document, receipt)
    if expected_companion_published_at_utc is not None and (
        document.publication.companion_meta_trend_published_at_utc
        != expected_companion_published_at_utc
        or receipt.companion_published_at_utc != expected_companion_published_at_utc
    ):
        raise ValueError("alert manifest companion published_at_utc does not match committed tick")
    if (
        expected_publisher_code_digest is not None
        and document.publication.publisher_code_digest != expected_publisher_code_digest
    ):
        raise ValueError("alert manifest publisher_code_digest does not match committed tick")
    return document, receipt


def verify_display_dir(
    out_dir: Path,
    *,
    reader_clock: Mapping[str, Any] | None = None,
    enforce_freshness: bool = True,
    require_available: bool = False,
) -> tuple[DisplayPayload, Path]:
    """Validate all four retained display files, receipts, and two-stage freshness fail-closed."""
    if not out_dir.exists() or out_dir.is_symlink() or not out_dir.is_dir():
        raise ValueError("expected existing non-symlink publisher out directory")
    resolved_dir = out_dir.resolve()
    if "tv_sota_pack" in resolved_dir.parts:
        raise ValueError("publisher out directory must be disjoint from tv_sota_pack")
    names = (
        WATCH_FILE,
        PAYLOAD_FILE,
        WATCH_FILE + ".receipt.json",
        PAYLOAD_FILE + ".receipt.json",
    )
    dir_flags = getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    if os.name == "posix" and dir_flags:
        dir_fd = os.open(os.fspath(out_dir), os.O_RDONLY | dir_flags)
        try:
            st_dir = os.fstat(dir_fd)
            if not stat.S_ISDIR(st_dir.st_mode):
                raise ValueError("expected existing non-symlink publisher out directory")
            blobs = tuple(_read_regular_bytes_nofollow(out_dir / n, dir_fd=dir_fd) for n in names)
        finally:
            os.close(dir_fd)
    else:
        blobs = tuple(_read_regular_bytes_nofollow(out_dir / n) for n in names)

    parsed = verify_display_bytes(*blobs)
    watch_receipt = _pinned_receipt(_read_object(blobs[2]))
    if require_available and (
        parsed.source_scan.unavailable_reason is not None
        or watch_receipt.unavailable_reason is not None
    ):
        reason = parsed.source_scan.unavailable_reason or watch_receipt.unavailable_reason
        raise ValueError(f"display generation unavailable: {reason}")
    if enforce_freshness:
        gates = _gate_functions()
        eff_reader = (
            dict(reader_clock)
            if isinstance(reader_clock, Mapping)
            else gates.capture_observer_clock_evidence(read_host_clock=True)
        )
        fresh = gates.evaluate_two_stage_freshness(
            source_clock=(
                watch_receipt.producer_clock.model_dump()
                if watch_receipt.producer_clock is not None
                else None
            ),
            publication_clock=watch_receipt.publisher_clock.model_dump(),
            reader_clock=eff_reader,
        )
        pub_stage = fresh.get("publication_freshness") or {}
        if pub_stage.get("verdict") != "AVAILABLE":
            raise ValueError(f"display publication freshness failed ({pub_stage.get('verdict')})")
        if require_available and fresh.get("both_available") is not True:
            src_stage = fresh.get("source_freshness") or {}
            raise ValueError(
                f"display two-stage freshness failed (source={src_stage.get('verdict')}, "
                f"publication={pub_stage.get('verdict')})"
            )
    return parsed, out_dir / WATCH_FILE


@dataclass(frozen=True)
class Evaluation:
    """Projection of one evaluation of the shared gate at its observer's single reading."""

    source: ManifestSource
    calibration: Calibration
    publisher_clock: PublisherClock
    publisher_clock_bracket: ClockBracket
    acquisition_evidence: Acquisition | None
    publisher_digest: str
    producer_clock: dict[str, Any] | None
    freshness: dict[str, Any] | None
    rows: list[MetaRow]
    disarmed: frozenset[str]
    darkpool_symbols: Sequence[str]
    previews: Sequence[Mapping[str, Any]]
    authorized_entries: frozenset[str]
    entries_order: tuple[str, ...] = ()
    darkpool_excluded: int = 0
    candidate_provider_bound: bool = False
    diagnostic_fixture_enabled: bool = False
    unanimous_entry_sides: frozenset[tuple[str, str]] = frozenset()
    source_offset_evidence: Mapping[str, Any] | None = None

    @property
    def instant(self) -> datetime:
        return _utc_instant(self.publisher_clock.wall_utc)

    def publication(self, output: str) -> dict[str, Any]:
        return {
            "output": output,
            "published_at_utc": self.instant.isoformat(timespec="microseconds"),
            "published_at_et": self.instant.astimezone(ZoneInfo("America/New_York")).isoformat(
                timespec="microseconds"
            ),
            "max_age_secs": 60,
            "publisher_code_digest": self.publisher_digest,
        }

    def row_counts(self) -> dict[str, int]:
        return {
            "rows": len(self.rows),
            "eligible": sum(r.eligible for r in self.rows),
            "disarmed": sum(r.disarmed for r in self.rows),
            "eligible_disarmed": sum(r.eligible and r.disarmed for r in self.rows),
            "unavailable": sum(r.unavailable_reason is not None for r in self.rows),
        }

    def proof(
        self,
        output: str,
        companion: str | None,
        watchlist: WatchCounts | None,
        *,
        meta_counts: dict[str, int] | None = None,
        alert_counts: dict[str, int] | None = None,
        candidate_source: str | None = None,
    ) -> dict[str, Any]:
        version, schema = OUTPUT_SCHEMAS[output]
        meta_counts = self.row_counts() if meta_counts is None else meta_counts
        rows = (
            meta_counts["rows"]
            if output == META_FILE
            else alert_counts["alerts"]
            if alert_counts
            else sum(watchlist.section_line_counts[2:4])
            if watchlist
            else 0
        )
        return {
            "output": output,
            "published_at_utc": self.instant.isoformat(timespec="microseconds"),
            "companion_published_at_utc": companion,
            "source_scan": self.source.model_dump(include=set(ReceiptSource.model_fields)),
            "publisher_code_digest": self.publisher_digest,
            "ranking_status": self.source.ranking_status,
            "unavailable_reason": self.source.unavailable_reason,
            "source_age_secs": self.source.source_age_secs,
            "max_source_age_secs": 180,
            "max_age_secs": 60,
            "source_freshness": self.freshness,
            "producer_clock": self.producer_clock,
            "publisher_clock": self.publisher_clock.model_dump(),
            "calibration": {
                side: getattr(self.calibration, side).model_dump(
                    include=set(SideCounts.model_fields)
                )
                for side in ("LONG", "SHORT")
            },
            "output_schema_version": version,
            "output_schema_sha256": SCHEMA_PINS[schema] if schema else None,
            "counts": {
                "rows_total": rows,
                "eligible_total": meta_counts["eligible"] if output == META_FILE else rows,
                "eligible_disarmed": 0,
            },
            "meta_trend_counts": meta_counts,
            "alert_counts": alert_counts,
            "alert_candidate_source": candidate_source,
            "bar_close_to_publication": "UNAVAILABLE",
            "publisher_clock_bracket": self.publisher_clock_bracket.model_dump(),
            "acquisition_evidence": self.acquisition_evidence.model_dump()
            if self.acquisition_evidence
            else None,
            "watchlist": watchlist.model_dump() if watchlist else None,
        }


def _receipt_context(proof: Mapping[str, Any], content: bytes) -> dict[str, Any]:
    return {
        **proof,
        "schema_version": "tier0.tv-publication-receipt.v1",
        "document_sha256": _sha(content),
        "byte_length": len(content),
    }


def _store_visible(
    db: duckdb.DuckDBPyConnection,
    out: Path,
    proof: dict[str, Any],
    document: dict[str, Any],
    *,
    deadline_ns: int | None = None,
    text: bytes | None = None,
    display: DisplayPayload | None = None,
    timeline: _Timeline | None = None,
    first_digests: Mapping[str, str | None] | None = None,
    source_offset_evidence: Mapping[str, Any] | None = None,
) -> None:
    output = proof["output"]
    content = text if text is not None else _json_bytes(document)
    context = _receipt_context(proof, content)
    # Validate every deterministic receipt field before the ledger can acquire the row.
    # Actual confirmation time and digest come from a separate, subsequent read of visible bytes.
    proposed = _pinned_receipt(
        {
            **context,
            "confirmed_by": "SAME_TICK",
            "confirmed_at_utc": proof["published_at_utc"],
            "readback_sha256": context["document_sha256"],
        }
    )
    proposed.verify_source_evidence(source_offset_evidence)
    if output == WATCH_FILE:
        if (
            display is None
            or text is None
            or (display.watchlist_file.sha256, display.watchlist_file.byte_length)
            != (context["document_sha256"], len(content))
        ):
            raise ValueError("six-section text differs from its display companion")
        _check_document_receipt(display, proposed)
    else:
        model = {META_FILE: MetaManifest, ALERT_FILE: AlertManifest, PAYLOAD_FILE: DisplayPayload}[
            output
        ]
        _check_document_receipt(model.model_validate(document), proposed)
    path = out / output
    if path.is_symlink() or (out / (output + ".receipt.json")).is_symlink():
        raise ValueError("invalid output path")
    _commit_output(db, proof, content, document, first_digests=first_digests)
    if (
        output not in (WATCH_FILE, PAYLOAD_FILE)
        or not path.exists()
        or path.read_bytes() != content
    ):
        _replace_bytes(path, content, deadline_ns=deadline_ns)
    row = db.execute(
        "SELECT receipt_context FROM tv_publications WHERE output=? AND published_at_utc_text=?",
        [output, proof["published_at_utc"]],
    ).fetchone()
    if row is None:
        raise ValueError("publication commit missing")
    try:
        _confirm(db, out, json.loads(row[0]), mode="SAME_TICK", timeline=timeline)
    except (OSError, duckdb.Error) as exc:
        raise PublicationFailure("no-same-tick-receipt") from exc


def _alert_document(
    db: duckdb.DuckDBPyConnection,
    evaluation: Evaluation,
    meta: Evaluation,
    companion: str,
    *,
    first_digests: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    event_ids = [preview["event_id"] for preview in evaluation.previews]
    if first_digests is None:
        first_digests = _first_digests(db, event_ids)
    elif set(first_digests) != set(event_ids) or len(first_digests) != len(event_ids):
        raise PublicationFailure("evaluation")
    counts = dict(
        suppressed_disarmed=0,
        suppressed_unavailable=0,
        suppressed_uncalibrated=0,
        suppressed_payload_changed=0,
    )
    rows = {r.symbol: r for r in evaluation.rows}
    companion_rows = {r.symbol: r for r in meta.rows}
    selected: list[dict[str, Any]] = []
    for raw in evaluation.previews:
        candidate = Preview.model_validate(raw)
        row = rows.get(candidate.symbol)
        reference = companion_rows.get(candidate.symbol)
        side = "LONG" if candidate.side == "BUY" else "SHORT"
        if (
            (
                candidate.event_disposition == "DIAGNOSTIC"
                and not (evaluation.diagnostic_fixture_enabled and meta.diagnostic_fixture_enabled)
            )
            or evaluation.source.unavailable_reason
            or meta.source.unavailable_reason
            or row is None
            or reference is None
            or reference.unavailable_reason
            or row.unavailable_reason
            or row.timeframes.minute.bar_state != "CLOSED"
            or reference.timeframes.minute.bar_state != "CLOSED"
            or row.timeframes.minute.bar_close_utc is None
            or reference.timeframes.minute.bar_close_utc is None
            or _utc_instant(row.timeframes.minute.bar_close_utc)
            != _utc_instant(candidate.bar_close_utc)
            or _utc_instant(reference.timeframes.minute.bar_close_utc)
            != _utc_instant(candidate.bar_close_utc)
        ):
            counts["suppressed_unavailable"] += 1
        elif (
            row.disarmed
            or reference.disarmed
            or row.symbol in evaluation.disarmed
            or row.symbol in meta.disarmed
        ):
            counts["suppressed_disarmed"] += 1
        elif (
            not row.eligible
            or not reference.eligible
            or candidate.payload.session != evaluation.source.active_session
            or (
                candidate.alert_type == "MEGA_TREND_MTF_UNANIMOUS"
                and (
                    row.meta_trend.mega_trend_tier != "UNANIMOUS_5_OF_5_MEGA_TREND"
                    or row.meta_trend.direction != (1 if side == "LONG" else -1)
                )
            )
        ):
            counts["suppressed_unavailable"] += 1
        elif candidate.event_disposition == "ENTRY" and (
            not evaluation.acquisition_evidence
            or not evaluation.acquisition_evidence.entitled_source_present
            or not meta.acquisition_evidence
            or not meta.acquisition_evidence.entitled_source_present
            or (
                candidate.alert_type == "MEGA_TREND_MTF_UNANIMOUS"
                and (
                    (candidate.symbol, side) not in evaluation.unanimous_entry_sides
                    or (candidate.symbol, side) not in meta.unanimous_entry_sides
                )
            )
            or candidate.event_id not in evaluation.authorized_entries
            or candidate.event_id not in meta.authorized_entries
            or getattr(meta.calibration, side).status != "QUALIFIED"
            or getattr(evaluation.calibration, side).status != "QUALIFIED"
        ):
            counts["suppressed_uncalibrated"] += 1
        elif first_digests[candidate.event_id] not in (None, _sha(_json_bytes(raw["payload"]))):
            counts["suppressed_payload_changed"] += 1
        else:
            selected.append(dict(raw))
    doc = {
        "schema_version": "tier0.tv-alert-publication.v1",
        "publication": {
            **evaluation.publication(ALERT_FILE),
            "companion_meta_trend_published_at_utc": companion,
        },
        "calibration": evaluation.calibration.model_dump(),
        "source_scan": evaluation.source.model_dump(),
        "safety": {
            "paper_only": True,
            "live_execution_enabled": False,
            "semi_auto_confirmed": False,
            "qty": 1,
        },
        "evidence_class": "SCHEMA_VALID_PREVIEW",
        "counts": {
            **counts,
            "alerts": len(selected),
            "by_alert_type": dict(Counter(a["alert_type"] for a in selected)),
        },
        "alerts": selected,
    }
    AlertManifest.model_validate(doc)
    return doc


@dataclass
class _Attempt:
    code_digest: str = "-"
    meta_instant: str = "-"


def _meta_document(meta: Evaluation) -> dict[str, Any]:
    doc = {
        "schema_version": "tier0.live-meta-trend.v1",
        "publication": meta.publication(META_FILE),
        "source_scan": meta.source.model_dump(),
        "calibration": meta.calibration.model_dump(),
        "safety": {"paper_only": True, "live_execution_enabled": False},
        "counts": meta.row_counts(),
        "rows": [r.model_dump(by_alias=True) for r in meta.rows],
    }
    MetaManifest.model_validate(doc)
    return doc


def _write_alerts(
    db: duckdb.DuckDBPyConnection,
    out: Path,
    evaluate: Callable[[], Evaluation],
    meta: Evaluation,
    stamp: str,
    timeline: _Timeline,
    first_digests: Mapping[str, str | None] | None,
) -> None:
    deadline = monotonic_ns() + 2_000_000_000
    alerts = evaluate()
    timeline.mark(alerts.instant)
    if meta.calibration != alerts.calibration:
        raise PublicationFailure("evaluation")
    if (meta.publisher_digest, meta.source.model_dump(include=set(ReceiptSource.model_fields))) != (
        alerts.publisher_digest,
        alerts.source.model_dump(include=set(ReceiptSource.model_fields)),
    ):
        raise ValueError("source generation changed during tick")
    effective_first_digests = (
        first_digests
        if first_digests is not None
        else _first_digests(db, [preview["event_id"] for preview in alerts.previews])
    )
    alert_doc = _alert_document(db, alerts, meta, stamp, first_digests=effective_first_digests)
    _store_visible(
        db,
        out,
        alerts.proof(
            ALERT_FILE,
            stamp,
            None,
            meta_counts=meta.row_counts(),
            alert_counts={k: v for k, v in alert_doc["counts"].items() if k != "by_alert_type"},
            candidate_source="BOUND"
            if alerts.candidate_provider_bound or alerts.previews
            else "NOT_BOUND",
        ),
        alert_doc,
        source_offset_evidence=alerts.source_offset_evidence,
        first_digests=effective_first_digests,
        deadline_ns=deadline,
        timeline=timeline,
    )


def _write_tick(
    db: duckdb.DuckDBPyConnection,
    out: Path,
    evaluate: Callable[[], Evaluation],
    *,
    attempt: _Attempt | None = None,
    timeline: _Timeline | None = None,
    skipped: set[str] | None = None,
    prepared_event_ids: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Commit, replace, and confirm the four outputs; a failed stage blocks all following stages."""
    timeline = timeline or _Timeline()
    skipped = skipped or set()

    def require_output(output: str) -> None:
        if output in skipped:
            raise PublicationFailure("no-same-tick-receipt")

    require_output(META_FILE)
    first_digests = (
        _first_digests(db, prepared_event_ids) if prepared_event_ids is not None else None
    )
    deadline = monotonic_ns() + 2_000_000_000
    meta = evaluate()
    timeline.mark(meta.instant)
    pub = meta.publication(META_FILE)
    stamp = pub["published_at_utc"]
    if attempt is not None:
        attempt.meta_instant = stamp
    rows = [r.model_dump(by_alias=True) for r in meta.rows]
    doc = _meta_document(meta)
    _store_visible(
        db,
        out,
        meta.proof(META_FILE, None, None),
        doc,
        deadline_ns=deadline,
        timeline=timeline,
        source_offset_evidence=meta.source_offset_evidence,
    )

    if ALERT_FILE not in skipped:
        _write_alerts(db, out, evaluate, meta, stamp, timeline, first_digests)

    order = {symbol: index for index, symbol in enumerate(meta.entries_order)}
    projected = build_sections(
        sorted(rows, key=lambda row: order.get(row["symbol"], len(order))),
        meta.darkpool_symbols,
        disarmed=meta.disarmed,
        source_available=meta.source.unavailable_reason is None,
    )
    if meta.darkpool_excluded and meta.source.unavailable_reason is None:
        projected = replace(
            projected, disarmed_excluded=projected.disarmed_excluded + meta.darkpool_excluded
        )
    display = build_display_payload(
        projected,
        DisplayPublication(
            output="tv_watchlist_sync_payload.json",
            published_at_utc=stamp,
            publisher_code_digest=meta.publisher_digest,
        ),
        SourceIdentity.model_validate(
            meta.source.model_dump(include=set(SourceIdentity.model_fields))
        ),
    )
    if (
        display.publication.published_at_utc != doc["publication"]["published_at_utc"]
        or display.publication.publisher_code_digest != doc["publication"]["publisher_code_digest"]
        or display.source_scan.model_dump()
        != {key: doc["source_scan"][key] for key in SourceIdentity.model_fields}
    ):
        raise PublicationFailure("evaluation")
    sizes = _watch_counts(display)
    require_output(WATCH_FILE)
    _store_visible(
        db,
        out,
        meta.proof(WATCH_FILE, stamp, sizes),
        {"schema_version": "tier0.six-section-watchlist-text.v1"},
        text=render_watchlist(projected),
        display=display,
        source_offset_evidence=meta.source_offset_evidence,
        timeline=timeline,
    )
    require_output(PAYLOAD_FILE)
    _store_visible(
        db,
        out,
        meta.proof(PAYLOAD_FILE, stamp, sizes),
        display.model_dump(),
        timeline=timeline,
        source_offset_evidence=meta.source_offset_evidence,
    )
    verify_display_bytes(
        (out / WATCH_FILE).read_bytes(),
        (out / PAYLOAD_FILE).read_bytes(),
        (out / (WATCH_FILE + ".receipt.json")).read_bytes(),
        (out / (PAYLOAD_FILE + ".receipt.json")).read_bytes(),
    )
    if ALERT_FILE in skipped:
        raise PublicationFailure("no-same-tick-receipt")
    return (
        stamp,
        "unavailable" if meta.source.unavailable_reason else "pass",
    )


def _run_decision11_post_hook(
    *,
    out: Path,
    generation: Generation,
    committed_published_at_utc: str,
    committed_publisher_code_digest: str,
    release: Path,
    post_hook: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail-closed publisher post-hook bound to the exact committed tick under writer lock."""
    from tier0_sota.tv import bridge as tv_bridge

    source_kind = str(post_hook.get("source_kind") or "LICENSED_LOCAL")
    if source_kind not in ("LICENSED_LOCAL", "ORIGINAL_SYNTHETIC"):
        raise PublicationFailure("decision11-intake")
    staged_path = post_hook.get("staged_path")
    eff_staged = (
        None
        if post_hook.get("no_stage")
        else Path(staged_path)
        if staged_path is not None
        else (
            Path(os.environ["TIER0_DATA_ROOT"])
            / "manifests"
            / "tv_sota_pack"
            / "staged_tv_presets.json"
            if os.environ.get("TIER0_DATA_ROOT")
            else tv_bridge.DEFAULT_PACK_STAGED_PATH
        )
    )
    intake_db_path = post_hook.get("intake_db_path")
    lane_profile = post_hook.get("lane_profile")
    try:
        result = tv_bridge.ingest_decision11_publisher_manifest(
            out / ALERT_FILE,
            receipt_path=out / (ALERT_FILE + ".receipt.json"),
            expected_companion_published_at_utc=committed_published_at_utc,
            expected_publisher_code_digest=committed_publisher_code_digest,
            movers_doc=generation.movers.document,
            movers_sha256=generation.movers.sha256,
            ranking_doc=generation.embedded,
            standalone_ranking_doc=(
                generation.standalone.document if generation.standalone is not None else None
            ),
            standalone_ranking_sha256=(
                generation.standalone.sha256 if generation.standalone is not None else None
            ),
            calibration_pin=(
                generation.calibration.document if generation.calibration is not None else None
            ),
            calibration_raw_bytes=(
                generation.calibration.data if generation.calibration is not None else None
            ),
            calibration_sha256=generation.calibration_sha256,
            release_dir=release,
            intake_db_path=Path(intake_db_path) if intake_db_path is not None else None,
            staged_path=eff_staged,
            source_kind=source_kind,  # type: ignore[arg-type]
            transfer_mode="UNATTENDED",
            lane_profile=str(lane_profile) if lane_profile is not None else None,
            retained_acquisition_evidence=post_hook.get("retained_acquisition_evidence"),
            receiver_clock_evidence=post_hook.get("receiver_clock_evidence"),
            clock_offset_evidence=post_hook.get("clock_offset_evidence"),
        )
    except Exception as exc:
        raise PublicationFailure("decision11-intake") from exc
    if not result.get("ok"):
        raise PublicationFailure("decision11-intake")
    return result


def publish_generation(
    *,
    movers: Path,
    ranking: Path | None,
    out: Path,
    state: Path,
    release: Path,
    calibration: Path | None,
    calibration_sha256: str | None,
    prepare: Callable[[Generation, Path], tuple[str, Callable[[], Evaluation]]],
    attempt: _Attempt | None = None,
    prepared_event_ids: Sequence[str] | None = None,
    decision11_post_hook: Mapping[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Run the complete publication under one durable-state writer lock."""
    verify_schema_pins(Path(__file__).parent)
    if decision11_post_hook is not None:
        sk = str(decision11_post_hook.get("source_kind") or "LICENSED_LOCAL")
        if sk not in ("LICENSED_LOCAL", "ORIGINAL_SYNTHETIC"):
            raise PublicationFailure("decision11-intake")
    if prepare is _prepare_publication:
        gates = _gate_functions()
        release_digest = _verified_release(gates, release)
        if attempt is not None:
            attempt.code_digest = release_digest

        def prepare(generation: Generation, folder: Path) -> tuple[str, Callable[[], Evaluation]]:
            return release_digest, _generation_evaluator(
                generation, release_digest, folder, gates=gates
            )

    timeline = _Timeline()
    with publisher_ledger(out, state) as db:
        skipped = _reconcile(db, out, timeline=timeline)
        generation = Generation.read(movers, ranking, calibration, calibration_sha256)
        try:
            digest, evaluate = prepare(generation, release)
        except (PublicationFailure, RuntimeError):
            raise
        except (ValueError, OSError) as exc:
            raise PublicationFailure("preparation") from exc
        if attempt is not None:
            attempt.code_digest = digest
        stamp, verdict = _write_tick(
            db,
            out,
            evaluate,
            attempt=attempt,
            timeline=timeline,
            skipped=skipped,
            prepared_event_ids=prepared_event_ids,
        )
        try:
            _export_snapshot(db, state, timeline=timeline)
        except PublicationFailure:
            raise
        except (OSError, ValueError, duckdb.Error) as exc:
            raise PublicationFailure("export") from exc
        if decision11_post_hook is not None:
            if verdict != "pass":
                raise PublicationFailure("decision11-intake")
            _run_decision11_post_hook(
                out=out,
                generation=generation,
                committed_published_at_utc=stamp,
                committed_publisher_code_digest=digest,
                release=release,
                post_hook=decision11_post_hook,
            )
    return digest, stamp, verdict


def _gate_functions():
    from tier0_sota.live import ranking_contract

    return ranking_contract


def _capture_publication_clock(gates) -> tuple[ClockBracket, dict[str, Any]]:
    suspend_clock = getattr(time, "CLOCK_BOOTTIME", None)
    before = time.clock_gettime_ns(suspend_clock) if suspend_clock is not None else None
    observed = gates.capture_observer_clock_evidence(observer_id="tv-publisher")
    after = time.clock_gettime_ns(suspend_clock) if suspend_clock is not None else None
    return ClockBracket(boottime_before_ns=before, boottime_after_ns=after), observed


def _source_projection(
    gen: Generation,
    gate: Mapping[str, Any],
    observer: Mapping[str, Any],
    *,
    gates,
    direct_reason: str | None,
) -> ManifestSource:
    ranking = gen.embedded or {}
    pair = gate["scan_pair_result"]
    reason = direct_reason or gate["source_unavailable_reason"]
    release_reason = None
    if reason == "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH":
        release_reason, reason = reason, None
    if gate["freshness_result"] is not None and not reason:
        freshness = qualified_freshness(gate["freshness_result"], ceiling_us=180_000_000)
        if freshness != "AVAILABLE":
            reason = freshness
    if (
        gate["ranking_status"] == "CURRENT"
        and gate["acquisition_evidence"]["entitled_source_present"] is not True
    ):
        raise PublicationFailure("evaluation")
    session = ranking.get("active_session")
    if session not in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"):
        session = None
        reason = reason or "UNAVAILABLE_INVALID"
    raw_stamp = pair["generated_at_utc"]
    age = None
    if raw_stamp is not None:
        try:
            delta = _utc_instant(observer["wall_utc"]) - _utc_instant(raw_stamp)
        except ValueError:
            raw_stamp = None
            reason = reason or "UNAVAILABLE_INVALID"
        else:
            if raw_stamp.endswith("Z"):
                raw_stamp = raw_stamp[:-1] + "+00:00"
            if delta >= timedelta():
                age = delta.total_seconds()
    if (not reason and (age is None or age >= 180)) or (
        reason == "UNAVAILABLE_STALE" and (age is None or age < 180)
    ):
        # A signed verdict outside the representable wire contract cannot be receipted.
        raise PublicationFailure("evaluation")
    separate_matches = not direct_reason and gen.standalone is not None
    movers_schema = gen.movers.document.get("schema_version")
    ranking_schema = ranking.get("schema_version")
    return ManifestSource.model_validate(
        {
            "scan_generated_at_utc": raw_stamp,
            "scan_code_digest": pair["scan_code_digest"],
            "risk_kernel_sha256": gates.RISK_KERNEL_SHA256
            if ranking.get("risk_kernel_sha256") == gates.RISK_KERNEL_SHA256
            else None,
            "movers_schema_version": movers_schema
            if movers_schema == gates.WHOLE_MARKET_MOVERS_SCHEMA
            else None,
            "ranking_schema_version": ranking_schema
            if ranking_schema == gates.GRAND_MARKET_RANKING_SCHEMA
            else None,
            "ranking_status": reason or "CURRENT",
            "unavailable_reason": reason or release_reason,
            "source_age_secs": age,
            "max_source_age_secs": 180,
            "active_session": session,
            "source_file_sha256": gen.movers.sha256,
            "ranking_source": "STANDALONE"
            if separate_matches
            else "EMBEDDED"
            if not direct_reason
            else None,
            "ranking_file_sha256": gen.standalone.sha256
            if gen.standalone and separate_matches
            else None,
        }
    )


def _scan_rows(document: Mapping[str, Any], keys: Sequence[str]) -> list[Mapping[str, Any]]:
    return [
        row
        for key in keys
        if isinstance(pool := document.get(key), list)
        for row in pool
        if isinstance(row, Mapping)
    ]


def _index_scan_rows(rows: Sequence[Mapping[str, Any]], gates) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for raw in rows:
        identity = gates.resolve_canonical_symbol_identity(raw)
        if identity.canonical_symbol is not None and not identity.malformed_reason:
            indexed.setdefault(identity.canonical_symbol, raw)
    return indexed


def _meta_row(
    result: Mapping[str, Any],
    candidate: Mapping[str, Any],
    reason: str | None,
) -> MetaRow:
    symbol = result["symbol"]
    tv_symbol = None
    if candidate:
        display = _format_tv_row_symbol({**candidate, "symbol": symbol}, exchange_map={})
        if TV_SYMBOL.fullmatch(display) and display.rsplit(":", 1)[-1] == symbol:
            tv_symbol = display
    timeframes, trend = project_inventory(result["mtf_inventory"])
    rank = candidate.get("grand_rank")
    if reason and result["eligible"] is True:
        raise ValueError("eligible gate row on unavailable source")
    return MetaRow.model_validate(
        dict(
            symbol=symbol,
            tv_symbol=tv_symbol,
            grand_rank=rank if type(rank) is int and rank > 0 else None,
            eligible=result["eligible"],
            disarmed=result["disarmed"],
            disarm_reasons=result["disarm_reasons"],
            unavailable_reason=reason,
            source_extreme_mover_eligible=result["extreme_mover_eligible"],
            timeframes=timeframes,
            meta_trend=trend,
        )
    )


class PublicationFailure(ValueError):
    """A content-free exit cause safe for the scheduler."""


class ReadbackMismatch(ValueError):
    """The bytes read back do not match the committed digest."""


def _verified_release(gates, release: Path) -> str:
    digest, reason = gates.verify_release_code_digest(release_dir=release)
    running, running_reason = gates.verify_release_code_digest()
    if reason or running_reason or not digest or digest != running:
        raise PublicationFailure("release-unverified")
    return digest


def _prepare_publication(gen: Generation, release: Path) -> tuple[str, Callable[[], Evaluation]]:
    gates = _gate_functions()
    digest = _verified_release(gates, release)
    return digest, _generation_evaluator(gen, digest, release, gates=gates)


def _acquisition_projection(evidence: Mapping[str, Any]) -> Acquisition:
    raw_feed = evidence.get("market_data_feed")
    feed = raw_feed.strip() if isinstance(raw_feed, str) else None
    sources = evidence.get("feed_sources")
    universe = evidence.get("universe_scanned")
    return Acquisition(
        entitled_source_present=evidence["entitled_source_present"],
        market_data_feed=feed or None,
        feed_sources_count=len(sources) if isinstance(sources, list) else None,
        universe_scanned=universe if type(universe) is int and universe >= 0 else None,
    )


_RANKED_ALERT_TYPES: tuple[str, ...] = (
    "MEGA_TREND_MTF_UNANIMOUS",
    "EARLY_EXTREME_VOL_BREAKPOINT",
    "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
    "APPROACHING_REVERSAL_EARLY_WARN",
)


def _extract_macro_regime(ranking: Mapping[str, Any], movers_doc: Mapping[str, Any]) -> int:
    for doc in (ranking, movers_doc):
        raw = doc.get("macro_regime")
        if type(raw) is int and raw in (-1, 0, 1):
            return raw
        if isinstance(raw, Mapping):
            inner = raw.get("regime")
            if type(inner) is int and inner in (-1, 0, 1):
                return inner
    return 0


def _five_tf_closed_finality(row: MetaRow) -> bool:
    return (
        row.meta_trend.inventory_complete is True
        and row.meta_trend.substantiated_count == 5
        and row.timeframes.minute.bar_state == "CLOSED"
        and row.timeframes.five.bar_state == "CLOSED"
        and row.timeframes.fifteen.bar_state == "CLOSED"
        and row.timeframes.hour.bar_state == "CLOSED"
        and row.timeframes.daily.prior_bar_state == "CLOSED"
    )


def _resolve_preview_paper_route(
    session: str,
    side: str,
    *,
    venue: str | None = None,
    profile: str | None = None,
) -> tuple[str, str]:
    if venue is not None and profile is not None:
        return venue, profile
    if session == "OVERNIGHT" and side == "SELL":
        return "IBKR", "IBKR_PAPER_4002"
    return "ALPACA", "ALPACA_PAPER_1000"


def _build_bound_previews(
    *,
    rows: Sequence[MetaRow],
    candidates: Mapping[str, Mapping[str, Any]],
    source: ManifestSource,
    digest: str,
    calibration: Calibration,
    acquisition: Acquisition | None,
    unanimous_entry_sides: frozenset[tuple[str, str]],
    macro: int,
    gates,
    venue: str | None = None,
    profile: str | None = None,
) -> tuple[tuple[dict[str, Any], ...], frozenset[str]]:
    """Bind ranked_preview() rows gated by shared ranking, calibration, 5-TF & digest parity."""
    if (
        source.unavailable_reason is not None
        or source.scan_code_digest != digest
        or source.active_session not in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT")
        or acquisition is None
        or acquisition.entitled_source_present is not True
    ):
        return (), frozenset()
    previews: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    authorized: set[str] = set()
    active_session = source.active_session
    for row in rows:
        if not row.eligible or row.disarmed or row.unavailable_reason is not None:
            continue
        candidate = candidates.get(row.symbol)
        if not candidate:
            continue
        side = candidate.get("side")
        if side not in ("BUY", "SELL"):
            continue
        cal_side_name = "LONG" if side == "BUY" else "SHORT"
        cal_qualified = getattr(calibration, cal_side_name).status == "QUALIFIED"
        five_tf_closed = _five_tf_closed_finality(row)
        eff_venue, eff_profile = _resolve_preview_paper_route(
            active_session, side, venue=venue, profile=profile
        )
        for alert_type in _RANKED_ALERT_TYPES:
            preview = ranked_preview(
                candidate,
                row,
                alert_type=alert_type,
                disposition="ENTRY",
                session=active_session,
                venue=eff_venue,
                profile=eff_profile,
                macro=macro,
                compute_event_id=gates.compute_tv_alert_event_id,
            )
            if preview is None:
                continue
            eid = preview["event_id"]
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            previews.append(preview)
            if (
                cal_qualified
                and five_tf_closed
                and (
                    alert_type != "MEGA_TREND_MTF_UNANIMOUS"
                    or (row.symbol, cal_side_name) in unanimous_entry_sides
                )
            ):
                authorized.add(eid)
    return tuple(previews), frozenset(authorized)


def _generation_evaluator(
    gen: Generation,
    digest: str,
    release: Path,
    *,
    gates,
    offset_evidence: Mapping[str, Any] | None = None,
    venue: str | None = None,
    profile: str | None = None,
) -> Callable[[], Evaluation]:
    record = dict(offset_evidence) if offset_evidence is not None else None
    ranking = gen.embedded or {}
    macro = _extract_macro_regime(ranking, gen.movers.document)
    ranked = _scan_rows(ranking, GRAND_RANKING_ROW_COLLECTION_KEYS)
    tracks = ranking.get("tracks")
    if isinstance(tracks, Mapping):
        ranked += _scan_rows(tracks, tuple(tracks))
    movers = _scan_rows(gen.movers.document, ("entries",))
    candidates = _index_scan_rows(ranked, gates)
    mover_index = _index_scan_rows(movers, gates)
    dark_exclusions: set[str] = set()
    dark = darkpool_members(
        movers, resolve_identity=gates.resolve_canonical_symbol_identity, excluded=dark_exclusions
    )
    producer = ranking.get("scan_clock_evidence")
    producer_clock = None
    if "scan_clock_evidence" in ranking:
        try:
            producer_clock = ProducerClock.model_validate(producer).model_dump()
        except ValueError as exc:
            raise PublicationFailure("evaluation") from exc
    direct_reason = gen.movers.reason or ("UNAVAILABLE_MISSING" if gen.embedded is None else None)
    if not direct_reason and gen.standalone is not None:
        direct_reason = gen.standalone.reason

    def evaluate() -> Evaluation:
        bracket, observed = _capture_publication_clock(gates)
        args = gen.gate_arguments(observed_clock=observed, release=release)
        if direct_reason:
            gate: dict[str, Any] = dict(
                rows=[],
                disarmed_symbols_union=frozenset(),
                acquisition_evidence=None,
                freshness_result=None,
                ranking_status=direct_reason,
                source_unavailable_reason=direct_reason,
                scan_pair_result=dict(scan_code_digest=None, generated_at_utc=None),
                calibration=gates.evaluate_calibration_pin(
                    args["calibration_pin"],
                    raw_bytes=args["calibration_raw_bytes"],
                    expected_sha256=args["calibration_expected_sha256"],
                    as_of_utc=observed["wall_utc"],
                ),
            )
        else:
            if record is not None:
                args["offset_evidence"] = record.copy()
            gate = gates.evaluate_shared_ranking_gate(**args)
            try:
                SourceFreshness.model_validate(gate["freshness_result"])
            except ValueError as exc:
                raise PublicationFailure("evaluation") from exc
            if gate["publisher_code_digest"] != digest:
                raise PublicationFailure("release-unverified")
        source = _source_projection(gen, gate, observed, gates=gates, direct_reason=direct_reason)
        rows = [
            _meta_row(
                result,
                candidates.get(result["symbol"], {}),
                source.unavailable_reason,
            )
            for result in gate["rows"]
            if result["symbol"] in mover_index and WIRE_SYMBOL.fullmatch(result["symbol"])
        ]
        evidence = gate["acquisition_evidence"]
        acquisition = _acquisition_projection(evidence) if evidence is not None else None
        calibration = Calibration.model_validate(gate["calibration"]["sides"])
        unanimous_entry_sides = frozenset(
            (row["symbol"], side)
            for row in gate["rows"]
            for side, allowed in row["entry_authorized_by_side"].items()
            if allowed is True
        )
        previews, authorized_entries = _build_bound_previews(
            rows=rows,
            candidates=candidates,
            source=source,
            digest=digest,
            calibration=calibration,
            acquisition=acquisition,
            unanimous_entry_sides=unanimous_entry_sides,
            macro=macro,
            gates=gates,
            venue=venue,
            profile=profile,
        )
        return Evaluation(
            source=source,
            calibration=calibration,
            publisher_clock=PublisherClock.model_validate(observed),
            publisher_clock_bracket=bracket,
            acquisition_evidence=acquisition,
            publisher_digest=digest,
            producer_clock=producer_clock,
            freshness=gate["freshness_result"],
            source_offset_evidence=record,
            rows=rows,
            disarmed=gate["disarmed_symbols_union"],
            darkpool_symbols=dark,
            previews=previews,
            authorized_entries=authorized_entries,
            candidate_provider_bound=True,
            unanimous_entry_sides=unanimous_entry_sides,
            entries_order=tuple(mover_index),
            darkpool_excluded=len(dark_exclusions - set(dark)),
        )

    return evaluate


SUBMINUTE_ALERT_RECEIPT_SCHEMA = "tier0.tv-subminute-alert-receipt.v1"
SUBMINUTE_TIMEFRAME_STEP_MS: dict[str, int] = {
    "1s": 1_000,
    "5s": 5_000,
    "15s": 15_000,
}
SubMinuteTimeframe = Literal["1s", "5s", "15s"]
SubMinuteQuoteBookState = Literal[
    "TWO_SIDED_VALID",
    "ONE_SIDED_BID_ONLY",
    "ONE_SIDED_ASK_ONLY",
    "CROSSED_OR_LOCKED_QUOTE",
    "NO_BID_NO_ASK",
    "STALE_QUOTE_GT_5S",
    "OVERNIGHT_HALTED",
    "QUOTE_ABSENT",
]


class SubMinuteAlertReceipt(_WireModel):
    """Fail-closed sub-minute (`1s`/`5s`/`15s`) delivery receipt (GAP-TV-04).

    Separate offline evidence. No entry, delivery or platform action is authorized.
    """

    schema_version: Literal["tier0.tv-subminute-alert-receipt.v1"] = SUBMINUTE_ALERT_RECEIPT_SCHEMA
    event_id: Digest
    event_disposition: Literal["DIAGNOSTIC", "ENTRY"]
    alert_type: AlertType
    symbol: Symbol
    side: Literal["BUY", "SELL"]
    bar_timeframe: SubMinuteTimeframe
    bar_close_utc: SourceStamp
    bar_close_utc_ms: Annotated[int, Field(ge=0)]
    t_close_ns: Annotated[int, Field(ge=0)]
    emitted_at_utc: SourceStamp
    alert_age_sec: float
    clock_skew_sec: float
    trigger_family: str = Field(default="FIRST_SECONDS_DAEMON_5S", min_length=1, max_length=64)
    session_bucket: str = Field(min_length=1, max_length=32)
    rvol_at_time: float
    xs_pct_rank_sec: float | None = None
    h128_advisory_band: str = Field(min_length=1, max_length=64)
    quote_book_state: SubMinuteQuoteBookState
    fault_delivery_quarantined: bool = False
    order_eligible: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    live_execution_enabled: Literal[False] = False

    @model_validator(mode="after")
    def _validate_subminute_contract(self) -> Self:
        step_ms = SUBMINUTE_TIMEFRAME_STEP_MS[self.bar_timeframe]
        if self.bar_close_utc_ms % step_ms != 0:
            raise ValueError(
                f"bar_close_utc_ms={self.bar_close_utc_ms} not aligned to {self.bar_timeframe} "
                f"({step_ms} ms)"
            )
        if self.t_close_ns != self.bar_close_utc_ms * 1_000_000:
            raise ValueError("t_close_ns must equal bar_close_utc_ms * 1_000_000")
        close_delta = _utc_instant(self.bar_close_utc) - datetime(1970, 1, 1, tzinfo=UTC)
        if close_delta != timedelta(milliseconds=self.bar_close_utc_ms):
            raise ValueError("bar_close_utc does not match bar_close_utc_ms")
        expected = _gate_functions().compute_tv_alert_event_id(
            alert_type=self.alert_type,
            symbol=self.symbol,
            side=self.side,
            bar_timeframe=self.bar_timeframe,
            bar_close_utc_ms=self.bar_close_utc_ms,
            event_disposition=self.event_disposition,
        )
        if expected != self.event_id:
            raise ValueError("sub-minute event ID does not recompute")
        if (
            self.alert_age_sec
            != (
                _utc_instant(self.emitted_at_utc) - _utc_instant(self.bar_close_utc)
            ).total_seconds()
        ):
            raise ValueError("inconsistent alert age")
        if self.fault_delivery_quarantined != (self.quote_book_state != "TWO_SIDED_VALID"):
            raise ValueError("inconsistent quarantine")
        if not math.isfinite(self.alert_age_sec) or not (0.0 <= self.alert_age_sec <= 45.0):
            raise ValueError(f"alert_age_sec out of bounds [0, 45]: {self.alert_age_sec!r}")
        if not math.isfinite(self.clock_skew_sec) or abs(self.clock_skew_sec) > 5.0:
            raise ValueError(f"clock_skew_sec out of bounds [-5, 5]: {self.clock_skew_sec!r}")
        if not math.isfinite(self.rvol_at_time) or self.rvol_at_time < 0.0:
            raise ValueError(f"rvol_at_time must be finite and >= 0: {self.rvol_at_time!r}")
        if self.xs_pct_rank_sec is not None and (
            not math.isfinite(self.xs_pct_rank_sec) or not (0.0 <= self.xs_pct_rank_sec <= 1.0)
        ):
            raise ValueError(f"xs_pct_rank_sec out of [0, 1]: {self.xs_pct_rank_sec!r}")
        if self.quote_book_state != "TWO_SIDED_VALID":
            if not self.fault_delivery_quarantined:
                raise ValueError(
                    f"non-two-sided quote ({self.quote_book_state}) must set "
                    "fault_delivery_quarantined=True"
                )
            if self.event_disposition != "DIAGNOSTIC":
                raise ValueError(
                    f"non-two-sided quote ({self.quote_book_state}) fails closed for ENTRY; "
                    "only DIAGNOSTIC fault-delivery receipts are permitted"
                )
        if self.event_disposition != "DIAGNOSTIC":
            raise ValueError("sub-minute diagnostics cannot be ENTRY")
        return self


def build_subminute_alert_receipt(
    *,
    symbol: str,
    side: Literal["BUY", "SELL"],
    alert_type: str,
    bar_timeframe: SubMinuteTimeframe,
    bar_close_utc: datetime | str,
    emitted_at_utc: datetime | str,
    session_bucket: str,
    rvol_at_time: float,
    quote_book_state: SubMinuteQuoteBookState = "TWO_SIDED_VALID",
    event_disposition: Literal["DIAGNOSTIC", "ENTRY"] = "DIAGNOSTIC",
    trigger_family: str = "FIRST_SECONDS_DAEMON_5S",
    xs_pct_rank_1m: float = 0.5,
    xs_rank_jump_3m: float = 0.0,
    vwap_dist_atr: float = 0.5,
    day_event_crowding_count: int = 1,
    xs_pct_rank_sec: float | None = None,
    clock_skew_sec: float = 0.0,
) -> SubMinuteAlertReceipt:
    """Build a strict fail-closed `1s`/`5s`/`15s` delivery receipt (GAP-TV-04)."""
    for instant in (bar_close_utc, emitted_at_utc):
        if isinstance(instant, datetime) and instant.utcoffset() is None:
            raise ValueError("naive receipt timestamp")
    close_dt = (
        bar_close_utc.astimezone(UTC)
        if isinstance(bar_close_utc, datetime)
        else _utc_instant(bar_close_utc)
    )
    emit_dt = (
        emitted_at_utc.astimezone(UTC)
        if isinstance(emitted_at_utc, datetime)
        else _utc_instant(emitted_at_utc)
    )
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    close_delta = close_dt - epoch
    if close_delta.microseconds % 1000 != 0:
        raise ValueError("bar_close_utc must have exact millisecond precision")
    bar_close_utc_ms = close_delta // timedelta(milliseconds=1)
    t_close_ns = bar_close_utc_ms * 1_000_000
    alert_age_sec = round((emit_dt - close_dt).total_seconds(), 6)
    sym_u = symbol.strip().upper()
    alert_u = alert_type.strip().upper()
    quarantined = quote_book_state != "TWO_SIDED_VALID"
    band = classify_h128_advisory_band(
        trigger_family=trigger_family,
        session_bucket=session_bucket,
        xs_pct_rank_1m=xs_pct_rank_1m,
        xs_rank_jump_3m=xs_rank_jump_3m,
        vwap_dist_atr=vwap_dist_atr,
        rvol_at_time=rvol_at_time,
        day_event_crowding_count=day_event_crowding_count,
        xs_pct_rank_sec=xs_pct_rank_sec,
    )
    event_id = _gate_functions().compute_tv_alert_event_id(
        alert_type=alert_u,
        symbol=sym_u,
        side=side,
        bar_timeframe=bar_timeframe,
        bar_close_utc_ms=bar_close_utc_ms,
        event_disposition=event_disposition,
    )
    return SubMinuteAlertReceipt(
        event_id=event_id,
        event_disposition=event_disposition,
        alert_type=alert_u,
        symbol=sym_u,
        side=side,
        bar_timeframe=bar_timeframe,
        bar_close_utc=close_dt.isoformat(),
        bar_close_utc_ms=bar_close_utc_ms,
        t_close_ns=t_close_ns,
        emitted_at_utc=emit_dt.isoformat(),
        alert_age_sec=alert_age_sec,
        clock_skew_sec=clock_skew_sec,
        trigger_family=trigger_family,
        session_bucket=session_bucket,
        rvol_at_time=rvol_at_time,
        xs_pct_rank_sec=xs_pct_rank_sec,
        h128_advisory_band=band,
        quote_book_state=quote_book_state,
        fault_delivery_quarantined=quarantined,
        order_eligible=False,
        semi_auto_confirmed=False,
        live_execution_enabled=False,
    )


def write_subminute_alert_receipt(
    receipt: SubMinuteAlertReceipt,
    output_path: Path,
) -> dict[str, Any]:
    """Atomically write a sub-minute receipt and verify SHA-256 readback equality."""
    _require_native(output_path)
    verify_schema_pins(Path(__file__).parent)
    doc = receipt.model_dump(mode="json")
    SubMinuteAlertReceipt.model_validate(doc)
    raw = _json_bytes(doc)
    expected_sha = _sha(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _replace_bytes(output_path, raw)
    actual_sha = _sha(output_path.read_bytes())
    if actual_sha != expected_sha:
        raise ReadbackMismatch("sub-minute receipt readback SHA-256 mismatch")
    return {
        "schema_version": SUBMINUTE_ALERT_RECEIPT_SCHEMA,
        "event_id": receipt.event_id,
        "bar_timeframe": receipt.bar_timeframe,
        "path": str(output_path),
        "document_sha256": expected_sha,
        "readback_sha256": actual_sha,
        "byte_length": len(raw),
        "order_eligible": False,
    }


DIAGNOSTICS_FILE = "tv_diagnostics_receipt.json"
SECONDS_FILE = "subminute_alert_receipts.json"
SECONDS_SCHEMA = "tv_subminute_alert_receipt.v1.schema.json"


class DiagnosticAuthorization(_WireModel):
    """Independently supplied SHA-256 pin binds scope and exact synthetic input bytes."""

    schema_version: Literal["tier0.synthetic-authorization.v1"]
    source_kind: Literal["ORIGINAL_SYNTHETIC"]
    purpose: Literal["offline_ranking_and_after_alert"]
    source_ref: SourceRef
    issued_at_utc: SourceStamp
    expires_at_utc: SourceStamp
    movers_sha256: Digest
    fixtures_sha256: Digest

    def require_current(self, now: datetime) -> None:
        issued = _utc_instant(self.issued_at_utc)
        if not issued <= now < _utc_instant(self.expires_at_utc) or now - issued > timedelta(
            seconds=180
        ):
            raise ValueError("expired or future diagnostic authorization")


class DiagnosticReceipt(_WireModel):
    schema_version: Literal["tier0.offline-diagnostics.v1"]
    authorization: DiagnosticAuthorization
    release_sha256: Digest
    generated_at_utc: SourceStamp
    seconds_schema_sha256: Digest
    files: dict[str, Digest]
    order_eligible: Literal[False]
    live_execution_enabled: Literal[False]


def _require_native(path: Path) -> None:
    from tier0_sota.live.workflow_manifest import validate_operational_data_root_filesystem

    if path.is_symlink() or not validate_operational_data_root_filesystem(path)["ok"]:
        raise ValueError("redirected diagnostic path")


def _seconds_receipt(row: object) -> SubMinuteAlertReceipt:
    if not isinstance(row, dict) or set(row) != set(SubMinuteAlertReceipt.model_fields):
        raise ValueError("incomplete seconds receipt")
    return SubMinuteAlertReceipt.model_validate(row)


def _diagnostic_streams(
    movers: dict[str, Any], receipts: list[SubMinuteAlertReceipt], now: datetime
) -> dict[str, Any]:
    """Project only the bounded scanner diagnostics and disarmed seconds observations."""
    from tier0_sota.live.scanner import _Tick

    sweep = movers.get("full_market_sweep_summary")
    if (
        not isinstance(sweep, dict)
        or movers.get("schema_version") != "tier0.whole-market-movers.v2"
        or sweep.get("enabled") is not True
        or type(sweep.get("universe_scanned")) is not int
        or sweep["universe_scanned"] <= 0
        or sweep.get("observed_snapshots") != sweep["universe_scanned"]
        or type(sweep.get("admitted_snapshots")) is not int
        or not 0 <= sweep["admitted_snapshots"] <= sweep["universe_scanned"]
        or not re.fullmatch("[0-9a-f]{64}", str(sweep.get("membership_sha256")))
    ):
        raise ValueError("missing sweep identity")
    signed = sweep.get("pure_signed_pct_movers")
    sample = sweep.get("rejected_observation_sample")
    count = sweep.get("quote_rejected_count")
    if (
        not isinstance(signed, dict)
        or not isinstance(sample, list)
        or type(count) is not int
        or count < 0
        or len(sample) > min(50, count)
        or (count > 0 and not sample)
        or type(signed.get("universe_with_price_count")) is not int
        or not 0 <= signed["universe_with_price_count"] <= sweep["observed_snapshots"]
    ):
        raise ValueError("missing scanner partitions")
    rejected = set()
    signed_symbols = set()
    for key in ("gainers", "losers"):
        rows = signed.get(f"top_{key}")
        total = signed.get(f"total_{key}_count")
        if (
            type(total) is not int
            or total < 0
            or not isinstance(rows, list)
            or len(rows) != min(total, 50)
        ):
            raise ValueError("invalid signed movers")
        previous = math.inf
        for i, row in enumerate(rows, 1):
            if (
                not isinstance(row, dict)
                or type(row.get("rank")) is not int
                or row.get("rank") != i
                or row.get("order_eligible") is not False
                or not WIRE_SYMBOL.fullmatch(str(row.get("symbol", "")))
                or type(row.get("daily_change_pct")) not in (int, float)
            ):
                raise ValueError("invalid signed row")
            move = row["daily_change_pct"] * (1 if key == "gainers" else -1)
            if not 0 <= move <= previous or row["symbol"] in signed_symbols:
                raise ValueError("inconsistent signed ranking")
            previous = move
            signed_symbols.add(row["symbol"])
            if row.get("quote_reject_reason", "unknown") or row.get("halt_latched") is not False:
                rejected.add(row["symbol"])
    if len(signed_symbols) > signed["universe_with_price_count"]:
        raise ValueError("inconsistent signed coverage")
    if any(
        not isinstance(r, dict)
        or r.get("order_eligible") is not False
        or not r.get("reason")
        or not r.get("symbol")
        for r in sample
    ):
        raise ValueError("invalid rejection sample")
    admitted = set()
    minutes = []
    for group in ("early_stage_ignition_movers", "full_market_top_movers"):
        pool = movers.get(group)
        if not isinstance(pool, list) or len(pool) > 50:
            raise ValueError("invalid sweep pool")
        for rank, row in enumerate(pool, 1):
            if (
                not isinstance(row, dict)
                or type(row.get("rank")) is not int
                or row["rank"] != rank
                or row.get("symbol") in rejected
                or row.get("order_eligible") is not False
                or row.get("quote_reject_reason", "missing") is not None
                or row.get("quote_book_state") not in ("TWO_SIDED_VALID", "LOCKED")
                or row.get("halt_latched") is not False
                or not WIRE_SYMBOL.fullmatch(str(row.get("symbol", "")))
                or type(row.get("spread_bps")) not in (int, float)
                or not 0 <= row["spread_bps"] <= 500
            ):
                raise ValueError("unsafe sweep row")
            received = _utc_instant(row.get("received_at_utc"))
            if received > now:
                raise ValueError("future sweep receipt")
            for kind, age in (("quote", 10), ("trade", 60)):
                stamp = _Tick.parse(row.get(f"latest_{kind}_timestamp_utc"), strict=True)
                if stamp is None or not _Tick(received - timedelta(seconds=age)) <= stamp <= _Tick(
                    received
                ):
                    raise ValueError("unverified sweep clocks")
            admitted.add(row["symbol"])
            if group == "early_stage_ignition_movers":
                minutes.append(
                    {"symbol": row["symbol"], "rank": row["rank"], "order_eligible": False}
                )
    if len(admitted) > sweep["admitted_snapshots"] or len(receipts) > 50:
        raise ValueError("inconsistent cohort size")
    seconds = []
    seen = set()
    for rec in receipts:
        if rec.event_id in seen or not _utc_instant(rec.emitted_at_utc) <= now <= _utc_instant(
            rec.bar_close_utc
        ) + timedelta(seconds=45):
            raise ValueError("duplicate, future or stale seconds evidence")
        seen.add(rec.event_id)
        if (
            not rec.fault_delivery_quarantined
            and rec.symbol in admitted
            and rec.xs_pct_rank_sec is not None
        ):
            seconds.append(rec.model_dump(mode="json"))
    seconds.sort(key=lambda row: (-row["xs_pct_rank_sec"], row["event_id"]))
    return {
        "A_PURE_SIGNED_PCT_MOVERS": signed,
        "B_SECONDS_EARLY_MOVERS": seconds,
        "C_MINUTE_EARLY_MOVERS": minutes,
        "D_HALTED_LULD_AND_STALE_LEDGER": {"rejected_observations": count, "sample": sample},
    }


def _diagnostic_members() -> tuple[str, str, str]:
    from tier0_sota.live.alert_after_manifest import (
        ALERT_AFTER_MANIFEST_FILENAME,
        ALERT_AFTER_PARQUET_FILENAME,
    )

    return ALERT_AFTER_MANIFEST_FILENAME, ALERT_AFTER_PARQUET_FILENAME, SECONDS_FILE


def verified_diagnostics(
    directory: Path, pin: str, movers_bytes: bytes, now: datetime
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Read one pinned generation into memory. Never consume a pair on existence alone."""
    import polars as pl

    from tier0_sota.live import alert_after_manifest as after

    verify_schema_pins(Path(__file__).parent)
    path = directory / DIAGNOSTICS_FILE
    _require_native(path)
    raw = path.read_bytes()
    if _sha(raw) != pin:
        raise ValueError("diagnostic generation mismatch")
    receipt = DiagnosticReceipt.model_validate(_read_object(raw))
    receipt.authorization.require_current(now)
    generated = _utc_instant(receipt.generated_at_utc)
    receipt.authorization.require_current(generated)
    members = _diagnostic_members()
    if (
        not timedelta(0) <= now - generated <= timedelta(seconds=60)
        or receipt.authorization.movers_sha256 != _sha(movers_bytes)
        or receipt.seconds_schema_sha256 != SCHEMA_PINS[SECONDS_SCHEMA]
        or _gate_functions().verify_release_code_digest() != (receipt.release_sha256, None)
        or set(receipt.files) != set(members)
    ):
        raise ValueError("unverified diagnostic generation")
    data = {}
    for filename in members:
        member = directory / filename
        _require_native(member)
        data[filename] = member.read_bytes()
        if _sha(data[filename]) != receipt.files[filename]:
            raise ValueError("diagnostic member digest mismatch")
    manifest = _read_object(data[members[0]])
    model = after.AlertAfterPerformanceManifest.model_validate(manifest)
    if (
        manifest != model.model_dump(mode="json")
        or model.generated_at_utc != receipt.generated_at_utc
        or model.r5_program_sha256 != after.FROZEN_R5_PROGRAM_SHA256
        or len(model.rows) != model.cohort_summary.alerts_total
        or not after.build_alert_after_performance_parquet_frame(manifest).equals(
            pl.read_parquet(data[members[1]])
        )
    ):
        raise ValueError("inconsistent after-alert artifacts")
    seconds = _read_object(data[SECONDS_FILE])
    if (
        set(seconds) != {"schema_version", "generated_at_utc", "receipts"}
        or seconds["schema_version"] != "tier0.subminute-batch.v1"
        or seconds["generated_at_utc"] != receipt.generated_at_utc
        or not isinstance(seconds["receipts"], list)
    ):
        raise ValueError("invalid seconds generation")
    receipts = [_seconds_receipt(r) for r in seconds["receipts"]]
    movers = _read_object(movers_bytes)
    if (
        not timedelta(0)
        <= now - _utc_instant(movers.get("generated_at_utc"))
        <= timedelta(seconds=180)
    ):
        raise ValueError("stale diagnostic scan")
    streams = _diagnostic_streams(movers, receipts, now)
    data[DIAGNOSTICS_FILE] = raw
    return {
        "available": True,
        "source_kind": receipt.authorization.source_kind,
        "receipt_sha256": pin,
        "streams": streams,
        "order_eligible": False,
    }, data


def publish_diagnostics(args: argparse.Namespace) -> str:
    """Explicit offline synthetic export. Serialize with the private publisher ledger."""
    from tier0_sota.live import alert_after_manifest as after
    from tier0_sota.live.alert_pregate import _resolve_projection_mode
    from tier0_sota.live.sip_outcome_grader import assert_sip_timestamp_allowed

    for path in (
        args.authorization,
        args.fixtures,
        args.movers,
        args.release_dir,
        args.out_dir,
        args.state_dir,
    ):
        _require_native(path)
    verify_schema_pins(Path(__file__).parent)
    raw = args.authorization.read_bytes()
    if _sha(raw) != args.authorization_sha256:
        raise ValueError("missing independent authorization pin")
    auth = DiagnosticAuthorization.model_validate(_read_object(raw))
    auth.require_current(_wall_now())
    with publisher_ledger(args.out_dir, args.state_dir) as db:
        auth.require_current(_wall_now())
        gen = Generation.read(args.movers, None, None, None)
        if gen.movers.sha256 != auth.movers_sha256 or gen.movers.data is None:
            raise ValueError("wrong authorized scan")
        digest, evaluate = _prepare_publication(gen, args.release_dir)
        result = evaluate()
        now = result.instant
        auth.require_current(now)
        bracket = result.publisher_clock_bracket
        boot = result.publisher_clock.boottime_ns
        if (
            bracket.boottime_before_ns is None
            or bracket.boottime_after_ns is None
            or boot is None
            or not bracket.boottime_before_ns <= boot <= bracket.boottime_after_ns
        ):
            raise ValueError("unverified publisher clock bracket")
        if (
            result.source.unavailable_reason
            or not result.acquisition_evidence
            or not result.acquisition_evidence.entitled_source_present
            or abs((_wall_now() - now).total_seconds()) > 1
        ):
            raise ValueError("unverified scan or publisher clock")
        payload = args.fixtures.read_bytes()
        if _sha(payload) != auth.fixtures_sha256:
            raise ValueError("wrong authorized fixture")
        source = _read_object(payload)
        if (
            set(source) != {"events", "bars", "seconds"}
            or any(not isinstance(v, list) for v in source.values())
            or len(source["seconds"]) > 50
        ):
            raise ValueError("expected explicit diagnostic cohorts")
        receipts = [_seconds_receipt(row) for row in source["seconds"]]
        _diagnostic_streams(gen.movers.document, receipts, now)
        mode = _resolve_projection_mode(now, None)
        assert_sip_timestamp_allowed(now, mode=mode, context="diagnostic publication")
        for rec in receipts:
            assert_sip_timestamp_allowed(
                _utc_instant(rec.bar_close_utc), mode=mode, context="seconds bar"
            )
        manifest = after.build_alert_after_performance_manifest(
            [after.AlertAfterEventInput.model_validate(e) for e in source["events"]],
            [after.AlertAfterBar.model_validate(b) for b in source["bars"]],
            mode=mode,
            generated_at_utc=now,
        )
        pair = after.write_alert_after_performance_artifacts(manifest, args.out_dir)
        seconds = _json_bytes(
            {
                "schema_version": "tier0.subminute-batch.v1",
                "generated_at_utc": now.isoformat(),
                "receipts": [rec.model_dump(mode="json") for rec in receipts],
            }
        )
        _replace_bytes(args.out_dir / SECONDS_FILE, seconds)
        json_name, pq_name, _ = _diagnostic_members()
        receipt = DiagnosticReceipt(
            schema_version="tier0.offline-diagnostics.v1",
            authorization=auth,
            release_sha256=digest,
            generated_at_utc=now.isoformat(),
            seconds_schema_sha256=SCHEMA_PINS[SECONDS_SCHEMA],
            files={
                json_name: pair["json_sha256"],
                pq_name: pair["parquet_sha256"],
                SECONDS_FILE: _sha(seconds),
            },
            order_eligible=False,
            live_execution_enabled=False,
        )
        content = _json_bytes(receipt.model_dump(mode="json"))
        pin = _sha(content)
        _replace_bytes(args.out_dir / DIAGNOSTICS_FILE, content)
        verified_diagnostics(args.out_dir, pin, gen.movers.data, _wall_now())
        db.execute(
            "CREATE TABLE IF NOT EXISTS offline_diagnostics "
            "(receipt_sha256 VARCHAR PRIMARY KEY, receipt BLOB)"
        )
        db.execute("INSERT OR IGNORE INTO offline_diagnostics VALUES (?, ?)", [pin, content])
        return pin


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("publish")
    for name in ("movers", "out-dir", "state-dir", "release-dir"):
        command.add_argument("--" + name, type=Path, required=True)
    command.add_argument("--ranking", type=Path)
    command.add_argument("--calibration-pin", type=Path)
    command.add_argument("--calibration-sha256")
    command.add_argument("--venue", choices=("ALPACA", "IBKR"), default=None)
    command.add_argument(
        "--venue-profile",
        choices=("ALPACA_PAPER_1000", "ALPACA_PAPER_200", "IBKR_PAPER_4002"),
        default=None,
    )
    command.add_argument("--ingest-decision11", action="store_true")
    command.add_argument("--staged-path", type=Path, default=None)
    command.add_argument("--intake-db-path", type=Path, default=None)
    command.add_argument(
        "--source-kind",
        choices=("LICENSED_LOCAL", "ORIGINAL_SYNTHETIC"),
        default="LICENSED_LOCAL",
    )
    command.add_argument("--lane-profile", default=None)
    command.add_argument("--entitlement-ref", default=None)

    verify_cmd = subparsers.add_parser("verify-display")
    verify_cmd.add_argument("--out-dir", type=Path, required=True)
    verify_cmd.add_argument("--print-payload", action="store_true")
    verify_cmd.add_argument("--print-watchlist-path", action="store_true")
    verify_cmd.add_argument("--require-available", action="store_true")
    verify_cmd.add_argument("--allow-stale", action="store_true")

    diagnostics = subparsers.add_parser("publish-diagnostics")
    for name in ("movers", "fixtures", "authorization", "out-dir", "state-dir", "release-dir"):
        diagnostics.add_argument("--" + name, type=Path, required=True)
    diagnostics.add_argument("--authorization-sha256", required=True)
    args = parser.parse_args(argv)
    if args.command == "publish-diagnostics":
        print(publish_diagnostics(args))
        return 0
    if args.command == "verify-display":
        try:
            parsed, watch_path = verify_display_dir(
                args.out_dir,
                enforce_freshness=not args.allow_stale,
                require_available=args.require_available,
            )
        except Exception as exc:
            print(
                f"[ERR] verify_display_bytes failed (matching receipts required): {exc}",
                file=sys.stderr,
            )
            return 1
        if args.print_payload:
            print(json.dumps(parsed.model_dump(), indent=2))
        elif args.print_watchlist_path:
            print(str(watch_path))
        else:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "published_at_utc": parsed.publication.published_at_utc,
                        "watchlist_path": str(watch_path),
                        "watchlist_sha256": parsed.watchlist_file.sha256,
                        "unavailable_reason": parsed.source_scan.unavailable_reason,
                    }
                )
            )
        return 0

    _ALLOWED_VENUE_PROFILES = {
        ("ALPACA", "ALPACA_PAPER_1000"),
        ("ALPACA", "ALPACA_PAPER_200"),
        ("IBKR", "IBKR_PAPER_4002"),
    }
    if (args.venue is None) != (args.venue_profile is None) or (
        args.venue is not None and (args.venue, args.venue_profile) not in _ALLOWED_VENUE_PROFILES
    ):
        print("-", "-", "failed", "evaluation")
        return 1
    attempt = _Attempt()
    prepare = _prepare_publication
    if args.venue is not None and args.venue_profile is not None:
        gates = _gate_functions()
        try:
            release_digest = _verified_release(gates, args.release_dir)
        except PublicationFailure as exc:
            print(attempt.code_digest, attempt.meta_instant, "failed", str(exc))
            return 1
        attempt.code_digest = release_digest

        def prepare(generation: Generation, folder: Path) -> tuple[str, Callable[[], Evaluation]]:
            return release_digest, _generation_evaluator(
                generation,
                release_digest,
                folder,
                gates=gates,
                venue=args.venue,
                profile=args.venue_profile,
            )

    post_hook: dict[str, Any] | None = None
    if args.ingest_decision11:
        retained_acq: dict[str, Any] | None = None
        if args.entitlement_ref:
            retained_acq = {"entitlement_ref": str(args.entitlement_ref).strip()}
        post_hook = {
            "staged_path": args.staged_path,
            "intake_db_path": args.intake_db_path,
            "source_kind": args.source_kind,
            "lane_profile": args.lane_profile,
            "retained_acquisition_evidence": retained_acq,
        }

    try:
        digest, stamp, verdict = publish_generation(
            movers=args.movers,
            ranking=args.ranking,
            out=args.out_dir,
            state=args.state_dir,
            release=args.release_dir,
            calibration=args.calibration_pin,
            calibration_sha256=args.calibration_sha256,
            prepare=prepare,
            attempt=attempt,
            decision11_post_hook=post_hook,
        )
    except PublicationFailure as exc:
        print(attempt.code_digest, attempt.meta_instant, "failed", str(exc))
        return 1
    except TimeoutError:
        print(attempt.code_digest, attempt.meta_instant, "failed", "no-same-tick-receipt")
        return 1
    except BlockingIOError:
        print(attempt.code_digest, attempt.meta_instant, "failed", "lock-busy")
        return 1
    except ReadbackMismatch:
        print(attempt.code_digest, attempt.meta_instant, "mismatch")
        return 1
    except Exception:
        # Raw diagnostics can include private input.
        print(attempt.code_digest, attempt.meta_instant, "failed", "evaluation")
        return 1
    print(digest, stamp, verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
