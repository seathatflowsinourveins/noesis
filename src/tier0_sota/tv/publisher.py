"""Governed local TradingView publication from a single scanner snapshot."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from zoneinfo import ZoneInfo

import duckdb
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota.live.stage_manifest import (
    compare_scan_and_release_digests,
    resolve_running_code_digest,
)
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
    "live_meta_trend_manifest.v1.schema.json": (
        "a59fe0930b0144e7852d4c09cf1cdf60b8c6c422ce9564de8dc3786641837b8c"
    ),
    "tv_alert_publication.v1.schema.json": (
        "98c8658cf88346962305bff54bc7b3fc8652bd2385e9e25f72503c6f0a400f4d"
    ),
    "tv_watchlist_sync_payload.v2.schema.json": (
        "4ad83a82041cd4dc487bdeb83d4246d96023a0edcf982b97e626fd54771bdaba"
    ),
    "tv_publication_receipt.v1.schema.json": (
        "12968b8edb75b99340f7da2ecf2e8a81fce12ac21f80d418041cedf3f64d3628"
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
            parsed = json.loads(
                data.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_invalid_constant,
            )
            if not isinstance(parsed, dict):
                raise ValueError("expected JSON object")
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

    @property
    def source_error(self) -> str | None:
        if self.movers.reason:
            return self.movers.reason
        embedded = self.embedded
        if not embedded:
            return "UNAVAILABLE_INVALID"
        if self.standalone is not None:
            if self.standalone.reason:
                return self.standalone.reason
            external = self.standalone.document
            if external.get("scan_code_digest") != embedded.get("scan_code_digest"):
                return "UNAVAILABLE_DIGEST_MISMATCH"
            if _json_bytes(external) != _json_bytes(embedded):
                return "UNAVAILABLE_INVALID"
        return None

    def matches_acquisition(self, evidence: Mapping[str, Any] | None) -> bool:
        """Bind Quant's entitlement verdict to the retained movers bytes."""
        if not evidence or evidence.get("entitled_source_present") is not True:
            return False
        scan = self.movers.document
        sweep = scan.get("full_market_sweep_summary")
        if not isinstance(sweep, Mapping):
            return False
        expected = {
            key: scan.get(key)
            for key in (
                "market_data_feed",
                "feed_sources",
                "market_data_budgeter",
                "generated_at_utc",
                "scan_code_digest",
            )
        }
        expected["universe_scanned"] = sweep.get("universe_scanned")
        if any(value is None for value in expected.values()):
            return False
        return _json_bytes(expected) == _json_bytes({key: evidence.get(key) for key in expected})

    def gate_arguments(
        self, *, observed_clock: Mapping[str, Any], publisher_digest: str
    ) -> dict[str, Any]:
        return dict(
            ranking_doc=self.embedded,
            movers_doc=self.movers.document or None,
            standalone_ranking_doc=self.standalone.document if self.standalone else None,
            expected_code_digest=publisher_digest,
            observed_clock=observed_clock,
            source_ceiling_seconds=180,
            calibration_pin=self.calibration.document if self.calibration else None,
            calibration_raw_bytes=self.calibration.data if self.calibration else None,
            calibration_expected_sha256=self.calibration_sha256,
        )


def _utc_instant(value: object) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)", value
    ):
        raise ValueError("expected UTC timestamp at microsecond precision or coarser")
    return datetime.fromisoformat(value)


def verified_embedded_ranking(scan: Mapping[str, Any]) -> Mapping[str, Any]:
    """Verify the embedded scanner pair's identity and return the original ranking."""
    ranking = scan.get("grand_market_ranking")
    if (
        scan.get("schema_version") != "tier0.whole-market-movers.v2"
        or not isinstance(ranking, Mapping)
        or ranking.get("schema_version") != "tier0.grand-market-ranking.v1"
    ):
        raise ValueError("expected movers snapshot containing its own ranking")
    if _utc_instant(scan.get("generated_at_utc")) != _utc_instant(ranking.get("generated_at_utc")):
        raise ValueError("embedded ranking belongs to a different scan instant")
    comparison = compare_scan_and_release_digests(scan)
    if not comparison.ok or comparison.scan_code_digest != resolve_running_code_digest():
        raise ValueError("scan digest does not match verified running release")
    return ranking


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
) -> list[str]:
    """Select same-generation display signals using the shared canonical identity."""
    members = []
    for row in rows:
        identity = resolve_identity(row)
        canonical = identity.canonical_symbol
        if identity.malformed_reason or not canonical or not darkpool_unusual_volume(row):
            continue
        display = _format_tv_row_symbol({**row, "symbol": canonical}, exchange_map={})
        if display.rsplit(":", 1)[-1] == canonical:
            members.append(display)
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
    return (
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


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
            if deadline_ns is not None and time.monotonic_ns() > deadline_ns:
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
    fd = os.open(state / "tick.lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    with os.fdopen(fd, "r+b"):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        database = state / "tv_publications.duckdb"
        if database.is_symlink():
            raise ValueError("invalid ledger path")
        with duckdb.connect(str(database), config={"threads": 1}) as db:
            db.execute(LEDGER_SCHEMA)
            yield db


def _commit_output(
    db: duckdb.DuckDBPyConnection,
    proof: Mapping[str, Any],
    content: bytes,
    document: Mapping[str, Any],
) -> None:
    """Commit proposed visible bytes and all symbol/event dependencies atomically."""
    output = proof["output"]
    stamp = proof["published_at_utc"]
    source = proof["source_scan"]
    counts = proof["counts"]
    total, eligible = counts["rows"], counts["eligible"]
    if output == ALERT_FILE:
        total = eligible = len(document["alerts"])
    elif output in (WATCH_FILE, PAYLOAD_FILE):
        total = eligible = sum(proof["watchlist"]["section_line_counts"][2:4])
    context = {
        **proof,
        "schema_version": "tier0.tv-publication-receipt.v1",
        "document_sha256": _sha(content),
        "byte_length": len(content),
    }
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


def _payload_conflicts(db: duckdb.DuckDBPyConnection, event_id: str, body_digest: str) -> bool:
    return (
        db.execute(
            "SELECT 1 FROM tv_alert_publication_events WHERE event_id=? AND payload_sha256<>?"
            " LIMIT 1",
            [event_id, body_digest],
        ).fetchone()
        is not None
    )


def _confirm(db: duckdb.DuckDBPyConnection, out: Path, proof: dict[str, Any], *, mode: str) -> None:
    output = proof["output"]
    stamp = proof["published_at_utc"]
    visible = (out / output).read_bytes()
    if len(visible) != proof["byte_length"] or _sha(visible) != proof["document_sha256"]:
        raise ValueError("visible output disagrees with publication")
    row = db.execute(
        "SELECT confirmed_at_utc, confirmed_by FROM tv_publication_receipts "
        "WHERE output=? AND published_at_utc_text=?",
        [output, stamp],
    ).fetchone()
    if row is None:
        confirmed = datetime.now(UTC)
    else:
        confirmed, mode = row
    receipt = {
        **proof,
        "confirmed_by": mode,
        "confirmed_at_utc": confirmed.astimezone(UTC).isoformat(timespec="microseconds"),
        "readback_sha256": proof["document_sha256"],
    }
    path = out / (output + ".receipt.json")
    sealed = _json_bytes(PublicationReceipt.model_validate(receipt).model_dump())
    if not path.exists() or path.read_bytes() != sealed:
        _replace_bytes(path, sealed)
    if path.read_bytes() != sealed:
        raise ValueError("receipt readback mismatch")
    if row is None:
        db.execute(
            "INSERT INTO tv_publication_receipts VALUES (?,?,?,?,?)",
            [output, stamp, proof["document_sha256"], confirmed, mode],
        )


def _reconcile(db: duckdb.DuckDBPyConnection, out: Path) -> None:
    for (context,) in db.execute(
        "SELECT receipt_context FROM tv_publications "
        "QUALIFY row_number() OVER (PARTITION BY output ORDER BY published_at_utc DESC)=1"
    ).fetchall():
        proof = json.loads(context)
        path = out / proof["output"]
        if path.is_file() and _sha(path.read_bytes()) == proof["document_sha256"]:
            _confirm(db, out, proof, mode="NEXT_TICK")


def _export_snapshot(db: duckdb.DuckDBPyConnection, state: Path) -> None:
    """Retain complete private generations. Readers open only the published reference."""
    now = datetime.now(UTC)
    temp = Path(tempfile.mkdtemp(prefix=".export-", dir=state))
    generation = f"ledger-{now:%Y%m%dT%H%M%S%fZ}-{temp.name.removeprefix('.export-')}"
    try:
        for table in (
            "tv_publications",
            "tv_publication_receipts",
            "tv_alert_events",
            "tv_alert_publication_events",
            "tv_alert_publication_counts",
            "tv_publication_symbols",
        ):
            path = temp / (table + ".parquet")
            db.table(table).write_parquet(str(path))
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        latest = dict.fromkeys(OUTPUTS)
        latest.update(
            db.execute(
                "SELECT output, max(published_at_utc_text) "
                "FROM tv_publication_receipts GROUP BY output"
            ).fetchall()
        )
        manifest = {
            "exported_at_utc": now.isoformat(timespec="microseconds"),
            "latest_receipted_at_utc": latest,
        }
        _replace_bytes(temp / "manifest.json", _json_bytes(manifest))
        os.rename(temp, state / generation)
        _sync_directory(state)
        _replace_bytes(state / "latest.json", _json_bytes({"generation": generation}))
    finally:
        if temp.exists():
            shutil.rmtree(temp)


class _WireModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$", min_length=64, max_length=64)]
Count = Annotated[int, Field(ge=0)]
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
            _utc_instant(self.scan_generated_at_utc)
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
        if (
            self.source_scan.unavailable_reason is None
            and self.source_scan.scan_code_digest != self.publication.publisher_code_digest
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
            _utc_instant(self.scan_generated_at_utc)
        return self


class PublisherClock(_WireModel):
    boot_id_sha256: Digest
    wall_unix_ns: Count
    boottime_before_ns: Count
    boottime_after_ns: Count
    clock_resolution_ns: Annotated[int, Field(gt=0)]


class SideCounts(_WireModel):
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


class PublicationReceipt(_WireModel):
    schema_version: Literal["tier0.tv-publication-receipt.v1"]
    output: Literal[
        "live_meta_trend_manifest.json",
        "live_tv_alert_manifest.json",
        "tier0_sota_tv_watchlists_live.txt",
        "tv_watchlist_sync_payload.json",
    ]
    byte_length: Count
    document_sha256: Digest
    readback_sha256: Digest
    published_at_utc: str
    companion_published_at_utc: str | None
    confirmed_at_utc: str
    confirmed_by: Literal["SAME_TICK", "NEXT_TICK"]
    source_scan: ReceiptSource
    publisher_code_digest: Digest
    ranking_status: str
    unavailable_reason: Reason | None
    source_age_secs: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    max_source_age_secs: Literal[180]
    max_age_secs: Literal[60]
    source_freshness: dict[str, Any] | None
    producer_clock: dict[str, Any] | None
    publisher_clock: PublisherClock
    calibration: ReceiptCalibration
    counts: MetaCounts
    watchlist: WatchCounts | None

    @model_validator(mode="after")
    def _qualified(self) -> Self:
        published = _utc_instant(self.published_at_utc)
        if (
            published.isoformat(timespec="microseconds") != self.published_at_utc
            or _utc_instant(self.confirmed_at_utc) < published
        ):
            raise ValueError("invalid receipt instants")
        if self.publisher_clock.boottime_before_ns > self.publisher_clock.boottime_after_ns:
            raise ValueError("invalid publication clock bracket")
        micros = (published - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(microseconds=1)
        if self.publisher_clock.wall_unix_ns // 1000 != micros:
            raise ValueError("publication clock refers to another instant")
        if self.document_sha256 != self.readback_sha256:
            raise ValueError("receipt digest mismatch")
        if (self.output == META_FILE) != (self.companion_published_at_utc is None):
            raise ValueError("missing or invalid companion")
        if (
            self.companion_published_at_utc is not None
            and _utc_instant(self.companion_published_at_utc) > published
        ):
            raise ValueError("future companion")
        display = self.output in (WATCH_FILE, PAYLOAD_FILE)
        if display != (self.watchlist is not None) or (
            display and self.companion_published_at_utc != self.published_at_utc
        ):
            raise ValueError("invalid display companion")
        if self.unavailable_reason and self.counts.eligible:
            raise ValueError("unavailable source has eligible rows")
        if self.ranking_status == "CURRENT":
            fresh = self.source_freshness or {}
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
                    not self.unavailable_reason
                    and self.source_scan.scan_code_digest != self.publisher_code_digest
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


def _source_stamp(value: str) -> str:
    _utc_instant(value)
    if not value.endswith("+00:00"):
        raise ValueError("expected source UTC offset")
    return value


SourceStamp = Annotated[str, AfterValidator(_source_stamp)]
Vote = Annotated[int, Field(ge=-1, le=1)] | None
Symbol = Annotated[str, Field(pattern=r"^[A-Z0-9][A-Z0-9.\-]{0,15}$")]
SourceRef = Annotated[str, Field(min_length=1, max_length=128)]
DateText = Annotated[str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")]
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
    risk_kernel_sha256: Digest | None
    movers_schema_version: Literal["tier0.whole-market-movers.v2"] | None
    ranking_schema_version: Literal["tier0.grand-market-ranking.v1"] | None
    ranking_status: str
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
            if self.unavailable_reason not in (*allowed, "DEPENDS_ON_1M_UNAVAILABLE"):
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
            "source": slot["source_ref"],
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
        frames[label] = projected
    complete = inventory["inventory_complete"]
    count = inventory["substantiated_count"] if complete else None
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
        if (t.minute.vote is None) != (t.daily.unavailable_reason == "DEPENDS_ON_1M_UNAVAILABLE"):
            raise ValueError("daily vote lacks its minute")
        votes = [
            slot.vote
            for slot in (t.minute, t.five, t.fifteen, t.hour, t.daily)
            if slot.vote is not None
        ]
        trend = self.meta_trend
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

    @model_validator(mode="after")
    def _wire(self) -> Self:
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
    if built["alert_type"] != alert_type:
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
        "payload": built["payload"],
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
        if self.source_scan.unavailable_reason and self.alerts:
            raise ValueError("unavailable source published alerts")
        if (
            len({a.event_id for a in self.alerts}) != len(self.alerts)
            or self.counts.alerts != len(self.alerts)
            or self.counts.by_alert_type != Counter(a.alert_type for a in self.alerts)
        ):
            raise ValueError("alert inventory mismatch")
        for a in self.alerts:
            side = self.calibration.LONG if a.side == "BUY" else self.calibration.SHORT
            if a.event_disposition == "ENTRY" and side.status != "QUALIFIED":
                raise ValueError("uncalibrated entry")
        return self


def verify_display_bytes(
    watchlist: bytes, payload: bytes, watch_receipt: bytes, payload_receipt: bytes
) -> DisplayPayload:
    """Verify four retained byte strings. The reader must separately prove age at completed read."""
    parsed = DisplayPayload.model_validate_json(payload)
    receipts = [
        PublicationReceipt.model_validate_json(data) for data in (watch_receipt, payload_receipt)
    ]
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
    expected = WatchCounts(
        section_line_counts=[len(row.members) for row in parsed.sections],
        overlap_symbols=parsed.counts.overlap_symbols,
        unresolved_exchange=parsed.counts.unresolved_exchange,
        disarmed_excluded=parsed.counts.disarmed_excluded,
    )
    if watch.watchlist != expected:
        raise ValueError("display receipt count mismatch")
    return parsed


@dataclass(frozen=True)
class Evaluation:
    """Projection of one evaluation of the shared gate at its observer's single reading."""

    source: ManifestSource
    calibration: Calibration
    publisher_clock: PublisherClock
    publisher_digest: str
    producer_clock: dict[str, Any] | None
    freshness: dict[str, Any] | None
    rows: list[MetaRow]
    disarmed: frozenset[str]
    darkpool_symbols: Sequence[str]
    previews: Sequence[Mapping[str, Any]]
    authorized_entries: frozenset[str]

    @property
    def instant(self) -> datetime:
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
            microseconds=self.publisher_clock.wall_unix_ns // 1000
        )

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
        self, output: str, companion: str | None, watchlist: WatchCounts | None
    ) -> dict[str, Any]:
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
            "counts": self.row_counts(),
            "watchlist": watchlist.model_dump() if watchlist else None,
        }


def _store_visible(
    db: duckdb.DuckDBPyConnection,
    out: Path,
    proof: dict[str, Any],
    document: dict[str, Any],
    *,
    deadline_ns: int | None = None,
    text: bytes | None = None,
) -> None:
    output = proof["output"]
    content = text if text is not None else _json_bytes(document)
    _commit_output(db, proof, content, document)
    _replace_bytes(out / output, content, deadline_ns=deadline_ns)
    row = db.execute(
        "SELECT receipt_context FROM tv_publications WHERE output=? AND published_at_utc_text=?",
        [output, proof["published_at_utc"]],
    ).fetchone()
    if row is None:
        raise ValueError("publication commit missing")
    _confirm(db, out, json.loads(row[0]), mode="SAME_TICK")


def _alert_document(
    db: duckdb.DuckDBPyConnection, evaluation: Evaluation, meta: Evaluation, companion: str
) -> dict[str, Any]:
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
            evaluation.source.unavailable_reason
            or meta.source.unavailable_reason
            or row is None
            or reference is None
            or reference.unavailable_reason
            or row.unavailable_reason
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
            or row.timeframes.minute.bar_state != "CLOSED"
            or row.timeframes.minute.bar_close_utc is None
            or _utc_instant(row.timeframes.minute.bar_close_utc)
            != _utc_instant(candidate.bar_close_utc)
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
            candidate.event_id not in evaluation.authorized_entries
            or candidate.event_id not in meta.authorized_entries
            or getattr(meta.calibration, side).status != "QUALIFIED"
            or getattr(evaluation.calibration, side).status != "QUALIFIED"
        ):
            counts["suppressed_uncalibrated"] += 1
        elif _payload_conflicts(db, candidate.event_id, _sha(_json_bytes(raw["payload"]))):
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


def _write_tick(
    db: duckdb.DuckDBPyConnection, out: Path, evaluate: Callable[[], Evaluation]
) -> tuple[str, str]:
    """Commit, replace, and confirm the four outputs; a failed stage blocks all following stages."""
    deadline = time.monotonic_ns() + 2_000_000_000
    meta = evaluate()
    pub = meta.publication(META_FILE)
    stamp = pub["published_at_utc"]
    rows = [r.model_dump(by_alias=True) for r in meta.rows]
    doc = {
        "schema_version": "tier0.live-meta-trend.v1",
        "publication": pub,
        "source_scan": meta.source.model_dump(),
        "calibration": meta.calibration.model_dump(),
        "safety": {"paper_only": True, "live_execution_enabled": False},
        "counts": meta.row_counts(),
        "rows": rows,
    }
    MetaManifest.model_validate(doc)
    _store_visible(db, out, meta.proof(META_FILE, None, None), doc, deadline_ns=deadline)

    deadline = time.monotonic_ns() + 2_000_000_000
    alerts = evaluate()
    if (meta.publisher_digest, meta.source.model_dump(include=set(ReceiptSource.model_fields))) != (
        alerts.publisher_digest,
        alerts.source.model_dump(include=set(ReceiptSource.model_fields)),
    ):
        raise ValueError("source generation changed during tick")
    alert_doc = _alert_document(db, alerts, meta, stamp)
    _store_visible(db, out, alerts.proof(ALERT_FILE, stamp, None), alert_doc, deadline_ns=deadline)

    projected = build_sections(
        rows,
        meta.darkpool_symbols,
        disarmed=meta.disarmed,
        source_available=meta.source.unavailable_reason is None,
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
    sizes = WatchCounts(
        section_line_counts=[len(row.members) for row in display.sections],
        **display.counts.model_dump(exclude={"members_total", "projected_total"}),
    )
    _store_visible(
        db,
        out,
        meta.proof(WATCH_FILE, stamp, sizes),
        {"schema_version": "tier0.tv-watchlist-sync-payload.v2"},
        text=render_watchlist(projected),
    )
    _store_visible(db, out, meta.proof(PAYLOAD_FILE, stamp, sizes), display.model_dump())
    verify_display_bytes(
        (out / WATCH_FILE).read_bytes(),
        (out / PAYLOAD_FILE).read_bytes(),
        (out / (WATCH_FILE + ".receipt.json")).read_bytes(),
        (out / (PAYLOAD_FILE + ".receipt.json")).read_bytes(),
    )
    return (
        stamp,
        "unavailable"
        if meta.source.unavailable_reason or alerts.source.unavailable_reason
        else "pass",
    )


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
) -> tuple[str, str, str]:
    """Run the complete publication under one durable-state writer lock."""
    verify_schema_pins(Path(__file__).parent)
    with publisher_ledger(out, state) as db:
        _reconcile(db, out)
        generation = Generation.read(movers, ranking, calibration, calibration_sha256)
        digest, evaluate = prepare(generation, release)
        stamp, verdict = _write_tick(db, out, evaluate)
        _export_snapshot(db, state)
    return digest, stamp, verdict
