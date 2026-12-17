"""Machine-Verifiable Zero-Self-Invent TradingView Indicator-to-Layout Manifest & Screener Contract.

Separates **Actual Admitted** TradingView Pine v6 libraries pinned in ``upstream-map.toml``
(``TradingView/ta/10``, ``TradingView/TechnicalRating/3``) from **Gated Target** V2 upgrades
(``TradingView/ta/14``, ``TradingView/RelativeValue/3``, ``PineCoders/Time/5``), maps Track 1
(Technical Sector / Mid-Large) and Track 2 (Small-Cap Early Extreme) layouts strictly to verified
official ``TradingView/*``, ``PineCoders/*``, and ``STD;*`` built-ins (zero custom indicators),
and audits ``pine/pure_upstream_v2/tier0_pure_upstream_ta14_early_meta_trend_24x5.pine`` statically.

Immutable safety invariants:
``paper_only=True``, ``live_execution_enabled=False``, ``semi_auto_confirmed=False``,
``order_eligible=False``, ``mac_broker_ports=0``, zero CDP ``:9223``, zero scrapers,
and verified immutable ``src/tier0_sota/risk.py`` SHA-256.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import tomllib
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from tier0_sota import risk as _risk

SCHEMA_VERSION: Final[Literal["tier0.tv-indicator-layout-manifest.v1"]] = (
    "tier0.tv-indicator-layout-manifest.v1"
)
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)

PAPER_ONLY: Final[Literal[True]] = True
LIVE_EXECUTION_ENABLED: Final[Literal[False]] = False
SEMI_AUTO_CONFIRMED: Final[Literal[False]] = False
ORDER_ELIGIBLE: Final[Literal[False]] = False
MAC_BROKER_PORTS: Final[Literal[0]] = 0

TRACK_1_TECHNICAL_SECTOR_MID_LARGE: Final[Literal["TRACK_1_TECHNICAL_SECTOR_MID_LARGE"]] = (
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE"
)
TRACK_2_SMALL_CAP_EARLY_EXTREME: Final[Literal["TRACK_2_SMALL_CAP_EARLY_EXTREME"]] = (
    "TRACK_2_SMALL_CAP_EARLY_EXTREME"
)

V2_COMPANION_REL_PATH: Final[str] = "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine"
V2_COMPANION_MAX_LOC: Final[int] = 150
V2_COMPANION_MAX_PLOT_SLOTS: Final[int] = 16
TV_HARD_PLOT_SLOT_LIMIT: Final[int] = 64
TV_HARD_REQUEST_CALL_LIMIT: Final[int] = 40

# Verified official upstream library exports (bit-exact against published Pine v6 source)
VERIFIED_UPSTREAM_LIBRARY_EXPORTS: Final[dict[str, frozenset[str]]] = {
    "TradingView/ta/10": frozenset(
        {
            "relativeVolume",
            "requestVolumeDelta",
            "requestUpAndDownVolume",
            "supertrend",
            "supertrend2",
            "vStop",
            "donchian",
            "williamsFractal",
            "highestSince",
            "lowestSince",
            "changePercent",
        }
    ),
    "TradingView/ta/14": frozenset(
        {
            "ao",
            "aroon",
            "atr2",
            "cagr",
            "chandelier",
            "chandelier2",
            "changePercent",
            "coppock",
            "dema",
            "dema2",
            "dm",
            "donchian",
            "ema2",
            "eom",
            "er",
            "frama",
            "ft",
            "highestSince",
            "ht",
            "ichimoku",
            "ift",
            "kama",
            "kvo",
            "lowestSince",
            "macd2",
            "pmo",
            "ppo",
            "ppo2",
            "pzo",
            "relativeVolume",
            "requestUpAndDownVolume",
            "requestVolumeDelta",
            "rma2",
            "rms",
            "rwi",
            "specialK",
            "stc",
            "stochFull",
            "stochRsi",
            "supertrend",
            "supertrend2",
            "szo",
            "t3",
            "t3Alt",
            "tema",
            "tema2",
            "trima",
            "trix",
            "ulcerIndex",
            "uo",
            "vhf",
            "vi",
            "vStop",
            "vStop2",
            "vzo",
            "williamsFractal",
            "wpo",
        }
    ),
    "TradingView/TechnicalRating/3": frozenset({"calcRatingAll", "countRising", "ratingStatus"}),
    "TradingView/RelativeValue/3": frozenset({"calcCumulativeSeries", "averageAtTime"}),
    "PineCoders/Time/5": frozenset({"secondsSince", "timeFrom", "formattedNoOfPeriods"}),
}

BANNED_OR_NONEXISTENT_LIBRARIES: Final[frozenset[str]] = frozenset(
    {
        "TradingView/PineSeeds",
        "TradingView/VisibleChart/4",
        "TradingView/Time/5",
        "TradingView/Strategy/3",
    }
)

_PLOT_SLOT_WEIGHTS: Final[dict[str, int]] = {
    "plot": 1,
    "plotshape": 1,
    "plotchar": 1,
    "plotbar": 4,
    "plotcandle": 4,
    "bgcolor": 1,
    "barcolor": 1,
    "fill": 1,
    "alertcondition": 1,
}

_DUPLICATED_RISK_MATH_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:size_by_risk|hard_stop|session_initial_stop|collared_stop_limit|"
    r"quantize_rule_612|MAX_STOP_LOSS_PCT|DAILY_DRAWDOWN_BREAKER)\b"
)
_HAND_ROLLED_CLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ny_hhmm|is_24x5_open|last_rth_close|boats_window|20261206)\b"
)
_IMPORT_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*import\s+([^\s]+)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)\s*$",
    re.MULTILINE,
)
_RAW_IGNITION_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:bool\s+)?raw_ign_(?:long|short)\s*=(.+)$",
    re.MULTILINE,
)
_LAGGING_MTF_HARD_GATE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:htf_[A-Za-z0-9_]+|st_dir|tv_rating_all)\b"
)
_SCREENER_PLOT_RE: Final[re.Pattern[str]] = re.compile(
    r'plot\([^\n]*title="(T0_TA14_[A-Z0-9_]+)"[^\n]*display=display\.data_window'
)


class RiskKernelImmutabilityError(RuntimeError):
    """Raised fail-closed when immutable ``src/tier0_sota/risk.py`` diverges."""


class UpstreamMapAdmissionError(RuntimeError):
    """Raised fail-closed when ``upstream-map.toml`` cannot be parsed or verified."""


def verify_risk_kernel_sha256() -> str:
    """Verify loaded ``tier0_sota.risk`` file SHA-256 and runtime bounds fail-closed."""
    risk_file = getattr(_risk, "__file__", None)
    if not isinstance(risk_file, str) or not risk_file:
        raise RiskKernelImmutabilityError("Loaded tier0_sota.risk module has no __file__")
    target = Path(risk_file)
    if target.is_symlink() or not target.is_file():
        raise RiskKernelImmutabilityError(f"Risk kernel file invalid or symlink at {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, EXPECTED_RISK_KERNEL_SHA256):
        raise RiskKernelImmutabilityError(
            f"Risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_KERNEL_SHA256}, got {digest}"
        )
    if (
        getattr(_risk, "MAX_STOP_LOSS_PCT", None) != Decimal("0.0200")
        or getattr(_risk, "MAX_STOP_LOSS_BPS", None) != 200
        or getattr(_risk, "DAILY_DRAWDOWN_BREAKER_PCT", None) != Decimal("0.0150")
    ):
        raise RiskKernelImmutabilityError(
            "Loaded tier0_sota.risk runtime constants diverged from immutable Tier-0 bounds"
        )
    return digest


def load_admitted_tv_libraries(repo_root: Path) -> frozenset[str]:
    """Read actual admitted TradingView libraries from ``upstream-map.toml`` fail-closed."""
    umap_path = repo_root / "upstream-map.toml"
    if not umap_path.is_file():
        raise UpstreamMapAdmissionError(f"Missing upstream-map.toml at {umap_path}")
    try:
        doc = tomllib.loads(umap_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise UpstreamMapAdmissionError(f"Invalid upstream-map.toml: {exc}") from exc
    audit = doc.get("official_upstream_org_audit")
    if not isinstance(audit, Mapping):
        raise UpstreamMapAdmissionError(
            "Missing [official_upstream_org_audit] in upstream-map.toml"
        )
    raw_admitted = audit.get("tradingview_active_admitted")
    if not isinstance(raw_admitted, list) or not raw_admitted:
        raise UpstreamMapAdmissionError("Missing tradingview_active_admitted list")
    return frozenset(
        str(entry).split(" ", 1)[0].strip()
        for entry in raw_admitted
        if isinstance(entry, str) and entry.strip()
    )


def classify_library_admission(
    library_id: str,
    admitted_set: AbstractSet[str],
) -> Literal["ADMITTED_ON_MAIN", "GATED_PENDING_UPSTREAM_MAP_BUMP"]:
    """Classify a verified official Pine library as admitted on ``main`` or gated pending bump."""
    if library_id in BANNED_OR_NONEXISTENT_LIBRARIES:
        raise UpstreamMapAdmissionError(f"Banned or nonexistent Pine library: {library_id}")
    if library_id not in VERIFIED_UPSTREAM_LIBRARY_EXPORTS:
        raise UpstreamMapAdmissionError(f"Unverified Pine library not in registry: {library_id}")
    if library_id in admitted_set:
        return "ADMITTED_ON_MAIN"
    return "GATED_PENDING_UPSTREAM_MAP_BUMP"


class SafetyGovernanceContract(BaseModel):
    """Immutable read-only governance and risk-kernel lock summary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS
    tou_scope: Literal["personal display-only"] = "personal display-only"
    zero_cdp_9223: Literal[True] = True
    risk_kernel_sha256: str
    risk_kernel_immutable_verified: Literal[True] = True


class TvLibraryAdmissionEntry(BaseModel):
    """Official Pine v6 library entry with explicit actual-vs-gated admission state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    library_id: str
    namespace: Literal["TradingView", "PineCoders"]
    version: int
    license: Literal["MPL-2.0"] = "MPL-2.0"
    pine_version: Literal[6] = 6
    release_date: str
    exports_count: int
    verified_functions_used: tuple[str, ...]
    admission_status: Literal["ADMITTED_ON_MAIN", "GATED_PENDING_UPSTREAM_MAP_BUMP"]
    admitted_in_repo_upstream_map: bool
    role: str
    citation_url: str


class TvPaneIndicatorSpec(BaseModel):
    """One verified official indicator or thin companion assigned to a TradingView pane."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pane_index: Literal[0, 1, 2, 3]
    pane_name: str
    indicator_id: str
    source_kind: Literal[
        "OFFICIAL_TV_BUILTIN",
        "OFFICIAL_TV_PINE_LIB",
        "OFFICIAL_PINECODERS_LIB",
        "THIN_PURE_UPSTREAM_COMPANION",
    ]
    custom_plot_slots: int
    parameters: dict[str, str]
    role: str
    causal_guarantee: str


class TrackLayoutBlueprint(BaseModel):
    """Zero-self-invent 4-pane TradingView layout contract for Track 1 or Track 2."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: Literal[
        "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
        "TRACK_2_SMALL_CAP_EARLY_EXTREME",
    ]
    min_price_usd: float
    min_dollar_vol_usd: float
    max_spread_bps: float | None
    native_order_preset_id: str
    rth_stop_mode: str
    ext_stop_collar_bps: int
    companion_script_path: str
    companion_admission_gate: Literal["ADMITTED_ON_MAIN", "GATED_PENDING_UPSTREAM_MAP_BUMP"] = (
        "ADMITTED_ON_MAIN"
    )
    custom_indicators_count: Literal[0] = 0
    panes: tuple[TvPaneIndicatorSpec, ...]


class TvScreenerColumnSpec(BaseModel):
    """Machine-verifiable Pine Screener ``display.data_window`` column schema."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plot_title: str
    dtype: Literal["float"] = "float"
    upstream_source: str
    semantic_meaning: str
    screening_rule: str


class PineCompanionAuditResult(BaseModel):
    """Deterministic static audit report for a pure-upstream Pine v6 companion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script_path: str
    script_sha256: str
    loc: int
    max_loc: int
    plot_slots: int
    max_plot_slots: int
    request_calls: int
    is_pine_v6: bool
    imports_found: tuple[str, ...]
    admitted_on_main_imports: tuple[str, ...]
    gated_upgrade_imports: tuple[str, ...]
    unused_imports: tuple[str, ...]
    unverified_imports: tuple[str, ...]
    unverified_library_calls: tuple[str, ...]
    screener_plot_titles: tuple[str, ...]
    missing_screener_columns: tuple[str, ...]
    has_lookahead_on: bool
    has_1t_tick_request: bool
    has_varip: bool
    has_barstate_isconfirmed: bool
    has_two_index_htf_idiom: bool
    mtf_delays_ignition: bool
    has_duplicated_risk_math: bool
    has_hand_rolled_clock: bool
    alertcondition_count: int
    passes_v2_contract: bool


class TvIndicatorLayoutManifest(BaseModel):
    """Complete machine-verifiable Wave 38C TradingView indicator & screener manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.tv-indicator-layout-manifest.v1"] = SCHEMA_VERSION
    governance: SafetyGovernanceContract
    actual_admitted_on_main: tuple[TvLibraryAdmissionEntry, ...]
    gated_v2_upgrade_targets: tuple[TvLibraryAdmissionEntry, ...]
    track_layouts: tuple[TrackLayoutBlueprint, ...]
    screener_columns: tuple[TvScreenerColumnSpec, ...]
    v2_companion_audit: PineCompanionAuditResult


def _strip_pine_comments(src: str) -> str:
    """Remove single-line Pine comments while keeping quoted string literals intact."""
    cleaned_lines: list[str] = []
    for line in src.splitlines():
        in_str = False
        escaped = False
        cut = len(line)
        for idx, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str and ch == "/" and idx + 1 < len(line) and line[idx + 1] == "/":
                cut = idx
                break
        cleaned_lines.append(line[:cut])
    return "\n".join(cleaned_lines)


def estimate_pine_plot_slots(src: str) -> int:
    """Count TradingView Pine v6 runtime plot slots (calls + dynamic series colors)."""
    total = 0
    for raw_line in _strip_pine_comments(src).splitlines():
        code = raw_line.strip()
        if not code:
            continue
        m = re.match(
            r"^(plot|plotshape|plotchar|plotbar|plotcandle|bgcolor|barcolor|fill|alertcondition)\s*\(",
            code,
        )
        if not m:
            continue
        fn = m.group(1)
        total += _PLOT_SLOT_WEIGHTS[fn]
        if fn in {"plot", "plotshape", "plotchar", "plotbar", "plotcandle"}:
            cm = re.search(r"\bcolor\s*=\s*([^,)]+(?:\([^)]*\))?)", code)
            if cm:
                c_expr = cm.group(1).strip()
                if not c_expr.startswith("color.") or "?" in c_expr:
                    total += 1
    return total


def validate_pine_builtins_against_catalog(pine_src: str, catalog_path: Path) -> list[str]:
    """Validate every namespaced Pine v6 built-in call against ``pinescript-mcp`` JSON catalog."""
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Missing pinescript-mcp catalog JSON: {catalog_path}")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    funcs = set(catalog["functions"])
    namespaces = sorted((str(x) for x in catalog["namespaces"]), key=len, reverse=True)
    ns_pat = "|".join(re.escape(ns) for ns in namespaces)
    call_re = re.compile(rf"(?<![A-Za-z0-9_.])((?:{ns_pat})\.[A-Za-z_][A-Za-z0-9_]*)\s*\(")
    stripped = _strip_pine_comments(pine_src)
    calls = sorted(set(call_re.findall(stripped)))
    return [c for c in calls if c not in funcs]


def get_screener_column_contract() -> tuple[TvScreenerColumnSpec, ...]:
    """Return the canonical 5-column whole-universe Pine Screener contract."""
    return (
        TvScreenerColumnSpec(
            plot_title="T0_TA14_EARLY_TURN_SIG",
            upstream_source=(
                "TradingView/ta/14 + TradingView/TechnicalRating/3 + native ta.vwap/supertrend"
            ),
            semantic_meaning=(
                "Confirmed-bar early turning-point signal (+1.0 LONG, -1.0 SHORT, 0.0 NONE)"
            ),
            screening_rule="Filter == 1.0 or == -1.0 for confirmed early meta-trend ignition",
        ),
        TvScreenerColumnSpec(
            plot_title="T0_TA14_VOL_DELTA",
            upstream_source="TradingView/ta/14 requestVolumeDelta(ltf_delta, '1D')",
            semantic_meaning="Intrabar cumulative session volume delta pressure",
            screening_rule="Require > 0 for LONG ignition and < 0 for SHORT ignition",
        ),
        TvScreenerColumnSpec(
            plot_title="T0_TA14_RVOL_BURST",
            upstream_source="TradingView/ta/14 relativeVolume(20, '1D', true, false)",
            semantic_meaning="Time-of-day 20D cumulative relative volume burst ratio",
            screening_rule="Sort descending; require >= 1.5x (Track 1) or >= 2.5x (Track 2)",
        ),
        TvScreenerColumnSpec(
            plot_title="T0_TA14_VWAP_Z_DIST",
            upstream_source="Native Pine v6 ta.vwap(hlc3, timeframe.change('D'), 1.0)",
            semantic_meaning="Anti-chase distance from session VWAP in standard deviations (sigma)",
            screening_rule="Reject late chases where abs(VWAP_Z) > 2.0",
        ),
        TvScreenerColumnSpec(
            plot_title="T0_TA14_TRACK_BADGE",
            upstream_source=(
                "TradingView/RelativeValue/3 calcCumulativeSeries(close * volume, new_day)"
            ),
            semantic_meaning=(
                "Opportunity track badge (1.0 = Track 1 Mid/Large, 2.0 = Track 2 Small-Cap)"
            ),
            screening_rule="Segment Track 1 ($10+ & $15M+ ToD $Vol) vs Track 2 small-cap cohorts",
        ),
    )


def audit_pure_upstream_pine_script(
    pine_path: Path,
    repo_root: Path,
    *,
    max_loc: int = V2_COMPANION_MAX_LOC,
    max_plot_slots: int = V2_COMPANION_MAX_PLOT_SLOTS,
) -> PineCompanionAuditResult:
    """Run fail-closed static audit on a pure-upstream Pine v6 companion script."""
    raw_src = pine_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(raw_src.encode("utf-8")).hexdigest()
    admitted_set = load_admitted_tv_libraries(repo_root)

    lines = raw_src.splitlines()
    loc = len(lines)
    stripped = _strip_pine_comments(raw_src)
    plot_slots = estimate_pine_plot_slots(raw_src)
    req_calls = len(re.findall(r"\brequest\.[a-z_]+\s*\(", stripped))
    is_v6 = raw_src.startswith("//@version=6")

    imports = _IMPORT_RE.findall(stripped)
    imports_found = tuple(lib_id for lib_id, _ in imports)
    body_no_imports = _IMPORT_RE.sub("", stripped)

    admitted_on_main: list[str] = []
    gated_upgrade: list[str] = []
    unused: list[str] = []
    unverified: list[str] = []
    unverified_calls: list[str] = []

    for lib_id, alias in imports:
        used_fns = sorted(
            set(
                re.findall(rf"\b{re.escape(alias)}\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", body_no_imports)
            )
        )
        if not used_fns:
            unused.append(f"{lib_id} as {alias}")
        if (
            lib_id in BANNED_OR_NONEXISTENT_LIBRARIES
            or lib_id not in VERIFIED_UPSTREAM_LIBRARY_EXPORTS
        ):
            unverified.append(lib_id)
        else:
            status = classify_library_admission(lib_id, admitted_set)
            if status == "ADMITTED_ON_MAIN":
                admitted_on_main.append(lib_id)
            else:
                gated_upgrade.append(lib_id)
            allowed_fns = VERIFIED_UPSTREAM_LIBRARY_EXPORTS[lib_id]
            for fn in used_fns:
                if fn not in allowed_fns:
                    unverified_calls.append(f"{lib_id}.{fn}")

    screener_titles = tuple(_SCREENER_PLOT_RE.findall(stripped))
    expected_titles = {col.plot_title for col in get_screener_column_contract()}
    missing_screener = tuple(sorted(expected_titles - set(screener_titles)))

    has_lookahead_on = "barmerge.lookahead_on" in stripped
    has_1t = '"1T"' in stripped or "'1T'" in stripped
    has_varip = bool(re.search(r"\bvarip\b", stripped))
    has_confirmed = "barstate.isconfirmed" in stripped
    has_two_idx = (
        "barstate.isrealtime ? 1 : 0" in stripped
        and "barstate.isrealtime ? 0 : 1" in stripped
        and "lookahead=barmerge.lookahead_off" in stripped
        and "gaps=barmerge.gaps_off" in stripped
    )
    has_risk_dup = bool(_DUPLICATED_RISK_MATH_RE.search(stripped))
    has_clock = bool(_HAND_ROLLED_CLOCK_RE.search(stripped))
    raw_ign_exprs = _RAW_IGNITION_LINE_RE.findall(stripped)
    mtf_delays_ignition = any(
        bool(_LAGGING_MTF_HARD_GATE_RE.search(expr)) for expr in raw_ign_exprs
    )
    alert_count = len(re.findall(r"(?m)^\s*alertcondition\s*\(", stripped))

    passes = (
        is_v6
        and loc < max_loc
        and plot_slots <= max_plot_slots
        and plot_slots <= TV_HARD_PLOT_SLOT_LIMIT
        and req_calls <= TV_HARD_REQUEST_CALL_LIMIT
        and bool(imports_found)
        and not unused
        and not unverified
        and not unverified_calls
        and not missing_screener
        and not has_lookahead_on
        and not has_1t
        and not has_varip
        and has_confirmed
        and has_two_idx
        and not mtf_delays_ignition
        and not has_risk_dup
        and not has_clock
        and alert_count == 3
    )

    try:
        rel_display = pine_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_display = pine_path.as_posix()

    return PineCompanionAuditResult(
        script_path=rel_display,
        script_sha256=digest,
        loc=loc,
        max_loc=max_loc,
        plot_slots=plot_slots,
        max_plot_slots=max_plot_slots,
        request_calls=req_calls,
        is_pine_v6=is_v6,
        imports_found=imports_found,
        admitted_on_main_imports=tuple(admitted_on_main),
        gated_upgrade_imports=tuple(gated_upgrade),
        unused_imports=tuple(unused),
        unverified_imports=tuple(unverified),
        unverified_library_calls=tuple(unverified_calls),
        screener_plot_titles=screener_titles,
        missing_screener_columns=missing_screener,
        has_lookahead_on=has_lookahead_on,
        has_1t_tick_request=has_1t,
        has_varip=has_varip,
        has_barstate_isconfirmed=has_confirmed,
        has_two_index_htf_idiom=has_two_idx,
        mtf_delays_ignition=mtf_delays_ignition,
        has_duplicated_risk_math=has_risk_dup,
        has_hand_rolled_clock=has_clock,
        alertcondition_count=alert_count,
        passes_v2_contract=passes,
    )


def _build_library_registries(
    admitted_set: AbstractSet[str],
) -> tuple[tuple[TvLibraryAdmissionEntry, ...], tuple[TvLibraryAdmissionEntry, ...]]:
    specs: tuple[
        tuple[str, Literal["TradingView", "PineCoders"], int, str, int, tuple[str, ...], str, str],
        ...,
    ] = (
        (
            "TradingView/ta/10",
            "TradingView",
            10,
            "2025-04-24",
            47,
            ("relativeVolume", "requestVolumeDelta"),
            "Active main-branch Pine v6 companion RVOL@Time & intrabar volume delta",
            "https://www.tradingview.com/script/BICzyhq0-ta/",
        ),
        (
            "TradingView/TechnicalRating/3",
            "TradingView",
            3,
            "2024-11-29",
            3,
            ("calcRatingAll", "ratingStatus"),
            "26-component MA + Oscillator consensus matching STD;Technical%1Ratings",
            "https://www.tradingview.com/script/jDWyb5PG-TechnicalRating/",
        ),
        (
            "TradingView/ta/14",
            "TradingView",
            14,
            "2026-08-04",
            57,
            ("relativeVolume", "requestVolumeDelta", "er", "kama"),
            ("V2 companion (+10 exports vs v10: er Efficiency Ratio + kama adaptive baseline)"),
            "https://www.tradingview.com/script/BICzyhq0-ta/",
        ),
        (
            "TradingView/RelativeValue/3",
            "TradingView",
            3,
            "2024-11-26",
            3,
            ("calcCumulativeSeries", "averageAtTime"),
            "Time-of-day normalized cumulative dollar volume & Track 1/2 liquidity segmentation",
            "https://www.tradingview.com/script/cZnSLls2-RelativeValue/",
        ),
        (
            "PineCoders/Time/5",
            "PineCoders",
            5,
            "2025-03-26",
            3,
            ("formattedNoOfPeriods",),
            "Display-only signal-age formatting on Reference Card (zero varip on causal path)",
            "https://www.tradingview.com/u/PineCoders/",
        ),
    )

    admitted_entries: list[TvLibraryAdmissionEntry] = []
    gated_entries: list[TvLibraryAdmissionEntry] = []
    for lib_id, ns, ver, rel_date, exp_cnt, used_fns, role, url in specs:
        status = classify_library_admission(lib_id, admitted_set)
        entry = TvLibraryAdmissionEntry(
            library_id=lib_id,
            namespace=ns,
            version=ver,
            release_date=rel_date,
            exports_count=exp_cnt,
            verified_functions_used=used_fns,
            admission_status=status,
            admitted_in_repo_upstream_map=(status == "ADMITTED_ON_MAIN"),
            role=role,
            citation_url=url,
        )
        if status == "ADMITTED_ON_MAIN":
            admitted_entries.append(entry)
        else:
            gated_entries.append(entry)
    return tuple(admitted_entries), tuple(gated_entries)


def _shared_zero_self_invent_panes(
    track_label: str, min_rvol: str, companion_plot_slots: int
) -> tuple[TvPaneIndicatorSpec, ...]:
    return (
        TvPaneIndicatorSpec(
            pane_index=0,
            pane_name="Price Canvas",
            indicator_id="STD;VWAP",
            source_kind="OFFICIAL_TV_BUILTIN",
            custom_plot_slots=0,
            parameters={"anchor": "Session", "bands": "+/-1sigma, +/-2sigma"},
            role="Session VWAP & anti-chase deviation bands",
            causal_guarantee="Native bar-causal session VWAP",
        ),
        TvPaneIndicatorSpec(
            pane_index=0,
            pane_name="Price Canvas",
            indicator_id="Session Volume Profile (SVP)",
            source_kind="OFFICIAL_TV_BUILTIN",
            custom_plot_slots=0,
            parameters={"value_area_pct": "70", "levels": "POC, VAH, VAL"},
            role="Institutional auction balance & absorption levels",
            causal_guarantee="Official TradingView built-in profile",
        ),
        TvPaneIndicatorSpec(
            pane_index=0,
            pane_name="Price Canvas",
            indicator_id="STD;Supertrend",
            source_kind="OFFICIAL_TV_BUILTIN",
            custom_plot_slots=0,
            parameters={"factor": "3.0", "atr_length": "10"},
            role="Visual trend direction (never overrides risk.py Rule-612 stops)",
            causal_guarantee="Causal ATR trend filter",
        ),
        TvPaneIndicatorSpec(
            pane_index=0,
            pane_name="Price Canvas",
            indicator_id=V2_COMPANION_REL_PATH,
            source_kind="THIN_PURE_UPSTREAM_COMPANION",
            custom_plot_slots=companion_plot_slots,
            parameters={"track_mode": track_label, "min_rvol": min_rvol, "htf_tf": "5"},
            role=(
                "Thin <150-LOC pure-upstream companion "
                "(ta/14 + RelativeValue/3 + TechnicalRating/3 + Time/5)"
            ),
            causal_guarantee="barstate.isconfirmed + two-index lookahead_off HTF + zero varip",
        ),
        TvPaneIndicatorSpec(
            pane_index=1,
            pane_name="Flow & Participation",
            indicator_id="STD;Relative%1Volume%1at%1Time",
            source_kind="OFFICIAL_TV_BUILTIN",
            custom_plot_slots=0,
            parameters={"length": "20", "anchor": "1D", "cumulative": "true"},
            role="Time-of-day cumulative RVOL parity with tvta.relativeVolume(20)",
            causal_guarantee="Eliminates intraday U-shape volume bias",
        ),
        TvPaneIndicatorSpec(
            pane_index=1,
            pane_name="Flow & Participation",
            indicator_id="STD;Volume%1Delta",
            source_kind="OFFICIAL_TV_BUILTIN",
            custom_plot_slots=0,
            parameters={"cumulative_period": "1D"},
            role="Intrabar buying vs selling delta histogram (retires custom CVD proxies)",
            causal_guarantee="Official TradingView intrabar delta",
        ),
        TvPaneIndicatorSpec(
            pane_index=2,
            pane_name="Consensus & Macro",
            indicator_id="STD;Technical%1Ratings",
            source_kind="OFFICIAL_TV_BUILTIN",
            custom_plot_slots=0,
            parameters={"source": "All (14 MAs + Ichimoku + 11 Oscillators)"},
            role="26-component Buy/Sell consensus parity gauge matching tvtr.calcRatingAll()",
            causal_guarantee="Official TradingView consensus built-in",
        ),
        TvPaneIndicatorSpec(
            pane_index=3,
            pane_name="Screener & Native Order Panel",
            indicator_id="TradingView Native Pine Screener + Paper Order Panel",
            source_kind="OFFICIAL_TV_BUILTIN",
            custom_plot_slots=0,
            parameters={"data_window_exports": "5", "semi_auto_confirmed": "false", "qty": "1"},
            role="Whole-universe live TV symbol ranking + human-confirmed paper presets",
            causal_guarantee="Zero 1T requests; display-only with semi_auto_confirmed=false",
        ),
    )


def build_tv_indicator_layout_manifest(
    repo_root: Path | None = None,
) -> TvIndicatorLayoutManifest:
    """Build and verify the complete Wave 38C zero-self-invent TradingView layout manifest."""
    risk_sha = verify_risk_kernel_sha256()
    resolved_root = (
        Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
    )
    admitted_set = load_admitted_tv_libraries(resolved_root)
    admitted_entries, gated_entries = _build_library_registries(admitted_set)

    companion_path = resolved_root / V2_COMPANION_REL_PATH
    v2_audit = audit_pure_upstream_pine_script(companion_path, resolved_root)
    companion_gate: Literal["ADMITTED_ON_MAIN", "GATED_PENDING_UPSTREAM_MAP_BUMP"] = (
        "GATED_PENDING_UPSTREAM_MAP_BUMP" if v2_audit.gated_upgrade_imports else "ADMITTED_ON_MAIN"
    )

    track_layouts = (
        TrackLayoutBlueprint(
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            min_price_usd=10.0,
            min_dollar_vol_usd=15_000_000.0,
            max_spread_bps=18.0,
            native_order_preset_id="TV_PRESET_1_RTH_TRACK1",
            rth_stop_mode="TV_NATIVE_STOP_MARKET (0bp RTH)",
            ext_stop_collar_bps=35,
            companion_script_path=V2_COMPANION_REL_PATH,
            companion_admission_gate=companion_gate,
            panes=_shared_zero_self_invent_panes(
                TRACK_1_TECHNICAL_SECTOR_MID_LARGE, "1.5", v2_audit.plot_slots
            ),
        ),
        TrackLayoutBlueprint(
            track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
            min_price_usd=0.01,
            min_dollar_vol_usd=0.0,
            max_spread_bps=None,
            native_order_preset_id="TV_PRESET_2_RTH_TRACK2",
            rth_stop_mode="TV_NATIVE_STOP_LIMIT_50BP (qty=1 cap, $0.0001 sub-dollar tick)",
            ext_stop_collar_bps=50,
            companion_script_path=V2_COMPANION_REL_PATH,
            companion_admission_gate=companion_gate,
            panes=_shared_zero_self_invent_panes(
                TRACK_2_SMALL_CAP_EARLY_EXTREME, "2.5", v2_audit.plot_slots
            ),
        ),
    )

    return TvIndicatorLayoutManifest(
        governance=SafetyGovernanceContract(risk_kernel_sha256=risk_sha),
        actual_admitted_on_main=admitted_entries,
        gated_v2_upgrade_targets=gated_entries,
        track_layouts=track_layouts,
        screener_columns=get_screener_column_contract(),
        v2_companion_audit=v2_audit,
    )
