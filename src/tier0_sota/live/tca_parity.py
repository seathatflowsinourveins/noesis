"""Shadow-replay live/paper-vs-backtest TCA parity reconciliation loop.

Replays observed Paper Farm fills and causal market tape through real `NautilusTrader v2`
(`BacktestNode` / `BacktestEngine` with `build_sota_fill_and_latency_models`), stratifies
execution drift by `(symbol, session_bucket[PRE/RTH/AFTER/OVN], order_type, leg[LONG/SHORT])`,
emits `tca_parity_reconciliation_manifest.json`, and computes closed-loop calibrated `FillModel`
and `BE+fee` recommendations.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sys
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Final, Literal
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

import pandas_market_calendars as mcal
import polars as pl
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota.discovery import BAR_DURATION_NS
from tier0_sota.engine import (
    TCA_CALIBRATED_COST_BPS_1X,
    TCA_CALIBRATED_COST_BPS_2X,
    build_sota_fill_and_latency_models,
    run_nautilus_catalog_backtest_node,
    run_nautilus_signal_backtest,
)
from tier0_sota.live.compounding_feedback import atomic_write_json
from tier0_sota.live.paper_farm import open_bounded_duckdb

if TYPE_CHECKING:
    from alpaca.trading.models import BaseActivity

TCA_PARITY_MANIFEST_SCHEMA: Final[str] = "tier0.tca-parity-reconciliation-manifest.v1"
TCA_PARITY_MANIFEST_FILENAME: Final[str] = "tca_parity_reconciliation_manifest.json"

SessionBucket = Literal["PRE", "RTH", "AFTER", "OVN"]
OrderTypeBucket = Literal[
    "MARKET",
    "LIMIT",
    "COLLARED_LIMIT",
    "STOP_MARKET",
    "STOP_LIMIT",
    "TRAILING_STOP",
    "OTHER",
]
LegSide = Literal["LONG", "SHORT"]

_SESSION_BUCKETS: Final[tuple[SessionBucket, ...]] = ("PRE", "RTH", "AFTER", "OVN")
_SESSION_SLIPPAGE_MULT: Final[dict[SessionBucket, float]] = {
    "RTH": 1.0,
    "PRE": 1.35,
    "AFTER": 1.45,
    "OVN": 1.75,
}


class TcaParityStratumV1(BaseModel):
    """Stratified live/paper-vs-Nautilus shadow-replay execution drift record."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1)
    session_bucket: SessionBucket
    order_type: OrderTypeBucket
    leg: LegSide
    paper_orders_count: int = Field(ge=0)
    paper_fills_count: int = Field(ge=0)
    sim_fills_count: int = Field(ge=0)
    paper_fill_rate: float
    sim_fill_rate: float
    fill_rate_drift: float
    paper_mean_slippage_bps: float
    sim_mean_slippage_bps: float
    slippage_bps_drift: float
    paper_stop_trigger_rate: float
    sim_stop_trigger_rate: float
    stop_trigger_drift: float
    paper_pnl_bps: float
    sim_pnl_bps: float
    pnl_attribution_drift: float
    notional_usd: float = Field(ge=0.0)
    parity_within_2x_envelope: bool


class FillModelCalibrationRecommendationV1(BaseModel):
    """Closed-loop calibrated FillModel & BE+fee floor recommendations from TCA parity."""

    model_config = ConfigDict(extra="forbid")

    recommended_cost_bps_1x: float = Field(gt=0.0)
    recommended_cost_bps_2x: float = Field(gt=0.0)
    recommended_prob_slippage: float = Field(ge=0.0, le=1.0)
    recommended_prob_fill_on_limit: float = Field(ge=0.0, le=1.0)
    recommended_be_plus_fee_bps_by_session: dict[SessionBucket, float]
    recommended_rth_entry_collar_bps: float = Field(gt=0.0)
    envelope_2x_limit_bps: float = Field(gt=0.0)


class TcaParityReconciliationManifestV1(BaseModel):
    """Auditable Shadow-Replay Live-vs-Backtest TCA Parity manifest contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tier0.tca-parity-reconciliation-manifest.v1"] = (
        TCA_PARITY_MANIFEST_SCHEMA
    )
    compounding_run_id: str = Field(min_length=8)
    generated_at_utc: str
    paper_only: bool = True
    live_execution_enabled: bool = False
    observational_postwall_only: bool = True
    replay_engine: str
    lanes_queried: list[str] = Field(default_factory=list)
    duckdb_errors: list[str] = Field(default_factory=list)
    total_paper_fills: int = Field(ge=0)
    # Fills recorded without a causal arrival quote (NULL shortfall or arrival, or a
    # ``causal_quote_status``): no sample of any cost statistic here, counted on their own.
    unmeasured_paper_fills_excluded: int = Field(default=0, ge=0)
    total_sim_fills: int = Field(ge=0)
    symbols_replayed: list[str] = Field(default_factory=list)
    fill_rate_drift: float
    slippage_bps_drift: float
    stop_trigger_drift: float
    pnl_attribution_drift: float
    realized_notional_weighted_is_bps: float | None = None
    realized_mean_execution_bps: float | None = None
    realized_notional_weighted_execution_bps: float | None = None
    realized_mean_delay_bps: float | None = None
    realized_mean_markout_60s_bps: float | None = None
    adverse_execution_cost_bps: float | None = None
    sim_baseline_cost_bps_1x: float
    sim_baseline_cost_bps_2x: float
    parity_within_2x_envelope: bool
    calibration_manifest_synced: bool = False
    strata: list[TcaParityStratumV1] = Field(default_factory=list)
    by_session_bucket: dict[str, dict[str, Any]] = Field(default_factory=dict)
    by_leg: dict[str, dict[str, Any]] = Field(default_factory=dict)
    recommendations: FillModelCalibrationRecommendationV1
    manifest_path: str | None = None


class ProfitFactorBreakdown(BaseModel):
    """Profits and losses are positive magnitudes. A zero loss leaves PF undefined."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    roundtrip_count: int
    gross_profit_usd: float
    gross_loss_usd: float
    gross_pf: float | None
    total_fees_usd: float
    total_borrow_usd: float
    net_profit_usd: float
    net_loss_usd: float
    net_pf: float | None
    fee_drag_bps: float | None
    order_eligible: Literal[False] = False


class LedgerScope(BaseModel):
    """Expected account and inclusive reporting window, supplied independently of the export."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", revalidate_instances="always"
    )

    account_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    start: AwareDatetime
    end: AwareDatetime


class LedgerReceipt(BaseModel):
    """Trusted exporter's assertion over both complete input sets, including empty sets."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", revalidate_instances="always"
    )

    scope: LedgerScope
    input_digest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    roundtrip_count: int = Field(ge=0)
    activity_count: int = Field(ge=0)
    complete: bool
    captured_at: AwareDatetime

    def require_current(self) -> None:
        """Use the workflow manifest's five-minute freshness budget for the export."""
        age = datetime.now(UTC) - self.captured_at
        if not timedelta(0) <= age <= timedelta(minutes=5):
            raise ValueError("ledger evidence unavailable: stale or future export")


class NetProfitFactorSummary(ProfitFactorBreakdown):
    by_origin: dict[str, ProfitFactorBreakdown]
    input_digest_sha256: str
    scope: LedgerScope | None = None
    activity_count: int = 0
    live_execution_enabled: Literal[False] = False


@dataclass(slots=True)
class _Roundtrip:
    identifier: str
    origin: str
    symbol: str
    side: str
    gross: Decimal
    notional: Decimal | None
    fees: Decimal = Decimal(0)
    borrow: Decimal = Decimal(0)


def _money(raw: object) -> Decimal:
    try:
        amount = Decimal(str(raw))
    except InvalidOperation as exc:
        raise ValueError("invalid USD amount") from exc
    if not amount.is_finite():
        raise ValueError("non-finite USD amount")
    return amount


def _origin(row: Mapping[str, object]) -> str:
    return str(row.get("origin") or row.get("entry_origin") or "").strip()


_FINANCING = {"INT", "INTNRA", "INTTW"}
_COSTS = _FINANCING | {"FEE", "CFEE", "PTC", "PTR", "DIVFEE", "BORROW", "SEC", "TAF"}
# Principal, distributions (including dividend withholding), and corporate actions
# are outside realized trading costs. A cash journal is not evidence of its purpose.
_NON_COSTS = {
    "FILL",
    "ACATC",
    "ACATS",
    "CGD",
    "CSD",
    "CSW",
    "DIV",
    "DIVCGL",
    "DIVCGS",
    "DIVFT",
    "DIVNRA",
    "DIVROC",
    "DIVTW",
    "DIVTXEX",
    "FOPT",
    "JNLS",
    "MA",
    "NC",
    "OPASN",
    "OPCA",
    "OPCSH",
    "OPEXC",
    "OPEXP",
    "OPTRD",
    "OPXRC",
    "REORG",
    "SC",
    "SPIN",
    "SPLIT",
    "SSO",
    "SSP",
}
_SHORT_CHARGE = re.compile(
    r"\b(?:HTB|ETB|locate|(?:hard|easy)[ -]to[ -]borrow|(?:short|stock|share|securities)"
    r"[ -]+(?:borrow(?:ing)?|loan)|borrow[ -]+fee)\b",
    re.IGNORECASE,
)


def _allocate_cost(trades: Sequence[_Roundtrip], row: Mapping[str, object], kind: str) -> None:
    # Cash flows are positive for credits. Explicit costs are negative for reversals.
    if row.get("net_amount") is not None:
        cost = -_money(row["net_amount"])
    else:
        amount = row.get("amount_usd")
        if amount is None:
            amount = row.get("amount")
        if kind == "CFEE" and amount is None and ("net_amount" in row or "qty" in row):
            return  # In-kind fee with no USD cash flow or supplied USD valuation.
        cost = _money(amount)
    if kind == "CFEE" and not cost:
        return
    borrow = kind == "BORROW" or (
        kind in {"FEE", "PTC", "PTR"}
        and bool(_SHORT_CHARGE.search(str(row.get("description") or "")))
    )
    identifier = str(row.get("roundtrip_id") or "")
    origin = _origin(row)
    symbol = str(row.get("symbol") or "").upper()
    matches = [
        t
        for t in trades
        if kind in _FINANCING
        or (
            (not identifier or t.identifier == identifier)
            and (not origin or t.origin == origin)
            and (not symbol or t.symbol == symbol)
            and (not borrow or t.side in {"SELL", "SHORT", "SELL_SHORT", "S"})
        )
    ]
    if not matches:
        raise ValueError("activity cannot be attributed to a realized round trip")
    # Resolve account-level charges pro rata. Assign the remainder exactly once.
    weighted = all(t.notional is not None for t in matches)
    weights = [t.notional if weighted and t.notional is not None else Decimal(1) for t in matches]
    total = sum(weights)
    remainder = cost
    for trade, weight in zip(matches, weights, strict=True):
        share = remainder if trade is matches[-1] else cost * weight / total
        remainder -= share
        if borrow:
            trade.borrow += share
        else:
            trade.fees += share


def _pf_breakdown(trades: Sequence[_Roundtrip]) -> ProfitFactorBreakdown:
    profit = loss = fees = borrow = net_profit = net_loss = notional = Decimal(0)
    for trade in trades:
        profit += max(trade.gross, 0)
        loss += max(-trade.gross, 0)
        fees += trade.fees
        borrow += trade.borrow
        net = trade.gross - trade.fees - trade.borrow
        net_profit += max(net, 0)
        net_loss += max(-net, 0)
        notional += trade.notional or 0
    drag = None
    if notional and all(t.notional is not None for t in trades):
        drag = float((fees + borrow) * 10_000 / notional)
    return ProfitFactorBreakdown(
        roundtrip_count=len(trades),
        gross_profit_usd=float(profit),
        gross_loss_usd=float(loss),
        gross_pf=float(profit / loss) if loss else None,
        total_fees_usd=float(fees),
        total_borrow_usd=float(borrow),
        net_profit_usd=float(net_profit),
        net_loss_usd=float(net_loss),
        net_pf=float(net_profit / net_loss) if net_loss else None,
        fee_drag_bps=drag,
    )


def compute_gross_and_net_profit_factor(
    roundtrips: Sequence[Mapping[str, object]],
    activities: Sequence[Mapping[str, object] | BaseActivity],
    *,
    scope: LedgerScope | None = None,
) -> NetProfitFactorSummary:
    """Reconcile one account/window of pre-charge realized P&L against its activities.

    Use realized_pnl_usd and positive entry notional_usd. Pool INT and its withholding across
    all trades as financing in total_fees_usd. Match other charges by roundtrip_id,
    origin and symbol, limiting stock borrow to shorts. Split pooled costs by notional
    (equally if incomplete). With incomplete or zero notional, drag in bps is unknown.
    Credits reverse costs. Exclude in-kind CFEE without a USD amount from cash P&L.
    """
    trades: list[_Roundtrip] = []
    groups: dict[str, list[_Roundtrip]] = defaultdict(list)
    trade_ids: set[str] = set()
    for row in roundtrips:
        identifier = str(row.get("roundtrip_id") or "")
        if identifier and identifier in trade_ids:
            raise ValueError("duplicate roundtrip_id")
        trade_ids.add(identifier)
        notional = row.get("notional_usd", row.get("entry_notional_usd"))
        trade = _Roundtrip(
            identifier=identifier,
            origin=_origin(row) or "UNKNOWN",
            symbol=str(row.get("symbol") or "").upper(),
            side=str(row.get("side") or row.get("leg") or "").strip().upper(),
            gross=_money(row.get("realized_pnl_usd", row.get("gross_pnl_usd"))),
            notional=_money(notional) if notional is not None else None,
        )
        if trade.notional is not None and trade.notional <= 0:
            raise ValueError("expected positive entry notional")
        trades.append(trade)
        groups[trade.origin].append(trade)

    activity_ids: set[str] = set()
    records = [
        dict(activity) if isinstance(activity, Mapping) else activity.model_dump(mode="json")
        for activity in activities
    ]
    for record in records:
        raw_kind = record.get("activity_type", record.get("type"))
        if not isinstance(raw_kind, str) or not raw_kind.strip():
            raise ValueError("missing activity type")
        kind = raw_kind.strip().upper()
        activity_id = str(record.get("id") or "")
        if activity_id and activity_id in activity_ids:
            raise ValueError("duplicate account activity")
        activity_ids.add(activity_id)
        if kind in _NON_COSTS:
            continue
        if kind not in _COSTS:
            raise ValueError("unclassified account activity requires reconciliation")
        _allocate_cost(trades, record, kind)
    # Bind the submitted ledger, including IDs, without persisting the raw rows in MLflow.
    ledger: dict[str, object] = {
        "roundtrips": [dict(row) for row in roundtrips],
        "activities": records,
    }
    if scope is not None:
        scope = LedgerScope.model_validate(scope)
        if scope.start >= scope.end:
            raise ValueError("invalid ledger window")
        for entry in (*roundtrips, *records):
            account = entry.get("account_id")
            if (
                account is not None
                and hashlib.sha256(str(account).encode()).hexdigest() != scope.account_sha256
            ):
                raise ValueError("account outside ledger scope")
            if entry.get("date") is not None:
                day = date.fromisoformat(str(entry["date"]))
                if not scope.start.date() <= day <= scope.end.date():
                    raise ValueError("date outside ledger scope")
        ledger["scope"] = scope.model_dump(mode="json")
    inputs = json.dumps(
        ledger,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    )
    return NetProfitFactorSummary(
        **_pf_breakdown(trades).model_dump(),
        by_origin={origin: _pf_breakdown(group) for origin, group in groups.items()},
        input_digest_sha256=hashlib.sha256(inputs.encode()).hexdigest(),
        scope=scope,
        activity_count=len(records),
    )


_EVIDENCE_SCHEMA: Final = "tier0.adr0045-evidence.v1"


class Adr0045EvidenceReceipt(BaseModel):
    """Resolve artifact_path relative to mlflow_run_id with MlflowClient."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    mlflow_run_id: str
    experiment_id: str
    tracking_uri: str
    input_digest_sha256: str
    artifact_path: str
    artifact_sha256: str
    ledger_receipt: LedgerReceipt
    schema_version: Literal["tier0.adr0045-evidence.v1"] = _EVIDENCE_SCHEMA
    order_eligible: Literal[False] = False


def _require_native_directory(path: Path) -> None:
    from tier0_sota.live.workflow_manifest import validate_operational_data_root_filesystem

    raw = str(path)
    if raw.startswith("//") or "\\" in raw or urlsplit(raw).scheme or raw != raw.strip():
        raise ValueError("MLflow requires native storage")
    resolved = path.resolve()
    if re.match(r"^/mnt/[a-z](?:/|$)", str(resolved), re.IGNORECASE):
        raise ValueError("MLflow requires native storage")
    mountinfo = Path("/proc/self/mountinfo") if sys.platform == "linux" else None
    check = validate_operational_data_root_filesystem(resolved, mountinfo_path=mountinfo)
    if not check["ok"]:
        raise ValueError(f"MLflow requires native storage: {check['reason']}")


def _require_local_mlflow_uri(uri: str | None, *, artifact: bool = False) -> Path | None:
    """Validate the client hop. A loopback proxy cannot attest its artifact backing."""
    kind = "artifact" if artifact else "tracking"
    error = f"MLflow {kind} URI must be a local path or file URI"
    if not artifact:
        error += " or loopback HTTP(S) URL"
    if not uri or uri != uri.strip() or any(ord(c) < 32 for c in uri):
        raise ValueError(error)
    parts = urlsplit(uri)
    path = unquote(parts.path)
    if "\\" in unquote(uri) or path.startswith("//") or parts.query or parts.fragment:
        raise ValueError(error)
    # MLflow treats these bare names as remote stores, even without a scheme.
    if (
        not parts.scheme
        and not parts.netloc
        and not uri.startswith("//")
        and "://" not in uri
        and uri not in {"databricks", "databricks-uc", "uc"}
    ) or (
        parts.scheme == "file"
        and parts.netloc.lower() in {"", "localhost", "127.0.0.1"}
        and path.startswith("/")
    ):
        from mlflow.utils.file_utils import local_file_uri_to_path

        local = Path(local_file_uri_to_path(uri))
        _require_native_directory(local)
        return local
    if (
        not artifact
        and parts.scheme in {"http", "https"}
        and parts.hostname in {"localhost", "127.0.0.1"}
        and parts.username is None
        and parts.port != 0
        and not parts.netloc.endswith(":")
    ):
        return None
    raise ValueError(error)


def log_adr0045_mlflow_evidence(
    summary: NetProfitFactorSummary,
    *,
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    artifact_dir: Path,
    ledger_receipt: LedgerReceipt | None = None,
) -> Adr0045EvidenceReceipt:
    """Log advisory evidence without changing the process-wide active run or experiment.

    MLflow 3.18 requires MLFLOW_ALLOW_FILE_STORE=true for file tracking. Undefined
    metrics remain JSON null and are omitted from the numeric time series.
    Supply a separate complete export receipt for the scoped ledger. Its capture
    time attests to extraction freshness, not the age of the historical trades.
    """
    if not tracking_uri.strip() or not experiment_name.strip() or not run_name.strip():
        raise ValueError("explicit tracking URI, experiment and run names required")
    tracker = _require_local_mlflow_uri(tracking_uri)
    _require_native_directory(artifact_dir)
    if ledger_receipt is None or summary.scope is None:
        raise ValueError("ledger evidence unavailable: missing receipt or scope")
    ledger_receipt = LedgerReceipt.model_validate(ledger_receipt)
    ledger_receipt.require_current()
    if (
        not ledger_receipt.complete
        or ledger_receipt.scope != summary.scope
        or ledger_receipt.input_digest_sha256 != summary.input_digest_sha256
        or ledger_receipt.roundtrip_count != summary.roundtrip_count
        or ledger_receipt.activity_count != summary.activity_count
        or not summary.scope.start < summary.scope.end <= ledger_receipt.captured_at
    ):
        raise ValueError("ledger evidence unavailable: incomplete or mismatched receipt")
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment = client.get_experiment(client.create_experiment(experiment_name))
    if experiment.lifecycle_stage != "active":
        raise ValueError("cannot log evidence to a deleted MLflow experiment")
    experiment_id = experiment.experiment_id
    if tracker is not None:
        _require_native_directory(tracker / experiment_id)
    _require_local_mlflow_uri(experiment.artifact_location, artifact=True)
    payload = {
        "schema_version": _EVIDENCE_SCHEMA,
        "experiment_id": experiment_id,
        "tracking_uri": tracking_uri,
        "input_digest_sha256": summary.input_digest_sha256,
        "summary": summary.model_dump(mode="json"),
        "ledger_receipt": ledger_receipt.model_dump(mode="json"),
        "live_execution_enabled": False,
        "order_eligible": False,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=artifact_dir) as staging:
        staged = Path(staging) / "evidence.json"
        atomic_write_json(staged, payload, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(staged.read_bytes()).hexdigest()
        path = staged.replace(artifact_dir / f"adr0045-{digest}.json")

    run = client.create_run(
        experiment_id,
        run_name=run_name,
        tags={
            "schema_version": _EVIDENCE_SCHEMA,
            "artifact_sha256": digest,
            "input_digest_sha256": summary.input_digest_sha256,
            "order_eligible": "false",
        },
    )
    run_id = run.info.run_id
    try:
        _require_local_mlflow_uri(run.info.artifact_uri, artifact=True)
        metrics = {
            "gross_pf": summary.gross_pf,
            "net_pf": summary.net_pf,
            "fee_drag_bps": summary.fee_drag_bps,
            "roundtrip_count": summary.roundtrip_count,
        }
        for key, value in metrics.items():
            if value is not None:
                client.log_metric(run_id, key, float(value), synchronous=True)
        client.log_artifact(run_id, str(path))
        with TemporaryDirectory(dir=artifact_dir) as destination:
            downloaded = client.download_artifacts(run_id, path.name, dst_path=destination)
            if hashlib.sha256(Path(downloaded).read_bytes()).hexdigest() != digest:
                raise ValueError("MLflow artifact digest mismatch")
        ledger_receipt.require_current()
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return Adr0045EvidenceReceipt(
        mlflow_run_id=run_id,
        experiment_id=experiment_id,
        tracking_uri=tracking_uri,
        input_digest_sha256=summary.input_digest_sha256,
        artifact_path=path.name,
        artifact_sha256=digest,
        ledger_receipt=ledger_receipt,
    )


def normalize_session_bucket(raw: Any) -> SessionBucket:
    """Normalize broker/engine session labels to canonical `PRE | RTH | AFTER | OVN`."""
    tok = str(raw or "RTH").strip().upper()
    if tok in {"PRE", "PRE_MARKET", "PREMARKET"} or "PRE" in tok:
        return "PRE"
    if tok in {"AFTER", "AFTER_HOURS", "AFTERHOURS", "POST", "POST_MARKET"} or "AFTER" in tok:
        return "AFTER"
    if tok in {"OVN", "OVERNIGHT", "BOATS", "NIGHT"} or "OVN" in tok or "OVERNIGHT" in tok:
        return "OVN"
    return "RTH"


def normalize_order_type(raw_mode: Any, raw_route: Any = None) -> OrderTypeBucket:
    """Map TCA order/stop/route descriptors to canonical `OrderTypeBucket`."""
    combined = f"{raw_mode or ''} {raw_route or ''}".strip().upper()
    if "TRAILING" in combined:
        return "TRAILING_STOP"
    if "STOP_LIMIT" in combined or "COLLARED_STOP" in combined:
        return "STOP_LIMIT"
    if "STOP_MARKET" in combined or "NATIVE_STOP" in combined:
        return "STOP_MARKET"
    if "COLLARED" in combined or "OTO" in combined:
        return "COLLARED_LIMIT"
    if "LIMIT" in combined:
        return "LIMIT"
    if "MARKET" in combined or "MKT" in combined:
        return "MARKET"
    return "OTHER"


def normalize_leg_side(raw_side: Any) -> LegSide:
    """Normalize order side/leg into `LONG` or `SHORT`."""
    tok = str(raw_side or "BUY").strip().upper()
    if tok in {"SELL", "SHORT", "SELL_SHORT", "S"} or "SHORT" in tok:
        return "SHORT"
    return "LONG"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _parse_ts_ns(raw_ts: Any, fallback_idx: int) -> int:
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        v = int(raw_ts)
        return v if v > 10**15 else v * 1_000_000_000
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return int(dt.astimezone(UTC).timestamp() * 1_000_000_000)
        except ValueError:
            pass
    # Deterministic fallback anchored inside pre-wall RTH window
    base_ns = int(datetime(2026, 10, 14, 14, 0, tzinfo=UTC).timestamp() * 1_000_000_000)
    return base_ns + fallback_idx * BAR_DURATION_NS


def _is_unmeasured_tca_row(row: Mapping[str, Any]) -> bool:
    """True for a fill recorded without a causal arrival quote: it measured no cost.

    Such a row has a NULL (absent or non-finite) implementation shortfall, a NULL arrival price,
    or a ``causal_quote_status`` (``MISSING_CAUSAL_QUOTE_AFTER_GRACE``). It is a real fill, but
    no sample of any shortfall, execution or delay statistic: read as ``0.0`` it would pull every
    mean toward zero cost and count as a measured fill.
    """
    raw_is = row.get("implementation_shortfall_bps")
    if raw_is is None or isinstance(raw_is, bool):
        return True
    try:
        if not math.isfinite(float(raw_is)):
            return True
    except (TypeError, ValueError):
        return True
    if "arrival_price" in row and row.get("arrival_price") is None:
        return True
    return bool(str(row.get("causal_quote_status") or "").strip())


def _split_measured_tca_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """``(measured rows, count of unmeasured rows)``; see ``_is_unmeasured_tca_row``."""
    measured = [dict(r) for r in rows if not _is_unmeasured_tca_row(r)]
    return measured, len(rows) - len(measured)


def _load_measured_paper_fills_from_duckdb(
    manifests_dir: Path,
) -> tuple[list[dict[str, Any]], list[str], list[str], int]:
    """The measured `paper_tca_fills` rows of every `paper_lane_*.duckdb` file (read-only).

    Returns ``(measured rows, lanes queried, errors, count of unmeasured rows)``. A fill recorded
    without a causal arrival quote is left out (``_is_unmeasured_tca_row``) and only counted, so
    no calibration reader ever turns its NULL cost figures into a zero-cost sample.
    """
    fills, lanes_queried, errors = _read_paper_tca_rows_from_duckdb(manifests_dir)
    measured, unmeasured = _split_measured_tca_rows(fills)
    return measured, lanes_queried, errors, unmeasured


def _read_paper_tca_rows_from_duckdb(
    manifests_dir: Path,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Read every `paper_tca_fills` row from isolated `paper_lane_*.duckdb` files (read-only)."""
    duckdb_files = (
        sorted(manifests_dir.glob("paper_lane_*.duckdb")) if manifests_dir.is_dir() else []
    )
    fills: list[dict[str, Any]] = []
    lanes_queried: list[str] = []
    errors: list[str] = []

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
                if "paper_tca_fills" not in tables:
                    continue
                cur = con.execute("SELECT * FROM paper_tca_fills")
                cols = [str(d[0]).lower() for d in (cur.description or ())]
                for row in cur.fetchall():
                    rec = dict(zip(cols, row, strict=True))
                    rec.setdefault("account", db_path.stem)
                    fills.append(rec)
            finally:
                con.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{db_path.name}:{type(exc).__name__}")
    return fills, lanes_queried, errors


def _build_replay_bars_for_symbol(
    symbol: str,
    sym_fills: Sequence[dict[str, Any]],
) -> tuple[pl.DataFrame, dict[int, int]]:
    """Build a strictly causal 1-min OHLCV tape frame from observed fill/arrival/horizon quotes."""
    ordered = sorted(sym_fills, key=lambda r: int(r["ts_ns"]))
    first_ts = int(ordered[0]["ts_ns"])
    # Align to 1-min grid and include lead-in + follow-through bars for Nautilus matching
    bar0 = (first_ts // BAR_DURATION_NS) * BAR_DURATION_NS - 5 * BAR_DURATION_NS
    anchor_px = max(
        1.0, _safe_float(ordered[0].get("arrival_price") or ordered[0].get("fill_price"), 100.0)
    )

    bar_prices: dict[int, list[float]] = {}
    signals_by_ts: dict[int, int] = {}

    for idx, fill in enumerate(ordered):
        t_bar = (int(fill["ts_ns"]) // BAR_DURATION_NS) * BAR_DURATION_NS
        if t_bar <= bar0 + 2 * BAR_DURATION_NS:
            t_bar = bar0 + (3 + idx * 3) * BAR_DURATION_NS
        arr_px = max(0.01, _safe_float(fill.get("arrival_price"), anchor_px))
        fill_px = max(0.01, _safe_float(fill.get("fill_price"), arr_px))
        hor_px = max(0.01, _safe_float(fill.get("horizon_price"), fill_px))
        bar_prices.setdefault(t_bar, []).extend([arr_px, fill_px])
        bar_prices.setdefault(t_bar + BAR_DURATION_NS, []).extend([fill_px, hor_px])
        bar_prices.setdefault(t_bar + 2 * BAR_DURATION_NS, []).append(hor_px)
        sig_dir = 1 if fill["leg"] == "LONG" else -1
        signals_by_ts[t_bar + BAR_DURATION_NS] = sig_dir

    last_bar = max(bar_prices.keys(), default=bar0 + 20 * BAR_DURATION_NS) + 5 * BAR_DURATION_NS
    n_steps = min(480, max(24, int((last_bar - bar0) // BAR_DURATION_NS) + 1))

    rows: list[dict[str, Any]] = []
    cur_px = anchor_px
    for step in range(n_steps):
        t_ns = bar0 + step * BAR_DURATION_NS
        pts = bar_prices.get(t_ns)
        if pts:
            o_px = cur_px
            c_px = float(pts[-1])
            h_px = max([o_px, c_px, *pts]) * 1.001
            l_px = max(0.01, min([o_px, c_px, *pts]) * 0.999)
            cur_px = c_px
        else:
            o_px = cur_px
            c_px = cur_px
            h_px = cur_px * 1.0005
            l_px = max(0.01, cur_px * 0.9995)
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t_ns,
                "t_close_ns": t_ns + BAR_DURATION_NS,
                "o": float(o_px),
                "h": float(h_px),
                "l": float(l_px),
                "c": float(c_px),
                "v": 50_000.0,
            }
        )
    return pl.DataFrame(rows), signals_by_ts


def _replay_symbol_in_nautilus(
    symbol: str,
    sym_fills: Sequence[dict[str, Any]],
    *,
    cost_bps_per_side: Decimal,
    catalog_dir: Path | None,
    tape_bars: pl.DataFrame | None,
    enable_default_sim_modules: bool,
) -> tuple[dict[str, Any], str]:
    """Replay one symbol's shadow tape through NautilusTrader v2 (`BacktestNode`/`Engine`)."""
    bars_df, signals_by_ts = (
        (tape_bars, {int(r["ts_ns"]): (1 if r["leg"] == "LONG" else -1) for r in sym_fills})
        if tape_bars is not None and tape_bars.height >= 8
        else _build_replay_bars_for_symbol(symbol, sym_fills)
    )

    if catalog_dir is not None and catalog_dir.is_dir():
        bar_data_dir = catalog_dir / "data" / "bar"
        has_sym_catalog = bar_data_dir.is_dir() and any(
            symbol.upper() in p.name.upper() for p in bar_data_dir.iterdir()
        )
        if has_sym_catalog:
            try:
                node_res = run_nautilus_catalog_backtest_node(
                    catalog_dir=catalog_dir,
                    symbols=[symbol],
                    signals_by_symbol={symbol: signals_by_ts},
                    cost_bps_per_side=cost_bps_per_side,
                    enable_default_sim_modules=enable_default_sim_modules,
                    strategy_kwargs={"auto_reverse": False, "auto_reentry": False},
                    allow_observational_postwall_replay=True,
                )
                fills_total = int(node_res.get("fills_total") or 0)
                stops_attached = int(node_res.get("stops_attached") or 0)
                trade_rets = list(node_res.get("trade_returns") or ())
                mean_pnl_bps = (
                    (sum(float(x) for x in trade_rets) / len(trade_rets)) * 10_000.0
                    if trade_rets
                    else 0.0
                )
                return (
                    {
                        "sim_fills_total": fills_total,
                        "sim_orders_submitted": max(1, len(signals_by_ts)),
                        "sim_fill_rate": min(1.0, fills_total / max(1, len(signals_by_ts))),
                        "sim_stop_trigger_rate": min(1.0, stops_attached / max(1, fills_total)),
                        "sim_pnl_bps": mean_pnl_bps,
                    },
                    "nautilus_backtest_node",
                )
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "BacktestNode catalog replay unavailable for %s (%s); using BacktestEngine",
                    symbol,
                    type(exc).__name__,
                )

    bt_res = run_nautilus_signal_backtest(
        bars_df,
        signals_by_ts,
        cost_bps_per_side=cost_bps_per_side,
        auto_reverse=False,
        auto_reentry=False,
        enable_default_sim_modules=enable_default_sim_modules,
        allow_observational_postwall_replay=True,
    )
    fills_total = int(bt_res.fills_total)
    stops_attached = int(bt_res.stops_attached)
    trade_rets = list(bt_res.trade_returns)
    mean_pnl_bps = (
        (sum(float(x) for x in trade_rets) / len(trade_rets)) * 10_000.0 if trade_rets else 0.0
    )
    return (
        {
            "sim_fills_total": fills_total,
            "sim_orders_submitted": max(1, len(signals_by_ts)),
            "sim_fill_rate": min(1.0, fills_total / max(1, len(signals_by_ts))),
            "sim_stop_trigger_rate": min(1.0, stops_attached / max(1, fills_total)),
            "sim_pnl_bps": mean_pnl_bps,
        },
        "nautilus_backtest_engine",
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_json(path, payload, sort_keys=True)


def _build_calibration_manifest_payload(
    *,
    raw_fills: Sequence[Mapping[str, Any]],
    normalized_fills: Sequence[Mapping[str, Any]],
    lanes_queried: list[str],
    duckdb_errors: list[str],
    sim_base_1x: float,
    sim_base_2x: float,
    rec_1x: float,
    rec_2x: float,
    overall_within_2x: bool,
    be_fee_by_session: Mapping[SessionBucket, float],
    unmeasured_fills_count: int = 0,
) -> dict[str, Any]:
    """Build ``tier0.tca-calibration-manifest.v1`` payload from observed fills.

    ``raw_fills`` must hold measured fills only; ``unmeasured_fills_count`` reports the fills
    left out for want of a causal arrival quote. With none measured but some left out the
    parity flag is never True: nothing was measured that could be inside the envelope.
    """
    from tier0_sota.live.performance import _DEC_ZERO, _summarize_tca_fill_details, _to_dec

    has_order_or_qty_cols = any("broker_order_id" in r or "filled_qty" in r for r in raw_fills)
    fill_details: list[dict[str, Any]] = []
    is_samples: list[float] = []
    liquid_ge10_samples: list[float] = []
    liquid_ge10_exec_samples: list[float] = []
    liquid_ge10_mk60_samples: list[float] = []

    for idx, (raw, norm) in enumerate(zip(raw_fills, normalized_fills, strict=True)):
        is_f = float(norm["is_bps"])
        exec_f = float(norm["execution_bps"])
        delay_f = float(norm["delay_bps"])
        fpx_f = float(norm["fill_price"])
        is_samples.append(is_f)
        if fpx_f >= 10.0:
            liquid_ge10_samples.append(is_f)
            liquid_ge10_exec_samples.append(exec_f)
            if norm.get("has_markout_60s"):
                liquid_ge10_mk60_samples.append(float(norm["markout_60s_bps"]))
        qty_raw = raw.get("filled_qty")
        fpx_raw = raw.get("fill_price")
        fill_details.append(
            {
                "account": str(raw.get("account") or norm.get("account") or ""),
                "broker_order_id": str(raw.get("broker_order_id") or f"ord-{idx}"),
                "filled_qty": _to_dec(qty_raw) if qty_raw is not None else Decimal("1"),
                "fill_price": _to_dec(fpx_raw) if fpx_raw is not None else _DEC_ZERO,
                "execution_bps": _to_dec(exec_f),
                "delay_bps": _to_dec(delay_f),
                "is_bps": _to_dec(is_f),
            }
        )

    perold = _summarize_tca_fill_details(fill_details)
    realized_mean_is_bps = round(sum(is_samples) / len(is_samples), 4) if is_samples else None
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
    else:
        liq_adverse_exec = max(
            0.0, sum(liquid_ge10_exec_samples) / max(1, len(liquid_ge10_exec_samples))
        )
        liq_mk60_ok = (
            not liquid_ge10_mk60_samples
            or (sum(liquid_ge10_mk60_samples) / len(liquid_ge10_mk60_samples)) >= -sim_base_2x
        )
        liq_not_corrupt = liquid_ge10_mean_is_bps >= -100.0
        if (
            has_order_or_qty_cols
            and liquid_ge10_order_mean_is_bps is not None
            and liquid_ge10_notional_weighted_is_bps is not None
        ):
            liq_not_corrupt = (
                liquid_ge10_order_mean_is_bps >= -100.0
                and liquid_ge10_notional_weighted_is_bps >= -100.0
            )
        liquid_ge10_within_2x = liq_not_corrupt and liq_adverse_exec <= sim_base_2x and liq_mk60_ok

    return {
        "schema_version": "tier0.tca-calibration-manifest.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "lanes_queried": list(lanes_queried),
        "duckdb_tca_rows": len(normalized_fills),
        "unmeasured_tca_rows_excluded": int(unmeasured_fills_count),
        "duckdb_errors": list(duckdb_errors),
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
        "sim_default_cost_bps_1x": sim_base_1x,
        "sim_default_cost_bps_2x": sim_base_2x,
        "recommended_sim_cost_bps_1x": rec_1x,
        "recommended_sim_cost_bps_2x": rec_2x,
        "parity_within_2x_envelope": bool(
            overall_within_2x and (normalized_fills or not unmeasured_fills_count)
        ),
        "be_plus_fee_bps_by_session": dict(be_fee_by_session),
    }


def run_tca_parity_reconciliation(
    manifests_dir: Path,
    *,
    data_root: Path | None = None,
    catalog_dir: Path | None = None,
    sim_cost_bps_1x: Decimal = TCA_CALIBRATED_COST_BPS_1X,
    sim_cost_bps_2x: Decimal = TCA_CALIBRATED_COST_BPS_2X,
    fills_override: Sequence[Mapping[str, Any]] | None = None,
    tape_bars_by_symbol: Mapping[str, pl.DataFrame] | None = None,
    compounding_run_id: str | None = None,
    enable_default_sim_modules: bool = True,
    write_manifest: bool = True,
    sync_calibration_manifest: bool = True,
) -> dict[str, Any]:
    """Execute shadow-replay live/paper-vs-backtest TCA parity reconciliation."""
    run_id = compounding_run_id or str(uuid.uuid4())
    if fills_override is not None:
        override_rows = [dict(r) for r in fills_override]
        lanes_queried = sorted({str(r.get("account") or "override") for r in override_rows})
        raw_fills, unmeasured_fills = _split_measured_tca_rows(override_rows)
        duckdb_errors: list[str] = []
    else:
        raw_fills, lanes_queried, duckdb_errors, unmeasured_fills = (
            _load_measured_paper_fills_from_duckdb(manifests_dir)
        )

    resolved_catalog = catalog_dir
    if resolved_catalog is None and data_root is not None:
        cand_cat = data_root / "nautilus-catalog-sim-lane"
        if cand_cat.is_dir():
            resolved_catalog = cand_cat

    fill_meta_bundle = build_sota_fill_and_latency_models(cost_bps_per_side=sim_cost_bps_1x)
    sim_base_1x = float(sim_cost_bps_1x)
    sim_base_2x = float(sim_cost_bps_2x)
    meta_map = fill_meta_bundle.get("metadata") if isinstance(fill_meta_bundle, Mapping) else {}
    base_prob_slip = _safe_float(
        meta_map.get("prob_slippage") if isinstance(meta_map, Mapping) else None, 0.35
    )
    base_prob_limit = _safe_float(
        meta_map.get("prob_fill_on_limit") if isinstance(meta_map, Mapping) else None, 0.85
    )

    normalized_fills: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_fills):
        sym = str(row.get("symbol") or "UNKNOWN").strip().upper() or "UNKNOWN"
        sess = normalize_session_bucket(row.get("session") or row.get("session_bucket"))
        otype = normalize_order_type(
            row.get("order_type") or row.get("protective_stop_mode"),
            row.get("route"),
        )
        leg = normalize_leg_side(row.get("leg") or row.get("side"))
        order_qty = max(
            1.0, _safe_float(row.get("order_qty"), _safe_float(row.get("filled_qty"), 1.0))
        )
        filled_qty = max(0.0, _safe_float(row.get("filled_qty"), order_qty))
        fill_px = max(0.0, _safe_float(row.get("fill_price"), 100.0))
        arr_px = max(0.0, _safe_float(row.get("arrival_price"), fill_px))
        hor_px = max(0.0, _safe_float(row.get("horizon_price"), fill_px))
        is_bps = _safe_float(row.get("implementation_shortfall_bps"), 0.0)
        has_exec_col = "execution_bps" in row and row.get("execution_bps") is not None
        execution_bps = (
            _safe_float(row.get("execution_bps"), 0.0) if has_exec_col else max(0.0, is_bps)
        )
        has_delay_col = "delay_bps" in row and row.get("delay_bps") is not None
        delay_bps = _safe_float(row.get("delay_bps"), 0.0) if has_delay_col else 0.0
        raw_mk60 = row.get("markout_60s_bps")
        has_mk60_col = raw_mk60 is not None and not isinstance(raw_mk60, bool)
        markout_bps = _safe_float(raw_mk60, 0.0) if has_mk60_col else 0.0
        has_markout_60s = has_mk60_col
        if not has_mk60_col and arr_px > 0.0 and hor_px > 0.0 and hor_px != fill_px:
            direction = 1.0 if leg == "LONG" else -1.0
            markout_bps = direction * ((hor_px - fill_px) / arr_px) * 10_000.0
            has_markout_60s = True
        stop_triggered = bool(
            row.get("stop_triggered")
            or otype in {"STOP_MARKET", "STOP_LIMIT", "TRAILING_STOP"}
            or "STOP" in str(row.get("protective_stop_mode") or "").upper()
        )
        normalized_fills.append(
            {
                "account": str(row.get("account") or ""),
                "symbol": sym,
                "session_bucket": sess,
                "order_type": otype,
                "leg": leg,
                "order_id": str(row.get("broker_order_id") or f"ord-{idx}"),
                "order_qty": order_qty,
                "filled_qty": filled_qty,
                "fill_price": fill_px,
                "arrival_price": arr_px,
                "horizon_price": hor_px,
                "notional_usd": filled_qty * fill_px,
                "is_bps": is_bps,
                "execution_bps": execution_bps,
                "delay_bps": delay_bps,
                "markout_60s_bps": markout_bps,
                "has_markout_60s": has_markout_60s,
                "pnl_bps": markout_bps - is_bps,
                "stop_triggered": stop_triggered,
                "ts_ns": _parse_ts_ns(row.get("ts_utc"), idx),
            }
        )

    fills_by_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in normalized_fills:
        fills_by_symbol[item["symbol"]].append(item)

    sim_by_symbol: dict[str, dict[str, Any]] = {}
    engines_used: set[str] = set()
    for sym in sorted(fills_by_symbol):
        tape_df = tape_bars_by_symbol.get(sym) if tape_bars_by_symbol else None
        sim_rep, eng_name = _replay_symbol_in_nautilus(
            sym,
            fills_by_symbol[sym],
            cost_bps_per_side=sim_cost_bps_1x,
            catalog_dir=resolved_catalog,
            tape_bars=tape_df,
            enable_default_sim_modules=enable_default_sim_modules,
        )
        sim_by_symbol[sym] = sim_rep
        engines_used.add(eng_name)

    if "nautilus_backtest_node" in engines_used:
        replay_engine = "nautilus_backtest_node"
    elif "nautilus_backtest_engine" in engines_used:
        replay_engine = "nautilus_backtest_engine"
    else:
        replay_engine = "no_fills_observed"

    grouped: dict[tuple[str, SessionBucket, OrderTypeBucket, LegSide], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for item in normalized_fills:
        key: tuple[str, SessionBucket, OrderTypeBucket, LegSide] = (
            item["symbol"],
            item["session_bucket"],
            item["order_type"],
            item["leg"],
        )
        grouped[key].append(item)

    strata: list[TcaParityStratumV1] = []
    for (sym, sess, otype, leg), rows in sorted(grouped.items()):
        sim_info = sim_by_symbol.get(sym) or {}
        uniq_orders = {r["order_id"] for r in rows}
        tot_ord_qty = sum(r["order_qty"] for r in rows)
        tot_fill_qty = sum(r["filled_qty"] for r in rows)
        paper_fill_rate = min(1.0, tot_fill_qty / max(1e-9, tot_ord_qty))
        sim_fill_rate = float(sim_info.get("sim_fill_rate", 1.0))

        paper_mean_is = sum(r["is_bps"] for r in rows) / len(rows)
        mean_execution_bps = sum(r["execution_bps"] for r in rows) / len(rows)
        adverse_exec = max(0.0, mean_execution_bps)
        mk60_rows = [r["markout_60s_bps"] for r in rows if r.get("has_markout_60s")]
        mean_mk60 = (sum(mk60_rows) / len(mk60_rows)) if mk60_rows else 0.0
        sim_expected_is = sim_base_1x * _SESSION_SLIPPAGE_MULT[sess]
        slip_drift = paper_mean_is - sim_expected_is

        paper_stop_rate = sum(1 for r in rows if r["stop_triggered"]) / len(rows)
        sim_stop_rate = float(sim_info.get("sim_stop_trigger_rate", 0.0))

        paper_pnl_bps = sum(r["pnl_bps"] for r in rows) / len(rows)
        sim_pnl_bps = float(sim_info.get("sim_pnl_bps", 0.0))

        notional = sum(r["notional_usd"] for r in rows)
        within_2x = (adverse_exec <= sim_base_2x) and (not mk60_rows or mean_mk60 >= -sim_base_2x)

        strata.append(
            TcaParityStratumV1(
                symbol=sym,
                session_bucket=sess,
                order_type=otype,
                leg=leg,
                paper_orders_count=len(uniq_orders),
                paper_fills_count=len(rows),
                sim_fills_count=int(sim_info.get("sim_fills_total", 0)),
                paper_fill_rate=round(paper_fill_rate, 6),
                sim_fill_rate=round(sim_fill_rate, 6),
                fill_rate_drift=round(paper_fill_rate - sim_fill_rate, 6),
                paper_mean_slippage_bps=round(paper_mean_is, 4),
                sim_mean_slippage_bps=round(sim_expected_is, 4),
                slippage_bps_drift=round(slip_drift, 4),
                paper_stop_trigger_rate=round(paper_stop_rate, 6),
                sim_stop_trigger_rate=round(sim_stop_rate, 6),
                stop_trigger_drift=round(paper_stop_rate - sim_stop_rate, 6),
                paper_pnl_bps=round(paper_pnl_bps, 4),
                sim_pnl_bps=round(sim_pnl_bps, 4),
                pnl_attribution_drift=round(paper_pnl_bps - sim_pnl_bps, 4),
                notional_usd=round(notional, 2),
                parity_within_2x_envelope=within_2x,
            )
        )

    total_notional = sum(r["notional_usd"] for r in normalized_fills)
    realized_nw_is: float | None = None
    realized_mean_exec: float | None = None
    realized_nw_exec: float | None = None
    realized_mean_delay: float | None = None
    realized_mean_mk60: float | None = None
    adverse_exec_cost: float | None = None
    if normalized_fills:
        realized_mean_exec = round(
            sum(r["execution_bps"] for r in normalized_fills) / len(normalized_fills), 4
        )
        realized_mean_delay = round(
            sum(r["delay_bps"] for r in normalized_fills) / len(normalized_fills), 4
        )
        mk60_all = [r["markout_60s_bps"] for r in normalized_fills if r.get("has_markout_60s")]
        realized_mean_mk60 = round(sum(mk60_all) / len(mk60_all), 4) if mk60_all else None
        if total_notional > 0.0:
            realized_nw_is = round(
                sum(r["is_bps"] * r["notional_usd"] for r in normalized_fills) / total_notional,
                4,
            )
            realized_nw_exec = round(
                sum(r["execution_bps"] * r["notional_usd"] for r in normalized_fills)
                / total_notional,
                4,
            )
        else:
            realized_nw_is = round(
                sum(r["is_bps"] for r in normalized_fills) / len(normalized_fills),
                4,
            )
            realized_nw_exec = realized_mean_exec
        adverse_exec_cost = round(
            max(0.0, realized_nw_exec if realized_nw_exec is not None else 0.0), 4
        )

    if strata:
        weights = [max(1.0, float(s.paper_fills_count)) for s in strata]
        w_sum = sum(weights)
        agg_fill_drift = round(
            sum(s.fill_rate_drift * w for s, w in zip(strata, weights, strict=True)) / w_sum, 6
        )
        agg_slip_drift = round(
            sum(s.slippage_bps_drift * w for s, w in zip(strata, weights, strict=True)) / w_sum, 4
        )
        agg_stop_drift = round(
            sum(s.stop_trigger_drift * w for s, w in zip(strata, weights, strict=True)) / w_sum, 6
        )
        agg_pnl_drift = round(
            sum(s.pnl_attribution_drift * w for s, w in zip(strata, weights, strict=True)) / w_sum,
            4,
        )
        adverse_nw = max(0.0, realized_nw_exec if realized_nw_exec is not None else 0.0)
        adverse_mean = max(0.0, realized_mean_exec if realized_mean_exec is not None else 0.0)
        mk60_ok = realized_mean_mk60 is None or realized_mean_mk60 >= -sim_base_2x
        overall_within_2x = adverse_nw <= sim_base_2x and adverse_mean <= sim_base_2x and mk60_ok
    else:
        agg_fill_drift = 0.0
        agg_slip_drift = 0.0
        agg_stop_drift = 0.0
        agg_pnl_drift = 0.0
        # No measured fill: an empty ledger has nothing to calibrate against, but fills that
        # measured nothing are never "within the envelope".
        overall_within_2x = unmeasured_fills == 0

    by_session: dict[str, dict[str, Any]] = {}
    be_fee_by_session: dict[SessionBucket, float] = {}
    for sess in _SESSION_BUCKETS:
        s_rows = [s for s in strata if s.session_bucket == sess]
        s_fill_rows = [r for r in normalized_fills if r["session_bucket"] == sess]
        s_mean_exec = (
            sum(r["execution_bps"] for r in s_fill_rows) / len(s_fill_rows) if s_fill_rows else 0.0
        )
        adverse_exec_sess = max(0.0, s_mean_exec)
        if s_rows:
            s_fills = sum(s.paper_fills_count for s in s_rows)
            s_is = sum(s.paper_mean_slippage_bps * s.paper_fills_count for s in s_rows) / max(
                1, s_fills
            )
            s_drift = sum(s.slippage_bps_drift * s.paper_fills_count for s in s_rows) / max(
                1, s_fills
            )
            s_mk60_rows = [r["markout_60s_bps"] for r in s_fill_rows if r.get("has_markout_60s")]
            s_mean_mk60 = round(sum(s_mk60_rows) / len(s_mk60_rows), 4) if s_mk60_rows else None
            by_session[sess] = {
                "strata_count": len(s_rows),
                "paper_fills_count": s_fills,
                "paper_mean_slippage_bps": round(s_is, 4),
                "mean_execution_bps": round(s_mean_exec, 4),
                "adverse_execution_cost_bps": round(adverse_exec_sess, 4),
                "mean_markout_60s_bps": s_mean_mk60,
                "slippage_bps_drift": round(s_drift, 4),
                "parity_within_2x_envelope": all(s.parity_within_2x_envelope for s in s_rows),
            }
            be_fee_by_session[sess] = round(
                min(
                    35.0,
                    max(
                        12.0,
                        2.0 * max(sim_base_1x * _SESSION_SLIPPAGE_MULT[sess], adverse_exec_sess)
                        + 2.0,
                    ),
                ),
                2,
            )
        else:
            be_fee_by_session[sess] = round(
                min(
                    35.0,
                    max(12.0, 2.0 * (sim_base_1x * _SESSION_SLIPPAGE_MULT[sess]) + 2.0),
                ),
                2,
            )

    by_leg: dict[str, dict[str, Any]] = {}
    for leg in ("LONG", "SHORT"):
        l_rows = [s for s in strata if s.leg == leg]
        if l_rows:
            l_fills = sum(s.paper_fills_count for s in l_rows)
            l_is = sum(s.paper_mean_slippage_bps * s.paper_fills_count for s in l_rows) / max(
                1, l_fills
            )
            l_drift = sum(s.slippage_bps_drift * s.paper_fills_count for s in l_rows) / max(
                1, l_fills
            )
            by_leg[leg] = {
                "strata_count": len(l_rows),
                "paper_fills_count": l_fills,
                "paper_mean_slippage_bps": round(l_is, 4),
                "slippage_bps_drift": round(l_drift, 4),
                "parity_within_2x_envelope": all(s.parity_within_2x_envelope for s in l_rows),
            }

    adverse_cost_for_rec = (
        max(0.0, realized_nw_exec)
        if realized_nw_exec is not None
        else (max(0.0, realized_nw_is) if realized_nw_is is not None else 0.0)
    )
    rec_1x = round(max(sim_base_1x, adverse_cost_for_rec), 2)
    rec_2x = round(2.0 * rec_1x, 2)
    rec_prob_slip = round(min(0.95, max(0.15, base_prob_slip + max(0.0, agg_slip_drift) * 0.02)), 4)
    avg_paper_fill_rate = (
        sum(s.paper_fill_rate * s.paper_fills_count for s in strata)
        / max(1, sum(s.paper_fills_count for s in strata))
        if strata
        else base_prob_limit
    )
    rec_prob_limit = round(min(0.98, max(0.35, avg_paper_fill_rate)), 4)
    rec_collar_bps = round(max(5.0, min(25.0, rec_1x * 1.25)), 2)

    recommendations = FillModelCalibrationRecommendationV1(
        recommended_cost_bps_1x=rec_1x,
        recommended_cost_bps_2x=rec_2x,
        recommended_prob_slippage=rec_prob_slip,
        recommended_prob_fill_on_limit=rec_prob_limit,
        recommended_be_plus_fee_bps_by_session=be_fee_by_session,
        recommended_rth_entry_collar_bps=rec_collar_bps,
        envelope_2x_limit_bps=sim_base_2x,
    )

    calibration_synced = False
    if write_manifest and sync_calibration_manifest:
        cal_payload = _build_calibration_manifest_payload(
            raw_fills=raw_fills,
            normalized_fills=normalized_fills,
            lanes_queried=lanes_queried,
            duckdb_errors=duckdb_errors,
            sim_base_1x=sim_base_1x,
            sim_base_2x=sim_base_2x,
            rec_1x=rec_1x,
            rec_2x=rec_2x,
            overall_within_2x=overall_within_2x,
            be_fee_by_session=be_fee_by_session,
            unmeasured_fills_count=unmeasured_fills,
        )
        _write_json_atomic(manifests_dir / "tca_calibration_manifest.json", cal_payload)
        calibration_synced = True

    out_path = manifests_dir / TCA_PARITY_MANIFEST_FILENAME
    manifest = TcaParityReconciliationManifestV1(
        compounding_run_id=run_id,
        generated_at_utc=datetime.now(UTC).isoformat(),
        paper_only=True,
        live_execution_enabled=False,
        observational_postwall_only=True,
        replay_engine=replay_engine,
        lanes_queried=lanes_queried,
        duckdb_errors=duckdb_errors,
        total_paper_fills=len(normalized_fills),
        unmeasured_paper_fills_excluded=unmeasured_fills,
        total_sim_fills=sum(int(v.get("sim_fills_total", 0)) for v in sim_by_symbol.values()),
        symbols_replayed=sorted(sim_by_symbol),
        fill_rate_drift=agg_fill_drift,
        slippage_bps_drift=agg_slip_drift,
        stop_trigger_drift=agg_stop_drift,
        pnl_attribution_drift=agg_pnl_drift,
        realized_notional_weighted_is_bps=realized_nw_is,
        realized_mean_execution_bps=realized_mean_exec,
        realized_notional_weighted_execution_bps=realized_nw_exec,
        realized_mean_delay_bps=realized_mean_delay,
        realized_mean_markout_60s_bps=realized_mean_mk60,
        adverse_execution_cost_bps=adverse_exec_cost,
        sim_baseline_cost_bps_1x=sim_base_1x,
        sim_baseline_cost_bps_2x=sim_base_2x,
        parity_within_2x_envelope=overall_within_2x,
        calibration_manifest_synced=calibration_synced,
        strata=strata,
        by_session_bucket=by_session,
        by_leg=by_leg,
        recommendations=recommendations,
        manifest_path=str(out_path) if write_manifest else None,
    )
    payload = manifest.model_dump(mode="json")
    if write_manifest:
        _write_json_atomic(out_path, payload)
    return payload


CLOSING_INCENTIVE_TCA_BRIDGE_SCHEMA: Final[str] = (
    "tier0.closing-incentive-tca-alert-after-bridge.v1"
)
ADR_0056_MIN_NYSE_SESSIONS: Final[int] = 20
_CLOSING_INCENTIVE_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_SEALED_HOLDOUT_START_DATE: Final[date] = date(2026, 10, 2)
_SEALED_HOLDOUT_END_DATE: Final[date] = date(2026, 10, 15)
_BPS_SCALE: Final[Decimal] = Decimal("10000")
_BPS_QUANT: Final[Decimal] = Decimal("0.000001")
_MIN_TCA_PRICE_USD: Final[Decimal] = Decimal("0.0001")
_MAX_TCA_PRICE_USD: Final[Decimal] = Decimal("1000000")
_TCA_DECIMAL_CONTEXT: Final[Context] = Context(prec=50, rounding=ROUND_HALF_EVEN)
_TCA_CANONICAL_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z][A-Z0-9.\-]{0,14}$")


def _strict_positive_decimal_value(
    value: Any,
    *,
    field_name: str,
    min_value: Decimal | None = None,
    max_value: Decimal | None = None,
) -> Decimal:
    """Strictly convert positive finite numeric input to ``Decimal`` (rejects ``bool``/float)."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} rejects bool")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str) and value.strip() and "_" not in value:
        try:
            dec = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} invalid Decimal: {value!r}") from exc
    else:
        raise ValueError(f"{field_name} requires Decimal, int, or decimal string, got {value!r}")
    if not dec.is_finite() or dec <= Decimal("0"):
        raise ValueError(f"{field_name} must be finite and strictly positive, got {value!r}")
    if min_value is not None and dec < min_value:
        raise ValueError(f"{field_name} below minimum supported bound {min_value}: {value!r}")
    if max_value is not None and dec > max_value:
        raise ValueError(f"{field_name} exceeds maximum supported bound {max_value}: {value!r}")
    return dec


def _assert_outside_dual_sealed_holdout(ts_utc: datetime) -> datetime:
    """Reject naive timestamps and any date inside 2026-10-02..2026-10-15 in UTC or ET."""
    if ts_utc.tzinfo is None or ts_utc.utcoffset() is None:
        raise ValueError("decision_ts_utc must be timezone-aware")
    norm = ts_utc.astimezone(UTC)
    utc_d = norm.date()
    ny_d = norm.astimezone(_CLOSING_INCENTIVE_NY_TZ).date()
    if (
        _SEALED_HOLDOUT_START_DATE <= utc_d <= _SEALED_HOLDOUT_END_DATE
        or _SEALED_HOLDOUT_START_DATE <= ny_d <= _SEALED_HOLDOUT_END_DATE
    ):
        raise ValueError("SEALED_HOLDOUT_WINDOW_REJECTED")
    return norm


def _matches_nyse_closing_window(ts_utc: datetime, session_window: str, schedule: Any) -> bool:
    """Verify ``ts_utc`` falls strictly inside the actual scheduled NYSE window."""
    ny_d = ts_utc.astimezone(_CLOSING_INCENTIVE_NY_TZ).date()
    if ny_d not in schedule:
        return False
    market_close_utc: datetime = schedule[ny_d]
    ah_end_utc = datetime(
        ny_d.year, ny_d.month, ny_d.day, 20, 0, tzinfo=_CLOSING_INCENTIVE_NY_TZ
    ).astimezone(UTC)
    if session_window == "POWER_HOUR":
        return (
            market_close_utc - timedelta(minutes=60)
            <= ts_utc
            < market_close_utc - timedelta(minutes=10)
        )
    if session_window == "MOC_IMBALANCE":
        return market_close_utc - timedelta(minutes=10) <= ts_utc < market_close_utc
    if session_window == "AFTER_HOURS":
        return market_close_utc <= ts_utc < ah_end_utc
    return False


class ClosingIncentiveTcaFillRecord(BaseModel):
    """Exact-Decimal fill record feeding ``alert_after_performance_manifest.json``.

    Requires explicit custody, protection, exchange, and full timestamp provenance
    (``decision_ts_utc <= arrival_ts_utc <= fill_ts_utc``) — zero defaults.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    exchange: Literal["NASDAQ", "NYSE", "AMEX", "ARCA", "BATS", "IEX"]
    designated_account: Literal["ALPACA_PA2"]
    designated_lane_id: Literal["L2_STRUCTURAL_TREND"]
    side: LegSide
    session_window: Literal["POWER_HOUR", "MOC_IMBALANCE", "AFTER_HOURS"]
    decision_ts_utc: AwareDatetime
    arrival_ts_utc: AwareDatetime
    fill_ts_utc: AwareDatetime
    arrival_price: Decimal
    decision_price: Decimal
    fill_price: Decimal
    qty: int = Field(gt=0)
    unprotected_shares_count: Literal[0]
    extended_hours_protected_ratio: Decimal
    paper_only: Literal[True]
    live_execution_enabled: Literal[False]
    semi_auto_confirmed: Literal[False]
    order_eligible: Literal[False]

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, value: str) -> str:
        text = value.strip().upper()
        if not text or not _TCA_CANONICAL_SYMBOL_RE.match(text):
            raise ValueError(f"MALFORMED_SYMBOL_IDENTITY: {value!r}")
        return text

    @field_validator("decision_ts_utc", "arrival_ts_utc", "fill_ts_utc")
    @classmethod
    def _guard_holdout_dual(cls, value: datetime) -> datetime:
        return _assert_outside_dual_sealed_holdout(value)

    @model_validator(mode="after")
    def _validate_causal_ts_order(self) -> ClosingIncentiveTcaFillRecord:
        if not (self.decision_ts_utc <= self.arrival_ts_utc <= self.fill_ts_utc):
            raise ValueError("NON_CAUSAL_TCA_TIMESTAMP_ORDER")
        return self

    @field_validator("arrival_price", "decision_price", "fill_price", mode="before")
    @classmethod
    def _validate_prices(cls, value: Any, info: Any) -> Decimal:
        return _strict_positive_decimal_value(
            value,
            field_name=str(info.field_name),
            min_value=_MIN_TCA_PRICE_USD,
            max_value=_MAX_TCA_PRICE_USD,
        )

    @field_validator("qty", mode="before")
    @classmethod
    def _validate_qty(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("qty must be a strictly positive int")
        return value

    @field_validator("extended_hours_protected_ratio", mode="before")
    @classmethod
    def _validate_protected_ratio(cls, value: Any) -> Decimal:
        dec = _strict_positive_decimal_value(value, field_name="extended_hours_protected_ratio")
        if dec != Decimal("1.0"):
            raise ValueError("extended_hours_protected_ratio must equal Decimal('1.0')")
        return dec


def build_closing_incentive_tca_alert_after_bridge(
    fills: Sequence[ClosingIncentiveTcaFillRecord],
    *,
    min_nyse_sessions: int = ADR_0056_MIN_NYSE_SESSIONS,
) -> dict[str, Any]:
    """Decompose ``mean_exec_bps`` vs ``mean_delay_bps`` for ``alert_after_performance_manifest``.

    Uses exact high-precision ``Decimal`` arithmetic (no runtime ``assert`` guards):
    - ``delay_bps = sign * ((arrival - decision) / decision) * 10_000``
    - ``exec_bps = sign * ((fill - arrival) / decision) * 10_000`` (common decision denominator
      so exact additive identity ``delay_bps + exec_bps == is_bps`` always holds)
    - ``is_bps = sign * ((fill - decision) / decision) * 10_000``
    - ``exec_vs_arrival_bps = sign * ((fill - arrival) / arrival) * 10_000``

    Enforces ``min_nyse_sessions >= 20`` (ADR-0056), dual UTC+ET sealed-holdout refusal
    (``holdout_rows_opened == 0``), and real NYSE schedule window verification (handles holidays
    and early closes such as Black Friday 13:00 ET).
    """
    if isinstance(min_nyse_sessions, bool) or not isinstance(min_nyse_sessions, int):
        raise ValueError("min_nyse_sessions must be strict int")
    if min_nyse_sessions < ADR_0056_MIN_NYSE_SESSIONS:
        raise ValueError(f"min_nyse_sessions must be >= {ADR_0056_MIN_NYSE_SESSIONS}")

    # Revalidate every fill record at the bridge boundary so model_copy(update=...) cannot bypass
    # custody, protection, holdout, price-bound, or causal timestamp invariants.
    validated_fills: list[ClosingIncentiveTcaFillRecord] = [
        ClosingIncentiveTcaFillRecord.model_validate(
            r.model_dump() if isinstance(r, BaseModel) else r
        )
        for r in fills
    ]

    schedule_by_date: dict[date, datetime] = {}
    if validated_fills:
        all_ny_dates: list[date] = []
        for r in validated_fills:
            for ts in (r.decision_ts_utc, r.arrival_ts_utc, r.fill_ts_utc):
                all_ny_dates.append(
                    _assert_outside_dual_sealed_holdout(ts)
                    .astimezone(_CLOSING_INCENTIVE_NY_TZ)
                    .date()
                )
        nyse_cal = mcal.get_calendar("NYSE")
        sched = nyse_cal.schedule(start_date=min(all_ny_dates), end_date=max(all_ny_dates))
        for idx_val, close_ts in zip(
            sched.index,
            sched["market_close"].dt.to_pydatetime(),
            strict=True,
        ):
            schedule_by_date[date.fromisoformat(str(idx_val)[:10])] = close_ts.astimezone(UTC)

    exec_arr_sum = Decimal("0")
    delay_sum = Decimal("0")
    is_sum = Decimal("0")
    verified_fills_count = 0
    unverified_window_fills_count = 0
    nyse_dates: set[date] = set()
    rows_out: list[dict[str, Any]] = []

    with localcontext(_TCA_DECIMAL_CONTEXT.copy()):
        for rec in validated_fills:
            norm_ts = _assert_outside_dual_sealed_holdout(rec.decision_ts_utc)
            norm_arr_ts = _assert_outside_dual_sealed_holdout(rec.arrival_ts_utc)
            norm_fill_ts = _assert_outside_dual_sealed_holdout(rec.fill_ts_utc)
            sign = Decimal("1") if rec.side == "LONG" else Decimal("-1")
            delay_bps = (
                sign * ((rec.arrival_price - rec.decision_price) / rec.decision_price) * _BPS_SCALE
            )
            exec_vs_arrival_bps = (
                sign * ((rec.fill_price - rec.arrival_price) / rec.arrival_price) * _BPS_SCALE
            )
            is_bps = (
                sign * ((rec.fill_price - rec.decision_price) / rec.decision_price) * _BPS_SCALE
            )
            # Exact additive residual allocation: delay_q + exec_q == is_q identically.
            is_q = is_bps.quantize(_BPS_QUANT)
            delay_q = delay_bps.quantize(_BPS_QUANT)
            exec_q = is_q - delay_q
            ny_d = norm_ts.astimezone(_CLOSING_INCENTIVE_NY_TZ).date()
            fill_ny_d = norm_fill_ts.astimezone(_CLOSING_INCENTIVE_NY_TZ).date()
            window_verified = (
                ny_d == fill_ny_d
                and _matches_nyse_closing_window(norm_ts, rec.session_window, schedule_by_date)
                and _matches_nyse_closing_window(norm_fill_ts, rec.session_window, schedule_by_date)
            )
            if window_verified:
                verified_fills_count += 1
                exec_arr_sum += exec_vs_arrival_bps
                delay_sum += delay_bps
                is_sum += is_bps
                nyse_dates.add(ny_d)
            else:
                unverified_window_fills_count += 1
            rows_out.append(
                {
                    "symbol": rec.symbol,
                    "exchange": rec.exchange,
                    "side": rec.side,
                    "session_window": rec.session_window,
                    "session_window_verified": window_verified,
                    "decision_ts_utc": norm_ts.isoformat(),
                    "arrival_ts_utc": norm_arr_ts.isoformat(),
                    "fill_ts_utc": norm_fill_ts.isoformat(),
                    "nyse_session_date_et": ny_d.isoformat(),
                    "qty": rec.qty,
                    "exec_bps": str(exec_q),
                    "exec_vs_arrival_bps": str(exec_vs_arrival_bps.quantize(_BPS_QUANT)),
                    "delay_bps": str(delay_q),
                    "is_bps": str(is_q),
                }
            )

        n = len(rows_out)
        v_count_d = Decimal(verified_fills_count)
        mean_is = (
            (is_sum / v_count_d).quantize(_BPS_QUANT)
            if verified_fills_count
            else Decimal("0.000000")
        )
        mean_delay = (
            (delay_sum / v_count_d).quantize(_BPS_QUANT)
            if verified_fills_count
            else Decimal("0.000000")
        )
        mean_exec = mean_is - mean_delay
        mean_exec_arr = (
            (exec_arr_sum / v_count_d).quantize(_BPS_QUANT)
            if verified_fills_count
            else Decimal("0.000000")
        )
    sessions_observed = len(nyse_dates)

    core_doc: dict[str, Any] = {
        "schema_version": CLOSING_INCENTIVE_TCA_BRIDGE_SCHEMA,
        "designated_account": "ALPACA_PA2",
        "designated_lane_id": "L2_STRUCTURAL_TREND",
        "fills_count": n,
        "verified_fills_count": verified_fills_count,
        "unverified_window_fills_count": unverified_window_fills_count,
        "mean_exec_bps": str(mean_exec),
        "mean_exec_vs_arrival_bps": str(mean_exec_arr),
        "mean_delay_bps": str(mean_delay),
        "mean_is_bps": str(mean_is),
        "nyse_sessions_observed": sessions_observed,
        "min_nyse_sessions": min_nyse_sessions,
        "nyse_session_progress": f"{sessions_observed}/{min_nyse_sessions}",
        "optuna_unlock_session_gate_met": sessions_observed >= min_nyse_sessions,
        "holdout_rows_opened": 0,
        "unprotected_shares_count": 0,
        "extended_hours_protected_ratio": "1.0",
        "paper_only": True,
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "order_eligible": False,
        "fills": rows_out,
    }
    digest = hashlib.sha256(
        json.dumps(
            core_doc,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return {**core_doc, "payload_sha256": digest}
