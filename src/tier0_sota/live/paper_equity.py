"""Record-only evidence for a PAPER sizing decision. No account identifiers leave the lane."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any


@dataclass(frozen=True, slots=True)
class PaperEquity:
    lane: str
    venue: str
    amount: Decimal
    observed_at: datetime | None = None
    source: str = "UNVERIFIED_PLACEHOLDER_DEFAULT"

    def age(self, now: datetime) -> float | None:
        return (now - self.observed_at).total_seconds() if self.observed_at else None

    def sizing(
        self,
        now: datetime,
        entry: Decimal,
        stop: Decimal,
        risk_pct: Decimal,
        notional_pct: Decimal,
        qty: int,
        *,
        feedback_mult: Decimal = Decimal(1),
        cap: str | None = None,
    ) -> dict[str, Any]:
        """Explain the kernel inputs and the actual final quantity, never determine it here."""
        age = self.age(now)
        observed = age is not None
        freshness = "UNVERIFIED_PLACEHOLDER_DEFAULT"
        if age is not None:
            freshness = (
                "FRESH_BROKER_OBSERVED" if 0 <= age <= 300 else "STALE_RETAINED_BROKER_EQUITY"
            )
        distance = abs(entry - stop)
        raw_risk = self.amount * risk_pct / distance if distance else Decimal(0)
        raw_notional = self.amount * notional_pct / entry
        risk, notional = int(raw_risk), int(raw_notional)
        pre_cap = min(risk, notional)
        if qty < pre_cap:
            binding = f"CAP_BOUND:{cap or 'entry_plan'}"
        elif qty == 0:
            binding = "FLOORED_TO_ZERO"
        elif risk == notional:
            binding = "RISK_AND_NOTIONAL_TIED"
        else:
            binding = "RISK_BOUND" if risk < notional else "NOTIONAL_BOUND"
        stamp = self.observed_at.isoformat() if self.observed_at else None
        return {
            "equity_lane": self.lane,
            "equity_venue": self.venue,
            "equity_basis_source": self.source,
            "broker_equity_observed_at_utc": stamp,
            **({"probe_checked_at_utc": stamp} if self.venue == "IBKR_PAPER_4002" else {}),
            "equity_observation_age_secs": age,
            "equity_freshness_status": freshness,
            "broker_observed_equity_usd": str(self.amount) if observed else None,
            "attribution_adjusted_equity_usd": None,
            "equity_valuation_basis": "BROKER_MTM_NET_LIQUIDATION" if observed else None,
            "broker_unrealized_pnl_usd": None,
            "broker_realized_only_equity_est_usd": None,
            "mtm_valuation_status": "MTM_COMPONENTS_UNOBSERVED",
            "equity_cost_coverage_status": "COSTS_PARTIAL_OR_UNAVAILABLE",
            "unbilled_cost_adjustment_usd": None,
            "cost_already_in_broker_equity": None,
            "cost_unavailable_reasons": ["BROKER_COST_BREAKDOWN_UNOBSERVED"],
            "external_cashflow_status": "EXTERNAL_CASHFLOW_UNOBSERVED",
            "net_external_cashflow_usd": None,
            "trading_reinvested_delta_usd": None,
            "sizing_equity_usd": str(self.amount),
            "entry_price": str(entry),
            "stop_price": str(stop),
            "stop_distance_usd": str(distance),
            "risk_per_trade_pct": str(risk_pct),
            "max_notional_pct": str(notional_pct),
            "feedback_notional_mult": str(feedback_mult),
            "raw_risk_shares": str(raw_risk),
            "raw_notional_shares": str(raw_notional),
            "floored_risk_shares": risk,
            "floored_notional_shares": notional,
            "pre_cap_qty": pre_cap,
            "sizing_binding_constraint": binding,
            "post_cap_final_qty": qty,
        }
