"""Item 862, V1: on PAPER the adverse-selection watch records and refuses nothing.

Simulated brokers and made-up figures only. The supervisor cases run ``run_execution`` itself,
on PAPER and on LIVE, with a watch file that names at least one leg of the entry.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests import test_live_tiers as tiers
from tests import test_paper_lane_strategy_assignment as strategy
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_SKIP = "ADVERSE_SELECTION_WATCH_NO_STRUCTURAL_TRIGGER"
_GATE = "ADVERSE_SELECTION_NO_TRIGGER"
_SOURCE, _TARGET = (pf.ADVERSE_WATCH_OBSERVED + leg for leg in ("SOURCE", "TARGET"))
_PRICED_SOURCE, _PRICED_TARGET = (pf.ADVERSE_WATCH_PRICED + leg for leg in ("SOURCE", "TARGET"))
_TRIGGERS = ("avwap_reclaim", "reversal_confirmed", "oversold_climax_confirmed", "peak_confirmed")
_NOW = {
    "RTH": datetime(2026, 12, 16, 15, 30, tzinfo=UTC),
    "PRE_MARKET": datetime(2026, 12, 16, 12, 0, tzinfo=UTC),
    "AFTER_HOURS": datetime(2026, 12, 16, 22, 0, tzinfo=UTC),
    "OVERNIGHT": datetime(2026, 12, 4, 3, 0, tzinfo=UTC),
}
# Route, and the watched symbols: NVDA is the source of all, NVDS the inverse target.
_ROUTES: dict[str, tuple[str, set[str]]] = {
    "long": ("long", {"NVDA"}),
    "short": ("short", {"NVDA"}),
    "inverse source": ("inverse", {"NVDA"}),
    "inverse target": ("inverse", {"NVDS"}),
    "inverse both": ("inverse", {"NVDA", "NVDS"}),
}
_CASES = [
    (case, session)
    for case in _ROUTES
    for session in _NOW
    if (case, session) != ("short", "OVERNIGHT")  # No direct short overnight on Alpaca.
]


def _rows(
    route: str, session: str, now: datetime, **source: Any
) -> tuple[dict[str, dict[str, Any]], int]:
    row = {
        "symbol": "NVDA",
        "extreme_mover_eligible": True,
        "side": "BUY" if route == "long" else "SELL",
        "session": session,
        "bar_close_utc": now.isoformat(),
        "natr_pct": 0.012,
        "last_price": 100,
        **MOVER_ADMISSION_EVIDENCE,
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
        "prior_close": 99.0,
        "annual_borrow_rate": 0.0,
    }
    target = row | {"symbol": "NVDS", "side": "BUY", "extreme_mover_eligible": False}
    if route == "inverse":
        row |= {"shortable": False, "easy_to_borrow": False}
    return {"NVDA": row | source, "NVDS": target}, 1 if route == "long" else -1


def _farm(root: Path, session: str = "RTH") -> pf.PaperFarmCoordinator:
    sims = {
        acct: FaultInjectingAlpacaSim(start=_NOW[session], equity="100000")
        for acct in pf.ALPACA_LANE_PROFILES
    }
    return pf.PaperFarmCoordinator(root, alpaca_clients=sims, auto_wire_ibkr_submitter=False)


def _plan(
    farm: pf.PaperFarmCoordinator,
    route: str,
    session: str,
    watch: Any,
    target: dict[str, Any] | None = None,
    **source: Any,
) -> Any:
    rows, regime = _rows(route, session, _NOW[session], **source)
    rows["NVDS"] |= target or {}
    return farm.route_situations(
        rows["NVDA"],
        rows,
        macro_regime=regime,
        session=session,
        now_s=_NOW[session].timestamp(),
        adverse_watch_symbols=watch,
    )


def _terms(plan: Any) -> tuple[Any, ...]:
    return (plan.symbol, plan.side, plan.account, plan.limit_price, plan.stop_price, plan.qty)


def _strong(**extra: Any) -> dict[str, Any]:
    """A row whose score stays at 65 or more after the points the row key takes off on LIVE."""
    return {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "NVDA",
        "side": "BUY",
        "last_price": 100,
        "natr_pct": 0.012,
        "hidden_volume_ratio": 2.4,
        "darkpool_trf_ratio": 0.44,
        "first_hint_uv_ignition": True,
        "adverse_selection_watch": True,
        **extra,
    }


# --- the plan, without the supervisor -------------------------------------------------------


@pytest.mark.parametrize("mapping", [False, True])
@pytest.mark.parametrize(("case", "session"), _CASES)
def test_plan_goes_on_and_names_the_legs(
    tmp_path: Path, case: str, session: str, mapping: bool
) -> None:
    route, watched = _ROUTES[case]
    farm = _farm(tmp_path, session)
    watch: Any = watched
    if mapping:
        watch = {s: {"adverse_selection_watch": s in watched} for s in ("NVDA", "NVDS")}
    plan = _plan(farm, route, session, watch)
    assert isinstance(plan, pf.PaperLaneEntryPlan)
    legs = [_SOURCE] * ("NVDA" in watched) + [_TARGET] * ("NVDS" in watched)
    assert list(plan.decisive_warnings) == legs
    # The collar of 5 basis points stays, as for an entry with a trigger.
    assert plan.limit_price == Decimal("99.95" if plan.side == "SHORT" else "100.05")
    trigger = {"avwap_reclaim": True}
    triggered = _plan(farm, route, session, watch, target=trigger, **trigger)
    assert (triggered.limit_price, triggered.stop_price) == (plan.limit_price, plan.stop_price)
    # The watch would not have refused that one. It gets the other word.
    assert list(triggered.decisive_warnings) == [
        tag.replace(pf.ADVERSE_WATCH_OBSERVED, pf.ADVERSE_WATCH_PRICED) for tag in legs
    ]
    # A name the watch does not hold leaves no trace.
    assert _plan(farm, route, session, {"AAPL"}).decisive_warnings == ()


@pytest.mark.parametrize("session", list(_NOW))
def test_plan_names_a_proxy_and_a_target_key(tmp_path: Path, session: str) -> None:
    farm = _farm(tmp_path, session)
    strong = {k: v for k, v in _strong().items() if k not in {"symbol", "side"}}
    plan = _plan(farm, "inverse", session, None, target=strong)
    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert plan.decisive_warnings == (_GATE, _TARGET)
    # With a trigger on that row the gate is silent and prices nothing, so there is no tag.
    quiet = _plan(farm, "inverse", session, None, target=strong | {"avwap_reclaim": True})
    assert quiet.decisive_warnings == ()
    # The target's row counts for the gate. If it denies the trigger of the source, the watch
    # would have refused the entry, whichever row carries the key: one word for all legs.
    denied = strong | {"avwap_reclaim": False}
    mixed = _plan(farm, "inverse", session, {"NVDA"}, target=denied, avwap_reclaim=True)
    assert mixed.decisive_warnings == (_GATE, _SOURCE, _TARGET)
    del denied["adverse_selection_watch"]
    source = {"avwap_reclaim": True, "adverse_selection_watch": True}
    mixed = _plan(farm, "inverse", session, None, target=denied, **source)
    assert mixed.decisive_warnings == (_GATE, _SOURCE)
    for trigger, tag in (({}, _TARGET), ({"avwap_reclaim": True}, _PRICED_TARGET)):
        if session != "RTH":
            break
        signal = strategy.signal("NVDA", entry_price="100").model_dump()
        rows, regime = _rows("long", session, _NOW[session], conviction_signal=signal, **trigger)
        rows["NVDL"] = rows["NVDS"] | {"symbol": "NVDL"}
        proxy = farm.route_situations(
            rows["NVDA"],
            rows,
            macro_regime=regime,
            session=session,
            now_s=_NOW[session].timestamp(),
            adverse_watch_symbols={"NVDL"},
        )
        assert isinstance(proxy, pf.PaperLaneEntryPlan)
        assert (proxy.symbol, proxy.decisive_warnings) == ("NVDL", (tag,))


@pytest.mark.parametrize(
    "contradiction",
    [{"environment": "LIVE"}, {"live_execution_enabled": True}, {"paper_only": False}],
    ids=["environment", "live enabled", "not paper only"],
)
def test_contradictory_environment_is_refused(
    tmp_path: Path, contradiction: dict[str, Any]
) -> None:
    farm = _farm(tmp_path)
    assert isinstance(_plan(farm, "long", "RTH", None, **contradiction), pf.PaperLaneEntryPlan)
    assert _plan(farm, "long", "RTH", {"NVDA"}, **contradiction) is None
    # With a trigger it goes on as before, and no PAPER record is made of it.
    triggered = _plan(farm, "long", "RTH", {"NVDA"}, avwap_reclaim=True, **contradiction)
    assert triggered.decisive_warnings == ()
    decision = pf.evaluate_mtf_decisive_entry(_strong(**contradiction), environment="PAPER")
    assert decision["admitted"] is False and decision["disarm_reasons"] == [_GATE]
    live = pf.evaluate_mtf_decisive_entry(_strong(), environment="LIVE")
    assert decision["decisive_confidence_score"] == live["decisive_confidence_score"]


# --- the decisive gate ----------------------------------------------------------------------


@pytest.mark.parametrize("environment", ["PAPER", "LIVE", "SIM", None])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_row_key_in_the_decisive_gate(environment: Any, side: Any) -> None:
    row = _strong(side=side)
    decision = pf.evaluate_mtf_decisive_entry(row, side=side, environment=environment)
    plain = pf.evaluate_mtf_decisive_entry(
        row | {"adverse_selection_watch": False}, side=side, environment=environment
    )
    # Reason and tier are the same everywhere. Only PAPER keeps the points and lets it go on.
    assert decision["disarm_reasons"] == [_GATE] and plain["disarm_reasons"] == []
    assert decision["decisive_confidence_score"] >= 65
    points = [d["breakdown"]["tech_liquidity_pts"] for d in (decision, plain)]
    assert points[0] < points[1]  # Tier and bonus still cost points, on PAPER too.
    live = pf.evaluate_mtf_decisive_entry(row, side=side, environment="LIVE")
    assert points[0] - live["breakdown"]["tech_liquidity_pts"] == 15 * (environment == "PAPER")
    assert decision["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert decision["admitted"] is (environment == "PAPER") and plain["admitted"] is True


@pytest.mark.parametrize("environment", ["PAPER", "LIVE", "SIM", None])
def test_row_key_and_another_reason(environment: Any) -> None:
    for extra, reason in (
        ({"spread_bps": 36}, "WIDE_SPREAD"),
        ({"disarm_reasons": ["DILUTION_RISK"]}, "DILUTION_RISK"),
        # What the scan itself lists stays a refusal, under the name of the gate too.
        ({"disarm_reasons": [_GATE]}, _GATE),
        ({"mtf_aligned_count": 1, "darkpool_trf_ratio": None}, "SCORE_BELOW_65"),
    ):
        decision = pf.evaluate_mtf_decisive_entry(_strong(**extra), environment=environment)
        assert decision["admitted"] is False, extra
        assert reason in decision["disarm_reasons"] and _GATE in decision["disarm_reasons"]


@pytest.mark.parametrize("environment", ["PAPER", "LIVE", "SIM", None])
def test_the_points_of_the_row_key_alone_refuse_nothing_on_paper(environment: Any) -> None:
    row = _strong(mtf_aligned_count=3, darkpool_trf_ratio=None)
    decision = pf.evaluate_mtf_decisive_entry(row, environment=environment)
    paper = environment == "PAPER"
    assert decision["admitted"] is paper
    assert ("SCORE_BELOW_65" in decision["disarm_reasons"]) is not paper


@pytest.mark.parametrize("environment", ["PAPER", "LIVE", "SIM"])
def test_row_key_on_an_early_runner(environment: Any) -> None:
    runner = _strong(
        early_ignition_detected=True,
        daily_change_pct=5.0,
        vol_buildup_ratio=2.6,
        hidden_volume_ratio=None,
        darkpool_trf_ratio=None,
        mtf_aligned_count=3,
    )
    decision = pf.evaluate_mtf_decisive_entry(runner, environment=environment)
    assert decision["admitted"] is (environment == "PAPER")
    if environment == "PAPER":
        assert decision["decisive_setup_mode"] == "EARLY_RUNNER_SCOUT_LONG"
        spread = pf.evaluate_mtf_decisive_entry(
            runner | {"mtf_aligned_count": 1}, environment="PAPER"
        )
        assert spread["admitted"] is False


def test_tv_ticket_stays_disarmed() -> None:
    from tier0_sota.tv import tickets

    metrics = tickets._resolve_row_decisive_metrics(
        _strong(), entry_px=Decimal("100"), side="BUY", regime_int=1
    )
    assert _GATE in json.dumps(metrics, default=str)
    assert metrics["confidence_tier"] == "DISARMED_FALSE_ALARM"


# --- the supervisor, PAPER and LIVE ---------------------------------------------------------

_KEY_ROW: dict[str, Any] = {
    "hidden_volume_ratio": 2.4,
    "darkpool_trf_ratio": 0.44,
    "first_hint_uv_ignition": True,
}


class _Quotes:
    def __init__(self, now: datetime) -> None:
        self.now, self.bid, self.ask = now, 100.0, 100.01

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        wanted = request.symbol_or_symbols
        quote = SimpleNamespace(
            bid_price=self.bid, ask_price=self.ask, bid_size=1, ask_size=1, timestamp=self.now
        )
        return dict.fromkeys([wanted] if isinstance(wanted, str) else wanted, quote)


def _supervise(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    session: str,
    watched: set[str],
    *,
    live: bool = False,
    prints: int = 1,
    quote: tuple[float, float] | None = None,
    regime: int | None = None,
    figures: dict[str, Any] | None = None,
    ibkr: bool = False,
    target: dict[str, Any] | None = None,
    **source: Any,
) -> SimpleNamespace:
    """One scan with one mover, then ``prints`` prices for each name of the route."""
    now = _NOW[session]
    rows, route_regime = _rows(route, session, now, **source)
    rows["NVDS"] |= target or {}
    shared, own = root / "manifests", root / ("live/manifests" if live else "manifests")
    own.mkdir(parents=True)
    shared.mkdir(parents=True, exist_ok=True)
    (shared / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    # The supervisor reads the watch from its own directory, on LIVE too.
    (own / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "persymbol_telemetry": {
                    "paper_tca": [
                        {"symbol": s, "fills_count": 50, "mean_is_bps": 30.0, **(figures or {})}
                        for s in sorted(watched)
                    ]
                },
            }
        )
    )
    if live:
        monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    if ibkr:
        _farm(own, session).ibkr.write_status(gateway_ready=True, equity=250000.0, now_utc=now)
    accounts = ["LIVE"] if live else list(pf.ALPACA_LANE_PROFILES)
    sims = {acct: FaultInjectingAlpacaSim(paper=not live, start=now) for acct in accounts}
    for sim in sims.values():
        for symbol in rows:
            sim.set_price(symbol, "100.00")
            sim.set_asset(symbol, attributes=["overnight_tradable"])
    quotes = _Quotes(now)
    if quote is not None:
        quotes.bid, quotes.ask = quote
    feed = ex.resolve_session_market_feed(session, int(now.timestamp()) * 10**9)

    def deliver(ctx: SimpleNamespace) -> None:
        for _ in range(prints):
            for symbol in rows:
                ctx.drive.streams[feed].deliver(symbol, "100.00", now)

    run = tiers._run_p3_supervisor(
        root,
        sims["LIVE"] if live else sims,
        session=session,
        ticks=4,
        script={2: deliver, 3: deliver},
        data_client=quotes,
        scan_doc={
            "generated_at_utc": now.isoformat(),
            "macro_regime": {"regime": route_regime if regime is None else regime},
            "entries": list(rows.values()),
        },
        now_utc=now,
    )
    orders = [
        call.payload
        for sim in sims.values()
        for call in sim.calls("submit_order")
        if call.payload["symbol"] in rows and call.payload["type"] == "limit"
    ]
    status = run.status
    assert status["adverse_selection_watch_symbols"] == sorted(watched)
    (decision,) = [r for r in status["next_mover_rotation_queue"] if r["symbol"] == "NVDA"]
    return SimpleNamespace(run=run, status=status, orders=orders, decision=decision)


def _ledger_warnings(lane: Any) -> list[str]:
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        ((plan,),) = db.execute("SELECT strategy_assignment FROM paper_entry_decisions").fetchall()
    return json.loads(plan or "{}").get("decisive_warnings", [])


@pytest.mark.parametrize("trigger", ["NONE", "avwap_reclaim"])
@pytest.mark.parametrize(("case", "session"), _CASES)
def test_paper_entry_goes_out_with_one_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, session: str, trigger: str
) -> None:
    route, watched = _ROUTES[case]
    refused = trigger == "NONE"
    source: dict[str, Any] = {} if refused else {trigger: True}
    out = _supervise(tmp_path, monkeypatch, route, session, watched, **source)
    symbol = "NVDS" if route == "inverse" else "NVDA"
    legs = {"SOURCE": "NVDA"} if "NVDA" in watched else {}
    legs |= {"TARGET": "NVDS"} if "NVDS" in watched else {}
    assert out.decision["adverse_watch_observation"] == {
        "legs": legs,
        "trigger": trigger,
        "figures_age_secs": dict.fromkeys(legs.values(), "unknown"),
        "figures_fills_count": dict.fromkeys(legs.values(), 50),
        "price_terms": {
            "collar_max_pct": "0.0005",
            "passive_first": True,
            "priority_fast_fill": False,
        },
    }
    # What the watch would have refused stays apart from what it only priced more tightly.
    assert out.status["adverse_watch_observed_total"] == refused
    assert out.status["adverse_watch_priced_total"] == (not refused)
    assert _SKIP not in out.status["tick_admission_skips"]
    (order,) = out.orders
    assert order["symbol"] == symbol
    # Five basis points around the middle of 100.00 to 100.01, in every session.
    assert Decimal(str(order["limit_price"])) == Decimal("99.96" if route == "short" else "100.05")
    # The ledger keeps the tag in the plan made again just before the order.
    lane = out.run.farm.lanes[out.decision["target_account"]]
    word = pf.ADVERSE_WATCH_OBSERVED if refused else pf.ADVERSE_WATCH_PRICED
    assert _ledger_warnings(lane) == [word + leg for leg in legs]


def test_the_record_names_every_trigger_and_counts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _TRIGGERS:
        assert pf.causal_structural_trigger_names({name: True, "x": True}) == name
        assert pf.has_causal_structural_trigger({name: True}) is True
        assert pf.has_causal_structural_trigger({name: 1}) is False
    assert pf.causal_structural_trigger_names(None) == "NONE"
    # Refused at the order for its spread, on every print: still one decision.
    triggers: dict[str, Any] = dict.fromkeys(_TRIGGERS, True)
    out = _supervise(
        tmp_path,
        monkeypatch,
        "long",
        "RTH",
        {"NVDA"},
        prints=5,
        quote=(90.0, 110.0),
        **triggers,
    )
    assert out.orders == []
    assert out.decision["adverse_watch_observation"]["trigger"] == "+".join(_TRIGGERS)
    assert out.status["adverse_watch_priced_total"] == 1
    assert out.status["adverse_watch_observed_total"] == 0
    # Refused before the plan: the record stands beside the reason, without price terms.
    wide = _supervise(
        tmp_path / "wide", monkeypatch, "long", "RTH", {"NVDA"}, spread_bps=36, **triggers
    )
    assert wide.orders == [] and wide.decision["target_account"] is None
    observed = wide.decision["adverse_watch_observation"]
    assert observed["price_terms"] is None and observed["trigger"] == "+".join(_TRIGGERS)
    assert wide.status["adverse_watch_priced_total"] == 1


def test_the_row_key_alone_has_no_figures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _supervise(
        tmp_path, monkeypatch, "long", "RTH", set(), adverse_selection_watch=True, **_KEY_ROW
    )
    observed = out.decision["adverse_watch_observation"]
    assert observed["legs"] == {"SOURCE": "NVDA"}
    assert observed["figures_fills_count"] == observed["figures_age_secs"] == {"NVDA": "unknown"}
    (order,) = out.orders
    assert Decimal(str(order["limit_price"])) == Decimal("100.05")


def test_one_word_when_the_targets_own_row_would_have_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _supervise(
        tmp_path,
        monkeypatch,
        "inverse",
        "RTH",
        {"NVDA"},
        target={"adverse_selection_watch": True, "avwap_reclaim": False, **_KEY_ROW},
        avwap_reclaim=True,
    )
    observed = out.decision["adverse_watch_observation"]
    assert observed["legs"] == {"SOURCE": "NVDA", "TARGET": "NVDS"}
    assert observed["trigger"] == "NONE"
    counts = [out.status[f"adverse_watch_{word}_total"] for word in ("observed", "priced")]
    assert counts == [1, 0]


def test_live_makes_no_record_of_a_triggered_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _supervise(tmp_path, monkeypatch, "long", "RTH", {"NVDA"}, live=True, avwap_reclaim=True)
    assert out.orders and "adverse_watch_observation" not in out.decision
    assert not any(key.startswith("adverse_watch_") for key in out.status)
    assert _ledger_warnings(out.run.farm.lanes["ALPACA_LIVE1"]) == []


@pytest.mark.parametrize("watch", [True, False], ids=["watched", "not watched"])
@pytest.mark.parametrize(("case", "session"), _CASES)
def test_live_refuses_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, session: str, watch: bool
) -> None:
    route, watched = _ROUTES[case]
    out = _supervise(tmp_path, monkeypatch, route, session, watched if watch else set(), live=True)
    assert "adverse_watch_observed_total" not in out.status
    assert "adverse_watch_observation" not in out.decision
    assert _SKIP not in out.status["tick_admission_skips"]
    if not watch:
        assert out.orders and out.decision["hold_reason"] == "NONE"
        return
    assert out.orders == []
    # The source is refused by name when the candidates are built, the target before the order.
    assert out.decision["hold_reason"] == (_SKIP if "NVDA" in watched else "NONE")


@pytest.mark.parametrize("watched", [True, False])
def test_paper_priority_fast_fill_stays_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watched: bool
) -> None:
    out = _supervise(
        tmp_path,
        monkeypatch,
        "long",
        "PRE_MARKET",
        {"NVDA"} if watched else {"AAPL"},
        auto_buy_mode="PAPER_MODE3_MTF_EXTREME_EARLY",
    )
    (order,) = out.orders
    assert (Decimal(str(order["limit_price"])) == Decimal("100.05")) is watched
    assert ("adverse_watch_observation" in out.decision) is watched


def test_paper_refusal_for_another_reason_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Before the plan: the macro gate.
    macro = _supervise(tmp_path / "macro", monkeypatch, "long", "RTH", {"NVDA"}, regime=0)
    assert macro.decision["hold_reason"] == "MACRO_REGIME_NEUTRAL" and macro.orders == []
    observed = macro.decision["adverse_watch_observation"]
    assert observed["legs"] == {"SOURCE": "NVDA"} and observed["price_terms"] is None
    # At the order: the spread, on every print. The decision still counts once.
    spread = _supervise(
        tmp_path / "spread", monkeypatch, "long", "RTH", {"NVDA"}, prints=5, quote=(90.0, 110.0)
    )
    skips = spread.status["tick_admission_skips"]
    assert spread.orders == [] and skips["QUOTE_MICROSTRUCTURE_OR_STALE_BEFORE_READ"] == 10
    assert spread.status["adverse_watch_observed_total"] == 1
    # A row that names the other environment is refused under the old name.
    row = _supervise(
        tmp_path / "row", monkeypatch, "long", "RTH", {"NVDA"}, live_execution_enabled=True
    )
    assert row.decision["hold_reason"] == _SKIP and row.orders == []
    assert row.status["adverse_watch_observed_total"] == 0


def test_figures_age_and_native_ibkr_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = _NOW["OVERNIGHT"]
    for stamp, age in (
        ((now - timedelta(days=2)).isoformat(), 172800),
        ((now + timedelta(days=2)).isoformat(), "unknown"),
        ("bad", "unknown"),
    ):
        out = _supervise(
            tmp_path / str(stamp)[:13],
            monkeypatch,
            "short",
            "OVERNIGHT",
            {"NVDA"},
            figures={"as_of_utc": stamp},
            ibkr=True,
            borrow_source="ibkr_paper_4002",
        )
        assert out.decision["target_account"] == pf.IBKR_PAPER_ACCOUNT
        observed = out.decision["adverse_watch_observation"]
        assert observed["figures_age_secs"] == {"NVDA": age}
        assert observed["price_terms"]["passive_first"] is False
