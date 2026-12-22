"""H117: frozen opening-session extreme-mover experiment; no broker or tracking connection.

Native close-stamped catalog bars are visible at interval start + 60s. The opening
book is deliberately flat by 10:00 ET. Closing prints seed the next session's SSR
reference; no compressed-clock trades or parameter selection on validation data.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import polars as pl
from nautilus_trader import model as nm
from nautilus_trader.analysis.tearsheet import create_tearsheet
from nautilus_trader.backtest import (
    BacktestDataConfig,
    BacktestEngineConfig,
    BacktestNode,
    BacktestRunConfig,
)
from nautilus_trader.common import LoggerConfig
from nautilus_trader.persistence import DataCatalogConfig, ParquetDataCatalog

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.resolve_tailnet_host import resolve_mlflow_tracking_uri  # noqa: E402
from scripts.run_h111_prewall_study import EXPECTED_RISK_SHA256, read_prior_ledger_cumulative_k  # noqa: E402
from scripts.run_h114_prewall_study import (  # noqa: E402
    _extract_sim_modules_diagnostics,
    load_pit_corporate_actions,
)

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import risk, sim_modules  # noqa: E402

D = Decimal
HID = "H117_EXTREME_MOVER_ASYMMETRIC_VOL_TRAIL_CLIMAX_AUTOREVERSE_V1"
DATA = disc.DEFAULT_DATA_ROOT
MAN = DATA / "manifests"
STAGE = MAN / "h117_host_upload"
SHEETS = MAN / "tearsheets/h117"
PREREG = MAN / "prewall_h117_prereg.json"
DOSSIER = MAN / "h117_prewall_dossier.json"
LEDGER = MAN / "prewall_trial_ledger.jsonl"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DB = STAGE / "h117_optuna_stage.db"
WALL = "2026-10-15"
WINDOWS = {
    "tuning": ("2024-01-02", "2025-11-10"),
    "holdout": ("2025-11-11", WALL),
    "bear": ("2022-01-03", "2023-12-29"),
}
BMS = ("SPY", "QQQ", "SOXX", "RSP")
TRADED = ("AMD", "PLTR", "TSLA", "SOXS")
BOOKS = ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE")
ARMS = {"balanced": (0.003, 1.25, 3.0), "selective": (0.005, 1.6, 4.0), "early": (0.002, 1.1, 2.5)}
TIERS = tuple(
    tuple(D(x) for x in row)
    for row in (
        ("3.5", "2.35", "0.35", "0.0025"),
        ("2.5", "1.35", "0.5", "0.0030"),
        ("1.5", "0.50", "0.75", "0.0035"),
    )
)
MINUTE = 60_000_000_000
FEATURES = ["move", "rvol", "extension", "natr", "regime"]
BASE = {
    "hypothesis_id": HID,
    "prewall_cutoff_iso": WALL,
    "paper_only": True,
    "live_execution_enabled": False,
    "risk_kernel_sha256": EXPECTED_RISK_SHA256,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(doc: Any) -> bytes:
    raw = (json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    home_prefix = ("/" + "home" + "/sota/").encode()
    if home_prefix in raw:
        raise ValueError("nonportable local home path")
    return raw


def save_once(path: Path, doc: Any) -> None:
    raw = encoded(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def ledger_k(path: Path) -> int:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if not rows or any(r.get("hypothesis_id") == HID for r in rows):
        raise ValueError("ledger empty or H117 already counted")
    return read_prior_ledger_cumulative_k(
        path, max(int(r.get("cumulative_K_after") or 0) for r in rows)
    )


def registration(k: int) -> dict[str, Any]:
    return BASE | {
        "schema_version": "tier0.h117.prereg.v1",
        "registered_utc": now(),
        "prior_cumulative_K": k,
        "windows": WINDOWS,
        "universe": TRADED,
        "benchmarks": BMS,
        "opening_clock_et": (
            "09:31..10:00 closes; signal until 09:53; flatten >=09:54; retain XNYS closing print"
        ),
        "arms_move_rvol_k_natr": ARMS,
        "r_lock_tiers": [[str(x) for x in r] for r in TIERS],
        "design": (
            "3 observed-bar move/range, prior 5-bar RVOL, session volume-weighted HLC3, 5-bar "
            "NATR; all four synchronous 3-bar benchmark votes. >=3 votes = signed regime. No "
            "stale joins."
        ),
        "climax": (
            ">=1 NATR VWAP extension + >=1.4 RVOL exhaustion wick or new non-neutral regime. "
            "Oppose only actual open side; inverse ETF BUY is bearish, never short SOXS."
        ),
        "risk": (
            "entry R=clip(k*NATR,1%,2%); breathing profile BE trigger=R, no half-R lock. Rungs "
            "1.5/2.5/3.5; 60s reentry requires profitable tier>=1."
        ),
        "books": BOOKS,
        "selection": (
            "maximize 1x COMBINED_AUTOREVERSE mean daily net realized USD on tuning, trial "
            "order breaks ties; all tuning arm/book comparisons are 1x"
        ),
        "k_increment": len(ARMS),
        "evaluation_costs_bps_per_side": [
            float(eng.TCA_CALIBRATED_COST_BPS_1X),
            float(eng.TCA_CALIBRATED_COST_BPS_2X),
        ],
        "simulation": (
            "US equities only. Direct stock short is a PR73 simulated borrow, not historical "
            "proof of a locate. SOXS long is routed in bearish regimes."
        ),
        "gate_rule": (
            "each leg/cost: >=16 real signal-time L1 passive fills mean markout >= -20 bps, "
            "canonical chronological trade 6-gates, >=16/21 positive paths. PBO from dated, "
            "aligned tuning arms of the same book; variance from native trade SRs. Require 6/6 "
            "all books/costs, AR payoff>1, real reversals and reentries, zero uncovered, "
            "positive stress and verified historical locates for promotion."
        ),
        "source": {
            "replay_protocol_sha256": protocol_hash(),
            "engine_sha256": sha(ROOT / "src/tier0_sota/engine.py"),
            "research_sha256": sha(ROOT / "src/tier0_sota/research.py"),
        },
    }


def protocol_hash() -> str:
    """Hash the full study protocol AST so post-registration edits fail closed."""
    import ast

    return hashlib.sha256(ast.dump(ast.parse(Path(__file__).read_bytes())).encode()).hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat()


def profile(natr: float, k: float) -> eng.SessionProtectionProfile:
    if not (math.isfinite(natr) and natr > 0 and math.isfinite(k) and k > 0):
        raise ValueError("NATR and multiplier must be finite and positive")
    initial = max(D(".01"), min(risk.MAX_STOP_LOSS_PCT, D(str(natr)) * D(str(k))))
    return replace(
        eng.SESSION_PROTECTION_24X5["RTH"],
        initial_max_loss_pct=initial,
        breakeven_trigger_pct=initial,
        natr_trail_mult=D(str(k)),
    )


def features(bars: pl.DataFrame) -> pl.DataFrame:
    """All shifts/rolling windows restart each morning. No previous or next session leakage."""
    c = pl.col
    grp = ["symbol", "day"]
    df = bars.sort(["symbol", "ts"]).with_columns(
        (c("c") / c("c").shift(3).over(grp) - 1).alias("move"),
        (c("v") / c("v").shift(1).rolling_mean(5).over(grp)).alias("rvol"),
        (c("h").shift(1).rolling_max(3).over(grp)).alias("prior_high"),
        (c("l").shift(1).rolling_min(3).over(grp)).alias("prior_low"),
        ((c("h") + c("l") + c("c")) / 3 * c("v")).cum_sum().over(grp).alias("cum_pv"),
        pl.max_horizontal(
            c("h") - c("l"),
            (c("h") - c("c").shift(1).over(grp)).abs(),
            (c("l") - c("c").shift(1).over(grp)).abs(),
        ).alias("tr"),
    )
    df = df.with_columns(
        (c("cum_pv") / c("v").cum_sum().over(grp)).alias("vw"),
        (c("tr").rolling_mean(5).over(grp) / c("c")).alias("natr"),
    )
    bm = (
        df.filter(c("symbol").is_in(BMS) & c("move").is_not_null())
        .group_by("ts")
        .agg(
            pl.len().alias("n"),
            (c("move") > 0).sum().alias("up"),
            (c("move") < 0).sum().alias("dn"),
        )
        .filter(c("n") == 4)
        .select(
            "ts",
            pl.when(c("up") >= 3).then(1).when(c("dn") >= 3).then(-1).otherwise(0).alias("regime"),
        )
    )
    return (
        df.filter(c("symbol").is_in(TRADED))
        .join(bm, on="ts", how="left")
        .with_columns(((c("c") / c("vw") - 1) / c("natr")).alias("extension"))
        .sort(["symbol", "ts"])
    )


@dataclass
class Panel:
    path: Path
    x: pl.DataFrame
    days: list[str]
    bars: int


def load_panel(split: str, dst: Path) -> Panel:
    start, end = WINDOWS[split]
    disc.assert_pre_wall_date(end)
    src = DATA / (
        "nautilus-catalog-bear-2022-2023" if split == "bear" else "nautilus-catalog-full-prewall"
    )
    cal = disc.get_xnys_calendar()
    sessions = cal.sessions_in_range(start, end)
    closes = [int(cal.session_close(d).value) for d in sessions]
    days = [d.date().isoformat() for d in sessions]
    if split == "bear" and len(days) != 501:
        raise ValueError("bear window must cover 501 XNYS sessions")
    instruments = {str(i.id.symbol): i for i in ParquetDataCatalog(str(src)).instruments()}
    dest = ParquetDataCatalog(str(dst))
    frames = []
    n_bars = 0
    close_map = pl.DataFrame({"day": days, "close_ts": closes})
    for sym in (*BMS, *TRADED):
        inst = instruments[sym]
        bt = f"{inst.id}-1-MINUTE-LAST-EXTERNAL"
        c = pl.col
        # Catalog ts_event is the CLOSE (the upstream writer already added 60 seconds).
        df = (
            pl.scan_parquet(src / "data/bars" / bt / "*.parquet")
            .filter(
                c("ts_event").is_between(
                    datetime.fromisoformat(start).replace(tzinfo=UTC),
                    datetime.fromisoformat(end).replace(tzinfo=UTC) + timedelta(days=1),
                    closed="left",
                )
            )
            .with_columns(
                c("ts_event").cast(pl.Int64).alias("ts"),
                c("ts_event").dt.convert_time_zone("America/New_York").alias("et"),
            )
            .with_columns(
                c("et").dt.strftime("%Y-%m-%d").alias("day"),
                (c("et").dt.hour().cast(pl.Int32) * 60 + c("et").dt.minute()).alias("minute"),
            )
            .join(close_map.lazy(), on="day", how="inner")
            .filter(c("minute").is_between(571, 960) & (c("ts") <= c("close_ts")))
            .drop("close_ts")
            .sort("ts")
            .collect()
        )
        if (
            df.is_empty()
            or df["ts"].n_unique() != df.height
            or (df["ts_init"] != df["ts_event"]).any()
        ):
            raise ValueError(f"invalid close-time tape: {sym}")
        disc.assert_pre_wall_ns(int(df["ts"].max()))  # ty: ignore[invalid-argument-type]  # Int64, nonempty
        opening = df.filter(c("minute") <= 600)
        if set(opening["day"].unique()) != set(days):
            raise ValueError(f"{split}: incomplete opening session coverage {sym}")
        frames.append(
            opening.select(
                pl.lit(sym).alias("symbol"),
                "ts",
                "minute",
                "day",
                *[
                    c(a).cast(pl.Float64).alias(b)
                    for a, b in zip(
                        ("open", "high", "low", "close", "volume"), "ohlcv", strict=True
                    )
                ],
            )
        )
        if sym in TRADED:
            buf = io.BytesIO()
            df.select(
                "open",
                "high",
                "low",
                "close",
                "volume",
                c("ts_event").cast(pl.UInt64),
                c("ts_init").cast(pl.UInt64),
            ).write_ipc_stream(buf)
            rows = disc.BarDataWrangler(
                bt, int(inst.price_precision), 0
            ).process_record_batch_bytes(buf.getvalue())
            dest.write_instruments([inst])
            dest.write_bars(rows)
            n_bars += len(rows)
    return Panel(dst, features(pl.concat(frames)), days, n_bars)


def signals(x: pl.DataFrame, arm: str) -> dict[str, dict[int, tuple[int, int, int, float]]]:
    """Map visible close -> ignition, conditional reversal, regime, NATR. +/-2 is never an entry."""
    move, rvol, _ = ARMS[arm]
    out: dict[str, dict[int, tuple[int, int, int, float]]] = defaultdict(dict)
    for sym, ts, m, r, rv, ext, natr, reg, cl, op, hi, lo, ph, plow, prev in (
        x.with_columns(pl.col("regime").shift(1).over(["symbol", "day"]).alias("prev"))
        .select(
            "symbol",
            "ts",
            "minute",
            "move",
            "rvol",
            "extension",
            "natr",
            "regime",
            "c",
            "o",
            "h",
            "l",
            "prior_high",
            "prior_low",
            "prev",
        )
        .iter_rows()
    ):
        if m >= 594:
            out[sym][ts] = (0, 0, 9, 0.0)
            continue
        if reg is None or natr is None or natr <= 0 or rv is None or r is None:
            continue
        exreg = -reg if sym == "SOXS" else reg
        ignition = 0
        if rv >= rvol and r >= move and exreg >= 0 and cl > ph and ext > 0:
            ignition = 1
        elif sym != "SOXS" and rv >= rvol and r <= -move and exreg <= 0 and cl < plow and ext < 0:
            ignition = -1
        turn = 0
        if exreg and prev is not None and reg != prev:
            turn = exreg
        elif rv >= 1.4 and hi > lo:
            if ext >= 1 and (hi - cl) / (hi - lo) >= 0.35 and (cl <= op or cl < (hi + lo) / 2):
                turn = -1
            elif ext <= -1 and (cl - lo) / (hi - lo) >= 0.35 and (cl >= op or cl > (hi + lo) / 2):
                turn = 1
        out[sym][ts] = (ignition, turn, exreg, float(natr))
    return out


_WORKING_EXIT_STATUSES = frozenset(
    {
        nm.OrderStatus.ACCEPTED,
        nm.OrderStatus.SUBMITTED,
        nm.OrderStatus.PARTIALLY_FILLED,
        nm.OrderStatus.TRIGGERED,
        nm.OrderStatus.EMULATED,
    }
)


class BookDrawdownCoordinator:
    """Account-wide daily -1.50% drawdown breaker shared across all symbols in a book."""

    def __init__(self, start_equity: Decimal = Decimal("100000")) -> None:
        self.start_equity = start_equity
        self.strategies: list[Any] = []
        self.halted_days: set[str] = set()
        self.day_start_rpnl: dict[tuple[str, str], Decimal] = {}
        self.day_start_equity: dict[str, Decimal] = {}

    def register(self, strat: Any) -> None:
        self.strategies.append(strat)

    def check_and_latch(self, ts_ns: int) -> bool:
        day = eng._et_dt(ts_ns).date().isoformat()
        if day in self.halted_days:
            return False
        total_pnl = Decimal("0")
        total_start_r = Decimal("0")
        for st in self.strategies:
            iid = st.bar_type.instrument_id
            key = (st.sym, day)
            cur_r = st._dec(st.portfolio.realized_pnl(iid))
            if key not in self.day_start_rpnl:
                self.day_start_rpnl[key] = cur_r
            total_start_r += self.day_start_rpnl[key]
            pos = st._open_pos(iid)
            unr = (
                st._dec(pos.unrealized_pnl(st._last_close_bar))
                if pos is not None and getattr(st, "_last_close_bar", None) is not None
                else Decimal("0")
            )
            total_pnl += (cur_r - self.day_start_rpnl[key]) + unr
        if day not in self.day_start_equity:
            self.day_start_equity[day] = max(Decimal("1"), self.start_equity + total_start_r)
        if total_pnl <= -(self.day_start_equity[day] * risk.DAILY_DRAWDOWN_BREAKER_PCT):
            self.halted_days.add(day)
            return False
        return True


def _working_exit_qty(strategy: Any, iid: Any, pos: Any) -> float:
    exp_side = nm.OrderSide.SELL if pos.is_long else nm.OrderSide.BUY
    just_cid = getattr(strategy, "_just_submitted_flatten_cid", None)
    return sum(
        max(0.0, float(o.quantity.as_double()) - float(o.filled_qty.as_double()))
        for o in strategy._active_orders(iid)
        if eng.EXIT_TAG in (o.tags or ())
        and o.side == exp_side
        and (
            o.status in _WORKING_EXIT_STATUSES
            or (
                just_cid is not None
                and str(o.client_order_id) == just_cid
                and o.status == nm.OrderStatus.INITIALIZED
                and getattr(o, "order_type", None) == nm.OrderType.MARKET
                and getattr(o, "parent_order_id", None) is None
            )
        )
    )


class OpeningStrategy(eng.SignalExecutionStrategy):
    """Study-specific signal dispatch; orders, risk, ratchets and counters remain native."""

    def bind(
        self,
        sym: str,
        book: str,
        k: float,
        tape: dict,
        coordinator: BookDrawdownCoordinator | None = None,
    ) -> None:
        self.sym, self.book, self.k, self.tape = sym, book, k, tape
        self.coordinator = coordinator
        if coordinator is not None:
            coordinator.register(self)
        self.entries: list[tuple[str, int, int]] = []
        self.trades: list[tuple[int, float, float, bool]] = []
        self.max_uncovered = 0
        self.gap_exposures = 0
        self.max_without_stop = 0
        self.filled_auto_reverses = 0
        self.filled_auto_reentries = 0
        self._cutoff_day: str | None = None
        self._last_close_bar: Any = None
        self._pending_entry_tag_kind: dict[str, str] = {}
        self._just_submitted_flatten_cid: str | None = None

    def _flatten(self, iid, sess, ack=None):
        before = {str(o.client_order_id) for o in self._active_orders(iid)}
        res = super()._flatten(iid, sess, ack)
        for o in self._active_orders(iid):
            cid = str(o.client_order_id)
            if (
                cid not in before
                and eng.EXIT_TAG in (o.tags or ())
                and getattr(o, "order_type", None) == nm.OrderType.MARKET
            ):
                self._just_submitted_flatten_cid = cid
        return res

    def _cancel_resting_entries(self, iid: nm.InstrumentId) -> None:
        for o in self._active_orders(iid):
            if eng.EXIT_TAG not in (o.tags or ()):
                self.cancel_order(o.client_order_id)

    def _apply_signal(self, iid, sig, cl, ts, sess, pos):
        dt = eng._et_dt(ts)
        day = dt.date().isoformat()
        if dt.hour * 60 + dt.minute >= 594:
            self._cutoff_day = day
            self._pending_side = None
            self._reversing = False
            self._cancel_resting_entries(iid)
            if pos is not None:
                self._flatten(iid, sess)
            return True
        row = self.tape.get(ts)
        desired = None
        if row is not None:
            ignition, turn, reg, natr = row
            if reg == 9:
                self._cutoff_day = day
                self._pending_side = None
                self._reversing = False
                self._cancel_resting_entries(iid)
                if pos is not None:
                    self._flatten(iid, sess)
                return True
            else:
                cur = 0 if pos is None else (1 if pos.is_long else -1)
                direction = turn if cur and turn == -cur else ignition
                exposure = -direction if self.sym == "SOXS" else direction
                allowed = (self.sym != "SOXS" or direction >= 0) and (
                    self.book not in ("LONG", "SHORT")
                    or exposure == (1 if self.book == "LONG" else -1)
                )
                aligned = reg * direction >= 0
                if direction and allowed and aligned:
                    desired = direction
                elif cur and direction == -cur:
                    desired = 0  # flatten, never open an ineligible reverse/standalone climax
                self.current_natr = natr
        return super()._apply_signal(iid, desired, cl, ts, sess, pos)

    def _submit_entry(self, iid, side, ref, ts_ns, *, re: bool = False):
        dt = eng._et_dt(ts_ns)
        day = dt.date().isoformat()
        if self._cutoff_day == day or dt.hour * 60 + dt.minute >= 594:
            return False
        if self.coordinator is not None and not self.coordinator.check_and_latch(ts_ns):
            return False
        self.session_protection["RTH"] = profile(self.current_natr, self.k)
        was_reversing = self._reversing
        was_same = self._last_closed_side == side
        before_ids = {str(o.client_order_id) for o in self._active_orders(iid)}
        submitted = super()._submit_entry(iid, side, ref, ts_ns, re=re)
        if submitted:
            self.entries.append((self.sym, ts_ns, 1 if side == "LONG" else -1))
            kind = (
                "reentry"
                if (was_same and not was_reversing)
                else ("reverse" if was_reversing else "entry")
            )
            for o in self._active_orders(iid):
                cid = str(o.client_order_id)
                if cid not in before_ids and eng.EXIT_TAG not in (o.tags or ()):
                    self._pending_entry_tag_kind[cid] = kind
        return submitted

    def on_bar(self, bar):
        self._just_submitted_flatten_cid = None
        self._last_close_bar = bar.close
        ts_bar = int(bar.ts_event)
        dt_bar = eng._et_dt(ts_bar)
        day_bar = dt_bar.date().isoformat()
        iid = self.bar_type.instrument_id
        if dt_bar.hour * 60 + dt_bar.minute >= 594:
            self._cutoff_day = day_bar
            self._pending_side = None
            self._reversing = False
            self._cancel_resting_entries(iid)
        if self.coordinator is not None and not self.coordinator.check_and_latch(ts_bar):
            self._halt_triggered = True
            self._cancel_resting_entries(iid)
            if self._open_pos(iid) is not None:
                self._flatten(iid, self._sess_prof(ts_bar)[0])
        super().on_bar(bar)
        pos = self._open_pos(iid)
        if pos:
            pos_qty = float(pos.quantity.as_double())
            stop_qty = sum(
                max(0.0, float(o.quantity.as_double()) - float(o.filled_qty.as_double()))
                for o in self._active_stops(iid)
                if o.order_type in (nm.OrderType.STOP_MARKET, nm.OrderType.STOP_LIMIT)
                and o.status in _WORKING_EXIT_STATUSES
            )
            self.max_without_stop = max(self.max_without_stop, max(0, int(pos_qty - stop_qty)))
            exit_qty = _working_exit_qty(self, iid, pos)
            self.max_uncovered = max(self.max_uncovered, max(0, int(pos_qty - exit_qty)))
            if dt_bar.hour >= 10:
                self.gap_exposures += 1

    def on_position_opened(self, event):
        kind = self._pending_entry_tag_kind.pop(str(event.opening_order_id), None)
        if kind == "reverse":
            self.filled_auto_reverses += 1
        elif kind == "reentry":
            self.filled_auto_reentries += 1
        super().on_position_opened(event)

    def on_position_closed(self, event):
        if eng._et_dt(int(event.ts_event)).hour >= 10:
            self.gap_exposures += 1
        super().on_position_closed(event)
        if self.coordinator is not None:
            self.coordinator.check_and_latch(int(event.ts_event))
        self.trades.append(
            (
                int(event.ts_event),
                event.realized_pnl.as_double(),
                float(event.avg_px_open) * event.peak_quantity.as_double(),
                event.entry == nm.OrderSide.SELL,
            )
        )


@lru_cache
def panel_actions(end: str) -> tuple:
    return load_pit_corporate_actions(DATA / "prewall-lake", symbols=TRADED, as_of_date_iso=end)


def replay(
    panel: Panel, arm: str, tape: dict, book: str, multiple: int, sheet: Path | None = None
) -> dict:
    cost = eng.TCA_CALIBRATED_COST_BPS_1X * multiple
    venue = "ALPACA_PAPER_1000"
    actions = panel_actions(panel.days[-1]) if len(panel.days) > 1 else ()
    modules = sim_modules.build_us_equities_sim_modules(
        corp_actions_config=sim_modules.PitCorporateActionsConfig(
            actions=actions, as_of_date_iso=panel.days[-1]
        )
    )
    fill, lat, fee, fidelity = eng.build_sota_fill_and_latency_models(
        venue_profile=venue, cost_bps_per_side=cost, modules=modules, random_seed=117
    )
    types = {s: f"{s}.XNAS-1-MINUTE-LAST-EXTERNAL" for s in TRADED if s in tape}
    run_id = "h117"
    cfg = BacktestRunConfig(
        id=run_id,
        venues=[
            eng.build_sota_venue_config(
                venue_profile=venue,
                cost_bps_per_side=cost,
                fill_model=fill,
                latency_model=lat,
                fee_model=fee,
                modules=modules,
            )
        ],
        data=[
            BacktestDataConfig(
                data_type=nm.NautilusDataType.Bar,
                catalog=DataCatalogConfig(path=str(panel.path), read_only=True),
                bar_types=list(types.values()),
            )
        ],
        engine=BacktestEngineConfig(
            logging=LoggerConfig(bypass_logging=True),
            run_analysis=True,
            risk_engine=eng.build_venue_risk_engine_config(venue),
        ),
        chunk_size=50_000,
        raise_exception=True,
        dispose_on_completion=False,
    )
    node = BacktestNode([cfg])
    try:
        node.build()
        strats = []
        coordinator = BookDrawdownCoordinator()
        for ix, (sym, bt) in enumerate(types.items()):
            st = OpeningStrategy(
                eng.SignalExecutionConfig(
                    nm.BarType.from_str(bt),
                    strategy_id=nm.StrategyId(f"H117-{sym}"),
                    order_id_tag=f"{ix:03d}",
                    cost_bps_per_side=cost,
                    venue_profile=venue,
                    enable_native_5m_bars=False,
                    rth_entry_mode="COLLARED_LIMIT_OTO",
                    emulate_oto_stop=True,
                    enable_half_r_micro_lock=False,
                    r_lock_tiers=TIERS,  # ty: ignore[invalid-argument-type]  # four Decimals per rung
                    semi_auto_confirmed=True,
                    auto_reverse=book == BOOKS[-1],
                    auto_reentry=True,
                    reentry_cooldown_secs=60,
                    min_reentry_lock_tier=1,
                    enable_non_noise_fast_sell=True,
                    shortable=sym != "SOXS",
                )
            )
            st.bind(sym, book, ARMS[arm][2], tape[sym], coordinator=coordinator)
            node.add_strategy(run_id, st)
            strats.append(st)
        (result,) = node.run()
        if sheet:
            sheet.parent.mkdir(parents=True, exist_ok=True)
            create_tearsheet(
                result,
                output_path=str(sheet),
                node=node,
                run_config_id=run_id,
                title=f"H117 {sheet.stem}",
                currency=nm.Currency.from_str("USD"),
            )
        borrow = next(m for m in modules if isinstance(m, sim_modules.ShortBorrowCtbRecallModule))
        fees = {(r["symbol"], r["session_date"]): float(r["fee_usd"]) for r in borrow.ctb_accruals}
        tr = []
        for st in strats:
            for ts, pnl, notional, is_short in st.trades:
                d = datetime.fromtimestamp(ts / 1e9, UTC).date().isoformat()
                net = pnl - (fees.pop((st.sym, d), 0.0) if is_short else 0.0)
                tr.append((ts, net / notional, net))
        tr.sort(key=lambda r: r[0])
        by_day = dict.fromkeys(panel.days, 0.0)
        for ts, _, pnl in tr:
            by_day[datetime.fromtimestamp(ts / 1e9, UTC).date().isoformat()] += pnl
        reconciled_leftover = 0.0
        for (_, d), leftover_fee in list(fees.items()):
            if d in by_day:
                by_day[d] -= leftover_fee
            reconciled_leftover += leftover_fee
        usd = [t[2] for t in tr]
        wins = [v for v in usd if v > 0]
        losses = [v for v in usd if v < 0]
        aw = float(np.mean(wins)) if wins else None
        al = float(np.mean(losses)) if losses else None
        cache = node.get_engine_cache(run_id)
        positions = list(cache.positions_open())
        eof = 0
        for p in positions:
            pos_qty = int(abs(p.quantity.as_double()))
            working_qty = sum(
                int(_working_exit_qty(st, p.instrument_id, p))
                for st in strats
                if st.sym == str(p.instrument_id.symbol)
            )
            eof += max(0, pos_qty - working_qty)
        return {
            "trades": tr,
            "daily_pnl": by_day,
            "entries": sorted(e for st in strats for e in st.entries),
            "n_trades": len(tr),
            "bars_processed": sum(st.bars_processed for st in strats),
            "avg_winner_usd": aw,
            "avg_loser_usd": al,
            "payoff_ratio": aw / abs(al) if aw and al else None,
            "auto_reverses_total": sum(st.auto_reverses for st in strats),
            "auto_reentries_total": sum(st.auto_reentries for st in strats),
            "filled_auto_reverses": sum(st.filled_auto_reverses for st in strats),
            "filled_auto_reentries": sum(st.filled_auto_reentries for st in strats),
            "unprotected_shares_count": max(eof, *(st.max_uncovered for st in strats)),
            "max_shares_without_working_stop": max(st.max_without_stop for st in strats),
            "eof_unprotected_shares": eof,
            "open_positions_at_eof": len(positions),
            "outside_window_exposures": sum(st.gap_exposures for st in strats),
            "unallocated_borrow_usd": 0.0,
            "reconciled_carry_borrow_usd": reconciled_leftover,
            "modules": _extract_sim_modules_diagnostics(modules),
            "net_pnl_usd": sum(usd) - reconciled_leftover,
            "cost_bps_per_side": float(cost),
            "fidelity": fidelity,
            "max_lock_tier": max(st.max_lock_tier for st in strats),
        }
    finally:
        node.dispose()


# END OF FROZEN REPLAY PROTOCOL


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def preregister() -> None:
    if sha(ROOT / "src/tier0_sota/risk.py") != EXPECTED_RISK_SHA256:
        raise ValueError("immutable risk kernel mismatch")
    if STAGE.exists() or SHEETS.exists() or DOSSIER.exists():
        raise FileExistsError("refusing pre-existing H117 namespace")
    save_once(PREREG, registration(ledger_k(LEDGER)))
    save_once(STAGE / "prereg_lock.json", {"file": PREREG.name, "sha256": sha(PREREG)})


def verify_lock() -> str:
    reg = read(PREREG)
    src = registration(0)["source"]
    digest = sha(PREREG)
    if digest != read(STAGE / "prereg_lock.json")["sha256"] or (
        reg["source"] != src or sha(ROOT / "src/tier0_sota/risk.py") != EXPECTED_RISK_SHA256
    ):
        raise ValueError("registration, engine, methodology or risk hash drift")
    return digest


def trial_path(arm: str, book: str) -> Path:
    return STAGE / "tuning" / f"{arm}_{book}.json"


def tuning() -> None:
    digest = verify_lock()
    if DB.exists():
        raise FileExistsError("existing tuning study: never repeat a trial")
    with tempfile.TemporaryDirectory(prefix="h117-tune-") as d:
        panel = load_panel("tuning", Path(d))
        study = optuna.create_study(study_name=HID, storage=f"sqlite:///{DB}", direction="maximize")
        study.set_user_attr("prereg_sha256", digest)
        for arm in ARMS:
            study.enqueue_trial({"arm": arm})

        def objective(trial: optuna.Trial) -> float:
            arm = trial.suggest_categorical("arm", list(ARMS))
            tape = signals(panel.x, arm)
            for book in BOOKS:
                print(f"tuning trial={trial.number} arm={arm} {book}", flush=True)
                r = replay(panel, arm, tape, book, 1)
                save_once(trial_path(arm, book), r)
                for key in (
                    "n_trades",
                    "net_pnl_usd",
                    "payoff_ratio",
                    "auto_reverses_total",
                    "auto_reentries_total",
                    "unprotected_shares_count",
                ):
                    trial.set_user_attr(f"{book}.{key}", r[key])
            return float(np.mean(list(r["daily_pnl"].values())))

        study.optimize(objective, n_trials=len(ARMS))
        lock = {
            "arm": study.best_params["arm"],
            "trial": study.best_trial.number,
            "value": study.best_value,
            "prereg_sha256": digest,
            "locked_utc": now(),
            "n_sessions": len(panel.days),
            "n_trials": len(study.trials),
            "trial_results": [
                {"number": t.number, "params": t.params, "value": t.value, "metrics": t.user_attrs}
                for t in study.trials
            ],
        }
        save_once(STAGE / "selection.json", lock)


def evaluation_lock() -> dict:
    digest = verify_lock()
    sel = read(STAGE / "selection.json")
    study = optuna.load_study(study_name=HID, storage=f"sqlite:///{DB}")
    if (
        sel["prereg_sha256"] != digest
        or study.user_attrs.get("prereg_sha256") != digest
        or study.best_params != {"arm": sel["arm"]}
        or sel["trial"] != study.best_trial.number
        or sel["value"] != study.best_value
        or {t.params.get("arm") for t in study.trials} != set(ARMS)
        or sel.get("n_trials") != len(study.trials)
        or len(study.trials) != len(ARMS)
        or any(t.state != optuna.trial.TrialState.COMPLETE for t in study.trials)
    ):
        raise ValueError("selection/Optuna/prereg mismatch")
    return sel


def tuning_coverage_failures(arm: str) -> dict[str, int]:
    study = optuna.load_study(study_name=HID, storage=f"sqlite:///{DB}")
    trials = [t for t in study.trials if t.params.get("arm") == arm]
    if len(trials) != 1:
        raise ValueError(f"missing or ambiguous Optuna trial for arm={arm!r}")
    attrs = trials[0].user_attrs
    out: dict[str, int] = {}
    for book in BOOKS:
        json_breach = int(read(trial_path(arm, book))["unprotected_shares_count"])
        optuna_key = f"{book}.unprotected_shares_count"
        if optuna_key not in attrs:
            raise ValueError(f"missing Optuna coverage attribute {optuna_key!r}")
        optuna_breach = int(attrs[optuna_key])
        if json_breach != optuna_breach:
            raise ValueError(
                f"Optuna/JSON coverage mismatch for {arm}.{book}: "
                f"json={json_breach} optuna={optuna_breach}"
            )
        if json_breach != 0:
            out[book] = json_breach
    return out


def validate(split: str) -> None:
    if split not in ("holdout", "bear"):
        raise ValueError("not an adjudication window")
    sel = evaluation_lock()
    arm = sel["arm"]
    if tuning_coverage_failures(arm):
        raise ValueError(
            "tuning rejected: cannot open reserved validation data with uncovered shares"
        )
    where = STAGE / split
    # An immutable START receipt is made BEFORE reading any bars or running a node.
    # A crash mid-replay is not permission to reopen this block.
    save_once(
        where / "started.json",
        {
            "prereg_sha256": sel["prereg_sha256"],
            "selected_sha256": sha(STAGE / "selection.json"),
            "utc": now(),
            "window": WINDOWS[split],
        },
    )
    with tempfile.TemporaryDirectory(prefix=f"h117-{split}-") as d:
        panel = load_panel(split, Path(d))
        tape = signals(panel.x, arm)
        for book in BOOKS:
            for mult in (1, 2):
                print(f"{split} {arm} {book} {mult}x", flush=True)
                sheet = (
                    SHEETS / f"nautilus_{split}.html" if book == BOOKS[-1] and mult == 1 else None
                )
                rep = replay(panel, arm, tape, book, mult, sheet)
                save_once(where / f"{book}_{mult}x.json", rep)
        save_once(
            where / "finished.json",
            {
                "sessions": len(panel.days),
                "window": WINDOWS[split],
                "bars_in_replay": panel.bars,
                "first_session": panel.days[0],
                "last_session": panel.days[-1],
                "signal_cutoff": "at bar close (t_ns+60s)",
                "utc": now(),
            },
        )


def l1(split: str, entries: list, mult: int) -> dict:
    """Only real, time-overlapping NBBO and trades for submitted entry decisions earn credit."""
    from tier0_sota import research as res

    root = DATA / "prewall-lake/published-orb"
    a, b = WINDOWS[split]
    ix: dict[tuple[str, str], set] = defaultdict(set)
    for sym, ts, sign in entries:
        ix[sym, datetime.fromtimestamp(ts / 1e9, UTC).date().isoformat()].add((ts, sign))
    found = 0
    receipts: list[dict[str, Any]] = []
    for sym in TRADED:
        for qfile in sorted((root / "quotes" / sym).glob("*.parquet")):
            day = qfile.name[:10]
            tfile = root / "trades" / sym / qfile.name
            if not a <= day <= b or not tfile.is_file():
                continue
            found += 1
            if (sym, day) not in ix:
                continue
            q = pl.read_parquet(qfile, columns=["t_ns", "bp", "bs", "ap", "as"]).sort("t_ns")
            t = pl.read_parquet(tfile, columns=["t_ns", "p", "s"]).sort("t_ns")
            for ts, sign in sorted(ix[sym, day]):
                # Quotes need to bracket the decision; use a fixed 5s markout and
                # the latest quote OBSERVABLE before the order, never the first future quote.
                lo = ts - 2_000_000_000
                hi = ts + 5_000_000_000
                if q.is_empty() or not (
                    q["t_ns"][0] + res.FEED_LATENCY_NS <= ts and q["t_ns"][-1] >= hi
                ):
                    continue
                qwin = q.filter(pl.col("t_ns").is_between(lo, hi))
                twin = t.filter(pl.col("t_ns").is_between(lo, hi))
                known = qwin.filter(pl.col("t_ns") <= ts - res.FEED_LATENCY_NS)
                if known.is_empty() or twin.is_empty() or qwin.height < 2:
                    continue
                bp, ap = known.select("bp", "ap").row(-1)
                if not (0 < bp <= ap and (ap - bp) * 20000 / (ap + bp) <= 35):
                    continue
                if any(
                    r["symbol"] == sym and r["entry_ts_ns"] == ts and r["side"] == sign
                    for r in receipts
                ):
                    continue
                r = res.evaluate_hftbacktest_queue_markout(
                    qwin,
                    twin,
                    symbol=sym,
                    side="BUY" if sign == 1 else "SELL",
                    entry_ts_ns=ts,
                    horizon_ns=5_000_000_000,
                    maker_fee_rate=float(eng.TCA_CALIBRATED_COST_BPS_1X * mult) / 10000,
                )
                receipts.append(
                    {
                        "symbol": sym,
                        "entry_ts_ns": ts,
                        "side": sign,
                        "source": qfile.name,
                        "events": r["events_replayed"],
                        "submitted": r["passive_order_submitted"],
                        "filled": r["passive_filled"],
                        "markout_bps": r["markout_bps"] if r["passive_filled"] else None,
                    }
                )
    vals = [r["markout_bps"] for r in receipts if r["filled"]]
    mean = float(np.mean(vals)) if vals else None
    return {
        "queue_model": "RiskAdverseQueueModel",
        "available_paired_files": found,
        "event_matched_slices": len(receipts),
        "passive_fills": len(vals),
        "mean_markout_bps": mean,
        "gate_1_passed": len(vals) >= 16 and mean is not None and mean >= -20,
        "receipts": receipts,
    }


def paths_positive(rets: np.ndarray) -> tuple[int, int]:
    """Score split-specific OOS test folds across skfolio 8/3 CPCV (56 splits)."""
    from tier0_sota import research as res

    if len(rets) < res.cpcv_min_samples():
        return 0, 0
    cv = res._cpcv()
    split_means = [
        float(np.mean(rets[np.concatenate(te) if isinstance(te, (list, tuple)) else te]))
        for _, te in cv.split(rets[:, None])
    ]
    return sum(m > 0 for m in split_means), len(split_means)


def six_gates(r: dict, queue: dict, trials: list[dict], k: int) -> dict:
    from tier0_sota import research as res

    if any(list(t["daily_pnl"]) != list(trials[0]["daily_pnl"]) for t in trials):
        raise ValueError("unaligned tuning days for PBO")
    daily = [np.asarray(list(t["daily_pnl"].values())) for t in trials]
    native = [np.asarray([v[1] for v in t["trades"]]) for t in trials]
    arr = np.asarray([v[1] for v in r["trades"]])
    pbo = res._compute_cpcv_pbo(daily)
    variance = res._compute_empirical_trial_sr_variance(native)
    f = res.falsify_trade_returns(arr, n_trials_total=k, pbo=pbo, variance_trials=variance)
    pos, n = paths_positive(arr)
    gates = {"1_l1": queue["gate_1_passed"], **f["gate_checks"]}
    gates["3_cpcv_oos_positive"] &= n > 0 and pos >= int(math.ceil(n * 16 / 21))
    gates["4_dsr_pbo_credible"] &= variance is not None
    return {
        **{key: v for key, v in r.items() if key not in ("entries", "daily_pnl", "trades")},
        "n_trials_total": k,
        "l1_markout": queue,
        "six_gates": gates,
        "gates_passed_count": sum(gates.values()),
        "falsification": f,
        "positive_paths": pos,
        "oos_paths": n,
        "tuning_trial_sr_variance": variance,
        "verdict": "PROMOTE" if all(gates.values()) else "DISCARD",
    }


def attribution() -> None:
    """Tuning-only descriptive model; neither SHAP nor the label participates in the strategy."""
    import lightgbm as lgb
    import shap
    from ml4t.diagnostic.api import analyze_ml_importance
    from ml4t.diagnostic.visualization import FeatureImportanceDashboard

    with tempfile.TemporaryDirectory(prefix="h117-attribution-") as d:
        panel = load_panel("tuning", Path(d))
        # Exact 3-min label only inside a session, purged at the date split.
        df = (
            panel.x.with_columns(
                (pl.col("c").shift(-3).over(["symbol", "day"]) / pl.col("c") - 1).alias("target"),
                (pl.col("ts").shift(-3).over(["symbol", "day"]) - pl.col("ts")).alias("horizon"),
            )
            .filter(pl.col("horizon") == 3 * MINUTE)
            .drop_nulls([*FEATURES, "target"])
            .sort(["day", "ts", "symbol"])
        )
        cut = panel.days[3 * len(panel.days) // 4]
        tr, te = df.filter(pl.col("day") < cut), df.filter(pl.col("day") >= cut)
        te = te.gather_every(max(1, te.height // 180))
        model = lgb.LGBMRegressor(
            n_estimators=32, max_depth=4, num_leaves=12, n_jobs=2, verbosity=-1, random_state=117
        )
        model.fit(tr.select(FEATURES).to_numpy(), tr["target"].to_numpy())
        x, y = te.select(FEATURES).to_numpy(), te["target"].to_numpy()
        imp = analyze_ml_importance(
            model, x, y, feature_names=FEATURES, methods=["mdi", "pfi", "shap"], random_state=117
        )
        SHEETS.mkdir(parents=True, exist_ok=True)
        FeatureImportanceDashboard(
            title="H117 tuning-only: next 3-min raw return", n_top_features=len(FEATURES)
        ).save(str(SHEETS / "ml4t_feature_importance.html"), imp)
        sv = shap.TreeExplainer(model, feature_names=FEATURES)(x)
        shap.save_html(str(SHEETS / "shap_force.html"), shap.plots.force(sv[0]))
        axes = shap.plots.beeswarm(sv, show=False)
        if axes is None:
            raise RuntimeError("SHAP did not return its beeswarm axes")
        axes.figure.savefig(SHEETS / "shap_beeswarm.png", bbox_inches="tight")


def summary_sheets(split: str = "holdout") -> None:
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet
    from nautilus_trader.analysis.tearsheet import create_tearsheet_from_stats

    from tier0_sota import research as res

    if split == "tuning":
        r = read(trial_path(evaluation_lock()["arm"], BOOKS[-1]))
    elif split == "holdout":
        r = read(STAGE / split / "COMBINED_AUTOREVERSE_1x.json")
    else:
        raise ValueError("invalid tearsheet window")
    pnl = r["daily_pnl"]
    equity = 100000 + np.cumsum(list(pnl.values()))
    ret = np.diff(np.r_[100000.0, equity]) / np.r_[100000.0, equity[:-1]]
    if split == "tuning":
        ret_series = (
            pl.DataFrame({"ts": list(pnl), "ret": ret})
            .with_columns(pl.col("ts").str.to_datetime(time_zone="UTC"))
            .to_pandas()
            .set_index("ts")["ret"]
        )
        create_tearsheet_from_stats(
            {
                "USD": {
                    "PnL (total)": r["net_pnl_usd"],
                    "Avg Winner": r["avg_winner_usd"],
                    "Avg Loser": r["avg_loser_usd"],
                }
            },
            {},
            {"Round-trip trades": r["n_trades"]},
            ret_series,
            title="H117 selected arm, tuning only (archived native fills)",
            output_path=str(SHEETS / "nautilus_tuning_from_stats.html"),
        )
    generate_backtest_tearsheet(
        returns=pl.Series("return", ret),
        equity_curve=pl.DataFrame(
            {"timestamp": pl.Series(list(pnl)).str.to_date(), "equity": equity}
        ),
        template="full",
        interactive=True,
        include_statistical=False,
        title=f"H117 AR {split}, daily realized equity",
        output_path=SHEETS / f"ml4t_backtest_{split}.html",
    )
    res._cpcv().plot_train_test_folds().write_html(str(SHEETS / "skfolio_cpcv.html"))


def digest_path(book: str, mult: int, split: str) -> Path:
    return STAGE / split / f"{book}_{mult}x.json"


def _commit_dossier_and_ledger(d: dict[str, Any], row_base: dict[str, Any], ledger: Any) -> None:
    """Persist dossier SHA into ledger BEFORE committing exclusive dossier path."""
    if DOSSIER.exists():
        raise FileExistsError(f"dossier already exists: {DOSSIER}")
    raw = encoded(d)
    dossier_sha = hashlib.sha256(raw).hexdigest()
    tmp = DOSSIER.with_suffix(".json.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    ledger_written = False
    try:
        row = row_base | {"dossier_sha256": dossier_sha}
        ledger.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        ledger.flush()
        os.fsync(ledger.fileno())
        ledger_written = True
        os.replace(tmp, DOSSIER)
    except Exception:
        if not ledger_written:
            tmp.unlink(missing_ok=True)
        raise


def recover_staged_dossier(ledger_path: Path = LEDGER, dossier_path: Path = DOSSIER) -> bool:
    """Promote a staged dossier left behind if os.replace failed after ledger fsync."""
    tmp = dossier_path.with_suffix(".json.tmp")
    if dossier_path.exists() or not tmp.is_file():
        return False
    rows = [json.loads(x) for x in ledger_path.read_text().splitlines() if x.strip()]
    h_rows = [r for r in rows if r.get("hypothesis_id") == HID]
    if len(h_rows) != 1 or h_rows[0].get("dossier_sha256") != sha(tmp):
        raise ValueError("staged dossier digest does not match ledger record")
    os.replace(tmp, dossier_path)
    return True


def adjudicate() -> None:
    import fcntl
    from importlib.metadata import version

    sel = evaluation_lock()
    verify_lock()
    outputs = {}
    for split in ("holdout", "bear"):
        finished = read(STAGE / split / "finished.json")
        books = {}
        for book in BOOKS:
            both = {}
            for mult in (1, 2):
                r = read(digest_path(book, mult, split))
                both[f"{mult}x"] = (r, l1(split, r["entries"], mult))
            books[book] = both
        outputs[split] = (finished, books)

    with LEDGER.open("a+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        prior = ledger_k(LEDGER)
        k = prior + sel["n_trials"]
        evidence = {}
        for split, (finished, books) in outputs.items():
            legs = {}
            for book, both in books.items():
                trials = [read(trial_path(arm, book)) for arm in ARMS]
                legs[book] = {cost: six_gates(r, lq, trials, k) for cost, (r, lq) in both.items()}
            evidence[split] = {"coverage": finished, "books": legs}
        ar = evidence["holdout"]["books"][BOOKS[-1]]["1x"]
        all_reps = [
            r for v in evidence.values() for both in v["books"].values() for r in both.values()
        ]
        uncovered = max(r["unprotected_shares_count"] for r in all_reps)
        # Historical locate inventory was unavailable. Never promote a simulated borrow.
        constraints = {
            "six_gates_every_holdout_book_cost": all(
                r["gates_passed_count"] == 6
                for both in evidence["holdout"]["books"].values()
                for r in both.values()
            ),
            "ar_payoff_above_one": (ar["payoff_ratio"] or 0) > 1,
            "ar_reversals_exercised": ar.get("filled_auto_reverses", ar["auto_reverses_total"]) > 0,
            "ar_reentries_exercised": ar.get("filled_auto_reentries", ar["auto_reentries_total"])
            > 0,
            "no_uncovered_shares": uncovered == 0,
            "no_exposure_across_missing_tape": not any(
                r["outside_window_exposures"] or r["open_positions_at_eof"] for r in all_reps
            ),
            "bear_positive_all_books_costs": all(
                r["net_pnl_usd"] > 0
                for both in evidence["bear"]["books"].values()
                for r in both.values()
            ),
            "verified_historical_stock_locates": False,
        }
        verdict = "PROMOTE" if all(constraints.values()) else "DISCARD"
        d: dict[str, Any] = BASE | {
            "schema_version": "tier0.h117.dossier.v1",
            "created_utc": now(),
            "verdict": verdict,
            "prereg_sha256": sha(PREREG),
            "selection_sha256": sha(STAGE / "selection.json"),
            "selected_arm": sel["arm"],
            "tuning_trials": sel["trial_results"],
            "trial_accounting": {
                "prior_at_prereg": read(PREREG)["prior_cumulative_K"],
                "prior_at_append": prior,
                "trials_evaluated": sel["n_trials"],
                "cumulative_K_after": k,
            },
            "payoff_ratio": ar["payoff_ratio"],
            "auto_reverses_total": ar["auto_reverses_total"],
            "auto_reentries_total": ar["auto_reentries_total"],
            "unprotected_shares_count": uncovered,
            "headline_scope": (
                "holdout COMBINED_AUTOREVERSE 1x; uncovered is maximum "
                "across all evaluation replays"
            ),
            "constraints": constraints,
            "holdout_six_gate": evidence["holdout"]["books"],
            "holdout_coverage": evidence["holdout"]["coverage"],
            "bear_stress": evidence["bear"],
            "tearsheets": {p.name: sha(p) for p in sorted(SHEETS.iterdir()) if p.is_file()},
            "versions": {
                p: version(p)
                for p in (
                    "nautilus_trader",
                    "optuna",
                    "hftbacktest",
                    "skfolio",
                    "ml4t-diagnostic",
                    "arch",
                    "statsmodels",
                    "shap",
                    "mlflow",
                )
            },
            "notes": [
                "Historical stress predates tuning; retrospective, not a walk-forward deployment.",
                "Closed-position PnL after commissions and simulated same-day CTB, "
                "chronological returns. Unallocated CTB and remaining exposures are reported "
                "separately.",
                "Opening-window tape plus XNYS closing prints, not an all-day strategy. "
                "Session-sampled coverage is not proof of continuous intrabar protection.",
                "The same fixed strategy is held across all CPCV splits: recombined paths "
                "are not independent bets.",
                "Stock locates simulated, not verified; corporate-action module armed, 2022-23 "
                "universe raw/split source unavailable. No postwall surrogate.",
            ],
        }
        validate_dossier(d)
        if ledger_k(LEDGER) != prior:
            raise RuntimeError(
                "non-cooperating ledger writer during analysis; no ledger or dossier committed"
            )
        row_base = BASE | {
            "study_id": HID,
            "row_type": "TRIAL",
            "is_trial": True,
            "objective_kind": "RETURN",
            "counted_in_K": True,
            "registered_hypothesis": True,
            "prior_cumulative_K": prior,
            "cumulative_K_after": k,
            "trials_evaluated": sel["n_trials"],
            "headline_arm": sel["arm"],
            "prereg_path": PREREG.name,
            "prereg_sha256": sha(PREREG),
            "verdict": verdict,
            "per_leg_verdict": {
                b: "PROMOTE"
                if all(r["gates_passed_count"] == 6 for r in costs.values())
                else "DISCARD"
                for b, costs in d["holdout_six_gate"].items()
            },
            "recorded_at_utc": now(),
        }
        _commit_dossier_and_ledger(d, row_base, ledger)


def no_evaluation() -> dict:
    return {
        book: {
            cost: {
                "executed": False,
                "six_gates": None,
                "gates_passed_count": None,
                "reason": "selected tuning arm breached mandatory protective coverage",
            }
            for cost in ("1x", "2x")
        }
        for book in BOOKS
    }


def rejection() -> None:
    """Count a genuinely evaluated family once; never call missing holdout metrics zero."""
    import fcntl
    from importlib.metadata import version

    sel = evaluation_lock()
    breaches = tuning_coverage_failures(sel["arm"])
    if not breaches or any((STAGE / split).exists() for split in ("holdout", "bear")):
        raise ValueError("not a tuning-only safety rejection")
    # These are forensic statistics on TUNING, not surrogate evidence for either reserved window.
    inputs = {}
    for book in BOOKS:
        r = read(trial_path(sel["arm"], book))
        inputs[book] = r, l1("tuning", r["entries"], 1), [read(trial_path(a, book)) for a in ARMS]
    with LEDGER.open("a+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        prior = ledger_k(LEDGER)
        k = prior + len(ARMS)
        tune = {b: six_gates(r, q, cohort, k) for b, (r, q, cohort) in inputs.items()}
        ar = tune[BOOKS[-1]]
        d = BASE | {
            "schema_version": "tier0.h117.dossier.v1",
            "created_utc": now(),
            "verdict": "DISCARD",
            "disposition": "TUNING_REJECTED_PROTECTIVE_COVERAGE",
            "selected_arm": sel["arm"],
            "prereg_sha256": sha(PREREG),
            "selection_sha256": sha(STAGE / "selection.json"),
            "tuning_trials": sel["trial_results"],
            "tuning_six_gate_1x": tune,
            "trial_accounting": {
                "prior_at_prereg": read(PREREG)["prior_cumulative_K"],
                "prior_at_append": prior,
                "trials_evaluated": len(ARMS),
                "cumulative_K_after": k,
            },
            "payoff_ratio": ar["payoff_ratio"],
            "auto_reverses_total": ar["auto_reverses_total"],
            "auto_reentries_total": ar["auto_reentries_total"],
            "unprotected_shares_count": max(breaches.values()),
            "headline_scope": "Selected arm, tuning AR 1x; max uncovered across tuning books.",
            "constraints": {"no_uncovered_shares": False},
            "coverage_breaches": breaches,
            "forensic_receipts": {
                p.name: sha(p)
                for p in (
                    STAGE / "tuning_protective_coverage_witness.json",
                    STAGE / "l1_infrastructure_control.json",
                )
                if p.is_file()
            },
            "holdout_coverage": {
                "executed": False,
                "sessions_evaluated": 0,
                "window": WINDOWS["holdout"],
            },
            "holdout_six_gate": no_evaluation(),
            "bear_stress": {
                "executed": False,
                "sessions_evaluated": 0,
                "source_sessions": 501,
                "window": WINDOWS["bear"],
                "books": no_evaluation(),
            },
            "versions": {
                p: version(p)
                for p in (
                    "nautilus_trader",
                    "hftbacktest",
                    "skfolio",
                    "optuna",
                    "arch",
                    "ml4t-diagnostic",
                    "statsmodels",
                    "shap",
                    "mlflow",
                )
            },
            "tearsheets": {p.name: sha(p) for p in sorted(SHEETS.iterdir()) if p.is_file()},
            "notes": [
                "Numeric returns, coverage and gates refer only to tuning.",
                "Peak uncovered quantity is neither a unique-share count nor a duration.",
                "Coverage includes active tagged flatten orders; EOF-only counts are separate.",
                "Borrow availability simulated, not a historical locate. No paper/live trading.",
            ],
        }
        validate_dossier(d)
        if ledger_k(LEDGER) != prior:
            raise RuntimeError("ledger changed before append; recompute statistics without replay")
        row_base = BASE | {
            "study_id": HID,
            "row_type": "TRIAL",
            "is_trial": True,
            "counted_in_K": True,
            "objective_kind": "RETURN",
            "registered_hypothesis": True,
            "trials_evaluated": len(ARMS),
            "prior_cumulative_K": prior,
            "cumulative_K_after": k,
            "headline_arm": sel["arm"],
            "prereg_sha256": sha(PREREG),
            "prereg_path": PREREG.name,
            "verdict": "DISCARD",
            "disposition": d["disposition"],
            "per_leg_verdict": dict.fromkeys(BOOKS, "NOT_EVALUATED_HOLDOUT"),
            "recorded_at_utc": now(),
        }
        _commit_dossier_and_ledger(d, row_base, ledger)


def validate_dossier(d: dict) -> None:
    if any(d.get(k) != v for k, v in BASE.items()) or set(d["holdout_six_gate"]) != set(BOOKS):
        raise ValueError("invalid H117 dossier scope")
    unavailable = d.get("disposition") == "TUNING_REJECTED_PROTECTIVE_COVERAGE"
    if unavailable and not (
        d["unprotected_shares_count"] > 0
        and not d["holdout_coverage"]["executed"]
        and not d["bear_stress"]["executed"]
        and d["verdict"] == "DISCARD"
    ):
        raise ValueError("unsupported safety rejection")
    for window in (d["holdout_six_gate"], d["bear_stress"]["books"]):
        if set(window) != set(BOOKS):
            raise ValueError("missing book")
        for costs in window.values():
            if set(costs) != {"1x", "2x"} or any(
                (
                    r.get("executed") is not False
                    or r["six_gates"] is not None
                    or r["gates_passed_count"] is not None
                )
                if unavailable
                else (
                    not isinstance(r["six_gates"], dict)
                    or len(r["six_gates"]) != 6
                    or r["gates_passed_count"] != sum(bool(v) for v in r["six_gates"].values())
                )
                for r in costs.values()
            ):
                raise ValueError("missing cost/gate")
    if d["verdict"] != ("PROMOTE" if all(d["constraints"].values()) else "DISCARD"):
        raise ValueError("verdict conflicts with hard constraints")
    encoded(d)


def host_upload() -> None:
    """Standalone host-only entry point. Re-entrant after partial artifact/trial upload."""
    import fcntl
    import hashlib
    import json
    import math
    import os
    from pathlib import Path

    import optuna
    from mlflow.tracking import MlflowClient
    from optuna.distributions import distribution_to_json

    stage = Path(__file__).resolve().parent
    manifests = stage.parent
    dossier_path = manifests / "h117_prewall_dossier.json"
    prereg_path = manifests / "prewall_h117_prereg.json"
    d = json.loads(dossier_path.read_bytes())
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    if prereg_sha != d["prereg_sha256"]:
        raise ValueError("preregistration file digest does not match dossier")
    name = d["hypothesis_id"]
    source = optuna.load_study(
        study_name=name, storage=f"sqlite:///{stage / 'h117_optuna_stage.db'}"
    )
    if source.user_attrs.get("prereg_sha256") != d["prereg_sha256"]:
        raise ValueError("staging Optuna study preregistration digest mismatch")
    db = Path.home() / "tier0-sota-state/mlflow/optuna.db"
    if not db.is_file():
        raise FileNotFoundError("expected existing host Optuna database")
    try:
        from scripts.resolve_tailnet_host import resolve_mlflow_tracking_uri

        tracking_uri = resolve_mlflow_tracking_uri()
    except ImportError:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip() or "http://127.0.0.1:15000"
    client = MlflowClient(tracking_uri=tracking_uri)
    if client.get_experiment("17").lifecycle_stage != "active":
        raise RuntimeError("MLflow experiment 17 not active")

    def fingerprint(t):
        return (
            t.number,
            t.params,
            t.values,
            t.state.name,
            t.user_attrs,
            {k: distribution_to_json(v) for k, v in t.distributions.items()},
        )

    def log_run(key, params, metrics, files):
        runs = client.search_runs(["17"], filter_string=f"tags.h117_key = '{key}'")
        if len(runs) > 1:
            raise ValueError(f"nonunique upload identity: {key}")
        run = (
            runs[0]
            if runs
            else client.create_run("17", tags={"h117_key": key, "mlflow.runName": key})
        )
        rid = run.info.run_id
        if run.data.tags.get("h117_complete") == d["prereg_sha256"]:
            return
        for k, v in params.items():
            client.log_param(rid, k, v)
        for k, v in metrics.items():
            if (
                isinstance(v, (int, float))
                and math.isfinite(v)
                and run.data.metrics.get(k) != float(v)
            ):
                client.log_metric(rid, k, float(v))
        for p in files:
            if p.is_dir():
                client.log_artifacts(rid, str(p), artifact_path=p.name)
            else:
                client.log_artifact(rid, str(p))
        client.set_terminated(rid)
        client.set_tag(rid, "h117_complete", d["prereg_sha256"])

    with (stage / "host_upload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = optuna.create_study(
            study_name=name, storage=f"sqlite:///{db}", direction="maximize", load_if_exists=True
        )
        if target.trials and target.user_attrs.get("prereg_sha256") != d["prereg_sha256"]:
            raise ValueError("existing host study belongs to another registration")
        if len(target.trials) > len(source.trials) or target.direction != source.direction:
            raise ValueError("Optuna target conflicts with source")
        target.set_user_attr("prereg_sha256", d["prereg_sha256"])
        for i, t in enumerate(source.trials):
            if i >= len(target.trials):
                target.add_trial(t)
            if fingerprint(target.trials[i]) != fingerprint(t):
                raise ValueError("host trial does not match staging")
            log_run(
                f"H117.trial.{i}",
                t.params,
                {"objective": t.value, **t.user_attrs},
                sorted((stage / "tuning").glob(f"{t.params['arm']}_*.json")),
            )
        for t in source.trials:
            for p in sorted((stage / "tuning").glob(f"{t.params['arm']}_*.json")):
                book = p.stem.removeprefix(t.params["arm"] + "_")
                report = json.loads(p.read_bytes())
                diagnostic = (
                    d.get("tuning_six_gate_1x", {}).get(book, {})
                    if t.params["arm"] == d["selected_arm"]
                    else {}
                )
                log_run(
                    f"H117.tuning.{p.stem}",
                    {"arm": t.params["arm"], "book": book, "cost": "1x"},
                    {
                        **report,
                        **report.get("modules", {}),
                        **diagnostic.get("falsification", {}),
                        **diagnostic.get("six_gates", {}),
                        **diagnostic.get("l1_markout", {}),
                    },
                    [p],
                )
        for split in ("holdout", "bear"):
            for path in sorted((stage / split).glob("*x.json")):
                r = json.loads(path.read_bytes())
                section = d["holdout_six_gate"] if split == "holdout" else d["bear_stress"]["books"]
                book, cost = path.stem.rsplit("_", 1)
                f = section[book][cost]
                log_run(
                    f"H117.{split}.{path.stem}",
                    {"book": book, "cost": cost, "arm": d["selected_arm"]},
                    {**r, **f["falsification"], **f["six_gates"], **f["l1_markout"]},
                    [path],
                )
        files = [
            dossier_path,
            manifests / "prewall_h117_prereg.json",
            manifests / "tearsheets/h117",
            *[
                p
                for p in sorted(stage.iterdir())
                if p.name not in ("host_upload.lock",)
                and not p.name.endswith(("-wal", "-shm", "-journal"))
            ],
        ]
        log_run(
            "H117.dossier",
            {"verdict": d["verdict"], "arm": d["selected_arm"]},
            {**d, **d["trial_accounting"]},
            files,
        )


def stage_upload() -> None:
    import inspect

    text = inspect.getsource(host_upload) + '\n\nif __name__ == "__main__":\n    host_upload()\n'
    p = STAGE / "upload_h117_mlflow_optuna.py"
    if p.exists() and p.read_text() != text:
        raise ValueError("staged upload script drift")
    if not p.exists():
        with p.open("x") as f:
            f.write(text)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "preregister",
            "tune",
            "holdout",
            "bear",
            "attribution",
            "summaries",
            "adjudicate",
            "stage-upload",
            "reject-coverage",
            "tuning-summaries",
        ),
    )
    stage = p.parse_args().stage
    if stage in ("holdout", "bear"):
        validate(stage)
    else:
        {
            "preregister": preregister,
            "tune": tuning,
            "attribution": attribution,
            "summaries": summary_sheets,
            "adjudicate": adjudicate,
            "stage-upload": stage_upload,
            "reject-coverage": rejection,
            "tuning-summaries": lambda: summary_sheets("tuning"),
        }[stage]()


if __name__ == "__main__":
    main()
