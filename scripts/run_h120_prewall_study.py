"""Frozen H120 owner-philosophy A/B study.

Evaluates early-entry + climax reversal + adverse cut + ultra-liquid min-trail.
Single-pass causal pre-wall (<= 2026-10-15) evaluation:
- register: seals pre-Holdout per-symbol ultra-liquid min_trailing_pct calibration & SHA lock.
- evaluate: opens Holdout (2025-11-11..2026-10-15) exactly once, sealing native + L1 receipts.
- finalize: scores sealed receipts via skfolio 8/3 CPCV, ml4t-diagnostic, arch SPA,
  statsmodels HAC, renders official HTML tearsheets, appends 1 ledger row, publishes dossier.
- upload-host: uploads verified artifacts to Optuna Study 15 & MLflow Exp 17.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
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
from nautilus_trader.persistence import DataCatalogConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import run_h117_prewall_study as opening  # noqa: E402
from scripts import run_h119_prewall_study as h119  # noqa: E402
from scripts.resolve_tailnet_host import resolve_mlflow_tracking_uri  # noqa: E402
from scripts.run_h118_prewall_study import positive_paths  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research, risk, sim_modules  # noqa: E402

HID = "H120_EARLY_CLIMAX_ADVERSE_CUT_ULTRALIQUID_V1"
PRIMARY = "philosophy_adverse_cut_climax_ultraliquid"
CONTROL = "baseline_full_stop_no_adverse_cut"
RULES = (PRIMARY, CONTROL)
BOOKS = ("LONG", "SHORT")
COSTS = (1, 2)
SYMBOLS = h119.SYMBOLS
BMS = h119.BMS
DATA = opening.DATA
MAN = opening.MAN
PREREG = MAN / "prewall_h120_prereg.json"
DOSSIER = MAN / "h120_prewall_dossier.json"
LEDGER = opening.LEDGER
STAGE = MAN / "h120_host_upload"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
SHEETS = MAN / "tearsheets/h120"
MINUTE = opening.MINUTE
FEATURES = ["move", "rvol", "extension", "natr", "regime"]
EXPECTED_TEARSHEETS = (
    "ml4t_LONG.html",
    "ml4t_SHORT.html",
    f"nautilus_{PRIMARY}_LONG_1x.html",
    f"nautilus_{PRIMARY}_SHORT_1x.html",
    "shap_tuning_force.html",
    "skfolio_cpcv.html",
)
BASE = opening.BASE | {
    "hypothesis_id": HID,
    "parent_reflection_run": h119.REFLECTION,
    "predecessor": h119.HID,
}
sha, read, encoded, save_once = opening.sha, opening.read, opening.encoded, opening.save_once
causal_corporate_actions = h119.causal_corporate_actions
distinct_cpcv_split_positives = h119.distinct_cpcv_split_positives


def ledger_k(path: Path) -> int:
    """Return latest cumulative K from prewall_trial_ledger.jsonl without inventing priors."""
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    if not rows or any(r.get("hypothesis_id") == HID for r in rows):
        raise ValueError("ledger empty or H120 already counted")
    return opening.read_prior_ledger_cumulative_k(
        path, max(int(r.get("cumulative_K_after") or 0) for r in rows)
    )


def verify_lock() -> str:
    """Verify preregistration JSON matches its SHA-256 lock and pre-wall cutoff."""
    if not PREREG.is_file() or not (STAGE / "prereg_lock.json").is_file():
        raise FileNotFoundError("missing H120 preregistration or lock")
    digest = sha(PREREG)
    lock = read(STAGE / "prereg_lock.json")
    doc = read(PREREG)
    if lock.get("prereg_sha256") != digest or doc.get("hypothesis_id") != HID:
        raise ValueError("H120 preregistration drift")
    disc.assert_pre_wall_date(doc["prewall_cutoff_iso"])
    return digest


def calibrate_per_symbol_min_trail(panel_df: pl.DataFrame) -> dict[str, dict[str, Any]]:
    """Calibrate per-symbol ultra-liquid min_trailing_pct strictly on pre-Holdout tuning bars."""
    out: dict[str, dict[str, Any]] = {}
    for sym in SYMBOLS:
        sub = panel_df.filter(pl.col("symbol") == sym)
        if sub.is_empty():
            raise ValueError(f"missing tuning bars for {sym}")
        med_close_raw = sub.select(pl.col("c").cast(pl.Float64).median()).item()
        med_natr_raw = sub.select(pl.col("natr").cast(pl.Float64).drop_nulls().median()).item()
        med_close = float(med_close_raw) if med_close_raw is not None else 20.0
        med_natr = float(med_natr_raw) if med_natr_raw is not None else 0.015
        med_natr = max(0.002, min(0.02, med_natr))
        spec = eng.compute_non_noise_min_trail_spec(
            symbol=sym,
            entry_price=Decimal(f"{max(1.0, med_close):.4f}"),
            side="LONG",
            session="RTH",
            natr_pct=Decimal(f"{med_natr:.6f}"),
            spread_bps=Decimal("5.0"),
            archetype="EARLY_EP_MOMENTUM_BURST",
            venue_profile="ALPACA_PAPER_1000",
            cost_bps_per_side=eng.TCA_CALIBRATED_COST_BPS_1X,
        )
        out[sym] = {
            "median_close_tuning": round(med_close, 4),
            "median_1m_natr_tuning": round(med_natr, 6),
            "min_trailing_pct": str(spec["non_noise_min_trail_pct"]),
            "ultra_liquid_tier": bool(spec["ultra_liquid_tier"]),
            "adaptive_breakeven_trigger_pct": str(spec["adaptive_breakeven_trigger_pct"]),
        }
    return out


def features(raw: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly backward causal opening, VWAP, extension, and benchmark regime features."""
    return h119.features(raw)


def decisions(
    panel_df: pl.DataFrame,
) -> tuple[dict[tuple[str, str], dict], dict[str, dict[str, int]]]:
    """Build causal single-first-trigger tapes for early ignition & climax reversal."""
    syms = panel_df.sort(["symbol", "ts"])
    tapes: dict[tuple[str, str], dict] = {
        (rule, book): {sym: {} for sym in SYMBOLS} for rule in RULES for book in BOOKS
    }
    stats: dict[str, dict[str, int]] = {
        book: {
            "raw_early_triggers": 0,
            "raw_climax_turns": 0,
            "blocked_opposite": 0,
            "blocked_neutral": 0,
            "blocked_stale": 0,
            "blocked_missing": 0,
            "primary_admitted": 0,
            "control_admitted": 0,
        }
        for book in BOOKS
    }

    seen_first: set[tuple[str, str, str]] = set()
    for row in syms.iter_rows(named=True):
        m = int(row["minute"])
        if not 573 <= m <= 593:
            continue
        sym, day, ts = str(row["symbol"]), str(row["day"]), int(row["ts"])
        if sym not in SYMBOLS:
            continue
        move, rvol, ext, natr = row["move"], row["rvol"], row["extension"], row["natr"]
        hi, lo, op, cl = row["h"], row["l"], row["o"], row["c"]
        if any(v is None or not np.isfinite(float(v)) for v in (move, rvol, ext, natr)):
            continue
        move_f, rvol_f, ext_f, natr_f = float(move), float(rvol), float(ext), float(natr)
        hi_f, lo_f, op_f, cl_f = float(hi), float(lo), float(op), float(cl)

        # Evaluate early-mover ignition first, then oversold / peak climax reversal turns.
        early_sign = 0
        if abs(move_f) >= 0.003 and rvol_f >= 1.25:
            if (
                move_f > 0
                and row["prior_high"] is not None
                and cl_f > float(row["prior_high"])
                and ext_f >= 0
            ):
                early_sign = 1
            elif (
                move_f < 0
                and row["prior_low"] is not None
                and cl_f < float(row["prior_low"])
                and ext_f <= 0
            ):
                early_sign = -1

        climax_sign = 0
        if rvol_f >= 1.4 and hi_f > lo_f:
            stretch = max(0.004, 1.5 * natr_f)
            if (
                ext_f >= stretch
                and (hi_f - cl_f) / (hi_f - lo_f) >= 0.35
                and (cl_f <= op_f or cl_f < (hi_f + lo_f) / 2.0)
            ):
                climax_sign = -1
            elif (
                ext_f <= -stretch
                and (cl_f - lo_f) / (hi_f - lo_f) >= 0.35
                and (cl_f >= op_f or cl_f > (hi_f + lo_f) / 2.0)
            ):
                climax_sign = 1

        if early_sign == 0 and climax_sign == 0:
            continue

        reg = int(row["regime"]) if row["regime"] is not None else 0
        quality = str(row["quality"] or "missing")

        # Control admits only early ignition with neutral/stale allowed.
        if early_sign != 0 and (sym, day, f"CTRL_{early_sign}") not in seen_first:
            seen_first.add((sym, day, f"CTRL_{early_sign}"))
            ctrl_book = "LONG" if early_sign == 1 else "SHORT"
            if not (reg == -early_sign and quality == "fresh"):
                tapes[CONTROL, ctrl_book][sym][ts] = (
                    early_sign,
                    0,
                    reg if quality == "fresh" else 0,
                    natr_f,
                )
                stats[ctrl_book]["control_admitted"] += 1

        # Primary admits causal regime-agreed early ignition plus climax reversals/flattens.
        if early_sign != 0 and (sym, day, f"PRI_{early_sign}") not in seen_first:
            seen_first.add((sym, day, f"PRI_{early_sign}"))
            book = "LONG" if early_sign == 1 else "SHORT"
            stats[book]["raw_early_triggers"] += 1
            if reg == -early_sign and quality == "fresh":
                stats[book]["blocked_opposite"] += 1
            elif quality == "fresh" and reg == early_sign:
                tapes[PRIMARY, book][sym][ts] = (early_sign, 0, reg, natr_f)
                stats[book]["primary_admitted"] += 1
            else:
                stats[book]["blocked_" + ("neutral" if quality == "fresh" else quality)] += 1

        if climax_sign != 0:
            # Record climax turn on both books: in-leg entries + opposite-leg flatten hints.
            turn_book = "LONG" if climax_sign == 1 else "SHORT"
            opp_book = "SHORT" if climax_sign == 1 else "LONG"
            stats[turn_book]["raw_climax_turns"] += 1
            if (
                ts not in tapes[PRIMARY, turn_book][sym]
                and quality == "fresh"
                and reg != -climax_sign
            ):
                tapes[PRIMARY, turn_book][sym][ts] = (0, climax_sign, reg, natr_f)
            if ts not in tapes[PRIMARY, opp_book][sym]:
                tapes[PRIMARY, opp_book][sym][ts] = (
                    0,
                    climax_sign,
                    reg if quality == "fresh" else 0,
                    natr_f,
                )

    return tapes, stats


class PhilosophyStrategy(opening.OpeningStrategy):
    """Owner-philosophy executor: early-entry, climax reversal, adverse cut, min-trail."""

    def configure_h120(
        self,
        *,
        use_adverse_cut: bool,
        use_climax_flatten: bool,
        calibrated_min_trail: Decimal | None,
    ) -> None:
        self._use_adverse_cut = bool(use_adverse_cut)
        self._use_climax_flatten = bool(use_climax_flatten)
        self._calibrated_min_trail = calibrated_min_trail
        self._entry_bar_ts: int | None = None
        self.adverse_cut_exits = 0
        self.climax_flatten_exits = 0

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
        if ts not in self.tape:
            return eng.SignalExecutionStrategy._apply_signal(self, iid, sig, cl, ts, sess, pos)
        ignition, turn, _reg, natr = self.tape[ts]
        self.current_natr = natr
        book_sign = 1 if self.book == "LONG" else -1
        desired: int | None = None
        if pos is not None:
            cur = 1 if pos.is_long else -1
            if self._use_climax_flatten and turn == -cur:
                self.climax_flatten_exits += 1
                desired = 0
            return eng.SignalExecutionStrategy._apply_signal(self, iid, desired, cl, ts, sess, pos)
        if ignition == book_sign or (self._use_climax_flatten and turn == book_sign):
            desired = book_sign
        return eng.SignalExecutionStrategy._apply_signal(self, iid, desired, cl, ts, sess, pos)

    def _submit_entry(self, iid, side, ref, ts_ns, *, re: bool = False):
        if self.coordinator is None:
            raise RuntimeError("missing shared daily fuse")
        dt = eng._et_dt(ts_ns)
        day = dt.date().isoformat()
        if self._cutoff_day == day or dt.hour * 60 + dt.minute >= 594:
            return False
        if ts_ns not in self.tape or not self.coordinator.check_and_latch(ts_ns):
            return False
        r = min(risk.MAX_STOP_LOSS_PCT, Decimal("1.5") * Decimal(str(self.current_natr)))
        self.session_protection["RTH"] = replace(
            eng.SESSION_PROTECTION_24X5["RTH"],
            initial_max_loss_pct=r,
            breakeven_trigger_pct=r,
            natr_trail_mult=Decimal("1.5"),
        )
        submitted = eng.SignalExecutionStrategy._submit_entry(self, iid, side, ref, ts_ns, re=re)
        if submitted:
            self.entries.append((self.sym, ts_ns, 1 if side == "LONG" else -1))
        return submitted

    def on_position_opened(self, event):
        super().on_position_opened(event)
        self._entry_bar_ts = int(event.ts_event)

    def on_bar(self, bar):
        self._just_submitted_flatten_cid = None
        ts = int(bar.ts_event)
        if ts <= getattr(self, "_idle_until", 0):
            self.bars_processed += 1
            self._last_close_bar = bar.close
            return
        super().on_bar(bar)
        iid = self.bar_type.instrument_id
        pos = self._open_pos(iid)
        if (
            self._use_adverse_cut
            and pos is not None
            and not self._closing
            and self._cur_trade_lock_tier == 0
            and self._entry_bar_ts is not None
            and ts > self._entry_bar_ts
        ):
            entry = Decimal(str(pos.avg_px_open))
            cl = Decimal(str(bar.close))
            if entry > Decimal("0"):
                r_stop = min(
                    risk.MAX_STOP_LOSS_PCT, Decimal("1.5") * Decimal(str(self.current_natr))
                )
                floor = self._calibrated_min_trail or Decimal("0.00175")
                adverse_thr = min(r_stop, max(floor, Decimal("0.45") * r_stop))
                adverse_move = ((entry - cl) / entry) if pos.is_long else ((cl - entry) / entry)
                if adverse_move >= adverse_thr:
                    self.adverse_cut_exits += 1
                    sess = self._sess_prof(ts)[0]
                    self._flatten(iid, sess)
                    pos = self._open_pos(iid)
        dt = eng._et_dt(ts)
        if dt.hour * 60 + dt.minute >= 594 and pos is None and not self._active_orders(iid):
            self._idle_until = (
                int(dt.replace(hour=16, minute=0, second=0, microsecond=0).timestamp())
                * 1_000_000_000
            )


def replay(
    panel: opening.Panel,
    tape: dict,
    book: str,
    multiple: int,
    *,
    primary_arm: bool,
    per_symbol_min_trail: dict[str, dict[str, Any]] | None = None,
    actions: tuple = (),
    sheet: Path | None = None,
) -> dict:
    """Execute one NautilusTrader v2 replay for an arm, leg, and cost multiple."""
    cost = eng.TCA_CALIBRATED_COST_BPS_1X * multiple
    venue = "ALPACA_PAPER_1000"
    modules = sim_modules.build_us_equities_sim_modules(
        corp_actions_config=sim_modules.PitCorporateActionsConfig(
            actions=actions, as_of_date_iso=panel.days[-1]
        )
    )
    fill, lat, fee, fidelity = eng.build_sota_fill_and_latency_models(
        venue_profile=venue, cost_bps_per_side=cost, modules=modules, random_seed=120
    )
    types = {s: f"{s}.XNAS-1-MINUTE-LAST-EXTERNAL" for s in tape}
    run_id = "h120"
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
        coordinator = opening.BookDrawdownCoordinator()
        for ix, (sym, bt) in enumerate(types.items()):
            cal_mt = (
                Decimal(str(per_symbol_min_trail[sym]["min_trailing_pct"]))
                if primary_arm and per_symbol_min_trail and sym in per_symbol_min_trail
                else None
            )
            st = PhilosophyStrategy(
                eng.SignalExecutionConfig(
                    nm.BarType.from_str(bt),
                    strategy_id=nm.StrategyId(f"H120-{sym}"),
                    order_id_tag=f"{ix:03d}",
                    cost_bps_per_side=cost,
                    venue_profile=venue,
                    enable_native_5m_bars=False,
                    rth_entry_mode="COLLARED_LIMIT_OTO",
                    emulate_oto_stop=True,
                    enable_half_r_micro_lock=False,
                    r_lock_preset="breathing_compound",
                    min_trailing_pct_override=cal_mt,
                    enable_non_noise_fast_sell=primary_arm,
                    semi_auto_confirmed=True,
                    auto_reverse=False,
                    auto_reentry=primary_arm,
                    reentry_cooldown_secs=60,
                    min_reentry_lock_tier=1,
                    shortable=sym != "SOXS",
                )
            )
            st.configure_h120(
                use_adverse_cut=primary_arm,
                use_climax_flatten=primary_arm,
                calibrated_min_trail=cal_mt,
            )
            st.bind(sym, book, 1.5, tape[sym], coordinator=coordinator)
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
                title=f"H120 {sheet.stem}",
                currency=nm.Currency.from_str("USD"),
            )
        cache = node.get_engine_cache(run_id)
        positions = list(cache.positions_open())
        borrow = next(m for m in modules if isinstance(m, sim_modules.ShortBorrowCtbRecallModule))
        fees = {(r["symbol"], r["session_date"]): float(r["fee_usd"]) for r in borrow.ctb_accruals}
        trades = []
        for st in strats:
            for ts, pnl, notional, is_short in st.trades:
                day = datetime.fromtimestamp(ts / 1e9, UTC).date().isoformat()
                net = pnl - (fees.pop((st.sym, day), 0.0) if is_short else 0.0)
                trades.append((ts, net / notional, net))
        reconciled_leftover = sum(fees.values())
        trades.sort(key=lambda r: r[0])
        by_day = dict.fromkeys(panel.days, 0.0)
        for ts, _, net in trades:
            by_day[datetime.fromtimestamp(ts / 1e9, UTC).date().isoformat()] += net
        usd = [r[2] for r in trades]
        wins = [u for u in usd if u > 0]
        losses = [u for u in usd if u < 0]
        aw = float(np.mean(wins)) if wins else None
        al = float(np.mean(losses)) if losses else None
        eof = 0
        for p in positions:
            pos_qty = int(abs(p.quantity.as_double()))
            working_qty = sum(
                int(opening._working_exit_qty(st, p.instrument_id, p))
                for st in strats
                if st.sym == str(p.instrument_id.symbol)
            )
            eof += max(0, pos_qty - working_qty)
        return {
            "trades": trades,
            "daily_pnl": by_day,
            "entries": sorted(e for st in strats for e in st.entries),
            "n_trades": len(trades),
            "bars_processed": sum(st.bars_processed for st in strats),
            "avg_winner_usd": aw,
            "avg_loser_usd": al,
            "payoff_ratio": aw / abs(al) if aw and al else None,
            "adverse_cut_exits": sum(st.adverse_cut_exits for st in strats),
            "climax_flatten_exits": sum(st.climax_flatten_exits for st in strats),
            "fast_sell_exits": sum(st.fast_sell_exits for st in strats),
            "unprotected_shares_count": max(eof, *(st.max_uncovered for st in strats)),
            "max_shares_without_working_stop": max(st.max_without_stop for st in strats),
            "eof_unprotected_shares": eof,
            "open_positions_at_eof": len(positions),
            "outside_window_exposures": sum(st.gap_exposures for st in strats),
            "unallocated_borrow_usd": 0.0,
            "reconciled_carry_borrow_usd": reconciled_leftover,
            "modules": opening._extract_sim_modules_diagnostics(modules),
            "net_pnl_usd": sum(usd) - reconciled_leftover,
            "cost_bps_per_side": float(cost),
            "fidelity": fidelity,
            "max_lock_tier": max(st.max_lock_tier for st in strats),
        }
    finally:
        node.dispose()


def register():
    """Lock H120 preregistration & pre-Holdout per-symbol min-trail table before Holdout access."""
    tuning = h119.load_panel("tuning", None)
    per_symbol_trail = calibrate_per_symbol_min_trail(tuning.x)
    k = ledger_k(LEDGER)
    doc = BASE | {
        "schema_version": "tier0.h120.preregistration.v1",
        "registered_at_utc": opening.now(),
        "prior_cumulative_K": k,
        "trials_planned": 4,
        "cumulative_K_if_run": k + 4,
        "universe": list(SYMBOLS),
        "benchmarks": list(BMS),
        "window_holdout": list(opening.WINDOWS["holdout"]),
        "window_tuning_for_per_symbol_calibration": list(opening.WINDOWS["tuning"]),
        "per_symbol_min_trailing_calibration": per_symbol_trail,
        "arms": {
            PRIMARY: {
                "early_window_et": "09:33..09:53",
                "climax_reversal": True,
                "below_entry_adverse_cut": True,
                "per_symbol_ultraliquid_min_trail": True,
                "fast_sell_enabled": True,
                "auto_reentry": True,
            },
            CONTROL: {
                "early_window_et": "09:33..09:53",
                "climax_reversal": False,
                "below_entry_adverse_cut": False,
                "per_symbol_ultraliquid_min_trail": False,
                "fast_sell_enabled": False,
                "auto_reentry": False,
            },
        },
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "nautilus_trader",
                "hftbacktest",
                "skfolio",
                "ml4t-diagnostic",
                "shap",
                "optuna",
            )
        },
    }
    save_once(PREREG, doc)
    save_once(STAGE / "prereg_lock.json", {"hypothesis_id": HID, "prereg_sha256": sha(PREREG)})


def _native_job(rule, book, mult, path, days, total, tape, cal, actions, digest):
    key = f"{rule}_{book}_{mult}x"
    print("Starting H120 native", key, flush=True)
    report = replay(
        opening.Panel(path, pl.DataFrame(), days, total),
        tape,
        book,
        mult,
        primary_arm=(rule == PRIMARY),
        per_symbol_min_trail=cal,
        actions=actions,
        sheet=SHEETS / f"nautilus_{key}.html" if rule == PRIMARY and mult == 1 else None,
    )
    if report["bars_processed"] != total or any(
        s != (1 if book == "LONG" else -1) or ts not in tape[sym]
        for sym, ts, s in report["entries"]
    ):
        raise ValueError("incomplete native tape or unarmed submission")
    report["prereg_sha256"] = digest
    out_path = STAGE / f"{key}.json"
    save_once(out_path, report)
    print("H120 native complete", key, report["n_trades"], flush=True)
    return out_path.name, sha(out_path)


def evaluate(workers: int):
    """Open Holdout exactly once and seal both native replays and L1 markout receipts."""
    digest = verify_lock()
    if workers < 1:
        raise ValueError("workers must be positive")
    prereg_doc = read(PREREG)
    cal = prereg_doc["per_symbol_min_trailing_calibration"]
    save_once(STAGE / "holdout_started.json", {"prereg_sha256": digest, "utc": opening.now()})
    with tempfile.TemporaryDirectory(prefix="h120-") as tmp:
        panel = h119.load_panel("holdout", Path(tmp))
        if set(panel.days) != set(panel.x["day"].unique()):
            raise ValueError("missing entire XNYS session")
        tapes, stats = decisions(panel.x)
        raw_actions = opening.load_pit_corporate_actions(
            DATA / "prewall-lake", symbols=SYMBOLS, as_of_date_iso=opening.WALL
        )
        actions = causal_corporate_actions(raw_actions, allow_eod_close_inferred=False)
        audit = {
            "sessions": len(panel.days),
            "bars": panel.bars,
            "first": panel.days[0],
            "last": panel.days[-1],
            "opening_sessions_by_symbol": dict(
                panel.x.group_by("symbol").agg(pl.col("day").n_unique()).iter_rows()
            ),
            "regime_gate_counts": stats,
            "eod_close_inferred_actions_filtered": len(raw_actions),
            "prereg_sha256": digest,
        }
        save_once(STAGE / "admission.json", audit)
        with (
            research.study_pool_environment(),
            ProcessPoolExecutor(
                max_workers=min(workers, 8),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=research.configure_worker_thread_limits,
            ) as pool,
        ):
            jobs = [
                pool.submit(
                    _native_job,
                    r,
                    b,
                    m,
                    panel.path,
                    panel.days,
                    panel.bars,
                    tapes[r, b],
                    cal,
                    actions,
                    digest,
                )
                for r in RULES
                for b in BOOKS
                for m in COSTS
            ]
            hashes = dict(j.result() for j in jobs)
    for r in RULES:
        for b in BOOKS:
            for m in COSTS:
                key = f"{r}_{b}_{m}x"
                rep = read(STAGE / f"{key}.json")
                l1_rep = h119.l1(rep["entries"], m) | {"prereg_sha256": digest}
                l1_path = STAGE / f"{key}_l1.json"
                save_once(l1_path, l1_rep)
                hashes[l1_path.name] = sha(l1_path)
    save_once(
        STAGE / "native_complete.json",
        {
            "prereg_sha256": digest,
            "sha256": hashes | {"admission.json": sha(STAGE / "admission.json")},
        },
    )


def score(run, other, queue, k):
    """Score one arm/leg/cost cell identically to H119 + distinct CPCV test-split positives."""
    if list(run["daily_pnl"]) != list(other["daily_pnl"]):
        raise ValueError("unaligned A/B sessions")
    native = [np.array([x[1] for x in r["trades"]]) for r in (run, other)]
    daily = [np.array(list(r["daily_pnl"].values())) for r in (run, other)]
    if not all(np.isfinite(x).all() for x in (*native, *daily)):
        raise ValueError("nonfinite native results")
    var = research._compute_empirical_trial_sr_variance(native)
    pbo = research._compute_cpcv_pbo(daily)
    f = research.falsify_trade_returns(native[0], n_trials_total=k, variance_trials=var, pbo=pbo)
    split_pos, n_splits = distinct_cpcv_split_positives(native[0])
    pos, n = positive_paths(native[0])
    gates = {"1_hftbacktest_l1_markout": queue["gate_1_passed"], **f["gate_checks"]}
    gates["3_cpcv_oos_positive"] &= n == 21 and n_splits == 56 and split_pos * 21 >= 16 * n_splits
    gates["4_dsr_pbo_credible"] &= var is not None
    safe = not any(
        run[key]
        for key in ("unprotected_shares_count", "open_positions_at_eof", "outside_window_exposures")
    )
    return {
        key: value for key, value in run.items() if key not in ("entries", "trades", "daily_pnl")
    } | {
        "n_trials_total": k,
        "positive_oos_paths": pos,
        "oos_paths": n,
        "positive_cpcv_splits": split_pos,
        "cpcv_splits": n_splits,
        "six_gates": gates,
        "gates_passed_count": sum(gates.values()),
        "native_trial_sr_variance": var,
        "safe": safe,
        "mean_daily_net_usd": float(daily[0].mean()),
        "beats_other": bool(daily[0].mean() > daily[1].mean()),
        "l1_markout": queue,
        "falsification": f,
        "submissions": len(run["entries"]),
    }


def attribution():
    """Generate unmodified ml4t-diagnostic, skfolio CPCV, and tuning-only SHAP tearsheets."""
    import lightgbm as lgb
    import shap
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

    x = h119.load_panel("tuning", None).x.sort(["symbol", "ts"])
    grp = ["symbol", "day"]
    df = (
        x.with_columns(
            (pl.col("c").shift(-3).over(grp) / pl.col("c") - 1).alias("target"),
            (pl.col("ts").shift(-3).over(grp) - pl.col("ts")).alias("horizon"),
        )
        .filter(
            (pl.col("horizon") == 3 * MINUTE)
            & pl.all_horizontal(pl.col(c).is_finite() for c in FEATURES)
        )
        .sort(["day", "ts", "symbol"])
    )
    tr, te = df.filter(pl.col("day") < "2025-07-01"), df.filter(pl.col("day") >= "2025-07-01")
    lgbm_threads = research.study_thread_count(os.environ.get("TIER0_LGBM_THREADS", "2"))
    model = lgb.LGBMRegressor(
        n_estimators=32,
        max_depth=4,
        num_leaves=12,
        n_jobs=lgbm_threads,
        verbosity=-1,
        random_state=120,
    )
    model.fit(tr.select(FEATURES).to_numpy(), tr["target"].to_numpy())
    sample = te.gather_every(max(1, te.height // 180)).select(FEATURES).to_numpy()
    contrib = research.lgbm_shap_contributions(model, sample, lgbm_threads)
    sv = shap.Explanation(
        values=contrib[:, :-1], base_values=contrib[:, -1], data=sample, feature_names=FEATURES
    )
    SHEETS.mkdir(parents=True, exist_ok=True)
    shap.save_html(str(SHEETS / "shap_tuning_force.html"), shap.plots.force(sv[0]))
    for b in BOOKS:
        pnl = read(STAGE / f"{PRIMARY}_{b}_1x.json")["daily_pnl"]
        equity = 100000 + np.cumsum(list(pnl.values()))
        ret = np.diff(np.r_[100000.0, equity]) / np.r_[100000.0, equity[:-1]]
        generate_backtest_tearsheet(
            returns=pl.Series("return", ret),
            equity_curve=pl.DataFrame(
                {"timestamp": pl.Series(list(pnl)).str.to_date(), "equity": equity}
            ),
            template="full",
            interactive=True,
            include_statistical=False,
            title=f"H120 {b} primary daily realized equity",
            output_path=SHEETS / f"ml4t_{b}.html",
        )
    research._cpcv().plot_train_test_folds().write_html(str(SHEETS / "skfolio_cpcv.html"))


def publish(dossier, row, ledger, dest):
    """Fsync staged dossier, append & fsync ledger row, then hard-link canonical dossier."""
    if dest.exists():
        raise FileExistsError("final H120 dossier already exists")
    tmp = dest.with_suffix(".json.pending")
    save_once(tmp, dossier)
    ledger.write(
        json.dumps(row | {"dossier_sha256": sha(tmp)}, sort_keys=True, allow_nan=False) + "\n"
    )
    ledger.flush()
    os.fsync(ledger.fileno())
    os.link(tmp, dest)
    tmp.unlink()


def recover(ledger_path: Path, dest: Path):
    """Quarantine unauthenticated orphan .pending files or finish publishing authenticated ones."""
    with ledger_path.open("r") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        rows = [r for line in stream if (r := json.loads(line)).get("hypothesis_id") == HID]
        pending = dest.with_suffix(".json.pending")
        if not rows:
            if pending.exists() and not dest.exists():
                pending.rename(dest.with_name(f"{pending.name}.orphan.{os.getpid()}"))
            raise ValueError("ledger does not authenticate dossier")
        source = dest if dest.exists() else pending
        if len(rows) != 1 or rows[0].get("dossier_sha256") != sha(source):
            raise ValueError("ledger does not authenticate dossier")
        if not dest.exists():
            os.link(pending, dest)
        if pending.exists():
            if sha(pending) != sha(dest):
                raise ValueError("conflicting pending dossier")
            pending.unlink()


def finalize():
    """Verify sealed Holdout receipts, compute 6-gate metrics, generate sheets, publish dossier."""
    lock = verify_lock()
    if DOSSIER.exists() or DOSSIER.with_suffix(".json.pending").exists():
        raise FileExistsError("final or pending dossier: verify/recover instead")
    receipt = read(STAGE / "native_complete.json")
    expected = (
        {"admission.json"}
        | {f"{r}_{b}_{m}x.json" for r in RULES for b in BOOKS for m in COSTS}
        | {f"{r}_{b}_{m}x_l1.json" for r in RULES for b in BOOKS for m in COSTS}
    )
    if (
        receipt["prereg_sha256"] != lock
        or set(receipt["sha256"]) != expected
        or any(sha(STAGE / p) != h for p, h in receipt["sha256"].items())
    ):
        raise ValueError("unsealed H120 receipts")
    runs = {
        (r, b, m): read(STAGE / f"{r}_{b}_{m}x.json") for r in RULES for b in BOOKS for m in COSTS
    }
    queues = {
        (r, b, m): read(STAGE / f"{r}_{b}_{m}x_l1.json")
        for r in RULES
        for b in BOOKS
        for m in COSTS
    }
    attribution()
    if [p.name for p in sorted(SHEETS.iterdir())] != list(EXPECTED_TEARSHEETS):
        raise ValueError("unexpected or missing H120 tearsheets")
    with LEDGER.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        prior = ledger_k(LEDGER)
        k = prior + 4
        results = {
            r: {
                b: {
                    f"{m}x": score(runs[r, b, m], runs[other, b, m], queues[r, b, m], k)
                    for m in COSTS
                }
                for b in BOOKS
            }
            for r, other in ((PRIMARY, CONTROL), (CONTROL, PRIMARY))
        }
        legs = {
            b: "KEEP"
            if all(
                v["safe"] and v["gates_passed_count"] == 6 and v["beats_other"]
                for v in results[PRIMARY][b].values()
            )
            else "DISCARD"
            for b in BOOKS
        }
        verdict = "KEEP" if all(v == "KEEP" for v in legs.values()) else "DISCARD"
        accounting = {"prior_cumulative_K": prior, "trials_evaluated": 4, "cumulative_K_after": k}
        d = BASE | {
            "schema_version": "tier0.h120.dossier.v1",
            "generated_at_utc": opening.now(),
            "prereg_sha256": lock,
            "verdict": verdict,
            "per_leg_verdict": legs,
            "trial_accounting": accounting,
            "arms": results,
            "historical_short_locates_verified": False,
            "coverage": read(STAGE / "admission.json"),
            "unprotected_shares_count": max(r["unprotected_shares_count"] for r in runs.values()),
            "tearsheets": {p.name: sha(p) for p in sorted(SHEETS.iterdir())},
            "native_receipts": receipt["sha256"],
            "limitations": [
                "Full RTH replay; historical short locates are simulated, not live-confirmed.",
                "Earlier pre-wall hypotheses used these dates; not a prospective sample.",
            ],
        }
        row = (
            BASE
            | accounting
            | {
                "study_id": HID,
                "row_type": "TRIAL",
                "is_trial": True,
                "counted_in_K": True,
                "registered_hypothesis": True,
                "objective_kind": "RETURN",
                "headline_arm": PRIMARY,
                "prereg_sha256": lock,
                "prereg_path": PREREG.name,
                "per_leg_verdict": legs,
                "verdict": verdict,
                "recorded_at_utc": opening.now(),
            }
        )
        if ledger_k(LEDGER) != prior:
            raise ValueError("K drift during H120 scoring")
        stream.seek(0, os.SEEK_END)
        publish(d, row, stream, DOSSIER)


def upload_host(
    *,
    optuna_db_path: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    experiment_id: str = "17",
) -> dict[str, Any]:
    """Idempotently record sealed H120 Optuna trials and MLflow 3 artifacts on host."""
    import hashlib as _hashlib

    import optuna
    from mlflow.tracking import MlflowClient

    recover(LEDGER, DOSSIER)
    lock = verify_lock()
    d = read(DOSSIER)
    digest = sha(DOSSIER)
    if d["prereg_sha256"] != lock:
        raise ValueError("unbound H120 dossier")
    forbidden_prefix = "/" + "home/sota/"
    if set(d["tearsheets"]) != set(EXPECTED_TEARSHEETS) or {
        p.name for p in SHEETS.iterdir()
    } != set(EXPECTED_TEARSHEETS):
        raise ValueError("tearsheet manifest drift")
    for fname, exp_sha in d["tearsheets"].items():
        raw = (SHEETS / fname).read_bytes()
        if _hashlib.sha256(raw).hexdigest() != exp_sha:
            raise ValueError(f"tearsheet hash drift: {fname}")
        if forbidden_prefix.encode() in raw:
            raise ValueError(f"home path leak in tearsheet: {fname}")
    for path in (DOSSIER, PREREG):
        if forbidden_prefix in path.read_text(encoding="utf-8"):
            raise ValueError(f"home path leak in manifest: {path.name}")

    db = optuna_db_path or (Path.home() / "tier0-sota-state/mlflow/optuna.db")
    if not db.is_file():
        raise FileNotFoundError(f"Optuna DB missing: {db}")
    STAGE.mkdir(parents=True, exist_ok=True)
    with (STAGE / "upload.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        storage = optuna.storages.RDBStorage(f"sqlite:///{db}")
        study = optuna.create_study(
            study_name=HID, storage=storage, direction="maximize", load_if_exists=True
        )
        if study.user_attrs.get("dossier_sha256", digest) != digest:
            raise ValueError("existing Optuna study conflicts with dossier SHA")
        study.set_user_attr("dossier_sha256", digest)
        study.set_user_attr("prereg_sha256", lock)
        for r in RULES:
            for b in BOOKS:
                key = f"H120.{r}.{b}"
                attrs = {
                    "h120_key": key,
                    "arm": r,
                    "leg": b,
                    "dossier_sha256": digest,
                    "prereg_sha256": lock,
                }
                value = d["arms"][r][b]["1x"]["mean_daily_net_usd"]
                existing = [t for t in study.trials if t.user_attrs.get("h120_key") == key]
                if existing and (
                    len(existing) != 1
                    or existing[0].user_attrs != attrs
                    or existing[0].value != value
                ):
                    raise ValueError(f"Optuna trial conflict: {key}")
                if not existing:
                    study.add_trial(optuna.trial.create_trial(value=value, user_attrs=attrs))

        resolved_mlflow_uri = resolve_mlflow_tracking_uri(explicit=mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=resolved_mlflow_uri)
        if client.get_experiment(experiment_id).lifecycle_stage != "active":
            raise ValueError(f"MLflow experiment {experiment_id} unavailable")
        hits = client.search_runs([experiment_id], filter_string=f"tags.h120_digest = '{digest}'")
        if len(hits) > 1:
            raise ValueError("ambiguous MLflow run")
        run = (
            hits[0]
            if hits
            else client.create_run(
                experiment_id, tags={"h120_digest": digest, "mlflow.runName": HID}
            )
        )
        rid = run.info.run_id
        if run.data.tags.get("h120_complete") != digest:
            client.log_param(rid, "verdict", d["verdict"])
            for arm, books in d["arms"].items():
                for book, costs in books.items():
                    for cost, r_doc in costs.items():
                        for m_key in (
                            "n_trades",
                            "net_pnl_usd",
                            "gates_passed_count",
                            "positive_oos_paths",
                            "positive_cpcv_splits",
                            "unprotected_shares_count",
                            "adverse_cut_exits",
                            "climax_flatten_exits",
                        ):
                            client.log_metric(rid, f"{arm}.{book}.{cost}.{m_key}", r_doc[m_key])
            for artifact in (DOSSIER, PREREG):
                client.log_artifact(rid, str(artifact))
            for fname in sorted(EXPECTED_TEARSHEETS):
                client.log_artifact(rid, str(SHEETS / fname), artifact_path="tearsheets")
            client.set_terminated(rid)
            client.set_tag(rid, "h120_complete", digest)
        return {
            "optuna_study_id": study._study_id,
            "optuna_study_name": HID,
            "optuna_trials": len(study.trials),
            "mlflow_experiment_id": experiment_id,
            "mlflow_run_id": rid,
            "dossier_sha256": digest,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["register", "evaluate", "finalize", "recover", "upload-host"]
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = {
        "register": register,
        "evaluate": lambda: evaluate(args.workers),
        "finalize": finalize,
        "recover": lambda: recover(LEDGER, DOSSIER),
        "upload-host": upload_host,
    }[args.stage]()
    if out is not None:
        print(json.dumps(out, indent=2, sort_keys=True))
