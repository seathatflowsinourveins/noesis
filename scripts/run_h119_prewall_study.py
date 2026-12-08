"""Frozen H119 decision-regime A/B. Run register, evaluate, finalize, stage-upload.

Only evaluate opens the reserved replay window. It cannot be repeated. Finalize
uses sealed native results so ledger concurrency or a reporting failure never
requires a second look at Holdout.
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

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
from nautilus_trader.persistence import DataCatalogConfig, ParquetDataCatalog

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import run_h117_prewall_study as opening  # noqa: E402
from scripts.resolve_tailnet_host import resolve_mlflow_tracking_uri  # noqa: E402
from scripts.run_h118_prewall_study import positive_paths  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research, risk, sim_modules  # noqa: E402

HID = "H119_CAUSAL_DECISION_REGIME_AGREEMENT_GATE_V1"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
REFLECTION = "635c89dd-c699-4a4f-80e8-4f02393c2309"
SYMBOLS = (
    "AFRM",
    "APLD",
    "APP",
    "ASTS",
    "BE",
    "CELH",
    "CLS",
    "CLSK",
    "COIN",
    "CRDO",
    "CVNA",
    "ENPH",
    "HIMS",
    "IONQ",
    "JOBY",
    "MRNA",
    "MRVL",
    "MSTR",
    "MU",
    "PLTR",
    "QBTS",
    "RGTI",
    "RH",
    "RIOT",
    "RIVN",
    "SMCI",
    "SMR",
    "SOFI",
    "TSLA",
    "U",
    "UPST",
    "VRT",
    "VST",
    "W",
    "WULF",
)
BMS = opening.BMS
PRIMARY, CONTROL = "regime_agreement_gated", "ungated_neutral_stale_allowed"
RULES = (PRIMARY, CONTROL)
BOOKS = ("LONG", "SHORT")
COSTS = (1, 2)
DATA = opening.DATA
MAN = opening.MAN
PREREG = MAN / "prewall_h119_prereg.json"
DOSSIER = MAN / "h119_prewall_dossier.json"
LEDGER = opening.LEDGER
STAGE = MAN / "h119_host_upload"
SHEETS = MAN / "tearsheets/h119"
EXPECTED_TEARSHEETS = (
    "ml4t_LONG.html",
    "ml4t_SHORT.html",
    "nautilus_regime_agreement_gated_LONG_1x.html",
    "nautilus_regime_agreement_gated_SHORT_1x.html",
    "shap_tuning_force.html",
    "skfolio_cpcv.html",
)
MINUTE = opening.MINUTE
BASE = opening.BASE | {"hypothesis_id": HID}
FEATURES = ["move", "rvol", "extension", "natr", "regime"]
sha, read, encoded, save_once = opening.sha, opening.read, opening.encoded, opening.save_once


def ledger_k(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    if not rows or any(r.get("hypothesis_id") == HID for r in rows):
        raise ValueError("ledger empty or H119 already counted")
    return opening.read_prior_ledger_cumulative_k(
        path, max(int(r.get("cumulative_K_after") or 0) for r in rows)
    )


def protocol():
    files = (
        [f"scripts/run_h{n}_prewall_study.py" for n in (111, 114, 117, 118, 119)]
        + [
            f"src/tier0_sota/{name}.py"
            for name in ("discovery", "engine", "risk", "sim_modules", "research")
        ]
        + ["uv.lock"]
    )
    sources = {p: sha(ROOT / p) for p in files}
    if sources["src/tier0_sota/risk.py"] != BASE["risk_kernel_sha256"]:
        raise ValueError("risk kernel mismatch")
    return BASE | {
        "schema_version": "tier0.h119.prereg.v1",
        "compounding_run_id": REFLECTION,
        "universe": list(SYMBOLS),
        "benchmarks": list(BMS),
        "window": list(opening.WINDOWS["holdout"]),
        "xnys_sessions": 233,
        "trial_design": (
            "No selection. First raw ignition per stock/session, consumed even if rejected. "
            "09:36..09:53 ET close. 3-min +/-0.003, prior five-minute average volume ratio "
            ">=1.25, previous 3-bar range breakout, aligned session VWAP."
        ),
        "regime": (
            "Same-session backward as-of for each benchmark's exact 3-minute return. All "
            "four required; age <=120s inclusive; >=3 strictly signed votes. Control blocks "
            "only fresh explicit opposition."
        ),
        "arms": list(RULES),
        "books": list(BOOKS),
        "trials_evaluated": 4,
        "cost_bps_per_side": [6.87, 13.74],
        "execution": (
            "Native full RTH, XNYS close cap, cutoff flatten from 09:54 ET. 1.5x five-bar "
            "NATR on 1m bars, cap 2%; breathing_compound, collared LIMIT/OTO emulated stop, "
            "no half-R/reverse/reentry. Shared daily -1.50% book fuse; native PR73 modules "
            "and US microstructure."
        ),
        "gates": (
            "H117 signal-time 5s passive L1 >=16 fills, mean >=-20bps. Positive net trade "
            "returns, >=16/21 complete skfolio paths (48 trades minimum), native "
            "DSR/MinTRL/PBO, SPA, HAC. Arm PBO on aligned daily USD; SR variance on native "
            "trade returns, K recounted at append plus four."
        ),
        "promotion": (
            "Both primary costs independently 6/6 with zero uncovered shares, zero EOF "
            "positions and no exposure at/after 10:00; superior daily mean vs same-leg "
            "control at both costs. Direct short locates simulated, not evidence. Both legs "
            "required to promote study. SHAP descriptive tuning-only."
        ),
        "sources_sha256": sources,
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "nautilus-trader",
                "polars",
                "hftbacktest",
                "skfolio",
                "ml4t-diagnostic",
                "arch",
                "statsmodels",
                "optuna",
                "shap",
            )
        },
    }


def register():
    if any(p.exists() for p in (PREREG, DOSSIER, STAGE, SHEETS)):
        raise FileExistsError("existing H119 namespace")
    doc = protocol() | {"registered_at_utc": opening.now(), "prior_cumulative_K": ledger_k(LEDGER)}
    save_once(PREREG, doc)
    save_once(STAGE / "prereg_lock.json", {"sha256": sha(PREREG)})
    write_uploader()


def verify_lock():
    digest = sha(PREREG)
    reg = read(PREREG)
    if digest != read(STAGE / "prereg_lock.json")["sha256"] or any(
        reg.get(k) != v for k, v in protocol().items()
    ):
        raise ValueError("preregistration or source drift")
    return digest


def features(bars):
    """Never bridge gaps, overnight boundaries, or look forward for a benchmark vote."""
    c = pl.col
    grp = ["symbol", "day"]
    df = (
        bars.sort(["symbol", "ts"])
        .with_columns(
            pl.when(c("ts") - c("ts").shift(3).over(grp) == 3 * MINUTE)
            .then(c("c") / c("c").shift(3).over(grp) - 1)
            .alias("move"),
            pl.when(c("ts") - c("ts").shift(5).over(grp) == 5 * MINUTE)
            .then(c("v") / c("v").shift(1).rolling_mean(5).over(grp))
            .alias("rvol"),
            c("h").shift(1).rolling_max(3).over(grp).alias("prior_high"),
            c("l").shift(1).rolling_min(3).over(grp).alias("prior_low"),
            ((c("h") + c("l") + c("c")) / 3 * c("v")).cum_sum().over(grp).alias("pv"),
            pl.max_horizontal(
                c("h") - c("l"),
                (c("h") - c("c").shift(1).over(grp)).abs(),
                (c("l") - c("c").shift(1).over(grp)).abs(),
            ).alias("tr"),
        )
        .with_columns(
            (c("tr").rolling_mean(5).over(grp) / c("c")).alias("natr"),
            (c("c") / (c("pv") / c("v").cum_sum().over(grp)) - 1).alias("extension"),
        )
    )
    x = df.filter(c("symbol").is_in(SYMBOLS)).sort("ts")
    for b in BMS:
        feed = (
            df.filter((c("symbol") == b) & c("move").is_finite())
            .select("day", c("ts").alias(f"ts_{b}"), c("move").sign().alias(b))
            .sort(f"ts_{b}")
        )
        x = x.join_asof(
            feed,
            left_on="ts",
            right_on=f"ts_{b}",
            by="day",
            strategy="backward",
            check_sortedness=False,
        )
    missing = pl.any_horizontal(c(b).is_null() for b in BMS)
    stale = pl.any_horizontal(c("ts") - c(f"ts_{b}") > 2 * MINUTE for b in BMS)
    return x.with_columns(
        pl.when(missing)
        .then(pl.lit("missing"))
        .when(stale)
        .then(pl.lit("stale"))
        .otherwise(pl.lit("fresh"))
        .alias("quality"),
        pl.when(missing | stale)
        .then(0)
        .when(pl.sum_horizontal((c(b) > 0).cast(pl.Int8) for b in BMS) >= 3)
        .then(1)
        .when(pl.sum_horizontal((c(b) < 0).cast(pl.Int8) for b in BMS) >= 3)
        .then(-1)
        .otherwise(0)
        .alias("regime"),
    )


def decisions(x):
    c = pl.col
    raw = (
        x.filter(
            c("minute").is_between(576, 593)
            & c("rvol").is_finite()
            & (c("rvol") >= 1.25)
            & c("natr").is_finite()
            & (c("natr") > 0)
            & (
                ((c("move") >= 0.003) & (c("c") > c("prior_high")) & (c("extension") > 0))
                | ((c("move") <= -0.003) & (c("c") < c("prior_low")) & (c("extension") < 0))
            )
        )
        .sort(["ts", "symbol"])
        .unique(["symbol", "day"], keep="first", maintain_order=True)
    )
    tapes = {(rule, b): {s: {} for s in SYMBOLS} for rule in RULES for b in BOOKS}
    stats = {
        b: dict.fromkeys(
            (
                "raw_triggers",
                "blocked_missing",
                "blocked_stale",
                "blocked_neutral",
                "blocked_opposite",
                "primary_admitted",
                "control_admitted",
            ),
            0,
        )
        for b in BOOKS
    }
    for sym, ts, move, natr, reg, quality in raw.select(
        "symbol", "ts", "move", "natr", "regime", "quality"
    ).iter_rows():
        sign = 1 if move > 0 else -1
        book = "LONG" if sign == 1 else "SHORT"
        counts = stats[book]
        counts["raw_triggers"] += 1
        if reg == -sign and quality == "fresh":
            counts["blocked_opposite"] += 1
            continue
        signal = (sign, 0, reg if quality == "fresh" else 0, natr)
        tapes[CONTROL, book][sym][ts] = signal
        counts["control_admitted"] += 1
        if quality == "fresh" and sign == reg:
            tapes[PRIMARY, book][sym][ts] = signal
            counts["primary_admitted"] += 1
        else:
            counts["blocked_" + ("neutral" if quality == "fresh" else quality)] += 1
    return tapes, stats


def load_panel(split: str, dst: Path | None) -> opening.Panel:
    start, end = opening.WINDOWS[split]
    disc.assert_pre_wall_date(end)
    src = DATA / "nautilus-catalog-full-prewall"
    cal = disc.get_xnys_calendar()
    sessions = cal.sessions_in_range(start, end)
    closes = [int(cal.session_close(d).value) for d in sessions]
    days = [d.date().isoformat() for d in sessions]
    if split == "holdout" and len(days) != 233:
        raise ValueError("holdout window must cover 233 XNYS sessions")
    instruments = {str(i.id.symbol): i for i in ParquetDataCatalog(str(src)).instruments()}
    dest = ParquetDataCatalog(str(dst)) if dst is not None else None
    frames = []
    n_bars = 0
    close_map = pl.DataFrame({"day": days, "close_ts": closes})
    for sym in (*BMS, *SYMBOLS):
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
        morning = df.filter(c("minute") <= 600)
        if sym in SYMBOLS and not morning.height:
            raise ValueError(f"{split}: incomplete opening session coverage {sym}")
        frames.append(
            morning.select(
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
        if sym in SYMBOLS and dest is not None:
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
    return opening.Panel(dst or src, features(pl.concat(frames)), days, n_bars)


class AgreementStrategy(opening.OpeningStrategy):
    """Retain H117 working-exit witnesses and cutoff; apply the H119 preset."""

    def _submit_entry(self, iid, side, ref, ts_ns, *, re=False):
        if self.coordinator is None:
            raise RuntimeError("missing shared daily fuse")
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

    def on_bar(self, bar):
        # All bars still reach the exchange, PR73 modules and registered indicators.
        # Once demonstrably flat with no live orders past cutoff, no action is possible
        # before the next RTH session. Do not skip a pending cancel/flatten/working stop.
        ts = int(bar.ts_event)
        if ts <= getattr(self, "_idle_until", 0):
            self.bars_processed += 1
            self._last_close_bar = bar.close
            return
        super().on_bar(bar)
        dt = eng._et_dt(ts)
        if dt.hour * 60 + dt.minute >= 594:
            iid = self.bar_type.instrument_id
            if self._open_pos(iid) is None and not self._active_orders(iid):
                self._idle_until = (
                    int(dt.replace(hour=16, minute=0, second=0, microsecond=0).timestamp())
                    * 1_000_000_000
                )


def replay(
    panel: opening.Panel,
    tape: dict,
    book: str,
    multiple: int,
    actions=(),
    sheet: Path | None = None,
) -> dict:
    cost = eng.TCA_CALIBRATED_COST_BPS_1X * multiple
    venue = "ALPACA_PAPER_1000"
    modules = sim_modules.build_us_equities_sim_modules(
        corp_actions_config=sim_modules.PitCorporateActionsConfig(
            actions=actions, as_of_date_iso=panel.days[-1]
        )
    )
    fill, lat, fee, fidelity = eng.build_sota_fill_and_latency_models(
        venue_profile=venue, cost_bps_per_side=cost, modules=modules, random_seed=119
    )
    types = {s: f"{s}.XNAS-1-MINUTE-LAST-EXTERNAL" for s in tape}
    run_id = "h119"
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
            st = AgreementStrategy(
                eng.SignalExecutionConfig(
                    nm.BarType.from_str(bt),
                    strategy_id=nm.StrategyId(f"H119-{sym}"),
                    order_id_tag=f"{ix:03d}",
                    cost_bps_per_side=cost,
                    venue_profile=venue,
                    enable_native_5m_bars=False,
                    rth_entry_mode="COLLARED_LIMIT_OTO",
                    emulate_oto_stop=True,
                    enable_half_r_micro_lock=False,
                    r_lock_preset="breathing_compound",
                    semi_auto_confirmed=True,
                    auto_reverse=False,
                    auto_reentry=False,
                    reentry_cooldown_secs=60,
                    min_reentry_lock_tier=1,
                    enable_non_noise_fast_sell=True,
                    shortable=True,
                )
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
                title=f"H119 {sheet.stem}",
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
                int(opening._working_exit_qty(st, p.instrument_id, p))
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
            "modules": opening._extract_sim_modules_diagnostics(modules),
            "net_pnl_usd": sum(usd) - reconciled_leftover,
            "cost_bps_per_side": float(cost),
            "fidelity": fidelity,
            "max_lock_tier": max(st.max_lock_tier for st in strats),
        }
    finally:
        node.dispose()


def l1(entries: list, mult: int) -> dict:
    """Only real, time-overlapping NBBO and trades for submitted entry decisions earn credit."""
    from tier0_sota import research as res

    root = DATA / "prewall-lake/published-orb"
    a, b = opening.WINDOWS["holdout"]
    ix: dict[tuple[str, str], set] = {}
    for sym, ts, sign in entries:
        ix.setdefault((sym, datetime.fromtimestamp(ts / 1e9, UTC).date().isoformat()), set()).add(
            (ts, sign)
        )
    found = 0
    receipts: list[dict] = []
    for sym in SYMBOLS:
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


def native_job(rule, book, mult, path, days, total, tape, actions, digest):
    key = f"{rule}_{book}_{mult}x"
    print("Starting native", key, flush=True)
    report = replay(
        opening.Panel(path, pl.DataFrame(), days, total),
        tape,
        book,
        mult,
        actions,
        SHEETS / f"nautilus_{key}.html" if rule == PRIMARY and mult == 1 else None,
    )
    if report["bars_processed"] != total or any(
        s != (1 if book == "LONG" else -1) or ts not in tape[sym]
        for sym, ts, s in report["entries"]
    ):
        raise ValueError("incomplete native tape or unarmed submission")
    report["prereg_sha256"] = digest
    path = STAGE / f"{key}.json"
    save_once(path, report)
    print("Native complete", key, report["n_trades"], flush=True)
    return path.name, sha(path)


def causal_corporate_actions(actions, *, allow_eod_close_inferred: bool = False):
    """Filter corporate actions inferred from EOD close before that close is observable."""
    if allow_eod_close_inferred:
        return tuple(actions)
    # opening.load_pit_corporate_actions derives ratios from ex-date raw_close/adjusted_close,
    # which is not observable at 09:30 ET on ex-date without pre-open corporate-action notices.
    return ()


def distinct_cpcv_split_positives(returns: np.ndarray) -> tuple[int, int]:
    """Evaluate distinct skfolio 8/3 CPCV test-split means rather than full-sample paths."""
    if len(returns) < research.cpcv_min_samples():
        return 0, 0
    cv = research._cpcv()
    splits = list(cv.split(returns[:, None]))
    pos = sum(float(returns[np.concatenate(te)].mean()) > 0.0 for _, te in splits)
    return pos, len(splits)


def evaluate(workers):
    digest = verify_lock()
    if workers < 1:
        raise ValueError("workers must be positive")
    save_once(STAGE / "holdout_started.json", {"prereg_sha256": digest, "utc": opening.now()})
    with tempfile.TemporaryDirectory(prefix="h119-") as tmp:
        panel = load_panel("holdout", Path(tmp))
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
        print("Panel sealed:", panel.bars, "bars;", len(panel.days), "sessions", flush=True)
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
                    native_job,
                    r,
                    b,
                    m,
                    panel.path,
                    panel.days,
                    panel.bars,
                    tapes[r, b],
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
                l1_rep = l1(rep["entries"], m) | {"prereg_sha256": digest}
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
    """Fixed pre-Holdout dates only; labels stay in the same session and never enter selection."""
    import lightgbm as lgb
    import shap
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

    x = load_panel("tuning", None).x.sort(["symbol", "ts"])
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
        random_state=119,
    )
    model.fit(tr.select(FEATURES).to_numpy(), tr["target"].to_numpy())
    sample = te.gather_every(max(1, te.height // 180)).select(FEATURES).to_numpy()
    contrib = research.lgbm_shap_contributions(model, sample, lgbm_threads)
    sv = shap.Explanation(
        values=contrib[:, :-1], base_values=contrib[:, -1], data=sample, feature_names=FEATURES
    )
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
            title=f"H119 {b} primary daily realized equity",
            output_path=SHEETS / f"ml4t_{b}.html",
        )
    research._cpcv().plot_train_test_folds().write_html(str(SHEETS / "skfolio_cpcv.html"))


def publish(dossier, row, ledger, dest):
    """fsync the evidence first, append & fsync its SHA, only then publish its canonical name."""
    if dest.exists():
        raise FileExistsError("final dossier already exists")
    tmp = dest.with_suffix(".json.pending")
    save_once(tmp, dossier)
    ledger.write(
        json.dumps(row | {"dossier_sha256": sha(tmp)}, sort_keys=True, allow_nan=False) + "\n"
    )
    ledger.flush()
    os.fsync(ledger.fileno())
    os.link(tmp, dest)
    tmp.unlink()


def recover(ledger_path, dest):
    """Idempotently publish only the exact bytes previously committed by the ledger writer."""
    with ledger_path.open("r") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        rows = [r for line in stream if (r := json.loads(line)).get("hypothesis_id") == HID]
        pending = dest.with_suffix(".json.pending")
        if not rows:
            if pending.exists() and not dest.exists():
                orphan = dest.with_name(f"{pending.name}.orphan.{os.getpid()}")
                pending.rename(orphan)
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
        raise ValueError("unsealed native receipts")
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
        raise ValueError("unexpected or missing tearsheets")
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
            b: "PROMOTE"
            if all(
                v["safe"] and v["gates_passed_count"] == 6 and v["beats_other"]
                for v in results[PRIMARY][b].values()
            )
            and b != "SHORT"
            else "DISCARD"
            for b in BOOKS
        }
        verdict = "PROMOTE" if all(v == "PROMOTE" for v in legs.values()) else "DISCARD"
        accounting = {"prior_cumulative_K": prior, "trials_evaluated": 4, "cumulative_K_after": k}
        d = BASE | {
            "schema_version": "tier0.h119.dossier.v1",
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
                "Full RTH; coverage measured at strategy bar/EOF, not continuously.",
                "Fixed rules: complete recombined CPCV paths reuse the same observations.",
                "Earlier hypotheses used these dates; not a prospective sample.",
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
            raise ValueError("K drift during scoring")
        stream.seek(0, os.SEEK_END)
        publish(d, row, stream, DOSSIER)


def host_upload():
    """Run on host only. Never create a substitute destination or overwrite another trial."""
    import fcntl
    import hashlib as _hashlib
    import json
    import os
    from pathlib import Path

    import optuna
    from mlflow.tracking import MlflowClient

    expected_sheets = {
        "ml4t_LONG.html",
        "ml4t_SHORT.html",
        "nautilus_regime_agreement_gated_LONG_1x.html",
        "nautilus_regime_agreement_gated_SHORT_1x.html",
        "shap_tuning_force.html",
        "skfolio_cpcv.html",
    }
    forbidden_prefix = "/" + "home/sota/"
    stage = Path(__file__).resolve().parent
    man = stage.parent
    dossier = man / "h119_prewall_dossier.json"
    prereg = man / "prewall_h119_prereg.json"
    d = json.loads(dossier.read_bytes())
    sha = _hashlib.sha256(dossier.read_bytes()).hexdigest()
    rows = [
        r
        for line in (man / "prewall_trial_ledger.jsonl").read_text().splitlines()
        if (r := json.loads(line)).get("hypothesis_id") == d["hypothesis_id"]
    ]
    if (
        len(rows) != 1
        or rows[0]["dossier_sha256"] != sha
        or d["prereg_sha256"] != _hashlib.sha256(prereg.read_bytes()).hexdigest()
    ):
        raise ValueError("unbound host evidence")
    sheets = man / "tearsheets/h119"
    if (
        set(d["tearsheets"]) != expected_sheets
        or {p.name for p in sheets.iterdir()} != expected_sheets
    ):
        raise ValueError("tearsheet manifest drift")
    for f, h in d["tearsheets"].items():
        raw = (sheets / f).read_bytes()
        if _hashlib.sha256(raw).hexdigest() != h:
            raise ValueError("tearsheet drift")
        if forbidden_prefix.encode() in raw:
            raise ValueError("home path leak in tearsheet")
    for p in (dossier, prereg):
        if forbidden_prefix in p.read_text(encoding="utf-8"):
            raise ValueError("home path leak in manifest")
    db = Path.home() / "tier0-sota-state/mlflow/optuna.db"
    if not db.is_file():
        raise FileNotFoundError("expected existing host database")
    with (stage / "upload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        storage = optuna.storages.RDBStorage(f"sqlite:///{db}")
        source = optuna.load_study(
            study_name=d["hypothesis_id"], storage=f"sqlite:///{stage / 'h119_optuna_stage.db'}"
        )
        target = optuna.load_study(study_name=d["hypothesis_id"], storage=storage)
        if (
            target._study_id != 14
            or target.direction != source.direction
            or len(source.trials) != 4
            or source.user_attrs.get("dossier_sha256") != sha
        ):
            raise ValueError("incompatible target or stage")
        try:
            from scripts.resolve_tailnet_host import resolve_mlflow_tracking_uri

            tracking_uri = resolve_mlflow_tracking_uri()
        except ImportError:
            tracking_uri = (
                os.environ.get("MLFLOW_TRACKING_URI", "").strip() or "http://127.0.0.1:15000"
            )
        client = MlflowClient(tracking_uri=tracking_uri)
        if client.get_experiment("17").lifecycle_stage != "active":
            raise ValueError("MLflow experiment 17 unavailable")
        for t in source.trials:
            ident = t.user_attrs["h119_key"]
            existing = [v for v in target.trials if v.user_attrs.get("h119_key") == ident]
            if existing and (
                len(existing) != 1
                or existing[0].user_attrs != t.user_attrs
                or existing[0].value != t.value
            ):
                raise ValueError("incompatible host trial")
            if not existing:
                target.add_trial(t)
        hits = client.search_runs(["17"], filter_string=f"tags.h119_digest = '{sha}'")
        if len(hits) > 1:
            raise ValueError("ambiguous host run")
        run = (
            hits[0]
            if hits
            else client.create_run(
                "17", tags={"h119_digest": sha, "mlflow.runName": d["hypothesis_id"]}
            )
        )
        if run.data.tags.get("h119_complete") != sha:
            rid = run.info.run_id
            client.log_param(rid, "verdict", d["verdict"])
            for arm, books in d["arms"].items():
                for book, costs in books.items():
                    for cost, r in costs.items():
                        for key in (
                            "n_trades",
                            "net_pnl_usd",
                            "gates_passed_count",
                            "positive_oos_paths",
                            "unprotected_shares_count",
                        ):
                            client.log_metric(rid, f"{arm}.{book}.{cost}.{key}", r[key])
            for p in (dossier, prereg, stage / "h119_optuna_stage.db"):
                client.log_artifact(rid, str(p))
            for f in sorted(expected_sheets):
                client.log_artifact(rid, str(sheets / f), artifact_path="tearsheets")
            client.set_terminated(rid)
            client.set_tag(rid, "h119_complete", sha)


def stage_upload():
    import optuna

    recover(LEDGER, DOSSIER)
    digest = verify_lock()
    d = read(DOSSIER)
    if d["prereg_sha256"] != digest:
        raise ValueError("unbound dossier")
    db = STAGE / "h119_optuna_stage.db"
    study = optuna.create_study(
        study_name=HID, storage=f"sqlite:///{db}", direction="maximize", load_if_exists=True
    )
    if study.user_attrs.get("dossier_sha256", sha(DOSSIER)) != sha(DOSSIER):
        raise ValueError("existing study conflicts")
    study.set_user_attr("dossier_sha256", sha(DOSSIER))
    for r in RULES:
        for b in BOOKS:
            key = f"H119.{r}.{b}"
            attrs = {
                "h119_key": key,
                "arm": r,
                "leg": b,
                "dossier_sha256": sha(DOSSIER),
                "prereg_sha256": digest,
            }
            value = d["arms"][r][b]["1x"]["mean_daily_net_usd"]
            existing = [t for t in study.trials if t.user_attrs.get("h119_key") == key]
            if existing and (
                len(existing) != 1 or existing[0].user_attrs != attrs or existing[0].value != value
            ):
                raise ValueError("stage conflict")
            if not existing:
                study.add_trial(optuna.trial.create_trial(value=value, user_attrs=attrs))
    if len(study.trials) != 4:
        raise ValueError("unexpected staged trials")
    write_uploader()


def write_uploader():
    import inspect

    target = STAGE / "upload_h119_mlflow_optuna.py"
    content = inspect.getsource(host_upload) + '\n\nif __name__ == "__main__":\n    host_upload()\n'
    if target.exists() and target.read_text() != content:
        raise ValueError("staged uploader drift")
    if not target.exists():
        with target.open("x") as f:
            f.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["register", "evaluate", "finalize", "recover", "stage-upload"]
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    {
        "register": register,
        "evaluate": lambda: evaluate(args.workers),
        "finalize": finalize,
        "recover": lambda: recover(LEDGER, DOSSIER),
        "stage-upload": stage_upload,
    }[args.stage]()
