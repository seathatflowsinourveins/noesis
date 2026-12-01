"""H118: does SEC-accepted conviction improve an opening extreme-mover rule?

Run `register` then `evaluate`. The sole persistent output is the Disk-Z dossier:
its exclusive-create registration is sealed before any return is computed. No
broker, network, shared ledger write, post-wall tape, or parameter search.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts import run_h117_prewall_study as opening  # noqa: E402
from scripts.run_h111_prewall_study import read_prior_ledger_cumulative_k  # noqa: E402

from tier0_sota import conviction, discovery, engine, research, risk  # noqa: E402

HID = "H118_CONVICTION_RANKED_EXTREME_MOVER_PREWALL_V1"
DOSSIER = opening.MAN / "h118_prewall_dossier.json"
# Fixed issuer identities, not a screen of survivors as of the end of the window.
CIKS = {"AMD": 2488, "PLTR": 1321655, "TSLA": 1318605}
BOOKS = ("LONG", "SHORT")
PRIMARY = "conviction"
CONTROL = "scanner_only"
CUTOFF = conviction.MIN_PROXY_CONVICTION_SCORE
SPLIT = "holdout"
FILINGS = opening.DATA / "prewall-lake/derived/sec_filings_clean_prewall.parquet"
SOURCES = (
    "scripts/run_h118_prewall_study.py",
    "scripts/run_h117_prewall_study.py",
    "scripts/run_h114_prewall_study.py",
    "scripts/run_h111_prewall_study.py",
    "src/tier0_sota/conviction.py",
    "src/tier0_sota/discovery.py",
    "src/tier0_sota/engine.py",
    "src/tier0_sota/research.py",
    "src/tier0_sota/risk.py",
    "src/tier0_sota/sim_modules.py",
    "uv.lock",
)


def digest(doc: Any) -> str:
    return hashlib.sha256(opening.encoded(doc)).hexdigest()


def protocol() -> dict:
    sources = {s: opening.sha(ROOT / s) for s in SOURCES}
    if sources["src/tier0_sota/risk.py"] != conviction.RISK_KERNEL_SHA256:
        raise ValueError("immutable risk kernel mismatch")
    return {
        "hypothesis_id": HID,
        "target": "Primary positive after costs and better mean daily net USD than scanner only.",
        "window": list(opening.WINDOWS[SPLIT]),
        "issuers_by_cik": CIKS,
        "benchmarks": list(opening.BMS),
        "regime": "At least three of four synchronous benchmark moves agree; neutral abstains.",
        "research": "30-calendar-day PIT SEC catalyst activity, frozen at 09:30 ET each session. "
        "Form activity is salience, not bullish/bearish sentiment.",
        "scanner": "H117 balanced 3-observed-bar breakout, RVOL >=1.25, absolute move >=0.003, "
        "correct side of VWAP. Score=50*min(1,abs(move)/0.01)+50*min(1,RVOL/2).",
        "admission": "09:36..09:53 ET close (interval start +60s). For each book, first eligible "
        "minute each session; rank top one, alphabetical tie. Primary needs SEC score >=70 "
        "and ADR-0035 40:60 blended score >=70. Scanner control has no SEC gate and uses only "
        "scanner score >=70. No discretion, refit, winner substitution, or lookahead.",
        "execution": "Isolate ranking: unlevered direct US stock positions only, no ETF/margin "
        "overlay. H117 balanced native collared limit OTO & emulated stop, flat from 09:54; "
        "full RTH playback. Simulated short borrow is not historical locate evidence.",
        "books": list(BOOKS),
        "rules": [PRIMARY, CONTROL],
        "cost_bps_per_side": [
            float(engine.TCA_CALIBRATED_COST_BPS_1X),
            float(engine.TCA_CALIBRATED_COST_BPS_2X),
        ],
        "risk": {
            "max_initial_stop_fraction": str(risk.MAX_STOP_LOSS_PCT),
            "daily_drawdown_latch_fraction": str(-risk.DAILY_DRAWDOWN_BREAKER_PCT),
            "min_exit_rate_reserve_fraction": str(risk.MIN_EXIT_RATE_RESERVE_FRACTION),
            "unprotected_shares_required": 0,
            "working_stop_required": True,
        },
        "gate_rule": "Conjunction: 16 real signal-time passive L1 fills, mean 5s markout >=-20 "
        "bps; positive mean closed-trade net return; skfolio 8/3 CPCV (48 min trades, >=16/21 "
        "positive complete OOS paths); canonical DSR/MinTRL/PBO, SPA and HAC at cumulative K. "
        "PBO on aligned daily primary/control P&L, SR variance on native trade returns. "
        "One fixed rule has identical returns for each complete CPCV path (no fold fitting).",
        "promotion_rule": "Both costs must clear all six primary gates independently and beat "
        "control; no uncovered shares, missing stops, open EOF positions, outside-window "
        "exposures or unranked submissions. SHORT additionally needs verified historical "
        "locates (unavailable in this replay). Both books must promote to promote the study.",
        "trials_evaluated": len(BOOKS) * 2,
        "sources_sha256": sources,
        "versions": {
            p: version(p)
            for p in (
                "nautilus-trader",
                "polars",
                "pydantic",
                "skfolio",
                "hftbacktest",
                "ml4t-diagnostic",
                "arch",
                "statsmodels",
            )
        },
    }


def prior_k(path: Path) -> int:
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not rows or any(r.get("hypothesis_id") == HID for r in rows):
        raise ValueError("missing prior trials or H118 already counted")
    k = read_prior_ledger_cumulative_k(
        path, max(int(r.get("cumulative_K_after") or 0) for r in rows)
    )
    if k <= 0:
        raise ValueError("missing prior cumulative K")
    return k


def input_hashes() -> dict[str, str]:
    """Bind the pre-wall replay to actual bytes; no paths outside the research lake/catalog."""
    data = opening.DATA
    files = [FILINGS]
    bars = data / "nautilus-catalog-full-prewall/data/bars"
    a, b = opening.WINDOWS[SPLIT]
    for sym in (*opening.BMS, *opening.TRADED):
        chunks = sorted((bars / f"{sym}.XNAS-1-MINUTE-LAST-EXTERNAL").glob("*.parquet"))
        if not chunks:
            raise FileNotFoundError(f"no native bar tape: {sym}")
        files.extend(chunks)
    for year in range(2024, int(b[:4]) + 1):
        files.extend(
            data / "prewall-lake/universe" / str(year) / f"daily_{k}.csv.gz"
            for k in ("raw", "split")
        )
    orb = data / "prewall-lake/published-orb"
    for sym in CIKS:
        for q in sorted((orb / "quotes" / sym).glob("*.parquet")):
            t = orb / "trades" / sym / q.name
            if a <= q.name[:10] <= b and t.is_file():
                files.extend((q, t))
    return {p.relative_to(data).as_posix(): opening.sha(p) for p in files}


def register(path: Path = DOSSIER) -> dict:
    ledger = opening.LEDGER
    ledger_hash = opening.sha(ledger)
    prereg = {
        "registered_utc": opening.now(),
        "protocol": protocol(),
        "prior_cumulative_K": prior_k(ledger),
        "ledger_sha256": ledger_hash,
        "input_sha256": input_hashes(),
    }
    if opening.sha(ledger) != ledger_hash:
        raise ValueError("ledger changed during registration")
    d = {
        "schema_version": "tier0.h118.prewall-dossier.v1",
        "hypothesis_id": HID,
        "status": "PREREGISTERED",
        "preregistration": prereg,
        "prereg_sha256": digest(prereg),
        "prewall_cutoff_iso": conviction.PREWALL_CUTOFF_ISO,
        "risk_kernel_sha256": conviction.RISK_KERNEL_SHA256,
        "paper_only": True,
        "live_execution_enabled": False,
    }
    opening.save_once(path, d)
    return d


def verify_registration(d: dict) -> None:
    reg = d["preregistration"]
    if (
        d["status"] != "PREREGISTERED"
        or d["prereg_sha256"] != digest(reg)
        or reg["protocol"] != protocol()
        or reg["input_sha256"] != input_hashes()
        or d["hypothesis_id"] != HID
        or d["risk_kernel_sha256"] != conviction.RISK_KERNEL_SHA256
        or d["prewall_cutoff_iso"] != conviction.PREWALL_CUTOFF_ISO
        or d["paper_only"] is not True
        or d["live_execution_enabled"] is not False
    ):
        raise ValueError("finalized dossier or preregistration drift")


def sec_by_session(days: list[str], path: Path = FILINGS) -> dict:
    """Use accepted instants, NOT filing dates. Freeze the snapshot before the opening scan."""
    cal = discovery.get_xnys_calendar()
    df = pl.read_parquet(path).filter(pl.col("cik").is_in(list(CIKS.values())))
    snapshots = {}
    for sym, cik in CIKS.items():
        rows = df.filter(pl.col("cik") == cik).to_dicts()
        if not rows:
            raise ValueError(f"no issuer records for {sym}")
        for day in days:
            op = cal.session_open(day)
            conviction.validate_pit_timestamps(as_of_ns=int(op.value))
            fact = discovery._score_sec_filings_pit(
                rows, as_of_dt=op.to_pydatetime(), lookback_days=30
            )
            if fact["excluded_unparseable_filings"]:
                raise ValueError(f"unparseable SEC acceptance for {sym}")
            accepted = fact["latest_accepted_utc"]
            ns = (
                (datetime.fromisoformat(accepted) - datetime(1970, 1, 1, tzinfo=UTC))
                // timedelta(microseconds=1)
                * 1000
                if accepted
                else None
            )
            conviction.validate_pit_timestamps(as_of_ns=int(op.value), sec_accepted_ns=ns)
            snapshots[sym, day] = (Decimal(str(fact["catalyst_score"])), ns)
    return snapshots


def decide(x: pl.DataFrame, sec: Mapping) -> tuple[dict, dict]:
    """One decision/book/day per rule. The opportunity stream contains no future prices."""
    c = pl.col
    move, rvol, _ = opening.ARMS["balanced"]
    rows = x.filter(
        c("symbol").is_in(list(CIKS))
        & c("minute").is_between(576, 593)
        & pl.all_horizontal(c(k).is_finite() for k in ("rvol", "move", "extension", "c", "natr"))
        & (c("rvol") >= rvol)
        & (c("natr") > 0)
        & (c("natr") <= 0.5)
        & (
            (
                (c("regime") == 1)
                & (c("move") >= move)
                & (c("c") > c("prior_high"))
                & (c("extension") > 0)
            )
            | (
                (c("regime") == -1)
                & (c("move") <= -move)
                & (c("c") < c("prior_low"))
                & (c("extension") < 0)
            )
        )
    ).sort(["ts", "symbol"])
    tapes = {(book, rule): {s: {} for s in CIKS} for book in BOOKS for rule in (PRIMARY, CONTROL)}
    selected: dict[tuple[str, str], list] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    for (ts, day), group in rows.group_by(["ts", "day"], maintain_order=True):
        candidates = []
        for r in group.iter_rows(named=True):
            sym = r["symbol"]
            reg = r["regime"]
            side: Literal["LONG", "SHORT"] = "LONG" if reg == 1 else "SHORT"
            score, accepted = sec[sym, day]
            scan = 50 * min(1, abs(r["move"]) / 0.01) + 50 * min(1, r["rvol"] / 2)
            candidates.append(
                conviction.ConvictionSignalInput(
                    symbol=sym,
                    exchange="NASDAQ",
                    as_of_ns=ts,
                    sec_accepted_ns=accepted,
                    research_conviction_score=score,
                    daily_scanner_score=Decimal(str(scan)),
                    thesis_horizon="INTRADAY_EXTREME",
                    side=side,
                    macro_regime=reg,
                    session="RTH",
                    natr_pct=Decimal(str(r["natr"])),
                    entry_price=Decimal(str(r["c"])),
                    hold_days_estimate=1,
                )
            )
        for book in BOOKS:
            group_side = [s for s in candidates if s.side == book]
            for rule in (PRIMARY, CONTROL):
                eligible = [
                    s
                    for s in group_side
                    if rule == CONTROL or s.research_conviction_score >= CUTOFF
                ]
                key = (book, rule, day)
                if not eligible or key in seen:
                    continue
                ranked = conviction.rank_conviction_universe(
                    eligible,
                    generated_at_ns=ts,
                    top_k=1,
                    prefer_etf_proxy=False,
                    research_weight=Decimal(".4") if rule == PRIMARY else Decimal(0),
                    scanner_weight=Decimal(".6") if rule == PRIMARY else Decimal(1),
                ).entries[0]
                if ranked.blended_score < CUTOFF or not ranked.leverage_resolution.entry_allowed:
                    continue
                sig = next(s for s in eligible if s.symbol == ranked.symbol)
                sign = 1 if book == "LONG" else -1
                tapes[book, rule][sig.symbol][ts] = (sign, 0, sign, float(sig.natr_pct))
                stop = risk.compute_capped_stop_price(
                    sig.entry_price,
                    sig.side,
                    max_loss_pct=opening.profile(
                        float(sig.natr_pct), opening.ARMS["balanced"][2]
                    ).initial_max_loss_pct,
                )
                distance = abs(stop - sig.entry_price) / sig.entry_price
                if distance > risk.MAX_STOP_LOSS_PCT:
                    raise ValueError("signal reference stop exceeds Rule-612 cap")
                selected[book, rule].append(
                    {
                        "symbol": sig.symbol,
                        "decision_ns": ts,
                        "reference_stop_distance_fraction": str(distance),
                        "sec_accepted_ns": sig.sec_accepted_ns,
                        "research_score": float(sig.research_conviction_score),
                        "scanner_score": float(ranked.scanner_score),
                        "rank_score": float(ranked.blended_score),
                    }
                )
                seen.add(key)
    return tapes, selected


def positive_paths(returns: np.ndarray) -> tuple[int, int]:
    """Recombine test FOLDS via skfolio; 56 split means are NOT 21 paths."""
    if len(returns) < research.cpcv_min_samples():
        return 0, 0
    cv = research._cpcv()
    paths: list[list] = [[] for _ in range(cv.n_test_paths)]
    for (_, folds), ids in zip(cv.split(returns[:, None]), cv.get_path_ids(), strict=True):
        for fold, pid in zip(folds, ids, strict=True):
            paths[pid].extend(fold)
    dates = list(range(len(returns)))
    if any(sorted(p) != dates for p in paths):
        raise ValueError("incomplete or duplicate observations in skfolio OOS path")
    return sum(float(returns[sorted(p)].mean()) > 0 for p in paths), len(paths)


def replay_pair(path: Path, days: list[str], book: str, mult: int, tapes: dict) -> tuple:
    panel = opening.Panel(path, pl.DataFrame(), days, 0)
    results = []
    for rule in (PRIMARY, CONTROL):
        run = opening.replay(panel, "balanced", tapes[book, rule], book, mult)
        if any(
            sign != (1 if book == "LONG" else -1) or ts not in tapes[book, rule][sym]
            for sym, ts, sign in run["entries"]
        ):
            raise ValueError("unranked entry or book cross-contamination")
        results.append(run)
        print(f"native replay {book} {mult}x {rule}: {run['n_trades']} closes", flush=True)
    return (*results, opening.l1(SPLIT, results[0]["entries"], mult))


def score(primary: dict, control: dict, l1: dict, book: str, k: int) -> dict:
    if list(primary["daily_pnl"]) != list(control["daily_pnl"]):
        raise ValueError("unaligned control")
    daily = [np.array(list(r["daily_pnl"].values())) for r in (primary, control)]
    native = [np.array([v[1] for v in r["trades"]]) for r in (primary, control)]
    if not all(np.isfinite(a).all() for a in [*daily, *native]):
        raise ValueError("nonfinite returns")
    pbo = research._compute_cpcv_pbo(daily)
    var = research._compute_empirical_trial_sr_variance(native)
    f = research.falsify_trade_returns(native[0], n_trials_total=k, pbo=pbo, variance_trials=var)
    pos, n = positive_paths(native[0])
    gates = {"1_l1": l1["gate_1_passed"], **f["gate_checks"]}
    gates["3_cpcv_oos_positive"] &= pos >= 16
    gates["4_dsr_pbo_credible"] &= var is not None
    uncovered = primary["unprotected_shares_count"]
    nostop = primary["max_shares_without_working_stop"]
    constraints = {
        "observed_zero_uncovered": uncovered == 0,
        "observed_full_working_stop_coverage": nostop == 0,
        "no_eof_positions": primary["open_positions_at_eof"] == 0,
        "only_opening_exposure": primary["outside_window_exposures"] == 0,
        "beats_control_mean_daily_net_usd": bool(np.mean(daily[0]) > np.mean(daily[1])),
        "historical_locate_not_required_or_verified": book != "SHORT",
    }
    return {
        "verdict": "PROMOTE" if all(gates.values()) and all(constraints.values()) else "DISCARD",
        "six_gates": gates,
        "gates_passed_count": sum(gates.values()),
        "constraints": constraints,
        "falsification": f,
        "positive_oos_paths": pos,
        "oos_paths": n,
        "l1_markout": l1,
        "native_trial_sr_variance": var,
        "mean_daily_net_usd": float(np.mean(daily[0])),
        "control_mean_daily_net_usd": float(np.mean(daily[1])),
        "control_trades": control["n_trades"],
        "control_net_pnl_usd": control["net_pnl_usd"],
        "submitted_entries": len(primary["entries"]),
        "trade_tape_sha256": digest(primary["trades"]),
        **{
            key: primary[key]
            for key in (
                "n_trades",
                "net_pnl_usd",
                "bars_processed",
                "unprotected_shares_count",
                "max_shares_without_working_stop",
                "open_positions_at_eof",
                "outside_window_exposures",
                "cost_bps_per_side",
                "fidelity",
                "modules",
            )
        },
    }


def study(d: dict) -> dict:
    reg = d["preregistration"]
    k = reg["prior_cumulative_K"] + reg["protocol"]["trials_evaluated"]
    with tempfile.TemporaryDirectory(prefix="h118-") as tmp:
        panel = opening.load_panel(SPLIT, Path(tmp))
        tapes, decisions = decide(panel.x, sec_by_session(panel.days))
        with (
            research.study_pool_environment(),
            ProcessPoolExecutor(
                max_workers=4,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=research.configure_worker_thread_limits,
            ) as pool,
        ):
            jobs = {
                (b, m): pool.submit(replay_pair, panel.path, panel.days, b, m, tapes)
                for b in BOOKS
                for m in (1, 2)
            }
            books: dict[str, dict] = {}
            for b in BOOKS:
                costs = {}
                for m in (1, 2):
                    primary, control, queue = jobs[b, m].result()
                    costs[f"{m}x"] = score(primary, control, queue, b, k)
                books[b] = {
                    "verdict": "PROMOTE"
                    if all(r["verdict"] == "PROMOTE" for r in costs.values())
                    else "DISCARD",
                    "costs": costs,
                    "decision_audit": {
                        rule: {
                            "counts": dict(Counter(r["symbol"] for r in decisions[b, rule])),
                            "tape_sha256": digest(decisions[b, rule]),
                            "max_reference_stop_fraction": max(
                                (
                                    float(r["reference_stop_distance_fraction"])
                                    for r in decisions[b, rule]
                                ),
                                default=None,
                            ),
                            "first": next(iter(decisions[b, rule]), None),
                            "last": decisions[b, rule][-1] if decisions[b, rule] else None,
                        }
                        for rule in (PRIMARY, CONTROL)
                    },
                }
    return d | {
        "status": "FINAL",
        "evaluated_utc": opening.now(),
        "verdict": "PROMOTE"
        if all(b["verdict"] == "PROMOTE" for b in books.values())
        else "DISCARD",
        "books": books,
        "sessions": len(panel.days),
        "catalog_rth_bars": panel.bars,
        "unprotected_shares_count": max(
            r["unprotected_shares_count"] for book in books.values() for r in book["costs"].values()
        ),
        "trial_accounting": {
            "prior_at_registration": reg["prior_cumulative_K"],
            "n_trials_total": k,
            "increment": reg["protocol"]["trials_evaluated"],
            "shared_ledger_updated": False,
        },
        "limitations": [
            "Only unlevered ranking/admission is tested, not leveraged routing or other issuers.",
            "Coverage is peak observed deficit at native bar/EOF, not continuous tick-level proof. "
            "The stop cap bounds the order, not realized gap losses.",
            "SEC activity supplies no directional sentiment. Short locates are simulated.",
        ],
    }


def evaluate(path: Path = DOSSIER) -> dict:
    import fcntl

    # Serialize evaluators without an extra persistent lock/registration file.
    with path.open("rb") as src:
        fcntl.flock(src, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registered = json.load(src)
        verify_registration(registered)
        result = study(registered)
        verify_registration(registered)
        if opening.read(path) != registered:
            raise ValueError("registration replaced during study")
        payload = opening.encoded(result)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as staged:
            try:
                staged.write(payload)
                staged.flush()
                os.fsync(staged.fileno())
                staged.close()
                os.replace(staged.name, path)
            finally:
                Path(staged.name).unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "evaluate"])
    doc = register() if parser.parse_args().action == "register" else evaluate()
    print(HID, doc["prereg_sha256"], doc.get("verdict", doc["status"]))
