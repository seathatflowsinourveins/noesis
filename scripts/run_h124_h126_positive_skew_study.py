"""Frozen H124-H126 pre-wall (<= 2026-10-15) positive-skew falsification suite.

Three preregistered hypotheses, each evaluated on LONG and SHORT books independently at
1x and 2x TCA inside NautilusTrader v2 (reusing the H123 native strategy: Rule-612 stop,
breathing_compound R-lock, 15:54 ET RTH flatten):

- H124 ``vwap_2sigma_climax_reversion_2to1``: causal 5-minute-cadence session VWAP +/- 2 sigma
  climax fade with stop = 0.5 x distance-to-VWAP (floor 1.00%, Rule-612 cap 2.00%) and the
  VWAP reconcile as target; entries need distance / stop >= 2.0.
- H125 ``orb_5m_rvol2x_atr_trail``: 09:30-09:35 ET opening-range breakout, causal time-of-day
  RVOL >= 2.0, stop = min(10% prior daily ATR, 2.00%) (native floor 1.00%).
- H126 ``mtf_stage2_vcp_ep_pead_swing``: causal prior-session Stage-2/4 daily regime, 20d
  breakout (VCP pivot), EP gap and PEAD continuation, confirmed by 15m / 1h / 1D alignment.
  The catalog replay is RTH-only, so the swing signal is expressed intraday and flat 15:54 ET.

No parameter is fitted: thresholds are fixed in the preregistration. Single-pass protocol:
register -> evaluate --workers 4 -> finalize -> upload-host.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import json
import multiprocessing
import os
import sys
import tempfile
import urllib.parse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from nautilus_trader.persistence import ParquetDataCatalog

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import run_h117_prewall_study as opening  # noqa: E402
from scripts import run_h119_prewall_study as h119  # noqa: E402
from scripts import run_h122_prewall_study as h122  # noqa: E402
from scripts import run_h123_upstream_tv_parity_study as h123  # noqa: E402
from scripts.resolve_tailnet_host import (  # noqa: E402
    resolve_mlflow_tracking_uri,
    resolve_xerj_url,
)
from scripts.run_h118_prewall_study import positive_paths  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import research  # noqa: E402

HID = "H124_H126_POSITIVE_SKEW_PREWALL_FALSIFICATION_V1"
H124 = "vwap_2sigma_climax_reversion_2to1"
H125 = "orb_5m_rvol2x_atr_trail"
H126 = "mtf_stage2_vcp_ep_pead_swing"
RULES = (H124, H125, H126)
BOOKS = ("LONG", "SHORT")
COSTS = (1, 2)
SYMBOLS = h119.SYMBOLS
DATA = opening.DATA
MAN = opening.MAN
DOSSIER_DIR = MAN / "dossiers"
PREREG = MAN / "prewall_h124_h126_prereg.json"
DOSSIER = DOSSIER_DIR / "h124_h126_positive_skew_dossier.json"
LEDGER = opening.LEDGER
STAGE = MAN / "h124_h126_host_upload"
SHEETS = MAN / "tearsheets/h124_h126"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DEFAULT_XERJ_URL = resolve_xerj_url()
STOP_K = 1.5  # H123 replay binds NATR multiplier 1.5, so tape NATR = stop_pct / 1.5
STOP_FLOOR = 0.01
RULE_612_CAP = 0.02
PARAMS: dict[str, Any] = {
    "h124": {
        "vwap_z_min": 2.0,
        "vbr_min": 2.0,
        "min_distance_to_stop": 2.0,
        "stop_fraction_of_distance": 0.5,
        "reconcile_z": 0.15,
        "cadence_minutes": 5,
        "window_close_minute": [576, 900],
    },
    "h125": {
        "or_close_minutes": [571, 575],
        "rvol_min": 2.0,
        "daily_atr_len": 14,
        "stop_fraction_of_daily_atr": 0.10,
        "window_close_minute": [576, 900],
    },
    "h126": {
        "sma_lens": [50, 150, 200],
        "breakout_lookback_days": 20,
        "ep_gap": 0.04,
        "rvol_breakout_min": 1.5,
        "rvol_ep_min": 2.5,
        "mtf_sync_min": 0.6,
        "pead_lookback_days": 5,
        "stop_fraction_of_daily_atr": 0.5,
        "window_close_minute": [586, 900],
    },
    "gates": "PROMOTE only if all 6 gates pass at 1x AND 2x with unprotected_shares_count == 0",
}
BASE = opening.BASE | {
    "hypothesis_id": HID,
    "parent_reflection_run": h119.REFLECTION,
    "predecessor": "H123_UPSTREAM_TV_NAUTILUS_PARITY_FALSIFICATION_V1",
}
sha, read, save_once = opening.sha, opening.read, opening.save_once
EXPECTED_TEARSHEETS = tuple(
    sorted(
        [f"nautilus_{r}_{b}_1x.html" for r in RULES for b in BOOKS]
        + [f"ml4t_{r}_{b}.html" for r in RULES for b in BOOKS]
        + ["skfolio_cpcv.html"]
    )
)


def stop_pct_to_tape_natr(stop_pct: float) -> float:
    """Convert a desired initial stop into the NATR the native profile multiplies by 1.5."""
    return float(np.clip(stop_pct, STOP_FLOOR, RULE_612_CAP)) / STOP_K


def first_per_symbol_day(df: pl.DataFrame) -> pl.DataFrame:
    """Keep only the first causal trigger per symbol/session (consumed even if unfilled)."""
    return df.sort(["symbol", "day", "ts"]).unique(
        ["symbol", "day"], keep="first", maintain_order=True
    )


def h124_entries(x: pl.DataFrame) -> pl.DataFrame:
    """Causal VWAP +/- 2 sigma climax fade entries with distance/stop >= 2.0."""
    p = PARAMS["h124"]
    c = pl.col
    lo, hi = p["window_close_minute"]
    base = x.filter(
        (c("minute") % p["cadence_minutes"] == 0)
        & c("minute").is_between(lo, hi)
        & (c("vbr_3_12") >= p["vbr_min"])
    ).with_columns(
        ((c("vwap") - c("c")).abs() / c("c")).alias("dist"),
    )
    base = base.with_columns(
        pl.min_horizontal(
            pl.max_horizontal(c("dist") * p["stop_fraction_of_distance"], pl.lit(STOP_FLOOR)),
            pl.lit(RULE_612_CAP),
        ).alias("stop_pct"),
    ).filter(c("dist") / c("stop_pct") >= p["min_distance_to_stop"])
    long_rows = base.filter((c("vwap_z") <= -p["vwap_z_min"]) & (c("c") > c("o"))).with_columns(
        pl.lit(1).alias("side")
    )
    short_rows = base.filter((c("vwap_z") >= p["vwap_z_min"]) & (c("c") < c("o"))).with_columns(
        pl.lit(-1).alias("side")
    )
    out = pl.concat([long_rows, short_rows]).select(
        "symbol", "day", "ts", "minute", "side", "stop_pct"
    )
    return first_per_symbol_day(out)


def h124_exits(x: pl.DataFrame, entries: pl.DataFrame) -> pl.DataFrame:
    """Rows after an entry where price has reconciled to VWAP (the 2R-or-better target)."""
    c = pl.col
    z = float(PARAMS["h124"]["reconcile_z"])
    ent = entries.select("symbol", "day", c("ts").alias("entry_ts"), "side")
    joined = x.select("symbol", "day", "ts", "vwap_z").join(ent, on=["symbol", "day"], how="inner")
    return joined.filter(
        (c("ts") > c("entry_ts"))
        & (((c("side") == 1) & (c("vwap_z") >= -z)) | ((c("side") == -1) & (c("vwap_z") <= z)))
    ).select("symbol", "ts", "side")


def h125_entries(x: pl.DataFrame, daily: pl.DataFrame) -> pl.DataFrame:
    """Zarattini-Aziz-Barbon 5-minute opening-range breakout with causal ToD RVOL."""
    p = PARAMS["h125"]
    c = pl.col
    o_lo, o_hi = p["or_close_minutes"]
    w_lo, w_hi = p["window_close_minute"]
    rng = (
        x.filter(c("minute").is_between(o_lo, o_hi))
        .group_by(["symbol", "day"])
        .agg(c("h").max().alias("orh"), c("l").min().alias("orl"), pl.len().alias("or_bars"))
        .filter(c("or_bars") == (o_hi - o_lo + 1))
    )
    base = (
        x.filter(c("minute").is_between(w_lo, w_hi) & (c("rvol_at_time") >= p["rvol_min"]))
        .join(rng, on=["symbol", "day"], how="inner")
        .join(daily.select("symbol", "day", "atr_pct"), on=["symbol", "day"], how="inner")
        .filter(c("atr_pct").is_not_null() & (c("atr_pct") > 0))
    )
    base = base.with_columns(
        pl.min_horizontal(
            c("atr_pct") * p["stop_fraction_of_daily_atr"], pl.lit(RULE_612_CAP)
        ).alias("stop_pct")
    )
    long_rows = base.filter(c("c") > c("orh")).with_columns(pl.lit(1).alias("side"))
    short_rows = base.filter(c("c") < c("orl")).with_columns(pl.lit(-1).alias("side"))
    out = pl.concat([long_rows, short_rows]).select(
        "symbol", "day", "ts", "minute", "side", "stop_pct"
    )
    return first_per_symbol_day(out)


def h126_entries(x: pl.DataFrame, daily: pl.DataFrame) -> pl.DataFrame:
    """Stage-2/4 daily regime with VCP pivot, EP gap or PEAD continuation, MTF-confirmed."""
    p = PARAMS["h126"]
    c = pl.col
    w_lo, w_hi = p["window_close_minute"]
    day_open = x.group_by(["symbol", "day"]).agg(c("o").first().alias("day_open"))
    base = (
        x.filter(c("minute").is_between(w_lo, w_hi))
        .join(day_open, on=["symbol", "day"], how="inner")
        .join(daily, on=["symbol", "day"], how="inner")
        .filter(c("atr_pct").is_not_null() & c("sma200").is_not_null() & c("hi20").is_not_null())
        .with_columns((c("day_open") / c("prev_close") - 1.0).alias("gap"))
    )
    stage2 = (
        (c("prev_close") > c("sma50"))
        & (c("sma50") > c("sma150"))
        & (c("sma150") > c("sma200"))
        & (c("sma200") > c("sma200_lag20"))
    )
    stage4 = (
        (c("prev_close") < c("sma50"))
        & (c("sma50") < c("sma150"))
        & (c("sma150") < c("sma200"))
        & (c("sma200") < c("sma200_lag20"))
    )
    gap = float(p["ep_gap"])
    long_trig = (
        ((c("c") > c("hi20")) & (c("rvol_at_time") >= p["rvol_breakout_min"]))
        | ((c("gap") >= gap) & (c("rvol_at_time") >= p["rvol_ep_min"]) & (c("c") > c("day_open")))
        | (
            (c("ep_recent_up") == 1)
            & (c("c") > c("vwap"))
            & (c("c") > c("day_open"))
            & (c("rvol_at_time") >= p["rvol_breakout_min"])
        )
    )
    short_trig = (
        ((c("c") < c("lo20")) & (c("rvol_at_time") >= p["rvol_breakout_min"]))
        | ((c("gap") <= -gap) & (c("rvol_at_time") >= p["rvol_ep_min"]) & (c("c") < c("day_open")))
        | (
            (c("ep_recent_dn") == 1)
            & (c("c") < c("vwap"))
            & (c("c") < c("day_open"))
            & (c("rvol_at_time") >= p["rvol_breakout_min"])
        )
    )
    mtf_min = float(p["mtf_sync_min"])
    long_rows = base.filter(
        stage2
        & long_trig
        & (c("ret_15m") > 0)
        & (c("ret_1h_eff") > 0)
        & (c("mtf_long_sync") >= mtf_min)
    ).with_columns(pl.lit(1).alias("side"))
    short_rows = base.filter(
        stage4
        & short_trig
        & (c("ret_15m") < 0)
        & (c("ret_1h_eff") < 0)
        & (c("mtf_short_sync") >= mtf_min)
    ).with_columns(pl.lit(-1).alias("side"))
    out = pl.concat([long_rows, short_rows]).with_columns(
        pl.min_horizontal(
            pl.max_horizontal(c("atr_pct") * p["stop_fraction_of_daily_atr"], pl.lit(STOP_FLOOR)),
            pl.lit(RULE_612_CAP),
        ).alias("stop_pct")
    )
    return first_per_symbol_day(out.select("symbol", "day", "ts", "minute", "side", "stop_pct"))


def daily_features(daily_bars: pl.DataFrame) -> pl.DataFrame:
    """Prior-session-only daily context (every value is shifted so day t sees <= t-1)."""
    p125, p126 = PARAMS["h125"], PARAMS["h126"]
    c = pl.col
    n_atr = int(p125["daily_atr_len"])
    look = int(p126["breakout_lookback_days"])
    pead = int(p126["pead_lookback_days"])
    d = (
        daily_bars.sort(["symbol", "day"])
        .with_columns(
            pl.max_horizontal(
                c("h") - c("l"),
                (c("h") - c("c").shift(1).over("symbol")).abs(),
                (c("l") - c("c").shift(1).over("symbol")).abs(),
            ).alias("tr"),
            (c("o") / c("c").shift(1).over("symbol") - 1.0).alias("gap_d"),
        )
        .with_columns(
            (c("tr").rolling_mean(n_atr, min_samples=n_atr).over("symbol") / c("c")).alias("_atr"),
            *[
                c("c").rolling_mean(n, min_samples=n).over("symbol").alias(f"_sma{n}")
                for n in p126["sma_lens"]
            ],
            c("h").rolling_max(look, min_samples=look).over("symbol").alias("_hi20"),
            c("l").rolling_min(look, min_samples=look).over("symbol").alias("_lo20"),
            (c("gap_d") >= p126["ep_gap"]).cast(pl.Int8).alias("_ep_up"),
            (c("gap_d") <= -p126["ep_gap"]).cast(pl.Int8).alias("_ep_dn"),
        )
        .with_columns(
            c("_sma200").shift(20).over("symbol").alias("_sma200_lag20"),
            c("_ep_up").rolling_max(pead, min_samples=1).over("symbol").alias("_pead_up"),
            c("_ep_dn").rolling_max(pead, min_samples=1).over("symbol").alias("_pead_dn"),
        )
    )
    shifted = d.select(
        "symbol",
        "day",
        c("c").shift(1).over("symbol").alias("prev_close"),
        c("_atr").shift(1).over("symbol").alias("atr_pct"),
        c("_sma50").shift(1).over("symbol").alias("sma50"),
        c("_sma150").shift(1).over("symbol").alias("sma150"),
        c("_sma200").shift(1).over("symbol").alias("sma200"),
        c("_sma200_lag20").shift(1).over("symbol").alias("sma200_lag20"),
        c("_hi20").shift(1).over("symbol").alias("hi20"),
        c("_lo20").shift(1).over("symbol").alias("lo20"),
        c("_pead_up").shift(1).over("symbol").fill_null(0).alias("ep_recent_up"),
        c("_pead_dn").shift(1).over("symbol").fill_null(0).alias("ep_recent_dn"),
    )
    return shifted


def load_daily_history(end_iso: str) -> pl.DataFrame:
    """Aggregate catalog RTH 1m bars to completed daily bars (2024-01-02..end, pre-wall only)."""
    disc.assert_pre_wall_date(end_iso)
    src = DATA / "nautilus-catalog-full-prewall"
    instruments = {str(i.id.symbol): i for i in ParquetDataCatalog(str(src)).instruments()}
    start = opening.WINDOWS["tuning"][0]
    c = pl.col
    frames: list[pl.DataFrame] = []
    for sym in SYMBOLS:
        bt = f"{instruments[sym].id}-1-MINUTE-LAST-EXTERNAL"
        frames.append(
            pl.scan_parquet(src / "data/bars" / bt / "*.parquet")
            .filter(
                c("ts_event").is_between(
                    datetime.fromisoformat(start).replace(tzinfo=UTC),
                    datetime.fromisoformat(end_iso).replace(tzinfo=UTC) + timedelta(days=1),
                    closed="left",
                )
            )
            .with_columns(c("ts_event").dt.convert_time_zone("America/New_York").alias("et"))
            .with_columns(
                c("et").dt.strftime("%Y-%m-%d").alias("day"),
                (c("et").dt.hour().cast(pl.Int32) * 60 + c("et").dt.minute()).alias("minute"),
            )
            .filter(c("minute").is_between(571, 960))
            .sort("ts_event")
            .group_by("day", maintain_order=True)
            .agg(
                c("open").first().cast(pl.Float64).alias("o"),
                c("high").max().cast(pl.Float64).alias("h"),
                c("low").min().cast(pl.Float64).alias("l"),
                c("close").last().cast(pl.Float64).alias("c"),
            )
            .with_columns(pl.lit(sym).alias("symbol"))
            .collect()
        )
    return pl.concat(frames)


def build_tapes(
    entries: dict[str, pl.DataFrame], exits: dict[str, pl.DataFrame]
) -> dict[tuple[str, str], dict]:
    """Convert entry/exit frames to the (ignition, turn, regime, natr) tape the strategy reads."""
    tapes: dict[tuple[str, str], dict] = {
        (rule, book): {sym: {} for sym in SYMBOLS} for rule in RULES for book in BOOKS
    }
    for rule, frame in entries.items():
        for sym, ts, side, stop in frame.select("symbol", "ts", "side", "stop_pct").iter_rows():
            book = "LONG" if side == 1 else "SHORT"
            tapes[rule, book][str(sym)][int(ts)] = (int(side), 0, 0, stop_pct_to_tape_natr(stop))
    for rule, frame in exits.items():
        for sym, ts, side in frame.iter_rows():
            book = "LONG" if side == 1 else "SHORT"
            tape = tapes[rule, book][str(sym)]
            if int(ts) not in tape:
                tape[int(ts)] = (0, -int(side), 0, stop_pct_to_tape_natr(STOP_FLOOR))
    return tapes


def leg_verdict(cells: dict[str, dict[str, Any]]) -> str:
    """PROMOTE only when every 1x/2x cell is safe and passes all six gates."""
    ok = all(
        cells[c]["safe"]
        and cells[c]["gates_passed_count"] == 6
        and cells[c]["unprotected_shares_count"] == 0
        for c in ("1x", "2x")
    )
    return "PROMOTE" if ok else "DISCARD"


def ledger_k(path: Path) -> int:
    """Return latest cumulative K from the trial ledger; refuse double counting."""
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    if not rows or any(r.get("hypothesis_id") == HID for r in rows):
        raise ValueError("ledger empty or H124-H126 already counted")
    return opening.read_prior_ledger_cumulative_k(
        path, max(int(r.get("cumulative_K_after") or 0) for r in rows)
    )


def verify_lock() -> str:
    """Verify the preregistration SHA-256 lock and the pre-wall cutoff."""
    if not PREREG.is_file() or not (STAGE / "prereg_lock.json").is_file():
        raise FileNotFoundError("missing H124-H126 preregistration or lock")
    digest = sha(PREREG)
    doc = read(PREREG)
    if (
        read(STAGE / "prereg_lock.json").get("prereg_sha256") != digest
        or doc.get("hypothesis_id") != HID
    ):
        raise ValueError("H124-H126 preregistration drift")
    disc.assert_pre_wall_date(doc["prewall_cutoff_iso"])
    return digest


def register() -> None:
    """Freeze the fixed (un-fitted) preregistration before the Holdout is opened."""
    k = ledger_k(LEDGER)
    doc = BASE | {
        "schema_version": "tier0.h124-h126.preregistration.v1",
        "registered_at_utc": opening.now(),
        "prior_cumulative_K": k,
        "trials_planned": 6,
        "cumulative_K_if_run": k + 6,
        "universe": list(SYMBOLS),
        "window_holdout": list(opening.WINDOWS["holdout"]),
        "params": PARAMS,
        "limitations_declared": [
            "RTH-only 1m catalog: swing signals are expressed intraday and flat 15:54 ET.",
            "Native profile floors the initial stop at 1.00%; sub-1% ATR stops are floored.",
        ],
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "nautilus_trader",
                "hftbacktest",
                "skfolio",
                "ml4t-diagnostic",
                "ml4t-engineer",
                "optuna",
                "mlflow",
            )
        },
    }
    save_once(PREREG, doc)
    save_once(STAGE / "prereg_lock.json", {"hypothesis_id": HID, "prereg_sha256": sha(PREREG)})


def _native_job(rule, book, mult, path, days, total, tape, actions, digest):
    key = f"{rule}_{book}_{mult}x"
    print("Starting H124-H126 native", key, flush=True)
    report = h123.replay(
        opening.Panel(path, pl.DataFrame(), days, total),
        tape,
        book,
        mult,
        primary_arm=True,
        actions=actions,
        sheet=SHEETS / f"nautilus_{key}.html" if mult == 1 else None,
    )
    if report["bars_processed"] != total or any(
        s != (1 if book == "LONG" else -1) for _sym, _ts, s in report["entries"]
    ):
        raise ValueError("incomplete native tape or wrong-book submission")
    report["prereg_sha256"] = digest
    out_path = STAGE / f"{key}.json"
    save_once(out_path, report)
    print("H124-H126 native complete", key, report["n_trades"], flush=True)
    return out_path.name, sha(out_path)


def evaluate(workers: int) -> None:
    """Open the Holdout once and seal NautilusTrader v2 replays and hftbacktest L1 receipts."""
    digest = verify_lock()
    if workers < 1:
        raise ValueError("workers must be positive")
    save_once(STAGE / "holdout_started.json", {"prereg_sha256": digest, "utc": opening.now()})
    with tempfile.TemporaryDirectory(prefix="h124-h126-") as tmp:
        panel = h123.load_panel("holdout", Path(tmp))
        if set(panel.days) != set(panel.x["day"].unique()):
            raise ValueError("missing entire XNYS session")
        daily = daily_features(load_daily_history(opening.WALL))
        ent = {
            H124: h124_entries(panel.x),
            H125: h125_entries(panel.x, daily),
            H126: h126_entries(panel.x, daily),
        }
        exits = {H124: h124_exits(panel.x, ent[H124])}
        tapes = build_tapes(ent, exits)
        raw_actions = opening.load_pit_corporate_actions(
            DATA / "prewall-lake", symbols=SYMBOLS, as_of_date_iso=opening.WALL
        )
        actions = h123.causal_corporate_actions(raw_actions, allow_eod_close_inferred=False)
        audit = {
            "sessions": len(panel.days),
            "bars": panel.bars,
            "first": panel.days[0],
            "last": panel.days[-1],
            "entries_by_hypothesis": {
                r: {
                    "LONG": int(ent[r].filter(pl.col("side") == 1).height),
                    "SHORT": int(ent[r].filter(pl.col("side") == -1).height),
                }
                for r in RULES
            },
            "h124_reconcile_exit_rows": int(exits[H124].height),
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
                l1_path = STAGE / f"{key}_l1.json"
                save_once(l1_path, h119.l1(rep["entries"], m) | {"prereg_sha256": digest})
                hashes[l1_path.name] = sha(l1_path)
    save_once(
        STAGE / "native_complete.json",
        {
            "prereg_sha256": digest,
            "sha256": hashes | {"admission.json": sha(STAGE / "admission.json")},
        },
    )


def score(run: dict, trial_runs: list[dict], queue: dict, k: int) -> dict[str, Any]:
    """Score one hypothesis/leg/cost cell with trials = all three hypotheses on that cell."""
    days = list(run["daily_pnl"])
    if any(list(t["daily_pnl"]) != days for t in trial_runs):
        raise ValueError("unaligned hypothesis sessions")
    native = [np.array([x[1] for x in t["trades"]], dtype=float) for t in trial_runs]
    daily = [np.array(list(t["daily_pnl"].values()), dtype=float) for t in trial_runs]
    if not all(np.isfinite(a).all() for a in (*native, *daily)):
        raise ValueError("nonfinite native results")
    mine = np.array([x[1] for x in run["trades"]], dtype=float)
    try:
        var = research._compute_empirical_trial_sr_variance([a for a in native if a.size > 1])
    except (ValueError, FloatingPointError):
        var = None
    try:
        pbo = research._compute_cpcv_pbo(daily)
    except (ValueError, FloatingPointError):
        pbo = None
    f = research.falsify_trade_returns(mine, n_trials_total=k, variance_trials=var, pbo=pbo)
    split_pos, n_splits = h119.distinct_cpcv_split_positives(mine)
    pos, n = positive_paths(mine)
    gates = {"1_hftbacktest_l1_markout": bool(queue["gate_1_passed"]), **f["gate_checks"]}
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
        "mean_daily_net_usd": float(np.mean(list(run["daily_pnl"].values()))),
        "l1_markout": {k_q: v_q for k_q, v_q in queue.items() if k_q != "receipts"},
        "falsification": f,
        "submissions": len(run["entries"]),
    }


def attribution() -> None:
    """Render unmodified ml4t-diagnostic per-hypothesis and skfolio CPCV tearsheets."""
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

    SHEETS.mkdir(parents=True, exist_ok=True)
    for r in RULES:
        for b in BOOKS:
            pnl = read(STAGE / f"{r}_{b}_1x.json")["daily_pnl"]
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
                title=f"H124-H126 {r} {b} daily realized equity",
                output_path=SHEETS / f"ml4t_{r}_{b}.html",
            )
    research._cpcv().plot_train_test_folds().write_html(str(SHEETS / "skfolio_cpcv.html"))


def recover(ledger_path: Path, dest: Path) -> None:
    """Quarantine orphan .pending dossiers or finish publishing the authenticated one."""
    with ledger_path.open("r") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        rows = [r for line in stream if (r := json.loads(line)).get("hypothesis_id") == HID]
        pending = dest.with_suffix(".json.pending")
        if not rows:
            if pending.exists() and not dest.exists():
                pending.rename(dest.with_name(f"{pending.name}.orphan.{os.getpid()}"))
            raise ValueError("ledger does not authenticate H124-H126 dossier")
        source = dest if dest.exists() else pending
        if len(rows) != 1 or rows[0].get("dossier_sha256") != sha(source):
            raise ValueError("ledger does not authenticate H124-H126 dossier")
        if not dest.exists():
            os.link(pending, dest)
        if pending.exists():
            if sha(pending) != sha(dest):
                raise ValueError("conflicting pending H124-H126 dossier")
            pending.unlink()


def finalize() -> None:
    """Verify sealed receipts, score six cells x two costs, render sheets, publish dossier."""
    lock = verify_lock()
    DOSSIER_DIR.mkdir(parents=True, exist_ok=True)
    if DOSSIER.exists() or DOSSIER.with_suffix(".json.pending").exists():
        raise FileExistsError("final or pending dossier exists")
    receipt = read(STAGE / "native_complete.json")
    keys = [(r, b, m) for r in RULES for b in BOOKS for m in COSTS]
    expected = (
        {"admission.json"}
        | {f"{r}_{b}_{m}x.json" for r, b, m in keys}
        | {f"{r}_{b}_{m}x_l1.json" for r, b, m in keys}
    )
    if (
        receipt["prereg_sha256"] != lock
        or set(receipt["sha256"]) != expected
        or any(sha(STAGE / p) != h for p, h in receipt["sha256"].items())
    ):
        raise ValueError("unsealed H124-H126 receipts")
    runs = {(r, b, m): read(STAGE / f"{r}_{b}_{m}x.json") for r, b, m in keys}
    queues = {(r, b, m): read(STAGE / f"{r}_{b}_{m}x_l1.json") for r, b, m in keys}
    attribution()
    if [p.name for p in sorted(SHEETS.iterdir())] != list(EXPECTED_TEARSHEETS):
        raise ValueError("unexpected or missing H124-H126 tearsheets")
    with LEDGER.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        prior = ledger_k(LEDGER)
        k = prior + 6
        results = {
            r: {
                b: {
                    f"{m}x": score(
                        runs[r, b, m], [runs[t, b, m] for t in RULES], queues[r, b, m], k
                    )
                    for m in COSTS
                }
                for b in BOOKS
            }
            for r in RULES
        }
        legs = {r: {b: leg_verdict(results[r][b]) for b in BOOKS} for r in RULES}
        promoted = sorted(f"{r}:{b}" for r in RULES for b in BOOKS if legs[r][b] == "PROMOTE")
        verdict = "PROMOTE" if promoted else "DISCARD"
        accounting = {"prior_cumulative_K": prior, "trials_evaluated": 6, "cumulative_K_after": k}
        d = BASE | {
            "schema_version": "tier0.h124-h126.dossier.v1",
            "generated_at_utc": opening.now(),
            "prereg_sha256": lock,
            "verdict": verdict,
            "per_hypothesis_leg_verdict": legs,
            "promoted_cells": promoted,
            "trial_accounting": accounting,
            "params": PARAMS,
            "arms": results,
            "historical_short_locates_verified": False,
            "coverage": read(STAGE / "admission.json"),
            "unprotected_shares_count": max(r["unprotected_shares_count"] for r in runs.values()),
            "tearsheets": {p.name: sha(p) for p in sorted(SHEETS.iterdir())},
            "native_receipts": receipt["sha256"],
            "limitations": read(PREREG)["limitations_declared"]
            + [
                "Historical short locates are simulated, not live-confirmed.",
                "Earlier pre-wall hypotheses used these Holdout dates; not a prospective sample.",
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
                "headline_arm": "|".join(RULES),
                "prereg_sha256": lock,
                "prereg_path": PREREG.name,
                "per_leg_verdict": {f"{r}:{b}": legs[r][b] for r in RULES for b in BOOKS},
                "verdict": verdict,
                "recorded_at_utc": opening.now(),
            }
        )
        if ledger_k(LEDGER) != prior:
            raise ValueError("K drift during H124-H126 scoring")
        stream.seek(0, os.SEEK_END)
        h122.publish(d, row, stream, DOSSIER)


def _push_xerj_lesson(xerj_url: str, dossier: dict[str, Any], dossier_sha: str) -> dict[str, Any]:
    """Push the verified H124-H126 lesson into XERJ tier0-compounding-lessons."""
    parsed = urllib.parse.urlparse(xerj_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported XERJ URL: {xerj_url}")
    doc_id = f"h124-h126-{dossier['verdict'].lower()}-{dossier_sha[:12]}"
    path = f"{parsed.path.rstrip('/')}/tier0-compounding-lessons/_doc/{doc_id}"
    payload = {
        "hypothesis_id": HID,
        "verdict": dossier["verdict"],
        "per_hypothesis_leg_verdict": dossier["per_hypothesis_leg_verdict"],
        "trial_accounting": dossier["trial_accounting"],
        "dossier_sha256": dossier_sha,
        "prereg_sha256": dossier["prereg_sha256"],
        "recorded_at_utc": dossier["generated_at_utc"],
        "summary_metrics": {
            f"{r}_{b}_{c}": {
                "n_trades": dossier["arms"][r][b][c]["n_trades"],
                "net_pnl_usd": dossier["arms"][r][b][c]["net_pnl_usd"],
                "gates_passed_count": dossier["arms"][r][b][c]["gates_passed_count"],
            }
            for r in RULES
            for b in BOOKS
            for c in ("1x", "2x")
        },
    }
    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.netloc, timeout=5.0)
    try:
        conn.request(
            "PUT",
            path,
            body=json.dumps(payload, sort_keys=True).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read()
        if not (200 <= resp.status < 300):
            raise RuntimeError(f"XERJ PUT failed: {resp.status} {raw.decode('utf-8', 'replace')}")
        res = json.loads(raw.decode("utf-8"))
        return {"pushed": True, "index": "tier0-compounding-lessons", "id": res.get("_id", doc_id)}
    finally:
        conn.close()


def upload_host(
    *,
    optuna_db_path: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    experiment_id: str = "17",
    xerj_url: str | None = None,
) -> dict[str, Any]:
    """Idempotently record sealed Optuna trials, the MLflow Exp 17 run, and the XERJ lesson."""
    import optuna
    from mlflow.tracking import MlflowClient

    recover(LEDGER, DOSSIER)
    lock = verify_lock()
    d = read(DOSSIER)
    digest = sha(DOSSIER)
    if d["prereg_sha256"] != lock:
        raise ValueError("unbound H124-H126 dossier")
    forbidden_prefix = "/" + "home/sota/"
    if set(d["tearsheets"]) != set(EXPECTED_TEARSHEETS):
        raise ValueError("tearsheet manifest drift")
    for fname, exp_sha in d["tearsheets"].items():
        raw = (SHEETS / fname).read_bytes()
        if hashlib.sha256(raw).hexdigest() != exp_sha:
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
        study = optuna.create_study(
            study_name=HID,
            storage=optuna.storages.RDBStorage(f"sqlite:///{db}"),
            direction="maximize",
            load_if_exists=True,
        )
        study.set_user_attr("dossier_sha256", digest)
        study.set_user_attr("prereg_sha256", lock)
        for r in RULES:
            for b in BOOKS:
                key = f"H124H126.{r}.{b}"
                attrs = {
                    "h124_h126_key": key,
                    "arm": r,
                    "leg": b,
                    "dossier_sha256": digest,
                    "prereg_sha256": lock,
                }
                if not [t for t in study.trials if t.user_attrs.get("h124_h126_key") == key]:
                    study.add_trial(
                        optuna.trial.create_trial(
                            value=d["arms"][r][b]["1x"]["mean_daily_net_usd"], user_attrs=attrs
                        )
                    )
        resolved_mlflow_uri = resolve_mlflow_tracking_uri(explicit=mlflow_tracking_uri)
        resolved_xerj_url = resolve_xerj_url(explicit=xerj_url)
        client = MlflowClient(tracking_uri=resolved_mlflow_uri)
        if client.get_experiment(experiment_id).lifecycle_stage != "active":
            raise ValueError(f"MLflow experiment {experiment_id} unavailable")
        hits = client.search_runs(
            [experiment_id], filter_string=f"tags.h124_h126_digest = '{digest}'"
        )
        run = (
            hits[0]
            if hits
            else client.create_run(
                experiment_id, tags={"h124_h126_digest": digest, "mlflow.runName": HID}
            )
        )
        rid = run.info.run_id
        if run.data.tags.get("h124_h126_complete") != digest:
            client.log_param(rid, "verdict", d["verdict"])
            client.log_param(rid, "prior_cumulative_K", d["trial_accounting"]["prior_cumulative_K"])
            client.log_param(rid, "cumulative_K_after", d["trial_accounting"]["cumulative_K_after"])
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
                        ):
                            client.log_metric(rid, f"{arm}.{book}.{cost}.{m_key}", r_doc[m_key])
            for artifact in (DOSSIER, PREREG):
                client.log_artifact(rid, str(artifact))
            for fname in sorted(EXPECTED_TEARSHEETS):
                client.log_artifact(rid, str(SHEETS / fname), artifact_path="tearsheets")
            client.set_terminated(rid)
            client.set_tag(rid, "h124_h126_complete", digest)
        return {
            "optuna_study_id": study._study_id,
            "optuna_study_name": HID,
            "optuna_trials": len(study.trials),
            "mlflow_experiment_id": experiment_id,
            "mlflow_run_id": rid,
            "dossier_sha256": digest,
            "xerj": _push_xerj_lesson(resolved_xerj_url, d, digest),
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
