#!/usr/bin/env python3
"""Algo Trader Plus 10k RPM historical backfill & PIT corporate-action lake builder.

Fetches 9+ years (2016-01-01..2026-10-15 pre-wall, plus strictly segregated
post-wall holdout when `--postwall-end` is provided) of US Equities (stocks & ETFs)
bars, trades (for 1s/5s/15s sub-minute intervals), and PIT corporate actions via
`AlgoTraderPlusBudgeter` and non-truncating pagination, applies causal PIT split /
reverse-split adjustments, writes `prewall-lake` + `1s..1D` MTF sync frames, and
optionally populates a NautilusTrader `ParquetDataCatalog`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import alpaca.data as ad
import alpaca.trading as at
import nautilus_trader.model as nm
import polars as pl
from alpaca.data.enums import Adjustment, CorporateActionsType, DataFeed
from alpaca.data.historical.corporate_actions import CorporateActionsClient
from alpaca.data.requests import (
    CorporateActionsRequest,
    StockBarsRequest,
    StockTradesRequest,
)
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.trading.requests import GetAssetsRequest
from nautilus_trader.persistence import ParquetDataCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota.live import scanner as sc  # noqa: E402

_NY_TZ = ZoneInfo("America/New_York")
DEFAULT_COHORT_SYMBOLS: tuple[str, ...] = (
    "SLGL",
    "MRNA",
    "NVDA",
    "TQQQ",
    "SOXL",
    "SOXS",
    "SQQQ",
    "SPY",
    "QQQ",
    "SOXX",
    "RSP",
)
DEFAULT_PREWALL_START: date = date(2016, 1, 1)
DEFAULT_PREWALL_END: date = disc.MAX_PREWALL_DATE

RAW_BARS_SCHEMA: pl.Schema = pl.Schema(
    {
        "symbol": pl.Utf8(),
        "t_ns": pl.Int64(),
        "o": pl.Float64(),
        "h": pl.Float64(),
        "l": pl.Float64(),
        "c": pl.Float64(),
        "v": pl.Float64(),
        "n": pl.Int64(),
        "vw": pl.Float64(),
    }
)
RAW_TRADES_SCHEMA: pl.Schema = pl.Schema(
    {
        "symbol": pl.Utf8(),
        "t_ns": pl.Int64(),
        "x": pl.Utf8(),
        "p": pl.Float64(),
        "s": pl.Float64(),
        "c": pl.List(pl.Utf8()),
        "i": pl.Int64(),
        "z": pl.Utf8(),
        "u": pl.Utf8(),
    }
)


def _ny_date_from_ns(ts_ns: int) -> date:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC).astimezone(_NY_TZ).date()


def _to_utc_ns(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) else None
    if isinstance(val, datetime):
        dt = val.replace(tzinfo=UTC) if val.tzinfo is None else val.astimezone(UTC)
        return int(dt.timestamp() * 1_000_000_000)
    if isinstance(val, str):
        dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
        dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return int(dt_utc.timestamp() * 1_000_000_000)
    return None


def _ga(obj: Any, attr: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(attr, default)
    return getattr(obj, attr, default)


def _normalize_split_events(
    corp_actions: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
    *,
    as_of_date: date,
) -> dict[str, list[tuple[date, float]]]:
    """Extract causal PIT `(ex_date, old_rate / new_rate)` split events `<= as_of_date`."""
    raw_items: list[Any] = []
    if isinstance(corp_actions, Mapping):
        for bucket in ("reverse_splits", "forward_splits"):
            raw_items.extend(corp_actions.get(bucket) or ())
    else:
        raw_items.extend(corp_actions or ())

    by_sym: dict[str, list[tuple[date, float]]] = {}
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, date, float, float]] = set()
    for item in raw_items:
        sym = str(_ga(item, "symbol", "") or "").strip().upper()
        if not sym:
            continue
        action_id = str(_ga(item, "id", "") or "").strip()
        if action_id and action_id in seen_ids:
            continue
        old_raw = _ga(item, "old_rate")
        new_raw = _ga(item, "new_rate")
        try:
            old_rate = float(old_raw) if old_raw is not None else 0.0
            new_rate = float(new_raw) if new_raw is not None else 0.0
        except (ValueError, TypeError):
            continue
        if old_rate <= 0.0 or new_rate <= 0.0:
            continue
        factor = old_rate / new_rate
        if not math.isfinite(factor) or factor <= 0.0:
            continue
        raw_ex = _ga(item, "ex_date") or _ga(item, "process_date")
        if raw_ex is None:
            continue
        ex_day = raw_ex if isinstance(raw_ex, date) else disc.parse_iso_date(str(raw_ex)[:10])
        if ex_day > as_of_date:
            # Strict PIT: ignore splits whose ex_date lies after as_of_date.
            continue
        dedup_key = (sym, ex_day, round(old_rate, 12), round(new_rate, 12))
        if dedup_key in seen_keys:
            continue
        if action_id:
            seen_ids.add(action_id)
        seen_keys.add(dedup_key)
        by_sym.setdefault(sym, []).append((ex_day, factor))

    for sym_events in by_sym.values():
        sym_events.sort(key=lambda pair: pair[0])
    return by_sym


def apply_pit_corporate_action_adjustments(
    df: pl.DataFrame,
    corp_actions: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
    *,
    as_of_date: date,
    kind: str = "bars",
) -> pl.DataFrame:
    """Apply PIT forward/reverse split adjustments (`old_rate / new_rate`) prior to ex_date.

    Vectorized in Polars (`join_asof`, zero `to_dicts()`). Strictly ignores any corporate
    action with `ex_date > as_of_date` and preserves full `Float64` precision across
    Rule-612 sub-dollar (`$0.0001 <-> $0.01`) boundaries.
    """
    if df.height == 0:
        return df
    events_by_sym = _normalize_split_events(corp_actions, as_of_date=as_of_date)
    if not events_by_sym:
        return df

    bp_rows: list[dict[str, Any]] = []
    for sym, sym_events in events_by_sym.items():
        merged_by_day: dict[date, float] = {}
        for ex_day, factor in sym_events:
            merged_by_day[ex_day] = merged_by_day.get(ex_day, 1.0) * factor
        sorted_days = sorted(merged_by_day.items(), key=lambda pair: pair[0])
        suffix = 1.0
        sym_bp: list[tuple[int, float]] = []
        for ex_day, factor in reversed(sorted_days):
            suffix *= factor
            ex_utc_ns = (
                int(datetime.combine(ex_day, time(0, 0), tzinfo=_NY_TZ).astimezone(UTC).timestamp())
                * 1_000_000_000
            )
            sym_bp.append((ex_utc_ns - 1, suffix))
        for bp_ns, cum_f in reversed(sym_bp):
            bp_rows.append({"_sym_u": sym, "_bp_ns": bp_ns, "_cum_factor": cum_f})

    if not bp_rows:
        return df

    factor_df = pl.DataFrame(
        bp_rows,
        schema={"_sym_u": pl.Utf8(), "_bp_ns": pl.Int64(), "_cum_factor": pl.Float64()},
    ).sort("_bp_ns")

    orig_cols = list(df.columns)
    joined = (
        df.with_row_index("_row_idx")
        .with_columns(
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("_sym_u"),
            pl.col("t_ns").cast(pl.Int64).alias("_t_ns_join"),
        )
        .sort("_t_ns_join")
        .join_asof(
            factor_df,
            left_on="_t_ns_join",
            right_on="_bp_ns",
            by="_sym_u",
            strategy="forward",
            check_sortedness=False,
        )
        .with_columns(pl.col("_cum_factor").fill_null(1.0))
    )

    adj_exprs: list[pl.Expr] = []
    if kind == "trades":
        if "p" in orig_cols:
            adj_exprs.append((pl.col("p").cast(pl.Float64) * pl.col("_cum_factor")).alias("p"))
        if "s" in orig_cols:
            adj_exprs.append((pl.col("s").cast(pl.Float64) / pl.col("_cum_factor")).alias("s"))
    else:
        for col in ("o", "h", "l", "c", "vw"):
            if col in orig_cols:
                adj_exprs.append((pl.col(col).cast(pl.Float64) * pl.col("_cum_factor")).alias(col))
        if "v" in orig_cols:
            adj_exprs.append((pl.col("v").cast(pl.Float64) / pl.col("_cum_factor")).alias("v"))

    out = joined.with_columns(adj_exprs).sort("_row_idx").select(orig_cols)
    schema = RAW_TRADES_SCHEMA if kind == "trades" else RAW_BARS_SCHEMA
    cast_schema = pl.Schema({k: v for k, v in schema.items() if k in orig_cols})
    return out.cast(cast_schema) if len(cast_schema) > 0 else out


def _bars_objs_to_df(bars_map: Mapping[str, Sequence[Any]]) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for sym, seq in bars_map.items():
        sym_u = str(sym).strip().upper()
        for b in seq or ():
            ts_ns = _to_utc_ns(_ga(b, "timestamp") or _ga(b, "t") or _ga(b, "t_ns"))
            cl = float(_ga(b, "close") if _ga(b, "close") is not None else _ga(b, "c", 0.0))
            if ts_ns is None or cl <= 0.0:
                continue
            op = float(_ga(b, "open") if _ga(b, "open") is not None else _ga(b, "o", cl))
            hi = float(_ga(b, "high") if _ga(b, "high") is not None else _ga(b, "h", cl))
            lo = float(_ga(b, "low") if _ga(b, "low") is not None else _ga(b, "l", cl))
            vo = max(
                0.0,
                float(_ga(b, "volume") if _ga(b, "volume") is not None else _ga(b, "v", 0.0)),
            )
            tc = int(
                max(
                    1.0,
                    float(
                        _ga(b, "trade_count")
                        if _ga(b, "trade_count") is not None
                        else _ga(b, "n", 1)
                    ),
                )
            )
            vw_raw = _ga(b, "vwap") if _ga(b, "vwap") is not None else _ga(b, "vw")
            vw = float(vw_raw) if vw_raw is not None and float(vw_raw) > 0.0 else cl
            rows.append(
                {
                    "symbol": sym_u,
                    "t_ns": ts_ns,
                    "o": op,
                    "h": max(hi, op, cl),
                    "l": min(lo, op, cl),
                    "c": cl,
                    "v": vo,
                    "n": tc,
                    "vw": vw,
                }
            )
    if not rows:
        return pl.DataFrame(schema=RAW_BARS_SCHEMA)
    return pl.DataFrame(rows, schema=RAW_BARS_SCHEMA).sort(["symbol", "t_ns"])


def _trades_objs_to_df(trades_map: Mapping[str, Sequence[Any]]) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for sym, seq in trades_map.items():
        sym_u = str(sym).strip().upper()
        for tr in seq or ():
            ts_ns = _to_utc_ns(_ga(tr, "timestamp") or _ga(tr, "t") or _ga(tr, "t_ns"))
            px = float(_ga(tr, "price") if _ga(tr, "price") is not None else _ga(tr, "p", 0.0))
            if ts_ns is None or px <= 0.0:
                continue
            sz = max(
                0.0,
                float(_ga(tr, "size") if _ga(tr, "size") is not None else _ga(tr, "s", 0.0)),
            )
            raw_cond = _ga(tr, "conditions") if _ga(tr, "conditions") is not None else _ga(tr, "c")
            conds = (
                [str(x) for x in raw_cond]
                if isinstance(raw_cond, Sequence) and not isinstance(raw_cond, str)
                else ([] if raw_cond is None else [str(raw_cond)])
            )
            rows.append(
                {
                    "symbol": sym_u,
                    "t_ns": ts_ns,
                    "x": str(
                        _ga(tr, "exchange") if _ga(tr, "exchange") is not None else _ga(tr, "x", "")
                    ),
                    "p": px,
                    "s": sz,
                    "c": conds,
                    "i": int(_ga(tr, "id") if _ga(tr, "id") is not None else _ga(tr, "i", 0) or 0),
                    "z": str(
                        _ga(tr, "tape") if _ga(tr, "tape") is not None else _ga(tr, "z", "") or ""
                    ),
                    "u": str(_ga(tr, "u", "") or ""),
                }
            )
    if not rows:
        return pl.DataFrame(schema=RAW_TRADES_SCHEMA)
    return pl.DataFrame(rows, schema=RAW_TRADES_SCHEMA).sort(["symbol", "t_ns"])


def _load_offline_fixture(
    fixture_path: Path,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, list[Any]]]:
    if fixture_path.is_dir():
        bars_p = fixture_path / "bars.parquet"
        trades_p = fixture_path / "trades.parquet"
        ca_p = fixture_path / "corporate_actions.json"
        bars_df = (
            pl.read_parquet(bars_p).cast(RAW_BARS_SCHEMA)
            if bars_p.is_file()
            else pl.DataFrame(schema=RAW_BARS_SCHEMA)
        )
        trades_df = (
            pl.read_parquet(trades_p).cast(RAW_TRADES_SCHEMA)
            if trades_p.is_file()
            else pl.DataFrame(schema=RAW_TRADES_SCHEMA)
        )
        ca_doc = json.loads(ca_p.read_text(encoding="utf-8")) if ca_p.is_file() else {}
        ca_map = ca_doc if isinstance(ca_doc, Mapping) else {"reverse_splits": list(ca_doc)}
        return bars_df, trades_df, {str(k): list(v or ()) for k, v in ca_map.items()}

    doc = json.loads(fixture_path.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"Offline fixture must be a JSON object or directory: {fixture_path}")
    bars_df = _bars_objs_to_df(doc.get("bars") or {})
    trades_df = _trades_objs_to_df(doc.get("trades") or {})
    raw_ca = doc.get("corporate_actions") or {}
    ca_map = (
        {str(k): list(v or ()) for k, v in raw_ca.items()}
        if isinstance(raw_ca, Mapping)
        else {"reverse_splits": list(raw_ca)}
    )
    return bars_df, trades_df, ca_map


def _write_bars_partitioned(
    bars_df: pl.DataFrame, lake_root: Path, *, enforce_prewall: bool
) -> int:
    if bars_df.height == 0:
        return 0
    if enforce_prewall:
        max_ns = bars_df.select(pl.col("t_ns").max()).item()
        if isinstance(max_ns, int):
            disc.assert_pre_wall_ns(max_ns)
            disc.assert_pre_wall_ns(max_ns + disc.BAR_DURATION_NS)
    with_day = bars_df.with_columns(
        pl.from_epoch(pl.col("t_ns"), time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
        .dt.strftime("%Y-%m-%d")
        .alias("_ny_day")
    )
    files_written = 0
    for day_key, part_df in with_day.partition_by("_ny_day", as_dict=True).items():
        day_str = str(day_key[0] if isinstance(day_key, tuple) else day_key)
        out_dir = lake_root / "alpaca-sip" / "raw" / "bars-1min" / day_str
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "extreme_mover_cohort.parquet"
        part_df.drop("_ny_day").write_parquet(out_file)
        files_written += 1
    return files_written


def _write_trades_partitioned(
    trades_df: pl.DataFrame, lake_root: Path, *, enforce_prewall: bool
) -> int:
    if trades_df.height == 0:
        return 0
    if enforce_prewall:
        max_ns = trades_df.select(pl.col("t_ns").max()).item()
        if isinstance(max_ns, int):
            disc.assert_pre_wall_ns(max_ns)
    with_day = trades_df.with_columns(
        pl.from_epoch(pl.col("t_ns"), time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
        .dt.strftime("%Y-%m-%d")
        .alias("_ny_day")
    )
    files_written = 0
    for key_tuple, part_df in with_day.partition_by(["symbol", "_ny_day"], as_dict=True).items():
        sym_str = str(key_tuple[0]).strip().upper()
        day_str = str(key_tuple[1])
        out_dir = lake_root / "alpaca-sip" / "raw" / "trades" / sym_str
        out_dir.mkdir(parents=True, exist_ok=True)
        part_df.drop("_ny_day").write_parquet(out_dir / f"{day_str}.parquet")
        files_written += 1
    return files_written


def _write_nautilus_prewall_catalog(bars_df: pl.DataFrame, catalog_dir: Path) -> dict[str, int]:
    if bars_df.height == 0:
        return {}
    max_ns = bars_df.select(pl.col("t_ns").max()).item()
    if isinstance(max_ns, int):
        disc.assert_pre_wall_ns(max_ns)
        disc.assert_pre_wall_ns(max_ns + disc.BAR_DURATION_NS)
    catalog_dir.mkdir(parents=True, exist_ok=True)
    catalog = ParquetDataCatalog(str(catalog_dir))
    usd = nm.Currency.from_str("USD")
    instruments: list[nm.Equity] = []
    counts: dict[str, int] = {}
    for sym in sorted(str(s).upper() for s in bars_df["symbol"].unique().to_list()):
        sub = bars_df.filter(pl.col("symbol").str.to_uppercase() == sym).sort("t_ns")
        inst, _bt, bars, _prec = disc.df_to_equity_and_bars(sub, sym, usd, enforce_prewall=True)
        instruments.append(inst)
        catalog.write_bars(bars, skip_disjoint_check=False)
        counts[sym] = len(bars)
    if instruments:
        catalog.write_instruments(instruments)
    return counts


def run_backfill(
    *,
    symbols: Sequence[str] = DEFAULT_COHORT_SYMBOLS,
    all_nms: bool = False,
    start_date: date = DEFAULT_PREWALL_START,
    end_date: date = DEFAULT_PREWALL_END,
    postwall_end_date: date | None = None,
    prewall_root: Path | None = None,
    postwall_root: Path | None = None,
    include_trades: bool = False,
    write_catalog: bool = False,
    catalog_dir: Path | None = None,
    offline_fixture: Path | None = None,
    dry_run: bool = False,
    account: str = "ALPACA_PA1",
    feed: DataFeed = DataFeed.SIP,
    chunk_size: int = 25,
    data_client: Any | None = None,
    corp_actions_client: Any | None = None,
    trading_client: Any | None = None,
    budgeter: sc.AlgoTraderPlusBudgeter | None = None,
) -> dict[str, Any]:
    """Execute 9+ year Algo Trader Plus backfill with strict pre-wall / post-wall segregation."""
    eff_end = disc.assert_pre_wall_date(end_date)
    if start_date > eff_end:
        raise ValueError(f"start_date {start_date} > prewall end_date {eff_end}")
    if postwall_end_date is not None and postwall_end_date <= disc.DISCOVERY_WALL_DATE:
        raise ValueError(
            f"postwall_end_date {postwall_end_date} must be > {disc.DISCOVERY_WALL_ISO}"
        )

    # Absolute from here on: Polars expands "~" when it writes, `Path` does not.
    eff_prewall_root = (prewall_root or disc.DEFAULT_MARKET_DATA_ROOT).expanduser().resolve()
    eff_postwall_root = (
        (postwall_root or eff_prewall_root.parent / "postwall-holdout").expanduser().resolve()
    )
    if eff_postwall_root.is_relative_to(eff_prewall_root):
        raise ValueError("postwall_root must be strictly segregated outside prewall_root")
    eff_catalog_dir = (
        (catalog_dir or eff_prewall_root.parent / "nautilus-catalog-extreme-mover")
        .expanduser()
        .resolve()
    )
    eff_budgeter = budgeter or sc.AlgoTraderPlusBudgeter()

    req_symbols = sorted({str(s).strip().upper() for s in symbols if str(s or "").strip()})

    # Every run needs new folders. In used ones it replaces day files and derived frames, or adds
    # a second price beside the files of another program.
    outputs = {eff_prewall_root: "--prewall-root"}
    if postwall_end_date is not None:
        outputs[eff_postwall_root] = "--postwall-root"
    if write_catalog:
        outputs[eff_catalog_dir] = "--catalog-dir"
    for folder, option in outputs.items():
        if folder.exists():
            raise FileExistsError(f"{folder} already exists; pass a new {option}")

    if dry_run:
        return {
            "schema_version": "tier0.extreme-mover-backfill.v1",
            "dry_run": True,
            "symbols": req_symbols,
            "all_nms": bool(all_nms),
            "start_date": start_date.isoformat(),
            "prewall_end_date": eff_end.isoformat(),
            "postwall_end_date": postwall_end_date.isoformat() if postwall_end_date else None,
            "prewall_root": str(eff_prewall_root),
            "postwall_root": str(eff_postwall_root),
            "include_trades": bool(include_trades),
            "write_catalog": bool(write_catalog),
            "budgeter": eff_budgeter.snapshot(),
        }

    if offline_fixture is not None and not offline_fixture.exists():
        raise FileNotFoundError(offline_fixture)
    # Created before the download, so that a second run cannot start into them. Outer ones first.
    for folder in sorted(outputs):
        folder.mkdir(parents=True)

    if offline_fixture is not None:
        raw_bars_df, raw_trades_df, ca_map = _load_offline_fixture(offline_fixture)
        if req_symbols:
            raw_bars_df = raw_bars_df.filter(pl.col("symbol").is_in(req_symbols))
            raw_trades_df = raw_trades_df.filter(pl.col("symbol").is_in(req_symbols))
    else:
        dc = data_client
        cc = corp_actions_client
        tc = trading_client
        if dc is None or cc is None or (all_nms and tc is None):
            key, sec = sc.resolve_alpaca_env_creds(account)
            if not (key and sec):
                raise RuntimeError(
                    f"Missing Alpaca Paper credentials in env for {account}; "
                    "pass --offline-fixture or --dry-run when offline."
                )
            if dc is None:
                dc = ad.StockHistoricalDataClient(key, sec)
            if cc is None:
                cc = CorporateActionsClient(key, sec)
            if all_nms and tc is None:
                tc = at.TradingClient(key, sec, paper=True)
        eff_budgeter.attach_to_client(dc)
        eff_budgeter.attach_to_client(cc)

        if all_nms and tc is not None:
            assets = tc.get_all_assets(
                GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
            )
            nms_syms = [
                str(_ga(a, "symbol", "") or "").strip().upper()
                for a in (assets or ())
                if bool(_ga(a, "tradable", False))
                and not sc._is_warrant_or_right_symbol(str(_ga(a, "symbol", "") or ""))
            ]
            req_symbols = sorted(set(req_symbols) | {s for s in nms_syms if s})

        query_end_date = postwall_end_date or eff_end
        start_utc = datetime.combine(start_date, time(0, 0), tzinfo=_NY_TZ).astimezone(UTC)
        end_utc = datetime.combine(
            query_end_date + timedelta(days=1), time(0, 0), tzinfo=_NY_TZ
        ).astimezone(UTC)

        ca_map: dict[str, list[Any]] = {}
        bars_map: dict[str, list[Any]] = {}
        trades_map: dict[str, list[Any]] = {}
        step = max(1, int(chunk_size))
        for idx in range(0, len(req_symbols), step):
            batch = req_symbols[idx : idx + step]
            ca_part = sc.fetch_corporate_actions_paginated(
                cc,
                CorporateActionsRequest(
                    symbols=batch,
                    types=[
                        CorporateActionsType.REVERSE_SPLIT,
                        CorporateActionsType.FORWARD_SPLIT,
                    ],
                    start=start_date,
                    end=query_end_date,
                    limit=None,
                ),
                budgeter=eff_budgeter,
            )
            for k, v in ca_part.items():
                ca_map.setdefault(k, []).extend(v)
            bars_part = sc.fetch_stock_bars_paginated(
                dc,
                StockBarsRequest(
                    symbol_or_symbols=batch,
                    timeframe=TimeFrame.Minute,
                    start=start_utc,
                    end=end_utc,
                    feed=feed,
                    adjustment=Adjustment.RAW,
                ),
                budgeter=eff_budgeter,
            )
            for k, v in bars_part.items():
                bars_map.setdefault(k, []).extend(v)
            if include_trades:
                trades_part = sc.fetch_stock_trades_paginated(
                    dc,
                    StockTradesRequest(
                        symbol_or_symbols=batch,
                        start=start_utc,
                        end=end_utc,
                        feed=feed,
                    ),
                    budgeter=eff_budgeter,
                )
                for k, v in trades_part.items():
                    trades_map.setdefault(k, []).extend(v)
        raw_bars_df = _bars_objs_to_df(bars_map)
        raw_trades_df = _trades_objs_to_df(trades_map)

    # Strictly segregate pre-wall (<= DISCOVERY_WALL_UTC_NS) vs post-wall (> DISCOVERY_WALL_UTC_NS).
    pre_bars_raw = raw_bars_df.filter(
        (pl.col("t_ns") + disc.BAR_DURATION_NS) <= disc.DISCOVERY_WALL_UTC_NS
    )
    post_bars_raw = raw_bars_df.filter(pl.col("t_ns") > disc.DISCOVERY_WALL_UTC_NS)
    pre_trades_raw = raw_trades_df.filter(pl.col("t_ns") <= disc.DISCOVERY_WALL_UTC_NS)
    post_trades_raw = raw_trades_df.filter(pl.col("t_ns") > disc.DISCOVERY_WALL_UTC_NS)

    # Apply PIT corporate-action adjustments strictly <= eff_end for pre-wall data.
    pre_bars_adj = apply_pit_corporate_action_adjustments(
        pre_bars_raw, ca_map, as_of_date=eff_end, kind="bars"
    )
    pre_trades_adj = apply_pit_corporate_action_adjustments(
        pre_trades_raw, ca_map, as_of_date=eff_end, kind="trades"
    )

    pre_bar_files = _write_bars_partitioned(pre_bars_adj, eff_prewall_root, enforce_prewall=True)
    pre_trade_files = (
        _write_trades_partitioned(pre_trades_adj, eff_prewall_root, enforce_prewall=True)
        if include_trades or pre_trades_adj.height > 0
        else 0
    )

    mtf_files = 0
    mtf_rows = 0
    mtf_dir = eff_prewall_root / "derived" / "mtf-sync"
    trades_mtf = (
        sc.build_mtf_sync_frame(
            pre_trades_adj,
            intervals=sc.MTF_SYNC_INTERVALS,
            enforce_prewall=True,
            pit_split_adjusted=True,
            source_kind="trades",
        )
        if pre_trades_adj.height > 0
        else sc.build_mtf_sync_frame(pl.DataFrame(schema=RAW_TRADES_SCHEMA))
    )
    bars_mtf = (
        sc.build_mtf_sync_frame(
            pre_bars_adj,
            intervals=sc.MTF_SYNC_INTERVALS,
            enforce_prewall=True,
            pit_split_adjusted=True,
            source_kind="bars",
        )
        if pre_bars_adj.height > 0
        else sc.build_mtf_sync_frame(pl.DataFrame(schema=RAW_BARS_SCHEMA))
    )
    if trades_mtf.height > 0 and bars_mtf.height > 0:
        bars_non_overlap = bars_mtf.join(
            trades_mtf.select(["symbol", "interval", "timestamp_ns"]),
            on=["symbol", "interval", "timestamp_ns"],
            how="anti",
        )
        mtf_frame = pl.concat([trades_mtf, bars_non_overlap], how="vertical").sort(
            ["symbol", "interval", "timestamp_ns"]
        )
    elif trades_mtf.height > 0:
        mtf_frame = trades_mtf
    else:
        mtf_frame = bars_mtf

    if mtf_frame.height > 0:
        mtf_dir.mkdir(parents=True, exist_ok=True)
        for sym_key, part_df in mtf_frame.partition_by("symbol", as_dict=True).items():
            sym_str = str(sym_key[0] if isinstance(sym_key, tuple) else sym_key).upper()
            part_df.write_parquet(mtf_dir / f"{sym_str}.parquet")
            mtf_files += 1
        mtf_rows = mtf_frame.height

    post_bar_files = 0
    post_trade_files = 0
    if postwall_end_date is not None:
        post_bars_adj = apply_pit_corporate_action_adjustments(
            post_bars_raw, ca_map, as_of_date=postwall_end_date, kind="bars"
        )
        post_trades_adj = apply_pit_corporate_action_adjustments(
            post_trades_raw, ca_map, as_of_date=postwall_end_date, kind="trades"
        )
        post_bar_files = _write_bars_partitioned(
            post_bars_adj, eff_postwall_root, enforce_prewall=False
        )
        if include_trades or post_trades_adj.height > 0:
            post_trade_files = _write_trades_partitioned(
                post_trades_adj, eff_postwall_root, enforce_prewall=False
            )

    catalog_counts: dict[str, int] = {}
    if write_catalog and pre_bars_adj.height > 0:
        catalog_counts = _write_nautilus_prewall_catalog(pre_bars_adj, eff_catalog_dir)

    return {
        "schema_version": "tier0.extreme-mover-backfill.v1",
        "dry_run": False,
        "symbols": req_symbols,
        "start_date": start_date.isoformat(),
        "prewall_end_date": eff_end.isoformat(),
        "postwall_end_date": postwall_end_date.isoformat() if postwall_end_date else None,
        "prewall_root": str(eff_prewall_root),
        "postwall_root": str(eff_postwall_root),
        "prewall_bars_rows": pre_bars_adj.height,
        "postwall_bars_rows": post_bars_raw.height if postwall_end_date is not None else 0,
        "prewall_trades_rows": pre_trades_adj.height,
        "postwall_trades_rows": post_trades_raw.height if postwall_end_date is not None else 0,
        "prewall_bar_files": pre_bar_files,
        "prewall_trade_files": pre_trade_files,
        "postwall_bar_files": post_bar_files,
        "postwall_trade_files": post_trade_files,
        "mtf_sync_files": mtf_files,
        "mtf_sync_rows": mtf_rows,
        "catalog_dir": str(eff_catalog_dir) if write_catalog else None,
        "catalog_bars_by_symbol": catalog_counts,
        "budgeter": eff_budgeter.snapshot(),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symbols",
        default=",".join(DEFAULT_COHORT_SYMBOLS),
        help="Comma-separated equity/ETF symbols.",
    )
    parser.add_argument(
        "--all-nms", action="store_true", help="Include all active US NMS equities."
    )
    parser.add_argument(
        "--start", default=DEFAULT_PREWALL_START.isoformat(), help="Start date YYYY-MM-DD."
    )
    parser.add_argument(
        "--end", default=DEFAULT_PREWALL_END.isoformat(), help="Pre-wall end date YYYY-MM-DD."
    )
    parser.add_argument(
        "--postwall-end",
        default=None,
        help="Optional post-wall holdout end date (> 2026-10-15), strictly segregated.",
    )
    parser.add_argument(
        "--prewall-root",
        type=Path,
        default=None,
        help="New folder for this rebuild, e.g. <data>/rebuilds/<UTC time>/prewall-lake.",
    )
    parser.add_argument(
        "--postwall-root", type=Path, default=None, help="Override postwall holdout root."
    )
    parser.add_argument(
        "--include-trades", action="store_true", help="Backfill raw trades for 1s/5s/15s."
    )
    parser.add_argument(
        "--write-catalog", action="store_true", help="Write pre-wall ParquetDataCatalog."
    )
    parser.add_argument(
        "--catalog-dir", type=Path, default=None, help="Override Nautilus catalog path."
    )
    parser.add_argument(
        "--offline-fixture", type=Path, default=None, help="Offline JSON/Parquet fixture."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate plan without network or disk writes."
    )
    parser.add_argument("--account", default="ALPACA_PA1", help="Alpaca paper env account prefix.")
    parser.add_argument("--feed", choices=("sip", "boats"), default="sip", help="Alpaca data feed.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    syms = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()]
    summary = run_backfill(
        symbols=syms,
        all_nms=bool(args.all_nms),
        start_date=disc.parse_iso_date(args.start),
        end_date=disc.parse_iso_date(args.end),
        postwall_end_date=disc.parse_iso_date(args.postwall_end) if args.postwall_end else None,
        prewall_root=args.prewall_root,
        postwall_root=args.postwall_root,
        include_trades=bool(args.include_trades),
        write_catalog=bool(args.write_catalog),
        catalog_dir=args.catalog_dir,
        offline_fixture=args.offline_fixture,
        dry_run=bool(args.dry_run),
        account=str(args.account),
        feed=DataFeed.BOATS if args.feed == "boats" else DataFeed.SIP,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
