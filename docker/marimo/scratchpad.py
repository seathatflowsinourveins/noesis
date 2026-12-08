# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo[sql]==0.26.0", "duckdb==2.0.1", "pyarrow==26.0.1"]
# ///
import marimo  # ty: ignore[import-not-found]

__generated_with = "0.26.0"
app = marimo.App(app_title="Pre-wall & Per-Symbol DuckDB SQL")


@app.cell
def _():
    import os
    import re
    from collections.abc import Mapping
    from pathlib import Path

    import duckdb
    import marimo as mo  # ty: ignore[import-not-found]

    _mem_re = re.compile(
        r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(b|kb|kib|mb|mib|gb|gib)\s*$",
        re.IGNORECASE | re.ASCII,
    )
    _unit_specs = {
        "b": (1, "B"),
        "kb": (1_000, "KB"),
        "kib": (1_024, "KiB"),
        "mb": (1_000_000, "MB"),
        "mib": (1_048_576, "MiB"),
        "gb": (1_000_000_000, "GB"),
        "gib": (1_073_741_824, "GiB"),
    }
    _min_mem_bytes = 64 * 1_000_000
    _max_mem_bytes = 2 * 1_073_741_824

    def _sanitize_memory_limit(raw: str) -> str:
        match = _mem_re.fullmatch(raw)
        if match is None:
            return "512MB"
        num_str = match.group(1)
        amount = float(num_str)
        scale, canonical_unit = _unit_specs[match.group(2).lower()]
        total_bytes = amount * scale
        if total_bytes < _min_mem_bytes or total_bytes > _max_mem_bytes:
            return "512MB"
        return f"{num_str}{canonical_unit}"

    def build_duckdb_config(env: Mapping[str, str] | None = None) -> dict[str, str | int | bool]:
        """Build bounded, read-only-safe DuckDB config from environment."""
        source = os.environ if env is None else env
        raw_threads = source.get("TIER0_DUCKDB_THREADS", "2").strip()
        threads = 2
        if raw_threads.isascii() and raw_threads.isdigit():
            try:
                threads = int(raw_threads)
            except ValueError:
                threads = 2
        threads = max(1, min(threads, 4))
        memory_limit = _sanitize_memory_limit(source.get("TIER0_DUCKDB_MEMORY_LIMIT", ""))
        raw_temp_dir = source.get("DUCKDB_TEMP_DIRECTORY", "").strip()
        temp_dir = Path(raw_temp_dir) if raw_temp_dir else Path.home() / ".cache" / "duckdb-tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        return {
            "enable_external_access": False,
            "threads": threads,
            "memory_limit": memory_limit,
            "temp_directory": str(temp_dir),
        }

    ui_dir = Path(os.environ["TIER0_DATA_ROOT"]) / "manifests/paper_farm_ui"
    candidates = [
        name
        for name in ("persymbol_manifest.duckdb", "sim_prewall_audit.duckdb")
        if (ui_dir / name).is_file()
    ]
    if not candidates:
        candidates = ["sim_prewall_audit.duckdb"]
    catalog_picker = mo.ui.dropdown(
        options=candidates,
        value=candidates[0],
        label="Read-only DuckDB catalog",
    )
    return build_duckdb_config, catalog_picker, duckdb, mo, ui_dir


@app.cell
def _(catalog_picker, mo):
    query = mo.ui.code_editor(value="SHOW TABLES", language="sql", label="DuckDB SQL").form(
        submit_button_label="Run query"
    )
    mo.output.replace(mo.vstack([catalog_picker, query]))
    return (query,)


@app.cell
def _(build_duckdb_config, catalog_picker, duckdb, mo, query, ui_dir):
    mo.stop(query.value is None)
    catalog = ui_dir / str(catalog_picker.value)
    with duckdb.connect(str(catalog), read_only=True, config=build_duckdb_config()) as _conn:
        _conn.execute("SET python_enable_replacements = false")
        _conn.execute("SET lock_configuration = true")
        _statements = _conn.extract_statements(query.value)
        mo.stop(
            len(_statements) != 1 or _statements[0].type != duckdb.StatementType.SELECT,
            "Enter one SELECT or SHOW query.",
        )
        _result = _conn.sql(query.value).to_arrow_table()
    mo.ui.table(_result)
    return


@app.cell
def _(mo):
    live_refresh = mo.ui.refresh(
        options=["60s", "5m"],
        default_interval="60s",
        label="Live 60s movers refresh",
    )
    live_side_filter = mo.ui.dropdown(
        options=["ALL", "LONG", "SHORT"],
        value="ALL",
        label="Side filter",
    )
    live_min_dollar_vol = mo.ui.number(
        start=0,
        step=1_000_000,
        value=0,
        label="Min dollar_vol ($)",
    )
    mo.output.replace(
        mo.vstack(
            [
                mo.plain_text("Live 60s Pure-Stock Per-Symbol DuckDB SQL Panel"),
                mo.hstack([live_refresh, live_side_filter, live_min_dollar_vol]),
            ]
        )
    )
    return live_min_dollar_vol, live_refresh, live_side_filter


@app.cell
def _(build_duckdb_config, duckdb):
    import json as _json
    import math as _math
    import os as _os
    import re as _re
    from collections.abc import Mapping as _Mapping
    from datetime import UTC as _UTC
    from datetime import date as _date
    from datetime import datetime as _datetime
    from pathlib import Path as _Path
    from typing import Any as _Any

    import pyarrow as _pa
    import pyarrow.parquet as _pq

    _PREWALL_CUTOFF_MAX_DATE = _date(2026, 10, 15)
    _PREWALL_CUTOFF_MAX_ISO = "2026-10-15"
    _DEFAULT_MOVERS_MAX_AGE_SECONDS = 300.0
    _DEFAULT_PLAYBACK_MAX_AGE_SECONDS = 7.0 * 86_400.0
    _ISO_DATE_RE = _re.compile(r"^\d{4}-\d{2}-\d{2}$")
    _REQUIRED_MOVER_BUCKET_KEYS: tuple[str, ...] = (
        "full_market_top_movers",
        "early_stage_ignition_movers",
        "first_hint_unusual_volume_movers",
        "entries",
    )

    _ETF_EXCLUDED_SICS: frozenset[str] = frozenset({"6722", "6726", "6221"})
    _MACRO_BENCHMARK_SYMBOLS: tuple[str, ...] = ("SPY", "QQQ", "SOXX", "RSP", "VIXY")
    _ETF_DENYLIST_SYMBOLS: frozenset[str] = frozenset(
        {
            # Broad market & index ETFs
            "SPY",
            "QQQ",
            "QQQM",
            "IWM",
            "DIA",
            "RSP",
            "MDY",
            "VTI",
            "VOO",
            "IVV",
            "VT",
            "VEA",
            "VWO",
            "EEM",
            "EFA",
            "SCHD",
            "SCHX",
            "SCHG",
            "VUG",
            "VTV",
            "VIG",
            "OEF",
            "IWB",
            "IWF",
            "IWD",
            "IJH",
            "IJR",
            "VB",
            "VO",
            "VV",
            # Sector & thematic ETFs
            "SOXX",
            "SMH",
            "XLK",
            "XLF",
            "XLE",
            "XLV",
            "XLI",
            "XLP",
            "XLY",
            "XLU",
            "XLB",
            "XLRE",
            "XLC",
            "XBI",
            "XHB",
            "XRT",
            "XOP",
            "XME",
            "KRE",
            "KBE",
            "IBB",
            "IGV",
            "HACK",
            "CIBR",
            "BOTZ",
            "AIQ",
            "CLOU",
            "SKYY",
            "TAN",
            "ICLN",
            "JETS",
            "ITA",
            "PPA",
            "XAR",
            "VNQ",
            "IYR",
            "AMLP",
            "ARKK",
            "ARKW",
            "ARKG",
            "ARKF",
            "ARKQ",
            "ARKX",
            "KWEB",
            "FXI",
            "MCHI",
            "ASHR",
            "EWJ",
            "EWZ",
            "EWY",
            "EWT",
            "INDA",
            # Leveraged & inverse index/sector ETFs
            "TQQQ",
            "SQQQ",
            "SOXL",
            "SOXS",
            "UPRO",
            "SPXU",
            "SPXS",
            "SPXL",
            "UDOW",
            "SDOW",
            "TNA",
            "TZA",
            "TECL",
            "TECS",
            "LABU",
            "LABD",
            "FAS",
            "FAZ",
            "FNGU",
            "FNGD",
            "BULZ",
            "BERZ",
            "QLD",
            "QID",
            "SSO",
            "SDS",
            "SH",
            "PSQ",
            "DOG",
            "RWM",
            "YANG",
            "YINN",
            "CURE",
            "DPST",
            "DRN",
            "DRV",
            "ERX",
            "ERY",
            "GUSH",
            "DRIP",
            "NAIL",
            "HIBL",
            "HIBS",
            "WEBL",
            "WEBS",
            "WANT",
            "RETL",
            "MIDU",
            "SRTY",
            "URTY",
            "USD",
            # Volatility ETPs
            "VIXY",
            "VXX",
            "UVXY",
            "SVXY",
            "UVIX",
            "SVIX",
            "VIXM",
            # Bond & fixed-income ETFs
            "TLT",
            "TMF",
            "TMV",
            "TBT",
            "TLH",
            "IEF",
            "IEI",
            "SHY",
            "AGG",
            "BND",
            "HYG",
            "JNK",
            "LQD",
            "SGOV",
            "BIL",
            "SHV",
            "TIP",
            "MUB",
            "EMB",
            "USHY",
            "VCIT",
            "VCSH",
            "JPST",
            "MINT",
            # Commodity & metals ETFs/trusts
            "GLD",
            "IAU",
            "SLV",
            "GDX",
            "GDXJ",
            "NUGT",
            "DUST",
            "JNUG",
            "JDST",
            "USO",
            "UCO",
            "SCO",
            "UNG",
            "BOIL",
            "KOLD",
            "DBC",
            "PDBC",
            "DBA",
            "WEAT",
            "CORN",
            "COPX",
            "URA",
            "URNM",
            "PPLT",
            "PALL",
            # Crypto ETFs/ETPs/trusts
            "IBIT",
            "FBTC",
            "GBTC",
            "BITB",
            "ARKB",
            "HODL",
            "BTCO",
            "EZBC",
            "BRRR",
            "BTCW",
            "BITO",
            "BITI",
            "BITX",
            "BITU",
            "SBIT",
            "ETHA",
            "ETHE",
            "FETH",
            "ETHW",
            "ETHV",
            "ETHU",
            "SETH",
            "SOLT",
            "SOLZ",
            # Single-stock leveraged/inverse/income ETFs
            "NVDL",
            "NVDS",
            "NVD",
            "NVDX",
            "NVDY",
            "NVDD",
            "NVDU",
            "TSLL",
            "TSLQ",
            "TSLT",
            "TSLZ",
            "TSLY",
            "TSDD",
            "MSTU",
            "MSTZ",
            "MSTX",
            "MSTY",
            "MSTP",
            "CONL",
            "CONY",
            "AMDL",
            "AMDD",
            "AMDY",
            "AAPU",
            "AAPD",
            "AAPY",
            "MSFU",
            "MSFD",
            "MSFO",
            "GGLL",
            "GGLS",
            "GOOY",
            "AMZU",
            "AMZD",
            "AMZY",
            "METU",
            "METD",
            "FBY",
            "PLTU",
            "PLTD",
            "PLTY",
            "SMCX",
            "SMCL",
            "SMCZ",
            "MUU",
            "MUD",
            "AVGU",
            "AVGD",
            "COINY",
            "PYPY",
            "ULTY",
            "YMAX",
            "YMAG",
            "JEPI",
            "JEPQ",
            "QYLD",
            "XYLD",
            "RYLD",
            "DIVO",
        }
    )
    _ETF_NAME_RE = _re.compile(
        r"(?:\b(?:etfs?|etps?|etns?|etvs?|exchange[- ]traded(?:\s+notes?)?|ishares|proshares|"
        r"direxion|spdr|vanguard|graniteshares|defiance|yieldmax|grayscale|vaneck|t-rex|"
        r"microsectors|etracs|ipath|x-links|"
        r"ultrashort|leveraged|inverse|daily\s+(?:bull|bear|target|long|short)|"
        r"unit\s+investment\s+trust|closed[- ]end\s+fund|commodity\s+pool|"
        r"index\s+tracking\s+fund|option\s+income\s+strategy)\b"
        r"|(?:^|[\s(])-?[23]x\b"
        r"|\b(?:invesco|wisdomtree|sprott)\b[^,\n]*\b(?:etfs?|etps?|etns?|fund|trust|shares|index|"
        r"physical|commodity|currency|hedged|bulletshares|qqq|db)\b"
        r"|\b(?:etfs?|index|bitcoin|ether(?:eum)?|crypto|gold|silver|platinum|palladium|physical|"
        r"commodity|oil|natural\s+gas|currency|volatility|vix|treasury|bond|grantor)\s+trust\b"
        r"|\b(?:etfs?|index|bull|bear|daily|2x|3x|commodity|oil|gas|corn|wheat|soybean|gold|silver|"
        r"bond|treasury|income|tracking|closed[- ]end|exchange[- ]traded|mutual|money\s+market|"
        r"crypto|bitcoin|ether(?:eum)?|hedged|dividend|sector|volatility|vix)\s+fund\b)",
        _re.IGNORECASE,
    )
    _ETF_ASSET_TYPE_RE = _re.compile(
        r"\b(?:etfs?|etps?|etns?|etvs?|fund|trust|index|crypto|commodity|closed[- ]end)\b",
        _re.IGNORECASE,
    )
    _REIT_ASSET_TYPE_RE = _re.compile(
        r"\b(?:reit|real\s+estate\s+investment\s+trust)\b",
        _re.IGNORECASE,
    )
    _POSITIVE_STOCK_ASSET_TYPES: frozenset[str] = frozenset(
        {
            "CS",
            "COMMON_STOCK",
            "COMMON STOCK",
            "ORDINARY_SHARE",
            "ORDINARY SHARE",
            "ADR",
            "ADS",
            "ADRC",
        }
    )
    _SEC_NON_OPERATING_ENTITY_TYPES: frozenset[str] = frozenset(
        {
            "investment",
            "investment company",
            "fund",
            "trust",
            "etf",
            "etp",
            "etn",
            "etv",
            "commodity",
        }
    )
    _SEC_OTHER_EXCLUDED_SICS: frozenset[str] = frozenset({"6722", "6726", "6221", "6770"})
    _BANK_ETN_ISSUER_PRIMARY_TICKERS: tuple[tuple[str, frozenset[str]], ...] = (
        ("BANK OF MONTREAL", frozenset({"BMO"})),
        ("JPMORGAN CHASE", frozenset({"JPM"})),
        ("DEUTSCHE BANK", frozenset({"DB"})),
        ("UBS AG", frozenset()),
        ("BARCLAYS BANK", frozenset()),
        ("CREDIT SUISSE", frozenset()),
    )
    _UNVERIFIED_REASON_LABELS: dict[str, str] = {
        "sec_absent": "SEC-absent",
        "sec_unavailable": "SEC degraded",
        "sec_present_other": "SEC-present foreign/other",
        "sec_multi_ticker": "SEC multi-ticker non-primary",
    }
    _CRYPTO_PAIR_RE = _re.compile(
        r"^(?:BTC|ETH|SOL|DOGE|XRP|ADA|AVAX|DOT|LINK|LTC|SHIB|BNB|MATIC|UNI|ATOM|NEAR|SUI|PEPE)"
        r"(?:[-/]?USD[TC]?|[-/]?PERP)?$",
        _re.IGNORECASE,
    )

    _MOVERS_SCHEMA = _pa.schema(
        [
            ("symbol", _pa.string()),
            ("side", _pa.string()),
            ("stage", _pa.string()),
            ("tod_rvol", _pa.float64()),
            ("intraday_from_open_pct", _pa.float64()),
            ("dollar_vol", _pa.float64()),
            ("spread_bps", _pa.float64()),
            ("vwap_dist_pct", _pa.float64()),
            ("early_ignition_detected", _pa.bool_()),
            ("hidden_volume_ratio", _pa.float64()),
            ("vol_buildup_ratio", _pa.float64()),
            ("darkpool_trf_ratio", _pa.float64()),
            ("mtf_sync_state", _pa.string()),
            ("mtf_alignment_score", _pa.float64()),
            ("source_buckets", _pa.string()),
        ]
    )

    _E2E_ROWS_SCHEMA = _pa.schema(
        [
            ("symbol", _pa.string()),
            ("strategy_id", _pa.string()),
            ("arm_id", _pa.string()),
            ("prewall_only", _pa.bool_()),
            ("postwall_observational", _pa.bool_()),
            ("leg", _pa.string()),
            ("trades_count", _pa.int64()),
            ("win_rate", _pa.float64()),
            ("profit_factor", _pa.float64()),
            ("payoff_ratio", _pa.float64()),
            ("expectancy_usd", _pa.float64()),
            ("exit_nn_trail", _pa.int64()),
            ("exit_kernel_stop", _pa.int64()),
            ("exit_flip_flatten", _pa.int64()),
            ("exit_eod_flatten", _pa.int64()),
            ("tearsheet_html_url", _pa.string()),
            ("mlflow_run_url", _pa.string()),
        ]
    )

    _PLAYBACK_SCHEMA = _pa.schema(
        [
            ("symbol", _pa.string()),
            ("history_tier", _pa.string()),
            ("symbol_quality_score", _pa.float64()),
            ("opportunity_confidence", _pa.float64()),
            ("early_extreme_volume_events", _pa.int64()),
            ("early_extreme_volume_win_1r", _pa.float64()),
            ("ignition_stop_survival_rate", _pa.float64()),
            ("climax_reverse_win_1r", _pa.float64()),
            ("scarcity_penalized", _pa.bool_()),
            ("recommended_auto_leverage_tier", _pa.string()),
        ]
    )

    _LIVE_JOIN_SQL = """
    WITH filtered_movers AS (
        SELECT
            symbol,
            side,
            stage,
            tod_rvol,
            intraday_from_open_pct,
            dollar_vol,
            spread_bps,
            vwap_dist_pct,
            early_ignition_detected,
            hidden_volume_ratio,
            vol_buildup_ratio,
            darkpool_trf_ratio,
            mtf_sync_state,
            mtf_alignment_score,
            source_buckets,
            CASE
                WHEN side = 'SHORT' THEN 'SHORT'
                ELSE 'LONG'
            END AS matched_leg,
            CASE
                WHEN side = 'SHORT' THEN 'LONG'
                ELSE 'SHORT'
            END AS opposite_leg
        FROM live_movers
        WHERE (? = 'ALL' OR side = ?)
          AND COALESCE(dollar_vol, 0.0) >= ?
    ),
    e2e_prewall AS (
        SELECT
            UPPER(TRIM(symbol)) AS symbol,
            UPPER(TRIM(leg)) AS leg,
            COALESCE(NULLIF(TRIM(strategy_id), ''), '') AS strategy_id,
            COALESCE(NULLIF(TRIM(arm_id), ''), '') AS arm_id,
            COALESCE(trades_count, 0) AS trades_count,
            win_rate,
            profit_factor,
            payoff_ratio,
            expectancy_usd,
            COALESCE(exit_nn_trail, 0) AS exit_nn_trail,
            COALESCE(exit_kernel_stop, 0) AS exit_kernel_stop,
            COALESCE(exit_flip_flatten, 0) AS exit_flip_flatten,
            COALESCE(exit_eod_flatten, 0) AS exit_eod_flatten,
            NULLIF(TRIM(COALESCE(tearsheet_html_url, '')), '') AS tearsheet_html_url,
            NULLIF(TRIM(COALESCE(mlflow_run_url, '')), '') AS mlflow_run_url
        FROM e2e_rows
        WHERE prewall_only = TRUE
          AND COALESCE(postwall_observational, FALSE) = FALSE
          AND UPPER(TRIM(leg)) IN ('LONG', 'SHORT')
    ),
    e2e_by_arm AS (
        SELECT
            symbol,
            leg,
            strategy_id,
            arm_id,
            CAST(SUM(trades_count) AS BIGINT) AS trades_count,
            CASE
                WHEN SUM(CASE WHEN win_rate IS NOT NULL THEN trades_count ELSE 0 END) > 0
                THEN ROUND(
                    SUM(CASE WHEN win_rate IS NOT NULL THEN win_rate * trades_count ELSE 0.0 END)
                    / SUM(CASE WHEN win_rate IS NOT NULL THEN trades_count ELSE 0 END),
                    4
                )
                ELSE ROUND(AVG(win_rate), 4)
            END AS win_rate,
            CASE
                WHEN SUM(CASE WHEN profit_factor IS NOT NULL THEN trades_count ELSE 0 END) > 0
                THEN ROUND(
                    SUM(
                        CASE
                            WHEN profit_factor IS NOT NULL THEN profit_factor * trades_count
                            ELSE 0.0
                        END
                    )
                    / SUM(CASE WHEN profit_factor IS NOT NULL THEN trades_count ELSE 0 END),
                    4
                )
                ELSE ROUND(AVG(profit_factor), 4)
            END AS profit_factor,
            CASE
                WHEN SUM(CASE WHEN payoff_ratio IS NOT NULL THEN trades_count ELSE 0 END) > 0
                THEN ROUND(
                    SUM(
                        CASE
                            WHEN payoff_ratio IS NOT NULL THEN payoff_ratio * trades_count
                            ELSE 0.0
                        END
                    )
                    / SUM(CASE WHEN payoff_ratio IS NOT NULL THEN trades_count ELSE 0 END),
                    4
                )
                ELSE ROUND(AVG(payoff_ratio), 4)
            END AS payoff_ratio,
            CASE
                WHEN SUM(CASE WHEN expectancy_usd IS NOT NULL THEN trades_count ELSE 0 END) > 0
                THEN ROUND(
                    SUM(
                        CASE
                            WHEN expectancy_usd IS NOT NULL THEN expectancy_usd * trades_count
                            ELSE 0.0
                        END
                    )
                    / SUM(CASE WHEN expectancy_usd IS NOT NULL THEN trades_count ELSE 0 END),
                    4
                )
                ELSE ROUND(AVG(expectancy_usd), 4)
            END AS expectancy_usd,
            CAST(SUM(exit_nn_trail) AS BIGINT) AS exit_nn_trail,
            CAST(SUM(exit_kernel_stop) AS BIGINT) AS exit_kernel_stop,
            CAST(SUM(exit_flip_flatten) AS BIGINT) AS exit_flip_flatten,
            CAST(SUM(exit_eod_flatten) AS BIGINT) AS exit_eod_flatten,
            MAX(tearsheet_html_url) AS tearsheet_html_url,
            MAX(mlflow_run_url) AS mlflow_run_url
        FROM e2e_prewall
        GROUP BY symbol, leg, strategy_id, arm_id
    ),
    e2e_ranked AS (
        SELECT
            symbol,
            leg,
            strategy_id,
            arm_id,
            trades_count,
            win_rate,
            profit_factor,
            payoff_ratio,
            expectancy_usd,
            exit_nn_trail,
            exit_kernel_stop,
            exit_flip_flatten,
            exit_eod_flatten,
            tearsheet_html_url,
            mlflow_run_url,
            ROW_NUMBER() OVER (
                PARTITION BY symbol, leg
                ORDER BY
                    CASE
                        WHEN arm_id IN (
                            'B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL',
                            'B1_AS_TRADED_REPLAYABLE|POP_PAPERLIKE|FIXED|CENTRAL|ETB_ALL'
                        ) THEN 1
                        WHEN arm_id IN (
                            'B2_PL_FIXED_OHLC_CENTRAL_ETB_ALL',
                            'B2_LEAK_FREE_VARIANT|POP_PAPERLIKE|FIXED|CENTRAL|ETB_ALL'
                        ) THEN 2
                        WHEN arm_id IN (
                            'B1_FULL_FIXED_OHLC_LOW_ETB_ALL',
                            'B1_AS_TRADED_REPLAYABLE|POP_FULL|FIXED|LOW|ETB_ALL'
                        ) THEN 3
                        WHEN arm_id <> '' THEN 4
                        ELSE 5
                    END ASC,
                    trades_count DESC,
                    strategy_id ASC,
                    arm_id ASC
            ) AS arm_rank
        FROM e2e_by_arm
    ),
    e2e_agg AS (
        SELECT
            symbol,
            leg,
            NULLIF(strategy_id, '') AS strategy_id,
            NULLIF(arm_id, '') AS arm_id,
            trades_count,
            win_rate,
            profit_factor,
            payoff_ratio,
            expectancy_usd,
            exit_nn_trail,
            exit_kernel_stop,
            exit_flip_flatten,
            exit_eod_flatten,
            tearsheet_html_url,
            mlflow_run_url
        FROM e2e_ranked
        WHERE arm_rank = 1
    )
    SELECT
        m.symbol,
        m.side,
        m.stage,
        m.tod_rvol,
        m.intraday_from_open_pct,
        m.dollar_vol,
        m.spread_bps,
        m.vwap_dist_pct,
        m.early_ignition_detected,
        m.hidden_volume_ratio,
        m.vol_buildup_ratio,
        m.darkpool_trf_ratio,
        m.mtf_sync_state,
        m.mtf_alignment_score,
        m.source_buckets,
        m.matched_leg,
        e_match.arm_id AS matched_arm_id,
        e_match.trades_count AS matched_trades_count,
        e_match.win_rate AS matched_win_rate,
        e_match.profit_factor AS matched_profit_factor,
        e_match.payoff_ratio AS matched_payoff_ratio,
        e_match.expectancy_usd AS matched_expectancy_usd,
        e_match.exit_nn_trail AS matched_exit_nn_trail,
        e_match.exit_kernel_stop AS matched_exit_kernel_stop,
        e_match.exit_flip_flatten AS matched_exit_flip_flatten,
        e_match.exit_eod_flatten AS matched_exit_eod_flatten,
        e_match.tearsheet_html_url AS matched_tearsheet_html_url,
        e_match.mlflow_run_url AS matched_mlflow_run_url,
        m.opposite_leg,
        e_opp.arm_id AS opposite_arm_id,
        e_opp.trades_count AS opposite_trades_count,
        e_opp.win_rate AS opposite_win_rate,
        e_opp.profit_factor AS opposite_profit_factor,
        e_opp.payoff_ratio AS opposite_payoff_ratio,
        e_opp.expectancy_usd AS opposite_expectancy_usd,
        e_opp.exit_nn_trail AS opposite_exit_nn_trail,
        e_opp.exit_kernel_stop AS opposite_exit_kernel_stop,
        e_opp.exit_flip_flatten AS opposite_exit_flip_flatten,
        e_opp.exit_eod_flatten AS opposite_exit_eod_flatten,
        e_opp.tearsheet_html_url AS opposite_tearsheet_html_url,
        e_opp.mlflow_run_url AS opposite_mlflow_run_url,
        p.history_tier,
        p.symbol_quality_score,
        p.opportunity_confidence,
        p.early_extreme_volume_events,
        p.early_extreme_volume_win_1r,
        p.ignition_stop_survival_rate,
        p.climax_reverse_win_1r,
        p.scarcity_penalized,
        p.recommended_auto_leverage_tier
    FROM filtered_movers AS m
    LEFT JOIN e2e_agg AS e_match
        ON m.symbol = e_match.symbol AND e_match.leg = m.matched_leg
    LEFT JOIN e2e_agg AS e_opp
        ON m.symbol = e_opp.symbol AND e_opp.leg = m.opposite_leg
    LEFT JOIN playback_profiles AS p
        ON m.symbol = p.symbol
    ORDER BY
        COALESCE(m.early_ignition_detected, FALSE) DESC,
        COALESCE(m.tod_rvol, -1.0) DESC,
        COALESCE(m.dollar_vol, 0.0) DESC,
        m.symbol ASC
    """

    def _safe_float(val: _Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            out = float(val)
        except (TypeError, ValueError):
            return None
        return out if _math.isfinite(out) else None

    def _safe_int(val: _Any) -> int | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        if not _math.isfinite(fval):
            return None
        return int(fval)

    def _safe_str(val: _Any) -> str | None:
        if val is None:
            return None
        text = str(val).strip()
        return text if text else None

    def _safe_bool(val: _Any) -> bool | None:
        if val is None:
            return None
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            low = val.strip().lower()
            if low in {"true", "1", "yes", "y"}:
                return True
            if low in {"false", "0", "no", "n"}:
                return False
        return None

    def _normalize_side(raw: _Any, fallback_move: float | None = None) -> str:
        text = str(raw or "").strip().upper()
        if text in {"LONG", "BUY", "BULL", "UP"}:
            return "LONG"
        if text in {"SHORT", "SELL", "BEAR", "DOWN"}:
            return "SHORT"
        if fallback_move is not None:
            return "SHORT" if fallback_move < 0.0 else "LONG"
        return ""

    def _parse_exit_cause_dist(raw: _Any) -> tuple[int, int, int, int]:
        if not raw:
            return (0, 0, 0, 0)
        parsed: _Any = raw
        if isinstance(raw, str):
            stripped = raw.strip()
            if not stripped:
                return (0, 0, 0, 0)
            try:
                parsed = _json.loads(stripped)
            except ValueError:
                return (0, 0, 0, 0)
        if not isinstance(parsed, _Mapping):
            return (0, 0, 0, 0)
        norm = {str(k).strip().upper(): v for k, v in parsed.items()}
        return (
            max(0, _safe_int(norm.get("NN_TRAIL")) or 0),
            max(0, _safe_int(norm.get("KERNEL_STOP")) or 0),
            max(0, _safe_int(norm.get("FLIP_FLATTEN")) or 0),
            max(0, _safe_int(norm.get("EOD_FLATTEN")) or 0),
        )

    def _resolve_data_root(env: _Mapping[str, str] | None = None) -> _Path:
        source = _os.environ if env is None else env
        raw = source.get("TIER0_DATA_ROOT", "").strip()
        return _Path(raw) if raw else _Path.home() / "sota-data"

    def _read_json_safe(path: _Path, label: str) -> tuple[dict[str, _Any] | None, str | None]:
        if not path.is_file():
            return None, f"{label} missing at {path}"
        try:
            raw_text = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            return None, f"{label} unreadable ({exc})"
        if not raw_text:
            return None, f"{label} is empty (possible mid-rotation snapshot)"
        try:
            parsed = _json.loads(raw_text)
        except ValueError as exc:
            return None, f"{label} invalid JSON ({exc}; possible mid-rotation snapshot)"
        if not isinstance(parsed, dict):
            return None, f"{label} root must be a JSON object"
        return parsed, None

    def _parse_utc_timestamp(raw: _Any) -> _datetime | None:
        if not isinstance(raw, str):
            return None
        text = raw.strip()
        if not text or ("T" not in text and "t" not in text and " " not in text):
            return None
        norm = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed = _datetime.fromisoformat(norm)
        except ValueError:
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(_UTC)

    def _validate_generated_at_utc(
        raw: _Any,
        label: str,
        *,
        now_utc: _datetime,
        max_age_seconds: float,
        min_generated_at_utc: str | _datetime | None = None,
    ) -> tuple[_datetime | None, str | None]:
        ts_str = _safe_str(raw) if isinstance(raw, str) else None
        if not ts_str:
            return None, f"{label} missing/blank generated_at_utc"
        parsed = _parse_utc_timestamp(ts_str)
        if parsed is None:
            return None, f"{label} unparseable generated_at_utc ({ts_str!r})"
        if not _math.isfinite(max_age_seconds) or max_age_seconds < 0.0:
            return None, f"{label} invalid max_age_seconds budget ({max_age_seconds!r})"
        age_seconds = (now_utc - parsed).total_seconds()
        if age_seconds < 0.0:
            return (
                None,
                f"{label} future-dated generated_at_utc ({ts_str}, age={age_seconds:.1f}s < 0)",
            )
        if age_seconds > max_age_seconds:
            return (
                None,
                f"{label} stale generated_at_utc "
                f"({ts_str}, age={age_seconds:.1f}s > {max_age_seconds:.0f}s)",
            )
        if min_generated_at_utc is not None:
            prev_dt = (
                min_generated_at_utc.astimezone(_UTC)
                if isinstance(min_generated_at_utc, _datetime)
                and min_generated_at_utc.tzinfo is not None
                else (
                    min_generated_at_utc.replace(tzinfo=_UTC)
                    if isinstance(min_generated_at_utc, _datetime)
                    else _parse_utc_timestamp(min_generated_at_utc)
                )
            )
            if prev_dt is not None and parsed < prev_dt:
                return (
                    None,
                    f"{label} non-monotonic generated_at_utc "
                    f"({ts_str} < previous {prev_dt.isoformat()})",
                )
        return parsed, None

    def _validate_prewall_cutoff_iso(raw: _Any, label: str) -> str | None:
        cutoff_str = _safe_str(raw) if isinstance(raw, str) else None
        if not cutoff_str:
            return f"{label} missing/blank prewall_cutoff_iso"
        if _ISO_DATE_RE.fullmatch(cutoff_str):
            try:
                cutoff_date = _date.fromisoformat(cutoff_str)
            except ValueError:
                return f"{label} invalid prewall_cutoff_iso date ({cutoff_str!r})"
        else:
            parsed_dt = _parse_utc_timestamp(cutoff_str)
            if parsed_dt is None:
                return f"{label} invalid prewall_cutoff_iso ({cutoff_str!r})"
            cutoff_date = parsed_dt.date()
        if cutoff_date > _PREWALL_CUTOFF_MAX_DATE:
            return (
                f"{label} prewall_cutoff_iso ({cutoff_str}) "
                f"exceeds pre-wall boundary {_PREWALL_CUTOFF_MAX_ISO}"
            )
        return None

    def _find_quarantined_marker(obj: _Any, path: str = "$") -> str | None:
        if isinstance(obj, str):
            if "QUARANTINED" in obj.upper():
                return f"{path}={obj!r}"
            return None
        if isinstance(obj, _Mapping):
            for raw_key, val in obj.items():
                key_str = str(raw_key)
                key_norm = key_str.strip().upper()
                if (
                    key_norm.startswith("QUARANTINED")
                    or key_norm in {"QUARANTINED", "IS_QUARANTINED"}
                ) and val not in (False, None, 0, "", [], {}):
                    return f"{path}.{key_str}={val!r}"
                found = _find_quarantined_marker(val, f"{path}.{key_str}")
                if found is not None:
                    return found
            return None
        if isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                found = _find_quarantined_marker(item, f"{path}[{idx}]")
                if found is not None:
                    return found
        return None

    def _parse_sec_entry(entry: tuple[str, ...]) -> tuple[str, str, str, str]:
        sic_code = str(entry[0] or "").strip() if len(entry) > 0 else ""
        if sic_code.endswith(".0"):
            sic_code = sic_code[:-2]
        if sic_code.isdigit() and len(sic_code) < 4:
            sic_code = sic_code.zfill(4)
        sec_name = str(entry[1] or "").strip() if len(entry) > 1 else ""
        entity_type = str(entry[2] or "").strip().lower() if len(entry) > 2 else ""
        cik_code = str(entry[3] or "").strip() if len(entry) > 3 else ""
        if cik_code.endswith(".0"):
            cik_code = cik_code[:-2]
        if cik_code.isdigit():
            cik_code = str(int(cik_code))
        return sic_code, sec_name, entity_type, cik_code

    def _build_sec_issuer_groups(
        sec_index: _Mapping[str, tuple[str, ...]],
    ) -> dict[str, tuple[str, ...]]:
        groups_by_key: dict[tuple[str, ...], list[str]] = {}
        key_by_sym: dict[str, tuple[str, ...]] = {}
        for raw_sym, entry in sec_index.items():
            sym_u = str(raw_sym or "").strip().upper()
            if not sym_u:
                continue
            sic_code, sec_name, _etype, cik_code = _parse_sec_entry(entry)
            if cik_code:
                issuer_key: tuple[str, ...] = ("cik", cik_code)
            elif sec_name:
                issuer_key = ("name_sic", _re.sub(r"\s+", " ", sec_name.upper()).strip(), sic_code)
            else:
                issuer_key = ("sym", sym_u)
            syms = groups_by_key.setdefault(issuer_key, [])
            if sym_u not in syms:
                syms.append(sym_u)
            key_by_sym[sym_u] = issuer_key
        frozen_groups = {k: tuple(v) for k, v in groups_by_key.items()}
        return {sym_u: frozen_groups[k] for sym_u, k in key_by_sym.items()}

    def _ticker_matches_issuer_name(symbol: str, issuer_name: str) -> bool:
        clean_sym = _re.sub(r"[^A-Z]", "", symbol.upper())
        clean_name = _re.sub(r"[^A-Z]", "", issuer_name.upper())
        if not clean_sym or not clean_name:
            return False
        it = iter(clean_name)
        return all(ch in it for ch in clean_sym)

    def _is_dual_class_sibling(symbol: str, primary_sym: str) -> bool:
        if not symbol or not primary_sym or "-" in symbol or "." in symbol or len(symbol) > 5:
            return False
        if (
            len(primary_sym) >= 3
            and symbol.startswith(primary_sym)
            and len(symbol) == len(primary_sym) + 1
            and symbol[-1] in {"A", "B", "K", "L"}
        ):
            return True
        return (
            len(symbol) >= 3
            and primary_sym.startswith(symbol)
            and len(primary_sym) == len(symbol) + 1
            and primary_sym[-1] in {"A", "B", "K", "L"}
        )

    def _load_security_type_index(
        data_root: _Path,
    ) -> dict[str, tuple[bool | None, str, str]]:
        """Load optional local Nasdaq Trader / broker security-type directory when present."""
        index: dict[str, tuple[bool | None, str, str]] = {}
        candidate_dirs = (
            data_root / "prewall-lake" / "public-tables",
            data_root / "manifests",
        )
        for base_dir in candidate_dirs:
            if not base_dir.is_dir():
                continue
            for pq_name in ("security_types.parquet", "nasdaq_trader_symbols.parquet"):
                pq_path = base_dir / pq_name
                if not pq_path.is_file():
                    continue
                try:
                    tbl = _pq.read_table(pq_path)
                except Exception:  # noqa: BLE001, S112
                    continue
                cols_ci = {c.lower(): c for c in tbl.column_names}
                sym_col = (
                    cols_ci.get("symbol") or cols_ci.get("act_symbol") or cols_ci.get("ticker")
                )
                if not sym_col:
                    continue
                pycols = tbl.to_pydict()
                syms = pycols.get(sym_col) or []
                etf_col = cols_ci.get("is_etf") or cols_ci.get("etf") or cols_ci.get("etf_flag")
                at_col = (
                    cols_ci.get("asset_type")
                    or cols_ci.get("security_type")
                    or cols_ci.get("instrument_type")
                )
                name_col = (
                    cols_ci.get("security_name") or cols_ci.get("name") or cols_ci.get("title")
                )
                etfs = pycols.get(etf_col) if etf_col else [None] * len(syms)
                ats = pycols.get(at_col) if at_col else [None] * len(syms)
                names_col = pycols.get(name_col) if name_col else [None] * len(syms)
                for idx, raw_sym in enumerate(syms):
                    sym = _safe_str(raw_sym)
                    if not sym:
                        continue
                    is_etf_val = _safe_bool(etfs[idx]) if etfs and idx < len(etfs) else None
                    at_val = (
                        str(ats[idx] or "").strip()
                        if ats and idx < len(ats) and ats[idx] is not None
                        else ""
                    )
                    nm_val = (
                        str(names_col[idx] or "").strip()
                        if names_col and idx < len(names_col) and names_col[idx] is not None
                        else ""
                    )
                    index[sym.upper()] = (is_etf_val, at_val, nm_val)

            for txt_name in ("nasdaqlisted.txt", "otherlisted.txt"):
                txt_path = base_dir / txt_name
                if not txt_path.is_file():
                    continue
                try:
                    lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    continue
                if not lines:
                    continue
                header = [h.strip().lower() for h in lines[0].split("|")]
                sym_idx = next(
                    (i for i, h in enumerate(header) if h in {"symbol", "act symbol"}),
                    None,
                )
                name_idx = next((i for i, h in enumerate(header) if h == "security name"), None)
                etf_idx = next((i for i, h in enumerate(header) if h == "etf"), None)
                if sym_idx is None:
                    continue
                for line in lines[1:]:
                    if not line or line.startswith("File Creation Time:"):
                        continue
                    parts = line.split("|")
                    if sym_idx >= len(parts):
                        continue
                    sym = parts[sym_idx].strip().upper()
                    if not sym:
                        continue
                    is_etf_val = (
                        _safe_bool(parts[etf_idx])
                        if etf_idx is not None and etf_idx < len(parts)
                        else None
                    )
                    nm_val = (
                        parts[name_idx].strip()
                        if name_idx is not None and name_idx < len(parts)
                        else ""
                    )
                    index.setdefault(sym, (is_etf_val, "", nm_val))
        return index

    def _load_sec_symbols_index(
        data_root: _Path,
    ) -> tuple[dict[str, tuple[str, str, str, str]], bool, list[str]]:
        sec_path = data_root / "prewall-lake" / "public-tables" / "sec_symbols.parquet"
        if not sec_path.exists():
            return (
                {},
                False,
                [
                    f"sec_symbols.parquet missing at {sec_path} "
                    "(fail-closed: non-explicit-CS symbols held out as unverified)"
                ],
            )
        if not sec_path.is_file():
            return {}, False, [f"sec_symbols.parquet at {sec_path} is not a regular file"]
        try:
            table = _pq.read_table(sec_path)
        except Exception as exc:  # noqa: BLE001
            return {}, False, [f"sec_symbols.parquet unreadable at {sec_path} ({exc})"]
        names = set(table.column_names)
        if "symbol" not in names:
            return (
                {},
                False,
                [f"sec_symbols.parquet missing required 'symbol' column at {sec_path}"],
            )
        cols = table.to_pydict()
        syms = cols.get("symbol") or []
        sics = cols.get("sic") or [None] * len(syms)
        titles = cols.get("name") or cols.get("title") or [None] * len(syms)
        etypes = cols.get("entity_type") or [None] * len(syms)
        ciks = cols.get("cik") or [None] * len(syms)
        index: dict[str, tuple[str, str, str, str]] = {}
        for idx, raw_sym in enumerate(syms):
            sym = _safe_str(raw_sym)
            if not sym:
                continue
            raw_sic = sics[idx] if idx < len(sics) else None
            sic_clean = ""
            if raw_sic is not None:
                sic_str = str(raw_sic).strip()
                if sic_str.endswith(".0"):
                    sic_str = sic_str[:-2]
                sic_clean = sic_str.zfill(4) if sic_str.isdigit() else sic_str
            title_clean = str(titles[idx] or "").strip() if idx < len(titles) else ""
            etype_clean = str(etypes[idx] or "").strip().lower() if idx < len(etypes) else ""
            raw_cik = ciks[idx] if idx < len(ciks) else None
            cik_clean = ""
            if raw_cik is not None:
                cik_str = str(raw_cik).strip()
                if cik_str.endswith(".0"):
                    cik_str = cik_str[:-2]
                cik_clean = str(int(cik_str)) if cik_str.isdigit() else cik_str
            index[sym.upper()] = (sic_clean, title_clean, etype_clean, cik_clean)
        if not index:
            return (
                {},
                False,
                [
                    f"sec_symbols.parquet is empty at {sec_path} "
                    "(fail-closed: non-explicit-CS symbols held out as unverified)"
                ],
            )
        return index, True, []

    def _classify_mover_symbol_with_reason(
        symbol: str,
        row: _Mapping[str, _Any] | None = None,
        sec_index: _Mapping[str, tuple[str, ...]] | None = None,
        *,
        security_type_index: _Mapping[str, tuple[bool | None, str, str]] | None = None,
        issuer_groups: _Mapping[str, tuple[str, ...]] | None = None,
    ) -> tuple[str, str]:
        """Classify symbol as ('pure_stock'|'excluded_etf'|'unverified', reason) fail-closed."""
        sym = str(symbol or "").strip().upper()
        if not sym or sym in _ETF_DENYLIST_SYMBOLS:
            return "excluded_etf", "denylist"
        if _CRYPTO_PAIR_RE.match(sym):
            return "excluded_etf", "crypto_pair"

        explicit_cs = False
        if row is not None:
            for flag_key in ("is_etf", "is_inverse_etf", "is_etp", "is_etn", "etf", "etf_flag"):
                if _safe_bool(row.get(flag_key)) is True:
                    return "excluded_etf", "row_etf_flag"
            for key in (
                "asset_type",
                "asset_class",
                "instrument_type",
                "security_type",
                "vehicle_type",
                "type",
            ):
                val = _safe_str(row.get(key))
                if not val:
                    continue
                val_up = val.upper()
                if val_up in _POSITIVE_STOCK_ASSET_TYPES:
                    explicit_cs = True
                    continue
                if _REIT_ASSET_TYPE_RE.search(val):
                    continue
                if _ETF_ASSET_TYPE_RE.search(val):
                    return "excluded_etf", "row_asset_type"
            for key in ("name", "company_name", "title", "security_name", "description"):
                val = _safe_str(row.get(key))
                if val and _ETF_NAME_RE.search(val):
                    return "excluded_etf", "row_name"

        if security_type_index and sym in security_type_index:
            dir_is_etf, dir_asset_type, dir_sec_name = security_type_index[sym]
            if dir_is_etf is True:
                return "excluded_etf", "dir_etf"
            if dir_asset_type:
                dir_at_up = dir_asset_type.upper()
                if dir_at_up in _POSITIVE_STOCK_ASSET_TYPES:
                    explicit_cs = True
                elif not _REIT_ASSET_TYPE_RE.search(dir_asset_type) and _ETF_ASSET_TYPE_RE.search(
                    dir_asset_type
                ):
                    return "excluded_etf", "dir_etf"
            if dir_sec_name and _ETF_NAME_RE.search(dir_sec_name):
                return "excluded_etf", "dir_etf"
            if (
                dir_is_etf is False
                and not dir_asset_type
                and bool(dir_sec_name)
                and not _ETF_NAME_RE.search(dir_sec_name)
            ):
                explicit_cs = True

        # Fail-closed when SEC index is absent or empty: NEVER fall through to pure_stock.
        if not sec_index:
            if explicit_cs:
                return "pure_stock", "explicit_cs"
            return "unverified", "sec_unavailable"

        if sym not in sec_index:
            if explicit_cs:
                return "pure_stock", "explicit_cs"
            return "unverified", "sec_absent"

        sic_code, sec_name, entity_type, _cik_code = _parse_sec_entry(sec_index[sym])
        if sic_code in _ETF_EXCLUDED_SICS:
            return "excluded_etf", "sec_sic"
        if entity_type and (
            entity_type in _SEC_NON_OPERATING_ENTITY_TYPES or _ETF_ASSET_TYPE_RE.search(entity_type)
        ):
            return "excluded_etf", "sec_entity_type"
        if sec_name and _ETF_NAME_RE.search(sec_name):
            return "excluded_etf", "sec_name"

        # Multi-ticker / bank-issuer CIK fail-closed guard (excludes BMO/JPM/UBS/Barclays ETNs).
        if not explicit_cs:
            is_bank_or_dealer_sic = sic_code.startswith("602") or sic_code == "6211"
            sec_name_up = sec_name.upper()
            if is_bank_or_dealer_sic and sec_name_up:
                for issuer_frag, primary_set in _BANK_ETN_ISSUER_PRIMARY_TICKERS:
                    if issuer_frag in sec_name_up and sym not in primary_set:
                        return "excluded_etf", "sec_bank_etn_issuer"

            group_syms = (
                issuer_groups.get(sym, (sym,))
                if issuer_groups is not None
                else _build_sec_issuer_groups(sec_index).get(sym, (sym,))
            )
            if len(group_syms) > 2:
                primary_sym = group_syms[0]
                distinct_plain_roots = {
                    s[:3] for s in group_syms if "-" not in s and "." not in s and len(s) >= 2
                }
                if is_bank_or_dealer_sic:
                    if sym != primary_sym:
                        if len(distinct_plain_roots) >= 3:
                            return "excluded_etf", "sec_bank_etn_issuer"
                        return "unverified", "sec_multi_ticker"
                    if len(distinct_plain_roots) >= 3 and not _ticker_matches_issuer_name(
                        sym, sec_name
                    ):
                        return "excluded_etf", "sec_bank_etn_issuer"
                elif sym != primary_sym and not _is_dual_class_sibling(sym, primary_sym):
                    return "unverified", "sec_multi_ticker"

        valid_operating_sic = (
            bool(sic_code)
            and sic_code.isdigit()
            and len(sic_code) == 4
            and sic_code not in _ETF_EXCLUDED_SICS
        )
        if entity_type == "operating":
            return "pure_stock", "sec_operating"
        if entity_type == "other":
            if (valid_operating_sic and sic_code not in _SEC_OTHER_EXCLUDED_SICS) or explicit_cs:
                return "pure_stock", "sec_foreign_operating"
            return "unverified", "sec_present_other"
        if not entity_type and (valid_operating_sic or bool(sec_name)):
            return "pure_stock", "sec_operating"
        if explicit_cs:
            return "pure_stock", "explicit_cs"
        return "unverified", "sec_present_other"

    def _classify_mover_symbol(
        symbol: str,
        row: _Mapping[str, _Any] | None = None,
        sec_index: _Mapping[str, tuple[str, ...]] | None = None,
        *,
        security_type_index: _Mapping[str, tuple[bool | None, str, str]] | None = None,
        issuer_groups: _Mapping[str, tuple[str, ...]] | None = None,
    ) -> str:
        """Classify symbol as 'pure_stock', 'excluded_etf', or 'unverified' (fail-closed)."""
        verdict, _reason = _classify_mover_symbol_with_reason(
            symbol,
            row,
            sec_index,
            security_type_index=security_type_index,
            issuer_groups=issuer_groups,
        )
        return verdict

    def is_pure_single_stock(
        symbol: str,
        row: _Mapping[str, _Any] | None = None,
        sec_index: _Mapping[str, tuple[str, ...]] | None = None,
        *,
        security_type_index: _Mapping[str, tuple[bool | None, str, str]] | None = None,
    ) -> bool:
        """Return True iff symbol is a verified pure single operating stock (0 ETFs/ETPs/trusts)."""
        return (
            _classify_mover_symbol(
                symbol,
                row,
                sec_index,
                security_type_index=security_type_index,
            )
            == "pure_stock"
        )

    def _empty_table(schema: _pa.Schema) -> _pa.Table:
        return _pa.Table.from_arrays(
            [_pa.array([], type=field.type) for field in schema],
            schema=schema,
        )

    def _load_movers_and_macro(
        manifests_dir: _Path,
        sec_index: _Mapping[str, tuple[str, ...]],
        *,
        now_utc: _datetime,
        max_age_seconds: float = _DEFAULT_MOVERS_MAX_AGE_SECONDS,
        min_generated_at_utc: str | _datetime | None = None,
        security_type_index: _Mapping[str, tuple[bool | None, str, str]] | None = None,
    ) -> tuple[_pa.Table, dict[str, _Any], dict[str, _Any], list[str]]:
        warnings: list[str] = []
        label = "live_whole_market_movers_manifest.json"
        movers_path = manifests_dir / label
        doc, err = _read_json_safe(movers_path, label)
        if err or doc is None:
            if err:
                warnings.append(err)
            return (
                _empty_table(_MOVERS_SCHEMA),
                {},
                {
                    "excluded_etf_count": 0,
                    "unverified_symbol_count": 0,
                    "unverified_symbols": [],
                    "unverified_symbol_reasons": {},
                },
                warnings,
            )

        _, ts_err = _validate_generated_at_utc(
            doc.get("generated_at_utc"),
            label,
            now_utc=now_utc,
            max_age_seconds=max_age_seconds,
            min_generated_at_utc=min_generated_at_utc,
        )
        if ts_err:
            warnings.append(ts_err)

        bad_buckets = [k for k in _REQUIRED_MOVER_BUCKET_KEYS if not isinstance(doc.get(k), list)]
        if bad_buckets:
            warnings.append(
                f"{label} missing or non-list required mover bucket keys: {', '.join(bad_buckets)}"
            )

        if warnings:
            meta_err = {
                "movers_generated_at_utc": _safe_str(doc.get("generated_at_utc")),
                "movers_schema_version": _safe_str(doc.get("schema_version")),
                "excluded_etf_count": 0,
                "unverified_symbol_count": 0,
                "unverified_symbols": [],
                "unverified_symbol_reasons": {},
            }
            return _empty_table(_MOVERS_SCHEMA), {}, meta_err, warnings

        macro_regime: dict[str, _Any] = {}
        raw_macro = doc.get("macro_regime")
        if isinstance(raw_macro, _Mapping):
            macro_regime = dict(raw_macro)

        bucket_specs = (
            ("full_market_top_movers", "full_market"),
            ("early_stage_ignition_movers", "early_ignition"),
            ("first_hint_unusual_volume_movers", "first_hint"),
            ("entries", "entries"),
        )
        merged: dict[str, dict[str, _Any]] = {}
        merged_buckets: dict[str, list[str]] = {}
        benchmark_quotes: dict[str, dict[str, _Any]] = {}

        for bucket_key, bucket_tag in bucket_specs:
            raw_rows = doc.get(bucket_key)
            if not isinstance(raw_rows, list):
                continue
            for item in raw_rows:
                if not isinstance(item, _Mapping):
                    continue
                sym = _safe_str(item.get("symbol"))
                if not sym:
                    continue
                sym_u = sym.upper()
                if sym_u in _MACRO_BENCHMARK_SYMBOLS and sym_u not in benchmark_quotes:
                    bm_chg = _safe_float(
                        item.get("intraday_from_open_pct")
                        if item.get("intraday_from_open_pct") is not None
                        else (
                            item.get("session_move_pct")
                            if item.get("session_move_pct") is not None
                            else item.get("daily_change_pct")
                        )
                    )
                    benchmark_quotes[sym_u] = {
                        "pct": bm_chg,
                        "tod_rvol": _safe_float(
                            item.get("tod_rvol")
                            if item.get("tod_rvol") is not None
                            else item.get("rvol")
                        ),
                    }
                acc = merged.setdefault(sym_u, {"symbol": sym_u})
                tags = merged_buckets.setdefault(sym_u, [])
                if bucket_tag not in tags:
                    tags.append(bucket_tag)

                # Fill non-null fields across buckets while preserving richer values.
                for key, val in item.items():
                    if key == "symbol" or val is None:
                        continue
                    if key == "early_ignition_detected":
                        if _safe_bool(val) is True:
                            acc[key] = True
                        elif key not in acc:
                            acc[key] = False
                    elif key not in acc or acc[key] is None or acc[key] == "":
                        acc[key] = val
                if bucket_tag == "early_ignition":
                    acc["early_ignition_detected"] = True

        if benchmark_quotes:
            macro_regime = {**macro_regime, "benchmark_quotes": benchmark_quotes}

        excluded_etf_count = 0
        unverified_symbols: list[str] = []
        unverified_symbol_reasons: dict[str, str] = {}
        issuer_groups = _build_sec_issuer_groups(sec_index) if sec_index else {}
        rows_out: list[dict[str, _Any]] = []
        for sym_u, rec in merged.items():
            verdict, reason = _classify_mover_symbol_with_reason(
                sym_u,
                rec,
                sec_index,
                security_type_index=security_type_index,
                issuer_groups=issuer_groups,
            )
            if verdict == "excluded_etf":
                excluded_etf_count += 1
                continue
            if verdict != "pure_stock":
                unverified_symbols.append(sym_u)
                unverified_symbol_reasons[sym_u] = reason
                continue
            tod_rvol = _safe_float(
                rec.get("tod_rvol") if rec.get("tod_rvol") is not None else rec.get("rvol")
            )
            intraday_pct = _safe_float(
                rec.get("intraday_from_open_pct")
                if rec.get("intraday_from_open_pct") is not None
                else (
                    rec.get("session_move_pct")
                    if rec.get("session_move_pct") is not None
                    else rec.get("daily_change_pct")
                )
            )
            dvol = _safe_float(rec.get("dollar_vol"))
            if dvol is None:
                dvol_m = _safe_float(
                    rec.get("cum_dollar_volume_m")
                    if rec.get("cum_dollar_volume_m") is not None
                    else rec.get("dollar_volume_m")
                )
                if dvol_m is not None:
                    dvol = dvol_m * 1_000_000.0
            hidden_vol = _safe_float(
                rec.get("hidden_volume_ratio")
                if rec.get("hidden_volume_ratio") is not None
                else rec.get("hidden_vol_ratio")
            )
            raw_side = (
                rec.get("side") if rec.get("side") is not None else rec.get("recommended_side")
            )
            rows_out.append(
                {
                    "symbol": sym_u,
                    "side": _normalize_side(raw_side, fallback_move=intraday_pct),
                    "stage": _safe_str(rec.get("stage")),
                    "tod_rvol": tod_rvol,
                    "intraday_from_open_pct": intraday_pct,
                    "dollar_vol": dvol,
                    "spread_bps": _safe_float(rec.get("spread_bps")),
                    "vwap_dist_pct": _safe_float(rec.get("vwap_dist_pct")),
                    "early_ignition_detected": bool(_safe_bool(rec.get("early_ignition_detected"))),
                    "hidden_volume_ratio": hidden_vol,
                    "vol_buildup_ratio": _safe_float(rec.get("vol_buildup_ratio")),
                    "darkpool_trf_ratio": _safe_float(rec.get("darkpool_trf_ratio")),
                    "mtf_sync_state": _safe_str(rec.get("mtf_sync_state")),
                    "mtf_alignment_score": _safe_float(rec.get("mtf_alignment_score")),
                    "source_buckets": ",".join(merged_buckets.get(sym_u, ())),
                }
            )

        table = (
            _pa.Table.from_pylist(rows_out, schema=_MOVERS_SCHEMA)
            if rows_out
            else _empty_table(_MOVERS_SCHEMA)
        )
        unverified_sorted = sorted(unverified_symbols)
        meta = {
            "movers_generated_at_utc": _safe_str(doc.get("generated_at_utc")),
            "movers_schema_version": _safe_str(doc.get("schema_version")),
            "excluded_etf_count": excluded_etf_count,
            "unverified_symbol_count": len(unverified_sorted),
            "unverified_symbols": unverified_sorted,
            "unverified_symbol_reasons": {
                sym: unverified_symbol_reasons[sym] for sym in unverified_sorted
            },
        }
        return table, macro_regime, meta, warnings

    def _load_e2e_rows_table(manifests_dir: _Path) -> tuple[_pa.Table, int, list[str]]:
        warnings: list[str] = []
        pq_path = manifests_dir / "persymbol_e2e_2020_2026_rows.parquet"
        if not pq_path.is_file():
            warnings.append(f"persymbol_e2e_2020_2026_rows.parquet missing at {pq_path}")
            return _empty_table(_E2E_ROWS_SCHEMA), 0, warnings
        try:
            raw_table = _pq.read_table(pq_path)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"persymbol_e2e_2020_2026_rows.parquet unreadable ({exc})")
            return _empty_table(_E2E_ROWS_SCHEMA), 0, warnings
        if raw_table.num_rows == 0:
            return _empty_table(_E2E_ROWS_SCHEMA), 0, warnings

        py_rows = raw_table.to_pylist()
        norm_rows: list[dict[str, _Any]] = []
        prewall_count = 0
        for r in py_rows:
            sym = _safe_str(r.get("symbol"))
            if not sym:
                continue
            prewall_only = bool(_safe_bool(r.get("prewall_only")) is True)
            postwall_obs = bool(_safe_bool(r.get("postwall_observational")) is True)
            leg = str(r.get("leg") or "").strip().upper()
            if prewall_only and not postwall_obs and leg in {"LONG", "SHORT"}:
                prewall_count += 1
            nn_trail, kernel_stop, flip_flatten, eod_flatten = _parse_exit_cause_dist(
                r.get("exit_cause_dist_json")
            )
            norm_rows.append(
                {
                    "symbol": sym.upper(),
                    "strategy_id": _safe_str(r.get("strategy_id")) or "",
                    "arm_id": _safe_str(r.get("arm_id")) or "",
                    "prewall_only": prewall_only,
                    "postwall_observational": postwall_obs,
                    "leg": leg,
                    "trades_count": _safe_int(r.get("trades_count")) or 0,
                    "win_rate": _safe_float(r.get("win_rate")),
                    "profit_factor": _safe_float(r.get("profit_factor")),
                    "payoff_ratio": _safe_float(r.get("payoff_ratio")),
                    "expectancy_usd": _safe_float(r.get("expectancy_usd")),
                    "exit_nn_trail": nn_trail,
                    "exit_kernel_stop": kernel_stop,
                    "exit_flip_flatten": flip_flatten,
                    "exit_eod_flatten": eod_flatten,
                    "tearsheet_html_url": _safe_str(r.get("tearsheet_html_url")),
                    "mlflow_run_url": _safe_str(r.get("mlflow_run_url")),
                }
            )
        table = (
            _pa.Table.from_pylist(norm_rows, schema=_E2E_ROWS_SCHEMA)
            if norm_rows
            else _empty_table(_E2E_ROWS_SCHEMA)
        )
        return table, prewall_count, warnings

    def _load_playback_profiles_table(
        manifests_dir: _Path,
        *,
        now_utc: _datetime,
        max_age_seconds: float = _DEFAULT_PLAYBACK_MAX_AGE_SECONDS,
        min_generated_at_utc: str | _datetime | None = None,
    ) -> tuple[_pa.Table, dict[str, _Any], list[str]]:
        warnings: list[str] = []
        label = "persymbol_mtf_volume_playback_quality_manifest.json"
        pb_path = manifests_dir / label
        doc, err = _read_json_safe(pb_path, label)
        if err or doc is None:
            if err:
                warnings.append(err)
            return (
                _empty_table(_PLAYBACK_SCHEMA),
                {
                    "prewall_cutoff_iso": None,
                    "playback_generated_at_utc": None,
                    "playback_symbol_count": 0,
                    "strict_causal_pit": None,
                    "zero_postwall_data": None,
                },
                warnings,
            )

        cutoff_err = _validate_prewall_cutoff_iso(doc.get("prewall_cutoff_iso"), label)
        if cutoff_err:
            warnings.append(cutoff_err)
        if doc.get("strict_causal_pit") is not True:
            warnings.append(f"{label} strict_causal_pit is not True")
        if doc.get("zero_postwall_data") is not True:
            warnings.append(f"{label} zero_postwall_data is not True")
        q_marker = _find_quarantined_marker(doc)
        if q_marker is not None:
            warnings.append(f"{label} contains quarantine marker ({q_marker})")
        _, ts_err = _validate_generated_at_utc(
            doc.get("generated_at_utc"),
            label,
            now_utc=now_utc,
            max_age_seconds=max_age_seconds,
            min_generated_at_utc=min_generated_at_utc,
        )
        if ts_err:
            warnings.append(ts_err)

        raw_profiles = doc.get("per_symbol_profiles")
        if not isinstance(raw_profiles, _Mapping):
            warnings.append(f"{label} missing or non-mapping per_symbol_profiles")

        if warnings:
            return (
                _empty_table(_PLAYBACK_SCHEMA),
                {
                    "prewall_cutoff_iso": _safe_str(doc.get("prewall_cutoff_iso")),
                    "playback_generated_at_utc": _safe_str(doc.get("generated_at_utc")),
                    "playback_symbol_count": 0,
                    "strict_causal_pit": _safe_bool(doc.get("strict_causal_pit")),
                    "zero_postwall_data": _safe_bool(doc.get("zero_postwall_data")),
                },
                warnings,
            )

        rows_out: list[dict[str, _Any]] = []
        if isinstance(raw_profiles, _Mapping):
            for sym_key, prof in raw_profiles.items():
                if not isinstance(prof, _Mapping):
                    continue
                sym = _safe_str(sym_key)
                if not sym:
                    continue
                rows_out.append(
                    {
                        "symbol": sym.upper(),
                        "history_tier": _safe_str(prof.get("history_tier")),
                        "symbol_quality_score": _safe_float(prof.get("symbol_quality_score")),
                        "opportunity_confidence": _safe_float(prof.get("opportunity_confidence")),
                        "early_extreme_volume_events": _safe_int(
                            prof.get("early_extreme_volume_events")
                        ),
                        "early_extreme_volume_win_1r": _safe_float(
                            prof.get("early_extreme_volume_win_1r")
                        ),
                        "ignition_stop_survival_rate": _safe_float(
                            prof.get("ignition_stop_survival_rate")
                        ),
                        "climax_reverse_win_1r": _safe_float(prof.get("climax_reverse_win_1r")),
                        "scarcity_penalized": _safe_bool(prof.get("scarcity_penalized")),
                        "recommended_auto_leverage_tier": _safe_str(
                            prof.get("recommended_auto_leverage_tier")
                        ),
                    }
                )
        table = (
            _pa.Table.from_pylist(rows_out, schema=_PLAYBACK_SCHEMA)
            if rows_out
            else _empty_table(_PLAYBACK_SCHEMA)
        )
        meta = {
            "prewall_cutoff_iso": _safe_str(doc.get("prewall_cutoff_iso")),
            "playback_generated_at_utc": _safe_str(doc.get("generated_at_utc")),
            "playback_symbol_count": len(rows_out),
            "strict_causal_pit": True,
            "zero_postwall_data": True,
        }
        return table, meta, warnings

    def build_live_pure_stock_panel_snapshot(
        *,
        data_root: _Path | None = None,
        side_filter: str = "ALL",
        min_dollar_vol: float = 0.0,
        env: _Mapping[str, str] | None = None,
        now_utc: _datetime | None = None,
        movers_max_age_seconds: float = _DEFAULT_MOVERS_MAX_AGE_SECONDS,
        playback_max_age_seconds: float = _DEFAULT_PLAYBACK_MAX_AGE_SECONDS,
        min_movers_generated_at_utc: str | _datetime | None = None,
        min_playback_generated_at_utc: str | _datetime | None = None,
    ) -> dict[str, _Any]:
        """Load read-only manifests/parquets and run bounded DuckDB 2.0.1 SQL pure-stock join."""
        if now_utc is None:
            now = _datetime.now(_UTC)
        elif now_utc.tzinfo is None:
            now = now_utc.replace(tzinfo=_UTC)
        else:
            now = now_utc.astimezone(_UTC)

        root = _resolve_data_root(env) if data_root is None else _Path(data_root)
        manifests_dir = root / "manifests"
        sec_index, sec_loaded, sec_warns = _load_sec_symbols_index(root)
        security_type_index = _load_security_type_index(root)

        movers_table, macro_regime, movers_meta, movers_warns = _load_movers_and_macro(
            manifests_dir,
            sec_index,
            now_utc=now,
            max_age_seconds=movers_max_age_seconds,
            min_generated_at_utc=min_movers_generated_at_utc,
            security_type_index=security_type_index,
        )
        e2e_table, e2e_prewall_count, e2e_warns = _load_e2e_rows_table(manifests_dir)
        playback_table, playback_meta, playback_warns = _load_playback_profiles_table(
            manifests_dir,
            now_utc=now,
            max_age_seconds=playback_max_age_seconds,
            min_generated_at_utc=min_playback_generated_at_utc,
        )
        warnings = [*sec_warns, *movers_warns, *e2e_warns, *playback_warns]

        side_norm = str(side_filter or "ALL").strip().upper()
        if side_norm not in {"ALL", "LONG", "SHORT"}:
            side_norm = "ALL"
        min_dvol = max(0.0, _safe_float(min_dollar_vol) or 0.0)

        with duckdb.connect(":memory:", config=build_duckdb_config(env)) as _conn:
            _conn.register("live_movers", movers_table)
            _conn.register("e2e_rows", e2e_table)
            _conn.register("playback_profiles", playback_table)
            _conn.execute("SET python_enable_replacements = false")
            _conn.execute("SET lock_configuration = true")
            guard_row = (
                _conn.sql(
                    "SELECT "
                    "current_setting('enable_external_access') AS enable_external_access, "
                    "current_setting('python_enable_replacements') AS python_enable_replacements, "
                    "current_setting('lock_configuration') AS lock_configuration"
                )
                .to_arrow_table()
                .to_pylist()[0]
            )
            joined_table = _conn.sql(
                _LIVE_JOIN_SQL,
                params=[side_norm, side_norm, min_dvol],
            ).to_arrow_table()

        status = "OK"
        if warnings:
            status = "DEGRADED"
        elif joined_table.num_rows == 0:
            status = "EMPTY"

        provenance = {
            "prewall_cutoff_iso": playback_meta.get("prewall_cutoff_iso"),
            "strict_causal_pit": playback_meta.get("strict_causal_pit"),
            "zero_postwall_data": playback_meta.get("zero_postwall_data"),
            "movers_generated_at_utc": movers_meta.get("movers_generated_at_utc"),
            "movers_schema_version": movers_meta.get("movers_schema_version"),
            "playback_generated_at_utc": playback_meta.get("playback_generated_at_utc"),
            "playback_symbol_count": playback_meta.get("playback_symbol_count", 0),
            "sec_symbols_loaded": sec_loaded,
            "sec_symbols_status": "loaded" if sec_loaded else "degraded",
            "pure_stock_count": joined_table.num_rows,
            "excluded_etf_count": movers_meta.get("excluded_etf_count", 0),
            "unverified_symbol_count": movers_meta.get("unverified_symbol_count", 0),
            "unverified_symbols": list(movers_meta.get("unverified_symbols") or []),
            "unverified_symbol_reasons": dict(movers_meta.get("unverified_symbol_reasons") or {}),
            "e2e_prewall_rows_loaded": e2e_prewall_count,
            "duckdb_settings": {
                "enable_external_access": bool(guard_row["enable_external_access"]),
                "python_enable_replacements": bool(guard_row["python_enable_replacements"]),
                "lock_configuration": bool(guard_row["lock_configuration"]),
            },
        }
        return {
            "status": status,
            "table": joined_table,
            "macro_regime": macro_regime,
            "provenance": provenance,
            "warnings": warnings,
        }

    def format_provenance_banner(provenance: _Mapping[str, _Any]) -> str:
        cutoff = provenance.get("prewall_cutoff_iso") or "UNAVAILABLE"
        movers_ts = provenance.get("movers_generated_at_utc") or "n/a"
        pb_ts = provenance.get("playback_generated_at_utc") or "n/a"
        sec_flag = provenance.get("sec_symbols_status") or (
            "loaded" if provenance.get("sec_symbols_loaded") else "degraded"
        )
        unverified_count = int(provenance.get("unverified_symbol_count") or 0)
        raw_unverified = provenance.get("unverified_symbols")
        unverified_list = (
            [str(s) for s in raw_unverified if s]
            if isinstance(raw_unverified, (list, tuple))
            else []
        )
        raw_reasons = provenance.get("unverified_symbol_reasons")
        reasons_map = raw_reasons if isinstance(raw_reasons, _Mapping) else {}
        unverified_detail = (
            f" [{', '.join(unverified_list[:10])}{'...' if len(unverified_list) > 10 else ''}]"
            if unverified_list
            else ""
        )
        if unverified_count == 0:
            unverified_segment = "Unverified: 0"
        else:
            by_reason: dict[str, list[str]] = {}
            default_reason = "sec_unavailable" if sec_flag != "loaded" else "sec_absent"
            for sym in unverified_list:
                rkey = str(reasons_map.get(sym) or default_reason)
                by_reason.setdefault(rkey, []).append(sym)
            if len(by_reason) == 1:
                only_reason = next(iter(by_reason))
                if only_reason == "sec_absent":
                    unverified_segment = (
                        f"Unverified SEC-absent: {unverified_count}{unverified_detail}"
                    )
                else:
                    label = _UNVERIFIED_REASON_LABELS.get(only_reason, only_reason)
                    unverified_segment = (
                        f"Unverified ({label}): {unverified_count}{unverified_detail}"
                    )
            elif len(by_reason) > 1:
                parts: list[str] = []
                for rkey, syms in by_reason.items():
                    label = _UNVERIFIED_REASON_LABELS.get(rkey, rkey)
                    preview = ", ".join(syms[:10]) + ("..." if len(syms) > 10 else "")
                    parts.append(f"{label}: {len(syms)} [{preview}]")
                unverified_segment = f"Unverified: {unverified_count} ({'; '.join(parts)})"
            else:
                label = "SEC degraded" if sec_flag != "loaded" else "SEC-absent"
                unverified_segment = f"Unverified ({label}): {unverified_count}"
        return (
            f"Pre-wall Provenance (prewall_cutoff_iso: {cutoff}) | "
            f"Pure single-stocks: {provenance.get('pure_stock_count', 0)} "
            f"(ETFs/ETPs/trusts excluded: {provenance.get('excluded_etf_count', 0)}, "
            f"{unverified_segment}, "
            f"SEC SIC cross-check: {sec_flag}) | "
            f"E2E pre-wall rows: {provenance.get('e2e_prewall_rows_loaded', 0)} | "
            f"Movers snapshot: {movers_ts} | Playback snapshot: {pb_ts}"
        )

    def format_macro_regime_banner(macro_regime: _Mapping[str, _Any]) -> str | None:
        if not macro_regime:
            return None
        label = str(macro_regime.get("regime_label") or "UNKNOWN")
        substate = macro_regime.get("regime_substate")
        parts = [f"Macro Regime Banner (benchmarks excluded from candidate rows): {label}"]
        if substate:
            parts.append(f"substate={substate}")
        quotes = macro_regime.get("benchmark_quotes")
        quote_map = quotes if isinstance(quotes, _Mapping) else {}
        bm_bits: list[str] = []
        field_fallbacks = {
            "SPY": ("spy_intraday_pct", "spy_session_pct", "spy_daily_pct"),
            "QQQ": ("qqq_intraday_pct", "qqq_session_pct", "qqq_daily_pct"),
            "SOXX": ("soxx_intraday_pct", "soxx_session_pct", "soxx_daily_pct"),
            "RSP": ("rsp_intraday_pct", "rsp_session_pct", "rsp_daily_pct"),
            "VIXY": ("vix_proxy_daily_pct",),
        }
        for sym in _MACRO_BENCHMARK_SYMBOLS:
            val: float | None = None
            q_entry = quote_map.get(sym)
            if isinstance(q_entry, _Mapping):
                val = _safe_float(q_entry.get("pct"))
            if val is None:
                for key in field_fallbacks[sym]:
                    val = _safe_float(macro_regime.get(key))
                    if val is not None:
                        break
            if val is not None:
                bm_bits.append(f"{sym}: {val:+.2f}%")
        if bm_bits:
            parts.append(" | ".join(bm_bits))
        return " — ".join(parts)

    return (
        build_live_pure_stock_panel_snapshot,
        format_macro_regime_banner,
        format_provenance_banner,
        is_pure_single_stock,
    )


@app.cell
def _(
    build_live_pure_stock_panel_snapshot,
    format_macro_regime_banner,
    format_provenance_banner,
    live_min_dollar_vol,
    live_refresh,
    live_side_filter,
    mo,
):
    _refresh_tick = live_refresh.value
    _ = _refresh_tick
    live_panel_snapshot = build_live_pure_stock_panel_snapshot(
        side_filter=str(live_side_filter.value or "ALL"),
        min_dollar_vol=float(live_min_dollar_vol.value or 0.0),
    )
    _elements: list[object] = [
        mo.callout(
            mo.plain_text(format_provenance_banner(live_panel_snapshot["provenance"])),
            kind="info",
        )
    ]
    _macro_banner = format_macro_regime_banner(live_panel_snapshot["macro_regime"])
    if _macro_banner:
        _elements.append(mo.callout(mo.plain_text(_macro_banner), kind="neutral"))
    _unverified = live_panel_snapshot["provenance"].get("unverified_symbols") or []
    if _unverified:
        _unv_reasons = live_panel_snapshot["provenance"].get("unverified_symbol_reasons") or {}
        _sec_status = live_panel_snapshot["provenance"].get("sec_symbols_status") or "degraded"
        _reason_labels = {
            "sec_absent": "SEC-absent",
            "sec_unavailable": "SEC degraded",
            "sec_present_other": "SEC-present foreign/other",
            "sec_multi_ticker": "SEC multi-ticker non-primary",
        }
        _default_r = "sec_unavailable" if _sec_status != "loaded" else "sec_absent"
        _by_reason: dict[str, list[str]] = {}
        for _s in _unverified:
            _r = str(_unv_reasons.get(_s) or _default_r)
            _by_reason.setdefault(_r, []).append(str(_s))
        if len(_by_reason) == 1:
            _only_r = next(iter(_by_reason))
            if _only_r == "sec_absent":
                _unv_msg = (
                    "Unverified SEC-absent symbols held out of pure-stock table "
                    f"({len(_unverified)}): {', '.join(str(s) for s in _unverified)}"
                )
            else:
                _lbl = _reason_labels.get(_only_r, _only_r)
                _unv_msg = (
                    f"Unverified ({_lbl}) symbols held out of pure-stock table "
                    f"({len(_unverified)}): {', '.join(str(s) for s in _unverified)}"
                )
        else:
            _parts = [
                f"{_reason_labels.get(_rk, _rk)}: {', '.join(_rsyms)}"
                for _rk, _rsyms in _by_reason.items()
            ]
            _unv_msg = (
                f"Unverified symbols held out of pure-stock table ({len(_unverified)}): "
                f"{'; '.join(_parts)}"
            )
        _elements.append(
            mo.callout(
                mo.plain_text(_unv_msg),
                kind="neutral",
            )
        )
    if live_panel_snapshot["warnings"]:
        _warn_lines = "\n".join(f"- {msg}" for msg in live_panel_snapshot["warnings"])
        _elements.append(
            mo.callout(
                mo.plain_text(f"Snapshot status ({live_panel_snapshot['status']}):\n{_warn_lines}"),
                kind="warn",
            )
        )
    _joined = live_panel_snapshot["table"]
    if _joined.num_rows > 0:
        _elements.append(mo.ui.table(_joined))
    else:
        _elements.append(
            mo.callout(
                mo.plain_text("No pure single-stock mover rows match the current filter criteria."),
                kind="neutral",
            )
        )
    mo.output.replace(mo.vstack(_elements))
    return (live_panel_snapshot,)


if __name__ == "__main__":
    app.run()
