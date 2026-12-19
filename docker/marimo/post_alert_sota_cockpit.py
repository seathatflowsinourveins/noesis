# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo[sql]==0.26.1", "duckdb==2.0.1", "polars>=1.32.0", "pydantic>=2.11.0"]
# ///
"""Tier-0 SOTA Post-Alert Performance & Whole-Universe Early Meta-Trend Cockpit (Marimo).

Operate-mode read-only workbench backed by ``tier0_sota.tv.post_alert_sota_cockpit`` using
strictly native upstream Marimo primitives (zero hand-written HTML/JS/CSS, zero Plotly/Altair,
zero broker connections).
"""

import marimo  # ty: ignore[import-not-found]  # deptry: ignore

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="Tier-0 SOTA Post-Alert & Early Meta-Trend Cockpit",
)


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    import marimo as mo  # ty: ignore[import-not-found]  # deptry: ignore
    import polars as pl

    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from tier0_sota.tv.post_alert_sota_cockpit import (
        TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        TRACK_2_SMALL_CAP_EARLY_EXTREME,
        build_cockpit_snapshot,
        filter_early_mover_ranker_df,
        format_ranker_display_df,
    )

    refresh_btn = mo.ui.run_button(label="Refresh Snapshot")
    live_clock = mo.ui.refresh(default_interval="5s")
    return (
        TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        TRACK_2_SMALL_CAP_EARLY_EXTREME,
        build_cockpit_snapshot,
        filter_early_mover_ranker_df,
        format_ranker_display_df,
        live_clock,
        mo,
        os,
        pl,
        refresh_btn,
        repo_root,
    )


@app.cell
def _(build_cockpit_snapshot, os, refresh_btn, repo_root):
    from pathlib import Path as _Path

    _ = refresh_btn.value
    raw_data_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
    data_root = _Path(raw_data_root) if raw_data_root else None
    snapshot = build_cockpit_snapshot(data_root=data_root, repo_root=repo_root)
    return (snapshot,)


@app.cell
def _(
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
    live_clock,
    mo,
    refresh_btn,
    snapshot,
):
    _ = live_clock.value
    _safety = snapshot.safety
    _t1 = snapshot.track_progress[0]
    _t2 = snapshot.track_progress[1]

    safety_banner = mo.callout(
        mo.plain_text(
            "READ-ONLY PAPER GOVERNANCE COCKPIT | "
            f"paper_only={_safety.paper_only} | "
            f"LIVE_EXECUTION_ENABLED={str(_safety.live_execution_enabled).lower()}\n"
            f"semi_auto_confirmed={str(_safety.semi_auto_confirmed).lower()} | "
            f"order_eligible={_safety.order_eligible} | "
            f"MAC_BROKER_PORTS={_safety.mac_broker_ports}\n"
            f"risk.py={_safety.risk_kernel_sha256[:16]}... (IMMUTABLE VERIFIED) | "
            f"Data={_safety.data_root_status}"
        ),
        kind="warn",
    )

    _t1_n = snapshot.ranker_df.filter(
        snapshot.ranker_df["track"] == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    ).height
    _t2_n = snapshot.ranker_df.filter(
        snapshot.ranker_df["track"] == TRACK_2_SMALL_CAP_EARLY_EXTREME
    ).height
    _chase_n = snapshot.ranker_df.filter(
        snapshot.ranker_df["chase_status"] == "POST_INCENTIVE_CHASE_REJECT"
    ).height

    from datetime import UTC as _UTC
    from datetime import datetime as _dt

    _prot_exp_dt = None
    if _safety.protection_expires_at_utc:
        try:
            _prot_exp_dt = _dt.fromisoformat(
                _safety.protection_expires_at_utc.replace("Z", "+00:00")
            ).astimezone(_UTC)
        except ValueError:
            _prot_exp_dt = None
    _prot_is_expired = _prot_exp_dt is not None and _dt.now(_UTC) >= _prot_exp_dt
    _prot_live_ok = (
        _safety.protection_verified and _safety.all_shares_protected and not _prot_is_expired
    )
    _prot_val = (
        "EXPIRED (REFRESH REQUIRED)"
        if _prot_is_expired
        else (
            "100% PROTECTED"
            if _prot_live_ok
            else (
                "ALERT: UNPROTECTED"
                if (
                    _safety.protection_verified
                    and _safety.unprotected_shares_count is not None
                    and _safety.unprotected_shares_count > 0
                )
                else (
                    "ALERT: UNPROTECTED (UNVERIFIED)"
                    if (
                        _safety.unprotected_shares_count is not None
                        and _safety.unprotected_shares_count > 0
                    )
                    else "UNVERIFIED (NO DATA)"
                )
            )
        )
    )
    _unprot_txt = (
        str(_safety.unprotected_shares_count)
        if _safety.protection_verified and _safety.unprotected_shares_count is not None
        else (
            f"{_safety.unprotected_shares_count} (UNVERIFIED)"
            if _safety.unprotected_shares_count is not None and _safety.unprotected_shares_count > 0
            else "UNVERIFIED"
        )
    )
    _staged_null_n = _safety.staged_semi_auto_confirmed_null or 0
    _staged_true_n = _safety.staged_semi_auto_confirmed_true or 0
    _staged_warn = (
        " [WARN: OBSERVED DB TRUE!]"
        if _staged_true_n > 0
        else (" [WARN: NULL CONFIRMATIONS]" if _staged_null_n > 0 else "")
    )
    _staged_txt = (
        (
            f"{_safety.staged_presets_total} "
            f"(db_true={_staged_true_n}, db_null={_staged_null_n}){_staged_warn}"
        )
        if _safety.tv_audit_db_present
        else "UNAVAILABLE"
    )
    _prot_exp_txt = (
        f"EXPIRED ({_safety.protection_expires_at_utc[:19]}Z)"
        if _prot_is_expired and _safety.protection_expires_at_utc
        else (
            f"Expires: {_safety.protection_expires_at_utc[:19]}Z"
            if _safety.protection_expires_at_utc
            else "Expires: UNVERIFIED"
        )
    )

    kpi_grid = mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        value=str(snapshot.ranker_df.height),
                        label="Universe Candidates",
                        caption=f"Track 1: {_t1_n} | Track 2: {_t2_n} | Chase Rejects: {_chase_n}",
                        bordered=True,
                    ),
                    mo.stat(
                        value=_prot_val,
                        label="Native Stop Coverage",
                        caption=(
                            f"Unprotected: {_unprot_txt} | Staged: {_staged_txt} | {_prot_exp_txt}"
                        ),
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=0.75,
            ),
            mo.hstack(
                [
                    mo.stat(
                        value=f"{_t1.mature_n} / {_t1.mature_target}",
                        label="Track 1 Mature Gate",
                        caption=(
                            f"{_t1.mature_progress_pct}% mature | "
                            f"NYSE {_t1.nyse_sessions_observed}/{_t1.nyse_sessions_target} | "
                            f"{_t1.promotion_gate_status}"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        value=f"{_t2.mature_n} / {_t2.mature_target}",
                        label="Track 2 Mature Gate",
                        caption=(
                            f"{_t2.mature_progress_pct}% mature | "
                            f"NYSE {_t2.nyse_sessions_observed}/{_t2.nyse_sessions_target} | "
                            f"{_t2.promotion_gate_status}"
                        ),
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=0.75,
            ),
        ],
        gap=0.75,
    )

    track_picker = mo.ui.dropdown(
        options={
            "All Tracks": "ALL",
            "Track 1: Mid/Large": TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "Track 2: Small-Cap": TRACK_2_SMALL_CAP_EARLY_EXTREME,
        },
        value="All Tracks",
        label="Track",
    )
    hide_chase_switch = mo.ui.switch(
        value=False,
        label="Hide Chase Rejects",
    )
    symbol_search = mo.ui.text(
        value="",
        placeholder="NVDA, MU, MB...",
        label="Symbol",
    )

    toolbar = mo.hstack(
        [track_picker, hide_chase_switch, symbol_search, refresh_btn, live_clock],
        justify="start",
        align="end",
        gap=1.25,
    )

    _header = [safety_banner, kpi_grid, toolbar]
    if _safety.degraded_notices:
        _header.append(
            mo.callout(
                mo.plain_text("Read-only source notices:\n" + "\n".join(_safety.degraded_notices)),
                kind="info",
            )
        )
    mo.output.replace(mo.vstack(_header, gap=0.75))
    return hide_chase_switch, symbol_search, track_picker


@app.cell
def _(
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
    filter_early_mover_ranker_df,
    format_ranker_display_df,
    hide_chase_switch,
    live_clock,
    mo,
    pl,
    snapshot,
    symbol_search,
    track_picker,
):
    _ = live_clock.value

    def _short_track(val: str) -> str:
        return "T1 Mid/Large" if val == TRACK_1_TECHNICAL_SECTOR_MID_LARGE else "T2 Small-Cap"

    # ── View 1: Early Meta-Trend Universe Ranker ──────────────────────────────
    _filtered = filter_early_mover_ranker_df(
        snapshot.ranker_df,
        track_filter=str(track_picker.value),
        hide_chase_rejected=bool(hide_chase_switch.value),
        symbol_query=str(symbol_search.value),
    )
    if _filtered.height > 0:
        _display_ranker, _ranker_widths, _ranker_wrapped = format_ranker_display_df(_filtered)
        view1_body = mo.vstack(
            [
                mo.plain_text(
                    f"Showing {_filtered.height} of {snapshot.ranker_df.height} ranked symbols "
                    "(T1 floors: px>=$10, dvol>=$15M, spr<=18bp).\n"
                    "MTF agreement is strictly post-decision and never delays ignition."
                ),
                mo.ui.table(
                    _display_ranker,
                    selection=None,
                    pagination=True,
                    page_size=12,
                    wrapped_columns=_ranker_wrapped,
                    column_widths=_ranker_widths,
                ),
            ],
            gap=0.5,
        )
    else:
        view1_body = mo.callout(
            mo.plain_text(
                "No universe movers match the active filters or TIER0_DATA_ROOT is empty.\n"
                "Clear filters or point TIER0_DATA_ROOT to a read-only manifests folder."
            ),
            kind="info",
        )

    # ── View 2: After-Alert Performance & Compounding Monitor ─────────────────
    _raw_pick = str(track_picker.value) if track_picker is not None else "ALL"
    _pick_alias = {
        "All Tracks": "ALL",
        "ALL": "ALL",
        "Track 1: Mid/Large": TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        "T1": TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        TRACK_1_TECHNICAL_SECTOR_MID_LARGE: TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        "Track 2: Small-Cap": TRACK_2_SMALL_CAP_EARLY_EXTREME,
        "T2": TRACK_2_SMALL_CAP_EARLY_EXTREME,
        TRACK_2_SMALL_CAP_EARLY_EXTREME: TRACK_2_SMALL_CAP_EARLY_EXTREME,
    }
    _active_tp = _pick_alias.get(_raw_pick, _raw_pick)
    _callout_scope = (
        list(snapshot.track_progress)
        if _active_tp == "ALL"
        else [tp for tp in snapshot.track_progress if tp.track == _active_tp]
    )
    _track_rows = [
        {
            "track": _short_track(tp.track),
            "alerts": tp.total_alerts,
            "mature_30": f"{tp.mature_n}/{tp.mature_target} ({tp.mature_progress_pct}%)",
            "nyse_20": f"{tp.nyse_sessions_observed}/{tp.nyse_sessions_target}",
            "early_ok": tp.true_early_meta_trend,
            "ext_win": tp.extended_entry_winner,
            "chase_trap": tp.post_incentive_chase_trap,
            "false_alm": tp.false_alarm_noise,
            "pending": tp.pending_outcome,
            "net_bps": tp.mean_net_bps if tp.mean_net_bps is not None else "N/A",
            "r_mult": tp.mean_r_multiple if tp.mean_r_multiple is not None else "N/A",
            "real_sip": tp.real_sip_verified,
            "dsr": f"{tp.dsr_value:.2f}" if tp.dsr_value is not None else "N/A",
            "clearance": tp.promotion_clearance_status,
            "gate": tp.promotion_gate_status,
        }
        for tp in _callout_scope
    ]
    _track_summary_df = pl.DataFrame(_track_rows)
    _sip_scope_ok = bool(_callout_scope) and all(tp.real_sip_verified for tp in _callout_scope)

    _cleared_tracks = [
        tp.track
        for tp in _callout_scope
        if tp.promotion_clearance_status == "PAPER_PROMOTION_ELIGIBLE"
    ]
    _ab_tracks = [
        tp.track
        for tp in _callout_scope
        if tp.promotion_gate_status == "ELIGIBLE_FOR_AB_EVALUATION"
    ]
    _shadow_tracks = [
        tp.track
        for tp in _callout_scope
        if tp.promotion_clearance_status != "PAPER_PROMOTION_ELIGIBLE"
    ]
    if _cleared_tracks and not _shadow_tracks:
        _gate_txt = (
            f"PROMOTION CLEARED (PAPER_PROMOTION_ELIGIBLE | real_sip_verified={_sip_scope_ok}) for "
            + ", ".join(_cleared_tracks)
            + ": >=30 mature real-SIP outcomes, >=20 NYSE sessions, coverage>=0.60, "
            "net_bps>0, obj>0, CPCV PBO<0.50, and DSR>=0.95."
        )
        _gate_kind = "success"
    elif _cleared_tracks:
        _gate_txt = (
            f"PARTIAL CLEARANCE (real_sip_verified={_sip_scope_ok}) — CLEARED: "
            + ", ".join(_cleared_tracks)
            + " | PAPER_SHADOW_ONLY: "
            + ", ".join(_shadow_tracks)
        )
        _gate_kind = "warn"
    elif _ab_tracks:
        _gate_txt = (
            f"RESEARCH A/B ELIGIBLE ONLY (PAPER_SHADOW_ONLY | "
            f"real_sip_verified={_sip_scope_ok}) for "
            + ", ".join(_ab_tracks)
            + ": threshold mutation stays locked until real-SIP + DSR>=0.95."
        )
        _gate_kind = "warn"
    else:
        _gate_txt = (
            f"PROMOTION GATE FAIL-CLOSED (INSUFFICIENT_SAMPLE | "
            f"real_sip_verified={_sip_scope_ok}):\n"
            "Threshold mutation stays locked until >=30 mature real-SIP outcomes,\n"
            ">=20 NYSE sessions, coverage>=0.60, net_bps>0, obj>0, CPCV PBO<0.50, and DSR>=0.95."
        )
        _gate_kind = "warn"
    _gate_callout = mo.callout(mo.plain_text(_gate_txt), kind=_gate_kind)

    _view2_parts = [
        _gate_callout,
        mo.plain_text("Per-Track Post-Alert Outcomes & Promotion-Gate Progress"),
        mo.ui.table(
            _track_summary_df,
            selection=None,
            pagination=False,
            wrapped_columns=["track", "mature_30", "gate"],
            column_widths={
                "track": 84,
                "alerts": 50,
                "mature_30": 88,
                "nyse_20": 62,
                "early_ok": 60,
                "chase_trap": 66,
                "false_alm": 60,
                "pending": 58,
                "net_bps": 64,
                "r_mult": 54,
                "gate": 124,
            },
        ),
        mo.plain_text("Optuna Walk-Forward / CPCV PBO Calibration & Falsification Status"),
        (
            mo.ui.table(
                snapshot.optuna_cpcv_df,
                selection=None,
                pagination=False,
                wrapped_columns=["study", "mode", "verdict"],
                column_widths={
                    "study": 135,
                    "mode": 100,
                    "verdict": 95,
                    "folds": 52,
                    "baseline_net_bps": 88,
                    "optuna_net_bps": 88,
                    "optuna_pf": 72,
                    "max_dd_bps": 78,
                    "falsification_passed": 82,
                },
            )
            if snapshot.optuna_cpcv_df.height > 0
            else mo.callout(
                mo.plain_text(
                    "No Optuna/CPCV summary found in TIER0_DATA_ROOT\n"
                    "(expected w28_optuna_e2e_summary.json or sim_prewall_audit.duckdb)."
                ),
                kind="info",
            )
        ),
        mo.plain_text("Graded Post-Alert Records (Filtered by Active Track / Symbol)"),
    ]
    _rec_df = snapshot.post_alert_records_df
    if _rec_df.height > 0:
        if str(track_picker.value) != "ALL":
            _rec_df = _rec_df.filter(pl.col("track") == str(track_picker.value))
        _q = str(symbol_search.value).strip().upper()
        if _q:
            _rec_df = _rec_df.filter(pl.col("symbol").str.contains(_q, literal=True))
    if _rec_df.height > 0:
        _rec_disp = _rec_df.select(
            pl.col("symbol"),
            pl.when(pl.col("track") == TRACK_1_TECHNICAL_SECTOR_MID_LARGE)
            .then(pl.lit("T1"))
            .otherwise(pl.lit("T2"))
            .alias("trk"),
            pl.col("side"),
            pl.col("classification"),
            pl.col("entry_price").alias("entry"),
            pl.col("net_bps").round(1),
            pl.col("r_multiple").round(2).alias("r_mult"),
            pl.col("lossless_tier").alias("tier"),
        )
        _view2_parts.append(
            mo.ui.table(
                _rec_disp,
                selection=None,
                pagination=True,
                page_size=10,
                wrapped_columns=["classification", "tier"],
                column_widths={
                    "symbol": 68,
                    "trk": 42,
                    "side": 56,
                    "classification": 165,
                    "entry": 72,
                    "net_bps": 68,
                    "r_mult": 62,
                    "tier": 135,
                },
            )
        )
    else:
        _view2_parts.append(
            mo.callout(
                mo.plain_text("No graded post-alert records match current filters."),
                kind="info",
            )
        )
    view2_body = mo.vstack(_view2_parts, gap=0.6)

    # ── View 3: Tiered Lossless Symbol Auto-Handle & Safety Telemetry ─────────
    _safety = snapshot.safety
    from datetime import UTC as _UTC3
    from datetime import datetime as _dt3

    _v3_exp_dt = None
    if _safety.protection_expires_at_utc:
        try:
            _v3_exp_dt = _dt3.fromisoformat(
                _safety.protection_expires_at_utc.replace("Z", "+00:00")
            ).astimezone(_UTC3)
        except ValueError:
            _v3_exp_dt = None
    _v3_expired = _v3_exp_dt is not None and _dt3.now(_UTC3) >= _v3_exp_dt
    _safety_rows = pl.DataFrame(
        [
            {"invariant": "paper_only", "value": str(_safety.paper_only), "authority": "Immutable"},
            {
                "invariant": "live_execution_enabled",
                "value": str(_safety.live_execution_enabled),
                "authority": "Fail-closed default",
            },
            {
                "invariant": "semi_auto_confirmed",
                "value": str(_safety.semi_auto_confirmed),
                "authority": "Staging lock",
            },
            {
                "invariant": "order_eligible",
                "value": str(_safety.order_eligible),
                "authority": "Advisory boundary",
            },
            {
                "invariant": "mac_broker_ports",
                "value": str(_safety.mac_broker_ports),
                "authority": "Workstation charter",
            },
            {
                "invariant": "risk.py SHA-256",
                "value": _safety.risk_kernel_sha256[:24] + "...",
                "authority": "tier0_sota.risk (verified)",
            },
            {
                "invariant": "unprotected_shares",
                "value": (
                    "EXPIRED (STALE COVERAGE)"
                    if _v3_expired
                    else (
                        str(_safety.unprotected_shares_count)
                        if _safety.protection_verified
                        and _safety.unprotected_shares_count is not None
                        else (
                            f"{_safety.unprotected_shares_count} (UNVERIFIED)"
                            if _safety.unprotected_shares_count is not None
                            and _safety.unprotected_shares_count > 0
                            else "UNVERIFIED (NO DATA)"
                        )
                    )
                ),
                "authority": "100% native-stop coverage",
            },
            {
                "invariant": "staged_presets_db (observed != local_ctrl)",
                "value": (
                    (
                        f"total={_safety.staged_presets_total} | "
                        f"true={_safety.staged_semi_auto_confirmed_true} | "
                        f"null={_safety.staged_semi_auto_confirmed_null}"
                    )
                    if _safety.tv_audit_db_present
                    else "UNAVAILABLE (DB absent)"
                ),
                "authority": "tv_half_auto_audit.duckdb",
            },
        ]
    )
    _tier_df = snapshot.lossless_tier_df
    if _tier_df.height > 0 and str(track_picker.value) != "ALL":
        _tier_df = _tier_df.filter(pl.col("track") == str(track_picker.value))
    if _tier_df.height > 0:
        _tier_disp = _tier_df.select(
            pl.col("symbol"),
            pl.when(pl.col("track") == TRACK_1_TECHNICAL_SECTOR_MID_LARGE)
            .then(pl.lit("T1"))
            .otherwise(pl.lit("T2"))
            .alias("trk"),
            pl.col("side"),
            pl.col("session"),
            pl.col("entry_r612").alias("entry"),
            pl.col("capped_stop_r612").alias("stop"),
            pl.col("collared_limit_r612").alias("limit"),
            pl.col("stop_dist_pct").alias("dist"),
            pl.col("order_mode").alias("mode"),
        )
        _tier_widget = mo.ui.table(
            _tier_disp,
            selection=None,
            pagination=True,
            page_size=10,
            wrapped_columns=["session", "dist", "mode"],
            column_widths={
                "symbol": 65,
                "trk": 40,
                "side": 54,
                "session": 82,
                "entry": 72,
                "stop": 72,
                "limit": 72,
                "dist": 82,
                "mode": 175,
            },
        )
    else:
        _tier_widget = mo.callout(
            mo.plain_text(
                "No active symbols available for Rule-612 preview.\n"
                "Load a movers or paper-farm manifest under TIER0_DATA_ROOT."
            ),
            kind="info",
        )
    view3_body = mo.vstack(
        [
            mo.plain_text(
                "Per-Symbol Read-Only Rule-612 Stop & Collar Preview\n"
                "(100% delegated to immutable src/tier0_sota/risk.py & tier0_sota.engine)."
            ),
            _tier_widget,
            mo.plain_text("Immutable Safety Locks & Native-Stop Protection Audit"),
            mo.ui.table(
                _safety_rows,
                selection=None,
                pagination=False,
                wrapped_columns=["invariant", "value", "authority"],
                column_widths={
                    "invariant": 190,
                    "value": 225,
                    "authority": 265,
                },
            ),
        ],
        gap=0.6,
    )

    # ── View 4: Pure-Upstream TV Indicator Catalog & Admitted ta/14 Parity ────
    _pine = snapshot.pine_companion
    _pine_verified = (
        _pine.passes_v2_contract
        and _pine.loc > 0
        and _pine.admitted_ta_pin == "TradingView/ta/14"
        and _pine.cdp_token_count == 0
        and _pine.custom_block_count == 0
    )
    _loc_red_pct = round((1.0 - (_pine.loc / 2771.0)) * 100.0, 1) if _pine_verified else None
    _view4_header = (
        f"Active Pure-Upstream TradingView Pine v6 Companion "
        f"({_pine.loc} LOC, {_pine.plot_slots}/{_pine.max_plot_slots} slots, "
        f"{_pine.admitted_ta_pin}, #462)\n"
        f"Institutional 2-Pane (>={_pine.min_price_pane_height_pct}% Candles, "
        f"<={_pine.max_lower_subpanes} Volume delta sub-pane | "
        f"i_show_card={str(not _pine.show_card_default_false).lower()} | "
        f"i_plot_vwap={str(not _pine.plot_vwap_default_false).lower()} | "
        f"clean_status_line={_pine.clean_status_line})"
        if _pine_verified
        else (
            "UNAVAILABLE / AUDIT_DRIFT — Pure-Upstream TradingView Pine v6 Companion\n"
            "(Companion script or upstream-map.toml failed strict fail-closed audit; "
            "static contract unverified)"
        )
    )
    view4_body = mo.vstack(
        [
            mo.plain_text(_view4_header),
            mo.ui.table(
                snapshot.tv_upstream_catalog_df,
                selection=None,
                pagination=False,
                wrapped_columns=["component", "kind", "status", "license", "pane_role", "notes"],
                column_widths={
                    "component": 145,
                    "kind": 92,
                    "status": 118,
                    "license": 86,
                    "pane_role": 182,
                    "notes": 192,
                },
            ),
            mo.plain_text(
                "TradingView Upstream Library Admission Status "
                "(ta/14, RelativeValue/3 & PineCoders/Time/5)\n"
                "(Derived live from upstream-map.toml per ADR-0055; fail-closed on drift)"
            ),
            mo.ui.table(
                snapshot.ta14_upgrade_diff_df,
                selection=None,
                pagination=False,
                wrapped_columns=[
                    "library",
                    "current_pin",
                    "target_upgrade",
                    "delta_summary",
                    "migration_gate",
                    "verification_required",
                ],
                column_widths={
                    "library": 130,
                    "current_pin": 115,
                    "target_upgrade": 112,
                    "delta_summary": 172,
                    "migration_gate": 128,
                    "verification_required": 165,
                },
            ),
        ],
        gap=0.6,
    )

    # ── View 5: Midpoint Shadow & Direct-Upstream Convergence Scoreboard ──────
    _ms = snapshot.midpoint_shadow
    _feed_caption = (
        f"Source: {_ms.live_feed_source} | Events: {_ms.live_events_total} "
        f"(T1 blk={_ms.live_track1_blocked_n}, T2 eval={_ms.live_track2_evaluated_n})"
        if _ms.live_feed_status == "CONNECTED_READ_ONLY"
        else "Live shadow feed: UNAVAILABLE (fail-closed; OOS reference shown)"
    )
    _shadow_banner = mo.callout(
        mo.plain_text(
            f"EXECUTION ASYMMETRY & MIDPOINT SHADOW ({_ms.promotion_verdict})\n"
            f"Track 1: {_ms.track1_execution_policy} | "
            f"Track 2: {_ms.track2_policy_id} (opt-in shadow)\n"
            f"paper_only={_ms.paper_only} | order_eligible={_ms.order_eligible} | "
            f"{_feed_caption}"
        ),
        kind="warn",
    )
    _shadow_stats = mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        value="T1 FORBIDDEN",
                        label="Track 1 Passive Entry",
                        caption="TRACK1_PASSIVE_ENTRY_FORBIDDEN | Aggressive-only",
                        bordered=True,
                    ),
                    mo.stat(
                        value=f"+{_ms.oos_paired_lift_bps:.2f} bps",
                        label="Track 2 E2_MID_15S + B0 OOS Lift",
                        caption=(
                            f"95% CI [+{_ms.oos_paired_lift_ci95_low_bps:.2f}, "
                            f"+{_ms.oos_paired_lift_ci95_high_bps:.2f}] | "
                            f"{_ms.oos_fill_rate_pct:.1f}% fill | "
                            f"{_ms.oos_effective_rt_cost_bps:.2f}bp RT"
                        ),
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=0.75,
            ),
            mo.hstack(
                [
                    mo.stat(
                        value=(f"2,771 -> {_pine.loc} LOC" if _pine_verified else "UNAVAILABLE"),
                        label="Direct Upstream Pine LOC (#462)",
                        caption=(
                            f"-{_loc_red_pct:.1f}% | {_pine.admitted_ta_pin} | "
                            f"2-pane (>={_pine.min_price_pane_height_pct}% candles, "
                            f"<={_pine.max_lower_subpanes} sub-pane)"
                            if _pine_verified and _loc_red_pct is not None
                            else "AUDIT_DRIFT / fail-closed (companion audit unavailable)"
                        ),
                        bordered=True,
                    ),
                    mo.stat(
                        value=(
                            f"142 -> {_pine.plot_slots} Slots" if _pine_verified else "AUDIT_DRIFT"
                        ),
                        label="Plot Slots & Institutional 2-Pane",
                        caption=(
                            f"i_show_card={str(not _pine.show_card_default_false).lower()} | "
                            f"i_plot_vwap={str(not _pine.plot_vwap_default_false).lower()} | "
                            f"clean_status={_pine.clean_status_line} | 0 static CDP tokens"
                            if _pine_verified
                            else "Layout & companion flags UNVERIFIED (fail-closed)"
                        ),
                        bordered=True,
                    ),
                ],
                widths="equal",
                gap=0.75,
            ),
        ],
        gap=0.75,
    )
    view5_body = mo.vstack(
        [
            _shadow_banner,
            _shadow_stats,
            mo.plain_text(
                "Track 1 vs Track 2 Execution Asymmetry & W39D Midpoint Shadow Telemetry\n"
                "(Pre-registered E2_MID_15S + B0 OOS baseline + fail-closed live feed)"
            ),
            mo.ui.table(
                snapshot.midpoint_shadow_df,
                selection=None,
                pagination=False,
                wrapped_columns=["policy", "oos_reference", "live_shadow_feed", "verdict"],
                column_widths={
                    "track": 95,
                    "policy": 225,
                    "oos_reference": 185,
                    "live_shadow_feed": 125,
                    "verdict": 100,
                },
            ),
            mo.plain_text(
                "Direct SOTA Upstream Legacy Retirement & Institutional 2-Pane Scoreboard (#462)\n"
                + (
                    f"(22->0 custom blocks | 0 static CDP tokens | {_pine.admitted_ta_pin} | "
                    f"{_pine.loc} LOC)"
                    if _pine_verified
                    else "(Custom blocks & CDP verification: UNVERIFIED / AUDIT_DRIFT)"
                )
            ),
            mo.ui.table(
                snapshot.upstream_retirement_scoreboard_df,
                selection=None,
                pagination=False,
                wrapped_columns=[
                    "surface",
                    "legacy_main",
                    "direct_upstream_target",
                    "reduction_delta",
                    "status",
                ],
                column_widths={
                    "surface": 175,
                    "legacy_main": 140,
                    "direct_upstream_target": 170,
                    "reduction_delta": 140,
                    "status": 110,
                },
            ),
        ],
        gap=0.6,
    )

    tabs = mo.ui.tabs(
        {
            "Universe Ranker": view1_body,
            "After-Alert & Gate": view2_body,
            "Rule-612 & Safety": view3_body,
            "TV Upstream / ta14": view4_body,
            "Midpoint & Upstream": view5_body,
        }
    )
    mo.output.replace(tabs)
    return


if __name__ == "__main__":
    app.run()
