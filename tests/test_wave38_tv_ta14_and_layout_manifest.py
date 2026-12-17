"""Offline deterministic & -O tests for Wave 38C TradingView ta/14 V2 & Layout Manifest."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tier0_sota import risk as risk_kernel
from tier0_sota.tv import tv_indicator_layout_manifest as mf

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_PINE_PATH = REPO_ROOT / mf.V2_COMPANION_REL_PATH
MANIFEST_SRC_PATH = REPO_ROOT / "src" / "tier0_sota" / "tv" / "tv_indicator_layout_manifest.py"


def _resolve_pinescript_mcp_catalog() -> Path | None:
    env_path = os.environ.get("TIER0_PINE_V6_FUNCTIONS_JSON", "").strip()
    if env_path:
        p = Path(env_path)
        return p if p.is_file() else None
    uvx_bin = shutil.which("uvx")
    if uvx_bin is None:
        return None
    resolver = (
        "import pathlib, pinescript_mcp; "
        "p = pathlib.Path(pinescript_mcp.__file__).parent; "
        "print(p / 'docs' / 'reference' / 'pine_v6_functions.json')"
    )
    proc = subprocess.run(
        [uvx_bin, "--offline", "--from", "pinescript-mcp==0.7.7", "python", "-c", resolver],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        cand = Path(proc.stdout.strip().splitlines()[-1])
        if cand.is_file():
            return cand
    return None


def test_v2_pine_companion_loc_slots_imports_causality_and_alerts() -> None:
    """Verify V2 ta/14 companion passes <150 LOC, <=16/64 slots, imports, and causality."""
    audit = mf.audit_pure_upstream_pine_script(V2_PINE_PATH, REPO_ROOT)

    assert audit.is_pine_v6 is True
    assert audit.loc < mf.V2_COMPANION_MAX_LOC, f"Expected <150 LOC, got {audit.loc}"
    assert audit.plot_slots <= mf.V2_COMPANION_MAX_PLOT_SLOTS
    assert audit.plot_slots <= mf.TV_HARD_PLOT_SLOT_LIMIT
    assert audit.request_calls <= 2
    assert set(audit.imports_found) == {
        "TradingView/ta/14",
        "TradingView/TechnicalRating/3",
        "TradingView/RelativeValue/3",
        "PineCoders/Time/5",
    }
    assert set(audit.admitted_on_main_imports) == {
        "TradingView/ta/14",
        "TradingView/TechnicalRating/3",
        "TradingView/RelativeValue/3",
        "PineCoders/Time/5",
    }
    assert audit.gated_upgrade_imports == ()
    assert audit.unused_imports == ()
    assert audit.unverified_imports == ()
    assert audit.unverified_library_calls == ()
    assert audit.missing_screener_columns == ()
    assert len(audit.screener_plot_titles) == 5
    assert audit.has_lookahead_on is False
    assert audit.has_1t_tick_request is False
    assert audit.has_varip is False
    assert audit.has_barstate_isconfirmed is True
    assert audit.has_two_index_htf_idiom is True
    assert audit.mtf_delays_ignition is False
    assert audit.show_card_default_false is True
    assert audit.plot_vwap_default_false is True
    assert audit.clean_status_line is True
    assert audit.has_duplicated_risk_math is False
    assert audit.has_hand_rolled_clock is False
    assert audit.alertcondition_count == 3
    assert audit.passes_v2_contract is True

    # Verify all 3 display-only alertcondition JSON payloads parse cleanly with fail-closed locks
    raw_src = V2_PINE_PATH.read_text(encoding="utf-8")
    alert_msgs = re.findall(r'alertcondition\([^\n]*message="((?:\\.|[^"\\])*)"\)', raw_src)
    assert len(alert_msgs) == 3
    for raw_msg in alert_msgs:
        unescaped = raw_msg.replace('\\"', '"')
        rendered = unescaped.replace("{{ticker}}", "NVDA").replace("{{close}}", "142.50")
        payload = json.loads(rendered)
        assert payload["schema_version"] == "tier0.tv-display-alert.v1"
        assert payload["bar_confirmed"] is True
        assert payload["qty"] == 1
        assert payload["paper_only"] is True
        assert payload["semi_auto_confirmed"] is False
        assert payload["order_eligible"] is False


def test_pinescript_mcp_077_static_parse_on_v2_pine() -> None:
    """Validate every namespaced Pine v6 built-in in V2 companion via MIT pinescript-mcp==0.7.7."""
    catalog_path = _resolve_pinescript_mcp_catalog()
    if catalog_path is None:
        pytest.skip("MIT pinescript-mcp==0.7.7 offline catalog unavailable in this environment")
    raw_src = V2_PINE_PATH.read_text(encoding="utf-8")
    unknown_builtins = mf.validate_pine_builtins_against_catalog(raw_src, catalog_path)
    assert unknown_builtins == [], f"Unknown Pine v6 built-in calls: {unknown_builtins}"


def test_actual_admitted_vs_gated_target_admission_separation(tmp_path: Path) -> None:
    """Verify admitted ta/14+ta/10 set on main AND gated separation on pre-bump manifests."""
    manifest = mf.build_tv_indicator_layout_manifest(repo_root=REPO_ROOT)

    admitted_ids = {e.library_id for e in manifest.actual_admitted_on_main}
    gated_ids = {e.library_id for e in manifest.gated_v2_upgrade_targets}

    assert admitted_ids == {
        "TradingView/ta/10",
        "TradingView/TechnicalRating/3",
        "TradingView/ta/14",
        "TradingView/RelativeValue/3",
        "PineCoders/Time/5",
    }
    assert gated_ids == set()
    assert all(e.admitted_in_repo_upstream_map is True for e in manifest.actual_admitted_on_main)

    # Pre-bump upstream-map.toml still classifies ta/14, RelativeValue/3, Time/5 as GATED
    pre_bump_root = tmp_path / "pre_bump"
    pre_bump_root.mkdir()
    (pre_bump_root / "upstream-map.toml").write_text(
        "[official_upstream_org_audit]\n"
        'tradingview_active_admitted = ["TradingView/ta/10", "TradingView/TechnicalRating/3"]\n',
        encoding="utf-8",
    )
    pre_bump_admitted = mf.load_admitted_tv_libraries(pre_bump_root)
    assert (
        mf.classify_library_admission("TradingView/ta/10", pre_bump_admitted) == "ADMITTED_ON_MAIN"
    )
    for lib_id in ("TradingView/ta/14", "TradingView/RelativeValue/3", "PineCoders/Time/5"):
        assert (
            mf.classify_library_admission(lib_id, pre_bump_admitted)
            == "GATED_PENDING_UPSTREAM_MAP_BUMP"
        )

    # Banned / nonexistent libraries are rejected fail-closed
    admitted_set = mf.load_admitted_tv_libraries(REPO_ROOT)
    for bad_lib in (
        "TradingView/PineSeeds",
        "TradingView/VisibleChart/4",
        "TradingView/Time/5",
        "TradingView/Strategy/3",
        "RandomUser/FakeLib/1",
    ):
        with pytest.raises(mf.UpstreamMapAdmissionError):
            mf.classify_library_admission(bad_lib, admitted_set)

    # Missing upstream-map.toml raises fail-closed
    with pytest.raises(mf.UpstreamMapAdmissionError, match="Missing upstream-map.toml"):
        mf.load_admitted_tv_libraries(tmp_path)


def test_track1_and_track2_layouts_zero_custom_indicators_and_screener_parity() -> None:
    """Track 1 and Track 2 layouts use zero custom indicators and match 5 Screener plots."""
    manifest = mf.build_tv_indicator_layout_manifest(repo_root=REPO_ROOT)

    gov = manifest.governance
    assert gov.paper_only is True
    assert gov.live_execution_enabled is False
    assert gov.semi_auto_confirmed is False
    assert gov.order_eligible is False
    assert gov.mac_broker_ports == 0
    assert gov.zero_cdp_9223 is True
    assert gov.risk_kernel_sha256 == mf.EXPECTED_RISK_KERNEL_SHA256

    rc = manifest.readability_contract
    assert rc.min_price_pane_height_pct == 65
    assert rc.max_lower_subpanes == 1
    assert rc.allowed_lower_subpane_studies == ("STD;Volume%1Delta",)
    assert set(rc.forbidden_lower_subpane_studies) == {
        "STD;Technical%1Ratings",
        "STD;Relative%1Volume%1at%1Time",
    }
    assert rc.svp_placement == "right" and rc.svp_max_width_pct == 20
    assert rc.native_volume_pane_0_overlay is True
    assert rc.native_volume_max_height_pct == 20
    assert rc.companion_show_card_default is False
    assert rc.companion_plot_vwap_default is False
    assert rc.collapse_idle_trading_panel is True
    assert rc.right_sidebar_default == "tier0_sota_rth_movers_live_watchlist"
    assert rc.mandatory_pixel_level_cv_readability_gate is True

    tracks = {t.track: t for t in manifest.track_layouts}
    assert set(tracks) == {
        mf.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        mf.TRACK_2_SMALL_CAP_EARLY_EXTREME,
    }
    for layout in manifest.track_layouts:
        assert layout.custom_indicators_count == 0
        assert layout.companion_admission_gate == "ADMITTED_ON_MAIN"
        assert layout.min_price_pane_height_pct == 65
        assert layout.max_lower_subpanes == 1
        assert set(layout.data_window_only_studies) == {
            "STD;Relative%1Volume%1at%1Time",
            "STD;Technical%1Ratings",
        }
        assert set(layout.forbidden_lower_subpane_studies) == {
            "STD;Relative%1Volume%1at%1Time",
            "STD;Technical%1Ratings",
        }
        assert layout.workspace_hygiene["trading_panel_default"] == "collapsed_idle_paper_only"
        assert (
            layout.workspace_hygiene["right_sidebar_default"]
            == "tier0_sota_rth_movers_live_watchlist"
        )
        pane0_ids = {p.indicator_id for p in layout.panes if p.pane_index == 0}
        pane1_ids = [p.indicator_id for p in layout.panes if p.pane_index == 1]
        assert pane0_ids == {
            "STD;VWAP",
            "Session Volume Profile (SVP)",
            "STD;Volume",
            mf.V2_COMPANION_REL_PATH,
        }
        assert pane1_ids == ["STD;Volume%1Delta"]
        svp_pane = next(p for p in layout.panes if p.indicator_id == "Session Volume Profile (SVP)")
        assert svp_pane.parameters["placement"] == "right"
        assert int(svp_pane.parameters["width_pct"]) <= 20
        comp_pane = next(p for p in layout.panes if p.indicator_id == mf.V2_COMPANION_REL_PATH)
        assert comp_pane.custom_plot_slots == manifest.v2_companion_audit.plot_slots
        assert comp_pane.parameters["i_show_card"] == "false"
        assert comp_pane.parameters["i_plot_vwap"] == "false"
        mf.validate_track_layout_readability(layout)

    # Negative fail-closed tests: lagging Technicals or brick-wall RelVol rejected on Pane 0 & 1.
    base_layout = manifest.track_layouts[0]
    for bad_pane_idx in (0, 1):
        for bad_study_id in ("STD;Technical%1Ratings", "STD;Relative%1Volume%1at%1Time"):
            cluttered = base_layout.model_copy(
                update={
                    "panes": (
                        *base_layout.panes,
                        mf.TvPaneIndicatorSpec(
                            pane_index=bad_pane_idx,
                            pane_name=f"Forbidden Pane {bad_pane_idx} Study",
                            indicator_id=bad_study_id,
                            source_kind="OFFICIAL_TV_BUILTIN",
                            custom_plot_slots=0,
                            parameters={},
                            role="Forbidden on 1s/1m execution chart",
                            causal_guarantee="test",
                        ),
                    )
                }
            )
            with pytest.raises(
                mf.LayoutReadabilityContractError, match="forbidden lagging/brick-wall"
            ):
                mf.validate_track_layout_readability(cluttered)

    # Duplicate STD;Volume%1Delta on Pane 1 rejected fail-closed (strictly 1 lower study).
    dup_delta = base_layout.model_copy(
        update={
            "panes": (
                *base_layout.panes,
                mf.TvPaneIndicatorSpec(
                    pane_index=1,
                    pane_name="Duplicate Volume Delta",
                    indicator_id="STD;Volume%1Delta",
                    source_kind="OFFICIAL_TV_BUILTIN",
                    custom_plot_slots=0,
                    parameters={"cumulative_period": "1D"},
                    role="Duplicate lower sub-pane study",
                    causal_guarantee="test",
                ),
            )
        }
    )
    with pytest.raises(
        mf.LayoutReadabilityContractError, match="expected strictly 1 Pane 1 STD;Volume%1Delta"
    ):
        mf.validate_track_layout_readability(dup_delta)

    # Oversized, zero/negative, missing, or non-integer STD;Volume height_pct rejected fail-closed.
    for bad_vol_params, expected_err in (
        ({"placement": "pane_0_bottom_overlay", "height_pct": "60"}, "exceeds <= 20% cap"),
        ({"placement": "pane_0_bottom_overlay", "height_pct": "0"}, "exceeds <= 20% cap"),
        ({"placement": "pane_0_bottom_overlay"}, "exceeds <= 20% cap"),
        ({"placement": "pane_0_bottom_overlay", "height_pct": "tall"}, "invalid STD;Volume"),
    ):
        bad_vol_panes = tuple(
            p.model_copy(update={"parameters": bad_vol_params})
            if p.indicator_id == "STD;Volume"
            else p
            for p in base_layout.panes
        )
        with pytest.raises(mf.LayoutReadabilityContractError, match=expected_err):
            mf.validate_track_layout_readability(
                base_layout.model_copy(update={"panes": bad_vol_panes})
            )

    # Disallowed arbitrary study sneaked onto Pane 0 rejected fail-closed.
    extra_pane0 = base_layout.model_copy(
        update={
            "panes": (
                *base_layout.panes,
                mf.TvPaneIndicatorSpec(
                    pane_index=0,
                    pane_name="Extra Pane 0 Clutter",
                    indicator_id="STD;Bollinger_Bands",
                    source_kind="OFFICIAL_TV_BUILTIN",
                    custom_plot_slots=0,
                    parameters={},
                    role="Unapproved Pane 0 overlay",
                    causal_guarantee="test",
                ),
            )
        }
    )
    with pytest.raises(mf.LayoutReadabilityContractError, match="disallowed extra Pane 0 study"):
        mf.validate_track_layout_readability(extra_pane0)

    contract_titles = [c.plot_title for c in manifest.screener_columns]
    assert contract_titles == [
        "T0_TA14_EARLY_TURN_SIG",
        "T0_TA14_VOL_DELTA",
        "T0_TA14_RVOL_BURST",
        "T0_TA14_VWAP_Z_DIST",
        "T0_TA14_TRACK_BADGE",
    ]
    assert list(manifest.v2_companion_audit.screener_plot_titles) == contract_titles


def test_auditor_catches_pine_regressions_fail_closed(tmp_path: Path) -> None:
    """Static Pine auditor rejects unused imports, lookahead_on, 1T, risk math, and overflow."""
    bad_pine = tmp_path / "bad_companion.pine"
    bad_pine.write_text(
        "\n".join(
            [
                "//@version=6",
                'indicator("Bad")',
                "import TradingView/ta/14 as tvta",
                "import TradingView/VisibleChart/4 as vc",
                "varip int ticks = 0",
                (
                    'x = request.security(syminfo.tickerid, "1T", close, '
                    "lookahead=barmerge.lookahead_on)"
                ),
                "hard_stop = close * 0.98",
                'plot(x, title="ONLY_ONE", display=display.data_window)',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res = mf.audit_pure_upstream_pine_script(bad_pine, REPO_ROOT)
    assert res.passes_v2_contract is False
    assert "TradingView/ta/14 as tvta" in res.unused_imports
    assert "TradingView/VisibleChart/4" in res.unverified_imports
    assert res.has_lookahead_on is True
    assert res.has_1t_tick_request is True
    assert res.has_varip is True
    assert res.has_duplicated_risk_math is True
    assert len(res.missing_screener_columns) == 5

    # Unverified function call on a valid library is caught fail-closed
    bad_call_pine = tmp_path / "bad_call.pine"
    bad_call_pine.write_text(
        "\n".join(
            [
                "//@version=6",
                'indicator("BadCall")',
                "import TradingView/ta/14 as tvta",
                "y = tvta.hallucinatedMagic(close, 10)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_call = mf.audit_pure_upstream_pine_script(bad_call_pine, REPO_ROOT)
    assert res_call.passes_v2_contract is False
    assert res_call.unverified_library_calls == ("TradingView/ta/14.hallucinatedMagic",)

    # Lagging MTF / SuperTrend / TechnicalRating hard-gate inside raw_ign_long fails closed
    lagging_mtf_pine = tmp_path / "lagging_mtf.pine"
    lagging_mtf_pine.write_text(
        V2_PINE_PATH.read_text(encoding="utf-8").replace(
            "bool raw_ign_long    = barstate.isconfirmed",
            "bool raw_ign_long    = barstate.isconfirmed and htf_agree_long and st_dir < 0",
            1,
        ),
        encoding="utf-8",
    )
    res_mtf = mf.audit_pure_upstream_pine_script(lagging_mtf_pine, REPO_ROOT)
    assert res_mtf.mtf_delays_ignition is True
    assert res_mtf.passes_v2_contract is False

    # Default overlay card (i_show_card=true) or duplicate VWAP (i_plot_vwap=true) fails closed
    card_on_pine = tmp_path / "card_on.pine"
    card_on_pine.write_text(
        V2_PINE_PATH.read_text(encoding="utf-8").replace(
            "i_show_card     = input.bool(false,",
            "i_show_card     = input.bool(true,",
            1,
        ),
        encoding="utf-8",
    )
    res_card = mf.audit_pure_upstream_pine_script(card_on_pine, REPO_ROOT)
    assert res_card.show_card_default_false is False
    assert res_card.passes_v2_contract is False

    dup_vwap_pine = tmp_path / "dup_vwap.pine"
    dup_vwap_pine.write_text(
        V2_PINE_PATH.read_text(encoding="utf-8").replace(
            "i_plot_vwap     = input.bool(false,",
            "i_plot_vwap     = input.bool(true,",
            1,
        ),
        encoding="utf-8",
    )
    res_vwap = mf.audit_pure_upstream_pine_script(dup_vwap_pine, REPO_ROOT)
    assert res_vwap.plot_vwap_default_false is False
    assert res_vwap.passes_v2_contract is False

    # Trailing 0.0000 status-line clutter on plotshape() or display.status_line fails closed
    noisy_legend_pine = tmp_path / "noisy_legend.pine"
    noisy_legend_pine.write_text(
        V2_PINE_PATH.read_text(encoding="utf-8").replace(
            ", display=display.pane + display.data_window)",
            ")",
            1,
        ),
        encoding="utf-8",
    )
    res_noisy = mf.audit_pure_upstream_pine_script(noisy_legend_pine, REPO_ROOT)
    assert res_noisy.clean_status_line is False
    assert res_noisy.passes_v2_contract is False

    # Root AGENTS.md and REVIEW.md encode Real SOTA Substance Over Name-Only Compliance
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    review_md = (REPO_ROOT / "REVIEW.md").read_text(encoding="utf-8")
    assert "Substance>Name" in agents_md
    assert len(agents_md) <= 1600
    assert "### 8. Real SOTA Substance Over Name-Only Compliance" in review_md


def test_risk_kernel_tamper_blocks_manifest_and_zero_asserts_in_src(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero asserts in src/ (-O safe) and fail-closed risk.py SHA-256 tamper block."""
    src_text = MANIFEST_SRC_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename=str(MANIFEST_SRC_PATH))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    fake_risk = tmp_path / "risk.py"
    fake_risk.write_text("# tampered\n", encoding="utf-8")
    monkeypatch.setattr(risk_kernel, "__file__", str(fake_risk))
    with pytest.raises(mf.RiskKernelImmutabilityError, match="SHA-256 mismatch"):
        mf.build_tv_indicator_layout_manifest(repo_root=REPO_ROOT)
