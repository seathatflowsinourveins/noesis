"""Wave 61 regression tests for pure-upstream Pine v6 `timeframe.isticks` runtime guards."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PINE_PATH = REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"

_TF_SECONDS: dict[str, int | None] = {
    "1T": None,
    "10T": None,
    "100T": None,
    "1000T": None,
    "1S": 1,
    "5S": 5,
    "1": 60,
    "5": 300,
    "15": 900,
    "60": 3600,
    "1D": 86400,
    "1W": 604800,
}


def _statements() -> list[str]:
    """Compare this companion's top-level statements, including their indented bodies."""
    code = re.sub(
        r""""(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|//[^\n]*""",
        lambda m: "" if m[0].startswith("//") else '""',
        PINE_PATH.read_text(encoding="utf-8"),
    )
    assert not re.search(r"""["']""", code.replace('""', "")), "unclosed string"
    # Include indented continuations and guarded calls in the same comparison as their guard.
    statements: list[str] = []
    for line in code.splitlines():
        if not line.strip():
            continue
        text = " ".join(line.split())
        if line[0].isspace():
            statements[-1] += " " + text
        else:
            statements.append(text)
    return statements


def _simulate_w61_pine_timeframe_guards(*, chart_tf: str, i_htf_tf: str) -> dict[str, object]:
    """Mirror the exact Pine v6 `timeframe.isticks` / `eff_htf_tf` / dynamic-request guards."""
    isticks = chart_tf.endswith("T")
    isseconds = chart_tf.endswith("S")
    isdaily = chart_tf == "1D"
    isintraday = isticks or isseconds or chart_tf.isdigit()

    ltf_delta = "1S" if isseconds else "1" if isintraday else "5" if isdaily else "60"
    request_volume_delta_called = not isticks
    cvd_val = 1250.0 if request_volume_delta_called else None

    raw_htf_arg = chart_tf if i_htf_tf == "" else i_htf_tf
    htf_sec = _TF_SECONDS[raw_htf_arg]
    safe_htf_tf = "5" if htf_sec is None else i_htf_tf
    safe_htf_sec = _TF_SECONDS[safe_htf_tf]
    chart_sec = _TF_SECONDS[chart_tf]

    if isticks:
        eff_htf_tf = safe_htf_tf
    else:
        assert safe_htf_sec is not None and chart_sec is not None
        eff_htf_tf = safe_htf_tf if safe_htf_sec >= chart_sec else chart_tf

    request_security_called = not isticks
    htf_rating = 0.35 if request_security_called else None
    mtf_size_tag = "FULL_LONG_AGREE" if htf_rating is not None else "BASE_SIZE_EARLY"
    return {
        "isticks": isticks,
        "ltf_delta": ltf_delta,
        "request_volume_delta_called": request_volume_delta_called,
        "cvd_val": cvd_val,
        "eff_htf_tf": eff_htf_tf,
        "request_security_called": request_security_called,
        "htf_rating": htf_rating,
        "mtf_size_tag": mtf_size_tag,
    }


def test_w61_pine_isticks_guards_request_volume_delta_and_request_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    raw = PINE_PATH.read_text(encoding="utf-8")
    _check_requests()
    copy = tmp_path / "companion.pine"
    monkeypatch.setitem(globals(), "PINE_PATH", copy)
    for replacement in (
        'string ltf_delta = "10T"',
        'string ltf_delta = "1" + "T"',
        'eff_htf_tf := "1"',
    ):
        with subtests.test(replacement=replacement), pytest.raises(AssertionError):
            copy.write_text(re.sub(r"^string ltf_delta = .*", replacement, raw, flags=re.MULTILINE))
            _check_requests()
    copy.write_text(
        "// harmless comment\n" + raw.replace("tvta.er(close, 10)", "tvta.er(close,10)")
    )
    _check_requests()


def _compact(lines: list[str]) -> list[str]:
    return ["".join(s.split()) for s in lines]


def _check_requests() -> None:
    raw = PINE_PATH.read_text(encoding="utf-8")
    joined = re.sub(r"""["']\s*\+\s*["']""", "", raw)
    assert not re.search(r"""["']\d+T["']""", joined)
    assert "lookahead_on" not in raw
    statements = _statements()
    assert [s for s in statements if s.startswith("import ")] == [
        "import TradingView/ta/14 as tvta",
        "import TradingView/TechnicalRating/3 as tvtr",
        "import TradingView/RelativeValue/3 as tvrv",
        "import PineCoders/Time/5 as pctime",
    ]
    calls = re.compile(
        r"\b(?:(?:request|tvta|tvtr|tvrv|pctime)\s*\.\s*\w+|requestVolumeDelta|alertcondition|alert)\s*\("
    )
    assert _compact([s for s in statements if calls.search(s)]) == _compact(
        [
            "float cum_dvol = tvrv.calcCumulativeSeries(bar_dvol, new_day, false)",
            'float avg_dvol_tod = tvrv.averageAtTime(bar_dvol, 20, "", true)',
            '[tv_cur_vol, tv_past_vol, _] = tvta.relativeVolume(20, "", true, false)',
            "float cvd_val = if not timeframe.isticks "
            '[_, _, _, tv_cvd] = tvta.requestVolumeDelta(ltf_delta, "") tv_cvd',
            "float tv_er = tvta.er(close, 10)",
            "float tv_kama = tvta.kama(close, 10, 2.0, 30.0)",
            "[tv_rating_all, _, _] = tvtr.calcRatingAll()",
            'string tv_rating_lbl = str.replace_all(tvtr.ratingStatus(tv_rating_all), "", "")',
            "f_htf_confirm() => [r_all, _, _] = tvtr.calcRatingAll() "
            "[_, st_d] = ta.supertrend(3.0, 10) "
            "[r_all[idx_htf], st_d[idx_htf], ta.roc(close, 5)[idx_htf]]",
            "[htf_rating_s, htf_st_dir_s, htf_roc_s] = if not timeframe.isticks "
            "request.security(syminfo.tickerid, eff_htf_tf, f_htf_confirm(), "
            "gaps=barmerge.gaps_off, lookahead=barmerge.lookahead_off, "
            "ignore_invalid_symbol=true)",
            "string sig_age_raw = pctime.formattedNoOfPeriods(sig_age_ms)",
            'alertcondition(early_ign_long, title="", message="")',
            'alertcondition(early_ign_short, title="", message="")',
            'alertcondition(chase_warn, title="", message="")',
        ]
    )
    assert 'stringsafe_htf_tf=na(timeframe.in_seconds(i_htf_tf))?"5":i_htf_tf' in "".join(
        raw.split()
    )
    writes = re.compile(r"(\[[\w,\s]+\]|\b\w+)\s*[:+*/%-]?=(?!=|>)")
    assert _compact(
        [
            s
            for s in statements
            if any(re.search(r"\beff_htf_tf\b", lhs) for lhs in writes.findall(s))
        ]
    ) == _compact(
        [
            "string eff_htf_tf = timeframe.isticks ? safe_htf_tf : "
            "(timeframe.in_seconds(safe_htf_tf) >= timeframe.in_seconds(timeframe.period) "
            "? safe_htf_tf : timeframe.period)"
        ]
    )
    for name in ("htf_rating", "htf_st_dir", "htf_roc"):
        assert f"float{name}=timeframe.isticks?na:{name}_s[idx_cur]" in _compact(statements)


def test_w61_timeframe_matrix_1t_1s_1m_5m_1d_and_tick_htf_inputs() -> None:
    # Tick charts (1T..1000T): zero request.* execution, safe non-tick eff_htf_tf, BASE_SIZE_EARLY.
    for tick_tf in ("1T", "10T", "100T", "1000T"):
        for htf_in in ("5", "", "1T", "10T"):
            res = _simulate_w61_pine_timeframe_guards(chart_tf=tick_tf, i_htf_tf=htf_in)
            assert res["isticks"] is True
            assert res["request_volume_delta_called"] is False
            assert res["request_security_called"] is False
            assert res["cvd_val"] is None
            assert res["eff_htf_tf"] == "5"
            assert res["mtf_size_tag"] == "BASE_SIZE_EARLY"

    # Standard charts (1S, 1, 5, 15, 1D, 1W): both requestVolumeDelta and request.security run
    # with monotonically non-lower eff_htf_tf (no lookahead) even if user enters a tick i_htf_tf.
    expected = (
        ("1S", "5", "1S", "5"),
        ("1", "5", "1", "5"),
        ("5", "5", "1", "5"),
        ("15", "5", "1", "15"),
        ("1D", "5", "5", "1D"),
        ("1W", "5", "60", "1W"),
        ("1", "10T", "1", "5"),
        ("15", "10T", "1", "15"),
    )
    for chart_tf, htf_in, exp_ltf, exp_htf in expected:
        res = _simulate_w61_pine_timeframe_guards(chart_tf=chart_tf, i_htf_tf=htf_in)
        assert res["isticks"] is False
        assert res["request_volume_delta_called"] is True
        assert res["request_security_called"] is True
        assert res["ltf_delta"] == exp_ltf
        assert res["eff_htf_tf"] == exp_htf
        eff_s = _TF_SECONDS[str(res["eff_htf_tf"])]
        chart_s = _TF_SECONDS[chart_tf]
        assert eff_s is not None and chart_s is not None and eff_s >= chart_s


def test_display_alerts_require_confirmed_bars() -> None:
    # Include both scalar and tuple writes, even inside an indented block.
    writes = re.compile(r"(\[[\w,\s]+\]|\b\w+)\s*[:+*/%-]?=(?!=|>)")
    signal = re.compile(
        r"\b(?:raw_ign_long|raw_ign_short|raw_chase_warn|early_ign_long|early_ign_short|chase_warn)\b"
    )
    assert _compact(
        [s for s in _statements() if any(signal.search(lhs) for lhs in writes.findall(s))]
    ) == _compact(
        [
            "bool raw_ign_long = barstate.isconfirmed and vwap_ready and rvol_ok and er_ok and "
            "kama_ready and cvd_long_ok and roc_long_ok and close >= vwap_val and close >= tv_kama "
            "and vwap_z <= i_chase_vwap_z",
            "bool raw_ign_short = barstate.isconfirmed and vwap_ready and rvol_ok and er_ok and "
            "kama_ready and cvd_short_ok and roc_short_ok and close <= vwap_val "
            "and close <= tv_kama and vwap_z >= -i_chase_vwap_z",
            "bool raw_chase_warn = barstate.isconfirmed and vwap_ready and rvol_ok and "
            "math.abs(vwap_z) > i_chase_vwap_z",
            "bool early_ign_long = raw_ign_long and (na(b_since_long) or b_since_long >= "
            "i_cooldown_bars - 1)",
            "bool early_ign_short = raw_ign_short and (na(b_since_short) or b_since_short >= "
            "i_cooldown_bars - 1)",
            "bool chase_warn = raw_chase_warn and (na(b_since_chase) or b_since_chase >= "
            "i_cooldown_bars - 1)",
        ]
    )
