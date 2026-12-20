"""Wave 61 regression tests for pure-upstream Pine v6 `timeframe.isticks` runtime guards."""

from __future__ import annotations

import re
from pathlib import Path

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


def _strip_comments(pine_src: str) -> str:
    return "\n".join(line.split("//", 1)[0].rstrip() for line in pine_src.splitlines())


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


def test_w61_pine_isticks_guards_request_volume_delta_and_request_security() -> None:
    raw_src = PINE_PATH.read_text(encoding="utf-8")
    stripped = _strip_comments(raw_src)
    lines = raw_src.splitlines()

    assert len(lines) == 141
    assert len(lines) < 150

    assert len(re.findall(r"\btvta\.requestVolumeDelta\s*\(", stripped)) == 1
    assert len(re.findall(r"\brequest\.security\s*\(", stripped)) == 1

    # 1. tvta.requestVolumeDelta is dynamically gated inside `if not timeframe.isticks`.
    assert re.search(
        r"float\s+cvd_val\s*=\s*if\s+not\s+timeframe\.isticks\n"
        r"\s+\[_,\s*_,\s*_,\s*tv_cvd\]\s*=\s*tvta\.requestVolumeDelta\(ltf_delta,\s*\"1D\"\)\n"
        r"\s+tv_cvd",
        stripped,
    )

    # 2. eff_htf_tf normalizes tick/chart-tick inputs and guards timeframe.in_seconds(period) == na.
    assert 'string safe_htf_tf = na(timeframe.in_seconds(i_htf_tf)) ? "5" : i_htf_tf' in stripped
    assert (
        "string eff_htf_tf  = timeframe.isticks ? safe_htf_tf : "
        "(timeframe.in_seconds(safe_htf_tf) >= timeframe.in_seconds(timeframe.period) "
        "? safe_htf_tf : timeframe.period)" in stripped
    )

    # 3. request.security is dynamically gated inside `if not timeframe.isticks` with global
    # historical-buffer indexing guarded by `timeframe.isticks ? na : ...[idx_cur]`.
    assert re.search(
        r"\[htf_rating_s,\s*htf_st_dir_s,\s*htf_roc_s\]\s*=\s*if\s+not\s+timeframe\.isticks\n"
        r"\s+request\.security\(syminfo\.tickerid,\s*eff_htf_tf,\s*f_htf_confirm\(\),",
        stripped,
    )
    for var_name, series_name in (
        ("htf_rating", "htf_rating_s"),
        ("htf_st_dir", "htf_st_dir_s"),
        ("htf_roc", "htf_roc_s"),
    ):
        assert (
            f"float {var_name}" in stripped
            and f"timeframe.isticks ? na : {series_name}[idx_cur]" in stripped
        )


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
    source = _strip_comments(PINE_PATH.read_text(encoding="utf-8"))
    lines = [" ".join(line.split()) for line in source.splitlines()]
    signals = {
        "early_ign_long": ("raw_ign_long", "long"),
        "early_ign_short": ("raw_ign_short", "short"),
        "chase_warn": ("raw_chase_warn", "chase"),
    }
    for signal, (raw, suffix) in signals.items():
        (condition,) = [line for line in lines if line.startswith(f"bool {raw} = ")]
        assert condition.startswith(f"bool {raw} = barstate.isconfirmed and ")
        assert " or " not in condition and "?" not in condition
        since = f"b_since_{suffix}"
        assert f"bool {signal} = {raw} and (na({since}) or {since} >= i_cooldown_bars - 1)" in lines
        for name in (raw, signal):
            assert not re.search(rf"\b{name}\s*:=", source)
    assert re.findall(r"(?m)^alertcondition\(([^,]+),", source) == list(signals)
