from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from scripts import run_h118_prewall_study as h
from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog

DAY = "2026-01-05"
OPEN = int(datetime(2026, 1, 5, 14, 30, tzinfo=UTC).timestamp()) * 10**9
T = OPEN + 6 * h.opening.MINUTE


def row(symbol="AMD", ts=T, sign=1, move=0.01, **kw):
    return {
        "symbol": symbol,
        "day": DAY,
        "minute": 570 + (ts - OPEN) // h.opening.MINUTE,
        "ts": ts,
        "c": 100.0,
        "move": sign * move,
        "rvol": 2.0,
        "natr": 0.009,
        "prior_low": 100.1 if sign < 0 else 99.0,
        "prior_high": 99.9 if sign > 0 else 101.0,
        "extension": float(sign),
        "regime": sign,
    } | kw


def facts(**scores):
    return {(s, DAY): (Decimal(scores.get(s, 100)), OPEN) for s in h.CIKS}


def test_adr_rank_and_ablation_diverge_without_future_or_cross_book_selection():
    # Scanner gives AMD 100 and TSLA 90; 40:60 blend selects TSLA (94 vs 88).
    now = [row(), row("TSLA", move=0.008)]
    later = [row("PLTR", ts=T + h.opening.MINUTE), row("AMD", ts=T + 2 * h.opening.MINUTE, sign=-1)]
    sec = facts(AMD=70)
    tape, audit = h.decide(pl.DataFrame(later + now), sec)
    partial, _ = h.decide(pl.DataFrame(now), sec)
    assert tape["LONG", h.PRIMARY] == partial["LONG", h.PRIMARY]
    assert tape["LONG", h.PRIMARY]["TSLA"] == {T: (1, 0, 1, 0.009)}
    assert not tape["LONG", h.PRIMARY]["PLTR"]
    assert audit["LONG", h.PRIMARY][0]["rank_score"] == 94
    assert tape["LONG", h.CONTROL]["AMD"][T][0] == 1
    assert audit["SHORT", h.PRIMARY][0]["decision_ns"] == T + 2 * h.opening.MINUTE
    assert Decimal(audit["SHORT", h.PRIMARY][0]["reference_stop_distance_fraction"]) <= Decimal(
        ".02"
    )


def test_rank_thresholds_and_tie_break_are_not_row_order_dependent():
    df = pl.DataFrame([row("TSLA"), row("AMD")])
    a = h.decide(df, facts())[0]["LONG", h.PRIMARY]
    assert a == h.decide(df.reverse(), facts())[0]["LONG", h.PRIMARY]
    assert T in a["AMD"] and not a["TSLA"]
    # High scanner score cannot rescue insufficient conviction, or vice versa.
    _, audit = h.decide(pl.DataFrame([row(move=0.003, rvol=1.25)]), facts(AMD=70))
    assert not audit["LONG", h.PRIMARY]
    _, audit = h.decide(df, facts(AMD=69, TSLA=0))
    assert not audit["LONG", h.PRIMARY] and audit["LONG", h.CONTROL]


@pytest.mark.parametrize(
    "change",
    [
        {"regime": 0},
        {"regime": -1},
        {"regime": None},
        {"symbol": "SOXS"},
        {"minute": 594},
        {"minute": 575},
        {"extension": -1},
        {"prior_high": 100.1},
        {"natr": 0.0},
        {"rvol": float("inf")},
        {"move": float("nan")},
    ],
)
def test_ineligible_observations_do_not_enter_either_book(change):
    _, audit = h.decide(pl.DataFrame([row() | change]), facts())
    assert not any(audit.values())


def test_sec_joins_by_acceptance_at_session_open_not_filing_date(tmp_path):
    p = tmp_path / "sec.parquet"
    filings = [
        {"cik": cik, "form": "8-K", "accepted": ts, "items": "", "filed": "2026-01-02"}
        for cik in h.CIKS.values()
        for ts in ["2025-11-01T12:00:00Z", "2026-01-05T14:30:00Z", "2026-01-05T14:30:01Z"]
    ]
    pl.DataFrame(filings).write_parquet(p)
    s = h.sec_by_session([DAY], p)
    assert s["AMD", DAY] == (Decimal(28), OPEN)
    with pytest.raises(ValueError, match="[Pp]ost-wall"):
        h.sec_by_session(["2026-10-16"], p)
    pl.DataFrame(filings).filter(pl.col("cik") != h.CIKS["AMD"]).write_parquet(p)
    with pytest.raises(ValueError, match="no issuer records"):
        h.sec_by_session([DAY], p)


def test_native_pit_model_rejects_future_inputs():
    with pytest.raises(ValueError, match="lookahead"):
        h.decide(pl.DataFrame([row()]), {("AMD", DAY): (Decimal(100), T + 1)})
    future = row() | {"ts": h.conviction.PREWALL_CUTOFF_UTC_NS + 1}
    with pytest.raises(ValueError, match="Post-wall"):
        h.decide(pl.DataFrame([future]), facts())


@pytest.mark.parametrize(
    ("n", "sign", "expected"),
    [
        (0, 1, (0, 0)),
        (16, 1, (0, 0)),
        (47, 1, (0, 0)),
        (48, 1, (21, 21)),
        (57, -1, (0, 21)),
    ],
)
def test_complete_cpcv_paths_not_splits(n, sign, expected):
    assert h.positive_paths(np.ones(n) * sign) == expected


def fake_run(values):
    return {
        "n_trades": len(values),
        "net_pnl_usd": sum(values),
        "trades": [(i, v / 1000, v) for i, v in enumerate(values)],
        "daily_pnl": dict(enumerate(values)),
        "entries": [],
        "bars_processed": 60,
        "unprotected_shares_count": 0,
        "max_shares_without_working_stop": 0,
        "open_positions_at_eof": 0,
        "outside_window_exposures": 0,
        "cost_bps_per_side": 6.87,
        "fidelity": {},
        "modules": {},
    }


def test_no_l1_or_missing_trial_credibility_cannot_pass_statistical_gates():
    p = fake_run(list(np.linspace(-0.5, 1.5, 60)))
    c = fake_run([0.0] * 60)
    r = h.score(p, c, {"gate_1_passed": False}, "LONG", 2480)
    assert len(r["six_gates"]) == 6 and r["verdict"] == "DISCARD"
    assert r["falsification"]["cpcv_splits"] == 56 and r["positive_oos_paths"] == 21
    assert r["native_trial_sr_variance"] is None and r["falsification"]["pbo"] is None
    assert not r["six_gates"]["1_l1"] and not r["six_gates"]["4_dsr_pbo_credible"]
    c["daily_pnl"].pop(0)
    with pytest.raises(ValueError, match="unaligned"):
        h.score(p, c, {}, "SHORT", 2480)


@pytest.mark.parametrize(
    ("book", "breach", "verdict"),
    [
        ("LONG", None, "PROMOTE"),
        ("LONG", "unprotected_shares_count", "DISCARD"),
        ("LONG", "max_shares_without_working_stop", "DISCARD"),
        ("LONG", "open_positions_at_eof", "DISCARD"),
        ("LONG", "outside_window_exposures", "DISCARD"),
        ("SHORT", None, "DISCARD"),
    ],
)
def test_risk_and_locate_veto_even_six_green_gates(monkeypatch, book, breach, verdict):
    # Isolate adjudication: no claims about the statistical significance of fixture returns.
    keys = (
        "2_return_positive",
        "3_cpcv_oos_positive",
        "4_dsr_pbo_credible",
        "5_hansen_spa_significant",
        "6_hac_t_stat_significant",
    )
    monkeypatch.setattr(
        h.research,
        "falsify_trade_returns",
        lambda *a, **kw: {"gate_checks": dict.fromkeys(keys, True)},
    )
    monkeypatch.setattr(h.research, "_compute_cpcv_pbo", lambda a: 0.1)
    monkeypatch.setattr(h.research, "_compute_empirical_trial_sr_variance", lambda a: 0.1)
    p = fake_run(list(range(1, 61)))
    if breach:
        p[breach] = 1
    r = h.score(p, fake_run([1.0] * 60), {"gate_1_passed": True}, book, 2480)
    assert r["gates_passed_count"] == 6 and r["verdict"] == verdict


def test_preregistration_sealed_before_evaluation_and_ledger_untouched(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"K_counted_at_freeze":2000}\n')
    monkeypatch.setattr(h.opening, "LEDGER", ledger)
    monkeypatch.setattr(h, "input_hashes", lambda: {"catalog": "test_input"})
    p = tmp_path / "dossier.json"
    d = h.register(p)
    assert d["status"] == "PREREGISTERED" and "verdict" not in d
    assert d["preregistration"]["prior_cumulative_K"] == 2000
    assert d["prereg_sha256"] == h.digest(d["preregistration"])
    with pytest.raises(FileExistsError):
        h.register(p)
    with pytest.raises(ValueError, match="drift"):
        h.verify_registration(d | {"live_execution_enabled": True})
    monkeypatch.setattr(h, "input_hashes", lambda: {"catalog": "different_input"})
    with pytest.raises(ValueError, match="drift"):
        h.evaluate(p)
    monkeypatch.setattr(h, "input_hashes", lambda: {"catalog": "test_input"})
    monkeypatch.setattr(h, "study", lambda reg: reg | {"status": "FINAL", "verdict": "DISCARD"})
    result = h.evaluate(p)
    assert h.opening.read(p) == result and result["prereg_sha256"] == d["prereg_sha256"]
    assert ledger.read_text() == '{"K_counted_at_freeze":2000}\n'
    with pytest.raises(ValueError, match="finalized"):
        h.evaluate(p)


def test_fuse_latches_at_boundary_across_book_and_resets_next_day():
    coordinator = h.opening.BookDrawdownCoordinator()
    st = SimpleNamespace(
        sym="AMD",
        bar_type=SimpleNamespace(instrument_id="AMD"),
        _dec=Decimal,
        portfolio=SimpleNamespace(realized_pnl=lambda _: 0),
        _open_pos=lambda _: None,
    )
    coordinator.register(st)
    assert coordinator.check_and_latch(T)
    st.portfolio.realized_pnl = lambda _: -1499
    assert coordinator.check_and_latch(T)
    st.portfolio.realized_pnl = lambda _: -1500
    assert not coordinator.check_and_latch(T)
    st.portfolio.realized_pnl = lambda _: 0
    assert not coordinator.check_and_latch(T) and coordinator.check_and_latch(T + 86400 * 10**9)


@pytest.mark.parametrize(("book", "sign"), [("LONG", 1), ("SHORT", -1)])
def test_ranked_entry_reaches_only_intended_native_book(tmp_path, book, sign):
    x = pl.DataFrame([row(sign=sign)])
    tapes, _ = h.decide(x, facts())
    px = [100 + sign * 0.04 * i for i in range(32)]
    bars = pl.DataFrame(
        {
            "symbol": ["AMD"] * len(px),
            "t_ns": [OPEN + i * h.opening.MINUTE for i in range(len(px))],
            "o": px,
            "h": [v + 0.12 for v in px],
            "l": [v - 0.12 for v in px],
            "c": px,
            "v": [20000.0] * len(px),
        }
    )
    populate_nautilus_parquet_catalog(bars, tmp_path)
    p = h.opening.Panel(tmp_path, x, [DAY], len(px))
    result = h.opening.replay(p, "balanced", {"AMD": tapes[book, h.PRIMARY]["AMD"]}, book, 2)
    assert result["entries"] == [("AMD", T, sign)]
    assert result["n_trades"] == 1 and result["open_positions_at_eof"] == 0
    assert result["cost_bps_per_side"] == 13.74
