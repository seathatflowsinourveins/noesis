from datetime import UTC, datetime
from decimal import Decimal as D
from typing import Any

import numpy as np
import polars as pl
import pytest
from scripts import run_h117_prewall_study as h
from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog


def test_visibility_and_missing_fourth_feed():
    rows = []
    for sym in ("AMD", *h.BMS):
        for i in range(14):
            p = 100 + i * 0.1 + (1 if i >= 8 else 0)
            rows.append(
                (
                    sym,
                    (i + 1) * h.MINUTE,
                    571 + i,
                    "2024-01-02",
                    p - 0.05,
                    p + 0.01,
                    p - 0.06,
                    p,
                    1e4 if i == 8 else 1e3,
                )
            )
    df = pl.DataFrame(rows, schema=["symbol", "ts", "minute", "day", *"ohlcv"], orient="row")
    events = h.signals(h.features(df), "early")["AMD"]
    decision = 9 * h.MINUTE
    assert events[decision][0] == 1
    assert (
        events[decision]
        == h.signals(h.features(df.filter(pl.col("ts") <= decision)), "early")["AMD"][decision]
    )
    assert events.get(decision - h.MINUTE, (0,))[0] == 0
    no_rsp = df.filter((pl.col("symbol") != "RSP") | (pl.col("ts") != decision))
    assert decision not in h.signals(h.features(no_rsp), "early")["AMD"]


@pytest.mark.parametrize("natr,k,expect", [(0.001, 3, ".01"), (0.004, 3, ".012"), (0.05, 4, ".02")])
def test_initial_vol_scaled_risk_and_delayed_locks(natr, k, expect):
    p = h.profile(natr, k)
    assert (
        p.initial_max_loss_pct == p.breakeven_trigger_pct == D(expect) <= h.risk.MAX_STOP_LOSS_PCT
    )
    entry = D("100")
    r = entry * D(expect)
    kw: dict[str, Any] = dict(
        entry_price=entry,
        side="LONG",
        current_stop=entry - r,
        initial_stop=entry - r,
        profile=p,
        r_lock_tiers=h.TIERS,
        enable_half_r_micro_lock=False,
    )
    for mult, tier in [(".79", 0), ("1", 1), ("1.5", 2), ("2.5", 3), ("3.5", 4)]:
        stop, actual, _ = h.eng.compute_progressive_trailing_stop(
            **kw, favorable_extreme=entry + D(mult) * r
        )
        assert actual == tier
        if tier:
            assert stop >= entry * D("1.001")


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_vol_fails_closed(bad):
    with pytest.raises(ValueError):
        h.profile(bad, 3)


def test_real_node_flattens_then_reverses_only_while_open(tmp_path):
    start = int(datetime(2024, 1, 2, 14, 30, tzinfo=UTC).timestamp() * 1e9)
    px = [100 + i * 0.10 for i in range(14)]
    frame = pl.DataFrame(
        {
            "symbol": ["AMD"] * len(px),
            "t_ns": [start + i * h.MINUTE for i in range(len(px))],
            "o": px,
            "h": [p + 0.12 for p in px],
            "l": [p - 0.12 for p in px],
            "c": px,
            "v": [20000.0] * len(px),
        }
    )
    path = tmp_path / "native"
    populate_nautilus_parquet_catalog(frame, path)
    panel = h.Panel(path, pl.DataFrame(), ["2024-01-02"], len(px))
    t = [start + (i + 1) * h.MINUTE for i in range(len(px))]
    tape = {
        "AMD": {
            t[0]: (0, -1, 0, 0.004),
            t[1]: (1, 0, 0, 0.004),
            t[6]: (0, -1, -1, 0.004),
            t[10]: (0, 0, 9, 0.0),
        }
    }
    result = h.replay(panel, "balanced", tape, h.BOOKS[-1], 1)
    assert result["auto_reverses_total"] > 0
    assert result["entries"][0][1] == t[1]
    assert result["fidelity"]["fill_model_class"] == "UsEquitiesMicrostructureFillModel"
    assert result["unprotected_shares_count"] == 0
    assert result["open_positions_at_eof"] == 0


def test_ledger_recounts_overlapping_writers_and_fails_on_corruption(tmp_path):
    import json

    path = tmp_path / "ledger.jsonl"
    rows = [
        {"K_counted_at_freeze": 100},
        {"is_trial": True, "counted_in_K": True, "trials_evaluated": 3, "cumulative_K_after": 103},
        {"is_trial": True, "counted_in_K": True, "trials_evaluated": 2, "cumulative_K_after": 102},
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert h.ledger_k(path) == 105
    with path.open("a") as stream:
        stream.write("\n{")
    with pytest.raises(ValueError):
        h.ledger_k(path)
    path.write_text(json.dumps({"hypothesis_id": h.HID}))
    with pytest.raises(ValueError, match="already counted"):
        h.ledger_k(path)


def test_immutable_prereg_and_json_boundaries(tmp_path):
    d = h.registration(234)
    assert d["prewall_cutoff_iso"] == "2026-10-15"
    assert d["paper_only"] and not d["live_execution_enabled"]
    assert d["risk_kernel_sha256"] == h.sha(h.ROOT / "src/tier0_sota/risk.py")
    assert d["windows"]["tuning"][1] < d["windows"]["holdout"][0]
    assert set(d["books"]) == set(h.BOOKS)
    p = tmp_path / "prereg.json"
    h.save_once(p, d)
    with pytest.raises(FileExistsError):
        h.save_once(p, {"modified": True})
    with pytest.raises(ValueError):
        h.encoded({"private": "/" + "home" + "/sota/private"})
    with pytest.raises(ValueError):
        h.encoded({"score": np.nan})


def _seed_optuna_coverage(tmp_path, monkeypatch, arm: str, counts: dict[str, int]) -> None:
    import optuna

    db = tmp_path / "optuna.db"
    monkeypatch.setattr(h, "DB", db)
    s = optuna.create_study(study_name=h.HID, storage=f"sqlite:///{db}", direction="maximize")
    s.enqueue_trial({"arm": arm})

    def _obj(t):
        t.suggest_categorical("arm", [arm])
        for b, cnt in counts.items():
            t.set_user_attr(f"{b}.unprotected_shares_count", cnt)
        return -1.0

    s.optimize(_obj, n_trials=1)


def test_invalid_selection_does_not_consume_holdout(monkeypatch, tmp_path):
    monkeypatch.setattr(h, "STAGE", tmp_path)
    monkeypatch.setattr(h, "evaluation_lock", lambda: {"arm": "early"})
    counts = {b: (1 if b == "SHORT" else 0) for b in h.BOOKS}
    _seed_optuna_coverage(tmp_path, monkeypatch, "early", counts)
    for b in h.BOOKS:
        h.save_once(h.trial_path("early", b), {"unprotected_shares_count": counts[b]})
    with pytest.raises(ValueError, match="uncovered shares"):
        h.validate("holdout")
    assert not (tmp_path / "holdout").exists()


def test_optuna_and_json_coverage_mismatch_blocks_holdout(monkeypatch, tmp_path):
    monkeypatch.setattr(h, "STAGE", tmp_path)
    monkeypatch.setattr(h, "evaluation_lock", lambda: {"arm": "early"})
    _seed_optuna_coverage(
        tmp_path, monkeypatch, "early", {b: (5 if b == "LONG" else 0) for b in h.BOOKS}
    )
    for b in h.BOOKS:
        h.save_once(h.trial_path("early", b), {"unprotected_shares_count": 0})
    with pytest.raises(ValueError, match="coverage mismatch"):
        h.validate("holdout")
    assert not (tmp_path / "holdout").exists()


def test_rejected_dossier_cannot_claim_passes_or_invent_holdout_results():
    d = {
        **h.BASE,
        "unprotected_shares_count": 1,
        "holdout_coverage": {"executed": False},
        "holdout_six_gate": h.no_evaluation(),
        "bear_stress": {"executed": False, "books": h.no_evaluation()},
        "disposition": "TUNING_REJECTED_PROTECTIVE_COVERAGE",
        "constraints": {"coverage": False},
        "verdict": "DISCARD",
    }
    h.validate_dossier(d)
    with pytest.raises(ValueError):
        h.validate_dossier({**d, "verdict": "PROMOTE"})
    d["holdout_six_gate"]["SHORT"]["2x"]["gates_passed_count"] = 6
    with pytest.raises(ValueError):
        h.validate_dossier(d)
    d["holdout_six_gate"]["SHORT"]["2x"]["gates_passed_count"] = None
    d["holdout_six_gate"]["SHORT"]["2x"]["six_gates"] = {"fake": True}
    with pytest.raises(ValueError):
        h.validate_dossier(d)


def test_cpcv_real_paths_not_split_count():
    assert h.paths_positive(np.ones(47)) == (0, 0)
    assert h.paths_positive(np.ones(55)) == (56, 56)
    assert h.paths_positive(-np.ones(55)) == (0, 56)
    # Mixed-sign series with a positive pooled mean (+0.029) concentrated in 1 fold
    # must NOT pass 43/56 positive OOS splits.
    mixed = np.full(56, -0.01)
    mixed[:7] = 0.30
    assert float(np.mean(mixed)) > 0
    pos, total = h.paths_positive(mixed)
    assert total == 56
    assert pos < 43


def test_generated_host_replay_idempotent_with_local_isolated_databases(tmp_path, monkeypatch):
    import json
    import runpy

    import mlflow.tracking
    import optuna
    from mlflow.tracking import MlflowClient

    # Real local Optuna and MLflow stores, no network and no shared host writes.
    stage = tmp_path / "manifests" / "h117_host_upload"
    stage.mkdir(parents=True)
    monkeypatch.setattr(h, "STAGE", stage)
    h.stage_upload()
    h.stage_upload()
    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "tier0-sota-state/mlflow/optuna.db"
    db.parent.mkdir(parents=True)
    optuna.create_study(study_name="unrelated", storage=f"sqlite:///{db}")
    prereg_file = stage.parent / "prewall_h117_prereg.json"
    prereg_file.write_text("{}")
    prereg_digest = h.sha(prereg_file)
    s = optuna.create_study(
        study_name=h.HID,
        storage=f"sqlite:///{stage / 'h117_optuna_stage.db'}",
        direction="maximize",
    )
    s.set_user_attr("prereg_sha256", prereg_digest)
    s.optimize(lambda t: float(len(t.suggest_categorical("arm", ["early"]))), n_trials=1)
    (stage / "tuning").mkdir()
    (stage / "tuning/early_LONG.json").write_text('{"n_trades":2}')
    (stage.parent / "tearsheets/h117").mkdir(parents=True)
    dossier_file = stage.parent / "h117_prewall_dossier.json"
    dossier_file.write_text(
        json.dumps(
            {
                "hypothesis_id": h.HID,
                "prereg_sha256": prereg_digest,
                "selected_arm": "early",
                "verdict": "DISCARD",
                "trial_accounting": {"cumulative_K_after": 5},
            }
        )
    )
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'tracking.db'}")
    exp = client.create_experiment(
        "local-test", artifact_location=(tmp_path / "artifacts").as_uri()
    )

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    class LocalClient:
        def __init__(self, tracking_uri):
            assert tracking_uri == "http://127.0.0.1:15000"

        def __getattr__(self, name):
            return getattr(client, name)

        def get_experiment(self, id):
            assert id == "17"
            return client.get_experiment(exp)

        def create_run(self, id, **kw):
            assert id == "17"
            return client.create_run(exp, **kw)

        def search_runs(self, ids, **kw):
            assert ids == ["17"]
            return client.search_runs([exp], **kw)

    monkeypatch.setattr(mlflow.tracking, "MlflowClient", LocalClient)
    for _ in range(2):
        runpy.run_path(str(stage / "upload_h117_mlflow_optuna.py"), run_name="__main__")
    host = optuna.load_study(study_name=h.HID, storage=f"sqlite:///{db}")
    assert len(host.trials) == 1 and host.best_params == s.best_params
    assert len(client.search_runs([exp])) == 3
    # Tampered prereg digest on staging source must fail before touching host DB
    s.set_user_attr("prereg_sha256", "wrong_digest")
    with pytest.raises(ValueError, match="digest mismatch"):
        runpy.run_path(str(stage / "upload_h117_mlflow_optuna.py"), run_name="__main__")


def test_short_trailing_is_monotone_and_breakeven_covers_fees():
    p = h.profile(0.004, 3)
    stop = D("101.20")
    for mult, tier in ((".8", 0), ("1", 1), ("1.5", 2), ("2.5", 3), ("3.5", 4)):
        result, observed, _ = h.eng.compute_progressive_trailing_stop(
            entry_price=D("100"),
            side="SHORT",
            current_stop=stop,
            initial_stop=D("101.2"),
            favorable_extreme=D("100") - D(mult) * D("1.2"),
            profile=p,
            r_lock_tiers=(
                (D("3.5"), D("2.35"), D(".35"), D(".0025")),
                (D("2.5"), D("1.35"), D(".5"), D(".003")),
                (D("1.5"), D(".5"), D(".75"), D(".0035")),
            ),
            enable_half_r_micro_lock=False,
            cost_bps_per_side=D("6.87"),
        )
        assert observed == tier and result <= stop
        if tier:
            assert result <= D("99.85")
        stop = result


def test_l1_never_substitutes_unmatched_stock_or_future_quotes(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "DATA", tmp_path)
    base = tmp_path / "prewall-lake/published-orb"
    name = "2024-01-02_0935.parquet"
    for typ in ("quotes", "trades"):
        (base / typ / "AMD").mkdir(parents=True)
    start = int(datetime(2024, 1, 2, 14, 35, tzinfo=UTC).timestamp()) * 10**9
    ts = np.arange(start, start + 10_000_000_000, 100_000_000)
    pl.DataFrame(
        {
            "t_ns": ts,
            "bp": [100.0] * len(ts),
            "ap": [100.01] * len(ts),
            "bs": [100.0] * len(ts),
            "as": [110.0] * len(ts),
        }
    ).write_parquet(base / "quotes/AMD" / name)
    pl.DataFrame({"t_ns": ts, "p": [100.0] * len(ts), "s": [500.0] * len(ts)}).write_parquet(
        base / "trades/AMD" / name
    )
    miss = h.l1("tuning", [("PLTR", start + 1_000_000_000, 1), ("AMD", start - 1, 1)], 1)
    assert miss["event_matched_slices"] == 0 and miss["mean_markout_bps"] is None
    observed = h.l1("tuning", [("AMD", start + 1_000_000_000, 1)], 1)
    assert observed["event_matched_slices"] == 1 and not observed["gate_1_passed"]
    assert observed["receipts"][0]["events"] > 0


def test_0954_cutoff_cancels_resting_entry_and_blocks_delayed_reversal(tmp_path):
    start = int(datetime(2024, 1, 2, 14, 52, tzinfo=UTC).timestamp() * 1e9)
    px = [100.0 + i * 0.05 for i in range(8)]
    frame = pl.DataFrame(
        {
            "symbol": ["AMD"] * len(px),
            "t_ns": [start + i * h.MINUTE for i in range(len(px))],
            "o": px,
            "h": [p + 0.10 for p in px],
            "l": [p - 0.10 for p in px],
            "c": px,
            "v": [20000.0] * len(px),
        }
    )
    path = tmp_path / "cutoff"
    populate_nautilus_parquet_catalog(frame, path)
    panel = h.Panel(path, pl.DataFrame(), ["2024-01-02"], len(px))
    t = [start + (i + 1) * h.MINUTE for i in range(len(px))]
    # Entry at 09:53, cutoff signal at 09:54 (t[1]), plus post-cutoff ignition at 09:55 (t[2])
    tape = {
        "AMD": {
            t[0]: (1, 0, 1, 0.004),
            t[1]: (0, 0, 9, 0.0),
            t[2]: (1, -1, 1, 0.004),
        }
    }
    res = h.replay(panel, "balanced", tape, h.BOOKS[-1], 1)
    assert all(
        h.eng._et_dt(ts).hour * 60 + h.eng._et_dt(ts).minute < 594 for _, ts, _ in res["entries"]
    )
    assert res["open_positions_at_eof"] == 0


def test_working_exit_qty_ignores_initialized_and_partial_coverage():
    from types import SimpleNamespace

    pos = SimpleNamespace(is_long=True, quantity=SimpleNamespace(as_double=lambda: 100.0))
    orders = [
        SimpleNamespace(
            tags=(h.eng.EXIT_TAG,),
            side=h.nm.OrderSide.SELL,
            order_type=h.nm.OrderType.STOP_MARKET,
            status=h.nm.OrderStatus.ACCEPTED,
            quantity=SimpleNamespace(as_double=lambda: 40.0),
            filled_qty=SimpleNamespace(as_double=lambda: 0.0),
        ),
        SimpleNamespace(
            tags=(h.eng.EXIT_TAG,),
            side=h.nm.OrderSide.SELL,
            order_type=h.nm.OrderType.STOP_MARKET,
            status=h.nm.OrderStatus.INITIALIZED,
            quantity=SimpleNamespace(as_double=lambda: 60.0),
            filled_qty=SimpleNamespace(as_double=lambda: 0.0),
        ),
        SimpleNamespace(
            tags=(h.eng.EXIT_TAG,),
            side=h.nm.OrderSide.SELL,
            order_type=h.nm.OrderType.STOP_MARKET,
            status=h.nm.OrderStatus.PENDING_CANCEL,
            quantity=SimpleNamespace(as_double=lambda: 60.0),
            filled_qty=SimpleNamespace(as_double=lambda: 0.0),
        ),
    ]
    fake_strat = SimpleNamespace(_active_orders=lambda _iid: orders)
    covered = h._working_exit_qty(fake_strat, "AMD.XNAS", pos)
    assert covered == 40.0
    assert int(pos.quantity.as_double() - covered) == 60


def test_book_drawdown_coordinator_halts_across_multiple_symbols():
    from types import SimpleNamespace

    coord = h.BookDrawdownCoordinator(start_equity=D("100000"))
    ts_d1 = int(datetime(2024, 1, 2, 14, 35, tzinfo=UTC).timestamp() * 1e9)
    # Day 1: two symbols each lose $800 (-1.6% combined > -1.5% limit)
    for sym, loss in (("AMD", D("-800")), ("PLTR", D("-800"))):
        st = SimpleNamespace(
            sym=sym,
            bar_type=SimpleNamespace(instrument_id=f"{sym}.XNAS"),
            portfolio=SimpleNamespace(realized_pnl=lambda _iid, v=loss: v),
            _dec=lambda x: x,
            _open_pos=lambda _iid: None,
            _last_close_bar=None,
        )
        coord.register(st)
        coord.day_start_rpnl[(sym, "2024-01-02")] = D("0")
    assert coord.check_and_latch(ts_d1) is False
    assert "2024-01-02" in coord.halted_days

    # Day 2 starts at $80,000 equity (-$20,000 prior loss); two symbols losing $650 each (-$1,300)
    # is < $1,500 fixed yet > 1.5% of $80,000 ($1,200), so Day 2 must halt.
    coord2 = h.BookDrawdownCoordinator(start_equity=D("100000"))
    ts_d2 = int(datetime(2024, 1, 3, 14, 35, tzinfo=UTC).timestamp() * 1e9)
    for sym, prev_r, cur_r in (
        ("AMD", D("-10000"), D("-10650")),
        ("PLTR", D("-10000"), D("-10650")),
    ):
        st = SimpleNamespace(
            sym=sym,
            bar_type=SimpleNamespace(instrument_id=f"{sym}.XNAS"),
            portfolio=SimpleNamespace(realized_pnl=lambda _iid, v=cur_r: v),
            _dec=lambda x: x,
            _open_pos=lambda _iid: None,
            _last_close_bar=None,
        )
        coord2.register(st)
        coord2.day_start_rpnl[(sym, "2024-01-03")] = prev_r
    assert coord2.check_and_latch(ts_d2) is False
    assert coord2.day_start_equity["2024-01-03"] == D("80000")


def test_commit_dossier_and_ledger_recovers_from_ledger_append_and_replace_failures(
    tmp_path, monkeypatch
):
    import json

    dossier = tmp_path / "h117_prewall_dossier.json"
    ledger_path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(h, "DOSSIER", dossier)

    class FailingLedger:
        def write(self, _s):
            raise OSError("disk full")

        def flush(self):
            pass

        def fileno(self):
            return 0

    with pytest.raises(OSError, match="disk full"):
        h._commit_dossier_and_ledger({"a": 1}, {"study_id": "H117"}, FailingLedger())
    assert not dossier.exists()
    assert not dossier.with_suffix(".json.tmp").exists()

    # Simulate os.replace failing AFTER ledger fsync succeeded -> tmp survives & recovers cleanly.
    monkeypatch.setattr(
        h.os, "replace", lambda _src, _dst: (_ for _ in ()).throw(OSError("rename"))
    )
    with ledger_path.open("a+") as f, pytest.raises(OSError, match="rename"):
        h._commit_dossier_and_ledger({"a": 1}, {"hypothesis_id": h.HID}, f)
    assert not dossier.exists()
    assert dossier.with_suffix(".json.tmp").is_file()
    monkeypatch.undo()
    monkeypatch.setattr(h, "DOSSIER", dossier)
    assert h.recover_staged_dossier(ledger_path, dossier) is True
    assert dossier.is_file()
    rows = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
    assert len(rows) == 1 and rows[0]["dossier_sha256"] == h.sha(dossier)


def test_full_protocol_hash_catches_post_prereg_edit(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    prereg = tmp_path / "prereg.json"
    monkeypatch.setattr(h, "STAGE", stage)
    monkeypatch.setattr(h, "PREREG", prereg)
    h.save_once(prereg, h.registration(100))
    h.save_once(stage / "prereg_lock.json", {"file": prereg.name, "sha256": h.sha(prereg)})
    assert h.verify_lock() == h.sha(prereg)
    monkeypatch.setattr(h, "protocol_hash", lambda: "tampered_hash")
    with pytest.raises(ValueError, match="hash drift"):
        h.verify_lock()


def test_afternoon_ssr_trigger_carries_to_next_session_in_full_rth_filter(tmp_path):
    # Day 1 establishes prior_close=100; Day 2 drops -12% at 13:00 (88) and recovers to 99;
    # Day 3 opens at 99 with a SHORT ignition signal -> full RTH tape triggers SSR.
    t1_close = int(datetime(2024, 1, 2, 21, 0, tzinfo=UTC).timestamp() * 1e9)
    t2_open = int(datetime(2024, 1, 3, 14, 31, tzinfo=UTC).timestamp() * 1e9)
    t2_noon = int(datetime(2024, 1, 3, 18, 0, tzinfo=UTC).timestamp() * 1e9)
    t2_close = int(datetime(2024, 1, 3, 21, 0, tzinfo=UTC).timestamp() * 1e9)
    t3_open = int(datetime(2024, 1, 4, 14, 31, tzinfo=UTC).timestamp() * 1e9)
    t3_next = int(datetime(2024, 1, 4, 14, 32, tzinfo=UTC).timestamp() * 1e9)
    t3_cut = int(datetime(2024, 1, 4, 14, 54, tzinfo=UTC).timestamp() * 1e9)
    ts_list = [t1_close, t2_open, t2_noon, t2_close, t3_open, t3_next, t3_cut]
    frame = pl.DataFrame(
        {
            "symbol": ["AMD"] * len(ts_list),
            "t_ns": ts_list,
            "o": [100.0, 100.0, 95.0, 99.0, 99.0, 98.5, 98.5],
            "h": [100.2, 100.2, 95.2, 99.2, 99.2, 98.7, 98.7],
            "l": [99.8, 99.8, 88.0, 98.8, 98.8, 98.3, 98.3],
            "c": [100.0, 100.0, 88.5, 99.0, 99.0, 98.5, 98.5],
            "v": [20000.0] * len(ts_list),
        }
    )
    path = tmp_path / "ssr"
    populate_nautilus_parquet_catalog(frame, path)
    panel = h.Panel(path, pl.DataFrame(), ["2024-01-02", "2024-01-03", "2024-01-04"], len(ts_list))
    tape = {"AMD": {t3_open: (-1, 0, -1, 0.004), t3_cut: (0, 0, 9, 0.0)}}
    res = h.replay(panel, "balanced", tape, "SHORT", 1)
    assert res["modules"]["ssr_triggered_events_count"] >= 1


def test_load_panel_respects_half_day_close_filter(tmp_path, monkeypatch):
    # 2024-11-29 is an XNYS 13:00 ET half-day (18:00 UTC). Bars after 13:00 ET must be excluded.
    src = tmp_path / "src_cat"
    dst = tmp_path / "dst_cat"
    dst.mkdir()
    cal = h.disc.get_xnys_calendar()
    close_ts = int(cal.session_close("2024-11-29").value)
    rows = []
    for sym in (*h.BMS, *h.TRADED):
        for minute_offset in range(0, 211):  # 09:31..13:01 ET
            ts = int(datetime(2024, 11, 29, 14, 31, tzinfo=UTC).timestamp() * 1e9) + (
                minute_offset * h.MINUTE
            )
            px = 100.0 if ts <= close_ts else 80.0
            rows.append((sym, ts, px, px + 0.1, px - 0.1, px, 10000.0))
    frame = pl.DataFrame(rows, schema=["symbol", "t_ns", "o", "h", "l", "c", "v"], orient="row")
    populate_nautilus_parquet_catalog(frame, src)
    monkeypatch.setattr(h, "DATA", tmp_path)
    # Point load_panel's tuning source to src via symlink/rename
    (tmp_path / "nautilus-catalog-full-prewall").symlink_to(src)
    monkeypatch.setitem(h.WINDOWS, "half", ("2024-11-29", "2024-11-29"))
    panel = h.load_panel("half", dst)
    amd_df = pl.read_parquet(panel.path / "data/bars/AMD.XNAS-1-MINUTE-LAST-EXTERNAL/*.parquet")
    assert max(amd_df["ts_event"].cast(pl.Int64).to_list()) <= close_ts
    assert (amd_df["close"] == 100.0).all()


def test_evaluation_lock_rejects_stale_selection_n_trials(tmp_path, monkeypatch):
    import json

    stage = tmp_path / "stage"
    stage.mkdir()
    prereg = tmp_path / "prereg.json"
    db = tmp_path / "optuna.db"
    monkeypatch.setattr(h, "STAGE", stage)
    monkeypatch.setattr(h, "PREREG", prereg)
    monkeypatch.setattr(h, "DB", db)
    h.save_once(prereg, h.registration(100))
    digest = h.sha(prereg)
    h.save_once(stage / "prereg_lock.json", {"file": prereg.name, "sha256": digest})
    import optuna

    study = optuna.create_study(study_name=h.HID, storage=f"sqlite:///{db}", direction="maximize")
    study.set_user_attr("prereg_sha256", digest)
    for arm in h.ARMS:
        study.enqueue_trial({"arm": arm})
    study.optimize(
        lambda t: -1.0 if t.suggest_categorical("arm", list(h.ARMS)) else 0.0, n_trials=len(h.ARMS)
    )
    sel = {
        "arm": study.best_params["arm"],
        "trial": study.best_trial.number,
        "value": study.best_value,
        "prereg_sha256": digest,
        "n_trials": 999,
    }
    (stage / "selection.json").write_text(json.dumps(sel))
    with pytest.raises(ValueError, match="selection/Optuna/prereg mismatch"):
        h.evaluation_lock()
