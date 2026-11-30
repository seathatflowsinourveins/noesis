from datetime import UTC, datetime

import polars as pl
import pytest
from scripts import run_h119_prewall_study as h
from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog


@pytest.mark.parametrize(("direction", "book"), [(1, "LONG"), (-1, "SHORT")])
def test_native_protection_and_cutoff(tmp_path, direction, book):
    t = int(datetime(2024, 1, 2, 14, 30, tzinfo=UTC).timestamp()) * 10**9
    px = [100.0 + direction * i * 0.02 for i in range(33)]
    bar = pl.DataFrame(
        {
            "symbol": ["PLTR"] * len(px),
            "t_ns": [t + i * h.MINUTE for i in range(len(px))],
            "o": px,
            "h": [p + 0.06 for p in px],
            "l": [p - 0.06 for p in px],
            "c": px,
            "v": [20000.0] * len(px),
        }
    )
    populate_nautilus_parquet_catalog(bar, tmp_path / "cat")
    ts = t + 8 * h.MINUTE
    result = h.replay(
        h.opening.Panel(tmp_path / "cat", pl.DataFrame(), ["2024-01-02"], len(px)),
        {"PLTR": {ts: (direction, 0, direction, 0.004)}},
        book,
        1,
        sheet=tmp_path / "native.html",
    )
    assert result["entries"] == [("PLTR", ts, direction)]
    assert result["n_trades"] == 1 and result["bars_processed"] == len(px)
    assert result["unprotected_shares_count"] == result["eof_unprotected_shares"] == 0
    assert result["auto_reverses_total"] == result["auto_reentries_total"] == 0
    assert result["open_positions_at_eof"] == result["outside_window_exposures"] == 0
    assert result["fidelity"]["fill_model_class"] == "UsEquitiesMicrostructureFillModel"
    assert (tmp_path / "native.html").stat().st_size > 0


@pytest.mark.parametrize(
    ("ages", "votes", "sign", "reason"),
    [
        ((0, 0, 0, 2), (1, 1, 1, -1), 1, None),
        ((0, 0, 0, 0), (-1, -1, 1, -1), -1, None),
        ((0, 0, 0, 0), (1, 1, -1, -1), 1, "neutral"),
        ((0, 0, 0, 3), (1, 1, 1, 1), 1, "stale"),
        ((0, 0, 0, None), (1, 1, 1, 1), 1, "missing"),
        ((0, 0, 0, 0), (-1, -1, 1, -1), 1, "opposite"),
    ],
)
def test_first_trigger_asof(ages, votes, sign, reason):
    day = "2024-01-02"
    rows = []
    # The symbol first ignites at bar 9 and again at 10. A late fourth feed cannot rearm it.
    for sym, d, age in zip(("PLTR", *h.BMS), (sign, *votes), (0, *ages), strict=True):
        for i in range(12):
            if sym != "PLTR" and (age is None or 9 - age < i <= 9):
                continue
            price = 100 + d * (i * 0.01 + (i - 8 if sym == "PLTR" and i >= 9 else 0))
            volume = 1000 if sym != "PLTR" or i < 9 else 5000 * (i - 8)
            rows.append(
                (
                    sym,
                    (i + 1) * h.MINUTE,
                    571 + i,
                    day,
                    price,
                    price + 0.005,
                    price - 0.005,
                    price,
                    volume,
                )
            )
    df = pl.DataFrame(rows, schema=["symbol", "ts", "minute", "day", *"ohlcv"], orient="row")
    key = "LONG" if sign == 1 else "SHORT"
    for frame in (df, df.filter(pl.col("ts") <= 10 * h.MINUTE)):
        tapes, stats = h.decisions(h.features(frame))
        assert stats[key]["raw_triggers"] == 1
        assert bool(tapes[h.PRIMARY, key]["PLTR"]) == (reason is None)
        assert bool(tapes[h.CONTROL, key]["PLTR"]) == (reason != "opposite")
        if reason:
            assert stats[key]["blocked_" + reason] == 1


def test_registration_and_single_pass(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(h, "PREREG", tmp_path / "prereg.json")
    monkeypatch.setattr(h, "STAGE", tmp_path / "stage")
    monkeypatch.setattr(h, "DOSSIER", tmp_path / "final.json")
    monkeypatch.setattr(h, "SHEETS", tmp_path / "sheets")
    monkeypatch.setattr(h, "LEDGER", tmp_path / "ledger.jsonl")
    counted = {"is_trial": True, "counted_in_K": True}
    rows = [
        {"K_counted_at_freeze": 100},
        counted | {"trials_evaluated": 3, "cumulative_K_after": 103},
        counted | {"trials_evaluated": 2, "cumulative_K_after": 102},
    ]
    h.LEDGER.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    def must_not_read(*_):
        pytest.fail("holdout accessed")

    monkeypatch.setattr(h, "load_panel", must_not_read)
    h.register()
    assert h.verify_lock() == h.sha(h.PREREG)
    assert h.read(h.PREREG)["prior_cumulative_K"] == 105
    with pytest.raises(FileExistsError):
        h.register()
    h.save_once(h.STAGE / "holdout_started.json", {"started": True})
    with pytest.raises(FileExistsError):
        h.evaluate(1)
    reg = h.read(h.PREREG)
    reg["regime"] = "tampered"
    h.PREREG.write_text(json.dumps(reg))
    with pytest.raises(ValueError, match="drift"):
        h.verify_lock()


def test_publish_crash_between_ledger_and_dossier(tmp_path, monkeypatch):
    import json

    ledger, dest = tmp_path / "ledger.jsonl", tmp_path / "dossier.json"
    doc = {"hypothesis_id": h.HID, "verdict": "DISCARD"}
    with monkeypatch.context() as mp:

        def crash(_src, _dest):
            row = json.loads(ledger.read_bytes())
            assert not dest.exists() and row["dossier_sha256"] == h.sha(
                dest.with_suffix(".json.pending")
            )
            raise OSError("simulated crash")

        mp.setattr(h.os, "link", crash)
        with ledger.open("a+") as f, pytest.raises(OSError, match="simulated"):
            h.publish(doc, doc, f, dest)
    h.recover(ledger, dest)
    assert h.read(dest) == doc
    h.recover(ledger, dest)
    assert len(ledger.read_bytes().splitlines()) == 1
    dest.write_text("{}")
    with pytest.raises(ValueError, match="authenticate"):
        h.recover(ledger, dest)


def test_pending_dossier_without_ledger_never_publishes(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.touch()
    dest = tmp_path / "dossier.json"
    pending = dest.with_suffix(".json.pending")
    h.save_once(pending, {"hypothesis_id": h.HID})
    with pytest.raises(ValueError, match="authenticate"):
        h.recover(path, dest)
    assert not dest.exists()
    assert not pending.exists()


def test_causal_corporate_actions_and_distinct_cpcv_splits():
    import numpy as np

    assert h.causal_corporate_actions([object()]) == ()
    rets = np.array([-0.005] * 47 + [0.30])
    pos, splits = h.distinct_cpcv_split_positives(rets)
    assert splits == 56
    assert 0 < pos < splits


def test_reconciliation_binds_merit_and_mismatches_fail_closed(tmp_path):
    import hashlib
    import json
    from types import SimpleNamespace
    from uuid import uuid4

    import duckdb
    from scripts import generate_ledger_broker_reconciliation as rec

    class Client:
        def __init__(self, uid, pos):
            self.account = SimpleNamespace(id=uid)
            self.positions = pos

        def get_account(self):
            return self.account

        def get_all_positions(self):
            return self.positions

    def pos(symbol, side, qty):
        return SimpleNamespace(symbol=symbol, side=side, qty=qty)

    hypothesis = "TEST"
    (tmp_path / rec.merit.DOSSIER_FILE).write_text(json.dumps({"hypothesis_id": hypothesis}))
    clients = {}
    for i, (lane, name) in enumerate(rec.merit.PAPER_LEDGERS.items()):
        uid = uuid4()
        clients[lane] = Client(uid, [pos("PLTR", "long", "3"), pos("MRVL", "short", "-1.25")])
        with duckdb.connect(str(tmp_path / name)) as db:
            db.execute("CREATE TABLE paper_daily_fuse(account_id UUID)")
            db.execute("INSERT INTO paper_daily_fuse VALUES (?)", [uid])
            db.execute(
                """CREATE TABLE paper_entry_decisions(symbol TEXT, side TEXT,
                entry_qty DECIMAL(18,6), closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ,
                dossier_hypothesis_id TEXT, close_cause TEXT, origin TEXT, macro_regime INTEGER,
                entry_authority TEXT, client_order_id TEXT)"""
            )
            db.execute(
                """INSERT INTO paper_entry_decisions VALUES
            ('PLTR','LONG',1,NULL,now(),'TEST',NULL,'TREND_ALIGNED_LONG',1,'AUTONOMOUS',?),
            ('PLTR','LONG',2,NULL,now(),'TEST',NULL,'TREND_ALIGNED_LONG',1,'AUTONOMOUS',?),
            ('MRVL','SHORT',1.25,NULL,now(),NULL,NULL,'DIRECT_SHORT_ETB',-1,'AUTONOMOUS',?),
            ('PLTR','LONG',7,'2025-09-16 00:45:00+00','2025-09-16 00:10:00+00','TEST',
             'HARNESS_EXIT_FILLED','TREND_ALIGNED_LONG',1,'AUTONOMOUS',?)""",
                [f"test-{i}-{j}" for j in range(4)],
            )
            db.execute(
                "CREATE TABLE paper_tca_fills("
                "ts_utc TEXT, symbol TEXT, side TEXT, filled_qty DECIMAL(18,6))"
            )
            db.execute(
                """INSERT INTO paper_tca_fills VALUES
            (CAST(now() AS VARCHAR),'PLTR','BUY',1),
            (CAST(now() AS VARCHAR),'PLTR','BUY',2),
            (CAST(now() AS VARCHAR),'MRVL','SELL',1.25)"""
            )
    receipt = rec.generate_ledger_broker_reconciliation(tmp_path, clients)
    lane = "ALPACA_PA1"
    assert receipt["all_reconciled"]
    assert (
        receipt["accounts"][lane]["account_sha256"]
        == hashlib.sha256(str(clients[lane].account.id).encode()).hexdigest()
    )
    assert all(str(c.account.id) not in json.dumps(receipt) for c in clients.values())
    summary = rec.summarize_merit_blockers(tmp_path)
    assert summary["reconciliation"]["status"] == "pass"
    assert summary["bound_rows"] == 9 and summary["ledgers_with_dossier_hypothesis_id"] == 3
    assert summary["dossier_bound"]["LONG"] == {
        "attributable_rows": 9,
        "round_trips": 3,
        "sessions": 1,
        "regimes": 1,
        "round_trips_without_regime": 0,
        "supervised_exits": 3,
    }
    clients[lane].positions = [pos("PLTR", "short", "3"), pos("MRVL", "short", "-1.5")]
    delta = rec.generate_ledger_broker_reconciliation(tmp_path, clients)
    assert not delta["all_reconciled"]
    assert delta["accounts"][lane]["unreconciled_delta_count"] == 3
    assert rec.summarize_merit_blockers(tmp_path)["reconciliation"]["status"] == "fail"
    clients[lane].account.id = uuid4()
    out = rec.generate_ledger_broker_reconciliation(tmp_path, clients)
    assert {"kind": "ACCOUNT_SHA256_MISMATCH"} in out["accounts"][lane]["deltas"]
    assert rec.summarize_merit_blockers(tmp_path)["reconciliation"]["status"] == "missing"
    del clients[lane]
    out = rec.generate_ledger_broker_reconciliation(tmp_path, clients)
    assert out["accounts"][lane]["status"] == rec.DELTA
    assert not out["accounts"][lane]["positions_compared"]


def test_reconciliation_does_not_expose_exception_messages(tmp_path):
    from scripts import generate_ledger_broker_reconciliation as rec

    class Broker:
        def get_account(self):
            raise ConnectionError("sensitive error text")

    receipt = rec.generate_ledger_broker_reconciliation(
        tmp_path, dict.fromkeys(rec.merit.PAPER_LEDGERS, Broker())
    )
    assert "sensitive error text" not in str(receipt)
    assert all(
        a["status"] == rec.DELTA and a["unreconciled_delta_count"] > 0
        for a in receipt["accounts"].values()
    )


def test_cli_builds_only_named_paper_clients(monkeypatch):
    from scripts import generate_ledger_broker_reconciliation as rec

    calls = []

    def build(key, secret, *, paper):
        calls.append((key, secret, paper))
        return object()

    monkeypatch.setattr(rec, "TradingClient", build)
    for lane in rec.merit.PAPER_LEDGERS:
        suffix = "_SECRET" if lane == "ALPACA_PA1" else "_SECRET_KEY"
        monkeypatch.setenv(lane + "_API_KEY", "fixture")
        monkeypatch.setenv(lane + suffix, lane)
        assert rec._paper_client(lane) is not None
        monkeypatch.delenv(lane + suffix)
        assert rec._paper_client(lane) is None
    assert calls == [("fixture", lane, True) for lane in rec.merit.PAPER_LEDGERS]


@pytest.mark.parametrize(
    ("sym", "side", "qty"),
    [
        ("PLTR", "LONG", "NaN"),
        ("PLTR", "LONG", "0"),
        ("PLTR", "LONG", "-5"),
        ("PLTR", "UNKNOWN", "1"),
        ("../unsafe", "LONG", "1"),
    ],
)
def test_malformed_exposures_cannot_reconcile(sym, side, qty):
    from scripts import generate_ledger_broker_reconciliation as rec

    with pytest.raises(ValueError):
        rec._amount(sym, side, qty, broker=True)


def test_reconciliation_unfilled_partial_adopted_and_live_collision(tmp_path):
    from types import SimpleNamespace
    from uuid import uuid4

    import duckdb
    from scripts import generate_ledger_broker_reconciliation as rec

    class Client:
        def __init__(self, uid, pos):
            self.account = SimpleNamespace(id=uid)
            self.positions = pos

        def get_account(self):
            return self.account

        def get_all_positions(self):
            return self.positions

    def pos(symbol, side, qty):
        return SimpleNamespace(symbol=symbol, side=side, qty=qty)

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    clients = {}
    uids = {}
    for _i, (lane, name) in enumerate(rec.merit.PAPER_LEDGERS.items()):
        uid = uuid4()
        uids[lane] = uid
        clients[lane] = Client(uid, [] if lane != "ALPACA_PA1" else [pos("PLTR", "long", "3")])
        with duckdb.connect(str(manifests_dir / name)) as db:
            db.execute("CREATE TABLE paper_daily_fuse(account_id UUID)")
            db.execute("INSERT INTO paper_daily_fuse VALUES (?)", [uid])
            db.execute(
                """CREATE TABLE paper_entry_decisions(symbol TEXT, side TEXT,
                entry_qty DECIMAL(18,6), closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ,
                adopted_external BOOLEAN, client_order_id TEXT)"""
            )
            db.execute(
                "CREATE TABLE paper_tca_fills("
                "ts_utc TEXT, symbol TEXT, side TEXT, filled_qty DECIMAL(18,6))"
            )
            if lane == "ALPACA_PA1":
                # Requested 10, filled 4, exited 1 -> expected 3 net filled.
                db.execute(
                    "INSERT INTO paper_entry_decisions VALUES "
                    "('PLTR','LONG',10,NULL,now(),FALSE,'p1-open')"
                )
                db.execute(
                    "INSERT INTO paper_tca_fills VALUES "
                    "(CAST(now() AS VARCHAR),'PLTR','BUY',4),"
                    "(CAST(now() AS VARCHAR),'PLTR','SELL',1)"
                )
            elif lane == "ALPACA_PA2":
                # Unfilled 10-share entry: 0 fills in paper_tca_fills -> expected 0.
                db.execute(
                    "INSERT INTO paper_entry_decisions VALUES "
                    "('NVDA','LONG',10,NULL,now(),FALSE,'p2-open')"
                )
    clean = rec.generate_ledger_broker_reconciliation(manifests_dir, clients)
    assert clean["all_reconciled"]

    # Unrelated 10-share broker position must NOT reconcile against an unfilled 10-share order.
    clients["ALPACA_PA2"].positions = [pos("NVDA", "long", "10")]
    delta = rec.generate_ledger_broker_reconciliation(manifests_dir, clients)
    assert not delta["all_reconciled"]
    assert any(d["kind"] == "POSITION_DELTA" for d in delta["accounts"]["ALPACA_PA2"]["deltas"])

    # Reset PA2 broker flat and test live ledger identity collision in --summary.
    clients["ALPACA_PA2"].positions = []
    assert rec.generate_ledger_broker_reconciliation(manifests_dir, clients)["all_reconciled"]
    live_path = tmp_path / rec.merit.LIVE_LEDGER
    live_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(live_path)) as ldb:
        ldb.execute("CREATE TABLE paper_daily_fuse(account_id UUID)")
        ldb.execute("INSERT INTO paper_daily_fuse VALUES (?)", [uids["ALPACA_PA1"]])
    summary = rec.summarize_merit_blockers(manifests_dir)
    assert summary["reconciliation"]["status"] == "missing"
    assert "RECONCILIATION_LEDGER_BINDING_MISSING" in summary["reconciliation"]["reasons"]

    # Adopted open position without fill evidence must fail closed.
    with duckdb.connect(str(manifests_dir / rec.merit.PAPER_LEDGERS["ALPACA_PA3"])) as db:
        db.execute(
            "INSERT INTO paper_entry_decisions VALUES ('SOXL','LONG',5,NULL,now(),TRUE,'p3-adopt')"
        )
    adopted = rec.generate_ledger_broker_reconciliation(manifests_dir, clients)
    assert adopted["accounts"]["ALPACA_PA3"]["status"] == rec.DELTA
    assert not adopted["accounts"]["ALPACA_PA3"]["positions_compared"]

    # Missing paper_tca_fills with an open decision must fail closed.
    with duckdb.connect(str(manifests_dir / rec.merit.PAPER_LEDGERS["ALPACA_PA1"])) as db:
        db.execute("DROP TABLE paper_tca_fills")
    no_fills = rec.generate_ledger_broker_reconciliation(manifests_dir, clients)
    assert no_fills["accounts"]["ALPACA_PA1"]["status"] == rec.DELTA
    assert not no_fills["accounts"]["ALPACA_PA1"]["positions_compared"]
