import pytest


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
