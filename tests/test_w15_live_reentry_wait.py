"""The live account waits 60 seconds after every exit before it enters that side again."""

import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest
from tests import test_live_tiers as tiers

from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


@pytest.mark.parametrize("age", [20, 61])
def test_live_supervisor_waits_after_an_exit_that_only_the_ledger_knows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, age: int
) -> None:
    """A stop at the broker sold the share, bought at 100, with the guard's stop at 101."""
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "false")
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100.00")

    def exit_and_print(ctx: SimpleNamespace) -> None:
        with duckdb.connect(str(ctx.farm.lanes["ALPACA_LIVE1"].duckdb_path)) as db:
            pf._ensure_entry_decisions_table(db)
            db.execute(
                "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decision_price, "
                "active_stop, entry_qty, decided_at, closed_at) VALUES ('earlier', 'NVDA', 'LONG', "
                "100, 101, 1, now() - INTERVAL 1 HOUR, now() - to_seconds(?))",
                [age],
            )
        sim.reset_call_log()
        ctx.sip.deliver("NVDA", "100.00")

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=4,
        scan_doc=tiers._scan_with_one_mover("RTH", "LONG")[0],
        script={3: exit_and_print},
        cadence=3600.0,
    )
    entries = [call.payload["side"] for call in sim.calls("submit_order")]
    blocks = run.farm.lanes["ALPACA_LIVE1"].counters.get("reentry_cooldown_blocks", 0)
    assert (entries, blocks) == ((["buy"], 0) if age == 61 else ([], 1))
