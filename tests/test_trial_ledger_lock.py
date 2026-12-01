import json
import os
from multiprocessing import get_context
from pathlib import Path
from threading import Barrier

import pytest

from tier0_sota.provenance import append_trial_ledger_entry

fcntl = pytest.importorskip("fcntl")

_WRITERS = 8
_APPENDS = 25


def _append_batch(ledger: Path, increment: int, barrier: Barrier) -> None:
    for index in range(_APPENDS):
        barrier.wait(timeout=60)
        append_trial_ledger_entry(
            ledger,
            study_id=f"study-{increment}",
            compounding_run_id=f"{increment}-{index}",
            trials_evaluated=increment,
            prior_k=0,
        )


def test_concurrent_trial_ledger_appends(tmp_path: Path) -> None:
    ledger = tmp_path / "prewall_trial_ledger.jsonl"
    ctx = get_context("spawn")
    barrier = ctx.Barrier(_WRITERS)
    writers = [
        ctx.Process(target=_append_batch, args=(ledger, increment, barrier))
        for increment in range(1, _WRITERS + 1)
    ]
    try:
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(timeout=120)
            assert writer.exitcode == 0
    finally:
        for writer in writers:
            if writer.is_alive():
                writer.terminate()
                writer.join()

    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    totals = [row["cumulative_K_after"] for row in rows]
    assert len(rows) == _WRITERS * _APPENDS
    assert len(set(totals)) == len(rows)
    prior = 0
    for row in rows:
        assert row["prior_cumulative_K"] == prior
        assert row["cumulative_K_after"] == prior + row["trials_evaluated"] > prior
        prior = row["cumulative_K_after"]
    assert totals[-1] == _APPENDS * sum(range(1, _WRITERS + 1))


def test_study_writer_is_excluded_through_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "prewall_trial_ledger.jsonl"
    fsync = os.fsync
    observed = []

    def verify_and_sync(fd: int) -> None:
        with ledger.open("a+", encoding="utf-8") as study_writer:
            study_writer.seek(0)
            observed.append(json.load(study_writer)["cumulative_K_after"])
            with pytest.raises(BlockingIOError):
                fcntl.flock(study_writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fsync(fd)

    monkeypatch.setattr(os, "fsync", verify_and_sync)
    append_trial_ledger_entry(
        ledger, study_id="lock-target", compounding_run_id="one", trials_evaluated=1, prior_k=0
    )
    assert observed == [1]
