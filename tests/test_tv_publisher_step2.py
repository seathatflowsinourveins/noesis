"""Recurring publisher controls on private, fictional inputs through the production CLI."""

import hashlib
import json
import shutil
from datetime import timedelta
from time import perf_counter

import duckdb
import pytest
from tests.test_tv_publisher_integration import INSTANT, _observer, _scan
from tests.test_tv_publisher_integration import frozen_release as frozen_release

from tier0_sota.live import ranking_contract as rc
from tier0_sota.tv import publisher as p


@pytest.fixture
def tick(tmp_path, monkeypatch, frozen_release, capsys, no_live_broker_access):
    release, digest = frozen_release
    scan = tmp_path / "scan.json"
    _scan(scan, digest=digest)
    for name in ("out", "state"):
        (tmp_path / name).mkdir(mode=0o700)

    def run(seconds=1, *, out=None, state=None, source=release, status="pass", code=0):
        monkeypatch.setattr(p, "_capture_publication_clock", lambda _: _observer(seconds))
        monkeypatch.setattr(p, "_wall_now", lambda: INSTANT + timedelta(seconds=seconds))
        monkeypatch.setattr(p, "monotonic_ns", lambda: 1)
        result = p.main(
            [
                "publish",
                "--movers",
                str(scan),
                "--release-dir",
                str(source),
                "--out-dir",
                str(out or tmp_path / "out"),
                "--state-dir",
                str(state or tmp_path / "state"),
            ]
        )
        line = capsys.readouterr()
        assert (result, line.err) == (code, "")
        digest, stamp, verdict = line.out.strip().split(maxsplit=2)
        assert verdict == status
        return digest, stamp

    return run


def verify_outputs(out, stamp):
    for name in p.OUTPUTS:
        data = (out / name).read_bytes()
        receipt = json.loads((out / (name + ".receipt.json")).read_bytes())
        assert receipt["published_at_utc"] == stamp
        assert receipt["byte_length"] == len(data)
        assert (
            receipt["readback_sha256"]
            == receipt["document_sha256"]
            == hashlib.sha256(data).hexdigest()
        )
    return p.verify_display_bytes(
        *[
            (out / name).read_bytes()
            for name in (
                p.WATCH_FILE,
                p.PAYLOAD_FILE,
                p.WATCH_FILE + ".receipt.json",
                p.PAYLOAD_FILE + ".receipt.json",
            )
        ]
    )


@pytest.mark.parametrize(
    "case",
    ["linked-state", "mode", "owner", "same", "pack", "ancestor", "ledger", "lock", "snapshots"],
)
def test_private_path_refusal_phase(tmp_path, tick, monkeypatch, case):
    out, state = tmp_path / "out", tmp_path / "state"
    real_state = state
    if case == "linked-state":
        state = tmp_path / "state-link"
        state.symlink_to(real_state, target_is_directory=True)
    elif case == "mode":
        state.chmod(0o750)
    elif case == "owner":
        monkeypatch.setattr(p.os, "geteuid", lambda: state.stat().st_uid + 1)
    elif case == "same":
        state = out
    elif case in ("pack", "ancestor"):
        pack = tmp_path / "tv_sota_pack"
        pack.mkdir(mode=0o700)
        if case == "ancestor":
            alias = tmp_path / "alias"
            alias.symlink_to(pack, target_is_directory=True)
            pack = alias
        out = pack / "out"
        out.mkdir(mode=0o700)
    else:
        names = {
            "ledger": "tv_publisher_ledger.duckdb",
            "lock": "tv_publisher.lock",
            "snapshots": "snapshots",
        }
        target = tmp_path / "unrelated"
        if case == "snapshots":
            target.mkdir(mode=0o700)
        (state / names[case]).symlink_to(target, target_is_directory=case == "snapshots")
    _, stamp = tick(
        out=out,
        state=state,
        status="failed export" if case == "snapshots" else "failed evaluation",
        code=1,
    )
    if case == "snapshots":
        verify_outputs(out, stamp)
        assert not list(target.iterdir())
    else:
        assert not list(out.iterdir())
        expected = {
            "ledger": {"tv_publisher.lock", "tv_publisher_ledger.duckdb"},
            "lock": {"tv_publisher.lock"},
        }.get(case, set())
        assert {f.name for f in real_state.iterdir()} == expected


def test_lock_preparation_and_argument_refusals(tmp_path, tick, monkeypatch, capsys):
    out = tmp_path / "out"
    with p.publisher_ledger(out, tmp_path / "state"):
        tick(status="failed lock-busy", code=1)

    def fail(*args, **kwargs):
        raise ValueError("fictional preparation failure")

    monkeypatch.setattr(p, "_generation_evaluator", fail)
    tick(status="failed preparation", code=1)
    assert not list(out.iterdir())
    with pytest.raises(SystemExit) as error:
        p.main(["publish"])
    assert error.value.code == 2 and capsys.readouterr().out == ""


@pytest.mark.parametrize("preserved", [False, True])
def test_repeat_tick_age_deadlines_and_growth(
    tmp_path, tick, monkeypatch, preserved, record_testsuite_property
):
    out, state = tmp_path / "out", tmp_path / "state"
    store = p._store_visible
    calls = []

    def track(db, folder, proof, doc, **kwargs):
        calls.append((proof["output"], kwargs.get("deadline_ns")))
        return store(db, folder, proof, doc, **kwargs)

    monkeypatch.setattr(p, "_store_visible", track)
    measurements = []
    for number, seconds in enumerate((1, 2, 3, 4, 5, 181), 1):
        if not preserved:
            for file in out.iterdir():
                file.unlink()
        start = perf_counter()
        _, stamp = tick(seconds, status="unavailable" if seconds == 181 else "pass")
        display = verify_outputs(out, stamp)
        assert display.publication.published_at_utc == stamp
        assert display.source_scan.unavailable_reason == (
            "UNAVAILABLE_STALE" if seconds == 181 else None
        )
        assert calls == [
            (p.META_FILE, 2_000_000_001),
            (p.ALERT_FILE, 2_000_000_001),
            (p.WATCH_FILE, None),
            (p.PAYLOAD_FILE, None),
        ]
        calls.clear()
        mtime = (out / p.WATCH_FILE).stat().st_mtime_ns
        if number == 1:
            original_mtime = mtime
        elif preserved and seconds < 181:
            assert mtime == original_mtime
        snapshots = sorted((state / "snapshots").iterdir())
        assert len(snapshots) == min(number, 2)
        current = snapshots[-1]
        manifest = json.loads((current / "manifest.json").read_bytes())
        assert set(manifest["tables"]) == set(p.LEDGER_TABLES)
        assert manifest["tables"]["tv_publication_receipts"]["rows"] == number * 4
        measurements.append(
            (number, perf_counter() - start, sum(f.stat().st_size for f in current.iterdir()))
        )
    record_testsuite_property(
        f"ticks_elapsed_seconds_and_snapshot_bytes_preserved_{preserved}", json.dumps(measurements)
    )


@pytest.mark.parametrize("corrupt", [False, True])
def test_interrupted_confirmation_then_next_tick(tmp_path, tick, monkeypatch, corrupt):
    out, state = tmp_path / "out", tmp_path / "state"
    original = p._confirm

    def interrupt(db, folder, proof, **kwargs):
        if corrupt:
            (folder / proof["output"]).write_bytes(b"fictional mismatched content")
            return original(db, folder, proof, **kwargs)
        raise OSError("fictional interrupted readback")

    with monkeypatch.context() as patch:
        patch.setattr(p, "_confirm", interrupt)
        tick(status="mismatch" if corrupt else "failed no-same-tick-receipt", code=1)
    assert {f.name for f in out.iterdir()} == {p.META_FILE}
    db_file = state / "tv_publisher_ledger.duckdb"
    with duckdb.connect(str(db_file), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (0,)
    _, stamp = tick(2)
    verify_outputs(out, stamp)
    with duckdb.connect(str(db_file), read_only=True) as db:
        assert db.execute(
            "SELECT count(*) FROM tv_publication_receipts WHERE confirmed_by='NEXT_TICK'"
        ).fetchone() == (0 if corrupt else 1,)


@pytest.mark.parametrize("preserved", [False, True])
def test_clock_back_between_ticks(tmp_path, tick, preserved):
    out = tmp_path / "out"
    tick(10)
    for seconds in (7, 9):
        if not preserved:
            for file in out.iterdir():
                file.unlink()
        _, stamp = tick(seconds, status="failed export", code=1)
        verify_outputs(out, stamp)
    assert len(list((tmp_path / "state" / "snapshots").iterdir())) == 1
    _, stamp = tick(11)
    verify_outputs(out, stamp)


def test_release_cutover(tmp_path, tick, frozen_release, monkeypatch):
    original, digest = frozen_release
    assert tick()[0] == digest
    release = tmp_path / "second-release"
    shutil.copytree(original, release)
    marker = release / "src" / "fictional_release_marker.txt"
    marker.write_bytes(b"fictional second release\n")
    records = "".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(release).as_posix()}\n"
        for f in sorted((release / "src").rglob("*"))
        if f.is_file()
    )
    new_digest = hashlib.sha256(records.encode()).hexdigest()
    (release / "RELEASE_MANIFEST.sha256").write_text(
        f"# tier0-live-release v1\n# files_sha256={new_digest}\n" + records
    )
    assert new_digest != digest
    tick(2, source=release, status="failed release-unverified", code=1)
    resolve = rc.resolve_running_code_digest
    monkeypatch.setattr(rc, "resolve_running_code_digest", lambda: resolve(release))
    actual, stamp = tick(3, source=release, status="unavailable")
    assert actual == new_digest
    assert (
        verify_outputs(tmp_path / "out", stamp).source_scan.unavailable_reason
        == "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"
    )
    _scan(tmp_path / "scan.json", digest=new_digest)
    actual, stamp = tick(4, source=release)
    assert actual == new_digest
    verify_outputs(tmp_path / "out", stamp)
