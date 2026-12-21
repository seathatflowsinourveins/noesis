"""Restore checks and native two-store fixtures under pytest's temp root."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRITER = (ROOT / "scripts/tier0_ext4_restic_backup.sh").read_text()
RESTIC = shutil.which("restic")
UNIT = "systemd/system/tier0-wsl-cache-reclaim.timer"
WANTS = "systemd/system/timers.target.wants"
LINKS = {
    "guard_timer_link": "tier0-workstation-sota-guard.timer",
    "convergence_timer_link": "tier0-multi-runtime-convergence.timer",
}
LINK_OK = {"present": True, "is_link": True, "target_matches": True}


def make_timer_links(etc):
    wants = etc / WANTS
    wants.mkdir(parents=True)
    for name in LINKS.values():
        # Dangling targets exercise readlink without following either timer.
        (wants / name).symlink_to(f"../{name}")


def check_restore(tmp_path, case):
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"verified_restore_ok": true}')
    result = subprocess.run(
        [
            "/bin/bash",
            "-euc",
            'source "$1"; select_system_config "$2"; RECEIPT_PATH="$3"; '
            'digest=$(verify_system_restore "$4"); '
            '[[ "${SYSTEM_CONFIG[0]}" == "$VERIFY_UNIT" && ${#SYSTEM_CONFIG[@]} == 3 ]]; '
            'if [[ $5 == source-drift ]]; then echo changed >> "$VERIFY_UNIT"; fi; '
            'verify_system_restore "$4" "$6" "$digest"',
            "_",
            str(ROOT / "scripts/tier0_ext4_restic_backup.sh"),
            str(tmp_path / "etc"),
            str(receipt),
            sys.executable,
            case,
            str(tmp_path / "restore"),
        ],
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return json.loads(result.stdout), None
    doc = json.loads(receipt.read_bytes())
    assert result.returncode == 1, result.stderr
    assert doc["verified_restore_ok"] is doc["primary_z"]["verified_restore_ok"] is False
    reason = doc["primary_z"]["status"]
    assert doc["exit_code"] == 1 and reason in result.stderr
    assert "tier0-" not in result.stderr + receipt.read_text()
    return doc["verified_restore_files"], reason


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("exact", None),
        ("changed", "unit_sha256_mismatch"),
        ("missing", "unit_restore_missing"),
        ("linked", "unit_restore_not_regular"),
        ("no-source", "unit_source_missing"),
        ("source-link", "unit_source_not_regular"),
        ("source-drift", "unit_source_changed"),
    ],
)
def test_unit_restore(tmp_path, case, reason):
    # Source only the writer's selection and verification functions. No repository required.
    etc = tmp_path / "etc"
    source = etc / UNIT
    source.parent.mkdir(parents=True)
    restored = tmp_path / "restore" / source.relative_to("/")
    restored.parent.mkdir(parents=True)
    make_timer_links(etc)
    make_timer_links(tmp_path / "restore" / etc.relative_to("/"))
    data = b"[Timer]\nOnBootSec=10m\n"
    source.write_bytes(data)
    if case == "linked":
        restored.symlink_to(source)
    elif case != "missing":
        restored.write_bytes(data.rstrip() if case == "changed" else data)
    if case in ("no-source", "source-link"):
        source.unlink()
    if case == "source-link":
        source.symlink_to(restored)
    files, failure = check_restore(tmp_path, case)
    assert failure == reason
    assert files["systemd_unit"]["match"] is (reason is None)
    if not reason:
        assert files == {"systemd_unit": {"match": True}, **dict.fromkeys(LINKS, LINK_OK)}


@pytest.mark.parametrize("key", LINKS)
@pytest.mark.parametrize("case", ["missing", "target_mismatch", "not_link"])
def test_timer_link_restore_rejects(tmp_path, key, case):
    etc = tmp_path / "etc"
    restored = tmp_path / "restore" / etc.relative_to("/")
    for root in (etc, restored):
        make_timer_links(root)
        (root / UNIT).write_bytes(b"[Timer]\n")
    link = restored / WANTS / LINKS[key]
    link.unlink()
    if case == "target_mismatch":
        link.symlink_to(f"../{link.name}\n")
    elif case == "not_link":
        link.write_text(f"../{link.name}")
    files, failure = check_restore(tmp_path, case)
    assert failure == f"{key}_{case}"
    assert files.pop(key) == {
        "present": case != "missing",
        "is_link": case == "target_mismatch",
        "target_matches": False,
    }
    assert files.pop("systemd_unit") == {"match": True}
    assert list(files.values()) == [LINK_OK]


class Job:
    def __init__(self, root: Path):
        if not RESTIC:
            pytest.skip("native restic required")
        self.root = root
        self.home = root / "home"
        self.etc = self.home / "etc"
        self.primary = root / "primary"
        self.secondary = root / "secondary"
        self.output = ""
        self.env = {
            "HOME": str(self.home),
            "TMPDIR": str(root),
            "TZ": "UTC",
            "PATH": str(Path(RESTIC).parent) + os.pathsep + os.defpath,
            "GOMAXPROCS": "1",
            "TIER0_REPO_ROOT": str(root),
            "TIER0_RESTIC_RECEIPT_PATH": str(root / "receipt.json"),
            "RESTIC_REPOSITORY": str(self.primary),
            "TIER0_RESTIC_SECONDARY_REPOSITORY": str(self.secondary),
        }
        for name in (
            ".config/file",
            ".local/state/file",
            "sota-data/manifests/paper_lane_pa1.duckdb",
            "tier0-sota-state/prod_sync_last_applied_sha",
            ".orca/bots/noesis-release-ops/MEMORY.md",
            f"etc/{UNIT}",
            "etc/systemd/system/tier0-unit.service",
            "etc/systemd/system/tier0-unit.service.d/override.conf",
            "etc/systemd/system/tier0-unit.service.d/extra.bak",
            "etc/noesis/nested/control",
            "etc/noesis/excluded.log",
        ):
            path = self.home / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        make_timer_links(self.etc)
        for name, target in ((".venv/bin/python", sys.executable), ("src", ROOT / "src")):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target)
        for store in (self.primary, self.secondary):
            self.restic(store, "init")

    def restic(self, store: Path, *args: str) -> str:
        assert RESTIC
        assert store in (self.primary, self.secondary)
        assert "--prune" not in args and ("forget" not in args or "--dry-run" in args)
        return subprocess.run(
            [RESTIC, "--insecure-no-password", "-r", str(store), *args],
            cwd=self.root,
            env=self.env,
            check=True,
            text=True,
            capture_output=True,
            timeout=60,
        ).stdout

    def run(self, script: str = WRITER) -> str:
        # Use the real writer with disposable inputs and only native dry-run retention.
        script = script.replace("select_system_config /etc", 'select_system_config "$HOME/etc"')
        script = script.replace('--password-file "$RESTIC_PASSWORD_FILE"', "")
        script = script.replace(
            '--from-password-file "$RESTIC_PASSWORD_FILE"', "--from-insecure-no-password"
        )
        script = script.replace("export RESTIC_PASSWORD_FILE=", "RESTIC_PASSWORD_FILE=/dev/null #")
        # The test root itself can be under ~/.cache. Keep the exclusion under fake HOME.
        script = script.replace("**/.cache\n", "$HOME/**/.cache\n")
        script = script.replace("restic ", "restic --insecure-no-password ")
        script = script.replace("--prune", "--dry-run")
        assert "select_system_config /etc" not in script and "--prune" not in script
        writer = self.root / "writer"
        writer.write_text(script)
        proc = subprocess.run(
            ["/bin/bash", "-e", str(writer)],
            umask=0o022,
            cwd=self.root,
            env=self.env,
            check=False,
            text=True,
            capture_output=True,
            timeout=90,
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout

    def receipt(self, script: str = WRITER) -> dict[str, Any]:
        self.output = self.run(script)
        return json.loads((self.root / "receipt.json").read_text())

    def rows(self, store: Path) -> list[dict[str, Any]]:
        return json.loads(self.restic(store, "snapshots", "--json"))


@pytest.fixture(scope="module")
def captured(tmp_path_factory: pytest.TempPathFactory) -> tuple[Job, dict[str, Any]]:
    job = Job(tmp_path_factory.mktemp("captured"))
    units = job.etc / "systemd/system"
    wants = units / "multi-user.target.wants"
    wants.mkdir()
    for name, target in (
        ("tier0-unit.service", "../tier0-unit.service"),
        ("sota-example.timer", "/absent/invented.timer"),
        ("other.service", "../tier0-unit.service"),
        ("tier0-wrong.bak", "../tier0-unit.service"),
    ):
        link = wants / name
        link.symlink_to(target)
        stamp = 1234567890123456789
        os.utime(link, ns=(stamp, stamp), follow_symlinks=False)
    (wants / "tier0-regular.service").touch()
    (units / "fake.target.wants").symlink_to(wants)
    # Observe actual creation permissions at the caller before any chmod.
    observe = 'Path(sys.argv[11] + ".initial").write_text(str(tmp.stat().st_mode))'
    script = WRITER.replace(
        "stream.write(payload)", f"if mode == 0o600: {observe}\n        stream.write(payload)"
    )
    script = script.replace("os.chmod(tmp, 0o644)", observe + "\nos.chmod(tmp, 0o644)")
    receipt = job.receipt(script)
    job.restic(job.primary, "restore", receipt["snapshot_id"], "--target", str(job.root / "out"))
    return job, receipt


def test_first_copy_and_checks(captured, tmp_path, subtests: pytest.Subtests):
    job, receipt = captured
    (row,) = job.rows(job.secondary)
    assert row["original"] == receipt["snapshot_id"] == receipt["primary_z"]["snapshot_id"]
    assert receipt["secondary_c"]["snapshot_id"] == row["id"]
    assert receipt["verified_restore_ok"] and len(receipt["verified_restore_files"]) == 6
    assert receipt["verified_restore_files"]["systemd_unit"]["match"] is True
    for key in LINKS:
        assert receipt["verified_restore_files"][key] == LINK_OK
    assert receipt["secondary_c"]["restic_copy_ok"] and receipt["secondary_c"]["restic_check_ok"]

    # Restic cmd_copy.go changed the verbose saved line in 0.19. Keep both
    # formats under test with real snapshots, independent of the installed CLI.
    output = '> "$WORK_TMP/copy.log"'
    assert WRITER.count(output) == 1
    saved = r"^snapshot [0-9a-f]{8} saved(, copied from source snapshot [0-9a-f]{8})?$"
    source = "${SNAPSHOT_ID:0:8}"
    rotate = "0123456789abcdef 123456789abcdef0"
    wrong = f"$(echo {source} | tr {rotate})"
    suffix = "saved, copied from source snapshot"
    skip = rf"skipping source snapshot {source}, was already copied to snapshot \1"
    for name, edit, action, valid in (
        ("0.18", "s/ saved.*/ saved/", "written", True),
        ("0.19+", f"s/ saved.*/ {suffix} {source}/", "written", True),
        ("wrong-source", f"s/ saved.*/ {suffix} {wrong}/", "unknown", False),
        ("malformed", f"s/ saved.*/ {suffix} truncated/", "unknown", False),
        ("duplicate", "p", "unknown", False),
        ("save-and-skip", rf"p;s/^snapshot ([0-9a-f]+) saved.*/{skip}/", "unknown", False),
        (
            "wrong-destination",
            r"s/^snapshot ([0-9a-f]+) saved.*/\1/;"
            "y/0123456789abcdef/123456789abcdef0/;s/.*/snapshot & saved/",
            "written",
            False,
        ),
    ):
        with subtests.test(message=name):
            copy = Job(tmp_path / name)
            script = WRITER.replace(output, f'| sed -E -e "/{saved}/!b" -e "{edit}" {output}')
            result = copy.receipt(script)["secondary_c"]
            (destination,) = copy.rows(copy.secondary)
            assert result["copy_action"] == action
            if valid:
                assert result["snapshot_id"] == destination["id"]
                assert result["snapshot_id_unproven_reason"] is None
            else:
                assert result["snapshot_id"] is None
                assert result["snapshot_id_unproven_reason"] == "copy_output_mismatch"


def test_wants_restore(captured):
    job, _ = captured
    source = job.etc / "systemd/system/multi-user.target.wants"
    restored = job.root / "out" / source.relative_to("/")
    assert {p.name for p in restored.iterdir()} == {"tier0-unit.service", "sota-example.timer"}
    for link in restored.iterdir():
        expected = source / link.name
        assert link.is_symlink() and link.readlink() == expected.readlink()
        assert link.lstat().st_mtime_ns == expected.lstat().st_mtime_ns
    assert not (restored.parent / "fake.target.wants").exists()


def test_system_config_digests(captured):
    job, receipt = captured
    files = {}
    for name in (
        UNIT,
        *(f"{WANTS}/{name}" for name in LINKS.values()),
        "systemd/system/tier0-unit.service",
        "systemd/system/tier0-unit.service.d/override.conf",
        "systemd/system/multi-user.target.wants/tier0-unit.service",
        "systemd/system/multi-user.target.wants/sota-example.timer",
        "noesis/nested/control",
    ):
        path = job.etc / name
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        files[str(path)] = hashlib.sha256(data).hexdigest()
    assert receipt["system_config"]["count"] == len(files)
    assert inventory(job, receipt) == files


def inventory(job, receipt):
    config = receipt["system_config"]
    # The pre-custody draft stored the inventory inline.
    if "sha256" in config:
        return config["sha256"]
    detail = json.loads((job.root / config["detail_file"]).read_bytes())
    assert detail["snapshot_id"] == receipt["snapshot_id"]
    assert detail["count"] == config["count"] == len(detail["sha256"])
    return detail["sha256"]


@pytest.mark.parametrize(
    "kind", ["nested-name", "link-name", "nested-digest", "link-digest", "unit-name", "unit-digest"]
)
def test_omit_file_details_from_stdout(captured, kind):
    job, receipt = captured
    paths = {
        "nested": "noesis/nested/control",
        "link": "systemd/system/multi-user.target.wants/tier0-unit.service",
        "unit": UNIT,
    }
    path = job.etc / paths[kind.split("-")[0]]
    value = str(path) if kind.endswith("name") else inventory(job, receipt)[str(path)]
    assert value not in job.output
    assert value not in (job.root / "receipt.json").read_text()


def test_primary_summary(captured):
    job, receipt = captured
    public = json.loads(job.output)
    for doc in (receipt, public):
        assert doc["snapshot_id"] == doc["primary_z"]["snapshot_id"] == receipt["snapshot_id"]
        assert doc["primary_z"]["status"] == "OK"
        assert doc["verified_restore_ok"] is True and doc["exit_code"] == 0
        assert doc["live_execution_enabled"] is False
        assert doc["restic_version"] == receipt["restic_version"]
        assert doc["system_config"]["count"] == 8


def test_private_detail_permissions(captured):
    job, receipt = captured
    initial = stat.S_IMODE(int((job.root / "receipt.json.initial").read_text()))
    public = job.root / "receipt.json"
    detail = job.root / receipt["system_config"].get("detail_file", public.name)
    assert (initial, stat.S_IMODE(detail.stat().st_mode)) == (0o600, 0o600)
    assert stat.S_IMODE(public.stat().st_mode) == 0o644


def test_raw_bytes_only(tmp_path):
    job = Job(tmp_path)
    path = job.etc / "noesis/nested/control"
    target = "../invented"
    path.write_bytes(os.fsencode(target))
    regular = inventory(job, job.receipt())
    path.unlink()
    path.symlink_to(target)
    linked = job.receipt()
    assert inventory(job, linked) == regular
    assert "Paths and raw bytes only" in linked["system_config"]["description"]


def test_changed_target_preserves_neighbor(tmp_path):
    job = Job(tmp_path)
    path = job.etc / "noesis/link"
    path.symlink_to("../first")
    first = inventory(job, job.receipt())
    path.unlink()
    path.symlink_to("../second")
    second = inventory(job, job.receipt())
    assert first.pop(str(path)) != second.pop(str(path))
    assert first == second


def test_only_required_system_files(tmp_path):
    job = Job(tmp_path)
    unit = job.etc / UNIT
    (job.etc / "systemd/system/tier0-unit.service").unlink()
    shutil.rmtree(job.etc / "systemd/system/tier0-unit.service.d")
    shutil.rmtree(job.etc / "noesis")
    doc = job.receipt()
    assert inventory(job, doc)[str(unit)] == hashlib.sha256(unit.read_bytes()).hexdigest()
    assert json.loads(job.output)["system_config"]["count"] == 3


@pytest.mark.parametrize("kind", ["present", "missing", "legacy"])
def test_receipt_readers(captured, tmp_path, kind):
    job, receipt = captured
    path = tmp_path / "receipt.json"
    if kind == "legacy":
        receipt = {k: receipt[k] for k in ("exit_code", "finished_at_utc", "verified_restore_ok")}
    elif kind == "present" and "detail_file" in receipt["system_config"]:
        detail = job.root / receipt["system_config"]["detail_file"]
        (tmp_path / detail.name).hardlink_to(detail)
    path.write_text(json.dumps(receipt))
    pwsh = shutil.which("pwsh")
    assert pwsh
    for command in (
        [
            "/bin/bash",
            "-ec",
            'source scripts/preflight_resume.sh; check_restic_backup_receipt "$TEST_RECEIPT"',
        ],
        [
            pwsh,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            '$ErrorActionPreference="Stop"; . ./scripts/preflight_resume.ps1; '
            "Test-ResticBackupReceipt -Path $env:TEST_RECEIPT",
        ],
    ):
        result = subprocess.run(
            command,
            check=True,
            cwd=ROOT,
            env=dict(os.environ, TEST_RECEIPT=str(path)),
            capture_output=True,
            timeout=30,
            text=True,
        )
        assert "verified_restore_ok=true" in result.stdout


@pytest.mark.parametrize("tag", ["different", "tier0-ext4"])
def test_newer_neighbor(tmp_path, tag):
    job = Job(tmp_path)
    job.restic(job.secondary, "backup", "--time", "2099-01-01 00:00:00", "--tag", tag, str(job.etc))
    receipt = job.receipt()
    (row,) = [r for r in job.rows(job.secondary) if r.get("original") == receipt["snapshot_id"]]
    assert receipt["secondary_c"]["snapshot_id"] == row["id"]
    assert receipt["secondary_c"]["copy_action"] == "written"


COPY = (
    'restic -r "$SECONDARY_REPO" copy --from-repo "$RESTIC_REPOSITORY" '
    '--from-insecure-no-password "$SNAPSHOT_ID"\n'
)
DEST_TAG = 'restic -r "$SECONDARY_REPO" tag '


@pytest.mark.parametrize("case", ["retagged", "reused", "ambiguous", "missing"])
def test_copy_provenance(tmp_path, case):
    job = Job(tmp_path)
    script = WRITER
    before = ""
    if case == "retagged":
        before = (
            'restic tag --add revised "$SNAPSHOT_ID"\n'
            "SNAPSHOT_ID=$(restic snapshots --json | python3 -c 'import json,sys; "
            'print(json.load(sys.stdin)[0]["id"])\')\n'
        )
    if case in ("reused", "ambiguous"):
        before = COPY
    if case == "ambiguous":
        # restic 0.18.1 only persists direct exclusions in snapshot metadata.
        script = script.replace("--exclude-caches", "--exclude-caches --exclude invented.bak")
        before += DEST_TAG + "--add changed\n" + COPY + DEST_TAG + "--remove changed\n"
    if case == "missing":
        marker = ' --password-file "$RESTIC_PASSWORD_FILE" check'
        script = script.replace(marker, ' tag --add changed\nrestic -r "$SECONDARY_REPO" check')
    receipt = job.receipt(script.replace("COPY_STARTED_UTC=", before + "COPY_STARTED_UTC="))
    (source,) = job.rows(job.primary)
    rows = job.rows(job.secondary)
    assert len(rows) == (2 if case == "ambiguous" else 1)
    assert all(row["original"] == source.get("original", source["id"]) for row in rows)
    if case == "ambiguous":
        assert rows[0]["id"] != rows[1]["id"]
        for key in ("tree", "time", "hostname", "username", "paths", "tags", "excludes"):
            assert rows[0][key] == rows[1][key] == source[key]
    result = receipt["secondary_c"]
    assert result["restic_copy_ok"] and result["restic_check_ok"] and result["status"] == "OK"
    if case == "retagged":
        assert rows[0]["original"] != source["id"]
        assert result["snapshot_id"] == rows[0]["id"]
        assert result["source_original"] == source["original"]
        assert result["copy_action"] == "written"
    else:
        assert result["snapshot_id"] is None
        assert result["snapshot_id_unproven_reason"] == case
        assert result["copy_action"] == ("written" if case == "missing" else "reused")


STAGE_SETUP, marker, _ = WRITER.partition("# Copy live DuckDB")
assert marker


def test_simultaneous_staging(tmp_path):
    job = Job(tmp_path)
    # The nested run competes while the first still holds its staging directory.
    job.run(
        STAGE_SETUP
        + """
if [[ $# -gt 0 ]]; then exit 0; fi
touch "$STAGE_DIR/first"
if bash "$0" nested; then echo "second run entered staging" >&2; exit 42; fi
test -f "$STAGE_DIR/first"
"""
    )


@pytest.fixture(scope="module")
def retention(tmp_path_factory: pytest.TempPathFactory):
    job = Job(tmp_path_factory.mktemp("retention"))
    stage = Path(job.run(STAGE_SETUP + 'echo "$STAGE_DIR"').strip())
    unit = job.etc / "systemd/system/tier0-unit.service"
    for day in range(1, 19):
        path = Path(job.run(STAGE_SETUP + 'echo "$STAGE_DIR"').strip())
        path.mkdir(parents=True)
        job.restic(
            job.primary,
            "backup",
            "--tag",
            "tier0-ext4",
            "--time",
            f"2001-01-{day:02} 01:00:00",
            str(path),
            *([str(unit)] if day > 8 else []),
        )
        path.rmdir()
    # Older snapshots and same-tag streams must stay outside the policy entirely.
    stage.mkdir(parents=True)
    for name in ("old-stage", "neighbor", "other-host"):
        path = job.root / name
        path.mkdir()
        job.restic(
            job.primary,
            "backup",
            "--tag",
            "tier0-ext4",
            "--time",
            "2000-12-01 01:00:00",
            *(["--host", "other", str(stage)] if name == "other-host" else [str(path)]),
        )
    stage.rmdir()
    job.restic(
        job.secondary, "copy", "--from-repo", str(job.primary), "--from-insecure-no-password"
    )
    script = WRITER.replace("\\\n", " ")
    forget = [line for line in script.splitlines() if " forget " in line]
    assert len(forget) == 2
    for command, store in zip(forget, (job.primary, job.secondary), strict=True):
        data = job.run(STAGE_SETUP + command.replace(">/dev/null", "--json"))
        (job.root / f"{store.name}.json").write_text(data)
    return job


@pytest.mark.parametrize("store", ["primary", "secondary"])
def test_protected_snapshots(retention, store):
    job = retention
    groups = json.loads((job.root / f"{store}.json").read_text())
    removed = [r for g in groups for r in g.get("remove") or []]
    rows = job.rows(job.root / store)
    assert len(rows) == 21 and sum(r["time"].startswith("2000") for r in rows) == 3
    assert all(row["time"].startswith("2001") for row in removed)


@pytest.mark.parametrize("store", ["primary", "secondary"])
def test_job_retention(retention, store):
    groups = json.loads((retention.root / f"{store}.json").read_text())
    kept = [r for g in groups for r in g.get("keep") or []]
    removed = [r for g in groups for r in g.get("remove") or []]
    assert (len(groups), len(kept), len(removed)) == (1, 15, 3)
    assert all(row["time"].startswith("2001") for row in kept + removed)
