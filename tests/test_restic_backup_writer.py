"""Native two-store fixtures. Everything the writer sees lives under pytest's temp root."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRITER = (ROOT / "scripts/tier0_ext4_restic_backup.sh").read_text()
RESTIC = shutil.which("restic")
pytestmark = pytest.mark.skipif(not RESTIC, reason="native restic required")


class Job:
    def __init__(self, root: Path):
        assert RESTIC
        self.root = root
        self.home = root / "home"
        self.etc = self.home / "etc"
        self.primary = root / "primary"
        self.secondary = root / "secondary"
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
            "etc/systemd/system/tier0-unit.service",
            "etc/systemd/system/tier0-unit.service.d/override.conf",
            "etc/systemd/system/tier0-unit.service.d/extra.bak",
            "etc/noesis/nested/control",
            "etc/noesis/excluded.log",
        ):
            path = self.home / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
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
        self.run(script)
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
    receipt = job.receipt()
    job.restic(job.primary, "restore", receipt["snapshot_id"], "--target", str(job.root / "out"))
    return job, receipt


def test_first_copy_and_checks(captured):
    job, receipt = captured
    (row,) = job.rows(job.secondary)
    assert row["original"] == receipt["snapshot_id"] == receipt["primary_z"]["snapshot_id"]
    assert receipt["secondary_c"]["snapshot_id"] == row["id"]
    assert receipt["verified_restore_ok"] and len(receipt["verified_restore_files"]) == 3
    assert receipt["secondary_c"]["restic_copy_ok"] and receipt["secondary_c"]["restic_check_ok"]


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
        "systemd/system/tier0-unit.service",
        "systemd/system/tier0-unit.service.d/override.conf",
        "systemd/system/multi-user.target.wants/tier0-unit.service",
        "systemd/system/multi-user.target.wants/sota-example.timer",
        "noesis/nested/control",
    ):
        path = job.etc / name
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        files[str(path)] = hashlib.sha256(data).hexdigest()
    assert receipt["system_config"] == {"count": len(files), "sha256": files}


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
