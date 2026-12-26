#!/usr/bin/env bash
# Units without tier0-/sota- and drop-ins not ending in .conf are outside this scope.
# Never back up /etc as a root or dereference an enablement link.
select_system_config() {
  local etc=$1 file wants
  SYSTEM_CONFIG_ROOT=$etc
  VERIFY_UNIT="$etc/systemd/system/tier0-wsl-cache-reclaim.timer"
  SYSTEM_CONFIG=()
  for file in "$etc"/systemd/system/{tier0,sota}-*.{service,timer,target,socket,path,mount,automount,slice,scope,swap,device}{,.d/*.conf} \
              "$etc/systemd/journald.conf.d/99-tier0-sota-journal.conf" "$etc/wsl.conf"; do
    if [[ -L $file || -f $file ]]; then SYSTEM_CONFIG+=("$file"); fi
  done
  for wants in "$etc"/systemd/system/*.wants; do
    [[ ! -L $wants && -d $wants ]] || continue
    for file in "$wants"/{tier0,sota}-*.{service,timer,target,socket,path,mount,automount,slice,scope,swap,device}; do
      if [[ -L $file ]]; then SYSTEM_CONFIG+=("$file"); fi
    done
  done
  if [[ -d $etc/noesis ]]; then SYSTEM_CONFIG+=("$etc/noesis"); fi
}

# Before backup emit the source digest. After restore emit only the three
# verification results for the receipt. Never resolve an enablement link.
verify_system_restore() {
  local python=$1
  shift
  "$python" -B -c '
import hashlib, json, os, stat, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

unit, out = map(Path, sys.argv[1:3])
files = {"systemd_unit": {"match": False}}

def fail(reason):
    # Atomically invalidate stale success before retention or replication.
    doc = {
        "schema_version": "tier0.restic-ext4-backup-receipt.v2",
        "finished_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit_code": 1, "live_execution_enabled": False,
        "verified_restore_ok": False, "verified_restore_files": files,
        "primary_z": {"status": reason, "verified_restore_ok": False},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete_on_close=False) as stream:
        stream.write(json.dumps(doc).encode())
        stream.flush()
        os.fchmod(stream.fileno(), 0o644)
        os.replace(stream.name, out)
    raise SystemExit("RESTIC_RESTORE_VERIFY_FAIL: " + reason)

def unit_bytes(path, label):
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            fail(label + "_not_regular")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            return stream.read()
    except FileNotFoundError:
        fail(label + "_missing")
    except OSError:
        fail(label + "_unreadable")

live = unit_bytes(unit, "unit_source")
if len(sys.argv) == 3:
    print(hashlib.sha256(live).hexdigest())
    sys.exit(0)

restored = Path(sys.argv[3]) / unit.relative_to("/")
data = unit_bytes(restored, "unit_restore")
if hashlib.sha256(data).hexdigest() != sys.argv[4]:
    fail("unit_sha256_mismatch")
if data != live:
    fail("unit_source_changed")
files["systemd_unit"]["match"] = True

def link_result(path, source):
    result = {"present": False, "is_link": False, "target_matches": False}
    try:
        if not stat.S_ISDIR(path.parent.lstat().st_mode):
            return result, "missing"
        result["is_link"] = stat.S_ISLNK(path.lstat().st_mode)
        result["present"] = True
        if not result["is_link"]:
            return result, "not_link"
        if not stat.S_ISDIR(source.parent.lstat().st_mode):
            return result, "source_not_directory"
        result["target_matches"] = os.readlink(path) == os.readlink(source)
        return result, None if result["target_matches"] else "target_mismatch"
    except FileNotFoundError:
        return result, "source_missing" if result["present"] else "missing"
    except OSError:
        return result, "readlink_failed"

failure = None
for key, timer in (
    ("guard_timer_link", "tier0-workstation-sota-guard.timer"),
    ("convergence_timer_link", "tier0-multi-runtime-convergence.timer"),
):
    relative = Path("timers.target.wants") / timer
    files[key], reason = link_result(restored.parent / relative, unit.parent / relative)
    if reason and not failure:
        failure = key + "_" + reason
if failure:
    fail(failure)
print(json.dumps(files))
' "$VERIFY_UNIT" "$RECEIPT_PATH" "$@"
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return 0; fi
set -euo pipefail

export LIVE_EXECUTION_ENABLED="false"
export GOMAXPROCS="${GOMAXPROCS:-2}"
export RESTIC_REPOSITORY="${RESTIC_REPOSITORY:-/mnt/z/sota-data/backups/restic-ext4}"
SECONDARY_REPO="${TIER0_RESTIC_SECONDARY_REPOSITORY:-}"
if [[ -z "$SECONDARY_REPO" ]]; then
  shopt -s nullglob
  for _cand in /mnt/c/U*/*/sota-backups/restic-ext4; do
    if [[ -f "$_cand/config" ]]; then
      SECONDARY_REPO="$_cand"
      break
    fi
  done
  shopt -u nullglob
fi
export RESTIC_PASSWORD_FILE="${RESTIC_PASSWORD_FILE:-$HOME/.config/noesis/restic.pass}"
RECEIPT_PATH="${TIER0_RESTIC_RECEIPT_PATH:-$HOME/.local/state/noesis/restic-backup-latest.json}"
REPO_ROOT="${TIER0_REPO_ROOT:-$HOME/noesis}"

if [[ ! -r "$RESTIC_PASSWORD_FILE" ]]; then
  echo "RESTIC_BACKUP_FAIL: missing readable password file" >&2
  exit 1
fi
if [[ ! -f "$RESTIC_REPOSITORY/config" ]]; then
  echo "RESTIC_BACKUP_FAIL: primary restic repository not initialized at $RESTIC_REPOSITORY" >&2
  exit 1
fi
if [[ ! -f "$SECONDARY_REPO/config" ]]; then
  echo "RESTIC_BACKUP_FAIL: secondary restic repository not initialized at $SECONDARY_REPO" >&2
  exit 1
fi

# The new absolute path identifies this job even as the unit list changes. Atomic
# creation excludes concurrent runs and refuses stale staging after a hard kill.
STAGE_DIR="$HOME/.tier0-ext4-restic-stage"
if ! mkdir -m 700 -- "$STAGE_DIR"; then
  echo "RESTIC_BACKUP_FAIL: cannot acquire private staging directory" >&2
  exit 1
fi
WORK_TMP=
cleanup() {
  rm -rf -- "$STAGE_DIR"
  if [[ -n $WORK_TMP ]]; then rm -rf -- "$WORK_TMP"; fi
}
trap cleanup EXIT
WORK_TMP="$(mktemp -d -t tier0-restic-work.XXXXXX)"
mkdir -p "$STAGE_DIR/paper" "$STAGE_DIR/live"
JOB_HOST="$(hostname)"
RETENTION=(--host "$JOB_HOST" --tag tier0-ext4 --path "$STAGE_DIR" --group-by host
           --keep-daily 14 --keep-weekly 8 --keep-monthly 6)

# Copy live DuckDB files to scratch staging without opening or locking them in place.
shopt -s nullglob
for f in "$HOME/sota-data/manifests/"*.duckdb "$HOME/sota-data/manifests/"*.duckdb.wal; do
  cp -p "$f" "$STAGE_DIR/paper/"
done
for f in "$HOME/sota-data/live/manifests/"*.duckdb "$HOME/sota-data/live/manifests/"*.duckdb.wal; do
  cp -p "$f" "$STAGE_DIR/live/"
done
shopt -u nullglob

# Capture the three home-directory targets before backup.
VERIFY_MANIFEST="$HOME/tier0-sota-state/prod_sync_last_applied_sha"
VERIFY_NOTE="$HOME/.orca/bots/noesis-release-ops/MEMORY.md"
VERIFY_DUCKDB="$STAGE_DIR/paper/paper_lane_pa1.duckdb"
for vf in "$VERIFY_MANIFEST" "$VERIFY_NOTE" "$VERIFY_DUCKDB"; do
  if [[ ! -f "$vf" ]]; then
    echo "RESTIC_BACKUP_FAIL: missing restore verification target $vf" >&2
    exit 1
  fi
done
SRC_SHA_MANIFEST="$(sha256sum "$VERIFY_MANIFEST" | awk '{print $1}')"
SRC_SHA_NOTE="$(sha256sum "$VERIFY_NOTE" | awk '{print $1}')"
SRC_SHA_DUCKDB="$(sha256sum "$VERIFY_DUCKDB" | awk '{print $1}')"

EXCLUDES_FILE="$WORK_TMP/excludes.txt"
cat <<EXEOF > "$EXCLUDES_FILE"
$HOME/sota-data/prewall-lake
$HOME/sota-data/openbb-odp-venv
$HOME/sota-data/manifests/*.duckdb
$HOME/sota-data/manifests/*.duckdb.wal
$HOME/sota-data/manifests/*.duckdb.tmp
$HOME/sota-data/live/manifests/*.duckdb
$HOME/sota-data/live/manifests/*.duckdb.wal
$HOME/sota-data/live/manifests/*.duckdb.tmp
$HOME/.config/orca
$HOME/.config/orca-wsl-gui
$HOME/.config/google-chrome
$HOME/.config/noesis/restic.pass
$HOME/.config/fnox/*age*.txt
$HOME/.local/state/noesis/quarantine
$HOME/.local/state/noesis/item521-frozen-*
$HOME/.local/state/noesis/k6-separate-*
$HOME/.local/state/noesis/item623-master-*
$HOME/.local/state/noesis/item549-tier3-*
$HOME/.local/state/noesis/master-246-*
$HOME/.local/state/noesis/master-pr246-*
$HOME/.local/state/noesis/item631-master-*
$HOME/.local/state/noesis/master-623-*
$HOME/.orca/bots/*/reports
**/.git
**/.venv
**/node_modules
**/__pycache__
**/.pytest_cache
**/.mypy_cache
**/.ruff_cache
**/.cache
*.log
*.tmp
*.vhdx
*.tar.gz
*.tgz
*.parquet
.env
.env.*
*.env
*auth.json
*oauth*
EXEOF

STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BACKUP_JSON="$WORK_TMP/backup_summary.json"
select_system_config /etc
SRC_SHA_UNIT=$(verify_system_restore "$REPO_ROOT/.venv/bin/python")
nice -n 19 restic backup \
  --host "$JOB_HOST" \
  --tag tier0-ext4 \
  --exclude-caches \
  --exclude-file "$EXCLUDES_FILE" \
  --json \
  "$HOME/sota-data" \
  "$HOME/tier0-sota-state" \
  "$HOME/.config" \
  "$HOME/.local/state" \
  "$HOME/.orca/bots" \
  "${SYSTEM_CONFIG[@]}" \
  "$STAGE_DIR" > "$BACKUP_JSON"

SNAPSHOT_ID="$("$REPO_ROOT/.venv/bin/python" -B -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    lines = [line.strip() for line in fh if line.strip()]
for line in reversed(lines):
    obj = json.loads(line)
    if obj.get("message_type") == "summary":
        print(obj["snapshot_id"])
        sys.exit(0)
raise SystemExit("No restic summary message found")
' "$BACKUP_JSON")"

# The system config restore includes the required timer and the private inventory.
RESTORE_DIR="$WORK_TMP/restore-verify"
mkdir -p "$RESTORE_DIR"
nice -n 19 restic restore "$SNAPSHOT_ID" \
  --target "$RESTORE_DIR" \
  --include "$SYSTEM_CONFIG_ROOT" \
  --include "$VERIFY_MANIFEST" \
  --include "$VERIFY_NOTE" \
  --include "$VERIFY_DUCKDB" >/dev/null

SYSTEM_RESULTS=$(verify_system_restore "$REPO_ROOT/.venv/bin/python" "$RESTORE_DIR" "$SRC_SHA_UNIT")
RES_SHA_MANIFEST="$(sha256sum "$RESTORE_DIR$VERIFY_MANIFEST" | awk '{print $1}')"
RES_SHA_NOTE="$(sha256sum "$RESTORE_DIR$VERIFY_NOTE" | awk '{print $1}')"
RES_SHA_DUCKDB="$(sha256sum "$RESTORE_DIR$VERIFY_DUCKDB" | awk '{print $1}')"

if [[ "$SRC_SHA_MANIFEST" != "$RES_SHA_MANIFEST" ]] || [[ "$SRC_SHA_NOTE" != "$RES_SHA_NOTE" ]] || [[ "$SRC_SHA_DUCKDB" != "$RES_SHA_DUCKDB" ]]; then
  echo "RESTIC_RESTORE_VERIFY_FAIL: SHA-256 mismatch" >&2
  exit 1
fi

# Integrity check & retention on primary Z: repository
nice -n 19 restic check >/dev/null
nice -n 19 restic forget "${RETENTION[@]}" --prune >/dev/null
PRIMARY_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Replicate snapshot to separate physical drive C: secondary repository + integrity check + retention
COPY_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
nice -n 19 restic snapshots --json "$SNAPSHOT_ID" > "$WORK_TMP/source.json"
# https://github.com/restic/restic/blob/7d0aa7f2e30546fba7c8f1c0bae4d6704e3d8423/cmd/restic/cmd_copy.go#L164
# https://github.com/restic/restic/blob/9c88ff768f10c192dc6a87619a65a16374080e33/cmd/restic/cmd_copy.go#L361
nice -n 19 restic -r "$SECONDARY_REPO" --password-file "$RESTIC_PASSWORD_FILE" copy -vv \
  --from-repo "$RESTIC_REPOSITORY" \
  --from-password-file "$RESTIC_PASSWORD_FILE" \
  "$SNAPSHOT_ID" > "$WORK_TMP/copy.log"
nice -n 19 restic -r "$SECONDARY_REPO" --password-file "$RESTIC_PASSWORD_FILE" check >/dev/null
nice -n 19 restic -r "$SECONDARY_REPO" --password-file "$RESTIC_PASSWORD_FILE" forget \
  "${RETENTION[@]}" --prune >/dev/null
nice -n 19 restic -r "$SECONDARY_REPO" --password-file "$RESTIC_PASSWORD_FILE" snapshots --json > "$WORK_TMP/destination.json"
SECONDARY_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

FINISHED_UTC="$SECONDARY_FINISHED_UTC"
IFS= read -r RESTIC_VER < <(restic version)
RISK_SHA="$(sha256sum "$REPO_ROOT/src/tier0_sota/risk.py" | awk '{print $1}')"

"$REPO_ROOT/.venv/bin/python" -B -c '
import hashlib, json, os, re, stat, sys, tempfile
from pathlib import Path

def copy_identity(work, source_id):
    source, = json.loads((work / "source.json").read_bytes())
    if source["id"] != source_id:
        raise SystemExit("Primary snapshot id mismatch")
    original = source.get("original") or source_id
    # restic v0.18.1 cmd_copy.go: similarSnapshots ignores parent and compares
    # paths/tags without ordering. A retag keeps the earliest original id.
    def matches(row):
        return (
            original in (row.get("original"), row["id"])
            and all(row.get(k) == source.get(k) for k in
                    ("tree", "time", "hostname", "username", "uid", "gid", "excludes"))
            and all(sorted(row.get(k) or []) == sorted(source.get(k) or [])
                    for k in ("paths", "tags"))
        )
    rows = json.loads((work / "destination.json").read_bytes())
    ids = [row["id"] for row in rows if matches(row)]
    log = (work / "copy.log").read_text(errors="replace")
    saved = re.findall(r"^snapshot ([0-9a-f]{8}) saved(?:, copied from source snapshot ([0-9a-f]{8}))?$", log, re.M)
    skipped = re.findall(r"^skipping source snapshot ([0-9a-f]{8}), was already copied "
                         r"to snapshot [0-9a-f]{8}$", log, re.M)
    action = "unknown"
    if len(saved) == 1 and saved[0][1] in ("", source_id[:8]) and not skipped:
        action = "written"
    elif skipped == [source_id[:8]] and not saved:
        action = "reused"
    reason = None
    if len(ids) != 1:
        reason = "ambiguous" if ids else "missing"
    elif action == "reused":
        reason = "reused"
    elif action != "written" or not ids[0].startswith(saved[0][0]):
        reason = "copy_output_mismatch"
    return {"snapshot_id": None if reason else ids[0], "source_original": original,
            "copy_action": action, "snapshot_id_unproven_reason": reason}

def system_config(root, restored):
    # Paths and raw bytes only. Even a digest of readlink bytes cannot establish
    # link type, target, mtime or enablement. Hash the restored selection.
    digests = {}
    base = restored / root.relative_to("/")
    def fail(error):
        raise error
    if base.exists():
        for directory, _, names in base.walk(on_error=fail):
            for name in names:
                path = directory / name
                mode = path.lstat().st_mode
                if stat.S_ISLNK(mode):
                    digest = hashlib.sha256(os.fsencode(os.readlink(path)))
                elif stat.S_ISREG(mode):
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256")
                else:
                    raise SystemExit("Unsupported system config file type")
                digests[str(root / path.relative_to(base))] = digest.hexdigest()
    return {"count": len(digests), "sha256": digests}

def _sanitize_path(p: str) -> str:
    p = re.sub(r"^/mnt/([A-Za-z])/[Uu]sers/[^/]+/", r"~win-\1/", p)
    p = re.sub(r"^/home/[^/]+/", "~/", p)
    return p
summary = {}
with open(sys.argv[1], encoding="utf-8") as fh:
    lines = [x.strip() for x in fh if x.strip()]
for line in reversed(lines):
    obj = json.loads(line)
    if obj.get("message_type") == "summary":
        summary = obj
        break
out = Path(sys.argv[11])
detail = out.with_name(out.name + ".system-config.json")
inventory = system_config(Path(sys.argv[17]), Path(sys.argv[18]))
receipt = {
    "schema_version": "tier0.restic-ext4-backup-receipt.v2",
    "started_at_utc": sys.argv[2],
    "finished_at_utc": sys.argv[3],
    "snapshot_id": sys.argv[4],
    "repo_path": sys.argv[5],
    "primary_z": {
        "status": "OK",
        "repo_path": sys.argv[5],
        "snapshot_id": sys.argv[4],
        "finished_at_utc": sys.argv[12],
        "verified_restore_ok": True,
        "restic_check_ok": True,
    },
    "secondary_c": {
        "status": "OK",
        "repo_path": _sanitize_path(sys.argv[13]),
        **copy_identity(Path(sys.argv[14]), sys.argv[4]),
        "copy_started_at_utc": sys.argv[15],
        "finished_at_utc": sys.argv[16],
        "restic_copy_ok": True,
        "restic_check_ok": True,
    },
    "system_config": {
        "count": inventory["count"],
        "detail_file": detail.name,
        "description": "Paths and raw bytes only. See verified_restore_files for the two "
                       "link checks. Require a matching primary snapshot_id in the detail.",
    },
    "restic_version": sys.argv[6],
    "live_execution_enabled": False,
    "risk_kernel_sha256": sys.argv[7],
    "verified_restore_ok": True,
    "restic_check_ok": True,
    "exit_code": 0,
    "verified_restore_files": {
        "prod_sync_last_applied_sha": {"sha256": sys.argv[8], "match": True},
        "noesis_release_ops_memory_md": {"sha256": sys.argv[9], "match": True},
        "staged_paper_lane_pa1_duckdb": {"sha256": sys.argv[10], "match": True},
        # The unit path and digest stay in the snapshot-bound private inventory.
        **json.loads(sys.argv[19]),
    },
    "summary": {
        "files_new": summary.get("files_new"),
        "files_changed": summary.get("files_changed"),
        "files_unmodified": summary.get("files_unmodified"),
        "total_files_processed": summary.get("total_files_processed"),
        "total_bytes_processed": summary.get("total_bytes_processed"),
        "data_added": summary.get("data_added"),
        "total_duration_secs": summary.get("total_duration"),
    },
}
def publish(out, payload, mode):
    # NamedTemporaryFile creates exclusively at 0600 or narrower, before any
    # bytes are written. Only the metadata-only v2 file receives its old 0644.
    with tempfile.NamedTemporaryFile(dir=out.parent, delete_on_close=False) as stream:
        tmp = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fchmod(stream.fileno(), mode)
        os.replace(tmp, out)

out.parent.mkdir(parents=True, exist_ok=True)
payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
if len(payload) > 2**20:
    raise SystemExit("Backup receipt exceeds preflight limit of 1 MiB")
# Each replace is atomic. Bind the two files by snapshot id so an interrupted
# publication can never pass off a newer inventory as the previous one.
inventory["snapshot_id"] = receipt["snapshot_id"]
publish(detail, json.dumps(inventory, sort_keys=True).encode(), 0o600)
publish(out, payload, 0o644)
print(json.dumps({
    "snapshot_id": receipt["snapshot_id"],
    "primary_z": {key: receipt["primary_z"][key] for key in ("snapshot_id", "status")},
    "restic_version": receipt["restic_version"],
    "exit_code": receipt["exit_code"],
    "verified_restore_ok": receipt["verified_restore_ok"],
    "live_execution_enabled": receipt["live_execution_enabled"],
    "system_config": {"count": inventory["count"]},
}))
' \
  "$BACKUP_JSON" \
  "$STARTED_UTC" \
  "$FINISHED_UTC" \
  "$SNAPSHOT_ID" \
  "$RESTIC_REPOSITORY" \
  "$RESTIC_VER" \
  "$RISK_SHA" \
  "$SRC_SHA_MANIFEST" \
  "$SRC_SHA_NOTE" \
  "$SRC_SHA_DUCKDB" \
  "$RECEIPT_PATH" \
  "$PRIMARY_FINISHED_UTC" \
  "$SECONDARY_REPO" \
  "$WORK_TMP" \
  "$COPY_STARTED_UTC" \
  "$SECONDARY_FINISHED_UTC" \
  "$SYSTEM_CONFIG_ROOT" \
  "$RESTORE_DIR" \
  "$SYSTEM_RESULTS"
