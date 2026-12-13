#!/usr/bin/env bash
# Include only the managed unit names and their drop-ins. Never traverse /etc as a root.
select_system_config() {
  local etc=$1 file
  SYSTEM_CONFIG=()
  for file in "$etc"/systemd/system/{tier0,sota}-*.{service,timer,target,socket,path,mount,automount,slice,scope,swap,device}{,.d/*.conf} \
              "$etc/systemd/journald.conf.d/99-tier0-sota-journal.conf" "$etc/wsl.conf"; do
    if [[ -f $file || -L $file ]]; then SYSTEM_CONFIG+=("$file"); fi
  done
  if [[ -d $etc/noesis ]]; then SYSTEM_CONFIG+=("$etc/noesis"); fi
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

WORK_TMP="$(mktemp -d -t tier0-restic-work.XXXXXX)"
cleanup() {
  rm -rf "$WORK_TMP"
}
trap cleanup EXIT

STAGE_DIR="$WORK_TMP/duckdb-stage"
mkdir -p "$STAGE_DIR/paper" "$STAGE_DIR/live"

# Copy live DuckDB files to scratch staging without opening or locking them in place.
shopt -s nullglob
for f in "$HOME/sota-data/manifests/"*.duckdb "$HOME/sota-data/manifests/"*.duckdb.wal; do
  cp -p "$f" "$STAGE_DIR/paper/"
done
for f in "$HOME/sota-data/live/manifests/"*.duckdb "$HOME/sota-data/live/manifests/"*.duckdb.wal; do
  cp -p "$f" "$STAGE_DIR/live/"
done
shopt -u nullglob

# Pick 3 deterministic source files to verify byte-exact restore against after backup.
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
nice -n 19 restic backup \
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

# Empirical byte-exact restore test of 3 artifacts into clean temp dir
RESTORE_DIR="$WORK_TMP/restore-verify"
mkdir -p "$RESTORE_DIR"
nice -n 19 restic restore "$SNAPSHOT_ID" \
  --target "$RESTORE_DIR" \
  --include "$VERIFY_MANIFEST" \
  --include "$VERIFY_NOTE" \
  --include "$VERIFY_DUCKDB" >/dev/null

RES_SHA_MANIFEST="$(sha256sum "$RESTORE_DIR$VERIFY_MANIFEST" | awk '{print $1}')"
RES_SHA_NOTE="$(sha256sum "$RESTORE_DIR$VERIFY_NOTE" | awk '{print $1}')"
RES_SHA_DUCKDB="$(sha256sum "$RESTORE_DIR$VERIFY_DUCKDB" | awk '{print $1}')"

if [[ "$SRC_SHA_MANIFEST" != "$RES_SHA_MANIFEST" ]] || [[ "$SRC_SHA_NOTE" != "$RES_SHA_NOTE" ]] || [[ "$SRC_SHA_DUCKDB" != "$RES_SHA_DUCKDB" ]]; then
  echo "RESTIC_RESTORE_VERIFY_FAIL: SHA-256 mismatch" >&2
  exit 1
fi
rm -rf "$RESTORE_DIR"

# Integrity check & retention on primary Z: repository
nice -n 19 restic check >/dev/null
nice -n 19 restic forget --tag tier0-ext4 --keep-daily 14 --keep-weekly 8 --keep-monthly 6 --prune >/dev/null
PRIMARY_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Replicate snapshot to separate physical drive C: secondary repository + integrity check + retention
COPY_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
nice -n 19 restic -r "$SECONDARY_REPO" --password-file "$RESTIC_PASSWORD_FILE" copy \
  --from-repo "$RESTIC_REPOSITORY" \
  --from-password-file "$RESTIC_PASSWORD_FILE" \
  "$SNAPSHOT_ID" >/dev/null
nice -n 19 restic -r "$SECONDARY_REPO" --password-file "$RESTIC_PASSWORD_FILE" check >/dev/null
nice -n 19 restic -r "$SECONDARY_REPO" --password-file "$RESTIC_PASSWORD_FILE" forget \
  --tag tier0-ext4 --keep-daily 14 --keep-weekly 8 --keep-monthly 6 --prune >/dev/null
SECONDARY_SNAPSHOT_JSON="$WORK_TMP/secondary_snapshots.json"
nice -n 19 restic -r "$SECONDARY_REPO" --password-file "$RESTIC_PASSWORD_FILE" snapshots --latest 1 --json > "$SECONDARY_SNAPSHOT_JSON"
SECONDARY_SNAPSHOT_ID="$("$REPO_ROOT/.venv/bin/python" -B -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    snaps = json.load(fh)
if not snaps:
    raise SystemExit("No secondary snapshots found")
print(snaps[-1]["id"])
' "$SECONDARY_SNAPSHOT_JSON")"
SECONDARY_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

FINISHED_UTC="$SECONDARY_FINISHED_UTC"
IFS= read -r RESTIC_VER < <(restic version)
RISK_SHA="$(sha256sum "$REPO_ROOT/src/tier0_sota/risk.py" | awk '{print $1}')"

"$REPO_ROOT/.venv/bin/python" -B -c '
import json, os, re, sys
from pathlib import Path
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
        "snapshot_id": sys.argv[14],
        "copy_started_at_utc": sys.argv[15],
        "finished_at_utc": sys.argv[16],
        "restic_copy_ok": True,
        "restic_check_ok": True,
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
out = Path(sys.argv[11])
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.chmod(tmp, 0o644)
os.replace(tmp, out)
print(json.dumps(receipt, indent=2, sort_keys=True))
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
  "$SECONDARY_SNAPSHOT_ID" \
  "$COPY_STARTED_UTC" \
  "$SECONDARY_FINISHED_UTC"
