#!/usr/bin/env bash
set -euo pipefail

# Idempotent Noesis WSL2 dual-machine remote host bootstrap (ADR-0034).
# Installs loopback-only OpenSSH (127.0.0.1:2222), enables systemd lingering,
# verifies & installs SHA-256-pinned stablyai/orca v1.4.285 Linux server binary
# into $HOME/.local/opt/orca-server (ext4 on Disk-Z VHDX) plus the SHA-256-pinned
# orca-ide_1.4.285_amd64.deb Electron browser provider (/opt/Orca/orca-ide) and xvfb,
# configures user-systemd `orca-ide serve` on 127.0.0.1:6768 with pinned
# ORCA_USER_DATA_PATH ($HOME/.config/orca via 05-orca-profile.conf), cgroup v2 memory
# limits (16G), 20-browser-provider.conf (DISPLAY=:0), native Linux ext4
# $HOME/workspaces worktreeBasePath (ADR-0033; legacy /mnt/z/workspaces
# drainable), owner-approved agentPermissionDefault=full-access WSL unattended-worker
# posture, and canonical PATH order
# ($HOME/.local/share/mise/shims -> $HOME/.local/bin -> $HOME/.local/npm-global/bin).
#
# Never binds 0.0.0.0, never opens live broker ports (4001/7496/8798/8796/9223),
# never modifies /mnt/z/noesis, and never prints secrets or private keys.

ORCA_VERSION="1.4.285"
ORCA_ASSET="orca-server-linux-x64.tar.gz"
ORCA_URL="https://github.com/stablyai/orca/releases/download/v${ORCA_VERSION}/${ORCA_ASSET}"
ORCA_SHA256="30dc50246643550d3a9c1790df678f22116a651d341eb75da44569c8e73a8326"

ORCA_DESKTOP_DEB="orca-ide_${ORCA_VERSION}_amd64.deb"
ORCA_DESKTOP_URL="https://github.com/stablyai/orca/releases/download/v${ORCA_VERSION}/${ORCA_DESKTOP_DEB}"
ORCA_DESKTOP_SHA256="27552e3a2852c7663b7b174713e36a8a60d29d225e5b2b253b4c3aad394dcc4b"
ORCA_DESKTOP_BIN="${NOESIS_ORCA_DESKTOP_BIN:-/opt/Orca/orca-ide}"

SSH_PORT="2222"
ORCA_SERVE_PORT="6768"
ORCA_TERMINAL_MEMORY_MAX_VALUE="${ORCA_TERMINAL_MEMORY_MAX:-16G}"
ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE="${ORCA_TERMINAL_MEMORY_SWAP_MAX:-0}"
ORCA_DISPLAY_VALUE="${ORCA_DISPLAY:-:0}"
ORCA_AGENT_PERMISSION_DEFAULT="${NOESIS_ORCA_AGENT_PERMISSION_DEFAULT:-full-access}"
TAILSCALE_HOST="${TIER0_TAILSCALE_HOST:-noesis.tailnet.example}"
NOESIS_REPO_ROOT="${NOESIS_REPO_ROOT:-/mnt/z/noesis}"
NOESIS_ORCA_HOST_ID="${NOESIS_ORCA_HOST_ID:-}"
ORCA_STOP_WAIT_SECS="${NOESIS_ORCA_STOP_WAIT_SECS:-10}"
ORCA_READY_WAIT_SECS="${NOESIS_ORCA_READY_WAIT_SECS:-10}"
FORBIDDEN_PORTS=(4001 7496 8798 8796 9223)

DRY_RUN=false
PUBKEY_FILE=""

usage() {
  cat <<'EOF'
Usage: scripts/remote/setup_noesis_wsl_remote_host.sh [--dry-run] [--pubkey-file <path>] [--tailscale-host <fqdn>]

Idempotently configures Noesis WSL2 for Tailscale-proxied SSH (127.0.0.1:2222)
and headless Linux Orca Server (127.0.0.1:6768, stablyai/orca v1.4.285) with
pinned ORCA_USER_DATA_PATH ($HOME/.config/orca), pinned Electron browser provider
(orca-ide_1.4.285_amd64.deb + xvfb + DISPLAY=:0), native Linux ext4
$HOME/workspaces worktreeBasePath (ADR-0033), and owner-approved
agentPermissionDefault=full-access WSL unattended-worker posture (ADR-0034).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --pubkey-file)
      if [[ $# -lt 2 ]]; then
        echo "Missing path for --pubkey-file" >&2
        exit 2
      fi
      PUBKEY_FILE="$2"
      shift 2
      ;;
    --tailscale-host)
      if [[ $# -lt 2 ]]; then
        echo "Missing hostname for --tailscale-host" >&2
        exit 2
      fi
      TAILSCALE_HOST="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TARGET_USER="${NOESIS_REMOTE_USER:-${SUDO_USER:-${USER:-$(id -un)}}}"
if [[ -z "$TARGET_USER" || ! "$TARGET_USER" =~ ^[a-z_][a-z0-9_-]*[$]?$ ]]; then
  echo "FAIL-CLOSED: invalid target user '${TARGET_USER}'" >&2
  exit 2
fi

TARGET_HOME="${NOESIS_REMOTE_HOME:-}"
if [[ -z "$TARGET_HOME" ]]; then
  TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6 || true)"
fi
if [[ -z "$TARGET_HOME" ]]; then
  TARGET_HOME="${HOME}"
fi

if [[ ! "$TAILSCALE_HOST" =~ ^[A-Za-z0-9.-]+$ ]]; then
  echo "FAIL-CLOSED: invalid tailscale host '${TAILSCALE_HOST}'" >&2
  exit 2
fi

case "$ORCA_AGENT_PERMISSION_DEFAULT" in
  ask|auto|full-access) ;;
  *)
    echo "FAIL-CLOSED: unsupported agentPermissionDefault '${ORCA_AGENT_PERMISSION_DEFAULT}'" >&2
    exit 2
    ;;
esac

if [[ "$DRY_RUN" != "true" ]]; then
  if [[ -z "$TAILSCALE_HOST" || "$TAILSCALE_HOST" == "noesis.tailnet.example" || "$TAILSCALE_HOST" == *.example ]]; then
    echo "FAIL-CLOSED: refusing live install with placeholder tailscale host '${TAILSCALE_HOST:-unset}'; pass --tailscale-host <fqdn> or set TIER0_TAILSCALE_HOST" >&2
    exit 2
  fi
fi

# 1. Fail-closed check: zero forbidden live broker or CDP ports listening.
if command -v ss >/dev/null 2>&1; then
  SS_OUT="$(ss -lntH 2>/dev/null || true)"
  for port in "${FORBIDDEN_PORTS[@]}"; do
    if grep -Eq "[:.]${port}[[:space:]]" <<<"$SS_OUT"; then
      echo "FAIL-CLOSED: forbidden port ${port} is listening; refusing remote host setup" >&2
      exit 2
    fi
  done
fi

ORCA_INSTALL_DIR="${TARGET_HOME}/.local/opt/orca-server"
ORCA_BIN="${ORCA_INSTALL_DIR}/bin/orca-ide"
ORCA_SYMLINK="${TARGET_HOME}/.local/bin/orca-ide"
# Pin ORCA_USER_DATA_PATH explicitly so headless orca-serve never inherits a stray
# profile from an interactive shell; remote & phone clients pair strictly with orca-serve.
ORCA_SERVE_PROFILE="${TARGET_HOME}/.config/orca"
ORCA_PROFILE_DB="${ORCA_SERVE_PROFILE}/profiles/local-default/profile-state.db"
ORCA_LOCK_FILE="${ORCA_SERVE_PROFILE}/orcad.lock"
ORCA_PAIR_CMD="ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE} ${ORCA_SYMLINK} pair"
# Native Linux ext4 worktreeBasePath + settings.workspaceDir on Disk-Z VHDX (ADR-0033; 15.86x faster git status vs /mnt/z 9p).
WORKSPACES_ROOT="${NOESIS_WORKSPACES_ROOT:-${TIER0_WORKSPACES_DIR:-${TARGET_HOME}/workspaces}}"
CANONICAL_PATH_PREFIX="${TARGET_HOME}/.local/share/mise/shims:${TARGET_HOME}/.local/bin:${TARGET_HOME}/.local/npm-global/bin"
SSH_DROPIN="/etc/ssh/sshd_config.d/99-noesis-tailnet.conf"
SSH_DIR="${TARGET_HOME}/.ssh"
AUTH_KEYS="${SSH_DIR}/authorized_keys"

build_sanitized_serve_path() {
  local raw_path="$1"
  local -a out=()
  local seg=""
  local existing=""
  local seen=0

  add_unique_seg() {
    local candidate="${1%/}"
    [[ -z "$candidate" ]] && return 0
    [[ "$candidate" == /* ]] || return 0
    seen=0
    for existing in "${out[@]}"; do
      if [[ "$existing" == "$candidate" ]]; then
        seen=1
        break
      fi
    done
    if [[ "$seen" -eq 0 ]]; then
      out+=("$candidate")
    fi
  }

  add_clean_caller_seg() {
    local candidate="${1%/}"
    [[ -z "$candidate" ]] && return 0
    # Require strictly absolute caller PATH segments (reject relative/bin, ., ..).
    [[ "$candidate" == /* ]] || return 0
    case "$candidate" in
      /|/tmp|/tmp/*|/var/tmp|/var/tmp/*|*stub-bin*|*fake-bin*|*pytest*|*/./*|*/../*|*/.|*/..)
        return 0
        ;;
    esac
    add_unique_seg "$candidate"
  }

  add_unique_seg "${TARGET_HOME}/.local/share/mise/shims"
  add_unique_seg "${TARGET_HOME}/.local/bin"
  add_unique_seg "${TARGET_HOME}/.local/npm-global/bin"
  if [[ -d "${TARGET_HOME}/noesis/.venv/bin" ]]; then
    add_unique_seg "${TARGET_HOME}/noesis/.venv/bin"
  fi

  local IFS=":"
  local -a caller_parts=()
  read -r -a caller_parts <<<"$raw_path"
  for seg in "${caller_parts[@]}"; do
    add_clean_caller_seg "$seg"
  done

  for seg in /usr/local/sbin /usr/local/bin /usr/sbin /usr/bin /sbin /bin; do
    add_unique_seg "$seg"
  done

  local joined=""
  for seg in "${out[@]}"; do
    if [[ -n "$joined" ]]; then
      joined="${joined}:${seg}"
    else
      joined="$seg"
    fi
  done
  printf '%s' "$joined"
}

SANITIZED_SERVE_PATH="$(build_sanitized_serve_path "${PATH:-}")"

run_root() {
  if [[ "$(id -u)" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

run_as_target() {
  if [[ "$(id -un)" == "$TARGET_USER" ]]; then
    "$@"
  else
    sudo -u "$TARGET_USER" -H "$@"
  fi
}

version_matches_exact() {
  local installed_ver="$1"
  local expected_ver="$2"
  local escaped="${expected_ver//./\\.}"
  grep -Eq "(^|[[:space:]])v?${escaped}([[:space:]]|$)" <<<"$installed_ver"
}

# Probes a user systemd unit without treating systemctl bus/inventory errors as inactive.
# Return codes:
#   0 = confirmed inactive / not-found
#   1 = active / activating / reloading / deactivating
#   2 = systemd user inventory unavailable (fail-closed)
check_user_service_inactive() {
  local unit_name="$1"
  if ! command -v systemctl >/dev/null 2>&1; then
    return 2
  fi
  local state_out=""
  local rc=0
  state_out="$(run_as_target systemctl --user is-active "$unit_name" 2>/dev/null)" || rc=$?
  state_out="${state_out//$'\r'/}"
  state_out="${state_out%%$'\n'*}"
  case "$rc" in
    0)
      return 1
      ;;
    3|4)
      case "$state_out" in
        active|activating|reloading|deactivating)
          return 1
          ;;
        ""|inactive|failed|unknown|not-found|dead)
          return 0
          ;;
        *)
          return 2
          ;;
      esac
      ;;
    *)
      return 2
      ;;
  esac
}

is_user_service_active() {
  local unit_name="$1"
  command -v systemctl >/dev/null 2>&1 || return 1
  run_as_target systemctl --user is-active --quiet "$unit_name" 2>/dev/null
}

is_process_matching() {
  local pattern="$1"
  command -v pgrep >/dev/null 2>&1 || return 1
  pgrep -f "$pattern" 2>/dev/null | awk -v self="$$" '$1 != self { found=1 } END { exit !found }'
}

# Crossed service + process guard shared by BOTH server tarball and desktop .deb replacements.
assert_orca_stopped_for_binary_replace() {
  local artifact_label="$1"
  local svc_rc=0

  for guarded_unit in "orca-serve.service" "orca-wsl-gui.service"; do
    svc_rc=0
    check_user_service_inactive "$guarded_unit" || svc_rc=$?
    if [[ "$svc_rc" -eq 2 ]]; then
      echo "FAIL-CLOSED: unable to verify systemd user unit state for ${guarded_unit} before replacing ${artifact_label}; refusing binary replacement without confirmed inactive status" >&2
      exit 2
    fi
    if [[ "$svc_rc" -ne 0 ]]; then
      echo "FAIL-CLOSED: refusing to replace ${artifact_label} while ${guarded_unit} is active; pause tier0-workstation-sota-guard.timer, stop ${guarded_unit}, move ~/.config/systemd/user/orca-serve.service aside + run 'systemctl --user mask --runtime orca-serve.service' (or remove ~/.config/systemd/user/orca-wsl-gui.service + run 'systemctl --user daemon-reload && systemctl --user mask orca-wsl-gui.service'), and verify LoadState=masked / ActiveState=inactive first" >&2
      exit 2
    fi
  done

  if ! command -v pgrep >/dev/null 2>&1; then
    echo "FAIL-CLOSED: pgrep unavailable; cannot verify Orca processes are stopped before replacing ${artifact_label}" >&2
    exit 2
  fi

  ORCA_INSTALL_DIR="${ORCA_INSTALL_DIR:-${TARGET_HOME}/.local/opt/orca-server}"
  ORCA_DESKTOP_BIN="${ORCA_DESKTOP_BIN:-/opt/Orca/orca-ide}"
  if is_user_service_active "orca-serve.service" \
    || is_user_service_active "orca-wsl-gui.service" \
    || is_process_matching "${ORCA_INSTALL_DIR}/" \
    || is_process_matching "orcad/orcad-server\\.js" \
    || is_process_matching "orcad/daemon-entry\\.js" \
    || is_process_matching "${ORCA_DESKTOP_BIN}"; then
    echo "FAIL-CLOSED: refusing to replace ${artifact_label} while orca-serve.service, orca-wsl-gui.service, orca-server/orcad, or ${ORCA_DESKTOP_BIN} is running" >&2
    exit 2
  fi
}

resolve_and_validate_workspaces_root() {
  local raw_ws="$1"
  run_as_target python3 - "$raw_ws" <<'PY'
import os
import sys

raw_ws = sys.argv[1]
allow_tmpfs = os.environ.get("NOESIS_TEST_ALLOW_TMPFS_WORKSPACES") == "1"


def detect_fstype(path: str) -> str:
    real = os.path.realpath(path)
    cur = real
    while not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    st = os.stat(cur)
    dev_id = f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
    best_len = -1
    best_fs = ""
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as fh:
            for line in fh:
                left, _, right = line.partition(" - ")
                if not right:
                    continue
                lparts = left.split()
                rparts = right.split()
                if len(lparts) < 5 or len(rparts) < 1:
                    continue
                mnt_dev = lparts[2]
                mnt_point = lparts[4].encode("utf-8").decode("unicode_escape")
                fstype = rparts[0]
                if (
                    cur == mnt_point
                    or cur.startswith(mnt_point.rstrip("/") + "/")
                    or mnt_point == "/"
                ):
                    score = len(mnt_point) + (10000 if mnt_dev == dev_id else 0)
                    if score > best_len:
                        best_len = score
                        best_fs = fstype
    except OSError:
        return "unknown"
    return best_fs or "unknown"


if not raw_ws or not raw_ws.startswith("/"):
    print(f"FAIL-CLOSED: workspaces root must be an absolute path: '{raw_ws}'", file=sys.stderr)
    sys.exit(2)

real_ws = os.path.realpath(raw_ws)
fstype = detect_fstype(real_ws)
allowed = {"ext4"}
if allow_tmpfs:
    allowed.add("tmpfs")
if fstype not in allowed:
    print(
        f"FAIL-CLOSED: workspaces root '{raw_ws}' resolves to '{real_ws}' on unsupported filesystem '{fstype}' (required: ext4)",
        file=sys.stderr,
    )
    sys.exit(2)

print(real_ws)
PY
}

write_orca_systemd_dropins() {
  local unit_name="$1"
  local user_systemd_dir="${TARGET_HOME}/.config/systemd/user"
  local dropin_dir="${user_systemd_dir}/${unit_name}.d"
  ORCA_SERVE_PROFILE="${ORCA_SERVE_PROFILE:-${TARGET_HOME}/.config/orca}"
  ORCA_TERMINAL_MEMORY_MAX_VALUE="${ORCA_TERMINAL_MEMORY_MAX_VALUE:-16G}"
  ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE="${ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE:-0}"
  ORCA_DISPLAY_VALUE="${ORCA_DISPLAY_VALUE:-:0}"
  run_as_target mkdir -p "$dropin_dir"
  cat <<EOF | run_as_target tee "${dropin_dir}/05-orca-profile.conf" >/dev/null
[Service]
Environment=ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}
EOF

  cat <<EOF | run_as_target tee "${dropin_dir}/10-cgroup-memory.conf" >/dev/null
[Service]
Environment=ORCA_TERMINAL_MEMORY_MAX=${ORCA_TERMINAL_MEMORY_MAX_VALUE}
Environment=ORCA_TERMINAL_MEMORY_SWAP_MAX=${ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE}
EOF

  cat <<EOF | run_as_target tee "${dropin_dir}/20-browser-provider.conf" >/dev/null
[Service]
Environment=DISPLAY=${ORCA_DISPLAY_VALUE}
EOF
}

converge_orca_workspace_dir() {
  local db_path="$1"
  local lock_path="$2"
  local target_ws="$3"
  local unit_name="$4"
  local target_perm="${5:-}"
  local profile_dir="${6:-$(dirname "$lock_path")}"

  local canonical_ws=""
  canonical_ws="$(resolve_and_validate_workspaces_root "$target_ws")" || exit 2

  if [[ ! -e "$db_path" && ! -L "$db_path" ]]; then
    return 0
  fi

  # Read-only pre-check: validate DB ancestry inside profile dir and see if already converged.
  local precheck_rc=0
  run_as_target python3 - "$db_path" "$profile_dir" "$canonical_ws" "$target_perm" <<'PY' || precheck_rc=$?
import json
import os
import sqlite3
import sys

db_path, profile_dir, expected_ws, target_perm = sys.argv[1:5]
real_profile = os.path.realpath(profile_dir)
real_db = os.path.realpath(db_path)

if os.path.islink(db_path) or os.path.commonpath([real_profile, real_db]) != real_profile or real_db == real_profile:
    print(
        f"FAIL-CLOSED: profile DB '{db_path}' resolves outside canonical profile '{real_profile}' ('{real_db}')",
        file=sys.stderr,
    )
    sys.exit(2)

if not os.path.isfile(real_db):
    print(f"FAIL-CLOSED: profile DB is not a regular file: '{real_db}'", file=sys.stderr)
    sys.exit(2)

try:
    con = sqlite3.connect(f"file:{real_db}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT payload FROM profile_state_documents WHERE domain='settings'"
        ).fetchone()
    finally:
        con.close()
except sqlite3.Error as exc:
    print(f"FAIL-CLOSED: unable to read settings from {real_db}: {exc}", file=sys.stderr)
    sys.exit(2)

if not row or not row[0]:
    print(f"FAIL-CLOSED: settings document absent in {real_db}", file=sys.stderr)
    sys.exit(2)

try:
    data = json.loads(row[0])
except json.JSONDecodeError as exc:
    print(f"FAIL-CLOSED: settings document JSON invalid in {real_db}: {exc}", file=sys.stderr)
    sys.exit(2)

if not isinstance(data, dict):
    print(f"FAIL-CLOSED: settings payload in {real_db} is not a JSON object", file=sys.stderr)
    sys.exit(2)

raw_ws = str(data.get("workspaceDir") or "").strip()
ws_match = bool(raw_ws) and os.path.realpath(raw_ws) == expected_ws
perm_match = (not target_perm) or (str(data.get("agentPermissionDefault") or "").strip() == target_perm)
sys.exit(0 if (ws_match and perm_match) else 10)
PY

  if [[ "$precheck_rc" -eq 0 ]]; then
    return 0
  elif [[ "$precheck_rc" -ne 10 ]]; then
    exit 2
  fi

  local svc_rc=0
  for guarded_unit in "$unit_name" "orca-wsl-gui.service"; do
    svc_rc=0
    check_user_service_inactive "$guarded_unit" || svc_rc=$?
    if [[ "$svc_rc" -ne 0 ]]; then
      echo "FAIL-CLOSED: cannot update settings.workspaceDir in ${db_path} while ${lock_path} is held or ${guarded_unit} is active/unverifiable; stop ${guarded_unit} first and re-run" >&2
      exit 2
    fi
  done

  # Acquire exclusive O_CREAT|O_EXCL orcad.lock ownership across the entire BEGIN IMMEDIATE transaction.
  run_as_target python3 - "$db_path" "$lock_path" "$profile_dir" "$canonical_ws" "$unit_name" "$target_perm" "${ORCA_VERSION:-1.4.285}" <<'PY'
import datetime
import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
import uuid

db_path, lock_path, profile_dir, target_ws, unit_name, target_perm, orca_ver = sys.argv[1:8]

real_profile = os.path.realpath(profile_dir)
real_db = os.path.realpath(db_path)
real_lock_parent = os.path.realpath(os.path.dirname(lock_path))

if os.path.islink(db_path) or os.path.commonpath([real_profile, real_db]) != real_profile or real_db == real_profile:
    print(
        f"FAIL-CLOSED: refusing offline write; DB '{db_path}' resolves outside '{real_profile}'",
        file=sys.stderr,
    )
    sys.exit(2)

if os.path.islink(lock_path) or os.path.commonpath([real_profile, real_lock_parent]) != real_profile:
    print(
        f"FAIL-CLOSED: refusing offline write; lock path '{lock_path}' escapes '{real_profile}'",
        file=sys.stderr,
    )
    sys.exit(2)


def assert_unit_inactive(unit: str) -> None:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", unit],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        print(f"FAIL-CLOSED: systemctl unavailable while verifying {unit}: {exc}", file=sys.stderr)
        sys.exit(2)
    out = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
    if proc.returncode == 0 or out in {"active", "activating", "reloading", "deactivating"}:
        print(
            f"FAIL-CLOSED: cannot update {db_path} while {unit} is active ({out or 'active'})",
            file=sys.stderr,
        )
        sys.exit(2)
    if proc.returncode not in (3, 4) or out not in {"", "inactive", "failed", "unknown", "not-found", "dead"}:
        print(
            f"FAIL-CLOSED: unable to confirm {unit} inactive (rc={proc.returncode}, state={out!r})",
            file=sys.stderr,
        )
        sys.exit(2)


lock_fd = -1
lock_id: tuple[int, int] | None = None
try:
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        print(
            f"FAIL-CLOSED: cannot update settings.workspaceDir in {db_path} while {lock_path} is held or {unit_name} is active; stop {unit_name} first and re-run",
            file=sys.stderr,
        )
        sys.exit(2)

    record = {
        "pid": os.getpid(),
        "startedAtMs": int(time.time() * 1000),
        "identity": "setup_noesis_wsl_remote_host.sh",
        "version": orca_ver,
        "acquiredAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "nonce": str(uuid.uuid4()),
        "role": "orcad",
        "host": socket.gethostname(),
    }
    os.write(lock_fd, json.dumps(record, separators=(",", ":")).encode("utf-8"))
    os.fsync(lock_fd)
    st = os.fstat(lock_fd)
    lock_id = (st.st_dev, st.st_ino)

    # Double-check services are inactive AFTER acquiring exclusive orcad.lock (zero TOCTOU).
    for guarded in {unit_name, "orca-wsl-gui.service"}:
        assert_unit_inactive(guarded)

    con = sqlite3.connect(real_db)
    try:
        con.execute("BEGIN IMMEDIATE")
        cols = {
            row[1]
            for row in con.execute("PRAGMA table_info(profile_state_documents)").fetchall()
        }
        has_meta = (
            con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='profile_state_meta'"
            ).fetchone()
            is not None
        )
        full_schema = {
            "domain",
            "payload",
            "domain_version",
            "revision",
            "updated_at",
            "content_hash",
        }.issubset(cols)

        if full_schema:
            row = con.execute(
                "SELECT payload, domain_version, revision FROM profile_state_documents WHERE domain='settings'"
            ).fetchone()
        else:
            row = con.execute(
                "SELECT payload FROM profile_state_documents WHERE domain='settings'"
            ).fetchone()

        if not row or not row[0]:
            raise SystemExit("settings document absent in profile_state_documents")

        settings = json.loads(row[0])
        if not isinstance(settings, dict):
            raise SystemExit("settings payload is not a JSON object")

        old_ws = str(settings.get("workspaceDir") or "").rstrip("/")
        if old_ws and os.path.realpath(old_ws) != target_ws:
            history = settings.get("workspaceDirHistory")
            if not isinstance(history, list):
                history = []
            nest = bool(settings.get("nestWorkspaces", True))
            if not any(
                isinstance(item, dict)
                and str(item.get("path") or "").rstrip("/") == old_ws
                and bool(item.get("nestWorkspaces", True)) == nest
                for item in history
            ):
                history.append({"path": old_ws, "nestWorkspaces": nest})
            settings["workspaceDirHistory"] = history

        settings["workspaceDir"] = target_ws
        if target_perm:
            settings["agentPermissionDefault"] = target_perm

        new_payload = json.dumps(settings, separators=(",", ":"))
        new_hash = hashlib.sha256(new_payload.encode("utf-8")).hexdigest()

        if full_schema:
            cur_rev = int(row[2] or 0)
            meta_rev = 0
            if has_meta:
                m_row = con.execute(
                    "SELECT value FROM profile_state_meta WHERE key='revision'"
                ).fetchone()
                if m_row and m_row[0] is not None:
                    meta_rev = int(m_row[0])
            new_rev = max(cur_rev, meta_rev) + 1
            now_ms = int(time.time() * 1000)
            con.execute(
                "UPDATE profile_state_documents "
                "SET payload = ?, revision = ?, updated_at = ?, content_hash = ? "
                "WHERE domain = 'settings'",
                (new_payload, new_rev, now_ms, new_hash),
            )
            if has_meta:
                con.execute(
                    "INSERT INTO profile_state_meta (key, value) VALUES ('revision', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(new_rev),),
                )
        else:
            con.execute(
                "UPDATE profile_state_documents SET payload = ? WHERE domain = 'settings'",
                (new_payload,),
            )
        con.commit()
    finally:
        con.close()
finally:
    if lock_fd >= 0:
        try:
            os.close(lock_fd)
        except OSError:
            pass
    if lock_id is not None:
        try:
            cur_st = os.lstat(lock_path)
            if (cur_st.st_dev, cur_st.st_ino) == lock_id:
                os.unlink(lock_path)
        except OSError:
            pass
PY
}

if [[ "$DRY_RUN" == "true" ]]; then
  cat <<EOF
[DRY-RUN] Noesis WSL2 Remote Host Plan (ADR-0034)
  target_user          = ${TARGET_USER}
  target_home          = ${TARGET_HOME}
  sshd_dropin          = ${SSH_DROPIN} (ListenAddress 127.0.0.1, Port ${SSH_PORT}, key-only)
  linger               = loginctl enable-linger ${TARGET_USER}
  ssh_dir              = ${SSH_DIR} (0700) / ${AUTH_KEYS} (0600)
  orca_version         = v${ORCA_VERSION} (${ORCA_ASSET})
  orca_sha256          = ${ORCA_SHA256}
  orca_install_dir     = ${ORCA_INSTALL_DIR} (ext4 on Disk-Z VHDX)
  orca_desktop_deb     = ${ORCA_DESKTOP_DEB} -> ${ORCA_DESKTOP_BIN} (+ xvfb)
  orca_desktop_sha256  = ${ORCA_DESKTOP_SHA256}
  orca_profile         = ${ORCA_SERVE_PROFILE} (ORCA_USER_DATA_PATH pinned via 05-orca-profile.conf)
  orca_serve           = --port ${ORCA_SERVE_PORT} --bind 127.0.0.1 --pairing-address ${TAILSCALE_HOST}:${ORCA_SERVE_PORT} --refuse-public
  cgroup_v2_limits     = ORCA_TERMINAL_MEMORY_MAX=${ORCA_TERMINAL_MEMORY_MAX_VALUE} ORCA_TERMINAL_MEMORY_SWAP_MAX=${ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE}
  browser_dropin       = 20-browser-provider.conf (Environment=DISPLAY=${ORCA_DISPLAY_VALUE})
  workspaces_root      = ${WORKSPACES_ROOT} (native ext4 worktreeBasePath + settings.workspaceDir; legacy /mnt/z/workspaces drainable)
  orca_profile_db      = ${ORCA_PROFILE_DB} (exclusive O_CREAT|O_EXCL ${ORCA_LOCK_FILE} ownership across settings.workspaceDir & agentPermissionDefault convergence)
  agent_permission     = agentPermissionDefault=${ORCA_AGENT_PERMISSION_DEFAULT} (owner-approved WSL unattended-worker posture)
  canonical_path       = ${CANONICAL_PATH_PREFIX} (${ORCA_SYMLINK} ahead of /usr/bin/orca-ide)
  serve_path           = ${SANITIZED_SERVE_PATH} (sanitized absolute-only; zero relative, /tmp, or stub-bin segments)
  pairing              = ${ORCA_PAIR_CMD} --address ${TAILSCALE_HOST}:${ORCA_SERVE_PORT} (orca-serve only; WSLg client retired)
  phone_relay          = ${ORCA_PAIR_CMD} --mobile --relay (loopback Cloud Relay; never omit --relay)
[DRY-RUN-OK]
EOF
  exit 0
fi

# Resolve and verify native Linux ext4 workspaces root before making host changes.
WORKSPACES_ROOT="$(resolve_and_validate_workspaces_root "$WORKSPACES_ROOT")" || exit 2

# 2. Idempotently install openssh-server and xvfb if absent.
APT_NEEDED=()
if [[ ! -x /usr/sbin/sshd ]]; then
  APT_NEEDED+=(openssh-server)
fi
if ! command -v Xvfb >/dev/null 2>&1; then
  APT_NEEDED+=(xvfb)
fi
if [[ "${#APT_NEEDED[@]}" -gt 0 ]]; then
  echo "[STEP] Installing ${APT_NEEDED[*]}..."
  run_root apt-get update -qq
  run_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${APT_NEEDED[@]}"
fi

# 3. Write loopback-only hardened sshd drop-in (127.0.0.1:2222, key-only, POSIX SFTP).
echo "[STEP] Writing hardened loopback-only ${SSH_DROPIN}..."
SSHD_TMP="$(mktemp)"
ORCA_TMP_DIR=""
cleanup_tmp() {
  rm -f "$SSHD_TMP"
  if [[ -n "$ORCA_TMP_DIR" ]]; then
    rm -rf "$ORCA_TMP_DIR"
  fi
}
trap cleanup_tmp EXIT
cat >"$SSHD_TMP" <<EOF
# Managed by noesis scripts/remote/setup_noesis_wsl_remote_host.sh (ADR-0034)
ListenAddress 127.0.0.1
Port ${SSH_PORT}
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AllowUsers ${TARGET_USER}
AllowAgentForwarding no
Subsystem sftp /usr/lib/openssh/sftp-server
EOF
run_root install -d -m 0755 /etc/ssh/sshd_config.d
run_root install -m 0644 "$SSHD_TMP" "$SSH_DROPIN"
run_root mkdir -p /run/sshd
run_root /usr/sbin/sshd -t
run_root systemctl enable --now ssh
run_root systemctl reload-or-restart ssh

# 4. Enable systemd lingering so user units & cgroup v2 limits survive SSH disconnect.
echo "[STEP] Enabling systemd lingering for ${TARGET_USER}..."
run_root loginctl enable-linger "${TARGET_USER}"

# 5. Ensure ~/.ssh (0700) and authorized_keys (0600); optionally append a public key.
echo "[STEP] Ensuring ${SSH_DIR} (0700) and ${AUTH_KEYS} (0600)..."
run_as_target mkdir -p "$SSH_DIR"
run_as_target chmod 0700 "$SSH_DIR"
run_as_target touch "$AUTH_KEYS"
run_as_target chmod 0600 "$AUTH_KEYS"

if [[ -n "$PUBKEY_FILE" ]]; then
  if [[ ! -f "$PUBKEY_FILE" ]]; then
    echo "FAIL-CLOSED: --pubkey-file not found: ${PUBKEY_FILE}" >&2
    exit 2
  fi
  PUBKEY_LINE="$(head -n 1 "$PUBKEY_FILE" | tr -d '\r')"
  if [[ ! "$PUBKEY_LINE" =~ ^(ssh-ed25519|sk-ssh-ed25519@openssh\.com|ecdsa-sha2-nistp256)[[:space:]] ]]; then
    echo "FAIL-CLOSED: --pubkey-file must contain a valid Ed25519/ECDSA public key (never a private key)" >&2
    exit 2
  fi
  if ! grep -Fqx "$PUBKEY_LINE" "$AUTH_KEYS"; then
    printf '%s\n' "$PUBKEY_LINE" | run_as_target tee -a "$AUTH_KEYS" >/dev/null
    run_as_target chmod 0600 "$AUTH_KEYS"
  fi
fi

# 6. Verify/install SHA-256-pinned stablyai/orca v1.4.285 Linux server binary on ext4.
NEED_ORCA_INSTALL=true
if [[ -x "$ORCA_BIN" ]]; then
  INSTALLED_VER="$("$ORCA_BIN" --version 2>/dev/null || true)"
  if version_matches_exact "$INSTALLED_VER" "$ORCA_VERSION"; then
    NEED_ORCA_INSTALL=false
  fi
fi

if [[ "$NEED_ORCA_INSTALL" == "true" ]]; then
  assert_orca_stopped_for_binary_replace "${ORCA_INSTALL_DIR}"
  echo "[STEP] Downloading and SHA-256 verifying ${ORCA_ASSET} (v${ORCA_VERSION})..."
  ORCA_TMP_DIR="$(mktemp -d)"
  curl -fsSL -o "${ORCA_TMP_DIR}/${ORCA_ASSET}" "$ORCA_URL"
  printf '%s  %s\n' "$ORCA_SHA256" "${ORCA_TMP_DIR}/${ORCA_ASSET}" | sha256sum -c -
  run_as_target mkdir -p "${ORCA_INSTALL_DIR}" "${TARGET_HOME}/.local/bin"
  tar -xzf "${ORCA_TMP_DIR}/${ORCA_ASSET}" -C "${ORCA_TMP_DIR}"
  EXTRACTED_ROOT="${ORCA_TMP_DIR}"
  if [[ -d "${ORCA_TMP_DIR}/orca-server-linux-x64" ]]; then
    EXTRACTED_ROOT="${ORCA_TMP_DIR}/orca-server-linux-x64"
  fi
  rm -rf "${ORCA_INSTALL_DIR}.new"
  run_as_target mkdir -p "${ORCA_INSTALL_DIR}.new"
  cp -a "${EXTRACTED_ROOT}/." "${ORCA_INSTALL_DIR}.new/"
  rm -rf "${ORCA_INSTALL_DIR}"
  mv "${ORCA_INSTALL_DIR}.new" "${ORCA_INSTALL_DIR}"
fi

# 6b. Verify/install SHA-256-pinned orca-ide_1.4.285_amd64.deb Electron browser provider.
NEED_DESKTOP_DEB=true
if [[ -x "$ORCA_DESKTOP_BIN" ]]; then
  INSTALLED_DEB_VER="$(dpkg-query -W -f='${Version}' orca-ide 2>/dev/null || true)"
  if [[ "$INSTALLED_DEB_VER" == "$ORCA_VERSION" || "$INSTALLED_DEB_VER" == "${ORCA_VERSION}-"* ]]; then
    NEED_DESKTOP_DEB=false
  fi
fi

if [[ "$NEED_DESKTOP_DEB" == "true" ]]; then
  assert_orca_stopped_for_binary_replace "${ORCA_DESKTOP_DEB}"
  echo "[STEP] Downloading and SHA-256 verifying ${ORCA_DESKTOP_DEB} (v${ORCA_VERSION})..."
  if [[ -z "$ORCA_TMP_DIR" ]]; then
    ORCA_TMP_DIR="$(mktemp -d)"
  fi
  DEB_PATH="${ORCA_TMP_DIR}/${ORCA_DESKTOP_DEB}"
  curl -fsSL -o "$DEB_PATH" "$ORCA_DESKTOP_URL"
  printf '%s  %s\n' "$ORCA_DESKTOP_SHA256" "$DEB_PATH" | sha256sum -c -
  if ! run_root dpkg -i "$DEB_PATH"; then
    run_root env DEBIAN_FRONTEND=noninteractive apt-get -f install -y -qq
  fi
  rm -f "$DEB_PATH"
fi

if [[ ! -x "$ORCA_BIN" ]]; then
  echo "FAIL-CLOSED: expected Orca binary missing after extraction: ${ORCA_BIN}" >&2
  exit 1
fi
RESOLVED_ORCA="$(readlink -f "$ORCA_BIN")"
if [[ "$RESOLVED_ORCA" == "/usr/bin/orca" ]]; then
  echo "FAIL-CLOSED: refused Linux GNOME screen reader /usr/bin/orca" >&2
  exit 1
fi
# Preserve ~/.local/bin/orca-ide -> ~/.local/opt/orca-server/bin/orca-ide ahead of /usr/bin/orca-ide.
run_as_target mkdir -p "${TARGET_HOME}/.local/bin"
run_as_target ln -sfn "$ORCA_BIN" "$ORCA_SYMLINK"

# 7. Stage systemd drop-ins, install user-systemd `orca-ide serve`, stop cleanly for
#    exclusive offline profile DB convergence, then reload & restart so fresh drop-ins apply.
echo "[STEP] Staging user-systemd drop-ins and configuring orca-ide serve on 127.0.0.1:${ORCA_SERVE_PORT}..."
run_as_target mkdir -p "${WORKSPACES_ROOT}"
WORKSPACES_ROOT="$(resolve_and_validate_workspaces_root "$WORKSPACES_ROOT")" || exit 2
write_orca_systemd_dropins "orca-serve.service"

run_as_target env "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "PATH=${SANITIZED_SERVE_PATH}" "$ORCA_BIN" serve service install \
  --command "$ORCA_BIN" \
  --port "$ORCA_SERVE_PORT" \
  --bind 127.0.0.1 \
  --pairing-address "${TAILSCALE_HOST}:${ORCA_SERVE_PORT}" \
  --refuse-public

USER_SYSTEMD_DIR="${TARGET_HOME}/.config/systemd/user"
ORCA_UNIT_NAME=""
if [[ -f "${USER_SYSTEMD_DIR}/orca-serve.service" ]]; then
  ORCA_UNIT_NAME="orca-serve.service"
else
  for candidate in "${USER_SYSTEMD_DIR}"/*orca-serve*.service "${USER_SYSTEMD_DIR}"/*orca*.service; do
    if [[ -f "$candidate" && ! -L "$candidate" ]]; then
      ORCA_UNIT_NAME="$(basename "$candidate")"
      break
    fi
  done
fi
ORCA_UNIT_NAME="${ORCA_UNIT_NAME:-orca-serve.service}"

# Ensure drop-ins exist for the discovered unit name as well.
write_orca_systemd_dropins "${ORCA_UNIT_NAME}"

# Pinned `orca serve service install` activates the unit; stop it cleanly before exclusive
# offline settings convergence so an existing profile converges in one pass and restarts with fresh drop-ins.
run_as_target systemctl --user stop "${ORCA_UNIT_NAME}"

UNIT_STOPPED=false
for ((i = 0; i < ORCA_STOP_WAIT_SECS; i++)); do
  stop_rc=0
  check_user_service_inactive "${ORCA_UNIT_NAME}" || stop_rc=$?
  if [[ "$stop_rc" -eq 2 ]]; then
    echo "FAIL-CLOSED: unable to verify ${ORCA_UNIT_NAME} stopped via systemctl --user" >&2
    exit 2
  fi
  if [[ "$stop_rc" -eq 0 && ! -e "$ORCA_LOCK_FILE" ]]; then
    UNIT_STOPPED=true
    break
  fi
  sleep 1
done
if [[ "$UNIT_STOPPED" != "true" ]]; then
  echo "FAIL-CLOSED: ${ORCA_UNIT_NAME} failed to stop cleanly or ${ORCA_LOCK_FILE} remained held" >&2
  exit 2
fi

# Converge global settings.workspaceDir & agentPermissionDefault offline under exclusive orcad.lock ownership.
converge_orca_workspace_dir "$ORCA_PROFILE_DB" "$ORCA_LOCK_FILE" "$WORKSPACES_ROOT" "$ORCA_UNIT_NAME" "$ORCA_AGENT_PERMISSION_DEFAULT" "$ORCA_SERVE_PROFILE"

run_as_target systemctl --user daemon-reload
run_as_target systemctl --user enable "${ORCA_UNIT_NAME}"
run_as_target systemctl --user restart "${ORCA_UNIT_NAME}"

# Confirm the restarted unit is active and carries the pinned ORCA_USER_DATA_PATH environment.
UNIT_SHOW_OUT="$(run_as_target systemctl --user show -p ActiveState -p Environment "${ORCA_UNIT_NAME}" 2>/dev/null)" || {
  echo "FAIL-CLOSED: unable to inspect effective environment of ${ORCA_UNIT_NAME} via systemctl --user show" >&2
  exit 2
}
if ! grep -Fqx "ActiveState=active" <<<"$UNIT_SHOW_OUT"; then
  echo "FAIL-CLOSED: ${ORCA_UNIT_NAME} is not active after restart (${UNIT_SHOW_OUT})" >&2
  exit 2
fi
if ! grep -Fq "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" <<<"$UNIT_SHOW_OUT"; then
  echo "FAIL-CLOSED: ${ORCA_UNIT_NAME} effective Environment is missing ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" >&2
  exit 2
fi

# 7b. Wait for orca-serve readiness, apply v1.4.285 transports RPC permission convergence,
#     and fail closed unless DB + canonical project readbacks strictly match.
ORCA_READY=false
for ((i = 0; i < ORCA_READY_WAIT_SECS; i++)); do
  if run_as_target env "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" status --json >/dev/null 2>&1; then
    ORCA_READY=true
    break
  fi
  sleep 1
done
if [[ "$ORCA_READY" != "true" ]]; then
  echo "FAIL-CLOSED: orca-serve did not become ready (orca status --json failed)" >&2
  exit 2
fi

# Converge owner-approved agentPermissionDefault via pinned v1.4.285 transports RPC when runtime metadata exists.
if [[ -f "${ORCA_SERVE_PROFILE}/orca-runtime.json" ]]; then
  run_as_target python3 - "${ORCA_SERVE_PROFILE}/orca-runtime.json" "$ORCA_AGENT_PERMISSION_DEFAULT" <<'PY'
import json
import socket
import sys
from pathlib import Path

rt_path = Path(sys.argv[1])
target_mode = sys.argv[2]

try:
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as exc:
    print(f"FAIL-CLOSED: unreadable orca-runtime.json at {rt_path}: {exc}", file=sys.stderr)
    sys.exit(2)

if not isinstance(rt, dict):
    print(f"FAIL-CLOSED: orca-runtime.json at {rt_path} is not a JSON object", file=sys.stderr)
    sys.exit(2)

sock_path = None
transports = rt.get("transports")
if isinstance(transports, list):
    for item in transports:
        if (
            isinstance(item, dict)
            and item.get("kind") == "unix"
            and isinstance(item.get("endpoint"), str)
            and item["endpoint"].strip()
        ):
            sock_path = item["endpoint"].strip()
            break
if not sock_path and isinstance(rt.get("transport"), dict):
    tr = rt["transport"]
    if tr.get("kind") == "unix" and isinstance(tr.get("endpoint"), str) and tr["endpoint"].strip():
        sock_path = tr["endpoint"].strip()

if not sock_path or not Path(sock_path).exists():
    print(
        f"FAIL-CLOSED: orca-runtime.json at {rt_path} has no reachable unix transport endpoint",
        file=sys.stderr,
    )
    sys.exit(2)

auth_token = rt.get("authToken") if isinstance(rt.get("authToken"), str) else None


def rpc(req_id: str, method: str, params: dict) -> dict:
    body: dict[str, object] = {"id": req_id, "method": method, "params": params}
    if auth_token:
        body["authToken"] = auth_token
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(sock_path)
        sock.sendall((json.dumps(body) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
    if not buf:
        raise RuntimeError(f"empty RPC response for {method}")
    resp = json.loads(buf.decode("utf-8").splitlines()[0])
    if not isinstance(resp, dict):
        raise RuntimeError(f"non-object RPC response for {method}")
    if resp.get("error"):
        raise RuntimeError(f"RPC {method} error: {resp['error']}")
    return resp


def extract_perm(resp: dict) -> str:
    res = resp.get("result")
    if not isinstance(res, dict):
        return ""
    settings_obj = res.get("settings") if isinstance(res.get("settings"), dict) else res
    if not isinstance(settings_obj, dict):
        return ""
    val = settings_obj.get("agentPermissionDefault")
    if isinstance(val, str) and val.strip():
        return val.strip()
    nested = settings_obj.get("agentPermission")
    if isinstance(nested, dict) and isinstance(nested.get("default"), str):
        return nested["default"].strip()
    return ""


try:
    cur_mode = extract_perm(rpc("setup-get-1", "settings.get", {}))
    if cur_mode != target_mode:
        rpc(
            "setup-mut-1",
            "settings.mutateAgentLaunch",
            {"type": "permission", "choice": target_mode},
        )
        verified_mode = extract_perm(rpc("setup-get-2", "settings.get", {}))
        if verified_mode != target_mode:
            print(
                f"FAIL-CLOSED: agentPermissionDefault RPC readback mismatch: got '{verified_mode}' (expected '{target_mode}')",
                file=sys.stderr,
            )
            sys.exit(2)
except (OSError, json.JSONDecodeError, RuntimeError) as exc:
    print(f"FAIL-CLOSED: failed to converge agentPermissionDefault via Orca RPC: {exc}", file=sys.stderr)
    sys.exit(2)
PY
fi

# Unconditional readback verification of profile-state.db (workspaceDir + agentPermissionDefault + ancestry).
run_as_target python3 - "$ORCA_PROFILE_DB" "$ORCA_SERVE_PROFILE" "$WORKSPACES_ROOT" "$ORCA_AGENT_PERMISSION_DEFAULT" <<'PY'
import json
import os
import sqlite3
import sys

db_path, profile_dir, expected_ws, expected_perm = sys.argv[1:5]
real_profile = os.path.realpath(profile_dir)
real_db = os.path.realpath(db_path)

if not os.path.exists(db_path):
    print(f"FAIL-CLOSED: Orca profile DB missing at {db_path}", file=sys.stderr)
    sys.exit(2)

if os.path.islink(db_path) or os.path.commonpath([real_profile, real_db]) != real_profile or real_db == real_profile:
    print(
        f"FAIL-CLOSED: Orca profile DB '{db_path}' resolves outside canonical profile '{real_profile}'",
        file=sys.stderr,
    )
    sys.exit(2)

try:
    con = sqlite3.connect(f"file:{real_db}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT payload FROM profile_state_documents WHERE domain='settings'"
        ).fetchone()
    finally:
        con.close()
except sqlite3.Error as exc:
    print(f"FAIL-CLOSED: unable to read settings from {real_db}: {exc}", file=sys.stderr)
    sys.exit(2)

if not row or not row[0]:
    print(f"FAIL-CLOSED: settings document missing in {real_db}", file=sys.stderr)
    sys.exit(2)

try:
    settings = json.loads(row[0])
except json.JSONDecodeError as exc:
    print(f"FAIL-CLOSED: invalid settings JSON in {real_db}: {exc}", file=sys.stderr)
    sys.exit(2)

if not isinstance(settings, dict):
    print(f"FAIL-CLOSED: settings payload in {real_db} is not a JSON object", file=sys.stderr)
    sys.exit(2)

raw_ws = str(settings.get("workspaceDir") or "").strip()
actual_ws = os.path.realpath(raw_ws) if raw_ws else ""
if actual_ws != expected_ws:
    print(
        f"FAIL-CLOSED: settings.workspaceDir in {real_db} is '{actual_ws or 'unset'}' (expected '{expected_ws}')",
        file=sys.stderr,
    )
    sys.exit(2)

actual_perm = str(settings.get("agentPermissionDefault") or "").strip()
if actual_perm != expected_perm:
    print(
        f"FAIL-CLOSED: settings.agentPermissionDefault in {real_db} is '{actual_perm or 'unset'}' (expected '{expected_perm}')",
        file=sys.stderr,
    )
    sys.exit(2)
PY

# Sync ONLY canonical Noesis project setup(s) for this local/target host and verify readback.
SETUPS_JSON="$(run_as_target env "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" project setups --json)" || {
  echo "FAIL-CLOSED: 'orca project setups --json' failed" >&2
  exit 2
}

SETUP_IDS_TO_UPDATE="$(python3 - "$SETUPS_JSON" "$WORKSPACES_ROOT" "$NOESIS_REPO_ROOT" "$NOESIS_ORCA_HOST_ID" <<'PY'
import json
import os
import sys

raw, expected_ws, canonical_repo, target_host = sys.argv[1:5]
try:
    doc = json.loads(raw)
except json.JSONDecodeError as exc:
    print(f"FAIL-CLOSED: invalid JSON from orca project setups: {exc}", file=sys.stderr)
    sys.exit(2)

if not isinstance(doc, dict) or doc.get("ok") is not True:
    print("FAIL-CLOSED: orca project setups did not return ok=true", file=sys.stderr)
    sys.exit(2)

res = doc.get("result")
setups = res.get("setups") if isinstance(res, dict) else None
if not isinstance(setups, list):
    print("FAIL-CLOSED: orca project setups missing result.setups list", file=sys.stderr)
    sys.exit(2)

real_repo = os.path.realpath(canonical_repo)


def is_canonical_noesis_setup(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    raw_path = item.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False
    if os.path.realpath(raw_path.strip()) != real_repo:
        return False
    host_id = str(item.get("hostId") or "").strip()
    exec_host_id = str(item.get("executionHostId") or "").strip()
    conn_id = str(item.get("connectionId") or "").strip()
    kind = str(item.get("kind") or "").strip().lower()
    if target_host:
        return target_host in {host_id, exec_host_id, conn_id}
    if kind and kind != "local":
        return False
    if conn_id:
        return False
    if exec_host_id and exec_host_id != "local":
        return False
    if host_id and host_id != "local":
        return False
    return True


matched = [item for item in setups if is_canonical_noesis_setup(item)]
if not matched:
    print(
        f"FAIL-CLOSED: no canonical local Noesis project setup found for repo '{real_repo}'",
        file=sys.stderr,
    )
    sys.exit(2)

for item in matched:
    sid = str(item.get("id") or "").strip()
    if not sid:
        print("FAIL-CLOSED: canonical Noesis project setup is missing an id", file=sys.stderr)
        sys.exit(2)
    cur_ws = str(item.get("worktreeBasePath") or "").strip()
    if not cur_ws or os.path.realpath(cur_ws) != expected_ws:
        print(sid)
PY
)" || exit 2

while IFS= read -r setup_id; do
  [[ -z "$setup_id" ]] && continue
  UPDATE_OUT="$(run_as_target env "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" project setup-update \
    --setup "$setup_id" \
    --worktree-base-path "${WORKSPACES_ROOT}" \
    --json)" || {
    rc=$?
    echo "FAIL-CLOSED: 'orca project setup-update --setup ${setup_id}' failed with exit code ${rc}" >&2
    exit "$rc"
  }
  python3 - "$UPDATE_OUT" "$setup_id" <<'PY'
import json
import sys

raw, sid = sys.argv[1:3]
if not raw.strip():
    print(f"FAIL-CLOSED: empty response from orca project setup-update for {sid}", file=sys.stderr)
    sys.exit(2)
try:
    doc = json.loads(raw)
except json.JSONDecodeError as exc:
    print(f"FAIL-CLOSED: invalid JSON from orca project setup-update for {sid}: {exc}", file=sys.stderr)
    sys.exit(2)
if not isinstance(doc, dict) or doc.get("ok") is not True:
    print(f"FAIL-CLOSED: orca project setup-update for {sid} returned ok!=true", file=sys.stderr)
    sys.exit(2)
PY
done <<<"$SETUP_IDS_TO_UPDATE"

# Mandatory readback of canonical Noesis project worktreeBasePath.
SETUPS_AFTER_JSON="$(run_as_target env "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" project setups --json)" || {
  echo "FAIL-CLOSED: 'orca project setups --json' readback failed" >&2
  exit 2
}
python3 - "$SETUPS_AFTER_JSON" "$WORKSPACES_ROOT" "$NOESIS_REPO_ROOT" "$NOESIS_ORCA_HOST_ID" <<'PY'
import json
import os
import sys

raw, expected_ws, canonical_repo, target_host = sys.argv[1:5]
try:
    doc = json.loads(raw)
except json.JSONDecodeError as exc:
    print(f"FAIL-CLOSED: invalid readback JSON from orca project setups: {exc}", file=sys.stderr)
    sys.exit(2)

if not isinstance(doc, dict) or doc.get("ok") is not True:
    print("FAIL-CLOSED: orca project setups readback returned ok!=true", file=sys.stderr)
    sys.exit(2)

res = doc.get("result")
setups = res.get("setups") if isinstance(res, dict) else None
if not isinstance(setups, list):
    print("FAIL-CLOSED: orca project setups readback missing result.setups", file=sys.stderr)
    sys.exit(2)

real_repo = os.path.realpath(canonical_repo)


def is_canonical_noesis_setup(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    raw_path = item.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False
    if os.path.realpath(raw_path.strip()) != real_repo:
        return False
    host_id = str(item.get("hostId") or "").strip()
    exec_host_id = str(item.get("executionHostId") or "").strip()
    conn_id = str(item.get("connectionId") or "").strip()
    kind = str(item.get("kind") or "").strip().lower()
    if target_host:
        return target_host in {host_id, exec_host_id, conn_id}
    if kind and kind != "local":
        return False
    if conn_id:
        return False
    if exec_host_id and exec_host_id != "local":
        return False
    if host_id and host_id != "local":
        return False
    return True


matched = [item for item in setups if is_canonical_noesis_setup(item)]
if not matched:
    print(f"FAIL-CLOSED: canonical Noesis setup missing on readback for '{real_repo}'", file=sys.stderr)
    sys.exit(2)

for item in matched:
    cur_ws = str(item.get("worktreeBasePath") or "").strip()
    actual_ws = os.path.realpath(cur_ws) if cur_ws else ""
    if actual_ws != expected_ws:
        print(
            f"FAIL-CLOSED: canonical Noesis setup '{item.get('id')}' readback worktreeBasePath is '{actual_ws or 'unset'}' (expected '{expected_ws}')",
            file=sys.stderr,
        )
        sys.exit(2)
PY

# 8. Print SSH host-key fingerprint and pairing commands (zero private key material).
echo ""
echo "=== NOESIS WSL2 REMOTE HOST READY (ADR-0034) ==="
if [[ -f /etc/ssh/ssh_host_ed25519_key.pub ]]; then
  echo "SSH Ed25519 Host Key Fingerprint (verify on Mac before trusting):"
  ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
fi
echo "Orca Server Unit   : ${ORCA_UNIT_NAME} (127.0.0.1:${ORCA_SERVE_PORT}, ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}, ORCA_TERMINAL_MEMORY_MAX=${ORCA_TERMINAL_MEMORY_MAX_VALUE}, DISPLAY=${ORCA_DISPLAY_VALUE})"
echo "Orca Workspaces    : ${WORKSPACES_ROOT} (agentPermissionDefault=${ORCA_AGENT_PERMISSION_DEFAULT})"
echo "Next Step (Windows): Run scripts/remote/setup_noesis_windows_tailscale_serve.ps1 in Admin pwsh"
echo "Next Step (Mac/Win): ${ORCA_PAIR_CMD} --address ${TAILSCALE_HOST}:${ORCA_SERVE_PORT}"
echo "Next Step (Phone)  : ${ORCA_PAIR_CMD} --mobile --relay"
echo "Note: Always pass --relay for Phone Cloud Relay; WSLg orca-wsl-gui (~/.config/orca-wsl-gui) is retired."
