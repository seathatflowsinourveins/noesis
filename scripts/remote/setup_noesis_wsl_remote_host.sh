#!/usr/bin/env bash
set -euo pipefail

# Idempotent Noesis WSL2 dual-machine remote host bootstrap (ADR-0034, Item 701).
# Installs loopback-only OpenSSH (127.0.0.1:12222 via sshd + ssh.socket drop-in,
# proxied by Windows Tailscale Serve TCP :2222 -> 127.0.0.1:12222), enables systemd lingering,
# verifies & installs SHA-256-pinned stablyai/orca v1.4.288 Linux server binary
# into $HOME/.local/opt/orca-server (ext4 on Disk-Z VHDX) plus the SHA-256-pinned
# orca-ide_1.4.288_amd64.deb Electron browser provider (/opt/Orca/orca-ide) and xvfb,
# configures user-systemd `orca-ide serve` on 127.0.0.1:16768 (proxied by Windows
# Tailscale Serve TCP :6768 -> 127.0.0.1:16768, pairing address <TAILSCALE_HOST>:6768) with pinned
# ORCA_USER_DATA_PATH ($HOME/.config/orca via 05-orca-profile.conf), cgroup v2 memory
# limits (16G), 20-browser-provider.conf (DISPLAY=:0), native Linux ext4
# $HOME/workspaces worktreeBasePath (ADR-0033; legacy /mnt/z/workspaces
# drainable), owner-approved agentPermissionDefault=full-access WSL unattended-worker
# posture, and canonical PATH order
# ($HOME/.local/share/mise/shims -> $HOME/.local/bin -> $HOME/.local/npm-global/bin).
#
# Never binds 0.0.0.0, never opens live broker ports (4001/7496/8798/8796/9223),
# never modifies /mnt/z/noesis, and never prints secrets or private keys.

ORCA_VERSION="1.4.288"
ORCA_ASSET="orca-server-linux-x64.tar.gz"
ORCA_URL="https://github.com/stablyai/orca/releases/download/v${ORCA_VERSION}/${ORCA_ASSET}"
ORCA_SHA256="a99094e13d24133f0957e1446ae64198d91a93575246da7b5f16bece497deaf6"

ORCA_DESKTOP_DEB="orca-ide_${ORCA_VERSION}_amd64.deb"
ORCA_DESKTOP_URL="https://github.com/stablyai/orca/releases/download/v${ORCA_VERSION}/${ORCA_DESKTOP_DEB}"
ORCA_DESKTOP_SHA256="95ae83e58aff9e8dafcebd10c3004b217efcd7a22500bb327aca3b1f60b7da7a"
ORCA_DESKTOP_BIN="${NOESIS_ORCA_DESKTOP_BIN:-/opt/Orca/orca-ide}"

SSH_TAILSCALE_PORT="2222"
SSH_PORT="12222"
ORCA_PAIRING_PORT="6768"
ORCA_SERVE_PORT="16768"
ORCA_TERMINAL_MEMORY_MAX_VALUE="${ORCA_TERMINAL_MEMORY_MAX:-16G}"
ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE="${ORCA_TERMINAL_MEMORY_SWAP_MAX:-0}"
ORCA_DISPLAY_VALUE="${ORCA_DISPLAY:-:0}"
ORCA_XERJ_URL_VALUE="${NOESIS_WSL_XERJ_URL:-http://127.0.0.1:19200}"
ORCA_AGENT_PERMISSION_DEFAULT="${NOESIS_ORCA_AGENT_PERMISSION_DEFAULT:-full-access}"
TAILSCALE_HOST="${TIER0_TAILSCALE_HOST:-noesis.tailnet.example}"
NOESIS_REPO_ROOT="${NOESIS_REPO_ROOT:-$HOME/noesis}"
NOESIS_ORCA_HOST_ID="${NOESIS_ORCA_HOST_ID:-}"
ORCA_STOP_WAIT_SECS="${NOESIS_ORCA_STOP_WAIT_SECS:-10}"
ORCA_READY_WAIT_SECS="${NOESIS_ORCA_READY_WAIT_SECS:-10}"
FORBIDDEN_PORTS=(4001 7496 8798 8796 9223)

DRY_RUN=false
PUBKEY_FILE=""

usage() {
  cat <<'EOF'
Usage: scripts/remote/setup_noesis_wsl_remote_host.sh [--dry-run] [--pubkey-file <path>] [--tailscale-host <fqdn>]

Idempotently configures Noesis WSL2 for Tailscale-proxied SSH (127.0.0.1:12222,
Tailscale Serve TCP :2222 -> 127.0.0.1:12222) and headless Linux Orca Server
(127.0.0.1:16768, Tailscale Serve TCP :6768 -> 127.0.0.1:16768, stablyai/orca v1.4.288) with
pinned ORCA_USER_DATA_PATH ($HOME/.config/orca), pinned Electron browser provider
(orca-ide_1.4.288_amd64.deb + xvfb + DISPLAY=:0), native Linux ext4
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
    echo "FAIL-CLOSED: unsupported agentPermissionDefault (expected ask|auto|full-access)" >&2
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
SSH_SOCKET_DROPIN="/etc/systemd/system/ssh.socket.d/10-noesis-loopback-12222.conf"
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

# Enforces ADR-0034 listener bind policy via live socket inventory (fail-closed if ss fails).
# Modes:
#   offline -> requires ss exit 0, zero forbidden broker/CDP ports, zero wildcard binds,
#              zero non-loopback binds on Orca/SSH ports.
#   online  -> all offline checks PLUS requires an active loopback listener on ORCA_SERVE_PORT.
enforce_adr0034_listener_bind_policy() {
  local mode="${1:-offline}"
  local orca_port="${ORCA_SERVE_PORT:-16768}"
  local ssh_port="${SSH_PORT:-12222}"
  if ! command -v ss >/dev/null 2>&1; then
    echo "FAIL-CLOSED: socket inventory (ss) is unavailable; refusing host permission operation" >&2
    exit 2
  fi
  local ss_out=""
  if ! ss_out="$(ss -lntH 2>/dev/null)"; then
    echo "FAIL-CLOSED: socket inventory (ss -lntH) failed; refusing host permission operation" >&2
    exit 2
  fi
  python3 - "$mode" "$orca_port" "$ssh_port" "$ss_out" <<'PY'
import sys

mode, orca_port, ssh_port, ss_out = sys.argv[1:5]
if mode not in {"offline", "online"}:
    print("FAIL-CLOSED: invalid listener bind check mode", file=sys.stderr)
    sys.exit(2)

FORBIDDEN_PORTS = {"4001", "7496", "8798", "8796", "9223"}
MANAGED_PORTAL_PORTS = {
    "1420",
    "2222",
    "2718",
    "3000",
    "3001",
    "4213",
    "4214",
    "5000",
    "6768",
    "6900",
    "6901",
    "7575",
    "8000",
    "8010",
    "8080",
    "8090",
    "8793",
    "9090",
    "9093",
    "9200",
    "9464",
    "11420",
    "12222",
    "12718",
    "13000",
    "13001",
    "13133",
    "15000",
    "16768",
    "16900",
    "16905",
    "17575",
    "18010",
    "18080",
    "18090",
    "18793",
    "19090",
    "19093",
    "19200",
    "20128",
}
LOOPBACK_HOSTS = {"127.0.0.1", "::1"}
WILDCARD_HOSTS = {"0.0.0.0", "*", "::", "0:0:0:0:0:0:0:0", "::ffff:0.0.0.0"}


def split_host_port(addr: str) -> tuple[str, str]:
    if addr.startswith("["):
        end = addr.rfind("]:")
        if end != -1:
            host = addr[1:end]
            port = addr[end + 2 :]
            return host.split("%", 1)[0], port
    idx = addr.rfind(":")
    if idx == -1:
        return addr, ""
    host = addr[:idx]
    port = addr[idx + 1 :]
    return host.split("%", 1)[0], port


orca_loopback = False
for raw_line in ss_out.splitlines():
    parts = raw_line.split()
    if len(parts) < 4:
        continue
    local_addr = parts[3]
    host, port = split_host_port(local_addr)
    if port in FORBIDDEN_PORTS:
        print(
            f"FAIL-CLOSED: forbidden broker/CDP port {port} is listening; refusing permission write",
            file=sys.stderr,
        )
        sys.exit(2)
    if host in WILDCARD_HOSTS:
        print(
            "FAIL-CLOSED: wildcard TCP listener detected (ADR-0034 loopback-only invariant violated)",
            file=sys.stderr,
        )
        sys.exit(2)
    if port == orca_port:
        if host in LOOPBACK_HOSTS:
            orca_loopback = True
        else:
            print(
                f"FAIL-CLOSED: non-loopback listener detected on Orca port {orca_port}",
                file=sys.stderr,
            )
            sys.exit(2)
    if port == ssh_port and host not in LOOPBACK_HOSTS:
        print(
            f"FAIL-CLOSED: non-loopback listener detected on SSH port {ssh_port}",
            file=sys.stderr,
        )
        sys.exit(2)
    if port in MANAGED_PORTAL_PORTS and host not in LOOPBACK_HOSTS:
        print(
            f"FAIL-CLOSED: non-loopback listener detected on managed portal port {port} (ADR-0034 loopback-only invariant violated)",
            file=sys.stderr,
        )
        sys.exit(2)

if mode == "online" and not orca_loopback:
    print(
        f"FAIL-CLOSED: expected loopback listener on Orca port {orca_port} is absent",
        file=sys.stderr,
    )
    sys.exit(2)
PY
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

# Probes processes matching a pgrep -f pattern without swallowing or rewriting pgrep errors.
# Uses a bracketed ERE lead character (e.g. [o]rcad/..., [/]opt/...) so the probe regex
# never self-matches a shell command line. Preserves raw pgrep exit status strictly:
#   0 = matching process found (raw pgrep exit 0 — fail-closed, NEVER rewritten to 1)
#   1 = confirmed no matching process (ONLY raw pgrep exit 1 may proceed)
#   2 = pgrep unavailable or exited >= 2 (fail-closed)
is_process_matching() {
  local pattern="$1"
  command -v pgrep >/dev/null 2>&1 || return 2
  local probe_pattern="$pattern"
  if [[ "$probe_pattern" =~ ^[A-Za-z0-9/] ]]; then
    probe_pattern="[${probe_pattern:0:1}]${probe_pattern:1}"
  fi
  local pgrep_rc=0
  pgrep -f "$probe_pattern" >/dev/null 2>&1 || pgrep_rc=$?
  case "$pgrep_rc" in
    0)
      return 0
      ;;
    1)
      return 1
      ;;
    *)
      return 2
      ;;
  esac
}

assert_process_probe_stopped() {
  local proc_rc="$1"
  local artifact_label="$2"
  local pattern_label="$3"
  if [[ "$proc_rc" -eq 0 ]]; then
    echo "FAIL-CLOSED: refusing to replace ${artifact_label} while orca-serve.service, orca-wsl-gui.service, orca-server/orcad, or ${ORCA_DESKTOP_BIN} is running" >&2
    exit 2
  fi
  if [[ "$proc_rc" -ne 1 ]]; then
    echo "FAIL-CLOSED: pgrep probe failed (rc=${proc_rc}) while checking '${pattern_label}' before replacing ${artifact_label}; refusing binary replacement" >&2
    exit 2
  fi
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
    || is_user_service_active "orca-wsl-gui.service"; then
    echo "FAIL-CLOSED: refusing to replace ${artifact_label} while orca-serve.service, orca-wsl-gui.service, orca-server/orcad, or ${ORCA_DESKTOP_BIN} is running" >&2
    exit 2
  fi

  local proc_rc=0
  is_process_matching "${ORCA_INSTALL_DIR}/" || proc_rc=$?
  assert_process_probe_stopped "$proc_rc" "$artifact_label" "${ORCA_INSTALL_DIR}/"

  proc_rc=0
  is_process_matching "orcad/orcad-server\\.js" || proc_rc=$?
  assert_process_probe_stopped "$proc_rc" "$artifact_label" "orcad/orcad-server.js"

  proc_rc=0
  is_process_matching "orcad/daemon-entry\\.js" || proc_rc=$?
  assert_process_probe_stopped "$proc_rc" "$artifact_label" "orcad/daemon-entry.js"

  proc_rc=0
  is_process_matching "${ORCA_DESKTOP_BIN}" || proc_rc=$?
  assert_process_probe_stopped "$proc_rc" "$artifact_label" "${ORCA_DESKTOP_BIN}"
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


if (
    not raw_ws
    or raw_ws != raw_ws.strip()
    or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_ws)
    or not raw_ws.startswith("/")
):
    print(
        f"FAIL-CLOSED: workspaces root must be a clean absolute path without leading/trailing whitespace or control characters: '{raw_ws}'",
        file=sys.stderr,
    )
    sys.exit(2)

real_ws = os.path.realpath(raw_ws)
if (
    not real_ws
    or real_ws != real_ws.strip()
    or any(ord(ch) < 32 or ord(ch) == 127 for ch in real_ws)
    or not real_ws.startswith("/")
):
    print(
        f"FAIL-CLOSED: resolved workspaces root is invalid or contains whitespace/control characters: '{real_ws}'",
        file=sys.stderr,
    )
    sys.exit(2)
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
  if [[ -z "${TAILSCALE_HOST:-}" || ! "$TAILSCALE_HOST" =~ ^[A-Za-z0-9.-]+$ || "$TAILSCALE_HOST" == "noesis.tailnet.example" || "$TAILSCALE_HOST" == *.example ]]; then
    echo "FAIL-CLOSED: write_orca_systemd_dropins requires a validated non-placeholder TAILSCALE_HOST (got '${TAILSCALE_HOST:-unset}')" >&2
    return 2
  fi
  local user_systemd_dir="${TARGET_HOME}/.config/systemd/user"
  local dropin_dir="${user_systemd_dir}/${unit_name}.d"
  ORCA_SERVE_PROFILE="${ORCA_SERVE_PROFILE:-${TARGET_HOME}/.config/orca}"
  ORCA_TERMINAL_MEMORY_MAX_VALUE="${ORCA_TERMINAL_MEMORY_MAX_VALUE:-16G}"
  ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE="${ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE:-0}"
  ORCA_DISPLAY_VALUE="${ORCA_DISPLAY_VALUE:-:0}"
  ORCA_XERJ_URL_VALUE="${ORCA_XERJ_URL_VALUE:-http://127.0.0.1:19200}"
  local env_d_dir="${TARGET_HOME}/.config/environment.d"
  run_as_target mkdir -p "$dropin_dir" "$env_d_dir"
  cat <<EOF | run_as_target tee "${env_d_dir}/50-tier0-wsl-endpoints.conf" >/dev/null
XERJ_URL=${ORCA_XERJ_URL_VALUE}
TIER0_XERJ_URL=${ORCA_XERJ_URL_VALUE}
ORCA_SERVE_PORT=${ORCA_SERVE_PORT:-16768}
TIER0_TAILSCALE_HOST=${TAILSCALE_HOST}
EOF

  cat <<EOF | run_as_target tee "${dropin_dir}/05-orca-profile.conf" >/dev/null
[Service]
Environment=ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}
EOF

  cat <<EOF | run_as_target tee "${dropin_dir}/10-cgroup-memory.conf" >/dev/null
[Service]
Environment=ORCA_TERMINAL_MEMORY_MAX=${ORCA_TERMINAL_MEMORY_MAX_VALUE}
Environment=ORCA_TERMINAL_MEMORY_SWAP_MAX=${ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE}
EOF

  cat <<EOF | run_as_target tee "${dropin_dir}/15-noesis-loopback-16768.conf" >/dev/null
[Service]
Environment=ORCA_SERVE_BIND=127.0.0.1
Environment=ORCA_SERVE_PORT=${ORCA_SERVE_PORT:-16768}
Environment=ORCA_PAIRING_PORT=${ORCA_PAIRING_PORT:-6768}
EnvironmentFile=%h/.config/environment.d/50-tier0-wsl-endpoints.conf
ExecStartPre=/usr/bin/test -n "\${TIER0_TAILSCALE_HOST}"
EOF

  cat <<EOF | run_as_target tee "${dropin_dir}/20-browser-provider.conf" >/dev/null
[Service]
Environment=DISPLAY=${ORCA_DISPLAY_VALUE}
EOF

  cat <<EOF | run_as_target tee "${dropin_dir}/25-xerj-endpoint.conf" >/dev/null
[Service]
Environment=XERJ_URL=${ORCA_XERJ_URL_VALUE}
Environment=TIER0_XERJ_URL=${ORCA_XERJ_URL_VALUE}
EOF
}

# Validates pinned Orca v1.4.285 profile-state SQLite schema (profile-state-database-schema.ts &
# profile-state-database-validation.ts), profile identity, content_hash, and settings convergence.
# Modes:
#   precheck -> exits 0 if already converged (valid schema + absolute workspaceDir + perm),
#               exits 10 if valid schema & needs convergence, exits 2 if invalid/incompatible.
#   readback -> exits 0 if valid schema + converged, exits 2 on any mismatch/incompatibility.
check_orca_profile_db_state() {
  local mode="$1"
  local db_path="$2"
  local profile_dir="$3"
  local expected_ws="$4"
  local target_perm="${5:-}"
  local overrides_out_file="${6:-}"
  run_as_target python3 - "$mode" "$db_path" "$profile_dir" "$expected_ws" "$target_perm" "$overrides_out_file" <<'PY'
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import sys
from pathlib import Path

mode, db_path, profile_dir, expected_ws, target_perm = sys.argv[1:6]
overrides_out_file = sys.argv[6] if len(sys.argv) > 6 else ""
ALLOWED_MODES = {"ask", "auto", "full-access"}
EXPECTED_PROFILE_ID = "local-default"
MAX_SAFE_INT = (1 << 53) - 1
if mode not in {"precheck", "online_precheck", "readback", "export_overrides"}:
    print("FAIL-CLOSED: invalid profile DB check mode", file=sys.stderr)
    sys.exit(2)
REGISTERED_AGENTS = frozenset({
    "aider", "amp", "ante", "antigravity", "aug", "autohand",
    "claude", "claude-agent-teams", "cline", "codebuddy", "codebuff",
    "codex", "command-code", "continue", "copilot", "crush", "cursor",
    "devin", "droid", "dsh", "freebuff", "goose", "grok", "hermes",
    "jcode", "kilo", "kimi", "kiro", "mimo-code", "mistral-vibe",
    "muse", "omp", "openclaude", "opencode", "opencode2",
    "pi", "prime-agent", "qoder", "qoder-cn", "qwen-code", "rovo",
    "trae", "zcode",
})

if target_perm and target_perm not in ALLOWED_MODES:
    print(
        "FAIL-CLOSED: unsupported target permission mode (expected ask, auto, or full-access)",
        file=sys.stderr,
    )
    sys.exit(2)

real_profile = os.path.realpath(profile_dir)
expected_db = os.path.join(real_profile, "profiles", EXPECTED_PROFILE_ID, "profile-state.db")
real_db = os.path.realpath(db_path)

if not os.path.exists(db_path):
    print(f"FAIL-CLOSED: Orca profile DB missing at {db_path}", file=sys.stderr)
    sys.exit(2)

parent_dir = os.path.dirname(db_path)
grandparent_dir = os.path.dirname(parent_dir)
if (
    os.path.islink(db_path)
    or os.path.islink(parent_dir)
    or os.path.islink(grandparent_dir)
    or os.path.commonpath([real_profile, real_db]) != real_profile
    or real_db != expected_db
):
    print(
        f"FAIL-CLOSED: profile DB does not resolve to canonical '{EXPECTED_PROFILE_ID}' path under '{real_profile}'",
        file=sys.stderr,
    )
    sys.exit(2)

if not os.path.isfile(real_db):
    print(f"FAIL-CLOSED: profile DB is not a regular file: '{real_db}'", file=sys.stderr)
    sys.exit(2)

HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
REQUIRED_TABLES_V1: dict[str, dict[str, tuple[str, int, int]]] = {
    "profile_state_meta": {
        "key": ("TEXT", 1, 1),
        "value": ("TEXT", 1, 0),
    },
    "profile_state_documents": {
        "domain": ("TEXT", 1, 1),
        "payload": ("TEXT", 1, 0),
        "domain_version": ("INTEGER", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
        "content_hash": ("TEXT", 1, 0),
    },
}
REQUIRED_TABLES_V2_EXTRA: dict[str, dict[str, tuple[str, int, int]]] = {
    "profile_state_automation_runs_meta": {
        "domain": ("TEXT", 1, 1),
        "presence": ("TEXT", 1, 0),
        "domain_version": ("INTEGER", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
        "content_hash": ("TEXT", 1, 0),
    },
    "profile_state_automation_runs": {
        "run_id": ("TEXT", 1, 1),
        "ordinal": ("INTEGER", 1, 0),
        "payload": ("TEXT", 1, 0),
        "content_hash": ("TEXT", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
    },
}


def fail_closed(msg: str) -> None:
    print(f"FAIL-CLOSED: {msg}", file=sys.stderr)
    sys.exit(2)


def is_safe_int(val: object, minimum: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and minimum <= val <= MAX_SAFE_INT


def validate_overrides_map(raw_overrides: object, field_name: str) -> tuple[dict[str, str], str]:
    if not isinstance(raw_overrides, dict):
        return {}, f"settings.{field_name} is not a JSON object"
    if "openclaw" in raw_overrides:
        return {}, f"settings.{field_name} contains an excluded OpenClaw override"
    parsed: dict[str, str] = {}
    bad = 0
    for k, v in raw_overrides.items():
        if (
            not isinstance(k, str)
            or k not in REGISTERED_AGENTS
            or not isinstance(v, str)
            or v not in ALLOWED_MODES
        ):
            bad += 1
        else:
            parsed[k] = v
    if bad > 0:
        suffix = "y" if bad == 1 else "ies"
        return {}, f"settings.{field_name} has {bad} invalid override entr{suffix}"
    return parsed, ""


def validate_permission_settings(
    settings: dict[str, object],
    *,
    require_present: bool,
) -> tuple[str, dict[str, str], str]:
    candidates: dict[str, str] = {}
    for key in ("agentPermissionDefault", "nativeChatPermissionMode"):
        if key in settings:
            raw_val = settings.get(key)
            if not isinstance(raw_val, str):
                return "", {}, f"settings.{key} has non-string type ({type(raw_val).__name__})"
            if raw_val not in ALLOWED_MODES:
                return "", {}, f"settings.{key} has unsupported permission value"
            candidates[key] = raw_val

    nested_overrides: dict[str, str] = {}
    has_nested_overrides = False
    if "agentPermission" in settings:
        nested = settings.get("agentPermission")
        if not isinstance(nested, dict):
            return "", {}, "settings.agentPermission is not a JSON object"
        if "default" not in nested:
            return "", {}, "settings.agentPermission is missing required 'default' key"
        raw_nested = nested.get("default")
        if not isinstance(raw_nested, str):
            return "", {}, f"settings.agentPermission.default has non-string type ({type(raw_nested).__name__})"
        if raw_nested not in ALLOWED_MODES:
            return "", {}, "settings.agentPermission.default has unsupported permission value"
        candidates["agentPermission.default"] = raw_nested
        if "overrides" in nested:
            has_nested_overrides = True
            nested_overrides, ovr_err = validate_overrides_map(
                nested.get("overrides"), "agentPermission.overrides"
            )
            if ovr_err:
                return "", {}, ovr_err

    typed_overrides: dict[str, str] = {}
    has_typed_overrides = False
    if "agentPermissionOverrides" in settings:
        has_typed_overrides = True
        typed_overrides, ovr_err = validate_overrides_map(
            settings.get("agentPermissionOverrides"), "agentPermissionOverrides"
        )
        if ovr_err:
            return "", {}, ovr_err

    merged_overrides: dict[str, str] = {}
    if has_nested_overrides:
        merged_overrides.update(nested_overrides)
    if has_typed_overrides:
        for agent_id, mode_val in typed_overrides.items():
            if agent_id in merged_overrides and merged_overrides[agent_id] != mode_val:
                return "", {}, "contradictory per-agent permission overrides across legacy and typed maps"
            merged_overrides[agent_id] = mode_val

    if not candidates:
        if require_present:
            return "", {}, "settings permission keys missing"
        return "", merged_overrides, ""

    unique_perms = set(candidates.values())
    if len(unique_perms) > 1:
        detail = ", ".join(
            f"{k}={v if v in ALLOWED_MODES else 'invalid'}"
            for k, v in sorted(candidates.items())
        )
        return "", {}, f"contradictory permission keys ({detail})"

    return next(iter(unique_perms)), merged_overrides, ""


def _reject_non_finite_const(_token: str) -> object:
    raise ValueError("non_finite_json_constant")


def _parse_finite_int(token: str) -> int:
    if len(token.lstrip("-")) > 400:
        raise ValueError("non_finite_json_number")
    val = int(token)
    try:
        as_float = float(val)
    except OverflowError as exc:
        raise ValueError("non_finite_json_number") from exc
    if not math.isfinite(as_float):
        raise ValueError("non_finite_json_number")
    return val


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError("non_finite_json_number")
    return val


def _assert_finite_json_tree(obj: object) -> None:
    stack: list[object] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, bool):
            continue
        if isinstance(cur, (int, float)):
            try:
                as_float = float(cur)
            except OverflowError as exc:
                raise ValueError("non_finite_json_number") from exc
            if not math.isfinite(as_float):
                raise ValueError("non_finite_json_number")
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


def strict_json_loads(raw_text: str) -> object:
    parsed = json.loads(
        raw_text,
        parse_constant=_reject_non_finite_const,
        parse_int=_parse_finite_int,
        parse_float=_parse_finite_float,
    )
    _assert_finite_json_tree(parsed)
    return parsed


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        balanced = True
        in_quote: str | None = None
        for idx, ch in enumerate(s):
            if in_quote is not None:
                if ch == in_quote:
                    in_quote = None
                continue
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(s) - 1:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        s = s[1:-1].strip()
    return s


def is_null_default(col_default: object) -> bool:
    if col_default is None:
        return True
    stripped = _strip_outer_parens(str(col_default))
    if not stripped:
        return True
    return stripped.upper() == "NULL"


TABLE_UPSERT_PROBES: dict[str, tuple[str, ...]] = {
    "profile_state_meta": (
        "INSERT INTO profile_state_meta (key, value) VALUES ('revision', '1') "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        "INSERT INTO profile_state_meta (key, value) VALUES ('revision', '2') "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    ),
    "profile_state_documents": (
        "INSERT INTO profile_state_documents "
        "(domain, payload, domain_version, revision, updated_at, content_hash) "
        "VALUES ('settings', '{}', 1, 1, 0, "
        "'0000000000000000000000000000000000000000000000000000000000000000') "
        "ON CONFLICT(domain) DO UPDATE SET "
        "payload = excluded.payload, domain_version = excluded.domain_version, "
        "revision = excluded.revision, updated_at = excluded.updated_at, "
        "content_hash = excluded.content_hash",
        "INSERT INTO profile_state_documents "
        "(domain, payload, domain_version, revision, updated_at, content_hash) "
        "VALUES ('settings', '{\"v\":2}', 1, 2, 1, "
        "'1111111111111111111111111111111111111111111111111111111111111111') "
        "ON CONFLICT(domain) DO UPDATE SET "
        "payload = excluded.payload, domain_version = excluded.domain_version, "
        "revision = excluded.revision, updated_at = excluded.updated_at, "
        "content_hash = excluded.content_hash",
        "UPDATE profile_state_documents SET payload = '{}', revision = 3, updated_at = 2, "
        "content_hash = '2222222222222222222222222222222222222222222222222222222222222222' "
        "WHERE domain = 'settings'",
    ),
    "profile_state_automation_runs_meta": (
        "INSERT INTO profile_state_automation_runs_meta "
        "(domain, presence, domain_version, revision, updated_at, content_hash) "
        "VALUES ('automationRuns', 'present', 1, 0, 0, "
        "'0000000000000000000000000000000000000000000000000000000000000000') "
        "ON CONFLICT(domain) DO UPDATE SET "
        "presence = excluded.presence, domain_version = excluded.domain_version, "
        "revision = excluded.revision, updated_at = excluded.updated_at, "
        "content_hash = excluded.content_hash",
        "INSERT INTO profile_state_automation_runs_meta "
        "(domain, presence, domain_version, revision, updated_at, content_hash) "
        "VALUES ('automationRuns', 'present', 1, 1, 1, "
        "'1111111111111111111111111111111111111111111111111111111111111111') "
        "ON CONFLICT(domain) DO UPDATE SET "
        "presence = excluded.presence, domain_version = excluded.domain_version, "
        "revision = excluded.revision, updated_at = excluded.updated_at, "
        "content_hash = excluded.content_hash",
    ),
    "profile_state_automation_runs": (
        "INSERT INTO profile_state_automation_runs "
        "(run_id, ordinal, payload, content_hash, revision, updated_at) "
        "VALUES ('probe-run', 0, '{}', "
        "'0000000000000000000000000000000000000000000000000000000000000000', 1, 0) "
        "ON CONFLICT(run_id) DO UPDATE SET "
        "ordinal = excluded.ordinal, payload = excluded.payload, "
        "content_hash = excluded.content_hash, revision = excluded.revision, "
        "updated_at = excluded.updated_at",
        "INSERT INTO profile_state_automation_runs "
        "(run_id, ordinal, payload, content_hash, revision, updated_at) "
        "VALUES ('probe-run', 1, '{}', "
        "'1111111111111111111111111111111111111111111111111111111111111111', 2, 1) "
        "ON CONFLICT(run_id) DO UPDATE SET "
        "ordinal = excluded.ordinal, payload = excluded.payload, "
        "content_hash = excluded.content_hash, revision = excluded.revision, "
        "updated_at = excluded.updated_at",
    ),
}


def verify_table_upsert_compatibility(con: sqlite3.Connection, tbl: str) -> bool:
    probes = TABLE_UPSERT_PROBES.get(tbl)
    if not probes:
        return True
    ddl_row = con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
    ).fetchone()
    if not ddl_row or not isinstance(ddl_row[0], str) or not ddl_row[0].strip():
        return False
    probe_con = sqlite3.connect(":memory:")
    try:
        probe_con.execute(ddl_row[0])
        for stmt in probes:
            probe_con.execute(stmt)
        return True
    except sqlite3.Error:
        return False
    finally:
        probe_con.close()


def verify_revision_ceiling(
    con: sqlite3.Connection, tables: set[str], meta_rev: int
) -> None:
    checks: list[tuple[str, int]] = [("profile_state_documents", 1)]
    if "profile_state_automation_runs_meta" in tables:
        checks.append(("profile_state_automation_runs_meta", 0))
    if "profile_state_automation_runs" in tables:
        checks.append(("profile_state_automation_runs", 1))
    if "profile_state_document_parts_meta" in tables:
        checks.append(("profile_state_document_parts_meta", 1))
    for tbl, min_rev in checks:
        for (row_rev,) in con.execute(f"SELECT revision FROM {tbl}").fetchall():
            if not is_safe_int(row_rev, min_rev) or int(row_rev) > meta_rev:
                fail_closed(
                    f"profile-state table '{tbl}' contains revision exceeding or invalid for profile revision ({meta_rev}) in {real_db}"
                )


def validate_schema_and_read_settings(con: sqlite3.Connection) -> tuple[dict[str, object], int, int]:
    uv_row = con.execute("PRAGMA user_version").fetchone()
    user_version = uv_row[0] if uv_row else None
    require_v3 = mode in {"online_precheck", "readback"}
    if (
        not isinstance(user_version, int)
        or isinstance(user_version, bool)
        or (user_version != 3 if require_v3 else not (1 <= user_version <= 3))
    ):
        expected_uv = "3" if require_v3 else "1..3"
        fail_closed(
            f"unsupported Orca profile-state schema user_version in {real_db} (expected {expected_uv})"
        )

    tables = {
        row[0]
        for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if isinstance(row[0], str)
    }
    required_tables = dict(REQUIRED_TABLES_V1)
    if user_version >= 2:
        required_tables.update(REQUIRED_TABLES_V2_EXTRA)

    for tbl, expected_cols in required_tables.items():
        if tbl not in tables:
            fail_closed(f"profile-state DB {real_db} missing required table '{tbl}'")
        col_rows = con.execute(f"PRAGMA table_info({tbl})").fetchall()
        actual_cols: dict[str, tuple[str, int, int]] = {}
        for col in col_rows:
            if len(col) < 6 or not isinstance(col[1], str) or not isinstance(col[2], str):
                fail_closed(f"profile-state table '{tbl}' has malformed column metadata in {real_db}")
            col_name = col[1]
            col_type = col[2].upper()
            col_notnull = int(col[3])
            col_default = col[4]
            col_pk = int(col[5])
            actual_cols[col_name] = (col_type, col_notnull, col_pk)
            if col_name not in expected_cols and col_notnull == 1 and is_null_default(col_default):
                fail_closed(
                    f"profile-state table '{tbl}' has incompatible extra NOT NULL column without usable non-null default"
                )
        for col_name, spec in expected_cols.items():
            if actual_cols.get(col_name) != spec:
                fail_closed(
                    f"profile-state table '{tbl}' has incompatible required column '{col_name}'"
                )
        if not verify_table_upsert_compatibility(con, tbl):
            fail_closed(
                f"profile-state table '{tbl}' failed isolated SQLite upsert compatibility probe"
            )

    pid_rows = con.execute(
        "SELECT value FROM profile_state_meta WHERE key='profile_id'"
    ).fetchall()
    if len(pid_rows) != 1 or not isinstance(pid_rows[0][0], str) or not pid_rows[0][0]:
        fail_closed(f"profile-state DB {real_db} is missing unique profile_id in profile_state_meta")
    if pid_rows[0][0] != EXPECTED_PROFILE_ID:
        fail_closed(
            f"profile-state DB {real_db} profile_id mismatch (expected '{EXPECTED_PROFILE_ID}')"
        )

    meta_rev = 0
    rev_rows = con.execute(
        "SELECT value FROM profile_state_meta WHERE key='revision'"
    ).fetchall()
    if len(rev_rows) > 1:
        fail_closed(f"profile-state DB {real_db} has duplicate revision rows in profile_state_meta")
    if len(rev_rows) == 1:
        if not isinstance(rev_rows[0][0], str) or not re.fullmatch(r"[0-9]+", rev_rows[0][0]):
            fail_closed(f"profile-state DB {real_db} has invalid profile_state_meta revision")
        meta_rev = int(rev_rows[0][0])
        if not is_safe_int(meta_rev, 0):
            fail_closed(f"profile-state DB {real_db} profile_state_meta revision exceeds safe integer bound")

    verify_revision_ceiling(con, tables, meta_rev)

    rows = con.execute(
        "SELECT payload, domain_version, revision, updated_at, content_hash "
        "FROM profile_state_documents WHERE domain='settings'"
    ).fetchall()
    if len(rows) == 0:
        fail_closed(f"settings document absent in {real_db}")
    if len(rows) > 1:
        fail_closed(f"duplicate settings documents in {real_db}")
    payload, domain_version, doc_rev, updated_at, content_hash = rows[0]
    if (
        not isinstance(payload, str)
        or not payload
        or not is_safe_int(domain_version, 1)
        or not is_safe_int(doc_rev, 1)
        or not is_safe_int(updated_at, 0)
        or not isinstance(content_hash, str)
        or not HEX64_RE.fullmatch(content_hash)
    ):
        fail_closed(f"settings document row metadata is invalid in {real_db}")

    actual_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if actual_hash != content_hash:
        fail_closed(f"settings document content_hash mismatch in {real_db}")

    if doc_rev > meta_rev:
        fail_closed(
            f"settings document revision ({doc_rev}) exceeds profile_state_meta revision ({meta_rev}) in {real_db}"
        )

    try:
        data = strict_json_loads(payload)
    except (json.JSONDecodeError, ValueError):
        fail_closed(f"settings document JSON invalid or non-finite in {real_db}")
    if not isinstance(data, dict):
        fail_closed(f"settings payload in {real_db} is not a JSON object")

    return data, doc_rev, meta_rev


try:
    con = sqlite3.connect(f"{Path(real_db).as_uri()}?mode=ro", uri=True, isolation_level=None)
    try:
        con.execute("BEGIN DEFERRED")
        try:
            data, _, _ = validate_schema_and_read_settings(con)
        finally:
            if con.in_transaction:
                con.execute("ROLLBACK")
    finally:
        con.close()
except sqlite3.Error as exc:
    fail_closed(f"unable to read settings from {real_db} ({type(exc).__name__})")

raw_ws_val = data.get("workspaceDir")
ws_is_abs = (
    isinstance(raw_ws_val, str)
    and bool(raw_ws_val)
    and raw_ws_val == raw_ws_val.strip()
    and os.path.isabs(raw_ws_val)
)
actual_ws = os.path.realpath(raw_ws_val) if ws_is_abs else ""
ws_match = ws_is_abs and actual_ws == expected_ws

actual_perm, actual_overrides, perm_error = validate_permission_settings(
    data, require_present=bool(target_perm)
)
if perm_error:
    fail_closed(f"{perm_error} in {real_db}")

perm_match = (not target_perm) or (actual_perm == target_perm)

if mode == "precheck":
    if ws_match and perm_match:
        if overrides_out_file:
            if (
                overrides_out_file != overrides_out_file.strip()
                or not os.path.isabs(overrides_out_file)
            ):
                fail_closed("override snapshot path must be an absolute path without whitespace")
            snap_parent = os.path.dirname(overrides_out_file)
            try:
                p_st = os.lstat(snap_parent)
            except OSError:
                fail_closed("private override snapshot directory does not exist")
            if (
                not stat.S_ISDIR(p_st.st_mode)
                or p_st.st_uid != os.geteuid()
                or (p_st.st_mode & 0o077) != 0
            ):
                fail_closed(
                    "override snapshot directory must be a target-user-owned 0700 private directory"
                )
            snap_payload = (
                json.dumps(
                    {"state": "existing", "overrides": actual_overrides},
                    separators=(",", ":"),
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            snap_fd = -1
            try:
                snap_fd = os.open(
                    overrides_out_file,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                )
                os.fchmod(snap_fd, 0o600)
                with os.fdopen(snap_fd, "wb") as snap_fh:
                    snap_fd = -1
                    snap_fh.write(snap_payload)
            except OSError as exc:
                fail_closed(
                    f"unable to write private 0600 override snapshot ({type(exc).__name__})"
                )
            finally:
                if snap_fd >= 0:
                    try:
                        os.close(snap_fd)
                    except OSError:
                        pass
        sys.exit(0)
    sys.exit(10)

if not ws_is_abs:
    fail_closed(
        f"settings.workspaceDir in {real_db} must be an absolute path without leading/trailing whitespace (expected '{expected_ws}')"
    )
if actual_ws != expected_ws:
    fail_closed(
        f"settings.workspaceDir in {real_db} does not match expected '{expected_ws}'"
    )
if mode == "online_precheck":
    sys.exit(0 if perm_match else 10)

if target_perm and actual_perm != target_perm:
    actual_label = actual_perm if actual_perm in ALLOWED_MODES else "invalid"
    fail_closed(
        f"settings permission mode in {real_db} is '{actual_label}' (expected '{target_perm}')"
    )
if mode == "export_overrides":
    print(json.dumps(actual_overrides, separators=(",", ":"), sort_keys=True, allow_nan=False))
sys.exit(0)
PY
}

classify_orca_profile_db_existence() {
  run_as_target python3 - "$1" "$2" <<'PY'
import os
import stat
import sys

db_path, profile_dir = sys.argv[1:3]
if not os.path.isabs(profile_dir) or db_path != os.path.join(
    profile_dir, "profiles", "local-default", "profile-state.db"
):
    sys.exit("FAIL-CLOSED: expected the canonical local-default profile database path")

# O_PATH permits search-only directories. Anchor each lookup to the directory
# just checked so missing entries and lookup failures have distinct outcomes.
flags = os.O_PATH | os.O_DIRECTORY
try:
    parent = os.open(profile_dir, flags)
    try:
        for name in ("profiles", "local-default"):
            child = os.open(name, flags | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        db = os.stat("profile-state.db", dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(db.st_mode):
            sys.exit("FAIL-CLOSED: expected a regular local-default profile database")
    except FileNotFoundError:
        print("false")
    else:
        print("true")
    finally:
        os.close(parent)
except OSError as exc:
    sys.exit(f"FAIL-CLOSED: unable to inspect Orca profile database (errno={exc.errno})")
PY
}

converge_orca_workspace_dir() {
  local db_path="$1"
  local lock_path="$2"
  local target_ws="$3"
  local unit_name="$4"
  local target_perm="${5:-}"
  local profile_dir="${6:-$(dirname "$lock_path")}"
  local overrides_out_file="${7:-}"
  local db_preexisted="${8:-}"

  local canonical_ws=""
  canonical_ws="$(resolve_and_validate_workspaces_root "$target_ws")" || exit 2

  if [[ $# -lt 8 ]]; then
    db_preexisted="$(classify_orca_profile_db_existence "$db_path" "$profile_dir")" || exit 2
  fi
  if [[ "$db_preexisted" != "true" && "$db_preexisted" != "false" ]]; then
    echo "FAIL-CLOSED: invalid profile-state.db existence classification '${db_preexisted}'" >&2
    exit 2
  fi

  if [[ "$db_preexisted" == "false" ]]; then
    if [[ -n "$overrides_out_file" ]]; then
      run_as_target python3 - "$overrides_out_file" <<'PY' || exit 2
import json
import os
import stat
import sys

out_path = sys.argv[1]
if not out_path or out_path != out_path.strip() or not os.path.isabs(out_path):
    print(
        "FAIL-CLOSED: override snapshot path must be an absolute path without whitespace",
        file=sys.stderr,
    )
    sys.exit(2)
snap_parent = os.path.dirname(out_path)
try:
    p_st = os.lstat(snap_parent)
except OSError:
    print("FAIL-CLOSED: private override snapshot directory does not exist", file=sys.stderr)
    sys.exit(2)
if not stat.S_ISDIR(p_st.st_mode) or p_st.st_uid != os.geteuid() or (p_st.st_mode & 0o077) != 0:
    print(
        "FAIL-CLOSED: override snapshot directory must be a target-user-owned 0700 private directory",
        file=sys.stderr,
    )
    sys.exit(2)
snap_payload = (
    json.dumps({"state": "first_init"}, separators=(",", ":"), sort_keys=True, allow_nan=False)
    + "\n"
).encode("utf-8")
snap_fd = -1
try:
    snap_fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    os.fchmod(snap_fd, 0o600)
    with os.fdopen(snap_fd, "wb") as snap_fh:
        snap_fd = -1
        snap_fh.write(snap_payload)
except OSError as exc:
    print(
        f"FAIL-CLOSED: unable to write private 0600 first-init snapshot ({type(exc).__name__})",
        file=sys.stderr,
    )
    sys.exit(2)
finally:
    if snap_fd >= 0:
        try:
            os.close(snap_fd)
        except OSError:
            pass
PY
    fi
    return 0
  fi

  # Read-only pre-check: strictly validate DB ancestry + v1.4.285 schema BEFORE accepting existing state.
  # When already converged, emits exact overrides from the SAME single BEGIN DEFERRED snapshot.
  local precheck_rc=0
  check_orca_profile_db_state "precheck" "$db_path" "$profile_dir" "$canonical_ws" "$target_perm" "$overrides_out_file" || precheck_rc=$?

  if [[ "$precheck_rc" -eq 0 ]]; then
    return 0
  elif [[ "$precheck_rc" -ne 10 ]]; then
    exit 2
  fi

  # Enforce ADR-0034 listener bind precondition before offline DB permission/workspace writes.
  enforce_adr0034_listener_bind_policy "offline"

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
  run_as_target python3 - "$db_path" "$lock_path" "$profile_dir" "$canonical_ws" "$unit_name" "$target_perm" "${ORCA_VERSION:-1.4.288}" "$overrides_out_file" <<'PY'
import datetime
import hashlib
import json
import math
import os
import re
import socket
import sqlite3
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

db_path, lock_path, profile_dir, target_ws, unit_name, target_perm, orca_ver = sys.argv[1:8]
overrides_out_file = sys.argv[8] if len(sys.argv) > 8 else ""
ALLOWED_MODES = {"ask", "auto", "full-access"}
EXPECTED_PROFILE_ID = "local-default"
MAX_SAFE_INT = (1 << 53) - 1
REGISTERED_AGENTS = frozenset({
    "aider", "amp", "ante", "antigravity", "aug", "autohand",
    "claude", "claude-agent-teams", "cline", "codebuddy", "codebuff",
    "codex", "command-code", "continue", "copilot", "crush", "cursor",
    "devin", "droid", "dsh", "freebuff", "goose", "grok", "hermes",
    "jcode", "kilo", "kimi", "kiro", "mimo-code", "mistral-vibe",
    "muse", "omp", "openclaude", "opencode", "opencode2",
    "pi", "prime-agent", "qoder", "qoder-cn", "qwen-code", "rovo",
    "trae", "zcode",
})
NON_AUTO_CONFIGURABLE_AGENTS = (
    "aider", "amp", "ante", "autohand", "cline", "command-code",
    "continue", "copilot", "crush", "grok", "hermes", "kilo",
    "kiro", "mimo-code", "mistral-vibe", "muse", "omp", "openclaude",
    "opencode", "opencode2", "qoder", "qoder-cn", "rovo", "trae",
    "zcode",
)

if target_perm and target_perm not in ALLOWED_MODES:
    print(
        "FAIL-CLOSED: refusing offline write; unsupported target permission mode (expected ask, auto, or full-access)",
        file=sys.stderr,
    )
    sys.exit(2)

real_profile = os.path.realpath(profile_dir)
expected_db = os.path.join(real_profile, "profiles", EXPECTED_PROFILE_ID, "profile-state.db")
real_db = os.path.realpath(db_path)
real_lock_parent = os.path.realpath(os.path.dirname(lock_path))
parent_dir = os.path.dirname(db_path)
grandparent_dir = os.path.dirname(parent_dir)

if (
    os.path.islink(db_path)
    or os.path.islink(parent_dir)
    or os.path.islink(grandparent_dir)
    or os.path.commonpath([real_profile, real_db]) != real_profile
    or real_db != expected_db
):
    print(
        f"FAIL-CLOSED: refusing offline write; DB does not resolve to canonical '{EXPECTED_PROFILE_ID}' path under '{real_profile}'",
        file=sys.stderr,
    )
    sys.exit(2)

if os.path.islink(lock_path) or os.path.commonpath([real_profile, real_lock_parent]) != real_profile:
    print(
        f"FAIL-CLOSED: refusing offline write; lock path '{lock_path}' escapes '{real_profile}'",
        file=sys.stderr,
    )
    sys.exit(2)

HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
REQUIRED_TABLES_V1: dict[str, dict[str, tuple[str, int, int]]] = {
    "profile_state_meta": {
        "key": ("TEXT", 1, 1),
        "value": ("TEXT", 1, 0),
    },
    "profile_state_documents": {
        "domain": ("TEXT", 1, 1),
        "payload": ("TEXT", 1, 0),
        "domain_version": ("INTEGER", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
        "content_hash": ("TEXT", 1, 0),
    },
}
REQUIRED_TABLES_V2_EXTRA: dict[str, dict[str, tuple[str, int, int]]] = {
    "profile_state_automation_runs_meta": {
        "domain": ("TEXT", 1, 1),
        "presence": ("TEXT", 1, 0),
        "domain_version": ("INTEGER", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
        "content_hash": ("TEXT", 1, 0),
    },
    "profile_state_automation_runs": {
        "run_id": ("TEXT", 1, 1),
        "ordinal": ("INTEGER", 1, 0),
        "payload": ("TEXT", 1, 0),
        "content_hash": ("TEXT", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
    },
}


def fail_closed(msg: str) -> None:
    print(f"FAIL-CLOSED: {msg}", file=sys.stderr)
    sys.exit(2)


def is_safe_int(val: object, minimum: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and minimum <= val <= MAX_SAFE_INT


def validate_overrides_map(raw_overrides: object, field_name: str) -> tuple[dict[str, str], str]:
    if not isinstance(raw_overrides, dict):
        return {}, f"settings.{field_name} is not a JSON object"
    if "openclaw" in raw_overrides:
        return {}, f"settings.{field_name} contains an excluded OpenClaw override"
    parsed: dict[str, str] = {}
    bad = 0
    for k, v in raw_overrides.items():
        if (
            not isinstance(k, str)
            or k not in REGISTERED_AGENTS
            or not isinstance(v, str)
            or v not in ALLOWED_MODES
        ):
            bad += 1
        else:
            parsed[k] = v
    if bad > 0:
        suffix = "y" if bad == 1 else "ies"
        return {}, f"settings.{field_name} has {bad} invalid override entr{suffix}"
    return parsed, ""


def validate_permission_settings(
    settings_doc: dict[str, object],
    *,
    require_present: bool,
) -> tuple[str, dict[str, str], str]:
    candidates: dict[str, str] = {}
    for key in ("agentPermissionDefault", "nativeChatPermissionMode"):
        if key in settings_doc:
            raw_val = settings_doc.get(key)
            if not isinstance(raw_val, str):
                return "", {}, f"settings.{key} has non-string type ({type(raw_val).__name__})"
            if raw_val not in ALLOWED_MODES:
                return "", {}, f"settings.{key} has unsupported permission value"
            candidates[key] = raw_val

    nested_overrides: dict[str, str] = {}
    has_nested_overrides = False
    if "agentPermission" in settings_doc:
        nested = settings_doc.get("agentPermission")
        if not isinstance(nested, dict):
            return "", {}, "settings.agentPermission is not a JSON object"
        if "default" not in nested:
            return "", {}, "settings.agentPermission is missing required 'default' key"
        raw_nested = nested.get("default")
        if not isinstance(raw_nested, str):
            return "", {}, f"settings.agentPermission.default has non-string type ({type(raw_nested).__name__})"
        if raw_nested not in ALLOWED_MODES:
            return "", {}, "settings.agentPermission.default has unsupported permission value"
        candidates["agentPermission.default"] = raw_nested
        if "overrides" in nested:
            has_nested_overrides = True
            nested_overrides, ovr_err = validate_overrides_map(
                nested.get("overrides"), "agentPermission.overrides"
            )
            if ovr_err:
                return "", {}, ovr_err

    typed_overrides: dict[str, str] = {}
    has_typed_overrides = False
    if "agentPermissionOverrides" in settings_doc:
        has_typed_overrides = True
        typed_overrides, ovr_err = validate_overrides_map(
            settings_doc.get("agentPermissionOverrides"), "agentPermissionOverrides"
        )
        if ovr_err:
            return "", {}, ovr_err

    merged_overrides: dict[str, str] = {}
    if has_nested_overrides:
        merged_overrides.update(nested_overrides)
    if has_typed_overrides:
        for agent_id, mode_val in typed_overrides.items():
            if agent_id in merged_overrides and merged_overrides[agent_id] != mode_val:
                return "", {}, "contradictory per-agent permission overrides across legacy and typed maps"
            merged_overrides[agent_id] = mode_val

    if not candidates:
        if require_present:
            return "", {}, "settings permission keys missing"
        return "", merged_overrides, ""

    unique_perms = set(candidates.values())
    if len(unique_perms) > 1:
        detail = ", ".join(
            f"{k}={v if v in ALLOWED_MODES else 'invalid'}"
            for k, v in sorted(candidates.items())
        )
        return "", {}, f"contradictory permission keys ({detail})"

    return next(iter(unique_perms)), merged_overrides, ""


def assert_unit_inactive(unit: str) -> None:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", unit],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        fail_closed(f"systemctl unavailable while verifying {unit}: {exc}")
    out = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
    if proc.returncode == 0 or out in {"active", "activating", "reloading", "deactivating"}:
        fail_closed(f"cannot update {db_path} while {unit} is active ({out or 'active'})")
    if proc.returncode not in (3, 4) or out not in {"", "inactive", "failed", "unknown", "not-found", "dead"}:
        fail_closed(f"unable to confirm {unit} inactive (rc={proc.returncode}, state={out!r})")


lock_fd = -1
lock_id: tuple[int, int] | None = None
try:
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        fail_closed(
            f"cannot update settings.workspaceDir in {db_path} while {lock_path} is held or {unit_name} is active; stop {unit_name} first and re-run"
        )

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

    def _strip_outer_parens(expr: str) -> str:
        s = expr.strip()
        while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
            depth = 0
            balanced = True
            in_quote: str | None = None
            for idx, ch in enumerate(s):
                if in_quote is not None:
                    if ch == in_quote:
                        in_quote = None
                    continue
                if ch in ("'", '"'):
                    in_quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx != len(s) - 1:
                        balanced = False
                        break
            if not balanced or depth != 0:
                break
            s = s[1:-1].strip()
        return s

    def is_null_default(col_default: object) -> bool:
        if col_default is None:
            return True
        stripped = _strip_outer_parens(str(col_default))
        if not stripped:
            return True
        return stripped.upper() == "NULL"

    TABLE_UPSERT_PROBES: dict[str, tuple[str, ...]] = {
        "profile_state_meta": (
            "INSERT INTO profile_state_meta (key, value) VALUES ('revision', '1') "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            "INSERT INTO profile_state_meta (key, value) VALUES ('revision', '2') "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        ),
        "profile_state_documents": (
            "INSERT INTO profile_state_documents "
            "(domain, payload, domain_version, revision, updated_at, content_hash) "
            "VALUES ('settings', '{}', 1, 1, 0, "
            "'0000000000000000000000000000000000000000000000000000000000000000') "
            "ON CONFLICT(domain) DO UPDATE SET "
            "payload = excluded.payload, domain_version = excluded.domain_version, "
            "revision = excluded.revision, updated_at = excluded.updated_at, "
            "content_hash = excluded.content_hash",
            "INSERT INTO profile_state_documents "
            "(domain, payload, domain_version, revision, updated_at, content_hash) "
            "VALUES ('settings', '{\"v\":2}', 1, 2, 1, "
            "'1111111111111111111111111111111111111111111111111111111111111111') "
            "ON CONFLICT(domain) DO UPDATE SET "
            "payload = excluded.payload, domain_version = excluded.domain_version, "
            "revision = excluded.revision, updated_at = excluded.updated_at, "
            "content_hash = excluded.content_hash",
            "UPDATE profile_state_documents SET payload = '{}', revision = 3, updated_at = 2, "
            "content_hash = '2222222222222222222222222222222222222222222222222222222222222222' "
            "WHERE domain = 'settings'",
        ),
        "profile_state_automation_runs_meta": (
            "INSERT INTO profile_state_automation_runs_meta "
            "(domain, presence, domain_version, revision, updated_at, content_hash) "
            "VALUES ('automationRuns', 'present', 1, 0, 0, "
            "'0000000000000000000000000000000000000000000000000000000000000000') "
            "ON CONFLICT(domain) DO UPDATE SET "
            "presence = excluded.presence, domain_version = excluded.domain_version, "
            "revision = excluded.revision, updated_at = excluded.updated_at, "
            "content_hash = excluded.content_hash",
            "INSERT INTO profile_state_automation_runs_meta "
            "(domain, presence, domain_version, revision, updated_at, content_hash) "
            "VALUES ('automationRuns', 'present', 1, 1, 1, "
            "'1111111111111111111111111111111111111111111111111111111111111111') "
            "ON CONFLICT(domain) DO UPDATE SET "
            "presence = excluded.presence, domain_version = excluded.domain_version, "
            "revision = excluded.revision, updated_at = excluded.updated_at, "
            "content_hash = excluded.content_hash",
        ),
        "profile_state_automation_runs": (
            "INSERT INTO profile_state_automation_runs "
            "(run_id, ordinal, payload, content_hash, revision, updated_at) "
            "VALUES ('probe-run', 0, '{}', "
            "'0000000000000000000000000000000000000000000000000000000000000000', 1, 0) "
            "ON CONFLICT(run_id) DO UPDATE SET "
            "ordinal = excluded.ordinal, payload = excluded.payload, "
            "content_hash = excluded.content_hash, revision = excluded.revision, "
            "updated_at = excluded.updated_at",
            "INSERT INTO profile_state_automation_runs "
            "(run_id, ordinal, payload, content_hash, revision, updated_at) "
            "VALUES ('probe-run', 1, '{}', "
            "'1111111111111111111111111111111111111111111111111111111111111111', 2, 1) "
            "ON CONFLICT(run_id) DO UPDATE SET "
            "ordinal = excluded.ordinal, payload = excluded.payload, "
            "content_hash = excluded.content_hash, revision = excluded.revision, "
            "updated_at = excluded.updated_at",
        ),
    }

    def verify_table_upsert_compatibility(con_obj: sqlite3.Connection, tbl_name: str) -> bool:
        probes = TABLE_UPSERT_PROBES.get(tbl_name)
        if not probes:
            return True
        ddl_row = con_obj.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (tbl_name,)
        ).fetchone()
        if not ddl_row or not isinstance(ddl_row[0], str) or not ddl_row[0].strip():
            return False
        probe_con = sqlite3.connect(":memory:")
        try:
            probe_con.execute(ddl_row[0])
            for stmt in probes:
                probe_con.execute(stmt)
            return True
        except sqlite3.Error:
            return False
        finally:
            probe_con.close()

    con = sqlite3.connect(real_db)
    try:
        con.execute("BEGIN IMMEDIATE")

        uv_row = con.execute("PRAGMA user_version").fetchone()
        user_version = uv_row[0] if uv_row else None
        if not isinstance(user_version, int) or isinstance(user_version, bool) or not (1 <= user_version <= 3):
            con.rollback()
            fail_closed(
                f"refusing offline write; unsupported Orca profile-state schema user_version in {real_db} (expected 1..3)"
            )

        tables = {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if isinstance(row[0], str)
        }
        required_tables = dict(REQUIRED_TABLES_V1)
        if user_version >= 2:
            required_tables.update(REQUIRED_TABLES_V2_EXTRA)

        for tbl, expected_cols in required_tables.items():
            if tbl not in tables:
                con.rollback()
                fail_closed(
                    f"refusing offline write; profile-state DB {real_db} missing required table '{tbl}'"
                )
            col_rows = con.execute(f"PRAGMA table_info({tbl})").fetchall()
            actual_cols: dict[str, tuple[str, int, int]] = {}
            for col in col_rows:
                if len(col) < 6 or not isinstance(col[1], str) or not isinstance(col[2], str):
                    con.rollback()
                    fail_closed(f"refusing offline write; malformed column metadata in table '{tbl}'")
                col_name = col[1]
                col_type = col[2].upper()
                col_notnull = int(col[3])
                col_default = col[4]
                col_pk = int(col[5])
                actual_cols[col_name] = (col_type, col_notnull, col_pk)
                if col_name not in expected_cols and col_notnull == 1 and is_null_default(col_default):
                    con.rollback()
                    fail_closed(
                        f"refusing offline write; table '{tbl}' has incompatible extra NOT NULL column without usable non-null default"
                    )
            for col_name, spec in expected_cols.items():
                if actual_cols.get(col_name) != spec:
                    con.rollback()
                    fail_closed(
                        f"refusing offline write; table '{tbl}' has incompatible required column '{col_name}'"
                    )
            if not verify_table_upsert_compatibility(con, tbl):
                con.rollback()
                fail_closed(
                    f"refusing offline write; table '{tbl}' failed isolated SQLite upsert compatibility probe"
                )

        pid_rows = con.execute(
            "SELECT value FROM profile_state_meta WHERE key='profile_id'"
        ).fetchall()
        if len(pid_rows) != 1 or not isinstance(pid_rows[0][0], str) or pid_rows[0][0] != EXPECTED_PROFILE_ID:
            con.rollback()
            fail_closed(
                f"refusing offline write; profile_id mismatch in {real_db} (expected '{EXPECTED_PROFILE_ID}')"
            )

        meta_rev = 0
        m_rows = con.execute(
            "SELECT value FROM profile_state_meta WHERE key='revision'"
        ).fetchall()
        if len(m_rows) > 1:
            con.rollback()
            fail_closed(f"refusing offline write; duplicate profile_state_meta revision in {real_db}")
        if len(m_rows) == 1:
            if not isinstance(m_rows[0][0], str) or not re.fullmatch(r"[0-9]+", m_rows[0][0]):
                con.rollback()
                fail_closed(f"refusing offline write; invalid profile_state_meta revision in {real_db}")
            meta_rev = int(m_rows[0][0])
            if not is_safe_int(meta_rev, 0):
                con.rollback()
                fail_closed(f"refusing offline write; profile_state_meta revision exceeds safe integer bound")

        rev_tables: list[tuple[str, int]] = [("profile_state_documents", 1)]
        if "profile_state_automation_runs_meta" in tables:
            rev_tables.append(("profile_state_automation_runs_meta", 0))
        if "profile_state_automation_runs" in tables:
            rev_tables.append(("profile_state_automation_runs", 1))
        if "profile_state_document_parts_meta" in tables:
            rev_tables.append(("profile_state_document_parts_meta", 1))
        for rev_tbl, min_rev in rev_tables:
            for (row_rev,) in con.execute(f"SELECT revision FROM {rev_tbl}").fetchall():
                if not is_safe_int(row_rev, min_rev) or int(row_rev) > meta_rev:
                    con.rollback()
                    fail_closed(
                        f"refusing offline write; table '{rev_tbl}' contains revision exceeding or invalid for profile revision ({meta_rev})"
                    )

        rows = con.execute(
            "SELECT payload, domain_version, revision, updated_at, content_hash "
            "FROM profile_state_documents WHERE domain='settings'"
        ).fetchall()
        if len(rows) == 0:
            con.rollback()
            fail_closed("settings document absent in profile_state_documents")
        if len(rows) > 1:
            con.rollback()
            fail_closed("duplicate settings documents in profile_state_documents")

        payload, domain_version, cur_rev, updated_at, content_hash = rows[0]
        if (
            not isinstance(payload, str)
            or not payload
            or not is_safe_int(domain_version, 1)
            or not is_safe_int(cur_rev, 1)
            or not is_safe_int(updated_at, 0)
            or not isinstance(content_hash, str)
            or not HEX64_RE.fullmatch(content_hash)
            or hashlib.sha256(payload.encode("utf-8")).hexdigest() != content_hash
        ):
            con.rollback()
            fail_closed(f"refusing offline write; settings row metadata or content_hash invalid in {real_db}")

        if cur_rev > meta_rev:
            con.rollback()
            fail_closed(
                f"refusing offline write; settings revision ({cur_rev}) exceeds profile revision ({meta_rev})"
            )

        def _reject_non_finite_const(_token: str) -> object:
            raise ValueError("non_finite_json_constant")

        def _parse_finite_int(token: str) -> int:
            if len(token.lstrip("-")) > 400:
                raise ValueError("non_finite_json_number")
            val = int(token)
            try:
                as_float = float(val)
            except OverflowError as exc:
                raise ValueError("non_finite_json_number") from exc
            if not math.isfinite(as_float):
                raise ValueError("non_finite_json_number")
            return val

        def _parse_finite_float(token: str) -> float:
            val = float(token)
            if not math.isfinite(val):
                raise ValueError("non_finite_json_number")
            return val

        def _assert_finite_json_tree(obj: object) -> None:
            stack: list[object] = [obj]
            while stack:
                cur_val = stack.pop()
                if isinstance(cur_val, bool):
                    continue
                if isinstance(cur_val, (int, float)):
                    try:
                        as_float = float(cur_val)
                    except OverflowError as exc:
                        raise ValueError("non_finite_json_number") from exc
                    if not math.isfinite(as_float):
                        raise ValueError("non_finite_json_number")
                elif isinstance(cur_val, dict):
                    stack.extend(cur_val.values())
                elif isinstance(cur_val, list):
                    stack.extend(cur_val)

        try:
            settings = json.loads(
                payload,
                parse_constant=_reject_non_finite_const,
                parse_int=_parse_finite_int,
                parse_float=_parse_finite_float,
            )
            _assert_finite_json_tree(settings)
        except (json.JSONDecodeError, ValueError, OverflowError):
            con.rollback()
            fail_closed("refusing offline write; settings payload JSON invalid or non-finite")
        if not isinstance(settings, dict):
            con.rollback()
            fail_closed("refusing offline write; settings payload is not a JSON object")

        prev_perm, merged_overrides, perm_err = validate_permission_settings(
            settings, require_present=bool(target_perm)
        )
        if perm_err:
            con.rollback()
            fail_closed(f"refusing offline write; {perm_err} in {real_db}")

        raw_old_ws = settings.get("workspaceDir")
        old_ws = (
            raw_old_ws.rstrip("/")
            if isinstance(raw_old_ws, str)
            and bool(raw_old_ws)
            and raw_old_ws == raw_old_ws.strip()
            and os.path.isabs(raw_old_ws)
            else ""
        )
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
        committed_overrides = dict(merged_overrides)
        if target_perm:
            next_overrides = dict(merged_overrides)
            if target_perm == "auto" and prev_perm and prev_perm != "auto":
                for non_auto_agent in NON_AUTO_CONFIGURABLE_AGENTS:
                    if non_auto_agent not in next_overrides:
                        next_overrides[non_auto_agent] = prev_perm
            committed_overrides = dict(next_overrides)
            settings["agentPermissionDefault"] = target_perm
            settings["nativeChatPermissionMode"] = target_perm
            settings["agentPermissionOverrides"] = next_overrides
            nested_perm = settings.get("agentPermission")
            if isinstance(nested_perm, dict) and "default" in nested_perm:
                nested_perm["default"] = target_perm
                if "overrides" in nested_perm or next_overrides:
                    nested_perm["overrides"] = dict(next_overrides)

        try:
            _assert_finite_json_tree(settings)
            new_payload = json.dumps(settings, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError, OverflowError):
            con.rollback()
            fail_closed("refusing offline write; serialized settings JSON contains non-finite values")
        new_hash = hashlib.sha256(new_payload.encode("utf-8")).hexdigest()

        new_rev = meta_rev + 1
        now_ms = int(time.time() * 1000)
        if not is_safe_int(new_rev, 1) or not is_safe_int(now_ms, 0):
            con.rollback()
            fail_closed("refusing offline write; next revision or timestamp exceeds safe integer bound")
        con.execute(
            "UPDATE profile_state_documents "
            "SET payload = ?, revision = ?, updated_at = ?, content_hash = ? "
            "WHERE domain = 'settings'",
            (new_payload, new_rev, now_ms, new_hash),
        )
        con.execute(
            "INSERT INTO profile_state_meta (key, value) VALUES ('revision', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(new_rev),),
        )
        con.commit()
        if overrides_out_file:
            if (
                overrides_out_file != overrides_out_file.strip()
                or not os.path.isabs(overrides_out_file)
            ):
                fail_closed("override snapshot path must be an absolute path without whitespace")
            snap_parent = os.path.dirname(overrides_out_file)
            try:
                p_st = os.lstat(snap_parent)
            except OSError:
                fail_closed("private override snapshot directory does not exist")
            if (
                not stat.S_ISDIR(p_st.st_mode)
                or p_st.st_uid != os.geteuid()
                or (p_st.st_mode & 0o077) != 0
            ):
                fail_closed(
                    "override snapshot directory must be a target-user-owned 0700 private directory"
                )
            snap_payload = (
                json.dumps(
                    {"state": "existing", "overrides": committed_overrides},
                    separators=(",", ":"),
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            snap_fd = -1
            try:
                snap_fd = os.open(
                    overrides_out_file,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                )
                os.fchmod(snap_fd, 0o600)
                with os.fdopen(snap_fd, "wb") as snap_fh:
                    snap_fd = -1
                    snap_fh.write(snap_payload)
            except OSError as exc:
                fail_closed(
                    f"unable to write private 0600 override snapshot ({type(exc).__name__})"
                )
            finally:
                if snap_fd >= 0:
                    try:
                        os.close(snap_fd)
                    except OSError:
                        pass
    except sqlite3.Error as exc:
        con.rollback()
        fail_closed(f"SQLite error while converging {real_db} ({type(exc).__name__})")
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

verify_offline_overrides_snapshot() {
  local snap_path="$1"
  local preexisted_flag="$2"
  run_as_target python3 - "$snap_path" "$preexisted_flag" <<'PY'
import json
import math
import os
import stat
import sys

snap_path, preexisted_raw = sys.argv[1:3]
ALLOWED_MODES = {"ask", "auto", "full-access"}
REGISTERED_AGENTS = frozenset({
    "aider", "amp", "ante", "antigravity", "aug", "autohand",
    "claude", "claude-agent-teams", "cline", "codebuddy", "codebuff",
    "codex", "command-code", "continue", "copilot", "crush", "cursor",
    "devin", "droid", "dsh", "freebuff", "goose", "grok", "hermes",
    "jcode", "kilo", "kimi", "kiro", "mimo-code", "mistral-vibe",
    "muse", "omp", "openclaude", "opencode", "opencode2",
    "pi", "prime-agent", "qoder", "qoder-cn", "qwen-code", "rovo",
    "trae", "zcode",
})


def fail_closed(msg: str) -> None:
    print(f"FAIL-CLOSED: {msg}", file=sys.stderr)
    sys.exit(2)


def _reject_non_finite_const(token: str) -> None:
    raise ValueError(f"non_finite_json_constant:{token}")


def _parse_finite_int(token: str) -> int:
    val = int(token)
    try:
        as_float = float(val)
    except OverflowError as exc:
        raise ValueError("non_finite_json_int") from exc
    if not math.isfinite(as_float):
        raise ValueError("non_finite_json_int")
    return val


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError("non_finite_json_number")
    return val


if preexisted_raw not in {"true", "false"}:
    fail_closed("missing or invalid pre-existing DB state flag for override snapshot")
if not snap_path or snap_path != snap_path.strip() or not os.path.isabs(snap_path):
    fail_closed("missing or non-absolute private override snapshot path")

snap_parent = os.path.dirname(snap_path)
try:
    p_st = os.lstat(snap_parent)
except OSError:
    fail_closed("private override snapshot directory is missing")
euid = os.geteuid()
if not stat.S_ISDIR(p_st.st_mode) or p_st.st_uid != euid or (p_st.st_mode & 0o077) != 0:
    fail_closed("override snapshot directory must be a target-user-owned 0700 private directory")

fd = -1
try:
    fd = os.open(snap_path, os.O_RDONLY | os.O_NOFOLLOW)
    f_st = os.fstat(fd)
    if (
        not stat.S_ISREG(f_st.st_mode)
        or f_st.st_uid != euid
        or (f_st.st_mode & 0o777) != 0o600
    ):
        fail_closed("override snapshot file must be a target-user-owned 0600 regular file")
    with os.fdopen(fd, "rb") as handle:
        fd = -1
        raw_bytes = handle.read(1024 * 1024)
except OSError as exc:
    fail_closed(f"missing or unreadable private 0600 override snapshot ({type(exc).__name__})")
finally:
    if fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass

try:
    doc = json.loads(
        raw_bytes.decode("utf-8"),
        parse_constant=_reject_non_finite_const,
        parse_int=_parse_finite_int,
        parse_float=_parse_finite_float,
    )
except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OverflowError):
    fail_closed("invalid JSON in private override snapshot")

if not isinstance(doc, dict):
    fail_closed("private override snapshot must be a JSON object")

state = doc.get("state")
if preexisted_raw == "true":
    if state != "existing" or set(doc.keys()) != {"state", "overrides"}:
        fail_closed("pre-existing profile-state.db requires an explicit 'existing' override snapshot")
    ovr = doc.get("overrides")
    if not isinstance(ovr, dict):
        fail_closed("pre-restart override snapshot 'overrides' is not a JSON object")
    if "openclaw" in ovr:
        fail_closed("pre-restart override snapshot contains an excluded OpenClaw override")
    for k, v in ovr.items():
        if not isinstance(k, str) or k not in REGISTERED_AGENTS:
            fail_closed("pre-restart override snapshot contains unsupported agent key")
        if not isinstance(v, str) or v not in ALLOWED_MODES:
            fail_closed("pre-restart override snapshot contains unsupported permission mode")
    sys.exit(0)

if state != "first_init" or set(doc.keys()) != {"state"}:
    fail_closed("first-init profile-state.db requires an explicit 'first_init' override snapshot")
sys.exit(0)
PY
}

cleanup_offline_overrides_snapshot() {
  local snap_dir="$1"
  if [[ "$snap_dir" != /* || "${snap_dir##*/}" != noesis-orca-overrides.* ]]; then
    echo "WARNING: invalid override snapshot directory, leaving it in place" >&2
    return 0
  fi
  # Pin the working directory before unlinking the known file. rmdir can only
  # remove the empty snapshot directory. Both operations need the target UID.
  run_as_target bash -s -- "$snap_dir" <<'SH'
set -eu
dir="$1"
if [[ -L "$dir" ]] || ! cd -P -- "$dir" ||
   [[ ! -O . || "$(stat -c %a .)" != 700 || -L overrides.json ]]; then
  echo "FAIL-CLOSED: unable to verify private override snapshot directory for cleanup" >&2
  exit 2
fi
if [[ -e overrides.json && ( ! -f overrides.json || ! -O overrides.json ) ]]; then
  echo "FAIL-CLOSED: unexpected override snapshot file, leaving it in place" >&2
  exit 2
fi
rm -f -- overrides.json
if ! rmdir -- "$dir"; then
  echo "WARNING: override snapshot directory left in place: $dir" >&2
fi
SH
}

resolve_orca_extracted_root() {
  local extract_dir="$1"
  local expected_ver="$2"
  local expected_bin="${ORCA_BIN:-${TARGET_HOME}/.local/opt/orca-server/bin/orca-ide}"
  local versioned_dir="${extract_dir}/orca-server-${expected_ver}-linux-x64"
  local unversioned_dir="${extract_dir}/orca-server-linux-x64"

  local had_nullglob=0
  if shopt -q nullglob; then
    had_nullglob=1
  fi
  shopt -s nullglob

  local -a glob_matches=()
  local candidate=""
  for candidate in "${extract_dir}"/orca-server-*-linux-x64; do
    if [[ -d "$candidate" && -f "${candidate}/bin/orca-ide" && -x "${candidate}/bin/orca-ide" ]]; then
      glob_matches+=("$candidate")
    fi
  done

  if [[ "$had_nullglob" -eq 0 ]]; then
    shopt -u nullglob
  fi

  if [[ "${#glob_matches[@]}" -gt 1 ]]; then
    echo "FAIL-CLOSED: ambiguous Orca tarball extraction roots (${#glob_matches[@]} matching orca-server-*-linux-x64 directories with executable bin/orca-ide)" >&2
    return 2
  fi

  if [[ -d "$versioned_dir" && -f "${versioned_dir}/bin/orca-ide" && -x "${versioned_dir}/bin/orca-ide" ]]; then
    if [[ -d "$unversioned_dir" && -f "${unversioned_dir}/bin/orca-ide" && -x "${unversioned_dir}/bin/orca-ide" ]]; then
      echo "FAIL-CLOSED: ambiguous Orca tarball extraction roots (both versioned and unversioned directories contain executable bin/orca-ide)" >&2
      return 2
    fi
    printf '%s' "$versioned_dir"
    return 0
  fi

  if [[ -d "$unversioned_dir" && -f "${unversioned_dir}/bin/orca-ide" && -x "${unversioned_dir}/bin/orca-ide" ]]; then
    if [[ "${#glob_matches[@]}" -gt 0 ]]; then
      echo "FAIL-CLOSED: ambiguous Orca tarball extraction roots (both unversioned and globbed directories contain executable bin/orca-ide)" >&2
      return 2
    fi
    printf '%s' "$unversioned_dir"
    return 0
  fi

  if [[ "${#glob_matches[@]}" -eq 1 ]]; then
    printf '%s' "${glob_matches[0]}"
    return 0
  fi

  echo "FAIL-CLOSED: expected Orca binary missing after extraction: ${expected_bin}" >&2
  return 1
}

is_orca_status_ready() {
  local raw_json="$1"
  python3 - "$raw_json" <<'PY'
import json
import sys

try:
    doc = json.loads(sys.argv[1])
except json.JSONDecodeError:
    sys.exit(1)

if not isinstance(doc, dict) or doc.get("ok") is not True:
    sys.exit(1)

result = doc.get("result")
if not isinstance(result, dict):
    sys.exit(1)

# Direct orcad-server.js status.get RPC shape: {runtimeId, graphStatus: "ready", ...}
rt_id = result.get("runtimeId")
if result.get("graphStatus") == "ready" and isinstance(rt_id, str) and bool(rt_id.strip()):
    sys.exit(0)

sys.exit(1)
PY
}

is_orca_project_setups_ready() {
  local raw_json="$1"
  python3 - "$raw_json" <<'PY'
import json
import sys

try:
    doc = json.loads(sys.argv[1])
except json.JSONDecodeError:
    sys.exit(1)

if not isinstance(doc, dict) or doc.get("ok") is not True:
    sys.exit(1)

res = doc.get("result")
if not isinstance(res, dict) or not isinstance(res.get("setups"), list):
    sys.exit(1)

sys.exit(0)
PY
}

# Execute a single Orca v1.4.285 Unix-socket RPC directly over a SO_PEERCRED-verified connection
# bound strictly to the single pinned sOg/knn/Mtr socket derived from the matched service's exact
# raw ORCA_USER_DATA_PATH argument (never closing and reopening an unverified CLI socket).
call_verified_orca_rpc() {
  local profile_dir="$1"
  local expected_main_pid="$2"
  local req_id="$3"
  local method="$4"
  local params_json="${5:-}"
  if [[ -z "$params_json" ]]; then
    params_json="{}"
  fi
  run_as_target python3 - "${profile_dir}/orca-runtime.json" "$profile_dir" "$expected_main_pid" "$req_id" "$method" "$params_json" <<'PY'
import hashlib
import json
import math
import os
import posixpath
import re
import socket
import stat
import struct
import sys
from pathlib import Path

rt_path = Path(sys.argv[1])
profile_dir = sys.argv[2]
expected_main_pid_raw = sys.argv[3] if len(sys.argv) > 3 else ""
req_id = sys.argv[4] if len(sys.argv) > 4 else ""
method = sys.argv[5] if len(sys.argv) > 5 else ""
params_raw = sys.argv[6] if len(sys.argv) > 6 else "{}"

MAX_SAFE_INT = (1 << 53) - 1
LINUX_SUN_PATH_MAX = 107

if not re.fullmatch(r"[1-9][0-9]*", expected_main_pid_raw) or not req_id or not method:
    sys.exit(1)
expected_main_pid = int(expected_main_pid_raw)

real_profile = os.path.realpath(profile_dir)
real_rt = os.path.realpath(rt_path)
if (
    not rt_path.exists()
    or rt_path.is_symlink()
    or os.path.commonpath([real_profile, real_rt]) != real_profile
    or real_rt == real_profile
    or not os.path.isfile(real_rt)
):
    sys.exit(1)


def _reject_non_finite_const(_token: str) -> object:
    raise ValueError("non_finite_json_constant")


def _parse_finite_int(token: str) -> int:
    if len(token.lstrip("-")) > 400:
        raise ValueError("non_finite_json_number")
    val = int(token)
    try:
        as_float = float(val)
    except OverflowError as exc:
        raise ValueError("non_finite_json_number") from exc
    if not math.isfinite(as_float):
        raise ValueError("non_finite_json_number")
    return val


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError("non_finite_json_number")
    return val


def _assert_finite_json_tree(obj: object) -> None:
    stack: list[object] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, bool):
            continue
        if isinstance(cur, (int, float)):
            try:
                as_float = float(cur)
            except OverflowError as exc:
                raise ValueError("non_finite_json_number") from exc
            if not math.isfinite(as_float):
                raise ValueError("non_finite_json_number")
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


def strict_json_loads(raw_text: str) -> object:
    parsed = json.loads(
        raw_text,
        parse_constant=_reject_non_finite_const,
        parse_int=_parse_finite_int,
        parse_float=_parse_finite_float,
    )
    _assert_finite_json_tree(parsed)
    return parsed


def is_safe_int(val: object, minimum: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and minimum <= val <= MAX_SAFE_INT


def derive_pinned_socket_path(raw_profile_arg: str, pid: int, runtime_id: str, uid: int) -> str:
    tag = re.sub(r"[^a-zA-Z0-9_-]", "", runtime_id)[:4] or "rt"
    sock_name = f"o-{pid}-{tag}.sock"
    direct = posixpath.normpath(posixpath.join(raw_profile_arg, sock_name))
    if len(direct.encode("utf-8")) <= LINUX_SUN_PATH_MAX:
        return direct
    digest12 = hashlib.sha256(raw_profile_arg.encode("utf-8")).hexdigest()[:12]
    return posixpath.join(f"/tmp/.orca-daemon-{uid}", digest12, sock_name)


def verify_private_dir(dir_path: str, uid: int) -> bool:
    try:
        st = os.lstat(dir_path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == uid and (st.st_mode & 0o77) == 0


def pid_belongs_to_service(peer_pid: int, service_main_pid: int) -> bool:
    if service_main_pid <= 0:
        return False
    cur = peer_pid
    for _ in range(16):
        if cur == service_main_pid:
            return True
        if cur <= 1:
            return False
        try:
            stat_txt = Path(f"/proc/{cur}/stat").read_text(encoding="utf-8")
        except OSError:
            return False
        rparen = stat_txt.rfind(")")
        if rparen == -1:
            return False
        rest = stat_txt[rparen + 2 :].split()
        if len(rest) < 2 or not re.fullmatch(r"[0-9]+", rest[1]):
            return False
        nxt = int(rest[1])
        if nxt == cur:
            return False
        cur = nxt
    return False


try:
    rt = strict_json_loads(Path(real_rt).read_text(encoding="utf-8"))
    params_obj = strict_json_loads(params_raw)
except (OSError, json.JSONDecodeError, ValueError, OverflowError):
    sys.exit(1)

if not isinstance(rt, dict) or not isinstance(params_obj, dict):
    sys.exit(1)

rt_pid = rt.get("pid")
rt_id = rt.get("runtimeId")
if not is_safe_int(rt_pid, 1) or not isinstance(rt_id, str) or not rt_id.strip():
    sys.exit(1)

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

if not sock_path:
    sys.exit(1)

euid = os.geteuid()
norm_sock = posixpath.normpath(sock_path)
expected_socket = derive_pinned_socket_path(profile_dir, int(rt_pid), rt_id, euid)
if norm_sock != expected_socket:
    sys.exit(1)

fallback_prefix = f"/tmp/.orca-daemon-{euid}/"
if norm_sock.startswith(fallback_prefix):
    sock_parent = posixpath.dirname(norm_sock)
    sock_root = posixpath.dirname(sock_parent)
    if not (verify_private_dir(sock_root, euid) and verify_private_dir(sock_parent, euid)):
        sys.exit(1)
else:
    if os.path.realpath(posixpath.dirname(norm_sock)) != real_profile:
        sys.exit(1)

try:
    sock_st = os.lstat(norm_sock)
except OSError:
    sys.exit(1)

if not stat.S_ISSOCK(sock_st.st_mode) or sock_st.st_uid != euid:
    sys.exit(1)

auth_token = rt.get("authToken") if isinstance(rt.get("authToken"), str) else None
body: dict[str, object] = {"id": req_id, "method": method, "params": params_obj}
if auth_token:
    body["authToken"] = auth_token

try:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(norm_sock)
        peer_cred = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        peer_pid, peer_uid, _peer_gid = struct.unpack("3i", peer_cred)
        if peer_uid != euid or peer_pid != int(rt_pid) or not pid_belongs_to_service(peer_pid, expected_main_pid):
            sys.exit(1)
        sock.sendall((json.dumps(body, allow_nan=False) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
except OSError:
    sys.exit(1)

if not buf:
    sys.exit(1)
try:
    resp = strict_json_loads(buf.decode("utf-8").splitlines()[0])
except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OverflowError):
    sys.exit(1)
if (
    not isinstance(resp, dict)
    or resp.get("id") != req_id
    or resp.get("ok") is not True
    or resp.get("error")
    or not isinstance(resp.get("result"), dict)
):
    sys.exit(1)
print(json.dumps(resp, separators=(",", ":"), allow_nan=False))
sys.exit(0)
PY
}

if [[ "$DRY_RUN" == "true" ]]; then
  cat <<EOF
[DRY-RUN] Noesis WSL2 Remote Host Plan (ADR-0034)
  target_user          = ${TARGET_USER}
  target_home          = ${TARGET_HOME}
  sshd_dropin          = ${SSH_DROPIN} (ListenAddress 127.0.0.1, Port ${SSH_PORT}, key-only; Tailscale TCP :${SSH_TAILSCALE_PORT} -> 127.0.0.1:${SSH_PORT})
  ssh_socket_dropin    = ${SSH_SOCKET_DROPIN} (ListenStream=127.0.0.1:${SSH_PORT})
  linger               = loginctl enable-linger ${TARGET_USER}
  ssh_dir              = ${SSH_DIR} (0700) / ${AUTH_KEYS} (0600)
  orca_version         = v${ORCA_VERSION} (${ORCA_ASSET})
  orca_sha256          = ${ORCA_SHA256}
  orca_install_dir     = ${ORCA_INSTALL_DIR} (ext4 on Disk-Z VHDX)
  orca_desktop_deb     = ${ORCA_DESKTOP_DEB} -> ${ORCA_DESKTOP_BIN} (+ xvfb)
  orca_desktop_sha256  = ${ORCA_DESKTOP_SHA256}
  orca_profile         = ${ORCA_SERVE_PROFILE} (ORCA_USER_DATA_PATH pinned via 05-orca-profile.conf)
  orca_serve           = --port ${ORCA_SERVE_PORT} --bind 127.0.0.1 --pairing-address ${TAILSCALE_HOST}:${ORCA_PAIRING_PORT} --refuse-public
  orca_loopback_dropin = 15-noesis-loopback-16768.conf (127.0.0.1:${ORCA_SERVE_PORT}; Tailscale TCP :${ORCA_PAIRING_PORT} -> 127.0.0.1:${ORCA_SERVE_PORT})
  cgroup_v2_limits     = ORCA_TERMINAL_MEMORY_MAX=${ORCA_TERMINAL_MEMORY_MAX_VALUE} ORCA_TERMINAL_MEMORY_SWAP_MAX=${ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE}
  browser_dropin       = 20-browser-provider.conf (Environment=DISPLAY=${ORCA_DISPLAY_VALUE})
  xerj_dropin          = 25-xerj-endpoint.conf + 50-tier0-wsl-endpoints.conf (XERJ_URL=${ORCA_XERJ_URL_VALUE}, TIER0_TAILSCALE_HOST=${TAILSCALE_HOST})
  workspaces_root      = ${WORKSPACES_ROOT} (native ext4 worktreeBasePath + settings.workspaceDir; legacy /mnt/z/workspaces drainable)
  orca_profile_db      = ${ORCA_PROFILE_DB} (exclusive O_CREAT|O_EXCL ${ORCA_LOCK_FILE} ownership across settings.workspaceDir & agentPermissionDefault convergence)
  agent_permission     = agentPermissionDefault=${ORCA_AGENT_PERMISSION_DEFAULT} (owner-approved WSL unattended-worker posture)
  canonical_path       = ${CANONICAL_PATH_PREFIX} (${ORCA_SYMLINK} ahead of /usr/bin/orca-ide)
  serve_path           = ${SANITIZED_SERVE_PATH} (sanitized absolute-only; zero relative, /tmp, or stub-bin segments)
  pairing              = ${ORCA_PAIR_CMD} --address ${TAILSCALE_HOST}:${ORCA_PAIRING_PORT} (orca-serve only; WSLg client retired)
  phone_relay          = ${ORCA_PAIR_CMD} --mobile --relay (loopback Cloud Relay; never omit --relay)
[DRY-RUN-OK]
EOF
  exit 0
fi

# Enforce ADR-0034 socket inventory & loopback-only listener policy before making host changes.
enforce_adr0034_listener_bind_policy "offline"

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

# 3. Write loopback-only hardened sshd + ssh.socket drop-ins (127.0.0.1:12222, key-only, POSIX SFTP).
echo "[STEP] Writing hardened loopback-only ${SSH_DROPIN} and ${SSH_SOCKET_DROPIN}..."
SSHD_TMP="$(mktemp)"
SSH_SOCKET_TMP="$(mktemp)"
ORCA_TMP_DIR=""
OFFLINE_OVERRIDES_DIR=""
cleanup_tmp() {
  rm -f "$SSHD_TMP"
  rm -f "$SSH_SOCKET_TMP"
  if [[ -n "$OFFLINE_OVERRIDES_DIR" ]]; then
    cleanup_offline_overrides_snapshot "$OFFLINE_OVERRIDES_DIR"
    OFFLINE_OVERRIDES_DIR=""
  fi
  if [[ -n "$ORCA_TMP_DIR" ]]; then
    rm -rf "$ORCA_TMP_DIR"
  fi
}
trap cleanup_tmp EXIT
cat >"$SSHD_TMP" <<EOF
# Managed by noesis scripts/remote/setup_noesis_wsl_remote_host.sh (ADR-0034, Item 701)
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
cat >"$SSH_SOCKET_TMP" <<EOF
# Managed by noesis scripts/remote/setup_noesis_wsl_remote_host.sh (ADR-0034, Item 701)
[Socket]
ListenStream=
ListenStream=127.0.0.1:${SSH_PORT}
EOF
run_root install -d -m 0755 /etc/ssh/sshd_config.d
run_root install -m 0644 "$SSHD_TMP" "$SSH_DROPIN"
run_root install -d -m 0755 /etc/systemd/system/ssh.socket.d
run_root install -m 0644 "$SSH_SOCKET_TMP" "$SSH_SOCKET_DROPIN"
run_root mkdir -p /run/sshd
run_root /usr/sbin/sshd -t
run_root systemctl daemon-reload
if run_root systemctl list-unit-files ssh.socket 2>/dev/null | grep 'ssh\.socket' >/dev/null; then
  run_root systemctl enable --now ssh.socket
  run_root systemctl restart ssh.socket
else
  run_root systemctl enable --now ssh
  run_root systemctl reload-or-restart ssh
fi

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

# 6. Verify/install SHA-256-pinned stablyai/orca v1.4.288 Linux server binary on ext4.
NEED_ORCA_INSTALL=true
if [[ -x "$ORCA_BIN" ]]; then
  INSTALLED_VER="$(env -u ORCA_ENVIRONMENT -u ORCA_PAIRING_CODE "$ORCA_BIN" --version 2>/dev/null || true)"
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
  EXTRACTED_ROOT="$(resolve_orca_extracted_root "${ORCA_TMP_DIR}" "${ORCA_VERSION}")" || exit $?
  rm -rf "${ORCA_INSTALL_DIR}.new"
  run_as_target mkdir -p "${ORCA_INSTALL_DIR}.new"
  cp -a "${EXTRACTED_ROOT}/." "${ORCA_INSTALL_DIR}.new/"
  rm -rf "${ORCA_INSTALL_DIR}"
  mv "${ORCA_INSTALL_DIR}.new" "${ORCA_INSTALL_DIR}"
fi

# 6b. Verify/install SHA-256-pinned orca-ide_1.4.288_amd64.deb Electron browser provider.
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

run_as_target env -u ORCA_ENVIRONMENT -u ORCA_PAIRING_CODE "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "PATH=${SANITIZED_SERVE_PATH}" "$ORCA_BIN" serve service install \
  --command "$ORCA_BIN" \
  --port "$ORCA_SERVE_PORT" \
  --bind 127.0.0.1 \
  --pairing-address "${TAILSCALE_HOST}:${ORCA_PAIRING_PORT}" \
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

# Converge global settings.workspaceDir & agentPermissionDefault offline under exclusive orcad.lock ownership,
# capturing exact committed (or already-converged snapshot) per-agent overrides atomically BEFORE releasing orcad.lock
# into a target-user-owned 0700 private directory (strictly 0600 file; never unlinking-before-creating in /tmp),
# using the same target-user DB lookup for offline convergence and both snapshot readers.
OFFLINE_DB_PREEXISTED="$(classify_orca_profile_db_existence "$ORCA_PROFILE_DB" "$ORCA_SERVE_PROFILE")" || exit 2
OFFLINE_OVERRIDES_DIR="$(run_as_target python3 -c 'import os, tempfile; os.umask(0o077); d = tempfile.mkdtemp(prefix="noesis-orca-overrides."); os.chmod(d, 0o700); print(d)')" || {
  echo "FAIL-CLOSED: unable to create private 0700 override snapshot directory for ${TARGET_USER}" >&2
  exit 2
}
if [[ -z "$OFFLINE_OVERRIDES_DIR" || "$OFFLINE_OVERRIDES_DIR" != /* || "$OFFLINE_OVERRIDES_DIR" == *$'\n'* || "$(basename "$OFFLINE_OVERRIDES_DIR")" != noesis-orca-overrides.* ]]; then
  OFFLINE_OVERRIDES_DIR=""
  echo "FAIL-CLOSED: invalid private override snapshot directory returned for ${TARGET_USER}" >&2
  exit 2
fi
OFFLINE_OVERRIDES_FILE="${OFFLINE_OVERRIDES_DIR}/overrides.json"
converge_orca_workspace_dir "$ORCA_PROFILE_DB" "$ORCA_LOCK_FILE" "$WORKSPACES_ROOT" "$ORCA_UNIT_NAME" "$ORCA_AGENT_PERMISSION_DEFAULT" "$ORCA_SERVE_PROFILE" "$OFFLINE_OVERRIDES_FILE" "$OFFLINE_DB_PREEXISTED"
verify_offline_overrides_snapshot "$OFFLINE_OVERRIDES_FILE" "$OFFLINE_DB_PREEXISTED" || exit 2

run_as_target systemctl --user daemon-reload
run_as_target systemctl --user enable "${ORCA_UNIT_NAME}"
run_as_target systemctl --user restart "${ORCA_UNIT_NAME}"

# Confirm the restarted unit is active, has a positive MainPID, and carries the exact pinned ORCA_USER_DATA_PATH assignment.
UNIT_SHOW_OUT="$(run_as_target systemctl --user show -p ActiveState -p MainPID -p Environment "${ORCA_UNIT_NAME}" 2>/dev/null)" || {
  echo "FAIL-CLOSED: unable to inspect effective environment of ${ORCA_UNIT_NAME} via systemctl --user show" >&2
  exit 2
}
ORCA_SERVE_MAIN_PID="$(printf '%s\n' "${UNIT_SHOW_OUT}" | python3 -c '
import re
import shlex
import sys

unit_name, expected_profile = sys.argv[1:3]
raw_show = sys.stdin.read()
active_state = ""
main_pid_raw = ""
env_tokens: list[str] = []

for line in raw_show.splitlines():
    if line.startswith("ActiveState="):
        active_state = line.split("=", 1)[1].strip()
    elif line.startswith("MainPID="):
        main_pid_raw = line.split("=", 1)[1].strip()
    elif line.startswith("Environment="):
        val = line.split("=", 1)[1]
        if val:
            try:
                env_tokens.extend(shlex.split(val, posix=True))
            except ValueError:
                print(
                    f"FAIL-CLOSED: {unit_name} effective Environment could not be parsed while verifying ORCA_USER_DATA_PATH",
                    file=sys.stderr,
                )
                sys.exit(2)

if active_state != "active":
    state_label = active_state or "unknown"
    print(
        f"FAIL-CLOSED: {unit_name} is not active after restart (ActiveState={state_label})",
        file=sys.stderr,
    )
    sys.exit(2)

effective_profile: str | None = None
for token in env_tokens:
    if "=" not in token:
        continue
    key, val = token.split("=", 1)
    if key == "ORCA_USER_DATA_PATH":
        effective_profile = val

if effective_profile != expected_profile:
    print(
        f"FAIL-CLOSED: {unit_name} effective Environment does not match expected key ORCA_USER_DATA_PATH={expected_profile}",
        file=sys.stderr,
    )
    sys.exit(2)

if not re.fullmatch(r"[1-9][0-9]*", main_pid_raw):
    print(
        f"FAIL-CLOSED: {unit_name} reported invalid or zero MainPID after restart",
        file=sys.stderr,
    )
    sys.exit(2)
print(main_pid_raw)
' "${ORCA_UNIT_NAME}" "${ORCA_SERVE_PROFILE}")" || exit 2

# Enforce ADR-0034 listener bind policy BEFORE sending ANY readiness or settings RPCs.
enforce_adr0034_listener_bind_policy "offline"

# 7b. Wait for active loopback listener + verified direct SO_PEERCRED Unix-socket readiness RPCs
#     (status.get + projectHostSetup.list sent on the SAME verified connection, never via unverified CLI sockets),
#     apply v1.4.285 transports RPC permission convergence, and fail closed unless DB + canonical readbacks match.
ORCA_READY=false
for ((i = 0; i < ORCA_READY_WAIT_SECS; i++)); do
  enforce_adr0034_listener_bind_policy "offline"
  if ( enforce_adr0034_listener_bind_policy "online" >/dev/null 2>&1 ); then
    READY_STATUS_OUT=""
    if READY_STATUS_OUT="$(call_verified_orca_rpc "$ORCA_SERVE_PROFILE" "$ORCA_SERVE_MAIN_PID" "setup-status-${i}" "status.get" "{}" 2>/dev/null)" \
      && is_orca_status_ready "$READY_STATUS_OUT"; then
      READY_SETUPS_OUT=""
      if READY_SETUPS_OUT="$(call_verified_orca_rpc "$ORCA_SERVE_PROFILE" "$ORCA_SERVE_MAIN_PID" "setup-setups-${i}" "projectHostSetup.list" "{}" 2>/dev/null)" \
        && is_orca_project_setups_ready "$READY_SETUPS_OUT"; then
        ORCA_READY=true
        break
      fi
    fi
  fi
  if (( i + 1 < ORCA_READY_WAIT_SECS )); then
    sleep 1
  fi
done
if [[ "$ORCA_READY" != "true" ]]; then
  echo "FAIL-CLOSED: orca-serve did not become ready over verified SO_PEERCRED Unix socket (status.get / projectHostSetup.list not ready)" >&2
  exit 2
fi

# Re-verify ADR-0034 online listener bind policy BEFORE inspecting or mutating live runtime permissions.
enforce_adr0034_listener_bind_policy "online"

# Validate materialized profile-state.db (exact v3 schema, matching absolute workspaceDir, revision ceiling,
# finite JSON, valid permission state) BEFORE deciding whether to send any live settings.mutateAgentLaunch RPC.
POST_START_PRECHECK_RC=0
check_orca_profile_db_state "online_precheck" "$ORCA_PROFILE_DB" "$ORCA_SERVE_PROFILE" "$WORKSPACES_ROOT" "$ORCA_AGENT_PERMISSION_DEFAULT" || POST_START_PRECHECK_RC=$?
if [[ "$POST_START_PRECHECK_RC" -ne 0 && "$POST_START_PRECHECK_RC" -ne 10 ]]; then
  exit 2
fi

# Require canonical orca-runtime.json whenever live readiness is reported (never skip online parity).
if [[ ! -f "${ORCA_SERVE_PROFILE}/orca-runtime.json" || -L "${ORCA_SERVE_PROFILE}/orca-runtime.json" ]]; then
  echo "FAIL-CLOSED: orca-serve reported ready but canonical ${ORCA_SERVE_PROFILE}/orca-runtime.json is missing or symlinked" >&2
  exit 2
fi

# Converge and verify owner-approved permissions across BOTH settings.get and settings.getAgentLaunch
# against the validated profile-state.db (profile-bound sOg/knn Unix socket + SO_PEERCRED MainPID check,
# strict typed agentPermission.{default,overrides}, exact ok===true + id, explicit & effective override parity,
# plus pre-restart converged override preservation via private 0700/0600 snapshot).
run_as_target python3 - "${ORCA_SERVE_PROFILE}/orca-runtime.json" "$ORCA_AGENT_PERMISSION_DEFAULT" "$ORCA_PROFILE_DB" "$ORCA_SERVE_PROFILE" "$ORCA_SERVE_MAIN_PID" "$OFFLINE_OVERRIDES_FILE" "$OFFLINE_DB_PREEXISTED" <<'PY'
import hashlib
import json
import math
import os
import posixpath
import re
import socket
import sqlite3
import stat
import struct
import sys
from pathlib import Path

rt_path = Path(sys.argv[1])
target_mode = sys.argv[2]
db_path = sys.argv[3]
profile_dir = sys.argv[4]
expected_main_pid_raw = sys.argv[5] if len(sys.argv) > 5 else "0"
offline_snapshot_file = sys.argv[6] if len(sys.argv) > 6 else ""
offline_db_preexisted_raw = sys.argv[7] if len(sys.argv) > 7 else ""

ALLOWED_MODES = {"ask", "auto", "full-access"}
EXPECTED_PROFILE_ID = "local-default"
MAX_SAFE_INT = (1 << 53) - 1
LINUX_SUN_PATH_MAX = 107
HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
KNOWN_RPC_ERROR_CODES = frozenset({
    "unauthorized",
    "forbidden",
    "invalid_argument",
    "invalid_request",
    "method_not_found",
    "unknown_method",
    "runtime_unavailable",
    "runtime_error",
    "internal_error",
    "timeout",
    "conflict",
})
REGISTERED_AGENTS = frozenset({
    "aider", "amp", "ante", "antigravity", "aug", "autohand",
    "claude", "claude-agent-teams", "cline", "codebuddy", "codebuff",
    "codex", "command-code", "continue", "copilot", "crush", "cursor",
    "devin", "droid", "dsh", "freebuff", "goose", "grok", "hermes",
    "jcode", "kilo", "kimi", "kiro", "mimo-code", "mistral-vibe",
    "muse", "omp", "openclaude", "opencode", "opencode2",
    "pi", "prime-agent", "qoder", "qoder-cn", "qwen-code", "rovo",
    "trae", "zcode",
})
NON_AUTO_CONFIGURABLE_AGENTS = (
    "aider", "amp", "ante", "autohand", "cline", "command-code",
    "continue", "copilot", "crush", "grok", "hermes", "kilo",
    "kiro", "mimo-code", "mistral-vibe", "muse", "omp", "openclaude",
    "opencode", "opencode2", "qoder", "qoder-cn", "rovo", "trae",
    "zcode",
)
REQUIRED_TABLES_V3: dict[str, dict[str, tuple[str, int, int]]] = {
    "profile_state_meta": {
        "key": ("TEXT", 1, 1),
        "value": ("TEXT", 1, 0),
    },
    "profile_state_documents": {
        "domain": ("TEXT", 1, 1),
        "payload": ("TEXT", 1, 0),
        "domain_version": ("INTEGER", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
        "content_hash": ("TEXT", 1, 0),
    },
    "profile_state_automation_runs_meta": {
        "domain": ("TEXT", 1, 1),
        "presence": ("TEXT", 1, 0),
        "domain_version": ("INTEGER", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
        "content_hash": ("TEXT", 1, 0),
    },
    "profile_state_automation_runs": {
        "run_id": ("TEXT", 1, 1),
        "ordinal": ("INTEGER", 1, 0),
        "payload": ("TEXT", 1, 0),
        "content_hash": ("TEXT", 1, 0),
        "revision": ("INTEGER", 1, 0),
        "updated_at": ("INTEGER", 1, 0),
    },
}

if target_mode not in ALLOWED_MODES:
    print(
        "FAIL-CLOSED: unsupported target permission mode (expected ask, auto, or full-access)",
        file=sys.stderr,
    )
    sys.exit(2)

if not re.fullmatch(r"[1-9][0-9]*", expected_main_pid_raw):
    print("FAIL-CLOSED: invalid or zero expected service MainPID argument", file=sys.stderr)
    sys.exit(2)
expected_main_pid = int(expected_main_pid_raw)

real_profile = os.path.realpath(profile_dir)
real_rt = os.path.realpath(rt_path)
if (
    rt_path.is_symlink()
    or os.path.commonpath([real_profile, real_rt]) != real_profile
    or real_rt == real_profile
    or not os.path.isfile(real_rt)
):
    print(
        f"FAIL-CLOSED: orca-runtime.json does not resolve inside canonical profile '{real_profile}'",
        file=sys.stderr,
    )
    sys.exit(2)


def _reject_non_finite_const(_token: str) -> object:
    raise ValueError("non_finite_json_constant")


def _parse_finite_int(token: str) -> int:
    if len(token.lstrip("-")) > 400:
        raise ValueError("non_finite_json_number")
    val = int(token)
    try:
        as_float = float(val)
    except OverflowError as exc:
        raise ValueError("non_finite_json_number") from exc
    if not math.isfinite(as_float):
        raise ValueError("non_finite_json_number")
    return val


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError("non_finite_json_number")
    return val


def _assert_finite_json_tree(obj: object) -> None:
    stack: list[object] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, bool):
            continue
        if isinstance(cur, (int, float)):
            try:
                as_float = float(cur)
            except OverflowError as exc:
                raise ValueError("non_finite_json_number") from exc
            if not math.isfinite(as_float):
                raise ValueError("non_finite_json_number")
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


def strict_json_loads(raw_text: str) -> object:
    parsed = json.loads(
        raw_text,
        parse_constant=_reject_non_finite_const,
        parse_int=_parse_finite_int,
        parse_float=_parse_finite_float,
    )
    _assert_finite_json_tree(parsed)
    return parsed


def is_safe_int(val: object, minimum: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and minimum <= val <= MAX_SAFE_INT


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        balanced = True
        in_quote: str | None = None
        for idx, ch in enumerate(s):
            if in_quote is not None:
                if ch == in_quote:
                    in_quote = None
                continue
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(s) - 1:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        s = s[1:-1].strip()
    return s


def is_null_default(col_default: object) -> bool:
    if col_default is None:
        return True
    stripped = _strip_outer_parens(str(col_default))
    if not stripped:
        return True
    return stripped.upper() == "NULL"


TABLE_UPSERT_PROBES: dict[str, tuple[str, ...]] = {
    "profile_state_meta": (
        "INSERT INTO profile_state_meta (key, value) VALUES ('revision', '1') "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        "INSERT INTO profile_state_meta (key, value) VALUES ('revision', '2') "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    ),
    "profile_state_documents": (
        "INSERT INTO profile_state_documents "
        "(domain, payload, domain_version, revision, updated_at, content_hash) "
        "VALUES ('settings', '{}', 1, 1, 0, "
        "'0000000000000000000000000000000000000000000000000000000000000000') "
        "ON CONFLICT(domain) DO UPDATE SET "
        "payload = excluded.payload, domain_version = excluded.domain_version, "
        "revision = excluded.revision, updated_at = excluded.updated_at, "
        "content_hash = excluded.content_hash",
        "INSERT INTO profile_state_documents "
        "(domain, payload, domain_version, revision, updated_at, content_hash) "
        "VALUES ('settings', '{\"v\":2}', 1, 2, 1, "
        "'1111111111111111111111111111111111111111111111111111111111111111') "
        "ON CONFLICT(domain) DO UPDATE SET "
        "payload = excluded.payload, domain_version = excluded.domain_version, "
        "revision = excluded.revision, updated_at = excluded.updated_at, "
        "content_hash = excluded.content_hash",
        "UPDATE profile_state_documents SET payload = '{}', revision = 3, updated_at = 2, "
        "content_hash = '2222222222222222222222222222222222222222222222222222222222222222' "
        "WHERE domain = 'settings'",
    ),
    "profile_state_automation_runs_meta": (
        "INSERT INTO profile_state_automation_runs_meta "
        "(domain, presence, domain_version, revision, updated_at, content_hash) "
        "VALUES ('automationRuns', 'present', 1, 0, 0, "
        "'0000000000000000000000000000000000000000000000000000000000000000') "
        "ON CONFLICT(domain) DO UPDATE SET "
        "presence = excluded.presence, domain_version = excluded.domain_version, "
        "revision = excluded.revision, updated_at = excluded.updated_at, "
        "content_hash = excluded.content_hash",
        "INSERT INTO profile_state_automation_runs_meta "
        "(domain, presence, domain_version, revision, updated_at, content_hash) "
        "VALUES ('automationRuns', 'present', 1, 1, 1, "
        "'1111111111111111111111111111111111111111111111111111111111111111') "
        "ON CONFLICT(domain) DO UPDATE SET "
        "presence = excluded.presence, domain_version = excluded.domain_version, "
        "revision = excluded.revision, updated_at = excluded.updated_at, "
        "content_hash = excluded.content_hash",
    ),
    "profile_state_automation_runs": (
        "INSERT INTO profile_state_automation_runs "
        "(run_id, ordinal, payload, content_hash, revision, updated_at) "
        "VALUES ('probe-run', 0, '{}', "
        "'0000000000000000000000000000000000000000000000000000000000000000', 1, 0) "
        "ON CONFLICT(run_id) DO UPDATE SET "
        "ordinal = excluded.ordinal, payload = excluded.payload, "
        "content_hash = excluded.content_hash, revision = excluded.revision, "
        "updated_at = excluded.updated_at",
        "INSERT INTO profile_state_automation_runs "
        "(run_id, ordinal, payload, content_hash, revision, updated_at) "
        "VALUES ('probe-run', 1, '{}', "
        "'1111111111111111111111111111111111111111111111111111111111111111', 2, 1) "
        "ON CONFLICT(run_id) DO UPDATE SET "
        "ordinal = excluded.ordinal, payload = excluded.payload, "
        "content_hash = excluded.content_hash, revision = excluded.revision, "
        "updated_at = excluded.updated_at",
    ),
}


def verify_table_upsert_compatibility(con: sqlite3.Connection, tbl: str) -> bool:
    probes = TABLE_UPSERT_PROBES.get(tbl)
    if not probes:
        return True
    ddl_row = con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
    ).fetchone()
    if not ddl_row or not isinstance(ddl_row[0], str) or not ddl_row[0].strip():
        return False
    probe_con = sqlite3.connect(":memory:")
    try:
        probe_con.execute(ddl_row[0])
        for stmt in probes:
            probe_con.execute(stmt)
        return True
    except sqlite3.Error:
        return False
    finally:
        probe_con.close()


try:
    rt = strict_json_loads(Path(real_rt).read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError, ValueError):
    print(f"FAIL-CLOSED: unreadable or invalid orca-runtime.json at {rt_path}", file=sys.stderr)
    sys.exit(2)

if not isinstance(rt, dict):
    print(f"FAIL-CLOSED: orca-runtime.json at {rt_path} is not a JSON object", file=sys.stderr)
    sys.exit(2)

rt_pid = rt.get("pid")
rt_id = rt.get("runtimeId")
if not is_safe_int(rt_pid, 1) or not isinstance(rt_id, str) or not rt_id.strip():
    print(
        f"FAIL-CLOSED: orca-runtime.json at {rt_path} missing valid pid or runtimeId",
        file=sys.stderr,
    )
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

if not sock_path:
    print(
        f"FAIL-CLOSED: orca-runtime.json at {rt_path} has no unix transport endpoint",
        file=sys.stderr,
    )
    sys.exit(2)


def derive_pinned_socket_path(raw_profile_arg: str, pid: int, runtime_id: str, uid: int) -> str:
    tag = re.sub(r"[^a-zA-Z0-9_-]", "", runtime_id)[:4] or "rt"
    sock_name = f"o-{pid}-{tag}.sock"
    direct = posixpath.normpath(posixpath.join(raw_profile_arg, sock_name))
    if len(direct.encode("utf-8")) <= LINUX_SUN_PATH_MAX:
        return direct
    digest12 = hashlib.sha256(raw_profile_arg.encode("utf-8")).hexdigest()[:12]
    return posixpath.join(f"/tmp/.orca-daemon-{uid}", digest12, sock_name)


def verify_private_dir(dir_path: str, uid: int) -> bool:
    try:
        st = os.lstat(dir_path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == uid and (st.st_mode & 0o77) == 0


euid = os.geteuid()
norm_sock = posixpath.normpath(sock_path)
expected_socket = derive_pinned_socket_path(profile_dir, int(rt_pid), rt_id, euid)
if norm_sock != expected_socket:
    print(
        "FAIL-CLOSED: orca-runtime.json unix endpoint does not match pinned profile-derived socket path",
        file=sys.stderr,
    )
    sys.exit(2)

fallback_prefix = f"/tmp/.orca-daemon-{euid}/"
if norm_sock.startswith(fallback_prefix):
    sock_parent = posixpath.dirname(norm_sock)
    sock_root = posixpath.dirname(sock_parent)
    if not (verify_private_dir(sock_root, euid) and verify_private_dir(sock_parent, euid)):
        print(
            "FAIL-CLOSED: fallback unix socket parent directory failed private ownership/mode check",
            file=sys.stderr,
        )
        sys.exit(2)
else:
    if os.path.realpath(posixpath.dirname(norm_sock)) != real_profile:
        print(
            "FAIL-CLOSED: unix socket parent directory does not match canonical profile directory",
            file=sys.stderr,
        )
        sys.exit(2)

try:
    sock_st = os.lstat(norm_sock)
except OSError:
    print(
        f"FAIL-CLOSED: pinned profile unix socket is missing or unreachable",
        file=sys.stderr,
    )
    sys.exit(2)

if not stat.S_ISSOCK(sock_st.st_mode) or sock_st.st_uid != euid:
    print(
        "FAIL-CLOSED: pinned profile unix endpoint is not a user-owned Unix domain socket",
        file=sys.stderr,
    )
    sys.exit(2)

auth_token = rt.get("authToken") if isinstance(rt.get("authToken"), str) else None


def pid_belongs_to_service(peer_pid: int, service_main_pid: int) -> bool:
    if service_main_pid <= 0:
        return False
    cur = peer_pid
    for _ in range(16):
        if cur == service_main_pid:
            return True
        if cur <= 1:
            return False
        try:
            stat_txt = Path(f"/proc/{cur}/stat").read_text(encoding="utf-8")
        except OSError:
            return False
        rparen = stat_txt.rfind(")")
        if rparen == -1:
            return False
        rest = stat_txt[rparen + 2 :].split()
        if len(rest) < 2 or not re.fullmatch(r"[0-9]+", rest[1]):
            return False
        nxt = int(rest[1])
        if nxt == cur:
            return False
        cur = nxt
    return False


def validate_overrides_map(raw_overrides: object, field_name: str, ctx_label: str) -> dict[str, str]:
    if not isinstance(raw_overrides, dict):
        raise RuntimeError(f"non-object {field_name} in {ctx_label}")
    if "openclaw" in raw_overrides:
        raise RuntimeError(f"excluded OpenClaw override in {ctx_label}")
    parsed: dict[str, str] = {}
    bad = 0
    for k, v in raw_overrides.items():
        if (
            not isinstance(k, str)
            or k not in REGISTERED_AGENTS
            or not isinstance(v, str)
            or v not in ALLOWED_MODES
        ):
            bad += 1
        else:
            parsed[k] = v
    if bad > 0:
        suffix = "y" if bad == 1 else "ies"
        raise RuntimeError(f"{field_name} in {ctx_label} has {bad} invalid override entr{suffix}")
    return parsed


def extract_perm_and_overrides(settings_obj: dict[str, object], ctx_label: str) -> tuple[str, dict[str, str]]:
    candidates: dict[str, str] = {}
    for key in ("agentPermissionDefault", "nativeChatPermissionMode"):
        if key in settings_obj:
            raw_val = settings_obj.get(key)
            if not isinstance(raw_val, str):
                raise RuntimeError(f"non-string {key} ({type(raw_val).__name__}) in {ctx_label}")
            if raw_val not in ALLOWED_MODES:
                raise RuntimeError(f"unsupported permission value for {key} in {ctx_label}")
            candidates[key] = raw_val

    nested_overrides: dict[str, str] = {}
    has_nested_overrides = False
    if "agentPermission" in settings_obj:
        nested = settings_obj.get("agentPermission")
        if not isinstance(nested, dict):
            raise RuntimeError(f"non-object agentPermission in {ctx_label}")
        if "default" not in nested:
            raise RuntimeError(f"agentPermission missing required 'default' key in {ctx_label}")
        raw_nested = nested.get("default")
        if not isinstance(raw_nested, str):
            raise RuntimeError(
                f"non-string agentPermission.default ({type(raw_nested).__name__}) in {ctx_label}"
            )
        if raw_nested not in ALLOWED_MODES:
            raise RuntimeError(
                f"unsupported permission value for agentPermission.default in {ctx_label}"
            )
        candidates["agentPermission.default"] = raw_nested
        if "overrides" in nested:
            has_nested_overrides = True
            nested_overrides = validate_overrides_map(
                nested.get("overrides"), "agentPermission.overrides", ctx_label
            )

    typed_overrides: dict[str, str] = {}
    has_typed_overrides = False
    if "agentPermissionOverrides" in settings_obj:
        has_typed_overrides = True
        typed_overrides = validate_overrides_map(
            settings_obj.get("agentPermissionOverrides"), "agentPermissionOverrides", ctx_label
        )

    merged_overrides: dict[str, str] = {}
    if has_nested_overrides:
        merged_overrides.update(nested_overrides)
    if has_typed_overrides:
        for agent_id, mode_val in typed_overrides.items():
            if agent_id in merged_overrides and merged_overrides[agent_id] != mode_val:
                raise RuntimeError(
                    f"contradictory per-agent permission overrides in {ctx_label}"
                )
            merged_overrides[agent_id] = mode_val

    if not candidates:
        raise RuntimeError(f"missing permission keys in {ctx_label}")

    unique_vals = set(candidates.values())
    if len(unique_vals) > 1:
        detail = ", ".join(
            f"{k}={v if v in ALLOWED_MODES else 'invalid'}"
            for k, v in sorted(candidates.items())
        )
        raise RuntimeError(f"contradictory permission keys in {ctx_label}: {detail}")

    return next(iter(unique_vals)), merged_overrides


def extract_typed_agent_launch_permissions(
    settings_obj: dict[str, object], ctx_label: str
) -> tuple[str, dict[str, str]]:
    nested = settings_obj.get("agentPermission")
    if not isinstance(nested, dict):
        raise RuntimeError(f"missing typed agentPermission object in {ctx_label}")
    if "default" not in nested:
        raise RuntimeError(f"agentPermission missing required 'default' key in {ctx_label}")
    if "overrides" not in nested:
        raise RuntimeError(f"agentPermission missing required 'overrides' object in {ctx_label}")
    raw_default = nested.get("default")
    if not isinstance(raw_default, str) or raw_default not in ALLOWED_MODES:
        raise RuntimeError(f"invalid agentPermission.default in {ctx_label}")
    launch_overrides = validate_overrides_map(
        nested.get("overrides"), "agentPermission.overrides", ctx_label
    )
    # Also enforce consistency if any alias permission fields are present on the response object.
    resolved_mode, merged_overrides = extract_perm_and_overrides(settings_obj, ctx_label)
    if resolved_mode != raw_default or merged_overrides != launch_overrides:
        raise RuntimeError(f"contradictory permission fields in {ctx_label}")
    return raw_default, launch_overrides


def effective_agent_map(default_mode: str, overrides: dict[str, str]) -> dict[str, str]:
    return {agent: overrides.get(agent, default_mode) for agent in REGISTERED_AGENTS}


def read_verified_db_permissions() -> tuple[str, dict[str, str]]:
    expected_db = os.path.join(real_profile, "profiles", EXPECTED_PROFILE_ID, "profile-state.db")
    real_db = os.path.realpath(db_path)
    parent_dir = os.path.dirname(db_path)
    grandparent_dir = os.path.dirname(parent_dir)
    if (
        not os.path.exists(db_path)
        or os.path.islink(db_path)
        or os.path.islink(parent_dir)
        or os.path.islink(grandparent_dir)
        or os.path.commonpath([real_profile, real_db]) != real_profile
        or real_db != expected_db
        or not os.path.isfile(real_db)
    ):
        raise RuntimeError("profile-state.db canonical path check failed")

    try:
        con = sqlite3.connect(
            f"{Path(real_db).as_uri()}?mode=ro", uri=True, isolation_level=None
        )
        try:
            con.execute("BEGIN DEFERRED")
            try:
                uv_row = con.execute("PRAGMA user_version").fetchone()
                user_version = uv_row[0] if uv_row else None
                if not isinstance(user_version, int) or isinstance(user_version, bool) or user_version != 3:
                    raise RuntimeError("unsupported online profile-state schema user_version (expected 3)")
                tables = {
                    row[0]
                    for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    if isinstance(row[0], str)
                }
                for tbl, expected_cols in REQUIRED_TABLES_V3.items():
                    if tbl not in tables:
                        raise RuntimeError(f"profile-state DB missing required table '{tbl}'")
                    col_rows = con.execute(f"PRAGMA table_info({tbl})").fetchall()
                    actual_cols: dict[str, tuple[str, int, int]] = {}
                    for col in col_rows:
                        if len(col) < 6 or not isinstance(col[1], str) or not isinstance(col[2], str):
                            raise RuntimeError(f"profile-state table '{tbl}' has malformed column metadata")
                        col_name = col[1]
                        actual_cols[col_name] = (col[2].upper(), int(col[3]), int(col[5]))
                        if col_name not in expected_cols and int(col[3]) == 1 and is_null_default(col[4]):
                            raise RuntimeError(
                                f"profile-state table '{tbl}' has incompatible extra NOT NULL column without usable non-null default"
                            )
                    for col_name, spec in expected_cols.items():
                        if actual_cols.get(col_name) != spec:
                            raise RuntimeError(
                                f"profile-state table '{tbl}' has incompatible required column '{col_name}'"
                            )
                    if not verify_table_upsert_compatibility(con, tbl):
                        raise RuntimeError(
                            f"profile-state table '{tbl}' failed isolated SQLite upsert compatibility probe"
                        )

                pid_rows = con.execute("SELECT value FROM profile_state_meta WHERE key='profile_id'").fetchall()
                if len(pid_rows) != 1 or pid_rows[0][0] != EXPECTED_PROFILE_ID:
                    raise RuntimeError("profile-state DB profile_id mismatch")

                meta_rev = 0
                rev_rows = con.execute("SELECT value FROM profile_state_meta WHERE key='revision'").fetchall()
                if len(rev_rows) > 1:
                    raise RuntimeError("profile-state DB duplicate revision metadata")
                if len(rev_rows) == 1:
                    if not isinstance(rev_rows[0][0], str) or not re.fullmatch(r"[0-9]+", rev_rows[0][0]):
                        raise RuntimeError("profile-state DB invalid revision metadata")
                    meta_rev = int(rev_rows[0][0])
                    if not is_safe_int(meta_rev, 0):
                        raise RuntimeError("profile-state DB revision exceeds safe integer bound")

                rev_tables: list[tuple[str, int]] = [
                    ("profile_state_documents", 1),
                    ("profile_state_automation_runs_meta", 0),
                    ("profile_state_automation_runs", 1),
                ]
                if "profile_state_document_parts_meta" in tables:
                    rev_tables.append(("profile_state_document_parts_meta", 1))
                for rev_tbl, min_rev in rev_tables:
                    for (row_rev,) in con.execute(f"SELECT revision FROM {rev_tbl}").fetchall():
                        if not is_safe_int(row_rev, min_rev) or int(row_rev) > meta_rev:
                            raise RuntimeError(
                                f"profile-state table '{rev_tbl}' revision exceeds or violates profile revision"
                            )

                rows = con.execute(
                    "SELECT payload, domain_version, revision, updated_at, content_hash "
                    "FROM profile_state_documents WHERE domain='settings'"
                ).fetchall()
                if len(rows) != 1:
                    raise RuntimeError("profile-state DB missing or duplicate settings document")
                payload, domain_version, doc_rev, updated_at, content_hash = rows[0]
                if (
                    not isinstance(payload, str)
                    or not payload
                    or not is_safe_int(domain_version, 1)
                    or not is_safe_int(doc_rev, 1)
                    or not is_safe_int(updated_at, 0)
                    or not isinstance(content_hash, str)
                    or not HEX64_RE.fullmatch(content_hash)
                    or hashlib.sha256(payload.encode("utf-8")).hexdigest() != content_hash
                    or doc_rev > meta_rev
                ):
                    raise RuntimeError("profile-state DB settings row integrity check failed")
            finally:
                if con.in_transaction:
                    con.execute("ROLLBACK")
        finally:
            con.close()
    except sqlite3.Error as exc:
        raise RuntimeError(f"profile-state DB read failed ({type(exc).__name__})") from exc

    try:
        doc = strict_json_loads(payload)
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError("profile-state DB settings JSON invalid or non-finite") from exc
    if not isinstance(doc, dict):
        raise RuntimeError("profile-state DB settings payload is not a JSON object")
    return extract_perm_and_overrides(doc, "profile-state.db")


def rpc(req_id: str, method: str, params: dict) -> dict:
    body: dict[str, object] = {"id": req_id, "method": method, "params": params}
    if auth_token:
        body["authToken"] = auth_token
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(norm_sock)
        peer_cred = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        peer_pid, peer_uid, _peer_gid = struct.unpack("3i", peer_cred)
        if peer_uid != euid or peer_pid != int(rt_pid) or not pid_belongs_to_service(peer_pid, expected_main_pid):
            raise RuntimeError("unix socket peer identity does not match ready orca-serve service")
        sock.sendall((json.dumps(body, allow_nan=False) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
    if not buf:
        raise RuntimeError(f"empty RPC response for {method}")
    try:
        resp = strict_json_loads(buf.decode("utf-8").splitlines()[0])
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"invalid JSON in RPC response for {method}") from exc
    if not isinstance(resp, dict):
        raise RuntimeError(f"non-object RPC response for {method}")
    if resp.get("id") != req_id:
        raise RuntimeError(f"mismatched RPC response id for {method}")
    if resp.get("ok") is not True or resp.get("error"):
        err = resp.get("error")
        raw_code = err.get("code") if isinstance(err, dict) else (err if isinstance(err, str) else None)
        safe_code = (
            raw_code
            if isinstance(raw_code, str) and raw_code in KNOWN_RPC_ERROR_CODES
            else "rpc_error"
        )
        raise RuntimeError(f"RPC {method} failed ({safe_code})")
    res = resp.get("result")
    if not isinstance(res, dict):
        raise RuntimeError(f"invalid RPC response envelope for {method}")
    return resp


def extract_rpc_settings_obj(resp: dict, method: str) -> dict[str, object]:
    res = resp.get("result")
    if not isinstance(res, dict):
        raise RuntimeError(f"invalid {method} RPC response envelope")
    if "settings" in res:
        settings_obj = res.get("settings")
        if not isinstance(settings_obj, dict):
            raise RuntimeError(f"invalid settings object in {method} RPC response")
        return settings_obj
    return res


def read_live_rpc_effective(tag: str) -> tuple[str, dict[str, str]]:
    get_resp = rpc(f"setup-get-{tag}", "settings.get", {})
    get_obj = extract_rpc_settings_obj(get_resp, "settings.get")
    get_mode, get_overrides = extract_perm_and_overrides(get_obj, "settings.get RPC response")

    launch_resp = rpc(f"setup-launch-{tag}", "settings.getAgentLaunch", {})
    launch_obj = extract_rpc_settings_obj(launch_resp, "settings.getAgentLaunch")
    launch_mode, launch_overrides = extract_typed_agent_launch_permissions(
        launch_obj, "settings.getAgentLaunch RPC response"
    )

    if get_mode != launch_mode:
        raise RuntimeError(
            f"settings.get ({get_mode}) disagrees with settings.getAgentLaunch ({launch_mode})"
        )
    get_has_overrides = "agentPermissionOverrides" in get_obj or (
        isinstance(get_obj.get("agentPermission"), dict)
        and "overrides" in get_obj["agentPermission"]
    )
    if get_has_overrides and (
        get_overrides != launch_overrides
        or effective_agent_map(get_mode, get_overrides)
        != effective_agent_map(launch_mode, launch_overrides)
    ):
        raise RuntimeError("settings.get and settings.getAgentLaunch per-agent overrides disagree")
    return launch_mode, dict(launch_overrides)


def load_private_overrides_snapshot(snap_path: str, preexisted_raw: str) -> dict[str, str] | None:
    if preexisted_raw not in {"true", "false"}:
        raise RuntimeError("missing or invalid pre-existing DB state flag for override snapshot")
    if not snap_path or snap_path != snap_path.strip() or not os.path.isabs(snap_path):
        raise RuntimeError("missing or non-absolute private override snapshot path")
    snap_parent = os.path.dirname(snap_path)
    try:
        p_st = os.lstat(snap_parent)
    except OSError as exc:
        raise RuntimeError("private override snapshot directory is missing") from exc
    if not stat.S_ISDIR(p_st.st_mode) or p_st.st_uid != euid or (p_st.st_mode & 0o077) != 0:
        raise RuntimeError(
            "override snapshot directory must be a target-user-owned 0700 private directory"
        )
    fd = -1
    try:
        fd = os.open(snap_path, os.O_RDONLY | os.O_NOFOLLOW)
        f_st = os.fstat(fd)
        if (
            not stat.S_ISREG(f_st.st_mode)
            or f_st.st_uid != euid
            or (f_st.st_mode & 0o777) != 0o600
        ):
            raise RuntimeError("override snapshot file must be a target-user-owned 0600 regular file")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw_bytes = handle.read(1024 * 1024)
    except OSError as exc:
        raise RuntimeError(
            f"missing or unreadable private 0600 override snapshot ({type(exc).__name__})"
        ) from exc
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    try:
        parsed_snap = strict_json_loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OverflowError) as exc:
        raise RuntimeError("invalid pre-restart override snapshot JSON") from exc
    if not isinstance(parsed_snap, dict):
        raise RuntimeError("pre-restart override snapshot must be a JSON object")
    snap_state = parsed_snap.get("state")
    if preexisted_raw == "true":
        if snap_state != "existing" or set(parsed_snap.keys()) != {"state", "overrides"}:
            raise RuntimeError(
                "pre-existing profile-state.db requires an explicit 'existing' override snapshot"
            )
        return validate_overrides_map(
            parsed_snap.get("overrides"), "agentPermissionOverrides", "pre-restart snapshot"
        )
    if snap_state != "first_init" or set(parsed_snap.keys()) != {"state"}:
        raise RuntimeError(
            "first-init profile-state.db requires an explicit 'first_init' override snapshot"
        )
    return None


try:
    offline_expected_overrides = load_private_overrides_snapshot(
        offline_snapshot_file, offline_db_preexisted_raw
    )
except RuntimeError as exc:
    print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
    sys.exit(2)

try:
    db_mode, db_overrides = read_verified_db_permissions()
    cur_mode, cur_overrides = read_live_rpc_effective("1")
    if (
        cur_mode != db_mode
        or cur_overrides != db_overrides
        or effective_agent_map(cur_mode, cur_overrides) != effective_agent_map(db_mode, db_overrides)
    ):
        raise RuntimeError(
            "initial live RPC explicit or effective per-agent permissions disagree with profile-state.db"
        )

    if offline_expected_overrides is not None and (
        db_overrides != offline_expected_overrides
        or cur_overrides != offline_expected_overrides
        or effective_agent_map(db_mode, db_overrides)
        != effective_agent_map(db_mode, offline_expected_overrides)
        or effective_agent_map(cur_mode, cur_overrides)
        != effective_agent_map(cur_mode, offline_expected_overrides)
    ):
        raise RuntimeError(
            "post-restart explicit or effective per-agent overrides diverged from pre-restart converged profile-state.db"
        )

    if cur_mode != target_mode:
        expected_overrides = dict(db_overrides)
        if target_mode == "auto" and db_mode != "auto":
            for non_auto_agent in NON_AUTO_CONFIGURABLE_AGENTS:
                if non_auto_agent not in expected_overrides:
                    expected_overrides[non_auto_agent] = db_mode

        mut_resp = rpc(
            "setup-mut-1",
            "settings.mutateAgentLaunch",
            {"type": "permission", "choice": target_mode},
        )
        mut_obj = extract_rpc_settings_obj(mut_resp, "settings.mutateAgentLaunch")
        mut_mode, mut_overrides = extract_typed_agent_launch_permissions(
            mut_obj, "settings.mutateAgentLaunch RPC response"
        )
        if (
            mut_mode != target_mode
            or mut_overrides != expected_overrides
            or effective_agent_map(mut_mode, mut_overrides)
            != effective_agent_map(target_mode, expected_overrides)
        ):
            raise RuntimeError(
                "settings.mutateAgentLaunch acknowledgement disagrees with expected explicit/effective permissions"
            )

        verified_mode, verified_overrides = read_live_rpc_effective("2")
        if (
            verified_mode != target_mode
            or verified_overrides != expected_overrides
            or effective_agent_map(verified_mode, verified_overrides)
            != effective_agent_map(target_mode, expected_overrides)
        ):
            verified_label = verified_mode if verified_mode in ALLOWED_MODES else "invalid"
            print(
                f"FAIL-CLOSED: agentPermissionDefault/nativeChatPermissionMode RPC readback mismatch: got '{verified_label}' (expected '{target_mode}')",
                file=sys.stderr,
            )
            sys.exit(2)

        post_db_mode, post_db_overrides = read_verified_db_permissions()
        if (
            post_db_mode != target_mode
            or post_db_overrides != expected_overrides
            or effective_agent_map(post_db_mode, post_db_overrides)
            != effective_agent_map(verified_mode, verified_overrides)
        ):
            raise RuntimeError(
                "post-mutation profile-state.db explicit or effective per-agent permissions disagree with live RPC"
            )
except OSError:
    print("FAIL-CLOSED: failed to reach Orca RPC transport", file=sys.stderr)
    sys.exit(2)
except RuntimeError as exc:
    print(f"FAIL-CLOSED: failed to converge agentPermissionDefault via Orca RPC: {exc}", file=sys.stderr)
    sys.exit(2)
PY

if [[ -n "$OFFLINE_OVERRIDES_DIR" ]]; then
  cleanup_offline_overrides_snapshot "$OFFLINE_OVERRIDES_DIR"
  OFFLINE_OVERRIDES_DIR=""
fi

# Unconditional readback verification of profile-state.db (v1.4.285 schema + content_hash + absolute workspaceDir + agentPermissionDefault + ancestry).
check_orca_profile_db_state "readback" "$ORCA_PROFILE_DB" "$ORCA_SERVE_PROFILE" "$WORKSPACES_ROOT" "$ORCA_AGENT_PERMISSION_DEFAULT" || exit 2

# Sync ONLY canonical Noesis project setup(s) for this local/target host and verify exact (hostId, setupId) readback
# strictly over the SO_PEERCRED-verified Unix-socket RPC peer (never an unverified CLI socket).
SETUPS_JSON="$(call_verified_orca_rpc "$ORCA_SERVE_PROFILE" "$ORCA_SERVE_MAIN_PID" "setup-project-discover-1" "projectHostSetup.list" "{}")" || {
  echo "FAIL-CLOSED: verified 'projectHostSetup.list' RPC failed during project discovery" >&2
  exit 2
}

HAS_CANONICAL_NOESIS_SETUP=0
python3 - "$SETUPS_JSON" "$NOESIS_REPO_ROOT" "$NOESIS_ORCA_HOST_ID" <<'PY' || HAS_CANONICAL_NOESIS_SETUP=$?
import json
import os
import sys

raw, canonical_repo, target_host = sys.argv[1:4]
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
    if target_host:
        return target_host in {host_id, exec_host_id, conn_id}
    if conn_id:
        return False
    if exec_host_id and exec_host_id != "local":
        return False
    if host_id and host_id != "local":
        return False
    return True


sys.exit(0 if any(is_canonical_noesis_setup(item) for item in setups) else 10)
PY

if [[ "$HAS_CANONICAL_NOESIS_SETUP" -eq 10 ]]; then
  if [[ ( -z "$NOESIS_ORCA_HOST_ID" || "$NOESIS_ORCA_HOST_ID" == "local" ) && -d "$NOESIS_REPO_ROOT" ]]; then
    REPO_ADD_PATH="$NOESIS_REPO_ROOT"
    if [[ "$REPO_ADD_PATH" != /* ]]; then
      REPO_ADD_PATH="$(cd "$NOESIS_REPO_ROOT" && pwd -P)"
    fi
    echo "[STEP] Registering canonical local Noesis repo '${REPO_ADD_PATH}' in Orca..."
    REPO_ADD_OUT="$(run_as_target env -u ORCA_ENVIRONMENT -u ORCA_PAIRING_CODE "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" repo add --environment local --path "$REPO_ADD_PATH" --kind git --json)" || {
      echo "FAIL-CLOSED: 'orca repo add --environment local --path ${REPO_ADD_PATH} --kind git --json' failed" >&2
      exit 2
    }
    python3 - "$REPO_ADD_OUT" "$REPO_ADD_PATH" <<'PY' || exit 2
import json
import sys

raw, repo_path = sys.argv[1:3]
if not raw.strip():
    print(f"FAIL-CLOSED: empty response from orca repo add for '{repo_path}'", file=sys.stderr)
    sys.exit(2)
try:
    doc = json.loads(raw)
except json.JSONDecodeError as exc:
    print(f"FAIL-CLOSED: invalid JSON from orca repo add for '{repo_path}': {exc}", file=sys.stderr)
    sys.exit(2)
if not isinstance(doc, dict) or doc.get("ok") is not True:
    print(f"FAIL-CLOSED: orca repo add for '{repo_path}' returned ok!=true", file=sys.stderr)
    sys.exit(2)
PY
    SETUPS_JSON="$(call_verified_orca_rpc "$ORCA_SERVE_PROFILE" "$ORCA_SERVE_MAIN_PID" "setup-project-discover-2" "projectHostSetup.list" "{}")" || {
      echo "FAIL-CLOSED: verified 'projectHostSetup.list' RPC failed after repo add" >&2
      exit 2
    }
  fi
elif [[ "$HAS_CANONICAL_NOESIS_SETUP" -ne 0 ]]; then
  exit 2
fi

SETUPS_PLAN="$(python3 - "$SETUPS_JSON" "$WORKSPACES_ROOT" "$NOESIS_REPO_ROOT" "$NOESIS_ORCA_HOST_ID" <<'PY'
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
    if target_host:
        return target_host in {host_id, exec_host_id, conn_id}
    if conn_id:
        return False
    if exec_host_id and exec_host_id != "local":
        return False
    if host_id and host_id != "local":
        return False
    return True


def resolve_setup_host(item: dict[str, object]) -> str:
    host_id = str(item.get("hostId") or "").strip()
    exec_host_id = str(item.get("executionHostId") or "").strip()
    conn_id = str(item.get("connectionId") or "").strip()
    if target_host:
        for candidate in (host_id, exec_host_id, conn_id):
            if candidate == target_host:
                return candidate
        return target_host
    return host_id or exec_host_id or "local"


matched = [item for item in setups if is_canonical_noesis_setup(item)]
if not matched:
    print(
        f"FAIL-CLOSED: no canonical local Noesis project setup found for repo '{real_repo}'",
        file=sys.stderr,
    )
    sys.exit(2)

seen_pairs: set[tuple[str, str]] = set()
for item in matched:
    sid = str(item.get("id") or "").strip()
    if not sid:
        print("FAIL-CLOSED: canonical Noesis project setup is missing an id", file=sys.stderr)
        sys.exit(2)
    matched_host = resolve_setup_host(item)
    if any(ch in sid or ch in matched_host for ch in ("\t", "\n", "\r")):
        print("FAIL-CLOSED: canonical Noesis project setup id/hostId contains control characters", file=sys.stderr)
        sys.exit(2)
    pair = (matched_host, sid)
    if pair in seen_pairs:
        print(
            f"FAIL-CLOSED: duplicate canonical Noesis setup pair (hostId={matched_host}, id={sid})",
            file=sys.stderr,
        )
        sys.exit(2)
    seen_pairs.add(pair)
    cur_ws = str(item.get("worktreeBasePath") or "").strip()
    needs_update = (not cur_ws) or (not os.path.isabs(cur_ws)) or (os.path.realpath(cur_ws) != expected_ws)
    print(f"{'UPDATE' if needs_update else 'KEEP'}\t{matched_host}\t{sid}")
PY
)" || exit 2

while IFS=$'\t' read -r action setup_host setup_id; do
  [[ "$action" != "UPDATE" || -z "$setup_id" || -z "$setup_host" ]] && continue
  UPDATE_OUT="$(run_as_target env -u ORCA_ENVIRONMENT -u ORCA_PAIRING_CODE "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" project setup-update \
    --environment local \
    --host "$setup_host" \
    --setup "$setup_id" \
    --worktree-base-path "${WORKSPACES_ROOT}" \
    --json)" || {
    rc=$?
    echo "FAIL-CLOSED: 'orca project setup-update --environment local --host ${setup_host} --setup ${setup_id}' failed with exit code ${rc}" >&2
    exit "$rc"
  }
  python3 - "$UPDATE_OUT" "$setup_host" "$setup_id" <<'PY'
import json
import sys

raw, shost, sid = sys.argv[1:4]
if not raw.strip():
    print(f"FAIL-CLOSED: empty response from orca project setup-update for {shost}/{sid}", file=sys.stderr)
    sys.exit(2)
try:
    doc = json.loads(raw)
except json.JSONDecodeError as exc:
    print(f"FAIL-CLOSED: invalid JSON from orca project setup-update for {shost}/{sid}: {exc}", file=sys.stderr)
    sys.exit(2)
if not isinstance(doc, dict) or doc.get("ok") is not True:
    print(f"FAIL-CLOSED: orca project setup-update for {shost}/{sid} returned ok!=true", file=sys.stderr)
    sys.exit(2)
res = doc.get("result")
if isinstance(res, dict) and isinstance(res.get("setup"), dict):
    ret_setup = res["setup"]
    ret_id = str(ret_setup.get("id") or "").strip()
    ret_host = str(ret_setup.get("hostId") or "").strip()
    if ret_id and ret_id != sid:
        print(
            f"FAIL-CLOSED: orca project setup-update returned mismatched setup id '{ret_id}' (expected '{sid}')",
            file=sys.stderr,
        )
        sys.exit(2)
    if ret_host and ret_host != shost:
        print(
            f"FAIL-CLOSED: orca project setup-update returned mismatched hostId '{ret_host}' (expected '{shost}')",
            file=sys.stderr,
        )
        sys.exit(2)
PY
done <<<"$SETUPS_PLAN"

# Mandatory readback of canonical Noesis project worktreeBasePath keyed by exact (hostId, setupId)
# strictly over the SO_PEERCRED-verified Unix-socket RPC peer.
SETUPS_AFTER_JSON="$(call_verified_orca_rpc "$ORCA_SERVE_PROFILE" "$ORCA_SERVE_MAIN_PID" "setup-project-readback-1" "projectHostSetup.list" "{}")" || {
  echo "FAIL-CLOSED: verified 'projectHostSetup.list' RPC failed during final readback" >&2
  exit 2
}
python3 - "$SETUPS_AFTER_JSON" "$WORKSPACES_ROOT" "$NOESIS_REPO_ROOT" "$NOESIS_ORCA_HOST_ID" "$SETUPS_PLAN" <<'PY'
import json
import os
import sys

raw, expected_ws, canonical_repo, target_host, plan_raw = sys.argv[1:6]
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
    if target_host:
        return target_host in {host_id, exec_host_id, conn_id}
    if conn_id:
        return False
    if exec_host_id and exec_host_id != "local":
        return False
    if host_id and host_id != "local":
        return False
    return True


def resolve_setup_host(item: dict[str, object]) -> str:
    host_id = str(item.get("hostId") or "").strip()
    exec_host_id = str(item.get("executionHostId") or "").strip()
    conn_id = str(item.get("connectionId") or "").strip()
    if target_host:
        for candidate in (host_id, exec_host_id, conn_id):
            if candidate == target_host:
                return candidate
        return target_host
    return host_id or exec_host_id or "local"


expected_pairs: list[tuple[str, str]] = []
for line in plan_raw.splitlines():
    parts = line.split("\t")
    if len(parts) == 3 and parts[1] and parts[2]:
        expected_pairs.append((parts[1], parts[2]))

if not expected_pairs:
    print("FAIL-CLOSED: expected canonical Noesis (hostId, setupId) plan is empty", file=sys.stderr)
    sys.exit(2)

matched = [item for item in setups if is_canonical_noesis_setup(item)]
if not matched:
    print(f"FAIL-CLOSED: canonical Noesis setup missing on readback for '{real_repo}'", file=sys.stderr)
    sys.exit(2)

readback_by_pair: dict[tuple[str, str], dict[str, object]] = {}
for item in matched:
    sid = str(item.get("id") or "").strip()
    shost = resolve_setup_host(item)
    pair = (shost, sid)
    if pair in readback_by_pair:
        print(
            f"FAIL-CLOSED: duplicate canonical Noesis setup pair on readback (hostId={shost}, id={sid})",
            file=sys.stderr,
        )
        sys.exit(2)
    readback_by_pair[pair] = item

for pair in expected_pairs:
    if pair not in readback_by_pair:
        print(
            f"FAIL-CLOSED: expected canonical Noesis setup (hostId={pair[0]}, id={pair[1]}) missing on readback",
            file=sys.stderr,
        )
        sys.exit(2)

for (shost, sid), item in readback_by_pair.items():
    cur_ws = str(item.get("worktreeBasePath") or "").strip()
    if not cur_ws or not os.path.isabs(cur_ws):
        print(
            f"FAIL-CLOSED: canonical Noesis setup (hostId={shost}, id={sid}) readback worktreeBasePath must be an absolute path: '{cur_ws or 'unset'}' (expected '{expected_ws}')",
            file=sys.stderr,
        )
        sys.exit(2)
    actual_ws = os.path.realpath(cur_ws)
    if actual_ws != expected_ws:
        print(
            f"FAIL-CLOSED: canonical Noesis setup (hostId={shost}, id={sid}) readback worktreeBasePath is '{actual_ws}' (expected '{expected_ws}')",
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
echo "Next Step (Mac/Win): ${ORCA_PAIR_CMD} --address ${TAILSCALE_HOST}:${ORCA_PAIRING_PORT}"
echo "Next Step (Phone)  : ${ORCA_PAIR_CMD} --mobile --relay"
echo "Note: Always pass --relay for Phone Cloud Relay; WSLg orca-wsl-gui (~/.config/orca-wsl-gui) is retired."
