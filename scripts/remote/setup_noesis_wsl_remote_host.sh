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
ORCA_DESKTOP_BIN="/opt/Orca/orca-ide"

SSH_PORT="2222"
ORCA_SERVE_PORT="6768"
ORCA_TERMINAL_MEMORY_MAX_VALUE="${ORCA_TERMINAL_MEMORY_MAX:-16G}"
ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE="${ORCA_TERMINAL_MEMORY_SWAP_MAX:-0}"
ORCA_DISPLAY_VALUE="${ORCA_DISPLAY:-:0}"
ORCA_AGENT_PERMISSION_DEFAULT="${NOESIS_ORCA_AGENT_PERMISSION_DEFAULT:-full-access}"
TAILSCALE_HOST="${TIER0_TAILSCALE_HOST:-noesis.tailnet.example}"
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
    case "$candidate" in
      /tmp|/tmp/*|/var/tmp|/var/tmp/*|*stub-bin*|*fake-bin*|*pytest*)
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

converge_orca_workspace_dir() {
  local db_path="$1"
  local lock_path="$2"
  local target_ws="$3"
  local unit_name="$4"

  if [[ ! -f "$db_path" ]]; then
    return 0
  fi

  local current_ws=""
  current_ws="$(run_as_target python3 - "$db_path" <<'PY'
import json
import sqlite3
import sys

db_path = sys.argv[1]
try:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT payload FROM profile_state_documents WHERE domain='settings'"
        ).fetchone()
        if row and row[0]:
            data = json.loads(row[0])
            print(str(data.get("workspaceDir") or "").rstrip("/"))
    finally:
        con.close()
except (sqlite3.Error, json.JSONDecodeError):
    sys.exit(3)
PY
  )" || {
    echo "FAIL-CLOSED: unable to read settings.workspaceDir from ${db_path}" >&2
    exit 2
  }

  local expected_ws="${target_ws%/}"
  if [[ "$current_ws" == "$expected_ws" ]]; then
    return 0
  fi

  if [[ -e "$lock_path" ]] || is_user_service_active "$unit_name"; then
    echo "FAIL-CLOSED: cannot update settings.workspaceDir in ${db_path} while ${lock_path} is held or ${unit_name} is active; stop ${unit_name} first and re-run" >&2
    exit 2
  fi

  run_as_target python3 - "$db_path" "$expected_ws" <<'PY'
import hashlib
import json
import sqlite3
import sys
import time

db_path, target_ws = sys.argv[1], sys.argv[2]
con = sqlite3.connect(db_path)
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
    full_schema = {"domain", "payload", "domain_version", "revision", "updated_at", "content_hash"}.issubset(cols)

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
    if old_ws and old_ws != target_ws:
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
  orca_profile_db      = ${ORCA_PROFILE_DB} (updates settings.workspaceDir only when ${ORCA_LOCK_FILE} is absent)
  agent_permission     = agentPermissionDefault=${ORCA_AGENT_PERMISSION_DEFAULT} (owner-approved WSL unattended-worker posture)
  canonical_path       = ${CANONICAL_PATH_PREFIX} (${ORCA_SYMLINK} ahead of /usr/bin/orca-ide)
  serve_path           = ${SANITIZED_SERVE_PATH} (sanitized; zero /tmp or stub-bin segments)
  pairing              = ${ORCA_PAIR_CMD} --address ${TAILSCALE_HOST}:${ORCA_SERVE_PORT} (orca-serve only; WSLg client retired)
  phone_relay          = ${ORCA_PAIR_CMD} --mobile --relay (loopback Cloud Relay; never omit --relay)
[DRY-RUN-OK]
EOF
  exit 0
fi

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
  if grep -Fq "$ORCA_VERSION" <<<"$INSTALLED_VER"; then
    NEED_ORCA_INSTALL=false
  fi
fi

if [[ "$NEED_ORCA_INSTALL" == "true" ]]; then
  if is_user_service_active "orca-serve.service" \
    || is_process_matching "${ORCA_INSTALL_DIR}/" \
    || is_process_matching "orcad/orcad-server\\.js" \
    || is_process_matching "orcad/daemon-entry\\.js"; then
    echo "FAIL-CLOSED: refusing to replace ${ORCA_INSTALL_DIR} while orca-serve.service or orca-server/orcad is running; mask & stop orca-serve.service ('systemctl --user mask --runtime orca-serve.service && systemctl --user stop orca-serve.service') and drain any lingering orca-daemon scopes first" >&2
    exit 2
  fi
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
  if is_user_service_active "orca-wsl-gui.service" || is_process_matching "${ORCA_DESKTOP_BIN}"; then
    echo "FAIL-CLOSED: refusing to install ${ORCA_DESKTOP_DEB} while orca-wsl-gui.service or ${ORCA_DESKTOP_BIN} is running; stop & mask orca-wsl-gui.service ('systemctl --user stop orca-wsl-gui.service && systemctl --user mask orca-wsl-gui.service') and stop orca-serve.service first (keeping /opt/Orca at v${ORCA_VERSION} for headless browser support)" >&2
    exit 2
  fi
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

# 7. Install user-systemd `orca-ide serve` with pinned ORCA_USER_DATA_PATH, sanitized PATH, cgroup v2 cap & headless browser DISPLAY.
echo "[STEP] Configuring user-systemd orca-ide serve on 127.0.0.1:${ORCA_SERVE_PORT}..."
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

DROPIN_DIR="${USER_SYSTEMD_DIR}/${ORCA_UNIT_NAME}.d"
run_as_target mkdir -p "$DROPIN_DIR"
cat <<EOF | run_as_target tee "${DROPIN_DIR}/05-orca-profile.conf" >/dev/null
[Service]
Environment=ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}
EOF

cat <<EOF | run_as_target tee "${DROPIN_DIR}/10-cgroup-memory.conf" >/dev/null
[Service]
Environment=ORCA_TERMINAL_MEMORY_MAX=${ORCA_TERMINAL_MEMORY_MAX_VALUE}
Environment=ORCA_TERMINAL_MEMORY_SWAP_MAX=${ORCA_TERMINAL_MEMORY_SWAP_MAX_VALUE}
EOF

cat <<EOF | run_as_target tee "${DROPIN_DIR}/20-browser-provider.conf" >/dev/null
[Service]
Environment=DISPLAY=${ORCA_DISPLAY_VALUE}
EOF

# Converge global settings.workspaceDir before starting orca-serve (never mutating a live DB while orcad.lock is held).
run_as_target mkdir -p "${WORKSPACES_ROOT}"
converge_orca_workspace_dir "$ORCA_PROFILE_DB" "$ORCA_LOCK_FILE" "$WORKSPACES_ROOT" "$ORCA_UNIT_NAME"

run_as_target systemctl --user daemon-reload
run_as_target systemctl --user enable --now "${ORCA_UNIT_NAME}"

# 7b. Verify global settings.workspaceDir, sync per-project worktreeBasePath, and converge agentPermissionDefault.
# Wait briefly for orca-serve readiness before applying live CLI / RPC convergence.
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if run_as_target env "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" status --json >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if [[ -f "$ORCA_PROFILE_DB" ]]; then
  ACTUAL_DB_WS="$(run_as_target python3 - "$ORCA_PROFILE_DB" <<'PY'
import json
import sqlite3
import sys

try:
    con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT payload FROM profile_state_documents WHERE domain='settings'"
        ).fetchone()
        if row and row[0]:
            data = json.loads(row[0])
            print(str(data.get("workspaceDir") or "").rstrip("/"))
    finally:
        con.close()
except (sqlite3.Error, json.JSONDecodeError):
    sys.exit(3)
PY
  )" || {
    echo "FAIL-CLOSED: unable to verify settings.workspaceDir in ${ORCA_PROFILE_DB}" >&2
    exit 2
  }
  if [[ "$ACTUAL_DB_WS" != "${WORKSPACES_ROOT%/}" ]]; then
    echo "FAIL-CLOSED: settings.workspaceDir in ${ORCA_PROFILE_DB} is '${ACTUAL_DB_WS:-unset}' (expected '${WORKSPACES_ROOT%/}'); stop ${ORCA_UNIT_NAME} and re-run setup_noesis_wsl_remote_host.sh so settings.workspaceDir can be updated without mutating a live DB" >&2
    exit 2
  fi
fi

SETUPS_JSON="$(run_as_target env "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" project setups --json 2>/dev/null || true)"
if [[ -n "$SETUPS_JSON" ]]; then
  while IFS= read -r setup_id; do
    [[ -z "$setup_id" ]] && continue
    run_as_target env "ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" "$ORCA_BIN" project setup-update \
      --setup "$setup_id" \
      --worktree-base-path "${WORKSPACES_ROOT}" \
      --json >/dev/null 2>&1 || true
  done < <(python3 - "$SETUPS_JSON" "$WORKSPACES_ROOT" <<'PY'
import json
import sys

raw, target_ws = sys.argv[1], sys.argv[2]
try:
    doc = json.loads(raw)
except json.JSONDecodeError:
    sys.exit(0)
for item in doc.get("result", {}).get("setups", []) or []:
    sid = str(item.get("id", "")).strip()
    if sid and item.get("worktreeBasePath") != target_ws:
        print(sid)
PY
)
fi

# Converge owner-approved agentPermissionDefault (full-access default for WSL unattended workers; ADR-0034).
run_as_target python3 - "${ORCA_SERVE_PROFILE}/orca-runtime.json" "$ORCA_AGENT_PERMISSION_DEFAULT" <<'PY' || true
import json
import socket
import sys
from pathlib import Path

rt_path = Path(sys.argv[1])
target_mode = sys.argv[2]
if not rt_path.is_file():
    sys.exit(0)
try:
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    sys.exit(0)
sock_path = rt.get("endpoint", {}).get("path") or rt.get("socketPath")
if not isinstance(sock_path, str) or not Path(sock_path).exists():
    sys.exit(0)


def rpc(method: str, params: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(sock_path)
        payload = json.dumps({"id": "setup-1", "method": method, "params": params}) + "\n"
        s.sendall(payload.encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode("utf-8").splitlines()[0]) if buf else {}


cur = rpc("settings.get", {})
res = cur.get("result") or {}
settings_obj = res.get("settings") if isinstance(res.get("settings"), dict) else res
cur_mode = settings_obj.get("nativeChatPermissionMode")
if cur_mode != target_mode:
    rpc("settings.mutateAgentLaunch", {"type": "permission", "choice": target_mode})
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
