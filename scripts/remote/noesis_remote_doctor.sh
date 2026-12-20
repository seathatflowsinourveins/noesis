#!/usr/bin/env bash
set -euo pipefail

# Read-only verification doctor for Noesis WSL2 dual-machine remote & Orca readiness (ADR-0034, Item 701).
# Checks (11/11):
#   1. WSL2 sshd/ssh.socket bound strictly to 127.0.0.1:12222 / [::1]:12222 (zero non-loopback listeners; Tailscale TCP :2222 -> 127.0.0.1:12222)
#   2. systemd user lingering (Linger=yes)
#   3. headless Linux orca-ide serve bound strictly to 127.0.0.1:16768 / [::1]:16768 (refusing /usr/bin/orca; Tailscale TCP :6768 -> 127.0.0.1:16768)
#   4. tmux availability
#   5. non-interactive login-shell toolchain PATH (uv, mise, just, git, fnox, tmux, claude, codex, opencode, omp, pi, agy)
#   6. 15/15 baseline loopback portals HTTP 200/302
#   7. 0 live broker ports (4001/7496/8798/8796) and 0 CDP port (9223)
#   8. 0 wildcard 0.0.0.0 / [::] TCP listeners
#   9. Orca headless browser readiness (browser.headless.v1, degradations null/empty, /opt/Orca/orca-ide, 20-browser-provider.conf)
#  10. Orca native Linux ext4 worktreeBasePath + workspaceDir ($HOME/workspaces, canonical Noesis repo/host match, read-only profile-state.db?mode=ro; legacy /mnt/z/workspaces drainable)
#  11. Orca agent permission posture (accepts owner-approved full-access/auto/ask; fails closed on missing/invalid config, failed socket inventory, or any non-loopback/wildcard bind) + canonical login-shell PATH order (mise/shims -> .local/bin -> .local/npm-global/bin)
#
# Strictly read-only: mutates nothing, prints zero secrets or private keys.

JSON_OUT=false

usage() {
  cat <<'EOF'
Usage: scripts/remote/noesis_remote_doctor.sh [--json]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json)
      JSON_OUT=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TARGET_USER="${NOESIS_REMOTE_USER:-${USER:-$(id -un)}}"
NOESIS_REPO_ROOT="${NOESIS_REPO_ROOT:-$HOME/noesis}"
NOESIS_ORCA_HOST_ID="${NOESIS_ORCA_HOST_ID:-}"
WSL_SSH_PORT="${NOESIS_WSL_SSH_PORT:-12222}"
WSL_ORCA_PORT="${NOESIS_WSL_ORCA_PORT:-16768}"
FORBIDDEN_LIVE_PORTS=(4001 7496 8798 8796 9223)
REQUIRED_TOOLS=(uv mise just git fnox tmux claude codex opencode omp pi agy)
PORTAL_SPECS=(
  "xerj|http://127.0.0.1:19200/"
  "zensical|http://127.0.0.1:18010/"
  "mlflow|http://127.0.0.1:15000/"
  "dagster|http://127.0.0.1:13000/"
  "optuna-dashboard|http://127.0.0.1:18080/"
  "inspect-view|http://127.0.0.1:17575/"
  "prometheus|http://127.0.0.1:19090/"
  "grafana|http://127.0.0.1:13001/"
  "otel-telemetry|http://127.0.0.1:9464/metrics"
  "tearsheets|http://127.0.0.1:18793/"
  "finos-workspace|http://127.0.0.1:11420/"
  "finos-api|http://127.0.0.1:8000/health"
  "openbb-backend|http://127.0.0.1:16900/"
  "duckdb-ui|http://127.0.0.1:4213/"
  "otel-health|http://127.0.0.1:13133/"
)

CHECKS_PASSED=0
CHECKS_TOTAL=0
FAILURES=()
RESULTS_LINES=()

record_check() {
  local name="$1"
  local ok="$2"
  local detail="$3"
  CHECKS_TOTAL=$((CHECKS_TOTAL + 1))
  if [[ "$ok" == "true" ]]; then
    CHECKS_PASSED=$((CHECKS_PASSED + 1))
  else
    FAILURES+=("${name}: ${detail}")
  fi
  RESULTS_LINES+=("${name}|${ok}|${detail}")
  if [[ "$JSON_OUT" != "true" ]]; then
    if [[ "$ok" == "true" ]]; then
      printf '[OK]   %s: %s\n' "$name" "$detail"
    else
      printf '[FAIL] %s: %s\n' "$name" "$detail"
    fi
  fi
}

# Capture TCP listening socket inventory explicitly; fail closed if ss is missing or fails.
SS_OK=false
SS_TCP=""
if command -v ss >/dev/null 2>&1; then
  if SS_TCP="$(ss -lntH 2>/dev/null)"; then
    SS_OK=true
  fi
fi

inspect_port_loopback() {
  local port="$1"
  python3 - "$SS_OK" "$SS_TCP" "$port" <<'PY'
import sys

ss_ok = sys.argv[1] == "true"
ss_out = sys.argv[2]
target_port = sys.argv[3]

if not ss_ok:
    print("false|false|ss_unavailable")
    sys.exit(0)

loopback_hits = []
nonloop_hits = []
for raw_line in ss_out.splitlines():
    parts = raw_line.split()
    if len(parts) < 4:
        continue
    local_addr = parts[3]
    if ":" not in local_addr:
        continue
    host, port = local_addr.rsplit(":", 1)
    if port != target_port:
        continue
    norm_host = host.strip()
    if norm_host.startswith("[") and norm_host.endswith("]"):
        norm_host = norm_host[1:-1]
    base_host = norm_host.split("%", 1)[0]
    if base_host in {"127.0.0.1", "::1"}:
        loopback_hits.append(local_addr)
    else:
        nonloop_hits.append(local_addr)

has_loop = len(loopback_hits) > 0
has_nonloop = len(nonloop_hits) > 0
detail = ",".join(nonloop_hits) if nonloop_hits else (",".join(loopback_hits) if loopback_hits else "none")
print(f"{'true' if has_loop else 'false'}|{'true' if has_nonloop else 'false'}|{detail}")
PY
}

# 1. WSL2 sshd/ssh.socket listening strictly on 127.0.0.1:12222 / [::1]:12222 (zero non-loopback listeners)
SSHD_PROBE="$(inspect_port_loopback "$WSL_SSH_PORT")"
IFS='|' read -r SSHD_LOOPBACK SSHD_NONLOOP SSHD_DETAIL <<<"$SSHD_PROBE"
if [[ "$SS_OK" == "true" && "$SSHD_LOOPBACK" == "true" && "$SSHD_NONLOOP" == "false" ]]; then
  record_check "wsl_sshd_loopback_12222" "true" "listening=${SSHD_DETAIL} non_loopback=false"
else
  record_check "wsl_sshd_loopback_12222" "false" "ss_ok=${SS_OK} loopback=${SSHD_LOOPBACK} non_loopback=${SSHD_NONLOOP} detail=${SSHD_DETAIL}"
fi

# 2. systemd user lingering (Linger=yes)
LINGER_VAL="$(loginctl show-user "$TARGET_USER" -p Linger --value 2>/dev/null || echo "unknown")"
if [[ "$LINGER_VAL" == "yes" ]]; then
  record_check "systemd_linger" "true" "user=${TARGET_USER} Linger=yes"
else
  record_check "systemd_linger" "false" "user=${TARGET_USER} Linger=${LINGER_VAL}"
fi

# 3. orca-ide serve listening strictly on 127.0.0.1:16768 / [::1]:16768 (zero non-loopback listeners)
ORCA_BIN_PATH=""
if [[ -x "${HOME}/.local/opt/orca-server/bin/orca-ide" ]]; then
  ORCA_BIN_PATH="${HOME}/.local/opt/orca-server/bin/orca-ide"
elif [[ -x "${HOME}/.local/bin/orca-ide" ]]; then
  ORCA_BIN_PATH="${HOME}/.local/bin/orca-ide"
elif command -v orca-ide >/dev/null 2>&1; then
  ORCA_BIN_PATH="$(command -v orca-ide)"
fi
ORCA_GNOME_CONFLICT=false
if [[ -n "$ORCA_BIN_PATH" && "$(readlink -f "$ORCA_BIN_PATH" 2>/dev/null || true)" == "/usr/bin/orca" ]]; then
  ORCA_GNOME_CONFLICT=true
fi
ORCA_PROBE="$(inspect_port_loopback "$WSL_ORCA_PORT")"
IFS='|' read -r ORCA_LOOPBACK ORCA_NONLOOP ORCA_PORT_DETAIL <<<"$ORCA_PROBE"
if [[ "$SS_OK" == "true" && "$ORCA_LOOPBACK" == "true" && "$ORCA_NONLOOP" == "false" && "$ORCA_GNOME_CONFLICT" == "false" ]]; then
  record_check "orca_serve_loopback_16768" "true" "listening=${ORCA_PORT_DETAIL} non_loopback=false binary=${ORCA_BIN_PATH:-detected}"
else
  record_check "orca_serve_loopback_16768" "false" "ss_ok=${SS_OK} loopback=${ORCA_LOOPBACK} non_loopback=${ORCA_NONLOOP} detail=${ORCA_PORT_DETAIL} binary=${ORCA_BIN_PATH:-missing}"
fi

# 4. tmux availability
if command -v tmux >/dev/null 2>&1; then
  TMUX_VER="$(tmux -V 2>/dev/null || echo "tmux")"
  record_check "tmux_installed" "true" "${TMUX_VER}"
else
  record_check "tmux_installed" "false" "tmux not found on PATH"
fi

# 5. Non-interactive login-shell toolchain PATH
MISSING_TOOLS=()
for tool in "${REQUIRED_TOOLS[@]}"; do
  if ! bash -lc "command -v '${tool}' >/dev/null 2>&1"; then
    MISSING_TOOLS+=("$tool")
  fi
done
if [[ "${#MISSING_TOOLS[@]}" -eq 0 ]]; then
  record_check "login_shell_toolchain" "true" "found=${#REQUIRED_TOOLS[@]}/${#REQUIRED_TOOLS[@]}"
else
  record_check "login_shell_toolchain" "false" "missing=${MISSING_TOOLS[*]}"
fi

# 6. 15/15 baseline loopback portals (reachability + strict ADR-0034 loopback-only bind across all managed portals)
PORTAL_NONLOOP_RES="$(python3 - "$SS_OK" "$SS_TCP" <<'PY'
import sys

ss_ok = sys.argv[1] == "true"
ss_out = sys.argv[2]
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
if not ss_ok:
    print("false|ss_unavailable")
    sys.exit(0)

nonloop_hits: list[str] = []
for raw_line in ss_out.splitlines():
    parts = raw_line.split()
    if len(parts) < 4:
        continue
    local_addr = parts[3]
    if ":" not in local_addr:
        continue
    host, port = local_addr.rsplit(":", 1)
    if port not in MANAGED_PORTAL_PORTS:
        continue
    norm_host = host.strip()
    if norm_host.startswith("[") and norm_host.endswith("]"):
        norm_host = norm_host[1:-1]
    base_host = norm_host.split("%", 1)[0]
    if base_host not in {"127.0.0.1", "::1"}:
        nonloop_hits.append(local_addr)

print(f"{'true' if nonloop_hits else 'false'}|{','.join(nonloop_hits) if nonloop_hits else 'none'}")
PY
)"
PORTAL_NONLOOP="${PORTAL_NONLOOP_RES%%|*}"
PORTAL_NONLOOP_DETAIL="${PORTAL_NONLOOP_RES#*|}"

PORTALS_UP=0
PORTALS_DOWN=()
for spec in "${PORTAL_SPECS[@]}"; do
  pname="${spec%%|*}"
  purl="${spec#*|}"
  code="$(curl -sS -m 3 -o /dev/null -w '%{http_code}' "$purl" 2>/dev/null || echo "000")"
  if [[ "$code" =~ ^[23][0-9][0-9]$ ]]; then
    PORTALS_UP=$((PORTALS_UP + 1))
  else
    PORTALS_DOWN+=("${pname}(${code})")
  fi
done
if [[ "$PORTALS_UP" -eq "${#PORTAL_SPECS[@]}" && "$SS_OK" == "true" && "$PORTAL_NONLOOP" == "false" ]]; then
  record_check "loopback_portals_15" "true" "healthy=${PORTALS_UP}/${#PORTAL_SPECS[@]} non_loopback=false"
else
  record_check "loopback_portals_15" "false" "healthy=${PORTALS_UP}/${#PORTAL_SPECS[@]} ss_ok=${SS_OK} non_loopback=${PORTAL_NONLOOP} non_loopback_detail=${PORTAL_NONLOOP_DETAIL} down=${PORTALS_DOWN[*]}"
fi

# 7. Zero live broker ports (4001/7496/8798/8796) and zero CDP port (9223)
if [[ "$SS_OK" != "true" ]]; then
  record_check "live_broker_and_cdp_ports_zero" "false" "ss_unavailable=true"
else
  LIVE_HITS=()
  for port in "${FORBIDDEN_LIVE_PORTS[@]}"; do
    if grep -Eq "[:.]${port}[[:space:]]" <<<"$SS_TCP"; then
      LIVE_HITS+=("$port")
    fi
  done
  if [[ "${#LIVE_HITS[@]}" -eq 0 ]]; then
    record_check "live_broker_and_cdp_ports_zero" "true" "listeners=0 forbidden=4001,7496,8798,8796,9223"
  else
    record_check "live_broker_and_cdp_ports_zero" "false" "open_ports=${LIVE_HITS[*]}"
  fi
fi

# 8. Zero wildcard 0.0.0.0 / [::] TCP exposures
WILDCARD_HITS=()
if [[ "$SS_OK" == "true" ]]; then
  while IFS= read -r local_addr; do
    [[ -z "$local_addr" ]] && continue
    case "$local_addr" in
      0.0.0.0:*|\*:*|\[::\]:*)
        WILDCARD_HITS+=("$local_addr")
        ;;
      :::*|\[::ffff:0.0.0.0\]:*|::ffff:0.0.0.0:*)
        WILDCARD_HITS+=("$local_addr")
        ;;
    esac
  done < <(awk '{print $4}' <<<"$SS_TCP")
fi

if [[ "$SS_OK" != "true" ]]; then
  record_check "zero_wildcard_tcp_exposures" "false" "ss_unavailable=true"
elif [[ "${#WILDCARD_HITS[@]}" -eq 0 ]]; then
  record_check "zero_wildcard_tcp_exposures" "true" "wildcard_listeners=0"
else
  record_check "zero_wildcard_tcp_exposures" "false" "wildcard_listeners=${WILDCARD_HITS[*]}"
fi

ORCA_SERVE_PROFILE="${HOME}/.config/orca"
ORCA_PROFILE_DB="${ORCA_SERVE_PROFILE}/profiles/local-default/profile-state.db"
ORCA_BROWSER_DROPIN="${HOME}/.config/systemd/user/orca-serve.service.d/20-browser-provider.conf"
EXPECTED_WORKSPACES_ROOT="${NOESIS_WORKSPACES_ROOT:-${TIER0_WORKSPACES_DIR:-${HOME}/workspaces}}"
ORCA_AGENT_PERMISSION_DEFAULT="${NOESIS_ORCA_AGENT_PERMISSION_DEFAULT:-full-access}"

# Enforce ADR-0034 loopback-only bind posture BEFORE any readiness or settings RPCs.
UNSAFE_BIND_PRESENT=false
if [[ "$SS_OK" != "true" || "$ORCA_NONLOOP" == "true" || "$SSHD_NONLOOP" == "true" || "$PORTAL_NONLOOP" == "true" || "${#WILDCARD_HITS[@]}" -gt 0 ]]; then
  UNSAFE_BIND_PRESENT=true
fi
PUBLIC_BIND_SAFE=false
if [[ "$UNSAFE_BIND_PRESENT" == "false" && "$ORCA_LOOPBACK" == "true" ]]; then
  PUBLIC_BIND_SAFE=true
fi

ORCA_SERVE_UNIT_SHOW=""
if command -v systemctl >/dev/null 2>&1; then
  ORCA_SERVE_UNIT_SHOW="$(systemctl --user show -p ActiveState -p MainPID -p Environment orca-serve.service 2>/dev/null || true)"
fi

# Execute a single read-only Orca v1.4.285 Unix-socket RPC directly on a SO_PEERCRED-verified
# connection bound strictly to the single pinned sOg/knn/Mtr socket derived from the matched
# orca-serve.service unit's exact raw ORCA_USER_DATA_PATH argument.
call_verified_doctor_rpc() {
  local req_id="$1"
  local method="$2"
  python3 - "$ORCA_SERVE_PROFILE" "$ORCA_SERVE_UNIT_SHOW" "$req_id" "$method" <<'PY'
import hashlib
import json
import math
import os
import posixpath
import re
import shlex
import socket
import stat
import struct
import sys
from pathlib import Path

profile_str = sys.argv[1]
unit_show_raw = sys.argv[2] if len(sys.argv) > 2 else ""
req_id = sys.argv[3] if len(sys.argv) > 3 else ""
method = sys.argv[4] if len(sys.argv) > 4 else ""

MAX_SAFE_INT = (1 << 53) - 1
LINUX_SUN_PATH_MAX = 107
real_profile = os.path.realpath(profile_str)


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


def parse_matching_service_identity(
    raw_show: str, expected_profile: str, canon_profile: str
) -> tuple[int, str]:
    if not raw_show.strip():
        return 0, ""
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
                    return 0, ""
    if active_state != "active":
        return 0, ""
    unit_profile = None
    for tok in env_tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k == "ORCA_USER_DATA_PATH":
                unit_profile = v
    if not isinstance(unit_profile, str) or not unit_profile:
        return 0, ""
    if unit_profile != expected_profile and os.path.realpath(unit_profile) != canon_profile:
        return 0, ""
    if not re.fullmatch(r"[1-9][0-9]*", main_pid_raw):
        return 0, ""
    return int(main_pid_raw), unit_profile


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


expected_main_pid, unit_profile = parse_matching_service_identity(
    unit_show_raw, profile_str, real_profile
)
if expected_main_pid <= 0:
    print("err|service_identity_unavailable")
    sys.exit(0)

rt_path = Path(profile_str) / "orca-runtime.json"
if not (rt_path.exists() or rt_path.is_symlink()):
    print("err|runtime_metadata_missing")
    sys.exit(0)

real_rt = os.path.realpath(rt_path)
if (
    rt_path.is_symlink()
    or os.path.commonpath([real_profile, real_rt]) != real_profile
    or real_rt == real_profile
    or not os.path.isfile(real_rt)
):
    print("err|escaped_symlink")
    sys.exit(0)

try:
    rt_doc = strict_json_loads(Path(real_rt).read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError, ValueError, OverflowError):
    print("err|invalid_runtime_json")
    sys.exit(0)

if not isinstance(rt_doc, dict):
    print("err|invalid_runtime_json")
    sys.exit(0)

rt_pid = rt_doc.get("pid")
rt_id = rt_doc.get("runtimeId")
if not is_safe_int(rt_pid, 1) or not isinstance(rt_id, str) or not rt_id.strip():
    print("err|invalid_runtime_json")
    sys.exit(0)

sock_path = None
transports = rt_doc.get("transports")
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
if not sock_path and isinstance(rt_doc.get("transport"), dict):
    tr = rt_doc["transport"]
    if tr.get("kind") == "unix" and isinstance(tr.get("endpoint"), str) and tr["endpoint"].strip():
        sock_path = tr["endpoint"].strip()

if not sock_path:
    print("err|unreachable")
    sys.exit(0)

euid = os.geteuid()
norm_sock = posixpath.normpath(sock_path)
expected_socket = derive_pinned_socket_path(unit_profile, int(rt_pid), rt_id, euid)
fallback_prefix = f"/tmp/.orca-daemon-{euid}/"
if norm_sock != expected_socket:
    print("err|endpoint_mismatch")
    sys.exit(0)
if norm_sock.startswith(fallback_prefix):
    sock_parent = posixpath.dirname(norm_sock)
    sock_root = posixpath.dirname(sock_parent)
    if not (verify_private_dir(sock_root, euid) and verify_private_dir(sock_parent, euid)):
        print("err|endpoint_mismatch")
        sys.exit(0)
elif os.path.realpath(posixpath.dirname(norm_sock)) != real_profile:
    print("err|endpoint_mismatch")
    sys.exit(0)

try:
    sock_st = os.lstat(norm_sock)
except OSError:
    print("err|unreachable")
    sys.exit(0)

if not stat.S_ISSOCK(sock_st.st_mode) or sock_st.st_uid != euid:
    print("err|endpoint_mismatch")
    sys.exit(0)

rpc_auth = (
    rt_doc.get("authToken")
    if isinstance(rt_doc.get("authToken"), str) and rt_doc.get("authToken")
    else None
)
req_body: dict[str, object] = {"id": req_id, "method": method, "params": {}}
if rpc_auth:
    req_body["authToken"] = rpc_auth

try:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(norm_sock)
        peer_cred = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        peer_pid, peer_uid, _peer_gid = struct.unpack("3i", peer_cred)
        if (
            peer_uid != euid
            or peer_pid != int(rt_pid)
            or not pid_belongs_to_service(peer_pid, expected_main_pid)
        ):
            print("err|peer_mismatch")
            sys.exit(0)
        sock.sendall((json.dumps(req_body, allow_nan=False) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
except OSError:
    print("err|unreachable")
    sys.exit(0)

if not buf:
    print("err|empty_response")
    sys.exit(0)
try:
    resp = strict_json_loads(buf.decode("utf-8").splitlines()[0])
except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OverflowError):
    print("err|invalid_json")
    sys.exit(0)
if not isinstance(resp, dict):
    print("err|invalid_envelope")
    sys.exit(0)
if resp.get("id") != req_id:
    print("err|id_mismatch")
    sys.exit(0)
if resp.get("ok") is not True or resp.get("error"):
    print("err|rpc_error")
    sys.exit(0)
res = resp.get("result")
if not isinstance(res, dict):
    print("err|invalid_envelope")
    sys.exit(0)

print("ok|" + json.dumps(resp, separators=(",", ":"), allow_nan=False))
PY
}

# 9. Orca headless browser readiness (direct SO_PEERCRED-verified status.get RPC: graphStatus=ready, browser.headless.v1, degradations null/empty, /opt/Orca/orca-ide, 20-browser-provider.conf)
if [[ -n "$ORCA_BIN_PATH" && "$ORCA_GNOME_CONFLICT" == "false" ]]; then
  if [[ "$PUBLIC_BIND_SAFE" != "true" ]]; then
    if [[ "$UNSAFE_BIND_PRESENT" == "true" ]]; then
      record_check "orca_headless_browser_ready" "false" "unsafe_bind_blocked=true"
    else
      record_check "orca_headless_browser_ready" "false" "orca_offline=true"
    fi
  else
    ORCA_STATUS_RPC="$(call_verified_doctor_rpc "doc-status-1" "status.get")"
    ORCA_STATUS_TAG="${ORCA_STATUS_RPC%%|*}"
    ORCA_STATUS_VAL="${ORCA_STATUS_RPC#*|}"
    if [[ "$ORCA_STATUS_TAG" != "ok" ]]; then
      record_check "orca_headless_browser_ready" "false" "peer_transport_unverified=${ORCA_STATUS_VAL}"
    else
      ORCA_BROWSER_RES="$(python3 - "$ORCA_STATUS_VAL" "$ORCA_BROWSER_DROPIN" <<'PY'
import json
import os
import sys
from pathlib import Path

raw, dropin_path = sys.argv[1], Path(sys.argv[2])
electron_ok = os.access("/opt/Orca/orca-ide", os.X_OK)
dropin_ok = dropin_path.is_file() and ("DISPLAY=" in dropin_path.read_text(encoding="utf-8", errors="ignore"))
if not raw.strip():
    print(f"false|status_empty=true electron={electron_ok} dropin={dropin_ok}")
    sys.exit(0)
try:
    doc = json.loads(raw)
except json.JSONDecodeError:
    print(f"false|status_json_invalid=true electron={electron_ok} dropin={dropin_ok}")
    sys.exit(0)
if not isinstance(doc, dict):
    print(f"false|status_json_type={type(doc).__name__} electron={electron_ok} dropin={dropin_ok}")
    sys.exit(0)
res = doc.get("result")
if not isinstance(res, dict):
    res = {}
rt = res.get("runtime")
if not isinstance(rt, dict):
    rt = {}
caps = res.get("capabilities") if isinstance(res.get("capabilities"), list) else (rt.get("capabilities") or [])
if not isinstance(caps, list):
    caps = []
has_headless = "browser.headless.v1" in caps
top_deg = res.get("degradations")
rt_deg = rt.get("degradations")
deg_clean = (not top_deg) and (not rt_deg)
graph_status = str(res.get("graphStatus") or rt.get("state") or "unknown")
rt_state = "ready" if graph_status == "ready" else graph_status
ok = bool(doc.get("ok") is True and rt_state == "ready" and has_headless and deg_clean and electron_ok and dropin_ok)
print(
    f"{'true' if ok else 'false'}|"
    f"runtime={rt_state} browser.headless.v1={has_headless} degradations_clean={deg_clean} "
    f"electron={electron_ok} dropin={dropin_ok}"
)
PY
)"
      record_check "orca_headless_browser_ready" "${ORCA_BROWSER_RES%%|*}" "${ORCA_BROWSER_RES#*|}"
    fi
  fi
else
  record_check "orca_headless_browser_ready" "false" "orca_binary_missing_or_gnome_conflict"
fi

# 10. Orca native Linux ext4 worktreeBasePath + workspaceDir (direct SO_PEERCRED-verified projectHostSetup.list RPC + read-only profile-state.db?mode=ro)
if [[ -n "$ORCA_BIN_PATH" && "$ORCA_GNOME_CONFLICT" == "false" ]]; then
  if [[ "$PUBLIC_BIND_SAFE" != "true" ]]; then
    if [[ "$UNSAFE_BIND_PRESENT" == "true" ]]; then
      record_check "orca_worktree_base_path" "false" "unsafe_bind_blocked=true"
    else
      record_check "orca_worktree_base_path" "false" "orca_offline=true"
    fi
  else
    ORCA_SETUPS_RPC="$(call_verified_doctor_rpc "doc-setups-1" "projectHostSetup.list")"
    ORCA_SETUPS_TAG="${ORCA_SETUPS_RPC%%|*}"
    ORCA_SETUPS_RAW="${ORCA_SETUPS_RPC#*|}"
    if [[ "$ORCA_SETUPS_TAG" != "ok" ]]; then
      record_check "orca_worktree_base_path" "false" "peer_transport_unverified=${ORCA_SETUPS_RAW}"
    else
  ORCA_WS_RES="$(python3 - "$ORCA_SETUPS_RAW" "$ORCA_PROFILE_DB" "$ORCA_SERVE_PROFILE" "$EXPECTED_WORKSPACES_ROOT" "$NOESIS_REPO_ROOT" "$NOESIS_ORCA_HOST_ID" <<'PY'
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path

raw, db_str, profile_str, expected_raw, canonical_repo, target_host = sys.argv[1:7]
db_path = Path(db_str)
allow_tmpfs = os.environ.get("NOESIS_TEST_ALLOW_TMPFS_WORKSPACES") == "1"


def detect_fstype(path: str) -> str:
    real = os.path.realpath(path)
    cur = real
    while not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    try:
        st = os.stat(cur)
    except OSError:
        return "unknown"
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


expected_ws = os.path.realpath(expected_raw) if expected_raw.startswith("/") else ""
expected_fs = detect_fstype(expected_ws) if expected_ws else "invalid"
allowed_fs = {"ext4"}
if allow_tmpfs:
    allowed_fs.add("tmpfs")
fs_ok = bool(expected_ws) and (expected_fs in allowed_fs)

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


noesis_ws = "missing"
setups_ok = False
try:
    doc = json.loads(raw) if raw.strip() else {}
    if not isinstance(doc, dict):
        noesis_ws = f"invalid_type:{type(doc).__name__}"
    else:
        res = doc.get("result")
        setups = res.get("setups") if isinstance(res, dict) else None
        if not isinstance(setups, list):
            noesis_ws = "invalid_setups"
        else:
            matched = [item for item in setups if is_canonical_noesis_setup(item)]
            if matched:
                resolved_paths = []
                all_match = True
                for item in matched:
                    w_raw_val = item.get("worktreeBasePath")
                    w_valid_str = (
                        isinstance(w_raw_val, str)
                        and bool(w_raw_val)
                        and w_raw_val == w_raw_val.strip()
                        and w_raw_val.startswith("/")
                    )
                    w_real = os.path.realpath(w_raw_val) if w_valid_str else ""
                    resolved_paths.append(w_real or "unset")
                    if not w_real or w_real != expected_ws or detect_fstype(w_real) not in allowed_fs:
                        all_match = False
                noesis_ws = ",".join(resolved_paths)
                setups_ok = all_match
except json.JSONDecodeError:
    noesis_ws = "json_invalid"

db_ws = "absent"
db_ok = False
EXPECTED_PROFILE_ID = "local-default"
MAX_SAFE_INT = (1 << 53) - 1
HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
REQUIRED_TABLES_V1 = {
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
REQUIRED_TABLES_V2_EXTRA = {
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


def read_verified_ws_settings(con: sqlite3.Connection) -> tuple[dict[str, object] | None, str]:
    uv_row = con.execute("PRAGMA user_version").fetchone()
    user_version = uv_row[0] if uv_row else None
    if not isinstance(user_version, int) or isinstance(user_version, bool) or user_version != 3:
        return None, "schema_invalid"
    tables = {
        row[0]
        for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if isinstance(row[0], str)
    }
    required_tables = dict(REQUIRED_TABLES_V1)
    required_tables.update(REQUIRED_TABLES_V2_EXTRA)
    for tbl, expected_cols in required_tables.items():
        if tbl not in tables:
            return None, "schema_invalid"
        col_rows = con.execute(f"PRAGMA table_info({tbl})").fetchall()
        actual_cols = {}
        for col in col_rows:
            if len(col) < 6 or not isinstance(col[1], str) or not isinstance(col[2], str):
                return None, "schema_invalid"
            col_name = col[1]
            actual_cols[col_name] = (col[2].upper(), int(col[3]), int(col[5]))
            if col_name not in expected_cols and int(col[3]) == 1 and is_null_default(col[4]):
                return None, "schema_invalid"
        for col_name, spec in expected_cols.items():
            if actual_cols.get(col_name) != spec:
                return None, "schema_invalid"
        if not verify_table_upsert_compatibility(con, tbl):
            return None, "schema_invalid"

    pid_rows = con.execute("SELECT value FROM profile_state_meta WHERE key='profile_id'").fetchall()
    if len(pid_rows) != 1 or pid_rows[0][0] != EXPECTED_PROFILE_ID:
        return None, "profile_id_mismatch"

    meta_rev = 0
    rev_rows = con.execute("SELECT value FROM profile_state_meta WHERE key='revision'").fetchall()
    if len(rev_rows) > 1:
        return None, "revision_invalid"
    if len(rev_rows) == 1:
        if not isinstance(rev_rows[0][0], str) or not re.fullmatch(r"[0-9]+", rev_rows[0][0]):
            return None, "revision_invalid"
        meta_rev = int(rev_rows[0][0])
        if not is_safe_int(meta_rev, 0):
            return None, "revision_invalid"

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
                return None, "revision_invalid"

    rows = con.execute(
        "SELECT payload, domain_version, revision, updated_at, content_hash "
        "FROM profile_state_documents WHERE domain='settings'"
    ).fetchall()
    if len(rows) == 0:
        return None, "missing_settings"
    if len(rows) > 1:
        return None, "duplicate_settings"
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
        return None, "metadata_invalid"
    if hashlib.sha256(payload.encode("utf-8")).hexdigest() != content_hash:
        return None, "hash_mismatch"
    if doc_rev > meta_rev:
        return None, "revision_invalid"
    try:
        parsed_doc = strict_json_loads(payload)
    except (json.JSONDecodeError, ValueError):
        return None, "json_invalid"
    if not isinstance(parsed_doc, dict):
        return None, f"invalid_type:{type(parsed_doc).__name__}"
    return parsed_doc, "ok"


real_profile = os.path.realpath(profile_str)
expected_db = os.path.join(real_profile, "profiles", EXPECTED_PROFILE_ID, "profile-state.db")
if db_path.exists() or db_path.is_symlink():
    real_db = os.path.realpath(db_str)
    parent_dir = os.path.dirname(db_str)
    grandparent_dir = os.path.dirname(parent_dir)
    if (
        db_path.is_symlink()
        or os.path.islink(parent_dir)
        or os.path.islink(grandparent_dir)
        or os.path.commonpath([real_profile, real_db]) != real_profile
        or real_db != expected_db
    ):
        db_ws = "escaped_symlink"
        db_ok = False
    elif db_path.is_file():
        try:
            con = sqlite3.connect(
                f"{Path(real_db).as_uri()}?mode=ro", uri=True, isolation_level=None
            )
            try:
                con.execute("BEGIN DEFERRED")
                try:
                    settings, ws_integrity = read_verified_ws_settings(con)
                finally:
                    if con.in_transaction:
                        con.execute("ROLLBACK")
                if settings is None:
                    db_ws = ws_integrity
                    db_ok = False
                else:
                    raw_ws_val = settings.get("workspaceDir")
                    ws_valid_str = (
                        isinstance(raw_ws_val, str)
                        and bool(raw_ws_val)
                        and raw_ws_val == raw_ws_val.strip()
                        and raw_ws_val.startswith("/")
                    )
                    if ws_valid_str:
                        db_ws = os.path.realpath(raw_ws_val)
                        db_ok = (db_ws == expected_ws) and (detect_fstype(db_ws) in allowed_fs)
                    else:
                        db_ws = (
                            "invalid_whitespace"
                            if (isinstance(raw_ws_val, str) and raw_ws_val.strip())
                            else "unset"
                        )
                        db_ok = False
            finally:
                con.close()
        except sqlite3.Error as exc:
            db_ws = f"error:{type(exc).__name__}"
            db_ok = False

ok = fs_ok and setups_ok and db_ok
print(
    f"{'true' if ok else 'false'}|"
    f"expected={expected_ws or expected_raw} fstype={expected_fs} "
    f"worktreeBasePath={noesis_ws} workspaceDir={db_ws}"
)
PY
)"
      record_check "orca_worktree_base_path" "${ORCA_WS_RES%%|*}" "${ORCA_WS_RES#*|}"
    fi
  fi
else
  record_check "orca_worktree_base_path" "false" "orca_binary_missing_or_gnome_conflict"
fi

# 11. Orca agent permission posture (validates pinned v3 profile-state.db schema/bounds/revision ceiling/finite JSON/canonical local-default identity/SHA-256/registered-agent overrides, profile-bound sOg/knn Unix socket + active service MainPID + SO_PEERCRED peer verification, mandatory read-only settings.get + strict typed settings.getAgentLaunch explicit & effective per-agent parity when live listener is active, and configured target mode; fails closed on missing/invalid/mismatched config, unverifiable service identity, failed socket inventory, or any non-loopback/wildcard/managed-portal bind) + canonical login-shell PATH order
LOGIN_PATH_VAL="$(bash -lc 'printf "%s" "$PATH"' 2>/dev/null || true)"
ORCA_PERM_PATH_RES="$(python3 - "$ORCA_PROFILE_DB" "$ORCA_SERVE_PROFILE" "$LOGIN_PATH_VAL" "$HOME" "$SS_OK" "$ORCA_LOOPBACK" "$ORCA_NONLOOP" "${#WILDCARD_HITS[@]}" "$ORCA_AGENT_PERMISSION_DEFAULT" "$SSHD_NONLOOP" "$PORTAL_NONLOOP" "$ORCA_SERVE_UNIT_SHOW" <<'PY'
import hashlib
import json
import math
import os
import posixpath
import re
import shlex
import socket
import sqlite3
import stat
import struct
import sys
from pathlib import Path

db_str = sys.argv[1]
db_path = Path(db_str)
profile_str = sys.argv[2]
login_path = sys.argv[3]
home_dir = sys.argv[4].rstrip("/")
ss_ok = sys.argv[5] == "true"
orca_loopback = sys.argv[6] == "true"
orca_nonloop = sys.argv[7] == "true"
wildcard_count = int(sys.argv[8])
raw_target_arg = (
    sys.argv[9]
    if len(sys.argv) > 9
    else os.environ.get("NOESIS_ORCA_AGENT_PERMISSION_DEFAULT", "")
)
sshd_nonloop = (sys.argv[10] == "true") if len(sys.argv) > 10 else False
portal_nonloop = (sys.argv[11] == "true") if len(sys.argv) > 11 else False
unit_show_raw = sys.argv[12] if len(sys.argv) > 12 else ""
target_perm = raw_target_arg if raw_target_arg != "" else "full-access"

allowed_modes = {"ask", "auto", "full-access"}
EXPECTED_PROFILE_ID = "local-default"
MAX_SAFE_INT = (1 << 53) - 1
LINUX_SUN_PATH_MAX = 107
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
target_perm_valid = target_perm in allowed_modes
target_label = target_perm if target_perm_valid else "invalid"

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


def is_safe_int(val: object, minimum: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and minimum <= val <= MAX_SAFE_INT


def parse_overrides_map(raw_overrides: object) -> tuple[dict[str, str], int]:
    if not isinstance(raw_overrides, dict):
        return {}, 1
    parsed: dict[str, str] = {}
    bad = 0
    if "openclaw" in raw_overrides:
        print("Excluded OpenClaw override in Orca profile", file=sys.stderr)
    for k, v in raw_overrides.items():
        if (
            not isinstance(k, str)
            or k not in REGISTERED_AGENTS
            or not isinstance(v, str)
            or v not in allowed_modes
        ):
            bad += 1
        else:
            parsed[k] = v
    return parsed, bad


def evaluate_permission_object(
    settings_obj: dict[str, object],
) -> tuple[bool, str, dict[str, str], str, str, bool, int]:
    """Return (valid, resolved_mode, merged_overrides, default_label, native_label, perm_conflict, invalid_overrides)."""
    candidates: dict[str, str] = {}
    malformed = False

    if "agentPermissionDefault" in settings_obj:
        raw_default = settings_obj.get("agentPermissionDefault")
        if isinstance(raw_default, str) and raw_default in allowed_modes:
            default_label = raw_default
            candidates["agentPermissionDefault"] = raw_default
        else:
            default_label = "invalid"
            malformed = True
    else:
        default_label = "unset"

    if "nativeChatPermissionMode" in settings_obj:
        raw_native = settings_obj.get("nativeChatPermissionMode")
        if isinstance(raw_native, str) and raw_native in allowed_modes:
            native_label = raw_native
            candidates["nativeChatPermissionMode"] = raw_native
        else:
            native_label = "invalid"
            malformed = True
    else:
        native_label = "unset"

    inv_overrides = 0
    nested_overrides: dict[str, str] = {}
    has_nested_overrides = False
    if "agentPermission" in settings_obj:
        nested_perm = settings_obj.get("agentPermission")
        if not isinstance(nested_perm, dict):
            malformed = True
        elif "default" not in nested_perm:
            malformed = True
        else:
            raw_nested = nested_perm.get("default")
            if isinstance(raw_nested, str) and raw_nested in allowed_modes:
                candidates["agentPermission.default"] = raw_nested
            else:
                malformed = True
            if "overrides" in nested_perm:
                has_nested_overrides = True
                nested_overrides, bad_nested = parse_overrides_map(nested_perm.get("overrides"))
                inv_overrides += bad_nested

    typed_overrides: dict[str, str] = {}
    has_typed_overrides = False
    if "agentPermissionOverrides" in settings_obj:
        has_typed_overrides = True
        typed_overrides, bad_typed = parse_overrides_map(settings_obj.get("agentPermissionOverrides"))
        inv_overrides += bad_typed

    merged_overrides: dict[str, str] = {}
    override_conflict = False
    if has_nested_overrides:
        merged_overrides.update(nested_overrides)
    if has_typed_overrides:
        for agent_id, mode_val in typed_overrides.items():
            if agent_id in merged_overrides and merged_overrides[agent_id] != mode_val:
                override_conflict = True
            else:
                merged_overrides[agent_id] = mode_val

    unique_modes = set(candidates.values())
    conflict = (len(unique_modes) > 1) or override_conflict
    resolved = next(iter(unique_modes)) if len(unique_modes) == 1 else ""
    valid = (not malformed) and (not conflict) and (resolved in allowed_modes) and (inv_overrides == 0)
    return valid, resolved, merged_overrides, default_label, native_label, conflict, inv_overrides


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


def evaluate_typed_agent_launch(
    settings_obj: dict[str, object],
) -> tuple[bool, str, dict[str, str], bool, int]:
    nested = settings_obj.get("agentPermission")
    if not isinstance(nested, dict):
        return False, "", {}, False, 0
    if "default" not in nested or "overrides" not in nested:
        return False, "", {}, False, 0
    raw_default = nested.get("default")
    if not isinstance(raw_default, str) or raw_default not in allowed_modes:
        return False, "", {}, False, 0
    launch_overrides, bad_ovr = parse_overrides_map(nested.get("overrides"))
    if bad_ovr > 0:
        return False, raw_default, {}, False, bad_ovr
    base_valid, base_resolved, base_overrides, _, _, base_conflict, base_inv = (
        evaluate_permission_object(settings_obj)
    )
    if base_conflict or base_resolved != raw_default or base_overrides != launch_overrides:
        return False, raw_default, {}, True, base_inv
    if base_inv > 0 or not base_valid:
        return False, raw_default, {}, False, base_inv
    return True, raw_default, launch_overrides, False, 0


def effective_agent_map(default_mode: str, overrides: dict[str, str]) -> dict[str, str]:
    return {agent: overrides.get(agent, default_mode) for agent in REGISTERED_AGENTS}


def read_verified_settings_db(con: sqlite3.Connection) -> tuple[dict[str, object] | None, str]:
    uv_row = con.execute("PRAGMA user_version").fetchone()
    user_version = uv_row[0] if uv_row else None
    if not isinstance(user_version, int) or isinstance(user_version, bool) or user_version != 3:
        return None, "schema_invalid"

    tables = {
        row[0]
        for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if isinstance(row[0], str)
    }
    required_tables = dict(REQUIRED_TABLES_V1)
    required_tables.update(REQUIRED_TABLES_V2_EXTRA)

    for tbl, expected_cols in required_tables.items():
        if tbl not in tables:
            return None, "schema_invalid"
        col_rows = con.execute(f"PRAGMA table_info({tbl})").fetchall()
        actual_cols: dict[str, tuple[str, int, int]] = {}
        for col in col_rows:
            if len(col) < 6 or not isinstance(col[1], str) or not isinstance(col[2], str):
                return None, "schema_invalid"
            col_name = col[1]
            actual_cols[col_name] = (col[2].upper(), int(col[3]), int(col[5]))
            if col_name not in expected_cols and int(col[3]) == 1 and is_null_default(col[4]):
                return None, "schema_invalid"
        for col_name, spec in expected_cols.items():
            if actual_cols.get(col_name) != spec:
                return None, "schema_invalid"
        if not verify_table_upsert_compatibility(con, tbl):
            return None, "schema_invalid"

    pid_rows = con.execute(
        "SELECT value FROM profile_state_meta WHERE key='profile_id'"
    ).fetchall()
    if len(pid_rows) != 1 or not isinstance(pid_rows[0][0], str) or pid_rows[0][0] != EXPECTED_PROFILE_ID:
        return None, "profile_id_mismatch"

    meta_rev = 0
    rev_rows = con.execute(
        "SELECT value FROM profile_state_meta WHERE key='revision'"
    ).fetchall()
    if len(rev_rows) > 1:
        return None, "revision_invalid"
    if len(rev_rows) == 1:
        if not isinstance(rev_rows[0][0], str) or not re.fullmatch(r"[0-9]+", rev_rows[0][0]):
            return None, "revision_invalid"
        meta_rev = int(rev_rows[0][0])
        if not is_safe_int(meta_rev, 0):
            return None, "revision_invalid"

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
                return None, "revision_invalid"

    rows = con.execute(
        "SELECT payload, domain_version, revision, updated_at, content_hash "
        "FROM profile_state_documents WHERE domain='settings'"
    ).fetchall()
    if len(rows) == 0:
        return None, "missing_settings"
    if len(rows) > 1:
        return None, "duplicate_settings"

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
        return None, "metadata_invalid"

    if hashlib.sha256(payload.encode("utf-8")).hexdigest() != content_hash:
        return None, "hash_mismatch"

    if doc_rev > meta_rev:
        return None, "revision_invalid"

    try:
        settings_doc = strict_json_loads(payload)
    except (json.JSONDecodeError, ValueError):
        return None, "json_invalid"
    if not isinstance(settings_doc, dict):
        return None, f"invalid_type:{type(settings_doc).__name__}"

    return settings_doc, "ok"


public_bind_safe = (
    ss_ok
    and orca_loopback
    and (not orca_nonloop)
    and (not sshd_nonloop)
    and (not portal_nonloop)
    and (wildcard_count == 0)
)
perm_ok = False
perm_default = "absent"
native_mode = "absent"
perm_conflict = False
invalid_overrides = 0
db_integrity = "absent"
db_resolved_mode = ""
db_resolved_overrides: dict[str, str] = {}

real_profile = os.path.realpath(profile_str)
expected_db = os.path.join(real_profile, "profiles", EXPECTED_PROFILE_ID, "profile-state.db")
if db_path.exists() or db_path.is_symlink():
    real_db = os.path.realpath(db_str)
    parent_dir = os.path.dirname(db_str)
    grandparent_dir = os.path.dirname(parent_dir)
    if (
        db_path.is_symlink()
        or os.path.islink(parent_dir)
        or os.path.islink(grandparent_dir)
        or os.path.commonpath([real_profile, real_db]) != real_profile
        or real_db != expected_db
    ):
        perm_default = "escaped_symlink"
        db_integrity = "escaped_symlink"
    elif db_path.is_file():
        try:
            con = sqlite3.connect(
                f"{Path(real_db).as_uri()}?mode=ro", uri=True, isolation_level=None
            )
            try:
                con.execute("BEGIN DEFERRED")
                try:
                    settings, db_integrity = read_verified_settings_db(con)
                finally:
                    if con.in_transaction:
                        con.execute("ROLLBACK")
            finally:
                con.close()
        except sqlite3.Error as exc:
            settings = None
            db_integrity = f"error:{type(exc).__name__}"
            perm_default = db_integrity

        if settings is not None:
            (
                db_perm_valid,
                db_resolved_mode,
                db_resolved_overrides,
                perm_default,
                native_mode,
                perm_conflict,
                invalid_overrides,
            ) = evaluate_permission_object(settings)
            perm_ok = db_perm_valid and target_perm_valid and (db_resolved_mode == target_perm)
        elif db_integrity.startswith("invalid_type:"):
            perm_default = db_integrity
            perm_ok = False
        elif perm_default == "absent":
            perm_default = db_integrity
            perm_ok = False


def parse_matching_service_identity(
    raw_show: str, expected_profile: str, canon_profile: str
) -> tuple[int, str]:
    if not raw_show.strip():
        return 0, ""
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
                    return 0, ""
    if active_state != "active":
        return 0, ""
    unit_profile = None
    for tok in env_tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k == "ORCA_USER_DATA_PATH":
                unit_profile = v
    if not isinstance(unit_profile, str) or not unit_profile:
        return 0, ""
    if unit_profile != expected_profile and os.path.realpath(unit_profile) != canon_profile:
        return 0, ""
    if not re.fullmatch(r"[1-9][0-9]*", main_pid_raw):
        return 0, ""
    return int(main_pid_raw), unit_profile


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


def call_readonly_rpc(
    sock_path: str,
    rpc_auth_val: str | None,
    req_id: str,
    method: str,
    expected_uid: int,
    expected_rt_pid: int,
    expected_main_pid: int,
) -> tuple[dict[str, object] | None, str]:
    req_body: dict[str, object] = {"id": req_id, "method": method, "params": {}}
    if rpc_auth_val:
        req_body["authToken"] = rpc_auth_val
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(5.0)
            sock.connect(sock_path)
            peer_cred = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            peer_pid, peer_uid, _peer_gid = struct.unpack("3i", peer_cred)
            if (
                peer_uid != expected_uid
                or peer_pid != expected_rt_pid
                or not pid_belongs_to_service(peer_pid, expected_main_pid)
            ):
                return None, "peer_mismatch"
            sock.sendall((json.dumps(req_body, allow_nan=False) + "\n").encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
    except OSError:
        return None, "unreachable"
    if not buf:
        return None, "empty_response"
    try:
        resp = strict_json_loads(buf.decode("utf-8").splitlines()[0])
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None, "invalid_json"
    if not isinstance(resp, dict):
        return None, "invalid_envelope"
    if resp.get("id") != req_id:
        return None, "id_mismatch"
    if resp.get("ok") is not True or resp.get("error"):
        return None, "rpc_error"
    res = resp.get("result")
    if not isinstance(res, dict):
        return None, "invalid_envelope"
    if "settings" in res:
        settings_obj = res.get("settings")
        if not isinstance(settings_obj, dict):
            return None, "invalid_envelope"
        return settings_obj, "ok"
    return res, "ok"


# Mandatory read-only settings.get + settings.getAgentLaunch RPC parity check when live listener is active
# and ADR-0034 loopback-only listener bind policy is satisfied (never issues RPCs under unsafe binds).
rpc_status = "runtime_metadata_missing" if orca_loopback else "unverified_offline"
rpc_mode = "unverified"
rpc_ok = False
euid = os.geteuid()
unsafe_bind_present = (
    (not ss_ok) or orca_nonloop or sshd_nonloop or portal_nonloop or (wildcard_count > 0)
)
expected_main_pid, unit_profile = parse_matching_service_identity(
    unit_show_raw, profile_str, real_profile
)
rt_path = Path(profile_str) / "orca-runtime.json"
if unsafe_bind_present:
    rpc_status = "unsafe_bind_blocked"
    rpc_mode = "unavailable"
    rpc_ok = False
elif not orca_loopback:
    rpc_status = "unverified_offline"
    rpc_mode = "unverified"
    rpc_ok = False
elif expected_main_pid <= 0:
    rpc_status = "service_identity_unavailable"
    rpc_mode = "unavailable"
    rpc_ok = False
elif rt_path.exists() or rt_path.is_symlink():
    real_rt = os.path.realpath(rt_path)
    if (
        rt_path.is_symlink()
        or os.path.commonpath([real_profile, real_rt]) != real_profile
        or real_rt == real_profile
        or not os.path.isfile(real_rt)
    ):
        rpc_status = "escaped_symlink"
        rpc_mode = "unavailable"
        rpc_ok = False
    else:
        try:
            rt_doc = strict_json_loads(Path(real_rt).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            rt_doc = None
        if not isinstance(rt_doc, dict):
            rpc_status = "invalid_runtime_json"
            rpc_mode = "unavailable"
            rpc_ok = False
        else:
            rt_pid = rt_doc.get("pid")
            rt_id = rt_doc.get("runtimeId")
            sock_path = None
            transports = rt_doc.get("transports")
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
            if not sock_path and isinstance(rt_doc.get("transport"), dict):
                tr = rt_doc["transport"]
                if (
                    tr.get("kind") == "unix"
                    and isinstance(tr.get("endpoint"), str)
                    and tr["endpoint"].strip()
                ):
                    sock_path = tr["endpoint"].strip()

            rpc_auth = (
                rt_doc.get("authToken")
                if isinstance(rt_doc.get("authToken"), str) and rt_doc.get("authToken")
                else None
            )
            endpoint_valid = False
            norm_sock = ""
            if not is_safe_int(rt_pid, 1) or not isinstance(rt_id, str) or not rt_id.strip():
                rpc_status = "invalid_runtime_json"
                rpc_mode = "unavailable"
            elif not sock_path:
                rpc_status = "unreachable"
                rpc_mode = "unavailable"
            else:
                norm_sock = posixpath.normpath(sock_path)
                expected_socket = derive_pinned_socket_path(
                    unit_profile, int(rt_pid), rt_id, euid
                )
                fallback_prefix = f"/tmp/.orca-daemon-{euid}/"
                if norm_sock != expected_socket:
                    rpc_status = "endpoint_mismatch"
                    rpc_mode = "unavailable"
                elif norm_sock.startswith(fallback_prefix):
                    sock_parent = posixpath.dirname(norm_sock)
                    sock_root = posixpath.dirname(sock_parent)
                    if not (verify_private_dir(sock_root, euid) and verify_private_dir(sock_parent, euid)):
                        rpc_status = "endpoint_mismatch"
                        rpc_mode = "unavailable"
                    else:
                        endpoint_valid = True
                elif os.path.realpath(posixpath.dirname(norm_sock)) != real_profile:
                    rpc_status = "endpoint_mismatch"
                    rpc_mode = "unavailable"
                else:
                    endpoint_valid = True

            if endpoint_valid:
                try:
                    sock_st = os.lstat(norm_sock)
                except OSError:
                    sock_st = None
                if sock_st is None or not stat.S_ISSOCK(sock_st.st_mode) or sock_st.st_uid != euid:
                    rpc_status = "unreachable" if sock_st is None else "endpoint_mismatch"
                    rpc_mode = "unavailable"
                    endpoint_valid = False

            if endpoint_valid:
                get_settings, get_err = call_readonly_rpc(
                    norm_sock, rpc_auth, "req-1", "settings.get", euid, int(rt_pid), expected_main_pid
                )
                if get_settings is None:
                    rpc_status = get_err
                    rpc_mode = (
                        "unavailable"
                        if get_err in {"unreachable", "empty_response", "rpc_error", "peer_mismatch"}
                        else "invalid"
                    )
                    rpc_ok = False
                else:
                    (
                        get_valid,
                        get_resolved,
                        get_overrides,
                        _,
                        _,
                        get_conflict,
                        get_inv_ovr,
                    ) = evaluate_permission_object(get_settings)
                    if get_conflict:
                        rpc_status = "conflict"
                        rpc_mode = "invalid"
                        rpc_ok = False
                    elif get_inv_ovr > 0:
                        rpc_status = "invalid_overrides"
                        rpc_mode = "invalid"
                        rpc_ok = False
                    elif not get_valid:
                        rpc_status = "malformed"
                        rpc_mode = "invalid"
                        rpc_ok = False
                    else:
                        launch_settings, launch_err = call_readonly_rpc(
                            norm_sock,
                            rpc_auth,
                            "req-2",
                            "settings.getAgentLaunch",
                            euid,
                            int(rt_pid),
                            expected_main_pid,
                        )
                        if launch_settings is None:
                            rpc_status = launch_err
                            rpc_mode = (
                                "unavailable"
                                if launch_err in {"unreachable", "empty_response", "rpc_error", "peer_mismatch"}
                                else "invalid"
                            )
                            rpc_ok = False
                        else:
                            (
                                launch_valid,
                                launch_resolved,
                                launch_overrides,
                                launch_conflict,
                                launch_inv_ovr,
                            ) = evaluate_typed_agent_launch(launch_settings)
                            rpc_mode = launch_resolved if launch_resolved in allowed_modes else "invalid"
                            get_has_overrides = "agentPermissionOverrides" in get_settings or (
                                isinstance(get_settings.get("agentPermission"), dict)
                                and "overrides" in get_settings["agentPermission"]
                            )
                            cross_override_conflict = (
                                get_has_overrides
                                and launch_valid
                                and (
                                    get_overrides != launch_overrides
                                    or effective_agent_map(get_resolved, get_overrides)
                                    != effective_agent_map(launch_resolved, launch_overrides)
                                )
                            )
                            if launch_conflict or cross_override_conflict:
                                rpc_status = "conflict"
                                rpc_ok = False
                            elif launch_inv_ovr > 0:
                                rpc_status = "invalid_overrides"
                                rpc_ok = False
                            elif not launch_valid:
                                rpc_status = "malformed"
                                rpc_ok = False
                            else:
                                if (
                                    not target_perm_valid
                                    or get_resolved != launch_resolved
                                    or launch_resolved != target_perm
                                    or launch_resolved != db_resolved_mode
                                    or launch_overrides != db_resolved_overrides
                                    or effective_agent_map(launch_resolved, launch_overrides)
                                    != effective_agent_map(db_resolved_mode, db_resolved_overrides)
                                ):
                                    rpc_status = "mismatch"
                                    rpc_ok = False
                                else:
                                    rpc_status = "ok"
                                    rpc_ok = True

parts = [p.rstrip("/") for p in login_path.split(":") if p]
mise_dir = f"{home_dir}/.local/share/mise/shims"
local_bin = f"{home_dir}/.local/bin"
npm_bin = f"{home_dir}/.local/npm-global/bin"


def _idx(target: str) -> int:
    try:
        return parts.index(target)
    except ValueError:
        return -1


i_mise, i_local, i_npm = _idx(mise_dir), _idx(local_bin), _idx(npm_bin)
path_order_ok = (i_mise >= 0 and i_local >= 0 and i_npm >= 0 and i_mise < i_local < i_npm)
ok = target_perm_valid and perm_ok and rpc_ok and public_bind_safe and path_order_ok
print(
    f"{'true' if ok else 'false'}|"
    f"agentPermissionDefault={perm_default} nativeChatPermissionMode={native_mode} "
    f"target_mode={target_label} db_integrity={db_integrity} "
    f"rpc_status={rpc_status} rpc_mode={rpc_mode} "
    f"perm_conflict={perm_conflict} invalid_overrides={invalid_overrides} "
    f"ss_ok={ss_ok} orca_loopback={orca_loopback} "
    f"orca_nonloop={orca_nonloop} public_bind_safe={public_bind_safe} "
    f"path_order_ok={path_order_ok}"
)
PY
)"
record_check "orca_agent_permission_safe" "${ORCA_PERM_PATH_RES%%|*}" "${ORCA_PERM_PATH_RES#*|}"

VERDICT="PASS"
if [[ "${#FAILURES[@]}" -gt 0 ]]; then
  VERDICT="FAIL"
fi

if [[ "$JSON_OUT" == "true" ]]; then
  python3 - "$VERDICT" "$CHECKS_PASSED" "$CHECKS_TOTAL" "$TARGET_USER" "${RESULTS_LINES[@]}" <<'PY'
import json
import sys

verdict, passed, total, user = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
checks = {}
failures = []
for row in sys.argv[5:]:
    name, ok_str, detail = row.split("|", 2)
    ok = ok_str == "true"
    checks[name] = {"ok": ok, "detail": detail}
    if not ok:
        failures.append(f"{name}: {detail}")
print(
    json.dumps(
        {
            "schema_version": "tier0.noesis-remote-doctor.v1",
            "user": user,
            "verdict": verdict,
            "passed": verdict == "PASS",
            "checks_passed": passed,
            "checks_total": total,
            "failures": failures,
            "checks": checks,
        },
        indent=2,
    )
)
PY
else
  printf '[VERDICT: %s] Noesis Remote Doctor (%d/%d checks passed)\n' "$VERDICT" "$CHECKS_PASSED" "$CHECKS_TOTAL"
fi

if [[ "$VERDICT" != "PASS" ]]; then
  exit 1
fi
exit 0
