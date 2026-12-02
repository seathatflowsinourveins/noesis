#!/usr/bin/env bash
set -euo pipefail

# Read-only verification doctor for Noesis WSL2 dual-machine remote & Orca readiness (ADR-0034).
# Checks (11/11):
#   1. WSL2 sshd bound strictly to 127.0.0.1:2222
#   2. systemd user lingering (Linger=yes)
#   3. headless Linux orca-ide serve bound strictly to 127.0.0.1:6768 (refusing /usr/bin/orca)
#   4. tmux availability
#   5. non-interactive login-shell toolchain PATH (uv, mise, just, git, fnox, tmux, claude, codex, opencode, omp, pi, agy)
#   6. 15/15 baseline loopback portals HTTP 200/302
#   7. 0 live broker ports (4001/7496/8798/8796) and 0 CDP port (9223)
#   8. 0 wildcard 0.0.0.0 / [::] TCP listeners
#   9. Orca headless browser readiness (browser.headless.v1, degradations null/empty, /opt/Orca/orca-ide, 20-browser-provider.conf)
#  10. Orca native Linux ext4 worktreeBasePath + workspaceDir ($HOME/workspaces, read-only profile-state.db?mode=ro; legacy /mnt/z/workspaces drainable)
#  11. Orca agent permission posture (accepts owner-approved full-access/auto/ask; fails closed on missing config or unsafe public bind) + canonical login-shell PATH order (mise/shims -> .local/bin -> .local/npm-global/bin)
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
FORBIDDEN_LIVE_PORTS=(4001 7496 8798 8796 9223)
REQUIRED_TOOLS=(uv mise just git fnox tmux claude codex opencode omp pi agy)
PORTAL_SPECS=(
  "xerj|http://127.0.0.1:9200/"
  "zensical|http://127.0.0.1:8010/"
  "mlflow|http://127.0.0.1:5000/"
  "dagster|http://127.0.0.1:3000/"
  "optuna-dashboard|http://127.0.0.1:8080/"
  "inspect-view|http://127.0.0.1:7575/"
  "prometheus|http://127.0.0.1:9090/"
  "grafana|http://127.0.0.1:3001/"
  "otel-telemetry|http://127.0.0.1:9464/metrics"
  "tearsheets|http://127.0.0.1:8793/"
  "finos-workspace|http://127.0.0.1:1420/"
  "finos-api|http://127.0.0.1:8000/health"
  "openbb-backend|http://127.0.0.1:6900/"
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

SS_TCP="$(ss -lntH 2>/dev/null || true)"

# 1. WSL2 sshd listening strictly on 127.0.0.1:2222
SSHD_LOOPBACK=false
SSHD_NONLOOP=false
if grep -Eq '(^|[[:space:]])127\.0\.0\.1:2222[[:space:]]' <<<"$SS_TCP"; then
  SSHD_LOOPBACK=true
fi
if grep -Eq '(^|[[:space:]])(0\.0\.0\.0|\*|\[::\]):2222[[:space:]]' <<<"$SS_TCP"; then
  SSHD_NONLOOP=true
fi
if [[ "$SSHD_LOOPBACK" == "true" && "$SSHD_NONLOOP" == "false" ]]; then
  record_check "wsl_sshd_loopback_2222" "true" "listening=127.0.0.1:2222 wildcard=false"
else
  record_check "wsl_sshd_loopback_2222" "false" "loopback=${SSHD_LOOPBACK} wildcard=${SSHD_NONLOOP}"
fi

# 2. systemd user lingering (Linger=yes)
LINGER_VAL="$(loginctl show-user "$TARGET_USER" -p Linger --value 2>/dev/null || echo "unknown")"
if [[ "$LINGER_VAL" == "yes" ]]; then
  record_check "systemd_linger" "true" "user=${TARGET_USER} Linger=yes"
else
  record_check "systemd_linger" "false" "user=${TARGET_USER} Linger=${LINGER_VAL}"
fi

# 3. orca-ide serve listening strictly on 127.0.0.1:6768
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
ORCA_LOOPBACK=false
ORCA_NONLOOP=false
if grep -Eq '(^|[[:space:]])127\.0\.0\.1:6768[[:space:]]' <<<"$SS_TCP"; then
  ORCA_LOOPBACK=true
fi
if grep -Eq '(^|[[:space:]])(0\.0\.0\.0|\*|\[::\]):6768[[:space:]]' <<<"$SS_TCP"; then
  ORCA_NONLOOP=true
fi
if [[ "$ORCA_LOOPBACK" == "true" && "$ORCA_NONLOOP" == "false" && "$ORCA_GNOME_CONFLICT" == "false" ]]; then
  record_check "orca_serve_loopback_6768" "true" "listening=127.0.0.1:6768 binary=${ORCA_BIN_PATH:-detected}"
else
  record_check "orca_serve_loopback_6768" "false" "loopback=${ORCA_LOOPBACK} wildcard=${ORCA_NONLOOP} binary=${ORCA_BIN_PATH:-missing}"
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

# 6. 15/15 baseline loopback portals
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
if [[ "$PORTALS_UP" -eq "${#PORTAL_SPECS[@]}" ]]; then
  record_check "loopback_portals_15" "true" "healthy=${PORTALS_UP}/${#PORTAL_SPECS[@]}"
else
  record_check "loopback_portals_15" "false" "healthy=${PORTALS_UP}/${#PORTAL_SPECS[@]} down=${PORTALS_DOWN[*]}"
fi

# 7. Zero live broker ports (4001/7496/8798/8796) and zero CDP port (9223)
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

# 8. Zero wildcard 0.0.0.0 / [::] TCP exposures
WILDCARD_HITS=()
while IFS= read -r local_addr; do
  [[ -z "$local_addr" ]] && continue
  case "$local_addr" in
    0.0.0.0:*|\*:*|\[::\]:*)
      WILDCARD_HITS+=("$local_addr")
      ;;
  esac
done < <(awk '{print $4}' <<<"$SS_TCP")

if [[ "${#WILDCARD_HITS[@]}" -eq 0 ]]; then
  record_check "zero_wildcard_tcp_exposures" "true" "wildcard_listeners=0"
else
  record_check "zero_wildcard_tcp_exposures" "false" "wildcard_listeners=${WILDCARD_HITS[*]}"
fi

ORCA_SERVE_PROFILE="${HOME}/.config/orca"
ORCA_PROFILE_DB="${ORCA_SERVE_PROFILE}/profiles/local-default/profile-state.db"
ORCA_BROWSER_DROPIN="${HOME}/.config/systemd/user/orca-serve.service.d/20-browser-provider.conf"
EXPECTED_WORKSPACES_ROOT="${NOESIS_WORKSPACES_ROOT:-${TIER0_WORKSPACES_DIR:-${HOME}/workspaces}}"

# 9. Orca headless browser readiness (browser.headless.v1, degradations null/empty, /opt/Orca/orca-ide, 20-browser-provider.conf)
if [[ -n "$ORCA_BIN_PATH" && "$ORCA_GNOME_CONFLICT" == "false" ]]; then
  ORCA_STATUS_RAW="$(ORCA_USER_DATA_PATH="${ORCA_SERVE_PROFILE}" "$ORCA_BIN_PATH" status --json 2>/dev/null || true)"
  ORCA_BROWSER_RES="$(python3 - "$ORCA_STATUS_RAW" "$ORCA_BROWSER_DROPIN" <<'PY'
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
res = doc.get("result") or {}
rt = res.get("runtime") or {}
caps = rt.get("capabilities") or res.get("capabilities") or []
has_headless = "browser.headless.v1" in caps
top_deg = res.get("degradations")
rt_deg = rt.get("degradations")
deg_clean = (not top_deg) and (not rt_deg)
rt_state = str(rt.get("state") or "unknown")
ok = bool(doc.get("ok") is True and rt_state == "ready" and has_headless and deg_clean and electron_ok and dropin_ok)
print(
    f"{'true' if ok else 'false'}|"
    f"runtime={rt_state} browser.headless.v1={has_headless} degradations_clean={deg_clean} "
    f"electron={electron_ok} dropin={dropin_ok}"
)
PY
)"
  record_check "orca_headless_browser_ready" "${ORCA_BROWSER_RES%%|*}" "${ORCA_BROWSER_RES#*|}"
else
  record_check "orca_headless_browser_ready" "false" "orca_binary_missing_or_gnome_conflict"
fi

# 10. Orca native Linux ext4 worktreeBasePath + workspaceDir ($HOME/workspaces, read-only profile-state.db?mode=ro)
if [[ -n "$ORCA_BIN_PATH" && "$ORCA_GNOME_CONFLICT" == "false" ]]; then
  ORCA_SETUPS_RAW="$(ORCA_USER_DATA_PATH="${ORCA_SERVE_PROFILE}" "$ORCA_BIN_PATH" project setups --json 2>/dev/null || true)"
  ORCA_WS_RES="$(python3 - "$ORCA_SETUPS_RAW" "$ORCA_PROFILE_DB" "$EXPECTED_WORKSPACES_ROOT" <<'PY'
import json
import sqlite3
import sys
from pathlib import Path

raw, db_path, expected_ws = sys.argv[1], Path(sys.argv[2]), sys.argv[3].rstrip("/")
noesis_ws = "missing"
setups_ok = False
try:
    doc = json.loads(raw) if raw.strip() else {}
    setups = (doc.get("result") or {}).get("setups") or []
    for item in setups:
        if item.get("path") == "/mnt/z/noesis" or item.get("displayName") == "noesis":
            noesis_ws = str(item.get("worktreeBasePath") or "").rstrip("/")
            setups_ok = (noesis_ws == expected_ws)
            break
except json.JSONDecodeError:
    noesis_ws = "json_invalid"

db_ws = "absent"
db_ok = False
if db_path.is_file():
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT payload FROM profile_state_documents WHERE domain='settings'"
            ).fetchone()
            settings = json.loads(row[0]) if row and row[0] else {}
            db_ws = str(settings.get("workspaceDir") or "").rstrip("/")
            db_ok = (db_ws == expected_ws)
        finally:
            con.close()
    except (sqlite3.Error, json.JSONDecodeError) as exc:
        db_ws = f"error:{type(exc).__name__}"
        db_ok = False

ok = setups_ok and db_ok
print(f"{'true' if ok else 'false'}|expected={expected_ws} worktreeBasePath={noesis_ws} workspaceDir={db_ws}")
PY
)"
  record_check "orca_worktree_base_path" "${ORCA_WS_RES%%|*}" "${ORCA_WS_RES#*|}"
else
  record_check "orca_worktree_base_path" "false" "orca_binary_missing_or_gnome_conflict"
fi

# 11. Orca agent permission posture (accepts owner-approved full-access/auto/ask; fails closed on missing config or unsafe public bind) + canonical login-shell PATH order
LOGIN_PATH_VAL="$(bash -lc 'printf "%s" "$PATH"' 2>/dev/null || true)"
ORCA_PERM_PATH_RES="$(python3 - "$ORCA_PROFILE_DB" "$LOGIN_PATH_VAL" "$HOME" "$ORCA_NONLOOP" "${#WILDCARD_HITS[@]}" <<'PY'
import json
import sqlite3
import sys
from pathlib import Path

db_path = Path(sys.argv[1])
login_path = sys.argv[2]
home_dir = sys.argv[3].rstrip("/")
orca_nonloop = sys.argv[4] == "true"
wildcard_count = int(sys.argv[5])

allowed_modes = {"ask", "auto", "full-access"}
public_bind_safe = (not orca_nonloop) and (wildcard_count == 0)
perm_ok = False
perm_default = "absent"
native_mode = "absent"
invalid_overrides = 0
if db_path.is_file():
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT payload FROM profile_state_documents WHERE domain='settings'"
            ).fetchone()
            if row and row[0]:
                settings = json.loads(row[0])
                perm_default = str(settings.get("agentPermissionDefault") or "").strip() or "missing"
                native_mode = str(settings.get("nativeChatPermissionMode") or "").strip()
                overrides = settings.get("agentPermissionOverrides") or {}
                if isinstance(overrides, dict):
                    invalid_overrides = sum(
                        1
                        for v in overrides.values()
                        if not isinstance(v, str) or v not in allowed_modes
                    )
                else:
                    invalid_overrides = 1
                native_ok = (native_mode == "") or (native_mode in allowed_modes)
                perm_ok = (
                    perm_default in allowed_modes
                    and native_ok
                    and invalid_overrides == 0
                )
            else:
                perm_default = "missing"
        finally:
            con.close()
    except (sqlite3.Error, json.JSONDecodeError) as exc:
        perm_default = f"error:{type(exc).__name__}"
        perm_ok = False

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
ok = perm_ok and public_bind_safe and path_order_ok
print(
    f"{'true' if ok else 'false'}|"
    f"agentPermissionDefault={perm_default} nativeChatPermissionMode={native_mode or 'unset'} "
    f"invalid_overrides={invalid_overrides} public_bind_safe={public_bind_safe} "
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
