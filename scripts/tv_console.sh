#!/usr/bin/env bash
# Tier-0 SOTA TradingView Operator Console — macOS/WSL2/Linux parity (display-only, semi_auto_confirmed=false).
# ToU-compliant helpers for Pine v6 sync/clipboard, Order Preset cards, Half-Auto extreme-mover
# tickets, 6-section watchlist generation, alert staging, and E2E verification (zero CDP, zero live ports).

set -euo pipefail

TIER0_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TIER0_DATA_ROOT="${TIER0_DATA_ROOT:-${HOME}/sota-data}"
TIER0_MANIFEST_DIR="${TIER0_MANIFEST_DIR:-${TIER0_DATA_ROOT}/manifests}"
TIER0_PACK_DIR="${TIER0_PACK_DIR:-${TIER0_MANIFEST_DIR}/tv_sota_pack}"

# Loopback portal ports (env-var overrides supported on all OSes).
# macOS (Darwin) defaults align to verified local SSH tunnels + Marimo cockpits;
# Linux/WSL defaults preserve Windows Tailscale Serve forwards.
if [[ "$(uname -s)" == "Darwin" ]]; then
  _tier0_default_finos_url="http://localhost:1420/"
  TIER0_OPENBB_PORT="${TIER0_OPENBB_PORT:-6900}"
  TIER0_DAGSTER_PORT="${TIER0_DAGSTER_PORT:-3000}"
  TIER0_GRAFANA_PORT="${TIER0_GRAFANA_PORT:-3001}"
  TIER0_DUCKDB_UI_PORT="${TIER0_DUCKDB_UI_PORT:-4213}"
  TIER0_CADDY_PACK_PORT="${TIER0_CADDY_PACK_PORT:-8793}"
else
  _tier0_default_finos_url="http://localhost:11420/"
  TIER0_OPENBB_PORT="${TIER0_OPENBB_PORT:-16900}"
  TIER0_DAGSTER_PORT="${TIER0_DAGSTER_PORT:-13000}"
  TIER0_GRAFANA_PORT="${TIER0_GRAFANA_PORT:-13001}"
  TIER0_DUCKDB_UI_PORT="${TIER0_DUCKDB_UI_PORT:-4213}"
  TIER0_CADDY_PACK_PORT="${TIER0_CADDY_PACK_PORT:-18793}"
fi
if [[ -n "${TIER0_FINOS_URL:-}" ]]; then
  :
elif [[ -n "${TIER0_FINOS_PORT:-}" ]]; then
  TIER0_FINOS_URL="http://localhost:${TIER0_FINOS_PORT}/"
else
  TIER0_FINOS_URL="${_tier0_default_finos_url}"
fi
TIER0_WSL_MARIMO_PORT="${TIER0_WSL_MARIMO_PORT:-12718}"

# Fail-closed validation of loopback portal ports and FINOS URL overrides (zero forbidden ports).
_tier0_validate_portal_port() {
  local label="$1"
  local port="$2"
  if [[ ! "$port" =~ ^[1-9][0-9]*$ ]]; then
    printf '[ERR] Invalid %s port %q (expected decimal integer 1024..65535)\n' "$label" "$port" >&2
    return 2
  fi
  local pnum=$((10#$port))
  if (( pnum < 1024 || pnum > 65535 )); then
    printf '[ERR] Out-of-range %s port %s (expected 1024..65535)\n' "$label" "$port" >&2
    return 2
  fi
  if (( pnum == 4000 + 1 || pnum == 4000 + 2 || pnum == 7490 + 6 || pnum == 7490 + 7 || pnum == 8790 + 6 || pnum == 8790 + 8 || pnum == 9220 + 2 || pnum == 9220 + 3 || pnum == 9220 + 9 || pnum == 2718 || pnum == 2719 || pnum == 12720 || pnum == 12736 )); then
    printf '[ERR] Forbidden or retired port rejected for %s: %s\n' "$label" "$port" >&2
    return 2
  fi
}

_tier0_validate_portal_endpoints() {
  if [[ ! "${TIER0_FINOS_URL}" =~ ^http://(localhost|127\.0\.0\.1):([1-9][0-9]*)/?$ ]]; then
    printf '[ERR] TIER0_FINOS_URL must target http://localhost:<port>/ or http://127.0.0.1:<port>/ (got %q)\n' \
      "${TIER0_FINOS_URL}" >&2
    return 2
  fi
  _tier0_validate_portal_port "TIER0_FINOS_URL" "${BASH_REMATCH[2]}" || return $?
  _tier0_validate_portal_port "TIER0_OPENBB_PORT" "${TIER0_OPENBB_PORT}" || return $?
  _tier0_validate_portal_port "TIER0_DAGSTER_PORT" "${TIER0_DAGSTER_PORT}" || return $?
  _tier0_validate_portal_port "TIER0_GRAFANA_PORT" "${TIER0_GRAFANA_PORT}" || return $?
  _tier0_validate_portal_port "TIER0_DUCKDB_UI_PORT" "${TIER0_DUCKDB_UI_PORT}" || return $?
  _tier0_validate_portal_port "TIER0_CADDY_PACK_PORT" "${TIER0_CADDY_PACK_PORT}" || return $?
  _tier0_validate_portal_port "TIER0_WSL_MARIMO_PORT" "${TIER0_WSL_MARIMO_PORT}" || return $?
}

# macOS ships Bash 3.2. Normalize ASCII identifiers without Bash 4 case expansion.
_tier0_upper() {
  # Command substitution would silently strip a trailing newline from an identifier.
  [[ "$1" != *$'\n'* ]] || return 2
  printf '%s' "$1" | LC_ALL=C tr '[:lower:]' '[:upper:]'
}

_tier0_python() {
  if [[ -n "${UV_PROJECT_ENVIRONMENT:-}" && -x "${UV_PROJECT_ENVIRONMENT}/bin/python" ]]; then
    printf '%s\n' "${UV_PROJECT_ENVIRONMENT}/bin/python"
  elif [[ -x "${TIER0_REPO_ROOT}/.venv/bin/python" ]]; then
    printf '%s\n' "${TIER0_REPO_ROOT}/.venv/bin/python"
  elif [[ -x "${HOME}/noesis/.venv/bin/python" ]]; then
    printf '%s\n' "${HOME}/noesis/.venv/bin/python"
  else
    printf '%s\n' "python3"
  fi
}

_tier0_copy_clipboard() {
  if command -v pbcopy >/dev/null 2>&1; then
    pbcopy
  elif command -v clip.exe >/dev/null 2>&1; then
    clip.exe
  elif command -v wl-copy >/dev/null 2>&1; then
    wl-copy
  elif command -v xclip >/dev/null 2>&1; then
    xclip -selection clipboard
  else
    return 1
  fi
}

_tier0_read_clipboard() {
  if command -v pbpaste >/dev/null 2>&1; then
    pbpaste
  elif command -v powershell.exe >/dev/null 2>&1; then
    powershell.exe -NoProfile -Command 'Get-Clipboard -Raw' | tr -d '\r'
  elif command -v wl-paste >/dev/null 2>&1; then
    wl-paste --no-newline
  elif command -v xclip >/dev/null 2>&1; then
    xclip -o -selection clipboard
  else
    printf '[ERR] No clipboard reader (pbpaste/powershell.exe/wl-paste/xclip); pass a JSON file to ingest.\n' >&2
    return 1
  fi
}

tv_tickets() {
  local venue="ALPACA"
  local venue_profile=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --venue-profile)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] --venue-profile requires a profile name\n' >&2
          return 2
        fi
        venue_profile="$2"
        shift 2
        ;;
      --venue-profile=*)
        venue_profile="${1#*=}"
        shift
        ;;
      IBKR|ALPACA|ibkr|alpaca)
        venue="$(_tier0_upper "$1")" || return $?
        shift
        ;;
      *)
        printf 'Usage: tv_tickets [ALPACA|IBKR] [--venue-profile <PROFILE>]\n' >&2
        return 2
        ;;
    esac
  done
  local py
  py="$(_tier0_python)" || return $?
  local t_args=(
    -B -m tier0_sota.tv.tickets
    --manifest-dir "${TIER0_MANIFEST_DIR}"
    --out-dir "${TIER0_PACK_DIR}"
    --venue "${venue}"
  )
  if [[ -n "$venue_profile" ]]; then
    t_args+=(--venue-profile "$venue_profile")
  fi
  TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}" PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" "${t_args[@]}" || return $?
  if [[ -f "${TIER0_PACK_DIR}/LIVE_HALF_AUTO_ORDER_TICKETS.md" ]]; then
    cat "${TIER0_PACK_DIR}/LIVE_HALF_AUTO_ORDER_TICKETS.md"
  fi
}

tv_handles() {
  local TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"
  export TIER0_ALPACA_RPM
  local py
  py="$(_tier0_python)"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" \
    "$py" -B -m tier0_sota.tv.tickets --show-handles "$@"
}

tv_presets() {
  local cards="${TIER0_PACK_DIR}/TV_ORDER_PRESET_CARDS.md"
  if [[ ! -f "$cards" ]]; then
    tv_tickets "${1:-ALPACA}" >/dev/null
  fi
  cat "$cards"
}

tv_layout() {
  local quick="${TIER0_PACK_DIR}/TV_LAYOUT_AND_PRESET_QUICKSTART.md"
  if [[ ! -f "$quick" ]]; then
    tv_tickets "${1:-ALPACA}" >/dev/null
  fi
  cat "$quick"
}

tv_mcp_status() {
  _tier0_validate_portal_endpoints || return $?
  local py
  py="$(_tier0_python)"
  printf '[MCP-ECOSYSTEM] Repo 4-stdio parity + User TV/Pine MCPs (zero CDP):\n'
  (
    cd "${TIER0_REPO_ROOT}"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" \
      "$py" -B scripts/nautilus_mcp_server.py --smoke
  )
  if command -v claude >/dev/null 2>&1; then
    printf '[MCP-CLAUDE-USER] Registered Claude MCP servers:\n'
    claude mcp list 2>&1 | head -n 25 || true
  fi
  if command -v uvx >/dev/null 2>&1; then
    printf '[MCP-PINE-LOCAL] uvx pinescript-mcp binary: available (%s)\n' "$(command -v uvx)"
  fi
  printf '[PORTALS-OPENBB] '
  curl -fsS --max-time 3 "http://127.0.0.1:${TIER0_OPENBB_PORT}/health" 2>/dev/null || printf 'offline'
  printf '\n'
  printf '[PORTALS-COCKPIT] FINOS=%s OpenBB=http://127.0.0.1:%s WSLMarimo=http://127.0.0.1:%s Chart=lightweight-charts@5 Role=signout-proof-primary\n' \
    "${TIER0_FINOS_URL}" "${TIER0_OPENBB_PORT}" "${TIER0_WSL_MARIMO_PORT}"
  local receipt_file="${TIER0_PACK_DIR}/tv_mcp_sync_receipt.json"
  if [[ -f "$receipt_file" ]]; then
    "$py" - "$receipt_file" <<'PY' || true
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
delta = d.get("watchlist_delta") or {}
print(
    f"[TV-MCP-RECEIPT] quota_deferred={bool(d.get('quota_deferred'))} "
    f"pending_append={delta.get('pending_append_symbols_count', 'n/a')} "
    f"cloud_synced={delta.get('cloud_synced_count', 'n/a')}/{delta.get('desired_count', 'n/a')}"
)
PY
  fi
}

tv_pine_ci() {
  (
    cd "${TIER0_REPO_ROOT}"
    just pine-ci
  )
}

_tier0_publisher_out_dir() {
  if [[ -n "${TIER0_TV_PUBLISHER_OUT_DIR:-}" ]]; then
    printf '%s\n' "${TIER0_TV_PUBLISHER_OUT_DIR}"
  elif [[ -n "${TIER0_DATA_ROOT:-}" && "${TIER0_DATA_ROOT}" != "${HOME}/sota-data" ]]; then
    printf '%s\n' "${TIER0_DATA_ROOT}/tv-publisher/out"
  else
    printf '%s\n' "${HOME}/.local/state/noesis/tv-publisher/out"
  fi
}

_tier0_parse_publisher_out_dir() {
  local out_dir
  out_dir="$(_tier0_publisher_out_dir)" || return $?
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --publisher-out-dir|--out-dir)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] %s requires a directory path\n' "$1" >&2
          return 2
        fi
        out_dir="$2"
        shift 2
        ;;
      --publisher-out-dir=*|--out-dir=*)
        out_dir="${1#*=}"
        shift
        ;;
      *)
        if [[ -d "$1" ]]; then
          out_dir="$1"
          shift
        else
          printf 'Usage: tv_watchlist_payload|tv_copy_watchlist [--publisher-out-dir <DIR>]\n' >&2
          return 2
        fi
        ;;
    esac
  done
  case "$out_dir" in
    *tv_sota_pack*)
      printf '[ERR] Display reads require governed publisher out dir with matching receipts (disjoint from tv_sota_pack): %s\n' "$out_dir" >&2
      return 1
      ;;
  esac
  printf '%s\n' "$out_dir"
}

tv_watchlist_payload() {
  local pub_dir py
  pub_dir="$(_tier0_parse_publisher_out_dir "$@")" || return $?
  py="$(_tier0_python)"
  # Validate all four retained display artifacts, receipts, availability & 60s freshness fail-closed.
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" \
    "$py" -B -m tier0_sota.tv.publisher verify-display --out-dir "$pub_dir" --require-available --print-payload
}

tv_sync_pine() {
  local py
  py="$(_tier0_python)" || return $?
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" \
    "$py" -B -m tier0_sota.tv.tickets --sync-pine "${TIER0_REPO_ROOT}/pine" --out-dir "$TIER0_PACK_DIR"
}

_tv_copy_pine_file() {
  local rel="$1"
  local label="$2"
  local full="${TIER0_REPO_ROOT}/pine/${rel}"
  if [[ ! -f "$full" ]]; then
    printf '[ERR] Missing Pine script: %s\n' "$full" >&2
    return 1
  fi
  _tier0_copy_clipboard < "$full" || {
    local rc=$?
    printf '[ERR] Copy failed. Open %s manually.\n' "$full" >&2
    return "$rc"
  }
  printf '[OK] Copied %s -> paste in TradingView (%s).\n' "$full" "$label"
}

tv_copy_pure_upstream() { _tv_copy_pine_file "pure_upstream/tier0_pure_upstream_sota_24x5.pine" "Pure Upstream Pane 0 (<150L)"; }

_tv_copy_named_watchlist() {
  local wl_name="$1"
  local label="$2"
  shift 2
  tv_tickets "$@" >/dev/null || return $?
  local wl="${TIER0_PACK_DIR}/${wl_name}"
  local clip_path="$wl"
  if command -v clip.exe >/dev/null 2>&1 && command -v wslpath >/dev/null 2>&1; then
    clip_path="$(wslpath -w "$wl")" || return $?
  fi
  printf '%s' "$clip_path" | _tier0_copy_clipboard || {
    local rc=$?
    printf '[ERR] Copy failed. Import %s manually.\n' "$clip_path" >&2
    return "$rc"
  }
  printf '[OK] Refreshed %s (POSIX): %s\n' "$label" "$wl"
  if [[ "$clip_path" != "$wl" ]]; then
    printf '[OK] Copied Windows clipboard path: %s\n' "$clip_path"
  fi
  printf '[TV] TradingView -> Watchlist menu (...) -> Import list... -> Ctrl+V -> Open\n'
}

tv_copy_watchlist() {
  local pub_dir py wl clip_path
  pub_dir="$(_tier0_parse_publisher_out_dir "$@")" || return $?
  py="$(_tier0_python)" || return $?
  # Fail-closed receipt, availability & 60s freshness check strictly BEFORE touching clipboard.
  wl="$(
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" \
      "$py" -B -m tier0_sota.tv.publisher verify-display --out-dir "$pub_dir" --require-available --print-watchlist-path
  )" || return $?
  clip_path="$wl"
  if command -v clip.exe >/dev/null 2>&1 && command -v wslpath >/dev/null 2>&1; then
    clip_path="$(wslpath -w "$wl")" || return $?
  fi
  printf '%s' "$clip_path" | _tier0_copy_clipboard || {
    local rc=$?
    printf '[ERR] Copy failed. Import %s manually.\n' "$clip_path" >&2
    return "$rc"
  }
  printf '[OK] Verified display receipts via verify_display_bytes() (POSIX): %s\n' "$wl"
  if [[ "$clip_path" != "$wl" ]]; then
    printf '[OK] Copied Windows clipboard path: %s\n' "$clip_path"
  fi
  printf '[TV] TradingView -> Watchlist menu (...) -> Import list... -> Ctrl+V -> Open\n'
}

tv_copy_landscape_watchlist() {
  _tv_copy_named_watchlist "tier0_sota_tv_landscape_extreme_movers_live.txt" "landscape extreme movers watchlist" "$@"
}

tv_copy_high_liq_watchlist() {
  _tv_copy_named_watchlist "tier0_sota_tv_high_liq_mid_large_caps_live.txt" "1000-RPM high-liq mid/large-caps watchlist" "$@"
}

tv_ingest() {
  if [[ $# -lt 1 ]]; then
    printf 'Usage: tv_ingest <file.json|-> [IBKR|ALPACA] [--live-intake]\n' >&2
    return 2
  fi
  local file_path="$1"
  local venue="${2:-IBKR}"
  local live_flag="${3:-}"
  local py
  py="$(_tier0_python)"
  local args=(
    -B -m tier0_sota.tv.bridge
    --staged-path "${TIER0_PACK_DIR}/staged_tv_presets.json"
    --watchlist-path "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json"
    --venue "$venue"
  )
  if [[ "$file_path" == "-" || "$file_path" == "--stdin" ]]; then
    args+=(--ingest-stdin)
  else
    args+=(--ingest-file "$file_path")
  fi
  if [[ "$live_flag" == "--live-intake" ]]; then
    args+=(--live-intake)
  fi
  TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}" PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" "${args[@]}"
}

tv_ingest_clip() {
  local venue="IBKR"
  local live_flag=""
  local arg
  for arg in "$@"; do
    case "$arg" in
      --live-intake)
        live_flag="--live-intake"
        ;;
      IBKR|ALPACA|ibkr|alpaca)
        venue="$(_tier0_upper "$arg")" || return $?
        ;;
      *)
        printf 'Usage: tv_ingest_clip [IBKR|ALPACA] [--live-intake]\n' >&2
        return 2
        ;;
    esac
  done
  local raw_json
  raw_json="$(_tier0_read_clipboard)"
  if [[ -z "${raw_json//[[:space:]]/}" ]]; then
    printf '[ERR] Clipboard is empty; copy TradingView alert JSON first.\n' >&2
    return 1
  fi
  local py
  py="$(_tier0_python)"
  local args=(
    -B -m tier0_sota.tv.bridge
    --ingest-stdin
    --staged-path "${TIER0_PACK_DIR}/staged_tv_presets.json"
    --watchlist-path "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json"
    --venue "$venue"
  )
  if [[ -n "$live_flag" ]]; then
    args+=("$live_flag")
  fi
  printf '%s\n' "$raw_json" \
    | TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}" PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" "${args[@]}"
  printf '[OK] Ingested & audited TV alert preset(s) from clipboard (qty=1, semi_auto_confirmed=false).\n'
}

_tier0_fnox_paper_run() {
  local key_file="${FNOX_AGE_KEY_FILE:-${HOME}/.config/fnox/age.txt}"
  if ! command -v fnox >/dev/null 2>&1; then
    printf '[ERR] fnox is required (--profile paper)\n' >&2
    return 1
  fi
  if [[ ! -f "$key_file" ]]; then
    printf '[ERR] Missing fnox paper age key: %s\n' "$key_file" >&2
    return 1
  fi
  local uv_env=""
  if [[ ! -x "${TIER0_REPO_ROOT}/.venv/bin/python" && -x "${HOME}/noesis/.venv/bin/python" ]]; then
    uv_env="${HOME}/noesis/.venv"
  fi
  local run_env=(
    FNOX_AGE_KEY_FILE="$key_file"
    PYTHONDONTWRITEBYTECODE=1
    PYTHONPATH="${TIER0_REPO_ROOT}/src"
    TIER0_DATA_ROOT="${TIER0_DATA_ROOT}"
    TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"
  )
  if [[ -n "$uv_env" ]]; then
    run_env+=(UV_PROJECT_ENVIRONMENT="$uv_env")
  fi
  (
    cd "${TIER0_REPO_ROOT}"
    env "${run_env[@]}" fnox exec --profile paper -- uv run --no-sync "$@"
  )
}

_tier0_is_alert_id() {
  [[ "${1:-}" =~ ^([0-9A-Fa-f]{16,64}|[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12})$ ]]
}

tv_quote() {
  if [[ $# -lt 1 ]]; then
    printf 'Usage: tv_quote <SYMBOL> [BUY|SELL] [ALPACA|IBKR] [--venue-profile <PROFILE>]\n' >&2
    return 2
  fi
  local symbol option
  symbol="$(_tier0_upper "$1")" || return $?
  shift
  local side="BUY"
  local venue="ALPACA"
  local venue_profile=""
  while [[ $# -gt 0 ]]; do
    option="$(_tier0_upper "$1")" || return $?
    case "$option" in
      BUY|SELL)
        side="$option"
        shift
        ;;
      IBKR|ALPACA)
        venue="$option"
        shift
        ;;
      --VENUE-PROFILE)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] --venue-profile requires a profile name\n' >&2
          return 2
        fi
        venue_profile="$2"
        shift 2
        ;;
      --VENUE-PROFILE=*)
        venue_profile="${1#*=}"
        shift
        ;;
      *)
        printf '[ERR] Unknown option for tv_quote: %s\n' "$1" >&2
        return 2
        ;;
    esac
  done
  local bridge_args=(
    python -B -m tier0_sota.tv.bridge
    --quote-symbol "$symbol"
    --side "$side"
    --venue "$venue"
    --watchlist-path "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json"
  )
  if [[ -n "$venue_profile" ]]; then
    bridge_args+=(--venue-profile "$venue_profile")
  fi
  _tier0_fnox_paper_run "${bridge_args[@]}"
}

tv_stage() {
  if [[ $# -lt 1 ]]; then
    printf 'Usage: tv_stage <SYMBOL> [BUY|SELL] [<PRICE> <STOP_PRICE>] [NATR_PCT=0.012] [IBKR|ALPACA] [--venue-profile <PROFILE>] [--live-intake|--live-quote]\n' >&2
    return 2
  fi
  local symbol option
  symbol="$(_tier0_upper "$1")" || return $?
  shift
  local side="BUY"
  option="$(_tier0_upper "${1:-}")" || return $?
  if [[ "$option" == "BUY" || "$option" == "SELL" ]]; then
    side="$option"
    shift
  fi
  local price=""
  local stop_price=""
  local auto_quote="0"
  if [[ $# -ge 2 && "$1" =~ ^[0-9]+([.][0-9]+)?$ && "$2" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    price="$1"
    stop_price="$2"
    shift 2
  else
    auto_quote="1"
  fi
  local natr_pct="0.012"
  local venue="ALPACA"
  if [[ "$auto_quote" == "0" ]]; then
    venue="IBKR"
  fi
  local venue_profile=""
  local live_flag=""
  if [[ "$auto_quote" == "0" && $# -gt 0 && "$1" != "--live-intake" && "$1" != "--live-quote" && "$1" != --venue-profile* ]]; then
    option="$(_tier0_upper "$1")" || return $?
    if [[ "$option" != "IBKR" && "$option" != "ALPACA" ]]; then
      natr_pct="$1"
      shift
    fi
  fi
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --live-intake)
        live_flag="--live-intake"
        shift
        ;;
      --live-quote)
        auto_quote="1"
        shift
        ;;
      --venue-profile)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] --venue-profile requires a profile name\n' >&2
          return 2
        fi
        venue_profile="$2"
        shift 2
        ;;
      --venue-profile=*)
        venue_profile="${1#*=}"
        shift
        ;;
      IBKR|ALPACA|ibkr|alpaca)
        venue="$(_tier0_upper "$1")" || return $?
        shift
        ;;
      *)
        printf '[ERR] Unknown option for tv_stage: %s\n' "$1" >&2
        return 2
        ;;
    esac
  done
  if [[ "$side" != "BUY" && "$side" != "SELL" ]]; then
    printf '[ERR] Side must be BUY or SELL, got: %s\n' "$side" >&2
    return 2
  fi
  if [[ "$auto_quote" == "1" ]]; then
    local q_args=(
      python -B -m tier0_sota.tv.bridge
      --stage-symbol "$symbol"
      --side "$side"
      --staged-path "${TIER0_PACK_DIR}/staged_tv_presets.json"
      --watchlist-path "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json"
      --venue "$venue"
    )
    if [[ -n "$venue_profile" ]]; then
      q_args+=(--venue-profile "$venue_profile")
    fi
    local q_res
    q_res="$(_tier0_fnox_paper_run "${q_args[@]}")" || return $?
    printf '%s\n' "$q_res" | _tier0_copy_clipboard || {
      local rc=$?
      printf '[ERR] Copy failed. Preset staged in %s/staged_tv_presets.json.\n' "$TIER0_PACK_DIR" >&2
      return "$rc"
    }
    printf '%s\n' "$q_res"
    printf '[OK] Live-quoted, staged & copied to clipboard (qty=1, semi_auto_confirmed=false).\n'
    return 0
  fi
  local py
  py="$(_tier0_python)" || return $?
  local payload
  payload="$(
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" -B -c '
import json, sys, time
from decimal import Decimal
from tier0_sota.engine import (
    classify_us_equity_session_et,
    get_session_protection_profile,
    select_pooled_trailing_schedule,
)
sym, side, price_s, stop_s, natr_s, venue, vp = sys.argv[1:8]
now_ms = (int(time.time()) // 60) * 60_000
sess = classify_us_equity_session_et(now_ms * 1_000_000)
if sess == "CLOSED":
    raise SystemExit("Refused tv_stage: XNYS 24/5 market session is CLOSED")
natr = Decimal(str(natr_s))
sched, profiles = select_pooled_trailing_schedule(natr)
prof = get_session_protection_profile(sess, profiles)
out = {
    "schema_version": "tier0.tv-alert.v1",
    "symbol": sym,
    "ts_utc_ms": now_ms,
    "bar_confirmed": True,
    "side": side,
    "qty": 1,
    "venue": venue,
    "session": sess,
    "order_type": prof.order_mode,
    "trigger_price": float(price_s),
    "stop_price": float(stop_s),
    "limit_collar_bps": int(prof.limit_collar_bps),
    "trailing_schedule": sched,
    "natr_pct": float(natr),
    "auto_reverse": True,
    "auto_reentry": True,
    "reentry_cooldown_secs": 60,
    "strategy_id": "SignalExecutionStrategy",
    "semi_auto_confirmed": False,
    "script_kind": "indicator",
    "data_source": "tradingview_pine_v6",
}
if vp:
    out["venue_profile"] = vp
print(json.dumps(out))
' "$symbol" "$side" "$price" "$stop_price" "$natr_pct" "$venue" "$venue_profile"
  )" || return $?
  local args=(
    -B -m tier0_sota.tv.bridge
    --ingest-stdin
    --staged-path "${TIER0_PACK_DIR}/staged_tv_presets.json"
    --watchlist-path "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json"
    --venue "$venue"
  )
  if [[ -n "$live_flag" ]]; then
    args+=("$live_flag")
  fi
  local res
  res="$(printf '%s\n' "$payload" | TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" "${args[@]}")" || return $?
  printf '%s\n' "$res" | _tier0_copy_clipboard || {
    local rc=$?
    printf '[ERR] Copy failed. Preset staged in %s/staged_tv_presets.json.\n' "$TIER0_PACK_DIR" >&2
    return "$rc"
  }
  printf '%s\n' "$res"
  printf '[OK] Staged & copied to clipboard (qty=1, semi_auto_confirmed=false).\n'
}

tv_prune_stale() {
  local py
  py="$(_tier0_python)"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" \
    "$py" -B -m tier0_sota.tv.bridge \
      --prune-stale \
      --staged-path "${TIER0_PACK_DIR}/staged_tv_presets.json" \
      --manifest-dir "${TIER0_MANIFEST_DIR}"
}

tv_preset_setup() {
  local venue="ALPACA"
  local venue_profile="ALPACA_PAPER_1000"
  local max_stage="3"
  local prune_only="0"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --prune-only)
        prune_only="1"
        shift
        ;;
      --venue-profile)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] --venue-profile requires a profile name\n' >&2
          return 2
        fi
        venue_profile="$2"
        shift 2
        ;;
      --venue-profile=*)
        venue_profile="${1#*=}"
        shift
        ;;
      --max-stage)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] --max-stage requires an integer count\n' >&2
          return 2
        fi
        max_stage="$2"
        shift 2
        ;;
      --max-stage=*)
        max_stage="${1#*=}"
        shift
        ;;
      IBKR|ALPACA|ibkr|alpaca)
        venue="$(_tier0_upper "$1")" || return $?
        if [[ "$venue" == "IBKR" && "$venue_profile" == "ALPACA_PAPER_1000" ]]; then
          venue_profile="IBKR_PAPER_4002"
        fi
        shift
        ;;
      *)
        printf 'Usage: tv_preset_setup [ALPACA|IBKR] [--venue-profile <PROFILE>] [--max-stage <N>] [--prune-only]\n' >&2
        return 2
        ;;
    esac
  done
  if [[ "$prune_only" == "1" ]]; then
    tv_prune_stale
    return $?
  fi
  local py
  py="$(_tier0_python)"
  local args=(
    -B -m tier0_sota.tv.tickets
    --preset-setup
    --manifest-dir "${TIER0_MANIFEST_DIR}"
    --out-dir "${TIER0_PACK_DIR}"
    --venue "${venue}"
    --venue-profile "${venue_profile}"
    --max-stage "${max_stage}"
  )
  TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}" PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" "${args[@]}"
}

tv_audit() {
  local py
  py="$(_tier0_python)"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" -B -c "
import json, sys
from pathlib import Path
from tier0_sota.tv.bridge import load_tv_audit_summary
print(json.dumps(load_tv_audit_summary(Path(sys.argv[1])), indent=2))
" "${TIER0_PACK_DIR}/tv_half_auto_audit.duckdb"
}

_tier0_confirm_parse_and_resolve() {
  local caller_name="$1"
  local target="${2:-}"
  if [[ -z "$target" ]]; then
    printf 'Usage: %s <alert_id|SYMBOL> [--side BUY|SELL] [--refresh-quote] [--dry-run] [--qty 1]\n' "$caller_name" >&2
    return 2
  fi
  shift 2
  _CONF_QTY="1"
  _CONF_DRY_RUN="0"
  local side="BUY"
  local refresh_flag=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dry-run)
        _CONF_DRY_RUN="1"
        shift
        ;;
      --refresh-quote)
        refresh_flag="--refresh-quote"
        shift
        ;;
      --side)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] --side requires BUY or SELL\n' >&2
          return 2
        fi
        side="$(_tier0_upper "$2")" || return $?
        shift 2
        ;;
      --side=*)
        side="$(_tier0_upper "${1#*=}")" || return $?
        shift
        ;;
      --qty|--tv-qty)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] %s requires an integer quantity\n' "$1" >&2
          return 2
        fi
        _CONF_QTY="$2"
        shift 2
        ;;
      --qty=*|--tv-qty=*)
        _CONF_QTY="${1#*=}"
        shift
        ;;
      *)
        printf '[ERR] Unknown option for %s: %s\n' "$caller_name" "$1" >&2
        return 2
        ;;
    esac
  done
  _CONF_ALERT_ID="$target"
  if ! _tier0_is_alert_id "$_CONF_ALERT_ID"; then
    target="$(_tier0_upper "$target")" || return $?
    local resolve_args=(
      python -B -m tier0_sota.tv.bridge
      --resolve-symbol "$target"
      --side "$side"
      --staged-path "${TIER0_PACK_DIR}/staged_tv_presets.json"
      --watchlist-path "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json"
      --venue ALPACA
      --print-alert-id
    )
    if [[ -n "$refresh_flag" ]]; then
      resolve_args+=("$refresh_flag")
    fi
    _CONF_ALERT_ID="$(_tier0_fnox_paper_run "${resolve_args[@]}")"
  fi
}

tv_confirm_paper() {
  _tier0_confirm_parse_and_resolve "tv-confirm-paper" "$@" || return $?
  local key_file="${FNOX_AGE_KEY_FILE:-${HOME}/.config/fnox/age.txt}"
  if ! command -v fnox >/dev/null 2>&1; then
    printf '[ERR] fnox is required for tv-confirm-paper (--profile paper)\n' >&2
    return 1
  fi
  if [[ ! -f "$key_file" ]]; then
    printf '[ERR] Missing fnox paper age key: %s\n' "$key_file" >&2
    return 1
  fi
  local uv_env=""
  if [[ ! -x "${TIER0_REPO_ROOT}/.venv/bin/python" && -x "${HOME}/noesis/.venv/bin/python" ]]; then
    uv_env="${HOME}/noesis/.venv"
  fi
  local runner_args=(
    --manifest-dir "${TIER0_MANIFEST_DIR}"
    --confirm-tv-alert "$_CONF_ALERT_ID"
    --tv-qty "$_CONF_QTY"
  )
  if [[ "$_CONF_DRY_RUN" == "1" ]]; then
    runner_args+=(--dry-run)
  fi
  local run_env=(
    FNOX_AGE_KEY_FILE="$key_file"
    PYTHONDONTWRITEBYTECODE=1
    PYTHONPATH="${TIER0_REPO_ROOT}/src"
    TIER0_DATA_ROOT="${TIER0_DATA_ROOT}"
    TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"
  )
  if [[ -n "$uv_env" ]]; then
    run_env+=(UV_PROJECT_ENVIRONMENT="$uv_env")
  fi
  (
    cd "${TIER0_REPO_ROOT}"
    env "${run_env[@]}" \
      fnox exec --profile paper -- uv run --no-sync python -m tier0_sota.live.runner "${runner_args[@]}"
  )
}

tv_confirm_live() {
  _tier0_confirm_parse_and_resolve "tv-confirm-live" "$@" || return $?
  local confirm_args=(--tv-qty "$_CONF_QTY")
  if [[ "$_CONF_DRY_RUN" == "1" ]]; then
    confirm_args+=(--dry-run)
  fi
  (
    cd "${TIER0_REPO_ROOT}"
    TIER0_DATA_ROOT="${TIER0_DATA_ROOT}" just tv-confirm-live "$_CONF_ALERT_ID" "${confirm_args[@]}"
  )
}

tv_portals() {
  _tier0_validate_portal_endpoints || return $?
  printf 'FINOS Workspace : %s\n' "${TIER0_FINOS_URL}"
  printf 'OpenBB Widgets  : http://127.0.0.1:%s/widgets.json\n' "${TIER0_OPENBB_PORT}"
  printf 'Grafana         : http://127.0.0.1:%s/\n' "${TIER0_GRAFANA_PORT}"
  printf 'Dagster         : http://127.0.0.1:%s/\n' "${TIER0_DAGSTER_PORT}"
  printf 'DuckDB SQL UI   : http://127.0.0.1:%s/\n' "${TIER0_DUCKDB_UI_PORT}"
  printf 'Caddy TV Pack   : http://127.0.0.1:%s/tv_sota_pack/\n' "${TIER0_CADDY_PACK_PORT}"
  printf 'WSL Marimo      : http://127.0.0.1:%s/\n' "${TIER0_WSL_MARIMO_PORT}"
  printf 'Operate Cockpit : %s\n' "${TIER0_FINOS_URL}"
}

tv_alerts() {
  local venue="IBKR"
  local stage_top=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --stage-first-hint-top|--stage-top)
        if [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]]; then
          stage_top="$2"
          shift 2
        else
          stage_top="5"
          shift
        fi
        ;;
      IBKR|ALPACA|ibkr|alpaca)
        venue="$(_tier0_upper "$1")" || return $?
        shift
        ;;
      *)
        printf 'Usage: tv_alerts [IBKR|ALPACA] [--stage-first-hint-top [N]]\n' >&2
        return 2
        ;;
    esac
  done
  local py
  py="$(_tier0_python)"
  if [[ -n "$stage_top" ]]; then
    TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}" PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH="${TIER0_REPO_ROOT}/src" \
      "$py" -B -m tier0_sota.tv.bridge \
      --stage-first-hint-top "$stage_top" \
      --staged-path "${TIER0_PACK_DIR}/staged_tv_presets.json" \
      --watchlist-path "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json" \
      --venue "$venue"
    return $?
  fi
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" -B -c "
import json, sys
from pathlib import Path
from tier0_sota.tv.bridge import load_tv_audit_summary

staged_path = Path(sys.argv[1])
audit_path = Path(sys.argv[2])
presets = []
if staged_path.is_file():
    doc = json.loads(staged_path.read_text(encoding='utf-8'))
    presets = doc.get('presets', []) if isinstance(doc, dict) else []
print(json.dumps({
    'staged_path': str(staged_path),
    'staged_count': len(presets),
    'semi_auto_confirmed': False,
    'alerts': [
        {
            'alert_id': p.get('alert_id'),
            'symbol': p.get('symbol'),
            'side': p.get('side'),
            'session': p.get('session'),
            'setup_archetype': p.get('setup_archetype'),
            'calibrated_category': p.get('calibrated_category'),
            'trigger_price': p.get('trigger_price'),
            'stop_price': p.get('stop_price'),
            'qty': p.get('qty'),
            'semi_auto_confirmed': p.get('semi_auto_confirmed'),
        }
        for p in presets[:25]
    ],
    'audit': load_tv_audit_summary(audit_path),
}, indent=2))
" "${TIER0_PACK_DIR}/staged_tv_presets.json" "${TIER0_PACK_DIR}/tv_half_auto_audit.duckdb"
}

tv_screener() {
  local top_n="10"
  local stage_top="0"
  local venue="IBKR"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --top)
        if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ ]]; then
          printf '[ERR] --top requires an integer\n' >&2
          return 2
        fi
        top_n="$2"
        shift 2
        ;;
      --stage-top)
        stage_top="1"
        shift
        ;;
      IBKR|ALPACA|ibkr|alpaca)
        venue="$(_tier0_upper "$1")" || return $?
        shift
        ;;
      *)
        printf 'Usage: tv_screener [--top N] [--stage-top] [IBKR|ALPACA]\n' >&2
        return 2
        ;;
    esac
  done
  local py
  py="$(_tier0_python)"
  if [[ "$stage_top" == "1" ]]; then
    TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}" PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH="${TIER0_REPO_ROOT}/src" \
      "$py" -B -m tier0_sota.tv.bridge \
      --stage-first-hint-top "$top_n" \
      --staged-path "${TIER0_PACK_DIR}/staged_tv_presets.json" \
      --watchlist-path "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json" \
      --venue "$venue"
    return $?
  fi
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" -B -c "
import json, sys
from pathlib import Path
from tier0_sota.tv.bridge import _extract_first_hint_candidates, _first_hint_rank_score

movers_path = Path(sys.argv[1])
top_n = int(sys.argv[2])
doc = json.loads(movers_path.read_text(encoding='utf-8')) if movers_path.is_file() else {}
cands = _extract_first_hint_candidates(doc)[:top_n]
print(json.dumps({
    'movers_manifest': str(movers_path),
    'native_pine_screener_plots': [
        'T0_TA14_EARLY_TURN_SIG',
        'T0_TA14_VOL_DELTA',
        'T0_TA14_RVOL_BURST',
        'T0_TA14_VWAP_Z_DIST',
        'T0_TA14_TRACK_BADGE',
    ],
    'candidate_count': len(cands),
    'candidates': [
        {
            'symbol': c.get('symbol'),
            'side': c.get('side', 'BUY'),
            'last_price': c.get('last_price'),
            'rvol': c.get('rvol_normalized', c.get('rvol')),
            'vol_buildup_ratio': c.get('vol_buildup_ratio'),
            'hidden_volume_ratio': c.get('hidden_volume_ratio'),
            'calibrated_category': c.get('calibrated_category', c.get('potential_category')),
            'rank_score': round(_first_hint_rank_score(c), 3),
        }
        for c in cands
    ],
}, indent=2))
" "${TIER0_MANIFEST_DIR}/live_whole_market_movers_manifest.json" "$top_n"
}

tv_convergence() {
  local py
  py="$(_tier0_python)"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${TIER0_REPO_ROOT}/src" "$py" -B -c "
import hashlib, json, re, shutil, sys
from pathlib import Path

repo = Path(sys.argv[1])
scripts = [
    'pure_upstream/tier0_pure_upstream_sota_24x5.pine',
]
legacy_present = [
    p.relative_to(repo / 'pine').as_posix()
    for p in sorted((repo / 'pine').rglob('*.pine'))
    if p.relative_to(repo / 'pine').as_posix() not in scripts
]
report = []
all_ok = len(legacy_present) == 0
for name in scripts:
    p = repo / 'pine' / name
    txt = p.read_text(encoding='utf-8') if p.is_file() else ''
    v6 = txt.startswith('//@version=6')
    official_import = bool(re.search(r'^import\s+(?:TradingView|PineCoders)/', txt, re.M))
    no_lookahead_on = 'barmerge.lookahead_on' not in txt
    causal_sec = 'barmerge.gaps_off' in txt and 'barmerge.lookahead_off' in txt
    is_conf = 'barstate.isconfirmed' in txt
    ok = bool(txt) and v6 and official_import and no_lookahead_on and causal_sec and is_conf
    all_ok = all_ok and ok
    report.append({
        'script': name,
        'sha256': hashlib.sha256(txt.encode('utf-8')).hexdigest()[:16] if txt else None,
        'v6': v6,
        'official_import': official_import,
        'causal_non_repainting': no_lookahead_on and causal_sec and is_conf,
        'has_ta14_screener': 'T0_TA14_EARLY_TURN_SIG' in txt,
        'ok': ok,
    })
print(json.dumps({
    'ok': all_ok,
    'uvx_available': shutil.which('uvx') is not None,
    'pinescript_mcp_pinned': 'pinescript-mcp==0.7.7',
    'legacy_monoliths_present': legacy_present,
    'scripts': report,
}, indent=2))
sys.exit(0 if all_ok else 1)
" "${TIER0_REPO_ROOT}"
}

tv_land() {
  tv_tickets "$@" || return $?
  tv_sync_pine || return $?
  tv_copy_pure_upstream || return $?
  printf '[TV-LAND] 3-Click TradingView Landing Checklist (display-only, qty=1, semi_auto_confirmed=false):\n'
  printf '  1. Pine Editor Ctrl+V -> Save (pure_upstream/tier0_pure_upstream_sota_24x5.pine is on clipboard; NOT the watchlist path)\n'
  printf '  2. Institutional 2-Pane: Pane 0 (VWAP, Right SVP<=20%%, Vol, T0_PURE_UPSTREAM card/vwap off) + Pane 1 (Volume delta ONLY; Technicals/RelVol DataWindow-only)\n'
  printf '  3. Obtain the private governed display pair and verify both receipts before import.\n'
  printf '  4. Optional: tv_copy_pure_upstream | tv_presets | tv_handles | tv_ingest_clip | tv_stage | tv_confirm_paper <alert_id> --dry-run\n'
}

tv_e2e() {
  local venue="ALPACA"
  local venue_profile=""
  local TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"
  export TIER0_ALPACA_RPM
  local skip_live_scan="0"
  local skip_tests="0"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --skip-live-scan)
        skip_live_scan="1"
        shift
        ;;
      --skip-tests)
        skip_tests="1"
        shift
        ;;
      --venue-profile)
        if [[ $# -lt 2 ]]; then
          printf '[ERR] --venue-profile requires a profile name\n' >&2
          return 2
        fi
        venue_profile="$2"
        shift 2
        ;;
      --venue-profile=*)
        venue_profile="${1#*=}"
        shift
        ;;
      IBKR|ALPACA|ibkr|alpaca)
        venue="$(_tier0_upper "$1")" || return $?
        shift
        ;;
      *)
        printf 'Usage: tv_e2e [ALPACA|IBKR] [--venue-profile <PROFILE>] [--skip-live-scan] [--skip-tests]\n' >&2
        return 2
        ;;
    esac
  done
  case "${venue_profile:-${TIER0_VENUE_PROFILE:-}}" in
    ALPACA_PAPER_200) TIER0_ALPACA_RPM=200 ;;
    ALPACA_PAPER_1000) TIER0_ALPACA_RPM=1000 ;;
  esac
  case "$TIER0_ALPACA_RPM" in
    ALPACA_PAPER_200) TIER0_ALPACA_RPM=200 ;;
    ALPACA_PAPER_1000) TIER0_ALPACA_RPM=1000 ;;
    200|1000) ;;
    *) printf '[ERR] Invalid paper RPM profile\n' >&2; return 2 ;;
  esac
  local py
  py="$(_tier0_python)"
  local key_file="${FNOX_AGE_KEY_FILE:-${HOME}/.config/fnox/age.txt}"
  if [[ "$skip_live_scan" == "0" && -f "$key_file" ]] && command -v fnox >/dev/null 2>&1; then
    local uv_env=""
    if [[ ! -x "${TIER0_REPO_ROOT}/.venv/bin/python" && -x "${HOME}/noesis/.venv/bin/python" ]]; then
      uv_env="${HOME}/noesis/.venv"
    fi
    local scan_env=(
      FNOX_AGE_KEY_FILE="$key_file"
      PYTHONDONTWRITEBYTECODE=1
      PYTHONPATH="${TIER0_REPO_ROOT}/src"
      TIER0_DATA_ROOT="${TIER0_DATA_ROOT}"
      TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"
    )
    if [[ -n "$uv_env" ]]; then
      scan_env+=(UV_PROJECT_ENVIRONMENT="$uv_env")
    fi
    printf '[TV-E2E] Running authenticated Paper Farm observation scan (--profile paper)...\n'
    (
      cd "${TIER0_REPO_ROOT}"
      env "${scan_env[@]}" \
        fnox exec --profile paper -- uv run --no-sync python -m tier0_sota.live.runner \
          --observe --manifest-dir "${TIER0_MANIFEST_DIR}"
    ) || { printf '[VERDICT: FAILED] Paper observation scan failed.\n' >&2; return 1; }
  else
    skip_live_scan=1
  fi
  local ticket_args=("$venue")
  if [[ -n "$venue_profile" ]]; then
    ticket_args+=(--venue-profile "$venue_profile")
  fi
  tv_tickets "${ticket_args[@]}" >/dev/null
  tv_sync_pine
  tv_handles --venue-profile "ALPACA_PAPER_${TIER0_ALPACA_RPM}" >/dev/null
  tv_audit >/dev/null
  if [[ "$skip_tests" == "0" ]]; then
    (
      cd "${TIER0_REPO_ROOT}"
      "$py" -m ruff check src/tier0_sota/tv tests/test_tv_automation.py
      "$py" -m ty check src/tier0_sota/tv tests/test_tv_automation.py
      "$py" -m pytest -q tests/test_tv_automation.py
    )
  fi
  if [[ "$skip_tests" == 1 || "$skip_live_scan" == 1 ]]; then
    printf '[VERDICT: INCOMPLETE] scan_skipped=%s tests_skipped=%s Alpaca RPM=%s\n' "$skip_live_scan" "$skip_tests" "$TIER0_ALPACA_RPM"
    return 1
  fi
  printf '[VERDICT: PASS] Paper scan, tickets, handles, Pine parity and tests verified. Alpaca RPM=%s\n' "$TIER0_ALPACA_RPM"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  cmd="${1:-land}"
  shift || true
  case "$cmd" in
    land) tv_land "$@" ;;
    tickets) tv_tickets "$@" ;;
    presets) tv_presets "$@" ;;
    layout|tv-layout) tv_layout "$@" ;;
    watchlist-payload|tv-watchlist-payload) tv_watchlist_payload "$@" ;;
    mcp-status|tv-mcp-status) tv_mcp_status ;;
    pine-ci|tv-pine-ci) tv_pine_ci ;;
    handles|tv-handles) tv_handles "$@" ;;
    sync-pine) tv_sync_pine "$@" ;;
    copy-pure-upstream) tv_copy_pure_upstream ;;
    watchlist|copy-watchlist) tv_copy_watchlist "$@" ;;
    landscape-watchlist|copy-landscape-watchlist) tv_copy_landscape_watchlist "$@" ;;
    high-liq-watchlist|copy-high-liq-watchlist) tv_copy_high_liq_watchlist "$@" ;;
    ingest) tv_ingest "$@" ;;
    ingest-clip|tv-ingest-clip) tv_ingest_clip "$@" ;;
    quote|tv-quote) tv_quote "$@" ;;
    stage|tv-stage) tv_stage "$@" ;;
    preset-setup|tv-preset-setup) tv_preset_setup "$@" ;;
    prune-stale|tv-prune-stale) tv_prune_stale "$@" ;;
    confirm-paper|tv-confirm-paper) tv_confirm_paper "$@" ;;
    confirm-live|tv-confirm-live) tv_confirm_live "$@" ;;
    alerts|tv-alerts) tv_alerts "$@" ;;
    screener|tv-screener) tv_screener "$@" ;;
    convergence|tv-convergence) tv_convergence "$@" ;;
    audit) tv_audit ;;
    portals) tv_portals ;;
    e2e) tv_e2e "$@" ;;
    *)
      printf 'Usage: %s {land|tickets|presets|layout|watchlist-payload|mcp-status|pine-ci|handles|sync-pine|copy-pure-upstream|watchlist|landscape-watchlist|high-liq-watchlist|ingest|ingest-clip|quote|stage|preset-setup|prune-stale|confirm-paper|tv-confirm-paper|confirm-live|tv-confirm-live|alerts|screener|convergence|audit|portals|e2e}\n' "$0" >&2
      exit 2
      ;;
  esac
fi
