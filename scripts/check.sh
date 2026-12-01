#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR_LOG="$(cd "$(dirname "$0")" && pwd -L)"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
cd "$REPO_ROOT"
export PYTHONDONTWRITEBYTECODE=1

norm_path() {
  local p="$1"
  [[ -n "$p" ]] || return 0
  if command -v realpath >/dev/null 2>&1; then
    realpath -m -- "$p" 2>/dev/null && return 0
  fi
  if command -v readlink >/dev/null 2>&1; then
    readlink -m -- "$p" 2>/dev/null && return 0
  fi
  if [[ -d "$p" ]]; then
    (cd -- "$p" 2>/dev/null && pwd -P) && return 0
  fi
  printf '%s\n' "${p%/}"
}

venv_is_complete_posix() {
  local dir="$1"
  local tool
  for tool in python pytest ruff ty deptry ast-grep zensical; do
    if [[ ! -x "${dir}/bin/${tool}" ]]; then
      return 1
    fi
  done
  return 0
}

venv_is_complete_windows() {
  local dir="$1"
  local tool
  for tool in python.exe pytest.exe ruff.exe ty.exe deptry.exe ast-grep.exe zensical.exe; do
    if [[ ! -x "${dir}/Scripts/${tool}" ]]; then
      return 1
    fi
  done
  return 0
}

norm_logical() {
  local p="$1"
  [[ -n "$p" ]] || return 0
  local lex=""
  if command -v realpath >/dev/null 2>&1; then
    lex="$(realpath -s -m -- "$p" 2>/dev/null || true)"
  fi
  if [[ -z "$lex" ]]; then
    lex="${p%/}"
  fi
  local base="${lex##*/}"
  local parent="${lex%/*}"
  if [[ "$parent" == "$lex" || -z "$parent" ]]; then
    printf '%s\n' "$lex"
    return 0
  fi
  local parent_real
  parent_real="$(norm_path "$parent")"
  printf '%s/%s\n' "${parent_real%/}" "$base"
}

_is_win_abs() {
  case "$1" in
    [A-Za-z]:\\*|[A-Za-z]:/*|\\\\*) return 0 ;;
    *) return 1 ;;
  esac
}

win_abs_path() {
  local src="$1"
  local out=""
  if _is_win_abs "$src"; then
    printf '%s\n' "$src"
    return 0
  fi
  if command -v cygpath >/dev/null 2>&1; then
    if out="$(cygpath -w "$src" 2>/dev/null)" && _is_win_abs "$out"; then
      printf '%s\n' "$out"
      return 0
    fi
  fi
  if command -v wslpath >/dev/null 2>&1; then
    if out="$(wslpath -w "$src" 2>/dev/null)" && _is_win_abs "$out"; then
      printf '%s\n' "$out"
      return 0
    fi
  elif [[ -x "/usr/bin/wslpath" ]]; then
    if out="$(/usr/bin/wslpath -w "$src" 2>/dev/null)" && _is_win_abs "$out"; then
      printf '%s\n' "$out"
      return 0
    fi
  fi
  return 1
}

sanitize_linux_uv_env() {
  local repo_real="$1"
  local raw_env="$2"
  local home_real="$3"
  local is_prod="$4"
  local prod_mnt_phys="$5"
  local prod_home_phys="$6"
  [[ -n "$raw_env" ]] || return 0

  local log_env phys_env
  log_env="$(norm_logical "$raw_env")"
  phys_env="$(norm_path "$raw_env")"
  [[ -n "$phys_env" ]] || return 0

  if [[ "$is_prod" -eq 1 ]]; then
    printf '%s\n' "$phys_env"
    return 0
  fi

  local prod_home_log="${home_real:+${home_real}/noesis/.venv}"
  local prod_home_venv_phys=""
  if [[ -n "$prod_home_log" ]]; then
    prod_home_venv_phys="$(norm_path "$prod_home_log")"
  fi
  local prod_mnt_log="/mnt/z/noesis/.venv"
  local prod_mnt_venv_phys
  prod_mnt_venv_phys="$(norm_path "$prod_mnt_log")"
  local prod_mnt_target_venv="${prod_mnt_phys:+${prod_mnt_phys}/.venv}"
  local prod_mnt_target_venv_phys=""
  if [[ -n "$prod_mnt_target_venv" ]]; then
    prod_mnt_target_venv_phys="$(norm_path "$prod_mnt_target_venv")"
  fi
  local cache_root_log="${home_real:+${home_real}/.cache/noesis-venvs}"
  local cache_root_phys=""
  if [[ -n "$cache_root_log" ]]; then
    cache_root_phys="$(norm_path "$cache_root_log")"
  fi

  local cand env_parent env_parent_real
  for cand in "$log_env" "$phys_env"; do
    [[ -n "$cand" ]] || continue
    if [[ -n "$prod_home_log" && ( "$cand" == "$prod_home_log" || "$cand" == "$prod_home_venv_phys" ) ]]; then
      return 0
    fi
    if [[ "$cand" == "$prod_mnt_log" || "$cand" == "$prod_mnt_venv_phys" ]]; then
      return 0
    fi
    if [[ -n "$prod_mnt_target_venv" && ( "$cand" == "$prod_mnt_target_venv" || "$cand" == "$prod_mnt_target_venv_phys" ) ]]; then
      return 0
    fi
    if [[ -n "$cache_root_log" && ( "$cand" == "${cache_root_log}/"* || "$cand" == "${cache_root_phys}/"* ) ]]; then
      return 0
    fi
    if [[ "$cand" == */.venv ]]; then
      env_parent="${cand%/.venv}"
      env_parent_real="$(norm_path "$env_parent")"
      if [[ "$env_parent_real" != "$repo_real" ]]; then
        if [[ -e "${env_parent_real}/.git" || "$env_parent_real" == */workspaces/noesis/* || "$env_parent_real" == "/mnt/z/noesis" || ( -n "$prod_mnt_phys" && "$env_parent_real" == "$prod_mnt_phys" ) || ( -n "$home_real" && "$env_parent_real" == "${home_real}/noesis" ) || ( -n "$prod_home_phys" && "$env_parent_real" == "$prod_home_phys" ) ]]; then
          return 0
        fi
      fi
    fi
  done
  printf '%s\n' "$phys_env"
}

OS_NAME="$(uname -s 2>/dev/null || true)"
REPO_LOG="$(norm_logical "${SCRIPT_DIR_LOG}/..")"
REPO_REAL="$(norm_path "$REPO_ROOT")"
HOME_REAL="$(norm_path "${HOME:-}")"
PROD_MNT_LOG="/mnt/z/noesis"
PROD_MNT_PHYS="$(norm_path "$PROD_MNT_LOG")"
PROD_HOME_LOG="${HOME_REAL:+${HOME_REAL}/noesis}"
PROD_HOME_PHYS=""
if [[ -n "$PROD_HOME_LOG" ]]; then
  PROD_HOME_PHYS="$(norm_path "$PROD_HOME_LOG")"
fi
IS_PROD_CHECKOUT=0
for _rc in "$REPO_LOG" "$REPO_REAL"; do
  [[ -n "$_rc" ]] || continue
  if [[ "$_rc" == "$PROD_MNT_LOG" || "$_rc" == "$PROD_MNT_PHYS" ]]; then
    IS_PROD_CHECKOUT=1
    break
  fi
  if [[ -n "$PROD_HOME_LOG" && ( "$_rc" == "$PROD_HOME_LOG" || "$_rc" == "$PROD_HOME_PHYS" ) ]]; then
    IS_PROD_CHECKOUT=1
    break
  fi
done

RESOLVED_VENV=""
SAFE_LINUX_ENV=""
SAFE_LINUX_VENV=""
if [[ "$OS_NAME" == "Linux" ]]; then
  SAFE_LINUX_ENV="$(sanitize_linux_uv_env "$REPO_REAL" "${UV_PROJECT_ENVIRONMENT:-}" "$HOME_REAL" "$IS_PROD_CHECKOUT" "$PROD_MNT_PHYS" "$PROD_HOME_PHYS")"
  SAFE_LINUX_VENV="$(sanitize_linux_uv_env "$REPO_REAL" "${VIRTUAL_ENV:-}" "$HOME_REAL" "$IS_PROD_CHECKOUT" "$PROD_MNT_PHYS" "$PROD_HOME_PHYS")"
  if [[ "$IS_PROD_CHECKOUT" -eq 1 ]]; then
    if [[ -n "$SAFE_LINUX_ENV" ]]; then
      RESOLVED_VENV="$SAFE_LINUX_ENV"
    elif [[ -n "$HOME_REAL" ]]; then
      RESOLVED_VENV="${HOME_REAL}/noesis/.venv"
    fi
  elif [[ -f "${SCRIPT_DIR}/bootstrap_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/bootstrap_env.sh"
    RESOLVED_VENV="$(resolve_wsl_uv_project_env "$REPO_REAL" "$SAFE_LINUX_ENV" "${HOME:-}")"
    RESOLVED_VENV="$(norm_path "$RESOLVED_VENV")"
  fi
fi

IS_WIN_BASH=0
case "$OS_NAME" in
  MINGW*|MSYS*|CYGWIN*) IS_WIN_BASH=1 ;;
esac

PY=""
BIN_DIR=""
VENV_DIR=""
TOOL_EXT=""

if [[ "$IS_WIN_BASH" -eq 1 ]]; then
  WIN_CANDIDATES=()
  for raw_ext in "${UV_PROJECT_ENVIRONMENT:-}" "${VIRTUAL_ENV:-}"; do
    if [[ -n "$raw_ext" ]]; then
      norm_ext="$(norm_path "$raw_ext")"
      if [[ -n "$norm_ext" && "$norm_ext" != "${REPO_REAL}/.venv" ]]; then
        WIN_CANDIDATES+=("$norm_ext")
      fi
    fi
  done
  WIN_CANDIDATES+=("${REPO_REAL}/.venv")
  for cand in "${WIN_CANDIDATES[@]}"; do
    if [[ -n "$cand" ]] && venv_is_complete_windows "$cand"; then
      VENV_DIR="$cand"
      BIN_DIR="${cand}/Scripts"
      PY="${BIN_DIR}/python.exe"
      TOOL_EXT=".exe"
      break
    elif [[ -n "$cand" ]] && venv_is_complete_posix "$cand"; then
      VENV_DIR="$cand"
      BIN_DIR="${cand}/bin"
      PY="${BIN_DIR}/python"
      TOOL_EXT=""
      break
    fi
  done
else
  CANDIDATES=()
  if [[ -n "$RESOLVED_VENV" ]]; then
    CANDIDATES+=("$RESOLVED_VENV")
  fi
  if [[ -n "$SAFE_LINUX_VENV" && "$SAFE_LINUX_VENV" != "$RESOLVED_VENV" && "$SAFE_LINUX_VENV" != "${REPO_REAL}/.venv" ]]; then
    CANDIDATES+=("$SAFE_LINUX_VENV")
  fi
  if [[ "$IS_PROD_CHECKOUT" -eq 1 && -n "$HOME_REAL" && "${HOME_REAL}/noesis/.venv" != "$RESOLVED_VENV" ]]; then
    CANDIDATES+=("${HOME_REAL}/noesis/.venv")
  fi
  if [[ "${REPO_REAL}/.venv" != "$RESOLVED_VENV" ]]; then
    CANDIDATES+=("${REPO_REAL}/.venv")
  fi
  if [[ "$OS_NAME" != "Linux" && -n "${UV_PROJECT_ENVIRONMENT:-}" ]]; then
    norm_ext="$(norm_path "$UV_PROJECT_ENVIRONMENT")"
    if [[ -n "$norm_ext" && "$norm_ext" != "$RESOLVED_VENV" && "$norm_ext" != "${REPO_REAL}/.venv" ]]; then
      CANDIDATES+=("$norm_ext")
    fi
  fi
  for cand in "${CANDIDATES[@]}"; do
    if [[ -n "$cand" ]] && venv_is_complete_posix "$cand"; then
      VENV_DIR="$cand"
      BIN_DIR="${cand}/bin"
      PY="${BIN_DIR}/python"
      TOOL_EXT=""
      break
    fi
  done
  if [[ -z "$PY" ]]; then
    for cand in "${CANDIDATES[@]}"; do
      if [[ -n "$cand" ]] && venv_is_complete_windows "$cand"; then
        VENV_DIR="$cand"
        BIN_DIR="${cand}/Scripts"
        PY="${BIN_DIR}/python.exe"
        TOOL_EXT=".exe"
        break
      fi
    done
  fi
fi

if [[ -z "$PY" ]]; then
  echo "Expected complete environment (python, pytest, ruff, ty, deptry, ast-grep, zensical) missing under ${RESOLVED_VENV:-$REPO_ROOT/.venv}; run: bash scripts/bootstrap_env.sh" >&2
  exit 1
fi
export PATH="${BIN_DIR}:${HOME}/.local/share/mise/shims:${HOME}/.local/bin:${PATH}"
export VIRTUAL_ENV="$VENV_DIR"
export UV_PROJECT_ENVIRONMENT="$VENV_DIR"
RUFF_BIN="${BIN_DIR}/ruff${TOOL_EXT}"
TY_BIN="${BIN_DIR}/ty${TOOL_EXT}"
DEPTRY_BIN="${BIN_DIR}/deptry${TOOL_EXT}"
AST_GREP_BIN="${BIN_DIR}/ast-grep${TOOL_EXT}"
ZENSICAL_BIN="${BIN_DIR}/zensical${TOOL_EXT}"
TY_PYTHON="$PY"
if [[ "$TOOL_EXT" == ".exe" ]]; then
  if [[ "$PY" == "${REPO_REAL}/"* ]]; then
    TY_PYTHON="${PY#"${REPO_REAL}"/}"
  else
    if ! TY_PYTHON="$(win_abs_path "$PY")"; then
      echo "Unable to translate Windows --python path for ty.exe from POSIX path: $PY (cygpath/wslpath unavailable or returned non-Windows path)" >&2
      exit 1
    fi
  fi
fi
AST_THREADS="${TIER0_AST_THREADS:-${RAYON_NUM_THREADS:-6}}"

CACHE_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/noesis"
export RUFF_CACHE_DIR="${RUFF_CACHE_DIR:-$CACHE_ROOT/ruff}"
export HYPOTHESIS_STORAGE_DIRECTORY="${HYPOTHESIS_STORAGE_DIRECTORY:-$CACHE_ROOT/hypothesis}"
PYTEST_CACHE_DIR="${PYTEST_CACHE_DIR:-$CACHE_ROOT/pytest}"

EXPECTED_RISK_SHA="ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
ACTUAL_RISK_SHA="$(sha256sum "src/tier0_sota/risk.py" | awk '{print $1}')"
if [[ "$ACTUAL_RISK_SHA" != "$EXPECTED_RISK_SHA" ]]; then
  echo "risk.py SHA-256 mismatch: $ACTUAL_RISK_SHA != $EXPECTED_RISK_SHA" >&2
  exit 1
fi
echo "[OK] risk.py SHA-256 = $ACTUAL_RISK_SHA"

mapfile -t SH_FILES < <(find scripts -type f -name '*.sh' | sort)
if [[ "${#SH_FILES[@]}" -gt 0 ]]; then
  for sf in "${SH_FILES[@]}"; do
    bash -n "$sf"
  done
  if command -v shellcheck >/dev/null 2>&1; then
    shellcheck "${SH_FILES[@]}"
    echo "[OK] shellcheck (${#SH_FILES[@]} scripts, 0 errors)"
  else
    echo "[OK] bash -n (${#SH_FILES[@]} scripts)"
  fi
fi

UV_LOCK_YFINANCE_MATCHES="$(grep -ic 'yfinance' uv.lock || true)"
if [[ "$UV_LOCK_YFINANCE_MATCHES" -ne 0 ]]; then
  echo "UV_LOCK_YFINANCE_MATCHES=$UV_LOCK_YFINANCE_MATCHES (expected 0)" >&2
  exit 1
fi
echo "[OK] UV_LOCK_YFINANCE_MATCHES=0"

if ! "$PY" - <<'PYEOF'
import re
from pathlib import Path

rx = re.compile(
    r"tier0" r"-quant(?!-falsification)|CLEAN" r" LIVE|sota-live-tv" r"-harness|"
    r"sota_compounding_1000rpm" r"_harness|RTX " r"4090"
)
roots = [
    Path("pyproject.toml"),
    Path("ARCHITECTURE_MANIFEST.json"),
    Path("SOTA_STARRED_AND_BEYOND_MANIFEST.json"),
]
for d in ("src", "docs", "evals", "scripts"):
    if Path(d).is_dir():
        roots.extend(p for p in Path(d).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
hits = [str(p) for p in roots if p.is_file() and rx.search(p.read_text(encoding="utf-8", errors="ignore"))]
if hits:
    raise SystemExit(f"Legacy references detected: {hits}")
PYEOF
then
  echo "Legacy references detected" >&2
  exit 1
fi
echo "[OK] LEGACY_MATCHES=0"

GATE_LOG_DIR="$(mktemp -d)"
trap 'rm -rf "$GATE_LOG_DIR"' EXIT

declare -a GATE_NAMES=()
declare -a GATE_PIDS=()

run_gate_bg() {
  local name="$1"
  shift
  GATE_NAMES+=("$name")
  "$@" >"$GATE_LOG_DIR/$name.log" 2>&1 &
  GATE_PIDS+=("$!")
}

run_gate_bg "ruff-format" "$RUFF_BIN" format --check src tests scripts evals
run_gate_bg "ruff-check" "$RUFF_BIN" check .
run_gate_bg "ty-check" "$TY_BIN" check --python "$TY_PYTHON"
run_gate_bg "deptry" "$DEPTRY_BIN" .
run_gate_bg "ast-grep" "$AST_GREP_BIN" scan --config sgconfig.yml --threads "$AST_THREADS"
run_gate_bg "manifest-check" "$PY" scripts/sync_manifest.py --check
run_gate_bg "z3" "$PY" evals/formal_risk_z3.py
run_gate_bg "mcp-smoke" "$PY" scripts/nautilus_mcp_server.py --smoke
if command -v gitleaks >/dev/null 2>&1; then
  run_gate_bg "gitleaks" env GOMAXPROCS=1 gitleaks detect --no-git --source "$REPO_ROOT" --config "$REPO_ROOT/.gitleaks.toml" --no-banner
fi

GATE_FAILED=0
for i in "${!GATE_NAMES[@]}"; do
  name="${GATE_NAMES[$i]}"
  if ! wait "${GATE_PIDS[$i]}"; then
    echo "=== FAILED GATE: $name ===" >&2
    cat "$GATE_LOG_DIR/$name.log" >&2
    GATE_FAILED=1
  fi
done
if [[ "$GATE_FAILED" -ne 0 ]]; then
  exit 1
fi
echo "[OK] parallel static/security/smoke gates (${#GATE_NAMES[@]}/${#GATE_NAMES[@]})"

"$ZENSICAL_BIN" build --clean --strict
echo "[OK] zensical build --clean --strict"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 TOKIO_WORKER_THREADS=1 DOTNET_PROCESSOR_COUNT=1 POWERSHELL_TELEMETRY_OPTOUT=1
export TIER0_DUCKDB_THREADS=1 TIER0_LGBM_THREADS=1 TIER0_CATBOOST_THREAD_COUNT=1
unset INSPECT_LOG_DIR
export TMPDIR=/tmp
renice -n 5 $$ >/dev/null 2>&1 || true
if [[ "${TIER0_COMPUTE_MODE:-}" == "multi" && -z "${TIER0_PYTEST_MAXPROCESSES:-}" ]]; then
  export TIER0_PYTEST_MAXPROCESSES=8
fi
"$PY" -m pytest -n auto --maxprocesses="${TIER0_PYTEST_MAXPROCESSES:-16}" --dist worksteal -q -o "cache_dir=$PYTEST_CACHE_DIR"

echo "[CHECK-SH VERDICT: PASS]"
