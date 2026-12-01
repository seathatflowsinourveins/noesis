#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
cd "$REPO_ROOT"
export PYTHONDONTWRITEBYTECODE=1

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

OS_NAME="$(uname -s 2>/dev/null || true)"
RESOLVED_VENV=""
if [[ "$OS_NAME" == "Linux" ]]; then
  if [[ -f "${SCRIPT_DIR}/bootstrap_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/bootstrap_env.sh"
    RESOLVED_VENV="$(resolve_wsl_uv_project_env "$REPO_ROOT" "${UV_PROJECT_ENVIRONMENT:-}" "${HOME:-}")"
  elif [[ "$REPO_ROOT" == "/mnt/z/noesis" || "$REPO_ROOT" == "${HOME:-}/noesis" ]]; then
    RESOLVED_VENV="${HOME:-}/noesis/.venv"
  fi
fi

CANDIDATES=()
if [[ -n "$RESOLVED_VENV" ]]; then
  CANDIDATES+=("$RESOLVED_VENV")
fi
if [[ "$REPO_ROOT/.venv" != "$RESOLVED_VENV" ]]; then
  CANDIDATES+=("$REPO_ROOT/.venv")
fi
if [[ "$OS_NAME" != "Linux" && -n "${UV_PROJECT_ENVIRONMENT:-}" ]]; then
  if [[ "$UV_PROJECT_ENVIRONMENT" != "$RESOLVED_VENV" && "$UV_PROJECT_ENVIRONMENT" != "$REPO_ROOT/.venv" ]]; then
    CANDIDATES+=("$UV_PROJECT_ENVIRONMENT")
  fi
fi

PY=""
BIN_DIR=""
VENV_DIR=""
TOOL_EXT=""
for cand in "${CANDIDATES[@]}"; do
  if [[ -n "$cand" ]] && venv_is_complete_posix "$cand"; then
    VENV_DIR="$cand"
    BIN_DIR="$cand/bin"
    PY="$BIN_DIR/python"
    TOOL_EXT=""
    break
  fi
done
if [[ -z "$PY" ]] && venv_is_complete_windows "$REPO_ROOT/.venv"; then
  VENV_DIR="$REPO_ROOT/.venv"
  BIN_DIR="$REPO_ROOT/.venv/Scripts"
  PY="$BIN_DIR/python.exe"
  TOOL_EXT=".exe"
fi
if [[ -z "$PY" ]]; then
  echo "Expected complete environment (python, pytest, ruff, ty, deptry, ast-grep, zensical) missing under ${RESOLVED_VENV:-$REPO_ROOT/.venv}; run: bash scripts/bootstrap_env.sh" >&2
  exit 1
fi
export PATH="$BIN_DIR:$HOME/.local/share/mise/shims:$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$VENV_DIR"
export UV_PROJECT_ENVIRONMENT="$VENV_DIR"
RUFF_BIN="${BIN_DIR}/ruff${TOOL_EXT}"
TY_BIN="${BIN_DIR}/ty${TOOL_EXT}"
DEPTRY_BIN="${BIN_DIR}/deptry${TOOL_EXT}"
AST_GREP_BIN="${BIN_DIR}/ast-grep${TOOL_EXT}"
ZENSICAL_BIN="${BIN_DIR}/zensical${TOOL_EXT}"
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
run_gate_bg "ty-check" "$TY_BIN" check --python "$PY"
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
