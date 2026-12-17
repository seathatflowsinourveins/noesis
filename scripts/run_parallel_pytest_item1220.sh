#!/usr/bin/env bash
set -euo pipefail

# Item 1220 Bounded Parallel Pytest + Single-Process Mode B Timing Helper
#
# - Parallel mode (default): runs `pytest -n <4..8> --dist worksteal` on a validated
#   ext4 TMPDIR with 1-thread per-worker native caps (OMP/OPENBLAS/POLARS/RAYON/GOMAXPROCS/... = 1)
#   and nice +5, while refusing Mode B timing flags, argfiles, ini/config/basetemp overrides,
#   bundled short-option smuggling (`-xn16`, `-xo`, `-qc`, `-vvp xdist`), and env smuggling.
# - Mode B timing mode (`--timing` / `--mode-b-timing`): strictly enforces single-process
#   `TZ=UTC pytest -p no:xdist -p no:cacheprovider ...` on ext4 TMPDIR WITHOUT distorting
#   inherited native thread caps or process nice value so `.test_durations` /
#   `.github/test-durations-delta.xml` proofs are never distorted.
#
# Post-#430 1-line justfile wiring (kept disjoint from PR #430 for zero merge conflicts):
#   test-parallel *args: ; bash scripts/run_parallel_pytest_item1220.sh "$@"
#   test-timing *args:   ; bash scripts/run_parallel_pytest_item1220.sh --timing "$@"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"

MODE=""
WORKERS=""
EXPLICIT_WORKERS=0
TMPDIR_ARG=""
DRY_RUN=0
PYTEST_ARGS=()

fail_closed() {
  echo "FAIL-CLOSED: $1" >&2
  exit 2
}

usage() {
  cat <<'EOF'
Usage: scripts/run_parallel_pytest_item1220.sh [OPTIONS] [--] [PYTEST_ARGS...]

Options:
  --parallel             Run bounded parallel pytest (-n 4..8 --dist worksteal) [default]
  --timing, --mode-b-timing
                         Run strictly single-process Mode B timing (TZ=UTC -p no:xdist -p no:cacheprovider)
  --workers N, -w N      Parallel worker count (strictly integer 4..8; default 6)
  --tmpdir PATH          Explicit ext4 TMPDIR override (default: $HOME/.cache/noesis/tmp)
  --dry-run              Validate contract and emit JSON execution plan without running pytest
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --parallel)
      if [[ -n "$MODE" && "$MODE" != "parallel" ]]; then
        fail_closed "conflicting modes --parallel and --timing"
      fi
      MODE="parallel"
      shift
      ;;
    --timing|--mode-b-timing)
      if [[ -n "$MODE" && "$MODE" != "mode_b_timing" ]]; then
        fail_closed "conflicting modes --parallel and --timing"
      fi
      MODE="mode_b_timing"
      shift
      ;;
    --workers|-w)
      if [[ $# -lt 2 ]]; then
        fail_closed "missing value for $1"
      fi
      WORKERS="$2"
      EXPLICIT_WORKERS=1
      shift 2
      ;;
    --workers=*)
      WORKERS="${1#--workers=}"
      EXPLICIT_WORKERS=1
      shift
      ;;
    --tmpdir)
      if [[ $# -lt 2 ]]; then
        fail_closed "missing value for --tmpdir"
      fi
      TMPDIR_ARG="$2"
      shift 2
      ;;
    --tmpdir=*)
      TMPDIR_ARG="${1#--tmpdir=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        PYTEST_ARGS+=("$1")
        shift
      done
      break
      ;;
    *)
      PYTEST_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  MODE="parallel"
fi

if [[ "$MODE" == "mode_b_timing" && "$EXPLICIT_WORKERS" -eq 1 ]]; then
  fail_closed "--workers cannot be combined with single-process --timing mode"
fi

if [[ "$MODE" == "parallel" ]]; then
  if [[ -z "$WORKERS" ]]; then
    if [[ -n "${TIER0_PYTEST_WORKERS:-}" ]]; then
      WORKERS="${TIER0_PYTEST_WORKERS}"
    else
      WORKERS="6"
    fi
  fi
  if [[ ! "$WORKERS" =~ ^[1-9][0-9]{0,2}$ ]]; then
    fail_closed "parallel --workers must be a canonical integer in 4..8 (got '${WORKERS}')"
  fi
  if (( WORKERS < 4 || WORKERS > 8 )); then
    fail_closed "parallel --workers must stay strictly within 4..8 (got '${WORKERS}')"
  fi
fi

to_lower() {
  printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

check_plugin_spec() {
  local raw_tok="$1"
  local spec_lc="$2"
  if [[ "$MODE" == "parallel" ]]; then
    if [[ "$spec_lc" == *xdist* ]]; then
      fail_closed "plugin override '${raw_tok}' conflicts with bounded parallel xdist mode"
    fi
  else
    if [[ "$spec_lc" == *xdist* || "$spec_lc" == *cacheprovider* ]]; then
      fail_closed "plugin override '${raw_tok}' is forbidden in single-process Mode B --timing mode"
    fi
  fi
}

is_long_xdist_arg() {
  local tok_lc="$1"
  case "$tok_lc" in
    --numprocesses|--numprocesses=*|--maxprocesses|--maxprocesses=*|--dist|--dist=*|--tx|--tx=*|--px|--px=*|--boxed|--forked|--looponfail|--rsyncdir|--rsyncdir=*)
      return 0
      ;;
  esac
  return 1
}

is_timing_artifact_arg() {
  local tok_lc="$1"
  case "$tok_lc" in
    --store-durations|--durations-path|--durations-path=*|*test-durations-delta.xml*|*.test_durations*|--splits|--splits=*|--group|--group=*|--splitting-algorithm|--splitting-algorithm=*)
      return 0
      ;;
  esac
  return 1
}

is_smuggling_option_arg() {
  local tok_lc="$1"
  case "$tok_lc" in
    @*|--config-file|--config-file=*|--override-ini|--override-ini=*|--basetemp|--basetemp=*|--rootdir|--rootdir=*|--pyargs)
      return 0
      ;;
  esac
  return 1
}

resolve_canonical_path() {
  local target="$1"
  if command -v realpath >/dev/null 2>&1; then
    realpath -m -- "$target" 2>/dev/null && return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 -I -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$target" && return 0
  fi
  return 1
}

validate_in_repo_positional_path() {
  local raw_arg="$1"
  # Strip pytest nodeid suffix (e.g. tests/test_foo.py::test_bar) before resolving path.
  local path_part="${raw_arg%%::*}"
  local candidate="$path_part"
  if [[ "$candidate" != /* ]]; then
    candidate="${REPO_ROOT}/${candidate}"
  fi
  local resolved=""
  resolved="$(resolve_canonical_path "$candidate")" || fail_closed "unable to resolve pytest target path '${raw_arg}'"
  if [[ "$resolved" != "$REPO_ROOT" && "$resolved" != "${REPO_ROOT}/"* ]]; then
    fail_closed "out-of-repo pytest target '${raw_arg}' (resolved '${resolved}') is forbidden (prevents external ini/conftest smuggling)"
  fi
}

# Validate a list of pytest argv tokens faithfully against argparse short-option clustering,
# `--` end-of-options handling (pytest consider_preparse still scans raw argv for `-p` after `--`),
# long flags, argfiles, ini/config/basetemp overrides, and timing/xdist conflicts.
validate_pytest_token_stream() {
  local expect_plugin_val=0
  local skip_next_val=0
  local after_ddash=0
  local tok=""
  local tok_lc=""
  local cluster=""
  local i=0
  local ch=""
  local rest=""

  for tok in "$@"; do
    # Position-independent argfile guard: pytest/argparse expands @file in ANY argv position
    # before parsing options (even immediately after -k, -m, -r, -W, --junitxml, --rootdir, or --).
    if [[ "$tok" == @* ]]; then
      fail_closed "argfile '${tok}' is forbidden in any argument position; pass explicit flags"
    fi

    tok_lc="$(to_lower "$tok")"

    if [[ "$after_ddash" -eq 1 ]]; then
      # PytestPluginManager.consider_preparse scans raw argv for `-p*` even after `--`.
      if [[ "$tok" == -p* ]]; then
        fail_closed "plugin flag '${tok}' after '--' is forbidden (pytest preparse scans raw argv)"
      fi
      validate_in_repo_positional_path "$tok"
      continue
    fi

    if [[ "$expect_plugin_val" -eq 1 ]]; then
      expect_plugin_val=0
      check_plugin_spec "$tok" "$tok_lc"
      continue
    fi

    if [[ "$skip_next_val" -eq 1 ]]; then
      skip_next_val=0
      # Even inside a flag value (e.g. --junitxml <path>), reject Mode B timing paths in parallel mode,
      # and still guard raw `-p*` tokens because pytest preparse scans raw argv before argparse.
      if [[ "$tok" == -p* ]]; then
        fail_closed "plugin-like token '${tok}' in option value position is forbidden (pytest preparse scans raw argv)"
      fi
      if [[ "$MODE" == "parallel" ]] && is_timing_artifact_arg "$tok_lc"; then
        fail_closed "Mode B timing/duration artifact '${tok}' is forbidden in parallel mode; use --timing"
      fi
      continue
    fi

    if [[ "$tok" == "--" ]]; then
      after_ddash=1
      continue
    fi

    if is_smuggling_option_arg "$tok_lc"; then
      fail_closed "argfile/config/ini/basetemp override '${tok}' is forbidden; pass explicit validated pytest flags"
    fi

    if is_long_xdist_arg "$tok_lc"; then
      if [[ "$MODE" == "parallel" ]]; then
        fail_closed "manual xdist override '${tok}' is forbidden in parallel mode; use --workers 4..8"
      else
        fail_closed "xdist flag '${tok}' is forbidden in single-process Mode B --timing mode"
      fi
    fi

    if [[ "$MODE" == "parallel" ]] && is_timing_artifact_arg "$tok_lc"; then
      fail_closed "Mode B timing/duration flag '${tok}' is forbidden in parallel mode; use --timing"
    fi

    # Walk POSIX short-option clusters (e.g. -xn16, -xo, -qc, -vvp xdist, -rA, -rfE) just like argparse.
    if [[ "$tok" == -* && "$tok" != --* && "${#tok}" -gt 1 ]]; then
      cluster="${tok:1}"
      i=0
      while (( i < ${#cluster} )); do
        ch="${cluster:i:1}"
        rest="${cluster:i+1}"
        case "$ch" in
          n|d|f)
            if [[ "$MODE" == "parallel" ]]; then
              fail_closed "manual xdist/looponfail short flag '-${ch}' in '${tok}' is forbidden in parallel mode; use --workers 4..8"
            else
              fail_closed "xdist/looponfail short flag '-${ch}' in '${tok}' is forbidden in single-process Mode B --timing mode"
            fi
            ;;
          c|o)
            fail_closed "config/ini override short flag '-${ch}' in '${tok}' is forbidden; pass explicit validated pytest flags"
            ;;
          p)
            if [[ -z "$rest" ]]; then
              expect_plugin_val=1
            else
              rest="${rest#=}"
              check_plugin_spec "$tok" "$(to_lower "$rest")"
            fi
            break
            ;;
          k|m|r|W)
            # Standard pytest arg-taking short flags: remainder of cluster (e.g. -rA, -rfE) is its value.
            if [[ -z "$rest" ]]; then
              skip_next_val=1
            fi
            break
            ;;
          *)
            # No-arg short flag (-x, -q, -v, -s, -l, etc.): continue walking the cluster.
            ;;
        esac
        i=$(( i + 1 ))
      done
    elif [[ "$tok_lc" == "--junitxml" ]]; then
      skip_next_val=1
    elif [[ "$tok" != -* ]]; then
      validate_in_repo_positional_path "$tok"
    fi
  done

  if [[ "$expect_plugin_val" -eq 1 ]]; then
    fail_closed "dangling -p option without plugin name"
  fi
}

# Unconditionally scrub env smuggling channels so inherited profile or caller env variables
# (including PYTEST_ADDOPTS, PYTEST_PLUGINS, and UV_ENV_FILE) can never bypass mode guards.
unset PYTEST_ADDOPTS PYTEST_PLUGINS UV_ENV_FILE
if [[ "$MODE" == "mode_b_timing" ]]; then
  # Allowlist-safe scrub of all PYTHON* (except PYTHONDONTWRITEBYTECODE), COV*, and COVERAGE_*
  # knobs that can distort Mode B single-process timing receipts.
  while IFS= read -r _env_name; do
    case "$_env_name" in
      PYTHONDONTWRITEBYTECODE) ;;
      PYTHON*|COV*) unset "$_env_name" ;;
    esac
  done < <(compgen -e)
fi

if [[ "${#PYTEST_ARGS[@]}" -gt 0 ]]; then
  validate_pytest_token_stream "${PYTEST_ARGS[@]}"
fi

# Validate and provision ext4 TMPDIR fail-closed.
RAW_TMPDIR="${TMPDIR_ARG:-${TMPDIR:-}}"
if [[ -z "$RAW_TMPDIR" ]]; then
  if [[ -z "${HOME:-}" || "${HOME}" == "/" ]]; then
    fail_closed "HOME is unset or '/' and no --tmpdir/TMPDIR was supplied"
  fi
  RAW_TMPDIR="${HOME%/}/.cache/noesis/tmp"
fi

if [[ "$RAW_TMPDIR" != /* ]]; then
  fail_closed "TMPDIR must be an absolute path (got '${RAW_TMPDIR}')"
fi
if [[ "$RAW_TMPDIR" =~ [[:cntrl:]] || "$RAW_TMPDIR" != "${RAW_TMPDIR#"${RAW_TMPDIR%%[![:space:]]*}"}" || "$RAW_TMPDIR" != "${RAW_TMPDIR%"${RAW_TMPDIR##*[![:space:]]}"}" ]]; then
  fail_closed "TMPDIR contains forbidden whitespace or control characters"
fi
case "/${RAW_TMPDIR}/" in
  */../*) fail_closed "TMPDIR must not contain parent-traversal segments (got '${RAW_TMPDIR}')" ;;
esac
case "$RAW_TMPDIR" in
  /mnt|/mnt/*|//mnt|//mnt/*) fail_closed "TMPDIR must reside on native ext4, never /mnt/* 9p (got '${RAW_TMPDIR}')" ;;
esac
if [[ -L "$RAW_TMPDIR" ]]; then
  fail_closed "symlink TMPDIR refused: '${RAW_TMPDIR}'"
fi

RESOLVED_TMPDIR="$(resolve_canonical_path "$RAW_TMPDIR")" || fail_closed "unable to resolve canonical TMPDIR '${RAW_TMPDIR}'"
case "$RESOLVED_TMPDIR" in
  /mnt|/mnt/*) fail_closed "resolved TMPDIR '${RESOLVED_TMPDIR}' lands on forbidden /mnt/* 9p mount" ;;
esac

if [[ ! -e "$RESOLVED_TMPDIR" ]]; then
  install -d -m 0700 "$RESOLVED_TMPDIR" || fail_closed "unable to create TMPDIR '${RESOLVED_TMPDIR}'"
fi
if [[ -L "$RESOLVED_TMPDIR" || ! -d "$RESOLVED_TMPDIR" || ! -w "$RESOLVED_TMPDIR" ]]; then
  fail_closed "TMPDIR is not a writable regular directory: '${RESOLVED_TMPDIR}'"
fi
if [[ -n "${HOME:-}" && "${HOME}" != "/" && "$RESOLVED_TMPDIR" == "${HOME%/}/.cache/noesis/tmp" ]]; then
  chmod 700 "$RESOLVED_TMPDIR" || fail_closed "unable to set mode 0700 on '${RESOLVED_TMPDIR}'"
fi

OS_NAME="$(uname -s 2>/dev/null || true)"
if [[ "$OS_NAME" == "Linux" ]]; then
  FS_TYPE="$(stat -f -c '%T' "$RESOLVED_TMPDIR" 2>/dev/null || true)"
  case "$FS_TYPE" in
    ext2/ext3|ext4) ;;
    *)
      fail_closed "Linux/WSL TMPDIR must reside on ext4 (got fstype='${FS_TYPE:-unknown}' at '${RESOLVED_TMPDIR}')"
      ;;
  esac
fi

export TMPDIR="$RESOLVED_TMPDIR"
export PYTHONDONTWRITEBYTECODE=1
unset INSPECT_LOG_DIR

RUN_BASETEMP=""
CHILD_PID=""
# shellcheck disable=SC2329
cleanup_run() {
  if [[ -n "${RUN_BASETEMP:-}" ]]; then
    rm -rf "$RUN_BASETEMP"
  fi
}
# shellcheck disable=SC2329
forward_signal_and_exit() {
  local sig="$1"
  local code="$2"
  if [[ -n "${CHILD_PID:-}" ]]; then
    kill "-${sig}" "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  cleanup_run
  exit "$code"
}
if [[ "$DRY_RUN" -eq 1 ]]; then
  RUN_BASETEMP="${RESOLVED_TMPDIR%/}/pytest-${MODE}.dry-run"
else
  RUN_BASETEMP="$(mktemp -d "${RESOLVED_TMPDIR%/}/pytest-${MODE}.XXXXXX")" || fail_closed "unable to create per-run basetemp under '${RESOLVED_TMPDIR}'"
  chmod 700 "$RUN_BASETEMP" || fail_closed "unable to chmod 0700 '${RUN_BASETEMP}'"
  trap 'cleanup_run' EXIT
  trap 'forward_signal_and_exit TERM 143' TERM
  trap 'forward_signal_and_exit HUP 129' HUP
  trap 'forward_signal_and_exit INT 130' INT
fi

RENICE_APPLIED="false"
if [[ "$MODE" == "parallel" ]]; then
  # Single-thread per-worker native bounds ONLY in parallel mode so N xdist workers never oversubscribe.
  export OPENBLAS_NUM_THREADS=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export BLIS_NUM_THREADS=1
  export NUMBA_NUM_THREADS=1
  export POLARS_MAX_THREADS=1
  export RAYON_NUM_THREADS=1
  export TOKIO_WORKER_THREADS=1
  export GOMAXPROCS=1
  export UV_THREADPOOL_SIZE=1
  export DOTNET_PROCESSOR_COUNT=1
  export TIER0_DUCKDB_THREADS=1
  export TIER0_LGBM_THREADS=1
  export TIER0_CATBOOST_THREAD_COUNT=1
  RENICE_APPLIED="false"
  if command -v renice >/dev/null 2>&1; then
    if renice -n 5 $$ >/dev/null 2>&1; then
      RENICE_APPLIED="true"
    else
      echo "WARN: renice -n 5 $$ failed; continuing with inherited nice priority" >&2
    fi
  else
    echo "WARN: renice binary not found on PATH; continuing with inherited nice priority" >&2
  fi
  EXEC_TZ="${TZ:-}"
  PYTEST_CACHE_DIR="${RUN_BASETEMP}/pytest-cache"
  CMD_ARGV=(
    uv run --no-sync --no-env-file pytest
    -c "${REPO_ROOT}/pyproject.toml"
    "--rootdir=${REPO_ROOT}"
    -n "$WORKERS"
    --dist worksteal
    -q
    -o "cache_dir=${PYTEST_CACHE_DIR}"
    "--basetemp=${RUN_BASETEMP}"
  )
  if [[ "${#PYTEST_ARGS[@]}" -gt 0 ]]; then
    CMD_ARGV+=("${PYTEST_ARGS[@]}")
  fi
else
  # Mode B timing mode: preserve inherited native thread caps and process priority untouched so
  # single-process `.test_durations` / `.github/test-durations-delta.xml` proofs are never distorted.
  # Pinning `-c pyproject.toml --rootdir=$REPO_ROOT` plus `-p no:xdist -p no:xdist.looponfail
  # -p no:cacheprovider` prevents any external ini/conftest or xdist plugin smuggling.
  EXEC_TZ="UTC"
  export TZ="UTC"
  CMD_ARGV=(
    uv run --no-sync --no-env-file pytest
    -c "${REPO_ROOT}/pyproject.toml"
    "--rootdir=${REPO_ROOT}"
    -p no:xdist
    -p no:xdist.looponfail
    -p no:cacheprovider
    -q
    "--basetemp=${RUN_BASETEMP}"
  )
  if [[ "${#PYTEST_ARGS[@]}" -gt 0 ]]; then
    CMD_ARGV+=("${PYTEST_ARGS[@]}")
  fi
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  PY_BIN="$(command -v python3 || command -v python || true)"
  [[ -n "$PY_BIN" ]] || fail_closed "python3 required to emit --dry-run JSON receipt"
  "$PY_BIN" -I - "$MODE" "${WORKERS:-1}" "$RESOLVED_TMPDIR" "$EXEC_TZ" "$OS_NAME" "$RENICE_APPLIED" "${CMD_ARGV[@]}" <<'PYEOF'
import json
import os
import sys

mode = sys.argv[1]
workers = int(sys.argv[2])
tmpdir = sys.argv[3]
exec_tz = sys.argv[4]
os_name = sys.argv[5]
renice_applied = sys.argv[6] == "true"
argv = sys.argv[7:]
thread_keys = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
    "GOMAXPROCS",
    "UV_THREADPOOL_SIZE",
    "DOTNET_PROCESSOR_COUNT",
    "TIER0_DUCKDB_THREADS",
    "TIER0_LGBM_THREADS",
    "TIER0_CATBOOST_THREAD_COUNT",
)
payload = {
    "ok": True,
    "mode": mode,
    "workers": workers,
    "tmpdir": tmpdir,
    "tz": exec_tz,
    "os": os_name,
    "renice_applied": renice_applied,
    "argv": argv,
    "scrubbed_env": {
        "PYTEST_ADDOPTS": "PYTEST_ADDOPTS" not in os.environ,
        "PYTEST_PLUGINS": "PYTEST_PLUGINS" not in os.environ,
        "UV_ENV_FILE": "UV_ENV_FILE" not in os.environ,
        "PYTHONOPTIMIZE": "PYTHONOPTIMIZE" not in os.environ,
        "PYTHONDEVMODE": "PYTHONDEVMODE" not in os.environ,
        "PYTHONTRACEMALLOC": "PYTHONTRACEMALLOC" not in os.environ,
        "PYTHONPROFILEIMPORTTIME": "PYTHONPROFILEIMPORTTIME" not in os.environ,
        "PYTHONMALLOC": "PYTHONMALLOC" not in os.environ,
        "PYTHONPATH": "PYTHONPATH" not in os.environ,
        "PYTHONWARNINGS": "PYTHONWARNINGS" not in os.environ,
        "COVERAGE_PROCESS_START": "COVERAGE_PROCESS_START" not in os.environ,
        "COVERAGE_CORE": "COVERAGE_CORE" not in os.environ,
        "COV_CORE_CONFIG": "COV_CORE_CONFIG" not in os.environ,
    },
    "thread_caps": {k: os.environ.get(k, "") for k in thread_keys},
}
print(json.dumps(payload, sort_keys=True))
PYEOF
  exit 0
fi

cd "$REPO_ROOT"
"${CMD_ARGV[@]}" &
CHILD_PID=$!
set +e
wait "$CHILD_PID"
CHILD_RC=$?
set -e
CHILD_PID=""
exit "$CHILD_RC"
