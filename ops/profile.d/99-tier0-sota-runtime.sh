# Tier-0 SOTA 60-vCPU Workstation Runtime & LLM-Native Bounds (Item 1220 SSOT)
# Install destination on WSL2 host: /etc/profile.d/99-tier0-sota-runtime.sh
# Modes: TIER0_COMPUTE_MODE=multi (default 4-default/6-burst worker safe, 12T primary)
#        TIER0_COMPUTE_MODE=burst (full 60-vCPU workstation utilization for off-hot-path FIT/Optuna)
# Override: TIER0_UNBOUNDED_THREADS=1
if [ "${TIER0_UNBOUNDED_THREADS:-0}" != "1" ]; then
  _tier0_clamp_int() {
    # Args: current_val default_val max_val [replaceable_mode_default_1] [replaceable_mode_default_2]
    # Assigns result directly to _tier0_val (zero subshells under BASH_ENV).
    # Rejects empty, non-digit, leading-zero, and >6-digit inputs before numeric comparison
    # to prevent 64-bit integer overflow; never inflates explicit smaller caller caps (1, 2, 4, 6).
    case "${1:-}" in
      ''|0*|*[!0-9]*) _tier0_val="$2" ;;
      *)
        if [ "${#1}" -gt 6 ]; then
          _tier0_val="$2"
        elif [ "$1" -le 0 ] || [ "$1" -gt "$3" ]; then
          _tier0_val="$2"
        elif [ -n "${4:-}" ] && [ "$1" = "$4" ]; then
          _tier0_val="$2"
        elif [ -n "${5:-}" ] && [ "$1" = "$5" ]; then
          _tier0_val="$2"
        else
          _tier0_val="$1"
        fi
        ;;
    esac
  }

  _tier0_raw_mode="${TIER0_COMPUTE_MODE:-multi}"
  while :; do
    case "$_tier0_raw_mode" in
      ' '*|'	'*) _tier0_raw_mode="${_tier0_raw_mode#?}" ;;
      *) break ;;
    esac
  done
  while :; do
    case "$_tier0_raw_mode" in
      *' '|*'	') _tier0_raw_mode="${_tier0_raw_mode%?}" ;;
      *) break ;;
    esac
  done
  case "$_tier0_raw_mode" in
    [bB][uU][rR][sS][tT]) _tier0_mode="burst" ;;
    *) _tier0_mode="multi" ;;
  esac
  unset _tier0_raw_mode

  if [ "$_tier0_mode" = "burst" ]; then
    # Formalized burst mode: utilize allocated 60-vCPU WSL2 pool for off-hot-path research/builds.
    # Only query nproc in burst mode to avoid unnecessary subprocess forks in multi mode.
    _tier0_all_cpus="$(nproc --all 2>/dev/null || echo 60)"
    case "$_tier0_all_cpus" in
      ''|0*|*[!0-9]*) _tier0_all_cpus=60 ;;
      *)
        if [ "${#_tier0_all_cpus}" -gt 4 ] || [ "$_tier0_all_cpus" -gt 256 ]; then
          _tier0_all_cpus=60
        elif [ "$_tier0_all_cpus" -lt 8 ]; then
          _tier0_all_cpus=8
        fi
        ;;
    esac

    # Clamp floors to _tier0_all_cpus so default never exceeds max on smaller hosts.
    _tier0_burst_blas=$(( _tier0_all_cpus * 3 / 4 ))
    if [ "$_tier0_burst_blas" -lt 16 ]; then _tier0_burst_blas=16; fi
    if [ "$_tier0_burst_blas" -gt "$_tier0_all_cpus" ]; then _tier0_burst_blas="$_tier0_all_cpus"; fi
    _tier0_burst_half=$(( _tier0_all_cpus / 2 ))
    if [ "$_tier0_burst_half" -lt 12 ]; then _tier0_burst_half=12; fi
    if [ "$_tier0_burst_half" -gt "$_tier0_burst_blas" ]; then _tier0_burst_half="$_tier0_burst_blas"; fi

    # Replace only prior Item 1220 multi-mode defaults (12 for primary, 8 for secondary/tools);
    # never inflate explicit smaller caller caps such as 1, 2, 4, 6, or 8 (on primary).
    _tier0_clamp_int "${POLARS_MAX_THREADS:-}" "$_tier0_all_cpus" "$_tier0_all_cpus" 12; POLARS_MAX_THREADS="$_tier0_val"
    _tier0_clamp_int "${RAYON_NUM_THREADS:-}" "$_tier0_all_cpus" "$_tier0_all_cpus" 12; RAYON_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${TOKIO_WORKER_THREADS:-}" "$_tier0_all_cpus" "$_tier0_all_cpus" 12; TOKIO_WORKER_THREADS="$_tier0_val"
    _tier0_clamp_int "${OMP_NUM_THREADS:-}" "$_tier0_burst_blas" "$_tier0_all_cpus" 12; OMP_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${OPENBLAS_NUM_THREADS:-}" "$_tier0_burst_blas" "$_tier0_all_cpus" 12; OPENBLAS_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${MKL_NUM_THREADS:-}" "$_tier0_burst_blas" "$_tier0_all_cpus" 12; MKL_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${NUMEXPR_NUM_THREADS:-}" "$_tier0_burst_blas" "$_tier0_all_cpus" 12; NUMEXPR_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${BLIS_NUM_THREADS:-}" "$_tier0_burst_blas" "$_tier0_all_cpus" 12; BLIS_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${GOMAXPROCS:-}" "$_tier0_burst_blas" "$_tier0_all_cpus" 12; GOMAXPROCS="$_tier0_val"
    _tier0_clamp_int "${UV_THREADPOOL_SIZE:-}" "$_tier0_burst_blas" "$_tier0_all_cpus" 12; UV_THREADPOOL_SIZE="$_tier0_val"
    _tier0_clamp_int "${NUMBA_NUM_THREADS:-}" "$_tier0_burst_half" "$_tier0_burst_blas" 8; NUMBA_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${TIER0_CATBOOST_THREAD_COUNT:-}" "$_tier0_burst_half" "$_tier0_burst_blas" 8; TIER0_CATBOOST_THREAD_COUNT="$_tier0_val"
    _tier0_clamp_int "${TIER0_LGBM_THREADS:-}" "$_tier0_burst_half" "$_tier0_burst_blas" 8; TIER0_LGBM_THREADS="$_tier0_val"
    _tier0_clamp_int "${TIER0_DUCKDB_THREADS:-}" "$_tier0_burst_half" "$_tier0_burst_blas" 8; TIER0_DUCKDB_THREADS="$_tier0_val"
    TIER0_DUCKDB_MEMORY_LIMIT="${TIER0_DUCKDB_MEMORY_LIMIT:-16GB}"
    _tier0_clamp_int "${UV_CONCURRENT_BUILDS:-}" 16 24 8; UV_CONCURRENT_BUILDS="$_tier0_val"
    _tier0_clamp_int "${UV_CONCURRENT_DOWNLOADS:-}" 48 64 32; UV_CONCURRENT_DOWNLOADS="$_tier0_val"
    _tier0_clamp_int "${CARGO_BUILD_JOBS:-}" "$_tier0_all_cpus" "$_tier0_all_cpus" 16; CARGO_BUILD_JOBS="$_tier0_val"
    # Item 1220 bounded pytest cap stays <= 8 even in burst mode (strict 4..8 contract).
    _tier0_clamp_int "${TIER0_PYTEST_MAXPROCESSES:-}" 8 8 16 24; TIER0_PYTEST_MAXPROCESSES="$_tier0_val"
    _tier0_clamp_int "${TIER0_AST_THREADS:-}" 16 24 8; TIER0_AST_THREADS="$_tier0_val"
    case "${TIER0_CATBOOST_GPU_RAM_PART:-}" in ''|0.15|0.40) TIER0_CATBOOST_GPU_RAM_PART=0.85 ;; esac
    unset _tier0_all_cpus _tier0_burst_blas _tier0_burst_half
  else
    # Multi-agent safe bounds (Item 1220: 4 default / 6 burst WSL workers on 60 vCPU, 8 -> 12T primary).
    # Never inflate explicit smaller caller caps (e.g. 1, 2, 4, 6) upward!
    _tier0_clamp_int "${POLARS_MAX_THREADS:-}" 12 12 16; POLARS_MAX_THREADS="$_tier0_val"
    _tier0_clamp_int "${RAYON_NUM_THREADS:-}" 12 12 16; RAYON_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${TOKIO_WORKER_THREADS:-}" 12 12 16; TOKIO_WORKER_THREADS="$_tier0_val"
    _tier0_clamp_int "${OMP_NUM_THREADS:-}" 12 12 16; OMP_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${OPENBLAS_NUM_THREADS:-}" 12 12 16; OPENBLAS_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${MKL_NUM_THREADS:-}" 12 12 16; MKL_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${NUMEXPR_NUM_THREADS:-}" 12 12 16; NUMEXPR_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${BLIS_NUM_THREADS:-}" 12 12 16; BLIS_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${GOMAXPROCS:-}" 12 12 16; GOMAXPROCS="$_tier0_val"
    _tier0_clamp_int "${UV_THREADPOOL_SIZE:-}" 12 12 16; UV_THREADPOOL_SIZE="$_tier0_val"
    _tier0_clamp_int "${NUMBA_NUM_THREADS:-}" 8 8 16; NUMBA_NUM_THREADS="$_tier0_val"
    _tier0_clamp_int "${TIER0_CATBOOST_THREAD_COUNT:-}" 8 8 16; TIER0_CATBOOST_THREAD_COUNT="$_tier0_val"
    _tier0_clamp_int "${TIER0_LGBM_THREADS:-}" 8 8 16; TIER0_LGBM_THREADS="$_tier0_val"
    _tier0_clamp_int "${TIER0_DUCKDB_THREADS:-}" 8 8 16; TIER0_DUCKDB_THREADS="$_tier0_val"
    TIER0_DUCKDB_MEMORY_LIMIT="${TIER0_DUCKDB_MEMORY_LIMIT:-4GB}"
    _tier0_clamp_int "${UV_CONCURRENT_BUILDS:-}" 8 12 16; UV_CONCURRENT_BUILDS="$_tier0_val"
    _tier0_clamp_int "${UV_CONCURRENT_DOWNLOADS:-}" 32 48 64; UV_CONCURRENT_DOWNLOADS="$_tier0_val"
    _tier0_clamp_int "${CARGO_BUILD_JOBS:-}" 16 24; CARGO_BUILD_JOBS="$_tier0_val"
    _tier0_clamp_int "${TIER0_PYTEST_MAXPROCESSES:-}" 8 8 16 24; TIER0_PYTEST_MAXPROCESSES="$_tier0_val"
    _tier0_clamp_int "${TIER0_AST_THREADS:-}" 8 12 16; TIER0_AST_THREADS="$_tier0_val"
    case "${TIER0_CATBOOST_GPU_RAM_PART:-}" in ''|0.15) TIER0_CATBOOST_GPU_RAM_PART=0.40 ;; esac
  fi

  _tier0_clamp_int "${TIER0_WSL_WORKER_SLOTS_DEFAULT:-}" 4 4; TIER0_WSL_WORKER_SLOTS_DEFAULT="$_tier0_val"
  _tier0_clamp_int "${TIER0_WSL_WORKER_SLOTS_BURST:-}" 6 6; TIER0_WSL_WORKER_SLOTS_BURST="$_tier0_val"
  OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
  GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"

  export POLARS_MAX_THREADS RAYON_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS \
    MKL_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS TOKIO_WORKER_THREADS GOMAXPROCS UV_THREADPOOL_SIZE \
    NUMBA_NUM_THREADS UV_CONCURRENT_BUILDS UV_CONCURRENT_DOWNLOADS CARGO_BUILD_JOBS \
    OMP_WAIT_POLICY GOMP_SPINCOUNT TIER0_CATBOOST_GPU_RAM_PART \
    TIER0_CATBOOST_THREAD_COUNT TIER0_LGBM_THREADS TIER0_DUCKDB_THREADS TIER0_DUCKDB_MEMORY_LIMIT \
    TIER0_PYTEST_MAXPROCESSES TIER0_AST_THREADS \
    TIER0_WSL_WORKER_SLOTS_DEFAULT TIER0_WSL_WORKER_SLOTS_BURST

  TIER0_COMPUTE_MODE="${_tier0_mode}"
  export TIER0_COMPUTE_MODE
  unset _tier0_mode _tier0_val
  unset -f _tier0_clamp_int
fi

CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="${TORCH_ALLOW_TF32_CUBLAS_OVERRIDE:-1}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"
TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
MLFLOW_DISABLE_AGENT_HINT="${MLFLOW_DISABLE_AGENT_HINT:-1}"
export CUDA_DEVICE_ORDER TORCH_ALLOW_TF32_CUBLAS_OVERRIDE PYTORCH_CUDA_ALLOC_CONF \
  TRITON_DEFAULT_FP_FUSION TOKENIZERS_PARALLELISM LP_NUM_THREADS HF_XET_HIGH_PERFORMANCE \
  MLFLOW_DISABLE_AGENT_HINT

if [ -e /dev/dxg ]; then
  GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}"
  MESA_D3D12_DEFAULT_ADAPTER_NAME="${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}"
  export GALLIUM_DRIVER MESA_D3D12_DEFAULT_ADAPTER_NAME
fi
if [ -r /usr/lib/wsl/lib/libcuda.so.1 ]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":/usr/lib/wsl/lib:"*) ;;
    *) LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
  export LD_LIBRARY_PATH
fi

# Definitive Disk-Z Hot Tier: keep ALL caches, temp spills, TMPDIR, venvs & hot Parquet mirror on native WSL2 ext4.
if [ -n "${HOME:-}" ] && [ "$HOME" != "/" ] && [ -d "$HOME" ]; then
  _tier0_home="${HOME%/}"
  if [ ! -d "$_tier0_home/.cache/noesis/tmp" ] || [ ! -d "$_tier0_home/.local/share/uv/python" ] || [ ! -d "$_tier0_home/tier0-sota-state/inspect-logs" ]; then
    mkdir -p "$_tier0_home/.cache/uv" "$_tier0_home/.cache/polars-tmp" "$_tier0_home/.cache/duckdb-tmp" \
      "$_tier0_home/.cache/pip" "$_tier0_home/.cache/npm" "$_tier0_home/.cache/huggingface" "$_tier0_home/.cache/torch" \
      "$_tier0_home/.cache/trivy" "$_tier0_home/.cache/noesis/ruff" "$_tier0_home/.cache/noesis/hypothesis" \
      "$_tier0_home/.cache/noesis/pytest" "$_tier0_home/.cache/noesis/tmp" "$_tier0_home/.cache/noesis-hot-lake/derived" \
      "$_tier0_home/tier0-sota-state/inspect-logs" "$_tier0_home/.local/share/uv/python" "$_tier0_home/workspaces" 2>/dev/null || true
    chmod 700 "$_tier0_home/.cache/noesis/tmp" 2>/dev/null || true
  fi

  case "${UV_CACHE_DIR:-}" in ''|/mnt/*) UV_CACHE_DIR="$_tier0_home/.cache/uv" ;; esac
  case "${UV_PYTHON_INSTALL_DIR:-}" in ''|/mnt/*) UV_PYTHON_INSTALL_DIR="$_tier0_home/.local/share/uv/python" ;; esac
  case "${POLARS_TEMP_DIR:-}" in ''|/mnt/*) POLARS_TEMP_DIR="$_tier0_home/.cache/polars-tmp" ;; esac
  case "${DUCKDB_TEMP_DIRECTORY:-}" in ''|/mnt/*) DUCKDB_TEMP_DIRECTORY="$_tier0_home/.cache/duckdb-tmp" ;; esac
  case "${HF_HOME:-}" in ''|/mnt/*) HF_HOME="$_tier0_home/.cache/huggingface" ;; esac
  case "${TORCH_HOME:-}" in ''|/mnt/*) TORCH_HOME="$_tier0_home/.cache/torch" ;; esac
  case "${TRIVY_CACHE_DIR:-}" in ''|/mnt/*) TRIVY_CACHE_DIR="$_tier0_home/.cache/trivy" ;; esac
  _tier0_default_tmp="$_tier0_home/.cache/noesis/tmp"
  if [ -d "$_tier0_default_tmp" ] && [ -w "$_tier0_default_tmp" ]; then
    case "${TMPDIR:-}" in
      ''|/|/.|/tmp|/tmp/*|/dev/shm|/dev/shm/*|/run|/run/*|/mnt|/mnt/*|*/../*|*/..|*/./*|*[!/:A-Za-z0-9._-]*)
        TMPDIR="$_tier0_default_tmp"
        ;;
      //*)
        TMPDIR="$_tier0_default_tmp"
        ;;
      /*)
        if [ -L "$TMPDIR" ]; then
          TMPDIR="$_tier0_default_tmp"
        elif [ "$TMPDIR" != "$_tier0_default_tmp" ] && command -v realpath >/dev/null 2>&1; then
          _tier0_real_tmp="$(realpath -m -- "$TMPDIR" 2>/dev/null || realpath -- "$TMPDIR" 2>/dev/null || true)"
          case "$_tier0_real_tmp" in
            ''|/|/tmp|/tmp/*|/dev/shm|/dev/shm/*|/run|/run/*|/mnt|/mnt/*)
              TMPDIR="$_tier0_default_tmp"
              ;;
          esac
          unset _tier0_real_tmp
        fi
        ;;
      *)
        TMPDIR="$_tier0_default_tmp"
        ;;
    esac
  fi
  unset _tier0_default_tmp

  export UV_CACHE_DIR UV_PYTHON_INSTALL_DIR POLARS_TEMP_DIR DUCKDB_TEMP_DIRECTORY \
    HF_HOME TORCH_HOME TRIVY_CACHE_DIR TMPDIR
  export UV_LINK_MODE="${UV_LINK_MODE:-hardlink}"
  export UV_COMPILE_BYTECODE="${UV_COMPILE_BYTECODE:-1}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$_tier0_home/.cache/pip}"
  export NPM_CONFIG_CACHE="${NPM_CONFIG_CACHE:-$_tier0_home/.cache/npm}"
  export RUFF_CACHE_DIR="${RUFF_CACHE_DIR:-$_tier0_home/.cache/noesis/ruff}"
  export HYPOTHESIS_STORAGE_DIRECTORY="${HYPOTHESIS_STORAGE_DIRECTORY:-$_tier0_home/.cache/noesis/hypothesis}"
  export MISE_DATA_DIR="${MISE_DATA_DIR:-$_tier0_home/.local/share/mise}"
  export RUSTUP_HOME="${RUSTUP_HOME:-$_tier0_home/.rustup}"
  export CARGO_HOME="${CARGO_HOME:-$_tier0_home/.cargo}"
  export OLLAMA_MODELS="${OLLAMA_MODELS:-/var/lib/ollama/models}"
  export TZ="${TZ:-America/New_York}"

  # Only default INSPECT_LOG_DIR in interactive login shells so env -u INSPECT_LOG_DIR is respected.
  case "$-" in
    *i*) export INSPECT_LOG_DIR="${INSPECT_LOG_DIR:-$_tier0_home/tier0-sota-state/inspect-logs}" ;;
  esac

  # Never export prod ~/noesis/.venv globally (including trailing slashes); worktree uv sync must stay isolated.
  if [ -n "${UV_PROJECT_ENVIRONMENT:-}" ]; then
    _tier0_uv_env="${UV_PROJECT_ENVIRONMENT%/}"
    while [ "$_tier0_uv_env" != "${_tier0_uv_env%/}" ]; do
      _tier0_uv_env="${_tier0_uv_env%/}"
    done
    if [ "$_tier0_uv_env" = "$_tier0_home/noesis/.venv" ]; then
      unset UV_PROJECT_ENVIRONMENT
    fi
    unset _tier0_uv_env
  fi
  unset _tier0_home
fi

# shellcheck disable=SC3045
_tier0_nofile="$(ulimit -Sn 2>/dev/null || echo 0)"
case "$_tier0_nofile" in
  ''|*[!0-9]*) ;;
  *)
    if [ "${#_tier0_nofile}" -le 9 ] && [ "$_tier0_nofile" -lt 65536 ]; then
      # shellcheck disable=SC3045
      ulimit -Sn 65536 2>/dev/null || true
    fi
    ;;
esac
unset _tier0_nofile

# Canonical Tier-0 SOTA PATH order (mise shims -> ~/.local/bin -> ~/.local/npm-global/bin).
# Avoids appending a trailing ':' (CWD on PATH) when initial PATH is empty.
if [ -n "${HOME:-}" ] && [ "$HOME" != "/" ] && [ -d "$HOME" ]; then
  for _tier0_pdir in "$HOME/.local/npm-global/bin" "$HOME/.local/bin" "$HOME/.local/share/mise/shims"; do
    case ":${PATH:-}:" in
      *":${_tier0_pdir}:"*) ;;
      *)
        if [ -n "${PATH:-}" ]; then
          PATH="${_tier0_pdir}:${PATH}"
        else
          PATH="${_tier0_pdir}"
        fi
        ;;
    esac
  done
  unset _tier0_pdir
  export PATH
  export FNOX_AGE_KEY_FILE="${FNOX_AGE_KEY_FILE:-$HOME/.config/fnox/age.txt}"
fi

BASH_ENV="${BASH_ENV:-/etc/profile.d/99-tier0-sota-runtime.sh}"
export BASH_ENV
