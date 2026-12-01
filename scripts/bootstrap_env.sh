#!/usr/bin/env bash
set -euo pipefail

resolve_wsl_uv_project_env() {
  local repo_dir="${1%/}"
  local current_env="${2:-}"
  local home_dir="${3:-$HOME}"
  local shared_env="${home_dir%/}/noesis/.venv"
  local norm_current="${current_env%/}"

  # A child worktree can inherit its parent's managed cache path as well as the production venv.
  local cache_root="${home_dir%/}/.cache/noesis-venvs"
  if [[ -n "$norm_current" && "$norm_current" != "$shared_env" && "$norm_current" != "$cache_root/"* ]]; then
    printf '%s\n' "$current_env"
    return 0
  fi
  if [[ "$repo_dir" == "/mnt/z/noesis" ]]; then
    printf '%s\n' "$shared_env"
    return 0
  fi

  if [[ "$repo_dir" == /mnt/* ]]; then
    local base slug hash
    base="$(basename "$repo_dir")"
    slug="$(printf '%s' "$base" | tr -cs 'A-Za-z0-9._-' '_' | sed 's/^_//; s/_$//')"
    [[ -n "$slug" ]] || slug="worktree"
    if command -v sha256sum >/dev/null 2>&1; then
      hash="$(printf '%s' "$repo_dir" | sha256sum | cut -c1-12)"
    else
      hash="$(printf '%s' "$repo_dir" | cksum | awk '{print $1}')"
    fi
    printf '%s/.cache/noesis-venvs/%s-%s\n' "${home_dir%/}" "$slug" "$hash"
  else
    printf '%s/.venv\n' "$repo_dir"
  fi
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

cd "$(dirname "$0")/.."
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1

IS_WIN_BASH=0
case "$(uname -s 2>/dev/null || true)" in
  MINGW*|MSYS*|CYGWIN*) IS_WIN_BASH=1 ;;
esac

IS_WSL=0
if [[ "$IS_WIN_BASH" -eq 0 ]] && { [[ -n "${WSL_DISTRO_NAME:-}" ]] || grep -qi microsoft /proc/version 2>/dev/null; }; then
  IS_WSL=1
fi

if [[ "$IS_WSL" -eq 1 ]]; then
  # Keep WSL2 Python venv and caches on native Linux ext4, and isolate every non-production tree from $HOME/noesis/.venv (ADR-0033).
  REPO_DIR="$(pwd -P)"
  UV_PROJECT_ENVIRONMENT="$(resolve_wsl_uv_project_env "$REPO_DIR" "${UV_PROJECT_ENVIRONMENT:-}" "$HOME")"
  export UV_PROJECT_ENVIRONMENT
  mkdir -p "$(dirname "$UV_PROJECT_ENVIRONMENT")" "$HOME/.cache/uv" "$HOME/.local/share/uv/python" 2>/dev/null || true
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
  export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$HOME/.local/share/uv/python}"
  export UV_LINK_MODE="${UV_LINK_MODE:-hardlink}"
elif [[ "$IS_WIN_BASH" -eq 0 && -f ".venv/Scripts/python.exe" && ! -x ".venv/bin/python" && -z "${UV_PROJECT_ENVIRONMENT:-}" ]]; then
  REPO_DIR="$(pwd -P)"
  UV_PROJECT_ENVIRONMENT="$(resolve_wsl_uv_project_env "$REPO_DIR" "" "$HOME")"
  export UV_PROJECT_ENVIRONMENT
  mkdir -p "$(dirname "$UV_PROJECT_ENVIRONMENT")" 2>/dev/null || true
elif [[ "$IS_WIN_BASH" -eq 1 || "$PWD" == /mnt/* ]]; then
  for uv_cache in "/mnt/z/sota-cache/uv" "/z/sota-cache/uv"; do
    if [[ -d "$uv_cache" ]]; then
      export UV_CACHE_DIR="${UV_CACHE_DIR:-$uv_cache}"
      break
    fi
  done
  for uv_py in "/mnt/z/sota-cache/uv-python" "/z/sota-cache/uv-python"; do
    if [[ -d "$uv_py" ]]; then
      export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$uv_py}"
      break
    fi
  done
  export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required on PATH to bootstrap noesis." >&2
  exit 1
fi

SYNC_ARGS=(sync --no-progress)
if [[ -f "uv.lock" ]]; then
  SYNC_ARGS+=(--frozen)
fi
if [[ ! -f "src/tier0_sota/__init__.py" ]]; then
  SYNC_ARGS+=(--no-install-project)
fi

uv "${SYNC_ARGS[@]}"

if [[ -n "${UV_PROJECT_ENVIRONMENT:-}" && -x "${UV_PROJECT_ENVIRONMENT}/bin/python" ]]; then
  PY="${UV_PROJECT_ENVIRONMENT}/bin/python"
elif [[ "$IS_WIN_BASH" -eq 1 ]]; then
  PY=".venv/Scripts/python.exe"
else
  PY=".venv/bin/python"
fi

if [[ ! -x "$PY" ]]; then
  echo "Expected virtualenv interpreter missing at $PY" >&2
  exit 1
fi

"$PY" - <<'PYEOF'
import pathlib
import sys
import sysconfig

purelib = pathlib.Path(sysconfig.get_path("purelib"))
if purelib.is_dir():
    target = purelib / "sitecustomize.py"
    code = """import os as _os


def _apply_tier0_runtime_defaults() -> None:
    if _os.environ.get("TIER0_UNBOUNDED_THREADS", "").strip() != "1":
        _burst = _os.environ.get("TIER0_COMPUTE_MODE", "multi").strip().lower() == "burst"
        for _key, _val in (
            ("POLARS_MAX_THREADS", "32" if _burst else "8"),
            ("RAYON_NUM_THREADS", "32" if _burst else "8"),
            ("OMP_NUM_THREADS", "32" if _burst else "8"),
            ("OPENBLAS_NUM_THREADS", "32" if _burst else "8"),
            ("MKL_NUM_THREADS", "32" if _burst else "8"),
            ("NUMEXPR_NUM_THREADS", "32" if _burst else "8"),
            ("TOKIO_WORKER_THREADS", "32" if _burst else "8"),
            ("NUMBA_NUM_THREADS", "24" if _burst else "8"),
            ("TIER0_DUCKDB_THREADS", "16" if _burst else "8"),
            ("TIER0_LGBM_THREADS", "16" if _burst else "8"),
            ("TIER0_CATBOOST_THREAD_COUNT", "16" if _burst else "8"),
            ("OMP_WAIT_POLICY", "PASSIVE"),
            ("GOMP_SPINCOUNT", "0"),
        ):
            if not _os.environ.get(_key, "").strip():
                _os.environ[_key] = _val
    for _key, _val in (
        ("TOKENIZERS_PARALLELISM", "false"),
        ("MLFLOW_DISABLE_AGENT_HINT", "1"),
    ):
        if not _os.environ.get(_key, "").strip():
            _os.environ[_key] = _val


_apply_tier0_runtime_defaults()
"""
    target.write_text(code, encoding="utf-8", newline="\n")

import alpaca  # noqa: E402
import duckdb  # noqa: E402
import hftbacktest  # noqa: E402
import ml4t.diagnostic  # noqa: E402
import ml4t.engineer  # noqa: E402
import nautilus_trader  # noqa: E402
import polars  # noqa: E402
import pydantic  # noqa: E402
import skfolio  # noqa: E402

assert (purelib / "sitecustomize.py").is_file(), "sitecustomize.py missing from purelib"
if pathlib.Path("src/tier0_sota/__init__.py").is_file():
    import tier0_sota  # noqa: E402, F401

print(
    f"python={sys.version.split()[0]} nautilus={nautilus_trader.__version__} "
    f"polars={polars.__version__} duckdb={duckdb.__version__} pydantic={pydantic.__version__}"
)
PYEOF

echo "[BOOTSTRAP-SH OK] $PWD"
