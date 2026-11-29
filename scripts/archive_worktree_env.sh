#!/usr/bin/env bash
set -euo pipefail

# Official Orca `scripts.archive` cleanup hook for isolated WSL worker venvs (ADR-0033).
# Strictly fail-closed: never deletes `/mnt/z/noesis` shared venv, any symlink, or anything outside physical `$HOME/.cache/noesis-venvs/`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=scripts/bootstrap_env.sh
source "${SCRIPT_DIR}/bootstrap_env.sh"

resolve_archive_venv_target() {
  local repo_dir="${1%/}"
  local home_dir="${2:-$HOME}"
  local norm_home="${home_dir%/}"
  local shared_env="${norm_home}/noesis/.venv"
  local cache_prefix="${norm_home}/.cache/noesis-venvs/"

  if [[ "$repo_dir" == "/mnt/z/noesis" ]]; then
    return 0
  fi

  local candidate
  candidate="$(resolve_wsl_uv_project_env "$repo_dir" "" "$norm_home")"
  if [[ "$candidate" == "$shared_env" ]]; then
    return 0
  fi
  if [[ "$candidate" == "${cache_prefix}"* && "$candidate" != "$cache_prefix" ]]; then
    printf '%s\n' "$candidate"
  fi
}

archive_worktree_venv() {
  local repo_dir="${1%/}"
  local home_dir="${2:-$HOME}"
  local norm_home="${home_dir%/}"
  local target_venv
  target_venv="$(resolve_archive_venv_target "$repo_dir" "$norm_home")"

  if [[ -z "$target_venv" ]]; then
    echo "[ARCHIVE-ENV SKIP] no isolated cache venv for ${repo_dir}"
    return 0
  fi

  local cache_dir="${norm_home}/.cache"
  local venvs_root="${cache_dir}/noesis-venvs"

  # Fail closed if home, cache ancestry, or the target leaf itself is a symlink.
  if [[ -L "$norm_home" || -L "$cache_dir" || -L "$venvs_root" || -L "$target_venv" ]]; then
    echo "[ARCHIVE-ENV REFUSED] refusing symlink in cache ancestry or target: ${target_venv}" >&2
    return 1
  fi

  if [[ ! -d "$norm_home" ]]; then
    echo "[ARCHIVE-ENV REFUSED] home directory missing: ${norm_home}" >&2
    return 1
  fi

  # Also reject any symlink component ABOVE $HOME (physical path must equal lexical home).
  local real_home
  real_home="$(cd -P -- "$norm_home" && pwd -P)"
  if [[ "$real_home" != "$norm_home" ]]; then
    echo "[ARCHIVE-ENV REFUSED] symlink component above home directory: ${norm_home} -> ${real_home}" >&2
    return 1
  fi

  if [[ ! -d "$venvs_root" || ! -e "$target_venv" ]]; then
    echo "[ARCHIVE-ENV OK] already clean (${target_venv})"
    return 0
  fi

  if [[ ! -d "$target_venv" ]]; then
    echo "[ARCHIVE-ENV REFUSED] target is not a directory: ${target_venv}" >&2
    return 1
  fi

  local target_base
  target_base="$(basename "$target_venv")"
  if [[ -z "$target_base" || "$target_base" == "." || "$target_base" == ".." || "$target_base" == */* ]]; then
    echo "[ARCHIVE-ENV REFUSED] invalid target basename: ${target_base}" >&2
    return 1
  fi

  # Anchor deletion to the open physical cache directory inode (zero parent TOCTOU).
  local expected_root="${real_home}/.cache/noesis-venvs"
  (
    cd -P -- "$venvs_root" || exit 1
    local anchored_root
    anchored_root="$(pwd -P)"
    if [[ "$anchored_root" != "$expected_root" ]]; then
      echo "[ARCHIVE-ENV REFUSED] anchored cache dir escaped expected root: ${anchored_root}" >&2
      exit 1
    fi
    if [[ -L "./${target_base}" ]]; then
      echo "[ARCHIVE-ENV REFUSED] refusing symlink leaf: ${anchored_root}/${target_base}" >&2
      exit 1
    fi
    if [[ ! -d "./${target_base}" ]]; then
      echo "[ARCHIVE-ENV REFUSED] leaf is not a directory: ${anchored_root}/${target_base}" >&2
      exit 1
    fi
    rm -rf -- "./${target_base}"
  )
  echo "[ARCHIVE-ENV OK] removed ${expected_root}/${target_base}"
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
archive_worktree_venv "$REPO_DIR" "$HOME"
