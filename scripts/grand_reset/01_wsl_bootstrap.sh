#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${1:-${TIER0_REPO_ROOT:-$HOME/noesis}}"
DATA_ROOT="${TIER0_DATA_ROOT:-$HOME/sota-data}"
WORKSPACES_ROOT="${NOESIS_WORKSPACES_ROOT:-$HOME/orca/workspaces}"
WSL_DISTRO="${TIER0_WSL_DISTRO:-Noesis-SOTA}"
DRY_RUN="${DRY_RUN:-0}"
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.local/npm-global/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1

if ! command -v ss >/dev/null 2>&1; then
  echo "FAIL-CLOSED: ss unavailable; cannot verify zero forbidden live broker ports" >&2
  exit 2
fi
if ! SS_LISTENING="$(ss -lnt)"; then
  echo "FAIL-CLOSED: ss -lnt failed; cannot verify zero forbidden live broker ports" >&2
  exit 2
fi
if ! printf '%s\n' "$SS_LISTENING" | python3 -IBS -c '
import ipaddress
import re
import sys

header = " ".join(next(sys.stdin, "").split())
expected = "State Recv-Q Send-Q Local Address:Port Peer Address:Port"
if header not in (expected, expected + " Process"):
    sys.exit("missing ss header")
count = 0
for count, line in enumerate(sys.stdin, 1):
    fields = line.split()
    if len(fields) != 5 or fields[0] != "LISTEN" or not all(q.isdecimal() for q in fields[1:3]):
        sys.exit("invalid ss row")
    for index in (3, 4):
        host, _, port = fields[index].rpartition(":")
        match = re.fullmatch(r"(?:\[([^\]]+)\]|([^][%]+))(?:%[\w.-]+)?", host)
        if not match:
            sys.exit("invalid ss address")
        address = match[1] or match[2]
        if address != "*":
            ipaddress.ip_address(address)
        if index == 4 and port == "*":
            continue
        if not re.fullmatch(r"[0-9]{1,5}", port) or int(port) > 65535:
            sys.exit("invalid ss port")
        if index == 3 and int(port) in (0, 4001, 7496, 8798, 8796):
            sys.exit(f"forbidden listener on port {port}")
if not count:
    sys.exit("no ss rows")
'; then
  echo "FAIL-CLOSED: missing, malformed or unsafe ss -lnt table" >&2
  exit 2
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[DRY-RUN] Would ensure $HOME/.config/fnox (chmod 700), retire legacy lane env wrapper, ensure ${WORKSPACES_ROOT} + git safe.directory ($REPO_ROOT, ${WORKSPACES_ROOT}/*), write ext4 ~/.config/environment.d/99-tier0-sota-runtime.conf, migrate V1 ~/.config/opencode/opencode.json to V2, sync zero-copy WSL2 ~/.gemini/config/skills.json, provision ~/.gemini/antigravity-cli/settings.json (Orchestrator Neon, preserving user keys), provision ~/.pi/agent/mcp.json from $REPO_ROOT/.pi/mcp.json, align canonical PATH order, and sync uv Python 3.13 venv at ${UV_PROJECT_ENVIRONMENT:-$HOME/noesis/.venv} from $REPO_ROOT"
  exit 0
fi

mkdir -p "$HOME/.config/fnox"
chmod 700 "$HOME/.config/fnox"

# Ensure native ext4 workspaces root and idempotent git safe.directory entries.
mkdir -p "$WORKSPACES_ROOT"
if command -v git >/dev/null 2>&1; then
  EXISTING_SAFE="$(git config --global --get-all safe.directory 2>/dev/null || true)"
  for safe_entry in "$REPO_ROOT" "${WORKSPACES_ROOT}/*"; do
    if ! grep -Fqx "$safe_entry" <<<"$EXISTING_SAFE"; then
      git config --global --add safe.directory "$safe_entry"
    fi
  done
fi

# Align user-systemd ext4 UV cache/python paths & multi-worker thread bounds (Disk-Z VHDX ext4).
mkdir -p "$HOME/.cache/noesis/tmp" "$HOME/.cache/polars-tmp" "$HOME/.cache/duckdb-tmp"
chmod 700 "$HOME/.cache/noesis/tmp" "$HOME/.cache/polars-tmp" "$HOME/.cache/duckdb-tmp"
ENV_D_DIR="$HOME/.config/environment.d"
mkdir -p "$ENV_D_DIR"
ENV_D_CONF="${ENV_D_DIR}/99-tier0-sota-runtime.conf"
ENV_D_TMP="$(mktemp "${ENV_D_CONF}.tmp.XXXXXX")"
cat >"$ENV_D_TMP" <<EOF
# Managed by noesis scripts/grand_reset/01_wsl_bootstrap.sh (Item 1220, ext4 on Disk-Z VHDX)
UV_CACHE_DIR=${HOME}/.cache/uv
UV_PYTHON_INSTALL_DIR=${HOME}/.local/share/uv/python
TMPDIR=${HOME}/.cache/noesis/tmp
POLARS_TEMP_DIR=${HOME}/.cache/polars-tmp
DUCKDB_TEMP_DIRECTORY=${HOME}/.cache/duckdb-tmp
TIER0_COMPUTE_MODE=multi
TIER0_WSL_WORKER_SLOTS_DEFAULT=4
TIER0_WSL_WORKER_SLOTS_BURST=6
TIER0_PYTEST_MAXPROCESSES=8
POLARS_MAX_THREADS=12
RAYON_NUM_THREADS=12
TOKIO_WORKER_THREADS=12
GOMAXPROCS=12
UV_THREADPOOL_SIZE=12
OMP_NUM_THREADS=12
OPENBLAS_NUM_THREADS=12
MKL_NUM_THREADS=12
NUMEXPR_NUM_THREADS=12
BLIS_NUM_THREADS=12
NUMBA_NUM_THREADS=8
TIER0_CATBOOST_THREAD_COUNT=8
TIER0_LGBM_THREADS=8
TIER0_DUCKDB_THREADS=8
OMP_WAIT_POLICY=PASSIVE
GOMP_SPINCOUNT=0
TRIVY_CACHE_DIR=${HOME}/.cache/trivy
BASH_ENV=/etc/profile.d/99-tier0-sota-runtime.sh
EOF
mv -f "$ENV_D_TMP" "$ENV_D_CONF"

# Retire legacy custom shell wrapper (replaced by upstream jdx/fnox + age profiles per ADR-0023)
rm -f "$HOME/.config/tier0/with_lane_env.sh"

# Idempotently ensure WSL2 AGY zero-copy Disk-Z skills pointer (7-skill global Governance Spine; workspace .agents/skills.json loads 46/46 inside noesis)
mkdir -p "$HOME/.gemini/config"
SKILLS_JSON="$HOME/.gemini/config/skills.json"
SKILLS_TMP="$(mktemp "${SKILLS_JSON}.tmp.XXXXXX")"
printf '{"entries":[{"path":"%s/.claude/skills","include_only":["orca-cli","orca-per-workspace-env","orchestration","tier0-code-intel-and-gates","tier0-quant-falsification","tier0-upstream-convergence","verification-before-completion"]}]}\n' "${REPO_ROOT%/}" >"$SKILLS_TMP"
mv -f "$SKILLS_TMP" "$SKILLS_JSON"

# Idempotently provision pi 1.7.0 global MCP config from tracked .pi/mcp.json (6/6 stdio MCP parity)
PI_MCP_SRC="${REPO_ROOT%/}/.pi/mcp.json"
PI_MCP_DST="$HOME/.pi/agent/mcp.json"
if [[ -f "$PI_MCP_SRC" ]]; then
  mkdir -p "$HOME/.pi/agent"
  PI_MCP_TMP="$(mktemp "${PI_MCP_DST}.tmp.XXXXXX")"
  cp "$PI_MCP_SRC" "$PI_MCP_TMP"
  mv -f "$PI_MCP_TMP" "$PI_MCP_DST"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required inside WSL2 ${WSL_DISTRO}." >&2
  exit 1
fi

WSL_VENV="${UV_PROJECT_ENVIRONMENT:-$HOME/noesis/.venv}"

mkdir -p "$(dirname "$WSL_VENV")"
export UV_PROJECT_ENVIRONMENT="$WSL_VENV"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

cd "$REPO_ROOT"
uv python install 3.13 >/dev/null 2>&1 || true
SYNC_ARGS=(sync --no-progress)
if [[ -f "uv.lock" ]]; then
  SYNC_ARGS+=(--frozen)
fi
uv "${SYNC_ARGS[@]}"

PY="$WSL_VENV/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Expected WSL virtualenv interpreter missing at $PY" >&2
  exit 1
fi

"$PY" -c "import sys, nautilus_trader, polars, duckdb, z3; print(f'python={sys.version.split()[0]} nautilus={nautilus_trader.__version__} polars={polars.__version__}')"

STATE_ROOT="${TIER0_STATE_ROOT:-$HOME/tier0-sota-state}"
mkdir -p \
  "$STATE_ROOT"/{mlflow/mlartifacts,xerj-data,dagster_home,inspect-logs,mlflow-assistant,zensical-site,zensical-cache} \
  "$HOME/.cache/noesis"/{ruff,pytest,hypothesis}

if command -v codebase-memory-mcp >/dev/null 2>&1; then
  codebase-memory-mcp config set ui_enabled false >/dev/null 2>&1 || true
  codebase-memory-mcp config set watcher_enabled false >/dev/null 2>&1 || true
  codebase-memory-mcp config set auto_watch false >/dev/null 2>&1 || true
fi

"$PY" - "$WSL_VENV" "$REPO_ROOT" "$DATA_ROOT" "$STATE_ROOT" <<'PYEOF'
import datetime as dt
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path

wsl_venv, repo_root, data_root, state_root = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
venv_bin = f"{wsl_venv.rstrip('/')}/bin"
home = Path.home()


def atomic_write_json(target_path: Path, payload: dict[str, object]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    orig_mode: int | None = None
    if target_path.exists():
        orig_mode = stat.S_IMODE(target_path.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, orig_mode if orig_mode is not None else 0o600)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# Migrate any legacy V1 global OpenCode config (~/.config/opencode/opencode.json) to clean V2.
oc_path = home / ".config" / "opencode" / "opencode.json"
if oc_path.is_file():
    try:
        oc_doc = json.loads(oc_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        oc_doc = None
    if isinstance(oc_doc, dict):
        v1_keys = {"agent", "plugin", "permission", "instructions"}
        has_v1_mcp = isinstance(oc_doc.get("mcp"), dict) and "servers" not in oc_doc["mcp"]
        has_bad_plugins = isinstance(oc_doc.get("plugins"), list) and len(oc_doc["plugins"]) > 0
        if (v1_keys & set(oc_doc.keys())) or has_v1_mcp or has_bad_plugins:
            ts = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
            bak = oc_path.with_name(f"{oc_path.name}.bak-v1-migrate-{ts}")
            shutil.copy2(oc_path, bak)
            v2_doc: dict[str, object] = {
                "$schema": "https://opencode.ai/config.json",
                "plugins": [],
            }
            model_val = oc_doc.get("model")
            if (isinstance(model_val, str) and model_val.strip()) or (
                isinstance(model_val, dict) and bool(model_val)
            ):
                v2_doc["model"] = model_val
            providers_val = oc_doc.get("providers")
            if isinstance(providers_val, dict) and bool(providers_val):
                v2_doc["providers"] = providers_val
            atomic_write_json(oc_path, v2_doc)

# Idempotently provision ~/.gemini/antigravity-cli/settings.json with Orchestrator (Neon) defaults
# while preserving existing user keys (never touching AGY Desktop config store).
agy_cli_dir = home / ".gemini" / "antigravity-cli"
agy_cli_dir.mkdir(parents=True, exist_ok=True)
agy_cli_settings_path = agy_cli_dir / "settings.json"
agy_cli_doc: dict[str, object] = {}
if agy_cli_settings_path.is_file():
    valid_agy_object = False
    try:
        loaded_agy = json.loads(agy_cli_settings_path.read_text(encoding="utf-8"))
        if isinstance(loaded_agy, dict):
            agy_cli_doc = loaded_agy
            valid_agy_object = True
    except (OSError, json.JSONDecodeError):
        valid_agy_object = False
    if not valid_agy_object:
        ts = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(
            agy_cli_settings_path,
            agy_cli_settings_path.with_name(f"{agy_cli_settings_path.name}.bak-invalid-{ts}"),
        )
agy_cli_doc["model"] = "gemini-pro-orchestrator-neon"
agy_cli_doc["agentMode"] = "auto"
agy_cli_doc["enableTerminalSandbox"] = True
agy_cli_doc["allowNonWorkspaceAccess"] = False
existing_orch = agy_cli_doc.get("orchestrator")
orch_doc: dict[str, object] = dict(existing_orch) if isinstance(existing_orch, dict) else {}
orch_doc["planner"] = "gemini-4-neon-xhigh"
orch_doc["executor"] = "gemini-4-hydrogen-high"
agy_cli_doc["orchestrator"] = orch_doc
atomic_write_json(agy_cli_settings_path, agy_cli_doc)

start_marker = "# >>> noesis env >>>"
end_marker = "# <<< noesis env <<<"
block = (
    f"{start_marker}\n"
    f'export TIER0_REPO_ROOT="{repo_root}"\n'
    f'export TIER0_DATA_ROOT="{data_root}"\n'
    f'export TIER0_STATE_ROOT="{state_root}"\n'
    'export FNOX_AGE_KEY_FILE="${FNOX_AGE_KEY_FILE:-$HOME/.config/fnox/age.txt}"\n'
    'export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.local/npm-global/bin:$HOME/noesis/.venv/bin:$PATH"\n'
    f"{end_marker}\n"
)

legacy_venv_re = re.compile(
    r"(?:\$HOME|/home/[^/\s\"']+)/" + ("tier0" + "-quant") + r"/\.venv/bin"
)
block_re = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker) + r"\n?", re.S)

for name in (".bashrc", ".profile"):
    rc_path = home / name
    text = rc_path.read_text(encoding="utf-8") if rc_path.is_file() else ""
    text = legacy_venv_re.sub(venv_bin, text)
    if block_re.search(text):
        text = block_re.sub(block, text)
    else:
        if text and not text.endswith("\n"):
            text += "\n"
        text += block
    tmp_path = rc_path.with_name(f"{rc_path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, rc_path)
PYEOF

echo "[WSL-BOOTSTRAP-OK] repo=$REPO_ROOT venv=$WSL_VENV workspaces=$WORKSPACES_ROOT env_d=$ENV_D_CONF fnox_dir=$HOME/.config/fnox skills_json=$SKILLS_JSON"
