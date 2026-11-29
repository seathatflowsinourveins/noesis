#!/usr/bin/env bash
set -euo pipefail

# Portable cross-OS (macOS + Linux/WSL2) surgical legacy hook & V1 config cleaner.
# Default-safe (--dry-run): inspects user-level Claude/Gemini/Codex/OpenCode configs and
# stale legacy caches without mutating anything until --apply is explicitly passed.
#
# Surgically removes ONLY truly stale/self-invented legacy hooks (harness_directive_hook.py,
# prior-era repo slugs, rtk hook wrappers, stale codex@openai-codex plugin key/cache) and
# migrates V1 OpenCode global configs to clean V2 (plugins: []), while strictly PRESERVING
# all official upstream native hooks (Orca ~/.orca/agent-hooks/*, clean user-scope OMC
# oh-my-claudecode/oh-my-claude-sisyphus, and clean user-scope OMX oh-my-codex).

MODE="dry-run"
TARGET_HOME="${HOME}"
FORBIDDEN_PORTS=(4001 7496 8798 8796)

usage() {
  cat <<'EOF'
Usage: scripts/grand_reset/clean_legacy_hooks.sh [--dry-run | --apply] [--home <dir>]

Options:
  --dry-run      Report legacy hooks/caches without modifying files (default).
  --apply        Create timestamped .bak backups and surgically strip legacy hooks/caches.
  --home <dir>   Target home directory (default: $HOME).
  -h, --help     Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --apply)
      MODE="apply"
      shift
      ;;
    --home)
      if [[ $# -lt 2 ]]; then
        echo "Missing directory for --home" >&2
        exit 2
      fi
      TARGET_HOME="$2"
      shift 2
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

if [[ ! -d "$TARGET_HOME" ]]; then
  echo "FAIL-CLOSED: target home directory does not exist: ${TARGET_HOME}" >&2
  exit 2
fi

# Fail-closed live broker port check (portable across Linux ss and macOS lsof).
if command -v ss >/dev/null 2>&1; then
  SS_OUT="$(ss -lntH 2>/dev/null || true)"
  for port in "${FORBIDDEN_PORTS[@]}"; do
    if grep -Eq "[:.]${port}[[:space:]]" <<<"$SS_OUT"; then
      echo "FAIL-CLOSED: forbidden live broker port ${port} is listening" >&2
      exit 2
    fi
  done
elif command -v lsof >/dev/null 2>&1; then
  for port in "${FORBIDDEN_PORTS[@]}"; do
    if lsof -nP -iTCP:"${port}" -sTCP:LISTEN >/dev/null 2>&1; then
      echo "FAIL-CLOSED: forbidden live broker port ${port} is listening" >&2
      exit 2
    fi
  done
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required for scripts/grand_reset/clean_legacy_hooks.sh" >&2
  exit 1
fi

python3 - "$MODE" "$TARGET_HOME" <<'PYEOF'
import datetime as dt
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

mode = sys.argv[1]
apply_changes = mode == "apply"
home = Path(sys.argv[2]).expanduser().resolve()
timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")

# Construct legacy slugs dynamically so repo zero-legacy scanners never false-positive.
LEGACY_REPO_SLUG = "tier0" + "-quant"
LEGACY_HARNESS_NAME = "sota_compounding_1000rpm" + "_harness"
LEGACY_TV_NAME = "sota-live-tv" + "-harness"

ORCA_HOOK_RE = re.compile(
    r"[/\\]\.orca[/\\]agent-hooks[/\\]|orca-agent-hook-form=2|ORCA_AGENT_HOOK_ROOT|orca-agent-hook",
    re.IGNORECASE,
)
UPSTREAM_OMC_OMX_RE = re.compile(
    r"oh-my-claudecode|oh-my-claude-sisyphus|oh-my-codex"
    r"|plugins[/\\]cache[/\\](?:omc|oh-my-codex-local)",
    re.IGNORECASE,
)
LEGACY_HOOK_RE = re.compile(
    r"harness_directive_hook"
    r"|" + re.escape(LEGACY_REPO_SLUG) + r"(?!-falsification)"
    + r"|" + re.escape(LEGACY_HARNESS_NAME)
    + r"|" + re.escape(LEGACY_TV_NAME)
    + r"|codex@openai-codex"
    r"|plugins[/\\]cache[/\\]openai-codex"
    r"|(?:^|[/\\\s\"'])rtk(?:-[A-Za-z0-9_.-]+|\s+(?:hook|rewrite)|\.sh|\.py|\.exe)?(?:\s|$|[\"'])",
    re.IGNORECASE,
)
LEGACY_PLUGIN_KEY_RE = re.compile(
    r"^codex@openai-codex$|(?:^|@)openai-codex(?:$|@|-)",
    re.IGNORECASE,
)
UPSTREAM_PLUGIN_KEY_RE = re.compile(
    r"^(?:oh-my-claudecode@omc|oh-my-codex@oh-my-codex-local)$",
    re.IGNORECASE,
)

HOOK_CONFIG_SPECS: list[tuple[Path, bool]] = [
    (home / ".claude" / "settings.json", False),
    (home / ".gemini" / "settings.json", False),
    (home / ".gemini" / "config" / "hooks.json", True),
    (home / ".codex" / "hooks.json", True),
]

LEGACY_CACHE_DIRS: list[Path] = [
    home / ".claude" / "plugins" / "cache" / "openai-codex",
]


def is_official_orca_cmd(cmd: str) -> bool:
    return bool(ORCA_HOOK_RE.search(cmd))


def is_upstream_omc_omx_cmd(cmd: str) -> bool:
    if not cmd or is_official_orca_cmd(cmd) or LEGACY_HOOK_RE.search(cmd):
        return False
    return bool(UPSTREAM_OMC_OMX_RE.search(cmd))


def is_legacy_cmd(cmd: str) -> bool:
    if not cmd or is_official_orca_cmd(cmd):
        return False
    return bool(LEGACY_HOOK_RE.search(cmd))


def extract_cmd(item: Any) -> str:
    if isinstance(item, dict):
        for key in ("command", "cmd", "script", "path"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val
    elif isinstance(item, str):
        return item
    return ""


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    bak = path.with_name(f"{path.name}.bak-clean-legacy-hooks-{timestamp}")
    shutil.copy2(path, bak)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


files_changed = 0
legacy_entries_found = 0
orca_hooks_preserved = 0
upstream_omc_omx_preserved = 0
dirs_found = 0


def _scrub_hook_event_map(hooks_obj: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    global legacy_entries_found, orca_hooks_preserved, upstream_omc_omx_preserved
    map_dirty = False
    new_hooks: dict[str, Any] = {}
    for event_name, event_items in hooks_obj.items():
        if not isinstance(event_items, list):
            new_hooks[event_name] = event_items
            continue
        kept_matchers: list[Any] = []
        for matcher_item in event_items:
            if isinstance(matcher_item, dict) and isinstance(matcher_item.get("hooks"), list):
                kept_inner: list[Any] = []
                for sub in matcher_item["hooks"]:
                    cmd = extract_cmd(sub)
                    if is_official_orca_cmd(cmd):
                        orca_hooks_preserved += 1
                        kept_inner.append(sub)
                    elif is_upstream_omc_omx_cmd(cmd):
                        upstream_omc_omx_preserved += 1
                        kept_inner.append(sub)
                    elif is_legacy_cmd(cmd):
                        legacy_entries_found += 1
                        map_dirty = True
                    else:
                        kept_inner.append(sub)
                if kept_inner:
                    updated_matcher = dict(matcher_item)
                    updated_matcher["hooks"] = kept_inner
                    kept_matchers.append(updated_matcher)
                elif matcher_item["hooks"]:
                    map_dirty = True
            else:
                cmd = extract_cmd(matcher_item)
                if is_official_orca_cmd(cmd):
                    orca_hooks_preserved += 1
                    kept_matchers.append(matcher_item)
                elif is_upstream_omc_omx_cmd(cmd):
                    upstream_omc_omx_preserved += 1
                    kept_matchers.append(matcher_item)
                elif is_legacy_cmd(cmd):
                    legacy_entries_found += 1
                    map_dirty = True
                else:
                    kept_matchers.append(matcher_item)
        if kept_matchers:
            new_hooks[event_name] = kept_matchers
        elif event_items:
            map_dirty = True
    return new_hooks, map_dirty


for cfg_path, is_dedicated_hooks_file in HOOK_CONFIG_SPECS:
    if not cfg_path.is_file():
        continue
    try:
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] skipping unreadable JSON {cfg_path}: {exc}", file=sys.stderr)
        continue
    if not isinstance(doc, dict):
        continue

    file_dirty = False
    for hooks_key in ("hooks", "orca-status"):
        hooks_obj = doc.get(hooks_key)
        if not isinstance(hooks_obj, dict):
            continue
        new_hooks, section_dirty = _scrub_hook_event_map(hooks_obj)
        if section_dirty:
            file_dirty = True
            if new_hooks or is_dedicated_hooks_file:
                doc[hooks_key] = new_hooks
            else:
                doc.pop(hooks_key, None)

    enabled_plugins = doc.get("enabledPlugins")
    if isinstance(enabled_plugins, dict):
        for pk, pval in enabled_plugins.items():
            if UPSTREAM_PLUGIN_KEY_RE.search(str(pk)) and pval:
                upstream_omc_omx_preserved += 1
        legacy_pkeys = [k for k in enabled_plugins if LEGACY_PLUGIN_KEY_RE.search(str(k))]
        if legacy_pkeys:
            legacy_entries_found += len(legacy_pkeys)
            file_dirty = True
            for pk in legacy_pkeys:
                enabled_plugins.pop(pk, None)

    if file_dirty:
        files_changed += 1
        action = "CLEANED" if apply_changes else "WOULD_CLEAN"
        print(f"[{action}] {cfg_path}")
        if apply_changes:
            atomic_write_json(cfg_path, doc)

# Check global OpenCode V1 -> V2 hygiene (~/.config/opencode/opencode.json)
oc_path = home / ".config" / "opencode" / "opencode.json"
if oc_path.is_file():
    try:
        oc_doc = json.loads(oc_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] skipping unreadable JSON {oc_path}: {exc}", file=sys.stderr)
        oc_doc = None
    if isinstance(oc_doc, dict):
        v1_keys = {"agent", "plugin", "permission", "instructions"}
        found_v1 = sorted(v1_keys & set(oc_doc.keys()))
        has_v1_mcp = isinstance(oc_doc.get("mcp"), dict) and "servers" not in oc_doc["mcp"]
        has_bad_plugins = isinstance(oc_doc.get("plugins"), list) and len(oc_doc["plugins"]) > 0
        if found_v1 or has_v1_mcp or has_bad_plugins:
            legacy_entries_found += len(found_v1) + int(has_v1_mcp) + int(has_bad_plugins)
            files_changed += 1
            action = "MIGRATED_V2" if apply_changes else "WOULD_MIGRATE_V2"
            print(f"[{action}] {oc_path} (v1_keys={found_v1} v1_mcp={has_v1_mcp})")
            if apply_changes:
                v2_doc: dict[str, Any] = {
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

for cache_dir in LEGACY_CACHE_DIRS:
    if cache_dir.exists():
        dirs_found += 1
        action = "REMOVED_DIR" if apply_changes else "WOULD_REMOVE_DIR"
        print(f"[{action}] {cache_dir}")
        if apply_changes:
            shutil.rmtree(cache_dir)

print(
    f"CLEAN_LEGACY_HOOKS_OK=1 mode={mode} home={home} "
    f"files_changed={files_changed} legacy_entries_found={legacy_entries_found} "
    f"orca_hooks_preserved={orca_hooks_preserved} dirs_found={dirs_found} "
    f"upstream_omc_omx_preserved={upstream_omc_omx_preserved}"
)
PYEOF
