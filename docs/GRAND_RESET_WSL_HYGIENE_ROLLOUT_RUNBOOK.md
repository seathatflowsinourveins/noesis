# Grand-Reset WSL & Mac Hygiene Owner-Approval Rollout Runbook

**Status:** Owner-Approval Required (Non-Autonomous)  
**Scope:** Retire legacy Mac (`:12736`) and WSL (`:12718`, `tier0-marimo-workbench.service`) Marimo processes, resolve the OpenBB `:16900` vs `:16902` split-brain onto the single repo-tracked `ops/systemd/tier0-openbb-backend.service` unit (`127.0.0.1:16900`), fast-forward WSL `$HOME/noesis` to signed `origin/main`, recreate OTel/Grafana containers after PR `#524` (and `#525` for `0.167.0@sha256:` image parity) merge, and verify `tier0-workstation-sota-guard.service` reaches `17/17` gates (`15/15` strict HTTP `200` portals) alongside single-pass redacted custody verification.

> [!CAUTION]
> **Hard Custody & Non-Touch Invariants:**
> 1. **NEVER** stop, restart, edit, or unlock `tier0-live-supervisor.service` (`LIVE_EXECUTION_ENABLED=false`, `L06 KEEP_HARD_LOCKED`, pinned to exact physical release `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8`) or mutate `$HOME/tier0-live-releases/current`.
> 2. **NEVER** modify `src/tier0_sota/risk.py` (expected SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
> 3. **NEVER** expose broker ports on Mac (`MAC_BROKER_PORTS=0`) or capture/emit `.env*`, `age.txt`, raw unit/container environments, raw command arguments, or secret manifests (never run under `set -x` xtrace).
> 4. **Preconditions before running Steps 3–5 on WSL:** Ensure PR `#526` (and PR `#524` / `#525` for OTel memory limit & `0.167.0@sha256:` compose parity before Step 5) have been reviewed and merged to `origin/main`, and execute inside an approved quiet window if `pyproject.toml`/`uv.lock` changed.

---

## Pre-Flight Snapshot (WSL Redacted Custody Gate & Backup Init)

Run on **WSL** first to establish a timestamped rollback backup directory (`BACKUP_DIR`) and fail closed unless `tier0-live-supervisor.service` is active, pinned strictly to `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8` across `WorkingDirectory`, configured `ExecStart`, and live `/proc/<pid>/cmdline` (rejecting `-old` suffixes, other dated release directories, or `current` symlinks), and has exact single `LIVE_EXECUTION_ENABLED=false` across every systemd `Environment=` variant (unquoted, `'...'`, `"..."`) and `/proc/<pid>/environ` (saving **only** redacted metadata — zero raw `Environment=`/`ExecStart`/secrets):

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x) before running custody checks" >&2
  exit 1
fi

ROLLOUT_TS="$(date -u +%Y%m%dT%H%M%SZ)"
ROLLOUT_START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BACKUP_DIR="$HOME/sota-data/backups/grand-reset-hygiene-${ROLLOUT_TS}"
mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"

# Custody gate 1: immutable risk.py
sha256sum "$HOME/noesis/src/tier0_sota/risk.py" | tee "$BACKUP_DIR/risk.sha256"
grep -Fx "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847  $HOME/noesis/src/tier0_sota/risk.py" "$BACKUP_DIR/risk.sha256"

# Custody gate 2: active hard-locked live supervisor pinned to exact physical release (NOT current / other dated dir)
systemctl is-active --quiet tier0-live-supervisor.service
expected_rel="$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8"
sup_pid="$(systemctl show -p MainPID --value tier0-live-supervisor.service)"
test "$sup_pid" -gt 1
sup_wd="$(systemctl show -p WorkingDirectory --value tier0-live-supervisor.service)"
sup_frag="$(systemctl show -p FragmentPath --value tier0-live-supervisor.service)"
sup_dropins="$(systemctl show -p DropInPaths --value tier0-live-supervisor.service)"
sup_exec="$(systemctl show -p ExecStart --value tier0-live-supervisor.service)"
sup_cmdline_data="$(python3 -I -c '
import sys
pid = sys.argv[1]
raw = open(f"/proc/{pid}/cmdline", "rb").read()
if not raw:
    raise SystemExit("ABORT: empty /proc cmdline")
if raw.endswith(b"\0"):
    raw = raw[:-1]
parts = [a.decode("utf-8", "surrogateescape") for a in raw.split(b"\0")]
if not parts or any(not a or "\n" in a or "\r" in a for a in parts):
    raise SystemExit("ABORT: empty/newline arg in /proc cmdline")
print(parts[0])
print(" ".join(parts))
' "$sup_pid")"
{
  IFS= read -r sup_exe_tok
  IFS= read -r sup_cmdline
} <<<"$sup_cmdline_data"

if [[ "$sup_wd" != "" && "$sup_wd" != "$expected_rel" ]]; then
  echo "ABORT: tier0-live-supervisor WorkingDirectory mismatch" >&2
  exit 1
fi
cur_rc=0
grep -qE 'tier0-live-releases/current|20261201T034403Z-d079b85d3ee8[^/"'\'';[:space:]]' <<<"${sup_wd} ${sup_exec} ${sup_cmdline}" || cur_rc=$?
if [[ "$cur_rc" -ne 1 ]]; then
  echo "ABORT: supervisor references current/non-canonical release suffix or grep failed (rc=$cur_rc)" >&2
  exit 1
fi
rel_rc=0
rel_hits="$(grep -oE 'tier0-live-releases/[0-9]{8}T[0-9]{6}Z-[0-9a-f]+' <<<"${sup_wd} ${sup_exec} ${sup_cmdline}")" || rel_rc=$?
if [[ "$rel_rc" -gt 1 ]]; then
  echo "ABORT: grep scan for dated releases failed (rc=$rel_rc)" >&2
  exit 1
fi
if [[ "$rel_rc" -eq 0 && -n "$rel_hits" ]]; then
  other_rc=0
  other_rel_hits="$(grep -Fxv 'tier0-live-releases/20261201T034403Z-d079b85d3ee8' <<<"$rel_hits")" || other_rc=$?
  if [[ "$other_rc" -ne 1 || -n "$other_rel_hits" ]]; then
    echo "ABORT: supervisor references unexpected dated release or grep failed (rc=$other_rc)" >&2
    exit 1
  fi
fi

# Verify canonical release pinning across both direct-venv units and fnox wrapper units
if [[ "$sup_exec" == *$'\n'* || "$sup_exec" == *$'\r'* ]]; then
  echo "ABORT: tier0-live-supervisor ExecStart contains unexpected newline/CR" >&2
  exit 1
fi
# shellcheck disable=SC2016
sup_mode="$(printf '%s' "$sup_exec" | python3 -I -c '
import re, shlex, sys
raw_exec = sys.stdin.read().strip()
if not raw_exec or "\n" in raw_exec or "\r" in raw_exec:
    raise SystemExit("ABORT: ExecStart empty or multi-line")
script_str = ""
if raw_exec.startswith("{"):
    m = re.fullmatch(r"\{\s*path=([^;\s]+)\s*;\s*argv\[\]=(.+?)\s*;\s*ignore_errors=.*\}", raw_exec)
    if m and raw_exec.count("{") == 1 and m.group(1) == "/usr/bin/env":
        argv_txt = m.group(2).strip()
        if argv_txt.startswith("/usr/bin/env bash -lc "):
            script_str = argv_txt[len("/usr/bin/env bash -lc "):].strip()
else:
    argv = shlex.split(raw_exec, posix=True)
    if len(argv) == 4 and argv[:3] == ["/usr/bin/env", "bash", "-lc"]:
        script_str = argv[3]

if script_str:
    try:
        script_toks = shlex.split(script_str, posix=True)
    except ValueError:
        script_toks = []
    cd_idx = next(
        (
            i
            for i in range(len(script_toks) - 2)
            if script_toks[i : i + 2] == ["cd", "-P"]
            and script_toks[i + 2].rstrip(";") == "$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8"
        ),
        -1,
    )
    fnox_idx = next((i for i in range(len(script_toks) - 5) if script_toks[i : i + 6] == ["exec", "fnox", "exec", "--profile", "live", "--no-defaults"]), -1)
    tail_expected = ["$HOME/noesis/.venv/bin/python", "-P", "-B", "-m", "tier0_sota.live.runner", "--supervise-live"]
    live_toks = [t for t in script_toks if t.split("=", 1)[0] == "LIVE_EXECUTION_ENABLED"]
    if (
        cd_idx != -1
        and fnox_idx > cd_idx
        and live_toks == ["LIVE_EXECUTION_ENABLED=false"]
        and len(script_toks) >= len(tail_expected)
        and script_toks[-len(tail_expected) :] == tail_expected
    ):
        print("fnox_wrapper")
        raise SystemExit(0)
print("direct_venv")
')"
env_target_pid="$sup_pid"
if [[ "$sup_mode" == "fnox_wrapper" ]]; then
  sup_pid_cwd="$(readlink -f "/proc/${sup_pid}/cwd")"
  if [[ "$sup_pid_cwd" != "$expected_rel" ]]; then
    echo "ABORT: live supervisor PID $sup_pid cwd mismatch ($sup_pid_cwd != $expected_rel)" >&2
    exit 1
  fi
  pgrep_rc=0
  pgrep_out="$(pgrep -P "$sup_pid")" || pgrep_rc=$?
  if [[ "$pgrep_rc" -ne 0 || -z "$pgrep_out" ]]; then
    echo "ABORT: pgrep failed or found no child process under $sup_pid (rc=$pgrep_rc)" >&2
    exit 1
  fi
  # Inspect ALL children without early exit; abort on any unreadable /proc entry, wrapped/rogue worker, empty arg, or mismatched cwd
  child_py_pid="$(printf '%s\n' "$pgrep_out" | python3 -I -c '
import os, re, sys
home_dir, exp_rel = sys.argv[1:3]
exe_re = re.compile(rf"^{re.escape(home_dir)}/noesis/\.venv/bin/python(?:[0-9]+(?:\.[0-9]+)*)?$")
safe_flags = frozenset("bBdEIOiqPsSuvx")

def is_worker_argv(argv: list[str]) -> bool:
    if not argv or any(not a or "\n" in a or "\r" in a for a in argv) or not exe_re.fullmatch(argv[0]):
        return False
    i = 1
    while i < len(argv) and argv[i] != "-m":
        t = argv[i]
        if t in ("-X", "-W"):
            if i + 1 >= len(argv) or not argv[i + 1] or any("\n" in x or "\r" in x for x in (t, argv[i + 1])):
                return False
            i += 2
        elif len(t) >= 2 and t[0] == "-" and all(ch in safe_flags for ch in t[1:]):
            i += 1
        else:
            return False
    return argv[i:] == ["-m", "tier0_sota.live.runner", "--supervise-live"]

matched: list[str] = []
for line in sys.stdin:
    cpid = line.strip()
    if not cpid:
        continue
    raw = open(f"/proc/{cpid}/cmdline", "rb").read()
    if not raw:
        raise SystemExit(f"ABORT: empty /proc/{cpid}/cmdline")
    if raw.endswith(b"\0"):
        raw = raw[:-1]
    argv = [a.decode("utf-8", "surrogateescape") for a in raw.split(b"\0")]
    if not argv or any(not a or "\n" in a or "\r" in a for a in argv):
        raise SystemExit(f"ABORT: empty/newline arg in /proc/{cpid}/cmdline")
    mentions_worker = any("tier0_sota.live.runner" in a or "--supervise-live" in a for a in argv)
    if is_worker_argv(argv):
        cwd_real = os.path.realpath(f"/proc/{cpid}/cwd")
        if cwd_real != exp_rel:
            raise SystemExit(f"ABORT: child python PID {cpid} cwd mismatch ({cwd_real} != {exp_rel})")
        matched.append(cpid)
    elif mentions_worker:
        raise SystemExit(f"ABORT: child PID {cpid} runs wrapped/rogue worker invocation")

if len(matched) != 1:
    raise SystemExit(f"ABORT: expected 1 canonical child python worker under supervisor (got {len(matched)})")
print(matched[0])
' "$HOME" "$expected_rel")"
  test -n "$child_py_pid"
  env_target_pid="$child_py_pid"
else
  if [[ "$sup_wd" != "$expected_rel" ]]; then
    echo "ABORT: tier0-live-supervisor WorkingDirectory mismatch" >&2
    exit 1
  fi
  printf '%s' "$sup_exec" | python3 -I -c '
import re, shlex, sys
pid, exp_rel = sys.argv[1:3]
raw_exec = sys.stdin.read().strip()
if not raw_exec or "\n" in raw_exec or "\r" in raw_exec:
    raise SystemExit("ABORT: configured ExecStart empty or multi-line")
exe_re = re.compile(rf"^{re.escape(exp_rel)}/\.venv/bin/python(?:[0-9]+(?:\.[0-9]+)*)?$")
safe_flags = frozenset("bBdEIOiqPsSuvx")

def check_worker_tokens(toks: list[str], label: str) -> None:
    if not toks or any(not t or "\n" in t or "\r" in t for t in toks) or not exe_re.fullmatch(toks[0]):
        raise SystemExit(f"ABORT: {label} exe not anchored to canonical release venv")
    i = 1
    while i < len(toks) and toks[i] != "-m":
        t = toks[i]
        if t in ("-X", "-W"):
            if i + 1 >= len(toks):
                raise SystemExit(f"ABORT: {label} missing option value at argv[{i}]")
            i += 2
        elif len(t) >= 2 and t[0] == "-" and all(ch in safe_flags for ch in t[1:]):
            i += 1
        else:
            raise SystemExit(f"ABORT: {label} contains disallowed Python option/token before -m at argv[{i}]")
    if toks[i:] != ["-m", "tier0_sota.live.runner", "--supervise-live"]:
        raise SystemExit(f"ABORT: {label} must invoke exact -m tier0_sota.live.runner --supervise-live")

if raw_exec.startswith("{"):
    m = re.fullmatch(r"\{\s*path=([^;\s]+)\s*;\s*argv\[\]=(.+?)\s*;\s*(?:ignore_errors=[^;]+;.*)?\}", raw_exec)
    if not m or raw_exec.count("{") != 1:
        raise SystemExit("ABORT: configured ExecStart systemd struct invalid")
    if not exe_re.fullmatch(m.group(1)):
        raise SystemExit("ABORT: configured ExecStart path= not anchored to canonical release")
    check_worker_tokens(shlex.split(m.group(2).strip(), posix=True), "ExecStart argv[]")
else:
    check_worker_tokens(shlex.split(raw_exec, posix=True), "configured ExecStart")

raw_cmd = open(f"/proc/{pid}/cmdline", "rb").read()
if not raw_cmd:
    raise SystemExit(f"ABORT: empty /proc/{pid}/cmdline")
if raw_cmd.endswith(b"\0"):
    raw_cmd = raw_cmd[:-1]
proc_argv = [a.decode("utf-8", "surrogateescape") for a in raw_cmd.split(b"\0")]
check_worker_tokens(proc_argv, f"/proc/{pid}/cmdline")
' "$sup_pid" "$expected_rel"
fi

# Enumerate effective unit fragment + drop-in dir synchronously & deduplicate resolved paths
if [[ -z "$sup_frag" ]]; then
  echo "ABORT: tier0-live-supervisor.service FragmentPath is empty" >&2
  exit 1
fi
declare -A seen_unit_paths=()
unit_files=()
add_unit_path() {
  local p="$1" rp=""
  rp="$(readlink -e "$p")"
  if [[ -z "${seen_unit_paths[$rp]:-}" ]]; then
    seen_unit_paths["$rp"]=1
    unit_files+=("$rp")
  fi
}
add_unit_path "$sup_frag"
for dpath in $sup_dropins; do
  add_unit_path "$dpath"
done

dropin_dir="/etc/systemd/system/tier0-live-supervisor.service.d"
dropin_kind="$(sudo /usr/bin/env bash -c 'if [ -L "$1" ]; then echo SYMLINK; elif [ -d "$1" ]; then echo DIR; elif [ -e "$1" ]; then stat -c "%F" "$1"; else echo ABSENT; fi' _ "$dropin_dir")"
if [[ "$dropin_kind" == "DIR" ]]; then
  find_rc=0
  find_out="$(sudo find "$dropin_dir" -maxdepth 1 -type f -name '*.conf' 2>&1)" || find_rc=$?
  if [[ "$find_rc" -ne 0 ]]; then
    echo "ABORT: sudo find failed on $dropin_dir (rc=$find_rc)" >&2
    exit 1
  fi
  while IFS= read -r f; do
    [[ -n "$f" ]] && add_unit_path "$f"
  done <<<"$find_out"
elif [[ "$dropin_kind" != "ABSENT" ]]; then
  echo "ABORT: unexpected drop-in dir type '$dropin_kind' at $dropin_dir" >&2
  exit 1
fi

# Scan deduplicated unit + drop-in files in-memory (handles Environment = ..., quotes, continuations)
sudo python3 -I - "$sup_mode" "${unit_files[@]}" <<'PY'
import os, re, shlex, sys

mode = sys.argv[1]
paths = list(dict.fromkeys(os.path.realpath(p) for p in sys.argv[2:]))
env_false = 0
exec_false = 0

def read_logical_lines(path: str):
    with open(path, encoding="utf-8") as fh:
        buf = ""
        start_ln = 1
        for lineno, raw in enumerate(fh, 1):
            stripped = raw.rstrip("\r\n")
            if not buf:
                if not stripped.strip() or stripped.lstrip().startswith(("#", ";")):
                    continue
                start_ln = lineno
            if stripped.endswith("\\"):
                buf += stripped[:-1] + " "
                continue
            full = (buf + stripped).strip()
            buf = ""
            if full:
                yield start_ln, full
        if buf.strip():
            yield start_ln, buf.strip()

for path in paths:
    for lineno, line in read_logical_lines(path):
        m_env = re.match(r"^Environment\s*=(.*)$", line)
        if m_env:
            rhs = m_env.group(1).strip()
            for tok in shlex.split(rhs, posix=True):
                if tok.split("=", 1)[0] == "LIVE_EXECUTION_ENABLED":
                    if tok != "LIVE_EXECUTION_ENABLED=false":
                        raise SystemExit(f"ABORT: unsafe LIVE_EXECUTION_ENABLED token in {path}:{lineno}")
                    env_false += 1
            continue
        m_exec = re.match(r"^ExecStart(?:Pre|Post)?\s*=(.*)$", line)
        if m_exec and "LIVE_EXECUTION_ENABLED" in line:
            for tok in shlex.split(m_exec.group(1).strip(), posix=True):
                subtoks = shlex.split(tok, posix=True) if any(c in tok for c in (" ", "\t", "\n")) else [tok]
                for subtok in subtoks:
                    if subtok.split("=", 1)[0] == "LIVE_EXECUTION_ENABLED":
                        if subtok != "LIVE_EXECUTION_ENABLED=false":
                            raise SystemExit(f"ABORT: unsafe LIVE_EXECUTION_ENABLED token in {path}:{lineno}")
                        exec_false += 1
        elif "LIVE_EXECUTION_ENABLED" in line:
            for tok in shlex.split(line, posix=True):
                if tok.split("=", 1)[0] == "LIVE_EXECUTION_ENABLED" and tok != "LIVE_EXECUTION_ENABLED=false":
                    raise SystemExit(f"ABORT: unsafe LIVE_EXECUTION_ENABLED line in {path}:{lineno}")

if mode == "direct_venv":
    if env_false != 1 or exec_false != 0:
        raise SystemExit(f"ABORT: unit Environment= must define exact single LIVE_EXECUTION_ENABLED=false (env={env_false}, exec={exec_false})")
elif env_false + exec_false != 1:
    raise SystemExit(f"ABORT: fnox_wrapper unit must define exact single LIVE_EXECUTION_ENABLED=false (env={env_false}, exec={exec_false})")
PY

# Validate systemd Environment property (+ ExecStart in fnox_wrapper) strictly via stdin NUL-delimited
sup_sys_env="$(systemctl show -p Environment --value tier0-live-supervisor.service)"
printf '%s\0%s' "$sup_sys_env" "$sup_exec" | python3 -I -c '
import shlex, sys
mode = sys.argv[1]
parts = sys.stdin.buffer.read().split(b"\0", 1)
raw_env = parts[0].decode("utf-8", "strict").strip()
raw_exec = parts[1].decode("utf-8", "strict").strip() if len(parts) > 1 else ""
env_tokens = shlex.split(raw_env, posix=True) if raw_env else []
env_live = [tok for tok in env_tokens if tok.split("=", 1)[0] == "LIVE_EXECUTION_ENABLED"]
if any(tok != "LIVE_EXECUTION_ENABLED=false" for tok in env_live):
    raise SystemExit("ABORT: unsafe LIVE_EXECUTION_ENABLED in systemd Environment property")
if mode == "direct_venv":
    if env_live != ["LIVE_EXECUTION_ENABLED=false"]:
        raise SystemExit(f"ABORT: systemd Environment property must contain exact single LIVE_EXECUTION_ENABLED=false (got {len(env_live)})")
else:
    if not env_tokens:
        raise SystemExit("ABORT: empty systemd Environment property in fnox_wrapper mode")
    exec_live = []
    for tok in shlex.split(raw_exec, posix=True) if raw_exec else []:
        subtoks = shlex.split(tok, posix=True) if any(c in tok for c in (" ", "\t", "\n")) else [tok]
        for subtok in subtoks:
            if subtok.split("=", 1)[0] == "LIVE_EXECUTION_ENABLED":
                exec_live.append(subtok)
    all_live = env_live + exec_live
    if all_live != ["LIVE_EXECUTION_ENABLED=false"]:
        raise SystemExit(f"ABORT: fnox_wrapper systemd Environment/ExecStart must carry exact single LIVE_EXECUTION_ENABLED=false (got {len(all_live)})")
' "$sup_mode"

live_flag_counts="$(sudo cat "/proc/${env_target_pid}/environ" | python3 -I -c '
import sys
raw = sys.stdin.buffer.read()
t = f = o = 0
for entry in raw.split(b"\0"):
    if not entry:
        continue
    if entry.split(b"=", 1)[0] == b"LIVE_EXECUTION_ENABLED":
        if entry == b"LIVE_EXECUTION_ENABLED=true":
            t += 1
        elif entry == b"LIVE_EXECUTION_ENABLED=false":
            f += 1
        else:
            o += 1
print(f"{t} {f} {o}")
')"
read -r true_cnt false_cnt other_cnt <<<"$live_flag_counts"
if [[ "$true_cnt" -ne 0 || "$other_cnt" -ne 0 || "$false_cnt" -ne 1 ]]; then
  echo "ABORT: /proc/${env_target_pid}/environ LIVE_EXECUTION_ENABLED counts invalid (true=$true_cnt false=$false_cnt other=$other_cnt)" >&2
  exit 1
fi

# Save strictly redacted metadata (zero raw Environment=, ExecStart=, or cmdline secrets)
{
  printf 'ACTIVE=active\n'
  printf 'SUP_MODE=%q\n' "$sup_mode"
  printf 'MAIN_PID=%q\n' "$sup_pid"
  printf 'WORKING_DIRECTORY=%q\n' "$sup_wd"
  printf 'EXE=%q\n' "$sup_exe_tok"
  printf 'FRAGMENT_PATH=%q\n' "$sup_frag"
  printf 'LIVE_EXECUTION_ENABLED_TRUE=%d\n' "$true_cnt"
  printf 'LIVE_EXECUTION_ENABLED_FALSE=%d\n' "$false_cnt"
} > "$BACKUP_DIR/tier0-live-supervisor.meta"
chmod 600 "$BACKUP_DIR/tier0-live-supervisor.meta"

{
  printf 'ROLLOUT_TS=%q\n' "$ROLLOUT_TS"
  printf 'ROLLOUT_START_UTC=%q\n' "$ROLLOUT_START_UTC"
  printf 'BACKUP_DIR=%q\n' "$BACKUP_DIR"
  printf 'SUP_MODE=%q\n' "$sup_mode"
  printf 'SUP_EXE=%q\n' "$sup_exe_tok"
} > "$BACKUP_DIR/rollout_meta.env"
chmod 600 "$BACKUP_DIR/rollout_meta.env"
echo "BACKUP_DIR=$BACKUP_DIR"
```

---

## Step 1 — Stop Legacy Mac Marimo (`:12736`) [Mac]

**Host:** macOS workstation (`local`)  
**Prerequisite:** Confirm no owner session actively relies on `:12736` (`$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py`).

### Inspect & Verify Strict Anchored Marimo Command Before Stopping

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi

verify_mac_marimo_pid() {
  local target_pid="$1"
  local comm args listeners lsof_pid_rc=0
  comm="$(ps -p "$target_pid" -o comm=)" || return 1
  args="$(ps -p "$target_pid" -o args=)" || return 1
  listeners="$(lsof -nP -a -p "$target_pid" -iTCP:12736 -sTCP:LISTEN 2>&1)" || lsof_pid_rc=$?
  [[ "$lsof_pid_rc" -eq 0 ]] || return 1
  grep -qE -- '^([^[:space:]]*/)?(marimo|python([0-9]+(\.[0-9]+)*)?|uv)$' <<<"$comm" || return 1
  grep -qE '127\.0\.0\.1:12736|\[::1\]:12736|\*:12736' <<<"$listeners" || return 1
  printf '%s' "$args" | python3 -I -c '
import os, re, shlex, sys
cockpit = os.path.join(sys.argv[1], "Documents/noesis/docker/marimo/post_alert_sota_cockpit.py")
toks = shlex.split(sys.stdin.read().strip(), posix=True)
if not toks:
    raise SystemExit(1)
b0 = os.path.basename(toks[0])
idx = 0
if b0 == "marimo" and len(toks) >= 2 and toks[1] == "run":
    idx = 2
elif re.fullmatch(r"python([0-9]+(\.[0-9]+)*)?", b0):
    safe_flags = frozenset("bBdEIOiqPsSuvx")
    i = 1
    while i < len(toks) and toks[i] != "-m":
        t = toks[i]
        if t in ("-X", "-W"):
            if i + 1 >= len(toks):
                raise SystemExit(1)
            i += 2
        elif len(t) >= 2 and t[0] == "-" and all(ch in safe_flags for ch in t[1:]):
            i += 1
        else:
            raise SystemExit(1)
    if i + 2 >= len(toks) or toks[i : i + 3] != ["-m", "marimo", "run"]:
        raise SystemExit(1)
    idx = i + 3
elif b0 == "uv":
    i = 1
    while i < len(toks) and toks[i] != "run":
        if toks[i].startswith("--"):
            i += 2 if ("=" not in toks[i] and i + 1 < len(toks) and not toks[i + 1].startswith("-")) else 1
        elif re.fullmatch(r"-[A-Za-z]+", toks[i]):
            i += 1
        else:
            raise SystemExit(1)
    if i >= len(toks) or toks[i] != "run":
        raise SystemExit(1)
    i += 1
    while i < len(toks) and toks[i] != "marimo":
        if toks[i].startswith("--"):
            i += 2 if ("=" not in toks[i] and i + 1 < len(toks) and not toks[i + 1].startswith("-")) else 1
        elif re.fullmatch(r"-[A-Za-z]+", toks[i]):
            i += 1
        else:
            raise SystemExit(1)
    if i + 1 >= len(toks) or toks[i : i + 2] != ["marimo", "run"]:
        raise SystemExit(1)
    idx = i + 2
else:
    raise SystemExit(1)

run_toks = toks[idx:]
if "--" in run_toks:
    run_toks = run_toks[: run_toks.index("--")]

val_flags = {"--host", "--port", "-p", "--base-url", "--token-password", "--proxy", "--allow-origins", "--watch-path", "--mcp-url"}
has_port = False
positionals = []
j = 0
while j < len(run_toks):
    t = run_toks[j]
    if t in ("--port", "-p"):
        if j + 1 >= len(run_toks) or run_toks[j + 1] != "12736":
            raise SystemExit(1)
        has_port = True
        j += 2
    elif t == "--port=12736":
        has_port = True
        j += 1
    elif t.startswith("--port="):
        raise SystemExit(1)
    elif t in val_flags:
        if j + 1 >= len(run_toks):
            raise SystemExit(1)
        j += 2
    elif t.startswith("-"):
        j += 1
    else:
        positionals.append(t)
        j += 1

if not has_port or positionals != [cockpit]:
    raise SystemExit(1)
' "$HOME" || return 1
}

disc_rc=0
pids="$(lsof -tiTCP:12736 -sTCP:LISTEN 2>/dev/null)" || disc_rc=$?
if [[ "$disc_rc" -eq 1 && -z "$pids" ]]; then
  :
elif [[ "$disc_rc" -eq 0 && -n "$pids" ]]; then
  :
else
  echo "ABORT: lsof discovery failed or inconsistent on :12736 (rc=$disc_rc)" >&2
  exit 1
fi

if [[ -n "$pids" ]]; then
  for pid in $pids; do
    v_rc=0
    verify_mac_marimo_pid "$pid" || v_rc=$?
    if [[ "$v_rc" -ne 0 ]]; then
      echo "ABORT: :12736 PID $pid failed strict anchored Marimo identity check" >&2
      exit 1
    fi
  done
  for pid in $pids; do
    v_rc=0
    verify_mac_marimo_pid "$pid" || v_rc=$?
    if [[ "$v_rc" -ne 0 ]]; then
      echo "ABORT: :12736 PID $pid changed right before kill -TERM" >&2
      exit 1
    fi
    kill -TERM "$pid"
  done
  sleep 2
fi

# Fail-closed check: lsof must exit 1 with empty output when port is clear
lsof_out=""
lsof_rc=0
lsof_out="$(lsof -nP -iTCP:12736 -sTCP:LISTEN 2>&1)" || lsof_rc=$?
if [[ "$lsof_rc" -ne 1 || -n "$lsof_out" ]]; then
  echo "ABORT: unexpected lsof state on :12736 (rc=$lsof_rc)" >&2
  exit 1
fi

# Confirm MAC_BROKER_PORTS=0 stays intact
broker_out=""
broker_rc=0
broker_out="$(lsof -nP -iTCP:4001,4002,7496,7497,8796,8798 -sTCP:LISTEN 2>&1)" || broker_rc=$?
if [[ "$broker_rc" -ne 1 || -n "$broker_out" ]]; then
  echo "ABORT: broker port listener detected or lsof error (rc=$broker_rc)" >&2
  exit 1
fi
echo "PASS: Mac :12736 cleared and MAC_BROKER_PORTS=0 verified."
```

### Rollback (Mac `:12736`, Historical Only)

Only if emergency historical reference is temporarily required before full deprecation:

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
cockpit_abs="$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py"
nohup uv --directory "$HOME/Documents/noesis" run --with marimo \
  marimo run "$cockpit_abs" --host 127.0.0.1 --port 12736 \
  > "$HOME/.cache/marimo-12736-rollback.log" 2>&1 &
launch_pid=$!

matched_pid=""
http_code=""
for _ in $(seq 1 15); do
  matched_pid=""
  cand_rc=0
  cand_pids="$(lsof -nP -tiTCP:12736 -sTCP:LISTEN 2>/dev/null)" || cand_rc=$?
  if [[ "$cand_rc" -gt 1 ]]; then
    echo "ABORT: lsof failed during Mac rollback poll (rc=$cand_rc)" >&2
    exit 1
  fi
  if [[ "$cand_rc" -eq 0 ]]; then
    for lp in $cand_pids; do
      cur="$lp"
      is_descendant=0
      while [[ -n "$cur" && "$cur" -gt 1 ]]; do
        if [[ "$cur" == "$launch_pid" ]]; then
          is_descendant=1
          break
        fi
        cur="$(ps -p "$cur" -o ppid= | tr -d ' ')"
      done
      if [[ "$is_descendant" -eq 1 ]]; then
        lp_lsof=""
        lp_lsof_rc=0
        lp_lsof="$(lsof -nP -a -p "$lp" -iTCP:12736 -sTCP:LISTEN 2>/dev/null)" || lp_lsof_rc=$?
        if [[ "$lp_lsof_rc" -eq 0 ]] && grep -q '127\.0\.0\.1:12736' <<<"$lp_lsof"; then
          matched_pid="$lp"
          break
        fi
      fi
    done
  fi

  curl_rc=0
  http_code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:12736/ 2>/dev/null)" || curl_rc=$?
  if [[ -n "$matched_pid" && "$curl_rc" -eq 0 && "$http_code" == "200" ]]; then
    break
  fi
  sleep 1
done

test -n "$matched_pid"
lp_final_lsof="$(lsof -nP -a -p "$matched_pid" -iTCP:12736 -sTCP:LISTEN)"
grep -q '127\.0\.0\.1:12736' <<<"$lp_final_lsof"
curl_rc=0
http_code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:12736/)" || curl_rc=$?
test "$curl_rc" -eq 0
test "$http_code" = "200"
echo "ROLLED BACK: Mac 127.0.0.1:12736 HTTP 200 owned by descendant pid=$matched_pid (launcher=$launch_pid)"
```

---

## Step 2 — Retire WSL Marimo Workbench (`:12718`) & Transient OpenBB `:16902` Units [WSL]

**Host:** WSL2  
**Target units (exact 3-unit unique set):**
- `tier0-marimo-workbench.service` (`:12718`)
- `tier0-openbb-finos-16902.service` (`:16902`)
- `tier0-finos-bridge-16902.service`

### Backup Allowlisted Metadata Only (Zero `Environment=` / `ExecStart=` / Secret Capture)

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

: > "$BACKUP_DIR/user_units_meta.tsv"
chmod 600 "$BACKUP_DIR/user_units_meta.tsv"
for u in tier0-marimo-workbench.service tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service; do
  load_state="$(systemctl --user show -p LoadState --value "$u")"
  frag_path="$(systemctl --user show -p FragmentPath --value "$u")"

  if [[ "$u" == "tier0-marimo-workbench.service" ]]; then
    if [[ "$load_state" != "loaded" || -z "$frag_path" ]]; then
      echo "ABORT: $u LoadState='$load_state' FragmentPath='$frag_path'; cannot stop without verified backup" >&2
      exit 1
    fi
  elif [[ "$load_state" != "not-found" && ( "$load_state" != "loaded" || -z "$frag_path" ) ]]; then
    echo "ABORT: $u partial/unbacked unit state LoadState='$load_state' FragmentPath='$frag_path'" >&2
    exit 1
  fi

  frag_sha="none"
  if [[ "$load_state" == "loaded" ]]; then
    # Redacted allowlisted properties ONLY (zero Environment=, EnvironmentFile=, or ExecStart= cmdlines)
    systemctl --user show -p Id,LoadState,ActiveState,SubState,UnitFileState,FragmentPath,WorkingDirectory "$u" > "$BACKUP_DIR/${u}.meta"
    chmod 600 "$BACKUP_DIR/${u}.meta"
    test -f "$frag_path"
    frag_sha="$(sha256sum "$frag_path" | awk '{print $1}')"
  fi
  printf '%s\t%s\t%s\t%s\n' "$u" "$load_state" "$frag_path" "$frag_sha" >> "$BACKUP_DIR/user_units_meta.tsv"
done
test "$(wc -l < "$BACKUP_DIR/user_units_meta.tsv" | tr -d ' ')" = "3"
```

### Apply (Pass 1 Validates Complete Unique 3-Unit Set; Pass 2 Stops & Disables)

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

row_count="$(wc -l < "$BACKUP_DIR/user_units_meta.tsv" | tr -d ' ')"
test "$row_count" = "3"

# Pass 1: validate exact unique 3-unit set and live backup parity BEFORE mutating ANY unit
declare -A unit_load_map=()
while IFS=$'\t' read -r u rec_load rec_frag rec_sha; do
  case "$u" in
    tier0-marimo-workbench.service|tier0-openbb-finos-16902.service|tier0-finos-bridge-16902.service)
      ;;
    *)
      echo "ABORT: unexpected unit '$u' in user_units_meta.tsv" >&2
      exit 1
      ;;
  esac
  if [[ -n "${unit_load_map[$u]:-}" ]]; then
    echo "ABORT: duplicate unit '$u' in user_units_meta.tsv" >&2
    exit 1
  fi
  unit_load_map["$u"]="$rec_load"

  cur_load="$(systemctl --user show -p LoadState --value "$u")"
  cur_frag="$(systemctl --user show -p FragmentPath --value "$u")"
  if [[ "$rec_load" == "not-found" ]]; then
    if [[ "$cur_load" != "not-found" ]]; then
      echo "ABORT: unbacked unit $u appeared after backup (LoadState=$cur_load)" >&2
      exit 1
    fi
    act_rc=0
    act_state="$(systemctl --user is-active "$u" 2>&1)" || act_rc=$?
    if [[ ( "$act_rc" -ne 3 && "$act_rc" -ne 4 ) || "$act_state" != "inactive" ]]; then
      echo "ABORT: unbacked unit $u unexpected is-active state='$act_state' rc=$act_rc" >&2
      exit 1
    fi
  elif [[ "$rec_load" == "loaded" ]]; then
    if [[ "$cur_load" != "loaded" || "$cur_frag" != "$rec_frag" ]]; then
      echo "ABORT: $u changed since backup (LoadState=$cur_load FragmentPath=$cur_frag)" >&2
      exit 1
    fi
    cur_sha="$(sha256sum "$cur_frag" | awk '{print $1}')"
    if [[ "$cur_sha" != "$rec_sha" ]]; then
      echo "ABORT: $u unit file changed since backup" >&2
      exit 1
    fi
  else
    echo "ABORT: invalid recorded LoadState='$rec_load' for $u" >&2
    exit 1
  fi
done < "$BACKUP_DIR/user_units_meta.tsv"
test "${#unit_load_map[@]}" = "3"

# Pass 2: stop & disable loaded units, separating persistent vs transient units cleanly
for u in tier0-marimo-workbench.service tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service; do
  if [[ "${unit_load_map[$u]}" == "not-found" ]]; then
    continue
  fi
  act_rc=0
  act_state="$(systemctl --user is-active "$u" 2>&1)" || act_rc=$?
  if [[ "$act_rc" -eq 0 && "$act_state" == "active" ]]; then
    systemctl --user stop "$u"
  elif [[ "$act_rc" -ne 3 || "$act_state" != "inactive" ]]; then
    echo "ABORT: systemctl --user is-active $u state='$act_state' rc=$act_rc" >&2
    exit 1
  fi

  en_rc=0
  en_state="$(systemctl --user is-enabled "$u" 2>&1)" || en_rc=$?
  if [[ "$u" == "tier0-marimo-workbench.service" ]]; then
    case "$en_state" in
      enabled)
        test "$en_rc" -eq 0
        systemctl --user disable "$u"
        ;;
      enabled-runtime)
        test "$en_rc" -eq 0
        systemctl --user disable --runtime "$u"
        ;;
      disabled|linked|linked-runtime)
        test "$en_rc" -eq 1
        ;;
      static|indirect|generated|alias)
        test "$en_rc" -eq 0
        ;;
      *)
        echo "ABORT: unexpected is-enabled state '$en_state' (rc=$en_rc) for persistent $u" >&2
        exit 1
        ;;
    esac

    post_act_rc=0
    post_act="$(systemctl --user is-active "$u" 2>&1)" || post_act_rc=$?
    if [[ "$post_act_rc" -ne 3 || "$post_act" != "inactive" ]]; then
      echo "ABORT: post-stop is-active failed for $u (rc=$post_act_rc state=$post_act)" >&2
      exit 1
    fi
    post_show_rc=0
    post_show="$(systemctl --user show -p ActiveState --value "$u" 2>&1)" || post_show_rc=$?
    if [[ "$post_show_rc" -ne 0 || "$post_show" != "inactive" ]]; then
      echo "ABORT: post-stop ActiveState check failed for $u (rc=$post_show_rc state=$post_show)" >&2
      exit 1
    fi
  else
    # Transient systemd-run units may remain transient (rc 0 or 1) or be garbage-collected (not-found rc 4) once stopped
    case "$en_state" in
      transient)
        if [[ "$en_rc" -ne 0 && "$en_rc" -ne 1 ]]; then
          echo "ABORT: unexpected is-enabled transient rc=$en_rc for $u" >&2
          exit 1
        fi
        ;;
      not-found)
        if [[ "$en_rc" -ne 4 ]]; then
          echo "ABORT: unexpected is-enabled not-found rc=$en_rc for $u" >&2
          exit 1
        fi
        ;;
      *)
        echo "ABORT: unexpected is-enabled state '$en_state' (rc=$en_rc) for transient $u" >&2
        exit 1
        ;;
    esac

    post_act_rc=0
    post_act="$(systemctl --user is-active "$u" 2>&1)" || post_act_rc=$?
    post_show_rc=0
    post_show="$(systemctl --user show -p ActiveState --value "$u" 2>&1)" || post_show_rc=$?
    post_load_rc=0
    post_load="$(systemctl --user show -p LoadState --value "$u" 2>&1)" || post_load_rc=$?
    if [[ "$post_show_rc" -ne 0 || "$post_show" != "inactive" || "$post_load_rc" -ne 0 || ( "$post_load" != "loaded" && "$post_load" != "not-found" ) ]]; then
      echo "ABORT: post-stop state check failed for $u (act_show=$post_show/$post_show_rc load=$post_load/$post_load_rc)" >&2
      exit 1
    fi
    if [[ "$post_act_rc" -eq 3 && "$post_act" == "inactive" && ( "$post_load" == "loaded" || "$post_load" == "not-found" ) ]]; then
      :
    elif [[ "$post_act_rc" -eq 4 && "$post_act" == "inactive" && "$post_load" == "not-found" ]]; then
      :
    else
      echo "ABORT: post-stop transient check failed for $u (rc=$post_act_rc state=$post_act load=$post_load)" >&2
      exit 1
    fi
  fi
done

# Fail-closed check: capture stderr too and require ss rc=0 with 0 lines
ss_out=""
ss_rc=0
ss_out="$(ss -H -ltn '( sport = :12718 or sport = :16902 )' 2>&1)" || ss_rc=$?
if [[ "$ss_rc" -ne 0 || -n "$ss_out" ]]; then
  echo "ABORT: ss failed (rc=$ss_rc) or unexpected TCP listeners remain on :12718/:16902" >&2
  exit 1
fi
echo "PASS: WSL :12718 and :16902 cleared."
```

### Rollback (WSL `:12718` & Note on Ephemeral `:16902`)

`tier0-marimo-workbench.service` is a persistent user unit and can be re-enabled directly; `tier0-openbb-finos-16902.service` and `tier0-finos-bridge-16902.service` were transient `systemd-run` units intentionally superseded by Step 4 (`tier0-openbb-backend.service` on `:16900`):

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
systemctl --user enable --now tier0-marimo-workbench.service
systemctl --user is-active --quiet tier0-marimo-workbench.service

ss_rb=""
http_code=""
curl_rc=1
for _ in $(seq 1 10); do
  ss_rb="$(ss -H -ltn 'src 127.0.0.1 and sport = :12718' 2>&1)"
  curl_rc=0
  http_code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:12718/ 2>/dev/null)" || curl_rc=$?
  if [[ -n "$ss_rb" && "$curl_rc" -eq 0 && "$http_code" == "200" ]]; then
    break
  fi
  sleep 1
done
test -n "$ss_rb"
curl_rc=0
http_code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:12718/)" || curl_rc=$?
test "$curl_rc" -eq 0
test "$http_code" = "200"
echo "ROLLED BACK: tier0-marimo-workbench.service active and serving HTTP 200 on 127.0.0.1:12718"
```

---

## Step 3 — Fast-Forward WSL `$HOME/noesis` to Signed `origin/main` [WSL]

**Host:** WSL2  
**Note:** `origin/main` commits carry GitHub's web-flow GPG signature (`B5690EEEBB952194`). Before fast-forwarding or touching `$HOME/noesis/.venv`, verify clean working tree, `main` branch, ancestry (`PREV_SHA` -> `TARGET_SHA`), **GitHub commit verification (`verified == true`)**, and **`TARGET_SHA:src/tier0_sota/risk.py` SHA-256** (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`). If `tier0-live-supervisor.service` runs in `fnox_wrapper` mode (`SUP_MODE=fnox_wrapper`), it resolves Python from `$HOME/noesis/.venv`; therefore, whenever `pyproject.toml` or `uv.lock` changes, BOTH Step 3 apply AND rollback **fail closed** unless `SUP_MODE == "direct_venv"`, `$HOME/noesis/.venv` is verified unshared with `SUP_EXE`, AND `OWNER_APPROVED_UV_SYNC=1` is exported during a quiet window.

### Inspect & Fast-Forward

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

branch_name="$(git -C "$HOME/noesis" rev-parse --abbrev-ref HEAD)"
if [[ "$branch_name" != "main" ]]; then
  echo "ABORT: $HOME/noesis is on branch '$branch_name', expected 'main'." >&2
  exit 1
fi

status_out="$(git -C "$HOME/noesis" status --porcelain)"
if [[ -n "$status_out" ]]; then
  echo "ABORT: $HOME/noesis working tree is dirty" >&2
  exit 1
fi

git -C "$HOME/noesis" fetch --prune origin
PREV_SHA="$(git -C "$HOME/noesis" rev-parse --verify 'HEAD^{commit}')"
TARGET_SHA="$(git -C "$HOME/noesis" rev-parse --verify 'origin/main^{commit}')"
git -C "$HOME/noesis" merge-base --is-ancestor "$PREV_SHA" "$TARGET_SHA"

# Verify GitHub signature on TARGET_SHA BEFORE fast-forward
sig_verified="$(gh api "repos/seathatflowsinourveins/noesis/commits/${TARGET_SHA}" --jq '.commit.verification.verified')"
if [[ "$sig_verified" != "true" ]]; then
  echo "ABORT: origin/main commit $TARGET_SHA GitHub signature verified=$sig_verified (expected true)." >&2
  exit 1
fi

# Verify TARGET_SHA risk.py SHA-256 BEFORE merging or syncing
target_risk_sha="$(git -C "$HOME/noesis" show "${TARGET_SHA}:src/tier0_sota/risk.py" | sha256sum | awk '{print $1}')"
if [[ "$target_risk_sha" != "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" ]]; then
  echo "ABORT: TARGET_SHA ($TARGET_SHA) risk.py SHA-256 mismatch: $target_risk_sha" >&2
  exit 1
fi

lock_diff="$(git -C "$HOME/noesis" diff --name-only "$PREV_SHA" "$TARGET_SHA" -- pyproject.toml uv.lock)"
if [[ -n "$lock_diff" ]]; then
  if [[ "${SUP_MODE:-}" != "direct_venv" ]]; then
    echo "ABORT: pyproject.toml/uv.lock changed ($lock_diff) while SUP_MODE=${SUP_MODE:-unknown} shares $HOME/noesis/.venv with tier0-live-supervisor." >&2
    exit 1
  fi
  noesis_rc=0
  noesis_py_real="$(readlink -e "$HOME/noesis/.venv/bin/python" 2>&1)" || noesis_rc=$?
  sup_rc=0
  sup_py_real="$(readlink -e "${SUP_EXE:-}" 2>&1)" || sup_rc=$?
  if [[ "$noesis_rc" -ne 0 || -z "$noesis_py_real" || "$sup_rc" -ne 0 || -z "$sup_py_real" || "$noesis_py_real" == "$sup_py_real" ]]; then
    echo "ABORT: failed to verify disjoint $HOME/noesis/.venv ($noesis_rc) vs supervisor ($sup_rc); refusing uv sync." >&2
    exit 1
  fi
  if [[ "${OWNER_APPROVED_UV_SYNC:-0}" != "1" ]]; then
    echo "ABORT: pyproject.toml/uv.lock changed ($lock_diff); stop non-live PAPER units during quiet window and re-run with OWNER_APPROVED_UV_SYNC=1." >&2
    exit 1
  fi
fi

{
  printf 'PREV_SHA=%q\n' "$PREV_SHA"
  printf 'TARGET_SHA=%q\n' "$TARGET_SHA"
  printf 'LOCK_DIFF=%q\n' "$lock_diff"
  printf 'SYNC_APPLIED=0\n'
} > "$BACKUP_DIR/repo_state.env"
chmod 600 "$BACKUP_DIR/repo_state.env"

git -C "$HOME/noesis" merge --ff-only "$TARGET_SHA"
NEW_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"
if [[ "$NEW_SHA" != "$TARGET_SHA" ]]; then
  echo "ABORT: HEAD ($NEW_SHA) != TARGET_SHA ($TARGET_SHA) after ff-only merge." >&2
  exit 1
fi

if [[ -n "$lock_diff" ]]; then
  printf 'SYNC_APPLIED=1\n' >> "$BACKUP_DIR/repo_state.env"
  UV_PROJECT_ENVIRONMENT="$HOME/noesis/.venv" uv --project "$HOME/noesis" sync --frozen
fi

grep -Fx "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847  $HOME/noesis/src/tier0_sota/risk.py" <(sha256sum "$HOME/noesis/src/tier0_sota/risk.py")
echo "PASS: $HOME/noesis fast-forwarded $PREV_SHA -> $TARGET_SHA"
```

### Rollback (Git Fast-Forward)

Do **not** use `git merge --ff-only "$PREV_SHA"` (a no-op when `HEAD` is ahead). Verify `branch == main`, clean tree, `HEAD == TARGET_SHA`, `$PREV_SHA` ancestry, and explicit `OWNER_APPROVED_UV_SYNC=1` if `SYNC_APPLIED=1` / lockfile differs:

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/repo_state.env"

branch_name="$(git -C "$HOME/noesis" rev-parse --abbrev-ref HEAD)"
if [[ "$branch_name" != "main" ]]; then
  echo "ABORT: $HOME/noesis is on branch '$branch_name', expected 'main'." >&2
  exit 1
fi

status_out="$(git -C "$HOME/noesis" status --porcelain)"
if [[ -n "$status_out" ]]; then
  echo "ABORT: working tree dirty; refusing hard reset." >&2
  exit 1
fi

cur_sha="$(git -C "$HOME/noesis" rev-parse HEAD)"
if [[ "$cur_sha" != "$TARGET_SHA" ]]; then
  echo "ABORT: HEAD ($cur_sha) != recorded TARGET_SHA ($TARGET_SHA)." >&2
  exit 1
fi

rollback_lock_diff="$(git -C "$HOME/noesis" diff --name-only "$PREV_SHA" HEAD -- pyproject.toml uv.lock)"
if [[ "${SYNC_APPLIED:-0}" == "1" || -n "$rollback_lock_diff" ]]; then
  if [[ "${SUP_MODE:-}" != "direct_venv" ]]; then
    echo "ABORT: rolling back past pyproject.toml/uv.lock change while SUP_MODE=${SUP_MODE:-unknown} shares $HOME/noesis/.venv is forbidden." >&2
    exit 1
  fi
  noesis_rc=0
  noesis_py_real="$(readlink -e "$HOME/noesis/.venv/bin/python" 2>&1)" || noesis_rc=$?
  sup_rc=0
  sup_py_real="$(readlink -e "${SUP_EXE:-}" 2>&1)" || sup_rc=$?
  if [[ "$noesis_rc" -ne 0 || -z "$noesis_py_real" || "$sup_rc" -ne 0 || -z "$sup_py_real" || "$noesis_py_real" == "$sup_py_real" ]]; then
    echo "ABORT: failed to verify disjoint $HOME/noesis/.venv ($noesis_rc) vs supervisor ($sup_rc); refusing rollback uv sync." >&2
    exit 1
  fi
  if [[ "${OWNER_APPROVED_UV_SYNC:-0}" != "1" ]]; then
    echo "ABORT: rolling back past pyproject.toml/uv.lock change requires quiet window + OWNER_APPROVED_UV_SYNC=1." >&2
    exit 1
  fi
fi

git -C "$HOME/noesis" merge-base --is-ancestor "$PREV_SHA" HEAD
git -C "$HOME/noesis" reset --hard "$PREV_SHA"
if [[ "$(git -C "$HOME/noesis" rev-parse HEAD)" != "$PREV_SHA" ]]; then
  echo "ABORT: rollback HEAD mismatch." >&2
  exit 1
fi

if [[ "${SYNC_APPLIED:-0}" == "1" || -n "$rollback_lock_diff" ]]; then
  UV_PROJECT_ENVIRONMENT="$HOME/noesis/.venv" uv --project "$HOME/noesis" sync --frozen
fi
echo "ROLLED BACK: $HOME/noesis restored to $PREV_SHA"
```

---

## Step 4 — Converge `tier0-openbb-backend.service` (`:16900`) onto Repo `~/noesis/src` & Archive Stale `/sota-data/openbb-tier0-backend` [WSL]

**Host:** WSL2  
**Goal:** Distinguish `sudo` errors vs true absence (`sudo /usr/bin/env bash -c ...`), reject non-regular files/symlinks (avoiding `/dev/null` `chmod` dereference) and reject unsupported initial enablement (`masked`) **BEFORE** any copy/chmod/mutation, capture redacted allowlisted unit metadata only (zero `ExecStart`/`Environment`), verify `127.0.0.1:16900` `MainPID` socket ownership + `--app-dir $HOME/noesis/src` + strict HTTP `200` `/widgets.json` (`>= 32` keys) before archiving stale backend, and verify exact restored enablement + active readiness on rollback.

### Backup Existing Systemd Unit, Drop-ins & Service State (Fail-Closed, Redacted Metadata)

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

mkdir -p "$BACKUP_DIR/openbb-systemd"
chmod 700 "$BACKUP_DIR/openbb-systemd"
UNIT_EXISTED=0
UNIT_ETC_EXISTED=0
DROPIN_DIR_EXISTED=0
UNIT_ACTIVE_BEFORE="inactive"
UNIT_ENABLED_BEFORE="disabled"
UNIT_FRAG_BEFORE=""

unit_etc="/etc/systemd/system/tier0-openbb-backend.service"
dropin_dir="/etc/systemd/system/tier0-openbb-backend.service.d"

load_rc=0
load_state="$(systemctl show -p LoadState --value tier0-openbb-backend.service 2>&1)" || load_rc=$?
if [[ "$load_rc" -ne 0 ]]; then
  echo "ABORT: systemctl show LoadState failed (rc=$load_rc)" >&2
  exit 1
fi
frag_rc=0
UNIT_FRAG_BEFORE="$(systemctl show -p FragmentPath --value tier0-openbb-backend.service 2>&1)" || frag_rc=$?
if [[ "$frag_rc" -ne 0 ]]; then
  echo "ABORT: systemctl show FragmentPath failed (rc=$frag_rc)" >&2
  exit 1
fi

# Single atomic sudo inspection so sudo failure cannot mimic ABSENT
etc_kind="$(sudo /usr/bin/env bash -c 'if [ -L "$1" ]; then echo SYMLINK; elif [ -f "$1" ]; then echo REGULAR; elif [ -e "$1" ]; then stat -c "%F" "$1"; else echo ABSENT; fi' _ "$unit_etc")"
if [[ "$etc_kind" == "SYMLINK" || ( "$etc_kind" != "ABSENT" && "$etc_kind" != "REGULAR" ) ]]; then
  echo "ABORT: $unit_etc has unsupported file type '$etc_kind' (refusing symlink/masked copy or chmod)" >&2
  exit 1
fi

if [[ "$load_state" == "loaded" ]]; then
  UNIT_EXISTED=1
  active_rc=0
  UNIT_ACTIVE_BEFORE="$(systemctl is-active tier0-openbb-backend.service 2>&1)" || active_rc=$?
  if [[ "$active_rc" -eq 0 ]]; then
    test "$UNIT_ACTIVE_BEFORE" = "active"
  elif [[ "$active_rc" -eq 3 ]]; then
    test "$UNIT_ACTIVE_BEFORE" = "inactive"
  else
    echo "ABORT: systemctl is-active failed (rc=$active_rc state=$UNIT_ACTIVE_BEFORE)" >&2
    exit 1
  fi

  enabled_rc=0
  UNIT_ENABLED_BEFORE="$(systemctl is-enabled tier0-openbb-backend.service 2>&1)" || enabled_rc=$?
  case "$UNIT_ENABLED_BEFORE" in
    enabled|enabled-runtime|static|indirect)
      test "$enabled_rc" -eq 0
      ;;
    disabled)
      test "$enabled_rc" -eq 1
      ;;
    *)
      echo "ABORT: unsupported initial enablement state '$UNIT_ENABLED_BEFORE' (rc=$enabled_rc); refusing mutation" >&2
      exit 1
      ;;
  esac
elif [[ "$load_state" == "not-found" ]]; then
  if [[ "$etc_kind" != "ABSENT" ]]; then
    echo "ABORT: $unit_etc has '$etc_kind' while LoadState=not-found" >&2
    exit 1
  fi
else
  echo "ABORT: unsupported tier0-openbb-backend.service LoadState='$load_state'" >&2
  exit 1
fi

# Copy regular unit file ONLY when LoadState == "loaded", etc_kind == "REGULAR",
# zero raw secrets/EnvironmentFile exist, AND capture original octal permissions for rollback
UNIT_ETC_MODE="0644"
DROPIN_DIR_MODE="0755"
: > "$BACKUP_DIR/openbb_dropins_meta.tsv"
chmod 600 "$BACKUP_DIR/openbb_dropins_meta.tsv"

validate_safe_openbb_unit() {
  local target_file="$1"
  sudo python3 -I - "$target_file" <<'PY'
import re, shlex, sys
path = sys.argv[1]
allowed_sections = {"[Unit]", "[Service]", "[Install]"}
allowed_keys = {
    "Description", "After", "Wants", "Requires", "Documentation", "ConditionPathExists",
    "Type", "User", "Group", "WorkingDirectory", "ExecStartPre", "ExecStart", "ExecStopPost",
    "Restart", "RestartSec", "TimeoutStartSec", "TimeoutStopSec", "SuccessExitStatus", "KillMode",
    "StandardOutput", "StandardError", "SyslogIdentifier", "Environment", "Nice", "IOSchedulingClass",
    "LimitNOFILE", "MemoryMax", "MemoryHigh", "MemoryLow", "MemoryMin", "CPUQuota", "CPUWeight",
    "OOMScoreAdjust", "ManagedOOMPreference", "NoNewPrivileges", "PrivateTmp", "WantedBy",
}
safe_env_validators = {
    "PYTHONDONTWRITEBYTECODE": lambda v: v in ("0", "1"),
    "PYTHONUNBUFFERED": lambda v: v in ("0", "1"),
    "LIVE_EXECUTION_ENABLED": lambda v: v == "false",
    "OMP_NUM_THREADS": lambda v: v.isdigit() and 1 <= int(v) <= 64,
    "OPENBLAS_NUM_THREADS": lambda v: v.isdigit() and 1 <= int(v) <= 64,
    "HOST": lambda v: v in ("127.0.0.1", "localhost", "::1"),
    "OPENBB_HOST": lambda v: v in ("127.0.0.1", "localhost", "::1"),
    "PORT": lambda v: v.isdigit() and 1 <= int(v) <= 65535,
    "OPENBB_PORT": lambda v: v.isdigit() and 1 <= int(v) <= 65535,
    "PYTHONPATH": lambda v: bool(v) and "://" not in v and "@" not in v,
    "TIER0_REPO_ROOT": lambda v: bool(v) and "://" not in v and "@" not in v,
    "TIER0_DATA_ROOT": lambda v: bool(v) and "://" not in v and "@" not in v,
}
secret_re = re.compile(
    r"(secret|token|password|passwd|credential|api[_-]?key|age\.txt|\.env|fnox\b|://[^/\s:@]+:[^/\s@]+@)",
    re.IGNORECASE,
)
with open(path, encoding="utf-8") as fh:
    buf = ""
    start_ln = 1
    logical = []
    for lineno, raw in enumerate(fh, 1):
        stripped = raw.rstrip("\r\n")
        if secret_re.search(stripped):
            raise SystemExit(f"ABORT: potential secret/credential in {path}:{lineno}")
        if not buf:
            if not stripped.strip() or stripped.lstrip().startswith(("#", ";")):
                continue
            start_ln = lineno
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
            continue
        full = (buf + stripped).strip()
        buf = ""
        if full:
            logical.append((start_ln, full))
    if buf.strip():
        logical.append((start_ln, buf.strip()))

for lineno, line in logical:
    if line.startswith("[") and line.endswith("]"):
        if line not in allowed_sections:
            raise SystemExit(f"ABORT: unexpected section {line!r} in {path}:{lineno}")
        continue
    if "=" not in line:
        raise SystemExit(f"ABORT: malformed line in {path}:{lineno}")
    key, val = (p.strip() for p in line.split("=", 1))
    if key not in allowed_keys:
        raise SystemExit(f"ABORT: disallowed directive {key!r} (possible EnvironmentFile/secret) in {path}:{lineno}")
    if secret_re.search(val) or re.search(r"\bLIVE_EXECUTION_ENABLED\s*=\s*(?!false(?:\b|[\s'\";]))", val):
        raise SystemExit(f"ABORT: unsafe LIVE_EXECUTION_ENABLED or secret in {path}:{lineno}")
    if key == "Environment":
        for tok in shlex.split(val, posix=True):
            if "=" not in tok:
                raise SystemExit(f"ABORT: invalid Environment token in {path}:{lineno}")
            ek, ev = tok.split("=", 1)
            vfn = safe_env_validators.get(ek)
            if vfn is None or not vfn(ev):
                raise SystemExit(f"ABORT: unsafe/unexpected Environment key or value for {ek!r} in {path}:{lineno}")
    elif key == "ExecStart":
        if "/bin/false" in val or "/bin/true" in val or not (
            "tier0_sota.openbb_backend.main:app" in val or "openbb" in val
        ):
            raise SystemExit(f"ABORT: unexpected ExecStart command in {path}:{lineno}")
PY
}

if [[ "$load_state" == "loaded" && "$etc_kind" == "REGULAR" ]]; then
  UNIT_ETC_EXISTED=1
  validate_safe_openbb_unit "$unit_etc"
  UNIT_ETC_MODE="$(sudo stat -c '%a' "$unit_etc")"
  grep -qE '^[0-7]{3,4}$' <<<"$UNIT_ETC_MODE"
  if ! sudo cp "$unit_etc" "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service"; then
    echo "ABORT: failed to back up $unit_etc" >&2
    exit 1
  fi
  sudo chmod 600 "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service"
fi

dropin_kind="$(sudo /usr/bin/env bash -c 'if [ -L "$1" ]; then echo SYMLINK; elif [ -d "$1" ]; then echo DIR; elif [ -e "$1" ]; then stat -c "%F" "$1"; else echo ABSENT; fi' _ "$dropin_dir")"
if [[ "$dropin_kind" == "DIR" ]]; then
  DROPIN_DIR_EXISTED=1
  DROPIN_DIR_MODE="$(sudo stat -c '%a' "$dropin_dir")"
  grep -qE '^[0-7]{3,4}$' <<<"$DROPIN_DIR_MODE"
  mkdir -p "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d"
  chmod 700 "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d"
  bad_entries="$(sudo find "$dropin_dir" -mindepth 1 \( -type l -o -not -type f -o -not -name '*.conf' \) 2>&1)"
  if [[ -n "$bad_entries" ]]; then
    echo "ABORT: unexpected non-regular or non-.conf entries in $dropin_dir" >&2
    exit 1
  fi
  dropin_confs="$(sudo find "$dropin_dir" -maxdepth 1 -type f -name '*.conf' 2>&1)"
  while IFS= read -r df; do
    [[ -z "$df" ]] && continue
    validate_safe_openbb_unit "$df"
    dmode="$(sudo stat -c '%a' "$df")"
    grep -qE '^[0-7]{3,4}$' <<<"$dmode"
    dbase="$(basename "$df")"
    sudo cp "$df" "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d/${dbase}"
    sudo chmod 600 "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d/${dbase}"
    printf '%s\t%s\n' "$dmode" "$dbase" >> "$BACKUP_DIR/openbb_dropins_meta.tsv"
  done <<<"$dropin_confs"
elif [[ "$dropin_kind" != "ABSENT" ]]; then
  echo "ABORT: unexpected $dropin_dir type '$dropin_kind'" >&2
  exit 1
fi

{
  printf 'UNIT_EXISTED=%q\n' "$UNIT_EXISTED"
  printf 'UNIT_ETC_EXISTED=%q\n' "$UNIT_ETC_EXISTED"
  printf 'UNIT_ETC_MODE=%q\n' "$UNIT_ETC_MODE"
  printf 'DROPIN_DIR_EXISTED=%q\n' "$DROPIN_DIR_EXISTED"
  printf 'DROPIN_DIR_MODE=%q\n' "$DROPIN_DIR_MODE"
  printf 'UNIT_ACTIVE_BEFORE=%q\n' "$UNIT_ACTIVE_BEFORE"
  printf 'UNIT_ENABLED_BEFORE=%q\n' "$UNIT_ENABLED_BEFORE"
  printf 'UNIT_FRAG_BEFORE=%q\n' "$UNIT_FRAG_BEFORE"
} > "$BACKUP_DIR/openbb_systemd_meta.env"
chmod 600 "$BACKUP_DIR/openbb_systemd_meta.env"
# Redacted allowlisted metadata ONLY (zero Environment= or raw ExecStart= cmdline args)
systemctl show -p Id,LoadState,ActiveState,UnitFileState,User,Group,WorkingDirectory,FragmentPath,DropInPaths tier0-openbb-backend.service > "$BACKUP_DIR/openbb-systemd/before.meta"
chmod 600 "$BACKUP_DIR/openbb-systemd/before.meta"
```

### Apply

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

svc_user="$(id -un)"
svc_group="$(id -gn)"

# Remove legacy drop-ins pointing to stale sota-data/openbb-tier0-backend and install tracked unit
sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
sudo install -m 0644 "$HOME/noesis/ops/systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service

# Ensure system unit runs under the repo-owner account when WorkingDirectory=~ is expanded
sudo install -d -m 0755 /etc/systemd/system/tier0-openbb-backend.service.d
printf '[Service]\nUser=%s\nGroup=%s\n' "$svc_user" "$svc_group" | \
  sudo tee /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf > /dev/null
sudo chmod 0644 /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf

sudo systemd-analyze verify --man=no /etc/systemd/system/tier0-openbb-backend.service
sudo systemctl daemon-reload
sudo systemctl enable --now tier0-openbb-backend.service
sudo systemctl restart tier0-openbb-backend.service
sudo systemctl is-active --quiet tier0-openbb-backend.service

active_exec="$(systemctl show -p ExecStart --value tier0-openbb-backend.service)"
if grep -q 'openbb-tier0-backend' <<<"$active_exec"; then
  echo "ABORT: active ExecStart still references stale openbb-tier0-backend" >&2
  exit 1
fi
if ! grep -q 'tier0_sota.openbb_backend.main:app' <<<"$active_exec"; then
  echo "ABORT: active ExecStart missing tier0_sota.openbb_backend.main:app" >&2
  exit 1
fi

main_pid="$(systemctl show -p MainPID --value tier0-openbb-backend.service)"
test "$main_pid" -gt 1
ss_16900=""
for _ in $(seq 1 15); do
  ss_16900="$(sudo ss -H -ltnp 'src 127.0.0.1 and sport = :16900' 2>&1)"
  if grep -qE "pid=${main_pid}([^0-9]|$)" <<<"$ss_16900"; then
    break
  fi
  sleep 1
done
if ! grep -qE "pid=${main_pid}([^0-9]|$)" <<<"$ss_16900"; then
  echo "ABORT: 127.0.0.1:16900 listener not owned by MainPID=$main_pid" >&2
  exit 1
fi

cmdline="$(tr '\0' ' ' < "/proc/${main_pid}/cmdline")"
if grep -q 'openbb-tier0-backend' <<<"$cmdline"; then
  echo "ABORT: live PID $main_pid cmdline references stale openbb-tier0-backend" >&2
  exit 1
fi
if ! grep -qE -- "--app-dir[[:space:]]+$HOME/noesis/src([[:space:]]|$)" <<<"$cmdline"; then
  echo "ABORT: live PID $main_pid cmdline missing exact --app-dir $HOME/noesis/src" >&2
  exit 1
fi
if ! grep -q 'tier0_sota.openbb_backend.main:app' <<<"$cmdline"; then
  echo "ABORT: live PID $main_pid cmdline missing tier0_sota.openbb_backend.main:app" >&2
  exit 1
fi

curl_rc=0
widgets_code="$(curl --noproxy '*' -sS -o "$BACKUP_DIR/widgets_16900.json" -w '%{http_code}' --max-time 5 "http://127.0.0.1:16900/widgets.json")" || curl_rc=$?
if [[ "$curl_rc" -ne 0 || "$widgets_code" != "200" ]]; then
  echo "ABORT: expected curl rc=0 + HTTP 200 on :16900/widgets.json (rc=$curl_rc code=$widgets_code)" >&2
  exit 1
fi
jq -se 'length == 1 and (.[0] | type == "object" and (keys | length) >= 32)' "$BACKUP_DIR/widgets_16900.json" > /dev/null
widget_count="$(jq -s '.[0] | keys | length' "$BACKUP_DIR/widgets_16900.json")"
echo "PASS: OpenBB 127.0.0.1:16900 (pid=$main_pid) HTTP 200 serving $widget_count widgets from $HOME/noesis/src"

if [[ -d "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$HOME/sota-data/openbb-tier0-backend" "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"
fi
```

### Rollback (OpenBB Systemd & Archive, Verified Enablement + Active Readiness)

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/openbb_systemd_meta.env"

retired_dir="$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"
if [[ -d "$retired_dir" && ! -e "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$retired_dir" "$HOME/sota-data/openbb-tier0-backend"
fi

# Clear apply-added persistent & runtime enablement cleanly (reject unexpected rc/state combinations)
cur_en_rc=0
cur_en="$(systemctl is-enabled tier0-openbb-backend.service 2>&1)" || cur_en_rc=$?
if [[ "$cur_en_rc" -eq 0 && "$cur_en" == "enabled" ]]; then
  sudo systemctl disable tier0-openbb-backend.service
elif [[ "$cur_en_rc" -eq 0 && "$cur_en" == "enabled-runtime" ]]; then
  sudo systemctl disable --runtime tier0-openbb-backend.service
elif [[ "$cur_en_rc" -eq 1 && "$cur_en" == "disabled" ]]; then
  :
elif [[ "$cur_en_rc" -eq 0 && ( "$cur_en" == "static" || "$cur_en" == "indirect" || "$cur_en" == "generated" || "$cur_en" == "alias" ) ]]; then
  :
elif [[ "$cur_en_rc" -eq 4 && "$cur_en" == "not-found" ]]; then
  :
else
  echo "ABORT: unexpected systemctl is-enabled result (rc=$cur_en_rc state=$cur_en)" >&2
  exit 1
fi

if [[ "$DROPIN_DIR_EXISTED" == "1" ]]; then
  grep -qE '^[0-7]{3,4}$' <<<"$DROPIN_DIR_MODE"
  test -f "$BACKUP_DIR/openbb_dropins_meta.tsv"
  python3 -I - "$BACKUP_DIR/openbb_dropins_meta.tsv" "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" <<'PY'
import os, re, sys
tsv_path, bak_dir = sys.argv[1:3]
raw = open(tsv_path, "rb").read()
if raw and not raw.endswith(b"\n"):
    raise SystemExit("ABORT: openbb_dropins_meta.tsv truncated (missing trailing newline)")
for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
    parts = line.split("\t")
    if len(parts) != 2 or not re.fullmatch(r"[0-7]{3,4}", parts[0]) or not re.fullmatch(r"[A-Za-z0-9._-]+\.conf", parts[1]):
        raise SystemExit(f"ABORT: malformed openbb_dropins_meta.tsv line {lineno}")
    if not os.path.isfile(os.path.join(bak_dir, parts[1])):
        raise SystemExit(f"ABORT: missing drop-in backup {parts[1]}")
PY
fi
if [[ "$UNIT_EXISTED" == "1" && "$UNIT_ETC_EXISTED" == "1" ]]; then
  grep -qE '^[0-7]{3,4}$' <<<"$UNIT_ETC_MODE"
  test -f "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service"
fi

sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
if [[ "$DROPIN_DIR_EXISTED" == "1" ]]; then
  sudo install -d -m "$DROPIN_DIR_MODE" /etc/systemd/system/tier0-openbb-backend.service.d
  while IFS=$'\t' read -r dmode dbase; do
    [[ -n "$dbase" ]] || continue
    sudo install -m "$dmode" "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d/${dbase}" "/etc/systemd/system/tier0-openbb-backend.service.d/${dbase}"
  done < "$BACKUP_DIR/openbb_dropins_meta.tsv"
fi

if [[ "$UNIT_EXISTED" == "1" ]]; then
  sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
  if [[ "$UNIT_ETC_EXISTED" == "1" ]]; then
    grep -qE '^[0-7]{3,4}$' <<<"$UNIT_ETC_MODE"
    sudo install -m "$UNIT_ETC_MODE" "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
  fi
  sudo systemctl daemon-reload
  case "$UNIT_ENABLED_BEFORE" in
    enabled)
      sudo systemctl enable tier0-openbb-backend.service
      ;;
    enabled-runtime)
      sudo systemctl enable --runtime tier0-openbb-backend.service
      ;;
    disabled|static|indirect)
      ;;
    *)
      echo "ABORT: unsupported prior state '$UNIT_ENABLED_BEFORE'" >&2
      exit 1
      ;;
  esac
  restored_rc=0
  restored_en="$(systemctl is-enabled tier0-openbb-backend.service 2>&1)" || restored_rc=$?
  test "$restored_en" = "$UNIT_ENABLED_BEFORE"
  if [[ "$UNIT_ENABLED_BEFORE" == "disabled" ]]; then
    test "$restored_rc" -eq 1
  else
    test "$restored_rc" -eq 0
  fi

  if [[ "$UNIT_ACTIVE_BEFORE" == "active" ]]; then
    sudo systemctl restart tier0-openbb-backend.service
    sudo systemctl is-active --quiet tier0-openbb-backend.service
    rb_pid_rc=0
    rb_pid="$(systemctl show -p MainPID --value tier0-openbb-backend.service 2>&1)" || rb_pid_rc=$?
    test "$rb_pid_rc" -eq 0
    test "$rb_pid" -gt 1
    rb_ss=""
    for _ in $(seq 1 15); do
      rb_ss="$(sudo ss -H -ltnp 'src 127.0.0.1 and sport = :16900' 2>&1)"
      if grep -qE "pid=${rb_pid}([^0-9]|$)" <<<"$rb_ss"; then
        break
      fi
      sleep 1
    done
    grep -qE "pid=${rb_pid}([^0-9]|$)" <<<"$rb_ss"
    rb_rc=0
    rb_code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:16900/widgets.json")" || rb_rc=$?
    test "$rb_rc" -eq 0
    test "$rb_code" = "200"
  else
    cur_act_rc=0
    cur_act="$(systemctl is-active tier0-openbb-backend.service 2>&1)" || cur_act_rc=$?
    if [[ "$cur_act_rc" -eq 0 && "$cur_act" == "active" ]]; then
      sudo systemctl stop tier0-openbb-backend.service
    elif [[ "$cur_act_rc" -ne 3 || "$cur_act" != "inactive" ]]; then
      echo "ABORT: unexpected is-active state '$cur_act' rc=$cur_act_rc" >&2
      exit 1
    fi
    act_show_rc=0
    act_show="$(systemctl show -p ActiveState --value tier0-openbb-backend.service 2>&1)" || act_show_rc=$?
    if [[ "$act_show_rc" -ne 0 || "$act_show" != "inactive" ]]; then
      echo "ABORT: rollback ActiveState check failed (rc=$act_show_rc state=$act_show)" >&2
      exit 1
    fi
  fi
else
  cur_act_rc=0
  cur_act="$(systemctl is-active tier0-openbb-backend.service 2>&1)" || cur_act_rc=$?
  if [[ "$cur_act_rc" -eq 0 && "$cur_act" == "active" ]]; then
    sudo systemctl stop tier0-openbb-backend.service
  elif [[ ( "$cur_act_rc" -ne 3 && "$cur_act_rc" -ne 4 ) || "$cur_act" != "inactive" ]]; then
    echo "ABORT: unexpected is-active state '$cur_act' rc=$cur_act_rc" >&2
    exit 1
  fi
  sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
  sudo systemctl daemon-reload
  ls_show_rc=0
  ls_show="$(systemctl show -p LoadState --value tier0-openbb-backend.service 2>&1)" || ls_show_rc=$?
  if [[ "$ls_show_rc" -ne 0 || "$ls_show" != "not-found" ]]; then
    echo "ABORT: rollback LoadState check failed (rc=$ls_show_rc state=$ls_show)" >&2
    exit 1
  fi
fi
```

---

## Step 5 — Recreate OTel/Grafana Containers & Verify `17/17` Guard (`15/15` HTTP `200` Portals + Single-Pass Custody) [WSL]

**Host:** WSL2  
**Prerequisite:** Programmatically verify with strict Python type checks that PR `#524` (`logs/filelog` pipeline + `memory_limiter` integer `limit_mib <= 256` in `docker/otel-collector-config.yaml`) and PR `#525` (`otel/opentelemetry-collector-contrib:0.167.0@sha256:...` in `docker/compose.sota.yml`) are already present in `$HOME/noesis` before recreating containers.

### Backup Redacted Container Metadata & Verify PR `#524` / `#525` Prerequisites (Fail-Closed)

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

# Filter docker inspect strictly via pipeline so Config.Env never touches disk or bash here-strings
redacted_containers="$(docker inspect docker-telemetry-exporter-1 docker-grafana-1 | jq -c '
  if (type == "array" and length == 2) then
    [.[] | {Name, Image, ConfigImage: .Config.Image, Status: .State.Status, Health: (.State.Health.Status? // null)}]
  else
    error("expected 2 containers")
  end
')"
printf '%s\n' "$redacted_containers" | jq -se '
  length == 1
  and (.[0] | type == "array" and length == 2)
  and ([.[0][] | .Name] | sort == ["/docker-grafana-1", "/docker-telemetry-exporter-1"])
' >/dev/null
printf '%s\n' "$redacted_containers" | jq '.' > "$BACKUP_DIR/containers_before.json"
chmod 600 "$BACKUP_DIR/containers_before.json"

"$HOME/noesis/.venv/bin/python" -I - "$HOME/noesis/docker/compose.sota.yml" "$HOME/noesis/docker/otel-collector-config.yaml" <<'PY'
import re, sys, yaml

with open(sys.argv[1], encoding="utf-8") as fh:
    compose = yaml.safe_load(fh)
if not isinstance(compose, dict):
    raise SystemExit("ABORT: compose.sota.yml root is not a mapping")
img = compose.get("services", {}).get("telemetry-exporter", {}).get("image")
if not isinstance(img, str) or not re.fullmatch(
    r"otel/opentelemetry-collector-contrib:0\.167\.0@sha256:[0-9a-f]{64}", img
):
    raise SystemExit(f"ABORT: PR #525 missing/unpinned; telemetry-exporter image={img!r}")

with open(sys.argv[2], encoding="utf-8") as fh:
    otel = yaml.safe_load(fh)
if not isinstance(otel, dict):
    raise SystemExit("ABORT: otel-collector-config.yaml root is not a mapping")
limit_mib = otel.get("processors", {}).get("memory_limiter", {}).get("limit_mib")
if not (isinstance(limit_mib, int) and not isinstance(limit_mib, bool) and 0 < limit_mib <= 256):
    raise SystemExit(f"ABORT: PR #524 memory_limiter limit_mib invalid: {limit_mib!r}")
filelog_pipe = otel.get("service", {}).get("pipelines", {}).get("logs/filelog")
if not isinstance(filelog_pipe, dict) or filelog_pipe.get("receivers") != ["filelog"]:
    raise SystemExit("ABORT: PR #524 logs/filelog receivers invalid")
procs = filelog_pipe.get("processors")
if not isinstance(procs, list) or "memory_limiter" not in procs or "batch/logs" in procs:
    raise SystemExit("ABORT: PR #524 logs/filelog processors invalid")
print("PASS: PR #524 and PR #525 prerequisites verified in $HOME/noesis/docker/")
PY
```

### Apply & Verify `17/17` Guard + Strict HTTP `200` Portals + Single-Pass In-Memory Custody

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/repo_state.env"

docker compose -f "$HOME/noesis/docker/compose.sota.yml" up -d --force-recreate telemetry-exporter grafana

check_http_200() {
  local url="$1"
  local rc=0
  local code="000"
  code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 3 "$url" 2>/dev/null)" || rc=$?
  test "$rc" -eq 0 && test "$code" = "200"
}

ready_ok=0
for _ in $(seq 1 15); do
  if check_http_200 "http://127.0.0.1:13133/" \
     && check_http_200 "http://127.0.0.1:9464/metrics" \
     && check_http_200 "http://127.0.0.1:13001/api/health"; then
    ready_ok=1
    break
  fi
  sleep 2
done
test "$ready_ok" -eq 1

# Re-run workstation SOTA guard (Type=oneshot; check Result & ExecMainStatus, not status exit code)
sudo systemctl start tier0-workstation-sota-guard.service
guard_result="$(systemctl show -p Result --value tier0-workstation-sota-guard.service)"
guard_rc="$(systemctl show -p ExecMainStatus --value tier0-workstation-sota-guard.service)"
if [[ "$guard_result" != "success" || "$guard_rc" != "0" ]]; then
  echo "ABORT: guard service failed (Result=$guard_result, ExecMainStatus=$guard_rc)" >&2
  exit 1
fi

# Direct strict HTTP 200 verification across all 15 local portal endpoints (rejecting 3xx redirects)
portal_urls=(
  "http://127.0.0.1:19200/"
  "http://127.0.0.1:18010/"
  "http://127.0.0.1:15000/"
  "http://127.0.0.1:13000/"
  "http://127.0.0.1:18080/dashboard"
  "http://127.0.0.1:17575/"
  "http://127.0.0.1:19090/-/ready"
  "http://127.0.0.1:13001/"
  "http://127.0.0.1:9464/metrics"
  "http://127.0.0.1:18793/"
  "http://127.0.0.1:11420/"
  "http://127.0.0.1:8000/health"
  "http://127.0.0.1:16900/"
  "http://127.0.0.1:4213/"
  "http://127.0.0.1:13133/"
)
for purl in "${portal_urls[@]}"; do
  if ! check_http_200 "$purl"; then
    echo "ABORT: strict HTTP 200 check failed for portal $purl" >&2
    exit 1
  fi
done

# Stage immutable (0444) snapshots once across all custody/guard files, then verify in ONE Python pass
snap_dir="$BACKUP_DIR/snapshots"
mkdir -p "$snap_dir"
chmod 700 "$snap_dir"
guard_src="$HOME/sota-data/manifests/workstation_preflight_resume_manifest.json"
paper_src="$HOME/sota-data/manifests/paper_farm_live_performance_manifest.json"
paper_sha_src="$HOME/sota-data/manifests/paper_farm_live_performance_manifest.json.sha256"
pa1_src="$HOME/sota-data/manifests/alpaca_pa1_live_automation_status.json"
live_src="$HOME/sota-data/manifests/live_lane_performance_manifest.json"
live_cov_src="$HOME/sota-data/live/manifests/lossless_coverage_manifest.json"
paper_cov_src="$HOME/sota-data/manifests/lossless_coverage_manifest.json"
ibkr_src="$HOME/sota-data/manifests/ibkr_du_4002_live_automation_status.json"
script_src="$HOME/noesis/scripts/preflight_resume.sh"

for req_src in "$guard_src" "$paper_src" "$paper_sha_src" "$pa1_src" "$live_src" "$live_cov_src" "$paper_cov_src" "$ibkr_src" "$script_src"; do
  test -f "$req_src"
done
install -m 0444 "$guard_src" "${snap_dir}/workstation_preflight_resume_manifest.json"
install -m 0444 "$paper_src" "${snap_dir}/paper_farm_live_performance_manifest.json"
install -m 0444 "$paper_sha_src" "${snap_dir}/paper_farm_live_performance_manifest.json.sha256"
install -m 0444 "$pa1_src" "${snap_dir}/alpaca_pa1_live_automation_status.json"
install -m 0444 "$live_src" "${snap_dir}/live_lane_performance_manifest.json"
install -m 0444 "$live_cov_src" "${snap_dir}/live_lossless_coverage_manifest.json"
install -m 0444 "$paper_cov_src" "${snap_dir}/paper_lossless_coverage_manifest.json"
install -m 0444 "$ibkr_src" "${snap_dir}/ibkr_du_4002_live_automation_status.json"
install -m 0444 "$script_src" "${snap_dir}/preflight_resume.sh"

python3 -I -S - "$snap_dir" "$TARGET_SHA" "$ROLLOUT_START_UTC" <<'PY'
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib, json, os, re, sys

snap_dir, target_sha, start_iso = sys.argv[1:4]
now_utc = datetime.now(timezone.utc)

def parse_utc(val: object, label: str) -> datetime:
    if not isinstance(val, str) or not val or "T" not in val:
        raise SystemExit(f"Invalid timestamp: {label}")
    dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise SystemExit(f"Non-UTC timestamp: {label}")
    return dt

def reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for k, v in pairs:
        if k in obj:
            raise SystemExit(f"Duplicate JSON key detected: {k!r}")
        obj[k] = v
    return obj

def require_zero_int(val: object, label: str) -> None:
    if type(val) is not int or val != 0:
        raise SystemExit(f"{label} must be strict int 0 (got type={type(val).__name__})")

def require_fresh(
    val: object,
    label: str,
    max_age_s: float = 900.0,
    max_future_s: float = 60.0,
    strict_max_age: bool = False,
) -> datetime:
    dt = parse_utc(val, label)
    age_s = (now_utc - dt).total_seconds()
    if age_s < -max_future_s or (age_s >= max_age_s if strict_max_age else age_s > max_age_s):
        raise SystemExit(f"Stale or future timestamp: {label}")
    return dt

def load_once(name: str) -> tuple[dict[str, object], str]:
    path = os.path.join(snap_dir, name)
    with open(path, "rb") as fh:
        raw = fh.read()
    digest = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=reject_dup_keys)
    if not isinstance(doc, dict):
        raise SystemExit(f"{name}: expected JSON object")
    return doc, digest

start_dt = parse_utc(start_iso, "ROLLOUT_START_UTC")
with open(os.path.join(snap_dir, "preflight_resume.sh"), "rb") as sfh:
    script_sha = hashlib.sha256(sfh.read()).hexdigest()

guard_doc, guard_sha = load_once("workstation_preflight_resume_manifest.json")
paper_doc, paper_sha = load_once("paper_farm_live_performance_manifest.json")
pa1_lane_doc, pa1_sha = load_once("alpaca_pa1_live_automation_status.json")
live_doc, live_sha = load_once("live_lane_performance_manifest.json")
live_cov_doc, live_cov_sha = load_once("live_lossless_coverage_manifest.json")
paper_cov_doc, paper_cov_sha = load_once("paper_lossless_coverage_manifest.json")
ibkr_doc, ibkr_sha = load_once("ibkr_du_4002_live_automation_status.json")

with open(os.path.join(snap_dir, "paper_farm_live_performance_manifest.json.sha256"), encoding="utf-8") as wfh:
    witness_parts = wfh.read().strip().split()
if len(witness_parts) != 2 or witness_parts[0] != paper_sha or witness_parts[1] != "paper_farm_live_performance_manifest.json":
    raise SystemExit("paper_farm SHA-256 witness file mismatch")

paper_body = {k: v for k, v in paper_doc.items() if k != "payload_sha256"}
expected_payload_sha = hashlib.sha256(
    json.dumps(paper_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
).hexdigest()
if paper_doc.get("payload_sha256") != expected_payload_sha:
    raise SystemExit("paper_farm payload_sha256 canonical digest mismatch")

# 1. Workstation SOTA Guard manifest + exact 15 unique portals + attempt[-1] verdict & script SHA
if guard_doc.get("schema_version") != "tier0.workstation-preflight-resume.v1":
    raise SystemExit("guard schema_version invalid")
if guard_doc.get("verdict") != "PASS" or guard_doc.get("passed") is not True:
    raise SystemExit("guard verdict/passed invalid")
if guard_doc.get("gates_passed") != 17 or guard_doc.get("gates_total") != 17:
    raise SystemExit("guard gates_passed/gates_total != 17/17")
if guard_doc.get("portals_healthy") != 15 or guard_doc.get("portals_total") != 15:
    raise SystemExit("guard portals_healthy/portals_total != 15/15")
if guard_doc.get("paper_only") is not True or guard_doc.get("live_execution_enabled") is not False:
    raise SystemExit("guard custody flags failed")

expected_portals = {
    ("xerj", "http://127.0.0.1:19200/"),
    ("zensical", "http://127.0.0.1:18010/"),
    ("mlflow", "http://127.0.0.1:15000/"),
    ("dagster", "http://127.0.0.1:13000/"),
    ("optuna-dashboard", "http://127.0.0.1:18080/dashboard"),
    ("inspect-view", "http://127.0.0.1:17575/"),
    ("prometheus", "http://127.0.0.1:19090/-/ready"),
    ("grafana", "http://127.0.0.1:13001/"),
    ("otel-telemetry", "http://127.0.0.1:9464/metrics"),
    ("tearsheets", "http://127.0.0.1:18793/"),
    ("finos-workspace", "http://127.0.0.1:11420/"),
    ("finos-api", "http://127.0.0.1:8000/health"),
    ("openbb-backend", "http://127.0.0.1:16900/"),
    ("duckdb-ui", "http://127.0.0.1:4213/"),
    ("otel-health", "http://127.0.0.1:13133/"),
}
guard_portals = guard_doc.get("portals")
if not isinstance(guard_portals, list) or len(guard_portals) != 15:
    raise SystemExit("guard portals list length != 15")
seen_portals = set()
for p in guard_portals:
    if not isinstance(p, dict) or p.get("ok") is not True or p.get("status_code") != 200:
        raise SystemExit("guard portal unhealthy or non-200")
    seen_portals.add((p.get("name"), p.get("url")))
if seen_portals != expected_portals:
    raise SystemExit("guard portals set mismatch")

guard_dt = parse_utc(guard_doc.get("generated_at_utc"), "guard.generated_at_utc")
if guard_dt < start_dt or guard_dt > now_utc + timedelta(seconds=60):
    raise SystemExit("guard timestamp out of bounds")

attempts = guard_doc.get("guard_run", {}).get("attempts")
if not isinstance(attempts, list) or not attempts:
    raise SystemExit("guard_run.attempts missing")
last_att = attempts[-1]
if (
    not isinstance(last_att, dict)
    or last_att.get("verdict") != "PASS"
    or last_att.get("paper_ok") is not True
    or last_att.get("guard_checkout_sha") != target_sha
    or last_att.get("guard_script_sha256") != script_sha
):
    raise SystemExit("guard attempt[-1] verification failed")

# 2. Paper Farm + full ALPACA_PA1 contract & publication_generation_id triad
if paper_doc.get("schema_version") != "tier0.paper-farm-live-performance.v1":
    raise SystemExit("paper_farm schema_version invalid")
if paper_doc.get("paper_only") is not True or paper_doc.get("live_execution_enabled") is not False:
    raise SystemExit("paper_farm custody flags failed")
require_fresh(paper_doc.get("generated_at_utc"), "paper_farm.generated_at_utc")
if last_att.get("paper_generated_at_utc") != paper_doc.get("generated_at_utc"):
    raise SystemExit("guard paper_generated_at_utc mismatch")

pa1 = paper_doc.get("per_lane", {}).get("ALPACA_PA1")
if not isinstance(pa1, dict):
    raise SystemExit("per_lane.ALPACA_PA1 missing")
if (
    pa1.get("account") != "ALPACA_PA1"
    or pa1.get("paper_only") is not True
    or pa1.get("live_execution_enabled") is not False
    or pa1.get("inventory_parity_ok") is not True
    or pa1.get("inventory_parity_reason") != "ok"
):
    raise SystemExit("per_lane.ALPACA_PA1 parity or custody flags failed")
require_zero_int(pa1.get("reconcile_faults"), "per_lane.ALPACA_PA1.reconcile_faults")
require_zero_int(pa1.get("reconcile_parked_fills_count"), "per_lane.ALPACA_PA1.reconcile_parked_fills_count")
require_fresh(pa1.get("inventory_checked_at_utc"), "per_lane.ALPACA_PA1.inventory_checked_at_utc")

if pa1_lane_doc.get("schema_version") != "tier0.alpaca-paper-lane.v1":
    raise SystemExit("alpaca_pa1 schema_version invalid")
if (
    pa1_lane_doc.get("account_alias") != "ALPACA_PA1"
    or pa1_lane_doc.get("paper_only") is not True
    or pa1_lane_doc.get("live_execution_enabled") is not False
    or pa1_lane_doc.get("reconcile_status") != "OK"
    or pa1_lane_doc.get("reconcile_caught_up") is not True
    or pa1_lane_doc.get("reconcile_cycle_backlog_remaining") is not False
    or pa1_lane_doc.get("inventory_parity_ok") is not True
    or pa1_lane_doc.get("inventory_parity_reason") != "ok"
):
    raise SystemExit("alpaca_pa1_live_automation_status parity or custody flags failed")
require_zero_int(pa1_lane_doc.get("reconcile_faults"), "pa1_lane.reconcile_faults")
require_zero_int(pa1_lane_doc.get("reconcile_parked_fills_count"), "pa1_lane.reconcile_parked_fills_count")
require_fresh(pa1_lane_doc.get("generated_at_utc"), "pa1_lane.generated_at_utc")
require_fresh(pa1_lane_doc.get("inventory_checked_at_utc"), "pa1_lane.inventory_checked_at_utc")
if pa1_lane_doc.get("inventory_checked_at_utc") != pa1.get("inventory_checked_at_utc"):
    raise SystemExit("ALPACA_PA1 inventory_checked_at_utc mismatch")

pub_ids = (
    paper_doc.get("publication_generation_id"),
    pa1.get("publication_generation_id"),
    pa1_lane_doc.get("publication_generation_id"),
)
if not all(isinstance(g, str) and g.strip() for g in pub_ids) or len(set(pub_ids)) != 1:
    raise SystemExit("Missing or mismatched publication_generation_id across PA1 triad")

# 3. LIVE1 authoritative live coverage (live_lane_performance_manifest + live/manifests/lossless_coverage_manifest)
if live_doc.get("schema_version") != "tier0.live-lane-performance-manifest.v1":
    raise SystemExit("live_lane schema_version invalid")
live_sum = live_doc.get("live_summary")
if (
    live_doc.get("account") != "ALPACA_LIVE1"
    or live_doc.get("paper_only") is not False
    or live_doc.get("live_execution_enabled") is not False
    or live_doc.get("all_shares_protected") is not True
    or not isinstance(live_sum, dict)
    or live_sum.get("present") is not True
    or live_sum.get("account") != "ALPACA_LIVE1"
    or live_sum.get("all_shares_protected") is not True
):
    raise SystemExit("LIVE1 manifest or live_summary custody failed")
require_zero_int(live_doc.get("unprotected_shares_count"), "live_doc.unprotected_shares_count")
require_zero_int(live_sum.get("unprotected_shares_count"), "live_summary.unprotected_shares_count")
require_fresh(live_doc.get("generated_at_utc"), "live_doc.generated_at_utc")
if live_doc.get("coverage_observed_at_utc") is not None:
    require_fresh(live_doc.get("coverage_observed_at_utc"), "live_doc.coverage_observed_at_utc")

def require_nonneg_int(val: object, label: str) -> int:
    if type(val) is not int or val < 0:
        raise SystemExit(f"{label} must be strict non-neg int (got type={type(val).__name__}, val={val!r})")
    return val

def validate_lossless_cov(cov: dict[str, object], expected_env: str, expected_paper_only: bool, label: str) -> None:
    if cov.get("schema_version") != "tier0.lossless-coverage.v1":
        raise SystemExit(f"{label} schema_version invalid")
    if cov.get("environment") != expected_env:
        raise SystemExit(f"{label} environment != {expected_env!r}")
    expected_accts = {"ALPACA_LIVE1"} if expected_env == "LIVE" else {"ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"}
    rb = cov.get("rate_budget")
    if not isinstance(rb, dict) or set(rb.keys()) != expected_accts or any(not isinstance(v, dict) for v in rb.values()):
        raise SystemExit(f"{label} rate_budget invalid or missing expected accounts")
    if (
        cov.get("paper_only") is not expected_paper_only
        or cov.get("live_execution_enabled") is not False
        or cov.get("all_shares_protected") is not True
        or cov.get("complete") is not True
        or cov.get("accounts_not_read") != []
        or cov.get("orders_unreadable_accounts") != []
        or cov.get("entry_hold_positions") != []
        or cov.get("orders_truncated") is True
        or cov.get("order_book_truncated") is True
        or cov.get("exhaustive_order_book") is False
        or cov.get("exhaustive_order_book_certified") is False
    ):
        raise SystemExit(f"{label} custody/completeness/readability failed")
    for flag_field in ("completeness_flags", "warnings", "tags"):
        raw_flags = cov.get(flag_field)
        if raw_flags is None:
            continue
        if isinstance(raw_flags, list):
            if any("ORDERS_TRUNCATED" in str(fl).upper() for fl in raw_flags):
                raise SystemExit(f"{label}.{flag_field} reports ORDERS_TRUNCATED")
        elif isinstance(raw_flags, dict):
            if any("TRUNCATED" in str(fk).upper() and fv for fk, fv in raw_flags.items()):
                raise SystemExit(f"{label}.{flag_field} reports TRUNCATED")
        else:
            raise SystemExit(f"{label}.{flag_field} invalid type")
    if "orders_readable" in cov and cov.get("orders_readable") is not True:
        raise SystemExit(f"{label} orders_readable is not True")
    if "accounts_unreadable" in cov and cov.get("accounts_unreadable") not in (False, [], 0):
        raise SystemExit(f"{label} accounts_unreadable set")
    if "unreadable_accounts" in cov and cov.get("unreadable_accounts") not in ([], 0, False):
        raise SystemExit(f"{label} unreadable_accounts set")
    frac_raw = cov.get("fractional_unprotected_qty")
    if not isinstance(frac_raw, str) or "_" in frac_raw or frac_raw != frac_raw.strip():
        raise SystemExit(f"{label} fractional_unprotected_qty invalid")
    try:
        frac_dec = Decimal(frac_raw)
    except InvalidOperation as exc:
        raise SystemExit(f"{label} fractional_unprotected_qty unparseable") from exc
    if not frac_dec.is_finite() or frac_dec != Decimal("0"):
        raise SystemExit(f"{label} non-zero fractional_unprotected_qty: {frac_raw!r}")
    pos_total = require_nonneg_int(cov.get("position_shares_total"), f"{label}.position_shares_total")
    native_total = require_nonneg_int(cov.get("natively_protected_shares"), f"{label}.natively_protected_shares")
    synth_total = require_nonneg_int(cov.get("synthetically_supervised_shares"), f"{label}.synthetically_supervised_shares")
    require_zero_int(cov.get("unprotected_shares_count"), f"{label}.unprotected_shares_count")
    raw_table = cov.get("share_protection_table")
    if not isinstance(raw_table, list):
        raise SystemExit(f"{label}.share_protection_table must be a list")
    session = str(cov.get("session") or "").strip().upper()
    row_whole_sum = row_native_sum = row_synth_sum = row_unprot_sum = 0
    for ridx, row in enumerate(raw_table):
        if not isinstance(row, dict):
            raise SystemExit(f"{label}.share_protection_table[{ridx}] not an object")
        sym = row.get("symbol")
        if not isinstance(sym, str) or not sym.strip():
            raise SystemExit(f"{label}.share_protection_table[{ridx}] invalid symbol")
        row_acct = row.get("account")
        if not isinstance(row_acct, str) or row_acct not in expected_accts:
            raise SystemExit(f"{label}.share_protection_table[{ridx}] account {row_acct!r} not in {sorted(expected_accts)}")
        ord_r = row.get("orders_readable")
        if ord_r is not None and ord_r is not True:
            raise SystemExit(f"{label}.share_protection_table[{ridx}] orders_readable failed")
        w = require_nonneg_int(row.get("whole_shares"), f"{label}.row[{ridx}].whole_shares")
        rn = require_nonneg_int(row.get("natively_protected_shares"), f"{label}.row[{ridx}].natively_protected_shares")
        rs = require_nonneg_int(row.get("synthetically_supervised_shares"), f"{label}.row[{ridx}].synthetically_supervised_shares")
        ru = require_nonneg_int(row.get("unprotected_shares_count"), f"{label}.row[{ridx}].unprotected_shares_count")
        if ru != 0:
            raise SystemExit(f"{label}.row[{ridx}].unprotected_shares_count != 0")
        if row.get("resting_stop_shares") is not None:
            require_nonneg_int(row.get("resting_stop_shares"), f"{label}.row[{ridx}].resting_stop_shares")
        row_frac_raw = row.get("fractional_unprotected_qty")
        if row_frac_raw is not None:
            if not isinstance(row_frac_raw, str) or "_" in row_frac_raw or row_frac_raw != row_frac_raw.strip():
                raise SystemExit(f"{label}.row[{ridx}].fractional_unprotected_qty invalid")
            try:
                rf_dec = Decimal(row_frac_raw)
            except InvalidOperation as exc:
                raise SystemExit(f"{label}.row[{ridx}].fractional_unprotected_qty unparseable") from exc
            if not rf_dec.is_finite() or rf_dec != Decimal("0"):
                raise SystemExit(f"{label}.row[{ridx}].fractional_unprotected_qty non-zero: {row_frac_raw!r}")
        pq_raw = row.get("position_qty")
        if not isinstance(pq_raw, (str, int)) or isinstance(pq_raw, bool):
            raise SystemExit(f"{label}.row[{ridx}].position_qty invalid")
        if isinstance(pq_raw, str) and ("_" in pq_raw or pq_raw != pq_raw.strip()):
            raise SystemExit(f"{label}.row[{ridx}].position_qty malformed string")
        try:
            pq_dec = Decimal(str(pq_raw))
        except InvalidOperation as exc:
            raise SystemExit(f"{label}.row[{ridx}].position_qty unparseable") from exc
        if not pq_dec.is_finite():
            raise SystemExit(f"{label}.row[{ridx}].position_qty non-finite")
        abs_pq = abs(pq_dec)
        if int(abs_pq) != w or (abs_pq - Decimal(w)) != Decimal("0"):
            raise SystemExit(f"{label}.row[{ridx}].position_qty {pq_dec} disagrees with whole_shares={w} / frac=0")
        if session != "CLOSED" and (rn + rs + ru != w):
            raise SystemExit(f"{label}.row[{ridx}] share conservation failed ({rn}+{rs}+{ru} != {w})")
        row_whole_sum += w
        row_native_sum += rn
        row_synth_sum += rs
        row_unprot_sum += ru
    if (row_whole_sum, row_native_sum, row_synth_sum, row_unprot_sum) != (pos_total, native_total, synth_total, 0):
        raise SystemExit(f"{label} share_protection_table row sums do not match aggregate totals")
    # COVERAGE_MAX_AGE_SECS = 5.0, 0 <= age <= 5.0 (execution.py:2114,13977)
    require_fresh(cov.get("generated_at_utc"), f"{label}.generated_at_utc", max_age_s=5.0, max_future_s=0.0)
    if cov.get("coverage_observed_at_utc") is not None:
        require_fresh(cov.get("coverage_observed_at_utc"), f"{label}.coverage_observed_at_utc", max_age_s=5.0, max_future_s=0.0)

validate_lossless_cov(live_cov_doc, "LIVE", False, "live_cov")

# 4. Paper farm lossless coverage + unconditional IBKR DU4002 live-worker parity (performance.py:3541-3555)
validate_lossless_cov(paper_cov_doc, "PAPER", True, "paper_cov")

if ibkr_doc.get("schema_version") != "tier0.ibkr-paper-lane.v1":
    raise SystemExit("ibkr status schema_version invalid")
ibkr_acct_raw = ibkr_doc.get("account_id")
if not isinstance(ibkr_acct_raw, str) or not ibkr_acct_raw.isascii():
    raise SystemExit("ibkr account_id must be ASCII string")
ibkr_acct = ibkr_acct_raw.strip().upper()
ibkr_cid = ibkr_doc.get("worker_client_id")
ibkr_managed_cov = ibkr_doc.get("enforceable_managed_covered_shares")
ibkr_native_cov = ibkr_doc.get("native_covered_shares")
if (
    type(ibkr_cid) is not int
    or ibkr_cid <= 0
    or ibkr_cid == 97
    or not re.fullmatch(r"DU[0-9A-Z]{4,14}", ibkr_acct, re.ASCII)
    or type(ibkr_native_cov) is not int
    or ibkr_native_cov < 0
    or type(ibkr_managed_cov) is not int
    or ibkr_managed_cov < 0
    or (
        ibkr_managed_cov > 0
        and (
            ibkr_doc.get("synthetic_supervisor_armed") is not True
            or ibkr_doc.get("synthetic_exit_route_verified") is not True
        )
    )
):
    raise SystemExit("ibkr_du_4002_live_automation_status worker_client_id/account_id/coverage invalid")
if (
    ibkr_doc.get("account_alias") != "IBKR_DU_4002"
    or ibkr_doc.get("venue_profile") != "IBKR_PAPER_4002"
    or ibkr_doc.get("paper_only") is not True
    or ibkr_doc.get("live_execution_enabled") is not False
    or ibkr_doc.get("ready") is not True
    or ibkr_doc.get("tcp_reachable") is not True
    or ibkr_doc.get("worker_active") is not True
    or ibkr_doc.get("native_submitter_wired") is not True
    or ibkr_doc.get("reconnecting") is not False
    or ibkr_doc.get("entitlement_fault") is not False
    or ibkr_doc.get("last_read_fault") is not None
    or ibkr_doc.get("probe_error") is not None
):
    raise SystemExit("ibkr_du_4002_live_automation_status worker/custody gate failed")
require_zero_int(ibkr_doc.get("unprotected_shares_count"), "ibkr.unprotected_shares_count")
require_fresh(ibkr_doc.get("generated_at_utc"), "ibkr.generated_at_utc")
require_fresh(ibkr_doc.get("probe_checked_at_utc"), "ibkr.probe_checked_at_utc")
require_fresh(ibkr_doc.get("heartbeat_utc"), "ibkr.heartbeat_utc")
require_fresh(
    ibkr_doc.get("worker_heartbeat_utc"),
    "ibkr.worker_heartbeat_utc",
    max_age_s=90.0,
    max_future_s=0.0,
    strict_max_age=True,
)
require_fresh(ibkr_doc.get("unprotected_shares_count_at_utc"), "ibkr.unprotected_shares_count_at_utc")
if "coverage_observed_at_utc" in ibkr_doc:
    require_fresh(ibkr_doc.get("coverage_observed_at_utc"), "ibkr.coverage_observed_at_utc")

print(
    f"PASS: 17/17 guard, 15/15 strict-200 portals, PA1 triad + LIVE1/paper lossless + IBKR worker verified "
    f"(sha256 guard={guard_sha[:12]} paper={paper_sha[:12]} pa1={pa1_sha[:12]} live={live_sha[:12]} lcov={live_cov_sha[:12]} ibkr={ibkr_sha[:12]})"
)
PY
```

### Rollback (Containers)

After restoring `$HOME/noesis` to `$PREV_SHA` (Step 3 Rollback), recreate containers from `$PREV_SHA`'s `docker/compose.sota.yml` and verify restored image digests match `$BACKUP_DIR/containers_before.json`, strict `jq -se` status/health (`docker-grafana-1` MUST have `.State.Health.Status == "healthy"` explicitly), and strict `curl rc == 0` + HTTP `200` (no `|| true`) on `:13133/`, `:9464/metrics`, `:13001/api/health`, and `:19090/-/ready`:

```bash
set -euo pipefail
if [[ "$-" == *x* ]]; then
  echo "ABORT: disable shell xtrace (set +x)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/repo_state.env"

cur_sha="$(git -C "$HOME/noesis" rev-parse HEAD)"
if [[ "$cur_sha" != "$PREV_SHA" ]]; then
  echo "ABORT: roll back $HOME/noesis to $PREV_SHA (Step 3 Rollback) before recreating previous containers." >&2
  exit 1
fi

docker compose -f "$HOME/noesis/docker/compose.sota.yml" up -d --force-recreate telemetry-exporter grafana

check_rb_200() {
  local url="$1"
  local rc=0
  local code="000"
  code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 3 "$url" 2>/dev/null)" || rc=$?
  test "$rc" -eq 0 && test "$code" = "200"
}

rb_ready=0
for _ in $(seq 1 15); do
  if check_rb_200 "http://127.0.0.1:13133/" \
     && check_rb_200 "http://127.0.0.1:9464/metrics" \
     && check_rb_200 "http://127.0.0.1:13001/api/health" \
     && check_rb_200 "http://127.0.0.1:19090/-/ready"; then
    rb_ready=1
    break
  fi
  sleep 2
done
test "$rb_ready" -eq 1

expected_otel_img="$(jq -r '.[] | select(.Name == "/docker-telemetry-exporter-1") | .Image' "$BACKUP_DIR/containers_before.json")"
expected_graf_img="$(jq -r '.[] | select(.Name == "/docker-grafana-1") | .Image' "$BACKUP_DIR/containers_before.json")"
actual_otel_img="$(docker inspect -f '{{.Image}}' docker-telemetry-exporter-1)"
actual_graf_img="$(docker inspect -f '{{.Image}}' docker-grafana-1)"
test "$actual_otel_img" = "$expected_otel_img"
test "$actual_graf_img" = "$expected_graf_img"

docker inspect docker-telemetry-exporter-1 docker-grafana-1 | jq -se '
  length == 1
  and (.[0] | type == "array" and length == 2)
  and (.[0] | map(select(.Name == "/docker-telemetry-exporter-1")) | length == 1)
  and (.[0] | map(select(.Name == "/docker-grafana-1")) | length == 1)
  and (.[0][] | select(.Name == "/docker-telemetry-exporter-1") | (.State.Status == "running") and ((.State.Health == null) or (.State.Health.Status == "healthy")))
  and (.[0][] | select(.Name == "/docker-grafana-1") | (.State.Status == "running") and (.State.Health.Status == "healthy"))
' > /dev/null

echo "ROLLED BACK: containers running, healthy (Grafana healthy explicitly verified), strict HTTP 200 across all 4 endpoints, and image parity verified against $PREV_SHA"
```
