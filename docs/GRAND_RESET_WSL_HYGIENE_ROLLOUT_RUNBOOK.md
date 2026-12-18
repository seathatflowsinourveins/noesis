# Grand-Reset WSL & Mac Hygiene Owner-Approval Rollout Runbook

**Status:** Owner-Approval Required (Non-Autonomous)  
**Scope:** Retire legacy Mac (`:12736`) and WSL (`:12718`, `tier0-marimo-workbench.service`) Marimo processes, resolve the OpenBB `:16900` vs `:16902` split-brain onto the single repo-tracked `ops/systemd/tier0-openbb-backend.service` unit (`127.0.0.1:16900`), fast-forward WSL `$HOME/noesis` to signed `origin/main`, recreate OTel/Grafana containers after PR `#524` (and `#525` for `0.167.0@sha256:` image parity) merge, and verify `tier0-workstation-sota-guard.service` reaches `17/17` gates (`15/15` strict HTTP `200` portals) alongside single-pass custody verification.

> [!CAUTION]
> **Hard Custody & Non-Touch Invariants:**
> 1. **NEVER** stop, restart, edit, or unlock `tier0-live-supervisor.service` (`LIVE_EXECUTION_ENABLED=false`, `L06 KEEP_HARD_LOCKED`, pinned to exact physical release `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8`) or mutate `$HOME/tier0-live-releases/current`.
> 2. **NEVER** modify `src/tier0_sota/risk.py` (expected SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
> 3. **NEVER** expose broker ports on Mac (`MAC_BROKER_PORTS=0`) or capture/emit `.env*`, `age.txt`, raw unit environments, or secret manifests.
> 4. **Preconditions before running Steps 3–5 on WSL:** Ensure PR `#526` (and PR `#524` / `#525` for OTel memory limit & `0.167.0@sha256:` compose parity before Step 5) have been reviewed and merged to `origin/main`, and execute inside an approved quiet window if `pyproject.toml`/`uv.lock` changed.

---

## Pre-Flight Snapshot (WSL Redacted Custody Gate & Backup Init)

Run on **WSL** first to establish a timestamped rollback backup directory (`BACKUP_DIR`) and fail closed unless `tier0-live-supervisor.service` is active, pinned strictly to `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8` (exact path equality on `WorkingDirectory` and anchored `^${expected_rel}/\.venv/bin/python` executable, rejecting `-old` suffixes or `current` symlinks), and has zero `LIVE_EXECUTION_ENABLED=true` across enumerated unit/drop-in fragments and runtime environment (recording **only** redacted metadata — never capturing full `environ` or secret values):

```bash
set -euo pipefail
ROLLOUT_TS="$(date -u +%Y%m%dT%H%M%SZ)"
ROLLOUT_START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BACKUP_DIR="$HOME/sota-data/backups/grand-reset-hygiene-${ROLLOUT_TS}"
mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"

# Custody gate 1: immutable risk.py
sha256sum "$HOME/noesis/src/tier0_sota/risk.py" | tee "$BACKUP_DIR/risk.sha256"
grep -Fx "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847  $HOME/noesis/src/tier0_sota/risk.py" "$BACKUP_DIR/risk.sha256"

# Custody gate 2: active hard-locked live supervisor pinned to exact physical release (NOT current / -old)
systemctl is-active --quiet tier0-live-supervisor.service
expected_rel="$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8"
sup_pid="$(systemctl show -p MainPID --value tier0-live-supervisor.service)"
test "$sup_pid" -gt 1
sup_wd="$(systemctl show -p WorkingDirectory --value tier0-live-supervisor.service)"
sup_frag="$(systemctl show -p FragmentPath --value tier0-live-supervisor.service)"
sup_dropins="$(systemctl show -p DropInPaths --value tier0-live-supervisor.service)"
sup_exec="$(systemctl show -p ExecStart --value tier0-live-supervisor.service)"
sup_cmdline="$(tr '\0' ' ' < "/proc/${sup_pid}/cmdline")"
sup_exe_tok="${sup_cmdline%% *}"

if [[ "$sup_wd" != "$expected_rel" ]]; then
  echo "ABORT: tier0-live-supervisor WorkingDirectory='$sup_wd' != '$expected_rel'" >&2
  exit 1
fi
if grep -qE 'tier0-live-releases/current|20261201T034403Z-d079b85d3ee8[^/[:space:]]' <<<"${sup_wd} ${sup_exec} ${sup_cmdline}"; then
  echo "ABORT: supervisor references current symlink or non-canonical release suffix" >&2
  exit 1
fi
if ! grep -qE -- "^${expected_rel}/\\.venv/bin/python([0-9]+(\\.[0-9]+)*)?$" <<<"$sup_exe_tok"; then
  echo "ABORT: live supervisor PID $sup_pid exe '$sup_exe_tok' not anchored to ${expected_rel}/.venv/bin/python" >&2
  exit 1
fi

# Enumerate effective unit fragment + drop-in dir fail-closed (distinguish absent vs permission/stat error)
unit_files=()
if [[ -n "$sup_frag" ]]; then
  unit_files+=("$sup_frag")
else
  echo "ABORT: tier0-live-supervisor.service FragmentPath is empty" >&2
  exit 1
fi
for dpath in $sup_dropins; do
  unit_files+=("$dpath")
done

dropin_dir="/etc/systemd/system/tier0-live-supervisor.service.d"
dropin_stat=""
dropin_rc=0
dropin_stat="$(sudo stat -c '%F' "$dropin_dir" 2>&1)" || dropin_rc=$?
if [[ "$dropin_rc" -eq 0 ]]; then
  if [[ "$dropin_stat" != "directory" ]]; then
    echo "ABORT: $dropin_dir exists as '$dropin_stat', expected directory" >&2
    exit 1
  fi
  while IFS= read -r -d '' f; do
    unit_files+=("$f")
  done < <(sudo find "$dropin_dir" -maxdepth 1 -type f -name '*.conf' -print0)
elif ! grep -q 'No such file or directory' <<<"$dropin_stat"; then
  echo "ABORT: failed to inspect $dropin_dir (rc=$dropin_rc): $dropin_stat" >&2
  exit 1
fi

# Scan files quietly (-l -q) so matching lines never leak unrelated secrets on the same line
for uf in "${unit_files[@]}"; do
  scan_rc=0
  scan_out="$(sudo grep -lqE '(^|[[:space:]])LIVE_EXECUTION_ENABLED=true($|[[:space:]])' "$uf" 2>&1)" || scan_rc=$?
  if [[ "$scan_rc" -eq 0 ]]; then
    echo "ABORT: LIVE_EXECUTION_ENABLED=true found in $uf" >&2
    exit 1
  elif [[ "$scan_rc" -ne 1 ]]; then
    echo "ABORT: unit scan error on $uf (rc=$scan_rc): $scan_out" >&2
    exit 1
  fi
done

# Inspect only LIVE_EXECUTION_ENABLED entries in memory without writing raw environ to disk/stdout
sup_sys_env="$(systemctl show -p Environment --value tier0-live-supervisor.service)"
if grep -qE '(^|[[:space:]])LIVE_EXECUTION_ENABLED=true($|[[:space:]])' <<<"$sup_sys_env"; then
  echo "ABORT: LIVE_EXECUTION_ENABLED=true in systemd Environment property" >&2
  exit 1
fi
live_flag_counts="$(sudo cat "/proc/${sup_pid}/environ" | tr '\0' '\n' | awk -F= '
  $1 == "LIVE_EXECUTION_ENABLED" {
    if ($2 == "true") t++; else if ($2 == "false") f++; else o++;
  }
  END { printf "%d %d %d\n", t+0, f+0, o+0 }
')"
read -r true_cnt false_cnt other_cnt <<<"$live_flag_counts"
if [[ "$true_cnt" -ne 0 || "$other_cnt" -ne 0 || "$false_cnt" -ne 1 ]]; then
  echo "ABORT: /proc/${sup_pid}/environ LIVE_EXECUTION_ENABLED counts invalid (true=$true_cnt false=$false_cnt other=$other_cnt)" >&2
  exit 1
fi

# Save strictly redacted metadata (never raw environ or secret values)
{
  printf 'ACTIVE=active\n'
  printf 'MAIN_PID=%q\n' "$sup_pid"
  printf 'WORKING_DIRECTORY=%q\n' "$sup_wd"
  printf 'EXE=%q\n' "$sup_exe_tok"
  printf 'FRAGMENT_PATH=%q\n' "$sup_frag"
  printf 'LIVE_EXECUTION_ENABLED_TRUE=%d\n' "$true_cnt"
  printf 'LIVE_EXECUTION_ENABLED_FALSE=%d\n' "$false_cnt"
} > "$BACKUP_DIR/tier0-live-supervisor.meta"

{
  printf 'ROLLOUT_TS=%q\n' "$ROLLOUT_TS"
  printf 'ROLLOUT_START_UTC=%q\n' "$ROLLOUT_START_UTC"
  printf 'BACKUP_DIR=%q\n' "$BACKUP_DIR"
} > "$BACKUP_DIR/rollout_meta.env"
echo "BACKUP_DIR=$BACKUP_DIR"
```

---

## Step 1 — Stop Legacy Mac Marimo (`:12736`) [Mac]

**Host:** macOS workstation (`local`)  
**Prerequisite:** Confirm no owner session actively relies on `:12736` (`$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py`).

### Inspect & Verify Anchored Process Identity Before Stopping

```bash
set -euo pipefail
cockpit_re="${HOME}/Documents/noesis/docker/marimo/post_alert_sota_cockpit\\.py"

verify_mac_marimo_pid() {
  local target_pid="$1"
  local comm args listeners
  comm="$(ps -p "$target_pid" -o comm=)"
  args="$(ps -p "$target_pid" -o args=)"
  listeners="$(lsof -nP -a -p "$target_pid" -iTCP:12736 -sTCP:LISTEN 2>/dev/null || true)"
  grep -qE -- '^(.*\/)?(marimo|python([0-9]+(\.[0-9]+)*)?|uv)$' <<<"$comm" || return 1
  grep -qE -- '(^|[[:space:]]|/)marimo([[:space:]]|$)' <<<"$args" || return 1
  grep -qE -- "(^|[[:space:]])${cockpit_re}([[:space:]]|$)" <<<"$args" || return 1
  grep -qE -- '(^|[[:space:]])--port(=|[[:space:]]+)12736([[:space:]]|$)' <<<"$args" || return 1
  grep -qE '127\.0\.0\.1:12736|\[::1\]:12736|\*:12736' <<<"$listeners" || return 1
}

pids="$(lsof -tiTCP:12736 -sTCP:LISTEN || true)"
if [[ -n "$pids" ]]; then
  for pid in $pids; do
    if ! verify_mac_marimo_pid "$pid"; then
      echo "ABORT: :12736 PID $pid failed anchored Marimo identity check" >&2
      exit 1
    fi
  done
  for pid in $pids; do
    # Revalidate anchored executable + escaped script + bounded port + live listener immediately before TERM
    if ! verify_mac_marimo_pid "$pid"; then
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
  echo "ABORT: unexpected lsof state on :12736 (rc=$lsof_rc): $lsof_out" >&2
  exit 1
fi

# Confirm MAC_BROKER_PORTS=0 stays intact
broker_out=""
broker_rc=0
broker_out="$(lsof -nP -iTCP:4001,4002,7496,7497,8796,8798 -sTCP:LISTEN 2>&1)" || broker_rc=$?
if [[ "$broker_rc" -ne 1 || -n "$broker_out" ]]; then
  echo "ABORT: broker port listener detected or lsof error (rc=$broker_rc): $broker_out" >&2
  exit 1
fi
echo "PASS: Mac :12736 cleared and MAC_BROKER_PORTS=0 verified."
```

### Rollback (Mac `:12736`, Historical Only)

Only if emergency historical reference is temporarily required before full deprecation:

```bash
set -euo pipefail
cockpit_abs="$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py"
nohup uv --directory "$HOME/Documents/noesis" run --with marimo \
  marimo run "$cockpit_abs" --host 127.0.0.1 --port 12736 \
  > "$HOME/.cache/marimo-12736-rollback.log" 2>&1 &
launch_pid=$!

matched_pid=""
http_code=""
for _ in $(seq 1 15); do
  cand_pids="$(lsof -nP -tiTCP:12736 -sTCP:LISTEN || true)"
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
      lp_lsof="$(lsof -nP -a -p "$lp" -iTCP:12736 -sTCP:LISTEN 2>/dev/null || true)"
      if grep -q '127\.0\.0\.1:12736' <<<"$lp_lsof"; then
        matched_pid="$lp"
        break
      fi
    fi
  done

  curl_rc=0
  http_code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:12736/ 2>/dev/null)" || curl_rc=$?
  if [[ -n "$matched_pid" && "$curl_rc" -eq 0 && "$http_code" == "200" ]]; then
    break
  fi
  sleep 1
done

test -n "$matched_pid"
curl_rc=0
http_code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:12736/)" || curl_rc=$?
test "$curl_rc" -eq 0
test "$http_code" = "200"
echo "ROLLED BACK: Mac 127.0.0.1:12736 HTTP 200 owned by descendant pid=$matched_pid (launcher=$launch_pid)"
```

---

## Step 2 — Retire WSL Marimo Workbench (`:12718`) & Transient OpenBB `:16902` Units [WSL]

**Host:** WSL2  
**Target units:**
- User unit: `tier0-marimo-workbench.service` (`:12718`)
- Transient `systemd-run` user units: `tier0-openbb-finos-16902.service` (`:16902`) and `tier0-finos-bridge-16902.service`

### Backup Exact Unit Definitions Before Stopping (Fail-Closed)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

: > "$BACKUP_DIR/user_units_meta.tsv"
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

  unit_sha="none"
  if [[ "$load_state" == "loaded" ]]; then
    systemctl --user show "$u" > "$BACKUP_DIR/${u}.show"
    systemctl --user cat "$u" > "$BACKUP_DIR/${u}.unit"
    unit_sha="$(sha256sum "$BACKUP_DIR/${u}.unit" | awk '{print $1}')"
  fi
  printf '%s\t%s\t%s\t%s\n' "$u" "$load_state" "$frag_path" "$unit_sha" >> "$BACKUP_DIR/user_units_meta.tsv"
done
```

### Apply (Stop Only Backed & Identity-Verified Units)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

while IFS=$'\t' read -r u rec_load rec_frag rec_sha; do
  cur_load="$(systemctl --user show -p LoadState --value "$u")"
  cur_frag="$(systemctl --user show -p FragmentPath --value "$u")"

  if [[ "$rec_load" == "not-found" ]]; then
    if systemctl --user is-active --quiet "$u" || [[ "$cur_load" != "not-found" ]]; then
      echo "ABORT: unbacked unit $u appeared after backup (LoadState=$cur_load)" >&2
      exit 1
    fi
    continue
  fi

  if [[ "$cur_load" != "loaded" || "$cur_frag" != "$rec_frag" ]]; then
    echo "ABORT: $u changed since backup (LoadState=$cur_load vs $rec_load, FragmentPath=$cur_frag vs $rec_frag)" >&2
    exit 1
  fi
  cur_sha="$(systemctl --user cat "$u" | sha256sum | awk '{print $1}')"
  if [[ "$cur_sha" != "$rec_sha" ]]; then
    echo "ABORT: $u unit definition changed since backup ($cur_sha != $rec_sha)" >&2
    exit 1
  fi

  if systemctl --user is-active --quiet "$u"; then
    systemctl --user stop "$u"
  fi
  if systemctl --user is-enabled --quiet "$u" 2>/dev/null; then
    systemctl --user disable "$u"
  fi
  systemctl --user reset-failed "$u" 2>/dev/null || true
done < "$BACKUP_DIR/user_units_meta.tsv"

# Fail-closed check: capture stderr too and require ss rc=0 with 0 lines
ss_out=""
ss_rc=0
ss_out="$(ss -H -ltn '( sport = :12718 or sport = :16902 )' 2>&1)" || ss_rc=$?
if [[ "$ss_rc" -ne 0 || -n "$ss_out" ]]; then
  echo "ABORT: ss failed (rc=$ss_rc) or unexpected TCP listeners remain on :12718/:16902:" >&2
  echo "$ss_out" >&2
  exit 1
fi
echo "PASS: WSL :12718 and :16902 cleared."
```

### Rollback (WSL `:12718` & Note on Ephemeral `:16902`)

`tier0-marimo-workbench.service` is a persistent user unit and can be re-enabled directly; `tier0-openbb-finos-16902.service` and `tier0-finos-bridge-16902.service` were transient `systemd-run` units intentionally superseded by Step 4 (`tier0-openbb-backend.service` on `:16900`), so restoring `:16902` verbatim requires re-issuing `systemd-run --user` from `$BACKUP_DIR/tier0-openbb-finos-16902.service.show`:

```bash
set -euo pipefail
systemctl --user enable --now tier0-marimo-workbench.service
systemctl --user is-active --quiet tier0-marimo-workbench.service

ss_rb=""
http_code=""
curl_rc=1
for _ in $(seq 1 10); do
  ss_rb="$(ss -H -ltn 'src 127.0.0.1 and sport = :12718' 2>&1)"
  curl_rc=0
  http_code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:12718/ 2>/dev/null)" || curl_rc=$?
  if [[ -n "$ss_rb" && "$curl_rc" -eq 0 && "$http_code" == "200" ]]; then
    break
  fi
  sleep 1
done
test -n "$ss_rb"
curl_rc=0
http_code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:12718/)" || curl_rc=$?
test "$curl_rc" -eq 0
test "$http_code" = "200"
echo "ROLLED BACK: tier0-marimo-workbench.service active and serving HTTP 200 on 127.0.0.1:12718"
```

---

## Step 3 — Fast-Forward WSL `$HOME/noesis` to Signed `origin/main` [WSL]

**Host:** WSL2  
**Note:** `origin/main` commits carry GitHub's web-flow GPG signature (`B5690EEEBB952194`). Before fast-forwarding or touching `$HOME/noesis/.venv`, verify clean working tree, `main` branch, ancestry (`PREV_SHA` -> `TARGET_SHA`), **GitHub commit verification (`verified == true`)**, and **`TARGET_SHA:src/tier0_sota/risk.py` SHA-256** (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`). Note that `tier0-live-supervisor.service` runs out of its isolated release `.venv` (`20261201T034403Z-d079b85d3ee8/.venv`); however, because PAPER workers share `$HOME/noesis/.venv`, if `pyproject.toml` or `uv.lock` changed, both apply AND rollback fail closed unless `OWNER_APPROVED_UV_SYNC=1` is explicitly exported inside a quiet window with non-live PAPER workers stopped.

### Inspect & Fast-Forward

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

branch_name="$(git -C "$HOME/noesis" rev-parse --abbrev-ref HEAD)"
if [[ "$branch_name" != "main" ]]; then
  echo "ABORT: $HOME/noesis is on branch '$branch_name', expected 'main'." >&2
  exit 1
fi

status_out="$(git -C "$HOME/noesis" status --porcelain)"
if [[ -n "$status_out" ]]; then
  echo "ABORT: $HOME/noesis working tree is dirty:" >&2
  echo "$status_out" >&2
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
if [[ -n "$lock_diff" && "${OWNER_APPROVED_UV_SYNC:-0}" != "1" ]]; then
  echo "ABORT: pyproject.toml/uv.lock changed ($lock_diff)." >&2
  echo "Stop non-live PAPER units during a quiet window (tier0-live-supervisor uses isolated release .venv) and re-run with OWNER_APPROVED_UV_SYNC=1." >&2
  exit 1
fi

{
  printf 'PREV_SHA=%q\n' "$PREV_SHA"
  printf 'TARGET_SHA=%q\n' "$TARGET_SHA"
  printf 'LOCK_DIFF=%q\n' "$lock_diff"
  printf 'SYNC_APPLIED=0\n'
} > "$BACKUP_DIR/repo_state.env"

git -C "$HOME/noesis" merge --ff-only "$TARGET_SHA"
NEW_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"
if [[ "$NEW_SHA" != "$TARGET_SHA" ]]; then
  echo "ABORT: HEAD ($NEW_SHA) != TARGET_SHA ($TARGET_SHA) after ff-only merge." >&2
  exit 1
fi

if [[ -n "$lock_diff" ]]; then
  # Record SYNC_APPLIED=1 BEFORE invoking uv sync so partial syncs still require frozen rollback
  printf 'SYNC_APPLIED=1\n' >> "$BACKUP_DIR/repo_state.env"
  uv --project "$HOME/noesis" sync --frozen
fi

grep -Fx "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847  $HOME/noesis/src/tier0_sota/risk.py" <(sha256sum "$HOME/noesis/src/tier0_sota/risk.py")
echo "PASS: $HOME/noesis fast-forwarded $PREV_SHA -> $TARGET_SHA"
```

### Rollback (Git Fast-Forward)

Do **not** use `git merge --ff-only "$PREV_SHA"` (a no-op when `HEAD` is ahead). Verify `branch == main`, clean tree, `HEAD == TARGET_SHA`, `$PREV_SHA` ancestry, and explicit `OWNER_APPROVED_UV_SYNC=1` if `SYNC_APPLIED=1` / lockfile differs:

```bash
set -euo pipefail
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
if [[ ( "${SYNC_APPLIED:-0}" == "1" || -n "$rollback_lock_diff" ) && "${OWNER_APPROVED_UV_SYNC:-0}" != "1" ]]; then
  echo "ABORT: rolling back past pyproject.toml/uv.lock change requires quiet window + OWNER_APPROVED_UV_SYNC=1." >&2
  exit 1
fi

git -C "$HOME/noesis" merge-base --is-ancestor "$PREV_SHA" HEAD
git -C "$HOME/noesis" reset --hard "$PREV_SHA"
if [[ "$(git -C "$HOME/noesis" rev-parse HEAD)" != "$PREV_SHA" ]]; then
  echo "ABORT: rollback HEAD mismatch." >&2
  exit 1
fi

if [[ "${SYNC_APPLIED:-0}" == "1" || -n "$rollback_lock_diff" ]]; then
  uv --project "$HOME/noesis" sync --frozen
fi
echo "ROLLED BACK: $HOME/noesis restored to $PREV_SHA"
```

---

## Step 4 — Converge `tier0-openbb-backend.service` (`:16900`) onto Repo `~/noesis/src` & Archive Stale `/sota-data/openbb-tier0-backend` [WSL]

**Host:** WSL2  
**Goal:** Capture exact unit existence, mask target (`/dev/null` symlink), enablement state (`enabled`, `enabled-runtime`, `disabled`, `static`, `indirect`, `masked`), and active state before mutating `/etc/systemd/system/tier0-openbb-backend.service*`; install repo-tracked `ops/systemd/tier0-openbb-backend.service`; verify `127.0.0.1:16900` listener PID ownership (`ss -H -ltnp`), `/proc/<pid>/cmdline` (`--app-dir $HOME/noesis/src`), and strict HTTP `200` + single-object `jq -se` widget parity (`>= 32` keys); and only then archive `$HOME/sota-data/openbb-tier0-backend`. Rollback restores exact enablement state (removing persistent enablement added by apply across `enabled-runtime`, `static`, `indirect`, `disabled`, and `masked`) and verifies `127.0.0.1:16900` + HTTP `200` if originally active.

### Backup Existing Systemd Unit, Drop-ins & Service State (Fail-Closed)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

mkdir -p "$BACKUP_DIR/openbb-systemd"
UNIT_EXISTED=0
UNIT_WAS_SYMLINK_DEVNULL=0
DROPIN_DIR_EXISTED=0
UNIT_ACTIVE_BEFORE="inactive"
UNIT_ENABLED_BEFORE="disabled"

unit_file="/etc/systemd/system/tier0-openbb-backend.service"
dropin_dir="/etc/systemd/system/tier0-openbb-backend.service.d"

if sudo test -L "$unit_file" || sudo test -e "$unit_file"; then
  UNIT_EXISTED=1
  if sudo test -L "$unit_file" && [[ "$(sudo readlink "$unit_file")" == "/dev/null" ]]; then
    UNIT_WAS_SYMLINK_DEVNULL=1
  fi
  if ! sudo cp -a "$unit_file" "$BACKUP_DIR/openbb-systemd/"; then
    echo "ABORT: failed to back up existing $unit_file" >&2
    exit 1
  fi
  active_rc=0
  UNIT_ACTIVE_BEFORE="$(systemctl is-active tier0-openbb-backend.service 2>/dev/null)" || active_rc=$?
  if [[ "$active_rc" -ne 0 && "$active_rc" -ne 3 ]]; then
    echo "ABORT: unexpected systemctl is-active rc=$active_rc for tier0-openbb-backend.service" >&2
    exit 1
  fi
  enabled_rc=0
  UNIT_ENABLED_BEFORE="$(systemctl is-enabled tier0-openbb-backend.service 2>/dev/null)" || enabled_rc=$?
  case "$UNIT_ENABLED_BEFORE" in
    enabled|enabled-runtime|static|indirect|disabled|masked)
      if [[ "$enabled_rc" -gt 1 ]]; then
        echo "ABORT: unexpected systemctl is-enabled rc=$enabled_rc ($UNIT_ENABLED_BEFORE)" >&2
        exit 1
      fi
      ;;
    *)
      echo "ABORT: unsupported unit enablement state '$UNIT_ENABLED_BEFORE' (rc=$enabled_rc)" >&2
      exit 1
      ;;
  esac
fi

if sudo test -d "$dropin_dir"; then
  DROPIN_DIR_EXISTED=1
  if ! sudo cp -a "$dropin_dir" "$BACKUP_DIR/openbb-systemd/"; then
    echo "ABORT: failed to back up existing $dropin_dir" >&2
    exit 1
  fi
fi

{
  printf 'UNIT_EXISTED=%q\n' "$UNIT_EXISTED"
  printf 'UNIT_WAS_SYMLINK_DEVNULL=%q\n' "$UNIT_WAS_SYMLINK_DEVNULL"
  printf 'DROPIN_DIR_EXISTED=%q\n' "$DROPIN_DIR_EXISTED"
  printf 'UNIT_ACTIVE_BEFORE=%q\n' "$UNIT_ACTIVE_BEFORE"
  printf 'UNIT_ENABLED_BEFORE=%q\n' "$UNIT_ENABLED_BEFORE"
} > "$BACKUP_DIR/openbb_systemd_meta.env"
systemctl show -p User,Group,WorkingDirectory,ExecStartPre,ExecStart tier0-openbb-backend.service > "$BACKUP_DIR/openbb-systemd/before.show"
```

### Apply

```bash
set -euo pipefail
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

# Verify active ExecStart=
active_exec="$(systemctl show -p ExecStart --value tier0-openbb-backend.service)"
if grep -q 'openbb-tier0-backend' <<<"$active_exec"; then
  echo "ABORT: active ExecStart still references stale openbb-tier0-backend: $active_exec" >&2
  exit 1
fi
if ! grep -q 'tier0_sota.openbb_backend.main:app' <<<"$active_exec"; then
  echo "ABORT: active ExecStart missing tier0_sota.openbb_backend.main:app: $active_exec" >&2
  exit 1
fi

# Wait briefly for Type=simple uvicorn startup and confirm 127.0.0.1:16900 ownership by MainPID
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
  echo "ABORT: 127.0.0.1:16900 listener not owned by MainPID=$main_pid: $ss_16900" >&2
  exit 1
fi

cmdline="$(tr '\0' ' ' < "/proc/${main_pid}/cmdline")"
if grep -q 'openbb-tier0-backend' <<<"$cmdline"; then
  echo "ABORT: live PID $main_pid cmdline references stale openbb-tier0-backend: $cmdline" >&2
  exit 1
fi
if ! grep -qE -- "--app-dir[[:space:]]+$HOME/noesis/src([[:space:]]|$)" <<<"$cmdline"; then
  echo "ABORT: live PID $main_pid cmdline missing exact --app-dir $HOME/noesis/src: $cmdline" >&2
  exit 1
fi
if ! grep -q 'tier0_sota.openbb_backend.main:app' <<<"$cmdline"; then
  echo "ABORT: live PID $main_pid cmdline missing tier0_sota.openbb_backend.main:app: $cmdline" >&2
  exit 1
fi

# Verify strict HTTP 200 (rc=0 && code=200) and single JSON object with >= 32 OpenBB widgets via jq -se
curl_rc=0
widgets_code="$(curl -sS -o "$BACKUP_DIR/widgets_16900.json" -w '%{http_code}' --max-time 5 "http://127.0.0.1:16900/widgets.json")" || curl_rc=$?
if [[ "$curl_rc" -ne 0 || "$widgets_code" != "200" ]]; then
  echo "ABORT: expected curl rc=0 + HTTP 200 on http://127.0.0.1:16900/widgets.json (rc=$curl_rc code=$widgets_code)" >&2
  exit 1
fi
jq -se 'length == 1 and (.[0] | type == "object" and (keys | length) >= 32)' "$BACKUP_DIR/widgets_16900.json" > /dev/null
widget_count="$(jq -s '.[0] | keys | length' "$BACKUP_DIR/widgets_16900.json")"
echo "PASS: OpenBB 127.0.0.1:16900 (pid=$main_pid) HTTP 200 serving $widget_count widgets from $HOME/noesis/src"

# Archive stale off-repo copy only after parity checks pass
if [[ -d "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$HOME/sota-data/openbb-tier0-backend" "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"
fi
```

### Rollback (OpenBB Systemd & Archive)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/openbb_systemd_meta.env"

retired_dir="$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"
if [[ -d "$retired_dir" && ! -e "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$retired_dir" "$HOME/sota-data/openbb-tier0-backend"
fi

# Always clear persistent/runtime enablement added by apply first
if systemctl is-enabled --quiet tier0-openbb-backend.service 2>/dev/null; then
  sudo systemctl disable tier0-openbb-backend.service
fi
sudo systemctl disable --runtime tier0-openbb-backend.service 2>/dev/null || true

sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
if [[ "$DROPIN_DIR_EXISTED" == "1" ]]; then
  sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" /etc/systemd/system/
fi

if [[ "$UNIT_EXISTED" == "1" ]]; then
  if [[ "$UNIT_WAS_SYMLINK_DEVNULL" == "1" || "$UNIT_ENABLED_BEFORE" == "masked" ]]; then
    if systemctl is-active --quiet tier0-openbb-backend.service; then
      sudo systemctl stop tier0-openbb-backend.service
    fi
    sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
    sudo systemctl daemon-reload
    sudo systemctl mask tier0-openbb-backend.service
    test "$(systemctl is-enabled tier0-openbb-backend.service 2>/dev/null)" = "masked"
    test "$(systemctl show -p ActiveState --value tier0-openbb-backend.service)" = "inactive"
  else
    sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
    sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" /etc/systemd/system/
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
    restored_enabled="$(systemctl is-enabled tier0-openbb-backend.service 2>/dev/null || true)"
    test "$restored_enabled" = "$UNIT_ENABLED_BEFORE"

    if [[ "$UNIT_ACTIVE_BEFORE" == "active" ]]; then
      sudo systemctl restart tier0-openbb-backend.service
      sudo systemctl is-active --quiet tier0-openbb-backend.service
      rb_pid="$(systemctl show -p MainPID --value tier0-openbb-backend.service)"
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
      rb_code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:16900/widgets.json")" || rb_rc=$?
      test "$rb_rc" -eq 0
      test "$rb_code" = "200"
    else
      if systemctl is-active --quiet tier0-openbb-backend.service; then
        sudo systemctl stop tier0-openbb-backend.service
      fi
      test "$(systemctl show -p ActiveState --value tier0-openbb-backend.service)" = "inactive"
    fi
  fi
else
  if systemctl is-active --quiet tier0-openbb-backend.service; then
    sudo systemctl stop tier0-openbb-backend.service
  fi
  sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
  sudo systemctl daemon-reload
  test "$(systemctl show -p LoadState --value tier0-openbb-backend.service)" = "not-found"
fi
```

---

## Step 5 — Recreate OTel/Grafana Containers & Verify `17/17` Guard (`15/15` HTTP `200` Portals + Single-Pass Custody) [WSL]

**Host:** WSL2  
**Prerequisite:** Programmatically verify with strict Python type checks that PR `#524` (`logs/filelog` pipeline + `memory_limiter` integer `limit_mib <= 256` in `docker/otel-collector-config.yaml`) and PR `#525` (`otel/opentelemetry-collector-contrib:0.167.0@sha256:...` in `docker/compose.sota.yml`) are already present in `$HOME/noesis` before recreating containers.

### Backup Container Configs & Verify PR `#524` / `#525` Prerequisites (Fail-Closed)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

docker inspect docker-telemetry-exporter-1 docker-grafana-1 > "$BACKUP_DIR/containers_before.json"
jq -se 'length == 1 and (.[0] | type == "array" and length == 2)' "$BACKUP_DIR/containers_before.json" > /dev/null
jq -r '.[] | "\(.Name) image=\(.Config.Image) id=\(.Image)"' "$BACKUP_DIR/containers_before.json" | tee "$BACKUP_DIR/containers_before.summary"

# Executable prerequisite verification with strict type checks: PR #525 (0.167.0@sha256:<64-hex>) & PR #524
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
if not isinstance(limit_mib, int) or isinstance(limit_mib, bool) or limit_mib <= 0 or limit_mib > 256:
    raise SystemExit(f"ABORT: PR #524 memory_limiter limit_mib invalid: {limit_mib!r}")
filelog_pipe = otel.get("service", {}).get("pipelines", {}).get("logs/filelog")
if not isinstance(filelog_pipe, dict) or filelog_pipe.get("receivers") != ["filelog"]:
    raise SystemExit(f"ABORT: PR #524 logs/filelog receivers invalid: {filelog_pipe!r}")
procs = filelog_pipe.get("processors")
if not isinstance(procs, list) or "memory_limiter" not in procs or "batch/logs" in procs:
    raise SystemExit(f"ABORT: PR #524 logs/filelog processors invalid: {procs!r}")
print("PASS: PR #524 and PR #525 prerequisites verified in $HOME/noesis/docker/")
PY
```

### Apply & Verify `17/17` Guard + Strict HTTP `200` Portals + Single-Pass In-Memory Custody

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/repo_state.env"

docker compose -f "$HOME/noesis/docker/compose.sota.yml" up -d --force-recreate telemetry-exporter grafana

# Wait briefly for strict curl rc=0 + HTTP 200 readiness across OTel & Grafana (never || true)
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

# Direct strict HTTP 200 check across all 15 local portal endpoints (rejecting 3xx redirects)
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

# Stage immutable (0444) snapshots once, then validate EVERY custody & underlying manifest in ONE Python pass
snap_dir="$BACKUP_DIR/snapshots"
mkdir -p "$snap_dir"
chmod 700 "$snap_dir"
req_manifests=(
  "workstation_preflight_resume_manifest.json"
  "paper_farm_live_performance_manifest.json"
  "live_lane_performance_manifest.json"
  "lossless_coverage_manifest.json"
  "ibkr_du_4002_live_automation_status.json"
)
for mf in "${req_manifests[@]}"; do
  src="$HOME/sota-data/manifests/${mf}"
  test -f "$src"
  install -m 0444 "$src" "${snap_dir}/${mf}"
done
if [[ -f "$HOME/sota-data/manifests/alpaca_pa1_live_automation_status.json" ]]; then
  install -m 0444 "$HOME/sota-data/manifests/alpaca_pa1_live_automation_status.json" \
    "${snap_dir}/alpaca_pa1_live_automation_status.json"
fi

python3 -I -S - "$snap_dir" "$TARGET_SHA" "$ROLLOUT_START_UTC" <<'PY'
from datetime import datetime, timedelta, timezone
import hashlib, json, os, sys

snap_dir, target_sha, start_iso = sys.argv[1:4]
now_utc = datetime.now(timezone.utc)

def parse_utc(val: object, label: str) -> datetime:
    if not isinstance(val, str) or not val or "T" not in val:
        raise SystemExit(f"Invalid {label}: {val!r}")
    dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise SystemExit(f"Non-UTC timestamp for {label}: {val!r}")
    return dt

def load_once(name: str) -> tuple[dict, str]:
    path = os.path.join(snap_dir, name)
    with open(path, "rb") as fh:
        raw = fh.read()
    digest = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise SystemExit(f"{name}: expected JSON object")
    return doc, digest

start_dt = parse_utc(start_iso, "ROLLOUT_START_UTC")
guard_doc, guard_sha = load_once("workstation_preflight_resume_manifest.json")
paper_doc, paper_sha = load_once("paper_farm_live_performance_manifest.json")
live_doc, live_sha = load_once("live_lane_performance_manifest.json")
cov_doc, cov_sha = load_once("lossless_coverage_manifest.json")
ibkr_doc, ibkr_sha = load_once("ibkr_du_4002_live_automation_status.json")

# 1. Workstation SOTA Guard manifest + strict HTTP 200 portal records
if guard_doc.get("schema_version") != "tier0.workstation-preflight-resume.v1":
    raise SystemExit(f"guard schema_version={guard_doc.get('schema_version')!r}")
if guard_doc.get("verdict") != "PASS" or guard_doc.get("passed") is not True:
    raise SystemExit(f"guard verdict/passed={guard_doc.get('verdict')!r}/{guard_doc.get('passed')!r}")
if guard_doc.get("gates_passed") != 17 or guard_doc.get("gates_total") != 17:
    raise SystemExit(f"guard gates={guard_doc.get('gates_passed')}/{guard_doc.get('gates_total')}")
if guard_doc.get("portals_healthy") != 15 or guard_doc.get("portals_total") != 15:
    raise SystemExit(f"guard portals={guard_doc.get('portals_healthy')}/{guard_doc.get('portals_total')}")
if guard_doc.get("paper_only") is not True or guard_doc.get("live_execution_enabled") is not False:
    raise SystemExit("guard custody flags failed")
guard_portals = guard_doc.get("portals")
if not isinstance(guard_portals, list) or len(guard_portals) != 15 or not all(
    isinstance(p, dict) and p.get("ok") is True and p.get("status_code") == 200 for p in guard_portals
):
    raise SystemExit("guard portals did not all report status_code == 200 and ok == true")

guard_dt = parse_utc(guard_doc.get("generated_at_utc"), "guard.generated_at_utc")
if guard_dt < start_dt or guard_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Out-of-bounds guard timestamp: {guard_dt.isoformat()}")

attempts = guard_doc.get("guard_run", {}).get("attempts")
if not isinstance(attempts, list) or not attempts:
    raise SystemExit("guard_run.attempts missing")
last_att = attempts[-1]
if last_att.get("guard_checkout_sha") != target_sha:
    raise SystemExit(f"guard_checkout_sha={last_att.get('guard_checkout_sha')!r} != {target_sha!r}")

# 2. Paper Farm performance + PA1 parity & guard publication binding
if paper_doc.get("schema_version") != "tier0.paper-farm-live-performance.v1":
    raise SystemExit(f"paper_farm schema_version={paper_doc.get('schema_version')!r}")
if paper_doc.get("paper_only") is not True or paper_doc.get("live_execution_enabled") is not False:
    raise SystemExit("paper_farm custody flags failed")
paper_dt = parse_utc(paper_doc.get("generated_at_utc"), "paper_farm.generated_at_utc")
if paper_dt < now_utc - timedelta(seconds=900) or paper_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Stale/future paper_farm.generated_at_utc: {paper_dt.isoformat()}")
if last_att.get("paper_generated_at_utc") != paper_doc.get("generated_at_utc"):
    raise SystemExit(
        f"guard paper_generated_at_utc={last_att.get('paper_generated_at_utc')!r} != {paper_doc.get('generated_at_utc')!r}"
    )

pa1 = paper_doc.get("per_lane", {}).get("ALPACA_PA1")
if not isinstance(pa1, dict):
    raise SystemExit("per_lane.ALPACA_PA1 missing")
if (
    pa1.get("account") != "ALPACA_PA1"
    or pa1.get("paper_only") is not True
    or pa1.get("live_execution_enabled") is not False
    or pa1.get("inventory_parity_ok") is not True
    or pa1.get("inventory_parity_reason") != "ok"
    or pa1.get("reconcile_faults") != 0
    or pa1.get("reconcile_parked_fills_count") != 0
):
    raise SystemExit(f"PA1 parity check failed: {pa1!r}")
pa1_checked_dt = parse_utc(pa1.get("inventory_checked_at_utc"), "pa1.inventory_checked_at_utc")
if pa1_checked_dt < now_utc - timedelta(seconds=900) or pa1_checked_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Stale/future PA1 inventory_checked_at_utc: {pa1_checked_dt.isoformat()}")

pa1_lane_path = os.path.join(snap_dir, "alpaca_pa1_live_automation_status.json")
if os.path.exists(pa1_lane_path):
    pa1_lane, _ = load_once("alpaca_pa1_live_automation_status.json")
    if pa1_lane.get("account_alias") != "ALPACA_PA1":
        raise SystemExit(f"alpaca_pa1 account_alias={pa1_lane.get('account_alias')!r}")
    if pa1_lane.get("inventory_checked_at_utc") != pa1.get("inventory_checked_at_utc"):
        raise SystemExit("ALPACA_PA1 lane vs per_lane inventory_checked_at_utc mismatch")
    gens = [g for g in (paper_doc.get("publication_generation_id"), pa1.get("publication_generation_id"), pa1_lane.get("publication_generation_id")) if g is not None]
    if gens and len(set(gens)) != 1:
        raise SystemExit(f"PA1 publication_generation_id mismatch: {gens!r}")

# 3. Direct underlying custody sources (LIVE1, lossless_coverage_manifest.json, ibkr_du_4002_live_automation_status.json)
if live_doc.get("schema_version") != "tier0.live-lane-performance-manifest.v1":
    raise SystemExit(f"live_lane schema_version={live_doc.get('schema_version')!r}")
if (
    live_doc.get("account") != "ALPACA_LIVE1"
    or live_doc.get("paper_only") is not False
    or live_doc.get("live_execution_enabled") is not False
    or live_doc.get("all_shares_protected") is not True
    or live_doc.get("unprotected_shares_count") != 0
):
    raise SystemExit("LIVE1 custody invariant failed")
live_dt = parse_utc(live_doc.get("generated_at_utc"), "live1.generated_at_utc")
if live_dt < now_utc - timedelta(seconds=900) or live_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Stale/future LIVE1 timestamp: {live_dt.isoformat()}")

if cov_doc.get("schema_version") != "tier0.lossless-coverage.v1":
    raise SystemExit(f"lossless_coverage schema_version={cov_doc.get('schema_version')!r}")
if (
    cov_doc.get("paper_only") is not True
    or cov_doc.get("live_execution_enabled") is not False
    or cov_doc.get("all_shares_protected") is not True
    or cov_doc.get("unprotected_shares_count") != 0
):
    raise SystemExit("lossless_coverage custody invariant failed")
cov_dt = parse_utc(cov_doc.get("generated_at_utc"), "lossless_coverage.generated_at_utc")
if cov_dt < now_utc - timedelta(seconds=900) or cov_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Stale/future lossless_coverage timestamp: {cov_dt.isoformat()}")

if ibkr_doc.get("schema_version") != "tier0.ibkr-paper-lane.v1":
    raise SystemExit(f"ibkr status schema_version={ibkr_doc.get('schema_version')!r}")
if (
    ibkr_doc.get("account_alias") != "IBKR_DU_4002"
    or ibkr_doc.get("paper_only") is not True
    or ibkr_doc.get("live_execution_enabled") is not False
    or ibkr_doc.get("unprotected_shares_count") != 0
):
    raise SystemExit("ibkr_du_4002 custody invariant failed")
ibkr_dt = parse_utc(ibkr_doc.get("generated_at_utc"), "ibkr_du_4002.generated_at_utc")
if ibkr_dt < now_utc - timedelta(seconds=900) or ibkr_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Stale/future ibkr_du_4002 timestamp: {ibkr_dt.isoformat()}")

print(
    f"PASS: 17/17 guard, 15/15 strict-200 portals, PA1 & LIVE1/lossless/IBKR custody verified "
    f"(sha256 guard={guard_sha[:12]} paper={paper_sha[:12]} live={live_sha[:12]} cov={cov_sha[:12]} ibkr={ibkr_sha[:12]})"
)
PY
```

### Rollback (Containers)

After restoring `$HOME/noesis` to `$PREV_SHA` (Step 3 Rollback), recreate containers from `$PREV_SHA`'s `docker/compose.sota.yml` and verify restored image digests match `$BACKUP_DIR/containers_before.json`, strict `jq -se` status/health (`docker-grafana-1` MUST have `.State.Health.Status == "healthy"` explicitly), and strict `curl rc == 0` + HTTP `200` (no `|| true`) on `:13133/`, `:9464/metrics`, `:13001/api/health`, and `:19090/-/ready`:

```bash
set -euo pipefail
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
