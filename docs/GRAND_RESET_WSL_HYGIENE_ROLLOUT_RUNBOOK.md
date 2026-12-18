# Grand-Reset WSL & Mac Hygiene Owner-Approval Rollout Runbook

**Status:** Owner-Approval Required (Non-Autonomous)  
**Scope:** Retire legacy Mac (`:12736`) and WSL (`:12718`, `tier0-marimo-workbench.service`) Marimo processes, resolve the OpenBB `:16900` vs `:16902` split-brain onto the single repo-tracked `ops/systemd/tier0-openbb-backend.service` unit (`127.0.0.1:16900`), fast-forward WSL `$HOME/noesis` to signed `origin/main`, recreate OTel/Grafana containers after PR `#524` (and `#525` for `0.167.0@sha256:` image parity) merge, and verify `tier0-workstation-sota-guard.service` reaches `17/17` gates (`15/15` portals).

> [!CAUTION]
> **Hard Custody & Non-Touch Invariants:**
> 1. **NEVER** stop, restart, edit, or unlock `tier0-live-supervisor.service` (`LIVE_EXECUTION_ENABLED=false`, `L06 KEEP_HARD_LOCKED`, pinned to exact physical release `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8`) or mutate `$HOME/tier0-live-releases/current`.
> 2. **NEVER** modify `src/tier0_sota/risk.py` (expected SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
> 3. **NEVER** expose broker ports on Mac (`MAC_BROKER_PORTS=0`) or print `.env*`, `age.txt`, or secret manifests.
> 4. **Preconditions before running Steps 3–5 on WSL:** Ensure PR `#526` (and PR `#524` / `#525` for OTel memory limit & `0.167.0@sha256:` compose parity before Step 5) have been reviewed and merged to `origin/main`, and execute inside an approved quiet window if `pyproject.toml`/`uv.lock` changed.

---

## Pre-Flight Snapshot (WSL Read-Only Custody & Backup Init)

Run on **WSL** first to establish a timestamped rollback backup directory (`BACKUP_DIR`) and fail closed unless `tier0-live-supervisor.service` is active, pinned strictly to `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8` (exact path equality on `WorkingDirectory` and anchored `^${expected_rel}/\.venv/bin/python` executable, rejecting `-old` suffixes or `current` symlinks), and has zero `LIVE_EXECUTION_ENABLED=true` across unit files, drop-ins, and `/proc/<pid>/environ`:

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
sup_exec="$(systemctl show -p ExecStart --value tier0-live-supervisor.service)"
sup_env="$(systemctl show -p Environment --value tier0-live-supervisor.service)"
sup_cmdline="$(tr '\0' ' ' < "/proc/${sup_pid}/cmdline")"
sup_proc_env="$(sudo cat "/proc/${sup_pid}/environ" | tr '\0' '\n')"
{
  printf 'WD=%s\nEXEC=%s\nENV=%s\nCMD=%s\n' "$sup_wd" "$sup_exec" "$sup_env" "$sup_cmdline"
} > "$BACKUP_DIR/tier0-live-supervisor.show"

if [[ "$sup_wd" != "$expected_rel" ]]; then
  echo "ABORT: tier0-live-supervisor WorkingDirectory='$sup_wd' != '$expected_rel'" >&2
  exit 1
fi
if grep -qE 'tier0-live-releases/current|20261201T034403Z-d079b85d3ee8[^/[:space:]]' <<<"${sup_wd} ${sup_exec} ${sup_cmdline}"; then
  echo "ABORT: supervisor references current symlink or non-canonical release suffix" >&2
  exit 1
fi
if ! grep -qE -- "^${expected_rel}/\\.venv/bin/python([[:space:]]|$)" <<<"$sup_cmdline"; then
  echo "ABORT: live supervisor PID $sup_pid cmdline executable not anchored to ${expected_rel}/.venv/bin/python" >&2
  exit 1
fi

unit_paths=(/etc/systemd/system/tier0-live-supervisor.service)
if sudo test -d /etc/systemd/system/tier0-live-supervisor.service.d; then
  unit_paths+=(/etc/systemd/system/tier0-live-supervisor.service.d)
fi
unit_hits=""
unit_hits_rc=0
unit_hits="$(sudo grep -rnE 'LIVE_EXECUTION_ENABLED=true' "${unit_paths[@]}" 2>&1)" || unit_hits_rc=$?
if [[ "$unit_hits_rc" -ne 1 || -n "$unit_hits" ]]; then
  echo "ABORT: LIVE_EXECUTION_ENABLED=true or unit scan error (rc=$unit_hits_rc): $unit_hits" >&2
  exit 1
fi

if grep -qE '(^|[[:space:]])LIVE_EXECUTION_ENABLED=true($|[[:space:]])' <<<"$sup_env" \
   || grep -Fxq 'LIVE_EXECUTION_ENABLED=true' <<<"$sup_proc_env"; then
  echo "ABORT: LIVE_EXECUTION_ENABLED=true present in supervisor runtime environment" >&2
  exit 1
fi
if [[ "$(grep -Fxc 'LIVE_EXECUTION_ENABLED=false' <<<"$sup_proc_env")" -ne 1 ]]; then
  echo "ABORT: expected exactly 1 LIVE_EXECUTION_ENABLED=false in /proc/${sup_pid}/environ" >&2
  exit 1
fi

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
cockpit_abs="$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py"
pids="$(lsof -tiTCP:12736 -sTCP:LISTEN || true)"
if [[ -n "$pids" ]]; then
  for pid in $pids; do
    p_comm="$(ps -p "$pid" -o comm=)"
    p_args="$(ps -p "$pid" -o args=)"
    echo "Checking :12736 PID $pid comm=$p_comm args=$p_args"
    if [[ "$p_comm" != *marimo && "$p_comm" != *python* && "$p_comm" != *uv ]]; then
      echo "ABORT: :12736 PID $pid executable '$p_comm' is not marimo/python/uv" >&2
      exit 1
    fi
    if ! grep -qE -- '(^|[[:space:]]|/)marimo([[:space:]]|$)' <<<"$p_args" \
       || ! grep -qE -- "(^|[[:space:]])${cockpit_abs}([[:space:]]|$)" <<<"$p_args" \
       || ! grep -qE -- '--port(=|[[:space:]]+)12736([[:space:]]|$)' <<<"$p_args"; then
      echo "ABORT: :12736 PID $pid args do not match anchored $cockpit_abs --port 12736: $p_args" >&2
      exit 1
    fi
  done
  for pid in $pids; do
    # Revalidate executable, anchored script, port, and listener ownership immediately before TERM
    p_comm_now="$(ps -p "$pid" -o comm=)"
    p_args_now="$(ps -p "$pid" -o args=)"
    live_listeners_now="$(lsof -tiTCP:12736 -sTCP:LISTEN || true)"
    if [[ "$p_comm_now" != *marimo && "$p_comm_now" != *python* && "$p_comm_now" != *uv ]] \
       || ! grep -qE -- "(^|[[:space:]])${cockpit_abs}([[:space:]]|$)" <<<"$p_args_now" \
       || ! grep -qE -- '--port(=|[[:space:]]+)12736([[:space:]]|$)' <<<"$p_args_now" \
       || ! grep -Fxq "$pid" <<<"$live_listeners_now"; then
      echo "ABORT: PID $pid identity or :12736 listener state changed before kill -TERM: $p_args_now" >&2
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

listen_pids=""
http_code=""
for _ in $(seq 1 15); do
  listen_pids="$(lsof -nP -tiTCP:12736 -sTCP:LISTEN -sTCP:^CLOSE_WAIT || true)"
  http_code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:12736/ || true)"
  if [[ -n "$listen_pids" && "$http_code" == "200" ]]; then
    break
  fi
  sleep 1
done
test "$http_code" = "200"
test -n "$listen_pids"

# Verify launched PID or its descendant owns 127.0.0.1:12736
owned=0
for lp in $listen_pids; do
  cur="$lp"
  while [[ -n "$cur" && "$cur" -gt 1 ]]; do
    if [[ "$cur" == "$launch_pid" ]]; then
      owned=1
      break
    fi
    cur="$(ps -p "$cur" -o ppid= | tr -d ' ')"
  done
done
test "$owned" -eq 1
lsof_listen_12736="$(lsof -nP -iTCP:12736 -sTCP:LISTEN)"
grep -q '127\.0\.0\.1:12736' <<<"$lsof_listen_12736"
echo "ROLLED BACK: Mac 127.0.0.1:12736 HTTP 200 owned by launcher_pid=$launch_pid (listener_pids=$listen_pids)"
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

for u in tier0-marimo-workbench.service tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service; do
  load_state="$(systemctl --user show -p LoadState --value "$u")"
  frag_path="$(systemctl --user show -p FragmentPath --value "$u")"
  printf '%s LoadState=%s FragmentPath=%s\n' "$u" "$load_state" "$frag_path" >> "$BACKUP_DIR/user_units_load_state.txt"

  if [[ "$u" == "tier0-marimo-workbench.service" ]]; then
    if [[ "$load_state" != "loaded" || -z "$frag_path" ]]; then
      echo "ABORT: $u LoadState='$load_state' FragmentPath='$frag_path'; cannot stop without verified backup" >&2
      exit 1
    fi
  elif [[ "$load_state" != "not-found" && ( "$load_state" != "loaded" || -z "$frag_path" ) ]]; then
    echo "ABORT: $u partial/unbacked unit state LoadState='$load_state' FragmentPath='$frag_path'" >&2
    exit 1
  fi

  if [[ "$load_state" == "loaded" ]]; then
    systemctl --user show "$u" > "$BACKUP_DIR/${u}.show"
    systemctl --user cat "$u" > "$BACKUP_DIR/${u}.unit"
  fi
done
```

### Apply

```bash
set -euo pipefail
for u in tier0-marimo-workbench.service tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service; do
  if systemctl --user is-active --quiet "$u"; then
    systemctl --user stop "$u"
  fi
  if systemctl --user is-enabled --quiet "$u" 2>/dev/null; then
    systemctl --user disable "$u"
  fi
  systemctl --user reset-failed "$u" 2>/dev/null || true
done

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
for _ in $(seq 1 10); do
  ss_rb="$(ss -H -ltn 'src 127.0.0.1 and sport = :12718' 2>&1)"
  http_code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:12718/ || true)"
  if [[ -n "$ss_rb" && "$http_code" == "200" ]]; then
    break
  fi
  sleep 1
done
test -n "$ss_rb"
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
**Goal:** Capture exact unit existence, enabled state (`enabled`, `enabled-runtime`, `disabled`, `static`, `indirect`, `masked`), and active state before mutating `/etc/systemd/system/tier0-openbb-backend.service*`, install repo-tracked `ops/systemd/tier0-openbb-backend.service`, wait briefly (`Type=simple`) until `127.0.0.1:16900` is owned by `MainPID` (rejecting `[::1]`), verify `/proc/<pid>/cmdline` (`--app-dir $HOME/noesis/src`) and strict HTTP `200` + `jq -se` widget parity (`>= 32` keys), and only then archive `$HOME/sota-data/openbb-tier0-backend`.

### Backup Existing Systemd Unit, Drop-ins & Service State (Fail-Closed)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

mkdir -p "$BACKUP_DIR/openbb-systemd"
UNIT_EXISTED=0
DROPIN_DIR_EXISTED=0
UNIT_ACTIVE_BEFORE="inactive"
UNIT_ENABLED_BEFORE="disabled"

if sudo test -e /etc/systemd/system/tier0-openbb-backend.service; then
  UNIT_EXISTED=1
  if ! sudo cp -a /etc/systemd/system/tier0-openbb-backend.service "$BACKUP_DIR/openbb-systemd/"; then
    echo "ABORT: failed to back up existing /etc/systemd/system/tier0-openbb-backend.service" >&2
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

if sudo test -d /etc/systemd/system/tier0-openbb-backend.service.d; then
  DROPIN_DIR_EXISTED=1
  if ! sudo cp -a /etc/systemd/system/tier0-openbb-backend.service.d "$BACKUP_DIR/openbb-systemd/"; then
    echo "ABORT: failed to back up existing /etc/systemd/system/tier0-openbb-backend.service.d" >&2
    exit 1
  fi
fi

{
  printf 'UNIT_EXISTED=%q\n' "$UNIT_EXISTED"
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

# Verify strict HTTP 200 and single JSON object with >= 32 OpenBB widgets via jq -se
widgets_code="$(curl -sS -o "$BACKUP_DIR/widgets_16900.json" -w '%{http_code}' --max-time 5 "http://127.0.0.1:16900/widgets.json")"
if [[ "$widgets_code" != "200" ]]; then
  echo "ABORT: expected HTTP 200 on http://127.0.0.1:16900/widgets.json, got $widgets_code" >&2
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

sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
if [[ "$DROPIN_DIR_EXISTED" == "1" ]]; then
  sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" /etc/systemd/system/
fi

if [[ "$UNIT_EXISTED" == "1" ]]; then
  sudo install -m 0644 "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
  sudo systemctl daemon-reload
  if [[ "$UNIT_ENABLED_BEFORE" == "enabled" ]]; then
    sudo systemctl enable tier0-openbb-backend.service
  elif [[ "$UNIT_ENABLED_BEFORE" == "disabled" ]]; then
    sudo systemctl disable tier0-openbb-backend.service
  fi
  if [[ "$UNIT_ACTIVE_BEFORE" == "active" ]]; then
    sudo systemctl restart tier0-openbb-backend.service
    sudo systemctl is-active --quiet tier0-openbb-backend.service
  else
    if systemctl is-active --quiet tier0-openbb-backend.service; then
      sudo systemctl stop tier0-openbb-backend.service
    fi
    test "$(systemctl show -p ActiveState --value tier0-openbb-backend.service)" = "inactive"
  fi
else
  if systemctl is-active --quiet tier0-openbb-backend.service; then
    sudo systemctl stop tier0-openbb-backend.service
  fi
  if systemctl is-enabled --quiet tier0-openbb-backend.service 2>/dev/null; then
    sudo systemctl disable tier0-openbb-backend.service
  fi
  sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
  sudo systemctl daemon-reload
  test "$(systemctl show -p LoadState --value tier0-openbb-backend.service)" = "not-found"
fi
```

---

## Step 5 — Recreate OTel/Grafana Containers & Verify `17/17` Guard (`15/15` Portals) [WSL]

**Host:** WSL2  
**Prerequisite:** Programmatically verify that PR `#524` (`logs/filelog` pipeline + `memory_limiter` `limit_mib <= 256` in `docker/otel-collector-config.yaml`) and PR `#525` (`otel/opentelemetry-collector-contrib:0.167.0@sha256:...` in `docker/compose.sota.yml`) are already present in `$HOME/noesis` before recreating containers.

### Backup Container Configs & Verify PR `#524` / `#525` Prerequisites (Fail-Closed)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

docker inspect docker-telemetry-exporter-1 docker-grafana-1 > "$BACKUP_DIR/containers_before.json"
jq -se 'length == 1 and (.[0] | type == "array" and length == 2)' "$BACKUP_DIR/containers_before.json" > /dev/null
jq -r '.[] | "\(.Name) image=\(.Config.Image) id=\(.Image)"' "$BACKUP_DIR/containers_before.json" | tee "$BACKUP_DIR/containers_before.summary"

# Executable prerequisite verification: PR #525 (0.167.0@sha256:<64-hex>) and PR #524 (logs/filelog + limit_mib <= 256)
"$HOME/noesis/.venv/bin/python" -I - "$HOME/noesis/docker/compose.sota.yml" "$HOME/noesis/docker/otel-collector-config.yaml" <<'PY'
import re, sys, yaml

with open(sys.argv[1], encoding="utf-8") as fh:
    compose = yaml.safe_load(fh)
img = compose["services"]["telemetry-exporter"]["image"]
if not isinstance(img, str) or not re.fullmatch(
    r"otel/opentelemetry-collector-contrib:0\.167\.0@sha256:[0-9a-f]{64}", img
):
    raise SystemExit(f"ABORT: PR #525 missing/unpinned; telemetry-exporter image={img!r}")

with open(sys.argv[2], encoding="utf-8") as fh:
    otel = yaml.safe_load(fh)
limit_mib = otel["processors"]["memory_limiter"]["limit_mib"]
if not isinstance(limit_mib, int) or limit_mib <= 0 or limit_mib > 256:
    raise SystemExit(f"ABORT: PR #524 memory_limiter limit_mib invalid: {limit_mib!r}")
filelog_pipe = otel["service"]["pipelines"]["logs/filelog"]
if filelog_pipe.get("receivers") != ["filelog"]:
    raise SystemExit(f"ABORT: PR #524 logs/filelog receivers={filelog_pipe.get('receivers')!r}")
procs = filelog_pipe.get("processors", [])
if "memory_limiter" not in procs or "batch/logs" in procs:
    raise SystemExit(f"ABORT: PR #524 logs/filelog processors invalid: {procs!r}")
print("PASS: PR #524 and PR #525 prerequisites verified in $HOME/noesis/docker/")
PY
```

### Apply & Verify `17/17` Guard + Single-Snapshot PA1/LIVE1 Parity

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/repo_state.env"

docker compose -f "$HOME/noesis/docker/compose.sota.yml" up -d --force-recreate telemetry-exporter grafana

# Wait briefly for strict HTTP 200 readiness across OTel health/metrics & Grafana before running guard
c_13133=""
c_9464=""
c_13001=""
for _ in $(seq 1 15); do
  c_13133="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:13133/ || true)"
  c_9464="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:9464/metrics || true)"
  c_13001="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:13001/api/health || true)"
  if [[ "$c_13133" == "200" && "$c_9464" == "200" && "$c_13001" == "200" ]]; then
    break
  fi
  sleep 2
done
test "$c_13133" = "200"
test "$c_9464" = "200"
test "$c_13001" = "200"

# Re-run workstation SOTA guard (Type=oneshot; check Result & ExecMainStatus, not status exit code)
sudo systemctl start tier0-workstation-sota-guard.service
guard_result="$(systemctl show -p Result --value tier0-workstation-sota-guard.service)"
guard_rc="$(systemctl show -p ExecMainStatus --value tier0-workstation-sota-guard.service)"
if [[ "$guard_result" != "success" || "$guard_rc" != "0" ]]; then
  echo "ABORT: guard service failed (Result=$guard_result, ExecMainStatus=$guard_rc)" >&2
  exit 1
fi

# Capture immutable single-snapshot copies BEFORE validating so jq and python read identical bytes
snap_dir="$BACKUP_DIR/snapshots"
mkdir -p "$snap_dir"
snap_guard="$snap_dir/workstation_preflight_resume_manifest.json"
snap_pa="$snap_dir/paper_farm_live_performance_manifest.json"
snap_live="$snap_dir/live_lane_performance_manifest.json"
cp "$HOME/sota-data/manifests/workstation_preflight_resume_manifest.json" "$snap_guard"
cp "$HOME/sota-data/manifests/paper_farm_live_performance_manifest.json" "$snap_pa"
cp "$HOME/sota-data/manifests/live_lane_performance_manifest.json" "$snap_live"

jq -se \
  --arg target "$TARGET_SHA" \
  '
  length == 1
  and (.[0] | type == "object")
  and (.[0].verdict == "PASS")
  and (.[0].passed == true)
  and (.[0].gates_passed == 17)
  and (.[0].gates_total == 17)
  and (.[0].portals_healthy == 15)
  and (.[0].portals_total == 15)
  and (.[0].guard_run.attempts[-1].guard_checkout_sha == $target)
  and (.[0].generated_at_utc | type == "string")
  ' "$snap_guard" > /dev/null

jq -se '
  length == 1
  and (.[0] | type == "object")
  and (.[0].generated_at_utc | type == "string")
  and (.[0].paper_only == true)
  and (.[0].live_execution_enabled == false)
  and (.[0].per_lane.ALPACA_PA1.account == "ALPACA_PA1")
  and (.[0].per_lane.ALPACA_PA1.inventory_parity_ok == true)
  and (.[0].per_lane.ALPACA_PA1.inventory_parity_reason == "ok")
  and (.[0].per_lane.ALPACA_PA1.reconcile_faults == 0)
  and (.[0].per_lane.ALPACA_PA1.reconcile_parked_fills_count == 0)
' "$snap_pa" > /dev/null

jq -se '
  length == 1
  and (.[0] | type == "object")
  and (.[0].generated_at_utc | type == "string")
  and (.[0].account == "ALPACA_LIVE1")
  and (.[0].live_execution_enabled == false)
  and (.[0].unprotected_shares_count == 0)
  and (.[0].all_shares_protected == true)
' "$snap_live" > /dev/null

# Enforce strict ISO-8601 bounds on the exact captured snapshots (guard >= start and <= now+60s; PA1 & LIVE1 age <= 900s and <= now+60s)
python3 -I -S - "$snap_guard" "$snap_pa" "$snap_live" "$ROLLOUT_START_UTC" <<'PY'
from datetime import datetime, timedelta, timezone
import json, sys

def parse_iso(val: object, label: str) -> datetime:
    if not isinstance(val, str):
        raise SystemExit(f"Invalid {label} type: {type(val)}")
    dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise SystemExit(f"Naive timestamp for {label}: {val}")
    return dt.astimezone(timezone.utc)

now_utc = datetime.now(timezone.utc)
start_dt = parse_iso(sys.argv[4], "ROLLOUT_START_UTC")

with open(sys.argv[1], encoding="utf-8") as fh:
    guard_dt = parse_iso(json.load(fh).get("generated_at_utc"), "guard.generated_at_utc")
if guard_dt < start_dt or guard_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Out-of-bounds guard timestamp: {guard_dt.isoformat()}")

with open(sys.argv[2], encoding="utf-8") as fh:
    pa_dt = parse_iso(json.load(fh).get("generated_at_utc"), "pa1.generated_at_utc")
if pa_dt < now_utc - timedelta(seconds=900) or pa_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Stale or future PA1 manifest timestamp: {pa_dt.isoformat()}")

with open(sys.argv[3], encoding="utf-8") as fh:
    live_dt = parse_iso(json.load(fh).get("generated_at_utc"), "live1.generated_at_utc")
if live_dt < now_utc - timedelta(seconds=900) or live_dt > now_utc + timedelta(seconds=60):
    raise SystemExit(f"Stale or future LIVE1 manifest timestamp: {live_dt.isoformat()}")

print(f"PASS: snapshots verified (guard={guard_dt.isoformat()}, pa1={pa_dt.isoformat()}, live1={live_dt.isoformat()})")
PY

echo "PASS: Workstation SOTA Guard verified 17/17 gates, 15/15 portals, PA1 parity, and LIVE1 custody at $TARGET_SHA."
```

### Rollback (Containers)

After restoring `$HOME/noesis` to `$PREV_SHA` (Step 3 Rollback), recreate containers from `$PREV_SHA`'s `docker/compose.sota.yml` and verify restored image digests match `$BACKUP_DIR/containers_before.json`, strict `jq -se` status/health (`docker-grafana-1` MUST have `.State.Health.Status == "healthy"` explicitly), and HTTP `200` on `:13133/`, `:9464/metrics`, `:13001/api/health`, and `:19090/-/ready`:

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

rb_13133=""
rb_9464=""
rb_13001=""
rb_19090=""
for _ in $(seq 1 15); do
  rb_13133="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:13133/ || true)"
  rb_9464="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:9464/metrics || true)"
  rb_13001="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:13001/api/health || true)"
  rb_19090="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:19090/-/ready || true)"
  if [[ "$rb_13133" == "200" && "$rb_9464" == "200" && "$rb_13001" == "200" && "$rb_19090" == "200" ]]; then
    break
  fi
  sleep 2
done
test "$rb_13133" = "200"
test "$rb_9464" = "200"
test "$rb_13001" = "200"
test "$rb_19090" = "200"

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

echo "ROLLED BACK: containers running, healthy (Grafana healthy explicitly verified), HTTP 200 across all 4 endpoints, and image parity verified against $PREV_SHA"
```
