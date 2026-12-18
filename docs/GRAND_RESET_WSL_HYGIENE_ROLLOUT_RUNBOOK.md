# Grand-Reset WSL & Mac Hygiene Owner-Approval Rollout Runbook

**Status:** Owner-Approval Required (Non-Autonomous)  
**Scope:** Retire legacy Mac (`:12736`) and WSL (`:12718`, `tier0-marimo-workbench.service`) Marimo processes, resolve the OpenBB `:16900` vs `:16902` split-brain onto the single repo-tracked `ops/systemd/tier0-openbb-backend.service` unit (`127.0.0.1:16900`), fast-forward WSL `$HOME/noesis` to signed `origin/main`, recreate OTel/Grafana containers after PR `#520` merges, and verify `tier0-workstation-sota-guard.service` reaches `17/17` gates (`15/15` portals).

> [!CAUTION]
> **Hard Custody & Non-Touch Invariants:**
> 1. **NEVER** stop, restart, edit, or unlock `tier0-live-supervisor.service` (`LIVE_EXECUTION_ENABLED=false`, `L06 KEEP_HARD_LOCKED`) or mutate `$HOME/tier0-live-releases/current`.
> 2. **NEVER** modify `src/tier0_sota/risk.py` (expected SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
> 3. **NEVER** expose broker ports on Mac (`MAC_BROKER_PORTS=0`) or print `.env*`, `age.txt`, or secret manifests.
> 4. **Preconditions before running Steps 3–5 on WSL:** Ensure PR `#526` (and PR `#520` for OTel memory limit `1024 MiB` before Step 5) have been reviewed and merged to `origin/main`, and you are inside an approved quiet window if `pyproject.toml`/`uv.lock` changed.

---

## Pre-Flight Snapshot (Mac + WSL Read-Only Baseline)

Run on **WSL** first to establish a timestamped rollback backup directory (`BACKUP_DIR`) and record custody invariants before touching any service:

```bash
set -euo pipefail
ROLLOUT_TS="$(date -u +%Y%m%dT%H%M%SZ)"
ROLLOUT_START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BACKUP_DIR="$HOME/sota-data/backups/grand-reset-hygiene-${ROLLOUT_TS}"
mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"

# Custody gate: immutable risk.py & hard-locked live supervisor
sha256sum "$HOME/noesis/src/tier0_sota/risk.py" | tee "$BACKUP_DIR/risk.sha256"
grep -Fx "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847  $HOME/noesis/src/tier0_sota/risk.py" "$BACKUP_DIR/risk.sha256"

live_state="$(systemctl show -p ActiveState,ExecStart,Environment --value tier0-live-supervisor.service)"
printf '%s\n' "$live_state" > "$BACKUP_DIR/tier0-live-supervisor.show"
if ! grep -q 'LIVE_EXECUTION_ENABLED=false' "$BACKUP_DIR/tier0-live-supervisor.show"; then
  echo "ABORT: tier0-live-supervisor.service missing LIVE_EXECUTION_ENABLED=false" >&2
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
**Prerequisite:** Confirm no owner session actively relies on `:12736` (`post_alert_sota_cockpit.py`).

### Inspect & Backup

```bash
set -euo pipefail
lsof -nP -iTCP:12736 -sTCP:LISTEN || true
```

### Apply

```bash
set -euo pipefail
pids="$(lsof -tiTCP:12736 -sTCP:LISTEN || true)"
if [[ -n "$pids" ]]; then
  echo "Stopping Mac Marimo :12736 PIDs: $pids"
  # Graceful SIGTERM first; inspect parent uv wrapper if any remains
  for pid in $pids; do
    ps -p "$pid" -o pid=,ppid=,command=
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
nohup uv --directory "$HOME/Documents/noesis" run --with marimo \
  marimo run src/tier0_sota/tv/post_alert_sota_cockpit.py --host 127.0.0.1 --port 12736 \
  > "$HOME/.cache/marimo-12736-rollback.log" 2>&1 &
sleep 2
lsof -nP -iTCP:12736 -sTCP:LISTEN
```

---

## Step 2 — Retire WSL Marimo Workbench (`:12718`) & Transient OpenBB `:16902` Units [WSL]

**Host:** WSL2  
**Target units:**
- User unit: `tier0-marimo-workbench.service` (`:12718`)
- Transient `systemd-run` user units: `tier0-openbb-finos-16902.service` (`:16902`) and `tier0-finos-bridge-16902.service`

### Backup Exact Unit Definitions Before Stopping

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

for u in tier0-marimo-workbench.service tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service; do
  systemctl --user show "$u" > "$BACKUP_DIR/${u}.show" 2>&1 || true
  systemctl --user cat "$u" > "$BACKUP_DIR/${u}.unit" 2>&1 || true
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

# Fail-closed check: both :12718 and :16902 must have zero TCP listeners
ss_out="$(ss -H -ltn '( sport = :12718 or sport = :16902 )')"
if [[ -n "$ss_out" ]]; then
  echo "ABORT: unexpected TCP listeners remain on :12718/:16902:" >&2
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
ss -H -ltn '( sport = :12718 )'
```

---

## Step 3 — Fast-Forward WSL `$HOME/noesis` to Signed `origin/main` [WSL]

**Host:** WSL2  
**Note:** `origin/main` commits carry GitHub's web-flow GPG signature (`B5690EEEBB952194`). Fast-forward uses strict `git merge --ff-only` after verifying clean working tree, `main` branch, and ancestry. If `pyproject.toml` or `uv.lock` changed between `PREV_SHA` and `TARGET_SHA`, this step **fails closed** unless `OWNER_APPROVED_UV_SYNC=1` is explicitly set during a quiet window (never mutating the shared `.venv` silently underneath active `PAPER` workers).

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
PREV_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"
TARGET_SHA="$(git -C "$HOME/noesis" rev-parse origin/main)"
git -C "$HOME/noesis" merge-base --is-ancestor "$PREV_SHA" "$TARGET_SHA"

lock_diff="$(git -C "$HOME/noesis" diff --name-only "$PREV_SHA" "$TARGET_SHA" -- pyproject.toml uv.lock)"
SYNC_APPLIED=0
if [[ -n "$lock_diff" && "${OWNER_APPROVED_UV_SYNC:-0}" != "1" ]]; then
  echo "ABORT: pyproject.toml/uv.lock changed ($lock_diff)." >&2
  echo "Stop non-live PAPER units during a quiet window and re-run with OWNER_APPROVED_UV_SYNC=1." >&2
  exit 1
fi

{
  printf 'PREV_SHA=%q\n' "$PREV_SHA"
  printf 'TARGET_SHA=%q\n' "$TARGET_SHA"
  printf 'LOCK_DIFF=%q\n' "$lock_diff"
} > "$BACKUP_DIR/repo_state.env"

git -C "$HOME/noesis" merge --ff-only "$TARGET_SHA"
NEW_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"
if [[ "$NEW_SHA" != "$TARGET_SHA" ]]; then
  echo "ABORT: HEAD ($NEW_SHA) != TARGET_SHA ($TARGET_SHA) after ff-only merge." >&2
  exit 1
fi

if [[ -n "$lock_diff" ]]; then
  uv --project "$HOME/noesis" sync --frozen
  SYNC_APPLIED=1
fi
printf 'SYNC_APPLIED=%q\n' "$SYNC_APPLIED" >> "$BACKUP_DIR/repo_state.env"

# Re-verify risk.py custody invariant after fast-forward
grep -Fx "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847  $HOME/noesis/src/tier0_sota/risk.py" <(sha256sum "$HOME/noesis/src/tier0_sota/risk.py")
echo "PASS: $HOME/noesis fast-forwarded $PREV_SHA -> $TARGET_SHA"
```

### Rollback (Git Fast-Forward)

Do **not** use `git merge --ff-only "$PREV_SHA"` (that is a no-op when `HEAD` is ahead). Verify the tree is clean, confirm `HEAD == TARGET_SHA` and `$PREV_SHA` is an ancestor of `HEAD`, reset strictly to `$PREV_SHA`, and resync `--frozen` if `SYNC_APPLIED=1`:

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/repo_state.env"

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
git -C "$HOME/noesis" merge-base --is-ancestor "$PREV_SHA" HEAD
git -C "$HOME/noesis" reset --hard "$PREV_SHA"
if [[ "$(git -C "$HOME/noesis" rev-parse HEAD)" != "$PREV_SHA" ]]; then
  echo "ABORT: rollback HEAD mismatch." >&2
  exit 1
fi

if [[ "${SYNC_APPLIED:-0}" == "1" ]]; then
  uv --project "$HOME/noesis" sync --frozen
fi
echo "ROLLED BACK: $HOME/noesis restored to $PREV_SHA"
```

---

## Step 4 — Converge `tier0-openbb-backend.service` (`:16900`) onto Repo `~/noesis/src` & Archive Stale `/sota-data/openbb-tier0-backend` [WSL]

**Host:** WSL2  
**Goal:** Replace any stale systemd definition/drop-in referencing `$HOME/sota-data/openbb-tier0-backend` with repo-tracked `ops/systemd/tier0-openbb-backend.service` (`--app-dir "$${repo_root}/src"`, `LIVE_EXECUTION_ENABLED=false`, immutable `risk.py` & live-port `ExecStartPre`), verify widget parity (`>= 35` widgets) and active `/proc/<pid>/cmdline`, and only then archive `$HOME/sota-data/openbb-tier0-backend`.

### Backup Existing Systemd Unit, Drop-ins & Service State

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

mkdir -p "$BACKUP_DIR/openbb-systemd"
sudo cp -a /etc/systemd/system/tier0-openbb-backend.service "$BACKUP_DIR/openbb-systemd/" 2>/dev/null || true
sudo cp -a /etc/systemd/system/tier0-openbb-backend.service.d "$BACKUP_DIR/openbb-systemd/" 2>/dev/null || true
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
sudo systemctl restart tier0-openbb-backend.service
sudo systemctl is-active --quiet tier0-openbb-backend.service

# Verify active ExecStart= & runtime cmdline BEFORE retiring stale directory
active_exec="$(systemctl show -p ExecStart --value tier0-openbb-backend.service)"
if grep -q 'openbb-tier0-backend' <<<"$active_exec"; then
  echo "ABORT: active ExecStart still references stale openbb-tier0-backend: $active_exec" >&2
  exit 1
fi
if ! grep -q 'tier0_sota.openbb_backend.main:app' <<<"$active_exec"; then
  echo "ABORT: active ExecStart missing tier0_sota.openbb_backend.main:app: $active_exec" >&2
  exit 1
fi

main_pid="$(systemctl show -p MainPID --value tier0-openbb-backend.service)"
test "$main_pid" -gt 1
cmdline="$(tr '\0' ' ' < "/proc/${main_pid}/cmdline")"
if grep -q 'openbb-tier0-backend' <<<"$cmdline"; then
  echo "ABORT: live PID $main_pid cmdline references stale openbb-tier0-backend: $cmdline" >&2
  exit 1
fi
if ! grep -qE -- "--app-dir[[:space:]]+$HOME/noesis/src" <<<"$cmdline"; then
  echo "ABORT: live PID $main_pid cmdline missing --app-dir $HOME/noesis/src: $cmdline" >&2
  exit 1
fi

# Verify HTTP 200 and >= 35 widgets on 127.0.0.1:16900
curl -fsS --max-time 5 "http://127.0.0.1:16900/widgets.json" > "$BACKUP_DIR/widgets_16900.json"
python3 - "$BACKUP_DIR/widgets_16900.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)
assert isinstance(data, dict), f"expected JSON object, got {type(data)}"
assert len(data) >= 35, f"expected >= 35 OpenBB widgets, got {len(data)}"
print(f"PASS: OpenBB :16900 serving {len(data)} widgets from repo src")
PY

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

retired_dir="$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"
if [[ -d "$retired_dir" && ! -e "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$retired_dir" "$HOME/sota-data/openbb-tier0-backend"
fi

if [[ -f "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" ]]; then
  sudo install -m 0644 "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
fi
sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
if [[ -d "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" ]]; then
  sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" /etc/systemd/system/
fi

sudo systemctl daemon-reload
sudo systemctl restart tier0-openbb-backend.service
sudo systemctl is-active --quiet tier0-openbb-backend.service
```

---

## Step 5 — Recreate OTel/Grafana Containers & Verify `17/17` Guard (`15/15` Portals) [WSL]

**Host:** WSL2  
**Prerequisite:** PR `#520` (bumping `telemetry-exporter` memory limit in `docker/compose.sota.yml` and `docker/otel-collector-config.yaml`) MUST already be merged and pulled into `$HOME/noesis` via Step 3.

### Backup Container Configs

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"

docker inspect docker-telemetry-exporter-1 docker-grafana-1 > "$BACKUP_DIR/containers_before.json" 2>&1 || true
```

### Apply & Verify `17/17` Guard

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/rollout_meta.env"
# shellcheck source=/dev/null
source "$BACKUP_DIR/repo_state.env"

docker compose -f "$HOME/noesis/docker/compose.sota.yml" up -d --force-recreate telemetry-exporter grafana

# Wait briefly for OTel health/metrics & Grafana readiness before running guard
for _ in $(seq 1 15); do
  if curl -fsS --max-time 2 http://127.0.0.1:13133/ >/dev/null 2>&1 \
     && curl -fsS --max-time 2 http://127.0.0.1:9464/metrics >/dev/null 2>&1 \
     && curl -fsS --max-time 2 http://127.0.0.1:13001/api/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS --max-time 3 http://127.0.0.1:13133/ >/dev/null
curl -fsS --max-time 3 http://127.0.0.1:9464/metrics >/dev/null

# Re-run workstation SOTA guard (Type=oneshot; check Result & ExecMainStatus, not status exit code)
sudo systemctl start tier0-workstation-sota-guard.service
guard_result="$(systemctl show -p Result --value tier0-workstation-sota-guard.service)"
guard_rc="$(systemctl show -p ExecMainStatus --value tier0-workstation-sota-guard.service)"
if [[ "$guard_result" != "success" || "$guard_rc" != "0" ]]; then
  echo "ABORT: guard service failed (Result=$guard_result, ExecMainStatus=$guard_rc)" >&2
  exit 1
fi

manifest="$HOME/sota-data/reports/workstation_preflight_resume_manifest.json"
jq -e \
  --arg target "$TARGET_SHA" \
  --arg start "$ROLLOUT_START_UTC" \
  '
  .verdict == "PASS"
  and .passed == true
  and .gates_passed == 17
  and .gates_total == 17
  and .portals_healthy == 15
  and .portals_total == 15
  and (.guard_run.attempts[-1].guard_checkout_sha == $target)
  and (.generated_at_utc >= $start)
  ' "$manifest" > /dev/null

# Verify ALPACA_PA1 reconcile parity report explicitly (report separately if deferred)
if [[ -f "$HOME/sota-data/reports/live_lane_performance_manifest.json" ]]; then
  jq '{live_execution_enabled, unprotected_shares_count, all_shares_protected, open_positions_count}' \
    "$HOME/sota-data/reports/live_lane_performance_manifest.json"
fi
echo "PASS: Workstation SOTA Guard verified 17/17 gates and 15/15 portals at $TARGET_SHA."
```

### Rollback (Containers)

If `telemetry-exporter` or `grafana` regresses under the new compose/config after Step 3 rollback to `$PREV_SHA`:

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/repo_state.env"

cur_sha="$(git -C "$HOME/noesis" rev-parse HEAD)"
if [[ "$cur_sha" != "$PREV_SHA" ]]; then
  echo "ABORT: roll back $HOME/noesis to $PREV_SHA (Step 3 Rollback) before recreating previous containers." >&2
  exit 1
fi

docker compose -f "$HOME/noesis/docker/compose.sota.yml" up -d --force-recreate telemetry-exporter grafana
docker inspect -f '{{.Name}} status={{.State.Status}}' docker-telemetry-exporter-1 docker-grafana-1
```
