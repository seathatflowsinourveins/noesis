# Grand-Reset WSL & Mac Hygiene Owner-Approval Rollout Runbook

**Status:** Owner-Approval Required (Non-Autonomous)  
**Scope:** Retire legacy Mac (`:12736`) and WSL (`:12718`, user `tier0-marimo-workbench.service`) Marimo processes, resolve OpenBB `:16900` vs `:16902` onto `ops/systemd/tier0-openbb-backend.service`, fast-forward WSL `$HOME/noesis` to verified `origin/main`, recreate `telemetry-exporter`/`grafana` after PRs `#524`/`#525`/`#526`/`#535` merge, and verify `17/17` gates (`15/15` HTTP `200` portals) via native OS/repo tools.

> [!CAUTION]
> **Hard Custody & Non-Touch Invariants:**
> 1. **NEVER** stop, restart, edit, or unlock `tier0-live-supervisor.service` (`LIVE_EXECUTION_ENABLED=false`, `L06 KEEP_HARD_LOCKED`, `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8` or `current`) or mutate `$HOME/tier0-live-releases/current`.
> 2. **NEVER** modify `src/tier0_sota/risk.py` (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
> 3. **NEVER** open Mac broker ports (`MAC_BROKER_PORTS=0`) or inspect/emit `.env*`, `age.txt`, secret `config.json`, or `live_account_tier1_telemetry_manifest.json` (never run under `set -x`).
> 4. **Preconditions for Steps 3–5:** Wait for PRs `#524`, `#525`, `#526`, and `#535` to merge to `origin/main`. Execute inside a quiet window if `pyproject.toml` or `uv.lock` changed.

## Pre-Flight (WSL Custody & Backup Initialization)
```bash
set -euo pipefail
ROLLOUT_TS="$(date -u +%Y%m%dT%H%M%SZ)"
export BACKUP_DIR="$HOME/sota-data/backups/grand-reset-hygiene-${ROLLOUT_TS}"
mkdir -p "$BACKUP_DIR" && chmod 700 "$BACKUP_DIR"
printf 'export ROLLOUT_TS=%q\n' "$ROLLOUT_TS" > "$BACKUP_DIR/env.sh"
printf '%s  %s\n' "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" "$HOME/noesis/src/tier0_sota/risk.py" | sha256sum -c -
systemctl is-active --quiet tier0-live-supervisor.service
systemctl show -p Id,LoadState,ActiveState,SubState,MainPID,FragmentPath,WorkingDirectory tier0-live-supervisor.service > "$BACKUP_DIR/supervisor.meta"
systemctl show -p MainPID --value tier0-live-supervisor.service > "$BACKUP_DIR/supervisor_mainpid.txt"
readlink -f "$HOME/tier0-live-releases/current" > "$BACKUP_DIR/live_release_current.txt"
sup_exec="$(systemctl show -p ExecStart --value tier0-live-supervisor.service)"
grep -qE 'tier0-live-releases/(20261201T034403Z-d079b85d3ee8|current)\b' <<<"$sup_exec"
grep -qF 'LIVE_EXECUTION_ENABLED=false' <<<"$sup_exec"
if grep -qF 'LIVE_EXECUTION_ENABLED=true' <<<"$sup_exec"; then exit 1; fi
```

## Step 1: Retire Legacy Mac Marimo Cockpit (`127.0.0.1:12736`)
### Apply (Mac)
```bash
set -euo pipefail
pids=""; lsof_rc=0
pids="$(lsof -t -nP -iTCP:12736 -sTCP:LISTEN 2>&1)" || lsof_rc=$?
if [[ "$lsof_rc" -gt 1 || ( "$lsof_rc" -eq 1 && -n "$pids" ) ]]; then
  echo "ABORT: lsof failed on :12736 (rc=$lsof_rc): $pids" >&2; exit 1
fi
for pid in $pids; do
  ps -p "$pid" -o pid=,ppid=,comm=,args=
  cmd_args="$(ps -p "$pid" -o args=)"
  grep -qF 'marimo' <<<"$cmd_args"
  grep -qF 'docker/marimo/post_alert_sota_cockpit.py' <<<"$cmd_args"
  kill -TERM "$pid"
done
[[ -z "$pids" ]] || sleep 2
for port_spec in 12736 4001,4002,7496,7497,8796,8798; do
  rc=0; out="$(lsof -nP -iTCP:"$port_spec" -sTCP:LISTEN 2>&1)" || rc=$?
  test "$rc" -eq 1 -a -z "$out"
done
```
### Rollback (Mac)
```bash
set -euo pipefail
nohup uv --directory "$HOME/Documents/noesis" run --with marimo \
  marimo run "$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py" \
  --host 127.0.0.1 --port 12736 > "${TMPDIR:-/tmp}/marimo_12736.log" 2>&1 &
```

## Step 2: Retire WSL User Marimo (`:12718`) & Transient OpenBB (`:16902`)
### Apply (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
m_active=0; m_enabled=0
if systemctl --user is-active --quiet tier0-marimo-workbench.service; then m_active=1; fi
if systemctl --user is-enabled --quiet tier0-marimo-workbench.service; then m_enabled=1; fi
printf 'MARIMO_WAS_ACTIVE=%s\nMARIMO_WAS_ENABLED=%s\n' "$m_active" "$m_enabled" > "$BACKUP_DIR/marimo_state.env"
if [[ "$m_active" == "1" || "$m_enabled" == "1" ]]; then
  systemctl --user disable --now tier0-marimo-workbench.service
fi
transient_list="$(systemctl list-units --type=service --state=running --no-legend --plain 'run-*')"
while IFS= read -r unit; do
  [[ -n "$unit" ]] || continue
  unit_exec="$(systemctl show -p ExecStart --value "$unit")"
  if grep -qE -- '(--port(=|[[:space:]]+)16902\b|:16902\b)' <<<"$unit_exec" \
     && grep -qE '(tier0_sota\.openbb_backend|uvicorn|openbb)' <<<"$unit_exec"; then
    if grep -qE -- '(--port(=|[[:space:]]+)16900\b|:16900\b)' <<<"$unit_exec"; then exit 1; fi
    sudo systemctl stop "$unit"
  fi
done < <(awk '{print $1}' <<<"$transient_list")
remaining_sockets="$(ss -H -ltn '( sport = :12718 or sport = :16902 )')"
test -z "$remaining_sockets"
```
### Rollback (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/marimo_state.env"
if [[ "${MARIMO_WAS_ENABLED:-0}" == "1" ]]; then systemctl --user enable tier0-marimo-workbench.service; fi
if [[ "${MARIMO_WAS_ACTIVE:-0}" == "1" ]]; then systemctl --user start tier0-marimo-workbench.service; fi
```

## Step 3: Fast-Forward WSL `$HOME/noesis` to Verified `origin/main`
### Apply (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
test "$(git -C "$HOME/noesis" symbolic-ref --quiet --short HEAD)" = "main"
git_dirty="$(git -C "$HOME/noesis" status --porcelain)"
test -z "$git_dirty"
PRE_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"
printf '%s\n' "$PRE_SHA" > "$BACKUP_DIR/pre_rollout_sha.txt"
git -C "$HOME/noesis" fetch origin main
TARGET_SHA="$(git -C "$HOME/noesis" rev-parse origin/main)"
git -C "$HOME/noesis" merge-base --is-ancestor "$PRE_SHA" "$TARGET_SHA"
if git -C "$HOME/noesis" config --get gpg.format > /dev/null 2>&1; then
  git -C "$HOME/noesis" verify-commit "$TARGET_SHA"
fi
dep_diff="$(git -C "$HOME/noesis" diff --name-only "$PRE_SHA" "$TARGET_SHA" -- pyproject.toml uv.lock)"
git -C "$HOME/noesis" merge --ff-only "$TARGET_SHA"
test "$(git -C "$HOME/noesis" rev-parse HEAD)" = "$TARGET_SHA"
printf 'RAN_UV_SYNC=0\n' > "$BACKUP_DIR/step3_state.env"
if [[ -n "$dep_diff" ]]; then
  printf 'RAN_UV_SYNC=1\n' > "$BACKUP_DIR/step3_state.env"
  UV_PROJECT_ENVIRONMENT="$HOME/noesis/.venv" uv --project "$HOME/noesis" sync --frozen
fi
printf '%s  %s\n' "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" "$HOME/noesis/src/tier0_sota/risk.py" | sha256sum -c -
```
### Rollback (WSL)
```bash
set -euo pipefail
git -C "$HOME/noesis" reset --hard "$(cat "$BACKUP_DIR/pre_rollout_sha.txt")"
if [[ -f "$BACKUP_DIR/step3_state.env" ]]; then
  # shellcheck source=/dev/null
  source "$BACKUP_DIR/step3_state.env"
fi
if [[ "${RAN_UV_SYNC:-0}" == "1" ]]; then
  UV_PROJECT_ENVIRONMENT="$HOME/noesis/.venv" uv --project "$HOME/noesis" sync --frozen
fi
```

## Step 4: Converge OpenBB Backend (`127.0.0.1:16900`) on Repo-Tracked Unit
### Apply (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
mkdir -p "$BACKUP_DIR/openbb-systemd"
load_state="$(systemctl show -p LoadState --value tier0-openbb-backend.service)"
active_before="$(systemctl show -p ActiveState --value tier0-openbb-backend.service)"
en_rc=0; en_before="$(systemctl is-enabled tier0-openbb-backend.service 2>&1)" || en_rc=$?
if [[ "$en_rc" -gt 1 && "$en_rc" -ne 4 ]]; then echo "ABORT: is-enabled rc=$en_rc ($en_before)" >&2; exit 1; fi
printf 'OPENBB_LOAD_STATE=%q\nOPENBB_ACTIVE_BEFORE=%q\nOPENBB_ENABLED_BEFORE=%q\n' \
  "$load_state" "$active_before" "$en_before" > "$BACKUP_DIR/openbb_state.env"
for p in /etc/systemd/system/tier0-openbb-backend.service /etc/systemd/system/tier0-openbb-backend.service.d; do
  if [[ -e "$p" ]]; then sudo cp -a "$p" "$BACKUP_DIR/openbb-systemd/"; fi
done
sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
sudo install -m 0644 "$HOME/noesis/ops/systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
sudo install -d -m 0755 /etc/systemd/system/tier0-openbb-backend.service.d
printf '[Service]\nUser=%s\nGroup=%s\n' "$(id -un)" "$(id -gn)" | \
  sudo tee /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf > /dev/null
sudo chmod 0644 /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf
sudo systemd-analyze verify --man=no /etc/systemd/system/tier0-openbb-backend.service
sudo systemctl daemon-reload
sudo systemctl enable --now tier0-openbb-backend.service
sudo systemctl restart tier0-openbb-backend.service
sudo systemctl is-active --quiet tier0-openbb-backend.service
curl -fsS --noproxy '*' --retry 10 --retry-delay 1 --retry-connrefused --max-time 5 \
  "http://127.0.0.1:16900/widgets.json" | jq -se 'length == 1 and (.[0] | type == "object" and (keys | length) >= 32)' > /dev/null
if [[ -d "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$HOME/sota-data/openbb-tier0-backend" "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"
fi
```
### Rollback (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
# shellcheck source=/dev/null
source "$BACKUP_DIR/openbb_state.env"
if [[ -d "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}" && ! -e "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}" "$HOME/sota-data/openbb-tier0-backend"
fi
sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
if [[ -d "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" ]]; then
  sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" /etc/systemd/system/
fi
if [[ -f "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" ]]; then
  sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
elif [[ "$OPENBB_LOAD_STATE" == "not-found" ]]; then
  sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
fi
sudo systemctl daemon-reload
case "${OPENBB_ENABLED_BEFORE:-}" in
  enabled) sudo systemctl enable tier0-openbb-backend.service ;;
  disabled) sudo systemctl disable tier0-openbb-backend.service ;;
esac
if [[ "${OPENBB_ACTIVE_BEFORE:-}" == "active" ]]; then
  sudo systemctl restart tier0-openbb-backend.service
elif systemctl is-active --quiet tier0-openbb-backend.service; then
  sudo systemctl stop tier0-openbb-backend.service
fi
```

## Step 5: Recreate Telemetry/Grafana, Run Guard `17/17`, & Verify Custody Manifests
### Apply (WSL)
```bash
set -euo pipefail
compose_file="$HOME/noesis/docker/compose.sota.yml"
grep -qE 'otel/opentelemetry-collector-contrib:0\.167\.0@sha256:[0-9a-f]{64}' "$compose_file"
grep -qF 'logs/filelog' "$HOME/noesis/docker/otel-collector-config.yaml"
docker compose -f "$compose_file" up -d --force-recreate --wait telemetry-exporter grafana
docker inspect docker-telemetry-exporter-1 | jq -se 'length == 1 and .[0].State.Status == "running"' > /dev/null
docker inspect docker-grafana-1 | jq -se 'length == 1 and .[0].State.Status == "running" and .[0].State.Health.Status == "healthy"' > /dev/null
for ep in "http://127.0.0.1:13133/" "http://127.0.0.1:9464/metrics" "http://127.0.0.1:13001/"; do
  curl -fsS --noproxy '*' --retry 10 --retry-delay 1 --retry-connrefused --max-time 5 "$ep" > /dev/null
done
bash "$HOME/noesis/scripts/preflight_resume.sh"
data_root="${TIER0_DATA_ROOT:-$HOME/sota-data}"
now_s="$(date +%s)"
jq_fresh() { jq -se --argjson now "$now_s" "length == 1 and (.[0] | ($2) and ((.generated_at_utc | sub(\"\\\\.[0-9]+\"; \"\") | sub(\"(\\\\+00:00|Z)$\"; \"Z\") | fromdateiso8601) as \$t | (\$t >= (\$now - 300) and \$t <= (\$now + 60))))" "$1" > /dev/null; }
(cd "$data_root/manifests" && sha256sum -c paper_farm_live_performance_manifest.json.sha256)
jq_fresh "$data_root/manifests/workstation_preflight_resume_manifest.json" '.verdict == "PASS" and .passed == true and .gates_passed == 17 and .gates_total == 17 and .portals_healthy == 15 and .portals_total == 15 and .paper_only == true and .live_execution_enabled == false'
jq_fresh "$data_root/manifests/paper_farm_live_performance_manifest.json" '.paper_only == true and .live_execution_enabled == false and .per_lane.ALPACA_PA1.inventory_parity_ok == true and .per_lane.ALPACA_PA1.reconcile_faults == 0'
jq_fresh "$data_root/manifests/alpaca_pa1_live_automation_status.json" '.paper_only == true and .live_execution_enabled == false and .inventory_parity_ok == true and .reconcile_faults == 0 and .reconcile_parked_fills_count == 0'
jq_fresh "$data_root/manifests/live_lane_performance_manifest.json" '.paper_only == false and .live_execution_enabled == false and .all_shares_protected == true and .unprotected_shares_count == 0'
jq_fresh "$data_root/live/manifests/lossless_coverage_manifest.json" '.paper_only == false and .live_execution_enabled == false and .all_shares_protected == true and .complete == true and .unprotected_shares_count == 0 and .fractional_unprotected_qty == "0"'
jq_fresh "$data_root/manifests/lossless_coverage_manifest.json" '.paper_only == true and .live_execution_enabled == false and .all_shares_protected == true and .complete == true and .unprotected_shares_count == 0 and .fractional_unprotected_qty == "0"'
jq_fresh "$data_root/manifests/ibkr_du_4002_live_automation_status.json" '.paper_only == true and .live_execution_enabled == false and .worker_active == true and .native_submitter_wired == true and .unprotected_shares_count == 0'
systemctl is-active --quiet tier0-live-supervisor.service
test "$(systemctl show -p MainPID --value tier0-live-supervisor.service)" = "$(cat "$BACKUP_DIR/supervisor_mainpid.txt")"
test "$(readlink -f "$HOME/tier0-live-releases/current")" = "$(cat "$BACKUP_DIR/live_release_current.txt")"
```
### Rollback (WSL)
```bash
set -euo pipefail
# Execute Step 3 Rollback first to restore previous compose/collector SHAs, then recreate:
docker compose -f "$HOME/noesis/docker/compose.sota.yml" up -d --force-recreate --wait telemetry-exporter grafana
bash "$HOME/noesis/scripts/preflight_resume.sh"
```
