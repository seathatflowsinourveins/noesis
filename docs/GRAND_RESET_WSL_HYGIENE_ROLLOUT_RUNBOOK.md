# Grand-Reset WSL & Mac Hygiene Owner-Approval Rollout Runbook

**Status:** Owner-Approval Required (Non-Autonomous)
**Scope:** Retire legacy Mac (`:12736`) and WSL (`:12718`, user `tier0-marimo-workbench.service`) Marimo processes, resolve OpenBB `:16900` vs `:16902` onto `ops/systemd/tier0-openbb-backend.service`, fast-forward WSL `$HOME/noesis` to verified `origin/main`, recreate `telemetry-exporter`/`grafana` after PRs `#524`/`#525`/`#526`/`#535` merge, and verify `17/17` gates (`15/15` HTTP `200` portals) via native OS/repo tools.

> [!CAUTION]
> **Hard Custody & Non-Touch Invariants:**
> 1. **NEVER** stop, restart, edit, or unlock `tier0-live-supervisor.service` (`LIVE_EXECUTION_ENABLED=false`, `L06 KEEP_HARD_LOCKED`, `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8` or `current`) or mutate `$HOME/tier0-live-releases/current`.
> 2. **NEVER** modify `src/tier0_sota/risk.py` (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
> 3. **NEVER** open Mac broker ports (`MAC_BROKER_PORTS=0`) or inspect/emit `.env*`, `age.txt`, secret `config.json`, or `live_account_tier1_telemetry_manifest.json` (never run under `set -x`).
> 4. **Preconditions for Steps 3–5:** Wait for PRs `#524`, `#525`, `#526`, and `#535` to merge to `origin/main`. Abort Step 3 if `pyproject.toml` or `uv.lock` changed (requires offline supervisor maintenance window).

## Pre-Flight (WSL Custody & Backup Initialization)
```bash
set -euo pipefail
ROLLOUT_TS="$(date -u +%Y%m%dT%H%M%SZ)"; export BACKUP_DIR="$HOME/sota-data/backups/grand-reset-hygiene-${ROLLOUT_TS}"
mkdir -p "$BACKUP_DIR"; chmod 700 "$BACKUP_DIR"; printf 'export ROLLOUT_TS=%q\nexport BACKUP_DIR=%q\n' "$ROLLOUT_TS" "$BACKUP_DIR" > "$BACKUP_DIR/env.sh"
printf '%s  %s\n' "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" "$HOME/noesis/src/tier0_sota/risk.py" | sha256sum -c -
systemctl is-active --quiet tier0-live-supervisor.service; systemctl show -p Id,LoadState,ActiveState,SubState,MainPID,FragmentPath,WorkingDirectory tier0-live-supervisor.service > "$BACKUP_DIR/supervisor.meta"
sup_pid="$(systemctl show -p MainPID --value tier0-live-supervisor.service)"; [[ "$sup_pid" =~ ^[0-9]+$ && "$sup_pid" -gt 0 ]]; printf '%s\n' "$sup_pid" > "$BACKUP_DIR/supervisor_mainpid.txt"
test -L "$HOME/tier0-live-releases/current"; cur_rel="$(readlink -f "$HOME/tier0-live-releases/current")"; [[ "$cur_rel" == "$HOME/tier0-live-releases/"* ]]; test -d "$cur_rel"; printf '%s\n' "$cur_rel" > "$BACKUP_DIR/live_release_current.txt"
sup_exec="$(systemctl show -p ExecStart --value tier0-live-supervisor.service)"
grep -qE 'tier0-live-releases/(20261201T034403Z-d079b85d3ee8|current)\b' <<<"$sup_exec"; grep -qF 'LIVE_EXECUTION_ENABLED=false' <<<"$sup_exec"
if grep -qF 'LIVE_EXECUTION_ENABLED=true' <<<"$sup_exec"; then exit 1; fi
pre_data_root="${TIER0_DATA_ROOT:-$HOME/sota-data}"; test ! -L "$HOME/sota-data" -a "$pre_data_root" = "$HOME/sota-data" -a "$(readlink -f "$pre_data_root")" = "$(readlink -f "$HOME/sota-data")" -a "${TIER0_PAPER_MANIFESTS_DIR:-$pre_data_root/manifests}" = "$pre_data_root/manifests" -a "$(readlink -f "${TIER0_PAPER_MANIFESTS_DIR:-$pre_data_root/manifests}")" = "$(readlink -f "$pre_data_root/manifests")" -a -d "$pre_data_root/manifests"; live_data_root="$(sed -nE 's/.*TIER0_DATA_ROOT=([^[:space:];"]+).*/\1/p' <<<"$sup_exec")"; test -n "$live_data_root" -a -d "$live_data_root/live/manifests" -a -d "$pre_data_root/live/manifests"; if [[ "$live_data_root" != "$pre_data_root" ]]; then test "$(readlink -f "$pre_data_root/live/manifests")" = "$(readlink -f "$live_data_root/live/manifests")"; fi
```
## Step 1: Retire Legacy Mac Marimo Cockpit (`127.0.0.1:12736`)
### Apply (Mac)
```bash
set -euo pipefail
mkdir -p "$HOME/.local/state/noesis"
pids=""; lsof_rc=0; pids="$(lsof -t -nP -iTCP:12736 -sTCP:LISTEN 2>&1)" || lsof_rc=$?
if [[ "$lsof_rc" -gt 1 || ( "$lsof_rc" -eq 1 && -n "$pids" ) ]]; then echo "ABORT: lsof failed on :12736 (rc=$lsof_rc): $pids" >&2; exit 1; fi
mac_was_active=0
for pid in $pids; do
  ps -p "$pid" -o pid=,ppid=,comm=,args=; cmd_args="$(ps -p "$pid" -o args=)"
  grep -qE '^([^[:space:]]*/)?(marimo|python[0-9.]*([[:space:]]+-[A-Za-z0-9]+)*[[:space:]]+(-m[[:space:]]+marimo|([^[:space:]]*/)?marimo))[[:space:]]+run[[:space:]]+([^[:space:]]*/)?docker/marimo/post_alert_sota_cockpit\.py([[:space:]]|$)' <<<"$cmd_args"; grep -qE -- '--port(=|[[:space:]]+)12736([[:space:]]|$)' <<<"$cmd_args"
  mac_was_active=1; kill -TERM "$pid"
done
printf 'MAC_MARIMO_WAS_ACTIVE=%q\n' "$mac_was_active" > "$HOME/.local/state/noesis/mac_marimo_state.env"
[[ -z "$pids" ]] || sleep 2
for port_spec in 12736 4001,4002,7496,7497,8796,8798; do rc=0; out="$(lsof -nP -iTCP:"$port_spec" -sTCP:LISTEN 2>&1)" || rc=$?; test "$rc" -eq 1 -a -z "$out"; done
```
### Rollback (Mac)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$HOME/.local/state/noesis/mac_marimo_state.env"
if [[ "${MAC_MARIMO_WAS_ACTIVE:-0}" == "1" ]]; then
  cockpit_py="$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py"; test -f "$cockpit_py" -a -r "$cockpit_py"; if grep -qF 'RETIRED_MARIMO_COCKPIT' "$cockpit_py"; then echo "ABORT: Marimo cockpit is retired (use OpenBB :16900 / FINOS :11420)" >&2; exit 1; fi
  nohup uv --directory "$HOME/Documents/noesis" run --with marimo marimo run "$cockpit_py" --host 127.0.0.1 --port 12736 > "${TMPDIR:-/tmp}/marimo_12736.log" 2>&1 &
fi
```
## Step 2: Retire WSL User Marimo (`:12718`) & Transient OpenBB (`:16902`)
### Apply (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
m_act_rc=0; m_act_state="$(systemctl --user is-active tier0-marimo-workbench.service 2>&1)" || m_act_rc=$?
case "$m_act_rc:$m_act_state" in 0:active) m_active=1 ;; 3:inactive|3:failed|4:inactive|4:not-found) m_active=0 ;; *) echo "ABORT: user is-active failed ($m_act_rc/$m_act_state)" >&2; exit 1 ;; esac
m_en_rc=0; m_en_state="$(systemctl --user is-enabled tier0-marimo-workbench.service 2>&1)" || m_en_rc=$?
case "$m_en_rc:$m_en_state" in 0:enabled|0:enabled-runtime|1:linked|1:linked-runtime) m_enabled=1 ;; 1:disabled|0:static|4:not-found) m_enabled=0 ;; *) echo "ABORT: user is-enabled failed ($m_en_rc/$m_en_state)" >&2; exit 1 ;; esac
m_frag="$(systemctl --user show -p FragmentPath --value tier0-marimo-workbench.service)"; m_link_src=""; m_is_symlink=0; m_run_unit="/run/user/$(id -u)/systemd/user/tier0-marimo-workbench.service"; m_run_link=""
if [[ -L "$m_frag" ]]; then m_is_symlink=1; fi; if [[ -n "$m_frag" && -e "$m_frag" ]]; then m_link_src="$(readlink -f "$m_frag")"; fi
if [[ -L "$m_run_unit" ]]; then m_run_link="$(readlink -f "$m_run_unit")"; test -r "$m_run_link"; fi
if [[ ( "$m_en_state" == linked* || "$m_is_symlink" == "1" ) && ! -r "$m_link_src" ]]; then echo "ABORT: unreadable linked Marimo fragment ($m_frag)" >&2; exit 1; fi
: > "$BACKUP_DIR/marimo_wants.jsonl"; for wdir in "$HOME/.config/systemd/user" "/run/user/$(id -u)/systemd/user"; do for wl in "$wdir"/*.wants/tier0-marimo-workbench.service "$wdir"/*.requires/tier0-marimo-workbench.service; do if [[ -L "$wl" ]]; then python3 -I -c 'import json,os,sys; print(json.dumps({"link":sys.argv[1],"target":os.readlink(sys.argv[1])}))' "$wl" >> "$BACKUP_DIR/marimo_wants.jsonl"; fi; done; done
if [[ "$m_active" == "1" ]]; then systemctl --user stop tier0-marimo-workbench.service; fi
case "$m_en_state" in enabled|linked) systemctl --user disable tier0-marimo-workbench.service ;; enabled-runtime|linked-runtime) systemctl --user disable --runtime tier0-marimo-workbench.service ;; esac
m_en2_rc=0; m_en2="$(systemctl --user is-enabled tier0-marimo-workbench.service 2>&1)" || m_en2_rc=$?; case "$m_en2_rc:$m_en2" in 0:enabled|1:linked) systemctl --user disable tier0-marimo-workbench.service ;; 0:enabled-runtime|1:linked-runtime) systemctl --user disable --runtime tier0-marimo-workbench.service ;; 1:disabled|0:static|4:not-found) : ;; *) echo "ABORT: post-disable user is-enabled failed ($m_en2_rc/$m_en2)" >&2; exit 1 ;; esac; if compgen -G "/run/user/$(id -u)/systemd/user/*.wants/tier0-marimo-workbench.service" > /dev/null || compgen -G "/run/user/$(id -u)/systemd/user/*.requires/tier0-marimo-workbench.service" > /dev/null || [[ -L "$m_run_unit" ]]; then systemctl --user disable --runtime tier0-marimo-workbench.service; fi; printf 'MARIMO_WAS_ACTIVE=%q\nMARIMO_WAS_ENABLED=%q\nMARIMO_ENABLE_MODE=%q\nMARIMO_ENABLE_MODE2=%q\nMARIMO_FRAG_BEFORE=%q\nMARIMO_IS_SYMLINK=%q\nMARIMO_LINK_SRC=%q\nMARIMO_RUN_LINK=%q\n' "$m_active" "$m_enabled" "$m_en_state" "$m_en2" "$m_frag" "$m_is_symlink" "$m_link_src" "$m_run_link" > "$BACKUP_DIR/marimo_state.env"
: > "$BACKUP_DIR/transient_16902.jsonl"
port_16902_ss="$(sudo ss -H -ltnp 'sport = :16902' 2>&1)"
transient_list="$(systemctl list-units --type=service --state=running --no-legend --plain 'run-*')"
while IFS= read -r unit; do
  [[ -n "$unit" ]] || continue
  unit_exec="$(systemctl show -p ExecStart --value "$unit")"; unit_pid="$(systemctl show -p MainPID --value "$unit")"
  if grep -qE '(^|[[:space:]'"'"'"=/])tier0_sota\.openbb_backend(\.main)?(:app)?([[:space:]'"'"'";]|$)' <<<"$unit_exec" && grep -qE -- '(--port(=|[[:space:]]+)16902\b|:16902\b)' <<<"$unit_exec" && [[ "$unit_pid" =~ ^[0-9]+$ ]] && test "$unit_pid" -gt 0 && grep -qE "pid=${unit_pid}([^0-9]|$)" <<<"$port_16902_ss"; then
    if grep -qE -- '(--port(=|[[:space:]]+)16900\b|:16900\b)' <<<"$unit_exec"; then exit 1; fi
    t_trans="$(systemctl show -p Transient --value "$unit")"; if [[ "$t_trans" != "yes" ]]; then echo "ABORT: non-transient unit $unit holds :16902 (Transient=$t_trans)" >&2; exit 1; fi
    t_user="$(systemctl show -p User --value "$unit")"; t_wd="$(systemctl show -p WorkingDirectory --value "$unit")"
    python3 -I -c 'import json,os,sys; pid=int(sys.argv[2]); raw=open(os.path.join("/proc",str(pid),"cmdline"),"rb").read(); raw=raw[:-1] if raw.endswith(b"\x00") else raw; argv=[x.decode("utf-8") for x in raw.split(b"\x00")]; assert argv and argv[0]; print(json.dumps({"unit":sys.argv[1],"user":sys.argv[3],"wd":sys.argv[4],"argv":argv}))' "$unit" "$unit_pid" "$t_user" "$t_wd" >> "$BACKUP_DIR/transient_16902.jsonl"
    sudo systemctl stop "$unit"
  fi
done < <(awk '{print $1}' <<<"$transient_list")
remaining_sockets="$(ss -H -ltn '( sport = :12718 or sport = :16902 )' 2>&1)"; test -z "$remaining_sockets"
```
### Rollback (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/marimo_state.env"
[[ "${MARIMO_WAS_ENABLED:-}" =~ ^[01]$ && "${MARIMO_WAS_ACTIVE:-}" =~ ^[01]$ ]]
case "${MARIMO_ENABLE_MODE:-}" in enabled|enabled-runtime|linked|linked-runtime|disabled|static|not-found) : ;; *) echo "ABORT: invalid MARIMO_ENABLE_MODE=${MARIMO_ENABLE_MODE:-}" >&2; exit 1 ;; esac
for wdir in "$HOME/.config/systemd/user" "/run/user/$(id -u)/systemd/user"; do for wl in "$wdir"/*.wants/tier0-marimo-workbench.service "$wdir"/*.requires/tier0-marimo-workbench.service; do if [[ -L "$wl" ]]; then rm -f "$wl"; fi; done; done
if [[ -n "${MARIMO_RUN_LINK:-}" && ! -e "/run/user/$(id -u)/systemd/user/tier0-marimo-workbench.service" ]]; then test -r "$MARIMO_RUN_LINK"; systemctl --user link --runtime "$MARIMO_RUN_LINK"; fi; if [[ "${MARIMO_IS_SYMLINK:-0}" == "1" && ! -e "${MARIMO_FRAG_BEFORE:-}" ]]; then test -r "${MARIMO_LINK_SRC:-}"; if [[ "${MARIMO_FRAG_BEFORE:-}" == /run/* ]]; then systemctl --user link --runtime "$MARIMO_LINK_SRC"; else systemctl --user link "$MARIMO_LINK_SRC"; fi; fi
if [[ -s "$BACKUP_DIR/marimo_wants.jsonl" ]]; then while IFS= read -r wj; do [[ -n "$wj" ]] || continue; mapfile -d '' -t wm < <(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); sys.stdout.buffer.write(d["link"].encode()+b"\0"+d["target"].encode()+b"\0")' "$wj"); mkdir -p "$(dirname "${wm[0]}")"; ln -snf "${wm[1]}" "${wm[0]}"; done < "$BACKUP_DIR/marimo_wants.jsonl"; fi
systemctl --user daemon-reload; m_post_rc=0; m_post_en="$(systemctl --user is-enabled tier0-marimo-workbench.service 2>&1)" || m_post_rc=$?; case "$m_post_rc:$m_post_en" in 0:enabled|0:enabled-runtime|1:disabled|0:static|4:not-found|1:linked|1:linked-runtime) : ;; *) echo "ABORT: post-reload user is-enabled failed ($m_post_rc/$m_post_en)" >&2; exit 1 ;; esac
if [[ "$m_post_en" != "${MARIMO_ENABLE_MODE:-}" ]]; then case "${MARIMO_ENABLE_MODE:-}" in enabled) systemctl --user enable tier0-marimo-workbench.service ;; enabled-runtime) systemctl --user enable --runtime tier0-marimo-workbench.service ;; linked) if [[ ! -e "${MARIMO_FRAG_BEFORE:-}" ]]; then test -r "${MARIMO_LINK_SRC:-}"; systemctl --user link "$MARIMO_LINK_SRC"; fi ;; linked-runtime) if [[ ! -e "${MARIMO_FRAG_BEFORE:-}" ]]; then test -r "${MARIMO_LINK_SRC:-}"; systemctl --user link --runtime "$MARIMO_LINK_SRC"; fi ;; disabled|static|not-found) : ;; esac; fi; case "${MARIMO_ENABLE_MODE2:-}" in enabled-runtime) systemctl --user enable --runtime tier0-marimo-workbench.service ;; linked-runtime) if [[ -n "${MARIMO_RUN_LINK:-}" && ! -e "/run/user/$(id -u)/systemd/user/tier0-marimo-workbench.service" ]]; then test -r "$MARIMO_RUN_LINK"; systemctl --user link --runtime "$MARIMO_RUN_LINK"; fi ;; *) : ;; esac
if [[ "$MARIMO_WAS_ACTIVE" == "1" ]]; then systemctl --user start tier0-marimo-workbench.service; fi
if [[ -s "$BACKUP_DIR/transient_16902.jsonl" ]]; then
  while IFS= read -r jline; do
    [[ -n "$jline" ]] || continue
    mapfile -d '' -t t_meta < <(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); sys.stdout.buffer.write(b"\0".join([d["unit"].encode(),d["user"].encode(),d["wd"].encode(),*[a.encode() for a in d["argv"]]])+b"\0")' "$jline")
    sr_args=(--unit="${t_meta[0]%.service}" --working-directory="${t_meta[2]:-$HOME/noesis}"); if [[ -n "${t_meta[1]}" ]]; then sr_args+=(--uid="${t_meta[1]}"); fi
    sudo systemd-run "${sr_args[@]}" -- "${t_meta[@]:3}"
  done < "$BACKUP_DIR/transient_16902.jsonl"
fi
```
## Step 3: Fast-Forward WSL `$HOME/noesis` to Verified `origin/main`
### Apply (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
test "$(git -C "$HOME/noesis" symbolic-ref --quiet --short HEAD)" = "main"; git_dirty="$(git -C "$HOME/noesis" status --porcelain)"; test -z "$git_dirty"
PRE_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"; git -C "$HOME/noesis" fetch origin main; TARGET_SHA="$(git -C "$HOME/noesis" rev-parse origin/main)"
git -C "$HOME/noesis" merge-base --is-ancestor "$PRE_SHA" "$TARGET_SHA"; git -C "$HOME/noesis" verify-commit "$TARGET_SHA"
target_risk_sha="$(git -C "$HOME/noesis" show "${TARGET_SHA}:src/tier0_sota/risk.py" | sha256sum)"; test "${target_risk_sha%% *}" = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
dep_diff="$(git -C "$HOME/noesis" diff --name-only "$PRE_SHA" "$TARGET_SHA" -- pyproject.toml uv.lock)"
if [[ -n "$dep_diff" ]]; then echo "ABORT: pyproject.toml/uv.lock changed ($dep_diff) — refusing to mutate active .venv while live supervisor runs" >&2; exit 1; fi
git -C "$HOME/noesis" merge --ff-only "$TARGET_SHA"; test "$(git -C "$HOME/noesis" rev-parse HEAD)" = "$TARGET_SHA"
printf 'PRE_SHA=%q\nTARGET_SHA=%q\n' "$PRE_SHA" "$TARGET_SHA" > "$BACKUP_DIR/step3_state.env"; printf '%s  %s\n' "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" "$HOME/noesis/src/tier0_sota/risk.py" | sha256sum -c -
```
### Rollback (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/step3_state.env"
test "$(git -C "$HOME/noesis" symbolic-ref --quiet --short HEAD)" = "main"; cur_dirty="$(git -C "$HOME/noesis" status --porcelain)"; test -z "$cur_dirty"; test "$(git -C "$HOME/noesis" rev-parse HEAD)" = "$TARGET_SHA"
dep_diff="$(git -C "$HOME/noesis" diff --name-only "$PRE_SHA" "$TARGET_SHA" -- pyproject.toml uv.lock)"
if [[ -n "$dep_diff" ]]; then echo "ABORT: rollback crosses pyproject.toml/uv.lock ($dep_diff) — requires offline supervisor maintenance window" >&2; exit 1; fi
git -C "$HOME/noesis" reset --hard "$PRE_SHA"
```
## Step 4: Converge OpenBB Backend (`127.0.0.1:16900`) on Repo-Tracked Unit
### Apply (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
mkdir -p "$BACKUP_DIR/openbb-systemd"
load_state="$(systemctl show -p LoadState --value tier0-openbb-backend.service)"; frag_before="$(systemctl show -p FragmentPath --value tier0-openbb-backend.service)"; active_before="$(systemctl show -p ActiveState --value tier0-openbb-backend.service)"
en_rc=0; en_before="$(systemctl is-enabled tier0-openbb-backend.service 2>&1)" || en_rc=$?
case "$en_rc:$en_before" in 0:enabled|0:enabled-runtime|1:disabled|0:static|0:indirect|0:generated|4:not-found) : ;; 0:alias|1:masked|1:masked-runtime|1:linked|1:linked-runtime) echo "ABORT: unsupported prior unit state ($load_state / $en_before)" >&2; exit 1 ;; *) echo "ABORT: invalid is-enabled ($en_rc:$en_before)" >&2; exit 1 ;; esac
case "$load_state:$en_before" in loaded:enabled|loaded:enabled-runtime|loaded:disabled|loaded:static|loaded:indirect|loaded:generated|not-found:not-found) : ;; *) echo "ABORT: incompatible unit LoadState ($load_state:$en_before)" >&2; exit 1 ;; esac
case "$active_before" in active|inactive|failed|activating|deactivating) : ;; *) echo "ABORT: unsupported prior active_before ($active_before)" >&2; exit 1 ;; esac
for p in /etc/systemd/system/tier0-openbb-backend.service /etc/systemd/system/tier0-openbb-backend.service.d; do if [[ -L "$p" || -e "$p" ]]; then sudo cp -a "$p" "$BACKUP_DIR/openbb-systemd/"; fi; done
: > "$BACKUP_DIR/openbb_wants.jsonl"; for wdir in /etc/systemd/system /run/systemd/system; do for wl in "$wdir"/*.wants/tier0-openbb-backend.service "$wdir"/*.requires/tier0-openbb-backend.service; do if [[ -L "$wl" ]]; then python3 -I -c 'import json,os,sys; print(json.dumps({"link":sys.argv[1],"target":os.readlink(sys.argv[1])}))' "$wl" >> "$BACKUP_DIR/openbb_wants.jsonl"; fi; done; done
if [[ "$frag_before" == "/etc/systemd/system/tier0-openbb-backend.service" ]]; then test -r "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service"; fi
printf 'OPENBB_LOAD_STATE=%q\nOPENBB_FRAG_BEFORE=%q\nOPENBB_ACTIVE_BEFORE=%q\nOPENBB_ENABLED_BEFORE=%q\n' "$load_state" "$frag_before" "$active_before" "$en_before" > "$BACKUP_DIR/openbb_state.env"
sup_exec="$(systemctl show -p ExecStart --value tier0-live-supervisor.service)"
live_data_root="$(sed -nE 's/.*TIER0_DATA_ROOT=([^[:space:];"]+).*/\1/p' <<<"$sup_exec")"; test -n "$live_data_root" -a -d "$live_data_root"
sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
sudo install -m 0644 "$HOME/noesis/ops/systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
sudo install -d -m 0755 /etc/systemd/system/tier0-openbb-backend.service.d
printf '[Service]\nUser=%s\nGroup=%s\nEnvironment=TIER0_LIVE_MANIFEST_DIR=%s/live/manifests\n' "$(id -un)" "$(id -gn)" "$live_data_root" | sudo tee /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf > /dev/null; sudo chmod 0644 /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf; sudo systemd-analyze verify --man=no /etc/systemd/system/tier0-openbb-backend.service
sudo systemctl daemon-reload; sudo systemctl enable --now tier0-openbb-backend.service; sudo systemctl restart tier0-openbb-backend.service
post_load="$(systemctl show -p LoadState --value tier0-openbb-backend.service)"; post_frag="$(systemctl show -p FragmentPath --value tier0-openbb-backend.service)"; post_en="$(systemctl is-enabled tier0-openbb-backend.service)"; test "$post_load" = "loaded" -a "$post_frag" = "/etc/systemd/system/tier0-openbb-backend.service" -a "$post_en" = "enabled"
obb_ready=0; obb_pid=""; ss_16900=""; obb_deadline=$((SECONDS + 30))
while (( SECONDS < obb_deadline )); do
  if systemctl is-active --quiet tier0-openbb-backend.service; then
    obb_pid="$(systemctl show -p MainPID --value tier0-openbb-backend.service)"; ss_16900="$(sudo ss -H -ltnp 'src 127.0.0.1 and sport = :16900' 2>&1)"
    if [[ "$obb_pid" =~ ^[0-9]+$ && "$obb_pid" -gt 0 ]] && grep -qE "pid=${obb_pid}([^0-9]|$)" <<<"$ss_16900"; then test "$SECONDS" -le "$obb_deadline"; obb_ready=1; break; fi
  elif systemctl is-failed --quiet tier0-openbb-backend.service; then echo "ABORT: tier0-openbb-backend.service failed" >&2; exit 1; fi
  sleep 1
done
test "$SECONDS" -le "$obb_deadline" -a "$obb_ready" -eq 1; curl -fsS --noproxy '*' --retry 10 --retry-delay 1 --retry-connrefused --max-time 5 "http://127.0.0.1:16900/widgets.json" | jq -se 'length == 1 and (.[0] | type == "object" and (keys | length) >= 32)' > /dev/null; test "$SECONDS" -le "$obb_deadline"
if [[ -d "$HOME/sota-data/openbb-tier0-backend" ]]; then mv "$HOME/sota-data/openbb-tier0-backend" "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"; fi
```
### Rollback (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
# shellcheck source=/dev/null
source "$BACKUP_DIR/openbb_state.env"
case "${OPENBB_LOAD_STATE:-}:${OPENBB_ENABLED_BEFORE:-}" in loaded:enabled|loaded:enabled-runtime|loaded:disabled|loaded:static|loaded:indirect|loaded:generated|not-found:not-found) : ;; *) echo "ABORT: invalid saved OpenBB state (${OPENBB_LOAD_STATE:-}/${OPENBB_ENABLED_BEFORE:-})" >&2; exit 1 ;; esac
case "${OPENBB_ACTIVE_BEFORE:-}" in active|inactive|failed|activating|deactivating) : ;; *) echo "ABORT: invalid OPENBB_ACTIVE_BEFORE=${OPENBB_ACTIVE_BEFORE:-}" >&2; exit 1 ;; esac
if [[ "${OPENBB_FRAG_BEFORE:-}" == "/etc/systemd/system/tier0-openbb-backend.service" ]]; then test -r "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service"; fi
if [[ -d "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}" && ! -e "$HOME/sota-data/openbb-tier0-backend" ]]; then mv "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}" "$HOME/sota-data/openbb-tier0-backend"; fi
for wdir in /etc/systemd/system /run/systemd/system; do for wl in "$wdir"/*.wants/tier0-openbb-backend.service "$wdir"/*.requires/tier0-openbb-backend.service; do if [[ -L "$wl" ]]; then sudo rm -f "$wl"; fi; done; done
sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
if [[ -d "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" ]]; then sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" /etc/systemd/system/; fi
if [[ "${OPENBB_FRAG_BEFORE:-}" == "/etc/systemd/system/tier0-openbb-backend.service" ]]; then
  sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
else
  en_chk_rc=0; en_chk="$(systemctl is-enabled tier0-openbb-backend.service 2>&1)" || en_chk_rc=$?; case "$en_chk_rc:$en_chk" in 0:enabled|0:enabled-runtime) sudo systemctl disable tier0-openbb-backend.service ;; 1:disabled|0:static|0:indirect|0:generated|4:not-found|1:masked|1:masked-runtime) : ;; *) echo "ABORT: pre-remove is-enabled failed ($en_chk_rc:$en_chk)" >&2; exit 1 ;; esac
  act_chk_rc=0; act_chk="$(systemctl is-active tier0-openbb-backend.service 2>&1)" || act_chk_rc=$?; case "$act_chk_rc:$act_chk" in 0:active|0:activating|3:activating) sudo systemctl stop tier0-openbb-backend.service ;; 3:inactive|3:failed|4:inactive|4:not-found) : ;; *) echo "ABORT: pre-remove is-active failed ($act_chk_rc:$act_chk)" >&2; exit 1 ;; esac
  sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
fi
if [[ -s "$BACKUP_DIR/openbb_wants.jsonl" ]]; then while IFS= read -r wj; do [[ -n "$wj" ]] || continue; mapfile -d '' -t wm < <(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); sys.stdout.buffer.write(d["link"].encode()+b"\0"+d["target"].encode()+b"\0")' "$wj"); sudo mkdir -p "$(dirname "${wm[0]}")"; sudo ln -snf "${wm[1]}" "${wm[0]}"; done < "$BACKUP_DIR/openbb_wants.jsonl"; fi
sudo systemctl daemon-reload
post_en_rc=0; post_en="$(systemctl is-enabled tier0-openbb-backend.service 2>&1)" || post_en_rc=$?
case "$post_en_rc:$post_en" in 0:enabled|0:enabled-runtime|1:disabled|0:static|0:indirect|0:generated|4:not-found|1:masked|1:masked-runtime) : ;; *) echo "ABORT: post-reload is-enabled failed ($post_en_rc:$post_en)" >&2; exit 1 ;; esac
if [[ "$OPENBB_ENABLED_BEFORE" != "enabled" && "$post_en" == "enabled" ]]; then sudo systemctl disable tier0-openbb-backend.service; fi
if [[ "$post_en" != "$OPENBB_ENABLED_BEFORE" ]]; then case "$OPENBB_ENABLED_BEFORE" in enabled) sudo systemctl enable tier0-openbb-backend.service ;; enabled-runtime) sudo systemctl enable --runtime tier0-openbb-backend.service ;; disabled) sudo systemctl disable tier0-openbb-backend.service ;; masked) sudo systemctl mask tier0-openbb-backend.service ;; masked-runtime) sudo systemctl mask --runtime tier0-openbb-backend.service ;; static|indirect|generated|not-found) : ;; esac; fi
fin_load="$(systemctl show -p LoadState --value tier0-openbb-backend.service)"; fin_frag="$(systemctl show -p FragmentPath --value tier0-openbb-backend.service)"
fin_en_rc=0; fin_en="$(systemctl is-enabled tier0-openbb-backend.service 2>&1)" || fin_en_rc=$?
case "$fin_en_rc:$fin_en" in 0:enabled|0:enabled-runtime|1:disabled|0:static|0:indirect|0:generated|4:not-found|1:masked|1:masked-runtime) : ;; *) echo "ABORT: final is-enabled failed ($fin_en_rc:$fin_en)" >&2; exit 1 ;; esac
test "$fin_load" = "$OPENBB_LOAD_STATE" -a "$fin_frag" = "$OPENBB_FRAG_BEFORE" -a "$fin_en" = "$OPENBB_ENABLED_BEFORE"
if [[ "$OPENBB_ACTIVE_BEFORE" == "active" || "$OPENBB_ACTIVE_BEFORE" == "activating" ]]; then sudo systemctl restart tier0-openbb-backend.service; else cur_act_rc=0; cur_act="$(systemctl is-active tier0-openbb-backend.service 2>&1)" || cur_act_rc=$?; case "$cur_act_rc:$cur_act" in 0:active|0:activating|3:activating) sudo systemctl stop tier0-openbb-backend.service ;; 3:inactive|3:failed|4:inactive|4:not-found) : ;; *) echo "ABORT: final is-active failed ($cur_act_rc:$cur_act)" >&2; exit 1 ;; esac; fi
```
## Step 5: Recreate Telemetry/Grafana, Run Guard `17/17`, & Verify Custody Manifests
### Apply (WSL)
```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/step3_state.env"
head_sha="$(git -C "$HOME/noesis" rev-parse HEAD)"; wt_dirty="$(git -C "$HOME/noesis" status --porcelain --untracked-files=no)"; test -n "${TARGET_SHA:-}" -a "$head_sha" = "$TARGET_SHA" -a -z "$wt_dirty"
exp_checkout="$TARGET_SHA"; exp_guard_sha="$(git -C "$HOME/noesis" show "${TARGET_SHA}:scripts/preflight_resume.sh" | sha256sum)"; exp_guard_sha="${exp_guard_sha%% *}"; work_guard_sha="$(sha256sum "$HOME/noesis/scripts/preflight_resume.sh")"; test "${work_guard_sha%% *}" = "$exp_guard_sha"
compose_file="$HOME/noesis/docker/compose.sota.yml"
grep -qE 'otel/opentelemetry-collector-contrib:0\.167\.0@sha256:[0-9a-f]{64}' "$compose_file"
"$HOME/noesis/.venv/bin/python" -P -B -c 'import yaml,sys; c=yaml.safe_load(open(sys.argv[1])); p=c["service"]["pipelines"]["logs/filelog"]; r=p.get("receivers") if isinstance(p,dict) else None; e=p.get("exporters") if isinstance(p,dict) else None; sys.exit(0 if isinstance(r,list) and "filelog" in r and isinstance(e,list) and "otlp_http/loki" in e else 1)' "$HOME/noesis/docker/otel-collector-config.yaml"
docker compose --env-file /dev/null -p docker -f "$compose_file" up -d --no-deps --force-recreate --wait telemetry-exporter grafana
docker inspect docker-telemetry-exporter-1 | jq -e 'type == "array" and length == 1 and .[0].State.Status == "running"' > /dev/null; docker inspect docker-grafana-1 | jq -e 'type == "array" and length == 1 and .[0].State.Status == "running" and .[0].State.Health.Status == "healthy"' > /dev/null
for ep in "http://127.0.0.1:13133/" "http://127.0.0.1:9464/metrics" "http://127.0.0.1:13001/"; do curl -fsS --noproxy '*' --retry 10 --retry-delay 1 --retry-connrefused --max-time 5 "$ep" > /dev/null; done
bash "$HOME/noesis/scripts/preflight_resume.sh"
post_head="$(git -C "$HOME/noesis" rev-parse HEAD)"; post_dirty="$(git -C "$HOME/noesis" status --porcelain --untracked-files=no)"; test "$post_head" = "$TARGET_SHA" -a -z "$post_dirty"
data_root="${TIER0_DATA_ROOT:-$HOME/sota-data}"; test ! -L "$HOME/sota-data" -a "$data_root" = "$HOME/sota-data" -a "${TIER0_PAPER_MANIFESTS_DIR:-$data_root/manifests}" = "$data_root/manifests"
sup_exec="$(systemctl show -p ExecStart --value tier0-live-supervisor.service)"; live_data_root="$(sed -nE 's/.*TIER0_DATA_ROOT=([^[:space:];"]+).*/\1/p' <<<"$sup_exec")"; test -n "$live_data_root" -a -d "$live_data_root"
live_dir_real="$(readlink -f "$live_data_root/live/manifests")"; test -d "$live_dir_real"; grep -qxF "Environment=TIER0_LIVE_MANIFEST_DIR=$live_data_root/live/manifests" /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf
if [[ "$live_data_root" != "$data_root" ]]; then test "$(readlink -f "$data_root/live/manifests")" = "$live_dir_real"; fi
check_manifest() {
  local f="$1" expr="$2" ts_expr="${3:-[[.generated_at_utc, 300]]}" mode="${4:-0}" sha_file="${5:-}" extra="${6:-}" raw_b64 ts_arr exp_sha got_sha
  test -f "$f"; test -s "$f"; raw_b64="$(base64 < "$f")"; got_sha="$(base64 -d <<<"$raw_b64" | sha256sum)"; CHECK_LAST_SHA="${got_sha%% *}"
  if [[ -n "$sha_file" ]]; then test "$(wc -l < "$sha_file")" -eq 1; exp_sha="$(awk 'NF>=2 && $2=="paper_farm_live_performance_manifest.json"{print $1}' "$sha_file")"; test -n "$exp_sha" -a "$CHECK_LAST_SHA" = "$exp_sha"; fi
  base64 -d <<<"$raw_b64" | jq -se "length == 1 and (.[0] | ($expr))" > /dev/null
  ts_arr="$(base64 -d <<<"$raw_b64" | jq -sce ".[0] | ($ts_expr)")"
  base64 -d <<<"$raw_b64" | python3 -I -c 'from decimal import Decimal; import base64, json, math, re, sys; from datetime import datetime, timezone; now=datetime.now(timezone.utc); uo=lambda ps: (d:=dict(ps), assert_len:=(len(d)==len(ps) or (_ for _ in ()).throw(ValueError("DUP"))), d)[2]; doc=json.loads(sys.stdin.buffer.read().decode("utf-8"), object_pairs_hook=uo); pairs=json.loads(sys.argv[1]); mode=sys.argv[2]; extra=sys.argv[3]; assert isinstance(doc, dict) and isinstance(pairs, list) and pairs and all(isinstance(s, str) and s==s.strip() and (dt:=datetime.fromisoformat(s)).tzinfo is not None and 0 <= (now-dt).total_seconds() < float(m) for s, m in pairs); sh=lambda v: (type(v) is int and 0<=v<=10**12); qdec=lambda s: (Decimal(s) if isinstance(s,str) and s==s.strip() and "_" not in s and not s.startswith(("+","-")) and Decimal(s).is_finite() and Decimal(s)>=0 and Decimal(s)==Decimal(s).quantize(Decimal("1e-12")) else None); gage=lambda r,k,lim: ((not (r["synthetically_supervised_shares"]>0 or r.get(k) is not None)) or (type(r.get(k)) in (int,float) and math.isfinite(r[k]) and 0<=r[k]<=lim)); alp_accts={"ALPACA_PA1","ALPACA_PA2","ALPACA_PA3"}; gexp=(extra.split(",") if mode=="guard" else []); assert mode!="guard" or (len(gexp)==2 and (att:=doc["guard_run"]["attempts"][-1]).get("guard_checkout_sha")==gexp[0] and att.get("guard_script_sha256")==gexp[1]); pl=(doc.get("per_lane") if mode=="perf" else {}); atp=(doc.get("active_trailed_positions") if mode=="perf" else []); pg=(doc.get("publication_generation_id") if mode=="perf" else ""); assert mode!="perf" or (isinstance(doc.get("summary"),dict) and sh(doc["summary"].get("reconcile_faults_total")) and doc["summary"]["reconcile_faults_total"]==0 and datetime.fromisoformat(doc["generated_at_utc"])==datetime.fromisoformat(extra) and isinstance(pg,str) and bool(pg.strip()) and isinstance((ib_id:=doc["summary"].get("ibkr_account_id")),str) and re.fullmatch(r"DU[0-9]{4,}",ib_id,re.ASCII) and isinstance(pl,dict) and all(isinstance(pl.get(a),dict) and isinstance(pl[a].get("open_positions"),list) and all(isinstance(s,str) and s.strip() for s in pl[a]["open_positions"]) and sh(pl[a].get("open_positions_count")) and pl[a]["open_positions_count"]==len(pl[a]["open_positions"]) for a in ("ALPACA_PA1","ALPACA_PA2","ALPACA_PA3","IBKR_DU_4002")) and all(pl[a].get("publication_generation_id")==pg and isinstance(pl[a].get("inventory_checked_at_utc"),str) and (ic:=datetime.fromisoformat(pl[a]["inventory_checked_at_utc"])).tzinfo is not None and ic<=datetime.fromisoformat(doc["generated_at_utc"]) and isinstance((lm:=pl[a].get("anchored_ledger_net_qty_by_symbol")),dict) and all(isinstance(k,str) and (sym:=k.strip().upper()) and ".." not in sym and re.fullmatch(r"[A-Z0-9._-]{1,12}",sym,re.ASCII) and type(v) in (int,float) and math.isfinite(v) and v!=0 and (dv:=Decimal(str(v)))==int(dv) and abs(dv)<=10**12 for k,v in lm.items()) and sorted(k.strip().upper() for k in lm)==sorted(s.strip().upper() for s in pl[a]["open_positions"]) for a in alp_accts) and isinstance(atp,list) and all(isinstance(r,dict) and r.get("account") in alp_accts and isinstance(r.get("symbol"),str) and (sym:=r["symbol"].strip().upper()) and ".." not in sym and re.fullmatch(r"[A-Z0-9._-]{1,12}",sym,re.ASCII) and isinstance(r.get("side"),str) and r["side"].strip().upper() in ("LONG","SHORT") and type(r.get("qty")) in (int,float,str) and (qd:=qdec(str(r["qty"]))) is not None and 0<qd<=10**12 and qd==int(qd) for r in atp) and len({(r["account"],r["symbol"].strip().upper()) for r in atp})==len(atp) and all({k.strip().upper():Decimal(str(v)) for k,v in pl[a]["anchored_ledger_net_qty_by_symbol"].items()}=={r["symbol"].strip().upper():(qdec(str(r["qty"])) if r["side"].strip().upper()=="LONG" else -qdec(str(r["qty"]))) for r in atp if r["account"]==a} for a in alp_accts) and (ibm:=pl["IBKR_DU_4002"]).get("account_id")==ib_id and sh(ibm.get("native_covered_shares")) and sh(ibm.get("enforceable_managed_covered_shares")) and sh(ibm.get("unprotected_shares_count")) and ibm["unprotected_shares_count"]==0 and ((ibm["open_positions_count"]==0 and ibm["native_covered_shares"]+ibm["enforceable_managed_covered_shares"]==0) or (ibm["open_positions_count"]>0 and ibm["native_covered_shares"]+ibm["enforceable_managed_covered_shares"]>=ibm["open_positions_count"]))); p1=(extra.split(",") if mode=="pa1" else []); assert mode!="pa1" or (len(p1)==3 and isinstance(doc.get("publication_generation_id"),str) and doc["publication_generation_id"]==p1[0] and bool(p1[0].strip()) and isinstance(doc.get("inventory_checked_at_utc"),str) and (ic1:=datetime.fromisoformat(doc["inventory_checked_at_utc"])).tzinfo is not None and ic1==datetime.fromisoformat(p1[1]) and ic1<=datetime.fromisoformat(doc["generated_at_utc"])); pe=(json.loads(base64.b64decode(extra)) if mode=="paper_exec" else {}); aps=(doc.get("active_positions") if mode=="paper_exec" else []); assert mode!="paper_exec" or (isinstance(aps,list) and sh(doc.get("active_positions_count")) and doc["active_positions_count"]==len(aps) and all(isinstance(r,dict) and r.get("account") in alp_accts and isinstance(r.get("symbol"),str) and (sym:=r["symbol"].strip().upper()) and ".." not in sym and re.fullmatch(r"[A-Z0-9._-]{1,12}",sym,re.ASCII) and isinstance(r.get("side"),str) and r["side"].strip().upper() in ("LONG","SHORT") and type(r.get("qty")) in (int,float,str) and (qd:=qdec(str(r["qty"]))) is not None and 0<qd<=10**12 and qd==int(qd) for r in aps) and len({(r["account"],r["symbol"].strip().upper()) for r in aps})==len(aps) and all(sorted(r["symbol"].strip().upper() for r in aps if r["account"]==a)==sorted(s.strip().upper() for s in pe["pos"][a]) for a in alp_accts) and {(r["account"],r["symbol"].strip().upper()):(qdec(str(r["qty"])) if r["side"].strip().upper()=="LONG" else -qdec(str(r["qty"]))) for r in aps}=={(a,k.strip().upper()):Decimal(str(v)) for a in alp_accts for k,v in pe["led"][a].items()}); lop=(doc.get("open_positions") if mode=="live_perf" else []); assert mode!="live_perf" or (sh(doc.get("unprotected_shares_count")) and doc["unprotected_shares_count"]==0 and isinstance((ls:=doc.get("live_summary")),dict) and sh(ls.get("unprotected_shares_count")) and ls["unprotected_shares_count"]==0 and isinstance(lop,list) and sh(ls.get("open_positions_count")) and ls["open_positions_count"]==len(lop) and ("open_positions_count" not in doc or (sh(doc.get("open_positions_count")) and doc["open_positions_count"]==len(lop))) and all(isinstance(p,dict) and str(p.get("account","ALPACA_LIVE1")).strip().upper()=="ALPACA_LIVE1" and isinstance(p.get("symbol"),str) and (sym:=p["symbol"].strip().upper()) and ".." not in sym and re.fullmatch(r"[A-Z0-9._-]{1,12}",sym,re.ASCII) and isinstance((sd:=p.get("side") or p.get("broker_side")),str) and sd.strip().upper() in ("LONG","SHORT") and type(p.get("qty")) in (int,float,str) and (qd:=qdec(str(p["qty"]))) is not None and 0<qd<=10**12 and ("unprotected_shares" not in p or (type(p.get("unprotected_shares")) in (int,float,str) and (uq:=qdec(str(p["unprotected_shares"]))) is not None and uq==0)) for p in lop) and len({p["symbol"].strip().upper() for p in lop})==len(lop)); sess=doc.get("session"); accts=({"ALPACA_LIVE1"} if mode=="frac0_live" else alp_accts); lp=(json.loads(base64.b64decode(extra)) if mode=="frac0_live" else []); pm,em=([json.loads(base64.b64decode(z)) for z in extra.split(":")] if mode=="frac0_paper" else ({},[])); assert not mode.startswith("frac0_") or (isinstance(sess,str) and sess in ("RTH","OVERNIGHT","PRE_MARKET","AFTER_HOURS") and isinstance((tbl:=doc.get("share_protection_table")),list) and all(isinstance(r,dict) and r.get("account") in accts and isinstance(r.get("symbol"),str) and (sym:=r["symbol"].strip().upper()) and ".." not in sym and re.fullmatch(r"[A-Z0-9._-]{1,12}",sym,re.ASCII) and isinstance(r.get("side"),str) and r["side"].strip().upper() in ("LONG","SHORT") and sh(r.get("whole_shares")) and r["whole_shares"]>0 and sh(r.get("natively_protected_shares")) and sh(r.get("synthetically_supervised_shares")) and sh(r.get("unprotected_shares_count")) and r["natively_protected_shares"]+r["synthetically_supervised_shares"]+r["unprotected_shares_count"]==r["whole_shares"] and ((sess=="RTH" and r["natively_protected_shares"]==r.get("resting_stop_shares")) or (sess!="RTH" and r["natively_protected_shares"]==0)) and (rfq:=qdec(r.get("fractional_unprotected_qty"))) is not None and rfq<1 and all(k not in r or qdec(str(r[k]))==Decimal(r["whole_shares"])+rfq for k in ("qty","position_qty")) and sh(r.get("resting_stop_shares")) and r["natively_protected_shares"]<=r["resting_stop_shares"]<=r["whole_shares"] and r.get("orders_readable") is True and r.get("protection_fault_code") in (None,"") and not r.get("protection_faults") and sh(r.get("protection_fault_count",0)) and r.get("protection_fault_count",0)==0 and gage(r,"guard_price_age_secs",(5 if r["synthetically_supervised_shares"]>0 else 60)) and gage(r,"guard_heartbeat_age_secs",(10 if r["synthetically_supervised_shares"]>0 else 60)) and ((str(r.get("mode") or "").strip().upper()=="NATIVE_BROKER_STOP" and r["natively_protected_shares"]==r["whole_shares"] and r["synthetically_supervised_shares"]==0 and sess=="RTH") or (str(r.get("mode") or "").strip().upper()=="NATIVE_PARTIAL" and 0<r["natively_protected_shares"]<r["whole_shares"] and r["synthetically_supervised_shares"]==r["whole_shares"]-r["natively_protected_shares"] and sess=="RTH") or (str(r.get("mode") or "").strip().upper()=="SYNTHETIC_TICK_SUPERVISED" and r["natively_protected_shares"]==0 and r["synthetically_supervised_shares"]==r["whole_shares"])) and r.get("unprotected_reason") in ("",None) for r in tbl) and len({(r["account"],r["symbol"].strip().upper()) for r in tbl})==len(tbl) and (mode!="frac0_live" or {r["symbol"].strip().upper():(r["side"].strip().upper(),Decimal(r["whole_shares"])+qdec(r["fractional_unprotected_qty"])) for r in tbl}=={x[0].strip().upper():(x[1].strip().upper(),qdec(x[2])) for x in lp}) and (mode!="frac0_paper" or (all(sorted(r["symbol"].strip().upper() for r in tbl if r["account"]==a)==sorted(s.strip().upper() for s in pm["pos"][a]) for a in accts) and {(r["account"],r["symbol"].strip().upper()):(r["side"].strip().upper(),Decimal(r["whole_shares"])+qdec(r["fractional_unprotected_qty"])) for r in tbl}=={(x[0],x[1].strip().upper()):(x[2].strip().upper(),qdec(x[3])) for x in em} and {(r["account"],r["symbol"].strip().upper()):(Decimal(r["whole_shares"]) if r["side"].strip().upper()=="LONG" else -Decimal(r["whole_shares"])) for r in tbl}=={(a,k.strip().upper()):Decimal(str(v)) for a in accts for k,v in pm["led"][a].items()})) and all((k not in doc and k!="unprotected_shares_count") or (sh(doc.get(k)) and doc[k]==sum(r[f] for r in tbl)) for k,f in (("unprotected_shares_count","unprotected_shares_count"),("position_shares_total","whole_shares"),("natively_protected_shares","natively_protected_shares"),("synthetically_supervised_shares","synthetically_supervised_shares"))) and doc["unprotected_shares_count"]==0 and qdec(doc.get("fractional_unprotected_qty"))==0 and sum(qdec(r.get("fractional_unprotected_qty")) for r in tbl)==0); exp_ib=(extra.split(",") if mode=="ibkr" else []); assert mode!="ibkr" or (len(exp_ib)==5 and sh(doc.get("unprotected_shares_count")) and doc["unprotected_shares_count"]==0==int(exp_ib[3]) and sh(doc.get("native_covered_shares")) and doc["native_covered_shares"]==int(exp_ib[1]) and sh(doc.get("enforceable_managed_covered_shares")) and doc["enforceable_managed_covered_shares"]==int(exp_ib[2]) and ((int(exp_ib[4])==0 and doc["native_covered_shares"]+doc["enforceable_managed_covered_shares"]==0) or (int(exp_ib[4])>0 and doc["native_covered_shares"]+doc["enforceable_managed_covered_shares"]>=int(exp_ib[4]))) and type(doc.get("worker_client_id")) is int and doc["worker_client_id"]>0 and doc["worker_client_id"]!=97 and isinstance(doc.get("account_id"),str) and re.fullmatch(r"DU[0-9]{4,}",doc["account_id"],re.ASCII) and doc["account_id"]==exp_ib[0])' "$ts_arr" "$mode" "$extra"
  if [[ "$mode" == "guard" ]]; then CHECK_LAST_PAPER_TS="$(base64 -d <<<"$raw_b64" | jq -r '.guard_run.attempts[-1].paper_generated_at_utc')"; test -n "$CHECK_LAST_PAPER_TS"; fi
  if [[ "$mode" == "perf" ]]; then CHECK_LAST_IBKR_META="$(base64 -d <<<"$raw_b64" | jq -r '.summary.ibkr_account_id + "," + (.per_lane.IBKR_DU_4002.native_covered_shares|tostring) + "," + (.per_lane.IBKR_DU_4002.enforceable_managed_covered_shares|tostring) + "," + (.per_lane.IBKR_DU_4002.unprotected_shares_count|tostring) + "," + (.per_lane.IBKR_DU_4002.open_positions_count|tostring)')"; CHECK_LAST_PA1_META="$(base64 -d <<<"$raw_b64" | jq -r '.publication_generation_id + "," + .per_lane.ALPACA_PA1.inventory_checked_at_utc + "," + .generated_at_utc')"; CHECK_LAST_PERF_B64="$(base64 -d <<<"$raw_b64" | jq -c '{pos:{ALPACA_PA1:.per_lane.ALPACA_PA1.open_positions,ALPACA_PA2:.per_lane.ALPACA_PA2.open_positions,ALPACA_PA3:.per_lane.ALPACA_PA3.open_positions,IBKR_DU_4002:.per_lane.IBKR_DU_4002.open_positions},led:{ALPACA_PA1:.per_lane.ALPACA_PA1.anchored_ledger_net_qty_by_symbol,ALPACA_PA2:.per_lane.ALPACA_PA2.anchored_ledger_net_qty_by_symbol,ALPACA_PA3:.per_lane.ALPACA_PA3.anchored_ledger_net_qty_by_symbol}}' | base64 -w0)"; test -n "$CHECK_LAST_IBKR_META" -a -n "$CHECK_LAST_PA1_META" -a -n "$CHECK_LAST_PERF_B64"; fi
  if [[ "$mode" == "paper_exec" ]]; then CHECK_LAST_EXEC_B64="$(base64 -d <<<"$raw_b64" | jq -c '[.active_positions[] | [.account, .symbol, .side, (.qty|tostring)]]' | base64 -w0)"; test -n "$CHECK_LAST_EXEC_B64"; fi
  if [[ "$mode" == "live_perf" ]]; then CHECK_LAST_LIVE_B64="$(base64 -d <<<"$raw_b64" | jq -c '[.open_positions[] | [.symbol, (.side // .broker_side), (.qty|tostring)]]' | base64 -w0)"; test -n "$CHECK_LAST_LIVE_B64"; fi
}
check_manifest "$data_root/manifests/workstation_preflight_resume_manifest.json" '.verdict == "PASS" and .passed == true and .gates_passed == 17 and .gates_total == 17 and .portals_healthy == 15 and .portals_total == 15 and .paper_only == true and .live_execution_enabled == false and .gates.paper_farm_preflight.ok == true and (.gates.paper_farm_preflight.detail | type == "string" and contains("reconcile_health=ok") and contains("paper_live_deployed=true")) and (.guard_run.attempts[-1] | .paper_ok == true and (.paper_generated_at_utc | type == "string" and length > 0))' '[[.generated_at_utc, 300]]' "guard" "" "${exp_checkout},${exp_guard_sha}"
guard_sha="$CHECK_LAST_SHA"; guard_paper_ts="$CHECK_LAST_PAPER_TS"
check_manifest "$data_root/manifests/paper_farm_live_performance_manifest.json" '.paper_only == true and .live_execution_enabled == false and .paper_live_deployed == true and (.paper_live_deployed_blockers | type == "array" and length == 0) and (.summary.reconcile_faults_total | type == "number" and . == 0) and .per_lane.ALPACA_PA1.inventory_parity_ok == true and .per_lane.ALPACA_PA1.reconcile_faults == 0 and .per_lane.ALPACA_PA1.reconcile_parked_fills_count == 0 and .per_lane.ALPACA_PA2.inventory_parity_ok == true and .per_lane.ALPACA_PA2.reconcile_faults == 0 and .per_lane.ALPACA_PA2.reconcile_parked_fills_count == 0 and .per_lane.ALPACA_PA3.inventory_parity_ok == true and .per_lane.ALPACA_PA3.reconcile_faults == 0 and .per_lane.ALPACA_PA3.reconcile_parked_fills_count == 0' '[[.generated_at_utc, 180]]' "perf" "$data_root/manifests/paper_farm_live_performance_manifest.json.sha256" "$guard_paper_ts"
ibkr_perf_meta="$CHECK_LAST_IBKR_META"; perf_cov_b64="$CHECK_LAST_PERF_B64"; pa1_meta="$CHECK_LAST_PA1_META"
if [[ -n "${BACKUP_DIR:-}" && -d "${BACKUP_DIR:-}" ]]; then printf '%s  paper_farm_live_performance_manifest.json  guard_sha=%s  paper_generated_at_utc=%s\n' "$CHECK_LAST_SHA" "$guard_sha" "$guard_paper_ts" > "$BACKUP_DIR/guard_perf_binding.sha256"; fi
check_manifest "$data_root/manifests/paper_farm_execution_status.json" '.paper_only == true and .live_execution_enabled == false and .status == "SUPERVISING"' '[[.generated_at_utc, 180]]' "paper_exec" "" "$perf_cov_b64"
exec_cov_b64="$CHECK_LAST_EXEC_B64"
check_manifest "$data_root/manifests/alpaca_pa1_live_automation_status.json" '.paper_only == true and .live_execution_enabled == false and .inventory_parity_ok == true and .reconcile_faults == 0 and .reconcile_parked_fills_count == 0 and .reconcile_status == "OK" and .reconcile_caught_up == true and .reconcile_cycle_backlog_remaining == false' '[[.generated_at_utc, 180]]' "pa1" "" "$pa1_meta"
check_manifest "$data_root/manifests/live_lane_performance_manifest.json" '.paper_only == false and .live_execution_enabled == false and .all_shares_protected == true and .unprotected_shares_count == 0 and .live_summary.all_shares_protected == true and .live_summary.unprotected_shares_count == 0' '[[.generated_at_utc, 300]]' "live_perf"
live_cov_b64="$CHECK_LAST_LIVE_B64"
check_manifest "$live_data_root/live/manifests/lossless_coverage_manifest.json" '.schema_version == "tier0.lossless-coverage.v1" and .environment == "LIVE" and .paper_only == false and .live_execution_enabled == false and .all_shares_protected == true and .complete == true and .unprotected_shares_count == 0 and (.accounts_not_read | type == "array" and length == 0) and (.orders_unreadable_accounts | type == "array" and length == 0) and (.entry_hold_positions | type == "array" and length == 0) and (.rate_budget | type == "object" and (keys | sort) == ["ALPACA_LIVE1"])' '[[.generated_at_utc, 5]]' "frac0_live" "" "$live_cov_b64"
check_manifest "$data_root/manifests/lossless_coverage_manifest.json" '.schema_version == "tier0.lossless-coverage.v1" and .environment == "PAPER" and .paper_only == true and .live_execution_enabled == false and .all_shares_protected == true and .complete == true and .unprotected_shares_count == 0 and (.accounts_not_read | type == "array" and length == 0) and (.orders_unreadable_accounts | type == "array" and length == 0) and (.entry_hold_positions | type == "array" and length == 0) and (.rate_budget | type == "object" and (keys | sort) == ["ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"])' '[[.generated_at_utc, 5]]' "frac0_paper" "" "${perf_cov_b64}:${exec_cov_b64}"
check_manifest "$data_root/manifests/ibkr_du_4002_live_automation_status.json" '.paper_only == true and .live_execution_enabled == false and .account_alias == "IBKR_DU_4002" and .endpoint == "ibkr://127.0.0.1:4002" and .ready == true and .tcp_reachable == true and .worker_active == true and .native_submitter_wired == true and .submitter_telemetry_copied == false and .last_read_fault == null and .entitlement_fault == false and .reconnecting == false and .unprotected_shares_count == 0 and (.enforceable_managed_covered_shares == 0 or (.synthetic_supervisor_armed == true and .synthetic_exit_route_verified == true)) and (.synthetic_supervisor_armed == false or .synthetic_exit_route_verified == true)' '[[.generated_at_utc, 300], [.worker_heartbeat_utc, 90], [.unprotected_shares_count_at_utc, 300], [(if .synthetic_supervisor_armed then .synthetic_supervisor_heartbeat_utc else .worker_heartbeat_utc end), 90]]' "ibkr" "" "$ibkr_perf_meta"
systemctl is-active --quiet tier0-live-supervisor.service; sup_pid="$(systemctl show -p MainPID --value tier0-live-supervisor.service)"; expected_pid="$(cat "$BACKUP_DIR/supervisor_mainpid.txt")"; expected_rel="$(cat "$BACKUP_DIR/live_release_current.txt")"
test -n "$expected_pid" -a -n "$expected_rel"; [[ "$sup_pid" =~ ^[0-9]+$ && "$sup_pid" -gt 0 ]]; test "$sup_pid" = "$expected_pid"
test -L "$HOME/tier0-live-releases/current"; cur_rel_after="$(readlink -f "$HOME/tier0-live-releases/current")"; test -d "$cur_rel_after" -a "$cur_rel_after" = "$expected_rel"
```
### Rollback (WSL)
```bash
set -euo pipefail
# Execute Step 3 Rollback first to restore previous compose/collector SHAs, then recreate:
docker compose --env-file /dev/null -p docker -f "$HOME/noesis/docker/compose.sota.yml" up -d --no-deps --force-recreate --wait telemetry-exporter grafana
bash "$HOME/noesis/scripts/preflight_resume.sh"
```
