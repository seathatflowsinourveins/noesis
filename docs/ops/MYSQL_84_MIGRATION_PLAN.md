# FINOS Workspace MySQL 8.0 -> 8.4 LTS Migration Plan

- **Document Date:** `2026-12-08`
- **Target Maintenance Window:** `2026-12-12` to `2026-12-15` (weekend / strictly outside US RTH and 24/5 extended-hours sessions)
- **Scope:** Local FINOS Workspace Compose project (`-p workspace-local`, service `mysql`, display-only metadata store — isolated from Alpaca/IBKR execution lanes and immutable `src/tier0_sota/risk.py`)
- **Current Pinned Source Image:** `mysql:8.0@sha256:7dcddc01f13bab2f15cde676d44d01f61fc9f99fe7785e86196dfc07d358ae2b` (tracked in [docker/finos/compose.digests.yml](../../docker/finos/compose.digests.yml))
- **Target LTS Image:** `mysql:8.4` pinned to a verified immutable `@sha256:<digest>` captured at cutover time

## 1. Pre-Flight & Mandatory Volume Backup (Before Any Container Stop)

1. Confirm the maintenance window is outside RTH (`09:30-16:00 ET`) and no FINOS admin changes are in flight.
2. Take a consistent logical SQL dump from `workspace-local-mysql-1` into native ext4 `${TIER0_DATA_ROOT:-$HOME/sota-data}/backups/finos-mysql-8.0-pre84-<YYYYMMDD>.sql.gz`:
   - `mysqldump --single-transaction --routines --triggers --events --all-databases`
3. Stop `workspace-local-backend-1` and `workspace-local-backend-worker-1`, set `SET GLOBAL innodb_fast_shutdown = 0;` on MySQL 8.0 for a clean InnoDB flush, then cleanly stop `workspace-local-mysql-1`.
4. Snapshot the underlying Docker volume (`workspace-local_mysql_data` or equivalent bind/volume path from `docker inspect workspace-local-mysql-1`) as a compressed tarball on ext4 and replicate to cold backup storage (`/mnt/z/sota-data/backups/restic-ext4`) via `restic backup`.
5. Verify both backup artifacts (non-empty gzip integrity test `gzip -t` + `restic snapshots`).

## 2. Compatibility Verification (MySQL 8.0 -> 8.4 LTS)

- **Authentication Plugin:** MySQL 8.4 disables `mysql_native_password` by default (`caching_sha2_password` is default). Verify all `workspace-local` database accounts use `caching_sha2_password` (or explicitly verify driver support in `workspace-local-backend` SQLAlchemy/PyMySQL before cutover).
- **Removed / Deprecated System Variables:** Inspect `${TIER0_DATA_ROOT:-$HOME/sota-data}/finos-workspace/local/compose.yaml` for any deprecated 8.0 flags (`--default-authentication-plugin`, etc.) and remove or replace them prior to starting 8.4.
- **Data Directory Upgrade:** MySQL 8.4 performs an automatic one-way in-place data-dictionary upgrade from MySQL 8.0.x on first start. **In-place downgrade from 8.4 back to 8.0 is unsupported** — rollback MUST restore the pre-upgrade volume snapshot.

## 3. Cutover Steps

1. Pull the verified `mysql:8.4` image and capture its immutable digest via `docker inspect --format '{{index .RepoDigests 0}}' mysql:8.4`.
2. Update the `services.mysql.image` entry in `docker/finos/compose.digests.yml` to `mysql:8.4@sha256:<verified-digest>` in a reviewed PR.
3. Run `just finos-up` to recreate `workspace-local-mysql-1` with the pinned 8.4 LTS image and bring up `backend`, `backend-worker`, and `frontend`.
4. Verify post-cutover health:
   - `docker compose -p workspace-local ps` shows all services `healthy` / `running`.
   - `mysql --version` inside `workspace-local-mysql-1` reports `8.4.x` with zero InnoDB/upgrade errors in `docker logs workspace-local-mysql-1`.
   - `http://127.0.0.1:8000/health` and `http://127.0.0.1:11420/` return HTTP `200`, and all `29` widgets / `5` tabs render cleanly.

## 4. Rollback Procedure

If any schema, auth, or backend regression occurs:

1. Stop the `workspace-local` stack cleanly (`docker compose -p workspace-local down`).
2. Wipe the upgraded 8.4 MySQL volume and restore the pre-upgrade MySQL 8.0 volume snapshot (or re-initialize MySQL 8.0 and import `finos-mysql-8.0-pre84-<YYYYMMDD>.sql.gz`).
3. Revert `docker/finos/compose.digests.yml` back to `mysql:8.0@sha256:7dcddc01f13bab2f15cde676d44d01f61fc9f99fe7785e86196dfc07d358ae2b`.
4. Run `just finos-up` and re-verify HTTP `200` on `:8000/health` and `:11420/`.
