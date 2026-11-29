#!/usr/bin/env bash
# Run in Noesis-SOTA after a successful paper-farm cycle has published the Parquet files.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
manifests_root="${TIER0_DATA_ROOT:-/mnt/z/sota-data}/manifests"
ui_dir="$manifests_root/paper_farm_ui"
mkdir -p "$ui_dir"

for lane in pa1 pa2 pa3; do
    tmp_db="$ui_dir/.${lane}.duckdb.$$.tmp"
    rm -f "$tmp_db"
    for ledger in paper_wire_orders paper_tca_fills; do
        parquet="$ui_dir/alpaca_${lane}_${ledger}.parquet"
        test -f "$parquet"
        duckdb "$tmp_db" -bail -c \
            "CREATE OR REPLACE VIEW $ledger AS SELECT * FROM read_parquet('$parquet')"
    done
    mv -f "$tmp_db" "$ui_dir/$lane.duckdb"
done

tv_parquet="$manifests_root/tv_sota_pack/tv_staged_presets.parquet"
if [[ -f "$tv_parquet" ]]; then
    tmp_tv="$ui_dir/.tv_audit.duckdb.$$.tmp"
    rm -f "$tmp_tv"
    duckdb "$tmp_tv" -bail -c \
        "CREATE OR REPLACE VIEW tv_staged_presets AS SELECT * FROM read_parquet('$tv_parquet')"
    mv -f "$tmp_tv" "$ui_dir/tv_audit.duckdb"
fi

# Build self-contained read-only SQL catalog for Marimo (enable_external_access=False) & DuckDB UI.
tmp_ps="$ui_dir/.persymbol_manifest.duckdb.$$.tmp"
rm -f "$tmp_ps"
ps_rows_pq="$manifests_root/persymbol_e2e_2020_2026_rows.parquet"
ps_summary_pq="$manifests_root/persymbol_unified_summary.parquet"
cal_db="$manifests_root/historical_extreme_mover_calibration.duckdb"
sim_audit_db="$ui_dir/sim_prewall_audit.duckdb"

sql_ps=""
if [[ -f "$ps_rows_pq" ]]; then
    sql_ps+="CREATE OR REPLACE TABLE persymbol_e2e_rows AS SELECT * FROM read_parquet('$ps_rows_pq');"$'\n'
fi
if [[ -f "$ps_summary_pq" ]]; then
    sql_ps+="CREATE OR REPLACE TABLE persymbol_unified_summary AS SELECT * FROM read_parquet('$ps_summary_pq');"$'\n'
fi
for lane in pa1 pa2 pa3; do
    for ledger in paper_wire_orders paper_tca_fills; do
        parquet="$ui_dir/alpaca_${lane}_${ledger}.parquet"
        if [[ -f "$parquet" ]]; then
            sql_ps+="CREATE OR REPLACE TABLE ${lane}_${ledger} AS SELECT * FROM read_parquet('$parquet');"$'\n'
        fi
    done
done
if [[ -f "$tv_parquet" ]]; then
    sql_ps+="CREATE OR REPLACE TABLE tv_staged_presets AS SELECT * FROM read_parquet('$tv_parquet');"$'\n'
fi
if [[ -f "$cal_db" ]]; then
    sql_ps+="ATTACH '$cal_db' AS cal_src (READ_ONLY);"$'\n'
    for tbl in latest_per_symbol_min_trailing latest_per_symbol_indicator_profiles latest_mover_taxonomy calibration_runs; do
        sql_ps+="CREATE OR REPLACE TABLE $tbl AS SELECT * FROM cal_src.$tbl;"$'\n'
    done
    sql_ps+="DETACH cal_src;"$'\n'
fi
if [[ -f "$sim_audit_db" ]]; then
    sql_ps+="ATTACH '$sim_audit_db' AS sim_src (READ_ONLY);"$'\n'
    for tbl in h109_cpcv_folds h109_cpcv_oos_paths h109_six_gate_verdicts prewall_shap_importance prewall_shapiq_interactions; do
        sql_ps+="CREATE OR REPLACE TABLE $tbl AS SELECT * FROM sim_src.$tbl;"$'\n'
    done
    sql_ps+="DETACH sim_src;"$'\n'
fi
if [[ -n "$sql_ps" ]]; then
    duckdb "$tmp_ps" -bail -c "$sql_ps"
    mv -f "$tmp_ps" "$ui_dir/persymbol_manifest.duckdb"
fi

sudo install -Dm644 "$repo_root/docker/duckdb-ui/paper-farm.conf" \
    /etc/systemd/system/tier0-duckdb-ui.service.d/paper-farm.conf
sudo systemctl daemon-reload
sudo systemctl restart tier0-duckdb-ui.service
