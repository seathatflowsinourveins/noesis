#!/usr/bin/env bash
# Run in Noesis-SOTA after a successful paper-farm cycle has published the Parquet files.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
expected_risk_sha="ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
actual_risk_sha="$(sha256sum "$repo_root/src/tier0_sota/risk.py" | awk '{print $1}')"
if [[ "$actual_risk_sha" != "$expected_risk_sha" ]]; then
    echo "FAIL-CLOSED: immutable risk.py SHA-256 mismatch ($actual_risk_sha)" >&2
    exit 1
fi
data_root="${TIER0_DATA_ROOT:-${HOME}/sota-data}"
mountinfo_file="${TIER0_MOUNTINFO_PATH:-/proc/self/mountinfo}"
if [[ ! -r "$mountinfo_file" ]]; then
    echo "FAIL-CLOSED: mountinfo unreadable ($mountinfo_file)" >&2
    exit 1
fi
real_probe="$(realpath -m -- "$data_root")"
fs_type="$(awk -v target="$real_probe" '
    {
        sep = index($0, " - ")
        if (sep == 0) next
        left = substr($0, 1, sep - 1)
        right = substr($0, sep + 3)
        split(left, lf, " ")
        split(right, rf, " ")
        mp = lf[5]
        gsub(/\\040/, " ", mp)
        if (mp != "/" && substr(mp, length(mp), 1) == "/") mp = substr(mp, 1, length(mp) - 1)
        t = target
        if (t != "/" && substr(t, length(t), 1) == "/") t = substr(t, 1, length(t) - 1)
        if (mp == "/" || t == mp || index(t, mp "/") == 1) {
            if (length(mp) >= best_len) {
                best_len = length(mp)
                best_fs = tolower(rf[1])
            }
        }
    }
    END { print best_fs }
' "$mountinfo_file")"
case "$fs_type" in
    ext4|xfs|btrfs|tmpfs|overlay)
        ;;
    *)
        echo "FAIL-CLOSED: refusing operational UI catalog root on non-native filesystem '${fs_type:-unknown}' ($real_probe)" >&2
        exit 1
        ;;
esac
manifests_root="$data_root/manifests"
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

if [[ "$real_probe" == *"|"* || "$real_probe" == *"&"* ]]; then
    echo "FAIL-CLOSED: unsupported delimiter character in data root ($real_probe)" >&2
    exit 1
fi
rendered_dropin="$(mktemp)"
trap 'rm -f "$rendered_dropin"' EXIT
sed "s|@TIER0_DATA_ROOT@|${real_probe}|g" \
    "$repo_root/docker/duckdb-ui/paper-farm.conf" > "$rendered_dropin"
sudo install -Dm644 "$rendered_dropin" \
    /etc/systemd/system/tier0-duckdb-ui.service.d/paper-farm.conf
sudo systemctl daemon-reload
sudo systemctl restart tier0-duckdb-ui.service
