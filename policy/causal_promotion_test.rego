package causal_promotion_test

import data.causal_promotion as cp
import rego.v1

git_commit_hex := "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"

prereg_sha := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

dataset_sha := "123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0"

catalog_sha := "23456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef01"

cost_sha := "2ad12336aa1df63379bb1748bc91bc0c45e7e0a3bc2279856c77f06f401e1beb"

universe_sha := "3456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef012"

ledger_sha := "456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123"

receipt_sha := "56789abcdef0123456789abcdef0123456789abcdef0123456789abcdef01234"

custodian_a_sha := "6789abcdef0123456789abcdef0123456789abcdef0123456789abcdef012345"

custodian_b_sha := "789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456"

superseding_adr_sha := "89abcdef0123456789abcdef0123456789abcdef0123456789abcdef01234567"

primary_src_sha := "9a9c195576798e141a1fb143702425f340d6d683e2e06e7b92479383a07b5e56"

primary_params_sha := "dccfa558ca746b07bc1498c7fb44927477cbcafd3ec8da95b22a2443774ffe5b"

other_src_sha := "aa9c195576798e141a1fb143702425f340d6d683e2e06e7b92479383a07b5e57"

other_params_sha := "eccfa558ca746b07bc1498c7fb44927477cbcafd3ec8da95b22a2443774ffe5c"

loser_src_sha := "ba9c195576798e141a1fb143702425f340d6d683e2e06e7b92479383a07b5e58"

loser_params_sha := "fccfa558ca746b07bc1498c7fb44927477cbcafd3ec8da95b22a2443774ffe5d"

eval_utc_ns := 1798315200000000000

future_dec27_ns := 1798400000000000000

sec_accepted_ns := 1790863200000000000

sec_lag_ns := 90000000000

sec_observed_ns := 1790863290000000000

sec_decision_ns := 1790863500000000000

prereg_reg_ns := 1792503000000000000

forward_auth_ns := 1792503000000000000

forward_sign_a_ns := 1792499400000000000

forward_sign_b_ns := 1792501200000000000

forward_start_ns := 1792589400000000000

forward_end_ns := 1795208400000000000

forward_gen_ns := 1795212000000000000

first_dec_ns := 1793629800000000000

last_dec_ns := 1798058700000000000

spa_arms := ["loser_arm", "other_winner", "primary"]

denies(doc) := d if {
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
}

admitted(doc) if {
	cp.admit with input as doc with time.now_ns as eval_utc_ns
}

filled_outcome := {
	"status": "filled",
	"gate1_eligible": true,
	"ineligible_reason": null,
	"failing_stage": null,
	"engine_error": false,
	"end_of_data": false,
	"missing_return_code": false,
	"shortened_horizon": false,
	"invalid_horizon_book": false,
	"no_horizon": false,
}

make_l1(side) := {
	"side": side,
	"engine": "hftbacktest",
	"engine_version": "2.4.4",
	"queue_model": "RiskAdverseQueueModel",
	"exchange_model": "NoPartialFillExchange",
	"latency_model": "IntpOrderLatency(100000ns/100000ns)",
	"passive_order_submitted": true,
	"markout_bps": 1.0772148175286733,
	"mean_markout_bps": 1.0772148175286733,
	"median_markout_bps": 0.8617346734947462,
	"coverage_ratio": 0.99,
	"events_replayed": 21400,
	"replay_audit": {
		"markout_horizon_ns": 1000000000,
		"order_outcomes": [filled_outcome | some _ in numbers.range(1, 20)],
		"gate1_ineligible_reasons": [],
		"set_gate1_eligible": true,
	},
}

make_leg(def_id, src_sha, params_sha, l1_obj, n_obs, refit_flag, params_fitted, is_winner) := {
	"definition_id": def_id,
	"source_sha256": src_sha,
	"params_sha256": params_sha,
	"truth_definition_id": "nautilus_v2_backtest_engine_parity",
	"timeframes": ["1m", "5m", "15m", "1h", "1D"],
	"bar_source": "alpaca_sip_prewall_1m",
	"all_triggers_scored": true,
	"by_trigger_timeframe": {"1m": n_obs, "5m": 32},
	"causality_counts": {
		"bar_close": {"checked": n_obs, "unchecked": 0, "violations": 0},
		"finra_t1_lag": {"checked": n_obs, "unchecked": 0, "violations": 0},
		"sec_acceptance": {"checked": 12, "unchecked": 0, "violations": 0},
	},
	"gate1_wrapper": {
		"passed": true,
		"min_l1_fills": 16,
		"markout_floor_bps": -20,
		"fail_closed_reason": null,
	},
	"l1": l1_obj,
	"cpcv": {
		"n_groups": 8,
		"n_test_groups": 3,
		"n_oos_paths": 21,
		"purge_observations": 2,
		"embargo_observations": 2,
		"purge_min_ns": 900000000000,
		"embargo_min_ns": 900000000000,
		"label_horizon_ns": 900000000000,
		"refit_per_fold": refit_flag,
		"params_fitted": params_fitted,
		"min_test_fold_obs_fraction": 0.375,
		"cpcv_min_samples": 48,
		"cpcv_min_samples_scope": "total_input_trades",
		"observed_splits": 56,
		"observed_oos_paths": 21,
	},
	"falsification_1x": make_falsification(n_obs, "4.00", "8.00", is_winner, 4.55656, 28.6828159387654),
	"falsification_2x": make_falsification(n_obs, "8.00", "16.00", is_winner, 4.407493, 27.623775742779557),
	"gates": {
		"gate1": true,
		"gate2": is_winner,
		"gate3": is_winner,
		"gate4": is_winner,
		"gate5": is_winner,
		"gate6": is_winner,
		"all_passed": is_winner,
	},
	"risk_invariants": {
		"stop_distance_unit": "USD_PER_SHARE",
		"stop_frac": "0.0200",
		"max_session_drawdown_pct": "-0.0150",
		"protective_exit_rate_reserve_pct": "0.1000",
	},
	"early_entry_control": null,
	"stress_regimes": {
		"status": "UNAVAILABLE_NO_FIT_VINTAGE",
		"vixcls_vintage": null,
		"baml_hy_oas_vintage": null,
		"regimes": {},
	},
	"eb_calibration": {
		"k_prior": 15,
		"min_events": 8,
		"thin_history_max_scale": "0.50",
		"applied": true,
	},
	"shadow": {
		"engine": "mapie",
		"version": "1.6.0",
		"mode": "SHADOW_ONLY",
		"harmful_shift_detected": false,
		"coverage_target": 0.9,
		"empirical_coverage": 0.91,
	},
	"joint_spa_member_1x": true,
	"joint_spa_member_2x": true,
	"promotion_eligible": is_winner,
}

make_falsification(n_obs, side_bps, rt_bps, true, sharpe_val, hac_val) := {
	"sharpe": sharpe_val,
	"sharpe_unit": "PER_TRADE",
	"n_obs": n_obs,
	"skew": -0.107216,
	"kurtosis": -0.749609,
	"dsr": 0.99,
	"dsr_trial_variance": 0.819314,
	"dsr_trial_variance_source": "empirical_cross_sectional",
	"sr_trials_std": 0.90516,
	"min_trl_obs_ratio": 0.03125,
	"min_trl_unit": "FRACTION_OF_N_OBS",
	"pbo": 0.05,
	"pbo_method": "cpcv_split_mean_return_rank_ml4t",
	"spa_p_consistent": 0.005,
	"spa_p_upper": 0.012,
	"spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
	"spa_bootstrap": "stationary",
	"spa_block_size": 2,
	"spa_reps": 300,
	"spa_seed": 42,
	"hac_t_minus_hlz_hurdle": hac_val,
	"hac_lags": 3,
	"cost_bps_per_side": side_bps,
	"cost_bps_round_trip": rt_bps,
	"cost_table_source": "alpaca_sip_prewall_cost_table_v2",
	"borrow_cost_bps": null,
	"locate_model": "UNMODELED",
	"fill_assumption": "nautilus_v2_collared_limit_oto_plus_hftbacktest_l1_queue",
	"halt_handling": "luld_freeze_cancel_open_entries",
	"gap_through_stop_handling": "adverse_open_fill_with_2pct_decimal_cap",
}

make_falsification(n_obs, side_bps, rt_bps, false, _, _) := {
	"sharpe": -0.15,
	"sharpe_unit": "PER_TRADE",
	"n_obs": n_obs,
	"skew": -0.107216,
	"kurtosis": -0.749609,
	"dsr": 0.25,
	"dsr_trial_variance": 0.819314,
	"dsr_trial_variance_source": "empirical_cross_sectional",
	"sr_trials_std": 0.90516,
	"min_trl_obs_ratio": 0.5,
	"min_trl_unit": "FRACTION_OF_N_OBS",
	"pbo": 0.65,
	"pbo_method": "cpcv_split_mean_return_rank_ml4t",
	"spa_p_consistent": 0.45,
	"spa_p_upper": 0.55,
	"spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
	"spa_bootstrap": "stationary",
	"spa_block_size": 2,
	"spa_reps": 300,
	"spa_seed": 42,
	"hac_t_minus_hlz_hurdle": -1.25,
	"hac_lags": 3,
	"cost_bps_per_side": side_bps,
	"cost_bps_round_trip": rt_bps,
	"cost_table_source": "alpaca_sip_prewall_cost_table_v2",
	"borrow_cost_bps": null,
	"locate_model": "UNMODELED",
	"fill_assumption": "nautilus_v2_collared_limit_oto_plus_hftbacktest_l1_queue",
	"halt_handling": "luld_freeze_cancel_open_entries",
	"gap_through_stop_handling": "adverse_open_fill_with_2pct_decimal_cap",
}

make_strategy_legs(prefix, src_sha, params_sha, refit_flag, params_fitted, is_winner) := {
	"LONG": make_leg(sprintf("%s_long_v2", [prefix]), src_sha, params_sha, make_l1("BUY"), 64, refit_flag, params_fitted, is_winner),
	"SHORT": make_leg(sprintf("%s_short_v2", [prefix]), src_sha, params_sha, make_l1("SELL"), 64, refit_flag, params_fitted, is_winner),
	"COMBINED": make_leg(sprintf("%s_combined_v2", [prefix]), src_sha, params_sha, null, 128, refit_flag, params_fitted, is_winner),
}

make_legs(refit_flag, params_fitted) := {
	"primary": make_strategy_legs("h110_mtf_parity", primary_src_sha, primary_params_sha, refit_flag, params_fitted, true),
	"other_winner": make_strategy_legs("h115_orb_vwap", other_src_sha, other_params_sha, refit_flag, params_fitted, true),
	"loser_arm": make_strategy_legs("h119_loser_arm", loser_src_sha, loser_params_sha, refit_flag, params_fitted, false),
}

canonical_json_of(m) := json.marshal(object.remove(m, ["manifest_sha256"]))

seal_manifest(m) := object.union(m, {"manifest_sha256": crypto.sha256(canonical_json_of(m))})

manifest_common(refit_flag, params_fitted) := {
	"schema_version": cp.v2_manifest_schema,
	"study_id": "prewall_causal_promotion_policy_v2",
	"git_commit": git_commit_hex,
	"risk_kernel_sha256": cp.risk_sha,
	"prereg_sha256": prereg_sha,
	"dataset_digest": dataset_sha,
	"catalog_snapshot_sha256": catalog_sha,
	"cost_table_sha256": cost_sha,
	"split_config": {
		"prewall_cutoff": "2026-10-15",
		"cpcv_n_folds": 8,
		"cpcv_n_test_folds": 3,
		"cpcv_oos_paths": 21,
		"cpcv_min_samples": 48,
		"tuning_window": "2024-01-01..2026-10-01",
		"holdout_window": "2026-10-02..2026-10-15",
		"purge_gap_trading_days": 2,
	},
	"n_trials_cumulative": 12,
	"synthetic": false,
	"promotion_eligible": true,
	"producer_id": "test:causal_promotion_rego_v2",
	"universe_sha256": universe_sha,
	"universe_selected_at_ns": cp.fit_end_ns,
	"fit_start_ns": cp.fit_start_ns,
	"fit_end_ns": cp.fit_end_ns,
	"holdout_start_ns": cp.holdout_start_ns,
	"holdout_end_ns": cp.wall_ns,
	"wall_ns": cp.wall_ns,
	"mtf_asof_lag_ns": 60000000000,
	"live_execution_enabled": false,
	"offline_attestation": {
		"mlflow_endpoint_contacted": false,
		"xerj_endpoint_contacted": false,
		"network_isolated": true,
	},
	"thresholds": {
		"gate1_min_l1_fills": 16,
		"gate1_markout_floor_bps": -20,
		"cpcv_min_samples": 48,
		"cpcv_min_oos_paths": 16,
		"dsr_min": 0.95,
		"pbo_max": 0.5,
		"spa_alpha": 0.05,
		"hlz_t_hurdle": 3.689155129853722,
		"max_stop_loss_pct": "0.0200",
		"max_session_drawdown_pct": "-0.0150",
	},
	"joint_spa": {
		"1x": {
			"spa_panel_unit": "ET_TRADE_DATE",
			"spa_n_dates": 64,
			"spa_p_upper": 0.01,
			"spa_p_consistent_to_upper_ratio": 0.67,
			"spa_p_lower_to_consistent_ratio": 0.5,
			"spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
			"spa_bootstrap": "stationary",
			"spa_block_size": 2,
			"spa_reps": 300,
			"spa_seed": 42,
			"spa_studentize": true,
			"spa_nested": false,
		},
		"2x": {
			"spa_panel_unit": "ET_TRADE_DATE",
			"spa_n_dates": 64,
			"spa_p_upper": 0.0133,
			"spa_p_consistent_to_upper_ratio": 0.75,
			"spa_p_lower_to_consistent_ratio": 0.67,
			"spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
			"spa_bootstrap": "stationary",
			"spa_block_size": 2,
			"spa_reps": 300,
			"spa_seed": 42,
			"spa_studentize": true,
			"spa_nested": false,
		},
	},
	"legs": make_legs(refit_flag, params_fitted),
}

fit_manifest := seal_manifest(object.union(manifest_common(true, ["threshold_z"]), {
	"window": "FIT",
	"run_seq": 1,
	"generated_at_ns": cp.wall_ns,
	"parent_manifest_sha256": null,
	"holdout_rows_accessed": 0,
	"post_wall_rows_accessed": 0,
	"max_input_ts_ns": cp.fit_end_ns,
	"max_label_end_ns": cp.fit_end_ns,
}))

holdout_manifest := seal_manifest(object.union(manifest_common(false, []), {
	"window": "HOLDOUT",
	"run_seq": 2,
	"generated_at_ns": cp.wall_ns,
	"parent_manifest_sha256": fit_manifest.manifest_sha256,
	"holdout_rows_accessed": 128,
	"post_wall_rows_accessed": 0,
	"max_input_ts_ns": cp.wall_ns,
	"max_label_end_ns": cp.wall_ns,
}))

forward_manifest := seal_manifest(object.union(manifest_common(false, []), {
	"schema_version": "tier0.forward-eval-manifest.v1",
	"window": "FORWARD_EVAL",
	"run_seq": 3,
	"generated_at_ns": forward_gen_ns,
	"parent_manifest_sha256": fit_manifest.manifest_sha256,
	"holdout_rows_accessed": 0,
	"post_wall_rows_accessed": 0,
	"window_start_ns": forward_start_ns,
	"max_input_ts_ns": forward_end_ns,
	"max_label_end_ns": forward_end_ns,
}))

make_seals(f, h) := {
	"fit": {
		"schema_draft_2020_12_valid": true,
		"provenance_v2_validated": true,
		"verified_canonical_sha256": f.manifest_sha256,
	},
	"holdout": {
		"schema_draft_2020_12_valid": true,
		"provenance_v2_validated": true,
		"verified_canonical_sha256": h.manifest_sha256,
	},
}

primary_leg_identities := {
	"LONG": {
		"definition_id": "h110_mtf_parity_long_v2",
		"params_sha256": primary_params_sha,
		"source_sha256": primary_src_sha,
	},
	"SHORT": {
		"definition_id": "h110_mtf_parity_short_v2",
		"params_sha256": primary_params_sha,
		"source_sha256": primary_src_sha,
	},
	"COMBINED": {
		"definition_id": "h110_mtf_parity_combined_v2",
		"params_sha256": primary_params_sha,
		"source_sha256": primary_src_sha,
	},
}

make_prospective(strat_id, leg_ids) := object.union(base_p, {"receipt_lineage_sha256": cp.prospective_lineage_sha256(base_p)}) if {
	base_p := {
		"selected_strategy_id": strat_id,
		"leg_identities": leg_ids,
		"prereg_registered_ns": prereg_reg_ns,
		"first_decision_ts_ns": first_dec_ns,
		"last_decision_ts_ns": last_dec_ns,
		"prereg_sha256": prereg_sha,
		"decision_ledger_sha256": ledger_sha,
		"receipt_bundle_sha256": receipt_sha,
		"long_trades": 48,
		"short_trades": 48,
		"all_six_gates_passed": true,
		"excess_return_mean_positive": true,
		"unbound_rows_excluded": true,
	}
}

chronological_cpcv_splits := [
	{
		"train_min_ts_ns": 1704067200000000000,
		"train_max_ts_ns": 1740000000000000000,
		"test_min_ts_ns": 1740003600000000000,
		"test_max_ts_ns": 1760000000000000000,
	},
	{
		"train_min_ts_ns": 1704067200000000000,
		"train_max_ts_ns": 1760000000000000000,
		"test_min_ts_ns": 1760003600000000000,
		"test_max_ts_ns": 1790899199999999999,
	},
]

base_admission(f, h, custody) := {
	"evaluation_utc_ns": eval_utc_ns,
	"kind": "primary",
	"selected_strategy_id": "primary",
	"active_legs": ["LONG", "SHORT"],
	"target_lane": "paper",
	"risk_kernel_sha256": cp.risk_sha,
	"live_execution_enabled": false,
	"preregistered_spa_arms": spa_arms,
	"declared_spa_arms": spa_arms,
	"holdout_custody": custody,
	"manifest_seals": make_seals(f, h),
	"sec_clock": {
		"clock_mode": "observed_public_dissemination",
		"raw_acceptance_as_public_forbidden": true,
		"mef_and_pos_462b_exceptions_handled": true,
		"zero_pre_dissemination_reads": true,
		"min_public_lag_ns": sec_lag_ns,
		"dissemination_lag_ns": sec_lag_ns,
		"accepted_ts_ns": sec_accepted_ns,
		"observed_public_ts_ns": sec_observed_ns,
		"decision_ts_ns": sec_decision_ns,
		"events": [
			{
				"form": "8-K",
				"accepted_ts_ns": sec_accepted_ns,
				"observed_public_ts_ns": sec_observed_ns,
				"known_at_ns": sec_observed_ns,
				"event_decision_ts_ns": sec_decision_ns,
			},
			{
				"form": "S-3MEF",
				"accepted_ts_ns": sec_accepted_ns + 60000000000,
				"observed_public_ts_ns": sec_accepted_ns + 150000000000,
				"known_at_ns": sec_accepted_ns + 150000000000,
				"event_decision_ts_ns": sec_decision_ns + 60000000000,
			},
		],
	},
	"finra_vintage": "first-seen",
	"ats_weekly_role": "context",
	"corporate_actions_key": "knowledge-time",
	"delisted_coverage": {
		"vendor_delisted_availability_ratio": 0.96,
		"backtest_universe_delisted_coverage_ratio": 0.96,
		"delisting_returns_imputed_or_observed": true,
	},
	"cpcv_causality": {
		"chronological_train_strictly_before_test": true,
		"symmetric_future_train_folds_forbidden": true,
		"pbo_date_aligned_et": true,
		"pbo_common_et_trade_dates": 64,
		"splits": chronological_cpcv_splits,
	},
	"prospective": make_prospective("primary", primary_leg_identities),
	"owner_confirmed_out_of_band": true,
}

preserved_custody := {
	"mode": "preserved_sealed_october",
	"new_october_reads": 0,
	"derivative_october_testing": false,
}

accepted_superseding_registry := {
	"ADR-0065": {
		"adr_id": "ADR-0065",
		"status": "Accepted",
		"supersedes": "ADR-0050",
		"adr_sha256": superseding_adr_sha,
		"authorized_at_ns": forward_auth_ns,
	},
}

superseded_custody := {
	"mode": "superseded_forward_window",
	"superseding_adr_id": "ADR-0065",
	"superseding_adr_status": "Accepted",
	"superseding_adr_sha256": superseding_adr_sha,
	"authorized_at_ns": forward_auth_ns,
	"new_october_reads": 0,
	"derivative_october_testing": false,
	"dual_custodian_signoff": [
		{
			"custodian_id": "noesis-owner",
			"signed_at_ns": forward_sign_a_ns,
			"attestation_sha256": custodian_a_sha,
		},
		{
			"custodian_id": "independent-sentinel",
			"signed_at_ns": forward_sign_b_ns,
			"attestation_sha256": custodian_b_sha,
		},
	],
}

good := {
	"fit": fit_manifest,
	"holdout": holdout_manifest,
	"fit_canonical_json": canonical_json_of(fit_manifest),
	"holdout_canonical_json": canonical_json_of(holdout_manifest),
	"admission": base_admission(fit_manifest, holdout_manifest, preserved_custody),
}

good_superseded_forward := {
	"fit": fit_manifest,
	"holdout": forward_manifest,
	"fit_canonical_json": canonical_json_of(fit_manifest),
	"holdout_canonical_json": canonical_json_of(forward_manifest),
	"admission": base_admission(fit_manifest, forward_manifest, superseded_custody),
	"accepted_superseding_adrs": accepted_superseding_registry,
}

reseal_pair(doc) := out if {
	f_raw_json := canonical_json_of(doc.fit)
	f := object.union(doc.fit, {"manifest_sha256": crypto.sha256(f_raw_json)})
	h_unsealed := object.union(doc.holdout, {"parent_manifest_sha256": f.manifest_sha256})
	h_raw_json := canonical_json_of(h_unsealed)
	h := object.union(h_unsealed, {"manifest_sha256": crypto.sha256(h_raw_json)})
	seals := {
		"fit": object.union(doc.admission.manifest_seals.fit, {"verified_canonical_sha256": f.manifest_sha256}),
		"holdout": object.union(doc.admission.manifest_seals.holdout, {"verified_canonical_sha256": h.manifest_sha256}),
	}
	adm := object.union(doc.admission, {"manifest_seals": seals})
	base_out := {
		"fit": f,
		"holdout": h,
		"fit_canonical_json": f_raw_json,
		"holdout_canonical_json": h_raw_json,
		"admission": adm,
	}
	out := with_optional_registry(base_out, doc)
}

with_optional_registry(base_out, doc) := object.union(base_out, {"accepted_superseding_adrs": doc.accepted_superseding_adrs}) if {
	"accepted_superseding_adrs" in object.keys(doc)
} else := base_out

patched(doc, path, value) := json.patch(doc, [{"op": "replace", "path": path, "value": value}])

# --- Positive tests ---

test_preserved_sealed_october_admits if {
	admitted(good)
	denies(good) == set()
}

test_superseded_forward_window_admits if {
	admitted(good_superseded_forward)
	denies(good_superseded_forward) == set()
}

test_single_active_leg_short_only_admits if {
	doc := json.patch(good, [
		{"op": "replace", "path": "/admission/active_legs", "value": ["SHORT"]},
		{"op": "replace", "path": "/admission/prospective/long_trades", "value": 0},
	])
	admitted(doc)
	denies(doc) == set()
}

test_p2_2_last_decision_at_exact_evaluation_clock_admits if {
	doc := patched(good, "/admission/prospective/last_decision_ts_ns", eval_utc_ns)
	admitted(doc)
	denies(doc) == set()
}

test_p1_5_unicode_cafe_and_ampersand_rd_python_canonical_json_admit if {
	# Build exact Python json.dumps(..., ensure_ascii=True, separators=(",", ":")) preimages
	# for "café" (\u00e9 escaped, ASCII only) and "R&D" (raw &, never Go \u0026).
	cafe_raw := replace(good.fit_canonical_json, `"study_id":"prewall_causal_promotion_policy_v2"`, `"study_id":"caf\u00e9"`)
	cafe_sha := crypto.sha256(cafe_raw)
	cafe_fit := object.union(patched(good.fit, "/study_id", "café"), {"manifest_sha256": cafe_sha})
	cafe_h_unsealed := object.union(good.holdout, {"parent_manifest_sha256": cafe_sha})
	cafe_h_raw := canonical_json_of(cafe_h_unsealed)
	cafe_h_sha := crypto.sha256(cafe_h_raw)
	cafe_h := object.union(cafe_h_unsealed, {"manifest_sha256": cafe_h_sha})
	cafe_doc := {
		"fit": cafe_fit,
		"holdout": cafe_h,
		"fit_canonical_json": cafe_raw,
		"holdout_canonical_json": cafe_h_raw,
		"admission": object.union(good.admission, {"manifest_seals": make_seals(cafe_fit, cafe_h)}),
	}
	admitted(cafe_doc)
	denies(cafe_doc) == set()

	rd_raw := replace(good.fit_canonical_json, `"study_id":"prewall_causal_promotion_policy_v2"`, `"study_id":"R&D"`)
	rd_sha := crypto.sha256(rd_raw)
	rd_fit := object.union(patched(good.fit, "/study_id", "R&D"), {"manifest_sha256": rd_sha})
	rd_h_unsealed := object.union(good.holdout, {"parent_manifest_sha256": rd_sha})
	rd_h_raw := canonical_json_of(rd_h_unsealed)
	rd_h_sha := crypto.sha256(rd_h_raw)
	rd_h := object.union(rd_h_unsealed, {"manifest_sha256": rd_h_sha})
	rd_doc := {
		"fit": rd_fit,
		"holdout": rd_h,
		"fit_canonical_json": rd_raw,
		"holdout_canonical_json": rd_h_raw,
		"admission": object.union(good.admission, {"manifest_seals": make_seals(rd_fit, rd_h)}),
	}
	admitted(rd_doc)
	denies(rd_doc) == set()
}

# --- Empty / unknown / missing top-level fields ---

test_empty_input_denied if {
	not admitted({})
	count(denies({})) == count(cp.required) + (2 * count(cp.required_leg_keys))
}

test_unknown_top_level_key_denied if {
	doc := object.union(good, {"unexpected_extra": true})
	not admitted(doc)
	"top-level input schema contains unknown or missing keys" in denies(doc)
}

test_missing_required_fields_denied if {
	paths := [
		"/fit_canonical_json",
		"/holdout_canonical_json",
		"/admission/finra_vintage",
		"/admission/sec_clock",
		"/admission/delisted_coverage",
		"/admission/cpcv_causality",
		"/admission/holdout_custody",
		"/admission/manifest_seals",
		"/admission/prospective",
		"/admission/evaluation_utc_ns",
		"/admission/declared_spa_arms",
		"/admission/selected_strategy_id",
	]
	every p in paths {
		doc := json.remove(good, [p])
		not admitted(doc)
		count(denies(doc)) >= 1
	}
}

# --- P1-1: Holdout refitting across ALL strategies & ALL legs ---

test_p1_1_holdout_refit_all_strategies_and_legs_denied if {
	cases := [
		reseal_pair(patched(good, "/holdout/legs/primary/LONG/cpcv/refit_per_fold", true)),
		reseal_pair(patched(good, "/holdout/legs/primary/COMBINED/cpcv/refit_per_fold", true)),
		reseal_pair(patched(good, "/holdout/legs/other_winner/LONG/cpcv/refit_per_fold", true)),
		reseal_pair(patched(good, "/holdout/legs/loser_arm/SHORT/cpcv/refit_per_fold", true)),
	]
	every c in cases {
		not admitted(c)
		some msg in denies(c)
		contains(msg, "CPCV must not refit per fold or record params_fitted outside FIT <= 2026-10-01")
	}
}

test_p1_1_holdout_params_fitted_nonempty_or_null_denied if {
	fitted := reseal_pair(patched(good, "/holdout/legs/primary/LONG/cpcv/params_fitted", ["threshold_z"]))
	not admitted(fitted)
	"holdout primary LONG: CPCV must not refit per fold or record params_fitted outside FIT <= 2026-10-01" in denies(fitted)

	null_fitted := reseal_pair(patched(good, "/holdout/legs/primary/COMBINED/cpcv/params_fitted", null))
	not admitted(null_fitted)
	"holdout primary COMBINED: CPCV must not refit per fold or record params_fitted outside FIT <= 2026-10-01" in denies(null_fitted)
}

test_p1_1_fit_refit_per_fold_false_or_empty_params_denied if {
	no_refit := reseal_pair(patched(good, "/fit/legs/primary/LONG/cpcv/refit_per_fold", false))
	not admitted(no_refit)
	"fit primary LONG: CPCV must refit per fold inside FIT <= 2026-10-01" in denies(no_refit)

	empty_params := reseal_pair(patched(good, "/fit/legs/primary/SHORT/cpcv/params_fitted", []))
	not admitted(empty_params)
	"fit primary SHORT: CPCV must refit per fold inside FIT <= 2026-10-01" in denies(empty_params)
}

test_p1_1_preserved_october_reuse_or_derivative_denied if {
	cases := [
		patched(good, "/admission/holdout_custody/new_october_reads", 1),
		patched(good, "/admission/holdout_custody/derivative_october_testing", true),
		reseal_pair(patched(good, "/fit/holdout_rows_accessed", 1)),
		reseal_pair(patched(good, "/fit/max_input_ts_ns", cp.holdout_start_ns)),
	]
	every c in cases {
		not admitted(c)
		count(denies(c)) >= 1
	}
}

# --- P1-2: Grounded forward-window supersession custody ---

test_p1_2_superseded_forward_unregistered_or_adr0000_denied if {
	adr0000 := patched(good_superseded_forward, "/admission/holdout_custody/superseding_adr_id", "ADR-0000")
	adr0099 := patched(good_superseded_forward, "/admission/holdout_custody/superseding_adr_id", "ADR-0099")
	no_registry := json.remove(good_superseded_forward, ["/accepted_superseding_adrs"])
	cases := [adr0000, adr0099, no_registry]
	every c in cases {
		not admitted(c)
		"holdout: custody boundary, hash chain, or timestamp bounds invalid" in denies(c)
	}
}

test_p1_2_superseded_forward_bad_status_supersedes_or_dup_digests_denied if {
	dup_custodians := [
		{
			"custodian_id": "noesis-owner",
			"signed_at_ns": forward_sign_a_ns,
			"attestation_sha256": custodian_a_sha,
		},
		{
			"custodian_id": "noesis-owner",
			"signed_at_ns": forward_sign_b_ns,
			"attestation_sha256": custodian_b_sha,
		},
	]
	dup_digests := [
		{
			"custodian_id": "noesis-owner",
			"signed_at_ns": forward_sign_a_ns,
			"attestation_sha256": custodian_a_sha,
		},
		{
			"custodian_id": "independent-sentinel",
			"signed_at_ns": forward_sign_b_ns,
			"attestation_sha256": custodian_a_sha,
		},
	]
	cases := [
		patched(good_superseded_forward, "/accepted_superseding_adrs/ADR-0065/status", "Proposed"),
		patched(good_superseded_forward, "/accepted_superseding_adrs/ADR-0065/supersedes", "ADR-0049"),
		patched(good_superseded_forward, "/admission/holdout_custody/dual_custodian_signoff", dup_custodians),
		patched(good_superseded_forward, "/admission/holdout_custody/dual_custodian_signoff", dup_digests),
		patched(good_superseded_forward, "/admission/holdout_custody/dual_custodian_signoff", [dup_custodians[0]]),
	]
	every c in cases {
		not admitted(c)
		"holdout: custody boundary, hash chain, or timestamp bounds invalid" in denies(c)
	}
}

test_p1_2_superseded_forward_post_window_authorization_or_overlap_denied if {
	post_auth := json.patch(good_superseded_forward, [
		{"op": "replace", "path": "/accepted_superseding_adrs/ADR-0065/authorized_at_ns", "value": forward_start_ns + 1},
		{"op": "replace", "path": "/admission/holdout_custody/authorized_at_ns", "value": forward_start_ns + 1},
	])
	post_signoff := patched(good_superseded_forward, "/admission/holdout_custody/dual_custodian_signoff/0/signed_at_ns", 1798300000000000000)
	overlap := reseal_pair(patched(good_superseded_forward, "/holdout/window_start_ns", cp.wall_ns))
	oct_rows := reseal_pair(patched(good_superseded_forward, "/holdout/holdout_rows_accessed", 1))
	cases := [post_auth, post_signoff, overlap, oct_rows]
	every c in cases {
		not admitted(c)
		"holdout: custody boundary, hash chain, or timestamp bounds invalid" in denies(c)
	}
}

# --- P1-3: SEC observed dissemination clock bound per-event to decision time ---

test_p1_3_sec_bare_acceptance_and_lag_violations_denied if {
	cases := [
		patched(good, "/admission/sec_clock/clock_mode", "acceptance"),
		patched(good, "/admission/sec_clock/clock_mode", "reg-s-t-13a2-next-business-day"),
		patched(good, "/admission/sec_clock/dissemination_lag_ns", 0),
		patched(good, "/admission/sec_clock/observed_public_ts_ns", sec_accepted_ns + 1000000000),
		patched(good, "/admission/sec_clock/mef_and_pos_462b_exceptions_handled", false),
		patched(good, "/admission/sec_clock/raw_acceptance_as_public_forbidden", false),
		patched(good, "/admission/sec_clock/zero_pre_dissemination_reads", false),
		patched(good, "/admission/sec_clock/events", []),
	]
	every c in cases {
		not admitted(c)
		"SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance" in denies(c)
	}
}

test_p1_3_sec_after_last_decision_and_s3mef_raw_acceptance_denied if {
	# Exact Codex counterexample: SEC accepted_ts_ns = LAST_DEC_NS + 1, observed = +90s (after final decision).
	after_last := json.patch(good, [
		{"op": "replace", "path": "/admission/sec_clock/accepted_ts_ns", "value": last_dec_ns + 1},
		{"op": "replace", "path": "/admission/sec_clock/observed_public_ts_ns", "value": (last_dec_ns + 1) + sec_lag_ns},
		{"op": "replace", "path": "/admission/sec_clock/decision_ts_ns", "value": (last_dec_ns + 1) + sec_lag_ns},
	])
	ev_after_dec := patched(good, "/admission/sec_clock/events/0/observed_public_ts_ns", sec_decision_ns + 1)
	ev_past_last := patched(good, "/admission/sec_clock/events/0/event_decision_ts_ns", last_dec_ns + 1)

	# Current catalyst_feeds.py S-3MEF behavior: known_at_ns == accepted_ts_ns (precedes dissemination).
	s3mef_raw := patched(good, "/admission/sec_clock/events/1/known_at_ns", sec_accepted_ns + 60000000000)
	cases := [after_last, ev_after_dec, ev_past_last, s3mef_raw]
	every c in cases {
		not admitted(c)
		"SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance" in denies(c)
	}
}

# --- P1-4: Direct manifest field enforcement ---

test_p1_4_direct_manifest_split_config_and_holdout_universe_denied if {
	no_split := reseal_pair(json.remove(good, ["/fit/split_config"]))
	bad_tuning := reseal_pair(patched(good, "/fit/split_config/tuning_window", "2024-01-01..2026-10-15"))
	oct2_universe := reseal_pair(patched(good, "/holdout/universe_selected_at_ns", cp.holdout_start_ns))
	cases := [no_split, bad_tuning, oct2_universe]
	every c in cases {
		not admitted(c)
		"manifest structure, split_config, thresholds, or generated_at_ns invalid" in denies(c)
	}
}

test_p1_4_direct_bar_close_zero_dsr_zero_and_wrong_2x_cost_denied if {
	zero_bar := reseal_pair(patched(good, "/fit/legs/primary/LONG/causality_counts/bar_close/checked", 0))
	not admitted(zero_bar)
	"fit LONG: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(zero_bar)

	zero_dsr := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_2x/dsr", 0.0))
	not admitted(zero_dsr)
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(zero_dsr)

	wrong_2x_cost := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_2x/cost_bps_per_side", "4.00"))
	not admitted(wrong_2x_cost)
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(wrong_2x_cost)
}

# --- P1-5: Canonical seals, Go vs Python divergence, malformed JSON ---

test_p1_5_toy_digests_unsealed_drift_and_tampered_canonical_json_denied if {
	unsealed_fit_drift := patched(good, "/fit/max_input_ts_ns", cp.fit_end_ns - 1)
	unsealed_holdout_drift := patched(good, "/holdout/max_input_ts_ns", cp.wall_ns - 1)
	tampered_raw := patched(good, "/fit_canonical_json", concat("", [good.fit_canonical_json, " "]))
	malformed_raw := patched(good, "/fit_canonical_json", "{not-valid-json")

	# Raw UTF-8 non-ASCII in canonical JSON diverges from Python ensure_ascii=True.
	raw_utf8_cafe := replace(good.fit_canonical_json, `"study_id":"prewall_causal_promotion_policy_v2"`, `"study_id":"café"`)
	raw_utf8_sha := crypto.sha256(raw_utf8_cafe)
	raw_utf8_fit := object.union(patched(good.fit, "/study_id", "café"), {"manifest_sha256": raw_utf8_sha})
	raw_utf8_doc := json.patch(good, [
		{"op": "replace", "path": "/fit", "value": raw_utf8_fit},
		{"op": "replace", "path": "/fit_canonical_json", "value": raw_utf8_cafe},
		{"op": "replace", "path": "/admission/manifest_seals/fit/verified_canonical_sha256", "value": raw_utf8_sha},
	])

	# Go json.marshal HTML-escaped \u0026 diverges from Python provenance.py.
	go_rd := replace(good.fit_canonical_json, `"study_id":"prewall_causal_promotion_policy_v2"`, `"study_id":"R\u0026D"`)
	go_rd_sha := crypto.sha256(go_rd)
	go_rd_fit := object.union(patched(good.fit, "/study_id", "R&D"), {"manifest_sha256": go_rd_sha})
	go_rd_doc := json.patch(good, [
		{"op": "replace", "path": "/fit", "value": go_rd_fit},
		{"op": "replace", "path": "/fit_canonical_json", "value": go_rd},
		{"op": "replace", "path": "/admission/manifest_seals/fit/verified_canonical_sha256", "value": go_rd_sha},
	])
	toy_fit := json.patch(good, [
		{"op": "replace", "path": "/fit/manifest_sha256", "value": "f"},
		{"op": "replace", "path": "/fit/prereg_sha256", "value": "p"},
		{"op": "replace", "path": "/admission/manifest_seals/fit/verified_canonical_sha256", "value": "f"},
	])
	bad_schema := patched(good, "/admission/manifest_seals/fit/schema_draft_2020_12_valid", false)
	bad_prov := patched(good, "/admission/manifest_seals/holdout/provenance_v2_validated", false)
	cases := [unsealed_fit_drift, unsealed_holdout_drift, tampered_raw, malformed_raw, raw_utf8_doc, go_rd_doc, toy_fit, bad_schema, bad_prov]
	every c in cases {
		not admitted(c)
		"canonical seals: invalid SHA-256 digests, Draft 2020-12 validity, or seal mismatch" in denies(c)
	}
}

# --- P1-6 & P1-7: SPA arm binding & FIT==HOLDOUT==PAPER strategy identity ---

test_p1_6_spa_arms_unbound_to_manifest_or_dropped_2x_cell_denied if {
	# Exact Codex counterexample: shrink BOTH admission arm arrays to ["primary"] while manifests keep 3 arms.
	both_shrunk := json.patch(good, [
		{"op": "replace", "path": "/admission/preregistered_spa_arms", "value": ["primary"]},
		{"op": "replace", "path": "/admission/declared_spa_arms", "value": ["primary"]},
	])
	dropped_declared := patched(good, "/admission/declared_spa_arms", ["other_winner", "primary"])

	# Exact Codex counterexample: remove other_winner.LONG from FIT 2x panel.
	dropped_2x_cell := reseal_pair(patched(good, "/fit/legs/other_winner/LONG/joint_spa_member_2x", false))
	cases := [both_shrunk, dropped_declared, dropped_2x_cell]
	every c in cases {
		not admitted(c)
		"SPA arm membership mismatch or selected strategy unbound" in denies(c)
	}
}

test_p1_7_holdout_identity_mismatch_and_combined_ineligible_denied if {
	mut_params := reseal_pair(patched(good, "/holdout/legs/primary/LONG/params_sha256", "7777777777777777777777777777777777777777777777777777777777777778"))
	mut_def := reseal_pair(patched(good, "/holdout/legs/primary/LONG/definition_id", "NewHypothesis"))
	mut_src := reseal_pair(patched(good, "/holdout/legs/primary/LONG/source_sha256", "6666666666666666666666666666666666666666666666666666666666666667"))
	every c in [mut_params, mut_def, mut_src] {
		not admitted(c)
		"selected strategy FIT and HOLDOUT identity mismatch (definition_id, params_sha256, source_sha256)" in denies(c)
	}

	comb_ineligible := reseal_pair(json.patch(good, [
		{"op": "replace", "path": "/holdout/legs/primary/COMBINED/promotion_eligible", "value": false},
		{"op": "replace", "path": "/holdout/legs/primary/COMBINED/joint_spa_member_2x", "value": false},
	]))
	not admitted(comb_ineligible)
	"holdout COMBINED: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(comb_ineligible)
}

test_p1_7_transferred_paper_receipts_and_placeholder_digests_denied if {
	# Switch selected strategy to other_winner while retaining primary's decision ledger and receipts.
	switched := json.patch(good, [
		{"op": "replace", "path": "/admission/kind", "value": "other_winner"},
		{"op": "replace", "path": "/admission/selected_strategy_id", "value": "other_winner"},
	])
	zero_ledger := patched(good, "/admission/prospective/decision_ledger_sha256", "0000000000000000000000000000000000000000000000000000000000000000")
	zero_receipt := patched(good, "/admission/prospective/receipt_bundle_sha256", "0000000000000000000000000000000000000000000000000000000000000000")
	cases := [switched, zero_ledger, zero_receipt]
	every c in cases {
		not admitted(c)
		"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(c)
	}
}

# --- P1-8: Verifiable per-split chronological CPCV evidence & purge/embargo ---

test_p1_8_noncausal_cpcv_splits_empty_splits_and_pbo_dates_denied if {
	future_to_past := patched(good, "/admission/cpcv_causality/splits/0", {
		"train_min_ts_ns": 1750000000000000000,
		"train_max_ts_ns": 1780000000000000000,
		"test_min_ts_ns": 1710000000000000000,
		"test_max_ts_ns": 1740000000000000000,
	})
	short_purge_gap := patched(good, "/admission/cpcv_causality/splits/0", {
		"train_min_ts_ns": 1704067200000000000,
		"train_max_ts_ns": 1740000000000000000,
		"test_min_ts_ns": 1740000000000000001,
		"test_max_ts_ns": 1760000000000000000,
	})
	empty_splits := patched(good, "/admission/cpcv_causality/splits", [])
	low_pbo_dates := patched(good, "/admission/cpcv_causality/pbo_common_et_trade_dates", 47)
	non_chrono := patched(good, "/admission/cpcv_causality/chronological_train_strictly_before_test", false)
	cases := [future_to_past, short_purge_gap, empty_splits, low_pbo_dates, non_chrono]
	every c in cases {
		not admitted(c)
		"CPCV causality: verifiable per-split chronological decision-time training and ET PBO alignment required" in denies(c)
	}

	zero_embargo := reseal_pair(patched(good, "/fit/legs/primary/LONG/cpcv/embargo_min_ns", 0))
	not admitted(zero_embargo)
	"fit primary LONG: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns" in denies(zero_embargo)

	zero_purge := reseal_pair(patched(good, "/fit/legs/primary/SHORT/cpcv/purge_min_ns", 0))
	not admitted(zero_purge)
	"fit primary SHORT: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns" in denies(zero_purge)
}

# --- P1-9: Nested float-encoded integers (SHORT vs LONG zero memoization bleed) ---
# Each float-encoded integer runs in its own test rule so OPA does not memoize the
# test helper `denies(doc)` itself across numerically-equal patched input objects.

test_p1_9_short_purge_min_ns_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/cpcv/purge_min_ns", 900000000000.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout primary SHORT: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns" in d
}

test_p1_9_short_n_obs_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_1x/n_obs", 64.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

test_p1_9_short_bar_close_checked_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/causality_counts/bar_close/checked", 64.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

test_p1_9_short_sec_acceptance_violations_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/causality_counts/sec_acceptance/violations", 0.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

# --- P1-10: Clock & artifact/universe timestamp monotonicity ---

test_p1_10_future_generated_null_generated_future_eval_clock_and_stale_universe_denied if {
	future_gen := reseal_pair(patched(good, "/holdout/generated_at_ns", future_dec27_ns))
	not admitted(future_gen)
	"manifest structure, split_config, thresholds, or generated_at_ns invalid" in denies(future_gen)

	null_gen := reseal_pair(patched(good, "/holdout/generated_at_ns", null))
	not admitted(null_gen)
	"manifest structure, split_config, thresholds, or generated_at_ns invalid" in denies(null_gen)

	# Year-2100 caller clock (4102444800000000000) MUST fail against time.now_ns().
	year2100 := json.patch(good, [
		{"op": "replace", "path": "/admission/evaluation_utc_ns", "value": 4102444800000000000},
		{"op": "replace", "path": "/admission/prospective/last_decision_ts_ns", "value": 4102444799999999999},
	])
	not admitted(year2100)
	"evaluation clock missing, non-integer, pre-wall, or in the future" in denies(year2100)

	one_ns_future_eval := patched(good, "/admission/evaluation_utc_ns", eval_utc_ns + 1)
	not admitted(one_ns_future_eval)
	"evaluation clock missing, non-integer, pre-wall, or in the future" in denies(one_ns_future_eval)

	# FIT max input/label moved back 1 day while universe_selected_at_ns stays at Oct 1.
	stale_univ := reseal_pair(json.patch(good, [
		{"op": "replace", "path": "/fit/max_input_ts_ns", "value": cp.fit_end_ns - 86400000000000},
		{"op": "replace", "path": "/fit/max_label_end_ns", "value": cp.fit_end_ns - 86400000000000},
	]))
	not admitted(stale_univ)
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows" in denies(stale_univ)
}

# --- P1-11: Strict ats_weekly_role allowlist ---

test_p1_11_ats_weekly_role_strict_allowlist_denied if {
	bad_roles := ["trigger", "trigger ", "TRIGGER", "unknown", "", null]
	every r in bad_roles {
		doc := patched(good, "/admission/ats_weekly_role", r)
		not admitted(doc)
		"FINRA files are not first-seen vintages or weekly ATS role not allowlisted" in denies(doc)
	}
}

# --- Review 06 P1-6 four explicit counterexamples + P2-2 unconflated boundaries ---

test_p1_6_counterexample_1_fit_max_label_end_null_denied if {
	doc_resealed := reseal_pair(patched(good, "/fit/max_label_end_ns", null))
	not admitted(doc_resealed)
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows" in denies(doc_resealed)

	doc_raw := patched(good, "/fit/max_label_end_ns", null)
	not admitted(doc_raw)
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows" in denies(doc_raw)
}

test_p1_6_counterexample_2_holdout_max_input_past_wall_denied if {
	doc_resealed := reseal_pair(patched(good, "/holdout/max_input_ts_ns", 1792108800000000000))
	not admitted(doc_resealed)
	"holdout: custody boundary, hash chain, or timestamp bounds invalid" in denies(doc_resealed)

	doc_raw := patched(good, "/holdout/max_input_ts_ns", 1792108800000000000)
	not admitted(doc_raw)
	"holdout: custody boundary, hash chain, or timestamp bounds invalid" in denies(doc_raw)
}

test_p1_6_counterexample_3_prospective_long_trades_string_zero_denied if {
	doc := patched(good, "/admission/prospective/long_trades", "0")
	not admitted(doc)
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(doc)
}

test_p1_6_counterexample_4_delisted_coverage_unknown_denied if {
	doc := patched(good, "/admission/delisted_coverage", "unknown")
	not admitted(doc)
	"delisted availability or backtest universe delisted coverage invalid or below floor" in denies(doc)
}

test_p1_6_float_fractional_trades_and_string_ratio_denied if {
	float_trades := patched(good, "/admission/prospective/long_trades", 48.5)
	not cp.admit with input as float_trades with time.now_ns as eval_utc_ns
	d1 := cp.deny with input as float_trades with time.now_ns as eval_utc_ns
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in d1

	str_ratio := patched(good, "/admission/delisted_coverage/vendor_delisted_availability_ratio", "unknown")
	not cp.admit with input as str_ratio with time.now_ns as eval_utc_ns
	d2 := cp.deny with input as str_ratio with time.now_ns as eval_utc_ns
	"delisted availability or backtest universe delisted coverage invalid or below floor" in d2
}

test_p1_6_float_zero_rows_accessed_denied if {
	doc := reseal_pair(patched(good, "/fit/post_wall_rows_accessed", 0.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows" in d
}

test_p1_6_float_exact_prospective_long_trades_denied if {
	doc := patched(good, "/admission/prospective/long_trades", 48.0)
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in d
}

test_p2_2_last_decision_one_ns_past_evaluation_clock_denied if {
	# Unconflated boundary test: first_decision_ts_ns < last_decision_ts_ns == eval_utc_ns + 1.
	doc := patched(good, "/admission/prospective/last_decision_ts_ns", eval_utc_ns + 1)
	not admitted(doc)
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(doc)
}

test_p2_2_future_first_and_last_decision_denied if {
	# Unconflated future-date control: first == last == future_dec27_ns (> eval_utc_ns).
	doc := json.patch(good, [
		{"op": "replace", "path": "/admission/prospective/first_decision_ts_ns", "value": future_dec27_ns},
		{"op": "replace", "path": "/admission/prospective/last_decision_ts_ns", "value": future_dec27_ns},
	])
	not admitted(doc)
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(doc)
}

# --- Delisted separation & safety invariants ---

test_p2_2_vendor_pilot_pass_with_zero_universe_delisted_coverage_denied if {
	doc := patched(good, "/admission/delisted_coverage/backtest_universe_delisted_coverage_ratio", 0.0)
	not admitted(doc)
	"delisted availability or backtest universe delisted coverage invalid or below floor" in denies(doc)
}

test_p2_2_vendor_availability_below_floor_denied if {
	doc := patched(good, "/admission/delisted_coverage/vendor_delisted_availability_ratio", 0.94)
	not admitted(doc)
	"delisted availability or backtest universe delisted coverage invalid or below floor" in denies(doc)
}

test_safety_and_governance_invariants_denied if {
	cases := [
		patched(good, "/admission/risk_kernel_sha256", "0000000000000000000000000000000000000000000000000000000000000000"),
		patched(good, "/admission/live_execution_enabled", true),
		patched(good, "/admission/target_lane", "live"),
		patched(good, "/admission/finra_vintage", "updated"),
		patched(good, "/admission/corporate_actions_key", "ex-date"),
		patched(good, "/admission/owner_confirmed_out_of_band", false),
	]
	every c in cases {
		not admitted(c)
		count(denies(c)) == 1
	}
}
