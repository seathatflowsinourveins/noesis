package causal_promotion_test

import data.causal_promotion as cp
import rego.v1

git_commit_hex := "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"

dataset_sha := "123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0"

catalog_sha := "23456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef01"

cost_sha := "2ad12336aa1df63379bb1748bc91bc0c45e7e0a3bc2279856c77f06f401e1beb"

universe_sha := "3456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef012"

ledger_entries_sha := "456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123"

broker_receipts_sha := "56789abcdef0123456789abcdef0123456789abcdef0123456789abcdef01234"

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

first_dec_ns := 1793629800000000000

last_dec_ns := 1798058700000000000

spa_arms := ["loser_arm", "other_winner", "primary"]

canonical_thresholds := {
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
}

make_leg_ids(prefix, src_sha, params_sha) := {
	"LONG": {
		"definition_id": sprintf("%s_long_v2", [prefix]),
		"params_sha256": params_sha,
		"source_sha256": src_sha,
	},
	"SHORT": {
		"definition_id": sprintf("%s_short_v2", [prefix]),
		"params_sha256": params_sha,
		"source_sha256": src_sha,
	},
	"COMBINED": {
		"definition_id": sprintf("%s_combined_v2", [prefix]),
		"params_sha256": params_sha,
		"source_sha256": src_sha,
	},
}

primary_leg_identities := make_leg_ids("h110_mtf_parity", primary_src_sha, primary_params_sha)

other_leg_identities := make_leg_ids("h115_orb_vwap", other_src_sha, other_params_sha)

loser_leg_identities := make_leg_ids("h119_loser_arm", loser_src_sha, loser_params_sha)

prereg_doc := {
	"arms": {
		"primary": primary_leg_identities,
		"other_winner": other_leg_identities,
		"loser_arm": loser_leg_identities,
	},
	"thresholds": canonical_thresholds,
}

prereg_sha := crypto.sha256(cp.python_canonical_ascii_json(prereg_doc))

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

canonical_json_of(m) := cp.python_canonical_ascii_json(object.remove(m, ["manifest_sha256"]))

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
	"thresholds": canonical_thresholds,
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

make_prospective(strat_id, leg_ids, p_sha, entries_sha, receipts_sha) := object.union(base_p, {"receipt_lineage_sha256": cp.prospective_lineage_sha256(base_p)}) if {
	dlm := {
		"selected_strategy_id": strat_id,
		"prereg_sha256": p_sha,
		"leg_identities": leg_ids,
		"ledger_entries_sha256": entries_sha,
	}
	ledger_digest := crypto.sha256(cp.python_canonical_ascii_json(dlm))
	rbm := {
		"selected_strategy_id": strat_id,
		"prereg_sha256": p_sha,
		"leg_identities": leg_ids,
		"decision_ledger_sha256": ledger_digest,
		"broker_receipts_sha256": receipts_sha,
	}
	receipt_digest := crypto.sha256(cp.python_canonical_ascii_json(rbm))
	base_p := {
		"selected_strategy_id": strat_id,
		"leg_identities": leg_ids,
		"prereg_registered_ns": prereg_reg_ns,
		"first_decision_ts_ns": first_dec_ns,
		"last_decision_ts_ns": last_dec_ns,
		"prereg_sha256": p_sha,
		"decision_ledger_manifest": dlm,
		"decision_ledger_sha256": ledger_digest,
		"receipt_bundle_manifest": rbm,
		"receipt_bundle_sha256": receipt_digest,
		"long_trades": 48,
		"short_trades": 48,
		"all_six_gates_passed": true,
		"excess_return_mean_positive": true,
		"unbound_rows_excluded": true,
	}
}

# 56 genuinely distinct chronological FIT splits matching observed_splits=56,
# each with a 1-hour purge gap (> 15m horizon/purge) and strictly inside FIT <= 2026-10-01.
make_chronological_split(i) := {
	"fold_id": i,
	"train_min_ts_ns": cp.fit_start_ns,
	"train_max_ts_ns": 1730000000000000000 + (i * 86400000000000),
	"test_min_ts_ns": (1730000000000000000 + (i * 86400000000000)) + 3600000000000,
	"test_max_ts_ns": (1730000000000000000 + (i * 86400000000000)) + 86400000000000,
}

chronological_cpcv_splits := [make_chronological_split(i) | some i in numbers.range(0, 55)]

sealed_october_custody := {
	"mode": cp.sealed_october_custody_mode,
	"new_october_reads": 0,
	"derivative_october_testing": false,
}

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
	"preregistration_doc": prereg_doc,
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
	"prospective": make_prospective("primary", primary_leg_identities, prereg_sha, ledger_entries_sha, broker_receipts_sha),
	"owner_confirmed_out_of_band": true,
}

good := {
	"fit": fit_manifest,
	"holdout": holdout_manifest,
	"fit_canonical_json": canonical_json_of(fit_manifest),
	"holdout_canonical_json": canonical_json_of(holdout_manifest),
	"admission": base_admission(fit_manifest, holdout_manifest, sealed_october_custody),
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
	out := {
		"fit": f,
		"holdout": h,
		"fit_canonical_json": f_raw_json,
		"holdout_canonical_json": h_raw_json,
		"admission": adm,
	}
}

patched(doc, path, value) := json.patch(doc, [{"op": "replace", "path": path, "value": value}])

# --- Positive tests ---

test_sealed_october_admits if {
	admitted(good)
	denies(good) == set()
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

test_p1_03_and_p2_01_ampersand_angle_slash_study_and_strategy_ids_admit if {
	# Printable ASCII with &, <, >, / matches Python json.dumps(..., ensure_ascii=True) byte-for-byte.
	special_study := reseal_pair(patched(good, "/fit/study_id", "R&D <alpha> / beta"))
	admitted(special_study)
	denies(special_study) == set()

	every sid in ["R&D", "A<B>", "A/B"] {
		new_arms := {
			sid: primary_leg_identities,
			"other_winner": other_leg_identities,
			"loser_arm": loser_leg_identities,
		}
		new_pd := {"arms": new_arms, "thresholds": canonical_thresholds}
		new_psha := crypto.sha256(cp.python_canonical_ascii_json(new_pd))
		new_fit_legs := object.union(object.remove(good.fit.legs, ["primary"]), {sid: good.fit.legs.primary})
		new_holdout_legs := object.union(object.remove(good.holdout.legs, ["primary"]), {sid: good.holdout.legs.primary})
		new_fit := object.union(object.remove(good.fit, ["legs"]), {"legs": new_fit_legs, "prereg_sha256": new_psha})
		new_holdout := object.union(object.remove(good.holdout, ["legs"]), {"legs": new_holdout_legs, "prereg_sha256": new_psha})
		new_prosp := make_prospective(sid, primary_leg_identities, new_psha, ledger_entries_sha, broker_receipts_sha)
		new_adm := object.union(object.remove(good.admission, ["preregistration_doc", "prospective"]), {
			"kind": sid,
			"selected_strategy_id": sid,
			"preregistered_spa_arms": [sid, "loser_arm", "other_winner"],
			"declared_spa_arms": [sid, "loser_arm", "other_winner"],
			"preregistration_doc": new_pd,
			"prospective": new_prosp,
		})
		doc := reseal_pair(object.union(object.remove(good, ["fit", "holdout", "admission"]), {"fit": new_fit, "holdout": new_holdout, "admission": new_adm}))
		admitted(doc)
		denies(doc) == set()
	}
}

# --- P1-01 & P1-02: Forward-window supersession remains fail-closed ---

test_p1_01_and_p1_02_superseded_forward_window_unconditionally_denied if {
	fwd_mode := patched(good, "/admission/holdout_custody/mode", "superseded_forward_window")
	old_mode := patched(good, "/admission/holdout_custody/mode", "preserved_sealed_october")
	fwd_with_registry := object.union(fwd_mode, {"accepted_superseding_adrs": {"ADR-9999": {"adr_id": "ADR-9999", "status": "Accepted"}}})
	post_wall_rows := reseal_pair(patched(good, "/holdout/post_wall_rows_accessed", 1000))
	cases := [fwd_mode, old_mode, fwd_with_registry, post_wall_rows]
	every c in cases {
		not admitted(c)
		"holdout: custody boundary, hash chain, or timestamp bounds invalid" in denies(c)
	}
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
		"/admission/preregistration_doc",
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

# --- P1-03: Strict Python-canonical ASCII JSON preimage equality ---

test_p1_03_trailing_space_duplicate_key_preimage_float_and_non_ascii_denied if {
	# Trailing space EVEN WITH recomputed SHA-256 MUST deny!
	sp_raw := concat("", [good.holdout_canonical_json, " "])
	sp_sha := crypto.sha256(sp_raw)
	sp_doc := json.patch(good, [
		{"op": "replace", "path": "/holdout_canonical_json", "value": sp_raw},
		{"op": "replace", "path": "/holdout/manifest_sha256", "value": sp_sha},
		{"op": "replace", "path": "/admission/manifest_seals/holdout/verified_canonical_sha256", "value": sp_sha},
	])

	# Duplicate key in raw preimage EVEN WITH recomputed SHA-256 MUST deny!
	dup_raw := replace(good.holdout_canonical_json, `"live_execution_enabled":false`, `"live_execution_enabled":true,"live_execution_enabled":false`)
	dup_sha := crypto.sha256(dup_raw)
	dup_doc := json.patch(good, [
		{"op": "replace", "path": "/holdout_canonical_json", "value": dup_raw},
		{"op": "replace", "path": "/holdout/manifest_sha256", "value": dup_sha},
		{"op": "replace", "path": "/admission/manifest_seals/holdout/verified_canonical_sha256", "value": dup_sha},
	])

	# Float-encoded n_obs in raw preimage EVEN WITH recomputed SHA-256 MUST deny!
	flt_raw := replace(good.holdout_canonical_json, `"n_obs":64`, `"n_obs":64.0`)
	flt_sha := crypto.sha256(flt_raw)
	flt_doc := json.patch(good, [
		{"op": "replace", "path": "/holdout_canonical_json", "value": flt_raw},
		{"op": "replace", "path": "/holdout/manifest_sha256", "value": flt_sha},
		{"op": "replace", "path": "/admission/manifest_seals/holdout/verified_canonical_sha256", "value": flt_sha},
	])

	# Non-ASCII "café" rejected cleanly by printable-ASCII canonical rule (zero Python/OPA divergence).
	cafe_raw := replace(good.fit_canonical_json, `"study_id":"prewall_causal_promotion_policy_v2"`, `"study_id":"caf\u00e9"`)
	cafe_sha := crypto.sha256(cafe_raw)
	cafe_fit := object.union(patched(good.fit, "/study_id", "café"), {"manifest_sha256": cafe_sha})
	cafe_doc := json.patch(good, [
		{"op": "replace", "path": "/fit", "value": cafe_fit},
		{"op": "replace", "path": "/fit_canonical_json", "value": cafe_raw},
		{"op": "replace", "path": "/admission/manifest_seals/fit/verified_canonical_sha256", "value": cafe_sha},
	])

	# Unsealed -1ns drift & toy digests & bad Draft 2020-12 flags MUST deny.
	unsealed_fit := patched(good, "/fit/max_input_ts_ns", cp.fit_end_ns - 1)
	toy_fit := json.patch(good, [
		{"op": "replace", "path": "/fit/manifest_sha256", "value": "f"},
		{"op": "replace", "path": "/admission/manifest_seals/fit/verified_canonical_sha256", "value": "f"},
	])
	bad_schema := patched(good, "/admission/manifest_seals/fit/schema_draft_2020_12_valid", false)

	cases := [sp_doc, dup_doc, flt_doc, cafe_doc, unsealed_fit, toy_fit, bad_schema]
	every c in cases {
		not admitted(c)
		"canonical seals: invalid SHA-256 digests, Draft 2020-12 validity, or noncanonical preimage" in denies(c)
	}
}

# --- P1-04: Exhaustive full-path strict integer checks (SHORT unsealed & resealed floats) ---

test_p1_04_short_observed_splits_float_unsealed_and_resealed_denied if {
	unsealed := patched(good, "/holdout/legs/primary/SHORT/cpcv/observed_splits", 56.0)
	not cp.admit with input as unsealed with time.now_ns as eval_utc_ns
	d := cp.deny with input as unsealed with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

test_p1_04_short_events_replayed_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/l1/events_replayed", 21400.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

test_p1_04_short_spa_reps_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_1x/spa_reps", 300.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

test_p1_04_short_hac_lags_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_2x/hac_lags", 3.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

test_p1_04_short_purge_min_ns_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/cpcv/purge_min_ns", 900000000000.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout primary SHORT: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns" in d
}

test_p1_04_short_n_obs_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_1x/n_obs", 64.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

test_p1_04_short_bar_close_checked_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/causality_counts/bar_close/checked", 64.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

test_p1_04_short_sec_acceptance_violations_float_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/causality_counts/sec_acceptance/violations", 0.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in d
}

# --- P1-05: Complete, distinct chronological CPCV splits across ALL arms & legs ---

test_p1_05_incomplete_duplicate_noncausal_and_loser_arm_horizon_cpcv_denied if {
	# Only 1 chronological split when observed_splits == 56 MUST deny.
	only_one := patched(good, "/admission/cpcv_causality/splits", [chronological_cpcv_splits[0]])

	# 56 copies of 1 chronological split (even with distinct fold_ids!) MUST deny.
	copies_same_bounds := patched(good, "/admission/cpcv_causality/splits", [object.union(chronological_cpcv_splits[0], {"fold_id": i}) | some i in numbers.range(0, 55)])

	# Non-chronological future-to-past split MUST deny.
	future_to_past := patched(good, "/admission/cpcv_causality/splits/0", {
		"fold_id": 0,
		"train_min_ts_ns": 1750000000000000000,
		"train_max_ts_ns": 1780000000000000000,
		"test_min_ts_ns": 1710000000000000000,
		"test_max_ts_ns": 1740000000000000000,
	})

	# Non-selected loser_arm.SHORT with 2h purge & label_horizon > 1h split gap MUST deny!
	loser_2h := reseal_pair(json.patch(good, [
		{"op": "replace", "path": "/fit/legs/loser_arm/SHORT/cpcv/label_horizon_ns", "value": 7200000000000},
		{"op": "replace", "path": "/fit/legs/loser_arm/SHORT/cpcv/purge_min_ns", "value": 7200000000000},
		{"op": "replace", "path": "/fit/legs/loser_arm/SHORT/cpcv/embargo_min_ns", "value": 7200000000000},
	]))

	low_pbo_dates := patched(good, "/admission/cpcv_causality/pbo_common_et_trade_dates", 47)

	cases := [only_one, copies_same_bounds, future_to_past, loser_2h, low_pbo_dates]
	every c in cases {
		not admitted(c)
		"CPCV causality: complete distinct per-split chronological decision-time training and ET PBO alignment required" in denies(c)
	}
}

# --- P1-06: All-arm revision parity & preregistration SHA-256 content binding ---

test_p1_06_all_arm_substitution_zero_digest_and_dropped_loser_arm_denied if {
	# Replace other_winner.SHORT.source_sha256 with primary's source digest.
	sub_other := reseal_pair(patched(good, "/holdout/legs/other_winner/SHORT/source_sha256", primary_src_sha))

	# Set loser_arm.SHORT.params_sha256 to 64 zeroes.
	zero_loser := reseal_pair(patched(good, "/holdout/legs/loser_arm/SHORT/params_sha256", "0000000000000000000000000000000000000000000000000000000000000000"))

	# Drop loser_arm from BOTH manifests & BOTH admission arrays while retaining original prereg_sha256.
	drop_loser_both := reseal_pair(json.patch(good, [
		{"op": "remove", "path": "/fit/legs/loser_arm"},
		{"op": "remove", "path": "/holdout/legs/loser_arm"},
		{"op": "replace", "path": "/admission/preregistered_spa_arms", "value": ["other_winner", "primary"]},
		{"op": "replace", "path": "/admission/declared_spa_arms", "value": ["other_winner", "primary"]},
	]))

	# Drop loser_arm from preregistration_doc too — breaks crypto.sha256(pd) == fit.prereg_sha256!
	drop_loser_doc := json.remove(drop_loser_both, ["/admission/preregistration_doc/arms/loser_arm"])

	cases := [sub_other, zero_loser, drop_loser_both, drop_loser_doc]
	every c in cases {
		not admitted(c)
		"preregistration content binding or all-arm FIT/HOLDOUT revision identity mismatch" in denies(c)
	}
}

# --- P1-07: FIT == HOLDOUT threshold parity ---

test_p1_07_holdout_cannot_relax_fit_spa_alpha_denied if {
	relaxed := reseal_pair(json.patch(good, [
		{"op": "replace", "path": "/fit/thresholds/spa_alpha", "value": 0.02},
		{"op": "replace", "path": "/holdout/thresholds/spa_alpha", "value": 0.05},
		{"op": "replace", "path": "/holdout/joint_spa/2x/spa_p_upper", "value": 0.04},
	]))
	not admitted(relaxed)
	"manifest structure, split_config, thresholds, MTF lag, or generated_at_ns invalid" in denies(relaxed)
}

# --- P1-08 & P2-03: Unforgeable PAPER receipts & isolated placeholder-digest checks ---

test_p1_08_reused_paper_receipts_on_other_winner_denied if {
	# Switch kind, selected_strategy_id, prospective.selected_strategy_id, leg_identities to other_winner
	# AND recompute receipt_lineage_sha256 while preserving primary's decision_ledger_sha256 & receipt_bundle_sha256.
	sw_p := object.union(good.admission.prospective, {
		"selected_strategy_id": "other_winner",
		"leg_identities": other_leg_identities,
	})
	sw_p_rehashed := object.union(sw_p, {"receipt_lineage_sha256": cp.prospective_lineage_sha256(sw_p)})
	doc := json.patch(good, [
		{"op": "replace", "path": "/admission/kind", "value": "other_winner"},
		{"op": "replace", "path": "/admission/selected_strategy_id", "value": "other_winner"},
		{"op": "replace", "path": "/admission/prospective", "value": sw_p_rehashed},
	])
	not admitted(doc)
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(doc)
}

test_p2_03_isolated_placeholder_receipt_digests_with_valid_lineage_denied if {
	zeros := "0000000000000000000000000000000000000000000000000000000000000000"

	# Recompute decision_ledger_sha256, receipt_bundle_sha256, AND receipt_lineage_sha256
	# after putting 64 zeroes into ledger_entries_sha256 -> ONLY placeholder guard fires!
	p_zero_entries := make_prospective("primary", primary_leg_identities, prereg_sha, zeros, broker_receipts_sha)
	doc1 := patched(good, "/admission/prospective", p_zero_entries)
	not admitted(doc1)
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(doc1)

	p_zero_receipts := make_prospective("primary", primary_leg_identities, prereg_sha, ledger_entries_sha, zeros)
	doc2 := patched(good, "/admission/prospective", p_zero_receipts)
	not admitted(doc2)
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(doc2)
}

# --- P1-09, P1-10, P1-11: Full canonical provenance.py v2 parity ---

test_p1_09_gate1_contradictory_l1_receipts_denied if {
	bad_markout := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/l1/markout_bps", -21))
	not_submitted := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/l1/passive_order_submitted", false))
	engine_err := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/l1/replay_audit/order_outcomes/0/engine_error", true))
	cases := [bad_markout, not_submitted, engine_err]
	every c in cases {
		not admitted(c)
		"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(c)
	}
}

test_p1_10_strict_pbo_mintrl_hlz_and_oos_paths_denied if {
	pbo_eq_half := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_2x/pbo", 0.5))
	bad_mintrl := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_2x/min_trl_obs_ratio", 2))
	zero_oos := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/cpcv/observed_oos_paths", 0))
	every c in [pbo_eq_half, bad_mintrl, zero_oos] {
		not admitted(c)
		"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(c)
	}

	# hlz_t_hurdle = 0 (even synchronized across FIT, HOLDOUT, and preregistration_doc) MUST deny!
	zero_hlz_th := object.union(canonical_thresholds, {"hlz_t_hurdle": 0})
	zero_hlz_pd := object.union(prereg_doc, {"thresholds": zero_hlz_th})
	zero_hlz_psha := crypto.sha256(cp.python_canonical_ascii_json(zero_hlz_pd))
	zero_hlz_doc := reseal_pair(json.patch(good, [
		{"op": "replace", "path": "/fit/thresholds", "value": zero_hlz_th},
		{"op": "replace", "path": "/holdout/thresholds", "value": zero_hlz_th},
		{"op": "replace", "path": "/fit/prereg_sha256", "value": zero_hlz_psha},
		{"op": "replace", "path": "/holdout/prereg_sha256", "value": zero_hlz_psha},
		{"op": "replace", "path": "/admission/preregistration_doc", "value": zero_hlz_pd},
		{"op": "replace", "path": "/admission/prospective", "value": make_prospective("primary", primary_leg_identities, zero_hlz_psha, ledger_entries_sha, broker_receipts_sha)},
	]))
	not admitted(zero_hlz_doc)
	"manifest structure, split_config, thresholds, MTF lag, or generated_at_ns invalid" in denies(zero_hlz_doc)
}

test_p1_11_protective_exit_reserve_trigger_coverage_and_mtf_lag_denied if {
	zero_reserve := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/risk_invariants/protective_exit_rate_reserve_pct", "0.0000"))
	not admitted(zero_reserve)
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(zero_reserve)

	unscored_triggers := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/all_triggers_scored", false))
	not admitted(unscored_triggers)
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(unscored_triggers)

	neg_mtf := reseal_pair(patched(good, "/holdout/mtf_asof_lag_ns", -1))
	not admitted(neg_mtf)
	"manifest structure, split_config, thresholds, MTF lag, or generated_at_ns invalid" in denies(neg_mtf)
}

# --- Holdout refitting, SEC clock, direct manifest fields, clocks, FINRA, P1-6, delisted, safety ---

test_holdout_refit_all_strategies_and_legs_denied if {
	cases := [
		reseal_pair(patched(good, "/holdout/legs/primary/LONG/cpcv/refit_per_fold", true)),
		reseal_pair(patched(good, "/holdout/legs/primary/COMBINED/cpcv/refit_per_fold", true)),
		reseal_pair(patched(good, "/holdout/legs/other_winner/LONG/cpcv/refit_per_fold", true)),
		reseal_pair(patched(good, "/holdout/legs/primary/LONG/cpcv/params_fitted", ["threshold_z"])),
	]
	every c in cases {
		not admitted(c)
		some msg in denies(c)
		contains(msg, "CPCV must not refit per fold or record params_fitted outside FIT <= 2026-10-01")
	}
}

test_sec_clock_post_decision_and_s3mef_raw_acceptance_denied if {
	after_last := json.patch(good, [
		{"op": "replace", "path": "/admission/sec_clock/accepted_ts_ns", "value": last_dec_ns + 1},
		{"op": "replace", "path": "/admission/sec_clock/observed_public_ts_ns", "value": (last_dec_ns + 1) + sec_lag_ns},
		{"op": "replace", "path": "/admission/sec_clock/decision_ts_ns", "value": (last_dec_ns + 1) + sec_lag_ns},
	])
	s3mef_raw := patched(good, "/admission/sec_clock/events/1/known_at_ns", sec_accepted_ns + 60000000000)
	bare_acc := patched(good, "/admission/sec_clock/clock_mode", "acceptance")
	cases := [after_last, s3mef_raw, bare_acc, patched(good, "/admission/sec_clock/events", [])]
	every c in cases {
		not admitted(c)
		"SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance" in denies(c)
	}
}

test_direct_manifest_split_config_universe_bar_close_dsr_and_2x_cost_denied if {
	no_split := reseal_pair(json.remove(good, ["/fit/split_config"]))
	bad_tuning := reseal_pair(patched(good, "/fit/split_config/tuning_window", "2024-01-01..2026-10-15"))
	oct2_univ := reseal_pair(patched(good, "/holdout/universe_selected_at_ns", cp.holdout_start_ns))
	every c in [no_split, bad_tuning, oct2_univ] {
		not admitted(c)
		"manifest structure, split_config, thresholds, MTF lag, or generated_at_ns invalid" in denies(c)
	}

	bar_zero := reseal_pair(patched(good, "/fit/legs/primary/LONG/causality_counts/bar_close/checked", 0))
	not admitted(bar_zero)
	"fit LONG: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(bar_zero)

	dsr_zero := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_2x/dsr", 0.0))
	not admitted(dsr_zero)
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(dsr_zero)

	wrong_2x := reseal_pair(patched(good, "/holdout/legs/primary/SHORT/falsification_2x/cost_bps_per_side", "4.00"))
	not admitted(wrong_2x)
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(wrong_2x)
}

test_clocks_and_ats_allowlist_denied if {
	future_gen := reseal_pair(patched(good, "/holdout/generated_at_ns", future_dec27_ns))
	null_gen := reseal_pair(patched(good, "/holdout/generated_at_ns", null))
	every c in [future_gen, null_gen] {
		not admitted(c)
		"manifest structure, split_config, thresholds, MTF lag, or generated_at_ns invalid" in denies(c)
	}

	year2100 := json.patch(good, [
		{"op": "replace", "path": "/admission/evaluation_utc_ns", "value": 4102444800000000000},
		{"op": "replace", "path": "/admission/prospective/last_decision_ts_ns", "value": 4102444799999999999},
	])
	not admitted(year2100)
	"evaluation clock missing, non-integer, pre-wall, or in the future" in denies(year2100)

	stale_univ := reseal_pair(json.patch(good, [
		{"op": "replace", "path": "/fit/max_input_ts_ns", "value": cp.fit_end_ns - 86400000000000},
		{"op": "replace", "path": "/fit/max_label_end_ns", "value": cp.fit_end_ns - 86400000000000},
	]))
	not admitted(stale_univ)
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows" in denies(stale_univ)

	every r in ["trigger", "trigger ", "TRIGGER", "unknown", "", null] {
		doc := patched(good, "/admission/ats_weekly_role", r)
		not admitted(doc)
		"FINRA files are not first-seen vintages or weekly ATS role not allowlisted" in denies(doc)
	}
}

test_review06_four_typed_counterexamples_and_unconflated_clock_boundaries_denied if {
	c1 := reseal_pair(patched(good, "/fit/max_label_end_ns", null))
	not admitted(c1)
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows" in denies(c1)

	c2 := reseal_pair(patched(good, "/holdout/max_input_ts_ns", 1792108800000000000))
	not admitted(c2)
	"holdout: custody boundary, hash chain, or timestamp bounds invalid" in denies(c2)

	c3 := patched(good, "/admission/prospective/long_trades", "0")
	not admitted(c3)
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(c3)

	c4 := patched(good, "/admission/delisted_coverage", "unknown")
	not admitted(c4)
	"delisted availability or backtest universe delisted coverage invalid or below floor" in denies(c4)

	last_plus_1 := patched(good, "/admission/prospective/last_decision_ts_ns", eval_utc_ns + 1)
	not admitted(last_plus_1)
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in denies(last_plus_1)
}

test_float_zero_rows_and_exact_prospective_trades_denied if {
	doc := reseal_pair(patched(good, "/fit/post_wall_rows_accessed", 0.0))
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows" in d
}

test_float_exact_prospective_long_trades_denied if {
	doc := patched(good, "/admission/prospective/long_trades", 48.0)
	not cp.admit with input as doc with time.now_ns as eval_utc_ns
	d := cp.deny with input as doc with time.now_ns as eval_utc_ns
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete" in d
}

test_delisted_and_safety_invariants_denied if {
	cases := [
		patched(good, "/admission/delisted_coverage/backtest_universe_delisted_coverage_ratio", 0.0),
		patched(good, "/admission/delisted_coverage/vendor_delisted_availability_ratio", 0.94),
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
