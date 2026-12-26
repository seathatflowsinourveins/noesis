package causal_promotion_test

import data.causal_promotion as cp
import rego.v1

prereg_sha := "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

dataset_sha := "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"

cost_sha := "2ad12336aa1df63379bb1748bc91bc0c45e7e0a3bc2279856c77f06f401e1beb"

universe_sha := "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"

ledger_sha := "1111111111111111111111111111111111111111111111111111111111111111"

receipt_sha := "2222222222222222222222222222222222222222222222222222222222222222"

custodian_a_sha := "3333333333333333333333333333333333333333333333333333333333333333"

custodian_b_sha := "4444444444444444444444444444444444444444444444444444444444444444"

eval_utc_ns := 1798315200000000000

future_dec27_ns := 1798400000000000000

sec_accepted_ns := 1790863200000000000

sec_lag_ns := 90000000000

sec_observed_ns := 1790863290000000000

prereg_reg_ns := 1792503000000000000

first_dec_ns := 1793629800000000000

last_dec_ns := 1798058700000000000

forward_start_ns := 1792589400000000000

forward_end_ns := 1795208400000000000

spa_arms := ["arm_a", "arm_b", "arm_c", "arm_d", "breakout", "loser_arm"]

denies(doc) := d if {
	d := cp.deny with input as doc
}

admitted(doc) if {
	cp.admit with input as doc
}

make_leg(refit_flag) := {
	"promotion_eligible": true,
	"joint_spa_member_1x": true,
	"joint_spa_member_2x": true,
	"gates": {"all_passed": true},
	"shadow": {"harmful_shift_detected": false},
	"causality_counts": {
		"bar_close": {"checked": 64, "unchecked": 0, "violations": 0},
		"finra_t1_lag": {"checked": 64, "unchecked": 0, "violations": 0},
		"sec_acceptance": {"checked": 12, "unchecked": 0, "violations": 0},
	},
	"cpcv": {
		"refit_per_fold": refit_flag,
		"label_horizon_ns": 900000000000,
		"purge_min_ns": 900000000000,
		"embargo_min_ns": 900000000000,
	},
	"falsification_1x": {
		"n_obs": 64,
		"sharpe": 0.42,
		"spa_p_upper": 0.012,
		"hac_t_minus_hlz_hurdle": 0.35,
	},
	"falsification_2x": {
		"n_obs": 64,
		"sharpe": 0.28,
		"spa_p_upper": 0.021,
		"hac_t_minus_hlz_hurdle": 0.14,
	},
}

make_legs(refit_flag) := {
	"breakout": {
		"LONG": make_leg(refit_flag),
		"SHORT": make_leg(refit_flag),
		"COMBINED": make_leg(refit_flag),
	},
	"other_winner": {
		"LONG": make_leg(refit_flag),
		"SHORT": make_leg(refit_flag),
		"COMBINED": make_leg(refit_flag),
	},
}

seal_manifest(m) := object.union(m, {"manifest_sha256": cp.canonical_manifest_sha256(m)})

manifest_common(refit_flag) := {
	"schema_version": cp.v2_manifest_schema,
	"risk_kernel_sha256": cp.risk_sha,
	"prereg_sha256": prereg_sha,
	"dataset_digest": dataset_sha,
	"cost_table_sha256": cost_sha,
	"universe_sha256": universe_sha,
	"universe_selected_at_ns": cp.fit_end_ns,
	"synthetic": false,
	"live_execution_enabled": false,
	"promotion_eligible": true,
	"thresholds": {"spa_alpha": 0.05},
	"joint_spa": {
		"1x": {"spa_n_dates": 40, "spa_p_upper": 0.015},
		"2x": {"spa_n_dates": 40, "spa_p_upper": 0.024},
	},
	"legs": make_legs(refit_flag),
}

fit_manifest := seal_manifest(object.union(manifest_common(true), {
	"window": "FIT",
	"parent_manifest_sha256": null,
	"holdout_rows_accessed": 0,
	"post_wall_rows_accessed": 0,
	"max_input_ts_ns": cp.fit_end_ns,
	"max_label_end_ns": cp.fit_end_ns,
}))

holdout_manifest := seal_manifest(object.union(manifest_common(false), {
	"window": "HOLDOUT",
	"parent_manifest_sha256": fit_manifest.manifest_sha256,
	"holdout_rows_accessed": 128,
	"post_wall_rows_accessed": 0,
	"max_input_ts_ns": cp.wall_ns,
	"max_label_end_ns": cp.wall_ns,
}))

forward_manifest := seal_manifest(object.union(manifest_common(false), {
	"schema_version": "tier0.forward-eval-manifest.v1",
	"window": "FORWARD_EVAL",
	"parent_manifest_sha256": fit_manifest.manifest_sha256,
	"holdout_rows_accessed": 0,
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

base_admission(f, h, custody) := {
	"evaluation_utc_ns": eval_utc_ns,
	"kind": "breakout",
	"selected_strategy_id": "breakout",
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
		"accepted_ts_ns": sec_accepted_ns,
		"dissemination_lag_ns": sec_lag_ns,
		"observed_public_ts_ns": sec_observed_ns,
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
	},
	"prospective": {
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
	},
	"owner_confirmed_out_of_band": true,
}

preserved_custody := {
	"mode": "preserved_sealed_october",
	"new_october_reads": 0,
	"derivative_october_testing": false,
}

superseded_custody := {
	"mode": "superseded_forward_window",
	"superseding_adr_id": "ADR-0099",
	"superseding_adr_status": "accepted",
	"new_october_reads": 0,
	"derivative_october_testing": false,
	"dual_custodian_signoff": [
		{
			"custodian_id": "noesis-owner",
			"signed_at_ns": 1798300000000000000,
			"attestation_sha256": custodian_a_sha,
		},
		{
			"custodian_id": "independent-sentinel",
			"signed_at_ns": 1798305000000000000,
			"attestation_sha256": custodian_b_sha,
		},
	],
}

good := {
	"fit": fit_manifest,
	"holdout": holdout_manifest,
	"admission": base_admission(fit_manifest, holdout_manifest, preserved_custody),
}

good_superseded_forward := {
	"fit": fit_manifest,
	"holdout": forward_manifest,
	"admission": base_admission(fit_manifest, forward_manifest, superseded_custody),
}

reseal_pair(doc) := out if {
	f := seal_manifest(doc.fit)
	h_raw := object.union(doc.holdout, {"parent_manifest_sha256": f.manifest_sha256})
	h := seal_manifest(h_raw)
	seals := {
		"fit": object.union(doc.admission.manifest_seals.fit, {"verified_canonical_sha256": f.manifest_sha256}),
		"holdout": object.union(doc.admission.manifest_seals.holdout, {"verified_canonical_sha256": h.manifest_sha256}),
	}
	adm := object.union(doc.admission, {"manifest_seals": seals})
	out := {"fit": f, "holdout": h, "admission": adm}
}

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

# --- Empty / missing input ---

test_empty_input_denied if {
	not admitted({})
	count(denies({})) == count(cp.required)
}

test_missing_required_fields_denied if {
	paths := [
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

# --- P1-1: Zero holdout leakage & sealed October custody ---

test_p1_1_holdout_refit_per_fold_true_denied if {
	doc := reseal_pair(patched(good, "/holdout/legs/breakout/LONG/cpcv/refit_per_fold", true))
	not admitted(doc)
	"holdout LONG: CPCV must not refit per fold outside FIT <= 2026-10-01" in denies(doc)
}

test_p1_1_fit_refit_per_fold_false_denied if {
	doc := reseal_pair(patched(good, "/fit/legs/breakout/LONG/cpcv/refit_per_fold", false))
	not admitted(doc)
	"fit LONG: CPCV must refit per fold inside FIT <= 2026-10-01" in denies(doc)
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

test_p1_1_superseded_forward_invalid_governance_or_overlap_denied if {
	dup_custodians := [
		{
			"custodian_id": "noesis-owner",
			"signed_at_ns": 1798300000000000000,
			"attestation_sha256": custodian_a_sha,
		},
		{
			"custodian_id": "noesis-owner",
			"signed_at_ns": 1798305000000000000,
			"attestation_sha256": custodian_b_sha,
		},
	]
	cases := [
		reseal_pair(patched(good_superseded_forward, "/holdout/window_start_ns", cp.wall_ns)),
		reseal_pair(patched(good_superseded_forward, "/holdout/holdout_rows_accessed", 1)),
		patched(good_superseded_forward, "/admission/holdout_custody/superseding_adr_status", "proposed"),
		patched(good_superseded_forward, "/admission/holdout_custody/dual_custodian_signoff", dup_custodians),
		patched(good_superseded_forward, "/admission/holdout_custody/dual_custodian_signoff", [dup_custodians[0]]),
	]
	every c in cases {
		not admitted(c)
		"holdout: custody boundary, hash chain, or timestamp bounds invalid" in denies(c)
	}
}

# --- P1-2: SEC observed dissemination clock ---

test_p1_2_sec_bare_acceptance_and_lag_violations_denied if {
	cases := [
		patched(good, "/admission/sec_clock/clock_mode", "acceptance"),
		patched(good, "/admission/sec_clock/clock_mode", "reg-s-t-13a2-next-business-day"),
		patched(good, "/admission/sec_clock/dissemination_lag_ns", 0),
		patched(good, "/admission/sec_clock/observed_public_ts_ns", sec_accepted_ns + 1000000000),
		patched(good, "/admission/sec_clock/mef_and_pos_462b_exceptions_handled", false),
		patched(good, "/admission/sec_clock/raw_acceptance_as_public_forbidden", false),
		patched(good, "/admission/sec_clock/zero_pre_dissemination_reads", false),
	]
	every c in cases {
		not admitted(c)
		"SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance" in denies(c)
	}
}

# --- P1-3: Canonical seal verification ---

test_p1_3_toy_digests_and_unsealed_1ns_drift_denied if {
	unsealed_fit_drift := patched(good, "/fit/max_input_ts_ns", cp.fit_end_ns - 1)
	unsealed_holdout_drift := patched(good, "/holdout/max_input_ts_ns", cp.wall_ns - 1)
	toy_fit := json.patch(good, [
		{"op": "replace", "path": "/fit/manifest_sha256", "value": "f"},
		{"op": "replace", "path": "/fit/prereg_sha256", "value": "p"},
		{"op": "replace", "path": "/admission/manifest_seals/fit/verified_canonical_sha256", "value": "f"},
	])
	bad_schema := patched(good, "/admission/manifest_seals/fit/schema_draft_2020_12_valid", false)
	bad_prov := patched(good, "/admission/manifest_seals/holdout/provenance_v2_validated", false)
	cases := [unsealed_fit_drift, unsealed_holdout_drift, toy_fit, bad_schema, bad_prov]
	every c in cases {
		not admitted(c)
		"canonical seals: invalid SHA-256 digests, Draft 2020-12 validity, or seal mismatch" in denies(c)
	}
}

# --- P1-4: Selected strategy & SPA arm membership ---

test_p1_4_dropped_or_substituted_spa_arm_denied if {
	dropped := ["arm_a", "arm_b", "arm_c", "arm_d", "breakout"]
	substituted := ["arm_a", "arm_b", "arm_c", "arm_d", "breakout", "replacement_winner"]
	cases := [
		patched(good, "/admission/declared_spa_arms", dropped),
		patched(good, "/admission/declared_spa_arms", substituted),
		patched(good, "/admission/selected_strategy_id", "unregistered_arm"),
	]
	every c in cases {
		not admitted(c)
		"SPA arm membership mismatch or selected strategy unbound" in denies(c)
	}
}

test_p1_4_selected_holdout_short_ineligible_or_2x_fail_denied if {
	short_ineligible := reseal_pair(patched(good, "/holdout/legs/breakout/SHORT/promotion_eligible", false))
	not admitted(short_ineligible)
	"holdout SHORT: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(short_ineligible)

	missing_2x_member := reseal_pair(patched(good, "/fit/legs/breakout/LONG/joint_spa_member_2x", false))
	not admitted(missing_2x_member)
	"fit LONG: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(missing_2x_member)

	neg_2x_sharpe := reseal_pair(patched(good, "/holdout/legs/breakout/LONG/falsification_2x/sharpe", -0.05))
	not admitted(neg_2x_sharpe)
	"holdout LONG: selected strategy leg is not promotion_eligible across 1x and 2x cost panels" in denies(neg_2x_sharpe)
}

# --- P1-5: Chronological CPCV + non-zero purge/embargo ---

test_p1_5_noncausal_cpcv_and_zero_purge_embargo_denied if {
	non_chrono := patched(good, "/admission/cpcv_causality/chronological_train_strictly_before_test", false)
	not admitted(non_chrono)
	"CPCV causality: chronological decision-time training required" in denies(non_chrono)

	zero_embargo := reseal_pair(patched(good, "/fit/legs/breakout/LONG/cpcv/embargo_min_ns", 0))
	not admitted(zero_embargo)
	"fit LONG: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns" in denies(zero_embargo)

	zero_purge := reseal_pair(patched(good, "/fit/legs/breakout/SHORT/cpcv/purge_min_ns", 0))
	not admitted(zero_purge)
	"fit SHORT: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns" in denies(zero_purge)

	short_embargo := reseal_pair(patched(good, "/holdout/legs/breakout/SHORT/cpcv/embargo_min_ns", 899999999999))
	not admitted(short_embargo)
	"holdout SHORT: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns" in denies(short_embargo)
}

# --- P1-6: Four explicit counterexamples + future prospective timestamp ---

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
	"prospective PAPER evidence missing, untyped, future-dated, or incomplete" in denies(doc)
}

test_p1_6_counterexample_4_delisted_coverage_unknown_denied if {
	doc := patched(good, "/admission/delisted_coverage", "unknown")
	not admitted(doc)
	"delisted availability or backtest universe delisted coverage invalid or below floor" in denies(doc)
}

test_p1_6_float_encoded_int_and_string_ratio_denied if {
	float_trades := patched(good, "/admission/prospective/long_trades", 48.5)
	not admitted(float_trades)
	"prospective PAPER evidence missing, untyped, future-dated, or incomplete" in denies(float_trades)

	float_zero_rows := reseal_pair(patched(good, "/fit/post_wall_rows_accessed", 0.0))
	not admitted(float_zero_rows)
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows" in denies(float_zero_rows)

	float_exact_trades := patched(good, "/admission/prospective/long_trades", 48.0)
	not admitted(float_exact_trades)
	"prospective PAPER evidence missing, untyped, future-dated, or incomplete" in denies(float_exact_trades)

	str_ratio := patched(good, "/admission/delisted_coverage/vendor_delisted_availability_ratio", "unknown")
	not admitted(str_ratio)
	"delisted availability or backtest universe delisted coverage invalid or below floor" in denies(str_ratio)
}

test_p1_6_future_prospective_timestamp_denied if {
	doc := patched(good, "/admission/prospective/first_decision_ts_ns", future_dec27_ns)
	not admitted(doc)
	"prospective PAPER evidence missing, untyped, future-dated, or incomplete" in denies(doc)
}

# --- P2-2: Vendor availability vs backtest universe delisted coverage ---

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

# --- Safety, lane, FINRA, corporate actions, owner confirmation ---

test_safety_and_governance_invariants_denied if {
	cases := [
		patched(good, "/admission/risk_kernel_sha256", "0000000000000000000000000000000000000000000000000000000000000000"),
		patched(good, "/admission/live_execution_enabled", true),
		patched(good, "/admission/target_lane", "live"),
		patched(good, "/admission/ats_weekly_role", "trigger"),
		patched(good, "/admission/finra_vintage", "updated"),
		patched(good, "/admission/corporate_actions_key", "ex-date"),
		patched(good, "/admission/owner_confirmed_out_of_band", false),
	]
	every c in cases {
		not admitted(c)
		count(denies(c)) == 1
	}
}
