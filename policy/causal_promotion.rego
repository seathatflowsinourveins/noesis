package causal_promotion

import rego.v1

# Fail closed: admit is true only when every required artifact, exact Python-compatible
# canonical ASCII JSON seal, direct v2 manifest field, full-path strict integer type,
# sealed October holdout custody, per-event SEC dissemination clock, complete distinct
# chronological CPCV split set, preregistration-bound SPA panel, FIT==HOLDOUT threshold
# parity, and unforgeable FIT==HOLDOUT==PAPER lineage holds.
default admit := false

risk_sha := "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

v2_manifest_schema := "tier0.unified-sota-backtest-manifest.v2"

# Forward-window supersession remains closed until a committed superseding MADR 4.0
# ADR and v3 manifest schema exist in the repository.
sealed_october_custody_mode := "october_sealed_2026_10_02_to_15"

required_top_level_keys := {
	"fit",
	"holdout",
	"fit_canonical_json",
	"holdout_canonical_json",
	"admission",
}

allowed_top_level_keys := required_top_level_keys

canonical_json_field := {
	"fit": "fit_canonical_json",
	"holdout": "holdout_canonical_json",
}

fit_start_ns := 1704067200000000000

fit_end_ns := 1790899199999999999

holdout_start_ns := 1790899200000000000

wall_ns := 1792108799999999999

min_leg_trades := 48

min_vendor_delisted_availability := 0.95

min_backtest_universe_delisted_coverage := 0.95

# Exact hlz_t_hurdle_exact(1) from src/tier0_sota/provenance.py (_CANONICAL_HLZ_FLOOR_K1).
canonical_hlz_floor_k1 := 2.999976992703401

# Immutable risk.py MIN_EXIT_RATE_RESERVE_FRACTION = Decimal("0.10") .. Decimal("1").
min_exit_rate_reserve_fraction := 0.1

max_exit_rate_reserve_fraction := 1.0

active_directions := {"LONG", "SHORT"}

required_leg_keys := {"LONG", "SHORT", "COMBINED"}

causality_buckets := {"bar_close", "finra_t1_lag", "sec_acceptance"}

allowed_ats_weekly_roles := {"context"}

allowed_spa_alphas := {0.05, 0.025, 0.02, 0.01, 0.005, 0.001}

allowed_gate1_min_l1_fills := {16, 20, 24, 32, 48, 64}

expected_l1_side := {
	"LONG": "BUY",
	"SHORT": "SELL",
}

# Canonical cost-table SHA-256 -> (1x side, 1x round-trip, 2x side, 2x round-trip)
# matching src/tier0_sota/provenance.py CANONICAL_COST_SCHEDULES_V2.
canonical_cost_schedules := {
	"2ad12336aa1df63379bb1748bc91bc0c45e7e0a3bc2279856c77f06f401e1beb": {
		"side_1x": "4.00",
		"rt_1x": "8.00",
		"side_2x": "8.00",
		"rt_2x": "16.00",
	},
	"07a97fd20e083412236e24c9579087f12390b3fb933ece6c132ae433f230155b": {
		"side_1x": "6.87",
		"rt_1x": "13.74",
		"side_2x": "13.74",
		"rt_2x": "27.48",
	},
}

# --- P1-04: Full unique JSON-path strict integer guards (zero OPA memoization bleed) ---

strict_int_at(path) if {
	v := object.get(input, path, null)
	is_number(v)
	v == floor(v)
	regex.match(`^(?:0|-?[1-9][0-9]*)$`, json.marshal(v))
}

strict_pos_int_at(path) if {
	strict_int_at(path)
	object.get(input, path, 0) > 0
}

strict_nonneg_int_at(path) if {
	strict_int_at(path)
	object.get(input, path, -1) >= 0
}

is_ratio(x) if {
	is_number(x)
	x >= 0
	x <= 1
}

is_sha256(x) if {
	is_string(x)
	regex.match(`^[0-9a-f]{64}$`, x)
}

# Reject uniform/placeholder 64-hex digests such as 64 zeroes or repeated single hex digits.
is_non_placeholder_sha256(x) if {
	is_sha256(x)
	count({ch | some ch in split(x, "")}) >= 2
}

is_nonempty_str(x) if {
	is_string(x)
	count(trim_space(x)) > 0
}

is_bool_true(x) if {
	is_boolean(x)
	x == true
}

is_bool_false(x) if {
	is_boolean(x)
	x == false
}

is_unique_nonempty_str_array(arr) if {
	is_array(arr)
	count(arr) >= 1
	every item in arr {
		is_nonempty_str(item)
		item == trim_space(item)
	}
	count({item | some item in arr}) == count(arr)
}

# --- P1-03 & P2-01: Byte-exact Python json.dumps(..., ensure_ascii=True) parity ---
# Restrict canonical hashed documents to printable ASCII without literal \u0026/\u003c/\u003e
# so Go's HTML-escape reversal matches Python json.dumps(sort_keys=True, separators=(",", ":"),
# ensure_ascii=True, allow_nan=False) byte-for-byte on &, <, >, /, and all printable ASCII.

is_canonical_ascii_str(s) if {
	is_string(s)
	regex.match(`^[\x20-\x7e]*$`, s)
	not regex.match(`\\u00(?:26|3[cCeE])`, s)
}

has_non_canonical_ascii(obj) if {
	walk(obj, [path, val])
	some x in array.concat(path, [val])
	is_string(x)
	not is_canonical_ascii_str(x)
}

python_canonical_ascii_json(obj) := replace(
	replace(
		replace(json.marshal(obj), `\u0026`, "&"),
		`\u003c`,
		"<",
	),
	`\u003e`,
	">",
)

prospective_lineage_sha256(p) := crypto.sha256(python_canonical_ascii_json({
	"decision_ledger_sha256": p.decision_ledger_sha256,
	"leg_identities": p.leg_identities,
	"prereg_sha256": p.prereg_sha256,
	"receipt_bundle_sha256": p.receipt_bundle_sha256,
	"selected_strategy_id": p.selected_strategy_id,
})) if {
	is_object(p)
}

selected_active_legs contains d if {
	is_object(input)
	is_object(input.admission)
	is_array(input.admission.active_legs)
	some d in input.admission.active_legs
	d in active_directions
}

admit if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	is_nonempty_str(input.admission.kind)
	is_object(input.fit.legs)
	is_object(input.fit.legs[input.admission.kind])
	is_object(input.holdout.legs)
	is_object(input.holdout.legs[input.admission.kind])
	count(selected_active_legs) >= 1
	count(deny) == 0
}

# --- Top-level closed schema & trusted evaluation clock ---

checks["top-level input schema contains unknown or missing keys"] if {
	is_object(input)
	count(object.keys(input) - allowed_top_level_keys) == 0
	count(required_top_level_keys - object.keys(input)) == 0
}

checks["evaluation clock missing, non-integer, pre-wall, or in the future"] if {
	is_object(input)
	is_object(input.admission)
	strict_int_at(["admission", "evaluation_utc_ns"])
	input.admission.evaluation_utc_ns > wall_ns
	input.admission.evaluation_utc_ns <= time.now_ns()
}

# --- P1-04, P1-07, P1-10, P1-11: Direct manifest structure, split_config, thresholds, MTF lag ---

valid_optional_purge_gap(w) if {
	object.get(input[w].split_config, "purge_gap_trading_days", null) == null
}

valid_optional_purge_gap(w) if {
	object.get(input[w].split_config, "purge_gap_trading_days", null) != null
	strict_nonneg_int_at([w, "split_config", "purge_gap_trading_days"])
}

valid_manifest_structure(w) if {
	is_object(input)
	is_object(input.admission)
	strict_int_at(["admission", "evaluation_utc_ns"])
	eval_ns := input.admission.evaluation_utc_ns
	m := input[w]
	is_object(m)
	is_nonempty_str(m.study_id)
	is_nonempty_str(m.producer_id)
	is_string(m.git_commit)
	regex.match(`^[0-9a-f]{40}$`, m.git_commit)
	strict_pos_int_at([w, "run_seq"])
	strict_pos_int_at([w, "n_trials_cumulative"])
	m.n_trials_cumulative <= 4096
	strict_pos_int_at([w, "generated_at_ns"])
	m.generated_at_ns <= eval_ns
	strict_int_at([w, "fit_start_ns"])
	m.fit_start_ns == fit_start_ns
	strict_int_at([w, "fit_end_ns"])
	m.fit_end_ns == fit_end_ns
	strict_int_at([w, "holdout_start_ns"])
	m.holdout_start_ns == holdout_start_ns
	strict_int_at([w, "holdout_end_ns"])
	m.holdout_end_ns == wall_ns
	strict_int_at([w, "wall_ns"])
	m.wall_ns == wall_ns
	strict_nonneg_int_at([w, "mtf_asof_lag_ns"])
	strict_int_at([w, "universe_selected_at_ns"])
	m.universe_selected_at_ns >= fit_start_ns
	m.universe_selected_at_ns <= fit_end_ns
	is_object(m.split_config)
	m.split_config.prewall_cutoff == "2026-10-15"
	m.split_config.tuning_window == "2024-01-01..2026-10-01"
	m.split_config.holdout_window == "2026-10-02..2026-10-15"
	strict_int_at([w, "split_config", "cpcv_n_folds"])
	m.split_config.cpcv_n_folds == 8
	strict_int_at([w, "split_config", "cpcv_n_test_folds"])
	m.split_config.cpcv_n_test_folds == 3
	strict_int_at([w, "split_config", "cpcv_oos_paths"])
	m.split_config.cpcv_oos_paths == 21
	strict_int_at([w, "split_config", "cpcv_min_samples"])
	m.split_config.cpcv_min_samples == min_leg_trades
	valid_optional_purge_gap(w)
	is_object(m.offline_attestation)
	is_bool_true(m.offline_attestation.network_isolated)
	is_bool_false(m.offline_attestation.mlflow_endpoint_contacted)
	is_bool_false(m.offline_attestation.xerj_endpoint_contacted)
	is_object(m.thresholds)
	strict_int_at([w, "thresholds", "gate1_min_l1_fills"])
	m.thresholds.gate1_min_l1_fills in allowed_gate1_min_l1_fills
	is_number(m.thresholds.gate1_markout_floor_bps)
	m.thresholds.gate1_markout_floor_bps == -20
	is_number(m.thresholds.dsr_min)
	m.thresholds.dsr_min == 0.95
	is_number(m.thresholds.pbo_max)
	m.thresholds.pbo_max == 0.5
	is_number(m.thresholds.spa_alpha)
	m.thresholds.spa_alpha in allowed_spa_alphas
	is_number(m.thresholds.hlz_t_hurdle)
	m.thresholds.hlz_t_hurdle >= canonical_hlz_floor_k1
	strict_int_at([w, "thresholds", "cpcv_min_samples"])
	m.thresholds.cpcv_min_samples == min_leg_trades
	strict_int_at([w, "thresholds", "cpcv_min_oos_paths"])
	m.thresholds.cpcv_min_oos_paths == 16
	m.thresholds.max_stop_loss_pct == "0.0200"
	m.thresholds.max_session_drawdown_pct == "-0.0150"
}

checks["manifest structure, split_config, thresholds, MTF lag, or generated_at_ns invalid"] if {
	valid_manifest_structure("fit")
	valid_manifest_structure("holdout")
	strict_int_at(["fit", "max_label_end_ns"])
	strict_int_at(["holdout", "max_label_end_ns"])
	input.fit.generated_at_ns >= input.fit.max_label_end_ns
	input.holdout.generated_at_ns >= input.holdout.max_label_end_ns
	input.holdout.generated_at_ns >= input.fit.generated_at_ns
	input.holdout.universe_selected_at_ns == input.fit.universe_selected_at_ns
	input.holdout.universe_sha256 == input.fit.universe_sha256
	input.holdout.cost_table_sha256 == input.fit.cost_table_sha256
	input.holdout.n_trials_cumulative == input.fit.n_trials_cumulative

	# P1-07: HOLDOUT cannot relax FIT thresholds (including spa_alpha and hlz_t_hurdle).
	input.holdout.thresholds == input.fit.thresholds
}

# --- FIT window bounds & universe monotonicity ---

checks["fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows"] if {
	is_object(input)
	is_object(input.fit)
	f := input.fit
	f.schema_version == v2_manifest_schema
	f.window == "FIT"
	is_bool_false(f.synthetic)
	strict_int_at(["fit", "max_input_ts_ns"])
	f.max_input_ts_ns >= fit_start_ns
	f.max_input_ts_ns <= fit_end_ns
	strict_int_at(["fit", "max_label_end_ns"])
	f.max_label_end_ns >= f.max_input_ts_ns
	f.max_label_end_ns <= fit_end_ns
	strict_int_at(["fit", "universe_selected_at_ns"])
	f.universe_selected_at_ns >= fit_start_ns
	f.universe_selected_at_ns <= f.max_input_ts_ns
	f.universe_selected_at_ns <= fit_end_ns
	strict_int_at(["fit", "holdout_rows_accessed"])
	f.holdout_rows_accessed == 0
	strict_int_at(["fit", "post_wall_rows_accessed"])
	f.post_wall_rows_accessed == 0
	object.get(f, "parent_manifest_sha256", null) == null
}

# --- P1-01 & P1-02: Sealed October holdout custody ONLY (forward-window branch fail-closed) ---

checks["holdout: custody boundary, hash chain, or timestamp bounds invalid"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	c := input.admission.holdout_custody
	is_object(c)
	object.keys(c) == {"mode", "new_october_reads", "derivative_october_testing"}
	c.mode == sealed_october_custody_mode
	strict_int_at(["admission", "holdout_custody", "new_october_reads"])
	c.new_october_reads == 0
	is_bool_false(c.derivative_october_testing)
	h := input.holdout
	h.schema_version == v2_manifest_schema
	h.window == "HOLDOUT"
	is_bool_false(h.synthetic)
	is_non_placeholder_sha256(h.parent_manifest_sha256)
	h.parent_manifest_sha256 == input.fit.manifest_sha256
	is_non_placeholder_sha256(h.prereg_sha256)
	h.prereg_sha256 == input.fit.prereg_sha256
	strict_int_at(["holdout", "max_input_ts_ns"])
	h.max_input_ts_ns >= holdout_start_ns
	h.max_input_ts_ns <= wall_ns
	strict_int_at(["holdout", "max_label_end_ns"])
	h.max_label_end_ns >= h.max_input_ts_ns
	h.max_label_end_ns <= wall_ns
	strict_pos_int_at(["holdout", "holdout_rows_accessed"])
	strict_int_at(["holdout", "post_wall_rows_accessed"])
	h.post_wall_rows_accessed == 0
}

# --- P1-03: Exact Python-canonical ASCII raw JSON seal verification ---

valid_manifest_seal(w) if {
	is_object(input)
	is_object(input.admission)
	is_object(input.admission.manifest_seals)
	m := input[w]
	seal := input.admission.manifest_seals[w]
	raw_json := input[canonical_json_field[w]]
	is_object(m)
	is_object(seal)
	is_nonempty_str(raw_json)
	body := object.remove(m, ["manifest_sha256"])
	not has_non_canonical_ascii(body)
	expected_canon := python_canonical_ascii_json(body)

	# Exact byte-for-byte canonical Python JSON equality rejects trailing spaces,
	# duplicate raw keys, unsorted keys, float-encoded ints in preimage, and Go HTML escapes.
	raw_json == expected_canon
	is_non_placeholder_sha256(m.manifest_sha256)
	is_non_placeholder_sha256(m.prereg_sha256)
	is_non_placeholder_sha256(m.dataset_digest)
	m.cost_table_sha256 in object.keys(canonical_cost_schedules)
	is_non_placeholder_sha256(m.universe_sha256)
	is_bool_true(seal.schema_draft_2020_12_valid)
	is_bool_true(seal.provenance_v2_validated)
	is_non_placeholder_sha256(seal.verified_canonical_sha256)
	m.manifest_sha256 == seal.verified_canonical_sha256
	crypto.sha256(raw_json) == m.manifest_sha256
}

checks["canonical seals: invalid SHA-256 digests, Draft 2020-12 validity, or noncanonical preimage"] if {
	valid_manifest_seal("fit")
	valid_manifest_seal("holdout")
	input.fit.manifest_sha256 != input.holdout.manifest_sha256
}

checks["risk kernel digest mismatch"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	input.fit.risk_kernel_sha256 == risk_sha
	input.holdout.risk_kernel_sha256 == risk_sha
	input.admission.risk_kernel_sha256 == risk_sha
}

checks["live execution must stay false and target lane must be paper"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	is_bool_false(input.fit.live_execution_enabled)
	is_bool_false(input.holdout.live_execution_enabled)
	is_bool_false(input.admission.live_execution_enabled)
	input.admission.target_lane == "paper"
}

checks["manifests are not promotion eligible"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_bool_true(input.fit.promotion_eligible)
	is_bool_true(input.holdout.promotion_eligible)
}

# --- P1-04 & P1-06: SPA arm membership, all-arm strict ints, & preregistration content binding ---

valid_joint_spa_manifest(w) if {
	m := input[w]
	is_object(m)
	is_object(m.thresholds)
	is_number(m.thresholds.spa_alpha)
	m.thresholds.spa_alpha in allowed_spa_alphas
	is_object(m.joint_spa)
	every panel_key in {"1x", "2x"} {
		panel := m.joint_spa[panel_key]
		is_object(panel)
		panel.spa_panel_unit == "ET_TRADE_DATE"
		panel.spa_variance_estimator == "arch_kernel_lrv_stationary_bootstrap"
		panel.spa_bootstrap == "stationary"
		strict_pos_int_at([w, "joint_spa", panel_key, "spa_n_dates"])
		strict_int_at([w, "joint_spa", panel_key, "spa_block_size"])
		panel.spa_block_size == 2
		strict_int_at([w, "joint_spa", panel_key, "spa_reps"])
		panel.spa_reps == 300
		strict_int_at([w, "joint_spa", panel_key, "spa_seed"])
		panel.spa_seed == 42
		is_bool_true(panel.spa_studentize)
		is_bool_false(panel.spa_nested)
		is_ratio(panel.spa_p_upper)
		is_ratio(panel.spa_p_consistent_to_upper_ratio)
		is_ratio(panel.spa_p_lower_to_consistent_ratio)
		panel.spa_p_upper < m.thresholds.spa_alpha
	}
}

valid_arm_l1_ints(w, strat, "COMBINED") if {
	object.get(input[w].legs[strat].COMBINED, "l1", null) == null
}

valid_arm_l1_ints(w, strat, d) if {
	d in active_directions
	l1 := input[w].legs[strat][d].l1
	is_object(l1)
	strict_nonneg_int_at([w, "legs", strat, d, "l1", "events_replayed"])
	is_object(l1.replay_audit)
	valid_optional_markout_horizon(w, strat, d)
}

valid_optional_markout_horizon(w, strat, d) if {
	object.get(input[w].legs[strat][d].l1.replay_audit, "markout_horizon_ns", null) == null
}

valid_optional_markout_horizon(w, strat, d) if {
	object.get(input[w].legs[strat][d].l1.replay_audit, "markout_horizon_ns", null) != null
	strict_pos_int_at([w, "legs", strat, d, "l1", "replay_audit", "markout_horizon_ns"])
}

# P1-04: Enforce unique full-path strict_int_at on EVERY integer field of EVERY arm & leg.
valid_arm_all_strict_ints(w, strat, d) if {
	leg := input[w].legs[strat][d]
	is_object(leg)
	is_object(leg.by_trigger_timeframe)
	every tf, _ in leg.by_trigger_timeframe {
		strict_nonneg_int_at([w, "legs", strat, d, "by_trigger_timeframe", tf])
	}
	is_object(leg.gate1_wrapper)
	strict_int_at([w, "legs", strat, d, "gate1_wrapper", "min_l1_fills"])
	leg.gate1_wrapper.min_l1_fills == input[w].thresholds.gate1_min_l1_fills
	valid_arm_l1_ints(w, strat, d)
	is_object(leg.cpcv)
	strict_int_at([w, "legs", strat, d, "cpcv", "n_groups"])
	leg.cpcv.n_groups == 8
	strict_int_at([w, "legs", strat, d, "cpcv", "n_test_groups"])
	leg.cpcv.n_test_groups == 3
	strict_int_at([w, "legs", strat, d, "cpcv", "n_oos_paths"])
	leg.cpcv.n_oos_paths == 21
	strict_int_at([w, "legs", strat, d, "cpcv", "purge_observations"])
	leg.cpcv.purge_observations == 2
	strict_int_at([w, "legs", strat, d, "cpcv", "embargo_observations"])
	leg.cpcv.embargo_observations == 2
	strict_int_at([w, "legs", strat, d, "cpcv", "cpcv_min_samples"])
	leg.cpcv.cpcv_min_samples == min_leg_trades
	strict_pos_int_at([w, "legs", strat, d, "cpcv", "observed_splits"])
	leg.cpcv.observed_splits <= 56
	strict_nonneg_int_at([w, "legs", strat, d, "cpcv", "observed_oos_paths"])
	leg.cpcv.observed_oos_paths <= 21
	8 * leg.cpcv.observed_oos_paths <= 3 * leg.cpcv.observed_splits
	every fk in {"falsification_1x", "falsification_2x"} {
		fb := leg[fk]
		is_object(fb)
		strict_nonneg_int_at([w, "legs", strat, d, fk, "n_obs"])
		strict_int_at([w, "legs", strat, d, fk, "spa_block_size"])
		fb.spa_block_size == 2
		strict_int_at([w, "legs", strat, d, fk, "spa_reps"])
		fb.spa_reps == 300
		strict_int_at([w, "legs", strat, d, fk, "spa_seed"])
		fb.spa_seed == 42
		strict_pos_int_at([w, "legs", strat, d, fk, "hac_lags"])
	}
	is_object(leg.eb_calibration)
	strict_pos_int_at([w, "legs", strat, d, "eb_calibration", "k_prior"])
	strict_pos_int_at([w, "legs", strat, d, "eb_calibration", "min_events"])
}

all_arms_in_both_spa_panels(w, arm_set) if {
	m := input[w]
	is_object(m.legs)
	object.keys(m.legs) == arm_set
	every strat in arm_set {
		strat_legs := m.legs[strat]
		is_object(strat_legs)
		object.keys(strat_legs) == required_leg_keys
		every d in required_leg_keys {
			leg := strat_legs[d]
			is_object(leg)
			is_bool_true(leg.joint_spa_member_1x)
			is_bool_true(leg.joint_spa_member_2x)
			is_object(leg.shadow)
			is_bool_false(leg.shadow.harmful_shift_detected)
			valid_causality_counts_base(w, strat, d)
			valid_arm_all_strict_ints(w, strat, d)
		}
	}
}

checks["SPA arm membership mismatch or selected strategy unbound"] if {
	is_object(input)
	is_object(input.admission)
	a := input.admission
	is_nonempty_str(a.kind)
	is_nonempty_str(a.selected_strategy_id)
	a.selected_strategy_id == a.kind
	is_unique_nonempty_str_array(a.preregistered_spa_arms)
	is_unique_nonempty_str_array(a.declared_spa_arms)
	prereg_set := {arm | some arm in a.preregistered_spa_arms}
	declared_set := {arm | some arm in a.declared_spa_arms}
	declared_set == prereg_set
	a.selected_strategy_id in prereg_set
	is_unique_nonempty_str_array(a.active_legs)
	every d in a.active_legs {
		d in active_directions
	}
	valid_joint_spa_manifest("fit")
	valid_joint_spa_manifest("holdout")
	all_arms_in_both_spa_panels("fit", prereg_set)
	all_arms_in_both_spa_panels("holdout", prereg_set)
}

# --- P1-06: All-arm FIT==HOLDOUT revision parity & preregistration SHA-256 content binding ---

checks["preregistration content binding or all-arm FIT/HOLDOUT revision identity mismatch"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	is_unique_nonempty_str_array(input.admission.preregistered_spa_arms)
	prereg_set := {arm | some arm in input.admission.preregistered_spa_arms}
	pd := input.admission.preregistration_doc
	is_object(pd)
	object.keys(pd) == {"arms", "thresholds"}
	not has_non_canonical_ascii(pd)
	strict_int_at(["admission", "preregistration_doc", "thresholds", "gate1_min_l1_fills"])
	strict_int_at(["admission", "preregistration_doc", "thresholds", "cpcv_min_samples"])
	strict_int_at(["admission", "preregistration_doc", "thresholds", "cpcv_min_oos_paths"])
	pd.thresholds == input.fit.thresholds
	pd.thresholds == input.holdout.thresholds
	is_object(pd.arms)
	object.keys(pd.arms) == prereg_set
	is_object(input.fit.legs)
	is_object(input.holdout.legs)
	object.keys(input.fit.legs) == prereg_set
	object.keys(input.holdout.legs) == prereg_set
	every strat in prereg_set {
		is_object(pd.arms[strat])
		object.keys(pd.arms[strat]) == required_leg_keys
		every d in required_leg_keys {
			pa := pd.arms[strat][d]
			fl := input.fit.legs[strat][d]
			hl := input.holdout.legs[strat][d]
			is_object(pa)
			object.keys(pa) == {"definition_id", "params_sha256", "source_sha256"}
			is_nonempty_str(pa.definition_id)
			is_non_placeholder_sha256(pa.params_sha256)
			is_non_placeholder_sha256(pa.source_sha256)
			is_object(fl)
			is_object(hl)
			fl.definition_id == pa.definition_id
			hl.definition_id == pa.definition_id
			fl.params_sha256 == pa.params_sha256
			hl.params_sha256 == pa.params_sha256
			fl.source_sha256 == pa.source_sha256
			hl.source_sha256 == pa.source_sha256
		}
	}
	prereg_digest := crypto.sha256(python_canonical_ascii_json(pd))
	is_non_placeholder_sha256(prereg_digest)
	prereg_digest == input.fit.prereg_sha256
	prereg_digest == input.holdout.prereg_sha256
}

# --- SEC observed public dissemination clock bound per-event to decision time ---

valid_sec_event(idx, min_lag_ns, last_dec_ns, eval_ns) if {
	ev := input.admission.sec_clock.events[idx]
	is_object(ev)
	is_nonempty_str(ev.form)
	strict_pos_int_at(["admission", "sec_clock", "events", idx, "accepted_ts_ns"])
	strict_pos_int_at(["admission", "sec_clock", "events", idx, "observed_public_ts_ns"])
	strict_pos_int_at(["admission", "sec_clock", "events", idx, "known_at_ns"])
	strict_pos_int_at(["admission", "sec_clock", "events", idx, "event_decision_ts_ns"])
	ev.accepted_ts_ns >= fit_start_ns
	ev.observed_public_ts_ns >= ev.accepted_ts_ns + min_lag_ns
	ev.known_at_ns >= ev.observed_public_ts_ns
	ev.known_at_ns <= ev.event_decision_ts_ns
	ev.observed_public_ts_ns <= ev.event_decision_ts_ns
	ev.event_decision_ts_ns <= last_dec_ns
	ev.event_decision_ts_ns <= eval_ns
}

checks["SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance"] if {
	is_object(input)
	is_object(input.admission)
	is_object(input.admission.prospective)
	strict_int_at(["admission", "evaluation_utc_ns"])
	strict_int_at(["admission", "prospective", "last_decision_ts_ns"])
	eval_ns := input.admission.evaluation_utc_ns
	last_dec_ns := input.admission.prospective.last_decision_ts_ns
	sc := input.admission.sec_clock
	is_object(sc)
	sc.clock_mode == "observed_public_dissemination"
	is_bool_true(sc.raw_acceptance_as_public_forbidden)
	is_bool_true(sc.mef_and_pos_462b_exceptions_handled)
	is_bool_true(sc.zero_pre_dissemination_reads)
	strict_pos_int_at(["admission", "sec_clock", "min_public_lag_ns"])
	strict_pos_int_at(["admission", "sec_clock", "dissemination_lag_ns"])
	sc.dissemination_lag_ns >= sc.min_public_lag_ns
	strict_pos_int_at(["admission", "sec_clock", "accepted_ts_ns"])
	strict_pos_int_at(["admission", "sec_clock", "observed_public_ts_ns"])
	strict_pos_int_at(["admission", "sec_clock", "decision_ts_ns"])
	sc.accepted_ts_ns >= fit_start_ns
	sc.observed_public_ts_ns >= sc.accepted_ts_ns + sc.dissemination_lag_ns
	sc.observed_public_ts_ns >= sc.accepted_ts_ns + sc.min_public_lag_ns
	sc.observed_public_ts_ns <= sc.decision_ts_ns
	sc.decision_ts_ns <= last_dec_ns
	sc.decision_ts_ns <= eval_ns
	is_array(sc.events)
	count(sc.events) >= 1
	every idx, _ in sc.events {
		valid_sec_event(idx, sc.min_public_lag_ns, last_dec_ns, eval_ns)
	}
}

# --- Strict allowlist for FINRA ATS weekly role ---

checks["FINRA files are not first-seen vintages or weekly ATS role not allowlisted"] if {
	is_object(input)
	is_object(input.admission)
	input.admission.finra_vintage == "first-seen"
	is_string(input.admission.ats_weekly_role)
	input.admission.ats_weekly_role in allowed_ats_weekly_roles
}

checks["corporate actions are not keyed by knowledge time"] if {
	is_object(input)
	is_object(input.admission)
	input.admission.corporate_actions_key == "knowledge-time"
}

# --- Delisted availability vs backtest universe delisted coverage ---

checks["delisted availability or backtest universe delisted coverage invalid or below floor"] if {
	is_object(input)
	is_object(input.admission)
	dc := input.admission.delisted_coverage
	is_object(dc)
	is_ratio(dc.vendor_delisted_availability_ratio)
	dc.vendor_delisted_availability_ratio >= min_vendor_delisted_availability
	is_ratio(dc.backtest_universe_delisted_coverage_ratio)
	dc.backtest_universe_delisted_coverage_ratio >= min_backtest_universe_delisted_coverage
	is_bool_true(dc.delisting_returns_imputed_or_observed)
}

# --- P1-05: Complete, distinct chronological CPCV splits across ALL strategies & ALL legs ---

valid_cpcv_split(idx, total_splits) if {
	sp := input.admission.cpcv_causality.splits[idx]
	is_object(sp)
	object.keys(sp) == {"fold_id", "train_min_ts_ns", "train_max_ts_ns", "test_min_ts_ns", "test_max_ts_ns"}
	strict_nonneg_int_at(["admission", "cpcv_causality", "splits", idx, "fold_id"])
	sp.fold_id < total_splits
	strict_pos_int_at(["admission", "cpcv_causality", "splits", idx, "train_min_ts_ns"])
	strict_pos_int_at(["admission", "cpcv_causality", "splits", idx, "train_max_ts_ns"])
	strict_pos_int_at(["admission", "cpcv_causality", "splits", idx, "test_min_ts_ns"])
	strict_pos_int_at(["admission", "cpcv_causality", "splits", idx, "test_max_ts_ns"])
	sp.train_min_ts_ns >= fit_start_ns
	sp.train_min_ts_ns <= sp.train_max_ts_ns
	sp.train_max_ts_ns < sp.test_min_ts_ns
	sp.test_min_ts_ns <= sp.test_max_ts_ns
	strict_int_at(["fit", "max_input_ts_ns"])
	sp.test_max_ts_ns <= input.fit.max_input_ts_ns
	sp.test_max_ts_ns <= fit_end_ns

	# Enforce purge and label-horizon separation against EVERY strategy and EVERY leg.
	every strat, strat_legs in input.fit.legs {
		is_object(strat_legs)
		every d in required_leg_keys {
			c := strat_legs[d].cpcv
			is_object(c)
			strict_pos_int_at(["fit", "legs", strat, d, "cpcv", "purge_min_ns"])
			strict_pos_int_at(["fit", "legs", strat, d, "cpcv", "label_horizon_ns"])
			sp.train_max_ts_ns + c.purge_min_ns <= sp.test_min_ts_ns
			sp.train_max_ts_ns + c.label_horizon_ns <= sp.test_min_ts_ns
		}
	}
}

checks["CPCV causality: complete distinct per-split chronological decision-time training and ET PBO alignment required"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.fit.legs)
	count(input.fit.legs) >= 1
	is_object(input.admission)
	cc := input.admission.cpcv_causality
	is_object(cc)
	is_bool_true(cc.chronological_train_strictly_before_test)
	is_bool_true(cc.symmetric_future_train_folds_forbidden)
	is_bool_true(cc.pbo_date_aligned_et)
	strict_pos_int_at(["admission", "cpcv_causality", "pbo_common_et_trade_dates"])
	cc.pbo_common_et_trade_dates >= min_leg_trades
	is_array(cc.splits)
	total_splits := count(cc.splits)
	total_splits >= 1
	every strat, strat_legs in input.fit.legs {
		is_object(strat_legs)
		every d in required_leg_keys {
			strict_pos_int_at(["fit", "legs", strat, d, "cpcv", "observed_splits"])
			total_splits == strat_legs[d].cpcv.observed_splits
		}
	}
	every idx, _ in cc.splits {
		valid_cpcv_split(idx, total_splits)
	}

	# Every split MUST carry a unique fold_id AND a distinct (train, test) boundary tuple.
	count({sp.fold_id | some sp in cc.splits}) == total_splits
	count({[sp.train_min_ts_ns, sp.train_max_ts_ns, sp.test_min_ts_ns, sp.test_max_ts_ns] | some sp in cc.splits}) == total_splits
}

prospective_leg_meets_floor(p, "LONG") if p.long_trades >= min_leg_trades

prospective_leg_meets_floor(p, "SHORT") if p.short_trades >= min_leg_trades

# --- P1-08 & P2-01: Unforgeable PAPER decision-ledger & receipt-bundle content binding ---

checks["prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.admission)
	is_nonempty_str(input.admission.kind)
	kind := input.admission.kind
	is_object(input.fit.legs)
	is_object(input.fit.legs[kind])
	strict_int_at(["admission", "evaluation_utc_ns"])
	eval_ns := input.admission.evaluation_utc_ns
	p := input.admission.prospective
	is_object(p)
	not has_non_canonical_ascii(p)
	p.selected_strategy_id == input.admission.selected_strategy_id
	is_object(p.leg_identities)
	object.keys(p.leg_identities) == required_leg_keys
	every d in required_leg_keys {
		li := p.leg_identities[d]
		fl := input.fit.legs[kind][d]
		is_object(li)
		object.keys(li) == {"definition_id", "params_sha256", "source_sha256"}
		is_object(fl)
		li.definition_id == fl.definition_id
		li.params_sha256 == fl.params_sha256
		li.source_sha256 == fl.source_sha256
	}
	strict_int_at(["admission", "prospective", "prereg_registered_ns"])
	p.prereg_registered_ns > wall_ns
	p.prereg_registered_ns <= eval_ns
	strict_int_at(["admission", "prospective", "first_decision_ts_ns"])
	p.first_decision_ts_ns > wall_ns
	p.first_decision_ts_ns > p.prereg_registered_ns
	p.first_decision_ts_ns <= eval_ns
	strict_int_at(["admission", "prospective", "last_decision_ts_ns"])
	p.last_decision_ts_ns >= p.first_decision_ts_ns
	p.last_decision_ts_ns <= eval_ns
	is_non_placeholder_sha256(p.prereg_sha256)
	p.prereg_sha256 == input.fit.prereg_sha256

	# Bind decision_ledger_sha256 to decision_ledger_manifest embedding strategy + leg_identities.
	dlm := p.decision_ledger_manifest
	is_object(dlm)
	object.keys(dlm) == {"selected_strategy_id", "prereg_sha256", "leg_identities", "ledger_entries_sha256"}
	dlm.selected_strategy_id == p.selected_strategy_id
	dlm.prereg_sha256 == p.prereg_sha256
	dlm.leg_identities == p.leg_identities
	is_non_placeholder_sha256(dlm.ledger_entries_sha256)
	is_non_placeholder_sha256(p.decision_ledger_sha256)
	crypto.sha256(python_canonical_ascii_json(dlm)) == p.decision_ledger_sha256

	# Bind receipt_bundle_sha256 to receipt_bundle_manifest embedding strategy + leg_identities + ledger.
	rbm := p.receipt_bundle_manifest
	is_object(rbm)
	object.keys(rbm) == {
		"selected_strategy_id",
		"prereg_sha256",
		"leg_identities",
		"decision_ledger_sha256",
		"broker_receipts_sha256",
	}
	rbm.selected_strategy_id == p.selected_strategy_id
	rbm.prereg_sha256 == p.prereg_sha256
	rbm.leg_identities == p.leg_identities
	rbm.decision_ledger_sha256 == p.decision_ledger_sha256
	is_non_placeholder_sha256(rbm.broker_receipts_sha256)
	dlm.ledger_entries_sha256 != rbm.broker_receipts_sha256
	is_non_placeholder_sha256(p.receipt_bundle_sha256)
	crypto.sha256(python_canonical_ascii_json(rbm)) == p.receipt_bundle_sha256
	p.decision_ledger_sha256 != p.receipt_bundle_sha256
	p.decision_ledger_sha256 != p.prereg_sha256
	p.receipt_bundle_sha256 != p.prereg_sha256
	is_non_placeholder_sha256(p.receipt_lineage_sha256)
	p.receipt_lineage_sha256 == prospective_lineage_sha256(p)
	strict_nonneg_int_at(["admission", "prospective", "long_trades"])
	strict_nonneg_int_at(["admission", "prospective", "short_trades"])
	count(selected_active_legs) >= 1
	every d in selected_active_legs {
		prospective_leg_meets_floor(p, d)
	}
	is_bool_true(p.all_six_gates_passed)
	is_bool_true(p.excess_return_mean_positive)
	is_bool_true(p.unbound_rows_excluded)
}

checks["owner confirmation missing"] if {
	is_object(input)
	is_object(input.admission)
	is_bool_true(input.admission.owner_confirmed_out_of_band)
}

required := {
	"top-level input schema contains unknown or missing keys",
	"evaluation clock missing, non-integer, pre-wall, or in the future",
	"manifest structure, split_config, thresholds, MTF lag, or generated_at_ns invalid",
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows",
	"holdout: custody boundary, hash chain, or timestamp bounds invalid",
	"canonical seals: invalid SHA-256 digests, Draft 2020-12 validity, or noncanonical preimage",
	"risk kernel digest mismatch",
	"live execution must stay false and target lane must be paper",
	"manifests are not promotion eligible",
	"SPA arm membership mismatch or selected strategy unbound",
	"preregistration content binding or all-arm FIT/HOLDOUT revision identity mismatch",
	"SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance",
	"FINRA files are not first-seen vintages or weekly ATS role not allowlisted",
	"corporate actions are not keyed by knowledge time",
	"delisted availability or backtest universe delisted coverage invalid or below floor",
	"CPCV causality: complete distinct per-split chronological decision-time training and ET PBO alignment required",
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete",
	"owner confirmation missing",
}

deny contains msg if {
	some msg in required
	not checks[msg]
}

# --- P1-09, P1-10, P1-11: Complete canonical Gate 1, statistical gates, & protective invariants ---

valid_causality_counts_base(w, strat, d) if {
	cc := input[w].legs[strat][d].causality_counts
	is_object(cc)
	every bucket in causality_buckets {
		b := cc[bucket]
		is_object(b)
		strict_nonneg_int_at([w, "legs", strat, d, "causality_counts", bucket, "checked"])
		strict_int_at([w, "legs", strat, d, "causality_counts", bucket, "unchecked"])
		b.unchecked == 0
		strict_int_at([w, "legs", strat, d, "causality_counts", bucket, "violations"])
		b.violations == 0
	}
}

valid_optional_mean_markout(l1, _) if {
	object.get(l1, "mean_markout_bps", null) == null
}

valid_optional_mean_markout(l1, floor_bps) if {
	m := object.get(l1, "mean_markout_bps", null)
	m != null
	is_number(m)
	m >= floor_bps
}

valid_l1_order_outcome(o) if {
	is_object(o)
	is_bool_true(o.gate1_eligible)
	o.status != "unsubmitted"
	object.get(o, "ineligible_reason", null) == null
	object.get(o, "failing_stage", null) == null
	is_bool_false(o.engine_error)
	is_bool_false(o.end_of_data)
	is_bool_false(o.missing_return_code)
	is_bool_false(o.shortened_horizon)
	is_bool_false(o.invalid_horizon_book)
	is_bool_false(o.no_horizon)
}

valid_leg_l1(w, kind, "COMBINED") if {
	object.get(input[w].legs[kind].COMBINED, "l1", null) == null
}

valid_leg_l1(w, kind, d) if {
	d in active_directions
	leg := input[w].legs[kind][d]
	l1 := leg.l1
	is_object(l1)
	l1.side == expected_l1_side[d]
	is_bool_true(l1.passive_order_submitted)
	strict_pos_int_at([w, "legs", kind, d, "l1", "events_replayed"])
	is_number(l1.coverage_ratio)
	l1.coverage_ratio > 0
	l1.coverage_ratio <= 1
	floor_bps := leg.gate1_wrapper.markout_floor_bps
	is_number(l1.markout_bps)
	l1.markout_bps >= floor_bps
	valid_optional_mean_markout(l1, floor_bps)
	is_object(l1.replay_audit)
	strict_pos_int_at([w, "legs", kind, d, "l1", "replay_audit", "markout_horizon_ns"])
	is_bool_true(l1.replay_audit.set_gate1_eligible)
	is_array(l1.replay_audit.gate1_ineligible_reasons)
	count(l1.replay_audit.gate1_ineligible_reasons) == 0
	is_array(l1.replay_audit.order_outcomes)
	count(l1.replay_audit.order_outcomes) >= 1
	every o in l1.replay_audit.order_outcomes {
		valid_l1_order_outcome(o)
	}
	count([o | some o in l1.replay_audit.order_outcomes; o.status == "filled"]) >= leg.gate1_wrapper.min_l1_fills
}

valid_falsification_block(w, kind, d, fk, expected_side_bps, expected_rt_bps) if {
	m := input[w]
	fb := m.legs[kind][d][fk]
	is_object(fb)
	strict_int_at([w, "legs", kind, d, fk, "n_obs"])
	fb.n_obs >= min_leg_trades
	is_number(fb.sharpe)
	fb.sharpe > 0
	is_ratio(fb.dsr)
	fb.dsr >= m.thresholds.dsr_min

	# P1-10: MinTRL/n_obs <= 1.0 and STRICT pbo < 0.50 matching provenance.py & ADR-0016.
	is_number(fb.min_trl_obs_ratio)
	fb.min_trl_obs_ratio > 0
	fb.min_trl_obs_ratio <= 1
	is_ratio(fb.pbo)
	fb.pbo < m.thresholds.pbo_max
	is_ratio(fb.spa_p_consistent)
	is_ratio(fb.spa_p_upper)
	fb.spa_p_consistent <= fb.spa_p_upper
	fb.spa_p_consistent < m.thresholds.spa_alpha
	fb.spa_p_upper < m.thresholds.spa_alpha
	is_number(fb.hac_t_minus_hlz_hurdle)
	fb.hac_t_minus_hlz_hurdle >= 0
	fb.cost_bps_per_side == expected_side_bps
	fb.cost_bps_round_trip == expected_rt_bps
}

valid_protective_exit_reserve(s) if {
	is_string(s)
	regex.match(`^[0-9]+(?:\.[0-9]+)?$`, s)
	v := to_number(s)
	v >= min_exit_rate_reserve_fraction
	v <= max_exit_rate_reserve_fraction
}

selected_leg_eligible_both_panels(w, d) if {
	m := input[w]
	is_object(m)
	is_object(m.thresholds)
	m.cost_table_sha256 in object.keys(canonical_cost_schedules)
	sched := canonical_cost_schedules[m.cost_table_sha256]
	kind := input.admission.kind
	is_object(m.legs)
	is_object(m.legs[kind])
	leg := m.legs[kind][d]
	is_object(leg)
	is_bool_true(leg.promotion_eligible)
	is_bool_true(leg.joint_spa_member_1x)
	is_bool_true(leg.joint_spa_member_2x)

	# P1-11: Every trigger scored with positive per-timeframe counts.
	is_bool_true(leg.all_triggers_scored)
	is_object(leg.by_trigger_timeframe)
	count(leg.by_trigger_timeframe) >= 1
	every tf, _ in leg.by_trigger_timeframe {
		strict_pos_int_at([w, "legs", kind, d, "by_trigger_timeframe", tf])
	}
	is_object(leg.gates)
	is_bool_true(leg.gates.gate1)
	is_bool_true(leg.gates.gate2)
	is_bool_true(leg.gates.gate3)
	is_bool_true(leg.gates.gate4)
	is_bool_true(leg.gates.gate5)
	is_bool_true(leg.gates.gate6)
	is_bool_true(leg.gates.all_passed)
	is_object(leg.gate1_wrapper)
	is_bool_true(leg.gate1_wrapper.passed)
	strict_int_at([w, "legs", kind, d, "gate1_wrapper", "min_l1_fills"])
	leg.gate1_wrapper.min_l1_fills == m.thresholds.gate1_min_l1_fills
	is_number(leg.gate1_wrapper.markout_floor_bps)
	leg.gate1_wrapper.markout_floor_bps == m.thresholds.gate1_markout_floor_bps
	object.get(leg.gate1_wrapper, "fail_closed_reason", null) == null
	valid_leg_l1(w, kind, d)

	# P1-10: Completed CPCV OOS paths and fold fraction matching provenance.py Gate 3.
	is_object(leg.cpcv)
	strict_pos_int_at([w, "legs", kind, d, "cpcv", "observed_oos_paths"])
	leg.cpcv.observed_oos_paths >= m.thresholds.cpcv_min_oos_paths
	leg.cpcv.observed_oos_paths <= 21
	is_number(leg.cpcv.min_test_fold_obs_fraction)
	leg.cpcv.min_test_fold_obs_fraction >= 0.25
	leg.cpcv.min_test_fold_obs_fraction <= 0.375

	# P1-11: Protective exit reserve >= 0.10 matching immutable risk.py:23.
	is_object(leg.risk_invariants)
	leg.risk_invariants.stop_frac == "0.0200"
	leg.risk_invariants.max_session_drawdown_pct == "-0.0150"
	valid_protective_exit_reserve(leg.risk_invariants.protective_exit_rate_reserve_pct)
	is_object(leg.shadow)
	is_bool_false(leg.shadow.harmful_shift_detected)
	valid_causality_counts_base(w, kind, d)
	valid_arm_all_strict_ints(w, kind, d)
	valid_falsification_block(w, kind, d, "falsification_1x", sched.side_1x, sched.rt_1x)
	valid_falsification_block(w, kind, d, "falsification_2x", sched.side_2x, sched.rt_2x)
	strict_pos_int_at([w, "legs", kind, d, "causality_counts", "bar_close", "checked"])
	leg.causality_counts.bar_close.checked >= leg.falsification_1x.n_obs
	leg.causality_counts.bar_close.checked >= leg.falsification_2x.n_obs
}

deny contains sprintf("%s %s: selected strategy leg is not promotion_eligible across 1x and 2x cost panels", [w, d]) if {
	some w in {"fit", "holdout"}
	some d in required_leg_keys
	not selected_leg_eligible_both_panels(w, d)
}

# --- Refit strictly inside FIT <= 2026-10-01; ZERO holdout refitting on ANY strategy or leg ---

fit_leg_refit_valid(strat, d) if {
	leg := input.fit.legs[strat][d]
	is_object(leg)
	is_object(leg.cpcv)
	is_bool_true(leg.cpcv.refit_per_fold)
	is_unique_nonempty_str_array(leg.cpcv.params_fitted)
}

holdout_leg_no_refit_valid(strat, d) if {
	leg := input.holdout.legs[strat][d]
	is_object(leg)
	is_object(leg.cpcv)
	is_bool_false(leg.cpcv.refit_per_fold)
	is_array(leg.cpcv.params_fitted)
	count(leg.cpcv.params_fitted) == 0
}

deny contains sprintf("fit %s %s: CPCV must refit per fold inside FIT <= 2026-10-01", [strat, d]) if {
	is_object(input.fit)
	is_object(input.fit.legs)
	some strat, strat_legs in input.fit.legs
	is_object(strat_legs)
	some d, _ in strat_legs
	not fit_leg_refit_valid(strat, d)
}

deny contains sprintf("holdout %s %s: CPCV must not refit per fold or record params_fitted outside FIT <= 2026-10-01", [strat, d]) if {
	is_object(input.holdout)
	is_object(input.holdout.legs)
	some strat, strat_legs in input.holdout.legs
	is_object(strat_legs)
	some d, _ in strat_legs
	not holdout_leg_no_refit_valid(strat, d)
}

# --- Strictly positive path-keyed CPCV purge & embargo >= label_horizon_ns ---

valid_cpcv_bounds(w, strat, d) if {
	leg := input[w].legs[strat][d]
	is_object(leg)
	c := leg.cpcv
	is_object(c)
	strict_pos_int_at([w, "legs", strat, d, "cpcv", "label_horizon_ns"])
	strict_pos_int_at([w, "legs", strat, d, "cpcv", "purge_min_ns"])
	strict_pos_int_at([w, "legs", strat, d, "cpcv", "embargo_min_ns"])
	c.purge_min_ns >= c.label_horizon_ns
	c.embargo_min_ns >= c.label_horizon_ns
}

deny contains sprintf("%s %s %s: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns", [w, strat, d]) if {
	some w in {"fit", "holdout"}
	is_object(input[w])
	is_object(input[w].legs)
	some strat, strat_legs in input[w].legs
	is_object(strat_legs)
	some d, _ in strat_legs
	not valid_cpcv_bounds(w, strat, d)
}
