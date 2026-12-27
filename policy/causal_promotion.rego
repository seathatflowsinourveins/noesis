package causal_promotion

import rego.v1

# Fail closed: admit is true only when every required artifact, canonical seal,
# direct manifest field, causal clock, SPA arm membership, FIT==HOLDOUT==PAPER
# strategy identity, chronological CPCV split evidence, and path-keyed strict
# type check holds.
default admit := false

risk_sha := "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

v2_manifest_schema := "tier0.unified-sota-backtest-manifest.v2"

forward_manifest_schemas := {v2_manifest_schema, "tier0.forward-eval-manifest.v1"}

required_top_level_keys := {
	"fit",
	"holdout",
	"fit_canonical_json",
	"holdout_canonical_json",
	"admission",
}

allowed_top_level_keys := required_top_level_keys | {"accepted_superseding_adrs"}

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

active_directions := {"LONG", "SHORT"}

required_leg_keys := {"LONG", "SHORT", "COMBINED"}

causality_buckets := {"bar_close", "finra_t1_lag", "sec_acceptance"}

allowed_ats_weekly_roles := {"context"}

allowed_spa_alphas := {0.05, 0.025, 0.02, 0.01, 0.005, 0.001}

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

# P1-9: Full unique JSON-path strict integer guards avoid both Rego's cross-type
# ordering (`null < bool < number < string`) and OPA's equal-number function
# memoization across equal-valued nested objects (e.g., LONG vs SHORT floats).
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

# P1-7: Reject uniform/placeholder 64-hex digests such as 64 zeroes or repeated hex digits.
is_non_placeholder_sha256(x) if {
	is_sha256(x)
	count({ch | some ch in split(x, "")}) >= 2
}

is_nonempty_str(x) if {
	is_string(x)
	count(trim_space(x)) > 0
}

is_ascii_identifier(x) if {
	is_string(x)
	regex.match(`^[A-Za-z0-9_.:-]+$`, x)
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

prospective_lineage_sha256(p) := crypto.sha256(json.marshal({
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

# --- Top-level closed schema & trusted evaluation clock (P1-10) ---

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

# --- P1-4 + P1-10: Direct manifest structure, split_config, thresholds, and timestamps ---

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
	is_object(m.offline_attestation)
	is_bool_true(m.offline_attestation.network_isolated)
	is_bool_false(m.offline_attestation.mlflow_endpoint_contacted)
	is_bool_false(m.offline_attestation.xerj_endpoint_contacted)
	is_object(m.thresholds)
	is_number(m.thresholds.dsr_min)
	m.thresholds.dsr_min == 0.95
	is_number(m.thresholds.pbo_max)
	m.thresholds.pbo_max == 0.5
	is_number(m.thresholds.spa_alpha)
	m.thresholds.spa_alpha in allowed_spa_alphas
	strict_int_at([w, "thresholds", "cpcv_min_samples"])
	m.thresholds.cpcv_min_samples == min_leg_trades
	strict_int_at([w, "thresholds", "cpcv_min_oos_paths"])
	m.thresholds.cpcv_min_oos_paths == 16
	m.thresholds.max_stop_loss_pct == "0.0200"
	m.thresholds.max_session_drawdown_pct == "-0.0150"
}

checks["manifest structure, split_config, thresholds, or generated_at_ns invalid"] if {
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
}

# --- FIT window bounds & universe monotonicity (P1-1, P1-10) ---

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

# --- P1-1 & P1-2: Holdout custody (sealed October OR grounded prior-authorized forward window) ---

valid_holdout_custody if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	c := input.admission.holdout_custody
	is_object(c)
	c.mode == "preserved_sealed_october"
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

valid_custodian_signoff(idx, authorized_at_ns, window_start_ns, eval_ns) if {
	s := input.admission.holdout_custody.dual_custodian_signoff[idx]
	is_object(s)
	is_nonempty_str(s.custodian_id)
	is_non_placeholder_sha256(s.attestation_sha256)
	strict_int_at(["admission", "holdout_custody", "dual_custodian_signoff", idx, "signed_at_ns"])
	s.signed_at_ns > wall_ns
	s.signed_at_ns <= authorized_at_ns
	s.signed_at_ns <= window_start_ns
	s.signed_at_ns <= eval_ns
}

valid_holdout_custody if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	is_object(input.accepted_superseding_adrs)
	strict_int_at(["admission", "evaluation_utc_ns"])
	eval_ns := input.admission.evaluation_utc_ns
	c := input.admission.holdout_custody
	is_object(c)
	c.mode == "superseded_forward_window"
	is_string(c.superseding_adr_id)

	# Reject synthetic ADR-0000 and pre-existing <= ADR-0062 IDs; require grounded registry entry.
	regex.match(`^ADR-(?:006[3-9]|00[7-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3})$`, c.superseding_adr_id)
	c.superseding_adr_id in object.keys(input.accepted_superseding_adrs)
	reg := input.accepted_superseding_adrs[c.superseding_adr_id]
	is_object(reg)
	reg.adr_id == c.superseding_adr_id
	reg.status == "Accepted"
	reg.supersedes == "ADR-0050"
	is_non_placeholder_sha256(reg.adr_sha256)
	strict_int_at(["accepted_superseding_adrs", c.superseding_adr_id, "authorized_at_ns"])
	c.superseding_adr_status == "Accepted"
	is_non_placeholder_sha256(c.superseding_adr_sha256)
	c.superseding_adr_sha256 == reg.adr_sha256
	strict_int_at(["admission", "holdout_custody", "authorized_at_ns"])
	c.authorized_at_ns == reg.authorized_at_ns
	strict_int_at(["admission", "holdout_custody", "new_october_reads"])
	c.new_october_reads == 0
	is_bool_false(c.derivative_october_testing)
	h := input.holdout
	h.schema_version in forward_manifest_schemas
	h.window == "FORWARD_EVAL"
	is_bool_false(h.synthetic)
	is_non_placeholder_sha256(h.parent_manifest_sha256)
	h.parent_manifest_sha256 == input.fit.manifest_sha256
	is_non_placeholder_sha256(h.prereg_sha256)
	h.prereg_sha256 == input.fit.prereg_sha256
	strict_int_at(["holdout", "holdout_rows_accessed"])
	h.holdout_rows_accessed == 0
	strict_nonneg_int_at(["holdout", "post_wall_rows_accessed"])
	strict_int_at(["holdout", "window_start_ns"])
	h.window_start_ns > wall_ns
	strict_int_at(["fit", "max_label_end_ns"])
	h.window_start_ns > input.fit.max_label_end_ns

	# Prior authorization strictly before/at forward window start (zero post-hoc supersession).
	reg.authorized_at_ns > wall_ns
	reg.authorized_at_ns <= h.window_start_ns
	reg.authorized_at_ns <= eval_ns
	is_array(c.dual_custodian_signoff)
	count(c.dual_custodian_signoff) >= 2
	every idx, _ in c.dual_custodian_signoff {
		valid_custodian_signoff(idx, reg.authorized_at_ns, h.window_start_ns, eval_ns)
	}
	count({lower(trim_space(s.custodian_id)) | some s in c.dual_custodian_signoff}) == count(c.dual_custodian_signoff)
	count({s.attestation_sha256 | some s in c.dual_custodian_signoff}) == count(c.dual_custodian_signoff)
	strict_int_at(["holdout", "max_input_ts_ns"])
	h.max_input_ts_ns >= h.window_start_ns
	h.max_input_ts_ns <= eval_ns
	strict_int_at(["holdout", "max_label_end_ns"])
	h.max_label_end_ns >= h.max_input_ts_ns
	h.max_label_end_ns <= eval_ns
}

checks["holdout: custody boundary, hash chain, or timestamp bounds invalid"] if {
	valid_holdout_custody
}

# --- P1-3 & P1-5: Canonical raw JSON seal verification matching Python provenance.py ---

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

	# Require printable ASCII compact JSON matching Python json.dumps(..., ensure_ascii=True, separators=(",", ":"))
	# and forbid Go json.marshal HTML escapes (\u0026, \u003c, \u003e) that diverge from provenance.py.
	regex.match(`^[\x20-\x7e]+$`, raw_json)
	not regex.match(`(?:^|[^\\])(?:\\\\)*\\u00(?:26|3[cCeE])`, raw_json)
	json.is_valid(raw_json)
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
	parsed := json.unmarshal(raw_json)
	is_object(parsed)
	not "manifest_sha256" in object.keys(parsed)
	parsed == object.remove(m, ["manifest_sha256"])
}

checks["canonical seals: invalid SHA-256 digests, Draft 2020-12 validity, or seal mismatch"] if {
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

# --- P1-4 & P1-6: SPA arm membership bound directly to fit.legs & holdout.legs across 1x/2x ---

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
		strict_pos_int_at([w, "joint_spa", panel_key, "spa_n_dates"])
		is_number(panel.spa_p_upper)
		panel.spa_p_upper >= 0
		panel.spa_p_upper < m.thresholds.spa_alpha
	}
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

# --- P1-3: SEC observed public dissemination clock bound per-event to decision time ---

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

# --- P1-11: Strict allowlist for FINRA ATS weekly role ---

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

# --- P2-2 + P1-6: Delisted availability vs backtest universe delisted coverage ---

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

# --- P1-8: Verifiable per-split chronological CPCV evidence + ET trade-date PBO ---

valid_cpcv_split(idx, kind) if {
	sp := input.admission.cpcv_causality.splits[idx]
	is_object(sp)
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
	every d in required_leg_keys {
		c := input.fit.legs[kind][d].cpcv
		is_object(c)
		strict_pos_int_at(["fit", "legs", kind, d, "cpcv", "purge_min_ns"])
		strict_pos_int_at(["fit", "legs", kind, d, "cpcv", "label_horizon_ns"])
		sp.train_max_ts_ns + c.purge_min_ns <= sp.test_min_ts_ns
		sp.train_max_ts_ns + c.label_horizon_ns <= sp.test_min_ts_ns
	}
}

checks["CPCV causality: verifiable per-split chronological decision-time training and ET PBO alignment required"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.fit.legs)
	is_object(input.admission)
	is_nonempty_str(input.admission.kind)
	is_object(input.fit.legs[input.admission.kind])
	cc := input.admission.cpcv_causality
	is_object(cc)
	is_bool_true(cc.chronological_train_strictly_before_test)
	is_bool_true(cc.symmetric_future_train_folds_forbidden)
	is_bool_true(cc.pbo_date_aligned_et)
	strict_pos_int_at(["admission", "cpcv_causality", "pbo_common_et_trade_dates"])
	cc.pbo_common_et_trade_dates >= min_leg_trades
	is_array(cc.splits)
	count(cc.splits) >= 1
	every idx, _ in cc.splits {
		valid_cpcv_split(idx, input.admission.kind)
	}
}

# --- P1-7: Exact FIT == HOLDOUT strategy identity binding across LONG, SHORT, COMBINED ---

checks["selected strategy FIT and HOLDOUT identity mismatch (definition_id, params_sha256, source_sha256)"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	is_nonempty_str(input.admission.kind)
	kind := input.admission.kind
	is_object(input.fit.legs)
	is_object(input.fit.legs[kind])
	is_object(input.holdout.legs)
	is_object(input.holdout.legs[kind])
	every d in required_leg_keys {
		fl := input.fit.legs[kind][d]
		hl := input.holdout.legs[kind][d]
		is_object(fl)
		is_object(hl)
		is_ascii_identifier(fl.definition_id)
		fl.definition_id == hl.definition_id
		is_non_placeholder_sha256(fl.params_sha256)
		fl.params_sha256 == hl.params_sha256
		is_non_placeholder_sha256(fl.source_sha256)
		fl.source_sha256 == hl.source_sha256
	}
}

prospective_leg_meets_floor(p, "LONG") if p.long_trades >= min_leg_trades

prospective_leg_meets_floor(p, "SHORT") if p.short_trades >= min_leg_trades

# --- P1-6 & P1-7: Strictly typed, non-future, identity-bound prospective PAPER evidence ---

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
	p.selected_strategy_id == input.admission.selected_strategy_id
	is_object(p.leg_identities)
	object.keys(p.leg_identities) == required_leg_keys
	every d in required_leg_keys {
		li := p.leg_identities[d]
		fl := input.fit.legs[kind][d]
		is_object(li)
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
	is_non_placeholder_sha256(p.decision_ledger_sha256)
	is_non_placeholder_sha256(p.receipt_bundle_sha256)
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
	"manifest structure, split_config, thresholds, or generated_at_ns invalid",
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows",
	"holdout: custody boundary, hash chain, or timestamp bounds invalid",
	"canonical seals: invalid SHA-256 digests, Draft 2020-12 validity, or seal mismatch",
	"risk kernel digest mismatch",
	"live execution must stay false and target lane must be paper",
	"manifests are not promotion eligible",
	"SPA arm membership mismatch or selected strategy unbound",
	"SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance",
	"FINRA files are not first-seen vintages or weekly ATS role not allowlisted",
	"corporate actions are not keyed by knowledge time",
	"delisted availability or backtest universe delisted coverage invalid or below floor",
	"CPCV causality: verifiable per-split chronological decision-time training and ET PBO alignment required",
	"selected strategy FIT and HOLDOUT identity mismatch (definition_id, params_sha256, source_sha256)",
	"prospective PAPER evidence missing, untyped, future-dated, unbound to strategy revision, or incomplete",
	"owner confirmation missing",
}

deny contains msg if {
	some msg in required
	not checks[msg]
}

# --- P1-4, P1-7, P1-9: Direct causality, 6-gate, DSR, canonical 1x/2x cost schedule checks ---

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

expected_l1_side := {
	"LONG": "BUY",
	"SHORT": "SELL",
}

valid_leg_l1(leg, "COMBINED") if {
	object.get(leg, "l1", null) == null
}

valid_leg_l1(leg, d) if {
	d in active_directions
	is_object(leg.l1)
	leg.l1.side == expected_l1_side[d]
	is_object(leg.l1.replay_audit)
	is_bool_true(leg.l1.replay_audit.set_gate1_eligible)
	is_array(leg.l1.replay_audit.gate1_ineligible_reasons)
	count(leg.l1.replay_audit.gate1_ineligible_reasons) == 0
	is_array(leg.l1.replay_audit.order_outcomes)
	count([o | some o in leg.l1.replay_audit.order_outcomes; is_bool_true(o.gate1_eligible); o.status == "filled"]) >= leg.gate1_wrapper.min_l1_fills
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
	is_ratio(fb.pbo)
	fb.pbo <= m.thresholds.pbo_max
	is_ratio(fb.spa_p_consistent)
	is_ratio(fb.spa_p_upper)
	fb.spa_p_consistent <= fb.spa_p_upper
	fb.spa_p_upper < m.thresholds.spa_alpha
	is_number(fb.hac_t_minus_hlz_hurdle)
	fb.hac_t_minus_hlz_hurdle >= 0
	fb.cost_bps_per_side == expected_side_bps
	fb.cost_bps_round_trip == expected_rt_bps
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
	leg.gate1_wrapper.min_l1_fills >= 16
	object.get(leg.gate1_wrapper, "fail_closed_reason", null) == null
	valid_leg_l1(leg, d)
	is_object(leg.risk_invariants)
	leg.risk_invariants.stop_frac == "0.0200"
	leg.risk_invariants.max_session_drawdown_pct == "-0.0150"
	is_object(leg.shadow)
	is_bool_false(leg.shadow.harmful_shift_detected)
	valid_causality_counts_base(w, kind, d)
	valid_falsification_block(w, kind, d, "falsification_1x", sched.side_1x, sched.rt_1x)
	valid_falsification_block(w, kind, d, "falsification_2x", sched.side_2x, sched.rt_2x)

	# P1-4: Selected strategy bar_close causality coverage must be positive and match n_obs.
	strict_pos_int_at([w, "legs", kind, d, "causality_counts", "bar_close", "checked"])
	leg.causality_counts.bar_close.checked >= leg.falsification_1x.n_obs
	leg.causality_counts.bar_close.checked >= leg.falsification_2x.n_obs
}

deny contains sprintf("%s %s: selected strategy leg is not promotion_eligible across 1x and 2x cost panels", [w, d]) if {
	some w in {"fit", "holdout"}
	some d in required_leg_keys
	not selected_leg_eligible_both_panels(w, d)
}

# --- P1-1: Refit strictly inside FIT <= 2026-10-01; ZERO holdout refitting on ANY strategy or leg ---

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

# --- P1-5 & P1-9: Strictly positive path-keyed CPCV purge & embargo >= label_horizon_ns ---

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
