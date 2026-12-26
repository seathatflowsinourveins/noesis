package causal_promotion

import rego.v1

# Fail closed: admit is true only when every required artifact, seal, causal clock,
# SPA arm membership, selected-leg 1x/2x eligibility, and strict type check holds.
default admit := false

risk_sha := "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

v2_manifest_schema := "tier0.unified-sota-backtest-manifest.v2"

forward_manifest_schemas := {v2_manifest_schema, "tier0.forward-eval-manifest.v1"}

fit_start_ns := 1704067200000000000

fit_end_ns := 1790899199999999999

holdout_start_ns := 1790899200000000000

wall_ns := 1792108799999999999

min_leg_trades := 48

min_vendor_delisted_availability := 0.95

min_backtest_universe_delisted_coverage := 0.95

active_directions := {"LONG", "SHORT"}

causality_buckets := {"bar_close", "finra_t1_lag", "sec_acceptance"}

# Field-keyed strict integer guards avoid both Rego's cross-type ordering
# (`null < bool < number < string`) and OPA's equal-number function-memoization
# bleed across `0` vs `0.0` / `48` vs `48.0`.
is_int_field(obj, key) if {
	is_object(obj)
	key in object.keys(obj)
	v := obj[key]
	is_number(v)
	v == floor(v)
	regex.match(`^-?(?:0|[1-9][0-9]*)$`, json.marshal(v))
}

is_pos_int_field(obj, key) if {
	is_int_field(obj, key)
	obj[key] > 0
}

is_nonneg_int_field(obj, key) if {
	is_int_field(obj, key)
	obj[key] >= 0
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

canonical_manifest_sha256(m) := crypto.sha256(json.marshal(object.remove(m, ["manifest_sha256"]))) if {
	is_object(m)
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

# Named required checks: any missing, untyped, null, or failing field emits a denial.
checks["evaluation clock missing or not after causal wall"] if {
	is_object(input)
	is_object(input.admission)
	is_int_field(input.admission, "evaluation_utc_ns")
	input.admission.evaluation_utc_ns > wall_ns
}

checks["fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows"] if {
	is_object(input)
	is_object(input.fit)
	f := input.fit
	f.schema_version == v2_manifest_schema
	f.window == "FIT"
	is_bool_false(f.synthetic)
	is_int_field(f, "max_input_ts_ns")
	f.max_input_ts_ns >= fit_start_ns
	f.max_input_ts_ns <= fit_end_ns
	is_int_field(f, "max_label_end_ns")
	f.max_label_end_ns >= fit_start_ns
	f.max_label_end_ns <= fit_end_ns
	is_int_field(f, "universe_selected_at_ns")
	f.universe_selected_at_ns >= fit_start_ns
	f.universe_selected_at_ns <= fit_end_ns
	is_int_field(f, "holdout_rows_accessed")
	f.holdout_rows_accessed == 0
	is_int_field(f, "post_wall_rows_accessed")
	f.post_wall_rows_accessed == 0
	object.get(f, "parent_manifest_sha256", null) == null
}

# P1-1: Holdout custody allows ONLY (a) preserved untouched sealed October holdout
# (2026-10-02..2026-10-15, zero new reads/derivatives) OR (b) a formally superseded
# non-overlapping forward evaluation window (> 2026-10-15) under an accepted MADR 4.0
# superseding ADR with >= 2 distinct custodian sign-offs.
valid_holdout_custody if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	c := input.admission.holdout_custody
	is_object(c)
	c.mode == "preserved_sealed_october"
	is_int_field(c, "new_october_reads")
	c.new_october_reads == 0
	is_bool_false(c.derivative_october_testing)
	h := input.holdout
	h.schema_version == v2_manifest_schema
	h.window == "HOLDOUT"
	is_bool_false(h.synthetic)
	is_sha256(h.parent_manifest_sha256)
	h.parent_manifest_sha256 == input.fit.manifest_sha256
	is_sha256(h.prereg_sha256)
	h.prereg_sha256 == input.fit.prereg_sha256
	is_int_field(h, "max_input_ts_ns")
	h.max_input_ts_ns >= holdout_start_ns
	h.max_input_ts_ns <= wall_ns
	is_int_field(h, "max_label_end_ns")
	h.max_label_end_ns >= holdout_start_ns
	h.max_label_end_ns <= wall_ns
	is_pos_int_field(h, "holdout_rows_accessed")
	is_int_field(h, "post_wall_rows_accessed")
	h.post_wall_rows_accessed == 0
}

valid_custodian_signoff(s, eval_ns) if {
	is_object(s)
	is_nonempty_str(s.custodian_id)
	is_sha256(s.attestation_sha256)
	is_int_field(s, "signed_at_ns")
	s.signed_at_ns > wall_ns
	s.signed_at_ns <= eval_ns
}

valid_holdout_custody if {
	is_object(input)
	is_object(input.fit)
	is_object(input.holdout)
	is_object(input.admission)
	is_int_field(input.admission, "evaluation_utc_ns")
	eval_ns := input.admission.evaluation_utc_ns
	c := input.admission.holdout_custody
	is_object(c)
	c.mode == "superseded_forward_window"
	is_string(c.superseding_adr_id)
	regex.match(`^ADR-[0-9]{4}$`, c.superseding_adr_id)
	c.superseding_adr_status == "accepted"
	is_array(c.dual_custodian_signoff)
	count(c.dual_custodian_signoff) >= 2
	every s in c.dual_custodian_signoff {
		valid_custodian_signoff(s, eval_ns)
	}
	count({trim_space(s.custodian_id) | some s in c.dual_custodian_signoff}) >= 2
	is_int_field(c, "new_october_reads")
	c.new_october_reads == 0
	is_bool_false(c.derivative_october_testing)
	h := input.holdout
	h.schema_version in forward_manifest_schemas
	h.window == "FORWARD_EVAL"
	is_bool_false(h.synthetic)
	is_sha256(h.parent_manifest_sha256)
	h.parent_manifest_sha256 == input.fit.manifest_sha256
	is_sha256(h.prereg_sha256)
	h.prereg_sha256 == input.fit.prereg_sha256
	is_int_field(h, "holdout_rows_accessed")
	h.holdout_rows_accessed == 0
	is_int_field(h, "window_start_ns")
	h.window_start_ns > wall_ns
	is_int_field(input.fit, "max_label_end_ns")
	h.window_start_ns > input.fit.max_label_end_ns
	is_int_field(h, "max_input_ts_ns")
	h.max_input_ts_ns >= h.window_start_ns
	h.max_input_ts_ns <= eval_ns
	is_int_field(h, "max_label_end_ns")
	h.max_label_end_ns >= h.window_start_ns
	h.max_label_end_ns <= eval_ns
}

checks["holdout: custody boundary, hash chain, or timestamp bounds invalid"] if {
	valid_holdout_custody
}

# P1-3: Canonical seal verification on BOTH FIT and HOLDOUT manifests, requiring
# 64-char SHA-256 digests, Draft 2020-12 schema + provenance v2 validation booleans,
# recomputed-seal equality, and direct in-policy SHA-256 verification.
valid_manifest_seal(w) if {
	is_object(input)
	is_object(input.admission)
	is_object(input.admission.manifest_seals)
	m := input[w]
	seal := input.admission.manifest_seals[w]
	is_object(m)
	is_object(seal)
	is_sha256(m.manifest_sha256)
	is_sha256(m.prereg_sha256)
	is_sha256(m.dataset_digest)
	is_sha256(m.cost_table_sha256)
	is_sha256(m.universe_sha256)
	is_bool_true(seal.schema_draft_2020_12_valid)
	is_bool_true(seal.provenance_v2_validated)
	is_sha256(seal.verified_canonical_sha256)
	m.manifest_sha256 == seal.verified_canonical_sha256
	m.manifest_sha256 == canonical_manifest_sha256(m)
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

# P1-4: Exact preregistered SPA arm set equality, selected strategy ID membership,
# active leg specification, and passing joint SPA panels across 1x and 2x costs.
valid_joint_spa_manifest(m) if {
	is_object(m)
	is_object(m.thresholds)
	is_number(m.thresholds.spa_alpha)
	m.thresholds.spa_alpha > 0
	m.thresholds.spa_alpha < 1
	is_object(m.joint_spa)
	every panel in [m.joint_spa["1x"], m.joint_spa["2x"]] {
		is_object(panel)
		is_pos_int_field(panel, "spa_n_dates")
		is_number(panel.spa_p_upper)
		panel.spa_p_upper >= 0
		panel.spa_p_upper < m.thresholds.spa_alpha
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
	valid_joint_spa_manifest(input.fit)
	valid_joint_spa_manifest(input.holdout)
}

# P1-2: Enforce observed public SEC dissemination clock with strictly positive
# dissemination lag and MEF/POS 462B compliance (no bare acceptance timestamps).
checks["SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance"] if {
	is_object(input)
	is_object(input.admission)
	is_int_field(input.admission, "evaluation_utc_ns")
	sc := input.admission.sec_clock
	is_object(sc)
	sc.clock_mode == "observed_public_dissemination"
	is_bool_true(sc.raw_acceptance_as_public_forbidden)
	is_bool_true(sc.mef_and_pos_462b_exceptions_handled)
	is_bool_true(sc.zero_pre_dissemination_reads)
	is_pos_int_field(sc, "dissemination_lag_ns")
	is_pos_int_field(sc, "accepted_ts_ns")
	sc.accepted_ts_ns <= input.admission.evaluation_utc_ns
	is_pos_int_field(sc, "observed_public_ts_ns")
	sc.observed_public_ts_ns <= input.admission.evaluation_utc_ns
	sc.observed_public_ts_ns >= sc.accepted_ts_ns + sc.dissemination_lag_ns
}

checks["FINRA files are not first-seen vintages or weekly ATS used as trigger"] if {
	is_object(input)
	is_object(input.admission)
	input.admission.finra_vintage == "first-seen"
	is_nonempty_str(input.admission.ats_weekly_role)
	input.admission.ats_weekly_role != "trigger"
}

checks["corporate actions are not keyed by knowledge time"] if {
	is_object(input)
	is_object(input.admission)
	input.admission.corporate_actions_key == "knowledge-time"
}

# P2-2 + P1-6: Separate vendor delisted availability (ADR-0048 pilot P1) from
# actual backtest universe delisted coverage, rejecting strings like "unknown".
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

# P1-5: Chronological decision-time training strictly before test folds (no symmetric
# future-fold leakage from skfolio CPCV) plus ET trade-date PBO alignment.
checks["CPCV causality: chronological decision-time training required"] if {
	is_object(input)
	is_object(input.admission)
	cc := input.admission.cpcv_causality
	is_object(cc)
	is_bool_true(cc.chronological_train_strictly_before_test)
	is_bool_true(cc.symmetric_future_train_folds_forbidden)
	is_bool_true(cc.pbo_date_aligned_et)
}

prospective_leg_meets_floor(p, "LONG") if p.long_trades >= min_leg_trades

prospective_leg_meets_floor(p, "SHORT") if p.short_trades >= min_leg_trades

# P1-6: Strictly typed, non-future prospective PAPER evidence bound to receipts.
checks["prospective PAPER evidence missing, untyped, future-dated, or incomplete"] if {
	is_object(input)
	is_object(input.fit)
	is_object(input.admission)
	is_int_field(input.admission, "evaluation_utc_ns")
	eval_ns := input.admission.evaluation_utc_ns
	p := input.admission.prospective
	is_object(p)
	is_int_field(p, "prereg_registered_ns")
	p.prereg_registered_ns > wall_ns
	p.prereg_registered_ns <= eval_ns
	is_int_field(p, "first_decision_ts_ns")
	p.first_decision_ts_ns > wall_ns
	p.first_decision_ts_ns > p.prereg_registered_ns
	p.first_decision_ts_ns <= eval_ns
	is_int_field(p, "last_decision_ts_ns")
	p.last_decision_ts_ns >= p.first_decision_ts_ns
	p.last_decision_ts_ns <= eval_ns
	is_sha256(p.prereg_sha256)
	p.prereg_sha256 == input.fit.prereg_sha256
	is_sha256(p.decision_ledger_sha256)
	is_sha256(p.receipt_bundle_sha256)
	is_nonneg_int_field(p, "long_trades")
	is_nonneg_int_field(p, "short_trades")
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
	"evaluation clock missing or not after causal wall",
	"fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows",
	"holdout: custody boundary, hash chain, or timestamp bounds invalid",
	"canonical seals: invalid SHA-256 digests, Draft 2020-12 validity, or seal mismatch",
	"risk kernel digest mismatch",
	"live execution must stay false and target lane must be paper",
	"manifests are not promotion eligible",
	"SPA arm membership mismatch or selected strategy unbound",
	"SEC clock must enforce observed public dissemination with positive lag and MEF/POS 462B compliance",
	"FINRA files are not first-seen vintages or weekly ATS used as trigger",
	"corporate actions are not keyed by knowledge time",
	"delisted availability or backtest universe delisted coverage invalid or below floor",
	"CPCV causality: chronological decision-time training required",
	"prospective PAPER evidence missing, untyped, future-dated, or incomplete",
	"owner confirmation missing",
}

deny contains msg if {
	some msg in required
	not checks[msg]
}

# P1-4: Selected strategy active leg eligibility across BOTH 1x and 2x cost panels.
valid_causality_counts(cc) if {
	is_object(cc)
	every bucket in causality_buckets {
		b := cc[bucket]
		is_object(b)
		is_nonneg_int_field(b, "checked")
		is_int_field(b, "unchecked")
		b.unchecked == 0
		is_int_field(b, "violations")
		b.violations == 0
	}
}

selected_leg_eligible_both_panels(m, d) if {
	is_object(m)
	is_object(m.thresholds)
	is_number(m.thresholds.spa_alpha)
	m.thresholds.spa_alpha > 0
	m.thresholds.spa_alpha < 1
	is_object(m.legs)
	is_object(m.legs[input.admission.kind])
	leg := m.legs[input.admission.kind][d]
	is_object(leg)
	is_bool_true(leg.promotion_eligible)
	is_bool_true(leg.joint_spa_member_1x)
	is_bool_true(leg.joint_spa_member_2x)
	is_object(leg.gates)
	is_bool_true(leg.gates.all_passed)
	is_object(leg.shadow)
	is_bool_false(leg.shadow.harmful_shift_detected)
	valid_causality_counts(leg.causality_counts)
	every fb in [leg.falsification_1x, leg.falsification_2x] {
		is_object(fb)
		is_int_field(fb, "n_obs")
		fb.n_obs >= min_leg_trades
		is_number(fb.sharpe)
		fb.sharpe > 0
		is_number(fb.spa_p_upper)
		fb.spa_p_upper >= 0
		fb.spa_p_upper < m.thresholds.spa_alpha
		is_number(fb.hac_t_minus_hlz_hurdle)
		fb.hac_t_minus_hlz_hurdle >= 0
	}
}

deny contains sprintf("%s %s: selected strategy leg is not promotion_eligible across 1x and 2x cost panels", [w, d]) if {
	some w in {"fit", "holdout"}
	some d in selected_active_legs
	not selected_leg_eligible_both_panels(input[w], d)
}

# P1-1: Refit per fold strictly inside FIT <= 2026-10-01; NEVER refit on holdout.
fit_refit(d) if {
	is_object(input.fit)
	is_object(input.fit.legs)
	is_object(input.fit.legs[input.admission.kind])
	is_object(input.fit.legs[input.admission.kind][d])
	is_object(input.fit.legs[input.admission.kind][d].cpcv)
	is_bool_true(input.fit.legs[input.admission.kind][d].cpcv.refit_per_fold)
}

holdout_no_refit(d) if {
	is_object(input.holdout)
	is_object(input.holdout.legs)
	is_object(input.holdout.legs[input.admission.kind])
	is_object(input.holdout.legs[input.admission.kind][d])
	is_object(input.holdout.legs[input.admission.kind][d].cpcv)
	is_bool_false(input.holdout.legs[input.admission.kind][d].cpcv.refit_per_fold)
}

deny contains sprintf("fit %s: CPCV must refit per fold inside FIT <= 2026-10-01", [d]) if {
	some d in selected_active_legs
	not fit_refit(d)
}

deny contains sprintf("holdout %s: CPCV must not refit per fold outside FIT <= 2026-10-01", [d]) if {
	some d in selected_active_legs
	not holdout_no_refit(d)
}

# P1-5: Strictly positive CPCV purge and embargo durations, both >= label_horizon_ns.
valid_cpcv_bounds(m, d) if {
	is_object(m)
	is_object(m.legs)
	is_object(m.legs[input.admission.kind])
	is_object(m.legs[input.admission.kind][d])
	c := m.legs[input.admission.kind][d].cpcv
	is_object(c)
	is_pos_int_field(c, "label_horizon_ns")
	is_pos_int_field(c, "purge_min_ns")
	is_pos_int_field(c, "embargo_min_ns")
	c.purge_min_ns >= c.label_horizon_ns
	c.embargo_min_ns >= c.label_horizon_ns
}

deny contains sprintf("%s %s: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns", [w, d]) if {
	some w in {"fit", "holdout"}
	some d in selected_active_legs
	not valid_cpcv_bounds(input[w], d)
}
