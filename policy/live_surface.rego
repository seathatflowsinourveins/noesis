package live_surface

import rego.v1

unit_path := "docker/systemd/tier0-live-supervisor.service"
manifest_path := "LIVE_E2E_STAGE_MANIFEST.json"
workflow_path := ".github/workflows/policy-gate.yml"
execution := "LIVE_EXECUTION_ENABLED"
micro := "TIER0_LIVE_MICRO_1SHARE_ENABLED"
sizing := {"TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED"}
caps := {"TIER0_LIVE_MAX_NOTIONAL_PCT": 0.20, "TIER0_LIVE_RISK_PER_TRADE_PCT": 0.0050, "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT": 0.60}
switches := {execution, micro} | sizing
names := switches | object.keys(caps)
ids := ["record", "shared_sizer", "sim_e2e", "protection"]

# Each surface is its base text with typed holes. The template keeps each
# flag's key, its leading separator and every other byte of the base. The head
# never supplies the reference.
flag_names := concat("|", sort(names))
holes := sprintf(`(^|[ \t\n])(%s)=([^ \t\n]*)`, [flag_names])

# The unit's eighth hole is the value of its one Description= line, which
# carries the stage text a promotion updates. The value class is the type: a
# CR, NUL, tab or backslash stays in the compared text.
stage := `(?m)^Description=[^\\\x00-\x1f\x7f-\x9f]*`
stage_lines := {"unit": 1, "live_up": 0}

masked(surface) := regex.replace(surface.launch, stage, "Description=") if is_string(surface.launch)

assignments(surface) := regex.find_all_string_submatch_n(holes, masked(surface), -1)

flags(surface) := values if {
	matches := assignments(surface)

	# Count assignment names separately so a quoted duplicate also invalidates the base.
	count(regex.find_n(sprintf(`\b(?:%s)=`, [flag_names]), masked(surface), -1)) == count(names)
	{m[2] | some m in matches} == names
	values := {m[2]: m[3] | some m in matches}
	every k in switches { values[k] in {"true", "false"} }
	every k in object.keys(caps) { regex.match(`^(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)$`, values[k]) }
}

# The launch text with its holes. The justfile's lines outside recipe bodies
# (fixed, J1) are compared on their own, so each part has its own denial.
template(surface) := [regex.split(holes, masked(surface)), labels] if {
	flags(surface)
	labels := [[m[1], m[2]] | some m in assignments(surface)]
}

# A line ending in a backslash anywhere before Description= could continue into
# it (systemd skips comment lines inside a continuation), so the stage text
# would reach that line's directive.
well_formed(p, surface) if {
	template(surface)
	count(regex.find_n(stage, surface.launch, -1)) == stage_lines[p]
	not regex.match(`(?ms)\\\r?\n.*^Description=`, surface.launch)
}

matches_base(p) if template(input[p]) == template(input[concat("", ["base_", p])])

fixed_matches_base(p) if input[p].fixed == input[concat("", ["base_", p])].fixed

surfaces := {"unit", "live_up"}

stale(p) if {
	input[p] == input[concat("", ["previous_", p])]
	input[p] != input[concat("", ["base_", p])]
}

deny contains sprintf("%s: branch is behind main's launcher; update the branch", [p]) if {
	some p in surfaces
	stale(p)
}

deny contains sprintf("%s: base launch must have exactly one typed assignment for each governed value", [p]) if {
	some p in surfaces
	not well_formed(p, input[concat("", ["base_", p])])
}

deny contains sprintf("%s: launch text differs from the base beyond the governed values; this gate cannot evaluate a restructured launcher", [p]) if {
	some p in surfaces
	not stale(p)
	well_formed(p, input[concat("", ["base_", p])])
	not matches_base(p)
}

deny contains "justfile: a line outside recipe bodies changed (settings, exports, variables and aliases reach live-up); review it" if {
	not stale("live_up")
	well_formed("live_up", input.base_live_up)
	not fixed_matches_base("live_up")
}

# The path is pull-request text, so the message does not repeat it.
deny contains "changed path is a live supervisor unit sibling or drop-in" if {
	some p in input.changed_paths
	startswith(p, trim_suffix(unit_path, ".service"))
	p != unit_path
}

unit_flags := flags(input.unit)

live_up_flags := flags(input.live_up)

deny contains "unit and live-up flags differ" if unit_flags != live_up_flags

deny contains "LIVE_EXECUTION_ENABLED must be false" if unit_flags[execution] != "false"

valid_cap(value, limit) if {
	number := to_number(value)
	number > 0
	number <= limit
}

deny contains sprintf("%s must be positive and at most %v", [name, limit]) if {
	some name, limit in caps
	not valid_cap(unit_flags[name], limit)
}

valid_evidence_digest(e) if {
	e.kind != "artifact"
	object.get(e, "sha256", null) == null
}

valid_evidence_digest(e) if {
	is_string(e.sha256)
	regex.match(`^[0-9a-f]{64}$`, e.sha256)
}

# Match the reference independently of its declared kind, digest or containing directory.
# Keep bare output names covered even when an artifact is copied out of the publisher tree.
display_only_families := concat("|", [
	# Scorecards, grader checkpoints, daemon manifests and alert ledgers.
	`alert_after_performance|after_alert_performance|live_tv_alert_manifest|live_meta_trend_manifest`,
	`wsl[-_]24x5[-_](?:daemon|alert[-_]ledger|[a-z0-9_-]*checkpoint)[a-z0-9_-]*`,
	`(?:tv[-_]alert[-_]ledger|durable[-_]alert[-_]checkpoint|alert[-_]grading[-_]checkpoint)[a-z0-9_-]*`,
	# Publisher snapshots, publication tables and diagnostic receipts.
	`tv[-_]publisher|tv_publications|tv_publication_receipts?|tv_publication_symbols`,
	`tv_alert_events|tv_alert_publication|tv_alert_publication_events|tv_alert_publication_counts`,
	`tv_alert_dispatches|tv_publish_state|tv_health_snapshots|offline_diagnostics`,
	`tv_diagnostics_receipt|subminute_alert_receipts|tv_subminute_alert_receipt`,
	# Display pack, ticket exports, bridge and audit stores.
	`tv_grand_rank_alerts|tv_upstream_sota_convergence_manifest`,
	`tv_sota_pack|tv_half_auto_audit|tv_staged_presets|tv_staged_preset_contracts`,
	`staged_tv_presets|staged_scan_presets|tv_display_alerts|live_half_auto_tickets|tv_order_presets`,
	`tv_cloud_mcp_sync|tv_mcp_sync_receipt|tv_engine_coordination_manifest|tv_compounding_manifest`,
	`tv_layout_blueprints|tv_alert_and_screener_blueprints|tv_watchlist_sync_payload|finos_tv_cockpit`,
	`tier0_sota_tv_[a-z0-9_]*|tier0_pure_upstream_sota_24x5|observational_display_only|tv_display_only`,
	`sip_outcome_grader|durable_alert_grader|after_alert_manifest|alert_after_manifest`,
])

display_only_pattern := sprintf(`(?i)(?:^|[^a-z0-9])(?:%s)(?:[^a-z0-9]|$)|(?:^|[\\/])tier0_sota[\\/]tv(?:[\\/]|$)`, [display_only_families])

display_only_evidence(e) if {
	is_string(e.ref)
	regex.match(display_only_pattern, e.ref)
}

has_display_only_evidence(m) if {
	some item in m.exit_checklist
	some e in item.evidence
	display_only_evidence(e)
}

valid_evidence(e) if {
	is_object(e)
	object.keys(e) - {"kind", "ref", "sha256"} == set()
	e.kind in {"test", "artifact", "commit", "mlflow_run"}
	is_string(e.ref)
	count(e.ref) >= 3
	not display_only_evidence(e)
	valid_evidence_digest(e)
}

missing_evidence(item) if {
	item.passed == true
	count(item.evidence) == 0
}

valid_item(item) if {
	is_object(item)
	object.keys(item) == {"id", "requirement", "passed", "evidence"}
	is_string(item.requirement)
	count(item.requirement) >= 20
	is_boolean(item.passed)
	is_array(item.evidence)
	every e in item.evidence { valid_evidence(e) }
	not missing_evidence(item)
}

base_authorizes if {
	input.base_manifest.exit_checklist_passed == true
	manifest_valid(input.base_manifest, input.base_manifest.launch_flags)
}

sizing_on(f) if {
	some name in sizing
	f[name] == "true"
}

deny contains "sizing requires all four evidenced checklist items to have passed on the base commit" if {
	sizing_on(unit_flags)
	not base_authorizes
}

manifest_valid(m, f) if {
	is_object(m)
	object.keys(m) == {"schema_version", "adr", "stage", "scanner_entry_max_qty", "launch_flags", "exit_checklist", "exit_checklist_passed"}
	m.schema_version == "tier0.live_e2e_stage.v1"
	m.adr == "ADR-0045"
	m.launch_flags == object.filter(f, switches)
	is_array(m.exit_checklist)
	[item.id | some item in m.exit_checklist] == ids
	every item in m.exit_checklist { valid_item(item) }
	is_boolean(m.exit_checklist_passed)
	m.exit_checklist_passed == (count([i | some i in m.exit_checklist; i.passed == false]) == 0)
	stage_matches(m)
}

stage_flags(value) := object.union({execution: "false", micro: "true"}, {name: value | some name in sizing})

stage_matches(m) if {
	m.stage == "E2E"
	m.launch_flags == stage_flags("false")
	m.scanner_entry_max_qty == 1
}

stage_matches(m) if {
	m.stage == "AUTOMATIC_SIZING"
	m.launch_flags == stage_flags("true")
	m.scanner_entry_max_qty == null
	m.exit_checklist_passed == true
}

deny contains "head manifest schema, checklist, stage, quantity or launch_flags disagrees with the launch state" if {
	not manifest_valid(input.head_manifest, unit_flags)
}

deny contains "head manifest exit_checklist evidence must not cite TradingView display-only artifacts" if {
	has_display_only_evidence(input.head_manifest)
}

deny contains "base manifest exit_checklist evidence must not cite TradingView display-only artifacts" if {
	sizing_on(unit_flags)
	has_display_only_evidence(input.base_manifest)
}

# previous_* come from the merge base for attributing changes to this PR.
# Only base_manifest, read at the event's base SHA, grants sizing authority.
live_up_changed if {
	"justfile" in input.changed_paths
	input.live_up != input.previous_live_up
}

surface_changed if unit_path in input.changed_paths
surface_changed if live_up_changed
surface_changed if manifest_path in input.changed_paths

changed_flags if {
	unit_path in input.changed_paths
	not flags(input.previous_unit) == unit_flags
}

changed_flags if {
	live_up_changed
	not flags(input.previous_live_up) == live_up_flags
}

evidence_state(m) := [m.exit_checklist_passed, [[i.id, i.passed, i.evidence] | some i in m.exit_checklist]]

deny contains "change checklist evidence and launch flags in separate pull requests" if {
	changed_flags
	manifest_path in input.changed_paths
	not evidence_state(input.previous_manifest) == evidence_state(input.head_manifest)
}

deny contains "stage, scanner_entry_max_qty and launch_flags may change only with the launch flags" if {
	manifest_path in input.changed_paths
	is_object(input.previous_manifest)
	is_object(input.head_manifest)
	fields := {"stage", "launch_flags", "scanner_entry_max_qty"}
	object.filter(input.previous_manifest, fields) != object.filter(input.head_manifest, fields)
	not changed_flags
}

policy_path(p) if p == workflow_path
policy_path(p) if startswith(p, "policy/")

deny contains "change the policy separately from the unit, live-up recipe and stage manifest" if {
	surface_changed
	some p in input.changed_paths
	policy_path(p)
}

deny contains "policy input lacks the PR comparison data" if not comparison_present

comparison_present if {
	required := {"unit", "live_up", "base_manifest", "head_manifest", "previous_unit", "previous_live_up", "base_unit", "base_live_up", "previous_manifest", "changed_paths"}
	required - object.keys(input) == set()
	is_array(input.changed_paths)
	every p in input.changed_paths { is_string(p) }
	every p in surfaces {
		previous := input[concat("", ["previous_", p])]
		is_string(previous.launch)
		"fixed" in object.keys(previous)
	}
}
