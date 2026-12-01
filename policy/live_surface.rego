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
interpreters := {"unit": `"$HOME/noesis/.venv/bin/python"`, "live_up": `"{{wsl_venv}}/bin/python"`}

# Parse literal env assignments between the launch prefix and runner argv.
# Separately count live assignments on all non-comment lines of the unit/recipe.
unquote(s) := substring(s, 1, count(s) - 2) if {
	regex.match(`^(?:"[^"]*"|'[^']*')$`, s)
} else := s

assignment(word) := [m[1], value] if {
	m := regex.find_all_string_submatch_n(`^([A-Za-z_][A-Za-z0-9_]*)=(.+)$`, unquote(word), 1)[0]
	value := unquote(m[2])
	regex.match(`^[A-Za-z0-9_./{}:$+-]+$`, value)

	# env receives shell arguments. An unquoted expansion can split one word
	# into multiple assignments. The checked-in paths expand inside quotes.
	not unquoted_expansion(word, m[2])
}

unquoted_expansion(word, rhs) if {
	contains(rhs, "$")
	unquote(word) == word
	unquote(rhs) == rhs
}

is_live_name(name) if name == execution
is_live_name(name) if startswith(name, "TIER0_LIVE_")

# systemd strips this delimiter from the end of its bash -lc argument.
launch_terminator(text) := "'" if regex.match(`(?m)^ExecStart=[^'\r\n]*\bbash[ \t]+-lc[ \t]+'`, text)

else := ""

# Remove a trailing recipe comment only at a word boundary in the launch.
# Match from the known env prefix through literal/quoted words, and stop the
# comment at the physical newline even if its last character is a backslash.
active_tail("live_up", tail) := regex.replace(tail, `^((?:[A-Za-z0-9_./:{}=$+-]|"[A-Za-z0-9_./:{}=$+ -]*"|'[^'\r\n]*'|\\\n|[ \t])*[ \t]+)#[^\r\n]*`, "$1")

active_tail("unit", tail) := tail

flags(source, surface) := result if {
	text := regex.replace(source, `(?m)^[ \t]*#[^\r\n]*`, "")
	start := regex.find_n(`(?m)^[ \t]*(?:exec )?(?:env (?:[A-Za-z_][A-Za-z0-9_]*=(?:"[A-Za-z0-9_./:{}$+ -]*"|[A-Za-z0-9_./:+{}-]+)[ \t]+)+)?fnox exec --profile live --no-defaults -- env -u APCA_API_KEY_ID -u APCA_API_SECRET_KEY[ \t]+`, text, 1)[0]
	offset := indexof(text, start) + count(start)
	tail := active_tail(surface, substring(text, offset, -1))
	active := concat("", [substring(text, 0, offset), tail])
	count(regex.find_n(`\bfnox\s+exec\b`, active, -1)) == 1

	line := trim_space(split(replace(tail, "\\\n", " "), "\n")[0])
	end := launch_terminator(text)
	endswith(line, end)

	# Match through the supervisor invocation. A quoted assignment cannot be
	# the executable. Any remaining arguments must have paired shell quotes.
	argv := regex.find_all_string_submatch_n(`^([^;]+?)[ \t]+(\S+)(?:[ \t]+-[PB]+)*[ \t]+-m[ \t]+tier0_sota\.live\.runner[ \t]+--supervise-live([ \t].*)?$`, trim_suffix(line, end), 1)[0]
	argv[2] == interpreters[surface]
	regex.match(`^(?:[^'"\\]|'[^']*'|"(?:[^"\\]|\\.)*"|\\.)*$`, argv[3])
	words := regex.find_n(`\S+`, argv[1], -1)
	pairs := [p | some w in words; p := assignment(w)]
	count(pairs) == count(words)
	live := [p | some p in pairs; is_live_name(p[0])]
	count(live) == count(names)
	{p[0] | some p in live} == names
	occurrences := regex.find_all_string_submatch_n(`\b(LIVE_EXECUTION_ENABLED|TIER0_LIVE_[a-zA-Z0-9_]*)["']?=`, replace(active, "\\\n", ""), -1)
	count(occurrences) == count(names)
	{m[1] | some m in occurrences} == names
	result := {p[0]: p[1] | some p in live}
}

unit_flags := flags(input.unit, "unit")

live_up_flags := flags(input.live_up, "live_up")

deny contains "unit must have a well-formed supervisor launch with each of the seven live flags assigned once in the fnox env argument list" if {
	not unit_flags
}

deny contains "live-up must have a well-formed supervisor launch with each of the seven live flags assigned once in the fnox env argument list" if {
	not live_up_flags
}

deny contains "unit and live-up flags differ" if unit_flags != live_up_flags

deny contains "LIVE_EXECUTION_ENABLED must be false" if unit_flags[execution] != "false"

deny contains sprintf("%s must be true or false", [name]) if {
	some name in (switches - {execution})
	not unit_flags[name] in {"true", "false"}
}

valid_cap(value, limit) if {
	regex.match(`^\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$`, value)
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

valid_evidence(e) if {
	is_object(e)
	object.keys(e) - {"kind", "ref", "sha256"} == set()
	e.kind in {"test", "artifact", "commit", "mlflow_run"}
	is_string(e.ref)
	count(e.ref) >= 3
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
	not flags(input.previous_unit, "unit") == unit_flags
}

changed_flags if {
	live_up_changed
	not flags(input.previous_live_up, "live_up") == live_up_flags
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
	required := {"unit", "live_up", "base_manifest", "head_manifest", "previous_unit", "previous_live_up", "previous_manifest", "changed_paths"}
	required - object.keys(input) == set()
	is_array(input.changed_paths)
	every p in input.changed_paths { is_string(p) }
	is_string(input.previous_unit)
	is_string(input.previous_live_up)
}
