package e2e_evidence

import rego.v1

# Authoritative Canonical Fail-Closed Policy (Wave 133 · Dec 2026 Pure-Upstream SOTA Convergence)
# Default deny — any absent, null, malformed, float-tampered, or trailing-space script key evaluates allow == false.
# Family/model identifiers are normalized with lower(trim_space(...)) so padded duplicates or " BOT " cannot bypass checks.
# NOTE: Always evaluate non-PR gates with unification:
#   opa eval --fail -d policy/e2e_evidence.rego -i MANIFEST.json 'data.e2e_evidence.allow = true'
default allow := false

allowed_author_families := {"anthropic", "openai", "google", "bot"}

allowed_reviewer_families := {"anthropic", "openai", "google"}

google_model_aliases := {
	"gemini-4-neon": "gemini-4-neon",
	"gemini-4-neon-xhigh": "gemini-4-neon",
	"gemini-4-carbon": "gemini-4-carbon",
	"gemini-4-carbon-high": "gemini-4-carbon",
	"gemini-helium": "gemini-helium",
	"gemini-helium-xhigh": "gemini-helium",
	"gemini-4-hydrogen": "gemini-4-hydrogen",
	"gemini-4-hydrogen-xhigh": "gemini-4-hydrogen",
}

visual_extension_regex := `(?i)\.(png|jpe?g|webp|gif|svg|html?|pine)$`

hex64_regex := `^[0-9a-f]{64}$`

_norm(s) := lower(trim_space(s))

_canon_model(s) := google_model_aliases[_norm(s)] if {
	_norm(s) in object.keys(google_model_aliases)
} else := _norm(s)

_is_clean_rel_path(p) if {
	is_string(p)
	tp := trim_space(p)
	tp != ""
	not startswith(tp, "/")
	not contains(tp, `\`)
	not contains(tp, "..")
}

_path_covered(k, allowlist) if {
	tk := trim_space(k)
	_is_clean_rel_path(tk)
	not regex.match(visual_extension_regex, tk)
	some entry in allowlist
	_is_clean_rel_path(entry)
	te := trim_space(entry)
	not regex.match(visual_extension_regex, te)
	_entry_matches(tk, te)
}

_entry_matches(tk, te) if {
	tk == te
}

_entry_matches(tk, te) if {
	endswith(te, "/")
	startswith(tk, te)
}

_is_valid_sha256(s) if {
	is_string(s)
	regex.match(hex64_regex, s)
}

_is_int(n) if {
	is_number(n)
	n == floor(n)
}

_no_forbidden_scripts_in_manifest if {
	is_object(input.file_sha256s)
	count(input.file_sha256s) > 0
	every k, v in input.file_sha256s {
		is_string(k)
		trim_space(k) != ""
		not regex.match(`(?i)\.(py|sh)$`, trim_space(k))
		_is_valid_sha256(v)
	}
}

_core_invariants_ok if {
	input.schema_version == 1
	input.audit_verdict == "CONVERGED"
	input.forbidden_script_count == 0
	input.gitleaks_exit == 0
	input.opa_eval_fail_closed_exit == 0
	_is_int(input.p0_count)
	input.p0_count == 0
	_is_int(input.p1_count)
	input.p1_count == 0
	_is_int(input.p2_count)
	input.p2_count >= 0
	_is_int(input.audit_rounds)
	input.audit_rounds >= 1
	input.audit_rounds <= 2
	is_string(input.author_family)
	is_string(input.reviewer_family)
	is_string(input.author_model)
	is_string(input.reviewer_model)
	_norm(input.author_family) in allowed_author_families
	_norm(input.reviewer_family) in allowed_reviewer_families
	_norm(input.reviewer_family) != "bot"
	_norm(input.author_model) != ""
	_norm(input.reviewer_model) != ""
	_canon_model(input.author_model) != _canon_model(input.reviewer_model)
	_no_forbidden_scripts_in_manifest
}

_visual_ok if {
	input.browser_check == "pass"
	input.visual_review_machine_receipt == "passed"
	input.visual_review_agent_perceptual == "passed"
}

_visual_ok if {
	input.visual_scope == "non_visual_allowlisted"
	is_array(input.non_visual_allowlist_paths)
	count(input.non_visual_allowlist_paths) > 0
	every p in input.non_visual_allowlist_paths {
		_is_clean_rel_path(p)
	}
	is_object(input.file_sha256s)
	count(input.file_sha256s) > 0
	every k, _ in input.file_sha256s {
		_path_covered(k, input.non_visual_allowlist_paths)
	}
	input.browser_check == "not-applicable"
	input.visual_review_machine_receipt == "not-applicable"
	input.visual_review_agent_perceptual == "not-applicable"
}

_opposite_family_ok if {
	input.audit_mode == "opposite_family"
	_norm(input.author_family) != _norm(input.reviewer_family)
}

_multi_google_quorum_ok if {
	input.audit_mode == "multi_google_quorum_waived"
	_norm(input.author_family) == "google"
	_norm(input.reviewer_family) == "google"
	input.p2_count == 0
	input.audit_waiver.authorized_by == "owner"
	input.audit_waiver.scope == "multi_google_family_quorum"
	is_array(input.panel_models)
	canon_google := {v | some _, v in google_model_aliases}
	distinct_panel := {_canon_model(m) | some m in input.panel_models; is_string(m); _canon_model(m) in canon_google}
	count(distinct_panel) >= 3
	_canon_model(input.reviewer_model) in distinct_panel
	_canon_model(input.author_model) in distinct_panel
}

allow if {
	_core_invariants_ok
	_visual_ok
	_opposite_family_ok
}

allow if {
	_core_invariants_ok
	_visual_ok
	_multi_google_quorum_ok
}

deny contains "core_invariants_failed_or_missing_field" if {
	not _core_invariants_ok
}

deny contains "visual_cv_e2e_evidence_incomplete" if {
	not _visual_ok
}

deny contains "reviewer_independence_or_quorum_failed" if {
	not _opposite_family_ok
	not _multi_google_quorum_ok
}

deny contains "bot_cannot_review" if {
	is_string(input.reviewer_family)
	_norm(input.reviewer_family) == "bot"
}

deny contains "audit_round_circuit_breaker_exceeded" if {
	is_number(input.audit_rounds)
	input.audit_rounds > 2
}

deny contains "forbidden_scripts_present" if {
	input.forbidden_script_count != 0
}
