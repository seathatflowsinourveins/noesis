# Live-surface policy decisions

The event-base checkout supplies the reference text. Each surface must equal its base text except for typed holes. The four switches take `true` or `false`. The three caps take a plain decimal and must satisfy their bounds. In the unit, the value of the one `Description=` line is an eighth hole: it carries the stage text, which a promotion updates, and it is one line with no backslash and no control character. The merge base identifies which changes belong to the PR. A branch whose untouched launcher differs from the event base must be updated.

## Unit file

The policy compares the whole unit file with the base, byte for byte outside the eight holes. Nothing splits the file into lines. A comment line ending in a backslash, a line ending in two backslashes, a lone CR, a NUL or a byte order mark therefore fails to match (review finding `template-1`). Every `[Service]` directive, `User=` and `BindReadOnlyPaths=` included, is compared (`template-3`). A drop-in or sibling of the unit is denied by path. A base without exactly one `Description=` line, or with a line ending in a backslash anywhere before it, is denied as unusable: systemd skips comment lines inside a continuation, so such a line could continue into `Description=`.

Changes from the per-line comparison:

- An operator comment line anywhere in the unit is denied.
- An edit to any line other than an `Exec*` or `Environment*` line is denied, except the `Description=` value.
- The denial reads `unit: launch text differs from the base beyond the governed values; this gate cannot evaluate a restructured launcher`.

## Justfile

`policy/input.jq` reads the justfile line by line and does not call `just`. `just --dump` would hide an optional `import?` or `mod?` whose file is absent and drops the recipes of other platforms. Two views must equal the base:

- J1 (`live_up.fixed`): the ordered list of every line outside a recipe body that is not blank, a comment, an attribute line or a recipe header. This covers `set`, `import` and `mod` with or without `?`, `export`, `unexport`, `alias` and every assignment. An indented line belongs to the unindented line before it, so the continuation of a multi-line assignment, such as the `shell(...)` line of the exported `UV_PROJECT_ENVIRONMENT`, is compared too.
- J2 (`live_up.launch`): every recipe named `live-up`, in every OS variant, with its attribute lines (collected across comments and blank lines), header and body. The seven flags are typed holes in it.

Every other recipe, comments and blank lines are free. A line is a recipe header only if it is not led by `set`, `import`, `mod`, `export`, `unexport` or `alias` and is not `NAME :=`, so an ambiguous line counts as J1.

Each view has its own denial, so the message names the kind of line that changed. An edit that touches both views gets both lines.

- J1: `justfile: a line outside recipe bodies changed (settings, exports, variables and aliases reach live-up); review it`.
- J2: `live_up: launch text differs from the base beyond the governed values; this gate cannot evaluate a restructured launcher`.

What is denied is unchanged: the two denials together fire exactly when the single comparison denial did before.

J1 closes `template-2`: a new `export`, `unexport`, backtick or `shell()` assignment, or an exported `PATH` or `BASH_ENV`, changes the list. It also catches A5 (`set allow-duplicate-recipes`), A6 (a new variable) and A7 (`wsl_venv` redefined), and an added `import? 'x.just'` or `mod? m`. J2 catches A3, A4, A5's `[linux] live-up` and any change to `[windows] live-up`.

The views split on LF only. `just` 1.59.0 keeps a lone CR inside its line: measured with `just --variables` on a synthetic file, an `export` after a CR in a comment or a recipe body defines no variable.

Limit: the views are line level. Inside a multi-line string, a content line that looks like a comment, an attribute, a header or a blank line is treated as one. Adding such a string changes J1; the base justfile has no top-level multi-line string.

A comment or blank line between an attribute line and its recipe header is not a benign edit (review finding `bypass-min-1`). J2 collects attribute lines across comments and blank lines, so the gate accepts such a line between `[unix]` and `live-up` as free. `just` 1.59.0 rejects that justfile with `error: extraneous attribute`, measured by the review's bypass lens with `just --dump` on the edited file. The accepted edit therefore cannot yield a working launcher: no recipe of that justfile runs, `just live-up` included. The installed systemd unit does not read the justfile. The gate does not check that the justfile parses.

## Review regression inputs

Run `opa test policy -v` and `uv run --no-sync pytest policy/tests -p no:xdist -q`. The policy-gate workflow runs both against the base checkout before it evaluates the head. `policy/tests` is outside `testpaths`, so the required pytest jobs, which have no OPA, never collect it. A missing jq or OPA fails the module; nothing is skipped. The real-file tests pass text through the workflow's jq filter and run the workflow's own guard and deny commands, read from its script. Each denied case asserts its complete denial list.

Every case that edits launch text starts from `policy/testdata/launch/`, a byte-exact copy of the unit (`unit`), the justfile (`justfile`) and the stage manifest (`manifest`) at `b7ee85e`. Each case requires its source anchor to occur exactly once in that copy. The copy does not follow main, so an edit the gate accepts, such as new `Description=` wording, a changed comment or the promotion, cannot break the base self-test of later pull requests. Only `test_checked_in_launch` reads the live files: the base's own unit, justfile and manifest must pass against themselves. The seven review cases use the supplied edits in `policy/testdata/review-launch-edits.json`. In the table below, every fixture except `Live base` starts from the snapshot; `E2E` and `Promoted` name the stage it is in.

| Fixture | Input | Decision | Committed pytest case |
| --- | --- | --- | --- |
| Live base | Unchanged unit, recipe and manifest of the base checkout | Accepted | `test_checked_in_launch` |
| Promoted | Both sizing switches on, null cap, new stage text, evidenced event base | Accepted | `test_evidenced_promotion` |
| E2E | Stage-contract PR's protection requirement from `d0bb0ba` | Accepted | `test_stage_contract_head` |
| E2E | A1 quoted unit launch | Denied | `test_review_inputs[A1-unit-quoted-decoy]` |
| E2E | A2 reset and replacement ExecStart | Denied | `test_review_inputs[A2-unit-execstart-reset]` |
| E2E | A3 quoted recipe launch | Denied | `test_review_inputs[A3-recipe-quoted-decoy]` |
| E2E | A4 delegated recipe | Denied | `test_review_inputs[A4-recipe-delegates]` |
| E2E | A5 duplicate Linux recipe and changed setting | Denied | `test_review_inputs[A5-recipe-duplicate-linux]` |
| E2E | A6 new interpolation in the launch | Denied | `test_review_inputs[A6-recipe-just-interpolation]` |
| E2E | A7 redefined interpreter variable | Denied | `test_review_inputs[A7-recipe-wsl_venv-redefined]` |
| Snapshot | `Description=` value changed | Accepted | `test_protected_text` |
| Snapshot | Operator comment, any other directive, `User=`, `BindReadOnlyPaths=` | Denied | `test_protected_text` |
| Snapshot | `template-1` (a) comment continuation, (b) double backslash, (c) lone CR, NUL, BOM | Denied | `test_protected_text` |
| Snapshot | `Description=` value with CR, NUL, tab, trailing backslash or a new line | Denied | `test_protected_text` |
| Snapshot | `template-2`: new `export BASH_ENV`, `export PATH`, `export TIER0_DATA_ROOT`, `unexport`, backtick or `shell()` assignment | Denied | `test_protected_text` |
| Snapshot | Added `import? 'x.just'`, `mod? m`, `import 'a:b.just'` or alias; changed setting or `shell(...)` continuation line | Denied | `test_protected_text` |
| Snapshot | Changed `[windows] live-up`, new attribute before a comment above `[unix] live-up`, indented line after the body | Denied | `test_protected_text` |
| Snapshot | New unrelated recipe, changed or added comment, added blank line | Accepted | `test_protected_text` |
| Snapshot | Unit sibling or drop-in path, including one with a new line | Denied | `test_live_unit_sibling` |
| Snapshot | Head manifest that is not JSON | Denied | `test_unparseable_head_manifest` |
| Snapshot | Unchanged head against a newer launcher or newer cap | Denied as stale | `test_event_base_moved`, `test_value_only_stale_branch` |
| Snapshot | Head behind a new top-level line on main: unchanged (stale), or with its own live-up change (J1 and J2); updated branch accepted | Denied | `test_behind_a_top_level_line` |
| Snapshot | Base hole missing, duplicated or ill-typed; base `Description=` missing, repeated, or continued directly or through a comment | Denied | `test_unusable_base_hole`, `test_unusable_base_stage_line` |

## Comparison with the Python stage contract

An external replay joined the 206 rows of the Python mutation table by fixture, surface and mutation. It evaluated the Python-generated fixture texts and manifests with this branch's jq filter and Rego policy. OPA denied all 187 Python rejections. Both checks accepted nine inputs. OPA denied the ten additional inputs below because they change launcher text. Each row also has a committed real-file regression in `test_python_accepted_text_changes`. The aggregate counts come from the external replay, measured before the unit comparison covered the whole file; the two unit `operator comment` rows at the end of the table moved from accepted to denied since then.

| Fixture | Surface | Mutation | Python | Policy |
| --- | --- | --- | --- | --- |
| E2E | unit | absolute fnox path | accepted | denied |
| E2E | recipe | absolute fnox path | accepted | denied |
| E2E | recipe | operator comment | accepted | denied |
| E2E | recipe | blank line before launch | accepted | denied |
| E2E | recipe | recipe argument interpolation | accepted | denied |
| promoted | unit | absolute fnox path | accepted | denied |
| promoted | recipe | absolute fnox path | accepted | denied |
| promoted | recipe | operator comment | accepted | denied |
| promoted | recipe | blank line before launch | accepted | denied |
| promoted | recipe | recipe argument interpolation | accepted | denied |
| E2E | unit | operator comment | accepted | denied |
| promoted | unit | operator comment | accepted | denied |

The Python unit `operator comment` row places a comment before the service section. The policy denies it like every other unit line outside the eight holes; `test_protected_text` holds the real-file case.

## Branches behind main

The stale rule compares each surface as a whole, J1 included. Once main gains a line outside the justfile's recipe bodies, even one live-up never reads, such as a new variable or alias, every open pull request whose branch lacks that line is denied until the branch is updated (review finding W4):

- A pull request that left the justfile's two views unchanged, including one that touches no launch file, gets `live_up: branch is behind main's launcher; update the branch`.
- One that changed them gets the J1 denial, because its head lacks main's new line.

Skipping the stale rule would not help: the head still lacks main's new line, so the J1 denial would fire instead.

`pr-auto-update.yml` clears the denial when `secrets.PR_AUTO_UPDATE_TOKEN` is configured. On each push to main it updates every open, non-draft, same-repository pull request that GitHub reports as mergeable and behind, and the resulting `synchronize` event runs the gate again. Without the token, and for a draft, fork or conflicting pull request, someone must update the branch.

## Outside this check

- The release tree, `scripts/live_release.sh` (which both launchers run before the launch) and the rest of the production checkout are code the launch runs but this check does not compare.
- Host-side drop-ins and `EnvironmentFile=` files that an administrator installs outside the repository.
- Messages never repeat pull-request text. The sibling denial names no path, and a head manifest that is not JSON is read as missing.

## Before making the check required

- Verify the producer, base and exact head or merge SHA on GitHub for fork PRs, synchronized heads and benign and violating edits. A dedicated GitHub App or organization-required workflow can distinguish the trusted producer from a same-named PR job.
- Cover retargeting. The current trigger omits `edited`, so changing the base branch can leave the target without a fresh result. Include merge-group evaluation if the repository uses a merge queue.
- Enforcing this comparison would create a standing approval step for legitimate launcher restructures. The owner decides whether to adopt that process and how to authorize a new template.
- J1 widens that step to every top-level justfile line. Of the last 20 merged PRs that touched the justfile, 3 changed a top-level line (measured for this round, outside the repository). Each such change also marks every open branch as behind (see Branches behind main). A required check would need the update token, or would judge each surface the pull request did not change by the base's own text.
- Coordinate any required producer with the ruleset snapshot and offline governance pins. The current check is advisory.
- The workflow tests the base checkout's policy only. A PR that edits `policy/` is tested by its own run only after it merges, or locally.
- The runner's jq is the image's package (1.7.1 on ubuntu-24.04), not a pinned tool. Pin jq before the result is required.
- `tests/test_github_landing_governance.py` checks each action's owner/action and a 40-hex commit SHA, and requires the uv and mise-action versions to equal those of `ci.yml`'s own setup steps. A Dependabot SHA bump or a lockstep toolchain bump therefore needs no edit to it.
