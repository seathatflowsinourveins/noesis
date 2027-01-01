# Live-surface policy decisions

The event base supplies the reference text: its checkout supplies the policy, and its Git blobs supply the launch files. Each surface must equal its base text except for typed holes. The four switches take `true` or `false`. The three caps take a plain decimal and must satisfy their bounds. In the unit, the value of the one `Description=` line is an eighth hole: it carries the stage text, which a promotion updates, and it is one line with no backslash and no control character. The merge base identifies which changes belong to the PR. A branch whose untouched launcher differs from the event base must be updated.

## Reading the launch files

The evaluate step reads the unit, the justfile and the manifest of the event base, the head and the merge base with `git show <commit>:<path>`. These are the blobs, so no checkout filter applies. Before this round the base unit and justfile came from the working checkout. Under an `eol=crlf` attribute that text differs from the blob, so a pull request with identical blobs was denied `unit: branch is behind main's launcher; update the branch`.

The step then requires the base and head copies of the three files to be strict UTF-8, before jq reads them. jq replaces an undecodable byte with U+FFFD and carries on: 1.7.1 on the runner and 1.8.2 locally. So a Latin-1 byte in the `Description=` value, a justfile comment or a manifest requirement string compared equal and was accepted. Once merged, that base fails the self-test's live case, which decodes strictly, so every later pull request's self-test fails. Now each such file is denied with a fixed label, one line per file and copy:

- `unit: head file is not valid UTF-8; this gate reads launch files as UTF-8`;
- the same with `justfile` or `manifest`, and with `base` for the event base.

The step prints these lines to its log and summary and exits 1 before jq runs. The live case fails with an assertion naming the file, such as `docker/systemd/tier0-live-supervisor.service is not valid UTF-8`, not with `UnicodeDecodeError`.

The check is `iconv -f UTF-8 -t UTF-32LE`. glibc's UTF-8 reader also takes code points above U+10FFFF and five- and six-byte forms, measured with glibc 2.43; UTF-32 cannot hold them, so the conversion fails wherever Python's strict decoder does. `test_utf8_check_matches_strict_decoding` runs the step's own command over valid and invalid byte sequences and compares it with Python's decoder on the machine that runs the self-test.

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

Run `opa test policy -v` and `uv run --no-sync pytest policy/tests -p no:xdist -q`. The policy-gate workflow runs both against the base checkout before it evaluates the head. `policy/tests` is outside `testpaths`, so the required pytest jobs never collect it. A missing jq or OPA fails the module; nothing is skipped. The real-file tests pass text through the workflow's jq filter and run the workflow's own guard and deny commands, read from its script. Each denied case asserts its complete denial list.

Every case that edits launch text starts from `policy/testdata/launch/`, a byte-exact copy of the unit (`unit`), the justfile (`justfile`) and the stage manifest (`manifest`) at `b7ee85e`. Each case requires its source anchor to occur exactly once in that copy. The copy does not follow main, so an edit the gate accepts, such as new `Description=` wording, a changed comment or the promotion, cannot break the base self-test of later pull requests. Only `test_checked_in_launch` reads the live files: the base's own unit, justfile and manifest must be UTF-8 and pass against themselves. The seven review cases use the supplied edits in `policy/testdata/review-launch-edits.json`. In the table below, every fixture except `Live base` starts from the snapshot; `E2E` and `Promoted` name the stage it is in.

The `Step` rows run the evaluate step's own script, read from the workflow, on a scratch pull request. That is a Git repository in a temporary directory with the policy files, a base commit and the head commit on `refs/pull/1/head`, plus a clone of the base. `test_accepted_head_keeps_the_base_self_test` compares the head decision with the base self-test: when the step accepts a head, the live case must pass with that head as the next base.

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
| Step | The five edits the W1 review found accepted: `Description=` wording, the live-up doc comment, the header comment, the `check` recipe tail, and the promotion with its stage text from an evidenced base. Each leaves a base on which the live case passes | Accepted | `test_accepted_head_keeps_the_base_self_test` |
| Step | A Latin-1 byte in the head unit's `Description=` value, a justfile comment or a manifest requirement. The live case fails on each as the next base | Denied | `test_accepted_head_keeps_the_base_self_test` |
| Step | Base unit that is not UTF-8: the live case fails on an assertion naming the file, and the step denies with the base and head labels | Denied | `test_base_not_utf8` |
| Step | Identical blobs under an `eol=crlf` attribute on the unit and the justfile | Accepted | `test_base_launchers_read_from_git` |
| Step command | Latin-1, a lone continuation byte, overlong forms, a surrogate, code points above U+10FFFF, five-byte forms, `FE` and `FF`, truncated sequences; and valid text with a BOM, NUL, CR, U+FFFD, U+FFFE and U+10FFFF | Same verdict as Python's strict decoder | `test_utf8_check_matches_strict_decoding` |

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
- Messages never repeat pull-request text. The sibling denial names no path, a head manifest that is not JSON is read as missing, and the UTF-8 denial names a fixed label.
- The merge-base copies of the launch files are not checked for UTF-8. They feed only the stale and changed-flag rules, which attribute changes to the pull request. The launch comparison reads the base and head, and sizing authority reads only the base manifest; all of these are checked.

## Before making the check required

- Verify the producer, base and exact head or merge SHA on GitHub for fork PRs, synchronized heads and benign and violating edits. A dedicated GitHub App or organization-required workflow can distinguish the trusted producer from a same-named PR job.
- Cover retargeting. The current trigger omits `edited`, so changing the base branch can leave the target without a fresh result. Include merge-group evaluation if the repository uses a merge queue.
- Enforcing this comparison would create a standing approval step for legitimate launcher restructures. The owner decides whether to adopt that process and how to authorize a new template.
- J1 widens that step to every top-level justfile line. Of the last 20 merged PRs that touched the justfile, 3 changed a top-level line (measured for this round, outside the repository). Each such change also marks every open branch as behind (see Branches behind main). A required check would need the update token, or would judge each surface the pull request did not change by the base's own text.
- Coordinate any required producer with the ruleset snapshot and offline governance pins. The current check is advisory.
- The gate depends on a repository Actions policy that allows `pull_request_target` for its workflow file; see The Actions policy the gate depends on.
- The workflow tests the base checkout's policy only. The job `safety-evals-and-containers` in `ci.yml` runs `opa check --strict policy` and `opa test --fail-on-empty --strict-builtin-errors policy` on a PR's own `policy/`. The tests in `policy/tests` run on it only after it merges, or locally.
- The runner's jq is the image's package (1.7.1 on ubuntu-24.04), not a pinned tool, and so is iconv (glibc). Pin jq before the result is required. The UTF-8 check runs before jq, and `test_utf8_check_matches_strict_decoding` checks the runner's iconv on each run.
- `tests/test_github_landing_governance.py` checks each action's owner/action and a 40-hex commit SHA, and requires the uv and mise-action versions to equal those of `ci.yml`'s own setup steps. A Dependabot SHA bump or a lockstep toolchain bump therefore needs no edit to it.

## The Actions policy the gate depends on

For a public repository without an applicable Actions event policy, GitHub blocks `pull_request_target` by default ([GitHub Docs](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target#default-policy-for-pull_request_target)). When that block applied here, from 22:55 UTC on 2 December 2026 to 02:17 UTC on 3 December 2026, all 22 `pull_request_target` runs of this gate reported `startup_failure` with no job. The first was [run 46989738171](https://github.com/seathatflowsinourveins/noesis/actions/runs/46989738171).

One repository Actions policy allows it (Settings, Actions, Policies; id 19876, named "Allow pull_request_target for the live-surface policy gate only"): enforcement active, workflow path `.github/workflows/policy-gate.yml` only, allowed event `pull_request_target` only. Since it went active the gate runs again, for example [run 47021705289](https://github.com/seathatflowsinourveins/noesis/actions/runs/47021705289).

The path and the event list govern later changes. Each point below says what it rests on.

- Observed here: GitHub refused `pull_request` for this file. A copy of the workflow triggered by `pull_request` ended as `startup_failure` with "Event 'pull_request' is not allowed to trigger Actions workflows. Workflow file: '.github/workflows/policy-gate.yml'." ([run 47018916801](https://github.com/seathatflowsinourveins/noesis/actions/runs/47018916801)). That every other event is refused too follows from the policy's event list, which names `pull_request_target` alone.
- From GitHub's documentation, not tried here: a renamed file falls outside the policy's path. Unless a policy allows the event at the new path, expect GitHub's default to block it. Add the new path to the policy before the rename.
- From GitHub's documentation, not tried here: another trigger added to this file leaves `pull_request_target` allowed. Runs for the new event are refused until the policy allows that event too.
- From GitHub's documentation, not tried here: if the policy is disabled or deleted and no other applicable policy allows `pull_request_target`, expect the gate to be blocked again.
- Established by this repository's own test: a change of path or trigger needs the pins in `tests/test_github_landing_governance.py` updated. `test_live_surface_policy_reads_pr_blobs_from_a_base_only_checkout` requires `policy-gate.yml` to be the only workflow triggered by `pull_request_target`, and pins that trigger's `branches` and `types`. When #249 changed the trigger to `pull_request`, that test failed until its pins were updated.

The governance tests check the workflow file and its trigger. Required CI does not verify the live policy. The gate is advisory under `protect-main`, so a missing result does not block a merge.

If a gate run reports `startup_failure` with no job:

- Read the error annotation on the run's web page. `gh run view` shows only "This run likely failed because of a workflow file issue".
- "GitHub restricts `pull_request_target` on public repositories by default" means no applicable policy allows the event. "Event '<name>' is not allowed to trigger Actions workflows" means a policy applies to the file and does not list that event.
- List the policies with `gh api repos/{owner}/{repo}/actions/policies`. It returns each policy's id, name and enforcement, not its path or its events. Read one with `gh api repos/{owner}/{repo}/actions/policies/<id>` (19876 today) for its path and allowed events, or look in Settings, Actions, Policies; the Policy insights page there shows blocked runs. If the id has changed, check the policy that now applies.
- Two runs that failed at startup here could not be re-run: GitHub answered "This workflow run cannot be retried" ([run 47006952343](https://github.com/seathatflowsinourveins/noesis/actions/runs/47006952343), [run 47018553673](https://github.com/seathatflowsinourveins/noesis/actions/runs/47018553673)). A new pull request event starts the gate: a push, or converting the pull request to a draft and marking it ready again. On #231 and #247 that raised `ready_for_review`, started the gate and left the head unchanged ([run 47021705289](https://github.com/seathatflowsinourveins/noesis/actions/runs/47021705289), [run 47022276346](https://github.com/seathatflowsinourveins/noesis/actions/runs/47022276346)).
