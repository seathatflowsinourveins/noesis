---
name: tier0-code-intel-and-gates
description: Run zero-overlap code intelligence (codebase-memory-mcp), structural AST rules (ast-grep), static/security verification (ruff incl. S, ty, deptry, prek, gitleaks, zizmor, trivy, syft, shellcheck, zensical), Z3 formal proofs, and upstream evals (Inspect AI, DSPy, SkillEvaluator); Promptfoo runs off the hot path as an L15 watch, outside the gate suite.
---

# Tier-0 Code Intelligence & Disjoint Verification Directive

1. **Code search.** Use `codebase-memory-mcp`, `XERJ` and `ast-grep` for symbols, call graphs and structural matches. Read the host URL from `LLM_HARNESS_MANIFEST.json` under `live_hosted_portals`. Confirm the index revision against the checkout before relying on it.
2. **Disjoint Single-Winner Upstream Gate Suite:**
   - `uv run --no-sync ruff check .` (incl. Bandit `S`) & `uv run --no-sync ruff format --check src tests scripts evals` -> lint, formatting, and Python security hygiene.
   - `uv run --no-sync ty check` -> fast static type checking.
   - `uv run --no-sync deptry .` -> declared vs imported PEP 735 dependency hygiene.
   - Run `just ast` to scan all [configured rule directories](https://ast-grep.github.io/guide/scan-project.html) in `sgconfig.yml`. The 30 rules in `rules/zero_self_invention.yml` include the error on hand-rolled VWAP and true-range loops in `src/tier0_sota/live/`. Also enforce `rules/evals_upstream_guard.yml` and `rules/sota_convergence_safety.yml`. Do not limit the scan to a single file.
   - Run `uv run --no-sync python scripts/sync_manifest.py --check` to check `ARCHITECTURE_MANIFEST.json`, `LLM_HARNESS_MANIFEST.json`, `UPSTREAM_SKILLS_LOCK.json` and ADR references. Distinguish local governance from upstream content and declared adaptations.
   - `shellcheck` -> strict POSIX/Bash verification across repository shell scripts.
   - `uv run --no-sync zensical build --clean --strict` -> strict static docs portal integrity.
   - `uv run --no-sync pytest -q` -> unit, `Hypothesis` fuzzing, `NautilusTrader v2`, `hftbacktest`, `skfolio` `8/3` CPCV (`21` OOS paths, `cpcv_min_samples = 48`), `Dagster`, `Preflight/Failover`, `Z3`, `Inspect AI`, and `DSPy` verification; `just crosshair` (symbolic contracts), `just test-report` (`Allure 3` `/test-reports/allure/` on the configured tearsheets host), and `just mutate-risk` (WSL isolated temp-copy `mutmut` on `risk.py`).
   - `evals/formal_risk_z3.py` (`5/5` UNSAT), `evals/tier0_inspect_eval.py` (`7/7` invariants), `evals/dspy_self_reflect.py`, and `SkillEvaluator`.
   - `gitleaks`, `zizmor --offline --persona=pedantic .github/workflows`, `trivy fs`, `syft` (CycloneDX SBOM on release), plus GitHub native `CodeQL` & `Dependabot`.
3. **Promptfoo.** Keep regressions off the execution path. `.github/workflows/t4-promptfoo.yml` checks the digest-pinned Promptfoo `0.128.0` version and grades public synthetic fixtures under `evals/t4_promptfoo/`. `tier0-sota-promptfoo-regression.timer` calls `promptfoo_regression_op` in `src/tier0_sota/definitions.py`, which requests a funded run. `scripts/run_promptfoo_live.py` refuses funded execution for Google and other providers. Leave the timer stopped. Use only the offline suite and check the binary against `PINNED_PROMPTFOO_VERSION`. Offline scores measure the fixture behavior.
