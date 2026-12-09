# Security Policy

## Supported Scope

This repository (`noesis`) is a personal quantitative research and automated paper/micro-live trading platform maintained on the `main` branch.

| Component | Supported | Notes |
| --- | --- | --- |
| `main` branch | Yes | Protected branch; all changes land via reviewed pull requests |
| Local hosted stack (`docker/`, `ops/`) | Yes | Loopback-only (`127.0.0.1`) bindings; zero direct LAN exposure |
| Historical branches / archived worktrees | No | Unsupported |

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Please report vulnerabilities privately using **GitHub Private Vulnerability Reporting** (enabled on this repository):

- Open a private security advisory at: `https://github.com/seathatflowsinourveins/noesis/security/advisories/new`

Include as much of the following as possible:

1. Affected file path, service, or dependency (including exact version or commit SHA).
2. Clear reproduction steps or minimal proof of concept.
3. Impact assessment (for example: credential disclosure, broker-port safety bypass, sandbox escape, or supply-chain compromise).
4. Any suggested remediation or mitigation.

## Response & Disclosure Process

- **Acknowledgment:** Within 72 hours of submission via the private GitHub Security Advisory thread.
- **Triage & Containment:** Confirmed issues affecting trading safety invariants, credential hygiene, or local service boundaries are treated as fail-closed high priority.
- **Coordinated Disclosure:** Patches are verified through repository static analysis, secret scanning (`gitleaks`), workflow auditing (`zizmor`), and regression tests before public disclosure.

## Standing Safety Invariants

Reports touching any of the following boundaries are treated as critical:

- Immutability of `src/tier0_sota/risk.py` and `docs/adr/ADR-0002.md`.
- Fail-closed execution gating (`LIVE_EXECUTION_ENABLED=false` default, zero forbidden live broker ports `4001/7496/8798/8796`, zero CDP `:9223`, `unprotected_shares_count == 0`).
- Zero secrets, broker credentials, age keys, OAuth tokens, or personal identifiers in git history, logs, or container compose definitions.
- Loopback-only (`127.0.0.1`) service listeners and pinned immutable container/action digests.
