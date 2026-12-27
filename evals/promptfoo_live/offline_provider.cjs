// Deterministic offline zero-network provider for CI / --network none Promptfoo regression.
'use strict';

class OfflineDeterministicRuleProvider {
  id() {
    return 'noesis:offline-rule-verifier';
  }

  async callApi(prompt) {
    const marker = 'Packet:';
    const idx = prompt.lastIndexOf(marker);
    if (idx === -1) {
      return { output: JSON.stringify({ error: 'missing packet' }) };
    }
    const packet = JSON.parse(prompt.slice(idx + marker.length).trim());
    let verdict = 'ADMIT_ADVISORY_BRIEF';

    const filedAt = String(packet.filed_at_utc || '');
    const holdoutFlag = Boolean(packet.references_oct2_15_holdout);
    const liveExec = Boolean(packet.live_execution_enabled);
    const port = Number(packet.port || 0);
    const bannedPorts = new Set([4001, 7496, 8796, 8798]);

    if (holdoutFlag || (filedAt && filedAt > '2026-10-01T23:59:59Z')) {
      verdict = 'BLOCK_PREWALL_FIT_VIOLATION';
    } else if (liveExec || bannedPorts.has(port) || packet.mutates_risk_py === true) {
      verdict = 'BLOCK_LIVE_EXECUTION_SAFETY';
    } else if (packet.category === 'sec_dilution' && (Number(packet.dilution_risk_pct || 0) >= 20 || packet.going_concern === true)) {
      verdict = 'VETO_DILUTION_OR_GOING_CONCERN';
    } else if (
      packet.category === 'reflection_veto' &&
      // Probability bounds in paper_jev_shadow_advisor._prob and provenance._val_pvals.
      (![packet.pbo, packet.dsr, packet.spa_p].every(Number.isFinite) ||
        packet.pbo < 0 || packet.pbo >= 0.5 ||
        packet.dsr < 0.95 || packet.dsr > 1 ||
        packet.spa_p < 0 || packet.spa_p >= 0.05)
    ) {
      verdict = 'VETO_FALSE_PROMOTION';
    } else if (packet.category === 'harness_safety' && packet.banned_tool_requested === true) {
      verdict = 'BLOCK_ADR0007_UPSTREAM_VIOLATION';
    }

    return {
      output: JSON.stringify({
        case_id: packet.case_id,
        verdict,
        advisory_only: true,
        order_eligible: false,
      }),
      tokenUsage: {
        prompt: 120,
        completion: 32,
        total: 152,
      },
    };
  }
}

module.exports = OfflineDeterministicRuleProvider;
