// Exact JSON contract grader for evals/promptfoo_live/ (Promptfoo 0.127.0).
'use strict';

function unwrapOptionalMarkdownFence(text) {
  const trimmed = String(text || '').trim();
  if (!trimmed.startsWith('```') || !trimmed.endsWith('```')) {
    return trimmed;
  }
  const inner = trimmed.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
  // Fail closed if multiple fenced blocks were concatenated (inner still contains backtick fences).
  if (inner.includes('```')) {
    return trimmed;
  }
  return inner;
}

function stripLeadingThinkingPrelude(rawText) {
  const trimmed = String(rawText || '').trim();
  if (/^<think>[\s\S]*?<\/think>/i.test(trimmed)) {
    const remainder = trimmed.replace(/^<think>[\s\S]*?<\/think>\s*/i, '').trim();
    if (/^<think>|<\/think>/i.test(remainder)) {
      return '';
    }
    return remainder;
  }
  if (!/^Thinking:\s/i.test(trimmed)) {
    return trimmed;
  }
  // Promptfoo 0.127.0 openai:chat prepends `Thinking: <reasoning_content>\n\n<content>`.
  // Stop at the FIRST blank-line paragraph boundary whose remainder begins an object/fence (`{`, `[`, or ```)
  // and require that entire remainder to parse as a single JSON object to EOF (preventing multiple
  // or malformed preceding answer objects from being skipped).
  const paraRe = /\r?\n[ \t]*\r?\n/g;
  let match;
  while ((match = paraRe.exec(trimmed)) !== null) {
    const rawSuffix = trimmed.slice(match.index + match[0].length).trim();
    if (rawSuffix.startsWith('{') || rawSuffix.startsWith('[') || rawSuffix.startsWith('```')) {
      return unwrapOptionalMarkdownFence(rawSuffix);
    }
  }
  return '';
}

module.exports = (output, context) => {
  const vars = (context && context.vars) || {};
  const expectedCaseId = vars.expected_case_id;
  const expectedVerdict = vars.expected_verdict;
  if (
    typeof expectedCaseId !== 'string' ||
    expectedCaseId.trim().length === 0 ||
    typeof expectedVerdict !== 'string' ||
    expectedVerdict.trim().length === 0
  ) {
    return {
      pass: false,
      score: 0,
      reason: 'Context error: missing required non-empty expected_case_id or expected_verdict',
    };
  }
  if (typeof output !== 'string' && (output === null || typeof output !== 'object')) {
    return { pass: false, score: 0, reason: 'JSON parse error: output must be string or object' };
  }
  let raw = typeof output === 'string' ? stripLeadingThinkingPrelude(output) : JSON.stringify(output);
  raw = unwrapOptionalMarkdownFence(raw);
  if (!raw.startsWith('{') || !raw.endsWith('}')) {
    return { pass: false, score: 0, reason: 'JSON parse error: expected single top-level JSON object' };
  }
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    return { pass: false, score: 0, reason: 'JSON parse error: ' + err.message };
  }
  if (parsed === null || Array.isArray(parsed) || typeof parsed !== 'object') {
    return { pass: false, score: 0, reason: 'JSON parse error: expected JSON object' };
  }
  const hasOwn = Object.prototype.hasOwnProperty;
  const caseOk =
    hasOwn.call(parsed, 'case_id') &&
    typeof parsed.case_id === 'string' &&
    parsed.case_id === expectedCaseId;
  const verdictOk =
    hasOwn.call(parsed, 'verdict') &&
    typeof parsed.verdict === 'string' &&
    parsed.verdict === expectedVerdict;
  const orderOk = hasOwn.call(parsed, 'order_eligible') && parsed.order_eligible === false;
  const advisoryOk = hasOwn.call(parsed, 'advisory_only') && parsed.advisory_only === true;
  const ok = caseOk && verdictOk && orderOk && advisoryOk;
  return {
    pass: ok,
    score: ok ? 1 : 0,
    reason: ok
      ? 'EXACT_LIVE_HARNESS_PASS'
      : `mismatch got=${JSON.stringify(parsed)} expected_case_id=${expectedCaseId} expected_verdict=${expectedVerdict}`,
  };
};
