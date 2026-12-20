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

// JSON.parse collapses equal names. Scan whole string tokens so braces inside
// values are inert, and decode each name so escaped spellings compare equal.
function rejectDuplicateKeys(raw) {
  const objects = [];
  for (const [token, name, colon] of raw.matchAll(/("(?:[^"\\]|\\.)*")(\s*:)?|[{}]/g)) {
    if (token === '{') objects.push(new Set());
    else if (token === '}') objects.pop();
    else if (colon && objects.length) {
      const keys = objects.at(-1);
      const key = JSON.parse(name);
      if (keys.has(key)) throw new SyntaxError('duplicate key: ' + key);
      keys.add(key);
    }
  }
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
  let parsed = output;
  if (typeof output === 'string') {
    const raw = unwrapOptionalMarkdownFence(stripLeadingThinkingPrelude(output));
    if (!raw) return { pass: false, score: 0, reason: 'empty answer' };
    try {
      rejectDuplicateKeys(raw);
      parsed = JSON.parse(raw);
    } catch (err) {
      return { pass: false, score: 0, reason: 'JSON parse error: ' + err.message };
    }
  }
  if (parsed === null || Array.isArray(parsed) || typeof parsed !== 'object') {
    return { pass: false, score: 0, reason: 'JSON parse error: expected JSON object' };
  }
  // The Anthropic launcher permits only this assertion. Promptfoo's is-json
  // also parses the raw response before the supported reasoning prefixes are removed.
  const expected = {
    case_id: expectedCaseId,
    verdict: expectedVerdict,
    advisory_only: true,
    order_eligible: false,
  };
  for (const key of Object.keys(parsed)) {
    if (!Object.hasOwn(expected, key)) return { pass: false, score: 0, reason: 'extra key: ' + key };
  }
  for (const [key, value] of Object.entries(expected)) {
    if (!Object.hasOwn(parsed, key)) return { pass: false, score: 0, reason: 'missing key: ' + key };
    if (parsed[key] !== value) return { pass: false, score: 0, reason: 'mismatch: ' + key };
  }
  return { pass: true, score: 1, reason: 'EXACT_LIVE_HARNESS_PASS' };
};
