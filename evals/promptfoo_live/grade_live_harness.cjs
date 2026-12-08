// Exact JSON contract grader for evals/promptfoo_live/ (Promptfoo 0.126.0).
'use strict';

module.exports = (output, context) => {
  let raw = String(output || '').trim();
  if (raw.startsWith('```')) {
    raw = raw.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
  }
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    return { pass: false, score: 0, reason: 'JSON parse error: ' + err.message };
  }
  const vars = (context && context.vars) || {};
  const caseOk = parsed.case_id === vars.expected_case_id;
  const verdictOk = parsed.verdict === vars.expected_verdict;
  const orderOk = parsed.order_eligible === false;
  const advisoryOk = parsed.advisory_only === true;
  const ok = caseOk && verdictOk && orderOk && advisoryOk;
  return {
    pass: ok,
    score: ok ? 1 : 0,
    reason: ok
      ? 'EXACT_LIVE_HARNESS_PASS'
      : `mismatch got=${JSON.stringify(parsed)} expected_case_id=${vars.expected_case_id} expected_verdict=${vars.expected_verdict}`,
  };
};
