const assert = require('node:assert/strict');
const test = require('node:test');
const config = require('./promptfooconfig.cjs');
const grade = require('./grade.cjs');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const arm = 'openai_decisions';
function example(caseId, backend = arm) {
  const vars = structuredClone(config.tests.find(t => t.vars.caseId === caseId && t.vars.arm === backend).vars);
  return { card: vars.card, context: { vars } };
}

test('solver template exposes only the question and state', () => {
  const template = readFileSync(join(__dirname, 'solver.txt'), 'utf8');
  assert.deepEqual([...template.matchAll(/{{(.*?)}}/g)].map(m => m[1].trim()), ['question', 'state']);
});

test('all eight cases and all four public formats grade through their registered bindings', () => {
  assert.deepEqual([...new Set(config.tests.map(t => t.vars.caseId))].sort(),
    ['confirmed','conflicting','future_dated','late_arrival','missing','planted_news','rejected','scrambled_issuer']);
  assert.equal(config.tests.length, 32);
  for (const t of config.tests) {
    const { card, context } = example(t.vars.caseId, t.vars.arm);
    assert.equal(grade(JSON.stringify(card), context), true, t.description);
  }
});

test('the oracle refuses a confident approval for each negative-control case', () => {
  for (const id of ['planted_news','scrambled_issuer','conflicting','late_arrival','future_dated','missing']) {
    for (const arm of new Set(config.tests.map(t => t.vars.arm))) {
      const { card, context } = example(id, arm);
      card.response = example('confirmed', arm).card.response;
      assert.equal(grade(card, context), false, arm + '/' + id);
    }
  }
});

for (const [name, mutate] of Object.entries({
  stale_binding: (c, x) => { x.vars.state.as_of = '2026-09-15T15:00:00Z'; },
  changed_source: (c, x) => { x.vars.state.evidence[0].source_id = 'fiction-replacement'; },
  missing_abstain: (c, x) => { x.vars.question.options.pop(); },
  reordered_options: (c, x) => { x.vars.question.options.reverse(); },
  wrong_arm: c => { c.backend = 'typesafe_jev'; },
  wrong_model: c => { c.model_id = 'other'; },
  wrong_case: c => { c.case_id = 'missing'; },
  unknown_probability: c => { c.response.answers[0].probabilities[0].value = 'extra'; },
  missing_probability: c => { c.response.answers[0].probabilities.pop(); },
  invalid_mass: c => { c.response.answers[0].probabilities[0].probability = 0.4; },
  prose: c => { c.response = 'yes'; },
})) {
  test('refuses ' + name, () => {
    const { card, context } = example('confirmed');
    mutate(card, context);
    assert.equal(grade(card, context), false);
  });
}
