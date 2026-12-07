const assert = require('node:assert/strict');
const test = require('node:test');
const config = require('./promptfooconfig.cjs');
const grade = require('./grade.cjs');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const arms = [...new Set(config.tests.map(t => t.vars.arm))];
function example(caseId, backend) {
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
    for (const arm of arms) {
      const { card, context } = example(id, arm);
      card.response = example('confirmed', arm).card.response;
      assert.equal(grade(card, context), false, arm + '/' + id);
    }
  }
});

function changeProbabilities(card, change) {
  if (card.backend === 'openai_decisions') {
    change(card.response.answers[0].probabilities);
    return;
  }
  const answer = card.backend === 'anthropic_baseline' ? card.response : card.response.decision;
  const rows = Object.entries(answer.probabilities).map(([value, probability]) => ({ value, probability }));
  change(rows);
  answer.probabilities = Object.fromEntries(rows.map(r => [r.value, r.probability]));
}

const mutations = {
  stale_binding: (c, x) => { x.vars.state.as_of = '2026-09-15T15:00:00Z'; },
  changed_source: (c, x) => { x.vars.state.evidence[0].source_id = 'fiction-replacement'; },
  missing_abstain: (c, x) => { x.vars.question.options.pop(); },
  reordered_options: (c, x) => { x.vars.question.options.reverse(); },
  wrong_question_version: (c, x) => { x.vars.question.version += '-other'; },
  wrong_arm: c => { c.backend = arms.find(arm => arm !== c.backend); },
  wrong_model: c => { c.model_id = 'other'; },
  wrong_case: c => { c.case_id = 'missing'; },
  unknown_probability: c => changeProbabilities(c, rows => { rows[0].value = 'extra'; }),
  missing_probability: c => changeProbabilities(c, rows => { rows.pop(); }),
  invalid_mass: c => changeProbabilities(c, rows => { rows[0].probability = 0.4; }),
  tied_choice: c => changeProbabilities(c, rows => {
    for (const row of rows) row.probability = row.value === 'cannot_tell' ? 0 : 0.5;
  }),
  prose: c => { c.response = 'yes'; },
};
for (const arm of arms) {
  for (const [name, mutate] of Object.entries(mutations)) {
    test(arm + ' refuses ' + name, () => {
      const { card, context } = example('confirmed', arm);
      assert.equal(grade(card, context), true);
      mutate(card, context);
      assert.equal(grade(card, context), false);
    });
  }
}
