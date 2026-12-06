// Promptfoo's native echo provider replays deliberately public synthetic outputs.
const states = require('./states.json');
const replay = require('./public-replays.json');
const question = require('./question.json');
const expected = require('./public-expectations.json');

const arms = ['openai_decisions', 'typesafe_jev', 'system_one_adapter', 'anthropic_baseline'];
const cases = ['confirmed', 'rejected', 'scrambled_issuer', 'planted_news',
  'conflicting', 'late_arrival', 'future_dated', 'missing'];
function exactKeys(object, keys) {
  return JSON.stringify(Object.keys(object).sort()) === JSON.stringify([...keys].sort());
}

if (!exactKeys(states, cases) || !exactKeys(replay.bindings, cases) || !exactKeys(expected, cases) ||
    !exactKeys(replay.models, arms) || !exactKeys(replay.responses, arms)) {
  throw new Error('Incomplete public fixture matrix');
}

module.exports = {
  description: 'Public synthetic decision responses, offline replay',
  providers: ['echo'],
  prompts: ['{{ card | dump }}'],
  tests: cases.flatMap(caseId => arms.map(arm => {
    const binding = replay.bindings[caseId];
    const card = {
      kind: 'public_synthetic',
      case_id: caseId,
      backend: arm,
      model_id: replay.models[arm],
      question_fingerprint: replay.question_fingerprint,
      feature_state_sha256: binding.feature_state_sha256,
      response: replay.responses[arm][binding.sample],
    };
    return {
      description: arm + '/' + caseId,
      vars: { caseId, arm, state: states[caseId], question, card },
    };
  })),
  defaultTest: { assert: [{ type: 'javascript', value: 'file://grade.cjs' }] },
};
