const states = require('./states.json');
const question = require('./question.json');

// Run the real template through Promptfoo without a model or scoring key.
module.exports = {
  description: 'Public solver-input rendering',
  providers: ['echo'],
  prompts: ['file://solver.txt'],
  tests: Object.entries(states).map(([caseId, state]) => ({
    description: caseId,
    vars: { question: JSON.stringify(question), state: JSON.stringify(state) },
    assert: [
      { type: 'contains', value: JSON.stringify(question) },
      { type: 'contains', value: JSON.stringify(state) },
      { type: 'not-contains', value: 'public-fixture/' },
    ],
  })),
};
