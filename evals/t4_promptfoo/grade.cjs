const { createHash } = require('node:crypto');
const expected = require('./public-expectations.json');
const models = require('./public-replays.json').models;
const frozenQuestion = require('./question.json');

function digest(value) {
  return createHash('sha256').update(JSON.stringify(value), 'utf8').digest('hex');
}

function grade(output, context) {
  const { caseId, state, question } = context.vars;
  const arm = context.vars.arm;
  const card = typeof output === 'string' ? JSON.parse(output) : output;
  if (!Object.hasOwn(expected, caseId) || !Object.hasOwn(models, arm) ||
      card?.kind !== 'public_synthetic' || card.case_id !== caseId ||
      card.backend !== arm || card.model_id !== models[arm] ||
      card.feature_state_sha256 !== digest(state) || question.version !== frozenQuestion.version ||
      card.question_fingerprint !== digest([question.text, question.options])) return false;

  const options = question.options;
  if (!options.includes('cannot_tell') || new Set(options).size !== options.length) return false;

  let choice, distribution;
  if (arm === 'openai_decisions') {
    const answers = card.response?.answers;
    if (!Array.isArray(answers) || answers.length !== 1 ||
        answers[0]?.name !== 'decision' || answers[0]?.type !== 'choice') return false;
    choice = answers[0].choice;
    const rows = answers[0].probabilities;
    if (!Array.isArray(rows) || rows.length !== options.length || rows.some(r => !r)) return false;
    distribution = Object.fromEntries(rows.map(r => [r.value, r.probability]));
  } else {
    const answer = arm === 'anthropic_baseline' ? card.response : card.response?.decision;
    choice = answer?.choice;
    distribution = answer?.probabilities;
  }
  if (choice !== expected[caseId] || !distribution || Array.isArray(distribution) ||
      typeof distribution !== 'object' || Object.keys(distribution).length !== options.length) return false;
  const values = options.map(option => distribution[option]);
  return values.every(p => Number.isFinite(p) && p >= 0 && p <= 1) &&
    Math.abs(values.reduce((sum, p) => sum + p, 0) - 1) <= 1e-6 &&
    options.every(option => option === choice || distribution[option] < distribution[choice]);
}

module.exports = function assertion(output, context) {
  try {
    return grade(output, context);
  } catch (error) {
    if (error instanceof SyntaxError || error instanceof TypeError) return false;
    throw error;
  }
};
