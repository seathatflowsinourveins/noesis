const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const test = require('node:test');
const verify = require('./verify-results.cjs');

// Exercise the serialized files emitted by the two pinned CLI runs.
const directory = process.env.T4_RESULTS_DIR;
const inputs = JSON.parse(readFileSync(join(directory, 'inputs.json'), 'utf8'));
const results = JSON.parse(readFileSync(join(directory, 'results.json'), 'utf8'));
const startedAt = Number(process.env.T4_RUN_STARTED_AT);

test('accepts the genuine solver and replay matrix in any row order', () => {
  const replay = structuredClone(results);
  replay.results.results.reverse();
  verify(inputs, replay, startedAt);
});

for (const [name, change] of Object.entries({
  'missing replay detail': (i, r) => { delete r.results.results; },
  'empty solver rows': i => { i.results.results.length = 0; },
  'empty replay rows': (i, r) => { r.results.results.length = 0; },
  'duplicate solver case': i => { i.results.results[1] = i.results.results[0]; },
  'duplicate replay pair': (i, r) => { r.results.results[1] = r.results.results[0]; },
  'wrong case description': i => { i.results.results[0].testCase.description = 'unregistered'; },
  'failed row with successful counters': (i, r) => { r.results.results[0].success = false; },
  'failed grade with successful counters': i => { i.results.results[0].gradingResult.pass = false; },
  'zero reported successes': (i, r) => { r.results.stats.successes = 0; },
  'earlier run': (i, r) => { r.results.timestamp = '2000-01-01T00:00:00.000Z'; },
  'changed solver output': i => { i.results.results[0].response.output = i.results.results[1].response.output; },
  'changed question version': (i, r) => { r.results.results[0].vars.question.version = 'other'; },
  'changed replay state': (i, r) => { r.results.results[0].testCase.vars.state.as_of = '2000-01-01T00:00:00Z'; },
  'wrong response binding': (i, r) => {
    const row = r.results.results[0];
    const card = JSON.parse(row.response.output);
    card.feature_state_sha256 = '0'.repeat(64);
    row.response.output = JSON.stringify(card);
  },
  'wrong returned backend': (i, r) => { r.results.results[0].response.output = r.results.results[1].response.output; },
})) {
  test('refuses ' + name, () => {
    const solver = structuredClone(inputs);
    const replay = structuredClone(results);
    change(solver, replay);
    assert.throws(() => verify(solver, replay, startedAt));
  });
}
