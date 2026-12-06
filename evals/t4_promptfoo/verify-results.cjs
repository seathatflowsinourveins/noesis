const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const solver = require('./solver-inputs.cjs');
const replay = require('./promptfooconfig.cjs');
const grade = require('./grade.cjs');

const template = readFileSync(join(__dirname, 'solver.txt'), 'utf8').trimEnd();

function verifyFile(document, tests, startedAt, check) {
  const { results: rows, stats, timestamp } = document.results;
  const producedAt = Date.parse(timestamp);
  assert.ok(producedAt >= startedAt && producedAt <= Date.now(), 'result outside this run');
  assert.equal(stats.successes, tests.length);
  assert.equal(stats.failures, 0);
  assert.equal(stats.errors, 0);
  assert.ok(Array.isArray(rows), 'missing detailed results');
  assert.equal(rows.length, tests.length, 'incorrect number of detailed results');

  const remaining = new Map(tests.map(t => [t.description, t.vars]));
  for (const row of rows) {
    const id = row.testCase.description;
    assert.ok(remaining.has(id), 'unexpected or duplicate result: ' + id);
    assert.equal(row.provider.id, 'echo', id);
    assert.equal(row.success, true, id);
    assert.equal(row.gradingResult.pass, true, id);
    assert.equal(row.failureReason, 0, id);
    assert.equal(typeof row.response.output, 'string', id);
    check(row, remaining.get(id));
    remaining.delete(id);
  }
  assert.equal(remaining.size, 0, 'missing expected identities');
}

function verifyResults(inputs, results, startedAt) {
  assert.ok(Number.isSafeInteger(startedAt) && startedAt > 0, 'missing run start');
  verifyFile(inputs, solver.tests, startedAt, (row, vars) => {
    assert.deepEqual(row.vars, vars);
    assert.deepEqual(row.testCase.vars, vars);
    const rendered = template.replace(/{{(question|state)}}/g, (_, key) => vars[key]);
    assert.equal(row.response.output, rendered, row.testCase.description);
  });
  verifyFile(results, replay.tests, startedAt, (row, vars) => {
    for (const actual of [row.vars, row.testCase.vars]) {
      assert.equal(actual.caseId, vars.caseId);
      assert.equal(actual.arm, vars.arm);
      assert.deepEqual(actual.question, vars.question);
      assert.deepEqual(actual.state, vars.state);
    }
    // Promptfoo redacts hashes in serialized vars.card. The echo response preserves them.
    const card = JSON.parse(row.response.output);
    assert.deepEqual(card, vars.card, row.testCase.description);
    assert.equal(grade(card, { vars }), true, row.testCase.description);
  });
}

module.exports = verifyResults;
if (require.main === module) {
  const [solverPath, replayPath] = process.argv.slice(2);
  verifyResults(JSON.parse(readFileSync(solverPath, 'utf8')), JSON.parse(readFileSync(replayPath, 'utf8')),
    Number(process.env.T4_RUN_STARTED_AT));
  console.log('Verified 8 solver cases and 32 case/backend results.');
}
