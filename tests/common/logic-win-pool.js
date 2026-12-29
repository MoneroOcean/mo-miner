"use strict";

const {
  assert, test, withConnectedPool, unexpectedPoolJob, captureErrorLogs, loadMinerWithStubs, testSubmit,
} = require("../logic/support");
const { assertFields } = require("./logic-win-contracts");

const loginResult = (result) => ({ id: 1, jsonrpc: "2.0", error: null, result });
const subscribeOk = loginResult([[ "mining.notify", "1" ], "080c", 6 ]);
const authorizeOk = { jsonrpc: "2.0", id: 2, error: null, result: true };
const shareTarget = "00000000ffff" + "00".repeat(26);

// Skip the socket's connect event when the test supplies its own login or starts after authorization.
const noConnect = { connect: false };
const noConnectOrJob = { connect: false, onJob: unexpectedPoolJob };
const jobPool = (pool, algo) => ({ pool, opt: { job: { algo }}, connect: false });
const poolTest = (name, options, check) => test(name, () => withConnectedPool(options, check));

// A rejected row can close its socket. Finish teardown before starting another row on the shared transport.
function poolCases(name, options, rows, check) {
  test(name, async () => {
    for (const [ index, row ] of rows.entries()) {
      const setup = typeof options === "function" ? options(row) : options;
      await withConnectedPool(setup, (ctx) => check(ctx, row, index));
    }
  });
}

// Route decoded jobs through a fresh VM miner and expose both sides of that connection.
async function withMinerPool(options, check) {
  const miner = await loadMinerWithStubs();
  return withConnectedPool({ ...options, miner }, (ctx) => check({ ...ctx, miner }));
}

const minerPoolTest = (name, options, check) => test(name, () => withMinerPool(options, check));

// Preserve wire types and check every named field, even when the expected value is undefined.
function assertJob(job, expected, label = "job") {
  assert.ok(job, `Missing ${label}`);
  assertFields(job, expected, label);
  return job;
}

// Without an extranonce the session's random nonce must still fit an exact JSON integer.
function assertSessionNonce(nonce) {
  assert.equal(typeof nonce, "string");
  assert.match(nonce, /^000[0-9a-f]{13}$/);
  assert.ok(Number.isSafeInteger(Number.parseInt(nonce, 16)));
}

// Check one complete Stratum request, including the type and ordering of every parameter.
function assertStratumSubmit(miner, params) {
  assert.equal(miner.poolWrites.length, 1);
  assert.deepEqual(miner.poolWrites[0]?.json, { jsonrpc: "2.0", id: 3, method: "mining.submit", params });
}

function stratumSubmitTest(name, job, value, params, pool) {
  test(name, async () => assertStratumSubmit(await testSubmit(job, value, pool), params));
}

// Include any errors raised during socket teardown before checking the complete log.
const poolErrors = (options, run) => captureErrorLogs(() => withConnectedPool(options, run));
function poolErrorTest(name, options, run, check) {
  test(name, async () => check(await poolErrors(options, run)));
}

function assertPoolClosed({ jobs, socket, poolConfig }, expectedJobs, message) {
  assert.equal(jobs.length, expectedJobs, message);
  assert.equal(socket.destroyed, true, message);
  assert.equal(poolConfig.last_job, null, message);
}

module.exports = {
  loginResult, subscribeOk, authorizeOk, shareTarget, noConnect, noConnectOrJob, jobPool, poolTest, poolCases,
  withMinerPool, minerPoolTest, assertJob, assertSessionNonce, assertStratumSubmit, stratumSubmitTest,
  poolErrors, poolErrorTest, assertPoolClosed,
};
