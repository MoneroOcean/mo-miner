"use strict";

const os = require("node:os");
const {
  assert, test, fs, opts, helper, compilerPolicy, loadMinerWithStubs, mineArgv,
} = require("../logic/support");
const { normalizeAlgoName } = require("../../miner/algorithms");
const gpuTuning = require("../../gpu-tuning");

// Each test owns its VM, including process listeners, pools and pending worker callbacks.
function minerTest(name, check) {
  test(name, async () => {
    const miner = await loadMinerWithStubs();
    return check(miner, miner.global.opt);
  });
}

// Supply the same policy and tuning defaults to isolated discovery tests without sharing live options.
function environment(overrides = {}) {
  return require("../../miner/environment")({
    fs, os, process, opt: opts.create_default_opts(), compilerPolicy, gpuTuning, normalizeAlgoName,
    requestedJobBackend: () => "auto", jobBackend: () => "auto", configuredTuning: () => ({}),
    resolvedDeviceList: (_algo, configured, heuristic) => configured || heuristic, ...overrides,
  });
}

const loadMine = (args, options) => loadMinerWithStubs({ argv: mineArgv(...args), ...options });
const loadBench = (algo, args = [], options) => loadMinerWithStubs({
  argv: [ "node", "mom.js", "bench", algo, ...args ], ...options, waitForMessageType: "bench",
});

// Model a pool that already negotiated its capabilities before assigning a PearlHash seed partition.
async function loadPearlMiner(extensions, dev) {
  const miner = await loadMinerWithStubs(), { opt } = miner.global;
  opt.job.algo = "pearlhash";
  if (dev) { opt.job.dev = dev; }
  opt.algo_params.pearlhash = { dev: dev ?? "cpu", perf: 1, backend: "auto", tuning: {}};
  const active = opt.pool_ids.active;
  assert.ok(active != null && opt.pools[active], `Missing pool ${active}`);
  opt.pools[active].extensions = extensions;
  return miner;
}

// Validate the full command at the worker boundary, including every field omitted by a malformed fixture.
function assertBenchCommand(job, accepted) {
  const dispatch = () => helper.messageWorkers({ type: "bench", job });
  if (accepted) {
    assert.doesNotThrow(dispatch, JSON.stringify(job));
  } else {
    assert.throws(dispatch, /Invalid worker command/, JSON.stringify(job));
  }
}

function sentJob(miner, type, label = type) {
  const message = miner.sentMessages.find((item) => item.type === type);
  assert.ok(message?.job, `${label} did not dispatch`);
  return message.job;
}

const benchCount = (miner) => miner.sentMessages.filter((msg) => msg.type === "bench").length;
const workerError = (message, fields) => ({ type: "error", thread_id: 0, value: { message, ...fields }});

function reportProgress(miner, { pool_id, job_id, job_token }, nonce, thread_id = 0) {
  miner.messageHandler({ type: "last_nonce", thread_id, value: {
    pool_id: String(pool_id), job_id: String(job_id), job_token, nonce,
  }});
}

// The process status is set before an actual exit. Check forced exits only at the requested checkpoints.
function assertShutdown(miner, status, deadlines, exits) {
  assert.equal(miner.process.exitCode, status);
  assert.deepEqual(miner.workerCloseDeadlines, deadlines);
  if (exits !== undefined) { assert.deepEqual(miner.exitCodes, exits); }
}

module.exports = {
  minerTest, environment, loadMine, loadBench, loadPearlMiner, assertBenchCommand,
  sentJob, benchCount, workerError, reportProgress, assertShutdown,
};
