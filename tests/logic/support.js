"use strict";

const { describe, test } = require("node:test");
const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const events = require("node:events");
const fs = require("node:fs");
const net = require("node:net");
const path = require("node:path");
const tls = require("node:tls");
const vm = require("node:vm");

const { withEnv, withCleanup } = require("../common/fs-fixture");
const { formatHashrate, parseFormattedHashrate } = require("../common/miner-command");
const specReporter = require("../common/spec-reporter");
const repoRoot = path.join(__dirname, "..", "..");

const testGlobal = globalThis;
const helper = require("../../helper.js");
const pool = require("../../pool.js");
const opts = require("../../opts.js");
const compilerPolicy = require("../../compiler-policy.js");
const gpuTuning = require("../../gpu-tuning.js");
const momSource = fs.readFileSync(path.join(repoRoot, "mom.js"), "utf8");
const noOp = () => undefined;

function unexpectedPoolJob(_job) { throw new Error("unexpected pool job"); }

// Deliver JSON messages from the pool as newline-terminated lines in one socket chunk.
function sendLines(socket, ...messages) {
  socket.emit("data", Buffer.from(messages.map((message) => JSON.stringify(message) + "\n").join("")));
}

function completeMiningJob(job) {
  if (typeof job.algo !== "string") { throw new Error("pool job is missing mining fields"); }
  const { submit_mode: _submitMode, ...nativeJob } = job;
  return { ...nativeJob, algo: job.algo, dev: typeof job.dev === "string" ? job.dev : "cpu" };
}

async function loadMinerWithStubs(options = {}) {
  const moduleStub = { exports: {}}, globalStub = {}, coreEvents = new events.EventEmitter();
  // The stubs append to these arrays even after VM initialization. Keep one live history per miner.
  const history = {
    sentMessages: [], workerCloseDeadlines: [], exitCodes: [], timers: [],
    poolWrites: [], poolConnects: [], poolSwitches: [], poolJobFailures: [], loggedErrors: [], loggedMessages: [],
  };
  const writtenStdout = [], capturedTimers = new Map(), algoParams = options.algoParams || {};
  let createdCoreCount = 0, recreatedThreadCount = 0, capturedSetJob = null, capturedBenchAlgo = null;

  const helperStub = {
    ...helper,
    cluster_process: () => false,
    create_core: () => {
      ++createdCoreCount;
      return {
        from: coreEvents,
        emit_to: (name) => {
          if (options.deferCoreResponses) { return; }
          if (name === "algo_params") {
            const fail = options.algoParamsError;
            setImmediate(() => coreEvents.emit(fail ? "error" : "algo_params",
              fail ? { message: "algo params failed" } : algoParams));
          } else if (name === "read_msr") {
            setImmediate(() => coreEvents.emit("error", { message: "skip" }));
          }
        },
      };
    },
    exit_now: (code) => history.exitCodes.push(code),
    recreate_threads: () => { ++recreatedThreadCount; },
    worker_generation: () => recreatedThreadCount,
    closeWorkers: (deadline) => {
      history.workerCloseDeadlines.push(deadline);
      return options.closeWorkerTargets || [];
    },
    messageWorkers: (msg) => history.sentMessages.push(msg),
    log: (message) => history.loggedMessages.push(message),
    log1: noOp, log2: noOp, log3: noOp,
    log_err: (message) => history.loggedErrors.push(message),
  };

  const poolStub = {
    waitForPendingShares: options.waitForPendingShares || (() => Promise.resolve()),
    connect_pool_throttle: (pool_id, setJob) => { history.poolConnects.push(pool_id); capturedSetJob = setJob; },
    pool_write: (pool_id, json) => {
      if (typeof pool_id !== "number") { throw new TypeError("pool_write requires a numeric pool ID"); }
      history.poolWrites.push({ pool_id, json });
    },
    switch_pool: (pool_id) => history.poolSwitches.push(pool_id),
    fail_pool_job: (job_token, message) => history.poolJobFailures.push({ job_token, message }),
  };

  // Give every VM-loaded miner its own signal emitter so repeated tests never leak signal handlers.
  const processStub = Object.assign(new events.EventEmitter(), {
    argv: options.argv || [ "node", "mom.js", "mine", "pool.example:1", "user" ],
    env: { ...process.env, ...(options.env || {}) }, platform: options.platform || process.platform,
    stderr: process.stderr, stdin: options.stdin || process.stdin, stdout: process.stdout, exitCode: null,
    exit: (code) => { throw new Error(`unexpected exit ${code}`); },
  });
  const fsStub = {
    ...fs,
    writeSync: (fd, data) => {
      if (fd !== 1) { return fs.writeSync(fd, data); }
      writtenStdout.push(data);
      return data.length;
    },
  };
  const detachedSetTimeout = (callback, delay, ...args) => {
    const record = { callback: () => { clearTimeout(timer); record.cleared = true; callback(...args); },
      delay: delay ?? 0, cleared: false };
    const timer = setTimeout(record.callback, delay);
    history.timers.push(record);
    capturedTimers.set(timer, record);
    timer.unref?.();
    return timer;
  };
  const capturedClearTimeout = (timer) => {
    const record = timer && capturedTimers.get(timer);
    if (record) { record.cleared = true; }
    clearTimeout(timer);
  };
  const stubs = {
    "node:fs": fsStub, "./helper.js": helperStub, "./pool.js": poolStub,
    "./opts.js": opts, "./compiler-policy.js": compilerPolicy, "./gpu-tuning.js": gpuTuning,
  };
  const requireStub = (id) => {
    if (Object.hasOwn(stubs, id)) { return stubs[id]; }
    if (id === "./miner/gpu-autotune") {
      const create = require(path.join(repoRoot, id));
      return (deps) => { capturedBenchAlgo = deps.benchAlgo; return create(deps); };
    }
    return (id.startsWith("./miner/") || id.startsWith("./helper/")) ? require(path.join(repoRoot, id)) : require(id);
  };

  const wrapped = `(function(require,module,exports,process,global,console,Buffer,setTimeout,clearTimeout,setInterval,setImmediate){${momSource}})`;
  vm.runInNewContext(wrapped, {})(requireStub, moduleStub, moduleStub.exports, processStub, globalStub, console, Buffer,
    detachedSetTimeout, capturedClearTimeout, noOp, setImmediate);

  const hasExpectedMessage = () =>
    options.waitForMessageType && history.sentMessages.some(({ type }) => type === options.waitForMessageType);
  for (let i = 0; i < 10 && !capturedSetJob && !hasExpectedMessage(); ++i) {
    await new Promise((resolve) => setImmediate(resolve));
  }
  const testExports = moduleStub.exports.__test;
  if (!testExports || !globalStub.opt || !capturedBenchAlgo) {
    throw new Error("VM miner did not initialize test helpers, global options, or benchmarking");
  }
  return {
    getSetJob: () => {
      if (!capturedSetJob) { throw new Error("VM miner did not register a pool job callback"); }
      return capturedSetJob;
    },
    global: globalStub, ...testExports, coreEvents, process: processStub, ...history,
    recreatedThreadCount: () => recreatedThreadCount, createdCoreCount: () => createdCoreCount,
    writtenStdout: writtenStdout.join(""), benchAlgo: capturedBenchAlgo,
  };
}

function mockPoolConfig(overrides = {}) {
  return {
    url: "pool.example", port: 1, is_tls: false, is_keepalive: false, socket: null, keepalive: null,
    last_job: null, job_state: {}, last_connect_time: 0, pending_submit_count: 0, good_shares: 0, bad_shares: 0,
    login: "wallet", pass: "x", logged_in: false, ...overrides,
  };
}

function mockPoolOptions(options = {}) {
  return {
    log_level: 0, job: {}, pools: [ mockPoolConfig(options.pool) ],
    pool_ids: { active: 0, primary: 0, donate: null },
    pool_time: { first_job_wait: 0.001, connect_throttle: 60, close_wait: 60, keepalive: 60, ...options.pool_time },
    algo_params: {}, bench_algo_params: 1, default_msrs: {}, gpu_tune: 0, save_config: "", ...options.opt,
  };
}

// Cancel the per-connection timers that pool.js clear_pool_connection would, so none outlives a test.
function clearPoolTimers(poolConfig) {
  if (poolConfig.keepalive !== null) { clearTimeout(poolConfig.keepalive); }
  poolConfig.keepalive = null;
  clearTimeout(poolConfig.first_job_timer);
  clearTimeout(poolConfig.response_timer);
  clearTimeout(poolConfig.idle_timer);
}

async function withMockPool(options, callback) {
  const originalConnect = net.connect, originalSwitchPool = pool.switch_pool, previousOpt = testGlobal.opt;
  const socket = options.socket || new events.EventEmitter(), writes = [];
  let switched = false;
  socket.write = options.write || ((message) => { writes.push(JSON.parse(message)); });
  socket.destroy = options.destroy || (() => { socket.destroyed = true; });
  net.connect = () => socket;
  pool.switch_pool = () => { switched = true; };
  testGlobal.opt = mockPoolOptions(options);

  try {
    const poolConfig = testGlobal.opt?.pools[0];
    if (!poolConfig) { throw new Error("mock pool was not created"); }
    return await callback({ socket, writes, switched: () => switched, poolConfig });
  } finally {
    for (const poolConfig of testGlobal.opt?.pools || []) {
      clearPoolTimers(poolConfig);
      poolConfig.socket = null;
    }
    await new Promise((resolve) => setTimeout(resolve, 5));
    net.connect = originalConnect;
    pool.switch_pool = originalSwitchPool;
    if (previousOpt) { testGlobal.opt = previousOpt; } else { delete testGlobal.opt; }
  }
}

function completeOneBenchmark(miner, rate = "1") {
  miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: rate }});
}

const recordJobs = (jobs) => (job) => { jobs.push(job); return completeMiningJob(job); };

/** Run `callback` against a mock pool already attached via `pool.connect_pool_throttle(0, ...)`. */
async function withConnectedPool(options, callback) {
  const { connect = true, onJob, miner, ...poolOptions } = options || {};
  const jobs = [];
  return withMockPool(poolOptions, (ctx) => {
    if (miner) { miner.global.opt.pools[0] = ctx.poolConfig; }
    const handler = onJob || (miner
      ? (job) => { const prepared = miner.getSetJob()(job); jobs.push(prepared); return prepared; }
      : recordJobs(jobs));
    pool.connect_pool_throttle(0, handler);
    if (connect) { ctx.socket.emit("connect"); }
    return callback({ ...ctx, jobs, send: (...messages) => sendLines(ctx.socket, ...messages) });
  });
}

// One ordered log can span multiple levels. Restore all methods together, even on rejection.
async function captureLogs(methods, run) {
  const logs = [], previous = {}, capture = (message) => logs.push(message);
  for (const method of [].concat(methods)) { previous[method] = helper[method]; helper[method] = capture; }
  try { await run(logs); } finally { Object.assign(helper, previous); }
  return logs;
}

const captureErrorLogs = (run) => captureLogs("log_err", run);

function withOptionErrors(run) {
  const previous = opts.print_help;
  opts.print_help = (message) => { throw new Error(message); };
  return withCleanup(run, () => { opts.print_help = previous; });
}

function submitResult(miner, value = {}, thread_id = 0) {
  miner.messageHandler({
    thread_id, type: "result",
    value: { pool_id: "0", worker_id: "worker", job_id: "job", job_token: "token", hash: "00".repeat(32), ...value },
  });
}

async function testSubmit(lastJob, value = {}, poolOverrides = {}) {
  const miner = await loadMinerWithStubs(), poolConfig = miner.global.opt.pools[0];
  Object.assign(poolConfig, poolOverrides, { last_job: { job_id: "job", job_token: "token", ...lastJob }});
  submitResult(miner, { job_id: poolConfig.last_job.job_id, ...value });
  return miner;
}

function positiveAlgoParams(algos) {
  return Object.fromEntries(algos.map((algo, index) => [ algo, { dev: "cpu", perf: index + 1, backend: "auto", tuning: {}}]));
}

async function flushImmediate(count = 2) {
  for (let i = 0; i < count; ++i) { await new Promise((resolve) => setImmediate(resolve)); }
}

const mineArgv = (...extra) => [ "node", "mom.js", "mine", "pool.example:1", "wallet", ...extra ];

module.exports = {
  describe, test, assert, spawnSync, events, fs, path, tls,
  opts, helper, pool, compilerPolicy, formatHashrate, parseFormattedHashrate,
  specReporter, repoRoot, noOp, loadMinerWithStubs, mockPoolConfig,
  mockPoolOptions, clearPoolTimers, withMockPool, completeOneBenchmark, unexpectedPoolJob, completeMiningJob, sendLines,
  recordJobs, withConnectedPool, captureLogs, captureErrorLogs, withEnv, withOptionErrors,
  submitResult, testSubmit, positiveAlgoParams, flushImmediate, mineArgv,
};
