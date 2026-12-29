"use strict";

const crypto = require("node:crypto");
const { EventEmitter } = require("node:events");
const { PassThrough } = require("node:stream");
const s = require("./support");
const {
  describe, test, assert, opts, noOp, fs, path, helper, unexpectedPoolJob, loadMinerWithStubs, mockPoolConfig,
  withConnectedPool, completeOneBenchmark, withEnv, flushImmediate, mineArgv,
} = s;
const {
  assertFields, assertIncludes, assertRows, fixtureTest, plainTempDir, testCases, testRows,
} = require("../common/host-test");
const { loginResult, poolTest } = require("../common/logic-win-pool");
const {
  minerTest, environment, loadMine, loadBench, loadPearlMiner,
  sentJob, benchCount, workerError, reportProgress, assertShutdown,
} = require("../common/logic-win-miner");
const makeMinerExecution = require("../common/miner-execution");
const { benchmarkTestTimeoutMs, benchmarkTimeoutMs } = require("../common/miner-command");

function required(value, label) {
  assert.ok(value, `Missing ${label}`);
  return value;
}

const requireJobMessage = (message) => required(message?.job, "worker job");
const requireTimer = (timer) => required(timer, "timer");

// Keep discovery and saved rates independent. Some cases need the default benchmark policy to decide
// whether a cached rate is still valid. Others bypass it or wait explicitly for the first benchmark.
function loadSelection(job, algoParams, saved = {}, benchmark = "skip") {
  const args = [];
  for (const [ key, value ] of Object.entries(job)) { args.push(`--job.${key}`, value); }
  if (benchmark === "skip") { args.push("--bench_algo_params", "0"); }
  for (const [ algo, param ] of Object.entries(saved)) { args.push(`--new.algo_param.${algo}`, JSON.stringify(param)); }
  return loadMine(args, { algoParams, waitForMessageType: benchmark === "wait" ? "bench" : undefined });
}

const requireBenchJob = (miner) => sentJob(miner, "bench");

// Exercise direct mode for every shape and startup mode for algorithms with discovery fixtures.
function metadataTest(name, algo, fields, digits, autoOptions) {
  test(name, async () => {
    const runs = [];
    if (autoOptions) { runs.push(await loadMinerWithStubs({ ...autoOptions, waitForMessageType: "bench" })); }
    runs.push(await loadBench(algo));
    for (const miner of runs) {
      const job = requireBenchJob(miner);
      assertFields(job, { algo, noncebytes: 8, ...fields }, algo);
      if (digits) { assert.equal(job.blob_hex?.length, digits, algo); }
    }
  });
}

const requirePool = (miner, id) => required(id != null && miner.global.opt.pools[id], `pool ${id}`);
const requireDonation = (miner) => requirePool(miner, miner.global.opt.pool_ids.donate);
const requireAlgoParam = (miner, algo) => required(miner.global.opt.algo_params[algo], `${algo} parameters`);
const requirePoolAlgoParams = (pool) => required(pool?.algo_params, "pool parameters");
const requirePoolAlgoParam = (pool, algo) => required(requirePoolAlgoParams(pool)[algo], `pool ${algo} parameters`);

function requireLoginParams(message) {
  assert.ok(message);
  const record = message.params;
  const performance = record?.["algo-perf"];
  assert.ok(record && typeof record === "object" && !Array.isArray(record) &&
    Array.isArray(record.algo) && record.algo.every((algo) => typeof algo === "string") &&
    typeof record.pass === "string" && performance && typeof performance === "object" &&
    !Array.isArray(performance) && Object.values(performance).every((rate) => typeof rate === "number" && Number.isFinite(rate)));
  return record;
}

function requireBenchmarkResult(result) {
  assert.ok("hashrate" in result && typeof result.hashrate === "number" && Number.isFinite(result.hashrate));
  return result;
}

function requireMoDonation(miner) {
  const donation = requireDonation(miner);
  assertFields(donation, {
    url: "mom.moneroocean.stream", port: 20001, is_tls: true, tls_verify: false, use_subscribe: false,
    login: "user", pass: "mom",
  });
  return donation;
}

// Check the entire set of eligible algorithms, then the requested fields on each profile.
function assertDonationAlgos(donation, expected, excluded) {
  const params = requirePoolAlgoParams(donation);
  assert.deepEqual(Object.keys(params).sort(), Object.keys(expected).sort());
  assertRows(Object.entries(expected), ([ algo, fields ]) =>
    assertFields(requirePoolAlgoParam(donation, algo), fields, algo));
  if (excluded) { assert.equal(Object.hasOwn(params, excluded), false, excluded); }
}

const gpu1 = "gpu1*[intensity=1]", gpu2 = "gpu2*[intensity=1]";
const pearlProfile = "gpu1*[m=131072;n=524288;k=8192;rank=128]";
const etchashPair = "gpu1*[intensity=64],gpu2*[intensity=128]";
const measured = (dev, perf) => ({ dev, perf });

const cnGpuJob = (job_id, byte = "00") => ({ algo: "cn/gpu", blob_hex: byte.repeat(43), difficulty: 1, job_id });

const hashrateReport = (thread_id = 0, hashrate = "100") => ({ type: "hashrate", thread_id, value: { hashrate }});

describe("Worker failures and benchmark recovery", () => {
  for (const [ name, options ] of [
    [ "normal mining", {}],
    [ "test mode", { argv: [ "node", "mom.js", "test", "rx/0", "expected", "--job.dev", "cpu" ], waitForMessageType: "test" }],
  ]) {
    test("fatal worker errors shut down " + name, async () => {
      const miner = await loadMinerWithStubs(options);
      miner.messageHandler(workerError("worker exited", { fatal: true }));
      assert.equal(miner.process.exitCode, 1);
      await flushImmediate(2);
      assert.deepEqual(miner.exitCodes, []);
    });
  }

  minerTest("ordinary native worker errors remain recoverable", (miner) => {
    miner.messageHandler(workerError("transient"));
    assert.equal(miner.process.exitCode, null);
    assert.equal(miner.loggedErrors.at(-1), 'Compute core error: "transient"');
  });

  minerTest("duplicate worker jobs remain ignored even when marked fatal", (miner) => {
    const errorCount = miner.loggedErrors.length;
    miner.messageHandler(workerError("Ignore duplicate job", { fatal: true }));
    assert.equal(miner.process.exitCode, null);
    assert.equal(miner.loggedErrors.length, errorCount);
  });

  function startLiveJob(miner, poolJob = cnGpuJob("live")) {
    requirePool(miner, miner.global.opt.pool_ids.active).last_job = poolJob;
    return miner.getSetJob()(poolJob);
  }
  async function fireRestart(miner, delay) {
    const timer = miner.timers.find((candidate) => candidate.delay === delay && !candidate.cleared);
    required(timer, `pending ${delay} ms restart`).callback();
    await flushImmediate(5);
  }
  const restartScheduled = (miner) => miner.timers.some(({ delay }) => delay === 5000);
  const deviceFailure = workerError("Compute function exception: level_zero backend failed with error: 39",
    { device_failed: true });

  minerTest("a live job that the core refuses fails the pool that sent it", (miner) => {
    const refusal = (job_token) => workerError("Message processing exception: Bad input length", { job_rejected: true, job_token });
    miner.messageHandler(refusal("1"));
    assert.deepEqual(miner.poolJobFailures, []);
    const job = startLiveJob(miner);
    miner.messageHandler(refusal(job.job_token));
    assert.deepEqual(miner.poolJobFailures, [{ job_token: job.job_token,
      message: 'Compute core error: "Message processing exception: Bad input length"' }]);
    assert.equal(restartScheduled(miner), false);
  });

  minerTest("a device failure restarts the workers and resends the live job", async (miner) => {
    miner.messageHandler(deviceFailure);
    assert.equal(restartScheduled(miner), false);
    const job = startLiveJob(miner);
    const recreated = miner.recreatedThreadCount(), closes = miner.workerCloseDeadlines.length;

    miner.messageHandler(deviceFailure);
    assert.match(miner.loggedErrors.at(-1) || "",
      /^Compute core error: ".*error: 39"; restarting compute workers in 5 s \(attempt 1 of 3\)$/);
    miner.messageHandler(deviceFailure);
    assert.equal(miner.timers.filter(({ delay }) => delay === 5000).length, 1);
    assert.equal(miner.recreatedThreadCount(), recreated);

    await fireRestart(miner, 5000);
    assert.deepEqual(miner.workerCloseDeadlines.slice(closes), [ 3000 ]);
    assert.equal(miner.recreatedThreadCount(), recreated + 1);
    const resent = miner.sentMessages.at(-1);
    assert.equal(resent?.type, "job");
    assert.equal(requireJobMessage(resent)["job_id"], job.job_id);
    assert.notEqual(requireJobMessage(resent)["job_token"], job.job_token);
    assert.equal(miner.process.exitCode, null);
    assert.deepEqual(miner.exitCodes, []);
  });

  minerTest("a restarted job resumes past every nonce its workers reported", async (miner) => {
    const job = startLiveJob(miner, { ...cnGpuJob("live"), nonce: "00000010" });
    reportProgress(miner, job, "00000047", 0);
    miner.messageHandler(deviceFailure);
    reportProgress(miner, job, "00000052", 1);
    reportProgress(miner, job, "00000047", 0);
    await fireRestart(miner, 5000);
    const resent = requireJobMessage(miner.sentMessages.at(-1));
    assert.equal(resent.nonce, "00000052");
    assert.ok(BigInt("0x" + resent.nonce) > BigInt("0x" + job.nonce));
  });

  minerTest("a restart after the pool lost its job still starts fresh workers", async (miner, opt) => {
    startLiveJob(miner);
    const recreated = miner.recreatedThreadCount();
    miner.messageHandler(deviceFailure);
    requirePool(miner, opt.pool_ids.active).last_job = null;
    const sent = miner.sentMessages.length;
    await fireRestart(miner, 5000);
    assert.equal(miner.recreatedThreadCount(), recreated + 1);
    assert.equal(miner.sentMessages.length, sent);
    startLiveJob(miner, cnGpuJob("reconnected"));
    assert.equal(miner.recreatedThreadCount(), recreated + 1);
    assert.equal(requireJobMessage(miner.sentMessages.at(-1))["job_id"], "reconnected");
    assert.deepEqual(miner.exitCodes, []);
  });

  testRows("a restarted PearlHash job never restarts at its first seed", [ true, false ], async (split) => {
    const miner = await loadPearlMiner(split ? [ "mo-native", "pearl-seed-split" ] : [], "cpu");
    const job = startLiveJob(miner, {
      algo: "pearlhash", blob_hex: "00".repeat(76), difficulty: 1, job_id: "pearl", nonce_stride: 256, nonce_slot: 7,
    });
    const progress = Number.parseInt(String(job.nonce), 16) + (split ? 3 * 256 : 2);
    reportProgress(miner, job, progress.toString(16).padStart(split ? 16 : 0, "0"));
    miner.messageHandler(deviceFailure);
    await fireRestart(miner, 5000);
    const { nonce } = requireJobMessage(miner.sentMessages.at(-1));
    if (split) {
      assert.equal(Number.parseInt(String(nonce), 16), progress);
    } else {
      assert.match(String(nonce), /^[0-9a-f]{8}$/);
      assert.notEqual(nonce, job.nonce);
    }
  });

  minerTest("repeated device failures back off and then exit non-zero", async (miner) => {
    startLiveJob(miner);
    for (const [ index, delay ] of [ 5000, 30000, 120000 ].entries()) {
      miner.messageHandler(deviceFailure);
      assert.match(miner.loggedErrors.at(-1) || "",
        new RegExp(`restarting compute workers in ${delay / 1000} s \\(attempt ${index + 1} of 3\\)$`));
      miner.messageHandler(hashrateReport(0, "0"));
      await fireRestart(miner, delay);
      assert.equal(miner.process.exitCode, null);
    }
    miner.messageHandler(deviceFailure);
    assert.match(miner.loggedErrors.at(-1) || "", /workers failed 4 times without a hash, exiting for a service restart$/);
    assert.equal(miner.process.exitCode, 1);
  });

  // Advance only the watchdog. A scheduled restart stays pending until the test explicitly fires it.
  function watchdogClock(t) {
    const clock = { now: 1_000_000 };
    t.mock.method(performance, "now", () => clock.now);
    const fired = new Set();
    const check = (miner) => {
      const timer = miner.timers.find((c) => c.delay === 20_000 && !fired.has(c) && !c.cleared);
      assert.ok(timer, "no pending worker watchdog");
      fired.add(timer);
      timer.callback();
    };
    const advance = (miner, ms) => {
      for (let elapsed = 0; elapsed < ms; elapsed += 20_000) { clock.now += 20_000; check(miner); }
    };
    const startWithReport = async () => {
      const miner = await loadMinerWithStubs();
      startLiveJob(miner);
      advance(miner, 60_000);
      miner.messageHandler(hashrateReport());
      return miner;
    };
    const expectTimeout = (miner, grace, pattern = /^Compute worker 0 sent nothing for 3[0-9]{2} s; restarting/,
      overrun = 40_000) => {
      advance(miner, grace);
      assert.equal(restartScheduled(miner), false);
      advance(miner, overrun);
      assert.match(miner.loggedErrors.at(-1) || "", pattern);
    };
    const expectFirstReportTimeout = (miner) =>
      expectTimeout(miner, 10 * 60_000, /^Compute worker 0 sent nothing for 6[0-9]{2} s; restarting/, 60_000);
    return { clock, check, advance, startWithReport, expectTimeout, expectFirstReportTimeout };
  }

  test("a worker silent on a live job restarts once; a reporting worker never does", async (t) => {
    const { clock, check, advance, startWithReport, expectTimeout } = watchdogClock(t);
    const silent = await startWithReport();
    expectTimeout(silent, 5 * 60_000,
      /^Compute worker 0 sent nothing for 3[0-9]{2} s; restarting compute workers in 5 s \(attempt 1 of 3\)$/);
    assert.equal(silent.timers.filter(({ delay }) => delay === 5000).length, 1);
    advance(silent, 60_000);
    assert.equal(silent.timers.filter(({ delay }) => delay === 5000).length, 1);

    const busy = await loadMinerWithStubs();
    const job = startLiveJob(busy);
    advance(busy, 60_000);
    reportProgress(busy, job, "00000001", 0);
    clock.now += 1_000;
    busy.messageHandler(hashrateReport());
    clock.now += 60_500;
    check(busy);
    expectTimeout(busy, 220_000);

    const slow = await loadMinerWithStubs();
    startLiveJob(slow);
    for (let minute = 0; minute < 30; ++minute) {
      advance(slow, 60_000);
      slow.messageHandler(hashrateReport(0, "1"));
    }
    assert.equal(restartScheduled(slow), false);
    assert.equal(slow.process.exitCode, null);
  });

  test("fresh workers get their first-report time and paused workers are never restarted", async (t) => {
    const { advance, startWithReport, expectTimeout, expectFirstReportTimeout } = watchdogClock(t);
    const switched = await startWithReport();
    advance(switched, 4 * 60_000);
    const recreated = switched.recreatedThreadCount();
    startLiveJob(switched, { algo: "rx/wow", blob_hex: "00".repeat(43), difficulty: 1, job_id: "switched" });
    assert.equal(switched.recreatedThreadCount(), recreated + 1);
    expectFirstReportTimeout(switched);

    const paused = await startWithReport();
    requirePool(paused, paused.global.opt.pool_ids.active).last_job = null;
    const closes = paused.workerCloseDeadlines.length;
    advance(paused, 30 * 60_000);
    assert.equal(restartScheduled(paused), false);
    startLiveJob(paused, cnGpuJob("reconnected"));
    assert.equal(paused.sentMessages.at(-1)?.type, "job");
    assert.equal(paused.workerCloseDeadlines.length, closes);
    expectTimeout(paused, 5 * 60_000);
  });

  test("a worker idle on a PearlHash V4 job without an FP8 route is not silent", async (t) => {
    const { advance, expectFirstReportTimeout } = watchdogClock(t);
    const miner = await loadMinerWithStubs();
    const header = "00".repeat(76);
    startLiveJob(miner, { algo: "pearlhash", blob: header + "00".repeat(108), job_id: "v4", pearlhash_cert_version: 4,
      pearlhash_base_target: "1" });
    miner.messageHandler(workerError("Compute function exception: PearlHash V4 unsupported: no bit-exact FP8 route",
      { device_failed: true }));
    advance(miner, 30 * 60_000);
    assert.equal(restartScheduled(miner), false);
    startLiveJob(miner, { algo: "pearlhash", blob: header, job_id: "v3", pearlhash_base_target: "1" });
    expectFirstReportTimeout(miner);
  });

  test("a PearlHash V4 hashrate line names the V4 shape, not the V3 device tuning", async () => {
    const miner = await loadMine([ "x~pearlhash", "--bench_algo_params", "0" ], {
      algoParams: { pearlhash: pearlProfile },
    });
    startLiveJob(miner, { algo: "pearlhash", blob: "00".repeat(184), job_id: "v4", pearlhash_cert_version: 4, pearlhash_base_target: "1" });
    miner.messageHandler(hashrateReport(0, "1000"));
    assert.ok(miner.loggedMessages.some((line) =>
      line.startsWith("Algo pearlhash (gpu1*[m=4096;n=589824;k=6144;rank=32]:")), miner.loggedMessages.join("\n"));
  });

  test("the last report of a startup benchmark does not count for the live job on the same workers", async (t) => {
    const { clock, advance, expectFirstReportTimeout } = watchdogClock(t);
    const miner = await loadMinerWithStubs({ algoParams: { kawpow: "gpu1" }, waitForMessageType: "bench" });
    assert.equal(miner.sentMessages.at(-1)?.type, "bench");
    advance(miner, 40_000);
    const recreated = miner.recreatedThreadCount();
    miner.messageHandler(hashrateReport());
    await flushImmediate(10);
    clock.now += 2_000;
    startLiveJob(miner, { algo: "kawpow", blob: "00".repeat(32), difficulty: 1, job_id: "live", height: 4_000_000 });
    assert.equal(miner.sentMessages.at(-1)?.type, "job");
    assert.equal(miner.recreatedThreadCount(), recreated);
    expectFirstReportTimeout(miner);
  });

  async function directBenchmark({ check }, algo, env = {}) {
    const miner = await loadBench(algo, [ "--job.dev", "gpu1^2" ], {
      algoParams: { kawpow: "gpu1*[intensity=1024]", verthash: "gpu1*[intensity=16]", pearlhash: "gpu1*[m=4096]" },
      env, stdin: new PassThrough(),
    });
    assert.equal(miner.sentMessages.at(-1)?.type, "bench");
    check(miner);
    return miner;
  }
  const benchmarkStopped = (miner) => miner.process.exitCode === 1;

  fixtureTest("a direct benchmark on a device that stops answering ends with an error naming it", watchdogClock, async (watchdog) => {
    const { clock, check, advance } = watchdog;
    const miner = await directBenchmark(watchdog, "kawpow", { MOM_BENCHMARK_CONTROL_STDIN: "1" });
    for (let report = 1; report <= 12; ++report) {
      clock.now += 10_000;
      miner.messageHandler(hashrateReport(0));
      if (report <= 6) { miner.messageHandler(hashrateReport(1)); }
      if (report % 2 === 0) { check(miner); }
    }
    assert.equal(benchmarkStopped(miner), false);
    clock.now += 10_000;
    miner.messageHandler(hashrateReport());
    check(miner);
    assert.equal(benchmarkStopped(miner), true);
    assert.match(miner.loggedErrors.at(-1) || "", /^Compute worker 1 \(gpu1\*\[intensity=1024\]\) sent no hashrate for 70 s, over 5 times its longest report interval of 10 s: its device stopped answering, ending the benchmark$/);
    assert.deepEqual(miner.workerCloseDeadlines, [ 3000 ]);
    assert.ok(miner.timers.some(({ delay }) => delay === 5000));

    for (const [ algo, minutes ] of [[ "kawpow", 10 ], [ "verthash", 40 ]]) {
      const silent = await directBenchmark(watchdog, algo);
      advance(silent, minutes * 60_000);
      assert.equal(benchmarkStopped(silent), false, algo);
      advance(silent, 40_000);
      assert.equal(benchmarkStopped(silent), true, algo);
      assert.match(silent.loggedErrors.at(-1) || "",
        /^Compute worker 0 \(gpu1\*\[.*\]\) sent no hashrate for [0-9]+ s, and none since the benchmark started: /);
    }

    const closed = await directBenchmark(watchdog, "kawpow", { MOM_BENCHMARK_CONTROL_STDIN: "1" });
    advance(closed, 20_000);
    closed.messageHandler(hashrateReport());
    closed.process.emit("SIGTERM");
    advance(closed, 30 * 60_000);
    assertShutdown(closed, 0, [ null ]);
    assert.deepEqual(closed.loggedErrors, []);
  });

  fixtureTest("a direct benchmark with long batches that keeps reporting is never stopped", watchdogClock, async (watchdog) => {
    const { advance } = watchdog;
    const slow = await directBenchmark(watchdog, "pearlhash");
    advance(slow, 5 * 60_000);
    for (let report = 0; report < 20; ++report) {
      for (const thread of [ 0, 1 ]) { slow.messageHandler(hashrateReport(thread)); }
      advance(slow, 3 * 60_000);
    }
    assert.equal(benchmarkStopped(slow), false);
    assert.deepEqual(slow.loggedErrors, []);
    advance(slow, 11 * 60_000);
    assert.equal(benchmarkStopped(slow), false);
    advance(slow, 80_000);
    assert.match(slow.loggedErrors.at(-1) || "", /^Compute worker 0 \(gpu1\*\[m=4096\]\) sent no hashrate for 920 s, over 5 times its longest report interval of 180 s: /);
  });

  minerTest("a successful hash resets the device failure count", async (miner) => {
    startLiveJob(miner);
    for (let round = 0; round < 5; ++round) {
      miner.messageHandler(deviceFailure);
      assert.match(miner.loggedErrors.at(-1) || "", /restarting compute workers in 5 s \(attempt 1 of 3\)$/);
      await fireRestart(miner, 5000);
      miner.messageHandler(hashrateReport());
    }
    assert.equal(miner.process.exitCode, null);
  });

  test("fatal first-run benchmark records zero and starts the next algorithm", async () => {
    const miner = await loadMinerWithStubs({ algoParams: { etchash: "gpu1", kawpow: "gpu1" }, waitForMessageType: "bench" });
    assert.equal(requireJobMessage(miner.sentMessages[0]).algo, "etchash");
    miner.messageHandler(workerError("worker exited", { fatal: true }));
    assert.equal(requireAlgoParam(miner, "etchash").perf, 0);
    assert.equal(requireJobMessage(miner.sentMessages[1]).algo, "kawpow");
    assert.equal(miner.process.exitCode, null);
  });

  test("a device failure ends a direct benchmark", async () => {
    const miner = await loadBench("meowpow", [ "--job.height", "825000" ]);
    assert.equal(requireBenchJob(miner).height, 825000);
    miner.messageHandler(workerError("dispatch failed", { device_failed: true }));
    assert.equal(miner.process.exitCode, 1);
  });

  test("a refused job ends a direct benchmark", async () => {
    const miner = await loadBench("etchash");
    miner.messageHandler(workerError("Compute function exception: Job refused: etchash epoch past the size tables"));
    assert.equal(miner.process.exitCode, 1);
  });
});

function benchmarkHarness(graceful = true, missingGpu = false, runNodeResult = {}) {
  const children = [], envs = [], timers = [];
  const execution = makeMinerExecution({
    compilerPolicy: { parseReportedAlgoParam: () => ({}) },
    getAutoAlgoParams: async () => ({}),
    runNode: async () => ({ code: null, signal: null, error: null, stdout: "", stderr: "", ...runNodeResult }),
    formatFailure: (title, _args, result) => `${title}: ${result.error?.message || result.signal || `exit ${result.code}`}`,
    emitGitHubError: noOp,
    isMissingGpuOutput: () => missingGpu,
    spawnMiner: (_args, env) => {
      const child = Object.assign(new EventEmitter(), {
        stdin: new PassThrough(), stdout: new PassThrough(), stderr: new PassThrough(),
      });
      if (graceful) { child.stdin.on("data", () => setImmediate(() => child.emit("close", 0, null))); }
      children.push(child); envs.push(env);
      return child;
    },
    appendOutput: (result, stream, chunk) => { result[stream] = (result[stream] + chunk.toString()).slice(-1024 * 1024); },
    createRunResult: () => ({ code: null, signal: null, error: null, stdout: "", stderr: "" }),
    killProcessTree: (child, signal) => { if (!signal) { setImmediate(() => child.emit("close", null, "SIGKILL")); } return true; },
    medianHashrate: (samples) => [ ...samples ].sort((a, b) => a - b)[Math.floor(samples.length / 2)],
    hashrateUnitMultipliers: { "H/s": 1 },
    escapeRegExp: (value) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"),
    parseFormattedHashrate: (value, unit) => unit === "H/s" ? Number(value) : Number.NaN,
    setTimeout: (callback, delay) => { const timer = { callback, delay, cleared: false, unref: noOp }; timers.push(timer); return timer; },
    clearTimeout: (timer) => { timer.cleared = true; },
  });
  return { children, envs, execution, timers };
}

describe("Native PearlHash verification evidence", () => {
  function runReportedTest(definition, stdout, stderr = "") {
    return benchmarkHarness(true, false, { code: 0, stdout, stderr }).execution.runMinerTest(definition);
  }

  test("native Pearl GPU tests require checksum and exact-winner jackpot evidence", async () => {
    const definition = { name: "pearl", gpu: true, expected: "ok", job: { algo: "pearlhash", dev: "gpu1" }};
    for (const backend of [ undefined, "auto", "native", "sycl-native" ]) {
      const selected = backend === undefined ? definition : { ...definition, job: { ...definition.job, backend }};
      for (const marker of [ "", "PEARLHASH_TEST search_checksum_match=false", "PEARLHASH_TEST search_checksum_match=true",
        "PEARLHASH_TEST jackpot_match=true", "PEARLHASH_TEST search_checksum_match=true\nPEARLHASH_TEST jackpot_match=false" ]) {
        await assert.rejects(runReportedTest(selected, `PASSED\n${marker}`), /did not report a clean pass/);
      }
      await runReportedTest(selected, "PASSED\nPEARLHASH_TEST search_checksum_match=true\nPEARLHASH_TEST jackpot_match=true");
    }
  });

  testRows("checksum marker remains optional for CPU, portable Pearl, and non-Pearl tests", [
    { name: "cpu pearl", gpu: false, expected: "ok", job: { algo: "pearlhash", dev: "cpu" }},
    { name: "sycl pearl", gpu: true, expected: "ok", job: { algo: "pearlhash", dev: "gpu1", backend: "sycl" }},
    { name: "opencl pearl", gpu: true, expected: "ok", job: { algo: "pearlhash", dev: "gpu1", backend: "sycl-opencl" }},
    { name: "other", gpu: true, expected: "ok", job: { algo: "nexapow", dev: "gpu1", backend: "native" }},
  ], async (definition) => { await runReportedTest(definition, "PASSED"); });

  test("automatic Pearl reference fallback passes only with explicit reference and host-seed evidence", async () => {
    const definition = { name: "pearl fallback", gpu: true, expected: "ok", job: { algo: "pearlhash", dev: "gpu1", backend: "auto" }};
    const seeds = "PEARLHASH_TEST search=sycl cert_version=3 host_seeds_match=true";
    const reference = "PEARLHASH_TEST reference_search=true";
    for (const markers of [ "", seeds, reference, `${seeds}\n${reference.replace("true", "false")}`,
      `${seeds.replace("true", "false")}\n${reference}` ]) {
      await assert.rejects(runReportedTest(definition, `PASSED\n${markers}`), /did not report a clean pass/);
    }
    await runReportedTest(definition, `PASSED\n${seeds}`, reference);
  });
});

async function benchChild(harness, index = 0) {
  while (!harness.children[index]) { await flushImmediate(1); }
  return required(harness.children[index], `benchmark child ${index}`);
}

describe("Hashrate backend labels", () => {
  for (const [ dev, backend, label ] of [
    [ "cpu", "auto", "cpu" ], [ "cpu*8", "auto", "cpu*8" ], [ "cpu*8", "sycl", "cpu*8" ],
    [ "cpu*8^2", "auto", "cpu*8^2" ], [ "cpu*8,cpu*4", "auto", "cpu*8,cpu*4" ],
    [ "cpu1", "sycl-opencl", "cpu1:sycl-opencl" ], [ "cpu1", "auto", "cpu1:auto[sycl-opencl]" ],
    [ "cpu*2,cpu1", "sycl-opencl", "cpu*2,cpu1:sycl-opencl" ],
    [ "gpu1*[intensity=8]", "auto", "gpu1*[intensity=8]:auto[sycl-opencl]" ],
    [ "gpu1*[intensity=8]", "sycl", "gpu1*[intensity=8]:sycl" ],
  ]) {
    test(`${dev} with ${backend} reports ${label}`, async () => {
      const algo = dev.startsWith("gpu") || dev.includes("cpu1") ? "cn/gpu" : "rx/0";
      const miner = await loadBench(algo, [ "--job.dev", dev, "--job.backend", backend ], {
        env: { MOM_GPU_BACKEND: "intel" },
      });
      assert.equal(requireBenchJob(miner).dev, dev);
      const threads = helper.get_dev_threads(dev);
      for (let thread_id = 0; thread_id < threads; ++thread_id) {
        miner.messageHandler(hashrateReport(thread_id, "1000"));
      }
      assert.equal(miner.loggedErrors.length, 0);
      assert.ok(miner.loggedMessages.some((line) => line.startsWith(`Algo ${algo} (${label}) hashrate: ${threads.toFixed(2)} KH/s`)));
    });
  }
});

describe("Job identity, nonce progress, and hashrate samples", () => {
  test("mine can skip algo benchmark before connecting", async () => {
    const miner = await loadMine([ "x~kawpow", "--bench_algo_params", "0" ], { algoParams: { kawpow: gpu1 }});
    assert.equal(typeof miner.getSetJob(), "function");
    assert.deepEqual(miner.sentMessages, []);
  });

  minerTest("same-algorithm pool changes do not reuse another pool's nonce state", (miner, opt) => {
    const setJob = miner.getSetJob(), firstPool = opt.pool_ids.active;
    setJob({ ...cnGpuJob("first"), nonce: "12345678", nicehash_mask: "ffffffff" });
    const secondPool = opt.pools.push(mockPoolConfig()) - 1;
    opt.pool_ids.active = secondPool;
    setJob(cnGpuJob("second", "11"));
    const job = requireJobMessage(miner.sentMessages.at(-1));
    assert.notEqual(firstPool, secondPool);
    assert.deepEqual([ job.pool_id, job.nonce, job.nicehash_mask ], [ secondPool, "0", "00000000" ]);
  });

  minerTest("nonce state snapshots preserve same-algorithm progress and explicit overrides", (miner, opt) => {
    opt.job.dev = "cpu";
    const setJob = miner.getSetJob();
    const work = cnGpuJob("same");
    const first = setJob({ ...work, nonce: "17", nicehash_mask: "12345678" });
    const continued = setJob(work);
    assertFields(continued, { nonce: first.nonce, nicehash_mask: first.nicehash_mask });
    assert.notEqual(continued.job_token, first.job_token);
    assertFields(setJob({ ...work, nonce: 0 }), { nonce: 0, nicehash_mask: first.nicehash_mask });
    const override = { nonce: "23", nicehash_mask: "00000000" };
    assertFields(setJob({ ...work, ...override }), override);
    const switched = setJob({ ...work, algo: "kawpow", blob_hex: "00".repeat(40), noncebytes: 8 });
    assertFields(switched, { nonce: "0", nicehash_mask: "00".repeat(8) });
    assertFields(setJob(work), { nonce: "0", nicehash_mask: "00000000" });
  });

  test("NiceHash defaults protect trailing generic four-byte nonce slots", async () => {
    const trailing = { ...cnGpuJob("cn/gpu"), noncebytes: 4, nonceoffset: 39 };
    for (const [ extra, expected ] of [
      [{}, "000000ff" ], [{ noncebytes: 8, nonceoffset: 35 }, "ff00000000000000" ],
      [{ algo: "c29" }, "ff000000" ],
      [{ algo: "verthash", blob_hex: "00".repeat(80), nonceoffset: 76 }, "ff000000" ],
      [{ xn: "ab" }, "ff000000" ], [{ nicehash_mask: "12345678" }, "12345678" ],
    ]) {
      const miner = await loadMinerWithStubs();
      miner.global.opt.pools[0].is_nicehash = true;
      miner.global.opt.job.dev = "cpu";
      const job = { ...trailing, ...extra, job_id: extra.algo || trailing.algo };
      assert.equal(miner.getSetJob()(job).nicehash_mask, expected, JSON.stringify(extra));
    }
  });

  testRows("prefixed pool jobs retain valid saved progress across a pause without reusing replaced jobs", [ 4, 8 ], async (noncebytes) => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob(), poolConfig = miner.global.opt.pools[0];
    const fields = { algo: "cn/gpu", blob_hex: "00".repeat(noncebytes), noncebytes, nonceoffset: 0, xn: "a1", difficulty: 1, job_id: "same" };
    const previous = { ...fields };
    const initial = setJob(previous);
    poolConfig.last_job = previous;
    miner.global.opt.pool_ids.active = 1;
    const saved = "a1" + "00".repeat(noncebytes - 2) + "17";
    const progress = (nonce, job_token = initial.job_token) =>
      reportProgress(miner, { pool_id: 0, job_id: "same", job_token }, nonce);
    progress(saved);
    for (const nonce of [ "a2" + "ff".repeat(noncebytes - 1), "1" + "00".repeat(noncebytes), "xyz" ]) {
      progress(nonce); assert.equal(poolConfig.last_job.nonce, saved);
    }
    miner.global.opt.pool_ids.active = 0;
    const resumed = setJob(previous);
    assertFields(resumed, { nonce: saved, nicehash_mask: initial.nicehash_mask });
    assert.notEqual(resumed.job_token, initial.job_token);

    const next = { ...fields, blob_hex: "11".repeat(noncebytes) };
    const replacement = setJob(next);
    poolConfig.last_job = next;
    assert.equal(replacement.nonce, initial.nonce);
    miner.global.opt.pool_ids.active = 1;
    progress(saved, resumed.job_token);
    assert.equal(poolConfig.last_job.nonce, undefined);
    progress(saved, replacement.job_token);
    assert.equal(poolConfig.last_job.nonce, saved);
  });

  const prefixJob = (job_id, xn) => ({
    algo: "c29", job_id, xn, blob_hex: "00".repeat(40), noncebytes: 8, nonceoffset: 0, difficulty: 1,
  });

  test("C29 prefix jobs reseed free nonce bytes after an algorithm switch", async (t) => {
    const suffixes = [ "801122334455", "fedcba987654" ];
    const random = t.mock.method(crypto, "randomBytes", (length) => {
      const suffix = suffixes.shift();
      assert.ok(suffix && suffix.length === length * 2);
      return Buffer.from(suffix, "hex");
    });
    const miner = await loadMinerWithStubs(), setJob = miner.getSetJob();
    const first = setJob(prefixJob("c29-first", "a1b2"));
    const switched = setJob({ ...prefixJob("kawpow", "a1b2"), algo: "kawpow", nonceoffset: 32 });
    const second = setJob(prefixJob("c29-second", "a1b2"));
    assert.equal(random.mock.callCount(), 2);
    assert.notEqual(first.job_id, switched.job_id);
    assert.notEqual(switched.job_id, second.job_id);
    const shared = { blob_hex: "00".repeat(40), nicehash_mask: "ffff000000000000" };
    assertFields(first, { ...shared, nonce: "a1b2001122334455", nonceoffset: 0 });
    assertFields(switched, { ...shared, nonce: "a1b2000000000000", nonceoffset: 32 });
    assertFields(second, { ...shared, nonce: "a1b27edcba987654", nonceoffset: 0 });
  });

  testCases([
    [ "C29 prefix jobs preserve explicit nonce progress without randomizing",
      { ...prefixJob("saved", "a1b2"), nonce: "a1b2ffeeddccbbaa" }, "a1b2ffeeddccbbaa", "ffff000000000000" ],
    [ "C29 all-prefix nonce jobs do not request a random suffix",
      prefixJob("all-prefix", "a1b2c3d4e5f60708"), "a1b2c3d4e5f60708", "ffffffffffffffff" ],
  ], async (t, input, nonce, nicehash_mask) => {
    const random = t.mock.method(crypto, "randomBytes", () => Buffer.alloc(6, 0xff));
    const miner = await loadMinerWithStubs();
    assertFields(miner.getSetJob()({ ...input }), { nonce, nicehash_mask });
    assert.equal(random.mock.callCount(), 0);
  });

  minerTest("saved progress never moves backwards from a numeric nonce", (miner, opt) => {
    const job = { ...cnGpuJob("numeric"), nonce: 0x20, xn: "00" };
    const nativeJob = miner.getSetJob()(job);
    const poolConfig = opt.pools[0];
    poolConfig.last_job = job;
    opt.pool_ids.active = 1;
    for (const nonce of [ "10", "20", "100000000" ]) {
      reportProgress(miner, { pool_id: 0, job_id: "numeric", job_token: nativeJob.job_token }, nonce);
      assert.equal(poolConfig.last_job.nonce, 0x20);
    }
  });

  for (const [ change, firstId, nextId, rate ] of [
    [ "worker shape", "wide", "narrow", /hashrate: 1\.00 H\/s/ ],
    [ "live job token", "same", "same", /hashrate: 21\.00 H\/s/ ],
  ]) {
    test(`hashrate aggregation drops partial samples when the ${change} changes`, async () => {
      const miner = await loadSelection({}, { "cn/gpu": "cpu,cpu" });
      const setJob = miner.getSetJob(), first = setJob(cnGpuJob(firstId));
      miner.messageHandler(hashrateReport());
      const logCount = miner.loggedMessages.length;
      if (firstId !== nextId) { requireAlgoParam(miner, "cn/gpu").dev = "cpu"; }
      const second = setJob(cnGpuJob(nextId, "11"));
      if (firstId === nextId) {
        assert.notEqual(first.job_token, second.job_token);
        miner.messageHandler(hashrateReport(1, "20"));
        assert.equal(miner.loggedMessages.length, logCount);
      }
      miner.messageHandler(hashrateReport(0, "1"));
      assert.match(miner.loggedMessages.at(-1) || "", rate);
    });
  }

  minerTest("pool job identifiers retain their wire type", (miner) => {
    miner.getSetJob()(cnGpuJob(17));
    assert.equal(requireJobMessage(miner.sentMessages.at(-1)).job_id, 17);
  });

  minerTest("live jobs carry fresh tokens even when their wire IDs repeat", (miner) => {
    const jobs = [ cnGpuJob("same"), cnGpuJob("same", "11") ];
    const dispatched = jobs.map((job) => {
      miner.getSetJob()(job);
      return requireJobMessage(miner.sentMessages.at(-1));
    });
    for (const [ i, job ] of jobs.entries()) {
      assert.match(job.job_token || "", /^\d+$/);
      assert.equal(dispatched[i].job_token, job.job_token);
    }
    assert.notEqual(jobs[0].job_token, jobs[1].job_token);
  });

  minerTest("worker result pool writes use numeric pool IDs", (miner, opt) => {
    const result = { pool_id: "0", worker_id: "worker", job_id: "job", job_token: "token", nonce: "00000001", hash: "00".repeat(32) };
    opt.pools[0].last_job = { job_id: "job", job_token: "token" };
    miner.messageHandler({ thread_id: 0, type: "result", value: result });
    assert.equal(result.pool_id, "0");
    assert.equal(miner.poolWrites.length, 1);
    assert.equal(miner.poolWrites[0]?.pool_id, 0);
  });

  minerTest("legacy compact-target jobs reject positive fractional difficulty", (miner) => {
    assert.throws(() => miner.getSetJob()({ algo: "cn/gpu", blob: "00".repeat(43), difficulty: 1.5, job_id: "fractional" }),
      /Invalid cn\/gpu job difficulty/);
  });
});

function assertDeviceJob(miner, algo, dev, job_id = algo) {
  const job = miner.getSetJob()({ algo, blob: "00".repeat(43), difficulty: 1, job_id });
  assert.equal(job.dev, dev, algo);
  assert.equal(Object.hasOwn(job, "dev_request"), false);
}

function assertSelectionFailed(miner, error) {
  assert.equal(miner.process.exitCode, 1);
  assertFields(miner, { sentMessages: [], poolConnects: []});
  assert.ok(miner.loggedErrors.some((message) => message.includes(error)), miner.loggedErrors.join("\n"));
}

function finishSingleBenchmark(miner, expected) {
  assertFields(requireJobMessage(miner.sentMessages[0]), expected);
  completeOneBenchmark(miner);
  assert.equal(benchCount(miner), 1);
}

describe("Fixed-algorithm and device selection", () => {
  for (const [ name, options, expectedDev ] of [
    [ "omitted CPU device", [], "cpu*8^4" ],
    [ "explicit CPU device", [ "--job.dev", "cpu" ], "cpu" ],
    [ "explicit one-process CPU device", [ "--job.dev", "cpu^1" ], "cpu" ],
    [ "JSON CPU device", [ "--job", '{"dev":"cpu"}' ], "cpu" ],
  ]) {
    test(`fixed-algorithm mining preserves ${name} selection`, async () => {
      const miner = await loadMine([ "--job.algo", "rx/0", "--bench_algo_params", "0", ...options ], { algoParams: { "rx/0": "cpu*8^4" }});
      assert.equal(requireAlgoParam(miner, "rx/0").dev, expectedDev);
      assert.equal(requirePoolAlgoParam(requireDonation(miner), "rx/0").dev, expectedDev);
      assertDeviceJob(miner, "rx/0", expectedDev, "cpu-selection");
    });
  }

  test("config CPU selection distinguishes omission and honors later CLI overrides", async (t) => {
    const configFile = path.join(plainTempDir(t, "mom-device-config-"), "config.json");
    t.mock.method(helper, "log", noOp);
    for (const [ job, options, expectedDev ] of [
      [{ algo: "rx/0" }, [], "cpu*8^4" ],
      [{ algo: "rx/0", dev: "cpu" }, [], "cpu" ],
      [{ algo: "rx/0", dev: "cpu" }, [ "--job.dev", "cpu^2" ], "cpu^2" ],
    ]) {
      fs.writeFileSync(configFile, JSON.stringify({
        pools: [{ url: "pool.example", port: 1, login: "wallet" }],
        pool_ids: { primary: 0, donate: null }, bench_algo_params: 0, job,
      }));
      const argv = [ "node", "mom.js", "mine", configFile, ...options ];
      const miner = await loadMinerWithStubs({ argv, algoParams: { "rx/0": "cpu*8^4" }});
      assert.equal(requireAlgoParam(miner, "rx/0").dev, expectedDev);
    }
  });

  test("fixed-algorithm mining honors explicit GPU selection and fills partial tuning", async () => {
    const miner = await loadSelection({ algo: "kawpow", dev: "gpu1*[workgroup=128]" },
      { kawpow: "gpu1*[intensity=4096;workgroup=256]" });
    assert.equal(requireAlgoParam(miner, "kawpow").dev, "gpu1*[intensity=4096;workgroup=128]");
  });

  test("fixed-algorithm selection narrows the benchmark before it starts", async () => {
    const miner = await loadSelection({ algo: "kawpow", dev: "gpu1" }, { kawpow: gpu1, etchash: gpu2 }, {}, "wait");
    assert.deepEqual(Object.keys(miner.global.opt.algo_params), [ "kawpow" ]);
    finishSingleBenchmark(miner, { algo: "kawpow" });
  });
});

describe("Automatic mining device eligibility and tuning", () => {
  for (const [ dev, expected ] of [
    [ "gpu1", { etchash: "gpu1*[intensity=64]" }],
    [ "cpu", { "rx/0": "cpu*8^4" }],
    [ "cpu^2", { "rx/0": "cpu*8^2" }],
    [ "cpu*4^2", { "rx/0": "cpu*4^2" }],
    [ "gpu1,gpu2", { etchash: etchashPair, "cn/gpu": "gpu2*[intensity=32]" }],
    [ "cpu,gpu1", { "rx/0": "cpu*8^4", etchash: "gpu1*[intensity=64]" }],
  ]) {
    test(`automatic mining selects only discovered devices requested by ${dev}`, async () => {
      const miner = await loadSelection({ dev }, {
        "rx/0": "cpu*8^4", etchash: etchashPair, "cn/gpu": "gpu2*[intensity=32]",
      });
      assert.deepEqual(Object.fromEntries(Object.entries(miner.global.opt.algo_params).map(([ a, p ]) => [ a, p.dev ])), expected);
      assert.equal(miner.global.opt.job.algo, null);
      for (const [ algo, device ] of Object.entries(expected)) { assertDeviceJob(miner, algo, device); }
    });
  }

  test("automatic mining without an explicit device retains unrestricted discovery", async () => {
    const miner = await loadSelection({}, { "rx/0": "cpu*8^4", etchash: etchashPair });
    assert.equal(requireAlgoParam(miner, "rx/0").dev, "cpu*8^4");
    assert.equal(requireAlgoParam(miner, "etchash").dev, etchashPair);
  });

  test("an unsupported automatic device fails before benchmarking or pool connection", async () => {
    const miner = await loadSelection({ dev: "gpu2" }, { "rx/0": "cpu", etchash: "gpu1*[intensity=64]" }, {}, "auto");
    assert.deepEqual(Object.keys(miner.global.opt.algo_params), []);
    assertSelectionFailed(miner, "No supported algorithms for the selected mining devices");
  });

  for (const [ algo, value, field ] of [[ "pearlhash", 256, "m" ], [ "c29", 128, "seed_workgroup" ], [ "etchash", 64, "intensity" ]]) {
    test(`automatic ${algo} selection preserves its primary *B tuning field`, async () => {
      const miner = await loadSelection({ dev: `gpu1*${value}` }, { [algo]: "gpu1" });
      assert.equal(requireAlgoParam(miner, algo).dev, `gpu1*[${field}=${value}]`);
      assert.equal(miner.process.exitCode, null);
    });
  }
});

describe("Automatic mining device geometry, rates, and donation", () => {
  test("automatic discovery excludes stale saved algorithms even with positive rates", async () => {
    const miner = await loadSelection({ dev: "gpu1" }, { etchash: "gpu1*[intensity=64]" },
      { etchash: measured("gpu1", 50), kawpow: measured("gpu1", 100) });
    assert.deepEqual(Object.keys(miner.global.opt.algo_params), [ "etchash" ]);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(requireDonation(miner))), [ "etchash" ]);
  });

  test("automatic device narrowing invalidates cached rates and benchmarks only the selection", async () => {
    const miner = await loadSelection({ dev: "gpu1" }, { "rx/0": "cpu", etchash: etchashPair },
      { etchash: measured(etchashPair, 50) }, "wait");
    assert.equal(requireAlgoParam(miner, "etchash").perf, null);
    const dev = "gpu1*[intensity=64]";
    finishSingleBenchmark(miner, { algo: "etchash", dev });
    assertDonationAlgos(requireDonation(miner), { etchash: measured(dev, 1) });
  });

  test("automatic selection keeps disabled rates disabled while benchmarking enabled algorithms", async () => {
    const miner = await loadSelection({ dev: "gpu1" }, { etchash: etchashPair, kawpow: gpu1 },
      { etchash: measured("gpu1,gpu2", 0) }, "wait");
    assert.equal(requireAlgoParam(miner, "etchash").perf, 0);
    finishSingleBenchmark(miner, { algo: "kawpow" });
    assert.deepEqual(Object.keys(requirePoolAlgoParams(requireDonation(miner))), [ "kawpow" ]);
  });

  test("equivalent automatic device syntax retains measured rates and backend tuning", async () => {
    const expected = { perf: 50, backend: "auto", tuning: { dag_workgroup: 128 }};
    const miner = await loadSelection({ dev: "GPU1^1" }, { etchash: "gpu1*[intensity=64;dag_workgroup=128]" },
      { etchash: { dev: "gpu1*[intensity=64]", ...expected }}, "auto");
    assertFields(requireAlgoParam(miner, "etchash"), expected);
    assert.deepEqual(miner.sentMessages, []);
    assert.equal(requirePoolAlgoParam(requireDonation(miner), "etchash").perf, 50);
  });

  test("explicit automatic tuning overrides discovery and invalidates its measured rate", async () => {
    const miner = await loadSelection({ dev: "gpu1*[dag_workgroup=64]" },
      { etchash: "gpu1*[intensity=64;dag_workgroup=128]" }, { etchash: measured("gpu1", 50) });
    assertFields(requireAlgoParam(miner, "etchash"), { dev: "gpu1*[intensity=64;dag_workgroup=64]", perf: null });
    assert.equal(miner.global.opt.pool_ids.donate, null);
  });

  test("automatic multi-device process budgets cannot widen mining or donation", async () => {
    const dev = "gpu1*[intensity=64]^2,gpu2*[intensity=128]";
    const miner = await loadSelection({ dev: "gpu1^2,gpu2^1" }, { etchash: etchashPair },
      { etchash: measured("gpu1^4,gpu2^3", 50) }, "wait");
    assertFields(requireAlgoParam(miner, "etchash"), { dev, perf: null });
    for (let thread = 0; thread < 3; ++thread) { miner.messageHandler(hashrateReport(thread, "1")); }
    assert.equal(requirePoolAlgoParam(requireDonation(miner), "etchash").dev, dev);
  });

  testCases([
    [ "bare automatic GPU selection retains heuristic worker geometry for mining and donation",
      "gpu1", "etchash", "gpu1*[intensity=64],gpu1*[intensity=128]", {}, "skip" ],
    [ "bare automatic CPU selection retains optimized geometry and its cached measured rate",
      "cpu", "rx/0", "cpu*8^4", { etchash: "gpu1*[intensity=64]" }, "auto" ],
  ], async (_t, dev, algo, profile, other, benchmark) => {
    const cached = measured(profile, 50);
    const miner = await loadSelection({ dev }, { [algo]: profile, ...other }, { [algo]: cached }, benchmark);
    assertFields(requireAlgoParam(miner, algo), cached);
    assert.deepEqual(miner.sentMessages, []);
    assert.equal(requirePoolAlgoParam(requireDonation(miner), algo).dev, profile);
  });

  test("unsupported algorithm-specific automatic tuning fails cleanly before any dispatch", async () => {
    const miner = await loadSelection({ dev: "gpu1*2" }, { c30: gpu1, kawpow: "gpu1*[intensity=64]" });
    assertSelectionFailed(miner, "Selected device tuning is not supported for c30");
  });

  test("switching away from a cached device uses the newly selected GPU discovery geometry", async () => {
    const miner = await loadSelection({ dev: "gpu2" },
      { etchash: "gpu1*[intensity=64],gpu2*[intensity=128;dag_workgroup=64]^3" },
      { etchash: measured("gpu1", 50) });
    assertFields(requireAlgoParam(miner, "etchash"), { dev: "gpu2*[intensity=128;dag_workgroup=64]^3", perf: null });
  });

  test("an explicit one-process automatic GPU limit caps duplicate heuristic workers", async () => {
    const miner = await loadSelection({ dev: "gpu1^1" }, { etchash: "gpu1*[intensity=64],gpu1*[intensity=128]" });
    assert.equal(requireAlgoParam(miner, "etchash").dev, "gpu1*[intensity=64]");
  });

  for (const [ algo, field, first, second ] of [[ "pearlhash", "m", 256, 512 ], [ "c29", "seed_workgroup", 128, 256 ]]) {
    test(`an explicit ${algo} process budget repeats its first discovered tuning profile`, async () => {
      const dev = `gpu1*[${field}=${first}],gpu1*[${field}=${second}]`;
      for (const [ device, expected ] of [
        [ "gpu1^2", { dev: `gpu1*[${field}=${first}]^2`, perf: null }], [ "gpu1", measured(dev, 50) ],
      ]) {
        const miner = await loadSelection({ dev: device }, { [algo]: dev }, { [algo]: measured(dev, 50) });
        assertFields(requireAlgoParam(miner, algo), expected, device);
        assert.equal(miner.process.exitCode, null);
        if (device === "gpu1^2") { assert.deepEqual(miner.poolConnects, [ 0 ]); }
      }
    });
  }

  test("refreshed discovery cannot reuse a stale automatic device eligibility snapshot", () => {
    const opt = opts.create_default_opts();
    opt.job.dev_request = "gpu1";
    const env = environment({ opt });
    env.addAlgoParams({ kawpow: gpu1 });
    assert.equal(env.prepareAlgoParams(), true);
    assert.equal(env.donationAlgoSupported("kawpow", "gpu1"), true);
    env.addAlgoParams({ kawpow: gpu2 });
    assert.equal(env.donationAlgoSupported("kawpow", "gpu1"), false);
    assert.equal(env.prepareAlgoParams(), false);
    assert.deepEqual(Object.keys(opt.algo_params), []);
  });
});

describe("Native donation tuning and protocol configuration", () => {
  test("GPU donation reuses an unbenchmarked primary algo without widening its device", async () => {
    const miner = await loadSelection({ algo: "kawpow", dev: "gpu1" },
      { kawpow: gpu1, etchash: gpu1, "rx/0": "cpu" },
      { kawpow: { dev: "gpu1" }, etchash: measured("gpu1", 90),
        c30: measured("gpu1", 200), "rx/0": measured("cpu", 10) });
    assert.deepEqual(Object.keys(miner.global.opt.algo_params).sort(), [ "etchash", "kawpow" ]);
    assertDonationAlgos(requireMoDonation(miner), { kawpow: measured(gpu1, 1) });
  });

  test("fixed PearlHash donation reuses discovered GPU geometry and leaves the primary rate unmeasured", async () => {
    const dev = pearlProfile;
    const miner = await loadSelection({ algo: "pearlhash", dev, backend: "native" }, { pearlhash: dev });
    assertDonationAlgos(requireMoDonation(miner), { pearlhash: measured(dev, 1) });
    assert.equal(requireAlgoParam(miner, "pearlhash").perf, null);
    assert.equal(miner.global.opt.job["backend"], "native");
  });

  for (const algoParams of [{ kawpow: "gpu1" }, { pearlhash: "gpu2" }]) {
    test(`fixed PearlHash donation requires discovery on its selected GPU: ${JSON.stringify(algoParams)}`, async () => {
      const miner = await loadSelection({ algo: "pearlhash", dev: "gpu1" }, algoParams);
      assert.equal(miner.global.opt.pool_ids.donate, null);
      assert.deepEqual(miner.poolConnects, [ 0 ]);
    });
  }

  test("fixed PearlHash donation retains a compatible measured MO fallback when Pearl was not discovered", async () => {
    const miner = await loadSelection({ algo: "pearlhash", dev: "gpu1" },
      { kawpow: gpu1 }, { kawpow: measured("gpu1", 90) });
    assertDonationAlgos(requireDonation(miner), { kawpow: measured(gpu1, 90) });
    assert.equal(requireAlgoParam(miner, "pearlhash").perf, null);
  });

  for (const algo of [ "autolykos2", "c29", "cn/gpu", "etchash", "kawpow" ]) {
    test(`GPU donation uses the unified proxy for ${algo}`, async () => {
      const miner = await loadSelection({ algo, dev: "gpu1" }, { [algo]: "gpu1" });
      const primary = requirePool(miner, miner.global.opt.pool_ids.primary);
      assertFields(primary, { url: "pool.example", port: 1 });
      const donation = requireMoDonation(miner);
      assertFields(donation, { is_nicehash: false, protocol: null, donation_until: 0 });
      assert.equal(requireAlgoParam(miner, algo).dev, "gpu1");
      assertDonationAlgos(donation, { [algo]: { dev: "gpu1" }});
    });
  }

  for (const algo of [ "kawpow", "pearlhash", "c30", "octopus", "beamhash3" ]) {
    test(`fixed ${algo} opens Gulf primary and --add.pool connections with object login`, async () => {
      const backup = { url: "gulf.moneroocean.stream", port: 10001, login: "backup" };
      const miner = await loadMinerWithStubs({ argv: [
        "node", "mom.js", "mine", "gulf.moneroocean.stream:10001", "primary", "--job.algo", algo,
        "--add.pool", JSON.stringify(backup), "--bench_algo_params", "0",
      ]});
      const opt = miner.global.opt;
      for (const [ id, login ] of [[ opt.pool_ids.primary, "primary" ], [ opt.pools.length - 1, "backup" ]]) {
        await s.withMockPool({ opt }, ({ socket, writes }) => {
          s.pool.connect_pool_throttle(id, unexpectedPoolJob);
          socket.emit("connect");
          assert.equal(writes[0]?.method, "login", login);
          assert.equal(writes[0].id, 1);
          const params = requireLoginParams(writes[0]);
          assert.equal(params.login, login);
          assert.deepEqual(params.algo, [ algo === "kawpow" ? "kawpow1" : algo ]);
        });
      }
    });
  }

  test("only a primary on the donation proxy warns about personal payouts", async (t) => {
    for (const [ host, login, warn ] of [
      [ "mom.moneroocean.stream", "user", true ], [ "MoM.MoneroOcean.Stream.", "private-wallet", true ],
      [ "gulf.moneroocean.stream", "private-wallet", false ], [ "evil.mom.moneroocean.stream", "user", false ],
      [ "mom.moneroocean.stream.evil", "user", false ], [ "mom.moneroocean.stream..", "user", false ],
    ]) {
      const miner = await loadMinerWithStubs({ algoParams: { kawpow: "gpu1" }, argv: [
        "node", "mom.js", "mine", host + ":20001tls", login, "private-pass",
        "--job.algo", "kawpow", "--bench_algo_params", "0",
      ]});
      requireMoDonation(miner);
      assert.deepEqual(miner.poolConnects, [ miner.global.opt.pool_ids.primary ]);
      assert.equal(requirePool(miner, miner.global.opt.pool_ids.primary).url, host);
      const warnings = miner.loggedMessages.filter((line) => /donation proxy/i.test(line));
      assert.equal(warnings.length, warn ? 1 : 0, host);
      if (warn) {
        assert.match(warnings[0], /warning.*mom\.moneroocean\.stream.*donation proxy/i);
        assert.match(warnings[0], /use gulf\.moneroocean\.stream as your primary pool \(pool_ids\.primary in config\.json\)/i);
        assert.match(warnings[0], /personal payouts/i);
        assert.doesNotMatch(warnings[0], /private-wallet|private-pass/);
      }
    }
    const dir = plainTempDir(t, "mom-primary-proxy-config-");
    for (const [ name, primaryHost, warn ] of [
      [ "proxy.json", "mom.moneroocean.stream", true ],
      [ "gulf.json", "gulf.moneroocean.stream", false ],
    ]) {
      const configFile = path.join(dir, name);
      fs.writeFileSync(configFile, JSON.stringify({
        pools: [
          { url: "mom.moneroocean.stream", port: 20001, is_tls: true, login: "user", pass: "mom", use_subscribe: false },
          { url: primaryHost, port: 20001, is_tls: true, login: "private-wallet", pass: "private-pass", use_subscribe: false },
        ],
        pool_ids: { primary: 1, donate: 0 }, bench_algo_params: 0, algo_params: { "rx/0": { dev: "cpu", perf: 100 }},
      }));
      const miner = await loadMinerWithStubs({ argv: [ "node", "mom.js", "mine", configFile ], algoParams: { "rx/0": "cpu" }});
      const warnings = miner.loggedMessages.filter((line) => /donation proxy/i.test(line));
      assert.equal(warnings.length, warn ? 1 : 0, name);
      if (warn) {
        assert.match(warnings[0], /use gulf\.moneroocean\.stream as your primary pool \(pool_ids\.primary in config\.json\)/i);
        assert.doesNotMatch(warnings[0], /private-wallet|private-pass/);
      }
    }
  });

  test("donation reconfiguration clears stale endpoint-specific modes", async (t) => {
    const configFile = path.join(plainTempDir(t, "mom-nicehash-donation-"), "config.json");
    fs.writeFileSync(configFile, JSON.stringify({
      pools: [
        { url: "nicehash.example", port: 3333, login: "nicehash-wallet", pass: "x", is_nicehash: true, is_tls: true,
          tls_verify: true, tls_fingerprint: "ab".repeat(32), use_subscribe: false, is_keepalive: false, worker: "rig" },
        { url: "pool.example", port: 1, login: "wallet", pass: "x" },
      ],
      pool_ids: { primary: 1, donate: 0 }, bench_algo_params: 0, algo_params: { "rx/0": measured("cpu", 100) },
    }));
    const log = t.mock.method(helper, "log", noOp);
    const argv = [ "node", "mom.js", "mine", configFile ];
    const miner = await loadMinerWithStubs({ argv, algoParams: { "rx/0": "cpu" }});
    log.mock.restore();
    const donation = requireMoDonation(miner);
    assertFields(donation, { is_nicehash: false, tls_fingerprint: "", is_keepalive: true, worker: "" });
  });
});

describe("Donation discovery and runtime device isolation", () => {
  test("explicit CPU selection limits donation to compatible devices and processes", async () => {
    const miner = await loadSelection({ algo: "rx/wow", dev: "cpu" },
      { "rx/wow": "cpu^4", "rx/0": "cpu^6", "cn/gpu": gpu1 },
      { "rx/0": measured("cpu^6", 100), "cn/gpu": measured("gpu1", 1000) });
    assertDonationAlgos(requireMoDonation(miner), { "rx/0": { dev: "cpu" }});
  });

  test("mixed-device donation preserves the configured CPU and GPU union", async () => {
    const miner = await loadSelection({ algo: "verthash", dev: "cpu,gpu1" },
      { verthash: "cpu,gpu1*[intensity=1]", "rx/0": "cpu", "cn/gpu": gpu1,
        etchash: gpu2 },
      { "rx/0": measured("cpu", 100), "cn/gpu": measured("gpu1", 1000),
        etchash: measured("gpu2", 2000) });
    const donation = requireDonation(miner);
    assert.equal(donation.url, "mom.moneroocean.stream");
    assertDonationAlgos(donation, { "rx/0": { dev: "cpu" }, "cn/gpu": { dev: gpu1 }});
  });

  test("donation discovery disables a saved GPU algo absent from the selected discovery device", async () => {
    const miner = await loadSelection({ algo: "verthash", dev: "gpu1" },
      { verthash: gpu1, "cn/gpu": gpu2 }, { "cn/gpu": measured("gpu1", 100) });
    assert.equal(miner.global.opt.pool_ids.donate, null);
  });

  function donationTest(name, job, discovery, saved, expected, excluded, primary) {
    test(name, async () => {
      const miner = await loadSelection(job, discovery, saved);
      if (primary) { assert.equal(requireAlgoParam(miner, job.algo).dev, primary); }
      assertDonationAlgos(requireDonation(miner), expected, excluded);
    });
  }

  donationTest("donation discovery keeps a primary GPU override out of donation",
    { algo: "kawpow", dev: "gpu1" }, { kawpow: gpu2, "cn/gpu": gpu1 },
    { kawpow: measured("gpu2", 100), "cn/gpu": measured("gpu1", 10) },
    { "cn/gpu": { dev: gpu1 }}, "kawpow", "gpu1");

  donationTest("donation discovery filters mismatched GPU devices during algo switching",
    {}, { "cn/gpu": gpu2, "rx/0": "cpu" },
    { "cn/gpu": measured("gpu1", 100), "rx/0": measured("cpu", 10) },
    { "rx/0": { dev: "cpu" }}, "cn/gpu");

  test("donation never exceeds the selected process count on a device", async () => {
    const dev = "gpu1*[intensity=1]^2";
    const miner = await loadSelection({ algo: "verthash", dev }, { verthash: gpu1, "cn/gpu": gpu1 },
      { "cn/gpu": measured("gpu1^4", 1000) });
    assert.equal(requirePoolAlgoParam(requireDonation(miner), "cn/gpu").dev, dev);
  });

  const etchash = "gpu1*[dag_chunk=1]";
  donationTest("donation excludes an algo absent from device discovery while retaining a fallback",
    { algo: "verthash", dev: gpu1 }, { verthash: gpu1, kawpow: gpu1 },
    { etchash: measured(etchash, 1000), kawpow: measured(gpu1, 10) }, { kawpow: { dev: gpu1 }}, "etchash");

  const eligible = { etchash: measured(etchash, 10), kawpow: measured(gpu1, 1000) };
  donationTest("donation fallback preserves all eligible measured algos for proxy profitability selection",
    { algo: "verthash", dev: gpu1 }, { verthash: gpu1, etchash, kawpow: gpu1, "cn/gpu": gpu2 },
    { ...eligible, "cn/gpu": measured(gpu1, 500) }, eligible, "cn/gpu");

  test("an unusable donation pool is removed from runtime failover", async () => {
    const miner = await loadSelection({ algo: "verthash", dev: gpu1 },
      { verthash: gpu1 });
    assertFields(miner.global.opt.pool_ids, { donate: null, primary: 0 });
    assert.equal(miner.global.opt.pools.length, 1);
    assert.equal(miner.global.opt.pools[0].url, "pool.example");
    assert.deepEqual(miner.poolConnects, [ 0 ]);
  });

  test("a donation window connects once and returns to normal mining on expiry", async () => {
    const miner = await loadSelection({ algo: "rx/wow" },
      { "rx/wow": "cpu", "rx/0": "cpu" }, { "rx/0": measured("cpu", 100) });
    const donationId = miner.global.opt.pool_ids.donate;
    const donation = requirePool(miner, donationId);
    miner.global.opt.pool_time.donate_length = 60;
    const timerCount = miner.timers.length;
    miner.startDonationWindow();
    assert.equal(miner.poolConnects.at(-1), donationId);
    assert.ok(typeof donation.donation_until === "number" && donation.donation_until > 0);
    const expiry = requireTimer(miner.timers.slice(timerCount).find((timer) => timer.delay === 60 * 1000));
    expiry.callback();
    assert.equal(donation.donation_until, 0);
    assert.equal(miner.poolSwitches.at(-1), donationId);
  });
});

describe("Algorithm benchmarks and job metadata", () => {
  test("Pearl startup benchmarking accepts the first production-sized rate after 289 seconds", async () => {
    const miner = await loadMinerWithStubs({ algoParams: { pearlhash: pearlProfile }, waitForMessageType: "bench" });
    const deadline = requireTimer(miner.timers.find(({ delay }) => delay >= 4 * 60 * 1000));
    if (deadline.delay <= 289000) { deadline.callback(); }
    completeOneBenchmark(miner, "3940000000000");
    assert.equal(requireAlgoParam(miner, "pearlhash").perf, 3940000000000);
    assertFields(deadline, { delay: 6 * 60 * 1000, cleared: true });
    assert.deepEqual(miner.loggedErrors, []);
  });

  test("Pearl additional startup samples tolerate 143-second dispatch intervals", async () => {
    const miner = await loadBench("pearlhash");
    const rates = [];
    miner.benchAlgo("pearlhash", (rate) => rates.push(rate), "gpu1", 3);
    const deadline = requireTimer(miner.timers.at(-1));
    for (const elapsed of [ 289000, 432000, 575000 ]) {
      if (!deadline.cleared && deadline.delay <= elapsed) { deadline.callback(); }
      completeOneBenchmark(miner, "3940000000000");
    }
    assert.deepEqual(rates, [ 3940000000000 ]);
    assertFields(deadline, { delay: 12 * 60 * 1000, cleared: true });
  });

  test("startup benchmark timeouts preserve other algorithms and genuine Pearl failures", async () => {
    const miner = await loadBench("pearlhash");
    for (const [ algo, samples, minutes ] of [[ "etchash", 1, 4 ], [ "etchash", 3, 8 ], [ "verthash", 1, 34 ], [ "verthash", 3, 38 ]]) {
      miner.benchAlgo(algo, noOp, "gpu1", samples);
      assert.equal(miner.timers.at(-1)?.delay, minutes * 60 * 1000);
    }
    const failed = [];
    miner.benchAlgo("pearlhash", (rate) => failed.push(rate), "gpu1", 1);
    miner.timers.at(-1)?.callback();
    assert.deepEqual(failed, [ 0 ]);
    assert.match(miner.loggedErrors.at(-1) || "", /Benchmark pearlhash.*timeout/);
    miner.benchAlgo("pearlhash", (rate) => failed.push(rate), "gpu1", 1);
    completeOneBenchmark(miner, "0");
    assert.deepEqual(failed, [ 0, 0 ]);
    assert.equal(miner.timers.at(-1)?.cleared, true);
  });

  test("standalone Pearl bench leaves its measurement deadline to the controlling harness", async () => {
    const miner = await loadBench("pearlhash");
    assert.equal(miner.timers.some(({ delay }) => delay >= 4 * 60 * 1000), false);
  });

  testCases([
    [ "default algo benchmarking only includes MoneroOcean algos plus rx/2",
      { algoParams: { c30: gpu1, etchash: gpu1, panthera: "cpu", "rx/2": "cpu", "rx/wow": "cpu" }},
      [ "etchash", "panthera", "rx/2" ]],
    [ "bench_algo_params 2 benchmarks all detected algos",
      { argv: mineArgv("--bench_algo_params", "2"), algoParams: { ghostrider: "cpu", panthera: "cpu", "rx/wow": "cpu" }},
      [ "ghostrider", "panthera", "rx/wow" ]],
  ], async (_t, options, expectedOrder) => {
    const miner = await loadMinerWithStubs({ ...options, waitForMessageType: "bench" });
    for (const [ index, algo ] of expectedOrder.entries()) {
      assert.equal(requireJobMessage(miner.sentMessages[index]).algo, algo);
      completeOneBenchmark(miner);
    }
    assert.equal(miner.sentMessages.length, expectedOrder.length);
  });

  test("Intel and AMD cn/gpu benchmarks discard both cold windows on Linux and Windows", async (t) => {
    t.mock.method(s.compilerPolicy, "workerEnv", () => ({}));
    for (const platform of [ "linux", "win32" ]) {
      for (const backend of [ "intel", "intel_igpu", "amd" ]) {
        const miner = await loadMinerWithStubs({
          platform, env: { MOM_GPU_BACKEND: backend },
          algoParams: { "cn/gpu": "gpu1*[intensity=768],gpu1*[intensity=768]", "rx/2": "cpu" }, waitForMessageType: "bench",
        });
        assert.equal(requireJobMessage(miner.sentMessages[0]).algo, "cn/gpu");
        assert.equal(miner.timers.find(({ delay }) => delay >= 4 * 60 * 1000)?.delay, 8 * 60 * 1000);
        const completePair = (rate) => {
          for (const thread_id of [ 0, 1 ]) { miner.messageHandler(hashrateReport(thread_id, String(rate / 2))); }
        };
        completePair(1000); completePair(2500);
        assert.equal(miner.sentMessages.length, 1);
        completePair(3100);
        await flushImmediate(1);
        assert.equal(requireAlgoParam(miner, "cn/gpu").perf, 3100);
        assert.equal(requireJobMessage(miner.sentMessages[1]).algo, "rx/2");
      }
    }
  });

  test("gpu_tune compares two samples and benchmarks the materially faster saved tuning", async () => {
    const miner = await loadMine([ "--gpu_tune", "1" ], { algoParams: { etchash: "gpu1*[intensity=4096]" }, waitForMessageType: "bench" });
    const finishCandidate = async (rate) => { completeOneBenchmark(miner, String(rate)); completeOneBenchmark(miner, String(rate)); await flushImmediate(1); };
    for (const [ index, intensity, rate ] of [[ 0, 4096, 100 ], [ 1, 2048, 90 ], [ 2, 3072, 105 ], [ 3, 5120, 104 ]]) {
      assert.equal(requireJobMessage(miner.sentMessages[index]).dev, `gpu1*[intensity=${intensity}]`);
      await finishCandidate(rate);
    }
    assert.equal(requireJobMessage(miner.sentMessages[4]).dev, "gpu1*[intensity=3072]");
    completeOneBenchmark(miner, "103");
    assertFields(requireAlgoParam(miner, "etchash"), { dev: "gpu1*[intensity=3072]", perf: 103 });
    assert.equal(miner.global.opt.gpu_tune, 0);
  });

  metadataTest("KawPow benchmark jobs include fixed nonce metadata", "kawpow",
    { nonceoffset: 32 }, undefined, { algoParams: { kawpow: gpu1 }});

  testRows("direct test jobs reject invalid nonce metadata before worker startup", [
    [ "noncebytes", 6, /Invalid kawpow nonce size/ ], [ "nonceoffset", 999, /Invalid kawpow nonce offset/ ],
  ], async ([ field, value, expected ]) => {
    await assert.rejects(loadMinerWithStubs({
      argv: [ "node", "mom.js", "test", "kawpow", "expected", "--job", JSON.stringify({ [field]: value }) ],
    }), expected);
  });

  metadataTest("BeamHash III benchmark jobs include fixed M4-shaped nonce metadata", "beamhash3",
    { nonceoffset: 32, nonce: "0100000000000000", nicehash_mask: "0000000000000000" }, 88,
    { argv: mineArgv("--bench_algo_params", "2"), algoParams: { beamhash3: "gpu1" }});

  metadataTest("C30 benchmark jobs use the official Cortex header and external nonce", "c30",
    { proofsize: 42, nonceoffset: 0, nonce: "1e000000d90820d4" }, 64);

  metadataTest("NexaPoW benchmark jobs use the recorded Echelon work format", "nexapow",
    { nonceoffset: 40, nonce: "1182dc5800000000", target: "00".repeat(32) }, 96);

  testRows("ZHash-family benchmark jobs use fixed 140-byte headers and nonce metadata", [ "zhash", "equihash192_7" ], async (algo) => {
    const job = requireBenchJob(await loadBench(algo));
    assert.deepEqual([ job.algo, job.noncebytes, job.nonceoffset, job.blob_hex?.length, job.blob_hex?.slice(216, 232) ],
      [ algo, 8, 108, 280, "0000000000000000" ]);
  });
});

describe("Benchmark harness lifecycle and fault handling", () => {
  const sampleTest = (name, count, run) => test(name, () => withEnv({ MOM_PERF_SAMPLES: count }, run));
  const rateLine = (rate, algo = "fake") => `Algo ${algo} (gpu1) hashrate: ${rate} H/s\n`;

  async function startBenchmark({ graceful = true, missingGpu = false, name = "fake", ...options } = {}) {
    const harness = benchmarkHarness(graceful, missingGpu);
    const run = harness.execution.runMinerBench({ name, ...options, job: { algo: name, dev: "gpu1" }});
    return { ...harness, run, child: await benchChild(harness) };
  }

  test("Pearl performance samples allow natural dispatch cleanup beyond 30 seconds", async () => {
    const { run, child, timers } = await startBenchmark({ graceful: false, name: "pearlhash", timeoutMs: 300000 });
    const measurement = requireTimer(timers[0]);
    child.stdout.write(rateLine(3940000000000, "pearlhash"));
    assert.equal(measurement.cleared, true);
    const shutdown = requireTimer(timers.at(-1));
    if (shutdown.delay <= 143000) { shutdown.callback(); }
    child.emit("close", 0, null);
    assert.equal(requireBenchmarkResult(await run).hashrate, 3940000000000);
    assertFields(shutdown, { delay: 180000, cleared: true });
  });

  testRows("Pearl performance cleanup remains bounded and retains timeout and compute failures", [
    [ "cleanup", /did not exit after 180000ms/ ], [ "timeout", /Timed out/ ], [ "compute", /Compute core error/ ],
  ], async ([ fault, pattern ]) => {
    const { run, child, timers } = await startBenchmark({ graceful: false, name: "pearlhash", timeoutMs: 600000 });
    const failure = assert.rejects(run, pattern, fault);
    if (fault === "cleanup") {
      child.stdout.write(rateLine(3940000000000, "pearlhash"));
      requireTimer(timers.at(-1)).callback();
    } else {
      if (fault === "timeout") {
        requireTimer(timers[0]).callback();
      } else {
        child.stderr.write("Compute core error: controlled fixture\n");
      }
      child.emit("close", 0, null);
    }
    await failure;
  });

  for (const [ name, algo, timeoutMs, samplesMs, totalMs ] of [
    [ "Pearl multi-sample performance outer budget covers every full cleanup",
      "pearlhash", 600000, 1800000, 3 * (600000 + 180000) + 60000 ],
    [ "performance harness shares the scaled child timeout and teardown margin",
      "fake", 5 * 60 * 1000, 15 * 60 * 1000, 16 * 60 * 1000 ],
  ]) {
    sampleTest(name, "3", () => {
      const definition = { name: algo, job: { algo }, timeoutMs };
      assert.equal(benchmarkTimeoutMs(definition), samplesMs);
      assert.equal(benchmarkTestTimeoutMs(definition), totalMs);
    });
  }

  sampleTest("benchmark teardown has one owner and fails a stuck graceful shutdown", undefined, async () => {
    const clean = await startBenchmark();
    clean.child.stdout.write(rateLine(0));
    assert.equal(clean.timers.some(({ delay }) => delay === 30 * 1000), false);
    clean.child.stdout.write(rateLine(1));
    assert.equal(requireBenchmarkResult(await clean.run).hashrate, 1);
    assert.equal(clean.timers.filter(({ delay }) => delay === 30 * 1000).length, 1);
    assert.equal(requireTimer(clean.timers.find(({ delay }) => delay === 30 * 1000)).cleared, true);
    assert.equal(clean.timers.some(({ delay }) => delay === 5000), false);

    const stuck = await startBenchmark({ graceful: false });
    stuck.child.stdout.write(rateLine(1));
    await flushImmediate(1);
    const shutdown = requireTimer(stuck.timers.find(({ delay }) => delay === 30 * 1000));
    shutdown.callback();
    await assert.rejects(stuck.run, /did not exit after 30000ms/);
    assert.equal(shutdown.cleared, true);

    const timedOut = await startBenchmark({ missingGpu: true, gpu: true });
    requireTimer(timedOut.timers[0]).callback();
    await assert.rejects(timedOut.run, /Timed out/);
  });

  test("controlled benchmark shutdown lets the outer harness wait for an in-flight GPU dispatch", async () => {
    for (const writes of [[ "close\nclose\n" ], [ "x".repeat(65), "close\n" ]]) {
      const stdin = new PassThrough();
      const miner = await loadBench("xelishashv3", [], { env: { MOM_BENCHMARK_CONTROL_STDIN: "1" }, stdin });
      for (const chunk of writes) { stdin.write(chunk); }
      assertShutdown(miner, 0, [ null ]);
    }
  });

  sampleTest("benchmark samples require clean exits and isolated sequential children", "3", async () => {
    const harness = await startBenchmark({ env: { MOM_TEST_MARKER: "yes" }});
    for (const [ index, rate ] of [ 3, 1, 2 ].entries()) {
      const child = await benchChild(harness, index);
      assert.equal(harness.children.length, index + 1);
      assertFields(harness.envs[index], { MOM_PERF_SAMPLES: undefined, MOM_TEST_MARKER: "yes" });
      child.stdout.write(rateLine(rate));
    }
    assertFields(requireBenchmarkResult(await harness.run), { samples: [ 3, 1, 2 ], hashrate: 2 });

    delete process.env["MOM_PERF_SAMPLES"];
    for (const [ code, signal, expected ] of [[ 7, null, /exit 7/ ], [ null, "SIGTERM", /SIGTERM/ ]]) {
      const { run, child } = await startBenchmark({ benchSamples: 1 });
      child.stdout.write(rateLine(4));
      child.emit("close", code, signal);
      await assert.rejects(run, expected);
    }
  });

  sampleTest("benchmark samples latch split compute faults before and after rate selection", undefined, async () => {
    const padding = "x".repeat(1024 * 1024 + 4096);
    const prefix = "ERROR: Compute core ", suffix = "error: controlled fixture\n";
    for (const [ position, chunks ] of [
      [ "before", [ prefix, suffix ]], [ "after", [ prefix, suffix ]], [ "trimmed", [ prefix, suffix, padding ]],
      [ "oversized", [ "ERROR: Compute core error: oversized fixture\n" + padding ]],
      [ "oversized-split", [ prefix, suffix + padding ]],
    ]) {
      const { run, child, timers } = await startBenchmark({ graceful: false, benchSamples: 1 });
      const rejected = assert.rejects(run, /Compute core error was reported/, position);
      if (position !== "before") { child.stdout.write(rateLine(100)); }
      for (const chunk of chunks) { child.stderr.write(chunk); }
      if (position === "before") { child.stdout.write(rateLine(100)); }
      child.emit("close", 0, null);
      await rejected;
      assert.ok(timers.every((timer) => timer.cleared), position);
    }
  });

  metadataTest("Etchash benchmark uses current ETC height instead of default seed", "etchash",
    { height: 25985150, seed_hex: "", nonceoffset: 32 }, undefined, { algoParams: { etchash: gpu1 }});
});

describe("Pool login advertisement and worker identity", () => {
  function loginTest(name, options, check) {
    test(name, () => withConnectedPool({ ...options, onJob: unexpectedPoolJob },
      ({ writes, poolConfig }) => check(requireLoginParams(writes[0]), poolConfig)));
  }

  loginTest("pool login does not infer algo from pass when benchmarks are skipped", {
    pool: { pass: "x~kawpow" },
    opt: { bench_algo_params: 0, job: { algo: null }, algo_params: { kawpow: { dev: gpu1, perf: null }}},
  }, (params) => assertFields(params, { algo: [], "algo-perf": {}, pass: "x~kawpow" }));

  loginTest("pool login advertises an explicitly selected unmeasured algorithm", {
    pool: { use_subscribe: false },
    opt: { bench_algo_params: 0, job: { algo: "pearlhash" },
      algo_params: { pearlhash: { dev: "gpu1*[m=65536]", perf: null }}},
  }, (params, poolConfig) => {
    assertFields(params, { algo: [ "pearlhash" ], "algo-perf": {}});
    assertFields(poolConfig, {
      requested_algos: [ "pearlhash" ], requested_extensions: [ "mo-native", "pearl-seed-split", "submit-result" ],
    });
  });

  loginTest("pool login advertises raw KawPow performance as kawpow1", {
    opt: { algo_params: {
      kawpow: measured("gpu1*[intensity=37282560]", 20882200), c29: measured("gpu1", 2.79),
      etchash: measured("gpu1*[intensity=33554432]", 21090000),
    }},
  }, (params) => {
    const algoPerf = params["algo-perf"];
    assertIncludes(params.algo, [ "kawpow1" ], [ "kawpow" ]);
    assertFields(algoPerf, { kawpow1: 20882200, c29: 2.79 / 42, etchash: 21090000 });
    assert.equal("kawpow" in algoPerf, false);
  });

  function cliLogin(user) {
    const { login, pass, worker } = opts.pool_create("pool.example", 1, false, user, "x");
    return { login, pass, worker };
  }

  function checkWorkerLogin(credentials, expected, { protocol = "pearlhash", algo = "pearlhash", reply } = {}) {
    return withConnectedPool({
      pool: { ...credentials, protocol, use_subscribe: true },
      opt: { job: { algo }}, pool_time: { first_job_wait: 0.001 }, onJob: unexpectedPoolJob,
    }, ({ send, writes, poolConfig }) => {
      assert.equal(writes[0]?.method, "mining.subscribe");
      if (reply) { send(loginResult(reply)); }
      assert.equal(writes[1]?.method, "mining.authorize");
      assert.deepEqual(writes[1]?.params, expected);
      poolConfig.last_job = {};
    });
  }

  test("PearlHash splits a dotted CLI login for subscribe and authorize", () => {
    const pool = cliLogin("prl1wallet.rig.1");
    assert.equal(pool.worker, "");
    return checkWorkerLogin(pool, { wallet: "prl1wallet", worker: "rig.1", pass: "x" });
  });

  testRows("PearlHash uses the normal worker fallback for an unusable login suffix", [
    [ "prl-wallet", "prl-wallet" ], [ ".worker", ".worker" ], [ "prl-wallet.", "prl-wallet" ],
  ], ([ login, wallet ]) => checkWorkerLogin(cliLogin(login), { wallet, worker: "mom", pass: "x" }));

  test("PearlHash config worker overrides a dotted login worker", () =>
    checkWorkerLogin({ login: "prl1wallet.embedded", worker: "configured" },
      { wallet: "prl1wallet", worker: "configured", pass: "x" }));

  test("non-Pearl worker consumers retain their normal default fallback", () => {
    const pool = cliLogin("xel:wallet");
    assert.equal(pool.worker, "");
    return checkWorkerLogin(pool, [ "xel:wallet", "mom", "x" ], {
      protocol: "xelis", algo: "xelishashv3", reply: [ "session", "22".repeat(32), 32, "33".repeat(32) ],
    });
  });
});

describe("Donation protocol routing", () => {
  function withMoLogin(algo, extra, check = noOp) {
    return withConnectedPool({
      pool: { login: "user", pass: "x", use_subscribe: false },
      opt: { bench_algo_params: 0, job: { algo }, algo_params: { ...extra, "rx/0": measured("cpu", 1) }},
    }, (connection) => {
      const login = connection.writes[0];
      assert.equal(login?.method, "login", algo);
      assert.equal(requireLoginParams(login).algo.includes("rx/0"), true, algo);
      check(connection);
    });
  }

  test("donation pool mines a MoneroOcean algo while the rig is configured for pearlhash", async () => {
    await withMoLogin("pearlhash", { pearlhash: measured("gpu1*[m=131072]", 1) }, ({ send, jobs }) => {
      send(loginResult({ id: "w",
        job: { blob: "0101", job_id: "1", target: "c6100000", algo: "rx/0", height: 1, seed_hash: "ab" }}));
      assert.equal(jobs[0]?.algo, "rx/0");
    });
  });

  testRows("donation pool logs in with MO's login dialect while the rig mines a work-proxy, Epic or Iron Fish algo",
    [ "progpowz", "progpow", "c30", "fishhash" ], algo => withMoLogin(algo));

  const ergoRates = () => ({ autolykos2: measured(gpu1, 1) });
  poolTest("direct MO donation login infers and consumes pushed Autolykos2 jobs", {
    pool: { use_subscribe: false, algo_params: ergoRates() },
    opt: { job: { algo: "pearlhash" }, algo_params: ergoRates() },
  }, ({ send, writes, poolConfig, jobs }) => {
    const headerHash = "54".repeat(32), algo = "autolykos2";
    const bound = "7067388259113537318333190002971674063283542741642755394446115914399301849";
    assert.equal(writes[0]?.method, "login");
    send(
      loginResult({ id: "worker", algo }),
      { method: "mining.set_difficulty", params: [ 1 ], algo },
      { method: "mining.notify", params: [ "203d", 614400, headerHash, "", "", 2, bound, "", true ], algo });
    assert.equal(poolConfig.inferred_protocol, "erg");
    assert.equal(poolConfig.last_job?.["submit_mode"], "erg");
    assert.equal(jobs[0]?.algo, "autolykos2");
  });

  poolTest("login dialect overrides subscribe-capable protocol response routing", {
    pool: { is_keepalive: true, protocol: "eth", use_subscribe: false }, opt: { job: { algo: "etchash" }},
  }, ({ send, writes, poolConfig, jobs }) => {
    assert.equal(writes[0]?.method, "login");
    send(loginResult({ id: "worker", algo: "etchash" }));
    assert.equal(poolConfig.logged_in, true);
    assert.notEqual(poolConfig.keepalive, null);
    assert.equal(writes.length, 1);
    send({ jsonrpc: "2.0", id: 2, error: { message: "keepalive" }, result: false });
    assert.equal(poolConfig.logged_in, true);
    assert.equal(writes.length, 1);
    send({ method: "mining.notify", params: [ "job", "11".repeat(32), "22".repeat(32), true ], algo: "etchash" });
    assert.equal(jobs[0]?.job_id, "job");
  });
});
