"use strict";

const crypto = require("node:crypto");
const { EventEmitter } = require("node:events");
const os = require("node:os");
const { PassThrough } = require("node:stream");
const s = require("./support");
const {
  describe, test, pool, opts, noOp, fs, path, helper, unexpectedPoolJob, loadMinerWithStubs, mockPoolConfig,
  withMockPool, completeOneBenchmark,
} = s;
/** @type {typeof import("node:assert/strict")} */
const assert = s.assert;
/** @type {(job: PoolJob) => MiningJob} */
const completeMiningJob = s.completeMiningJob;
const makeMinerExecution = require("../common/miner-execution");
const { benchmarkTestTimeoutMs, benchmarkTimeoutMs } = require("../common/miner-command");
/** @typedef {EventEmitter & {stdin: PassThrough, stdout: PassThrough, stderr: PassThrough}} HarnessChild */
/** @typedef {{callback: () => void, delay: number, cleared: boolean, unref: () => undefined}} HarnessTimer */
/** @typedef {Record<string, string | undefined> & {
 *   MOM_PERF_SAMPLES?: string, MOM_TEST_MARKER?: string}} HarnessEnv */
/** @typedef {Awaited<ReturnType<typeof loadMinerWithStubs>>} StubMiner */
/** @typedef {StubMiner["sentMessages"][number]} MiningMessage */
/** @typedef {NonNullable<MiningMessage["job"]>} MiningTestJob */
/** @typedef {{dev?: string, perf?: number | null, backend?: string,
 *   tuning?: Record<string, unknown>, [key: string]: unknown}} MiningAlgoParam */
/** @typedef {{algo: string[], ["algo-perf"]: Record<string, number> & {
 *   kawpow1?: number, c29?: number, etchash?: number}, pass: string}} LoginParams */

/** @param {MiningMessage | undefined} message @returns {MiningTestJob} */
function requireJobMessage(message) {
  assert.ok(message);
  assert.ok(message.job);
  return message.job;
}

/** Returns the `bench` jobs of the auto-selected run (loaded with `autoOptions`) and of a direct `bench` run.
 * @param {string} algo @param {Parameters<typeof loadMinerWithStubs>[0]} [autoOptions]
 * @returns {Promise<MiningTestJob[]>} */
async function loadBenchJobs(algo, autoOptions = {}) {
  const auto = await loadMinerWithStubs({ ...autoOptions, waitForMessageType: "bench" });
  const direct = await loadMinerWithStubs({ argv: [ "node", "mom.js", "bench", algo ], waitForMessageType: "bench" });
  return [ auto, direct ].map((miner) => requireJobMessage(miner.sentMessages.find((msg) => msg.type === "bench")));
}

/** @param {StubMiner} miner @param {number | null | undefined} poolId */
function requirePool(miner, poolId) {
  assert.ok(poolId !== null && poolId !== undefined);
  const pool = miner.global.opt.pools[poolId];
  assert.ok(pool);
  return pool;
}

/** @param {StubMiner} miner @param {string} algo @returns {MiningAlgoParam} */
function requireAlgoParam(miner, algo) {
  const value = miner.global.opt.algo_params[algo];
  assert.ok(value);
  return /** @type {MiningAlgoParam} */ (value);
}

/** @param {{algo_params?: Record<string, MiningAlgoParam>} | undefined} pool
 * @returns {Record<string, MiningAlgoParam>} */
function requirePoolAlgoParams(pool) {
  assert.ok(pool && pool.algo_params);
  return pool.algo_params;
}

/** @param {{algo_params?: Record<string, MiningAlgoParam>} | undefined} pool @param {string} algo */
function requirePoolAlgoParam(pool, algo) {
  const params = requirePoolAlgoParams(pool);
  const value = params[algo];
  assert.ok(value);
  return value;
}

/** @param {unknown} value @returns {value is LoginParams} */
function isLoginParams(value) {
  if (typeof value !== "object" || value === null || Array.isArray(value)) { return false; }
  const record = /** @type {{algo?: unknown, pass?: unknown, ["algo-perf"]?: unknown}} */ (value);
  const performance = record["algo-perf"];
  return Array.isArray(record.algo) && record.algo.every((algo) => typeof algo === "string") &&
    typeof record.pass === "string" && typeof performance === "object" &&
    performance !== null && !Array.isArray(performance) &&
    Object.values(performance).every((rate) => typeof rate === "number" && Number.isFinite(rate));
}

/** @param {{params?: unknown} | undefined} message @returns {LoginParams} */
function requireLoginParams(message) {
  assert.ok(message);
  assert.ok(isLoginParams(message.params));
  return message.params;
}

/** @param {Awaited<ReturnType<ReturnType<typeof benchmarkHarness>["execution"]["runMinerBench"]>>} result */
function requireBenchmarkResult(result) {
  assert.ok("hashrate" in result && typeof result.hashrate === "number" && Number.isFinite(result.hashrate));
  return result;
}

describe("Worker failures and benchmark recovery", () => {
  for (const { name, options } of [
    { name: "normal mining", options: {}},
    { name: "test mode", options: {
      argv: [ "node", "mom.js", "test", "rx/0", "expected", "--job.dev", "cpu" ],
      waitForMessageType: "test",
    }},
  ]) {
    test("fatal worker errors shut down " + name, async () => {
      const miner = await loadMinerWithStubs(options);
      miner.messageHandler({ type: "error", thread_id: 0, value: { message: "worker exited", fatal: true }});
      assert.equal(miner.process.exitCode, 1);
      await new Promise((resolve) => setImmediate(resolve));
      await new Promise((resolve) => setImmediate(resolve));
      assert.deepEqual(miner.exitCodes, []);
    });
  }

  test("ordinary native worker errors remain recoverable", async () => {
    const miner = await loadMinerWithStubs();
    miner.messageHandler({ type: "error", thread_id: 0, value: { message: "transient" }});
    assert.equal(miner.process.exitCode, null);
    assert.equal(miner.loggedErrors.at(-1), 'Compute core error: "transient"');
  });

  test("duplicate worker jobs remain ignored even when marked fatal", async () => {
    const miner = await loadMinerWithStubs();
    const errorCount = miner.loggedErrors.length;
    miner.messageHandler({ type: "error", thread_id: 0, value: { message: "Ignore duplicate job", fatal: true }});
    assert.equal(miner.process.exitCode, null);
    assert.equal(miner.loggedErrors.length, errorCount);
  });

  // Dispatch a pool job as the active pool's current job, as pool.js does.
  /** @param {StubMiner} miner @param {PoolJob} [poolJob] */
  function startLiveJob(miner, poolJob = { algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "live" }) {
    requirePool(miner, miner.global.opt.pool_ids.active).last_job = poolJob;
    return miner.getSetJob()(poolJob);
  }
  /** @param {StubMiner} miner @param {LiveNativeJob} job @param {number} thread_id @param {string} nonce */
  function reportProgress(miner, job, thread_id, nonce) {
    miner.messageHandler({ type: "last_nonce", thread_id, value: {
      pool_id: String(job.pool_id), job_id: String(job.job_id), job_token: job.job_token, nonce,
    }});
  }
  /** @param {StubMiner} miner @param {number} delay */
  async function fireRestart(miner, delay) {
    const timer = miner.timers.find((candidate) => candidate.delay === delay && !candidate.cleared);
    assert.ok(timer, `no pending ${delay} ms restart`);
    timer.callback();
    for (let i = 0; i < 5; ++i) { await new Promise((resolve) => setImmediate(resolve)); }
  }
  const deviceFailure = { type: "error", thread_id: 0, value: {
    message: "Compute function exception: level_zero backend failed with error: 39", device_failed: true,
  }};

  test("a device failure restarts the workers and resends the live job", async () => {
    const miner = await loadMinerWithStubs();
    // Without a live job (a benchmark or test owns the workers) a device failure is only logged.
    miner.messageHandler(deviceFailure);
    assert.equal(miner.timers.some(({ delay }) => delay === 5000), false);
    const job = startLiveJob(miner);
    const recreated = miner.recreatedThreadCount();
    const closes = miner.workerCloseDeadlines.length;

    miner.messageHandler(deviceFailure);
    assert.match(miner.loggedErrors.at(-1) || "",
      /^Compute core error: ".*error: 39"; restarting compute workers in 5 s \(attempt 1 of 3\)$/);
    // Errors from the failed generation before its replacement neither count nor schedule another restart.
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

  test("a restarted job resumes past every nonce its workers reported", async () => {
    const miner = await loadMinerWithStubs();
    const job = startLiveJob(miner, {
      algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "live", nonce: "00000010",
    });
    // Each worker reports its next unsearched nonce: on the device failure, then again when it is closed.
    reportProgress(miner, job, 0, "00000047");
    miner.messageHandler(deviceFailure);
    reportProgress(miner, job, 1, "00000052");
    reportProgress(miner, job, 0, "00000047");
    await fireRestart(miner, 5000);

    const resent = requireJobMessage(miner.sentMessages.at(-1));
    assert.equal(resent.nonce, "00000052");
    assert.ok(BigInt("0x" + resent.nonce) > BigInt("0x" + job.nonce));
  });

  test("a restart after the pool lost its job still starts fresh workers", async () => {
    const miner = await loadMinerWithStubs();
    startLiveJob(miner);
    const recreated = miner.recreatedThreadCount();
    miner.messageHandler(deviceFailure);
    // The pool is lost during the backoff: pool.js pauses the workers and drops the pool's job.
    requirePool(miner, miner.global.opt.pool_ids.active).last_job = null;
    const sent = miner.sentMessages.length;
    await fireRestart(miner, 5000);
    assert.equal(miner.recreatedThreadCount(), recreated + 1);
    assert.equal(miner.sentMessages.length, sent);
    // The pool's next job for the same algorithm starts no workers of its own, so it needs the restarted ones.
    startLiveJob(miner, { algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "reconnected" });
    assert.equal(miner.recreatedThreadCount(), recreated + 1);
    assert.equal(requireJobMessage(miner.sentMessages.at(-1))["job_id"], "reconnected");
    assert.deepEqual(miner.exitCodes, []);
  });

  test("a restarted PearlHash job never restarts at its first seed", async () => {
    /** @param {string[]} extensions */
    const pearlMiner = async (extensions) => {
      const miner = await loadMinerWithStubs();
      miner.global.opt.job.algo = "pearlhash";
      miner.global.opt.job.dev = "cpu";
      miner.global.opt.algo_params["pearlhash"] = { dev: "cpu", perf: 1, backend: "auto", tuning: {}};
      requirePool(miner, miner.global.opt.pool_ids.active)["extensions"] = extensions;
      return miner;
    };
    const work = { algo: "pearlhash", blob_hex: "00".repeat(76), difficulty: 1, job_id: "pearl", nonce_stride: 256,
      nonce_slot: 7 };

    // With negotiated seed splitting the restart resumes at the reported seed, inside the same partition.
    const split = await pearlMiner([ "mo-native", "pearl-seed-split" ]);
    const splitJob = startLiveJob(split, { ...work });
    const progress = Number.parseInt(String(splitJob.nonce), 16) + 3 * 256;
    reportProgress(split, splitJob, 0, progress.toString(16).padStart(16, "0"));
    split.messageHandler(deviceFailure);
    await fireRestart(split, 5000);
    assert.equal(Number.parseInt(String(requireJobMessage(split.sentMessages.at(-1)).nonce), 16), progress);

    // Without it, seeds are random and unpartitioned: the restart takes a fresh random seed, not the job's first one.
    const direct = await pearlMiner([]);
    const directJob = startLiveJob(direct, { ...work });
    reportProgress(direct, directJob, 0, (Number.parseInt(String(directJob.nonce), 16) + 2).toString(16));
    direct.messageHandler(deviceFailure);
    await fireRestart(direct, 5000);
    const restarted = requireJobMessage(direct.sentMessages.at(-1));
    assert.match(String(restarted.nonce), /^[0-9a-f]{8}$/);
    assert.notEqual(restarted.nonce, directJob.nonce);
  });

  test("repeated device failures back off and then exit non-zero", async () => {
    const miner = await loadMinerWithStubs();
    startLiveJob(miner);
    for (const [ index, delay ] of [ 5000, 30000, 120000 ].entries()) {
      miner.messageHandler(deviceFailure);
      assert.match(miner.loggedErrors.at(-1) || "",
        new RegExp(`restarting compute workers in ${delay / 1000} s \\(attempt ${index + 1} of 3\\)$`));
      // A zero rate is not a successful hash.
      miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "0" }});
      await fireRestart(miner, delay);
      assert.equal(miner.process.exitCode, null);
    }
    miner.messageHandler(deviceFailure);
    assert.match(miner.loggedErrors.at(-1) || "",
      /workers failed 4 times without a hash, exiting for a service restart$/);
    assert.equal(miner.process.exitCode, 1);
  });

  // Drive the worker watchdog on a mocked monotonic clock (the wall clock stays real, so a watchdog that read it would
  // never see silence): check() runs its pending 20 s timer, advance() moves the time as well.
  /** @param {import("node:test").TestContext} t */
  function watchdogClock(t) {
    const clock = { now: 1_000_000 };
    t.mock.method(performance, "now", () => clock.now);
    const fired = new Set();
    /** @param {StubMiner} miner */
    const check = (miner) => {
      const timer = miner.timers.find((candidate) => candidate.delay === 20_000 && !fired.has(candidate) &&
        !candidate.cleared);
      assert.ok(timer, "no pending worker watchdog");
      fired.add(timer);
      timer.callback();
    };
    /** @param {StubMiner} miner @param {number} ms */
    const advance = (miner, ms) => {
      for (let elapsed = 0; elapsed < ms; elapsed += 20_000) {
        clock.now += 20_000;
        check(miner);
      }
    };
    return { clock, check, advance };
  }
  const hashrateReport = { type: "hashrate", thread_id: 0, value: { hashrate: "100" }};
  /** @param {StubMiner} miner */
  const restartScheduled = (miner) => miner.timers.some(({ delay }) => delay === 5000);

  test("a worker silent on a live job restarts once; a reporting worker never does", async (t) => {
    const { clock, check, advance } = watchdogClock(t);
    // A worker that reported (its first hashrate a minute after the job starts) is restarted after five silent minutes.
    const silent = await loadMinerWithStubs();
    startLiveJob(silent);
    advance(silent, 60_000);
    silent.messageHandler(hashrateReport);
    advance(silent, 5 * 60_000);
    assert.equal(restartScheduled(silent), false);
    advance(silent, 40_000);
    assert.match(silent.loggedErrors.at(-1) || "",
      /^Compute worker 0 sent nothing for 3[0-9]{2} s; restarting compute workers in 5 s \(attempt 1 of 3\)$/);
    assert.equal(silent.timers.filter(({ delay }) => delay === 5000).length, 1);
    advance(silent, 60_000);
    assert.equal(silent.timers.filter(({ delay }) => delay === 5000).length, 1);

    // Reports seconds apart do not shorten the limit: a share right before the minute report is followed by a full
    // minute of silence (the next report is due a minute plus one batch later) on a healthy worker.
    const busy = await loadMinerWithStubs();
    const job = startLiveJob(busy);
    advance(busy, 60_000);
    reportProgress(busy, job, 0, "00000001");
    clock.now += 1_000;
    busy.messageHandler(hashrateReport);
    clock.now += 60_500;
    check(busy);
    advance(busy, 220_000);
    assert.equal(restartScheduled(busy), false);
    advance(busy, 40_000);
    assert.match(busy.loggedErrors.at(-1) || "", /^Compute worker 0 sent nothing for 3[0-9]{2} s; restarting/);

    const slow = await loadMinerWithStubs();
    startLiveJob(slow);
    for (let minute = 0; minute < 30; ++minute) {
      advance(slow, 60_000);
      slow.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "1" }});
    }
    assert.equal(restartScheduled(slow), false);
    assert.equal(slow.process.exitCode, null);
  });

  test("fresh workers get their first-report time and paused workers are never restarted", async (t) => {
    const { advance } = watchdogClock(t);
    // An algorithm switch starts fresh workers. They cannot report a hashrate in their first minute, and the previous
    // workers' last report does not count against them.
    const switched = await loadMinerWithStubs();
    startLiveJob(switched);
    advance(switched, 60_000);
    switched.messageHandler(hashrateReport);
    advance(switched, 4 * 60_000);
    const recreated = switched.recreatedThreadCount();
    startLiveJob(switched, { algo: "cn/1", blob_hex: "00".repeat(43), difficulty: 1, job_id: "switched" });
    assert.equal(switched.recreatedThreadCount(), recreated + 1);
    advance(switched, 10 * 60_000);
    assert.equal(restartScheduled(switched), false);
    advance(switched, 60_000);
    assert.match(switched.loggedErrors.at(-1) || "", /^Compute worker 0 sent nothing for 6[0-9]{2} s; restarting/);

    // A lost pool pauses the workers and pool.js drops its job. Their silence is no device failure: a restart would
    // close them with no job to resume. The pool's next job reaches the same workers, which are then watched again;
    // a worker that had reported keeps the five-minute limit (it may have hung before the pause).
    const paused = await loadMinerWithStubs();
    startLiveJob(paused);
    advance(paused, 60_000);
    paused.messageHandler(hashrateReport);
    requirePool(paused, paused.global.opt.pool_ids.active).last_job = null;
    const closes = paused.workerCloseDeadlines.length;
    advance(paused, 30 * 60_000);
    assert.equal(restartScheduled(paused), false);
    startLiveJob(paused, { algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "reconnected" });
    assert.equal(paused.sentMessages.at(-1)?.type, "job");
    assert.equal(paused.workerCloseDeadlines.length, closes);
    advance(paused, 5 * 60_000);
    assert.equal(restartScheduled(paused), false);
    advance(paused, 40_000);
    assert.match(paused.loggedErrors.at(-1) || "", /^Compute worker 0 sent nothing for 3[0-9]{2} s; restarting/);
  });

  test("a worker idle on a PearlHash V4 job without an FP8 route is not silent", async (t) => {
    const { advance } = watchdogClock(t);
    const miner = await loadMinerWithStubs();
    const header = "00".repeat(76);
    startLiveJob(miner, { algo: "pearlhash", blob: header + "00".repeat(108), job_id: "v4", pearlhash_cert_version: 4,
      pearlhash_base_target: "1" });
    miner.messageHandler({ type: "error", thread_id: 0, value: {
      message: "Compute function exception: PearlHash V4 unsupported: no bit-exact FP8 route", device_failed: true,
    }});
    advance(miner, 30 * 60_000);
    assert.equal(restartScheduled(miner), false);
    // The next V3 job is watched again from its start, with the first-report time.
    startLiveJob(miner, { algo: "pearlhash", blob: header, job_id: "v3", pearlhash_base_target: "1" });
    advance(miner, 10 * 60_000);
    assert.equal(restartScheduled(miner), false);
    advance(miner, 60_000);
    assert.match(miner.loggedErrors.at(-1) || "", /^Compute worker 0 sent nothing for 6[0-9]{2} s; restarting/);
  });

  test("a PearlHash V4 hashrate line names the V4 shape, not the V3 device tuning", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "x~pearlhash", "--bench_algo_params", "0" ],
      algoParams: { pearlhash: "gpu1*[m=131072;n=524288;k=8192;rank=128]" },
    });
    startLiveJob(miner, { algo: "pearlhash", blob: "00".repeat(184), job_id: "v4", pearlhash_cert_version: 4,
      pearlhash_base_target: "1" });
    miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "1000" }});
    assert.ok(miner.loggedMessages.some((line) =>
      line.startsWith("Algo pearlhash (gpu1*[m=4096;n=589824;k=6144;rank=32]:")), miner.loggedMessages.join("\n"));
  });

  test("the last report of a startup benchmark does not count for the live job on the same workers", async (t) => {
    const { clock, advance } = watchdogClock(t);
    const miner = await loadMinerWithStubs({ algoParams: { kawpow: "gpu1" }, waitForMessageType: "bench" });
    assert.equal(miner.sentMessages.at(-1)?.type, "bench");
    advance(miner, 40_000);
    // The benchmark's hashrate report ends it; the pool's first job reaches its workers two seconds later and gets the
    // first-report time, which covers building the live epoch's DAG.
    const recreated = miner.recreatedThreadCount();
    miner.messageHandler(hashrateReport);
    for (let i = 0; i < 10; ++i) { await new Promise((resolve) => setImmediate(resolve)); }
    clock.now += 2_000;
    startLiveJob(miner, { algo: "kawpow", blob: "00".repeat(32), difficulty: 1, job_id: "live", height: 4_000_000 });
    assert.equal(miner.sentMessages.at(-1)?.type, "job");
    assert.equal(miner.recreatedThreadCount(), recreated);
    advance(miner, 10 * 60_000);
    assert.equal(restartScheduled(miner), false);
    advance(miner, 60_000);
    assert.match(miner.loggedErrors.at(-1) || "", /^Compute worker 0 sent nothing for 6[0-9]{2} s; restarting/);
  });

  test("a successful hash resets the device failure count", async () => {
    const miner = await loadMinerWithStubs();
    startLiveJob(miner);
    for (let round = 0; round < 5; ++round) {
      miner.messageHandler(deviceFailure);
      assert.match(miner.loggedErrors.at(-1) || "", /restarting compute workers in 5 s \(attempt 1 of 3\)$/);
      await fireRestart(miner, 5000);
      miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "100" }});
    }
    assert.equal(miner.process.exitCode, null);
  });

  test("fatal first-run benchmark records zero and starts the next algorithm", async () => {
    const miner = await loadMinerWithStubs({
      algoParams: { etchash: "gpu1", kawpow: "gpu1" },
      waitForMessageType: "bench",
    });
    assert.equal(requireJobMessage(miner.sentMessages[0]).algo, "etchash");

    miner.messageHandler({ type: "error", thread_id: 0, value: { message: "worker exited", fatal: true }});

    assert.equal(requireAlgoParam(miner, "etchash").perf, 0);
    assert.equal(requireJobMessage(miner.sentMessages[1]).algo, "kawpow");
    assert.equal(miner.process.exitCode, null);
  });
});

/** @param {HarnessTimer | undefined} timer */
function requireTimer(timer) {
  assert.ok(timer);
  return timer;
}

function benchmarkHarness(graceful = true, missingGpu = false, runNodeResult = {}) {
  /** @type {HarnessChild[]} */
  const children = [];
  /** @type {Array<HarnessEnv | undefined>} */
  const envs = [];
  /** @type {HarnessTimer[]} */
  const timers = [];
  /** @param {() => void} callback @param {number} delay @returns {HarnessTimer} */
  const schedule = (callback, delay) => {
    const timer = { callback, delay, cleared: false, unref: noOp };
    timers.push(timer);
    return timer;
  };
  /** @param {HarnessTimer} timer */
  const cancel = (timer) => { timer.cleared = true; };
  const execution = makeMinerExecution({
    compilerPolicy: { parseReportedAlgoParam: () => ({}) },
    getAutoAlgoParams: async () => ({}),
    runNode: async (_args) => ({ code: null, signal: null, error: null, stdout: "", stderr: "", ...runNodeResult }),
    formatFailure: (title, _args, result) =>
      `${title}: ${result.error?.message || result.signal || `exit ${result.code}`}`,
    emitGitHubError: noOp,
    isMissingGpuOutput: () => missingGpu,
    spawnMiner: (_args, env) => {
      const child = Object.assign(new EventEmitter(), {
        stdin: new PassThrough(),
        stdout: new PassThrough(),
        stderr: new PassThrough(),
      });
      if (graceful) { child.stdin.on("data", () => setImmediate(() => child.emit("close", 0, null))); }
      children.push(child);
      envs.push(env);
      return child;
    },
    appendOutput: (result, stream, chunk) => {
      result[stream] = (result[stream] + chunk.toString()).slice(-1024 * 1024);
    },
    createRunResult: () => ({ code: null, signal: null, error: null, stdout: "", stderr: "" }),
    killProcessTree: (child, signal) => {
      if (!signal) { setImmediate(() => child.emit("close", null, "SIGKILL")); }
      return true;
    },
    medianHashrate: (samples) => {
      const value = [ ...samples ].sort((a, b) => a - b)[Math.floor(samples.length / 2)];
      return value;
    },
    hashrateUnitMultipliers: { "H/s": 1 },
    escapeRegExp: (value) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"),
    parseFormattedHashrate: (value, unit) => unit === "H/s" ? Number(value) : Number.NaN,
    setTimeout: schedule,
    clearTimeout: cancel,
  });
  return { children, envs, execution, timers };
}

describe("Native PearlHash verification evidence", () => {
  test("native Pearl GPU tests require checksum and exact-winner jackpot evidence", async () => {
    const definition = { name: "pearl", gpu: true, expected: "ok", job: { algo: "pearlhash", dev: "gpu1" }};
    for (const backend of [ undefined, "auto", "native", "sycl-native" ]) {
      for (const marker of [ "", "PEARLHASH_TEST search_checksum_match=false",
        "PEARLHASH_TEST search_checksum_match=true", "PEARLHASH_TEST jackpot_match=true",
        "PEARLHASH_TEST search_checksum_match=true\nPEARLHASH_TEST jackpot_match=false" ]) {
        const harness = benchmarkHarness(true, false, { code: 0, stdout: `PASSED\n${marker}` });
        const selected = backend === undefined ? definition : { ...definition, job: { ...definition.job, backend }};
        await assert.rejects(harness.execution.runMinerTest(selected), /did not report a clean pass/);
      }
      const harness = benchmarkHarness(true, false, {
        code: 0, stdout: "PASSED\nPEARLHASH_TEST search_checksum_match=true\nPEARLHASH_TEST jackpot_match=true",
      });
      const selected = backend === undefined ? definition : { ...definition, job: { ...definition.job, backend }};
      await harness.execution.runMinerTest(selected);
    }
  });

  test("checksum marker remains optional for CPU, portable Pearl, and non-Pearl tests", async () => {
    for (const definition of [
      { name: "cpu pearl", gpu: false, expected: "ok", job: { algo: "pearlhash", dev: "cpu" }},
      { name: "sycl pearl", gpu: true, expected: "ok", job: { algo: "pearlhash", dev: "gpu1", backend: "sycl" }},
      { name: "opencl pearl", gpu: true, expected: "ok",
        job: { algo: "pearlhash", dev: "gpu1", backend: "sycl-opencl" }},
      { name: "other", gpu: true, expected: "ok", job: { algo: "nexapow", dev: "gpu1", backend: "native" }},
    ]) {
      const harness = benchmarkHarness(true, false, { code: 0, stdout: "PASSED" });
      await harness.execution.runMinerTest(definition);
    }
  });

  test("automatic Pearl reference fallback passes only with explicit reference and host-seed evidence", async () => {
    const definition = { name: "pearl fallback", gpu: true, expected: "ok",
      job: { algo: "pearlhash", dev: "gpu1", backend: "auto" }};
    const seeds = "PEARLHASH_TEST search=sycl cert_version=3 host_seeds_match=true";
    const reference = "PEARLHASH_TEST reference_search=true";
    for (const markers of [ "", seeds, reference, `${seeds}\n${reference.replace("true", "false")}`,
      `${seeds.replace("true", "false")}\n${reference}` ]) {
      const harness = benchmarkHarness(true, false, { code: 0, stdout: `PASSED\n${markers}` });
      await assert.rejects(harness.execution.runMinerTest(definition), /did not report a clean pass/);
    }
    const harness = benchmarkHarness(true, false, { code: 0, stdout: `PASSED\n${seeds}`, stderr: reference });
    await harness.execution.runMinerTest(definition);
  });
});

/** @param {ReturnType<typeof benchmarkHarness>} harness @param {number} [index]
 * @returns {Promise<HarnessChild>} */
async function benchChild(harness, index = 0) {
  while (!harness.children[index]) { await new Promise((resolve) => setImmediate(resolve)); }
  const child = harness.children[index];
  assert.ok(child);
  return child;
}

describe("Hashrate backend labels", () => {
  for (const { dev, backend, label } of [
    { dev: "cpu", backend: "auto", label: "cpu" },
    { dev: "cpu*8", backend: "auto", label: "cpu*8" },
    { dev: "cpu*8", backend: "sycl", label: "cpu*8" },
    { dev: "cpu*8^2", backend: "auto", label: "cpu*8^2" },
    { dev: "cpu*8,cpu*4", backend: "auto", label: "cpu*8,cpu*4" },
    { dev: "cpu1", backend: "sycl-opencl", label: "cpu1:sycl-opencl" },
    { dev: "cpu1", backend: "auto", label: "cpu1:auto[sycl-opencl]" },
    { dev: "cpu*2,cpu1", backend: "sycl-opencl", label: "cpu*2,cpu1:sycl-opencl" },
    { dev: "gpu1*[intensity=8]", backend: "auto", label: "gpu1*[intensity=8]:auto[sycl-opencl]" },
    { dev: "gpu1*[intensity=8]", backend: "sycl", label: "gpu1*[intensity=8]:sycl" },
  ]) {
    test(`${dev} with ${backend} reports ${label}`, async () => {
      const algo = dev.startsWith("gpu") || dev.includes("cpu1") ? "cn/gpu" : "rx/0";
      const miner = await loadMinerWithStubs({
        argv: [ "node", "mom.js", "bench", algo, "--job.dev", dev, "--job.backend", backend ],
        env: { MOM_GPU_BACKEND: "intel" },
        waitForMessageType: "bench",
      });
      const job = requireJobMessage(miner.sentMessages.find((msg) => msg.type === "bench"));
      assert.equal(job.dev, dev);
      const threads = helper.get_dev_threads(dev);
      for (let thread_id = 0; thread_id < threads; ++thread_id) {
        miner.messageHandler({ type: "hashrate", thread_id, value: { hashrate: "1000" }});
      }
      assert.equal(miner.loggedErrors.length, 0);
      assert.ok(miner.loggedMessages.some((line) =>
        line.startsWith(`Algo ${algo} (${label}) hashrate: ${threads.toFixed(2)} KH/s`)));
    });
  }
});

describe("Job identity, nonce progress, and hashrate samples", () => {
  test("mine can skip algo benchmark before connecting", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "x~kawpow", "--bench_algo_params", "0" ],
      algoParams: { kawpow: "gpu1*[intensity=1]" },
    });

    assert.equal(typeof miner.getSetJob(), "function");
    assert.deepEqual(miner.sentMessages, []);
  });

  test("same-algorithm pool changes do not reuse another pool's nonce state", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    const firstPool = miner.global.opt.pool_ids.active;
    setJob({
      algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1,
      job_id: "first", nonce: "12345678", nicehash_mask: "ffffffff",
    });

    const secondPool = miner.global.opt.pools.push(mockPoolConfig()) - 1;
    miner.global.opt.pool_ids.active = secondPool;
    setJob({ algo: "cn/0", blob_hex: "11".repeat(43), difficulty: 1, job_id: "second" });

    const job = requireJobMessage(miner.sentMessages.at(-1));
    assert.notEqual(firstPool, secondPool);
    assert.equal(job.pool_id, secondPool);
    assert.equal(job.nonce, "0");
    assert.equal(job.nicehash_mask, "00000000");
  });

  test("nonce state snapshots preserve same-algorithm progress and explicit overrides", async () => {
    const miner = await loadMinerWithStubs();
    miner.global.opt.job.dev = "cpu";
    const setJob = miner.getSetJob();
    const work = { algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "same" };
    const first = setJob({ ...work, nonce: "17", nicehash_mask: "12345678" });
    const continued = setJob(work);
    assert.equal(continued.nonce, first.nonce);
    assert.equal(continued.nicehash_mask, first.nicehash_mask);
    assert.notEqual(continued.job_token, first.job_token);
    const zero = setJob({ ...work, nonce: 0 });
    assert.equal(zero.nonce, 0);
    assert.equal(zero.nicehash_mask, first.nicehash_mask);
    const overridden = setJob({ ...work, nonce: "23", nicehash_mask: "00000000" });
    assert.equal(overridden.nonce, "23");
    assert.equal(overridden.nicehash_mask, "00000000");
    const switched = setJob({ ...work, algo: "kawpow", blob_hex: "00".repeat(40), noncebytes: 8 });
    assert.equal(switched.nonce, "0");
    assert.equal(switched.nicehash_mask, "00".repeat(8));
    const restored = setJob(work);
    assert.equal(restored.nonce, "0");
    assert.equal(restored.nicehash_mask, "00000000");
  });

  test("NiceHash defaults protect trailing generic four-byte nonce slots", async () => {
    for (const { algo, blob_hex, noncebytes, nonceoffset, expected } of [
      { algo: "cn/0", blob_hex: "00".repeat(43), noncebytes: 4, nonceoffset: 39, expected: "000000ff" },
      { algo: "cn/0", blob_hex: "00".repeat(43), noncebytes: 8, nonceoffset: 35, expected: "ff00000000000000" },
      { algo: "c29", blob_hex: "00".repeat(43), noncebytes: 4, nonceoffset: 39, expected: "ff000000" },
      { algo: "verthash", blob_hex: "00".repeat(80), noncebytes: 4, nonceoffset: 76, expected: "ff000000" },
    ]) {
      const miner = await loadMinerWithStubs();
      const poolConfig = miner.global.opt.pools[0];
      poolConfig.is_nicehash = true;
      miner.global.opt.job.dev = "cpu";
      const job = miner.getSetJob()({ algo, blob_hex, noncebytes, nonceoffset, difficulty: 1, job_id: algo });
      assert.equal(job.nicehash_mask, expected, algo);
    }

    const prefixed = await loadMinerWithStubs();
    prefixed.global.opt.pools[0].is_nicehash = true;
    prefixed.global.opt.job.dev = "cpu";
    const prefixedJob = prefixed.getSetJob()({
      algo: "cn/0", blob_hex: "00".repeat(43), noncebytes: 4, nonceoffset: 39,
      xn: "ab", difficulty: 1, job_id: "prefixed",
    });
    assert.equal(prefixedJob.nicehash_mask, "ff000000");

    const explicit = await loadMinerWithStubs();
    explicit.global.opt.pools[0].is_nicehash = true;
    explicit.global.opt.job.dev = "cpu";
    const explicitJob = explicit.getSetJob()({
      algo: "cn/0", blob_hex: "00".repeat(43), noncebytes: 4, nonceoffset: 39,
      nicehash_mask: "12345678", difficulty: 1, job_id: "explicit",
    });
    assert.equal(explicitJob.nicehash_mask, "12345678");
  });

  test("prefixed pool jobs retain valid saved progress across a pause without reusing replaced jobs", async () => {
    for (const noncebytes of [ 4, 8 ]) {
      const miner = await loadMinerWithStubs();
      const setJob = miner.getSetJob();
      const poolConfig = miner.global.opt.pools[0];
      const fields = { algo: "cn/0", blob_hex: "00".repeat(noncebytes), noncebytes,
        nonceoffset: 0, xn: "a1", difficulty: 1, job_id: "same" };
      const previous = { ...fields };
      const initial = setJob(previous);
      poolConfig.last_job = previous;
      miner.global.opt.pool_ids.active = 1;
      const saved = "a1" + "00".repeat(noncebytes - 2) + "17";
      const progress = (/** @type {string} */ nonce, job_token = initial.job_token) => miner.messageHandler({
        type: "last_nonce", thread_id: 0,
        value: { pool_id: "0", job_id: "same", job_token, nonce },
      });
      progress(saved);
      for (const nonce of [ "a2" + "ff".repeat(noncebytes - 1), "1" + "00".repeat(noncebytes), "xyz" ]) {
        progress(nonce);
        assert.equal(poolConfig.last_job.nonce, saved);
      }
      miner.global.opt.pool_ids.active = 0;
      const resumed = setJob(previous);
      assert.equal(resumed.nonce, saved);
      assert.equal(resumed.nicehash_mask, initial.nicehash_mask);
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
    }
  });

  test("C29 prefix jobs reseed free nonce bytes after an algorithm switch", async (t) => {
    const seededSuffixes = [ "801122334455", "fedcba987654" ];
    let randomCalls = 0;
    t.mock.method(crypto, "randomBytes", (/** @type {number} */ length) => {
      const suffix = seededSuffixes[randomCalls++];
      assert.ok(suffix);
      assert.equal(suffix.length, length * 2);
      return Buffer.from(suffix, "hex");
    });

    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    const shared = { blob_hex: "00".repeat(40), noncebytes: 8, nonceoffset: 0, xn: "a1b2", difficulty: 1 };
    const first = setJob({ ...shared, algo: "c29", job_id: "c29-first" });
    const switched = setJob({ ...shared, algo: "kawpow", nonceoffset: 32, job_id: "kawpow" });
    const second = setJob({ ...shared, algo: "c29", job_id: "c29-second" });

    assert.equal(randomCalls, 2);
    assert.equal(first.blob_hex, shared.blob_hex);
    assert.equal(switched.blob_hex, shared.blob_hex);
    assert.equal(second.blob_hex, shared.blob_hex);
    assert.notEqual(first.job_id, switched.job_id);
    assert.notEqual(switched.job_id, second.job_id);
    assert.equal(first.nonce, "a1b2001122334455");
    assert.equal(switched.nonce, "a1b2000000000000");
    assert.equal(second.nonce, "a1b27edcba987654");
    assert.equal(first.nonceoffset, 0);
    assert.equal(switched.nonceoffset, 32);
    assert.equal(second.nonceoffset, 0);
    assert.notEqual(first.nonce, second.nonce);
    assert.equal(first.nicehash_mask, "ffff000000000000");
    assert.equal(switched.nicehash_mask, first.nicehash_mask);
    assert.equal(second.nicehash_mask, first.nicehash_mask);
  });

  test("C29 prefix jobs preserve explicit nonce progress without randomizing", async (t) => {
    let randomCalls = 0;
    t.mock.method(crypto, "randomBytes", () => {
      ++randomCalls;
      return Buffer.alloc(6, 0xff);
    });

    const miner = await loadMinerWithStubs();
    const nonce = "a1b2ffeeddccbbaa";
    const job = miner.getSetJob()({
      algo: "c29", blob_hex: "00".repeat(40), noncebytes: 8, nonceoffset: 0,
      xn: "a1b2", nonce, difficulty: 1, job_id: "saved",
    });

    assert.equal(job.nonce, nonce);
    assert.equal(job.nicehash_mask, "ffff000000000000");
    assert.equal(randomCalls, 0);
  });

  test("C29 all-prefix nonce jobs do not request a random suffix", async (t) => {
    let randomCalls = 0;
    t.mock.method(crypto, "randomBytes", () => {
      ++randomCalls;
      return Buffer.alloc(1, 0xff);
    });

    const miner = await loadMinerWithStubs();
    const job = miner.getSetJob()({
      algo: "c29", blob_hex: "00".repeat(40), noncebytes: 8, nonceoffset: 0,
      xn: "a1b2c3d4e5f60708", difficulty: 1, job_id: "all-prefix",
    });

    assert.equal(job.nonce, "a1b2c3d4e5f60708");
    assert.equal(job.nicehash_mask, "ffffffffffffffff");
    assert.equal(randomCalls, 0);
  });

  test("saved progress never moves backwards from a numeric nonce", async () => {
    const miner = await loadMinerWithStubs();
    const job = { algo: "cn/0", blob_hex: "00".repeat(43), nonce: 0x20, xn: "00", difficulty: 1, job_id: "numeric" };
    const nativeJob = miner.getSetJob()(job);
    const poolConfig = miner.global.opt.pools[0];
    poolConfig.last_job = job;
    miner.global.opt.pool_ids.active = 1;
    for (const nonce of [ "10", "20", "100000000" ]) {
      miner.messageHandler({ type: "last_nonce", thread_id: 0, value: {
        pool_id: "0", job_id: "numeric", job_token: nativeJob.job_token, nonce,
      }});
      assert.equal(poolConfig.last_job.nonce, 0x20);
    }
  });

  test("hashrate aggregation drops partial samples when the worker shape changes", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--bench_algo_params", "0" ],
      algoParams: { "cn/0": "cpu,cpu" },
    });
    const setJob = miner.getSetJob();
    setJob({ algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "wide" });
    miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "100" }});

    const params = miner.global.opt.algo_params["cn/0"];
    assert.ok(params);
    params.dev = "cpu";
    setJob({ algo: "cn/0", blob_hex: "11".repeat(43), difficulty: 1, job_id: "narrow" });
    miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "1" }});

    assert.match(miner.loggedMessages.at(-1) || "", /hashrate: 1\.00 H\/s/);
  });

  test("hashrate aggregation drops partial samples when the live job token changes", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--bench_algo_params", "0" ],
      algoParams: { "cn/0": "cpu,cpu" },
    });
    const setJob = miner.getSetJob();
    const first = setJob({ algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "same" });
    assert.ok(first);
    miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "100" }});
    const logCount = miner.loggedMessages.length;

    const second = setJob({ algo: "cn/0", blob_hex: "11".repeat(43), difficulty: 1, job_id: "same" });
    assert.ok(second);
    assert.notEqual(first["job_token"], second["job_token"]);
    miner.messageHandler({ type: "hashrate", thread_id: 1, value: { hashrate: "20" }});
    assert.equal(miner.loggedMessages.length, logCount);
    miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "1" }});

    assert.match(miner.loggedMessages.at(-1) || "", /hashrate: 21\.00 H\/s/);
  });

  test("pool job identifiers retain their wire type", async () => {
    const miner = await loadMinerWithStubs();
    miner.getSetJob()({ algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: 17 });

    assert.equal(requireJobMessage(miner.sentMessages.at(-1)).job_id, 17);
  });

  test("live jobs carry fresh tokens even when their wire IDs repeat", async () => {
    const miner = await loadMinerWithStubs();
    /** @type {PoolJob} */
    const first = { algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "same" };
    /** @type {PoolJob} */
    const second = { algo: "cn/0", blob_hex: "11".repeat(43), difficulty: 1, job_id: "same" };
    miner.getSetJob()(first);
    const firstMessage = requireJobMessage(miner.sentMessages.at(-1));
    miner.getSetJob()(second);
    const secondMessage = requireJobMessage(miner.sentMessages.at(-1));

    assert.match(first.job_token || "", /^\d+$/);
    assert.match(second.job_token || "", /^\d+$/);
    assert.equal(firstMessage["job_token"], first.job_token);
    assert.equal(secondMessage["job_token"], second.job_token);
    assert.notEqual(first.job_token, second.job_token);
  });

  test("worker result pool writes use numeric pool IDs", async () => {
    const miner = await loadMinerWithStubs();
    const result = {
      pool_id: "0", worker_id: "worker", job_id: "job", job_token: "token",
      nonce: "00000001", hash: "00".repeat(32),
    };
    miner.global.opt.pools[0].last_job = { job_id: "job", job_token: "token" };

    miner.messageHandler({ thread_id: 0, type: "result", value: result });

    assert.equal(result.pool_id, "0");
    assert.equal(miner.poolWrites.length, 1);
    assert.equal(miner.poolWrites[0]?.pool_id, 0);
  });

  test("legacy compact-target jobs reject positive fractional difficulty", async () => {
    const miner = await loadMinerWithStubs();
    assert.throws(() => miner.getSetJob()({
      algo: "cn/0", blob: "00".repeat(43), difficulty: 1.5, job_id: "fractional",
    }), /Invalid cn\/0 job difficulty/);
  });
});

describe("Fixed-algorithm and device selection", () => {
  for (const { name, options, expectedDev } of [
    { name: "omitted CPU device", options: [], expectedDev: "cpu*8^4" },
    { name: "explicit CPU device", options: [ "--job.dev", "cpu" ], expectedDev: "cpu" },
    { name: "explicit one-process CPU device", options: [ "--job.dev", "cpu^1" ], expectedDev: "cpu" },
    { name: "JSON CPU device", options: [ "--job", '{"dev":"cpu"}' ], expectedDev: "cpu" },
  ]) {
    test(`fixed-algorithm mining preserves ${name} selection`, async () => {
      const miner = await loadMinerWithStubs({
        argv: [
          "node", "mom.js", "mine", "pool.example:1", "wallet",
          "--job.algo", "rx/0", "--bench_algo_params", "0", ...options,
        ],
        algoParams: { "rx/0": "cpu*8^4" },
      });
      assert.equal(requireAlgoParam(miner, "rx/0").dev, expectedDev);
      const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
      assert.equal(requirePoolAlgoParam(donation, "rx/0").dev, expectedDev);
      const job = miner.getSetJob()({ algo: "rx/0", blob: "00".repeat(43), difficulty: 1, job_id: "cpu-selection" });
      assert.equal(job.dev, expectedDev);
      assert.equal(Object.hasOwn(job, "dev_request"), false);
    });
  }

  test("config CPU selection distinguishes omission and honors later CLI overrides", async () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "mom-device-config-"));
    const configFile = path.join(directory, "config.json");
    const previousLog = helper.log;
    helper.log = noOp;
    try {
      for (const { job, options, expectedDev } of [
        { job: { algo: "rx/0" }, options: [], expectedDev: "cpu*8^4" },
        { job: { algo: "rx/0", dev: "cpu" }, options: [], expectedDev: "cpu" },
        { job: { algo: "rx/0", dev: "cpu" }, options: [ "--job.dev", "cpu^2" ], expectedDev: "cpu^2" },
      ]) {
        fs.writeFileSync(configFile, JSON.stringify({
          pools: [{ url: "pool.example", port: 1, login: "wallet" }],
          pool_ids: { primary: 0, donate: null }, bench_algo_params: 0, job,
        }));
        const miner = await loadMinerWithStubs({
          argv: [ "node", "mom.js", "mine", configFile, ...options ],
          algoParams: { "rx/0": "cpu*8^4" },
        });
        assert.equal(requireAlgoParam(miner, "rx/0").dev, expectedDev);
      }
    } finally {
      helper.log = previousLog;
      fs.rmSync(directory, { recursive: true, force: true });
    }
  });

  test("fixed-algorithm mining honors explicit GPU selection and fills partial tuning", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "kawpow",
        "--job.dev", "gpu1*[workgroup=128]",
        "--bench_algo_params", "0",
      ],
      algoParams: { kawpow: "gpu1*[intensity=4096;workgroup=256]" },
    });

    assert.equal(requireAlgoParam(miner, "kawpow").dev, "gpu1*[intensity=4096;workgroup=128]");
  });

  test("fixed-algorithm selection narrows the benchmark before it starts", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.algo", "kawpow", "--job.dev", "gpu1" ],
      algoParams: { kawpow: "gpu1*[intensity=1]", etchash: "gpu2*[intensity=1]" },
      waitForMessageType: "bench",
    });

    assert.deepEqual(Object.keys(miner.global.opt.algo_params), [ "kawpow" ]);
    assert.equal(requireJobMessage(miner.sentMessages[0]).algo, "kawpow");
    completeOneBenchmark(miner);
    assert.equal(miner.sentMessages.filter((message) => message.type === "bench").length, 1);
  });
});

describe("Automatic mining device eligibility and tuning", () => {
  for (const { dev, expected } of [
    { dev: "gpu1", expected: { etchash: "gpu1*[intensity=64]" }},
    { dev: "cpu", expected: { "rx/0": "cpu*8^4" }},
    { dev: "cpu^2", expected: { "rx/0": "cpu*8^2" }},
    { dev: "cpu*4^2", expected: { "rx/0": "cpu*4^2" }},
    { dev: "gpu1,gpu2", expected: {
      etchash: "gpu1*[intensity=64],gpu2*[intensity=128]", "cn/gpu": "gpu2*[intensity=32]",
    }},
    { dev: "cpu,gpu1", expected: { "rx/0": "cpu*8^4", etchash: "gpu1*[intensity=64]" }},
  ]) {
    test(`automatic mining selects only discovered devices requested by ${dev}`, async () => {
      const miner = await loadMinerWithStubs({
        argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.dev", dev, "--bench_algo_params", "0" ],
        algoParams: {
          "rx/0": "cpu*8^4", etchash: "gpu1*[intensity=64],gpu2*[intensity=128]",
          "cn/gpu": "gpu2*[intensity=32]",
        },
      });
      assert.deepEqual(Object.fromEntries(Object.entries(miner.global.opt.algo_params)
        .map(([ algo, params ]) => [ algo, params.dev ])), expected);
      assert.equal(miner.global.opt.job.algo, null);
      for (const [ algo, expectedDev ] of Object.entries(expected)) {
        const job = miner.getSetJob()({ algo, blob: "00".repeat(43), difficulty: 1, job_id: algo });
        assert.equal(job.dev, expectedDev);
        assert.equal(Object.hasOwn(job, "dev_request"), false);
      }
    });
  }

  test("automatic mining without an explicit device retains unrestricted discovery", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--bench_algo_params", "0" ],
      algoParams: { "rx/0": "cpu*8^4", etchash: "gpu1*[intensity=64],gpu2*[intensity=128]" },
    });
    assert.equal(requireAlgoParam(miner, "rx/0").dev, "cpu*8^4");
    assert.equal(requireAlgoParam(miner, "etchash").dev, "gpu1*[intensity=64],gpu2*[intensity=128]");
  });

  test("an unsupported automatic device fails before benchmarking or pool connection", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.dev", "gpu2" ],
      algoParams: { "rx/0": "cpu", etchash: "gpu1*[intensity=64]" },
    });
    assert.equal(miner.process.exitCode, 1);
    assert.deepEqual(Object.keys(miner.global.opt.algo_params), []);
    assert.deepEqual(miner.sentMessages, []);
    assert.deepEqual(miner.poolConnects, []);
    assert.ok(miner.loggedErrors.some((message) =>
      message.includes("No supported algorithms for the selected mining devices")));
  });

  for (const { algo, value, field } of [
    { algo: "pearlhash", value: 256, field: "m" },
    { algo: "c29", value: 128, field: "seed_workgroup" },
    { algo: "etchash", value: 64, field: "intensity" },
  ]) {
    test(`automatic ${algo} selection preserves its primary *B tuning field`, async () => {
      const miner = await loadMinerWithStubs({
        argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet",
          "--job.dev", `gpu1*${value}`, "--bench_algo_params", "0" ],
        algoParams: { [algo]: "gpu1" },
      });
      assert.equal(requireAlgoParam(miner, algo).dev, `gpu1*[${field}=${value}]`);
      assert.equal(miner.process.exitCode, null);
    });
  }
});

describe("Automatic mining device geometry, rates, and donation", () => {
  test("automatic discovery excludes stale saved algorithms even with positive rates", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.dev", "gpu1", "--bench_algo_params", "0",
        "--new.algo_param.etchash", '{"dev":"gpu1","perf":50}',
        "--new.algo_param.kawpow", '{"dev":"gpu1","perf":100}' ],
      algoParams: { etchash: "gpu1*[intensity=64]" },
    });
    assert.deepEqual(Object.keys(miner.global.opt.algo_params), [ "etchash" ]);
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "etchash" ]);
  });

  test("automatic device narrowing invalidates cached rates and benchmarks only the selection", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.dev", "gpu1",
        "--new.algo_param.etchash", JSON.stringify({ dev: "gpu1*[intensity=64],gpu2*[intensity=128]", perf: 50 }) ],
      algoParams: { "rx/0": "cpu", etchash: "gpu1*[intensity=64],gpu2*[intensity=128]" },
      waitForMessageType: "bench",
    });
    assert.equal(requireAlgoParam(miner, "etchash").perf, null);
    const benchmark = requireJobMessage(miner.sentMessages[0]);
    assert.equal(benchmark.algo, "etchash");
    assert.equal(benchmark.dev, "gpu1*[intensity=64]");
    completeOneBenchmark(miner);
    assert.equal(miner.sentMessages.filter((message) => message.type === "bench").length, 1);
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "etchash" ]);
    assert.equal(requirePoolAlgoParam(donation, "etchash").dev, benchmark.dev);
    assert.equal(requirePoolAlgoParam(donation, "etchash").perf, 1);
  });

  test("automatic selection keeps disabled rates disabled while benchmarking enabled algorithms", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.dev", "gpu1",
        "--new.algo_param.etchash", '{"dev":"gpu1,gpu2","perf":0}' ],
      algoParams: { etchash: "gpu1*[intensity=64],gpu2*[intensity=128]", kawpow: "gpu1*[intensity=1]" },
      waitForMessageType: "bench",
    });
    assert.equal(requireAlgoParam(miner, "etchash").perf, 0);
    assert.equal(requireJobMessage(miner.sentMessages[0]).algo, "kawpow");
    completeOneBenchmark(miner);
    assert.equal(miner.sentMessages.filter((message) => message.type === "bench").length, 1);
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "kawpow" ]);
  });

  test("equivalent automatic device syntax retains measured rates and backend tuning", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.dev", "GPU1^1",
        "--new.algo_param.etchash", JSON.stringify({
          dev: "gpu1*[intensity=64]", perf: 50, backend: "auto", tuning: { dag_workgroup: 128 },
        }) ],
      algoParams: { etchash: "gpu1*[intensity=64;dag_workgroup=128]" },
    });
    assert.equal(requireAlgoParam(miner, "etchash").perf, 50);
    assert.equal(requireAlgoParam(miner, "etchash").backend, "auto");
    assert.deepEqual(requireAlgoParam(miner, "etchash").tuning, { dag_workgroup: 128 });
    assert.deepEqual(miner.sentMessages, []);
    assert.equal(requirePoolAlgoParam(requirePool(miner, miner.global.opt.pool_ids.donate), "etchash").perf, 50);
  });

  test("explicit automatic tuning overrides discovery and invalidates its measured rate", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.dev", "gpu1*[dag_workgroup=64]", "--bench_algo_params", "0",
        "--new.algo_param.etchash", '{"dev":"gpu1","perf":50}' ],
      algoParams: { etchash: "gpu1*[intensity=64;dag_workgroup=128]" },
    });
    assert.equal(requireAlgoParam(miner, "etchash").dev, "gpu1*[intensity=64;dag_workgroup=64]");
    assert.equal(requireAlgoParam(miner, "etchash").perf, null);
    assert.equal(miner.global.opt.pool_ids.donate, null);
  });

  test("automatic multi-device process budgets cannot widen mining or donation", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.dev", "gpu1^2,gpu2^1",
        "--new.algo_param.etchash", '{"dev":"gpu1^4,gpu2^3","perf":50}' ],
      algoParams: { etchash: "gpu1*[intensity=64],gpu2*[intensity=128]" },
      waitForMessageType: "bench",
    });
    assert.equal(requireAlgoParam(miner, "etchash").dev, "gpu1*[intensity=64]^2,gpu2*[intensity=128]");
    assert.equal(requireAlgoParam(miner, "etchash").perf, null);
    for (let thread_id = 0; thread_id < 3; ++thread_id) {
      miner.messageHandler({ type: "hashrate", thread_id, value: { hashrate: "1" }});
    }
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.equal(requirePoolAlgoParam(donation, "etchash").dev, "gpu1*[intensity=64]^2,gpu2*[intensity=128]");
  });

  test("bare automatic GPU selection retains heuristic worker geometry for mining and donation", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.dev", "gpu1", "--bench_algo_params", "0",
        "--new.algo_param.etchash", '{"dev":"gpu1*[intensity=64],gpu1*[intensity=128]","perf":50}' ],
      algoParams: { etchash: "gpu1*[intensity=64],gpu1*[intensity=128]" },
    });
    const expected = "gpu1*[intensity=64],gpu1*[intensity=128]";
    assert.equal(requireAlgoParam(miner, "etchash").dev, expected);
    assert.equal(requireAlgoParam(miner, "etchash").perf, 50);
    assert.equal(requirePoolAlgoParam(requirePool(miner, miner.global.opt.pool_ids.donate), "etchash").dev, expected);
  });

  test("unsupported algorithm-specific automatic tuning fails cleanly before any dispatch", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.dev", "gpu1*2", "--bench_algo_params", "0" ],
      algoParams: { c30: "gpu1*[intensity=1]", kawpow: "gpu1*[intensity=64]" },
    });
    assert.equal(miner.process.exitCode, 1);
    assert.deepEqual(miner.sentMessages, []);
    assert.deepEqual(miner.poolConnects, []);
    assert.ok(miner.loggedErrors.some((message) =>
      message.includes("Selected device tuning is not supported for c30")));
  });

  test("switching away from a cached device uses the newly selected GPU discovery geometry", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.dev", "gpu2", "--bench_algo_params", "0",
        "--new.algo_param.etchash", '{"dev":"gpu1","perf":50}' ],
      algoParams: { etchash: "gpu1*[intensity=64],gpu2*[intensity=128;dag_workgroup=64]^3" },
    });
    assert.equal(requireAlgoParam(miner, "etchash").dev, "gpu2*[intensity=128;dag_workgroup=64]^3");
    assert.equal(requireAlgoParam(miner, "etchash").perf, null);
  });

  test("an explicit one-process automatic GPU limit caps duplicate heuristic workers", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.dev", "gpu1^1", "--bench_algo_params", "0" ],
      algoParams: { etchash: "gpu1*[intensity=64],gpu1*[intensity=128]" },
    });
    assert.equal(requireAlgoParam(miner, "etchash").dev, "gpu1*[intensity=64]");
  });

  test("bare automatic CPU selection retains optimized geometry and its cached measured rate", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--job.dev", "cpu",
        "--new.algo_param.rx/0", '{"dev":"cpu*8^4","perf":50}' ],
      algoParams: { "rx/0": "cpu*8^4", etchash: "gpu1*[intensity=64]" },
    });
    assert.equal(requireAlgoParam(miner, "rx/0").dev, "cpu*8^4");
    assert.equal(requireAlgoParam(miner, "rx/0").perf, 50);
    assert.deepEqual(miner.sentMessages, []);
    assert.equal(requirePoolAlgoParam(requirePool(miner, miner.global.opt.pool_ids.donate), "rx/0").dev, "cpu*8^4");
  });

  for (const { algo, field, first, second } of [
    { algo: "pearlhash", field: "m", first: 256, second: 512 },
    { algo: "c29", field: "seed_workgroup", first: 128, second: 256 },
  ]) {
    test(`an explicit ${algo} process budget repeats its first discovered tuning profile`, async () => {
      const dev = `gpu1*[${field}=${first}],gpu1*[${field}=${second}]`;
      const miner = await loadMinerWithStubs({
        argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet",
          "--job.dev", "gpu1^2", "--bench_algo_params", "0",
          `--new.algo_param.${algo}`, JSON.stringify({ dev, perf: 50 }) ],
        algoParams: { [algo]: dev },
      });
      assert.equal(requireAlgoParam(miner, algo).dev, `gpu1*[${field}=${first}]^2`);
      assert.equal(requireAlgoParam(miner, algo).perf, null);
      assert.equal(miner.process.exitCode, null);
      assert.deepEqual(miner.poolConnects, [ 0 ]);
      const automatic = await loadMinerWithStubs({
        argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet",
          "--job.dev", "gpu1", "--bench_algo_params", "0",
          `--new.algo_param.${algo}`, JSON.stringify({ dev, perf: 50 }) ],
        algoParams: { [algo]: dev },
      });
      assert.equal(requireAlgoParam(automatic, algo).dev, dev);
      assert.equal(requireAlgoParam(automatic, algo).perf, 50);
      assert.equal(automatic.process.exitCode, null);
    });
  }

  test("refreshed discovery cannot reuse a stale automatic device eligibility snapshot", () => {
    const gpuTuning = require("../../gpu-tuning");
    const opt = opts.create_default_opts();
    opt.job.dev_request = "gpu1";
    const environment = require("../../miner/environment")({
      fs, os, process, opt, compilerPolicy: s.compilerPolicy, gpuTuning,
      normalizeAlgoName: require("../../miner/algorithms").normalizeAlgoName,
      requestedJobBackend: () => "auto", jobBackend: () => "auto", configuredTuning: () => ({}),
      resolvedDeviceList: (_algo, configured, heuristic) => configured || heuristic,
    });
    environment.addAlgoParams({ kawpow: "gpu1*[intensity=1]" });
    assert.equal(environment.prepareAlgoParams(), true);
    assert.equal(environment.donationAlgoSupported("kawpow", "gpu1"), true);
    environment.addAlgoParams({ kawpow: "gpu2*[intensity=1]" });
    assert.equal(environment.donationAlgoSupported("kawpow", "gpu1"), false);
    assert.equal(environment.prepareAlgoParams(), false);
    assert.deepEqual(Object.keys(opt.algo_params), []);
  });
});

describe("Native donation tuning and protocol configuration", () => {
  test("GPU donation reuses an unbenchmarked primary algo without widening its device", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "kawpow", "--job.dev", "gpu1",
        "--bench_algo_params", "0",
        "--new.algo_param.kawpow", JSON.stringify({ dev: "gpu1" }),
        "--new.algo_param.etchash", JSON.stringify({ dev: "gpu1", perf: 90 }),
        // This stale saved entry simulates a memory-incompatible algorithm omitted by discovery.
        "--new.algo_param.c30", JSON.stringify({ dev: "gpu1", perf: 200 }),
        "--new.algo_param.rx/0", JSON.stringify({ dev: "cpu", perf: 10 }),
      ],
      algoParams: { kawpow: "gpu1*[intensity=1]", etchash: "gpu1*[intensity=1]", "rx/0": "cpu" },
    });

    assert.deepEqual(Object.keys(miner.global.opt.algo_params).sort(), [ "etchash", "kawpow" ]);
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.equal(donation.url, "mom.moneroocean.stream");
    assert.equal(donation.port, 20001);
    assert.equal(donation.is_tls, true);
    assert.equal(donation.tls_verify, false);
    assert.equal(donation.use_subscribe, false);
    assert.equal(donation.login, "user");
    assert.equal(donation.pass, "mom");
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "kawpow" ]);
    assert.equal(requirePoolAlgoParam(donation, "kawpow").dev, "gpu1*[intensity=1]");
    assert.equal(requirePoolAlgoParam(donation, "kawpow").perf, 1);
  });

  test("fixed PearlHash donation reuses discovered GPU geometry and leaves the primary rate unmeasured", async () => {
    const dev = "gpu1*[m=131072;n=524288;k=8192;rank=128]";
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "pearlhash", "--job.dev", dev, "--job.backend", "native",
        "--bench_algo_params", "0",
      ],
      algoParams: { pearlhash: dev },
    });
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.equal(donation.url, "mom.moneroocean.stream");
    assert.equal(donation.port, 20001);
    assert.equal(donation.is_tls, true);
    assert.equal(donation.use_subscribe, false);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "pearlhash" ]);
    assert.equal(requirePoolAlgoParam(donation, "pearlhash").dev, dev);
    assert.equal(requirePoolAlgoParam(donation, "pearlhash").perf, 1);
    assert.equal(requireAlgoParam(miner, "pearlhash").perf, null);
    assert.equal(miner.global.opt.job["backend"], "native");
  });

  for (const algoParams of [{ kawpow: "gpu1" }, { pearlhash: "gpu2" }]) {
    test(`fixed PearlHash donation requires discovery on its selected GPU: ${JSON.stringify(algoParams)}`, async () => {
      const miner = await loadMinerWithStubs({
        argv: [
          "node", "mom.js", "mine", "pool.example:1", "wallet",
          "--job.algo", "pearlhash", "--job.dev", "gpu1", "--bench_algo_params", "0",
        ],
        algoParams,
      });
      assert.equal(miner.global.opt.pool_ids.donate, null);
      assert.deepEqual(miner.poolConnects, [ 0 ]);
    });
  }

  test("fixed PearlHash donation retains a compatible measured MO fallback when Pearl was not discovered", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "pearlhash", "--job.dev", "gpu1", "--bench_algo_params", "0",
        "--new.algo_param.kawpow", JSON.stringify({ dev: "gpu1", perf: 90 }),
      ],
      algoParams: { kawpow: "gpu1*[intensity=1]" },
    });
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "kawpow" ]);
    assert.equal(requirePoolAlgoParam(donation, "kawpow").dev, "gpu1*[intensity=1]");
    assert.equal(requirePoolAlgoParam(donation, "kawpow").perf, 90);
    assert.equal(requireAlgoParam(miner, "pearlhash").perf, null);
  });

  for (const algo of [ "autolykos2", "c29", "cn/gpu", "etchash", "kawpow" ]) {
    test(`GPU donation uses the unified proxy for ${algo}`, async () => {
      const miner = await loadMinerWithStubs({
        argv: [
          "node", "mom.js", "mine", "pool.example:1", "wallet",
          "--job.algo", algo, "--job.dev", "gpu1", "--bench_algo_params", "0",
        ],
        algoParams: { [algo]: "gpu1" },
      });

      const primary = requirePool(miner, miner.global.opt.pool_ids.primary);
      assert.equal(primary.url, "pool.example");
      assert.equal(primary.port, 1);
      const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
      assert.equal(donation.url, "mom.moneroocean.stream");
      assert.equal(donation.port, 20001);
      assert.equal(donation.login, "user");
      assert.equal(donation.is_tls, true);
      assert.equal(donation.tls_verify, false);
      assert.equal(donation.is_nicehash, false);
      assert.equal(donation.protocol, null);
      assert.equal(donation.use_subscribe, false);
      assert.equal(donation.pass, "mom");
      assert.equal(donation.donation_until, 0);
      assert.equal(requireAlgoParam(miner, algo).dev, "gpu1");
      assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ algo ]);
      assert.equal(requirePoolAlgoParam(donation, algo).dev, "gpu1");
    });
  }

  test("donation reconfiguration clears stale endpoint-specific modes", async (t) => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "mom-nicehash-donation-"));
    const configFile = path.join(directory, "config.json");
    fs.writeFileSync(configFile, JSON.stringify({
      pools: [
        {
          url: "nicehash.example", port: 3333, login: "nicehash-wallet", pass: "x",
          is_nicehash: true, is_tls: true, tls_verify: true, tls_fingerprint: "ab".repeat(32), use_subscribe: false,
          is_keepalive: false, worker: "rig",
        },
        { url: "pool.example", port: 1, login: "wallet", pass: "x" },
      ],
      pool_ids: { primary: 1, donate: 0 },
      bench_algo_params: 0,
      algo_params: { "rx/0": { dev: "cpu", perf: 100 }},
    }));
    t.after(() => fs.rmSync(directory, { recursive: true, force: true }));
    const previousLog = helper.log;
    helper.log = noOp;
    let miner;
    try {
      miner = await loadMinerWithStubs({ argv: [ "node", "mom.js", "mine", configFile ],
        algoParams: { "rx/0": "cpu" }});
    } finally {
      helper.log = previousLog;
    }
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.equal(donation.url, "mom.moneroocean.stream");
    assert.equal(donation.port, 20001);
    assert.equal(donation.is_nicehash, false);
    assert.equal(donation.tls_verify, false);
    assert.equal(donation.tls_fingerprint, "");
    assert.equal(donation.is_keepalive, true);
    assert.equal(donation.worker, "");
    assert.equal(donation.pass, "mom");
  });

});

describe("Donation discovery and runtime device isolation", () => {
  test("explicit CPU selection limits donation to compatible devices and processes", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "argon2/chukwa", "--job.dev", "cpu", "--bench_algo_params", "0",
        "--new.algo_param.rx/0", JSON.stringify({ dev: "cpu^6", perf: 100 }),
        "--new.algo_param.cn/gpu", JSON.stringify({ dev: "gpu1", perf: 1000 }),
      ],
      algoParams: { "argon2/chukwa": "cpu^4", "rx/0": "cpu^6", "cn/gpu": "gpu1*[intensity=1]" },
    });

    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.equal(donation.url, "mom.moneroocean.stream");
    assert.equal(donation.port, 20001);
    assert.equal(donation.is_tls, true);
    assert.equal(donation.tls_verify, false);
    assert.equal(donation.use_subscribe, false);
    assert.equal(donation.login, "user");
    assert.equal(donation.pass, "mom");
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "rx/0" ]);
    assert.equal(requirePoolAlgoParam(donation, "rx/0").dev, "cpu");
  });

  test("mixed-device donation preserves the configured CPU and GPU union", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "verthash", "--job.dev", "cpu,gpu1",
        "--bench_algo_params", "0",
        "--new.algo_param.rx/0", JSON.stringify({ dev: "cpu", perf: 100 }),
        "--new.algo_param.cn/gpu", JSON.stringify({ dev: "gpu1", perf: 1000 }),
        "--new.algo_param.etchash", JSON.stringify({ dev: "gpu2", perf: 2000 }),
      ],
      algoParams: {
        verthash: "cpu,gpu1*[intensity=1]",
        "rx/0": "cpu",
        "cn/gpu": "gpu1*[intensity=1]",
        etchash: "gpu2*[intensity=1]",
      },
    });

    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.equal(donation.url, "mom.moneroocean.stream");
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)).sort(), [ "cn/gpu", "rx/0" ]);
    assert.equal(requirePoolAlgoParam(donation, "rx/0").dev, "cpu");
    assert.equal(requirePoolAlgoParam(donation, "cn/gpu").dev, "gpu1*[intensity=1]");
  });

  test("donation discovery disables a saved GPU algo absent from the selected discovery device", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "verthash", "--job.dev", "gpu1", "--bench_algo_params", "0",
        "--new.algo_param.cn/gpu", JSON.stringify({ dev: "gpu1", perf: 100 }),
      ],
      algoParams: { verthash: "gpu1*[intensity=1]", "cn/gpu": "gpu2*[intensity=1]" },
    });

    assert.equal(miner.global.opt.pool_ids.donate, null);
  });

  test("donation discovery keeps a primary GPU override out of donation", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "kawpow", "--job.dev", "gpu1", "--bench_algo_params", "0",
        "--new.algo_param.kawpow", JSON.stringify({ dev: "gpu2", perf: 100 }),
        "--new.algo_param.cn/gpu", JSON.stringify({ dev: "gpu1", perf: 10 }),
      ],
      algoParams: { kawpow: "gpu2*[intensity=1]", "cn/gpu": "gpu1*[intensity=1]" },
    });

    assert.equal(requireAlgoParam(miner, "kawpow").dev, "gpu1");
    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "cn/gpu" ]);
    assert.equal(requirePoolAlgoParam(donation, "cn/gpu").dev, "gpu1*[intensity=1]");
    assert.equal(Object.hasOwn(donation.algo_params || {}, "kawpow"), false);
  });

  test("donation discovery filters mismatched GPU devices during algo switching", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet", "--bench_algo_params", "0",
        "--new.algo_param.cn/gpu", JSON.stringify({ dev: "gpu1", perf: 100 }),
        "--new.algo_param.rx/0", JSON.stringify({ dev: "cpu", perf: 10 }),
      ],
      algoParams: { "cn/gpu": "gpu2*[intensity=1]", "rx/0": "cpu" },
    });

    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "rx/0" ]);
    assert.equal(requirePoolAlgoParam(donation, "rx/0").dev, "cpu");
    assert.equal(Object.hasOwn(donation.algo_params || {}, "cn/gpu"), false);
  });

  test("donation never exceeds the selected process count on a device", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "verthash", "--job.dev", "gpu1*[intensity=1]^2",
        "--bench_algo_params", "0",
        "--new.algo_param.cn/gpu", JSON.stringify({ dev: "gpu1^4", perf: 1000 }),
      ],
      algoParams: { verthash: "gpu1*[intensity=1]", "cn/gpu": "gpu1*[intensity=1]" },
    });

    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.equal(requirePoolAlgoParam(donation, "cn/gpu").dev, "gpu1*[intensity=1]^2");
  });

  test("donation excludes an algo absent from device discovery while retaining a fallback", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "verthash", "--job.dev", "gpu1*[intensity=1]", "--bench_algo_params", "0",
        "--new.algo_param.etchash", JSON.stringify({ dev: "gpu1*[dag_chunk=1]", perf: 1000 }),
        "--new.algo_param.kawpow", JSON.stringify({ dev: "gpu1*[intensity=1]", perf: 10 }),
      ],
      // Donation selection consumes the same capability-filtered discovery map as normal mining.
      // An unavailable candidate must not be restored merely because it has a measured rate.
      algoParams: { verthash: "gpu1*[intensity=1]", kawpow: "gpu1*[intensity=1]" },
    });

    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)), [ "kawpow" ]);
    assert.equal(requirePoolAlgoParam(donation, "kawpow").dev, "gpu1*[intensity=1]");
    assert.equal(Object.hasOwn(donation.algo_params || {}, "etchash"), false);
  });

  test("donation fallback preserves all eligible measured algos for proxy profitability selection", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "verthash", "--job.dev", "gpu1*[intensity=1]", "--bench_algo_params", "0",
        "--new.algo_param.etchash", JSON.stringify({ dev: "gpu1*[dag_chunk=1]", perf: 10 }),
        "--new.algo_param.kawpow", JSON.stringify({ dev: "gpu1*[intensity=1]", perf: 1000 }),
        "--new.algo_param.cn/gpu", JSON.stringify({ dev: "gpu1*[intensity=1]", perf: 500 }),
      ],
      algoParams: {
        verthash: "gpu1*[intensity=1]",
        etchash: "gpu1*[dag_chunk=1]",
        kawpow: "gpu1*[intensity=1]",
        "cn/gpu": "gpu2*[intensity=1]",
      },
    });

    const donation = requirePool(miner, miner.global.opt.pool_ids.donate);
    assert.deepEqual(Object.keys(requirePoolAlgoParams(donation)).sort(), [ "etchash", "kawpow" ]);
    assert.equal(requirePoolAlgoParam(donation, "etchash").dev, "gpu1*[dag_chunk=1]");
    assert.equal(requirePoolAlgoParam(donation, "etchash").perf, 10);
    assert.equal(requirePoolAlgoParam(donation, "kawpow").dev, "gpu1*[intensity=1]");
    assert.equal(requirePoolAlgoParam(donation, "kawpow").perf, 1000);
    assert.equal(Object.hasOwn(donation.algo_params || {}, "cn/gpu"), false);
  });

  test("an unusable donation pool is removed from runtime failover", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "verthash", "--job.dev", "gpu1*[intensity=1]",
        "--bench_algo_params", "0",
      ],
      algoParams: { verthash: "gpu1*[intensity=1]" },
    });

    assert.equal(miner.global.opt.pool_ids.donate, null);
    assert.equal(miner.global.opt.pool_ids.primary, 0);
    assert.equal(miner.global.opt.pools.length, 1);
    assert.equal(miner.global.opt.pools[0].url, "pool.example");
    assert.deepEqual(miner.poolConnects, [ 0 ]);
  });

  test("a donation window connects once and returns to normal mining on expiry", async () => {
    const miner = await loadMinerWithStubs({
      argv: [
        "node", "mom.js", "mine", "pool.example:1", "wallet",
        "--job.algo", "argon2/chukwa", "--bench_algo_params", "0",
        "--new.algo_param.rx/0", JSON.stringify({ dev: "cpu", perf: 100 }),
      ],
      algoParams: { "argon2/chukwa": "cpu", "rx/0": "cpu" },
    });
    const donationId = miner.global.opt.pool_ids.donate;
    assert.ok(donationId !== null && donationId !== undefined);
    const donation = requirePool(miner, donationId);
    miner.global.opt.pool_time.donate_length = 60;
    const timerCount = miner.timers.length;

    miner.startDonationWindow();
    assert.equal(miner.poolConnects.at(-1), donationId);
    assert.ok(typeof donation.donation_until === "number");
    assert.equal(donation.donation_until > 0, true);
    // Expire the window by running its timer rather than racing a short real one.
    const expiry = miner.timers.slice(timerCount).find((timer) => timer.delay === 60 * 1000);
    assert.ok(expiry);
    expiry.callback();
    assert.equal(donation.donation_until, 0);
    assert.equal(miner.poolSwitches.at(-1), donationId);
  });
});

describe("Algorithm benchmarks and job metadata", () => {
  test("Pearl startup benchmarking accepts the first production-sized rate after 289 seconds", async () => {
    const miner = await loadMinerWithStubs({
      algoParams: { pearlhash: "gpu1*[m=131072;n=524288;k=8192;rank=128]" },
      waitForMessageType: "bench",
    });
    const deadline = miner.timers.find(({ delay }) => delay >= 4 * 60 * 1000);
    assert.ok(deadline);
    if (deadline.delay <= 289000) { deadline.callback(); }
    completeOneBenchmark(miner, "3940000000000");
    assert.equal(requireAlgoParam(miner, "pearlhash").perf, 3940000000000);
    assert.equal(deadline.delay, 6 * 60 * 1000);
    assert.equal(deadline.cleared, true);
    assert.deepEqual(miner.loggedErrors, []);
  });

  test("Pearl additional startup samples tolerate 143-second dispatch intervals", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "bench", "pearlhash" ],
      waitForMessageType: "bench",
    });
    /** @type {number[]} */
    const rates = [];
    miner.benchAlgo("pearlhash", (rate) => rates.push(rate), "gpu1", 3);
    const deadline = miner.timers.at(-1);
    assert.ok(deadline);
    for (const elapsed of [ 289000, 432000, 575000 ]) {
      if (!deadline.cleared && deadline.delay <= elapsed) { deadline.callback(); }
      completeOneBenchmark(miner, "3940000000000");
    }
    assert.deepEqual(rates, [ 3940000000000 ]);
    assert.equal(deadline.delay, 12 * 60 * 1000);
    assert.equal(deadline.cleared, true);
  });

  test("startup benchmark timeouts preserve other algorithms and genuine Pearl failures", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "bench", "pearlhash" ],
      waitForMessageType: "bench",
    });
    for (const [ algo, samples, minutes ] of [[ "etchash", 1, 4 ], [ "etchash", 3, 8 ],
      [ "verthash", 1, 34 ], [ "verthash", 3, 38 ]]) {
      miner.benchAlgo(String(algo), noOp, "gpu1", Number(samples));
      assert.equal(miner.timers.at(-1)?.delay, Number(minutes) * 60 * 1000);
    }
    /** @type {number[]} */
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
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "bench", "pearlhash" ],
      waitForMessageType: "bench",
    });
    assert.equal(miner.timers.some(({ delay }) => delay >= 4 * 60 * 1000), false);
  });

  test("default algo benchmarking only includes MoneroOcean algos plus rx/2", async () => {
    const miner = await loadMinerWithStubs({
      algoParams: {
        "argon2/chukwa": "cpu",
        "argon2/chukwav2": "cpu",
        "cn-heavy/xhv": "cpu",
        "cn-pico/tlo": "cpu",
        "cn/0": "cpu",
        "etchash": "gpu1*[intensity=1]",
        "panthera": "cpu",
        "rx/2": "cpu",
      },
      waitForMessageType: "bench",
    });

    assert.equal(requireJobMessage(miner.sentMessages[0]).algo, "etchash");
    completeOneBenchmark(miner);
    assert.equal(requireJobMessage(miner.sentMessages[1]).algo, "panthera");
    completeOneBenchmark(miner);
    assert.equal(requireJobMessage(miner.sentMessages[2]).algo, "rx/2");
    completeOneBenchmark(miner);
    assert.equal(miner.sentMessages.length, 3);
  });

  test("bench_algo_params 2 benchmarks all detected algos", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--bench_algo_params", "2" ],
      algoParams: { "argon2/chukwa": "cpu", "argon2/chukwav2": "cpu", "cn/0": "cpu" },
      waitForMessageType: "bench",
    });

    assert.equal(requireJobMessage(miner.sentMessages[0]).algo, "argon2/chukwa");
    completeOneBenchmark(miner);
    assert.equal(requireJobMessage(miner.sentMessages[1]).algo, "argon2/chukwav2");
    completeOneBenchmark(miner);
    assert.equal(requireJobMessage(miner.sentMessages[2]).algo, "cn/0");
    completeOneBenchmark(miner);
    assert.equal(miner.sentMessages.length, 3);
  });

  test("Intel and AMD cn/gpu benchmarks discard both cold windows on Linux and Windows", async (t) => {
    // This scheduling fixture must not depend on locally built compiler addons.
    t.mock.method(s.compilerPolicy, "workerEnv", () => ({}));
    /** @type {Array<{platform: NodeJS.Platform, backend: string}>} */
    const cases = [
      { platform: "linux", backend: "intel" },
      { platform: "linux", backend: "intel_igpu" },
      { platform: "linux", backend: "amd" },
      { platform: "win32", backend: "intel" },
      { platform: "win32", backend: "intel_igpu" },
      { platform: "win32", backend: "amd" },
    ];
    for (const { platform, backend } of cases) {
      const miner = await loadMinerWithStubs({
        platform,
        env: { MOM_GPU_BACKEND: backend },
        algoParams: { "cn/gpu": "gpu1*[intensity=768],gpu1*[intensity=768]", "rx/2": "cpu" },
        waitForMessageType: "bench",
      });

      assert.equal(requireJobMessage(miner.sentMessages[0]).algo, "cn/gpu");
      assert.equal(miner.timers.find(({ delay }) => delay >= 4 * 60 * 1000)?.delay, 8 * 60 * 1000);
      const completeWorkerPair = (/** @type {number} */ rate) => {
        miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: String(rate / 2) }});
        miner.messageHandler({ type: "hashrate", thread_id: 1, value: { hashrate: String(rate / 2) }});
      };
      completeWorkerPair(1000);
      completeWorkerPair(2500);
      assert.equal(miner.sentMessages.length, 1);
      completeWorkerPair(3100);
      await new Promise((resolve) => setImmediate(resolve));
      assert.equal(requireAlgoParam(miner, "cn/gpu").perf, 3100);
      assert.equal(requireJobMessage(miner.sentMessages[1]).algo, "rx/2");
    }
  });

  test("gpu_tune compares two samples and benchmarks the materially faster saved tuning", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "mine", "pool.example:1", "wallet", "--gpu_tune", "1" ],
      algoParams: { etchash: "gpu1*[intensity=4096]" },
      waitForMessageType: "bench",
    });
    const finishCandidate = async (/** @type {number} */ rate) => {
      completeOneBenchmark(miner, String(rate));
      completeOneBenchmark(miner, String(rate));
      await new Promise((resolve) => setImmediate(resolve));
    };

    assert.equal(requireJobMessage(miner.sentMessages[0]).dev, "gpu1*[intensity=4096]");
    await finishCandidate(100);
    assert.equal(requireJobMessage(miner.sentMessages[1]).dev, "gpu1*[intensity=2048]");
    await finishCandidate(90);
    assert.equal(requireJobMessage(miner.sentMessages[2]).dev, "gpu1*[intensity=3072]");
    await finishCandidate(105);
    assert.equal(requireJobMessage(miner.sentMessages[3]).dev, "gpu1*[intensity=5120]");
    await finishCandidate(104);

    assert.equal(requireJobMessage(miner.sentMessages[4]).dev, "gpu1*[intensity=3072]");
    completeOneBenchmark(miner, "103");
    assert.equal(requireAlgoParam(miner, "etchash").dev, "gpu1*[intensity=3072]");
    assert.equal(requireAlgoParam(miner, "etchash").perf, 103);
    assert.equal(miner.global.opt.gpu_tune, 0);
  });

  test("KawPow benchmark jobs include fixed nonce metadata", async () => {
    for (const benchJob of await loadBenchJobs("kawpow", { algoParams: { kawpow: "gpu1*[intensity=1]" }})) {
      assert.equal(benchJob.algo, "kawpow");
      assert.equal(benchJob.noncebytes, 8);
      assert.equal(benchJob.nonceoffset, 32);
    }
  });

  test("direct test jobs reject invalid nonce metadata before worker startup", async () => {
    for (const { field, value, expected } of [
      { field: "noncebytes", value: 6, expected: /Invalid kawpow nonce size/ },
      { field: "nonceoffset", value: 999, expected: /Invalid kawpow nonce offset/ },
    ]) {
      await assert.rejects(
        loadMinerWithStubs({
          argv: [ "node", "mom.js", "test", "kawpow", "expected", "--job", JSON.stringify({ [field]: value }) ],
        }),
        expected,
      );
    }
  });

  test("BeamHash III benchmark jobs include fixed M4-shaped nonce metadata", async () => {
    const benchJobs = await loadBenchJobs("beamhash3", {
      argv: [ "node", "mom.js", "mine", "pool.example:1", "user", "--bench_algo_params", "2" ],
      algoParams: { beamhash3: "gpu1" },
    });
    for (const benchJob of benchJobs) {
      assert.equal(benchJob.algo, "beamhash3");
      assert.equal(benchJob.noncebytes, 8);
      assert.equal(benchJob.nonceoffset, 32);
      assert.ok(benchJob.blob_hex);
      assert.equal(benchJob.blob_hex.length, 88);
      assert.equal(benchJob.nonce, "0100000000000000");
      assert.equal(benchJob.nicehash_mask, "0000000000000000");
    }
  });

  test("C30 benchmark jobs use the official Cortex header and external nonce", async () => {
    const miner = await loadMinerWithStubs({ argv: [ "node", "mom.js", "bench", "c30" ], waitForMessageType: "bench" });
    const job = requireJobMessage(miner.sentMessages.find((msg) => msg.type === "bench"));
    assert.equal(job.proofsize, 42);
    assert.equal(job.noncebytes, 8);
    assert.equal(job.nonceoffset, 0);
    assert.ok(job.blob_hex);
    assert.equal(job.blob_hex.length, 64);
    assert.equal(job.nonce, "1e000000d90820d4");
  });

  test("NexaPoW benchmark jobs use the recorded Echelon work format", async () => {
    const miner = await loadMinerWithStubs({ argv: [ "node", "mom.js", "bench", "nexapow" ],
      waitForMessageType: "bench" });
    const job = requireJobMessage(miner.sentMessages.find((msg) => msg.type === "bench"));
    assert.ok(job.blob_hex);
    assert.equal(job.noncebytes, 8);
    assert.equal(job.nonceoffset, 40);
    assert.equal(job.blob_hex.length, 96);
    assert.equal(job.nonce, "1182dc5800000000");
    assert.equal(job.target, "00".repeat(32));
  });

  test("ZHash-family benchmark jobs use fixed 140-byte headers and nonce metadata", async () => {
    for (const algo of [ "zhash", "equihash192_7" ]) {
      const miner = await loadMinerWithStubs({ argv: [ "node", "mom.js", "bench", algo ],
        waitForMessageType: "bench" });
      const job = requireJobMessage(miner.sentMessages.find((msg) => msg.type === "bench"));
      assert.ok(job.blob_hex);
      assert.equal(job.algo, algo);
      assert.equal(job.noncebytes, 8);
      assert.equal(job.nonceoffset, 108);
      assert.equal(job.blob_hex.length, 280);
      assert.equal(job.blob_hex.slice(216, 232), "0000000000000000");
    }
  });
});

describe("Benchmark harness lifecycle and fault handling", () => {
  test("Pearl performance samples allow natural dispatch cleanup beyond 30 seconds", async () => {
    const harness = benchmarkHarness(false);
    const definition = { name: "pearlhash", timeoutMs: 300000, job: { algo: "pearlhash", dev: "gpu1" }};
    const run = harness.execution.runMinerBench(definition);
    const child = await benchChild(harness);
    const measurement = requireTimer(harness.timers[0]);
    child.stdout.write("Algo pearlhash (gpu1) hashrate: 3940000000000 H/s\n");
    assert.equal(measurement.cleared, true);
    const shutdown = requireTimer(harness.timers.at(-1));
    if (shutdown.delay <= 143000) { shutdown.callback(); }
    child.emit("close", 0, null);
    assert.equal(requireBenchmarkResult(await run).hashrate, 3940000000000);
    assert.equal(shutdown.delay, 180000);
    assert.equal(shutdown.cleared, true);
  });

  test("Pearl performance cleanup remains bounded and retains timeout and compute failures", async () => {
    const definition = { name: "pearlhash", timeoutMs: 600000, job: { algo: "pearlhash", dev: "gpu1" }};
    for (const fault of [ "cleanup", "timeout", "compute" ]) {
      const harness = benchmarkHarness(false);
      const run = harness.execution.runMinerBench(definition);
      const failure = assert.rejects(run, fault === "cleanup" ? /did not exit after 180000ms/
        : fault === "timeout" ? /Timed out/ : /Compute core error/);
      const child = await benchChild(harness);
      if (fault === "timeout") {
        requireTimer(harness.timers[0]).callback();
      } else if (fault === "compute") {
        child.stderr.write("Compute core error: controlled fixture\n");
      } else {
        child.stdout.write("Algo pearlhash (gpu1) hashrate: 3940000000000 H/s\n");
      }
      if (fault === "cleanup") {
        requireTimer(harness.timers.at(-1)).callback();
      } else {
        child.emit("close", 0, null);
      }
      await failure;
    }
  });

  test("Pearl multi-sample performance outer budget covers every full cleanup", () => {
    const previous = process.env["MOM_PERF_SAMPLES"];
    process.env["MOM_PERF_SAMPLES"] = "3";
    try {
      const definition = { name: "pearlhash", job: { algo: "pearlhash" }, timeoutMs: 600000 };
      assert.equal(benchmarkTimeoutMs(definition), 1800000);
      assert.equal(benchmarkTestTimeoutMs(definition), 3 * (600000 + 180000) + 60000);
    } finally {
      if (previous === undefined) {
        delete process.env["MOM_PERF_SAMPLES"];
      } else {
        process.env["MOM_PERF_SAMPLES"] = previous;
      }
    }
  });

  test("performance harness shares the scaled child timeout and teardown margin", () => {
    const previous = process.env["MOM_PERF_SAMPLES"];
    process.env["MOM_PERF_SAMPLES"] = "3";
    try {
      const definition = { name: "fake", job: { algo: "fake" }, timeoutMs: 5 * 60 * 1000 };
      assert.equal(benchmarkTimeoutMs(definition), 15 * 60 * 1000);
      assert.equal(benchmarkTestTimeoutMs(definition), 16 * 60 * 1000);
    } finally {
      if (previous === undefined) {
        delete process.env["MOM_PERF_SAMPLES"];
      } else {
        process.env["MOM_PERF_SAMPLES"] = previous;
      }
    }
  });

  test("benchmark teardown has one owner and fails a stuck graceful shutdown", async () => {
    const previous = process.env["MOM_PERF_SAMPLES"];
    delete process.env["MOM_PERF_SAMPLES"];
    try {
      const clean = benchmarkHarness();
      const cleanRun = clean.execution.runMinerBench({ name: "fake", job: { algo: "fake", dev: "gpu1" }});
      const cleanChild = await benchChild(clean);
      cleanChild.stdout.write("Algo fake (gpu1) hashrate: 0 H/s\n");
      assert.equal(clean.timers.some(({ delay }) => delay === 30 * 1000), false);
      cleanChild.stdout.write("Algo fake (gpu1) hashrate: 1 H/s\n");
      assert.equal(requireBenchmarkResult(await cleanRun).hashrate, 1);
      assert.equal(clean.timers.filter(({ delay }) => delay === 30 * 1000).length, 1);
      assert.equal(requireTimer(clean.timers.find(({ delay }) => delay === 30 * 1000)).cleared, true);
      assert.equal(clean.timers.some(({ delay }) => delay === 5000), false);

      const stuck = benchmarkHarness(false);
      const stuckRun = stuck.execution.runMinerBench({ name: "fake", job: { algo: "fake", dev: "gpu1" }});
      (await benchChild(stuck)).stdout.write("Algo fake (gpu1) hashrate: 1 H/s\n");
      await new Promise((resolve) => setImmediate(resolve));
      const shutdown = requireTimer(stuck.timers.find(({ delay }) => delay === 30 * 1000));
      shutdown.callback();
      await assert.rejects(stuckRun, /did not exit after 30000ms/);
      assert.equal(shutdown.cleared, true);

      const timedOut = benchmarkHarness(true, true);
      const timedOutRun = timedOut.execution.runMinerBench({ name: "fake", gpu: true,
        job: { algo: "fake", dev: "gpu1" }});
      await benchChild(timedOut);
      requireTimer(timedOut.timers[0]).callback();
      await assert.rejects(timedOutRun, /Timed out/);
    } finally {
      if (previous === undefined) {
        delete process.env["MOM_PERF_SAMPLES"];
      } else {
        process.env["MOM_PERF_SAMPLES"] = previous;
      }
    }
  });

  test("controlled benchmark shutdown lets the outer harness wait for an in-flight GPU dispatch", async () => {
    const stdin = new PassThrough();
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "bench", "xelishashv3" ],
      env: { MOM_BENCHMARK_CONTROL_STDIN: "1" },
      stdin,
      waitForMessageType: "bench",
    });
    stdin.write("close\nclose\n");
    assert.deepEqual(miner.workerCloseDeadlines, [ null ]);
    assert.equal(miner.process.exitCode, 0);

    const oversizedStdin = new PassThrough();
    const oversized = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "bench", "xelishashv3" ],
      env: { MOM_BENCHMARK_CONTROL_STDIN: "1" },
      stdin: oversizedStdin,
      waitForMessageType: "bench",
    });
    oversizedStdin.write("x".repeat(65));
    oversizedStdin.write("close\n");
    assert.deepEqual(oversized.workerCloseDeadlines, [ null ]);
    assert.equal(oversized.process.exitCode, 0);
  });

  test("benchmark samples require clean exits and isolated sequential children", async () => {
    const previous = process.env["MOM_PERF_SAMPLES"];
    process.env["MOM_PERF_SAMPLES"] = "3";
    try {
      const harness = benchmarkHarness();
      const run = harness.execution.runMinerBench({
        name: "fake", env: { MOM_TEST_MARKER: "yes" }, job: { algo: "fake", dev: "gpu1" },
      });
      for (const [ index, rate ] of [ 3, 1, 2 ].entries()) {
        const child = await benchChild(harness, index);
        assert.equal(harness.children.length, index + 1);
        const env = harness.envs[index];
        assert.ok(env);
        assert.equal(env.MOM_PERF_SAMPLES, undefined);
        assert.equal(env.MOM_TEST_MARKER, "yes");
        child.stdout.write(`Algo fake (gpu1) hashrate: ${rate} H/s\n`);
      }
      const result = requireBenchmarkResult(await run);
      assert.deepEqual(result.samples, [ 3, 1, 2 ]);
      assert.equal(result.hashrate, 2);

      delete process.env["MOM_PERF_SAMPLES"];
      /** @type {Array<[number | null, NodeJS.Signals | null, RegExp]>} */
      const failures = [[ 7, null, /exit 7/ ], [ null, "SIGTERM", /SIGTERM/ ]];
      for (const [ code, signal, expected ] of failures) {
        const failed = benchmarkHarness();
        const failedRun = failed.execution.runMinerBench({
          name: "fake", benchSamples: 1, job: { algo: "fake", dev: "gpu1" },
        });
        const child = await benchChild(failed);
        child.stdout.write("Algo fake (gpu1) hashrate: 4 H/s\n");
        child.emit("close", code, signal);
        await assert.rejects(failedRun, expected);
      }
    } finally {
      if (previous === undefined) {
        delete process.env["MOM_PERF_SAMPLES"];
      } else {
        process.env["MOM_PERF_SAMPLES"] = previous;
      }
    }
  });

  test("benchmark samples latch split compute faults before and after rate selection", async () => {
    const previous = process.env["MOM_PERF_SAMPLES"];
    delete process.env["MOM_PERF_SAMPLES"];
    try {
      for (const position of [ "before", "after", "trimmed", "oversized", "oversized-split" ]) {
        const harness = benchmarkHarness(false);
        const run = harness.execution.runMinerBench({ name: "fake", benchSamples: 1,
          job: { algo: "fake", dev: "gpu1" }});
        const rejected = assert.rejects(run, /Compute core error was reported/);
        const child = await benchChild(harness);
        if (position !== "before") { child.stdout.write("Algo fake (gpu1) hashrate: 100 H/s\n"); }
        if (position === "oversized") {
          child.stderr.write("ERROR: Compute core error: oversized fixture\n" + "x".repeat(1024 * 1024 + 4096));
        } else {
          child.stderr.write("ERROR: Compute core ");
          child.stderr.write("error: controlled fixture\n" +
          (position === "oversized-split" ? "x".repeat(1024 * 1024 + 4096) : ""));
        }
        if (position === "before") { child.stdout.write("Algo fake (gpu1) hashrate: 100 H/s\n"); }
        if (position === "trimmed") { child.stderr.write("x".repeat(1024 * 1024 + 4096)); }
        child.emit("close", 0, null);
        await rejected;
        assert.ok(harness.timers.every((timer) => timer.cleared));
      }
    } finally {
      if (previous === undefined) {
        delete process.env["MOM_PERF_SAMPLES"];
      } else {
        process.env["MOM_PERF_SAMPLES"] = previous;
      }
    }
  });

  test("Etchash benchmark uses current ETC height instead of default seed", async () => {
    for (const benchJob of await loadBenchJobs("etchash", { algoParams: { etchash: "gpu1*[intensity=1]" }})) {
      assert.equal(benchJob.algo, "etchash");
      assert.equal(benchJob.height, 24689903);
      assert.equal(benchJob.seed_hex, "");
      assert.equal(benchJob.noncebytes, 8);
      assert.equal(benchJob.nonceoffset, 32);
    }
  });
});

describe("Pool login advertisement and worker identity", () => {
  test("pool login does not infer algo from pass when benchmarks are skipped", async () => {
    await withMockPool({
      pool: { pass: "x~kawpow" },
      opt: { bench_algo_params: 0, job: { algo: null },
        algo_params: { kawpow: { dev: "gpu1*[intensity=1]", perf: null }}},
    }, async ({ socket, writes }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      const loginParams = requireLoginParams(writes[0]);
      assert.deepEqual(loginParams.algo, []);
      assert.deepEqual(loginParams["algo-perf"], {});
      assert.equal(loginParams.pass, "x~kawpow");
    });
  });

  test("pool login advertises an explicitly selected unmeasured algorithm", async () => {
    await withMockPool({
      pool: { use_subscribe: false },
      opt: {
        bench_algo_params: 0,
        job: { algo: "pearlhash" },
        algo_params: { pearlhash: { dev: "gpu1*[m=65536]", perf: null }},
      },
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      const loginParams = requireLoginParams(writes[0]);
      assert.deepEqual(loginParams.algo, [ "pearlhash" ]);
      assert.deepEqual(loginParams["algo-perf"], {});
      assert.deepEqual(poolConfig["requested_algos"], [ "pearlhash" ]);
      assert.deepEqual(poolConfig["requested_extensions"], [ "mo-native", "pearl-seed-split", "submit-result" ]);
    });
  });

  test("pool login advertises raw KawPow performance as kawpow1", async () => {
    await withMockPool({
      opt: {
        algo_params: {
          kawpow: { dev: "gpu1*[intensity=37282560]", perf: 20882200 },
          c29: { dev: "gpu1", perf: 2.79 },
          etchash: { dev: "gpu1*[intensity=33554432]", perf: 21090000 },
        },
      },
    }, async ({ socket, writes }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      const loginParams = requireLoginParams(writes[0]);
      const algoPerf = loginParams["algo-perf"];
      assert.equal(loginParams.algo.includes("kawpow1"), true);
      assert.equal(loginParams.algo.includes("kawpow"), false);
      assert.equal(algoPerf.kawpow1, 20882200);
      assert.equal("kawpow" in algoPerf, false);
      assert.equal(algoPerf.c29, 2.79 / 42);
      assert.equal(algoPerf.etchash, 21090000);
    });
  });

  test("PearlHash splits a dotted CLI login for subscribe and authorize", async () => {
    // The first dot ends the bech32 wallet, so a dotted worker name stays whole.
    const defaultPool = opts.pool_create("pool.example", 1, false, "prl1wallet.rig.1", "x");
    assert.equal(defaultPool.worker, "");
    await withMockPool({
      pool: {
        login: defaultPool.login, pass: defaultPool.pass, worker: defaultPool.worker,
        protocol: "pearlhash", use_subscribe: true,
      },
      opt: { job: { algo: "pearlhash" }},
      pool_time: { first_job_wait: 0.001 },
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");

      assert.ok(writes[0]);
      assert.ok(writes[1]);
      assert.equal(writes[0].method, "mining.subscribe");
      assert.equal(writes[1].method, "mining.authorize");
      assert.deepEqual(writes[1].params, { wallet: "prl1wallet", worker: "rig.1", pass: "x" });
      poolConfig.last_job = {};
    });
  });

  test("PearlHash uses the normal worker fallback for an unusable login suffix", async () => {
    /** @type {[string, string][]} */
    const cases = [[ "prl-wallet", "prl-wallet" ], [ ".worker", ".worker" ], [ "prl-wallet.", "prl-wallet" ]];
    for (const [ login, wallet ] of cases) {
      const defaultPool = opts.pool_create("pool.example", 1, false, login, "x");
      await withMockPool({
        pool: {
          login: defaultPool.login, pass: defaultPool.pass, worker: defaultPool.worker,
          protocol: "pearlhash", use_subscribe: true,
        },
        opt: { job: { algo: "pearlhash" }},
      }, async ({ socket, writes, poolConfig }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("connect");
        assert.deepEqual(writes[1]?.params, { wallet, worker: "mom", pass: "x" });
        poolConfig.last_job = {};
      });
    }
  });

  test("PearlHash config worker overrides a dotted login worker", async () => {
    await withMockPool({
      pool: { login: "prl1wallet.embedded", worker: "configured", protocol: "pearlhash", use_subscribe: true },
      opt: { job: { algo: "pearlhash" }},
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");

      assert.ok(writes[1]);
      assert.deepEqual(writes[1].params, { wallet: "prl1wallet", worker: "configured", pass: "x" });
      poolConfig.last_job = {};
    });
  });

  test("non-Pearl worker consumers retain their normal default fallback", async () => {
    const defaultPool = opts.pool_create("pool.example", 1, false, "xel:wallet", "x");
    assert.equal(defaultPool.worker, "");
    await withMockPool({
      pool: {
        login: defaultPool.login, pass: defaultPool.pass, worker: defaultPool.worker,
        protocol: "xelis", use_subscribe: true,
      },
      opt: { job: { algo: "xelishashv3" }},
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      socket.emit("data", Buffer.from(JSON.stringify({
        jsonrpc: "2.0", id: 1, error: null, result: [ "session", "22".repeat(32), 32, "33".repeat(32) ],
      }) + "\n"));
      assert.deepEqual(writes[1]?.params, [ "xel:wallet", "mom", "x" ]);
      poolConfig.last_job = {};
    });
  });
});

describe("Donation protocol routing", () => {
  test("donation pool mines a MoneroOcean algo while the rig is configured for pearlhash", async () => {
  // Donation uses MO's login dialect and advertises only pool-supported algorithms, independent of
  // the external pool's protocol.
  /** @type {MiningJob | null} */
    let donatedJob = null;
    await withMockPool({
      pool: { login: "user", pass: "x", use_subscribe: false }, // MO donate pool opts out of pearlhash subscribe
      opt: {
        bench_algo_params: 0,
        job: { algo: "pearlhash" },
        algo_params: { pearlhash: { dev: "gpu1*[m=131072]", perf: 1 }, "rx/0": { dev: "cpu", perf: 1 }},
      },
    }, async ({ socket, writes }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        const miningJob = completeMiningJob(job);
        donatedJob = miningJob;
        return miningJob;
      });
      socket.emit("connect");
      const login = writes[0];
      assert.ok(login);
      const loginParams = requireLoginParams(login);
      assert.equal(login.method, "login");
      assert.equal(loginParams.algo.includes("rx/0"), true);
      socket.emit("data", Buffer.from(
        '{"jsonrpc":"2.0","id":1,"error":null,"result":{"id":"w","job":' +
      '{"blob":"0101","job_id":"1","target":"c6100000","algo":"rx/0","height":1,"seed_hash":"ab"}}}\n'));
      assert.ok(donatedJob);
      assert.equal(donatedJob.algo, "rx/0");
    });
  });

  test("direct MO donation login infers and consumes pushed Autolykos2 jobs", async () => {
  /** @type {MiningJob | null} */
    let donatedJob = null;
    const headerHash = "54".repeat(32);
    const bound = "7067388259113537318333190002971674063283542741642755394446115914399301849";
    await withMockPool({
      pool: { use_subscribe: false, algo_params: { autolykos2: { dev: "gpu1*[intensity=1]", perf: 1 }}},
      opt: { job: { algo: "pearlhash" }, algo_params: { autolykos2: { dev: "gpu1*[intensity=1]", perf: 1 }}},
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        const miningJob = completeMiningJob(job);
        donatedJob = miningJob;
        return miningJob;
      });
      socket.emit("connect");
      assert.ok(writes[0]);
      assert.equal(writes[0].method, "login");
      socket.emit("data", Buffer.from([
        { jsonrpc: "2.0", id: 1, error: null, result: { id: "worker", algo: "autolykos2" }},
        { method: "mining.set_difficulty", params: [ 1 ], algo: "autolykos2" },
        { method: "mining.notify", params: [ "203d", 614400, headerHash, "", "", 2, bound, "", true ],
          algo: "autolykos2" },
      ].map((message) => {
        const encoded = JSON.stringify(message);
        if (encoded === undefined) { throw new Error("unable to encode test pool message"); }
        return encoded;
      }).join("\n") + "\n"));
      assert.equal(poolConfig.inferred_protocol, "erg");
      assert.equal(poolConfig.last_job?.["submit_mode"], "erg");
      assert.ok(donatedJob);
      assert.equal(donatedJob.algo, "autolykos2");
    });
  });

  test("login dialect overrides subscribe-capable protocol response routing", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const seedHash = "11".repeat(32);
    const headerHash = "22".repeat(32);
    await withMockPool({
      pool: { is_keepalive: true, protocol: "eth", use_subscribe: false },
      opt: { job: { algo: "etchash" }},
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return completeMiningJob(job);
      });
      socket.emit("connect");
      assert.ok(writes[0]);
      assert.equal(writes[0].method, "login");

      socket.emit("data", Buffer.from(JSON.stringify({
        jsonrpc: "2.0", id: 1, error: null, result: { id: "worker", algo: "etchash" },
      }) + "\n"));
      assert.equal(poolConfig.logged_in, true);
      assert.notEqual(poolConfig.keepalive, null);
      assert.equal(writes.length, 1);

      socket.emit("data", Buffer.from(JSON.stringify({
        jsonrpc: "2.0", id: 2, error: { message: "keepalive" }, result: false,
      }) + "\n"));
      assert.equal(poolConfig.logged_in, true);
      assert.equal(writes.length, 1);

      socket.emit("data", Buffer.from(JSON.stringify({
        method: "mining.notify", params: [ "job", seedHash, headerHash, true ], algo: "etchash",
      }) + "\n"));
      assert.ok(jobMessage);
      assert.equal(jobMessage.job_id, "job");
    });
  });
});
