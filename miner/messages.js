"use strict";

const gpuTuning = require("../gpu-tuning");
const { isRandomXAlgo } = require("./algorithms");

const {
  MAX_PEARL_PROOF_BASE64, MAX_WORKER_ID_CHARS, isJobId, isJobToken, isNonceHex,
} = require("../helper/worker-protocol");
const { decimalInteger, errorMessage, isObject, isSafeIntegerAtLeast, ownValue } = require("../helper/validate");
// Optional share fields have different wire widths. Keep the case and prefix rules local
// to each field. Header hashes accept 64..512 digits, including odd lengths.
const hashPattern = /^[0-9a-f]{64}$/i;
const resultHexFields = Object.entries({
  commitment: hashPattern,
  hash: hashPattern,
  mix_hash: hashPattern,
  header_hash: /^(?:0x)?[0-9a-f]{64,512}$/i,
  jackpot: /^[0-9a-f]{64}$/,
  solution: /^(?:[0-9a-f]{2}){1,403}$/i, // CompactSize and up to 400 bytes of Equihash proof
  edges: /^(?:[0-9a-f]{8}){1,42}$/i,
});

// The device list a hashrate line names. A PearlHash V4 (FP8) job runs its own fixed shape on every GPU whatever the
// V3 device tuning says (applyNativeJobTuning), so its GPU entries show that shape.
/** @param {MiningJob} job */
function hashrateDevices(job) {
  const { intensity: m, pearlhash_n: n, pearlhash_k: k, pearlhash_rank: rank } = job;
  if (job.algo !== "pearlhash" || job.pearlhash_cert_version !== 4 || m === undefined || n === undefined ||
      k === undefined || rank === undefined) { return job.dev; }
  const shape = { m, n, k, rank };
  return gpuTuning.formatDeviceList(gpuTuning.parseDeviceList(job.dev, job.algo).map((entry) =>
    entry.device.startsWith("gpu") ? { ...entry, tuning: { ...entry.tuning, ...shape }} : entry));
}

// Extra time a benchmark gives its first report for one-time setup: Verthash may generate its dataset on the first
// dispatch. Native timing discards that dispatch, so generation cannot dilute the reported rate.
/** @param {string} algo */
function benchSetupMs(algo) { return algo === "verthash" ? 30 * 60 * 1000 : 0; }

// A test passes when its result matches one of the "|"-separated expected results. Cycle proofs (c29)
// compare as sorted edge sets; other results may repeat the expected hash once per tested thread.
/** @param {string | null} algo @param {string} actual @param {string} expected */
function matchesTestResult(algo, actual, expected) {
  if (algo === "c29") {
    /** @param {string} value */
    const edges = (value) => {
      const tokens = value.trim().split(/\s+/);
      const hasEol = tokens[tokens.length - 1] === "EOL";
      if (hasEol) { tokens.pop(); }
      return tokens.sort().join(" ") + (hasEol ? " EOL" : "");
    };
    return edges(actual) === edges(expected);
  }
  const actualTokens = actual.trim().split(/\s+/);
  const expectedTokens = expected.trim().split(/\s+/);
  return actualTokens.length % expectedTokens.length === 0 &&
    actualTokens.every((token, index) => token === expectedTokens[index % expectedTokens.length]);
}

/**
 * @param {{
 *   fs: typeof import("node:fs"),
 *   h: typeof import("../helper"),
 *   p: {pool_write(poolId: number, message: UnknownRecord, retainedMode?: string): unknown},
 *   opt: MinerOptions,
 *   submission: typeof import("./submission"),
 *   test: MinerTestState,
 *   directive: string | null,
 *   exit(code: number, force?: boolean, hung?: boolean): false,
 *   isExiting(): boolean,
 *   getLastJob(): MiningJob | null,
 *   getAlgoParamsBenchCallback(): ((hashrate: number) => unknown) | null,
 *   restartWorkers(): Promise<void>,
 *   failPoolJob(jobToken: string, message: string): unknown,
 *   setTimeout(callback: () => void, delay: number): unknown,
 * }} dependencies
 */
module.exports = ({
  fs, h, p, opt, submission, test, directive, exit, isExiting, getLastJob, getAlgoParamsBenchCallback, restartWorkers,
  failPoolJob, setTimeout,
}) => {

  /** @type {Record<number, number>} */
  let threadHashrates = Object.create(null);
  /** @type {string | null} */
  let hashrateJobIdentity = null;
  const MAX_PENDING_CORTEX_SUBMITS = 4096;
  // Work-proxy (Cortex, ethProxy) and earlier-job submits use distinct IDs, starting above the proxy login.
  let shareSubmitId = 72;

  // A device failure usually means the driver reset the GPU: the worker's device context is lost and every later job
  // in that process fails at once, so the workers are replaced. A fresh process normally recovers at the first try;
  // the backoff gives a resetting driver time to settle. When fresh workers keep failing on one thread (four times
  // within 15 minutes with no positive hashrate in between, about three minutes when each fails at once), the device
  // or driver needs more than a worker restart: exit non-zero so the service manager restarts the miner.
  const DEVICE_RESTART_DELAYS_MS = [ 5 * 1000, 30 * 1000, 2 * 60 * 1000 ];
  const DEVICE_FAILURE_LIMIT = DEVICE_RESTART_DELAYS_MS.length + 1;
  const DEVICE_FAILURE_WINDOW_MS = 15 * 60 * 1000;
  // Thread ID -> times of its consecutive device failures. Per thread, so one healthy GPU's hashrate does not hide
  // another GPU that keeps failing.
  /** @type {Map<number, number[]>} */
  const deviceFailures = new Map();
  // Set from a scheduled restart until the new workers start: errors from the failed generation are the same failure.
  let restartPending = false;
  // A device can also hang without raising an error (a backend that keeps reporting a failed command as running), and
  // then its worker sends nothing at all. A hashing worker reports its hashrate every minute, so five minutes of
  // silence is a device failure too; fresh workers get ten minutes for their first report, which covers first-job JIT
  // and DAG builds. The limits are fixed: shares and job switches are reports as well, so the gap between two reports
  // says nothing about when the next one is due (a share right before the minute report is followed by a full minute
  // of silence).
  const WORKER_STALL_MS = 5 * 60 * 1000;
  const WORKER_FIRST_REPORT_MS = 10 * 60 * 1000;
  const WORKER_WATCHDOG_MS = 20 * 1000;
  // A direct `mom bench` worker sends nothing but its hashrate, once the first batch after 10 s of timing finishes
  // (native/core/execution.inc), so the longest interval between two reports bounds the device's batch time plus 10 s.
  // A worker silent for BENCH_STALL_FACTOR such intervals (at least BENCH_STALL_MIN_MS, for scheduling jitter) waits on
  // a device that stopped answering: the benchmark ends with an error instead of running silently until an outer limit.
  // Until a thread's second report, the interval from the job start to its first report (setup and at least two
  // batches) stands in.
  const BENCH_STALL_FACTOR = 5;
  const BENCH_STALL_MIN_MS = 60 * 1000;
  // Thread ID -> when its silence started, how often it has reported and its longest report interval (see
  // BENCH_STALL_FACTOR), for the workers of watchedGeneration.
  /** @type {Map<number, {since: number, reports: number, gap: number}>} */
  const workerReports = new Map();
  let watchedGeneration = -1;
  // A device without a bit-exact FP8 route fails every certificate V4 job with this error and idles until its next
  // job. That is no device failure: it is logged once per thread, and the thread hashes again on the next V3 job.
  const PEARLHASH_V4_UNSUPPORTED = /(?:^|: )PearlHash V4 unsupported:/;
  // Thread ID -> the worker generation that reported it. Replacement workers start unknown.
  /** @type {Map<number, number>} */
  const v4UnsupportedThreads = new Map();

  /** @param {number} thread */
  function isV4Unsupported(thread) { return v4UnsupportedThreads.get(thread) === h.worker_generation(); }
  /** @param {MiningJob | null} job @param {number} thread */
  function isV4Idle(job, thread) { return job?.pearlhash_cert_version === 4 && isV4Unsupported(thread); }

  function nextShareSubmitId() {
    if (shareSubmitId === Number.MAX_SAFE_INTEGER) { throw new Error("Share submit request id space exhausted"); }
    shareSubmitId++;
    // ID 100 belongs to the concurrent getWork request.
    if (shareSubmitId === 100) { shareSubmitId++; }
    return shareSubmitId;
  }

  // Workers report the pool index as a decimal string; unlike pool.js, an unknown index is null.
  /** @param {unknown} pool_id @returns {PoolConfig | null} */
  function workerPool(pool_id) {
    const index = decimalInteger(pool_id);
    return Number.isSafeInteger(index) && Object.hasOwn(opt.pools, index) ? opt.pools[index] || null : null;
  }

  function invalidWorkerMessage() { return h.log_err("Invalid compute core message"); }

  // Admit a native share result only with bounded, well-formed fields for every submit dialect.
  /** @param {unknown} value @returns {value is WorkerResult} */
  function isWorkerResult(value) {
    if (!isObject(value)) { return false; }
    if (typeof value["pool_id"] !== "string" || !/^\d+$/.test(value["pool_id"]) || !isJobId(value["job_id"]) ||
        !isJobToken(value["job_token"]) ||
        typeof value["worker_id"] !== "string" || value["worker_id"].length > MAX_WORKER_ID_CHARS ||
        !isNonceHex(value["nonce"])) {
      return false;
    }
    for (const [ field, pattern ] of resultHexFields) {
      const hex = value[field];
      if (hex !== undefined && (typeof hex !== "string" || !pattern.test(hex))) { return false; }
    }
    const plainProof = value["plain_proof"];
    if (plainProof !== undefined && (typeof plainProof !== "string" || plainProof.length > MAX_PEARL_PROOF_BASE64)) {
      return false;
    }
    const adjustmentFactor = value["adjustment_factor"];
    // A uint32 has at most ten decimal digits, all representable exactly as a Number.
    return adjustmentFactor === undefined || (typeof adjustmentFactor === "string" &&
      /^[1-9]\d{0,9}$/.test(adjustmentFactor) && Number(adjustmentFactor) <= 0xffffffff);
  }

  // Nonce progress belongs only to the current job. Shares may also match one earlier job on the
  // active connection, provided the pool still accepts them and none is awaiting a reply.
  /** @param {PoolConfig} pool @param {Pick<WorkerResult, "job_id" | "job_token">} value
   * @param {boolean} [allowEarlier] */
  function matchingPoolJob(pool, value, allowEarlier = false) {
    /** @param {PoolJob} job */
    const matches = (job) => job.job_token === value.job_token && String(job.job_id) === String(value.job_id);
    if (pool.last_job && matches(pool.last_job)) { return pool.last_job; }
    if (!allowEarlier || pool.retention_disabled || pool.pending_retained_share) { return null; }
    return pool.retained_jobs?.find(matches) ?? null;
  }

  // Submit a worker's share in the dialect of the pool job that produced it, which is the pool's current job or a
  // retained earlier job. Ignore stale results and log malformed results.
  /** @param {WorkerEvent} msg */
  function handleResult(msg) {
    if (!isWorkerResult(msg.value)) { return invalidWorkerMessage(); }
    const v = msg.value;
    const pool_id = Number(v.pool_id);
    const pool = workerPool(pool_id);
    if (!pool) { return invalidWorkerMessage(); }
    const job = matchingPoolJob(pool, v, pool_id === opt.pool_ids.active);
    if (!job) { return; }
    const jobId = job.job_id;
    if (typeof jobId !== "string" && typeof jobId !== "number") { return invalidWorkerMessage(); }
    const submitMode = job.submit_mode;
    const retainedMode = job === pool.last_job ? undefined : (submitMode ?? "login");
    const nativeResult = job.submit_result === true && typeof v.hash === "string" ? v.hash.toLowerCase() : null;
    const body = submission.shareSubmitBody(pool, job, jobId, v);
    if (!body) { return invalidWorkerMessage(); }
    if (submitMode === "ironfish") {
      return p.pool_write(pool_id, nativeResult === null ? body : { ...body, result: nativeResult });
    }
    if (submitMode === "cortex" || submitMode === "ethproxy") {
      // A worker can find another share before the prior response arrives. Distinct JSON-RPC IDs keep
      // those responses unambiguous even when a pool processes submissions concurrently.
      pool.pending_cortex_submit_ids ??= new Set();
      if (pool.pending_cortex_submit_ids.size >= MAX_PENDING_CORTEX_SUBMITS) {
        return h.log_err("Too many pending Cortex submissions");
      }
      const requestId = nextShareSubmitId();
      if (!retainedMode) { pool.pending_cortex_submit_ids.add(requestId); }
      body["id"] = requestId;
    }
    return p.pool_write(pool_id, {
      jsonrpc: "2.0", id: body["id"] ?? (retainedMode ? nextShareSubmitId() : 3), ...body,
      ...(body["method"] === "mining.submit" && nativeResult !== null ? { result: nativeResult } : {}),
    }, retainedMode);
  }

  // Store a pool job's furthest reported nonce. Re-dispatching that job (after a pool switch or a worker restart) resumes
  // there: each worker reports its next unsearched nonce, and its workers interleave below their reports.
  /** @param {WorkerEvent} msg */
  function handleLastNonce(msg) {
    const { pool_id, nonce, job_id, job_token } = msg.value;
    // Benchmark jobs have no pool; mining worker IDs are strings, unlike the active numeric ID.
    if (pool_id === "") { return; }
    const pool = workerPool(pool_id);
    if (!pool || !isNonceHex(nonce) || !isJobId(job_id) || !isJobToken(job_token)) { return invalidWorkerMessage(); }
    const job = matchingPoolJob(pool, { job_id, job_token });
    if (!job) { return; }
    if (job.noncebytes !== undefined &&
        !submission.isValidNonce(nonce, job.noncebytes, job.xn, job.algo === "beamhash3")) {
      return invalidWorkerMessage();
    }
    if (isNewerNonce(job.nonce, nonce)) { job.nonce = nonce; }
  }

  /** @param {unknown} previousNonce @param {string} nextNonce */
  function isNewerNonce(previousNonce, nextNonce) {
    if (isSafeIntegerAtLeast(previousNonce, 0)) {
      return BigInt(previousNonce) < BigInt("0x" + nextNonce);
    }
    return !isNonceHex(previousNonce) || BigInt("0x" + previousNonce) < BigInt("0x" + nextNonce);
  }

  /** @param {{thread_id: number}} msg */
  function expectedTestThreads(msg) {
    const threads = h.get_dev_threads(opt.job.dev);
    if (isRandomXAlgo(opt.job.algo)) {
      if (!validThreadId(msg.thread_id, opt.job.dev)) { return 0; }
      let results = 0;
      for (const dev of opt.job.dev.split(",")) { results += h.get_dev_threads(dev) * h.get_dev_batch(dev); }
      return results;
    }
    return opt.job.algo === "c29" && test.result_hash_hex ? test.result_hash_hex.trim().split(/\s+/).length : threads;
  }

  // Collect one worker's test output; once every expected result arrived, compare and exit.
  /** @param {WorkerEvent} msg */
  function handleTestResult(msg) {
    const result = msg.value["result"];
    if (typeof result !== "string" || typeof test.result_hash_hex !== "string" ||
        !validThreadId(msg.thread_id, opt.job.dev)) {
      return invalidWorkerMessage();
    }
    const testThreads = expectedTestThreads(msg);
    test.result = (test.result ? test.result + " " : "") + result;
    if (++test.thread_tested < testThreads) { return; }

    if (!test.result_hash_hex.split("|").some((expected) => matchesTestResult(opt.job.algo, test.result, expected))) {
      fs.writeSync(2, "FAILED: " + test.result + " != " + test.result_hash_hex + " " + testThreads + "\n");
      return exit(1, false);
    }
    fs.writeSync(1, "PASSED\n");
    return exit(0, false);
  }

  // Log the total once every worker of the current job reported, and feed a running benchmark.
  // Rates from a previous job configuration are discarded.
  /** @param {WorkerEvent} msg */
  function handleHashrate(msg) {
    const lastJob = getLastJob();
    const rawRate = msg.value["hashrate"];
    const rate = typeof rawRate === "string" && rawRate.trim() ? Number(rawRate) : Number.NaN;
    if (!lastJob || typeof lastJob.dev !== "string" ||
        !validThreadId(msg.thread_id, lastJob.dev) || !Number.isFinite(rate) || rate < 0) {
      return invalidWorkerMessage();
    }
    const jobIdentity = [ lastJob.algo, lastJob.dev, lastJob.backend, lastJob.backend_request, lastJob.job_token ]
      .map((value) => typeof value === "string" ? value : "")
      .join("\u0000");
    if (hashrateJobIdentity !== jobIdentity) {
      threadHashrates = Object.create(null);
      hashrateJobIdentity = jobIdentity;
    }
    threadHashrates[msg.thread_id] = rate;
    if (rate > 0) {
      deviceFailures.delete(msg.thread_id);
      v4UnsupportedThreads.delete(msg.thread_id);
    }
    // Threads idle on a V4 job send no rate; the others still report their total.
    let idleThreads = 0;
    for (const thread of v4UnsupportedThreads.keys()) {
      if (isV4Idle(lastJob, thread) && !(thread in threadHashrates)) { ++idleThreads; }
    }
    if (Object.keys(threadHashrates).length + idleThreads < h.get_dev_threads(lastJob.dev)) { return; }

    const rates = Object.values(threadHashrates);
    const totalHashrate = rates.reduce((total, rate) => total + rate, 0);
    const threadRates = rates.map(h.formatHashrate).join(", ");
    const backend = lastJob.backend_request === "auto" && lastJob.backend !== "auto"
      ? `auto[${lastJob.backend}]` : lastJob.backend;
    // Bare cpu uses XMRig; numbered cpu devices use SYCL and still need the backend label.
    const devices = hashrateDevices(lastJob);
    const device = gpuTuning.isNativeCpuOnly(lastJob.dev, lastJob.algo) ? devices : `${devices}:${backend}`;
    h.log("Algo " + lastJob.algo + " (" + device + ") hashrate: " +
        h.formatHashrate(totalHashrate) + " (" + threadRates + ")");
    threadHashrates = Object.create(null);
    return getAlgoParamsBenchCallback()?.(totalHashrate);
  }

  /** @param {unknown} thread_id @param {string} dev @returns {thread_id is number} */
  function validThreadId(thread_id, dev) {
    return isSafeIntegerAtLeast(thread_id, 0) && thread_id < h.get_dev_threads(dev);
  }

  // Log a device failure of a live job with its recovery: restart the workers after a backoff, or exit once they keep
  // failing (see DEVICE_RESTART_DELAYS_MS).
  /** @param {number} threadId @param {string} error */
  function recoverDeviceFailure(threadId, error) {
    if (restartPending) { return h.log_err(error); }
    const now = performance.now();
    const failures = (deviceFailures.get(threadId) || []).filter((time) => now - time < DEVICE_FAILURE_WINDOW_MS);
    failures.push(now);
    deviceFailures.set(threadId, failures);
    if (failures.length >= DEVICE_FAILURE_LIMIT) {
      h.log_err(`${error}; workers failed ${failures.length} times without a hash, exiting for a service restart`);
      return exit(1);
    }
    const delay = DEVICE_RESTART_DELAYS_MS[failures.length - 1] ?? 0;
    h.log_err(`${error}; restarting compute workers in ${delay / 1000} s ` +
      `(attempt ${failures.length} of ${DEVICE_FAILURE_LIMIT - 1})`);
    restartPending = true;
    setTimeout(() => {
      restartWorkers().catch((/** @type {unknown} */ restartError) => {
        h.log_err("Compute worker restart failed: " + errorMessage(restartError));
        return exit(1);
      }).finally(() => { restartPending = false; });
    }, delay);
    return undefined;
  }

  // A worker error fails a test run, ends a running benchmark with rate 0, exits on a fatal worker
  // loss or any error of a direct benchmark, and restarts the workers of a live job after a device
  // failure; other errors are only logged.
  /** @param {WorkerEvent} msg */
  function handleWorkerError(msg) {
    if (msg.value["message"] === "Ignore duplicate job") { return; }
    const message = typeof msg.value["message"] === "string" ? msg.value["message"] : "Unknown error";
    const error = "Compute core error: " + JSON.stringify(message.slice(0, 1024));
    const lastJob = getLastJob();
    const callback = getAlgoParamsBenchCallback();
    const live = !test.result_hash_hex && !callback && isJobToken(lastJob?.job_token);
    if (live && PEARLHASH_V4_UNSUPPORTED.test(message)) {
      // A known thread is not logged again, and a late error of an earlier V4 job says nothing about a V3 job.
      if (lastJob?.pearlhash_cert_version !== 4 || isV4Unsupported(msg.thread_id)) { return undefined; }
      v4UnsupportedThreads.set(msg.thread_id, h.worker_generation());
      return h.log_err(`PearlHash V4 job: compute worker ${msg.thread_id} has no bit-exact FP8 route and mines ` +
        `nothing until the next V3 job (${error})`);
    }
    // A job the core refused leaves its pool's job unmined: that pool fails over as for a malformed job. The pool
    // ignores a token that is not its current job's, such as a later refusal of the same job by another worker.
    const refusedToken = msg.value["job_token"];
    if (live && msg.value["job_rejected"] === true && isJobToken(refusedToken)) { return failPoolJob(refusedToken, error); }
    // Only workers of a live job (it has a job token) restart; tests and benchmarks fail as before.
    if (live && msg.value["device_failed"] === true) {
      return recoverDeviceFailure(msg.thread_id, error);
    }
    h.log_err(error);
    if (test.result_hash_hex) { return exit(1); }
    if (callback) { return callback(0); }
    // A fatal worker loss leaves normal mining without a worker to recover. A worker of a direct benchmark sleeps after
    // any error (a failed device, a refused job), and nothing else would end it before its stall limit.
    if (msg.value["fatal"] === true || benchWatched(lastJob)) { return exit(1); }
    return undefined;
  }

  // Workers are watched only while they hash the active pool's current live job: not in tests and benchmarks, not while
  // a restart is pending, and not while they are paused because the active pool lost its job (a restart could not
  // resume it either).
  /** @param {MiningJob | null} job @returns {job is MiningJob & {dev: string}} */
  function workersWatched(job) {
    return !restartPending && !!job && typeof job.dev === "string" && isJobToken(job.job_token) &&
      opt.pools[opt.pool_ids.active]?.last_job?.job_token === job.job_token &&
      !test.result_hash_hex && !getAlgoParamsBenchCallback();
  }

  // Workers of a direct `mom bench` run are watched against their own report intervals (see BENCH_STALL_FACTOR) until
  // it closes: a worker draining its last batch on close is no stall.
  /** @param {MiningJob | null} job @returns {job is MiningJob & {dev: string}} */
  function benchWatched(job) { return directive === "bench" && !isExiting() && !!job && typeof job.dev === "string"; }

  /** @param {number} thread @param {number} now */
  function recordReport(thread, now) {
    const report = workerReports.get(thread);
    const reports = report?.reports ?? 0;
    const interval = report ? now - report.since : 0;
    // The first interval includes the job's setup: a measured interval between two reports replaces it.
    workerReports.set(thread, { since: now, reports: reports + 1,
      gap: report && reports >= 2 ? Math.max(report.gap, interval) : interval });
  }

  /** @param {string} algo @param {{reports: number, gap: number}} report @param {boolean} live */
  function stallLimitMs(algo, report, live) {
    if (!report.reports) { return WORKER_FIRST_REPORT_MS + (live ? 0 : benchSetupMs(algo)); }
    return live ? WORKER_STALL_MS : Math.max(BENCH_STALL_MIN_MS, BENCH_STALL_FACTOR * report.gap);
  }

  // Restart the workers of a live job whose thread went silent (see WORKER_STALL_MS), or end a direct benchmark whose
  // thread did (see BENCH_STALL_FACTOR). Fresh workers start new clocks.
  // While the workers are not watched, every clock starts over at each tick but keeps whether its thread has reported:
  // a pause is no silence, and a worker that hung before it does not get the first-report time again. The clock is
  // monotonic, so a wall-clock step or a suspend never reads as silence.
  function checkWorkerStalls() {
    const job = getLastJob();
    const generation = h.worker_generation();
    const now = performance.now();
    const live = workersWatched(job);
    if (generation !== watchedGeneration) {
      workerReports.clear();
      watchedGeneration = generation;
    } else if (live || benchWatched(job)) {
      const { algo, dev } = job;
      for (let thread = 0; thread < h.get_dev_threads(dev); ++thread) {
        const report = workerReports.get(thread) || { since: now, reports: 0, gap: 0 };
        workerReports.set(thread, report);
        // A thread idle on a V4 job is not silent: its clock starts when it hashes again.
        if (live && isV4Idle(job, thread)) {
          report.since = now;
          continue;
        }
        const silent = now - report.since;
        if (silent <= stallLimitMs(algo, report, live)) { continue; }
        const seconds = (/** @type {number} */ ms) => Math.round(ms / 1000);
        if (!live) {
          // The stalled worker cannot finish its own cleanup, so the exit deadline applies (exit's hung).
          h.log_err(`Compute worker ${thread} (${h.get_thread_dev(thread, dev)}) sent no hashrate for ` +
            `${seconds(silent)} s, ` + (report.reports ? `over ${BENCH_STALL_FACTOR} times its longest report ` +
            `interval of ${seconds(report.gap)} s` : "and none since the benchmark started") +
            ": its device stopped answering, ending the benchmark");
          exit(1, true, true);
          return;
        }
        // The replacement workers start their own clocks.
        workerReports.clear();
        recoverDeviceFailure(thread, `Compute worker ${thread} sent nothing for ${seconds(silent)} s`);
        break;
      }
    } else {
      for (const report of workerReports.values()) { report.since = now; }
    }
    scheduleWorkerWatchdog();
  }
  function scheduleWorkerWatchdog() {
    const timer = setTimeout(checkWorkerStalls, WORKER_WATCHDOG_MS);
    // The watchdog never keeps a finished miner process alive.
    if (timer && typeof timer === "object" && "unref" in timer && typeof timer.unref === "function") { timer.unref(); }
  }
  scheduleWorkerWatchdog();

  // handles messages sent to the master thread from worker threads
  /** @param {unknown} msg */
  function messageHandler(msg) {
    if (!h.is_worker_event(msg)) { return invalidWorkerMessage(); }
    const type = msg.type;
    // Only reports on a watched job count: a benchmark's last report says nothing about the live job after it. A direct
    // benchmark counts only hashrates, whose intervals measure its batch time.
    const job = getLastJob();
    const report = workersWatched(job) ? type === "hashrate" || type === "last_nonce" || type === "result"
      : benchWatched(job) && type === "hashrate";
    if (report && isSafeIntegerAtLeast(msg.thread_id, 0)) { recordReport(msg.thread_id, performance.now()); }
    const handler = ownValue(masterMessageHandlers, type);
    if (handler) { return handler(msg); }
    return h.log_err("Unknown compute core message type");
  }

  /** @type {Record<string, (message: WorkerEvent) => unknown>} */
  const masterMessageHandlers = {
    result:     handleResult,
    last_nonce: handleLastNonce,
    test:       handleTestResult,
    hashrate:   handleHashrate,
    error:      handleWorkerError,
  };

  return {
    benchSetupMs,
    expectedTestThreads,
    matchesTestResult,
    messageHandler,
    resetHashrates: () => {
      threadHashrates = Object.create(null);
      hashrateJobIdentity = null;
    },
  };
};
