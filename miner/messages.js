"use strict";

const zlib = require("node:zlib");
const gpuTuning = require("../gpu-tuning");
const { isRandomXAlgo } = require("./algorithms");

const {
  MAX_PEARL_PROOF_BYTES, MAX_PEARL_PROOF_BASE64, MAX_WORKER_ID_CHARS, isJobId, isJobToken, isNonceHex,
} = require("../helper/worker-protocol");
const { decimalInteger, errorMessage, isObject, isSafeIntegerAtLeast, ownValue } = require("../helper/validate");
const MAX_HEADER_HASH_HEX_CHARS = 256 * 2;
// CompactSize plus the largest supported Equihash proof: (192,7) at 403 bytes.
const MAX_SOLUTION_HEX_CHARS = 403 * 2;
const MAX_EDGES_HEX_CHARS = 42 * 8;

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
 *   exit(code: number, force?: boolean): false,
 *   getLastJob(): MiningJob | null,
 *   getAlgoParamsBenchCallback(): ((hashrate: number) => unknown) | null,
 *   restartWorkers(): Promise<void>,
 *   setTimeout(callback: () => void, delay: number): unknown,
 * }} dependencies
 */
module.exports = ({
  fs, h, p, opt, submission, test, exit, getLastJob, getAlgoParamsBenchCallback, restartWorkers, setTimeout,
}) => {

  /** @type {Record<number, number>} */
  let threadHashrates = Object.create(null);
  /** @type {string | null} */
  let hashrateJobIdentity = null;
  const MAX_PENDING_CORTEX_SUBMITS = 4096;
  // Cortex and earlier-job submits use distinct IDs, starting above ctxc_submitLogin.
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
  // Thread ID -> when its silence started and whether it has reported, for the workers of watchedGeneration.
  /** @type {Map<number, {since: number, reported: boolean}>} */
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
    // ID 100 belongs to the concurrent ctxc_getWork request.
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

  /** @param {string} proof @returns {Buffer | null} */
  function decodePearlProof(proof) {
    if (proof.length > MAX_PEARL_PROOF_BASE64) { return null; }
    const raw = Buffer.from(proof, "base64");
    return raw.length > 0 && raw.length <= MAX_PEARL_PROOF_BYTES && raw.toString("base64") === proof ? raw : null;
  }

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
    for (const field of [ "commitment", "hash", "mix_hash" ]) {
      const hex = value[field];
      if (hex !== undefined && (typeof hex !== "string" || !/^[0-9a-f]{64}$/i.test(hex))) { return false; }
    }
    const headerHash = value["header_hash"];
    if (headerHash !== undefined) {
      if (typeof headerHash !== "string") { return false; }
      const rawHeaderHash = submission.hexWithoutPrefix(headerHash);
      if (rawHeaderHash.length > MAX_HEADER_HASH_HEX_CHARS || !/^[0-9a-f]{64,}$/i.test(rawHeaderHash)) { return false; }
    }
    const plainProof = value["plain_proof"];
    if (plainProof !== undefined && (typeof plainProof !== "string" || plainProof.length > MAX_PEARL_PROOF_BASE64)) {
      return false;
    }
    const jackpot = value["jackpot"];
    if (jackpot !== undefined && (typeof jackpot !== "string" || !/^[0-9a-f]{64}$/.test(jackpot))) { return false; }
    const adjustmentFactor = value["adjustment_factor"];
    if (adjustmentFactor !== undefined &&
        (typeof adjustmentFactor !== "string" || !/^[1-9]\d*$/.test(adjustmentFactor) ||
         !Number.isSafeInteger(Number(adjustmentFactor)) || Number(adjustmentFactor) > 0xffffffff)) {
      return false;
    }
    const solution = value["solution"];
    if (solution !== undefined &&
        (typeof solution !== "string" || solution.length > MAX_SOLUTION_HEX_CHARS ||
         !/^(?:[0-9a-f]{2})+$/i.test(solution))) {
      return false;
    }
    const edges = value["edges"];
    if (edges !== undefined &&
        (typeof edges !== "string" || edges.length > MAX_EDGES_HEX_CHARS || !/^(?:[0-9a-f]{8})+$/i.test(edges))) {
      return false;
    }
    return true;
  }

  /** @param {PoolConfig} pool @param {{job_id: unknown, job_token: unknown}} value */
  function matchingPoolJob(pool, value) {
    const job = pool.last_job;
    return job && job.job_token === value.job_token && String(job.job_id) === String(value.job_id) ? job : null;
  }

  // A recent job on the active connection whose work may still be accepted by the pool.
  /** @param {number} pool_id @param {PoolConfig} pool @param {WorkerResult} value */
  function retainedPoolJob(pool_id, pool, value) {
    if (pool_id !== opt.pool_ids.active || pool.retention_disabled || pool.pending_retained_share) { return null; }
    return pool.retained_jobs?.find((job) =>
      job.job_token === value.job_token && String(job.job_id) === String(value.job_id)) ?? null;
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
    const current = matchingPoolJob(pool, v);
    const job = current ?? retainedPoolJob(pool_id, pool, v);
    if (!job) { return; }
    const jobId = job.job_id;
    if (typeof jobId !== "string" && typeof jobId !== "number") { return invalidWorkerMessage(); }
    const submitMode = job.submit_mode;
    const retainedMode = current ? undefined : (submitMode ?? "login");
    const nativeResult = job.submit_result === true && typeof v.hash === "string" ? v.hash.toLowerCase() : null;
    const send = (/** @type {UnknownRecord} */ body) =>
      p.pool_write(pool_id, { jsonrpc: "2.0", id: body["id"] ?? (retainedMode ? nextShareSubmitId() : 3), ...body,
        ...(body["method"] === "mining.submit" && nativeResult !== null ? { result: nativeResult } : {}) }, retainedMode);
    const submit = (/** @type {unknown[] | UnknownRecord | null} */ params) => params
      ? send({ method: "mining.submit", params }) : invalidWorkerMessage();
    // The native worker may stringify IDs, so every dialect forwards the stored pool jobId.

    // PearlHash: relay each captured proof; distinct winning seeds can share a job/header.
    // Token matching above excludes stale work without suppressing subsequent proofs.
    if (submitMode === "pearlhash") { return submit(pearlhashSubmitParams(job, jobId, v)); }
    if (submitMode === "erg") { return submit(submission.ergSubmitParams(pool, job, v)); }
    if (submitMode === "verthash") { return submit([ pool.login, jobId, job.extranonce2, job.ntime, v.nonce ]); }
    if (submitMode === "echelon") { return submit(submission.nexaSubmitParams(pool, job, v)); }
    // ZIP-301 Equihash: mining.submit [worker, job_id, time, nonce2, compactSize-prefixed solution].
    // Rebuild nonce2 from the native search counter and the job's fixed nonce prefix/tail.
    if (submitMode === "zelhash") { return submit(submission.equihashSubmitParams(pool, job, v)); }
    // Iron Fish custom OBJECT Stratum v3: submit {miningRequestId, randomness (8-byte BE nonce)}.
    if (submitMode === "ironfish") {
      // Preserve the pool's request-ID type; the worker job_id is only used for matching.
      const message = { id: 2, method: "mining.submit",
        body: { miningRequestId: jobId, randomness: v.nonce },
        ...(nativeResult === null ? {} : { result: nativeResult }) };
      return p.pool_write(pool_id, message);
    }
    // Kaspa-family submit: mining.submit [wallet.worker, job_id, nonce_hex].
    // The native returns the winning 8-byte nonce as 16-hex big-endian (nonce_to_hex %016PRIx64); the
    // pool parses it big-endian with the extranonce as the leading bytes, which is exactly this layout.
    if (submitMode === "kaspa" || submitMode === "hoosat") {
      const params = [ pool.login, jobId, "0x" + v.nonce ];
      if (submitMode === "hoosat") {
        if (typeof v.hash !== "string") { return invalidWorkerMessage(); }
        params.push(v.hash);
      }
      return submit(params);
    }
    if (submitMode === "xelis") {
      // Preserve an opaque numeric pool ID; the worker string is used only to match the current job.
      return submit([ submission.loginWorker(pool).worker, jobId, v.nonce ]);
    }
    if (submitMode === "conflux") {
      const headerHash = resultHeaderHash(v, job);
      if (!headerHash) { return invalidWorkerMessage(); }
      return submit([ pool.login, jobId, "0x" + v.nonce, "0x" + headerHash ]);
    }
    if (submitMode === "cortex") {
      const headerHash = resultHeaderHash(v, job);
      if (!headerHash || typeof v.edges !== "string" || v.edges.length !== 42 * 8) { return invalidWorkerMessage(); }
      // C30 can find another proof before the prior response arrives. Distinct JSON-RPC IDs keep
      // those responses unambiguous even when a pool processes submissions concurrently.
      pool.pending_cortex_submit_ids ??= new Set();
      const pending = pool.pending_cortex_submit_ids;
      if (pending.size >= MAX_PENDING_CORTEX_SUBMITS) { return h.log_err("Too many pending Cortex submissions"); }
      const requestId = nextShareSubmitId();
      if (!retainedMode) { pending.add(requestId); }
      return send({ id: requestId, method: "ctxc_submitWork",
        params: [ "0x" + v.nonce, "0x" + headerHash, "0x" + v.edges ],
        worker: pool.worker || "mom" });
    }
    if (submitMode === "beam") {
      // Beam JSON-RPC `solution`: TOP-LEVEL {id, nonce(16hex), output(208hex=104B)}. The native emits the
      // nonce as the big-endian hex of the LE-stored 8-byte blob nonce, so reverse it back to the raw
      // blob byte order the pool (and the nonceprefix) expect. The 104-byte solution is already raw.
      if (typeof v.nonce !== "string" || typeof v.solution !== "string" || !/^[0-9a-f]{208}$/i.test(v.solution) ||
          !/^[0-9a-f]{16}$/i.test(v.nonce)) {
        return invalidWorkerMessage();
      }
      return send({ id: jobId, method: "solution", nonce: submission.reverseHexBytes(v.nonce), output: v.solution });
    }

    if (submitMode === "raven" || submitMode === "eth") {
      if (typeof v.mix_hash !== "string") { return invalidWorkerMessage(); }
      const headerHash = resultHeaderHash(v, job);
      if (!headerHash) { return invalidWorkerMessage(); }
      return submit([ pool.login, jobId, "0x" + v.nonce, "0x" + headerHash, "0x" + v.mix_hash ]);
    }
    const params = loginSubmitParams(job, jobId, v);
    return params ? send({ method: "submit", params }) : invalidWorkerMessage();
  }

  // PearlHash mining.submit object, re-encoding the proof with gzip when the pool advertised it;
  // null for a malformed result.
  /** @param {PoolJob} job @param {string | number} jobId @param {WorkerResult} v
   * @returns {UnknownRecord | null} */
  function pearlhashSubmitParams(job, jobId, v) {
    if (typeof v.plain_proof !== "string" || typeof v.jackpot !== "string" ||
        typeof v.adjustment_factor !== "string") { return null; }
    const rawProof = decodePearlProof(v.plain_proof);
    if (rawProof === null) { return null; }
    const gzip = job.pearlhash_proof_encodings?.includes("gzip") === true;
    let plainProof = v.plain_proof;
    if (gzip) {
      try {
        plainProof = zlib.gzipSync(rawProof).toString("base64");
      } catch {
        return null;
      }
    }
    return {
      job_id: jobId,
      plain_proof: plainProof,
      ...(gzip ? { proof_encoding: "gzip" } : {}),
      jackpot: v.jackpot,
      adjustment_factor: Number(v.adjustment_factor),
    };
  }

  // XMR `login` dialect submit params; the result's proof fields (hash, mix hash, commitment, or
  // cycle edges) select the extra fields. null for a malformed result or one without any proof.
  /** @param {PoolJob} job @param {string | number} jobId @param {WorkerResult} v
   * @returns {SubmitParams | null} */
  function loginSubmitParams(job, jobId, v) {
    if (!v.hash && !v.mix_hash && !v.commitment && !v.edges) { return null; }
    /** @type {SubmitParams} */
    const params = { job_id: jobId, nonce: v.nonce, id: v.worker_id };
    if (v.hash !== undefined) { params.result = v.hash; }
    if (v.mix_hash) {
      const headerHash = resultHeaderHash(v, job);
      params.mixhash = v.mix_hash;
      if (headerHash) { params.header_hash = headerHash; }
    }
    if (v.commitment) { params.commitment = v.commitment; }
    if (v.edges) {
      const proofsize = job.proofsize ?? 42;
      if (!Number.isSafeInteger(proofsize) || proofsize <= 0 || v.edges.length !== proofsize * 8) {
        return null;
      }
      params.pow = h.edge_hex2arr(v.edges);
      // for proofsize == 42 (Tari C29) we return nonce hex as usual
      if (params.pow.length !== 42) { params.nonce = Number.parseInt(v.nonce, 16); }
    }
    return params;
  }

  /** @param {WorkerResult} value @param {PoolJob} job */
  function resultHeaderHash(value, job) {
    const headerHash = value.header_hash || job.header_hash || job.blob || job.blob_hex;
    const raw = submission.hexWithoutPrefix(headerHash);
    return raw.length >= 64 && /^[0-9a-f]+$/i.test(raw) ? raw.slice(0, 64) : "";
  }

  // Store a pool job's furthest reported nonce. Re-dispatching that job (after a pool switch or a worker restart) resumes
  // there: each worker reports its next unsearched nonce, and its workers interleave below their reports.
  /** @param {WorkerEvent} msg */
  function handleLastNonce(msg) {
    const pool_id = msg.value["pool_id"];
    // Benchmark jobs have no pool; mining worker IDs are strings, unlike the active numeric ID.
    if (pool_id === "") { return; }
    const pool = workerPool(pool_id);
    const nonce = msg.value["nonce"];
    const job_id = msg.value["job_id"];
    const job_token = msg.value["job_token"];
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
    if (typeof previousNonce === "number" && Number.isSafeInteger(previousNonce) && previousNonce >= 0) {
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

  function collectedHashrate() {
    const rates = Object.values(threadHashrates);
    const totalHashrate = rates.reduce((total, rate) => total + rate, 0);
    const threadRates = rates.map(h.formatHashrate).join(", ");
    return { totalHashrate, threadRates };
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

    const hashrate = collectedHashrate();
    const backend = lastJob.backend_request === "auto" ? `auto[${lastJob.backend}]` : lastJob.backend;
    // Bare cpu uses XMRig; numbered cpu devices use SYCL and still need the backend label.
    const devices = hashrateDevices(lastJob);
    const device = gpuTuning.isNativeCpuOnly(lastJob.dev, lastJob.algo) ? devices : `${devices}:${backend}`;
    h.log("Algo " + lastJob.algo + " (" + device + ") hashrate: " +
        h.formatHashrate(hashrate.totalHashrate) + " (" + hashrate.threadRates + ")");
    threadHashrates = Object.create(null);
    const callback = getAlgoParamsBenchCallback();
    if (callback) { return callback(hashrate.totalHashrate); }
    return undefined;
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
  // loss, and restarts the workers of a live job after a device failure; other errors are only logged.
  /** @param {WorkerEvent} msg */
  function handleWorkerError(msg) {
    if (msg.value["message"] === "Ignore duplicate job") { return; }
    const message = typeof msg.value["message"] === "string" ? msg.value["message"] : "Unknown error";
    const error = "Compute core error: " + JSON.stringify(message.slice(0, 1024));
    const lastJob = getLastJob();
    if (PEARLHASH_V4_UNSUPPORTED.test(message) && !test.result_hash_hex && !getAlgoParamsBenchCallback() &&
        isJobToken(lastJob?.job_token)) {
      // A known thread is not logged again, and a late error of an earlier V4 job says nothing about a V3 job.
      if (lastJob?.pearlhash_cert_version !== 4 || isV4Unsupported(msg.thread_id)) { return undefined; }
      v4UnsupportedThreads.set(msg.thread_id, h.worker_generation());
      return h.log_err(`PearlHash V4 job: compute worker ${msg.thread_id} has no bit-exact FP8 route and mines ` +
        `nothing until the next V3 job (${error})`);
    }
    // Only workers of a live job (it has a job token) restart; tests and benchmarks fail as before.
    if (msg.value["device_failed"] === true && !test.result_hash_hex && !getAlgoParamsBenchCallback() &&
        isJobToken(getLastJob()?.job_token)) {
      return recoverDeviceFailure(msg.thread_id, error);
    }
    h.log_err(error);
    if (test.result_hash_hex) { return exit(1); }
    const callback = getAlgoParamsBenchCallback();
    if (callback) { return callback(0); }
    if (msg.value["fatal"] === true) {
      // A fatal worker loss leaves normal mining without a worker to recover.
      return exit(1);
    }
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

  // Restart the workers of a live job whose thread went silent (see WORKER_STALL_MS). Fresh workers start new clocks.
  // While the workers are not watched, every clock starts over at each tick but keeps whether its thread has reported:
  // a pause is no silence, and a worker that hung before it does not get the first-report time again. The clock is
  // monotonic, so a wall-clock step or a suspend never reads as silence.
  function checkWorkerStalls() {
    const job = getLastJob();
    const generation = h.worker_generation();
    const now = performance.now();
    if (generation !== watchedGeneration) {
      workerReports.clear();
      watchedGeneration = generation;
    } else if (!workersWatched(job)) {
      for (const report of workerReports.values()) { report.since = now; }
    } else {
      for (let thread = 0; thread < h.get_dev_threads(job.dev); ++thread) {
        const report = workerReports.get(thread) || { since: now, reported: false };
        workerReports.set(thread, report);
        // A thread idle on a V4 job is not silent: its clock starts when it hashes again.
        if (isV4Idle(job, thread)) {
          report.since = now;
          continue;
        }
        const silent = now - report.since;
        if (silent > (report.reported ? WORKER_STALL_MS : WORKER_FIRST_REPORT_MS)) {
          // The replacement workers start their own clocks.
          workerReports.clear();
          recoverDeviceFailure(thread, `Compute worker ${thread} sent nothing for ${Math.round(silent / 1000)} s`);
          break;
        }
      }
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
    // Only reports on a watched job count: a benchmark's last report says nothing about the live job after it.
    if ((type === "hashrate" || type === "last_nonce" || type === "result") && isSafeIntegerAtLeast(msg.thread_id, 0) &&
        workersWatched(getLastJob())) {
      workerReports.set(msg.thread_id, { since: performance.now(), reported: true });
    }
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
    expectedTestThreads,
    matchesTestResult,
    messageHandler,
    resetHashrates: () => {
      threadHashrates = Object.create(null);
      hashrateJobIdentity = null;
    },
  };
};
