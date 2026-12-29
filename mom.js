// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

"use strict";

const h = require("./helper.js");

// Worker processes stop here after cluster_process() initializes the compute-core side. Keeping the
// application inside this branch avoids constructing the pool and controller runtime in every worker.
if (!h.cluster_process()) {
  const fs = require("node:fs");
  const os = require("node:os");
  const compilerPolicy = require("./compiler-policy.js");
  const gpuTuning = require("./gpu-tuning.js");
  const { normalizeAlgoName, DEFAULT_BENCH_ALGOS, MONERO_OCEAN_ALGOS } = require("./miner/algorithms");
  const { isObject, errorMessage, isPositiveNumber, ownValue } = require("./helper/validate");
  const o = require("./opts.js");
  const p = require("./pool.js");
  global.opt = o.create_default_opts();

  /** @type {ComputeCore | null} */
  let computeCore = null;
  /** @type {Promise<void>} */
  let computeCoreClose = Promise.resolve();
  /** @type {((hashrate: number) => unknown) | null} */
  let algoParamsBenchCallback = null; // used to record algo_params bench data
  /** @type {MiningJob | null} */
  let lastJob = null;
  /** @type {string | null} */
  let directive = null;
  // A controlling test harness drives mine and bench through stdin and owns their exit deadline.
  const controlStdin = process.env["MOM_BENCHMARK_CONTROL_STDIN"] === "1";
  /** @type {MinerTestState} */
  const test = { result_hash_hex: null, thread_tested:   0, result:          "" };
  let exiting = false;

  const WORKER_CLOSE_GRACE_MS = 3000;
  const PROCESS_EXIT_GRACE_MS = 5000;

  // Exit through the native core's exit hook once buffered stdout and stderr have been written.
  /** @param {number} code */
  function exitAfterFlush(code) {
    const finish = () => { h.exit_now(code); };

    setImmediate(() => { process.stdout.write("", () => { process.stderr.write("", finish); }); });
  }

  function closeComputeCore() {
    if (!computeCore) { return; }
    writeMsrs();
    computeCore.emit_to("close");
    computeCore = null;
  }

  // Shut down once: restore MSRs, close the core and workers, then exit. With force, a deadline
  // ends a hung cleanup unless a controlling test harness owns that deadline; with hung (a worker
  // stuck on its device can never clean up) the deadline applies under a harness too. A controlled
  // mine waits for the core, the workers, and pending share replies before exiting.
  /** @param {number} code @param {boolean} [force] @param {boolean} [hung] @returns {false} */
  function exit(code, force = true, hung = false) {
    const harnessOwnsDeadline = !hung && (((directive === "bench" || directive === "mine") && controlStdin) ||
      (directive === "test" && process.env["MOM_GPU_TEST_GRACEFUL_ONLY"] === "1"));
    const controlledMine = directive === "mine" && controlStdin;
    // A second exit() (e.g. SIGINT during shutdown) must not re-run teardown; just honor force.
    if (exiting) {
      if (force && !harnessOwnsDeadline) { exitAfterFlush(code); }
      return false;
    }
    exiting = true;
    // Explicitly controlled tests/benchmarks own the outer deadline; avoid nested forced cleanup.
    const coreClose = controlledMine ? computeCoreClose : null;
    closeComputeCore();
    const workerTargets = h.closeWorkers(force && !harnessOwnsDeadline ? WORKER_CLOSE_GRACE_MS : null);
    process.exitCode = code;
    if (controlledMine) {
      // Mine mode's controller still owns pool sockets and timers, so terminate it only after native
      // core and workers complete their natural cleanup; controller teardown releases its resources.
      Promise.all([ coreClose, ...workerTargets.map(h.waitForWorkerClose) ]).then(() => p.waitForPendingShares())
        .then(() => exitAfterFlush(/** @type {number} */ (process.exitCode ?? code)));
      return false;
    }
    if (force && !harnessOwnsDeadline) { setTimeout(() => exitAfterFlush(code), PROCESS_EXIT_GRACE_MS).unref(); }
    return false;
  }

  /** @param {string} msg @returns {false} */
  function errorExit(msg) {
    h.log_err(msg);
    return exit(1);
  }

  const submission = require("./miner/submission");
  const parseArgs = require("./miner/cli")({ o, opt: global.opt, normalizeAlgoName });
  directive = parseArgs(process.argv, test);
  if (directive === "mine") {
    const warning = o.primary_pool_warning(global.opt);
    if (warning) { h.log(warning); }
  }

  const {
    benchSetupMs, expectedTestThreads, matchesTestResult, messageHandler, resetHashrates,
  } = require("./miner/messages")({
    fs, h, p, opt: global.opt, submission, test, directive, exit, isExiting: () => exiting, getLastJob: () => lastJob,
    getAlgoParamsBenchCallback: () => algoParamsBenchCallback, restartWorkers,
    failPoolJob: (jobToken, message) => p.fail_pool_job(jobToken, message, setJob), setTimeout,
  });

  const {
    writeMsrs, requestedJobBackend, jobBackend, resolvedDeviceList, configuredTuning,
    recreateWorkers, restartLiveJob, setJob, prepareTestJob, prepareBenchmarkJob,
  } = require("./miner/jobs")({
    h, opt: global.opt, process, compilerPolicy, gpuTuning,
    messageHandler, isExiting: () => exiting,
    getComputeCore: () => computeCore,
    getLastJob: () => lastJob,
    setLastJob: (job) => { lastJob = job; },
  });

  // Replace the workers after a device failure: only a fresh process gets a fresh device context. The old workers may
  // still hold the lost context's allocations, so wait (bounded) for them to exit before the new ones allocate; the
  // wait also collects the progress they report on close, which the resent job resumes past.
  /** @returns {Promise<void>} */
  function restartWorkers() {
    const failedJob = lastJob;
    if (exiting || !failedJob) { return Promise.resolve(); }
    return h.waitForWorkersExit(h.closeWorkers(WORKER_CLOSE_GRACE_MS)).then(() => restartLiveJob(failedJob));
  }

  // Both benchmarks use the selected MSR preset, even when job preparation resolved an algorithm alias.
  /** @param {string} algo @param {NativeJob} job */
  function startBenchmark(algo, job) {
    writeMsrs(algo);
    lastJob = job;
    h.messageWorkers({ type: "bench", job });
  }

  // Benchmark one algorithm on its configured (or the given) devices and call cb once with the mean
  // of `samples` measured rates, or 0 on failure or timeout. Only one benchmark runs at a time: the
  // active one owns algoParamsBenchCallback, and a stale callback is ignored.
  /**
   * @param {string} algo
   * @param {(hashrate: number) => unknown} cb
   * @param {string | null} [dev]
   * @param {number} [samples]
   */
  function benchAlgo(algo, cb, dev = null, samples = 1) {
    if (exiting) { return; }
    const configured = ownValue(global.opt.algo_params, algo);
    const benchmarkDev = dev || configured?.dev;
    if (!benchmarkDev) { throw new Error(`No device is configured for ${algo}`); }
    const job = prepareBenchmarkJob({
      algo:     algo,
      dev:      benchmarkDev,
      blob_hex: global.opt.job.blob_hex,
      seed_hex: global.opt.job.seed_hex,
      pool_id:  "", // to drop last nonce messages from this job
    });
    recreateWorkers(algo, job.dev);
    // Live-size DAG/table builds (AlgorithmRecord.benchHeight) take ~30s on a fast GPU before the
    // 60s+ measurement window even starts, so the old 2 minute cap could cut off honest runs.
    // Intel and AMD CryptoNight-GPU workers need two complete windows to reach their steady rate on
    // both operating systems. Exclude those cold windows from profitability and tuning decisions.
    const gpuVendor = compilerPolicy.gpuFromEnv(process.env);
    const warmupSamples = algo === "cn/gpu" && [ "intel", "intel_igpu", "amd" ].includes(gpuVendor) ? 2 : 0;
    /** @type {number[]} */
    const rates = [];
    /** @param {number} hashrate */
    const finish = function(hashrate) {
      if (algoParamsBenchCallback !== record) { return; }
      algoParamsBenchCallback = null;
      resetHashrates();
      clearTimeout(timeout);
      return cb(hashrate);
    };
    /** @param {number} hashrate */
    const record = function(hashrate) {
      if (!(hashrate > 0)) { return finish(0); }
      rates.push(hashrate);
      if (rates.length < samples + warmupSamples) { return; }
      const measuredRates = rates.slice(warmupSamples);
      return finish(measuredRates.reduce((sum, rate) => sum + rate, 0) / measuredRates.length);
    };
    // Large Pearl profiles need two long dispatches before the first timed rate, then one per sample.
    const firstSampleMinutes = algo === "pearlhash" ? 6 : 4;
    const additionalSampleMinutes = algo === "pearlhash" ? 3 : 2;
    const timeout = setTimeout(function() {
      h.log_err("Benchmark " + algo + " algo (" + job.dev + ") timeout");
      return finish(0);
    }, benchSetupMs(algo) + (firstSampleMinutes +
      Math.max(0, samples + warmupSamples - 1) * additionalSampleMinutes)*60*1000);
    algoParamsBenchCallback = record;
    startBenchmark(algo, job);
  }

  const gpuAutotune = require("./miner/gpu-autotune")({ h, opt: global.opt, gpuTuning, benchAlgo: benchAlgo });

  // do global.opt.algo_params benchmarks if perf === null
  /** @param {() => unknown} cb */
  function benchAlgos(cb) {
    // Only the benchmarked algorithm's perf changes during the loop, so the queue is fixed up front.
    const algos = Object.keys(global.opt.algo_params).filter((algo) =>
      (global.opt.bench_algo_params === 2 || DEFAULT_BENCH_ALGOS.has(algo)) &&
      ownValue(global.opt.algo_params, algo)?.perf === null);
    if (algos.length) { h.log("Doing algo benchmarks..."); }
    h.repeat(function(next) {
      const algo = algos.shift();
      if (!algo) {
        // This is an explicitly expensive first-run action, not a persistent mining mode.
        global.opt.gpu_tune = 0;
        return cb();
      }
      const benchmark = () => benchAlgo(algo, function(hashrate) {
        const params = ownValue(global.opt.algo_params, algo);
        if (!params) { throw new Error(`Missing benchmark parameters for ${algo}`); }
        params.perf = hashrate;
        return next();
      });
      if (global.opt.gpu_tune) { return gpuAutotune.tuneAlgo(algo, benchmark); }
      return benchmark();
    });
  }

  function saveConfig() {
    const saveFile = global.opt.save_config;
    if (!saveFile) { return; }
    h.log("Saving config file to " + saveFile);
    try {
      fs.writeFileSync(saveFile, JSON.stringify(o.saved_config(global.opt), null, 2), { mode: 0o600 });
      if (process.platform !== "win32") { fs.chmodSync(saveFile, 0o600); }
    } catch {
      h.log_err("Error saving " + saveFile + " file");
    }
  }

  // Start the pool timers only once the final primary and donation IDs are known.
  function schedulePoolTimers() {
    const { pools, pool_ids, pool_time } = global.opt;
    setInterval(() => {
      let goodShares = 0, badShares = 0;
      for (const pool of pools) {
        goodShares += pool.good_shares;
        badShares += pool.bad_shares;
      }
      h.log("Accepted (" + goodShares + ") / Rejected (" + badShares + ") shares");
    }, pool_time.stats * 1000);
    if (pools.length >= (pool_ids.donate === null ? 2 : 3)) {
      setInterval(() => {
        const { active, primary, donate } = pool_ids;
        if (primary !== null && active !== primary && active !== donate) { p.connect_pool_throttle(primary, setJob); }
      }, pool_time.primary_reconnect * 1000);
    }
    if (pool_ids.donate !== null) { setInterval(startDonationWindow, pool_time.donate_interval * 1000); }
  }

  // Open one donation window: allow and connect the donation pool, then switch away when it ends.
  function startDonationWindow() {
    const poolId = global.opt.pool_ids.donate;
    if (poolId === null) { return; }
    const pool = global.opt.pools[poolId];
    if (!pool) { return; }
    const duration = global.opt.pool_time.donate_length * 1000;
    const until = Date.now() + duration;
    pool.donation_until = until;
    p.connect_pool_throttle(poolId, setJob);
    setTimeout(function() {
      if (pool.donation_until !== until) { return; }
      pool.donation_until = 0;
      p.switch_pool(poolId, setJob);
    }, duration);
  }

  function donationAlgoParams() {
    return Object.fromEntries(Object.entries(global.opt.algo_params)
      .filter(([ algo, params ]) => MONERO_OCEAN_ALGOS.has(algo) && donationAlgoSupported(algo, params.dev) &&
      isPositiveNumber(params.perf)));
  }

  // Point the donation pool at the MoM proxy with the algorithms it may assign: the current fixed
  // algorithm when the proxy supports it, otherwise every measured MoneroOcean algorithm on the
  // selected devices. Without any, drop the donation pool.
  function configureDonationMining() {
    const poolId = global.opt.pool_ids.donate;
    if (poolId === null) { return; }
    const measured = donationAlgoParams();
    const primaryAlgo = normalizeAlgoName(global.opt.job.algo);
    // The unified proxy supports fixed PearlHash mining, but not MO profitability switching.
    const primaryParams = primaryAlgo && (MONERO_OCEAN_ALGOS.has(primaryAlgo) || primaryAlgo === "pearlhash")
      ? ownValue(global.opt.algo_params, primaryAlgo) || null : null;
    // Prefer the current proxy-supported algorithm so a short donation interval can reuse its setup.
    // For other external-pool algorithms, let MO choose among measured algos on the same devices.
    const selected = primaryParams && primaryAlgo && donationAlgoSupported(primaryAlgo, primaryParams.dev) ? {
      [primaryAlgo]: { ...primaryParams, perf: isPositiveNumber(primaryParams.perf) ? primaryParams.perf : 1 },
    } : measured;
    const selectedAlgos = Object.keys(selected);
    if (!selectedAlgos.length) {
      h.log1("Donation mining is disabled because no compatible benchmark is available");
      global.opt.pools.splice(poolId, 1);
      if (global.opt.pool_ids.primary !== null && global.opt.pool_ids.primary > poolId) {
        global.opt.pool_ids.primary--;
      }
      global.opt.pool_ids.donate = null;
      return;
    }
    const pool = global.opt.pools[poolId];
    if (!pool) { throw new Error(`Unknown donation pool ${poolId}`); }
    // Route every donation algorithm through the unified MO proxy endpoint. Endpoint settings a
    // config gave this pool (TLS pins, nicehash mode, protocol, worker) cannot apply to the proxy.
    Object.assign(pool, o.donation_pool_create(), { algo_params: selected, donation_until: 0 });
  }

  // Save the config, finish option setup, and connect to the primary pool with periodic timers.
  function startMining() {
    if (exiting) { return; }
    saveConfig();
    h.log2("Options: " + JSON.stringify(o.redacted_options(global.opt)));
    o.set_internal_opts(global.opt);
    h.log3("Internal options: " + JSON.stringify(o.redacted_options(global.opt)));
    configureDonationMining();
    const primaryPool = global.opt.pool_ids.primary;
    if (primaryPool === null) { throw new Error("Primary pool is not configured"); }
    global.opt.pool_ids.active = primaryPool;
    p.connect_pool_throttle(primaryPool, setJob);
    schedulePoolTimers();
  }

  function onExitSignal() {
    if (controlStdin) { process.stdin.destroy(); }
    exit(0, true);
  }

  // Controlled tests may close mine or bench through this pipe. Windows emulates SIGTERM by terminating only the
  // parent, so an explicit close lets compute workers and N-API/SYCL cleanup hooks run before the process exits.
  function installControlPipe() {
    if (!controlStdin) { return; }
    // A line above 64 bytes also closes: the pipe carries nothing else.
    h.readBoundedUtf8Lines(process.stdin, {
      maxBytes: () => 64,
      onLine(line) {
        if (exiting) { return false; }
        if (line.trim() !== "close") { return true; }
        onExitSignal();
        return false;
      },
      onLimit() { if (!exiting) { onExitSignal(); } },
    });
    process.stdin.resume();
  }

  const {
    detectCpu, useMsrTuning, addAlgoParams, publicAlgoParams, prepareAlgoParams, donationAlgoSupported,
  } = require("./miner/environment")({
    fs, os, process, opt: global.opt, compilerPolicy, gpuTuning, normalizeAlgoName,
    requestedJobBackend, jobBackend, resolvedDeviceList, configuredTuning,
  });

  function startAfterAlgoParams() {
    try {
      if (!prepareAlgoParams()) { return errorExit("No supported algorithms for the selected mining devices"); }
    } catch (error) {
      return errorExit(errorMessage(error));
    }
    if (global.opt.bench_algo_params !== 0) { return benchAlgos(startMining); }
    return startMining();
  }

  // Create the controller's control core once. Late core errors (for example a refused write_msr)
  // are logged instead of crashing when no request is waiting for a response.
  function createComputeCore() {
    if (computeCore) { return computeCore; }
    // The control core performs device discovery/MSR work before an algorithm worker exists. A
    // package launcher already selected an addon and matching runtime; preserve that atomic choice.
    // A source or standalone-native launch needs that policy choice here; native mode selects a
    // linked compiler key, never an addon. A real algorithm name is deliberately not used:
    // overrides belong only to hashing workers.
    if (globalThis.__momNativeCore !== undefined || !process.env["MOM_NATIVE_PATH"]) {
      const controlEnv = compilerPolicy.workerEnv("__control__", process.env, process.platform);
      if (controlEnv["MOM_NATIVE_PATH"]) {
        controlEnv["MOM_NATIVE_PATH_LAUNCHER_DEFAULT"] = controlEnv["MOM_NATIVE_PATH"];
      }
      Object.assign(process.env, controlEnv);
    }
    const core = h.create_core();
    computeCore = core;
    // Native command failures after startup (for example write_msr under kernel lockdown) have no
    // requestCore listener; log them instead of letting EventEmitter throw on "error".
    core.from.on("error", (error) => {
      if (core.from.listenerCount("error") === 1) { h.log_err("Compute core error: " + errorMessage(error)); }
    });
    computeCoreClose = new Promise((resolve) => core.from.once("close", () => {
      if (process.exitCode == null) { process.exitCode = 0; }
      resolve();
    }));
    return core;
  }

  // Register both listeners before sending. Either response detaches both, including during shutdown.
  /** @param {string} name @param {object} payload
   * @param {(value: unknown) => unknown} onResult @param {(error: unknown) => unknown} onError */
  function requestCore(name, payload, onResult, onError) {
    const core = createComputeCore();
    /** @param {(value: unknown) => unknown} callback */
    const respond = callback => (/** @type {unknown} */ value) => {
      core.from.removeListener(name, handleResult);
      core.from.removeListener("error", handleError);
      if (!exiting) { callback(value); }
    };
    const handleResult = respond(onResult), handleError = respond(onError);
    core.from.once(name, handleResult);
    core.from.once("error", handleError);
    core.emit_to(name, payload);
  }

  // Save the current MSRs for exit. Without readable MSRs, clearing the defaults disables both
  // preset writes and restoration while allowing mining or benchmarking to continue.
  /** @param {() => unknown} next */
  function readMsrThen(next) {
    const unavailable = (/** @type {unknown} */ error = undefined) => {
      if (error) { h.log("Can't access MSR: " + JSON.stringify(errorMessage(error))); }
      global.opt.default_msrs = {};
      return next();
    };
    if (!useMsrTuning()) { return unavailable(); }
    return requestCore("read_msr", h.pack_msr(global.opt.default_msrs), function(v) {
      if (!isStringRecord(v)) { return errorExit("Malformed MSR response"); }
      global.opt.default_msrs = h.unpack_msr(v);
      return next();
    }, unavailable);
  }

  /** @param {unknown} value @returns {value is Record<string, string>} */
  function isStringRecord(value) {
    return isObject(value) && Object.values(value).every((entry) => typeof entry === "string");
  }

  // Ask the control core for discovery's per-algorithm device hints. A core error or malformed
  // reply ends the run, reported under `failure`.
  /** @param {string} failure @param {(params: Record<string, string>) => unknown} onParams */
  function requestAlgoParams(failure, onParams) {
    /** @param {unknown} error */
    const fail = (error) => errorExit(failure + ": " + JSON.stringify(errorMessage(error)));
    return requestCore("algo_params", detectCpu(), (params) => isStringRecord(params)
      ? onParams(params) : fail("Malformed algorithm parameters response"), fail);
  }

  // For bench/test, fill missing GPU primary tuning and resolve an auto GPU backend from the core's
  // device discovery before starting; otherwise start immediately.
  /** @param {"test" | "bench"} mode */
  function startDirectJob(mode) {
    const algo = normalizeAlgoName(global.opt.job.algo);
    if (!algo) { throw new Error("A mining algorithm is required"); }
    const needsTuning = gpuTuning.needsPrimaryTuning(global.opt.job.dev, algo);
    const saved = algo === "pearlhash" ? ownValue(global.opt.algo_params, algo)?.dev : undefined;
    const autoGpuBackend = requestedJobBackend(algo) === "auto" &&
      gpuTuning.parseDeviceList(global.opt.job.dev, algo).some((entry) => entry.device.startsWith("gpu"));
    /** @param {Record<string, string>} params */
    const dispatch = (params) => {
      const raw = params[algo];
      if (needsTuning && !raw) {
        return errorExit(`No automatic GPU tuning is available for ${algo} on the selected device`);
      }
      if (needsTuning || algo === "pearlhash") {
        global.opt.job.dev = resolvedDeviceList(algo, global.opt.job.dev, needsTuning && raw ? raw : [],
          configuredTuning(algo), saved);
      }
      if (autoGpuBackend) { addAlgoParams(params); }
      const { dev_request: _devRequest, ...options } = global.opt.job;
      const prepare = mode === "test" ? prepareTestJob : prepareBenchmarkJob;
      const job = prepare({ ...options, algo });
      recreateWorkers(algo, job.dev);
      if (mode === "test") { return h.messageWorkers({ type: "test", job }); }
      return readMsrThen(() => startBenchmark(algo, job));
    };
    // Explicit intensity does not resolve a device-dependent backend. Use the same discovery
    // hints as mining so bench/test do not silently select a different runtime.
    if (!needsTuning && !autoGpuBackend) { return dispatch({}); }
    return requestAlgoParams("Can't derive automatic GPU tuning", dispatch);
  }

  if (directive === "mine" || directive === "bench") {
    h.onExitSignals(onExitSignal, process);
    installControlPipe();
  }
  switch (directive) {
    case "mine":
      requestAlgoParams("Can't detect algo params", function(params) {
        addAlgoParams(params);
        return readMsrThen(startAfterAlgoParams);
      });
      break;

    case "test":
    case "bench":
      startDirectJob(directive);
      break;

    case "algos":
      requestAlgoParams("Can't detect algorithms", function(params) {
        fs.writeSync(1, "MOM_ALGORITHMS " + JSON.stringify(publicAlgoParams(params)) + "\n");
        return exit(0);
      });
      break;
    default:
      break;
  }

  module.exports.__test = {
    expectedTestThreads, matchesTestResult, messageHandler, publicAlgoParams, startDonationWindow,
  };
}
