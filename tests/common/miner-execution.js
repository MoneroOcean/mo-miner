"use strict";


module.exports = ({
  compilerPolicy, getAutoAlgoParams, runNode, formatFailure, emitGitHubError,
  isMissingGpuOutput, spawnMiner, appendOutput, createRunResult, killProcessTree,
  medianHashrate, hashrateUnitMultipliers, escapeRegExp, parseFormattedHashrate,
  setTimeout: schedule, clearTimeout: cancel,
}) => {
  const BENCHMARK_SHUTDOWN_GRACE_MS = 30 * 1000;
  const BENCHMARK_TEST_MARGIN_MS = 60 * 1000;

  async function resolveBenchJob(definition) {
    const job = { ...definition.job };
    if (!definition.autoDev) { return { job }; }

    const algoParams = await getAutoAlgoParams(definition.env || {});
    const reported = algoParams[job.algo];
    if (reported) {
      Object.assign(job, compilerPolicy.parseReportedAlgoParam(reported));
      return { job };
    }

    if (definition.gpu) { return { skipped: true, reason: "GPU device is not available in this environment" }; }

    throw new Error(`No auto device config detected for ${job.algo}`);
  }

  function expectedHash(definition) {
    if (definition.expected === undefined) { throw new Error(`Vector ${definition.name} has no expected hash`); }
    return Array.isArray(definition.expected) ? definition.expected.join("|") : definition.expected;
  }

  async function maybeDebugRerun(definition, args, result) {
    if (process.platform !== "win32" || process.env["MOM_DEBUG_STARTUP"] ||
        result.error?.message?.startsWith("Timed out after")) { return result; }

    const debugResult = await runNode(args, {
      timeoutMs: definition.timeoutMs,
      env: { ...definition.env, MOM_DEBUG_STARTUP: "1" },
    });
    return {
      ...result,
      stderr: [
        result.stderr,
        "Debug rerun:",
        formatFailure(`${definition.name} debug rerun`, args, debugResult),
      ].filter(Boolean).join("\n"),
    };
  }

  function minerReportedPass(definition, result) {
    const output = `${result.stdout}\n${result.stderr}`;
    if (!result.stdout.includes("PASSED") || /\bFAIL(?:ED)?\b/.test(output)) { return false; }
    const backend = definition.job.backend;
    if (definition.job.algo !== "pearlhash" || !definition.gpu ||
        ![ undefined, "auto", "native", "sycl-native" ].includes(backend)) { return true; }
    const lines = output.split(/\r?\n/);
    return (lines.includes("PEARLHASH_TEST search_checksum_match=true") &&
      lines.includes("PEARLHASH_TEST jackpot_match=true")) ||
      (lines.includes("PEARLHASH_TEST reference_search=true") &&
       lines.some(line => /^PEARLHASH_TEST search=sycl cert_version=\d+ host_seeds_match=true$/.test(line)));
  }

  async function runMinerTest(definition) {
    const job = { ...definition.job };
    const args = [ "mom.js", "test", job.algo, expectedHash(definition), "--job", JSON.stringify(job) ];
    let result = await runNode(args, { timeoutMs: definition.timeoutMs, env: definition.env });

    if (!result.error && definition.gpu && isMissingGpuOutput(result)) {
      return { skipped: true, reason: "Requested SYCL device is not available in this environment" };
    }

    const failed = result.error || result.code !== 0;
    if (!failed && minerReportedPass(definition, result)) { return { skipped: false }; }

    if (failed) { result = await maybeDebugRerun(definition, args, result); }
    const reason = failed ? "failed" : "did not report a clean pass";
    const message = formatFailure(`${definition.name} ${reason}`, args, result);
    emitGitHubError(definition.name, message);
    throw new Error(message);
  }

  async function runMinerBench(definition) {
    const resolved = await resolveBenchJob(definition);
    if ("skipped" in resolved) { return resolved; }

    const job = resolved.job;
    const args = [ "mom.js", "bench", job.algo, "--job", JSON.stringify(job) ];
    const sampleCount = benchSampleCount(definition);
    const unitPattern = Object.keys(hashrateUnitMultipliers).map(escapeRegExp).join("|");
    const hashratePattern = new RegExp(
      `Algo ${escapeRegExp(job.algo)} \\(([^)]*)\\) hashrate: ([0-9.]+)\\s+(${unitPattern})`, "g"
    );
    const samples = [], outputs = createRunResult();
    let dev = job.dev;

    for (let i = 0; i < sampleCount; i++) {
      const sample = await runBenchSample(definition, args, hashratePattern);
      if ("skipped" in sample) { return sample; }
      samples.push(sample.hashrate);
      dev = sample.dev || dev;
      appendOutput(outputs, "stdout", sample.stdout);
      appendOutput(outputs, "stderr", sample.stderr);
    }
    const hashrate = medianHashrate(samples);
    if (hashrate === undefined) { throw new Error("Benchmark produced no hashrate samples"); }
    return { hashrate, samples, dev, stdout: outputs.stdout, stderr: outputs.stderr };
  }

  function runBenchSample(definition, args, hashratePattern) {
    return new Promise((resolve, reject) => {
      const child = spawnMiner(args, {
        ...definition.env,
        MOM_PERF_SAMPLES: undefined,
        MOM_BENCHMARK_CONTROL_STDIN: "1",
      });
      const result = createRunResult();
      let hashrate;
      let dev;
      let stopping = false;
      let settled = false;
      let shutdownTimer = null;
      const shutdownGraceMs = benchmarkShutdownGraceMs(definition);

      const stop = () => {
        if (stopping) { return; }
        stopping = true;
        // Measurement is complete; a long cooperative close must not overwrite a valid sample.
        cancel(timeout);
        shutdownTimer = schedule(() => {
          result.error = result.error || new Error(`Benchmark child did not exit after ${shutdownGraceMs}ms`);
          result.signal = result.signal || "SIGKILL";
          killProcessTree(child);
          child.stdout.destroy();
          child.stderr.destroy();
          finish();
        }, shutdownGraceMs);
        if (child.stdin?.writable) { child.stdin.write("close\n"); } else { killProcessTree(child, "SIGINT"); }
      };

      const finish = () => {
        if (settled) { return; }
        settled = true;
        cancel(timeout);
        if (shutdownTimer) { cancel(shutdownTimer); }
        if (!result.error && result.code === 0 && !result.signal && typeof hashrate === "number" && hashrate > 0) {
          return resolve({ hashrate, dev, stdout: result.stdout, stderr: result.stderr });
        }
        if (!result.error && definition.gpu && isMissingGpuOutput(result)) {
          return resolve({ skipped: true, reason: "GPU device is not available in this environment" });
        }
        reject(new Error(formatFailure(`${definition.name} did not report a clean hashrate sample`, args, result)));
      };

      const timeout = schedule(() => {
        result.error = new Error(`Timed out after ${benchSampleTimeoutMs(definition)}ms`);
        stop();
      }, benchSampleTimeoutMs(definition));

      const onData = (streamName, chunk) => {
        const incoming = result[streamName].slice(-32) + chunk.toString();
        appendOutput(result, streamName, chunk);
        if (/\bCompute core error:/u.test(incoming)) {
          result.error = result.error || new Error("Compute core error was reported");
          stop();
          return;
        }
        if (hashrate) { return; }
        const matches = [ ...`${result.stdout}\n${result.stderr}`.matchAll(hashratePattern) ];
        const match = matches.at(-1);
        if (!match) { return; }
        const matchDev = match[1];
        const matchValue = match[2];
        const matchUnit = match[3];
        if (!matchDev || !matchValue || !matchUnit) { return; }
        const rate = parseFormattedHashrate(matchValue, matchUnit);
        if (!Number.isFinite(rate) || rate <= 0) { return; }
        dev = matchDev;
        hashrate = rate;
        stop();
      };

      child.stdout.on("data", (chunk) => onData("stdout", chunk));
      child.stderr.on("data", (chunk) => onData("stderr", chunk));
      child.stdin?.on("error", (error) => { if (!stopping) { result.error = error; } });
      child.on("error", (error) => { result.error = error; });
      child.on("close", (code, signal) => {
        if (settled) { return; }
        result.code = code;
        result.signal = signal;
        finish();
      });
    });
  }

  function benchSampleCount(definition) {
    const samples = Number.parseInt(String(process.env["MOM_PERF_SAMPLES"] || definition.benchSamples || 1), 10);
    return Number.isFinite(samples) && samples > 0 ? samples : 1;
  }

  function benchSampleTimeoutMs(definition) { return definition.timeoutMs || 150 * 1000; }

  function benchmarkTimeoutMs(definition) { return benchSampleCount(definition) * benchSampleTimeoutMs(definition); }

  function benchmarkShutdownGraceMs(definition) {
    // Pearl drains the active search dispatch before processing close.
    return definition.job.algo === "pearlhash" ? 180 * 1000 : BENCHMARK_SHUTDOWN_GRACE_MS;
  }

  function benchmarkTestTimeoutMs(definition) {
    const cleanupBudget = definition.job.algo === "pearlhash"
      ? benchSampleCount(definition) * benchmarkShutdownGraceMs(definition) : 0;
    return benchmarkTimeoutMs(definition) + cleanupBudget + BENCHMARK_TEST_MARGIN_MS;
  }

  return { benchmarkTestTimeoutMs, benchmarkTimeoutMs, runMinerBench, runMinerTest };
};
