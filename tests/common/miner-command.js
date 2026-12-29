"use strict";

const { spawn } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const compilerPolicy = require("../../compiler-policy");
const { formatHashrate } = require("../../helper/hash");
const { isObject } = require("../../helper/validate");


const repoRoot = path.join(__dirname, "..", "..");
const defaultReleaseExecutable = process.platform === "win32" ? "mom.exe" : "mom";
// Source and release parity use identical vectors. An explicit candidate must never silently
// fall back to Node or an older repository executable when it is missing or malformed.
const selectedExecutable = process.env["MOM_TEST_EXECUTABLE"];
if (selectedExecutable && (!path.isAbsolute(selectedExecutable) || !fs.existsSync(selectedExecutable) ||
    !fs.statSync(selectedExecutable).isFile())) {
  throw new Error("MOM_TEST_EXECUTABLE must name an existing absolute regular executable file");
}
const releaseExecutable = selectedExecutable || path.join(repoRoot, defaultReleaseExecutable);
// Once selected, disappearance is an execution error, never permission to switch back to Node.
const hasReleaseExecutable = Boolean(selectedExecutable) || fs.existsSync(releaseExecutable);
const ALGO_PARAMS_TIMEOUT_MS = 5 * 60 * 1000;
const MAX_CAPTURED_OUTPUT_BYTES = 1024 * 1024;
const outputBuffers = Symbol("outputBuffers");

function normalizeAlgoParamsEnv(env = {}) {
  const values = new Map();
  const normalizeKey = (rawKey) => process.platform === "win32" ? rawKey.toUpperCase() : rawKey;
  for (const [ rawKey, rawValue ] of Object.entries(process.env)) {
    const key = normalizeKey(rawKey);
    values.set(key, rawValue == null ? "" : String(rawValue));
  }
  for (const [ rawKey, rawValue ] of Object.entries(env)) {
    const key = normalizeKey(rawKey);
    if (rawValue === undefined) {
      values.delete(key);
      continue;
    }
    values.set(key, rawValue == null ? "" : String(rawValue));
  }
  return JSON.stringify([ ...values.entries() ].sort(([ left ], [ right ]) => left.localeCompare(right)));
}

function createAlgoParamsReportCache(probe) {
  const cache = new Map();
  return (env) => {
    const key = normalizeAlgoParamsEnv(env);
    const cached = cache.get(key);
    if (cached) { return cached; }
    const report = probe(env);
    cache.set(key, report);
    report.catch(() => {
      if (cache.get(key) === report) { cache.delete(key); }
    });
    return report;
  };
}

// Units printed by helper/hash.js formatHashrate; parsing them back is the test-side oracle.
const hashrateUnitMultipliers = { "PH/s": 1e15, "TH/s": 1e12, "GH/s": 1e9, "MH/s": 1e6, "KH/s": 1e3, "H/s": 1 };

function quoteCommand(runner) {
  return [ runner.command,
    ...runner.args ].map((arg) => (/^[A-Za-z0-9_./:=+-]+$/.test(arg) ? arg : JSON.stringify(arg)))
    .join(" ");
}

function parseFormattedHashrate(value, unit) {
  const rate = Number.parseFloat(value);
  const multiplier = hashrateUnitMultipliers[unit];
  return Number.isFinite(rate) && multiplier ? rate * multiplier : Number.NaN;
}

function medianHashrate(samples) {
  const sorted = [ ...samples ].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function formatOutput(label, text) { return text ? `\n${label}:\n${text.trimEnd()}` : `\n${label}: <empty>`; }

function formatFailure(title, args, result) {
  const exitStatus = result.error
    ? `error: ${result.error.message}`
    : `exit: ${result.code}${result.signal ? ` signal: ${result.signal}` : ""}`;

  return [
    title,
    `$ ${quoteCommand(resolveMinerCommand(args))}`,
    exitStatus,
    formatOutput("stdout", result.stdout),
    formatOutput("stderr", result.stderr),
  ].join("\n");
}

function emitGitHubError(title, message) {
  if (!process.env["GITHUB_ACTIONS"]) { return; }

  const escape = (value) => value.replace(/%/g, "%25").replace(/\r/g, "%0D").replace(/\n/g, "%0A");
  process.stderr.write(`::error title=${escape(title)}::${escape(message)}\n`);
}

function resolveMinerCommand(args) {
  if (hasReleaseExecutable && args[0] === "mom.js") { return { command: releaseExecutable, args: args.slice(1) }; }
  return { command: process.execPath, args };
}

function spawnAndExit(command, args, options = {}) {
  const child = spawn(command, args, {
    cwd: options.cwd || repoRoot,
    env: options.env ? { ...process.env, ...options.env } : process.env,
    stdio: "inherit",
  });

  child.on("exit", (code, signal) => {
    if (signal) { process.kill(process.pid, signal); }
    process.exit(code === null ? 1 : code);
  });

  child.on("error", (error) => {
    console.error(error.message);
    process.exit(1);
  });
}

function isInsideRsh() { return process.env["MOM_R_SH"] === "1" || fs.existsSync("/.dockerenv"); }

function shouldUseDirectNode() {
  return process.platform === "win32" || process.env["MOM_DEV_HOST"] === "1" || isInsideRsh() || hasReleaseExecutable;
}

function resolveRshRunner(testArgs, env) {
  const entries = Object.entries(env);
  const unsetArgs = entries.filter(([ , value ]) => value === undefined).flatMap(([ key ]) => [ "-u", key ]);
  const valueArgs = entries.filter((entry) => entry[1] !== undefined).map(([ key, value ]) => `${key}=${value}`);
  const envArgs = [ ...unsetArgs, ...valueArgs ];
  const args = envArgs.length ? [ "env", ...envArgs, "node", ...testArgs ] : [ "node", ...testArgs ];
  return { command: "./scripts/dev-container.sh", args };
}

function resolveNodeRunner(testArgs, env = {}) {
  if (shouldUseDirectNode()) { return { command: process.execPath, args: testArgs, env }; }

  if (fs.existsSync(path.join(repoRoot, "scripts/dev-container.sh"))) { return resolveRshRunner(testArgs, env); }

  return { command: "./docker-mom.sh", args: [ "node", ...testArgs ], env };
}

function isMissingGpuOutput(result) {
  const output = `${result.stdout}\n${result.stderr}`;
  if (result.error) { return false; }
  // A run that reported a clean pass clearly found its device; do not let
  // diagnostic stderr (e.g. a SYCL runtime buffer/info notice) misclassify it.
  if (result.stdout.includes("PASSED")) { return false; }
  // Preserve actionable compiler/JIT/crash diagnostics. Some of them mention a SYCL device in their surrounding worker
  // error, which the availability pattern below must not turn into a misleading "device unavailable" skip.
  if (/\[AdaptiveCpp Error\]|Code object construction failed|Worker \d+ exited unexpectedly|LLVM ERROR|fatal error/i
    .test(output)) { return false; }
  if (result.code === 0 && result.stdout.trim() === "" && result.stderr.trim() === "") { return true; }
  return [
    /Unknown compute platform gpu|No device of requested type|gpu[0-9]+.*not found/i,
    /No SYCL (?:GPU )?device(?: is)? (?:available|found)|SYCL (?:GPU )?device (?:is )?(?:unavailable|not found)/i,
    /No GPU(?:s| devices?)?(?: (?:are|is))? (?:available|found|detected)/i,
  ].some((pattern) => pattern.test(output));
}

function escapeRegExp(value) { return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

function childEnv(extra = {}) {
  const env = { ...process.env };
  for (const [ key, value ] of Object.entries(extra)) {
    if (value === undefined) { delete env[key]; } else { env[key] = value; }
  }
  if (process.platform !== "win32") { return env; }

  // Windows treats PATH case-insensitively. Prepend DLL search paths to the first spelling and discard aliases.
  const pathKey = Object.keys(env).find((key) => key.toLowerCase() === "path") || "Path";
  for (const key of Object.keys(env)) {
    if (key.toLowerCase() === "path" && key !== pathKey) { delete env[key]; }
  }
  const releaseDir = hasReleaseExecutable ? path.dirname(releaseExecutable) : null;
  env[pathKey] = [
    env["MOM_NATIVE_PATH"] ? path.dirname(env["MOM_NATIVE_PATH"]) : null,
    releaseDir && path.join(releaseDir, "libs"), releaseDir,
    path.join(repoRoot, "build", "win", "Release"), env[pathKey],
  ].filter(Boolean).join(path.delimiter);
  return env;
}

function killProcessTree(child, signal = "SIGKILL") {
  if (!child.pid) {
    child.kill(signal);
    return false;
  }
  if (process.platform !== "win32") {
    // Let the parent mark its workers as expected before the hard-kill fallback reaches them.
    const pids = signal === "SIGINT" || process.platform !== "linux" ? [ child.pid ] : processTreePids(child.pid);
    for (const pid of pids) {
      try { process.kill(pid, signal); } catch { /* process already exited */ }
    }
    return false;
  }
  const killer = spawn("taskkill", [ "/pid", String(child.pid), "/t", "/f" ], { stdio: "ignore" });
  killer.on("error", () => child.kill(signal));
  return true;
}

function processTreePids(pid, seen = new Set()) {
  if (seen.has(pid)) { return []; }
  seen.add(pid);
  let children = [];
  try {
    children = fs.readFileSync(`/proc/${pid}/task/${pid}/children`, "utf8")
      .trim().split(/\s+/).filter(Boolean).map(Number);
  } catch { /* /proc is unavailable or the process exited */ }
  return [ pid, ...children.flatMap(child => processTreePids(child, seen)) ];
}

function detachChild(child) {
  child.stdout?.destroy();
  child.stderr?.destroy();
  child.unref();
}

function createRunResult() { return { code: null, signal: null, error: null, stdout: "", stderr: "" }; }

function spawnMiner(args, env, cwd = repoRoot) {
  if (!hasReleaseExecutable && args[0] === "mom.js") { args = [ path.join(repoRoot, "mom.js"), ...args.slice(1) ]; }
  const { command, args: commandArgs } = resolveMinerCommand(args);
  const stdin = env?.["MOM_BENCHMARK_CONTROL_STDIN"] === "1" ? "pipe" : "ignore";
  return spawn(command, commandArgs, { cwd, env: childEnv(env), stdio: [ stdin, "pipe", "pipe" ]});
}

function appendOutput(result, streamName, chunk) {
  let streams = result[outputBuffers];
  if (!streams) {
    const created = {};
    Object.defineProperty(result, outputBuffers, { value: created });
    streams = created;
  }
  const existing = streams[streamName] || Buffer.from(result[streamName] || "", "utf8");
  const incoming = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk), "utf8");
  // Keep raw bytes across chunks so a split UTF-8 sequence can still be decoded by the next append.
  const keep = MAX_CAPTURED_OUTPUT_BYTES - incoming.length;
  const tail = keep <= 0
    ? Buffer.from(incoming.subarray(-MAX_CAPTURED_OUTPUT_BYTES))
    : Buffer.concat([ existing.subarray(-keep), incoming ]);
  streams[streamName] = tail;
  const text = tail.toString("utf8");
  const encoded = Buffer.from(text, "utf8");
  if (encoded.length <= MAX_CAPTURED_OUTPUT_BYTES) {
    result[streamName] = text;
    return;
  }

  let start = encoded.length - MAX_CAPTURED_OUTPUT_BYTES;
  while (true) {
    const byte = encoded[start];
    if (byte === undefined || (byte & 0xc0) !== 0x80) { break; }
    start++;
  }
  result[streamName] = encoded.subarray(start).toString("utf8");
}

function runNode(args, options = {}) {
  const timeoutMs = options.timeoutMs || 5 * 60 * 1000;

  return new Promise((resolve) => {
    const child = spawnMiner(args, options.env, options.cwd);
    const result = createRunResult();
    let settled = false;
    let forceResolveTimeout = null;

    const finish = () => {
      if (settled) { return; }
      settled = true;
      clearTimeout(timeout);
      if (forceResolveTimeout) { clearTimeout(forceResolveTimeout); }
      resolve(result);
    };

    const timeout = setTimeout(() => {
      if (settled) { return; }
      result.error = new Error(`Timed out after ${timeoutMs}ms`);
      killProcessTree(child);
      forceResolveTimeout = setTimeout(() => {
        result.signal = result.signal || "SIGKILL";
        detachChild(child);
        finish();
      }, 10 * 1000);
    }, timeoutMs);

    child.stdout.on("data", (chunk) => appendOutput(result, "stdout", chunk));
    child.stderr.on("data", (chunk) => appendOutput(result, "stderr", chunk));
    child.on("error", (error) => { result.error = error; });
    child.on("close", (code, signal) => {
      result.code = code;
      result.signal = signal;
      finish();
    });
  });
}

function parseAlgoParams(json) {
  const value = JSON.parse(json);
  if (!isObject(value)) { throw new Error("MOM_ALGORITHMS was not an object"); }
  const params = {};
  for (const [ key, entry ] of Object.entries(value)) {
    if (typeof entry !== "string") { throw new Error("MOM_ALGORITHMS was not a string-valued object"); }
    params[key] = entry;
  }
  return params;
}

function errorMessage(error) { return error instanceof Error ? error.message : String(error); }

async function getAutoAlgoParams(env) { return (await getAutoAlgoParamsReport(env)).params; }

async function detectAlgoParams(env) {
  // Invoke the miner directly. The old extra Node wrapper applied the selected compiler
  // environment twice around release launchers, allowing an inherited libsycl with the same SONAME
  // to pre-empt the runtime beside the selected addon.
  const args = [ "mom.js", "algos" ];
  const result = await runNode(args, { timeoutMs: ALGO_PARAMS_TIMEOUT_MS, env });
  if (result.error || result.code !== 0) {
    throw new Error(formatFailure("Unable to detect algorithms", args, result));
  }
  const { stdout, stderr } = result;
  const line = stdout.trim().split(/\r?\n/).findLast((entry) => entry.startsWith("MOM_ALGORITHMS "));
  if (!line) { throw new Error(formatFailure("Algorithms output did not contain JSON marker", args, result)); }
  return { params: parseAlgoParams(line.slice("MOM_ALGORITHMS ".length)), stdout, stderr };
}

const getAutoAlgoParamsReport = createAlgoParamsReportCache(detectAlgoParams);

function parseGpuDevices(output, integrated = null) {
  const devices = new Map();
  for (const line of output.split(/\r?\n/)) {
    const match = line.match(/^(gpu\d+):\s+(.+)$/);
    if (!match) { continue; }
    const dev = match[1];
    const description = match[2];
    if (!dev || !description) { continue; }
    const isIntegrated = /\s\[integrated\]$/i.test(description);
    if (integrated !== null && isIntegrated !== integrated) { continue; }
    devices.set(dev, { dev, description, integrated: isIntegrated });
  }
  return [ ...devices.values() ];
}

function parseDiscreteGpuDevices(output) {
  return parseGpuDevices(output, false).map(({ dev, description }) => ({ dev, description }));
}

function gpuDeviceDiscoveryEnv(vendor, options = {}) {
  const baseEnv = { MOM_GPU_BACKEND: vendor, ...(options.env || {}) };
  const discoveryEnv = { ...process.env, ...baseEnv };
  // A standalone candidate contains its own Core and workers. Resolving a development addon
  // here can reject a valid release before its own `mom algos` discovery runs.
  const selectedEnv = hasReleaseExecutable
    ? compilerPolicy.vendorDeviceEnv(discoveryEnv)
    : compilerPolicy.workerEnv(options.algo || "etchash", discoveryEnv, process.platform, options.backend || "auto");
  return { ...baseEnv, ...selectedEnv };
}

function gpuDeviceDiscoveryKey(vendor, options = {}) {
  return JSON.stringify([
    normalizeAlgoParamsEnv(gpuDeviceDiscoveryEnv(vendor, options)),
    Object.hasOwn(options, "integrated") ? options.integrated : "default",
  ]);
}

async function getGpuDevices(vendor, options = {}) {
  let report;
  try {
    report = await getAutoAlgoParamsReport(gpuDeviceDiscoveryEnv(vendor, options));
  } catch (error) {
    return { skipped: true, reason: `${vendor} GPU discovery failed: ${errorMessage(error)}` };
  }
  const integrated = Object.hasOwn(options, "integrated") ? options.integrated : false;
  const devices = parseGpuDevices(`${report.stdout}\n${report.stderr}`, integrated);
  if (!devices.length) {
    const kind = integrated === null ? "" : integrated ? " integrated" : " discrete";
    return { skipped: true, reason: `No${kind} ${vendor} GPU is available in this environment` };
  }
  return { skipped: false, devices, params: report.params };
}

// A required discovery failure must propagate the original error. Optional probes return a skip reason.
function syclCpuUnavailable(error, reason) {
  if (process.env["GITHUB_ACTIONS"] || process.env["MOM_REQUIRE_PORTABLE_CPU_TESTS"] === "1") {
    emitGitHubError("SYCL CPU device unavailable", errorMessage(error));
    throw error;
  }
  return { skipped: true, reason };
}

async function getFirstSyclCpuDevice(env) {
  const assumed = process.env["MOM_ASSUME_SYCL_CPU"];
  if (assumed) { return { skipped: false, dev: assumed, description: "configured by MOM_ASSUME_SYCL_CPU" }; }

  let report;
  try {
    report = await getAutoAlgoParamsReport(env);
  } catch (error) {
    return syclCpuUnavailable(error, `SYCL CPU device detection failed: ${errorMessage(error)}`);
  }

  for (const line of `${report.stdout}\n${report.stderr}`.split(/\r?\n/)) {
    const match = line.match(/^(cpu\d+):\s+(.+)$/);
    if (match) { return { skipped: false, dev: match[1], description: match[2] }; }
  }
  const reason = process.env["GITHUB_ACTIONS"] ? [
    "No SYCL CPU device was reported by algorithms output.",
    formatOutput("stdout", report.stdout),
    formatOutput("stderr", report.stderr),
  ].join("\n") : "SYCL CPU device is not available in this environment";
  return syclCpuUnavailable(new Error(reason), reason);
}

const execution = require("./miner-execution")({
  compilerPolicy, getAutoAlgoParams, runNode, formatFailure, emitGitHubError,
  isMissingGpuOutput, spawnMiner, appendOutput, createRunResult, killProcessTree,
  medianHashrate, hashrateUnitMultipliers, escapeRegExp, parseFormattedHashrate,
  setTimeout, clearTimeout,
});

module.exports = {
  createAlgoParamsReportCache,
  formatHashrate,
  getGpuDevices,
  gpuDeviceDiscoveryKey,
  hasReleaseExecutable,
  getFirstSyclCpuDevice,
  isMissingGpuOutput,
  maxCapturedOutputBytes: MAX_CAPTURED_OUTPUT_BYTES,
  parseFormattedHashrate,
  parseDiscreteGpuDevices,
  parseGpuDevices,
  repoRoot,
  resolveMinerCommand,
  resolveNodeRunner,
  runNode,
  spawnAndExit,
  ...execution,
};
