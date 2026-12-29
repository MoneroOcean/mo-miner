// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

"use strict";

const path = require("node:path");
const { EventEmitter } = require("node:events");
const fs = require("node:fs");
const childProcess = require("node:child_process");
const gpuTuning = require("./gpu-tuning");

/** @typedef {import("node:child_process").ChildProcessWithoutNullStreams} SubprocessWorker */
/** @typedef {{id: number, worker: SubprocessWorker}} WorkerTarget */

const isWindowsProcess = process.platform === "win32";
const developmentBuildPlatform = isWindowsProcess ? "win" : "lin";
// Workers are child processes of the controller (createSubprocessThread), marked by MOM_CLUSTER_WORKER=1.
const isWorkerProcess = process.env["MOM_CLUSTER_WORKER"] === "1";
// The controller picks a backend left unset (workers inherit it) before anything reads it. An explicitly empty value
// still selects no backend: native parity harnesses rely on that.
if (!isWorkerProcess) {
  const gpuDetect = require("./helper/gpu-detect");
  if (process.env["MOM_GPU_BACKEND"] === undefined) {
    const detected = gpuDetect.detectGpuBackend();
    if (detected) { process.env["MOM_GPU_BACKEND"] = detected; }
  }
  gpuDetect.requestWslRocdxg(process.env);
}

/** @returns {number | "master"} */
function processThreadId() {
  if (!isWorkerProcess) { return "master"; }
  const value = process.env["thread_id"] || "";
  const id = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(id)) {
    throw new Error(`Invalid worker thread id: ${value || "<missing>"}`);
  }
  return id;
}

const threadId = processThreadId();
// Keep the workers we started, independent of any draining generation.
/** @type {Set<WorkerTarget>} */
const activeWorkers = new Set();
// Workers that recreate_threads closed, kept until its wait for them ends. Meanwhile their replacements hold every
// command in heldWorkerLines.
/** @type {Set<WorkerTarget>} */
const retiringWorkers = new Set();
/** @type {WeakMap<SubprocessWorker, string[]>} */
const heldWorkerLines = new WeakMap();
let workerGeneration = 0;
/** @type {WeakMap<SubprocessWorker, "requested" | "forced" | "reported">} */
const expectedWorkerCloses = new WeakMap();
/** @type {NativeCoreModule | null} */
let coreModuleForExit = null;
let workerLogLevel = 0;
const WORKER_MESSAGE_PREFIX = "MOM_WORKER_MESSAGE ";
const MAX_WORKER_MESSAGE_LINE = 1024 * 1024;
const {
  MAX_PEARL_PROOF_BASE64, MAX_PROOF_EVENT_OVERHEAD, PEARLHASH_V4_INPUT_BYTES, hasValidJobFields, isIdentifier,
  invalidLiveField, isNonceHex,
} = require("./helper/worker-protocol");
const MAX_WORKER_PROOF_LINE = MAX_PEARL_PROOF_BASE64 + MAX_PROOF_EVENT_OVERHEAD;
const { filterWorkerStderr, filterWorkerStdoutLine } = require("./helper/diagnostics");
const { isObject, errorMessage, isSafeIntegerAtLeast } = require("./helper/validate");

/** @param {unknown} value @returns {value is NativeCoreModule} */
function isNativeCoreModule(value) {
  return isObject(value) && typeof value["AsyncWorker"] === "function" &&
    (value["exitNow"] === undefined || typeof value["exitNow"] === "function");
}

/** @param {unknown} value @returns {value is NativeCoreWorker} */
function isNativeCoreWorker(value) { return isObject(value) && typeof value["sendToCpp"] === "function"; }

// Admit only a complete, well-typed job before it crosses into a worker or the native core. Pearl
// shapes are validated as a whole because the native kernel trusts their derived dimensions.
/** @param {unknown} value @returns {value is NativeJob} */
function isNativeJob(value) {
  if (!isObject(value) || typeof value["algo"] !== "string" ||
      typeof value["dev"] !== "string" || typeof value["blob_hex"] !== "string" ||
      !/^(?:[0-9a-f]{2})+$/i.test(value["blob_hex"])) {
    return false;
  }
  if (!hasValidJobFields(value, "native")) { return false; }
  if (value["algo"] === "pearlhash") {
    const baseTarget = value["pearlhash_base_target"];
    if (baseTarget !== undefined && (typeof baseTarget !== "string" || !/^(?:0x)?[0-9a-f]{1,64}$/i.test(baseTarget))) {
      return false;
    }
    // A V4 input carries the parent header after the job header, and the native defaults are V3 shapes.
    const certVersion = value["pearlhash_cert_version"];
    if (certVersion === 4 && value["blob_hex"].length !== PEARLHASH_V4_INPUT_BYTES * 2) { return false; }
    try {
      gpuTuning.pearlJobShape(value, baseTarget !== undefined || certVersion === 4, "PearlHash shape");
    } catch {
      return false;
    }
  }
  if (value["nicehash_mask"] !== undefined && !isNonceHex(value["nicehash_mask"])) { return false; }
  return [ "job_id", "pool_id", "worker_id" ].every((field) => value[field] === undefined ||
    isIdentifier(value[field]));
}

/** @param {unknown} value @returns {value is WorkerCommand} */
function isWorkerCommand(value) {
  if (!isObject(value)) { return false; }
  const type = value["type"];
  if (type === "close" || type === "pause") { return value["job"] === undefined; }
  if ((type !== "bench" && type !== "job" && type !== "test") || !isNativeJob(value["job"])) { return false; }
  return type !== "job" || !invalidLiveField(value["job"]);
}

/** @param {unknown} value @returns {value is WorkerEvent} */
function isWorkerEvent(value) {
  return isObject(value) && isObject(value["value"]) && typeof value["type"] === "string" &&
    isSafeIntegerAtLeast(value["thread_id"], 0);
}
module.exports.is_worker_event = isWorkerEvent;

// Exit on a later turn so the current handler can finish logging. Unlike the controller's exit, a
// worker does not wait for its output streams to drain.
/** @param {number} code */
function reallyExit(code) { setImmediate(() => module.exports.exit_now(code)); }

/** @param {NodeJS.ProcessEnv} extra */
function childEnv(extra) {
  const env = { ...process.env, ...extra };
  // Native application workers are self-contained; preserve their supplied loader environment.
  return process.platform === "win32" && globalThis.__momNativeCore === undefined ? withWindowsWorkerPath(env) : env;
}

/** @param {NodeJS.ProcessEnv} env */
function normalizeWindowsPathKey(env) {
  // Windows env var names are case-insensitive; collapse any stray PATH variants
  // (e.g. "Path" and "PATH") onto a single canonical key.
  const pathKey = Object.keys(env).find((key) => key.toLowerCase() === "path") || "Path";
  for (const key of Object.keys(env)) {
    if (key !== pathKey && key.toLowerCase() === "path") { delete env[key]; }
  }
  return pathKey;
}

/** @param {NodeJS.ProcessEnv} env */
function withWindowsWorkerPath(env) {
  const appDir = path.dirname(process.execPath);
  return withWindowsPathEntries(env, [
    env["MOM_NATIVE_PATH"] && path.dirname(env["MOM_NATIVE_PATH"]),
    appDir,
    path.join(appDir, "mom"),
    process.cwd(),
    path.join(process.cwd(), "mom"),
    path.join(__dirname, "build", developmentBuildPlatform, "Release"),
  ]);
}

/** @param {NodeJS.ProcessEnv} env @param {(string | undefined)[]} entries */
function withWindowsPathEntries(env, entries) {
  const pathKey = normalizeWindowsPathKey(env);
  const pathValue = env[pathKey] || "";
  env[pathKey] = [ ...entries, pathValue ].filter((entry) => typeof entry === "string" && entry !== "")
    .join(path.delimiter);
  return env;
}

/** @param {(string | undefined)[]} paths @returns {string} */
function firstExistingPath(paths) {
  const found = paths.find((filePath) => filePath !== undefined && fs.existsSync(filePath));
  if (found) { return found; }
  const fallback = paths.at(-1);
  if (fallback) { return fallback; }
  throw new Error("No compute-core path configured");
}

/** @param {string} str */
function debugStartup(str) {
  if (process.env["MOM_DEBUG_STARTUP"]) { console.error("MOM_DEBUG_STARTUP " + str); }
}

/** @param {string} current @param {string | Buffer} chunk @param {number} [limit] */
function appendRecentText(current, chunk, limit = 8192) {
  const next = current + chunk.toString("utf8");
  return next.length > limit ? next.slice(next.length - limit) : next;
}

const WORKER_REPLACE_CLOSE_GRACE_MS = 3000;
// Bounds the wait for closed workers that a driver fault left unkillable (stuck in a device call).
const WORKER_EXIT_WAIT_MS = 10 * 1000;

/** @param {string} str */
function timestamped(str) { return (new Date().toISOString().replace(/T/, " ").replace(/\..+/, "")) + " " + str; }

function logLevel() { return isWorkerProcess ? workerLogLevel : global.opt?.log_level ?? 0; }

/** @param {string} str */
module.exports.log = function(str) { console.log(timestamped(logLevel() >= 1 ? "[0] " + str : str)); };

/** @param {number} level */
function makeLevelLogger(level) {
  return function(/** @type {string} */ str) {
    if (logLevel() >= level) { console.log(timestamped("[" + level + "] " + str)); }
  };
}

const redactedComputeMessageKeys = new Set([ "plain_proof", "worker_id", "login", "pass", "wallet" ]);

/** @param {unknown} value @returns {string} */
function formatComputeMessage(value) {
  try {
    const serialized = JSON.stringify(value, (key, nested) =>
      redactedComputeMessageKeys.has(key) ? "<redacted>" : nested);
    return serialized === undefined ? "undefined" : serialized;
  } catch {
    return "<unprintable compute message>";
  }
}

module.exports.log1 = makeLevelLogger(1);
module.exports.log2 = makeLevelLogger(2);
module.exports.log3 = makeLevelLogger(3);

/** @param {string} str */
module.exports.log_err = function(str) { console.error(timestamped("ERROR: " + str)); };

/** Resolve the addon and prepare only its matching Windows loader directory.
 * @param {NodeJS.ProcessEnv} [env]
 * @param {NodeJS.Platform} [platform]
 * @returns {string}
 */
module.exports.prepare_native_core_path = function(env = process.env, platform = process.platform) {
  const appDir = path.dirname(process.execPath);
  const platformBuild = platform === "win32" ? "win" : "lin";
  // The selected addon and runtime are one choice; a missing addon must not load a different worker.
  /** @param {string} root */
  const installed = (root) => [ path.join(root, "libs", "mom.node"), path.join(root, "mom.node") ];
  /** @param {string} root */
  const packaged = (root) => [ ...installed(root), path.join(root, "mom", "mom.node") ];
  /** @param {string} root */
  const development = (root) => [
    platform === "win32" ? path.join(root, "build", "win", "compilers", "oneapi", "mom.node") : undefined,
    path.join(root, "build", platformBuild, "Release", "mom.node"),
  ];
  const corePath = env["MOM_NATIVE_PATH"] || firstExistingPath([
    ...packaged(appDir), ...development(appDir),
    ...packaged(process.cwd()),
    ...installed(__dirname), ...development(__dirname),
  ]);
  if (platform === "win32") { withWindowsPathEntries(env, [ path.dirname(corePath) ]); }
  return corePath;
};

// Load the native addon (or the native application's linked core) and wrap its AsyncWorker as an
// emitter of core events plus emit_to(). Native commands take string-valued payloads only.
/** @returns {ComputeCore} */
module.exports.create_core = function() {
  module.exports.log3("Starting compute core in " + threadId + " thread");
  /** @type {unknown} */
  let loadedModule = globalThis.__momNativeCore;
  if (loadedModule === undefined) {
    const corePath = module.exports.prepare_native_core_path();
    debugStartup("requiring " + corePath);
    loadedModule = require(corePath);
  }
  if (!isNativeCoreModule(loadedModule)) { throw new Error("Invalid native compute-core module"); }
  const coreModule = loadedModule;
  debugStartup("required native module");
  coreModuleForExit = coreModule;
  const emitter = new EventEmitter();
  debugStartup("constructing AsyncWorker");
  const worker = new coreModule.AsyncWorker(
    function(/** @type {string} */ name, /** @type {unknown} */ value) {
      module.exports.log3("Getting from compute core " + threadId + " " + name + " message: " +
                          formatComputeMessage(value));
      emitter.emit(name, value);
    },
    function() { emitter.emit("close"); },
    function(/** @type {Error} */ error) { emitter.emit("error", error); }
  );
  if (!isNativeCoreWorker(worker)) { throw new Error("Invalid native compute-core worker"); }
  debugStartup("constructed AsyncWorker");
  return {
    from:    emitter,
    emit_to: function(/** @type {string} */ name, /** @type {object | undefined} */ data) {
      module.exports.log3("Sending to compute core " + threadId + " " + name + " message: " +
                          formatComputeMessage(data));
      /** @type {Record<string, string>} */
      const payload = {};
      // native core expects string values; map null/undefined to empty string
      for (const [ key, value ] of Object.entries(data || {})) {
        payload[key] = value === undefined || value === null ? "" : String(value);
      }
      debugStartup("sending " + name + " to native module");
      worker.sendToCpp(name, payload);
      debugStartup("sent " + name + " to native module");
    }
  };
};

/** @param {number} code */
module.exports.exit_now = function(code) {
  if (coreModuleForExit && coreModuleForExit.exitNow) { coreModuleForExit.exitNow(code); }
  process.exit(code);
};

/** @param {string} type @param {unknown} value */
function sendWorkerMessage(type, value) {
  const msg = { type, value, thread_id: threadId };
  return process.stdout.write(WORKER_MESSAGE_PREFIX + JSON.stringify(msg) + "\n");
}

/** @param {ComputeCore} computeCore */
function forwardCoreMessages(computeCore) {
  for (const name of [ "test", "last_nonce", "result", "hashrate", "algo_params" ]) {
    computeCore.from.on(name, function(v) { sendWorkerMessage(name, v); });
  }
  computeCore.from.on("error", function(error) {
    // The core marks device dispatch failures (native send_error); the controller replaces this worker for them.
    const deviceFailed = isObject(error) && error["device_failed"] === "1";
    // A refused job names its token, so the controller can fail the pool that sent it.
    const rejectedToken = isObject(error) && error["job_rejected"] === "1" && typeof error["job_token"] === "string" ?
      error["job_token"] : "";
    sendWorkerMessage("error", { message: errorMessage(error), ...(deviceFailed ? { device_failed: true } : {}),
      ...(rejectedToken ? { job_rejected: true, job_token: rejectedToken } : {}) });
  });
}

/** Register `handler` on the process exit signals (SIGINT, SIGTERM, and SIGBREAK or SIGHUP).
 * @param {() => void} handler @param {{on(event: string, listener: () => void): unknown}} [target] */
module.exports.onExitSignals = function(handler, target = process) {
  for (const signal of [ "SIGINT", "SIGTERM", process.platform === "win32" ? "SIGBREAK" : "SIGHUP" ]) {
    target.on(signal, handler);
  }
};

// The first signal asks the core to close cleanly; a second one exits immediately.
/** @param {() => void} closeWorkerProcess */
function installWorkerExitHandlers(closeWorkerProcess) {
  let receivedSignal = false;
  module.exports.onExitSignals(function() {
    if (receivedSignal) { return reallyExit(0); }
    receivedSignal = true;
    closeWorkerProcess();
  });
}

/** @param {ComputeCore} computeCore @param {WorkerJobCommand} msg @param {number} workerThreadId */
function startWorkerJob(computeCore, msg, workerThreadId) {
  const { selected, ...layout } = workerLayout(workerThreadId, msg.job.dev, msg.job.algo);
  if (!selected) { throw new Error(`No device configured for worker ${workerThreadId}`); }
  Object.assign(msg.job, layout, { thread_id: workerThreadId });
  gpuTuning.applyNativeJobTuning(msg.job, selected, msg.job.algo);
  computeCore.emit_to(msg.type, msg.job);
}

/**
 * @typedef {{
 *   maxBytes: (text: string) => number,
 *   onLine: (line: string, lineBytes: number) => boolean | void,
 *   onLimit: () => void,
 * }} LineFramerOptions
 * @typedef {{push: (chunk: string) => void, stop: () => void, stopped: () => boolean, pending: () => string}} LineFramer
 */

/**
 * Split pushed UTF-8 text into newline-delimited lines, enforcing `maxBytes(text)` on both complete lines and any
 * buffered partial line. Stops for good when `onLine` returns `false`, `onLimit` triggers, or `stop` is called,
 * discarding any buffered remainder. The one framer of worker, pool and control-pipe input.
 * @param {LineFramerOptions} options
 * @returns {LineFramer}
 */
function lineFramer({ maxBytes, onLine, onLimit }) {
  let buffer = "";
  // Pushed chunks are whole code points (a stream or string decoder keeps split ones together); count each once.
  let bufferBytes = 0;
  let stopped = false;
  const stop = () => {
    stopped = true;
    buffer = "";
    bufferBytes = 0;
  };
  const limit = () => {
    stop();
    onLimit();
  };
  /** @param {string} chunk */
  function push(chunk) {
    if (stopped) { return; }
    // The buffer held no newline before this chunk: search only the new text, so a long partial line costs linear time.
    let searchFrom = buffer.length;
    buffer += chunk;
    bufferBytes += Buffer.byteLength(chunk);
    let eol;
    while (!stopped && (eol = buffer.indexOf("\n", searchFrom)) !== -1) {
      const line = buffer.slice(0, eol);
      const lineBytes = Buffer.byteLength(line);
      buffer = buffer.slice(eol + 1);
      bufferBytes -= lineBytes + 1;
      searchFrom = 0;
      if (lineBytes > maxBytes(line)) { return limit(); }
      if (onLine(line, lineBytes) === false) { return stop(); }
    }
    if (!stopped && bufferBytes > maxBytes(buffer)) { limit(); }
  }
  return { push, stop, stopped: () => stopped, pending: () => buffer };
}
module.exports.lineFramer = lineFramer;

/**
 * Read newline-delimited UTF-8 lines from `stream` through a lineFramer; returns its `stop`.
 * @param {NodeJS.ReadableStream} stream
 * @param {LineFramerOptions & {onError?: (error: Error) => void, onEnd?: (pending: string) => void}} options
 * @returns {() => void}
 */
function readBoundedUtf8Lines(stream, { maxBytes, onLine, onLimit, onError, onEnd }) {
  const framer = lineFramer({ maxBytes, onLine, onLimit });
  stream.setEncoding("utf8");
  stream.on("data", framer.push);
  // Only the first terminal event can notify the consumer. Snapshot a partial line before stop clears it.
  if (onError) {
    stream.on("error", (/** @type {Error} */ error) => {
      if (framer.stopped()) { return; }
      framer.stop();
      onError(error);
    });
  }
  if (onEnd) {
    stream.once("end", () => {
      if (framer.stopped()) { return; }
      const pending = framer.pending();
      framer.stop();
      onEnd(pending);
    });
  }
  return framer.stop;
}
module.exports.readBoundedUtf8Lines = readBoundedUtf8Lines;

// Subprocess workers receive newline-delimited JSON commands on stdin. Any oversized, malformed,
// or rejected line is fatal for the worker; a clean EOF closes it like a close command.
/** @param {(message: unknown) => boolean} handleMessage @param {() => void} onEnd */
function readStdinMessages(handleMessage, onEnd) {
  let failed = false;
  const fail = function(/** @type {string} */ message) {
    if (failed) { return false; }
    failed = true;
    process.stdin.pause();
    module.exports.log_err(message);
    reallyExit(1);
    return false;
  };
  readBoundedUtf8Lines(process.stdin, {
    maxBytes: () => MAX_WORKER_MESSAGE_LINE,
    onLine(line) {
      if (!line) { return true; }
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        return fail("Worker IPC input was malformed");
      }
      if (!handleMessage(message)) { return fail("Worker IPC input was malformed"); }
      return true;
    },
    onLimit: () => fail("Worker IPC input exceeded the message line limit"),
    onError: error => fail("Worker IPC input error: " + error.message),
    onEnd(pending) {
      if (pending.trim()) { fail("Worker IPC input was malformed"); return; }
      onEnd();
    },
  });
}

// In a worker process, own one compute core, forward its events to the controller, and execute
// controller commands until close. Returns false in the controller process.
module.exports.cluster_process = function() {
  if (!isWorkerProcess) { return false; }
  if (typeof threadId !== "number") { throw new Error("Worker process has no numeric thread id"); }
  const workerThreadId = threadId;

  // process worker thread env vars
  workerLogLevel = Number.parseInt(process.env["log_level"] || "0", 10);

  const computeCore = module.exports.create_core();
  let exiting = false;
  const closeWorkerProcess = function() {
    if (exiting) { return; }
    exiting = true;
    computeCore.emit_to("close");
  };

  // send message from worker thread to master thread
  forwardCoreMessages(computeCore);
  computeCore.from.on("close",       function()  {
    exiting = true;
    process.exitCode = 0;
    // Let the event loop drain so the native SYCL cleanup hook runs.
    process.stdin.destroy();
  });

  installWorkerExitHandlers(closeWorkerProcess);
  const handleMessage = function(/** @type {unknown} */ msg) {
    if (!isWorkerCommand(msg)) { return false; }
    if (exiting) { return true; }
    if (msg.type === "job" || msg.type === "bench" || msg.type === "test") {
      startWorkerJob(computeCore, msg, workerThreadId);
    } else if (msg.type === "close") {
      closeWorkerProcess();
    } else {
      computeCore.emit_to(msg.type);
    }
    return true;
  };

  // process messages from the master thread
  readStdinMessages(handleMessage, closeWorkerProcess);

  return true;
};

// Keep *B intact until the algorithm is known. Strip only the process count.
/** @param {number} threadId @param {string} devs */
module.exports.get_thread_dev = function(threadId, devs) {
  let threadCount = 0;
  for (const text of devs.split(",")) {
    const { processes } = gpuTuning.parseDeviceEntry(text);
    threadCount += processes;
    if (threadId < threadCount) { return processes > 1 ? text.slice(0, text.lastIndexOf("^")) : text; }
  }
  module.exports.log_err("Can't find " + threadId + " thread device in " + devs + " specification");
  return null;
};

/** @param {string} dev */
module.exports.get_dev_threads = function(dev) {
  return gpuTuning.parseDeviceList(dev).reduce((count, entry) => count + entry.processes, 0);
};

// Resolve each entry once with the job's algorithm. A round contains all workers' batches, so even unequal batches
// have disjoint nonce slices (native/job/setup.inc). Compute the layout before applying per-worker tuning.
/** @param {number} threadId @param {string} devs @param {string} algo */
function workerLayout(threadId, devs, algo) {
  let thread_num = 0, batch_offset = 0, batch_stride = 0;
  let selected;
  for (const entry of gpuTuning.parseDeviceList(devs, algo)) {
    const batch = entry.tuning.intensity ?? 1;
    const index = threadId - thread_num;
    if (index >= 0 && index < entry.processes) { selected = entry; }
    batch_offset += Math.max(0, Math.min(index, entry.processes)) * batch;
    batch_stride += entry.processes * batch;
    thread_num += entry.processes;
  }
  return { selected, thread_num, batch_offset, batch_stride };
}

/** @param {number} threadId @param {string} devs @param {string} algo */
module.exports.get_batch_slice = function(threadId, devs, algo) {
  // Count integer worker indices strictly below the caller's cutoff.
  const { batch_offset, batch_stride } = workerLayout(Math.ceil(threadId) || 0, devs, algo);
  return { batch_offset, batch_stride };
};

// return dev *batch value
/** @param {string} dev */
module.exports.get_dev_batch = function(dev) {
  try {
    const tuning = gpuTuning.parseDeviceEntry(dev).tuning;
    return tuning.intensity || tuning.m || 1;
  } catch {
    return 1;
  }
};

// A close always returns its target for the caller to await or force, even if IPC is already down.
/** @param {WorkerTarget} target @param {WorkerCommand} msg @param {string} line */
function sendToWorker(target, msg, line) {
  const closing = msg.type === "close";
  if (closing && !expectedWorkerCloses.has(target.worker)) { expectedWorkerCloses.set(target.worker, "requested"); }
  const held = heldWorkerLines.get(target.worker);
  if (held) {
    if (!closing) {
      held.push(line);
      return true;
    }
    // A replacement closed while it waits never runs the commands it held.
    heldWorkerLines.delete(target.worker);
  }
  const { stdin } = target.worker;
  if (!stdin?.writable) { return closing; }
  stdin.write(line + "\n");
  return true;
}

// Write, in order, the commands a replacement held while it waited.
/** @param {SubprocessWorker} worker */
function releaseHeldCommands(worker) {
  const held = heldWorkerLines.get(worker);
  heldWorkerLines.delete(worker);
  if (held?.length && worker.stdin?.writable) { worker.stdin.write(held.map(line => line + "\n").join("")); }
}

// Return msg's worker line, or throw if it is invalid or longer than a subprocess worker accepts (it would exit).
// Callers check a job before they adopt it, so that the refusal fails the pool that sent it and changes no state.
/** @param {WorkerCommand} msg @returns {string} */
function workerCommandLine(msg) {
  if (!isWorkerCommand(msg)) { throw new Error("Invalid worker command"); }
  const line = JSON.stringify(msg);
  if (Buffer.byteLength(line) > MAX_WORKER_MESSAGE_LINE) {
    throw new Error("Worker command exceeds the message line limit");
  }
  return line;
}
module.exports.workerCommandLine = workerCommandLine;

/** @param {WorkerCommand} msg @returns {WorkerTarget[]} */
module.exports.messageWorkers = function(msg) {
  const line = workerCommandLine(msg);
  return [ ...activeWorkers ].filter(target => sendToWorker(target, msg, line));
};

/** @param {SubprocessWorker} worker */
function killProcessTree(worker) {
  if (!isWindowsProcess || !worker.pid || globalThis.__momNativeCore !== undefined) {
    worker.kill("SIGKILL");
    return;
  }
  const killer = childProcess.spawn("taskkill", [ "/pid", String(worker.pid), "/t", "/f" ], { stdio: "ignore" });
  killer.on("error", function() { worker.kill("SIGKILL"); });
}

/** @param {WorkerTarget} target */
function forceCloseWorker(target) {
  const { worker } = target;
  if (worker.exitCode !== null || worker.signalCode !== null || worker.killed) { return; }
  expectedWorkerCloses.set(worker, "forced");
  killProcessTree(worker);
}

/** @param {number | null | undefined} forceAfterMs */
module.exports.closeWorkers = function(forceAfterMs) {
  const targets = module.exports.messageWorkers({ type: "close" });
  if (forceAfterMs != null) {
    setTimeout(function() {
      for (const target of targets) { forceCloseWorker(target); }
    }, forceAfterMs).unref();
  }
  return targets;
};

/** @param {WorkerTarget} target @returns {Promise<void>} */
function waitForWorkerClose({ worker }) {
  if (worker.exitCode !== null || worker.signalCode !== null) { return Promise.resolve(); }
  return new Promise((resolve) => worker.once("close", () => resolve()));
}
module.exports.waitForWorkerClose = waitForWorkerClose;

// Resolve true once every target has exited, or false when one still runs after WORKER_EXIT_WAIT_MS.
/** @param {WorkerTarget[]} targets @returns {Promise<boolean>} */
module.exports.waitForWorkersExit = function(targets) {
  return new Promise((resolve) => {
    const deadline = setTimeout(() => resolve(false), WORKER_EXIT_WAIT_MS);
    deadline.unref();
    Promise.all(targets.map(waitForWorkerClose)).then(() => {
      clearTimeout(deadline);
      resolve(true);
    });
  });
};

/** @param {WorkerMessageHandler} messageHandler @param {number} threadId @param {string} message */
function workerError(messageHandler, threadId, message) {
  messageHandler({ type: "error", value: { message, fatal: true }, thread_id: threadId });
}

// Retire by identity: a late exit can never remove a replacement with the same logical thread id.
// Even after replacement, a failed requested shutdown must set the controller's exit status.
/** @param {WorkerTarget} target @param {number} threadId @param {WorkerMessageHandler} messageHandler
 * @param {() => string[]} [exitDetail] */
function trackWorker(target, threadId, messageHandler, exitDetail) {
  activeWorkers.add(target);
  const { worker } = target;
  worker.on("exit", (code, signal) => {
    const current = activeWorkers.delete(target);
    const reason = expectedWorkerCloses.get(worker);
    if (reason === "forced" || reason === "reported") { return; }
    if (reason === "requested" && code === 0 && signal === null) { return; }
    if (!current && !reason) { return; }
    const detail = exitDetail?.() ?? [];
    const message = "Worker " + threadId + " exited unexpectedly" +
      (signal ? " with signal " + signal : " with code " + code) + (detail.length ? ". " + detail.join(" | ") : "");
    if (reason === "requested") {
      module.exports.log_err(message);
      process.exitCode = 1;
      expectedWorkerCloses.set(worker, "reported");
    } else {
      workerError(messageHandler, threadId, message);
    }
  });
}

// Spawn worker i as a child process. Commands go to its stdin as JSON lines (readStdinMessages); its stdout
// interleaves prefixed JSON events with ordinary output: events are size-limited and validated, and
// any protocol violation kills the worker and reports one fatal error. Recent plain output is kept
// only to explain an unexpected exit; IPC payloads never enter that diagnostic.
/** @param {number} i @param {NodeJS.ProcessEnv} env @param {WorkerMessageHandler} messageHandler
 * @returns {SubprocessWorker} */
function createSubprocessThread(i, env, messageHandler) {
  const thread = childProcess.spawn(
    process.execPath, process.argv.slice(1),
    { env: { ...env, MOM_CLUSTER_WORKER: "1" }, stdio: [ "pipe", "pipe", "pipe" ]});
  let recentStdout = "";
  let recentStderr = "";
  let pendingStderr = "";
  /** @type {(() => void) | null} */
  let stopStdout = null;
  function failWorker(/** @type {string} */ reason) {
    stopStdout?.();
    if (!expectedWorkerCloses.has(thread)) {
      expectedWorkerCloses.set(thread, "reported");
      workerError(messageHandler, i, "Worker " + i + " " + reason);
      killProcessTree(thread);
    }
    return false;
  }
  const outputLimit = () => failWorker("exceeded the worker output line limit");
  stopStdout = readBoundedUtf8Lines(thread.stdout, {
    maxBytes: text => text.startsWith(WORKER_MESSAGE_PREFIX) ? MAX_WORKER_PROOF_LINE : MAX_WORKER_MESSAGE_LINE,
    onLine(line, lineBytes) {
      if (!line.startsWith(WORKER_MESSAGE_PREFIX)) {
        const visible = line && filterWorkerStdoutLine(line);
        if (visible) {
          recentStdout = appendRecentText(recentStdout, visible + "\n");
          process.stdout.write(visible + "\n");
        }
        return true;
      }
      let message;
      try {
        message = JSON.parse(line.slice(WORKER_MESSAGE_PREFIX.length));
      } catch {
        return failWorker("emitted malformed worker output");
      }
      if (!isWorkerEvent(message) || message.thread_id !== i) {
        return failWorker("emitted invalid worker output");
      }
      if (lineBytes > MAX_WORKER_MESSAGE_LINE) {
        const proof = message.value["plain_proof"];
        // Only proof-bearing results get the larger budget; all other envelope fields stay small.
        if (message.type !== "result" || typeof proof !== "string" || proof.length > MAX_PEARL_PROOF_BASE64 ||
            lineBytes - proof.length > MAX_PROOF_EVENT_OVERHEAD) {
          return outputLimit();
        }
      }
      messageHandler(message);
      return true;
    },
    onLimit: outputLimit,
    onEnd(pending) {
      // Never retain even a truncated IPC payload in unexpected-exit diagnostics.
      if (pending && !pending.startsWith(WORKER_MESSAGE_PREFIX) && !WORKER_MESSAGE_PREFIX.startsWith(pending)) {
        const visible = filterWorkerStdoutLine(pending);
        if (visible) { recentStdout = appendRecentText(recentStdout, visible); }
      }
    },
  });
  thread.stderr.setEncoding("utf8");
  /** @param {string} chunk */
  function forwardStderr(chunk, flush = false) {
    const filtered = filterWorkerStderr(pendingStderr, chunk, flush);
    pendingStderr = filtered.pending;
    if (!filtered.visible) { return; }
    recentStderr = appendRecentText(recentStderr, filtered.visible);
    process.stderr.write(filtered.visible);
  }
  thread.stderr.on("data", forwardStderr);
  thread.stderr.on("end", () => forwardStderr("", true));
  for (const pipe of [ thread.stdin, thread.stdout, thread.stderr ]) {
    pipe.on("error", error => failWorker("IPC error: " + error.message));
  }
  thread.on("error", function(error) { failWorker("failed to start: " + error.message); });
  trackWorker({ id: i, worker: thread }, i, messageHandler, () => {
    const detail = [];
    if (recentStdout.trim()) { detail.push("stdout: " + recentStdout.trim()); }
    if (recentStderr.trim()) { detail.push("stderr: " + recentStderr.trim()); }
    return detail;
  });
  return thread;
}

// Counts the worker generations started by recreate_threads; events of earlier generations are dropped.
module.exports.worker_generation = function() { return workerGeneration; };

// Map 0..N-1 thread IDs into worker.id (which might not be sequential). Algorithm changes start at
// thread zero because workers own algorithm-specific memory allocations.
/**
 * @param {string} dev
 * @param {WorkerMessageHandler} messageHandler
 * @param {NodeJS.ProcessEnv | ((dev: string, index: number) => NodeJS.ProcessEnv)} [extraEnv]
 */
module.exports.recreate_threads = function(dev, messageHandler, extraEnv = {}) {
  // Reject invalid replacement configuration before retiring the active worker generation.
  /** @type {NodeJS.ProcessEnv[]} */
  const environments = [];
  const threadCount = module.exports.get_dev_threads(dev);
  for (let i = 0; i < threadCount; ++i) {
    const selectedDev = module.exports.get_thread_dev(i, dev);
    if (!selectedDev) { throw new Error(`No device configured for worker ${i}`); }
    const selectedEnv = typeof extraEnv === "function" ? extraEnv(selectedDev, i) : extraEnv;
    const env = childEnv({ thread_id: String(i), log_level: String(logLevel()), ...selectedEnv });
    environments.push(env);
  }
  const generation = ++workerGeneration;
  for (const target of module.exports.closeWorkers(WORKER_REPLACE_CLOSE_GRACE_MS)) { retiringWorkers.add(target); }
  activeWorkers.clear();
  /** @type {WorkerMessageHandler} */
  const currentMessageHandler = message => { if (generation === workerGeneration) { messageHandler(message); } };
  const workers = environments.map((env, i) => createSubprocessThread(i, env, currentMessageHandler));
  if (!retiringWorkers.size) { return; }
  // A job sizes its DAG or table from the device memory free when it starts: next to a replaced worker's DAG,
  // Autolykos2 keeps a truncated table for a whole N and NexaPoW latches a smaller table. So the new workers start
  // now but hold every command until the replaced workers of every earlier generation have exited (bounded).
  const replaced = [ ...retiringWorkers ];
  for (const worker of workers) { heldWorkerLines.set(worker, []); }
  module.exports.waitForWorkersExit(replaced).then((exited) => {
    for (const target of replaced) { retiringWorkers.delete(target); }
    if (!exited) {
      module.exports.log_err(`Replaced compute workers did not exit within ${WORKER_EXIT_WAIT_MS / 1000} s; ` +
        "the new workers start anyway");
    }
    for (const worker of workers) { releaseHeldCommands(worker); }
  });
};

// Run step again each time it calls next; callers recurse through asynchronous callbacks.
/** @param {(next: () => void) => unknown} step */
module.exports.repeat = function(step) { step(() => module.exports.repeat(step)); };

// The hash and target arithmetic is part of helper's API for pool, miner, and test callers.
const hash = require("./helper/hash");
module.exports.diff2target = hash.diff2target;
module.exports.edge_hex2arr = hash.edge_hex2arr;
module.exports.ethDiff2Target = hash.ethDiff2Target;
module.exports.formatHashCount = hash.formatHashCount;
module.exports.formatHashrate = hash.formatHashrate;
module.exports.fullDiff2Target = hash.fullDiff2Target;
module.exports.kawpowTarget2diff = hash.kawpowTarget2diff;
module.exports.pack_msr = hash.pack_msr;
module.exports.pearlhashTarget = hash.pearlhashTarget;
module.exports.pearlhashTargetWork = hash.pearlhashTargetWork;
module.exports.target2diff = hash.target2diff;
module.exports.target256ToWork = hash.target256ToWork;
module.exports.unpack_msr = hash.unpack_msr;
