"use strict";

// Known-answer self-check for GPUs whose runtime/architecture combination MoM has not validated on hardware. The
// compute core names each such device and why in algo_params ("@self-check:gpuN" = "gfx1030 on amdhip64_6.dll (HIP
// 6.4): ..."). Before an algorithm is first mined on such a device, its vector (self-check-vectors.js) runs through
// `mom test` in a child process, so a crash or hang of an untested runtime never reaches the miner; until the check
// passes, the device is left out of that algorithm's device list. A failure, crash or timeout refuses the device for
// that algorithm for this run. Passes are cached per (reason, algorithm), so a new driver, HIP version or
// architecture is checked again.
//
// The standalone executable's runtime (runtime/child-process.js, runtime/fs.js) offers less than Node: children need
// pipes on all three streams and there is no spawnSync, stat or mkdir. This module uses only what both provide.
//
// Test-only hooks: MOM_SELF_CHECK_FORCE=gpu1[,gpu2] checks devices the core did not flag, and
// MOM_SELF_CHECK_CORRUPT=1 alters each expected hash so every check must fail. Neither can admit a device.

const vectors = require("./self-check-vectors");

const KEY_PREFIX = "@self-check:";
const MAX_CACHE_BYTES = 256 * 1024;
const PROBE_TIMEOUT_MS = 180000;

/**
 * @param {{childProcess: typeof import("node:child_process"), fs: typeof import("node:fs"),
 *   path: typeof import("node:path"), env: NodeJS.ProcessEnv, platform: NodeJS.Platform,
 *   command: string[], parseDeviceList: typeof import("../gpu-tuning").parseDeviceList,
 *   formatDeviceList: typeof import("../gpu-tuning").formatDeviceList,
 *   kill: (child: import("node:child_process").ChildProcess) => unknown,
 *   log: (text: string) => void, logErr: (text: string) => void}} deps
 */
module.exports = function createSelfCheck(deps) {
  const { childProcess, fs, path, env, platform, command, parseDeviceList, formatDeviceList, kill, log, logErr } = deps;
  /** @type {Map<string, string>} */
  const reasons = new Map();
  /** @type {Map<string, "pending" | "passed" | "failed">} keyed by reason, algorithm and device */
  const states = new Map();
  /** @type {Set<string> | null} */
  let cached = null;

  // A file directly in the OS cache directory, which exists without a mkdir the standalone runtime lacks (the
  // kernel cache's "mom" directory below it appears only once a kernel was cached).
  function cacheFile() {
    const configured = env["MOM_JIT_CACHE_DIR"];
    if (configured) { return path.join(configured, "self-check.json"); }
    const base = platform === "win32" ? env["LOCALAPPDATA"] :
      env["XDG_CACHE_HOME"] || (env["HOME"] ? path.join(env["HOME"], ".cache") : "");
    return base ? path.join(base, "mom-self-check.json") : "";
  }

  /** @returns {Set<string>} */
  function passes() {
    if (cached) { return cached; }
    cached = new Set();
    try {
      const file = cacheFile();
      const text = file ? fs.readFileSync(file, "utf8") : "";
      const stored = text.length <= MAX_CACHE_BYTES ? JSON.parse(text) : null;
      if (Array.isArray(stored)) { for (const key of stored) { if (typeof key === "string") { cached.add(key); } } }
    } catch { /* A missing or unreadable cache only means checking again. */ }
    return cached;
  }

  /** @param {string} key */
  function remember(key) {
    passes().add(key);
    try {
      const file = cacheFile();
      if (file) { fs.writeFileSync(file, JSON.stringify([ ...passes() ])); }
    } catch { /* Caching is optional. */ }
  }

  // Run this executable with ARGS in a child within a time bound. done(found, failure) runs once: found tells whether
  // a stdout line matched MARKER, failure is "" after a zero exit. Only a line's start can match, so each partial line
  // keeps its first 256 characters and the output itself is never held.
  /** @param {string[]} args @param {NodeJS.ProcessEnv} childEnv @param {number} timeoutMs @param {RegExp} marker
   * @param {(found: boolean, failure: string) => void} done */
  function runChild(args, childEnv, timeoutMs, marker, done) {
    let child;
    try {
      child = childProcess.spawn(command[0] || "", [ ...command.slice(1), ...args ], {
        env: { ...env, ...childEnv, MOM_SELF_CHECK_CHILD: "1" }, stdio: [ "pipe", "pipe", "pipe" ]});
    } catch (error) {
      return done(false, "cannot start: " + String(error));
    }
    child.stdin?.end();
    let line = "";
    let found = false;
    let settled = false;
    const finish = (/** @type {string} */ failure) => {
      if (settled) { return; }
      settled = true;
      clearTimeout(timer);
      done(found || marker.test(line), failure);
    };
    const timer = setTimeout(() => {
      kill(child);
      finish(`no result within ${Math.round(timeoutMs / 1000)} s`);
    }, timeoutMs);
    timer.unref?.(); // the child keeps the process alive; the bound alone must not
    child.stdout?.setEncoding("utf8");
    child.stdout?.on("data", (/** @type {string} */ text) => {
      const lines = (line + text).split("\n");
      line = (lines.pop() || "").slice(0, 256);
      found ||= lines.some((complete) => marker.test(complete.replace(/\r$/, "")));
    });
    child.stderr?.resume();
    child.on("error", (error) => finish("cannot start: " + error.message));
    child.on("close", (code, signal) => finish(signal ? `ended by ${signal}` : code === 0 ? "" : `exit ${code}`));
    return undefined;
  }

  // Record the core's flagged devices (and test-only forced ones) from an algo_params response.
  /** @param {Record<string, string>} params */
  function setReasons(params) {
    reasons.clear();
    for (const [ key, value ] of Object.entries(params)) {
      if (key.startsWith(KEY_PREFIX)) { reasons.set(key.slice(KEY_PREFIX.length), value); }
    }
    for (const device of (env["MOM_SELF_CHECK_FORCE"] || "").split(",").map((name) => name.trim())) {
      if (/^gpu\d+$/.test(device) && !reasons.has(device)) { reasons.set(device, "forced by MOM_SELF_CHECK_FORCE"); }
    }
  }

  /** @param {string} algo @param {string} device @param {string} reason @param {(algo: string) => void} onSettled */
  function start(algo, device, reason, onSettled) {
    const key = reason + "\0" + algo + "\0" + device;
    const vector = vectors.find((item) => item.job["algo"] === algo);
    const refuse = (/** @type {string} */ why) => {
      states.set(key, "failed");
      logErr(`MoM: ${device} (${reason}) failed the ${algo} self-check (${why}); not mining ${algo} on it`);
      onSettled(algo);
    };
    if (!vector) { return refuse("no known-answer vector"); }
    states.set(key, "pending");
    log(`MoM: checking ${algo} on ${device} (${reason}) before mining it there`);
    const job = { ...vector.job, dev: String(vector.job["dev"]).replace(/^gpu\d+/, device) };
    let expected = vector.expected;
    if (env["MOM_SELF_CHECK_CORRUPT"] === "1") { expected = (expected[0] === "0" ? "1" : "0") + expected.slice(1); }
    return runChild([ "test", algo, expected, "--job", JSON.stringify(job) ], vector.env || {}, vector.timeoutMs,
      /^PASSED$/, (passed, failure) => {
        if (failure || !passed) {
          return refuse(failure.startsWith("exit ") ? "wrong result or error, " + failure : failure || "no PASSED line");
        }
        states.set(key, "passed");
        remember(reason + "\0" + algo);
        log(`MoM: ${device} passed the ${algo} self-check`);
        return onSettled(algo);
      });
  }

  // The algorithm's device list without flagged devices that have not passed its check. Unchecked ones start their
  // check now; onSettled(algo) runs when one finishes, so the caller can re-apply the current job.
  /** @param {string} algo @param {string} dev @param {(algo: string) => void} onSettled */
  function admittedDevices(algo, dev, onSettled) {
    if (!reasons.size || env["MOM_SELF_CHECK_CHILD"] === "1") { return dev; }
    const entries = parseDeviceList(dev, algo);
    const admitted = entries.filter(({ device }) => {
      const reason = reasons.get(device);
      if (!reason) { return true; }
      const key = reason + "\0" + algo + "\0" + device;
      if (!states.has(key) && passes().has(reason + "\0" + algo) && env["MOM_SELF_CHECK_CORRUPT"] !== "1") {
        states.set(key, "passed");
      }
      if (!states.has(key)) { start(algo, device, reason, onSettled); }
      return states.get(key) === "passed";
    });
    return admitted.length === entries.length ? dev : formatDeviceList(admitted);
  }

  // Windows: before this process or its workers first touch a fallback or untested HIP driver (no amdhip64_7.dll),
  // enumerate through it in a child (`mom algos`) within a time bound, then call onDone. A crash or hang refuses it
  // here, so neither this process nor its workers load it (MOM_HIP_DRIVER_REFUSED, runtime/system-driver.h). A pass
  // is cached per set of installed driver names (the runtime has no stat); each algorithm's vector check is keyed by
  // the HIP version too, so it still runs again after a driver update.
  /** @param {() => unknown} onDone */
  function probeHipDriver(onDone) {
    if (platform !== "win32" || env["MOM_SELF_CHECK_CHILD"] === "1" || env["MOM_HIP_DRIVER_REFUSED"]) { return onDone(); }
    const system32 = path.join(env["SystemRoot"] || "C:\\Windows", "System32");
    if (fs.existsSync(path.join(system32, "amdhip64_7.dll"))) { return onDone(); }
    const names = [ "amdhip64_6.dll", "amdhip64.dll" ];
    for (let major = 8; major <= 15; ++major) { names.push(`amdhip64_${major}.dll`); }
    const found = names.filter((name) => fs.existsSync(path.join(system32, name)));
    const key = "probe\0" + found.join("\0");
    if (!found.length || passes().has(key)) { return onDone(); }
    return runChild([ "algos" ], { MOM_GPU_BACKEND: "amd" }, PROBE_TIMEOUT_MS, /^MOM_ALGORITHMS /, (listed, failure) => {
      if (!failure && listed) {
        remember(key);
      } else {
        const why = failure || "no device list";
        env["MOM_HIP_DRIVER_REFUSED"] = why;
        logErr(`MoM: the AMD HIP driver ${found[0]} failed its isolated startup probe (${why}); AMD GPUs are not used`);
      }
      return onDone();
    });
  }

  // True when the self-check refused every device of this algorithm's list, so none may mine it.
  /** @param {string} algo @param {string} dev */
  function refusedEverywhere(algo, dev) {
    const entries = parseDeviceList(dev, algo);
    return entries.length > 0 && entries.every(({ device }) => {
      const reason = reasons.get(device);
      return reason !== undefined && states.get(reason + "\0" + algo + "\0" + device) === "failed";
    });
  }

  return { setReasons, admittedDevices, refusedEverywhere, probeHipDriver, KEY_PREFIX };
};
