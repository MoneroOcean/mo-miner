"use strict";
// Known-answer self-check for GPUs on runtime/architecture combinations not validated on hardware
// (miner/self-check.js): vector table, lazy per-algorithm checks in child processes, cache, timeouts,
// test-only hooks, and the isolated first-contact probe of a fallback Windows HIP driver.
const test = require("node:test");
const assert = require("node:assert/strict");
const { EventEmitter } = require("node:events");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const gpuTuning = require("../gpu-tuning.js");
const vectors = require("../miner/self-check-vectors");
const { hashTests } = require("./vectors");
const createSelfCheck = require("../miner/self-check");

const ignore = () => undefined;

/** @param {{env?: NodeJS.ProcessEnv, platform?: NodeJS.Platform, spawn?: Function, files?: string[]}} options */
function harness(options = {}) {
  const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "mom-self-check-"));
  /** @type {Array<{args: string[], env: NodeJS.ProcessEnv, child: any}>} */
  const spawned = [];
  /** @type {string[]} */
  const logs = [];
  /** @type {string[]} */
  const errors = [];
  /** @type {string[]} */
  const killed = [];
  /** @type {NodeJS.ProcessEnv} */
  const env = { MOM_JIT_CACHE_DIR: cacheDir, ...(options.env || {}) };
  const files = new Set(options.files || []);
  const fakeFs = options.platform === "win32" ? {
    ...fs,
    existsSync: (/** @type {string} */ file) => files.has(path.basename(file)) || fs.existsSync(file),
  } : fs;
  const childProcess = {
    spawn: options.spawn || ((/** @type {string} */ _command, /** @type {string[]} */ args, /** @type {any} */ spawnOptions) => {
      const child = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() });
      Object.assign(child.stdout, { setEncoding() { return this; } });
      Object.assign(child.stderr, { resume() { return this; } });
      spawned.push({ args, env: spawnOptions.env, child });
      return child;
    }),
  };
  const selfCheck = createSelfCheck({
    childProcess: /** @type {any} */ (childProcess), fs: /** @type {any} */ (fakeFs), path, env,
    platform: options.platform || "linux", command: [ "/opt/mom/mom", "mom" ],
    parseDeviceList: gpuTuning.parseDeviceList, formatDeviceList: gpuTuning.formatDeviceList,
    kill: (/** @type {any} */ child) => { killed.push(child); },
    log: (text) => { logs.push(text); }, logErr: (text) => { errors.push(text); },
  });
  return { selfCheck, spawned, logs, errors, killed, env, cacheDir };
}

/** @param {any} child @param {number} code @param {string} [stdout] */
function finish(child, code, stdout = "") {
  if (stdout) { child.stdout.emit("data", stdout); }
  child.emit("close", code, null);
}

const reason = "gfx1030 on amdhip64_6.dll (HIP 6.4): fallback HIP driver";
const params = { "walahash": "gpu1*[intensity=1048576],gpu2*[intensity=1048576]", "@self-check:gpu2": reason };

test("each self-check vector is a repository GPU vector, one per algorithm", () => {
  const algos = new Set();
  for (const vector of vectors) {
    const source = hashTests.find((item) => item.name === vector.name);
    assert.ok(source && source.gpu, vector.name);
    assert.deepEqual(vector.job, source.job);
    assert.equal(vector.expected, source.expected);
    assert.deepEqual(vector.env, source.env);
    assert.ok(vector.timeoutMs >= 300000);
    assert.ok(!algos.has(vector.job["algo"]));
    algos.add(vector.job["algo"]);
  }
  for (const source of hashTests) {
    if (source.gpu && source.job.dev?.startsWith("gpu")) { assert.ok(algos.has(source.job.algo), source.job.algo); }
  }
});

test("unflagged devices pass through untouched and start no check", () => {
  const { selfCheck, spawned } = harness();
  selfCheck.setReasons({ walahash: params.walahash });
  assert.equal(selfCheck.admittedDevices("walahash", params.walahash, ignore), params.walahash);
  assert.equal(spawned.length, 0);
});

test("a flagged device sits out until its known answer passes, then the job is re-applied and the pass cached", () => {
  const first = harness();
  first.selfCheck.setReasons(params);
  /** @type {string[]} */
  const settled = [];
  assert.equal(first.selfCheck.admittedDevices("walahash", params.walahash, (algo) => settled.push(algo)),
    "gpu1*[intensity=1048576]");
  assert.equal(first.spawned.length, 1);
  const { args, env, child } = first.spawned[0] || assert.fail("no check");
  const vector = vectors.find((item) => item.job["algo"] === "walahash");
  assert.ok(vector);
  assert.deepEqual(args.slice(0, 4), [ "mom", "test", "walahash", vector.expected ]);
  assert.equal(JSON.parse(args[5] || "{}").dev, "gpu2*[intensity=1]");
  assert.equal(env["MOM_SELF_CHECK_CHILD"], "1");
  // A second request while the check runs does not start another.
  first.selfCheck.admittedDevices("walahash", params.walahash, ignore);
  assert.equal(first.spawned.length, 1);
  finish(child, 0, "PASSED\n");
  assert.deepEqual(settled, [ "walahash" ]);
  assert.equal(first.selfCheck.admittedDevices("walahash", params.walahash, ignore), params.walahash);
  // A later run with the same reason uses the cached pass; a different reason checks again.
  const second = harness({ env: { MOM_JIT_CACHE_DIR: first.cacheDir }});
  second.selfCheck.setReasons(params);
  assert.equal(second.selfCheck.admittedDevices("walahash", params.walahash, ignore), params.walahash);
  assert.equal(second.spawned.length, 0);
  second.selfCheck.setReasons({ ...params, "@self-check:gpu2": reason.replace("6.4", "6.5") });
  second.selfCheck.admittedDevices("walahash", params.walahash, ignore);
  assert.equal(second.spawned.length, 1);
});

test("a wrong result, crash or timeout refuses the device for that algorithm with the reason", (t) => {
  t.mock.timers.enable({ apis: [ "setTimeout" ]});
  for (const outcome of [ "wrong", "crash", "timeout" ]) {
    const { selfCheck, spawned, errors, killed } = harness();
    selfCheck.setReasons(params);
    selfCheck.admittedDevices("walahash", params.walahash, ignore);
    const { child } = spawned[0] || assert.fail("no check");
    if (outcome === "wrong") { finish(child, 1, "FAILED\n"); }
    if (outcome === "crash") { child.emit("close", null, "SIGSEGV"); }
    if (outcome === "timeout") {
      t.mock.timers.tick(vectors.find((item) => item.job["algo"] === "walahash")?.timeoutMs || 0);
      assert.deepEqual(killed, [ child ]);
    }
    assert.equal(errors.length, 1, outcome);
    assert.match(errors[0] || "", /gpu2 \(gfx1030 on amdhip64_6\.dll \(HIP 6\.4\): fallback HIP driver\) failed the walahash self-check .*not mining walahash on it/);
    assert.equal(selfCheck.admittedDevices("walahash", params.walahash, ignore), "gpu1*[intensity=1048576]");
    assert.equal(spawned.length, 1);
    // gpu1 still mines walahash; with gpu2 alone, no device may, so the miner withdraws it from the pool.
    assert.equal(selfCheck.refusedEverywhere("walahash", params.walahash), false);
    assert.equal(selfCheck.refusedEverywhere("walahash", "gpu2*[intensity=1048576]"), true);
    assert.equal(selfCheck.refusedEverywhere("pearlhash", "gpu2"), false);
  }
});

test("test-only hooks can force a check or a refusal but never admit a device", () => {
  const forced = harness({ env: { MOM_SELF_CHECK_FORCE: "gpu1", MOM_SELF_CHECK_CORRUPT: "1" }});
  forced.selfCheck.setReasons({ walahash: params.walahash });
  assert.equal(forced.selfCheck.admittedDevices("walahash", params.walahash, ignore), "gpu2*[intensity=1048576]");
  const vector = vectors.find((item) => item.job["algo"] === "walahash");
  assert.notEqual(forced.spawned[0]?.args[3], vector?.expected);
  // Even a cached pass is checked again while the corrupting hook is set.
  const first = harness();
  first.selfCheck.setReasons(params);
  first.selfCheck.admittedDevices("walahash", params.walahash, ignore);
  finish(first.spawned[0]?.child, 0, "PASSED\n");
  const corrupt = harness({ env: { MOM_JIT_CACHE_DIR: first.cacheDir, MOM_SELF_CHECK_CORRUPT: "1" }});
  corrupt.selfCheck.setReasons(params);
  corrupt.selfCheck.admittedDevices("walahash", params.walahash, ignore);
  assert.equal(corrupt.spawned.length, 1);
});

// With no device admitted the job stays live with an empty device list (miner/jobs.js): the worker watchdog has
// nothing to watch and keeps running, and a late worker message is refused instead of throwing.
test("a live job with no admitted device survives the worker watchdog and late worker messages", () => {
  /** @type {Array<{callback: () => void, delay: number}>} */
  const timers = [];
  /** @type {string[]} */
  const errors = [];
  const { messageHandler } = require("../miner/messages")(/** @type {any} */ ({
    fs, h: { ...require("../helper"), log_err: (/** @type {string} */ text) => { errors.push(text); } },
    p: { pool_write: ignore }, opt: { pools: [], pool_ids: { active: 0 }, job: {}}, submission: {}, test: {},
    exit: () => false, getAlgoParamsBenchCallback: () => null, restartWorkers: () => Promise.resolve(),
    getLastJob: () => ({ algo: "walahash", dev: "", job_token: "1", job_id: "live", pool_id: 0 }),
    setTimeout: (/** @type {() => void} */ callback, /** @type {number} */ delay) => {
      timers.push({ callback, delay });
      return {};
    },
  }));
  for (let tick = 1; tick <= 3; ++tick) {
    const watchdog = timers.at(-1) || assert.fail("no pending worker watchdog");
    assert.equal(watchdog.delay, 20_000);
    watchdog.callback();
    assert.equal(timers.length, tick + 1);
  }
  messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "100" }});
  assert.deepEqual(errors, [ "Invalid compute core message" ]);
});

test("a fallback Windows HIP driver is first enumerated in a child, and refused when that child fails", (t) => {
  t.mock.timers.enable({ apis: [ "setTimeout" ]});
  let done = 0;
  const onDone = () => { done++; };
  const ok = harness({ platform: "win32", files: [ "amdhip64_6.dll" ]});
  ok.selfCheck.probeHipDriver(onDone);
  // Nothing may load the driver before the probe ends.
  assert.equal(done, 0);
  const probe = ok.spawned[0] || assert.fail("no probe");
  assert.deepEqual(probe.args, [ "mom", "algos" ]);
  assert.equal(probe.env["MOM_SELF_CHECK_CHILD"], "1");
  assert.equal(probe.env["MOM_GPU_BACKEND"], "amd");
  finish(probe.child, 0, "MOM_ALGORITHMS {}\n");
  assert.equal(done, 1);
  assert.equal(ok.env["MOM_HIP_DRIVER_REFUSED"], undefined);
  // Cached per set of installed drivers: the next start skips the probe.
  const again = harness({ platform: "win32", files: [ "amdhip64_6.dll" ], env: { MOM_JIT_CACHE_DIR: ok.cacheDir }});
  again.selfCheck.probeHipDriver(onDone);
  assert.equal(again.spawned.length, 0);
  assert.equal(done, 2);
  const crashed = harness({ platform: "win32", files: [ "amdhip64.dll" ]});
  crashed.selfCheck.probeHipDriver(onDone);
  crashed.spawned[0]?.child.emit("close", null, "SIGSEGV");
  assert.equal(done, 3);
  assert.equal(crashed.env["MOM_HIP_DRIVER_REFUSED"], "ended by SIGSEGV");
  assert.match(crashed.errors[0] || "", /amdhip64\.dll failed its isolated startup probe/);
  const hung = harness({ platform: "win32", files: [ "amdhip64_6.dll" ]});
  hung.selfCheck.probeHipDriver(onDone);
  t.mock.timers.tick(180000);
  assert.deepEqual(hung.killed, [ hung.spawned[0]?.child ]);
  assert.equal(hung.env["MOM_HIP_DRIVER_REFUSED"], "no result within 180 s");
  // An exit without a device list refuses it too; once refused, later starts in this environment skip the probe.
  const empty = harness({ platform: "win32", files: [ "amdhip64_6.dll" ]});
  empty.selfCheck.probeHipDriver(onDone);
  finish(empty.spawned[0]?.child, 0, "no devices\n");
  assert.equal(empty.env["MOM_HIP_DRIVER_REFUSED"], "no device list");
  empty.selfCheck.probeHipDriver(onDone);
  assert.equal(empty.spawned.length, 1);
  assert.equal(done, 6);
  // HIP 7 present, a probe child, or Linux: no probe, and the directive starts at once.
  for (const options of [{ platform: /** @type {NodeJS.Platform} */ ("win32"), files: [ "amdhip64_7.dll", "amdhip64_6.dll" ]},
    { platform: /** @type {NodeJS.Platform} */ ("win32"), files: [ "amdhip64_6.dll" ], env: { MOM_SELF_CHECK_CHILD: "1" }},
    { files: [ "amdhip64_6.dll" ]}]) {
    const none = harness(options);
    none.selfCheck.probeHipDriver(onDone);
    assert.equal(none.spawned.length, 0);
  }
  assert.equal(done, 9);
});

// The standalone executable runs this module on its own runtime (runtime/child-process.js, runtime/fs.js): children
// need pipes on all three streams and only this executable without the synthetic script slot; there is no
// spawnSync, stat or mkdir. Drive the check and the probe through those modules with fake host hooks.
test("the check and the probe run on the standalone runtime's child_process and fs", () => {
  const hooks = [ "__momSpawn", "__momPipeRead", "__momHandleRef", "__momTCPEnd", "__momProcessKill",
    "__momFileExists", "__momReadFile", "__momWriteFile" ];
  const saved = hooks.map((name) => Reflect.get(globalThis, name));
  try {
    /** @type {Map<string, Buffer>} */
    const files = new Map([[ "C:\\Windows\\System32\\amdhip64_6.dll", Buffer.alloc(1) ]]);
    /** @type {Array<{args: string[], env: string[], dispatch: (event: string, value?: unknown) => void}>} */
    const launches = [];
    globalThis.__momSpawn = (/** @type {string[]} */ args, /** @type {string[]} */ env, /** @type {any} */ dispatch) => {
      launches.push({ args, env, dispatch });
      return { id: launches.length, pid: 100 + launches.length, stdin: 10, stdout: 11, stderr: 12 };
    };
    globalThis.__momPipeRead = ignore;
    globalThis.__momHandleRef = ignore;
    globalThis.__momTCPEnd = ignore;
    globalThis.__momProcessKill = () => true;
    globalThis.__momFileExists = (/** @type {string} */ file) => files.has(file);
    globalThis.__momReadFile = (/** @type {string} */ file) => {
      const data = files.get(file);
      if (!data) { throw new Error("ENOENT: " + file); }
      return Uint8Array.from(data).buffer;
    };
    globalThis.__momWriteFile = (/** @type {string} */ file, /** @type {Uint8Array} */ data) => { files.set(file, Buffer.from(data)); };
    /** @type {string[]} */
    const logs = [];
    const selfCheck = createSelfCheck({
      childProcess: /** @type {any} */ (require("../runtime/child-process")), fs: /** @type {any} */ (require("../runtime/fs")),
      path: path.win32, env: { SystemRoot: "C:\\Windows", LOCALAPPDATA: "C:\\Users\\u\\AppData\\Local" },
      platform: "win32", command: [ process.execPath ],
      parseDeviceList: gpuTuning.parseDeviceList, formatDeviceList: gpuTuning.formatDeviceList,
      kill: ignore, log: (text) => { logs.push(text); }, logErr: (text) => { logs.push(text); },
    });
    /** @param {number} index @param {string} stdout */
    const exitWith = (index, stdout) => {
      const { dispatch } = launches[index] || assert.fail("no child " + index);
      dispatch("stdout:data", Buffer.from(stdout));
      dispatch("exit", { code: 0, signal: null });
      for (const pipe of [ "stdin", "stdout", "stderr" ]) { dispatch(pipe + ":close"); }
    };
    let started = false;
    selfCheck.probeHipDriver(() => { started = true; });
    assert.deepEqual(launches[0]?.args, [ process.execPath, "algos" ]);
    assert.ok(launches[0]?.env.includes("MOM_SELF_CHECK_CHILD=1"));
    exitWith(0, "MOM_ALGORITHMS {}\n");
    assert.equal(started, true);
    selfCheck.setReasons(params);
    assert.equal(selfCheck.admittedDevices("walahash", params.walahash, ignore), "gpu1*[intensity=1048576]");
    assert.deepEqual(launches[1]?.args.slice(0, 3), [ process.execPath, "test", "walahash" ]);
    exitWith(1, "PASSED\r\n");
    assert.equal(selfCheck.admittedDevices("walahash", params.walahash, ignore), params.walahash);
    assert.match(logs.join("\n"), /gpu2 passed the walahash self-check/);
    const cache = JSON.parse(files.get("C:\\Users\\u\\AppData\\Local\\mom-self-check.json")?.toString() || "[]");
    assert.deepEqual(cache, [ "probe\0amdhip64_6.dll", reason + "\0walahash" ]);
  } finally {
    hooks.forEach((name, index) => {
      if (saved[index] === undefined) { Reflect.deleteProperty(globalThis, name); } else { Reflect.set(globalThis, name, saved[index]); }
    });
  }
});
