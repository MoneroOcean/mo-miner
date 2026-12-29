"use strict";

const Module = require("node:module");
const { EventEmitter } = require("node:events");
const { PassThrough } = require("node:stream");
const cp = require("node:child_process");
const { test, assert, fs, path, assertFields, assertRows, fixtureTests } = require("./common/host-test");
const {
  MAX_PEARL_PROOF_BYTES, MAX_PEARL_PROOF_BASE64, MAX_PROOF_EVENT_OVERHEAD, isTargetHex,
} = require("../helper/worker-protocol");

const prefix = "MOM_WORKER_MESSAGE ";
const result = (plain_proof, thread_id = 0, extra = {}) => ({
  type: "result", thread_id, value: { plain_proof, worker_id: "worker-private", job_id: "job", job_token: "token", ...extra },
});

function fixture(t, { asyncTest = false } = {}) {
  const saved = { spawn: cp.spawn, env: process.env, opt: global.opt, stdout: process.stdout.write };
  process.env = { ...process.env };
  delete process.env["MOM_CLUSTER_WORKER"];
  delete process.env["MOM_GPU_BACKEND"];
  global.opt = { log_level: 0 };
  const workers = [], events = [];
  cp.spawn = () => {
    const w = Object.assign(new EventEmitter(), {
      id: 100 + workers.length, stdout: new PassThrough(), stderr: new PassThrough(), stdin: new PassThrough(),
      kill: () => { w.killed = true; return true; },
    });
    workers.push(w);
    return w;
  };
  const filename = path.join(__dirname, "..", "helper.js");
  const source = process.env["MOM_IPC_BASELINE"] ? path.join(__dirname, "..", "before", "helper.js") : filename;
  const mod = Object.assign(new Module(filename, module), {
    filename, paths: Module._nodeModulePaths(path.dirname(filename)),
  });
  mod._compile(fs.readFileSync(source, "utf8"), filename);
  const h = Object.assign(mod.exports, { get_dev_threads: () => 2, get_thread_dev: () => "cpu" });
  let visible = "";
  process.stdout.write = (chunk) => { visible += chunk; return true; };
  h.recreate_threads("cpu", (message) => events.push(message));
  t.after(() => {
    h.closeWorkers(0);
    for (const w of workers) { w.stdout.destroy(); w.stderr.destroy(); w.stdin.destroy(); }
    Object.assign(cp, { spawn: saved.spawn });
    process.env = saved.env;
    global.opt = saved.opt;
    process.stdout.write = saved.stdout;
  });
  const pause = () => h.messageWorkers({ type: "pause" });
  assert.equal(pause().length, 2);
  if (asyncTest) { process.stdout.write = saved.stdout; }

  function wire(event, split = false) {
    const text = prefix + JSON.stringify(event) + "\n";
    if (!split) { workers[0].stdout.write(text); return; }
    workers[0].stdout.write(text.slice(0, 3));
    for (let start = 3; start < text.length; start += 8192) {
      workers[0].stdout.write(text.slice(start, start + 8192));
    }
  }
  function finishOutput(chunk, code) {
    workers[0].stdout.write(chunk);
    workers[0].stdout.emit("end");
    workers[0].emit("exit", code, null);
  }
  function replace() {
    const start = workers.length;
    h.recreate_threads("cpu", () => undefined);
    assert.equal(pause().length, 2);
    return workers.slice(start);
  }
  function rejected() {
    assert.equal(events.length, 1);
    assertFields(events[0], { type: "error", thread_id: 0 });
    assert.equal(workers[0].killed, true);
    return events[0].value;
  }
  return { h, workers, events, wire, finishOutput, pause, replace, rejected, visible: () => visible };
}

const workerTest = fixtureTests({}, fixture);

test.describe("Worker preparation and proof envelope safety", { concurrency: false }, () => {
  for (const failure of [ "device", "first-env", "last-env" ]) {
    workerTest(`subprocess preserves active workers after failed ${failure} preparation`, (f) => {
      const targets = f.pause(), closeWorkers = f.h.closeWorkers, getDevThreads = f.h.get_dev_threads;
      assert.equal(targets.length, 2);
      let closed = 0;
      f.h.closeWorkers = (forceAfterMs) => {
        const retired = closeWorkers(forceAfterMs);
        if (++closed === 1) { assert.deepEqual(retired, targets); }
        return retired;
      };
      if (failure === "device") { f.h.get_dev_threads = require("../helper").get_dev_threads; }
      const replacements = [];
      assert.throws(() => f.h.recreate_threads(failure === "device" ? "cpu^0" : "cpu",
        (msg) => replacements.push(msg), (_dev, index) => {
          if (index === (failure === "first-env" ? 0 : 1)) { throw new Error("incompatible donation tuning"); }
          return {};
        }));
      f.h.get_dev_threads = getDevThreads;
      assert.ok(closed === 0 && f.workers.length === 2);
      assert.deepEqual(f.pause(), targets);
      const event = result("AA==");
      f.wire(event);
      assert.deepEqual(f.events, [ event ]);

      f.h.recreate_threads("cpu", (msg) => replacements.push(msg));
      assert.ok(closed === 1 && f.workers.length === 4);
      const active = f.pause();
      assert.equal(active.length, 2);
      f.wire(event);
      assert.deepEqual(f.events, [ event ]);
      f.workers[0].emit("exit", 0, null);
      assert.deepEqual(f.pause(), active);
      assert.ok(active[0]?.worker.stdout instanceof PassThrough);
      active[0].worker.stdout.write(prefix + JSON.stringify(event) + "\n");
      assert.deepEqual(replacements, [ event ]);
    });
  }

  function fragmentedProof(f, proof) {
    f.wire(result(proof), true);
    assert.equal(f.events.length, 1);
    assert.equal(f.events[0].type, "result");
    return f.events[0].value.plain_proof;
  }

  workerTest("max-K source-sized result survives fragmented subprocess framing", (f) => {
    const bytes = 433 + 1040 * (65536 / 32) + 32 * 124, proof = Buffer.alloc(bytes).toString("base64");
    assert.ok(proof.length > 1024 * 1024 && bytes < MAX_PEARL_PROOF_BYTES);
    assert.equal(fragmentedProof(f, proof), proof);
  });

  workerTest("existing eight-MiB proof admission budget survives the worker envelope", (f) => {
    const proof = Buffer.alloc(MAX_PEARL_PROOF_BYTES).toString("base64");
    assert.equal(proof.length, MAX_PEARL_PROOF_BASE64);
    assert.equal(Buffer.from(fragmentedProof(f, proof), "base64").length, MAX_PEARL_PROOF_BYTES);
  });

  for (const [ mode, send ] of [
    [ "proof-cap", (f) => f.wire(result("A".repeat(MAX_PEARL_PROOF_BASE64 + 4))) ],
    [ "envelope-cap", (f) => f.wire(result("A".repeat(1024 * 1024), 0, { other: "x".repeat(MAX_PROOF_EVENT_OVERHEAD) })) ],
    [ "non-proof", (f) => f.wire({ type: "hashrate", thread_id: 0, value: { other: "x".repeat(1024 * 1024) }}) ],
    [ "pending-ordinary", (f) => f.workers[0].stdout.write("x".repeat(1024 * 1024 + 1)) ],
    [ "pending-ipc", (f) => f.workers[0].stdout.write(prefix + "x".repeat(MAX_PEARL_PROOF_BASE64 + MAX_PROOF_EVENT_OVERHEAD)) ],
  ]) {
    workerTest(`oversize ${mode} is rejected once without payload disclosure`, (f) => {
      send(f);
      f.wire(result("payload-private"));
      const error = f.rejected();
      assert.equal(error.fatal, true);
      assert.equal(error.message.includes("payload-private"), false);
    });
  }
});

test.describe("Worker replacement waits for the replaced workers", { concurrency: false }, () => {
  const pause = '{"type":"pause"}\n';
  const tick = () => new Promise((resolve) => setImmediate(resolve));
  const running = (workers) => { for (const w of workers) { w.exitCode = null; w.signalCode = null; } };
  const exit = (w) => { w.exitCode = 0; w.emit("exit", 0, null); w.emit("close", 0, null); };
  const expectBoth = (workers, cmd) => assert.deepEqual(workers.map((w) => String(w.stdin.read() ?? "")), [ cmd, cmd ]);
  const replacementTest = fixtureTests({}, (t) => {
    const f = fixture(t, { asyncTest: true }), replaced = f.workers.slice(0, 2);
    running(replaced);
    return { f, replaced };
  });

  replacementTest("replacement workers get no command until every replaced worker has exited", async ({ f, replaced }) => {
    const replacements = f.replace();
    for (const worker of replaced) {
      await tick();
      expectBoth(replacements, "");
      exit(worker);
    }
    await tick();
    expectBoth(replacements, pause);
  });

  replacementTest("a replacement closed while it waits drops its commands, and its successor waits for both",
    async ({ f, replaced }) => {
      f.h.recreate_threads("cpu", () => undefined);
      const closed = f.workers.slice(2);
      running(closed);
      f.pause();
      const current = f.replace();
      closed.forEach(exit);
      await tick();
      expectBoth(closed, '{"type":"close"}\n');
      expectBoth(current, "");
      replaced.forEach(exit);
      await tick();
      expectBoth(current, pause);
    });

  replacementTest("replacement workers start anyway, with a warning, once the replaced ones outlive the wait limit",
    async ({ f }, t) => {
      const errors = [];
      f.h.log_err = (message) => errors.push(message);
      t.mock.timers.enable({ apis: [ "setTimeout" ]});
      const replacements = f.replace();
      t.mock.timers.tick(10 * 1000 - 1);
      await tick();
      assert.equal(f.workers[0].killed, true);
      expectBoth(replacements, "");
      assert.deepEqual(errors, []);
      t.mock.timers.tick(1);
      await tick();
      expectBoth(replacements, pause);
      assert.deepEqual(errors, [ "Replaced compute workers did not exit within 10 s; the new workers start anyway" ]);
    });
});

test.describe("Worker origin validation and diagnostic privacy", { concurrency: false }, () => {
  workerTest("subprocess rejects a current worker impersonating another in-range origin", (f) => {
    const spoof = result("AA==", 1);
    f.wire(spoof);
    f.rejected();
    f.wire(spoof);
    assert.equal(f.events.length, 1);
  });

  workerTest("subprocess accepts its logical index independently of its process ID", (f) => {
    const own = { type: "hashrate", thread_id: 1, value: { hashrate: 1 }};
    f.workers[1].stdout.write(prefix + JSON.stringify(own) + "\n");
    assert.deepEqual(f.events, [ own ]);
  });

  const overLine = 1024 * 1024 + 1;
  for (const [ mode, line ] of [
    [ "malformed", () => prefix + "{bad" ],
    [ "invalid-event", () => prefix + JSON.stringify({ type: "hashrate", thread_id: 99, value: { hashrate: 1 }}) ],
    [ "oversized-envelope", () => prefix + JSON.stringify(result("AA==", 0, { extra: "x".repeat(overLine) })) ],
    [ "line-limit", () => "x".repeat(overLine) ],
    [ "line-limit-partial-ipc", () => prefix + "x".repeat(MAX_PEARL_PROOF_BASE64 + MAX_PROOF_EVENT_OVERHEAD + 1) ],
  ]) {
    workerTest(`subprocess drops the rest of the chunk after ${mode} output`, (f) => {
      f.finishOutput(line() + "\nleaked-after-failure\n", 1);
      assert.equal(f.visible(), "");
      assert.equal(f.rejected().fatal, true);
    });
  }

  for (const mode of [ "complete", "partial", "malformed" ]) {
    workerTest(`${mode} IPC does not enter unexpected-exit stdout diagnostics`, (f) => {
      f.workers[0].stdout.write("ordinary worker diagnostic\n");
      const line = mode === "malformed" ? prefix + "{bad-private-secret" : prefix + JSON.stringify(result("proof-private-secret"));
      f.finishOutput(mode === "partial" ? line : line + "\n", 7);
      const error = f.events.find((message) => message.type === "error");
      assert.ok(error && !error.value.message.includes("private"));
      if (mode !== "malformed") { assert.ok(error.value.message.includes("ordinary worker diagnostic")); }
      assert.equal(f.visible(), "ordinary worker diagnostic\n");
    });
  }

  workerTest("an ordinary partial stdout diagnostic remains useful on exit", (f) => {
    f.finishOutput("ordinary partial diagnostic", 7);
    assert.ok(f.events[0].value.message.includes("ordinary partial diagnostic"));
  });
});

test.describe("Worker job admission", () => {
  test("share targets are whole hex bytes, as the native core parses them", () => {
    assertRows([ "ff", "0x00ff", "b88d0600", "f".repeat(64) ], (target) => assert.equal(isTargetHex(target), true, target));
    assertRows([ "", "0x", "abc", "0xabc", "f".repeat(66), "zz", 255 ], (target) => assert.equal(isTargetHex(target), false, String(target)));
  });
});
