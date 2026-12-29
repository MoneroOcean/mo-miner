"use strict";

const {
  test, assert, fs, path, repo, assertFields, assertIncludes, assertRows, assertThrowsEach, mockEnv, plainTempDir,
  runNode, testRows, withEnv,
} = require("./common/host-test");
const { runInNewContext } = require("node:vm");
const { dispatch } = require("./common/logic-win-dispatch");
const helper = require("../helper");

test.describe("Development test runner routing", () => {
  const file = require.resolve("./common/miner-command"), runnerSource = fs.readFileSync(file, "utf8");
  const fromRunner = require("node:module").createRequire(file);

  function runner({ platform = "linux", env = {}, container = false, release = false, devContainer = true,
    selected = "file", vanishes = false, policy = require("../compiler-policy") } = {}) {
    const exported = { exports: {}};
    runInNewContext(runnerSource, {
      module: exported, __dirname: path.join(__dirname, "common"),
      process: { platform, env, execPath: "fixture-node" }, setTimeout, clearTimeout,
      require(name) {
        if (name === "node:fs") {
          return {
            statSync: () => ({ isFile: () => { const reg = selected === "file"; if (vanishes) { selected = "missing"; } return reg; } }),
            existsSync: (f) => f === env["MOM_TEST_EXECUTABLE"] ? selected !== "missing" : f === "/.dockerenv" ? container :
              f === path.join(repo, "scripts/dev-container.sh") ? devContainer : [ "mom", "mom.exe" ].some((l) => f === path.join(repo, l)) && release,
          };
        }
        if (name === "./miner-execution") { return () => ({}); }
        if (name === "../../compiler-policy") { return policy; }
        return fromRunner(name);
      },
    });
    return exported.exports;
  }

  const candidate = path.join(repo, "candidate");
  const candidateRunner = (executable, options) => runner({ env: { MOM_TEST_EXECUTABLE: executable }, ...options });

  testRows("only explicit host opt-in changes native source correctness and performance routing", [ "run-hash.js", "run-perf.js" ], (script) => {
    for (const marker of [ undefined, "", "0", "true", "1" ]) {
      const env = { MOM_DEV_HOST: marker }, { calls } = dispatch(undefined, { script, env, runner: runner({ env: { ...env }}) });
      assert.equal(calls.length, 1);
      assert.equal(calls[0].command, marker === "1" ? "fixture-node" : "./scripts/dev-container.sh");
      assertIncludes(calls[0].args, [ "--test", script === "run-perf.js" ? "tests/perf.js" : "tests/all.js" ]);
    }
  });

  test("runner preserves platform/container/release defaults and routes explicit native candidates without fallback", () => {
    const route = (options) => runner(options).resolveNodeRunner([ "fixture-test.js" ]).command;
    for (const options of [{ platform: "win32" }, { container: true }, { release: true }, { env: { MOM_R_SH: "1" }},
      { devContainer: false, env: { MOM_DEV_HOST: "1" }}]) { assert.equal(route(options), "fixture-node"); }
    assert.equal(route({ devContainer: false }), "./docker-mom.sh");

    const executable = path.join(repo, "candidate dir", "mom;literal");
    const args = [ "mom.js", "test", "rx/0", "--job", '{"height":1806260}' ];
    const resolved = candidateRunner(executable, { release: true }).resolveMinerCommand(args);
    assert.equal(resolved.command, executable);
    assert.deepEqual(Array.from(resolved.args), args.slice(1));
    assert.ok(resolved.windowsVerbatimArguments === undefined && args[0] === "mom.js");

    const standalone = runner({
      env: { MOM_TEST_EXECUTABLE: candidate, MOM_GPU_BACKEND: "nvidia" }, release: true,
      policy: {
        ...require("../compiler-policy"),
        workerEnv() { throw new Error("standalone candidate must not resolve a compiler addon"); },
        vendorDeviceEnv: () => ({ MOM_GPU_INDEX: "0" }),
      },
    });
    const [ encodedEnv ] = JSON.parse(standalone.gpuDeviceDiscoveryKey("nvidia", { algo: "pearlhash" }));
    assertFields(Object.fromEntries(JSON.parse(encodedEnv)), { MOM_GPU_BACKEND: "nvidia", MOM_GPU_INDEX: "0", MOM_NATIVE_PATH: undefined });

    assert.equal(candidateRunner(candidate).resolveNodeRunner([ "tests/cpu.js" ]).command, "fixture-node");
    assert.equal(candidateRunner(candidate).resolveMinerCommand([ "fixture.js" ]).command, "fixture-node");
    assert.equal(candidateRunner(candidate, { vanishes: true }).resolveMinerCommand([ "mom.js", "test" ]).command, candidate);

    assertThrowsEach((selected) => candidateRunner(candidate, { selected, release: true }),
      [ "missing", "directory" ], /MOM_TEST_EXECUTABLE.*absolute regular/);
    assertThrowsEach((exec) => candidateRunner(exec, { release: true }), [ "mom", "./mom", "--candidate", "../mom" ], /MOM_TEST_EXECUTABLE/);
    for (const selected of [ undefined, "" ]) {
      assert.equal(candidateRunner(selected, { release: false }).resolveMinerCommand([ "mom.js", "help" ]).command, "fixture-node");
      assert.equal(candidateRunner(selected, { release: true }).resolveMinerCommand([ "mom.js", "help" ]).command, path.join(repo, "mom"));
    }
  });
});

test.describe("Helper worker lifecycle", { concurrency: false }, () => {
  const { create_core, get_dev_threads, get_thread_dev } = helper;
  const helperSource = fs.readFileSync(path.join(__dirname, "../helper.js"), "utf8");

  function extractedChildEnv(platform, processEnv, extra, nativeCore, cwd) {
    const start = helperSource.indexOf("function childEnv(extra) {"), end = helperSource.indexOf("/** @param {(string | undefined)[]} paths", start);
    assert.ok(start >= 0 && end > start);
    const exported = { exports: {}};
    runInNewContext(helperSource.slice(start, end) + "\nmodule.exports = {childEnv};", {
      module: exported, path: platform === "win32" ? path.win32 : path.posix,
      process: { platform, env: processEnv, execPath: platform === "win32" ? "C:\\app\\mom.exe" : "/app/mom", cwd: () => cwd },
      __dirname: platform === "win32" ? "C:\\repo" : "/repo", developmentBuildPlatform: platform === "win32" ? "win" : "lin",
      ...(nativeCore === undefined ? {} : { __momNativeCore: nativeCore }),
    });
    return Object.fromEntries(Object.entries(exported.exports.childEnv(extra)));
  }

  test("native Windows subprocess workers preserve PATH while Engineering keeps its search paths", () => {
    const nativeEnv = { Path: "C:\\system", MOM_NATIVE_PATH: "C:\\app\\mom.node" }, extra = { thread_id: "0" };
    assert.deepEqual(extractedChildEnv("win32", nativeEnv, extra, {}, "C:\\work"), { ...nativeEnv, ...extra });
    assert.deepEqual(nativeEnv, { Path: "C:\\system", MOM_NATIVE_PATH: "C:\\app\\mom.node" });

    const eng = extractedChildEnv("win32", { Path: "C:\\base", MOM_NATIVE_PATH: "C:\\native\\mom.node" }, extra, undefined, "C:\\repo");
    assert.equal(eng["Path"], [ "C:\\native", "C:\\app", "C:\\app\\mom", "C:\\repo", "C:\\repo\\mom", "C:\\repo\\build\\win\\Release", "C:\\base" ].join(";"));
    assert.equal(eng["PATH"], undefined);

    const linuxEnv = { PATH: "/usr/bin", MOM_NATIVE_PATH: "/app/mom.node" };
    assert.deepEqual(extractedChildEnv("linux", linuxEnv, extra, undefined, "/work"), { ...linuxEnv, ...extra });
  });

  test.describe("Compute addon selection and discovery", { concurrency: false }, () => {
    test("built-in native core bypasses addon discovery and rejects malformed built-ins", (t) => {
      const previous = Object.getOwnPropertyDescriptor(globalThis, "__momNativeCore");
      t.after(() => { if (previous) { Object.defineProperty(globalThis, "__momNativeCore", previous); } else { delete globalThis.__momNativeCore; } });
      const messages = [];
      globalThis.__momNativeCore = { AsyncWorker: class { sendToCpp(name, values) { messages.push([ name, values ]); } } };
      t.mock.method(fs, "existsSync", () => { throw new Error("Unexpected native addon lookup"); });
      t.mock.method(helper, "log3", () => undefined);
      assert.ok(get_dev_threads("cpu*2^2") === 2 && get_thread_dev(1, "cpu*2^2") === "cpu*2");
      create_core().emit_to("job", { height: 42, absent: null });
      assert.deepEqual(messages, [[ "job", { height: "42", absent: "" }]]);

      for (const value of [ null, false, 0, { AsyncWorker: 7 }]) {
        globalThis.__momNativeCore = value;
        assert.throws(() => create_core(), /Invalid native compute-core module/);
      }
    });

    test("explicit MOM_NATIVE_PATH never falls back while unset or empty values retain default discovery", (t) => {
      const dir = plainTempDir(t, "mom-helper-addon-");
      let allowDefault = false;
      const expected = path.join(path.dirname(process.execPath), "libs/mom.node");
      t.mock.method(fs, "existsSync", (candidate) => {
        if (!allowDefault) { throw new Error("Unexpected fallback addon lookup"); }
        assert.equal(candidate, expected);
        throw new Error("Default addon discovery reached");
      });

      const missing = path.join(dir, "missing.node");
      mockEnv(t, { MOM_NATIVE_PATH: missing });
      assert.throws(() => create_core(), (err) => err instanceof Error && "code" in err && err.code === "MODULE_NOT_FOUND" && err.message.includes(missing));

      const valid = path.join(dir, "worker.js");
      fs.writeFileSync(valid, "exports.constructions = 0; exports.AsyncWorker = class { constructor() { exports.constructions++; } sendToCpp() {} };\n");
      t.after(() => { delete require.cache[valid]; });
      process.env["MOM_NATIVE_PATH"] = valid;
      const core = create_core();
      assert.ok(typeof core.emit_to === "function" && typeof core.from.on === "function" && require(valid).constructions === 1);

      allowDefault = true;
      for (const selected of [ undefined, "" ]) {
        withEnv({ MOM_NATIVE_PATH: selected }, () => assert.throws(() => create_core(), /Default addon discovery reached/));
      }
    });
  });

  test.describe("Worker dispatch, replacement, and shutdown", { concurrency: false }, () => {
    const malformedFixture = "helper-malformed-worker.js", stdinFixture = "helper-stdin-worker.js", closeCommand = '{"type":"close"}\n';
    function runFixture(fixtureFile, { input, env, status = 0, label = fixtureFile } = {}) {
      const result = runNode("tests/fixtures/" + fixtureFile, [], { input, timeout: 5000, env: { ...process.env, MOM_CLUSTER_WORKER: undefined, ...env }});
      assert.equal(result.error, undefined, `${label}: ${result.error?.message}`);
      assert.equal(result.status, status, `${label}: ${result.stderr}`);
      return result;
    }
    const readMarker = (stdout, prefix) => {
      const line = stdout.split("\n").find((e) => e.startsWith(prefix));
      assert.ok(line, stdout);
      return JSON.parse(line.slice(prefix.length));
    };

    testRows("subprocess worker failures stay bounded and cleanup remains forceable",
      [ "malformed", "oversized", "oversized-terminated", "oversized-utf8", "oversized-utf8-proof",
        "bounded-proof", "read-error", "unwritable", "unexpected-exit" ],
      (mode) => assert.equal((runFixture(malformedFixture, { env: { MOM_WORKER_FAILURE_MODE: mode }, label: mode }).stdout
        .match(/HELPER_MALFORMED_WORKER_OK/g) || []).length, 1));

    testRows("expected close subprocess exit handling", [[ "clean", 0, 0 ], [ "nonzero", 1, 7 ], [ "signal", 1 ]], ([ outcome, status, code ], t) => {
      const mode = `normal-close-${outcome}`, marker = status === 0 ? path.join(plainTempDir(t, "mom-helper-before-exit-"), "before-exit") : undefined;
      const { stdout } = runFixture(malformedFixture, {
        env: { MOM_WORKER_FAILURE_MODE: mode, MOM_GPU_BACKEND: undefined, MOM_HELPER_BEFORE_EXIT_MARKER: marker }, status, label: mode,
      });
      const observed = readMarker(stdout, "HELPER_EXPECTED_CLOSE_RESULT ");
      assertFields(observed, { mode, workerErrors: 0, parentExitCode: status }, stdout);
      if (code !== undefined) { assertFields(observed, { workerCode: code, workerSignal: null }, stdout); }
      if (status === 0) {
        assert.deepEqual(observed.loggedErrors, [], stdout);
        assert.equal(fs.readFileSync(marker, "utf8"), "beforeExit\n", stdout);
        return;
      }
      assert.equal(observed.loggedErrors.length, 1, stdout);
      assert.match(observed.loggedErrors[0], /Worker 0 exited unexpectedly/);
      assert.ok(observed.workerSignal !== null || (typeof observed.workerCode === "number" && observed.workerCode !== 0), stdout);
      assert.match(observed.loggedErrors[0], new RegExp("with " + (observed.workerSignal !== null ? "signal " + observed.workerSignal : "code " + observed.workerCode)));
    });

    test("subprocess stdin bounds, bench topology, unequal batch slicing, error forwarding, and replacement reaping hold", () => {
      runFixture(stdinFixture, { input: closeCommand });
      for (const [ name, input, expected ] of [
        [ "inherited", '{"type":"__proto__"}\n{"type":"close"}\n', /input was malformed/ ],
        [ "malformed", "{bad\n", /input was malformed/ ],
        [ "trailing", '{"type":"close"', /input was malformed/ ],
        [ "oversized", "x".repeat(1024 * 1024 + 1), /message line limit/ ],
        [ "oversized UTF-8", JSON.stringify({ type: "close", note: "é".repeat(540000) }) + "\n", /message line limit/ ],
      ]) {
        const res = runFixture(stdinFixture, { input, status: 1, label: name });
        assert.match(res.stderr, expected);
        assert.doesNotMatch(res.stderr, /\{bad|x{64}/);
      }

      const runBench = (count, env) => runFixture(stdinFixture, {
        input: JSON.stringify({ type: "bench", job: { algo: "cn/gpu", blob_hex: "00", dev: Array(count).fill("gpu1*[intensity=640]").join(",") }}) + "\n" + closeCommand,
        env,
      });
      assertFields(readMarker(runBench(3, { MOM_TEST_THREAD_ID: "2" }).stdout, "HELPER_STDIN_BENCH "), {
        dev: "gpu1", intensity: 640, thread_id: 2, thread_num: 3, batch_offset: 1280, batch_stride: 1920,
      });

      for (const dev of [ "gpu1*[intensity=4194304],gpu1*[intensity=2097152]^2", "gpu1*2097152^2,gpu1*4194304" ]) {
        const ranges = [];
        for (let w = 0; w < 3; ++w) {
          const { batch_offset, batch_stride } = helper.get_batch_slice(w, dev, "qpow"), batch = helper.get_dev_batch(get_thread_dev(w, dev) ?? "");
          for (const round of [ 0, 1 ]) { ranges.push([ batch_offset + round * batch_stride, batch ]); }
        }
        ranges.sort((a, b) => a[0] - b[0]);
        let next = 0;
        for (const [ start, batch ] of ranges) { assert.equal(start, next, dev); next += batch; }
        assert.equal(next, 2 * 8388608, dev);
      }

      const errors = runBench(1, { MOM_TEST_CORE_ERRORS: "1" }).stdout.split("\n").filter((l) => l.startsWith("MOM_WORKER_MESSAGE "))
        .map((l) => JSON.parse(l.slice("MOM_WORKER_MESSAGE ".length))).filter((m) => m.type === "error").map((m) => m.value);
      assert.deepEqual(errors, [
        { message: "lost device", device_failed: true }, { message: "plain error" },
        { message: "Bad input length", job_rejected: true, job_token: "7" }, { message: "no token" },
      ]);

      assert.match(runFixture("helper-worker-generation.js").stdout, /HELPER_WORKER_GENERATION_OK/);
      const rep = runFixture("helper-worker-replacement.js");
      assert.match(rep.stdout, /HELPER_WORKER_REPLACEMENT_OK\n$/);
      const pids = readMarker(rep.stdout, "HELPER_WORKER_REPLACEMENT_PIDS ");
      assert.ok(pids.length === 2 && new Set(pids).size === 2);
      assertRows(pids, (pid) => assert.throws(() => process.kill(pid, 0),
        (err) => err && typeof err === "object" && "code" in err && err.code === "ESRCH"));
    });

    const cooperative = { code: 0, closeCalls: 1, closeEvents: 1, emittedTypes: [ "close" ], emergencyExits: 0 };
    testRows("worker shutdown handles IPC close, EOF, and first/second signals cooperatively", [
      [ closeCommand + closeCommand, undefined, cooperative ],
      [ closeCommand + '{"type":"pause"}\n', undefined, cooperative ],
      [ closeCommand, undefined, cooperative ],
      [ "", undefined, cooperative ],
      [ closeCommand, "ipc-signal", cooperative ],
      [ "", "second-signal", { code: 0, closeCalls: 1, closeEvents: 0, emittedTypes: [ "close" ], emergencyExits: 1 }],
    ], ([ input, mode, expected ]) => {
      const result = runFixture("helper-shutdown-worker.js", { input, env: { MOM_HELPER_SHUTDOWN_MODE: mode }});
      assert.deepEqual(readMarker(result.stdout, "HELPER_SHUTDOWN_RESULT "), expected);
    });
  });
});
