"use strict";

const { test, assert, fs, path, spawnSync, repo, assertFields, directoryTest, expectRun, fixtureTests, tempDir,
  testThrows, writeFile, assertRows, buildCpp, native, read, testRows, isolateHooks, extractCppBlock,
  processFixture, rejectCases, testValue, assertProperties, testCases, assertThrowsEach, fixtureTest,
  testRejections, checkReadFailure, describe, sha256, readJson, editJson, rewriteReadOnly, storedZip,
  cppWarnings } = require("./common/host-test");
const { nativePathSource, nativeApplicationRoot, controllerBundleOptions, controllerAotCommand,
  verifyBundle } = require("../scripts/native-bundle");
const environment = require("../runtime/environment");
const Pipe = require("../runtime/pipe");
const { spawn } = require("../runtime/child-process");
const { nativeDependencies, auditNativeGlibc, auditNativeVersionNeeds, auditNativeTrace, auditNativeHeaders,
  auditNativeSymbols, auditNativeSymbolFile, isStaticArchive } = require("../scripts/native-audit");
const { linuxGlibcBaseline } = require("../scripts/native-linux-sysroot");
const { Readable } = require("node:stream");
const { fetchNvrtcArchives, nvrtcArchiveCatalog } = require("../scripts/fetch-native-sdk-sources");
const { fileHash } = require("../scripts/build-source-inputs");
const { prepareNvrtcSdk, admitNvrtcSdk, nvrtcSdkInputs, nvrtcSdkRecipe, memberPlan,
  streamMember } = require("../scripts/prepare-native-nvrtc-sdk");
const { oracleEnvironment } = require("../scripts/probe-static-nvrtc");
const { EventEmitter } = require("node:events");
const rejectionTracker = require("../runtime/rejections");

test.describe("Native bundle reproducibility and immutable parity inputs", () => {
  function fixture(t) {
    const directory = tempDir(t, "mom-native-bundle-");
    const entry = path.join(directory, "entry.js"), bundle = path.join(directory, "controller.js");
    writeFile(entry, `module.exports = require(${JSON.stringify(path.join(repo, "compiler-policy.js"))});\n`);
    const options = controllerBundleOptions(entry, bundle);
    const verify = () => controllerBundleOptions(entry, bundle, true);
    return { directory, entry, bundle, options, verify };
  }
  const bundleTest = fixtureTests({}, fixture);
  function verifyFreshPair(t, build) {
    const [ first, second ] = [ fixture(t), fixture(t) ].map(build);
    verifyBundle(first, second);
  }

  bundleTest("bundle keeps canonical roots and function names without syntax minification", ({ options, verify }) => {
    assertFields(options, { absWorkingDir: repo, keepNames: true, minifyIdentifiers: true, minifyWhitespace: true });
    assert.equal(verify().absWorkingDir, repo);
    assert.notEqual(options.minify, true); assert.notEqual(options.minifySyntax, true);
  });
  bundleTest("target platform roots produce the exact stable embedded-policy path", ({ entry, bundle }) => {
    const linuxRoot = nativeApplicationRoot("linux"), windowsRoot = nativeApplicationRoot("win32");
    assert.equal(linuxRoot, "/__mom_builtin__");
    assert.equal(windowsRoot, "C:\\__mom_builtin__");
    assert.equal(path.posix.join(linuxRoot, "GPU-CONFIG.md"), "/__mom_builtin__/GPU-CONFIG.md");
    assert.equal(path.win32.join(windowsRoot, "GPU-CONFIG.md"), "C:\\__mom_builtin__\\GPU-CONFIG.md");
    assert.throws(() => nativeApplicationRoot("darwin"), /linux or win32/);
    assert.equal(controllerBundleOptions(entry, bundle, false, "win32").define?.["__dirname"], JSON.stringify(windowsRoot));
  });
  bundleTest("reviewed path builtin source is exactly the source embedded by controller aliases", ({ directory, options }) => {
    const pathBuiltin = nativePathSource(), aliases = options.alias || {},
      shim = path.join(repo, "runtime", "path-internals.js");
    assert.equal(fs.readFileSync(path.join(directory, "node-path.cjs"), "utf8"),
      `const {primordials} = require(${JSON.stringify(shim)});\n${pathBuiltin.source}`);
    assert.equal(aliases["node:path"], path.join(directory, "node-path.cjs"));
    for (const name of pathBuiltin.internals) { assert.equal(aliases[name], shim); }
  });
  bundleTest("read-only verification returns an in-memory bundle instead of replacing the built artifact", ({ options, verify }) => {
    assert.equal(options.write, true); assert.equal(verify().write, false);
  });
  bundleTest("repository and external invocation directories produce identical actual maintained-source bundles", ({ directory, entry, bundle }) => {
    const script = `const esbuild=require(${JSON.stringify(require.resolve("esbuild"))});` +
      `const {controllerBundleOptions,verifyBundle}=require(${JSON.stringify(path.join(repo, "scripts/native-bundle.js"))});` +
      `const result=esbuild.buildSync(controllerBundleOptions(${JSON.stringify(entry)},${JSON.stringify(bundle)},true));` +
      "console.log(JSON.stringify(verifyBundle(result.outputFiles[0].contents,result.outputFiles[0].contents)));";
    const results = [ repo, directory ].map((cwd) => {
      const result = expectRun(process.execPath, [ "--max-old-space-size=128", "-e", script ], { cwd, encoding: "utf8", timeout: 30000 });
      return JSON.parse(result.stdout);
    });
    assert.deepEqual(results[0], results[1]); assert.ok(results[0].bytes > 10000);
  });
  test("fresh build directories produce byte-identical maintained-source bundles without temporary paths", t => {
    const esbuild = require("esbuild");
    verifyFreshPair(t, ({ directory, options, bundle }) => {
      esbuild.buildSync(options);
      const bytes = fs.readFileSync(bundle);
      assert.equal(bytes.includes(Buffer.from(directory)), false, "Temporary build paths must not become controller data");
      assert.equal(bytes.includes(Buffer.from(repo)), false, "Checkout paths must not become controller data");
      return bytes;
    });
  });
  test("full application bundles replace the checkout root for each target platform", t => {
    const esbuild = require("esbuild");
    for (const platform of [ "linux", "win32" ]) {
      const { entry, bundle } = fixture(t);
      fs.writeFileSync(entry, `require(${JSON.stringify(path.join(repo, "mom.js"))});\n`);
      const options = controllerBundleOptions(entry, bundle, false, platform);
      assert.equal(options.define?.["__dirname"], JSON.stringify(nativeApplicationRoot(platform)));
      esbuild.buildSync(options);
      const bytes = fs.readFileSync(bundle);
      assert.equal(bytes.includes(Buffer.from(repo)), false, "Checkout path must not become full application bundle data");
    }
  });
  test("Linux and Windows controller AOT share stable filename arguments and private working directories", t => {
    const first = fixture(t), second = fixture(t), tool = path.join(first.directory, "sdk with spaces", "shermes");
    const plans = [ first, second ].map(({ directory, bundle }) => controllerAotCommand(tool, bundle, path.join(directory, "controller.c")));
    assert.equal(plans[0]?.command, tool); assert.deepEqual(plans[0]?.args, plans[1]?.args);
    assert.deepEqual(plans[0]?.args.slice(-3), [ "-o", "./controller.c", "./controller.js" ]);
    assert.equal(plans[0]?.cwd, first.directory); assert.equal(plans[1]?.cwd, second.directory);
    assert.throws(() => controllerAotCommand("shermes", first.bundle, path.join(first.directory, "controller.c")), /absolute/);
    assert.throws(() => controllerAotCommand(tool, first.bundle, path.join(second.directory, "controller.c")), /colocated/);
  });
  test("real Hermes emits identical native controller data in separate fresh directories", {
    skip: !process.env["MOM_TEST_SHERMES"] && "Set MOM_TEST_SHERMES to exercise the pinned AOT compiler",
  }, t => {
    const tool = process.env["MOM_TEST_SHERMES"] || "", esbuild = require("esbuild");
    verifyFreshPair(t, ({ directory, entry, bundle, options }) => {
      fs.writeFileSync(entry, `require(${JSON.stringify(path.join(repo, "mom.js"))});\n`);
      esbuild.buildSync(options);
      const cSource = path.join(directory, "controller.c"), plan = controllerAotCommand(tool, bundle, cSource);
      const result = spawnSync(plan.command, plan.args, { cwd: plan.cwd, encoding: "utf8", timeout: 30000, maxBuffer: 8 << 20 });
      assert.equal(result.error, undefined); assert.equal(result.signal, null); assert.equal(result.status, 0, result.stderr.slice(0, 4096));
      const bytes = fs.readFileSync(cSource);
      assert.equal(bytes.includes(Buffer.from(directory)), false, "AOT filenames must not expose temporary build paths");
      return bytes;
    });
  });
  bundleTest("verification preserves generated source and provenance contents and modification times", ({ directory, verify }) => {
    const files = [ "node-path.cjs", "node-path-source.json" ].map((name) => path.join(directory, name));
    const before = files.map((file) => ({ bytes: fs.readFileSync(file), time: fs.statSync(file, { bigint: true }).mtimeNs }));
    verify();
    files.forEach((file, index) => {
      assert.ok(fs.readFileSync(file).equals(before[index]?.bytes || Buffer.alloc(0)));
      assert.equal(fs.statSync(file, { bigint: true }).mtimeNs, before[index]?.time);
    });
  });
  function rejectEdit(name, member, edit, pattern = /source\/provenance differs/) {
    bundleTest(name, ({ directory, verify }) => {
      const file = path.join(directory, member);
      edit(file);
      const snapshot = () => fs.existsSync(file) ? fs.readFileSync(file) : null;
      const changed = snapshot();
      assert.throws(verify, pattern);
      assert.deepEqual(snapshot(), changed);
    });
  }
  rejectEdit("altered generated source fails verification without repair or overwrite",
    "node-path.cjs", file => fs.appendFileSync(file, "\n// altered\n"));
  rejectEdit("a different build-Node provenance fails without replacing the receipt",
    "node-path-source.json", file => fs.writeFileSync(file, '{"node":"different"}\n'));
  rejectEdit("missing provenance cannot be silently reconstructed during qualification",
    "node-path-source.json", fs.unlinkSync, { code: "ENOENT" });

  directoryTest("relative entry or output paths fail before generating inputs", "mom-native-bundle-", (root) => {
    assert.throws(() => controllerBundleOptions("entry.js", path.join(root, "bundle.js")), /absolute/);
    assert.throws(() => controllerBundleOptions(path.join(root, "entry.js"), "bundle.js"), /absolute/);
  });
});

test.describe("Native bundle bounded mismatch diagnostics", () => {
  test("equal bytes return only a bounded hash and size receipt", () => {
    const bytes = Buffer.from("same source"), result = verifyBundle(bytes, Uint8Array.from(bytes));
    assert.equal(result.bytes, bytes.length); assert.match(result.sha256, /^[0-9a-f]{64}$/);
  });
  test("different megabyte buffers fail with small hash diagnostics, never an assertion diff", () => {
    assert.throws(() => verifyBundle(Buffer.alloc(1 << 20, 0x61), Buffer.alloc(1 << 20, 0x62)), (error) => {
      assert.ok(error instanceof Error); assert.equal(error.name, "Error"); assert.ok(error.message.length < 256);
      assert.match(error.message, /^Native bundle mismatch: actual 1048576 bytes SHA256 [a-f0-9]{64}; expected 1048576 bytes SHA256 [a-f0-9]{64}$/);
      return true;
    });
  });
  testThrows("different lengths also fail without rendering either input",
    () => verifyBundle(Buffer.alloc(0), Buffer.alloc(1000)), /actual 0 bytes SHA256.*expected 1000 bytes SHA256/);
  test("equal subarray views respect their byte offsets", () => {
    const a = Uint8Array.from([ 0, 2, 3, 9 ]), b = Uint8Array.from([ 8, 2, 3, 7 ]);
    assert.equal(verifyBundle(a.subarray(1, 3), b.subarray(1, 3)).bytes, 2);
  });
  test("different subarray views cannot be hidden by a shared backing buffer", () => {
    const bytes = Uint8Array.from([ 1, 2, 3 ]);
    assert.throws(() => verifyBundle(bytes.subarray(0, 2), bytes.subarray(1, 3)), /mismatch/);
  });
  test("non-byte input fails with a plain type error", () => {
    assert.throws(() => verifyBundle([ 1 ], Buffer.alloc(0)), TypeError);
  });
});

test.describe("Native process environment", { concurrency: false }, () => {
  isolateHooks([ "__momGetEnv", "__momSetEnv", "__momEnvKeys" ]);
  let values;
  let env;
  test.beforeEach(() => {
    values = new Map([[ "EXISTING", "initial" ]]);
    globalThis.__momGetEnv = (name) => values.get(name);
    globalThis.__momSetEnv = (name, value) => { if (value === null) { values.delete(name); } else { values.set(name, value); } };
    globalThis.__momEnvKeys = () => [ ...values.keys() ];
    env = environment();
  });
  test("reads reflect current native state, not a stale startup snapshot", () => {
    assert.equal(Reflect.get(env, "EXISTING"), "initial"); values.set("EXISTING", "changed");
    assert.equal(Reflect.get(env, "EXISTING"), "changed");
  });
  test("string writes reach the OS bridge", () => {
    Reflect.set(env, "WORKER", "1"); assert.equal(values.get("WORKER"), "1");
  });
  testRows("numbers, booleans, null and undefined retain Node's string coercion", [ 4, false, null, undefined ], (value) => {
    Reflect.set(env, "VALUE", value); assert.equal(values.get("VALUE"), String(value));
  });
  test("symbols cannot silently become environment values", () => {
    assert.throws(() => Reflect.set(env, "VALUE", Symbol("invalid")), TypeError);
    assert.throws(() => Reflect.set(env, Symbol("invalid"), "value"), TypeError);
    assert.equal(values.has("VALUE"), false);
  });
  test("enumeration and spread copy actual current worker environment", () => {
    Reflect.set(env, "GPU", "nvidia"); assert.deepEqual({ ...env }, { EXISTING: "initial", GPU: "nvidia" });
    values.delete("EXISTING"); assert.deepEqual(Object.keys(env), [ "GPU" ]);
  });
  test("enumeration preserves native order and handles an empty native list", () => {
    values = new Map([[ "ORDINARY", "ordinary" ], [ "UNICODE_é_💎", "unicode" ], [ "__proto__", "prototype" ], [ "toString", "method" ]]);
    assert.deepEqual(Reflect.ownKeys(env), [ ...values.keys() ]);
    values.clear(); assert.deepEqual(Reflect.ownKeys(env), []);
  });
  test("Object.assign applies each worker environment change to the native bridge", () => {
    Object.assign(env, { GPU: "amd", THREAD: 2 }); assert.equal(values.get("GPU"), "amd");
    assert.equal(values.get("THREAD"), "2");
  });
  test("deletion removes the native variable without leaving a JS shadow", () => {
    assert.equal(Reflect.deleteProperty(env, "EXISTING"), true);
    assert.equal(values.has("EXISTING"), false); assert.equal(Reflect.get(env, "EXISTING"), undefined);
  });
  test("own-property descriptors reflect empty strings and disappear after unset", () => {
    Reflect.set(env, "EMPTY", "");
    assert.deepEqual(Object.getOwnPropertyDescriptor(env, "EMPTY"), {
      value: "", writable: true, enumerable: true, configurable: true,
    });
    Reflect.deleteProperty(env, "EMPTY"); assert.equal(Object.getOwnPropertyDescriptor(env, "EMPTY"), undefined);
  });
  test("valid defineProperty delegates to native state, not the proxy handler", () => {
    Object.defineProperty(env, "DEFINED", { value: 7, writable: true, enumerable: true, configurable: true });
    assert.equal(Reflect.get(env, "DEFINED"), "7"); assert.equal(Object.hasOwn(env, "DEFINED"), true);
  });
  test("accessors and restricted descriptors are rejected before mutation", () => {
    const target = env;
    assertRows([{ value: 1 }, { get() { return "wrong"; } },
      { value: 1, writable: true, enumerable: true, configurable: false }], (descriptor) =>
      assert.throws(() => Object.defineProperty(target, "INVALID", descriptor),
        { code: "ERR_INVALID_OBJECT_DEFINE_PROPERTY" }));
    assert.equal(values.has("INVALID"), false);
  });
  test("prototype-named variables cannot modify the environment object's prototype", () => {
    const prototype = Object.getPrototypeOf(env);
    Reflect.set(env, "__proto__", "worker-data"); assert.equal(Reflect.get(env, "__proto__"), "worker-data");
    assert.equal(Object.getPrototypeOf(env), prototype); assert.equal(Object.hasOwn(env, "__proto__"), true);
  });
  test("inherited object methods remain available unless overridden by a variable", () => {
    assert.equal(typeof Reflect.get(env, "toString"), "function");
    assert.equal("EXISTING" in env, true); assert.equal("MISSING" in env, false);
    Reflect.set(env, "toString", "overridden"); assert.equal(Reflect.get(env, "toString"), "overridden");
  });
  test("OS failures are surfaced without claiming a successful environment mutation", () => {
    globalThis.__momSetEnv = () => { throw new Error("OS failed"); };
    assert.throws(() => Reflect.set(env, "GPU", "intel"), /OS failed/); assert.equal(values.has("GPU"), false);
  });
  const windowsFlags = windows => windows ? [ "-D_WIN32" ] : [];
  test("the actual binding filters Windows hidden names without changing other platforms", {
    timeout: 30000,
    // Like other SDK-free C++ source fixtures, compile both OS branches with a host GNU driver.
    // Windows itself is covered by the direct-executable parity run, not a MinGW prerequisite.
    skip: process.platform === "win32",
  }, (t) => {
    const root = tempDir(t, "mom-environment-enumeration-");
    const runtime = read("runtime/event-loop.cpp");
    const fixture = read("tests/native/environment-enumeration.cpp");
    const declaration = '  binding(*owner, "__momEnvKeys", 0, [](SHConsoleContext &owner, const Value *) -> Value {';
    const body = extractCppBlock(runtime, declaration).replace(/^[^\n]*/u, "Array enumerate(Owner &owner) {");
    assert.equal((fixture.match(/\/\* MOM_ENV_ENUMERATION_BODY \*\//g) || []).length, 1);
    const source = fixture.replace("/* MOM_ENV_ENUMERATION_BODY */", body);
    for (const windows of [ false, true ]) {
      const executable = path.join(root, windows ? "windows" : "portable");
      buildCpp(executable, [ ...windowsFlags(windows), "-x", "c++", "-" ], { input: source, timeout: 8000, maxBuffer: 4 << 20 });
      expectRun(executable, [], { timeout: 4000, maxBuffer: 1 << 20, stdout: "native environment enumeration passed\n" });
    }
  });
  test("native environment updates synchronize Windows CRT selection without changing libuv semantics", {
    timeout: 30000, skip: process.platform === "win32",
  }, (t) => {
    const root = tempDir(t, "mom-environment-update-");
    fs.writeFileSync(path.join(root, "uv.h"), "#pragma once\n#define UV_EINVAL (-22)\n#define UV_EIO (-5)\n");
    const build = (name, flags) => buildCpp(path.join(root, name), [ "-I", root, "-I", repo, native("environment-update.cpp") ],
      { flags: [ "-std=c++17", "-O2", ...flags ], timeout: 10000, maxBuffer: 1 << 20 });
    for (const windows of [ false, true ]) {
      const executable = build(windows ? "windows" : "portable", [ "-Wall", "-Wextra", ...windowsFlags(windows) ]);
      for (let mode = 0; mode < 10; mode++) {
        expectRun(executable, [ String(mode) ], { timeout: 3000, maxBuffer: 1 << 20 });
      }
    }
    // The old libuv-only update must expose the stale CRT.
    const baseline = build("old-os-only", [ "-D_WIN32", "-DMOM_ENV_OS_ONLY_BASELINE" ]);
    expectRun(baseline, [ "0" ], { timeout: 3000, status: 3 });
    const binding = read("runtime/event-loop.cpp");
    assert.match(binding, /const int status = setEnvironment\(name\.c_str\(\), args\[1\]\.isNull\(\) \? nullptr : value\.c_str\(\)\)/);
  });

  test("native compile-option routes retain their first-job allowlist", { skip: process.platform === "win32" }, () => {
    const sycl = path.join(__dirname, "../sycl");
    const publisher = extractCppBlock(read("sycl/algo-params.inc"), "void sycl_set_compile_options(");
    assert.match(publisher, /switch \(sycl_compile_options_for\(algo\)\)/);
    const routes = { etchash: [ "etchash" ], progpow: [ ...require("../miner/algorithms").PROGPOW_ALGOS ],
      autolykos2: [ "autolykos2" ], cnGpu: [ "cn/gpu" ], alchemistLargeGrf: [ "c29", "c30", "zhash", "xelishashv3" ],
      hoohash: [ "hoohash" ],
      none: [ "", "octopus", "pearlhash", "rx/0", "equihash192_7", "nexapow" ]};
    const checks = Object.entries(routes).flatMap(([ route, names ]) => names.map(name =>
      `static_assert(sycl_compile_options_for(${JSON.stringify(name)}) == SyclCompileOptions::${route});`));
    expectRun("c++", [ "-std=c++17", "-I", sycl, "-x", "c++", "-fsyntax-only", "-" ],
      { input: [ '#include "lib.h"', ...checks ].join("\n"), timeout: 5000 });
  });
});

test.describe("Native asynchronous standard output", { concurrency: false }, () => {
  isolateHooks([ "__momOutputOpen", "__momTCPWrite", "__momTCPEnd", "__momHandleClose", "__momWrite" ]);
  let callbacks;
  let written;
  let stdout;
  let stderr;
  function dispatch(id, event, value) {
    const callback = callbacks.get(id); if (!callback) { throw new Error("Missing output callback"); }
    callback(event, value);
  }
  test.beforeEach(() => {
    callbacks = new Map(); written = [];
    globalThis.__momOutputOpen = (fd, callback) => { callbacks.set(fd, callback); return fd; };
    globalThis.__momTCPWrite = (id, bytes) => { written.push({ id, bytes: Buffer.from(bytes) }); return bytes.length < 65536; };
    globalThis.__momHandleClose = () => undefined;
    globalThis.__momTCPEnd = () => undefined;
    globalThis.__momWrite = () => { assert.fail("Pipe output must not use synchronous fs writes"); };
    const process = processFixture();
    assert.ok(process.stdout instanceof Pipe); assert.ok(process.stderr instanceof Pipe);
    stdout = process.stdout; stderr = process.stderr;
  });
  test("pipe-backed stdout and stderr use the shared stream queue", () => {
    stdout.write("out"); stderr.write("err");
    assert.deepEqual(written, [{ id: 1, bytes: Buffer.from("out") }, { id: 2, bytes: Buffer.from("err") }]);
  });
  test("large writes return backpressure without invoking completion synchronously", () => {
    let complete = false; assert.equal(stdout.write(Buffer.alloc(65536), () => { complete = true; }), false);
    assert.equal(complete, false); assert.equal(stdout.writableLength, 65536);
  });
  test("write acknowledgement updates the exact retained byte count", () => {
    stdout.write("é-💎"); assert.equal(stdout.writableLength, 7); dispatch(1, "write");
    assert.equal(stdout.writableLength, 0);
  });
  test("flush callbacks wait for all preceding queued writes", () => {
    const order = [];
    stdout.write("payload", () => order.push("payload")); stdout.write("", () => order.push("flush"));
    assert.deepEqual(order, []); dispatch(1, "write"); assert.deepEqual(order, [ "payload" ]);
    dispatch(1, "write"); assert.deepEqual(order, [ "payload", "flush" ]);
  });
  test("stderr flush ownership is independent from stdout", () => {
    let out = false, err = false;
    stdout.write("out", () => { out = true; }); stderr.write("err", () => { err = true; });
    dispatch(2, "write"); assert.equal(err, true); assert.equal(out, false);
  });
  test("byte views and embedded NULs preserve their exact range", () => {
    stdout.write(Buffer.from("!a\0é!").subarray(1, 5)); assert.equal(written[0]?.bytes.toString("hex"), "6100c3a9");
  });
  test("the stream cap rejects excess data before a partial native write", () => {
    stdout.write(Buffer.alloc(32 * 1024 * 1024)); assert.equal(written.length, 1);
    assert.throws(() => stdout.write("x"), /32 MiB/); assert.equal(written.length, 1);
  });
  test("completion errors are not disguised as successful flushes", () => {
    const result = { error: undefined };
    stdout.write("pending", (error) => { result.error = error; }); dispatch(1, "close");
    assert.ok(result.error instanceof Error); assert.equal(stdout.writableLength, 0);
  });
  test("native failures are emitted asynchronously and cannot spin in a write retry loop", async () => {
    const expected = Object.assign(new Error("closed"), { code: "EPIPE" });
    globalThis.__momTCPWrite = () => { throw expected; };
    let event, callback;
    stdout.on("error", (error) => { event = error; });
    assert.equal(stdout.write("pending", (error) => { callback = error; }), false);
    assert.equal(event, undefined); assert.equal(callback, undefined);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(event, expected); assert.equal(callback, expected);
  });
  test("file/terminal descriptors retain the synchronous path instead of inventing a pipe", () => {
    globalThis.__momOutputOpen = () => null;
    globalThis.__momWrite = (fd, bytes) => {
      written.push({ id: fd, bytes: Buffer.from(bytes) });
      return bytes.length;
    };
    const process = processFixture();
    assert.equal(process.stdout instanceof Pipe, false); process.stdout.write("file");
    assert.equal(written[0]?.bytes.toString(), "file");
  });
});

test.describe("Native process startup", { concurrency: false }, () => {
  isolateHooks([ "__momCwd", "__momChdir", "__momExitNow", "__momNextTick", "__momOutputOpen", "__momWrite", "__momTCPWrite" ]);
  let process;
  let ticks;
  let directory = "/initial";
  test.beforeEach(() => {
    ticks = []; directory = "/initial";
    globalThis.__momOutputOpen = () => null;
    globalThis.__momCwd = () => directory;
    globalThis.__momChdir = (value) => { directory = value.split("\0")[0] || ""; };
    globalThis.__momNextTick = (callback) => { ticks.push(callback); };
    process = processFixture({ execPath: "/bin/mom", arguments: [ "mine", "é-💎", "--", "" ], pid: 123, ppid: 100 });
  });
  testValue("original CLI receives every argument after its synthetic script slot",
    assert.deepEqual, () => process.argv, [ "/bin/mom", "/bin/mom", "mine", "é-💎", "--", "" ]);
  testValue("startup metadata comes from the OS bridge",
    assert.deepEqual, () => [ process.execPath, process.platform, process.arch, process.pid, process.ppid ],
    [ "/bin/mom", "linux", "x64", 123, 100 ]);
  test("cwd reads current state instead of a startup snapshot", () => {
    assert.equal(process.cwd(), "/initial"); directory = "/other"; assert.equal(process.cwd(), "/other");
  });
  test("chdir delegates Unicode paths without rewriting them", () => {
    process.chdir("/work/é-💎"); assert.equal(directory, "/work/é-💎");
  });
  test("chdir rejects non-string inputs before the OS call and preserves C-string semantics", () => {
    assert.throws(() => process.chdir(7), TypeError);
    assert.equal(directory, "/initial");
    process.chdir("/work\0ignored"); assert.equal(directory, "/work");
  });
  test("OS chdir failures are not reported as a successful change", () => {
    globalThis.__momChdir = () => { throw new Error("denied"); };
    assert.throws(() => process.chdir("/denied"), /denied/); assert.equal(directory, "/initial");
  });
  test("exit status is initially unset and nullable assignments reset it", () => {
    assert.equal(process.exitCode, undefined); process.exitCode = 2;
    Reflect.set(process, "exitCode", null); assert.equal(process.exitCode, undefined);
    process.exitCode = 2; process.exitCode = undefined; assert.equal(process.exitCode, undefined);
  });
  testRows("integer exit codes use Node's signed 32-bit wrapping", [ -2147483649, -1, 0, 2147483648, 4294967295, 4294967296 ], (value) => {
    process.exitCode = value; assert.equal(process.exitCode, value | 0);
  });
  testRows("nonempty numeric strings preserve Node coercion", [ "1", " 2 ", "0x10", "1e3" ], (value) => {
    Reflect.set(process, "exitCode", value); assert.equal(process.exitCode, Number(value) | 0);
  });
  const setExitCode = value => Reflect.set(process, "exitCode", value);
  rejectCases(setExitCode, { code: "ERR_INVALID_ARG_TYPE" }, [
    [ "invalid exit code types cannot silently mean success", "", " ", false, {}, 1n, Symbol("bad") ],
  ]);
  rejectCases(setExitCode, { code: "ERR_OUT_OF_RANGE" }, [
    [ "nonintegral and nonfinite exit codes are rejected", 1.5, NaN, Infinity, "1.5", "no" ],
  ]);
  test("failed status validation preserves the preceding status", () => {
    process.exitCode = 7; assert.throws(() => Reflect.set(process, "exitCode", {})); assert.equal(process.exitCode, 7);
  });
  test("forced exit uses stored status unless explicitly replaced", () => {
    globalThis.__momExitNow = (code) => { throw Object.assign(new Error("exit"), { status: code }); };
    process.exitCode = 9; assert.throws(() => process.exit(), { status: 9 });
    assert.throws(() => process.exit("12"), { status: 12 });
    assert.throws(() => process.exit(null), { status: 12 });
  });
  test("invalid forced-exit arguments do not reach the OS", () => {
    globalThis.__momExitNow = () => { assert.fail("unexpected exit"); };
    assert.throws(() => process.exit(false), TypeError);
  });
  test("nextTick defers invocation and preserves callback arguments", () => {
    const observed = [];
    process.nextTick((...values) => observed.push(values), 3, "é");
    assert.deepEqual(observed, []); assert.equal(ticks.length, 1); ticks[0]?.();
    assert.deepEqual(observed, [[ 3, "é" ]]);
  });
  test("invalid nextTick callbacks are rejected before enqueue", () => {
    assert.throws(() => process.nextTick(4), TypeError);
    assert.equal(ticks.length, 0);
  });
  test("Windows stdout and stderr finish partial Unicode pipe writes before forced exit", () => {
    const writes = [];
    globalThis.__momOutputOpen = () => { assert.fail("Windows stdio must not queue asynchronous pipe output"); };
    globalThis.__momWrite = (fd, data) => {
      const part = Buffer.from(data).subarray(0, 2); writes.push([ fd, part ]); return part.length;
    };
    const target = processFixture({ execPath: "C:\\mom.exe", platform: "win32" });
    let called = false;
    target.stdout.write("help é-💎\n", () => { called = true; });
    target.stderr.write("error\n");
    globalThis.__momExitNow = () => {
      assert.equal(Buffer.concat(writes.filter(([ fd ]) => fd === 1).map(([ , data ]) => data)).toString(),
        "help é-💎\n");
      assert.equal(Buffer.concat(writes.filter(([ fd ]) => fd === 2).map(([ , data ]) => data)).toString(), "error\n");
      throw new Error("expected exit");
    };
    assert.throws(() => target.exit(1), /expected exit/);
    assert.equal(called, false); ticks[0]?.(); assert.equal(called, true);
  });
  test("Windows synchronous output rejects stalled or failed writes", () => {
    globalThis.__momOutputOpen = () => { assert.fail("unexpected asynchronous pipe"); };
    const target = processFixture({ execPath: "C:\\mom.exe", platform: "win32" });
    globalThis.__momWrite = () => 0;
    assert.throws(() => target.stdout.write("help"), /Synchronous output made no progress/);
    globalThis.__momWrite = () => { throw Object.assign(new Error("broken pipe"), { code: "EPIPE" }); };
    assert.throws(() => target.stderr.write("error"), { code: "EPIPE" });
  });
  test("POSIX pipes retain asynchronous writes and callback acknowledgements", () => {
    const callbacks = new Map();
    const writes = [];
    globalThis.__momOutputOpen = (fd, callback) => { callbacks.set(fd, callback); return fd; };
    globalThis.__momTCPWrite = (id, data) => { writes.push([ id, Buffer.from(data) ]); return true; };
    globalThis.__momWrite = () => { assert.fail("POSIX pipe output must not block on synchronous writes"); };
    const target = processFixture();
    let called = false;
    target.stdout.write("help", () => { called = true; }); target.stderr.write("error");
    assert.deepEqual(writes, [[ 1, Buffer.from("help") ], [ 2, Buffer.from("error") ]]);
    assert.equal(called, false); callbacks.get(1)?.("write"); assert.equal(called, true);
  });
});

isolateHooks([ "__momPipeRead", "__momStdinOpen", "__momTCPWrite", "__momTCPEnd", "__momHandleClose",
  "__momHandleRef", "__momSpawn", "__momProcessKill", "__momSignalStart", "__momOutputOpen" ]);

test.describe("Native worker pipe streams", { concurrency: false }, () => {
  let actions;
  test.beforeEach(() => {
    actions = [];
    globalThis.__momStdinOpen = () => { actions.push("open"); return 4; };
    globalThis.__momPipeRead = (id, value) => { actions.push(id, value); };
    globalThis.__momTCPEnd = (id) => { actions.push("end", id); };
    globalThis.__momHandleClose = (id) => { actions.push("close", id); };
    globalThis.__momHandleRef = (id, value) => { actions.push("ref", id, value); };
    globalThis.__momTCPWrite = (id, bytes) => { actions.push(id, Buffer.from(bytes)); return bytes.length < 65536; };
  });
  test("unused stdin is lazy and never opens fd 0", () => {
    const pipe = new Pipe(true); assert.equal(pipe.id, null); assert.deepEqual(actions, []);
  });
  test("data subscription opens stdin once and starts reads", () => {
    const pipe = new Pipe(true);
    pipe.on("data", () => undefined);
    pipe.on("data", () => undefined);
    pipe.resume();
    assert.deepEqual(actions, [ "open", 4, true ]);
  });
  test("stdin the event loop cannot poll reads as empty without native reads", async () => {
    globalThis.__momStdinOpen = () => { actions.push("open"); return null; };
    const pipe = new Pipe(true);
    const ended = new Promise((resolve) => pipe.on("end", resolve));
    pipe.on("data", () => assert.fail("unexpected data"));
    assert.equal(pipe.readable, false); await ended;
    pipe.resume(); assert.deepEqual(actions, [ "open" ]);
  });
  test("ending unused stdin never opens fd 0", () => { new Pipe(true).end(); assert.deepEqual(actions, []); });
  test("end listeners alone do not consume input", () => { new Pipe(true).on("end", () => undefined); assert.deepEqual(actions, []); });
  test("pause and resume issue native read changes only when state changes", () => {
    const pipe = new Pipe(true, 5); pipe.resume().resume(); pipe.pause().pause();
    assert.deepEqual(actions, [ 5, true, 5, false ]); assert.equal(pipe.destroyed, false);
  });
  test("pause before the first data listener remains paused until resumed", () => {
    const pipe = new Pipe(true); pipe.pause(); pipe.on("data", () => undefined);
    assert.deepEqual(actions, []); pipe.resume(); pipe.resume();
    assert.deepEqual(actions, [ "open", 4, true ]);
  });
  test("split UTF-8 is decoded and tail is flushed before end", () => {
    const result = []; const pipe = new Pipe(true, 5).setEncoding("utf8");
    pipe.on("data", (value) => result.push(value)); pipe.on("end", () => result.push("end"));
    pipe.receive("data", Uint8Array.from([ 0xc3 ]).buffer); pipe.receive("data",
      Uint8Array.from([ 0xa9, 0xc3 ]).buffer);
    pipe.receive("end"); assert.deepEqual(result, [ "é", "�", "end" ]);
  });
  test("binary reads retain byte ownership and Buffer identity", () => {
    let result; const pipe = new Pipe(true, 5); pipe.on("data", (value) => { result = value; });
    pipe.receive("data", Uint8Array.from([ 0, 255 ]).buffer); assert.equal(Buffer.isBuffer(result), true);
    assert.deepEqual(result, Buffer.from([ 0, 255 ]));
  });
  test("writes preserve byte ranges and explicit string encoding", () => {
    const pipe = new Pipe(false, 6); pipe.write(Buffer.from("!raw!").subarray(1, 4)); pipe.write("ff", "hex");
    assert.deepEqual(actions, [ 6, Buffer.from("raw"), 6, Buffer.from([ 255 ]) ]);
  });
  test("backpressure clears only on acknowledged writes", () => {
    const pipe = new Pipe(false, 6); let drained = 0; pipe.on("drain", () => drained++);
    assert.equal(pipe.write(Buffer.alloc(65536)), false); assert.equal(pipe.writableLength, 65536);
    pipe.receive("write"); assert.equal(pipe.writableLength, 0); assert.equal(drained, 1);
  });
  test("write callbacks precede drain and run once", () => {
    const order = []; const pipe = new Pipe(false, 6); pipe.on("drain", () => order.push("drain"));
    pipe.write(Buffer.alloc(65536), () => order.push("callback")); pipe.receive("write"); pipe.receive("write");
    assert.deepEqual(order, [ "callback", "drain" ]);
  });
  test("end queues shutdown after preceding writes", () => {
    const pipe = new Pipe(false, 6); pipe.end("last"); assert.equal(pipe.writable, false);
    pipe.end(); assert.deepEqual(actions, [ 6, Buffer.from("last"), "end", 6 ]);
  });
  test("destroy is idempotent and never opens an unused stdin", () => {
    new Pipe(true).destroy().destroy(); assert.deepEqual(actions, []);
    const pipe = new Pipe(true, 5); pipe.destroy().destroy(); assert.deepEqual(actions, [ "close", 5 ]);
  });
  test("close fails pending writes and releases accounting", () => {
    let error; const pipe = new Pipe(false, 6); pipe.write("x", (value) => { error = value; });
    pipe.receive("close"); assert.match(String(error), /closed/); assert.equal(pipe.writes.length, 0);
    assert.equal(pipe.writableLength, 0); assert.equal(pipe.destroyed, true);
  });
  test("destroyed input ignores stale data and duplicate close notifications", () => {
    const pipe = new Pipe(true, 5); let dataCount = 0, closeCount = 0;
    pipe.on("data", () => dataCount++); pipe.on("close", () => closeCount++);
    pipe.destroy(); pipe.receive("data", Uint8Array.from([ 1 ]).buffer); pipe.receive("close"); pipe.receive("close");
    assert.deepEqual([ dataCount, closeCount ], [ 0, 1 ]); assert.deepEqual(actions, [ 5, true, "close", 5 ]);
  });
  test("ref and unref target only the owned pipe", () => {
    new Pipe(true, 6).ref().unref(); assert.deepEqual(actions, [ "ref", 6, true, "ref", 6, false ]);
  });
});

test.describe("Native same-executable child workers", { concurrency: false }, () => {
  let dispatch;
  let launches;
  let kills;
  test.beforeEach(() => {
    launches = []; kills = [];
    globalThis.__momSpawn = (args, env, callback) => {
      launches.push({ args, env }); dispatch = callback;
      return { id: 1, pid: 100, stdin: 2, stdout: 3, stderr: 4 };
    };
    globalThis.__momProcessKill = (id, signal) => { kills.push([ id, signal ]); return true; };
    globalThis.__momPipeRead = () => undefined;
    globalThis.__momHandleRef = () => undefined;
  });
  test("spawn uses the executable directly without shell or PATH search", () => {
    const worker = spawn(process.execPath, [ "", "é-💎", "--" ], { env: { FIXTURE: "value" }});
    assert.deepEqual(launches[0], { args: [ process.execPath, "", "é-💎", "--" ], env: [ "FIXTURE=value" ]});
    assert.equal(worker.pid, 100);
  });
  test("only explicit worker launches discard the synthetic script slot", () => {
    spawn(process.execPath, [ process.execPath, "test", "rx/0" ], { env: { MOM_CLUSTER_WORKER: "1" }});
    assert.deepEqual(launches[0]?.args, [ process.execPath, "test", "rx/0" ]);
  });
  test("non-worker arguments are never heuristically rewritten", () => {
    spawn(process.execPath, [ process.execPath, "test" ], { env: {}});
    assert.deepEqual(launches[0]?.args, [ process.execPath, process.execPath, "test" ]);
  });
  test("worker mode requires the original synthetic slot", () => {
    assert.throws(() => spawn(process.execPath, [ "test" ], { env: { MOM_CLUSTER_WORKER: "1" }}), /script slot/);
    assert.equal(launches.length, 0);
  });
  test("other executables, NUL arguments and shell options are rejected", () => {
    assert.throws(() => spawn("external-program"), /only this executable/);
    assert.throws(() => spawn(process.execPath, [ "bad\0arg" ]), /string arguments/);
    assert.throws(() => spawn(process.execPath, [], { shell: true }), /Unsupported/);
    assert.equal(launches.length, 0);
  });
  test("invalid environments cannot cross the native boundary", () => {
    for (const env of [{ "BAD=KEY": "x" }, { GOOD: "bad\0value" }, { "": "bad" }]) {
      assert.throws(() => spawn(process.execPath, [], { env }), /environment/);
    }
    assert.equal(launches.length, 0);
  });
  test("undefined environment values are omitted and Unicode stays exact", () => {
    spawn(process.execPath, [], { env: { OMIT: undefined, VALUE: "é-💎" }});
    assert.deepEqual(launches[0]?.env, [ "VALUE=é-💎" ]);
  });
  test("unsupported stdio is not silently replaced", () => {
    assert.throws(() => spawn(process.execPath, [], { stdio: "inherit" }), /three pipe/);
    assert.equal(launches.length, 0);
  });
  test("kill targets only its native process capability", () => {
    const worker = spawn(process.execPath); assert.equal(worker.kill("SIGTERM"), true);
    assert.equal(worker.killed, true); assert.deepEqual(kills, [[ 1, "SIGTERM" ]]);
  });
  test("exit precedes close and close waits for all three pipes", () => {
    const order = []; const worker = spawn(process.execPath);
    worker.on("exit", (code, signal) => order.push([ "exit", code, signal ]));
    worker.on("close", (code, signal) => order.push([ "close", code, signal ]));
    dispatch("exit", { code: 23, signal: null }); dispatch("stdout:close"); dispatch("stderr:close");
    assert.deepEqual(order, [[ "exit", 23, null ]]); dispatch("stdin:close"); dispatch("processClose");
    assert.deepEqual(order, [[ "exit", 23, null ], [ "close", 23, null ]]);
  });
  testCases([
    [ "signal termination reports a signal rather than a successful exit", "SIGKILL" ],
    [ "crash signals preserve their names without a platform-number decoder", "SIGSEGV" ],
  ], (_t, signal) => {
    const worker = spawn(process.execPath);
    dispatch("exit", { code: null, signal });
    assertProperties(worker, { signalCode: signal, exitCode: null });
  });
  test("failed launch emits error and closes without a fake exit event", () => {
    const order = []; const worker = spawn(process.execPath);
    worker.on("error", () => order.push("error")); worker.on("exit", () => order.push("exit"));
    worker.on("close", (code) => order.push(code));
    dispatch("error", Object.assign(new Error("denied"), { errno: -13 }));
    for (const name of [ "stdin", "stdout", "stderr" ]) { dispatch(name + ":close"); }
    dispatch("processClose"); assert.deepEqual(order, [ "error", -13 ]);
  });
  test("late launch errors still close after all streams and the process handle close", () => {
    const order = [], worker = spawn(process.execPath);
    worker.on("error", () => order.push("error")); worker.on("close", (code) => order.push(code));
    for (const name of [ "stdin", "stdout", "stderr" ]) { dispatch(name + ":close"); }
    dispatch("processClose"); assert.deepEqual(order, []);
    dispatch("error", Object.assign(new Error("denied"), { errno: -13 }));
    assert.deepEqual(order, [ "error", -13 ]);
  });
});

test.describe("Native process signal subscriptions", { concurrency: false }, () => {
  let subscriptions;
  let callbacks;
  let closed;
  let process;
  test.beforeEach(() => {
    subscriptions = []; callbacks = []; closed = [];
    globalThis.__momOutputOpen = () => null;
    globalThis.__momSignalStart = (name, callback) => {
      callbacks.push(callback); subscriptions.push([ name, callbacks.length ]); return callbacks.length;
    };
    globalThis.__momHandleClose = (id) => { closed.push(id); };
    process = processFixture();
  });
  test("unused signals create no OS handles", () => { assert.deepEqual(subscriptions, []); });
  test("first listener creates one native subscription", () => {
    process.on("SIGTERM", () => undefined); assert.deepEqual(subscriptions, [[ "SIGTERM", 1 ]]);
  });
  test("several listeners share that subscription", () => {
    process.on("SIGTERM", () => undefined); process.on("SIGTERM", () => undefined); assert.equal(subscriptions.length, 1);
  });
  test("signal delivery preserves its name argument", () => {
    let observed; process.on("SIGTERM", (name) => { observed = name; }); callbacks[0]?.(); assert.equal(observed, "SIGTERM");
  });
  test("removing the final listener closes the OS handle", () => {
    const handler = () => undefined; process.on("SIGTERM", handler); process.removeListener("SIGTERM", handler);
    assert.deepEqual(closed, [ 1 ]);
  });
  test("removing only one listener keeps the shared OS handle", () => {
    const handler = () => undefined; process.on("SIGTERM", handler); process.on("SIGTERM", () => undefined);
    process.removeListener("SIGTERM", handler); assert.deepEqual(closed, []);
  });
  test("once listeners close the subscription after delivery", () => {
    let calls = 0; process.once("SIGTERM", () => calls++); callbacks[0]?.(); callbacks[0]?.();
    assert.equal(calls, 1); assert.deepEqual(closed, [ 1 ]);
  });
  test("subscribing again creates a fresh capability", () => {
    process.once("SIGTERM", () => undefined); callbacks[0]?.(); process.on("SIGTERM", () => undefined);
    assert.deepEqual(subscriptions, [[ "SIGTERM", 1 ], [ "SIGTERM", 2 ]]);
  });
  test("ordinary message events do not become OS signal handlers", () => {
    let value; process.on("message", (message) => { value = message; }); process.emit("message", 42);
    assert.equal(value, 42); assert.deepEqual(subscriptions, []);
  });
  test("OS subscription errors propagate before a listener is installed", () => {
    globalThis.__momSignalStart = () => { throw new Error("OS error"); };
    assert.throws(() => process.on("SIGTERM", () => undefined), /OS error/); assert.equal(process.listenerCount("SIGTERM"), 0);
  });
});

function auditFixture(t, content) {
  const file = path.join(tempDir(t, "mom-native-audit-"), "evidence");
  if (content !== undefined) { fs.writeFileSync(file, content); }
  return file;
}

test.describe("Native static archive signature admission", () => {
  const signature = (name, content, expected) =>
    test(name, t => assert.equal(isStaticArchive(auditFixture(t, content)), expected));
  signature("accepts a regular archive signature with 0 payload bytes", "!<arch>\n", true);
  signature("accepts a regular archive signature with 7 payload bytes", "!<arch>\npayload", true);
  for (const content of [ "", "!<arch>", "!<thin>\n", "\x7fELF", "!<arch>\r" ]) {
    signature("rejects signature " + JSON.stringify(content), content, false);
  }
  fixtureTest("high-bit bytes cannot alias the ASCII archive marker", auditFixture, (file) => {
    for (let index = 0; index < 8; index++) {
      const bytes = Buffer.from("!<arch>\n"); bytes[index] = (bytes[index] || 0) | 128;
      fs.writeFileSync(file, bytes); assert.equal(isStaticArchive(file), false);
    }
  });
  test("rejects a non-regular directory", (t) => {
    let accepted = false;
    try { accepted = isStaticArchive(path.dirname(auditFixture(t))); } catch (error) {
      assert.ok([ "EISDIR", "EACCES", "EPERM" ].includes(error.code || ""));
    }
    assert.equal(accepted, false);
  });
  fixtureTest("a POSIX FIFO cannot block archive discovery", auditFixture, { skip: process.platform === "win32" }, (file) => {
    expectRun("mkfifo", [ file ], { timeout: 5000 });
    assert.equal(isStaticArchive(file), false);
  });
  test("admission reads only eight bytes and never the whole payload", (t) => {
    const file = auditFixture(t, "!<arch>\npayload");
    const read = t.mock.method(fs, "readSync");
    t.mock.method(fs, "readFileSync", () => { throw new Error("whole-file archive read"); });
    try {
      assert.equal(isStaticArchive(file), true); assert.equal(read.mock.callCount(), 1);
      assert.deepEqual(read.mock.calls[0]?.arguments.slice(2), [ 0, 8, 0 ]);
    } finally { t.mock.restoreAll(); }
  });
  testCases([
    [ "short reads fail closed and close their descriptor", () => 7 ],
    [ "read errors propagate after closing the descriptor", () => { throw new Error("fixture read"); }, /fixture read/ ],
  ], (t, read, error) => {
    const file = auditFixture(t, "!<arch>\n");
    checkReadFailure(t, read, () => isStaticArchive(file), error);
  });
  test("missing input is not accepted", (t) => { assert.throws(() => isStaticArchive(auditFixture(t)), /ENOENT/); });
});

function rejectTable(name, content, expected, required) {
  test(name, t => {
    const file = auditFixture(t, content());
    assert.throws(() => auditNativeSymbolFile(file, required), expected);
  });
}

test.describe("Native linked factory completeness", () => {
  const name = "mom_native_gpu_oneapi";
  for (const type of [ "T", "W" ]) {
    test(`accepts a real global ${type} factory definition`, (t) => {
      assert.equal(auditNativeSymbolFile(auditFixture(t, `0123 ${type} ${name}\n`), [ name ]).lines, 1);
    });
  }
  const rejectSymbols = (title, text, expected, required = [ name ]) => rejectTable(title, () => text, expected, required);
  for (const text of [ ` U ${name}\n`, `0123 T ${name}_other\n`, `0123 t ${name}\n` ]) {
    rejectSymbols(`refuses non-definition ${JSON.stringify(text.trim())}`, text, /Missing linked native symbols/);
  }
  rejectSymbols("every required graph must exist, not just the first", `0123 T ${name}\n`, /mom_native_gpu_dpcpp/, [ name, "mom_native_gpu_dpcpp" ]);
  rejectSymbols("Node/V8 scanning continues after all required factories are found", `0123 T ${name}\n0124 T node::Start()\n`, /Node\/V8\/N-API/);
  test("the final unterminated factory is still checked", (t) => {
    assert.equal(auditNativeSymbolFile(auditFixture(t, `0123 T ${name}`), [ name ]).lines, 1);
  });
  testRejections("malformed, duplicate or excessive symbol requests fail before opening a file",
    values => auditNativeSymbolFile("/missing-file", values),
    () => [[ "" ], [ "bad\nname" ], [ "a", "a" ], [ "a".repeat(129) ], Array.from({ length: 65 }, (_, i) => `x${i}`) ], /Invalid required native symbols/);
  rejectSymbols("an unrelated valid table cannot pass an absent required factory", "0123 T unrelated\n", /Missing linked native symbols/);
});

test.describe("Native streamed symbol audit", () => {
  test("accepts a complete table beyond the old 64-MiB admission without a giant string", (t) => {
    const file = auditFixture(t), fd = fs.openSync(file, "wx"), block = Buffer.alloc(64 << 10, " ");
    for (let i = 511; i < block.length; i += 512) { block[i] = 10; }
    try { for (let i = 0; i < 1025; i++) { fs.writeSync(fd, block); } } finally { fs.closeSync(fd); }
    assert.deepEqual(auditNativeSymbolFile(file), { bytes: 1025 * block.length, lines: 1025 * 128 });
  });
  for (const symbol of [ "node::Start", "v8::Isolate", "__imp_napi_create_object" ]) {
    rejectTable(`rejects ${symbol} across a read boundary`, () => " \n".repeat(((64 << 10) - 4) / 2) + symbol + "\n", /Node\/V8\/N-API/);
  }
  rejectTable("rejects a forbidden final symbol without a newline", () => "0000 T safe\n0001 T napi_create_object", /Node\/V8\/N-API/);
  test("preserves UTF-8 boundaries and legitimate nested node classes", (t) => {
    const text = " \n".repeat(((64 << 10) - 2) / 2) + "xé sycl::graph::node::run()\n";
    assert.equal(auditNativeSymbolFile(auditFixture(t, text)).bytes, Buffer.byteLength(text));
  });
  for (const suffix of [ "", "\n" ]) {
    rejectTable(`rejects an oversized ${suffix ? "complete" : "unfinished"} line`, () => " ".repeat((64 << 10) + 1) + suffix, /symbol line/);
  }
  test("rejects an excessive sparse file before reading it", (t) => {
    const file = auditFixture(t, ""); fs.truncateSync(file, (512 << 20) + 1);
    assert.throws(() => auditNativeSymbolFile(file), /excessive native symbol data/);
  });
  fixtureTest("rejects missing, empty and non-regular evidence", auditFixture, (file) => {
    assert.throws(() => auditNativeSymbolFile(file), /ENOENT/);
    fs.writeFileSync(file, ""); assert.throws(() => auditNativeSymbolFile(file), /Missing/);
    assert.throws(() => auditNativeSymbolFile(path.dirname(file)), /Missing|EISDIR/);
  });
  test("counts CRLF rows and the final unterminated row", (t) => {
    const text = "0000 T safe\r\n0001 W sycl::node::run()";
    assert.deepEqual(auditNativeSymbolFile(auditFixture(t, text)), { bytes: Buffer.byteLength(text), lines: 2 });
  });
  for (const field of [ "size", "mtimeMs", "ctimeMs" ]) {
    test(`rejects a concurrent ${field} change even when the scanned byte count matches`, (t) => {
      const file = auditFixture(t, "0000 T safe\n");
      const stat = fs.statSync(file), changed = Object.assign({}, stat);
      Reflect.set(changed, field, Reflect.get(stat, field) + 1);
      let calls = 0;
      t.mock.method(fs, "fstatSync", () => ++calls === 1 ? stat : changed);
      try { assert.throws(() => auditNativeSymbolFile(file), /changed during audit/); } finally { t.mock.restoreAll(); }
    });
  }
});

test.describe("Native Linux deployment ABI baseline", () => {
  const check = (versions, baseline = "2.39") => auditNativeGlibc(versions, baseline);
  testCases([
    [ "accepts old numeric glibc symbol versions", "Name: GLIBC_2.2.5\nName: GLIBC_2.34\n", [ "2.2.5", "2.34" ]],
    [ "accepts the exact selected baseline", "Name: GLIBC_2.39", [ "2.39" ]],
    [ "deduplicates requirements without confusing other version namespaces",
      "Name: GLIBC_2.34\nName: GLIBCXX_3.4\nName: GLIBC_2.34", [ "2.34" ]],
    [ "fully static fixtures can have no version requirements", "No version information found in this file.", []],
  ], (_t, versions, expected) => assert.deepEqual(check(versions), expected));
  test("records the glibc RELR ABI feature without treating it as a numeric version", () => {
    assert.deepEqual(check("Name: GLIBC_2.38\nName: GLIBC_ABI_DT_RELR"), [ "2.38", "ABI_DT_RELR" ]);
    assert.deepEqual(check("Name: GLIBC_ABI_DT_RELR", "2.36"), [ "ABI_DT_RELR" ]);
  });
  test("rejects a new libm reference even though its SONAME is unchanged", () => {
    nativeDependencies("(NEEDED) [libm.so.6]");
    assert.throws(() => check("Name: GLIBC_2.43"), /2.43 exceeds.*2.39/);
  });
  testThrows("RELR ABI admission requires the glibc release that introduced DT_RELR",
    () => check("Name: GLIBC_2.34\nName: GLIBC_ABI_DT_RELR", "2.35"), /GLIBC_ABI_DT_RELR requires glibc >= 2\.36/);
  testCases([
    [ "compares numeric components, not lexical strings", "2.100", "2.39", "2.9", "2.39" ],
    [ "handles patch-level baselines explicitly", "2.2.5", "2.2.4", "2.2.5", "2.2.5" ],
    [ "a major version increase cannot bypass admission", "3.0", "2.99" ],
  ], (_t, newer, limit, allowed, baseline) => {
    if (allowed) { assert.deepEqual(check("Name: GLIBC_" + allowed, baseline), [ allowed ]); }
    assert.throws(() => check("Name: GLIBC_" + newer, limit), /exceeds/);
  });
  testRejections("private or unrecognized glibc version labels fail closed",
    name => check("Name: GLIBC_" + name),
    [ "PRIVATE", "ABI_NEW", "ABI_DT_RELR_BROKEN", "2.39.0.1", "2.x" ], /Invalid native glibc/);
  testRejections("requires an explicit bounded numeric baseline",
    baseline => check("", baseline), [ "", "latest", "2", "2.39\n", "9999.1" ], /baseline/);
  testRejections("empty or truncated tool output cannot prove a deployment ABI floor",
    check, [ "", "Version needs section", "Name: GLIBC_2." ], /Missing native ELF|Invalid native glibc/);
  test("the glibc 2.31 baseline rejects the DT_RELR loader ABI that packed relocations would add", () => {
    assert.throws(() => auditNativeGlibc("Name: GLIBC_2.30\nName: GLIBC_ABI_DT_RELR", linuxGlibcBaseline), /requires glibc >= 2\.36; selected baseline 2\.31/);
    assert.throws(() => auditNativeGlibc("Name: GLIBC_2.32", linuxGlibcBaseline), /2\.32 exceeds selected baseline 2\.31/);
    assert.deepEqual(auditNativeGlibc("Name: GLIBC_2.2.5\nName: GLIBC_2.30", linuxGlibcBaseline), [ "2.2.5", "2.30" ]);
  });
});

test.describe("Native symbol-version needs", () => {
  const needs = (rows) => "Version needs section '.gnu.version_r' contains 3 entries:\n" +
    " Addr: 0x0000000000000400  Offset: 0x000400  Link: 7 (.dynstr)\n" + rows;
  test("accepts GLIBC versions from the allowed system libraries", () => {
    assert.deepEqual(auditNativeVersionNeeds(needs("  000000: Version: 1  File: libpthread.so.0  Cnt: 1\n" +
      "  0x0010:   Name: GLIBC_2.2.5  Flags: none  Version: 4\n  0x0020: Version: 1  File: librt.so.1  Cnt: 1\n" +
      "  0x0030:   Name: GLIBC_2.2.5  Flags: none  Version: 5\n  0x0040: Version: 1  File: libc.so.6  Cnt: 1\n" +
      "  0x0050:   Name: GLIBC_2.30  Flags: none  Version: 2\n")),
    { files: [ "libpthread.so.0", "librt.so.1", "libc.so.6" ], names: [ "GLIBC_2.2.5", "GLIBC_2.30" ]});
    assert.deepEqual(auditNativeVersionNeeds("No version information found in this file."), { files: [], names: []});
  });
  test("rejects dynamically linked libstdc++ or libgcc_s versions", () => {
    assert.throws(() => auditNativeVersionNeeds(needs("  000000: Version: 1  File: libstdc++.so.6  Cnt: 1\n" +
      "  0x0010:   Name: GLIBCXX_3.4  Flags: none  Version: 3\n")), /outside the allowed glibc libraries: libstdc\+\+\.so\.6/);
    assert.throws(() => auditNativeVersionNeeds(needs("  000000: Version: 1  File: libc.so.6  Cnt: 1\n" +
      "  0x0010:   Name: GCC_3.0  Flags: none  Version: 3\n")), /GCC_3\.0/);
    assert.throws(() => auditNativeVersionNeeds(""), /Missing native ELF version evidence/);
  });
  test("the release link keeps relative relocations unpacked and links librt for shm_open", () => {
    const source = fs.readFileSync(path.join(__dirname, "../scripts/build-native-application.js"), "utf8");
    assert.doesNotMatch(source, /"-Wl,-z,pack-relative-relocs"|--pack-dyn-relocs=relr/);
    assert.match(source, /"-lpthread", "-lrt"\s*\]/);
  });
});

test.describe("Native demangled symbol audit", () => {
  test("maintained SYCL command-graph node classes are not Node.js", () => {
    auditNativeSymbols("0000549020 T void sycl::_V1::ext::oneapi::experimental::node::update_range<1>(sycl::_V1::range<1>)\n");
  });
  test("AdaptiveCpp's HCF node classes are not Node.js", () => { auditNativeSymbols("0 W hipsycl::common::hcf_container::node::get_subnodes() const\n"); });
  for (const symbol of [ "node::Start(int, char**)", "vtable for node::Environment", "void run(node::Environment*)",
    "node::Environment::~Environment()", "v8::Isolate::New()", "void v8::HandleScope::Initialize()", "std::vector<v8::Value*>",
    "napi_create_function", "napi_call_function", "__imp_napi_get_value_string_utf8" ]) {
    test(`rejects ${symbol}`, () => { assert.throws(() => auditNativeSymbols("00000000 T " + symbol + "\n"), /Node\/V8\/N-API/); });
  }
  testThrows("symbol size admission cannot silently truncate a large archive",
    () => auditNativeSymbols(" ".repeat((64 << 20) + 1)), /excessive/);
});

const needed = (name) => `(NEEDED) [${name}]`;
const start = '100 execve("/mom", ["/mom"], 0x1) = 0\n';
const openLine = (syscall, file, result = "4") => {
  const flags = syscall === "creat" ? "0600" : syscall === "openat2" ? "{flags=O_RDONLY, mode=0}, 24" : "O_RDONLY";
  return `100 ${syscall}(${syscall.startsWith("openat") ? "AT_FDCWD, " : ""}"${file}", ${flags}) = ${result}\n`;
};
const open = (file) => openLine("openat", file, "3");
const probe = (file) => openLine("openat", file, "-1 ENOENT");

const rejectRuntime = (line, options) =>
  assert.throws(() => auditNativeTrace(start + line, "/mom", 1, options), /external runtime/, line);
const rejectDependencies = (names, options) => {
  for (const name of names) { assert.throws(() => nativeDependencies(needed(name), options), /dependency/, name); }
};

// Check the static dependency and the corresponding dynamic load against the same driver policy.
function admitDriver(name, root, options) {
  rejectDependencies([ name ]);
  assert.deepEqual(nativeDependencies(needed(name), options), [ name ]);
  auditNativeTrace(start + open(root + name), "/mom", 1, options);
}

function rejectDrivers(names, root, options) {
  rejectDependencies(names, options);
  for (const name of names) { rejectRuntime(open(root + name), options); }
}

test.describe("Native dependency and lazy-load audit", () => {
  testValue("accepts OS C/math/loader dependencies",
    assert.deepEqual, () => nativeDependencies("(NEEDED) [libc.so.6]\n(NEEDED) [libm.so.6]\n(NEEDED) [ld-linux-x86-64.so.2]"),
    [ "libc.so.6", "libm.so.6", "ld-linux-x86-64.so.2" ]);
  test("rejects an explicit compiler runtime dependency", () => { assert.throws(() => nativeDependencies("(NEEDED) [libgcc_s.so.1]"), /dependency/); });
  test("rejects a SYCL application runtime", () => { assert.throws(() => nativeDependencies("(NEEDED) [libacpp-rt.so]"), /dependency/); });
  test("a GPU build must explicitly admit the system CUDA driver", () => {
    assert.throws(() => nativeDependencies("(NEEDED) [libcuda.so.1]"), /dependency/);
    assert.deepEqual(nativeDependencies("(NEEDED) [libcuda.so.1]", { cudaDriver: true }), [ "libcuda.so.1" ]);
  });
  test("allowing the driver never admits application CUDA or compiler runtimes", () => {
    rejectDependencies([ "libcudart.so.12", "libnvrtc.so.12", "libLLVM.so.21", "libacpp-rt.so" ], { cudaDriver: true });
  });
  test("the CUDA trace exception is limited to observed system driver components", () => {
    const trace = start + open("/usr/lib/libcuda.so.1") + open("/usr/lib/libnvidia-ptxjitcompiler.so.1") + open("/usr/lib/libnvidia-ml.so.1");
    assert.throws(() => auditNativeTrace(trace, "/mom"), /external runtime/);
    auditNativeTrace(trace, "/mom", 1, { cudaDriver: true });
    assert.throws(() => auditNativeTrace(trace + open("/sdk/libnvrtc.so.12"), "/mom", 1, { cudaDriver: true }), /external runtime/);
  });
  test("Level Zero admits only its explicitly selected GPU driver identities, not an application loader", () => {
    for (const name of [ "libze_intel_gpu.so.1", "libze_intel_gpu_legacy1.so.1" ]) {
      admitDriver(name, "/usr/lib/", { levelZeroDriver: true });
    }
    rejectDrivers([ "libze_loader.so.1", "libur_adapter_level_zero.so.0", "libigc.so.2", "libintelocl.so",
      "libze_intel_npu.so.1" ], "/sdk/", { levelZeroDriver: true });
  });
  test("POSIX realtime services are OS libraries, not application runtime exemptions", () => {
    assert.deepEqual(nativeDependencies("(NEEDED) [librt.so.1]"), [ "librt.so.1" ]);
    auditNativeTrace(start + open("/usr/lib/librt.so.1"), "/mom");
  });
  test("does not permit search paths into a development installation", () => { assert.throws(() => nativeDependencies("(RUNPATH) [/opt/mom]"), /search path/); });
  test("does not confuse the OS loader cache with executable library code", () => {
    auditNativeTrace(start + open("/etc/ld.so.cache") + open("/lib/libc.so.6") + open("/proc/self/status"), "/mom");
  });
  testCases([
    [ "detects runtime libgcc loads absent from ELF NEEDED entries", open("/lib/libgcc_s.so.1") ],
    [ "rejects an unsuccessful optional plugin probe as well", probe("/opt/plugin.so") ],
    [ "rejects an interpreted/native addon loaded at runtime", open("/build/mom.node") ],
  ], (_t, line) => rejectRuntime(line));
  testThrows("rejects external compiler execution",
    () => auditNativeTrace(start + '101 execve("/usr/bin/llc", [], 0x1) = 0\n', "/mom", 2), /worker launch/);
  test("allows only the exact same image for an explicitly counted worker lane", () => {
    auditNativeTrace(start + start.replace("100", "101"), "/mom", 2);
    assert.throws(() => auditNativeTrace(start, "/mom", 2), /worker launch/);
  });
  test("missing or truncated trace data cannot pass", () => {
    assert.throws(() => auditNativeTrace("", "/mom"), /worker launch/);
    assert.throws(() => auditNativeTrace('execve("/mom"..., [], 0x1) = 0\n', "/mom"), /worker launch/);
    assert.throws(() => auditNativeTrace(start + 'execveat(4, "", [], 0x1, AT_EMPTY_PATH) = 0\n', "/mom"), /worker launch/);
  });
  test("a fully static binary can have no ELF dynamic section", () => { assert.deepEqual(nativeDependencies("There is no dynamic section."), []); });
});

test.describe("Native OpenCL GPU ICD audit boundaries", () => {
  for (const name of [ "libigdrcl.so", "libigdrcl_legacy1.so", "libnvidia-opencl.so.1", "libamdocl64.so", "libamdocl64.so.2", "libRusticlOpenCL.so.1" ]) {
    test(`${name} requires explicit OpenCL driver admission`, () => {
      admitDriver(name, "/usr/lib/x86_64-linux-gnu/intel-opencl/", { openclDriver: true });
    });
  }
  test("ICD admission does not permit an external ICD loader, application runtime or compiler", () => {
    rejectDrivers([ "libOpenCL.so.1", "libur_adapter_opencl.so.0", "libintelocl.so", "libigc.so.2", "libLLVM.so.21",
      "libstdc++.so.6", "libgcc_s.so.1" ], "/usr/lib/", { openclDriver: true });
  });
  test("absolute ICD paths must remain within normalized OS library roots", () => {
    for (const prefix of [ "/usr/lib/", "/usr/lib64/", "/lib/", "/lib64/" ]) {
      auditNativeTrace(start + open(prefix + "libigdrcl.so"), "/mom", 1, { openclDriver: true });
    }
    for (const prefix of [ "/tmp/", "/opt/sdk/", "../", "/usr/lib/../tmp/", "/usr/lib//", "/usr/lib/./" ]) {
      rejectRuntime(open(prefix + "libigdrcl.so"), { openclDriver: true });
    }
  });
  test("ICD identity is exact, not a filename prefix or case-insensitive match", () => {
    rejectDependencies([ "libigdrcl.so.extra", "libIGDRCL.so", "libnvidia-opencl.so.1.other" ], { openclDriver: true });
  });
  testThrows("OpenCL admission cannot waive the independent Level Zero driver selection",
    () => nativeDependencies("(NEEDED) [libze_intel_gpu.so.1]", { openclDriver: true }), /dependency/);
  test("driver identities are the loader boundary's name families, versioned or not", () => {
    assertRows([
      [ "libcuda.so", { cudaDriver: true }], [ "libcuda.so.2", { cudaDriver: true }], [ "libnvidia-ml.so", { cudaDriver: true }],
      [ "libze_intel_gpu.so.2", { levelZeroDriver: true }], [ "libze_intel_gpu_legacy2.so.1", { levelZeroDriver: true }],
      [ "libamdocl64.so.3", { openclDriver: true }], [ "libigdrcl_legacy2.so", { openclDriver: true }],
    ], ([ name, options ]) => assert.deepEqual(nativeDependencies(needed(name), options), [ name ]));
    rejectDependencies([ "libcuda.so.1x", "libcudaX.so.1", "libcuda.so..1", "librocdxg.so.1" ],
      { cudaDriver: true, levelZeroDriver: true, openclDriver: true });
    // The boundary's own driver roots qualify for an ICD path it found after the system loader missed it.
    auditNativeTrace(start + open("/opt/rocm/lib/libamdocl64.so"), "/mom", 1, { openclDriver: true });
    rejectRuntime(open("/opt/rocm-evil/lib/libamdocl64.so"), { openclDriver: true });
  });
});

test.describe("Native memory-only JIT include audit", () => {
  const rejectHeaders = (name, files, ...roots) => testRows(name, () => files,
    (file) => assert.throws(() => auditNativeHeaders(probe(file), ...roots), /disk header/));
  test("OS files are not mistaken for JIT inputs", () => { auditNativeHeaders(probe("/etc/ld.so.cache") + probe("/lib/libc.so.6")); });
  rejectHeaders("extensionless CUDA standard headers are rejected", [ "/sdk/cuda/std/cstdint" ]);
  rejectHeaders("absent SDK header probes fail too", [ "/sdk/cute/tensor.hpp" ]);
  rejectHeaders("any file inside an explicit include root is an input", [ "/sdk/include/metadata" ], [ "/sdk/include" ]);
  test("root matching observes path boundaries", () => { auditNativeHeaders(probe("/sdk/includes/output"), [ "/sdk/include" ]); });
  rejectHeaders("extensionless C++ and generic SDK include files cannot hide outside explicit roots",
    [ "/usr/include/c++/13/vector", "/usr/include/CL/metadata", "/toolchain/include/c++/v1/array" ]);
  test("explicit generated CUDA cache roots admit only non-source data", () => { auditNativeHeaders(probe("/cache/cuda/index") + probe("/cache/cuda/aa/image"), [], [ "/cache/cuda" ]); });
  rejectHeaders("cache names do not exempt header extensions", [ "/cache/cuda/tensor.hpp" ], [], [ "/cache/cuda" ]);
  rejectHeaders("precompiled headers are source inputs even without an include directory",
    [ "/sdk/opencl.pch", "/cache/jit/opencl.pch", "/tmp/comgr-12345678/opencl.PCH" ], [], [ "/cache/jit", "/tmp/comgr-12345678" ]);
  rejectHeaders("device libraries and intermediate code cannot be external compiler inputs",
    [ "/sdk/libdevice.10.bc", "/sdk/libkernel.hcf", "/sdk/module.ll", "/sdk/module.spv", "/sdk/kernel.ptx", "/sdk/kernel.cubin", "/sdk/kernel.hsaco" ]);
  test("explicit generated-code caches admit device intermediates, not source", () => {
    auditNativeHeaders(probe("/cache/jit/module.bc") + probe("/cache/jit/module.ptx"), [], [ "/cache/jit" ]);
    assert.throws(() => auditNativeHeaders(probe("/cache/jit/source.cpp"), [], [ "/cache/jit" ]), /disk header/);
  });
  rejectHeaders("generated-code cache boundaries cannot admit nearby SDK bitcode", [ "/cache/jit-other/library.bc" ], [], [ "/cache/jit" ]);
  rejectHeaders("plain source and uppercase header suffixes also fail closed",
    [ "/sdk/kernel.c", "/sdk/kernel.cc", "/sdk/kernel.cpp", "/sdk/kernel.cxx", "/sdk/kernel.cu", "/sdk/kernel.hip", "/sdk/Config.H", "/sdk/Header.HPP" ]);
  rejectHeaders("explicit include roots still override generated-code cache admission", [ "/cache/jit/module.bc" ], [ "/cache/jit" ], [ "/cache/jit" ]);
  rejectHeaders("similar cache prefixes are not exempt", [ "/cache/cuda/other/cuda/std/cstdint" ], [], [ "/cache/cud" ]);
  rejectHeaders("include-root admission overrides a cache exemption", [ "/cache/cuda/include/cstdint" ], [ "/cache/cuda/include" ], [ "/cache/cuda" ]);
  rejectHeaders("escaping or escaped trace paths fail closed", [ "/cache/cuda/../sdk", "/cache/cuda/./data", "/sdk/a\\x2eh" ], [], [ "/cache/cuda" ]);
  test("hwloc's exact kernel NUMA probes are metadata, not a general traversal exemption", () => {
    for (const entry of [ ".", ".." ]) { auditNativeHeaders(probe(`/proc/driver/nvidia/gpus/${entry}/numa_status`)); }
    assertThrowsEach(file => auditNativeHeaders(probe(file), [], [ "/cache" ]),
      [ "/proc/driver/nvidia/gpus/../../numa_status", "/proc/driver/nvidia/gpus/../input.bc",
        "/proc/driver/nvidia/gpus/../cuda.h", "/cache/driver/../numa_status", "/sdk/./numa_status" ], /disk header/);
    assert.throws(() => auditNativeHeaders(probe("/proc/driver/nvidia/gpus/./numa_status"), [ "/proc/driver/nvidia" ]), /disk header/);
  });
  testRows("broad and unnormalized exemptions are rejected", [ "/", "relative", "/cache/", "/cache/../sdk" ],
    (root) => assert.throws(() => auditNativeHeaders("", [], [ root ]), /exact absolute/));
});

test.describe("Native syscall file-open coverage", () => {
  for (const syscall of [ "open", "openat", "openat2", "creat" ]) {
    const rejectInput = line => assert.throws(() => auditNativeHeaders(line), /disk header/);
    const check = (name, file, reject) => test(syscall + ": " + name, () => reject(openLine(syscall, file)));
    check("application libraries cannot bypass the syscall audit", "/sdk/libLLVM.so.23", rejectRuntime);
    check("source cannot bypass the compiler-input audit", "/sdk/source.hpp", rejectInput);
    check("device libraries cannot bypass the compiler-input audit", "/sdk/libdevice.10.bc", rejectInput);
    check("escaped library names fail closed", "/sdk/libLLVM\\x2eso", rejectRuntime);
  }
});

/** Create only the selected synthetic vendor archives using deterministic fixture members. */
function buildArchives(root, platform, options, cohort) {
  const catalog = nvrtcArchiveCatalog(platform, undefined, cohort), data = {};
  const files = memberPlan(platform, cohort).filter(row => "source" in row);
  const contents = member => "fixture " + member + "\n";
  const base = path.join(root, "tar-roots"), suffix = platform === "linux" ? ".tar.xz" : ".zip";
  if (platform === "linux") { fs.mkdirSync(base); }
  for (const [ name, pin ] of Object.entries(catalog)) {
    const archiveName = pin?.fileName;
    if (!archiveName) { throw new Error("fixture archive pin is missing: " + name); }
    const rootName = archiveName.slice(0, -suffix.length);
    const members = files.filter(row => row.source.archive === name && !(name === "nvrtc" && row.output === options.missingMember));
    if (platform === "linux") {
      const rootPath = path.join(base, rootName);
      fs.mkdirSync(rootPath);
      for (const { source, output } of members) {
        const file = path.join(rootPath, source.member.slice(rootName.length + 1));
        if (options.headerSymlink && output === "include/nvrtc.h") {
          writeFile(path.join(rootPath, "include", "header-target.h"), "safe target\n");
          fs.symlinkSync("header-target.h", file);
        } else { writeFile(file, contents(source.member)); }
      }
      const archive = path.join(root, archiveName), result = spawnSync("tar", [ "-cJf", archive, "-C", base, rootName ], { encoding: "utf8", timeout: 30000 });
      assert.equal(result.status, 0, result.stderr); data[name] = fs.readFileSync(archive);
    } else {
      const entries = members.map(({ source }) => [ source.member, contents(source.member) ]);
      if (options.malformedPath && name === "nvrtc") { entries.push([ rootName + "/../escape", "not extracted" ]); }
      data[name] = storedZip(entries);
    }
  }
  assert.ok(Object.values(data).every(bytes => bytes.length < (1 << 20)), "synthetic archives stay below 1 MiB");
  return data;
}

async function assembledFixture(t, platform, options = {}, cohort = platform) {
  const root = tempDir(t, "mom-nvrtc-sdk-"), archives = buildArchives(root, platform, options, cohort), source = path.join(root, "verified-originals"), output = path.join(root, "assembled-sdk"),
    hashes = Object.fromEntries(Object.entries(archives).map(([ name, bytes ]) => [ name, { sha256: sha256(bytes) }]));
  const fetch = async (url, _options) => {
    const name = url.includes("/cuda_nvrtc/") ? "nvrtc" : "nvptxcompiler", body = archives[name];
    if (!body) { throw new Error("unknown synthetic NVRTC URL"); }
    return { status: 200, url, headers: { get: name => name === "content-length" ? String(body.length) : null }, body: Readable.toWeb(Readable.from([ body ])) };
  };
  await fetchNvrtcArchives(platform, source, { MOM_AOT_BUILD_ONLY: "1" }, true, { fetch, hashes, cohort });
  return { root, source, output, hashes };
}

describe("offline NVRTC SDK assembly and admission", { skip: process.platform !== "linux" }, () => {
  test("shared NVRTC oracle prepends the SDK path without mutating its inherited environment", () => {
    const inherited = { PATH: "/usr/bin", LD_LIBRARY_PATH: "/intel/lib:/opt/ubuntu24-libs:" }, inheritedBefore = { ...inherited };
    assert.deepEqual(oracleEnvironment("/sdk/lib64", inherited), {
      PATH: "/usr/bin", LD_LIBRARY_PATH: "/sdk/lib64:/intel/lib:/opt/ubuntu24-libs",
    });
    assert.deepEqual(inherited, inheritedBefore);

    const absent = { PATH: "/usr/bin" }, absentBefore = { ...absent };
    assert.deepEqual(oracleEnvironment("/sdk/lib64", absent), { PATH: "/usr/bin", LD_LIBRARY_PATH: "/sdk/lib64" });
    assert.deepEqual(absent, absentBefore);

    const processEnvBefore = { ...process.env }, defaultEnvironment = oracleEnvironment("/sdk/lib64");
    const inheritedPaths = (processEnvBefore["LD_LIBRARY_PATH"] || "").split(path.delimiter).filter(Boolean);
    assert.equal(defaultEnvironment["LD_LIBRARY_PATH"], [ "/sdk/lib64", ...inheritedPaths ].join(path.delimiter));
    assert.deepEqual({ ...process.env }, processEnvBefore);
  });

  test("a byte-limit failure waits for a TERM-ignoring extractor to be killed", async t => {
    const root = tempDir(t, "mom-nvrtc-sdk-"), pidFile = path.join(root, "child.pid"), destination = path.join(root, "partial.bin");
    const child = `require("node:fs").writeFileSync(${JSON.stringify(pidFile)},String(process.pid));` +
      "process.on('SIGTERM',()=>{});process.stdout.write('too many bytes');setInterval(()=>{},1000);";
    const started = Date.now();
    await assert.rejects(streamMember(process.execPath, [ "-e", child ], destination, 1, "fixture member"), /configured byte limit/);
    assert.ok(Date.now() - started >= 1800, "streamer waited for SIGKILL escalation and child close");
    assert.ok(fs.existsSync(pidFile));
  });

  for (const platform of [ "linux", "windows" ]) {
    test(platform + " assembles only required pinned members and admits the read-only layout", async t => {
      const f = await assembledFixture(t, platform), receipt = await prepareNvrtcSdk(platform, f.source, f.output, { hashes: f.hashes });
      assert.equal(receipt.vendorVersion, platform === "linux" ? "13.3.33" : "13.1.115");
      assert.equal(receipt.networked, false); assert.equal(receipt.vendorPrebuilt, true); assert.equal(receipt.sourceRebuilt, false);
      assert.equal(receipt.publicationQualified, false); assert.equal(receipt.redistributionQualified, false);
      assert.deepEqual(admitNvrtcSdk(platform, f.output, { hashes: f.hashes }), receipt);
      const inputs = nvrtcSdkInputs(platform, f.output, { hashes: f.hashes }), expectedInputs = [ path.join(f.output, "sdk.json"),
        ...memberPlan(platform).filter(row => "source" in row).map(row => path.join(f.output, ...row.output.split("/"))),
        path.join(receipt.source.directory, "fetch.json"), ...Object.values(receipt.source.receipt.archives).map(row => row.path), receipt.tool.path,
        ...Object.keys(receipt.recipe.files).map(relative => path.resolve(__dirname, "..", ...relative.split("/"))) ].sort();
      assert.deepEqual(inputs.receipt, receipt); assert.equal(inputs.receiptFile, path.join(f.output, "sdk.json"));
      assert.equal(inputs.receiptSha256, fileHash(inputs.receiptFile));
      assert.deepEqual(Object.keys(inputs.files).sort(), expectedInputs);
      for (const [ file, hash ] of Object.entries(inputs.files)) { assert.equal(fileHash(file), hash); }
      assert.ok(receipt.tool.sha256.match(/^[0-9a-f]{64}$/));
      assert.equal(fs.statSync(path.join(f.output, "sdk.json")).mode & 0o222, 0);
      assert.equal(fs.readFileSync(path.join(f.output, "include/nvrtc.h"), "utf8").startsWith("fixture "), true);
      assert.equal(fs.readFileSync(path.join(f.output, "include/nvPTXCompiler.h"), "utf8").startsWith("fixture "), true);
      assert.ok(fs.existsSync(path.join(f.output, "licenses/nvrtc/LICENSE")));
      assert.ok(fs.existsSync(path.join(f.output, "licenses/nvptxcompiler/LICENSE")));
      if (platform === "linux") {
        for (const name of [ "libnvrtc_static.a", "libnvrtc-builtins_static.a", "libnvptxcompiler_static.a",
          "libnvrtc.so.13.3.33", "libnvrtc-builtins.so.13.3.33" ]) { assert.ok(fs.existsSync(path.join(f.output, "lib64", name))); }
        assert.equal(fs.readlinkSync(path.join(f.output, "lib64/libnvrtc.so")), "libnvrtc.so.13");
        assert.equal(fs.readlinkSync(path.join(f.output, "lib64/libnvrtc.so.13")), "libnvrtc.so.13.3.33");
        assert.equal(fs.readlinkSync(path.join(f.output, "lib64/libnvrtc-builtins.so.13.3")), "libnvrtc-builtins.so.13.3.33");
      } else {
        for (const name of [ "nvrtc_static.lib", "nvrtc-builtins_static.lib", "nvptxcompiler_static.lib" ]) { assert.ok(fs.existsSync(path.join(f.output, "lib/x64", name))); }
      }
      assert.deepEqual(Object.keys(receipt.files).sort(), memberPlan(platform).map(row => row.output).sort());
      assert.ok(Object.values(receipt.files).every(row => "alias" in row.source ? row.source.alias === true :
        Boolean(row.source.member && row.source.archive)));
    });
  }

  test("explicit Linux 12.6 assembly admits NVRTC-only inputs and never substitutes the default cohort", async t => {
    const cohort = "linux-12.6", f = await assembledFixture(t, "linux", {}, cohort), receipt = await prepareNvrtcSdk("linux", f.source, f.output, { hashes: f.hashes, cohort });
    assert.equal(receipt.target, "nvrtc-sdk-linux-12.6"); assert.equal(receipt.platform, "linux"); assert.equal(receipt.cohort, cohort);
    assert.equal(receipt.vendorVersion, "12.6.85"); assert.deepEqual(Object.keys(receipt.source.receipt.archives), [ "nvrtc" ]);
    assert.deepEqual(admitNvrtcSdk("linux", f.output, { hashes: f.hashes, cohort }), receipt);
    const outputs = Object.keys(receipt.files).sort();
    assert.ok(outputs.includes("include/nvrtc.h") && outputs.includes("licenses/nvrtc/LICENSE"));
    assert.ok(outputs.includes("lib64/libnvrtc.so.12.6.85") && outputs.includes("lib64/libnvrtc-builtins.so.12.6.85"));
    assert.ok(!outputs.some(file => /nvptxcompiler|nvPTXCompiler|_static\.a/.test(file)));
    assert.equal(fs.readlinkSync(path.join(f.output, "lib64/libnvrtc.so")), "libnvrtc.so.12");
    assert.equal(fs.readlinkSync(path.join(f.output, "lib64/libnvrtc.so.12")), "libnvrtc.so.12.6.85");
    const closure = nvrtcSdkInputs("linux", f.output, { hashes: f.hashes, cohort });
    assert.deepEqual(closure.receipt, receipt); assert.ok(Object.keys(closure.files).some(file => file.endsWith("/lib64/libnvrtc.so.12.6.85")));
    assert.throws(() => nvrtcSdkInputs("linux", f.output, { hashes: f.hashes }));
    assert.throws(() => memberPlan("windows", cohort), /not available/);
    assert.throws(() => memberPlan("linux", ""), /not available/);
  });

  test("12.6 assembly rejects an archive missing its pinned shared runtime member", async t => {
    const f = await assembledFixture(t, "linux", { missingMember: "lib64/libnvrtc.so.12.6.85" }, "linux-12.6");
    await assert.rejects(prepareNvrtcSdk("linux", f.source, f.output, { hashes: f.hashes, cohort: "linux-12.6" }), /member is missing or duplicated/);
    assert.equal(fs.existsSync(f.output), false);
  });

  test("malformed unselected ZIP paths are never materialized; wrong member types are rejected", async t => {
    const unsafe = await assembledFixture(t, "windows", { malformedPath: true });
    await prepareNvrtcSdk("windows", unsafe.source, unsafe.output, { hashes: unsafe.hashes });
    assert.equal(fs.existsSync(path.join(unsafe.root, "escape")), false);
    assert.equal(fs.existsSync(path.join(unsafe.output, "sdk.json")), true);
    const wrongType = await assembledFixture(t, "linux", { headerSymlink: true });
    await assert.rejects(prepareNvrtcSdk("linux", wrongType.source, wrongType.output, { hashes: wrongType.hashes }), /not a regular file/);
    assert.equal(fs.existsSync(wrongType.output), false);
  });

  test("missing required original member is rejected by exact member identity", async t => {
    const f = await assembledFixture(t, "windows", { missingMember: "lib/x64/nvrtc_static.lib" });
    await assert.rejects(prepareNvrtcSdk("windows", f.source, f.output, { hashes: f.hashes }), /member is missing or duplicated/);
    assert.equal(fs.existsSync(f.output), false);
  });

  test("linux read-only admission rejects a stale producer recipe", async t => {
    const stale = await assembledFixture(t, "linux"), current = nvrtcSdkRecipe();
    const changedRecipe = () => ({ ...current, graph: { ...current.graph, drift: "0".repeat(64) }});
    await prepareNvrtcSdk("linux", stale.source, stale.output, { hashes: stale.hashes, recipe: changedRecipe });
    assert.throws(() => nvrtcSdkInputs("linux", stale.output, { hashes: stale.hashes }), /stale producer recipe/);
  });

  function rejectsAdmission(platform, change, pattern, mutate) {
    test(platform + " read-only admission rejects " + change, async t => {
      const f = await assembledFixture(t, platform);
      await prepareNvrtcSdk(platform, f.source, f.output, { hashes: f.hashes });
      mutate(f);
      assert.throws(() => nvrtcSdkInputs(platform, f.output, { hashes: f.hashes }), pattern);
    });
  }

  rejectsAdmission("windows", "a changed source receipt", /valid build-only|stale|changed/, ({ source }) => {
    editJson(path.join(source, "fetch.json"), receipt => { receipt.target = "nvrtc-linux"; });
  });
  rejectsAdmission("linux", "a changed original archive", /digest differs from its pin/, ({ source }) => {
    const original = readJson(path.join(source, "fetch.json")).archives.nvrtc.path;
    fs.chmodSync(original, 0o644);
    fs.writeFileSync(original, "X", { flag: "r+" });
    fs.chmodSync(original, 0o444);
  });
  rejectsAdmission("windows", "a changed SDK receipt", /valid offline vendor-prebuilt/, ({ output }) => {
    editJson(path.join(output, "sdk.json"), sdk => { sdk.compiled = true; });
  });
  rejectsAdmission("linux", "a changed header", /hash differs from receipt/, ({ output }) => {
    rewriteReadOnly(path.join(output, "include/nvrtc.h"), "tampered");
  });
  rejectsAdmission("windows", "an unexpected output", /unexpected output/, ({ output }) => {
    fs.chmodSync(output, 0o755);
    fs.writeFileSync(path.join(output, "unexpected"), "x");
    fs.chmodSync(output, 0o555);
  });

  for (const [ platform, limits ] of [[ "linux", { maxMemberBytes: 1 }], [ "windows", { maxTotalBytes: 1 }]]) {
    test(platform + " extraction limit prevents SDK publication", async t => {
      const f = await assembledFixture(t, platform);
      await assert.rejects(prepareNvrtcSdk(platform, f.source, f.output, { hashes: f.hashes, ...limits }), /extraction limit/);
      assert.equal(fs.existsSync(path.join(f.output, "sdk.json")), false);
    });
  }

  test("existing and invalid outputs never overwrite data", async t => {
    const f = await assembledFixture(t, "windows"); fs.mkdirSync(f.output); fs.writeFileSync(path.join(f.output, "keep"), "preserve");
    await assert.rejects(prepareNvrtcSdk("windows", f.source, f.output, { hashes: f.hashes }), /must be new/);
    assert.equal(fs.readFileSync(path.join(f.output, "keep"), "utf8"), "preserve");
    await assert.rejects(prepareNvrtcSdk("windows", f.source, f.output + "\n", { hashes: f.hashes }), /new absolute directory/);
  });
});

test.describe("Native Promise host rejection policy", () => {
  const check = fixtureTests({}, () => {
    const events = new EventEmitter();
    return { tracker: rejectionTracker(events), events, promise: {}, error: new Error("fixture") };
  });
  check("an empty checkpoint is inert", ({ tracker }) => assert.equal(tracker.drain(), false));
  check("a rejected Error fails with the original identity", ({ tracker, error }) => {
    tracker.track({}, error, false); assert.throws(() => tracker.drain(), (actual) => actual === error);
  });
  check("a primitive rejection has the default Node failure code", ({ tracker }) => {
    tracker.track({}, "fixture", false);
    assert.throws(() => tracker.drain(), { code: "ERR_UNHANDLED_REJECTION", message: "Unhandled promise rejection: fixture" });
  });
  check("a catch attached before the checkpoint suppresses notification", ({ tracker, promise }) => {
    tracker.track(promise, "fixture", false); tracker.track(promise, undefined, true); assert.equal(tracker.drain(), false);
  });
  check("an unhandledRejection listener receives exact reason and Promise identities", ({ events, tracker, promise }) => {
    const reason = {};
    let count = 0; events.on("unhandledRejection", (error, rejected) => {
      assert.equal(error, reason); assert.equal(rejected, promise); count++;
    });
    tracker.track(promise, reason, false); assert.equal(tracker.drain(), true); assert.equal(tracker.drain(), false); assert.equal(count, 1);
  });
  check("late handling reports the original Promise exactly once", ({ events, tracker, promise }) => {
    events.on("unhandledRejection", () => undefined);
    const late = []; events.on("rejectionHandled", (value) => late.push(value));
    tracker.track(promise, "fixture", false); tracker.drain();
    tracker.track(promise, undefined, true); tracker.track(promise, undefined, true);
    assert.equal(tracker.drain(), true); assert.deepEqual(late, [ promise ]); assert.equal(tracker.drain(), false);
  });
  check("a listener can handle another pending rejection before it is reported", ({ events, tracker }) => {
    const first = {}, second = {};
    let count = 0; events.on("unhandledRejection", () => { count++; tracker.track(second, undefined, true); });
    tracker.track(first, 1, false); tracker.track(second, 2, false); tracker.drain(); assert.equal(count, 1);
  });
  check("reentrant rejections wait for the next microtask checkpoint", ({ events, tracker }) => {
    const next = {};
    let count = 0; events.on("unhandledRejection", () => { if (++count === 1) { tracker.track(next, 2, false); } });
    tracker.track({}, 1, false); tracker.drain(); assert.equal(count, 1); tracker.drain(); assert.equal(count, 2);
  });
  check("reentrant late handlers are delivered in the next batch", ({ events, tracker, promise }) => {
    let count = 0; events.on("unhandledRejection", () => tracker.track(promise, undefined, true));
    events.on("rejectionHandled", () => count++);
    tracker.track(promise, 1, false); tracker.drain(); assert.equal(count, 0); tracker.drain(); assert.equal(count, 1);
  });
  check("a thrown rejection listener escapes instead of silently resolving", ({ events, tracker }) => {
    const error = new Error("listener");
    events.on("unhandledRejection", () => { throw error; }); tracker.track({}, 1, false);
    assert.throws(() => tracker.drain(), (actual) => actual === error);
  });
  check("uncaughtException recovery receives the correct origin", ({ events, tracker, error }) => {
    let received; events.on("uncaughtException", (value, origin) => { received = value; assert.equal(origin, "unhandledRejection"); });
    tracker.track({}, error, false); tracker.drain(); assert.equal(received, error);
  });
  check("the uncaughtException monitor observes but does not suppress failure", ({ events, tracker, error }) => {
    let observed; events.on("uncaughtExceptionMonitor", (value) => { observed = value; }); tracker.track({}, error, false);
    assert.throws(() => tracker.drain(), (actual) => actual === error); assert.equal(observed, error);
  });
});

const sourceFile = path.join(__dirname, "..", "xmrig", "hw", "msr", "Msr_linux.cpp");
const source = fs.readFileSync(sourceFile, "utf8");

// Members of the vendored MsrPrivate class, anchored at its four-space member indentation.
const sourceMember = declaration => extractCppBlock(source, "    " + declaration);

test.describe("Native Linux MSR helper boundary", { skip: process.platform !== "linux" }, () => {
  test("uses prepared MSR access without shelling out; Engineering keeps its mocked fallback", async t => {
    const root = tempDir(t, "mom-native-msr-");

    const allowWrites = sourceMember("inline bool msr_allow_writes()").replace(
      '"/sys/module/msr/parameters/allow_writes"', '"/proc/self/fd/3"');
    assert.notEqual(allowWrites, sourceMember("inline bool msr_allow_writes()"), "fixture must redirect only the sysfs path");
    const fixture = path.join(root, "msr-policy.cpp");
    const body = [
      "#include <cstdlib>", "#include <cstring>", "#include <fcntl.h>", "#include <fstream>",
      "#include <string>", "#include <sys/mman.h>", "#include <unistd.h>",
      "static int fakeSystemCalls = 0;",
      "static bool fakeDeviceAvailable = false;",
      "[[maybe_unused]] static int fakeSystem(const char *command) {",
      "  ++fakeSystemCalls;",
      '  return std::strcmp(command, "/sbin/modprobe msr allow_writes=on > /dev/null 2>&1") == 0 ? 0 : 9;',
      "}",
      "static int msr_open(int32_t cpu, int flags) {",
      "  if (!fakeDeviceAvailable || cpu != -1 || flags != O_RDWR) return -1;",
      "  return open(\"/dev/null\", O_RDWR);",
      "}",
      "static bool installParameter(const char *value) {",
      "  const int fd = memfd_create(\"msr-allow-writes\", MFD_CLOEXEC | MFD_ALLOW_SEALING);",
      "  if (fd < 0) return false;",
      "  const size_t length = std::strlen(value);",
      "  if (write(fd, value, length) != static_cast<ssize_t>(length)) return false;",
      "  if (fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) < 0) return false;",
      "  if (fd != 3) { if (dup2(fd, 3) < 0) return false; close(fd); }",
      "  return true;",
      "}",
      "#define system fakeSystem",
      "class MsrPrivate {",
      "public:",
      sourceMember("inline MsrPrivate()"),
      "  bool isAvailable() const { return m_available; }",
      allowWrites,
      sourceMember("inline bool msr_device_available()"),
      sourceMember("inline bool msr_modprobe()"),
      "private:",
      "  const bool m_available;",
      "};",
      "int main(int argc, char **argv) {",
      "  if (argc != 5) return 2;",
      "  close(3);",
      '  if (std::strcmp(argv[1], "--unreadable") != 0 && !installParameter(argv[1])) return 4;',
      '  fakeDeviceAvailable = std::strcmp(argv[4], "1") == 0;',
      "  MsrPrivate msr;",
      '  const bool expected = std::strcmp(argv[2], "1") == 0;',
      "  const int expectedSystemCalls = std::atoi(argv[3]);",
      "  return msr.isAvailable() == expected && fakeSystemCalls == expectedSystemCalls ? 0 : 3;",
      "}",
    ].join("\n") + "\n";
    fs.writeFileSync(fixture, body);

    const compile = { flags: [ "-std=c++20", "-D_GNU_SOURCE", ...cppWarnings ], timeout: 15000, maxBuffer: 1 << 20 };
    const native = buildCpp(path.join(root, "native-msr-policy"), [ "-DMOM_NATIVE_RUNTIME", fixture ], compile);
    const engineering = buildCpp(path.join(root, "engineering-msr-policy"), [ fixture ], compile);

    const scenarios = [
      [ "accepts canonical on", native, "on\n", false, true, 0 ],
      [ "accepts canonical default", native, "default\n", false, true, 0 ],
      [ "rejects off even when the device opens", native, "off\n", true, false, 0 ],
      [ "rejects unknown state even when the device opens", native, "unexpected\n", true, false, 0 ],
      [ "rejects an empty state even when the device opens", native, "\n", true, false, 0 ],
      [ "rejects a trailing token even when the device opens", native, "on garbage\n", true, false, 0 ],
      [ "probes the device only if the parameter cannot be opened", native, "--unreadable", true, true, 0 ],
      [ "fails closed if the unreadable parameter has no device", native, "--unreadable", false, false, 0 ],
      [ "retains the mocked Engineering fallback", engineering, "--unreadable", false, true, 1 ],
    ];
    for (const [ name, binary, state, device, available, systemCalls ] of scenarios) {
      await t.test(name, () => {
        expectRun(binary, [ state, available ? "1" : "0", String(systemCalls), device ? "1" : "0" ],
          { timeout: 5000, maxBuffer: 1 << 20 });
      });
    }
  });
});
