"use strict";

const { test, assert, fs, path, repo, assertMatches, assertRows, assertThrowsEach, buildCpp, cppWarnings, cxx,
  deviceHelper, directoryTest, expectRun, extractCppBlock, isolateHooks, native, processFixture, read, runFixture,
  runSelector, selector, suiteFixture, tempDir, testRows, writeFile } = require("./common/host-test");
const vm = require("node:vm");
const nodeCrypto = require("node:crypto");
const nodeZlib = require("node:zlib");
const nativeFs = require("../runtime/fs");
const crypto = require("../runtime/crypto");
const zlib = require("../runtime/zlib");

const { controllerEntry, nativeApplicationGpu, nativeGpuLinkArgs, nativeApplicationLinkPlan,
  nativeApplicationInputs, nativeApplicationLinkCacheInputs,
  nativeApplicationBuildInputs } = require("../scripts/build-native-application");
const { fileHash, nativeSourceInputs } = require("../scripts/build-source-inputs");
const { admittedJitCacheTag } = require("../scripts/native-hcf");
const { AsyncWorker } = require("../runtime/core");
const policy = require("../compiler-policy");
const helper = require("../helper");

test.describe("Native default-application compilation boundary", () => {
  const script = path.join(repo, "scripts/build-native-application.js");
  const source = [ 'extern "C" const mom::runtime::GpuTable* mom_native_gpu_dpcpp();',
    'extern "C" const mom::runtime::GpuTable* mom_native_gpu_acpp_cuda();' ].join("\n");
  const inputs = { defaultCompiler: "dpcpp", flags: [], links: []};

  test("controller entry stays bound to mom.js, freezes package-lock without spoiling CPU/GPU receipts, and resists env/path injection", () => {
    assert.equal(controllerEntry(repo), `require(${JSON.stringify(path.join(repo, "mom.js"))});\n`);
    assert.doesNotMatch(controllerEntry(repo), /MOM_AOT_|tests\/reference|process\.env/);
    const state = nativeApplicationBuildInputs(repo);
    for (const name of [ "package.json", "package-lock.json" ]) { assert.equal(state.graph[name], fileHash(path.join(repo, name))); }
    assertRows([ "cpu", "gpu" ], (scope) => assert.equal(Object.hasOwn(nativeSourceInputs(repo, scope).graph, "package-lock.json"), false));

    for (const [ root, extra ] of [
      [ repo, { process: { env: { MOM_AOT_CHILD_TASK: "yes", MOM_AOT_FILE_FAULT: "yes", MOM_AOT_RUN_CONTROLLER: "0" }}}],
      [ path.join(repo, 'é-💎-"\n'), {}],
    ]) {
      const seen = [];
      vm.runInNewContext(controllerEntry(root), { require: (file) => seen.push(file), ...extra });
      assert.deepEqual(seen, [ path.join(root, "mom.js") ]);
    }
  });

  test("nativeApplicationGpu derives declared factories, link flags, alternate defaults, and rejects malformed or wrapped inputs", () => {
    assert.deepEqual(nativeApplicationGpu(source, inputs), {
      factories: [ "mom_native_gpu_dpcpp", "mom_native_gpu_acpp_cuda" ],
      definitions: [ '-DMOM_NATIVE_GPU_DEFAULT="dpcpp"', "-DMOM_NATIVE_GPU_DPCPP", "-DMOM_NATIVE_GPU_ACPP_CUDA" ],
      linkFlags: [ "-Wl,--wrap=dlopen", "-Wl,--wrap=dlerror", "-Wl,--wrap=dlsym,--wrap=dlvsym",
        "-Wl,--export-dynamic-symbol=hsa_*", "-Wl,--undefined=mom_native_gpu_dpcpp", "-Wl,--undefined=mom_native_gpu_acpp_cuda" ],
    });
    const actual = fs.readFileSync(path.join(repo, "runtime/gpu-dispatch.cpp"), "utf8");
    const { factories, definitions } = nativeApplicationGpu(actual, { ...inputs, defaultCompiler: "oneapi" });
    assert.equal(factories.length, (actual.match(/^extern "C" const mom::runtime::GpuTable/gm) || []).length);
    assert.equal(new Set(factories).size, factories.length);
    assert.equal(definitions.length, factories.length + 1);

    const alt = nativeApplicationGpu(source, { ...inputs, defaultCompiler: "acpp-cuda" });
    assert.ok(alt.factories.length === 2 && alt.definitions[0] === '-DMOM_NATIVE_GPU_DEFAULT="acpp-cuda"');
    for (const links of [[], [ "-Wl,--wrap=dlopen" ]]) {
      const selected = nativeApplicationGpu(source, { ...inputs, links });
      assert.equal(selected.linkFlags.filter((flag) => flag === "-Wl,--wrap=dlopen").length, 1);
      assertRows(selected.factories, (factory) => assert.ok(selected.linkFlags.includes("-Wl,--undefined=" + factory)));
    }
    assertThrowsEach((defaultCompiler) => nativeApplicationGpu(source, { ...inputs, defaultCompiler }),
      [ undefined, null, "", "oneapi", "dpcpp\n", 'dpcpp"', "$(false)" ], /explicit linked default/);
    assertThrowsEach((text) => nativeApplicationGpu(text, inputs),
      [ source + "\n" + source, "", source.replace("GpuTable*", "GpuTable *") ], /factory declarations/);
    for (const key of [ "flags", "links" ]) {
      assert.throws(() => nativeApplicationGpu(source, { ...inputs, [key]: [ "-Wl,--wrap=main" ]}), /no main wrapper/);
    }
    assert.equal(nativeApplicationGpu(source, { ...inputs, flags: [ "-Wl,--wrap=dlopen" ]}).factories.length, 2);
    const excessive = Array.from({ length: 65 }, (_, i) => `extern "C" const mom::runtime::GpuTable* mom_native_gpu_x${i}();`).join("\n");
    assert.throws(() => nativeApplicationGpu(excessive, { ...inputs, defaultCompiler: "x0" }), /factory declarations/);
  });

  test("CLI admission requires full SDK inputs on Linux, rejects unknown flags, and stays side-effect-free on import", () => {
    const checkCli = (flag, stderr, env = {}) => expectRun(process.execPath, [ script, "/missing/source", "/missing/build", flag ],
      { status: 1, stderr, stdout: "", timeout: 5000, env: { ...process.env, PATH: "/unavailable", ...env }});
    if (process.platform === "linux") {
      for (const missing of [ "MOM_AOT_CPU_CORE", "MOM_AOT_GPU_INPUTS", "MOM_AOT_IO_SDK", "MOM_AOT_BUILD_ONLY" ]) {
        const result = checkCli("--app", /Application build requires the full CPU\/GPU\/I\/O SDK inputs/, {
          MOM_AOT_CPU_CORE: "/missing/core", MOM_AOT_GPU_INPUTS: "/missing/gpu",
          MOM_AOT_IO_SDK: "/missing/io", MOM_AOT_BUILD_ONLY: "1", [missing]: undefined,
        });
        assert.doesNotMatch(result.stderr, /spawn|ENOENT/);
      }
    }
    checkCli("--unknown", /Usage/);
    expectRun(process.execPath, [ "-e", `require(${JSON.stringify(script)})` ], {
      timeout: 5000, stdout: "", stderr: "",
      env: { ...process.env, PATH: "/unavailable", MOM_AOT_CPU_CORE: "/missing", MOM_AOT_GPU_INPUTS: "/missing" },
    });
  });

  test("Linux controller objects, PIE links, link-map plan, SYCL probe, and nativeGpuLinkArgs preserve PIC/PIE and group order", () => {
    const text = fs.readFileSync(script, "utf8");
    const commands = [ ...text.matchAll(/run\((?:cxx|process\.env\["CC"\] \|\| "cc"), \[([\s\S]*?)\],\s*path\.join\(output/g) ]
      .map((match) => match[1] || "").filter((args) => args.includes('"-c"'));
    assert.equal(commands.length, 4);
    assert.ok(commands.some((args) => args.includes('path.join(repo, "sycl/cuda-images.cpp")')));
    for (const args of commands) { assert.match(args, /"-fPIC"/, args.slice(0, 120)); }
    assert.ok(/const linkArgs = \[\s*"-pie",/.test(text) && !/"-no-pie"|"-fno-pic"/.test(text));

    const output = path.join(repo, "out with,comma"), map = path.join(output, "controller-native.map");
    assert.deepEqual(nativeApplicationLinkPlan(output, [ "-pie", "input.a" ]), { args: [ "-Xlinker", "-Map=" + map, "-pie", "input.a" ], map });
    assertMatches(text, [
      /const linkPlan = nativeApplicationLinkPlan\(output, linkArgs\)/, /linkMap: linkPlan\.map/,
      /linkMap = \{\s*path: linkPlan\.map, bytes: stat\.size, sha256: fileHash\(linkPlan\.map\)\s*\}/,
    ]);

    const probeCmd = fs.readFileSync(path.join(repo, "scripts/native-sycl-inputs.js"), "utf8")
      .match(/run\(cxx, \[([\s\S]*?)\], path\.join\(output, "build\.log"\)\)/)?.[1] || "";
    assert.ok(probeCmd.includes('"-fPIC"') && probeCmd.includes('"-pie"') && !/"-no-pie"|"-fno-pic"/.test(probeCmd));

    assertRows([
      [{ flags: [], libraries: [ "runtime.a" ], links: [ "dependency.a" ], objects: [{ object: "image1.o" }, { object: "image2.o" }]},
        [ "-Wl,--start-group", "runtime.a", "dependency.a", "image1.o", "image2.o", "-Wl,--end-group" ]],
      [{ flags: [ "-O2", "--ld-path=/sdk/ld.lld", "-DMACRO", "-Wl,--gc-sections" ], libraries: [],
        links: [ "-Wl,--whole-archive", "runtime.a", "-Wl,--no-whole-archive" ], objects: [{ object: "image.o" }]},
      [ "--ld-path=/sdk/ld.lld", "-Wl,--gc-sections", "-Wl,--start-group", "-Wl,--whole-archive", "runtime.a",
        "-Wl,--no-whole-archive", "image.o", "-Wl,--end-group" ]],
      [{ flags: [], libraries: [ "runtime.a" ], links: [], sdkObjects: [{ object: "adapter.o" }], objects: [{ object: "image.o" }]},
        [ "-Wl,--start-group", "runtime.a", "adapter.o", "image.o", "-Wl,--end-group" ]],
    ], ([ plan, expected ]) => assert.deepEqual(nativeGpuLinkArgs(plan), expected));
  });

  test("application link admission and cache planning treat -L operands as relocatable directories and reject malformed search paths", (t) => {
    const root = tempDir(t, "mom-native-app-links-"), app = path.join(root, "app");
    const cpu = writeFile(path.join(app, "core.a"), "core"), gpu = writeFile(path.join(app, "gpu.o"), "gpu");
    const sourceReceipt = (kind, object, fields) => JSON.stringify({ ...fields, objectSha256: fileHash(object), sourceState: nativeSourceInputs(repo, kind) });
    writeFile(path.join(app, "inputs.json"), sourceReceipt("cpu", cpu, { gpu: true, portable: true }));
    const receipt = writeFile(path.join(app, "gpu.json"), sourceReceipt("gpu", gpu, { factory: "mom_native_gpu_dpcpp", object: gpu }));
    const [ archiveA, archiveB ] = [ "relocated-a", "relocated-b" ].map((dir) => writeFile(path.join(root, dir, "sdk/lib/libLLVMCore.a"), "same archive"));
    const tag = (archive) => nativeApplicationInputs(repo, cpu, {
      objects: [{ object: gpu }], receipts: [ receipt ], sdkObjects: [], libraries: [],
      links: [ "-Wl,--start-group", "-L", path.dirname(archive), archive, "-Wl,--end-group" ],
    }, [ "mom_native_gpu_dpcpp" ]).jitCacheTag;
    assert.equal(tag(archiveA), tag(archiveB));
    fs.writeFileSync(archiveB, "changed archive");
    assert.notEqual(tag(archiveA), tag(archiveB));

    const lib = path.join(root, "lib"), archive = writeFile(path.join(lib, "libcore.a"), "archive"), file = writeFile(path.join(root, "not-a-directory"), "file");
    const plan = nativeApplicationLinkCacheInputs([ "-Wl,--start-group", "-L", lib, archive, "-Wl,--end-group" ]);
    const joined = nativeApplicationLinkCacheInputs([ "-Wl,--start-group", "-L" + lib, archive, "-Wl,--end-group" ]);
    assert.deepEqual(plan, { files: [ archive ], linkPlan: [ "-Wl,--start-group", "-L", "@link-search/0", "@link/0", "-Wl,--end-group" ]});
    assert.deepEqual(joined, plan);
    assert.equal(admittedJitCacheTag(repo, "linux-x64", { link: joined.files }, joined.linkPlan),
      admittedJitCacheTag(repo, "linux-x64", { link: plan.files }, plan.linkPlan));
    assertThrowsEach(nativeApplicationLinkCacheInputs,
      [[ "-L" ], [ "-L", "relative" ], [ "-L", "-pthread" ], [ "-L", file ], [ "-L" + path.join(root, "missing") ], [ "-Lrelative" ]],
      /Native application link search/);
    const dirAsFile = nativeApplicationLinkCacheInputs([ lib ]);
    assert.deepEqual(dirAsFile.files, [ lib ]);
    assert.throws(() => admittedJitCacheTag(repo, "linux-x64", { link: dirAsFile.files }, dirAsFile.linkPlan), /not a regular file/);
  });
});

test.describe("Native compute bridge adapter", { concurrency: false }, () => {
  isolateHooks([ "__momWorkerCreate" ]);
  const noop = () => undefined;
  const worker = () => new AsyncWorker(noop, noop, noop);

  test("AsyncWorker validates callback count/types and passes direct callbacks without creating state on error", () => {
    assert.throws(() => Reflect.construct(AsyncWorker, [ noop, noop ]), /requires progress, complete, and error/);
    let created = false;
    globalThis.__momWorkerCreate = () => { created = true; throw new Error("unexpected"); };
    assert.throws(() => Reflect.construct(AsyncWorker, [ noop, 1, noop ]), /callbacks must be functions/);
    assert.equal(created, false);
    let callbacks = [];
    globalThis.__momWorkerCreate = (...args) => { callbacks = args; return { post: noop }; };
    worker();
    assert.deepEqual(callbacks, [ noop, noop, noop ]);
  });

  test("sendToCpp validates names and payloads, coerces own/inherited/Unicode/NUL fields, and propagates stopped errors", () => {
    const messages = [];
    globalThis.__momWorkerCreate = () => ({ post: (name, values) => { messages.push([ name, values ]); } });
    const instance = worker();
    assert.throws(() => Reflect.apply(instance.sendToCpp, instance, []), /requires a message name/);
    assert.throws(() => Reflect.apply(instance.sendToCpp, instance, [ 1 ]), /message name must be a string/);
    for (const value of [ 1, "bad", true, noop ]) {
      assert.throws(() => Reflect.apply(instance.sendToCpp, instance, [ "job", value ]), /values must be an object/);
    }
    assert.throws(() => worker().sendToCpp("job", { valid: 1, bad: Symbol("bad") }), TypeError);
    assert.throws(() => worker().sendToCpp("job", { get bad() { throw new Error("getter"); } }), /getter/);
    assert.deepEqual(messages, []);

    instance.sendToCpp("pause"); instance.sendToCpp("pause", undefined); instance.sendToCpp("pause", null);
    assert.deepEqual(messages, [[ "pause", []], [ "pause", []], [ "pause", []]]);

    messages.length = 0;
    worker().sendToCpp("job", { height: 42, enabled: false, absent: undefined, empty: null, big: 1n << 80n });
    worker().sendToCpp("job", Object.assign(Object.create({ parent: "inherited" }), { own: "value" }));
    worker().sendToCpp("job", { value: "é-💎\0tail" });
    assert.deepEqual(messages[0]?.[1], [[ "height", "42" ], [ "enabled", "false" ], [ "absent", "undefined" ],
      [ "empty", "null" ], [ "big", (1n << 80n).toString() ]]);
    assert.deepEqual(messages[1]?.[1], [[ "own", "value" ], [ "parent", "inherited" ]]);
    assert.equal(messages[2]?.[1][0]?.[1], "é-💎\0tail");

    let starts = 0;
    globalThis.__momWorkerCreate = () => { starts++; return { post() { throw new Error("AsyncWorker is stopped"); } }; };
    assert.throws(() => worker().sendToCpp("job"), /is stopped/);
    assert.equal(starts, 1);
  });
});

test.describe("Native Core nonce batching and RandomX dataset slice regressions", { skip: process.platform !== "linux" }, () => {
  const compile = { flags: [ "-std=c++20", "-O2", ...cppWarnings ]};

  directoryTest("init_rx_dataset_thread guards small counts below 5 against AVX2 underflow", "mom-rx-slice-", (directory) => {
    runFixture(directory, "rx-slice", [
      "#include <cassert>\n#include <utility>\n#include <vector>",
      "struct randomx_dataset {}; struct randomx_cache {};",
      "namespace xmrig { struct ICpuInfo { bool hasAVX2() const { return true; } };",
      "struct Cpu { static const ICpuInfo* info() { static ICpuInfo c; return &c; } }; }",
      "static std::vector<std::pair<unsigned long, unsigned long>> calls;",
      "static void randomx_init_dataset(randomx_dataset*, randomx_cache*, unsigned long s, unsigned long c) { assert(c > 0); calls.emplace_back(s, c); }",
      extractCppBlock(read("native/job/setup.inc"), "static void init_rx_dataset_thread("),
      "int main() {",
      "  randomx_dataset d; randomx_cache c; init_rx_dataset_thread(&d, &c, 0, 0); assert(calls.empty());",
      "  for (unsigned long count = 1; count < 5; ++count) {",
      "    calls.clear(); init_rx_dataset_thread(&d, &c, 0, count);",
      "    assert(calls.size() == 1 && calls[0].first == 0 && calls[0].second == count);",
      "  }",
      "  calls.clear(); init_rx_dataset_thread(&d, &c, 10, 7);",
      "  assert(calls.size() == 2 && calls[0].first == 10 && calls[0].second == 5 && calls[1].first == 12 && calls[1].second == 5);",
      "}\n",
    ], { compile });
  });

  directoryTest("prepare_lane_batch uses 64-bit stride arithmetic for large step widths", "mom-lane-batch-", (directory) => {
    const coreHeader = read("native/core.h");
    runFixture(directory, "lane-batch", [
      "#include <cassert>\n#include <cstdint>\n#include <cstring>",
      `#include ${JSON.stringify(path.join(__dirname, "../native/job-boundary.h"))}`,
      "struct Worker {",
      "  uint8_t input[4 * 80]{}; unsigned m_batch = 4, m_input_len = 80, m_nonce_offset = 72, m_nonce_step = 0x40000001u;",
      "  uint64_t m_target = 1; bool m_nonce_exhausted = false;",
      extractCppBlock(coreHeader, "  struct JobShape {") + " m_shape;",
      "  uint8_t* nonce_address(unsigned batch = 0) { return input + batch * m_input_len + m_nonce_offset; }",
      extractCppBlock(coreHeader, "  inline UInt next_nonce_after_batch("),
      extractCppBlock(coreHeader, "  template <typename UInt> UInt prepare_lane_batch("),
      "};",
      "int main() {",
      "  Worker w; const uint64_t next = w.prepare_lane_batch<uint64_t>(0x10ULL);",
      "  assert(!w.m_nonce_exhausted && mom::job_boundary::load_nonce<uint64_t>(w.nonce_address(3), true) == 0xc0000013ULL && next == 0x100000014ULL);",
      "}\n",
    ], { compile });
  });
});

test.describe("Windows source worker discovery", { concurrency: false }, () => {
  const packaged = path.join(repo, "libs"), legacy = path.join(repo, "build/win/Release"), source = path.join(repo, "build/win/compilers");
  const addon = (root, compiler) => path.join(root, compiler, "mom.node");
  const environment = (gpu, extra = {}) => ({ MOM_GPU_BACKEND: gpu, MOM_NVIDIA_COMPUTE_CAPABILITY: "86", ...extra });
  function mockAvailable(t) {
    let paths = null;
    t.mock.method(fs, "existsSync", (file) => {
      if (!paths) { throw new Error("Unexpected fallback lookup"); }
      return paths.has(String(file));
    });
    return (files) => { paths = files ? new Set(files) : null; };
  }

  test("prepare_native_core_path resolves oneAPI source, packaged precedence, explicit addons, and legacy Windows/Linux fallbacks", (t) => {
    const available = mockAvailable(t);
    available([ addon(source, "oneapi"), path.join(legacy, "mom.node") ]);
    const plainEnv = { Path: "original" };
    assert.equal(helper.prepare_native_core_path(plainEnv, "win32"), addon(source, "oneapi"));
    assert.equal(plainEnv.Path, [ path.join(source, "oneapi"), "original" ].join(path.delimiter));
    assert.ok(!Object.hasOwn(plainEnv, "MOM_GPU_BACKEND") && !Object.hasOwn(plainEnv, "MOM_NATIVE_PATH"));

    const packagedAddon = path.join(path.dirname(process.execPath), "libs/mom.node");
    available([ packagedAddon, addon(source, "oneapi") ]);
    const pkgEnv = { Path: "original" };
    assert.equal(helper.prepare_native_core_path(pkgEnv, "win32"), packagedAddon);
    assert.equal(pkgEnv.Path, [ path.dirname(packagedAddon), "original" ].join(path.delimiter));

    available(null);
    for (const compiler of [ "dpcpp", "acpp-hip" ]) {
      const explicit = addon(source, compiler), env = { MOM_NATIVE_PATH: explicit, Path: "original", PATH: "duplicate" };
      assert.equal(helper.prepare_native_core_path(env, "win32"), explicit);
      assert.equal(env.Path, [ path.dirname(explicit), "original" ].join(path.delimiter));
      assert.ok(!Object.hasOwn(env, "PATH") && !env.Path.includes(path.join(source, "oneapi")));
    }

    const linuxAddon = path.join(repo, "build/lin/Release/mom.node"), windowsAddon = path.join(legacy, "mom.node");
    available([ windowsAddon, linuxAddon, addon(source, "oneapi") ]);
    const linuxEnv = { PATH: "original" };
    assert.equal(helper.prepare_native_core_path(linuxEnv, "linux"), linuxAddon);
    assert.equal(linuxEnv.PATH, "original");
    available([ windowsAddon ]);
    const windowsEnv = { Path: "original" };
    assert.equal(helper.prepare_native_core_path(windowsEnv, "win32"), windowsAddon);
    assert.equal(windowsEnv.Path, [ legacy, "original" ].join(path.delimiter));
  });

  test("packaged native addon contracts and oneAPI source export preserve standalone runtime closure", () => {
    const contracts = fs.readFileSync(path.join(repo, "tests/native-addon.js"), "utf8");
    const start = contracts.indexOf("  const root ="), end = contracts.indexOf("  const core =", start);
    assert.ok(start > 0 && end > start);
    const selected = addon(packaged, "acpp-hip");
    assert.equal(vm.runInNewContext(contracts.slice(start, end) + "\naddonPath;", {
      __dirname, path, fs: { existsSync: () => false },
      process: { platform: "win32", env: { MOM_NATIVE_PATH: selected }},
      require: () => { throw new Error("Package imported an omitted source helper"); },
    }), selected);

    const builder = fs.readFileSync(path.join(repo, "scripts/build-windows-multicompiler.ps1"), "utf8");
    const bStart = builder.indexOf("      Save-Compiler oneapi\n"), bEnd = builder.indexOf("\n    # Targeted Intel builds", bStart);
    assert.ok(bStart > 0 && bEnd > bStart);
    const exportSource = builder.slice(bStart, bEnd);
    assertMatches(exportSource, [
      /Copy-MominerOptionalRuntimeFiles -PackageDir \$oneApiDest -SourceRoots @\(Get-MominerOneApiBinDirs\)/,
      /Copy-MominerDllClosure -PackageDir \$oneApiDest -EntryPaths \$oneApiEntries/,
      /finally \{[\s\S]*\$env:MOM_DPCPP_DIR = \$oneApiSavedDpcpp[\s\S]*\$env:MOM_ACPP_DIR = \$oneApiSavedAcpp/,
    ]);
    assert.ok(exportSource.indexOf("Remove-Item Env:MOM_DPCPP_DIR, Env:MOM_ACPP_DIR") < exportSource.indexOf("Copy-MominerDllClosure"));
    assert.doesNotMatch(exportSource, /Copy-Item.*-Recurse/);
    const runtimeHelper = fs.readFileSync(path.join(repo, "scripts/windows-dll-deps.ps1"), "utf8");
    assertMatches(runtimeHelper.slice(runtimeHelper.indexOf("function Copy-MominerOptionalRuntimeFiles"),
      runtimeHelper.indexOf("function Copy-MominerHipDynamicRuntimeFiles")),
    [ /'sycl\*\.dll'/, /'ur_\*\.dll'/, /Test-MominerDebugRuntimeDllName/ ]);
  });

  test("workerEnv discovers per-vendor multicompiler workers and honors packaged, legacy, explicit, and strict fallback rules", (t) => {
    const available = mockAvailable(t);
    for (const [ gpu, algo, compiler ] of [
      [ "intel", "etchash", "oneapi" ], [ "nvidia", "etchash", "dpcpp" ], [ "nvidia", "autolykos2", "acpp-cuda" ],
      [ "amd", "etchash", "acpp-hip" ], [ "intel_igpu", "etchash", "dpcpp-opencl" ],
    ]) {
      const built = addon(source, compiler);
      available([ built ]);
      const result = policy.workerEnv(algo, environment(gpu), "win32");
      assert.equal(result["MOM_NATIVE_PATH"], built);
      assert.equal(result["MOM_RUNTIME_DIR"], path.dirname(built));
      assert.equal(result["MOM_SYCL_COMPILER"], compiler);
      const runtimePaths = result["PATH"]?.split(path.delimiter);
      assert.equal(runtimePaths?.[0], path.dirname(built));
      if (compiler === "dpcpp-opencl") { assert.equal(runtimePaths?.[2], path.join(source, "oneapi")); }
    }

    available([ addon(source, "dpcpp"), addon(source, "acpp-cuda") ]);
    assert.equal(policy.workerEnv("__control__", environment("nvidia"), "win32")["MOM_NATIVE_PATH"], addon(source, "dpcpp"));

    available([ addon(packaged, "dpcpp-opencl"), addon(source, "dpcpp-opencl"), addon(source, "oneapi") ]);
    const pkgResult = policy.workerEnv("etchash", environment("intel_igpu", { Path: "existing" }), "win32");
    assert.equal(pkgResult["MOM_NATIVE_PATH"], addon(packaged, "dpcpp-opencl"));
    assert.deepEqual(pkgResult["Path"]?.split(path.delimiter), [
      path.join(packaged, "dpcpp-opencl"), path.join(packaged, "dpcpp-opencl/hipSYCL"), path.join(packaged, "oneapi"), "existing",
    ]);

    available([ addon(legacy, "oneapi"), addon(source, "oneapi") ]);
    assert.equal(policy.workerEnv("etchash", environment("intel"), "win32")["MOM_NATIVE_PATH"], addon(legacy, "oneapi"));

    const custom = path.join(repo, "custom-workers");
    available([ addon(custom, "oneapi"), addon(packaged, "oneapi"), addon(source, "oneapi") ]);
    const customRes = policy.workerEnv("etchash", environment("intel", { MOM_NATIVE_DIR: custom }), "win32");
    assert.ok(customRes["MOM_NATIVE_PATH"] === addon(custom, "oneapi") && customRes["MOM_RUNTIME_DIR"] === path.join(custom, "oneapi"));

    available([ addon(source, "oneapi") ]);
    assert.equal(policy.workerEnv("etchash", environment("intel", {
      MOM_NATIVE_DIR: path.join(repo, "missing-workers"), MOM_COMPILER_POLICY_STRICT: "1",
    }), "win32")["MOM_NATIVE_PATH"], addon(source, "oneapi"));

    const explicitMissing = environment("intel", { MOM_NATIVE_PATH: path.join(repo, "explicit-missing.node"), MOM_COMPILER_POLICY_STRICT: "1" });
    const explicitRes = { ...explicitMissing, ...policy.workerEnv("etchash", explicitMissing, "win32") };
    assert.ok(explicitRes["MOM_NATIVE_PATH"] === explicitMissing["MOM_NATIVE_PATH"] && explicitRes["MOM_RUNTIME_DIR"] === undefined);

    const control = addon(source, "dpcpp");
    available([ control, addon(source, "acpp-cuda") ]);
    assert.equal(policy.workerEnv("autolykos2", environment("nvidia", {
      MOM_NATIVE_PATH: control, MOM_NATIVE_PATH_LAUNCHER_DEFAULT: control,
    }), "win32")["MOM_NATIVE_PATH"], addon(source, "acpp-cuda"));

    available([ addon(source, "oneapi"), addon(source, "dpcpp") ]);
    const amdEnv = environment("amd");
    assert.equal(policy.workerEnv("etchash", amdEnv, "win32")["MOM_NATIVE_PATH"], undefined);
    assert.throws(() => policy.workerEnv("etchash", { ...amdEnv, MOM_COMPILER_POLICY_STRICT: "1" }, "win32"), /Missing acpp-hip\/mom\.node for amd\/etchash/);
    assert.throws(() => policy.workerEnv("etchash", environment("intel_igpu"), "win32"), /Missing dpcpp-opencl\/mom\.node/);
    assert.throws(() => policy.workerEnv("etchash", environment("nvidia", { MOM_NVIDIA_COMPUTE_CAPABILITY: "75" }), "win32"),
      /SM75 cannot use the SM80-only default worker/);

    available([ addon(source, "oneapi"), addon(path.join(repo, "build/lin/compilers"), "oneapi") ]);
    assert.throws(() => policy.workerEnv("etchash", environment("intel", { MOM_COMPILER_POLICY_STRICT: "1" }), "linux"), /Missing oneapi\/mom\.node/);
  });
});

test.describe("Native service compilation portability", { skip: process.platform !== "linux" }, () => {
  test("production gzip bounds compile with Windows min/max macros", (t) => {
    const source = fs.readFileSync(path.join(__dirname, "../runtime/services.cpp"), "utf8");
    const expressions = [ ...source.matchAll(/if \((bytes\.size|capacity) > ([^\n]+)\) \{\s*throw JSError\(rt, "Gzip (?:input|output) is too large"\);\s*\}/g) ]
      .map((match) => match[2]);
    assert.equal(expressions.length, 2);
    const directory = tempDir(t, "mom-service-windows-macros-"), file = path.join(directory, "bounds.cpp");
    fs.writeFileSync(file, "#include <limits>\nusing uInt=unsigned;\n#define max(a,b) not_a_function\n" +
      expressions.map((expr, i) => `static_assert(${expr} == ~uInt(0), "bound ${i}");`).join("\n"));
    expectRun("c++", [ "-std=c++17", ...cppWarnings, "-c", file, "-o", path.join(directory, "bounds.o") ], { timeout: 30000 });
  });

  directoryTest("production IP helper matches Node literal controls through libuv", "mom-service-ip-", (directory) => {
    const cases = [
      [ "", 0 ], [ "0.0.0.0", 4 ], [ "127.0.0.1", 4 ], [ "255.255.255.255", 4 ], [ "::", 6 ], [ "::1", 6 ],
      [ "2001:db8::1", 6 ], [ "::ffff:192.0.2.1", 6 ], [ "2001:db8::192.0.2.1", 6 ], [ "fe80::1%eth0", 6 ],
      [ "fe80::1%zone.with:chars", 6 ], [ "01.2.3.4", 0 ], [ "127.0.0.01", 0 ], [ "256.0.0.1", 0 ],
      [ " 127.0.0.1", 0 ], [ "127.0.0.1 ", 0 ], [ "[::1]", 0 ], [ "fe80::1%", 0 ], [ "fe80::1%bad_zone", 0 ],
      [ "fe80::1%one%two", 0 ], [ "127.0.0.1%eth0", 0 ], [ "fe80::1%\u00e9", 0 ], [ "2001:db8:::1", 0 ],
    ];
    runFixture(directory, "ip", [
      "#include <cassert>\n#include <uv.h>\n#define MOM_TLS_NO_OPENSSL\n#define MOM_RUNTIME_INCLUDE_UV_IP",
      `#include ${JSON.stringify(path.join(__dirname, "../runtime/tls-verify.h"))}`,
      "using mom::runtime::nativeIsIP;\nint main() {",
      cases.map(([ literal, expected ]) => `assert(nativeIsIP(${JSON.stringify(literal)}) == ${expected});`).join("\n"),
      'std::string embedded = "2001:db8::1"; embedded.push_back(\'\\0\'); embedded += "tail";',
      "assert(nativeIsIP(embedded) == 0 && nativeIsIP(std::string(4097, 'a')) == 0);\n}\n",
    ], { libraries: [ "-luv" ]});
  });
});

const arrayBuffer = (bytes) => Uint8Array.from(bytes).buffer;
isolateHooks([ "__momHashCreate", "__momRandomBytes", "__momGzip", "__momReadFile", "__momFileExists",
  "__momReadDirectory", "__momWrite", "__momWriteFile", "__momChmod", "__momNextTick", "__momOutputOpen" ]);

test.describe("Native configuration-file writes, filesystem, crypto/zlib, and stdio admission", { concurrency: false }, () => {
  test("writeFileSync and chmodSync enforce modes, encodings, exclusive flags, NUL/type guards, and OS error codes", (t) => {
    globalThis.__momWriteFile = (file, data, mode, exclusive) => {
      assert.ok(file === "config.json" && Buffer.from(data).toString() === "é-💎" && mode === 0o666 && exclusive === false);
    };
    assert.equal(nativeFs.writeFileSync("config.json", "é-💎"), undefined);

    for (const [ file, content, mode, expected ] of [
      [ "config.json", "{}", 0o600, 0o600 ], [ "file", "data", "0640", 0o640 ], [ "file", "data", 0, 0 ],
    ]) {
      const write = t.mock.fn();
      globalThis.__momWriteFile = write;
      nativeFs.writeFileSync(file, content, { mode });
      assert.ok(write.mock.callCount() === 1 && write.mock.calls[0].arguments[2] === expected);
    }

    globalThis.__momWriteFile = (_file, data) => assert.equal(Buffer.from(data).toString("hex"), "00ff80");
    const bytes = Buffer.from([ 1, 0, 255, 128, 2 ]);
    nativeFs.writeFileSync("binary", bytes.subarray(1, 4));
    nativeFs.writeFileSync("binary", new DataView(bytes.buffer, bytes.byteOffset + 1, 3));
    nativeFs.writeFileSync("binary", "00ff80", "hex");
    nativeFs.writeFileSync("binary", "AP+A", { encoding: "base64" });

    let writes = 0;
    globalThis.__momWriteFile = (_file, data) => { assert.equal(data.length, 0); ++writes; };
    nativeFs.writeFileSync("empty", ""); nativeFs.writeFileSync("empty", Buffer.alloc(0));
    assert.equal(writes, 2);

    globalThis.__momWriteFile = (_file, _data, _mode, exclusive) => assert.equal(exclusive, true);
    nativeFs.writeFileSync("file", "data", { flag: "wx" });

    globalThis.__momWriteFile = () => assert.fail("unexpected write");
    assertThrowsEach((file) => nativeFs.writeFileSync(file, "value"), [ "bad\0path", Buffer.from("bad\0path"), {}, null ], /File path/);
    assertThrowsEach((value) => nativeFs.writeFileSync("existing", value),
      [{}, null, undefined, 42, { buffer: new ArrayBuffer(1), byteLength: 1 }], TypeError);
    assert.throws(() => nativeFs.writeFileSync("existing", "value", "unknown-encoding"), /encoding/i);
    assertThrowsEach((mode) => nativeFs.writeFileSync("file", "data", { mode }),
      [ -1, 1.5, NaN, Infinity, 0x100000000, "0o600", "888", "", true, {}], /mode/i);
    assertThrowsEach((flag) => nativeFs.writeFileSync("file", "data", { flag }), [ "a", "r+", "invalid", 0, {}], /flag/i);
    assertThrowsEach((options) => nativeFs.writeFileSync("file", "data", options), [ 1, false, () => undefined ], /options/i);

    globalThis.__momWriteFile = () => { throw Object.assign(new Error("denied"), { code: "EACCES" }); };
    assert.throws(() => nativeFs.writeFileSync("file", "data"), { code: "EACCES" });

    const modes = [];
    globalThis.__momChmod = (file, mode) => { assert.equal(file, "é-💎"); modes.push(mode); };
    nativeFs.chmodSync("é-💎", 0o600); nativeFs.chmodSync("é-💎", "0640");
    assert.deepEqual(modes, [ 0o600, 0o640 ]);
    globalThis.__momChmod = () => assert.fail("unexpected chmod");
    assertThrowsEach((mode) => nativeFs.chmodSync("file", mode), [ undefined, null, -1, 1.5, Infinity, 0x100000000, "bad" ], /mode/i);
    assert.throws(() => nativeFs.chmodSync("file\0tail", 0o600), /NUL/);
    globalThis.__momChmod = () => { throw Object.assign(new Error("denied"), { code: "EPERM" }); };
    assert.throws(() => nativeFs.chmodSync("file", 0o600), { code: "EPERM" });
  });

  test("readFileSync, existsSync, readdirSync, and writeSync enforce views, NUL/type guards, and descriptor bounds", () => {
    globalThis.__momReadFile = (name) => { assert.equal(name, "é/💎"); return arrayBuffer(Buffer.from("value-é")); };
    assert.equal(nativeFs.readFileSync("é/💎", "utf8"), "value-é");
    globalThis.__momReadFile = () => arrayBuffer([ 0, 255, 128 ]);
    const raw = nativeFs.readFileSync("binary");
    assert.ok(Buffer.isBuffer(raw) && raw.toString("hex") === "00ff80");
    globalThis.__momReadFile = () => arrayBuffer([ 65 ]);
    assert.ok(nativeFs.readFileSync("file", { encoding: "hex" }) === "41" && Buffer.isBuffer(nativeFs.readFileSync("file", null)));
    globalThis.__momReadFile = (name) => { assert.equal(name, "file"); return new ArrayBuffer(0); };
    nativeFs.readFileSync(Buffer.from("!file!").subarray(1, 5));

    globalThis.__momReadFile = () => assert.fail("unexpected filesystem access");
    assertThrowsEach((p) => nativeFs.readFileSync(p), [ "file\0tail", Buffer.from("file\0tail") ], { code: "ERR_INVALID_ARG_VALUE" });
    assert.throws(() => nativeFs.readFileSync({ toString: () => "file" }), { code: "ERR_INVALID_ARG_TYPE" });
    globalThis.__momReadFile = () => { throw Object.assign(new Error("denied"), { code: "EACCES" }); };
    assert.throws(() => nativeFs.readFileSync("private"), { code: "EACCES" });

    globalThis.__momFileExists = (name) => name === "present";
    assert.ok(nativeFs.existsSync("present") && !nativeFs.existsSync("missing") &&
      !nativeFs.existsSync("present\0ignored") && !nativeFs.existsSync(null));
    globalThis.__momFileExists = () => { throw new Error("denied"); };
    assert.equal(nativeFs.existsSync("private"), false);

    globalThis.__momReadDirectory = (name) => { assert.equal(name, "dir"); return [ "a", "é-💎" ]; };
    assert.deepEqual(nativeFs.readdirSync("dir"), [ "a", "é-💎" ]);

    globalThis.__momWrite = (fd, bytes) => { assert.ok(fd === 2 && Buffer.from(bytes).toString() === "é"); return bytes.length; };
    assert.equal(nativeFs.writeSync(2, "é"), 2);
    assertThrowsEach((fd) => nativeFs.writeSync(fd, "bad"), [ -1, 1.5 ], { code: "ERR_OUT_OF_RANGE" });
  });

  test("crypto SHA-256, randomBytes, and zlib gzipSync enforce view slices, forged-byte rejections, and bridge errors", () => {
    globalThis.__momHashCreate = () => {
      const hash = nodeCrypto.createHash("sha256");
      return { update(data) { hash.update(data); }, digest: () => arrayBuffer(hash.digest()) };
    };
    globalThis.__momRandomBytes = (size) => arrayBuffer(Buffer.alloc(size, 0xa5));
    globalThis.__momGzip = (data) => arrayBuffer(nodeZlib.gzipSync(data));

    assert.equal(crypto.createHash("SHA256").update("a").update("6263", "hex").digest("hex"),
      nodeCrypto.createHash("sha256").update("abc").digest("hex"));
    const first = crypto.createHash("sha256").update("abc").digest();
    assert.ok(Buffer.isBuffer(first));
    assert.equal(crypto.createHash("sha-256").update(first).digest("hex"),
      nodeCrypto.createHash("sha256").update(nodeCrypto.createHash("sha256").update("abc").digest()).digest("hex"));
    const viewBytes = Uint8Array.from([ 0, 1, 2, 3, 4 ]);
    assert.equal(crypto.createHash("sha256").update(new DataView(viewBytes.buffer, 1, 3)).digest("hex"),
      nodeCrypto.createHash("sha256").update(viewBytes.subarray(1, 4)).digest("hex"));
    assert.throws(() => crypto.createHash("sha256").update({ buffer: new ArrayBuffer(1), byteLength: 1 }), TypeError);

    const finalized = crypto.createHash("sha256"); finalized.digest();
    assert.throws(() => finalized.digest(), { code: "ERR_CRYPTO_HASH_FINALIZED" });
    assert.throws(() => finalized.update("late"), /finalized|Digest already/);

    globalThis.__momHashCreate = () => assert.fail("unexpected hash allocation");
    assert.throws(() => crypto.createHash(1), { code: "ERR_INVALID_ARG_TYPE" });
    assert.throws(() => crypto.createHash("md5"), /Unsupported/);

    assert.ok(crypto.randomBytes(4).toString("hex") === "a5a5a5a5" && crypto.randomBytes(0).length === 0);
    globalThis.__momRandomBytes = () => assert.fail("unexpected random allocation");
    assertThrowsEach((value) => crypto.randomBytes(value), [ -1, 1.5, NaN, Infinity, 0x80000000 ], { code: "ERR_OUT_OF_RANGE" });
    assert.throws(() => crypto.randomBytes("4"), { code: "ERR_INVALID_ARG_TYPE" });
    globalThis.__momRandomBytes = () => { throw new Error("entropy unavailable"); };
    assert.throws(() => crypto.randomBytes(4), /entropy unavailable/);

    assert.equal(nodeZlib.gunzipSync(zlib.gzipSync("")).length, 0);
    assert.equal(nodeZlib.gunzipSync(zlib.gzipSync(Buffer.from("!raw!").subarray(1, 4))).toString(), "raw");
    assert.throws(() => zlib.gzipSync({ buffer: new ArrayBuffer(1), byteLength: 1 }), TypeError);
    globalThis.__momGzip = () => { throw new Error("compression failed"); };
    assert.throws(() => zlib.gzipSync("raw"), /compression failed/);
  });

  test("stdout and stderr preserve fd routing, slice bounds, partial writes, tick ordering, zero-progress/EPIPE errors, and NUL data", () => {
    let written = [], ticks = [];
    const fresh = () => {
      written = []; ticks = [];
      globalThis.__momOutputOpen = () => null;
      globalThis.__momWrite = (fd, bytes) => { written.push({ fd, bytes: Buffer.from(bytes) }); return bytes.length; };
      globalThis.__momNextTick = (cb) => { ticks.push(cb); };
      return processFixture();
    };
    let proc = fresh();
    assert.ok(proc.stdout.write("é-💎") === true && written[0]?.fd === 1 && written[0]?.bytes.toString() === "é-💎");
    proc = fresh(); proc.stderr.write("error"); assert.equal(written[0]?.fd, 2);
    proc = fresh(); proc.stdout.write(Buffer.from("!raw!").subarray(1, 4)); assert.equal(written[0]?.bytes.toString(), "raw");
    proc = fresh(); proc.stdout.write("ff00", "hex"); assert.equal(written[0]?.bytes.toString("hex"), "ff00");
    proc = fresh(); proc.stdout.write("a\0b"); assert.equal(written[0]?.bytes.toString("hex"), "610062");

    proc = fresh();
    const bytes = [];
    globalThis.__momWrite = (_fd, value) => { bytes.push(value[0]); return 1; };
    proc.stdout.write("abc"); proc.stdout.write("d");
    assert.deepEqual(bytes, [ 97, 98, 99, 100 ]);

    proc = fresh();
    const order = [];
    proc.stdout.write("a", () => order.push(1)); proc.stdout.write("b", "utf8", () => order.push(2));
    assert.deepEqual(order, []);
    for (const tick of ticks) { tick(); }
    assert.deepEqual(order, [ 1, 2 ]);

    proc = fresh();
    let done = false;
    proc.stdout.write("", () => { done = true; });
    assert.ok(written.length === 0 && !done);
    ticks[0]?.();
    assert.equal(done, true);

    proc = fresh(); globalThis.__momWrite = () => 0;
    assert.throws(() => proc.stdout.write("a"), /no progress/);

    proc = fresh();
    globalThis.__momWrite = () => { throw Object.assign(new Error("closed"), { code: "EPIPE" }); };
    assert.throws(() => proc.stdout.write("a", () => assert.fail("unexpected completion")), { code: "EPIPE" });
    assert.equal(ticks.length, 0);
  });
});

test.describe("Shared Node/native worker lifecycle", { concurrency: false }, () => {
  const fixture = suiteFixture("mom-worker-", (directory) => {
    const source = native("worker-lifecycle.cpp"), timeout = 60000;
    if (process.platform !== "win32") { return buildCpp(path.join(directory, "worker"), [ "-pthread", source ], { timeout }); }
    const executable = path.join(directory, "worker.exe");
    expectRun(process.env["CXX"] || "cl.exe", [ "/nologo", "/std:c++17", "/utf-8", "/EHsc", "/W4", "/WX",
      "/D_CRT_SECURE_NO_WARNINGS", source, `/Fe:${executable}`, `/Fo:${path.join(directory, "worker.obj")}` ], { timeout });
    return executable;
  });
  for (const name of [ "idle", "echo", "payload", "order", "threads", "postClose", "destructor",
    "retainedPayload", "retryStart", "string", "standard", "unknown", "repeatedClose", "independent", "nullChannel", "queue", "terminalPost" ]) {
    test(name, () => expectRun(fixture.executable, [ name ], { timeout: 5000 }));
  }
});

const processSource = read("runtime/process.cpp");
const workerDirBlock = extractCppBlock(processSource, "const char *prepareWorkerDirectory(");
const runOut = (command, args, options) => expectRun(command, args, { timeout: 30000, ...options }).stdout;

test.describe("Native worker data paths and safe loader directory", { skip: process.platform !== "linux" }, () => {
  let root, windows, posix;
  suiteFixture("mom-worker-directory-", (directory) => {
    root = directory;
    const file = writeFile(path.join(root, "probe.cpp"), "#include <algorithm>\n#include <string>\n#include <vector>\n#include <stdexcept>\n#include <iostream>\n" +
      "#ifndef _WIN32\n#include <filesystem>\n#include <sys/stat.h>\n#endif\n" + workerDirBlock +
      "int main(int argc,char**argv){std::vector<std::string> env;for(int i=1;i<argc;++i)env.emplace_back(argv[i]);" +
      'const char* directory=prepareWorkerDirectory(env);std::cout<<(directory?directory:"<inherit>")<<"\\n";' +
      'for(const auto& entry:env)std::cout<<entry<<"\\n";}\n');
    posix = buildCpp(path.join(root, "posix"), [ file ]);
    windows = buildCpp(path.join(root, "windows"), [ "-D_WIN32", file ]);
  });
  function prepare(env, executable = posix) {
    const lines = runOut(executable, env, { encoding: "utf8", cwd: root }).trimEnd().split("\n");
    return { cwd: lines.shift(), env: Object.fromEntries(lines.map((line) => { const idx = line.indexOf("="); return [ line.slice(0, idx), line.slice(idx + 1) ]; })) };
  }

  test("worker marker selects neutral root cwd while pinning data paths, Verthash defaults, Windows parity, and spawn order", () => {
    assert.deepEqual(prepare([ "HOME=relative", "MOM_CLUSTER_WORKER=0" ]), { cwd: "<inherit>", env: { HOME: "relative", MOM_CLUSTER_WORKER: "0" }});
    assert.equal(prepare([ "MOM_CLUSTER_WORKER=1extra" ]).cwd, "<inherit>");
    assert.equal(prepare([ "MOM_CLUSTER_WORKER=1" ]).cwd, "/");
    for (const name of [ "HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "MOM_JIT_CACHE_DIR", "MOM_VERTHASH_DATA",
      "ACPP_APPDB_DIR", "HIPSYCL_APPDB_DIR", "SYCL_CACHE_DIR", "CUDA_CACHE_PATH" ]) {
      assert.equal(prepare([ "MOM_CLUSTER_WORKER=1", name + "=relative-é-💎" ]).env[name], root + "/relative-é-💎");
      assert.equal(prepare([ "MOM_CLUSTER_WORKER=1", name + "=/absolute/path" ]).env[name], "/absolute/path");
    }
    for (const value of [[], [ "MOM_VERTHASH_DATA=" ]]) {
      assert.equal(prepare([ "MOM_CLUSTER_WORKER=1", ...value ]).env["MOM_VERTHASH_DATA"], root + "/verthash.dat");
    }
    const prepared = prepare([ "MOM_CLUSTER_WORKER=1", "MOM_JIT_CACHE_DIR=", "UNKNOWN=relative", "SYCL_CACHE_DIR=link/../cache" ]);
    assert.ok(prepared.env["MOM_JIT_CACHE_DIR"] === "" && prepared.env["UNKNOWN"] === "relative" && prepared.env["SYCL_CACHE_DIR"] === root + "/link/../cache");
    assert.deepEqual(prepare([ "MOM_CLUSTER_WORKER=1", "HOME=relative" ], windows), { cwd: "<inherit>", env: { HOME: "relative", MOM_CLUSTER_WORKER: "1" }});

    const loop = read("runtime/event-loop.cpp");
    const prepIdx = loop.indexOf("prepareWorkerDirectory(env)"), ptrIdx = loop.indexOf("environmentPointers.push_back(entry.data())");
    assert.ok(prepIdx >= 0 && ptrIdx > prepIdx);
    assert.match(loop, /options\.cwd = directory/);
    assert.match(workerDirBlock, /root\.st_uid != 0 \|\| \(root\.st_mode & 0022\)/);
  });

  test("an empty driver RUNPATH imports a cwd library before, but not after, neutral cwd", () => {
    const cwd = path.join(root, "untrusted"), driver = path.join(root, "driver"), link = path.join(root, "link");
    for (const directory of [ cwd, driver, link ]) { fs.mkdirSync(directory); }
    const needed = writeFile(path.join(root, "needed.cpp"), 'extern "C" int mom_answer(){return 42;}\n');
    const library = writeFile(path.join(root, "driver.cpp"), 'extern "C" int mom_answer(); extern "C" int mom_probe(){return mom_answer();}\n');
    const loader = writeFile(path.join(root, "loader.cpp"), "#include <dlfcn.h>\n#include <cstdlib>\nint main(int argc,char**argv){if(argc!=3)return 85;" +
      "void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)return std::atoi(argv[2])==0?0:86;" +
      'auto p=reinterpret_cast<int(*)()>(dlsym(h,"mom_probe"));int result=p?p():-1;dlclose(h);return result==std::atoi(argv[2])?0:87;}\n');
    const name = "libmom-cwd-dependency.so", executable = path.join(root, "loader"), image = path.join(driver, "libmom-test-driver.so");
    runOut(cxx, [ "-shared", "-fPIC", needed, "-Wl,-soname," + name, "-o", path.join(link, name) ]);
    fs.copyFileSync(path.join(link, name), path.join(cwd, name));
    runOut(cxx, [ "-shared", "-fPIC", library, "-L" + link, "-l:" + name, "-Wl,-rpath,$ORIGIN/missing:", "-o", image ]);
    runOut(cxx, [ loader, "-ldl", "-o", executable ]);
    const env = { ...process.env }; delete env["LD_LIBRARY_PATH"]; delete env["LD_PRELOAD"]; delete env["LD_AUDIT"];
    runOut(executable, [ image, "42" ], { encoding: "utf8", cwd, env });
    assert.equal(prepare([ "MOM_CLUSTER_WORKER=1" ]).cwd, "/");
    runOut(executable, [ image, "0" ], { encoding: "utf8", cwd: "/", env });
  });
});

const workgroups = `inline unsigned sycl_env_workgroup(const sycl::device&, const char* name, std::initializer_list<unsigned> allowed,
                                   unsigned preferred) {
  const char* value = std::getenv(name);
  for (const unsigned candidate : allowed) if (value && std::to_string(candidate) == value) return candidate;
  return preferred;
}
${selector("static PowDeviceProfile pow_device_profile(const sycl::device& dev)")}
${selector("static unsigned pow_intensity(const sycl::device& dev, const char* const workgroup_env,")}
`;

const batchProbe = `template <typename Select> static int check(const char* label, Select select, const char* name, unsigned units,
                                            unsigned expected, const char* batch, const char* workgroup) {
  const std::string prefix = std::string("MOM_") + name;
  if (batch) setenv((prefix + "_INTENSITY").c_str(), batch, 1); else unsetenv((prefix + "_INTENSITY").c_str());
  if (workgroup) setenv((prefix + "_WORKGROUP").c_str(), workgroup, 1); else unsetenv((prefix + "_WORKGROUP").c_str());
  const unsigned actual = select(sycl::device{units, 12ULL << 30});
  if (actual == expected) return 0;
  std::fprintf(stderr, "%s: expected %u, got %u\\n", label, expected, actual);
  return 1;
}
`;

function checkFamily(t, algorithm, name, cases, helpers = "") {
  runSelector(t, `${workgroups}${helpers}
${selector(`static unsigned ${algorithm}_intensity(const sycl::device& dev)`)}
${batchProbe}
static int check(const char* label, unsigned units, unsigned expected, const char* batch, const char* workgroup) {
  return check(label, ${algorithm}_intensity, "${name}", units, expected, batch, workgroup);
}
int main() {
  return check("wide default", 160, 1u << 22, nullptr, nullptr) ||
         check("override above the bound", 160, 1u << 23, "8388608", nullptr) ||
         check("override below the 64 alignment is rejected", 160, 1u << 22, "32", nullptr) || ${cases};
}\n`);
}

test.describe("Time-bounded batch selectors", { skip: process.platform !== "linux" }, () => {
  test("the Etchash and KarlsenHashV2 bounds cap defaults and spare only accepted overrides", (t) => {
    checkFamily(t, "etchash", "ETCHASH", `check("shallow default", 16, 1864128, nullptr, nullptr) ||
         check("override rounded to the alignment", 160, 4194240, "4194300", nullptr) ||
         check("override at a 32 alignment", 160, 32, "32", "32") || check("malformed override", 160, 1u << 22, "many", nullptr)`);
    checkFamily(t, "karlsenhashv2", "FISHHASH", `check("queued halves", 512, 1u << 18, nullptr, nullptr) ||
         check("override at a 128 alignment", 160, 128, "130", "128")`,
    `inline bool mom_karlsen_queue_halves(const sycl::device& device) { return device.compute_units == 512; }
${selector("template <bool FishHash> static unsigned fishhash_family_intensity(const sycl::device& dev")}`);
  });

  testRows("the QPoW batch counts Intel Xe cores and applies per-backend shift and cap", [[], [ "-DMOM_SYCL_PORTABLE_OPENCL" ]], (flags, t) => {
    runSelector(t, `${batchProbe}
inline bool mom_is_hip(const sycl::device& d) { return d.vendor_name.find("AMD") != std::string::npos || d.vendor_name.find("Advanced Micro") != std::string::npos; }
inline bool mom_is_cuda(const sycl::device& d) { return d.vendor_name.find("NVIDIA") != std::string::npos; }
${deviceHelper("inline unsigned mom_intel_eus_per_core(const sycl::device& device)")}
${selector("static unsigned qpow_intensity(const sycl::device& dev)")}
static int check(const char* label, unsigned units, const char* vendor, unsigned eus, unsigned expected) {
  return check(label, [&](sycl::device device) { device.vendor_name = vendor; device.eus_per_core = eus; return qpow_intensity(device); },
    "QPOW", units, expected, nullptr, nullptr);
}
int main() {
  const char* const intel = "Intel(R) Corporation";
  return check("Arc B580: 20 Xe cores of 8 EUs", 160, intel, 8, 20u << 18) ||
         check("UHD Graphics 750: 2 Xe cores of 16 EUs", 32, intel, 16, 2u << 18) ||
         check("an Intel runtime without the query counts EUs", 32, intel, 0, 32u << 18) ||
         check("CUDA uses 2^19 per SM", 36, "NVIDIA Corporation", 0, 36u << 19) ||
         check("CUDA caps wide cards at 2^25", 80, "NVIDIA Corporation", 0, 1u << 25) ||
         check("HIP uses 2^20 per WGP", 16, "Advanced Micro Devices, Inc.", 0, 16u << 20) ||
         check("HIP caps wide cards at 2^25", 60, "Advanced Micro Devices, Inc.", 0, 1u << 25);
}\n`, flags);
  });
});
