"use strict";

const { test, assert, fs, path, spawnSync, repo, assertFields, assertIncludes, assertRows, assertThrowsEach,
  expectRun, mkdir, sha256, tempDir, writeFile, writeJson, assertMatches, buildCpp, fixtureTests, read, cppWarnings,
  artifactsFor, cubin, makeHeaderPack, ptx, write, fileHashes, readJson, cudaArtifact,
  exportsByProfile } = require("./common/host-test");
const { fileHash } = require("../scripts/build-source-inputs");
const { syclSources, dpcppGpuFlags, dpcppCudaPtxFlags, dpcppSourceFlags, pearlhashSource,
  pearlhashV4Source } = require("../scripts/native-gpu-build");
const { validateWindowsGpuConfig, resolveOneapiCompiler, windowsGpuGit, windowsGpuSources, windowsGpuHostFlags,
  windowsGpuDeviceFlags, windowsGpuSourceFlags, windowsGpuCompileCommands, windowsHostSections,
  buildNativeWindowsGpu, windowsGpuBuildEnvironment } = require("../scripts/build-native-windows-gpu");
const { buildJobs } = require("../scripts/native-object-cache");
const { windowsGpuDescriptor: descriptor } = require("./common/local-native-windows");
const { planCudaImages, generateCudaImageBundle, cudaImageInputs } = require("../scripts/native-cuda-images");
const { buildCudaImages, validateConfig } = require("../scripts/build-native-cuda-images");

const exeSuffix = process.platform === "win32" ? ".exe" : "";
const gyp = fs.readFileSync(path.join(repo, "binding.gyp"), "utf8");
const combinedWrapper = fs.readFileSync(path.join(repo, "scripts/cxx-combined.sh"), "utf8");
const sdkPath = name => path.join("/sdk fixture/oneapi", name);
const helperNames = [
  "clang", "clang-offload-bundler", "sycl-post-link", "llvm-spirv", "clang-offload-wrapper",
  "clang-linker-wrapper", "llvm-link", "llvm-foreach", "llc",
];

const profiles = [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ];
const sourceFlags = (config, file) => windowsGpuSourceFlags(config, file, combinedWrapper);
const deviceFlags = (config, host) => windowsGpuDeviceFlags(config, host, gyp, combinedWrapper);

// Build the command inputs from the profile under test. Host-only files always follow the device files.
function compilePlan(config, device, support = [], output = "/external/output") {
  const host = windowsGpuHostFlags(config, output), gpu = deviceFlags(config, host);
  const commands = windowsGpuCompileCommands({
    config, repo, output, hostFlags: host, gpuFlags: gpu, deviceCount: device.length,
    sourceFiles: [ ...device, ...support ], perSourceFlags: device.map(file => sourceFlags(config, file)),
  });
  return { host, gpu, commands };
}

function intelFixture(t) {
  const root = tempDir(t, "mom-oneapi-2026.2-"), bin = path.join(root, "bin"), helperDir = path.join(bin, "compiler");
  const resourceDir = path.join(root, "lib/clang/23"), inspectorDir = tempDir(t, "mom-oneapi-inspectors-");
  mkdir(path.join(resourceDir, "include"));
  const config = descriptor("oneapi");
  config.compilerRoot = root;
  config.includeRoots[0] = path.join(resourceDir, "include");
  const exec = file => writeFile(file, "fixture executable\n", 0o755);
  const clang = exec(path.join(bin, "icpx" + exeSuffix)), clangC = exec(path.join(bin, "icx" + exeSuffix));
  const helpers = Object.fromEntries(helperNames.map(n => [ n, exec(path.join(helperDir, n + exeSuffix)) ]));
  const inspectors = Object.fromEntries([[ "llvmNm", "llvm-nm" ], [ "llvmReadobj", "llvm-readobj" ], [ "llvmObjcopy", "llvm-objcopy" ]]
    .map(([ k, n ]) => [ k, exec(path.join(inspectorDir, n + exeSuffix)) ]));
  const icpxConfig = writeFile(path.join(bin, "icpx.cfg"), "compiler config\n");
  const icxConfig = writeFile(path.join(bin, "icx.cfg"), "compiler config\n");
  config.tools = { clang, clangC, ...inspectors };
  const calls = [];
  const spawn = (command, args, options) => {
    calls.push({ command, args, options });
    if (args[0] === "--version") {
      const cfg = path.join(bin, "compiler", "..", command === config.tools.clang ? "icpx.cfg" : "icx.cfg");
      return { status: 0, signal: null, stdout: `Intel(R) oneAPI DPC++/C++ Compiler 2026.2.0 (2026.2.0.20261001)\nTarget: x86_64-unknown-linux-gnu\nThread model: posix\nConfiguration file: ${cfg}\n` };
    }
    if (args[0] === "--print-resource-dir") { return { status: 0, signal: null, stdout: resourceDir + "\n" }; }
    if (args[0]?.startsWith("-print-prog-name=")) {
      const name = args[0].slice("-print-prog-name=".length).replace(/\.exe$/i, "");
      return { status: 0, signal: null, stdout: (helpers[name] || name) + "\n" };
    }
    return { status: 1, signal: null, stdout: "" };
  };
  return { root, config, helpers, calls, spawn, resourceDir, icpxConfig, icxConfig };
}

test.describe("Windows GPU compiler environment and producer admission", () => {
  test("isolates compiler environment from CI transport variables and bounds MOM_BUILD_JOBS", () => {
    const semantic = { PATH: "/compiler/bin", LD_LIBRARY_PATH: "/compiler/lib", HOME: "/tmp", MOM_BUILD_JOBS: "2", MOM_GPU_TUNING: "keep", CXXFLAGS: "-O2" };
    const run = (name, id, sha) => ({
      ...semantic, RUNNER_TEMP: `/run-${name}`, GITHUB_OUTPUT: `/run-${name}/output`,
      GITHUB_RUN_ID: id, GITHUB_SHA: sha, MOM_NATIVE_WINDOWS_GPU_DIR: `/output-${name}`,
    });
    const first = run("one", "1", "first"), a = windowsGpuBuildEnvironment(first);
    assert.deepEqual(a, windowsGpuBuildEnvironment(run("two", "2", "second")));
    assertFields(a, semantic);
    assert.equal(first.RUNNER_TEMP, "/run-one");
    assert.notDeepEqual(a, windowsGpuBuildEnvironment({ ...first, CXXFLAGS: "-O3" }));
    assert.notDeepEqual(a, windowsGpuBuildEnvironment({ ...first, LD_LIBRARY_PATH: "/different/lib" }));
    assert.equal(windowsGpuBuildEnvironment({ github_output: "ignored", runner_temp: "ignored" })["github_output"], undefined);

    assert.equal(buildJobs({}), 1);
    assert.equal(buildJobs({ MOM_BUILD_JOBS: "" }), 1);
    for (const jobs of [ 1, 2, 8, 256 ]) { assert.equal(buildJobs({ MOM_BUILD_JOBS: String(jobs) }), jobs); }
    assert.equal(buildJobs({ mom_build_jobs: "2" }, "win32"), 2);
    assert.equal(buildJobs({ MOM_BUILD_JOBS: "2", mom_build_jobs: "2" }, "win32"), 2);
    assert.throws(() => buildJobs({ MOM_BUILD_JOBS: "1", mom_build_jobs: "2" }, "win32"), /Conflicting case variants/);
    assertThrowsEach(val => buildJobs({ MOM_BUILD_JOBS: val }), [ "0", "-1", "257", "2.5", "1e2", "2;echo bad", "NaN", " 2" ], /MOM_BUILD_JOBS/);
  });

  test("validates maintained GPU descriptor schemas, CUDA/ACPP/compilerRoot rules, and profile flags", () => {
    for (const profile of [ "oneapi", "dpcpp-opencl" ]) {
      const selected = validateWindowsGpuConfig(descriptor(profile));
      assert.equal(selected.profile, profile);
      assert.deepEqual(Object.keys(selected.tools).sort(), [ "clang", "clangC", "llvmNm", "llvmObjcopy", "llvmReadobj" ]);
      assert.equal(selected.cuda, undefined);
    }
    const cudaDesc = validateWindowsGpuConfig(descriptor("dpcpp"));
    assert.deepEqual(Object.keys(cudaDesc.cuda || {}).sort(), [ "headers", "nvrtcInclude", "sdk" ]);
    for (const profile of [ "acpp-cuda", "acpp-hip" ]) {
      const cfg = descriptor(profile);
      assert.equal(validateWindowsGpuConfig(cfg), cfg);
      assert.equal(windowsGpuGit(cfg, "linux"), "/usr/bin/git");
      assert.throws(() => windowsGpuGit(cfg, "win32"), /explicit absolute Git/);
      cfg.acpp.git = sdkPath("git/bin/git.exe");
      assert.equal(windowsGpuGit(validateWindowsGpuConfig(cfg), "win32"), cfg.acpp.git);
    }
    assert.equal(windowsGpuGit(descriptor("oneapi"), "win32"), "");
    assert.equal(validateWindowsGpuConfig({ ...descriptor(), compilerRoot: sdkPath("compiler/2026.2") }).compilerRoot, sdkPath("compiler/2026.2"));
    assert.equal(validateWindowsGpuConfig(descriptor("oneapi")).compilerRoot, undefined);

    const invalid = /Invalid Windows GPU descriptor\/profile/, roots = /include roots\/overlay/;
    const reject = (profile, pattern, ...changes) => assertThrowsEach(change => {
      const cfg = descriptor(profile);
      change(cfg);
      return validateWindowsGpuConfig(cfg);
    }, changes, pattern);
    reject("oneapi", invalid, c => { c.profile = "oneapi;dpcpp"; }, c => { c.unexpected = true; });
    reject("oneapi", /five absolute tool paths/, c => { c.tools.clang = "/sdk/clang\u0001"; });
    reject("oneapi", roots, c => c.includeRoots.push(c.includeRoots[0]), c => { c.overlay = "windows/vfs-overlay.json"; },
      c => { c.includeRoots = []; }, c => { c.includeRoots = Array.from({ length: 33 }, (_, i) => sdkPath("include/" + i)); });
    reject("oneapi", /compilerRoot/, c => { c.compilerRoot = "compiler/2026.2"; });
    for (const p of profiles.slice(1)) {
      reject(p, /only as an absolute oneAPI/, c => { c.compilerRoot = sdkPath("compiler/2026.2"); });
    }
    assertThrowsEach(p => validateWindowsGpuConfig(descriptor(p, true)),
      [ "oneapi", "dpcpp-opencl", "acpp-hip" ], /CUDA inputs are not valid/);
    assertThrowsEach(p => validateWindowsGpuConfig(descriptor(p, false)), [ "dpcpp", "acpp-cuda" ], /needs explicit CUDA/);
    reject("dpcpp", /needs explicit CUDA/, c => { c.cuda.headers = undefined; }, c => { c.cuda.extra = sdkPath("cuda/extra"); });
    reject("acpp-hip", /AdaptiveCpp needs explicit/, c => { delete c.acpp; }, c => { c.acpp.plugin = "relative/plugin"; },
      c => { c.acpp.git = "relative/git"; }, c => { c.acpp.extra = sdkPath("extra"); });
    reject("oneapi", /not valid for this Windows GPU profile/, c => { c.acpp = descriptor("acpp-hip").acpp; });

    const oneapi = dpcppGpuFlags(gyp, "oneapi"), dpcpp = dpcppGpuFlags(gyp, "dpcpp"), opencl = dpcppGpuFlags(gyp, "dpcpp-opencl");
    assert.ok(oneapi.includes("-DMOM_SYCL_INTEL_LAYOUT") && !oneapi.includes("-DMOM_SYCL_HAS_CUDA"));
    assert.ok(dpcpp.includes("-DMOM_SYCL_HAS_CUDA") && dpcpp.some(f => /-fsycl-targets=.*nvidia_gpu_sm_/.test(f)));
    assert.ok(opencl.includes("-DMOM_SYCL_PORTABLE_OPENCL") && !opencl.some(f => /CUDA|ESIMD|SYCL_NATIVE/.test(f)));
    assert.deepEqual(dpcppSourceFlags(combinedWrapper, "sycl/zhash/zhash.cpp", "dpcpp"), [ "-DMOM_ZHASH_INTEL_LATE_BUCKETS" ]);
    assert.deepEqual(dpcppSourceFlags(combinedWrapper, "sycl/zhash/zhash.cpp", "oneapi"), []);
    assert.deepEqual(dpcppSourceFlags(combinedWrapper, "sycl/nexapow/nexapow.cpp", "oneapi"), []);
  });

  test("resolves and hashes canonical Intel 2026.2 tools and rejects bad versions, helpers, or resource roots", t => {
    const f = intelFixture(t), selected = resolveOneapiCompiler(f.config, {}, f.spawn);
    assertFields(selected, {
      root: f.root, tools: f.config.tools, resourceDir: f.resourceDir,
      resourceInclude: path.join(f.resourceDir, "include"), sdkTools: helperNames.map(n => f.helpers[n]),
    });
    const { clang, clangC, ...inspectors } = selected.tools;
    const internal = [ clang, clangC, ...selected.sdkTools, f.icpxConfig, f.icxConfig ];
    for (const [ files, external ] of [[ internal, false ], [ Object.values(inspectors), true ]]) {
      for (const file of files) {
        assert.equal(typeof selected.inputs[file], "string", file);
        assert.equal(path.relative(f.root, file).startsWith(".."), external, file);
      }
    }
    for (const driver of [ clang, clangC ]) {
      const flags = f.calls.filter(c => c.command === driver).map(c => c.args[0]);
      assertIncludes(flags, [ "--version", "--print-resource-dir", "-print-prog-name=clang-offload-bundler" + exeSuffix ]);
    }
    assert.ok(!f.calls.some(c => [ "llvm-nm", "llvm-readobj", "llvm-objcopy" ].some(n => c.args[0] === `-print-prog-name=${n}${exeSuffix}`)));
    assert.equal(typeof selected.inputs[path.join(repo, "scripts/build-native-windows-hiprtc-sdk.js")], "string");

    const host = windowsGpuHostFlags(f.config, "/output"), hostC = windowsGpuHostFlags(f.config, "/output", true);
    for (const flags of [ host, hostC, windowsGpuDeviceFlags(f.config, host, gyp, combinedWrapper) ]) {
      const includes = flags.flatMap((fl, i) => fl === "-isystem" ? [ flags[i + 1] ] : []);
      assert.deepEqual(includes.slice(0, f.config.includeRoots.length), f.config.includeRoots);
    }
    assert.ok(windowsGpuHostFlags(descriptor(), "/output").includes(descriptor().includeRoots[0]));

    const external = writeFile(path.join(tempDir(t, "mom-outside-"), "mom-outside-llc"), "external helper\n", 0o755);
    const llc = `-print-prog-name=llc${exeSuffix}`;
    for (const [ flag, reply, driver, pattern ] of [
      [ "--version", "Clang 2026.2.0", clangC, /Intel 2026\.2/ ],
      [ llc, "llc", null, /absolute path/ ], [ llc, external, null, /under compilerRoot/ ],
      [ llc, f.helpers.clang, clangC, /resolve different helper paths/ ],
    ]) {
      const spawn = (cmd, args, opt) => args[0] === flag && (!driver || cmd === driver)
        ? { status: 0, signal: null, stdout: reply + "\n" } : f.spawn(cmd, args, opt);
      assert.throws(() => resolveOneapiCompiler(f.config, {}, spawn), pattern);
    }
    const includeRoots = [ sdkPath("old-dpcpp/resource/include"), f.config.includeRoots[1] ];
    assert.throws(() => resolveOneapiCompiler({ ...f.config, includeRoots }, {}, f.spawn), /includeRoots\[0\]/);
  });
});

test.describe("Windows AdaptiveCpp, deterministic COFF, and native GPU source/host policy", () => {
  test("configures SSCP autolink suppression, generic embedded IR, per-source CUDA/HIP flags, and HCF namespaces", () => {
    const namespace = "-acpp-sscp-hcf-object-id-namespace=";
    for (const profile of profiles) {
      const c = descriptor(profile), acpp = profile.startsWith("acpp-");
      const { host, gpu, commands } = compilePlan(c, [ "sycl/octopus/octopus.cpp" ],
        acpp ? [ "runtime/compiler-gate.cpp" ] : [], "/output");
      assert.equal(host.includes("-fno-autolink"), false);
      assert.equal(gpu.includes("-fno-autolink"), acpp);
      assert.equal(gpu.includes("-DMOM_EMBEDDED_SYCL"), !acpp, profile);
      for (const flag of dpcppCudaPtxFlags) { assert.equal(gpu.includes(flag), profile === "dpcpp"); }
      assert.ok(!commands[acpp ? 1 : 0].args.some(fl => fl.startsWith(namespace)));
      if (!acpp) { continue; }
      assertIncludes(gpu, [ "-D_MT", "-U_DLL", "-DMOM_NATIVE_RUNTIME", "-DACPP_STATIC_RUNTIME",
        "-D__ACPP_ENABLE_LLVM_SSCP_TARGET__", "-D_USE_MATH_DEFINES", "-acpp-sscp",
        `-fplugin=${c.acpp.plugin}`, `-fpass-plugin=${c.acpp.plugin}` ]);
      assert.doesNotMatch(gpu.join("\0"), /-fsycl|MOM_EMBEDDED_SYCL|dpcpp-static|MOM_SYCL_BUILD|-fopenmp/);
      const { args } = commands[0], ns = namespace + profile;
      assert.equal(args.filter(fl => fl === ns).length, 1);
      assert.equal(args[args.indexOf(ns) - 1], "-mllvm");
    }

    const cuda = descriptor("acpp-cuda"), hip = descriptor("acpp-hip"), hasCuda = "-DMOM_SYCL_HAS_CUDA";
    for (const [ algo, extra ] of [
      [ "cn-gpu", [ hasCuda ]], [ "pearlhash", [ hasCuda, "-DMOM_EMBEDDED_NVRTC_HEADERS" ]],
      [ "kawpow", []], [ "octopus", []],
    ]) {
      const source = `sycl/${algo}/${algo}.cpp`;
      assert.deepEqual(sourceFlags(hip, source), [ "-mllvm", namespace + "acpp-hip" ]);
      assert.deepEqual(sourceFlags(cuda, source), [ ...extra, "-mllvm", namespace + "acpp-cuda" ]);
    }
    assertRows([ "runtime/compiler-gate.cpp", "sycl/hoohash/host-math.c" ], (file) =>
      assert.deepEqual(sourceFlags(cuda, file), []));
    assertIncludes(deviceFlags(cuda, []), [ "-DMOM_SYCL_ADAPTIVECPP_CUDA", "-DMOM_STATIC_NVRTC" ],
      [ hasCuda, "-DMOM_SYCL_HAS_HIP" ]);
    assertIncludes(deviceFlags(hip, []), [ "-DMOM_SYCL_HAS_HIP", "-DMOM_STATIC_HIPRTC" ], [ "-DMOM_STATIC_NVRTC" ]);
  });

  test("actual Windows host directives fail ELF lowering before -fno-autolink, not afterward", {
    skip: process.platform !== "linux" || !fs.existsSync("/usr/lib/llvm-21/bin/llc"), timeout: 30000,
  }, () => {
    const clang = "/usr/lib/llvm-21/bin/clang", llc = "/usr/lib/llvm-21/bin/llc", c = descriptor("acpp-hip");
    const actual = windowsGpuDeviceFlags(c, windowsGpuHostFlags(c, "/output"), gyp, combinedWrapper).filter(f => f === "-fno-autolink");
    assert.deepEqual(actual, [ "-fno-autolink" ]);
    for (const fixed of [ false, true ]) {
      const ir = spawnSync(clang, [ "--target=x86_64-pc-windows-msvc", "-Xclang", "--dependent-lib=libcmt", ...(fixed ? actual : []), "-x", "c++", "-fms-extensions", "-emit-llvm", "-S", "-o", "-", "-" ],
        { input: '#pragma comment(lib, "host-only.lib")\nint sharedValue;\n', encoding: "utf8", timeout: 5000, maxBuffer: 1 << 20 });
      assert.equal(ir.status, 0, ir.stderr);
      assert.equal(ir.stdout.includes("!llvm.linker.options"), !fixed);
      assert.match(ir.stdout, /!"wchar_size", i32 2/);
      const obj = spawnSync("/bin/bash", [ "-c", 'ulimit -c 0; exec "$@"', "mom-elf-negative-control", llc, "-mtriple=amdgcn-amd-amdhsa", "-mcpu=gfx900", "-filetype=obj", "-o", "/dev/null", "-" ],
        { input: ir.stdout, encoding: "utf8", timeout: 5000, maxBuffer: 1 << 20 });
      if (fixed) { assert.equal(obj.status, 0, obj.stderr); } else { assert.notEqual(obj.status, 0); assert.match(obj.stderr, /invalid llvm\.linker\.options/); }
    }
  });

  test("enforces unique SYCL prefixes and disables time-based COFF stamps across all profiles", () => {
    const intelCfg = { ...descriptor("oneapi"), compilerRoot: sdkPath("compiler") };
    const kwFlags = sourceFlags(intelCfg, "sycl/kawpow/kawpow.cpp"), prefix = "-fsycl-unique-prefix=uide1aae4a6a5850362";
    assert.equal(kwFlags[kwFlags.indexOf(prefix) - 1], "-Xclang");
    assert.deepEqual(windowsGpuSourceFlags({ ...intelCfg, compilerRoot: sdkPath("relocated") }, "sycl/kawpow/kawpow.cpp", combinedWrapper), kwFlags);
    assert.ok(!sourceFlags(intelCfg, "sycl/zhash/zhash.cpp").includes(prefix));
    const files = windowsGpuSources(gyp).main;
    const intelPrefixes = files.map(s => sourceFlags(intelCfg, s).find(f => f.startsWith("-fsycl-unique-prefix=")));
    assert.equal(new Set(intelPrefixes).size, files.length);
    assert.ok(intelPrefixes.every(v => /^-fsycl-unique-prefix=uid[0-9a-f]{16}$/.test(v || "")));

    for (const profile of [ "dpcpp", "dpcpp-opencl" ]) {
      const cfg = descriptor(profile);
      const prefixes = files.map(file => {
        const flags = sourceFlags(cfg, file);
        assert.equal(flags.at(-2), "-Xclang");
        assert.equal(flags.at(-1), "-fsycl-unique-prefix=uid" + sha256(`mom-sycl-unique-prefix-v1\n${profile}\n${file}\n`).slice(0, 16));
        return flags.at(-1);
      });
      assert.equal(new Set(prefixes).size, files.length);
      const cmd = compilePlan(cfg, [ files[0] ], [], "/output").commands[0].args;
      const idx = cmd.lastIndexOf("-Xclang");
      assert.deepEqual(cmd.slice(idx + 1, idx + 3), [ prefixes[0], "-MD" ]);
    }
    for (const profile of profiles) {
      assertRows([ false, true ], (isC) =>
        assert.equal(windowsGpuHostFlags(descriptor(profile), "/external/output", isC).filter(f => f === "-mno-incremental-linker-compatible").length, 1));
    }
  });

  test("selected GNU-style driver emits byte-identical zero-stamp COFF in fresh output roots", {
    skip: !process.env["MOM_TEST_WINDOWS_GPU_COMPILER"] && "Set MOM_TEST_WINDOWS_GPU_COMPILER to a pinned compiler path", timeout: 30000,
  }, async t => {
    const compiler = process.env["MOM_TEST_WINDOWS_GPU_COMPILER"] || "";
    assert.ok(path.isAbsolute(compiler) && fs.statSync(compiler).isFile());
    const beforeHash = fileHash(compiler), root = tempDir(t, "mom-windows-gpu-coff-repro-");
    const source = writeFile(path.join(root, "fixture.cpp"), "int mom_coff_repro_fixture(void) { return 7; }\n", { flag: "wx" });
    const publicFlags = windowsGpuHostFlags(descriptor("dpcpp"), root);
    const target = publicFlags.find(f => f.startsWith("--target=")), opt = publicFlags.find(f => /^-O[0-3]$/.test(f));
    const det = publicFlags.filter(f => f === "-mno-incremental-linker-compatible");
    assert.ok(target && opt && det.length <= 1);
    const outputs = [];
    for (const [ index, rel ] of [ "a", "nested/different/depth/b" ].entries()) {
      if (index) { await new Promise(resolve => setTimeout(resolve, 1250)); }
      const file = path.join(mkdir(path.join(root, rel)), "fixture.obj");
      expectRun(compiler, [ target, opt, ...det, "-x", "c++", "-c", source, "-o", file ],
        { cwd: root, timeout: 15000, maxBuffer: 64 << 10 });
      const stat = fs.lstatSync(file), obj = fs.readFileSync(file), sections = obj.readUInt16LE(2);
      assert.ok(stat.isFile() && !stat.isSymbolicLink() && stat.size >= 20 && stat.size <= 64 << 10);
      assert.equal(obj.readUInt16LE(0), 0x8664);
      assert.ok(sections > 0 && sections <= 32 && 20 + sections * 40 <= obj.length);
      assert.equal(obj.readUInt16LE(16), 0);
      assert.equal(obj.readUInt32LE(4), 0);
      outputs.push(fileHash(file));
    }
    assert.equal(fileHash(compiler), beforeHash);
    assert.equal(outputs[0], outputs[1]);
  });

  test("derives 22-device inventory, C/C++ host flags, PearlHash V4 sm_120a, Intel -Xarch_host, and literal VFS argv", t => {
    const maintained = windowsGpuSources(gyp);
    assert.deepEqual(maintained.main, syclSources(gyp));
    assert.equal(maintained.main.length, 22);
    assert.deepEqual([ ...maintained.support ].sort(), [
      "sycl/c29/blake2b.cpp", "sycl/etchash/ethash.cpp", "sycl/hoohash/host-math.c",
      "xmrig/base/crypto/keccak.cpp", "xmrig/base/crypto/sha3.cpp", "xmrig/crypto/randomx/blake2/blake2b.c",
    ]);
    assert.equal(new Set([ ...maintained.main, ...maintained.support ]).size, 28);
    const devSources = [ ...fs.readFileSync(path.join(repo, "scripts/windows-sycl-sources.ps1"), "utf8").matchAll(/'([^']+\.cpp)'/g) ]
      .map(m => m[1].replaceAll("\\", "/")).sort();
    assert.deepEqual(devSources, [ ...maintained.main, ...maintained.support.filter(f => f.startsWith("sycl/") && f.endsWith(".cpp")) ].sort());

    const cpp = windowsGpuHostFlags(descriptor(), "/external/mom windows gpu"), c = windowsGpuHostFlags(descriptor(), "/external/mom windows gpu", true);
    for (const flags of [ cpp, c ]) {
      for (const req of [ "-D_MT", "-U_DLL", "-DMOM_NATIVE_RUNTIME", "-nostdinc", "-ffunction-sections", "-fdata-sections", "-Xclang", "--dependent-lib=libcmt" ]) {
        assert.ok(flags.includes(req), req);
      }
      assert.doesNotMatch(flags.join("\0"), /(?:node|napi|NODE_MODULE|(?:^|\0)-DLL(?:\0|$))/i);
      assert.ok(!flags.includes("-fsycl-host-only"));
    }
    assert.ok(cpp.includes("-std=c++20") && cpp.includes("-include") && cpp.includes(path.join(repo, "tests/native/dpcpp-static/static-windows.h")));
    assert.ok(!c.includes("-std=c++20") && !c.includes("-include"));

    const [ mainCmd, v4Cmd ] = compilePlan(descriptor("dpcpp"), [ pearlhashSource, pearlhashV4Source ]).commands;
    assertIncludes(mainCmd.args, [ "-DMOM_PEARLHASH_HAS_V4", dpcppCudaPtxFlags[0] ]);
    assertIncludes(v4Cmd.args, [ "--cuda-gpu-arch=sm_120a" ], [ dpcppCudaPtxFlags[0], "-DMOM_PEARLHASH_HAS_V4" ]);
    const body = buildNativeWindowsGpu.toString();
    assert.ok(body.indexOf("dpcppSm120aArgs(windowsDeviceLinkArgs(") < body.indexOf("fs.mkdirSync(output)"));
    assert.match(body, /compiled\.slice\(deviceSources\.length\)/);

    const f = intelFixture(t), selected = resolveOneapiCompiler(f.config, {}, f.spawn);
    const { host, gpu, commands } = compilePlan(f.config, maintained.main, maintained.support);
    const hostOnly = [ "-Xarch_host", "-fno-builtin" ], noIrc = "-i_no-use-libirc";
    assertIncludes(host, [], hostOnly);
    assert.deepEqual(gpu.slice(-2), hostOnly);
    const commandFor = file => commands.find(cmd => cmd.source === path.join(repo, file));
    const mixed = commandFor("sycl/hoohash/hoohash.cpp"), index = mixed.args.indexOf("-Xarch_host");
    assert.equal(mixed.command, selected.tools.clang);
    assert.deepEqual(mixed.args.slice(index, index + 2), hostOnly);
    assertIncludes(mixed.args, [ "-fsycl" ], [ noIrc ]);
    assert.equal(mixed.args.filter(fl => fl === "-fno-builtin").length, 1);
    assertIncludes(commandFor("sycl/c29/blake2b.cpp").args, [ noIrc ], hostOnly);
    assert.ok(commands.find(cmd => cmd.source.endsWith(path.join("blake2", "blake2b.c")))?.args.includes(noIrc));
    assertIncludes(commandFor("sycl/hoohash/host-math.c").args, [ "-fno-builtin" ], [ "-Xarch_host" ]);
    for (const profile of profiles) {
      const support = compilePlan(descriptor(profile), [], maintained.support);
      assertIncludes(support.gpu, [], hostOnly);
      assert.ok(support.commands.every(cmd => !cmd.args.includes(noIrc)));
    }

    const vfsCfg = { ...descriptor(), overlay: "/sdk fixture/$HOME;$(touch nope)/vfs overlay.json", includeRoots: [ "/sdk fixture/include one", "/sdk fixture/include;two" ]};
    const vfsFlags = windowsGpuHostFlags(vfsCfg, "/external/output"), ovIdx = vfsFlags.indexOf("-ivfsoverlay");
    assert.deepEqual(vfsFlags.slice(ovIdx - 1, ovIdx + 3), [ "-Xclang", "-ivfsoverlay", "-Xclang", vfsCfg.overlay ]);
    for (const r of vfsCfg.includeRoots) { assert.ok(vfsFlags.findIndex((fl, i) => fl === "-isystem" && vfsFlags[i + 1] === r) >= 0); }
    assert.ok(!vfsFlags.includes("$HOME") && !vfsFlags.includes("$(touch nope)"));
  });
});

test.describe("Windows native GPU offload-container admission and build boundary", () => {
  test("validates host/device offload containers, pre-output tool admission, source freeze order, and build-only gate", t => {
    const host = "__CLANG_OFFLOAD_BUNDLE__host-x86_64-pc-windows-msvc", device = "__CLANG_OFFLOAD_BUNDLE__sycl-spir64";
    const sections = (...names) => names.map(name => `  Name: ${name} (COFF)`).join("\n");
    assertRows([[ host, device ], [ host + "19.33.0", device + "-unknown-unknown" ]], (pair) =>
      assert.deepEqual(windowsHostSections(sections(...pair)), pair));
    assertThrowsEach(windowsHostSections, [
      sections(device, device), sections(host, device, device), sections(host, "__CLANG_OFFLOAD_BUNDLE__other (COFF)"),
      ...[ "19.33", "19..33.0", "19.33.0.bad", "19.33.0.1" ].map(s => sections(host + s, device)),
    ], /Unrecognized/);

    const body = buildNativeWindowsGpu.toString();
    const snap = body.indexOf('nativeSourceInputs(repo, "gpu")'), policyRead = body.indexOf('fs.readFileSync(path.join(repo, "binding.gyp")'), mut = body.indexOf("fs.mkdirSync(output)");
    assert.ok(snap >= 0 && policyRead > snap && mut > policyRead);
    assertRows([ "perSourceFlags =", "windowsGpuDeviceFlags(", "windowsGpuSourceFlags(", "windowsDeviceLinkArgs(" ], (token) =>
      assert.ok(body.indexOf(token) > snap && body.indexOf(token) < mut, token));

    if (![ "linux", "win32" ].includes(process.platform)) { return; }
    const root = tempDir(t, "mom-windows-gpu-assembler-"), bin = mkdir(path.join(root, "bin")), output = path.join(root, "output");
    assert.throws(() => buildNativeWindowsGpu(path.join(root, "missing-sdk.json"), output, { MOM_AOT_BUILD_ONLY: "0" }), /requires MOM_AOT_BUILD_ONLY/);
    assert.ok(!fs.existsSync(output) && !fs.existsSync(path.join(root, "missing-sdk.json")));

    const config = descriptor("dpcpp");
    for (const key of Object.keys(config.tools)) { config.tools[key] = writeFile(path.join(bin, key + exeSuffix), "fixture", { flag: "wx" }); }
    for (const name of helperNames.slice(1)) { writeFile(path.join(bin, name + exeSuffix), "fixture", { flag: "wx" }); }
    config.overlay = writeFile(path.join(root, "overlay.json"), "{}", { flag: "wx" });
    config.cuda = { sdk: path.join(root, "cuda"), nvrtcInclude: path.join(root, "nvrtc"), headers: path.join(root, "nvrtc-headers.inc") };
    for (const f of [ path.join(config.cuda.sdk, "include/cuda.h"), path.join(config.cuda.sdk, "nvvm/libdevice/libdevice.10.bc"), path.join(config.cuda.nvrtcInclude, "nvrtc.h") ]) {
      writeFile(f, "fixture", { flag: "wx" });
    }
    const { headerResources } = require("../scripts/native-jit-headers");
    const requiredHeaders = [ "cuda_runtime.h", "cute/tensor.hpp", "cuda/std/cstdint" ];
    const { source, ...metadata } = headerResources(requiredHeaders.map(name => ({ name, data: Buffer.from("fixture") })));
    writeFile(config.cuda.headers, source);
    writeJson(config.cuda.headers + ".json", { ...metadata, requiredHeaders });
    const descriptorFile = writeJson(path.join(root, "sdk.json"), config);

    for (const [ present, missing ] of [[ "ptxas", /fatbinary/ ], [ "fatbinary", /ptxas/ ]]) {
      const tool = writeFile(path.join(config.cuda.sdk, "bin", present + exeSuffix), "fixture", { flag: "wx" });
      assert.throws(() => buildNativeWindowsGpu(descriptorFile, output, { MOM_AOT_BUILD_ONLY: "1" }), missing);
      assert.equal(fs.existsSync(output), false);
      fs.renameSync(tool, tool + ".unused");
    }
  });
});

const queries = [
  { major: 12, minor: 6, supportedArchs: [ 75, 80, 86, 87, 89, 90 ]},
  { major: 13, minor: 3, supportedArchs: [ 80, 86, 87, 89, 90, 100, 103, 110, 120, 121 ]},
];
const expectedArchs = [ 80, 86, 87, 89, 90, 100, 103, 110, 120, 121 ];

function compilerQueries(root, headers) {
  return queries.map((query) => {
    const inputs = {};
    for (const name of [ "worker", "nvrtc-api", "nvrtc-library", "nvrtc-builtins", "ptx-compiler",
      "compiler-receipt" ]) {
      const file = path.join(root, `nvrtc-${query.major}.${query.minor}`, name + ".bin");
      write(file, `${query.major}.${query.minor}:${name}\n`); inputs[file] = fileHash(file);
    }
    inputs[headers.file] = fileHash(headers.file);
    inputs[headers.file + ".json"] = fileHash(headers.file + ".json");
    return { ...query, inputs };
  });
}

test.describe("Fixed-source CUDA image planner", () => {
  test("uses 12.6 exact legacy images, current modern images, and PTX for every queried SM", () => {
    const plan = planCudaImages(queries);
    for (const arch of expectedArchs) {
      const target = `sm_${arch}`;
      const [ major, minor ] = arch <= 90 ? [ 12, 6 ] : [ 13, 3 ];
      const exact = plan.filter((job) => job.format === "cubin" && job.target === target && job.profile !== "pearl-compact");
      assert.equal(exact.length, 2, target);
      assert.ok(exact.every((job) => job.compiler.major === major && job.compiler.minor === minor),
        `${target} must use NVRTC ${major}.${minor}`);
      const primary = plan.filter((job) => job.format === "ptx" && job.target === `compute_${arch}` && job.role === "primary");
      assert.equal(primary.length, 2);
    }
    const compatibility = plan.filter((job) => job.format === "ptx" && job.role === "compatibility-candidate");
    assert.equal(compatibility.length, 2); assert.ok(compatibility.every((job) => job.target === "compute_80" && job.compiler.major === 12));
    const compact = plan.find((job) => job.profile === "pearl-compact");
    assert.equal(compact?.target, "sm_120a"); assert.equal(compact?.compiler.minor, 3);
    assert.ok(!plan.some((job) => job.target === "sm_75" || job.target === "compute_75"));
  });

  test("diagnostic planning uses only queried architectures and release admission rejects modern-only compilers", (t) => {
    const modern = [{ major: 13, minor: 3, supportedArchs: [ 80, 120, 121 ]}];
    const plan = planCudaImages(modern);
    assert.equal(plan.filter((job) => job.format === "cubin").length, 7);
    assert.equal(plan.filter((job) => job.format === "ptx" && job.role === "primary").length, 6);
    assert.ok(plan.some((job) => job.target === "sm_121" && job.compiler.major === 13));
    assert.ok(!plan.some((job) => job.target === "sm_122" || job.target === "compute_122"));
    assert.equal(plan.find((job) => job.profile === "pearl-compact")?.target, "sm_120a");

    const root = tempDir(t, "mom-cuda-images-");
    const headers = makeHeaderPack(root, path.join(root, "sdk")), compiled = compilerQueries(root, headers);
    const modernOnly = compiled.filter((query) => query.major === 13);
    const modernBundle = artifactsFor(planCudaImages(modernOnly), headers.roots);
    assert.throws(() => generateCudaImageBundle({ repo, compilers: modernOnly, artifacts: modernBundle,
      headerPacks: { "13.3": headers.file }}), /actual NVRTC 12\.6/);
  });

  test("requires real compute_80 support, gates compact on 13.3+, and rejects malformed queries", () => {
    assert.throws(() => planCudaImages([{ major: 13, minor: 3, supportedArchs: [ 120 ]}]), /compute_80/);
    const plan = planCudaImages([{ major: 13, minor: 2, supportedArchs: [ 80, 120 ]}]);
    assert.ok(!plan.some((job) => job.profile === "pearl-compact"));
    assert.throws(() => planCudaImages([{ major: 13, minor: 3, supportedArchs: [ 80, 80 ]}]), /Invalid/);
    assert.throws(() => planCudaImages([ queries[0], queries[0] ]), /Duplicate/);
    assert.throws(() => planCudaImages(Array(17).fill(queries[0])), /bounded/);
  });
});

function bundleFixture(t) {
  const root = tempDir(t, "mom-cuda-images-");
  const headers = makeHeaderPack(root, path.join(root, "sdk")), compilers = compilerQueries(root, headers);
  const plan = planCudaImages(compilers);
  // Each corruption case needs its own buffers and metadata.
  const makeArtifacts = () => artifactsFor(plan, headers.roots);
  const generate = (artifacts = makeArtifacts(), headerPacks = { "12.6": headers.file, "13.3": headers.file }) =>
    generateCudaImageBundle({ repo, compilers, artifacts, headerPacks });
  function artifactFor(format, major) {
    const artifacts = makeArtifacts();
    const image = artifacts.find(({ job }) => job.format === format && (major === undefined || job.compiler.major === major));
    assert.ok(image);
    return { image, generate: () => generate(artifacts) };
  }
  return { root, headers, compilers, makeArtifacts, generate, artifactFor };
}

test.describe("Generated CUDA image registry and admission", () => {
  const bundleTest = fixtureTests({}, bundleFixture);
  bundleTest("verifies true PTX/ELF exports, compiler provenance, source binding, and resource roles", ({ headers, generate }) => {
    const result = generate();
    assert.match(result.source, /static std::string_view embedded_resource/);
    assert.match(result.source, /static constexpr mom::cuda_images::CudaImageRow kCudaImageRows\[\]/);
    assert.match(result.source, /Maintained source inputs SHA-256/);
    assertMatches(result.source, [ /\{"pearl-rank128", 80, false, true,/, /\{"pearl-rank128", 80, false, false,/ ]);
    assert.equal(result.manifest.format, "mom-cuda-images-v1");
    assert.deepEqual(Object.keys(result.manifest.headerPacks).sort(), [ "12.6", "13.3" ]);
    const baselineHeaders = result.manifest.headerPacks["12.6"];
    assert.ok(baselineHeaders);
    assert.equal(baselineHeaders.manifest["sourceSha256"], fileHash(headers.file));
    assert.ok(result.manifest.resourceBytes < (64 << 20));
    const legacyPtx = result.manifest.images.find((image) => image.profile === "pearl-rank128" &&
      image.target === "compute_80" && image.compiler.major === 12);
    const currentPtx = result.manifest.images.find((image) => image.profile === "pearl-rank128" &&
      image.target === "compute_80" && image.role === "primary");
    assert.equal(legacyPtx?.ptxVersion, "8.5"); assert.equal(legacyPtx?.compatibility, true); assert.equal(legacyPtx?.embedded, true);
    assert.equal(currentPtx?.ptxVersion, "9.3"); assert.equal(currentPtx?.compiler.major, 13);
    assertRows(expectedArchs, (arch) =>
      assert.ok(result.manifest.images.some((image) => image.profile === "pearl-rank128" && image.target === `compute_${arch}` && image.role === "primary")));
    assert.ok(result.manifest.images.some((image) => image.profile === "pearl-compact" && image.target === "sm_120a" && image.compiler.major === 13));
    assert.ok(result.manifest.compilers.every((compiler) => Object.keys(compiler.inputs).length >= 8));
    assert.ok(result.manifest.images.every((image) =>
      Array.isArray(image.options) && image.options.includes(`--include-path=${headers.roots[0]}`)));
    assert.equal(result.manifest.sourceSha256, sha256(result.source));
  });

  test("CUDA string resources round-trip every byte and embedded/trailing NUL through C++", {
    skip: process.platform === "win32" ? "requires a host C++ compiler" : false,
  }, (t) => {
    const { root, makeArtifacts, generate } = bundleFixture(t);
    const artifacts = makeArtifacts();
    const payload = Buffer.from([ ...Array.from({ length: 256 }, (_, byte) => byte), 0x41, 0, 0x42, 0 ]);
    const artifact = artifacts.find(({ job }) => job.profile === "pearl-rank128" && job.target === "sm_80" && job.format === "cubin");
    assert.ok(artifact);
    const prefixBytes = artifact.data.length;
    artifact.data = Buffer.concat([ artifact.data, payload ]);
    artifact.metadata.outputBytes = artifact.data.length;
    const bundle = generate(artifacts);
    // Numeric byte initializers exceed the bounded compiler's memory on the real image set.
    assert.match(bundle.source, /alignas\(16\) static constexpr char resource_\d+\[\] =\n {4}"/);
    assert.doesNotMatch(bundle.source, /static (?:const|constexpr) unsigned char/);
    const record = bundle.manifest.images.find((image) => image.profile === "pearl-rank128" && image.target === "sm_80" && image.format === "cubin");
    assert.ok(record && record.resource);
    const registry = [
      '#include "cuda-images.h"', bundle.source,
      'extern "C" const char* fixture_resource(const char* name, std::size_t* size) {',
      "  const auto bytes = embedded_resource(name); *size = bytes.size();",
      "  (void)kCudaImageRows; return bytes.data();",
      "}",
    ].join("\n");
    const program = [
      "#include <cstddef>",
      'extern "C" const char* fixture_resource(const char*, std::size_t*);',
      "int main() {",
      "  std::size_t size = 0;",
      `  const auto bytes = fixture_resource(${JSON.stringify(record.resource)}, &size);`,
      `  if (!bytes || size != ${prefixBytes + payload.length}) return 1;`,
      `  for (std::size_t i = 0; i < 256; ++i) if (static_cast<std::size_t>(static_cast<unsigned char>(bytes[${prefixBytes} + i])) != i) return 2;`,
      `  if (bytes[${prefixBytes + 256}] != 65 || bytes[${prefixBytes + 257}] != 0 || bytes[${prefixBytes + 258}] != 66 || bytes[${prefixBytes + 259}] != 0) return 3;`,
      '  fixture_resource("unknown-resource", &size); if (size != 0) return 4;',
      "  return 0;",
      "}",
    ].join("\n");
    const sourceFile = path.join(root, "cuda-resource-roundtrip.cpp"), registryFile = path.join(root, "cuda-resource-registry.cpp"), executable = path.join(root, "cuda-resource-roundtrip");
    write(sourceFile, program); write(registryFile, registry);
    buildCpp(executable, [ "-I", path.join(repo, "sycl"), registryFile, sourceFile ],
      { flags: [ "-std=c++20", "-O0", ...cppWarnings ], timeout: 120000 });
    expectRun(executable, [], { timeout: 10000 });
  });

  bundleTest("rejects option drift, incomplete outputs, missing packs, and changed compiler inputs",
    ({ root, headers, compilers, makeArtifacts, generate }) => {
      const artifacts = makeArtifacts();
      const first = artifacts[0];
      assert.ok(first);
      first.metadata.options.push("--use_fast_math");
      assert.throws(() => generate(artifacts), /options/);
      assert.throws(() => generate(makeArtifacts().slice(1)), /cover/);
      assert.throws(() => generate(makeArtifacts(), { "12.6": path.join(root, "absent.inc"), "13.3": headers.file }), /ENOENT/);
      const changed = compilers[0]?.inputs;
      assert.ok(changed);
      const firstFile = Object.keys(changed || {})[0];
      assert.ok(firstFile);
      fs.appendFileSync(firstFile, "changed\n");
      assert.throws(() => generate(), /changed during CUDA image generation/);
    });

  bundleTest("rejects PTX with a false target and non-CUDA ELF CUBINs", ({ artifactFor }) => {
    const badPtx = artifactFor("ptx");
    const ptxTarget = badPtx.image.data.indexOf(Buffer.from("sm_80"));
    assert.notEqual(ptxTarget, -1);
    badPtx.image.data[ptxTarget + 4] = "1".charCodeAt(0);
    assert.throws(badPtx.generate, /PTX target/);

    const badCubin = artifactFor("cubin");
    badCubin.image.data.writeUInt16LE(0, 18);
    assert.throws(badCubin.generate, /ELF64 little-endian EM_CUDA/);

    const { image, generate } = artifactFor("ptx", 12);
    image.data = ptx(image.job.target, image.metadata.exports, "9.3");
    image.metadata.ptxVersion = "9.3";
    image.metadata.outputBytes = image.data.length;
    assert.throws(generate, /12\.6 PTX.*8\.5/);
  });

  bundleTest("CUBIN NOBITS storage needs no file bytes, while file-backed sections stay bounded", ({ artifactFor }) => {
    const { image, generate } = artifactFor("cubin");
    image.data = cubin(image.metadata.exports, true);
    image.metadata.outputBytes = image.data.length;
    assert.doesNotThrow(generate);
    // The same out-of-file extent is invalid if it claims to occupy file storage.
    image.data.writeUInt32LE(1, 64 + 4 * 64 + 4);
    assert.throws(generate, /section data exceeds its bounds/);
  });

  bundleTest("admits a sidecar cross-host without opening producer compiler or SDK paths", ({ root, headers, compilers, generate }) => {
    const bundle = generate();
    const inc = path.join(root, "cuda-images.inc");
    write(inc, bundle.source); write(inc + ".json", JSON.stringify(bundle.manifest, null, 2) + "\n");
    for (const compiler of compilers) {
      for (const file of Object.keys(compiler.inputs || {})) { if (file !== headers.file && file !== headers.file + ".json") { fs.unlinkSync(file); } }
    }
    fs.unlinkSync(headers.file); fs.unlinkSync(headers.file + ".json");
    const admitted = cudaImageInputs(inc);
    assert.deepEqual(Object.keys(admitted.files).sort(), [ inc, inc + ".json" ].sort());
    assert.equal(admitted.manifest["sourceSha256"], fileHash(inc));
    fs.appendFileSync(inc, "// changed\n");
    assert.throws(() => cudaImageInputs(inc), /Incomplete or changed/);
  });

  bundleTest("consumer admission preserves every exact image, PTX target, and compatibility role", ({ root, generate }) => {
    const bundle = generate();
    function rejectChange(name, target, mutate, role) {
      const changed = structuredClone(bundle.manifest), image = changed.images.find(entry =>
        entry.profile === "pearl-rank128" && entry.target === target && (!role || entry.role === role));
      assert.ok(image);
      mutate(image, changed);
      const inc = path.join(root, name + ".inc");
      write(inc, bundle.source); write(inc + ".json", JSON.stringify(changed));
      assert.throws(() => cudaImageInputs(inc), /sidecar entry/);
    }
    for (const target of [ "compute_100", "sm_80" ]) {
      rejectChange(target, target, (image, changed) => {
        changed.resourceBytes -= image.bytes;
        image.embedded = false; image.resource = null;
      });
    }
    rejectChange("wrong-role", "compute_90", image => {
      assert.ok(image.resource);
      image.compatibility = true;
      image.resource = image.resource.replace("-primary-", "-compatibility-");
    }, "primary");
  });

  bundleTest("refuses malformed sidecars, stale maintained sources, and symlinked outputs", ({ root, generate }) => {
    const inc = path.join(root, "cuda-images.inc");
    write(inc, "generated\n"); write(inc + ".json", JSON.stringify({ format: "wrong" }));
    assert.throws(() => cudaImageInputs(inc), /Incomplete or changed/);
    const link = path.join(root, "link.inc"); fs.symlinkSync(inc, link);
    assert.throws(() => cudaImageInputs(link), /regular files/);
    assert.throws(() => cudaImageInputs("relative.inc"), /absolute/);

    const bundle = generate();
    for (const file of [ "sycl/pearlhash/cuda-kernel.inc", "sycl/pearlhash/cuda-common.inc" ]) {
      const stale = path.join(root, path.basename(file));
      write(stale, bundle.source);
      assert.equal(bundle.manifest.sources[file], fileHash(path.join(repo, file)));
      const sources = { ...bundle.manifest.sources, [file]: "0".repeat(64) };
      write(stale + ".json", JSON.stringify({ ...bundle.manifest, sources }));
      assert.throws(() => cudaImageInputs(stale), /Incomplete or changed/);
    }
  });
});

test.describe("CUDA registry compile cache contract", () => {
  test("worker source uses only public NVRTC APIs, filesystem roots, and maintained kernel literals", () => {
    const worker = read("scripts/native-cuda-images.cpp");
    assertRows([ "../sycl/pearlhash/cuda-kernel.inc", "../sycl/pearlhash/cuda-compact-kernel.inc" ], (include) =>
      assert.ok(worker.includes(include)));
    for (const api of [ "nvrtcVersion", "nvrtcGetNumSupportedArchs", "nvrtcGetSupportedArchs", "nvrtcCreateProgram",
      "nvrtcCompileProgram", "nvrtcGetPTX", "nvrtcGetCUBIN" ]) { assert.ok(worker.includes(api), api); }
    assert.doesNotMatch(worker, /\b(?:cuInit|cuModuleLoad|cudaGetDevice|cudaSetDevice)\s*\(/);
    assertMatches(worker, [
      /--include-path=/, /--include <absolute-directory>/, /--use_fast_math/, /-DDIRECT_RANK_STRIDE=1/,
    ]);
  });
});

/** Create a fake public-API worker with optional deterministic failures, caps and mutation hooks. */
function recipe(root, compiler, mode = {}) {
  if (process.platform === "win32") { throw new Error("The fake native-worker fixture uses POSIX shebang execution"); }
  const sdk = path.join(root, `sdk-${compiler.major}.${compiler.minor}`);
  const headerPack = makeHeaderPack(path.join(sdk, "headers")).file;
  const inputFiles = [];
  for (const name of [ "nvrtc.h", "libnvrtc.so", "libnvrtc-builtins.so", "libnvptxcompiler.so", "libdevice.10.bc" ]) {
    const file = path.join(sdk, name); write(file, `${compiler.major}.${compiler.minor}:${name}\n`); inputFiles.push(file);
  }
  const template = path.join(sdk, "worker-template.js"), shim = path.join(sdk, "fake-cxx.js");
  const workerSource = [
    "#!/usr/bin/env node", '"use strict";',
    'const fs=require("node:fs"),path=require("node:path");',
    `const compiler=${JSON.stringify(compiler)}, failTargets=new Set(${JSON.stringify(mode.failTargets || [])});`,
    `const mutateTarget=${JSON.stringify(mode.mutateTarget || "")}, mutateFile=${JSON.stringify(mode.mutateFile || "")};`,
    `const oversizeTarget=${JSON.stringify(mode.oversizeTarget || "")}, hangQuery=${Boolean(mode.hangQuery)}, flatQuery=${Boolean(mode.flatQuery)};`,
    `const exportsByProfile=${JSON.stringify(exportsByProfile)};`,
    cubin.toString(), ptx.toString(), cudaArtifact.toString(),
    "const args=process.argv.slice(2);",
    'if(args.length===1&&args[0]==="--query"){if(hangQuery){setInterval(()=>{},60000);}else{const report=flatQuery?{status:"ok",...compiler}:{status:"ok",nvrtc:{major:compiler.major,minor:compiler.minor},supportedArchs:compiler.supportedArchs};process.stdout.write(JSON.stringify(report)+"\\n");process.exit(0);}}',
    'if(args.length!==1||args[0]!=="--query"){',
    "const [profile,target,format,output]=args,includeRoots=[];",
    'for(let i=4;i<args.length;i++){if(args[i]!=="--include"||!args[i+1]){process.stderr.write("bad repeated include args\\n");process.exit(4);}includeRoots.push(args[++i]);}',
    'const names=exportsByProfile[profile];if(!names){process.stderr.write("unknown profile\\n");process.exit(5);}',
    'if(failTargets.has(target)){process.stderr.write("fixture failure "+target+"\\n");process.exit(13);}',
    'if(target===mutateTarget&&mutateFile){fs.appendFileSync(mutateFile,"changed\\n");}',
    'const { data, metadata } = cudaArtifact({ compiler, profile, target, format }, includeRoots, names, "// fixture");',
    "if (target === oversizeTarget) {",
    '  const fd = fs.openSync(output, "wx");',
    "  fs.ftruncateSync(fd, 67108865);",
    "  fs.closeSync(fd);",
    '} else { fs.writeFileSync(output, data, { flag: "wx" }); }',
    "metadata.outputBytes = fs.statSync(output).size;",
    'process.stdout.write(JSON.stringify(metadata)+"\\n");',
    "}",
  ].join("\n");
  write(template, workerSource, 0o700);
  const shimSource = [
    "#!/usr/bin/env node", '"use strict";', 'const fs=require("node:fs");',
    'const args=process.argv.slice(2),at=args.indexOf("-o");if(at<0||!args[at+1])process.exit(8);',
    `fs.copyFileSync(${JSON.stringify(template)},args[at+1]);fs.chmodSync(args[at+1],0o700);`,
  ].join("\n");
  write(shim, shimSource, 0o700);
  return { headerPack, worker: { command: shim, args: [ "-std=c++20", "{source}", "-o", "{output}" ],
    inputs: fileHashes([ template, ...inputFiles ]) }};
}

const baselineCompiler = { major: 12, minor: 6, supportedArchs: [ 80, 86, 90 ]};
const currentCompiler = { major: 13, minor: 3, supportedArchs: [ 80, 86, 90, 100, 120 ]};

const workerTest = fixtureTests({ skip: process.platform === "win32" }, t => tempDir(t, "mom-cuda-image-build-"));

function buildConfig(root, mode, versions = [ baselineCompiler, currentCompiler ]) {
  const compilers = versions.map(compiler => recipe(root, compiler, mode));
  return { repo, output: path.join(root, "bundle"), compilers };
}

test.describe("Build-only native CUDA image bundle", () => {
  test("validates trusted explicit recipes before creating output", (t) => {
    const root = tempDir(t, "mom-cuda-image-build-"), config = { repo, output: path.join(root, "bundle"), compilers: [{
      headerPack: path.join(root, "sdk-headers.inc"), worker: { command: path.join(root, "icpx"),
        args: [ "-std=c++20", "{source}", "-o", "{output}" ], inputs: { [path.join(root, "libnvrtc.so")]: "0".repeat(64) }}}],
    };
    assert.throws(() => validateConfig({ ...config, output: "relative" }), /absolute/);
    assert.throws(() => validateConfig({ ...config, compilers: []}), /1–16/);
    assert.throws(() => validateConfig({ ...config, compilers: [{ ...config.compilers[0], worker: { ...config.compilers[0]?.worker,
      args: [ "{source}", "-o", "{output}" ]}}]}), /C\+\+20/);
    assert.ok(!fs.existsSync(config.output));
  });

  function rejectedBuild(config, pattern, evidence = []) {
    assert.throws(() => buildCudaImages(config), pattern);
    assert.ok(!fs.existsSync(path.join(config.output, "cuda-images.inc")));
    for (const file of evidence) { assert.ok(fs.existsSync(path.join(config.output, file)), file); }
  }

  workerTest("modern-only query cannot create a release bundle without the 12.6 compatibility baseline", root => {
    rejectedBuild(buildConfig(root, {}, [ currentCompiler ]), /actual NVRTC 12\.6 compute_80/, [ "compiler-00/query.log" ]);
  });

  workerTest("query admission accepts only the worker's nested public NVRTC record", root => {
    rejectedBuild(buildConfig(root, { flatQuery: true }, [ currentCompiler ]), /valid public compiler query/, [ "compiler-00/query.log" ]);
  });

  workerTest("fake 12.6/13.3 workers query the public API, compile the entire bounded plan, and preserve provenance", root => {
    const config = buildConfig(root);
    const result = buildCudaImages(config), admitted = cudaImageInputs(result.include, repo);
    const manifest = admitted.manifest;
    assert.equal(result.include, path.join(config.output, "cuda-images.inc"));
    assert.equal(result.sidecar, path.join(config.output, "cuda-images.inc.json"));
    assert.equal(manifest.images.length, 23);
    assert.ok(manifest.images.some((image) => image.profile === "pearl-rank128" && image.target === "compute_80" &&
    image.compiler.major === 12 && image.ptxVersion === "8.5" && image.compatibility));
    assert.ok(manifest.images.some((image) => image.profile === "pearl-rank128" && image.target === "sm_100" && image.compiler.major === 13));
    assert.ok(manifest.images.some((image) => image.profile === "pearl-compact" && image.target === "sm_120a"));
    for (const compiler of manifest.compilers) {
      assert.ok(Object.keys(compiler.inputs).some((file) => file.endsWith("native-cuda-images")));
      assert.ok(Object.keys(compiler.inputs).some((file) => file.endsWith("recipe.json")));
      assert.ok(Object.keys(compiler.inputs).some((file) => file.endsWith("libnvrtc-builtins.so")));
    }
    assert.ok(fs.existsSync(path.join(config.output, "compiler-00", "query.log")));
    assert.ok(fs.existsSync(path.join(config.output, "compiler-01", "recipe.json")));
    assert.ok(fs.existsSync(path.join(config.output, "result.json")));
    const oldHash = fileHash(result.include);
    assert.throws(() => buildCudaImages(config), /already exists/);
    assert.equal(fileHash(result.include), oldHash);
  });

  workerTest("canonicalizes a compiler alias for both execution and provenance", root => {
    const config = buildConfig(root);
    const recipe = config.compilers[0];
    assert.ok(recipe);
    const alias = path.join(root, "compiler-alias");
    fs.symlinkSync(recipe.worker.command, alias);
    recipe.worker.command = alias;

    buildCudaImages(config);
    const resolved = fs.realpathSync(alias);
    const record = readJson(path.join(config.output, "compiler-00", "recipe.json"));
    const buildCommand = readJson(path.join(config.output, "compiler-00", "build.command.json"));
    assert.equal(record.command, resolved);
    assert.equal(buildCommand.command, resolved);
    assert.equal(record.inputs[resolved], fileHash(resolved));
  });

  workerTest("ordinary image failures are collected across the plan and preserve worker evidence", root => {
    const config = buildConfig(root, { failTargets: [ "sm_86", "compute_100" ]});
    rejectedBuild(config, /CUDA image compilation failed[\s\S]*sm_86[\s\S]*compute_100/,
      [ "failures.json", "compiler-01/image-0007.command.json" ]);
  });

  workerTest("input drift and image-size caps fail closed without publishing a bundle", (root, t) => {
    const mutateFile = path.join(root, "sdk-13.3", "libnvrtc.so");
    rejectedBuild(buildConfig(root, { mutateTarget: "compute_100", mutateFile }), /changed during CUDA image production/);

    const config = buildConfig(tempDir(t, "mom-cuda-image-build-"), { oversizeTarget: "sm_80" });
    rejectedBuild(config, /64 MiB image data bound/);
    assert.equal(fs.statSync(path.join(config.output, "compiler-00", "images", "0000.cubin")).size, 67108865);
  });

  workerTest("unresolved worker timeout stops later launches but leaves command and log evidence", root => {
    const config = { ...buildConfig(root, { hangQuery: true }), timeoutMs: 1000 };
    rejectedBuild(config, /Unresolved CUDA worker lifecycle/, [ "compiler-00/query.command.json", "compiler-00/query.log" ]);
    assert.ok(!fs.existsSync(path.join(config.output, "compiler-01")));
  });
});
