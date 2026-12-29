"use strict";

const { test, assert, fs, path, assertFields, fixtureTests, mkdir, plainTempDir, readJson, writeFile, assertAbsent,
  assertRows, assertThrowsEach, mockEnv, writeArchive, writeFiles, testRows, describe, repo: repo_2, withEnv,
  writeJson, assertIncludes, testCases, testRejections, spawnSync, fixtureTest, assertRejectsEach, assertProperties,
  sha256, tempDir, fileHashes, editJson, writeFile: write, sha256: sha } = require("./common/host-test");
const { fakeSupportTools: supportTools, scopedLaunch, toolsFixture, compilerTools, localFixture, assertScopeFirst,
  controllerSupport: supportFixture, localBuildId: id } = require("./common/local-native-windows");
const local = require("../scripts/build-local-native-sdk");
const dpcpp = require("../scripts/build-local-native-dpcpp-sdk");
const rocm = require("../scripts/build-local-native-rocm-sdk");
const { fileHash: fileHash_2 } = require("../scripts/build-source-inputs");
const { publishLocalDistribution, launchLocalNativeRelease,
  runLocalNativeRelease } = require("../scripts/build-local-native-command");
const command = require("../scripts/build-local-native-windows-command");
const local_1 = require("../scripts/build-local-native-windows-support");

const { localRocmSdkPaths, localRocmSdkContextFromWorkspace, localRocmSdkContext, localRocmBuildState,
  localRocmHostState, localRocmTools, localRocmHostInputs, auditLocalRocmSdkInputs, buildLocalRocmHost,
  runLocalRocmSdkChild, buildLocalLinuxRocmSdk, main } = rocm;
const cuda = require("../scripts/build-local-native-cuda-images");
const acpp = require("../scripts/build-local-native-acpp-sdk");
const nativeRelease = require("../scripts/build-native-release");
const { noticeInput } = require("../scripts/build-release");
const { dependencyPins, reviewedBuildNode } = require("../scripts/check-native-notices");
const { fileHash } = require("../scripts/build-source-inputs");
const { preflightLocalLinuxSdk, buildLocalNativePrerequisites, buildLocalLinuxSdk,
  writeOrVerifyDescriptor } = require("../scripts/build-local-native-linux-sdk");
const nativeCi = require("../scripts/native-ci-linux-rocm");

const repo = fs.realpathSync(path.resolve(__dirname, ".."));
const noticeFile = path.join(repo, "THIRD-PARTY-NOTICES.txt");
const fixtureNoticeReview = () => ({
  version: 1, notice: { bytes: fs.statSync(noticeFile).size, sha256: fileHash(noticeFile) },
  redistributionEvidence: {}, dependencies: dependencyPins(),
});
const fixture = t => {
  const root = plainTempDir(t, "mom-local-linux-sdk-");
  return { root, workspace: path.join(root, "native-sdk") };
};
const fakeTools = () => toolsFixture("/usr/bin", "/opt/intel/oneapi/compiler/2026.2/bin");
const fakeSupportTools = () => supportTools(fakeTools());
const ready = (tools = fakeTools()) => ({
  environment: { ...process.env, MOM_AOT_BUILD_ONLY: "1" }, tools, supportTools: fakeSupportTools(),
  installedRoots: { dpcpp: "/opt/dpcpp", cuda: "/usr/local/cuda-12.9" },
  linker: "/opt/intel/oneapi/compiler/2026.2/lib/ld.lld", noticeReview: fixtureNoticeReview(),
});
const keepEnvironment = (_root, environment) => environment;

function graphBuilders(workspace) {
  const paths = local.supportPaths(workspace), dpcppPaths = dpcpp.localDpcppSdkPaths(workspace),
    imagePaths = cuda.localCudaImagePaths(workspace), acppPaths = acpp.localAcppSdkPaths(workspace), order = [];
  const checkWs = (name, actual) => { order.push(name); assert.equal(actual, workspace); };
  const builders = {
    source(options) {
      checkWs("source", options?.workspace);
      return {
        workspace, compilerFetch: paths.compilerFetch, compilerSources: paths.compilerSources,
        buildInputs: paths.buildInputs, llvmSdk: paths.llvmSdk, sourcesReused: false, llvmReused: false,
        llvmResumed: false, jobs: 2, memoryMax: 4 * 1024 ** 3,
      };
    },
    compilerInputs(src) {
      checkWs("compiler-inputs", src.workspace);
      return {
        workspace, dpcppRoot: path.join(paths.dpcppCudaRoot, "dpcpp"),
        cudaRoot: path.join(paths.dpcppCudaRoot, "cuda"), manifest: path.join(paths.dpcppCudaRoot, "inputs.json"), reused: false,
      };
    },
    support(src) {
      checkWs("support", src.workspace);
      return {
        workspace, hermesSdk: paths.hermesSdk, ioSdk: paths.ioSdk, opensslSdk: paths.opensslSdk,
        zstdSdk: paths.zstdSdk, openmpSdk: paths.openmpSdk, linuxSources: paths.linuxSources,
        reused: { hermes: false, io: false, openssl: false, zstd: false, openmp: false },
      };
    },
    dpcppSdk(ctx) {
      checkWs("dpcpp-sdk", ctx.source.workspace);
      const selected = dpcpp.localDpcppSdkContext(ctx);
      assert.deepEqual(selected.paths, dpcppPaths);
      return {
        workspace, staticDpcppSdk: dpcppPaths.staticOutput, staticComponent: dpcppPaths.staticComponent,
        reused: false, buildOnly: true, executed: false, publicationQualified: false,
      };
    },
    rocmSdk(ctx) {
      const selected = rocm.localRocmSdkContext(ctx);
      checkWs("rocm-sdk", selected.workspace);
      return rocm.rocmSdkResult(selected, { reusedSources: false, reusedComgr: false, reusedHost: false });
    },
    cudaImages(ws) {
      checkWs("cuda-images", ws);
      return { workspace, handoffRoot: imagePaths.handoffRoot, image: path.join(imagePaths.handoffRoot, "cuda-images.inc") };
    },
    acppSdk(ctx) {
      checkWs("acpp-sdk", ctx.paths.workspace);
      return {
        workspace, sources: acppPaths.preparedCheckout, sdk: acppPaths.sdk,
        reused: { sources: false, prepared: false, sdk: false }, buildOnly: true, executed: false, publicationQualified: false,
      };
    },
  };
  return { order, builders };
}

function pythonFilesystem(calls, exists) {
  return {
    statSync(file) {
      if (file !== "/usr/bin/python3.12") { calls.push("tool-stat " + file); return { isFile: () => true }; }
      calls.push("python-stat");
      if (!exists) { throw new Error("missing fixture Python"); }
      return { isFile: () => true };
    },
    accessSync(file, mode) {
      if (file !== "/usr/bin/python3.12") { calls.push("tool-access " + file); return; }
      calls.push("python-access");
      assert.equal(mode, fs.constants.X_OK);
    },
  };
}

const sdkTest = fixtureTests({}, fixture);

test.describe("Local Linux SDK frontdoor", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  sdkTest("preflights small read-only host prerequisites and stops before workspace creation on missing CUDA or Python", f => {
    const installedRoots = { dpcpp: mkdir(path.join(f.root, "dpcpp")), cuda: mkdir(path.join(f.root, "cuda")) };
    const calls = [], tools = fakeTools();
    const selected = preflightLocalLinuxSdk({
      nodeVersion: reviewedBuildNode(), environment: { PATH: "/usr/bin" }, tools, supportTools: fakeSupportTools(), installedRoots,
      pythonFilesystem: pythonFilesystem(calls, true),
      linker: "/opt/intel/oneapi/compiler/2026.2/lib/ld.lld",
      checkNotices() { calls.push("notices"); return fixtureNoticeReview(); },
    });
    assert.deepEqual(calls, [
      "python-stat", "python-access", "tool-stat /usr/bin/dpkg-deb", "tool-access /usr/bin/dpkg-deb",
      "tool-stat /usr/bin/meson", "tool-access /usr/bin/meson", "notices",
    ]);
    assert.deepEqual(selected.installedRoots, installedRoots);
    assert.equal(selected.tools, tools);
    assert.equal(fs.existsSync(f.workspace), false);

    let later = false, workspaceResolved = false, sourceStarted = false;
    const preflight = {
      nodeVersion: reviewedBuildNode(), resolveTools: fakeTools, resolveSupportTools: fakeSupportTools,
      checkNotices() { later = true; return fixtureNoticeReview(); },
      defaultWorkspace() { workspaceResolved = true; return f.workspace; },
    };
    assert.throws(() => buildLocalLinuxSdk({}, {
      ...preflight, installedRoots: { ...installedRoots, cuda: path.join(f.root, "missing-cuda") },
    }), /CUDA .*inputs are missing/);
    assert.equal(later || workspaceResolved || fs.existsSync(f.workspace), false);

    const pyCalls = [];
    assert.throws(() => buildLocalLinuxSdk({}, {
      ...preflight, installedRoots, pythonFilesystem: pythonFilesystem(pyCalls, false),
      linker: "/opt/intel/oneapi/compiler/2026.2/lib/ld.lld",
      builders: { source() { sourceStarted = true; throw new Error("LLVM source builder must not run"); } },
    }), /Pinned ROCm host Python 3\.12 is missing or not executable/);
    assert.deepEqual(pyCalls, [ "python-stat" ]);
    assert.equal(later || workspaceResolved || sourceStarted || fs.existsSync(f.workspace), false);
  });

  sdkTest("Windows prerequisites reuse the same producers without building the Linux static DPC++ SDK", f => {
    const graph = graphBuilders(f.workspace), tools = fakeTools();
    const result = buildLocalNativePrerequisites({ workspace: f.workspace }, {
      ensureSysroot: keepEnvironment, preflight: () => ready(tools), preflightRocmHost: () => undefined, builders: graph.builders,
    });
    assert.deepEqual(graph.order, [ "source", "compiler-inputs", "support", "rocm-sdk", "cuda-images", "acpp-sdk" ]);
    assert.equal(result.source.llvmSdk, path.join(f.workspace, "llvm21"));
    assert.equal(result.dpcppSdk, undefined);
    assert.deepEqual(result.tools, tools);
    assert.equal(fs.existsSync(path.join(f.workspace, "native-linux-sdk.json")), false);
    assert.throws(() => buildLocalNativePrerequisites({ linuxDpcpp: "yes" }, {
      preflight() { assert.fail("invalid stage selection reached SDK preflight"); },
    }), /must be boolean/);
  });

  sdkTest("calls the producer graph in dependency order and admits a source-composed descriptor", (f, t) => {
    const graph = graphBuilders(f.workspace), tools = fakeTools(), { order } = graph;
    const launch = scopedLaunch(t, false, tools.systemdRun, "Local static DPC++ SDK build-only slice",
      "build-local-native-dpcpp-sdk.js", [ "--local-dpcpp-sdk", f.workspace, tools.cmake, tools.ninja, tools.cc, tools.cxx ]);
    graph.builders.dpcppSdk = (ctx, dependencies) => {
      order.push("dpcpp-sdk");
      return dpcpp.buildLocalLinuxDpcppSdk(ctx, dependencies);
    };
    const result = buildLocalLinuxSdk({}, {
      preflight() { order.push("preflight"); return { ...ready(tools), environment: launch.environment }; },
      run: launch.run,
      ensureSysroot(root, env) { order.push("sysroot"); assert.equal(root, f.workspace); return env; },
      defaultWorkspace() { order.push("workspace"); return f.workspace; },
      preflightRocmHost(ctx, selectedTools) {
        order.push("rocm-host-preflight");
        assert.equal(ctx.workspace, f.workspace);
        assert.deepEqual(selectedTools, { cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake });
      },
      builders: graph.builders, checkNotices: fixtureNoticeReview,
      admitConfig(cfg, selectedRepo) { order.push("config-admission"); return nativeRelease.nativeSdkConfig(cfg, selectedRepo); },
      admitLinkInputs(sdk) { order.push("link-input-admission"); assert.ok(sdk.sdkSources?.acpp); return { links: [], libraries: [], sdkObjects: [], hashes: {}}; },
    });
    launch.verify();
    assert.deepEqual(order, [
      "preflight", "workspace", "sysroot", "source", "rocm-host-preflight", "compiler-inputs", "support",
      "dpcpp-sdk", "rocm-sdk", "cuda-images", "acpp-sdk", "config-admission", "link-input-admission",
    ]);
    assertFields(result, { workspace: f.workspace, configFile: path.join(f.workspace, "native-linux-sdk.json") });
    assert.equal(result.sdkPaths.llvm, path.join(f.workspace, "llvm21/sdk"));
    assert.equal(result.sdkPaths.rocmRuntime, path.join(f.workspace, "rocm-host-sdk/runtime/sdk"));
    const config = readJson(result.configFile);
    assert.equal(result.sdkPaths.staticDpcpp, path.join(f.workspace, "static-dpcpp-sdk"));
    assert.equal(result.sdkPaths.staticDpcppComponent, result.sdkPaths.staticDpcpp + ".component");
    assert.equal(config.sdk.dpcppComponent, result.sdkPaths.staticDpcppComponent);
    assert.deepEqual(config.gpu.dpcpp.args,
      [ path.join(f.workspace, "dpcpp-cuda-inputs/dpcpp"), path.join(f.workspace, "dpcpp-cuda-inputs/cuda") ]);
    assert.equal(config.sdkSources.cudaImages, path.join(f.workspace, "cuda-images-handoff/cuda-images.inc"));
    assert.equal(config.sdkSources.rocm, path.join(f.workspace, "rocm-host-sdk/runtime/result.json"));
    assert.deepEqual(config.notices, { path: noticeFile, sha256: fileHash(noticeFile) });
    assert.doesNotThrow(() => noticeInput(config.notices));
    assert.deepEqual(result.notices, config.notices);
    assertFields(result, { buildOnly: true, executed: false, publicationQualified: false });
  });

  sdkTest("rejects a redirected static component before any downstream build or descriptor write", f => {
    const graph = graphBuilders(f.workspace), build = graph.builders.dpcppSdk;
    graph.builders.dpcppSdk = ctx => ({ ...build(ctx), staticComponent: path.join(f.root, "unadmitted.component") });
    assert.throws(() => buildLocalLinuxSdk({ workspace: f.workspace }, {
      ensureSysroot: keepEnvironment, preflight: () => ready(), preflightRocmHost: () => undefined, builders: graph.builders,
    }), /DPC\+\+.*component/i);
    assert.deepEqual(graph.order, [ "source", "compiler-inputs", "support", "dpcpp-sdk" ]);
    assert.equal(fs.existsSync(path.join(f.workspace, "native-linux-sdk.json")), false);
  });

  sdkTest("stops on stage or descriptor admission failures and preserves changed descriptors", (f1, t) => {
    const g1 = graphBuilders(f1.workspace);
    g1.builders.dpcppSdk = () => { g1.order.push("dpcpp-sdk"); throw new Error("fixture runtime failure"); };
    assert.throws(() => buildLocalLinuxSdk({}, {
      ensureSysroot: keepEnvironment, preflight: () => ready(), defaultWorkspace: () => f1.workspace,
      preflightRocmHost() { g1.order.push("rocm-host-preflight"); }, builders: g1.builders,
    }), /fixture runtime failure/);
    assert.deepEqual(g1.order, [ "source", "rocm-host-preflight", "compiler-inputs", "support", "dpcpp-sdk" ]);
    assert.equal(fs.existsSync(path.join(f1.workspace, "native-linux-sdk.json")), false);

    const f2 = fixture(t), g2 = graphBuilders(f2.workspace);
    let linked = false;
    assert.throws(() => buildLocalLinuxSdk({}, {
      ensureSysroot: keepEnvironment, preflight: () => ready(), defaultWorkspace: () => f2.workspace,
      preflightRocmHost: () => undefined, builders: g2.builders, checkNotices: fixtureNoticeReview,
      admitConfig() { throw new Error("invalid maintained release schema"); },
      admitLinkInputs() { linked = true; return { links: [], libraries: [], sdkObjects: [], hashes: {}}; },
    }), /invalid maintained release schema/);
    assert.equal(linked || fs.existsSync(path.join(f2.workspace, "native-linux-sdk.json")), false);

    const file = path.join(f2.root, "descriptor.json");
    writeOrVerifyDescriptor(file, { version: 1 });
    assert.doesNotThrow(() => writeOrVerifyDescriptor(file, { version: 1 }));
    writeFile(file, '{"version":2}\n');
    assert.throws(() => writeOrVerifyDescriptor(file, { version: 1 }), /different or aliased content/);
    assert.equal(fs.readFileSync(file, "utf8"), '{"version":2}\n');
  });
});

const repo_1 = fs.realpathSync(path.resolve(__dirname, "..")), linuxX64 = process.platform === "linux" && process.arch === "x64";

function fixture_1(t) {
  const f = localFixture(t, localRocmSdkContextFromWorkspace);
  const paths = localRocmSdkPaths(f.workspace);
  const noOutputs = () => assertAbsent([ paths.source, paths.hipHeadersRoot, paths.resourcesRoot, paths.sdkRoot, paths.hostSdkRoot ]);
  return { ...f, paths, noOutputs };
}

function fakeTools_1(root) {
  const base = compilerTools(root);
  const extra = Object.fromEntries([
    [ "systemdRun", "systemd-run" ], [ "ar", "ar" ], [ "dpkgQuery", "dpkg-query" ],
    [ "llvmObjcopy", "llvm-objcopy" ], [ "perl", "perl" ], [ "pkgConfig", "pkg-config" ],
    [ "python3", "python3.12" ], [ "ranlib", "ranlib" ], [ "tar", "tar" ], [ "xxd", "xxd" ],
  ].map(([ key, name ]) => [ key, writeFile(path.join(root, "tools", name), "fixture\n", 0o755) ]));
  return { ...base, ...extra };
}

function hostInputs(workspace, tools, root) {
  const paths = localRocmSdkPaths(workspace);
  const dependencies = Object.fromEntries([
    [ "drm", "libdrm.a" ], [ "drmAmdgpu", "libdrmAmdgpu.a" ], [ "elf", "libelf.a" ], [ "numa", "libnuma.a" ],
  ].map(([ key, name ]) => [ key, writeArchive(path.join(root, "deps", name)) ]));
  const toolSubset = {
    ar: tools.ar, cmake: tools.cmake, dpkgQuery: tools.dpkgQuery, git: tools.git, llvmObjcopy: tools.llvmObjcopy,
    ninja: tools.ninja, perl: tools.perl, pkgConfig: tools.pkgConfig, python3: tools.python3,
    ranlib: tools.ranlib, tar: tools.tar, xxd: tools.xxd,
  };
  const hostCompilers = { cc: tools.cc, cxx: tools.cxx };
  return {
    hostTools: { ...toolSubset, ...hostCompilers },
    config: {
      version: 1,
      sources: { clr: path.join(paths.source, "roots/clr"), hip: path.join(paths.source, "roots/hip"), rocr: path.join(paths.source, "roots/rocr") },
      tools: toolSubset, hostCompilers, dependencies,
      libdrm: path.join(root, "libdrm"), pkgConfigDir: path.join(root, "pkg-config"),
      comgrReceipt: path.join(paths.sdkRoot, "result.json"),
    },
    verifyHostPrerequisites: () => undefined,
  };
}

const sdkTest_1 = fixtureTests({}, fixture_1);

test.describe("Local Linux ROCm SDK slice", { skip: !linuxX64 && "Linux x64 build-only ROCm adapter" }, () => {
  sdkTest_1("uses stable marked-workspace paths, re-admits valid contexts and rejects redirected or extra fields", f => {
    const context = localRocmSdkContext(f.context);
    assert.deepEqual(localRocmSdkContext(context), context);
    assert.equal(context.workspace, f.workspace);
    assert.deepEqual(context.paths, f.paths);
    assert.deepEqual(localRocmSdkPaths(f.workspace), f.paths);
    assert.equal(context.source.llvmSdk, path.join(f.workspace, "llvm21"));
    assert.equal(f.paths.source, path.join(f.workspace, "rocm-sources"));
    assert.equal(f.paths.runtimeOutput, path.join(f.workspace, "rocm-host-sdk/runtime"));
    assertThrowsEach(localRocmSdkContext, [
      [{ ...context, source: { ...context.source, llvmSdk: "/elsewhere" }}, /exact admitted workspace paths/ ],
      [{ ...context, extra: true }, /only an admitted source-LLVM/ ],
      [{ source: f.context.source, fakeCiTar: "/tmp/fake.tar" }, /only an admitted source-LLVM/ ],
    ]);
  });

  sdkTest_1("calls the host producer with an exclusive config and passes shared ROCm/COMGR recipes without CI fields", (f, t) => {
    const { config } = hostInputs(f.workspace, fakeTools_1(f.root), f.root),
      state = { configFile: path.join(f.root, "host.json"), runtimeOutput: path.join(f.root, "runtime") },
      env = { MOM_BUILD_JOBS: "2", MOM_AOT_BUILD_ONLY: "1" }, failure = new Error("host producer");
    const producer = t.mock.method(require("../scripts/build-native-rocm-host-runtime"), "buildRocmHostRuntime", () => { throw failure; });
    assert.throws(() => buildLocalRocmHost(state, config, env), failure);
    assert.deepEqual(producer.mock.calls[0]?.arguments, [ config, state.runtimeOutput, env, state.configFile ]);
    assert.deepEqual(readJson(state.configFile), config);
    assert.throws(() => buildLocalRocmHost(state, config, env), { code: "EEXIST" });

    const admitted = localRocmSdkContext(f.context), buildState = localRocmBuildState(admitted), host = localRocmHostState(admitted);
    const tools = { cc: "/opt/intel/oneapi/compiler/2026.2/bin/icx", cxx: "/opt/intel/oneapi/compiler/2026.2/bin/icpx", cmake: "/usr/bin/cmake" };
    const resCfg = nativeCi.rocmResourcesConfig(buildState, tools);
    assert.deepEqual(resCfg, {
      version: 1, target: "linux", source: path.join(f.paths.source, "roots/rocmLlvm"),
      clr: path.join(f.paths.source, "roots/clr"), llvm: path.join(f.workspace, "llvm21/sdk"),
      cmake: tools.cmake, hipHeaders: f.paths.hipIncludeRoot, hostCompilers: { cc: tools.cc, cxx: tools.cxx },
    });
    assert.deepEqual(nativeCi.rocmComgrBuildCommands(buildState, tools), [
      { script: "scripts/build-native-rocm-resources.js", args: [ f.paths.resourcesConfig, f.paths.resourcesRoot ], config: resCfg },
      { script: "scripts/build-native-comgr-sdk.js", args: [
        path.join(f.paths.source, "roots/rocmLlvm"), path.join(f.workspace, "llvm21/sdk"),
        path.join(f.workspace, "llvm21/sdk"), path.join(f.paths.resourcesRoot, "install"), f.paths.sdkRoot, tools.cc, tools.cxx,
      ]},
    ]);
    assertFields(host, { runtimeOutput: f.paths.runtimeOutput, sdkRoot: f.paths.sdkRoot, llvmSdk: path.join(f.workspace, "llvm21/sdk") });
    assert.notEqual(host.llvmSdk, admitted.source.llvmSdk);
    assertRows([ "suffix", "runnerTemp", "sourceTar", "incomingComgrTar", "hostSdkTar" ], (forbidden) =>
      assert.equal(Object.hasOwn(host, forbidden), false));
  });

  sdkTest_1("in-process ROCm re-admission rejects a redirected workspace sysroot before tool selection", (f, t) => {
    mockEnv(t, { MOM_LINUX_SYSROOT: undefined });
    fs.symlinkSync(f.root, path.join(f.workspace, "linux-sysroot"));
    assert.throws(() => auditLocalRocmSdkInputs(f.context, {}), /canonical absolute prepared Linux sysroot/);
  });

  sdkTest_1("preserves an in-SDK icpx symlink for COMGR while passing canonical compiler paths to the host producer", f => {
    const tools = fakeTools_1(f.root), compilerBin = path.join(f.root, "oneapi/compiler/2026.2/bin"),
      compiler = writeFile(path.join(compilerBin, "icx"), "fixture\n", 0o755), alias = path.join(compilerBin, "icpx");
    fs.symlinkSync("icx", alias);
    const selected = localRocmTools({ cc: compiler, cxx: alias, cmake: tools.cmake }, compilerBin);
    assert.equal(selected.cxx, alias);
    assert.equal(fs.realpathSync(selected.cxx), compiler);

    const configured = hostInputs(f.workspace, tools, f.root);
    const host = localRocmHostInputs(localRocmSdkContext(f.context), selected, process.env, {
      hostTools: () => ({ ...configured.hostTools, cc: compiler, cxx: compiler }),
      hostConfig: () => ({ ...configured.config, hostCompilers: { cc: compiler, cxx: compiler }}),
      verifyHostPrerequisites: () => undefined,
    });
    assert.equal(host.tools.cxx, compiler);
    assert.equal(host.config.hostCompilers.cxx, compiler);

    const external = writeFile(path.join(f.root, "outside/icpx"), "fixture\n", 0o755);
    fs.unlinkSync(alias);
    fs.symlinkSync(external, alias);
    assert.throws(() => localRocmTools({ cc: compiler, cxx: alias, cmake: tools.cmake }, compilerBin), /outside the pinned Intel 2026\.2 SDK/);
  });

  for (const enclosed of [ false, true ]) {
    sdkTest_1(enclosed ? "keeps both children in an enclosing scope" : "runs both entry commands inside a bounded systemd scope", (f, t) => {
      const tools = fakeTools_1(f.root),
        launch = scopedLaunch(t, enclosed, tools.systemdRun, "Local Linux ROCm/COMGR and host SDK build-only slice",
          "build-local-native-rocm-sdk.js", [ "--local-rocm-sdk", f.workspace, tools.cmake, tools.cc, tools.cxx ]),
        result = buildLocalLinuxRocmSdk(f.context, {
          tools, run: launch.run, environment: launch.environment,
          validateTools: () => ({ cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake }),
        });
      launch.verify();
      assert.equal(result.rocmSdk, path.join(f.paths.runtimeOutput, "sdk"));
      assert.equal(result.reused.reusedHost, false);
      f.noOutputs();
    });
  }

  sdkTest_1("enforces cgroup scope, child exit status, host prerequisites and fetch failures before staging outputs", f => {
    const tools = fakeTools_1(f.root), host = hostInputs(f.workspace, tools, f.root);
    const selected = { cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake };
    let count = 0;
    assert.throws(() => buildLocalLinuxRocmSdk(f.context, {
      tools, validateTools: () => ({ ...selected }),
      run(_cmd, _args, opts) {
        if (++count === 2) { throw new Error(opts.label + " failed (7)"); }
        return { pid: 1, output: [], stdout: Buffer.alloc(0), stderr: Buffer.alloc(0), status: 0, signal: null };
      },
    }), /build-only slice failed \(7\)/);
    assert.equal(count, 2);
    f.noOutputs();

    assertScopeFirst(deps => runLocalRocmSdkChild(f.context, {}, {
      ...deps, run() { throw new Error("source fetch must not run"); },
    }), "cgroup cap missing");
    assert.throws(() => main([
      "--local-rocm-sdk", f.workspace, "/usr/bin/cmake",
      "/opt/intel/oneapi/compiler/2026.2/bin/icx", "/opt/intel/oneapi/compiler/2026.2/bin/icpx",
    ], () => { throw new Error("cgroup cap missing"); }), /cgroup cap missing/);
    f.noOutputs();

    let ran = false, built = false;
    const runChild = overrides => runLocalRocmSdkChild(f.context, { ...selected }, {
      verifyScope: () => undefined, validateTools: () => ({ ...selected }), verifyInputs: () => undefined,
      hostTools: () => host.hostTools, hostConfig: () => host.config, ...overrides,
    });
    assert.throws(() => runChild({
      verifyHostPrerequisites() { throw new Error("pinned Python or package prerequisites missing"); },
      run() { ran = true; }, buildComgr() { built = true; },
    }), /pinned Python or package prerequisites missing/);
    assert.equal(ran || built, false);
    f.noOutputs();

    let fetches = 0, parser = 0;
    assert.throws(() => runChild({
      verifyHostPrerequisites: () => undefined,
      run(command, args, options) {
        fetches++;
        assert.equal(command, process.execPath);
        assert.deepEqual(args, [ path.join(repo_1, "scripts/fetch-native-sdk-sources.js"), "rocm", "/usr/bin/git", f.paths.source, "--allow-network" ]);
        assert.equal(options.env["MOM_AOT_BUILD_ONLY"], "1");
        throw new Error("mock source fetch failed");
      },
      fetchParser() { parser++; }, buildComgr() { built = true; },
    }), /mock source fetch failed/);
    assert.deepEqual([ fetches, parser, Number(built) ], [ 1, 0, 0 ]);
    f.noOutputs();
  });

  sdkTest_1("reuses the exact fetched-source state, clamps COMGR jobs to 4 and passes the LLVM preflight callback", (f, t) => {
    const tools = fakeTools_1(f.root), host = hostInputs(f.workspace, tools, f.root);
    mkdir(f.paths.source, 0o700);
    mkdir(f.paths.pythonSourceRoot, 0o700);
    writeFiles(f.workspace, {
      [path.relative(f.workspace, f.paths.fetchReceipt)]: "{}\n",
      [path.relative(f.workspace, f.paths.rootsFile)]: "{}\n",
      [path.relative(f.workspace, f.paths.pythonArchive)]: "fixture\n",
      [path.relative(f.workspace, f.paths.pythonSourceReceipt)]: "{}\n",
    });
    mockEnv(t, { MOM_BUILD_JOBS: "16" });
    let inputChecks = 0, coreCalls = 0, sourceChecks = 0;
    assert.throws(() => runLocalRocmSdkChild(f.context, { cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake }, {
      verifyScope: () => undefined, validateTools: () => ({ cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake }),
      verifyInputs() { inputChecks++; },
      verifySources(_paths, state, git) {
        sourceChecks++;
        assert.deepEqual([ state.source, state.rootsFile, state.pythonArchive, git ],
          [ f.paths.source, f.paths.rootsFile, f.paths.pythonArchive, "/usr/bin/git" ]);
      },
      hostTools: () => host.hostTools, hostConfig: () => host.config, verifyHostPrerequisites: () => undefined,
      buildComgr(state, buildTools, env, verifyLlvm) {
        coreCalls++;
        assert.equal(state.llvmSdk, path.join(f.workspace, "llvm21/sdk"));
        assertRows([ "sourceTar", "incomingSourceTar", "sdkTar", "runnerTemp", "suffix" ], (forbidden) =>
          assert.equal(Object.hasOwn(state, forbidden), false));
        assert.deepEqual(buildTools, { cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake });
        assertFields(env, { MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "4" });
        verifyLlvm();
        throw new Error("fixture stop before public producers");
      },
    }), /fixture stop before public producers/);
    assert.deepEqual([ inputChecks, coreCalls, sourceChecks ], [ 2, 1, 1 ]);
    assertAbsent([ f.paths.resourcesConfig, f.paths.comgrAdmission, f.paths.hostSdkRoot ]);
  });
});

const { localCompilerContextFromWorkspace, supportPaths } = local;
const { localDpcppSdkPaths, localDpcppSdkContext, runLocalDpcppSdkChild, buildLocalLinuxDpcppSdk,
  main: main_2 } = require("../scripts/build-local-native-dpcpp-sdk");
const { compilerTools: compilerTools_1, localFixture: localFixture_1, scopedLaunch: scopedLaunch_1, compilerTools: fakeTools_2, workspaceFixture,
  toolsFixture: toolsFixture_1 } = require("./common/local-native-windows");
const { localAcppSdkPaths, localAcppSdkContextFromWorkspace, localAcppSdkContext, localAcppSdkBuildCommand,
  assertLocalAcppSdkBindings, prepareLocalAcppSources, admitLocalAcppGpuArtifacts, buildLocalLinuxAcppSdk,
  main: main_1 } = require("../scripts/build-local-native-acpp-sdk");
const { fileHash: fileHash_1, buildFileInputs } = require("../scripts/build-source-inputs");
const { linuxGlibcBaseline, linuxSysrootReceiptSha256 } = require("../scripts/native-linux-sysroot");
const { buildLinuxCudaImageTree } = require("../scripts/native-dpcpp-cuda-inputs");
const { localCudaImagePaths, verifyLocalCudaCompilerInputs, verifyLocalCudaHeaderRoots, auditLocalCudaImages,
  runLocalCudaImageChild, buildLocalCudaImages } = require("../scripts/build-local-native-cuda-images");
const { cudaHeaderResources } = require("../scripts/native-jit-headers");

function fixture_3(t) {
  const f = localFixture_1(t, localCompilerContextFromWorkspace), { git, ...tools } = compilerTools_1(f.root);
  return { ...f, tools, git, paths: localDpcppSdkPaths(f.workspace),
    sources: path.join(supportPaths(f.workspace).linuxSources, "sources.json") };
}

describe("Local Linux static DPC++ SDK", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("binds source and compiler inputs to one marked workspace before launching tools", t => {
    const { context, paths, root, workspace } = fixture_3(t), { source, inputs } = context;
    assert.deepEqual(paths, { workspace, staticOutput: path.join(workspace, "static-dpcpp-sdk"),
      staticComponent: path.join(workspace, "static-dpcpp-sdk.component") });
    assert.deepEqual(localDpcppSdkContext(context).paths, paths);
    assertThrowsEach(localDpcppSdkPaths, [ "relative", workspace + "/../other" ], /canonical and absolute/);
    assertThrowsEach(localDpcppSdkContext, [
      [{ source }, /only admitted/ ],
      [{ ...context, extra: true }, /only admitted/ ],
      [{ source, inputs: { ...inputs, workspace: root }}, /share one admitted workspace/ ],
      [{ source: { ...source, llvmSdk: root }, inputs }, /exact admitted workspace paths/ ],
    ]);
    assertThrowsEach(key => buildLocalLinuxDpcppSdk({ source, inputs: { ...inputs, [key]: root }}, {
      resolveTools() { assert.fail("resolved tools before input admission"); },
    }), [ "manifest", "dpcppRoot", "cudaRoot" ], /exact admitted workspace paths/);
  });

  for (const enclosed of [ false, true ]) {
    test(enclosed ? "rechecks the enclosing memory scope for each child" : "launches both children under the memory cap", t => {
      const f = fixture_3(t), tools = { ...f.tools, git: f.git, systemdRun: path.join(f.root, "systemd-run") },
        launch = scopedLaunch_1(t, enclosed, tools.systemdRun, "Local static DPC++ SDK build-only slice",
          "build-local-native-dpcpp-sdk.js", [ "--local-dpcpp-sdk", f.workspace, tools.cmake, tools.ninja, tools.cc, tools.cxx ]),
        result = buildLocalLinuxDpcppSdk(f.context, { tools, run: launch.run, environment: launch.environment });
      launch.verify();
      assert.deepEqual(result, { workspace: f.workspace, staticDpcppSdk: f.paths.staticOutput, staticComponent: f.paths.staticComponent,
        reused: false, buildOnly: true, executed: false, publicationQualified: false });
    });
  }

  test("builds from the prepared Linux receipt once and rechecks inputs and SDK on warm reuse", t => {
    const { context, paths, workspace, tools, sources } = fixture_3(t), calls = [];
    const { cmake, ninja, cc, cxx } = tools, { dpcppRoot, cudaRoot } = context.inputs;
    const args = [ "--local-dpcpp-sdk", workspace, cmake, ninja, cc, cxx ];
    const invoke = reused => main_2(args, () => calls.push("scope"), {
      auditInputs(selected) {
        calls.push("inputs");
        assert.deepEqual(selected.inputs, context.inputs);
      },
      run(command, argv, options) {
        calls.push("producer");
        assert.equal(command, process.execPath);
        assert.deepEqual(argv, [ path.join(repo_2, "scripts/build-native-dpcpp-sdk.js"), sources,
          dpcppRoot, cudaRoot, paths.staticOutput, cmake, ninja, "3", cc, cxx ]);
        assert.equal(options.env["MOM_AOT_BUILD_ONLY"], "1");
        assert.equal(options.cwd, repo_2);
        mkdir(paths.staticOutput);
        mkdir(paths.staticComponent);
      },
      auditSdk(file, sdk, cuda, output, selectedTools, jobs) {
        calls.push("audit");
        assert.deepEqual([ file, sdk, cuda, output, selectedTools ], [ sources, dpcppRoot, cudaRoot, paths.staticOutput, tools ]);
        if (reused) { assert.equal(jobs, undefined, "reuse must retain the recorded build parallelism"); }
      },
    });
    withEnv({ MOM_BUILD_JOBS: "3" }, () => invoke(false));
    withEnv({ MOM_BUILD_JOBS: "2" }, () => invoke(true));
    assert.deepEqual(calls, [ "scope", "inputs", "producer", "audit", "scope", "inputs", "audit" ]);
  });

  test("rejects malformed internal arguments, missing scope and invalid source receipts before production", t => {
    const { context, workspace, tools, paths, sources } = fixture_3(t);
    const args = [ "--local-dpcpp-sdk", workspace, tools.cmake, tools.ninja, tools.cc, tools.cxx ];
    const failScope = () => { throw new Error("unbounded scope"); };
    assertThrowsEach(argv => main_2(argv, failScope), [
      [ args.slice(0, -1), /Usage/ ], [[ ...args, "extra" ], /Usage/ ],
      [[ ...args.slice(0, -1), "relative" ], /canonical and absolute/ ],
      [[ "--memory-probe" ], /unbounded scope/ ], [ args, /unbounded scope/ ],
    ]);
    writeJson(sources, { version: 2, target: "windows", status: "PASS" });
    assert.throws(() => runLocalDpcppSdkChild(context, tools, {
      verifyScope: () => undefined,
      auditInputs: selected => require("../scripts/prepare-native-sdk-sources").verifyPreparedRoots(sources, selected.support.linuxSources, "linux"),
      run() { assert.fail("invalid sources reached producer"); },
    }), /wrong-target SDK source cohort/);
    assert.equal(fs.existsSync(paths.staticOutput) || fs.existsSync(paths.staticComponent), false);
  });

  testRows("preserves orphaned outputs and never rebuilds a rejected pair", [ "staticOutput", "staticComponent" ], (first, t) => {
    const { context, paths, tools } = fixture_3(t), sentinel = writeFile(path.join(paths[first], "preserve.log"));
    const invoke = () => runLocalDpcppSdkChild(context, tools, {
      verifyScope: () => undefined, auditInputs: () => undefined,
      run() { assert.fail("occupied output reached producer"); },
    });
    assert.throws(invoke, /output is incomplete/);
    const other = first === "staticOutput" ? paths.staticComponent : paths.staticOutput;
    assert.equal(fs.existsSync(other), false);
    mkdir(other);
    const saved = path.join(paths.staticComponent, "saved");
    fs.renameSync(sentinel, saved);
    for (const name of [ "build", "hwloc", "before.json", "configure.log", "build.log", "dependencies.log" ]) {
      writeFile(path.join(paths.staticOutput, name));
    }
    fs.symlinkSync(saved, path.join(paths.staticOutput, "result.json"));
    assert.throws(invoke, /DPC\+\+ result is not a bounded canonical regular file/);
    assert.equal(fs.readFileSync(saved, "utf8"), "fixture\n");
  });
});

const fixture_1_1 = t => localFixture_1(t, localAcppSdkContextFromWorkspace);

describe("Local static ACPP SDK slice", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("verifies compiler plugin/generated-header captures and accepts only stable workspace paths", t => {
    const f = fixture_1_1(t), paths = localAcppSdkPaths(f.workspace),
      plugin = writeFile(path.join(paths.sdk, "build/src/compiler/libacpp-clang.so")),
      header = writeFile(path.join(paths.sdk, "build/include/hipSYCL/common/config.hpp")),
      receipt = writeFile(paths.sdkReceipt, "{}"), capture = path.join(f.workspace, "acpp-gpu-artifacts.json"),
      record = {
        version: 1, receiptSha256: fileHash_1(receipt),
        plugin: { path: plugin, bytes: fs.statSync(plugin).size, sha256: fileHash_1(plugin) },
        generatedInclude: path.join(paths.sdk, "build/include"),
        generated: [{ path: "hipSYCL/common/config.hpp", bytes: fs.statSync(header).size, sha256: fileHash_1(header) }],
      };
    assert.throws(() => admitLocalAcppGpuArtifacts(f.context), /capture is missing or unsafe/);
    writeJson(capture, record);
    assert.equal(admitLocalAcppGpuArtifacts(f.context).plugin.sha256, record.plugin.sha256);
    for (const mutate of [
      () => fs.appendFileSync(plugin, "changed"),
      () => { writeFile(plugin); fs.appendFileSync(header, "changed"); },
      () => { writeFile(header); writeFile(path.join(paths.sdk, "build/include/untracked.hpp")); },
    ]) {
      mutate();
      assert.throws(() => admitLocalAcppGpuArtifacts(f.context), /differ from their original build capture/);
    }
    assert.deepEqual(readJson(capture), record);

    const selected = localAcppSdkContext(f.context);
    assert.deepEqual(paths, {
      workspace: f.workspace, fetch: path.join(f.workspace, "acpp-fetch"),
      rootsFile: path.join(f.workspace, "acpp-fetch/roots.json"), fetchReceipt: path.join(f.workspace, "acpp-fetch/fetch.json"),
      prepared: path.join(f.workspace, "acpp-sources"), preparedReceipt: path.join(f.workspace, "acpp-sources/sources.json"),
      preparedCheckout: path.join(f.workspace, "acpp-sources/acpp"), sdk: path.join(f.workspace, "acpp-cuda-hip-sdk"),
      sdkReceipt: path.join(f.workspace, "acpp-cuda-hip-sdk/result.json"),
    });
    assert.deepEqual([ selected.rocm.rocmSdk, selected.rocm.comgrSdk ],
      [ path.join(f.workspace, "rocm-host-sdk/runtime/sdk"), path.join(f.workspace, "rocm-comgr-sdk") ]);
    assertThrowsEach(localAcppSdkContext, [
      [{ ...f.context, extra: true }, /only admitted compiler inputs/ ],
      [{ ...f.context, rocm: { ...f.context.rocm, rocmSdk: path.join(f.root, "foreign-rocm") }}, /exact admitted workspace paths and ROCm result/ ],
      [{ ...f.context, inputs: { ...f.context.inputs, cudaRoot: path.join(f.root, "foreign-cuda") }}, /exact admitted workspace paths and ROCm result/ ],
    ]);
  });

  test("forwards combined CUDA+HIP inputs without CI fields or wall-clock timeouts and preserves orphaned prepared state", t => {
    const f = fixture_1_1(t), tools = fakeTools_2(f.root), cmd = localAcppSdkBuildCommand(f.context, tools, { PATH: "/usr/bin" }),
      llvmSdk = path.join(f.workspace, "llvm21/sdk"), { env } = cmd;
    assert.ok(!Object.hasOwn(cmd, "timeout") && !("RUNNER_TEMP" in env));
    assert.equal(cmd.script, "scripts/build-native-sycl-sdk.js");
    assert.deepEqual(cmd.args, [ f.context.paths.preparedCheckout, llvmSdk, f.context.inputs.cudaRoot, f.context.paths.sdk, tools.cc, tools.cxx ]);
    assert.deepEqual([
      env["MOM_AOT_SYCL_BACKEND"], env["MOM_AOT_ROCM_STATIC_ROOT"], env["MOM_AOT_LLD_ROOT"],
      env["ROCM_DEVICE_LIBS_PATH"], env["MOM_AOT_COMGR_RECEIPT"], env["MOM_AOT_BUILD_ONLY"],
      env["MOM_AOT_OPENMP_LIBRARY"], env["MOM_BUILD_JOBS"],
    ], [
      "cuda-hip", f.context.rocm.rocmSdk, llvmSdk, path.join(f.context.rocm.resources, "install/amdgcn/bitcode"),
      f.context.rocm.comgrReceipt, "1", path.join(f.workspace, "openmp-sdk/sdk/libomp.a"), "2",
    ]);
    assert.equal(env["PATH"], [ ...new Set([ tools.cmake, tools.ninja, tools.git ].map(file => path.dirname(file))), "/usr/bin" ].join(path.delimiter));

    const sentinel = writeFile(path.join(f.context.paths.prepared, "sentinel"));
    let launched = false;
    assert.throws(() => prepareLocalAcppSources(f.context, tools, process.env, () => { launched = true; return {}; }),
      /without their original fetch cohort/);
    assert.equal(launched || fs.existsSync(f.context.paths.fetch), false);
    assert.equal(fs.readFileSync(sentinel, "utf8"), "fixture\n");

    mkdir(f.context.paths.fetch);
    t.mock.method(local, "localTools", () => tools);
    t.mock.method(require("../scripts/native-ci-linux-sources"), "verifyAcppSource", () => undefined);
    assert.throws(() => main_1([ "--local-acpp-sdk", f.workspace, tools.git, tools.cmake, tools.ninja, tools.cc, tools.cxx ],
      () => undefined, {
        auditInputs: () => ({}),
        run(_command, args, options) {
          assert.equal(path.basename(args[0] || ""), "build-native-sycl-sdk.js");
          assert.ok(!Object.hasOwn(options, "timeout"));
          throw new Error("stop at producer");
        },
      }), /stop at producer/);
  });

  for (const enclosed of [ false, true ]) {
    test(enclosed ? "keeps both children in an enclosing scope" : "keeps acquisition and producer inside the enforced scope", t => {
      const f = fixture_1_1(t), tools = { ...fakeTools_2(f.root), systemdRun: path.join(f.root, "systemd-run") },
        launch = scopedLaunch_1(t, enclosed, tools.systemdRun, "Local Linux static ACPP SDK build-only slice",
          "build-local-native-acpp-sdk.js", [ "--local-acpp-sdk", f.workspace, tools.git, tools.cmake, tools.ninja, tools.cc, tools.cxx ]),
        result = buildLocalLinuxAcppSdk(f.context, { tools, run: launch.run, environment: launch.environment });
      launch.verify();
      assert.deepEqual(result.reused, { sources: false, prepared: false, sdk: false });
      assert.deepEqual([ result.buildOnly, result.executed, result.publicationQualified ], [ true, false, false ]);
    });
  }

  test("local binding rejects a valid-shaped producer receipt redirected from admitted CUDA/HIP inputs", t => {
    const f = fixture_1_1(t), selected = localAcppSdkContext(f.context), tools = fakeTools_2(f.root),
      llvmSdk = path.join(f.workspace, "llvm21/sdk"), cudaRoot = selected.inputs.cudaRoot,
      comgr = {
        receipt: selected.rocm.comgrReceipt,
        roots: { llvm: llvmSdk, lld: llvmSdk, device: path.join(selected.rocm.resources, "install") },
        archive: writeFile(path.join(selected.rocm.comgrSdk, "build/libamd_comgr.a")), files: {},
      },
      cudaHeaders = Object.fromEntries([ "cuda.h", "cuda_runtime_api.h" ]
        .map(name => [ name, fileHash_1(writeFile(path.join(cudaRoot, "include", name))) ])),
      cudaStatic = Object.fromEntries([[ "cudart", "libcudart_static.a" ], [ "culibos", "libculibos.a" ]]
        .map(([ k, n ]) => { const file = writeFile(path.join(cudaRoot, "lib64", n)); return [ k, { path: file, sha256: fileHash_1(file) }]; })),
      cuda = { cuda: { root: cudaRoot, headers: { files: cudaHeaders }, staticRuntime: cudaStatic }},
      hipLibraries = [ "libamdhip64.a", "libhiprtc.a", "libhsakmt-staticdrm.a", "libelf.a", "libdrm_amdgpu.a", "libdrm.a", "libnuma.a" ]
        .map(name => writeFile(path.join(selected.rocm.rocmSdk, "lib", name))),
      hsaRuntime = writeFile(path.join(selected.rocm.rocmSdk, "lib/libhsa-runtime64.a")),
      staticLibraries = Object.values(cudaStatic).map(r => r.path),
      openmpArchive = writeFile(path.join(f.workspace, "openmp-sdk/sdk/libomp.a")),
      inputs = {
        cuda, rocm: { comgr: { comgr: { sdk: comgr }}, audit: { sdk: { prefix: selected.rocm.rocmSdk }}},
        openmp: { archive: openmpArchive },
        sourceState: { source: selected.paths.fetch, preparedReceipt: selected.paths.preparedReceipt, preparedCheckout: selected.paths.preparedCheckout },
      },
      recordLibraries = Object.fromEntries([ ...hipLibraries, comgr.archive, ...staticLibraries, "/openmp/libomp.a" ]
        .map(file => [ file, file === "/openmp/libomp.a" ? fileHash_1(openmpArchive) : fileHash_1(file) ])),
      fingerprints = Object.fromEntries([
        ...Object.entries(cudaHeaders).map(([ n, h ]) => [ path.join(cudaRoot, "include", n), h ]),
        ...Object.values(cudaStatic).map(r => [ r.path, r.sha256 ]), [ hsaRuntime, fileHash_1(hsaRuntime) ],
      ]),
      revision = "da2463e45aa90aa36306c45abcfc05b87de51bc6",
      record = {
        version: 1, backend: "cuda-hip", cudaVersion: 12090, revision,
        inputs: {
          source: selected.paths.preparedCheckout, build: path.join(selected.paths.sdk, "build"), revision,
          cxx: path.join(llvmSdk, "bin/clang++"), flags: [], links: [ "-Wl,--whole-archive", hsaRuntime, "-Wl,--no-whole-archive" ],
          libraries: [ ...hipLibraries, comgr.archive, ...staticLibraries, "/openmp/libomp.a" ], comgr,
        },
        hostCompilers: { cc: tools.cc, cxx: tools.cxx }, hostCompilerInputs: {}, compilerVersions: {}, fingerprints,
        libraries: recordLibraries, recipe: {}, buildOnly: true, publicationQualified: false, scope: "test",
        sysroot: { baseline: linuxGlibcBaseline, receiptSha256: linuxSysrootReceiptSha256 },
      },
      sdk = {
        receipt: selected.paths.sdkReceipt, receiptSha256: "a".repeat(64), backend: "cuda-hip", revision,
        cudaVersion: 12090, source: selected.paths.preparedCheckout, build: path.join(selected.paths.sdk, "build"),
        cxx: path.join(llvmSdk, "bin/clang++"), libraries: [ ...hipLibraries, comgr.archive, ...staticLibraries, openmpArchive ],
        links: [ "-Wl,--whole-archive", hsaRuntime, "-Wl,--no-whole-archive" ], resolvedLinks: {},
        files: { ...recordLibraries, [openmpArchive]: fileHash_1(openmpArchive), ...fingerprints },
        pathBindings: {}, comgr, openmp: { archive: openmpArchive },
      };
    assert.equal(assertLocalAcppSdkBindings(f.context, sdk, record, tools, cuda, inputs), sdk);
    assertThrowsEach(bad => assertLocalAcppSdkBindings(f.context, sdk, bad, tools, cuda, inputs), [
      [{ ...record, sysroot: { ...record.sysroot, receiptSha256: "0".repeat(64) }}, /not built against the pinned glibc/ ],
      [{ ...record, inputs: { ...record.inputs, comgr: { ...comgr, receipt: path.join(f.root, "foreign-comgr.json") }}}, /does not bind/ ],
      [{ ...record, fingerprints: { ...fingerprints, [path.join(cudaRoot, "include/cuda.h")]: "0".repeat(64) }}, /does not bind/ ],
    ]);
  });
});

function fixture_2(t) {
  const { base: root, workspace } = workspaceFixture(t, "cuda-images");
  const compiler = writeFile(path.join(root, "icpx"), "fixture compiler");
  const header = writeFile(path.join(root, "header.h"), "fixture header");
  const inputs = buildFileInputs([ compiler, header ]), rows = [{ major: 12, minor: 6, inputs }, { major: 13, minor: 3, inputs }];
  return { root, compiler, header, workspace, inputs, rows };
}

/** Build tiny packs with the same public API used by the CUDA image producer. */
function headerFixture(t) {
  const f = fixture_2(t), state = localCudaImagePaths(f.workspace), cudaInclude = path.join(state.dpcpp.cudaRoot, "include"),
    roots = [ state.cutlassInclude, cudaInclude ], marker = "pinned CUTLASS marker\n", license = "pinned CUTLASS license\n";
  writeFile(path.join(state.cutlassInclude, "cute/tensor.hpp"), "fixture tensor header\n");
  writeFiles(cudaInclude, { "cuda_runtime.h": "fixture runtime header\n", "cuda/std/cstdint": "fixture cstdint header\n" });
  fs.writeFileSync(state.cutlassMarker, marker); fs.writeFileSync(state.cutlassLicense, license);
  const { source, ...manifest } = cudaHeaderResources(roots);
  for (const pack of [ state.header126, state.header133 ]) {
    writeFile(pack, source);
    writeJson(pack + ".json", manifest, true);
  }
  return { state, marker, license };
}

const imageTest = fixtureTests({}, fixture_2);

test.describe("Local CUDA image production and warm admission", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  imageTest("uses stable workspace outputs with separate old/new compiler cohorts", ({ workspace }) => {
    const state = localCudaImagePaths(workspace);
    assert.deepEqual(localCudaImagePaths(workspace), state);
    assert.notEqual(state.sdk126, state.linux.sdkRoot);
    assert.notEqual(state.source126, state.linux.source);
    assert.equal(state.dpcpp.workspaceRoot, workspace);
    assert.equal(state.admission, path.join(workspace, "cuda-image-admission.json"));
    assert.equal(state.noticeManifest, path.join(state.handoffRoot, "notice-sources/manifest.json"));
  });
  testRejections("rejects relative or noncanonical workspace paths without creating them",
    localCudaImagePaths, [ "relative", "/tmp/root/../elsewhere", "/tmp/root\nelsewhere" ], /canonical and absolute/);
  imageTest("rechecks the exact public manifest compiler input maps", f => {
    assert.deepEqual(verifyLocalCudaCompilerInputs(f.rows, f.compiler), f.inputs);
  });
  for (const [ name, rows ] of Object.entries({ missing: null, object: {}, empty: [], duplicate: [ 12, 12 ], modernOnly: [ 13, 13 ]})) {
    imageTest("rejects an incomplete compiler matrix: " + name, f => {
      const value = Array.isArray(rows) ? rows.map(major => ({ major, minor: major === 12 ? 6 : 3, inputs: f.inputs })) : rows;
      assert.throws(() => verifyLocalCudaCompilerInputs(value, f.compiler), /exact 12.6\/13.3 compiler matrix/);
    });
  }
  imageTest("rejects a changed transitive header rather than restamping the cached bundle", f => {
    fs.writeFileSync(f.header, "changed");
    assert.throws(() => verifyLocalCudaCompilerInputs(f.rows, f.compiler), /inputs changed/);
  });
  testCases([
    [ "warm header admission catches changed CUTLASS bytes with marker and license unchanged",
      file => fs.writeFileSync(file, "changed tensor header\n") ],
    [ "warm header admission catches a deleted CUTLASS header with marker and license unchanged", fs.unlinkSync ],
  ], (t, change) => {
    const { state, marker, license } = headerFixture(t);
    verifyLocalCudaHeaderRoots(state);
    change(path.join(state.cutlassInclude, "cute/tensor.hpp"));
    assert.throws(() => verifyLocalCudaHeaderRoots(state), /Live CUDA filesystem include roots differ/);
    assert.equal(fs.readFileSync(state.cutlassMarker, "utf8"), marker);
    assert.equal(fs.readFileSync(state.cutlassLicense, "utf8"), license);
  });
  testCases([
    [ "requires each compiler cohort to bind the selected host compiler", f => buildFileInputs([ f.header ]) ],
    [ "rejects array-valued compiler input maps", f => [ f.compiler ] ],
  ], (t, inputs) => {
    const f = fixture_2(t), rows = f.rows.map(row => ({ ...row, inputs: inputs(f) }));
    assert.throws(() => verifyLocalCudaCompilerInputs(rows, f.compiler), /omit the selected host compiler/);
  });
  test("proves actual child containment before reading a workspace or calling a producer", () => {
    let built = false;
    assert.throws(() => runLocalCudaImageChild("/missing/workspace", "/missing/compiler", {
      verifyScope() { throw new Error("scope missing"); }, build() { built = true; throw new Error("must not run"); },
    }), /scope missing/);
    assert.equal(built, false);
  });
  imageTest("the public wrapper scopes both preflight and image production with memory/swap caps", f => {
    const tools = { ...toolsFixture_1(), cc: f.compiler, cxx: f.compiler }, calls = [];
    function run(command, args, options) {
      calls.push({ command, args, options });
      assert.equal(command, tools.systemdRun);
      assertIncludes(args, [ "--property=MemoryMax=" + local.localMemoryMax(options.env), "--property=MemorySwapMax=0" ]);
      assert.equal(options.env["MOM_AOT_BUILD_ONLY"], "1");
      return { pid: 1, output: [], status: 0, signal: null, stdout: Buffer.alloc(0), stderr: Buffer.alloc(0) };
    }
    const output = buildLocalCudaImages(f.workspace, { tools, run });
    assert.equal(calls.length, 2);
    assert.equal(output.image, path.join(f.workspace, "cuda-images-handoff/cuda-images.inc"));
    assert.equal(fs.existsSync(localCudaImagePaths(f.workspace).root), false, "mock dispatch must not build or download");
  });
  imageTest("the actual shared producer rejects missing input provenance before fetching or writing", f => {
    const state = localCudaImagePaths(f.workspace);
    assert.throws(() => buildLinuxCudaImageTree(state, f.compiler, {}), /ENOENT/);
    assertAbsent([ state.root, state.source126, state.sdk126, state.linux.source, state.linux.sdkRoot, state.handoffRoot ]);
  });
  imageTest("the actual shared producer preserves interrupted outputs instead of replacing them", f => {
    const state = localCudaImagePaths(f.workspace), sentinel = path.join(state.root, "keep.txt");
    fs.mkdirSync(state.root); fs.writeFileSync(sentinel, "preserve");
    assert.throws(() => buildLinuxCudaImageTree(state, f.compiler, {}), /fresh same-run outputs/);
    assert.equal(fs.readFileSync(sentinel, "utf8"), "preserve");
  });
  imageTest("warm admission refuses a redirected output root before consuming its receipts", f => {
    const state = localCudaImagePaths(f.workspace), elsewhere = path.join(f.root, "elsewhere");
    fs.mkdirSync(elsewhere); fs.symlinkSync(elsewhere, state.root, "dir");
    assert.throws(() => auditLocalCudaImages(state, f.compiler), /Local CUDA image output is not a canonical directory/);
  });
  for (const kind of [ "producer", "handoff", "config" ]) {
    imageTest("warm admission rejects an aliased " + kind + " receipt before reading inputs", f => {
      const state = localCudaImagePaths(f.workspace), elsewhere = path.join(f.root, "receipt.json"),
        files = [ state.result, path.join(state.handoffRoot, "result.json"), state.config ],
        index = [ "producer", "handoff", "config" ].indexOf(kind);
      for (const root of [ state.root, state.headerRoot, state.output, state.handoffRoot, state.noticeRoot ]) { fs.mkdirSync(root, { recursive: true }); }
      for (const file of files.slice(0, index)) { fs.writeFileSync(file, "{}"); }
      fs.writeFileSync(elsewhere, "{}"); fs.symlinkSync(elsewhere, files[index] || "");
      assert.throws(() => auditLocalCudaImages(state, f.compiler), /Local CUDA image receipt is not a bounded canonical regular file/);
    });
  }
});

function fixture_4(t) {
  const root = plainTempDir(t, "mom-local-publish-"), source = mkdir(path.join(root, "source")),
    destination = mkdir(path.join(root, "destination")), name = "mom-v0.9.4-lin.tgz";
  const archive = writeFile(path.join(source, name), "new archive"), sha256 = fileHash_2(archive);
  const sidecar = writeFile(archive + ".sha256", `${sha256}  ${name}\n`);
  return {
    root, source, destination, name, result: { archive: { path: archive, sha256 }, sidecar },
    archive: path.join(destination, name), sidecar: path.join(destination, name + ".sha256"),
  };
}

const seedOldPair = f => { writeFile(f.archive, "old archive"); writeFile(f.sidecar, "old checksum"); };
const assertOldPair = f => {
  assert.equal(fs.readFileSync(f.archive, "utf8"), "old archive");
  assert.equal(fs.readFileSync(f.sidecar, "utf8"), "old checksum");
};

test.describe("Local release host routing", () => {
  test("routes Windows x64 after sanitizing environment/version and rejects unsupported hosts", () => {
    const spawn = () => { throw new Error("unexpected direct process launch"); };
    assert.equal(launchLocalNativeRelease({ CXXFLAGS: "-march=native", BASH_ENV: "/untrusted/hook" }, spawn, {
      platform: "win32", arch: "x64",
      launchWindows(env, suppliedSpawn) {
        assert.equal(suppliedSpawn, spawn);
        assertFields(env, { CXXFLAGS: undefined, BASH_ENV: undefined, MOM_PORTABLE_BUILD: "1" });
        return 7;
      },
    }), 7);
    assert.throws(() => launchLocalNativeRelease({ MOM_RELEASE_VERSION: "../bad" }, spawn, {
      platform: "win32", arch: "x64", launchWindows() { assert.fail("invalid version reached Windows"); },
    }), /version/i);
    assert.throws(() => launchLocalNativeRelease({}, () => assert.fail("process launched"), {
      platform: "darwin", arch: "arm64", launchWindows() { assert.fail("Windows builder invoked"); },
    }), /Linux x64 or Windows x64/);
  });
});

test.describe("Local release command containment", { skip: process.platform !== "linux" || process.arch !== "x64", concurrency: false }, () => {
  const linuxSdk = require("../scripts/build-local-native-linux-sdk"), localSdk = require("../scripts/build-local-native-sdk");
  function mockTools(t) {
    t.mock.method(linuxSdk, "preflightLocalLinuxSdk", () => ({}));
    t.mock.method(localSdk, "localTools", () => ({ systemdRun: "/usr/bin/systemd-run" }));
    t.mock.method(localSdk, "defaultWorkspace", () => "/fixture/sdk");
  }

  test("locks, sanitizes env, sizes memory scopes from MOM_BUILD_JOBS and skips re-locking in nested builds", t => {
    mockTools(t);
    assert.equal(launchLocalNativeRelease({
      PATH: "/usr/bin", BASH_ENV: "/untrusted/hook", CXXFLAGS: "-march=native", "BASH_FUNC_flock%%": "() { return 0; }",
    }, (command, args, options) => {
      assert.equal(command, "bash");
      assert.match(args[2] || "", /flock 9[\s\S]*exec "\$@"/);
      assert.ok(args.includes("--property=MemoryMax=" + 4 * 1024 ** 3) && args.includes("--property=MemorySwapMax=0"));
      assert.deepEqual(args.slice(-2), [ "--build", "/fixture/sdk" ]);
      for (const blocked of [ "BASH_ENV", "BASH_FUNC_flock%%", "CXXFLAGS" ]) { assert.equal(options.env?.[blocked], undefined); }
      assert.equal(options.env?.["MOM_BUILD_JOBS"], "2");
      assert.equal(options.stdio, "inherit");
      return { status: 0 };
    }), 0);

    let launched = 0;
    assert.equal(launchLocalNativeRelease({ PATH: "/usr/bin", MOM_BUILD_JOBS: "3" }, (_cmd, args, options) => {
      launched++;
      assert.ok(args.includes("--property=MemoryMax=" + 7 * 1024 ** 3) && args.includes("--property=MemorySwapMax=0"));
      assert.equal(options.env?.["MOM_BUILD_JOBS"], "3");
      return { status: 0 };
    }), 0);
    assert.equal(launched, 1);

    assertRows([ "MOM_R_SH", "MOM_NATIVE_BUILD_LOCK" ], (marker) =>
      assert.equal(launchLocalNativeRelease({ [marker]: "1" }, (_cmd, args) =>
        spawnSync("/bin/bash", [ "-eu", "-c", args[2] || "", "--", process.execPath, "-e", "" ],
          { env: { [marker]: "1", PATH: "" }, timeout: 2000 }),
      ), 0));

    assert.equal(launchLocalNativeRelease({}, () => ({ status: 7 })), 7);
    assert.equal(launchLocalNativeRelease({}, () => ({ status: null })), 1);
    assert.throws(() => launchLocalNativeRelease({}, () => ({ status: null, error: new Error("scope failed") })), /scope failed/);
  });

  test("validates MOM_BUILD_JOBS, release version and prerequisites before touching caches or launching", t => {
    mockTools(t);
    t.mock.method(linuxSdk, "preflightLocalLinuxSdk", () => assert.fail("SDK preflight reached"));
    t.mock.method(localSdk, "defaultWorkspace", () => assert.fail("cache touched"));
    assert.throws(() => launchLocalNativeRelease({ PATH: "/usr/bin", MOM_BUILD_JOBS: "32" }, () => assert.fail("launched")),
      /MOM_BUILD_JOBS as an integer in 1\.\.16/);
    assert.throws(() => launchLocalNativeRelease({ MOM_RELEASE_VERSION: "../bad" }, () => assert.fail("launched")), /version/i);

    t.mock.method(linuxSdk, "preflightLocalLinuxSdk", () => { throw new Error("missing pinned prerequisite"); });
    assert.throws(() => launchLocalNativeRelease({}, () => assert.fail("launched")), /missing pinned prerequisite/);
  });

  test("actual no-argument npm entrypoint selects native preparation and preserves its exit status", t => {
    const f = fixture_4(t), scripts = mkdir(path.join(f.root, "scripts")), metadata = require("../package.json");
    writeJson(path.join(f.root, "package.json"), { version: metadata.version, scripts: { "build:release": metadata.scripts["build:release"] }});
    for (const name of [ "build-release.js", "build-environment.js", "build-source-inputs.js" ]) {
      fs.copyFileSync(path.join(repo_2, "scripts", name), path.join(scripts, name));
    }
    writeFile(path.join(scripts, "build-local-native-command.js"),
      'const release=require("./build-release");if(typeof release.releaseVersion!=="function")throw Error("Release APIs unavailable during CLI dispatch");\n' +
      'exports.launchLocalNativeRelease=()=>{console.log("FIXTURE_NATIVE_PREPARATION");return Number(process.env.FIXTURE_STATUS);};\n');
    const env = { ...process.env, npm_config_update_notifier: "false", npm_config_audit: "false" };
    for (const key of Object.keys(env)) { if (key.startsWith("MOM_NATIVE_") || key === "NODE_OPTIONS") { delete env[key]; } }
    for (const status of [ 0, 7 ]) {
      const r = spawnSync("npm", [ "run", "build:release" ], { cwd: f.root, env: { ...env, FIXTURE_STATUS: String(status) }, encoding: "utf8", timeout: 20000 });
      assert.equal(r.error, undefined);
      assert.equal(r.status, status, r.stderr);
      assert.equal(r.stdout.split("FIXTURE_NATIVE_PREPARATION").length, 2);
    }
  });

  test("preserves one failed application output on link failure and leaves no empty slot on SDK failure", t => {
    const f = fixture_4(t), workspace = path.join(f.root, "sdk"), stage = path.join(workspace, "release-work");
    t.mock.method(localSdk, "verifyCurrentMemoryScope", () => undefined);
    t.mock.method(localSdk, "ensureLocalLinuxSysroot", (_ws, env) => env);
    t.mock.method(console, "error", () => undefined);

    t.mock.method(linuxSdk, "buildLocalLinuxSdk", () => { throw new Error("fixture SDK failure"); });
    assert.throws(() => runLocalNativeRelease(workspace), /fixture SDK failure/);
    assert.equal(fs.existsSync(stage), false);

    const sdk = t.mock.method(linuxSdk, "buildLocalLinuxSdk", () => ({}));
    t.mock.method(require("../scripts/build-local-native-command"), "buildLocalNativeDistribution", () => {
      writeFile(path.join(stage, "diagnostic.log"), "preserve");
      throw new Error("fixture link failure");
    });
    assert.throws(() => runLocalNativeRelease(workspace), /fixture link failure/);
    assert.throws(() => runLocalNativeRelease(workspace), /Inspect preserved release work/);
    assert.equal(sdk.mock.callCount(), 1);
    assert.equal(fs.readFileSync(path.join(stage, "diagnostic.log"), "utf8"), "preserve");
  });
});

test.describe("Local native archive publication", { concurrency: false }, () => {
  test("publishes verified bytes, atomically replaces an existing pair and cleans private staging", t => {
    const f = fixture_4(t), fresh = publishLocalDistribution(f.result, f.destination);
    assert.equal(fileHash_2(fresh.archive), f.result.archive.sha256);
    assert.equal(fs.readFileSync(fresh.sidecar, "utf8"), `${fresh.sha256}  ${f.name}\n`);
    assert.deepEqual(fs.readdirSync(f.destination).sort(), [ f.name, f.name + ".sha256" ].sort());

    const f2 = fixture_4(t);
    seedOldPair(f2);
    publishLocalDistribution(f2.result, f2.destination);
    assert.equal(fs.readFileSync(f2.archive, "utf8"), "new archive");
    assert.equal(fs.readFileSync(f2.sidecar, "utf8"), fs.readFileSync(f2.result.sidecar, "utf8"));
  });

  fixtureTest("rejects tampered inputs and non-regular inputs or outputs before replacing existing releases", fixture_4, (changed, t) => {
    seedOldPair(changed);
    fs.appendFileSync(changed.result.archive.path, "changed");
    assert.throws(() => publishLocalDistribution(changed.result, changed.destination), /verified archive/);
    assertOldPair(changed);

    const badSidecar = fixture_4(t);
    writeFile(badSidecar.result.sidecar, "wrong");
    assert.throws(() => publishLocalDistribution(badSidecar.result, badSidecar.destination), /exact checksum/);
    assert.deepEqual(fs.readdirSync(badSidecar.destination), []);

    const dirOut = fixture_4(t), keepInDir = writeFile(path.join(dirOut.archive, "keep"), "keep");
    assert.throws(() => publishLocalDistribution(dirOut.result, dirOut.destination), /non-regular release output/);
    assert.equal(fs.readFileSync(keepInDir, "utf8"), "keep");

    if (process.platform !== "win32") {
      const symOut = fixture_4(t), target = writeFile(path.join(symOut.root, "keep"), "keep");
      fs.symlinkSync(target, symOut.archive);
      assert.throws(() => publishLocalDistribution(symOut.result, symOut.destination), /non-regular release output/);
      assert.equal(fs.readFileSync(target, "utf8"), "keep");

      const symIn = fixture_4(t), alias = path.join(symIn.source, "alias.sha256");
      fs.symlinkSync(symIn.result.sidecar, alias);
      assert.throws(() => publishLocalDistribution({ ...symIn.result, sidecar: alias }, symIn.destination), /canonical regular file/);
    }
  });

  test("handles staging tampering, concurrent foreign writes, withdrawal races and recovery rollback safely", t => {
    // Inject each fault only during publication. The checks inspect the recovered
    // files using the original filesystem calls, with a new directory per race.
    function race(method, intercept, expected, seed = true) {
      const f = fixture_4(t), original = fs[method];
      if (seed) { seedOldPair(f); }
      const mock = t.mock.method(fs, method, intercept(f, original));
      try {
        assert.throws(() => publishLocalDistribution(f.result, f.destination), expected);
      } finally {
        mock.mock.restore();
      }
      return f;
    }
    const copy = race("copyFileSync", (f, copy) => (from, to, flags) => {
      copy(from, to, flags);
      if (from === f.result.sidecar) { writeFile(to, "changed"); }
    }, /changed while copying/);
    assertOldPair(copy);

    const foreign = race("linkSync", (f, link) => (from, to) => {
      if (to === f.archive) { writeFile(to, "foreign"); }
      return link(from, to);
    }, /EEXIST/, false);
    assert.equal(fs.readFileSync(foreign.archive, "utf8"), "foreign");
    assert.equal(fs.existsSync(foreign.sidecar), false);

    const withdrawn = race("renameSync", (f, rename) => (from, to) => {
      if (from === f.archive) {
        rename(from, path.join(f.root, "original-archive"));
        writeFile(from, "foreign");
      }
      return rename(from, to);
    }, /changed while withdrawing/);
    assert.equal(fs.readFileSync(withdrawn.archive, "utf8"), "foreign");
    assertOldPair({ ...withdrawn, archive: path.join(withdrawn.root, "original-archive") });

    const installing = (f, from, to) => String(from).endsWith(path.sep + f.name + ".sha256") && to === f.sidecar;
    const rollback = race("linkSync", (f, link) => (from, to) => {
      if (installing(f, from, to)) { throw new Error("fixture install failure"); }
      return link(from, to);
    }, /fixture install failure/);
    assertOldPair(rollback);
    assert.equal(fs.readdirSync(rollback.destination).length, 2);

    const empty = race("linkSync", (f, link) => (from, to) => {
      if (to === f.sidecar) { throw new Error("fixture install failure"); }
      return link(from, to);
    }, /fixture install failure/, false);
    assert.deepEqual(fs.readdirSync(empty.destination), []);

    const failed = race("linkSync", (f, link) => (from, to) => {
      if (installing(f, from, to) || String(from).includes(path.sep + "old-")) {
        throw new Error("fixture install/recovery failure");
      }
      return link(from, to);
    }, /recovery failed; preserved originals/);
    const conflict = race("linkSync", (f, link) => (from, to) => {
      if (to === f.sidecar) {
        fs.unlinkSync(f.archive);
        writeFile(f.archive, "foreign");
        throw new Error("fixture race");
      }
      return link(from, to);
    }, /recovery failed/);
    assert.equal(fs.readFileSync(conflict.archive, "utf8"), "foreign");
    for (const f of [ failed, conflict ]) {
      const stages = fs.readdirSync(f.destination).filter(name => name.startsWith("mom-release-publish-"));
      assert.equal(stages.length, 1);
      assert.equal(fs.readFileSync(path.join(f.destination, stages[0] || "", "old-" + f.name), "utf8"), "old archive");
    }
  });
});

const repo_1_1 = fs.realpathSync(path.resolve(__dirname, "..")),
  windowsRoot = "C:\\Users\\Fixture\\AppData\\Local\\MoM\\native-wsl-windows\\" + "a".repeat(64),
  supportWorkspace = windowsRoot + "\\support", exportWorkspace = windowsRoot + "\\exports",
  bridgeRoot = windowsRoot + "\\bridge", bridgeRunWindows = bridgeRoot + "\\run-" + id,
  oneApiRoot = "C:\\Program Files (x86)\\Intel\\oneAPI", nativePerlRoot = "C:\\Tools\\mom\\perl-5.42.3.1",
  relayEnvironment = "ONEAPI_ROOT/w:MOM_NATIVE_PERL_ROOT/w",
  checkoutWindows = "C:\\Users\\Fixture\\source\\mo-miner",
  powershellWindows = "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";

function workerFixture(t, options = {}) {
  const base = plainTempDir(t, "mom-local-windows-command-"),
    workspace = local.admitWorkspace(path.join(base, "native-sdk"), repo_1_1),
    { hermesSource, compilerFetch, compilerSources, buildInputs, llvmSdk } = local.supportPaths(workspace);
  writeFiles(hermesSource, {
    "fetch.json": "{}\n",
    "roots.json": JSON.stringify({ hermes: "/tmp/hermes-fetch/roots/hermes" }) + "\n",
    "roots/hermes/config": "[core]\n  bare = true\n",
  });
  const bridgeRunPosix = mkdir(path.join(base, "native-bridge", "run-" + id)),
    archivePosix = path.join(bridgeRunPosix, "hermes-sources.tar"),
    coreArchive = writeFile(path.join(base, "core/cpu-core.lib"), "core fixture\n"),
    coreReceipt = writeFile(path.join(base, "core/inputs.json"), "original windows core receipt\n"),
    ioRoot = mkdir(path.join(base, "windows-support/io")), hermesRoot = mkdir(path.join(base, "windows-support/hermes")),
    coreArchiveWindows = supportWorkspace + "\\cpu-core\\cpu-core.lib",
    coreReceiptWindows = supportWorkspace + "\\cpu-core\\inputs.json",
    ioRootWindows = exportWorkspace + "\\io", hermesRootWindows = exportWorkspace + "\\hermes",
    tools = toolsFixture();
  const windowsToPosix = new Map([
    [ bridgeRunWindows, bridgeRunPosix ], [ bridgeRunWindows + "\\hermes-sources.tar", archivePosix ],
    [ bridgeRunWindows + "\\support-input.json", path.join(bridgeRunPosix, "support-input.json") ],
    [ bridgeRunWindows + "\\support-output.json", path.join(bridgeRunPosix, "support-output.json") ],
    [ powershellWindows, "/fixture/powershell.exe" ], [ coreArchiveWindows, coreArchive ],
    [ coreReceiptWindows, coreReceipt ], [ ioRootWindows, ioRoot ], [ hermesRootWindows, hermesRoot ],
  ]);
  const posixToWindows = new Map([
    [ repo_1_1, checkoutWindows ], [ archivePosix, bridgeRunWindows + "\\hermes-sources.tar" ],
    [ path.join(repo_1_1, "scripts/build-local-native-windows-support.ps1"), checkoutWindows + "\\scripts\\build-local-native-windows-support.ps1" ],
  ]);
  const controllerSupport = supportFixture(ioRootWindows, hermesRootWindows, "1".repeat(64), "2".repeat(64));
  const bridgeResult = {
    controllerSupport, coreArchive: coreArchiveWindows, coreReceipt: { path: coreReceiptWindows, sha256: fileHash_2(coreReceipt) },
    supportRetirementCandidates: { core: [], hermes: [], io: [], openssl: []}, exportRetirementCandidates: [],
  };
  const f = {
    workspace, coreArchive, windowsToPosix, posixToWindows, controllerSupport, bridgeResult, tools, calls: [],
  };
  mockEnv(t, {}, [ "ESBUILD_BINARY_PATH" ]);
  const record = (name, ...args) => f.calls.push({ name, args });
  const env = {
    MOM_NATIVE_BUILD_LOCK: "1", MOM_RELEASE_VERSION: "1.2.3", ONEAPI_ROOT: oneApiRoot,
    MOM_NATIVE_PERL_ROOT: nativePerlRoot, MOM_BUILD_JOBS: "3",
  };
  const prerequisites = {
    workspace, paths: { hermesSource }, tools,
    source: { workspace, compilerFetch, compilerSources, buildInputs, llvmSdk, jobs: 3 },
  };
  const input = {
    checkout: repo_1_1, checkoutWindows, powershellWindows, supportWorkspace, exportWorkspace, bridgeRunWindows,
  };
  const dependencies = {
    platform: "linux", arch: "x64", observedNodeVersion: "v24.15.0", environment: env, fileHash: fileHash_2,
    verifyScope() { record("scope"); },
    verifyExt4() { record("ext4"); },
    releaseVersion: () => "1.2.3",
    local: { ...local, defaultWorkspace: () => f.workspace },
    localTools() { record("tools"); return f.tools; },
    preflight(arg) { record("preflight", arg.tools.cc, arg.environment["ESBUILD_BINARY_PATH"] || ""); return { tools: f.tools }; },
    prepareNode(root) { record("node", root); return { root: "/fixture/wsl-node", binary: "/fixture/esbuild", sha256: "3".repeat(64), version: "0.28.1", reused: false }; },
    buildPrerequisites(arg, opts) {
      record("prerequisites", arg.workspace, opts.environment["MOM_BUILD_JOBS"], opts.environment["ESBUILD_BINARY_PATH"]);
      return prerequisites;
    },
    packState(archive) { writeFile(archive, "tar fixture\n", { flag: "wx" }); record("pack", archive); },
    listState: () => [ "hermes-fetch/fetch.json", "hermes-fetch/roots.json", "hermes-fetch/roots/hermes/config" ],
    windowsPathToWsl(v) { const m = f.windowsToPosix.get(v); if (!m) { throw new Error("unexpected Windows path " + v); } return m; },
    wslPathToWindows(v) { const m = f.posixToWindows.get(v); if (!m) { throw new Error("unexpected WSL path " + v); } return m; },
    runWindowsBridge(arg) { record("bridge", arg.value.hermesArchive.rootName, arg.value.workspace); return f.bridgeResult; },
    async buildWindowsSdk(arg) {
      assert.equal(arg.controllerSupport.io.root, f.windowsToPosix.get(f.controllerSupport.io.root));
      assert.equal(arg.controllerSupport.hermes.root, f.windowsToPosix.get(f.controllerSupport.hermes.root));
      record("windows-sdk", arg.workspace, arg.tools.cc, arg.controllerSupport.localBuildId, arg.coreArchive);
      if (options.failSdk) { throw new Error("fixture SDK failure"); }
      const configFile = writeFile(path.join(arg.output, "native-windows-sdk.json"), "{}\n");
      return { workspace: f.workspace, configFile, tools: f.tools };
    },
    buildDistribution(sdk, candidate, envArg) { record("distribution", sdk.configFile, candidate, envArg["MOM_BUILD_JOBS"]); return { candidate }; },
    publish(res, dest) { record("publish", res.candidate, dest); return { archive: "C:\\release\\mom-v1.2.3-win.zip", sha256: "4".repeat(64) }; },
    console: { error: msg => record("error", msg), log: msg => record("log", msg) },
  };
  return { f, input, dependencies };
}

describe("Local Windows release coordinator", () => {
  test("verifies Node pin, PowerShell preflight variable ordering and script syntax", () => {
    const installer = fs.readFileSync(path.join(repo_1_1, "scripts/install-dev.sh"), "utf8");
    assert.equal(command.nodeVersion, "v" + /^NODE_VERSION=\$\{MOM_NODE_VERSION-([^}]+)\}$/m.exec(installer)?.[1]);

    const body = command.windowsPreflightSource(), payload = body.indexOf("$payload = [ordered]@{");
    assert.ok(payload > 0 && body.indexOf("[void](Get-MomNativeBuildNode)") < payload);
    for (const variable of [ "compilerBin", "compilerVersion", "compilerRoot", "oneApiRoot", "perlBin", "perlHome", "nativePerlRoot" ]) {
      const assignment = body.indexOf(`$${variable} =`);
      assert.ok(assignment >= 0 && assignment < payload, variable);
    }

    if (process.platform === "win32") {
      const parse = "$tokens=$null; $errors=$null; [void][System.Management.Automation.Language.Parser]::ParseInput([Console]::In.ReadToEnd(),[ref]$tokens,[ref]$errors); if ($errors.Count) { $errors | ForEach-Object { $_.ToString() }; exit 1 }";
      const ps = path.join(process.env["SystemRoot"] || "C:\\Windows", "System32/WindowsPowerShell/v1.0/powershell.exe");
      for (const source of [ command.windowsPreflightSource(), ...[ "native-windows-tools.ps1", "build-local-native-windows-support.ps1" ]
        .map(name => fs.readFileSync(path.join(repo_1_1, "scripts", name), "utf8")) ]) {
        const result = spawnSync(ps, [ "-NoProfile", "-NonInteractive", "-Command", parse ],
          { input: source, encoding: "utf8", timeout: 30000, maxBuffer: 1 << 20 });
        assert.ifError(result.error);
        assert.equal(result.status, 0, result.stdout + result.stderr);
      }
    }
  });

  test("native cache bootstrap creates only parent and bridge while frontdoor orders preflight and validates portable env", () => {
    const appData = "C:\\Users\\Fixture\\AppData\\Local", roots = command.localWindowsReleaseRoots(appData, checkoutWindows);
    const directories = new Set([ appData ]), created = [];
    command.ensureNativeWindowsReleaseRoots(roots, {
      fs: {
        lstatSync: file => directories.has(file) ? { isDirectory: () => true, isSymbolicLink: () => false } : undefined,
        mkdirSync(file) { created.push(file); directories.add(file); },
        realpathSync: file => file,
      },
    });
    assert.deepEqual(created, [ path.win32.join(appData, "MoM"), path.win32.join(appData, "MoM", "native-wsl-windows"), roots.root, roots.bridge ]);
    assert.equal(directories.has(roots.support) || directories.has(roots.exports), false);

    const calls = [], env = { SystemRoot: "C:\\Windows", MOM_RELEASE_VERSION: "1.2.3", MOM_FORCE_REBUILD: "yes", MOM_BUILD_JOBS: "6" };
    const status = command.launchLocalNativeWindowsRelease(env, (executable, args, options) => {
      calls.push("spawn");
      assert.equal(executable, "C:\\Windows\\System32\\wsl.exe");
      for (const expected of [
        "MOM_BUILD_JOBS=6", "OMP_NUM_THREADS=6", "MOM_FORCE_REBUILD=yes",
        "ONEAPI_ROOT=" + oneApiRoot, "MOM_NATIVE_PERL_ROOT=" + nativePerlRoot, "WSLENV=" + relayEnvironment,
      ]) { assert.ok(args.includes(expected)); }
      assert.equal(options.env.WSLENV, relayEnvironment);
      assertFields(options, { shell: false, stdio: "inherit" });
      return { status: 0 };
    }, {
      platform: "win32", arch: "x64", checkout: checkoutWindows, nodeVersion: "v24.15.0",
      releaseVersion() { calls.push("release"); return "1.2.3"; },
      prepareWsl() { calls.push("wsl"); return { checkout: "/mnt/c/source/mo-miner", prefix: [ "--distribution", "Ubuntu", "--exec" ], executable: "C:\\Windows\\System32\\wsl.exe" }; },
      preflightWindows() { calls.push("preflight"); return { appData, oneApiRoot, nativePerlRoot, powershell: powershellWindows }; },
      ensureRoots(r) { calls.push("roots"); return r; },
      createId: () => id,
      createRun(bridge) { calls.push("run"); return { root: bridge + "\\run-" + id, dev: 1, ino: 2 }; },
      removeRun() { calls.push("remove"); return true; },
    });
    assert.equal(status, 0);
    assert.deepEqual(calls, [ "release", "wsl", "preflight", "roots", "run", "spawn", "remove" ]);

    let probes = 0;
    assert.throws(() => command.launchLocalNativeWindowsRelease({ MOM_FORCE_REBUILD: "bad\nvalue" }, undefined, {
      platform: "win32", nodeVersion: "v24.15.0", releaseVersion: () => "1.2.3",
      prepareWsl() { probes++; throw new Error("must not probe"); },
    }), /Invalid portable Windows-to-WSL setting/);
    assert.equal(probes, 0);
  });

  test("support bridge invokes PowerShell without shell evaluation and bounded JSON reads reject tampering", t => {
    if (process.platform === "win32") { t.skip("WSL bridge fixtures require a Linux POSIX filesystem"); return; }
    const base = plainTempDir(t, "mom-windows-bridge-test-"), inputPosix = path.join(base, "input.json"),
      outputPosix = path.join(base, "output.json"), inputWindows = "C:\\fixture\\input.json",
      outputWindows = "C:\\fixture\\output.json", value = { workspace: "C:\\fixture\\support" };
    const result = command.runWindowsSupportBridge({
      inputPosix, outputPosix, inputWindows, outputWindows, value,
      powershellPosix: "/fixture/powershell.exe", scriptWindows: "C:\\repo\\support.ps1",
      environment: { ONEAPI_ROOT: oneApiRoot, MOM_NATIVE_PERL_ROOT: nativePerlRoot, WSLENV: "UNRELATED/p:ONEAPI_ROOT/p" },
    }, {
      windowsPathToWsl: file => file === inputWindows ? inputPosix : outputPosix,
      spawn(executable, args, options) {
        assert.equal(executable, "/fixture/powershell.exe");
        assert.deepEqual(args.slice(-4), [ "-InputFile", inputWindows, "-OutputFile", outputWindows ]);
        assertFields(options, { shell: false, stdio: "inherit" });
        assertFields(options.env, { WSLENV: relayEnvironment, ONEAPI_ROOT: oneApiRoot, MOM_NATIVE_PERL_ROOT: nativePerlRoot });
        assert.deepEqual(readJson(inputPosix), value);
        writeJson(outputPosix, { accepted: true });
        return { status: 0 };
      },
    });
    assert.deepEqual(result, { accepted: true });

    const jsonFile = writeFile(path.join(base, "bridge.json"), '{"ok":true}\n');
    assert.deepEqual(command.readBoundedJson(jsonFile, 64), { ok: true });
    assert.throws(() => command.readBoundedJson(jsonFile, 4), /unbounded/);
    const link = path.join(base, "link.json");
    fs.symlinkSync(jsonFile, link);
    assert.throws(() => command.readBoundedJson(link, 64), /aliased/);
    writeFile(jsonFile, "{broken}");
    assert.throws(() => command.readBoundedJson(jsonFile, 64), /valid UTF-8/);

    const growing = writeFile(path.join(base, "growing.json"), "{}"), origRead = fs.readSync;
    let changed = false, capacity = 0;
    t.mock.method(fs, "readSync", (fd, buffer, offset, length, position) => {
      capacity = Math.max(capacity, buffer.length);
      if (!changed) { changed = true; fs.appendFileSync(growing, " ".repeat(128)); }
      return origRead(fd, buffer, offset, length, position);
    });
    assert.throws(() => command.readBoundedJson(growing, 16), /changed during its bounded read/);
    assert.equal(capacity, 17);
  });

  const wslOnly = { skip: process.platform === "win32" && "WSL coordinator fixture requires a Linux POSIX filesystem" };

  test("WSL coordinator runs the full graph and cleans up on success", wslOnly, async t => {
    const ok = workerFixture(t), result = await command.runLocalWindowsWslRelease(ok.input, ok.dependencies);
    const names = ok.f.calls.map(r => r.name);
    assert.equal(result.archive, "C:\\release\\mom-v1.2.3-win.zip");
    assertRows([[ "scope", "preflight" ], [ "node", "prerequisites" ], [ "bridge", "windows-sdk" ],
      [ "windows-sdk", "distribution" ], [ "distribution", "publish" ]], ([ earlier, later ]) =>
      assert.ok(names.indexOf(earlier) < names.indexOf(later)));
    assert.deepEqual(ok.f.calls.find(r => r.name === "prerequisites")?.args, [ ok.f.workspace, "3", "/fixture/esbuild" ]);
    assert.equal(ok.f.calls.find(r => r.name === "distribution")?.args[2], "3");
    assert.deepEqual(ok.f.calls.find(r => r.name === "windows-sdk")?.args, [ ok.f.workspace, ok.f.tools.cc, id, ok.f.coreArchive ]);
    assert.equal(fs.existsSync(path.join(ok.f.workspace, "windows-release-work")), false);
    assert.equal(Object.hasOwn(ok.f.bridgeResult, "runAttempt"), false);
  });

  test("WSL coordinator preserves a failed SDK stage and refuses to reuse it", wslOnly, async t => {
    const failed = workerFixture(t, { failSdk: true }), stage = path.join(failed.f.workspace, "windows-release-work");
    await assert.rejects(command.runLocalWindowsWslRelease(failed.input, failed.dependencies), /fixture SDK failure/);
    assert.equal(fs.statSync(stage).isDirectory(), true);
    await assert.rejects(command.runLocalWindowsWslRelease(failed.input, failed.dependencies), /Inspect preserved local Windows release stage/);
    assert.equal(fs.statSync(stage).isDirectory(), true);
  });

  fixtureTest("WSL coordinator gates prerequisites and verifies bridge results", workerFixture, wslOnly, async (gated) => {
    await assertRejectsEach(override => command.runLocalWindowsWslRelease(gated.input, { ...gated.dependencies, ...override }), [
      [{ verifyScope() { throw new Error("scope rejected"); } }, /scope rejected/ ],
      [{ observedNodeVersion: "v22.22.1" }, /pinned build Node/ ],
      [{ environment: { ...gated.dependencies.environment, MOM_NATIVE_BUILD_LOCK: "0" }}, /held Engineering build lock/ ],
      [{ environment: { ...gated.dependencies.environment, ONEAPI_ROOT: "relative" }}, /selected native oneAPI and Perl roots/ ],
    ]);
    assert.equal(gated.f.calls.some(r => r.name === "node" || r.name === "prerequisites"), false);

    const bridgeBounds = { supportWorkspace, exportWorkspace };
    const admitted = command.admitWindowsBridgeResult(gated.f.bridgeResult, bridgeBounds, gated.dependencies);
    assert.equal(admitted.controllerSupport.io.root, gated.f.windowsToPosix.get(gated.f.controllerSupport.io.root));
    assert.equal(admitted.controllerSupport.hermes.root, gated.f.windowsToPosix.get(gated.f.controllerSupport.hermes.root));
    assert.equal(admitted.coreArchive, gated.f.coreArchive);
    assert.throws(() => command.admitWindowsBridgeResult({ ...gated.f.bridgeResult, supportRetirementCandidates: []},
      bridgeBounds, gated.dependencies), /unknown or missing fields/);
    assert.throws(() => command.admitWindowsBridgeResult({
      ...gated.f.bridgeResult, coreReceipt: { ...gated.f.bridgeResult.coreReceipt, sha256: "f".repeat(64) },
    }, bridgeBounds, gated.dependencies), /failed WSL-side admission/);
  });
});

const { exportLocalWindowsSupport, exportOrAdmitLocalWindowsSupport } = local_1;
const io = require("../scripts/build-native-io");
const openssl = require("../scripts/build-native-openssl");
const hermes = require("../scripts/build-native-hermes");
const { fileHash: fileHash_1_1 } = require("../scripts/build-source-inputs");
const { writeIoSupport, writeHermesSupport } = require("./common/local-native-windows");

function fixture_1_2(t) {
  const root = plainTempDir(t, "mom-native-win-support-test-"),
    workspace = path.join(root, "workspace"), hermesSource = mkdir(path.join(root, "hermes-source"));
  const archiveFiles = writeFiles(path.join(root, "source"), [ "libuv.tar.gz", "zlib.tar.gz", "openssl.tar.gz" ]);
  const tool = name => writeFile(path.join(root, "tools", name));
  const files = {
    nodeGyp: tool("node-gyp.js"), msbuild: tool("msbuild.exe"), dumpbin: tool("dumpbin.exe"),
    python: tool("python.exe"), compiler: tool("icx-cl.exe"), cmake: tool("cmake.exe"), ninja: tool("ninja.exe"),
    git: tool("git.exe"), ar: tool("lib.exe"), link: tool("link.exe"), make: tool("nmake.exe"),
    perl: tool("perl.exe"), rc: tool("rc.exe"), tar: tool("tar.exe"),
  };
  const runtimeLibrary = writeArchive(path.join(root, "intel/compiler/lib/libircmt.lib")),
    runtimeLicense = writeFile(path.join(root, "intel/compiler/licenses/license.txt"));
  const runtimeEntries = [
    { name: "libircmt.lib", source: runtimeLibrary, path: "intel-runtime/lib/libircmt.lib",
      bytes: fs.statSync(runtimeLibrary).size, sha256: fileHash_1_1(runtimeLibrary), kind: "library" },
    { source: runtimeLicense, path: "intel-runtime/licenses/license.txt",
      bytes: fs.statSync(runtimeLicense).size, sha256: fileHash_1_1(runtimeLicense), kind: "license" },
  ];
  const options = {
    workspace,
    sources: {
      libuv: archiveFiles["libuv.tar.gz"], zlib: archiveFiles["zlib.tar.gz"],
      openssl: archiveFiles["openssl.tar.gz"], hermes: hermesSource,
    },
    tools: {
      core: { nodeGyp: files.nodeGyp, msbuild: files.msbuild, dumpbin: files.dumpbin, python: files.python, compiler: files.compiler },
      io: { cmake: files.cmake, cc: files.compiler, ninja: files.ninja },
      openssl: { ar: files.ar, cc: files.compiler, link: files.link, make: files.make, perl: files.perl, rc: files.rc, tar: files.tar },
      hermes: { git: files.git, cmake: files.cmake, cc: files.compiler, cxx: files.compiler, ninja: files.ninja },
    },
  };
  const pinnedHashes = new Map([
    [ options.sources.libuv, io.ioPins.libuv.sha256 ],
    [ options.sources.zlib, io.ioPins.zlib.sha256 ],
    [ options.sources.openssl, openssl.opensslPin.sha256 ],
    [ files.compiler, require("../runtime/windows-intel-runtime.json").compiler.sha256 ],
  ]);
  const hash = file => pinnedHashes.get(file) ?? fileHash_1_1(file);
  const dependencies = {
    platform: "win32", arch: "x64", hash,
    compilerProbe: () => undefined, gitProbe: () => undefined, runtimeEntries: () => runtimeEntries,
  };
  return { root, options, files, runtimeEntries, dependencies, hash };
}

test.describe("local native Windows support", () => {
  test("Windows support plan binds canonical source/tool paths and current public producer recipes", t => {
    const f = fixture_1_2(t), plan = local_1.windowsSupportPlan(f.options, f.dependencies);
    assert.equal(plan.paths.workspace, f.options.workspace);
    assert.equal(plan.hashes.libuv, io.ioPins.libuv.sha256);
    assertProperties(plan.hashes, { zlib: io.ioPins.zlib.sha256, openssl: openssl.opensslPin.sha256 });
    assert.equal(plan.io.output, path.join(plan.paths.io, plan.io.key));
    assert.equal(plan.openssl.output, path.join(plan.paths.openssl, plan.openssl.key));
    assert.equal(plan.hermes.output, path.join(plan.paths.hermes, plan.hermes.key));
    assert.equal(plan.hermes.runtimeEntries.length, 2);
    assert.ok(plan.selected.hermes.includes("build/lib/hermesvmlean_a.lib"));
    assert.throws(() => local_1.windowsSupportPlan({ ...f.options, workspace: f.root + "/../not-canonical" }, f.dependencies),
      /canonical native workspace/);
    assert.throws(() => local_1.windowsSupportPlan({
      ...f.options, tools: { ...f.options.tools, hermes: { ...f.options.tools.hermes, cc: f.files.cmake }},
    }, f.dependencies), /one selected Intel/);
    let probed = false;
    assert.throws(() => local_1.windowsSupportPlan(f.options, {
      ...f.dependencies, hash: file => file === f.files.compiler ? "0".repeat(64) : f.hash(file),
      compilerProbe() { probed = true; },
    }), /runtime catalog/);
    assert.equal(probed, false);
  });

  test("runtime export checks the compiler fingerprint, library and license together", t => {
    const { verifyIntelRuntimeSources } = require("../scripts/build-local-native-windows-support"),
      f = fixture_1_2(t), plan = local_1.windowsSupportPlan(f.options, f.dependencies),
      compiler = { path: f.files.compiler, sha256: f.hash(f.files.compiler) },
      runtime = f.runtimeEntries.map(entry => ({ path: entry.source, sha256: entry.sha256 }));
    verifyIntelRuntimeSources(plan, [ compiler, ...runtime ]);
    verifyIntelRuntimeSources(plan, [ ...runtime, compiler ]);
    assertThrowsEach(sources => verifyIntelRuntimeSources(plan, sources),
      [ runtime, [ compiler, ...runtime, compiler ], [ compiler, runtime[0] ],
        [{ ...compiler, sha256: sha256("changed") }, ...runtime ],
        [ compiler, { ...runtime[0], path: f.files.cmake }, runtime[1] ]], /runtime selection differs/);
  });

  test("producer admits unchanged content-addressed SDKs and keeps Core's existing cache lane", t => {
    const f = fixture_1_2(t), plan = local_1.windowsSupportPlan(f.options, f.dependencies);
    const calls = { io: 0, openssl: 0, hermes: 0, core: 0 }, coreEnvironments = [];
    const defaultEnvironment = { PATH: process.env["PATH"] || "" };
    let currentCore = null, coreGeneration = 0, idCounter = 0;
    const checkBuildEnv = env => {
      assertProperties(env, { MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2", OMP_NUM_THREADS: "2" });
    };
    const coreIdentity = (descriptor, env) => sha256(JSON.stringify([ fileHash_1_1(descriptor), fileHash_1_1(f.files.msbuild), env["PATH"] ]));
    const dependencies = {
      ...f.dependencies, environment: defaultEnvironment,
      id: () => `00000000-0000-4000-8000-${String(++idCounter).padStart(12, "0")}`,
      admitIo: out => ({ receipt: path.join(out, "result.json"), libraries: [ path.join(out, "lib/uv_a.lib"), path.join(out, "lib/zlibstatic.lib") ], include: path.join(out, "include") }),
      admitOpenSsl: out => ({ receipt: path.join(out, "result.json"), include: path.join(out, "include"), libraries: [ path.join(out, "lib/libcrypto.lib"), path.join(out, "lib/libssl.lib") ]}),
      buildIo(_archives, out, _tools, _jobs, env) {
        calls.io++; checkBuildEnv(env);
        writeFiles(out, { "include/uv.h": "fixture\n", "include/uv/win.h": "fixture\n", "lib/uv_a.lib": "!<arch>\n", "lib/zlibstatic.lib": "!<arch>\n" });
        writeJson(path.join(out, "result.json"), {
          inputs: { [f.options.sources.libuv]: io.ioPins.libuv.sha256, [f.options.sources.zlib]: io.ioPins.zlib.sha256 },
          fingerprints: plan.io.tools, recipe: plan.recipes.io, target: "win32", publicationQualified: false,
        });
      },
      buildOpenSsl(_archive, out, config, env) {
        calls.openssl++; checkBuildEnv(env);
        writeJson(path.join(out, "result.json"), {
          archive: { path: f.options.sources.openssl, sha256: openssl.opensslPin.sha256 },
          config: { sha256: sha256(JSON.stringify(config)) }, tools: plan.openssl.tools,
          recipe: plan.recipes.openssl, publicationQualified: false,
        });
      },
      buildHermes(source, out, tools, _jobs, env) {
        calls.hermes++; checkBuildEnv(env);
        const build = hermes.hermesSdkPlan(source, out, tools, 2, "win32");
        mkdir(path.join(out, "logs"));
        const license = writeFile(path.join(build.source, "LICENSE"), "test Hermes license\n");
        for (const [ name, artifact ] of Object.entries(build.artifacts)) {
          writeFile(artifact, name === "compiler" ? "fixture exe\n" : "!<arch>\n");
        }
        const sources = { LICENSE: fileHash_1_1(license) };
        const artifacts = Object.fromEntries(Object.entries(build.artifacts)
          .map(([ name, file ]) => [ name, { path: file, sha256: fileHash_1_1(file), bytes: fs.statSync(file).size }]));
        const cache = new Map([[ "CMAKE_HOME_DIRECTORY", build.source ], [ "CMAKE_CACHEFILE_DIR", build.build ], [ "CMAKE_GENERATOR", "Ninja" ]]);
        for (const arg of build.configure) {
          const match = arg.match(/^-D([^:=]+)(?::[^=]+)?=(.*)$/);
          if (match?.[1] && match[2] !== undefined) { cache.set(match[1], match[2]); }
        }
        writeFile(path.join(build.build, "CMakeCache.txt"), [ ...cache ].map(([ k, v ]) => `${k}:UNINITIALIZED=${v}`).join("\n") + "\n");
        writeFile(path.join(build.build, "build.ninja"));
        writeJson(path.join(out, "result.json"), {
          version: 1, target: "win32", pins: hermes.hermesPins, source: build.source, build: build.build,
          artifacts, fingerprints: plan.hermes.tools, sources, recipe: plan.recipes.hermes, buildOnly: true, publicationQualified: false,
        });
        writeJson(path.join(out, "before.json"), {
          pins: hermes.hermesPins, recipe: plan.recipes.hermes, fingerprints: plan.hermes.tools,
          sources, configure: build.configure, compile: build.compile,
        });
      },
      gitCommand: (_git, args) => ({
        status: 0, signal: null,
        stdout: args.at(-1) === "HEAD" ? hermes.hermesPins.revision : args.includes("--others") ? "" : args.includes("-z") ? "LICENSE\0" : "",
      }),
      buildCore(descriptor, out, env) {
        calls.core++; checkBuildEnv(env); coreEnvironments.push(env);
        const archive = writeArchive(path.join(out, "cpu-core.lib"), "1"), archiveSha256 = fileHash_1_1(archive);
        const identity = coreIdentity(descriptor, env), stateSha256 = sha256(`${identity}:${++coreGeneration}`);
        const producer = {
          descriptorSha256: fileHash_1_1(descriptor), objectSha256: archiveSha256,
          archive: { path: archive, sha256: archiveSha256 },
          incremental: { stateSha256, reason: env["MOM_NATIVE_CACHE"] || env["MOM_FORCE_REBUILD"] || "inputs unchanged" },
        };
        currentCore = { identity, stateSha256, archiveSha256 };
        writeJson(path.join(out, "inputs.json"), producer);
        return producer;
      },
      currentCoreAdmission(descriptor, _prospectiveOut, env) {
        const identity = coreIdentity(descriptor, env), reusable = currentCore?.identity === identity;
        return { reusable, descriptorSha256: fileHash_1_1(descriptor), ...(reusable && currentCore ? currentCore : {}) };
      },
      auditCore({ output: out }) {
        const archive = path.join(out, "cpu-core.lib"), receiptFile = path.join(out, "inputs.json");
        return { archive, receiptFile, archiveSha256: fileHash_1_1(archive), receiptSha256: fileHash_1_1(receiptFile) };
      },
    };

    const first = local_1.buildLocalNativeWindowsSupport(f.options, dependencies),
      second = local_1.buildLocalNativeWindowsSupport(f.options, dependencies);
    assert.deepEqual(calls, { io: 1, openssl: 1, hermes: 1, core: 1 });
    assert.deepEqual(first.reused, { io: false, openssl: false, hermes: false, core: false });
    assert.deepEqual(second.reused, { io: true, openssl: true, hermes: true, core: true });
    assert.equal(second.core.output, first.core.output);
    assert.equal(fs.readFileSync(second.core.receipt, "utf8"), fs.readFileSync(first.core.receipt, "utf8"));
    assert.equal(first.coreCache.reason, "inputs unchanged");
    assert.equal(second.coreCache.reason, "inputs unchanged");
    assert.equal(coreEnvironments[0]?.["MOM_NATIVE_CACHE"], undefined);
    assert.equal(coreEnvironments[0]?.["MOM_FORCE_REBUILD"], undefined);
    assert.deepEqual(second.io.libraries, [ path.join(plan.io.output, "lib/uv_a.lib"), path.join(plan.io.output, "lib/zlibstatic.lib") ]);
    assert.equal(second.hermes.hermes.source, path.join(plan.hermes.output, "source"));
    assert.equal(second.hermes.intelRuntime.libraries["libircmt.lib"], f.runtimeEntries[0]?.source);
    assert.ok(second.managedOutputCandidates.io.some(r => r.current));
    assert.equal(second.managedOutputCandidates.core.length, 1);
    assert.equal(second.managedOutputCandidates.core.filter(r => r.current).length, 1);

    writeFile(f.files.msbuild, "changed MSBuild tool input\n");
    const changed = local_1.buildLocalNativeWindowsSupport(f.options, dependencies),
      changedWarm = local_1.buildLocalNativeWindowsSupport(f.options, dependencies);
    assert.equal(calls.core, 2);
    assert.notEqual(changed.core.output, second.core.output);
    assert.equal(changedWarm.core.output, changed.core.output);
    assert.equal(changedWarm.reused.core, true);
    assert.equal(local_1.managedCoreCandidates(plan.paths.coreRuns, changedWarm.core.output).length, 2);

    const stableAdmission = dependencies.currentCoreAdmission;
    const admissionState = { count: 0 };
    dependencies.currentCoreAdmission = (desc, out, env) => {
      const admitted = stableAdmission(desc, out, env);
      return ++admissionState.count === 2 ? { ...admitted, stateSha256: "d".repeat(64) } : admitted;
    };
    assert.throws(() => local_1.buildLocalNativeWindowsSupport(f.options, dependencies), /cache changed during/i);
    assert.equal(calls.core, 2);

    for (const outputFile of [ changedWarm.core.archive, changedWarm.core.receipt ]) {
      const original = fs.readFileSync(outputFile);
      admissionState.count = 0;
      dependencies.currentCoreAdmission = (desc, out, env) => {
        const admitted = stableAdmission(desc, out, env);
        if (++admissionState.count === 2) { fs.appendFileSync(outputFile, "tampered during re-admission\n"); }
        return admitted;
      };
      assert.throws(() => local_1.buildLocalNativeWindowsSupport(f.options, dependencies), /changed during cache re-admission/i);
      assert.equal(calls.core, 2);
      writeFile(outputFile, original);
    }
    dependencies.currentCoreAdmission = stableAdmission;

    fs.unlinkSync(changedWarm.core.archive);
    assert.throws(() => local_1.buildLocalNativeWindowsSupport(f.options, dependencies), /ENOENT|archive|output|admission/i);
    writeArchive(changedWarm.core.archive, "1");
    fs.unlinkSync(changedWarm.core.receipt);
    assert.throws(() => local_1.buildLocalNativeWindowsSupport(f.options, dependencies), /ENOENT|receipt|output/i);
    assert.equal(calls.core, 2);

    for (const [ control, value ] of [[ "MOM_NATIVE_CACHE", "0" ], [ "MOM_FORCE_REBUILD", "1" ]]) {
      dependencies.environment = { ...defaultEnvironment, [control]: value };
      const explicit = local_1.buildLocalNativeWindowsSupport(f.options, dependencies);
      assert.equal(explicit.coreCache.reason, value);
      assert.equal(coreEnvironments.at(-1)?.[control], value);
    }
    assert.equal(calls.core, 4);
    assert.equal(local_1.managedCoreCandidates(plan.paths.coreRuns, second.core.output).length, 4);
  });

  test("retires stale outputs without following links and refuses occupied invalid SDK paths", t => {
    const root = tempDir(t, "mom-native-win-support-retire-"),
      outside = writeFile(path.join(root, "outside/keep.txt")),
      ioParent = path.join(root, "io"), coreParent = path.join(root, "core"),
      current = writeFile(path.join(ioParent, "a".repeat(64), "receipt.json")),
      stale = writeFile(path.join(ioParent, "b".repeat(64), "receipt.json")),
      currentCore = writeFile(path.join(coreParent, "00000000-0000-4000-8000-000000000001/inputs.json")),
      staleCore = writeFile(path.join(coreParent, "00000000-0000-4000-8000-000000000002/inputs.json"));
    fs.symlinkSync(path.dirname(outside), path.join(path.dirname(stale), "link"), "dir");
    const retired = local_1.retireManagedOutputs({
      io: local_1.managedOutputCandidates(ioParent, path.dirname(current)), openssl: [], hermes: [],
      core: local_1.managedCoreCandidates(coreParent, path.dirname(currentCore)),
    });
    assert.deepEqual(retired.io.map(r => r.root), [ path.dirname(stale) ]);
    assert.deepEqual(retired.core.map(r => r.root), [ path.dirname(staleCore) ]);
    assert.ok(fs.existsSync(current) && fs.existsSync(currentCore) && fs.existsSync(outside));
    assert.ok(!fs.existsSync(path.dirname(stale)) && !fs.existsSync(path.dirname(staleCore)));

    const f = fixture_1_2(t), plan = local_1.windowsSupportPlan(f.options, f.dependencies);
    local_1.admitWindowsSupportWorkspace(plan.paths.workspace, "win32");
    mkdir(plan.io.output);
    const buildCalls = [];
    assert.throws(() => local_1.buildLocalNativeWindowsSupport(f.options, {
      ...f.dependencies, environment: { PATH: process.env["PATH"] || "" }, buildIo() { buildCalls.push("build"); },
    }));
    assert.deepEqual(buildCalls, []);
  });
});

const bridge = fs.readFileSync(path.resolve(__dirname, "../scripts/build-local-native-windows-support.ps1"), "utf8");

describe("Native Windows support PowerShell bridge", () => {
  test("composes public tool roles in-process and invokes the strict Node CLI", () => {
    assert.match(bridge, /\[string\]\$InputFile/);
    assert.match(bridge, /\[string\]\$OutputFile/);
    assert.match(bridge, /\. \(Join-Path \$PSScriptRoot 'native-windows-tools\.ps1'\)/);
    assert.match(bridge, /Get-MomNativeWindowsBuildTools -Role core/);
    assert.match(bridge, /Get-MomNativeWindowsBuildTools -Role io/);
    assert.match(bridge, /Get-MomNativeWindowsBuildTools -Role hermes/);
    assert.match(bridge, /openssl = \$ioTools\.openssl/);
    assert.match(bridge, /\$OutputEncoding = \$utf8/);
    assert.match(bridge, /\[Console\]::OutputEncoding = \$utf8/);
    assert.match(bridge, /\$toolsJson \| & \$nodePath \$commandScript --run \$InputFile \$OutputFile/);
    assert.match(bridge, /\$nodePath = Get-MomNativeBuildNode/);
    assert.ok(bridge.indexOf("Get-MomNativeBuildNode") < bridge.indexOf("Get-MomNativeWindowsBuildTools -Role core"));
    assert.doesNotMatch(bridge, /\b(?:Invoke-Expression|Start-Process|winget|choco|Invoke-WebRequest)\b/i);
  });
});

function treeState(root) {
  const rows = [], visit = directory => {
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
      const file = path.join(directory, entry.name), stat = fs.lstatSync(file);
      rows.push([ path.relative(root, file).split(path.sep).join("/"), stat.dev, stat.ino, stat.size, stat.mtimeMs ]);
      if (entry.isDirectory()) { visit(file); }
    }
  };
  visit(root);
  return rows.sort(([ a ], [ b ]) => a.localeCompare(b));
}

function fixture_2_1(t) {
  const base = plainTempDir(t, "mom-local-win-export-"), producer = path.join(base, "producer"),
    hermesRoot = path.join(producer, "hermes-sdk"), sourceRoot = mkdir(path.join(producer, "hermes-bare")),
    { io, openssl, sslConfig, license, ioFetch, opensslFetch } =
      writeIoSupport(producer, path.join(base, "provenance")),
    { hermes, tools, hermesFetch, hermesRoots } =
      writeHermesSupport(hermesRoot, path.join(base, "wsl-receipts"), "/tmp/mom-native-hermes-source/roots/hermes"),
    sourceReceipts = { ioFetch, opensslFetch, hermesFetch, hermesRoots },
    sslAdmissionFiles = {
      ...Object.fromEntries(Object.entries(openssl.artifacts).map(([ name, hash ]) => [
        path.join(openssl.root, name), hash,
      ])),
      [license]: fileHash_1_1(license), [openssl.receipt]: fileHash_1_1(openssl.receipt),
    };

  const admit = ({ receipt, artifacts }) => ({ receipt, receiptSha256: fileHash_1_1(receipt), artifacts });
  const admitIo = () => admit(io), admitOpenSsl = () => ({ ...admit(openssl), files: sslAdmissionFiles }),
    admitHermes = () => ({ ...hermes, runtimeEntries: []});
  const sources = {
    libuv: write(path.join(base, "libuv.tar.gz"), "archive placeholder"),
    zlib: write(path.join(base, "zlib.tar.gz"), "archive placeholder"),
    openssl: write(path.join(base, "openssl.tar.gz"), "archive placeholder"),
    hermes: sourceRoot,
  };
  const support = {
    workspace: producer,
    plan: {
      sources, io: { output: io.root, key: sha("io generation") },
      openssl: { output: openssl.root, key: sha("OpenSSL generation"), config: sslConfig },
      hermes: { output: hermesRoot, key: sha("Hermes generation"), runtimeEntries: []},
      tools: { hermes: tools },
      selected: { hermes: [
        "source/LICENSE", "source/include", "source/API", "source/public", "build/lib/config",
        "build/lib/hermesvmlean_a.lib", "build/jsi/jsi.lib",
        "build/external/boost/boost_1_86_0/libs/context/boost_context.lib", "before.json", "result.json",
      ]},
    },
    io: { root: io.root, ...admitIo() },
    openssl: { root: openssl.root, ...admitOpenSsl() },
    hermes: { root: hermesRoot, ...admitHermes() },
  };
  const roots = { io: path.join(base, "export/io"), hermes: path.join(base, "export/hermes") },
    cache = path.join(base, "support-cache");
  mkdir(path.dirname(roots.io));
  const dependencies = {
    planSupport: () => support.plan, admitIo, admitOpenSsl, admitHermes,
    id: () => "00000000-0000-4000-8000-000000000002",
  };
  return {
    base, support, cache, dependencies, sourceFiles: sourceReceipts,
    ioReceipt: io.receipt, sslReceipt: openssl.receipt, hermesReceipt: hermes.receipt,
    admit: (workspace = cache) => exportOrAdmitLocalWindowsSupport(support, { workspace, sourceReceipts }, dependencies),
    options: { localBuildId: "00000000-0000-4000-8000-000000000001", roots, sourceReceipts },
  };
}

test.describe("local Windows support export", () => {
  test("exports selected I/O and Hermes closures with unchanged producer/source receipts", t => {
    const f = fixture_2_1(t), originalHashes = fileHashes(Object.values(f.sourceFiles)), result = exportLocalWindowsSupport(f.support, f.options);
    assert.equal(result.localBuildId, f.options.localBuildId);
    for (const kind of [ "io", "hermes" ]) {
      assert.equal(result[kind].admitted.kind, kind);
      assert.equal(result[kind].admitted.localBuildId, f.options.localBuildId);
    }
    assert.equal(fileHash_1_1(f.ioReceipt), result.io.admitted.files[path.join(result.io.root, "io-sdk/result.json")]);
    assert.equal(fileHash_1_1(f.sslReceipt), result.io.admitted.files[path.join(result.io.root, "openssl-sdk/result.json")]);
    assert.equal(fileHash_1_1(f.hermesReceipt), result.hermes.admitted.files[path.join(result.hermes.root, "hermes/result.json")]);
    assert.deepEqual(fileHashes(Object.values(f.sourceFiles)), originalHashes);
    assert.equal(fs.existsSync(path.join(result.io.root, "openssl-sdk/bin/openssl.exe")), false);
    assert.equal(fs.existsSync(path.join(result.hermes.root, "hermes/build/bin/shermes.exe")), false);
  });

  test("rejects changed SDK outputs, missing source proofs, mismatched Hermes plans and false source revisions", t => {
    for (const [ mutate, pattern, absentRoots ] of [
      [ f => write(path.join(f.support.io.root, "lib/uv_a.lib"), "changed archive"), /changed/, [ "io" ]],
      [ f => fs.unlinkSync(f.options.sourceReceipts.hermesRoots), /Original source receipt/, [ "hermes" ]],
      [ f => {
        f.support.plan.hermes.runtimeEntries = [{
          kind: "library", name: "libiomp5md.lib", source: "C:\\runtime\\libiomp5md.lib",
          path: "intel-runtime/lib/libiomp5md.lib", bytes: 10, sha256: sha("runtime"),
        }];
      }, /Hermes support plan/, [ "io", "hermes" ]],
      [ f => editJson(f.options.sourceReceipts.hermesFetch, r => { r.components.hermes.revision = "0".repeat(40); }, true),
        /Hermes source receipt|pinned original source/, []],
    ]) {
      const f = fixture_2_1(t);
      mutate(f);
      assert.throws(() => exportLocalWindowsSupport(f.support, f.options), pattern);
      for (const kind of absentRoots) { assert.equal(fs.existsSync(f.options.roots[kind]), false); }
    }
  });

  test("exports once, readmits unchanged generations and retires stale generations without following links", t => {
    const f = fixture_2_1(t), fresh = f.admit(), before = treeState(f.cache), warm = f.admit();
    assert.equal(fresh.reused, false);
    assert.equal(warm.reused, true);
    assert.match(fresh.generationKey, /^[a-f0-9]{64}$/);
    assertProperties(warm, { generationKey: fresh.generationKey, localBuildId: f.dependencies.id() });
    assert.equal(warm.io.admitted.localBuildId, warm.localBuildId);
    assert.equal(warm.hermes.admitted.localBuildId, warm.localBuildId);
    assert.deepEqual(treeState(f.cache), before);
    assert.deepEqual(warm.retirementCandidates, []);

    const outside = write(path.join(f.base, "outside/keep.txt"), "not owned by the export cache\n");
    fs.symlinkSync(path.dirname(outside), path.join(fresh.io.root, "outside-link"), "junction");
    editJson(f.options.sourceReceipts.ioFetch, r => { r.fetcherSha256 = sha("a newer source-fetch run"); }, true);
    f.dependencies.readHandoff = (root, expected) => {
      if (root.includes(fresh.generationKey)) { throw new Error("historical recipe is no longer current"); }
      return require("../scripts/build-local-native-windows-support-command").windowsLocalControllerHandoffInputs(root, expected);
    };
    const second = f.admit();
    assert.notEqual(second.generationKey, fresh.generationKey);
    assert.deepEqual(second.retirementCandidates.map(r => r.generationKey), [ fresh.generationKey ]);
    assert.equal(fs.existsSync(path.join(f.cache, fresh.generationKey)), false);
    assert.equal(fs.readFileSync(outside, "utf8"), "not owned by the export cache\n");
    assert.equal(fs.existsSync(path.join(f.cache, second.generationKey, "commit.json")), true);
    assert.equal(f.admit().reused, true);
  });

  test("rejects drifted cached payloads, unknown/partial generations, overlapping caches and external hard links", t => {
    const drifted = fixture_2_1(t), cached = drifted.admit(), root = cached.io.root,
      artifact = write(path.join(root, "io-sdk/lib/uv_a.lib"), "!<arch>\nchanged cached bytes"),
      receiptFile = path.join(root, "io-sdk/result.json"), handoffFile = cached.io.handoff;
    editJson(receiptFile, r => { r.artifacts["lib/uv_a.lib"] = fileHash_1_1(artifact); }, true);
    editJson(handoffFile, handoff => {
      const rows = new Map(handoff.files.map(row => [ row.path, row ]));
      rows.set("io-sdk/lib/uv_a.lib", { path: "io-sdk/lib/uv_a.lib", bytes: fs.statSync(artifact).size, sha256: fileHash_1_1(artifact) });
      rows.set("io-sdk/result.json", { path: "io-sdk/result.json", bytes: fs.statSync(receiptFile).size, sha256: fileHash_1_1(receiptFile) });
      handoff.producers[0].receiptSha256 = fileHash_1_1(receiptFile);
      handoff.files = [ ...rows.values() ].sort((a, b) => a.path.localeCompare(b.path));
    }, true);
    editJson(path.join(drifted.cache, cached.generationKey, "commit.json"), c => { c.handoffSha256.io = fileHash_1_1(handoffFile); }, true);
    assert.throws(() => drifted.admit(), /differs from current original producer inputs/);

    const unknown = fixture_2_1(t);
    unknown.admit();
    write(path.join(unknown.cache, "unfinished/partial.json"), "{}");
    assert.throws(() => unknown.admit(), /unknown or excessive entries/);

    const partial = fixture_2_1(t);
    partial.admit();
    mkdir(path.join(partial.cache, sha("incomplete generation")));
    assert.throws(() => partial.admit(), /incomplete or contains unknown entries/);

    const overlap = fixture_2_1(t), overlapDir = path.join(overlap.support.workspace, "exports");
    assert.throws(() => overlap.admit(overlapDir), /outside the checkout, producers and source receipts/);
    assert.equal(fs.existsSync(overlapDir), false);

    const linked = fixture_2_1(t), linkedCache = linked.admit();
    fs.linkSync(path.join(linkedCache.io.root, "io-sdk/lib/uv_a.lib"), path.join(linked.base, "cached-alias.lib"));
    assert.throws(() => linked.admit(), /regular-file bounds/);
  });
});
