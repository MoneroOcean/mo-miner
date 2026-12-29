"use strict";

const { test, assert, fs, path, spawnSync, assertAbsent, assertFields, assertIncludes, assertProperties,
  assertThrowsEach, fixtureTests, mkdir, plainTempDir, readJson, withEnv, writeFile, writeJson, os, testRows,
  describe, fixtureTest, rewriteReadOnly, fileHashes, tempDir, testCases } = require("./common/host-test");
const { fakeSupportTools, fakeLocalTools, controllerSupport: supportFixture, windowsLlvmFixture, workspaceFixture,
  toolsFixture, hostSdk, coordinator, localBuildId, assertScopeFirst, write,
  traceStages } = require("./common/local-native-windows");
const { buildLocalNativeSdk, buildLocalNativeSupportSdk, buildLocalCompilerInputs,
  localCompilerContextFromWorkspace, stageLocalCompilerInputs, prepareOrAdmitLinuxSources,
  prepareOrAdmitWindowsSources, main, workspaceOption, localDpcppCudaRoots, admitWorkspace, readConfigureState,
  cgroupMemoryPaths, verifyMemoryLimits, trustedSystemdRun, supportPaths, scopedInvoker, localBuildJobs,
  ciRecipeJobs, localMemoryMax, recordedParallelJobs } = require("../scripts/build-local-native-sdk");
const { archiveName } = require("../scripts/native-llvm-sdk");
const { fileHash } = require("../scripts/build-source-inputs");
const { sdkComponents } = require("../scripts/prepare-native-sdk-sources");
const { localWindowsDpcppSdkPaths, buildLocalNativeWindowsDpcppSdk, localWindowsGpuTools,
  admitLocalWindowsDpcppGpuInputs, admitLocalWindowsGpuInputs,
  composeLocalWindowsGpuConfigs } = require("../scripts/build-local-native-windows-sdk");
const { wslText, selectWsl2Distribution, prepareWindowsWslRelease, prepareLocalWslNode,
  buildLocalNativeDistribution } = require("../scripts/build-local-native-command");
const { reviewedBuildNode } = require("../scripts/check-native-notices");

const linuxX64 = process.platform === "linux" && process.arch === "x64";
const repo = fs.realpathSync(path.resolve(__dirname, "..")), node = process.execPath, gib = 1024 ** 3;
const compilerNames = Object.keys(sdkComponents("compiler"));
const expectedPhases = [
  "llvm-foundation", "llvm-core-analysis", "llvm-core-optimization", "llvm-core-codegen",
  "llvm-x86", "llvm-nvptx", "llvm-amdgpu", "clang-base", "clang-sema", "clang-frontend", "lld", "tools",
];

function configuredReceipt(output) {
  return {
    version: 1, role: "linux-llvm21-source-sdk", stage: "configured",
    plan: {
      output, prefix: path.join(output, "sdk"),
      phases: expectedPhases.map(name => ({
        name, targets: [ "Support" ], artifacts: [ path.join(output, "build/libSupport.a") ],
      })),
    },
  };
}

function writeSources(output, target) {
  const prepared = Object.fromEntries(Object.keys(sdkComponents(target)).map(name => [ name, { root: mkdir(path.join(output, name)) }]));
  writeJson(path.join(output, "sources.json"), { version: 2, target, status: "PASS", prepared });
}

function fixture(t) {
  const root = plainTempDir(t, "mom-local-native-sdk-"), workspace = path.join(root, "native-sdk");
  admitWorkspace(workspace, repo);
  const compilerSources = path.join(workspace, "compiler-sources"), buildInputs = path.join(workspace, "llvm-inputs");
  const llvmOutput = path.join(workspace, "llvm21"), tools = fakeLocalTools(root, { symlinkIcx: true });
  writeSources(compilerSources, "compiler");
  writeFile(path.join(buildInputs, archiveName), "fixture archive\n");
  return { root, workspace, compilerSources, buildInputs, llvmOutput, tools, paths: supportPaths(workspace) };
}

function context(f) {
  writeJson(path.join(f.llvmOutput, "result.json"), { version: 1, role: "immutable LLVM fixture" });
  writeFile(path.join(f.llvmOutput, "sentinel.txt"), "completed LLVM state remains immutable\n");
  return {
    workspace: f.workspace, compilerFetch: path.join(f.workspace, "compiler-fetch"),
    compilerSources: f.compilerSources, buildInputs: f.buildInputs, llvmSdk: f.llvmOutput,
  };
}

function mockRun(tools, options = {}) {
  const calls = [], empty = Buffer.alloc(0);
  function run(command, args, settings) {
    const label = settings.label, child = args.includes("--") ? args.slice(args.indexOf("--") + 1) : args;
    calls.push({ command, args, label, child });
    assert.equal(settings.env["MOM_AOT_BUILD_ONLY"], "1");
    assert.equal(command, tools.systemdRun);
    assertIncludes(args, [ "--scope", "--quiet", "--property=MemoryMax=" + localMemoryMax(settings.env), "--property=MemorySwapMax=0" ]);
    assert.ok(!args.includes("--wait"));
    assert.equal(child[0], node);
    if (label === "systemd memory-limit preflight") {
      assert.deepEqual(child.slice(1, 3), [ path.join(repo, "scripts/build-local-native-sdk.js"), "--memory-probe" ]);
    }
    if (label === options.failLabel) { throw new Error(label + " fixture failure"); }
    if (label === "LLVM 21 configure") {
      const out = mkdir(child[4] || "");
      writeJson(path.join(out, "configured.json"), configuredReceipt(out));
    } else if (label.startsWith("LLVM 21 build phase ")) {
      const phase = label.slice("LLVM 21 build phase ".length), out = child[3] || "";
      writeFile(path.join(out, `phase-${phase}.json`), "public phase command fixture\n");
      if (phase === "tools") { writeFile(path.join(out, "build-complete.json"), "public build completion fixture\n"); }
    } else if (label === "LLVM 21 install") {
      writeFile(path.join(child[3] || "", "install.json"), "public install command fixture\n");
    } else if (label === "LLVM 21 audit") {
      writeFile(path.join(child[3] || "", "result.json"), "public admission command fixture\n");
    } else if (label === "pinned Linux source preparation and re-admission") {
      const out = mkdir(supportPaths(child[3] || "").linuxSources);
      if (!fs.existsSync(path.join(out, "sources.json"))) {
        writeJson(path.join(out, "sources.json"), { version: 2, target: "linux", status: "PASS", prepared: {}});
      }
    } else if ([ "pinned Hermes source fetch", "static I/O SDK producer" ].includes(label)) {
      if (child[4]) { mkdir(child[4]); }
    } else if ([
      "pinned I/O source archive fetch", "pinned zstd source archive fetch", "static Hermes SDK producer",
      "static OpenSSL SDK producer", "static zstd SDK producer", "static OpenMP SDK producer",
    ].includes(label)) {
      if (child[3]) { mkdir(child[3]); }
    }
    options.afterRun?.(label, child);
    return { pid: 1, output: [ empty, empty, empty ], stdout: empty, stderr: empty, status: 0, signal: null };
  }
  return { run, calls };
}

test("checks cgroup-v2 limits and maps the current process into its mounted scope", () => {
  assert.deepEqual(
    cgroupMemoryPaths("0::/user.slice/user-1000.slice/app.scope\n", "31 22 0:30 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n"),
    {
      memory: "/sys/fs/cgroup/user.slice/user-1000.slice/app.scope/memory.max",
      swap: "/sys/fs/cgroup/user.slice/user-1000.slice/app.scope/memory.swap.max",
    },
  );
  assert.throws(() => cgroupMemoryPaths("0::/system.slice/worker.scope\n",
    "31 22 0:30 /user.slice /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"), /outside the mounted/);
  assert.throws(() => cgroupMemoryPaths("0::/user.slice/../../system.slice\n",
    "31 22 0:30 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"), /not canonical/);
  assert.doesNotThrow(() => verifyMemoryLimits(String(4 * gib), "0", 4 * gib));
  assert.doesNotThrow(() => verifyMemoryLimits(String(46 * gib), "0", 46 * gib));
  assertThrowsEach(([ mem, swap ]) => verifyMemoryLimits(mem, swap, 4 * gib), [
    [[ "max", "0" ], /memory\.max <= 4 GiB[\s\S]*\(read "max" and "0"\)/ ],
    [[ String(4 * gib + 1), "0" ], /memory\.max <= 4 GiB/ ],
    [[ "2147483648", "1" ], /memory\.max <= 4 GiB/ ],
  ]);
});

test("MOM_BUILD_JOBS selects local parallelism and sizes the aggregate memory scope", () => {
  for (const [ env, expected ] of [[{}, 2 ], [{ MOM_BUILD_JOBS: "" }, 2 ], [{ MOM_BUILD_JOBS: "1" }, 1 ], [{ MOM_BUILD_JOBS: "16" }, 16 ]]) {
    assert.equal(localBuildJobs(env), expected);
  }
  assertThrowsEach(value => localBuildJobs({ MOM_BUILD_JOBS: value }),
    [ "0", "17", "08", "2.5", " 4", "four" ], /MOM_BUILD_JOBS as an integer in 1\.\.16/);
  assert.deepEqual([ 1, 2, 3, 4, 16 ].map(ciRecipeJobs), [ 2, 2, 2, 4, 4 ]);
  assert.equal(localMemoryMax({}, 64 * gib), 4 * gib);
  assert.equal(localMemoryMax({ MOM_BUILD_JOBS: "1" }, 64 * gib), 4 * gib);
  assert.equal(localMemoryMax({ MOM_BUILD_JOBS: "3" }, 64 * gib), 7 * gib);
  assert.equal(localMemoryMax({ MOM_BUILD_JOBS: "16" }, 64 * gib), 46 * gib);
  assert.throws(() => localMemoryMax({ MOM_BUILD_JOBS: "16" }, 32 * gib),
    /MOM_BUILD_JOBS=16 needs a 46 GiB memory scope, but this host has 32\.0 GiB/);
  assert.equal(recordedParallelJobs([ "/usr/bin/cmake", "--build", "/b", "--parallel", "12", "--target", "x" ]), 12);
  assertThrowsEach(recordedParallelJobs,
    [ undefined, [ "/usr/bin/cmake", "--build", "/b" ], [ "--parallel" ], [ "--parallel", "0" ]],
    /does not record its build parallelism/);
});

const sdkTest = fixtureTests({}, fixture);

sdkTest("validates workspace markers and --workspace CLI options", ({ workspace }) => {
  const file = path.join(workspace, ".mom-native-sdk-workspace.json");
  fs.linkSync(file, file + ".link");
  assert.throws(() => admitWorkspace(workspace, repo), /unmarked/);
  fs.unlinkSync(file + ".link");
  fs.truncateSync(file, 8 * 1024 ** 2 + 1);
  assert.throws(() => admitWorkspace(workspace, repo), /unmarked/);

  assert.equal(workspaceOption([ "--workspace", "/cache/native-sdk" ], "support"), "/cache/native-sdk");
  assert.equal(workspaceOption([ "--workspace", "/old", "--workspace", "/new" ], "source-llvm"), "/new");
  assert.throws(() => workspaceOption([ "--workspace" ], "compiler-inputs"), /Unknown or incomplete compiler-inputs option: --workspace/);
  assert.throws(() => workspaceOption([ "--jobs", "2" ], "support"), /Unknown or incomplete support option: --jobs/);
});

test.describe("local Linux source/LLVM bootstrap slice", { skip: !linuxX64 }, () => {
  test("full release children retain the proven aggregate scope and ignore PATH shims for systemd-run", t => {
    const order = [], env = { MOM_LOCAL_NATIVE_SCOPE: "1" };
    const run = (command, args, settings) => {
      order.push("run");
      assert.equal(command, process.execPath);
      assert.deepEqual(args, [ "--fixture" ]);
      assert.equal(settings.env, env);
      return { pid: 1, output: [], stdout: Buffer.alloc(0), stderr: Buffer.alloc(0), status: 0, signal: null };
    };
    scopedInvoker({ systemdRun: "/must-not-launch" }, env, run, () => order.push("prove"))("fixture", process.execPath, [ "--fixture" ]);
    assert.deepEqual(order, [ "prove", "run" ]);
    assert.throws(() => scopedInvoker({ systemdRun: "/must-not-launch" }, env, run, () => {
      throw new Error("unbounded parent");
    })("fixture", process.execPath, [ "--fixture" ]), /unbounded parent/);
    assert.deepEqual(order, [ "prove", "run" ]);

    const f = fixture(t), shimDir = path.join(f.root, "path-shim");
    writeFile(path.join(shimDir, "systemd-run"), "#!/bin/sh\nexit 0\n", 0o755);
    withEnv({ PATH: shimDir }, () => {
      let selected;
      try { selected = trustedSystemdRun(); } catch (error) {
        t.skip(error instanceof Error ? error.message : String(error));
        return;
      }
      assert.equal(selected, "/usr/bin/systemd-run");
    });
  });

  sdkTest("parses the public configured receipt phase shape without inventing build evidence", f => {
    const file = writeJson(path.join(f.llvmOutput, "configured.json"), configuredReceipt(f.llvmOutput));
    assert.deepEqual(readConfigureState(file, f.llvmOutput), { phases: expectedPhases, prefix: path.join(f.llvmOutput, "sdk") });
    for (const badName of [ "unreviewed-target", "llvm-foundation" ]) {
      const bad = configuredReceipt(f.llvmOutput);
      bad.plan.phases[1].name = badName;
      writeJson(file, bad);
      assert.throws(() => readConfigureState(file, f.llvmOutput), /generated build-phase list/);
    }
    fs.unlinkSync(file);
    assert.throws(() => readConfigureState(file, f.llvmOutput), /partial output is preserved/);
  });

  function bootstrap(t, { jobs, ...options } = {}) {
    const f = fixture(t), { calls, run } = mockRun(f.tools, options);
    const environment = { PATH: "/usr/bin", ...(jobs && { MOM_BUILD_JOBS: jobs }) };
    const labels = () => calls.map(row => row.label);
    return {
      ...f, calls, labels, phases: () => labels().filter(label => label.startsWith("LLVM 21 build phase ")),
      configure: () => writeJson(path.join(f.llvmOutput, "configured.json"), configuredReceipt(f.llvmOutput)),
      build: () => buildLocalNativeSdk({ workspace: f.workspace }, { tools: f.tools, run, environment }),
    };
  }

  test("runs fresh, resumed and reused LLVM slices while rejecting out-of-order phases", t => {
    const fresh = bootstrap(t, { jobs: "1" });
    const freshRes = fresh.build();
    const configure = fresh.calls.find(row => row.label === "LLVM 21 configure");
    assert.ok(configure);
    const { child } = configure;
    assert.equal(child[8], fresh.tools.cxx);
    assert.equal(path.basename(child[8] || ""), "icpx");
    assert.equal(child[9], "1");
    assertFields(freshRes, { jobs: 1, memoryMax: 4 * gib, llvmResumed: false, llvmReused: false });
    assert.deepEqual(fresh.phases(), expectedPhases.map(name => "LLVM 21 build phase " + name));

    const resumed = bootstrap(t);
    resumed.configure();
    writeFile(path.join(resumed.llvmOutput, "phase-llvm-foundation.json"), "admitted earlier phase fixture\n");
    const sentinel = writeFile(path.join(resumed.llvmOutput, "unknown-preserved.log"), "preserve stale/unrecognized data\n");
    const resResult = resumed.build();
    assertFields(resResult, { llvmResumed: true, llvmReused: false });
    assert.deepEqual(resumed.phases(), expectedPhases.slice(1).map(name => "LLVM 21 build phase " + name));
    assert.equal(resumed.calls.at(-1)?.label, "LLVM 21 source SDK re-admission");
    assert.equal(fs.readFileSync(path.join(resumed.llvmOutput, "phase-llvm-foundation.json"), "utf8"), "admitted earlier phase fixture\n");
    assert.equal(fs.readFileSync(sentinel, "utf8"), "preserve stale/unrecognized data\n");

    const gap = bootstrap(t);
    gap.configure();
    const later = writeFile(path.join(gap.llvmOutput, "phase-tools.json"), "preserve out-of-order receipt\n");
    assert.throws(gap.build, /not a contiguous prefix/);
    assert.deepEqual(gap.phases(), []);
    assert.equal(fs.readFileSync(later, "utf8"), "preserve out-of-order receipt\n");

    const reused = bootstrap(t);
    writeFile(path.join(reused.llvmOutput, "result.json"), "admitted output fixture\n");
    assert.equal(reused.build().llvmReused, true);
    assert.deepEqual(reused.labels(),
      [ "systemd memory-limit preflight", "compiler source re-admission", "LLVM 21 source SDK re-admission" ]);
  });

  test("rejects compiler source-root symlinks, mismatched receipts and mid-admission root swaps", t => {
    const linked = bootstrap(t), external = mkdir(path.join(linked.root, "external-dpcpp")),
      source = path.join(linked.compilerSources, "dpcpp");
    fs.rmSync(source, { recursive: true, force: true });
    fs.symlinkSync(external, source, "dir");
    assert.throws(linked.build, /expected real directory: dpcpp/);

    const mismatched = bootstrap(t), receiptFile = path.join(mismatched.compilerSources, "sources.json"), receipt = readJson(receiptFile);
    receipt.prepared["dpcpp"].root = external;
    writeJson(receiptFile, receipt);
    assert.throws(mismatched.build, /expected real directory: dpcpp/);

    const swapped = bootstrap(t, {
      afterRun(label) {
        if (label === "compiler source re-admission") {
          const swappedSource = path.join(swapped.compilerSources, "dpcpp");
          fs.rmSync(swappedSource, { recursive: true, force: true });
          fs.symlinkSync(external, swappedSource, "dir");
        }
      },
    });
    assert.throws(swapped.build, /expected real directory: dpcpp/);
    assert.deepEqual(swapped.labels(), [ "systemd memory-limit preflight", "compiler source re-admission" ]);
  });

  test("preflight, source fetch, source admission and LLVM admission failures stop immediately without downstream writes", t => {
    const preflight = bootstrap(t, { failLabel: "systemd memory-limit preflight" });
    assert.throws(preflight.build, /preflight fixture failure/);
    assert.deepEqual(preflight.labels(), [ "systemd memory-limit preflight" ]);
    assertAbsent([ path.join(preflight.workspace, "compiler-fetch"), preflight.llvmOutput ]);

    const fetch = bootstrap(t, { failLabel: "pinned compiler source fetch" });
    fs.rmSync(fetch.compilerSources, { recursive: true, force: true });
    fs.rmSync(fetch.buildInputs, { recursive: true, force: true });
    assert.throws(fetch.build, /pinned compiler source fetch fixture failure/);
    assert.deepEqual(fetch.labels(), [ "systemd memory-limit preflight", "pinned compiler source fetch" ]);
    assert.equal(fs.existsSync(path.join(fetch.workspace, "llvm-inputs")), false);

    const src = bootstrap(t, { failLabel: "compiler source re-admission" });
    assert.throws(src.build, /compiler source re-admission fixture failure/);
    assert.deepEqual(src.labels(), [ "systemd memory-limit preflight", "compiler source re-admission" ]);
    assert.deepEqual(src.calls[1]?.child, [ node, path.join(repo, "scripts/build-local-native-sdk.js"), "--audit-support", "compiler-sources", src.workspace ]);
    assert.equal(fs.existsSync(src.llvmOutput), false);

    const llvm = bootstrap(t, { failLabel: "LLVM 21 source SDK re-admission" }), llvmResult = writeFile(path.join(llvm.llvmOutput, "result.json"), "preserve admitted LLVM receipt\n");
    const before = fs.readdirSync(llvm.workspace).sort();
    assert.throws(llvm.build, /LLVM 21 source SDK re-admission fixture failure/);
    assert.deepEqual(llvm.calls[2]?.child, [ node, path.join(repo, "scripts/build-local-native-sdk.js"), "--audit-support", "llvm-sdk", llvm.workspace ]);
    assert.equal(fs.readFileSync(llvmResult, "utf8"), "preserve admitted LLVM receipt\n");
    assert.deepEqual(fs.readdirSync(llvm.workspace).sort(), before);
  });

  test("the real preflight observes bounded cgroup-v2 memory and propagates scope exit status", t => {
    const scopeArgs = [ "--user", "--scope", "--quiet", "--property=MemoryMax=2G", "--property=MemorySwapMax=0", "--" ];
    const options = { cwd: repo, encoding: "utf8", timeout: 30000 };
    const probe = spawnSync("/usr/bin/systemd-run", [ ...scopeArgs, node, path.join(repo, "scripts/build-local-native-sdk.js"), "--memory-probe" ], options);
    if (probe.error?.code === "ENOENT" || /Failed to connect to bus|not been booted with systemd/i.test(probe.stderr || "")) {
      t.skip("a user systemd manager is unavailable: " + (probe.error?.message || probe.stderr || "no exit status"));
      return;
    }
    assert.equal(probe.status, 0, probe.stderr);
    assert.match(probe.stdout || "", /\[native-sdk\] cgroup-v2 memory\.max=2147483648 memory\.swap\.max=0/);
    const failed = spawnSync("/usr/bin/systemd-run", [ ...scopeArgs, node, "-e", "process.exit(23)" ], options);
    assert.equal(failed.status, 23, failed.stderr);
  });
});

test.describe("local Linux static support SDK bootstrap slice", { skip: !linuxX64 }, () => {
  const deps = (f, mocked, audits = [], environment = { PATH: "/usr/bin" }) => ({
    tools: f.tools, supportTools: fakeSupportTools(f.tools), run: mocked.run, environment,
    auditSupport(kind) { audits.push(kind); },
  });

  sdkTest("uses maintained CI commands/configs, keeps LLVM immutable and re-admits warm caches without rebuilding", f => {
    const ctx = context(f), support = fakeSupportTools(f.tools), mocked = mockRun(f.tools), audits = [];
    const result = buildLocalNativeSupportSdk(ctx, deps(f, mocked, audits)), { paths } = f;
    assert.deepEqual(result.reused, { hermes: false, io: false, openssl: false, zstd: false, openmp: false });
    for (const [ name, script, args ] of [
      [ "Hermes", "hermes", [ path.join(paths.hermesSource, "roots/hermes"), paths.hermesSdk,
        f.tools.git, f.tools.cmake, f.tools.cc, f.tools.cxx, f.tools.ninja, "2" ]],
      [ "I/O", "io", [ path.join(paths.ioSource, "libuv-v1.51.0.tar.gz"),
        path.join(paths.ioSource, "zlib-1.3.1.tar.gz"), paths.ioSdk, f.tools.cmake, f.tools.cc, f.tools.ninja, "2" ]],
      [ "OpenSSL", "openssl", [ path.join(f.buildInputs, "openssl-3.5.9.tar.gz"), paths.opensslSdk, paths.opensslTools ]],
      [ "zstd", "zstd", [ path.join(paths.zstdSource, "zstd-1.5.7.tar.gz"), paths.zstdSdk, paths.zstdTools ]],
      [ "OpenMP", "openmp-sdk", [ path.join(f.buildInputs, archiveName), paths.openmpSdk, paths.openmpTools ]],
    ]) {
      const file = path.join(repo, `scripts/build-native-${script}.js`);
      assert.ok(fs.existsSync(file));
      assert.deepEqual(mocked.calls.find(r => r.label === `static ${name} SDK producer`)?.child, [ node, file, ...args ]);
    }
    assert.deepEqual(readJson(paths.opensslTools), { version: 1, jobs: 2, tools: support.openssl });
    assert.deepEqual(readJson(paths.zstdTools), { version: 1, jobs: 4, tools: support.zstd });
    assert.deepEqual(readJson(paths.openmpTools), { version: 1, jobs: 2, tools: support.openmp });
    assert.ok(mocked.calls.every(r => r.child[0] === node));
    assert.ok(mocked.calls.some(r => r.label === "LLVM 21 source SDK re-admission" && r.child[2] === "--audit-support" && r.child[3] === "llvm-sdk"));
    assert.ok(mocked.calls.some(r => r.label === "pinned Linux source preparation and re-admission" &&
      r.child[1] === path.join(repo, "scripts/build-local-native-sdk.js") && r.child[2] === "--prepare-linux-sources" && r.child[3] === f.workspace));
    assert.equal(fs.readFileSync(path.join(f.llvmOutput, "sentinel.txt"), "utf8"), "completed LLVM state remains immutable\n");
    assert.deepEqual(audits, [ "hermes-source", "hermes-sdk", "io-sdk", "openssl-sdk", "io-openssl", "zstd-sdk", "openmp-sdk" ]);

    const warmMock = mockRun(f.tools), warm = buildLocalNativeSupportSdk(ctx, deps(f, warmMock, audits));
    assert.deepEqual(warm.reused, { hermes: true, io: true, openssl: true, zstd: true, openmp: true });
    assert.deepEqual(warmMock.calls.filter(r => r.label.endsWith("SDK producer")), []);
    assert.equal(warmMock.calls.some(r => r.label.includes("source fetch")), false);
    assert.equal(warmMock.calls.filter(r => r.label === "LLVM 21 source SDK re-admission").length, 1);
  });

  sdkTest("prepares Linux and Windows sources from the compiler cohort without restamping receipts", f => {
    const { paths } = f, fetch = paths.compilerFetch;
    const roots = Object.fromEntries(compilerNames.map(name => [ name, mkdir(path.join(fetch, "roots", name)) ]));
    writeJson(path.join(fetch, "roots.json"), roots);
    writeJson(path.join(fetch, "fetch.json"), { fixture: true });
    let linuxPrepared = 0, linuxVerified = 0;
    const linuxDeps = {
      assertFetch(receipt, selected, target, source) {
        assert.deepEqual(receipt, { fixture: true });
        assert.deepEqual(selected, roots);
        assert.equal(target, "compiler");
        assert.equal(source, fetch);
      },
      verifyCompiler(file, output) {
        assert.equal(file, path.join(paths.compilerSources, "sources.json"));
        assert.equal(output, paths.compilerSources);
      },
      prepare(target, selected, output, env) {
        linuxPrepared++;
        assert.equal(target, "linux");
        assert.deepEqual(Object.keys(selected).sort(), Object.keys(sdkComponents("linux")).sort());
        assert.equal(env["MOM_AOT_BUILD_ONLY"], "1");
        writeSources(output, target);
      },
      verifyLinux(pathsArg, state, git) {
        linuxVerified++;
        assert.equal(pathsArg.env["MOM_AOT_BUILD_ONLY"], "1");
        assert.equal(state.source, fetch);
        assert.ok(path.isAbsolute(git));
      },
    };
    assert.equal(prepareOrAdmitLinuxSources(f.workspace, linuxDeps), paths.linuxSources);
    const sentinel = writeFile(path.join(paths.linuxSources, "unknown-preserved.log"), "preserve\n");
    assert.equal(prepareOrAdmitLinuxSources(f.workspace, linuxDeps), paths.linuxSources);
    assert.equal(linuxPrepared, 1);
    assert.equal(linuxVerified, 2);
    assert.equal(fs.readFileSync(sentinel, "utf8"), "preserve\n");

    const dpcppDir = path.join(paths.linuxSources, "dpcpp"), external = mkdir(path.join(f.root, "outside-dpcpp"));
    fs.rmdirSync(dpcppDir);
    fs.symlinkSync(external, dpcppDir, "dir");
    assert.throws(() => prepareOrAdmitLinuxSources(f.workspace, linuxDeps), /expected real directory: dpcpp/);

    let winPrepares = 0, winAdmissions = 0, winVerifies = 0;
    const winDeps = {
      admitLinux(workspace) { assert.equal(workspace, f.workspace); winAdmissions++; return paths.linuxSources; },
      prepare(target, selected, output, env) {
        winPrepares++;
        assert.equal(target, "windows");
        assert.equal(env["MOM_AOT_BUILD_ONLY"], "1");
        assert.deepEqual(selected, Object.fromEntries(Object.keys(sdkComponents("windows")).map(name => [ name, roots[name] ])));
        writeSources(output, target);
        return {};
      },
      verify(file, target) {
        winVerifies++;
        assert.equal(file, path.join(f.workspace, "windows-sources/sources.json"));
        assert.equal(target, "windows");
        return {};
      },
    };
    const injected = { ...winDeps }, firstWin = prepareOrAdmitWindowsSources(f.workspace, injected);
    assert.deepEqual(prepareOrAdmitWindowsSources(f.workspace, injected), firstWin);
    assert.equal(winPrepares, 1);
    assert.equal(winAdmissions, 4);
    assert.equal(winVerifies, 4);
    assert.equal(firstWin.receiptSha256, fileHash(firstWin.receipt));
    injected.verify = () => { throw new Error("changed Windows patch receipt"); };
    assert.throws(() => prepareOrAdmitWindowsSources(f.workspace, injected), /changed Windows patch receipt/);
    injected.verify = winDeps.verify;
    injected.admitLinux = () => {
      if (++winAdmissions % 2 === 1) { writeJson(path.join(fetch, "fetch.json"), { changed: true }); }
      return paths.linuxSources;
    };
    assert.throws(() => prepareOrAdmitWindowsSources(f.workspace, injected), /Original compiler source receipt changed/);
  });

  test("honors MOM_BUILD_JOBS, preserves recorded jobs on warm reuse and rejects changed tool descriptors", t => {
    if (os.totalmem() < 10 * gib) { t.skip("a four-job scope needs 10 GiB of host memory"); return; }
    const f = fixture(t), ctx = context(f), first = mockRun(f.tools), { paths } = f;
    buildLocalNativeSupportSdk(ctx, deps(f, first, [], { PATH: "/usr/bin", MOM_BUILD_JOBS: "4" }));
    assert.equal(first.calls.find(r => r.label === "static Hermes SDK producer")?.child.at(-1), "4");
    assert.equal(readJson(paths.opensslTools).jobs, 4);
    assert.equal(readJson(paths.openmpTools).jobs, 4);

    const second = mockRun(f.tools), warm = buildLocalNativeSupportSdk(ctx, deps(f, second));
    assert.deepEqual(warm.reused, { hermes: true, io: true, openssl: true, zstd: true, openmp: true });
    assert.deepEqual(second.calls.filter(r => r.label.endsWith("SDK producer")), []);
    assert.equal(readJson(paths.opensslTools).jobs, 4);

    const openmp = readJson(paths.openmpTools);
    fs.chmodSync(paths.openmpTools, 0o600);
    writeJson(paths.openmpTools, { ...openmp, tools: { ...openmp.tools, cc: "/other/icx" }});
    assert.throws(() => buildLocalNativeSupportSdk(ctx, deps(f, mockRun(f.tools))), /tool descriptor changed/);
  });

  sdkTest("stops on preflight or fetch failures, preserves partial SDK outputs and rejects mismatched LLVM contexts", (f1, t) => {
    const stopped = mockRun(f1.tools, { failLabel: "systemd memory-limit preflight" });
    assert.throws(() => buildLocalNativeSupportSdk(context(f1), deps(f1, stopped)), /preflight fixture failure/);
    assert.deepEqual(stopped.calls.map(r => r.label), [ "systemd memory-limit preflight" ]);
    assert.equal(fs.existsSync(f1.paths.hermesSource), false);

    const f2 = fixture(t), fetchStop = mockRun(f2.tools, { failLabel: "pinned Hermes source fetch" });
    assert.throws(() => buildLocalNativeSupportSdk(context(f2), deps(f2, fetchStop)), /Hermes source fetch fixture failure/);
    assert.deepEqual(fetchStop.calls.map(r => r.label), [
      "systemd memory-limit preflight", "offline LLVM/OpenSSL source archive verification",
      "LLVM 21 source SDK re-admission", "pinned Linux source preparation and re-admission", "pinned Hermes source fetch",
    ]);
    assert.equal(fs.existsSync(f2.paths.ioSource), false);

    const f3 = fixture(t), ctx3 = context(f3), mock3 = mockRun(f3.tools);
    const sentinel = writeFile(path.join(f3.paths.opensslSdk, "unknown-partial-state.log"), "do not overwrite or delete\n");
    assert.throws(() => buildLocalNativeSupportSdk(ctx3, deps(f3, mock3)), /without its original tool descriptor/);
    assert.equal(fs.readFileSync(sentinel, "utf8"), "do not overwrite or delete\n");
    assert.equal(mock3.calls.some(r => r.label === "static OpenSSL SDK producer"), false);

    const f4 = fixture(t), badCtx = { ...context(f4), llvmSdk: path.join(f4.root, "elsewhere") }, noRun = mockRun(f4.tools);
    assert.throws(() => buildLocalNativeSupportSdk(badCtx, deps(f4, noRun)), /workspace's admitted compiler sources, LLVM inputs and SDK paths/);
    assert.deepEqual(noRun.calls, []);
  });
});

test.describe("local Linux DPC++/CUDA compiler-input bootstrap slice", { skip: !linuxX64 }, () => {
  sdkTest("runs scoped compiler-input staging, enforces active memory scopes and verifies receipts across warm reuse", (f, t) => {
    const ctx = context(f), mocked = mockRun(f.tools);
    const roots = { dpcpp: mkdir(path.join(f.root, "installed-dpcpp")), cuda: mkdir(path.join(f.root, "installed-cuda")) };
    const result = buildLocalCompilerInputs(ctx, { tools: f.tools, run: mocked.run, environment: { PATH: "/usr/bin" }, installedRoots: roots });
    assert.deepEqual(result, {
      workspace: f.workspace, dpcppRoot: path.join(f.workspace, "dpcpp-cuda-inputs/dpcpp"),
      cudaRoot: path.join(f.workspace, "dpcpp-cuda-inputs/cuda"),
      manifest: path.join(f.workspace, "dpcpp-cuda-inputs/inputs.json"), reused: false,
    });
    const compiler = localCompilerContextFromWorkspace(f.workspace);
    assert.deepEqual(Object.keys(compiler).sort(), [ "inputs", "source" ]);
    assert.deepEqual(compiler.source, ctx);
    const { workspace, dpcppRoot, cudaRoot, manifest } = result;
    assert.deepEqual(compiler.inputs, { workspace, dpcppRoot, cudaRoot, manifest });
    assert.deepEqual(mocked.calls.map(r => r.label), [
      "systemd memory-limit preflight", "offline LLVM/OpenSSL source archive verification",
      "LLVM 21 source SDK re-admission", "local DPC++/CUDA input staging and source re-admission",
    ]);
    assert.deepEqual(mocked.calls.at(-1)?.child,
      [ node, path.join(repo, "scripts/build-local-native-sdk.js"), "--stage-local-compiler-inputs", f.workspace ]);

    const failScope = () => { throw new Error("scope limit missing"); };
    assertThrowsEach(args => main(args, failScope), [
      [ "--prepare-linux-sources", f.workspace ],
      [ "--stage-local-compiler-inputs", f.workspace ],
      [ "--audit-support", "compiler-sources", f.workspace ],
    ], /scope limit missing/);
    assert.equal(fs.existsSync(f.paths.linuxSources) || fs.existsSync(f.paths.dpcppCudaRoot), false);

    let prepared = 0, verified = 0, staged = 0, audits = 0;
    const stageDeps = {
      installedRoots: roots,
      prepareSources(workspace) {
        assert.equal(workspace, f.workspace);
        prepared++;
        writeJson(path.join(f.paths.compilerFetch, "fetch.json"), { fixture: "fetch" });
        writeJson(path.join(f.paths.linuxSources, "sources.json"), { fixture: "linux" });
        writeJson(path.join(f.paths.compilerSources, "sources.json"), { fixture: "compiler" });
      },
      verifyLinux(_paths, state, git) {
        verified++;
        assert.equal(state.source, f.paths.compilerFetch);
        assertProperties(state, { linuxPrepared: f.paths.linuxSources, compilerPrepared: f.paths.compilerSources });
        assert.ok(path.isAbsolute(git));
      },
      stageInputs(state, installed, origin, env) {
        staged++;
        assert.deepEqual(installed, roots);
        assertFields(origin, { kind: "prepared-receipts", workspaceRoot: f.workspace });
        assert.equal(env["MOM_AOT_BUILD_ONLY"], "1");
        assert.equal(Object.hasOwn(origin, "tarSha256"), false);
        writeJson(state.manifest, { fixture: "admitted" });
      },
      auditInputs(state, record) {
        audits++;
        assert.equal(record.fixture, "admitted");
        assert.equal(state.root, f.paths.dpcppCudaRoot);
      },
    };
    assert.equal(stageLocalCompilerInputs(f.workspace, stageDeps).reused, false);
    assert.equal(stageLocalCompilerInputs(f.workspace, stageDeps).reused, true);
    assert.deepEqual([ prepared, verified, staged, audits ], [ 2, 4, 1, 3 ]);

    const f2 = fixture(t), ctx2 = context(f2), noCalls = mockRun(f2.tools);
    const missingRoots = { dpcpp: path.join(f2.root, "missing-dpcpp"), cuda: path.join(f2.root, "missing-cuda") };
    assert.throws(() => buildLocalCompilerInputs(ctx2,
      { tools: f2.tools, run: noCalls.run, environment: { PATH: "/usr/bin" }, installedRoots: missingRoots }),
    /install them explicitly with scripts\/install-dev\.sh --component dpcpp,cuda --jobs 4 --keep-workspace/);
    assert.deepEqual(noCalls.calls, []);
    assert.throws(() => localDpcppCudaRoots(missingRoots), /install them explicitly/);
  });
});

function fixture_1(t) {
  const { base, workspace, support } = workspaceFixture(t, "dpcpp-sdk"), paths = localWindowsDpcppSdkPaths(workspace),
    tools = toolsFixture(), { calls, record, dependencies: defaults } = coordinator(tools),
    ioRoot = mkdir(path.join(base, "controller/io")), hermesRoot = mkdir(path.join(base, "controller/hermes")),
    handoffSha256 = "a".repeat(64),
    windowsHostSdk = { workspace, ...hostSdk(workspace, "b", "c", "d", "e") },
    windowsLlvm = windowsLlvmFixture(workspace, { fixture: "llvm-descriptor" }),
    controllerSupport = supportFixture(ioRoot, hermesRoot, handoffSha256),
    input = { workspace, tools, windowsHostSdk, windowsLlvm, controllerSupport };
  for (const dir of [
    windowsHostSdk.root,
    path.join(support.dpcppCudaRoot, "dpcpp"), path.join(support.dpcppCudaRoot, "cuda"),
  ]) { mkdir(dir); }
  const sourceFile = write(path.join(workspace, "windows-sources/sources.json"), '{"fixture":true}\n');
  const compiler = write(path.join(support.dpcppCudaRoot, "dpcpp/bin/clang++"), "compiler\n");
  write(path.join(support.hermesSdk, "result.json"), '{"fixture":true}\n');
  const componentResult = { link: { libraries: [ path.join(paths.component, "lib/sample.lib") ], wholeArchives: [], objects: []}, files: {}};
  const dependencies = {
    ...defaults,
    readWindowsHandoff(root, expected) {
      record("handoff", root, expected.kind, expected.localBuildId);
      return {
        kind: expected.kind, localBuildId: expected.localBuildId, handoff: path.join(root, "handoff.json"),
        handoffSha256: expected.handoffSha256, files: {},
        ...(expected.kind === "io" ? { libraries: { fixture: true }} : { hermes: { fixture: true }}),
      };
    },
    admitGpuInputs(val, deps) {
      record("gpu", val.workspace, val.windowsSourceSha256);
      assert.equal(deps.resolveTools(), tools);
      const toolRoot = path.join(support.llvmSdk, "sdk/bin");
      return {
        workspace, dpcppRoot: path.join(support.dpcppCudaRoot, "dpcpp"),
        dpcppManifest: { dpcpp: { clangxx: { path: compiler, sha256: fileHash(compiler) }}},
        cudaRoot: path.join(support.dpcppCudaRoot, "cuda"),
        tools: { toolRoot, files: { [path.join(toolRoot, "llvm-readobj")]: "0".repeat(64) }},
      };
    },
    buildWindowsLlvm(val) {
      record("llvm", val.workspace, val.hermes.localBuildId);
      assert.deepEqual(val.hermes, { root: hermesRoot, localBuildId, handoffSha256 });
      assert.deepEqual(val.windowsHostSdk, { root: windowsHostSdk.root, pins: windowsHostSdk.pins });
      return { ...windowsLlvm, reused: true };
    },
    readLinuxHermes(receipt) {
      record("linuxHermes", receipt);
      assert.equal(receipt, path.join(support.hermesSdk, "result.json"));
      return { artifacts: { compiler: path.join(support.hermesSdk, "build/bin/shermes") }, files: {}};
    },
    composeDescriptor(val) {
      record("compose", val.tools.shermaot, val.tools.llvmReadobj);
      assert.deepEqual(val.llvmDescriptor, { fixture: "llvm-descriptor" });
      assert.equal(val.hermesAot.artifacts.compiler, val.tools.shermaot);
      return { version: 1, fixture: "composed", tools: val.tools, allowedImports: val.allowedImports };
    },
    buildSdk(sources, descriptor, dpcpp, cuda, output, env) {
      record("sdk", sources, descriptor, dpcpp, cuda, output, env["MOM_BUILD_JOBS"]);
      assert.equal(env["MOM_AOT_BUILD_ONLY"], "1");
      assert.equal(env["PATH"]?.split(":")[0], path.dirname(tools.cmake));
      assert.equal(env["PATH"]?.includes("/unrelated"), false);
      assert.equal(env["LD_LIBRARY_PATH"], [ path.join(dpcpp, "lib"), path.resolve(path.dirname(tools.cc), "../lib"), "/usr/lib/x86_64-linux-gnu" ].join(":"));
      write(path.join(output, "result.json"), '{"sdk":true}\n');
    },
    prepareAdapters(sdk, descriptor, cuda, output, env, expected) {
      record("adapters", sdk, descriptor, cuda, output);
      assert.equal(env["MOM_AOT_BUILD_ONLY"], "1");
      assertProperties(expected, { sdkFile: sdk, descriptorFile: descriptor });
      writeJson(path.join(output, "result.json"), { sdk, descriptor, cuda,
        files: { [sdk]: fileHash(sdk), [descriptor]: fileHash(descriptor), [sourceFile]: fileHash(sourceFile), [compiler]: fileHash(compiler) }});
    },
    exportComponent(producer, cuda, output, env) {
      record("export", producer, cuda, output);
      assert.equal(env["MOM_AOT_BUILD_ONLY"], "1");
      mkdir(path.join(output, "lib"));
      mkdir(path.join(output, "objects"));
      const compFile = write(path.join(output, "component.json"), "{}\n");
      componentResult.files = { [compFile]: fileHash(compFile) };
      return componentResult;
    },
    producerInputs(producer, cuda, env, expected) {
      record("producerInputs", producer, cuda);
      assert.equal(env["MOM_AOT_BUILD_ONLY"], "1");
      const sdkFile = path.join(paths.sdk, "result.json"), adapter = readJson(producer);
      assert.equal(adapter.cuda, cuda);
      assert.deepEqual(expected, { sdkFile, sdkSha256: fileHash(sdkFile), descriptorFile: paths.descriptor,
        descriptorSha256: fileHash(paths.descriptor), sourcesFile: sourceFile, sourcesSha256: calls.find(row => row.name === "gpu").args[1],
        dpcppRoot: path.join(support.dpcppCudaRoot, "dpcpp"), compilerSha256: fileHash(compiler) });
      return { producer: { path: producer, sha256: fileHash(producer) }, links: { libraries: [ "sample.lib" ], wholeArchives: [], objects: []}, files: adapter.files };
    },
    matchComponent(output, original) { record("match", output, original.producer.path); return componentResult; },
  };
  return { workspace, paths, support, sourceFile, input, dependencies, calls };
}

const build = async f => buildLocalNativeWindowsDpcppSdk(f.input, f.dependencies);

describe("Local Windows DPC++ SDK coordinator", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("enforces memory scope before inspecting inputs", () =>
    assertScopeFirst(deps => buildLocalNativeWindowsDpcppSdk(null, deps), "no enforced scope"));

  fixtureTest("runs SDK, adapter and component producers in order and warm-readmits without rebuilding", fixture_1, async (f) => {
    f.dependencies.environment = { PATH: "/unrelated/bin", LD_LIBRARY_PATH: "/unrelated/lib", MOM_BUILD_JOBS: "2" };
    const result = await build(f);
    assert.deepEqual(f.calls.filter(r => [ "sdk", "adapters", "export" ].includes(r.name)).map(r => r.name), [ "sdk", "adapters", "export" ]);
    assert.deepEqual([ result.root, result.reused, result.jobs, result.buildOnly, result.executed ],
      [ f.paths.root, false, 2, true, false ]);
    assert.deepEqual(readJson(result.descriptor), {
      version: 1, fixture: "composed",
      tools: { shermaot: path.join(f.support.hermesSdk, "build/bin/shermes"), llvmReadobj: path.join(f.workspace, "llvm21/sdk/bin/llvm-readobj") },
      allowedImports: [ "advapi32.dll", "cfgmgr32.dll", "dbghelp.dll", "kernel32.dll", "ntdll.dll", "ole32.dll",
        "oleaut32.dll", "setupapi.dll", "shell32.dll", "shlwapi.dll", "version.dll" ],
    });
    assert.equal(f.calls[0]?.name, "scope");
    assert.deepEqual(f.calls.find(r => r.name === "sdk")?.args, [
      f.sourceFile, f.paths.descriptor, path.join(f.support.dpcppCudaRoot, "dpcpp"),
      path.join(f.support.dpcppCudaRoot, "cuda"), f.paths.sdk, "2",
    ]);
    assert.equal(f.calls.filter(r => r.name === "handoff").length, 4);

    f.calls.length = 0;
    const warm = await build(f);
    assert.deepEqual(f.calls.filter(r => [ "sdk", "adapters", "export" ].includes(r.name)), []);
    assert.equal(warm.reused, true);
    assert.deepEqual([ "producerInputs", "match", "handoff", "gpu", "linuxHermes" ].map(name =>
      f.calls.filter(r => r.name === name).length), [ 1, 1, 4, 2, 2 ]);
  });

  test("rejects same-CUDA adapters pinned to an alternate SDK or a substituted prerequisite before matching", async t => {
    const f = fixture_1(t), cold = await build(f), original = readJson(cold.adapters.receipt);
    for (const file of Object.keys(original.files)) {
      const adapter = structuredClone(original), other = write(path.join(f.workspace, "other", path.basename(file)), fs.readFileSync(file));
      if (file === cold.sdk.receipt) { adapter.sdk = other; }
      if (file === cold.descriptor) { adapter.descriptor = other; }
      delete adapter.files[file];
      adapter.files[other] = fileHash(other);
      writeJson(cold.adapters.receipt, adapter);
      f.calls.length = 0;
      await assert.rejects(build(f), /admitted local SDK/);
      assert.equal(f.calls.some(row => [ "match", "sdk", "adapters", "export" ].includes(row.name)), false);
      writeJson(cold.adapters.receipt, { ...original, files: { ...original.files, [file]: "0".repeat(64) }});
      await assert.rejects(build(f), /admitted local SDK/);
    }
  });

  fixtureTest("rejects partial or unknown state, descriptor drift and mid-build input changes", fixture_1, async (partial, t) => {
    write(partial.paths.descriptor, "partial\n");
    await assert.rejects(build(partial), /incomplete or contains unknown entries/);
    assert.deepEqual(fs.readdirSync(partial.paths.root), [ "descriptor.json" ]);
    assert.equal(partial.calls.some(r => r.name === "gpu"), false);

    const unknown = fixture_1(t);
    await build(unknown);
    const extra = write(path.join(unknown.paths.root, "unknown"), "preserve\n");
    await assert.rejects(build(unknown), /unknown entries/);
    assert.equal(fs.readFileSync(extra, "utf8"), "preserve\n");

    const stale = fixture_1(t);
    await build(stale);
    rewriteReadOnly(stale.paths.descriptor, fs.readFileSync(stale.paths.descriptor, "utf8") + "stale\n");
    await assert.rejects(build(stale), /descriptor is stale/);

    const drifted = fixture_1(t), origSdk = drifted.dependencies.buildSdk;
    drifted.dependencies.buildSdk = (...args) => { origSdk(...args); fs.appendFileSync(drifted.sourceFile, "changed\n"); };
    await assert.rejects(build(drifted), /admitted local SDK/);
    assert.equal(fs.existsSync(drifted.paths.root), true);
  });

  test("a missing admitted llvm-readobj stops descriptor composition before any SDK build", async t => {
    const f = fixture_1(t), admit = f.dependencies.admitGpuInputs;
    f.dependencies.admitGpuInputs = (...args) => {
      const gpu = admit(...args);
      gpu.tools.files = {};
      return gpu;
    };
    await assert.rejects(build(f), /llvm-readobj/);
    assert.equal(f.calls.some(row => row.name === "compose"), false);
    assert.equal(fs.existsSync(f.paths.root), false);
  });

  testRows("rejects unknown inputs and mismatched host, LLVM and controller handoffs before creating output", () => [
    [ input => { input.extra = true; }, /Local Windows DPC\+\+/ ],
    [ input => { input.windowsHostSdk.root = "/other/sdk"; }, /another workspace/ ],
    [ input => { input.controllerSupport.hermes.admitted.localBuildId = "12345678-1234-4234-9234-123456789abd"; },
      /differs from its export identity/ ],
    [ input => { input.controllerSupport.io.admitted.kind = "hermes"; }, /differs from its export identity/ ],
    [ input => { input.windowsLlvm = { ...input.windowsLlvm, descriptorSha256: "0".repeat(64) }; }, /LLVM/ ],
    [ input => { input.windowsLlvm = { ...input.windowsLlvm, provenanceSha256: "0".repeat(64) }; }, /LLVM/ ],
  ], async ([ mutate, pattern ], t) => {
    const f = fixture_1(t);
    mutate(f.input);
    await assert.rejects(build(f), pattern);
    assert.equal(fs.existsSync(f.paths.root), false);
  });
});

function seedLlvmTools(prefix) {
  const bin = path.join(prefix, "bin"), files = {};
  for (const name of [ "llvm-nm", "llvm-readobj", "llvm-objcopy" ]) {
    const file = writeFile(path.join(bin, name), name, 0o700);
    files["bin/" + name] = { type: "file", bytes: fs.statSync(file).size, sha256: fileHash(file) };
  }
  return { bin, admission: { sdk: { path: prefix, snapshot: { files }}}};
}

const cohort = () => ({
  workspace: "/local/workspace", sourceRoot: "/local/windows-sources/dpcpp", sources: {},
  dpcppRoot: "/local/dpcpp", cudaRoot: "/local/cuda", dpcppManifest: {},
  compilerRoot: "/local/intel/2026.2", tools: { llvmNm: "/local/llvm/bin/llvm-nm", toolRoot: "/local/llvm/bin", files: {}},
  host: {}, cudaImages: { include: "/local/images.inc", hashes: {}}, imageAdmission: {}, files: { "/local/receipt": "a".repeat(64) },
  acpp: { source: "/local/acpp/source", generatedInclude: "/local/acpp/build/include", plugin: "/local/acpp/build/plugin.so" },
  frontend: { clang: "/local/llvm/bin/clang", clangxx: "/local/llvm/bin/clang++", resourceInclude: "/local/llvm/lib/clang/21/include" },
  hip: { include: "/local/hip/include" },
});

describe("Local Windows DPC++ GPU descriptor admission", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("admits exact executable LLVM tools and rejects modified, non-executable, missing or redirected binaries", t => {
    const root = tempDir(t, "mom-local-windows-gpu-config-"), prefix = path.join(root, "sdk");
    const { bin, admission } = seedLlvmTools(prefix);
    const selected = localWindowsGpuTools(root, admission);
    assertProperties(selected, { toolRoot: bin, llvmNm: path.join(bin, "llvm-nm") });
    assert.deepEqual(Object.keys(selected.files).sort(), [ "llvm-nm", "llvm-objcopy", "llvm-readobj" ].map(n => path.join(bin, n)));
    assert.throws(() => localWindowsGpuTools(root, { sdk: { path: "/foreign", snapshot: { files: {}}}}), /admitted LLVM installation/);

    const file = path.join(bin, "llvm-nm"), original = fs.readFileSync(file);
    for (const mutate of [
      () => fs.appendFileSync(file, "changed"),
      () => { writeFile(file, original, 0o600); },
      () => fs.unlinkSync(file),
      () => fs.symlinkSync(path.join(bin, "llvm-readobj"), file),
    ]) {
      mutate();
      assert.throws(() => localWindowsGpuTools(root, admission), /differs from its LLVM admission/);
    }
  });

  test("enforces memory scope, required pins and joins original auditors without CI archives", t => {
    assertScopeFirst(deps => admitLocalWindowsDpcppGpuInputs(null, deps), "no enforced scope");
    assertThrowsEach(val => admitLocalWindowsDpcppGpuInputs(val, { verifyScope: () => undefined }),
      [ null, {}, { workspace: "/missing", windowsSourceSha256: "a".repeat(64) }], /explicit workspace\/source pins/);

    const { workspace, support: paths } = workspaceFixture(t, "gpu-config");
    const { admission: llvm } = seedLlvmTools(path.join(paths.llvmSdk, "sdk"));
    const source = writeFile(path.join(workspace, "windows-sources/sources.json"), "{}"),
      manifest = writeFile(path.join(paths.dpcppCudaRoot, "inputs.json"), "{}"),
      image = writeFile(path.join(workspace, "cuda-images-handoff/cuda-images.inc"), "image fixture");
    const sidecar = writeFile(image + ".json", "{}");
    const result = writeFile(path.join(path.dirname(image), "result.json"), "{}");
    const tools = { cxx: "/fixture/intel/2026.2/bin/icpx" }, calls = [];
    const input = { workspace, windowsSdkRoot: "/fixture/windows-sdk", windowsSdkPins: {}, windowsSourceSha256: fileHash(source), tools };
    const stage = traceStages(calls);
    const dependencies = {
      verifyScope: stage("scope", () => undefined),
      resolveTools: stage("tools", () => tools),
      verifySources: stage("sources", (file, target) => {
        assert.deepEqual([ file, target ], [ source, "windows" ]);
        return { target, prepared: { dpcpp: { root: path.join(workspace, "windows-sources/dpcpp") }}};
      }),
      verifyLlvm: stage("llvm", (root) => {
        assert.equal(root, paths.llvmSdk);
        return llvm;
      }),
      auditCuda: stage("cuda", (state, val, sha256) => {
        assert.deepEqual([ state.manifest, val, sha256 ], [ manifest, {}, fileHash(manifest) ]);
      }),
      readHost: stage("host", (root) => { assert.equal(root, input.windowsSdkRoot); return { original: true }; }),
      auditImages: stage("images", (state, compiler) => {
        assert.deepEqual([ state.handoffRoot, compiler ], [ path.dirname(image), tools.cxx ]);
        return { fingerprints: fileHashes([ image, sidecar, result ]) };
      }),
    };
    const admitted = admitLocalWindowsDpcppGpuInputs(input, dependencies);
    assert.deepEqual(calls, [ "scope", "tools", "sources", "llvm", "cuda", "host", "images" ]);
    assert.equal(admitted.files[source], input.windowsSourceSha256);
    assert.equal(admitted.compilerRoot, "/fixture/intel/2026.2");
    assert.equal(admitted.cudaImages.include, image);
    assert.equal(Object.hasOwn(admitted, "runAttempt"), false);

    calls.length = 0;
    assert.throws(() => admitLocalWindowsDpcppGpuInputs({ ...input, windowsSourceSha256: "0".repeat(64) }, dependencies), /differs from its pin/);
    assert.deepEqual(calls, [ "scope", "tools" ]);
    assert.equal(fs.readFileSync(source, "utf8"), "{}");
    assert.throws(() => admitLocalWindowsDpcppGpuInputs(input, {
      ...dependencies, auditImages: () => ({ fingerprints: { [image]: "0".repeat(64) }}),
    }), /inputs changed during admission/);
  });

  test("composes all five GPU profiles, joins ACPP inputs and rejects mid-composition drift or failures", t => {
    const admitted = cohort(), seen = [], acpp = [], admit = t.mock.fn(() => admitted);
    const capture = (records, digit) => (profile, input) => {
      records.push({ profile, input });
      return { config: { profile }, configBytes: Buffer.from(profile), configSha256: digit.repeat(64) };
    };
    const result = composeLocalWindowsGpuConfigs({}, { admit, compose: capture(seen, "a"), composeAcpp: capture(acpp, "b") });
    assert.equal(admit.mock.callCount(), 2);
    assert.deepEqual(seen.map(r => r.profile), [ "oneapi", "dpcpp", "dpcpp-opencl" ]);
    for (const { profile, input } of seen) {
      assert.equal(input.compilerRoot, profile === "oneapi" ? admitted.compilerRoot : admitted.dpcppRoot);
      assertProperties(input, { host: admitted.host, sourceRoot: admitted.sourceRoot });
      assert.equal(input.cudaImages, profile === "dpcpp" ? admitted.cudaImages : null);
      assert.equal(Object.hasOwn(input, "cudaRoot"), profile === "dpcpp");
      assert.equal(Object.hasOwn(input, "runAttempt"), false);
    }
    assert.deepEqual(acpp.map(r => r.profile), [ "acpp-cuda", "acpp-hip" ]);
    assert.deepEqual(acpp[0]?.input.cuda, { sdk: admitted.cudaRoot, images: admitted.cudaImages.include });
    assert.equal(Object.hasOwn(acpp[0]?.input, "hipInclude"), false);
    assert.equal(acpp[1]?.input.cuda, null);
    assert.equal(acpp[1]?.input.hipInclude, admitted.hip.include);
    assert.deepEqual(Object.keys(result.profiles), [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]);
    assert.deepEqual([ result.buildOnly, result.executed, result.publicationQualified ], [ true, false, false ]);

    const { workspace } = workspaceFixture(t, "gpu-acpp");
    const prefix = path.join(workspace, "llvm21/sdk"), build = path.join(workspace, "acpp-cuda-hip-sdk/build");
    const base = {
      ...cohort(), workspace, llvm: { sdk: { path: prefix, snapshot: { files: {
        "bin/clang": { type: "symlink", target: "clang-21" }, "bin/clang++": { type: "symlink", target: "clang" },
        "bin/clang-21": { type: "file", bytes: 1, sha256: "a".repeat(64) },
        "lib/clang/21/include/stddef.h": { type: "file", bytes: 1, sha256: "b".repeat(64) },
      }}}},
    };
    const sdk = { build, source: path.join(workspace, "acpp-sources/acpp") },
      artifacts = { generatedInclude: path.join(build, "include"), plugin: { path: path.join(build, "src/compiler/libacpp-clang.so") }},
      inputs = { rocm: { comgr: { hip: { include: path.join(workspace, "rocm-hip-headers/include") }}}},
      { git, cmake, ninja, cc, cxx } = toolsFixture(), tools = { git, cmake, ninja, cc, cxx }, calls = [];
    const acppStage = traceStages(calls);
    const acppDeps = {
      admitBase: acppStage("base", () => base),
      auditAcppInputs: acppStage("inputs", (ctx, sel) => { assert.equal(ctx.source.workspace, workspace); assert.deepEqual(sel, tools); return inputs; }),
      auditAcpp: acppStage("sdk", (_ctx, _tools, opts) => { assert.equal(opts.auditInputs(), inputs); return sdk; }),
      readArtifacts: acppStage("artifacts", () => artifacts),
      resolveFrontend: acppStage("frontend", (root, sel) => {
        assert.equal(root, prefix);
        assert.equal(sel.files["bin/clang"].target, "clang-21");
        assert.equal(sel.files["lib/clang/21/include/stddef.h"].sha256, "b".repeat(64));
        return sel;
      }),
    };
    const acppAdmitted = admitLocalWindowsGpuInputs({ workspace, tools }, acppDeps);
    assert.deepEqual(calls, [ "base", "inputs", "sdk", "artifacts", "frontend" ]);
    assert.deepEqual([ acppAdmitted.acpp.source, acppAdmitted.hip, acppAdmitted.acpp.plugin ],
      [ sdk.source, inputs.rocm.comgr.hip, artifacts.plugin.path ]);
    assert.throws(() => admitLocalWindowsGpuInputs({ workspace, tools }, {
      ...acppDeps, readArtifacts: () => ({ ...artifacts, generatedInclude: "/foreign/include" }),
    }), /different SDK build/);

    const first = cohort(), second = cohort();
    second.files["/local/receipt"] = "b".repeat(64);
    let driftAudits = 0, composeCalls = 0;
    assert.throws(() => composeLocalWindowsGpuConfigs({}, {
      admit: () => ++driftAudits === 1 ? first : second, compose: () => ({}), composeAcpp: () => ({}),
    }), /producer inputs changed/);
    assert.equal(driftAudits, 2);
    assert.throws(() => composeLocalWindowsGpuConfigs({}, {
      admit() { throw new Error("bad original SDK"); }, compose() { composeCalls++; },
    }), /bad original SDK/);
    assert.equal(composeCalls, 0);
    assert.throws(() => composeLocalWindowsGpuConfigs({}, {
      admit: cohort, compose() { throw new Error("header ABI mismatch"); },
    }), /header ABI mismatch/);
  });
});

describe("Local Windows WSL release boundary", () => {
  test("decodes redirected WSL output without accepting control characters", () => {
    assert.equal(wslText(Buffer.from("\uFEFFUbuntu\r\n", "utf16le")), "Ubuntu\r\n");
    assert.equal(wslText(Buffer.from("Ubuntu\n")), "Ubuntu\n");
    assert.throws(() => wslText("Ubuntu\0"), /Invalid WSL/);
  });
  test("selects only an explicit or unique WSL2 distribution", () => {
    assert.equal(selectWsl2Distribution("Ubuntu\n", " NAME STATE VERSION\n* Ubuntu Stopped 2\n"), "Ubuntu");
    assert.equal(selectWsl2Distribution("Ubuntu\nBuild (24.04)\n", " Ubuntu Stopped 1\n Build (24.04) Running 2\n", "Build (24.04)"), "Build (24.04)");
    assert.throws(() => selectWsl2Distribution("Ubuntu\nOther\n", ""), /Multiple/);
    assert.throws(() => selectWsl2Distribution("Ubuntu\n", " Ubuntu Running 1\n"), /WSL1/);
    assert.throws(() => selectWsl2Distribution("Ubuntu\n", " Ubuntu Running 2\n", "Missing"), /installed/);
    assert.equal(selectWsl2Distribution("Ubuntu\nOther\n", " Ubuntu Running 2\n Other Stopped 2\n", "ubuntu"), "Ubuntu");
    assert.throws(() => selectWsl2Distribution("Ubuntu\nubuntu\n", ""), /installed/);
  });
  test("round-trips a checkout with spaces through literal arguments and proves the runtime", () => {
    const checkout = "C:\\Work\\MoM repo", calls = [],
      deps = { platform: "win32", arch: "x64", realpath: (file) => file,
        spawn: (exe, args, options) => {
          assert.equal(exe, "C:\\Windows\\System32\\wsl.exe"); assert.equal(options.shell, false); calls.push(args);
          const out = args[0] === "--list" ? args[1] === "--quiet" ? "Build\r\n" : "* Build Stopped 2\r\n" :
            args.includes("/usr/bin/uname") ? "6.6.87.2-microsoft-standard-WSL2\n" : args.includes("-u") ? "/mnt/c/Work/MoM repo\n" : checkout + "\n";
          return { status: 0, signal: null, stdout: Buffer.from(out, "utf16le") };
        } };
    const result = prepareWindowsWslRelease(checkout, { SystemRoot: "C:\\Windows" }, deps);
    assert.equal(result.distribution, "Build"); assert.equal(result.checkout, "/mnt/c/Work/MoM repo");
    assert.deepEqual(calls[3], [ "--distribution", "Build", "--exec", "/usr/bin/wslpath", "-u", checkout ]);
    assert.throws(() => prepareWindowsWslRelease(checkout, {}, { ...deps, platform: "linux" }), /Windows x64/);
    assert.throws(() => prepareWindowsWslRelease("C:\\Work\\Other", {}, deps), /round-trip/);
    const failed = () => ({ status: 1, stdout: Buffer.alloc(0) });
    assert.throws(() => prepareWindowsWslRelease(checkout, {}, { ...deps, spawn: failed }), /preflight failed/);
    const original = deps.spawn, wrongKernel =
      (exe, args, options) => args.includes("/usr/bin/uname") ?
        { status: 0, stdout: Buffer.from("Linux ordinary kernel\n") } : original(exe, args, options);
    assert.throws(() => prepareWindowsWslRelease(checkout, {}, { ...deps, spawn: wrongKernel }), /WSL2 kernel/);
  });
});

/** Inert npm/binary fixtures only; no installation, compiler, WSL or network is started. */
function fixture_3(t) {
  const base = plainTempDir(t, "mom-wsl-node-"), workspace = path.join(base, "workspace"), npmCli = path.join(base, "npm-cli.js"),
    calls = [], version = require("../package.json").devDependencies.esbuild;
  fs.writeFileSync(npmCli, "fixture npm\n");
  const dependencies = { npmCli, nodeVersion: reviewedBuildNode(), verifyScope() {
    calls.push("scope");
  },
  run:
    (command, args) => {
      if (command === process.execPath) {
        calls.push("npm"); assert.equal(args[0], npmCli); assert.ok(args.includes("--ignore-scripts")); assert.ok(args.includes("--include=optional"));
        const userConfig = args.find(arg => arg.startsWith("--userconfig="))?.slice("--userconfig=".length),
          globalConfig = args.find(arg => arg.startsWith("--globalconfig="))?.slice("--globalconfig=".length);
        assert.ok(userConfig && globalConfig); assert.notEqual(userConfig, globalConfig);
        assert.equal(fs.readFileSync(userConfig, "utf8"), ""); assert.equal(fs.readFileSync(globalConfig, "utf8"), "");
        const root = args[args.indexOf("--prefix") + 1]; assert.ok(root);
        const binary = path.join(root, "node_modules/@esbuild/linux-x64/bin/esbuild");
        fs.mkdirSync(path.dirname(binary), { recursive: true }); fs.writeFileSync(binary, "fixture Linux esbuild\n"); fs.chmodSync(binary, 0o755);
        fs.mkdirSync(path.join(root, "npm-cache")); fs.writeFileSync(path.join(root, "npm-cache/temporary"), "reproducible npm cache\n");
        return { status: 0, signal: null };
      }
      calls.push("version"); assert.match(command, /\/node_modules\/@esbuild\/linux-x64\/bin\/esbuild$/);
      return { status: 0, signal: null, stdout: version + "\n" };
    } };
  return { base, workspace, calls, dependencies };
}

describe("Separate WSL build-only Node dependencies", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("uses original lockfiles and reuses the Linux bundler without npm or writes", t => {
    const f = fixture_3(t), first = prepareLocalWslNode(f.workspace, f.dependencies), receipt = path.join(first.root, "admitted.json"),
      before = fs.statSync(receipt).mtimeMs, count = f.calls.length, second = prepareLocalWslNode(f.workspace, f.dependencies);
    assert.equal(first.reused, false); assert.equal(second.reused, true); assert.equal(first.sha256, second.sha256);
    assert.deepEqual(f.calls.slice(count), [ "scope" ]); assert.equal(fs.statSync(receipt).mtimeMs, before);
    assert.equal(fs.existsSync(path.join(first.root, "npm-cache")), false);
    assert.deepEqual(fs.readFileSync(path.join(first.root, "package-lock.json")), fs.readFileSync(path.join(__dirname, "../package-lock.json")));
  });
  test("rejects changed binaries and unknown generation state instead of reinstalling", t => {
    const f = fixture_3(t), result = prepareLocalWslNode(f.workspace, f.dependencies); fs.appendFileSync(result.binary, "changed");
    assert.throws(() => prepareLocalWslNode(f.workspace, f.dependencies), /dependency or original lock/);
    assert.equal(f.calls.filter(call => call === "npm").length, 1);
    const g = fixture_3(t), fresh = prepareLocalWslNode(g.workspace, g.dependencies); fs.writeFileSync(path.join(fresh.root, "unknown"), "keep");
    assert.throws(() => prepareLocalWslNode(g.workspace, g.dependencies), /unknown state/);
    assert.equal(fs.readFileSync(path.join(fresh.root, "unknown"), "utf8"), "keep");
  });
  test("preserves failed npm output and refuses an implicit retry", t => {
    const f = fixture_3(t), deps = { ...f.dependencies, run: () => ({ status: 1 }) };
    assert.throws(() => prepareLocalWslNode(f.workspace, deps), /installation failed; preserve/);
    assert.throws(() => prepareLocalWslNode(f.workspace, f.dependencies), /incomplete/);
    assert.equal(f.calls.includes("npm"), false);
  });
  fixtureTest("requires the enforced scope and pinned Node before creating a workspace", fixture_3, (f) => {
    assert.throws(() => prepareLocalWslNode(f.workspace, { ...f.dependencies, verifyScope() { throw new Error("scope missing"); } }), /scope missing/);
    assert.throws(() => prepareLocalWslNode(f.workspace, { ...f.dependencies, nodeVersion: "v22.0.0" }), /pinned build Node/);
    assert.equal(fs.existsSync(f.workspace), false);
  });
});

const repo_1 = fs.realpathSync(path.resolve(__dirname, ".."));
// The default archive name carries the package version, so a release bump needs no test edit.
const { version } = require("../package.json");

/** No producer runs: retain only the actual API boundary fields inspected by the frontdoor. */
function fixture_4(t, target = "linux") {
  const { workspace } = workspaceFixture(t, "distribution"),
    configFile = path.join(workspace, "application-sdk.json"), output = path.join(workspace, "candidate"),
    notices = path.join(repo_1, "THIRD-PARTY-NOTICES.txt"), calls = [];
  fs.writeFileSync(configFile, JSON.stringify({ ...(target === "win32" ? { windowsSdk: {}} : {}),
    notices: { path: notices, sha256: fileHash(notices) }}));
  const sdk = { workspace, configFile, tools: { cmake: "/fixture/cmake" }};
  const dependencies = {
    verifyScope() { calls.push("scope"); },
    review() { calls.push("notices"); return { notice: { sha256: fileHash(notices) }}; },
    preparePacking() { calls.push("packing-tool"); return { upx: "/fixture/upx", upxSha256: "0".repeat(64) }; },
    build(config, directory, packing, env) {
      calls.push("build"); assert.equal(config, configFile); assert.equal(directory, output);
      assert.equal(env["MOM_AOT_BUILD_ONLY"], "1"); assert.ok(packing);
      fs.mkdirSync(output); const executable = path.join(output, target === "win32" ? "mom.exe" : "mom"); fs.writeFileSync(executable, "inert fixture");
      return { artifact: { path: executable, sha256: fileHash(executable), bytes: fs.statSync(executable).size }};
    },
    audit(entrypoint, options = {}) {
      calls.push(options.archive ? "archive-audit" : "binary-audit"); assert.equal(entrypoint, path.join(output, "entrypoint.json"));
      if (options.archive) { assert.equal(options.archive.tool, "/fixture/cmake"); }
    },
    package(_entrypoint, _cmake, version) {
      calls.push("package"); const archive = path.join(output, `mom-v${version}-${target === "win32" ? "win.zip" : "lin.tgz"}`); fs.writeFileSync(archive, "inert archive");
      return { archive: { path: archive, bytes: fs.statSync(archive).size, sha256: fileHash(archive) }};
    },
  };
  return { workspace, configFile, output, dependencies, calls,
    build: (env = {}) => buildLocalNativeDistribution(sdk, output, env, dependencies) };
}

const distributionTest = fixtureTests({}, fixture_4);

test.describe("Local native distribution assembly", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  testCases([
    [ "builds, audits, packages and re-audits through shared APIs before writing the checksum", "linux" ],
    [ "Windows-target WSL assembly delegates the unchanged descriptor to the same release pipeline", "win32" ],
  ], (t, target) => {
    const f = fixture_4(t, target), original = fs.readFileSync(f.configFile), result = f.build();
    assert.deepEqual(f.calls, [ "scope", "notices", "packing-tool", "build", "binary-audit", "package", "archive-audit" ]);
    assert.deepEqual(fs.readFileSync(f.configFile), original);
    const name = path.basename(result.archive.path);
    if (target === "win32") {
      assert.equal(path.basename(result.executable.path), "mom.exe");
      assert.equal(name, `mom-v${version}-win.zip`);
    }
    assert.equal(fs.readFileSync(result.sidecar, "utf8"), `${result.archive.sha256}  ${name}\n`);
    assertProperties(result, { runtimeTested: false, publicationQualified: false });
  });
  distributionTest("requires the actual memory scope before inspecting or mutating paths", f => {
    f.dependencies.verifyScope = () => { throw new Error("scope absent"); };
    assert.throws(f.build, /scope absent/);
    assert.deepEqual(f.calls, []); assert.equal(fs.existsSync(f.output), false);
  });
  distributionTest("uses the shared version normalizer for an explicit release-version override", f => {
    const result = f.build({ MOM_RELEASE_VERSION: "v0.9.4-test" });
    assert.equal(path.basename(result.archive.path), "mom-v0.9.4-test-lin.tgz");
    assert.match(fs.readFileSync(result.sidecar, "utf8"), /mom-v0\.9\.4-test-lin\.tgz\n$/);
  });
  distributionTest("rejects an invalid version before tool acquisition or build mutation", f => {
    assert.throws(() => f.build({ MOM_RELEASE_VERSION: "../bad" }), /Invalid release version/);
    assert.deepEqual(f.calls, [ "scope" ]); assert.equal(fs.existsSync(f.output), false);
  });
  distributionTest("preserves existing candidate evidence without invoking producers", f => {
    fs.mkdirSync(f.output); fs.writeFileSync(path.join(f.output, "keep"), "keep");
    assert.throws(f.build, /fresh workspace-owned output/);
    assert.deepEqual(f.calls, [ "scope" ]); assert.equal(fs.readFileSync(path.join(f.output, "keep"), "utf8"), "keep");
  });
  distributionTest("rejects a stale notice binding before fetching the packer or building", f => {
    fs.writeFileSync(f.configFile, JSON.stringify({ notices: { path: "/wrong", sha256: "0".repeat(64) }}));
    assert.throws(f.build, /current reviewed distribution notices/);
    assert.deepEqual(f.calls, [ "scope", "notices" ]);
  });
  distributionTest("a build failure does not package or write passing checksum evidence", f => {
    f.dependencies.build = () => { throw new Error("compiler failed"); };
    assert.throws(f.build, /compiler failed/);
    assert.deepEqual(f.calls, [ "scope", "notices", "packing-tool" ]);
  });
  distributionTest("changed descriptor bytes are rejected after packaging rather than certified", f => {
    const audit = f.dependencies.audit;
    f.dependencies.audit = (entrypoint, options) => {
      audit(entrypoint, options); if (options?.archive) { fs.appendFileSync(f.configFile, " "); }
    };
    assert.throws(f.build, /inputs changed during assembly/);
    assert.equal(fs.existsSync(path.join(f.output, `mom-v${version}-lin.tgz.sha256`)), false);
  });
});
