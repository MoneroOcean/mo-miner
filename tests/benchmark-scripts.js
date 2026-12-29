"use strict";

const {
  test, assert, fs, path, spawnSync, assertFields, assertIncludes, assertMatches, assertRows, assertThrowsEach,
  expectRun, mkdir, mockEnv, plainDirectoryTest, plainTempDir, readJson, repo: repoRoot, sha256, writeFile,
  writeFiles, writeJson,
} = require("./common/host-test");
const os = require("node:os");
const { dispatch } = require("./common/logic-win-dispatch");
const benchmark = require("../scripts/benchmark-gpu-algos");
const performance = require("../scripts/readme-performance");
const { windowsCmdArgs } = require("../scripts/windows-command");
const { windows, scriptPath, readScript } = require("./common/logic-win-scripts");

const metadata = readJson(path.join(repoRoot, "package.json"));
const quietNpm = { npm_config_update_notifier: "false", npm_config_audit: "false", npm_config_fund: "false" };

test.describe("Correctness test dispatcher", { concurrency: false }, () => {
  const modules = new Set([ "run-hash.js", "run-perf.js", "perf.js", "vectors.js", "ipc-followon.js", "windows-script-safety.js" ]);

  function dispatchedFiles(suite, options) {
    const result = dispatch(suite, options), local = suite === "logic" || suite === "host";
    assert.ok(result.calls.length === 1 && result.routed.length === (local ? 0 : 1));
    assert.equal(result.calls[0].command, local ? "fixture-local-node" : "fixture-hardware-runner");
    const args = result.calls[0]?.args;
    assert.ok(args && args.includes("--test-concurrency=1"));
    assert.deepEqual(args.slice(0, 2), [ "--require", "./tests/common/no-pool-network.js" ]);
    const files = args.filter((arg) => /^tests\/.*\.js$/.test(arg));
    assert.equal(new Set(files).size, files.length, "suite dispatch duplicated a test file");
    return files;
  }

  function assertRejectedDispatch(result) {
    assert.ok(result.exitCode === 1 && result.errors.length && result.calls.length === 0 && result.routed.length === 0);
  }

  const logicFiles = dispatchedFiles("logic");

  plainDirectoryTest("top-level files, npm scripts, and npm test check-first forwarding maintain exact suite boundaries", "mom-npm-test-dispatch-", (temp) => {
    const hardware = [ "cpu", "engineering", "gpu", "gpu-discrete", "gpu-fishhash-batch", "gpu-integrated", "gpu-multi",
      "gpu-pearlhash-fixed-b", "gpu-portable-cpu" ].flatMap((suite) => dispatchedFiles(suite));
    const dispatched = new Set([ ...hardware, ...[ "all", "logic", "host" ].flatMap((suite) => dispatchedFiles(suite)) ]);
    assert.deepEqual(fs.readdirSync(__dirname).filter((n) => n.endsWith(".js") && modules.has(n) === dispatched.has("tests/" + n)), []);
    assert.deepEqual(logicFiles.filter((f) => hardware.includes(f) || [ "tests/all.js", "tests/host.js" ].includes(f)), []);

    const expected = [ "dev", "build:release", "check", "lint", "test", "test:perf", "test:release-gpu", "typecheck" ].sort();
    assert.deepEqual(Object.keys(metadata.scripts).sort(), expected);
    assert.deepEqual(Object.keys(metadata.scriptDescriptions).sort(), expected);
    for (const desc of Object.values(metadata.scriptDescriptions)) { assert.ok(typeof desc === "string" && desc.trim()); }
    assert.equal(metadata.scripts.test, "npm run check && node tests/run-hash.js");

    writeJson(path.join(temp, "package.json"), { scripts: { check: "node check.cjs", test: metadata.scripts.test }});
    writeFiles(temp, {
      "check.cjs": 'console.log("FIXTURE_CHECK");process.exitCode=process.env.FIXTURE_CHECK_FAIL==="1"?7:0;\n',
      "tests/run-hash.js": 'console.log("FIXTURE_HASH="+JSON.stringify(process.argv.slice(2)));\n',
    });
    const npmCli = process.env["npm_execpath"], cmd = !npmCli && windows;
    const command = npmCli ? process.execPath : cmd ? "cmd.exe" : "npm";
    const args = cmd ? windowsCmdArgs([ "npm.cmd", "test", "--", "gpu-integrated" ]) : [ ...(npmCli ? [ npmCli ] : []), "test", "--", "gpu-integrated" ];
    for (const fail of [ false, true ]) {
      const result = spawnSync(command, args, {
        cwd: temp, encoding: "utf8", timeout: 20000, windowsVerbatimArguments: cmd,
        env: { ...process.env, ...quietNpm, FIXTURE_CHECK_FAIL: fail ? "1" : "0" },
      });
      assert.equal(result.error, undefined);
      assert.deepEqual(result.stdout.split(/\r?\n/).filter((l) => l.startsWith("FIXTURE_")),
        fail ? [ "FIXTURE_CHECK" ] : [ "FIXTURE_CHECK", 'FIXTURE_HASH=["gpu-integrated"]' ]);
      assert.equal(result.status === 0, !fail, result.stderr);
    }
  });

  test("logic, all, host, and hardware suites dispatch expected files, scrub build controls, and isolate candidate/OpenCL envs", () => {
    assertIncludes(logicFiles, [ "tests/native-notices.js", "tests/native-notice-review.js", "tests/native-path.js" ]);
    assertRows([ "linux", "win32", "darwin" ], (platform) =>
      assert.deepEqual(dispatchedFiles("logic", { platform }).sort(), [ ...logicFiles ].sort(), platform));

    const buildEnv = { MOM_CPU_MARCH: "native", MOM_FORCE_REBUILD: "1", MOM_NATIVE_CACHE: "0" };
    for (const suite of [ "logic", "host" ]) {
      const childEnv = dispatch(suite, { env: buildEnv }).calls[0]?.env || {};
      for (const key of Object.keys(buildEnv)) { assert.ok(Object.hasOwn(childEnv, key) && childEnv[key] === undefined); }
    }
    assert.equal(Object.hasOwn(dispatch("cpu", { env: buildEnv }).routed[0]?.env || {}, "MOM_CPU_MARCH"), false);

    const allFiles = dispatchedFiles();
    assert.deepEqual(allFiles.filter((f) => logicFiles.includes(f)).sort(), [ ...logicFiles ].sort());
    assertIncludes(allFiles, [ "tests/native-addon.js", "tests/all.js" ]);

    const hostFiles = dispatchedFiles("host");
    assert.deepEqual(hostFiles.sort(), [ "tests/host.js", ...logicFiles, "tests/hoohash-host.js", "tests/qpow-host.js", "tests/pearlhash-claim.js" ].sort());
    assert.equal(hostFiles.includes("tests/native-addon.js"), false);

    for (const [ suite, files ] of Object.entries({
      cpu: [ "tests/cpu.js", "tests/native-addon.js" ], gpu: [ "tests/gpu.js" ], "gpu-discrete": [ "tests/discrete-gpu.js" ],
      "gpu-integrated": [ "tests/integrated-gpu.js" ], "gpu-multi": [ "tests/multi-gpu.js" ],
      "gpu-portable-cpu": [ "tests/portable-gpu-cpu.js" ], "gpu-fishhash-batch": [ "tests/fishhash-batch.js" ],
      "gpu-pearlhash-fixed-b": [ "tests/pearlhash-fixed-b.js" ],
    })) { assert.deepEqual(dispatchedFiles(suite), files); }

    const candEnv = { MOM_TEST_EXECUTABLE: "/candidate/mom" };
    assert.deepEqual(dispatchedFiles("cpu", { env: candEnv }), [ "tests/cpu.js" ]);
    assertIncludes(dispatchedFiles("all", { env: candEnv }), [ "tests/all.js" ], [ "tests/native-addon.js" ]);
    assert.deepEqual(dispatchedFiles(undefined, { sourceCheckout: false }), [ "tests/all.js" ]);

    for (const suite of [ "all", "gpu", "gpu-discrete" ]) {
      assert.deepEqual(dispatch(suite, { env: { MOM_GPU_BACKEND: "opencl", MOM_GPU_TEST_VENDORS: "intel" }}).calls[0]?.env, { MOM_GPU_TEST_VENDORS: undefined });
      assert.deepEqual(dispatch(suite, { env: { MOM_GPU_BACKEND: "intel", MOM_GPU_TEST_VENDORS: "intel" }}).calls[0]?.env, { MOM_GPU_TEST_VENDORS: "intel" });
    }
  });

  test("dispatcher rejects release-only source suites, non-Linux host runs, and unknown/prototype suite names", () => {
    for (const suite of [ "logic", "host" ]) { assertRejectedDispatch(dispatch(suite, { sourceCheckout: false })); }
    for (const platform of [ "win32", "darwin" ]) { assertRejectedDispatch(dispatch("host", { platform })); }
    for (const suite of [ "not-a-suite", "constructor", "__proto__" ]) { assertRejectedDispatch(dispatch(suite)); }
  });
});

test.describe("Benchmark and installer scripts", { concurrency: false }, () => {
  test.beforeEach((t) => { t.mock.method(console, "error", () => undefined); });

  test.describe("Benchmark options and process lifecycle", () => {
    const writeFakeMom = (temp, benchBody, algosBody = 'process.stdout.write(\'MOM_ALGORITHMS {"fake":"gpu1"}\\n\');') =>
      writeFile(path.join(temp, "mom.js"), `"use strict";
        if (process.argv[2] === "algos") { ${algosBody} }
        else if (process.argv[2] === "bench") {
          process.stdin.setEncoding("utf8");
          process.stdin.on("data", (d) => { if (d.includes("close")) { process.exit(0); } });
          ${benchBody}
        } else { process.exitCode = 2; }`);

    const runBenchmark = (temp, outputPath, samples, warmup, args, options) =>
      expectRun(process.execPath, [ require.resolve("../scripts/benchmark-gpu-algos"), "--output", outputPath, "--label", "fixture",
        "--samples", samples, "--warmup-samples", warmup, "--timeout-ms", "30000", "--algos", "fake", ...args ],
      { cwd: temp, timeout: 5000, ...options });

    test("GPU benchmark options enforce bounds/defaults and graceful-only mode disables signal fallbacks", () => {
      assert.deepEqual(benchmark.parseOptions([
        "--output", "result.json", "--samples", "3", "--warmup-samples", "2", "--timeout-ms", "30000",
        "--algos", "zhash, nexapow", "--backend", "sycl", "--dev", "gpu1*[intensity=1]",
      ], "linux", "x64"), {
        outputPath: path.resolve("result.json"), label: "linux-x64", samplesWanted: 3, warmupSamples: 2,
        timeoutMs: 30000, requested: [ "zhash", "nexapow" ], backend: "sycl", dev: "gpu1*[intensity=1]", executable: undefined,
      });
      assertThrowsEach((argv) => benchmark.parseOptions(argv), [
        [[ "--unknown", "x" ], /Unknown option/ ], [[ "--samples", "0" ], /at least 1/ ],
        [[ "--timeout-ms", "NaN" ], /at least 30000/ ], [[ "--backend", "invalid" ], /Invalid GPU backend/ ],
      ]);
      assertFields(benchmark.parseOptions([]), { samplesWanted: 3, warmupSamples: 1 });
      assertMatches(readScript("benchmark-gpu-algos.js"), [
        /const gracefulOnly = process\.env\["MOM_BENCHMARK_GRACEFUL_ONLY"\] === "1";/,
        /else if \(!gracefulOnly\) \{\s*killProcessTree\(child, "SIGTERM"\);\s*\}/,
        /if \(!gracefulOnly\) \{\s*forceTimer = setTimeout\(\(\) => killProcessTree\(child, "SIGKILL"\), 10000\);\s*\}/,
      ]);
    });

    test("GPU benchmark graceful-only discovery waits for natural runtime initialization", async (t) => {
      const prev = process.cwd();
      t.after(() => process.chdir(prev));
      const temp = plainTempDir(t, "mom-gpu-discovery-timeout-test-");
      mockEnv(t, { MOM_BENCHMARK_GRACEFUL_ONLY: "1" });
      const options = { outputPath: path.join(temp, "report.json"), label: "discovery-fixture",
        samplesWanted: 1, warmupSamples: 0, timeoutMs: 50, requested: [], backend: undefined, dev: undefined };
      writeFakeMom(temp, "process.exitCode = 2;", 'setTimeout(() => process.stdout.write("MOM_ALGORITHMS { }\\n"), 300);');
      process.chdir(temp);
      await assert.rejects(benchmark.main(options), /algorithms did not report any GPU jobs/);
      const timeout = /algorithms failed:.*(?:ETIMEDOUT|timed out|SIGTERM)/i;
      delete process.env["MOM_BENCHMARK_GRACEFUL_ONLY"];
      await assert.rejects(benchmark.main(options), timeout);
      process.env["MOM_BENCHMARK_GRACEFUL_ONLY"] = "0";
      await assert.rejects(benchmark.main(options), timeout);
    });

    plainDirectoryTest("GPU benchmark runner samples rates with loop stats and stops promptly on split compute-core errors", "mom-gpu-benchmark-test-", (temp) => {
      const okDir = mkdir(path.join(temp, "ok")), okReport = path.join(okDir, "missing/report.json");
      const rate = "Algo fake (gpu1:auto[sycl]) hashrate: 1.00 KH/s";
      const loop = "LOOPSTAT t=123 wall=10.0s cpu=4.5% dispatch=99.0% msg=0.001s post=0.002s iters=3 jobs=1 max_msg=0.2ms max_post=0.3ms\n";
      writeFakeMom(okDir, `for (let s = 0; s < 3; s += 1) { console.log(${JSON.stringify(rate)}); } process.stderr.write(${JSON.stringify(loop)});`);
      runBenchmark(okDir, okReport, "2", "1", [ "--dev", "gpu1*[workgroup=256]" ], {
        env: { ...process.env, MOM_LOOP_STATS: "1" }, stderr: loop,
        stdout: "\n=== fixture: fake (gpu1*[workgroup=256]) ===\n" + (rate + "\n").repeat(3) + `\nWrote ${okReport}\n`,
      });
      const report = readJson(okReport);
      assert.deepEqual(report.jobs, { fake: "gpu1*[workgroup=256]" });
      assertFields(report.results[0], { status: "ok" });
      assert.ok(report.results[0]?.warmup_samples.length === 1 && report.results[0]?.samples.length === 2);
      assert.deepEqual(report.results[0]?.loop_stats, [{
        timestamp: 123, wall_seconds: 10, cpu_percent: 4.5, dispatch_percent: 99,
        message_seconds: 0.001, post_seconds: 0.002, iterations: 3, jobs: 1, max_message_ms: 0.2, max_post_ms: 0.3,
      }]);

      const errDir = mkdir(path.join(temp, "err")), errReport = path.join(errDir, "report.json");
      writeFakeMom(errDir, 'process.stdout.write("ERROR: Compute core "); setTimeout(() => process.stdout.write("error: fixture\\n"), 10);');
      const started = Date.now();
      runBenchmark(errDir, errReport, "1", "0", [], {
        status: 1, stdout: "\n=== fixture: fake (gpu1) ===\nERROR: Compute core error: fixture\n", stderr: /fixture failed: fake=compute-error/,
      });
      assert.ok(Date.now() - started < 5000 && readJson(errReport).results[0]?.status === "compute-error");
    });
  });

  test.describe("Installer security and deployment", () => {
    function makeStubBin(t, prefix, commands) {
      const temp = plainTempDir(t, prefix), bin = path.join(temp, "bin");
      for (const [ name, script ] of Object.entries(commands)) { writeFile(path.join(bin, name), script, 0o755); }
      return { temp, bin, env: { ...process.env, PATH: `${bin}${path.delimiter}${process.env["PATH"] ?? ""}` }};
    }

    const shellTest = (name, run) => test(name, { skip: windows }, run);
    const baseInstaller = [ scriptPath("install-dev.sh"), "--component", "base" ];
    const windowsInstaller = readScript("install-dev.ps1");
    const validateWorkspace = (workspace, options) => expectRun("bash", [ ...baseInstaller, "--validate-only", "--workspace", workspace ], options);

    test("Windows installer static contracts authenticate artifacts, pin 2026.2 oneAPI and optional Perl, and own dedicated workspaces", () => {
      assert.doesNotMatch(windowsInstaller.match(/function Install-Msi\([\s\S]*?\n}/)?.[0] ?? "", /Assert-Authenticode/);
      assertMatches(windowsInstaller, [
        /Download 'https:\/\/www\.7-zip\.org\/a\/7z2409-x64\.msi' \$sevenZip\s+Assert-Sha256 \$sevenZip \$sevenZipSha256\s+Install-Msi \$sevenZip/,
        /Download \$hipSdkUrl \$sdkExe\s+Assert-Sha256 \$sdkExe \$hipSdkSha256\s+\$sevenZip/,
        /Download 'https:\/\/aka\.ms\/vs\/17\/release\/vs_BuildTools\.exe' \$installer\s+Assert-Authenticode \$installer/,
        /Download \$openClCpuUrl \$installer\s+Assert-Authenticode \$installer/,
        /Download \$cudaUrl \$installer\s+Assert-Authenticode \$installer/,
        /if \(-not \$KeepWorkspace\) \{\s+#[^\n]+\n\s+#[^\n]+\n\s+Set-Location -LiteralPath \$repo\s+Assert-NoReparseAncestor \$Workspace/,
        /\$oneApiUrl = 'https:\/\/registrationcenter-download\.intel\.com\/akdlm\/IRC_NAS\/728c4418-1b40-47a9-ad51-31530fb27c94\/intel-oneapi-toolkit-2026\.2\.0\.661\.exe'/,
        /\$oneApiComponents = 'intel\.oneapi\.win\.cpp-dpcpp-common'/,
        /oneapi \{ return \(Test-OneApi\)/,
        /\$perlUrl = 'https:\/\/github\.com\/StrawberryPerl\/Perl-Dist-Strawberry\/releases\/download\/SP_54231_64bit\/strawberry-perl-5\.42\.3\.1-64bit-portable\.zip'/,
        /\$perlSha256 = '6a081a811781c30aca51dbc036afd93092af91e3297901f02c17043795a10690'/,
        /\$valid = @\([^\n]*'perl'\)/, /\$defaultComponents = @\([^\n]*'perl'\)/, /perl \{ return Test-Perl \}/,
        /if \(\$components -contains 'perl'\) \{\s+Install-Perl\s+\}/,
        /\$workspaceLeaf -notmatch '\^mom-dev-/, /\$workspaceMarker = Join-Path \$Workspace '\.mom-dev-workspace'/,
        /\[IO\.FileAttributes\]::ReparsePoint/, /Test-MomMarker \$workspaceMarker 'mom development workspace'/,
        /Remove-Item -LiteralPath \$Workspace -Recurse/,
      ]);
      assert.match(readScript("build-windows-adaptivecpp-base.ps1"),
        /Download \$bootstrapUrl \$bootstrapInstaller }\s+Assert-Sha256 \$bootstrapInstaller \$bootstrapSha256\s+Remove-Item \$bootstrapDir/);
      assert.match(readScript("windows-install-helpers.ps1"),
        /'--retry','5','--retry-all-errors','--retry-delay','5',[\s\S]*?'--continue-at','-','-o',\$OutFile,\$Url/);

      const testOneApi = windowsInstaller.match(/function Test-OneApi \{[\s\S]*?\n\}/)?.[0] ?? "";
      assertIncludes(testOneApi, [ "icx.exe", "icx-cl.exe", "icpx.exe" ]);
      const versionPolicy = testOneApi.match(/ProductVersion -notmatch '([^']+)'/)?.[1];
      assert.ok(versionPolicy);
      const matches2026_2 = new RegExp(versionPolicy);
      for (const [ v, exp ] of [[ "2026.2.0.661", true ], [ "2026.2", true ], [ "2026.0.0.661", false ], [ "2026.20.0.661", false ], [ "2026.2preview", false ]]) {
        assert.equal(matches2026_2.test(v), exp);
      }

      const testPerl = windowsInstaller.match(/function Test-Perl\([^\n]*\) \{[\s\S]*?\n\}/)?.[0] ?? "";
      assertMatches(testPerl, [ /\.mom-perl-sha256/, /\$perl -e 'print \$\^O,chr\(10\),\$\^V,chr\(10\)'/, /-ceq 'MSWin32'/, /-ceq \$perlCoreVersion/ ]);
      for (const name of [ "base", "node", "oneapi" ]) {
        const branch = windowsInstaller.match(new RegExp(`if \\(\\$components -contains '${name}'\\) \\{[\\s\\S]*?\\n\\}`))?.[0];
        assert.ok(branch && !/Install-Perl/.test(branch));
      }

      const installPerl = windowsInstaller.match(/function Install-Perl \{[\s\S]*?\n\}/)?.[0] ?? "";
      assertMatches(installPerl, [
        /Install-7Zip/, /Download \$perlUrl \$archive[\s\S]*?Assert-Sha256 \$archive \$perlSha256/,
        /'x','-y','-bso0','-bd','-r',"-o\$extractDir",\$archive,'perl\\\*','c\\bin\\\*\.dll'/,
        /\.mom-perl-sha256/, /Assert-NoReparseAncestor \$perlRoot/,
        /Test-Perl \$extractDir[\s\S]*?Remove-Item -LiteralPath \$perlRoot/,
        /Export-DevelopmentEnvironment MOM_NATIVE_PERL_ROOT \$perlRoot/,
      ]);
      const perlPaths = [ ...installPerl.matchAll(/Add-MachinePath \(Join-Path \$perlRoot '([^']+)'\)/g) ].map((m) => m[1]);
      assert.deepEqual([ ...new Set(perlPaths) ].sort(), [ "c\\bin", "perl\\bin" ]);
      assert.doesNotMatch(installPerl, /Install-Msi|gcc\.exe|g\+\+\.exe|mingw32-make\.exe/);
    });

    test("Dockerfile, Intel compute runtime, and Windows multicompiler docs stay synchronized", () => {
      const dockerfile = readScript("build-combined.dockerfile"), intelRuntime = readScript("install-intel-compute-runtime.sh");
      assertMatches(dockerfile, [
        /RUN bash \/tmp\/mom-install-dev\/install-dev\.sh \\\n {6}--component base,node,oneapi,cuda,dpcpp/,
        /COPY scripts\/install-intel-compute-runtime\.sh/, /RUN bash \/tmp\/mom-install-dev\/install-intel-compute-runtime\.sh/,
        /export MOM_AUTOLYKOS2_INTENSITY="\$\{MOM_AUTOLYKOS2_INTENSITY:-\}"/,
        /for v in MOM_CN_GPU_INTENSITY MOM_NEXAPOW_INTENSITY MOM_AUTOLYKOS2_INTENSITY MOM_AUTOLYKOS2_WORKGROUP MOM_AUTOLYKOS2_SPLIT MOM_AUTOLYKOS2_PROFILE ONEAPI_DEVICE_SELECTOR ZE_AFFINITY_MASK; do\\n/,
      ]);
      assert.ok(!/^ARG (?:NODE_VERSION|DPCPP_RELEASE|DPCPP_ASSET)=/m.test(dockerfile) && !/MOM_(?:NODE_VERSION|DPCPP_RELEASE|DPCPP_ASSET)\s*=/.test(dockerfile));
      assertMatches(intelRuntime, [
        /readonly COMPUTE_RUNTIME_VERSION=26\.31\.39395\.13/, /readonly IGC_VERSION=2\.40\.13/, /readonly LEVEL_ZERO_VERSION=1\.32\.0/,
        /github\.com\/intel\/compute-runtime\/releases\/download/, /github\.com\/intel\/intel-graphics-compiler\/releases\/download/,
        /github\.com\/oneapi-src\/level-zero\/releases\/download/, /ocl-icd-libopencl1 "\$\{packages\[@\]\}"/,
      ]);
      assert.ok((intelRuntime.match(/[0-9a-f]{64}/g) ?? []).length === 8 && !/\/latest(?:\/|\b)/.test(intelRuntime));

      const amdBuilder = readScript("build-windows-adaptivecpp-amd.ps1");
      assertMatches(amdBuilder, [
        /\. \(Join-Path \$PSScriptRoot 'windows-install-helpers\.ps1'\)\n\. \(Join-Path \$PSScriptRoot 'import-vcvars\.ps1'\)/,
        /\nImport-MomVcVars64\n/, /Remove-Item -LiteralPath \$acpp, \$source, \$build -Recurse -Force/,
      ]);
      assert.doesNotMatch(amdBuilder, /\$vswhere|\$vsRoot|\$vcvars|\$vcenv/);
      assertMatches(readScript("windows-multicompiler.md"), [
        /`GPU_GROUP=intel\|arc\|nvidia\|amd` for/, /MOM_GPU_BACKEND=intel\|intel_igpu\|nvidia\|amd\|opencl/, /-Backend opencl/,
      ]);
    });

    shellTest("Linux oneAPI installer, workspace/config validation, and CUTLASS header guard enforce pre-privilege bounds", (t) => {
      const linux = readScript("install-dev.sh"), ready = linux.match(/^oneapi_compilers_ready\(\) \{\n[\s\S]*?^\}/m)?.[0] ?? "";
      assert.ok(ready);
      assertMatches(linux, [ /apt_install intel-oneapi-compiler-dpcpp-cpp-2026\.2/, /ln -sfn 2026\.2 \/opt\/intel\/oneapi\/compiler\/latest/, /oneapi\) oneapi_compilers_ready/ ]);
      const compiler = '#!/bin/sh\nprintf \'%s\\n\' "$MOM_TEST_COMPILER_VERSION"';
      const { bin: compilerDir } = makeStubBin(t, "mom-oneapi-ready-test-", { icx: compiler, icpx: compiler });
      const status = (version) => {
        const res = spawnSync("bash", [ "-c", `${ready}\noneapi_compilers_ready "$1"`, "test", compilerDir ],
          { encoding: "utf8", env: { ...process.env, MOM_TEST_COMPILER_VERSION: version }});
        assert.equal(res.error, undefined);
        return res.status;
      };
      const accepted = "Intel(R) oneAPI DPC++/C++ Compiler 2026.2.0 (2026.2.0.20261001)";
      assert.ok(status(accepted) === 0 && status("Intel(R) oneAPI DPC++/C++ Compiler 2026.0.0") !== 0 && status("Intel(R) oneAPI DPC++/C++ Compiler 2026.20.0") !== 0);
      fs.rmSync(path.join(compilerDir, "icpx"));
      assert.notEqual(status(accepted), 0);

      if (process.platform === "linux") {
        for (const ws of [ "/", "/tmp/compiler-workspace" ]) { validateWorkspace(ws, { status: 2, stderr: /dedicated mom-dev-/ }); }
        const { temp: wsTemp, env: wsEnv } = makeStubBin(t, "mom-dev-validation-test-", { id: "#!/bin/sh\nprintf '%s\\n' 0" });
        const valWs = path.join(wsTemp, "mom-dev-validation");
        validateWorkspace(valWs, { env: wsEnv });
        assert.equal(fs.existsSync(valWs), false);
        const wrongWs = path.join(wsTemp, "mom-dev-wrong-marker");
        const { sentinel } = writeFiles(wrongWs, { ".mom-dev-workspace": "wrong marker", sentinel: "keep" });
        expectRun("bash", [ ...baseInstaller, "--workspace", wrongWs ], { env: wsEnv, status: 2, stderr: /\.mom-dev-workspace marker/ });
        assert.equal(fs.readFileSync(sentinel, "utf8"), "keep");
      }

      const makePrivStubs = (prefix, logId) => {
        const { temp, env } = makeStubBin(t, prefix, {
          id: [ "#!/bin/sh", ...(logId ? [ 'echo id >> "$MOM_INSTALLER_ACTIVITY"' ] : []), "echo 1000" ].join("\n"),
          sudo: '#!/bin/sh\necho sudo >> "$MOM_INSTALLER_ACTIVITY"\nexit 99\n',
        });
        const activity = path.join(temp, "activity");
        return { temp, activity, env: { ...env, MOM_INSTALLER_ACTIVITY: activity }};
      };

      const cfgStub = makePrivStubs("mom-dev-config-test-", true);
      const settings = [
        [ "MOM_NODE_VERSION", "24.15.0", "bad" ], [ "MOM_NODE_SHA256", "0".repeat(64), "0".repeat(63) ],
        [ "MOM_DPCPP_RELEASE", "nightly-2026-07-11", "" ], [ "MOM_DPCPP_ASSET", "sycl_linux.tar.gz", "asset/name" ],
        [ "MOM_DPCPP_SHA256", "0".repeat(64), "0".repeat(63) ], [ "MOM_ADAPTIVECPP_COMMIT", "0".repeat(40), "0".repeat(39) ],
        [ "MOM_CUDA_VERSION", "12-6", "12.6" ], [ "MOM_ROCM_VERSION", "7.1.1", "7.1/evil" ],
        [ "MOM_LLVM_VERSION", "21", "0" ], [ "MOM_BUILD_JOBS", "1", "0" ],
      ];
      const valid = Object.fromEntries(settings);
      for (const [ name, , invalid ] of settings) {
        fs.rmSync(cfgStub.activity, { force: true });
        const { stderr } = expectRun("bash", [ ...baseInstaller, "--validate-only" ],
          { env: { ...cfgStub.env, ...valid, [name]: invalid }, status: 2, stderr: new RegExp(name) });
        assert.ok(stderr.trim().split(/\r?\n/).length === 1 && !fs.existsSync(cfgStub.activity));
      }

      const priv = makePrivStubs("mom-dev-validate-privilege-test-", false), roWs = path.join(priv.temp, "mom-dev-validate-only");
      validateWorkspace(roWs, { env: priv.env });
      assert.ok(!fs.existsSync(priv.activity) && !fs.existsSync(roWs));
      expectRun("bash", [ ...baseInstaller, "--workspace", path.join(priv.temp, "mom-dev-install") ], { env: priv.env, status: 99 });
      assert.equal(fs.readFileSync(priv.activity, "utf8"), "sudo\n");

      const cutlass = scriptPath("install-cutlass.sh"), cutTemp = plainTempDir(t, "mom-cutlass-safety-test-"), curlCalled = path.join(cutTemp, "curl-called");
      const fileDest = writeFile(path.join(cutTemp, "destination-file"), "sentinel");
      const target = path.join(cutTemp, "target"), linkDest = path.join(cutTemp, "destination-link"), linkSent = writeFile(path.join(target, "sentinel"), "sentinel");
      fs.symlinkSync(target, linkDest, "dir");
      const markerDest = mkdir(path.join(cutTemp, "destination")), markerSent = writeFile(path.join(cutTemp, "marker-sentinel"), "keep");
      fs.symlinkSync(markerSent, path.join(markerDest, ".mom-version"), "file");
      for (const [ dest, pattern, sent, exp ] of [
        [ fileDest, /not a directory/, fileDest, "sentinel" ],
        [ linkDest, /destination symlink/, linkSent, "sentinel" ],
        [ markerDest, /version marker symlink/, markerSent, "keep" ],
      ]) {
        const res = spawnSync("bash", [ "-c", 'source "$1"; curl() { : > "$MOM_CURL_CALLED"; return 97; }; install_cutlass_headers "$2"',
          "mom-cutlass-safety", cutlass, dest ], { encoding: "utf8", env: { ...process.env, MOM_CURL_CALLED: curlCalled }});
        assert.ok(res.status !== 0 && pattern.test(res.stderr) && fs.readFileSync(sent, "utf8") === exp && !fs.existsSync(curlCalled));
      }
    });

    shellTest("worker toolchain entrypoint and dev container preserve portable runtime, cache, and argument forwarding", (t) => {
      const entrySrc = readScript("multicompiler-entrypoint.sh"), setup = entrySrc.match(/^use_worker_toolchain\(\) \{\n[\s\S]*?\n\}\n/m);
      assert.ok(setup && entrySrc.match(/^[ ]*use_worker_toolchain$/gm)?.length === 2);
      const cuda = (v, dir) => `/usr/local/cuda/${dir}:${v}`;
      for (const backend of [ "intel_igpu", "intel", "opencl", "nvidia", "amd" ]) {
        const res = expectRun("bash", [ "-c", setup[0] + 'use_worker_toolchain\nprintf "%s\\n%s\\n" "$PATH" "$LD_LIBRARY_PATH"\n[ -v OCL_ICD_FILENAMES ] && echo "$OCL_ICD_FILENAMES" || echo unset\necho "$ONEAPI_DEVICE_SELECTOR"' ], {
          env: { PATH: "/usr/bin:/bin", LD_LIBRARY_PATH: "/oneapi/lib", backend, OCL_ICD_FILENAMES: "existing-icd", ONEAPI_DEVICE_SELECTOR: "level_zero:gpu" },
        });
        const portable = [ "intel_igpu", "opencl", "nvidia" ].includes(backend);
        const binPath = portable ? "/opt/dpcpp/bin:/usr/bin:/bin" : "/usr/bin:/bin", libPath = portable ? "/opt/dpcpp/lib:/oneapi/lib" : "/oneapi/lib";
        assert.deepEqual(res.stdout.trimEnd().split("\n"), [
          backend === "nvidia" ? cuda(binPath, "bin") : binPath, backend === "nvidia" ? cuda(libPath, "lib64") : libPath,
          backend === "opencl" ? "unset" : "existing-icd", "level_zero:gpu",
        ], backend);
      }

      const docker = '#!/usr/bin/env bash\nset -eu\ncase "$1 $2" in\n  "buildx version"|"image inspect") exit 0 ;;\n  "container inspect") exit 1 ;;\n  "run "*) shift; printf \'%s\\n\' "$@" >"$R_SH_CAPTURE"; exit 0 ;;\n  *) exit 97 ;;\nesac\n';
      const { temp, bin, env: stubEnv } = makeStubBin(t, "mom-r-sh-cache-test-", { docker });
      const copiedRsh = path.join(temp, "scripts/dev-container.sh"), cacheDir = "SYCL_CACHE_DIR=/root/mom/build/lin/.sycl-cache";
      mkdir(path.dirname(copiedRsh));
      for (const f of [ "dev-container.sh", "dev.js", "build-environment.js", "windows-command.js" ]) { fs.copyFileSync(scriptPath(f), path.join(temp, "scripts", f)); }
      fs.chmodSync(copiedRsh, 0o755);
      writeJson(path.join(temp, "package.json"), { scripts: { dev: metadata.scripts.dev }});
      const forwarded = [ "node", "argument with spaces", "--", "literal;$value*" ];
      expectRun("git", [ "init", "-q", temp ]);

      const baseEnv = {
        PATH: bin + ":/usr/bin:/bin", HOME: mkdir(path.join(temp, "home")), MOM_GPU_BACKEND: "intel",
        MOM_REUSE_BUILT_WORKER: "1", MOM_DOCKER_GPUS: "0", MOM_CONTAINER_NETWORK: "none", MOM_CONTAINER_CPUS: "1",
        MOM_CONTAINER_MEMORY: "256m", MOM_CONTAINER_PIDS: "64", MOM_GPU_TEST_VENDORS: "intel", MOM_CONTAINER_CPUSET: "0,2-3", MOM_NVRTC_ROOT: bin,
      };
      const checkout = sha256(fs.realpathSync(temp)).slice(0, 12), bind = `type=bind,source=${fs.realpathSync(bin)},target=/opt/mom/nvrtc-13.3.33,readonly`;
      for (const [ i, { name, setting, expected = "1", stdin = false, npm, backend }] of [
        { name: "default" }, { name: "explicit-zero", setting: "0", expected: "0" }, { name: "reuse-stdin", stdin: true },
        { name: "npm-forwarding", npm: true }, { name: "intel-integrated", backend: "intel_igpu" }, { name: "intel-integrated-uppercase", backend: "INTEL_IGPU" },
      ].entries()) {
        const capture = path.join(temp, name + ".docker-args"), cache = "SYCL_CACHE_PERSISTENT=" + expected;
        const env = { ...baseEnv, R_SH_CAPTURE: capture, MOM_GPU_LOCK_KEY: "cache-test-" + i };
        if (setting !== undefined) { env["SYCL_CACHE_PERSISTENT"] = setting; }
        if (stdin) { env["MOM_CONTAINER_STDIN"] = "1"; }
        if (backend) { env["MOM_GPU_BACKEND"] = backend; delete env["MOM_GPU_TEST_VENDORS"]; }
        if (npm) { Object.assign(env, quietNpm, { PATH: stubEnv.PATH }); }
        expectRun(npm ? "npm" : "bash", [ ...(npm ? [ "--prefix", temp, "run", "--silent", "dev", "--" ] : [ copiedRsh ]), ...forwarded ],
          { cwd: os.tmpdir(), timeout: 10000, env });
        const args = fs.readFileSync(capture, "utf8").trimEnd().split(/\r?\n/);
        assert.deepEqual(args.slice(-forwarded.length), forwarded);
        assert.ok(args.includes("--init") && args.some((v) => v.includes(`source=${temp},`)) && !args.some((v) => v.startsWith("type=volume,")));
        assert.deepEqual(args.filter((v) => v.startsWith("SYCL_CACHE_PERSISTENT=")), [ cache ]);
        assert.notEqual(args.findIndex((v, pos) => v === "--env" && args[pos + 1] === cache), -1);
        assert.deepEqual(args.filter((v) => v.startsWith("SYCL_CACHE_DIR=")), [ cacheDir ]);
        assert.ok(args[args.indexOf("--cpuset-cpus") + 1] === "0,2-3" && args.includes("-i") === stdin);
        assertIncludes(args, [ bind ], [ "MOM_NVRTC_ROOT", "--gpus" ]);
        assert.equal(args[args.indexOf("--name") + 1], `mom-${backend ? "intel_igpu" : "intel"}-${checkout}`);
        if (backend) { assertIncludes(args, [ "MOM_GPU_BACKEND=intel_igpu", "MOM_GPU_TEST_VENDORS=intel" ], [ "MOM_GPU_TEST_VENDORS=intel_igpu" ]); }
      }
    });
  });

  test.describe("Algorithm coverage, telemetry, and performance thresholds", () => {
    test("Verthash GPU coverage works without MOM_VERTHASH_DATA and performance output bounds diagnostic tails", () => {
      const probe = `"use strict";const assert=require("node:assert/strict"),{hashTests}=require(${JSON.stringify(path.join(repoRoot, "tests/vectors.js"))}),` +
        `{gpuAlgos,gpuVectorsFor,fastVectorFor}=require(${JSON.stringify(path.join(repoRoot, "tests/common/gpu-test-modes.js"))});` +
        'const v=hashTests.filter(d=>d.job?.algo==="verthash");assert.equal(v.length,1);assert.ok(v[0].gpu===true&&v[0].syclCpu===true&&gpuAlgos.includes("verthash"));' +
        'assert.ok(gpuVectorsFor("verthash").length===1&&fastVectorFor("verthash")===v[0]&&v[0].timeoutMs===35*60*1000&&v[0].perfTimeoutMs===5*60*1000);' +
        'process.stdout.write("verthash-vector-probe:passed\\n");';
      const env = { ...process.env }; delete env["MOM_VERTHASH_DATA"]; delete env["NODE_OPTIONS"];
      assert.equal(expectRun(process.execPath, [ "-e", probe ], { cwd: repoRoot, env }).stdout.trim(), "verthash-vector-probe:passed");

      const tail = performance.appendOutputTail("a".repeat(performance.maxCapturedOutput), "useful-tail");
      assert.equal(tail.length, performance.maxCapturedOutput);
      assert.match(tail, /useful-tail$/);
    });
  });
});
