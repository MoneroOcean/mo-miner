"use strict";

const { test, assert, fs, os, path, spawnSync, assertAbsent, assertFields: assertProps, assertImportExcludes,
  assertTamperedFiles,
  assertIncludes, assertMatches, assertProperties, assertRejectsEach, assertRows, assertThrowsEach, editJson,
  elfExecutable, expectRun, fileHashes, fixtureTest, fixtureTests, mkdir, mockEnv, packTarFixture, plainTempDir,
  readJson, repo: root, runNode, sha256, tempDir, testRejections, withEnv, withSymlinkSwap, writeFile, writeFiles,
  writeJson } = require("./common/host-test");
const { isBuiltin } = require("node:module"), vm = require("node:vm");
const ciTar = require("../scripts/native-ci-job"),
  { admitStateMembers, extractState, ioOpenSslChildTimeout, listState, packState, restorePinnedState, safeRelative,
    tarExpandedBytes, linuxNativeSdkDiskPreflight } = ciTar;
const ciSources = require("../scripts/native-ci-linux-sources"),
  { ciPaths, hermesStatePaths, assertGitFetchProvenance, acppStatePaths, assertAcppPreparedSource, linuxSourceStatePaths,
    assertSdkFetchProvenance, assertPreparedSdkPaths, linuxSourceFetchArgs, linuxSourcePreparationPlan, rocmParserSource,
    assertRocmParserReceipt, verifyRocmParserSource, rocmSourceStatePaths, rocmSourceFetchArgs, dpcppCudaInputsStatePaths,
    dpcppSourceArchivePin, dpcppCudaInputPins, zstdStatePaths, openmpStatePaths, ioOpenSslRecipe, hermesBuildCommand,
    assertHermesSdkFingerprints, zstdRecipe, auditZstdSdk, openmpBuildTools, openmpRecipe, linuxNativeSdkLldPath,
    linuxNativeSdkDescriptorConfig } = ciSources;
const { linuxLlvmRecipe, linuxLlvmTools } = require("../scripts/build-native-llvm-sdk");
const { boundedStepMs, nativeCiEnvironment } = require("../scripts/ci/job");
const ciRocm = require("../scripts/native-ci-linux-rocm"),
  { rocmComgrStatePaths, rocmHostStatePaths, rocmHostBuildConfig, rocmResourcesConfig, rocmComgrBuildCommands, buildRocmComgrFromInputs,
    rocmClrHipamdTreeish, assembleRocmHipHeaders, hipHeaderConfigureCommand, provisionRocmHostPackages, admitRocmParserInstallation,
    rocmHostNoticeRows, auditRocmHostNoticeSources, acppCudaHipSdkStatePaths, acppCudaHipSdkBuildCommand, assertAcppCudaHipSdk, buildAcppCudaHipSdk } = ciRocm;
const { copyDpcppBuildInputs, copyCudaBuildInputs, cudaToolkitProbeCMakeLists, cudaToolkitProbeRoot, probeCudaToolkit,
  preparedDpcppCudaSourceOrigin, dpcppCudaInputsManifest, auditDpcppCudaInputs, cudaImagesStatePaths,
  cudaImageWorkerRecipe, cudaNoticeSourcePlan, retainCudaNoticeSources, auditCudaNoticeFiles,
  auditCudaNoticeSources } = require("../scripts/native-dpcpp-cuda-inputs");
const ciRelease = require("../scripts/native-ci-linux-release"),
  { admitLinuxLlvmOutput, ioFinalTar, linuxDpcppStaticStatePaths, buildLinuxDpcppStatic, verifyLinuxCudaImageLinkInputs,
    linuxNativeSdkDescriptorStatePaths, linuxNativeSdkRocmNoticeSources, auditLinuxNativeSdkDescriptorInputArchive,
    auditLinuxNativeSdkDescriptorLineage, linuxNativeGpuProfiles, linuxNativeComponentProfiles,
    linuxNativeComponentStatePaths, linuxNativeAssemblyComponents, linuxNativeAssemblyConfig,
    writeLinuxNativeComponentManifest, auditLinuxNativeComponentTree, linuxNativeComponentArchivePins,
    auditLinuxNativeComponentArchive, partitionLinuxNativeDownloads, restoreLinuxNativeDescriptorHandoff,
    linuxNativeApplicationStatePaths, linuxNativeApplicationBuildCommand, auditLinuxNativeApplicationEntrypoint,
    buildLinuxNativeSdkDescriptor } = ciRelease;
const { windowsNativeCoreStatePaths, windowsNativeCoreDescriptor, windowsNativeCoreDeadlineBudget,
  auditWindowsNativeCoreOutput, packWindowsNativeCoreHandoff, windowsGpuHandoffStatePaths,
  windowsGpuProfileHandoffPlan, windowsGpuDeadlineBudget, windowsGpuProfileCiPreflight, packWindowsGpuHandoff,
  buildWindowsGpuProfileCi, windowsControllerStatePaths, windowsControllerDeadlineBudget, windowsControllerTools,
  windowsControllerIoBuildCommands, windowsControllerHermesBuildCommand, windowsControllerPackageInventory,
  windowsControllerIntelRuntimeEntries, verifyWindowsHermesSourceHandoff,
  packWindowsControllerHandoff } = require("../scripts/native-ci-windows-controller");
const { windowsHostSdkStatePaths, windowsHostSdkDeadlineBudget, windowsHostSdkPackageMembers, validateWindowsLlvmLibraryPolicy,
  auditWindowsLlvmToolFile, mapWindowsLlvmSdkLibraries, composeWindowsLlvmSdkDescriptor, composeLocalWindowsLlvmSdkDescriptor,
  windowsNativeLlvmDescriptorCiStatePaths, windowsNativeLlvmDescriptorCiPreflight, buildWindowsNativeLlvmDescriptorCi,
  windowsNativeLlvmCiStatePaths, windowsNativeLlvmCiRunDeadlineBudget, windowsNativeLlvmCiDeadlineBudget,
  windowsNativeLlvmCiDeadlineRecord, windowsNativeLlvmCiPreflight, buildWindowsNativeLlvmCi } = require("../scripts/native-ci-windows-llvm");
const { runStage } = require("../scripts/run-native-ci");
const { ioArchiveUrls, gitSourceComponents, sourceRecipe, origins, zstdArchiveCatalog, zstdSourceRecipe, windowsHostSdkCatalog } = require("../scripts/fetch-native-sdk-sources");
const { sdkComponents } = require("../scripts/prepare-native-sdk-sources");
const { ioPins } = require("../scripts/build-native-io"), { opensslPin } = require("../scripts/build-native-openssl");
const { zstdPin } = require("../scripts/build-native-zstd"), { hermesPins } = require("../scripts/build-native-hermes");
const { archiveName: windowsLlvmArchiveName, archiveSha256: windowsLlvmArchiveSha256 } = require("../scripts/native-llvm-sdk");
const windowsIntelRuntimeCatalog = require("../runtime/windows-intel-runtime.json");
const { syclRevision } = require("../scripts/native-sycl-inputs"), { pins: dpcppPins } = require("../scripts/native-dpcpp-pins");
const { nvrtcPins } = require("../scripts/probe-static-nvrtc"), { hiprtcHeaders } = require("../scripts/build-native-rocm-resources");
const { staticSyclSdkPlan } = require("../scripts/build-native-sycl-sdk"), { nativeSdkConfig } = require("../scripts/build-native-release");
const { nativeSourceInputs, fileHash, scriptIdentity } = require("../scripts/build-source-inputs");
const { coffObject, windowsGpuDescriptor } = require("./common/local-native-windows");
const { binding, fileBinding, producerBinding } = require("./common/rest-build-release");

const skipLinuxFixedRootTests = { skip: process.platform === "linux" ? false : "public CI state roots are fixed under Linux /tmp" };
const linuxOnlySkip = process.platform !== "linux" && "Linux-specific path/archive fixture";
const oneApiTools = { cc: "/opt/intel/oneapi/compiler/2026.2/bin/icx", cxx: "/opt/intel/oneapi/compiler/2026.2/bin/icpx" };
const cutlassPin = "455d9ba37d57cb214d67b5d1a6070441244b378bcacb2e916c3b86f2a9b02e1c";
const rocmTools = { cc: "/tools/icx", cxx: "/tools/icpx", cmake: "/tools/cmake" };
const oneApiBuildTools = { cmake: "/usr/bin/cmake", ninja: "/usr/bin/ninja", ...oneApiTools };

// Re-evaluate destructured process imports after installing a mock. Restore the old module even if loading fails.
function freshModule(t, id) {
  const key = require.resolve(id), previous = require.cache[key];
  delete require.cache[key];
  t.after(() => { delete require.cache[key]; if (previous) { require.cache[key] = previous; } });
  return require(key);
}

const realTemp = (t, prefix = "mom-ci-") => fs.realpathSync(tempDir(t, prefix));
const linuxCiEnv = (runnerTemp, suffix = "ci-123456-2", jobs = "4", extra = {}) => ({
  ...nativeCiEnvironment({ MOM_NATIVE_CI_SUFFIX: suffix }),
  MOM_NATIVE_CI_SUFFIX: suffix, RUNNER_TEMP: runnerTemp, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: jobs, ...extra,
});
function linuxCi(t, suffix = "ci-123456-2", jobs = "4", extra = {}) {
  const runnerTemp = realTemp(t), environment = linuxCiEnv(runnerTemp, suffix, jobs, extra);
  return { runnerTemp, suffix, environment, paths: withEnv(environment, () => ciPaths()) };
}
// A stale root must fail against the same job that admitted the untouched stage.
function linuxStage(t, derive, suffix) {
  const job = linuxCi(t, suffix);
  const rejectRoot = (patch, pattern = /exactly match/) =>
    assert.throws(() => derive(job.paths, { ...job.environment, ...patch }), pattern);
  return { ...job, state: derive(job.paths, job.environment), rejectRoot };
}
// The source and SDK producers publish sibling tars. Consumers must use the copy under incoming/.
function sourceTars(runnerTemp, name, sdk) {
  const archive = `native-${name}-state-ci-123456-2-sources.tar`;
  return { sourceTar: path.join(runnerTemp, archive), incomingTar: path.join(runnerTemp, "incoming", archive),
    ...(sdk ? { sdkTar: path.join(runnerTemp, `native-linux-${sdk}-sdk-ci-123456-2.tar`) } : {}) };
}
// Only a rejection from the operation itself counts. A check on a path must run after rejection.
function rejectBeforeOutput(run, pattern, ...files) {
  assert.throws(run, pattern);
  assertAbsent(files);
}
function assertFixtureRejections(create, cases, check, defaultPattern) {
  assertThrowsEach(check, cases, defaultPattern, mutate => {
    const fixture = create();
    mutate(fixture);
    return fixture;
  });
}
function assertThrowsMutations(base, mutations, check, pattern) {
  assertFixtureRejections(() => structuredClone(base), mutations, check, pattern);
}
// Each changed field is a distinct bad receipt. Clone before mutating so even a failed check
// cannot change the baseline used by the next case.
const replaceFields = (fields, select = r => r) =>
  Object.entries(fields).map(([ key, value ]) => r => { select(r)[key] = value; });
const badHash = "0".repeat(64), badRevision = "0".repeat(40);
const sdkPinMutations = [
  r => { r.publicationQualified = true; }, r => { r.git.sha256 = badHash; }, r => { r.recipe.sha256 = badHash; },
];
const fetched = target => ({
  version: 1, target, status: "PASS", networked: true, buildOnly: true, compiled: false, publicationQualified: false,
});
function gitFetchFixture(target, source, selected, git = "/usr/bin/git", gitSha256 = "a".repeat(64), fetcherSha256 = "b".repeat(64)) {
  const recipe = sourceRecipe(target), names = Object.keys(selected).sort(),
    roots = Object.fromEntries(names.map(name => [ name, path.join(source, "roots", name) ])),
    components = Object.fromEntries(names.map(name => [ name, {
      origin: selected[name].origin || origins[name], revision: selected[name].revision,
      root: roots[name], gitDirectory: "bare", shallow: true, partialClone: false,
    }])),
    receipt = { ...fetched(target), git: { path: git, sha256: gitSha256 }, fetcherSha256,
      recipe: { sha256: sha256(JSON.stringify(recipe)), files: recipe.graph }, components };
  const checkGit = (record, selectedRoots = roots) =>
    assertGitFetchProvenance(record, selectedRoots, target, source, git, gitSha256, fetcherSha256);
  const checkSdk = record => assertSdkFetchProvenance(record, roots, target, source, fetcherSha256, { path: git, sha256: gitSha256 });
  function rejectSdkChanges(mutations, changedRoots) {
    assertThrowsMutations(receipt, mutations, checkSdk, /does not bind|changed its pinned/);
    assertThrowsEach(badRoots => assertSdkFetchProvenance(receipt, badRoots, target, source, fetcherSha256), [
      [{ ...roots, extra: source }, /does not bind/ ],
      [{ ...roots, ...changedRoots }, /changed its pinned/ ],
    ]);
  }
  return { recipe, names, roots, receipt, git, fetcherSha256, checkGit, checkSdk, rejectSdkChanges };
}
function cudaLicenses(root, terms) {
  const names = [ "cuda-cudart-12-9", "cuda-cudart-dev-12-9", "cuda-nvml-dev-12-9" ],
    packages = Object.fromEntries(names.map(name => [ name, "12.9.79-1" ])),
    licenses = names.map(name => {
      const file = writeFile(path.join(root, "licenses", name, "copyright"), terms?.(name));
      return { package: name, version: packages[name], sourcePath: `/usr/share/doc/${name}/copyright`, ...binding(file) };
    });
  return { packages, licenses };
}

function seedMinimalCudaTree(cudaRoot, fatbinary = "fatbinary\n", extra = []) {
  return writeFiles(cudaRoot, [
    [ "bin/nvcc", "nvcc\n", 0o755 ], [ "bin/ptxas", "ptxas\n", 0o755 ], [ "bin/fatbinary", fatbinary, 0o755 ],
    [ "bin/nvcc.profile", "TOP = $(_HERE_)/..\n" ], [ "include/cuda.h", "cuda\n" ],
    [ "nvvm/libdevice/libdevice.10.bc", "bc\n" ], [ "lib64/libcudart.so", "cudart\n" ],
    [ "lib64/libcudart_static.a", "!<arch>\n" ], [ "lib64/libculibos.a", "!<arch>\n" ], ...extra,
  ]);
}

test.describe("Native release runtime workflow", () => {
  test("runtime input commands admit only the selected executable on its runner", t => {
    const { admitCandidate, admitBinary, runtimeLocation } = require("../scripts/ci/runtime-input");
    const temp = realTemp(t, "mom-native-ci-runtime-validator-"),
      runnerPlatform = process.platform === "win32" ? "win32" : process.platform === "linux" ? "linux" : "unsupported";
    assert.notEqual(runnerPlatform, "unsupported", "the reusable runtime validator tests run on Linux or Windows");
    const mismatchedPlatform = runnerPlatform === "linux" ? "win32" : "linux",
      artifactPlatform = runnerPlatform === "win32" ? "windows" : "linux",
      environment = { RUNNER_TEMP: temp, MOM_NATIVE_CI_SUFFIX: "ci-123456-2", NATIVE_EXPECTED_SHA256: "a".repeat(64), NATIVE_PLATFORM: runnerPlatform };
    assert.deepEqual(admitCandidate(environment),
      { artifact_name: `native-${artifactPlatform}-executable-ci-123456-2`, directory: path.join(temp, "mom-native-runtime-ci-123456-2") });
    assert.equal(admitCandidate({ ...environment, NATIVE_VARIANT: "packed" }).artifact_name,
      `native-${artifactPlatform}-packed-executable-ci-123456-2`);
    assertThrowsEach(overrides => admitCandidate({ ...environment, ...overrides }), [
      [{ NATIVE_VARIANT: "other" }, /variant must be raw or packed/ ],
      [{ NATIVE_EXPECTED_SHA256: "bad" }, /64 lowercase/ ],
      [{ MOM_NATIVE_CI_SUFFIX: "2/../3" }, /MOM_NATIVE_CI_SUFFIX/ ],
      [{ NATIVE_PLATFORM: mismatchedPlatform }, /match this Linux\/Windows x64 runner/ ],
    ]);

    const output = writeFile(path.join(temp, "github-output"), ""),
      cli = runNode("scripts/ci/runtime-input.js", [ "candidate" ], { env: { ...process.env, ...environment, GITHUB_OUTPUT: output }});
    assert.equal(cli.status, 0, cli.stderr || cli.stdout);
    assert.equal(fs.readFileSync(output, "utf8"),
      `artifact_name=native-${artifactPlatform}-executable-ci-123456-2\ndirectory=${path.join(temp, "mom-native-runtime-ci-123456-2")}\n`);

    for (const platform of [ "linux", "win32" ]) {
      const bytes = Buffer.from("native executable fixture\n"),
        env = { ...environment, RUNNER_TEMP: path.join(temp, platform), NATIVE_PLATFORM: platform, NATIVE_EXPECTED_SHA256: sha256(bytes) },
        { directory, binary } = runtimeLocation(env, platform, "raw");
      mkdir(directory);
      if (platform === runnerPlatform) { assert.throws(() => admitCandidate(env), /new absolute runner-temp path/); }
      assert.throws(() => admitBinary(env), /only the expected executable/);
      writeFile(binary, bytes, 0o600);
      assert.deepEqual(admitBinary(env), { binary });
      if (process.platform === "linux" && platform === "linux") { assert.ok(fs.statSync(binary).mode & 0o111); }
      assert.throws(() => admitBinary({ ...env, NATIVE_EXPECTED_SHA256: "0".repeat(64) }), /differs from the explicit build-audit hash/);
      writeFile(path.join(directory, "unexpected.txt"), "extra\n");
      assert.throws(() => admitBinary(env), /only the expected executable/);
    }
  });
});

test.describe("Reproducible npm CI installs", () => {
  test("every package a tracked script requires is a Node builtin or a declared dependency", { skip: !fs.existsSync(path.join(root, ".git")) && "needs a git checkout" }, () => {
    const declared = Object.keys(readJson(path.join(root, "package.json")).devDependencies),
      files = expectRun("git", [ "-C", root, "ls-files", "*.js" ]).stdout.trim().split("\n");
    assert.ok(files.length > 200);
    for (const file of files) {
      for (const [ , name = "" ] of fs.readFileSync(path.join(root, file), "utf8").matchAll(/\brequire\("((?:@[\w.-]+\/)?\w[\w.-]*)(?=["/])/g)) {
        assert.ok(isBuiltin(name) || declared.includes(name), file + " requires undeclared package " + name);
      }
    }
  });

  test("lockfile matches the manifest and pins supported platform binaries", () => {
    const manifest = readJson(path.join(root, "package.json")), lock = readJson(path.join(root, "package-lock.json"));
    assert.equal(lock.lockfileVersion, 3);
    assertProps(lock.packages[""], { name: manifest.name, version: manifest.version, devDependencies: manifest.devDependencies });
    for (const [ name, entry ] of Object.entries(lock.packages)) {
      if (!name) { continue; }
      assert.equal(typeof entry.version, "string", name);
      assert.match(entry.resolved, /^https:\/\/registry\.npmjs\.org\//, name);
      assert.match(entry.integrity, /^sha512-[A-Za-z0-9+/]+={0,2}$/, name);
    }
    assertRows([
      [ "node_modules/@esbuild/linux-x64", manifest.devDependencies.esbuild, "linux" ],
      [ "node_modules/@esbuild/win32-x64", manifest.devDependencies.esbuild, "win32" ],
      [ "node_modules/@typescript/typescript-linux-x64", manifest.devDependencies.typescript, "linux" ],
      [ "node_modules/@typescript/typescript-win32-x64", manifest.devDependencies.typescript, "win32" ],
    ], ([ name, version, platform ]) =>
      assertProps(lock.packages[name], { version, optional: true, os: [ platform ], cpu: [ "x64" ]}));
  });
});

test.describe("Native prerequisite acquisition workflow", () => {
  test("passes the configured bounded job count to the actual Linux LLVM configure command", () => {
    const source = "/tmp/mom-native-prerequisites-ci-123456-2",
      output = "/tmp/mom-native-llvm21-sdk-ci-123456-2/linux-llvm21-sdk",
      plan = jobs => linuxLlvmRecipe(source, output, linuxLlvmTools, jobs),
      phases = [ "llvm-foundation", "llvm-core-analysis", "llvm-core-optimization", "llvm-core-codegen",
        "llvm-x86", "llvm-nvptx", "llvm-amdgpu", "clang-base", "clang-sema", "clang-frontend", "lld", "tools" ];
    assertProps(plan("2").configure, { script: "scripts/build-native-llvm-sdk.js",
      args: [ "configure", path.join(source, "llvm-project-21.1.8.src.tar.xz"), output,
        oneApiBuildTools.cmake, oneApiBuildTools.ninja, oneApiBuildTools.cc, oneApiBuildTools.cxx, "2" ]});
    assert.deepEqual(plan("2").build.map(step => step.args), phases.map(phase => [ "build", output, phase ]));
    assert.deepEqual(plan("2").install.args, [ "install", output ]);
    assert.deepEqual(plan("2").audit.args, [ "audit", output ]);
    assert.equal(plan("4").configure.args.at(-1), "4");
  });

  test("CLI usage lists the maintained stages, not LLVM builder phases", () => {
    const result = runNode("scripts/run-native-ci.js"),
      listed = result.stderr.slice(result.stderr.indexOf(" stage ") + 7).trim().split("|").map(entry => entry.split(" ")[0]);
    assert.equal(result.status, 1);
    assertIncludes(listed,
      [ "sources", "linux-llvm", "linux-llvm-tools", "linux-native-component", "linux-dpcpp-static", "windows-native-gpu" ],
      [ "nvrtc-linux", "nvrtc-windows", "llvm-foundation", "llvm-x86", "clang-sema", "lld", "tools", "configure", "install-audit",
        "linux-jit", "linux-jit-resources", "gnu-headers", "windows-gnu-headers" ]);
  });

  test("installed LLVM admission fails closed when the external handoff pin is absent or malformed", { skip: linuxOnlySkip }, t => {
    const output = path.join(tempDir(t, "mom-native-ci-llvm-handoff-"), "linux-llvm21-sdk");
    writeFiles(output, [[ "result.json", "{}\n", 0o444 ], [ "handoff.json", "{}\n", 0o444 ]]);
    assertThrowsEach(env => admitLinuxLlvmOutput({ output, suffix: "ci-123456-2", env }), [
      [{}, /external handoff pin/ ],
      [{ MOM_NATIVE_LINUX_LLVM_SDK_HANDOFF_SHA256: "bad" }, /external handoff pin/ ],
      [{ MOM_NATIVE_LINUX_LLVM_SDK_HANDOFF_SHA256: "b".repeat(64) }, /manifest is invalid or belongs to another run/ ],
    ]);
  });

  test("oneAPI provisioning reuses a validated 2026.2 install and falls back when it is missing", { skip: linuxOnlySkip }, t => {
    const childProcess = require("node:child_process"), calls = [], compilerRoot = "/opt/intel/oneapi/compiler/2026.2",
      compilerCxx = compilerRoot + "/bin/icpx", compilerLinker = compilerRoot + "/bin/compiler/ld.lld",
      fixtureCompilerRoot = path.join(tempDir(t, "mom-native-ci-oneapi-linker-"), "compiler/2026.2"),
      fixtureLinkerTarget = writeFile(path.join(fixtureCompilerRoot, "bin/compiler/lld"), "fixture linker\n", 0o755),
      toolPaths = new Set([ "/usr/bin/cmake", "/usr/bin/ninja", "/usr/bin/python3", "/usr/bin/ld" ]),
      realRealpath = fs.realpathSync.bind(fs),
      installDev = path.join(root, "scripts/install-dev.sh"), workspace = "/var/tmp/mom-dev-native-test-oneapi";
    const absent = new Set();
    let validationStatus = 0;
    for (const method of [ "statSync", "accessSync" ]) {
      const original = fs[method];
      t.mock.method(fs, method, (file, ...args) => {
        if (method === "accessSync" && String(file) === compilerLinker) { return original(fixtureLinkerTarget, ...args); }
        if (!toolPaths.has(String(file))) { return original(file, ...args); }
        if (absent.has(String(file))) { throw Object.assign(new Error("fixture prerequisite is absent"), { code: "ENOENT" }); }
        return original(process.execPath, ...args);
      });
    }
    const query = [ "-print-prog-name=ld.lld" ];
    t.mock.method(childProcess, "spawnSync", (command, args, options) => {
      calls.push({ command, args, options });
      if (command === compilerCxx) {
        assert.deepEqual(args, query);
        return { error: null, signal: null, status: 0, stdout: compilerLinker + "\n", stderr: "" };
      }
      return { error: null, signal: null, status: command === "sudo" ? 0 : validationStatus };
    });
    t.mock.method(fs, "realpathSync", (file, opts) => String(file) === compilerRoot ? fixtureCompilerRoot
      : String(file) === compilerLinker ? fixtureLinkerTarget : realRealpath(file, opts));
    const { provisionOneApi } = freshModule(t, "../scripts/native-ci-linux-sources"),
      provision = () => provisionOneApi({ env: process.env }, workspace, 60_000),
      flags = [ "--component", "oneapi", "--jobs", "4" ], validate = [ ...flags, "--validate-only" ],
      sudo = [ "env", "MOM_BUILD_JOBS=4", "MOM_DEV_WORKSPACE=" + workspace, installDev, ...flags ];
    provision();
    assert.equal(calls.length, 2);
    assertProps(calls[0], { command: installDev, args: validate });
    assert.ok((calls[0]?.options.timeout || 0) <= 120_000);
    assertProps(calls[1], { command: compilerCxx, args: query });

    calls.length = 0;
    validationStatus = 1;
    provision();
    assert.deepEqual(calls.map(c => c.args), [ validate, sudo, [ ...sudo, "--validate-only" ], query ]);
    assert.equal(calls[3]?.command, compilerCxx);

    calls.length = 0;
    validationStatus = 0;
    absent.add("/usr/bin/cmake");
    assert.throws(provision, /Missing Linux LLVM build prerequisite: \/usr\/bin\/cmake/);
    assert.equal(calls.length, 1);
  });

  test("pins the original I/O and OpenSSL source archives", () => {
    assert.deepEqual(ioArchiveUrls, {
      libuv: "https://dist.libuv.org/dist/v1.51.0/libuv-v1.51.0.tar.gz",
      zlib: "https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz",
    });
    assert.equal(ioPins.libuv.sha256, "5f0557b90b1106de71951a3c3931de5e0430d78da1d9a10287ebc7a3f78ef8eb");
    assert.equal(ioPins.zlib.sha256, "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23");
    assertProps(opensslPin, { version: "3.5.9", sha256: "603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a" });
  });

  test("shrinks I/O/OpenSSL children against one job-start deadline and reserves finalization time", () => {
    const now = Date.UTC(2026, 10, 13, 12), min = m => m * 60_000, epoch = m => String(Math.floor((now + min(m)) / 1000));
    assertRows([[ 50, 15, 0, 15 ], [ 50, 45, 20, 25 ], [ 50, 45, 44, 1 ]], ([ end, cap, at, exp ]) =>
      assert.equal(ioOpenSslChildTimeout(epoch(end), min(cap), now + min(at), min(5)), min(exp)));
    assertThrowsEach(e => ioOpenSslChildTimeout(e, 1000, now), [
      [ "", /job-start deadline/ ], [ "bad", /job-start deadline/ ],
      [ epoch(-1), /deadline expired/ ], [ epoch(61), /60-minute job bound/ ],
    ]);
  });

  test("SDK producer timeout terminates its grandchild process group", { skip: process.platform !== "linux" }, async t => {
    const temporary = tempDir(t, "mom-native-ci-process-group-"), { runNodeProcessGroup } = require("../scripts/native-ci-job"),
      version = spawnSync(fs.realpathSync("/usr/bin/timeout"), [ "--version" ], { encoding: "utf8", timeout: 30_000 });
    if (version.error || version.status !== 0 || !((version.stdout || "") + (version.stderr || "")).includes("GNU coreutils")) {
      assert.throws(() => runNodeProcessGroup("unused.js", [], {}, 1000), /requires GNU coreutils timeout/);
      t.skip("the process-group fixture requires the production GNU Coreutils timeout");
      return;
    }
    const parentScript = writeFile(path.join(temporary, "parent.js"),
        "const { spawn } = require(\"node:child_process\"), child = spawn(process.execPath, [process.argv[2]], { stdio: \"ignore\" });\nrequire(\"node:fs\").writeFileSync(process.argv[3], String(child.pid));\nsetInterval(() => {}, 1000);\n"),
      childScript = writeFile(path.join(temporary, "grandchild.js"), "setInterval(() => {}, 1000);\n");
    const processInfo = pid => {
      try {
        const stat = fs.readFileSync(`/proc/${pid}/stat`, "utf8"), fields = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
        return { state: fields[0] || "", ppid: fields[1] || "", pgrp: fields[2] || "", session: fields[3] || "" };
      } catch (error) {
        if (error?.code === "ENOENT") { return null; }
        throw error;
      }
    };
    const isRunning = pid => { const info = processInfo(pid); return info !== null && info.state !== "Z"; };
    const stopProcess = pid => {
      if (pid && isRunning(pid)) {
        try { process.kill(pid, "SIGKILL"); } catch (e) { if (e?.code !== "ESRCH") { throw e; } }
      }
    };
    let baselinePid, groupedPid;
    try {
      const baselineFile = path.join(temporary, "baseline.pid"),
        baseline = spawnSync(process.execPath, [ parentScript, childScript, baselineFile ], { encoding: "utf8", timeout: 1000, windowsHide: true });
      assert.equal(baseline.error?.code, "ETIMEDOUT");
      baselinePid = Number(fs.readFileSync(baselineFile, "utf8"));
      assert.ok(Number.isSafeInteger(baselinePid) && baselinePid > 1 && isRunning(baselinePid));

      const groupedFile = path.join(temporary, "grouped.pid");
      assert.throws(() => runNodeProcessGroup(path.relative(root, parentScript), [ childScript, groupedFile ], {}, 1000),
        /Bounded SDK producer failed: \S*parent\.js \(deadline\)/);
      groupedPid = Number(fs.readFileSync(groupedFile, "utf8"));
      assert.ok(Number.isSafeInteger(groupedPid) && groupedPid > 1);
      const deadline = Date.now() + 2000;
      while (isRunning(groupedPid) && Date.now() < deadline) { await new Promise(r => setTimeout(r, 25)); }
      const remaining = processInfo(groupedPid);
      assert.ok(!remaining || remaining.state === "Z", `pid=${groupedPid}, proc=${JSON.stringify(remaining)}`);
    } finally {
      stopProcess(groupedPid);
      stopProcess(baselinePid);
    }
  });

  test("component sealing preserves ENOENT and rejects a file replaced after admission", t => {
    const { canonicalFile } = require("../scripts/ci/seal"), file = path.join(realTemp(t, "mom-native-seal-"), "bundle");
    assert.throws(() => canonicalFile(file, "fixture"), { code: "ENOENT" });
    writeFile(file, "one");
    const admitted = canonicalFile(file, "fixture");
    fs.renameSync(file, file + ".original");
    writeFile(file, "two");
    assert.throws(admitted.hash, /changed before hashing/);
  });

  test("seal admits canonical handoff files and appends every hash only after all pass", t => {
    const { seal } = require("../scripts/ci/seal"), directory = realTemp(t, "mom-native-ci-seal-"),
      { "sdk.tar": archive, "result.json": result, "github-output": output, "empty.tar": empty } = writeFiles(directory, {
        "sdk.tar": "Hermes fixture\n", "result.json": "{}\n", "github-output": "", "empty.tar": "",
      }),
      env = { GITHUB_OUTPUT: output };
    seal([ "bundle_sha256=" + archive, "windows_result_sha256=" + result ], env);
    const sealed = `bundle_sha256=${fileHash(archive)}\nwindows_result_sha256=${fileHash(result)}\n`;
    assert.equal(fs.readFileSync(output, "utf8"), sealed);

    const alias = path.join(directory, "alias.tar");
    fs.linkSync(archive, alias);
    assert.throws(() => seal([ "result_sha256=" + result, "bundle_sha256=" + archive ], env), /canonical singly-linked/);
    fs.unlinkSync(alias);

    const cwd = process.cwd();
    process.chdir(directory);
    try { assert.throws(() => seal([ "bundle_sha256=" + path.basename(archive) ], env), /canonical singly-linked/); } finally { process.chdir(cwd); }

    assertThrowsEach(([ args, e = env ]) => seal(args, e), [
      [[[ "bundle_sha256=" + archive, "bundle_sha256=" + result ]], /unique/ ],
      [[[ "Bundle=" + archive ]], /unique/ ],
      [[[ archive ]], /unique/ ],
      [[[]], /Usage/ ],
      [[[ "bundle_sha256=" + archive ], {}], /GITHUB_OUTPUT/ ],
      [[[ "bundle_sha256=" + empty ]], /canonical singly-linked/ ],
    ]);
    if (process.platform !== "win32") {
      const link = path.join(directory, "link.tar");
      fs.symlinkSync(archive, link);
      assert.throws(() => seal([ "bundle_sha256=" + link ], env), /canonical singly-linked/);
    }
    assert.equal(fs.readFileSync(output, "utf8"), sealed);
    const cli = runNode("scripts/ci/seal.js", [ "bundle_sha256=" + path.join(directory, "missing.tar") ],
      { env: { ...process.env, GITHUB_OUTPUT: output }});
    assert.equal(cli.status, 1);
    assert.match(cli.stderr, /^\[native-ci\] /);
  });

  test("shared package copyright capture requires ownership of Debian doc-directory aliases", { skip: linuxOnlySkip }, t => {
    const childProcess = require("node:child_process"), parent = tempDir(t, "mom-generic-copyright-alias-"),
      terms = "fixture owned copyright\n", body = writeFile(path.join(parent, "copyright-source"), terms),
      outRoot = mkdir(path.join(parent, "output")), packageName = "cuda-cudart-dev-12-9",
      source = "/usr/share/doc/" + packageName + "/copyright", resolved = "/usr/share/doc/unlisted-base/copyright",
      ownership = "/usr/share/doc/" + packageName,
      orig = { realpathSync: fs.realpathSync, statSync: fs.statSync, lstatSync: fs.lstatSync, copyFileSync: fs.copyFileSync, openSync: fs.openSync };
    t.mock.method(fs, "realpathSync", file => file === source ? resolved : orig.realpathSync(file));
    t.mock.method(fs, "statSync", file => orig.statSync(file === resolved ? body : file));
    t.mock.method(fs, "lstatSync", file => file === ownership ? { isSymbolicLink: () => true } : orig.lstatSync(file));
    t.mock.method(fs, "copyFileSync", (from, to, flags) => orig.copyFileSync(from === source ? body : from, to, flags));
    t.mock.method(fs, "openSync", (file, flags, mode) => orig.openSync(file === source ? body : file, flags, mode));
    const owner = t.mock.method(childProcess, "spawnSync", (file, args) => {
      assert.equal(file, "/usr/bin/dpkg-query");
      assert.deepEqual(args, [ "-S", ownership ]);
      return { error: null, signal: null, status: 0, stdout: `${packageName}: ${ownership}\n` };
    });
    const { capturePackageCopyright } = freshModule(t, "../scripts/native-dpcpp-cuda-inputs"),
      captured = capturePackageCopyright({ root: outRoot }, packageName, "1.0-1");
    assertProps(captured, { resolvedSourcePath: resolved, ownershipPath: ownership });
    assert.equal(fs.readFileSync(captured.path, "utf8"), terms);
    owner.mock.mockImplementation(() => ({ signal: null, status: 0, stdout: `another-package: ${ownership}\n` }));
    const rejected = path.join(parent, "rejected");
    rejectBeforeOutput(() => capturePackageCopyright({ root: rejected }, packageName, "1.0-1"), /not owned/, rejected);
    assert.throws(() => capturePackageCopyright({ root: rejected }, "../escape", "1.0-1"), /Invalid package copyright identity/);
  });

  test("shared ROCm/COMGR core checks fresh outputs and LLVM admission before mutation", { skip: linuxOnlySkip }, t => {
    const { state } = linuxStage(t, rocmComgrStatePaths, process.pid + "-fixture"), tools = { ...rocmTools };
    let checks = 0;
    rejectBeforeOutput(() => buildRocmComgrFromInputs(state, tools, {}, () => { checks++; throw new Error("fixture LLVM admission failed"); }),
      /fixture LLVM admission failed/, state.resourcesRoot, state.hipHeadersRoot, state.sdkRoot);
    assert.equal(checks, 1);
    t.after(() => fs.rmSync(state.resourcesConfig, { force: true }));
    writeFile(state.resourcesConfig, "preserve fixture\n");
    assert.throws(() => buildRocmComgrFromInputs(state, tools, {}, () => { checks++; }), /fresh canonical output\/config paths/);
    assert.equal(checks, 1);
    assert.equal(fs.readFileSync(state.resourcesConfig, "utf8"), "preserve fixture\n");
  });

  test("static OpenMP stage reuses the same-run pinned LLVM source tar and preserves only a build-only SDK handoff", { skip: linuxOnlySkip }, t => {
    const { runnerTemp, environment, paths } = linuxCi(t), state = openmpStatePaths(paths, environment);
    assertProps(state, {
      archive: "/tmp/mom-native-prerequisites-ci-123456-2/llvm-project-21.1.8.src.tar.xz",
      sdkRoot: "/tmp/mom-native-openmp-sdk-ci-123456-2",
      ...sourceTars(runnerTemp, "llvm21", "openmp"),
      toolsFile: path.join(runnerTemp, "native-openmp-tools-ci-123456-2.json"),
    });
    const resolve = t.mock.method(fs, "realpathSync", () => process.execPath);
    assert.deepEqual(Object.keys(openmpBuildTools()), [ "cc", "cmake", "cxx", "ninja", "readelf", "tar" ]);
    resolve.mock.restore();
    const tools = { cc: "/icx", cxx: "/icpx", cmake: "/cmake", ninja: "/ninja", readelf: "/readelf", tar: "/tar" };
    assertProps(openmpRecipe(state, tools, 2), {
      config: { version: 1, jobs: 2, tools },
      command: { script: "scripts/build-native-openmp-sdk.js", args: [ state.archive, state.sdkRoot, state.toolsFile ]},
    });
    assert.throws(() => openmpStatePaths(paths, { MOM_NATIVE_OPENMP_SDK_DIR: "/tmp/ambient-openmp" }), /exactly match/);
  });

  test("CUDA image provenance must match both admitted link files", () => {
    const include = "/cuda/cuda-images.inc", sidecar = include + ".json",
      includeSha256 = "a".repeat(64), sidecarSha256 = "b".repeat(64),
      images = { include, includeSha256, sidecar, sidecarSha256 },
      linkInputs = { [include]: includeSha256, [sidecar]: sidecarSha256 };
    verifyLinuxCudaImageLinkInputs(images, linkInputs);
    assertThrowsEach(inputs => verifyLinuxCudaImageLinkInputs(images, inputs),
      [{ ...linkInputs, [include]: "c".repeat(64) }, { ...linkInputs, [sidecar]: "c".repeat(64) }, undefined ],
      /differs from the admitted link inputs/);
  });

  test("ACPP and descriptor transport pins reject mismatches before extraction or archive parsing", { skip: linuxOnlySkip }, t => {
    const base = tempDir(t, "mom-ci-dpcpp-consumer-pin-"), archive = writeFile(path.join(base, "cuda.tar"), "transport fixture\n"),
      stop = new Error("input inspection reached"),
      state = { sdkRoot: "unused-sdk", sdkTar: "unused-output", incomingCudaInputsTar: archive,
        incoming: base, dpcpp: { sdkTar: archive }, root: "unused-root", archive: "unused-archive", acpp: { sourceName: "source" }};
    for (const entry of [ buildAcppCudaHipSdk, buildLinuxNativeSdkDescriptor ]) {
      let inspections = 0;
      const inspect = () => { inspections++; throw stop; },
        run = vm.runInNewContext("(" + entry.toString() + ")", {
          fs: { existsSync: () => false, lstatSync: () => undefined }, path, temp: base, canonicalExecutable: file => file,
          acppCudaHipSdkStatePaths: () => state, linuxNativeSdkDescriptorStatePaths: () => state,
          dpcppCudaInputPins, dpcppSourceArchivePin, extractState: inspect, auditLinuxNativeSdkDescriptorInputArchives: inspect,
        }),
        manifest = { MOM_NATIVE_LINUX_DPCPP_CUDA_MANIFEST_SHA256: "1".repeat(64) },
        bundle = { MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256: fileHash(archive) };
      for (const [ env, pattern, count ] of [
        [{ ...manifest, MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256: badHash }, /externally pinned same-run source tar/, 0 ],
        [ bundle, /both have external/, 0 ], [{ ...manifest, ...bundle }, e => e === stop, 1 ], [{}, /both have external/, 1 ],
      ]) {
        assert.throws(() => run({ env }), pattern, entry.name);
        assert.equal(inspections, count, entry.name);
      }
    }
  });

  test("same-run ACPP CUDA/HIP stage consumes admitted same-run DPC++/CUDA and ROCm inputs", { skip: linuxOnlySkip }, t => {
    const { runnerTemp, suffix, environment, paths, state, rejectRoot } = linuxStage(t, acppCudaHipSdkStatePaths);
    assertProps(state, {
      llvmSdk: paths.output + "/sdk", rocmSdk: environment.MOM_NATIVE_ROCM_HOST_SDK_DIR + "/runtime/sdk",
      openmpLibrary: environment.MOM_NATIVE_OPENMP_SDK_DIR + "/sdk/libomp.a",
      incomingOpenmpTar: path.join(runnerTemp, "incoming", path.basename(state.openmp.sdkTar)),
      sdkTar: path.join(runnerTemp, `native-linux-acpp-cuda-hip-sdk-${suffix}.tar`),
    });
    assert.equal(state.acpp.preparedCheckout, environment.MOM_NATIVE_ACPP_SOURCE_DIR + "/prepared/acpp");
    assert.notEqual(state.incomingOpenmpTar, state.openmp.incomingTar);
    assert.equal(state.cudaInputs.cudaRoot, environment.MOM_NATIVE_DPCPP_CUDA_INPUTS_DIR + "/cuda");
    rejectRoot({ MOM_NATIVE_ACPP_CUDA_HIP_SDK_DIR: "/tmp/ambient-acpp" });

    const command = acppCudaHipSdkBuildCommand(state, oneApiTools, {}, "2"),
      env = { MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2", MOM_AOT_SYCL_BACKEND: "cuda-hip", MOM_AOT_ROCM_STATIC_ROOT: state.rocmSdk,
        MOM_AOT_LLD_ROOT: state.llvmSdk, ROCM_DEVICE_LIBS_PATH: state.deviceBitcode, MOM_AOT_COMGR_RECEIPT: state.comgrReceipt,
        MOM_AOT_OPENMP_LIBRARY: state.openmpLibrary },
      plan = staticSyclSdkPlan(command.args[0], command.args[1], command.args[2], command.args[3], 2, command.env, oneApiTools);
    assert.deepEqual(command, { script: "scripts/build-native-sycl-sdk.js",
      args: [ state.acpp.preparedCheckout, state.llvmSdk, state.cudaInputs.cudaRoot, state.sdkRoot, oneApiTools.cc, oneApiTools.cxx ], env });
    assertProps(plan, { backend: "cuda-hip", usesCuda: true });
    assert.match(plan.cache, /CUDA_cudart_static_LIBRARY:FILEPATH=\/tmp\/mom-native-dpcpp-cuda-inputs-ci-123456-2\/cuda\/lib64\/libcudart_static\.a/);
    assert.match(plan.cache, /CUDA_culibos_LIBRARY:FILEPATH=\/tmp\/mom-native-dpcpp-cuda-inputs-ci-123456-2\/cuda\/lib64\/libculibos\.a/);
    assertIncludes(plan.commands[0] ?? [], [ "-DWITH_CUDA_BACKEND=ON", "-DWITH_ROCM_BACKEND=ON", "-DLLVM_DIR=" + state.llvmSdk + "/lib/cmake/llvm" ]);
    assertIncludes(plan.commands[1] ?? [], [ "rt-backend-cuda", "llvm-to-ptx", "rt-backend-hip", "llvm-to-amdgpu" ]);
    assert.deepEqual(plan.commands[1]?.slice(0, 5), [ "cmake", "--build", plan.build, "--parallel", "2" ]);

    const hash = "a".repeat(64), deviceCxx = path.join(state.llvmSdk, "bin/clang++"),
      cudaHeaders = { "cuda.h": "c".repeat(64), "cuda_runtime_api.h": "d".repeat(64) },
      cudartPath = path.join(state.cudaInputs.cudaRoot, "lib64/libcudart_static.a"),
      culibosPath = path.join(state.cudaInputs.cudaRoot, "lib64/libculibos.a"),
      staticFiles = { [cudartPath]: hash, [culibosPath]: "b".repeat(64) },
      runtime = file => ({ path: file, sha256: staticFiles[file] }),
      cudaInputs = { cuda: { root: state.cudaInputs.cudaRoot, headers: { files: cudaHeaders },
        staticRuntime: { cudart: runtime(cudartPath), culibos: runtime(culibosPath) }}},
      sdk = { libraries: [], backend: "cuda-hip", cudaVersion: 12090, source: state.acpp.preparedCheckout,
        build: path.join(state.sdkRoot, "build"), cxx: deviceCxx,
        comgr: { receipt: state.comgrReceipt, roots: { llvm: state.llvmSdk, lld: state.llvmSdk, device: state.deviceRoot }},
        openmp: { archive: state.openmpLibrary }, files: { ...staticFiles }},
      record = { hostCompilers: oneApiTools, inputs: { comgr: { receipt: state.comgrReceipt }}, fingerprints: {
        [path.join(state.cudaInputs.cudaRoot, "include/cuda.h")]: cudaHeaders["cuda.h"],
        [path.join(state.cudaInputs.cudaRoot, "include/cuda_runtime_api.h")]: cudaHeaders["cuda_runtime_api.h"],
        ...staticFiles }};
    assert.equal(assertAcppCudaHipSdk(state, record, sdk, oneApiTools, cudaInputs), sdk);
    assertThrowsMutations({ record, sdk, cudaInputs }, [
      ...replaceFields({ cxx: oneApiTools.cxx, backend: "hip" }, f => f.sdk),
      f => { f.record.hostCompilers.cxx = deviceCxx; },
      f => { f.cudaInputs.cuda.root = "/tmp/foreign-cuda"; },
      f => { f.record.fingerprints[path.join(state.cudaInputs.cudaRoot, "include/cuda.h")] = "e".repeat(64); },
      f => { f.record.fingerprints = { ...f.sdk.files }; f.cudaInputs.cuda.headers.files = {}; },
      f => { f.sdk.files[cudartPath] = badHash; },
    ], f => assertAcppCudaHipSdk(state, f.record, f.sdk, oneApiTools, f.cudaInputs), /exact same-run CI inputs/);
  });
});

test.describe("Native prerequisite provenance and transport", () => {
  test("Hermes and ACPP source admission bind the exact pin, fetch recipe and original bare root", () => {
    assertProps(hermesPins, {
      revision: "26fbb82fad39d9d06901adb1d6d630dacc84c877",
      promiseSha256: "071f4322f9dba4fa06992065bc5f1eb9b11e49c9b1b6336d31f377b3e9801184",
    });
    for (const spec of [
      { target: "hermes", origin: "https://github.com/facebook/hermes.git", revision: hermesPins.revision,
        files: [ "scripts/build-native-hermes.js", "runtime/hermes-host-rejections.patch" ], altTarget: "acpp" },
      { target: "acpp", origin: origins.acpp, revision: syclRevision,
        files: [ "scripts/build-native-sycl-sdk.js", "runtime/adaptivecpp-static.patch", "runtime/adaptivecpp-jit.patch" ], altTarget: "hermes" },
    ]) {
      const source = `/tmp/mom-native-${spec.target}-prerequisites-ci-123456-2`,
        { recipe, roots, receipt, checkGit } = gitFetchFixture(spec.target, source,
          { [spec.target]: { origin: spec.origin, revision: spec.revision }}),
        original = structuredClone(receipt);
      for (const file of spec.files) { assert.ok(Object.hasOwn(recipe.graph, file), file); }
      assert.doesNotThrow(() => checkGit(receipt));
      assert.deepEqual(receipt, original);
      assertThrowsMutations(receipt, [
        ...replaceFields({ target: spec.altTarget, networked: false, compiled: true, fetcherSha256: badHash }),
        ...sdkPinMutations, r => { r.recipe.files[spec.files[0]] = badHash; },
        ...replaceFields({ origin: "https://example.invalid/repo.git", revision: badRevision,
          root: "/tmp/unrelated-root", partialClone: true, extra: true }, r => r.components[spec.target]),
      ], checkGit, /does not bind/);
      assertThrowsEach(badRoots => checkGit(receipt, badRoots),
        [{ [spec.target]: "/tmp/unrelated-root" }, { ...roots, extra: roots[spec.target] }], /does not bind/);
    }
  });

  test("ACPP prepared-source bridge binds the exact run path and shared revision", { skip: linuxOnlySkip }, t => {
    const { paths, state, rejectRoot } = linuxStage(t, acppStatePaths),
      receipt = { target: "acpp", prepared: { acpp: { root: state.preparedCheckout, revision: syclRevision }}};
    assertProps(state, {
      sourceName: "mom-native-acpp-prerequisites-ci-123456-2",
      prepared: path.join(state.source, "prepared"),
      preparedCheckout: path.join(state.source, "prepared/acpp"),
      ...sourceTars(paths.runnerTemp, "acpp"),
    });
    assert.equal(path.dirname(state.source), "/tmp");
    assert.doesNotThrow(() => assertAcppPreparedSource(receipt, state));
    assertThrowsMutations(receipt, [
      r => { r.target = "hermes"; },
      ...replaceFields({ root: "/tmp/ambient-acpp", revision: badRevision }, r => r.prepared.acpp),
    ], r => assertAcppPreparedSource(r, state), /does not bind/);
    rejectRoot({ MOM_NATIVE_ACPP_SOURCE_DIR: "/tmp/ambient-acpp" });
  });

  test("Linux source handoff fetches one compiler cohort and binds both prepared target views", { skip: linuxOnlySkip }, t => {
    const { environment, paths } = linuxCi(t), source = environment.MOM_NATIVE_LINUX_SOURCES_DIR,
      selected = sdkComponents("compiler"), linux = sdkComponents("linux"), linuxNames = Object.keys(linux).sort(),
      { recipe, names, roots, receipt, git, fetcherSha256, checkSdk, rejectSdkChanges } = gitFetchFixture("compiler", source, selected),
      original = structuredClone(receipt), state = linuxSourceStatePaths(paths, environment),
      preparedReceipt = (target, items, dir) => ({
        version: 2, target, status: "PASS", compiled: false, buildOnly: true, publicationQualified: false,
        prepared: Object.fromEntries(Object.keys(items).sort().map(name => [ name, { root: path.join(dir, name), revision: items[name].revision }])),
      }),
      preparedLinux = preparedReceipt("linux", linux, state.linuxPrepared),
      preparedCompiler = preparedReceipt("compiler", selected, state.compilerPrepared);

    assertIncludes(Object.keys(recipe.graph), [ "scripts/prepare-native-sdk-sources.js", "scripts/native-dpcpp-pins.js" ]);
    assertProps({ n: names.length, ln: linuxNames.length, dpcpp: dpcppPins.source },
      { n: 10, ln: 8, dpcpp: selected.dpcpp?.revision });
    assertProps(state, {
      sourceName: "mom-native-linux-source-prerequisites-ci-123456-2",
      prepared: path.join(source, "prepared"), linuxPrepared: path.join(source, "prepared/linux"),
      compilerPrepared: path.join(source, "prepared/compiler"), rootsFile: path.join(source, "roots.json"),
      fetchReceipt: path.join(source, "fetch.json"), preparedReceipt: path.join(source, "prepared/linux/sources.json"),
      compilerPreparedReceipt: path.join(source, "prepared/compiler/sources.json"),
      ...sourceTars(paths.runnerTemp, "linux-sdk"),
    });
    assert.equal(path.dirname(state.source), "/tmp");
    assert.deepEqual(linuxSourceFetchArgs(state, git), [ "compiler", git, state.source, "--allow-network" ]);

    const plan = linuxSourcePreparationPlan(state, roots);
    assert.deepEqual(plan, [
      { target: "linux", roots: Object.fromEntries(linuxNames.map(name => [ name, roots[name] ])), output: state.linuxPrepared },
      { target: "compiler", roots: Object.fromEntries(names.map(name => [ name, roots[name] ])), output: state.compilerPrepared },
    ]);
    assert.doesNotThrow(() => checkSdk(receipt));

    const historicalFetcher = { ...structuredClone(receipt), fetcherSha256: "c".repeat(64) };
    assert.doesNotThrow(() => assertSdkFetchProvenance(historicalFetcher, roots, "compiler", source));
    assert.throws(() => checkSdk(historicalFetcher), /does not bind/);
    assert.throws(() => assertSdkFetchProvenance({ ...receipt, fetcherSha256: "malformed" }, roots, "compiler", source), /does not bind/);

    const differentProducer = { ...structuredClone(receipt), git: { path: "/opt/acquisition/git", sha256: "c".repeat(64) }},
      differentOriginal = structuredClone(differentProducer);
    assert.doesNotThrow(() => assertSdkFetchProvenance(differentProducer, roots, "compiler", source));
    assert.deepEqual(differentProducer, differentOriginal);
    assert.throws(() => checkSdk(differentProducer), /does not bind/);
    assertThrowsEach(badGit => assertSdkFetchProvenance({ ...differentProducer, git: badGit }, roots, "compiler", source, fetcherSha256), [
      { path: "relative/git", sha256: "c".repeat(64) }, { path: "/usr/bin/git", sha256: "malformed" }, { path: "/usr/bin/git", sha256: [ "c".repeat(64) ]},
    ], /does not bind/);
    assert.deepEqual(receipt, original);

    assert.doesNotThrow(() => assertPreparedSdkPaths(preparedLinux, "linux", state.linuxPrepared));
    assert.doesNotThrow(() => assertPreparedSdkPaths(preparedCompiler, "compiler", state.compilerPrepared));
    rejectSdkChanges([
      ...replaceFields({ target: "linux", networked: false }), ...sdkPinMutations,
      ...replaceFields({ revision: badRevision, origin: "https://example.invalid/repo.git" }, r => r.components.dpcpp),
      r => { r.components.vcIntrinsics.revision = badRevision; },
      r => { delete r.components.vcIntrinsics; delete r.components.spirvHeaders; },
    ], { emhash: "/tmp/drifted-emhash" });
    assertThrowsEach(badRoots => linuxSourcePreparationPlan(state, badRoots), [
      Object.fromEntries(Object.entries(roots).filter(([ name ]) => name !== "spirvHeaders")),
      { ...roots, unexpected: source },
      { ...roots, dpcpp: "/tmp/drifted-dpcpp" },
    ], /exact ten/);
    assert.throws(() => linuxSourceStatePaths(paths, { MOM_NATIVE_LINUX_SOURCES_DIR: "/tmp/ambient-linux-sources" }), /exactly match/);
    assertThrowsMutations(preparedLinux, [
      r => { r.target = "compiler"; },
      r => { r.prepared.dpcpp.root = "/tmp/ambient"; },
      r => { r.prepared.hwloc.revision = "0".repeat(40); },
    ], r => assertPreparedSdkPaths(r, "linux", state.linuxPrepared), /does not bind|changed its run-scoped/);
    assertThrowsMutations(preparedCompiler, [
      r => { r.target = "linux"; },
      r => { delete r.prepared.vcIntrinsics; },
      r => { r.prepared.spirvHeaders.root = "/tmp/ambient"; },
    ], r => assertPreparedSdkPaths(r, "compiler", state.compilerPrepared), /does not bind|changed its run-scoped/);
  });

  test("real CMake FindCUDAToolkit accepts only a minimal synthetic CUDA root", { skip: process.platform !== "linux" || !fs.existsSync("/usr/bin/cmake") }, t => {
    const { runnerTemp, state } = linuxStage(t, dpcppCudaInputsStatePaths, process.pid + "-cmake-fixture");
    t.after(() => fs.rmSync(state.root, { recursive: true, force: true }));
    writeFiles(state.cudaRoot, [
      [ "include/cuda.h", "/* configure-only fixture */\n" ],
      [ "include/cuda_runtime.h", "/* configure-only fixture */\n" ],
      [ "include/nvml.h", "/* configure-only fixture */\n" ],
      [ "lib64/libcudart.so", "synthetic link input\n" ],
      [ "bin/nvcc", `#!/bin/sh\nif [ "$1" = "--version" ]; then\n  printf '%s\\n' 'Cuda compilation tools, release 12.9, V12.9.86'\nelif [ "$1" = "-v" ] && [ "$2" = "__cmake_determine_cuda" ]; then\n  printf '#$ TOP=%s\\n' '${state.cudaRoot}'\nelse exit 2; fi\n`, 0o755 ],
    ]);
    const evidence = probeCudaToolkit(state, { env: { PATH: "/usr/bin:/bin", HOME: runnerTemp, LC_ALL: "C" }});
    assert.match(evidence.result.toolkitVersion, /^12\.9\./);
    assert.equal(evidence.result.cudart, path.join(state.cudaRoot, "lib64/libcudart.so"));
    assert.equal(evidence.result.importedCudart, evidence.result.cudart);
    assert.ok(evidence.result.includeDirectories.split(";").includes(path.join(state.cudaRoot, "include")));
    assert.equal(fs.existsSync(state.cudaCmakeBuild), false);
  });

  test("NVCC toolkit metadata accepts only its expected sentinel failure at the selected root", () => {
    const cudaRoot = path.resolve(os.tmpdir(), "mom-native-ci-cuda-toolkit"),
      version = { status: 0, signal: null, stdout: "Cuda compilation tools, release 12.9, V12.9.86\n", stderr: "" },
      probe = { status: 1, signal: null, stdout: "",
        stderr: `#$ TOP=${path.join(cudaRoot, "bin", "..")}\nnvcc fatal   : Don't know what to do with '__cmake_determine_cuda'\n` };
    assert.equal(cudaToolkitProbeRoot(version, probe, cudaRoot), cudaRoot);
    assert.equal(cudaToolkitProbeRoot(version, { ...probe, status: 0 }, cudaRoot), cudaRoot);
    assertThrowsEach(([ v, p ]) => cudaToolkitProbeRoot(v, p, cudaRoot), [
      [{ ...version, status: 1 }, probe ],
      [ version, { ...probe, status: 2 }],
      [ version, { ...probe, signal: "SIGTERM" }],
      [ version, { ...probe, stderr: "#$ TOP=/new/cuda\nreal compiler failure\n" }],
      [ version, { ...probe, stderr: probe.stderr.replace(path.join(cudaRoot, "bin", ".."), path.join(cudaRoot, "ambient")) }],
      [ version, { ...probe, stderr: "" }],
    ], /toolkit probe/);
  });

  test("DPC++ staging preserves relative compiler aliases inside the copied SDK", { skip: process.platform !== "linux" }, t => {
    const base = realTemp(t, "mom-dpcpp-copy-"), source = path.join(base, "source"), output = path.join(base, "output");
    writeFile(path.join(source, "bin/clang-23"), "pinned compiler fixture\n", 0o755);
    fs.symlinkSync("clang-23", path.join(source, "bin/clang"));
    fs.symlinkSync("clang", path.join(source, "bin/clang++"));
    copyDpcppBuildInputs(source, output);
    assert.equal(fs.readlinkSync(path.join(output, "bin/clang++")), "clang");
    assert.equal(fs.readlinkSync(path.join(output, "bin/clang")), "clang-23");
    assert.equal(fs.realpathSync(path.join(output, "bin/clang++")), path.join(output, "bin/clang-23"));
    assert.equal(fileHash(path.join(output, "bin/clang++")), fileHash(path.join(source, "bin/clang-23")));
    assert.throws(() => copyDpcppBuildInputs(source, output), /fresh output/);
    assert.throws(() => copyDpcppBuildInputs(source, path.join(source, "nested")), /disjoint roots/);
    const dangling = path.join(base, "dangling");
    fs.symlinkSync("missing", dangling);
    assert.throws(() => copyDpcppBuildInputs(source, dangling), /fresh output/);
  });

  test("DPC++ input source tar requires an external pin before any extraction", { skip: linuxOnlySkip }, t => {
    const base = realTemp(t, "mom-dpcpp-source-pin-"), file = writeFile(path.join(base, "source.tar"), "source tar fixture\n"),
      digest = fileHash(file), alias = path.join(base, "alias");
    assert.equal(dpcppSourceArchivePin(file, digest), digest);
    assertThrowsEach(pin => dpcppSourceArchivePin(file, pin), [ "", "0".repeat(64), "malformed" ], /externally pinned/);
    fs.symlinkSync("source.tar", alias);
    assert.throws(() => dpcppSourceArchivePin(alias, digest), /externally pinned/);
    fs.linkSync(file, path.join(base, "hardlink"));
    assert.throws(() => dpcppSourceArchivePin(file, digest), /externally pinned/);
    assert.equal(fs.readFileSync(file, "utf8"), "source tar fixture\n");
  });

  test("synthetic DPC++23/CUDA 12.9 handoff manifest is run-scoped and hash-bound", { skip: process.platform !== "linux" }, t => {
    const { runnerTemp, suffix, environment, state, rejectRoot } = linuxStage(t, dpcppCudaInputsStatePaths, process.pid + "-fixture");
    t.after(() => fs.rmSync(state.root, { recursive: true, force: true }));
    t.after(() => fs.rmSync(state.linux.source, { recursive: true, force: true }));
    assert.equal(state.linux.sourceName, "mom-native-linux-source-prerequisites-" + suffix);
    assert.equal(state.root, environment.MOM_NATIVE_DPCPP_CUDA_INPUTS_DIR);
    assert.equal(path.basename(state.incomingSourceTar), `native-linux-sdk-state-${suffix}-sources.tar`);
    assert.equal(path.basename(state.sdkTar), `native-linux-dpcpp-cuda-inputs-${suffix}.tar`);
    rejectRoot({ MOM_NATIVE_DPCPP_CUDA_INPUTS_DIR: "/tmp/stale-inputs" });

    mkdir(state.root);
    for (const file of [ state.linux.fetchReceipt, state.linux.preparedReceipt, state.linux.compilerPreparedReceipt ]) {
      writeFile(file, "fixture receipt\n");
    }
    const version = `clang version 23.0.0git (https://github.com/intel/llvm ${dpcppPins.source})\n`;
    writeFiles(state.dpcppRoot, [
      [ ".mom-toolchain-sha256", dpcppPins.sdk + "\n" ],
      [ "bin/clang", "pinned clang\n", 0o755 ], [ "bin/clang++", "pinned clang++\n", 0o755 ],
      [ "lib/libsycl.so.9", "sycl\n" ],
    ]);
    seedMinimalCudaTree(state.cudaRoot, "fatbinary\n", [
      [ "include/cuda.h", "#define CUDA_VERSION 12090\n" ], [ "include/nvml.h", "/* NVML interface */\n" ],
      [ "include/cuda_runtime.h", "/* CUDA runtime headers */\n" ], [ "include/cuda/std/cstdint", "/* CCCL */\n" ],
      [ "nvvm/libdevice/libdevice.10.bc", "device bitcode\n" ], [ "lib64/libcudart.so", "minimal CMake link input\n" ],
    ]);
    const { packages: packageVersions, licenses: cudaCopyrights } = cudaLicenses(state.root, n => `${n} package copyright\n`),
      nvccVersion = "Cuda compilation tools, release 12.9, V12.9.86\n";
    writeFile(state.cudaVersionEvidence, nvccVersion);
    writeFile(state.cudaProbeEvidence, `#$ TOP=${state.cudaRoot}\n#$ INCLUDES= -I${path.join(state.cudaRoot, "include")}\n`);

    const cmakeLists = cudaToolkitProbeCMakeLists(), cmake = "/usr/bin/cmake",
      command = [ cmake, "-S", state.cudaCmakeSource, "-B", state.cudaCmakeBuild, "-DCUDAToolkit_ROOT=" + state.cudaRoot ];
    writeFile(state.cudaCmakeLists, cmakeLists);
    const cmakeEvidence = {
      version: 1, command, status: 0, tool: { path: cmake, sha256: "a".repeat(64) },
      script: { path: state.cudaCmakeLists, sha256: sha256(cmakeLists) },
      result: { toolkitVersion: "12.9.86", cudart: path.join(state.cudaRoot, "lib64/libcudart.so"),
        importedCudart: path.join(state.cudaRoot, "lib64/libcudart.so"), includeDirectories: path.join(state.cudaRoot, "include") },
      stdout: "-- DPCPP_CUDA_TOOLKIT_PROBE=PASS\n", stderr: "",
    };
    writeJson(state.cudaCmakeEvidence, cmakeEvidence, true);
    assertMatches(cmakeLists, [ /find_package\(CUDAToolkit 10\.1 REQUIRED\)/, /TARGET CUDA::cudart/ ]);
    assert.doesNotMatch(cmakeLists, /add_executable|add_library|try_compile/i);

    const manifest = (s, origin) => dpcppCudaInputsManifest(s, origin, packageVersions,
        { version: nvccVersion, top: state.cudaRoot, dpcppVersion: version }, cudaCopyrights, []),
      record = manifest(state, "a".repeat(64)), stale = /provenance is malformed or stale/,
      audit = (candidate = record, pin) => auditDpcppCudaInputs(state, candidate, pin);
    assertProps(record.producer, {
      helperSha256: scriptIdentity(require.resolve("../scripts/native-dpcpp-cuda-inputs")),
      consumerSha256: scriptIdentity(require.resolve("../scripts/build-native-dpcpp-sdk")),
    });
    assert.equal(audit(), record);
    assert.deepEqual(Object.keys(record.dpcpp).sort(), [ "archiveSha256", "clang", "clangVersion", "clangxx", "marker", "root", "sycl" ]);
    assert.deepEqual(Object.keys(record.source).sort(), [ "compilerPreparationSha256", "fetchReceiptSha256", "linuxPreparationSha256", "name", "tar", "tarSha256" ]);
    assert.equal(record.source.tarSha256, "a".repeat(64));
    assert.equal(Object.hasOwn(record.source, "origin"), false);

    const localWorkspace = mkdir(path.join(runnerTemp, "marked-workspace"));
    writeJson(path.join(localWorkspace, ".mom-native-sdk-workspace.json"), { version: 1, checkout: root });
    const localLinux = {
        ...state.linux,
        fetchReceipt: writeFile(path.join(localWorkspace, "compiler-fetch/fetch.json"), "pinned fetch receipt fixture\n"),
        preparedReceipt: writeFile(path.join(localWorkspace, "linux-sources/sources.json"), "prepared Linux receipt fixture\n"),
        compilerPreparedReceipt: writeFile(path.join(localWorkspace, "compiler-sources/sources.json"), "prepared compiler receipt fixture\n"),
      },
      localState = { ...state, workspaceRoot: localWorkspace, linux: localLinux },
      localRecord = manifest(localState, preparedDpcppCudaSourceOrigin(localLinux, localWorkspace)),
      auditLocal = (candidate = localRecord) => auditDpcppCudaInputs(localState, candidate);
    assert.equal(localRecord.producer.helperSha256, scriptIdentity(require.resolve("../scripts/native-dpcpp-cuda-inputs")));
    assert.equal(localRecord.source.origin, "workspace-prepared-receipts");
    assert.deepEqual(Object.keys(localRecord.source).sort(), [ "compilerPreparation", "fetchReceipt", "linuxPreparation", "origin", "workspaceRoot" ]);
    assert.equal(Object.hasOwn(localRecord.source, "tarSha256"), false);
    assert.equal(auditLocal(), localRecord);
    const outside = path.join(runnerTemp, "outside-fetch.json");
    assertTamperedFiles([ localLinux.preparedReceipt ], auditLocal, stale, f => writeFile(f, "stale receipt\n"));
    assertThrowsMutations(localRecord, [
      r => { r.source.fetchReceipt.path = outside; },
      ...replaceFields({ tarSha256: "a".repeat(64), origin: "unknown-origin" }, r => r.source),
    ], auditLocal, stale);
    withSymlinkSwap(localLinux.fetchReceipt, outside, false, () => assert.throws(auditLocal, stale));
    const linux = { ...localLinux, fetchReceipt: path.join(os.tmpdir(), "outside-fetch-receipt.json") };
    assert.throws(() => auditDpcppCudaInputs({ ...localState, linux }, localRecord), stale);
    assert.throws(() => preparedDpcppCudaSourceOrigin(localLinux, mkdir(path.join(runnerTemp, "unmarked-workspace"))), /canonical marked workspace root/);

    const bundleSha256 = "a".repeat(64), manifestSha256 = "b".repeat(64),
      bundle = { MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256: bundleSha256 },
      receipt = { MOM_NATIVE_LINUX_DPCPP_CUDA_MANIFEST_SHA256: manifestSha256 };
    assertThrowsEach(dpcppCudaInputPins, [{}, bundle, receipt, { ...receipt, MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256: "bad" }],
      /both have external SHA-256 pins/);
    assert.deepEqual(dpcppCudaInputPins({ ...bundle, ...receipt }), { bundleSha256, manifestSha256 });

    const writeManifest = value => writeJson(state.manifest, value, true),
      sealedSha256 = fileHash(writeManifest(record)), wrongPin = /manifest differs from its external same-run pin/;
    assert.equal(audit(record, sealedSha256), record);
    assert.throws(() => audit(record, badHash), wrongPin);
    const unsealed = structuredClone(record);
    unsealed.producer.helperSha256 = "c".repeat(64);
    const historical = structuredClone(unsealed);
    assert.throws(() => audit(unsealed, sealedSha256), /record does not match its externally pinned manifest/);
    historical.producer.installer.sha256 = "d".repeat(64);
    const historicalSha256 = fileHash(writeManifest(historical));
    assert.equal(audit(historical, historicalSha256), historical);
    assert.throws(() => audit(historical), stale);
    fs.appendFileSync(state.manifest, " ");
    assert.throws(() => audit(historical, historicalSha256), wrongPin);
    writeManifest(record);
    assertProps(record, { compiled: false, executed: false, publicationQualified: false });
    assert.match(record.scope, /static CUDA archives are carried for the source-built ACPP runtime, which is built separately/);
    assert.deepEqual(Object.keys(record.cuda.packages).sort(), [ "cuda-cudart-12-9", "cuda-cudart-dev-12-9", "cuda-nvml-dev-12-9" ]);
    assert.deepEqual(record.cuda.licenses, cudaCopyrights);
    assert.equal(Object.hasOwn(record.cuda, "nvmlRuntime"), false);
    assert.deepEqual(Object.keys(record.cuda.staticRuntime).sort(), [ "cudart", "culibos" ]);
    assert.equal(record.cuda.staticRuntime.cudart.path, path.join(state.cudaRoot, "lib64/libcudart_static.a"));
    assert.equal(record.cuda.staticRuntime.culibos.path, path.join(state.cudaRoot, "lib64/libculibos.a"));
    assert.deepEqual(record.cuda.fatbinary, binding(path.join(state.cudaRoot, "bin/fatbinary")));
    assert.ok(fs.statSync(record.cuda.fatbinary.path).mode & 0o111);
    assert.match(record.scope, /ptxas\/fatbinary inputs/);

    const missingFatbinary = structuredClone(record);
    delete missingFatbinary.cuda.fatbinary;
    assert.throws(() => audit(missingFatbinary), stale);
    for (const obsolete of [ missingFatbinary, { ...record, scope: record.scope.replace(" and ptxas/fatbinary inputs", "") }]) {
      const pin = fileHash(writeManifest(obsolete));
      assert.throws(() => audit(obsolete, pin), stale);
    }
    writeManifest(record);
    const changed = /Selected DPC\+\+\/CUDA input changed/;
    assertTamperedFiles([
      [ path.join(state.cudaRoot, "bin/nvcc.profile"), changed, f => writeFile(f, "TOP = /ambient/cuda\n") ],
      [ path.join(state.dpcppRoot, ".mom-toolchain-sha256"), /pinned DPC\+\+|Selected DPC\+\+\/CUDA/, f => writeFile(f, badHash + "\n") ],
      [ path.join(state.dpcppRoot, "lib/libsycl.so.9"), changed ],
      [ path.join(state.cudaRoot, "include/cuda.h"), /headers are incomplete or changed/ ],
      [ path.join(state.cudaRoot, "lib64/libculibos.a"), changed ],
      [ path.join(state.cudaRoot, "bin/fatbinary"), /Selected DPC\+\+\/CUDA input changed: bin\/fatbinary/ ],
    ], audit);
    assert.throws(() => audit({ ...record, extra: true }), /malformed or stale/);

    // A transported manifest can name its original absolute build directory, but must still
    // bind the same CMake script, source directory, build basename and toolkit root.
    const basename = path.basename(state.cudaCmakeBuild), producerBuild = path.join("/runner", basename),
      smoke = /successful same-root CMake toolkit smoke/;
    function checkCmake(mutate, repin, valid = false) {
      const evidence = structuredClone(cmakeEvidence), altered = structuredClone(record);
      mutate(evidence);
      altered.cuda.cmakeEvidence.sha256 = fileHash(writeJson(state.cudaCmakeEvidence, evidence, true));
      const pin = repin ? fileHash(writeManifest(altered)) : undefined;
      try {
        if (valid) { assert.equal(audit(altered, pin), altered); } else { assert.throws(() => audit(altered, pin), smoke); }
      } finally {
        writeJson(state.cudaCmakeEvidence, cmakeEvidence, true);
        if (repin) { writeManifest(record); }
      }
      return evidence;
    }
    for (const change of replaceFields({ path: "cmake", sha256: "not-a-sha256" }, e => e.tool)) { checkCmake(change); }
    const relocate = build => e => { e.command[4] = build; }, relocated = checkCmake(relocate(producerBuild), true, true);
    assert.deepEqual(relocated.command, [ cmake, "-S", state.cudaCmakeSource, "-B", producerBuild, "-DCUDAToolkit_ROOT=" + state.cudaRoot ]);
    checkCmake(relocate(producerBuild));
    assertRows([
      ...[ producerBuild + "-other", basename, "/runner/../" + basename,
        path.join("/runner", "x".repeat(4100), basename), producerBuild + "\0suffix" ].map(relocate),
      e => { e.command[2] = path.join(state.cudaCmakeSource, "other"); },
      e => { e.command[5] = "-DCUDAToolkit_ROOT=/other/cuda"; },
    ], fn => checkCmake(fn, true));
    assertThrowsMutations(record, [
      r => { r.cuda.root = "/tmp/stale-cuda"; }, r => { r.cuda.cmakeEvidence.path = "/tmp/stale-cmake.json"; },
    ], audit, /malformed or stale/);

    const auditLicenses = licenses => audit({ ...record, cuda: { ...record.cuda, licenses }}),
      copyright = /package copyright path, identity or body is missing or changed/;
    assert.throws(() => auditLicenses(cudaCopyrights.slice(0, 1)), /copyrights are incomplete/);
    for (const [ i, row ] of cudaCopyrights.entries()) {
      assertTamperedFiles([ row.path ], audit, copyright);
      const licenses = cudaCopyrights.with(i, { ...row, version: "12.9.0-1" });
      assert.throws(() => auditLicenses(licenses), copyright, row.package);
    }
    assertRows([
      [ state.root, "root-backup", true ], [ path.join(state.cudaRoot, "include"), "include-backup", true ],
      [ path.join(state.cudaRoot, "bin/fatbinary"), "fatbinary-backup", false ],
      [ path.join(state.root, "licenses/cuda-cudart-12-9/copyright"), "copyright-backup", false ],
    ], ([ target, backupName, isDir ]) =>
      withSymlinkSwap(target, path.join(runnerTemp, backupName), isDir, () => assert.throws(audit, /symlink|unsafe|canonical|path/i)));

    packTarFixture(state.incomingSourceTar, mkdir(path.join(runnerTemp, "wrong")), "unexpected-source", {});
    assert.throws(() => extractState(state.incomingSourceTar, runnerTemp, [ state.linux.sourceName ]), /unexpected state roots/);

    const copyRoot = path.join(runnerTemp, "cuda-source");
    seedMinimalCudaTree(copyRoot, "fatbinary payload\n");
    fs.symlinkSync(writeFile(path.join(runnerTemp, "outside-header.h"), "outside\n"), path.join(copyRoot, "include/escape.h"));
    assert.throws(() => copyCudaBuildInputs(copyRoot, path.join(runnerTemp, "cuda-out")), /symlink escapes/);

    const missingRoot = path.join(runnerTemp, "cuda-missing-fatbinary-source");
    fs.cpSync(copyRoot, missingRoot, { recursive: true, verbatimSymlinks: true });
    fs.unlinkSync(path.join(missingRoot, "bin/fatbinary"));
    assert.throws(() => copyCudaBuildInputs(missingRoot, path.join(runnerTemp, "cuda-missing-fatbinary-out")),
      e => e.code === "ENOENT" && e.path?.endsWith(path.join("bin", "fatbinary")));

    const validRoot = path.join(runnerTemp, "cuda-valid-source"), validOut = path.join(runnerTemp, "cuda-valid-out");
    seedMinimalCudaTree(validRoot, "fatbinary payload\n");
    copyCudaBuildInputs(validRoot, validOut);
    assert.equal(fs.readFileSync(path.join(validOut, "bin/nvcc.profile"), "utf8"), "TOP = $(_HERE_)/..\n");
    assert.equal(fs.readFileSync(path.join(validOut, "bin/fatbinary"), "utf8"), "fatbinary payload\n");
    assert.ok(fs.statSync(path.join(validOut, "bin/fatbinary")).mode & 0o111);
    assert.equal(fs.readFileSync(path.join(validOut, "lib64/libcudart_static.a"), "utf8"), "!<arch>\n");
    assert.equal(fs.readFileSync(path.join(validOut, "lib64/libculibos.a"), "utf8"), "!<arch>\n");
  });

  test.describe("Pinned ROCm parser handoff", skipLinuxFixedRootTests, () => {
    const parserHelperPath = path.join(root, "scripts/native-ci-linux-sources.js"),
      parserProducerPath = path.join(root, "scripts/build-native-rocm-host-runtime.js");

    function fixture(t) {
      const directory = realTemp(t, "mom-native-ci-rocm-parser-"), suffix = "ci-123456-2",
        state = {
          ...rocmSourceStatePaths({ suffix, runnerTemp: directory }, nativeCiEnvironment({ MOM_NATIVE_CI_SUFFIX: suffix })),
          pythonArchive: path.join(directory, "CppHeaderParser-2.7.4.tar.gz"),
          pythonSourceReceipt: path.join(directory, "receipt.json"),
        },
        receipt = {
          version: 1, target: "rocm-parser-source", url: rocmParserSource.url,
          archive: { path: state.pythonArchive, bytes: rocmParserSource.bytes, sha256: rocmParserSource.sha256 },
          helperSha256: fileHash(parserHelperPath), producerSha256: scriptIdentity(parserProducerPath),
        };
      const admit = (value = receipt, producer = receipt.producerSha256) =>
        assertRocmParserReceipt(value, state.pythonArchive, producer);
      return { directory, state, receipt, admit };
    }

    const parserTest = fixtureTests({}, fixture);
    const differentDigest = hash => (hash[0] === "0" ? "1" : "0") + hash.slice(1);
    parserTest("accepts a historical lower-case helper digest without mutating the receipt", ({ receipt, admit }) => {
      const original = structuredClone(receipt), historical = differentDigest(receipt.helperSha256);
      receipt.helperSha256 = historical;
      assert.doesNotThrow(admit);
      assert.deepEqual(receipt, { ...original, helperSha256: historical });
    });

    parserTest("rejects missing or malformed acquisition-helper digests", ({ receipt, admit }) => {
      assertThrowsMutations(receipt, [
        ...[ undefined, null, "", "not-a-hash", "a".repeat(63), "A".repeat(64), "a".repeat(65) ].map(v => r => { r.helperSha256 = v; }),
        r => { delete r.helperSha256; },
      ], admit, /does not bind/);
    });

    parserTest("rejects metadata that no longer exactly binds the pinned parser archive", ({ receipt, admit }) => {
      assertThrowsMutations(receipt, [
        ...replaceFields({ extra: true, version: 2, target: "other-source", url: "https://example.invalid/parser.tar.gz" }),
        ...replaceFields({ extra: true, path: receipt.archive.path + ".other", bytes: receipt.archive.bytes + 1,
          sha256: badHash }, r => r.archive),
      ], admit, /does not bind/);
    });

    parserTest("rejects a receipt bound to a stale parser consumer", ({ receipt, admit }) => {
      const stale = differentDigest(receipt.producerSha256);
      assert.throws(() => admit(receipt, stale), /does not bind/);
    });

    for (const [ title, bytes, options ] of [
      [ "rejects a parser archive with the wrong size", rocmParserSource.bytes - 1 ],
      [ "rejects same-size parser archive bytes that do not match the pinned digest", rocmParserSource.bytes ],
      [ "rejects a parser archive supplied through a symlink", 0, { skip: linuxOnlySkip }],
    ]) {
      fixtureTest(title, fixture, options || {}, ({ directory, state, receipt }) => {
        if (bytes === 0) {
          fs.symlinkSync(writeFile(path.join(directory, "archive-target.tar.gz"), Buffer.alloc(rocmParserSource.bytes)), state.pythonArchive);
        } else {
          writeFile(state.pythonArchive, Buffer.alloc(bytes, 0x5a));
        }
        writeJson(state.pythonSourceReceipt, receipt);
        assert.throws(() => verifyRocmParserSource(state), /archive changed after acquisition/);
      });
    }
  });

  test.describe("ROCm preinstalled host prerequisites", () => {
    const pinnedApt = { "python3-ply": "3.11-6", xxd: "2:9.1.0016-1ubuntu7.22", "libegl-dev": "1.7.0-1build1", "libopengl-dev": "1.7.0-1build1" };
    const fullInventory = { "libdrm-dev": "2.4.120-1", meson: "1.3.2-1ubuntu1", ...pinnedApt };
    const formatDpkg = pkgs => Object.entries(pkgs).map(([ name, version ]) => `${name}\t${version}\tii `).join("\n") + "\n";
    function provision(inventory, expectedCommands, expectedMode) {
      const calls = [], madison = Object.entries(pinnedApt).map(([ name, version ]) => `${name} | ${version}\n`).join(""),
        answers = { "/usr/bin/dpkg-query": inventory, "/usr/bin/apt-cache": madison },
        result = provisionRocmHostPackages({ env: {}}, (command, args) => {
          calls.push({ command, args });
          const stdout = answers[command] || "";
          return { pid: 1, output: [ null, stdout, "" ], stdout, stderr: "", status: 0, signal: null };
        });
      if (expectedCommands) { assert.deepEqual(calls.map(r => r.command), expectedCommands, inventory); }
      if (expectedMode) { assert.equal(result?.mode, expectedMode); } else { assert.equal(result, undefined); }
      return calls;
    }
    const aptInstall = [ "/usr/bin/dpkg-query", "sudo", "/usr/bin/apt-cache", "sudo" ];

    test.describe("ROCm pkg-config host metadata", () => {
      test("selects the sysroot libelf/libnuma archives and the source-built libdrm SDK, never host /usr/lib", { skip: process.platform !== "linux" }, () => {
        const admitted = [],
          invoke = vm.runInNewContext("(" + rocmHostBuildConfig.toString() + ")", {
            path, requireLinuxSysroot: () => ({ root: "/sysroot/root" }),
            nativeLibdrmInputs: r => {
              admitted.push(r);
              return { root: r, drm: r + "/sdk/lib/libdrm.a", drmAmdgpu: r + "/sdk/lib/libdrm_amdgpu.a", pkgConfigDir: r + "/sdk/lib/pkgconfig" };
            },
          }),
          state = { source: "/tmp/mom-rocm-source", sdkRoot: "/tmp/mom-rocm-comgr", libdrmSdk: "/tmp/mom-rocm-host/libdrm" },
          tools = { ar: "/usr/bin/ar", cmake: "/usr/bin/cmake", dpkgQuery: "/usr/bin/dpkg-query", git: "/usr/bin/git",
            llvmObjcopy: "/tmp/mom-llvm/bin/llvm-objcopy", ninja: "/usr/bin/ninja", perl: "/usr/bin/perl",
            pkgConfig: "/usr/bin/pkg-config", python3: "/usr/bin/python3.12", ranlib: "/usr/bin/ranlib", tar: "/usr/bin/tar",
            xxd: "/usr/bin/xxd", cc: "/opt/intel/icx", cxx: "/opt/intel/icpx" },
          config = invoke(state, tools, {});
        assert.deepEqual(admitted, [ state.libdrmSdk ]);
        assertProps(config, { libdrm: state.libdrmSdk, pkgConfigDir: "/tmp/mom-rocm-host/libdrm/sdk/lib/pkgconfig" });
        assertProps(config.dependencies, {
          drm: "/tmp/mom-rocm-host/libdrm/sdk/lib/libdrm.a", drmAmdgpu: "/tmp/mom-rocm-host/libdrm/sdk/lib/libdrm_amdgpu.a",
          elf: "/sysroot/root/usr/lib/x86_64-linux-gnu/libelf.a", numa: "/sysroot/root/usr/lib/x86_64-linux-gnu/libnuma.a",
        });
        assert.doesNotMatch(JSON.stringify(config.dependencies), /"\/usr\/lib/);
      });
    });

    test("skips APT only for all-installed packages and exact PLY/xxd/OpenGL development pins", () => {
      const validRows = formatDpkg(fullInventory), withoutMeson = { ...fullInventory };
      provision(validRows, [ "/usr/bin/dpkg-query" ], "already-installed");
      assertRows(Object.entries({ "python3-ply": "3.11-5", xxd: "2:9.1.0016-1ubuntu6",
        "libegl-dev": "1.7.0-1build0", "libopengl-dev": "1.7.0-1build0" }),
      ([ name, version ]) => provision(formatDpkg({ ...fullInventory, [name]: version }), aptInstall));
      delete withoutMeson.meson;
      assertRows([
        validRows.replace("libdrm-dev\t2.4.120-1\tii ", "libdrm-dev\t2.4.120-1\tdeinstall "),
        validRows + "libdrm-dev\t2.4.120-1\tii \n",
        validRows + "rogue-package\t1.0\tii \n",
        validRows.replace("libdrm-dev\t2.4.120-1\tii ", "libdrm-dev\t\tii "),
        formatDpkg(withoutMeson),
      ], (badOutput) => assert.ok(provision(badOutput).some(r => r.command === "sudo"), badOutput));
    });

    test("an older package inventory cannot skip required EGL/OpenGL development packages", () => {
      const oldPackages = { "libdrm-dev": "2.4.120-1", meson: "1.3.2-1ubuntu1", "python3-ply": "3.11-6", xxd: "2:9.1.0016-1ubuntu7.22" },
        calls = provision(formatDpkg(oldPackages), aptInstall);
      assert.deepEqual(calls[2]?.args, [ "madison", ...Object.keys(pinnedApt) ]);
      for (const [ name, version ] of Object.entries(pinnedApt)) { assert.ok(calls[3]?.args.includes(`${name}=${version}`), name); }
    });

    test("reuses only a canonical exact CppHeaderParser file tree", { skip: linuxOnlySkip }, t => {
      const base = tempDir(t, "mom-rocm-parser-preinstalled-"), source = path.join(base, "source"),
        destination = path.join(base, "install/CppHeaderParser"),
        written = writeFiles(source, { "__init__.py": "__version__ = '2.7.4'\n", "CppHeaderParser.py": "PINNED\n" }),
        expected = Object.fromEntries(Object.entries(written).map(([ name, file ]) => [ name, fileHash(file) ])),
        admit = () => admitRocmParserInstallation(destination, expected),
        drift = /differ from the pinned source distribution/;
      assert.equal(admit(), undefined);
      fs.cpSync(source, destination, { recursive: true });
      assert.deepEqual(admit(), expected);
      for (const [ name, change, pattern ] of [
        [ "extra.py", file => writeFile(file, "extra\n"), drift ],
        [ "CppHeaderParser.py", file => writeFile(file, "changed\n"), drift ],
        [ "__init__.py", fs.unlinkSync, drift ],
        [ "linked.py", file => fs.symlinkSync(written["CppHeaderParser.py"], file), /regular files/ ],
      ]) {
        const file = path.join(destination, name);
        change(file);
        assert.throws(admit, pattern, name);
        if (written[name]) { fs.copyFileSync(written[name], file); } else { fs.unlinkSync(file); }
      }
      const alias = path.join(base, "alias");
      fs.symlinkSync(destination, alias, "dir");
      assert.throws(() => admitRocmParserInstallation(alias, expected), /noncanonical or redirected/);
    });
  });

  test("ROCm source handoff binds pinned roots and parser sdist without rewriting the Git receipt", { skip: linuxOnlySkip }, t => {
    const { runnerTemp, environment, paths } = linuxCi(t), source = environment.MOM_NATIVE_ROCM_SOURCE_DIR,
      { recipe, names, receipt, git, checkSdk, rejectSdkChanges } = gitFetchFixture("rocm", source, gitSourceComponents("rocm")),
      original = structuredClone(receipt), state = rocmSourceStatePaths(paths, environment);
    assert.deepEqual(names, [ "clr", "hip", "rocmLlvm", "rocr" ]);
    assertProps(state, {
      sourceName: "mom-native-rocm-prerequisites-ci-123456-2", source,
      rootsFile: path.join(source, "roots.json"), fetchReceipt: path.join(source, "fetch.json"),
      pythonArchive: path.join(source, "python-source/CppHeaderParser-2.7.4.tar.gz"),
      pythonSourceReceipt: path.join(source, "python-source/receipt.json"),
      ...sourceTars(runnerTemp, "rocm"),
    });
    assert.deepEqual(rocmSourceFetchArgs(state, git), [ "rocm", git, source, "--allow-network" ]);
    assertIncludes(Object.keys(recipe.graph), [
      "scripts/build-native-comgr-sdk.js", "scripts/build-native-rocm-host-runtime.js", "scripts/build-native-rocm-resources.js",
    ]);
    assert.doesNotThrow(() => checkSdk(receipt));
    assert.deepEqual(receipt, original);
    rejectSdkChanges([
      r => { r.target = "compiler"; },
      ...sdkPinMutations,
      r => { r.components.rocmLlvm.revision = "0".repeat(40); },
      r => { r.components.clr.origin = "https://example.invalid/clr.git"; },
      r => { r.components.hip.root = "/tmp/ambient/hip"; },
      r => { delete r.components.rocr; },
    ], { rocmLlvm: "/tmp/ambient/rocm" });
    assert.throws(() => rocmSourceStatePaths(paths, { MOM_NATIVE_ROCM_SOURCE_DIR: "/tmp/ambient-rocm" }), /exactly match/);
  });

  test("ROCm/COMGR build handoff consumes the exact same-run source and LLVM SDK roots", { skip: linuxOnlySkip }, t => {
    const { runnerTemp, environment, paths, state, rejectRoot } = linuxStage(t, rocmComgrStatePaths), tools = { ...rocmTools };
    assertProps(state, {
      incomingSourceTar: path.join(runnerTemp, "incoming/native-rocm-state-ci-123456-2-sources.tar"),
      llvmSourceArchiveRoots: [ paths.sourceName, paths.ioSourceName ],
      incomingLlvmSdkTar: path.join(runnerTemp, "incoming/native-linux-llvm21-installed-sdk-ci-123456-2.tar"),
      incomingLlvmSourceTar: path.join(runnerTemp, "incoming/native-llvm21-state-ci-123456-2-sources.tar"),
      llvmSdk: "/tmp/mom-native-llvm21-sdk-ci-123456-2/linux-llvm21-sdk/sdk",
      sdkTar: path.join(runnerTemp, "native-linux-rocm-comgr-sdk-ci-123456-2.tar"),
    });
    assert.equal(rocmClrHipamdTreeish("5b591b2ff64aac4c1c08be879b0d5f89fd713d50"), "5b591b2ff64aac4c1c08be879b0d5f89fd713d50:hipamd");
    assert.throws(() => rocmClrHipamdTreeish("clr-hipamd"), /Invalid pinned CLR revision/);
    const headerPatch = fs.readFileSync(path.join(root, "scripts/patches/rocm-hip-headers-only.patch"), "utf8");
    assert.equal(sha256(headerPatch), "caed551ccaa0d8c3469676d4e3a74c6cd353ed75425297398119d36eca3854e0");
    assert.match(headerPatch, /^\+if\(NOT WIN32 AND NOT HIP_RUNTIME STREQUAL "none"\)$/m);
    assert.doesNotMatch(headerPatch, /^\+if\(NOT WIN32\)$/m);

    const config = rocmResourcesConfig(state, tools);
    assert.deepEqual(config, {
      version: 1, target: "linux", source: environment.MOM_NATIVE_ROCM_SOURCE_DIR + "/roots/rocmLlvm",
      clr: environment.MOM_NATIVE_ROCM_SOURCE_DIR + "/roots/clr", llvm: state.llvmSdk, cmake: tools.cmake,
      hipHeaders: state.hipIncludeRoot, hostCompilers: { cc: tools.cc, cxx: tools.cxx },
    });
    assert.deepEqual(rocmResourcesConfig(state, tools, "win32"), { ...config, target: "win32" });
    assert.throws(() => rocmResourcesConfig(state, tools, "windows"), /Unsupported ROCm resources target/);
    assert.deepEqual(rocmComgrBuildCommands(state, tools), [
      { script: "scripts/build-native-rocm-resources.js", args: [ state.resourcesConfig, state.resourcesRoot ], config },
      { script: "scripts/build-native-comgr-sdk.js", args: [
        environment.MOM_NATIVE_ROCM_SOURCE_DIR + "/roots/rocmLlvm", state.llvmSdk, state.llvmSdk,
        state.resourcesRoot + "/install", state.sdkRoot, tools.cc, tools.cxx,
      ]},
    ]);
    rejectRoot({ MOM_NATIVE_ROCM_COMGR_SDK_DIR: "/tmp/ambient-rocm-sdk" });
  });

  test("ROCm host SDK output and COMGR input paths are exact per run attempt", { skip: linuxOnlySkip }, t => {
    const { runnerTemp, environment, paths, state, rejectRoot } = linuxStage(t, rocmHostStatePaths);
    assertProps(state, {
      hostSdkName: "mom-native-rocm-host-sdk-ci-123456-2", hostSdkRoot: environment.MOM_NATIVE_ROCM_HOST_SDK_DIR,
      runtimeOutput: path.join(state.hostSdkRoot, "runtime"), configFile: path.join(state.hostSdkRoot, "rocm-host.json"),
      incomingComgrTar: path.join(runnerTemp, "incoming/native-linux-rocm-comgr-sdk-ci-123456-2.tar"),
      hostSdkTar: path.join(runnerTemp, "native-linux-rocm-host-sdk-ci-123456-2.tar"), llvmSdk: path.join(paths.output, "sdk"),
    });
    rejectRoot({ MOM_NATIVE_ROCM_HOST_SDK_DIR: "/tmp/ambient" });
  });

  test("ROCm HIP headers include pinned common, CLR AMD, and generated version files", { skip: linuxOnlySkip }, t => {
    const base = tempDir(t, "mom-native-ci-hip-headers-"), commonRoot = path.join(base, "hip-common"),
      clrRoot = path.join(base, "clr-hipamd"), output = path.join(base, "package"), rows = [];
    for (let i = 0; i < 12; i++) {
      writeFile(path.join(commonRoot, `include/hip/common_${i}.h`), "header\n");
      rows.push(`\${HIP_COMMON_INCLUDE_DIR}/hip/common_${i}.h`);
    }
    for (let i = 0; i < 4; i++) {
      writeFile(path.join(clrRoot, `include/hip/amd_detail/clr_${i}.h`), "header\n");
      rows.push(`\${PROJECT_SOURCE_DIR}/include/hip/amd_detail/clr_${i}.h`);
    }
    const cmake = `set(HIPRTC_HEADERS\n${rows.join("\n")}\n)\n`,
      generated = writeFile(path.join(base, "build/include/hip/hip_version.h"), "#define HIP_VERSION_MAJOR 7\n"),
      result = assembleRocmHipHeaders(commonRoot, clrRoot, generated, output, cmake);
    assert.deepEqual(result.required, hiprtcHeaders(cmake, output));
    assert.equal(Object.keys(result.files).length, 17);
    assert.equal(fs.readFileSync(path.join(output, "hip/amd_detail/clr_3.h"), "utf8"), "header\n");
    assert.equal(fs.readFileSync(path.join(output, "hip/hip_version.h"), "utf8"), "#define HIP_VERSION_MAJOR 7\n");

    writeFile(path.join(base, "partial-clr/include/hip/amd_detail/clr_0.h"), "header\n");
    assert.throws(() => assembleRocmHipHeaders(commonRoot, path.join(base, "partial-clr"), generated, path.join(base, "missing-clr"), cmake),
      /Required HIPRTC header is missing/);
    assert.throws(() => assembleRocmHipHeaders(commonRoot, clrRoot, path.join(base, "missing/hip_version.h"), path.join(base, "missing-ver"), cmake),
      /lacks common, CLR or generated-version inputs/);
    writeFiles(path.join(base, "collision/include/hip"), { "normal.h": "header\n", "amd_detail/unexpected.h": "header\n" });
    assert.throws(() => assembleRocmHipHeaders(path.join(base, "collision"), clrRoot, generated, path.join(base, "collision-pkg"), cmake),
      /lacks common, CLR or generated-version inputs/);

    const { state } = linuxStage(t, rocmComgrStatePaths);
    assert.deepEqual(hipHeaderConfigureCommand(state, { ...rocmTools }), [
      "/tools/cmake", "-S", state.clrHipamdRoot, "-B", state.hipBuildRoot, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
      "-DCMAKE_INSTALL_PREFIX=" + state.hipInstallPrefix, "-DCMAKE_C_COMPILER=/tools/icx", "-DCMAKE_CXX_COMPILER=/tools/icpx",
      "-DHIP_COMMON_DIR=" + state.hipCommonRoot, "-DHIP_PLATFORM:STRING=amd", "-DHIP_RUNTIME:STRING=none",
      "-DHIPCC_BIN_DIR:STRING=", "-DHIP_OFFICIAL_BUILD:BOOL=ON", "-DROCM_PATH=" + state.hipInstallPrefix,
    ]);
  });

  test("Hermes run roots, input/output tar paths, and stage budgets are exact and bounded", { skip: process.platform !== "linux" }, t => {
    const { state, paths, rejectRoot } = linuxStage(t, hermesStatePaths);
    assertProps(state, {
      sourceName: "mom-native-hermes-prerequisites-ci-123456-2", sdkName: "mom-native-hermes-sdk-ci-123456-2",
      source: "/tmp/mom-native-hermes-prerequisites-ci-123456-2", sdkRoot: "/tmp/mom-native-hermes-sdk-ci-123456-2",
      ...sourceTars(paths.runnerTemp, "hermes", "hermes"),
    });
    const tools = { git: "/tools/git", ...rocmTools, ninja: "/tools/ninja" },
      command = hermesBuildCommand(state, tools, "4");
    assert.deepEqual(command, {
      script: "scripts/build-native-hermes.js",
      args: [ path.join(state.source, "roots/hermes"), state.sdkRoot, tools.git, tools.cmake, tools.cc, tools.cxx, tools.ninja, "4" ],
    });
    rejectRoot({ MOM_NATIVE_HERMES_SDK_DIR: "/tmp/ambient-hermes-sdk" });
  });

  test("Hermes SDK fingerprints accept only one canonical producer patch prefix", { skip: process.platform !== "linux" }, t => {
    const base = tempDir(t, "mom-native-ci-hermes-fingerprints-"),
      tools = Object.fromEntries([ "git", "cmake", "icx", "icpx", "ninja" ].map(n => [ n === "icx" ? "cc" : n === "icpx" ? "cxx" : n, writeFile(path.join(base, n), n + "\n") ])),
      relative = "runtime/hermes-host-rejections.patch", patch = path.join(base, relative), producerPatch = "/original/checkout/" + relative;
    mkdir(path.dirname(patch));
    fs.copyFileSync(path.join(root, relative), patch);
    const patchSha = fileHash(patch),
      fingerprints = { ...fileHashes(Object.values(tools)), [producerPatch]: patchSha };
    assert.doesNotThrow(() => assertHermesSdkFingerprints(fingerprints, tools, [ relative ]));
    assertThrowsMutations(fingerprints, [
      c => { delete c[producerPatch]; },
      ...replaceFields({ ["/second/checkout/" + relative]: patchSha, [producerPatch]: badHash,
        "/unexpected/tool": "1".repeat(64), [tools.cmake]: "2".repeat(64) }),
      ...[ "../checkout/", "\u0001/" ].map(prefix => c => {
        delete c[producerPatch];
        c["/original/checkout/" + prefix + relative] = patchSha;
      }),
    ], c => assertHermesSdkFingerprints(c, tools, [ relative ]), /Hermes SDK/);
    assert.throws(() => assertHermesSdkFingerprints(fingerprints, { ...tools, ar: path.join(base, "ar") }, [ relative ]), /Hermes SDK/);
    assert.throws(() => assertHermesSdkFingerprints(fingerprints, tools, [ relative, "runtime/another.patch" ]), /Hermes SDK/);
  });

  test("run-scoped I/O roots are canonical and remain separate from LLVM artifacts", { skip: process.platform !== "linux" }, t => {
    const { paths } = linuxCi(t);
    assertProps(paths, {
      linuxSource: "/tmp/mom-native-linux-source-prerequisites-ci-123456-2",
      ioSource: "/tmp/mom-native-io-prerequisites-ci-123456-2",
      ioSdkRoot: "/tmp/mom-native-io-openssl-sdk-ci-123456-2",
      linuxSdkDescriptorRoot: "/tmp/mom-native-linux-sdk-descriptor-ci-123456-2",
    });
    assert.equal(path.basename(ioFinalTar(paths)), "native-linux-io-openssl-sdk-ci-123456-2.tar");
    assert.notEqual(paths.ioSdkRoot, paths.sdkRoot);
    const openssl = { ar: "/tool/ar", cc: "/tool/icx", make: "/tool/make", perl: "/tool/perl", ranlib: "/tool/ranlib", tar: "/tool/tar" },
      pair = ioOpenSslRecipe(paths, { cmake: "/tool/cmake", ninja: "/tool/ninja", openssl }, 4);
    assertProps(pair, {
      config: { version: 1, jobs: 4, tools: openssl },
      io: { script: "scripts/build-native-io.js", args: [
        "/tmp/mom-native-io-prerequisites-ci-123456-2/libuv-v1.51.0.tar.gz", "/tmp/mom-native-io-prerequisites-ci-123456-2/zlib-1.3.1.tar.gz",
        "/tmp/mom-native-io-openssl-sdk-ci-123456-2/io-sdk", "/tool/cmake", "/tool/icx", "/tool/ninja", "4",
      ]},
      openssl: { script: "scripts/build-native-openssl.js", args: [
        "/tmp/mom-native-prerequisites-ci-123456-2/openssl-3.5.9.tar.gz",
        "/tmp/mom-native-io-openssl-sdk-ci-123456-2/openssl-sdk", "/tmp/mom-native-io-openssl-sdk-ci-123456-2/openssl-tools.json",
      ]},
    });
  });

  test("zstd source and SDK handoffs preserve the producer root and pinned original path", { skip: process.platform !== "linux" }, t => {
    const { runnerTemp, paths } = linuxCi(t), state = zstdStatePaths(paths), catalog = zstdArchiveCatalog();
    assertProps(state, {
      source: "/tmp/mom-native-zstd-prerequisites-ci-123456-2", sdkRoot: "/tmp/mom-native-zstd-sdk-ci-123456-2",
      archive: path.join(state.source, `zstd-${zstdPin.version}.tar.gz`),
      ...sourceTars(runnerTemp, "zstd", "zstd"),
    });
    assertProps(catalog.zstd, { sha256: zstdPin.sha256, fileName: `zstd-${zstdPin.version}.tar.gz` });
    assert.deepEqual(Object.keys(zstdSourceRecipe().graph), [
      "scripts/build-native-zstd.js", "scripts/build-source-inputs.js", "scripts/build-environment.js",
      "scripts/native-audit.js", "scripts/native-linux-sysroot.js",
    ]);
    const tools = { ar: "/ar", cc: "/icx", make: "/make", mkdir: "/mkdir", tar: "/tar" };
    assertProps(zstdRecipe(state, tools), {
      config: { version: 1, jobs: 4, tools },
      command: { script: "scripts/build-native-zstd.js", args: [ state.archive, state.sdkRoot, state.toolsFile ]},
    });
  });

  test("zstd audit joins the verified original archive hash to nativeZstdInputs(SDKROOT)", { skip: process.platform !== "linux" }, t => {
    const base = tempDir(t, "mom-native-ci-zstd-audit-"), source = mkdir(path.join(base, "mom-native-zstd-source")),
      sdkRoot = path.join(base, "mom-native-zstd-sdk"), archive = path.join(source, `zstd-${zstdPin.version}.tar.gz`),
      tools = Object.fromEntries([ "ar", "cc", "make", "mkdir", "tar" ].map(n => [ n, writeFile(path.join(base, n), "fixture " + n) ])),
      toolsFile = writeFile(path.join(base, "tools.json"), "pinned descriptor\n"),
      library = writeFile(path.join(sdkRoot, "lib/libzstd.a"), "fixture static archive"),
      sdkReceipt = {
        archive: { path: archive, sha256: zstdPin.sha256 }, config: { sha256: fileHash(toolsFile) }, plan: { jobs: 4 },
        tools: Object.fromEntries(Object.entries(tools).map(([ n, file ]) => [ n, binding(file) ])),
      },
      receipt = writeJson(path.join(sdkRoot, "result.json"), sdkReceipt),
      receiptSha256 = fileHash(receipt), libraryHash = fileHash(library);
    let admittedRoot = "", admittedSource = "", inputArchivePath = archive, inputArchiveHash = zstdPin.sha256;
    const readers = {
      verifyArchive: p => {
        admittedSource = p;
        return { ...fetched("zstd"), fetcherSha256: "f".repeat(64), recipe: { sha256: "e".repeat(64), files: {}},
          archives: { zstd: { path: archive, url: "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz",
            sha256: zstdPin.sha256, bytes: 1 }}};
      },
      sdkInputs: p => {
        admittedRoot = p;
        return { archive: library, artifacts: { "lib/libzstd.a": libraryHash },
          files: { [inputArchivePath]: inputArchiveHash, [library]: libraryHash, [receipt]: receiptSha256 }, receipt, receiptSha256, notices: []};
      },
    };
    const state = { source, archive, sdkRoot }, audit = () => auditZstdSdk(state, tools, toolsFile, readers);
    const mismatch = /does not bind this run's pinned archive/, other = path.join(source, "other.tar.gz");
    assert.equal(audit().archive, library);
    assertProps({ admittedSource, admittedRoot }, { admittedSource: source, admittedRoot: sdkRoot });
    for (const [ file, hash ] of [[ archive, badHash ], [ other, zstdPin.sha256 ]]) {
      inputArchivePath = file;
      inputArchiveHash = hash;
      assert.throws(audit, mismatch, file);
    }
    inputArchivePath = archive;
    sdkReceipt.archive.path = other;
    writeJson(receipt, sdkReceipt);
    assert.throws(audit, mismatch);
  });

  test.describe("State archive output safety", () => {
    test("permits a sibling archive under the base without archiving itself", { skip: linuxOnlySkip }, t => {
      const base = tempDir(t, "mom-ci-sibling-tar-"), archive = path.join(base, "state.tar"),
        restored = mkdir(path.join(base, "restored"));
      writeFile(path.join(base, "state/input.txt"), "unchanged input\n");
      assert.ok(packState(archive, base, [ "state" ]).bytes > 0);
      assert.ok(listState(archive, [ "state" ]).every(m => m === "state" || m.startsWith("state/")));
      admitStateMembers(archive, "state", [ "input.txt" ], 1024);
      assert.throws(() => admitStateMembers(archive, "state", [ "input.txt" ], 1), /bounded expansion limit/);
      assert.throws(() => admitStateMembers(archive, "state", [ "other.txt" ], 1024), /missing or unexpected members/);
      extractState(archive, restored, [ "state" ]);
      assert.equal(fs.readFileSync(path.join(restored, "state/input.txt"), "utf8"), "unchanged input\n");
      assert.equal(fs.existsSync(path.join(restored, "state.tar")), false);
    });

    test("restores a pinned state tar only after its pin and expansion bound pass", { skip: linuxOnlySkip }, t => {
      const base = realTemp(t, "mom-ci-pinned-restore-"), restored = mkdir(path.join(base, "restored")),
        { archive, sha256: pin } = packTarFixture(path.join(base, "state.tar"), base, "state", { "input.txt": "pinned input\n" }),
        stepMs = capMs => capMs;
      assert.throws(() => restorePinnedState(archive, "0".repeat(64), [ "state" ], restored, 1 << 20, stepMs), /external pin: state\.tar/);
      rejectBeforeOutput(() => restorePinnedState(archive, pin, [ "state" ], restored, 1, stepMs), /extraction bound/, path.join(restored, "state"));
      restorePinnedState(archive, pin, [ "state" ], restored, 1 << 20, stepMs);
      assert.equal(fs.readFileSync(path.join(restored, "state/input.txt"), "utf8"), "pinned input\n");
    });

    test("rejects selected-input overlap, aliases, traversal and existing outputs before mutation", { skip: linuxOnlySkip }, t => {
      const base = tempDir(t, "mom-ci-output-guard-"), source = mkdir(path.join(base, "state")),
        other = mkdir(path.join(base, "other")), alias = path.join(base, "alias"),
        existing = writeFile(path.join(base, "existing.tar"), "preserve me\n");
      mkdir(path.join(source, "nested"));
      fs.symlinkSync(source, alias, "dir");
      for (const output of [ path.join(source, "inside.tar"), path.join(other, "inside.tar"),
        path.join(source, "nested/../normalized.tar"), path.join(alias, "redirected.tar"), existing ]) {
        assert.throws(() => packState(output, base, [ "state", "other" ]), /outside its inputs/);
        if (output !== existing) { assert.equal(fs.existsSync(output), false); }
      }
      const output = path.join(base, "invalid.tar");
      assert.throws(() => packState(output, base, [ "../escape" ]), /exact relative state paths/);
      rejectBeforeOutput(() => packState(output, base, [ "alias" ]), /canonical regular state path/, output);
      assert.equal(fs.readFileSync(existing, "utf8"), "preserve me\n");
    });
  });

  test("Linux state tar round-trip preserves exact root paths, read-only receipts, modes, links and mtimes", { skip: process.platform !== "linux" }, t => {
    const temp = tempDir(t, "mom-native-ci-tar-"), base = mkdir(path.join(temp, "root")),
      source = path.join(base, "mom-native-ci-state"), ioSource = path.join(base, "mom-native-io-state"),
      archive = path.join(temp, "state.tar"), epoch = new Date("2020-01-02T03:04:05.123Z"),
      receipt = writeFile(path.join(source, "source/fetch.json"), "immutable receipt\n", 0o444),
      executable = writeFile(path.join(source, "source/tool.sh"), "#!/bin/sh\nexit 0\n", 0o751),
      ioArchive = writeFile(path.join(ioSource, "archives/libuv-v1.51.0.tar.gz"), "pinned archive fixture\n", 0o444);
    for (const file of [ receipt, executable, ioArchive ]) { fs.utimesSync(file, epoch, epoch); }
    fs.symlinkSync("tool.sh", path.join(source, "source/tool-alias"));
    const snapshot = file => ({ mode: fs.statSync(file).mode & 0o7777, mtime: fs.statSync(file).mtimeMs, bytes: fs.readFileSync(file) }),
      expected = [ receipt, executable, ioArchive ].map(file => [ file, snapshot(file) ]),
      roots = [ "mom-native-ci-state", "mom-native-io-state" ];

    assert.deepEqual(packState(archive, base, roots), { bytes: fs.statSync(archive).size });
    const members = listState(archive, roots);
    assert.equal(tarExpandedBytes(archive, members.length, 10_000), tarExpandedBytes(archive, members.length));
    assertThrowsEach(invalid => extractState(archive, base, roots, roots, invalid), [ 0, 999, NaN, Infinity, 30 * 60_000 + 1 ], /extraction timeout/);
    assertThrowsEach(invalid => tarExpandedBytes(archive, members.length, invalid), [ 0, 999, NaN, Infinity, 15 * 60_000 + 1 ], /size-listing timeout/);
    assertThrowsEach(invalid => tarExpandedBytes(path.join(base, "missing.tar"), invalid), [ 0, -1, NaN, Infinity, 500_001 ], /size-listing member count/);
    assert.throws(() => listState(archive, [ "mom-native-ci-state" ]), /unexpected state roots/);

    fs.rmSync(source, { recursive: true });
    fs.rmSync(ioSource, { recursive: true });
    writeFile(path.join(source, "shared-marker"), "already admitted shared state\n");
    extractState(archive, base, roots, [ "mom-native-io-state" ]);
    assert.deepEqual(fs.readdirSync(source), [ "shared-marker" ]);
    assert.equal(fs.readFileSync(path.join(source, "shared-marker"), "utf8"), "already admitted shared state\n");
    assert.equal(fs.existsSync(ioSource), true);

    fs.rmSync(source, { recursive: true });
    fs.rmSync(ioSource, { recursive: true });
    assertThrowsEach(sel => extractState(archive, base, roots, sel), [[ "unexpected" ], [], [ "mom-native-io-state", "mom-native-io-state" ]], /invalid/);
    extractState(archive, base, roots, roots, 10_000);
    for (const [ file, prior ] of expected) { assert.deepEqual(snapshot(file), prior); }
    assert.equal(fs.readlinkSync(path.join(source, "source/tool-alias")), "tool.sh");
    assert.throws(() => extractState(archive, base, roots), /existing path/);
  });

  test("retired NVRTC verification stages reject before CI setup or evidence creation", async () => {
    await assertRejectsEach(stage => runStage([ stage ]), [ "nvrtc-linux", "nvrtc-windows" ], /Unknown native CI stage/);
  });

  test("CUDA image paths are run-scoped and keep the public 12.6 cohort distinct", { skip: process.platform !== "linux" }, t => {
    const { suffix, environment, state, rejectRoot } = linuxStage(t, cudaImagesStatePaths, "ci-456789-3");
    assert.equal(nvrtcPins.linux.version, "13.3.33");
    assert.equal(nvrtcPins.windows.version, "13.1.115");
    assertProps(state.linux, { source: environment.MOM_NATIVE_NVRTC_LINUX_SOURCE_DIR, sdkRoot: environment.MOM_NATIVE_NVRTC_LINUX_SDK_DIR });
    assertProps(state, { sdk126: environment.MOM_NATIVE_NVRTC_LINUX_126_SDK_DIR, output: environment.MOM_NATIVE_CUDA_IMAGES_DIR + "/bundle",
      noticeManifest: path.join(state.noticeRoot, "manifest.json") });
    assert.equal(state.dpcpp.cudaRoot, environment.MOM_NATIVE_DPCPP_CUDA_INPUTS_DIR + "/cuda");
    assertProps({
      h126: path.basename(state.header126), h133: path.basename(state.header133),
      tar: path.basename(state.tar), notice: path.basename(state.noticeRoot),
    }, { h126: "cuda-12.6.inc", h133: "cuda-13.3.inc", tar: `native-linux-cuda-images-${suffix}.tar`, notice: "notice-sources" });
    rejectRoot({ MOM_NATIVE_NVRTC_LINUX_SDK_DIR: "/tmp/ambient-nvrtc-sdk" },
      /Native NVRTC linux roots must exactly match this workflow run/);
    rejectRoot({ MOM_NATIVE_NVRTC_LINUX_126_SDK_DIR: "/tmp/stale-12.6-sdk" });
  });

  test("CUTLASS installer retains the pinned license and repairs only a missing cached copy", { skip: process.platform !== "linux" }, t => {
    const workspace = tempDir(t, "mom-native-ci-cutlass-license-"),
      license = Buffer.from("CUTLASS license fixture\n"), tensor = Buffer.from("pinned header fixture\n"),
      tree = path.join(workspace, "archive-root"), archive = path.join(workspace, "cutlass-fixture.tar.gz");
    writeFiles(path.join(tree, "cutlass-4.6.1"), { "include/cute/tensor.hpp": tensor, "LICENSE.txt": license });
    expectRun("/usr/bin/tar", [ "-czf", archive, "-C", tree, "cutlass-4.6.1" ], { timeout: 5000 });
    const archiveSha256 = fileHash(archive);
    let sourceScript = fs.readFileSync(path.join(root, "scripts/install-cutlass.sh"), "utf8");
    assert.match(sourceScript, /MOM_CUTLASS_VERSION=v4\.6\.1/);
    for (const [ key, digest, fixturePin ] of [
      [ "MOM_CUTLASS_SHA256", cutlassPin, archiveSha256 ],
      [ "MOM_CUTLASS_LICENSE_SHA256", "ad1513ca983da737a6843364ad19e8424a56d860736c2da773b8c5be527e1475", sha256(license) ],
    ]) {
      const assignment = key + "=" + digest;
      assert.match(sourceScript, new RegExp(assignment));
      sourceScript = sourceScript.replace(assignment, key + "=" + fixturePin);
    }
    const testScript = writeFile(path.join(workspace, "install-cutlass.sh"), sourceScript),
      fakeBin = mkdir(path.join(workspace, "bin")), calls = path.join(workspace, "curl-calls.log");
    writeFile(path.join(fakeBin, "curl"),
      "#!/bin/sh\nwhile [ \"$#\" -gt 0 ]; do\n  if [ \"$1\" = -o ]; then shift; printf 'called\\n' >>\"$TEST_CURL_CALLS\"; cp \"$TEST_CUTLASS_ARCHIVE\" \"$1\"; exit $?; fi\n  shift\ndone\nexit 91\n", 0o755);
    const env = { ...process.env, PATH: fakeBin + path.delimiter + process.env.PATH, TEST_CUTLASS_ARCHIVE: archive, TEST_CURL_CALLS: calls };
    const install = dest => spawnSync("bash", [ "-ec", '. "$1"; install_cutlass_headers "$2"', "cutlass-fixture", testScript, dest ],
      { encoding: "utf8", env, timeout: 10_000 });
    const bad = Buffer.from("changed license\n");
    for (const [ name, cached ] of [
      [ "warm-valid", license ], [ "warm-missing-license" ], [ "warm-tampered-license", bad ], [ "cold-install" ],
    ]) {
      const dest = path.join(workspace, name), file = relative => path.join(dest, relative), cold = name === "cold-install";
      if (!cold) {
        writeFiles(dest, { "include/cute/tensor.hpp": tensor, ".mom-version": archiveSha256 + "\n" });
        if (cached) { writeFile(file("LICENSE.txt"), cached); }
      }
      const result = install(dest);
      if (cached === bad) {
        assert.notEqual(result.status, 0);
        assert.match(result.stderr, /LICENSE\.txt has changed/);
      } else {
        assert.equal(result.status, 0, result.stderr);
        assert.deepEqual(fs.readFileSync(file("include/cute/tensor.hpp")), tensor, name);
        const version = fs.readFileSync(file(".mom-version"), "utf8");
        assert.equal(version, archiveSha256 + "\n", name);
      }
      assert.deepEqual(fs.readFileSync(file("LICENSE.txt")), cached || license, name);
      if (cold) { assert.equal(fs.existsSync(file(".mom-license-sha256")), false); }
      if (cached) { assert.equal(fs.existsSync(calls), false, name); } else {
        assert.equal(fs.readFileSync(calls, "utf8"), "called\n", name);
        fs.unlinkSync(calls);
      }
    }
  });

  test("same-run CUDA notice-source handoff binds bounded source receipts and rejects mutation", { skip: process.platform !== "linux" }, t => {
    const workspace = tempDir(t, "mom-native-ci-cuda-notice-sources-");
    const fixture = tag => {
      const sourceRoot = path.join(workspace, tag, "sources"), noticeRoot = path.join(workspace, tag, "handoff/notice-sources"),
        sourceReceipt = binding(writeJson(path.join(sourceRoot, "source-receipt.json"), { version: 1, status: "PASS" })),
        archiveMarker = binding(writeFile(path.join(sourceRoot, "cutlass.marker"), "archive pin\n")),
        sources = Array.from({ length: 7 }, (_, i) => {
          const file = `source-${i}.LICENSE.txt`, body = Buffer.from(`body ${i}\n`),
            sourcePath = writeFile(path.join(sourceRoot, file), body);
          return { component: `fixture-${i}`, version: "1", sourcePath, file, sha256: fileHash(sourcePath),
            bytes: body.length, sourceReceipt: { ...sourceReceipt }};
        });
      mkdir(path.dirname(noticeRoot));
      return {
        state: { noticeRoot, noticeManifest: path.join(noticeRoot, "manifest.json") },
        plan: {
          format: "mom-cuda-notice-sources-v1", scope: "CUDA/NVRTC/CUTLASS source license bodies only", completeNativeNotices: false,
          sourceArchive: { version: "4.6.1", url: "https://example.invalid/cutlass.tar.gz", sha256: "a".repeat(64),
            member: "cutlass-4.6.1/LICENSE.txt", installer: binding(path.join(root, "scripts/install-cutlass.sh")), archiveMarker },
          sources,
        },
      };
    };
    const good = fixture("good"), retained = retainCudaNoticeSources(good.state, good.plan);
    assert.equal(retained.files.length, 7);
    assert.equal(retained.manifestSha256, fileHash(good.state.noticeManifest));
    assert.equal(auditCudaNoticeFiles(good.state, good.plan).manifest.completeNativeNotices, false);
    assert.deepEqual(fs.readdirSync(good.state.noticeRoot).sort(), [ "manifest.json", ...good.plan.sources.map(r => r.file) ].sort());
    writeFile(retained.files[0].path, "tampered\n");
    assert.throws(() => auditCudaNoticeFiles(good.state, good.plan), /exact body verification/);

    const missing = fixture("missing");
    fs.unlinkSync(missing.plan.sources[2].sourceReceipt.path);
    assert.throws(() => retainCudaNoticeSources(missing.state, missing.plan));
  });

  test("CUDA workers bind public SDK/license hashes and reject a 13.3-only header root", { skip: process.platform !== "linux" }, t => {
    const workspace = tempDir(t, "mom-native-ci-cuda-worker-"),
      cutlassInclude = mkdir(path.join(workspace, "cutlass/include")), cudaInclude = mkdir(path.join(workspace, "cuda-12.9/include")),
      compiler = writeFile(path.join(workspace, "icpx")),
      compilerIdentity = writeFile(path.join(workspace, "icpx-version.txt"), "Intel C++ Compiler 2026.2\n"),
      cutlassMarker = writeFile(path.join(workspace, "cutlass/.mom-version"), cutlassPin + "\n"),
      cutlassLicense = writeFile(path.join(workspace, "cutlass/LICENSE.txt")),
      cuda = cudaLicenses(path.join(workspace, "dpcpp")), cudaCopyrightLicenses = cuda.licenses.map(row => row.path),
      cudaCopyrightManifest = writeFile(path.join(workspace, "dpcpp/cuda-inputs.json")),
      installer = path.join(root, "scripts/install-cutlass.sh"),
      tool = binding(writeFile(path.join(workspace, "tar"), "pinned tar tool fixture\n"));
    const makeHeader = (name, roots) => {
      const data = Buffer.from("fixture header pack\n"), file = writeFile(path.join(workspace, name), data);
      writeJson(file + ".json", { sourceSha256: sha256(data), requiredHeaders: [ "cuda_runtime.h", "cute/tensor.hpp", "cuda/std/cstdint" ],
        count: 3, bytes: 12, compressedBytes: 1, sha256: "a".repeat(64), roots });
      return file;
    };
    const headerPack = makeHeader("headers-13.3.inc", [ fs.realpathSync(cutlassInclude), fs.realpathSync(cudaInclude) ]),
      wrongHeaderPack = makeHeader("headers-wrong.inc", [ fs.realpathSync(cutlassInclude), path.join(workspace, "nvrtc-13.3/include") ]);
    const admittedFor = cohort => {
      const sdkRoot = path.join(workspace, "sdk-" + cohort), sourceRoot = path.join(workspace, "sources-" + cohort),
        files = { [tool.path]: tool.sha256 }, outputs = {}, archives = {},
        libraries = cohort === "linux" ? [ "nvrtc", "nvptxcompiler" ] : [ "nvrtc" ],
        licenseNames = libraries.map(lib => `licenses/${lib}/LICENSE`);
      for (const name of [ ...licenseNames, "include/nvrtc.h", "lib64/libnvrtc.so.12" ]) {
        const data = name + "\n", file = writeFile(path.join(sdkRoot, name), data), digest = sha256(data);
        files[file] = digest;
        outputs[name] = { kind: "file", bytes: Buffer.byteLength(data), sha256: digest,
          source: { archive: name.startsWith("licenses/nvptxcompiler/") ? "nvptxcompiler" : "nvrtc", member: name }};
      }
      for (const archive of libraries) {
        const pin = binding(writeFile(path.join(sourceRoot, `cuda_${archive}-${cohort}.tar.xz`), "pinned archive fixture\n"));
        files[pin.path] = pin.sha256;
        archives[archive] = { ...pin, url: `https://example.invalid/${archive}.tar.xz`, bytes: 1 };
      }
      const fetchReceipt = { ...fetched("nvrtc-" + cohort), fetcherSha256: "d".repeat(64),
          recipe: { sha256: "e".repeat(64), files: {}}, archives },
        fetchJson = writeJson(path.join(sourceRoot, "fetch.json"), fetchReceipt), fetchSha256 = fileHash(fetchJson);
      files[fetchJson] = fetchSha256;
      const receipt = {
          version: 1, target: "nvrtc-sdk-linux", platform: "linux",
          vendorVersion: cohort === "linux-12.6" ? nvrtcPins["linux-12.6"].version : nvrtcPins.linux.version,
          status: "PASS", networked: false, buildOnly: true, compiled: false, sourceRebuilt: false, vendorPrebuilt: true,
          publicationQualified: false, redistributionQualified: false, cohort, producerSha256: "b".repeat(64),
          recipe: { sha256: "c".repeat(64), files: {}}, tool: { ...tool, version: "tar fixture" },
          source: { directory: sourceRoot, receipt: fetchReceipt, receiptSha256: fetchSha256 }, output: sdkRoot, files: outputs,
        },
        sdkJson = writeJson(path.join(sdkRoot, "sdk.json"), receipt), receiptSha256 = fileHash(sdkJson);
      files[sdkJson] = receiptSha256;
      return { receipt, receiptFile: sdkJson, receiptSha256, files };
    };

    const common = { cudaInclude, cutlassInclude, cutlassMarker, cutlassLicense, cudaCopyrightLicenses,
        cudaCopyrightManifest, compiler, compilerIdentity, installer },
      baseline = cudaImageWorkerRecipe(admittedFor("linux-12.6"), { ...common, cohort: "linux-12.6", headerPack });
    assert.ok(baseline.worker.inputs[path.join(workspace, "sdk-linux-12.6/licenses/nvrtc/LICENSE")]);
    assert.ok(baseline.worker.args.includes("-lnvrtc"));
    assert.equal(baseline.worker.environment.LD_LIBRARY_PATH, path.join(workspace, "sdk-linux-12.6/lib64"));

    const modern = cudaImageWorkerRecipe(admittedFor("linux"), { ...common, cohort: "linux", headerPack });
    assertRows([ path.join(workspace, "sdk-linux/licenses/nvptxcompiler/LICENSE"), cutlassLicense,
      ...cudaCopyrightLicenses, cudaCopyrightManifest, fs.realpathSync(installer) ], (file) =>
      assert.ok(modern.worker.inputs[file], file));
    assert.throws(() => cudaImageWorkerRecipe(admittedFor("linux-12.6"), { ...common, cohort: "linux", headerPack }), /exact admitted Linux NVRTC cohort/);
    assert.throws(() => cudaImageWorkerRecipe(admittedFor("linux"), { ...common, cohort: "linux", headerPack: wrongHeaderPack }), /same-run CUDA 12\.9/);
    const withoutLicense = admittedFor("linux");
    delete withoutLicense.files[path.join(withoutLicense.receipt.output, "licenses/nvptxcompiler/LICENSE")];
    assert.throws(() => cudaImageWorkerRecipe(withoutLicense, { ...common, cohort: "linux", headerPack }), /every admitted NVRTC license hash/);

    writeFile(cutlassLicense, fs.readFileSync(path.join(root, "tests/fixtures/cutlass-LICENSE.txt")));
    const baselineSdk = admittedFor("linux-12.6"), modernSdk = admittedFor("linux"),
      dpcpp = { cuda }, noticeRoot = path.join(workspace, "handoff/notice-sources"),
      state = { dpcpp: { root: path.join(workspace, "dpcpp"), manifest: cudaCopyrightManifest },
        sdk126: baselineSdk.receipt.output, linux: { sdkRoot: modernSdk.receipt.output }, cutlassMarker, cutlassLicense,
        noticeRoot, noticeManifest: path.join(noticeRoot, "manifest.json") },
      plan = cudaNoticeSourcePlan(state, dpcpp, baselineSdk, modernSdk),
      compilers = [
        { major: 12, minor: 6, inputs: cudaImageWorkerRecipe(baselineSdk, { ...common, cohort: "linux-12.6", headerPack }).worker.inputs },
        { major: 13, minor: 3, inputs: cudaImageWorkerRecipe(modernSdk, { ...common, cohort: "linux", headerPack }).worker.inputs },
      ];
    mkdir(path.dirname(noticeRoot));
    retainCudaNoticeSources(state, plan);
    assert.equal(auditCudaNoticeSources(state, dpcpp, { compilers }).files.length, 7);

    const originalInputs = { ...compilers[1].inputs };
    delete compilers[1].inputs[cuda.licenses[2].path];
    assert.throws(() => auditCudaNoticeSources(state, dpcpp, { compilers }), /omits notice source/);
    compilers[1].inputs = originalInputs;
    writeFile(path.join(noticeRoot, "cuda-nvml-dev-12.9-copyright.txt"), "modified NVML terms\n");
    assert.throws(() => auditCudaNoticeSources(state, dpcpp, { compilers }), /exact body verification/);
  });

  test("rejects traversal-like tar paths before extraction", () => {
    for (const name of [ "../escape", "/absolute", "a/../b", "a\\b", "a\nb" ]) { assert.equal(safeRelative(name), false); }
    assert.equal(safeRelative("mom-native-state/source/fetch.json"), true);
  });
});

test.describe("Linux static DPC++ and SDK descriptor handoffs", () => {
  test("the static DPC++ stage takes no phase, object or path overrides", async () => {
    await assert.rejects(runStage([ "linux-dpcpp-static", "/tmp/other" ]), /takes no extra arguments/);
  });

  test("static DPC++ binds exactly two same-run archives to their producer pins", { skip: linuxOnlySkip }, t => {
    const { runnerTemp, state, rejectRoot } = linuxStage(t, linuxDpcppStaticStatePaths),
      name = "mom-native-linux-dpcpp-static-ci-123456-2", root = "/tmp/" + name;
    assertProps(state, { name, root, staticOutput: path.join(root, "static-dpcpp-sdk"),
      staticComponent: path.join(root, "static-dpcpp-sdk.component"),
      sdkTar: path.join(runnerTemp, "native-linux-dpcpp-static-ci-123456-2.tar") });
    assert.deepEqual(state.inputTars, [
      { file: path.join(runnerTemp, "incoming/native-linux-sdk-state-ci-123456-2-sources.tar"),
        root: state.linux.sourceName, pin: "MOM_NATIVE_LINUX_SOURCE_BUNDLE_SHA256" },
      { file: path.join(runnerTemp, "incoming/native-linux-dpcpp-cuda-inputs-ci-123456-2.tar"),
        root: state.dpcpp.name, pin: "MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256" },
    ]);
    for (const key of [ "MOM_NATIVE_LINUX_SOURCES_DIR", "MOM_NATIVE_DPCPP_CUDA_INPUTS_DIR", "MOM_NATIVE_LINUX_DPCPP_STATIC_DIR" ]) {
      rejectRoot({ [key]: "/tmp/stale" });
    }
  });

  test("static DPC++ rejects stale output, expired deadlines and bad pins before opening an untrusted tar", { skip: linuxOnlySkip }, async t => {
    const { paths } = linuxCi(t, `static-${process.pid}-${Date.now()}`, "2", {
        MOM_CI_DEADLINE_EPOCH: String(Math.floor(Date.now() / 1000) + 600),
        MOM_NATIVE_LINUX_SOURCE_BUNDLE_SHA256: "a".repeat(64),
        MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256: "b".repeat(64),
        MOM_NATIVE_LINUX_DPCPP_CUDA_MANIFEST_SHA256: "c".repeat(64),
      }),
      state = linuxDpcppStaticStatePaths(paths, paths.env), output = writeFile(path.join(paths.runnerTemp, "output"), ""),
      run = extra => buildLinuxDpcppStatic({ ...paths, env: { ...paths.env, GITHUB_OUTPUT: output, ...extra }});
    for (const row of state.inputTars) { writeFile(row.file, "substituted archive"); }
    await assert.rejects(() => run({ MOM_CI_DEADLINE_EPOCH: "1000000000" }), /deadline.*expired/);
    for (const key of [ "MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256", "MOM_NATIVE_LINUX_DPCPP_CUDA_MANIFEST_SHA256" ]) {
      await assert.rejects(() => run({ [key]: "" }), /both have external/);
    }
    await assert.rejects(() => run({}), /external(?:ly)? pin/);
    writeFile(state.sdkTar, "earlier attempt");
    await assert.rejects(() => run({}), /new run-scoped roots/);
    assert.equal(fs.readFileSync(state.sdkTar, "utf8"), "earlier attempt");
    assertAbsent([ state.root, state.dpcpp.root, state.linux.source ]);
  });

  // Use real tar restoration, input inventories and packing in a private fixture. Replace only
  // the fixed CI paths and the vendor-specific provisioning, compilation and audit boundaries.
  test("static DPC++ packs only audited output and detects inputs changed during compilation", { skip: linuxOnlySkip }, async t => {
    const { treeDigest } = require("../scripts/native-linux-sysroot"), { isDeepStrictEqual } = require("node:util");
    t.mock.method(fs, "statfsSync", () => ({ bsize: 1n, bavail: 32n << 30n }));
    for (const fault of [ "none", "bundle", "input", "tool", "extra", "audit" ]) {
      const { paths, runnerTemp } = linuxCi(t), temp = mkdir(path.join(runnerTemp, "work")),
        state = linuxDpcppStaticStatePaths(paths, paths.env), events = [],
        tools = writeFiles(runnerTemp, [ "cc", "cxx", "cmake", "ninja" ]),
        sysroot = { root: mkdir(path.join(runnerTemp, "sysroot")), ...writeFiles(runnerTemp, [ "receipt", "toolchain", "compilerConfig" ]) },
        env = { ...paths.env, GITHUB_OUTPUT: writeFile(path.join(runnerTemp, "output"), ""),
          MOM_CI_DEADLINE_EPOCH: String(Math.floor(Date.now() / 1000) + 600) };
      state.root = path.join(temp, state.name);
      state.staticOutput = path.join(state.root, "static-dpcpp-sdk");
      state.staticComponent = state.staticOutput + ".component";
      state.linux.preparedReceipt = path.join(temp, state.linux.sourceName, "sources.json");
      state.dpcpp.manifest = path.join(temp, state.dpcpp.name, "inputs.json");
      const manifest = { source: {}};
      for (const row of state.inputTars) {
        const files = row.root === state.linux.sourceName ? { "sources.json": "{}" } : { "inputs.json": JSON.stringify(manifest) };
        env[row.pin] = packTarFixture(row.file, runnerTemp, row.root, files).sha256;
        if (row.root === state.linux.sourceName) { manifest.source.tarSha256 = env[row.pin]; }
      }
      const manifestPin = sha256(JSON.stringify(manifest));
      env.MOM_NATIVE_LINUX_DPCPP_CUDA_MANIFEST_SHA256 = manifestPin;
      if (fault === "bundle") { env.MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256 = sha256("wrong"); }
      const args = [ state.linux.preparedReceipt, state.dpcpp.dpcppRoot, state.dpcpp.cudaRoot, state.staticOutput ],
        run = vm.runInNewContext("(" + buildLinuxDpcppStatic.toString() + ")", {
          ...ciTar, ...require("../scripts/ci/job"), ...require("../scripts/build-source-inputs"),
          fs, path, temp, isDeepStrictEqual, dpcppCudaInputPins, canonicalFile: require("../scripts/ci/seal").canonicalFile,
          linuxDpcppStaticStatePaths: () => state, linuxCmakeTools: () => tools, requireLinuxSysroot: () => sysroot,
          treeDigest, linuxSysrootTreeSha256: treeDigest(sysroot.root).sha256,
          verifyLinuxSources: () => events.push("sources"),
          auditDpcppCudaInputs: (input, record, pin) => {
            assert.equal(input, state.dpcpp);
            assert.deepEqual(record, manifest);
            assert.equal(pin, manifestPin);
            events.push("inputs");
          },
          provisionOneApi: () => events.push("provision"),
          runNodeProcessGroup: (script, argv, child, timeout) => {
            assert.equal(script, "scripts/build-native-dpcpp-sdk.js");
            assert.deepEqual([ ...argv ], [ ...args, tools.cmake, tools.ninja, "4", tools.cc, tools.cxx ]);
            assertProperties(child, { GITHUB_OUTPUT: undefined, MOM_AOT_BUILD_ONLY: "1" });
            assert.ok(timeout > 0 && timeout <= 600000);
            events.push("build");
            writeJson(path.join(state.staticOutput, "result.json"), {});
            writeJson(path.join(state.staticComponent, "component.json"), {});
            if (fault === "input") { writeFile(state.dpcpp.manifest, "changed"); }
            if (fault === "tool") { writeFile(tools.cxx, "changed"); }
            if (fault === "extra") { writeFile(path.join(state.root, "untracked.o"), "extra"); }
          },
          auditLinuxStaticSdk: (...actual) => {
            assert.deepEqual(actual, [ ...args, tools, 4 ]);
            events.push("audit");
            if (fault === "audit") { throw new Error("fixture audit failed"); }
          },
        });
      const build = () => run({ ...paths, env });
      if (fault === "none") {
        await build();
        assert.equal(fs.readFileSync(env.GITHUB_OUTPUT, "utf8").trim(), "bundle_sha256=" + fileHash(state.sdkTar));
        assert.deepEqual(events, [ "sources", "inputs", "provision", "build", "audit" ]);
        const members = listState(state.sdkTar, [ state.name ]).filter(name => !name.endsWith("/")).sort();
        assert.deepEqual(members, [ state.name + "/static-dpcpp-sdk.component/component.json", state.name + "/static-dpcpp-sdk/result.json" ]);
      } else {
        const errors = { bundle: /external(?:ly)? pin/, input: /inventory changed/, tool: /compiler tools changed/,
          extra: /unknown entries/, audit: /fixture audit failed/ };
        await assert.rejects(build, errors[fault]);
        assert.equal(fs.existsSync(state.sdkTar), false);
        if (fault === "bundle") {
          assert.deepEqual(events, []);
          assert.equal(fs.existsSync(path.dirname(state.dpcpp.manifest)), false);
        }
      }
    }
  });

  test("Linux descriptor preserves the exact five profiles and current-run source/link closure", { skip: process.platform !== "linux" }, t => {
    const { runnerTemp, paths, state, rejectRoot } = linuxStage(t, linuxNativeSdkDescriptorStatePaths),
      linker = path.join(runnerTemp, "intel-linker-fixture/ld.lld"), config = linuxNativeSdkDescriptorConfig(state, oneApiTools, linker),
      tar = name => `native-linux-${name}-ci-123456-2.tar`;
    assert.equal(config.cpu.env.CXX, oneApiTools.cxx);
    assert.deepEqual(state.inputRows.map(r => r.artifact), [
      "native-linux-sdk-state-ci-123456-2-sources.tar", tar("dpcpp-cuda-inputs"), tar("cuda-images"), tar("dpcpp-static"),
      "native-acpp-state-ci-123456-2-sources.tar", tar("acpp-cuda-hip-sdk"), tar("hermes-sdk"),
      tar("rocm-host-sdk"), tar("openmp-sdk"), tar("zstd-sdk"), tar("io-openssl-sdk"),
    ]);
    assertProps(state.rocm, { llvmSdkRoot: paths.sdkRoot, llvmSdkName: paths.sdkName });
    assert.equal(state.llvmSdk, state.rocm.llvmSdk);
    assert.ok(state.inputRows.some(r => r.artifact === tar("rocm-host-sdk") && r.roots.includes(paths.sdkName)));
    assert.deepEqual(nativeSdkConfig(config, root).keys.sort(), [ "acpp-cuda", "acpp-hip", "dpcpp", "dpcpp-opencl", "oneapi" ]);
    assertProps(config.controller, { source: path.join(state.hermes.sdkRoot, "source"), build: path.join(state.hermes.sdkRoot, "build") });
    assert.deepEqual(Object.keys(config.sdkSources).sort(), [ "acpp", "cudaImages", "hermes", "openmpSdk", "rocm", "zstd" ]);
    assert.equal(config.sdk.dpcppComponent, state.dpcppStatic.staticComponent);
    assert.deepEqual(state.inputRows.find(row => row.artifact === path.basename(state.dpcppStatic.sdkTar)).roots, [ state.dpcppStatic.name ]);
    assert.equal(config.gpu.dpcpp.env.MOM_AOT_CUDA_IMAGES, config.sdkSources.cudaImages);

    const acppEnv = {
      CXX: oneApiTools.cxx, LLVM_CONFIG: path.join(state.llvmSdk, "bin/llvm-config"),
      MOM_AOT_OPENMP_LIBRARY: path.join(state.openmp.sdkRoot, "sdk/libomp.a"),
      MOM_AOT_ROCM_STATIC_ROOT: path.join(state.rocm.runtimeOutput, "sdk"),
      MOM_AOT_COMGR_RECEIPT: path.join(state.rocm.sdkRoot, "result.json"), MOM_AOT_LLD_ROOT: state.llvmSdk,
    };
    assert.deepEqual(config.gpu["acpp-cuda"].env, { ...acppEnv, MOM_AOT_CUDA_IMAGES: config.sdkSources.cudaImages });
    assert.deepEqual(config.gpu["acpp-hip"].env, acppEnv);
    assert.deepEqual(config.sdk.links, [
      "--ld-path=" + linker, "-Wl,--threads=2", "-Wl,--thinlto-jobs=2",
      "-Wl,-T," + path.join(root, "runtime/static-constructors.ld"), path.join(state.dpcpp.dpcppRoot, "lib/libsycl-devicelib-host.a"),
    ]);
    rejectRoot({ MOM_NATIVE_LINUX_SDK_DESCRIPTOR_DIR: "/tmp/stale" });
  });

  test("selects only the pinned compiler's in-root ld.lld query result", { skip: linuxOnlySkip }, t => {
    const base = tempDir(t, "mom-native-ci-oneapi-linker-"), cxx = path.join(base, "compiler/2026.2/bin/icpx"),
      linkerDir = path.join(path.dirname(cxx), "compiler"), linker = path.join(linkerDir, "ld.lld"),
      target = writeFile(path.join(linkerDir, "lld"), "linker\n", 0o755);
    fs.symlinkSync("lld", linker);
    const query = (stdout, status = 0, stderr = "") => (compiler, args) => {
      assert.equal(compiler, cxx);
      assert.deepEqual(args, [ "-print-prog-name=ld.lld" ]);
      return { status, signal: null, stdout, stderr };
    };
    assert.equal(linuxNativeSdkLldPath(cxx, query(linker + "\n")), linker);
    assertThrowsEach(args => linuxNativeSdkLldPath(cxx, query(...args)), [
      [[ linker + "\n", 1 ], /query failed/ ],
      [[ linker + "\n", 0, "warning\n" ], /query failed/ ],
      [[ "" ], /single absolute.*path/ ],
      [[ "ld.lld\n" ], /single absolute.*path/ ],
      [[ linker + "\nextra\n" ], /single absolute.*path/ ],
    ]);
    fs.chmodSync(target, 0o644);
    assert.throws(() => linuxNativeSdkLldPath(cxx, query(linker + "\n")), /not executable/);
    fs.chmodSync(target, 0o755);
    fs.unlinkSync(linker);
    fs.symlinkSync(writeFile(path.join(base, "outside-lld"), "outside\n", 0o755), linker);
    assert.throws(() => linuxNativeSdkLldPath(cxx, query(linker + "\n")), /within the pinned compiler SDK/);
  });

  test("Linux descriptor input archive rejects missing, redirected, or substituted roots", { skip: linuxOnlySkip }, t => {
    const base = tempDir(t, "mom-native-ci-descriptor-tar-"), incoming = mkdir(path.join(base, "incoming")),
      rootName = "mom-descriptor-input-ci-123456-2", artifact = "native-input-ci-123456-2.tar",
      { archive } = packTarFixture(path.join(incoming, artifact), path.join(base, "source"), rootName, { "receipt.json": "{}\n" }),
      row = { artifact, file: archive, roots: [ rootName ]},
      admitted = auditLinuxNativeSdkDescriptorInputArchive(row, incoming);
    assert.equal(admitted.roots[0], rootName);
    assert.match(admitted.sha256, /^[a-f0-9]{64}$/);
    assert.throws(() => auditLinuxNativeSdkDescriptorInputArchive({ ...row, file: path.join(incoming, "redirect", artifact) }, incoming), /path or root/);
    fs.unlinkSync(archive);
    assert.throws(() => auditLinuxNativeSdkDescriptorInputArchive(row, incoming));
    packTarFixture(archive, path.join(base, "substituted"), "wrong-root", { "receipt.json": "substitute\n" });
    assert.throws(() => auditLinuxNativeSdkDescriptorInputArchive(row, incoming), /unexpected state roots/);
  });

  test("component CI validates the profile and seals only a canonical tar holding its manifest", { skip: linuxOnlySkip }, t => {
    const { componentProfile, sealLinuxComponent } = require("../scripts/ci/linux-application");
    for (const profile of linuxNativeComponentProfiles) { assert.equal(componentProfile({ NATIVE_PROFILE: profile }), profile); }
    assertThrowsEach(profile => componentProfile({ NATIVE_PROFILE: profile }),
      [ "", "cpu", "core,oneapi", "../core" ], /exact Linux Core or GPU factory profile/);

    const runnerTemp = realTemp(t, "mom-native-ci-component-seal-"), paths = { suffix: "ci-123456-2", runnerTemp },
      state = linuxNativeComponentStatePaths(paths, "dpcpp"), base = path.join(runnerTemp, "state");
    packTarFixture(state.archive, base, state.name, { "object.o": "object\n" });
    assert.throws(() => sealLinuxComponent(paths, "dpcpp"), /missing its producer manifest/);

    fs.unlinkSync(state.archive);
    writeFile(path.join(base, state.name, "component.json"), "{}\n");
    packState(state.archive, base, [ state.name ]);
    assert.deepEqual(sealLinuxComponent(paths, "dpcpp"), { bundle_sha256: fileHash(state.archive) });
    assert.throws(() => sealLinuxComponent(paths, "oneapi"), /ENOENT/);

    const alias = path.join(runnerTemp, "alias.tar");
    fs.linkSync(state.archive, alias);
    assert.throws(() => sealLinuxComponent(paths, "dpcpp"), /canonical singly-linked/);
    fs.unlinkSync(alias);
    fs.unlinkSync(state.archive);
    packTarFixture(state.archive, base, "mom-native-linux-component-dpcpp-123456-1", {});
    assert.throws(() => sealLinuxComponent(paths, "dpcpp"), /unexpected state roots/);
  });
});

// Input roots used by assembly with a local descriptor and by the same-run descriptor handoff.
function sdkRoots(at) {
  return {
    images: { handoffRoot: at("images") }, acppSdk: { sdkRoot: at("acpp-sdk") }, acpp: { preparedCheckout: at("acpp-source") },
    dpcpp: { dpcppRoot: at("dpcpp"), cudaRoot: at("cuda") }, hermes: { source: at("hermes-source"), sdkRoot: at("hermes-sdk") },
    openmp: { sdkRoot: at("openmp-sdk") }, zstd: { sdkRoot: at("zstd-sdk") }, opensslSdk: at("openssl-sdk"), ioSdk: at("io-sdk"),
  };
}

test.describe("Linux native component handoffs", () => {
  const componentTest = fixtureTests({ skip: linuxOnlySkip }, t => {
    const { state: { inputRows }} = linuxStage(t, linuxNativeSdkDescriptorStatePaths),
      base = tempDir(t, "mom-native-component-test-"), name = "mom-native-linux-component-dpcpp-ci-123456-2",
      rootPath = path.join(base, name), object = writeFile(path.join(rootPath, "gpu/dpcpp/device-linked.o"), "device graph\n"),
      receipt = writeJson(path.join(rootPath, "gpu/dpcpp/result.json"), { factory: "mom_native_gpu_dpcpp", object }),
      admission = { descriptor: { sha256: "a".repeat(64) }},
      admissionFile = writeJson(path.join(base, "admission.json"), admission),
      archive = base + ".tar", state = { profile: "dpcpp", name, root: rootPath, archive, admissionFile },
      inputArchives = inputRows.map(({ artifact }) => ({ artifact, sha256: sha256(artifact) }));
    writeLinuxNativeComponentManifest(state, admission.descriptor.sha256, fileHash(admissionFile), inputArchives,
      { receipt: path.relative(rootPath, receipt), sha256: fileHash(receipt), object, objectSha256: fileHash(object) });
    t.after(() => fs.rmSync(archive, { force: true }));
    packState(archive, base, [ name ]);
    return { state, admission, inputArchives, receipt, object, archive, members: listState(archive, [ name ]) };
  });

  const auditComponent = f => auditLinuxNativeComponentTree(f.state, f.admission, f.inputArchives, f.members);

  test("uses only the exact Core-plus-five component set in the derived public config", () => {
    const state = {
        ...sdkRoots(name => "/tmp/" + (name === "images" ? "native-images" : name)),
        dpcppStatic: { staticComponent: "/tmp/static-dpcpp" }, llvmSdk: "/tmp/llvm-sdk",
        rocm: { sdkRoot: "/tmp/rocm-comgr-sdk", runtimeOutput: "/tmp/rocm-host/runtime" },
      },
      linker = "/fixtures/intel-compiler-sdk/ld.lld", original = linuxNativeSdkDescriptorConfig(state, oneApiTools, linker),
      gpu = Object.fromEntries(linuxNativeGpuProfiles.map(p => [ p, `/tmp/components/${p}/result.json` ])),
      components = linuxNativeAssemblyComponents("/tmp/components/core/cpu-core.a", gpu),
      derived = linuxNativeAssemblyConfig(original, components);
    assert.deepEqual(derived, { ...original, components });
    assert.deepEqual(original, linuxNativeSdkDescriptorConfig(state, oneApiTools, linker));
    assert.doesNotThrow(() => nativeSdkConfig(derived, root));
    const missing = { ...gpu }, extra = { ...gpu, unknown: "/tmp/unknown.json" };
    delete missing.oneapi;
    assertThrowsEach(set => linuxNativeAssemblyComponents("/tmp/core.a", set), [ missing, extra ], /exact Core and five/);
    assert.throws(() => linuxNativeAssemblyConfig({ ...original, components: {}}, components), /unchanged admitted source SDK descriptor/);
  });

  componentTest("binds each component receipt and regular-file tree to the admitted SDK attempt", f => {
    const admitted = auditComponent(f);
    assert.equal(admitted.manifest.profile, "dpcpp");
    assert.equal(admitted.producer.objectSha256, fileHash(f.object));
    assert.equal(admitted.files.length, 2);
    assertThrowsEach(auditComponent, [
      { ...f, admission: { descriptor: { sha256: "b".repeat(64) }}},
      { ...f, inputArchives: f.inputArchives.map((r, i) => i ? r : { ...r, sha256: "f".repeat(64) }) },
    ], /not bound to this exact SDK descriptor/);
  });

  test("requires exactly the six producer SHA-256 pins", () => {
    const envName = profile => `MOM_NATIVE_LINUX_COMPONENT_${profile.toUpperCase().replaceAll("-", "_")}_SHA256`,
      environment = Object.fromEntries(linuxNativeComponentProfiles.map(p => [ envName(p), "a".repeat(64) ]));
    assert.deepEqual(linuxNativeComponentArchivePins(environment),
      Object.fromEntries(linuxNativeComponentProfiles.map(p => [ p, "a".repeat(64) ])));
    for (const profile of linuxNativeComponentProfiles) {
      const key = envName(profile), missing = { ...environment };
      delete missing[key];
      assertThrowsEach(linuxNativeComponentArchivePins, [ missing, { ...environment, [key]: "A".repeat(64) }], /all six.*external SHA-256 pins/i);
    }
  });

  componentTest("checks the external component archive pin before parsing or extraction", (f, t) => {
    const digest = fileHash(f.archive), admitted = auditLinuxNativeComponentArchive(f.state, f.archive, digest),
      malformed = writeFile(f.archive + ".substituted", "not a tar\n");
    t.after(() => fs.rmSync(malformed, { force: true }));
    assert.equal(admitted.archiveSha256, digest);
    assert.ok(admitted.members.includes(f.state.name + "/component.json"));
    assertThrowsEach(([ file, pin ]) => auditLinuxNativeComponentArchive(f.state, file, pin),
      [[ malformed, digest ], [ f.archive, "0".repeat(64) ], [ f.archive, "not-a-digest" ]], /external SHA-256 pin/i);
  });

  componentTest("rejects missing or extra component members and modified producer objects", f => {
    const objectMember = f.state.name + "/gpu/dpcpp/device-linked.o";
    assertThrowsEach(members => auditComponent({ ...f, members }),
      [ f.members.filter(n => n !== objectMember), [ ...f.members, f.state.name + "/extra" ]], /extra, missing or substituted members/);
    fs.appendFileSync(f.object, "tamper\n");
    assert.throws(() => auditComponent(f), /files changed after the producer handoff/);
  });

  componentTest("rejects a substituted factory receipt even when paths and tar members look valid", f => {
    editJson(f.receipt, r => { r.factory = "mom_native_gpu_acpp_cuda"; });
    assert.throws(() => auditComponent(f));
  });

  test("keeps run-scoped output roots profile-specific and rejects unknown profiles", { skip: linuxOnlySkip }, () => {
    const paths = { suffix: "ci-123456-2", runnerTemp: path.join(os.tmpdir(), "runner-temp") };
    assert.equal(linuxNativeComponentStatePaths(paths, "acpp-cuda").name, "mom-native-linux-component-acpp-cuda-ci-123456-2");
    assert.equal(linuxNativeComponentStatePaths({ ...paths, suffix: "ci" }, "dpcpp").name, "mom-native-linux-component-dpcpp-ci");
    assert.throws(() => linuxNativeComponentStatePaths({ ...paths, suffix: "../x" }, "dpcpp"), /run-scoped plan/);
    assert.throws(() => linuxNativeComponentStatePaths(paths, "dpcpp-extra"), /exact GPU factory profile/);
  });

  test("shrinks each child timeout against one aggregate component deadline", () => {
    const hour = 60 * 60_000, deadline = Date.now() + hour, shrunk = boundedStepMs(deadline, hour, 10 * 60_000, "expired");
    assert.equal(boundedStepMs(deadline, 7000, 0, "expired"), 7000);
    assert.ok(shrunk <= 50 * 60_000 && shrunk > 49 * 60_000);
    assert.throws(() => boundedStepMs(Number.POSITIVE_INFINITY, 7000, 0, "deadline expired"), /deadline expired/);
  });

  testRejections("never gives Core or app compiler setup an unbounded zero timeout",
    reserve => boundedStepMs(Date.now() + reserve + 999, 15 * 60_000, reserve, "deadline expired"),
    () => [ 10 * 60_000, 20 * 60_000 ], /deadline expired/);

  test("partitions then restores the descriptor before rejecting a bad SDK input tar", { skip: process.platform !== "linux" }, t => {
    const runnerTemp = tempDir(t, "mom-native-component-restore-"), suffix = `ci-${Date.now()}-1`,
      env = linuxCiEnv(runnerTemp, suffix, "2"), restoredRoot = env.MOM_NATIVE_LINUX_SDK_DESCRIPTOR_DIR;
    mockEnv(t, env);
    t.after(() => fs.rmSync(restoredRoot, { recursive: true, force: true }));
    const paths = ciPaths(), state = linuxNativeSdkDescriptorStatePaths(paths, paths.env),
      fixtureDisk = fs.statfsSync(runnerTemp, { bigint: true });
    t.mock.method(fs, "statfsSync", () => ({ ...fixtureDisk, bavail: (32n << 30n) / fixtureDisk.bsize }));

    packTarFixture(path.join(state.incoming, path.basename(state.archive)), path.join(runnerTemp, "descriptor-source"),
      state.name, { "sdk.json": "{}\n", "admission.json": "{}\n" });
    for (const row of state.inputRows) { writeFile(path.join(state.incoming, row.artifact), "not a tar\n"); }
    const partitioned = partitionLinuxNativeDownloads(paths);
    assert.equal(fs.existsSync(state.downloads), false);
    assert.deepEqual(fs.readdirSync(state.incoming).sort(), state.inputRows.map(r => r.artifact).sort());
    assert.ok(fs.lstatSync(partitioned.descriptor.archive).isFile());
    assert.throws(() => restoreLinuxNativeDescriptorHandoff(partitioned.descriptor, paths, []), /Native CI tar list failed/);
    assert.ok(fs.lstatSync(path.join(restoredRoot, "sdk.json")).isFile());
  });
});

test.describe("Linux native application producer handoff", () => {
  function lineageFixture(t) {
    const base = tempDir(t, "mom-native-ci-application-"), suffix = "ci-123456-2", runRoot = id => `/tmp/mom-native-${id}-${suffix}`,
      rootPath = mkdir(path.join(base, "descriptor")), incoming = mkdir(path.join(base, "incoming"));

    const hostSdkName = "mom-native-rocm-host-sdk-" + suffix, rocmSourceRoot = path.join(base, "rocm-source"),
      hostSdkRoot = path.join(rocmSourceRoot, hostSdkName), runtimeOutput = path.join(hostSdkRoot, "runtime"),
      rocmLicenseRel = "source/rocr/libhsakmt/LICENSE.md",
      rocmSourceLicense = writeFile(path.join(runtimeOutput, rocmLicenseRel), "fixture hsakmt license\n"),
      rocrArchive = writeFile(path.join(runtimeOutput, "source-rocr.tar"), "fixture rocr source archive\n"),
      hostSdkTar = path.join(base, `native-linux-rocm-host-sdk-${suffix}.tar`),
      rocmOrigins = {
        drm: { path: "/libdrm/sdk/lib/libdrm.a", sha256: "a".repeat(64), package: "libdrm", architecture: "amd64", version: "2.4.1-1", status: "source" },
        drmAmdgpu: { path: "/libdrm/sdk/lib/libdrm_amdgpu.a", sha256: "b".repeat(64), package: "libdrm", architecture: "amd64", version: "2.4.1-1", status: "source" },
        elf: { path: "/sysroot/root/usr/lib/x86_64-linux-gnu/libelf.a", sha256: "c".repeat(64), package: "libelf-dev", architecture: "amd64", version: "0.1-1", status: "sysroot" },
        numa: { path: "/sysroot/root/usr/lib/x86_64-linux-gnu/libnuma.a", sha256: "d".repeat(64), package: "libnuma-dev", architecture: "amd64", version: "2.0.1-1", status: "sysroot" },
      },
      stagedBase = runRoot("rocm-sdk") + "/sdk/lib/",
      rocmRecord = {
        osOrigins: rocmOrigins,
        stagedDependencies: Object.fromEntries(Object.entries(rocmOrigins).map(([ k, v ]) => [ k, { ...v, staged: `${stagedBase}${k}.a`, stagedSha256: v.sha256 }])),
        sources: { files: { [rocmLicenseRel]: fileHash(rocmSourceLicense) }},
        sourceArchives: { rocr: fileBinding(rocrArchive) },
        pins: { rocr: "1".repeat(40) },
      },
      rocmResultFile = writeJson(path.join(runtimeOutput, "result.json"), rocmRecord),
      rocmPackages = rocmHostNoticeRows(rocmRecord).map(row => {
        const file = `licenses/${row.package}/copyright`, copyrightFile = writeFile(path.join(hostSdkRoot, file), `fixture package terms ${row.package}\n`);
        return { ...row, file, sha256: fileHash(copyrightFile), bytes: fs.statSync(copyrightFile).size };
      });
    writeJson(path.join(hostSdkRoot, "rocm-notice-sources.json"), {
      format: "mom-linux-rocm-notice-sources-v1", completeNativeNotices: false,
      runtimeReceipt: { file: "runtime/result.json", sha256: fileHash(rocmResultFile) }, packages: rocmPackages,
      sourceLicense: {
        component: "hsakmt-staticdrm", file: "runtime/" + rocmLicenseRel,
        sha256: rocmRecord.sources.files[rocmLicenseRel], bytes: fs.statSync(rocmSourceLicense).size,
        sourceArchive: { name: "rocr", sha256: rocmRecord.sourceArchives.rocr.sha256 }, revision: rocmRecord.pins.rocr,
      },
    }, true);
    packState(hostSdkTar, rocmSourceRoot, [ hostSdkName ]);

    const twoMembers = [ "", "/cuda-images.inc", "/cuda-images.inc.json", "/result.json", "/notice-sources", "/notice-sources/manifest.json",
        ...[ "cuda-cudart-12.6-copyright.txt", "cuda-minimal-build-12.6-copyright.txt", "cuda-nvml-dev-12.6-copyright.txt",
          "nvrtc-12.6-LICENSE.txt", "nvrtc-13.3-LICENSE.txt", "nvptxcompiler-13.3-LICENSE.txt", "cutlass-4.6.1-LICENSE.txt" ].map(n => "/notice-sources/" + n) ]
        .map(s => "mom-input-two" + s),
      rocmArtifact = path.basename(hostSdkTar), rocmInput = path.join(incoming, rocmArtifact),
      inputRows = [
        { artifact: "native-input-one.tar", file: writeFile(path.join(incoming, "native-input-one.tar"), "same-run-one\n"), roots: [ "mom-input-one" ]},
        { artifact: "native-input-two.tar", file: writeFile(path.join(incoming, "native-input-two.tar"), "same-run-two\n"), roots: [ "mom-input-two" ], expectedMembers: twoMembers },
        { artifact: rocmArtifact, file: rocmInput, roots: [ hostSdkName ], recordMembers: true },
      ];
    fs.copyFileSync(hostSdkTar, rocmInput);

    const state = {
        suffix, root: rootPath, name: "mom-native-linux-sdk-descriptor-" + suffix,
        sdkFile: path.join(rootPath, "sdk.json"), admissionFile: path.join(rootPath, "admission.json"), incoming, inputRows,
        runnerTemp: base, downloads: path.join(base, "downloads"), llvmSdk: runRoot("llvm"),
        ...sdkRoots(runRoot),
        dpcppStatic: { staticComponent: path.join(runRoot("linux-dpcpp-static"), "static-dpcpp-sdk.component") },
        rocm: { sdkRoot: runRoot("rocm-comgr-sdk"), hostSdkName, hostSdkRoot, hostSdkTar, runtimeOutput },
      },
      tools = { cc: "/tools/icx", cxx: "/tools/icpx" },
      linker = writeFile(path.join(base, "intel-compiler-fixture/ld.lld"), "#!/bin/sh\nexit 0\n", 0o755);
    writeJson(state.sdkFile, linuxNativeSdkDescriptorConfig(state, tools, linker), true);

    const inputArchives = inputRows.map(row => ({
        artifact: row.artifact, bytes: fs.statSync(row.file).size, expandedBytes: fs.statSync(row.file).size,
        sha256: fileHash(row.file), roots: row.roots,
        ...(row.expectedMembers ? { members: row.expectedMembers.slice().sort() } : {}),
        ...(row.recordMembers ? { members: listState(row.file, row.roots).map(n => n.replace(/\/$/, "")).sort() } : {}),
      })),
      expandedInputBytes = inputArchives.reduce((sum, r) => sum + r.expandedBytes, 0), reserve = 4 * 1024 ** 3,
      selectedLinkFiles = fileHashes([ linker ]);
    writeJson(state.admissionFile, {
      format: "mom-native-linux-sdk-descriptor-v1",
      descriptor: binding(state.sdkFile),
      inputArchives, profiles: [ "acpp-cuda", "acpp-hip", "dpcpp", "dpcpp-opencl", "oneapi" ],
      diskPreflight: { expandedInputBytes, buildReserveBytes: reserve, requiredTempBytes: expandedInputBytes + reserve,
        availableTempBytes: expandedInputBytes + reserve, availableRunnerTempBytes: reserve },
      rocmNoticeSources: linuxNativeSdkRocmNoticeSources(state, inputArchives),
      selectedLinkInputs: { files: selectedLinkFiles, sha256: sha256(JSON.stringify(selectedLinkFiles)) },
      buildOnly: true, compiled: false, executed: false, publicationQualified: false,
    }, true);
    return { state, tools, linker, rocmInput };
  }

  const auditLineage = f => auditLinuxNativeSdkDescriptorLineage(f.state, f.tools, f.linker);
  const auditApplication = (f, configHash = fileHash(f.state.sdkFile)) =>
    auditLinuxNativeApplicationEntrypoint(f.state, f.output, configHash);
  const rejectLineage = (cases, pattern) => t => assertFixtureRejections(() => lineageFixture(t), cases, auditLineage, pattern);
  const rejectApplication = cases => t => assertFixtureRejections(() => applicationOutputFixture(t), cases, auditApplication);

  function applicationOutputFixture(t) {
    const { state } = lineageFixture(t), marker = tempDir(t, "mom-native-ci-app-audit-"),
      name = "mom-native-linux-application-" + path.basename(marker), rootPath = mkdir(path.join(os.tmpdir(), name)),
      output = { name, root: rootPath, configFile: path.join(state.runnerTemp, `native-linux-assembly-config-${state.suffix}.json`) },
      binary = writeFile(path.join(rootPath, "mom"), elfExecutable(64), 0o755),
      artifact = fileBinding(binary),
      producer = { binary, sha256: artifact.sha256, bytes: artifact.bytes, configHash: fileHash(state.sdkFile), buildOnly: true,
        publicationQualified: false, application: { application: true, entrypoint: "mom.js", buildOnly: true }},
      producerFile = writeJson(path.join(rootPath, "result.json"), producer),
      entrypoint = { version: 1, target: "linux", configFile: state.sdkFile, configHash: producer.configHash,
        source: binding(binary), artifact, recipe: { version: 1 }, ...producerBinding(producerFile),
        buildOnly: true, publicationQualified: false },
      entrypointFile = writeJson(path.join(rootPath, "entrypoint.json"), entrypoint);
    t.after(() => fs.rmSync(rootPath, { recursive: true, force: true }));
    return { state, output, binary, producerFile, entrypointFile, producer, entrypoint };
  }

  test("measures tar-expanded bytes and requires room for expansion plus build reserve", { skip: process.platform !== "linux" }, t => {
    const base = tempDir(t, "mom-native-ci-tar-size-"), name = "mom-native-input-ci-123456-2",
      { archive } = packTarFixture(path.join(base, "input.tar"), path.join(base, "source"), name,
        { "small.bin": Buffer.alloc(11), "larger.bin": Buffer.alloc(37) });
    assert.equal(tarExpandedBytes(archive, listState(archive, [ name ]).length), 48);
    const reserve = 4 * 1024 ** 3;
    assert.equal(linuxNativeSdkDiskPreflight(48, 48 + reserve, reserve).requiredTempBytes, 48 + reserve);
    assert.throws(() => linuxNativeSdkDiskPreflight(48, 47 + reserve, reserve), /Insufficient disk/);
    assert.throws(() => linuxNativeSdkDiskPreflight(48, 48 + reserve, reserve - 1), /Insufficient disk/);
  });

  test("binds the exact descriptor, input tar hashes and preserved logical roots", { skip: linuxOnlySkip }, t => {
    const f = lineageFixture(t), admitted = auditLineage(f), { state } = f;
    assert.equal(admitted.config.sdkSources.cudaImages, "/tmp/mom-native-images-ci-123456-2/cuda-images.inc");
    assert.equal(admitted.inputArchives.length, 3);
    assert.equal(admitted.config.sdk.dpcppComponent, state.dpcppStatic.staticComponent);
    assert.equal(admitted.rocmNoticeSources.completeNativeNotices, false);
    assert.deepEqual(admitted.rocmNoticeSources.packages.map(r => r.package), [ "libdrm-dev", "libelf-dev", "libnuma-dev" ]);
    assert.deepEqual(admitted.rocmNoticeSources.packages.map(r => r.version), [ "2.4.1-1", "0.1-1", "2.0.1-1" ]);
    assert.equal(admitted.rocmNoticeSources.sourceLicense.sha256, fileHash(path.join(state.rocm.runtimeOutput, "source/rocr/libhsakmt/LICENSE.md")));

    const descriptorAdmission = readJson(state.admissionFile),
      rocmArchive = descriptorAdmission.inputArchives.find(r => r.artifact === path.basename(state.rocm.hostSdkTar));
    assert.ok(rocmArchive?.members.includes(state.rocm.hostSdkName + "/rocm-notice-sources.json"));
    assert.ok(rocmArchive?.members.includes(state.rocm.hostSdkName + "/licenses/libnuma-dev/copyright"));

    fs.appendFileSync(state.inputRows[0].file, "substitute\n");
    assert.throws(() => auditLineage(f), /input differs/);
  });

  test("rejects selected linker replacement or malformed descriptor link-input admission", { skip: linuxOnlySkip }, rejectLineage([
    f => writeFile(f.linker, "#!/bin/sh\nexit 1\n"),
    f => editJson(f.state.admissionFile, a => { a.selectedLinkInputs.sha256 = "z".repeat(64); }),
    f => editJson(f.state.admissionFile, a => {
      delete a.selectedLinkInputs.files[f.linker];
      a.selectedLinkInputs.sha256 = sha256(JSON.stringify(a.selectedLinkInputs.files));
    }),
  ], /selected linker differs from descriptor admission/));

  test("rejects missing or modified ROCm package and source license bodies", { skip: linuxOnlySkip }, t => {
    const notice = f => auditRocmHostNoticeSources(f.state.rocm), tamper = file => fs.appendFileSync(file, "tampered\n");
    for (const [ file, change, audit, pattern ] of [
      [ "licenses/libnuma-dev/copyright", fs.unlinkSync, notice, /ROCm package copyright body/ ],
      [ "licenses/libdrm-dev/copyright", tamper, auditLineage, /ROCm package copyright body/ ],
      [ "runtime/source/rocr/libhsakmt/LICENSE.md", tamper, notice, /ROCm hsakmt license body/ ],
    ]) {
      const f = lineageFixture(t);
      change(path.join(f.state.rocm.hostSdkRoot, file));
      assert.throws(() => audit(f), pattern, file);
    }
  });

  test("rejects ROCm package versions that no longer match the captured package-origin receipt", { skip: linuxOnlySkip }, t => {
    const { state } = lineageFixture(t);
    editJson(path.join(state.rocm.runtimeOutput, "result.json"), r => { r.osOrigins.numa.version = "2.0.1-2"; });
    assert.throws(() => auditRocmHostNoticeSources(state.rocm), /ROCm static archive origin/);
  });

  test("refuses a missing ROCm tar or altered descriptor copyright lineage", { skip: linuxOnlySkip }, rejectLineage([
    [ f => fs.unlinkSync(f.rocmInput), /missing, stale or substituted/ ],
    [ f => fs.appendFileSync(f.rocmInput, "changed tar bytes\n"), /input differs/ ],
    [ f => editJson(f.state.admissionFile, a => { a.rocmNoticeSources.packages[0].sha256 = "0".repeat(64); }), /Same-run package copyright\/source-license lineage/ ],
  ]));

  test("refuses missing, extra or stale descriptor inputs", { skip: linuxOnlySkip }, rejectLineage([
    [ f => fs.unlinkSync(f.state.inputRows[0].file), undefined ],
    [ f => writeFile(path.join(f.state.incoming, "unexpected.tar"), "extra\n"), /missing, stale or substituted/ ],
    [ f => fs.appendFileSync(f.state.sdkFile, " "), /descriptor/ ],
    [ f => editJson(f.state.admissionFile, a => { a.profiles = [ a.profiles.join(",") ]; }), /exact admitted same-run SDK descriptor/ ],
    [ f => editJson(f.state.admissionFile, a => { a.diskPreflight.availableTempBytes = "unknown"; }), /disk preflight differs/ ],
    [ f => editJson(f.state.admissionFile, a => { a.diskPreflight.requiredTempBytes++; }), /disk preflight differs/ ],
  ]));

  const nowMs = Date.UTC(2026, 10, 7, 12), deadlineAfter = ms => String(Math.floor((nowMs + ms) / 1000));
  function applicationBuildFixture(t) {
    const { state } = lineageFixture(t), paths = linuxNativeApplicationStatePaths({ suffix: state.suffix, runnerTemp: state.runnerTemp });
    return { state, paths, plan: (epoch, output = paths) => linuxNativeApplicationBuildCommand(state, output, epoch, nowMs) };
  }

  test("uses one exact public build-only frontdoor and a fresh nonoverlapping output", { skip: linuxOnlySkip }, t => {
    const { state, paths, plan } = applicationBuildFixture(t), epoch = deadlineAfter(55 * 60_000);
    const name = "mom-native-linux-application-ci-123456-2";
    assert.deepEqual(paths, { name, root: path.join("/tmp", name), configFile: path.join(state.runnerTemp, "native-linux-assembly-config-ci-123456-2.json") });
    assert.deepEqual(plan(epoch), { script: "scripts/build-release.js", args: [ "--native", state.sdkFile, paths.root ], timeoutMs: 50 * 60_000 });
    assert.throws(() => plan(epoch, { ...paths, root: "/tmp/mom-input-one" }), /outside every admitted SDK input/);
  });

  test("application build keeps the merged stage log and copies the linker log head only on failure", { skip: linuxOnlySkip }, async t => {
    const { runApplicationBuild } = require("../scripts/ci/linux-application"),
      runnerTemp = realTemp(t, "mom-native-ci-app-build-"), suffix = `ci-${Date.now()}${process.pid}-1`,
      linkRoot = path.join("/tmp", "mom-native-linux-application-" + suffix), linkLog = path.join(linkRoot, "application/link.log"),
      env = { ...process.env, MOM_NATIVE_CI_SUFFIX: suffix, RUNNER_TEMP: runnerTemp },
      diagnostics = path.join(runnerTemp, `native-linux-application-diagnostics-${suffix}.log`),
      linkDiagnostics = path.join(runnerTemp, `native-linux-application-link-diagnostics-${suffix}.log`),
      stage = status => [ process.execPath, "-e", `process.stdout.write("stage out\\n"); process.stderr.write("stage err\\n"); process.exitCode = ${status};` ];
    t.after(() => fs.rmSync(linkRoot, { recursive: true, force: true }));
    writeFile(linkLog, Buffer.alloc((16 << 20) + 5, 0x61));
    assert.equal(await runApplicationBuild(env, stage(0)), 0);
    assert.equal(fs.readFileSync(diagnostics, "utf8"), "stage out\nstage err\n");
    assert.equal(fs.existsSync(linkDiagnostics), false);
    assert.equal(await runApplicationBuild(env, stage(3)), 3);
    assert.equal(fs.statSync(linkDiagnostics).size, 16 << 20);
    fs.rmSync(linkDiagnostics);
    fs.renameSync(linkLog, linkLog + ".target");
    fs.symlinkSync(linkLog + ".target", linkLog);
    assert.equal(await runApplicationBuild(env, stage(1)), 1);
    assert.equal(fs.existsSync(linkDiagnostics), false);
    await assert.rejects(runApplicationBuild({ ...env, MOM_NATIVE_CI_SUFFIX: "0/1" }, stage(0)), /MOM_NATIVE_CI_SUFFIX/);
  });

  test("caps public build timeout at the remaining aggregate job deadline", { skip: linuxOnlySkip }, t => {
    assert.equal(applicationBuildFixture(t).plan(deadlineAfter(8 * 60_000)).timeoutMs, 8 * 60_000);
  });

  test("rejects expired or malformed aggregate application deadlines", { skip: linuxOnlySkip }, t => {
    assertThrowsEach(applicationBuildFixture(t).plan, [
      [ "not-an-epoch", /valid job-start deadline/ ],
      [ deadlineAfter(5 * 60_000 - 1), /Less than five minutes/ ],
    ]);
  });

  test("admits the maintained unpacked entrypoint bound to the exact Linux producer and descriptor", { skip: linuxOnlySkip }, t => {
    const f = applicationOutputFixture(t), admitted = auditApplication(f);
    assertProps(admitted, { binary: f.binary, binaryHash: fileHash(f.binary), producerFile: f.producerFile, entrypointFile: f.entrypointFile });
  });

  test("rejects missing, substituted, or noncanonical application entrypoints", { skip: linuxOnlySkip }, rejectApplication([
    [ f => fs.unlinkSync(f.entrypointFile), undefined ],
    [ f => writeFile(f.entrypointFile, "{}\n"), /entrypoint/ ],
    [ f => writeJson(f.entrypointFile, { ...f.entrypoint, source: { ...f.entrypoint.source, path: f.output.root + ".unpacked/mom" }}), undefined ],
    [ f => { f.output = { ...f.output, root: path.join(f.output.root, "nested") }; }, /canonical directory/ ],
  ]));

  test("rejects wrong descriptor and artifact bindings in the release entrypoint", { skip: linuxOnlySkip }, t => {
    const f = applicationOutputFixture(t), configHash = fileHash(f.state.sdkFile),
      aliasConfig = path.join(f.state.root, "same-bytes-different-path.json");
    fs.copyFileSync(f.state.sdkFile, aliasConfig);
    for (const [ patch, pattern ] of [
      [{ configHash: "0".repeat(64) }, /Native provenance hash differs: descriptor/ ],
      [{ configFile: aliasConfig }, /Native application receipt/ ],
      [{ artifact: { ...f.entrypoint.artifact, path: f.producerFile }}, /Native entrypoint receipt/ ],
    ]) {
      writeJson(f.entrypointFile, { ...f.entrypoint, ...patch });
      assert.throws(() => auditApplication(f, configHash), pattern);
    }
  });

  test("rejects producer receipt, executable, and component hash drift", { skip: linuxOnlySkip }, rejectApplication([
    [ f => fs.appendFileSync(f.producerFile, " "), /Native provenance hash differs: producer receipt/ ],
    [ f => fs.appendFileSync(f.binary, "changed\n"), /entrypoint receipt hash\/size/ ],
    [ f => writeJson(f.entrypointFile, { ...f.entrypoint,
      componentHashes: { ...f.entrypoint.componentHashes, [f.state.sdkFile]: fileHash(f.state.sdkFile) }}), /Native release entrypoint/ ],
    [ f => {
      writeJson(f.producerFile, { ...f.producer, application: { ...f.producer.application, application: false }});
      writeJson(f.entrypointFile, { ...f.entrypoint, ...producerBinding(f.producerFile) });
    }, /Native application receipt/ ],
  ]));
});

// Deadlines are minutes from the same job start, including when a later stage runs against that clock.
// A string in the deadline column is a deliberately malformed epoch.
function budgetTest(name, calculate, rows) {
  test(name, () => {
    const core = calculate === windowsNativeCoreDeadlineBudget, now = Date.UTC(2026, 10, core ? 7 : 8, 12);
    for (const [ phase, minutes, expected, elapsed = 0 ] of rows) {
      const epoch = typeof minutes === "string" ? minutes : String(now / 1000 + minutes * 60),
        budget = () => calculate(epoch, phase, now + elapsed * 60_000), label = phase + " at " + epoch;
      if (expected instanceof RegExp) { assert.throws(budget, expected, label); continue; }
      const split = core && phase === "package", result = { timeoutMs: expected * 60_000, remainingMs: (minutes - elapsed) * 60_000 };
      if (core) { Object.assign(result, { createTimeoutMs: split ? 300_000 : 0, listingTimeoutMs: split ? 120_000 : 0 }); }
      assert.deepEqual(budget(), result, label);
    }
  });
}

test.describe("Windows native Core CI handoff", () => {
  function fixture(t) {
    const base = realTemp(t, "mom-native-ci-win-core-"), runnerTemp = mkdir(path.join(base, "runner-temp")),
      environment = { RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: "ci-654321-3" },
      state = windowsNativeCoreStatePaths(environment, "win32"), tools = path.join(base, "tools");
    mkdir(state.workRoot);
    const toolPaths = Object.fromEntries([
      [ "MOM_NATIVE_WINDOWS_CORE_NODE_GYP", "node-gyp.js" ], [ "MOM_NATIVE_WINDOWS_CORE_MSBUILD", "MSBuild.exe" ],
      [ "MOM_NATIVE_WINDOWS_CORE_DUMPBIN", "dumpbin.exe" ], [ "MOM_NATIVE_WINDOWS_CORE_PYTHON", "python.exe" ],
      [ "MOM_NATIVE_WINDOWS_CORE_COMPILER", "icx-cl.exe" ],
    ].map(([ key, name ]) => [ key, writeFile(path.join(tools, name), "fixture tool\n") ]));
    const headers = Object.values(writeFiles(state.include, [ "uv.h", "uv/win.h" ], "#pragma once\n"));
    return { base, state, headers, environment: { ...environment, ...toolPaths }};
  }
  function seedCoreOutput(f) {
    const coreFile = writeFile(path.join(f.state.output, "cpu-core.lib"), "!<arch>\n"), archive = fileBinding(coreFile),
      receipt = {
        version: 1, target: "win32", gpu: true, portable: true, compiler: { version: "2026.2.0", target: "x86_64-pc-windows-msvc" },
        objectSha256: archive.sha256, objects: [ coreFile ],
        archive: { ...archive, coffTableCount: 1, machineCount: 1, x64MachineCount: 1, stubs: false },
        sourceState: nativeSourceInputs(root, "cpu"), headerHashes: fileHashes(f.headers),
        buildOnly: true, executed: false, publicationQualified: false,
      },
      receiptFile = writeJson(path.join(f.state.output, "inputs.json"), receipt);
    return { digest: archive.sha256, receipt, receiptFile };
  }

  test("derives isolated work-root paths and rejects malformed suffixes", t => {
    const f = fixture(t), next = windowsNativeCoreStatePaths({ ...f.environment, MOM_NATIVE_CI_SUFFIX: "ci-654321-4" }, "win32");
    assert.equal(f.state.suffix, "ci-654321-3");
    assert.equal(path.basename(f.state.archive), "native-windows-core-ci-654321-3.tar");
    assert.equal(path.basename(f.state.bundle), "native-windows-core-ci-654321-3");
    assert.notEqual(f.state.archive, next.archive);
    assert.throws(() => windowsNativeCoreStatePaths(f.environment, "linux"), /Windows runner/);
    assert.throws(() => windowsNativeCoreStatePaths({ ...f.environment, MOM_NATIVE_CI_SUFFIX: "../654321" }, "win32"), /MOM_NATIVE_CI_SUFFIX/);
  });

  test("requires explicit Intel/MSBuild/Python/Node-gyp tool paths and rejects hostile build flags", t => {
    const f = fixture(t), descriptor = windowsNativeCoreDescriptor(f.state, f.environment);
    assertProps(descriptor, { compiler: f.environment.MOM_NATIVE_WINDOWS_CORE_COMPILER, libuvInclude: f.state.include });
    assertThrowsEach(patch => windowsNativeCoreDescriptor(f.state, { ...f.environment, ...patch }), [
      [{ MOM_NATIVE_WINDOWS_CORE_NODE_GYP: "node-gyp.js" }, /nodeGyp/ ],
      [{ MOM_NATIVE_WINDOWS_CORE_COMPILER: writeFile(path.join(f.base, "cl.exe"), "compiler\n") }, /Intel icx-cl/ ],
      [{ CL: "/O3" }, /inherited CL/ ],
      [{ MOM_NATIVE_WINDOWS_CORE_PYTHON: path.join(f.base, "missing-python.exe") }, /python/ ],
    ]);
  });

  test("admits only a source-current portable x64 producer receipt and exact libuv headers", t => {
    const f = fixture(t), { digest, receipt, receiptFile } = seedCoreOutput(f),
      admitted = auditWindowsNativeCoreOutput(f.state);
    assertProps(admitted, { archiveSha256: digest, receiptSha256: fileHash(receiptFile) });
    writeJson(receiptFile, { ...receipt, target: "linux" });
    assert.throws(() => auditWindowsNativeCoreOutput(f.state), /portable x64 consumer contract/);
    writeJson(receiptFile, receipt);
    writeFile(f.headers[1], "changed\n");
    assert.throws(() => auditWindowsNativeCoreOutput(f.state), /header input changed/);
  });

  budgetTest("caps Windows Core child work to the aggregate job deadline and preserves handoff time", windowsNativeCoreDeadlineBudget, [
    [ "fetch", 55, 20 ], [ "fetch", 20, 4 ], [ "build", 18, 11 ], [ "package", 7, 7 ],
    [ "fetch", 16, /Insufficient aggregate job time remains before fetching/ ],
    [ "build", 11, /Insufficient aggregate job time remains before the Windows Core producer/ ],
    [ "package", 6 + 59 / 60, /Insufficient aggregate job time remains for the Windows Core handoff/ ],
  ]);

  budgetTest("rejects malformed, expired, and unbounded Windows Core deadlines", windowsNativeCoreDeadlineBudget, [
    [ "fetch", "not-an-epoch", /valid bounded job-start deadline/ ], [ "fetch", -1 / 60, /expired or exceeds/ ],
    [ "build", 61, /expired or exceeds/ ], [ "build", 20, 13 ],
  ]);

  test("preserves the public producer receipt in the exact three-file tar", { skip: process.platform !== "win32" }, t => {
    const f = fixture(t), { digest, receiptFile } = seedCoreOutput(f),
      originalReceiptSha = fileHash(receiptFile), report = packWindowsNativeCoreHandoff(f.state, "a".repeat(64), ioPins.libuv.sha256);
    assertProps(report, { core_sha256: digest, receipt_sha256: originalReceiptSha, handoff_sha256: fileHash(path.join(f.state.bundle, "handoff.json")) });
    assert.deepEqual(fs.readdirSync(f.state.bundle).sort(), [ "cpu-core.lib", "handoff.json", "inputs.json" ]);
    assert.equal(fileHash(path.join(f.state.bundle, "inputs.json")), originalReceiptSha);
  });
});

test.describe("Windows host-SDK source/composition CI", () => {
  test("source-only CI import does not require runtime qualification or hash vectors", () => {
    assertImportExcludes("scripts/run-native-ci.js", [ "./check-native-release", "./build-native-windows-core", "./build-native-windows-controller" ]);
  });

  test("derives fresh same-runner paths and rejects mismatched build context", t => {
    const runnerTemp = realTemp(t, "mom-native-ci-win-host-sdk-"), suffix = "ci-987654321-2",
      workRoot = path.join(runnerTemp, "mom-native-windows-host-sdk-" + suffix), outputName = "native-windows-host-sdk-" + suffix,
      environment = {
        RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2",
        MOM_NATIVE_WINDOWS_HOST_SDK_WORK_ROOT: workRoot, MOM_NATIVE_WINDOWS_HOST_SDK_ARCHIVE_DIR: path.join(workRoot, "archives"),
        MOM_NATIVE_WINDOWS_HOST_SDK_OUTPUT_DIR: path.join(workRoot, outputName),
        MOM_NATIVE_WINDOWS_HOST_SDK_METADATA_TAR: path.join(runnerTemp, outputName + "-metadata.tar"),
        MOM_NATIVE_WINDOWS_HOST_SDK_DEADLINE_EPOCH: "1790000000",
      },
      state = windowsHostSdkStatePaths(environment, "linux", "x64");
    assertProps(state, { suffix, archiveRoot: environment.MOM_NATIVE_WINDOWS_HOST_SDK_ARCHIVE_DIR, sdkOutput: environment.MOM_NATIVE_WINDOWS_HOST_SDK_OUTPUT_DIR });
    assert.equal(path.basename(state.metadataTar), outputName + "-metadata.tar");
    assertThrowsEach(([ env, plat, arch ]) => windowsHostSdkStatePaths(env, plat, arch), [
      [[{ ...environment, MOM_NATIVE_WINDOWS_HOST_SDK_OUTPUT_DIR: path.join(workRoot, "ambient") }, "linux", "x64" ], /paths, job envelope/ ],
      [[ environment, "win32", "x64" ], /Linux x64 runner/ ],
      [[ environment, "linux", "arm64" ], /Linux x64 runner/ ],
      [[{ ...environment, MOM_BUILD_JOBS: "3" }, "linux", "x64" ], /MOM_BUILD_JOBS set to 2 or 4/ ],
    ]);
  });

  budgetTest("caps fetch, offline composition, and metadata packaging to the job deadline", windowsHostSdkDeadlineBudget, [
    [ "fetch", 40, 20 ], [ "compose", 20, 16 ], [ "package", 5, 4 ], [ "compose", 12, /Insufficient job time remains/ ],
    [ "fetch", 61, /expired or exceeds/ ], [ "fetch", "bad", /bounded job-start deadline/ ],
  ]);

  test("metadata artifact names only receipts and never contains vendor SDK payload", () => {
    const lock = windowsHostSdkCatalog(), state = { outputName: "native-windows-host-sdk-123456-1" },
      members = windowsHostSdkPackageMembers(state);
    assert.equal(Object.keys(lock.packages).length + Object.keys(lock.cabinets).length, 42);
    assert.deepEqual(members.map(n => n.slice(state.outputName.length + 1)),
      [ "sdk.json", "vfs-overlay.json", "files.json", "result.json", "source-fetch.json", "source-lock.json", "handoff.json" ]);
    assert.equal(members.some(n => /(?:^|\/)sdk\//.test(n)), false);
  });
});

const llvmComposerInput = (windowsSdkRoot, hermesRoot, tools) => ({
  windowsSdkRoot, windowsSdkPins: { resultSha256: "a".repeat(64), descriptorSha256: "b".repeat(64),
    filesSha256: "c".repeat(64), overlaySha256: "d".repeat(64) },
  hermesRoot, hermesExpectation: { kind: "hermes", handoffSha256: "e".repeat(64) }, tools,
});

test.describe("Windows LLVM descriptor composition", () => {
  const baseComposerInput = (clangName = "clang-cl") => llvmComposerInput("/not-opened", "/not-opened", {
    clangCl: { path: "/not-opened/" + clangName, sha256: "a".repeat(64) },
    lldLink: { path: "/not-opened/lld-link", sha256: "b".repeat(64) },
    llvmNm: { path: "/not-opened/llvm-nm", sha256: "c".repeat(64) }, clangResourceInclude: "/not-opened/resource",
  });
  const localInput = input => ({ ...input, hermesExpectation: {
    kind: "hermes", localBuildId: "12345678-1234-4234-9234-123456789abc", handoffSha256: "e".repeat(64),
  }});

  test("keeps caller library policy ordered and rejects malformed or duplicated basenames", () => {
    const policy = { msvcLibraries: [ "libcmt.lib", "libircmt.lib" ], ucrtLibraries: [ "libucrt.lib" ], importLibraries: [ "kernel32.lib" ]};
    assert.deepEqual(validateWindowsLlvmLibraryPolicy(policy), policy);
    assert.throws(() => validateWindowsLlvmLibraryPolicy({ ...policy, importLibraries: [ "kernel32.lib", "KERNEL32.LIB" ]}), /duplicate/i);
    assert.throws(() => validateWindowsLlvmLibraryPolicy({ ...policy, msvcLibraries: [ "../libcmt.lib" ]}), /Unsafe|unsafe/);
    const invalid = { ...baseComposerInput(), libraryPolicy: { ...policy, msvcLibraries: [ "bad?.lib" ]}};
    assert.throws(() => composeWindowsLlvmSdkDescriptor(invalid), /Unsafe|unsafe/);
    assert.throws(() => composeLocalWindowsLlvmSdkDescriptor(localInput(invalid)), /Unsafe|unsafe/);
  });

  test("local and CI descriptor entrypoints cannot substitute transport identities", () => {
    const input = baseComposerInput("icx");
    assert.throws(() => composeWindowsLlvmSdkDescriptor(localInput(input)), /explicit source pins/);
    assert.throws(() => composeLocalWindowsLlvmSdkDescriptor(input), /explicit source pins/);
  });

  test("hashes the explicit LLVM tool files and only accepts a declared sibling alias", t => {
    const dir = tempDir(t, "mom-native-win-llvm-tools-"), bytes = Buffer.from("pinned LLVM tool\n"),
      digest = sha256(bytes), tool = writeFile(path.join(dir, "llvm-nm"), bytes);
    assert.deepEqual(auditWindowsLlvmToolFile({ path: tool, sha256: digest }, "llvmNm"),
      { path: tool, resolvedPath: tool, bytes: bytes.length, sha256: digest });
    assert.throws(() => auditWindowsLlvmToolFile({ path: tool, sha256: "0".repeat(64) }, "llvmNm"), /bytes or canonical path/);
    if (process.platform !== "win32") {
      const alias = path.join(dir, "lld-link");
      fs.symlinkSync("llvm-nm", alias);
      assert.equal(auditWindowsLlvmToolFile({ path: alias, sha256: digest, linkTarget: "llvm-nm" }, "lldLink").resolvedPath, tool);
      assert.throws(() => auditWindowsLlvmToolFile({ path: alias, sha256: digest, linkTarget: "../llvm-nm" }, "lldLink"), /alias differs/);
    }
  });

  test("maps selected SDK libraries by case-insensitive path without losing caller order", t => {
    const sdk = mkdir(path.join(tempDir(t, "mom-native-win-llvm-libs-"), "sdk")), files = new Map(),
      make = (relative, text, name) => {
        const bytes = Buffer.from("!<arch>\n" + text), full = writeFile(path.join(sdk, ...relative.split("/")), bytes), digest = sha256(bytes),
          row = { path: relative, bytes: bytes.length, sha256: digest,
            origins: [{ package: "sdk-test", packageSha256: "a".repeat(64), member: "Package/" + name, sha256: digest, bytes: bytes.length }]};
        files.set(relative.toLowerCase(), row);
        return { full, row };
      },
      first = make("sdk/lib/um/KERNEL32.lib", "one", "kernel32.lib"),
      second = make("sdk/lib/um/advapi32.lib", "two", "advapi32.lib"),
      rows = mapWindowsLlvmSdkLibraries([ "kernel32.lib", "advapi32.lib" ], [ "sdk/lib/um" ], files, sdk, "import");
    assert.deepEqual(rows.map(r => r.path), [ first.full, second.full ]);
    assert.deepEqual(rows.map(r => r.manifestPath), [ first.row.path, second.row.path ]);
    assert.deepEqual(rows.map(r => r.sha256), [ first.row.sha256, second.row.sha256 ]);
    const duplicate = make("msvc/lib/kernel32.lib", "three", "kernel32.lib");
    assert.throws(() => mapWindowsLlvmSdkLibraries([ "kernel32.lib" ], [ "sdk/lib/um", "msvc/lib" ], files, sdk, "UCRT"), /exactly one/);
    writeFile(duplicate.full, "changed");
    assert.throws(() => mapWindowsLlvmSdkLibraries([ "kernel32.lib" ], [ "msvc/lib" ], files, sdk, "MSVC"), /changed or is not regular/);
  });
});

const deadlineEpoch = (minutes, now = Date.now()) => String(Math.ceil((now + minutes * 60_000) / 1000));
const gpuJobRoot = (profile, suffix) =>
  path.join(fs.realpathSync(os.tmpdir()), `mom-native-windows-gpu-${profile}-${suffix}`);

function windowsJob(t, prefix, gpu = false) {
  const runnerTemp = gpu ? realTemp(t, prefix) : tempDir(t, prefix), suffix = `ci-${Date.now()}${process.pid}-1`,
    outputFile = writeFile(path.join(runnerTemp, "github-output"), ""),
    summaryFile = writeFile(path.join(runnerTemp, "github-summary"), ""),
    shared = { RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2",
      GITHUB_OUTPUT: outputFile, GITHUB_STEP_SUMMARY: summaryFile },
    environment = gpu ? { ...shared, MOM_NATIVE_WINDOWS_GPU_DIR: gpuJobRoot("oneapi", suffix),
      MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH: deadlineEpoch(55) } : {
      ...shared, GITHUB_JOB: "llvm_configure", MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: deadlineEpoch(55),
      MOM_NATIVE_WINDOWS_LLVM_DIR: path.join(os.tmpdir(), "mom-native-windows-llvm21-" + suffix),
      MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: deadlineEpoch(420),
    };
  return { runnerTemp, suffix, outputFile, summaryFile, environment };
}

test.describe("Windows LLVM descriptor CI producer", () => {
  const unexpectedComposer = () => { throw new Error("composer must not run"); };
  const descriptorTest = fixtureTests(skipLinuxFixedRootTests, t => {
    const base = windowsJob(t, "mom-native-win-llvm-descriptor-"),
      windowsSdkRoot = mkdir(path.join(base.runnerTemp, `mom-native-windows-host-sdk-${base.suffix}/native-windows-host-sdk-${base.suffix}`)),
      hermesRoot = mkdir(path.join(base.runnerTemp, "native-windows-controller-hermes-" + base.suffix)),
      toolRoot = path.join(base.runnerTemp, "tools"),
      toolFile = name => binding(writeFile(path.join(toolRoot, name), name + " fixture\n"));
    mkdir(path.join(toolRoot, "resource"));
    const input = llvmComposerInput(windowsSdkRoot, hermesRoot, {
        clangCl: toolFile("clang-cl"), lldLink: toolFile("lld-link"),
        llvmNm: toolFile("llvm-nm"), clangResourceInclude: path.join(toolRoot, "resource"),
      }),
      inputFile = writeJson(path.join(base.runnerTemp, "descriptor-input.json"), input),
      environment = { ...base.environment, MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(base.runnerTemp, "mom-native-windows-llvm21-descriptor-" + base.suffix) },
      state = windowsNativeLlvmDescriptorCiStatePaths(environment, "linux", "x64");
    t.after(() => fs.rmSync(state.root, { recursive: true, force: true }));
    const pinnedArgs = () => [ inputFile, fileHash(inputFile) ];
    const build = (composer, args = pinnedArgs(), env = environment) =>
      buildWindowsNativeLlvmDescriptorCi(args, env, "linux", "x64", Date.now(), composer);
    const preflight = (args = pinnedArgs(), env = environment, now) =>
      windowsNativeLlvmDescriptorCiPreflight(args, env, "linux", "x64", now);
    return { ...base, input, inputFile, environment, state, pinnedArgs, build, preflight };
  });

  descriptorTest("composes once per identity check and publishes only build-only descriptor provenance", f => {
    const calls = [], composed = { descriptor: { version: 1, fixture: true }, provenance: { role: "validated-composer-fixture" }},
      result = f.build(i => { calls.push(i); return composed; });
    assert.equal(calls.length, 2);
    assert.equal(result.windows_llvm_descriptor_path, path.join(f.state.root, "descriptor.json"));
    assert.notEqual(f.state.root, f.state.configureRoot);
    assertRows([ "windows_llvm_descriptor", "windows_llvm_descriptor_provenance" ], (name) =>
      assert.equal(fileHash(result[name + "_path"]), result[name + "_sha256"], name));
    const provenance = readJson(result.windows_llvm_descriptor_provenance_path);
    assertProps(provenance, { buildOnly: true, compiled: false, executed: false, publicationQualified: false });
    assert.equal(provenance.input.sha256, fileHash(f.inputFile));
    assert.equal(fs.existsSync(path.join(f.state.root, "output")), false);
    assert.match(fs.readFileSync(f.outputFile, "utf8"), /windows_llvm_descriptor_provenance_sha256=/);
    assert.match(fs.readFileSync(f.summaryFile, "utf8"), /compiled: false; executed: false; publication-qualified: false/);
  });

  descriptorTest("rejects stale pins, malformed schema, wrong run roots and missing Hermes runtime before output", f => {
    assert.throws(() => f.preflight([ f.inputFile, "0".repeat(64) ]), /external SHA-256 pin/);
    writeJson(f.inputFile, { ...f.input, hermesExpectation: { ...f.input.hermesExpectation, runAttempt: "999-9" }});
    assert.throws(() => f.build(unexpectedComposer), /exact same-run roots and handoff/);
    for (const [ patch, pattern ] of [
      [{ windowsSdkRoot: path.join(f.runnerTemp, "other-sdk") }, /exact same-run roots and handoff/ ],
      [{ hermesRoot: path.join(f.runnerTemp, "other-hermes") }, /exact same-run roots and handoff/ ],
      [{ extra: true }, /unexpected composer schema/ ],
    ]) {
      writeJson(f.inputFile, { ...f.input, ...patch });
      assert.throws(() => f.preflight(), pattern);
    }
    writeJson(f.inputFile, f.input);
    rejectBeforeOutput(() => f.build(), /ENOENT|handoff/, f.state.root);
  });

  descriptorTest("rejects report/output overlap, existing outputs, and an exhausted shared deadline before mutation", f => {
    const args = f.pinnedArgs(), overlap = /reports must not overlap pinned inputs/,
      build = patch => f.build(unexpectedComposer, args, { ...f.environment, ...patch });
    assert.throws(() => build({ GITHUB_OUTPUT: f.inputFile }), overlap);
    const nestedSummary = writeFile(path.join(f.state.root, "summary"), "");
    assert.throws(() => build({ GITHUB_STEP_SUMMARY: nestedSummary }), overlap);
    assert.throws(() => build({}), /fresh and separate/);
    fs.rmSync(f.state.root, { recursive: true });
    const env = { ...f.environment, MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: deadlineEpoch(4) };
    rejectBeforeOutput(() => f.preflight(args, env), /Insufficient shared job time/, f.state.root);
  });

  descriptorTest("descriptor composition respects an opted-in aggregate run deadline before output", f => {
    const now = Date.now(),
      env = { ...f.environment, GITHUB_JOB: "llvm_descriptor", MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: String(Math.floor((now + 30 * 60_000) / 1000)) };
    rejectBeforeOutput(() => f.preflight(f.pinnedArgs(), env, now), /exceeds the original run deadline/, f.state.root, f.state.configureRoot);
  });

  descriptorTest("detects a changed compiler after composition without retaining an output", f => {
    let calls = 0;
    assert.throws(() => f.build(() => {
      if (++calls === 1) { writeFile(f.input.tools.clangCl.path, "changed compiler\n"); }
      return { descriptor: { version: 1 }, provenance: { role: "fixture" }};
    }), /tool bytes or canonical path differ from their pin/);
    assert.equal(fs.existsSync(f.state.root), false);
  });

  test("dispatches only the explicit descriptor producer form", async () => {
    await assertRejectsEach(args => runStage(args),
      [[ "windows-native-llvm21-descriptor" ], [ "windows-native-llvm21-descriptor", "/input.json" ]],
      /input JSON and its SHA-256 pin/);
  });
});

test.describe("Windows LLVM 21 CI phase frontdoor", () => {
  const phaseTest = fixtureTests(skipLinuxFixedRootTests, t => {
    const base = windowsJob(t, "mom-native-win-llvm-ci-"),
      inputRoot = path.join(base.runnerTemp, "inputs"), toolRoot = path.join(inputRoot, "tools"),
      sdkRoot = path.join(inputRoot, "windows-sdk"), includeRoot = path.join(sdkRoot, "include"),
      overlay = writeJson(path.join(inputRoot, "overlay.json"), {
        version: 0, "case-sensitive": false,
        roots: [{ type: "file", name: path.join(includeRoot, "windows.h"), "external-contents": path.join(inputRoot, "windows.h") }],
      }),
      descriptorFile = writeJson(path.join(inputRoot, "windows-llvm.json"), {
        version: 1,
        tools: { clangCl: path.join(toolRoot, "clang-cl"), lldLink: path.join(toolRoot, "lld-link"),
          llvmNm: path.join(toolRoot, "llvm-nm"), clangResourceInclude: path.join(toolRoot, "resource") },
        windowsSdk: {
          overlay, sourceRoot: path.join(sdkRoot, "source"), includeRoots: [ includeRoot ], libraryRoots: [ path.join(sdkRoot, "lib") ],
          msvcLibraries: [ path.join(sdkRoot, "lib/libcmt.lib") ], ucrtLibraries: [ path.join(sdkRoot, "lib/libucrt.lib") ],
          importLibraries: [ path.join(sdkRoot, "lib/kernel32.lib") ],
        },
      }),
      cmake = writeFile(path.join(toolRoot, "cmake"), "cmake tool fixture\n"),
      ninja = writeFile(path.join(toolRoot, "ninja"), "ninja tool fixture\n"),
      archive = writeFile(path.join(inputRoot, windowsLlvmArchiveName), "not the pinned archive\n"),
      state = windowsNativeLlvmCiStatePaths(base.environment, "linux", "x64");
    t.after(() => fs.rmSync(state.root, { recursive: true, force: true }));
    const configureArgs = [ "configure", descriptorFile, fileHash(descriptorFile), archive, windowsLlvmArchiveSha256,
      cmake, fileHash(cmake), ninja, fileHash(ninja) ];
    return { ...base, inputRoot, descriptorFile, archive, cmake, ninja, state, configureArgs };
  });

  phaseTest("uses a fixed same-run output root and rejects redirects before mutation", f => {
    assertProps(f.state, {
      root: f.environment.MOM_NATIVE_WINDOWS_LLVM_DIR,
      output: path.join(f.state.root, "output"),
      deadlineRecord: path.join(f.state.root, "ci-job-deadline-llvm_configure.json"),
    });
    const singleJob = { ...f.environment };
    delete singleJob.MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH;
    assertThrowsEach(([ env, plat ]) => windowsNativeLlvmCiStatePaths(env, plat, "x64"), [
      [[ singleJob, "linux" ], /original run deadline/ ],
      [[{ ...f.environment, MOM_NATIVE_WINDOWS_LLVM_DIR: path.join(f.runnerTemp, "ambient") }, "linux" ], /CI work-root plan/ ],
      [[ f.environment, "win32" ], /Linux x64 runner/ ],
      [[{ ...f.environment, MOM_BUILD_JOBS: "3" }, "linux" ], /MOM_BUILD_JOBS set to 2 or 4/ ],
    ]);
    const configure = (index, value) => buildWindowsNativeLlvmCi(f.configureArgs.with(index, value), f.environment);
    assert.throws(() => configure(2, "0".repeat(64)), /descriptor differs from its external SHA-256 pin/);
    rejectBeforeOutput(() => configure(4, "0".repeat(64)), /exact locked LLVM 21 source archive/, f.state.root);
    const redirected = path.join(f.inputRoot, "redirected.json");
    fs.symlinkSync(f.descriptorFile, redirected);
    rejectBeforeOutput(() => configure(1, redirected), /canonical same-run input/, f.state.root);
  });

  function startBuild(state) {
    mkdir(state.root, 0o700);
    windowsNativeLlvmCiDeadlineRecord(state, true);
    mkdir(state.output);
  }

  phaseTest("rejects workflow reports that would overwrite an input", f => {
    const descriptorHash = fileHash(f.descriptorFile);
    rejectBeforeOutput(() => buildWindowsNativeLlvmCi(f.configureArgs, { ...f.environment, GITHUB_OUTPUT: f.descriptorFile }),
      /reports must not overlap pinned inputs/, f.state.root);
    assert.equal(fileHash(f.descriptorFile), descriptorHash);

    startBuild(f.state);
    fs.copyFileSync(f.descriptorFile, f.state.descriptor);
    const stagedHash = fileHash(f.state.descriptor);
    writeFile(f.state.result, JSON.stringify({
      role: "windows-llvm21-host-sdk", stage: "configured", buildOnly: true, compiled: false, executed: false, publicationQualified: false,
      plan: { output: f.state.output, descriptorFile: f.state.descriptor, archive: f.archive, tools: { cmake: f.cmake, ninja: f.ninja }, jobs: 2 },
      fingerprints: { [f.state.descriptor]: stagedHash },
    }) + "\n", 0o444);
    assert.throws(() => windowsNativeLlvmCiPreflight([ "build", "llvm-amdgpu" ], { ...f.environment, GITHUB_OUTPUT: f.archive }),
      /reports must not overlap pinned inputs/);
    assert.equal(fileHash(f.state.descriptor), stagedHash);
  });

  budgetTest("bounds configure, build and audit using one absolute deadline", windowsNativeLlvmCiDeadlineBudget, [
    [ "build", 55, 45 ], [ "configure", 55, 45 ], [ "build", 55, /Insufficient shared job time/, 50 ],
    [ "audit", 61, /60-minute job bound/ ], [ "configure", "expired", /valid shared job-start deadline/ ],
  ]);

  phaseTest("refuses a reset deadline between successive phase calls", f => {
    startBuild(f.state);
    const changed = { ...f.environment, MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: String(Number(f.environment.MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH) + 60) };
    rejectBeforeOutput(() => windowsNativeLlvmCiPreflight([ "build", "llvm-amdgpu" ], changed, "linux", "x64"), /replace or reset its original job deadline/, f.state.result);
  });

  phaseTest("cross-job limits fail before configure mutation and keep the run inside eight hours", f => {
    const now = Date.now(), epoch = m => deadlineEpoch(m, now),
      valid = { ...f.environment, GITHUB_JOB: "llvm_configure", MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: epoch(420), MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: epoch(55) };
    assert.deepEqual(windowsNativeLlvmCiRunDeadlineBudget(epoch(420), now), { remainingMs: Number(epoch(420)) * 1000 - now });
    assert.equal(windowsNativeLlvmCiDeadlineBudget(epoch(55), "build", now, epoch(420)).timeoutMs, 45 * 60_000);
    assertThrowsEach(e => windowsNativeLlvmCiRunDeadlineBudget(e, now),
      [[ epoch(-1), /run deadline is expired/ ], [ epoch(481), /8-hour run bound/ ]]);

    for (const [ patch, pattern ] of [
      [{ MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: epoch(-1) }, /run deadline is expired/ ],
      [{ MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: epoch(481) }, /8-hour run bound/ ],
      [{ MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: epoch(-1) }, /deadline is expired/ ],
      [{ MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: epoch(61) }, /60-minute job bound/ ],
      [{ MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: epoch(30), MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: epoch(45) }, /exceeds the original run deadline/ ],
      [{ GITHUB_JOB: "bad/job" }, /safe bounded GITHUB_JOB identity/ ],
      [{ GITHUB_JOB: "x".repeat(65) }, /safe bounded GITHUB_JOB identity/ ],
    ]) {
      rejectBeforeOutput(() => windowsNativeLlvmCiPreflight(f.configureArgs, { ...valid, ...patch }, "linux", "x64", now),
        pattern, f.state.root);
    }
    const split = windowsNativeLlvmCiStatePaths(valid, "linux", "x64");
    assertProps(split, {
      deadlineRecord: path.join(split.root, "ci-job-deadline-llvm_configure.json"),
      runDeadlineRecord: path.join(split.root, "ci-run-deadline.json"),
    });
  });

  phaseTest("pins first job deadline, rejects record tampering, and permits a later job only on the same run limit", f => {
    const now = Date.now(), epoch = m => deadlineEpoch(m, now),
      runDeadlineEpoch = epoch(420),
      firstEnv = { ...f.environment, GITHUB_JOB: "llvm_configure", MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: runDeadlineEpoch },
      firstState = windowsNativeLlvmCiStatePaths(firstEnv, "linux", "x64");
    mkdir(firstState.root, 0o700);
    const first = windowsNativeLlvmCiDeadlineRecord(firstState, true), runBytes = fs.readFileSync(firstState.runDeadlineRecord, "utf8");
    assert.deepEqual(first, { version: 1, job: "llvm_configure", deadlineEpoch: firstState.deadlineEpoch, runDeadlineEpoch });
    assert.equal(JSON.parse(runBytes).runDeadlineEpoch, runDeadlineEpoch);
    assert.throws(() => windowsNativeLlvmCiDeadlineRecord({ ...firstState, deadlineEpoch: epoch(56) }), /replace or reset its original job deadline/);
    assert.throws(() => windowsNativeLlvmCiDeadlineRecord({ ...firstState, runDeadlineEpoch: epoch(421) }), /replace or reset its original run deadline/);

    const secondState = windowsNativeLlvmCiStatePaths({ ...firstEnv, GITHUB_JOB: "llvm_build_lld", MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: epoch(45) }, "linux", "x64"),
      second = windowsNativeLlvmCiDeadlineRecord(secondState, true);
    assert.equal(second.job, "llvm_build_lld");
    assert.notEqual(second.deadlineEpoch, first.deadlineEpoch);
    assert.equal(fs.readFileSync(secondState.runDeadlineRecord, "utf8"), runBytes);
    assert.throws(() => windowsNativeLlvmCiDeadlineRecord({ ...secondState, deadlineEpoch: epoch(46) }), /replace or reset its original job deadline/);

    const replaceRecord = (file, value) => { fs.unlinkSync(file); writeFile(file, JSON.stringify(value) + "\n", 0o444); };
    replaceRecord(secondState.deadlineRecord, { ...second, deadlineEpoch: epoch(46) });
    assert.throws(() => windowsNativeLlvmCiDeadlineRecord(secondState), /replace or reset its original job deadline/);
    replaceRecord(secondState.runDeadlineRecord, { version: 1, runDeadlineEpoch: epoch(421) });
    assert.throws(() => windowsNativeLlvmCiDeadlineRecord(secondState), /replace or reset its original run deadline/);
  });

  test("runs configure/build/audit phases only through the public builder, not a stage CLI", async () => {
    await assert.rejects(runStage([ "windows-native-llvm21", "audit" ]), /takes no extra arguments/);
  });
});

test.describe("Windows GPU profile state handoff", () => {
  for (const profile of [ "acpp-cuda", "acpp-hip" ]) {
    test("factory contract fixtures isolate inherited " + profile + " pins", { skip: process.platform !== "linux" }, () => {
      const env = { ...process.env, MOM_NATIVE_WINDOWS_GPU_PROFILE: profile };
      delete env.NODE_TEST_CONTEXT;
      for (const name of [ "ACPP_SOURCE_BUNDLE", "ACPP_SDK_BUNDLE", "FRONTEND_BUNDLE", "FRONTEND_HANDOFF" ]) {
        env[`MOM_NATIVE_WINDOWS_GPU_${name}_SHA256`] = "f".repeat(64);
      }
      const result = expectRun(process.execPath, [ "--test", "--test-reporter=tap", "tests/native-windows-gpu-ci-job.js" ],
        { cwd: root, env, timeout: 30_000, maxBuffer: 2 * 1024 ** 2, stdout: /^# tests [1-9]\d*$/m });
      assert.match(result.stdout, /^# skipped 0$/m);
    });
  }

  const handoffTest = fixtureTests({ skip: process.platform !== "linux" }, t => {
    const runnerTemp = plainTempDir(t, "mom-native-win-gpu-handoff-", fs.realpathSync("/var/tmp")),
      suffix = `ci-${Date.now()}${process.pid}-1`, profile = "oneapi",
      environment = {
        RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix,
        MOM_NATIVE_WINDOWS_GPU_DIR: gpuJobRoot(profile, suffix),
      },
      state = windowsGpuHandoffStatePaths(profile, environment, "linux", "x64");
    t.after(() => fs.rmSync(state.root, { recursive: true, force: true }));
    writeJson(state.configFile, windowsGpuDescriptor(profile, false, "/sdk"));
    const objectRow = fileBinding(writeFile(path.join(state.isolatedRoot, "object-0000.obj"), coffObject())),
      graph = {
        version: 1, profile, factory: "mom_native_gpu_oneapi", configFile: state.configFile, configSha256: fileHash(state.configFile),
        sourceState: nativeSourceInputs(root, "gpu"), sdkInputs: { [state.configFile]: fileHash(state.configFile) },
        objects: [ objectRow ], isolation: state.isolation,
      },
      isolation = {
        version: 1, kind: "windows-coff-graph-isolation", prefix: "mom_oneapi_gpu_", entryPoints: [ "mom_native_gpu_oneapi" ],
        outputs: [ objectRow ],
        checks: {
          nonDirectivePayloadsPreserved: true, nonDirectiveMetadataPreserved: true, comdatSelectionPreserved: true,
          associativeXdataPreserved: true, linkerDirectiveReferencesPreserved: true, externalUndefinedImportsPreserved: true,
          privateUndefinedReferencesRenamed: true, oldCollisionDefinitions: 0, oldCollisionReferences: 0,
        },
      };
    writeJson(state.isolation, isolation);
    writeJson(state.receipt, graph);
    writeFiles(state.isolatedRoot, { "directives-0.obj": "diagnostic-only object", "directives-0.txt": "diagnostic-only directives" });
    return { runnerTemp, environment, state, graph, isolation, object: objectRow.path,
      plan: (selected = profile) => windowsGpuProfileHandoffPlan(selected, environment, "linux", "x64", root),
      pack: timeout => packWindowsGpuHandoff(profile, environment, "linux", "x64", root, timeout) };
  });

  handoffTest("selects unchanged receipts, config, and only graph-listed objects", f => {
    const plan = f.plan();
    assert.deepEqual(plan.files.map(r => r.role).sort(), [ "factory receipt", "isolated object", "isolation receipt", "profile configuration" ]);
    assert.ok(!plan.members.some(m => m.includes("directives-")));
    assert.equal(plan.files.find(r => r.path === f.object)?.sha256, f.graph.objects[0]?.sha256);
    assert.throws(() => f.plan("dpcpp"), /CI work-root plan/);
    assert.throws(() => windowsGpuHandoffStatePaths("invalid", f.environment, "linux", "x64"), /one maintained profile/);
  });

  handoffTest("packs and restores an exact selected-file tar while excluding diagnostics", f => {
    const packed = f.pack(),
      listing = listState(packed.archive, [ f.state.name ]).map(n => n.replace(/\/$/, "")),
      handoffFile = path.join(f.state.root, "handoff.json"), handoff = readJson(handoffFile);
    assertProps(packed, { profile: "oneapi", files: 5, buildOnly: true, handoffSha256: fileHash(handoffFile) });
    assertProps(handoff, { format: "mom-windows-gpu-handoff-v1", sdkInputs: f.graph.sdkInputs });
    assert.equal(handoff.files.length, 4);
    assertIncludes(listing, [ "handoff.json", "output/result.json", "output/isolated/result.json", "output/isolated/object-0000.obj", "config.json" ]
      .map(member => f.state.name + "/" + member));
    assert.ok(!listing.some(n => n.includes("directives-")));

    const restoreBase = mkdir(path.join(f.runnerTemp, "restore"));
    extractState(packed.archive, restoreBase, [ f.state.name ]);
    assert.equal(fileHash(path.join(restoreBase, f.state.name, "output/isolated/object-0000.obj")), f.graph.objects[0]?.sha256);
    assert.equal(fs.existsSync(path.join(restoreBase, f.state.name, "output/isolated/directives-0.obj")), false);

    fs.rmSync(f.state.root, { recursive: true });
    extractState(packed.archive, path.dirname(f.state.root), [ f.state.name ]);
    const admitted = require("../scripts/native-windows-application").windowsGpuHandoffInputs(f.state.receipt, {
      profile: "oneapi", receiptSha256: fileHash(f.state.receipt), configSha256: fileHash(f.state.configFile), handoffSha256: packed.handoffSha256,
    });
    assert.equal(admitted.profile, "oneapi");
    assert.equal(Object.keys(admitted.files).length, 5);
  });

  handoffTest("rejects a stale or missing producer SDK cohort before creating the handoff archive", f => {
    const input = writeFile(path.join(f.runnerTemp, "sdk-header.h"), "original SDK header"),
      alias = path.join(f.runnerTemp, "sdk-header-alias.h");
    fs.symlinkSync(input, alias);
    for (const key of [ input, alias ]) {
      writeJson(f.state.receipt, Object.assign(f.graph, { sdkInputs: { [key]: fileHash(key) }}));
      f.plan();
    }
    fs.appendFileSync(input, " changed");
    rejectBeforeOutput(f.pack, /SDK input changed before handoff/, f.state.archive);
    writeJson(f.state.receipt, Object.assign(f.graph, { sdkInputs: {}}));
    rejectBeforeOutput(f.pack, /omits its SDK input cohort/, f.state.archive);
  });

  handoffTest("shares one deadline across profile admission, tar creation and listing", (f, t) => {
    const start = Date.now(), timeoutMs = 1000;
    let calls = 0;
    t.mock.method(Date, "now", () => ++calls <= 2 ? start : start + timeoutMs + 1);
    assert.throws(() => f.pack(timeoutMs), /deadline expired before archive listing/);
    assert.equal(calls, 3);
    assert.ok(fs.existsSync(f.state.archive));
  });

  handoffTest("rejects altered output paths and supports bounded regular-file selections under eight roots", f => {
    const changed = { ...f.graph, objects: [{ ...f.graph.objects[0], path: path.join(f.state.isolatedRoot, "../outside.obj") }]};
    writeJson(f.state.receipt, changed);
    writeJson(f.state.isolation, { ...f.isolation, outputs: changed.objects });
    assert.throws(f.plan, /exact output directory/);

    const base = path.join(f.runnerTemp, "selected-state"), rootName = "bounded-root",
      paths = Array.from({ length: 9 }, (_, i) => `${rootName}/file-${i}.bin`),
      archive = path.join(f.runnerTemp, "selected-files.tar");
    writeFiles(base, paths.map((rel, i) => [ rel, String(i) ]));
    packState(archive, base, paths);
    assert.ok(listState(archive, [ rootName ]).includes(rootName + "/file-8.bin"));

    const roots = Array.from({ length: 9 }, (_, i) => `root-${i}/one.bin`);
    writeFiles(base, roots, "x");
    assert.throws(() => packState(path.join(f.runnerTemp, "too-many-roots.tar"), base, roots), /eight-root limit/);
    fs.symlinkSync(path.join(base, paths[0]), path.join(base, rootName, "linked.bin"));
    assert.throws(() => packState(path.join(f.runnerTemp, "unsafe-file.tar"), base, [ ...paths.slice(0, 8), rootName + "/linked.bin" ]),
      /explicit regular-file|canonical regular/);
  });

  budgetTest("bounds one profile build and package against its job-start deadline", windowsGpuDeadlineBudget, [
    [ "build", 55, 45 ], [ "package", 55, 7 ], [ "build", 12, /Insufficient aggregate job time/ ],
    [ "package", 61, /60-minute job bound/ ], [ "build", "expired", /valid bounded job-start deadline/ ],
  ]);

  test("preflights pinned config, profile, root and deadline before any producer/output mutation", { skip: process.platform !== "linux" }, t => {
    const { runnerTemp, suffix, environment, outputFile, summaryFile } = windowsJob(t, "mom-native-win-gpu-stage-", true),
      configFile = writeJson(path.join(runnerTemp, "incoming/config.json"), {
        ...windowsGpuDescriptor("oneapi", false, "/sdk"), compilerRoot: "/tools/compiler",
      }),
      configSha256 = fileHash(configFile), state = windowsGpuHandoffStatePaths("oneapi", environment, "linux", "x64"),
      nowMs = Date.now(), preflight = (env = environment) =>
        windowsGpuProfileCiPreflight("oneapi", configFile, configSha256, env, "linux", "x64", nowMs),
      good = preflight();
    t.after(() => fs.rmSync(state.root, { recursive: true, force: true }));
    assertProps(good, { state });
    assert.equal(good.config.profile, "oneapi");
    assert.ok(good.buildTimeoutMs > 0);
    assert.ok(preflight({ ...environment, MOM_BUILD_JOBS: "4" }));
    rejectBeforeOutput(() => preflight({ ...environment, MOM_BUILD_JOBS: "8" }), /MOM_BUILD_JOBS/, state.root);

    for (const [ prof, pin, envPatch ] of [
      [ "oneapi", "", {}],
      [ "oneapi", "f".repeat(64), {}],
      [ "dpcpp", configSha256, { MOM_NATIVE_WINDOWS_GPU_DIR: gpuJobRoot("dpcpp", suffix) }],
      [ "oneapi", configSha256, { MOM_NATIVE_WINDOWS_GPU_DIR: path.join(runnerTemp, "wrong-profile-root") }],
      [ "oneapi", configSha256, { MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH: String(Math.floor(nowMs / 1000) - 1) }],
    ]) {
      const env = { ...environment, ...envPatch }, attemptedRoot = env.MOM_NATIVE_WINDOWS_GPU_DIR,
        attemptedArchive = path.join(env.RUNNER_TEMP, `native-windows-gpu-${prof}-${env.MOM_NATIVE_CI_SUFFIX}.tar`);
      rejectBeforeOutput(() => buildWindowsGpuProfileCi(prof, configFile, pin, env), undefined, attemptedRoot, attemptedArchive);
      for (const file of [ outputFile, summaryFile ]) { assert.equal(fs.readFileSync(file, "utf8"), "", file); }
    }
  });

  test("dispatches the explicit Windows GPU stage CLI and copies config before the public producer", async t => {
    const temp = tempDir(t, "mom-native-gpu-cli-"), configFile = writeFile(path.join(temp, "config.json"), "{}\n"),
      configSha256 = fileHash(configFile);
    await assert.rejects(runStage([ "windows-native-gpu" ]), /explicit profile, config path and config SHA-256/);
    await assert.rejects(runStage([ "windows-native-gpu", "invalid", configFile, configSha256 ]), /one maintained profile/);
    const cli = runNode("scripts/run-native-ci.js", [ "stage", "windows-native-gpu", "invalid", configFile, configSha256 ]);
    assert.equal(cli.status, 1);
    assert.match(cli.stderr || "", /one maintained profile/);
    assert.deepEqual(fs.readdirSync(temp), [ "config.json" ]);
  });
});

test.describe("Windows controller-support SDK CI", () => {
  const fixture = (t, kind = "io") => {
    const runnerTemp = tempDir(t, "mom-native-controller-ci-"), suffix = "ci-24680-1",
      workRoot = path.join(runnerTemp, `mom-native-windows-controller-${kind}-${suffix}`),
      environment = {
        RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix, MOM_BUILD_JOBS: "4",
        [kind === "io" ? "MOM_NATIVE_WINDOWS_CONTROLLER_IO_DIR" : "MOM_NATIVE_WINDOWS_CONTROLLER_HERMES_DIR"]: workRoot,
        MOM_NATIVE_WINDOWS_CONTROLLER_DEADLINE_EPOCH: "1790000000",
        GITHUB_OUTPUT: writeFile(path.join(runnerTemp, "github-output"), ""),
        GITHUB_STEP_SUMMARY: writeFile(path.join(runnerTemp, "github-summary"), ""),
      };
    return { runnerTemp, workRoot, environment, state: windowsControllerStatePaths(environment, "win32", kind) };
  };

  const controllerTools = dir => {
    const names = [ "cmake.exe", "icx-cl.exe", "ninja.exe", "lib.exe", "link.exe", "nmake.exe", "perl.exe", "rc.exe", "tar.exe", "git.exe" ],
      files = writeFiles(dir, names, "test tool\n"),
      openssl = { ar: files["lib.exe"], cc: files["icx-cl.exe"], link: files["link.exe"],
        make: files["nmake.exe"], perl: files["perl.exe"], rc: files["rc.exe"], tar: files["tar.exe"] };
    return {
      files, openssl,
      ioTools: { cc: files["icx-cl.exe"], cmake: files["cmake.exe"], ninja: files["ninja.exe"], openssl },
      hermesTools: { git: files["git.exe"], cmake: files["cmake.exe"], cc: files["icx-cl.exe"], cxx: files["icx-cl.exe"], ninja: files["ninja.exe"] },
    };
  };

  test("binds both support roles to fresh run-attempt paths", t => {
    const io = fixture(t, "io"), hermes = fixture(t, "hermes");
    assertProps(io.state, { suffix: "ci-24680-1", workRoot: io.environment.MOM_NATIVE_WINDOWS_CONTROLLER_IO_DIR });
    assert.equal(path.dirname(io.state.outputRoot), io.runnerTemp);
    assert.equal(path.dirname(io.state.archive), io.runnerTemp);
    assertProps(hermes.state, {
      hermesSourceTar: path.join(hermes.runnerTemp, "incoming/native-hermes-state-ci-24680-1-sources.tar"),
      hermesSource: path.join(hermes.state.hermesExtractRoot, hermes.state.hermesSourceName, "roots/hermes"),
    });
    assert.throws(() => windowsControllerStatePaths({ ...io.environment, MOM_NATIVE_WINDOWS_CONTROLLER_IO_DIR: path.join(io.runnerTemp, "ambient") }, "win32", "io"), /exactly match/);
    assert.throws(() => windowsControllerStatePaths(io.environment, "linux", "io"), /Windows runner/);
  });

  test("requires an exact role-specific absolute regular tool table", t => {
    const f = fixture(t), { files, openssl, ioTools, hermesTools } = controllerTools(f.runnerTemp),
      check = (tools, role) => windowsControllerTools({ ...f.environment, MOM_NATIVE_WINDOWS_CONTROLLER_TOOLS: JSON.stringify(tools) }, role);
    assert.deepEqual(check(ioTools, "io"), ioTools);
    assert.throws(() => check({ ...ioTools, git: files["git.exe"] }, "io"), /unexpected role or key set/);
    assert.throws(() => check({ ...ioTools, openssl: { ...openssl, tar: "relative/tar.exe" }}, "io"), /absolute path/);
    assert.deepEqual(check(hermesTools, "hermes"), hermesTools);
    const missing = path.join(f.runnerTemp, "missing-compiler.exe");
    assert.throws(() => check({ ...hermesTools, cc: missing }, "hermes"),
      e => e instanceof Error && e.message.includes("missing, redirected or non-regular: " + missing));
  });

  test("requires resolved tool identity rather than a mutable SDK directory alias", t => {
    const f = fixture(t, "hermes"), real = mkdir(path.join(f.runnerTemp, "versioned-tools")),
      alias = path.join(f.runnerTemp, "latest"), { hermesTools } = controllerTools(real);
    fs.symlinkSync(real, alias, process.platform === "win32" ? "junction" : "dir");
    const redirected = path.join(alias, "icx-cl.exe"),
      check = cc => windowsControllerTools({ ...f.environment, MOM_NATIVE_WINDOWS_CONTROLLER_TOOLS: JSON.stringify({ ...hermesTools, cc }) }, "hermes");
    assert.throws(() => check(redirected), e => e instanceof Error && e.message.includes("missing, redirected or non-regular: " + redirected));
    assert.deepEqual(check(fs.realpathSync(redirected)), hermesTools);
  });

  test("uses only the public Windows I/O/OpenSSL and Hermes producer frontdoors", t => {
    const io = fixture(t, "io"), hermes = fixture(t, "hermes"), { files, ioTools, hermesTools } = controllerTools(io.runnerTemp),
      ioCommands = windowsControllerIoBuildCommands(io.state, ioTools),
      hermesCommand = windowsControllerHermesBuildCommand(hermes.state, hermesTools);
    assert.deepEqual(ioCommands.map(r => r.script), [ "scripts/build-native-io.js", "scripts/build-native-openssl.js" ]);
    assert.deepEqual(ioCommands[0]?.args.slice(-4), [ files["cmake.exe"], files["icx-cl.exe"], files["ninja.exe"], "4" ]);
    assert.equal(ioCommands[1]?.args[2], io.state.opensslToolsFile);
    assert.equal(hermesCommand.script, "scripts/build-native-hermes.js");
    assert.equal(hermesCommand.args[0], hermes.state.hermesSource);
    assert.deepEqual(hermesCommand.args.slice(2), [ files["git.exe"], files["cmake.exe"], files["icx-cl.exe"], files["icx-cl.exe"], files["ninja.exe"], "4" ]);
    assert.deepEqual(hermesCommand.plan.compile.slice(3, 5), [ "--parallel", "4" ]);
    assert.equal(hermesCommand.plan.source, path.join(hermes.state.hermesSdk, "source"));
  });

  test("selects the pinned Intel 2026.2 runtime libraries and accompanying license files", () => {
    const compilerRoot = path.join(os.tmpdir(), "Intel oneAPI/compiler", windowsIntelRuntimeCatalog.compiler.version),
      compiler = path.join(compilerRoot, "bin/icx-cl.exe"),
      entries = windowsControllerIntelRuntimeEntries(compiler);
    assert.equal(windowsIntelRuntimeCatalog.version, 1);
    assert.match(windowsIntelRuntimeCatalog.compiler.version, /^\d{4}\.\d+(?:\.\d+)?$/);
    assert.match(windowsIntelRuntimeCatalog.compiler.sha256, /^[a-f0-9]{64}$/);
    assert.deepEqual(windowsIntelRuntimeCatalog.libraries.map(r => r.name),
      [ "libircmt.lib", "libirc.lib", "libmmt.lib", "svml_dispmt.lib", "libdecimal.lib" ]);
    assert.equal(windowsIntelRuntimeCatalog.licenses.length, 3);
    const expected = [
      ...windowsIntelRuntimeCatalog.libraries.map(r => ({ ...r, kind: "library" })),
      ...windowsIntelRuntimeCatalog.licenses.map(r => ({ ...r, kind: "license" })),
    ];
    assert.deepEqual(entries, expected.map(r => ({ ...r, source: path.join(compilerRoot, ...r.source.split("/")) })));
    assert.ok(entries.every(r => r.source.startsWith(compilerRoot)));
    const totalBytes = entries.reduce((sum, r) => sum + r.bytes, 0);
    assert.equal(totalBytes, expected.reduce((sum, r) => sum + r.bytes, 0));
    assert.ok(totalBytes < (512 << 20));
    assertThrowsEach(windowsControllerIntelRuntimeEntries, [
      `relative/compiler/${windowsIntelRuntimeCatalog.compiler.version}/bin/icx-cl.exe`,
      path.join(os.tmpdir(), "compiler/other-version/bin/icx-cl.exe"),
    ], /selected catalog/);
  });

  test("binds copied Hermes root license and source headers to the unchanged producer source map", () => {
    const digest = "a".repeat(64), licenseSha256 = "d".repeat(64), files = [
      { path: "hermes/source/include/hermes/RuntimeConfig.h", bytes: 12, sha256: digest },
      { path: "hermes/source/LICENSE", bytes: 1088, sha256: licenseSha256 },
      { path: "hermes/build/lib/config/BuildConfig.h", bytes: 7, sha256: "b".repeat(64) },
    ];
    assert.equal(verifyWindowsHermesSourceHandoff(files, { "include/hermes/RuntimeConfig.h": digest, LICENSE: licenseSha256 }), 2);
    assertThrowsEach(map => verifyWindowsHermesSourceHandoff(files, map),
      [{}, { "include/hermes/RuntimeConfig.h": digest, LICENSE: "e".repeat(64) }], /tracked-source hashes/);
  });

  budgetTest("budgets each phase to the absolute job deadline with package time left", windowsControllerDeadlineBudget, [
    [ "fetch", 55, 10 ], [ "extract", 55, 5 ], [ "build", 55, 45 ], [ "package", 55, 5 ],
    [ "fetch", "bad", /job-start deadline/ ], [ "build", 61, /60-minute job bound/ ],
    [ "build", 2, /Insufficient aggregate job time/ ],
  ]);

  test("packages only the selected regular-file handoff and rejects redirected inputs", t => {
    const f = fixture(t),
      tarTool = process.platform === "win32" ? path.join(process.env.SystemRoot || "C:\\Windows", "System32/tar.exe") : "/usr/bin/tar";
    mkdir(f.state.outputRoot, 0o700);
    writeFile(path.join(f.state.outputRoot, "io-sdk/include/uv.h"), "pinned header\n");
    const inventory = windowsControllerPackageInventory(f.state.outputRoot, f.state.outputName);
    assert.equal(inventory.files.length, 1);
    assert.equal(inventory.files[0]?.path, "io-sdk/include/uv.h");
    assert.equal(inventory.bytes, Buffer.byteLength("pinned header\n"));
    const result = packWindowsControllerHandoff(f.state, tarTool, { kind: "io", buildOnly: true }, 30_000),
      handoff = readJson(path.join(f.state.outputRoot, "handoff.json"));
    assertProps(result, { files: 1, selectedBytes: inventory.bytes, bundleSha256: fileHash(f.state.archive) });
    assertProps(handoff, { bundleSha256: undefined, files: inventory.files });
    const listing = expectRun(tarTool, [ "-tf", f.state.archive ], { timeout: 5000 });
    assert.ok(listing.stdout.split(/\r?\n/).filter(Boolean).some(n => n.replaceAll("\\", "/").endsWith("/io-sdk/include/uv.h")));
  });
});
