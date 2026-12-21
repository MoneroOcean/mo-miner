"use strict";

// Cross-build the original Windows JIT in one private, non-resumable CI workspace.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"), { isDeepStrictEqual } = require("node:util");
const ciJob = require("./native-ci-job"),
  ciSources = require("./native-ci-linux-sources"),
  ciTar = require("./native-ci-tar"),
  ciWindowsLlvm = require("./native-ci-windows-llvm"),
  dpcppInputs = require("./native-dpcpp-cuda-inputs"), { containsBuildPath, fileHash, stableBuildHash, hasControlChar, hasExactBuildFields,
    verifyBuildDirectoryEntries, isSha256, readBuildJson, writeJsonExclusive } = require("./build-source-inputs");
const { ciSuffix, runNodeProcessGroup } = require("./native-ci-job");
const { checkSpace, childEnvironment, sealArtifacts, inventory, jitPhases, pinInputs, privateWorkspace } = require("./ci/chain");
const { composeWindowsInputs, hostSdkDeadline } = require("./run-native-windows-llvm-ci");
const { jitWorkspace, auditJitCompilerState } = require("./native-ci-linux-jit");
const { boundedStepMs } = require("./ci/job");
const { jitSdkConfig } = require("./build-native-jit-sdk");
const { verifyPreparedSdkSources } = require("./prepare-native-sdk-sources");
const { verifyJitResources } = require("./prepare-native-sycl-jit-resources");
const { linuxLlvmToolHandoffInputs } = require("./native-linux-llvm-tools");
const { windowsControllerHandoffInputs } = require("./native-windows-controller-handoff");
const { windowsHostSdkInputs } = require("./native-windows-host-sdk-inputs");
const { windowsJitResourcePaths, admitWindowsJitNativeTools } = require("./native-windows-jit-resources");

const maxConfigBytes = 8 << 20,
  maxArchiveBytes = 16 * 1024 ** 3, maxMembers = 500000,
  jobLimitMs = 55 * 60 * 1000, childLimitMs = 45 * 60 * 1000,
  intelCompiler = "/opt/intel/oneapi/compiler/2026.2/bin/icx-cl";

/** Resolve the selected compiler once so config validation matches the emitted toolchain path. */
function canonicalIntelCompiler() {
  const root = fs.realpathSync("/opt/intel/oneapi/compiler/2026.2"), compiler = fs.realpathSync(intelCompiler),
    relative = path.relative(root, compiler), stat = fs.statSync(compiler);
  if (!stat.isFile() || (stat.mode & 0o111) === 0 || relative === "" || relative === ".." || relative.startsWith(".." + path.sep) || path.isAbsolute(relative)) {
    throw new Error("Selected Intel 2026.2 compiler must resolve to an executable inside its compiler root");
  }
  return compiler;
}

/** @param {string} file @param {string} expected @param {number} maximum @param {string} label */
function stableFile(file, expected, maximum, label) {
  const before = fs.lstatSync(file, { bigint: true });
  if (!path.isAbsolute(file) || hasControlChar(file) || !before.isFile() || before.isSymbolicLink() || before.nlink !== 1n ||
      before.size < 1n || before.size > BigInt(maximum) || fs.realpathSync(file) !== path.resolve(file)) {
    throw new Error(label + " must be a bounded canonical singly-linked regular file");
  }
  const sha256 = stableBuildHash(file, before, label + " changed or differs from its external SHA-256 pin", { checkMode: false, expected });
  return { sha256, bytes: Number(before.size) };
}

/** @param {string} directory @param {string} label */
function canonicalDirectory(directory, label) {
  const stat = fs.lstatSync(directory);
  if (!path.isAbsolute(directory) || hasControlChar(directory) || !stat.isDirectory() || stat.isSymbolicLink() ||
      fs.realpathSync(directory) !== path.resolve(directory)) { throw new Error(label + " must be a canonical real directory"); }
  return directory;
}

/** The same-source TableGen tools are distinct from the thin LLVM21 link/RC utilities.
 * @param {any} nativeTools */
function windowsJitNativeToolInputs(nativeTools) {
  const toolRoot = nativeTools?.toolRoot, manifestFile = nativeTools?.manifestFile, files = nativeTools?.files,
    hashes = nativeTools?.hashes, source = nativeTools?.source;
  if (typeof toolRoot !== "string" || !path.isAbsolute(toolRoot) || path.resolve(toolRoot) !== toolRoot ||
      path.basename(toolRoot) !== "native-tools" ||
      typeof manifestFile !== "string" || !path.isAbsolute(manifestFile) || path.resolve(manifestFile) !== manifestFile || !containsBuildPath(toolRoot, manifestFile) ||
      !files || !hasExactBuildFields(files, [ "clangTableGen", "llvmTableGen" ]) ||
      !hashes || !hasExactBuildFields(hashes, [ "clangTableGenSha256", "llvmTableGenSha256" ]) ||
      files.clangTableGen !== path.join(toolRoot, "bin", "clang-tblgen") || files.llvmTableGen !== path.join(toolRoot, "bin", "llvm-tblgen") ||
      typeof source?.receiptFile !== "string" || !path.isAbsolute(source.receiptFile) || path.resolve(source.receiptFile) !== source.receiptFile ||
      typeof source?.commit !== "string" || !source.commit || source.commit.length > 128 || hasControlChar(source.commit)) {
    throw new Error("Windows JIT native TableGen admission is incomplete");
  }
  const rows = [
    { file: manifestFile, sha256: nativeTools.manifestSha256, label: "native TableGen manifest" },
    { file: source.receiptFile, sha256: source.receiptSha256, label: "native TableGen source receipt" },
    { file: files.clangTableGen, sha256: hashes.clangTableGenSha256, label: "clang-tblgen" },
    { file: files.llvmTableGen, sha256: hashes.llvmTableGenSha256, label: "llvm-tblgen" },
  ];
  if (rows.some(row => !isSha256(row.sha256) || hasControlChar(row.file)) ||
      new Set(rows.map(row => row.file)).size !== rows.length || !/^[a-f0-9]{40,64}$/.test(source.commit)) {
    throw new Error("Windows JIT native TableGen inputs are not completely pinned");
  }
  return rows;
}

/** Check the partial LLVM descriptor against the independently admitted host SDK, LLVM tools,
 * and Hermes Intel-runtime handoff. The descriptor intentionally appends the Intel lib root.
 * @param {ReturnType<typeof import("./prepare-native-jit-toolchain").validateWindowsJitDescriptor>} descriptor
 * @param {{sdkRoot:string,sdk:{sourceRoot:string,overlay:string,includeRoots:string[],libraryRoots:string[]},
 * tools:{lldLink:string,llvmNm:string},intelRuntime:{libRoot:string,libraries:Record<string,string>}}} expected */
function validateWindowsJitDescriptorInputs(descriptor, expected) {
  const { windowsSdk, tools } = descriptor,
    libraryRoots = [ ...expected.sdk.libraryRoots, expected.intelRuntime.libRoot ],
    runtimeLibraries = Object.values(expected.intelRuntime.libraries);
  if (expected.sdkRoot !== expected.sdk.sourceRoot || windowsSdk.sourceRoot !== expected.sdk.sourceRoot ||
      windowsSdk.overlay !== expected.sdk.overlay || !isDeepStrictEqual(windowsSdk.includeRoots, expected.sdk.includeRoots) ||
      !isDeepStrictEqual(windowsSdk.libraryRoots, libraryRoots) || tools.lldLink !== expected.tools.lldLink ||
      tools.llvmNm !== expected.tools.llvmNm || !runtimeLibraries.length || runtimeLibraries.some(file =>
    !containsBuildPath(expected.intelRuntime.libRoot, file) || !windowsSdk.msvcLibraries.includes(file))) {
    throw new Error("Windows JIT descriptor differs from the admitted SDK roots, LLVM tools, or Hermes Intel runtime");
  }
  return true;
}

/** @param {string} stage
 * @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @param {string} [architecture] @param {number} [nowMs] */
function windowsJitCiJobPlan(stage, environment = process.env, platform = process.platform,
  architecture = process.arch, nowMs = Date.now()) {
  if (!jitPhases.includes(stage) || platform !== "linux" || architecture !== "x64" ||
      environment["MOM_AOT_BUILD_ONLY"] !== "1" || environment["MOM_BUILD_JOBS"] !== ciJob.ciBuildJobs(environment)) {
    throw new Error("Windows source-JIT CI needs a maintained phase, Linux x64, build-only mode, and a valid job count");
  }
  const baseJob = environment["GITHUB_JOB"] || "", jobId = baseJob + "_" + stage;
  if (!/^[A-Za-z0-9_-]{1,52}$/.test(baseJob) || !/^[A-Za-z0-9_-]{1,64}$/.test(jobId)) {
    throw new Error("Windows source-JIT CI requires safe phase-job identities");
  }
  const suffix = ciSuffix(environment), runnerTemp = environment["RUNNER_TEMP"] || "";
  canonicalDirectory(runnerTemp, "RUNNER_TEMP");
  const runDeadlineEpoch = environment["MOM_NATIVE_WINDOWS_JIT_RUN_DEADLINE_EPOCH"] ||
      (stage === "configure" ? String(Math.floor(nowMs / 1000) + 8 * 60 * 60) : ""),
    jobDeadlineEpoch = environment["MOM_NATIVE_WINDOWS_JIT_DEADLINE_EPOCH"] || "";
  ciWindowsLlvm.windowsNativeLlvmCiRunDeadlineBudget(runDeadlineEpoch, nowMs);
  const budget = ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(jobDeadlineEpoch, stage === "configure" ? "configure" : "build", nowMs, runDeadlineEpoch);
  if (Number(jobDeadlineEpoch) > Number(runDeadlineEpoch) || budget.remainingMs > jobLimitMs) {
    throw new Error("Windows JIT phase deadline must remain within this run and its 55-minute job limit");
  }
  const rootName = "mom-native-windows-jit-" + suffix, root = path.join("/tmp", rootName), output = path.join(root, "sdk"),
    dpcppName = "mom-native-dpcpp-cuda-inputs-" + suffix,
    toolsName = "native-linux-llvm-tools-" + suffix, hermesName = "native-windows-controller-hermes-" + suffix,
    resourcesPaths = windowsJitResourcePaths(suffix), resourcesName = path.basename(resourcesPaths.root), artifactName = "native-windows-jit-sdk-" + suffix,
    resourcesArtifactRoot = resourcesPaths.root, resourcesRoot = resourcesPaths.resources,
    linux = ciSources.linuxSourceStatePaths({ suffix, runnerTemp: fs.realpathSync(runnerTemp) }, environment),
    dpcpp = ciSources.dpcppCudaInputsStatePaths({ suffix, runnerTemp: fs.realpathSync(runnerTemp) }, environment),
    sourceName = linux.sourceName,
    expectedConfig = path.join(fs.realpathSync(runnerTemp), "incoming/config", artifactName + ".json"),
    // Share the maintained Windows LLVM descriptor producer instead of inventing another one.
    descriptor = path.join(fs.realpathSync(runnerTemp), "mom-native-windows-llvm21-descriptor-" + suffix, "descriptor.json"),
    toolchain = path.join("/tmp", "mom-native-windows-jit-toolchain-" + suffix),
    windowsSdk = ciWindowsLlvm.windowsHostSdkPaths(fs.realpathSync(runnerTemp), suffix).sdkOutput,
    archive = path.join(runnerTemp, artifactName + "-link.tar");
  if (environment["MOM_NATIVE_WINDOWS_JIT_DIR"] !== root ||
      environment["MOM_NATIVE_WINDOWS_JIT_RESOURCES_DIR"] !== path.join("/tmp", resourcesName) ||
      environment["MOM_NATIVE_WINDOWS_JIT_STATE_PREVIOUS_PHASE"] || environment["MOM_NATIVE_WINDOWS_JIT_STATE_BUNDLE_SHA256"]) {
    throw new Error("Windows source-JIT paths or stale state do not match this run");
  }
  const pins = {
    source: environment["MOM_NATIVE_WINDOWS_JIT_SOURCE_BUNDLE_SHA256"] || "",
    dpcpp: environment["MOM_NATIVE_WINDOWS_JIT_DPCPP_BUNDLE_SHA256"] || "",
    tools: environment["MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256"] || "",
    toolsHandoff: environment["MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256"] || "",
    hermes: environment["MOM_NATIVE_WINDOWS_CONTROLLER_HERMES_BUNDLE_SHA256"] || "",
    hermesHandoff: environment["MOM_NATIVE_WINDOWS_CONTROLLER_HERMES_HANDOFF_SHA256"] || "",
    dpcppManifest: environment["MOM_NATIVE_WINDOWS_JIT_DPCPP_MANIFEST_SHA256"] || "",
    resources: environment["MOM_NATIVE_WINDOWS_JIT_RESOURCES_BUNDLE_SHA256"] || "",
  };
  if (Object.values(pins).some(hash => !isSha256(hash))) {
    throw new Error("Windows source-JIT CI is missing an external source, SDK or resource pin");
  }
  const reportFiles = [ environment["GITHUB_OUTPUT"] || "", environment["GITHUB_STEP_SUMMARY"] || "" ];
  if (reportFiles.some(file => !path.isAbsolute(file) || path.resolve(file) === path.resolve(expectedConfig)) ||
      new Set(reportFiles.map(file => path.resolve(file))).size !== reportFiles.length) {
    throw new Error("Windows source-JIT workflow report files must be distinct absolute paths");
  }
  return { stage, suffix, baseJob, jobId, rootName, root, output, archive,
    runnerTemp: fs.realpathSync(runnerTemp), config: expectedConfig, descriptor, toolchain, windowsSdk, linux, dpcpp,
    resourcesArtifactRoot, resourcesRoot,
    toolsArchive: path.join(fs.realpathSync(runnerTemp), "incoming", toolsName + ".tar"), toolsName,
    hermesArchive: path.join(fs.realpathSync(runnerTemp), "incoming", hermesName + ".tar"), hermesName,
    resourcesArchive: path.join(fs.realpathSync(runnerTemp), "incoming", resourcesName + ".tar"), resourcesName,
    sourceArchive: linux.incomingTar, sourceName, dpcppArchive: path.join(fs.realpathSync(runnerTemp), "incoming", path.basename(dpcpp.sdkTar)), dpcppName,
    pins, runDeadlineEpoch, jobDeadlineEpoch, budget, reportFiles,
    environment: { ...environment, GITHUB_JOB: jobId, MOM_NATIVE_WINDOWS_JIT_RUN_DEADLINE_EPOCH: runDeadlineEpoch }};
}

/** Pure checks for the original build-native-jit-sdk.js configuration. @param {unknown} value
 * @param {{sources:string,sdk:string,resources:string,toolchain:string,compiler:string,jobs:number,requiredInputs:string[],allowedRoots:string[]}} expected */
function validateWindowsJitConfig(value, expected) {
  const config = jitSdkConfig(value);
  if (!Array.isArray(config.inputs)) { throw new Error("Windows JIT configuration must bind its exact input files"); }
  const inputs = config.inputs;
  if (config.target !== "windows" || config.jobs !== expected.jobs || config.sources !== expected.sources || config.sdk !== expected.sdk ||
      config.resources !== expected.resources || !path.isAbsolute(expected.compiler) || path.normalize(expected.compiler) !== expected.compiler ||
      config.tools.cc !== expected.compiler || config.tools.cxx !== expected.compiler ||
      config.tools.toolchain !== expected.toolchain || config.tools.cmake !== fs.realpathSync("/usr/bin/cmake") ||
      config.tools.ninja !== fs.realpathSync("/usr/bin/ninja") || inputs.length > 16384 ||
      new Set(inputs).size !== inputs.length || expected.requiredInputs.some(file => !inputs.includes(file))) {
    throw new Error("Windows JIT configuration differs from the exact admitted same-run compiler/toolchain plan");
  }
  for (const file of inputs) {
    if (path.normalize(file) !== file || !expected.allowedRoots.some(root => containsBuildPath(root, file))) {
      throw new Error("Windows JIT configuration contains a private, stale or unsupported input path");
    }
  }
  return config;
}

/** Derive the original builder config only from paths returned by admitted same-run inputs
 * and the deterministic toolchain producer.
 * @param {ReturnType<typeof windowsJitCiJobPlan>} plan
 * @param {{linux: {compilerPreparedReceipt: string}, dpcpp: {dpcppRoot: string}, compiler: string,
 * nativeJitTools: any,
 * toolchainResult: {toolchain: string, inputs: Record<string,string>}}} admitted */
function composeWindowsJitConfig(plan, admitted) {
  const toolchain = path.join(plan.toolchain, "toolchain.cmake"), cmake = fs.realpathSync("/usr/bin/cmake"),
    ninja = fs.realpathSync("/usr/bin/ninja"), compiler = admitted.compiler,
    entries = Object.entries(admitted.toolchainResult.inputs || {}), toolchainInputs = entries.map(([ file ]) => file),
    nativeInputs = windowsJitNativeToolInputs(admitted.nativeJitTools);
  if (admitted.toolchainResult.toolchain !== toolchain ||
      !path.isAbsolute(admitted.linux.compilerPreparedReceipt) || !path.isAbsolute(admitted.dpcpp.dpcppRoot) ||
      admitted.nativeJitTools.source.receiptFile !== admitted.linux.compilerPreparedReceipt ||
      admitted.toolchainResult.inputs[admitted.nativeJitTools.files.clangTableGen] !== admitted.nativeJitTools.hashes.clangTableGenSha256 ||
      admitted.toolchainResult.inputs[admitted.nativeJitTools.files.llvmTableGen] !== admitted.nativeJitTools.hashes.llvmTableGenSha256 ||
      !path.isAbsolute(compiler) || toolchainInputs.length > 16384 ||
      entries.some(([ file, sha256 ]) => !path.isAbsolute(file) || !isSha256(sha256))) {
    throw new Error("Windows JIT config can only be composed from admitted same-run inputs");
  }
  return jitSdkConfig({ version: 1, target: "windows", sources: admitted.linux.compilerPreparedReceipt,
    sdk: admitted.dpcpp.dpcppRoot, resources: plan.resourcesRoot,
    tools: { cc: compiler, cxx: compiler, cmake, ninja, toolchain }, jobs: Number(ciJob.ciBuildJobs(plan.environment)),
    inputs: [ ...new Set([ ...toolchainInputs, ...nativeInputs.map(row => row.file), plan.descriptor, compiler, cmake, ninja ]) ].sort() });
}

/** Create the config directory without traversing a pre-existing symlink. @param {string} file @param {string} runnerTemp */
function ensureConfigParent(file, runnerTemp) {
  const incoming = path.join(runnerTemp, "incoming"), directory = path.dirname(file);
  for (const selected of [ incoming, directory ]) {
    const stat = fs.lstatSync(selected, { throwIfNoEntry: false });
    if (!stat) {
      fs.mkdirSync(selected, { mode: 0o700 });
    } else if (!stat.isDirectory() || stat.isSymbolicLink() || fs.realpathSync(selected) !== selected) {
      throw new Error("Windows JIT generated-config parent must be a canonical real directory");
    }
  }
  if (directory !== path.join(incoming, "config") || !containsBuildPath(runnerTemp, directory)) {
    throw new Error("Windows JIT generated config escaped its same-run incoming directory");
  }
}

/** Write once, then re-read and hash the exact generated config for upload and later phases.
 * @param {ReturnType<typeof windowsJitCiJobPlan>} plan @param {ReturnType<typeof jitSdkConfig>} config */
function writeWindowsJitConfig(plan, config) {
  if (plan.stage !== "configure" || fs.lstatSync(plan.config, { throwIfNoEntry: false })) { throw new Error("Windows JIT config output is not fresh"); }
  ensureConfigParent(plan.config, plan.runnerTemp);
  if (Buffer.byteLength(JSON.stringify(config, null, 2) + "\n") > maxConfigBytes) {
    throw new Error("Generated Windows JIT config exceeds bounds");
  }
  writeJsonExclusive(plan.config, config, 0o600);
  const pin = stableFile(plan.config, "", maxConfigBytes, "Generated Windows JIT configuration"), value = readBuildJson(plan.config);
  if (!isDeepStrictEqual(value, config) || stableFile(plan.config, pin.sha256, maxConfigBytes, "Generated Windows JIT configuration").bytes !== pin.bytes) {
    throw new Error("Generated Windows JIT config changed while writing");
  }
  return { sha256: pin.sha256, bytes: pin.bytes, value };
}

/** @param {string} archive @param {string} rootName @param {string} sha256 @param {string} base
 * @param {ReturnType<typeof windowsJitCiJobPlan>} plan @param {number} minutes @param {number} maxExpanded */
function extractPinnedRoot(archive, rootName, sha256, base, plan, minutes, maxExpanded) {
  stableFile(archive, sha256, maxArchiveBytes, "Windows JIT input archive");
  const members = ciTar.listState(archive, [ rootName ], remaining(plan, 5 * 60 * 1000));
  if (!members.length || members.length > (base === "/tmp" ? maxMembers : 100000)) { throw new Error("Windows JIT input archive member count is outside bounds"); }
  const expanded = ciTar.tarExpandedBytes(archive, members.length, remaining(plan, 5 * 60 * 1000));
  if (expanded > maxExpanded) { throw new Error("Windows JIT input archive exceeds its expanded-size bound"); }
  ciTar.linuxNativeSdkDiskPreflight(expanded, ciTar.availableDiskBytes(base), ciTar.availableDiskBytes(path.dirname(archive)));
  if (fs.lstatSync(path.join(base, rootName), { throwIfNoEntry: false })) {
    throw new Error("Windows JIT input root already exists: " + rootName);
  }
  ciTar.extractState(archive, base, [ rootName ], [ rootName ], remaining(plan, minutes * 60 * 1000));
  stableFile(archive, sha256, maxArchiveBytes, "Windows JIT input archive");
  return path.join(base, rootName);
}

/** @param {ReturnType<typeof windowsJitCiJobPlan>} plan @param {number} capMs @param {number} reserveMs */
function remaining(plan, capMs, reserveMs = 60 * 1000) {
  return boundedStepMs(Math.min(Number(plan.jobDeadlineEpoch), Number(plan.runDeadlineEpoch)) * 1000, capMs, reserveMs,
    "Windows JIT phase exceeded the caller's job/run deadline");
}

/** @param {ReturnType<typeof windowsJitCiJobPlan>} plan */
function admitInputs(plan) {
  const env = plan.environment, sourceRoot = extractPinnedRoot(plan.sourceArchive, plan.sourceName, plan.pins.source, "/tmp",
      plan, 15, 8 * 1024 ** 3),
    dpcppRoot = extractPinnedRoot(plan.dpcppArchive, plan.dpcppName, plan.pins.dpcpp, "/tmp",
      plan, 15, 16 * 1024 ** 3),
    toolsRoot = extractPinnedRoot(plan.toolsArchive, plan.toolsName, plan.pins.tools, plan.runnerTemp,
      plan, 8, 512 * 1024 ** 2);
  if (!toolsRoot.startsWith(plan.runnerTemp + path.sep)) { throw new Error("Linux LLVM tools extracted outside RUNNER_TEMP"); }
  const tools = linuxLlvmToolHandoffInputs(toolsRoot, { handoffSha256: plan.pins.toolsHandoff }),
    hermesRoot = extractPinnedRoot(plan.hermesArchive, plan.hermesName, plan.pins.hermes, plan.runnerTemp,
      plan, 8, 4 * 1024 ** 3),
    hermes = windowsControllerHandoffInputs(hermesRoot, { kind: "hermes", handoffSha256: plan.pins.hermesHandoff }),
    resourcesArtifactRoot = extractPinnedRoot(plan.resourcesArchive, plan.resourcesName, plan.pins.resources, "/tmp",
      plan, 8, 512 * 1024 ** 2),
    resourcesRoot = path.join(resourcesArtifactRoot, "resources"),
    resources = verifyJitResources(resourcesRoot, "x86_64-w64-windows-gnu"),
    nativeJitTools = admitWindowsJitNativeTools(resourcesArtifactRoot, plan.suffix);
  const { linux, dpcpp } = plan, git = fs.realpathSync("/usr/bin/git");
  if (linux.source !== sourceRoot || dpcpp.root !== dpcppRoot) { throw new Error("Restored source/DPC++ roots are not canonical for this run"); }
  const sourceReceipts = ciSources.verifyLinuxSources({ env }, linux, git); verifyPreparedSdkSources(linux.compilerPreparedReceipt, "compiler");
  if (nativeJitTools.source.receiptFile !== linux.compilerPreparedReceipt ||
      nativeJitTools.source.receiptSha256 !== fileHash(linux.compilerPreparedReceipt) ||
      sourceReceipts.compilerPreparedReceipt?.prepared?.dpcpp?.revision !== nativeJitTools.source.commit) {
    throw new Error("Windows JIT native TableGen tools differ from the admitted same-run DPC++ source receipt");
  }
  dpcppInputs.auditDpcppCudaInputs(dpcpp, readBuildJson(dpcpp.manifest), plan.pins.dpcppManifest);
  const original = [ plan.sourceArchive, plan.dpcppArchive, plan.toolsArchive, plan.hermesArchive, plan.resourcesArchive,
      sourceRoot, dpcppRoot, toolsRoot, hermesRoot, resourcesArtifactRoot ],
    check = pinInputs(original, plan.jobDeadlineEpoch),
    composed = composeWindowsInputs(env, tools, plan.pins.hermesHandoff, hostSdkDeadline(plan, 10 * 60 * 1000)),
    host = windowsHostSdkInputs(plan.windowsSdk, composed.windowsSdkPins),
    descriptorPin = stableFile(plan.descriptor, composed.descriptorSha, 8 << 20, "Windows controller descriptor"),
    { prepareWindowsJitToolchain, validateWindowsJitDescriptor } = require("./prepare-native-jit-toolchain"),
    descriptor = validateWindowsJitDescriptor(readBuildJson(plan.descriptor));
  check(plan.jobDeadlineEpoch);
  if (hermes.kind !== "hermes") { throw new Error("Windows JIT requires the current Hermes source handoff"); }
  const { intelRuntime } = hermes;
  if (!intelRuntime) { throw new Error("Windows JIT requires the current Hermes Intel runtime handoff"); }
  validateWindowsJitDescriptorInputs(descriptor, { sdkRoot: host.sdkRoot, sdk: host.sdk, tools, intelRuntime });
  const compiler = canonicalIntelCompiler(), checkComposed = pinInputs(composed.inputs, plan.jobDeadlineEpoch);
  const version = spawnSync(compiler, [ "--version" ], { env: childEnvironment(env), encoding: "utf8", timeout: remaining(plan, 30000), maxBuffer: 1 << 20 });
  if (version.error || version.signal || version.status !== 0 || !/2026\.2/.test(version.stdout || "")) {
    throw new Error("Selected Windows JIT host compiler is not Intel 2026.2", { cause: version.error });
  }
  if (descriptor.tools.clangResourceInclude !== "/opt/intel/oneapi/compiler/2026.2/lib/clang/23/include") {
    throw new Error("Windows JIT host compiler/resource headers differ from the pinned Intel 2026.2 runtime");
  }
  const nativeInputs = windowsJitNativeToolInputs(nativeJitTools);
  for (const row of nativeInputs) {
    stableFile(row.file, row.sha256, row.label.includes("tblgen") ? 512 * 1024 ** 2 : 8 << 20, row.label);
  }
  const toolchainResult = prepareWindowsJitToolchain(plan.descriptor, dpcpp.dpcppRoot, path.join(nativeJitTools.toolRoot, "bin"), plan.toolchain,
      { ...env, MOM_AOT_BUILD_ONLY: "1" }, { cc: compiler, cxx: compiler }), toolchainInputs = Object.keys(toolchainResult.inputs);
  if (toolchainResult.inputs[nativeJitTools.files.clangTableGen] !== nativeJitTools.hashes.clangTableGenSha256 ||
      toolchainResult.inputs[nativeJitTools.files.llvmTableGen] !== nativeJitTools.hashes.llvmTableGenSha256) {
    throw new Error("Windows JIT toolchain selected different native TableGen binaries");
  }
  const allowedRoots = [ path.resolve(__dirname, ".."), sourceRoot, dpcppRoot, resourcesRoot, resourcesArtifactRoot,
    tools.toolRoot, hermesRoot, nativeJitTools.toolRoot,
    plan.windowsSdk, plan.descriptor.slice(0, plan.descriptor.lastIndexOf(path.sep)), plan.toolchain,
    path.dirname(descriptor.tools.lldLink), "/opt/intel/oneapi/compiler/2026.2", "/usr/bin" ];
  const generated = composeWindowsJitConfig(plan, { linux, dpcpp, compiler, nativeJitTools, toolchainResult }),
    config = validateWindowsJitConfig(generated, { sources: linux.compilerPreparedReceipt, sdk: dpcpp.dpcppRoot,
      resources: resourcesRoot, toolchain: path.join(plan.toolchain, "toolchain.cmake"), compiler,
      jobs: Number(ciJob.ciBuildJobs(env)), requiredInputs: [ plan.descriptor, ...toolchainInputs, ...nativeInputs.map(row => row.file) ], allowedRoots });
  if (!resources.inputs[path.join(resourcesRoot, "manifest.json")] || descriptorPin.sha256 !== composed.descriptorSha ||
      fileHash(plan.descriptor) !== descriptorPin.sha256 || !fs.existsSync(tools.sourceArchive) || !fs.existsSync(dpcpp.dpcppRoot)) {
    throw new Error("Windows JIT current-run source/tool/resource admission is incomplete");
  }
  check(plan.jobDeadlineEpoch);
  checkComposed(plan.jobDeadlineEpoch);
  return { config, inputs: [ ...original, ...composed.inputs ]};
}

/** @param {string} file */
function freshWorkflowFile(file) {
  const stat = fs.lstatSync(file);
  if (!path.isAbsolute(file) || !stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1 || stat.size !== 0 || fs.realpathSync(file) !== file) {
    throw new Error("GitHub workflow outputs must be fresh canonical regular files");
  }
  return stat;
}

/** @param {import("./ci/chain").ChainContext} context
 * @param {() => NodeJS.ProcessEnv} phaseEnvironment */
function runWindowsJitCiJob(context, phaseEnvironment) {
  const first = windowsJitCiJobPlan("configure", phaseEnvironment());
  if ([ first.root, first.archive, first.config, first.toolchain, first.windowsSdk, path.dirname(first.descriptor) ]
    .some(file => fs.lstatSync(file, { throwIfNoEntry: false }))) { throw new Error("Windows JIT output state is not fresh"); }
  first.reportFiles.forEach(freshWorkflowFile);
  for (const [ file, pin ] of [[ first.sourceArchive, first.pins.source ], [ first.dpcppArchive, first.pins.dpcpp ],
    [ first.toolsArchive, first.pins.tools ], [ first.hermesArchive, first.pins.hermes ], [ first.resourcesArchive, first.pins.resources ]]) {
    ciTar.admitPinnedArchive(file || "", pin || "");
  }
  // Toolchain bin aliases and case-folded import names point into the admitted SDK and Hermes roots.
  const { config, inputs } = admitInputs(first), generated = writeWindowsJitConfig(first, config),
    checkInputs = pinInputs([ ...inputs, first.toolchain, first.config ], first.jobDeadlineEpoch),
    { compile } = jitWorkspace(first.output, phase => auditJitCompilerState(first.output, config, phase)),
    records = [ "ci-run-deadline.json" ], recordPaths = () => records.map(name => path.join(first.root, name));
  fs.mkdirSync(first.root, { mode: 0o700 });
  const verifyRoot = privateWorkspace(first.root);
  writeJsonExclusive(path.join(first.root, "ci-run-deadline.json"), { version: 1, runDeadlineEpoch: first.runDeadlineEpoch }, 0o444);
  let checkRecords = pinInputs(recordPaths(), first.jobDeadlineEpoch);
  /** @param {string} epoch */
  function verify(epoch) {
    verifyRoot();
    checkRecords(epoch);
    checkInputs(epoch);
  }
  for (const stage of jitPhases) {
    const plan = stage === "configure" ? first : windowsJitCiJobPlan(stage, phaseEnvironment()), epoch = plan.jobDeadlineEpoch;
    const record = "ci-job-deadline-" + plan.jobId + ".json";
    verify(epoch);
    verifyBuildDirectoryEntries(first.root, stage === "configure" ? records : [ "sdk", ...records ], "Windows JIT predecessor");
    records.push(record);
    writeJsonExclusive(path.join(first.root, record), { version: 1, job: plan.jobId,
      deadlineEpoch: epoch, runDeadlineEpoch: first.runDeadlineEpoch }, 0o444);
    checkRecords = pinInputs(recordPaths(), epoch);
    checkSpace(first.runnerTemp);
    compile(stage, epoch, () => {
      ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(epoch, stage === "configure" ? "configure" : "build", Date.now(), first.runDeadlineEpoch);
      runNodeProcessGroup("scripts/build-native-jit-sdk.js", [ first.config, first.output, stage ], childEnvironment(plan.environment),
        remaining(plan, childLimitMs, 8 * 60 * 1000));
      verify(epoch);
    });
    verifyBuildDirectoryEntries(first.root, [ "sdk", ...records ], "Windows JIT work root");
    checkSpace(first.runnerTemp);
    ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(epoch, "outputs", Date.now(), first.runDeadlineEpoch);
    if (stage === "link") {
      const state = inventory(first.root, Number(epoch) * 1000);
      checkSpace(first.runnerTemp, state.archiveUpperBound);
      return sealArtifacts(context, epoch, { state_bundle: first.archive }, files => {
        const packed = ciTar.packState(files.state_bundle, "/tmp", [ first.rootName ], remaining(plan, 10 * 60 * 1000)),
          archive = stableFile(files.state_bundle, "", maxArchiveBytes, "Packed Windows JIT build state");
        if (packed.bytes !== archive.bytes || packed.bytes > state.archiveUpperBound ||
            state.digest !== inventory(first.root, Number(epoch) * 1000).digest) {
          throw new Error("Windows JIT state changed or exceeded bounds during sealing");
        }
        stableFile(first.config, generated.sha256, maxConfigBytes, "Generated Windows JIT configuration");
        checkSpace(first.runnerTemp);
        ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(epoch, "outputs", Date.now(), first.runDeadlineEpoch);
        return { state_bundle_sha256: archive.sha256, config_sha256: generated.sha256 };
      }, { config: first.config });
    }
  }
  throw new Error("Windows JIT chain ended before link");
}

module.exports = { windowsJitCiJobPlan, validateWindowsJitConfig, composeWindowsJitConfig, writeWindowsJitConfig,
  validateWindowsJitDescriptorInputs, runWindowsJitCiJob };
