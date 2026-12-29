"use strict";

// Continue admitted compiler, OpenMP and ROCm source SDKs through the public static ACPP builder.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const local = require("./build-local-native-sdk"), rocm = require("./build-local-native-rocm-sdk"),
  ciSources = require("./native-ci-linux-sources"),
  { acppSdkRoots, acppCudaHipSdkBuildCommand, assertAcppCudaHipSdk } = require("./native-ci-linux-rocm");
const { nativeStaticRuntimeInputs } = require("./native-release-sdk-inputs");
const { syclRevision } = require("./native-sycl-inputs");
const { auditOpenmpSdk, openmpBuildTools } = require("./native-ci-linux-sources");
const { archiveName } = require("./native-llvm-sdk");
const { verifyLinuxSysrootRecord } = require("./native-linux-sysroot");
const { buildScopes, existingEntry, canonicalBuildDirectory, canonicalBuildFile, hasExactBuildFields, fileHash, readBuildJson,
  readBuildJsonSnapshot, validateNamedTools, writeJsonExclusive, checkBuild, canonicalFile,
  runCliMain } = require("./build-source-inputs");
const { generatedIncludeInventory } = require("./run-native-windows-gpu-ci");

const repo = fs.realpathSync(path.resolve(__dirname, ".."));

const stage = local.compilerStage(__filename, "ACPP SDK", "Local Linux static ACPP SDK build-only slice",
  [ "git", "cmake", "ninja", "cc", "cxx" ]);

/** @param {string} name */ const producer = name => path.join(repo, "scripts", name);

/** ACPP source and SDK paths are stable workspace outputs; interrupted outputs are never removed.
 * @param {string} workspace */
function localAcppSdkPaths(workspace) {
  checkBuild(local.canonicalAbsolute(workspace), "Local ACPP SDK workspace must be a canonical absolute path");
  return { workspace, ...local.localPaths(workspace, {
    fetch: "acpp-fetch", rootsFile: "acpp-fetch/roots.json", fetchReceipt: "acpp-fetch/fetch.json",
    prepared: "acpp-sources", preparedReceipt: "acpp-sources/sources.json", preparedCheckout: "acpp-sources/acpp",
    sdk: "acpp-cuda-hip-sdk", sdkReceipt: "acpp-cuda-hip-sdk/result.json",
  }) };
}

/** Build the local context from stable workspace paths and the ROCm stage's exact result schema.
 * Reuse flags are informational; all producer receipts are re-admitted before use.
 * @param {string} workspace @param {ReturnType<typeof rocm.buildLocalLinuxRocmSdk>} [rocmResult] */
function localAcppSdkContextFromWorkspace(workspace, rocmResult) {
  const compiler = local.localCompilerContextFromWorkspace(workspace),
    rocmState = rocm.localRocmSdkContext({ source: compiler.source }),
    paths = localAcppSdkPaths(workspace), rocmPaths = rocmState.paths;
  const currentRocm = rocmResult || rocm.rocmSdkResult(rocmState, {
    reusedSources: Boolean(existingEntry(rocmPaths.source)),
    reusedComgr: Boolean(existingEntry(rocmPaths.sdkRoot)),
    reusedHost: Boolean(existingEntry(rocmPaths.runtimeOutput)),
  });
  return { ...compiler, rocm: currentRocm, paths };
}

/** Require the real compiler and ROCm stage path results from one marked workspace.
 * @param {unknown} value */
function localAcppSdkContext(value) {
  checkBuild(hasExactBuildFields(value, [ "inputs", "paths", "rocm", "source" ]),
    "Local ACPP SDK needs only admitted compiler inputs and the ROCm SDK result");
  const context = /** @type {{source:unknown,inputs:unknown,rocm:unknown,paths:unknown}} */ (value),
    mismatch = "Local ACPP SDK inputs do not match the exact admitted workspace paths and ROCm result",
    compiler = local.admitCompilerContext(context.source, context.inputs, "ACPP SDK", mismatch),
    workspace = compiler.source.workspace, expectedPaths = localAcppSdkPaths(workspace),
    rocmState = rocm.localRocmSdkContext({ source: compiler.source }),
    result = /** @type {ReturnType<typeof rocm.buildLocalLinuxRocmSdk> | undefined} */ (context.rocm);
  if (!isDeepStrictEqual(context.paths, expectedPaths) || !result ||
      !isDeepStrictEqual(result, rocm.rocmSdkResult(rocmState, result.reused))) { throw new Error(mismatch); }
  const reused = result.reused;
  checkBuild(reused && hasExactBuildFields(reused, [ "reusedComgr", "reusedHost", "reusedSources" ]) &&
    !Object.values(reused).some(flag => typeof flag !== "boolean"),
  "Local ACPP SDK received an invalid ROCm reuse record");
  return { workspace, ...compiler, rocm: result, paths: expectedPaths, rocmContext: rocmState };
}

/** Require current compiler, CUDA, source, OpenMP and source-built ROCm receipts before ACPP work.
 * @param {unknown} context @param {ReturnType<typeof localAcppSdkTools>} tools
 * @param {import("./build-local-native-sdk").CompilerInputAuditors & {
 *   auditRocm?:typeof rocm.auditLocalRocmSdkInputs}} [dependencies] */
function auditLocalAcppSdkInputs(context, tools, dependencies = {}) {
  const selected = localAcppSdkContext(context), support = selected.support,
    cuda = local.auditLocalCompilerInputs(support, dependencies),
    rocmAudit = (dependencies.auditRocm || rocm.auditLocalRocmSdkInputs)(selected.rocmContext,
      { cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake }),
    openmp = auditOpenmpSdk({ source: support.buildInputs, archive: path.join(support.buildInputs, archiveName),
      sdkRoot: support.openmpSdk }, openmpBuildTools()),
    sourceState = { source: selected.paths.fetch, preparedReceipt: selected.paths.preparedReceipt,
      preparedCheckout: selected.paths.preparedCheckout };
  checkBuild(!canonicalBuildDirectory(selected.paths.prepared, "Local ACPP prepared source output", true) ||
    canonicalBuildDirectory(selected.paths.fetch, "Local ACPP fetch output", true),
  "Prepared ACPP sources exist without their original fetch cohort; preserve the workspace");
  if (canonicalBuildDirectory(selected.paths.prepared, "Local ACPP prepared source output", true)) {
    ciSources.verifyAcppSource({ env: process.env }, sourceState, tools.git);
  }
  return { cuda, rocm: rocmAudit, openmp, sourceState };
}

/** @param {ReturnType<typeof localAcppSdkContext>} selected */
function acppInputs(selected) {
  return { acpp: selected.paths, cudaInputs: selected.inputs, sdkRoot: selected.paths.sdk,
    ...acppSdkRoots(path.join(selected.source.llvmSdk, "sdk"), selected.rocm.rocmSdk, selected.rocm.comgrReceipt,
      selected.rocm.resources, selected.support.openmpSdk) };
}

/** Forward the admitted roots to the public static-SYCL builder, which owns the build plan.
 * @param {unknown} context @param {ReturnType<typeof localAcppSdkTools>} tools
 * @param {NodeJS.ProcessEnv} [environment] */
function localAcppSdkBuildCommand(context, tools, environment = process.env) {
  const directories = [ ...new Set([ tools.cmake, tools.ninja, tools.git ].map(file => path.dirname(file))) ];
  return acppCudaHipSdkBuildCommand(acppInputs(localAcppSdkContext(context)), tools,
    { ...environment, PATH: [ ...directories, environment["PATH"] || "" ].filter(Boolean).join(path.delimiter) },
    String(local.localBuildJobs(environment)));
}

/** Bind the public receipt reader's files to the same local CUDA/HIP, OpenMP and source roots.
 * @param {unknown} context @param {ReturnType<typeof nativeStaticRuntimeInputs>} sdk
 * @param {any} record @param {ReturnType<typeof localAcppSdkTools>} tools
 * @param {ReturnType<typeof local.auditLocalCompilerInputs>} cuda
 * @param {ReturnType<typeof auditLocalAcppSdkInputs>} inputs */
function assertLocalAcppSdkBindings(context, sdk, record, tools, cuda, inputs) {
  const selected = localAcppSdkContext(context), paths = selected.paths, rocmResult = selected.rocm,
    comgr = inputs.rocm.comgr.comgr.sdk, openmp = inputs.openmp,
    cudaStatic = cuda.cuda?.staticRuntime, fingerprints = record.fingerprints, libraryHashes = record.libraries,
    hipLibraries = [ "libamdhip64.a", "libhiprtc.a", "libhsakmt-staticdrm.a", "libelf.a", "libdrm_amdgpu.a", "libdrm.a", "libnuma.a" ]
      .map(name => path.join(rocmResult.rocmSdk, "lib", name)), hsaRuntime = path.join(rocmResult.rocmSdk, "lib/libhsa-runtime64.a");
  const message = "Local ACPP SDK does not bind the exact admitted CUDA/HIP, OpenMP and source roots";
  assertAcppCudaHipSdk(acppInputs(selected), record, sdk, tools, cuda, message);
  const expectedTopLevel = [ "backend", "buildOnly", "compilerVersions", "cudaVersion", "fingerprints", "hostCompilerInputs", "hostCompilers", "inputs", "libraries", "publicationQualified", "recipe", "revision", "scope", "sysroot", "version" ];
  checkBuild(hasExactBuildFields(record, expectedTopLevel) && record.version === 1 && record.backend === "cuda-hip" &&
    record.buildOnly === true && record.publicationQualified === false && record.cudaVersion === 12090 &&
    record.revision === syclRevision && record.inputs?.source === paths.preparedCheckout &&
    record.inputs.build === path.join(paths.sdk, "build") && record.inputs.cxx === path.join(selected.source.llvmSdk, "sdk/bin/clang++") &&
    sdk.receipt === paths.sdkReceipt && cudaStatic && comgr && openmp &&
    isDeepStrictEqual(record.inputs.comgr, comgr) && isDeepStrictEqual(sdk.comgr, comgr) &&
    comgr.archive === path.join(rocmResult.comgrSdk, "build/libamd_comgr.a") &&
    rocmResult.rocmSdk === inputs.rocm.audit.sdk.prefix && sdk.openmp?.archive === openmp.archive &&
    record.inputs.libraries.includes(comgr.archive) && sdk.libraries.includes(comgr.archive) &&
    libraryHashes[comgr.archive] === fileHash(comgr.archive) && sdk.files[comgr.archive] === fileHash(comgr.archive) &&
    record.inputs.links.includes(hsaRuntime) && sdk.links.includes(hsaRuntime) &&
    fingerprints?.[hsaRuntime] === fileHash(hsaRuntime) && sdk.files[hsaRuntime] === fileHash(hsaRuntime) &&
    record.inputs.libraries?.length === sdk.libraries.length &&
    hipLibraries.every(file => record.inputs.libraries.includes(file) && sdk.libraries.includes(file) &&
      sdk.files[file] === fileHash(file) && libraryHashes[file] === fileHash(file)) &&
    [ "cuda.h", "cuda_runtime_api.h" ].every(name => {
      const file = path.join(selected.inputs.cudaRoot, "include", name), digest = cuda.cuda?.headers?.files?.[name];
      return typeof digest === "string" && sdk.files[file] === digest;
    }) &&
    !Object.values(cudaStatic).some(row => !row || !record.inputs.libraries.includes(row.path) ||
      libraryHashes?.[row.path] !== row.sha256 || fingerprints?.[row.path] !== row.sha256 ||
        sdk.files[row.path] !== row.sha256),
  message);
  verifyLinuxSysrootRecord(record.sysroot, "Local ACPP SDK");
  return sdk;
}

/** Re-admit the build-only public ACPP output; no runtime proof, GPU execution or publication.
 * @param {unknown} context @param {ReturnType<typeof localAcppSdkTools>} tools
 * @param {{auditInputs?:typeof auditLocalAcppSdkInputs,readSdk?:typeof nativeStaticRuntimeInputs}} [dependencies] */
function auditLocalAcppSdk(context, tools, dependencies = {}) {
  const selected = localAcppSdkContext(context), inputs = (dependencies.auditInputs || auditLocalAcppSdkInputs)(context, tools),
    record = readBuildJson(selected.paths.sdkReceipt), sdk = (dependencies.readSdk || nativeStaticRuntimeInputs)(selected.paths.sdkReceipt,
      { openmpSdkRoot: selected.support.openmpSdk });
  return assertLocalAcppSdkBindings(context, sdk, record, tools, inputs.cuda, inputs);
}

/** The static-runtime receipt does not fingerprint the separately loaded compiler
 * plugin/generated headers. Capture this closure only after a fresh public build;
 * warm caches must match the original capture, never bless their current bytes.
 * @param {ReturnType<typeof localAcppSdkContext>} selected */
function localAcppGpuArtifacts(selected) {
  const plugin = path.join(selected.paths.sdk, "build/src/compiler/libacpp-clang.so"),
    generatedInclude = path.join(selected.paths.sdk, "build/include"),
    stat = canonicalBuildFile(plugin, "Local ACPP compiler plugin", 128 << 20);
  const generated = generatedIncludeInventory(generatedInclude);
  if (!generated.some(row => row.path === "hipSYCL/common/config.hpp")) { throw new Error("Local ACPP generated headers omit config.hpp"); }
  return { version: 1, receiptSha256: fileHash(selected.paths.sdkReceipt),
    plugin: { path: plugin, bytes: stat.size, sha256: fileHash(plugin) }, generatedInclude, generated };
}

/** Read-only admission for GPU factory inputs; callers first admit the public SDK.
 * @param {unknown} context */
function admitLocalAcppGpuArtifacts(context) {
  const selected = localAcppSdkContext(context), file = path.join(selected.workspace, "acpp-gpu-artifacts.json");
  try { canonicalFile(file, "Local ACPP GPU artifact capture", { singleLink: true, maxBytes: 1 << 20 }); } catch (cause) {
    throw new Error("Local ACPP GPU artifact capture is missing or unsafe; preserve the workspace and rebuild explicitly", { cause });
  }
  const current = localAcppGpuArtifacts(selected), { value, sha256: captureSha256 } = readBuildJsonSnapshot(file, 1 << 20);
  checkBuild(isDeepStrictEqual(value, current), "Local ACPP plugin or generated headers differ from their original build capture");
  return { ...current, capture: file, captureSha256 };
}

/** @param {unknown} value @returns {{git:string,cmake:string,ninja:string,cc:string,cxx:string}} */
function localAcppSdkTools(value) {
  checkBuild(hasExactBuildFields(value, stage.names),
    "Local ACPP SDK requires the exact pinned Git, CMake, Ninja and host compiler tools");
  return validateNamedTools(value, stage.names,
    "Local ACPP SDK tools must be canonical absolute paths",
    local.canonicalAbsolute);
}

/** Fetch/prepare only the pinned ACPP source tree; never repair partial outputs.
 * @param {unknown} context @param {ReturnType<typeof localAcppSdkTools>} tools
 * @param {NodeJS.ProcessEnv} env @param {typeof local.runCommand} run */
function prepareLocalAcppSources(context, tools, env, run) {
  const selected = localAcppSdkContext(context), paths = selected.paths, fetchExisted = canonicalBuildDirectory(paths.fetch, "Local ACPP fetch output", true),
    preparedExisted = canonicalBuildDirectory(paths.prepared, "Local ACPP prepared source output", true);
  checkBuild(!preparedExisted || fetchExisted,
    "Prepared ACPP sources exist without their original fetch cohort; preserve the workspace");
  if (!fetchExisted) {
    run(process.execPath,
      [ producer("fetch-native-sdk-sources.js"), "acpp", tools.git, paths.fetch, "--allow-network" ],
      { label: "Pinned ACPP source acquisition", env, cwd: repo });
  }
  if (!preparedExisted) {
    run(process.execPath, [ producer("prepare-native-sdk-sources.js"), "acpp", paths.rootsFile, paths.prepared ],
      { label: "Offline ACPP source preparation", env, cwd: repo });
  }
  ciSources.verifyAcppSource({ env }, { source: paths.fetch, preparedReceipt: paths.preparedReceipt,
    preparedCheckout: paths.preparedCheckout }, tools.git);
  return { sources: fetchExisted, prepared: preparedExisted };
}

/** Run only from the internal memory-limited entry; builds a new SDK or audits an existing one.
 * @param {unknown} context @param {unknown} tools @param {{verifyScope?:()=>unknown,run?:typeof local.runCommand,
 * auditInputs?:typeof auditLocalAcppSdkInputs,auditSdk?:typeof auditLocalAcppSdk}} [dependencies] */
function runLocalAcppSdkChild(context, tools, dependencies = {}) {
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  const selected = localAcppSdkContext(context), suppliedTools = localAcppSdkTools(tools), env = { ...process.env, MOM_AOT_BUILD_ONLY: "1" },
    expectedTools = stage.select(local.localTools(env)),
    run = dependencies.run || local.runCommand, auditInputs = dependencies.auditInputs || auditLocalAcppSdkInputs,
    auditSdk = dependencies.auditSdk || auditLocalAcppSdk;
  if (!isDeepStrictEqual(suppliedTools, expectedTools)) { throw new Error("Local ACPP SDK internal tools differ from the current pinned tool selection"); }
  auditInputs(context, suppliedTools);
  const sources = prepareLocalAcppSources(context, suppliedTools, env, run), outputExisted = canonicalBuildDirectory(selected.paths.sdk, "Local ACPP SDK output", true),
    capture = path.join(selected.workspace, "acpp-gpu-artifacts.json");
  checkBuild(outputExisted || !existingEntry(capture),
    "Local ACPP GPU capture exists without its SDK; preserve the workspace and investigate");
  if (!outputExisted) {
    const command = localAcppSdkBuildCommand(context, suppliedTools, env);
    run(process.execPath, [ path.join(repo, command.script), ...command.args ],
      { label: "Static combined CUDA/HIP ACPP SDK", env: command.env, cwd: repo });
  }
  auditSdk(context, suppliedTools);
  if (!outputExisted) { writeJsonExclusive(capture, localAcppGpuArtifacts(selected), 0o600); }
  admitLocalAcppGpuArtifacts(context);
  return { workspace: selected.workspace, sources: selected.paths.preparedCheckout, sdk: selected.paths.sdk,
    reused: { ...sources, sdk: outputExisted }, ...buildScopes.buildOnly };
}

/** Build or re-admit the static CUDA+HIP ACPP SDK under the MOM_BUILD_JOBS-sized no-swap scope.
 * @param {unknown} context @param {import("./build-local-native-sdk").StageDependencies} [dependencies] */
function buildLocalLinuxAcppSdk(context, dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local Linux ACPP SDK currently requires Linux x64"); }
  const selected = localAcppSdkContext(context), { runnerTools, invoke } = local.localStageRunner(dependencies),
    tools = localAcppSdkTools(stage.select(runnerTools)),
    before = {
      sources: canonicalBuildDirectory(selected.paths.fetch, "Local ACPP fetch output", true), prepared: canonicalBuildDirectory(selected.paths.prepared, "Local ACPP prepared source output", true),
      sdk: canonicalBuildDirectory(selected.paths.sdk, "Local ACPP SDK output", true) };
  stage.launch(invoke, selected.workspace, tools);
  return { workspace: selected.workspace, sources: selected.paths.preparedCheckout, sdk: selected.paths.sdk,
    reused: before, ...buildScopes.buildOnly };
}

/** @param {string[]} argv @param {()=>unknown} [verifyScope]
 * @param {Parameters<typeof runLocalAcppSdkChild>[2]} [dependencies] */
function main(argv, verifyScope = local.verifyCurrentMemoryScope, dependencies = {}) {
  return stage.cli(argv, verifyScope,
    workspace => buildLocalLinuxAcppSdk(localAcppSdkContextFromWorkspace(workspace)),
    (workspace, tools) => runLocalAcppSdkChild(localAcppSdkContextFromWorkspace(workspace), tools, { ...dependencies, verifyScope }));
}

runCliMain(require.main === module, main);

module.exports = { selectAcppTools: stage.select, localAcppSdkPaths, localAcppSdkContextFromWorkspace, localAcppSdkContext,
  localAcppSdkBuildCommand, auditLocalAcppSdkInputs, assertLocalAcppSdkBindings, auditLocalAcppSdk,
  prepareLocalAcppSources, admitLocalAcppGpuArtifacts, buildLocalLinuxAcppSdk, main };
