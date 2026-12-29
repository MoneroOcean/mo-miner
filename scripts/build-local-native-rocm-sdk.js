"use strict";

// Continue an admitted local Linux LLVM slice through the public CPU-only ROCm producers.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"),
  { isDeepStrictEqual } = require("node:util");
const local = require("./build-local-native-sdk"), ciRocm = require("./native-ci-linux-rocm"),
  ciSources = require("./native-ci-linux-sources"), rocmProducer = require("./build-native-rocm-host-runtime");
const { buildScopes, commandSucceeded, isPlainFile, existingEntry, regularFile, canonicalBuildDirectory,
  hasExactBuildFields, hasBuildDirectoryEntries, fileHash, scriptIdentity, readBuildJson, writeJsonExclusive,
  toolFingerprints, checkBuild, sha256Text, runChecked, containedPath, runCliMain } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { buildLibdrmSdk } = require("./native-ci-linux-sources");
const { applyLinuxSysrootEnvironment } = require("./native-linux-sysroot");
const { sdkSourceFiles, verifyPreparedRoots } = require("./prepare-native-sdk-sources");
const { verifyLinuxLlvmAdmission } = require("./build-native-llvm-sdk");
const { hipHeaderOutputs, validateHipHeaders } = require("./native-rocm-hip-headers");
const { isStaticArchive } = require("./native-audit");

const repo = fs.realpathSync(path.resolve(__dirname, "..")), oneapiCompilerRoot = "/opt/intel/oneapi/compiler",
  hostPrerequisiteMessage = "ROCm host SDK needs the pinned Python 3.12.3 / CppHeaderParser 2.7.4 / PLY 3.11 environment, meson for the pinned libdrm source build, and the GL/EGL/X11 development headers; install/validate these explicitly before retrying (this local command never invokes sudo or APT).";

const stage = local.compilerStage(__filename, "ROCm SDK", "Local Linux ROCm/COMGR and host SDK build-only slice",
  [ "cmake", "cc", "cxx" ]);

/** Stable workspace-owned ROCm roots; no CI run IDs, /tmp transports, or generation directories.
 * @param {string} workspace */
function localRocmSdkPaths(workspace) {
  ensure(typeof workspace === "string" && path.isAbsolute(workspace) && path.resolve(workspace) === workspace,
    "Local ROCm SDK workspace must be a canonical absolute path");
  const source = path.join(workspace, "rocm-sources"), hipHeadersRoot = path.join(workspace, "rocm-hip-headers");
  return { workspace, ...ciSources.rocmSourceFiles(source), ...hipHeaderOutputs(hipHeadersRoot), ...local.localPaths(workspace, {
    resourcesRoot: "rocm-resources", sdkRoot: "rocm-comgr-sdk", resourcesConfig: "rocm-resources-config.json",
    hostSdkRoot: "rocm-host-sdk", runtimeOutput: "rocm-host-sdk/runtime", hostConfig: "rocm-host-sdk/rocm-host.json",
    libdrmSource: "libdrm-fetch", libdrmSdk: "libdrm-sdk",
    comgrAdmission: "rocm-comgr-admission.json", hostAdmission: "rocm-host-admission.json",
  }) };
}

/** Construct the single accepted input context from a completed source/LLVM workspace.
 * @param {string} workspace */
function localRocmSdkContextFromWorkspace(workspace) {
  return { source: local.localCompilerContextFromWorkspace(workspace).source };
}

/** Reject fabricated, redirected, or cross-workspace prior-stage results. Also accepts this
 * function's own result (callers pass it on to the auditors), re-validating its source paths.
 * @param {unknown} value */
function localRocmSdkContext(value) {
  ensure(hasExactBuildFields(value, [ "source" ]) || hasExactBuildFields(value, [ "paths", "source", "workspace" ]),
    "Local ROCm SDK needs only an admitted source-LLVM stage result");
  const { workspace, source } = local.admitSourceContext(/** @type {{source?:unknown}} */ (value).source,
    "Local ROCm SDK source result is incomplete",
    "Local ROCm SDK inputs do not match the exact admitted workspace paths");
  return { workspace, source, paths: localRocmSdkPaths(workspace) };
}

/** Re-admit the exact LLVM receipt and prepared compiler source root map. @param {ReturnType<typeof localRocmSdkContext>} context
 * @param {{verifyLlvm?:typeof verifyLinuxLlvmAdmission}} [dependencies] */
function verifyRocmBuildInputs(context, dependencies = {}) {
  const paths = local.supportPaths(context.workspace);
  verifyPreparedRoots(path.join(paths.compilerSources, "sources.json"), paths.compilerSources, "compiler");
  (dependencies.verifyLlvm || verifyLinuxLlvmAdmission)(paths.llvmSdk);
}

/** Recheck the common HIP package contract plus the original, still-present workspace Git trees. */
/** @param {ReturnType<typeof localRocmBuildState>} state @param {{cc:string,cxx:string,cmake:string}} tools
 * @param {string} [git] */
function auditLocalHipHeaders(state, tools, git = "/usr/bin/git") {
  canonicalBuildDirectory(state.hipHeadersRoot, "Local ROCm HIP header root");
  canonicalBuildDirectory(state.hipIncludeRoot, "Local ROCm HIP include root");
  ensure(hasBuildDirectoryEntries(state.hipHeadersRoot,
    [ "archives", "build", "cmake-configure.log", "configure-plan.json", "header-package.json", "include", "patches", "source" ]),
  "Local ROCm HIP header root has missing or unexpected producer outputs");
  for (const directory of [ state.hipCommonRoot, state.clrHipamdRoot ]) { canonicalBuildDirectory(directory, "Local ROCm HIP source export"); }
  const packageFile = path.join(state.hipHeadersRoot, "header-package.json");
  regularFile(packageFile, "ROCm HIP header package receipt", true);
  const record = validateHipHeaders(readBuildJson(packageFile), state.hipHeadersRoot, state.source, true, git),
    { hip: hipRevision, clr: clrRevision } = record.pins, include = sdkSourceFiles(state.hipIncludeRoot);
  if (!isDeepStrictEqual(record.files, include)) { throw new Error("Local ROCm HIP include inventory changed"); }
  const packagePaths = Object.keys(include).map(name => path.join(state.hipIncludeRoot, ...name.split("/")));
  for (const file of packagePaths) { regularFile(file, "ROCm HIP header package member", true); }
  canonicalBuildDirectory(state.hipPatchRoot, "ROCm HIP patch evidence root");
  const expectedConfigure = ciRocm.hipHeaderConfigureCommand(state, tools), patch = record.patch;
  ensure(isDeepStrictEqual(record.configure.command, expectedConfigure),
    "Local ROCm HIP configure receipt does not match its public configure-only recipe");
  regularFile(state.hipConfigurePlan, "ROCm HIP configure plan", true); regularFile(state.hipConfigureLog, "ROCm HIP configure log", true);
  ensure(isDeepStrictEqual(readBuildJson(state.hipConfigurePlan), { version: 1, command: expectedConfigure,
    environment: { GIT_DIR: path.join(state.source, "roots/clr") }, configureOnly: true, buildInvoked: false, installInvoked: false }),
  "Local ROCm HIP configure plan is not configure-only");
  /** @param {string} root @param {string} treeish @param {string} expected @param {string} label */
  const verifyTree = (root, treeish, expected, label) => {
    const result = runChecked(git, [ "-C", root, "ls-tree", "-rz", treeish ],
      { env: { ...process.env, GIT_ALLOW_PROTOCOL: "file", GIT_NO_LAZY_FETCH: "1" }, timeout: 60000, maxBuffer: 32 << 20 },
      "Local ROCm HIP " + label + " no longer matches its pinned Git tree");
    ensure(sha256Text(result.stdout || "") === expected, "Local ROCm HIP " + label + " no longer matches its pinned Git tree");
  };
  verifyTree(path.join(state.source, "roots/hip"), hipRevision || "", hipRevision ? record.sourceExports.hipCommon.treeSha256 : "", "common headers");
  verifyTree(path.join(state.source, "roots/clr"), clrRevision + ":hipamd", record.sourceExports.clrHipamd.treeSha256, "CLR headers");
  const original = spawnSync(git, [ "-C", path.join(state.source, "roots/clr"), "show", clrRevision + ":hipamd/CMakeLists.txt" ],
    { timeout: 60000, maxBuffer: 8 << 20 });
  if (!commandSucceeded(original) || !Buffer.isBuffer(original.stdout) ||
      sha256Text(original.stdout) !== patch.originalSha256) {
    throw new Error("Local ROCm HIP patch receipt does not bind its original pinned CLR bytes", { cause: original.error });
  }
  return { package: packageFile, packageSha256: fileHash(packageFile), include: state.hipIncludeRoot,
    files: Object.fromEntries(packagePaths.map(file => [ file, fileHash(file) ])) };
}

/** @param {string} file */
function filePin(file) { return { path: file, sha256: fileHash(file) }; }

/** Keep the local admission small; underlying public auditors recompute full producer inputs.
 * @param {ReturnType<typeof localRocmSdkContext>} context @param {{cc:string,cxx:string,cmake:string}} tools
 * @param {{hip:ReturnType<typeof auditLocalHipHeaders>,comgr:unknown}} admitted */
function localComgrAdmission(context, tools, admitted) {
  const state = localRocmBuildState(context);
  return { version: 1, target: "linux-rocm-comgr", roots: { source: state.source, llvm: state.llvmSdk, hip: state.hipHeadersRoot,
    resources: state.resourcesRoot, sdk: state.sdkRoot }, inputs: {
    fetchReceipt: filePin(state.fetchReceipt), rootsReceipt: filePin(state.rootsFile), parserReceipt: filePin(state.pythonSourceReceipt),
    compilerSources: filePin(path.join(context.source.compilerSources, "sources.json")),
    llvmReceipt: filePin(path.join(context.source.llvmSdk, "result.json")), tools: toolFingerprints(tools) },
  hip: admitted.hip, resourcesReceipt: filePin(path.join(state.resourcesRoot, "result.json")),
  sdkReceipt: filePin(path.join(state.sdkRoot, "result.json")), ...buildScopes.buildOnly };
}

/** @param {ReturnType<typeof localRocmSdkContext>} context */
function localRocmBuildState(context) {
  const p = context.paths;
  return { ...ciSources.rocmSourceFiles(p.source), ...hipHeaderOutputs(p.hipHeadersRoot),
    llvmSdk: path.join(context.source.llvmSdk, "sdk"),
    resourcesRoot: p.resourcesRoot, resourcesConfig: p.resourcesConfig, sdkRoot: p.sdkRoot };
}

/** Admit canonical local receipt files before the public verifier parses them.
 * @param {ReturnType<typeof localRocmSdkPaths>} paths @param {NodeJS.ProcessEnv} env @param {string} git
 * @param {typeof ciSources.verifyRocmSources} [verify] */
function verifyLocalRocmSources(paths, env, git, verify = ciSources.verifyRocmSources) {
  canonicalBuildDirectory(paths.source, "Local pinned ROCm source cohort");
  regularFile(paths.fetchReceipt, "Pinned ROCm source fetch receipt", true);
  regularFile(paths.rootsFile, "Pinned ROCm source roots receipt", true);
  canonicalBuildDirectory(paths.pythonSourceRoot, "Pinned ROCm parser source directory");
  regularFile(paths.pythonArchive, "Pinned ROCm parser source archive", true);
  regularFile(paths.pythonSourceReceipt, "Pinned ROCm parser source receipt", true);
  return verify({ env }, ciSources.rocmSourceFiles(paths.source), git);
}

/** Validate every input through the existing public source/LLVM and ROCm auditors. @param {ReturnType<typeof localRocmSdkContext>} context
 * @param {{cc:string,cxx:string,cmake:string}} tools
 * @param {{verifyInputs?:typeof verifyRocmBuildInputs,verifySources?:typeof ciSources.verifyRocmSources,
 *   auditComgr?:typeof ciRocm.auditRocmComgrSdk}} [dependencies] */
function auditLocalRocmComgrInputs(context, tools, dependencies = {}) {
  const selected = localRocmSdkContext(context), state = localRocmBuildState(selected), git = "/usr/bin/git",
    env = { ...process.env, MOM_AOT_BUILD_ONLY: "1" };
  (dependencies.verifyInputs || verifyRocmBuildInputs)(selected);
  verifyLocalRocmSources(selected.paths, env, git, dependencies.verifySources || ciSources.verifyRocmSources);
  const hip = auditLocalHipHeaders(state, tools, git), comgr = (dependencies.auditComgr || ciRocm.auditRocmComgrSdk)(state, tools),
    expected = localComgrAdmission(selected, tools, { hip, comgr });
  return { context: selected, state, hip, comgr, receipt: expected };
}

/** Build the exact public host-runtime configuration without provisioning packages or Python modules.
 * @param {ReturnType<typeof localRocmSdkContext>} context */
function localRocmHostState(context) {
  const state = localRocmBuildState(context), p = context.paths;
  return { ...state, runtimeOutput: p.runtimeOutput, hostSdkRoot: p.hostSdkRoot, configFile: p.hostConfig,
    libdrmSource: p.libdrmSource, libdrmSdk: p.libdrmSdk };
}

/** This check is intentionally non-mutating; the public builder performs exact hash/version admission.
 * @param {Pick<ReturnType<typeof ciRocm.rocmHostBuildTools>, "python3">} tools @param {NodeJS.ProcessEnv} env */
function checkRocmHostPrerequisites(tools, env) {
  runChecked(tools.python3, [ "-c", "import CppHeaderParser, ply, ply.lex" ], { env, timeout: 30000, maxBuffer: 1 << 20 }, hostPrerequisiteMessage);
}

/** Resolve only existing host-runtime prerequisites; this never provisions packages or Python.
 * @param {ReturnType<typeof localRocmSdkContext>} context @param {{cc:string,cxx:string,cmake:string}} tools
 * @param {NodeJS.ProcessEnv} env
 * @param {{hostTools?:(state:ReturnType<typeof localRocmHostState>)=>ReturnType<typeof ciRocm.rocmHostBuildTools>,
 *   hostConfig?:(state:ReturnType<typeof localRocmHostState>,tools:ReturnType<typeof ciRocm.rocmHostBuildTools>,env:NodeJS.ProcessEnv)=>ReturnType<typeof ciRocm.rocmHostBuildConfig>,
 *   verifyHostPrerequisites?:typeof checkRocmHostPrerequisites}} [dependencies] */
function localRocmHostInputs(context, tools, env, dependencies = {}) {
  const state = localRocmHostState(context);
  let hostTools, config;
  try {
    hostTools = (dependencies.hostTools || ciRocm.rocmHostBuildTools)(state);
    // The static libdrm SDK is a small pinned source build; produce or admit it before the config names it.
    if (!dependencies.hostConfig) { buildLibdrmSdk(state, env); }
    config = (dependencies.hostConfig || ciRocm.rocmHostBuildConfig)(state, hostTools, env);
  } catch (error) { throw new Error(hostPrerequisiteMessage, { cause: error }); }
  ensure(tools.cmake === hostTools.cmake && fs.realpathSync(hostTools.cc) === hostTools.cc && fs.realpathSync(hostTools.cxx) === hostTools.cxx &&
    fs.realpathSync(tools.cc) === hostTools.cc && fs.realpathSync(tools.cxx) === hostTools.cxx,
  "ROCm host-runtime compiler identities differ from the COMGR build tools");
  (dependencies.verifyHostPrerequisites || checkRocmHostPrerequisites)(hostTools, env);
  try {
    for (const file of Object.values(config.dependencies)) {
      regularFile(file, "Pinned ROCm host static dependency");
      if (!isStaticArchive(file)) { throw new Error("ROCm host dependency is not a static archive: " + file); }
    }
  } catch (error) { throw new Error(hostPrerequisiteMessage, { cause: error }); }
  return { state, tools: hostTools, config };
}

/** @param {ReturnType<typeof localRocmSdkContext>} context @param {unknown} tools
 * @param {{verifyInputs?:typeof verifyRocmBuildInputs,verifySources?:typeof ciSources.verifyRocmSources,
 *   auditComgr?:typeof ciRocm.auditRocmComgrSdk,auditHost?:typeof ciRocm.auditRocmHostSdk,
 *   verifyHostPrerequisites?:typeof checkRocmHostPrerequisites,
 *   hostTools?:(state:ReturnType<typeof localRocmHostState>)=>ReturnType<typeof ciRocm.rocmHostBuildTools>,
 *   hostConfig?:(state:ReturnType<typeof localRocmHostState>,tools:ReturnType<typeof ciRocm.rocmHostBuildTools>,env:NodeJS.ProcessEnv)=>ReturnType<typeof ciRocm.rocmHostBuildConfig>}} [dependencies] */
function auditLocalRocmSdkInputs(context, tools, dependencies = {}) {
  const selected = localRocmSdkContext(context), env = process.env,
    // WSL re-admits in the parent. Validate the workspace sysroot before any libdrm work.
    hostEnv = Object.hasOwn(env, "MOM_LINUX_SYSROOT") ? env :
      applyLinuxSysrootEnvironment({ ...env, MOM_LINUX_SYSROOT: local.supportPaths(selected.workspace).sysroot }),
    comgrTools = localRocmTools(tools), comgr = auditLocalRocmComgrInputs(selected, comgrTools, dependencies),
    host = localRocmHostInputs(selected, comgrTools, hostEnv, dependencies),
    audit = (dependencies.auditHost || ciRocm.auditRocmHostSdk)(host.state, host.config), paths = selected.paths,
    expected = localHostAdmission(selected, host.tools, audit);
  return { context: selected, comgr, state: host.state, hostTools: host.tools, config: host.config, audit, receipt: expected, paths };
}

/** Keep Intel driver spellings for COMGR; aliases may resolve only inside the pinned SDK.
 * @param {unknown} value @param {string} [compilerBin] @returns {{cc:string,cxx:string,cmake:string}} */
function localRocmTools(value, compilerBin = path.join(oneapiCompilerRoot, "2026.2/bin")) {
  ensure(hasExactBuildFields(value, stage.names),
    "Local ROCm COMGR SDK requires only its pinned host compiler and CMake paths");
  const tools = /** @type {{cc?:unknown,cxx?:unknown,cmake?:unknown}} */ (value), selected = { cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake };
  if (!path.isAbsolute(compilerBin) || path.resolve(compilerBin) !== compilerBin) { throw new Error("Pinned Intel compiler directory must be canonical"); }
  canonicalBuildDirectory(compilerBin, "Pinned Intel 2026.2 compiler directory");
  const compilerRoot = path.dirname(compilerBin);
  canonicalBuildDirectory(compilerRoot, "Pinned Intel 2026.2 SDK root");
  /** @param {string} file @param {string} label */
  const compilerFile = (file, label) => {
    const stat = fs.statSync(file, { throwIfNoEntry: false });
    let real;
    try { real = fs.realpathSync(file); } catch { throw new Error(label + " is missing or resolves outside the pinned Intel 2026.2 SDK"); }
    ensure(stat?.isFile() && Boolean(real) && containedPath(compilerRoot, real),
      label + " is missing or resolves outside the pinned Intel 2026.2 SDK");
    fs.accessSync(file, fs.constants.X_OK);
  };
  ensure(typeof selected.cc === "string" && typeof selected.cxx === "string" && typeof selected.cmake === "string" &&
    selected.cc === path.join(compilerBin, "icx") && selected.cxx === path.join(compilerBin, "icpx") &&
    path.isAbsolute(selected.cmake) && path.resolve(selected.cmake) === selected.cmake &&
    path.basename(selected.cxx) === "icpx",
  "Local ROCm SDK requires Intel oneAPI 2026.2 icx/icpx and a canonical CMake executable");
  compilerFile(selected.cc, "Intel icx"); compilerFile(selected.cxx, "Intel icpx alias");
  regularFile(selected.cmake, "ROCm SDK CMake"); fs.accessSync(selected.cmake, fs.constants.X_OK);
  return /** @type {{cc:string,cxx:string,cmake:string}} */ (selected);
}

/** @param {ReturnType<typeof localRocmSdkContext>} context @param {ReturnType<typeof ciRocm.rocmHostBuildTools>} tools
 * @param {ReturnType<typeof ciRocm.auditRocmHostSdk>} audit */
function localHostAdmission(context, tools, audit) {
  const state = localRocmHostState(context), { comgrAdmission, hostConfig } = context.paths;
  return { version: 1, target: "linux-rocm-host", root: state.hostSdkRoot,
    comgrAdmission: filePin(comgrAdmission), config: filePin(hostConfig), tools: toolFingerprints(tools),
    receipt: filePin(path.join(state.runtimeOutput, "result.json")),
    prefix: audit.sdk.prefix, ...buildScopes.buildOnly };
}

/** Keep local host production inside the existing memory scope and propagate producer errors directly.
 * @param {{configFile:string,runtimeOutput:string}} state @param {ReturnType<typeof ciRocm.rocmHostBuildConfig>} config
 * @param {NodeJS.ProcessEnv} env @param {typeof rocmProducer.buildRocmHostRuntime} [build] */
function buildLocalRocmHost(state, config, env, build = rocmProducer.buildRocmHostRuntime) {
  const buildEnv = ciRocm.prepareRocmHost(state.configFile, config, env);
  build(config, state.runtimeOutput, buildEnv, state.configFile);
}

/** Acquire pinned ROCm sources once and build/admit the shared COMGR and host-runtime producers.
 * All acquisition and vendor work remains inside one systemd cgroup scope.
 * @param {unknown} context @param {unknown} tools
 * @param {{run?:typeof local.runCommand,verifyScope?:()=>unknown,verifyInputs?:typeof verifyRocmBuildInputs,
 *   verifySources?:typeof ciSources.verifyRocmSources,assertFetch?:typeof ciSources.assertSdkFetchProvenance,
 *   fetchParser?:typeof ciSources.fetchRocmParserSource,buildComgr?:typeof ciRocm.buildRocmComgrFromInputs,
 *   auditComgr?:typeof ciRocm.auditRocmComgrSdk,buildHost?:typeof rocmProducer.buildRocmHostRuntime,
 *   auditHost?:typeof ciRocm.auditRocmHostSdk,verifyHostPrerequisites?:typeof checkRocmHostPrerequisites,
 *   hostTools?:(state:ReturnType<typeof localRocmHostState>)=>ReturnType<typeof ciRocm.rocmHostBuildTools>,
 *   hostConfig?:(state:ReturnType<typeof localRocmHostState>,tools:ReturnType<typeof ciRocm.rocmHostBuildTools>,env:NodeJS.ProcessEnv)=>ReturnType<typeof ciRocm.rocmHostBuildConfig>,
 *   validateTools?:(tools:unknown)=>{cc:string,cxx:string,cmake:string}}} [dependencies] */
function runLocalRocmSdkChild(context, tools, dependencies = {}) {
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  const selected = localRocmSdkContext(context), comgrTools = (dependencies.validateTools || localRocmTools)(tools), paths = selected.paths,
    // The ROCm/COMGR recipe is CI's own and accepts only CI's job counts.
    env = { ...process.env, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: String(local.ciRecipeJobs(local.localBuildJobs())) }, git = "/usr/bin/git",
    verifyInputs = dependencies.verifyInputs || verifyRocmBuildInputs, verifySources = dependencies.verifySources || ciSources.verifyRocmSources,
    assertFetch = dependencies.assertFetch || ciSources.assertSdkFetchProvenance, fetchParser = dependencies.fetchParser || ciSources.fetchRocmParserSource,
    run = dependencies.run || local.runCommand;
  verifyInputs(selected);
  const host = localRocmHostInputs(selected, comgrTools, env, dependencies);
  regularFile(git, "Pinned source-fetch Git executable"); fs.accessSync(git, fs.constants.X_OK);
  const sourceState = ciSources.rocmSourceFiles(paths.source);
  const reusedSources = canonicalBuildDirectory(paths.source, "Local ROCm sources", true);
  if (!reusedSources) {
    if (existingEntry(paths.pythonSourceRoot)) { throw new Error("ROCm parser source exists without its ROCm source cohort; preserve the workspace"); }
    const fetcher = path.join(repo, "scripts/fetch-native-sdk-sources.js");
    run(process.execPath, [ fetcher, ...ciSources.rocmSourceFetchArgs(sourceState, git) ],
      { label: "Pinned ROCm Git source acquisition", env, cwd: repo });
    canonicalBuildDirectory(paths.source, "Fetched local ROCm source cohort");
    regularFile(paths.fetchReceipt, "Pinned ROCm source fetch receipt", true);
    regularFile(paths.rootsFile, "Pinned ROCm source roots receipt", true);
    assertFetch(readBuildJson(paths.fetchReceipt), readBuildJson(paths.rootsFile), "rocm", paths.source,
      scriptIdentity(fetcher), filePin(git));
    fetchParser(sourceState, env);
  }
  verifyLocalRocmSources(paths, env, git, verifySources);

  const buildState = localRocmBuildState(selected), outputFlags = [ paths.hipHeadersRoot, paths.resourcesRoot, paths.sdkRoot ],
    outputExists = outputFlags.map(root => canonicalBuildDirectory(root, "Local ROCm COMGR output", true)), configExists = Boolean(existingEntry(paths.resourcesConfig)),
    admissionStat = existingEntry(paths.comgrAdmission);
  const reusedComgr = outputExists.every(Boolean);
  if (!outputExists.some(Boolean)) {
    if (admissionStat || configExists) { throw new Error("ROCm COMGR admission or config exists without all producer outputs; preserve the workspace"); }
    (dependencies.buildComgr || ciRocm.buildRocmComgrFromInputs)(buildState, comgrTools, env, () =>
      verifyInputs(selected));
  } else {
    ensure(reusedComgr && !configExists && admissionStat && isPlainFile(admissionStat),
      "ROCm COMGR output is partial or lacks its immutable local admission; preserve the workspace");
    regularFile(paths.comgrAdmission, "Local ROCm COMGR admission receipt", true);
  }
  const comgr = auditLocalRocmComgrInputs(selected, comgrTools, dependencies);
  if (!reusedComgr) { writeJsonExclusive(paths.comgrAdmission, comgr.receipt, 0o600); } else if (
    !isDeepStrictEqual(readBuildJson(paths.comgrAdmission), comgr.receipt)) {
    throw new Error("Local ROCm COMGR cache fingerprints changed; preserve the workspace");
  }

  const hostState = host.state, hostTools = host.tools, hostConfig = host.config,
    hostPaths = [ paths.hostSdkRoot, paths.runtimeOutput ],
    hostExists = hostPaths.map(root => canonicalBuildDirectory(root, "Local ROCm host SDK output", true)), hostAdmissionStat = existingEntry(paths.hostAdmission);
  if (hostExists.some(Boolean)) {
    ensure(hostExists.every(Boolean) && hostAdmissionStat && isPlainFile(hostAdmissionStat) &&
      existingEntry(paths.hostConfig)?.isFile(),
    "ROCm host SDK output is partial or lacks its immutable local admission; preserve the workspace");
    regularFile(paths.hostAdmission, "Local ROCm host SDK admission receipt", true);
    regularFile(paths.hostConfig, "Local ROCm host SDK config", true);
    const audited = auditLocalRocmSdkInputs(selected, comgrTools, dependencies);
    ensure(isDeepStrictEqual(readBuildJson(paths.hostAdmission), audited.receipt) &&
      isDeepStrictEqual(readBuildJson(paths.hostConfig), hostConfig),
    "Local ROCm host SDK cache fingerprints changed; preserve the workspace");
    return rocmSdkResult(selected, { reusedSources, reusedComgr, reusedHost: true });
  }
  if (hostAdmissionStat) { throw new Error("ROCm host admission exists without its output; preserve the workspace"); }
  fs.mkdirSync(paths.hostSdkRoot, { mode: 0o700 });
  buildLocalRocmHost(hostState, hostConfig, env, dependencies.buildHost);
  const audit = (dependencies.auditHost || ciRocm.auditRocmHostSdk)(hostState, hostConfig),
    receipt = localHostAdmission(selected, hostTools, audit);
  writeJsonExclusive(paths.hostAdmission, receipt, 0o600);
  return rocmSdkResult(selected, { reusedSources, reusedComgr, reusedHost: false });
}

/** @param {ReturnType<typeof localRocmSdkContext>} context @param {{reusedSources:boolean,reusedComgr:boolean,reusedHost:boolean}} reused */
function rocmSdkResult(context, reused) {
  const p = context.paths;
  return { workspace: context.workspace, sources: p.source, hipHeaders: p.hipHeadersRoot, resources: p.resourcesRoot,
    comgrSdk: p.sdkRoot, comgrReceipt: path.join(p.sdkRoot, "result.json"), runtimeOutput: p.runtimeOutput,
    rocmSdk: path.join(p.runtimeOutput, "sdk"), rocmReceipt: path.join(p.runtimeOutput, "result.json"), reused,
    ...buildScopes.buildOnly };
}

/** Capture reuse before launching a child. Actual SDK admission still requires the original proofs.
 * @param {ReturnType<typeof localRocmSdkContext>} context */
function observedRocmResult(context) {
  const p = context.paths;
  /** @param {string} directory */
  const exists = directory => Boolean(existingEntry(directory));
  return rocmSdkResult(context, { reusedSources: canonicalBuildDirectory(p.source, "Local ROCm sources", true),
    reusedComgr: [ p.hipHeadersRoot, p.resourcesRoot, p.sdkRoot, p.comgrAdmission ].every(exists),
    reusedHost: [ p.hostSdkRoot, p.runtimeOutput, p.hostAdmission ].every(exists) });
}

/** @typedef {import("./build-local-native-sdk").StageDependencies & {
 * validateTools?:(tools:unknown)=>{cc:string,cxx:string,cmake:string}}} LocalRocmWrapperDependencies */

/** Build or reuse CPU-only ROCm/COMGR plus static host-runtime archives under the established cap.
 * @param {unknown} context @param {LocalRocmWrapperDependencies} [dependencies] */
function buildLocalLinuxRocmSdk(context, dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local Linux ROCm SDK currently requires Linux x64"); }
  const selected = localRocmSdkContext(context), { runnerTools: resolved, invoke } = local.localStageRunner(dependencies),
    tools = { cc: resolved.cc, cxx: resolved.cxx, cmake: resolved.cmake }, validateTools = dependencies.validateTools || localRocmTools,
    selectedTools = validateTools(tools), observed = observedRocmResult(selected);
  stage.launch(invoke, selected.workspace, selectedTools);
  return observed;
}

/** @param {string[]} argv @param {()=>unknown} [verifyScope]
 * @param {Parameters<typeof runLocalRocmSdkChild>[2]} [dependencies] */
function main(argv, verifyScope = local.verifyCurrentMemoryScope, dependencies = {}) {
  return stage.cli(argv, verifyScope,
    workspace => buildLocalLinuxRocmSdk(localRocmSdkContextFromWorkspace(workspace)),
    (workspace, tools) => {
      verifyScope();
      const selected = localRocmSdkContextFromWorkspace(workspace), expected = local.localTools(process.env);
      ensure(stage.names.every(key => tools[key] === expected[key]),
        "Local ROCm SDK internal tools differ from the pinned oneAPI 2026.2 tool selection");
      return runLocalRocmSdkChild(selected, tools, { ...dependencies, verifyScope });
    });
}

runCliMain(require.main === module, main);

module.exports = { buildLocalRocmHost, localRocmSdkPaths, localRocmSdkContextFromWorkspace, localRocmSdkContext,
  localRocmBuildState,
  verifyRocmBuildInputs, auditLocalRocmComgrInputs, auditLocalRocmSdkInputs, localRocmTools,
  localRocmHostState, localRocmHostInputs, runLocalRocmSdkChild, rocmSdkResult, observedRocmResult, buildLocalLinuxRocmSdk, main };
