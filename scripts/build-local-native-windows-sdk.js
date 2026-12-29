"use strict";

// Local WSL coordinator for the maintained Windows-target host SDK, LLVM 21, GPU descriptors,
// DPC++ component, host component, and assembled release SDK graph.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"),
  { randomUUID } = require("node:crypto"), { isDeepStrictEqual } = require("node:util");
const llvmRecipes = require("./native-windows-application"),
  { record, controllerInputs, applicationInputs, matchesGpuReceipt, dpcppEnvironment,
    checkoutHiprtc, hiprtcEnvironment, hiprtcConfig, cudartArgs,
    validHostSdkPins, windowsHostSdkPins } = llvmRecipes;
const local = require("./build-local-native-sdk"), localRocm = require("./build-local-native-rocm-sdk"),
  acppSdk = require("./build-local-native-acpp-sdk"), localAcpp = acppSdk,
  images = require("./build-local-native-cuda-images"),
  sourceArchives = require("./fetch-native-sdk-sources"),
  { fetchWindowsHostSdkArchives, verifyWindowsHostSdkArchives } = sourceArchives,
  { prepareWindowsHostSdk } = require("./prepare-native-windows-sdk"),
  { verifyPreparedSdkSources } = require("./prepare-native-sdk-sources"),
  dpcppInputs = require("./native-dpcpp-cuda-inputs"), { auditDpcppCudaInputs } = dpcppInputs,
  publicLinuxLlvm = require("./build-native-llvm-sdk"), { verifyLinuxLlvmAdmission } = publicLinuxLlvm,
  publicWindowsLlvm = require("./build-native-windows-llvm-sdk"),
  { archiveName, archiveSha256, verifyAdmittedLlvmTool } = require("./native-llvm-sdk"),
  { acppFrontendRows } = require("./native-linux-llvm-tools"),
  { composeWindowsDpcppGpuConfig, composeWindowsAcppGpuConfig, resolveAcppFrontend } = require("./run-native-windows-gpu-ci"),
  sdkProducer = require("./build-native-windows-sdk"),
  adapterProducer = require("./prepare-native-windows-adapters"),
  component = require("./native-windows-dpcpp-component"),
  ciRocm = require("./native-ci-linux-rocm"), ciSources = require("./native-ci-linux-sources"),
  rocmResources = require("./build-native-rocm-resources"),
  windowsResources = require("./build-native-windows-comgr-sdk"),
  windowsHiprtc = require("./build-native-windows-hiprtc-sdk"),
  windowsAcpp = require("./build-native-windows-acpp-sdk"),
  windowsCudart = require("./prepare-native-cudart-windows"),
  windowsAmdhip = require("./prepare-native-amdhip-windows"),
  hostComponent = require("./native-windows-host-component"),
  gpuBuilder = require("./build-native-windows-gpu"),
  windowsHandoffs = require("./build-local-native-windows-support-command"),
  windowsHostReader = llvmRecipes, { windowsHostSdkInputs } = windowsHostReader,
  linuxHermesReader = require("./native-release-sdk-inputs"),
  applicationConfig = require("./native-ci-windows-controller"),
  windowsApplication = require("./native-windows-application"),
  windowsController = require("./build-native-windows-controller"),
  release = require("./build-release"),
  { checkNativeNoticeReview } = require("./check-native-notices");
const { gpuProfileBuildOrder, gpuProfileBuildOrder: profiles, acppGpuProfiles, buildScopes, hasBuildScope, commandSucceeded, existingEntry, checkCommand, checkBuild, checkFields,
  hasExactBuildFields, requireBuildFields, checkManagedRoot, verifyBuildDirectoryEntries, canonicalBuildDirectory,
  canonicalBuildFile, canonicalFile, regularFile, regularFileSnapshot, verifyFileSnapshot, verifyStableBuildBytes,
  verifyStableBuildJson, buildFileInputs, fileHash, hashesMatch, readBuildJson, readBuildJsonSnapshot,
  sha256Text, isSha256, isUuid, isRecord, resolvedPath, containedPath, writeJsonExclusive } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const repo = fs.realpathSync(path.resolve(__dirname, "..")),
  toolNames = Object.freeze([ "cc", "cmake", "cxx", "git", "ninja", "systemdRun" ]),
  localId = /^[a-f0-9]{8}-[a-f0-9]{4}-[1-8][a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i;

/** Prepare or re-admit the immutable Windows build-only SDK in the marked Linux workspace.
 * Acquisition is the only network step; extraction and all receipt/tree admission reuse public APIs.
 * @param {{workspace:string}} input @param {{verifyScope?:()=>unknown,admitWorkspace?:typeof local.admitWorkspace,
 * fetchArchives?:typeof fetchWindowsHostSdkArchives,verifyArchives?:typeof verifyWindowsHostSdkArchives,
 * prepareSdk?:typeof prepareWindowsHostSdk,readSdk?:typeof windowsHostSdkInputs,environment?:NodeJS.ProcessEnv}} [dependencies]
 */
async function buildLocalNativeWindowsHostSdk(input, dependencies = {}) {
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  checkBuild(process.platform === "linux" && process.arch === "x64" && input && Object.keys(input).join(",") === "workspace" &&
    typeof input.workspace === "string",
  "Local Windows host-SDK preparation requires Linux x64 and one marked workspace");
  const workspace = (dependencies.admitWorkspace || local.admitWorkspace)(input.workspace, repo),
    root = path.join(workspace, "windows-host-sdk"), archiveRoot = path.join(root, "archives"), sdkRoot = path.join(root, "sdk"),
    workRoot = sdkRoot + ".work";
  if (!canonicalBuildDirectory(root, "Local Windows host-SDK workspace", true)) { fs.mkdirSync(root, { mode: 0o700 }); }
  const entries = fs.readdirSync(root).sort();
  checkBuild(!entries.some(name => ![ "archives", "sdk" ].includes(name)),
    "Local Windows host-SDK workspace contains unknown entries; preserve it and investigate");
  const archivesExist = canonicalBuildDirectory(archiveRoot, "Local Windows host-SDK archives", true), sdkExists = canonicalBuildDirectory(sdkRoot, "Local Windows host SDK", true),
    workStat = existingEntry(workRoot);
  if (workStat) { throw new Error("Local Windows host-SDK preparation has an incomplete work directory; preserve it and investigate"); }
  if (sdkExists && !archivesExist) { throw new Error("Local Windows host SDK exists without its original verified archives; preserve it and investigate"); }

  const environment = { ...process.env, ...(dependencies.environment || {}), MOM_AOT_BUILD_ONLY: "1" },
    fetchArchives = dependencies.fetchArchives || fetchWindowsHostSdkArchives,
    verifyArchives = dependencies.verifyArchives || verifyWindowsHostSdkArchives,
    prepareSdk = dependencies.prepareSdk || prepareWindowsHostSdk,
    readSdk = dependencies.readSdk || windowsHostSdkInputs;
  if (!archivesExist) { await fetchArchives(archiveRoot, environment, true); }
  const sourceBefore = verifyArchives(archiveRoot), fetchReceipt = path.join(archiveRoot, "fetch.json"),
    fetchReceiptSha256 = fileHash(fetchReceipt);
  if (!sdkExists) { prepareSdk(archiveRoot, sdkRoot, environment); }
  const pins = windowsHostSdkPins(sdkRoot), admitted = readSdk(sdkRoot, pins), sourceAfter = verifyArchives(archiveRoot);
  checkBuild(admitted.result?.fetchReceipt?.path === fetchReceipt && admitted.result.fetchReceipt.sha256 === fetchReceiptSha256 &&
    isDeepStrictEqual(sourceBefore, sourceAfter) && fetchReceiptSha256 === fileHash(fetchReceipt) &&
    isDeepStrictEqual(pins, windowsHostSdkPins(sdkRoot)),
  "Local Windows host-SDK inputs changed or lost original archive binding during admission; preserve the cache and investigate");
  return { workspace, root: sdkRoot, pins, admitted, archiveRoot, fetchReceipt, fetchReceiptSha256,
    source: sourceAfter, buildOnly: true, compiled: false, publicationQualified: false };
}

/** @typedef {{workspace:string,windowsHostSdk:{root:string,pins:{resultSha256:string,descriptorSha256:string,filesSha256:string,overlaySha256:string}},
 * hermes:{root:string,localBuildId:string,handoffSha256:string},tools:ReturnType<typeof local.localTools>}} WindowsHostInput */

/** @param {WindowsHostInput} input */
function hostInputs({ windowsHostSdk, hermes }) {
  requireBuildFields(windowsHostSdk, [ "root", "pins" ], "Local Windows host-SDK input");
  requireBuildFields(hermes, [ "root", "localBuildId", "handoffSha256" ], "Local Windows Hermes input");
  return { hostSdk: windowsHostSdk, hermes };
}

/** @param {ReturnType<typeof verifyLinuxLlvmAdmission>} linux @param {string} root */
function matchesLinuxLlvm(linux, root) {
  return linux?.role === "linux-llvm21-source-sdk" && linux.stage === "audited" &&
    hasBuildScope(linux, buildScopes.compiled) && linux.sdk?.path === path.join(root, "sdk");
}

/** Re-resolve the selected WSL tools under each stage's actual job and thread settings.
 * @param {string} stage @param {unknown} supplied
 * @param {{environment?:NodeJS.ProcessEnv,resolveTools?:typeof local.localTools}} dependencies
 * @param {string} [message] */
function localWindowsStage(stage, supplied, dependencies,
  message = "Local Windows " + stage + " tools differ from the current pinned selection") {
  const env = { ...process.env, ...dependencies.environment }, jobs = local.localBuildJobs(env),
    environment = { ...env, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: String(jobs),
      ...([ "DPC++", "SDK" ].includes(stage) ? { OMP_NUM_THREADS: String(jobs) } : {}) },
    tools = (dependencies.resolveTools || local.localTools)(environment);
  requireBuildFields(supplied, toolNames, "Selected local tools");
  if (!isDeepStrictEqual(supplied, tools)) { throw new Error(message); }
  return { jobs, environment, tools };
}

/** @param {string} workspace @param {string} label @param {string} name */
function localWindowsRoot(workspace, label, name) {
  checkBuild(resolvedPath(workspace), "Local Windows " + label + " workspace must be canonical and absolute");
  return path.join(workspace, name);
}

/** @param {string} workspace */
function localWindowsLlvmSdkPaths(workspace) {
  const root = localWindowsRoot(workspace, "LLVM", "windows-llvm-sdk");
  return { root, ...local.localPaths(root, { descriptor: "descriptor.json", provenance: "provenance.json", output: "output" }),
    archive: path.join(local.supportPaths(workspace).buildInputs, archiveName) };
}

/** @param {WindowsHostInput} input @param {string} workspace */
function llvmInputs(input, workspace) {
  const { hostSdk: sdk, hermes } = hostInputs(input);
  checkBuild(sdk.root === path.join(workspace, "windows-host-sdk", "sdk") && llvmRecipes.validHostSdkPins(sdk.pins),
    "Local Windows LLVM needs the admitted host-SDK root and exact receipt pins");
  canonicalBuildDirectory(sdk.root, "Local Windows host SDK");
  checkBuild(resolvedPath(hermes.root) && isUuid(hermes.localBuildId) && isSha256(hermes.handoffSha256),
    "Local Windows LLVM needs the exact local Hermes handoff identity and hash");
  canonicalBuildDirectory(hermes.root, "Local Windows Hermes handoff");
  return { sdk, hermes };
}

/** Select the actual Intel driver/resource and only LLVM utilities from the admitted Linux SDK.
 * local.localTools has already verified the Intel 2026.2 icx/icpx identities. @param {ReturnType<typeof local.localTools>} tools @param {any} admission */
function localWindowsLlvmDescriptorTools(tools, admission) {
  checkBuild(hasExactBuildFields(tools, toolNames) &&
    path.basename(tools.cc) === "icx" && path.basename(tools.cxx) === "icpx" &&
    path.dirname(tools.cc) === path.dirname(tools.cxx) && path.basename(path.dirname(path.dirname(tools.cc))) === "2026.2",
  "Local Windows LLVM requires the selected Intel oneAPI 2026.2 toolchain");
  const compilerRoot = path.dirname(path.dirname(tools.cc)),
    sdk = admission?.sdk, sdkRoot = sdk?.path, snapshot = sdk?.snapshot?.files;
  checkBuild(typeof sdkRoot === "string" && isRecord(snapshot),
    "Local Windows LLVM needs the public Linux LLVM admission snapshot");
  const toolRoot = path.join(sdkRoot, "bin"), nm = path.join(toolRoot, "llvm-nm"), lldLink = path.join(toolRoot, "lld-link"),
    nmRow = snapshot["bin/llvm-nm"], lldRow = snapshot["bin/lld"], aliasRow = snapshot["bin/lld-link"];
  checkBuild(nmRow?.type === "file" && isSha256(nmRow.sha256) && lldRow?.type === "file" && isSha256(lldRow.sha256),
    "Selected Linux LLVM utilities differ from the admitted SDK snapshot");
  const aliasStat = existingEntry(lldLink);
  checkBuild(aliasRow?.type === "symlink" && aliasRow.target === "lld" && aliasStat?.isSymbolicLink() &&
    fs.readlinkSync(lldLink) === "lld" && fs.realpathSync(lldLink) === path.join(toolRoot, "lld"),
  "Selected Linux LLVM lld-link alias differs from its admitted SDK snapshot");
  return llvmRecipes.llvmTools(compilerRoot, { lldLink, llvmNm: nm }, fileHash, {
    lldLink: lldRow.sha256, llvmNm: nmRow.sha256 });
}

/** @param {ReturnType<typeof localWindowsLlvmSdkPaths>} paths @param {boolean} allowMissing */
function checkLlvmOutput(paths, allowMissing) {
  return checkManagedRoot(paths.root, [ "output" ], [ "descriptor.json", "provenance.json" ], "Local Windows LLVM managed output",
    { allowMissing, entryLabel: name => "Local Windows LLVM " + (name === "output" ? "SDK output" : path.basename(name, ".json")) });
}

/** Reject extra or interrupted direct artifacts without traversing the large source/cache trees.
 * The maintained public admission validates the contents of those trees. @param {string} output @param {any} plan @param {string} runId */
function verifyLocalWindowsLlvmOutput(output, plan, runId) {
  checkBuild(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(runId || ""),
    "Local Windows LLVM output has no valid original builder identity");
  const expected = [ path.basename(plan.archiveCopy), path.basename(plan.source), path.basename(plan.build), path.basename(plan.overlay),
    path.basename(plan.sourceOptionsFile), path.basename(plan.ruleOverride), path.basename(plan.toolchainFile), "plan.json", "result.json",
    "producer-snapshot.js", "extract.log", "configure.log", "build-state.json", "result-current.json", "admitted.json", "admitted-objects.json",
    ...publicWindowsLlvm.buildPhases.flatMap(phase => [ "build-" + phase.name + "-" + runId + ".log", "phase-" + phase.name + "-" + runId + ".json" ]) ].sort();
  if (new Set(expected).size !== expected.length) { throw new Error("Maintained Windows LLVM output inventory has duplicate names"); }
  verifyBuildDirectoryEntries(output, expected, "Local Windows LLVM SDK output");
  for (const name of [ path.basename(plan.source), path.basename(plan.build) ]) {
    canonicalBuildDirectory(path.join(output, name), "Local Windows LLVM " + name);
  }
  for (const name of expected.filter(name => ![ path.basename(plan.source), path.basename(plan.build) ].includes(name))) {
    try { canonicalFile(path.join(output, name), "Local Windows LLVM output artifact", { singleLink: true }); } catch (cause) {
      throw new Error("Local Windows LLVM output artifact is redirected or special; preserve it: " + name, { cause });
    }
  }
}

/** @param {unknown} value @returns {Buffer} */
function jsonBytes(value, message = "Local Windows LLVM descriptor or provenance exceeds its bound") {
  const bytes = Buffer.from(JSON.stringify(value, null, 2) + "\n");
  if (bytes.length < 2 || bytes.length > (8 << 20)) { throw new Error(message); }
  return bytes;
}

/** @param {WindowsHostInput} input
 * @param {{verifyScope?:()=>unknown,admitWorkspace?:typeof local.admitWorkspace,resolveTools?:typeof local.localTools,
 * verifyArchives?:typeof sourceArchives.verifyBuildArchives,verifyLinuxLlvm?:typeof verifyLinuxLlvmAdmission,
 * composeDescriptor?:typeof llvmRecipes.composeLocalWindowsLlvmSdkDescriptor,
 * configure?:typeof publicWindowsLlvm.configureWindowsLlvmSdk,buildPhase?:typeof publicWindowsLlvm.buildWindowsLlvmSdk,
 * audit?:typeof publicWindowsLlvm.auditWindowsLlvmAdmission,verify?:typeof publicWindowsLlvm.verifyWindowsLlvmAdmission,
 * verifyOutputInventory?:(output:string,result:any)=>unknown,requireExisting?:boolean,
 * environment?:NodeJS.ProcessEnv}} [dependencies] */
function buildLocalNativeWindowsLlvmSdk(input, dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local Windows LLVM SDK production requires Linux x64 (WSL2)"); }
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  checkBuild(hasExactBuildFields(input, [ "hermes", "tools", "windowsHostSdk", "workspace" ]) && typeof input.workspace === "string",
    "Local Windows LLVM SDK needs one workspace, admitted Windows SDK, Hermes handoff and selected tools");
  const workspace = (dependencies.admitWorkspace || local.admitWorkspace)(input.workspace, repo), paths = localWindowsLlvmSdkPaths(workspace),
    { sdk, hermes } = llvmInputs(input, workspace),
    { jobs, environment, tools } = localWindowsStage("LLVM", input.tools, dependencies),
    support = local.supportPaths(workspace);
  const verifyArchives = dependencies.verifyArchives || sourceArchives.verifyBuildArchives,
    verifyLinux = dependencies.verifyLinuxLlvm || verifyLinuxLlvmAdmission,
    compose = dependencies.composeDescriptor || llvmRecipes.composeLocalWindowsLlvmSdkDescriptor,
    configure = dependencies.configure || publicWindowsLlvm.configureWindowsLlvmSdk,
    buildPhase = dependencies.buildPhase || publicWindowsLlvm.buildWindowsLlvmSdk,
    audit = dependencies.audit || publicWindowsLlvm.auditWindowsLlvmAdmission,
    verify = dependencies.verify || publicWindowsLlvm.verifyWindowsLlvmAdmission,
    verifyOutputInventory = dependencies.verifyOutputInventory || ((output, result) => verifyLocalWindowsLlvmOutput(output,
      publicWindowsLlvm.windowsLlvmSdkPlan(readBuildJson(paths.descriptor), paths.archive, output, { cmake: tools.cmake, ninja: tools.ninja }, result.plan.jobs),
      result.runId));

  /** Re-admit original archives, Linux LLVM, compiler tools and the same local descriptor inputs. */
  const admitInputs = () => {
    const archiveReceipt = verifyArchives(support.buildInputs),
      archive = archiveReceipt?.archives?.["llvm"], linux = verifyLinux(support.llvmSdk),
      descriptorTools = localWindowsLlvmDescriptorTools(tools, linux),
      composed = compose({ windowsSdkRoot: sdk.root, windowsSdkPins: sdk.pins, hermesRoot: hermes.root,
        hermesExpectation: { kind: "hermes", localBuildId: hermes.localBuildId, handoffSha256: hermes.handoffSha256 }, tools: descriptorTools });
    checkBuild(archiveReceipt?.target === "build" && archive?.path === paths.archive && archive.sha256 === archiveSha256 &&
      matchesLinuxLlvm(linux, support.llvmSdk) && isRecord(composed?.descriptor) && isRecord(composed?.provenance),
    "Local Windows LLVM original archive, Linux SDK or descriptor admission is incomplete");
    return { archiveReceipt, linux, descriptorTools, composed, descriptorBytes: jsonBytes(composed.descriptor), provenanceBytes: jsonBytes(composed.provenance) };
  };

  // Consumers re-admit the original LLVM state and must never recreate a missing prerequisite.
  const existing = checkLlvmOutput(paths, !dependencies.requireExisting), before = admitInputs(),
    { descriptorBytes, provenanceBytes } = before,
    descriptor = () => verifyStableBuildBytes(paths.descriptor, descriptorBytes, "Local Windows LLVM descriptor"),
    provenance = () => verifyStableBuildBytes(paths.provenance, provenanceBytes, "Local Windows LLVM provenance"),
    resultFile = path.join(paths.output, "result.json"), buildTools = { cmake: tools.cmake, ninja: tools.ninja };
  if (!existing) {
    fs.mkdirSync(paths.root, { mode: 0o700 });
    fs.writeFileSync(paths.descriptor, descriptorBytes, { flag: "wx", mode: 0o444 });
    fs.writeFileSync(paths.provenance, provenanceBytes, { flag: "wx", mode: 0o444 });
    configure(paths.descriptor, paths.archive, paths.output, buildTools, jobs, environment);
    checkBuild(Array.isArray(publicWindowsLlvm.buildPhases) && publicWindowsLlvm.buildPhases.length,
      "Maintained Windows LLVM builder has no public build phases");
    for (const phase of publicWindowsLlvm.buildPhases) { buildPhase(paths.output, phase.name, environment); }
    audit(paths.output, environment);
  }
  const descriptorSha256 = descriptor(), provenanceSha256 = provenance();
  canonicalBuildFile(resultFile, "Local Windows LLVM build receipt");
  const result = existing ? readBuildJson(resultFile) : undefined;
  // Parallelism is provenance. Re-derive the inventory with the original job count.
  checkBuild(!existing || (result?.plan?.output === paths.output && result.plan.descriptorFile === paths.descriptor &&
    result.plan.archive === paths.archive && isDeepStrictEqual(result.plan.tools, buildTools)),
  "Local Windows LLVM warm output belongs to another descriptor, archive or tools; preserve it");
  const admission = verify(paths.output, environment);
  verifyOutputInventory(paths.output, existing ? result : readBuildJson(resultFile));
  const after = admitInputs();
  checkLlvmOutput(paths, false);
  if (!isDeepStrictEqual(before, after) || descriptorSha256 !== descriptor() || provenanceSha256 !== provenance()) {
    const phase = existing ? "warm admission" : "production";
    throw new Error("Local Windows LLVM inputs changed during " + phase + "; preserve the output and investigate");
  }
  return { workspace, ...paths, descriptorSha256, provenanceSha256, archiveReceipt: after.archiveReceipt,
    linux: after.linux, admission, jobs, ...buildScopes.compiled, reused: existing };
}


/** Only the current workspace's installed LLVM tools may construct the descriptors.
 * Full SDK source/build/install admission precedes this selected-file check.
 * @param {string} root @param {any} admission */
function localWindowsGpuTools(root, admission) {
  const prefix = path.join(root, "sdk"), toolRoot = path.join(prefix, "bin"), names = [ "llvm-nm", "llvm-readobj", "llvm-objcopy" ];
  checkBuild(admission?.sdk?.path === prefix && admission.sdk.snapshot?.files,
    "Local Windows GPU tools require the admitted LLVM installation");
  const files = Object.fromEntries(names.map(name => {
    const verified = verifyAdmittedLlvmTool(admission, prefix, "bin/" + name,
      "Local Windows GPU tool differs from its LLVM admission: " + name);
    return [ verified.file, verified.sha256 ];
  }));
  return { toolRoot, llvmNm: path.join(toolRoot, "llvm-nm"), files };
}

/** Admit the actual producer roots, not a caller's claim that a prior stage succeeded.
 * No source acquisition or compiler build is performed here.
 * @param {{workspace:string,windowsSdkRoot:string,windowsSdkPins:Parameters<typeof windowsHostSdkInputs>[1],
 * windowsSourceSha256:string,tools:ReturnType<typeof local.localTools>}} input
 * @param {{verifyScope?:()=>unknown,resolveTools?:typeof local.localTools,verifyLlvm?:typeof verifyLinuxLlvmAdmission,
 * verifySources?:typeof verifyPreparedSdkSources,auditCuda?:typeof auditDpcppCudaInputs,
 * readHost?:typeof windowsHostSdkInputs,auditImages?:typeof images.auditLocalCudaImages}} [dependencies] */
function admitLocalWindowsDpcppGpuInputs(input, dependencies = {}) {
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  checkBuild(process.platform === "linux" && process.arch === "x64" && input && hasExactBuildFields(input,
    [ "tools", "windowsSdkPins", "windowsSdkRoot", "windowsSourceSha256", "workspace" ]) &&
    /^[a-f0-9]{64}$/.test(input.windowsSourceSha256 || ""),
  "Local Windows DPC++ GPU inputs require Linux x64 and explicit workspace/source pins");
  const workspace = local.admitWorkspace(input.workspace, repo), paths = local.supportPaths(workspace),
    actualTools = (dependencies.resolveTools || local.localTools)(process.env);
  if (!isDeepStrictEqual(input.tools, actualTools)) { throw new Error("Local Windows GPU host tools differ from the current pinned selection"); }
  const sourceFile = path.join(workspace, "windows-sources/sources.json"), sourceRoot = path.join(workspace, "windows-sources/dpcpp");
  if (fileHash(sourceFile) !== input.windowsSourceSha256) { throw new Error("Prepared Windows source receipt differs from its pin"); }
  const sources = (dependencies.verifySources || verifyPreparedSdkSources)(sourceFile, "windows");
  checkBuild(sources.target === "windows" && sources.prepared?.dpcpp?.root === sourceRoot,
    "Prepared Windows sources do not belong to the admitted workspace");
  const llvm = (dependencies.verifyLlvm || verifyLinuxLlvmAdmission)(paths.llvmSdk), tools = localWindowsGpuTools(paths.llvmSdk, llvm),
    state = local.localDpcppCudaState(paths), { value: manifest, sha256: manifestSha256 } = readBuildJsonSnapshot(state.manifest);
  (dependencies.auditCuda || auditDpcppCudaInputs)(state, manifest, manifestSha256);
  const host = (dependencies.readHost || windowsHostSdkInputs)(input.windowsSdkRoot, input.windowsSdkPins),
    imageState = images.localCudaImagePaths(workspace),
    imageAdmission = (dependencies.auditImages || images.auditLocalCudaImages)(imageState, actualTools.cxx),
    include = path.join(imageState.handoffRoot, "cuda-images.inc"),
    imageFiles = [ include, include + ".json", path.join(imageState.handoffRoot, "result.json") ],
    selected = [ sourceFile, state.manifest, ...Object.keys(tools.files), ...imageFiles ],
    files = buildFileInputs(selected);
  checkBuild(files[sourceFile] === input.windowsSourceSha256 && files[state.manifest] === manifestSha256 &&
    !Object.entries(tools.files).some(([ file, sha256 ]) => files[file] !== sha256) &&
    !imageFiles.some(file => imageAdmission.fingerprints[file] !== files[file]),
  "Local Windows GPU inputs changed during admission");
  return { workspace, sourceRoot, sources, dpcppRoot: state.dpcppRoot, cudaRoot: state.cudaRoot,
    dpcppManifest: manifest, tools, host, llvm, compilerRoot: path.dirname(path.dirname(actualTools.cxx)),
    cudaImages: { include, hashes: { includeSha256: files[include], sidecarSha256: files[include + ".json"],
      resultSha256: files[path.join(imageState.handoffRoot, "result.json")] }}, imageAdmission, files };
}

/** Extend the shared cohort with the original ACPP/ROCm receipts and fresh-build
 * plugin/header capture. The same LLVM frontend selector/query used by CI applies
 * directly to the admitted installation; no copied frontend handoff is needed.
 * @param {Parameters<typeof admitLocalWindowsDpcppGpuInputs>[0]} input
 * @param {Parameters<typeof admitLocalWindowsDpcppGpuInputs>[1] & {
 * admitBase?:typeof admitLocalWindowsDpcppGpuInputs,auditAcppInputs?:typeof acppSdk.auditLocalAcppSdkInputs,
 * auditAcpp?:typeof acppSdk.auditLocalAcppSdk,readArtifacts?:typeof acppSdk.admitLocalAcppGpuArtifacts,
 * resolveFrontend?:typeof resolveAcppFrontend}} [dependencies] */
function admitLocalWindowsGpuInputs(input, dependencies = {}) {
  const base = (dependencies.admitBase || admitLocalWindowsDpcppGpuInputs)(input, dependencies),
    context = acppSdk.localAcppSdkContextFromWorkspace(base.workspace),
    hostTools = acppSdk.selectAcppTools(input.tools),
    inputs = (dependencies.auditAcppInputs || acppSdk.auditLocalAcppSdkInputs)(context, hostTools),
    sdk = (dependencies.auditAcpp || acppSdk.auditLocalAcppSdk)(context, hostTools, { auditInputs: () => inputs }),
    artifacts = (dependencies.readArtifacts || acppSdk.admitLocalAcppGpuArtifacts)(context),
    prefix = base.llvm.sdk.path, snapshot = base.llvm.sdk.snapshot.files,
    frontend = (dependencies.resolveFrontend || resolveAcppFrontend)(prefix, {
      clang: path.join(prefix, "bin/clang"), clangxx: path.join(prefix, "bin/clang++"),
      resourceInclude: path.join(prefix, "lib/clang/21/include"),
      files: Object.fromEntries(acppFrontendRows(snapshot).map(row => [ row.path, snapshot[row.path] ])),
    });
  checkBuild(artifacts.generatedInclude === path.join(sdk.build, "include") &&
    artifacts.plugin.path === path.join(sdk.build, "src/compiler/libacpp-clang.so"),
  "Local ACPP GPU artifact capture belongs to a different SDK build");
  return { ...base, acpp: { source: sdk.source, generatedInclude: artifacts.generatedInclude, plugin: artifacts.plugin.path },
    acppSdk: sdk, artifacts, frontend, hip: inputs.rocm.comgr.hip };
}

/** Build all five profiles after one cohort admission, then re-admit that
 * cohort before returning. Shared constructors retain compiler/header ABI checks.
 * This is descriptor preparation, not GPU execution or release qualification.
 * @param {Parameters<typeof admitLocalWindowsDpcppGpuInputs>[0]} input
 * @param {{admit?:typeof admitLocalWindowsGpuInputs,compose?:typeof composeWindowsDpcppGpuConfig,
 * composeAcpp?:typeof composeWindowsAcppGpuConfig} & Parameters<typeof admitLocalWindowsGpuInputs>[1]} [dependencies] */
function composeLocalWindowsGpuConfigs(input, dependencies = {}) {
  const admit = dependencies.admit || admitLocalWindowsGpuInputs, admitted = admit(input, dependencies),
    compose = dependencies.compose || composeWindowsDpcppGpuConfig, composeAcpp = dependencies.composeAcpp || composeWindowsAcppGpuConfig;
  const profiles = /** @type {Record<string,Pick<ReturnType<typeof composeWindowsDpcppGpuConfig>,"config"|"configBytes"|"configSha256">>} */
    (Object.fromEntries(gpuProfileBuildOrder.filter(name => !acppGpuProfiles.includes(name)).map(profile =>
      [ profile, compose(profile, {
        compilerRoot: profile === "oneapi" ? admitted.compilerRoot : admitted.dpcppRoot,
        sourceRoot: admitted.sourceRoot, dpcppRoot: admitted.dpcppRoot, dpcppManifest: admitted.dpcppManifest,
        host: admitted.host, tools: admitted.tools,...(profile === "dpcpp" ? { cudaRoot: admitted.cudaRoot } : {}),
        cudaImages: profile === "dpcpp" ? admitted.cudaImages : null,
      }) ])));
  for (const profile of acppGpuProfiles) {
    if (profile !== "acpp-cuda" && profile !== "acpp-hip") { throw new Error("Unsupported Windows ACPP profile"); }
    const built = composeAcpp(profile, { host: admitted.host, tools: admitted.tools, acpp: admitted.acpp, frontend: admitted.frontend,
      ...(profile === "acpp-hip" ? { hipInclude: admitted.hip.include } : {}),
      cuda: profile === "acpp-cuda" ? { sdk: admitted.cudaRoot, images: admitted.cudaImages.include } : null });
    Object.assign(profiles, { [profile]: built });
  }
  if (!isDeepStrictEqual(admitted, admit(input, dependencies))) { throw new Error("Local Windows GPU producer inputs changed while composing profiles"); }
  return { profiles, admitted, ...buildScopes.buildOnly };
}


/** @param {string} workspace */
function localWindowsDpcppSdkPaths(workspace) {
  const root = localWindowsRoot(workspace, "DPC++", "windows-dpcpp-sdk");
  return { root, ...local.localPaths(root, { descriptor: "descriptor.json", sdk: "sdk", adapters: "adapters", component: "component" }) };
}

/** @param {ReturnType<typeof localWindowsDpcppSdkPaths>} paths @param {boolean} allowMissing */
function checkDpcppOutput(paths, allowMissing) {
  if (!checkManagedRoot(paths.root, [ "sdk", "adapters", "component" ], [ "descriptor.json" ], "Local Windows DPC++ managed output",
    { allowMissing, entryLabel: name => "Local Windows DPC++ " + path.basename(name, ".json") })) { return false; }
  verifyBuildDirectoryEntries(paths.component, [ "component.json", "lib", "objects" ], "Local Windows DPC++ component");
  for (const directory of [ path.join(paths.component, "lib"), path.join(paths.component, "objects") ]) {
    canonicalBuildDirectory(directory, "Local Windows DPC++ component " + path.basename(directory));
  }
  return true;
}

/** Extract and re-admit the local IO/Hermes export returned by exportLocalWindowsSupport. @param {any} input
 * @param {typeof windowsHandoffs.windowsLocalControllerHandoffInputs} readHandoff */
function admitControllerSupport(input, readHandoff) {
  const support = requireBuildFields(input, [ "localBuildId", "io", "hermes" ], "Local Windows controller support"),
    id = support["localBuildId"], ioInput = support["io"], hermesInput = support["hermes"];
  if (!isUuid(id)) { throw new Error("Local Windows controller support needs one UUID build identity"); }
  /** @param {any} value @param {"io"|"hermes"} kind */
  const admit = (value, kind) => {
    ensure(record(value) && typeof value["root"] === "string" && typeof value["handoffSha256"] === "string" &&
      value["admitted"]?.["localBuildId"] === id && value["admitted"]?.["kind"] === kind,
    "Local Windows " + kind + " handoff differs from its export identity");
    return readHandoff(value["root"], { kind, localBuildId: id, handoffSha256: value["handoffSha256"] });
  };
  const io = admit(ioInput, "io"), hermes = admit(hermesInput, "hermes");
  if (io.localBuildId !== id || hermes.localBuildId !== id) { throw new Error("Local Windows support handoffs do not share one identity"); }
  return { id, io, hermes, hermesInput: { root: hermesInput["root"], localBuildId: id, handoffSha256: hermesInput["handoffSha256"] }};
}

/** @param {unknown} input @param {{verifyScope?:()=>unknown,resolveTools?:typeof local.localTools,environment?:NodeJS.ProcessEnv,
 * admitGpuInputs?:typeof admitLocalWindowsDpcppGpuInputs,
 * buildWindowsLlvm?:typeof buildLocalNativeWindowsLlvmSdk,
 * readWindowsHandoff?:typeof windowsHandoffs.windowsLocalControllerHandoffInputs,readLinuxHermes?:typeof linuxHermesReader.nativeHermesInputs,
 * composeDescriptor?:typeof applicationConfig.composeWindowsApplicationDescriptor,buildSdk?:typeof sdkProducer.buildWindowsStaticSdk,
 * prepareAdapters?:typeof adapterProducer.prepareWindowsAdapters,exportComponent?:typeof component.exportWindowsDpcppComponent,
 * producerInputs?:typeof component.windowsDpcppProducerInputs,matchComponent?:typeof component.matchWindowsDpcppComponent,
 * readJson?:typeof import("./build-source-inputs").readBuildJson}} [dependencies] @returns {Promise<any>} */
async function buildLocalNativeWindowsDpcppSdk(input, dependencies = {}) {
  const verifyScope = dependencies.verifyScope || local.verifyCurrentMemoryScope;
  verifyScope();
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local Windows DPC++ SDK production requires Linux x64 (WSL2)"); }
  const keys = [ "controllerSupport", "tools", "windowsHostSdk", "windowsLlvm", "workspace" ];
  ensure(record(input) && hasExactBuildFields(input, keys) && typeof input["workspace"] === "string",
    "Local Windows DPC++ needs the marked workspace, admitted Windows prerequisites and local controller handoffs");
  canonicalBuildDirectory(input["workspace"], "Local Windows DPC++ workspace");
  const args = /** @type {{controllerSupport:unknown,tools:unknown,windowsHostSdk:unknown,
    windowsLlvm:unknown,workspace:string}} */ (input),
    workspace = local.admitWorkspace(args.workspace, repo), paths = localWindowsDpcppSdkPaths(workspace),
    supportPaths = local.supportPaths(workspace),
    { jobs, environment: env, tools } = localWindowsStage("DPC++", args.tools, dependencies);

  if (!record(args.windowsHostSdk)) { throw new Error("Local Windows host-SDK input is malformed"); }
  const hostSdk = { root: args.windowsHostSdk["root"], pins: args.windowsHostSdk["pins"] };
  ensure(hostSdk.root === path.join(workspace, "windows-host-sdk", "sdk") &&
    (args.windowsHostSdk["workspace"] === undefined || args.windowsHostSdk["workspace"] === workspace),
  "Local Windows DPC++ host SDK belongs to another workspace");
  const windowsSourceFile = path.join(workspace, "windows-sources", "sources.json"),
    handoffReader = dependencies.readWindowsHandoff || windowsHandoffs.windowsLocalControllerHandoffInputs,
    llvmPaths = localWindowsLlvmSdkPaths(workspace),
    buildWindowsLlvm = dependencies.buildWindowsLlvm || buildLocalNativeWindowsLlvmSdk,
    admitGpu = dependencies.admitGpuInputs || admitLocalWindowsDpcppGpuInputs,
    readLinuxHermes = dependencies.readLinuxHermes || linuxHermesReader.nativeHermesInputs,
    compose = dependencies.composeDescriptor || applicationConfig.composeWindowsApplicationDescriptor;

  /** Re-read original workspace and transport receipts around production or warm admission. */
  const admitInputs = () => {
    canonicalBuildDirectory(llvmPaths.root, "Local Windows LLVM SDK");
    const controller = admitControllerSupport(args.controllerSupport, handoffReader),
      sourceSha256 = fileHash(windowsSourceFile),
      admittedGpu = admitGpu({ workspace, windowsSdkRoot: hostSdk.root, windowsSdkPins: hostSdk.pins,
        windowsSourceSha256: sourceSha256, tools }, { verifyScope, resolveTools: () => tools }),
      llvm = buildWindowsLlvm({ workspace, windowsHostSdk: hostSdk, hermes: controller.hermesInput, tools },
        { verifyScope, environment: env, requireExisting: true }),
      { descriptorSha256, provenanceSha256 } = llvm,
      handoff = { workspace, root: llvmPaths.root, output: llvmPaths.output, descriptor: llvmPaths.descriptor,
        provenance: llvmPaths.provenance, descriptorSha256, provenanceSha256 },
      mismatch = "Local Windows LLVM handoff differs from the current full warm admission";
    ensure(isSha256(descriptorSha256) && isSha256(provenanceSha256), mismatch);
    checkFields(llvm, handoff, mismatch);
    checkFields(args.windowsLlvm, handoff, mismatch);

    const hermesAot = readLinuxHermes(path.join(supportPaths.hermesSdk, "result.json")),
      llvmReadobj = path.join(admittedGpu.tools.toolRoot, "llvm-readobj");
    ensure(admittedGpu.tools.files?.[llvmReadobj], "Local Windows DPC++ descriptor needs admitted Linux llvm-readobj");
    const llvmDescriptor = dependencies.readJson ? dependencies.readJson(llvmPaths.descriptor) :
        readBuildJsonSnapshot(llvmPaths.descriptor, undefined, { sha256: descriptorSha256, message: mismatch }).value,
      descriptor = compose(controllerInputs(llvmDescriptor, controller, hermesAot, admittedGpu.tools.toolRoot));
    return { sourceSha256, gpu: admittedGpu, controller, hermesAot, descriptor, handoff };
  };

  const existing = checkDpcppOutput(paths, true), before = admitInputs(), descriptorSha256 = existing ?
      verifyStableBuildJson(paths.descriptor, before.descriptor, "Local Windows DPC++ descriptor") : undefined,
    sdkReceipt = path.join(paths.sdk, "result.json"), adapterReceipt = path.join(paths.adapters, "result.json"),
    componentReader = dependencies.producerInputs || component.windowsDpcppProducerInputs,
    match = dependencies.matchComponent || component.matchWindowsDpcppComponent;
  let exportedComponent;
  const buildEnv = { ...env,
    ...dpcppEnvironment(before.gpu.dpcppRoot, path.dirname(path.dirname(tools.cc)), before.gpu.tools.toolRoot,
      [ path.dirname(tools.cmake), path.dirname(tools.ninja) ]) };
  if (!existing) {
    const parent = path.dirname(paths.root);
    ensure(fs.realpathSync(parent) === parent, "Local Windows DPC++ workspace parent is not canonical");
    fs.mkdirSync(paths.root, { mode: 0o700 });
    writeJsonExclusive(paths.descriptor, before.descriptor, 0o444);
    // The original producer invokes CMake by name and probes DPC++; do not inherit
    // Windows/WSL PATH entries or another installation's compiler runtime libraries.
    (dependencies.buildSdk || sdkProducer.buildWindowsStaticSdk)(windowsSourceFile,
      paths.descriptor, before.gpu.dpcppRoot, before.gpu.cudaRoot, paths.sdk, buildEnv);
  }
  canonicalBuildFile(sdkReceipt, "Original Windows DPC++ SDK receipt");
  const checkedDescriptorSha256 = verifyStableBuildJson(paths.descriptor, before.descriptor, "Local Windows DPC++ descriptor"),
    sdkReceiptSha256 = fileHash(sdkReceipt), expected = { sdkFile: sdkReceipt, sdkSha256: sdkReceiptSha256,
      descriptorFile: paths.descriptor, descriptorSha256: checkedDescriptorSha256,
      sourcesFile: windowsSourceFile, sourcesSha256: before.sourceSha256, dpcppRoot: before.gpu.dpcppRoot,
      compilerSha256: before.gpu.dpcppManifest.dpcpp.clangxx.sha256 };
  if (!existing) {
    (dependencies.prepareAdapters || adapterProducer.prepareWindowsAdapters)(sdkReceipt, paths.descriptor, before.gpu.cudaRoot,
      paths.adapters, buildEnv, expected);
    exportedComponent = (dependencies.exportComponent || component.exportWindowsDpcppComponent)(adapterReceipt, before.gpu.cudaRoot,
      paths.component, buildEnv, expected);
  }

  checkDpcppOutput(paths, false);
  canonicalBuildFile(sdkReceipt, "Original Windows DPC++ SDK receipt");
  canonicalBuildFile(adapterReceipt, "Original Windows adapter receipt");
  const original = componentReader(adapterReceipt, before.gpu.cudaRoot, env, expected);
  ensure(original.files[sdkReceipt] === sdkReceiptSha256 && original.files[paths.descriptor] === checkedDescriptorSha256 &&
    original.files[windowsSourceFile] === before.sourceSha256 &&
    original.files[path.join(before.gpu.dpcppRoot, "bin/clang++")] === expected.compilerSha256,
  "Windows adapters differ from the admitted local SDK, descriptor, sources or DPC++ compiler");
  // The matcher rehashes every producer input after the full workspace re-admission.
  const after = admitInputs(), checkedComponent = match(paths.component, original);
  checkDpcppOutput(paths, false);
  ensure(hashesMatch(checkedComponent.files), "Local Windows DPC++ component changed during final input admission");
  ensure((!descriptorSha256 || descriptorSha256 === checkedDescriptorSha256) && isDeepStrictEqual(before, after) &&
    (!exportedComponent || (isDeepStrictEqual(exportedComponent.link, checkedComponent.link) &&
      isDeepStrictEqual(exportedComponent.files, checkedComponent.files))) && fileHash(sdkReceipt) === sdkReceiptSha256 &&
    fileHash(paths.descriptor) === checkedDescriptorSha256 && original.producer.path === adapterReceipt &&
    fileHash(adapterReceipt) === original.producer.sha256,
  "Local Windows DPC++ inputs or component changed during production; preserve the workspace output");
  return { workspace, root: paths.root, descriptor: paths.descriptor, descriptorSha256: checkedDescriptorSha256,
    sdk: { root: paths.sdk, receipt: sdkReceipt, receiptSha256: sdkReceiptSha256 },
    adapters: { root: paths.adapters, receipt: adapterReceipt, receiptSha256: original.producer.sha256 },
    component: { root: paths.component, receipt: path.join(paths.component, "component.json"), link: checkedComponent.link, files: checkedComponent.files },
    jobs, ...buildScopes.compiled, reused: existing };
}


/** Stable paths under the marked workspace; original producer receipts are the only build registry.
 * @param {string} workspace @param {string} archiveName */
function localWindowsHostComponentPaths(workspace, archiveName) {
  checkBuild(resolvedPath(workspace) && /^[A-Za-z0-9][A-Za-z0-9._+-]{0,159}\.zip$/.test(archiveName || ""),
    "Local Windows host-component workspace or pinned CUDA archive name is invalid");
  const root = path.join(workspace, "windows-host-component");
  return { workspace, root, ...local.localPaths(root, {
    archives: "archives", archive: "archives/" + archiveName, resources: "resources", resourcesConfig: "resources-config.json",
    comgr: "comgr", hiprtcSource: "hiprtc-source", hiprtc: "hiprtc", hiprtcConfig: "hiprtc-config.json",
    cudart: "cudart", amdhip: "amdhip", acpp: "acpp", component: "component",
  }) };
}

/** @param {ReturnType<typeof localWindowsHostComponentPaths>} paths @param {boolean} allowMissing */
function checkHostComponentOutput(paths, allowMissing) {
  return checkManagedRoot(paths.root, [ "archives", "resources", "comgr", "hiprtc-source", "hiprtc", "cudart", "amdhip", "acpp", "component" ],
    [ "resources-config.json", "hiprtc-config.json" ], "Local Windows host-component managed root", { allowMissing }) &&
    checkManagedRoot(paths.archives, [], [ path.basename(paths.archive) ], "Local Windows host-component archive cache");
}

/** Serialize one stable descriptor without overwriting prior state. @param {string} file @param {unknown} value */
function writeJsonOnce(file, value) {
  checkBuild(Buffer.byteLength(JSON.stringify(value, null, 2) + "\n") <= (8 << 20), "Local Windows host-component descriptor exceeds its bound");
  writeJsonExclusive(file, value, 0o600);
  verifyStableBuildJson(file, value, "Local Windows host-component descriptor");
}

/** Preserve the original local ROCm CLR commit in a normal checkout required by the HIPRTC producer.
 * @param {string} source @param {string} output @param {string} git @param {NodeJS.ProcessEnv} env
 * @param {(command:string,args:string[],options:Record<string,unknown>)=>any} execute */
function prepareLocalHiprtcSource(source, output, git, env, execute = spawnSync) {
  checkBuild(resolvedPath(source) && resolvedPath(output) && resolvedPath(git) && !existingEntry(output),
    "Local HIPRTC checkout requires the pinned bare CLR source and a new output path");
  checkoutHiprtc(source, output, windowsHiprtc.clrRevision, localGit(git, env, execute));
  return output;
}

/** @param {string} git @param {NodeJS.ProcessEnv} env
 * @param {(command:string,args:string[],options:Record<string,unknown>)=>any} execute */
function localGit(git, env, execute) {
  /** @param {string[]} args @param {string} [label] */
  return (args, label = "pinned source check") => {
    const result = execute(git, args, { cwd: repo, env, encoding: "utf8", timeout: 120000, maxBuffer: 4 << 20 });
    if (!commandSucceeded(result) || typeof result.stdout !== "string") {
      throw new Error("Local HIPRTC " + label + " failed", { cause: result.error });
    }
    return result.stdout.trim();
  };
}

/** @param {string} source @param {string} git @param {NodeJS.ProcessEnv} env
 * @param {(command:string,args:string[],options:Record<string,unknown>)=>any} execute */
function verifyLocalHiprtcSource(source, git, env, execute = spawnSync) {
  const revision = windowsHiprtc.clrRevision, run = localGit(git, env, execute);
  if (!resolvedPath(source) || !resolvedPath(git)) { throw new Error("Local HIPRTC source paths must be canonical and absolute"); }
  canonicalBuildDirectory(source, "Local HIPRTC source checkout");
  checkBuild(run([ "-C", source, "rev-parse", "HEAD" ]) === revision && run([ "-C", source, "diff", "--quiet", "HEAD", "--", "hipamd", "rocclr" ]) === "" &&
    run([ "-C", source, "status", "--porcelain=v1", "--untracked-files=all", "--", "hipamd", "rocclr" ]) === "",
  "Local HIPRTC source checkout is changed or not the original pinned CLR revision");
  return { source, revision };
}

/** Download only the public pinned CUDA Runtime archive. @param {string} output @param {any} catalog
 * @param {(command:string,args:string[],options:Record<string,unknown>)=>any} [execute] */
function downloadWindowsCudart(output, catalog, execute = spawnSync) {
  if (!resolvedPath(output) || !catalog?.archive || !Number.isSafeInteger(catalog.archive.bytes) || catalog.archive.bytes < 1 ||
      !isSha256(catalog.archive.sha256 || "") || !/^https:\/\//.test(catalog.archive.url || "")) {
    throw new Error("Pinned Windows CUDA Runtime download descriptor is invalid");
  }
  const result = execute("/usr/bin/curl", cudartArgs(catalog.archive, output, 300), {
    cwd: path.dirname(output), env: { PATH: "/usr/bin:/bin", LC_ALL: "C", LANG: "C" },
    stdio: "inherit", timeout: 305000 });
  checkCommand(result, "Pinned Windows CUDA Runtime download failed");
  return output;
}

/** Re-admit original workspace source/LLVM/HIP/DPC++ inputs without rebuilding them.
 * @param {string} workspace @param {ReturnType<typeof local.localTools>} tools @param {NodeJS.ProcessEnv} env
 * @param {{verifyLinuxLlvm?:typeof publicLinuxLlvm.verifyLinuxLlvmAdmission,auditRocmComgrInputs?:typeof localRocm.auditLocalRocmComgrInputs,
 * verifyRocmInputs?:typeof localRocm.verifyRocmBuildInputs,auditRocmSources?:typeof ciSources.verifyRocmSources,
 * auditRocmComgr?:typeof ciRocm.auditRocmComgrSdk,auditDpcppCuda?:typeof dpcppInputs.auditDpcppCudaInputs,
 * prepareAcppSources?:typeof localAcpp.prepareLocalAcppSources,run?:typeof local.runCommand,verifyAcppSource?:typeof ciSources.verifyAcppSource}} dependencies */
function admitWorkspaceInputs(workspace, tools, env, dependencies) {
  const support = local.supportPaths(workspace), verifyLinux = dependencies.verifyLinuxLlvm || publicLinuxLlvm.verifyLinuxLlvmAdmission,
    linux = verifyLinux(support.llvmSdk);
  checkBuild(matchesLinuxLlvm(linux, support.llvmSdk),
    "Local Windows host component requires the audited original Linux LLVM 21.1.8 SDK");
  const rocmContext = localRocm.localRocmSdkContext(localRocm.localRocmSdkContextFromWorkspace(workspace)),
    rocmTools = { cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake },
    auditRocm = dependencies.auditRocmComgrInputs || localRocm.auditLocalRocmComgrInputs,
    rocmAuditDependencies = /** @type {NonNullable<Parameters<typeof localRocm.auditLocalRocmComgrInputs>[2]>} */ ({});
  if (dependencies.verifyRocmInputs) { rocmAuditDependencies.verifyInputs = dependencies.verifyRocmInputs; }
  rocmAuditDependencies.verifySources = dependencies.auditRocmSources || ciSources.verifyRocmSources;
  if (dependencies.auditRocmComgr) { rocmAuditDependencies.auditComgr = dependencies.auditRocmComgr; }
  const rocm = auditRocm(rocmContext, rocmTools, rocmAuditDependencies),
    dpcppState = local.localDpcppCudaState(support), dpcppManifest = readBuildJson(dpcppState.manifest),
    dpcpp = (dependencies.auditDpcppCuda || dpcppInputs.auditDpcppCudaInputs)(dpcppState, dpcppManifest),
    acppContext = localAcpp.localAcppSdkContextFromWorkspace(workspace, localRocm.observedRocmResult(rocmContext)),
    acppTools = localAcpp.selectAcppTools(tools),
    prepareAcppSources = dependencies.prepareAcppSources || localAcpp.prepareLocalAcppSources;
  prepareAcppSources(acppContext, acppTools, env, dependencies.run || local.runCommand);
  const acppPaths = localAcpp.localAcppSdkPaths(workspace), acppSource = (dependencies.verifyAcppSource || ciSources.verifyAcppSource)({ env }, {
    source: acppPaths.fetch, preparedReceipt: acppPaths.preparedReceipt, preparedCheckout: acppPaths.preparedCheckout }, tools.git);
  canonicalBuildDirectory(acppPaths.preparedCheckout, "Pinned local AdaptiveCpp checkout");
  return { support, linux, rocmContext, rocm, dpcppState, dpcpp, acppPaths, acppSource };
}

/** @param {any} result @param {ReturnType<typeof localWindowsLlvmSdkPaths>} paths @param {string} workspace
 * @param {number} jobs */
function validateWindowsLlvmResult(result, paths, workspace, jobs) {
  checkBuild(result && result.workspace === workspace && result.root === paths.root && result.output === paths.output && result.descriptor === paths.descriptor &&
    result.provenance === paths.provenance && result.jobs === jobs &&
    hasBuildScope(result, buildScopes.compiled) && localId.test(result.admission?.admission?.generationId || ""),
  "Local Windows LLVM result is incomplete or belongs to another workspace");
  regularFile(paths.descriptor, "Local Windows LLVM descriptor");
  canonicalBuildDirectory(paths.output, "Local Windows LLVM producer output");
  return result;
}

/** @param {any} first @param {any} second */
function sameWindowsLlvm(first, second) {
  const fields = [ "workspace", "root", "output", "descriptor", "provenance", "archive", "descriptorSha256", "provenanceSha256", "jobs",
    "buildOnly", "compiled", "executed", "publicationQualified" ];
  return fields.every(key => isDeepStrictEqual(first[key], second[key])) &&
    first.admission?.admission?.generationId === second.admission?.admission?.generationId &&
    fileHash(first.descriptor) === first.descriptorSha256 && fileHash(second.descriptor) === second.descriptorSha256 &&
    fileHash(first.provenance) === first.provenanceSha256 && fileHash(second.provenance) === second.provenanceSha256;
}

/** Build/re-admit the original WSL static Windows host-component path.
 * Input is the marked native workspace, the real local Windows SDK/Hermes handoffs, and the exact selected tools.
 * No CI run identity is created. Partial or stale managed output is preserved and rejected.
 * @param {WindowsHostInput} input
 * @param {{verifyScope?:()=>unknown,admitWorkspace?:typeof local.admitWorkspace,resolveTools?:typeof local.localTools,
 * readWindowsHostSdk?:typeof windowsHostReader.windowsHostSdkInputs,readHermes?:typeof windowsHandoffs.windowsLocalControllerHandoffInputs,
 * verifyLinuxLlvm?:typeof publicLinuxLlvm.verifyLinuxLlvmAdmission,verifyRocmInputs?:typeof localRocm.verifyRocmBuildInputs,
 * auditRocmSources?:typeof ciSources.verifyRocmSources,auditRocmComgrInputs?:typeof localRocm.auditLocalRocmComgrInputs,
 * auditRocmComgr?:typeof ciRocm.auditRocmComgrSdk,verifyAcppSource?:typeof ciSources.verifyAcppSource,
 * auditDpcppCuda?:typeof dpcppInputs.auditDpcppCudaInputs,prepareAcppSources?:typeof localAcpp.prepareLocalAcppSources,
 * run?:typeof local.runCommand,buildWindowsLlvm?:typeof buildLocalNativeWindowsLlvmSdk,
 * composeResourcesConfig?:typeof ciRocm.rocmResourcesConfig,buildResources?:typeof rocmResources.buildResources,
 * verifyDeviceResources?:typeof windowsResources.verifyWindowsDeviceResources,
 * configureComgr?:typeof windowsResources.configureWindowsComgrSdk,buildComgr?:typeof windowsResources.buildWindowsComgrSdk,
 * prepareHiprtcSource?:typeof prepareLocalHiprtcSource,verifyHiprtcSource?:typeof verifyLocalHiprtcSource,
 * buildHiprtc?:typeof windowsHiprtc.buildNativeWindowsHiprtcSdk,buildAcpp?:typeof windowsAcpp.buildWindowsAcppStaticHost,
 * cudartCatalog?:typeof windowsCudart.windowsCudartCatalog,downloadCudart?:typeof downloadWindowsCudart,
 * prepareCudart?:typeof windowsCudart.prepareWindowsCudart,readCudart?:typeof windowsCudart.windowsCudartInputs,
 * prepareAmdhip?:typeof windowsAmdhip.prepareLocalAmdhipWindows,amdhipCatalog?:typeof windowsAmdhip.windowsAmdhipCatalog,
 * readAmdhip?:typeof windowsAmdhip.windowsAmdhipInputs,
 * verifyProducers?:typeof hostComponent.verifyWindowsHostComponentProducers,matchComponent?:typeof hostComponent.matchWindowsHostComponent,
 * readComponent?:typeof hostComponent.windowsHostComponentInputs,exportComponent?:typeof hostComponent.exportWindowsHostComponent,
 * executeGit?:(command:string,args:string[],options:Record<string,unknown>)=>any,executeDownload?:typeof spawnSync,
 * environment?:NodeJS.ProcessEnv}} [dependencies] */
async function buildLocalNativeWindowsHostComponent(input, dependencies = {}) {
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  checkBuild(process.platform === "linux" && process.arch === "x64",
    "Local Windows host-component production requires Linux x64 (WSL2)");
  requireBuildFields(input, [ "hermes", "tools", "windowsHostSdk", "workspace" ], "Local Windows host-component input");
  if (!resolvedPath(input.workspace)) { throw new Error("Local Windows host-component workspace must be canonical and absolute"); }
  const { hostSdk, hermes } = hostInputs(input), { tools } = input;
  requireBuildFields(tools, toolNames, "Local Windows host-component tools");
  checkBuild(resolvedPath(hostSdk.root) && validHostSdkPins(hostSdk.pins) &&
    resolvedPath(hermes.root) && localId.test(hermes.localBuildId) &&
    isSha256(hermes.handoffSha256) && Object.values(tools).every(resolvedPath),
  "Local Windows host-component SDK, Hermes or tool identity is invalid");

  const workspace = (dependencies.admitWorkspace || local.admitWorkspace)(input.workspace, repo),
    mismatch = "Local Windows host-component tools or workspace differ from their pinned selection",
    { jobs, environment } = localWindowsStage("host-component", tools, dependencies, mismatch);
  if (workspace !== input.workspace) { throw new Error(mismatch); }
  const catalog = (dependencies.cudartCatalog || windowsCudart.windowsCudartCatalog)(),
    paths = localWindowsHostComponentPaths(workspace, catalog.archive.fileName), existing = checkHostComponentOutput(paths, true),
    sdkAdmission = (dependencies.readWindowsHostSdk || windowsHostReader.windowsHostSdkInputs)(hostSdk.root, hostSdk.pins),
    hermesAdmission = (dependencies.readHermes || windowsHandoffs.windowsLocalControllerHandoffInputs)(hermes.root,
      { kind: "hermes", localBuildId: hermes.localBuildId, handoffSha256: hermes.handoffSha256 });
  checkBuild(sdkAdmission.root === hostSdk.root && isDeepStrictEqual(sdkAdmission.pins, hostSdk.pins) && hermesAdmission.kind === "hermes" &&
    hermesAdmission.localBuildId === hermes.localBuildId && hermesAdmission.handoffSha256 === hermes.handoffSha256 && hermesAdmission.intelRuntime,
  "Local Windows host-component support inputs failed their original public admissions");

  const before = admitWorkspaceInputs(workspace, tools, environment, dependencies), windowsLlvmPaths = localWindowsLlvmSdkPaths(workspace),
    buildWindowsLlvm = dependencies.buildWindowsLlvm || buildLocalNativeWindowsLlvmSdk,
    makeLlvmInput = () => ({ workspace, windowsHostSdk: hostSdk, hermes, tools }),
    llvmResult = validateWindowsLlvmResult(buildWindowsLlvm(makeLlvmInput(), { environment }), windowsLlvmPaths, workspace, jobs),
    composeResourcesConfig = dependencies.composeResourcesConfig || ciRocm.rocmResourcesConfig,
    resourcesConfig = composeResourcesConfig({ source: before.rocmContext.paths.source, llvmSdk: before.linux.sdk.path,
      hipIncludeRoot: before.rocm.state.hipIncludeRoot }, { cc: tools.cc, cxx: tools.cxx, cmake: tools.cmake }, "win32");
  if (resourcesConfig?.target !== "win32") { throw new Error("Windows ROCm resource descriptor must use the public win32 target"); }

  const common = { llvmOutput: llvmResult.output, comgrResult: path.join(paths.comgr, "result.json"),
      acppResult: path.join(paths.acpp, "result.json"), hiprtcResult: path.join(paths.hiprtc, "result.json") },
    readComponent = dependencies.readComponent || hostComponent.windowsHostComponentInputs,
    verifyProducers = dependencies.verifyProducers || hostComponent.verifyWindowsHostComponentProducers,
    matchComponent = dependencies.matchComponent || hostComponent.matchWindowsHostComponent,
    verifyDevice = dependencies.verifyDeviceResources || windowsResources.verifyWindowsDeviceResources,
    readCudart = dependencies.readCudart || windowsCudart.windowsCudartInputs,
    readAmdhip = dependencies.readAmdhip || windowsAmdhip.windowsAmdhipInputs,
    hiprtc = hiprtcConfig(paths.hiprtcSource, llvmResult.descriptor, before.rocm.state.hipIncludeRoot,
      common.comgrResult, paths.resources, path.join(before.linux.sdk.path, "bin/llvm-ar"), paths.hiprtc),
    { deviceReceipt: resourceReceipt, deviceInstall } = hiprtc;

  const verifyConfigs = () => {
    verifyStableBuildJson(paths.resourcesConfig, resourcesConfig, "Windows ROCm resource config");
    verifyStableBuildJson(paths.hiprtcConfig, hiprtc, "Windows HIPRTC config");
  };
  if (existing) { verifyConfigs(); } else {
    fs.mkdirSync(paths.root, { mode: 0o700 }); fs.mkdirSync(paths.archives, { mode: 0o700 });
    writeJsonOnce(paths.resourcesConfig, resourcesConfig);
    (dependencies.buildResources || rocmResources.buildResources)(resourcesConfig, paths.resources, environment);

    verifyDevice(resourceReceipt, deviceInstall);
    (dependencies.configureComgr || windowsResources.configureWindowsComgrSdk)({ source: path.join(before.rocmContext.paths.source, "roots/rocmLlvm"),
      descriptorFile: llvmResult.descriptor, targetLlvm: llvmResult.output,
      nativeLlvm: before.linux.sdk.path, hostCompiler: tools.cc, deviceReceipt: resourceReceipt, deviceInstall,
      output: paths.comgr, jobs }, environment);
    (dependencies.buildComgr || windowsResources.buildWindowsComgrSdk)(paths.comgr, environment);

    const hiprtcSourcePrep = dependencies.prepareHiprtcSource || prepareLocalHiprtcSource,
      hiprtcSourceCheck = dependencies.verifyHiprtcSource || verifyLocalHiprtcSource,
      gitEnv = hiprtcEnvironment(environment);
    hiprtcSourcePrep(before.rocmContext.paths.source + "/roots/clr", paths.hiprtcSource, tools.git, gitEnv, dependencies.executeGit || spawnSync);
    hiprtcSourceCheck(paths.hiprtcSource, tools.git, gitEnv, dependencies.executeGit || spawnSync);
    writeJsonOnce(paths.hiprtcConfig, hiprtc);
    (dependencies.buildHiprtc || windowsHiprtc.buildNativeWindowsHiprtcSdk)(hiprtc, environment);

    (dependencies.downloadCudart || downloadWindowsCudart)(paths.archive, catalog, dependencies.executeDownload || spawnSync);
  }

  // A fresh download and a cached archive must bind the same local runtime receipts.
  const archive = regularFileSnapshot(paths.archive, "Pinned Windows CUDA Runtime archive", catalog.archive.bytes);
  checkBuild(archive.size === catalog.archive.bytes && archive.sha256 === catalog.archive.sha256,
    "Local Windows CUDA Runtime archive differs from its public pin");
  if (!existing) {
    if (dependencies.prepareCudart) { dependencies.prepareCudart(paths.archive, paths.cudart); } else {
      (dependencies.run || local.runCommand)(process.execPath, [ path.join(repo, "scripts/prepare-native-cudart-windows.js"), paths.archive, paths.cudart ],
        { label: "Pinned Windows CUDA Runtime preparation", env: environment, cwd: repo });
    }
  }
  const resource = existing ? verifyDevice(resourceReceipt, deviceInstall) : undefined, cudart = readCudart(paths.cudart);
  checkBuild(cudart.cudartStatic === path.join(paths.cudart, "runtime/cudart_static.lib") &&
    cudart.receipt?.source?.archivePath === paths.archive && cudart.receipt.source.sha256 === catalog.archive.sha256,
  "Local Windows CUDA Runtime output does not retain its original pinned archive provenance");

  const amdhipBuildId = existing ? undefined : randomUUID();
  if (amdhipBuildId) {
    const amdhip = await (dependencies.prepareAmdhip || windowsAmdhip.prepareLocalAmdhipWindows)({
      sourceRoot: before.rocmContext.paths.source, llvmOutput: before.support.llvmSdk,
      llvmLib: path.join(before.linux.sdk.path, "bin/llvm-lib"), output: paths.amdhip, localBuildId: amdhipBuildId }, environment);
    checkBuild(amdhip?.localBuildId === amdhipBuildId, "Local AMDHIP producer returned another build identity");
  }
  const amdhipInputs = readAmdhip(paths.amdhip), amdhipCatalog = (dependencies.amdhipCatalog || windowsAmdhip.windowsAmdhipCatalog)(),
    localBuildId = amdhipInputs.receipt?.localBuildId;
  checkBuild(amdhipInputs.amdhip64 === path.join(paths.amdhip, amdhipCatalog.library.fileName) &&
    (existing ? typeof localBuildId === "string" && localId.test(localBuildId) : localBuildId === amdhipBuildId),
  "Local AMDHIP output does not preserve the original local source/tool identity");
  if (existing) {
    checkBuild(resource?.sha256 === fileHash(resourceReceipt), "Windows ROCm resource receipt changed");
  } else {
    (dependencies.buildAcpp || windowsAcpp.buildWindowsAcppStaticHost)({ source: before.acppPaths.preparedCheckout,
      descriptorFile: llvmResult.descriptor, descriptor: readBuildJson(llvmResult.descriptor), targetLlvm: llvmResult.output,
      nativeTools: path.join(before.linux.sdk.path, "bin"), cuda: before.dpcppState.cudaRoot, cudartStatic: cudart.cudartStatic,
      cudaDeviceLibs: path.join(before.dpcppState.cudaRoot, "nvvm/libdevice"), rocm: before.rocm.state.hipHeadersRoot,
      amdhip64: amdhipInputs.amdhip64, rocmDeviceLibs: path.join(deviceInstall, "amdgcn/bitcode"), rocmReceipt: resourceReceipt,
      output: paths.acpp, jobs }, environment);
    (dependencies.exportComponent || hostComponent.exportWindowsHostComponent)({ ...common, output: paths.component }, environment);
  }

  const after = admitWorkspaceInputs(workspace, tools, environment, dependencies),
    finalLlvm = validateWindowsLlvmResult(buildWindowsLlvm(makeLlvmInput(), { environment }), windowsLlvmPaths, workspace, jobs);
  checkBuild(isDeepStrictEqual(before, after) && sameWindowsLlvm(llvmResult, finalLlvm),
    "Local Windows host-component inputs changed during production; preserve the output");
  const device = verifyDevice(resourceReceipt, deviceInstall), original = verifyProducers(common, environment);
  checkBuild(original.llvm.admission.generationId === llvmResult.admission.admission.generationId,
    "Windows host component producers differ from the locally admitted LLVM generation");
  const matched = matchComponent(paths.component, original), component = readComponent(paths.component);
  if (!isDeepStrictEqual(matched, component)) { throw new Error("Windows host component changed during original producer admission"); }
  checkHostComponentOutput(paths, false);
  checkBuild(isDeepStrictEqual(cudart, readCudart(paths.cudart)) && isDeepStrictEqual(amdhipInputs, readAmdhip(paths.amdhip)),
    "Local Windows CUDA or AMD runtime changed during host-component admission");
  verifyConfigs();
  checkBuild(device.sha256 === fileHash(resourceReceipt), "Windows ROCm resource receipt changed");
  verifyFileSnapshot(archive, "Pinned Windows CUDA Runtime archive", catalog.archive.bytes);
  return { workspace, root: paths.root, componentRoot: paths.component, component, producers: original.provenance,
    windowsLlvm: { output: llvmResult.output, descriptor: llvmResult.descriptor, generationId: original.llvm.admission.generationId },
    resources: { root: paths.resources, receipt: resourceReceipt, receiptSha256: device.sha256 },
    comgr: { root: paths.comgr, result: common.comgrResult }, hiprtc: { source: paths.hiprtcSource, root: paths.hiprtc, result: common.hiprtcResult },
    acpp: { root: paths.acpp, result: common.acppResult }, cudart, amdhip64: amdhipInputs,
    jobs, ...buildScopes.compiled, reused: existing };
}


/** @param {string} workspace @param {string} output */
function localWindowsSdkStagePaths(workspace, output) {
  ensure(resolvedPath(output), "Local Windows SDK stage output must be a canonical absolute path");
  const parent = path.dirname(output);
  ensure(containedPath(workspace, output) && !existingEntry(output) &&
    fs.realpathSync(parent) === parent && fs.statSync(parent).isDirectory(),
  "Local Windows SDK stage output must be a fresh workspace-owned directory; preserve any existing output");
  const gpuConfigs = path.join(output, "gpu-configs"), gpuOutputs = path.join(output, "gpu");
  return { root: output, gpuConfigs, gpuOutputs, configFile: path.join(output, "native-windows-sdk.json") };
}

/** @param {unknown} result @param {string} workspace @param {string} label */
function assertWorkspaceResult(result, workspace, label) {
  ensure(record(result) && result["workspace"] === workspace, label + " belongs to another workspace");
}

/** Build or re-admit the local Windows SDK/application descriptor graph; no app link or execution occurs.
 * @param {unknown} input
 * @param {{verifyScope?:()=>unknown,resolveTools?:typeof local.localTools,environment?:NodeJS.ProcessEnv,
 * prepareWindowsSources?:typeof local.prepareOrAdmitWindowsSources,buildHostSdk?:typeof buildLocalNativeWindowsHostSdk,
 * admitHostSdk?:typeof windowsHostReader.windowsHostSdkInputs,admitControllerSupport?:(value:any)=>any,
 * buildWindowsLlvm?:typeof buildLocalNativeWindowsLlvmSdk,
 * buildDpcppSdk?:typeof buildLocalNativeWindowsDpcppSdk,
 * buildHostComponent?:typeof buildLocalNativeWindowsHostComponent,
 * composeGpuConfigs?:typeof composeLocalWindowsGpuConfigs,buildGpu?:typeof gpuBuilder.buildNativeWindowsGpu,
 * readLinuxHermes?:typeof linuxHermesReader.nativeHermesInputs,readJson?:typeof readBuildJson,
 * composeDescriptor?:typeof applicationConfig.composeWindowsApplicationDescriptor,
 * admitApplication?:typeof windowsApplication.windowsApplicationInputs,
 * verifyApplicationFiles?:typeof windowsApplication.verifyWindowsApplicationFiles,
 * validateConfig?:typeof windowsController.validateWindowsControllerConfig,systemImports?:typeof windowsController.windowsSystemImports,
 * reviewNotices?:typeof checkNativeNoticeReview,validateNotice?:typeof release.noticeInput}} [dependencies]
 * @returns {Promise<any>} */
async function buildLocalNativeWindowsSdk(input, dependencies = {}) {
  const verifyScope = dependencies.verifyScope || local.verifyCurrentMemoryScope;
  verifyScope();
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local Windows SDK graph requires Linux x64 (WSL2)"); }
  const args = requireBuildFields(input, [ "controllerSupport", "coreArchive", "linuxSdk", "output", "tools", "workspace" ], "Local Windows SDK input");
  if (typeof args["workspace"] !== "string") { throw new Error("Local Windows SDK workspace must be marked and canonical"); }
  const workspace = local.admitWorkspace(args["workspace"], repo);
  if (workspace !== args["workspace"]) { throw new Error("Local Windows SDK workspace must be canonical and marked"); }
  const paths = localWindowsSdkStagePaths(workspace, args["output"]),
    { jobs, environment, tools } = localWindowsStage("SDK", args["tools"], dependencies);

  const support = local.supportPaths(workspace), linuxSdk = args["linuxSdk"];
  if (!record(linuxSdk)) { throw new Error("Admitted local Linux SDK result is required"); }
  ensure(linuxSdk["workspace"] === workspace && local.matchesSourcePaths(linuxSdk, support) && linuxSdk["jobs"] === jobs,
    "Local Windows SDK needs the current buildLocalNativeSdk result for this workspace and MOM_BUILD_JOBS");
  const coreArchive = args["coreArchive"];
  canonicalBuildFile(coreArchive, "Original WSL-copied Windows Core archive", 256 << 20);
  ensure(/\.lib$/i.test(coreArchive), "Local Windows SDK Core input must be the original .lib archive");
  canonicalBuildFile(path.join(path.dirname(coreArchive), "inputs.json"), "Original Windows Core producer receipt", 8 << 20);

  const prepareSources = dependencies.prepareWindowsSources || local.prepareOrAdmitWindowsSources,
    windowsSources = prepareSources(workspace, { environment }),
    expectedSourceRoot = path.join(workspace, "windows-sources"), expectedSourceReceipt = path.join(expectedSourceRoot, "sources.json");
  assertWorkspaceResult(windowsSources, workspace, "Prepared Windows sources");
  ensure(windowsSources.root === expectedSourceRoot && windowsSources.receipt === expectedSourceReceipt &&
    isSha256(windowsSources.receiptSha256 || ""), "Local Windows source preparation returned another source receipt");

  const windowsHostSdk = await (dependencies.buildHostSdk || buildLocalNativeWindowsHostSdk)({ workspace }, { verifyScope, environment }),
    hostSdk = { root: windowsHostSdk.root, pins: windowsHostSdk.pins };
  assertWorkspaceResult(windowsHostSdk, workspace, "Windows host SDK");
  ensure(hostSdk.root === path.join(workspace, "windows-host-sdk", "sdk") && validHostSdkPins(hostSdk.pins),
    "Local Windows host-SDK producer returned invalid root or receipt pins");
  const admitHostSdk = dependencies.admitHostSdk || windowsHostReader.windowsHostSdkInputs,
    hostAdmission = admitHostSdk(hostSdk.root, hostSdk.pins);
  ensure(hostAdmission.root === hostSdk.root && isDeepStrictEqual(hostAdmission.pins, hostSdk.pins),
    "Local Windows host-SDK reader returned another admission");

  const admitController = dependencies.admitControllerSupport || ((value) => admitControllerSupport(value,
      windowsHandoffs.windowsLocalControllerHandoffInputs)), controller = admitController(args["controllerSupport"]);
  ensure(isUuid(controller.id) && controller.id === args["controllerSupport"]?.localBuildId &&
    controller.hermesInput?.localBuildId === controller.id,
  "Local Windows controller handoffs do not retain their shared UUID identity");
  const hostInput = { workspace, windowsHostSdk: hostSdk, hermes: controller.hermesInput, tools },
    windowsLlvm = (dependencies.buildWindowsLlvm || buildLocalNativeWindowsLlvmSdk)({ ...hostInput }, { verifyScope, environment });
  assertWorkspaceResult(windowsLlvm, workspace, "Windows LLVM SDK");
  ensure(windowsLlvm.output === path.join(workspace, "windows-llvm-sdk", "output") &&
    windowsLlvm.descriptor === path.join(workspace, "windows-llvm-sdk", "descriptor.json"),
  "Local Windows LLVM builder returned another output or descriptor");

  const selectedTools = { verifyScope, resolveTools: () => tools },
    windowsDpcppSdk = await (dependencies.buildDpcppSdk || buildLocalNativeWindowsDpcppSdk)({
      workspace, tools, windowsHostSdk: hostSdk, windowsLlvm, controllerSupport: args["controllerSupport"] }, { ...selectedTools, environment });
  assertWorkspaceResult(windowsDpcppSdk, workspace, "Windows DPC++ SDK");
  ensure(windowsDpcppSdk.jobs === jobs &&
    windowsDpcppSdk.component?.root === localWindowsDpcppSdkPaths(workspace).component,
  "Local Windows DPC++ SDK result differs from this run's MOM_BUILD_JOBS or component path");
  const windowsHostComponent = await (dependencies.buildHostComponent || buildLocalNativeWindowsHostComponent)(
    hostInput, { ...selectedTools, environment });
  assertWorkspaceResult(windowsHostComponent, workspace, "Windows host component");
  const hipDriverLibrary = windowsHostComponent.component?.runtimeInputs?.["amdhip64"];
  ensure(windowsHostComponent.jobs === jobs && windowsHostComponent.componentRoot === path.join(workspace, "windows-host-component", "component") &&
    typeof hipDriverLibrary === "string" && /\.lib$/i.test(hipDriverLibrary),
  "Local Windows host component lacks this run's MOM_BUILD_JOBS producer result or AMDHIP driver import");

  const gpuInput = { workspace, windowsSdkRoot: hostSdk.root, windowsSdkPins: hostSdk.pins,
      windowsSourceSha256: windowsSources.receiptSha256, tools },
    gpuConfigs = (dependencies.composeGpuConfigs || composeLocalWindowsGpuConfigs)(gpuInput, selectedTools);
  ensure(record(gpuConfigs?.profiles) && isDeepStrictEqual(Object.keys(gpuConfigs.profiles), profiles) &&
    record(gpuConfigs.admitted) && gpuConfigs.admitted.workspace === workspace &&
    hasBuildScope(gpuConfigs, buildScopes.buildOnly),
  "Local Windows GPU profile composer returned an incomplete five-profile cohort");
  for (const profile of profiles) {
    const selected = gpuConfigs.profiles[profile];
    ensure(selected && record(selected) && Buffer.isBuffer(selected.configBytes) && selected.configBytes.length >= 1 && selected.configBytes.length <= 8 << 20 &&
      isSha256(selected.configSha256) && sha256Text(selected.configBytes) === selected.configSha256 &&
      selected.config?.profile === profile,
    "Local Windows GPU profile config is malformed: " + profile);
  }

  const stageParent = path.dirname(paths.root);
  if (fs.realpathSync(stageParent) !== stageParent) { throw new Error("Local Windows SDK stage parent is redirected"); }
  fs.mkdirSync(paths.root, { mode: 0o700 }); fs.mkdirSync(paths.gpuConfigs, { mode: 0o700 }); fs.mkdirSync(paths.gpuOutputs, { mode: 0o700 });
  const buildGpu = dependencies.buildGpu || gpuBuilder.buildNativeWindowsGpu, gpuReceipts = [];
  for (const profile of profiles) {
    const selected = gpuConfigs.profiles[profile], configFile = path.join(paths.gpuConfigs, profile + ".json"),
      output = path.join(paths.gpuOutputs, profile);
    if (!selected) { throw new Error("Local Windows GPU config disappeared: " + profile); }
    fs.writeFileSync(configFile, selected.configBytes, { flag: "wx", mode: 0o444 });
    if (fileHash(configFile) !== selected.configSha256) { throw new Error("Windows GPU config changed while staging: " + profile); }
    const produced = buildGpu(configFile, output, environment), receiptFile = path.join(output, "result.json");
    canonicalBuildFile(receiptFile, "Windows GPU producer receipt");
    const receipt = (dependencies.readJson || readBuildJson)(receiptFile);
    ensure(record(produced) && isDeepStrictEqual(produced, receipt) &&
      matchesGpuReceipt(produced, profile, configFile, selected.configSha256) &&
      fileHash(configFile) === selected.configSha256,
    "Original Windows GPU producer did not retain the selected config and receipt: " + profile);
    gpuReceipts.push(receiptFile);
  }

  const prepareAgain = prepareSources(workspace, { environment }), controllerAgain = admitController(args["controllerSupport"]),
    hostAgain = admitHostSdk(hostSdk.root, hostSdk.pins);
  ensure(isDeepStrictEqual(prepareAgain, windowsSources) && isDeepStrictEqual(controllerAgain, controller) &&
    hostAgain.root === hostSdk.root && isDeepStrictEqual(hostAgain.pins, hostSdk.pins),
  "Local Windows SDK source, controller handoff or host-SDK inputs changed during profile compilation");
  const admitted = gpuConfigs.admitted,
    hermesAot = (dependencies.readLinuxHermes || linuxHermesReader.nativeHermesInputs)(path.join(support.hermesSdk, "result.json")),
    application = applicationInputs(coreArchive, gpuReceipts, path.join(support.llvmSdk, "sdk/bin"), admitted.cudaRoot,
      admitted.hip.include, hipDriverLibrary, windowsDpcppSdk.component.root,
      windowsHostComponent.componentRoot, admitted.cudaImages.include),
    llvmDescriptor = (dependencies.readJson || readBuildJson)(windowsLlvm.descriptor),
    descriptor = (dependencies.composeDescriptor || applicationConfig.composeWindowsApplicationDescriptor)({
      ...controllerInputs(llvmDescriptor, controller, hermesAot, admitted.tools.toolRoot,
        (dependencies.systemImports || windowsController.windowsSystemImports)()), application }),
    reviewNotices = dependencies.reviewNotices || checkNativeNoticeReview,
    noticeReview = reviewNotices(), noticeFile = path.join(repo, "THIRD-PARTY-NOTICES.txt"),
    notices = { path: noticeFile, sha256: noticeReview.notice?.sha256 },
    validateNotice = dependencies.validateNotice || release.noticeInput;
  ensure(isSha256(notices.sha256 || ""), "Current distribution notices have no reviewed SHA-256");
  validateNotice(notices);
  const config = { ...descriptor, notices }, validateConfig = dependencies.validateConfig || windowsController.validateWindowsControllerConfig,
    validated = validateConfig(config), admitApplication = dependencies.admitApplication || windowsApplication.windowsApplicationInputs;
  if (!record(config.application)) { throw new Error("Composed Windows release config lacks its application descriptor"); }
  const applicationAdmission = admitApplication(config.application, repo);
  ensure(isDeepStrictEqual(validated, config) && applicationAdmission.core === coreArchive && Array.isArray(applicationAdmission.graphs) &&
    applicationAdmission.graphs.length === profiles.length,
  "Local Windows release config or full application reader rejected the composed graph");
  (dependencies.verifyApplicationFiles || windowsApplication.verifyWindowsApplicationFiles)(applicationAdmission.files);
  ensure(reviewNotices().notice?.sha256 === notices.sha256, "Reviewed distribution notices changed during Windows SDK preparation");
  validateNotice(notices);

  verifyBuildDirectoryEntries(paths.gpuConfigs, profiles.map(profile => profile + ".json"), "Local Windows GPU config stage");
  verifyBuildDirectoryEntries(paths.gpuOutputs, profiles, "Local Windows GPU output stage");
  const descriptorBytes = jsonBytes(config, "Windows SDK descriptor exceeds its bound");
  fs.writeFileSync(paths.configFile, descriptorBytes, { flag: "wx", mode: 0o444 });
  ensure(fs.readFileSync(paths.configFile).equals(descriptorBytes) &&
    fileHash(paths.configFile) === sha256Text(descriptorBytes),
  "Windows SDK descriptor changed while staging");
  const reread = (dependencies.readJson || readBuildJson)(paths.configFile);
  ensure(isDeepStrictEqual(reread, config) && isDeepStrictEqual(validateConfig(reread), config),
    "Staged Windows SDK descriptor differs from the validated release config");
  validateNotice(reread.notices);
  (dependencies.verifyApplicationFiles || windowsApplication.verifyWindowsApplicationFiles)(applicationAdmission.files);
  verifyBuildDirectoryEntries(paths.root, [ "gpu", "gpu-configs", "native-windows-sdk.json" ], "Local Windows SDK stage");
  return { workspace, root: paths.root, configFile: paths.configFile, tools, windowsHostSdk, windowsLlvm,
    windowsDpcppSdk, windowsHostComponent, gpuReceipts, applicationAdmission,
    jobs, ...buildScopes.compiled };
}

module.exports = {
  buildLocalNativeWindowsHostSdk, windowsHostSdkPins,
  localWindowsRoot, localWindowsStage, toolNames, hostInputs, matchesLinuxLlvm, localWindowsLlvmSdkPaths,
  localWindowsLlvmDescriptorTools, verifyLocalWindowsLlvmOutput, buildLocalNativeWindowsLlvmSdk,
  localWindowsGpuTools, admitLocalWindowsDpcppGpuInputs, admitLocalWindowsGpuInputs, composeLocalWindowsGpuConfigs,
  localWindowsDpcppSdkPaths, admitControllerSupport, buildLocalNativeWindowsDpcppSdk,
  localWindowsHostComponentPaths, buildLocalNativeWindowsHostComponent,
  localWindowsSdkStagePaths, buildLocalNativeWindowsSdk, profiles,
};
