"use strict";

// Native CI Windows host SDK sources, LLVM 21 descriptor, cross-built LLVM phases, and state transport.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const ciJob = require("./native-ci-job"), ciTar = ciJob,
  { appendWorkflowOutputs, ciBuildJobs, ciSuffix, runNode, runNodeProcessGroup, listState, packState,
    safeRelative, temp } = ciJob,
  { boundedStepMs, checkSpace, childEnvironment, inventory, pinInputs, privateWorkspace, sealArtifacts } = require("./ci/job"),
  { publishHashes, stageDescriptorInput, windowsGpuHostSdkPins, windowsHostSdkDeadlineBudget,
    windowsNativeLlvmCiDeadlineBudget, windowsNativeLlvmCiRunDeadlineBudget } = require("./native-ci-windows-controller");
const { buildScopes, hasBuildScope, isPlainFile, isPlainDirectory, existingEntry, checkBuild, checkFields,
  hasExactBuildFields, containsBuildPath, buildPathsOverlap, boundedInteger, boundedArray, copyVerifiedFile,
  ensureCanonicalDirectory, fileHash, handoffFile, hashesMatch, buildFileInputs, readBuildBytes, readBuildJsonSnapshot,
  sourceInputs, verifySourceInputs, verifyBuildDirectoryEntries, verifyWorkflowReportFiles, writeJsonExclusive,
  isRecord, isSha256, isUuid, hasControlChar, sha256Text } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { fetchScope, verifyWindowsHostSdkArchives, windowsHostSdkCatalog } = require("./fetch-native-sdk-sources"),
  { windowsHostSdkInputs, llvmDescriptorInput, windowsHostSdkPins, composeWindowsLlvmSdkDescriptor,
    composeLocalWindowsLlvmSdkDescriptor, validateWindowsLlvmLibraryPolicy, auditWindowsLlvmToolFile,
    mapWindowsLlvmSdkLibraries } = require("./native-windows-application"),
  { archiveName, archiveSha256, archiveName: llvmArchiveName, archiveSha256: llvmArchiveSha256 } =
    require("./native-llvm-sdk"),
  { windowsControllerHandoffInputs, windowsControllerReadJson, windowsControllerRegularFile } =
    require("./build-local-native-windows-support-command"),
  { linuxLlvmToolHandoffInputs } = require("./native-linux-llvm-tools"),
  windowsLlvm = () => require("./build-native-windows-llvm-sdk");
const repo = path.resolve(__dirname, "..");

/** Derive the same-run paths for host-SDK producers and admission checks.
 * @param {string} runnerTemp @param {string} suffix */
function windowsHostSdkPaths(runnerTemp, suffix) {
  const outputName = "native-windows-host-sdk-" + suffix, workName = "mom-" + outputName,
    workRoot = path.join(runnerTemp, workName), archiveName = "archives";
  return { workName, outputName, workRoot, archiveName, archiveRoot: path.join(workRoot, archiveName),
    sdkOutput: path.join(workRoot, outputName), metadataTar: path.join(runnerTemp, outputName + "-metadata.tar") };
}

/** @param {ReturnType<typeof windowsHostSdkPaths>} paths */
function windowsHostSdkDirectories(paths) {
  return { MOM_NATIVE_WINDOWS_HOST_SDK_WORK_ROOT: paths.workRoot, MOM_NATIVE_WINDOWS_HOST_SDK_ARCHIVE_DIR: paths.archiveRoot,
    MOM_NATIVE_WINDOWS_HOST_SDK_OUTPUT_DIR: paths.sdkOutput, MOM_NATIVE_WINDOWS_HOST_SDK_METADATA_TAR: paths.metadataTar };
}

/** @param {string} runnerTemp @param {string} suffix @param {number | string} deadline */
function windowsHostSdkEnvironment(runnerTemp, suffix, deadline) {
  return { MOM_NATIVE_WINDOWS_HOST_SDK_DEADLINE_EPOCH: String(deadline), ...windowsHostSdkDirectories(windowsHostSdkPaths(runnerTemp, suffix)) };
}

/** Same-run source/composition handoff for the selected Windows host-SDK roots. The vendor SDK
 * remains on this disposable runner; only receipts and path/hash metadata cross Actions.
 * @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @param {string} [architecture]
 * @returns {{suffix:string,runnerTemp:string,workRoot:string,workName:string,archiveRoot:string,archiveName:string,
 * sdkOutput:string,outputName:string,metadataTar:string,deadlineEpoch:string}} */
function windowsHostSdkStatePaths(environment = process.env, platform = process.platform, architecture = process.arch) {
  const runnerTemp = environment["RUNNER_TEMP"] || "";
  checkBuild(platform === "linux" && architecture === "x64" && path.isAbsolute(runnerTemp),
    "Windows host-SDK CI needs a Linux x64 runner and RUNNER_TEMP");
  const canonicalTemp = fs.realpathSync(runnerTemp);
  if (canonicalTemp !== path.resolve(runnerTemp) || !fs.lstatSync(canonicalTemp).isDirectory()) { throw new Error("Windows host-SDK RUNNER_TEMP is not canonical"); }
  const suffix = ciSuffix(environment), paths = windowsHostSdkPaths(canonicalTemp, suffix);
  checkFields(environment, { MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: ciBuildJobs(environment), ...windowsHostSdkDirectories(paths) },
    "Windows host-SDK CI paths, job envelope, or build-only mode differ from this run");
  return { suffix, runnerTemp: canonicalTemp, ...paths,
    deadlineEpoch: environment["MOM_NATIVE_WINDOWS_HOST_SDK_DEADLINE_EPOCH"] || "" };
}

/** Copy the two small immutable acquisition descriptors beside the composed receipt.
 * @param {ReturnType<typeof windowsHostSdkStatePaths>} state @param {string} fetchReceiptHash */
function retainWindowsHostSdkMetadata(state, fetchReceiptHash) {
  const receipt = path.join(state.archiveRoot, "fetch.json"), receiptStat = fs.lstatSync(receipt), lockSource = path.join(repo, "runtime/windows-host-sdk.json"),
    lockTarget = path.join(state.sdkOutput, "source-lock.json"), receiptTarget = path.join(state.sdkOutput, "source-fetch.json");
  if (!isPlainFile(receiptStat) || fileHash(receipt) !== fetchReceiptHash ||
      fs.existsSync(lockTarget) || fs.existsSync(receiptTarget)) { throw new Error("Windows host-SDK source receipts changed or collide"); }
  const copies = /** @type {Array<[string, string]>} */ ([[ receipt, receiptTarget ], [ lockSource, lockTarget ]]);
  for (const [ source, target ] of copies) {
    fs.copyFileSync(source, target, fs.constants.COPYFILE_EXCL); fs.chmodSync(target, 0o444);
    if (fileHash(target) !== fileHash(source)) { throw new Error("Windows host-SDK metadata copy changed bytes"); }
  }
  return { receiptTarget, lockTarget };
}

/** Fetch the 42 pinned vendor archives, compose the selected roots offline, and upload receipts only.
 * In a chain, return the validated evidence directly to the parent.
 * @param {NodeJS.ProcessEnv} [env] @param {boolean} [publish] */
function buildWindowsHostSdkSourcesCi(env = process.env, publish = true) {
  const state = windowsHostSdkStatePaths(env), environment = childEnvironment(env),
    lock = windowsHostSdkCatalog(), outputFile = env["GITHUB_OUTPUT"] || "", summary = env["GITHUB_STEP_SUMMARY"] || "";
  checkBuild(Object.keys(lock.packages).length + Object.keys(lock.cabinets).length === 42 && path.isAbsolute(outputFile) && path.isAbsolute(summary),
    "Windows host-SDK CI requires the fixed 42-archive cohort and workflow output files");
  for (const file of [ outputFile, summary ]) {
    const stat = fs.lstatSync(file); if (!isPlainFile(stat)) { throw new Error("Windows host-SDK workflow output is not regular"); }
  }
  checkBuild(![ state.workRoot, state.metadataTar ].some(existingEntry),
    "Windows host-SDK CI refuses an existing CI work-root output");
  const recipeLeaves = [ "scripts/native-ci-windows-llvm.js", "scripts/native-windows-application.js",
      "scripts/prepare-native-windows-sdk.js",
      "scripts/fetch-native-sdk-sources.js", "scripts/build-source-inputs.js", "runtime/windows-host-sdk.json" ],
    recipe = sourceInputs(repo, [], recipeLeaves);
  fs.mkdirSync(state.workRoot, { mode: 0o700 });
  const fetchBudget = windowsHostSdkDeadlineBudget(state.deadlineEpoch, "fetch");
  runNode("scripts/fetch-native-sdk-sources.js", [ "windows-host-sdk", state.archiveRoot, "--allow-network" ], environment, fetchBudget.timeoutMs);
  const fetched = verifyWindowsHostSdkArchives(state.archiveRoot), fetchReceiptPath = path.join(state.archiveRoot, "fetch.json"), fetchReceiptSha256 = fileHash(fetchReceiptPath);
  const mismatch = "Windows host-SDK acquisition receipt is not the exact build-only cohort";
  checkFields(fetched, fetchScope("windows-host"), mismatch);
  checkBuild(Object.keys(fetched.archives || {}).length === 42, mismatch);
  const composeBudget = windowsHostSdkDeadlineBudget(state.deadlineEpoch, "compose");
  const timeoutIdentity = runNodeProcessGroup("scripts/prepare-native-windows-sdk.js", [ state.archiveRoot, state.sdkOutput ], environment, composeBudget.timeoutMs);
  const { result, resultPath: resultFile, sdkPath: descriptorFile, overlayPath: overlayFile, filesPath: filesFile,
    manifest } = windowsHostSdkInputs(state.sdkOutput, windowsHostSdkPins(state.sdkOutput));
  if (result.fetchReceipt?.path !== fetchReceiptPath || result.fetchReceipt.sha256 !== fetchReceiptSha256 ||
      manifest.files.some((/** @type {{path:string}} */ row) => !safeRelative(row.path))) {
    throw new Error("Windows host-SDK composition receipt or descriptor fails the source-only contract");
  }
  verifyWindowsHostSdkArchives(state.archiveRoot);
  verifySourceInputs(recipe, sourceInputs(repo, [], recipeLeaves), "Windows host-SDK CI source/composition recipe");
  const retained = retainWindowsHostSdkMetadata(state, fetchReceiptSha256), metadataBudget = windowsHostSdkDeadlineBudget(state.deadlineEpoch, "package");
  const handoffFile = path.join(state.sdkOutput, "handoff.json"), handoff = { version: 1, format: "mom-windows-host-sdk-ci-metadata-v1",
    target: "windows-host", status: "PASS", sourceOnly: true, ...buildScopes.uncompiled,
    sourceCatalogPublisherAuthenticated: false, sourceCatalogBindingVerified: false,
    vendorPayloadIncluded: false, sourceLockSha256: fileHash(path.join(repo, "runtime/windows-host-sdk.json")),
    archiveCount: Object.keys(fetched.archives).length, packageCount: result.packageCount, cabinetCount: result.cabinetCount,
    selectedFileCount: result.selectedFileCount, selectedRoots: lock.roots,
    acquisition: { receipt: "source-fetch.json", sha256: fetchReceiptSha256 },
    composition: { receipt: "result.json", sha256: fileHash(resultFile), descriptor: "sdk.json", descriptorSha256: fileHash(descriptorFile),
      overlaySha256: fileHash(overlayFile), files: "files.json", filesSha256: fileHash(filesFile) },
    extractionTools: result.tools, timeoutTool: timeoutIdentity, note: "Only source-selection metadata and hashes are retained. Vendor archives and SDK payload files remain runner-local and are not uploaded." };
  writeJsonExclusive(handoffFile, handoff, 0o444);
  checkBuild(fileHash(retained.receiptTarget) === fetchReceiptSha256 && fileHash(retained.lockTarget) === handoff.sourceLockSha256,
    "Windows host-SDK retained source metadata changed");
  const members = windowsHostSdkPackageMembers(state),
    metadataHashes = buildFileInputs(members.map(member => path.join(state.workRoot, member))),
    packed = packState(state.metadataTar, state.workRoot, members, metadataBudget.timeoutMs),
    listed = listState(state.metadataTar, [ state.outputName ]);
  for (const member of listed) {
    const normalized = member.endsWith("/") ? member.slice(0, -1) : member;
    if (normalized === state.outputName) { continue; }
    const prefix = state.outputName + "/"; if (!normalized.startsWith(prefix)) { throw new Error("Windows host-SDK metadata tar has an unexpected root"); }
    checkBuild(members.includes(normalized) && !normalized.slice(prefix.length).includes("/"),
      "Windows host-SDK tar contains vendor payload or unexpected metadata");
  }
  if (packed.bytes > 64 * 1024 * 1024 || !hashesMatch(metadataHashes)) {
    throw new Error("Windows host-SDK metadata tar is excessive or its receipts changed while packing");
  }
  verifySourceInputs(recipe, sourceInputs(repo, [], recipeLeaves), "Windows host-SDK CI source/composition final verification");
  const bundleSha256 = fileHash(state.metadataTar), output = { metadata_bundle_sha256: bundleSha256,
    metadata_bundle_bytes: packed.bytes, sdk_receipt_sha256: fileHash(resultFile), descriptor_sha256: fileHash(descriptorFile),
    files_provenance_sha256: fileHash(filesFile), handoff_sha256: fileHash(handoffFile), selected_file_count: result.selectedFileCount };
  if (!publish) { return output; }
  publishHashes(env, output);
  fs.appendFileSync(summary, `### Windows host SDK source/composition (metadata only)\n- Acquired and composed ${result.selectedFileCount} selected files from the exact 42-archive lock; raw vendor archives and SDK payloads remained runner-local.\n- The retained artifact contains only receipts, descriptor/overlay, and per-file provenance; no compiler, application, runtime, publication, or publisher-authentication claim is made.\n`, "utf8");
  return output;
}

/** @param {Pick<ReturnType<typeof windowsHostSdkStatePaths>, "outputName">} state */
function windowsHostSdkPackageMembers(state) {
  return [ "sdk.json", "vfs-overlay.json", "files.json", "result.json", "source-fetch.json", "source-lock.json", "handoff.json" ]
    .map(name => state.outputName + "/" + name);
}

/** Fixed run-scoped outputs for composing the Windows LLVM descriptor before configure.
 * @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @param {string} [architecture] */
function windowsNativeLlvmDescriptorCiStatePaths(environment = process.env, platform = process.platform, architecture = process.arch) {
  const ci = windowsNativeLlvmCiStatePaths(environment, platform, architecture),
    root = path.join(ci.runnerTemp, "mom-native-windows-llvm21-descriptor-" + ci.suffix),
    windowsSdkRoot = windowsHostSdkPaths(ci.runnerTemp, ci.suffix).sdkOutput,
    hermesRoot = path.join(ci.runnerTemp, "native-windows-controller-hermes-" + ci.suffix);
  checkBuild(environment["MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR"] === root && path.dirname(root) === ci.runnerTemp &&
    !/[\r\n\0]/.test(ci.runnerTemp),
  "Windows LLVM descriptor output must match the exact same-run path");
  return { ...ci, configureRoot: ci.root, root, descriptorOutput: path.join(root, "descriptor.json"), provenanceOutput: path.join(root, "provenance.json"),
    windowsSdkRoot, hermesRoot };
}

/** Validate a pinned composer input without mutating its source or configure roots.
 * @param {string[]} args @param {NodeJS.ProcessEnv} environment @param {NodeJS.Platform} platform @param {string} architecture @param {number} nowMs */
function windowsNativeLlvmDescriptorCiPreflight(args, environment = process.env, platform = process.platform, architecture = process.arch, nowMs = Date.now()) {
  if (args.length !== 2) { throw new Error("Windows LLVM descriptor stage needs one input JSON and its SHA-256 pin"); }
  const state = windowsNativeLlvmDescriptorCiStatePaths(environment, platform, architecture),
    reports = windowsNativeLlvmCiReports(environment), budget = windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "configure", nowMs, state.runDeadlineEpoch),
    inputFile = args[0] || "", inputSha256 = args[1] || "";
  checkBuild(isSha256(inputSha256) && path.isAbsolute(inputFile) && !/[\r\n\0]/.test(inputFile) &&
    containsBuildPath(state.runnerTemp, inputFile) && path.resolve(fs.realpathSync(inputFile)) === path.resolve(inputFile),
  "Windows LLVM descriptor input must be a canonical pinned same-run JSON file");
  const inputStat = windowsControllerRegularFile(inputFile, "Windows LLVM descriptor composition input");
  checkBuild(inputStat.nlink === 1 && inputStat.size >= 1 && inputStat.size <= (8 << 20),
    "Windows LLVM descriptor composition input must be a bounded single-link file");
  const bytes = readBuildBytes(inputFile, 8 << 20, inputStat);
  // Parse the same bytes that passed the external pin.
  checkBuild(sha256Text(bytes) === inputSha256,
    "Windows LLVM descriptor composition input differs from its external SHA-256 pin");
  const input = JSON.parse(bytes.toString("utf8")),
    required = [ "windowsSdkRoot", "windowsSdkPins", "hermesRoot", "hermesExpectation", "tools" ];
  checkBuild(hasExactBuildFields(input, required) || hasExactBuildFields(input, [ ...required, "libraryPolicy" ]),
    "Windows LLVM descriptor input has an unexpected composer schema");
  checkBuild(input.windowsSdkRoot === state.windowsSdkRoot && input.hermesRoot === state.hermesRoot &&
    hasExactBuildFields(input.hermesExpectation, [ "kind", "handoffSha256" ]) && input.hermesExpectation.kind === "hermes" &&
    hasExactBuildFields(input.tools, [ "clangCl", "lldLink", "llvmNm", "clangResourceInclude" ]),
  "Windows LLVM descriptor SDK/Hermes inputs must be the exact same-run roots and handoff");
  const toolPins = [[ "clangCl", input.tools.clangCl, [ "path", "sha256" ]],
    [ "lldLink", input.tools.lldLink, Object.hasOwn(input.tools.lldLink || {}, "linkTarget") ? [ "path", "sha256", "linkTarget" ] : [ "path", "sha256" ] ],
    [ "llvmNm", input.tools.llvmNm, [ "path", "sha256" ]]];
  for (const [ label, pin, pinKeys ] of toolPins) {
    if (!hasExactBuildFields(pin, pinKeys)) { throw new Error("Windows LLVM descriptor tool pin is malformed: " + label); }
  }
  if (typeof input.tools.clangResourceInclude !== "string" || !path.isAbsolute(input.tools.clangResourceInclude) ||
      /[\r\n\0]/.test(input.tools.clangResourceInclude)) { throw new Error("Windows LLVM Clang resource include path is malformed"); }
  const toolIdentities = toolPins.map(([ label, pin ]) => auditWindowsLlvmToolFile(pin, label)),
    resourceStat = fs.lstatSync(input.tools.clangResourceInclude);
  checkBuild(isPlainDirectory(resourceStat) && fs.realpathSync(input.tools.clangResourceInclude) === path.resolve(input.tools.clangResourceInclude),
    "Windows LLVM Clang resource include directory is not canonical");
  const inputRoots = [ repo, inputFile, state.windowsSdkRoot, state.hermesRoot, ...toolIdentities.map(row => path.dirname(row.resolvedPath)),
    input.tools.clangResourceInclude ];
  windowsNativeLlvmCiRejectReportInputOverlap(reports, [ ...inputRoots, state.root, state.configureRoot, state.output, state.descriptor ]);
  const overlapsOutput = [ ...inputRoots, state.configureRoot ].some(root => buildPathsOverlap(root, state.root)),
    outputStat = existingEntry(state.root);
  checkBuild(!overlapsOutput && !outputStat && ![ state.configureRoot, state.output, state.descriptor ].some(file => fs.existsSync(file)),
    "Windows LLVM descriptor output must be fresh and separate from its inputs and configure state");
  return { state, reports, budget, inputFile, inputSha256, inputStat, input, toolPins, toolIdentities };
}

/** Compose and retain the build-only descriptor through the existing full SDK/handoff admission.
 * The composer callback is an internal test seam; the CLI always supplies the maintained composer.
 * @param {string[]} args @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform]
 * @param {string} [architecture] @param {number} [nowMs]
 * @param {(input:any)=>{descriptor:Record<string,unknown>,provenance:Record<string,unknown>}} [composer] @param {boolean} [publish] */
function buildWindowsNativeLlvmDescriptorCi(args, environment = process.env, platform = process.platform, architecture = process.arch,
  nowMs = Date.now(), composer = composeWindowsLlvmSdkDescriptor, publish = true) {
  const preflight = windowsNativeLlvmDescriptorCiPreflight(args, environment, platform, architecture, nowMs),
    { state, reports, inputFile, inputSha256, input, toolPins, toolIdentities } = preflight, composed = composer(input);
  checkBuild(isRecord(composed?.descriptor) && isRecord(composed.provenance),
    "Windows LLVM composer returned an invalid descriptor/provenance pair");
  const verifyInputs = () => {
    const currentInput = windowsControllerRegularFile(inputFile, "Windows LLVM descriptor composition input");
    checkBuild(currentInput.nlink === 1 && currentInput.dev === preflight.inputStat.dev && currentInput.ino === preflight.inputStat.ino &&
      currentInput.size === preflight.inputStat.size && fileHash(inputFile) === inputSha256,
    "Windows LLVM descriptor composition input changed during production");
    const currentTools = toolPins.map(([ label, pin ]) => auditWindowsLlvmToolFile(pin, label));
    if (!isDeepStrictEqual(currentTools, toolIdentities)) { throw new Error("Windows LLVM descriptor tool identity changed during production"); }
    windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "configure", Date.now(), state.runDeadlineEpoch);
  };
  verifyInputs();
  const descriptorBytes = Buffer.from(JSON.stringify(composed.descriptor, null, 2) + "\n"), descriptorSha256 = sha256Text(descriptorBytes),
    provenance = { version: 1, format: "mom-windows-llvm21-descriptor-ci-v1", status: "PASS",
      deadlineEpoch: state.deadlineEpoch, ...buildScopes.uncompiled,
      input: { path: inputFile, sha256: inputSha256 }, descriptor: { path: state.descriptorOutput, sha256: descriptorSha256 }, composition: composed.provenance },
    provenanceBytes = Buffer.from(JSON.stringify(provenance, null, 2) + "\n");
  checkBuild(descriptorBytes.length <= (4 << 20) && provenanceBytes.length <= (8 << 20),
    "Windows LLVM descriptor provenance exceeds its handoff size bound");
  fs.mkdirSync(state.root, { mode: 0o700 });
  fs.writeFileSync(state.descriptorOutput, descriptorBytes, { flag: "wx", mode: 0o444 });
  fs.writeFileSync(state.provenanceOutput, provenanceBytes, { flag: "wx", mode: 0o444 });
  const verified = composer(input);
  verifyInputs();
  checkBuild(isDeepStrictEqual(verified, composed) && fileHash(state.descriptorOutput) === descriptorSha256 &&
    fileHash(state.provenanceOutput) === sha256Text(provenanceBytes),
  "Windows LLVM descriptor source, tool or retained output changed during production");
  const values = { windows_llvm_descriptor_path: state.descriptorOutput, windows_llvm_descriptor_sha256: descriptorSha256,
    windows_llvm_descriptor_provenance_path: state.provenanceOutput, windows_llvm_descriptor_provenance_sha256: fileHash(state.provenanceOutput) };
  verifyLlvmReports(state, reports);
  if (!publish) { return values; }
  appendWorkflowOutputs(environment, values);
  fs.appendFileSync(environment["GITHUB_STEP_SUMMARY"] || "", `### Windows LLVM 21 descriptor inputs\n- Same-run descriptor: ${state.descriptorOutput} (SHA-256 ${descriptorSha256}).\n` +
    `- Provenance: ${state.provenanceOutput} (SHA-256 ${values.windows_llvm_descriptor_provenance_sha256}).\n` +
    "- Build-only: true; compiled: false; executed: false; publication-qualified: false.\n", "utf8");
  return values;
}

/** @typedef {{suffix:string, runnerTemp:string, root:string, output:string, descriptor:string, deadlineRecord:string, result:string,
 * deadlineEpoch:string, jobId:string, runDeadlineEpoch:string, runDeadlineRecord:string}} WindowsNativeLlvmCiState */

/** Fixed same-run paths keep the builder's absolute receipts valid for each in-job phase call.
 * @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @param {string} [architecture]
 * @returns {WindowsNativeLlvmCiState} */
function windowsNativeLlvmCiStatePaths(environment = process.env, platform = process.platform, architecture = process.arch) {
  const runnerTemp = environment["RUNNER_TEMP"] || "";
  const runDeadlineEpoch = environment["MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH"] || "", jobId = environment["GITHUB_JOB"] || "";
  checkBuild(platform === "linux" && architecture === "x64" && path.isAbsolute(runnerTemp) &&
    environment["MOM_AOT_BUILD_ONLY"] === "1" && environment["MOM_BUILD_JOBS"] === ciBuildJobs(environment),
  "Windows LLVM CI needs a Linux x64 runner, build-only mode and a valid job count");
  checkBuild(runDeadlineEpoch && /^[A-Za-z0-9_-]{1,64}$/.test(jobId),
    "Windows LLVM CI needs its original run deadline and a safe bounded GITHUB_JOB identity");
  const canonicalTemp = fs.realpathSync(runnerTemp), suffix = ciSuffix(environment),
    root = path.join(temp, "mom-native-windows-llvm21-" + suffix), output = path.join(root, "output"),
    descriptor = path.join(root, "descriptor.json");
  checkBuild(canonicalTemp === path.resolve(runnerTemp) && fs.lstatSync(canonicalTemp).isDirectory() &&
    fs.realpathSync(temp) === temp && environment["MOM_NATIVE_WINDOWS_LLVM_DIR"] === root &&
    path.dirname(root) === temp && path.resolve(root) === root,
  "Windows LLVM CI paths must match the CI work-root plan");
  return { suffix, runnerTemp: canonicalTemp, root, output, descriptor, result: path.join(output, "result.json"),
    deadlineEpoch: environment["MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH"] || "", jobId, runDeadlineEpoch,
    deadlineRecord: path.join(root, "ci-job-deadline-" + jobId + ".json"), runDeadlineRecord: path.join(root, "ci-run-deadline.json") };
}

/** Bind each phase call to the run deadline recorded at configure and to its job's first deadline,
 * without changing public builder receipts. Returns null when the job record is absent and not created.
 * @param {ReturnType<typeof windowsNativeLlvmCiStatePaths>} state @param {boolean} [create] */
function windowsNativeLlvmCiDeadlineRecord(state, create = false) {
  /** Both records use their original compact JSON encoding. Only configure may seed the run.
   * @param {"run"|"job"} kind @param {string} file @param {Record<string,unknown>} expected */
  function bind(kind, file, expected) {
    const run = kind === "run", exists = run ? fs.existsSync(file) : existingEntry(file);
    if (!exists) {
      checkBuild(!run || (create && !fs.existsSync(state.output)),
        "Windows LLVM cross-job state is missing its original run deadline record");
      if (!create) { return null; }
      fs.writeFileSync(file, JSON.stringify(expected) + "\n", { flag: "wx", mode: 0o444 });
      return expected;
    }
    const label = "Windows LLVM " + kind + " deadline record", stat = windowsControllerRegularFile(file, label);
    if (stat.nlink !== 1 || stat.size > 1024) { throw new Error(label + " is aliased or invalid"); }
    const record = windowsControllerReadJson(file, 1024, label);
    if (Object.entries(expected).some(([ key, value ]) => record[key] !== value)) {
      throw new Error("Windows LLVM " + (run ? "cross-job " : "") +
        "phase attempted to replace or reset its original " + kind + " deadline");
    }
    return record;
  }
  const { jobId, deadlineEpoch, runDeadlineEpoch } = state;
  bind("run", state.runDeadlineRecord, { version: 1, runDeadlineEpoch });
  return bind("job", state.deadlineRecord, { version: 1, job: jobId, deadlineEpoch, runDeadlineEpoch });
}

/** Ensure workflow report files cannot redirect phase output or alias each other. @param {NodeJS.ProcessEnv} environment */
function windowsNativeLlvmCiReports(environment) {
  const files = [ environment["GITHUB_OUTPUT"] || "", environment["GITHUB_STEP_SUMMARY"] || "" ];
  if (files.some(file => !path.isAbsolute(file))) { throw new Error("Windows LLVM CI requires absolute workflow output files"); }
  const stats = files.map((file, index) => {
    const stat = windowsControllerRegularFile(file, index === 0 ? "Windows LLVM GitHub output" : "Windows LLVM GitHub summary");
    if (stat.nlink !== 1) { throw new Error("Windows LLVM workflow output must be an unaliased regular file"); }
    return { file, dev: stat.dev, ino: stat.ino };
  });
  if (path.resolve(files[0] || "") === path.resolve(files[1] || "")) { throw new Error("Windows LLVM workflow reports must be distinct files"); }
  return /** @type {[{file:string,dev:number,ino:number},{file:string,dev:number,ino:number}]} */ (stats);
}

/** Reject a changed workflow file before writing outputs after a long build.
 * @param {Pick<WindowsNativeLlvmCiState,"deadlineEpoch"|"runDeadlineEpoch">} state
 * @param {ReturnType<typeof windowsNativeLlvmCiReports>} reports */
function verifyLlvmReports(state, reports) {
  windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "outputs", Date.now(), state.runDeadlineEpoch);
  for (const saved of reports) {
    const stat = windowsControllerRegularFile(saved.file, "Windows LLVM workflow report");
    checkBuild(stat.nlink === 1 && stat.dev === saved.dev && stat.ino === saved.ino,
      "Windows LLVM workflow report changed during its phase");
  }
}

/** Keep workflow report files outside the native inputs, including directory roots. @param {ReturnType<typeof windowsNativeLlvmCiReports>} reports @param {string[]} inputs */
function windowsNativeLlvmCiRejectReportInputOverlap(reports, inputs) {
  for (const report of reports) {
    for (const input of inputs) {
      if (typeof input !== "string" || !path.isAbsolute(input) || /[\r\n\0]/.test(input)) { continue; }
      const resolved = path.resolve(input);
      checkBuild(!buildPathsOverlap(resolved, report.file),
        "Windows LLVM workflow reports must not overlap pinned inputs");
      const stat = existingEntry(resolved);
      checkBuild(!stat || stat.dev !== report.dev || stat.ino !== report.ino,
        "Windows LLVM workflow reports must not alias pinned inputs");
    }
  }
}

/** @param {ReturnType<typeof import("./build-native-windows-controller").validateWindowsLlvmSdkConfig>} descriptor */
function windowsNativeLlvmCiDescriptorRoots(descriptor) {
  return [ repo, descriptor.windowsSdk.sourceRoot, descriptor.windowsSdk.overlay, ...descriptor.windowsSdk.includeRoots,
    ...descriptor.windowsSdk.libraryRoots, path.dirname(descriptor.tools.clangCl), path.dirname(descriptor.tools.lldLink),
    path.dirname(descriptor.tools.llvmNm), descriptor.tools.clangResourceInclude ];
}

/** @param {any} receipt @param {ReturnType<typeof windowsNativeLlvmCiStatePaths>} state @param {string} jobs */
function configured(receipt, state, jobs) {
  return receipt.role === "windows-llvm21-host-sdk" && receipt.stage === "configured" &&
    receipt.plan?.output === state.output && receipt.plan.descriptorFile === state.descriptor &&
    receipt.plan.jobs === Number(jobs) && hasBuildScope(receipt, buildScopes.uncompiled);
}

/** Validate one explicit phase, shared deadline and its immutable same-run state before mutation.
 * Configure args are descriptor/path-SHA, source-archive/path-SHA, CMake/path-SHA, Ninja/path-SHA.
 * @param {string[]} args @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform]
 * @param {string} [architecture] @param {number} [nowMs] */
function windowsNativeLlvmCiPreflight(args, environment = process.env, platform = process.platform, architecture = process.arch, nowMs = Date.now()) {
  const phaseValue = args[0] || "", arity = { configure: 9, build: 2, audit: 1 };
  if (!Object.hasOwn(arity, phaseValue) || args.length !== arity[/** @type {keyof typeof arity} */ (phaseValue)]) {
    throw new Error("Windows LLVM CI needs configure plus eight pinned inputs, build plus one phase, or audit only");
  }
  const phase = /** @type {"configure" | "build" | "audit"} */ (phaseValue),
    { validateWindowsLlvmSdkConfig } = require("./build-native-windows-controller"),
    { windowsLlvmSdkPlan, buildPhases } = require("./build-native-windows-llvm-sdk");
  const state = windowsNativeLlvmCiStatePaths(environment, platform, architecture), reports = windowsNativeLlvmCiReports(environment),
    budget = windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, phase, nowMs, state.runDeadlineEpoch);
  checkBuild(!reports.some(report => containsBuildPath(state.root, report.file)),
    "Windows LLVM CI state and workflow reports must not overlap");
  if (phase !== "configure") { windowsNativeLlvmCiDeadlineRecord(state); }
  /** @param {string} file @param {string} label @param {number} maxBytes */
  const pathStat = (file, label, maxBytes) => {
    const stat = windowsControllerRegularFile(file, label);
    if (stat.nlink !== 1 || stat.size < 1 || stat.size > maxBytes) { throw new Error(label + " is aliased, empty or exceeds its size bound"); }
    return stat;
  };
  if (phase === "configure") {
    checkBuild(![ state.root, state.output, state.descriptor ].some(file => fs.existsSync(file)),
      "Windows LLVM configure needs eight pinned inputs and fresh same-run output paths");
    const [ , descriptorSource = "", descriptorSha256 = "", archive = "", archiveSha256 = "",
      cmake = "", cmakeSha256 = "", ninja = "", ninjaSha256 = "" ] = args;
    const pinnedSha = (/** @type {string} */ value, /** @type {string} */ label) => {
      checkBuild(isSha256(value || ""), "Windows LLVM " + label + " needs a lowercase SHA-256 pin");
    };
    const regularInput = (/** @type {string} */ file, /** @type {string} */ label, /** @type {number} */ maximum,
      /** @type {boolean} */ underRunnerTemp = false) => {
      checkBuild(path.isAbsolute(file) && !/[\r\n\0]/.test(file) &&
        path.resolve(fs.realpathSync(file)).toLowerCase() === path.resolve(file).toLowerCase() &&
        (!underRunnerTemp || containsBuildPath(state.runnerTemp, file)), label + " must be a canonical same-run input");
      return pathStat(file, label, maximum);
    };
    pinnedSha(descriptorSha256, "descriptor"); pinnedSha(archiveSha256, "source archive");
    pinnedSha(cmakeSha256, "CMake"); pinnedSha(ninjaSha256, "Ninja");
    checkBuild(archiveSha256 === llvmArchiveSha256 && path.basename(archive) === llvmArchiveName,
      "Windows LLVM configure requires the exact locked LLVM 21 source archive");
    const descriptorStat = regularInput(descriptorSource, "Windows LLVM descriptor", 4 << 20, true),
      archiveStat = regularInput(archive, "Pinned LLVM 21 source archive", 2 * 1024 * 1024 * 1024, true),
      cmakeStat = regularInput(cmake, "Pinned CMake", 128 << 20),
      ninjaStat = regularInput(ninja, "Pinned Ninja", 128 << 20),
      descriptorBytes = readBuildBytes(descriptorSource, 4 << 20, descriptorStat);
    checkBuild(descriptorBytes.length === descriptorStat.size && sha256Text(descriptorBytes) === descriptorSha256,
      "Windows LLVM descriptor differs from its external SHA-256 pin");
    const inputs = [ descriptorSource, archive, cmake, ninja ];
    windowsNativeLlvmCiRejectReportInputOverlap(reports, [ repo, ...inputs ]);
    let descriptorValue;
    try { descriptorValue = JSON.parse(descriptorBytes.toString("utf8")); } catch (error) {
      throw new Error("Pinned Windows LLVM descriptor is invalid JSON", { cause: error });
    }
    const descriptor = validateWindowsLlvmSdkConfig(descriptorValue), tools = { cmake, ninja },
      plan = windowsLlvmSdkPlan(descriptor, archive, state.output, tools, 2),
      roots = windowsNativeLlvmCiDescriptorRoots(descriptor);
    windowsNativeLlvmCiRejectReportInputOverlap(reports, roots);
    checkBuild(![ ...roots, path.dirname(archive) ].some(root => buildPathsOverlap(root, state.root)) &&
      new Set(inputs).size === inputs.length &&
      fileHash(archive) === archiveSha256 && fileHash(cmake) === cmakeSha256 && fileHash(ninja) === ninjaSha256 &&
      fileHash(descriptorSource) === descriptorSha256,
    "Windows LLVM configure input identity, pin or output isolation changed during preflight");
    const afterBudget = windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "configure", Date.now(), state.runDeadlineEpoch);
    return { phase, state, reports, descriptorSource, descriptorSha256, descriptorBytes, archive, archiveSha256,
      tools, toolHashes: { cmake: cmakeSha256, ninja: ninjaSha256 }, plan,
      timeoutMs: Math.min(budget.timeoutMs, afterBudget.timeoutMs),
      sourceStats: { descriptor: descriptorStat, archive: archiveStat, cmake: cmakeStat, ninja: ninjaStat }};
  }

  const rootStat = existingEntry(state.root), outputStat = existingEntry(state.output);
  checkBuild(rootStat && isPlainDirectory(rootStat) && fs.realpathSync(state.root) === state.root &&
    outputStat && isPlainDirectory(outputStat) && fs.realpathSync(state.output) === state.output,
  "Windows LLVM phase requires its canonical configured same-run output");
  const receiptStat = pathStat(state.result, "Windows LLVM configure receipt", 64 << 20),
    receipt = windowsControllerReadJson(state.result, 64 << 20, "Windows LLVM configure receipt"), descriptorStat = pathStat(state.descriptor, "Windows LLVM descriptor", 4 << 20),
    descriptorHash = fileHash(state.descriptor), plan = receipt.plan;
  windowsNativeLlvmCiRejectReportInputOverlap(reports, [ repo, state.descriptor, plan?.archive || "",
    plan?.tools?.cmake || "", plan?.tools?.ninja || "" ]);
  checkBuild(configured(receipt, state, ciBuildJobs(environment)) &&
    receipt.fingerprints?.[state.descriptor] === descriptorHash &&
    descriptorStat.nlink === 1 && receiptStat.nlink === 1,
  "Windows LLVM phase receipt does not match the fixed same-run configure plan");
  const descriptor = validateWindowsLlvmSdkConfig(windowsControllerReadJson(state.descriptor, 4 << 20, "Windows LLVM descriptor"));
  windowsNativeLlvmCiRejectReportInputOverlap(reports, windowsNativeLlvmCiDescriptorRoots(descriptor));
  windowsLlvmSdkPlan(descriptor, plan.archive, state.output, plan.tools, 2);
  if (phase === "build") {
    const selected = args[1] || "";
    if (!buildPhases.some(row => row.name === selected)) { throw new Error("Windows LLVM build phase must be one maintained aggregate"); }
  } else if ([ path.join(state.output, "admitted.json"), path.join(state.output, "admitted-objects.json") ].some(file => fs.existsSync(file))) {
    throw new Error("Windows LLVM audit refuses to restamp existing admission receipts");
  }
  const beforeReceiptSha256 = fileHash(state.result), budgetAfter = windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, phase, Date.now(), state.runDeadlineEpoch);
  return { phase, state, reports, receipt, descriptorHash, beforeReceiptSha256, timeoutMs: Math.min(budget.timeoutMs, budgetAfter.timeoutMs) };
}

/** Invoke one original public Windows LLVM builder phase; never restamp its receipts or ship the CMake tree.
 * @param {string[]} args @param {NodeJS.ProcessEnv} [environment] @param {boolean} [publish] */
function buildWindowsNativeLlvmCi(args, environment = process.env, publish = true) {
  const input = windowsNativeLlvmCiPreflight(args, environment), { phase, state } = input,
    builder = "scripts/build-native-windows-llvm-sdk.js", buildEnvironment = childEnvironment(environment);
  if (phase === "configure") {
    const descriptorBytes = input.descriptorBytes;
    if (!descriptorBytes) { throw new Error("Windows LLVM configure lost its prevalidated descriptor bytes"); }
    fs.mkdirSync(state.root, { mode: 0o700 });
    const verifyRoot = privateWorkspace(state.root);
    windowsNativeLlvmCiDeadlineRecord(input.state, true);
    fs.writeFileSync(state.descriptor, descriptorBytes, { flag: "wx", mode: 0o444 });
    const stat = windowsControllerRegularFile(state.descriptor, "Staged Windows LLVM descriptor");
    const pinned = () => fileHash(state.descriptor) === input.descriptorSha256 &&
      fileHash(input.descriptorSource) === input.descriptorSha256 && fileHash(input.archive) === input.archiveSha256 &&
      fileHash(input.tools.cmake) === input.toolHashes.cmake && fileHash(input.tools.ninja) === input.toolHashes.ninja;
    checkBuild(stat.nlink === 1 && pinned(), "Windows LLVM configure inputs changed before the public builder started");
    const childTimeoutMs = Math.min(input.timeoutMs,
      windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, phase, Date.now(), state.runDeadlineEpoch).timeoutMs);
    runNodeProcessGroup(builder, [ "configure", state.descriptor, input.archive, state.output,
      input.tools.cmake, input.tools.ninja, ciBuildJobs(buildEnvironment) ], buildEnvironment, childTimeoutMs);
    verifyRoot();
    const receipt = windowsControllerReadJson(state.result, 64 << 20, "Windows LLVM configure receipt");
    windowsNativeLlvmCiDeadlineRecord(state);
    checkBuild(configured(receipt, state, ciBuildJobs(buildEnvironment)) && pinned(),
      "Windows LLVM configure result lost its externally pinned inputs or build-only status");
  } else {
    const childTimeoutMs = Math.min(input.timeoutMs,
      windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, phase, Date.now(), state.runDeadlineEpoch).timeoutMs);
    windowsNativeLlvmCiDeadlineRecord(state, true);
    runNodeProcessGroup(builder,
      phase === "build" ? [ "build", state.output, args[1] || "" ] : [ "audit", state.output ],
      buildEnvironment, childTimeoutMs);
    windowsNativeLlvmCiDeadlineRecord(state);
    checkBuild(fileHash(state.result) === input.beforeReceiptSha256 && fileHash(state.descriptor) === input.descriptorHash,
      "Windows LLVM builder changed the original configure receipt or descriptor");
  }
  const values = /** @type {Record<string,string>} */ ({ windows_llvm_phase: phase === "build" ? "build-" + (args[1] || "") : phase,
    windows_llvm_state_dir: state.output, windows_llvm_result_sha256: fileHash(state.result),
    windows_llvm_build_only: "true", windows_llvm_executed: "false", windows_llvm_publication_qualified: "false" });
  if (phase === "build") {
    const checkpoint = windowsControllerReadJson(path.join(state.output, "build-state.json"), 64 << 20, "Windows LLVM build checkpoint"),
      proof = checkpoint.phaseProofs?.at(-1), proofPath = proof?.path;
    checkBuild(proof?.name === args[1] && typeof proofPath === "string" && path.isAbsolute(proofPath) &&
      windowsControllerReadJson(proofPath, 16 << 20, "Windows LLVM phase proof").pass === true,
    "Windows LLVM producer did not retain the selected successful phase proof");
    values["windows_llvm_phase_proof_sha256"] = fileHash(proofPath);
    values["windows_llvm_checkpoint_sha256"] = fileHash(path.join(state.output, "build-state.json"));
  } else if (phase === "audit") {
    const admission = windowsControllerReadJson(path.join(state.output, "admitted.json"), 64 << 20, "Windows LLVM admission receipt");
    checkBuild(admission.role === "windows-llvm21-static-host-admission" && hasBuildScope(admission, buildScopes.compiled),
      "Windows LLVM audit output is not a build-only admission receipt");
    values["windows_llvm_admission_sha256"] = fileHash(path.join(state.output, "admitted.json"));
    values["windows_llvm_objects_sha256"] = fileHash(path.join(state.output, "admitted-objects.json"));
  }
  verifyLlvmReports(state, input.reports);
  if (!publish) { return values; }
  appendWorkflowOutputs(environment, values);
  const summary = environment["GITHUB_STEP_SUMMARY"] || "";
  fs.appendFileSync(summary, `### Windows LLVM 21 ${values["windows_llvm_phase"]}\n` +
    `- Same-run output: ${state.output}; original configure receipt SHA-256: ${values["windows_llvm_result_sha256"]}.\n` +
    "- Build-only: true; executed: false; publication-qualified: false. No SDK build-tree artifact was exported.\n", "utf8");
  console.log(`[native-ci] Completed the public Windows LLVM 21 ${values["windows_llvm_phase"]} phase; no SDK artifact was exported.`);
  return values;
}


const maxArchiveBytes = 16 * 1024 ** 3, maxExpandedBytes = 64 * 1024 ** 3,
  maxDeadlineRecords = 256, receiptLimit = 64 << 20, deadlineLimit = 1024;

/** @typedef {{version:1,producerJob:string,producerDeadlineEpoch:string,runDeadlineEpoch:string,
 * archive:{sha256:string,bytes:number,members:number,expandedBytes:number},bindings:{descriptorSha256:string,
 * configureReceiptSha256:string,checkpointSha256:string|null,runDeadlineSha256:string,jobDeadlines:Array<{job:string,sha256:string}>}}} WindowsLlvmStateManifest */

/** @param {string} file @param {string} label @param {number} maximum */
function pinnedFile(file, label, maximum) {
  return handoffFile(file, maximum, label, { resolve: true, checkMode: false });
}

/** @param {ReturnType<typeof api.windowsNativeLlvmCiStatePaths>} state */
function stateBindings(state) {
  const descriptor = pinnedFile(state.descriptor, "Windows LLVM descriptor", 4 << 20),
    configure = pinnedFile(state.result, "Windows LLVM configure receipt", receiptLimit),
    checkpointFile = path.join(state.output, "build-state.json"), checkpointStat = existingEntry(checkpointFile),
    checkpoint = checkpointStat ? pinnedFile(checkpointFile, "Windows LLVM checkpoint", receiptLimit) : null,
    runDeadline = pinnedFile(state.runDeadlineRecord || "", "Windows LLVM run deadline", deadlineLimit);
  const entries = fs.readdirSync(state.root).filter(name => /^ci-job-deadline-[A-Za-z0-9_-]{1,64}\.json$/.test(name)).sort();
  ensure(entries.length && entries.length <= maxDeadlineRecords && entries.includes("ci-job-deadline-" + state.jobId + ".json"),
    "Windows LLVM state must retain a bounded set of same-run job deadline records");
  const jobDeadlines = entries.map(name => ({ job: name.slice("ci-job-deadline-".length, -".json".length),
    sha256: pinnedFile(path.join(state.root, name), "Windows LLVM job deadline", deadlineLimit).sha256 }));
  return { descriptorSha256: descriptor.sha256, configureReceiptSha256: configure.sha256,
    checkpointSha256: checkpoint?.sha256 || null, runDeadlineSha256: runDeadline.sha256, jobDeadlines };
}

/** @param {unknown} value */
function manifestDigest(value) { return sha256Text(JSON.stringify(value) + "\n"); }

/** @param {ReturnType<typeof api.windowsNativeLlvmCiStatePaths>} state @param {number} capMs */
function operationTimeout(state, capMs) {
  return Math.min(capMs, api.windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "build", Date.now(), state.runDeadlineEpoch).timeoutMs);
}

/** @param {unknown} value @param {string} expectedSha256 @returns {WindowsLlvmStateManifest} */
function validateManifest(value, expectedSha256) {
  const row = /** @type {WindowsLlvmStateManifest} */ (value);
  ensure(hasExactBuildFields(row, [ "archive", "bindings", "producerDeadlineEpoch", "producerJob", "runDeadlineEpoch", "version" ]) &&
    row.version === 1 &&
    /^[A-Za-z0-9_-]{1,64}$/.test(row.producerJob || "") &&
    /^\d{10}$/.test(row.producerDeadlineEpoch || "") && /^\d{10}$/.test(row.runDeadlineEpoch || "") &&
    hasExactBuildFields(row.archive, [ "bytes", "expandedBytes", "members", "sha256" ]) && isSha256(row.archive.sha256) &&
    boundedInteger(row.archive.bytes, 1, maxArchiveBytes) && boundedInteger(row.archive.expandedBytes, 1, maxExpandedBytes) &&
    boundedInteger(row.archive.members, 1, 500000) &&
    hasExactBuildFields(row.bindings, [ "checkpointSha256", "configureReceiptSha256", "descriptorSha256", "jobDeadlines", "runDeadlineSha256" ]) &&
    (row.bindings.checkpointSha256 === null || isSha256(row.bindings.checkpointSha256)) &&
    [ row.bindings.configureReceiptSha256, row.bindings.descriptorSha256, row.bindings.runDeadlineSha256 ].every(isSha256) &&
    boundedArray(row.bindings.jobDeadlines, 1, maxDeadlineRecords) && manifestDigest(row) === expectedSha256,
  "Windows LLVM state manifest is invalid or differs from its external SHA-256 pin");
  let prior = "";
  for (const job of row.bindings.jobDeadlines) {
    ensure(job && hasExactBuildFields(job, [ "job", "sha256" ]) && /^[A-Za-z0-9_-]{1,64}$/.test(job.job || "") &&
      isSha256(job.sha256) && !(job.job <= prior),
    "Windows LLVM state manifest has invalid job deadline bindings");
    prior = job.job;
  }
  ensure(row.bindings.jobDeadlines.some(job => job.job === row.producerJob), "Windows LLVM state manifest omitted its producer job deadline");
  return row;
}

/** @param {NodeJS.ProcessEnv} environment @param {number} nowMs */
function currentState(environment, nowMs) {
  const state = api.windowsNativeLlvmCiStatePaths(environment);
  ensure(state.runDeadlineEpoch && state.jobId && state.runDeadlineRecord,
    "Windows LLVM state transport requires the immutable cross-job run and job contract");
  api.windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "build", nowMs, state.runDeadlineEpoch);
  return state;
}

/**
 * Pack the complete canonical run/attempt root. The returned manifest is small workflow metadata;
 * consumers must pass its separate output SHA and the archive's separate output SHA back on restore.
 * @param {string} archive @param {NodeJS.ProcessEnv} [environment] @param {number} [nowMs]
 */
function packWindowsNativeLlvmState(archive, environment = process.env, nowMs = Date.now()) {
  const { buildPhases } = windowsLlvm(), state = currentState(environment, nowMs), phase = buildPhases[0];
  if (!phase) { throw new Error("Windows LLVM state transport has no maintained build phase"); }
  api.windowsNativeLlvmCiPreflight([ "build", phase.name ], environment, "linux", "x64", nowMs);
  api.windowsNativeLlvmCiDeadlineRecord(state);
  const before = stateBindings(state), rootName = path.basename(state.root);
  ensure(path.dirname(state.root) === "/tmp" && fs.realpathSync("/tmp") === "/tmp" && rootName === "mom-native-windows-llvm21-" + state.suffix,
    "Windows LLVM state transport requires the exact canonical /tmp CI work-root root");
  const archiveTarget = path.resolve(archive);
  ensure(archiveTarget !== state.root && !archiveTarget.startsWith(state.root + path.sep),
    "Windows LLVM state archive must be outside the preserved CI work-root root");
  ciTar.linuxNativeSdkDiskPreflight(0, ciTar.availableDiskBytes("/tmp"), ciTar.availableDiskBytes(state.runnerTemp));
  const sourceSize = inventory(state.root, Date.now() + operationTimeout(state, 30 * 60 * 1000)),
    archiveParent = path.dirname(archive), neededArchiveSpace = sourceSize.archiveUpperBound + 4 * 1024 ** 3;
  ensure(path.isAbsolute(archive) && !/[\r\n\0]/.test(archive) && fs.realpathSync(archiveParent) === archiveParent &&
    ciTar.availableDiskBytes(archiveParent) >= neededArchiveSpace,
  "Insufficient canonical runner-temp space for the bounded Windows LLVM state archive and reserve");
  const packed = ciTar.packState(archive, "/tmp", [ rootName ], operationTimeout(state, 30 * 60 * 1000)),
    archivePin = pinnedFile(archive, "Windows LLVM state archive", maxArchiveBytes),
    members = ciTar.listState(archive, [ rootName ], operationTimeout(state, 5 * 60 * 1000)),
    expandedBytes = ciTar.tarExpandedBytes(archive, members.length, operationTimeout(state, 15 * 60 * 1000));
  ensure(packed.bytes === archivePin.bytes && packed.bytes <= sourceSize.archiveUpperBound && expandedBytes <= maxExpandedBytes &&
    expandedBytes <= sourceSize.payloadBytes && Number.isSafeInteger(expandedBytes) &&
    sameBindings(before, stateBindings(state)) &&
    inventory(state.root, Number(state.deadlineEpoch) * 1000).digest === sourceSize.digest,
  "Windows LLVM state changed or exceeded bounds while it was packed");
  ciTar.linuxNativeSdkDiskPreflight(0, ciTar.availableDiskBytes("/tmp"), ciTar.availableDiskBytes(state.runnerTemp));
  api.windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "outputs", Date.now(), state.runDeadlineEpoch);
  const manifest = { version: 1, producerJob: state.jobId,
    producerDeadlineEpoch: state.deadlineEpoch, runDeadlineEpoch: state.runDeadlineEpoch,
    archive: { sha256: archivePin.sha256, bytes: archivePin.bytes, members: members.length, expandedBytes }, bindings: before };
  return { manifest, manifestSha256: manifestDigest(manifest) };
}

/** stateBindings fixes the key order and the manifest digest pins the restored copy's JSON text, so
 * text equality compares every binding, including each job deadline record.
 * @param {ReturnType<typeof stateBindings>} left @param {ReturnType<typeof stateBindings>} right */
function sameBindings(left, right) { return JSON.stringify(left) === JSON.stringify(right); }

/** Restore only the fresh canonical same-run root; the public builder remains the checkpoint authority.
 * @param {string} archive @param {string} archiveSha256 @param {unknown} manifest @param {string} manifestSha256
 * @param {NodeJS.ProcessEnv} [environment] @param {number} [nowMs] */
function restoreWindowsNativeLlvmState(archive, archiveSha256, manifest, manifestSha256, environment = process.env, nowMs = Date.now()) {
  const state = currentState(environment, nowMs), pin = validateManifest(manifest, manifestSha256);
  ensure(isSha256(archiveSha256) && archiveSha256 === pin.archive.sha256 &&
    pin.runDeadlineEpoch === state.runDeadlineEpoch && path.isAbsolute(archive) && path.resolve(archive) === archive,
  "Windows LLVM restore does not match the external same-run archive and manifest pins");
  const archivePin = pinnedFile(archive, "Windows LLVM incoming state archive", maxArchiveBytes);
  ensure(archivePin.sha256 === archiveSha256 && archivePin.bytes === pin.archive.bytes,
    "Windows LLVM incoming archive differs from its external SHA-256 and size pins");
  const rootName = path.basename(state.root), members = ciTar.listState(archive, [ rootName ], operationTimeout(state, 5 * 60 * 1000)),
    expandedBytes = ciTar.tarExpandedBytes(archive, members.length, operationTimeout(state, 15 * 60 * 1000));
  ensure(members.length === pin.archive.members && expandedBytes === pin.archive.expandedBytes && expandedBytes <= maxExpandedBytes,
    "Windows LLVM incoming archive differs from its admitted member or expanded-size bounds");
  ciTar.linuxNativeSdkDiskPreflight(expandedBytes, ciTar.availableDiskBytes("/tmp"), ciTar.availableDiskBytes(state.runnerTemp));
  if (fs.existsSync(state.root)) { throw new Error("Windows LLVM state restore requires a fresh canonical CI work-root destination"); }
  ciTar.extractState(archive, "/tmp", [ rootName ], [ rootName ], operationTimeout(state, 30 * 60 * 1000));
  const sourceEnvironment = { ...environment, GITHUB_JOB: pin.producerJob,
      MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: pin.producerDeadlineEpoch },
    sourceState = api.windowsNativeLlvmCiStatePaths(sourceEnvironment, "linux", "x64");
  api.windowsNativeLlvmCiDeadlineRecord(sourceState);
  const restored = stateBindings(sourceState);
  ensure(sourceState.suffix === state.suffix && pin.producerJob === sourceState.jobId && sameBindings(pin.bindings, restored),
    "Windows LLVM restored configure, checkpoint or deadline records differ from their external bindings");
  api.windowsNativeLlvmCiDeadlineRecord(state, true);
  const phase = windowsLlvm().buildPhases[0];
  if (!phase) { throw new Error("Windows LLVM state transport has no maintained build phase"); }
  api.windowsNativeLlvmCiPreflight([ "build", phase.name ], environment, "linux", "x64", nowMs);
  const finalBindings = stateBindings(sourceState), priorJobs = new Set(pin.bindings.jobDeadlines.map(row => row.job)),
    finalPriorBindings = { ...finalBindings, jobDeadlines: finalBindings.jobDeadlines.filter(row => priorJobs.has(row.job)) };
  ensure(archivePin.sha256 === fileHash(archive) && sameBindings(pin.bindings, finalPriorBindings) &&
    finalBindings.jobDeadlines.some(row => row.job === state.jobId),
  "Windows LLVM state or archive changed during restoration");
  api.windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "outputs", Date.now(), state.runDeadlineEpoch);
  return { state, archiveSha256, manifestSha256, bindings: restored };
}


const stages = Object.freeze([ "configure", "llvm-amdgpu", "llvm-mid", "clang", "lld", "audit" ]),
  maxHermesArchiveBytes = 2 * 1024 ** 3, maxToolsArchiveBytes = 1 * 1024 ** 3, sdkComposeWindowMs = 25 * 60 * 1000;

/** @param {string} stage @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform]
 * @param {string} [architecture] @param {number} [nowMs] */
function windowsLlvmCiJobPlan(stage, environment = process.env, platform = process.platform, architecture = process.arch, nowMs = Date.now()) {
  if (!stages.includes(stage) || !Number.isSafeInteger(nowMs) || nowMs < 0) { throw new Error("Windows LLVM CI stage is not in the maintained phase order"); }
  const baseJob = environment["GITHUB_JOB"] || "", jobId = baseJob + "_" + stage;
  ensure(/^[A-Za-z0-9_-]{1,64}$/.test(baseJob) && /^[A-Za-z0-9_-]{1,64}$/.test(jobId),
    "Windows LLVM CI needs a bounded stage-specific workflow job identity");
  const { buildPhases } = windowsLlvm(), suffix = ciSuffix(environment),
    builderPhases = stage === "llvm-mid" ? [ "llvm-nvptx", "llvm-x86", "llvm-core" ] :
      buildPhases.filter(row => row.name === stage).map(row => row.name),
    runDeadlineEpoch = environment["MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH"] ||
      (stage === "configure" ? String(Math.floor(nowMs / 1000) + 8 * 60 * 60) : ""),
    jobDeadlineEpoch = environment["MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH"] || "";
  ensure(/^[0-9]{10}$/.test(runDeadlineEpoch) && /^[0-9]{10}$/.test(jobDeadlineEpoch),
    "Windows LLVM CI requires the original run deadline and a job-start deadline");
  const stageEnvironment = /** @type {NodeJS.ProcessEnv} */ ({ ...environment,
    MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: runDeadlineEpoch, GITHUB_JOB: jobId });
  const state = api.windowsNativeLlvmCiStatePaths(stageEnvironment, platform, architecture),
    descriptorState = api.windowsNativeLlvmDescriptorCiStatePaths(stageEnvironment, platform, architecture),
    runnerTemp = state.runnerTemp, incomingToolsArchive = path.join(runnerTemp, "incoming", `native-linux-llvm-tools-${suffix}.tar`),
    incomingHermesArchive = path.join(runnerTemp, "incoming", `native-windows-controller-hermes-${suffix}.tar`),
    archive = path.join(runnerTemp, `native-windows-llvm-state-${suffix}-audited.tar`),
    manifest = path.join(runnerTemp, `native-windows-llvm-state-${suffix}-audited.json`),
    toolsBundleSha256 = environment["MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256"] || "",
    toolsHandoffSha256 = environment["MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256"] || "",
    hermesBundleSha256 = environment["MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256"] || "",
    hermesHandoffSha256 = environment["MOM_NATIVE_WINDOWS_LLVM_HERMES_HANDOFF_SHA256"] || "";
  if (environment["MOM_NATIVE_WINDOWS_LLVM_STATE_PREVIOUS_STAGE"] || environment["MOM_NATIVE_WINDOWS_LLVM_STATE_BUNDLE_SHA256"] ||
      environment["MOM_NATIVE_WINDOWS_LLVM_STATE_MANIFEST_SHA256"]) { throw new Error("Windows LLVM CI refuses stale predecessor state"); }
  const hashPins = [ toolsBundleSha256, toolsHandoffSha256, hermesBundleSha256, hermesHandoffSha256 ];
  if (hashPins.some(value => !isSha256(value))) { throw new Error("Windows LLVM CI is missing an external artifact SHA-256 pin"); }
  const phase = stage === "configure" || stage === "audit" ? stage : "build",
    budget = api.windowsNativeLlvmCiDeadlineBudget(jobDeadlineEpoch, phase, nowMs, runDeadlineEpoch);
  return { stage, builderPhases, suffix, jobId, runnerTemp, stateRoot: state.root, stateOutput: state.output, descriptorState,
    incomingToolsArchive, incomingHermesArchive, archive, manifest,
    toolsBundleSha256, toolsHandoffSha256, hermesBundleSha256, hermesHandoffSha256,
    runDeadlineEpoch, jobDeadlineEpoch, budget, environment: stageEnvironment };
}

/** Validate all same-run inputs and fresh outputs without extracting or changing state.
 * @param {string} stage @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform]
 * @param {string} [architecture] @param {number} [nowMs] */
function windowsLlvmCiJobPreflight(stage, environment = process.env, platform = process.platform, architecture = process.arch, nowMs = Date.now()) {
  const plan = windowsLlvmCiJobPlan(stage, environment, platform, architecture, nowMs), { environment: env } = plan;
  ensure(env["MOM_AOT_BUILD_ONLY"] === "1" && env["MOM_BUILD_JOBS"] === ciJob.ciBuildJobs(env) &&
    env["MOM_NATIVE_WINDOWS_LLVM_DIR"] === plan.stateRoot &&
    env["MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR"] === plan.descriptorState.root,
  "Windows LLVM CI requires the fixed build-only CI work-root paths and a valid job count");
  const outputFiles = [ env["GITHUB_OUTPUT"] || "", env["GITHUB_STEP_SUMMARY"] || "" ],
    reportFiles = [ ...outputFiles, ...(plan.stage === "configure" ? [ env["GITHUB_ENV"] || "" ] : []) ];
  verifyWorkflowReportFiles(reportFiles, "Windows LLVM workflow output files", {
    empty: reportFiles.map(file => file !== env["GITHUB_ENV"]),
    excluded: [ plan.archive, plan.manifest, plan.incomingToolsArchive, plan.incomingHermesArchive ],
  });
  const runnerTemp = stableDirectory(plan.runnerTemp, "Windows LLVM runner temp");
  ensure(runnerTemp === plan.runnerTemp && path.dirname(plan.stateRoot) === "/tmp" && fs.realpathSync("/tmp") === "/tmp",
    "Windows LLVM runner and state roots are not canonical");
  ensure(!existingEntry(plan.stateRoot), "Windows LLVM stage requires a fresh local state root");
  ensure(![ plan.archive, plan.manifest, plan.descriptorState.root ].some(file => existingEntry(file)),
    "Windows LLVM stage output paths must be new");
  const toolsArchive = stableRegular(plan.incomingToolsArchive, maxToolsArchiveBytes, "Thin Linux LLVM tool archive", plan.toolsBundleSha256),
    hermesArchive = stableRegular(plan.incomingHermesArchive, maxHermesArchiveBytes, "Windows Hermes source archive", plan.hermesBundleSha256);
  const phase = stage === "configure" || stage === "audit" ? stage : "build";
  api.windowsNativeLlvmCiDeadlineBudget(plan.jobDeadlineEpoch, phase, nowMs, plan.runDeadlineEpoch);
  return { ...plan, toolsArchive, hermesArchive };
}

/** @param {string} file @param {number} maximum @param {string} label @param {string} [expectedSha256] @param {boolean} [allowEmpty] */
function stableRegular(file, maximum, label, expectedSha256 = "", allowEmpty = false) {
  const { bytes, sha256 } = handoffFile(file, maximum, label, { allowEmpty, checkMode: false, expected: expectedSha256 });
  return { bytes, sha256 };
}

/** @param {string} directory @param {string} label */
function stableDirectory(directory, label) {
  ensure(path.isAbsolute(directory) && !hasControlChar(directory) && path.resolve(directory) === directory,
    label + " must be a canonical real directory");
  ensureCanonicalDirectory(directory, label);
  return directory;
}

/** Derive the inner Windows host-SDK deadline without extending this job or run deadline.
 * @param {{jobDeadlineEpoch:string,runDeadlineEpoch:string}} plan @param {number} [reserveMs] @param {number} [nowMs] */
function hostSdkDeadline(plan, reserveMs = 6 * 60 * 1000, nowMs = Date.now()) {
  const now = nowMs, jobEnd = Number(plan.jobDeadlineEpoch) * 1000, runEnd = Number(plan.runDeadlineEpoch) * 1000,
    deadlineMs = Math.min(now + sdkComposeWindowMs, jobEnd - reserveMs, runEnd - reserveMs), epoch = Math.floor(deadlineMs / 1000);
  if (!Number.isSafeInteger(epoch) || epoch * 1000 - now < 17 * 60 * 1000) {
    throw new Error("Insufficient remaining stage budget to safely compose the Windows host SDK and keep phase reserve");
  }
  return String(epoch);
}

/** @param {string} file @param {string} expected @param {string} label */
function copyPinned(file, expected, label) {
  const before = stableRegular(file, 8 << 20, label, expected), bytes = fs.readFileSync(file);
  if (bytes.length !== before.bytes || fileHash(file) !== expected) { throw new Error(label + " changed while being copied"); }
  return bytes;
}

/** Bind the configure consumer to the exact producer outputs before any compilation.
 * @param {Record<string,string>} generated @param {string} descriptorPath @param {string} provenancePath */
function windowsLlvmDescriptorProducerPins(generated, descriptorPath, provenancePath) {
  const descriptorSha = generated["windows_llvm_descriptor_sha256"], provenanceSha = generated["windows_llvm_descriptor_provenance_sha256"];
  ensure(generated["windows_llvm_descriptor_path"] === descriptorPath && generated["windows_llvm_descriptor_provenance_path"] === provenancePath &&
    isSha256(descriptorSha) && isSha256(provenanceSha),
  "Windows LLVM descriptor producer returned inconsistent paths or pins");
  copyPinned(descriptorPath, descriptorSha, "Produced Windows LLVM descriptor");
  copyPinned(provenancePath, provenanceSha, "Produced Windows LLVM descriptor provenance");
  return { descriptorSha, provenanceSha };
}

/** Keep the same UTF-8 descriptor input as windows-host.js, including property order.
 * @param {NodeJS.ProcessEnv} env @param {ReturnType<typeof linuxLlvmToolHandoffInputs>} tools
 * @param {string} hermesHandoffSha256 @param {string} deadline */
function composeWindowsInputs(env, tools, hermesHandoffSha256, deadline) {
  const state = api.windowsNativeLlvmDescriptorCiStatePaths(env),
    { runnerTemp, suffix, windowsSdkRoot, hermesRoot } = state,
    sdk = api.buildWindowsHostSdkSourcesCi({ ...env,
      ...api.windowsHostSdkEnvironment(runnerTemp, suffix, deadline) }, false),
    windowsSdkPins = windowsGpuHostSdkPins(windowsSdkRoot, sdk),
    { input, file: inputFile, bytes } = stageDescriptorInput(runnerTemp, suffix,
      llvmDescriptorInput(windowsSdkRoot, windowsSdkPins, hermesRoot, hermesHandoffSha256, tools)),
    inputSha256 = sha256Text(bytes),
    generated = api.buildWindowsNativeLlvmDescriptorCi([ inputFile, inputSha256 ], env,
      process.platform, process.arch, Date.now(), api.composeWindowsLlvmSdkDescriptor, false),
    pins = windowsLlvmDescriptorProducerPins(generated, state.descriptorOutput, state.provenanceOutput);
  return { ...pins, inputFile, inputSha256, windowsSdkPins, inputs: [ inputFile, windowsSdkRoot, state.root,
    fs.realpathSync(input.tools.clangCl.path), input.tools.clangResourceInclude, "/usr/bin/cmake", "/usr/bin/ninja" ]};
}

/** @param {ReturnType<typeof windowsLlvmCiJobPreflight>} plan */
function prepareWindowsLlvm(plan) {
  const { suffix, environment: env, jobDeadlineEpoch: epoch } = plan,
    remaining = (/** @type {number} */ capMs) => boundedStepMs(Number(epoch) * 1000, capMs, 60000,
      "Windows LLVM shared job/run budget expired before configure");
  const toolsRoot = path.join(plan.runnerTemp, `linux-llvm-tools-extracted-${suffix}`), toolsName = `native-linux-llvm-tools-${suffix}`,
    hermesName = `native-windows-controller-hermes-${suffix}`;
  ensure(![ toolsRoot, path.join(plan.runnerTemp, hermesName) ].some(file => existingEntry(file)),
    "Windows LLVM handoff extraction root already exists");
  fs.mkdirSync(toolsRoot, { mode: 0o700 });
  const step = (/** @type {number} */ cap) => remaining(Math.min(cap, 8 * 60 * 1000));
  ciTar.restorePinnedState(plan.incomingToolsArchive, plan.toolsBundleSha256, [ toolsName ],
    toolsRoot, 512 << 20, step);
  const tools = linuxLlvmToolHandoffInputs(path.join(toolsRoot, toolsName), { handoffSha256: plan.toolsHandoffSha256 });
  ciTar.restorePinnedState(plan.incomingHermesArchive, plan.hermesBundleSha256, [ hermesName ],
    plan.runnerTemp, 4 * 1024 ** 3, step);
  const hermesRoot = path.join(plan.runnerTemp, hermesName), hermes = windowsControllerHandoffInputs(hermesRoot,
    { kind: "hermes", handoffSha256: plan.hermesHandoffSha256 });
  ensure(hermes.kind === "hermes" && hermes.intelRuntime && tools.sourceArchive === path.join(path.dirname(tools.toolRoot), archiveName) &&
    fileHash(tools.sourceArchive) === archiveSha256,
  "Windows LLVM handoff lacks its admitted Hermes runtime or exact locked LLVM source archive");
  const original = [ plan.incomingToolsArchive, plan.incomingHermesArchive, toolsRoot, hermesRoot ],
    check = pinInputs(original, epoch);
  ciTar.admitPinnedArchive(plan.incomingToolsArchive, plan.toolsBundleSha256);
  ciTar.admitPinnedArchive(plan.incomingHermesArchive, plan.hermesBundleSha256);
  const composed = composeWindowsInputs(env, tools, plan.hermesHandoffSha256, hostSdkDeadline(plan));
  check(epoch);
  const checkComposed = pinInputs(composed.inputs, epoch),
    verify = (/** @type {string} */ deadline) => { check(deadline); checkComposed(deadline); },
    configure = [ "configure", plan.descriptorState.descriptorOutput, composed.descriptorSha, tools.sourceArchive, archiveSha256,
      "/usr/bin/cmake", fileHash("/usr/bin/cmake"), "/usr/bin/ninja", fileHash("/usr/bin/ninja") ];
  return { composed, verify, configure };
}

/** @param {string} source @param {string} target @param {string} sha256 */
function copyToState(source, target, sha256) {
  stableRegular(source, 8 << 20, "Windows LLVM retained descriptor evidence", sha256);
  copyVerifiedFile(source, target, sha256, "Windows LLVM descriptor evidence", 0o444);
}

/** @param {string} file @param {string} [expected] */
function checkpointJson(file, expected = "") {
  const maximum = expected ? 16 << 20 : 64 << 20, { sha256 } = stableRegular(file, maximum, "Windows LLVM checkpoint", expected);
  return readBuildJsonSnapshot(file, maximum, { sha256, message: "Windows LLVM checkpoint changed during admission" }).value;
}

/** A checkpoint can advance by exactly one aggregate. Its proofs and all earlier logs
 * stay immutable, even inside llvm-mid, whose three commands share one deadline.
 * @param {string} output @param {readonly string[]} completed */
function verifyWindowsLlvmPrefix(output, completed) {
  const receipt = checkpointJson(path.join(output, "result.json")),
    state = completed.length ? checkpointJson(path.join(output, "build-state.json")) : receipt,
    { buildPhases, llvmBuildOutputs } = windowsLlvm();
  ensure(isUuid(receipt.runId) && state.runId === receipt.runId &&
    isDeepStrictEqual(completed, buildPhases.slice(0, completed.length).map(row => row.name)) &&
    (!completed.length || (state.version === 1 && state.role === "windows-llvm21-build-checkpoint" &&
      state.stage === (completed.length === buildPhases.length ? "built" : "building") &&
      state.nextPhase === completed.length && isDeepStrictEqual(state.completedPhases, completed) &&
      Array.isArray(state.phaseProofs) && state.phaseProofs.length === completed.length &&
      !completed.some((name, index) => {
        const proof = state.phaseProofs[index], file = path.join(output, "phase-" + name + "-" + receipt.runId + ".json"),
          log = path.join(output, "build-" + name + "-" + receipt.runId + ".log");
        if (proof?.name !== name || proof.target !== buildPhases[index]?.target || proof.path !== file ||
            proof.log?.path !== log || !isSha256(proof.sha256) || !isSha256(proof.log.sha256)) { return true; }
        stableRegular(log, 16 * 1024 ** 3, "Windows LLVM build log", proof.log.sha256, true);
        return checkpointJson(file, proof.sha256).pass !== true;
      }))) && isDeepStrictEqual(state.outputs, llvmBuildOutputs(path.join(output, "build"))),
  "Windows LLVM checkpoint is stale, changed or out of order");
  return receipt.runId;
}

/** @param {import("./ci/job").ChainContext} context @param {() => NodeJS.ProcessEnv} phaseEnvironment */
function runWindowsLlvmCiJob(context, phaseEnvironment) {
  const first = windowsLlvmCiJobPreflight("configure", phaseEnvironment()), { stateRoot, stateOutput } = first,
    { composed, verify, configure } = prepareWindowsLlvm(first),
    rootFiles = [ "ci-run-deadline.json", "descriptor.json", "descriptor-input.json", "descriptor-provenance.json" ],
    files = [ "result.json", "producer-snapshot.js", "source", archiveName, "extract.log", "configure.log",
      "windows-sdk-vfs.json", "intel-link-rules.cmake", "toolchain.cmake", "llvm-host-source-options.cmake", "plan.json" ];
  /** @type {string[]} */
  const completed = [];
  let previous = "";
  /** @type {(() => void) | undefined} */
  let verifyRoot;
  for (const stage of stages) {
    const plan = stage === "configure" ? first : windowsLlvmCiJobPlan(stage, phaseEnvironment()),
      { jobDeadlineEpoch: epoch, environment: env } = plan, end = Number(epoch) * 1000,
      commands = plan.builderPhases.map(name => [ "build", name ]);
    if (stage === "configure") { commands.push(configure); }
    if (stage === "audit") { commands.push([ "audit" ]); }
    for (const args of commands) {
      const build = args[0] === "build", phase = build ? args[1] || "" : stage;
      checkSpace(plan.runnerTemp);
      verify(epoch);
      verifyRoot?.();
      if (previous && inventory(stateRoot, end).digest !== previous) { throw new Error("Windows LLVM predecessor changed before reuse"); }
      const immutable = stage === "audit" ? [ ...files, "build-state.json", "build" ] : files,
        fixed = previous ? pinInputs([ ...rootFiles.map(name => path.join(stateRoot, name)),
          ...immutable.map(name => path.join(stateOutput, name)) ], epoch) : null;
      console.log("[native-ci] Starting Windows LLVM " + phase);
      const result = api.buildWindowsNativeLlvmCi(args, env, false);
      verifyRoot ??= privateWorkspace(stateRoot);
      verifyRoot();
      verify(epoch);
      fixed?.(epoch);
      if (result["windows_llvm_phase"] !== (build ? "build-" + phase : stage)) { throw new Error("Windows LLVM phase result is out of order"); }
      if (stage === "configure") {
        copyToState(composed.inputFile, path.join(stateRoot, "descriptor-input.json"), composed.inputSha256);
        copyToState(plan.descriptorState.provenanceOutput, path.join(stateRoot, "descriptor-provenance.json"), composed.provenanceSha);
      }
      const deadlineFile = "ci-job-deadline-" + plan.jobId + ".json";
      if (!rootFiles.includes(deadlineFile)) { rootFiles.push(deadlineFile); }
      verifyBuildDirectoryEntries(stateRoot, [ "output", ...rootFiles ], "Windows LLVM state");
      if (build) { completed.push(phase); }
      const state = inventory(stateRoot, end), id = verifyWindowsLlvmPrefix(stateOutput, completed);
      if (build) {
        files.push("phase-" + phase + "-" + id + ".json", "build-" + phase + "-" + id + ".log");
        if (phase === "lld") { files.push("result-current.json"); }
      }
      if (stage === "audit") { files.push("admitted.json", "admitted-objects.json"); }
      verifyBuildDirectoryEntries(stateOutput, [ "build", ...files, ...(completed.length ? [ "build-state.json" ] : []) ], "Windows LLVM output");
      previous = state.digest;
      checkSpace(plan.runnerTemp, state.archiveUpperBound);
      api.windowsNativeLlvmCiDeadlineBudget(epoch, "outputs", Date.now(), first.runDeadlineEpoch);
      if (stage === "audit") {
        return sealWindowsLlvmArtifacts(context, plan, result["windows_llvm_admission_sha256"] || "");
      }
    }
  }
  throw new Error("Windows LLVM chain ended before audit");
}

/** @param {import("./ci/job").ChainContext} context @param {ReturnType<typeof windowsLlvmCiJobPlan>} plan @param {string} admission */
function sealWindowsLlvmArtifacts(context, plan, admission) {
  return sealArtifacts(context, plan.jobDeadlineEpoch, { bundle: plan.archive, manifest: plan.manifest },
    files => sealWindowsLlvm({ ...plan, archive: files.bundle, manifest: files.manifest }, admission),
    { members: { admission: path.basename(plan.stateRoot) + "/output/admitted.json" }});
}

/** @param {ReturnType<typeof windowsLlvmCiJobPlan>} plan @param {string} admission */
function sealWindowsLlvm(plan, admission) {
  const file = path.join(plan.stateOutput, "admitted.json");
  if (plan.stage !== "audit" || !isSha256(admission)) { throw new Error("Missing Windows LLVM audit pin"); }
  stableRegular(file, 64 << 20, "Windows LLVM admission", admission);
  const { manifest, manifestSha256 } = api.packWindowsNativeLlvmState(plan.archive, plan.environment),
    bytes = Buffer.from(JSON.stringify(manifest) + "\n");
  ensure(bytes.length <= (1 << 20) && manifestSha256 === sha256Text(bytes),
    "Windows LLVM state manifest does not match its canonical external hash");
  fs.writeFileSync(plan.manifest, bytes, { flag: "wx", mode: 0o444 });
  stableRegular(plan.archive, 16 * 1024 ** 3, "Windows LLVM archive", manifest.archive.sha256);
  stableRegular(plan.manifest, 1 << 20, "Windows LLVM manifest", manifestSha256);
  stableRegular(file, 64 << 20, "Windows LLVM admission", admission);
  api.windowsNativeLlvmCiDeadlineBudget(plan.jobDeadlineEpoch, "outputs", Date.now(), plan.runDeadlineEpoch);
  return { bundle_sha256: manifest.archive.sha256, manifest_sha256: manifestSha256, admission_sha256: admission };
}

const api = {
  auditWindowsLlvmToolFile, buildWindowsHostSdkSourcesCi, buildWindowsNativeLlvmCi,
  buildWindowsNativeLlvmDescriptorCi, composeLocalWindowsLlvmSdkDescriptor, composeWindowsLlvmSdkDescriptor,
  mapWindowsLlvmSdkLibraries, validateWindowsLlvmLibraryPolicy, windowsHostSdkDeadlineBudget,
  windowsHostSdkPackageMembers, windowsHostSdkEnvironment, windowsHostSdkPaths, windowsHostSdkStatePaths,
  windowsNativeLlvmCiDeadlineBudget, windowsNativeLlvmCiDeadlineRecord, windowsNativeLlvmCiPreflight,
  windowsNativeLlvmCiRunDeadlineBudget, windowsNativeLlvmCiStatePaths,
  windowsNativeLlvmDescriptorCiPreflight, windowsNativeLlvmDescriptorCiStatePaths,
  packWindowsNativeLlvmState, restoreWindowsNativeLlvmState,
  stableRegular, stableDirectory, stages, windowsLlvmCiJobPlan, windowsLlvmCiJobPreflight,
  windowsLlvmDescriptorProducerPins, hostSdkDeadline, composeWindowsInputs, verifyWindowsLlvmPrefix,
  runWindowsLlvmCiJob, sealWindowsLlvmArtifacts, sealWindowsLlvm,
};
module.exports = api;
