"use strict";

// Export the verified Windows LLVM/COMGR/AdaptiveCpp/HIPRTC archives as one relocatable link fragment.
// Producer receipts stay untouched; the component is transport, not runtime qualification.
const fs = require("node:fs"), path = require("node:path");
const { isDeepStrictEqual } = require("node:util");
const { buildScopes, runPositionalCli, checkBuild, checkFields, hasExactBuildFields, fileHash, readBuildJson,
  readBuildJsonSnapshot, readBuildText, sourceInputs, verifySourceInputs, normalizedPath: absolute, boundedInteger,
  validHashMap, verifyHashes, isRecord, isSha256, isUuid, containedPath, canonicalFile: checkCanonicalFile,
  ensureCanonicalDirectory, freshCanonicalOutput, runOfflineGit, copyVerifiedFile, writeJsonExclusive,
  hasBuildDirectoryEntries, relativeMember } = require("./build-source-inputs");
const { isStaticArchive } = require("./native-audit"), { auditCoffArchiveInputs } = require("./native-compiler-isolation"),
  { verifyWindowsLlvmAdmission, windowsHostComponentLlvmLayout, archiveSha256, llvmBuildOutputs } = require("./build-native-windows-llvm-sdk");
const { revision: comgrRevision, recipeFiles: comgrRecipeFiles, hostSources, verifyWindowsDeviceResources,
  windowsComgrSdkPlan, comgrCompileDatabase, comgrLlvmEvidence, auditComgrArchiveMembers, comgrArchive } = require("./build-native-windows-comgr-sdk");
const { admitSyclSource } = require("./native-sycl-inputs");
const { windowsAcppStaticHostPlan, artifacts: acppArtifacts, targets: acppTargets, auditAcppCompileCommands,
  forbiddenOutputs: acppForbiddenOutputs, recipeFiles: acppRecipeFiles, verifyWindowsRocmResources, buildInputKeys } = require("./build-native-windows-acpp-sdk");
const { clrRevision: hiprtcSourceRevision, sourceFiles: hiprtcSourceFiles, recipeFiles: hiprtcRecipeFiles,
  verifyIntelCompilerIdentity, verifyLlvmToolIdentity, auditHiprtcSymbolClosure } = require("./build-native-windows-hiprtc-sdk");

const repo = path.resolve(__dirname, ".."), targetTriple = "x86_64-pc-windows-msvc",
  llvmArchiveName = "llvm-project-21.1.8.src.tar.xz";
const llvmArchiveCount = 164, comgrArchiveCount = 1, acppArchiveCount = 9,
  acppRevision = require("./pins").selectPin("git", "acpp").revision, hiprtcArchiveName = "hiprtc-host-intel.lib";
const hiprtcArchiveMembers = Object.freeze([ ...hiprtcSourceFiles.map(file => path.basename(file, ".cpp") + ".obj"), "hipRTC_header.obj" ]);
const groups = Object.freeze(/** @type {const} */ ([ "acpp", "hiprtc", "comgr", "llvm" ]));
const componentPins = Object.freeze({ version: 3, targetTriple, linkOrder: groups,
  llvm: { sourceArchiveSha256: archiveSha256, archives: llvmArchiveCount },
  comgr: { sourceRevision: comgrRevision, archives: comgrArchiveCount, objects: hostSources.length },
  acpp: { sourceRevision: acppRevision, archives: acppArchiveCount },
  hiprtc: { sourceRevision: hiprtcSourceRevision, comgrRevision, archiveName: hiprtcArchiveName, archives: 1, objects: hiprtcArchiveMembers.length }});
const runtimeInputPaths = Object.freeze({ cudartStatic: "runtime/cudart_static.lib",
  amdhip64: "runtime/amdhip64.lib" });
const archiveBytesLimit = 256 * 1024 * 1024, componentBytesLimit = 1024 * 1024 * 1024,
  archiveName = /^[A-Za-z0-9_.+-]{1,160}\.lib$/;

function canonicalFile(/** @type {string} */ file, /** @type {string} */ label) {
  checkCanonicalFile(file, "Windows host component " + label, { checkPath: absolute });
  return file;
}

function verifyHashMap(/** @type {unknown} */ value, /** @type {string} */ label) {
  if (!validHashMap(value, absolute)) { throw new Error("Invalid Windows host component " + label + " hash map"); }
  verifyHashes(value, "Windows host component " + label + " changed: ");
}

/** @param {string} file @param {string} sha256 @param {number} bytes @param {string} label */
function archiveRecord(file, sha256, bytes, label) {
  canonicalFile(file, label);
  checkBuild(/\.lib$/i.test(file) && isSha256(sha256) && boundedInteger(bytes, 8, archiveBytesLimit) &&
    fs.statSync(file).size === bytes && isStaticArchive(file) && fileHash(file) === sha256,
  "Windows host component archive differs from its producer receipt: " + file);
  return { file, sha256, bytes };
}

/** @param {string} resultFile @param {ReturnType<typeof verifyWindowsLlvmAdmission>} llvm */
function verifyComgrResult(resultFile, llvm) {
  canonicalFile(resultFile, "COMGR result receipt");
  const { value: receipt, sha256: receiptSha256 } = readBuildJsonSnapshot(resultFile), saved = receipt.plan,
    planProof = saved ? readBuildJson(path.join(saved.output, "plan.json")) : undefined;
  checkFields(receipt, { version: 1, role: "windows-comgr-static-host", stage: "complete", ...buildScopes.compiled,
    revision: comgrRevision },
  "Windows COMGR result is incomplete or does not match its frozen output plan");
  checkBuild(saved && saved.output === path.dirname(resultFile) && path.join(saved.output, "result.json") === resultFile &&
    fileHash(path.join(saved.output, "plan.json")) === receipt.planSha256 &&
    saved.targetLlvm === llvm.receipt.plan.output && planProof && planProof.revision === receipt.revision &&
    isSha256(planProof.archiveSha256) && isDeepStrictEqual(planProof.sourceState, receipt.sourceState),
  "Windows COMGR result is incomplete or does not match its frozen output plan");
  const descriptor = readBuildJson(saved.descriptorFile), plan = windowsComgrSdkPlan({ ...saved, descriptor }, windowsHostComponentLlvmLayout(llvm));
  const device = verifyWindowsDeviceResources(saved.deviceReceipt, saved.deviceInstall);
  const mismatch = "Windows COMGR result is not bound to the selected LLVM admission";
  checkFields(receipt.device, { receipt: device.receiptFile, sha256: device.sha256, revision: device.revision,
    clrRevision: device.clrRevision, files: device.files, device: device.device }, mismatch);
  checkBuild(isDeepStrictEqual(receipt.patches, plan.patches), mismatch);
  checkFields(receipt.windowsLlvm, comgrLlvmEvidence(llvm), mismatch);
  verifySourceInputs(receipt.recipe, sourceInputs(repo, [], [ ...comgrRecipeFiles ]), "Windows COMGR recipe");
  checkBuild(isDeepStrictEqual(receipt.sourceState, sourceInputs(plan.sourceRoot, [ "amd/comgr" ], [])),
    "Windows COMGR source files changed after their receipt");
  for (const map of [ receipt.nativeFiles, receipt.fingerprints, receipt.configuredFiles, receipt.exports ]) { verifyHashMap(map, "COMGR input"); }
  const buildOutputs = llvmBuildOutputs(plan.build), configuredOutputs = receipt.configuredOutputs;
  checkBuild(receipt.archive === plan.archive && fileHash(receipt.archive) === planProof.archiveSha256 &&
    isRecord(configuredOutputs) && Object.keys(configuredOutputs).length &&
    !Object.entries(configuredOutputs).some(([ name, value ]) => typeof value !== "string" || buildOutputs[name] !== value) &&
    isDeepStrictEqual(receipt.buildOutputs, buildOutputs) && !Object.keys(buildOutputs).some(name => /\.(?:exe|dll)$/i.test(name)),
  "Windows COMGR archive, source tar or build outputs changed");
  const compileCommands = comgrCompileDatabase(plan, true);
  checkBuild(isDeepStrictEqual(receipt.compileCommands, compileCommands) &&
    isDeepStrictEqual(receipt.objects, compileCommands.objects) && receipt.archiveTarget === "amd_comgr" &&
    receipt.header === path.join(plan.build, "include/amd_comgr.h") &&
    fileHash(receipt.header) === receipt.headerSha256 && Object.keys(receipt.exports).length === 3 &&
    !Object.keys(receipt.exports).some(file => !containedPath(plan.build, file)),
  "Windows COMGR compile, header or export receipt changed");
  const target = comgrArchive(plan.build, plan.snapshot);
  checkBuild(receipt.archivePath === target.archive && isStaticArchive(target.archive) &&
    fs.statSync(target.archive).size === receipt.archiveBytes && fileHash(target.archive) === receipt.archiveSha256 &&
    Array.isArray(receipt.archiveMembers) && Array.isArray(compileCommands.objects) &&
    receipt.archiveMembers.length === hostSources.length && !(receipt.archiveBytes < 8),
  "Windows COMGR target archive differs from its CMake target");
  auditComgrArchiveMembers(receipt.archiveMembers.join("\n"), compileCommands.objects, plan.build);
  const expectedObjects = compileCommands.objects.map(row => {
    const relative = path.relative(plan.build, row.output).split(path.sep).join("/");
    checkBuild(containedPath(plan.build, row.output), "Windows COMGR object escaped its build tree");
    return relative;
  });
  const audited = auditCoffArchiveInputs(target.archive, plan.build, expectedObjects);
  checkBuild(audited.archiveSha256 === receipt.archiveSha256 && audited.members === receipt.archiveMembers.length &&
    !audited.objects.some((row, index) => row.sha256 !== compileCommands.objects[index]?.sha256 || row.bytes !== compileCommands.objects[index]?.bytes),
  "Windows COMGR archive members differ from their compiled object receipt");
  if (fileHash(resultFile) !== receiptSha256) { throw new Error("Windows COMGR result receipt changed during admission"); }
  return { receipt, receiptFile: resultFile, receiptSha256, archive: archiveRecord(target.archive, receipt.archiveSha256, receipt.archiveBytes, "COMGR") };
}

/** Read-only git callback used by the shared AdaptiveCpp source admission. @param {string} command @param {string[]} args */
function readOnlyGit(command, args) {
  checkBuild(command === "git", "Unexpected AdaptiveCpp provenance tool");
  return runOfflineGit(args, { failure: "AdaptiveCpp source provenance check failed" });
}

/** @param {string} resultFile @param {ReturnType<typeof verifyWindowsLlvmAdmission>} llvm */
function verifyAcppResult(resultFile, llvm) {
  canonicalFile(resultFile, "AdaptiveCpp result receipt");
  const { value: receipt, sha256: receiptSha256 } = readBuildJsonSnapshot(resultFile),
    output = path.dirname(resultFile), saved = readBuildJson(path.join(output, "plan.json"));
  const artifacts = /** @type {Array<{path: string, sha256: string, bytes: number, members: number,
    objects: Array<{path: string, sha256: string, bytes: number}>}>} */ (receipt.artifacts);
  const build = path.join(output, "build");
  checkFields(receipt, { version: 1, role: "windows-acpp-static-host", ...buildScopes.compiled,
    revision: acppRevision, targetLlvmGeneration: llvm.admission.generationId,
    targets: acppTargets }, "Windows AdaptiveCpp result is incomplete or does not match its frozen build plan");
  checkFields(saved, { version: 1, role: "windows-acpp-static-host", targetLlvmGeneration: receipt.targetLlvmGeneration,
    targetReceiptSha256: receipt.targetReceiptSha256, targetAdmissionSha256: receipt.targetAdmissionSha256,
    targetObjectProofSha256: receipt.targetObjectProofSha256, recipe: receipt.recipe, wcharEvidence: receipt.wcharEvidence,
    compilerEvidence: receipt.compilerEvidence, rocmResourceReceiptSha256: receipt.rocmResourceReceiptSha256,
    rocmResourceRevision: receipt.rocmResourceRevision, rocmResourceClrRevision: receipt.rocmResourceClrRevision,
    artifacts: acppArtifacts.map(name => path.join(build, name)),
    forbiddenOutputs: acppForbiddenOutputs.map(name => path.join(build, name)) },
  "Windows AdaptiveCpp result is incomplete or does not match its frozen build plan");
  checkBuild(saved.input && isDeepStrictEqual(Object.keys(saved.input).sort(), buildInputKeys) &&
    saved.input.output === output && saved.input.targetLlvm === llvm.receipt.plan.output &&
    saved.admitted?.revision === receipt.revision && Array.isArray(receipt.artifacts) && artifacts.length === acppArchiveCount &&
    isDeepStrictEqual(artifacts.map(row => path.relative(build, row.path).split(path.sep).join("/")), acppArtifacts),
  "Windows AdaptiveCpp result is incomplete or does not match its frozen build plan");
  const llvmPlan = llvm.receipt.plan, descriptor = readBuildJson(saved.input.descriptorFile),
    plan = windowsAcppStaticHostPlan({ ...saved.input, descriptor, tools: llvmPlan.tools }, windowsHostComponentLlvmLayout(llvm));
  checkBuild(isDeepStrictEqual(saved.input.descriptor, descriptor) && isDeepStrictEqual(saved.configure, plan.configure) &&
    isDeepStrictEqual(saved.compile, plan.compile) && isDeepStrictEqual(saved.artifacts, plan.artifacts) &&
    isDeepStrictEqual(saved.forbiddenOutputs, plan.forbiddenOutputs),
  "Windows AdaptiveCpp frozen plan does not use the admitted LLVM source/build layout");
  if (receipt.targetReceiptSha256 !== fileHash(llvm.receiptFile) || receipt.targetAdmissionSha256 !== fileHash(llvm.admissionFile) ||
      receipt.targetObjectProofSha256 !== fileHash(llvm.objectsFile)) { throw new Error("Windows AdaptiveCpp target LLVM evidence changed"); }
  verifySourceInputs(receipt.recipe, sourceInputs(repo, [], [ ...acppRecipeFiles ]), "Windows AdaptiveCpp recipe");
  const source = saved.input.source;
  checkBuild(absolute(source) && saved.fingerprints && isDeepStrictEqual(saved.fingerprints, Object.fromEntries(Object.entries(receipt.fingerprints)
    .filter(([ file ]) => Object.hasOwn(saved.fingerprints || {}, file)))),
  "Windows AdaptiveCpp source or input provenance is incomplete");
  const admitted = admitSyclSource(source, output, true, readOnlyGit);
  if (admitted.revision !== receipt.revision) { throw new Error("Windows AdaptiveCpp source revision changed"); }
  const compilerPaths = Object.keys(receipt.compilerEvidence?.inputs || {});
  const compilerVersion = receipt.compilerEvidence?.versions?.[compilerPaths[0] || ""];
  checkBuild(receipt.hostCompilers && compilerPaths.length === 1 && receipt.hostCompilers.cc === compilerPaths[0] &&
    receipt.hostCompilers.cxx === compilerPaths[0] && typeof compilerVersion === "string" &&
    /^Intel\(R\)/.test(compilerVersion) && /\bTarget: x86_64-pc-windows-msvc\b/.test(compilerVersion),
  "Windows AdaptiveCpp compiler identity is incomplete or not Windows-targeted");
  for (const map of [ receipt.fingerprints, receipt.configuredFiles, receipt.rocmDeviceLibraries ]) { verifyHashMap(map, "AdaptiveCpp input"); }
  const runtimeInputs = Object.fromEntries(Object.entries(runtimeInputPaths).map(([ name, relative ]) => {
    const file = saved.input[name], expectedName = path.basename(relative), sha256 = receipt.fingerprints?.[file];
    checkBuild(absolute(file) && path.basename(file) === expectedName && isSha256(sha256) &&
      saved.fingerprints?.[file] === sha256,
    "Windows AdaptiveCpp producer does not bind its selected runtime input: " + name);
    return [ name, archiveRecord(file, sha256, fs.statSync(file).size, "AdaptiveCpp runtime input") ];
  }));
  const rocm = verifyWindowsRocmResources(saved.input.rocmReceipt, saved.input.rocmDeviceLibs);
  checkBuild(rocm.sha256 === receipt.rocmResourceReceiptSha256 && rocm.revision === receipt.rocmResourceRevision &&
    rocm.clrRevision === receipt.rocmResourceClrRevision && isDeepStrictEqual(rocm.device, receipt.rocmDeviceLibraries),
  "Windows AdaptiveCpp ROCm device-library receipt changed");
  for (const file of saved.forbiddenOutputs || []) {
    checkBuild(!fs.existsSync(file), "Windows AdaptiveCpp output contains a forbidden tool or DLL: " + file);
  }
  const compileFile = path.join(build, "compile_commands.json"),
    { receipt: commands } = auditAcppCompileCommands(compileFile, source, build, receipt.hostCompilers?.cxx);
  checkBuild(isDeepStrictEqual(receipt.compileCommands, commands),
    "Windows AdaptiveCpp compile database changed after its receipt");
  for (const [ index, item ] of artifacts.entries()) {
    const expected = acppArtifacts[index];
    checkBuild(expected && path.relative(build, item.path).split(path.sep).join("/") === expected &&
      Array.isArray(item.objects) && item.objects.length === item.members && item.members >= 1,
    "Windows AdaptiveCpp archive membership is incomplete");
    const audited = auditCoffArchiveInputs(item.path, build, item.objects.map((row) => row.path));
    if (audited.archiveSha256 !== item.sha256 || audited.members !== item.members || fs.statSync(item.path).size !== item.bytes ||
        audited.objects.some((row, objectIndex) => row.sha256 !== item.objects[objectIndex]?.sha256 || row.bytes !== item.objects[objectIndex]?.bytes)) {
      throw new Error("Windows AdaptiveCpp archive members differ from their object receipt: " + item.path);
    }
  }
  if (fileHash(resultFile) !== receiptSha256) { throw new Error("Windows AdaptiveCpp result receipt changed during admission"); }
  return { receipt, receiptFile: resultFile, receiptSha256, output,
    archives: artifacts.map(item => archiveRecord(item.path, item.sha256, item.bytes, "AdaptiveCpp")), runtimeInputs };
}

/** Admit the producer's exact static HIPRTC closure before transporting its archive. @param {string} resultFile
 * @param {ReturnType<typeof verifyComgrResult>} comgr @param {ReturnType<typeof verifyAcppResult>} acpp */
function verifyHiprtcResult(resultFile, comgr, acpp) {
  canonicalFile(resultFile, "HIPRTC result receipt");
  const { value: receipt, sha256: receiptSha256 } = readBuildJsonSnapshot(resultFile), output = path.dirname(resultFile), rows = receipt.sources;
  checkFields(receipt, { version: 1, role: "windows-hiprtc-static-host", targetTriple,
    sourceRevision: hiprtcSourceRevision, comgrRevision, ...buildScopes.compiled,
    archive: path.join(output, hiprtcArchiveName), archiveMembers: hiprtcArchiveMembers },
  "Windows HIPRTC result is incomplete or has the wrong static source closure");
  checkBuild(Array.isArray(rows) && rows.length === hiprtcSourceFiles.length,
    "Windows HIPRTC result is incomplete or has the wrong static source closure");
  verifySourceInputs(receipt.recipe, sourceInputs(repo, [], [ ...hiprtcRecipeFiles ]), "Windows HIPRTC recipe");
  const firstSource = rows[0]?.source, firstRelative = hiprtcSourceFiles[0];
  if (!absolute(firstSource) || !firstRelative) { throw new Error("Windows HIPRTC source root is invalid"); }
  const sourceRoot = path.resolve(firstSource, ...firstRelative.split("/").map(() => ".."));
  if (fs.realpathSync(sourceRoot) !== sourceRoot) { throw new Error("Windows HIPRTC source root is not canonical"); }
  verifySourceInputs(receipt.sourceState, sourceInputs(sourceRoot, [ "hipamd", "rocclr" ], []), "Windows HIPRTC");
  verifyHashMap(receipt.inputs, "HIPRTC input"); verifyHashMap(receipt.dependencies, "HIPRTC dependency");
  const descriptor = receipt.descriptor, builtins = receipt.builtins, producerComgr = receipt.comgr;
  checkBuild(descriptor && descriptor.path === comgr.receipt.plan.descriptorFile && descriptor.sha256 === fileHash(descriptor.path) &&
    builtins && builtins.kind === "original-upstream-hiprtc-generated-object" && absolute(builtins.receipt) &&
    fileHash(builtins.receipt) === builtins.receiptSha256 && builtins.receiptSha256 === acpp.receipt.rocmResourceReceiptSha256 &&
    absolute(builtins.preprocessedHeader) && fileHash(builtins.preprocessedHeader) === builtins.preprocessedHeaderSha256 &&
    producerComgr && producerComgr.receipt === comgr.receiptFile && producerComgr.receiptSha256 === comgr.receiptSha256 &&
    producerComgr.header === comgr.receipt.header &&
    producerComgr.headerSha256 === comgr.receipt.headerSha256 && producerComgr.staticImportOverride === "AMD_COMGR_IMPORT_DECORATOR=",
  "Windows HIPRTC receipt is not bound to the selected COMGR, descriptor and ROCm resources");
  const deviceReceipt = readBuildJson(builtins.receipt), resource = verifyWindowsDeviceResources(builtins.receipt,
      path.join(path.dirname(builtins.receipt), "install")), descriptorConfig = readBuildJson(descriptor.path);
  checkBuild(resource.sha256 === builtins.receiptSha256 && resource.revision === acpp.receipt.rocmResourceRevision &&
    resource.clrRevision === acpp.receipt.rocmResourceClrRevision && builtins.preprocessedHeader === deviceReceipt.header?.path &&
    builtins.preprocessedHeaderSha256 === deviceReceipt.header?.sha256 && builtins.sha256 === deviceReceipt.object?.sha256 &&
    receipt.compilerIdentity?.version && isDeepStrictEqual(receipt.compilerIdentity, verifyIntelCompilerIdentity(receipt.compilerIdentity.version)) &&
    receipt.compiler === descriptorConfig.tools?.clangCl && receipt.compiler === receipt.toolPaths?.compiler &&
    receipt.compilerSha256 === receipt.inputs?.[receipt.compiler] && receipt.archiver?.path === receipt.toolPaths?.llvmAr &&
    receipt.archiver?.sha256 === receipt.inputs?.[receipt.archiver?.path] && receipt.symbolAuditor?.path === receipt.toolPaths?.llvmNm &&
    receipt.symbolAuditor?.path === descriptorConfig.tools?.llvmNm && receipt.symbolAuditor?.sha256 === receipt.inputs?.[receipt.symbolAuditor?.path] &&
    receipt.archiver?.version === verifyLlvmToolIdentity(receipt.archiver?.text, "librarian").version &&
    receipt.symbolAuditor?.version === verifyLlvmToolIdentity(receipt.symbolAuditor?.text, "symbol auditor").version,
  "Windows HIPRTC compiler, archive tools or generated resource inputs changed");
  const expectedObjects = [];
  for (let index = 0; index < rows.length; index++) {
    const name = hiprtcSourceFiles[index] || "", row = rows[index], object = path.join(output, path.basename(name, ".cpp") + ".obj");
    checkBuild(row && row.source === path.join(sourceRoot, name) && row.object === object && isSha256(row.sha256) &&
      Number.isSafeInteger(row.bytes) && row.bytes >= 20,
    "Windows HIPRTC source/object receipt differs from its pinned translation units");
    canonicalFile(row.source, "HIPRTC source file");
    expectedObjects.push({ path: path.basename(object), sha256: row.sha256, bytes: row.bytes });
  }
  checkBuild(builtins.object === path.join(output, "hipRTC_header.obj") && isSha256(builtins.sha256),
    "Windows HIPRTC generated builtins object is not in the archive output");
  const builtinsBytes = fs.statSync(builtins.object).size;
  expectedObjects.push({ path: "hipRTC_header.obj", sha256: builtins.sha256, bytes: builtinsBytes });
  const audited = auditCoffArchiveInputs(receipt.archive, output, expectedObjects.map(row => row.path));
  checkBuild(audited.archiveSha256 === receipt.archiveSha256 && receipt.archiveBytes === fs.statSync(receipt.archive).size &&
    isDeepStrictEqual(audited.objects, expectedObjects) &&
    isDeepStrictEqual(auditHiprtcSymbolClosure(readBuildText(path.join(output, "symbols-undefined.log")),
      readBuildText(path.join(output, "symbols-defined.log"))), receipt.symbols),
  "Windows HIPRTC archive members or audited symbol closure changed");
  if (fileHash(resultFile) !== receiptSha256) { throw new Error("Windows HIPRTC producer receipt changed during admission"); }
  return { receipt, receiptFile: resultFile, receiptSha256,
    archive: archiveRecord(receipt.archive, receipt.archiveSha256, receipt.archiveBytes, "HIPRTC") };
}

/** @param {string} group @param {number} index @param {string} source */
function archivePath(group, index, source) {
  return "lib/" + group + "/" + String(index).padStart(3, "0") + "-" + path.basename(source);
}

/** Copy a producer-fingerprinted vendor runtime to its fixed role path. @param {{file:string,sha256:string,bytes:number}} producer
 * @param {string} relative @param {string} output @param {Record<string,{sha256:string,bytes:number}>} files
 * @returns {{path:string,sha256:string,bytes:number}} */
function copyRuntimeInput(producer, relative, output, files) {
  const destination = path.join(output, ...relative.split("/"));
  checkBuild(Object.values(runtimeInputPaths).some(file => file === relative) && containedPath(output, destination),
    "Invalid Windows host runtime input path");
  archiveRecord(producer.file, producer.sha256, producer.bytes, "AdaptiveCpp runtime input");
  copyVerifiedFile(producer.file, destination, producer.sha256, "Windows host runtime input");
  checkBuild(fs.statSync(destination).size === producer.bytes && isStaticArchive(destination),
    "Windows host runtime input changed while staging: " + path.basename(destination));
  files[relative] = { sha256: producer.sha256, bytes: producer.bytes };
  return { path: relative, sha256: producer.sha256, bytes: producer.bytes };
}

/** Re-admit every original producer without copying, executing, or restamping it.
 * Local warm builds and fresh CI exports share this exact source/object verification.
 * @param {{llvmOutput: string, comgrResult: string, acppResult: string, hiprtcResult: string}} input
 * @param {NodeJS.ProcessEnv} [environment] */
function verifyWindowsHostComponentProducers(input, environment = process.env) {
  checkBuild(process.platform === "linux" && process.arch === "x64" && environment["MOM_AOT_BUILD_ONLY"] === "1" &&
    input && hasExactBuildFields(input, [ "acppResult", "comgrResult", "hiprtcResult", "llvmOutput" ]) &&
    Object.values(input).every(absolute),
  "Windows host component export requires Linux x64, MOM_AOT_BUILD_ONLY=1 and explicit roots");
  const llvmOutput = input.llvmOutput, llvm = verifyWindowsLlvmAdmission(llvmOutput, environment);
  if (llvm.admission.archives.length !== llvmArchiveCount || path.basename(llvm.receipt.plan.archive) !== llvmArchiveName ||
      fileHash(llvm.receipt.plan.archive) !== archiveSha256) { throw new Error("Windows LLVM admission does not match the reviewed 21.1.8 target closure"); }
  const comgr = verifyComgrResult(input.comgrResult, llvm), acpp = verifyAcppResult(input.acppResult, llvm),
    hiprtc = verifyHiprtcResult(input.hiprtcResult, comgr, acpp);
  checkBuild(llvm.admission.archives.length === llvmArchiveCount && acpp.archives.length === acppArchiveCount && hiprtc.archive,
    "Windows host component archive counts differ from the reviewed closures");
  const llvmArchives = llvm.admission.archives.map(row => archiveRecord(row.artifact, row.sha256, row.bytes, "LLVM"));
  const sources = { acpp: acpp.archives, hiprtc: [ hiprtc.archive ], comgr: [ comgr.archive ], llvm: llvmArchives };
  checkBuild(groups.every(group => sources[group].length === componentPins[group].archives),
    "Windows host component has an incomplete archive group");
  const provenance = windowsHostProducerProvenance({
    llvm: { generationId: llvm.admission.generationId, receiptSha256: fileHash(llvm.receiptFile),
      admissionSha256: fileHash(llvm.admissionFile), objectProofSha256: fileHash(llvm.objectsFile) },
    comgr: { receiptSha256: comgr.receiptSha256, archiveSha256: comgr.archive.sha256 },
    acpp: { receiptSha256: acpp.receiptSha256, rocmResourceReceiptSha256: acpp.receipt.rocmResourceReceiptSha256 },
    hiprtc: { receiptSha256: hiprtc.receiptSha256, archiveSha256: hiprtc.archive.sha256 },
  });
  const files = Object.fromEntries([ llvm.receiptFile, llvm.admissionFile, llvm.objectsFile, comgr.receiptFile, acpp.receiptFile, hiprtc.receiptFile,
    ...Object.values(sources).flat().map(row => row.file), ...Object.values(acpp.runtimeInputs).map(row => row.file) ]
    .map(file => [ file, fileHash(file) ]));
  return { llvm, comgr, acpp, hiprtc, sources, provenance, files };
}

/** Only independent pins enter the component identity. Derive every cross-producer
 * reference and revision again when reading a transported component.
 * @typedef {{receiptSha256: string, archiveSha256: string}} ArchivePins
 * @param {{llvm:{generationId:string,receiptSha256:string,admissionSha256:string,objectProofSha256:string},
 *   comgr: ArchivePins, acpp:{receiptSha256:string,rocmResourceReceiptSha256:string}, hiprtc: ArchivePins}} input */
function windowsHostProducerProvenance({ llvm, comgr, acpp, hiprtc }) {
  const { generationId, receiptSha256, admissionSha256, objectProofSha256 } = llvm;
  return { llvm: { generationId, receiptSha256, admissionSha256, objectProofSha256 },
    comgr: { receiptSha256: comgr.receiptSha256, archiveSha256: comgr.archiveSha256, llvmGenerationId: generationId },
    acpp: { receiptSha256: acpp.receiptSha256, sourceRevision: acppRevision, llvmGenerationId: generationId,
      rocmResourceReceiptSha256: acpp.rocmResourceReceiptSha256 },
    hiprtc: { receiptSha256: hiprtc.receiptSha256, archiveSha256: hiprtc.archiveSha256, sourceRevision: hiprtcSourceRevision,
      comgrRevision, comgrReceiptSha256: comgr.receiptSha256, comgrArchiveSha256: comgr.archiveSha256,
      resourceReceiptSha256: acpp.rocmResourceReceiptSha256, archiveMembers: hiprtcArchiveMembers }};
}

/** Join a warm transport component to freshly admitted original producers, without restamping it.
 * @param {string} root @param {ReturnType<typeof verifyWindowsHostComponentProducers>} original */
function matchWindowsHostComponent(root, original) {
  const selected = windowsHostComponentInputs(root), manifest = readBuildJson(path.join(root, "component.json"));
  checkBuild(isDeepStrictEqual(selected.provenance, original.provenance),
    "Windows host component differs from its original producer provenance");
  for (const group of groups) {
    const rows = original.sources[group], expected = rows.map((row, index) => archivePath(group, index, row.file));
    if (!isDeepStrictEqual(manifest.link[group], expected) || rows.some((row, index) => {
      const relative = expected[index];
      return !relative || selected.files[path.join(root, relative)] !== row.sha256 || manifest.files[relative]?.bytes !== row.bytes;
    })) { throw new Error("Windows host component archive order or payload differs from its original producer: " + group); }
  }
  for (const [ name, relative ] of Object.entries(runtimeInputPaths)) {
    const row = original.acpp.runtimeInputs[name], installed = path.join(root, relative);
    checkBuild(row && selected.runtimeInputs[name] === installed && selected.files[installed] === row.sha256 &&
      manifest.files[relative]?.bytes === row.bytes,
    "Windows host component runtime differs from its original producer: " + name);
  }
  verifyHashMap(original.files, "original producer");
  return selected;
}

/** Verify and stage the actual producer archives into a relocatable component.
 * @param {{llvmOutput: string, comgrResult: string, acppResult: string, hiprtcResult: string, output: string}} input
 * @param {NodeJS.ProcessEnv} [environment] */
function exportWindowsHostComponent(input, environment = process.env) {
  checkBuild(input && hasExactBuildFields(input, [ "acppResult", "comgrResult", "hiprtcResult", "llvmOutput", "output" ]) && absolute(input.output),
    "Windows host component export requires Linux x64, MOM_AOT_BUILD_ONLY=1 and explicit roots");
  const { output, ...producerInput } = input,
    original = verifyWindowsHostComponentProducers(producerInput, environment),
    { llvm, comgr, acpp, hiprtc, sources, provenance } = original;
  freshCanonicalOutput(output, "Windows host component output", [ input.llvmOutput, path.dirname(input.comgrResult),
    acpp.output, path.dirname(input.hiprtcResult), ...Object.values(acpp.runtimeInputs).map(row => row.file) ], { checkPath: absolute });
  fs.mkdirSync(input.output, { mode: 0o700 }); fs.mkdirSync(path.join(input.output, "lib")); fs.mkdirSync(path.join(input.output, "runtime"));
  for (const group of groups) { fs.mkdirSync(path.join(input.output, "lib", group)); }
  const files = /** @type {Record<string, {sha256: string, bytes: number}>} */ ({}),
    link = /** @type {Record<string, string[]>} */ ({});
  for (const group of groups) {
    link[group] = sources[group].map(({ file, sha256, bytes }, index) => {
      const relative = archivePath(group, index, file), destination = path.join(input.output, relative);
      archiveRecord(file, sha256, bytes, group);
      copyVerifiedFile(file, destination, sha256, "Windows host component archive");
      checkBuild(fs.statSync(destination).size === bytes, "Windows host component archive changed while staging: " + file);
      files[relative] = { sha256, bytes };
      return relative;
    });
  }
  const runtimeInputs = Object.fromEntries(Object.entries(runtimeInputPaths).map(([ name, relative ]) => {
    const producer = acpp.runtimeInputs[name];
    if (!producer) { throw new Error("Windows AdaptiveCpp producer runtime input is missing: " + name); }
    return [ name, copyRuntimeInput(producer, relative, input.output, files) ];
  }));
  const manifest = { version: 3, kind: "windows-native-host-sdk", pins: componentPins, link, runtimeInputs, files, provenance,
    buildOnly: true, publicationQualified: false };
  writeJsonExclusive(path.join(input.output, "component.json"), manifest, 0o600);
  checkBuild(![ comgr, acpp, hiprtc ].some(row => fileHash(row.receiptFile) !== row.receiptSha256) &&
    !Object.values(acpp.runtimeInputs).some(row => fileHash(row.file) !== row.sha256) &&
    fileHash(llvm.receiptFile) === provenance.llvm.receiptSha256 && fileHash(llvm.admissionFile) === provenance.llvm.admissionSha256 &&
    fileHash(llvm.objectsFile) === provenance.llvm.objectProofSha256,
  "Windows host producer receipt changed during export");
  return matchWindowsHostComponent(input.output, original);
}

/** Rehash the exact bounded relative host archive closure on any build host. */
function windowsHostComponentInputs(/** @type {string} */ root) {
  checkBuild(absolute(root) && fs.realpathSync(root) === root, "Select a canonical Windows host component root");
  const manifestFile = path.join(root, "component.json"); canonicalFile(manifestFile, "component receipt");
  const { value: manifest, sha256: manifestSha256 } = readBuildJsonSnapshot(manifestFile);
  checkFields(manifest, { version: 3, kind: "windows-native-host-sdk", pins: componentPins, buildOnly: true,
    publicationQualified: false }, "Invalid Windows host component receipt");
  checkBuild(hasExactBuildFields(manifest, [ "buildOnly", "files", "kind", "link", "pins", "provenance",
    "publicationQualified", "runtimeInputs", "version" ]) && isRecord(manifest.files) &&
    hasExactBuildFields(manifest.runtimeInputs, Object.keys(runtimeInputPaths)) &&
    hasExactBuildFields(manifest.link, groups), "Invalid Windows host component receipt");
  const { provenance } = manifest, { llvm, comgr, acpp, hiprtc } = provenance || {};
  checkBuild(isUuid(llvm?.generationId?.toLowerCase?.()) &&
    [ llvm.receiptSha256, llvm.admissionSha256, llvm.objectProofSha256, comgr?.receiptSha256, comgr?.archiveSha256,
      acpp?.receiptSha256, acpp?.rocmResourceReceiptSha256, hiprtc?.receiptSha256, hiprtc?.archiveSha256 ].every(isSha256) &&
    isDeepStrictEqual(provenance, windowsHostProducerProvenance(provenance)),
  "Windows host component producer provenance is incomplete");
  const expectedFiles = /** @type {Record<string, {sha256: string, bytes: number}>} */ ({}),
    libraries = /** @type {string[]} */ ([]), runtimeInputs = /** @type {Record<string,string>} */ ({});
  let totalBytes = 0;
  for (const group of groups) {
    const rows = manifest.link[group];
    checkBuild(Array.isArray(rows) && rows.length === componentPins[group].archives, "Incomplete Windows host component " + group + " archive group");
    for (const relative of rows) {
      checkBuild(relativeMember(relative, 4096) && !relative.includes(":") && path.posix.normalize(relative) === relative,
        "Invalid Windows host component archive path");
      const proof = manifest.files[relative];
      checkBuild(relative.startsWith("lib/" + group + "/") && archiveName.test(path.basename(relative)) && !Object.hasOwn(expectedFiles, relative),
        "Invalid or duplicate Windows host component archive path");
      checkBuild(group !== "hiprtc" || relative === "lib/hiprtc/000-" + hiprtcArchiveName,
        "Windows HIPRTC component archive differs from its producer provenance");
      checkBuild(hasExactBuildFields(proof, [ "bytes", "sha256" ]) && isSha256(proof.sha256) &&
      boundedInteger(proof.bytes, 8, archiveBytesLimit) && (totalBytes += proof.bytes) <= componentBytesLimit,
      "Invalid or oversized Windows host component archive proof");
      checkBuild(group !== "hiprtc" || proof.sha256 === hiprtc.archiveSha256,
        "Windows HIPRTC component archive differs from its producer provenance");
      expectedFiles[relative] = proof; libraries.push(path.join(root, relative));
    }
  }
  for (const [ name, relative ] of Object.entries(runtimeInputPaths)) {
    const proof = manifest.runtimeInputs[name], fileProof = manifest.files[relative];
    checkBuild(proof && hasExactBuildFields(proof, [ "bytes", "path", "sha256" ]) && proof.path === relative &&
      isSha256(proof.sha256) && boundedInteger(proof.bytes, 8, archiveBytesLimit) &&
      (totalBytes += proof.bytes) <= componentBytesLimit && !Object.hasOwn(expectedFiles, relative) &&
      isDeepStrictEqual(fileProof, { sha256: proof.sha256, bytes: proof.bytes }),
    "Invalid Windows host component runtime input proof: " + name);
    expectedFiles[relative] = { sha256: proof.sha256, bytes: proof.bytes };
    runtimeInputs[name] = path.join(root, ...relative.split("/"));
    if (name === "cudartStatic") { libraries.push(runtimeInputs[name] || ""); }
  }
  checkBuild(hasExactBuildFields(manifest.files, Object.keys(expectedFiles)),
    "Windows host component file membership differs from its archive groups");
  const files = /** @type {Record<string, string>} */ ({ [manifestFile]: manifestSha256 });
  for (const [ relative, proof ] of Object.entries(expectedFiles)) {
    const file = path.join(root, relative);
    canonicalFile(file, "archive");
    checkBuild(containedPath(root, file) && fs.statSync(file).size === proof.bytes && isStaticArchive(file) && fileHash(file) === proof.sha256,
      "Windows host component archive changed: " + relative);
    files[file] = proof.sha256;
  }
  checkBuild(hasBuildDirectoryEntries(root, [ "component.json", "lib", "runtime" ]) &&
    hasBuildDirectoryEntries(path.join(root, "lib"), groups), "Unrecorded Windows host component entry");
  checkBuild(hasBuildDirectoryEntries(path.join(root, "runtime"),
    Object.values(runtimeInputPaths).map(relative => path.basename(relative))), "Unrecorded Windows host runtime input");
  for (const group of groups) {
    checkBuild(hasBuildDirectoryEntries(path.join(root, "lib", group),
      /** @type {string[]} */ (manifest.link[group]).map(name => path.basename(name))), "Unrecorded Windows host component archive");
  }
  for (const relative of [ "lib", ...groups.map(group => "lib/" + group), "runtime" ]) {
    ensureCanonicalDirectory(path.join(root, relative), "Windows host component directory");
  }
  checkBuild(fileHash(manifestFile) === manifestSha256, "Windows host component receipt changed during admission");
  return { link: { libraries }, runtimeInputs, files, provenance };
}

module.exports = { exportWindowsHostComponent, verifyWindowsHostComponentProducers, matchWindowsHostComponent,
  windowsHostComponentInputs, windowsHostComponentLlvmLayout, copyRuntimeInput };

runPositionalCli(require.main === module, 5, "Usage: native-windows-host-component.js /llvm-output /comgr/result.json /acpp/result.json /hiprtc/result.json /new/component",
  "Windows host component export failed",
  (llvmOutput, comgrResult, acppResult, hiprtcResult, output) => {
    const component = exportWindowsHostComponent({ llvmOutput, comgrResult, acppResult, hiprtcResult, output });
    console.log("[native-sdk] Exported " + component.link.libraries.length + " Windows host archives; not runtime-qualified.");
  });
