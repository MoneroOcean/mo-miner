"use strict";

// A deliberately small same-run transport for the Linux-built tools needed by the
// Windows LLVM host and GPU-factory builds. This is not a second Linux SDK admission path.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const { buildScopes, hasBuildScope, isPlainDirectory, checkBuild, hasExactBuildFields,
  sourceInputs, verifySourceInputs, handoffFile, stableHandoffSymlink, verifySameHandoffEntry,
  copyHandoffFile, writeHandoffManifest, walkHandoffTree, relativeMember, hasControlChar,
  sameIdentity, boundedInteger, boundedArray, isRecord, isSha256, isUuid, buildPathsOverlap,
  readHandoffJson } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const object = /** @type {(value: unknown) => value is any} */ (isRecord);
const { archiveName, archiveSha256, llvmReceiptNames: receiptNames, readLlvmReceiptSet,
  verifyLlvmReceiptSet } = require("./native-llvm-sdk");
const llvmBuilder = require("./build-native-llvm-sdk"), { verifyLinuxLlvmAdmission } = llvmBuilder;
const { availableDiskBytes, canonicalDirectory } = require("./native-ci-job");

const repo = path.resolve(__dirname, ".."), format = "mom-linux-llvm-tools-handoff-v1",
  acppFrontendFormat = "mom-linux-llvm-acpp-frontend-handoff-v1";
/** @typedef {{testOnlySourceArchiveName:string,testOnlySourceArchiveSha256:string}} TestArchivePolicy */
/** @typedef {{path:string,type:"file"|"symlink",target?:string,sourcePath?:string,bytes?:number,sha256?:string}} SelectionRow */
function fileRow(/** @type {string} */ path) { return { path, type: /** @type {const} */ ("file") }; }

/** @type {SelectionRow[]} */ const toolRows = [
  ...[ "bin/lld", "bin/llvm-nm", "bin/llvm-ar", "bin/llvm-readobj", "bin/llvm-objcopy",
    "bin/llvm-rc", "bin/llvm-ml", "bin/llvm-tblgen", "bin/clang-tblgen" ].map(fileRow),
  { path: "bin/lld-link", type: "symlink", target: "lld" },
  { path: "bin/llvm-lib", type: "symlink", target: "llvm-ar" }, { path: "bin/llvm-ranlib", type: "symlink", target: "llvm-ar" }
];
const frontend = { clang: "bin/clang", clangxx: "bin/clang++", resourceInclude: "lib/clang/21/include", version: "21.1.8" },
  clangExecutable = "bin/clang-21", resourcePrefix = frontend.resourceInclude + "/";
/** @type {SelectionRow[]} */ const frontendDrivers = [
  { path: frontend.clang, type: "symlink", target: "clang-21" },
  { path: frontend.clangxx, type: "symlink", target: "clang" },
  fileRow(clangExecutable)
];
const recipeFiles = [ "scripts/native-linux-llvm-tools.js", "scripts/build-native-llvm-sdk.js", "scripts/native-llvm-sdk.js",
  "scripts/native-audit.js", "scripts/build-source-inputs.js", "scripts/native-ci-job.js" ];
const maxReceiptBytes = 8 << 20, maxArchiveBytes = 2 * 1024 ** 3, maxEntries = 32,
  maxHandoffBytes = 1 << 30, outputReserveBytes = 4 * 1024 ** 3,
  maxFrontendFiles = 4096, maxFrontendBytes = 256 << 20, maxFrontendManifestBytes = 8 << 20,
  maxHeaderBytes = 16 << 20, maxToolBytes = 512 << 20;

function toolByteLimit(/** @type {string} */ name) { return name.startsWith(resourcePrefix) ? maxHeaderBytes : maxToolBytes; }

/** Production callers use the locked archive; this explicit override is only for tiny fixtures.
 * @param {TestArchivePolicy|undefined} testPolicy */
function sourceArchivePolicy(testPolicy) {
  if (testPolicy === undefined) { return { name: archiveName, sha256: archiveSha256 }; }
  checkBuild(testPolicy && hasExactBuildFields(testPolicy, [ "testOnlySourceArchiveName", "testOnlySourceArchiveSha256" ]) &&
    typeof testPolicy.testOnlySourceArchiveName === "string" && /^[A-Za-z0-9_.-]{1,128}$/.test(testPolicy.testOnlySourceArchiveName) &&
    testPolicy.testOnlySourceArchiveName !== "." && testPolicy.testOnlySourceArchiveName !== ".." &&
    isSha256(testPolicy.testOnlySourceArchiveSha256),
  "Linux LLVM test-only source archive policy is malformed");
  return { name: testPolicy.testOnlySourceArchiveName, sha256: testPolicy.testOnlySourceArchiveSha256 };
}

/** @param {string} file @param {number} maximum @param {string} label */
function stableRegular(file, maximum, label) { return handoffFile(file, maximum, label, true); }

/** @param {string} file @param {string} destination @param {string} expectedSha256 @param {number} maximum @param {string} label */
function copyPinned(file, destination, expectedSha256, maximum, label) {
  const before = stableRegular(file, maximum, label),
    copied = copyHandoffFile(file, destination, maximum, label,
      { expected: expectedSha256, mode: before.mode & 0o755, resolve: true });
  return { bytes: copied.bytes, sha256: copied.sha256, mode: copied.mode };
}

/** @param {string} root @param {number} [maximum] @param {number} [maxDepth] */
function listExactFiles(root, maximum = maxEntries, maxDepth = 2) {
  return walkHandoffTree(root, { label: "Linux LLVM tool handoff", maxDepth, maxEntries: maximum,
    checkRelative: safeMemberPath }, (_file, member) => ({ path: member })).files.map(row => row.path);
}

/** @param {string} relative */
function safeMemberPath(relative) { return relativeMember(relative, 1024) && !hasControlChar(relative); }

/** Select only the LLVM 21 clang drivers and the installed Clang resource include tree.
 * @param {Record<string, any>} snapshot @returns {SelectionRow[]} */
function acppFrontendRows(snapshot) {
  checkBuild(isRecord(snapshot), "LLVM admission omitted its frontend snapshot");
  for (const spec of frontendDrivers) {
    const row = snapshot[spec.path];
    if (!row || row.type !== spec.type || spec.type === "symlink" && row.target !== spec.target ||
        spec.type === "file" && (!boundedInteger(row.bytes, 1, maxToolBytes) || !/^[a-f0-9]{64}$/.test(row.sha256 || ""))) {
      throw new Error("LLVM 21 frontend driver differs from its admitted snapshot: " + spec.path);
    }
  }
  const selected = Object.keys(snapshot).filter(name => name.startsWith(resourcePrefix));
  if (!selected.length || selected.length > maxFrontendFiles) { throw new Error("LLVM 21 Clang resource headers are missing or exceed the member bound"); }
  let bytes = 0;
  const resources = /** @type {SelectionRow[]} */ (selected.sort().map(name => {
    const row = snapshot[name];
    checkBuild(safeMemberPath(name) && row && row.type === "file" && boundedInteger(row.bytes, 1, maxHeaderBytes) &&
      /^[a-f0-9]{64}$/.test(row.sha256 || ""),
    "LLVM 21 Clang resource tree contains an unsupported or invalid member: " + name);
    bytes += row.bytes;
    if (!Number.isSafeInteger(bytes) || bytes > maxFrontendBytes) { throw new Error("LLVM 21 Clang resource headers exceed the byte bound"); }
    return { path: name, sourcePath: name, type: "file", bytes: row.bytes, sha256: row.sha256 };
  }));
  // Callers may mutate the returned selection. Keep the locked drivers private.
  return [ ...frontendDrivers.map(row => ({ ...row })), ...resources ];
}

/** @param {string} root @param {Record<string, {bytes:number,sha256:string}>} pins @param {string} expectedArchiveSha256 */
function verifyReceiptLinks(root, pins, expectedArchiveSha256) {
  const { pins: readPins, receipts } = readLlvmReceiptSet(root, name => "receipts/" + name, maxReceiptBytes,
    "Linux LLVM handoff receipt", true);
  for (const name of receiptNames) {
    checkBuild(readPins[name]?.sha256 === pins["receipts/" + name]?.sha256, "Linux LLVM handoff receipt changed: " + name);
  }
  return verifyLlvmReceiptSet(receipts, readPins, expectedArchiveSha256,
    "Linux LLVM handoff receipts have inconsistent original admission cross-references");
}

/** @param {unknown} handoff @param {string} expectedSha256 @param {{name:string,sha256:string}} archivePolicy @param {"tools"|"acpp-frontend"} role */
function validateHandoff(handoff, expectedSha256, archivePolicy, role) {
  checkBuild(isRecord(handoff) && /^[a-f0-9]{64}$/.test(expectedSha256 || ""),
    "Linux LLVM tool handoff is malformed or lacks its external hash pin");
  const row = /** @type {any} */ (handoff), tools = role === "tools",
    expectedKeys = [ "archiveSha256", "buildOnly", "compiled", "files", "format", "publicationQualified",
      "receipts", "recipe", "runId", "sourceArchive", "version" ],
    selectedRows = (tools ? toolRows : frontendDrivers).slice(), minimum = selectedRows.length + receiptNames.length + 1;
  if (!tools) { expectedKeys.push("frontend"); }
  checkBuild(hasExactBuildFields(row, expectedKeys) && row.version === 1 && row.format === (tools ? format : acppFrontendFormat) &&
    typeof row.runId === "string" && /^[0-9a-f-]{36}$/.test(row.runId) && row.buildOnly === true && row.compiled === true &&
    row.publicationQualified === false && /^[a-f0-9]{64}$/.test(row.archiveSha256 || "") && Array.isArray(row.files) &&
    boundedInteger(row.files.length, minimum, minimum + (tools ? 0 : maxFrontendFiles)) &&
    hasExactBuildFields(row.receipts, receiptNames) && row.sourceArchive &&
    row.sourceArchive.path === archivePolicy.name && row.sourceArchive.sha256 === archivePolicy.sha256 &&
    row.sourceArchive.sha256 === row.archiveSha256 && boundedInteger(row.sourceArchive.bytes, 1, maxArchiveBytes) &&
    isRecord(row.recipe),
  "Linux LLVM tool handoff is invalid or differs from its external hash pin");
  checkBuild(role !== "acpp-frontend" || (hasExactBuildFields(row.frontend, Object.keys(frontend)) &&
    !Object.entries(frontend).some(([ key, value ]) => row.frontend[key] !== value)),
  "Linux LLVM ACPP frontend handoff has an unexpected fixed frontend role");
  const listed = new Map();
  for (const item of row.files) {
    checkBuild(item && typeof item === "object" && typeof item.path === "string" && !listed.has(item.path),
      "Linux LLVM handoff has a duplicate or malformed payload member");
    listed.set(item.path, item);
    if (role === "acpp-frontend" && item.path.startsWith(resourcePrefix)) {
      if (!safeMemberPath(item.path) || item.type !== "file") { throw new Error("Linux LLVM frontend resource member is unsafe or unsupported"); }
      selectedRows.push(fileRow(item.path));
    }
  }
  return { row, selectedRows, listed };
}

/** @param {string} bundleRoot @param {{handoffSha256:string}} expectation
 * @param {TestArchivePolicy} [testPolicy]
 * @returns {{toolRoot:string,lldLink:string,llvmNm:string,sourceArchive:string,files:Record<string, any>}} */
function linuxLlvmToolHandoffInputs(bundleRoot, expectation, testPolicy) {
  return /** @type {{toolRoot:string,lldLink:string,llvmNm:string,sourceArchive:string,files:Record<string, any>}} */ (
    linuxLlvmHandoffInputs(bundleRoot, expectation, testPolicy, "tools"));
}

/** Admit the separately selected LLVM 21 Clang frontend/resource-header role.
 * @param {string} bundleRoot @param {{handoffSha256:string}} expectation
 * @param {TestArchivePolicy} [testPolicy]
 * @returns {{clang:string,clangxx:string,resourceInclude:string,sourceArchive:string,files:Record<string, any>}} */
function linuxLlvmAcppFrontendInputs(bundleRoot, expectation, testPolicy) {
  return /** @type {{clang:string,clangxx:string,resourceInclude:string,sourceArchive:string,files:Record<string, any>}} */ (
    linuxLlvmHandoffInputs(bundleRoot, expectation, testPolicy, "acpp-frontend"));
}

/** @param {string} bundleRoot @param {{handoffSha256:string}} expectation
 * @param {TestArchivePolicy|undefined} testPolicy @param {"tools"|"acpp-frontend"} role */
function linuxLlvmHandoffInputs(bundleRoot, expectation, testPolicy, role) {
  const root = canonicalDirectory(bundleRoot, "Linux LLVM tool handoff root");
  const archivePolicy = sourceArchivePolicy(testPolicy);
  const handoffPath = path.join(root, "handoff.json"), manifestLimit = role === "tools" ? 1 << 20 : maxFrontendManifestBytes,
    { value: handoff, pin } = readHandoffJson(handoffPath, manifestLimit, "Linux LLVM tool handoff receipt", true),
    { row: validated, selectedRows, listed } = validateHandoff(handoff, expectation.handoffSha256, archivePolicy, role);
  checkBuild(pin.sha256 === expectation.handoffSha256, "Linux LLVM tool handoff differs from its external hash pin");
  verifySourceInputs(validated.recipe, sourceInputs(repo, [], recipeFiles), "Linux LLVM tool handoff recipe");
  const expectedFiles = new Map(selectedRows.map(row => [ row.path, row ]));
  expectedFiles.set(archivePolicy.name, fileRow(archivePolicy.name));
  for (const name of receiptNames) { expectedFiles.set("receipts/" + name, fileRow("receipts/" + name)); }
  for (const [ name, item ] of listed) {
    checkBuild(expectedFiles.has(name) && [ "file", "symlink" ].includes(item.type) &&
      (item.type !== "file" || (hasExactBuildFields(item, [ "bytes", "mode", "path", "sha256", "type" ]) &&
        Number.isSafeInteger(item.bytes) && item.bytes >= 1 && boundedInteger(item.mode, 0, 0o777) &&
        /^[a-f0-9]{64}$/.test(item.sha256 || ""))) &&
      (item.type !== "symlink" || (hasExactBuildFields(item, [ "path", "target", "type" ]) && typeof item.target === "string")),
    "Linux LLVM handoff lists an unexpected payload path");
  }
  const memberLimit = role === "tools" ? maxEntries : maxFrontendFiles + frontendDrivers.length + receiptNames.length + 3,
    maxDepth = role === "tools" ? 2 : 10, expectedMembers = [ ...expectedFiles.keys(), "handoff.json" ].sort().join("\0");
  checkBuild(listed.size === expectedFiles.size && listExactFiles(root, memberLimit, maxDepth).join("\0") === expectedMembers,
    "Linux LLVM handoff has missing or extra payload members");
  const pins = Object.fromEntries(listed);
  for (const spec of expectedFiles.values()) {
    const pin = pins[spec.path], file = path.join(root, spec.path);
    if (spec.type === "symlink") {
      checkBuild(pin && pin.type === "symlink" && pin.target === spec.target && fs.lstatSync(file).isSymbolicLink() === true && fs.readlinkSync(file) === spec.target,
        "Linux LLVM handoff alias differs from the locked relative target");
      continue;
    }
    const maximum = spec.path === archivePolicy.name ? maxArchiveBytes : spec.path.startsWith("receipts/") ? maxReceiptBytes : toolByteLimit(spec.path),
      actual = stableRegular(file, maximum, "Linux LLVM handoff file " + spec.path);
    if (!pin || pin.type !== "file" || pin.bytes !== actual.bytes || pin.sha256 !== actual.sha256 || pin.mode !== actual.mode ||
        spec.path === clangExecutable && (actual.mode & 0o111) === 0) {
      throw new Error("Linux LLVM handoff file differs from its external manifest: " + spec.path);
    }
  }
  for (const name of receiptNames) {
    const member = "receipts/" + name;
    checkBuild(validated.receipts[name]?.path === member && validated.receipts[name]?.sha256 === pins[member].sha256,
      "Linux LLVM original receipt pin is malformed: " + name);
  }
  const parsed = verifyReceiptLinks(root, pins, archivePolicy.sha256);
  checkBuild(parsed.runId === validated.runId && parsed.archiveSha256 === validated.archiveSha256,
    "Linux LLVM handoff identity differs from its admitted original receipts");
  const admittedTools = parsed.sdk.snapshot?.files;
  checkBuild(isRecord(admittedTools), "Linux LLVM admission receipt omitted the selected tool snapshot");
  /** @type {SelectionRow[]} */ const receiptRows = role === "tools" ? toolRows : acppFrontendRows(admittedTools);
  checkBuild(receiptRows.map(row => row.path).sort().join("\0") === selectedRows.map(row => row.path).sort().join("\0"),
    "Linux LLVM ACPP frontend selection differs from its original admitted snapshot");
  for (const selected of receiptRows) {
    const sourcePath = selected.sourcePath || selected.path,
      pin = pins[selected.path], admitted = admittedTools[sourcePath];
    checkBuild(admitted && admitted.type === selected.type &&
      (selected.type !== "file" || (admitted.bytes === pin.bytes && admitted.sha256 === pin.sha256)) &&
      (selected.type !== "symlink" || (admitted.target === selected.target && pin.target === selected.target)),
    "Linux LLVM handoff member differs from the original admitted SDK snapshot: " + sourcePath);
  }
  const sourceArchive = path.join(root, archivePolicy.name), archive = stableRegular(sourceArchive, maxArchiveBytes, "Locked LLVM source archive");
  if (archive.sha256 !== archivePolicy.sha256 || archive.bytes !== validated.sourceArchive.bytes) { throw new Error("Linux LLVM locked source archive bytes differ"); }
  verifySourceInputs(validated.recipe, sourceInputs(repo, [], recipeFiles), "Linux LLVM tool handoff recipe");
  checkBuild(stableRegular(handoffPath, manifestLimit, "Linux LLVM tool handoff receipt").sha256 === expectation.handoffSha256 &&
    listExactFiles(root, memberLimit, maxDepth).join("\0") === expectedMembers,
  "Linux LLVM tool handoff changed during admission");
  return role === "tools" ? { toolRoot: path.join(root, "bin"), lldLink: path.join(root, "bin/lld-link"), llvmNm: path.join(root, "bin/llvm-nm"),
    sourceArchive, files: pins } : { clang: path.join(root, frontend.clang), clangxx: path.join(root, frontend.clangxx),
    resourceInclude: path.join(root, frontend.resourceInclude), sourceArchive, files: pins };
}

/** Export only the locked tool closure after full public Linux SDK admission.
 * @param {string} admittedSdkRoot @param {string} outputRoot
 * @param {(root:string)=>Record<string, any>} [reader] Internal fixture seam; public CLI uses the full verifier.
 * @param {TestArchivePolicy} [testPolicy] Tiny-fixture-only source archive pin. */
function exportLinuxLlvmTools(admittedSdkRoot, outputRoot, reader = verifyLinuxLlvmAdmission, testPolicy) {
  return exportLinuxLlvmRole(admittedSdkRoot, outputRoot, reader, testPolicy, "tools");
}

/** Export the LLVM 21 Clang frontend and only its resource headers for the ACPP plugin build.
 * @param {string} admittedSdkRoot @param {string} outputRoot
 * @param {(root:string)=>Record<string, any>} [reader] Internal fixture seam; public callers use the full verifier.
 * @param {TestArchivePolicy} [testPolicy] */
function exportLinuxLlvmAcppFrontend(admittedSdkRoot, outputRoot, reader = verifyLinuxLlvmAdmission, testPolicy) {
  return exportLinuxLlvmRole(admittedSdkRoot, outputRoot, reader, testPolicy, "acpp-frontend");
}

/** @param {string} admittedSdkRoot @param {string} outputRoot
 * @param {(root:string)=>Record<string, any>} reader @param {TestArchivePolicy|undefined} testPolicy
 * @param {"tools"|"acpp-frontend"} role */
function exportLinuxLlvmRole(admittedSdkRoot, outputRoot, reader, testPolicy, role) {
  const sdk = canonicalDirectory(admittedSdkRoot, "Admitted Linux LLVM SDK root");
  const archivePolicy = sourceArchivePolicy(testPolicy);
  const admitted = reader(sdk), result = /** @type {any} */ (admitted);
  if (!result || result.role !== "linux-llvm21-source-sdk" || result.stage !== "audited" ||
      !hasBuildScope(result, buildScopes.compiled) || result.sdk?.path !== path.join(sdk, "sdk") ||
      result.archiveSha256 !== archivePolicy.sha256) { throw new Error("Linux LLVM tool export requires the full public SDK admission receipt"); }
  const outputParent = path.dirname(outputRoot);
  canonicalDirectory(outputParent, "Linux LLVM tool handoff parent");
  checkBuild(path.isAbsolute(outputRoot) && path.resolve(outputRoot) === outputRoot && !fs.existsSync(outputRoot),
    "Linux LLVM tool handoff requires a fresh canonical output root");
  if (buildPathsOverlap(sdk, outputRoot)) { throw new Error("Linux LLVM tool handoff output must be separate from its admitted source SDK"); }
  const sdkRoot = path.join(sdk, "sdk");
  checkBuild(result.plan?.output === sdk && result.plan?.prefix === sdkRoot && fs.realpathSync(sdkRoot) === sdkRoot,
    "Linux LLVM admission root does not match its recorded SDK paths");
  const recipe = sourceInputs(repo, [], recipeFiles), snapshot = result.sdk.snapshot?.files;
  checkBuild(isRecord(snapshot), "Linux LLVM admission omitted its SDK inventory");
  /** @type {SelectionRow[]} */ const selectedRows = role === "tools" ? toolRows : acppFrontendRows(snapshot);
  if (role === "acpp-frontend") {
    const includeRoot = path.join(sdkRoot, frontend.resourceInclude), stat = fs.lstatSync(includeRoot);
    checkBuild(isPlainDirectory(stat) && fs.realpathSync(includeRoot) === includeRoot,
      "LLVM 21 Clang resource include root is not a canonical directory");
    const expectedResources = selectedRows.filter(row => typeof row.sourcePath === "string")
        .map(row => /** @type {string} */ (row.sourcePath).slice(resourcePrefix.length)).sort(),
      actualResources = listExactFiles(includeRoot, maxFrontendFiles, 10);
    checkBuild(expectedResources.join("\0") === actualResources.join("\0"),
      "LLVM 21 Clang resource include tree differs from its admitted snapshot");
  }
  /** @type {Map<string, {file:string,row?:ReturnType<typeof stableRegular>,target?:string,identity?:ReturnType<typeof stableHandoffSymlink>["identity"]}>} */
  const sources = new Map();
  for (const spec of selectedRows) {
    const inputRelative = spec.sourcePath || spec.path, input = path.join(sdkRoot, inputRelative), row = snapshot[inputRelative];
    checkBuild(row && row.type === spec.type && (spec.type !== "symlink" || row.target === spec.target),
      "Linux LLVM admitted tool inventory differs from its explicit handoff selector: " + inputRelative);
    if (spec.type === "file") {
      const pin = stableRegular(input, toolByteLimit(inputRelative), "Admitted LLVM tool " + inputRelative);
      checkBuild(pin.bytes === row.bytes && pin.sha256 === row.sha256 && (spec.path !== clangExecutable || (pin.mode & 0o111) !== 0),
        "Admitted LLVM tool bytes or executable mode differ from the public SDK snapshot");
      sources.set(spec.path, { file: input, row: pin });
    } else {
      if (!spec.target) { throw new Error("Selected Linux LLVM alias lacks a locked target"); }
      sources.set(spec.path, { file: path.join(sdkRoot, spec.path),
        ...stableHandoffSymlink(sdkRoot, path.join(sdkRoot, spec.path), "Admitted LLVM tool alias " + spec.path, spec.target) });
    }
  }
  const archivePath = path.join(sdk, archivePolicy.name), archivePin = stableRegular(archivePath, maxArchiveBytes, "Admitted LLVM source archive");
  if (archivePin.sha256 !== archivePolicy.sha256) { throw new Error("Admitted LLVM source archive differs from its locked digest"); }
  const inputReceipts = /** @type {Record<string, ReturnType<typeof stableRegular> & {file:string}>} */ (Object.fromEntries(receiptNames.map(name => {
    const file = path.join(sdk, name);
    return [ name, { file, ...stableRegular(file, maxReceiptBytes, "Admitted LLVM receipt " + name) }];
  })));
  const totalBytes = [ ...sources.values() ].reduce((sum, source) => sum + (source.row?.bytes || Buffer.byteLength(source.target || "")), archivePin.bytes) +
    Object.values(inputReceipts).reduce((sum, receipt) => sum + receipt.bytes, 0);
  const requiredBytes = 2 * totalBytes + outputReserveBytes;
  checkBuild(boundedInteger(totalBytes, 1, maxHandoffBytes) && Number.isSafeInteger(requiredBytes) &&
    !(availableDiskBytes(outputParent) < requiredBytes),
  "Linux LLVM tool handoff payload exceeds its bound or lacks output/pack space reserve");
  fs.mkdirSync(outputRoot, { mode: 0o700 });
  for (const spec of selectedRows) { fs.mkdirSync(path.dirname(path.join(outputRoot, spec.path)), { recursive: true, mode: 0o700 }); }
  fs.mkdirSync(path.join(outputRoot, "receipts"), { mode: 0o700 });
  /** @type {Array<{path:string,type:"file",bytes:number,sha256:string,mode:number}|{path:string,type:"symlink",target:string}>} */
  const files = [];
  for (const spec of selectedRows) {
    const source = sources.get(spec.path), destination = path.join(outputRoot, spec.path);
    if (!source) { throw new Error("Selected Linux LLVM tool disappeared from the admitted snapshot"); }
    if (spec.type === "file") {
      if (!source.row) { throw new Error("Selected Linux LLVM executable has no regular-file pin"); }
      const copied = copyPinned(source.file, destination, source.row.sha256, toolByteLimit(spec.sourcePath || spec.path), "LLVM tool " + spec.path);
      if (copied.bytes !== source.row.bytes) { throw new Error("LLVM tool changed size while exporting"); }
      files.push({ path: spec.path, type: "file", ...copied });
    } else {
      if (!source.target) { throw new Error("Selected Linux LLVM alias has no pinned target"); }
      fs.symlinkSync(source.target, destination);
      if (fs.readlinkSync(destination) !== source.target) { throw new Error("LLVM tool alias changed during export"); }
      files.push({ path: spec.path, type: "symlink", target: source.target });
    }
  }
  const archiveCopy = path.join(outputRoot, archivePolicy.name), archive = copyPinned(archivePath, archiveCopy, archivePolicy.sha256, maxArchiveBytes, "Locked LLVM source archive");
  files.push({ path: archivePolicy.name, type: "file", ...archive });
  for (const name of receiptNames) {
    const input = inputReceipts[name];
    if (!input) { throw new Error("Admitted LLVM handoff receipt disappeared"); }
    const receiptCopy = path.join(outputRoot, "receipts", name), copied = copyPinned(input.file, receiptCopy,
      input.sha256, maxReceiptBytes, "Original LLVM receipt " + name);
    files.push({ path: "receipts/" + name, type: "file", ...copied });
  }
  for (const [ name, source ] of sources) {
    if (source.row) { verifySameHandoffEntry(source.file, source.row, "LLVM tool " + name); } else {
      if (!source.identity || !source.target) { throw new Error("Selected Linux LLVM alias lacks a stable input pin"); }
      verifySameHandoffEntry(source.file, { identity: source.identity, target: source.target }, "LLVM tool alias " + name);
    }
  }
  verifySameHandoffEntry(archivePath, archivePin, "Admitted LLVM source archive");
  for (const [ name, input ] of Object.entries(inputReceipts)) { verifySameHandoffEntry(input.file, input, "Admitted LLVM receipt " + name); }
  verifySourceInputs(recipe, sourceInputs(repo, [], recipeFiles), "Linux LLVM tool handoff recipe");
  const handoff = { version: 1, format: role === "tools" ? format : acppFrontendFormat, runId: result.runId, buildOnly: true, compiled: true,
    publicationQualified: false, archiveSha256: archivePolicy.sha256,
    sourceArchive: { path: archivePolicy.name, bytes: archive.bytes, sha256: archive.sha256 },
    receipts: Object.fromEntries(receiptNames.map(name => [ name, { path: "receipts/" + name, sha256: inputReceipts[name]?.sha256 }])),
    files: files.sort((a, b) => a.path.localeCompare(b.path)), recipe,
    ...(role === "acpp-frontend" ? { frontend } : {}) };
  const { handoffPath, handoffSha256 } = writeHandoffManifest(outputRoot, handoff,
    role === "tools" ? 1 << 20 : maxFrontendManifestBytes, "Linux LLVM handoff manifest", true);
  return { handoffPath, handoffSha256, fileCount: files.length };
}

const sdkHandoffFormat = "mom-linux-llvm-sdk-handoff-v1", sdkHandoffRole = "linux-llvm21-installed-sdk",
  sdkFileOptions = Object.freeze({ allowEmpty: true, modeMask: 0o7022 }),
  maxFiles = 10000, maxDepth = 32, maxMemberBytes = 512 << 20, maxSdkBytes = 2 * 1024 ** 3,
  maxManifestBytes = 16 << 20, reserveBytes = 2 * 1024 ** 3;

/** @param {unknown} name @returns {name is string} */
function safeRelative(name) { return relativeMember(name, 2048) && !hasControlChar(name); }

function stableSdkRegular(/** @type {string} */ file, /** @type {number} */ maximum, /** @type {string} */ label) {
  return handoffFile(file, maximum, label, sdkFileOptions);
}

function stableJson(/** @type {string} */ file, /** @type {number} */ maximum, /** @type {string} */ label) {
  return readHandoffJson(file, maximum, label, sdkFileOptions);
}

function inventorySdk(/** @type {string} */ root) {
  const identities = new Map();
  let bytes = 0;
  const inventory = walkHandoffTree(root, { label: "Linux LLVM SDK handoff tree", maxDepth, maxEntries: maxFiles * 2,
    maxFiles, checkRelative: safeRelative }, (file, member, type, count) => {
    const pin = type === "symlink" ? stableHandoffSymlink(root, file, "LLVM SDK alias " + member) :
      stableSdkRegular(file, maxMemberBytes, "LLVM SDK file " + member);
    identities.set(member, pin);
    bytes += "target" in pin ? Buffer.byteLength(pin.target) : pin.bytes;
    if (!Number.isSafeInteger(bytes) || bytes > maxSdkBytes || count > maxFiles) {
      throw new Error("Linux LLVM SDK handoff exceeds its inventory or byte bound");
    }
    return "target" in pin ? { path: member, type: /** @type {const} */ ("symlink"), target: pin.target } :
      { path: member, type: /** @type {const} */ ("file"), bytes: pin.bytes, sha256: pin.sha256, mode: pin.mode };
  });
  return { ...inventory, bytes, identities };
}

function bundleInventory(/** @type {string} */ root) {
  const limit = maxFiles + receiptNames.length + 1;
  return walkHandoffTree(root, { label: "Linux LLVM SDK bundle", maxDepth, maxEntries: limit * 2 + 64,
    maxFiles: limit, checkRelative: safeRelative }, (file, member, type) => {
    if (type === "symlink") { stableHandoffSymlink(root, file, "Bundle alias " + member); }
    return { path: member, type };
  });
}

/** @param {string} output @param {any} receipts @param {Record<string, {sha256:string}>} pins
 * @param {{resultSha256:string,runId:string}} identity */
function verifyOriginalReceiptChain(output, receipts, pins, identity) {
  const result = verifyLlvmReceiptSet(receipts, pins, archiveSha256,
      "Linux LLVM installed-SDK handoff has inconsistent original receipt links"),
    configured = receipts["configured.json"], plan = result.plan, sdk = result.sdk, snapshot = sdk?.snapshot,
    inputArchive = object(result.sourceInputs) ? result.sourceInputs[plan?.archive] : undefined;
  ensure(plan && sdk && snapshot && object(snapshot.files) &&
    result.runId === identity.runId && plan.output === output && plan.prefix === path.join(output, "sdk") &&
    path.basename(plan.archive || "") === archiveName &&
    [ plan.output, plan.prefix, plan.source, plan.build, plan.archive ].every(value =>
      typeof value === "string" && path.isAbsolute(value) && path.normalize(value) === value) &&
    plan.source !== plan.build && isDeepStrictEqual(configured.toolIdentity, result.toolIdentity) &&
    inputArchive === archiveSha256 && Number.isSafeInteger(sdk.files) && sdk.files === Object.keys(snapshot.files).length &&
    Number.isSafeInteger(sdk.bytes) && sdk.bytes === snapshot.bytes && Number.isSafeInteger(result.archives) && result.archives >= 1,
  "Linux LLVM installed-SDK handoff has inconsistent original receipt links");
  ensure(pins["result.json"]?.sha256 === identity.resultSha256,
    "Linux LLVM result receipt differs from its handoff identity");
  return { result, snapshot };
}

/** @param {string} admittedOutput @param {string} outputRoot
 * @param {(output:string)=>any} [reader] Internal small-fixture seam; production uses full public admission. */
function exportLinuxLlvmSdk(admittedOutput, outputRoot, reader = llvmBuilder.verifyLinuxLlvmAdmission) {
  const sourceOutput = canonicalDirectory(admittedOutput, "Admitted Linux LLVM output"),
    sourceSdk = path.join(sourceOutput, "sdk"), outputParent = canonicalDirectory(path.dirname(outputRoot), "Linux LLVM SDK handoff parent");
  ensure(path.isAbsolute(outputRoot) && path.resolve(outputRoot) === outputRoot && !fs.existsSync(outputRoot) &&
    !buildPathsOverlap(sourceOutput, outputRoot), "Linux LLVM installed-SDK handoff requires a fresh disjoint output");
  const admitted = reader(sourceOutput),
    { pins: receiptPins, receipts } = readLlvmReceiptSet(sourceOutput, name => name, maxReceiptBytes, "Original LLVM", sdkFileOptions),
    result = receipts["result.json"], resultSha256 = receiptPins["result.json"]?.sha256 || "";
  if (!isDeepStrictEqual(admitted, result)) { throw new Error("Full public LLVM admission result changed before handoff"); }
  const { snapshot } = verifyOriginalReceiptChain(sourceOutput, receipts, receiptPins,
    { resultSha256, runId: result.runId });
  ensure(result.sdk.path === sourceSdk && fs.realpathSync(sourceSdk) === sourceSdk,
    "Full public LLVM admission does not identify its canonical installed SDK prefix");
  const { identities, ...inventory } = inventorySdk(sourceSdk);
  verifySnapshot(snapshot, inventory.files, inventory.bytes, result.sdk);
  const receiptTotal = Object.values(receiptPins).reduce((sum, row) => sum + row.bytes, 0),
    totalBytes = inventory.bytes + receiptTotal, requiredBytes = 3 * totalBytes + reserveBytes;
  ensure(Number.isSafeInteger(totalBytes) && totalBytes <= maxSdkBytes + receiptNames.length * maxReceiptBytes &&
    Number.isSafeInteger(requiredBytes) && !(availableDiskBytes(outputParent) < requiredBytes),
  "Linux LLVM installed-SDK handoff exceeds its payload or disk-space bound");
  const recipe = sourceInputs(repo, [], recipeFiles), outputSdk = path.join(outputRoot, "sdk");
  fs.mkdirSync(outputRoot, { mode: 0o700 }); fs.mkdirSync(outputSdk, { mode: 0o700 });
  for (const directory of inventory.directories) {
    fs.mkdirSync(path.join(outputSdk, ...directory.split("/")), { recursive: true, mode: 0o700 });
  }
  for (const row of inventory.files) {
    if (row.type === "file") {
      if (!identities.get(row.path)) { throw new Error("LLVM SDK file disappeared from the stable inventory"); }
      copyHandoffFile(path.join(sourceSdk, ...row.path.split("/")), path.join(outputSdk, ...row.path.split("/")),
        maxMemberBytes, "LLVM SDK file " + row.path, { ...sdkFileOptions, expected: row.sha256, mode: row.mode });
    }
  }
  for (const row of inventory.files) {
    if (row.type === "symlink") {
      const destination = path.join(outputSdk, ...row.path.split("/"));
      fs.mkdirSync(path.dirname(destination), { recursive: true, mode: 0o700 });
      fs.symlinkSync(row.target, destination);
    }
  }
  for (const row of inventory.files) {
    const source = path.join(sourceSdk, ...row.path.split("/")), pin = identities.get(row.path);
    if (!pin) { throw new Error("LLVM SDK member disappeared from the stable inventory"); }
    if (row.type === "symlink") {
      ensure(stableHandoffSymlink(outputSdk, path.join(outputSdk, ...row.path.split("/")),
        "Copied LLVM SDK alias " + row.path).target === row.target, "Copied LLVM SDK alias changed: " + row.path);
    }
    verifySameHandoffEntry(source, pin, "LLVM SDK member " + row.path, row.type === "symlink" ? sourceSdk : undefined);
  }
  for (const name of receiptNames) {
    const pin = receiptPins[name];
    if (!pin) { throw new Error("Original LLVM receipt disappeared"); }
    copyHandoffFile(pin.file, path.join(outputRoot, name), maxReceiptBytes, "Original LLVM receipt " + name,
      { ...sdkFileOptions, expected: pin.sha256, mode: pin.mode });
  }
  function recheckSdk(/** @type {string} */ root, /** @type {string} */ message) {
    const { files, directories, bytes } = inventorySdk(root);
    verifySnapshot(snapshot, files, bytes, result.sdk);
    ensure(isDeepStrictEqual({ files, directories, bytes }, inventory), message);
  }
  recheckSdk(sourceSdk, "Original LLVM SDK changed during handoff production");
  recheckSdk(outputSdk, "Copied LLVM SDK changed before handoff finalization");
  for (const name of receiptNames) {
    const pin = receiptPins[name], copied = stableSdkRegular(path.join(outputRoot, name), maxReceiptBytes, "Final LLVM receipt " + name);
    ensure(pin && copied.sha256 === pin.sha256 && copied.bytes === pin.bytes && copied.mode === pin.mode,
      "Copied LLVM receipt changed before handoff finalization: " + name);
  }
  verifySourceInputs(recipe, sourceInputs(repo, [], recipeFiles), "Linux LLVM SDK handoff recipe");
  const handoff = { version: 1, format: sdkHandoffFormat, role: sdkHandoffRole, runId: result.runId,
    ...buildScopes.compiled,
    original: { output: result.plan.output, prefix: result.plan.prefix, resultSha256 },
    sourceArchive: { name: archiveName, sha256: archiveSha256, bundled: false },
    sdk: { root: "sdk", files: inventory.files.length, bytes: inventory.bytes, directories: inventory.directories },
    receipts: Object.fromEntries(receiptNames.map(name => [ name, { path: name,
      bytes: receiptPins[name]?.bytes, sha256: receiptPins[name]?.sha256, mode: receiptPins[name]?.mode }])),
    files: inventory.files, recipe };
  const { handoffPath, handoffSha256 } = writeHandoffManifest(outputRoot, handoff, maxManifestBytes,
    "Linux LLVM SDK handoff manifest", sdkFileOptions);
  verifyBundle(outputRoot, handoff, "Produced Linux LLVM SDK handoff inventory differs from its manifest");
  return { handoffPath, handoffSha256, fileCount: inventory.files.length, bytes: inventory.bytes };
}

/** @param {unknown} snapshot @param {any[]} files @param {number} bytes @param {any} sdk */
function verifySnapshot(snapshot, files, bytes, sdk) {
  ensure(object(snapshot) && object(snapshot.files) && Object.keys(snapshot.files).length === files.length &&
    Number.isSafeInteger(snapshot.bytes) && snapshot.bytes === bytes && sdk.files === files.length && sdk.bytes === bytes,
  "LLVM installed SDK inventory differs from its admitted receipt");
  for (const row of files) {
    const expected = snapshot.files[row.path];
    if (!expected || row.type === "file" && (!hasExactBuildFields(expected, [ "bytes", "sha256", "type" ]) || expected.type !== "file" ||
        expected.bytes !== row.bytes || expected.sha256 !== row.sha256) ||
        row.type === "symlink" && (!hasExactBuildFields(expected, [ "target", "type" ]) || expected.type !== "symlink" || expected.target !== row.target)) {
      throw new Error("LLVM installed SDK member differs from its admitted receipt: " + row.path);
    }
  }
  ensure(!Object.keys(snapshot.files).some(name => !files.some(row => row.path === name)),
    "LLVM installed SDK receipt lists a missing member");
}

/** @param {string} root @param {any} handoff @param {string} message */
function verifyBundle(root, handoff, message) {
  const bundle = bundleInventory(root);
  const files = [ ...handoff.files.map((/** @type {any} */ row) => ({ path: "sdk/" + row.path, type: row.type })),
    ...receiptNames.map(name => ({ path: name, type: "file" })), { path: "handoff.json", type: "file" }]
    .sort((left, right) => left.path < right.path ? -1 : left.path > right.path ? 1 : 0);
  const directories = new Set([ "sdk" ]);
  for (const directory of handoff.sdk.directories) { directories.add("sdk/" + directory); }
  for (const row of handoff.files) {
    const parts = row.path.split("/");
    for (let index = 1; index < parts.length; index++) { directories.add("sdk/" + parts.slice(0, index).join("/")); }
  }
  ensure(isDeepStrictEqual(bundle.files, files) && bundle.directories.join("\0") === [ ...directories ].sort().join("\0"), message);
  return bundle;
}

/** @param {string} bundleRoot @param {{handoffSha256:string}} expectation */
function linuxLlvmSdkHandoffInputs(bundleRoot, expectation) {
  const root = canonicalDirectory(bundleRoot, "Linux LLVM SDK handoff root");
  ensure(object(expectation) && isSha256(expectation["handoffSha256"]),
    "Linux LLVM SDK handoff requires its external manifest pin");
  const manifestPath = path.join(root, "handoff.json"), manifestPin = stableJson(manifestPath, maxManifestBytes, "Linux LLVM SDK handoff manifest"),
    handoff = manifestPin.value;
  ensure(hasExactBuildFields(handoff, [ "version", "format", "role", "runId", "buildOnly", "compiled", "executed", "publicationQualified",
    "original", "sourceArchive", "sdk", "receipts", "files", "recipe" ]) && handoff.version === 1 && handoff.format === sdkHandoffFormat &&
    handoff.role === sdkHandoffRole &&
    hasBuildScope(handoff, buildScopes.compiled) && manifestPin.pin.sha256 === expectation.handoffSha256 &&
    isUuid(handoff.runId) &&
    hasExactBuildFields(handoff.original, [ "output", "prefix", "resultSha256" ]) &&
    [ handoff.original.output, handoff.original.prefix ].every(value => typeof value === "string" && path.isAbsolute(value) && path.normalize(value) === value) &&
    handoff.original.prefix === path.join(handoff.original.output, "sdk") && isSha256(handoff.original.resultSha256) &&
    hasExactBuildFields(handoff.sourceArchive, [ "name", "sha256", "bundled" ]) && handoff.sourceArchive.name === archiveName &&
    handoff.sourceArchive.sha256 === archiveSha256 && handoff.sourceArchive.bundled === false &&
    hasExactBuildFields(handoff.sdk, [ "root", "files", "bytes", "directories" ]) && handoff.sdk.root === "sdk" &&
    boundedInteger(handoff.sdk.files, 1, maxFiles) && boundedInteger(handoff.sdk.bytes, 1, maxSdkBytes) &&
    hasExactBuildFields(handoff.receipts, receiptNames) && Array.isArray(handoff.files) && handoff.files.length === handoff.sdk.files &&
    object(handoff.recipe),
  "Linux LLVM SDK handoff manifest is invalid or belongs to another run");
  verifySourceInputs(handoff.recipe, sourceInputs(repo, [], recipeFiles), "Linux LLVM SDK handoff recipe");
  const { files, bytes } = validateFileRows(handoff.files);
  const sdkDirectories = validateDirectoryRows(handoff.sdk.directories, files);
  if (bytes !== handoff.sdk.bytes) { throw new Error("Linux LLVM SDK handoff byte count differs from its manifest"); }
  const { pins: receiptPins, receipts } = readLlvmReceiptSet(root, name => name, maxReceiptBytes, "LLVM handoff receipt", sdkFileOptions);
  for (const name of receiptNames) {
    const row = handoff.receipts[name], pin = receiptPins[name];
    ensure(hasExactBuildFields(row, [ "path", "bytes", "sha256", "mode" ]) && row.path === name &&
      boundedInteger(row.bytes, 1, maxReceiptBytes) && isSha256(row.sha256) &&
      Number.isSafeInteger(row.mode) && (row.mode & 0o7022) === 0,
    "Linux LLVM SDK handoff receipt pin is malformed: " + name);
    ensure(pin && pin.bytes === row.bytes && pin.sha256 === row.sha256 && pin.mode === row.mode,
      "Original LLVM receipt differs from its external handoff pin: " + name);
  }
  const { snapshot } = verifyOriginalReceiptChain(handoff.original.output, receipts, receiptPins,
    { resultSha256: receiptPins["result.json"]?.sha256 || "", runId: handoff.runId });
  ensure(receiptPins["result.json"]?.sha256 === handoff.original.resultSha256,
    "Original LLVM result receipt differs from the handoff identity");
  const sdkRoot = path.join(root, handoff.sdk.root), inventory = inventorySdk(sdkRoot);
  verifySnapshot(snapshot, inventory.files, inventory.bytes, handoff.sdk);
  ensure(isDeepStrictEqual(inventory.files, handoff.files) &&
    inventory.directories.join("\0") === sdkDirectories.join("\0"),
  "LLVM SDK package files differ from the externally pinned manifest");
  const bundle = verifyBundle(root, handoff, "Linux LLVM SDK handoff bundle has missing or extra members");
  const finalSdk = inventorySdk(sdkRoot);
  // Reading the files can update atime. Compare mutation-sensitive fields on the same member set.
  ensure(isDeepStrictEqual(finalSdk.files, inventory.files) && !finalSdk.files.some(({ path }) =>
    !sameIdentity(finalSdk.identities.get(path).identity, inventory.identities.get(path).identity)) &&
    finalSdk.directories.join("\0") === inventory.directories.join("\0") && !receiptNames.some(name => {
    const pin = stableSdkRegular(path.join(root, name), maxReceiptBytes, "Final LLVM handoff receipt " + name),
      expected = receiptPins[name];
    return !expected || pin.sha256 !== expected.sha256 || pin.bytes !== expected.bytes || pin.mode !== expected.mode ||
        !sameIdentity(fs.lstatSync(path.join(root, name), { bigint: true }), expected.identity);
  }) &&
    stableJson(manifestPath, maxManifestBytes, "Linux LLVM SDK handoff manifest").pin.sha256 === expectation.handoffSha256 &&
    isDeepStrictEqual(bundleInventory(root), bundle),
  "Linux LLVM SDK handoff changed during admission");
  return { sdkRoot, files: Object.fromEntries(files), runId: handoff.runId,
    resultSha256: handoff.original.resultSha256, handoffSha256: expectation.handoffSha256,
    sourceArchiveSha256: archiveSha256 };
}

/** @param {unknown} rows @returns {{files:Map<string, any>,bytes:number}} */
function validateFileRows(rows) {
  if (!boundedArray(rows, 1, maxFiles)) { throw new Error("Linux LLVM SDK handoff file list is outside its bound"); }
  const files = new Map();
  let bytes = 0;
  for (const row of rows) {
    if (!object(row) || !safeRelative(row.path) || files.has(row.path)) { throw new Error("Linux LLVM SDK handoff contains a duplicate or unsafe file path"); }
    if (row.type === "file" && hasExactBuildFields(row, [ "path", "type", "bytes", "sha256", "mode" ]) &&
        boundedInteger(row.bytes, 0, maxMemberBytes) && /^[a-f0-9]{64}$/.test(row.sha256 || "") &&
        boundedInteger(row.mode, 1, 0o777) && (row.mode & 0o7022) === 0) {
      bytes += row.bytes;
    } else if (row.type === "symlink" && hasExactBuildFields(row, [ "path", "type", "target" ]) && typeof row.target === "string" &&
        row.target.length > 0 && row.target.length <= 2048 && !path.isAbsolute(row.target) && !hasControlChar(row.target)) {
      bytes += Buffer.byteLength(row.target);
    } else { throw new Error("Linux LLVM SDK handoff file row is malformed: " + row.path); }
    if (!Number.isSafeInteger(bytes) || bytes > maxSdkBytes) { throw new Error("Linux LLVM SDK handoff exceeds its byte bound"); }
    files.set(row.path, row);
  }
  const paths = [ ...files.keys() ];
  ensure(isDeepStrictEqual(paths, paths.slice().sort()), "Linux LLVM SDK handoff file rows are not sorted");
  return { files, bytes };
}

/** @param {unknown} rows @param {Map<string, any>} files @returns {string[]} */
function validateDirectoryRows(rows, files) {
  ensure(boundedArray(rows, 0, maxFiles) && !rows.some(row => !safeRelative(row)),
    "Linux LLVM SDK handoff directory list is malformed");
  const directories = /** @type {string[]} */ (rows), seen = new Set(directories);
  ensure(seen.size === directories.length && isDeepStrictEqual(directories, directories.slice().sort()) &&
    !directories.some(directory => files.has(directory)),
  "Linux LLVM SDK handoff directory list is duplicated, unsorted, or conflicts with a file");
  for (const directory of directories) {
    const parts = directory.split("/");
    for (let index = 1; index < parts.length; index++) {
      if (!seen.has(parts.slice(0, index).join("/"))) { throw new Error("Linux LLVM SDK handoff omits a parent directory"); }
    }
  }
  return directories;
}

module.exports = { exportLinuxLlvmTools, linuxLlvmToolHandoffInputs, exportLinuxLlvmAcppFrontend,
  linuxLlvmAcppFrontendInputs, acppFrontendRows, exportLinuxLlvmSdk, linuxLlvmSdkHandoffInputs };
