"use strict";

// Late native packaging job: re-admit the same-run raw executable, packed executable, packed build
// bundle and original build handoff, then package and audit through the existing release APIs.
// The candidate is never executed and nothing is rebuilt.
const fs = require("node:fs"), path = require("node:path");
const ci = require("../native-ci-job"), { checkBuild, canonicalBuildDirectory, fileHash, hasBuildDirectoryEntries, hasControlChar,
  hasExactBuildFields, isRecord, isSha256, readBuildJson, writeJsonExclusive, runChecked } = require("../build-source-inputs");
/** @type {import("../build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { appendWorkflowOutputs, applicationFiles, applicationBuildFiles, applicationReceipts, matchesApplicationBuild, releaseArtifactNames, sha256Pin, admitReleaseFile,
  canonicalExecutable: resolveCanonicalExecutable, ciCommand, runNativeCiCli } = ci;
const { auditNativeRelease } = require("../check-native-release"), { packageNativeRelease } = require("../package-native-release");
const { checkNativeNoticeReview } = require("../check-native-notices");

const packedFiles = [ "entrypoint.json", "result.json", "pack.log", "integrity.log", "restore.log" ];

/** @typedef {{version: number, notice: {bytes: number, sha256: string}, dependencies: unknown}} NoticeReview */
/** @typedef {{stateRoot: string, workspace: string, ci: Pick<typeof ci, "admitStateMembers" | "extractState" | "packState">,
 *   checkNativeNoticeReview: (manifestPath?: string, noticePath?: string) => NoticeReview,
 *   auditNativeRelease: typeof auditNativeRelease, packageNativeRelease: typeof packageNativeRelease}} PackageIo */

/** Derive the exact platform, names and producer pins; nothing here touches artifacts.
 * @param {NodeJS.ProcessEnv} env */
function packagePlan(env) {
  const artifacts = releaseArtifactNames(env),
    packedBundleSha256 = sha256Pin(env, "PACKED_BUILD_BUNDLE_SHA256"), rawSha256 = sha256Pin(env, "RAW_EXECUTABLE_SHA256"),
    originalBundleSha256 = sha256Pin(env, "ORIGINAL_BUILD_BUNDLE_SHA256"), originalHandoffSha256 = sha256Pin(env, "ORIGINAL_HANDOFF_SHA256");
  if (!artifacts ||
      packedBundleSha256 === null || rawSha256 === null || originalBundleSha256 === null || originalHandoffSha256 === null) {
    return null;
  }
  return { ...artifacts, packedBundleSha256, rawSha256, originalBundleSha256, originalHandoffSha256 };
}

/** Resolve CMake from PATH the way `command -v` does: the first executable regular file named cmake.
 * @param {string} searchPath */
function findCmakeOnPath(searchPath) {
  for (const directory of searchPath.split(path.delimiter)) {
    const candidate = path.join(directory || ".", "cmake");
    try {
      if (!fs.statSync(candidate).isFile()) { continue; }
      fs.accessSync(candidate, fs.constants.X_OK);
      return candidate;
    } catch { continue; }
  }
  return null;
}

/** Resolve one canonical CMake executable from PATH and require a well-formed version banner.
 * @param {NodeJS.ProcessEnv} env */
function resolveCmake(env) {
  const found = findCmakeOnPath(env["PATH"] ?? "");
  if (found === null) { throw new Error("CMake is required for native package creation and archive audit."); }
  let cmake;
  try { cmake = fs.realpathSync(found); } catch { throw new Error("CMake on PATH could not be resolved to a canonical file."); }
  if (!canonicalExecutable(cmake)) { throw new Error("CMake on PATH is not a canonical absolute executable file."); }
  const result = runChecked(cmake, [ "--version" ], { timeout: 60000, maxBuffer: 1 << 20,
    stdio: [ "ignore", "pipe", "pipe" ]}, "CMake on PATH failed its version check.");
  const banner = (result.stdout + result.stderr).replace(/\n+$/, "").split("\n")[0] || "";
  ensure(/^cmake version\s[0-9]+(\.[0-9]+){1,2}([+-][0-9A-Za-z.-]+)?$/.test(banner),
    "CMake on PATH returned an invalid version banner.");
  return cmake;
}

/** Validate the run identity, producer pins, workspace and reviewed notices before any download,
 * then resolve CMake so a missing tool fails before artifact transfer.
 * @param {NodeJS.ProcessEnv} env @param {Pick<PackageIo, "checkNativeNoticeReview">} io */
function preflightPackage(env, io) {
  ensure(packagePlan(env) !== null && path.isAbsolute(env["GITHUB_WORKSPACE"] || ""),
    "Late native packaging needs the exact platform, workspace and build SHA-256 pins");
  io.checkNativeNoticeReview();
  const cmake = resolveCmake(env);
  appendWorkflowOutputs(env, { path: cmake });
  return cmake;
}

/** Accept only an absolute, canonical, non-link executable regular file.
 * @param {string | undefined} file @returns {file is string} */
function canonicalExecutable(file) {
  // The canonical-path comparison below implies an absolute, normalized path.
  if (!file || hasControlChar(file)) { return false; }
  try { return resolveCanonicalExecutable(file) === file; } catch { return false; }
}

/** Require a canonical real directory holding exactly the named entries.
 * @param {string} directory @param {readonly string[]} names @param {string} label */
function exactDirectory(directory, names, label) {
  ci.canonicalDirectory(directory, "Native packaging " + label);
  if (!hasBuildDirectoryEntries(directory, names)) { throw new Error("Unexpected native packaging " + label + " contents"); }
}

/** Package the admitted packed candidate with the reviewed notices, audit before and after, and seal
 * the receipt-only metadata tar. Writes archive/metadata names and files to GITHUB_OUTPUT.
 * @param {NodeJS.ProcessEnv} env @param {PackageIo} io */
function packageNative(env, io) {
  const plan = packagePlan(env), temp = env["RUNNER_TEMP"], cmake = env["MOM_CMAKE_PATH"],
    planMismatch = "Late native package paths, pins, platform or run identity differ from the exact fresh attempt plan";
  ensure(canonicalExecutable(cmake), "Resolved CMake path is missing, non-executable or non-canonical");
  ensure(plan !== null && temp !== undefined && path.isAbsolute(temp) && path.resolve(temp) === temp && fs.realpathSync(temp) === temp,
    planMismatch);
  const { suffix, platform, target, binary, rawSha256 } = plan, workspace = fs.realpathSync(io.workspace),
    inputRoot = path.join(temp, "native-package-inputs"), incoming = path.join(temp, "incoming"),
    inputDirs = { raw: path.join(inputRoot, "raw"), packed: path.join(inputRoot, "packed-executable") },
    tarFiles = { packed: path.join(incoming, plan.packedBuild + ".tar"), original: path.join(incoming, plan.applicationBuild + ".tar") },
    rawDirectory = path.join(temp, "native-raw"), raw = path.join(rawDirectory, binary), producer = path.join(rawDirectory, "result.json"),
    packedRoot = path.join(io.stateRoot, plan.packedBuild), originalRoot = path.join(io.stateRoot, plan.applicationBuild),
    originalEntry = path.join(originalRoot, "entrypoint.json"), originalConfig = path.join(originalRoot, "application-config.json"),
    { configFile: runTempConfig, executable: originSource } = applicationFiles(platform, temp, suffix),
    entrypoint = path.join(packedRoot, "entrypoint.json"), packReceipt = path.join(packedRoot, "result.json"),
    noticeBody = path.join(workspace, "THIRD-PARTY-NOTICES.txt"), noticeManifest = path.join(workspace, "runtime/native-notice-review.json"),
    outputRoot = path.join(temp, `native-${platform}-package-output-${suffix}`),
    metadataName = `native-${platform}-package-metadata-${suffix}`, metadataRoot = path.join(outputRoot, metadataName),
    metadataTar = path.join(temp, metadataName + ".tar"), outputFile = env["GITHUB_OUTPUT"];
  ensure(workspace === path.resolve(io.workspace) && workspace === path.resolve(env["GITHUB_WORKSPACE"] || "") &&
    ![ rawDirectory, originalRoot, packedRoot, runTempConfig, outputRoot, metadataRoot, metadataTar ].some(file => fs.existsSync(file)) &&
    outputFile !== undefined && path.isAbsolute(outputFile),
  planMismatch);
  for (const directory of [ ...Object.values(inputDirs), incoming ]) {
    if (directory !== incoming && path.dirname(directory) !== inputRoot) { throw new Error("Native download directory escaped its bounded root"); }
    canonicalBuildDirectory(directory, "Native download root");
  }

  const noticeReview = io.checkNativeNoticeReview(undefined, noticeBody),
    noticeManifestInfo = admitReleaseFile(noticeManifest, null, 2 << 20, "notice review manifest"),
    reviewedNoticeInfo = admitReleaseFile(noticeBody, noticeReview.notice?.sha256, 8 << 20, "reviewed third-party notices");
  ensure(noticeReview.version === 1 && isRecord(noticeReview.dependencies) &&
    noticeReview.notice?.bytes === reviewedNoticeInfo.bytes,
  "Native notice review did not admit the tracked notice body and dependency snapshot");
  const assertNoticeReviewStable = () => {
    const manifest = admitReleaseFile(noticeManifest, null, 2 << 20, "notice review manifest"),
      notice = admitReleaseFile(noticeBody, null, 8 << 20, "reviewed third-party notices");
    ensure(manifest.sha256 === noticeManifestInfo.sha256 && manifest.bytes === noticeManifestInfo.bytes &&
      notice.sha256 === noticeReview.notice.sha256 && notice.bytes === noticeReview.notice.bytes,
    "Reviewed notice body or manifest changed during packaging");
  };
  const noticeReviewAudit = { version: 1, manifest: { file: "runtime/native-notice-review.json",
    bytes: noticeManifestInfo.bytes, sha256: noticeManifestInfo.sha256 }, snapshot: noticeReview };

  // The raw and packed executables share one file name, so each keeps its own download directory.
  exactDirectory(inputDirs.raw, [ binary ], "raw executable artifact");
  const rawDownload = path.join(inputDirs.raw, binary), rawInfo = admitReleaseFile(rawDownload, rawSha256, (1 << 30) - 1, "raw executable");
  exactDirectory(inputDirs.packed, [ binary ], "packed executable artifact");
  const packedInfo = admitReleaseFile(path.join(inputDirs.packed, binary), null, (1 << 30) - 1, "packed executable");
  exactDirectory(incoming, [ plan.packedBuild + ".tar", plan.applicationBuild + ".tar" ], "incoming build bundle");
  admitReleaseFile(tarFiles.packed, plan.packedBundleSha256, 128 << 20, "packed-build bundle");
  admitReleaseFile(tarFiles.original, plan.originalBundleSha256, 128 << 20, "original-build bundle");

  io.ci.admitStateMembers(tarFiles.packed, plan.packedBuild, [ binary, ...packedFiles ], 128 << 20);
  io.ci.admitStateMembers(tarFiles.original, plan.applicationBuild, applicationBuildFiles, 128 << 20);
  io.ci.extractState(tarFiles.packed, io.stateRoot, [ plan.packedBuild ], [ plan.packedBuild ], 60000);
  io.ci.extractState(tarFiles.original, io.stateRoot, [ plan.applicationBuild ], [ plan.applicationBuild ], 60000);
  exactDirectory(packedRoot, [ binary, ...packedFiles ], "restored packed candidate");
  exactDirectory(originalRoot, applicationBuildFiles, "restored original handoff");
  const packedArtifact = admitReleaseFile(path.join(packedRoot, binary), null, (1 << 30) - 1, "packed candidate"),
    candidateEntryInfo = admitReleaseFile(entrypoint, null, 8 << 20, "packed entrypoint"),
    packInfo = admitReleaseFile(packReceipt, null, 8 << 20, "packing receipt"),
    originInfo = admitReleaseFile(originalEntry, null, 8 << 20, "original entrypoint"),
    handoffFile = path.join(originalRoot, "handoff.json"), originProducer = path.join(originalRoot, "result.json");
  admitReleaseFile(handoffFile, plan.originalHandoffSha256, 8 << 20, "original handoff");
  const originProducerInfo = admitReleaseFile(originProducer, null, 128 << 20, "original producer receipt"),
    originConfigInfo = admitReleaseFile(originalConfig, null, 8 << 20, "original application config"),
    candidate = readBuildJson(entrypoint), origin = readBuildJson(originalEntry), handoff = readBuildJson(handoffFile),
    packing = readBuildJson(packReceipt);
  // Both the packed entrypoint and the packer must bind the very same input and output bytes.
  const packedFile = path.join(packedRoot, binary);
  /** @typedef {{path:string,sha256:string,bytes:number}} PackedFile */
  /** @param {PackedFile|undefined} row */
  function matchesPackedArtifact(row) {
    return row?.path === packedFile && row.sha256 === packedArtifact.sha256 && row.bytes === packedArtifact.bytes;
  }
  /** @param {{buildOnly:boolean,publicationQualified:boolean,artifact?:PackedFile,source?:PackedFile}} record */
  function matchesPacking(record) {
    return record?.buildOnly === true && record.publicationQualified === false && matchesPackedArtifact(record.artifact) &&
      record.source?.path === raw && record.source.sha256 === rawSha256 && record.source.bytes === rawInfo.bytes;
  }
  ensure(packedArtifact.sha256 === packedInfo.sha256 && packedArtifact.bytes === packedInfo.bytes &&
    candidate.version === 1 && candidate.target === target && matchesPacking(candidate) &&
    candidate.sourceEntrypoint?.path === originalEntry && candidate.sourceEntrypoint.sha256 === originInfo.sha256 &&
    candidate.producerReceipt?.path === producer && candidate.producerReceipt.sha256 === originProducerInfo.sha256 &&
    candidate.packingReceipt?.path === packReceipt && candidate.packingReceipt.sha256 === packInfo.sha256 &&
    candidate.configFile === runTempConfig && candidate.configHash === origin.configHash &&
    handoff && matchesApplicationBuild(handoff, plan, rawInfo.bytes) &&
    handoff.config?.file === applicationReceipts.config && handoff.config.sha256 === originConfigInfo.sha256 &&
    handoff.entrypointReceipt?.file === applicationReceipts.entrypointReceipt && handoff.entrypointReceipt.sha256 === originInfo.sha256 &&
    handoff.producerReceipt?.file === applicationReceipts.producerReceipt && handoff.producerReceipt.sha256 === originProducerInfo.sha256 &&
    origin.version === 1 && origin.target === target && origin.buildOnly === true && origin.publicationQualified === false &&
    origin.source?.path === originSource &&
    origin.source.sha256 === rawSha256 && origin.artifact?.path === origin.source.path &&
    origin.artifact.sha256 === rawSha256 && origin.artifact.bytes === rawInfo.bytes &&
    origin.producerReceipt?.sha256 === originProducerInfo.sha256 && origin.configFile === runTempConfig &&
    origin.configHash === originConfigInfo.sha256 &&
    matchesPacking(packing) && hasExactBuildFields(packing.logs, [ "integrity", "pack", "restore" ]),
  "Packed artifact, original handoff, raw executable or retained packing evidence does not join the pinned build");
  for (const stage of [ "pack", "integrity", "restore" ]) {
    const logPath = path.join(packedRoot, stage + ".log"), row = packing.logs[stage];
    if (row?.path !== logPath || !isSha256(row.sha256)) { throw new Error("Packed receipt has an invalid " + stage + " log binding"); }
    admitReleaseFile(logPath, row.sha256, 8 << 20, stage + " log");
  }
  fs.mkdirSync(rawDirectory, { mode: 0o700 });
  fs.copyFileSync(rawDownload, raw, fs.constants.COPYFILE_EXCL);
  fs.copyFileSync(originProducer, producer, fs.constants.COPYFILE_EXCL);
  fs.copyFileSync(originalConfig, runTempConfig, fs.constants.COPYFILE_EXCL);
  ensure(admitReleaseFile(raw, rawSha256, (1 << 30) - 1, "restored raw executable").bytes === rawInfo.bytes &&
    admitReleaseFile(producer, originProducerInfo.sha256, 128 << 20, "unchanged producer receipt").sha256 === originProducerInfo.sha256 &&
    admitReleaseFile(runTempConfig, originConfigInfo.sha256, 8 << 20, "restored original config").sha256 === originConfigInfo.sha256,
  "Restored raw/config/producer bytes differ from their original same-run pins");
  const preAudit = io.auditNativeRelease(entrypoint);
  ensure(preAudit.scope === "build-audit" && preAudit.target === target && preAudit.buildEvidencePassed === true &&
    preAudit.runtimeTested === false && preAudit.publicationQualified === false &&
    preAudit.sourceSha256 === rawSha256 && preAudit.sha256 === packedArtifact.sha256 && preAudit.bytes === packedArtifact.bytes &&
    fileHash(entrypoint) === candidateEntryInfo.sha256,
  "Existing build-only audit did not admit the packed candidate and its original build chain");
  const version = readBuildJson(path.join(workspace, "package.json")).version;
  if (typeof version !== "string") { throw new Error("Workspace package.json has no release version"); }
  const archiveName = `mom-v${version}-${target === "win32" ? "win.zip" : "lin.tgz"}`,
    archivePath = path.join(outputRoot, archiveName), packageReceipt = path.join(outputRoot, "native-package.json");
  assertNoticeReviewStable();
  let packaged;
  try { packaged = io.packageNativeRelease(entrypoint, cmake, version, undefined, { output: outputRoot, notices: noticeBody }); } finally {
    assertNoticeReviewStable();
  }
  ensure(packaged.archive?.path === archivePath && packaged.archive.sha256 === fileHash(archivePath) &&
    matchesPackedArtifact(packaged.executable) && packaged.buildOnly === true && packaged.publicationQualified === false &&
    packaged.members?.join("\0") === [ binary, "THIRD-PARTY-NOTICES.txt" ].join("\0"),
  "Existing late-notice package API returned a receipt for different bytes or members");
  const archiveInfo = admitReleaseFile(archivePath, packaged.archive.sha256, 1 << 30, "native release archive"),
    packageInfo = admitReleaseFile(packageReceipt, null, 8 << 20, "native package receipt");
  ensure(archiveInfo.bytes === packaged.archive.bytes &&
    admitReleaseFile(path.join(outputRoot, "THIRD-PARTY-NOTICES.txt"), noticeReview.notice.sha256, 8 << 20,
      "packaged third-party notices").bytes === noticeReview.notice.bytes,
  "Late package archive bytes or selected notice body are missing");
  const postAudit = io.auditNativeRelease(entrypoint, { archive: { path: archivePath, tool: cmake }});
  ensure(postAudit.scope === "build-audit" && postAudit.target === target && postAudit.archiveChecked === true &&
    postAudit.buildEvidencePassed === true && postAudit.runtimeTested === false && postAudit.publicationQualified === false &&
    postAudit.sha256 === packedArtifact.sha256 && postAudit.archiveSha256 === packaged.archive.sha256 &&
    fileHash(entrypoint) === candidateEntryInfo.sha256,
  "Existing archive audit did not admit the exact two-member build-only package");
  fs.mkdirSync(metadataRoot, { mode: 0o700 });
  fs.copyFileSync(packageReceipt, path.join(metadataRoot, "native-package.json"), fs.constants.COPYFILE_EXCL);
  writeJsonExclusive(path.join(metadataRoot, "build-audit.json"), { beforePackaging: preAudit, archive: postAudit }, 0o600);
  writeJsonExclusive(path.join(metadataRoot, "native-notice-review.json"), noticeReviewAudit, 0o600);
  admitReleaseFile(path.join(metadataRoot, "native-notice-review.json"), null, 8 << 20, "notice review snapshot");
  ensure(admitReleaseFile(path.join(metadataRoot, "native-package.json"), packageInfo.sha256, 8 << 20, "copied package receipt").sha256 === packageInfo.sha256,
    "Package receipt changed while retaining the audit metadata");
  const metadataBundle = io.ci.packState(metadataTar, outputRoot, [ metadataName ], 60000),
    metadataBundleInfo = admitReleaseFile(metadataTar, null, 16 << 20, "package metadata tar");
  if (!Number.isSafeInteger(metadataBundle?.bytes) || metadataBundle.bytes < 1 || metadataBundle.bytes > 16 << 20 ||
      metadataBundle.bytes !== metadataBundleInfo.bytes) { throw new Error("Native package metadata tar exceeds its bounded receipt-only size"); }
  io.ci.admitStateMembers(metadataTar, metadataName, [ "build-audit.json", "native-package.json", "native-notice-review.json" ], 16 << 20);
  appendWorkflowOutputs(env, {
    archive_artifact_name: `native-${platform}-application-package-${suffix}`,
    archive_sha256: packaged.archive.sha256, archive_file: archivePath,
    metadata_artifact_name: `${metadataName}.tar`, metadata_file: metadataTar,
  });
}

/** Run one workflow step: `preflight` before downloads, `package` after them. @param {string | undefined} command */
function main(command) {
  ciCommand([ command || "" ], "node scripts/ci/package-native.js", {
    preflight: () => { preflightPackage(process.env, { checkNativeNoticeReview }); },
    package: () => packageNative(process.env, { stateRoot: "/tmp", workspace: process.cwd(), ci, checkNativeNoticeReview,
      auditNativeRelease, packageNativeRelease }),
  });
}

module.exports = { packagePlan, preflightPackage, packageNative };

runNativeCiCli(require.main === module, ([ command ]) => main(command));
