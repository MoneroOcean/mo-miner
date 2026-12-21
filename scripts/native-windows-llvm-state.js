"use strict";

// Same-run Windows LLVM CI state transport. The archive preserves absolute paths and receipts;
// callers must reconstitute the exact descriptor's external SDK/tool inputs before restore.
const fs = require("node:fs"), path = require("node:path"), { createHash } = require("node:crypto");
const { hasExactBuildFields, fileHash, stableBuildHash } = require("./build-source-inputs");
const ciTar = require("./native-ci-tar"), ciWindowsLlvm = require("./native-ci-windows-llvm");
const { inventory } = require("./ci/chain");
const { buildPhases } = require("./build-native-windows-llvm-sdk");

const maxArchiveBytes = 16 * 1024 ** 3, maxExpandedBytes = 64 * 1024 ** 3,
  maxDeadlineRecords = 256, receiptLimit = 64 << 20, deadlineLimit = 1024;

/** @typedef {{version:1,producerJob:string,producerDeadlineEpoch:string,runDeadlineEpoch:string,
 * archive:{sha256:string,bytes:number,members:number,expandedBytes:number},bindings:{descriptorSha256:string,
 * configureReceiptSha256:string,checkpointSha256:string|null,runDeadlineSha256:string,jobDeadlines:Array<{job:string,sha256:string}>}}} WindowsLlvmStateManifest */

/** @param {string} file @param {string} label @param {number} maximum */
function pinnedFile(file, label, maximum) {
  const before = fs.lstatSync(file, { bigint: true, throwIfNoEntry: false });
  if (!path.isAbsolute(file) || /[\r\n\0]/.test(file) || !before?.isFile() || before.isSymbolicLink() ||
      before.nlink !== 1n || before.size < 1n || before.size > BigInt(maximum) ||
      path.resolve(fs.realpathSync(file)) !== path.resolve(file)) {
    throw new Error(label + " must be a canonical singly-linked regular file within its size bound");
  }
  const sha256 = stableBuildHash(file, before, label + " changed while it was hashed", { checkMode: false });
  return { sha256, bytes: Number(before.size) };
}

/** @param {ReturnType<typeof ciWindowsLlvm.windowsNativeLlvmCiStatePaths>} state */
function stateBindings(state) {
  const descriptor = pinnedFile(state.descriptor, "Windows LLVM descriptor", 4 << 20),
    configure = pinnedFile(state.result, "Windows LLVM configure receipt", receiptLimit),
    checkpointFile = path.join(state.output, "build-state.json"), checkpointStat = fs.lstatSync(checkpointFile, { throwIfNoEntry: false }),
    checkpoint = checkpointStat ? pinnedFile(checkpointFile, "Windows LLVM checkpoint", receiptLimit) : null,
    runDeadline = pinnedFile(state.runDeadlineRecord || "", "Windows LLVM run deadline", deadlineLimit);
  const entries = fs.readdirSync(state.root).filter(name => /^ci-job-deadline-[A-Za-z0-9_-]{1,64}\.json$/.test(name)).sort();
  if (!entries.length || entries.length > maxDeadlineRecords || !entries.includes("ci-job-deadline-" + state.jobId + ".json")) {
    throw new Error("Windows LLVM state must retain a bounded set of same-run job deadline records");
  }
  const jobDeadlines = entries.map(name => ({ job: name.slice("ci-job-deadline-".length, -".json".length),
    sha256: pinnedFile(path.join(state.root, name), "Windows LLVM job deadline", deadlineLimit).sha256 }));
  return { descriptorSha256: descriptor.sha256, configureReceiptSha256: configure.sha256,
    checkpointSha256: checkpoint?.sha256 || null, runDeadlineSha256: runDeadline.sha256, jobDeadlines };
}

/** @param {unknown} value */
function manifestDigest(value) { return createHash("sha256").update(JSON.stringify(value) + "\n").digest("hex"); }

/** @param {ReturnType<typeof ciWindowsLlvm.windowsNativeLlvmCiStatePaths>} state @param {number} capMs */
function operationTimeout(state, capMs) {
  return Math.min(capMs, ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "build", Date.now(), state.runDeadlineEpoch).timeoutMs);
}

/** @param {unknown} value @param {string} expectedSha256 @returns {WindowsLlvmStateManifest} */
function validateManifest(value, expectedSha256) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("Windows LLVM state manifest is invalid or differs from its external SHA-256 pin");
  }
  const row = /** @type {WindowsLlvmStateManifest} */ (value);
  if (!hasExactBuildFields(row, [ "archive", "bindings", "producerDeadlineEpoch", "producerJob", "runDeadlineEpoch", "version" ]) ||
      row.version !== 1 ||
      !/^[A-Za-z0-9_-]{1,64}$/.test(row.producerJob || "") ||
      !/^\d{10}$/.test(row.producerDeadlineEpoch || "") || !/^\d{10}$/.test(row.runDeadlineEpoch || "") ||
      !row.archive || typeof row.archive !== "object" || Array.isArray(row.archive) ||
      !hasExactBuildFields(row.archive, [ "bytes", "expandedBytes", "members", "sha256" ]) ||
      !/^[a-f0-9]{64}$/.test(row.archive.sha256 || "") ||
      ![ row.archive.bytes, row.archive.expandedBytes, row.archive.members ].every(Number.isSafeInteger) ||
      row.archive.bytes < 1 || row.archive.bytes > maxArchiveBytes || row.archive.expandedBytes < 1 ||
      row.archive.expandedBytes > maxExpandedBytes || row.archive.members < 1 || row.archive.members > 500000 ||
      !row.bindings || typeof row.bindings !== "object" || Array.isArray(row.bindings) ||
      !hasExactBuildFields(row.bindings, [ "checkpointSha256", "configureReceiptSha256", "descriptorSha256", "jobDeadlines", "runDeadlineSha256" ]) ||
      row.bindings.checkpointSha256 !== null && !/^[a-f0-9]{64}$/.test(row.bindings.checkpointSha256 || "") ||
      ![ row.bindings.configureReceiptSha256, row.bindings.descriptorSha256, row.bindings.runDeadlineSha256 ].every(hash => /^[a-f0-9]{64}$/.test(hash || "")) ||
      !Array.isArray(row.bindings.jobDeadlines) || !row.bindings.jobDeadlines.length ||
      row.bindings.jobDeadlines.length > maxDeadlineRecords || manifestDigest(row) !== expectedSha256) {
    throw new Error("Windows LLVM state manifest is invalid or differs from its external SHA-256 pin");
  }
  let prior = "";
  for (const job of row.bindings.jobDeadlines) {
    if (!job || !hasExactBuildFields(job, [ "job", "sha256" ]) || !/^[A-Za-z0-9_-]{1,64}$/.test(job.job || "") ||
        !/^[a-f0-9]{64}$/.test(job.sha256 || "") || job.job <= prior) {
      throw new Error("Windows LLVM state manifest has invalid job deadline bindings");
    }
    prior = job.job;
  }
  if (!row.bindings.jobDeadlines.some(job => job.job === row.producerJob)) {
    throw new Error("Windows LLVM state manifest omitted its producer job deadline");
  }
  return row;
}

/** @param {NodeJS.ProcessEnv} environment @param {number} nowMs */
function currentState(environment, nowMs) {
  const state = ciWindowsLlvm.windowsNativeLlvmCiStatePaths(environment);
  if (!state.runDeadlineEpoch || !state.jobId || !state.runDeadlineRecord) {
    throw new Error("Windows LLVM state transport requires the immutable cross-job run and job contract");
  }
  ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "build", nowMs, state.runDeadlineEpoch);
  return state;
}

/**
 * Pack the complete canonical run/attempt root. The returned manifest is small workflow metadata;
 * consumers must pass its separate output SHA and the archive's separate output SHA back on restore.
 * @param {string} archive @param {NodeJS.ProcessEnv} [environment] @param {number} [nowMs]
 */
function packWindowsNativeLlvmState(archive, environment = process.env, nowMs = Date.now()) {
  const state = currentState(environment, nowMs), phase = buildPhases[0];
  if (!phase) { throw new Error("Windows LLVM state transport has no maintained build phase"); }
  ciWindowsLlvm.windowsNativeLlvmCiPreflight([ "build", phase.name ], environment, "linux", "x64", nowMs);
  ciWindowsLlvm.windowsNativeLlvmCiDeadlineRecord(state);
  const before = stateBindings(state), rootName = path.basename(state.root);
  if (path.dirname(state.root) !== "/tmp" || fs.realpathSync("/tmp") !== "/tmp" || rootName !== "mom-native-windows-llvm21-" + state.suffix) {
    throw new Error("Windows LLVM state transport requires the exact canonical /tmp CI work-root root");
  }
  const archiveTarget = path.resolve(archive);
  if (archiveTarget === state.root || archiveTarget.startsWith(state.root + path.sep)) {
    throw new Error("Windows LLVM state archive must be outside the preserved CI work-root root");
  }
  ciTar.linuxNativeSdkDiskPreflight(0, ciTar.availableDiskBytes("/tmp"), ciTar.availableDiskBytes(state.runnerTemp));
  const sourceSize = inventory(state.root, Date.now() + operationTimeout(state, 30 * 60 * 1000)),
    archiveParent = path.dirname(archive), neededArchiveSpace = sourceSize.archiveUpperBound + 4 * 1024 ** 3;
  if (!path.isAbsolute(archive) || /[\r\n\0]/.test(archive) || fs.realpathSync(archiveParent) !== archiveParent ||
      ciTar.availableDiskBytes(archiveParent) < neededArchiveSpace) {
    throw new Error("Insufficient canonical runner-temp space for the bounded Windows LLVM state archive and reserve");
  }
  const packed = ciTar.packState(archive, "/tmp", [ rootName ], operationTimeout(state, 30 * 60 * 1000)),
    archivePin = pinnedFile(archive, "Windows LLVM state archive", maxArchiveBytes),
    members = ciTar.listState(archive, [ rootName ], operationTimeout(state, 5 * 60 * 1000)),
    expandedBytes = ciTar.tarExpandedBytes(archive, members.length, operationTimeout(state, 15 * 60 * 1000));
  if (packed.bytes !== archivePin.bytes || packed.bytes > sourceSize.archiveUpperBound || expandedBytes > maxExpandedBytes ||
      expandedBytes > sourceSize.payloadBytes || !Number.isSafeInteger(expandedBytes) ||
      !sameBindings(before, stateBindings(state)) ||
      inventory(state.root, Number(state.deadlineEpoch) * 1000).digest !== sourceSize.digest) {
    throw new Error("Windows LLVM state changed or exceeded bounds while it was packed");
  }
  ciTar.linuxNativeSdkDiskPreflight(0, ciTar.availableDiskBytes("/tmp"), ciTar.availableDiskBytes(state.runnerTemp));
  ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "outputs", Date.now(), state.runDeadlineEpoch);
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
  if (!/^[a-f0-9]{64}$/.test(archiveSha256 || "") || archiveSha256 !== pin.archive.sha256 ||
      pin.runDeadlineEpoch !== state.runDeadlineEpoch || !path.isAbsolute(archive) || path.resolve(archive) !== archive) {
    throw new Error("Windows LLVM restore does not match the external same-run archive and manifest pins");
  }
  const archivePin = pinnedFile(archive, "Windows LLVM incoming state archive", maxArchiveBytes);
  if (archivePin.sha256 !== archiveSha256 || archivePin.bytes !== pin.archive.bytes) {
    throw new Error("Windows LLVM incoming archive differs from its external SHA-256 and size pins");
  }
  const rootName = path.basename(state.root), members = ciTar.listState(archive, [ rootName ], operationTimeout(state, 5 * 60 * 1000)),
    expandedBytes = ciTar.tarExpandedBytes(archive, members.length, operationTimeout(state, 15 * 60 * 1000));
  if (members.length !== pin.archive.members || expandedBytes !== pin.archive.expandedBytes || expandedBytes > maxExpandedBytes) {
    throw new Error("Windows LLVM incoming archive differs from its admitted member or expanded-size bounds");
  }
  ciTar.linuxNativeSdkDiskPreflight(expandedBytes, ciTar.availableDiskBytes("/tmp"), ciTar.availableDiskBytes(state.runnerTemp));
  if (fs.existsSync(state.root)) { throw new Error("Windows LLVM state restore requires a fresh canonical CI work-root destination"); }
  ciTar.extractState(archive, "/tmp", [ rootName ], [ rootName ], operationTimeout(state, 30 * 60 * 1000));
  const sourceEnvironment = { ...environment, GITHUB_JOB: pin.producerJob,
      MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: pin.producerDeadlineEpoch },
    sourceState = ciWindowsLlvm.windowsNativeLlvmCiStatePaths(sourceEnvironment, "linux", "x64");
  ciWindowsLlvm.windowsNativeLlvmCiDeadlineRecord(sourceState);
  const restored = stateBindings(sourceState);
  if (sourceState.suffix !== state.suffix || pin.producerJob !== sourceState.jobId || !sameBindings(pin.bindings, restored)) {
    throw new Error("Windows LLVM restored configure, checkpoint or deadline records differ from their external bindings");
  }
  ciWindowsLlvm.windowsNativeLlvmCiDeadlineRecord(state, true);
  const phase = buildPhases[0];
  if (!phase) { throw new Error("Windows LLVM state transport has no maintained build phase"); }
  ciWindowsLlvm.windowsNativeLlvmCiPreflight([ "build", phase.name ], environment, "linux", "x64", nowMs);
  const finalBindings = stateBindings(sourceState), priorJobs = new Set(pin.bindings.jobDeadlines.map(row => row.job)),
    finalPriorBindings = { ...finalBindings, jobDeadlines: finalBindings.jobDeadlines.filter(row => priorJobs.has(row.job)) };
  if (archivePin.sha256 !== fileHash(archive) || !sameBindings(pin.bindings, finalPriorBindings) ||
      !finalBindings.jobDeadlines.some(row => row.job === state.jobId)) {
    throw new Error("Windows LLVM state or archive changed during restoration");
  }
  ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(state.deadlineEpoch, "outputs", Date.now(), state.runDeadlineEpoch);
  return { state, archiveSha256, manifestSha256, bindings: restored };
}

module.exports = { packWindowsNativeLlvmState, restoreWindowsNativeLlvmState };
