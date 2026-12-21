"use strict";

// Linux native component and application CI steps: profile validation, the component tar seal,
// the diagnostics-capturing application build, and binding the raw executable to its build receipts.

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawn } = require("node:child_process");
const ciRelease = require("../native-ci-linux-release"),
  ciSources = require("../native-ci-linux-sources"),
  ciTar = require("../native-ci-tar");
const { appendWorkflowOutputs, applicationBuildName, canonicalRunnerTemp, writeApplicationBuildEvidence, ciSuffix, runNativeCiCli } = require("../native-ci-job");
const { canonicalBuildDirectory, fileHash, isRecord, readBuildJson, regularFileSnapshot, verifyFileSnapshot } = require("../build-source-inputs");
const { canonicalFile } = require("./seal");
const { boundedStepMs } = require("./job");

const repo = path.resolve(__dirname, "../..");
// The outer stage log and the copied linker log are bounded so a runaway build cannot fill the runner.
const diagnosticsTailBytes = 1 << 20;
const linkDiagnosticsBytes = 16 << 20;

/** Validate the requested Core or GPU factory profile. @param {NodeJS.ProcessEnv} [environment] */
function componentProfile(environment = process.env) {
  const profile = environment["NATIVE_PROFILE"] || "";
  if (profile !== "core" && !ciRelease.linuxNativeGpuProfiles.includes(profile)) {
    throw new Error("Select one exact Linux Core or GPU factory profile");
  }
  return profile;
}

/** Seal one producer component tar after checking its exact root and manifest member.
 * @param {Pick<ReturnType<typeof ciSources.ciPaths>, "suffix" | "runnerTemp">} paths @param {string} profile
 * @returns {{bundle_sha256: string}} */
function sealLinuxComponent(paths, profile) {
  const state = ciRelease.linuxNativeComponentStatePaths(paths, profile);
  const bundle = canonicalFile(state.archive, "Linux component handoff");
  if (!ciTar.listState(state.archive, [ state.name ]).includes(state.name + "/component.json")) {
    throw new Error("Linux component handoff is missing its producer manifest");
  }
  return { bundle_sha256: bundle.hash() };
}

/** Run the bounded application stage with stderr merged into stdout, keep only the last 1 MiB
 * as the uploaded diagnostics log, and on failure copy the head of the linker log beside it.
 * @param {NodeJS.ProcessEnv} [environment] @param {string[]} [command] @returns {Promise<number>} the stage exit status */
async function runApplicationBuild(environment = process.env,
  command = [ "scripts/run-bounded-native-ci.sh", "node", "scripts/run-native-ci.js", "stage", "linux-native-application" ]) {
  const suffix = ciSuffix(environment), runnerTemp = canonicalRunnerTemp(environment, "Linux application CI");
  const child = spawn("/bin/sh", [ "-c", "exec \"$@\" 2>&1", "sh", ...command ], { cwd: repo, env: environment, stdio: [ "ignore", "pipe", "inherit" ]});
  /** @type {Buffer[]} */
  const chunks = [];
  let retained = 0;
  child.stdout.on("data", (/** @type {Buffer} */ chunk) => {
    chunks.push(chunk);
    retained += chunk.length;
    while (chunks.length > 1 && retained - (chunks[0]?.length || 0) >= diagnosticsTailBytes) { retained -= chunks.shift()?.length || 0; }
  });
  const status = await new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code, signal) => resolve(signal ? 128 + (os.constants.signals[signal] || 0) : code ?? 1));
  });
  const tail = Buffer.concat(chunks).subarray(-diagnosticsTailBytes);
  fs.writeFileSync(path.join(runnerTemp, "native-linux-application-diagnostics-" + suffix + ".log"), tail);
  process.stdout.write(tail);
  if (status !== 0) { copyLinkDiagnostics(suffix, runnerTemp); }
  return status;
}

/** Copy at most 16 MiB of a regular (non-symlink) application linker log for failure upload.
 * @param {string} suffix @param {string} runnerTemp */
function copyLinkDiagnostics(suffix, runnerTemp) {
  const linkLog = path.join("/tmp", "mom-native-linux-application-" + suffix, "application", "link.log"),
    stat = fs.lstatSync(linkLog, { throwIfNoEntry: false });
  if (!stat?.isFile()) { return; }
  const fd = fs.openSync(linkLog, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW);
  try {
    const buffer = Buffer.alloc(Math.min(stat.size, linkDiagnosticsBytes)), bytes = fs.readSync(fd, buffer, 0, buffer.length, 0);
    fs.writeFileSync(path.join(runnerTemp, "native-linux-application-link-diagnostics-" + suffix + ".log"), buffer.subarray(0, bytes));
  } finally { fs.closeSync(fd); }
}

/** The entrypoint and producer receipt must both describe this exact executable and derived config.
 * @param {any} result @param {any} entrypoint
 * @param {{binary: string, receiptPath: string, configPath: string, bytes: number, sha256: string, receiptSha256: string, configSha256: string}} expected */
function assertApplicationReceipts(result, entrypoint, expected) {
  const { binary, receiptPath, configPath, bytes, sha256, receiptSha256, configSha256 } = expected;
  if (result.binary !== binary || result.sha256 !== sha256 || result.bytes !== bytes || result.configHash !== configSha256 ||
      result.buildOnly !== true || result.publicationQualified !== false || result.application?.application !== true ||
      result.application?.entrypoint !== "mom.js" || result.application?.buildOnly !== true ||
      entrypoint.version !== 1 || entrypoint.target !== "linux" || entrypoint.configFile !== configPath || entrypoint.configHash !== configSha256 ||
      entrypoint.source?.path !== binary || entrypoint.source.sha256 !== sha256 ||
      entrypoint.artifact?.path !== binary || entrypoint.artifact.bytes !== bytes || entrypoint.artifact.sha256 !== sha256 ||
      entrypoint.producerReceipt?.path !== receiptPath || entrypoint.producerReceipt.sha256 !== receiptSha256 ||
      !isRecord(entrypoint.recipe) || !isRecord(entrypoint.componentHashes) ||
      Object.keys(entrypoint.componentHashes).join("\0") !== receiptPath || entrypoint.componentHashes[receiptPath] !== receiptSha256 ||
      entrypoint.buildOnly !== true || entrypoint.publicationQualified !== false) {
    throw new Error("Linux handoff differs from the public build-only entrypoint, config or producer receipt");
  }
}

/** Plan the fresh CI work-root paths for the application handoff, validating the aggregate deadline.
 * @param {NodeJS.ProcessEnv} environment */
function applicationHandoffPlan(environment) {
  const suffix = ciSuffix(environment), runnerTemp = canonicalRunnerTemp(environment, "Linux application CI"),
    deadline = Number(environment["MOM_NATIVE_APPLICATION_DEADLINE_EPOCH"]), appRoot = path.join("/tmp", "mom-native-linux-application-" + suffix),
    evidenceName = applicationBuildName("linux", suffix);
  const plan = { suffix, deadline, appRoot, evidenceName, evidenceRoot: path.join("/tmp", evidenceName),
    archive: path.join(runnerTemp, evidenceName + ".tar"), runtimeDirectory: path.join(runnerTemp, "mom-native-runtime-" + suffix),
    binary: path.join(appRoot, "mom"), receiptPath: path.join(appRoot, "result.json"), entrypointPath: path.join(appRoot, "entrypoint.json"),
    configPath: path.join(runnerTemp, "native-linux-assembly-config-" + suffix + ".json") };
  if (!Number.isSafeInteger(deadline) || deadline * 1000 <= Date.now() || !path.isAbsolute(environment["GITHUB_OUTPUT"] || "") ||
      fs.existsSync(plan.runtimeDirectory) || fs.existsSync(plan.evidenceRoot) || fs.existsSync(plan.archive)) {
    throw new Error("Linux application handoff paths are not the fresh canonical CI work-root plan");
  }
  canonicalBuildDirectory(appRoot, "Linux application output");
  return plan;
}

/** Remaining milliseconds before the aggregate deadline, capped. @param {number} deadline Unix seconds @param {number} capMs */
function remainingMs(deadline, capMs) {
  return boundedStepMs(deadline * 1000, capMs, 0, "Linux application aggregate deadline expired during handoff sealing");
}

/** Bind the raw executable to its producer receipt, entrypoint and derived config; pack those
 * receipts plus a handoff record into a compact evidence tar; and copy the executable for runtime upload.
 * @param {NodeJS.ProcessEnv} [environment] @returns {Record<string, string | number>} the step outputs */
function bindApplicationHandoff(environment = process.env) {
  const plan = applicationHandoffPlan(environment), { suffix, binary, receiptPath, entrypointPath, configPath, evidenceName, archive } = plan;
  const artifact = regularFileSnapshot(binary, "Linux application runtime executable", (1 << 30) - 1),
    resultRecord = regularFileSnapshot(receiptPath, "Linux application producer receipt", 8 << 20),
    entrypointRecord = regularFileSnapshot(entrypointPath, "Linux application original entrypoint", 8 << 20),
    configRecord = regularFileSnapshot(configPath, "Linux application derived application config", 8 << 20);
  assertApplicationReceipts(readBuildJson(receiptPath), readBuildJson(entrypointPath),
    { binary, receiptPath, configPath,
      bytes: artifact.size, sha256: artifact.sha256, receiptSha256: resultRecord.sha256, configSha256: configRecord.sha256 });
  const handoff = { version: 1, format: "mom-linux-application-build-handoff-v1",
      target: "x86_64-unknown-linux-gnu", artifact: { file: "mom", bytes: artifact.size, sha256: artifact.sha256 },
      config: { file: "application-config.json", sha256: configRecord.sha256 },
      producerReceipt: { file: "result.json", sha256: resultRecord.sha256 },
      entrypointReceipt: { file: "entrypoint.json", sha256: entrypointRecord.sha256 },
      buildOnly: true, executed: false, publicationQualified: false },
    handoffSha256 = writeApplicationBuildEvidence({ evidenceName, archive, handoff,
      remainingMs: () => remainingMs(plan.deadline, 5 * 60 * 1000),
      evidence: [[ configPath, handoff.config ], [ entrypointPath, handoff.entrypointReceipt ], [ receiptPath, handoff.producerReceipt ]]});
  verifyFileSnapshot(artifact, "Linux application runtime executable", (1 << 30) - 1);
  const outputStat = fs.lstatSync(environment["GITHUB_OUTPUT"] || "");
  if (!outputStat.isFile() || outputStat.isSymbolicLink()) {
    throw new Error("Linux application runtime or compact evidence changed while sealing");
  }
  fs.mkdirSync(plan.runtimeDirectory, { mode: 0o700 });
  const runtimeBinary = path.join(plan.runtimeDirectory, "mom");
  fs.copyFileSync(binary, runtimeBinary, fs.constants.COPYFILE_EXCL);
  fs.chmodSync(runtimeBinary, artifact.stat.mode & 0o777);
  if (fileHash(runtimeBinary) !== artifact.sha256 || fileHash(binary) !== artifact.sha256) {
    throw new Error("Runtime handoff copy differs from the pinned build receipt");
  }
  const outputs = { sha256: artifact.sha256, artifact_name: "native-linux-executable-" + suffix, executable_bytes: String(artifact.size),
    entrypoint_sha256: entrypointRecord.sha256, producer_receipt_sha256: resultRecord.sha256,
    build_handoff_artifact_name: evidenceName + ".tar", build_handoff_bundle_sha256: fileHash(archive), build_handoff_sha256: handoffSha256 };
  appendWorkflowOutputs(environment, outputs);
  console.log("Bound same-run Linux executable and compact build evidence: " + artifact.sha256);
  return outputs;
}

/** Dispatch one Linux application CI command. @param {string[]} args @returns {Promise<number>} the process exit status */
async function main(args) {
  const [ command, ...rest ] = args;
  if (rest.length) { throw new Error("Linux application CI commands take no further arguments"); }
  if (command === "component-profile") {
    componentProfile();
  } else if (command === "component-seal") {
    appendWorkflowOutputs(process.env, sealLinuxComponent(ciSources.ciPaths(), componentProfile()));
  } else if (command === "application-build") {
    return runApplicationBuild();
  } else if (command === "application-bind") {
    bindApplicationHandoff();
  } else {
    throw new Error("Usage: linux-application.js component-profile|component-seal|application-build|application-bind");
  }
  return 0;
}

module.exports = { componentProfile, sealLinuxComponent, runApplicationBuild, main };

if (require.main === module) { runNativeCiCli(() => main(process.argv.slice(2))); }
