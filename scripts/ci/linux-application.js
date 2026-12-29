"use strict";

// Linux native component and application CI steps: profile validation, the component tar seal,
// the diagnostics-capturing application build, and binding the raw executable to its build receipts.

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawn } = require("node:child_process");
const ciRelease = require("../native-ci-linux-release"),
  ciSources = require("../native-ci-linux-sources"),
  ciTar = require("../native-ci-job"),
  { appendWorkflowOutputs, applicationBuildName, boundedStepMs, canonicalRunnerTemp,
    sealApplicationEvidence, ciSuffix, ciCommand, runNativeCiCli } = ciTar;
const { isPlainFile, existingEntry, canonicalBuildDirectory, checkBuild, checkFields, copyVerifiedFile, fileHash,
  isRecord, readBuildJsonSnapshot, regularFileSnapshot } = require("../build-source-inputs");
const { canonicalFile } = require("./seal");

const repo = path.resolve(__dirname, "../..");
// The outer stage log and the copied linker log are bounded so a runaway build cannot fill the runner.
const diagnosticsTailBytes = 1 << 20;
const linkDiagnosticsBytes = 16 << 20;

/** Validate the requested Core or GPU factory profile. @param {NodeJS.ProcessEnv} [environment] */
function componentProfile(environment = process.env) {
  const profile = environment["NATIVE_PROFILE"] || "";
  checkBuild(ciRelease.linuxNativeComponentProfiles.includes(profile), "Select one exact Linux Core or GPU factory profile");
  return profile;
}

/** Seal one producer component tar after checking its exact root and manifest member.
 * @param {Pick<ReturnType<typeof ciSources.ciPaths>, "suffix" | "runnerTemp">} paths @param {string} profile
 * @returns {{bundle_sha256: string}} */
function sealLinuxComponent(paths, profile) {
  const state = ciRelease.linuxNativeComponentStatePaths(paths, profile);
  const bundle = canonicalFile(state.archive, "Linux component handoff");
  checkBuild(ciTar.listState(state.archive, [ state.name ]).includes(state.name + "/component.json"),
    "Linux component handoff is missing its producer manifest");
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
  const { root } = ciRelease.linuxNativeApplicationStatePaths({ suffix, runnerTemp }),
    linkLog = path.join(root, "application", "link.log"),
    stat = existingEntry(linkLog);
  if (!stat?.isFile()) { return; }
  const fd = fs.openSync(linkLog, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW);
  try {
    const buffer = Buffer.alloc(Math.min(stat.size, linkDiagnosticsBytes)), bytes = fs.readSync(fd, buffer, 0, buffer.length, 0);
    fs.writeFileSync(path.join(runnerTemp, "native-linux-application-link-diagnostics-" + suffix + ".log"), buffer.subarray(0, bytes));
  } finally { fs.closeSync(fd); }
}

/** Plan the fresh CI work-root paths for the application handoff, validating the aggregate deadline.
 * @param {NodeJS.ProcessEnv} environment */
function applicationHandoffPlan(environment) {
  const suffix = ciSuffix(environment), runnerTemp = canonicalRunnerTemp(environment, "Linux application CI"),
    deadline = Number(environment["MOM_NATIVE_APPLICATION_DEADLINE_EPOCH"]), evidenceName = applicationBuildName("linux", suffix),
    { root, configFile } = ciRelease.linuxNativeApplicationStatePaths({ suffix, runnerTemp });
  const plan = { deadline, evidenceName, configPath: configFile,
    archive: path.join(runnerTemp, evidenceName + ".tar"), runtimeDirectory: path.join(runnerTemp, "mom-native-runtime-" + suffix),
    binary: path.join(root, "mom"), receiptPath: path.join(root, "result.json"), entrypointPath: path.join(root, "entrypoint.json") };
  if (!Number.isSafeInteger(deadline) || deadline * 1000 <= Date.now() || !path.isAbsolute(environment["GITHUB_OUTPUT"] || "") ||
      fs.existsSync(plan.runtimeDirectory) || fs.existsSync(path.join(ciTar.temp, evidenceName)) || fs.existsSync(plan.archive)) {
    throw new Error("Linux application handoff paths are not the fresh canonical CI work-root plan");
  }
  canonicalBuildDirectory(root, "Linux application output");
  return plan;
}

/** Bind the raw executable to its producer receipt, entrypoint and derived config; pack those
 * receipts plus a handoff record into a compact evidence tar; and copy the executable for runtime upload.
 * @param {NodeJS.ProcessEnv} [environment] @returns {Record<string, string | number>} the step outputs */
function bindApplicationHandoff(environment = process.env) {
  const plan = applicationHandoffPlan(environment), { binary, receiptPath, entrypointPath, configPath, evidenceName, archive } = plan;
  const artifact = regularFileSnapshot(binary, "Linux application runtime executable", (1 << 30) - 1),
    { sha256: receiptSha256 } = regularFileSnapshot(receiptPath, "Linux application producer receipt"),
    { sha256: entrypointSha256 } = regularFileSnapshot(entrypointPath, "Linux application original entrypoint"),
    { sha256: configHash } = regularFileSnapshot(configPath, "Linux application derived application config"),
    { size: bytes, sha256 } = artifact;
  // Check the same receipt bytes we pin below, even if a file changes between snapshot and parse.
  const message = "Linux handoff differs from the public build-only entrypoint, config or producer receipt",
    { value: result } = readBuildJsonSnapshot(receiptPath, undefined, { sha256: receiptSha256, message }),
    { value: entrypoint } = readBuildJsonSnapshot(entrypointPath, undefined, { sha256: entrypointSha256, message });
  checkFields(result, { binary, sha256, bytes, configHash, buildOnly: true, publicationQualified: false }, message);
  checkFields(result.application, { application: true, entrypoint: "mom.js", buildOnly: true }, message);
  checkFields(entrypoint, { version: 1, target: "linux", configFile: configPath, configHash,
    source: { path: binary, sha256 }, artifact: { path: binary, bytes, sha256 },
    producerReceipt: { path: receiptPath, sha256: receiptSha256 }, componentHashes: { [receiptPath]: receiptSha256 },
    buildOnly: true, publicationQualified: false }, message);
  checkBuild(isRecord(entrypoint.recipe), message);
  const handoffSha256 = sealApplicationEvidence({ platform: "linux", evidenceName, archive, artifact,
    config: [ configPath, configHash ], producer: [ receiptPath, receiptSha256 ], entrypoint: [ entrypointPath, entrypointSha256 ],
    remainingMs: () => boundedStepMs(plan.deadline * 1000, 5 * 60 * 1000, 0, "Linux application aggregate deadline expired during handoff sealing") });
  const outputStat = fs.lstatSync(environment["GITHUB_OUTPUT"] || "");
  checkBuild(isPlainFile(outputStat), "Linux application runtime or compact evidence changed while sealing");
  fs.mkdirSync(plan.runtimeDirectory, { mode: 0o700 });
  copyVerifiedFile(binary, path.join(plan.runtimeDirectory, "mom"), sha256, "Runtime handoff copy", artifact.stat.mode & 0o777);
  const outputs = { sha256, build_handoff_bundle_sha256: fileHash(archive), build_handoff_sha256: handoffSha256 };
  appendWorkflowOutputs(environment, outputs);
  console.log("Bound same-run Linux executable and compact build evidence: " + sha256);
  return outputs;
}

/** Dispatch one Linux application CI command. @param {string[]} args @returns {Promise<number>} the process exit status */
async function main(args) {
  return ciCommand(args, "linux-application.js", {
    "component-seal": () => {
      appendWorkflowOutputs(process.env, sealLinuxComponent(ciSources.ciPaths(), componentProfile()));
      return 0;
    },
    "application-build": () => runApplicationBuild(),
    "application-bind": () => {
      bindApplicationHandoff();
      return 0;
    },
  }, "Linux application CI commands take no further arguments");
}

module.exports = { componentProfile, sealLinuxComponent, runApplicationBuild, main };

runNativeCiCli(require.main === module, main);
