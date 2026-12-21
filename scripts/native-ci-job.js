"use strict";

// Shared helpers for native CI jobs. Work roots and same-run artifacts carry one fixed suffix instead
// of the GitHub run identity, so "Re-run failed jobs" and restored caches see the same absolute paths
// and artifact names as the first attempt. Hosted runners start empty; a root left by an earlier job
// on the same machine is rejected when the next job starts.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { fileHash, isSha256, sha256Text, writeJsonExclusive } = require("./build-source-inputs");
const { packState, admitStateMembers } = require("./native-ci-tar");

/** The work-root suffix the workflow exports (`ci`); test fixtures pass a unique value to stay isolated.
 * @param {NodeJS.ProcessEnv} [environment] */
function ciSuffix(environment = process.env) {
  const suffix = environment["MOM_NATIVE_CI_SUFFIX"] || "";
  if (!validCiSuffix(suffix)) { throw new Error("Native CI needs a plain MOM_NATIVE_CI_SUFFIX"); }
  return suffix;
}

/** @param {unknown} value @returns {value is string} */
function validCiSuffix(value) { return typeof value === "string" && /^[a-z0-9][a-z0-9-]{0,39}$/.test(value); }

const applicationBuildFiles = Object.freeze([ "application-config.json", "entrypoint.json", "handoff.json", "result.json" ]);

/** Seal the three pinned producer receipts and handoff under their exact archive member names, staged in
 * /tmp/<evidenceName>. @param {{evidenceName:string,archive:string,handoff:object,
 * evidence:Array<[string,{file:string,sha256:string}]>,remainingMs:()=>number}} input */
function writeApplicationBuildEvidence({ evidenceName, archive, evidence, handoff, remainingMs }) {
  const evidenceRoot = path.join("/tmp", evidenceName);
  fs.mkdirSync(evidenceRoot, { mode: 0o700 });
  for (const [ source, { file, sha256 }] of evidence) {
    const destination = path.join(evidenceRoot, file);
    fs.copyFileSync(source, destination, fs.constants.COPYFILE_EXCL);
    if (fileHash(source) !== sha256 || fileHash(destination) !== sha256) { throw new Error("Application evidence copy changed: " + file); }
  }
  const file = path.join(evidenceRoot, "handoff.json");
  writeJsonExclusive(file, handoff, 0o444);
  const digest = fileHash(file);
  packState(archive, "/tmp", [ evidenceName ], remainingMs());
  // Seal against the same member set and expansion bound that the packer and package job admit.
  admitStateMembers(archive, evidenceName, applicationBuildFiles, 128 << 20, remainingMs());
  if (fileHash(file) !== digest || evidence.some(([ source, pin ]) => fileHash(source) !== pin.sha256)) {
    throw new Error("Application evidence changed during sealing");
  }
  return digest;
}

/** Shared build handoff name for the producers, packer and package job.
 * @param {string} platform @param {string} suffix */
function applicationBuildName(platform, suffix) { return `native-${platform}-application-build-${suffix}`; }

/** Derive release artifact names from the same run and target for packing and packaging.
 * @param {NodeJS.ProcessEnv} env
 * @returns {{suffix: string, target: "linux" | "win32", platform: "linux" | "windows",
 *   binary: string, applicationBuild: string, packedBuild: string} | null} */
function releaseArtifactNames(env) {
  const suffix = env["MOM_NATIVE_CI_SUFFIX"], target = env["NATIVE_PLATFORM"];
  if (!validCiSuffix(suffix) || (target !== "linux" && target !== "win32")) { return null; }
  const platform = target === "win32" ? "windows" : "linux";
  return { suffix, target, platform, binary: target === "win32" ? "mom.exe" : "mom",
    applicationBuild: applicationBuildName(platform, suffix),
    packedBuild: `native-${platform}-packed-build-${suffix}` };
}

/** @param {NodeJS.ProcessEnv} env @param {string} name */
function sha256Pin(env, name) {
  const value = env[name];
  return isSha256(value) ? value : null;
}

/** Verify RUNNER_TEMP is a canonical absolute directory. @param {NodeJS.ProcessEnv} env @param {string} [label] */
function canonicalRunnerTemp(env, label = "Native CI job") {
  const runnerTemp = env["RUNNER_TEMP"] || "";
  const stat = path.isAbsolute(runnerTemp) ? fs.lstatSync(runnerTemp, { throwIfNoEntry: false }) : undefined;
  if (!stat?.isDirectory() || stat.isSymbolicLink() || fs.realpathSync(runnerTemp) !== runnerTemp) {
    throw new Error(label + " needs a canonical RUNNER_TEMP");
  }
  return runnerTemp;
}

/** @param {NodeJS.ProcessEnv} env @param {string} name */
function runnerPath(env, name) {
  const value = env[name];
  if (value === undefined || !path.isAbsolute(value)) { throw new Error(name + " must be an absolute runner path"); }
  return value;
}

/** Verify a release handoff leaf and return the metadata used by its consumer. A null pin
 * selects a file whose digest is computed here, such as the locally produced package.
 * @param {string} file @param {unknown} pin @param {number} maximum @param {string} [label] */
function admitReleaseFile(file, pin, maximum, label = file) {
  const stat = fs.lstatSync(file);
  const rejection = "Native release " + label + " differs from its bounded regular-file pin";
  if (!stat.isFile() || stat.nlink !== 1 || stat.size < 1 || stat.size > maximum ||
      fs.realpathSync(file) !== file || (pin !== null && !isSha256(pin))) {
    throw new Error(rejection);
  }
  const sha256 = fileHash(file);
  if (pin !== null && sha256 !== pin) { throw new Error(rejection); }
  return { bytes: stat.size, mode: stat.mode, sha256 };
}

/** CI producers and their same-run consumers share the workflow's validated build parallelism.
 * @param {NodeJS.ProcessEnv} [environment] */
function ciBuildJobs(environment = process.env) {
  const jobs = environment["MOM_BUILD_JOBS"] || "";
  if (![ "2", "4" ].includes(jobs)) { throw new Error("Native CI needs MOM_BUILD_JOBS set to 2 or 4"); }
  return jobs;
}

/** Entries of the given directories whose name carries the CI suffix as a `-<suffix>` component.
 * @param {string[]} roots @param {string} suffix */
function ciScopedEntries(roots, suffix) {
  const pattern = new RegExp("-" + suffix + "(?:$|[-.])");
  return new Set(roots.flatMap(root => fs.readdirSync(root).filter(name => pattern.test(name)).map(name => path.join(root, name))));
}

/** Remove a work root even when a producer made directories read-only. @param {string} target */
function removeTree(target) {
  try {
    fs.rmSync(target, { recursive: true, force: true });
  } catch {
    const chmod = spawnSync("/usr/bin/chmod", [ "-R", "u+rwX", target ], { stdio: "inherit" });
    if (chmod.error || chmod.status !== 0) { throw new Error("Cannot reset native CI work root: " + target, { cause: chmod.error }); }
    fs.rmSync(target, { recursive: true, force: true });
  }
}

const repo = path.resolve(__dirname, "..");

/** @param {string} file @param {string[]} args @param {NodeJS.ProcessEnv} env @param {number} timeout */
function runNode(file, args, env, timeout = 50 * 60 * 1000) {
  const result = spawnSync(process.execPath, [ path.join(repo, file), ...args ],
    { cwd: repo, env, stdio: "inherit", timeout });
  if (result.error || result.signal || result.status !== 0) {
    throw new Error("Native CI command failed: " + file + (result.signal ? " (" + result.signal + ")" : ""), { cause: result.error });
  }
}

/** @param {string} value */
function jsonHash(value) { return sha256Text(value); }

/** @typedef {Pick<fs.BigIntStats, "dev" | "ino" | "ctimeNs" | "size">} WorkflowIdentity */

/** Append a batch of single-line records, rolling back short writes on the same descriptor.
 * @param {NodeJS.ProcessEnv} environment @param {Record<string, string>} values
 * @param {"GITHUB_OUTPUT" | "GITHUB_ENV"} [envVar] @param {RegExp} [keyPattern] @param {WorkflowIdentity} [expected] */
function appendWorkflowFile(environment, values, envVar = "GITHUB_OUTPUT", keyPattern = /^[a-z][a-z0-9_]*$/, expected) {
  const output = environment[envVar],
    stat = output && path.isAbsolute(output) ? fs.lstatSync(output, { bigint: true, throwIfNoEntry: false }) : undefined,
    lines = Object.entries(values);
  if (!output || !stat?.isFile() || stat.isSymbolicLink() || stat.nlink !== 1n || !lines.length ||
      lines.some(([ key, value ]) => !keyPattern.test(key) || typeof value !== "string" || /[\r\n\0]/.test(value))) {
    throw new Error(`Native CI workflow ${envVar} requires an existing regular ${envVar} file and one or more plain keys with single-line values`);
  }
  const fd = fs.openSync(output, fs.constants.O_WRONLY | fs.constants.O_APPEND | (fs.constants.O_NOFOLLOW || 0) | (fs.constants.O_NONBLOCK || 0));
  try {
    const opened = fs.fstatSync(fd, { bigint: true }), beforeSize = Number(opened.size);
    if (!opened.isFile() || opened.nlink !== 1n || !Number.isSafeInteger(beforeSize) || opened.dev !== stat.dev || opened.ino !== stat.ino ||
        expected && (opened.dev !== expected.dev || opened.ino !== expected.ino || opened.ctimeNs !== expected.ctimeNs ||
          opened.size !== expected.size || fs.realpathSync(output) !== output)) {
      throw new Error(`Native CI workflow ${envVar} changed before append`);
    }
    const data = Buffer.from(lines.map(([ key, value ]) => key + "=" + value).join("\n") + "\n", "utf8");
    try {
      for (let offset = 0; offset < data.length;) {
        const written = fs.writeSync(fd, data, offset, data.length - offset, null);
        if (written <= 0) { throw new Error("Native CI workflow append made no progress"); }
        offset += written;
      }
    } catch (error) {
      try { fs.ftruncateSync(fd, beforeSize); } catch (cleanup) { console.error("[native-ci] Workflow rollback failed", cleanup); }
      throw error;
    }
  } finally {
    fs.closeSync(fd);
  }
}

/** @param {NodeJS.ProcessEnv} environment @param {Record<string, string>} values @param {WorkflowIdentity} [expected] */
function appendWorkflowOutputs(environment, values, expected) {
  appendWorkflowFile(environment, values, "GITHUB_OUTPUT", /^[a-z][a-z0-9_]*$/, expected);
}

/** Append environment variables to GITHUB_ENV in one validated write.
 * @param {NodeJS.ProcessEnv} environment @param {Record<string, string>} values */
function appendWorkflowEnv(environment, values) {
  appendWorkflowFile(environment, values, "GITHUB_ENV", /^[A-Z_][A-Z0-9_]*$/);
}

/** Run one native CI CLI command, synchronous or asynchronous, with the workflow's stable error prefix. A numeric
 * result becomes the exit status. @param {() => unknown} action */
function runNativeCiCli(action) {
  const fail = (/** @type {unknown} */ error) => {
    console.error("[native-ci] " + (error instanceof Error ? error.message : String(error)));
    process.exitCode = 1;
  };

  try {
    Promise.resolve(action()).then(status => { if (typeof status === "number") { process.exitCode = status; } }, fail);
  } catch (error) { fail(error); }
}

/** Resolve tool paths to canonical executable files because the OpenSSL producer rejects aliases.
 * @param {string} file */
function canonicalExecutable(file) {
  const selected = fs.realpathSync(file), stat = fs.statSync(selected);
  if (!stat.isFile()) { throw new Error("Missing native CI executable: " + file); }
  fs.accessSync(selected, fs.constants.X_OK);
  return selected;
}

/** Milliseconds one child step may run: its own cap, shortened so `reserveMs` still fits before `endMs`.
 * @param {number} endMs @param {number} capMs @param {number} reserveMs @param {string} message @param {number} [nowMs] */
function boundedStepMs(endMs, capMs, reserveMs, message, nowMs = Date.now()) {
  const ms = Math.min(capMs, endMs - nowMs - reserveMs);
  if (!Number.isSafeInteger(endMs) || !Number.isSafeInteger(ms) || ms < 1000) { throw new Error(message); }
  return ms;
}

/** Convert the explicit job-start epoch to a bounded child timeout, optionally reserving
 * time for the remaining audit/package stages before the hosted job limit.
 * @param {string} deadlineEpoch @param {number} maximumMs @param {number} [nowMs] @param {number} [reserveMs] */
function ioOpenSslChildTimeout(deadlineEpoch, maximumMs, nowMs = Date.now(), reserveMs = 0) {
  if (!/^\d{10}$/.test(deadlineEpoch) || !Number.isSafeInteger(nowMs) || nowMs < 0 ||
      !Number.isSafeInteger(reserveMs) || reserveMs < 0) {
    throw new Error("Native I/O/OpenSSL CI needs a valid bounded job-start deadline");
  }
  const endMs = Number(deadlineEpoch) * 1000;
  if (endMs - nowMs > 60 * 60 * 1000) { throw new Error("Native I/O/OpenSSL deadline exceeds the 60-minute job bound"); }
  return boundedStepMs(endMs, maximumMs, reserveMs, "Native I/O/OpenSSL deadline expired before the next child stage", nowMs);
}

/** Run an SDK producer in its own process group so a bounded timeout also contains compiler children.
 * @param {string} script @param {string[]} args @param {NodeJS.ProcessEnv} environment @param {number} timeoutMs */
function runNodeProcessGroup(script, args, environment, timeoutMs) {
  const minutes = [ "scripts/build-native-jit-sdk.js", "scripts/build-native-dpcpp-sdk.js" ].includes(script) ? 50 : 45;
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1000 || timeoutMs > minutes * 60 * 1000) { throw new Error("SDK producer child timeout is invalid"); }
  const timeoutPath = "/usr/bin/timeout", timeoutReal = fs.realpathSync(timeoutPath), timeoutStat = fs.statSync(timeoutReal);
  if (!timeoutStat.isFile()) { throw new Error("GNU timeout is unavailable for bounded SDK production"); }
  const timeoutSha256 = fileHash(timeoutReal);
  const version = spawnSync(timeoutReal, [ "--version" ], { encoding: "utf8", timeout: 30000, maxBuffer: 64 * 1024 });
  if (version.error || version.status !== 0 || !((version.stdout || "") + (version.stderr || "")).includes("GNU coreutils")) {
    throw new Error("Bounded SDK production requires GNU coreutils timeout");
  }
  const seconds = Math.max(1, Math.ceil(timeoutMs / 1000)), command = spawnSync(timeoutReal,
    [ "--signal=TERM", "--kill-after=5s", seconds + "s", process.execPath, path.join(repo, script), ...args ],
    { cwd: repo, env: environment, stdio: "inherit", timeout: timeoutMs + 10000 });
  if (command.error || command.signal || command.status !== 0) {
    throw new Error("Bounded SDK producer failed: " + script + (command.status === 124 ? " (deadline)" : ""), { cause: command.error });
  }
  if (timeoutSha256 !== fileHash(timeoutPath)) { throw new Error("GNU timeout changed during SDK production"); }
  return { timeoutPath: timeoutReal, timeoutSha256 };
}

module.exports = { ciSuffix, validCiSuffix, ciBuildJobs, ciScopedEntries, removeTree, runNode, runNodeProcessGroup, jsonHash,
  appendWorkflowFile, appendWorkflowOutputs, appendWorkflowEnv, runNativeCiCli, canonicalExecutable, boundedStepMs, ioOpenSslChildTimeout,
  canonicalRunnerTemp, applicationBuildFiles, applicationBuildName, writeApplicationBuildEvidence, releaseArtifactNames, sha256Pin, runnerPath, admitReleaseFile };
