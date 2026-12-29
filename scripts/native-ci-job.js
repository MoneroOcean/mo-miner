"use strict";

// Shared helpers for native CI jobs. Work roots and same-run artifacts carry one fixed suffix instead
// of the GitHub run identity, so "Re-run failed jobs" and restored caches see the same absolute paths
// and artifact names as the first attempt. Hosted runners start empty; a root left by an earlier job
// on the same machine is rejected when the next job starts.
const fs = require("node:fs"), path = require("node:path"), { spawn, spawnSync } = require("node:child_process"),
  { createHash } = require("node:crypto"), { once } = require("node:events"),
  { pipeline } = require("node:stream/promises");
const { buildScopes, hasBuildScope, isPlainDirectory, isPlainFile, existingEntry, checkCommand, boundedInteger,
  checkBuild, relativeMember, fileHash, isSha256, readBuildJsonSnapshot, sha256Text, verifyFileSnapshot, invokeCli,
  writeJsonExclusive } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;

/** The work-root suffix the workflow exports (`ci`); test fixtures pass a unique value to stay isolated.
 * @param {NodeJS.ProcessEnv} [environment] */
function ciSuffix(environment = process.env) {
  const suffix = environment["MOM_NATIVE_CI_SUFFIX"] || "";
  if (!validCiSuffix(suffix)) { throw new Error("Native CI needs a plain MOM_NATIVE_CI_SUFFIX"); }
  return suffix;
}

/** @param {unknown} value @returns {value is string} */
function validCiSuffix(value) { return typeof value === "string" && /^[a-z0-9][a-z0-9-]{0,39}$/.test(value); }

const applicationReceipts = Object.freeze({
  config: "application-config.json", entrypointReceipt: "entrypoint.json", producerReceipt: "result.json",
});
const applicationBuildFiles = Object.freeze([ ...Object.values(applicationReceipts), "handoff.json" ].sort());

/** Producers and both consumers use the same target triple and receipt filenames.
 * @param {"linux"|"windows"} platform */
function applicationTarget(platform) {
  return platform === "windows" ? "x86_64-pc-windows-msvc" : "x86_64-unknown-linux-gnu";
}

/** Build, seal and late packaging independently derive these original paths.
 * @param {"linux" | "windows"} platform @param {string} temp @param {string} suffix */
function applicationFiles(platform, temp, suffix) {
  const windows = platform === "windows",
    output = windows ? path.join(temp, "native-windows-application-output-" + suffix) : path.join("/tmp", "mom-native-linux-application-" + suffix),
    configFile = path.join(temp, (windows ? "native-windows-application-config-" : "native-linux-assembly-config-") + suffix + ".json");
  return { output, configFile, executable: path.join(output, windows ? "mom.exe" : "mom"),
    resultFile: path.join(output, applicationReceipts.producerReceipt), entrypoint: path.join(output, applicationReceipts.entrypointReceipt) };
}

/** Seal the three already-admitted receipts in their producer's copy order.
 * @param {{platform:"linux"|"windows",evidenceName:string,archive:string,remainingMs:()=>number,
 * artifact:ReturnType<typeof import("./build-source-inputs").regularFileSnapshot>,gpuHandoffs?:unknown,
 * config:[string,string],producer:[string,string],entrypoint:[string,string]}} plan */
function sealApplicationEvidence(plan) {
  const { platform, evidenceName, archive, remainingMs, artifact, config, producer, entrypoint } = plan,
    windows = platform === "windows",
    handoff = { version: 1, format: `mom-${platform}-application-build-handoff-v1`, target: applicationTarget(platform),
      artifact: { file: windows ? "mom.exe" : "mom", bytes: artifact.size, sha256: artifact.sha256 },
      config: { file: applicationReceipts.config, sha256: config[1] },
      producerReceipt: { file: applicationReceipts.producerReceipt, sha256: producer[1] },
      entrypointReceipt: { file: applicationReceipts.entrypointReceipt, sha256: entrypoint[1] },
      ...(windows ? { gpuHandoffs: plan.gpuHandoffs } : {}), ...buildScopes.buildOnly };
  /** @type {[string, {file:string,sha256:string}]} */
  const result = [ producer[0], handoff.producerReceipt ];
  /** @type {typeof result} */
  const entry = [ entrypoint[0], handoff.entrypointReceipt ];
  const digest = writeApplicationBuildEvidence({ evidenceName, archive, remainingMs, handoff,
    evidence: [[ config[0], handoff.config ], ...(windows ? [ result, entry ] : [ entry, result ]) ]});
  verifyFileSnapshot(artifact, (windows ? "Windows" : "Linux") + " application runtime executable", (1 << 30) - 1);
  return digest;
}

/** @param {any} handoff @param {{platform:"linux"|"windows",binary:string,rawSha256:string}} plan @param {number} bytes */
function matchesApplicationBuild(handoff, plan, bytes) {
  return handoff.version === 1 && handoff.format === `mom-${plan.platform}-application-build-handoff-v1` &&
    handoff.target === applicationTarget(plan.platform) &&
    hasBuildScope(handoff, buildScopes.buildOnly) && handoff.artifact?.file === plan.binary &&
    handoff.artifact.sha256 === plan.rawSha256 && handoff.artifact.bytes === bytes;
}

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
  ensure(fileHash(file) === digest && !evidence.some(([ source, pin ]) => fileHash(source) !== pin.sha256),
    "Application evidence changed during sealing");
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

/** A same-run DPC++ producer must have consumed this exact source artifact, not another tar.
 * @param {string} file @param {string} manifestSha256 @param {string} sourceSha256 */
function dpcppCudaManifest(file, manifestSha256, sourceSha256) {
  ensure([ manifestSha256, sourceSha256 ].every(isSha256), "DPC++ input manifest differs from its external pin");
  const { value: manifest } = readBuildJsonSnapshot(file, undefined,
    { sha256: manifestSha256, message: "DPC++ input manifest differs from its external pin" });
  ensure(manifest.source?.tarSha256 === sourceSha256, "DPC++ inputs consumed a different source artifact");
  return manifest;
}

/** Verify RUNNER_TEMP is a canonical absolute directory. @param {NodeJS.ProcessEnv} env @param {string} [label] */
function canonicalRunnerTemp(env, label = "Native CI job") {
  const runnerTemp = env["RUNNER_TEMP"] || "";
  const stat = path.isAbsolute(runnerTemp) ? existingEntry(runnerTemp) : undefined;
  ensure(stat && isPlainDirectory(stat) && fs.realpathSync(runnerTemp) === runnerTemp,
    label + " needs a canonical RUNNER_TEMP");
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
  checkCommand(result, () => "Native CI command failed: " + file + (result.signal ? " (" + result.signal + ")" : ""));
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
  ensure(output && stat && isPlainFile(stat) && stat.nlink === 1n && lines.length &&
    !lines.some(([ key, value ]) => !keyPattern.test(key) || typeof value !== "string" || /[\r\n\0]/.test(value)),
  `Native CI workflow ${envVar} requires an existing regular ${envVar} file and one or more plain keys with single-line values`);
  const fd = fs.openSync(output, fs.constants.O_WRONLY | fs.constants.O_APPEND | (fs.constants.O_NOFOLLOW || 0) | (fs.constants.O_NONBLOCK || 0));
  try {
    const opened = fs.fstatSync(fd, { bigint: true }), beforeSize = Number(opened.size);
    ensure(opened.isFile() && opened.nlink === 1n && Number.isSafeInteger(beforeSize) && opened.dev === stat.dev && opened.ino === stat.ino &&
      (!expected || (opened.dev === expected.dev && opened.ino === expected.ino && opened.ctimeNs === expected.ctimeNs &&
        opened.size === expected.size && fs.realpathSync(output) === output)),
    `Native CI workflow ${envVar} changed before append`);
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

/** Dispatch a single workflow command without exposing inherited properties.
 * @template T
 * @param {string[]} args @param {string} script @param {Record<string, () => T | Promise<T>>} commands
 * @param {string} [extraError] @param {string} [separator] */
function ciCommand([ command = "", ...extra ], script, commands, extraError, separator = "|") {
  if (extra.length && extraError) { throw new Error(extraError); }
  const run = typeof command === "string" && Object.hasOwn(commands, command) && commands[command];
  if (!run || extra.length) { throw new Error("Usage: " + script + " " + Object.keys(commands).join(separator)); }
  return run();
}

/** Run one native CI CLI command, synchronous or asynchronous, with the workflow's stable error prefix. A numeric
 * result becomes the exit status.
 * @param {boolean} isMain @param {(args: string[]) => unknown} action */
function runNativeCiCli(isMain, action) {
  invokeCli(isMain, args => Promise.resolve(action(args)).then(status => {
    if (typeof status === "number") { process.exitCode = status; }
  }), error => console.error("[native-ci] " + (error instanceof Error ? error.message : String(error))));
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
  ensure(/^\d{10}$/.test(deadlineEpoch) && Number.isSafeInteger(nowMs) && nowMs >= 0 &&
    Number.isSafeInteger(reserveMs) && reserveMs >= 0,
  "Native I/O/OpenSSL CI needs a valid bounded job-start deadline");
  const endMs = Number(deadlineEpoch) * 1000;
  if (endMs - nowMs > 60 * 60 * 1000) { throw new Error("Native I/O/OpenSSL deadline exceeds the 60-minute job bound"); }
  return boundedStepMs(endMs, maximumMs, reserveMs, "Native I/O/OpenSSL deadline expired before the next child stage", nowMs);
}

/** Run an SDK producer in its own process group so a bounded timeout also contains compiler children.
 * @param {string} script @param {string[]} args @param {NodeJS.ProcessEnv} environment @param {number} timeoutMs */
function runNodeProcessGroup(script, args, environment, timeoutMs) {
  const minutes = script === "scripts/build-native-dpcpp-sdk.js" ? 50 : 45;
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1000 || timeoutMs > minutes * 60 * 1000) { throw new Error("SDK producer child timeout is invalid"); }
  const timeoutPath = "/usr/bin/timeout", timeoutReal = fs.realpathSync(timeoutPath), timeoutStat = fs.statSync(timeoutReal);
  if (!timeoutStat.isFile()) { throw new Error("GNU timeout is unavailable for bounded SDK production"); }
  const timeoutSha256 = fileHash(timeoutReal);
  const version = spawnSync(timeoutReal, [ "--version" ], { encoding: "utf8", timeout: 30000, maxBuffer: 64 * 1024 });
  ensure(!version.error && version.status === 0 && ((version.stdout || "") + (version.stderr || "")).includes("GNU coreutils"),
    "Bounded SDK production requires GNU coreutils timeout");
  const seconds = Math.max(1, Math.ceil(timeoutMs / 1000)), command = spawnSync(timeoutReal,
    [ "--signal=TERM", "--kill-after=5s", seconds + "s", process.execPath, path.join(repo, script), ...args ],
    { cwd: repo, env: environment, stdio: "inherit", timeout: timeoutMs + 10000 });
  checkCommand(command, () => "Bounded SDK producer failed: " + script + (command.status === 124 ? " (deadline)" : ""));
  if (timeoutSha256 !== fileHash(timeoutPath)) { throw new Error("GNU timeout changed during SDK production"); }
  return { timeoutPath: timeoutReal, timeoutSha256 };
}

const tar = "/usr/bin/tar", temp = "/tmp";

const linuxNativeBuildReserveBytes = 4 * 1024 * 1024 * 1024;

/** Never let the caller inject tar flags, including into member checks.
 * @param {NodeJS.ProcessEnv} [environment] */
function tarEnvironment(environment = process.env) {
  const env = { ...environment };
  delete env["TAR_OPTIONS"];
  return env;
}

/** @param {string} root @param {string[]} paths @param {boolean} [omitAccessTimes] */
function createTarArgs(root, paths, omitAccessTimes = false) {
  return [ "--create", "--file=-", "--format=posix", "--numeric-owner",
    ...(omitAccessTimes ? [ "--pax-option=delete=atime,delete=ctime" ] : []), "--directory", root, "--", ...paths ];
}

/** Stream an archive or a selected member of an already-open archive through SHA-256.
 * @param {string[]} args @param {NodeJS.ProcessEnv} environment @param {number} timeout @param {number} [fd] */
async function tarDigest(args, environment, timeout, fd) {
  const hash = createHash("sha256"), child = spawn(tar, args, { env: tarEnvironment(environment),
    stdio: [ "ignore", "pipe", "inherit", fd ?? "ignore" ], timeout, killSignal: "SIGKILL" });
  if (!child.stdout) { throw new Error("Missing native CI tar stream"); }
  const [ status ] = await Promise.all([ once(child, "close"), pipeline(child.stdout, hash) ]);
  if (status[0] !== 0 || status[1]) { throw new Error("Native CI tar digest failed"); }
  return hash.digest("hex");
}

/** @param {string} name */
function safeRelative(name) { return relativeMember(name, 4096); }

/** Admit an existing directory by its exact canonical absolute path: no symlink, redirected
 * parent or unnormalized spelling, so later path.join results stay inside the admitted tree.
 * @param {unknown} value @param {string} label @returns {string} */
function canonicalDirectory(value, label) {
  ensure(typeof value === "string" && path.isAbsolute(value) && path.resolve(value) === value && !/[\r\n\0]/.test(value),
    label + " must be an absolute canonical directory");
  const stat = fs.lstatSync(value);
  if (!isPlainDirectory(stat) || fs.realpathSync(value) !== value) { throw new Error(label + " is redirected or not a directory"); }
  return value;
}

/** @param {string} command @param {string[]} args @param {number} timeout @param {number} [maxBuffer] */
function runTar(command, args, timeout = 30 * 60 * 1000, maxBuffer = 128 << 20) {
  const result = spawnSync(tar, args, { env: tarEnvironment(), encoding: "utf8", timeout, maxBuffer });
  checkCommand(result, () => "Native CI tar " + command + " failed" + (result.stderr ? ": " + result.stderr.slice(0, 2048) : ""));
  return result.stdout || "";
}

/** @param {string} base @param {string[]} paths */
function archivePaths(base, paths) {
  const resolved = fs.realpathSync(base);
  ensure(Array.isArray(paths) && paths.length && paths.length <= 512 && new Set(paths).size === paths.length &&
    paths.every(safeRelative) && paths.reduce((bytes, name) => bytes + Buffer.byteLength(name) + 1, 0) <= (128 << 10),
  "Native CI tar needs a bounded set of exact relative state paths");
  ensure(paths.length <= 8 || paths.every(name => fs.lstatSync(path.resolve(resolved, ...name.split("/"))).isFile()),
    "Native CI tar permits more than eight inputs only as an explicit regular-file selection");
  const roots = new Set(paths.map(name => name.split("/")[0] || ""));
  if (roots.size > 8) { throw new Error("Native CI tar input exceeds the eight-root limit"); }
  for (const name of paths) {
    const item = path.resolve(resolved, ...name.split("/")), relative = path.relative(resolved, item), stat = fs.lstatSync(item);
    ensure(!path.isAbsolute(relative) && relative !== ".." && !relative.startsWith(".." + path.sep) && !stat.isSymbolicLink() &&
      (stat.isDirectory() || stat.isFile()) && fs.realpathSync(item) === item,
    "Native CI tar input escaped or is not a canonical regular state path: " + name);
  }
  return resolved;
}

/** @param {string} archive @param {string} base @param {string[]} paths @param {number} [timeoutMs]
 * @param {{omitAccessTimes?:boolean}} [options] @returns {{bytes: number}} */
function packState(archive, base, paths, timeoutMs = 30 * 60 * 1000, options = {}) {
  if (!boundedInteger(timeoutMs, 1, 30 * 60 * 1000)) { throw new Error("Native CI tar timeout is outside the bounded range"); }
  if (!path.isAbsolute(archive) || /[\r\n\0]/.test(archive)) { throw new Error("Native CI tar output must be an absolute path"); }
  const root = archivePaths(base, paths), parent = fs.realpathSync(path.dirname(archive)), target = path.join(parent, path.basename(archive));
  // A sibling under the base is safe; only selected inputs could recursively include the output.
  ensure(target === path.resolve(archive) && !paths.some(name => {
    const input = path.join(root, name); return target === input || target.startsWith(input + path.sep);
  }) && !existingEntry(target),
  "Native CI tar output must be new and outside its inputs");
  const fd = fs.openSync(target, fs.constants.O_CREAT | fs.constants.O_EXCL | fs.constants.O_WRONLY, 0o600);
  try {
    const result = spawnSync(tar, createTarArgs(root, paths, options.omitAccessTimes),
      { env: tarEnvironment(), stdio: [ "ignore", fd, "inherit" ], timeout: timeoutMs });
    checkCommand(result, "Native CI tar create failed");
  } catch (error) {
    fs.closeSync(fd);
    fs.unlinkSync(target);
    throw error;
  }
  fs.closeSync(fd);
  const stat = fs.lstatSync(target);
  if (!isPlainFile(stat)) { throw new Error("Native CI tar output is not a regular file"); }
  return { bytes: stat.size };
}

/** Verify the tar against the roots that were just packed. Recompute each timeout at the
 * start of its own pass when the job has an aggregate deadline.
 * @param {string} archive @param {string} base @param {string[]} roots
 * @param {number} [packMs] @param {() => number} [listMs] */
function packListedState(archive, base, roots, packMs, listMs) {
  const { bytes } = packState(archive, base, roots, packMs);
  return { bytes, members: listState(archive, roots, listMs?.()) };
}

/** Preserve duplicates when comparing a listing to an exact manifest.
 * @param {string[]} names */
function sortedMembers(names) {
  return names.map(name => name.endsWith("/") ? name.slice(0, -1) : name).sort();
}

/** A tree archive includes directory entries. Explicit file selections can omit those
 * directories, but may never add an unrelated path. @param {string[]} files */
function memberTree(files) {
  const members = new Set(files);
  for (const file of files) {
    for (let parent = path.posix.dirname(file); parent !== "."; parent = path.posix.dirname(parent)) {
      if (members.has(parent)) { break; }
      members.add(parent);
    }
  }
  return members;
}

/** @param {string} archive @param {string[]} expectedRoots @param {number} [timeoutMs] @returns {string[]} */
function listState(archive, expectedRoots, timeoutMs = 5 * 60 * 1000) {
  ensure(boundedInteger(timeoutMs, 1000, 30 * 60 * 1000), "Native CI tar listing timeout is outside the bounded range");
  const listing = runTar("list", [ "--list", "--file", archive, "--quoting-style=literal" ], timeoutMs);
  ensure(listing.length <= 128 << 20 && !listing.includes("\0") && !/(^|\n)\.[/\n]/.test(listing),
    "Native CI tar member list is invalid or excessive");
  const names = listing.split("\n").filter(Boolean), roots = new Set();
  if (!names.length || names.length > 500000) { throw new Error("Native CI tar member count is invalid"); }
  for (const member of names) {
    const name = member.endsWith("/") ? member.slice(0, -1) : member;
    if (!safeRelative(name)) { throw new Error("Unsafe native CI tar member path"); }
    roots.add(name.split("/")[0] || "");
  }
  const expected = [ ...new Set(expectedRoots) ].sort();
  if (!expected.length || expected.some(name => !safeRelative(name) || name.includes("/")) ||
      [ ...roots ].sort().join("\0") !== expected.join("\0")) { throw new Error("Native CI tar has unexpected state roots"); }
  return names;
}

/** Extract a same-run state tar into a temporary directory, then rename selected verified roots
 * to their original absolute /tmp names. GNU tar's `--same-permissions` preserves 0444 receipts.
 * @param {string} archive @param {string} base @param {string[]} expectedRoots @param {string[]} [restoreRoots] @param {number} [timeoutMs] */
function extractState(archive, base, expectedRoots, restoreRoots = expectedRoots, timeoutMs = 30 * 60 * 1000) {
  ensure(boundedInteger(timeoutMs, 1000, 30 * 60 * 1000),
    "Native CI tar extraction timeout is outside the bounded range");
  const deadline = Date.now() + timeoutMs;
  const root = fs.realpathSync(base), stat = fs.lstatSync(archive);
  ensure(isPlainFile(stat) && expectedRoots.length && expectedRoots.length <= 8 &&
    new Set(expectedRoots).size === expectedRoots.length && !expectedRoots.some(name => !safeRelative(name) || name.includes("/")) &&
    Array.isArray(restoreRoots) && restoreRoots.length && restoreRoots.length <= expectedRoots.length &&
    new Set(restoreRoots).size === restoreRoots.length && !restoreRoots.some(name => !expectedRoots.includes(name)),
  "Native CI tar input or expected roots are invalid");
  listState(archive, expectedRoots, Math.min(5 * 60 * 1000, timeoutMs));
  for (const name of restoreRoots) {
    ensure(!existingEntry(path.join(root, name)), "Native CI state restore refuses an existing path: " + name);
  }
  const staging = fs.mkdtempSync(path.join(root, ".native-ci-restore-"));
  try {
    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) { throw new Error("Native CI tar extraction deadline expired during listing"); }
    runTar("extract", [ "--extract", "--file", archive, "--directory", staging, "--no-same-owner", "--same-permissions", "--", ...restoreRoots ], remainingMs);
    for (const name of restoreRoots) {
      const item = path.join(staging, name), itemStat = fs.lstatSync(item);
      if (!isPlainDirectory(itemStat)) { throw new Error("Native CI tar root is not a real directory: " + name); }
    }
    for (const name of restoreRoots) { fs.renameSync(path.join(staging, name), path.join(root, name)); }
  } finally {
    fs.rmSync(staging, { recursive: true, force: true });
  }
}

/** Bound expanded input size before extraction. A member list also requires exact names and
 * regular files or directories in the same verbose listing used to count bytes.
 * @param {string} archive @param {number | string[]} expectedMembers @param {number} [timeoutMs] */
function tarExpandedBytes(archive, expectedMembers, timeoutMs = 15 * 60 * 1000) {
  ensure(boundedInteger(timeoutMs, 1000, 15 * 60 * 1000),
    "Native CI tar size-listing timeout is outside the bounded range");
  const names = Array.isArray(expectedMembers) ? expectedMembers : null,
    count = typeof expectedMembers === "number" ? expectedMembers : names?.length ?? 0;
  ensure(boundedInteger(count, 1, 500000), "Native CI tar size-listing member count is outside the bounded range");
  const listing = runTar("list", [ "--list", "--verbose", "--numeric-owner", "--full-time", "--quoting-style=literal", "--file", archive ],
      timeoutMs, names ? 8 << 20 : 128 << 20),
    lines = listing.split("\n").filter(Boolean);
  if (lines.length !== count) { throw new Error("Native SDK tar size listing differs from its admitted member list"); }
  let total = 0n;
  for (const [ index, line ] of lines.entries()) {
    const match = /^\S+\s+\S+\s+(\d+)\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\s+(.*))?$/.exec(line);
    if (!match) { throw new Error("Native SDK tar size listing is malformed"); }
    if (names) {
      const name = names[index] || "", directory = name.endsWith("/");
      ensure(name && line[0] === (directory ? "d" : "-") &&
        (match[2] === name || (directory && match[2] === name.slice(0, -1))),
      "Native CI tar contains a link, special file or ambiguous member listing");
    }
    total += BigInt(match[1] || "0");
  }
  if (total > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error("Native SDK tar expanded size exceeds the safe limit");
  }
  return Number(total);
}

/** Admit a release artifact containing one state directory and its exact files before extraction.
 * @param {string} archive @param {string} root @param {readonly string[]} files @param {number} maximumBytes
 * @param {number} [timeoutMs] */
function admitStateMembers(archive, root, files, maximumBytes, timeoutMs = 60000) {
  const members = listState(archive, [ root ], timeoutMs),
    actual = sortedMembers(members),
    expected = [ root, ...files.map(name => root + "/" + name) ].sort();
  if (actual.join("\0") !== expected.join("\0")) { throw new Error(archive + " has missing or unexpected members"); }
  if (!Number.isSafeInteger(maximumBytes) || maximumBytes < 1 || tarExpandedBytes(archive, members, timeoutMs) > maximumBytes) {
    throw new Error(archive + " exceeds its bounded expansion limit");
  }
}

/** Admit a downloaded same-run archive: a single-link, canonical, bounded regular file whose bytes
 * match its external SHA-256 pin. @param {string} file @param {string} sha256 */
function admitPinnedArchive(file, sha256) {
  const stat = fs.lstatSync(file);
  if (!stat.isFile() || stat.nlink !== 1 || stat.size < 1 || stat.size > 16 * 1024 ** 3 ||
      fs.realpathSync(file) !== file || !/^[a-f0-9]{64}$/.test(sha256) || fileHash(file) !== sha256) {
    throw new Error("Native CI input archive differs from its external pin: " + path.basename(file));
  }
}

/** Restore a pinned same-run state tar holding exactly `roots` under `base`, refusing one that expands
 * past `maximumBytes` or would eat into a four-GiB free-space reserve on `base`. `stepMs(capMs)`
 * shortens each tar step's cap to what the caller's job deadline leaves.
 * @param {string} archive @param {string} sha256 @param {string[]} roots @param {string} base
 * @param {number} maximumBytes @param {(capMs: number) => number} stepMs
 * @param {{maxMembers?: number, extractCapMs?: number, sizeCapMs?: number, reverify?: boolean,
 *   checkReserve?: boolean, beforeExtract?: (expandedBytes: number) => void}} [options] */
function restorePinnedState(archive, sha256, roots, base, maximumBytes, stepMs,
  { maxMembers = 500000, extractCapMs = 10 * 60 * 1000, sizeCapMs = 5 * 60 * 1000, reverify = false,
    checkReserve = true, beforeExtract } = {}) {
  admitPinnedArchive(archive, sha256);
  const members = listState(archive, roots, stepMs(5 * 60 * 1000));
  if (!members.length || members.length > maxMembers) {
    throw new Error("Native CI input " + path.basename(archive) + " member count is outside bounds");
  }
  const expanded = tarExpandedBytes(archive, members.length, stepMs(sizeCapMs));
  if (expanded > maximumBytes || (checkReserve && expanded + 4 * 1024 ** 3 > availableDiskBytes(base))) {
    throw new Error("Native CI input " + path.basename(archive) + " exceeds its extraction bound (expanded-size bound) or four-GiB disk reserve");
  }
  if (reverify) { admitPinnedArchive(archive, sha256); }
  beforeExtract?.(expanded);
  extractState(archive, base, roots, roots, stepMs(extractCapMs));
  if (reverify) { admitPinnedArchive(archive, sha256); }
  return { members, expandedBytes: expanded };
}

/** `expandedBytes` is the conservative sum of archive member sizes; input tars already occupy disk.
 * The app stage rechecks the free-space reserve after these roots have been restored.
 * @param {number} expandedBytes @param {number} tempAvailableBytes @param {number} runnerTempAvailableBytes */
function linuxNativeSdkDiskPreflight(expandedBytes, tempAvailableBytes, runnerTempAvailableBytes) {
  ensure([ expandedBytes, tempAvailableBytes, runnerTempAvailableBytes ].every(value => Number.isSafeInteger(value) && value >= 0),
    "Native SDK disk preflight needs safe nonnegative byte counts");
  const requiredTempBytes = expandedBytes + linuxNativeBuildReserveBytes;
  if (!Number.isSafeInteger(requiredTempBytes) || tempAvailableBytes < requiredTempBytes ||
      runnerTempAvailableBytes < linuxNativeBuildReserveBytes) {
    throw new Error("Insufficient disk for expanded native SDK inputs plus the bounded application-build reserve");
  }
  return { expandedInputBytes: expandedBytes, buildReserveBytes: linuxNativeBuildReserveBytes,
    requiredTempBytes, availableTempBytes: tempAvailableBytes, availableRunnerTempBytes: runnerTempAvailableBytes };
}

/** Read filesystem availability without rounding away the build reserve. @param {string} directory */
function availableDiskBytes(directory) {
  const stat = fs.statfsSync(directory, { bigint: true });
  if (stat.bsize <= 0n) { throw new Error("Cannot determine native SDK filesystem block size"); }
  const bytes = stat.bavail * stat.bsize;
  if (bytes > BigInt(Number.MAX_SAFE_INTEGER)) { return Number.MAX_SAFE_INTEGER; }
  return Number(bytes);
}

/** Pack one component directory into `archive` and verify exact sorted member closure and expanded-byte ceiling.
 * @param {string} archive @param {string} root @param {Iterable<string>} expectedMembers @param {number} maxExpandedBytes
 * @param {string} message @param {number} [createTimeout] @param {() => number} [stepTimeout] */
function sealComponentTar(archive, root, expectedMembers, maxExpandedBytes, message, createTimeout, stepTimeout) {
  const name = path.basename(root), { bytes, members } = packListedState(archive, path.dirname(root), [ name ], createTimeout, stepTimeout),
    expandedBytes = tarExpandedBytes(archive, members.length, stepTimeout?.()),
    bundleSha256 = fileHash(archive);
  ensure(bytes && Number.isSafeInteger(bytes) && sortedMembers(members).join("\0") === [ ...expectedMembers ].sort().join("\0") &&
    expandedBytes >= 1 && expandedBytes <= maxExpandedBytes && isSha256(bundleSha256), message);
  return { bytes, members, expandedBytes, bundleSha256 };
}


module.exports = { admitPinnedArchive, admitStateMembers, availableDiskBytes, canonicalDirectory,
  extractState, linuxNativeBuildReserveBytes, linuxNativeSdkDiskPreflight, listState, createTarArgs, memberTree,
  sortedMembers, packListedState, packState, restorePinnedState, runTar, safeRelative, sealComponentTar, tar,
  tarDigest, tarExpandedBytes, temp, ciCommand, ciSuffix, validCiSuffix, ciBuildJobs, dpcppCudaManifest, ciScopedEntries, removeTree, runNode, runNodeProcessGroup, jsonHash,
  appendWorkflowFile, appendWorkflowOutputs, appendWorkflowEnv, runNativeCiCli, canonicalExecutable, boundedStepMs, ioOpenSslChildTimeout,
  applicationFiles, applicationReceipts, sealApplicationEvidence, matchesApplicationBuild, canonicalRunnerTemp, applicationBuildFiles, applicationBuildName, writeApplicationBuildEvidence, releaseArtifactNames, sha256Pin, runnerPath, admitReleaseFile };
