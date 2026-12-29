"use strict";

// Prepares one native CI job (.github/workflows/native-job.yml): exports the work roots the native
// scripts derive and verify, the caller's producer pins, and the exact artifact transfer plan. Artifact
// lists name files with "@" standing for MOM_NATIVE_CI_SUFFIX, the suffix every producer embeds.
// Also owns the deadline and bounded-runner helpers the job scripts share.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"),
  { createHash } = require("node:crypto"), { TextDecoder } = require("node:util");
const { existingEntry, checkBuild, containsBuildPath, hashFileRange, hasControlChar, isSha256,
  stableBuildHash } = require("../build-source-inputs");
const { availableDiskBytes, linuxNativeSdkDiskPreflight, safeRelative, tarDigest, appendWorkflowEnv,
  appendWorkflowOutputs, boundedStepMs, canonicalRunnerTemp, ciSuffix, ciScopedEntries,
  runNativeCiCli } = require("../native-ci-job");

/** Environment name suffix -> /tmp/mom-native-<stem>-<suffix>. */
const roots = Object.freeze({
  SOURCE: "prerequisites", LINUX_SDK: "llvm21-sdk", IO_SOURCE: "io-prerequisites", IO_SDK: "io-openssl-sdk",
  HERMES_SOURCE: "hermes-prerequisites", HERMES_SDK: "hermes-sdk", ACPP_SOURCE: "acpp-prerequisites",
  LINUX_SOURCES: "linux-source-prerequisites", DPCPP_CUDA_INPUTS: "dpcpp-cuda-inputs", LINUX_DPCPP_STATIC: "linux-dpcpp-static",
  ROCM_SOURCE: "rocm-prerequisites", ROCM_COMGR_SDK: "rocm-comgr-sdk", ROCM_RESOURCES: "rocm-resources",
  ROCM_HIP_HEADERS: "rocm-hip-headers", ROCM_HOST_SDK: "rocm-host-sdk", ZSTD_SOURCE: "zstd-prerequisites", ZSTD_SDK: "zstd-sdk",
  OPENMP_SDK: "openmp-sdk", ACPP_CUDA_HIP_SDK: "acpp-cuda-hip-sdk", NVRTC_LINUX_SOURCE: "nvrtc-linux-prerequisites",
  NVRTC_LINUX_SDK: "nvrtc-linux-sdk", NVRTC_LINUX_126_SOURCE: "nvrtc-linux-12.6-prerequisites",
  NVRTC_LINUX_126_SDK: "nvrtc-linux-12.6-sdk", CUDA_IMAGES: "cuda-images", LINUX_SDK_DESCRIPTOR: "linux-sdk-descriptor",
  NVRTC_WINDOWS_SOURCE: "nvrtc-windows-prerequisites", NVRTC_WINDOWS_SDK: "nvrtc-windows-sdk",
  WINDOWS_LLVM: "windows-llvm21",
  LINUX_SYSROOT: "linux-sysroot",
});
const maxUploads = 4, repo = path.resolve(__dirname, "../..");

/** Derive the work roots; a GPU factory job also gets its profile-specific root.
 * @param {NodeJS.ProcessEnv} environment @returns {Record<string, string>} */
function nativeCiEnvironment(environment) {
  const suffix = ciSuffix(environment), profile = environment["MOM_NATIVE_WINDOWS_GPU_PROFILE"] || "";
  if (!/^[a-z-]{0,32}$/.test(profile)) { throw new Error("Native CI GPU profile is malformed"); }
  const values = Object.fromEntries(Object.entries(roots).map(([ name, stem ]) =>
    [ "MOM_NATIVE_" + name + "_DIR", "/tmp/mom-native-" + stem + "-" + suffix ]));
  return profile ? { ...values,
    MOM_NATIVE_WINDOWS_GPU_DIR: `/tmp/mom-native-windows-gpu-${profile}-${suffix}` } : values;
}

/** Parse caller pins: one KEY=value per line; values come from producer job outputs and must be present.
 * @param {string} text */
function parsePins(text) {
  /** @type {Record<string, string>} */
  const pins = {};
  for (const line of text.split("\n").map(row => row.trim()).filter(Boolean)) {
    const match = /^(MOM_[A-Z0-9_]+)=(\S.*)$/.exec(line), key = match?.[1] || "";
    if (!match || Object.hasOwn(pins, key)) { throw new Error("Native CI pin line is malformed, empty or repeated: " + line.split("=")[0]); }
    pins[key] = match[2] || "";
  }
  return pins;
}

/** Split a whitespace-separated artifact list and substitute the CI suffix.
 * @param {string} text @param {string} suffix */
function names(text, suffix) { return text.split(/\s+/).filter(Boolean).map(name => name.split("@").join(suffix)); }

/** download-artifact pattern for exact file-named artifacts. @param {string[]} files */
function downloadPattern(files) {
  if (files.some(file => !/^[A-Za-z0-9._-]+$/.test(file))) { throw new Error("Native CI download names must be plain file names"); }
  return files.length > 1 ? "{" + files.join(",") + "}" : files[0] || "";
}

/** Each upload is "file" (archive:false, artifact name == file name) or "name=path" (zip archive).
 * Relative paths are under RUNNER_TEMP. @param {string[]} rows @param {string} runnerTemp */
function uploadPlan(rows, runnerTemp) {
  if (rows.length > maxUploads) { throw new Error("Native CI jobs upload at most " + maxUploads + " artifacts"); }
  return rows.map(row => {
    // A named upload has exactly one "=" and a valid name; an unnamed one may not use globs.
    const named = row.includes("="), [ name = "", file = "", ...extra ] = named ? row.split("=") : [ "", row ];
    if (!file || extra.length || /[\s,{}]/.test(row) || (named ? !/^[A-Za-z0-9._-]+$/.test(name) : /[*?]/.test(file))) {
      throw new Error("Native CI upload is malformed: " + row);
    }
    return { name, path: path.isAbsolute(file) ? file : path.join(runnerTemp, file) };
  });
}

/** native-job.yml's MOM_CI_DEADLINE_EPOCH (job start + timeout - 300 s, Unix seconds), required to be
 * in the future. Every job script bounds its children by this one aggregate deadline.
 * @param {NodeJS.ProcessEnv} environment @param {number} [nowMs] */
function ciDeadline(environment, nowMs = Date.now()) {
  const value = environment["MOM_CI_DEADLINE_EPOCH"] || "";
  if (!/^[0-9]{10}$/.test(value) || Number(value) * 1000 <= nowMs) {
    throw new Error("MOM_CI_DEADLINE_EPOCH aggregate deadline is invalid or expired");
  }
  return Number(value);
}

/** Bound the process group with GNU timeout inside the native memory scope. The outer timeout
 * backs up a wedged wrapper. @param {string[]} command @param {number} timeoutMs
 * @param {NodeJS.ProcessEnv} env @param {typeof spawnSync} [run] */
function spawnBounded(command, timeoutMs, env, run = spawnSync) {
  const seconds = Math.floor(timeoutMs / 1000), memoryScope = path.join(repo, "scripts/run-bounded-native-ci.sh");
  return run(memoryScope, [ fs.realpathSync("/usr/bin/timeout"), "--signal=TERM", "--kill-after=5s", seconds + "s", ...command ],
    { cwd: repo, env, stdio: "inherit", timeout: timeoutMs + 10000 });
}

/** @param {string} script @param {string[]} args @param {number} timeoutMs from boundedStepMs @param {string} label */
function runBoundedNode(script, args, timeoutMs, label) {
  const result = spawnBounded([ process.execPath, path.join(repo, script), ...args ], timeoutMs, process.env);
  if (result.error || result.signal || result.status !== 0) {
    const reason = result.status === 124 ? " (deadline)" : result.signal ? " (" + result.signal + ")" : "";
    throw new Error(label + ": " + script + reason, { cause: result.error });
  }
}

/** Write the job environment and transfer plan for the workflow. A work root left by an earlier job
 * on the same runner is rejected, so every producer starts from fresh roots.
 * @param {NodeJS.ProcessEnv} environment @param {string} [temp] */
function prepareJob(environment, temp = "/tmp") {
  const envFile = environment["GITHUB_ENV"] || "", outputFile = environment["GITHUB_OUTPUT"] || "",
    runnerTemp = environment["RUNNER_TEMP"] || "", suffix = ciSuffix(environment);
  if (![ envFile, outputFile, runnerTemp ].every(file => path.isAbsolute(file))) { throw new Error("Native CI job needs GITHUB_ENV, GITHUB_OUTPUT and RUNNER_TEMP"); }
  const stale = [ ...ciScopedEntries([ temp ], suffix) ];
  if (stale.length) { throw new Error("Native CI job found work roots from an earlier job: " + stale.join(", ")); }
  const pins = parsePins(environment["NATIVE_JOB_PINS"] || ""), values = { ...nativeCiEnvironment({ ...environment, ...pins }), ...pins },
    uploads = uploadPlan(names(environment["NATIVE_JOB_UPLOAD"] || "", suffix), runnerTemp),
    diagnostics = uploadPlan(names(environment["NATIVE_JOB_DIAGNOSTICS"] || "", suffix), runnerTemp);
  if (diagnostics.length > 1 || diagnostics.some(row => !row.name)) { throw new Error("Native CI diagnostics must be one name=path entry"); }
  /** @type {Record<string, string>} */
  const outputs = { pattern: downloadPattern(names(environment["NATIVE_JOB_DOWNLOAD"] || "", suffix)),
    diagnostics_name: diagnostics[0]?.name || "", diagnostics_path: diagnostics[0]?.path || "" };
  uploads.forEach((row, index) => {
    outputs[`upload_${index + 1}`] = row.path;
    outputs[`upload_${index + 1}_name`] = row.name;
  });
  appendWorkflowEnv(environment, values);
  appendWorkflowOutputs(environment, outputs);
  return { values, outputs };
}


const maxArchiveBytes = 16 * 1024 ** 3;

/** @param {NodeJS.ProcessEnv} environment */
function childEnvironment(environment) {
  const env = { ...environment };
  for (const key of [ "GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_STEP_SUMMARY", "GITHUB_PATH", "GITHUB_STATE" ]) { delete env[key]; }
  return env;
}

/** @param {NodeJS.ProcessEnv} [environment] */
function chainContext(environment = process.env) {
  const runnerTemp = canonicalRunnerTemp(environment, "Chained CI job"), suffix = ciSuffix(environment),
    deadlineEpoch = ciDeadline(environment), output = environment["GITHUB_OUTPUT"] || "";
  const identity = fs.lstatSync(output, { bigint: true });
  checkBuild(identity.isFile() && identity.nlink === 1n && identity.size === 0n && fs.realpathSync(output) === output,
    "Chained CI job needs a fresh canonical GITHUB_OUTPUT");
  /** @param {Record<string,string>} values */
  function publish(values) {
    checkBuild(!Object.entries(values).some(([ key, value ]) =>
      key === "bundle_bytes" ? !/^[1-9][0-9]*$/.test(value) || !Number.isSafeInteger(Number(value)) : !isSha256(value)),
    "Chained CI workflow file or final output pins changed");
    ciDeadline(environment);
    appendWorkflowOutputs(environment, values, identity);
  }
  // Downstream jobs re-admit the final state against this original eight-hour run limit.
  return { suffix, runnerTemp, deadlineEpoch, runDeadlineEpoch: Math.floor(Date.now() / 1000) + 8 * 60 * 60, publish };
}

/** @typedef {ReturnType<typeof chainContext>} ChainContext */

/** Compare with the pre-link inode. Installing an exclusive link changes ctime.
 * @param {fs.BigIntStats} stat @param {fs.BigIntStats} expected */
function checkInstalled(stat, expected) {
  checkBuild(stat.isFile() && stat.dev === expected.dev && stat.ino === expected.ino && stat.nlink === 1n &&
    stat.size === expected.size && stat.mtimeNs === expected.mtimeNs && stat.mode === expected.mode,
  "Native CI final artifact changed before publication");
}

/** @param {Map<string,string>} pending @param {string} key @param {string} actual */
function verifyPin(pending, key, actual) {
  if (pending.get(key) !== actual) { throw new Error("Native CI installed artifact pins changed: " + key); }
  pending.delete(key);
}

/** Hash exactly the bounded bytes on the open descriptor. Keep the descriptor open
 * for member checks and reject concurrent writes, including same-size rewrites.
 * @param {string} file @param {fs.BigIntStats} expected @param {string} epoch
 * @param {string} key @param {Map<string,string>} pending @param {Record<string,string>} [members] */
async function verifyInstalled(file, expected, epoch, key, pending, members = {}) {
  if (fs.realpathSync(file) !== file) { throw new Error("Native CI final artifact is not canonical"); }
  const fd = fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW | fs.constants.O_NONBLOCK);
  try {
    const opened = fs.fstatSync(fd, { bigint: true });
    checkInstalled(opened, expected);
    const digest = hashFileRange(fd, 0, Number(opened.size), Buffer.allocUnsafe(256 << 10), "Native CI final artifact was truncated", () => {
      if (Date.now() >= Number(epoch) * 1000) { throw new Error("Native CI artifact verification deadline expired"); }
    });
    verifyPin(pending, key + "_sha256", digest);
    if (key === "bundle" && pending.has("bundle_bytes")) { verifyPin(pending, "bundle_bytes", String(opened.size)); }
    for (const [ name, member ] of Object.entries(members)) {
      if (!safeRelative(member)) { throw new Error("Invalid native CI archive member"); }
      // GNU tar opens an independent offset on the inherited descriptor, never the destination path.
      verifyPin(pending, name + "_sha256", await tarDigest([ "--extract", "--to-stdout", "--file=/proc/self/fd/3", "--", member ],
        {}, remaining(epoch, 5 * 60 * 1000), fd));
    }
    const after = fs.fstatSync(fd, { bigint: true });
    checkInstalled(after, opened);
    if (after.ctimeNs !== opened.ctimeNs) { throw new Error("Native CI final artifact changed during verification"); }
    return after;
  } finally { fs.closeSync(fd); }
}

/** Build the complete upload set privately, then bind every producer pin to the
 * installed files or the selected tar members.
 * @template {Record<string,string>} Files
 * @param {ChainContext} context @param {string} epoch @param {Files} files
 * @param {(staged:Files) => Record<string,string>} create
 * @param {{members?: Record<string,string>}} [evidence] */
async function sealArtifacts(context, epoch, files, create, evidence = {}) {
  const entries = Object.entries(files);
  checkBuild(entries.length && !entries.some(([ , file ]) => path.dirname(file) !== context.runnerTemp ||
    !safeRelative(path.basename(file)) || existingEntry(file)),
  "Native CI final artifacts must have fresh runner-temp paths");
  const directory = fs.mkdtempSync(path.join(context.runnerTemp, ".seal-")),
    staged = /** @type {Files} */ (Object.fromEntries(entries.map(([ key, file ]) => [ key, path.join(directory, path.basename(file)) ]))),
    installed = /** @type {Map<string, fs.BigIntStats>} */ (new Map());
  let staging = true;
  try {
    const values = { ...create(staged) }, pending = new Map(Object.entries(values));
    for (const [ key, file ] of entries) {
      const source = staged[key] || "", stat = fs.lstatSync(source, { bigint: true });
      checkBuild(stat.isFile() && stat.nlink === 1n && stat.size >= 1n && stat.size <= BigInt(maxArchiveBytes) && fs.realpathSync(source) === source,
        "Native CI staged artifact is not a bounded canonical file");
      fs.linkSync(source, file);
      installed.set(file, stat);
      fs.unlinkSync(source);
    }
    const verified = /** @type {Map<string, fs.BigIntStats>} */ (new Map());
    for (const [ key, file ] of entries) {
      const stat = installed.get(file);
      if (!stat) { throw new Error("Missing native CI artifact"); }
      verified.set(file, await verifyInstalled(file, stat, epoch, key, pending, key === "bundle" ? evidence.members : undefined));
    }
    if (pending.size) { throw new Error("Unverified native CI artifact pins"); }
    for (const [ file, stat ] of verified) {
      const current = fs.lstatSync(file, { bigint: true });
      checkInstalled(current, stat);
      if (current.ctimeNs !== stat.ctimeNs || fs.realpathSync(file) !== file) { throw new Error("Native CI artifact changed before publication"); }
    }
    fs.rmdirSync(directory);
    staging = false;
    remaining(epoch, 1000);
    context.publish(values);
  } catch (error) {
    for (const [ file, stat ] of installed) {
      try {
        const current = fs.lstatSync(file, { bigint: true, throwIfNoEntry: false });
        if (current?.ino === stat.ino && current?.dev === stat.dev) { fs.unlinkSync(file); }
      } catch (cleanup) {
        if (/** @type {NodeJS.ErrnoException} */ (cleanup).code !== "ENOENT") {
          console.error("[native-ci] Failed to roll back " + file, cleanup);
        }
      }
    }
    if (staging) {
      try { fs.rmSync(directory, { recursive: true, force: true }); } catch (cleanup) { console.error("[native-ci] Failed to clean staging directory", cleanup); }
    }
    throw error;
  }
}

/** @param {ChainContext} context @param {number} [nowMs] */
function phaseDeadline(context, nowMs = Date.now()) {
  const now = Math.floor(nowMs / 1000), epoch = Math.min(now + 55 * 60, context.deadlineEpoch, context.runDeadlineEpoch);
  if (epoch - now < 120) { throw new Error("Chained CI job deadline leaves no time for the next phase"); }
  return String(epoch);
}

/** @param {string} epoch @param {number} capMs @param {number} [reserveMs] */
function remaining(epoch, capMs, reserveMs = 0) {
  return boundedStepMs(Number(epoch) * 1000, capMs, reserveMs, "Native CI phase deadline expired");
}

/** @param {string} runnerTemp @param {number} [archiveBytes] */
function checkSpace(runnerTemp, archiveBytes = 0) {
  // Charge the additional bytes to the archive destination and keep a reserve on both filesystems.
  linuxNativeSdkDiskPreflight(archiveBytes, availableDiskBytes(runnerTemp), availableDiskBytes("/tmp"));
}

/** Keep the original private directory even as producers add new evidence.
 * @param {string} root */
function privateWorkspace(root) {
  const original = fs.lstatSync(root, { bigint: true });
  function verify() {
    const current = fs.lstatSync(root, { bigint: true });
    checkBuild(current.isDirectory() && fs.realpathSync(root) === root && (current.mode & 0o777n) === 0o700n &&
      process.getuid && current.uid === BigInt(process.getuid()) && current.dev === original.dev && current.ino === original.ino,
    "Native CI workspace is no longer the original private directory");
  }
  verify();
  return verify;
}

// Preserve a leading BOM as a literal part of the name. Invalid byte strings must never
// alias a genuine replacement character during path lookup.
const utf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
/** @param {Buffer} bytes */
function decodePath(bytes) {
  const value = utf8.decode(bytes);
  if (!bytes.equals(Buffer.from(value))) { throw new Error("Invalid UTF-8 path in native CI inventory"); }
  return value;
}

/** A streaming digest binds names (including empty directories), links, permissions, file
 * identities and bytes. Only previously admitted inputs may link between roots. Never
 * traverse a link while enumerating. Keep the LLVM state transport's size limits.
 * @param {string} root @param {number} deadline @param {readonly string[]} [inputs] */
function inventory(root, deadline, inputs) {
  if (!path.isAbsolute(root) || !Number.isSafeInteger(deadline) || fs.realpathSync(root) !== root) { throw new Error("Native CI inventory root is not canonical: " + root); }
  // Count the root once, then reserve each entry when discovered, including pending siblings.
  let entries = 1, payloadBytes = 0;
  const hash = createHash("sha256"), length = Buffer.alloc(4);
  /** @param {string} value */
  function field(value) {
    length.writeUInt32BE(Buffer.byteLength(value));
    hash.update(length).update(value);
  }
  /** @param {string} file @param {number} depth */
  function visit(file, depth) {
    const name = path.relative(root, file), stat = fs.lstatSync(file, { bigint: true });
    if (depth > 128 || Date.now() >= deadline || name && (!safeRelative(name) || Buffer.byteLength(name) > 4096 || hasControlChar(name))) {
      throw new Error("Native CI inventory exceeds its entry, path or time bound");
    }
    field(name);
    field([ stat.dev, stat.ino, stat.mode, stat.uid, stat.gid, stat.size, stat.mtimeNs, stat.ctimeNs ].join(":"));
    if (stat.isDirectory()) {
      // Node supports raw dirents, but the opendir typings only expose string encodings.
      const names = [], directory = fs.opendirSync(file, { encoding: /** @type {BufferEncoding} */ ("buffer") });
      try {
        for (let entry; (entry = directory.readSync());) {
          if (++entries > 500000 || Date.now() >= deadline) { throw new Error("Native CI inventory exceeds its entry or time bound"); }
          const raw = /** @type {unknown} */ (entry.name);
          if (!Buffer.isBuffer(raw)) { throw new Error("Native CI directory did not supply raw names"); }
          names.push(raw);
        }
      } finally { directory.closeSync(); }
      for (const item of names.sort(Buffer.compare)) { visit(path.join(file, decodePath(item)), depth + 1); }
      const after = fs.lstatSync(file, { bigint: true });
      checkBuild(stat.ino === after.ino && stat.dev === after.dev && stat.ctimeNs === after.ctimeNs && stat.mode === after.mode,
        "Native CI directory changed during inventory");
      return;
    }
    payloadBytes += Number(stat.size);
    checkBuild(stat.nlink === 1n && stat.size <= BigInt(maxArchiveBytes) && Number.isSafeInteger(payloadBytes) && payloadBytes <= 64 * 1024 ** 3,
      "Native CI inventory contains an aliased or oversized input");
    if (stat.isSymbolicLink()) {
      const target = decodePath(fs.readlinkSync(file, { encoding: "buffer" }));
      checkBuild(target && Buffer.byteLength(target) <= 4096 && !hasControlChar(target) && (inputs || !path.isAbsolute(target)),
        "Invalid native CI symlink target: " + file);
      const resolved = fs.realpathSync(file);
      checkBuild((inputs || [ root ]).some(base => containsBuildPath(base, resolved)),
        "Native CI symlink escapes the admitted tree: " + file);
      field(target);
    } else if (stat.isFile()) {
      field(stableBuildHash(file, stat, "Native CI file changed during inventory: " + file));
    } else { throw new Error("Native CI inventory contains a special file"); }
  }
  visit(root, 0);
  const archiveUpperBound = payloadBytes + entries * 8192;
  if (!Number.isSafeInteger(archiveUpperBound) || Date.now() >= deadline || !inputs && archiveUpperBound > maxArchiveBytes) {
    throw new Error("Native CI state exceeds its time or bounded archive size");
  }
  return { digest: hash.digest("hex"), payloadBytes, archiveUpperBound };
}

/** Capture once outside the child's writable state, then check against the original pins.
 * @param {string[]} files @param {string} epoch */
function pinInputs(files, epoch) {
  const pins = files.map(file => inventory(file, Number(epoch) * 1000, files).digest);
  return (/** @type {string} */ deadline) => {
    for (const [ index, file ] of files.entries()) {
      checkBuild(inventory(file, Number(deadline) * 1000, files).digest === pins[index],
        "Native CI input inventory changed: " + file);
    }
  };
}

/** @param {ChainContext} context @param {NodeJS.ProcessEnv} environment */
function windowsPhaseEnvironment(context, environment) {
  return { ...environment, MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: String(context.runDeadlineEpoch),
    MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: phaseDeadline(context),
    MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(context.runnerTemp, "mom-native-windows-llvm21-descriptor-" + context.suffix) };
}

module.exports = { roots, nativeCiEnvironment, parsePins, names, downloadPattern, uploadPlan, prepareJob, ciDeadline, boundedStepMs, spawnBounded, runBoundedNode,
  windowsPhaseEnvironment, chainContext, childEnvironment, sealArtifacts, privateWorkspace, phaseDeadline, remaining, checkSpace, inventory, pinInputs };

runNativeCiCli(require.main === module, args => {
  if (args.length) { throw new Error("Usage: job.js (inside a native workflow job)"); }
  prepareJob(process.env);
});
