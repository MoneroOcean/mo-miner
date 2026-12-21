"use strict";

// Same-runner phases share a private work root. Only the parent holds the admission
// digests and the workflow output channel. A failed chain cannot be resumed.
const fs = require("node:fs"), path = require("node:path"), { createHash } = require("node:crypto");
const { TextDecoder } = require("node:util");
const { containsBuildPath, hasControlChar, isSha256, stableBuildHash } = require("../build-source-inputs");
const { availableDiskBytes, linuxNativeSdkDiskPreflight, safeRelative, tarDigest } = require("../native-ci-tar");
const { ciSuffix, appendWorkflowOutputs, canonicalRunnerTemp, boundedStepMs } = require("../native-ci-job");
const { ciDeadline } = require("./job");
const { jitBuildStages } = require("../native-jit-stages");

const jitPhases = Object.freeze([ "configure", ...jitBuildStages ]);
const linuxJitPhases = Object.freeze([ ...jitPhases, "static-dpcpp" ]);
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
  if (!identity.isFile() || identity.nlink !== 1n || identity.size !== 0n || fs.realpathSync(output) !== output) {
    throw new Error("Chained CI job needs a fresh canonical GITHUB_OUTPUT");
  }
  /** @param {Record<string,string>} values */
  function publish(values) {
    if (Object.entries(values).some(([ key, value ]) =>
      key === "bundle_bytes" ? !/^[1-9][0-9]*$/.test(value) || !Number.isSafeInteger(Number(value)) : !isSha256(value))) {
      throw new Error("Chained CI workflow file or final output pins changed");
    }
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
  if (!stat.isFile() || stat.dev !== expected.dev || stat.ino !== expected.ino || stat.nlink !== 1n ||
      stat.size !== expected.size || stat.mtimeNs !== expected.mtimeNs || stat.mode !== expected.mode) {
    throw new Error("Native CI final artifact changed before publication");
  }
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
    const size = Number(opened.size), hash = createHash("sha256"), buffer = Buffer.allocUnsafe(256 << 10);
    for (let offset = 0; offset < size;) {
      if (Date.now() >= Number(epoch) * 1000) { throw new Error("Native CI artifact verification deadline expired"); }
      const bytes = fs.readSync(fd, buffer, 0, Math.min(size - offset, buffer.length), offset);
      if (!bytes) { throw new Error("Native CI final artifact was truncated"); }
      hash.update(buffer.subarray(0, bytes));
      offset += bytes;
    }
    verifyPin(pending, key + "_sha256", hash.digest("hex"));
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
 * installed files, the selected tar members, or the original Windows JIT config.
 * @template {Record<string,string>} Files
 * @param {ChainContext} context @param {string} epoch @param {Files} files
 * @param {(staged:Files) => Record<string,string>} create
 * @param {{members?: Record<string,string>, config?: string}} [evidence] */
async function sealArtifacts(context, epoch, files, create, evidence = {}) {
  const entries = Object.entries(files);
  if (!entries.length || entries.some(([ , file ]) => path.dirname(file) !== context.runnerTemp ||
      !safeRelative(path.basename(file)) || fs.lstatSync(file, { throwIfNoEntry: false }))) {
    throw new Error("Native CI final artifacts must have fresh runner-temp paths");
  }
  const directory = fs.mkdtempSync(path.join(context.runnerTemp, ".seal-")),
    staged = /** @type {Files} */ (Object.fromEntries(entries.map(([ key, file ]) => [ key, path.join(directory, path.basename(file)) ]))),
    installed = /** @type {Map<string, fs.BigIntStats>} */ (new Map());
  let staging = true;
  try {
    const values = { ...create(staged) }, pending = new Map(Object.entries(values));
    for (const [ key, file ] of entries) {
      const source = staged[key] || "", stat = fs.lstatSync(source, { bigint: true });
      if (!stat.isFile() || stat.nlink !== 1n || stat.size < 1n || stat.size > BigInt(maxArchiveBytes) || fs.realpathSync(source) !== source) {
        throw new Error("Native CI staged artifact is not a bounded canonical file");
      }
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
    if (evidence.config) {
      const stat = fs.lstatSync(evidence.config, { bigint: true });
      if (stat.size < 1n || stat.size > (8n << 20n)) { throw new Error("Windows JIT config size is invalid"); }
      verified.set(evidence.config, await verifyInstalled(evidence.config, stat, epoch, "config", pending));
    }
    if (pending.size) { throw new Error("Unverified native CI artifact pins"); }
    for (const [ file, stat ] of verified) {
      const current = fs.lstatSync(file, { bigint: true });
      checkInstalled(current, stat);
      if (current.ctimeNs !== stat.ctimeNs || fs.realpathSync(file) !== file) { throw new Error("Native CI artifact changed before publication"); }
    }
    // The Linux static SDK has no public hash channel. Its seal pin stays local.
    delete values["sdk_sha256"];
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
    if (!current.isDirectory() || fs.realpathSync(root) !== root || (current.mode & 0o777n) !== 0o700n ||
        !process.getuid || current.uid !== BigInt(process.getuid()) || current.dev !== original.dev || current.ino !== original.ino) {
      throw new Error("Native CI workspace is no longer the original private directory");
    }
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
      if (stat.ino !== after.ino || stat.dev !== after.dev || stat.ctimeNs !== after.ctimeNs || stat.mode !== after.mode) {
        throw new Error("Native CI directory changed during inventory");
      }
      return;
    }
    payloadBytes += Number(stat.size);
    if (stat.nlink !== 1n || stat.size > BigInt(maxArchiveBytes) || !Number.isSafeInteger(payloadBytes) || payloadBytes > 64 * 1024 ** 3) {
      throw new Error("Native CI inventory contains an aliased or oversized input");
    }
    if (stat.isSymbolicLink()) {
      const target = decodePath(fs.readlinkSync(file, { encoding: "buffer" }));
      if (!target || Buffer.byteLength(target) > 4096 || hasControlChar(target) || !inputs && path.isAbsolute(target)) {
        throw new Error("Invalid native CI symlink target: " + file);
      }
      const resolved = fs.realpathSync(file);
      if (!(inputs || [ root ]).some(base => containsBuildPath(base, resolved))) {
        throw new Error("Native CI symlink escapes the admitted tree: " + file);
      }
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
      if (inventory(file, Number(deadline) * 1000, files).digest !== pins[index]) {
        throw new Error("Native CI input inventory changed: " + file);
      }
    }
  };
}

/** @param {ChainContext} context @param {NodeJS.ProcessEnv} environment */
function windowsPhaseEnvironment(context, environment) {
  return { ...environment, MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: String(context.runDeadlineEpoch),
    MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: phaseDeadline(context),
    MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(context.runnerTemp, "mom-native-windows-llvm21-descriptor-" + context.suffix) };
}

module.exports = { windowsPhaseEnvironment, chainContext, childEnvironment, sealArtifacts, privateWorkspace, jitPhases, linuxJitPhases, phaseDeadline, remaining, checkSpace, inventory, pinInputs };
