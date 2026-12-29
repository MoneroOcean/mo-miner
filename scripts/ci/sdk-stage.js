"use strict";

// SDK stages stored as GitHub pre-release assets and restored by SHA-256 (.github/workflows/sdk.yml, native-job.yml).
// A stage is one build-release-artifacts.yml job whose outputs depend only on pinned inputs: its uploaded files and
// step outputs are packed into one deterministic archive and recorded in scripts/sdk.lock.json by a reviewed commit.
// A job restores its stage only while every repository file the stage was built from (bindings) and every job it
// needs (deps) still has the recorded identity; otherwise it builds as before. Usage, inside native-job.yml:
//   sdk-stage.js restore | pack       sdk.yml: sdk-stage.js publish DIR
const fs = require("node:fs"), path = require("node:path"), os = require("node:os");
const { createHash } = require("node:crypto"), { spawn, spawnSync } = require("node:child_process");
const { parse } = require("yaml");
const { existingEntry, checkBuild, fileHash, scriptIdentity, sha256Text } = require("../build-source-inputs");
const { appendWorkflowOutputs, ciSuffix, runNativeCiCli } = require("../native-ci-job");
const { names } = require("./job");

const repo = path.resolve(__dirname, "../.."), format = "mom-sdk-lock-v1", miss = 3;
const lockFile = path.join(repo, "scripts/sdk.lock.json"), workflow = ".github/workflows/build-release-artifacts.yml";
const metadata = [ "stage.json", "manifest.json", "licence.json", "THIRD-PARTY-NOTICES.txt" ];

/** Stored stages by job name, with the licence findings each may carry. intelRuntime: icx-built programs contain
 * Intel's compiler runtime, redistributable under the oneAPI EULA and its credist.txt (both in THIRD-PARTY-NOTICES.txt,
 * which every stage archive carries). Vendor toolchain files and undeclared copyleft libraries are refused. rocm-host
 * (static libelf and libnuma, LGPL) and acpp-sdk, which needs it, wait for a decision on the LGPL source offer. */
const stages = Object.freeze({
  "llvm-sources": {}, "linux-sources": {}, "hermes-sources": {}, "acpp-sources": {}, "zstd-sources": {}, "rocm-sources": {},
  "linux-llvm": { intelRuntime: true }, "io-openssl": { intelRuntime: true }, "openmp-sdk": {}, "zstd-sdk": {},
  "hermes-sdk": { intelRuntime: true }, "rocm-comgr": {},
});

/** Repository files every stage depends on besides what its receipts name: the job template, the runner setup and
 * the CI drivers that call the producers. Kernel sources are never among them. */
function fixedBindings() {
  const listed = (/** @type {string} */ dir, /** @type {RegExp} */ pattern) => fs.readdirSync(path.join(repo, dir)).sort()
    .filter(name => pattern.test(name)).map(name => dir + "/" + name);
  return [ ".github/workflows/native-job.yml", ".github/actions/setup/action.yml", "scripts/install-dev.sh", "scripts/install-cutlass.sh",
    "scripts/install-nvrtc-current.sh", "scripts/run-bounded-native-ci.sh", "scripts/run-native-ci.js",
    ...listed("scripts", /^native-ci-.*\.js$/), ...listed("scripts/ci", /\.js$/).filter(name => name !== "scripts/ci/sdk-stage.js") ];
}

/** Code identity of a repository file (scriptIdentity for JavaScript), or of "job:<name>" in the build workflow.
 * @param {string} name */
function identity(name) {
  if (name.startsWith("job:")) {
    const job = parse(fs.readFileSync(path.join(repo, workflow), "utf8")).jobs?.[name.slice(4)];
    return job ? sha256Text(JSON.stringify(job)) : null;
  }
  const file = path.join(repo, name), stat = existingEntry(file);
  if (!stat?.isFile()) { return null; }
  return name.endsWith(".js") ? scriptIdentity(file, repo) : fileHash(file);
}

/** Repository names a receipt binds: sourceInputs() records and absolute checkout paths, as ops' stale check reads them.
 * Names of other trees (a ROCm source graph) are kept too; they have no repository identity and drop out of the key.
 * @param {unknown} value @param {Set<string>} found @param {string} [root] the checkout the producers ran in */
function receiptNames(value, found, root = repo) {
  const add = (/** @type {string} */ name) => {
    if (!/^(build|node_modules)\//.test(name) && !name.split("/").includes("..")) { found.add(name); }
  };
  if (typeof value === "string") { if (value.startsWith(root + "/")) { add(value.slice(root.length + 1)); } return; }
  if (!value || typeof value !== "object") { return; }
  if (!Array.isArray(value) && "files" in value && "graph" in value && value.files && value.graph && typeof value.files === "object") {
    for (const name of [ ...Object.keys(value.files), ...Object.keys(value.graph) ]) { add(name); }
    return;
  }
  for (const [ key, item ] of Object.entries(value)) {
    if (key.startsWith(root + "/")) { add(key.slice(root.length + 1)); }
    receiptNames(item, found, root);
  }
}

/** The identity of each job a stage needs: that job's stage key, or its content manifest hash. A job rebuilt in a run
 * that does not pack has neither, so its dependents rebuild too. @param {string} text toJSON(needs) */
function depIdentities(text) {
  const needs = JSON.parse(text || "{}");
  if (!needs || typeof needs !== "object" || Array.isArray(needs)) { throw new Error("SDK stage needs must be a JSON object"); }
  return Object.fromEntries(Object.keys(needs).sort().map(job => {
    const outputs = JSON.parse(needs[job]?.outputs?.json || "{}") || {};
    return [ job, typeof outputs.sdk_key === "string" ? outputs.sdk_key :
      typeof outputs.manifest_sha256 === "string" ? "manifest:" + outputs.manifest_sha256 : null ];
  }));
}

/** @param {{stage: string, bindings: Record<string, string>, deps: Record<string, string | null>}} entry */
function stageKey(entry) { return sha256Text(JSON.stringify({ format, stage: entry.stage, bindings: entry.bindings, deps: entry.deps })); }

const sha = /^[0-9a-f]{64}$/, plainName = /^[A-Za-z0-9._-]+$/;
/** Refuse a malformed lock entry before any of its names reach a command line or a path. @param {string} stage @param {any} entry */
function checkEntry(stage, entry) {
  const strings = (/** @type {any} */ map) => map && typeof map === "object" && !Array.isArray(map) && Object.values(map).every(value => typeof value === "string");
  const ok = entry && entry.stage === stage && sha.test(entry.key) && entry.key === stageKey(entry) && strings(entry.bindings) && strings(entry.deps) &&
    strings(entry.outputs) && entry.release === `sdk-${stage}-${entry.key.slice(0, 16)}` && sha.test(entry.archiveSha256) && sha.test(entry.manifestSha256) &&
    Array.isArray(entry.assets) && entry.assets.length > 0 && entry.assets.every((/** @type {any} */ asset) =>
    plainName.test(asset?.name) && Number.isSafeInteger(asset.bytes) && asset.bytes > 0 && sha.test(asset.sha256)) &&
    entry.files && Object.entries(entry.files).every(([ name, file ]) => plainName.test(name) && Number.isSafeInteger(file?.bytes) && sha.test(file?.sha256));
  if (!ok) { throw new Error("scripts/sdk.lock.json has a malformed entry for " + stage); }
}

/** @param {string} [file] */
function readLock(file = lockFile) {
  const lock = JSON.parse(fs.readFileSync(file, "utf8"));
  checkBuild(lock?.format === format && lock.stages && typeof lock.stages === "object" && !Array.isArray(lock.stages),
    "scripts/sdk.lock.json is not a " + format + " lock file");
  return lock;
}

/** Read a tar stream member by member. visit() gets each member and an async iterable of exactly its bytes; what it
 * leaves unread is skipped. Only regular files, directories and links are reported; anything else is refused.
 * @param {AsyncIterable<Buffer>} chunks
 * @param {(member: {name: string, type: string, mode: number, size: number, link: string}, body: AsyncIterable<Buffer>) => Promise<void>} visit */
async function readTar(chunks, visit) {
  const iterator = chunks[Symbol.asyncIterator]();
  let held = /** @type {Buffer} */ (Buffer.alloc(0)), ended = false;
  const take = async (/** @type {number} */ n, exact = true) => {
    while (held.length < (exact ? n : 1) && !ended) {
      const next = await iterator.next();
      if (next.done) { ended = true; } else { held = held.length ? Buffer.concat([ held, next.value ]) : next.value; }
    }
    if (exact ? held.length < n : !held.length) { throw new Error("Tar stream is truncated"); }
    const out = held.subarray(0, Math.min(n, held.length)); held = held.subarray(out.length); return out;
  };
  const text = (/** @type {Buffer} */ block, /** @type {number} */ start, /** @type {number} */ length) => {
    const field = block.subarray(start, start + length), end = field.indexOf(0);
    return field.subarray(0, end < 0 ? length : end).toString("utf8");
  };
  const octal = (/** @type {Buffer} */ block, /** @type {number} */ start, /** @type {number} */ length) => {
    const value = text(block, start, length).trim();
    if (!/^[0-7]*$/.test(value)) { throw new Error("Tar header has a non-octal field"); }
    return value ? parseInt(value, 8) : 0;
  };
  /** @type {Record<string, string>} */ let pax = {};
  let longName = "", longLink = "";
  for (;;) {
    const block = await take(512);
    if (block.every(byte => byte === 0)) {
      if ((await take(512)).some(byte => byte !== 0)) { throw new Error("Tar end marker is malformed"); }
      return;
    }
    let sum = 0;
    for (let i = 0; i < 512; i++) { sum += i >= 148 && i < 156 ? 32 : block[i] || 0; }
    if (sum !== octal(block, 148, 8)) { throw new Error("Tar header checksum differs"); }
    const type = String.fromCharCode(block[156] || 48), size = pax["size"] !== undefined ? Number(pax["size"]) : octal(block, 124, 12);
    if (!Number.isSafeInteger(size) || size < 0) { throw new Error("Tar member size is invalid"); }
    let remaining = size;
    const body = { async *[Symbol.asyncIterator]() {
      while (remaining > 0) { const piece = await take(Math.min(remaining, 1 << 20), false); remaining -= piece.length; yield piece; }
    } };
    const skip = async () => { for await (const piece of body) { void piece; } await take((512 - size % 512) % 512); };
    const collect = async () => { const parts = []; for await (const piece of body) { parts.push(piece); } await skip(); return Buffer.concat(parts); };
    if (type === "x") {
      for (const record of (await collect()).toString("utf8").split("\n").filter(Boolean)) {
        const match = /^\d+ ([^=]+)=(.*)$/s.exec(record);
        if (!match) { throw new Error("Tar pax record is malformed"); }
        pax[match[1] || ""] = match[2] || "";
      }
      continue;
    }
    if (type === "L" || type === "K") {
      const value = (await collect()).toString("utf8").replace(/\0+$/, "");
      if (type === "L") { longName = value; } else { longLink = value; }
      continue;
    }
    const prefix = text(block, 345, 155), name = pax["path"] || longName || (prefix ? prefix + "/" : "") + text(block, 0, 100);
    const link = pax["linkpath"] || longLink || text(block, 157, 100);
    pax = {}; longName = ""; longLink = "";
    const kind = { "0": "file", "5": "dir", "2": "symlink", "1": "hardlink" }[type];
    if (!kind || !name || name.startsWith("/") || name.split("/").includes("..")) {
      throw new Error("Tar member is not a plain relative file, directory or link: " + JSON.stringify(name) + " type " + JSON.stringify(type));
    }
    await visit({ name: name.replace(/\/$/, ""), type: kind, mode: octal(block, 100, 8) & 0o7777, size: kind === "file" ? size : 0, link }, body);
    await skip();
  }
}

/** readTar() over a file, closing it whether or not every member was read.
 * @param {string} file @param {Parameters<typeof readTar>[1]} visit */
async function readTarFile(file, visit) {
  const stream = fs.createReadStream(file, { highWaterMark: 1 << 20 });
  try { await readTar(stream, visit); } finally { stream.destroy(); }
}

/** Vendor toolchain libraries may never be stored: CUDA (proprietary) and Intel's compiler and SYCL runtime. */
const vendorLibrary = /^(libcudart|libcudadevrt|libculibos|libcuda\.|libnvrtc|libnvptxcompiler|libnvJitLink|libnvvm|libimf|libsvml|libirc|libintlc|libirng|libiomp5|libsycl|libpi_)/;
const copyleftLibrary = /^lib(elf|dw|asm|numa|ltdl|readline|gmp|mpfr|mpc|iconv|intl|unistring|bfd|opcodes|ctf)[.-]/;
const nvidiaMarker = Buffer.from("Licensed Deliverables"), elf = Buffer.from("7f454c46", "hex"), archive = Buffer.from("!<arch>\n");

/** Defined symbols of an ELF object or archive, as sorted "name type" lines; throws when nm fails.
 * @param {string} file */
function definedSymbols(file) {
  const result = spawnSync("nm", [ "--defined-only", "--format=posix", file ], { encoding: "utf8", maxBuffer: 1 << 30 });
  if (result.error || result.status !== 0) {
    const detail = result.error ? result.error.message : (result.stderr || "").trim() || (result.signal ? "signal " + result.signal : "exit " + result.status);
    throw new Error("nm failed on " + file + ": " + detail, { cause: result.error });
  }
  return [ ...new Set((result.stdout || "").split("\n").map(line => line.split(" ").slice(0, 2).join(" "))
    .filter(line => /^\S+ [A-Za-z]$/.test(line))) ].sort();
}

/** Content manifest of one stage file (a tar path, or a stream of one): [name, type, mode, size, sha256 or link
 * target] per member. With `licence`, ELF and archive members are also checked for vendor and copyleft libraries and
 * Intel or CUDA runtime code; `symbols` names members whose defined-symbol lists are returned. One member at a time is
 * copied out for nm, so a scan needs no more disk than its largest member.
 * @param {string | AsyncIterable<Buffer>} source
 * @param {{licence?: boolean, symbols?: Set<string>, json?: (data: Buffer) => void}} [options] */
async function scanTar(source, options = {}) {
  /** @type {Array<[string, string, string, number, string]>} */ const rows = [];
  const findings = { vendor: /** @type {string[]} */ ([]), intelRuntime: /** @type {string[]} */ ([]), copyleft: /** @type {string[]} */ ([]) };
  /** @type {Record<string, string[]>} */ const symbols = {};
  const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "mom-sdk-scan-")), copy = path.join(scratch, "member");
  /** @type {Parameters<typeof readTar>[1]} */
  const visit = async (member, body) => {
    if (member.type !== "file") { rows.push([ member.name, member.type, member.mode.toString(8), 0, member.link ]); return; }
    const hash = createHash("sha256"), wanted = options.licence || options.symbols?.has(member.name);
    const json = options.json && member.name.endsWith(".json") && member.size <= 64 << 20 ? /** @type {Buffer[]} */ ([]) : undefined;
    let head = Buffer.alloc(0), fd = -1, tail = Buffer.alloc(0), marker = false;
    for await (const piece of body) {
      hash.update(piece); json?.push(piece);
      if (options.licence && !marker) { const window = Buffer.concat([ tail, piece ]); marker = window.includes(nvidiaMarker); tail = window.subarray(-nvidiaMarker.length); }
      if (fd >= 0) { fs.writeSync(fd, piece); continue; }
      if (head.length >= 8) { continue; }
      head = Buffer.concat([ head, piece ]);
      const binary = head.subarray(0, 4).equals(elf) || head.subarray(0, 8).equals(archive);
      if (binary && wanted && head.length >= 8) { fd = fs.openSync(copy, "w"); fs.writeSync(fd, head); }
    }
    if (fd >= 0) {
      fs.closeSync(fd);
      const lines = definedSymbols(copy), names = lines.map(line => line.split(" ")[0] || ""), base = path.basename(member.name);
      fs.rmSync(copy);
      if (options.symbols?.has(member.name)) { symbols[member.name] = lines; }
      if (options.licence && names.some(name => /^(__intel_|_intel_fast_|__libirc_|__svml_)/.test(name))) { findings.intelRuntime.push(member.name); }
      if (options.licence && names.some(name => name.startsWith("__cudart") || name === "cudaGetExportTable")) { findings.vendor.push(member.name + " (CUDA runtime code)"); }
      if (options.licence && vendorLibrary.test(base)) { findings.vendor.push(member.name); }
      if (options.licence && copyleftLibrary.test(base)) { findings.copyleft.push(member.name); }
    }
    if (marker) { findings.vendor.push(member.name + " (NVIDIA Licensed Deliverables)"); }
    if (json && options.json) { options.json(Buffer.concat(json)); }
    rows.push([ member.name, "file", member.mode.toString(8), member.size, hash.digest("hex") ]);
  };
  try { await (typeof source === "string" ? readTarFile(source, visit) : readTar(source, visit)); } finally { fs.rmSync(scratch, { recursive: true, force: true }); }
  return { rows, findings, symbols };
}

/** Refuse what a stage may not carry. @param {string} stage @param {{vendor: string[], intelRuntime: string[], copyleft: string[]}} findings */
function licenceGate(stage, findings) {
  const policy = /** @type {{intelRuntime?: boolean, copyleft?: string[]}} */ (stages[/** @type {keyof typeof stages} */ (stage)]);
  const problems = [ ...findings.vendor.map(name => "vendor toolchain file " + name),
    ...policy.intelRuntime ? [] : findings.intelRuntime.map(name => "Intel compiler runtime code in " + name),
    ...findings.copyleft.filter(name => !(policy.copyleft || []).includes(path.basename(name))).map(name => "undeclared copyleft library " + name) ];
  if (problems.length) { throw new Error("SDK stage " + stage + " may not be stored: " + problems.slice(0, 20).join("; ")); }
}

/** Pack uses this order. Restore checks its lock entry here and requires each member exactly once, in any order.
 * @param {NodeJS.ProcessEnv} env @param {ReturnType<typeof readLock>} [restoreLock] */
function stagePlan(env, restoreLock) {
  const stage = env["NATIVE_JOB_STAGE"] || "";
  if (!Object.hasOwn(stages, stage)) { throw new Error("Unknown SDK stage: " + stage); }
  const entry = restoreLock === undefined ? undefined : restoreLock.stages[stage];
  const runnerTemp = env["RUNNER_TEMP"] || "", rows = names(env["NATIVE_JOB_UPLOAD"] || "", ciSuffix(env));
  checkBuild(path.isAbsolute(runnerTemp) && rows.length && !rows.some(row => !plainName.test(row)),
    "An SDK stage uploads one to four plain files under RUNNER_TEMP");
  const files = Object.fromEntries(rows.sort().map(row => [ row, path.join(runnerTemp, row) ]));
  if (entry) { checkEntry(stage, entry); }
  return { stage, entry, runnerTemp, files, members: new Set([ ...metadata, ...Object.keys(files).map(name => "files/" + name) ]) };
}

/** @param {NodeJS.ProcessEnv} env */
function repository(env) {
  const name = env["GITHUB_REPOSITORY"] || "";
  if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(name)) { throw new Error("GITHUB_REPOSITORY is malformed"); }
  return name;
}

/** @param {string} command @param {string[]} args @param {NodeJS.ProcessEnv} [env] */
function run(command, args, env = process.env) {
  const result = spawnSync(command, args, { stdio: [ "ignore", "inherit", "inherit" ], env });
  if (result.error || result.status !== 0) { throw new Error(command + " " + args.slice(0, 2).join(" ") + " failed", { cause: result.error }); }
}

/** Download and check the assets of a lock entry; returns their paths in order. @param {any} entry @param {string} dir @param {NodeJS.ProcessEnv} env */
function downloadAssets(entry, dir, env) {
  return entry.assets.map((/** @type {{name: string, bytes: number, sha256: string}} */ asset) => {
    run("gh", [ "release", "download", entry.release, "--repo", repository(env), "--pattern", asset.name, "--dir", dir ], env);
    const file = path.join(dir, asset.name), stat = fs.lstatSync(file);
    if (!stat.isFile() || stat.size !== asset.bytes || fileHash(file) !== asset.sha256) { throw new Error("Stored asset differs from the lock: " + asset.name); }
    return file;
  });
}

/** zstd -dc of the given parts as a stream that also hashes everything it yields. @param {string[]} parts */
function decompress(parts) {
  const child = spawn("zstd", [ "-dc", "--", ...parts ], { stdio: [ "ignore", "pipe", "inherit" ]}), hash = createHash("sha256");
  const exited = new Promise(resolve => child.on("close", resolve));
  const chunks = (async function* () { for await (const piece of /** @type {AsyncIterable<Buffer>} */ (child.stdout)) { hash.update(piece); yield piece; } })();
  return { chunks, child, digest: async () => { for await (const piece of chunks) { void piece; } if (await exited !== 0) { throw new Error("zstd failed"); } return hash.digest("hex"); } };
}

/** Why the recorded entry cannot be restored in this checkout and run, or "" when it can.
 * @param {any} entry @param {Record<string, string | null>} deps */
function staleReason(entry, deps) {
  const changed = Object.keys(entry.bindings).filter(name => identity(name) !== entry.bindings[name]);
  if (changed.length) { return "changed since it was stored: " + changed.slice(0, 10).join(", ") + (changed.length > 10 ? ", ..." : ""); }
  const jobs = [ ...new Set([ ...Object.keys(entry.deps), ...Object.keys(deps) ]) ].sort();
  const other = jobs.filter(job => deps[job] === null || deps[job] !== entry.deps[job]);
  return other.length ? "needed jobs differ or were rebuilt: " + other.join(", ") : "";
}

/** native-job.yml, before downloads: restore the stage's files and outputs when its lock entry is current.
 * @param {NodeJS.ProcessEnv} env @returns {Promise<number>} 0 restored, 3 build it */
async function restore(env, lock = readLock()) {
  const { stage, entry, runnerTemp, files, members: missing } = stagePlan(env, lock);
  const reason = !entry ? "no stored stage" : staleReason(entry, depIdentities(env["NATIVE_JOB_STAGE_DEPS"] || "{}"));
  if (reason) { console.log(`[sdk] ${stage}: building it (${reason})`); appendWorkflowOutputs(env, { restored: "false" }); return miss; }
  if (JSON.stringify(Object.keys(entry.files)) !== JSON.stringify(Object.keys(files))) { throw new Error("Lock entry of " + stage + " lists other files than the job uploads"); }
  const download = fs.mkdtempSync(path.join(runnerTemp, "sdk-restore-"));
  const written = /** @type {string[]} */ ([]);
  /** @type {ReturnType<typeof decompress> | undefined} */ let stream;
  try {
    stream = decompress(downloadAssets(entry, download, env));
    await readTar(stream.chunks, async (member, body) => {
      if (member.type !== "file" || !missing.delete(member.name)) {
        throw new Error("Stored stage " + stage + " has an unexpected member: " + member.name + " (" + member.type + ")");
      }
      const name = member.name.slice(6), target = member.name.startsWith("files/") ? files[name] || "" : "";
      const hash = createHash("sha256"), parts = [], fd = target ? fs.openSync(target, "wx", 0o644) : -1;
      if (target) { written.push(target); }
      for await (const piece of body) { hash.update(piece); if (fd >= 0) { fs.writeSync(fd, piece); } else { parts.push(piece); } }
      if (fd >= 0) { fs.closeSync(fd); }
      const digest = hash.digest("hex");
      if (target && (digest !== entry.files[name].sha256 || member.size !== entry.files[name].bytes) ||
          member.name === "manifest.json" && digest !== entry.manifestSha256) { throw new Error("Stored stage member differs from the lock: " + member.name); }
      if (member.name === "stage.json") {
        const record = JSON.parse(Buffer.concat(parts).toString("utf8"));
        for (const field of [ "stage", "key", "bindings", "deps", "outputs", "files", "manifestSha256" ]) {
          if (JSON.stringify(record[field]) !== JSON.stringify(entry[field])) { throw new Error("Stored stage belongs to another stage or key (" + field + ")"); }
        }
      }
    });
    if (missing.size) { throw new Error("Stored stage " + stage + " lacks " + [ ...missing ].join(", ")); }
    if (await stream.digest() !== entry.archiveSha256) { throw new Error("Stored stage archive differs from the lock"); }
  } catch (error) {
    stream?.child.kill("SIGKILL"); // it would block on the unread rest of the archive
    for (const file of written) { fs.rmSync(file, { force: true }); }
    throw error;
  } finally { fs.rmSync(download, { recursive: true, force: true }); }
  appendWorkflowOutputs(env, { restored: "true", json: JSON.stringify({ ...entry.outputs, sdk_key: entry.key }) });
  console.log(`[sdk] ${stage}: restored ${entry.release} (${Object.keys(files).join(", ")})`);
  return 0;
}

/** native-job.yml in sdk.yml runs, after a build: pack the stage, check its licence findings, and in a cold run compare
 * it with the stored stage. Writes $RUNNER_TEMP/sdk-stage/ for upload. @param {NodeJS.ProcessEnv} env */
async function pack(env, lock = readLock()) {
  const { stage, runnerTemp, files, members } = stagePlan(env), out = path.join(runnerTemp, "sdk-stage");
  const outputs = JSON.parse(env["NATIVE_JOB_OUTPUTS"] || "{}"), found = new Set([ "job:" + stage, ...fixedBindings() ]);
  /** @type {Record<string, unknown>} */ const manifest = {};
  const findings = { vendor: /** @type {string[]} */ ([]), intelRuntime: /** @type {string[]} */ ([]), copyleft: /** @type {string[]} */ ([]) };
  for (const [ name, file ] of Object.entries(files)) {
    const scanned = await scanTar(file, { licence: true, json: data => { try { receiptNames(JSON.parse(data.toString("utf8")), found); } catch { /* not JSON */ } } });
    manifest[name] = scanned.rows;
    for (const kind of /** @type {const} */ ([ "vendor", "intelRuntime", "copyleft" ])) { findings[kind].push(...scanned.findings[kind].map(member => name + ":" + member)); }
  }
  licenceGate(stage, findings);
  const bindings = Object.fromEntries([ ...found ].sort().map(name => [ name, identity(name) ]).filter(([ , value ]) => value !== null));
  const deps = depIdentities(env["NATIVE_JOB_STAGE_DEPS"] || "{}"), unidentified = Object.keys(deps).filter(job => deps[job] === null);
  if (unidentified.length) { throw new Error("SDK stage " + stage + " needs jobs without a stage key or manifest: " + unidentified.join(", ")); }
  const key = stageKey({ stage, bindings, deps }), manifestText = JSON.stringify(manifest) + "\n";
  const record = { format, stage, key, bindings, deps, outputs, manifestSha256: sha256Text(manifestText),
    files: Object.fromEntries(Object.entries(files).map(([ name, file ]) => [ name, { bytes: fs.statSync(file).size, sha256: fileHash(file) }])) };
  fs.mkdirSync(path.join(out, "files"), { recursive: true });
  fs.writeFileSync(path.join(out, "stage.json"), JSON.stringify(record, null, 1) + "\n");
  fs.writeFileSync(path.join(out, "manifest.json"), manifestText);
  fs.writeFileSync(path.join(out, "licence.json"), JSON.stringify(findings, null, 1) + "\n");
  fs.copyFileSync(path.join(repo, "THIRD-PARTY-NOTICES.txt"), path.join(out, "THIRD-PARTY-NOTICES.txt"));
  for (const [ name, file ] of Object.entries(files)) { fs.linkSync(file, path.join(out, "files", name)); }
  const base = `${stage}-${key.slice(0, 16)}.tar`, compressed = path.join(out, base + ".zst");
  // Fixed member order, times, owners and header names: the same files always give the same archive bytes.
  run("tar", [ "--create", "--file", path.join(out, base), "--format=posix", "--no-recursion", "--mtime=@0", "--owner=0", "--group=0",
    "--numeric-owner", "--mode=a+r,u+w,go-w", "--pax-option=exthdr.name=%d/PaxHeaders/%f,delete=atime,delete=ctime", "--directory", out, "--",
    ...members ]);
  run("zstd", [ "-q", "-T0", "-10", "--rm", path.join(out, base) ]);
  for (const name of metadata) { fs.unlinkSync(path.join(out, name)); }
  fs.rmSync(path.join(out, "files"), { recursive: true });
  // A release asset holds at most 2 GiB.
  if (fs.statSync(compressed).size > 2000 << 20) { run("split", [ "-b", "2000M", "-d", "-a", "2", compressed, compressed + "." ]); fs.unlinkSync(compressed); }
  const parts = fs.readdirSync(out).filter(name => name.startsWith(base + ".zst")).sort();
  const assets = parts.map(name => ({ name, bytes: fs.statSync(path.join(out, name)).size, sha256: fileHash(path.join(out, name)) }));
  const archiveSha256 = await decompress(parts.map(name => path.join(out, name))).digest(), stored = lock.stages[stage];
  const sameKey = stored?.key === key, cold = env["NATIVE_JOB_SDK"] === "cold";
  let result;
  if (cold && sameKey) {
    // Keep the stored assets and discard the new parts only after the comparison succeeds.
    result = await compareRebuild(stage, stored, files, env);
    for (const name of parts) { fs.unlinkSync(path.join(out, name)); }
  } else {
    if (cold) { console.log(`[sdk] ${stage}: no stored stage with key ${key} to compare`); }
    const { reproducible, reason } = sameKey ? stored : {
      reproducible: null, reason: cold ? "no stored stage of this key to compare" : "not compared with a second build yet" };
    result = { ...record, release: `sdk-${stage}-${key.slice(0, 16)}`, assets, archiveSha256, reproducible, reason };
  }
  fs.writeFileSync(path.join(out, stage + ".entry.json"), JSON.stringify(result, null, 1) + "\n");
  appendWorkflowOutputs(env, { json: JSON.stringify({ ...outputs, sdk_key: key }) });
  console.log(`[sdk] ${stage}: packed ${key} in ${assets.length} asset(s); Intel runtime code in ${findings.intelRuntime.length} member(s)`);
}

/** Return the stored entry with the verdict for a cold rebuild of the same key. Equal member contents are byte-reproducible.
 * Otherwise the member names, types and modes and the symbol lists of every differing ELF or archive member must be
 * equal, and the stage is recorded as not reproducible yet with the differing members; a stage recorded as
 * reproducible may not differ at all. The stored archive is streamed, never unpacked.
 * @param {string} stage @param {any} stored @param {Record<string, string>} files @param {NodeJS.ProcessEnv} env */
async function compareRebuild(stage, stored, files, env) {
  checkEntry(stage, stored);
  const scratch = fs.mkdtempSync(path.join(env["RUNNER_TEMP"] || os.tmpdir(), "sdk-compare-"));
  try {
    const parts = downloadAssets(stored, scratch, env);
    /** Visit the inner stage files of the stored archive. @param {(name: string, body: AsyncIterable<Buffer>) => Promise<void>} visit */
    const storedFiles = async visit => {
      const stream = decompress(parts);
      try {
        await readTar(stream.chunks, async (member, body) => { if (member.name.startsWith("files/")) { await visit(member.name.slice(6), body); } });
        if (await stream.digest() !== stored.archiveSha256) { throw new Error("Stored stage archive differs from the lock"); }
      } finally { stream.child.kill("SIGKILL"); }
    };
    /** @type {Record<string, Map<string, [string, string, string, number, string]>>} */ const before = {};
    await storedFiles(async (name, body) => { before[name] = new Map((await scanTar(body)).rows.map(row => [ row[0], row ])); });
    const problems = [], differing = /** @type {Record<string, Set<string>>} */ ({});
    for (const [ name, file ] of Object.entries(files)) {
      const a = before[name] || new Map(), b = new Map((await scanTar(file)).rows.map(row => [ row[0], row ]));
      differing[name] = new Set();
      for (const member of new Set([ ...a.keys(), ...b.keys() ])) {
        const x = a.get(member), y = b.get(member);
        if (!x || !y || x[1] !== y[1] || x[2] !== y[2]) { problems.push(`${name}:${member} ${!x ? "added" : !y ? "missing" : "type or mode changed"}`); } else if (x[3] !== y[3] || x[4] !== y[4]) { differing[name]?.add(member); }
      }
    }
    const listed = Object.entries(differing).flatMap(([ name, set ]) => [ ...set ].map(member => name + ":" + member));
    if (!problems.length && listed.length && stored.reproducible === true) {
      problems.push(`recorded as byte-reproducible, but ${listed.length} members differ: ${listed.slice(0, 10).join(", ")}`);
    } else if (!problems.length && listed.length) {
      /** @type {Record<string, Record<string, string[]>>} */ const old = {};
      await storedFiles(async (name, body) => { if (differing[name]?.size) { old[name] = (await scanTar(body, { symbols: differing[name] })).symbols; } });
      for (const [ name, set ] of Object.entries(differing).filter(([ , set ]) => set.size)) {
        const now = (await scanTar(files[name] || "", { symbols: set })).symbols;
        for (const member of set) {
          if (JSON.stringify(old[name]?.[member] || []) !== JSON.stringify(now[member] || [])) { problems.push(`${name}:${member} symbol list changed`); }
        }
      }
    }
    if (problems.length) { throw new Error("Cold rebuild of " + stage + " differs from its stored stage: " + problems.slice(0, 20).join("; ")); }
    const reason = listed.length ? `not reproducible yet: ${listed.length} members differ in bytes, with equal members and symbols (${listed.slice(0, 10).join(", ")})` : "byte-reproducible";
    console.log(`[sdk] ${stage}: ${reason}`);
    return { ...stored, reproducible: !listed.length, reason };
  } finally { fs.rmSync(scratch, { recursive: true, force: true }); }
}

/** sdk.yml publish job: upload every packed stage as a pre-release asset (never replacing other bytes) and write the
 * updated lock file for a reviewed commit. @param {string} dir downloaded sdk-stage-* artifacts @param {NodeJS.ProcessEnv} env */
function publish(dir, env, lock = readLock()) {
  const output = path.join(env["RUNNER_TEMP"] || "", "sdk.lock.json"), target = env["GITHUB_SHA"] || "";
  if (!path.isAbsolute(output) || !/^[0-9a-f]{40}$/.test(target)) { throw new Error("publish needs RUNNER_TEMP and GITHUB_SHA"); }
  const entries = fs.readdirSync(dir, { recursive: true }).map(String).filter(name => name.endsWith(".entry.json")).sort();
  for (const name of entries) {
    const file = path.join(dir, name), entry = JSON.parse(fs.readFileSync(file, "utf8"));
    if (!Object.hasOwn(stages, entry?.stage)) { throw new Error("Packed stage record names an unknown stage: " + name); }
    checkEntry(entry.stage, entry);
    const query = spawnSync("gh", [ "api", `repos/${repository(env)}/releases/tags/${entry.release}`, "--jq", '.assets[] | .name + " " + (.digest // "none")' ],
      { encoding: "utf8", env });
    if (query.status !== 0 && !/\(HTTP 404\)/.test(query.stderr || "")) { throw new Error("Cannot query release " + entry.release + ": " + (query.stderr || "").trim()); }
    if (query.status !== 0) {
      run("gh", [ "release", "create", entry.release, "--repo", repository(env), "--prerelease", "--title", entry.release, "--target", target,
        "--notes", `SDK stage ${entry.stage}, key ${entry.key}, restored by SHA-256 from scripts/sdk.lock.json (DEVELOPMENT.md).` ], env);
    }
    const published = new Map((query.status === 0 ? query.stdout : "").split("\n").filter(Boolean).map(line => /** @type {[string, string]} */ (line.split(" "))));
    for (const asset of entry.assets) {
      const local = path.join(path.dirname(file), asset.name), current = published.get(asset.name);
      if (current === "sha256:" + asset.sha256) { continue; }
      if (current !== undefined) { throw new Error(`Release ${entry.release} already has ${asset.name} with other bytes; refusing to replace it`); }
      if (!existingEntry(local)?.isFile() || fileHash(local) !== asset.sha256) { throw new Error("Packed asset differs from its record: " + asset.name); }
      run("gh", [ "release", "upload", entry.release, local, "--repo", repository(env) ], env);
    }
    lock.stages[entry.stage] = entry;
  }
  const sorted = { format, stages: Object.fromEntries(Object.keys(lock.stages).sort().map(stage => [ stage, lock.stages[stage] ])) };
  fs.writeFileSync(output, JSON.stringify(sorted, null, 1) + "\n");
  console.log(`[sdk] ${entries.length} stage(s) published; review ${output} and commit it as scripts/sdk.lock.json`);
}

module.exports = { stages, fixedBindings, identity, receiptNames, depIdentities, stageKey, checkEntry, readLock, readTar, scanTar,
  definedSymbols, licenceGate, restore, pack, publish };

runNativeCiCli(require.main === module, args => {
  const [ command, dir, extra ] = args;
  if (command === "restore" && !dir) { return restore(process.env); }
  if (command === "pack" && !dir) { return pack(process.env); }
  if (command === "publish" && dir && !extra) { return publish(path.resolve(dir), process.env); }
  throw new Error("Usage: sdk-stage.js restore | pack | publish DIR");
});
