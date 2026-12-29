#!/usr/bin/env node
"use strict";

// Native release objects are rebuilt into a fresh evidence directory on every run. This cache only avoids recompiling
// individual C/C++ translation units; links and all admission checks remain owned by the producer.
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto"),
  { spawnSync } = require("node:child_process");
const { isPlainFile, isPlainDirectory, checkBuild, containsBuildPath, buildPathsOverlap, fileHash,
  sortedBuildEntries, buildTree, buildDependencies, boundedInteger, isSha256, boundedArray, isRecord, sha256Text: digest,
  scriptIdentity } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;

const MAX_COMMANDS = 65536, MAX_ARGS = 65536, MAX_FILES = 200000, MAX_JSON = 8 << 20;
const generatedSuffix = /\.(?:c|cc|cpp|cxx|cuh|h|hh|hpp|hxx|inc|inl|ipp)$/i;
const orchestrationEnvironment = new Set([ "MOM_NATIVE_BUILD_OUTPUT", "MOM_NATIVE_BUILD_STAGE", "MOM_NATIVE_OUTPUT", "MOM_NATIVE_SDK",
  "MOM_NATIVE_UPX", "MOM_NATIVE_UPX_SHA256", "HOSTNAME", "MOM_FORCE_REBUILD", "GITHUB_JOB",
  "MOM_NATIVE_APPLICATION_DEADLINE_EPOCH", "MOM_NATIVE_COMPONENT_DEADLINE_EPOCH",
  "MOM_NATIVE_WINDOWS_CONTROLLER_DEADLINE_EPOCH", "MOM_NATIVE_WINDOWS_CORE_DEADLINE_EPOCH",
  "MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH", "MOM_NATIVE_WINDOWS_HOST_SDK_DEADLINE_EPOCH",
  "MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH", "MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH",
  "CMAKE_BUILD_PARALLEL_LEVEL" ]);

/** @typedef {Record<string, string>} NativeEnvironment */
/** @typedef {{selected: string, real: string, sha256: string}} ToolIdentity */
/** @typedef {{command: string, args: string[], source: string, object: string, depfile: string,
 * timeout?: number, generatedInputs?: string[], dependencyFormat?: "make" | "nmake"}} NativeCommand */
/** @typedef {{repo: string, output: string, namespace: string, commands: NativeCommand[],
 * environment?: NodeJS.ProcessEnv, ninja?: string, jobs?: number, includeRoots?: string[],
 * keyFiles?: string[],
 * finalize?: boolean, liveObjects?: string[],
 * resolveDependencies?: (input: {command: NativeCommand, depfileText: string, repo: string}) => string[]}} NativeObjectOptions */
/** @typedef {{entry: NativeCommand, source: string, object: string, depfile: string, compiler: ToolIdentity,
 * args: string[], stableSource: string, cachedObject: string, cachedDepfile: string, stateFile: string,
 * signature: string, base: {sourceSha256: string, generatedHashes: Array<[string, string]>}, slot: string,
 * id: string, objectKey: string, cacheHit: boolean, dependencies: Array<{path: string, sha256: string}>,
 * startedAt: number, status?: number | null, stdout?: string, stderr?: string, error?: string,
 * signal?: NodeJS.Signals | null, objectSha256?: string, depfileSha256?: string, seconds?: number}} NormalizedCommand */

function regularFile(/** @type {string} */ file, /** @type {string} */ label) {
  const stat = fs.lstatSync(file);
  if (!isPlainFile(stat)) { throw new Error(label + " is not a regular file: " + file); }
  return fs.realpathSync(file);
}

/** Resolve Windows environment keys case-insensitively after process.env has been copied. Reject conflicting aliases
 * while leaving the original child environment unchanged. @param {NativeEnvironment} env @param {string} name
 * @param {NodeJS.Platform} [platform] @returns {string | undefined} */
function environmentValue(env, name, platform = process.platform) {
  if (platform !== "win32") { return env[name]; }
  const keys = Object.keys(env).filter(key => key.toLowerCase() === name.toLowerCase());
  const values = new Set(keys.map(key => env[key]));
  if (values.size > 1) { throw new Error("Conflicting case variants for Windows environment variable: " + name); }
  return keys.length ? env[keys[0] || ""] : undefined;
}

/** Parallel object compiles from MOM_BUILD_JOBS (1 when unset). Build environments size it to their memory limit:
 * CI runs four under a 12-GiB scope, the local release build sets it with its container memory.
 * @param {NativeEnvironment} environment @param {NodeJS.Platform} [platform] */
function buildJobs(environment, platform = process.platform) {
  const value = environmentValue(environment, "MOM_BUILD_JOBS", platform);
  if (value === undefined || value === "") { return 1; }
  if (!/^[1-9]\d{0,2}$/.test(value) || Number(value) > 256) { throw new Error("MOM_BUILD_JOBS must be an integer in 1..256"); }
  return Number(value);
}

/** Per-source compile limit. It only catches a hung compiler and names its source, so it leaves room for the slowest
 * GPU source on a loaded host with every job busy (300 s timed out in v0.9.9's release runs). */
const sourceCompileTimeout = 15 * 60 * 1000;

/** Resolve one explicitly selected executable without invoking a shell. @param {string} name
 * @param {NativeEnvironment} env @returns {ToolIdentity} */
function resolveExecutable(name, env) {
  if (typeof name !== "string" || !name || /[\0\r\n]/.test(name)) { throw new Error("Invalid native compiler path"); }
  const searchPath = environmentValue(env, "PATH") || "", pathExt = environmentValue(env, "PATHEXT") || ".COM;.EXE";
  const paths = path.isAbsolute(name) || name.includes(path.sep) ? [ name ] :
    searchPath.split(path.delimiter).filter(Boolean).flatMap(dir => {
      const base = path.join(dir, name);
      if (process.platform !== "win32" || path.extname(name)) { return [ base ]; }
      return [ base, ...(pathExt.split(";").filter(ext => [ ".COM", ".EXE" ].includes(ext.toUpperCase())).map(ext => base + ext.toLowerCase())) ];
    });
  for (const candidate of paths) {
    try {
      const selected = path.resolve(candidate), stat = fs.statSync(selected), real = fs.realpathSync(selected);
      if (!stat.isFile() || !fs.statSync(real).isFile()) { throw new Error("Native tool is not a regular file: " + selected); }
      if (process.platform !== "win32") { fs.accessSync(real, fs.constants.X_OK); }
      return { selected, real, sha256: fileHash(real) };
    } catch (error) {
      if (error instanceof Error && "code" in error && [ "ENOENT", "ENOTDIR", "EACCES" ].includes(String(error.code))) { continue; }
      throw error;
    }
  }
  throw new Error("Cannot resolve native tool: " + name);
}

/** Paths in a fresh output are mapped into one stable, cache-owned source-like input tree. */
function ensureDirectory(/** @type {string} */ file, /** @type {string} */ label) {
  const resolved = path.resolve(file);
  const parsed = path.parse(resolved), components = resolved.slice(parsed.root.length).split(path.sep).filter(Boolean);
  let current = parsed.root;
  for (const component of components) {
    current = path.join(current, component);
    try {
      const stat = fs.lstatSync(current);
      if (!isPlainDirectory(stat)) { throw new Error(label + " contains a non-directory or symlink: " + current); }
    } catch (error) {
      if (error instanceof Error && "code" in error && error.code === "ENOENT") { fs.mkdirSync(current, { mode: 0o700 }); } else { throw error; }
    }
  }
  return resolved;
}

/** Mirror every source-like file in this fresh, isolated output so include probes such as
 * __has_include observe the same namespace for every object in the batch. Never follow links. */
/** @param {string} output @returns {Array<{file: string, relative: string, sha256: string}>} */
function generatedFiles(output) {
  /** @type {Array<{file: string, relative: string, sha256: string}>} */ const files = [];
  for (const { entry, file, relative } of buildTree(output, { entries: sortedBuildEntries })) {
    if (entry.isDirectory()) { continue; }
    if (entry.isSymbolicLink()) {
      try {
        if (fs.statSync(file).isDirectory()) { throw new Error("Generated native output contains a directory symlink: " + file); }
      } catch (error) {
        if (error instanceof Error && error.message.startsWith("Generated native output contains")) { throw error; }
        if (!(error instanceof Error) || !("code" in error) || error.code !== "ENOENT") { throw error; }
      }
      if (generatedSuffix.test(entry.name)) { throw new Error("Generated native output contains a source-like symlink: " + file); }
      continue;
    }
    if (!entry.isFile()) {
      if (generatedSuffix.test(entry.name)) { throw new Error("Generated native output contains a non-file source-like entry: " + file); }
      continue;
    }
    if (!generatedSuffix.test(entry.name)) { continue; }
    if (files.length >= MAX_FILES) { throw new Error("Fresh output has too many source-like generated inputs"); }
    files.push({ file, relative, sha256: fileHash(regularFile(file, "Generated native input")) });
  }
  return files;
}

/** Inventory selected include trees by membership only. Contents of actual dependencies are
 * hashed per object from its saved compiler depfile, avoiding a full SDK content scan. */
/** @param {string[]} roots @param {string} output @param {string[]} generated @param {string} repo */
function includeMembership(roots, output, generated, repo) {
  const exclusions = new Set([ ".git", "build", "node_modules", "vendor", "deps", "dist", "coverage", ".cache" ]);
  const maintained = new Set([ "native", "runtime", "sycl", "xmrig" ]);
  const result = [];
  for (const selected of [ ...new Set(roots) ].sort()) {
    if (typeof selected !== "string" || !path.isAbsolute(selected) || /[\0\r\n]/.test(selected)) { throw new Error("Invalid native include root"); }
    const root = path.resolve(selected);
    if (containsBuildPath(output, root)) {
      const rel = path.relative(output, root);
      const names = generated.filter(file => containsBuildPath(root, file)).map(file => path.relative(root, file).split(path.sep).join("/")).sort();
      result.push({ root: rel ? "output/" + rel.split(path.sep).join("/") : "output", entries: names.map(name => [ name, "file" ]) });
      continue;
    }
    const physical = fs.realpathSync(root), stat = fs.lstatSync(physical);
    if (!isPlainDirectory(stat)) { throw new Error("Native include root is not a real directory: " + selected); }
    /** @type {string[][]} */ const entries = [];
    const active = new Set();
    // At the repository root include top-level membership but descend only into maintained
    // source trees. In particular, a repository symlink must never expand the scan.
    function walk(/** @type {string} */ dir, /** @type {string} */ prefix) {
      const repository = dir === repo && !prefix, realDir = repository ? dir : fs.realpathSync(dir);
      if (active.has(realDir)) { return; }
      active.add(realDir);
      const label = repository ? "repository include root" : "include root";
      for (const entry of sortedBuildEntries(dir)) {
        if (entries.length >= MAX_FILES) { throw new Error("Native " + label + " has too many entries"); }
        const child = path.join(dir, entry.name), rel = prefix ? prefix + "/" + entry.name : entry.name;
        if (entry.isDirectory()) {
          entries.push([ rel, "directory" ]);
          if (!repository || (maintained.has(entry.name) && !exclusions.has(entry.name))) {
            walk(child, rel);
          }
        } else if (entry.isFile()) {
          entries.push([ rel, "file" ]);
        } else if (entry.isSymbolicLink()) {
          entries.push([ rel, "symlink", fs.readlinkSync(child) ]);
          if (repository) { continue; }
          try { if (fs.statSync(child).isDirectory()) { walk(child, rel); } } catch (error) {
            if (!(error instanceof Error) || !("code" in error) || error.code !== "ENOENT") { throw error; }
          }
        } else { throw new Error("Unsupported entry in native " + label + ": " + child); }
      }
      active.delete(realDir);
    }
    walk(physical, "");
    result.push({ root: physical, entries });
  }
  return digest(JSON.stringify(result));
}

/** Hash command environment without persisting its values in cache metadata. */
function environmentHash(/** @type {NativeEnvironment} */ env) {
  const values = Object.fromEntries(Object.keys(env).sort().map(name => [ name, env[name] ]));
  return digest(JSON.stringify(values));
}

/** Hash selected non-depfile inputs once for the batch (e.g. VFS overlays or plugin bitcode). @param {string[]} files
 * @returns {Array<{selected: string, real: string, sha256: string}>} */
function captureKeyFiles(files) {
  ensure(boundedArray(files, 0, MAX_FILES) &&
    !files.some(file => typeof file !== "string" || !path.isAbsolute(file) || /[\0\r\n]/.test(file)),
  "Native key files must be a bounded list of absolute paths");
  return [ ...new Set(files.map(file => path.resolve(file))) ].sort().map(selected => {
    let real;
    try { real = regularFile(selected, "Native key file"); } catch (error) {
      throw new Error("Native key file is missing or unsafe: " + selected, { cause: error });
    }
    return { selected, real, sha256: fileHash(real) };
  });
}

/** @param {string} file @param {number} [max] @returns {any} */
function readJson(file, max = MAX_JSON) {
  const stat = fs.lstatSync(file);
  if (!isPlainFile(stat) || stat.size < 1 || stat.size > max) { throw new Error("Invalid native object cache metadata: " + file); }
  const text = fs.readFileSync(file, "utf8");
  if (Buffer.byteLength(text) !== stat.size) { throw new Error("Native object cache metadata changed while reading: " + file); }
  return JSON.parse(text);
}

/** Atomically publish small metadata within an already validated cache directory. */
function atomicJson(/** @type {string} */ file, /** @type {unknown} */ value) {
  const temp = file + ".tmp-" + process.pid + "-" + crypto.randomBytes(6).toString("hex");
  const data = JSON.stringify(value) + "\n";
  if (Buffer.byteLength(data) > MAX_JSON) { throw new Error("Native cache metadata exceeds its bound"); }
  const fd = fs.openSync(temp, fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_EXCL, 0o600);
  try { fs.writeFileSync(fd, data); fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
  fs.renameSync(temp, file);
}

/** Remove only cache-owned regular files; symlinks are rejected, never followed. */
function clearSlot(/** @type {string} */ slot) {
  if (!fs.existsSync(slot)) { return; }
  const root = fs.lstatSync(slot);
  if (!isPlainDirectory(root)) { throw new Error("Native object cache slot is not a real directory: " + slot); }
  for (const name of fs.readdirSync(slot)) {
    const file = path.join(slot, name), stat = fs.lstatSync(file);
    if (isPlainDirectory(stat)) { clearSlot(file); fs.rmdirSync(file); } else if (isPlainFile(stat)) { fs.unlinkSync(file); } else { throw new Error("Unexpected native object cache artifact: " + file); }
  }
}

/** Keep at most one slot per logical output across successive batches. */
function updateSlotIndex(/** @type {string} */ root, /** @type {string} */ objectKey, /** @type {string} */ id) {
  const indexFile = path.join(root, "slots.json");
  let index = /** @type {{version?: number, slots?: Record<string, string>}} */ ({});
  try {
    index = readJson(indexFile);
    ensure(index && index.version === 1 && isRecord(index.slots), "Invalid native object slot index");
    for (const [ key, value ] of Object.entries(index.slots)) {
      if (typeof key !== "string" || typeof value !== "string" || !/^[a-f0-9]{40}$/.test(value)) { throw new Error("Invalid native object slot index entry"); }
    }
  } catch (error) {
    if (!(error instanceof Error) || !("code" in error) || error.code !== "ENOENT") {
      index = { version: 1, slots: {}};
    }
  }
  const slots = /** @type {Record<string, string>} */ (index.slots || {}), previous = slots[objectKey];
  slots[objectKey] = id;
  atomicJson(indexFile, { version: 1, slots });
  if (previous && previous !== id) {
    const old = path.join(root, "slots", previous);
    if (fs.existsSync(old)) { clearSlot(old); fs.rmdirSync(old); }
  }
}

/** Prune only after a caller has completed every batch in this object namespace. */
function finalizeSlots(/** @type {string} */ root, /** @type {string} */ output, /** @type {string[]} */ liveObjects) {
  const live = new Set(liveObjects.map(file => path.relative(output, path.resolve(file)).split(path.sep).join("/")));
  const slotsRoot = path.join(root, "slots");
  if (!fs.existsSync(slotsRoot)) { return; }
  const indexFile = path.join(root, "slots.json");
  /** @type {Record<string, string>} */ const kept = {};
  for (const name of fs.readdirSync(slotsRoot)) {
    if (!/^[a-f0-9]{40}$/.test(name)) { throw new Error("Unexpected native object cache slot name"); }
    const slot = path.join(slotsRoot, name), stat = fs.lstatSync(slot);
    if (!isPlainDirectory(stat)) { throw new Error("Unsafe native object cache slot"); }
    let objectKey = "";
    try { objectKey = readJson(path.join(slot, "state.json")).objectKey; } catch { /* Interrupted or corrupt slots are misses and are pruned on finalize. */ }
    if (typeof objectKey === "string" && live.has(objectKey)) { kept[objectKey] = name; } else { clearSlot(slot); fs.rmdirSync(slot); }
  }
  atomicJson(indexFile, { version: 1, slots: kept });
}

/** Recreate a slot's generated source tree from only this command's declared inputs. */
function resetGeneratedTree(/** @type {string} */ root) {
  if (fs.existsSync(root)) {
    const stat = fs.lstatSync(root);
    if (!isPlainDirectory(stat)) { throw new Error("Generated native cache tree is unsafe"); }
    clearSlot(root); fs.rmdirSync(root);
  }
  fs.mkdirSync(root, { mode: 0o700 });
}

function removeScratch(/** @type {string} */ root, message = "Native Ninja scratch directory is unsafe") {
  const stat = fs.lstatSync(root);
  if (!isPlainDirectory(stat)) { throw new Error(message); }
  fs.rmSync(root, { recursive: true, force: false });
}

/** Resolve compiler dependency paths to physical files. @param {NativeCommand} command @param {string} text @param {string} repo */
function defaultDependencies(command, text, repo) {
  const format = command.dependencyFormat === "nmake" ? "nmake" : "make";
  const dependencies = buildDependencies(text, repo, format);
  if (!dependencies?.length) { throw new Error("Incomplete native compiler dependency graph for " + command.source); }
  return dependencies;
}

function replacePath(/** @type {string} */ text, /** @type {string} */ needle, /** @type {string} */ replacement) {
  if (!needle) { return text; }
  const variants = new Set([ needle, needle.replaceAll("\\", "/"), needle.replaceAll("/", "\\") ]);
  let result = text;
  const attachedPathFlags = [ "-isystem", "-iquote", "-idirafter", "-imsvc", "-include", "-MF", "-MT", "-Fo", "-I", "/I", "/Fo", "/FI", "-o" ];
  for (const variant of variants) {
    if (!variant) { continue; }
    let cursor = 0;
    while (true) {
      const index = result.indexOf(variant, cursor);
      if (index < 0) { break; }
      const before = result.slice(0, index), after = index + variant.length;
      const startsPath = index === 0 || /[=,:;'"]$/.test(before) || attachedPathFlags.some(flag => before.endsWith(flag));
      const endsPath = after === result.length || /[\\/,:;'"]/.test(result[after] || "");
      if (startsPath && endsPath) {
        result = result.slice(0, index) + replacement + result.slice(after);
        cursor = index + replacement.length;
      } else { cursor = after; }
    }
  }
  return result;
}

/** Replace compiler depfile tokens while preserving either Make escapes or NMake quotes.
 * @param {string} text @param {string} from @param {string} to @param {"make" | "nmake"} [format] */
function rewriteDependencyPath(text, from, to, format = "make") {
  /** @param {string} value */
  const make = value => value.replaceAll("\\", "\\\\").replaceAll(" ", "\\ ").replaceAll("#", "\\#").replaceAll(":", "\\:");
  const forms = /** @type {Array<[string, string]>} */ (format === "nmake" ? [[ '"' + from + '"', '"' + to + '"' ], [ from, to ]] : [[ make(from), make(to) ], [ from, to ]]);
  let result = text;
  for (const [ oldValue, newValue ] of forms) { result = result.split(oldValue).join(newValue); }
  return result;
}

/** Publish one fresh candidate file without following or replacing a symlink. */
function writeFreshFile(/** @type {string} */ file, /** @type {string | Buffer} */ content) {
  ensureDirectory(path.dirname(file), "Fresh native output path");
  if (fs.existsSync(file)) {
    const stat = fs.lstatSync(file);
    if (!isPlainFile(stat)) { throw new Error("Fresh native output is not a regular file: " + file); }
    fs.unlinkSync(file);
  }
  const temp = file + ".tmp-" + process.pid + "-" + crypto.randomBytes(5).toString("hex");
  fs.writeFileSync(temp, content, { flag: "wx", mode: 0o600 }); fs.renameSync(temp, file);
}

function logicalPath(/** @type {string} */ file, /** @type {string} */ output, /** @type {string} */ repo) {
  const resolved = path.resolve(file);
  if (containsBuildPath(output, resolved)) { return "output/" + path.relative(output, resolved).split(path.sep).join("/"); }
  if (containsBuildPath(repo, resolved)) { return "repo/" + path.relative(repo, resolved).split(path.sep).join("/"); }
  return "external/" + fs.realpathSync(resolved);
}

/** A same-namespace build lock protects slot replacement and generated Ninja state. */
function acquireLock(/** @type {string} */ root) {
  const lock = path.join(root, ".lock");
  for (let tries = 0; tries < 2; tries++) {
    try {
      fs.mkdirSync(lock, { mode: 0o700 });
      atomicJson(path.join(lock, "owner.json"), { pid: process.pid, started: Date.now() });
      return () => { fs.unlinkSync(path.join(lock, "owner.json")); fs.rmdirSync(lock); };
    } catch (error) {
      if (!(error instanceof Error) || !("code" in error) || error.code !== "EEXIST") { throw error; }
      const stat = fs.lstatSync(lock);
      if (!isPlainDirectory(stat)) { throw new Error("Native object cache lock is unsafe", { cause: error }); }
      let owner;
      try { owner = readJson(path.join(lock, "owner.json"), 4096); } catch {
        if (Date.now() - stat.mtimeMs < 60000) { throw new Error("Native object cache is locked by an unresolved build"); }
      }
      if (owner && Number.isInteger(owner.pid)) {
        let active = false;
        try { process.kill(owner.pid, 0); active = true; } catch (probe) {
          if (!(probe instanceof Error) || (/** @type {NodeJS.ErrnoException} */ (probe)).code !== "ESRCH") { throw probe; }
        }
        if (active) {
          throw new Error("Native object cache is already in use by process " + owner.pid, { cause: error });
        }
      }
      // Only a stale helper-owned lock's exact owner file and directory are removed.
      if (fs.existsSync(path.join(lock, "owner.json"))) { fs.unlinkSync(path.join(lock, "owner.json")); }
      fs.rmdirSync(lock);
    }
  }
  throw new Error("Unable to acquire native object cache lock");
}

/** @param {string} arg */
function posixQuote(arg) { return "'" + arg.replaceAll("'", "'\\''") + "'"; }

/** Windows cmd expands percent even in quotes; reject shell metacharacters we cannot safely preserve. @param {string} arg */
function windowsQuote(arg) {
  if (/[\r\n\0%&|<>^!]/.test(arg)) { throw new Error("Ninja command path cannot be safely quoted on Windows"); }
  return '"' + arg.replaceAll('"', '\\"') + '"';
}

function ninjaPath(/** @type {string} */ value) {
  if (/[\0\r\n]/.test(value)) { throw new Error("Invalid Ninja graph path"); }
  return value.replaceAll("$", () => "$$").replaceAll(" ", "$ ").replaceAll(":", "$:");
}

/** Escape a shell-quoted command fragment for Ninja's variable syntax. @param {string} value */
function ninjaValue(value) { return value.replaceAll("$", () => "$$"); }

/**
 * Compile a batch of independent native objects, restoring each cached object into the fresh
 * output directory. Existing links, device-link, PE/ELF isolation, receipts and hash admission
 * remain the caller's responsibility.
 *
 * @param {NativeObjectOptions} options
 * @returns {{objects: Array<{object: string, depfile: string, cacheHit: boolean, status: number | null,
 *   stdout: string, stderr: string, error?: string, signal: NodeJS.Signals | null,
 *   objectSha256: string | null, depfileSha256: string | null}>, cacheRoot: string, cacheHits: number,
 *   cacheMisses: number, ninja: string | null}}
 */
function compileNativeObjects(options) {
  const repo = path.resolve(options.repo), output = path.resolve(options.output);
  ensure(path.isAbsolute(options.repo) && path.isAbsolute(options.output) && fs.realpathSync(repo) === repo &&
    fs.realpathSync(output) === output && fs.lstatSync(repo).isDirectory() && fs.lstatSync(output).isDirectory(),
  "Native object cache requires real absolute repo and fresh output directories");
  ensure(/^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$/.test(options.namespace) && !options.namespace.split("/").some(part => !part || part === "." || part === ".."),
    "Invalid native object cache namespace");
  const { commands } = options;
  if (!boundedArray(commands, 1, MAX_COMMANDS)) { throw new Error("Invalid native object compile batch"); }
  ensure(options.includeRoots === undefined || boundedArray(options.includeRoots, 0, 4096),
    "Invalid native include-root list");
  ensure(options.keyFiles === undefined || boundedArray(options.keyFiles, 0, MAX_FILES), "Invalid native key-file list");
  ensure(options.jobs === undefined || boundedInteger(options.jobs, 1, 256), "Invalid native Ninja job count");
  ensure((options.finalize === true) === Array.isArray(options.liveObjects) && (!options.liveObjects || options.liveObjects.length <= MAX_COMMANDS) &&
    !(options.liveObjects || []).some(file => typeof file !== "string" || !path.isAbsolute(file) || !containsBuildPath(output, path.resolve(file))),
  "Finalizing native cache requires the complete live object list inside the fresh output");
  // Candidate/container paths identify the producer invocation, not the compile. Strip them
  // from the private compiler environment as well as the key so they cannot affect outputs.
  const suppliedEnv = options.environment || process.env, forceRebuild = suppliedEnv["MOM_FORCE_REBUILD"];
  ensure(forceRebuild === undefined || forceRebuild === "" || forceRebuild === "0" || forceRebuild === "1",
    "MOM_FORCE_REBUILD must be 0 or 1");
  const env = /** @type {NativeEnvironment} */ (Object.fromEntries(Object.entries(suppliedEnv)
    .filter(([ name, value ]) => typeof value === "string" && !orchestrationEnvironment.has(name))));
  for (const [ name, value ] of Object.entries(env)) {
    if (typeof value !== "string" || /[\0]/.test(name + value)) { throw new Error("Invalid native build environment"); }
  }
  const envHash = environmentHash(env), keyFileHashes = captureKeyFiles(options.keyFiles || []),
    keyFilePaths = new Set(keyFileHashes.map(item => item.real));
  const helperHash = scriptIdentity(__filename), parserHash = scriptIdentity(require.resolve("./build-source-inputs"));
  const nativeCacheParent = path.join(repo, "build", "cache", "native-objects", "v1");
  ensureDirectory(nativeCacheParent, "Native object cache path");
  const cacheRoot = ensureDirectory(path.join(nativeCacheParent, ...options.namespace.split("/")), "Native object cache namespace");
  if (buildPathsOverlap(cacheRoot, output)) { throw new Error("Native object cache and fresh output must be separate"); }
  const release = acquireLock(cacheRoot);
  /** @type {string | null} */ let scratch = null;
  try {
    // Remove only interrupted, private per-invocation Ninja scratch directories.
    for (const name of fs.readdirSync(cacheRoot).filter(name => name.startsWith(".run-"))) {
      removeScratch(path.join(cacheRoot, name), "Unsafe native Ninja scratch entry");
    }

    const declaredGenerated = new Set();
    for (const entry of commands) {
      if (!entry || typeof entry.source !== "string" || !path.isAbsolute(entry.source)) { throw new Error("Native command needs an absolute source"); }
      if (containsBuildPath(output, path.resolve(entry.source))) { declaredGenerated.add(path.resolve(entry.source)); }
      ensure(entry.generatedInputs === undefined || boundedArray(entry.generatedInputs, 0, MAX_FILES),
        "Invalid generated native input list");
      for (const input of entry.generatedInputs || []) {
        ensure(typeof input === "string" && path.isAbsolute(input) && containsBuildPath(output, path.resolve(input)) && generatedSuffix.test(input),
          "Generated native inputs must be declared source-like files inside the fresh output");
        declaredGenerated.add(path.resolve(input));
      }
    }
    const generatedEntries = generatedFiles(output), generated = new Set(generatedEntries.map(item => item.file));
    if ([ ...declaredGenerated ].some(file => !generated.has(file))) { throw new Error("Declared generated native input is missing or not source-like"); }
    const generatedNames = generatedEntries.map(({ relative }) => relative);
    if (new Set(generatedNames).size !== generatedNames.length) { throw new Error("Duplicate generated native input"); }
    const membership = includeMembership(options.includeRoots || [], output, generatedEntries.map(item => item.file), repo);

    // Ninja is preferred but optional; a missing Ninja uses the same tokenized runner directly.
    /** @type {ToolIdentity | null} */ let ninjaTool = null;
    if (options.ninja !== undefined || env["MOM_NATIVE_NINJA"]) { ninjaTool = resolveExecutable(options.ninja || env["MOM_NATIVE_NINJA"] || "", env); } else {
      try { ninjaTool = resolveExecutable("ninja", env); } catch (error) {
        if (!(error instanceof Error) || !error.message.startsWith("Cannot resolve native tool:")) { throw error; }
      }
    }
    const selectedNinja = ninjaTool?.real || null;
    const cacheDisabled = env["MOM_NATIVE_CACHE"] === "0" || forceRebuild === "1";
    const generatedRoot = path.join(cacheRoot, "generated");
    if (!cacheDisabled) {
      resetGeneratedTree(generatedRoot);
      for (const item of generatedEntries) {
        const staged = path.join(generatedRoot, item.relative);
        ensureDirectory(path.dirname(staged), "Generated native staging path");
        const temp = staged + ".tmp-" + crypto.randomBytes(5).toString("hex"); fs.copyFileSync(item.file, temp, fs.constants.COPYFILE_EXCL);
        if (fileHash(temp) !== item.sha256) { fs.unlinkSync(temp); throw new Error("Generated native input changed while staging: " + item.file); }
        fs.renameSync(temp, staged);
      }
    }
    /** @type {NormalizedCommand[]} */
    const normalized = [], seenSlots = new Set();
    /** @type {Map<string, ToolIdentity>} */ const compilerIdentities = new Map();
    for (const entry of commands) {
      ensure(typeof entry.command === "string" && boundedArray(entry.args, 0, MAX_ARGS) &&
        !entry.args.some(arg => typeof arg !== "string" || /[\0\r\n]/.test(arg) || Buffer.byteLength(arg) > (1 << 20)) &&
        path.isAbsolute(entry.object) && path.isAbsolute(entry.depfile) &&
        containsBuildPath(output, path.resolve(entry.object)) && containsBuildPath(output, path.resolve(entry.depfile)) &&
        path.resolve(entry.object) !== path.resolve(entry.depfile) &&
        (entry.timeout === undefined || boundedInteger(entry.timeout, 1, 3600000)),
      "Malformed native compile command");
      const source = path.resolve(entry.source), object = path.resolve(entry.object), depfile = path.resolve(entry.depfile);
      ensure(!seenSlots.has(object), "Duplicate native object output: " + object); seenSlots.add(object);
      const compiler = compilerIdentities.get(entry.command) || resolveExecutable(entry.command, env); compilerIdentities.set(entry.command, compiler);
      const sourceKey = logicalPath(source, output, repo);
      const objectKey = path.relative(output, object).split(path.sep).join("/");
      const id = digest(JSON.stringify([ options.namespace, sourceKey, objectKey ])).slice(0, 40);
      const slotPath = path.join(cacheRoot, "slots", id), slot = cacheDisabled ? slotPath : ensureDirectory(slotPath, "Native object slot");
      const ext = path.extname(object) || ".o", cachedObject = path.join(slot, "object" + ext), cachedDepfile = path.join(slot, "dependencies.d"), stateFile = path.join(slot, "state.json");
      const inputs = new Set([ source, ...(entry.generatedInputs || []).map(file => path.resolve(file)) ]);
      const commandGenerated = generatedEntries.filter(value => inputs.has(path.resolve(value.file)));
      const stableSource = !cacheDisabled && containsBuildPath(output, source) ? path.join(generatedRoot, path.relative(output, source)) : source;
      const compileObject = cacheDisabled ? object : cachedObject, compileDepfile = cacheDisabled ? depfile : cachedDepfile;
      const args = cacheDisabled ? entry.args.slice() : entry.args.map(arg => {
        let value = replacePath(arg, entry.object, compileObject);
        value = replacePath(value, entry.depfile, compileDepfile);
        value = replacePath(value, entry.source, stableSource);
        value = replacePath(value, output, generatedRoot);
        return value;
      });
      const sourceSha256 = fileHash(regularFile(stableSource, "Native source"));
      const generatedHashes = commandGenerated.map(item => /** @type {[string, string]} */ ([ item.relative, item.sha256 ]));
      const base = { schema: 2, namespace: options.namespace, source: sourceKey, sourceSha256,
        object: objectKey, compiler,
        args, environment: envHash, includeMembership: membership, generatedMembership: generatedNames, generatedHashes, keyFileHashes, helperHash, parserHash,
        ninja: selectedNinja ? { path: selectedNinja, sha256: ninjaTool?.sha256 || "" } : null };
      const signature = digest(JSON.stringify(base));
      let valid = false;
      /** @type {Array<{path: string, sha256: string}>} */ let deps = [];
      if (!cacheDisabled) {
        try {
          const receipt = readJson(stateFile);
          // A different compile recipe cannot reuse this object; avoid reading its old
          // dependency closure. Newly compiled inputs are still verified below.
          if (receipt.version === 2 && receipt.signature === signature &&
            boundedArray(receipt.dependencies, 0, MAX_FILES)) {
            deps = receipt.dependencies;
            const dependenciesCurrent = deps.every(item => {
              if (!item || typeof item.path !== "string" || !isSha256(item.sha256)) { return false; }
              const dependency = item.path.startsWith("output/") ? path.resolve(output, item.path.slice("output/".length)) : item.path;
              if (!path.isAbsolute(dependency) || (item.path.startsWith("output/") && !containsBuildPath(output, dependency))) { return false; }
              return fileHash(regularFile(dependency, "Native dependency")) === item.sha256;
            });
            if (!dependenciesCurrent) { deps = []; }
            valid = dependenciesCurrent &&
              receipt.objectSha256 === fileHash(regularFile(cachedObject, "Cached native object")) &&
              receipt.depfileSha256 === fileHash(regularFile(cachedDepfile, "Cached native depfile"));
          }
        } catch (error) {
          if (!(error instanceof Error) || !("code" in error) || error.code !== "ENOENT") { valid = false; }
        }
      }
      if (!valid && !cacheDisabled) { clearSlot(slot); }
      normalized.push({ entry, source, object, depfile, compiler, args, stableSource, cachedObject: compileObject, cachedDepfile: compileDepfile,
        stateFile, signature, base, slot, id, objectKey,
        cacheHit: valid, dependencies: deps, startedAt: Date.now() });
    }

    const misses = normalized.filter(item => !item.cacheHit);
    const useNinja = !cacheDisabled && misses.length > 0 && selectedNinja;
    if (useNinja) {
      const buildScratch = fs.mkdtempSync(path.join(cacheRoot, ".run-")); scratch = buildScratch; fs.chmodSync(buildScratch, 0o700);
      const manifestFile = path.join(buildScratch, "jobs.json"), graphFile = path.join(buildScratch, "build.ninja");
      const manifest = misses.map((item, index) => ({ command: item.compiler.selected, args: item.args, cwd: repo, source: item.stableSource,
        object: item.cachedObject, depfile: item.cachedDepfile, timeout: item.entry.timeout || 3600000, result: path.join(buildScratch, "result-" + index + ".json") }));
      const manifestText = JSON.stringify(manifest);
      if (Buffer.byteLength(manifestText) > MAX_JSON) { throw new Error("Native Ninja manifest exceeds its bound"); }
      fs.writeFileSync(manifestFile, manifestText, { mode: 0o600, flag: "wx" });
      const node = process.execPath, script = __filename;
      const quote = process.platform === "win32" ? windowsQuote : posixQuote;
      const commandLine = [ node, script, "--edge", manifestFile ].map(arg => ninjaValue(quote(arg))).join(" ") + " $edge";
      let graph = "ninja_required_version = 1.8\nrule native_compile\n  command = " + commandLine + "\n  description = Native object $edge\n  restat = 1\n";
      for (const [ index, item ] of misses.entries()) {
        graph += "build " + ninjaPath(item.cachedObject) + ": native_compile " + ninjaPath(item.stableSource) + "\n  edge = " + index + "\n";
      }
      fs.writeFileSync(graphFile, graph, { mode: 0o600, flag: "wx" });
      const jobs = options.jobs ?? 1;
      if (!boundedInteger(jobs, 1, 256)) { throw new Error("Invalid native Ninja job count"); }
      const args = [ "-f", graphFile, "-v", "-j", String(jobs), ...misses.map(item => item.cachedObject) ];
      const result = spawnSync(selectedNinja, args, { cwd: buildScratch, env, encoding: "utf8", timeout: 3600000, maxBuffer: 32 << 20 });
      const ninjaFailure = result.error ? result.error.message : result.signal ? "Ninja was interrupted by " + result.signal
        : result.status !== 0 ? "Ninja failed with status " + result.status : "";
      // Whether an edge that ran failed, judged from its own result file (a killed or timed-out compile has no status).
      let ranAndFailed = false;
      for (const [ index, item ] of misses.entries()) {
        const resultFile = path.join(buildScratch, "result-" + index + ".json");
        try {
          const edge = readJson(resultFile, MAX_JSON);
          item.status = edge.status; item.stdout = edge.stdout || ""; item.stderr = edge.stderr || "";
          item.error = edge.error; item.signal = edge.signal || null; item.seconds = edge.seconds;
          ranAndFailed ||= edge.status !== 0 || Boolean(edge.error) || Boolean(edge.signal);
        } catch (error) {
          if (!(error instanceof Error) || !("code" in error) || error.code !== "ENOENT") { throw error; }
          // Ninja stops at the first failed edge. An edge it never started has no output of its own: Ninja's output
          // belongs to the failed edge, which reports it from its own result file.
          item.status = null; item.stdout = ""; item.stderr = "";
          item.error = ninjaFailure ? ninjaFailure + " before this edge ran" : "Ninja did not run this native compile edge";
          item.signal = result.signal || null;
        }
      }
      // An edge that ran keeps its own outcome, so the compile that failed is the one reported. A Ninja failure that no
      // edge accounts for fails every miss, and the first one carries Ninja's own output.
      const firstMiss = misses[0];
      if (ninjaFailure && !ranAndFailed && firstMiss) {
        for (const item of misses) { item.status = null; item.error = ninjaFailure; item.signal = result.signal || null; }
        firstMiss.stderr = (firstMiss.stderr || "") + (result.stdout || "") + (result.stderr || "");
      }
    }

    /** @type {Array<{object: string, depfile: string, cacheHit: boolean, status: number | null, stdout: string, stderr: string,
     * error?: string, signal: NodeJS.Signals | null, objectSha256: string | null, depfileSha256: string | null}>} */
    const results = [];
    for (const item of normalized) {
      if (!item.cacheHit && !useNinja) {
        Object.assign(item, compileEdge(item.compiler.selected, item.args, repo, item.entry.timeout || 3600000, env));
      }
      if (item.cacheHit || item.status === 0) {
        const currentCompiler = resolveExecutable(item.entry.command, env);
        if (currentCompiler.real !== item.compiler.real || currentCompiler.sha256 !== item.compiler.sha256) {
          throw new Error("Native compiler changed during object production: " + item.entry.command);
        }
        /** @type {string} */ let admittedDepText;
        if (!cacheDisabled) {
          const objectBytes = fs.readFileSync(item.cachedObject);
          writeFreshFile(item.object, objectBytes);
          let freshDepfile = fs.readFileSync(item.cachedDepfile, "utf8");
          for (const generatedInput of generatedEntries) {
            freshDepfile = rewriteDependencyPath(freshDepfile, path.join(generatedRoot, generatedInput.relative), generatedInput.file,
              item.entry.dependencyFormat || "make");
          }
          freshDepfile = rewriteDependencyPath(freshDepfile, item.cachedObject, item.object, item.entry.dependencyFormat || "make");
          writeFreshFile(item.depfile, freshDepfile);
          admittedDepText = freshDepfile;
        } else {
          admittedDepText = fs.readFileSync(item.depfile, "utf8");
        }
        const objectSha256 = fileHash(regularFile(item.cachedObject, "Compiled native object"));
        const stableDepfileSha256 = fileHash(regularFile(item.cachedDepfile, "Compiled native depfile"));
        const depfileSha256 = fileHash(regularFile(item.depfile, "Fresh native depfile"));
        const rawDeps = (options.resolveDependencies || ((info) => defaultDependencies(info.command, info.depfileText, info.repo)))({
          command: item.entry, depfileText: admittedDepText, repo,
        });
        if (!boundedArray(rawDeps, 1, MAX_FILES)) {
          throw new Error("Invalid resolved native dependencies for " + item.entry.source);
        }
        /** @type {Array<{path: string, sha256: string}>} */ const dependencies = [];
        const previousDependencies = new Map(item.dependencies.map(previous => [ previous.path, previous.sha256 ]));
        for (const dep of [ ...new Set(rawDeps) ]) {
          if (typeof dep !== "string" || !path.isAbsolute(dep)) { throw new Error("Resolved native dependencies must be absolute paths"); }
          let real = regularFile(dep, "Native dependency");
          if (containsBuildPath(generatedRoot, real)) { real = path.join(output, path.relative(generatedRoot, real)); }
          if (real === item.source || real === item.stableSource || real === item.object || real === item.cachedObject || real === item.depfile || real === item.cachedDepfile) { continue; }
          if (containsBuildPath(output, real)) {
            const rel = path.relative(output, real).split(path.sep).join("/");
            if (!generated.has(real)) { throw new Error("Undeclared generated native dependency: " + real); }
            const hash = fileHash(regularFile(real, "Generated native dependency"));
            const previous = previousDependencies.get("output/" + rel);
            if (previous !== undefined && previous !== hash) { throw new Error("Native dependency changed during compilation: " + real); }
            dependencies.push({ path: "output/" + rel, sha256: hash });
            continue;
          }
          ensure(!containsBuildPath(cacheRoot, real), "Undeclared cache-local native dependency: " + real);
          if (keyFilePaths.has(real)) { continue; }
          const hash = fileHash(real);
          ensure(!previousDependencies.has(real) || previousDependencies.get(real) === hash,
            "Native dependency changed during compilation: " + real);
          if (fs.statSync(real).ctimeMs > item.startedAt) { throw new Error("Native dependency changed during compilation: " + real); }
          dependencies.push({ path: real, sha256: hash });
        }
        if (fileHash(regularFile(item.source, "Native source")) !== item.base.sourceSha256) { throw new Error("Native source changed during compilation: " + item.entry.source); }
        if (!cacheDisabled) {
          atomicJson(item.stateFile, { version: 2, signature: item.signature, objectKey: item.objectKey,
            objectSha256, depfileSha256: stableDepfileSha256, dependencies });
          updateSlotIndex(cacheRoot, item.objectKey, item.id);
        }
        item.objectSha256 = objectSha256; item.depfileSha256 = depfileSha256;
      }
      results.push({ object: item.object, depfile: item.depfile, cacheHit: item.cacheHit, status: item.status ?? (item.cacheHit ? 0 : null),
        stdout: item.stdout || "", stderr: item.stderr || "", ...(item.error ? { error: item.error } : {}), signal: item.signal || null,
        objectSha256: item.objectSha256 || null, depfileSha256: item.depfileSha256 || null });
    }
    // The compile-time headroom of this batch, so a source that nears its limit shows before it times out a release.
    const slowest = misses.reduce((/** @type {NormalizedCommand | undefined} */ top, item) =>
      (item.seconds ?? 0) > (top?.seconds ?? -1) ? item : top, undefined);
    if (slowest?.seconds !== undefined) {
      const limit = (slowest.entry.timeout || 3600000) / 1000;
      console.log(`[native] ${options.namespace}: slowest of ${misses.length} compiles ${path.relative(repo, slowest.entry.source)} ` +
        `${slowest.seconds.toFixed(0)} s of the ${limit} s limit (${(100 * slowest.seconds / limit).toFixed(0)} %)`);
    }
    const finalGeneratedEntries = generatedFiles(output);
    ensure(JSON.stringify(finalGeneratedEntries.map(({ relative, sha256 }) => [ relative, sha256 ])) ===
      JSON.stringify(generatedEntries.map(({ relative, sha256 }) => [ relative, sha256 ])) &&
      includeMembership(options.includeRoots || [], output, finalGeneratedEntries.map(item => item.file), repo) === membership &&
      JSON.stringify(captureKeyFiles(options.keyFiles || [])) === JSON.stringify(keyFileHashes),
    "Native include membership, generated inputs, or key files changed during compilation");
    if (!cacheDisabled && options.finalize && results.every(item => item.status === 0)) { finalizeSlots(cacheRoot, output, options.liveObjects || []); }
    if (selectedNinja) {
      const currentNinja = resolveExecutable(options.ninja || env["MOM_NATIVE_NINJA"] || "ninja", env);
      if (currentNinja.real !== selectedNinja || currentNinja.sha256 !== ninjaTool?.sha256) { throw new Error("Ninja changed during native object production"); }
    }
    if (scratch) { removeScratch(scratch); scratch = null; }
    return { objects: results, cacheRoot, cacheHits: normalized.length - misses.length, cacheMisses: misses.length,
      ninja: selectedNinja };
  } finally {
    try {
      if (scratch && fs.existsSync(scratch)) {
        const stat = fs.lstatSync(scratch);
        if (isPlainDirectory(stat)) { fs.rmSync(scratch, { recursive: true, force: false }); }
      }
    } finally { release(); }
  }
}

/** Keep compiler diagnostics bounded in thrown errors while the complete command log remains on disk.
 * @param {string | null | undefined} stdout @param {string | null | undefined} stderr @param {number} [limit] */
function boundedOutputExcerpt(stdout, stderr, limit = 16 * 1024) {
  const bytes = Buffer.byteLength(stdout || "") + Buffer.byteLength(stderr || ""),
    captured = Buffer.from((stdout || "").slice(-limit) + (stderr || "").slice(-limit)), start = Math.max(0, captured.length - limit);
  return captured.length ?
    `\n${bytes > limit ? "Last " + limit + " bytes (earlier output omitted)" : "Output"}:\n${captured.subarray(start).toString("utf8")}` : "";
}

/** The error to throw for the objects of a batch that failed, with their cause and output tail, or null when none failed.
 * Every object batch reports through it, so a CI log names the failed source and its compiler error, not only a log path.
 * @param {string} title
 * @param {Array<{log: string, result: {status: number | null, signal: NodeJS.Signals | null, stdout?: string, stderr?: string, error?: string | undefined}}>} rows */
function objectFailure(title, rows) {
  const failures = rows.filter(({ result }) => result.status !== 0 || result.error || result.signal);
  const first = failures[0];
  if (!first) { return null; }
  // Every failure gets its summary line; output excerpts share one budget in batch order, so later failures (or the
  // edges Ninja never ran after the first one failed) never push the first compiler error out of the report.
  let budget = 16 * 1024;
  const diagnostics = failures.map(({ log, result }) => {
    const excerpt = budget > 0 ? boundedOutputExcerpt(result.stdout, result.stderr, budget) : "";
    budget -= Buffer.byteLength(excerpt);
    return `${log} (exit ${result.status}, signal ${result.signal || "none"}${result.error ? ", error " + result.error : ""})` +
      `${excerpt}\nFull log: ${log}`;
  }).join("\n");
  return new Error(`${title} (exit ${first.result.status}, signal ${first.result.signal || "none"}): ${first.log}\n` + diagnostics,
    { cause: first.result.error });
}

/** Direct and Ninja compiles share one process contract. Keep full diagnostics here, applying the
 * smaller metadata limit only to the record sent back through the Ninja scratch directory.
 * @param {string} command @param {string[]} args @param {string} cwd @param {number} timeout
 * @param {NativeEnvironment} [env] */
function compileEdge(command, args, cwd, timeout, env) {
  const started = Date.now();
  const result = spawnSync(command, args, { cwd, env, encoding: "utf8", timeout, maxBuffer: 64 << 20 });
  return { status: result.status, stdout: result.stdout || "", stderr: result.stderr || "",
    error: result.error?.message, signal: result.signal, seconds: (Date.now() - started) / 1000 };
}

// Ninja invokes this helper with a manifest, never with compiler arguments embedded in shell
// syntax. The manifest lives in a private per-call directory and is deleted by its owner.
if (require.main === module && process.argv[2] === "--edge") {
  try {
    const [ manifestFile, edgeText ] = process.argv.slice(3), index = Number(edgeText);
    if (!manifestFile) { throw new Error("Missing native Ninja edge manifest"); }
    const manifest = readJson(manifestFile, MAX_JSON), edge = manifest[index];
    if (!edge || !Number.isInteger(index) || !Array.isArray(edge.args) || typeof edge.command !== "string") { throw new Error("Invalid native Ninja edge"); }
    const result = compileEdge(edge.command, edge.args, edge.cwd, edge.timeout);
    // Keep the last 1 MiB. A compiler prints its error after its warnings.
    function bound(/** @type {string} */ value) {
      return Buffer.from(value).subarray(-(1 << 20)).toString("utf8");
    }
    atomicJson(edge.result, { ...result, stdout: bound(result.stdout), stderr: bound(result.stderr) });
    if (result.error !== undefined) { process.stderr.write(result.error + "\n"); }
    process.stdout.write(result.stdout);
    process.stderr.write(result.stderr);
    process.exitCode = result.status === 0 ? 0 : 1;
  } catch (error) { process.stderr.write((error instanceof Error ? error.message : "Native compile edge failed") + "\n"); process.exitCode = 1; }
}

module.exports = { boundedOutputExcerpt, buildJobs, compileNativeObjects, environmentValue, objectFailure, sourceCompileTimeout };
