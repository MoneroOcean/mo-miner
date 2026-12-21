"use strict";

const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"), { createHash } = require("node:crypto");
const { isDeepStrictEqual } = require("node:util");

const includeOptions = [ "-idirafter", "-isystem", "-iquote", "-imsvc", "-I" ];

/** Extract explicit include directories and CUDA's implied include directory from compiler argv. */
function compilerIncludePaths(/** @type {string[]} */ args) {
  const paths = [];
  for (let index = 0; index < args.length; ++index) {
    const arg = args[index] || "";
    if (arg.startsWith("--cuda-path=")) {
      paths.push(path.join(arg.slice("--cuda-path=".length), "include"));
      continue;
    }
    const option = includeOptions.find(flag => arg.startsWith(flag));
    if (option) {
      const selected = arg === option ? args[++index] : arg.slice(option.length);
      if (selected) { paths.push(selected); }
    }
  }
  return paths;
}

/** Check lexical containment, including the root itself. Callers resolve symlinks when needed. */
function containsBuildPath(/** @type {string} */ root, /** @type {string} */ file) {
  const relative = path.relative(root, file);
  return relative !== ".." && !relative.startsWith(".." + path.sep) && !path.isAbsolute(relative);
}

/** @param {string} left @param {string} right */
function buildPathsOverlap(left, right) { return containsBuildPath(left, right) || containsBuildPath(right, left); }

/** Optional include flags may point to missing paths; other filesystem errors block caching. */
function isBuildIncludeDirectory(/** @type {string} */ directory) {
  try { return fs.statSync(directory).isDirectory(); } catch (error) {
    if (!(error instanceof Error) || !("code" in error) || ![ "ENOENT", "ENOTDIR" ].includes(String(error.code))) { throw error; }
    return false;
  }
}

/** Keep the default and the 1..16 bound aligned across native SDK producer entry points.
 * @param {NodeJS.ProcessEnv} [environment] */
function nativeBuildJobs(environment = process.env) {
  const value = environment["MOM_BUILD_JOBS"] || "2";
  checkBuild(/^(?:[1-9]|1[0-6])$/.test(value), "Native builds need MOM_BUILD_JOBS as an integer in 1..16");
  return Number(value);
}

/** SDK archives can be gigabytes. Hash regular files with bounded storage and reject a changing input rather than
 * publishing a digest of an inconsistent build dependency. @param {string} file */
function fileHash(file) { return hashBuildFile(file); }

/** Ordinary compiler inputs may be symlinks. Pinned inputs must open the admitted inode. */
function openBuildInput(/** @type {string} */ file, /** @type {boolean} */ pinned) {
  const noFollow = pinned ? fs.constants.O_NOFOLLOW || 0 : 0;
  return fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK | noFollow);
}

/** @param {string} file @param {import("node:fs").BigIntStats} [expected] @param {boolean} [checkMode]
 * @param {string} [label] @param {() => void} [checkDeadline] @param {(chunk: Buffer) => void} [consume] */
function hashBuildFile(file, expected, checkMode = true, label, checkDeadline, consume) {
  const fd = openBuildInput(file, !!expected);
  try {
    const before = fs.fstatSync(fd, { bigint: true });
    if (expected && !sameBuildIdentity(expected, before, checkMode)) {
      throw new Error(label ? label + " changed before hashing" : "Build input changed before hashing: " + file);
    }
    if (!before.isFile()) { throw new Error("Build input is not a regular file: " + file); }
    const buffer = Buffer.allocUnsafe(64 << 10), hash = createHash("sha256");
    let bytes = 0n;
    while (bytes <= before.size) {
      checkDeadline?.();
      const remaining = before.size - bytes + 1n;
      const size = fs.readSync(fd, buffer, 0, Number(remaining < BigInt(buffer.length) ? remaining : BigInt(buffer.length)), null);
      if (!size) { break; }
      const chunk = buffer.subarray(0, size);
      bytes += BigInt(size);
      hash.update(chunk);
      consume?.(chunk);
    }
    const after = fs.fstatSync(fd, { bigint: true });
    if (bytes !== before.size || !sameBuildIdentity(before, after, checkMode)) {
      throw new Error(label ? label + " changed while hashing" : "Build input changed while hashing: " + file);
    }
    return hash.digest("hex");
  } finally { fs.closeSync(fd); }
}

/** Inventory a bounded regular-file tree. Directory records are optional because some SDK
 * receipts bind empty directories while others intentionally bind only regular files.
 * @param {string} root @param {{maxFiles: number, maxBytes: number, maxEntries?: number, directoryRecords?: boolean, label: string}} options */
function inventoryRegularFileTree(root,
  { maxFiles, maxBytes, maxEntries = Infinity, directoryRecords = false, label }) {
  const files = Object.create(null), digest = createHash("sha256"); let count = 0, entries = 0, bytes = 0;
  function visit(/** @type {string} */ directory) {
    const stat = fs.lstatSync(directory);
    if (!stat.isDirectory()) { throw new Error(label + " contains a non-directory path"); }
    for (const entry of inventoryEntries(directory)) {
      const file = path.join(directory, entry.name), relative = path.relative(root, file).split(path.sep).join("/");
      if (!relative || relative.length > 4096 || /[\\\0\r\n]/.test(relative) || Array.from(relative).some(char => char.charCodeAt(0) < 32 || char.charCodeAt(0) === 127)) {
        throw new Error(label + " has an invalid path");
      }
      if (++entries > maxEntries) { throw new Error(label + " has too many entries"); }
      if (entry.isDirectory()) {
        if (directoryRecords) { digest.update(relative + "\0<directory>\n"); }
        visit(file); continue;
      }
      const child = fs.lstatSync(file);
      if (!entry.isFile() || !child.isFile() || ++count > maxFiles || (bytes += child.size) > maxBytes) {
        throw new Error(label + " is not a bounded regular-file tree");
      }
      const sha256 = fileHash(file); files[relative] = sha256; digest.update(relative + "\0" + sha256 + "\n");
    }
  }
  visit(root);
  if (!count) { throw new Error(label + " is empty"); }
  return { files, count, bytes, sha256: digest.digest("hex") };
}

/** Several SDK inventories historically use locale order. Cache keys below use code-unit order. */
function inventoryEntries(/** @type {string} */ directory) {
  return fs.readdirSync(directory, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
}

function sortedBuildEntries(/** @type {string} */ directory) {
  return fs.readdirSync(directory, { withFileTypes: true }).sort((a, b) =>
    a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
}

/** Shared source/SDK traversal. Callers choose the source roots explicitly. */
function walk(/** @type {string} */ directory, /** @type {(file: string) => void} */ visit) {
  for (const entry of sortedBuildEntries(directory)) {
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) { walk(file, visit); } else { visit(file); }
  }
}

const engineeringGraph = [ "binding.gyp", "runtime/system-driver.h", "scripts/linux-build-state.js", "scripts/build-source-inputs.js",
  "scripts/build-helpers.sh", "scripts/build-environment.js", "scripts/cpu-cflags.sh", "scripts/cpu-optflags.sh",
  "scripts/cpu-feature.sh", "scripts/cxx-combined.sh", "scripts/cxx-adaptivecpp.sh", "scripts/cxx-oneapi.sh",
  "scripts/combined-build.sh", "scripts/adaptivecpp-entrypoint.sh", "scripts/multicompiler-entrypoint.sh" ];

/** Source membership and contents, not mtimes: added/removed headers and backdated edits
 * invalidate a receipt too. Application JS is deliberately absent from Engineering inputs.
 * @param {string} root @param {readonly string[]} [directories] @param {readonly string[]} [leaves] */
function sourceInputs(root, directories = [ "native", "sycl", "xmrig" ], leaves = engineeringGraph) {
  if (!path.isAbsolute(root) || [ ...directories, ...leaves ].some(name => typeof name !== "string" ||
      /[\\:\0]/.test(name) || name.split("/").some(part => !part || part === "." || part === ".."))) {
    throw new Error("Build sources need an absolute root and explicit relative input names");
  }
  /** @type {Record<string, string>} */ const files = {};
  for (const directory of directories) {
    const source = path.join(root, directory);
    checkBuild(fs.lstatSync(source).isDirectory(), "Build source root is not a real directory: " + source);
    walk(source, file => { files[path.relative(root, file).split(path.sep).join("/")] = fileHash(file); });
  }
  const graph = Object.fromEntries(leaves.map(name => [ name, fileHash(path.join(root, name)) ]));
  for (const [ name, value ] of Object.entries(files)) { if (/\.gypi?$/.test(name)) { graph[name] = value; } }
  return { files, graph };
}

/** Native kernel/Core caches share content tracking, but exclude the fresh AOT controller. Include the whole selected
 * source subtree so newly introduced conditional headers count. @param {string} root @param {"cpu" | "gpu"} kind */
function nativeSourceInputs(root, kind) {
  if (![ "cpu", "gpu" ].includes(kind)) { throw new Error("Unknown native source scope"); }
  const common = [ "binding.gyp", "package.json", "scripts/build-source-inputs.js", "scripts/native-object-cache.js" ];
  const leaves = kind === "cpu" ? [ "scripts/build-native-core.js", "scripts/build-native-windows-core.js",
    "scripts/windows-incremental-build.ps1", "scripts/windows-msbuild-cache.ps1",
    "scripts/native-gpu-table.js", "scripts/native-compiler-isolation.js", "scripts/native-audit.js", "sycl/lib.h",
    "scripts/cpu-cflags.sh", "scripts/cpu-optflags.sh", "scripts/cpu-feature.sh" ] :
    [ "scripts/native-gpu-build.js", "scripts/build-native-gpu.js", "scripts/build-native-windows-gpu.js", "scripts/native-windows-wrapper.js",
      "scripts/build-native-windows-controller.js", "scripts/build-native-release.js", "scripts/native-gpu-profiles.js",
      "scripts/build-environment.js", "runtime/adaptivecpp-static.patch", "runtime/adaptivecpp-jit.patch",
      "tests/native/dpcpp-static/static-windows.h", "scripts/native-gpu-table.js",
      "scripts/native-compiler-isolation.js", "scripts/native-audit.js", "scripts/native-sycl-inputs.js", "scripts/native-hcf.js",
      // Payload hashing and static-JIT admission are part of GPU production even though
      // imported by helpers; changing either must invalidate a previously audited object.
      "scripts/native-elf.js", "scripts/native-jit-cache-tag.js", "scripts/native-jit-link.js", "scripts/build-native-windows-hiprtc-sdk.js",
      "scripts/native-dpcpp-pins.js", "scripts/native-comgr-inputs.js", "scripts/native-resources.js", "scripts/native-jit-headers.js",
      "scripts/native-cuda-images.js", "scripts/native-cuda-images.cpp", "scripts/native-linux-sysroot.js",
      "scripts/check-portable-opencl.js", "scripts/cxx-combined.sh", "scripts/combined-build.sh", "runtime/driver-library.cpp",
      "runtime/compiler-gate.cpp", "runtime/system-driver.h", "runtime/static-constructors.ld" ];
  // Kernels also include shared native headers (constants, job bounds, JIT headers and CPU
  // scheduling). Inventory that whole tree, including future conditional headers, in both lanes.
  return sourceInputs(root, kind === "cpu" ? [ "native", "xmrig" ] : [ "sycl", "native", "xmrig" ],
    [ ...common, ...leaves ]);
}

/** A changed or legacy receipt must request a rebuild, never bless cached objects with a new
 * timestamp/hash. Keep diagnostics bounded; formatting large source diffs can itself OOM.
 * @param {unknown} expected @param {ReturnType<typeof sourceInputs>} actual @param {string} label */
function verifySourceInputs(expected, actual, label) {
  if (!isDeepStrictEqual(expected, actual)) { throw new Error(label + " source inputs are stale or missing; rebuild this component"); }
}

function sameBuildFile(/** @type {import("node:fs").Stats} */ a, /** @type {import("node:fs").Stats} */ b) {
  return a.dev === b.dev && a.ino === b.ino && a.size === b.size && a.nlink === b.nlink &&
    a.mode === b.mode && a.mtimeMs === b.mtimeMs && a.ctimeMs === b.ctimeMs;
}

/** Freeze one fd and reject growth or truncation. The 256 MiB ceiling covers the largest
 * compiler logs and compile databases. Non-regular files cannot block a build preflight.
 * @param {string} file @param {number} [maximum] @param {import("node:fs").Stats} [expected] */
function readBuildBytes(file, maximum = 8 << 20, expected) {
  const fd = openBuildInput(file, !!expected);
  try {
    const stat = fs.fstatSync(fd);
    if (expected && !sameBuildFile(stat, expected)) { throw new Error("Build receipt changed before admission: " + file); }
    if (!Number.isSafeInteger(maximum) || maximum < 1 || maximum > (256 << 20) || !stat.isFile() || stat.size < 1 || stat.size > maximum) {
      throw new Error("Invalid or excessive build receipt: " + file);
    }
    const data = Buffer.alloc(stat.size + 1);
    let size = 0;
    for (let n; size < data.length && (n = fs.readSync(fd, data, size, data.length - size, null));) { size += n; }
    const after = fs.fstatSync(fd);
    checkBuild(size === stat.size && sameBuildFile(stat, after), "Build receipt changed during admission: " + file);
    return data.subarray(0, size);
  } finally { fs.closeSync(fd); }
}

/** @param {string} file @param {number} [maximum] */
function readBuildText(file, maximum = 8 << 20) { return readBuildBytes(file, maximum).toString("utf8"); }

/** @param {string} file @param {number} [maximum] */
function readBuildJson(file, maximum) { return JSON.parse(readBuildText(file, maximum)); }

/** Retain the digest of the bytes actually parsed so callers can compare it with a receipt pin.
 * @param {string} file @param {number} [maximum] @param {{sha256:string, message:string}} [pin] */
function readBuildJsonSnapshot(file, maximum, pin) {
  const bytes = readBuildBytes(file, maximum), sha256 = sha256Text(bytes);
  if (pin && sha256 !== pin.sha256) { throw new Error(pin.message); }
  return { value: JSON.parse(bytes.toString("utf8")), sha256 };
}

/** @param {unknown} value @param {readonly string[]} keys @param {string} label */
function requireBuildFields(value, keys, label) {
  if (!hasExactBuildFields(value, keys)) { throw new Error(label + " has unknown or missing fields"); }
  return /** @type {Record<string, any>} */ (value);
}

/** Compare field names directly because JSON keys may contain delimiter characters.
 * @param {unknown} value @param {readonly string[]} keys @returns {boolean} */
function hasExactBuildFields(value, keys) {
  if (!value || typeof value !== "object" || Array.isArray(value)) { return false; }
  const actual = Object.keys(value).sort();
  return actual.length === keys.length && [ ...keys ].sort().every((key, index) => key === actual[index]);
}

/** Admit an exact local file path before opening producer state or tools.
 * @param {string} file @param {string} label @param {number} [maximum] */
function canonicalBuildFile(file, label, maximum = 8 << 20) {
  if (typeof file !== "string" || !path.isAbsolute(file)) { throw new Error(label + " path is invalid"); }
  const stat = fs.lstatSync(file, { throwIfNoEntry: false });
  if (!stat?.isFile() || stat.nlink !== 1 || stat.size < 1 || stat.size > maximum || fs.realpathSync(file) !== file) {
    throw new Error(label + " is not a bounded canonical regular file: " + file);
  }
  return stat;
}

/** Bind the parsed value and its digest to a single opened file.
 * @param {string} file @param {number} maximum @param {string} label */
function readCanonicalBuildJson(file, maximum, label) {
  const identity = canonicalBuildFile(file, label, maximum), bytes = readBuildBytes(file, maximum, identity);
  const sha256 = sha256Text(bytes);
  checkBuild(sameBuildFile(identity, canonicalBuildFile(file, label, maximum)) && fileHash(file) === sha256,
    label + " changed during admission");
  let value;
  try { value = JSON.parse(bytes.toString("utf8")); } catch (error) { throw new Error(label + " is invalid JSON", { cause: error }); }
  return { value, sha256, identity };
}

/** @param {string} directory @param {string} label @param {boolean} [allowMissing] */
function canonicalBuildDirectory(directory, label, allowMissing = false) {
  const stat = fs.lstatSync(directory, { throwIfNoEntry: false });
  if (!stat && allowMissing) { return false; }
  checkBuild(stat?.isDirectory() && fs.realpathSync(directory) === directory,
    label + " is not a canonical directory: " + directory);
  return true;
}

/** Stop at the first unrecognized entry so an unexpected tree cannot exhaust memory. */
function hasBuildDirectoryEntries(/** @type {string} */ directory, /** @type {readonly string[]} */ expected) {
  const remaining = new Set(expected);
  if (remaining.size !== expected.length) { return false; }
  const handle = fs.opendirSync(directory);
  try {
    for (let entry; (entry = handle.readSync()) !== null;) { if (!remaining.delete(entry.name)) { return false; } }
  } finally { handle.closeSync(); }
  return remaining.size === 0;
}

/** @param {string} directory @param {readonly string[]} expected @param {string} label */
function verifyBuildDirectoryEntries(directory, expected, label) {
  checkBuild(hasBuildDirectoryEntries(directory, expected),
    label + " is incomplete or contains unknown entries; preserve it for inspection");
}

/** Re-admit a completed build using the digest of the same exact bytes that were compared.
 * @param {string} file @param {Buffer} expected @param {string} label */
function verifyStableBuildBytes(file, expected, label) {
  const before = canonicalBuildFile(file, label), stale = label + " is stale or changed; preserve it for inspection";
  if (before.size !== expected.length) { throw new Error(stale); }
  const bytes = readBuildBytes(file, before.size, before), after = canonicalBuildFile(file, label);
  if (!sameBuildFile(before, after) || !bytes.equals(expected)) { throw new Error(stale); }
  return sha256Text(bytes);
}

/** @param {string} file @param {unknown} expected @param {string} label */
function verifyStableBuildJson(file, expected, label) {
  return verifyStableBuildBytes(file, Buffer.from(JSON.stringify(expected, null, 2) + "\n"), label);
}

/** One literal parser for compiler -MD and Gyp's deps_* := form. Never evaluate Make text;
 * escaped spaces stay in filenames, SYCL host/device rules are unioned, -MP rules add no deps.
 * NMake (-MV) quotes paths containing spaces and preserves Windows backslashes verbatim.
 * @param {string} text @param {string} base @param {"make" | "nmake"} [format] @returns {string[] | null} */
function buildDependencies(text, base, format = "make") {
  if (text.length > (4 << 20) || !path.isAbsolute(base) || ![ "make", "nmake" ].includes(format)) { return null; }
  const unfolded = text.replace(/\\\r?\n/g, " "), gyp = unfolded.match(/^deps_[^\n]*?\s*:=([^\n]*)/m);
  if (gyp && format !== "make") { return null; }
  const bodies = gyp ? [ gyp[1] || "" ] : unfolded.trim().split(/\r?\n/).filter(line => !/^cmd_[^\n]*?\s*:=/.test(line))
    .map(line => line.match(/^(?:[A-Za-z]:)?(?:\\.|[^:\n])+:(?!=)[ \t]*(.*)$/)?.[1]);
  if (bodies.some(body => body === undefined || /[$\0]|(?:^|[^\\])#/.test(body))) { return null; }
  if (format === "nmake") {
    const body = bodies.join(" "), tokens = [], expression = /"([^"\r\n]+)"|([^\s"]+)/g;
    let end = 0, match;
    while ((match = expression.exec(body)) !== null) {
      if ((match.index === end && end !== 0) || /\S/.test(body.slice(end, match.index))) { return null; }
      tokens.push(match[1] || match[2] || ""); end = expression.lastIndex;
    }
    if (!tokens.length || tokens.length > 65536 || /\S/.test(body.slice(end))) { return null; }
    return [ ...new Set(tokens.map(token => path.resolve(base, token))) ];
  }
  const tokens = bodies.join(" ").match(/(?:\\.|[^\s])+/g) || [];
  if (!tokens.length || tokens.length > 65536) { return null; }
  return [ ...new Set(tokens.map(token => path.resolve(base, token.replace(/\\(.)/g, "$1")))) ];
}

/** Capture only explicitly selected files; no SDK/build-directory traversal.
 * @param {string[]} files @returns {Record<string, string>} */
function buildFileInputs(files) {
  if (files.length > 65536 || files.some(file => !path.isAbsolute(file) || /[\r\n\0]/.test(file))) { throw new Error("SDK build inputs must be bounded absolute file paths"); }
  return Object.fromEntries([ ...new Set(files) ].sort().map(file => [ file, fileHash(file) ]));
}

/** Freeze newly discovered SDK headers after compilation, rejecting inputs changed mid-build. MoM source membership is
 * already covered by sourceState; generated output is covered by its source recipe. Resolve aliases before
 * classification so an output/include symlink cannot accidentally hide real SDK headers. Compiler/SDK prerequisites are
 * checked before and after. @param {string[]} depfiles @param {string} repo @param {string} output
 * @param {number} startedAt @param {Record<string, string>} initial */
function completeBuildInputs(depfiles, repo, output, startedAt, initial) {
  const files = new Set(Object.keys(initial)), roots = [ repo, output ].map(root => fs.realpathSync(root) + path.sep);
  for (const file of depfiles) {
    const deps = buildDependencies(readBuildText(file, 4 << 20), repo);
    if (!deps?.length) { throw new Error("Incomplete native compiler dependency graph"); }
    for (const dependency of deps) {
      const real = fs.realpathSync(dependency);
      if (!roots.some(root => real.startsWith(root))) { files.add(real); }
    }
  }
  const current = buildFileInputs([ ...files ]);
  for (const [ file, hash ] of Object.entries(initial)) { if (current[file] !== hash) { throw new Error("Native SDK input changed during compilation: " + file); } }
  for (const file of files) {
    if (!Object.hasOwn(initial, file) && fs.statSync(file).ctimeMs > startedAt) { throw new Error("New native SDK dependency changed during compilation: " + file); }
  }
  return current;
}

const sha256Pattern = /^[0-9a-f]{64}$/;
const uuidPattern = /^[a-f0-9]{8}-[a-f0-9]{4}-[1-8][a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/;

/** @param {unknown} value @returns {value is string} */
function isSha256(value) { return typeof value === "string" && sha256Pattern.test(value); }

/** @param {unknown} value @returns {value is string} */
function isUuid(value) { return typeof value === "string" && uuidPattern.test(value); }

/** @param {unknown} value @returns {boolean} */
function hasControlChar(value) {
  return typeof value === "string" && Array.from(value).some(char => char.charCodeAt(0) < 32 || char.charCodeAt(0) === 127);
}

/** @param {unknown} value @returns {value is Record<string, unknown>} */
function isRecord(value) { return Boolean(value) && typeof value === "object" && !Array.isArray(value); }

/** @param {string | Buffer} value */
function sha256Text(value) { return createHash("sha256").update(value).digest("hex"); }

/** Write formatted JSON to a brand-new file using exclusive creation (`wx`).
 * @param {string} file @param {unknown} value @param {number} [mode] */
function writeJsonExclusive(file, value, mode) {
  const options = mode === undefined ? { flag: "wx" } : { flag: "wx", mode };
  fs.writeFileSync(file, JSON.stringify(value, null, 2) + "\n", options);
}

/** @param {unknown} value @returns {value is string} */
function absolutePath(value) {
  return typeof value === "string" && value.length <= 4096 && path.isAbsolute(value) && !hasControlChar(value);
}

/** @param {unknown} value @returns {value is string} */
function normalizedPath(value) { return absolutePath(value) && path.normalize(value) === value; }

/** @param {unknown} value @returns {value is string} */
function resolvedPath(value) { return absolutePath(value) && path.resolve(value) === value; }

/** Validate a bounded absolute path free of control characters and shell/CMake metacharacters.
 * @param {unknown} value @param {RegExp} [forbidden] @returns {value is string} */
function safeAbsolutePath(value, forbidden = /[;"'$%&|<>^!\r\n\0]/) {
  return absolutePath(value) && !forbidden.test(value);
}

/** Admit an absolute canonical regular input file (optionally checking execute permission). @param {string} file
 * @param {string} label @param {{executable?: boolean, checkPath?: (value: unknown) => value is string}} [options] */
function regularInputFile(file, label, { executable = false, checkPath = safeAbsolutePath } = {}) {
  if (!checkPath(file)) { throw new Error(label + " must be an absolute path"); }
  const stat = fs.lstatSync(file, { throwIfNoEntry: false });
  if (!stat?.isFile() || stat.isSymbolicLink() || (process.platform === "win32"
    ? fs.realpathSync(file).toLowerCase() !== file.replaceAll("/", "\\").toLowerCase()
    : fs.realpathSync(file) !== file)) { throw new Error(label + " must be a canonical regular file"); }
  if (executable) { fs.accessSync(file, fs.constants.X_OK); }
  return stat;
}

/** Validate a tool map with exact required keys and safe absolute paths. @template {string} K @param {unknown} value
 * @param {readonly K[]} names @param {string} errorMessage @param {(value: unknown) => value is string} [checkPath]
 * @returns {Record<K, string>} */
function validateNamedTools(value, names, errorMessage, checkPath = safeAbsolutePath) {
  const tools = /** @type {Record<K, string>} */ (value);
  if (!hasExactBuildFields(tools, names) || Object.values(tools).some(file => !checkPath(file))) {
    throw new Error(errorMessage);
  }
  return tools;
}

/** Read the job count a producer recorded only as `--parallel N` in its compile command. @param {unknown} command */
function recordedParallelJobs(command) {
  const args = Array.isArray(command) ? command : [], index = args.indexOf("--parallel"),
    value = index < 0 ? undefined : args[index + 1];
  if (typeof value !== "string" ||
    !/^[1-9]\d?$/.test(value)) { throw new Error("Native SDK receipt does not record its build parallelism"); }
  return Number(value);
}

/** @param {string} file @param {string} label @param {boolean} [singleLink] */
function regularFile(file, label, singleLink = false) {
  const stat = fs.lstatSync(file, { throwIfNoEntry: false });
  if (!stat?.isFile() || stat.isSymbolicLink() || singleLink && stat.nlink !== 1 || fs.realpathSync(file) !== file) {
    throw new Error(label + " is missing or not a canonical regular file: " + file);
  }
  return file;
}

/** Common POSIX member syntax. Each format supplies its own length and additional exclusions.
 * @param {unknown} name @param {number} maximum @returns {name is string} */
function relativeMember(name, maximum) {
  return typeof name === "string" && name.length > 0 && name.length <= maximum && !name.startsWith("/") &&
    !name.includes("\\") && !/[\r\n\0]/.test(name) && name.split("/").every(part => part && part !== "." &&
      part !== "..");
}

/** Stream diagnostics into a new log, optionally capturing a bounded stdout inventory. @param {string[]} command
 * @param {string} log @param {string} cwd @param {NodeJS.ProcessEnv} env @param {number} timeout
 * @param {number} maxBuffer @param {boolean} capture @param {{missing:string, failure:string}} errors */
function runLoggedCommand(command, log, cwd, env, timeout, maxBuffer, capture, errors) {
  const program = command[0];
  if (!program) { throw new Error(errors.missing); }
  const fd = fs.openSync(log, "wx");
  try {
    const result = spawnSync(program, command.slice(1), { cwd, env, encoding: "utf8", timeout, maxBuffer,
      stdio: capture ? [ "ignore", "pipe", fd ] : [ "ignore", fd, fd ]});
    if (result.status !== 0 || result.error || result.signal) {
      throw new Error(errors.failure, { cause: result.error });
    }
    return result.stdout || "";
  } finally { fs.closeSync(fd); }
}

/** Record exact argv and stream both output channels to a fresh stage log.
 * @param {string[]} command @param {string} cwd @param {NodeJS.ProcessEnv} env
 * @param {string} output @param {string} stage @param {string} label @param {number} timeout */
function runLoggedSdkStage(command, cwd, env, output, stage, label, timeout) {
  const prefix = path.join(output, "logs", stage), log = prefix + ".log", fd = fs.openSync(log, "wx");
  try {
    fs.writeFileSync(prefix + ".json", JSON.stringify(command) + "\n", { flag: "wx" });
    const result = spawnSync(command[0] || "", command.slice(1), { cwd, env, stdio: [ "ignore", fd, fd ], timeout });
    if (result.error || result.signal || result.status !== 0) {
      throw new Error(`${label} stage failed: ${stage}; inspect ${log}`, { cause: result.error });
    }
  } finally {
    fs.closeSync(fd);
  }
}

/** Read C and CXX in order, using the first matching version directory for each language. @template T
 * @param {string} build @param {number} maximum @param {(language: string, invalidFile?: string) => string} failure
 * @param {(language: string, file: string, text: string) => T} admit
 * @param {(root: string, file: string, kind: "file" | "directory") => void} [verifyPath] */
function cmakeCompilerIdentities(build, maximum, failure, admit, verifyPath) {
  const directory = path.join(build, "CMakeFiles");
  verifyPath?.(build, directory, "directory");
  const versions = fs.readdirSync(directory).filter(name => /^\d+\.\d+(?:\.\d+)?$/.test(name));
  function read(/** @type {string} */ language) {
    const file = versions.map(name => path.join(directory, name, "CMake" + language + "Compiler.cmake")).find(name => fs.existsSync(name));
    if (!file) { throw new Error(failure(language)); }
    verifyPath?.(build, file, "file");
    const stat = fs.lstatSync(file);
    if (!stat.isFile() || fs.realpathSync(file) !== file || stat.size < 1 || stat.size > maximum) {
      throw new Error(failure(language, file));
    }
    return admit(language, file, readBuildBytes(file, maximum, stat).toString("utf8"));
  }
  return { c: read("C"), cxx: read("CXX") };
}

/** Verify a managed output root has only its expected subdirectories and bounded regular files.
 * @param {string} root @param {readonly string[]} dirs @param {readonly string[]} files
 * @param {string} label @param {{allowMissing?: boolean, maxFileBytes?: number, entriesLabel?: string,
 *   entryLabel?: (name: string) => string}} [options] */
function checkManagedRoot(root, dirs, files, label, { allowMissing = false, maxFileBytes = 8 << 20,
  entriesLabel = label, entryLabel = name => label + " " + name } = {}) {
  if (!canonicalBuildDirectory(root, label, allowMissing)) { return false; }
  verifyBuildDirectoryEntries(root, [ ...dirs, ...files ], entriesLabel);
  for (const name of dirs) { canonicalBuildDirectory(path.join(root, name), entryLabel(name)); }
  for (const name of files) { canonicalBuildFile(path.join(root, name), entryLabel(name), maxFileBytes); }
  return true;
}

/** @param {import("node:fs").BigIntStats} before @param {import("node:fs").BigIntStats} after
 * @param {boolean} [checkMode] */
function sameIdentity(before, after, checkMode = true) {
  return before.dev === after.dev && before.ino === after.ino &&
    before.nlink === after.nlink && before.size === after.size && before.mtimeNs === after.mtimeNs &&
    before.ctimeNs === after.ctimeNs && (!checkMode || before.mode === after.mode);
}

/** @param {fs.BigIntStats} a @param {fs.BigIntStats} b @param {boolean} [checkMode] */
function sameBuildIdentity(a, b, checkMode = true) { return a.isFile() && b.isFile() && sameIdentity(a, b, checkMode); }

/** The caller admits the pathname, type, link count and size before hashing. Keep nanosecond precision.
 * @param {string} file @param {import("node:fs").BigIntStats} before @param {string} message
 * @param {{checkMode?: boolean, expected?: string, label?: string, checkDeadline?: () => void,
 * consume?: ((chunk: Buffer) => void) | undefined}} [options] */
function stableBuildHash(file, before, message, options = {}) {
  const { checkMode = true, expected, label, checkDeadline, consume } = options,
    sha256 = hashBuildFile(file, before, checkMode, label, checkDeadline, consume),
    after = fs.lstatSync(file, { bigint: true });
  if (!sameBuildIdentity(before, after, checkMode) ||
      (expected && (!isSha256(expected) || sha256 !== expected))) { throw new Error(message); }
  return sha256;
}

/** Capture identity metadata and SHA-256 of a bounded canonical regular file for TOCTOU verification.
 * @param {string} file @param {string} label @param {number} [maximum] */
function regularFileSnapshot(file, label, maximum = 8 << 20) {
  const stat = canonicalBuildFile(file, label, maximum), sha256 = fileHash(file);
  checkBuild(sameBuildFile(stat, canonicalBuildFile(file, label, maximum)), label + " changed while hashing: " + file);
  return { file, stat, size: stat.size, sha256 };
}

/** Re-verify that a regular file still matches an earlier snapshot (same inode, size, mtime, and hash).
 * @param {{file: string, stat: fs.Stats, sha256: string}} snapshot @param {string} label @param {number} [maximum] */
function verifyFileSnapshot(snapshot, label, maximum = 8 << 20) {
  const current = canonicalBuildFile(snapshot.file, label, maximum);
  if (!sameBuildFile(snapshot.stat, current) || fileHash(snapshot.file) !== snapshot.sha256 ||
      !sameBuildFile(snapshot.stat, canonicalBuildFile(snapshot.file, label, maximum))) {
    throw new Error(label + " changed: " + snapshot.file);
  }
}

/** Freeze a real directory tree read-only (files 0o444/0o555, directories 0o555) bottom-up. Symlinks are left untouched
 * so permissions outside the tree cannot be modified. @param {string} root */
function freezeDirectoryTree(root) {
  const rootStat = fs.lstatSync(root);
  if (!rootStat.isDirectory() || rootStat.isSymbolicLink()) { throw new Error("Cannot freeze non-directory: " + root); }
  for (const entry of sortedBuildEntries(root)) {
    const target = path.join(root, entry.name);
    if (entry.isDirectory()) {
      freezeDirectoryTree(target);
    } else if (entry.isFile()) {
      const targetStat = fs.lstatSync(target);
      if (targetStat.isFile() && !targetStat.isSymbolicLink()) {
        fs.chmodSync(target, (targetStat.mode & 0o111) ? 0o555 : 0o444);
      }
    }
  }
  fs.chmodSync(root, 0o555);
}

/** Bind a nonempty transport member to the opened inode. LLVM tools also accept a resolved path spelling.
 * @param {string} file @param {number} maximum @param {string} label @param {boolean} [resolve] */
function handoffFile(file, maximum, label, resolve = false) {
  const identity = fs.lstatSync(file, { bigint: true });
  if (!identity.isFile() || identity.isSymbolicLink() || identity.nlink !== 1n || identity.size < 1n ||
      identity.size > BigInt(maximum) || fs.realpathSync(file) !== (resolve ? path.resolve(file) : file)) {
    throw new Error(label + " must be a bounded canonical singly-linked file");
  }
  const sha256 = stableBuildHash(file, identity, label + " changed while it was hashed");
  return { bytes: Number(identity.size), sha256, mode: Number(identity.mode & 0o777n), identity };
}

/** Freeze every nested pin in a JSON catalog shared through the module cache. @param {object} value */
function freezeTree(value) {
  for (const child of Object.values(value)) { if (child && typeof child === "object") { freezeTree(child); } }
  Object.freeze(value);
}

/** POSIX write bits have no equivalent on Windows directories. @param {fs.Stats} stat */
function writableMode(stat) { return process.platform !== "win32" && (stat.mode & 0o222) !== 0; }

/** Probe small tool inventories. Retain both streams as evidence even when only stdout is parsed.
 * @param {string} output @param {NodeJS.ProcessEnv} env @param {string} failure
 * @param {{cwd?: string, timeout?: number, maxBuffer?: number, combined?: boolean}} [options] */
function sdkProbe(output, env, failure, { cwd, timeout = 30000, maxBuffer = 1 << 20, combined = false } = {}) {
  /** @param {string} command @param {string[]} args @param {string} name */
  return (command, args, name) => {
    const result = spawnSync(command, args, { cwd, env, encoding: "utf8", timeout, maxBuffer }),
      text = (result.stdout || "") + (result.stderr || "");
    fs.writeFileSync(path.join(output, name), text, { flag: "wx" });
    if (result.error || result.signal || result.status !== 0) {
      throw new Error(failure + name, { cause: result.error });
    }
    return combined ? text.trim() : result.stdout;
  };
}

/** Stream a build to a fresh log. The caller must record or reject a failed phase.
 * @param {string} file @param {string} command @param {string[]} args @param {string} cwd
 * @param {NodeJS.ProcessEnv} env @param {number} timeout @param {number} [mode] */
function spawnLoggedPhase(file, command, args, cwd, env, timeout, mode) {
  const fd = fs.openSync(file, "wx", mode);
  try {
    return spawnSync(command, args, { cwd, env, stdio: [ "ignore", fd, fd ], timeout, maxBuffer: 1 << 20 });
  } finally { fs.closeSync(fd); }
}

/** Publish a completed checkpoint without overwriting an interrupted write.
 * @param {string} label @param {string} output @param {unknown} value @param {boolean} [replace] */
function writeBuildReceipt(label, output, value, replace = false) {
  const temporary = output + ".next";
  checkBuild(!fs.existsSync(temporary) && (replace || !fs.existsSync(output)), label + " receipt already exists");
  writeJsonExclusive(temporary, value, 0o600);
  fs.renameSync(temporary, output);
}

/** @param {string} cmake @param {string} build @param {number} jobs @param {...string} targets */
function cmakeTargets(cmake, build, jobs, ...targets) {
  return [ cmake, "--build", build, "--parallel", String(jobs), "--target", ...targets ];
}

/** Read both "-L dir" and "-Ldir" in linker search order. Reject missing operands at the caller's boundary. */
function linkSearchRoots(/** @type {string[]} */ tokens, /** @type {(directory: string) => void} */ admit) {
  const roots = [];
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i] || "";
    if (!token.startsWith("-L")) { continue; }
    const root = token === "-L" ? tokens[++i] || "" : token.slice(2);
    admit(root);
    roots.push(root);
  }
  return roots;
}

/** Keep explicit linker inputs in argv order. Both admission and assembly hash these paths. */
function linkerFiles(/** @type {string} */ flag) {
  if (flag.startsWith("--ld-path=")) { return [ flag.slice("--ld-path=".length) ]; }
  return flag.startsWith("-Wl,") ? flag.slice(4).split(",").filter(absolutePath) : [];
}

const supportLinks = new Set([ "dl", "pthread", "m", "z", "zstd", "stdc++fs" ]);

/** Source receipts require exactly one candidate. Final assembly follows the linker's first match.
 * @param {string} token @param {string[]} roots @param {"unique"|"first"} policy */
function staticLinkLibrary(token, roots, policy) {
  const name = token.slice(2);
  if (supportLinks.has(name)) { return; }
  if (!/^[A-Za-z0-9_+.-]{1,128}$/.test(name)) {
    throw new Error("Invalid native SDK library " + (policy === "unique" ? "token" : "name"));
  }
  let selected;
  for (const root of roots) {
    const file = path.join(root, "lib" + name + ".a");
    if (!fs.existsSync(file)) { continue; }
    if (selected) { throw new Error("Ambiguous static native SDK library: " + name); }
    selected = file;
    if (policy === "first") { break; }
  }
  if (!selected) { throw new Error("Missing static native SDK library: " + name); }
  return selected;
}

/** @param {unknown} condition @param {string} message */
function checkBuild(condition, message) { if (!condition) { throw new Error(message); } }

/** @param {unknown} value @param {number} min @param {number} max @returns {value is number} */
function boundedInteger(value, min, max) {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= min && value <= max;
}

/** @param {unknown} value @returns {value is number} */
function validJobs(value) { return boundedInteger(value, 1, 16); }

/** Reopen the previously selected files without extending the recorded closure. @param {Record<string,string>} files */
function hashesMatch(files) { return Object.entries(files).every(([ file, hash ]) => fileHash(file) === hash); }

function buildDescriptor(/** @type {unknown} */ value) {
  return isRecord(value) && hasExactBuildFields(value, [ "jobs", "tools", "version" ]) &&
    value["version"] === 1 && validJobs(value["jobs"]);
}

/** Admit a fresh out-of-tree build, the pinned original archive and the exact executable set.
 * The producer supplies its own path rules and validates archive member types before extraction.
 * @param {string} label @param {string} archive @param {string} output @param {Record<string,string>} tools
 * @param {{sha256:string,version:string}} pin @param {number} maximum @param {typeof safeAbsolutePath} checkPath */
function pinSourceArchive(label, archive, output, tools, pin, maximum, checkPath) {
  const parent = path.dirname(output), stat = fs.lstatSync(parent, { throwIfNoEntry: false }),
    relative = path.relative(path.resolve(__dirname, ".."), output);
  checkBuild(checkPath(archive), label + " source archive must be an absolute path");
  checkBuild(checkPath(output) && output === path.resolve(output) && stat?.isDirectory() && !stat.isSymbolicLink() &&
    path.relative(fs.realpathSync(parent), parent) === "" && !fs.lstatSync(output, { throwIfNoEntry: false }) &&
    relative && (relative.startsWith(".." + path.sep) || path.isAbsolute(relative)),
  label + " output must be new, canonical and outside the repository");
  const { size: bytes } = regularInputFile(archive, label + " source archive", { checkPath });
  checkBuild(bytes <= maximum, label + " source archive exceeds its size bound");
  const toolHashes = Object.fromEntries(Object.entries(tools).map(([ name, file ]) => {
    regularInputFile(file, label + " tool " + name, { executable: process.platform !== "win32", checkPath });
    return [ name, { path: file, sha256: fileHash(file) }];
  }));
  const sha256 = fileHash(archive);
  checkBuild(sha256 === pin.sha256,
    label + " archive SHA256 differs from the pinned original " + pin.version + " release");
  function verify(/** @type {string} */ stage) {
    checkBuild(fileHash(archive) === sha256 &&
      Object.values(toolHashes).every(row => fileHash(row.path) === row.sha256),
    label + " archive or tools changed during " + stage);
  }
  return { archive: { path: archive, sha256, bytes }, toolHashes, verify };
}

/** Reject diagnostics from either listing before handing both to the format-specific validator.
 * @param {string} tar @param {string} archive @param {NodeJS.ProcessEnv} env @param {number} maxBuffer
 * @param {string} label @param {(listing: string, verbose: string) => number} validate */
function archiveListing(tar, archive, env, maxBuffer, label, validate) {
  function list(/** @type {string} */ flag) {
    const result = spawnSync(tar, [ flag, archive ], { env, encoding: "utf8", timeout: 60000, maxBuffer });
    if (result.error || result.signal || result.status !== 0 || result.stderr) {
      throw new Error(label + " source archive listing failed", { cause: result.error });
    }
    return result.stdout || "";
  }
  return validate(list("-tzf"), list("-tvzf"));
}

/** @typedef {{sha256: string, bytes: number, count: number}} Inventory */
function sameInventory(/** @type {Inventory} */ before, /** @type {Inventory} */ after) {
  return before.sha256 === after.sha256 && before.count === after.count && before.bytes === after.bytes;
}

function verifyHashes(/** @type {Record<string,string>} */ files, /** @type {string} */ message) {
  for (const [ file, hash ] of Object.entries(files)) {
    if (fileHash(file) !== hash) { throw new Error(message + file); }
  }
}

/** Bound listing output separately from extracted data. Producers own their environment and extraction deadline.
 * @param {string} label @param {() => NodeJS.ProcessEnv} env @param {number} timeout @param {number} listingBytes */
function archiveTools(label, env, timeout, listingBytes) {
  /** @param {string} tool @param {string[]} args @param {string} stage @param {number} [maxBuffer] */
  function capture(tool, args, stage, maxBuffer = listingBytes) {
    const result = spawnSync(tool, args, { encoding: "utf8", timeout, maxBuffer, env: env() });
    if (result.error || result.signal || result.status !== 0 || typeof result.stdout !== "string" ||
        Buffer.byteLength(result.stdout) > maxBuffer) {
      throw new Error(label + " " + stage + " failed" + (result.error ? ": " + result.error.message : ""));
    }
    return result.stdout;
  }
  /** @param {string} tool @param {"tar" | "unzip"} kind @param {string} role */
  function identity(tool, kind, role) {
    const args = kind === "tar" ? [ "--version" ] : [ "-v" ],
      version = capture(tool, args, kind + " version", 64 << 10).split(/\r?\n/, 1)[0]?.trim();
    if (!version || /[\r\n\0]/.test(version)) { throw new Error(label + " " + role + " has no version identity"); }
    return { path: tool, sha256: fileHash(tool), version };
  }
  return { capture, identity };
}

/** Reject aliases and dangling links at an extraction destination, before creating anything.
 * @param {string} output @param {string} expected @param {string} label */
function archiveDestination(output, expected, label) {
  const repo = path.resolve(__dirname, ".."), parent = fs.realpathSync(path.dirname(output)),
    destination = path.join(parent, path.basename(output));
  checkBuild(destination === expected && !fs.lstatSync(destination, { throwIfNoEntry: false }) &&
    destination !== repo && !destination.startsWith(repo + path.sep),
  label + " output must be new, canonical, and outside the repository");
  return destination;
}

/** Some negative probes require a precise nonzero exit status. Always keep both diagnostic streams.
 * @param {string} failure @param {number} maxBuffer @param {() => NodeJS.ProcessEnv} [environment] */
function loggedProbe(failure, maxBuffer, environment) {
  /** @param {string} command @param {string[]} args @param {string} log @param {number} [expected] */
  return (command, args, log, expected = 0) => {
    const result = spawnSync(command, args, { encoding: "utf8", timeout: 120000, maxBuffer, env: environment?.() });
    fs.writeFileSync(log, (result.stdout || "") + (result.stderr || ""));
    if (result.error || result.signal || result.status !== expected) {
      throw new Error(failure + log, { cause: result.error });
    }
    return result.stdout;
  };
}

/** Reopen the admitted inode and bind the parsed bytes to its digest. The caller bounds the size before allocation.
 * @param {string} file @param {ReturnType<typeof handoffFile>} pin @param {string} label */
function parseHandoffJson(file, pin, label) {
  const body = Buffer.alloc(pin.bytes), message = label + " changed while parsing";
  let offset = 0;
  stableBuildHash(file, pin.identity, message, { label, expected: pin.sha256,
    consume(chunk) { offset += chunk.copy(body, offset); } });
  checkBuild(offset === pin.bytes && fs.realpathSync(file) === path.resolve(file), message);
  return JSON.parse(body.toString("utf8"));
}

/** @param {string} file @param {number} maximum @param {string} label @param {boolean} [resolve] */
function readHandoffJson(file, maximum, label, resolve = false) {
  const pin = handoffFile(file, maximum, label, resolve);
  return { value: parseHandoffJson(file, pin, label), pin: { bytes: pin.bytes, sha256: pin.sha256 }};
}

/** Keep path syntax specific to the producer. Only the map bounds and digest format are common.
 * @param {unknown} value @param {(name: string) => boolean} validName @returns {value is Record<string,string>} */
function validHashMap(value, validName) {
  if (!isRecord(value) || !boundedInteger(Object.keys(value).length, 1, 65536)) { return false; }
  return Object.entries(value).every(([ name, hash ]) => validName(name) && isSha256(hash));
}

/** @param {unknown} value @param {number} minimum @param {number} maximum @returns {value is unknown[]} */
function boundedArray(value, minimum, maximum) {
  return Array.isArray(value) && value.length >= minimum && value.length <= maximum;
}

module.exports = { boundedArray, parseHandoffJson, readHandoffJson, validHashMap, archiveTools, archiveDestination,
  loggedProbe, pinSourceArchive, archiveListing, sameInventory, verifyHashes, buildDescriptor,
  linkSearchRoots, linkerFiles, staticLinkLibrary, checkBuild, boundedInteger, validJobs, hashesMatch,
  sdkProbe, spawnLoggedPhase, writeBuildReceipt, cmakeTargets,
  absolutePath, normalizedPath, resolvedPath, sameBuildFile, sameIdentity, sameBuildIdentity,
  handoffFile, freezeTree, writableMode,
  recordedParallelJobs, regularFile, relativeMember, runLoggedCommand, compilerIncludePaths,
  containsBuildPath, buildPathsOverlap, isBuildIncludeDirectory, nativeBuildJobs, fileHash, stableBuildHash,
  inventoryRegularFileTree, inventoryEntries, sortedBuildEntries, walk, sourceInputs, nativeSourceInputs,
  verifySourceInputs, readBuildBytes, readBuildJson, readBuildText,
  hasExactBuildFields, requireBuildFields, canonicalBuildFile, readBuildJsonSnapshot, readCanonicalBuildJson,
  canonicalBuildDirectory, hasBuildDirectoryEntries, verifyBuildDirectoryEntries,
  verifyStableBuildBytes, verifyStableBuildJson, buildDependencies, buildFileInputs, completeBuildInputs,
  isSha256, isUuid, hasControlChar, isRecord, sha256Text, writeJsonExclusive, safeAbsolutePath, regularInputFile,
  validateNamedTools, runLoggedSdkStage, cmakeCompilerIdentities, checkManagedRoot, regularFileSnapshot, verifyFileSnapshot,
  freezeDirectoryTree };
