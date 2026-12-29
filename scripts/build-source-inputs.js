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

/** Linux and Windows cross-build producers both run in an explicitly build-only Linux x64 process.
 * @param {NodeJS.ProcessEnv} environment @param {string} producer */
function requireLinuxBuild(environment, producer) {
  checkBuild(process.platform === "linux" && process.arch === "x64" && environment["MOM_AOT_BUILD_ONLY"] === "1",
    producer + " requires Linux x64 and MOM_AOT_BUILD_ONLY=1");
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

/** Hash an already bounded region. Callers own file identity, format-specific bounds and buffer sizing.
 * @param {number} fd @param {number} offset @param {number} bytes @param {Buffer} buffer @param {string} truncated @param {() => void} [checkDeadline] */
function hashFileRange(fd, offset, bytes, buffer, truncated, checkDeadline) {
  const hash = createHash("sha256");
  for (let position = 0; position < bytes;) {
    checkDeadline?.();
    const size = fs.readSync(fd, buffer, 0, Math.min(buffer.length, bytes - position), offset + position);
    checkBuild(size, truncated);
    hash.update(buffer.subarray(0, size));
    position += size;
  }
  return hash.digest("hex");
}

/** A dangling link still occupies a path. Only an absent entry may be created or restored.
 * @param {fs.PathLike} file */
function existingEntry(file) { return fs.lstatSync(file, { throwIfNoEntry: false }); }

/** These checks consume the caller's snapshot, including directory entries. They never stat through a link.
 * @param {Pick<fs.Stats, "isFile"|"isSymbolicLink">} stat */
function isPlainFile(stat) { return stat.isFile() && !stat.isSymbolicLink(); }

/** @param {Pick<fs.Stats, "isDirectory"|"isSymbolicLink">} stat */
function isPlainDirectory(stat) { return stat.isDirectory() && !stat.isSymbolicLink(); }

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
  function enter(/** @type {string} */ directory) {
    const stat = fs.lstatSync(directory);
    if (!stat.isDirectory()) { throw new Error(label + " contains a non-directory path"); }
  }
  for (const { entry, file, relative } of buildTree(root, { enter })) {
    checkBuild(relative && relative.length <= 4096 && !/[\\\0\r\n]/.test(relative) && !hasControlChar(relative),
      label + " has an invalid path");
    if (++entries > maxEntries) { throw new Error(label + " has too many entries"); }
    if (entry.isDirectory()) {
      if (directoryRecords) { digest.update(relative + "\0<directory>\n"); }
      continue;
    }
    const child = fs.lstatSync(file);
    if (!entry.isFile() || !child.isFile() || ++count > maxFiles || (bytes += child.size) > maxBytes) {
      throw new Error(label + " is not a bounded regular-file tree");
    }
    const sha256 = fileHash(file); files[relative] = sha256; digest.update(relative + "\0" + sha256 + "\n");
  }
  if (!count) { throw new Error(label + " is empty"); }
  return { files, count, bytes, sha256: digest.digest("hex") };
}

/** Keep traversal order explicit. Changing it changes receipt digests and cache keys. */
function directoryEntries(/** @type {string} */ directory) {
  return fs.readdirSync(directory, { withFileTypes: true });
}

function inventoryEntries(/** @type {string} */ directory) {
  return directoryEntries(directory).sort((a, b) => a.name.localeCompare(b.name));
}

function sortedBuildEntries(/** @type {string} */ directory) {
  return directoryEntries(directory).sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
}

/** Visit entries before descending so each producer can reject a path or stop at its own bound.
 * Never descend through a link. A selected subtree retains paths relative to the original root.
 * @param {string} root
 * @param {{start?: string, entries?: typeof directoryEntries, skipGit?: boolean,
 *   enter?: (directory:string, depth:number)=>void}} [options] */
function buildTree(root, { start = root, entries = inventoryEntries, skipGit = false, enter } = {}) {
  /** @param {string} directory @param {number} depth
   * @returns {Generator<{entry:fs.Dirent, file:string, relative:string}>} */
  function* visit(directory, depth) {
    enter?.(directory, depth);
    for (const entry of entries(directory)) {
      if (skipGit && directory === root && entry.name === ".git") { continue; }
      const file = path.join(directory, entry.name);
      yield { entry, file, relative: path.relative(root, file).split(path.sep).join("/") };
      if (entry.isDirectory()) { yield* visit(file, depth + 1); }
    }
  }
  return visit(start, 0);
}

/** Shared source/SDK traversal. Callers choose the source roots explicitly. */
function walk(/** @type {string} */ directory, /** @type {(file: string) => void} */ visit) {
  for (const { entry, file } of buildTree(directory, { entries: sortedBuildEntries })) {
    if (!entry.isDirectory()) { visit(file); }
  }
}

/** Producer order is stable because local and CI builds walk these profiles in sequence.
 * @type {ReadonlyArray<string>} */
const gpuProfileBuildOrder = Object.freeze([ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]);

/** Sorted keys are used for descriptor and inventory comparisons.
 * @type {ReadonlyArray<string>} */
const gpuProfilesSorted = Object.freeze([ ...gpuProfileBuildOrder ].sort());

/** @type {ReadonlyArray<string>} */
const acppGpuProfiles = Object.freeze(gpuProfileBuildOrder.filter(profile => profile.startsWith("acpp-")));

const cpuFlagScripts = [ "scripts/cpu-cflags.sh", "scripts/cpu-optflags.sh", "scripts/cpu-feature.sh" ];
const engineeringGraph = [ "binding.gyp", "runtime/system-driver.h", "scripts/linux-build-state.js", "scripts/build-source-inputs.js",
  "scripts/build-helpers.sh", "scripts/build-environment.js", ...cpuFlagScripts,
  "scripts/cxx-combined.sh", "scripts/cxx-adaptivecpp.sh", "scripts/cxx-oneapi.sh",
  "scripts/combined-build.sh", "scripts/adaptivecpp-entrypoint.sh", "scripts/multicompiler-entrypoint.sh" ];

// acorn is a devDependency, so every job that computes a recipe identity runs `npm ci` (the CI setup action always
// does). It loads on first use: scripts that only import this module's other helpers need none.
const acornOptions = /** @type {const} */ ({ ecmaVersion: "latest", allowHashBang: true, allowReturnOutsideFunction: true });

/** A script's syntax tree and its code: acorn's token stream, so that a comment or layout edit changes no recipe key. A
 * comment or whitespace run between two tokens becomes one newline if it spans a line (automatic semicolons depend on
 * it), else one space; token text (strings, templates, regular expressions) is kept as it is.
 * @param {string} text @returns {{code: string, program: any}} */
function scriptSyntax(text) {
  const acorn = require("acorn");
  let code = "", end = -1;
  const program = acorn.parse(text, { ...acornOptions, sourceType: "script", onToken: token => {
    if (token.type === acorn.tokTypes.eof) { return; }
    const gap = end < 0 ? "" : text.slice(end, token.start);
    code += (!gap ? "" : /[\n\r\u2028\u2029]/.test(gap) ? "\n" : " ") + text.slice(token.start, token.end); end = token.end;
  } });
  return { code, program };
}

/** Sort pins by "group" or "group.name" and keep the literal lookup parts because names can contain dots.
 * Allow only `selectPin("group", "name")` and `selectPins("group")` calls with literal names, on
 * `const { selectPin, selectPins } = require("./pins")` or on `require("./pins").selectPin(...)` (scripts/pins.js), so
 * that none can escape the identity. Any other use of the pins module or of those names fails.
 * @param {any} program from scriptSyntax @param {string} name @returns {Array<[string, string[]]>} */
function selectedPins(program, name) {
  const literal = (/** @type {any} */ node) => node?.type === "Literal" && typeof node.value === "string";
  const isPinsImport = (/** @type {any} */ node) => node?.type === "CallExpression" && node.callee.type === "Identifier" &&
    node.callee.name === "require" && node.arguments.length === 1 && literal(node.arguments[0]) &&
    /^(?:\.\.?\/)+pins(?:\.js)?$/.test(node.arguments[0].value);
  const selector = (/** @type {any} */ node) => node?.type === "Identifier" && (node.name === "selectPin" || node.name === "selectPins");
  /** @type {any[]} */ const imports = [];
  /** @type {any[]} */ const uses = [];
  /** @type {Array<{call: any, callee: any, use: any}>} */ const calls = [];
  const allowed = new Set();
  /** @param {any} node @param {any} parent */
  const visit = (node, parent) => {
    if (Array.isArray(node)) { for (const item of node) { visit(item, parent); } return; }
    if (!node || typeof node.type !== "string") { return; }
    if (isPinsImport(node)) { imports.push(node); }
    // A property name is no reference: a shorthand property's reference is its value, a separate node.
    if (selector(node) && !(parent?.type === "MemberExpression" && parent.property === node && !parent.computed) &&
        !(parent?.type === "Property" && parent.key === node && !parent.computed)) { uses.push(node); }
    if (node.type === "VariableDeclarator" && isPinsImport(node.init) && node.id.type === "ObjectPattern" &&
        node.id.properties.every((/** @type {any} */ item) => item.type === "Property" && item.shorthand && selector(item.key))) {
      allowed.add(node.init); for (const item of node.id.properties) { allowed.add(item.value); }
    }
    if (node.type === "CallExpression" && selector(node.callee)) { calls.push({ call: node, callee: node.callee, use: node.callee }); }
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression" && !node.callee.computed &&
        isPinsImport(node.callee.object) && selector(node.callee.property)) {
      calls.push({ call: node, callee: node.callee.property, use: node.callee.object });
    }
    for (const [ key, value ] of Object.entries(node)) { if (key !== "type" && value && typeof value === "object") { visit(value, node); } }
  };
  visit(program, null);
  if (!imports.length) { return []; }
  const pins = new Map();
  for (const { call, callee, use } of calls) {
    checkBuild(call.arguments.length === (callee.name === "selectPin" ? 2 : 1) && call.arguments.every(literal),
      "Pins must be selected by literal names: " + name);
    allowed.add(use);
    const parts = call.arguments.map((/** @type {any} */ item) => item.value);
    pins.set(parts.join("."), parts);
  }
  checkBuild([ ...imports, ...uses ].every(node => allowed.has(node)), "Pins must be selected by literal names: " + name);
  return [ ...pins.keys() ].sort().map(key => [ key, pins.get(key) ]);
}

/** A script's recipe identity: its code (scriptSyntax) and the pins it selects, never its comments or layout.
 * @param {string} file @param {string} [root] repository whose scripts/pins.json it reads @param {{pins?: any}} [cache] */
function scriptIdentity(file, root = path.resolve(__dirname, ".."), cache = {}) {
  const name = path.relative(root, file), text = readBuildText(file, 64 << 20);
  /** @type {ReturnType<typeof scriptSyntax>} */ let syntax;
  try { syntax = scriptSyntax(text); } catch (error) {
    throw new Error("Recipe script is not valid JavaScript: " + name + ": " + (error instanceof Error ? error.message : String(error)),
      { cause: error });
  }
  const { code, program } = syntax, selected = selectedPins(program, name);
  if (selected.length) { cache.pins ??= JSON.parse(readBuildText(path.join(root, "scripts/pins.json"))); }
  const own = (/** @type {any} */ table, /** @type {string} */ key) => table && Object.hasOwn(table, key) ? table[key] : undefined;
  const values = selected.map(([ key, parts ]) => [ key, parts.reduce(own, cache.pins) ]);
  checkBuild(values.every(([ , value ]) => value !== undefined), "Unknown pin selected by " + name);
  return sha256Text(JSON.stringify({ code, pins: Object.fromEntries(values) }));
}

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
    for (const { entry, file, relative } of buildTree(root, { start: source, entries: sortedBuildEntries })) {
      if (!entry.isDirectory()) { files[relative] = fileHash(file); }
    }
  }
  const cache = {};
  const graph = Object.fromEntries(leaves.map(name =>
    [ name, name.endsWith(".js") ? scriptIdentity(path.join(root, name), root, cache) : fileHash(path.join(root, name)) ]));
  for (const [ name, value ] of Object.entries(files)) { if (/\.gypi?$/.test(name)) { graph[name] = value; } }
  return { files, graph };
}

/** Native kernel/Core caches share content tracking, but exclude the fresh AOT controller. Include the whole selected
 * source subtree so newly introduced conditional headers count. @param {string} root @param {"cpu" | "gpu"} kind */
function nativeSourceInputs(root, kind) {
  if (![ "cpu", "gpu" ].includes(kind)) { throw new Error("Unknown native source scope"); }
  const common = [ "binding.gyp", "package.json", "scripts/build-source-inputs.js", "scripts/native-object-cache.js" ];
  const auditScripts = [ "scripts/native-compiler-isolation.js", "scripts/native-audit.js" ];
  const leaves = kind === "cpu" ? [ "scripts/build-native-core.js", "scripts/build-native-windows-core.js",
    "scripts/windows-incremental-build.ps1", "scripts/windows-msbuild-cache.ps1", ...auditScripts,
    "sycl/lib.h", "sycl/etchash/ethash.cpp", "sycl/etchash/ethash.h", "sycl/sha256.h", ...cpuFlagScripts ] :
    [ "scripts/native-gpu-build.js", "scripts/build-native-gpu.js", "scripts/build-native-windows-gpu.js",
      "scripts/build-native-windows-controller.js", "scripts/build-native-release.js",
      "scripts/build-environment.js", "runtime/adaptivecpp-static.patch", "runtime/adaptivecpp-jit.patch",
      "tests/native/dpcpp-static/static-windows.h", ...auditScripts, "scripts/native-sycl-inputs.js", "scripts/native-hcf.js",
      // Payload hashing and static-JIT admission are part of GPU production even though
      // imported by helpers; changing either must invalidate a previously audited object.
      "scripts/native-pe-audit.js", "scripts/native-jit-link.js", "scripts/build-native-windows-hiprtc-sdk.js",
      "scripts/native-dpcpp-pins.js", "scripts/build-native-comgr-sdk.js", "scripts/native-resources.js", "scripts/native-jit-headers.js",
      "scripts/native-cuda-images.js", "scripts/native-cuda-images.cpp", "scripts/native-linux-sysroot.js", "scripts/pins.js",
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

/** Read up to the caller's bound across short reads. Receipts request one extra byte
 * to detect growth, while diagnostics select only the tail with an explicit start offset.
 * @param {number} fd @param {number} limit @param {number | null} [start] */
function readAtMost(fd, limit, start = null) {
  const buffer = Buffer.alloc(limit);
  let used = 0;
  while (used < limit) {
    const count = fs.readSync(fd, buffer, used, limit - used, start === null ? null : start + used);
    if (!count) { break; }
    used += count;
  }
  return buffer.subarray(0, used);
}

/** Freeze one fd and reject growth or truncation. The 256 MiB ceiling covers the largest
 * compiler logs and compile databases. Non-regular files cannot block a build preflight.
 * @param {string} file @param {number} [maximum] @param {import("node:fs").Stats} [expected] */
function readBuildBytes(file, maximum = 8 << 20, expected) {
  const fd = openBuildInput(file, !!expected);
  try {
    const stat = fs.fstatSync(fd);
    if (expected && !sameBuildFile(stat, expected)) { throw new Error("Build receipt changed before admission: " + file); }
    checkBuild(Number.isSafeInteger(maximum) && maximum >= 1 && maximum <= (256 << 20) && stat.isFile() && stat.size >= 1 && stat.size <= maximum,
      "Invalid or excessive build receipt: " + file);
    const data = readAtMost(fd, stat.size + 1), after = fs.fstatSync(fd);
    checkBuild(data.length === stat.size && sameBuildFile(stat, after), "Build receipt changed during admission: " + file);
    return data;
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
  const stat = existingEntry(file);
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
  const stat = existingEntry(directory);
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
  const stat = existingEntry(file);
  if (!stat || !isPlainFile(stat) || (process.platform === "win32"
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
  checkBuild(hasExactBuildFields(tools, names) && !Object.values(tools).some(file => !checkPath(file)), errorMessage);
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
  const stat = existingEntry(file);
  checkBuild(stat && isPlainFile(stat) && (!singleLink || stat.nlink === 1) && fs.realpathSync(file) === file,
    label + " is missing or not a canonical regular file: " + file);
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
    checkCommand(result, `${label} stage failed: ${stage}; inspect ${log}`);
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
  if (!isPlainDirectory(rootStat)) { throw new Error("Cannot freeze non-directory: " + root); }
  for (const entry of sortedBuildEntries(root)) {
    const target = path.join(root, entry.name);
    if (entry.isDirectory()) {
      freezeDirectoryTree(target);
    } else if (entry.isFile()) {
      const targetStat = fs.lstatSync(target);
      if (isPlainFile(targetStat)) {
        fs.chmodSync(target, (targetStat.mode & 0o111) ? 0o555 : 0o444);
      }
    }
  }
  fs.chmodSync(root, 0o555);
}

/** Bind a transport member to the opened inode, with optional empty-file, mode-bit, or SHA-256 constraints.
 * @param {string} file @param {number} maximum @param {string} label
 * @param {boolean | {resolve?: boolean, allowEmpty?: boolean, modeMask?: number, checkMode?: boolean, expected?: string}} [options] */
function handoffFile(file, maximum, label, options = false) {
  const { resolve = false, allowEmpty = false, modeMask = 0, checkMode = true, expected = "" } =
    typeof options === "boolean" ? { resolve: options } : options;
  const identity = fs.lstatSync(file, { bigint: true }),
    mode = Number(identity.mode & 0o7777n),
    canonical = resolve ? path.resolve(file) : file;
  if ((!resolve ? !absolutePath(file) : hasControlChar(file)) || !isPlainFile(identity) ||
      identity.nlink !== 1n || identity.size < (allowEmpty ? 0n : 1n) || identity.size > BigInt(maximum) ||
      (mode & modeMask) !== 0 || path.resolve(fs.realpathSync(file)) !== canonical) {
    throw new Error(label + " must be a bounded canonical singly-linked regular file");
  }
  const sha256 = stableBuildHash(file, identity,
    expected ? label + " changed or differs from its external SHA-256 pin" : label + " changed while it was hashed",
    { checkMode, expected, label });
  if (path.resolve(fs.realpathSync(file)) !== canonical) { throw new Error(label + " changed while it was hashed"); }
  return { bytes: Number(identity.size), sha256, mode: mode & 0o777, identity };
}

/** Bind a relative in-tree symbolic link to its current inode and target text.
 * @param {string} root @param {string} file @param {string} label @param {string} [expectedTarget] */
function stableHandoffSymlink(root, file, label, expectedTarget) {
  const identity = fs.lstatSync(file, { bigint: true }), target = fs.readlinkSync(file),
    resolved = path.resolve(path.dirname(file), target);
  checkBuild(identity.isSymbolicLink() && identity.nlink === 1n && Boolean(target) && !hasControlChar(target) &&
    !path.isAbsolute(target) && (expectedTarget === undefined || target === expectedTarget) &&
    containsBuildPath(root, resolved) && fs.existsSync(resolved) && containsBuildPath(root, fs.realpathSync(file)) &&
    (expectedTarget === undefined || fs.realpathSync(file) === fs.realpathSync(resolved)),
  expectedTarget === undefined ? label + " must resolve to an existing path inside the installed SDK" :
    label + " is not the exact safe relative alias");
  return { target, identity };
}

/** Re-verify that a previously pinned handoff file or symlink still has the same inode and target.
 * @param {string} file @param {{identity: fs.BigIntStats, target?: string}} pin @param {string} label
 * @param {string} [root] */
function verifySameHandoffEntry(file, pin, label, root) {
  const stat = fs.lstatSync(file, { bigint: true });
  if (typeof pin.target === "string") {
    checkBuild(stat.isSymbolicLink() && sameIdentity(stat, pin.identity) && fs.readlinkSync(file) === pin.target &&
      (!root || (containsBuildPath(root, path.resolve(path.dirname(file), pin.target)) &&
        containsBuildPath(root, fs.realpathSync(file)))), label + " changed during handoff production");
    return;
  }
  checkBuild(isPlainFile(stat) && sameIdentity(stat, pin.identity) &&
    path.resolve(fs.realpathSync(file)) === path.resolve(file), label + " changed during handoff production");
}

/** Copy a pinned handoff file exclusively and verify both source stability and copied digest/mode.
 * @param {string} source @param {string} destination @param {number} maximum @param {string} label
 * @param {{expected?: string, mode?: number, modeMask?: number, dirMode?: number, resolve?: boolean, allowEmpty?: boolean}} [options] */
function copyHandoffFile(source, destination, maximum, label, options = {}) {
  const { expected, mode, modeMask = 0, dirMode = 0o700, resolve = false, allowEmpty = false } = options,
    before = handoffFile(source, maximum, label, { resolve, allowEmpty, modeMask }),
    targetMode = mode ?? before.mode;
  if (expected && before.sha256 !== expected) { throw new Error(label + " does not match the admitted receipt"); }
  fs.mkdirSync(path.dirname(destination), { recursive: true, mode: dirMode });
  fs.copyFileSync(source, destination, fs.constants.COPYFILE_EXCL);
  fs.chmodSync(destination, targetMode);
  const copied = handoffFile(destination, maximum, label + " copy", { resolve, allowEmpty, modeMask });
  verifySameHandoffEntry(source, before, label);
  checkBuild(copied.sha256 === before.sha256 && copied.bytes === before.bytes && copied.mode === targetMode,
    label + " copy differs from its source");
  return { bytes: copied.bytes, sha256: copied.sha256, mode: copied.mode, identity: before.identity };
}

/** Serialize and seal a read-only `handoff.json` manifest within a strict byte ceiling.
 * @param {string} outputRoot @param {unknown} handoff @param {number} maxBytes @param {string} label
 * @param {Parameters<typeof handoffFile>[3]} [options] */
function writeHandoffManifest(outputRoot, handoff, maxBytes, label, options = false) {
  const handoffPath = path.join(outputRoot, "handoff.json"), serialized = JSON.stringify(handoff, null, 2) + "\n";
  checkBuild(Buffer.byteLength(serialized) <= maxBytes, label + " exceeds its bound");
  fs.writeFileSync(handoffPath, serialized, { flag: "wx", mode: 0o444 });
  const pin = handoffFile(handoffPath, maxBytes, label, options);
  return { handoffPath, handoffSha256: pin.sha256, pin };
}

/** Walk a canonical handoff directory tree with explicit depth, entry, symlink, and case-folding bounds.
 * @template {{path?: string, file?: string}} T @param {string} root
 * @param {{label: string, maxDepth: number, maxEntries: number, maxFiles?: number, maxDirectories?: number,
 *   allowSymlinks?: boolean, foldCase?: boolean, caseInsensitive?: boolean,
 *   checkRelative?: (member: string) => boolean}} options
 * @param {(file: string, member: string, type: "file" | "symlink", count: number) => T} record */
function walkHandoffTree(root, { label, maxDepth, maxEntries, maxFiles = maxEntries, maxDirectories = maxEntries,
  allowSymlinks = true, foldCase = false, caseInsensitive = false,
  checkRelative = member => relativeMember(member, 2048) && !hasControlChar(member) }, record) {
  const rootStat = fs.lstatSync(root);
  checkBuild(path.isAbsolute(root) && isPlainDirectory(rootStat) &&
    sameCanonicalPath(fs.realpathSync(root), root, caseInsensitive),
  label + " root must be a canonical regular directory");
  const files = /** @type {T[]} */ ([]), directories = /** @type {string[]} */ ([]), folded = new Set();
  let entries = 0;
  /** @param {string} directory @param {string} relative @param {number} depth */
  const visit = (directory, relative, depth) => {
    if (depth > maxDepth) {
      throw new Error(label + " is too deeply nested (exceeds its depth bound or entry or nesting bound)");
    }
    const stat = fs.lstatSync(directory);
    checkBuild(isPlainDirectory(stat) && sameCanonicalPath(fs.realpathSync(directory), directory, caseInsensitive),
      label + " contains a redirected or aliased directory");
    if (relative) {
      if (directories.length >= maxDirectories) { throw new Error(label + " exceeds its directory bound"); }
      directories.push(relative);
    }
    const handle = fs.opendirSync(directory), names = /** @type {string[]} */ ([]);
    try {
      for (let dirent; (dirent = handle.readSync()) !== null;) {
        const { name } = dirent;
        if (!name || name === "." || name === ".." || /[\\/\r\n\0]/.test(name) || hasControlChar(name) ||
            ++entries > maxEntries) {
          throw new Error(label + " inventory exceeds its entry or nesting bound");
        }
        names.push(name);
      }
    } finally { handle.closeSync(); }
    for (const name of names.sort()) {
      const file = path.join(directory, name), member = relative ? relative + "/" + name : name,
        key = foldCase ? member.normalize("NFC").toLowerCase() : "", item = fs.lstatSync(file);
      if (!checkRelative(member) || (foldCase && folded.has(key)) || (item.isSymbolicLink() && !allowSymlinks)) {
        throw new Error(label + " contains a symlink (symbolic link) or an unsafe or case-aliased path (unsafe path): " + file);
      }
      if (foldCase) { folded.add(key); }
      if (isPlainDirectory(item)) { visit(file, member, depth + 1); continue; }
      if ((!item.isSymbolicLink() && !item.isFile()) || files.length >= maxFiles) {
        throw new Error(label + " is not bounded regular files or contains a non-regular or special file: " + file);
      }
      files.push(record(file, member, item.isSymbolicLink() ? "symlink" : "file", files.length + 1));
    }
  };
  visit(root, "", 0);
  const keyOf = (/** @type {T} */ row) => row.path ?? row.file ?? "";
  return {
    files: files.sort((left, right) => keyOf(left) < keyOf(right) ? -1 : keyOf(left) > keyOf(right) ? 1 : 0),
    directories: directories.sort(),
  };
}

/** Create or verify a dedicated workspace bound by an immutable single-link JSON marker file.
 * @param {string} workspace @param {string} markerName @param {unknown} markerValue @param {string} label
 * @param {{create?: boolean, caseInsensitive?: boolean}} [options] */
function admitMarkedWorkspace(workspace, markerName, markerValue, label,
  { create = true, caseInsensitive = false } = {}) {
  const parent = path.dirname(workspace), parentStat = existingEntry(parent),
    marker = path.join(workspace, markerName), body = JSON.stringify(markerValue) + "\n";
  checkBuild(parentStat && isPlainDirectory(parentStat) &&
    sameCanonicalPath(fs.realpathSync(parent), parent, caseInsensitive),
  label + " parent must not use symlink aliases");
  if (!existingEntry(workspace) && create) {
    fs.mkdirSync(workspace, { mode: 0o700 });
    fs.writeFileSync(marker, body, { flag: "wx", mode: 0o600 });
    return workspace;
  }
  ensureCanonicalDirectory(workspace, label, { caseInsensitive });
  try {
    canonicalFile(marker, label + " marker", { maxBytes: 4096, singleLink: true, caseInsensitive });
    checkBuild(fs.readFileSync(marker, "utf8") === body, label + " marker differs");
  } catch (cause) {
    throw new Error(label + " is unmarked or belongs to another checkout", { cause });
  }
  return workspace;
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
    checkCommand(result, failure + name);
    return combined ? text.trim() : result.stdout;
  };
}

/** Stream a build to a fresh log. The caller must record or reject a failed phase.
 * @param {string} file @param {string} command @param {string[]} args @param {string} [cwd]
 * @param {NodeJS.ProcessEnv} [env] @param {number | (() => number)} [timeout] @param {number} [mode] */
function spawnLoggedPhase(file, command, args, cwd, env, timeout, mode) {
  const fd = fs.openSync(file, "wx", mode);
  try {
    // A deadline must include the cost of opening the log.
    const remaining = typeof timeout === "function" ? timeout() : timeout;
    return spawnSync(command, args, { cwd, env, stdio: [ "ignore", fd, fd ], timeout: remaining, maxBuffer: 1 << 20 });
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

/** Controller dependencies allow spaces in paths but not CMake list or expansion syntax.
 * @param {unknown} value @returns {value is string} */
function cmakeLiteral(value) { return safeAbsolutePath(value, /[;"$]/); }

/** Hermes and the I/O libraries must use the same explicit host tools and static CRT.
 * Keep the Linux sysroot and Windows CRT options in their recorded argument positions.
 * @param {{tools:{cc:string,cmake:string,ninja:string,cxx?:string},jobs:number,
 *   platform:NodeJS.Platform,toolchain:string|undefined}} options
 * @param {string[]} names @param {string[]} paths @param {string} message */
function controllerCmake({ tools, jobs, platform, toolchain }, names, paths, message) {
  checkBuild([ "linux", "win32" ].includes(platform) && paths.every(cmakeLiteral) && validJobs(jobs) &&
    (toolchain === undefined || (platform === "linux" && cmakeLiteral(toolchain))), message);
  validateNamedTools(tools, names, message, cmakeLiteral);
  const compiler = [ "-DCMAKE_C_COMPILER:FILEPATH=" + tools.cc.replaceAll("\\", "/") ];
  if (names.includes("cxx") && tools.cxx) {
    compiler.push("-DCMAKE_CXX_COMPILER:FILEPATH=" + tools.cxx.replaceAll("\\", "/"));
  }
  /** @param {string} source @param {string} build @param {string[]} flags */
  return function configure(source, build, flags) {
    return [ tools.cmake, "-S", source, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE:STRING=Release",
      ...compiler, "-DCMAKE_MAKE_PROGRAM:FILEPATH=" + tools.ninja.replaceAll("\\", "/"), ...flags,
      ...(platform === "win32" ? [ "-DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded" ] : []),
      ...(toolchain ? [ "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=" + toolchain ] : []) ];
  };
}

/** Keep the definition order in recorded configure commands, including empty values and lists.
 * @param {Record<string,string|undefined>} values */
function cmakeDefinitions(values) {
  return Object.entries(values).map(([ name, value ]) => "-D" + name + "=" + value);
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

/** Preserve field order in pinned JSON. Only some producer formats attest compilation.
 * A missing compilation claim must never stand in for either true or false.
 * Keep the public boolean types when spreading these frozen defaults into mutable receipts.
 * @typedef {Readonly<{buildOnly: boolean, executed: boolean, publicationQualified: boolean}>} BuildScope
 * @typedef {BuildScope & Readonly<{compiled: boolean}>} CompilationScope
 * @type {Readonly<{buildOnly: BuildScope, compiled: CompilationScope, uncompiled: CompilationScope}>} */
const buildScopes = Object.freeze({
  buildOnly: Object.freeze({ buildOnly: true, executed: false, publicationQualified: false }),
  compiled: Object.freeze({ buildOnly: true, compiled: true, executed: false, publicationQualified: false }),
  uncompiled: Object.freeze({ buildOnly: true, compiled: false, executed: false, publicationQualified: false }),
});

/** Match the producer's exact booleans. The caller owns the enclosing receipt schema.
 * @param {{buildOnly?: unknown, compiled?: unknown, executed?: unknown, publicationQualified?: unknown}} receipt
 * @param {BuildScope & {readonly compiled?: boolean}} scope */
function hasBuildScope(receipt, scope) {
  return receipt.buildOnly === scope.buildOnly && (!Object.hasOwn(scope, "compiled") || receipt.compiled === scope.compiled) &&
    receipt.executed === scope.executed && receipt.publicationQualified === scope.publicationQualified;
}

/** @typedef {{error?: Error | undefined, signal?: NodeJS.Signals | null, status: number | null}} CommandResult */
/** @param {CommandResult} result */
function commandSucceeded(result) {
  return !result.error && !result.signal && result.status === 0;
}

/** Preserve the underlying spawn error and construct expensive diagnostics only on failure.
 * @param {CommandResult} result @param {string | (() => string)} message */
function checkCommand(result, message) {
  if (!commandSucceeded(result)) {
    throw new Error(typeof message === "function" ? message() : message, { cause: result.error });
  }
}

/** @typedef {(condition: unknown, message: string) => asserts condition} BuildAssertion */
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
  const parent = path.dirname(output), stat = existingEntry(parent),
    relative = path.relative(path.resolve(__dirname, ".."), output);
  checkBuild(checkPath(archive), label + " source archive must be an absolute path");
  checkBuild(checkPath(output) && output === path.resolve(output) && stat && isPlainDirectory(stat) &&
    path.relative(fs.realpathSync(parent), parent) === "" && !existingEntry(output) &&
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
    if (!commandSucceeded(result) || result.stderr) {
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

/** Bind `[file, sha256]` pairs into a collision-checked map and verify every on-disk digest.
 * @param {Iterable<readonly [string, string]>} entries @param {string} conflictMessage @param {string} changedPrefix
 * @param {(file: string) => boolean} [checkPath] */
function bindInputHashes(entries, conflictMessage, changedPrefix, checkPath) {
  const files = /** @type {Record<string, string>} */ ({});
  for (const [ file, hash ] of entries) {
    checkBuild((!checkPath || checkPath(file)) && isSha256(hash) &&
      (!Object.hasOwn(files, file) || files[file] === hash), conflictMessage + file);
    files[file] = hash;
  }
  verifyHashes(files, changedPrefix);
  return files;
}

/** Bound listing output separately from extracted data. Producers own their environment and extraction deadline.
 * @param {string} label @param {() => NodeJS.ProcessEnv} env @param {number} timeout @param {number} listingBytes */
function archiveTools(label, env, timeout, listingBytes) {
  /** @param {string} tool @param {string[]} args @param {string} stage @param {number} [maxBuffer] */
  function capture(tool, args, stage, maxBuffer = listingBytes) {
    const result = spawnSync(tool, args, { encoding: "utf8", timeout, maxBuffer, env: env() });
    if (!commandSucceeded(result) || typeof result.stdout !== "string" ||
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
  checkBuild(destination === expected && !existingEntry(destination) &&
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

/** @param {string} file @param {number} maximum @param {string} label
 * @param {Parameters<typeof handoffFile>[3]} [options] */
function readHandoffJson(file, maximum, label, options = false) {
  const pin = handoffFile(file, maximum, label, options);
  return { value: parseHandoffJson(file, pin, label), pin };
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

/** Parse CMakeCache.txt `KEY:TYPE=VALUE` entries into a map, optionally rejecting duplicates.
 * @param {string} text @param {string} [duplicateMessage] @returns {Map<string, string>} */
function parseCMakeCache(text, duplicateMessage) {
  const values = new Map();
  for (const line of text.split(/\r?\n/)) {
    const match = line.match(/^([^#/:][^:=]*):[^=]*=(.*)$/);
    if (!match) { continue; }
    const name = match[1] || "";
    if (duplicateMessage && values.has(name)) { throw new Error(duplicateMessage); }
    values.set(name, match[2] || "");
  }
  return values;
}

/** @param {Record<string, string>} tools */
function toolFingerprints(tools) {
  return Object.fromEntries(Object.entries(tools).map(([ name, file ]) => [ name, { path: file, sha256: fileHash(file) }]));
}

/** binding.gyp is the one table of Core and SYCL sources and their flags. Apart from whole-line comments it is JSON,
 * so it is read as data: gyp expressions are never evaluated, and other syntax fails closed. @param {string} gyp
 * @returns {any} */
function gypTable(gyp) { try { return JSON.parse(gyp.replace(/^[ \t]*#.*$/gm, "")); } catch { return undefined; } }

/** Bodies of every condition with this exact expression in these targets, at any depth. @param {any} targets
 * @param {string} expression @param {1 | 2} [branch] 1 for the body, 2 for its else branch @returns {any[]} */
function gypConditions(targets, expression, branch = 1) {
  return (Array.isArray(targets) ? targets : []).flatMap(node => (Array.isArray(node?.conditions) ? node.conditions : [])
    .flatMap((/** @type {any} */ entry) => Array.isArray(entry) ?
      [ ...(entry[0] === expression && entry[branch] ? [ entry[branch] ] : []), ...gypConditions(entry.slice(1), expression, branch) ] : []));
}

/** Strict proper lexical containment (`file` strictly beneath `root`).
 * @param {string} root @param {string} file */
function containedPath(root, file) {
  const relative = path.relative(root, file);
  return Boolean(relative) && relative !== ".." && !relative.startsWith(".." + path.sep) && !path.isAbsolute(relative);
}

/** @param {string} left @param {string} right @param {boolean} [caseInsensitive] */
function sameCanonicalPath(left, right, caseInsensitive = false) {
  return caseInsensitive ? left.toLowerCase() === right.toLowerCase() : left === right;
}

/** Verify `value` is a plain object whose listed keys deep-equal `expected`.
 * @param {unknown} value @param {Record<string, unknown>} expected @param {string} message */
function checkFields(value, expected, message) {
  checkBuild(isRecord(value) && Object.entries(expected).every(([ key, want ]) => isDeepStrictEqual(value[key], want)), message);
  return /** @type {Record<string, any>} */ (value);
}

/** Admit a canonical non-symlink regular file with optional path, link-count, and size bounds.
 * @param {string} file @param {string} label
 * @param {{maxBytes?: number, minBytes?: number, singleLink?: boolean, caseInsensitive?: boolean,
 *   checkPath?: (value: unknown) => value is string}} [options] */
function canonicalFile(file, label, { maxBytes, minBytes = 0, singleLink = false,
  caseInsensitive = false, checkPath = resolvedPath } = {}) {
  const stat = checkPath(file) ? existingEntry(file) : undefined;
  checkBuild(stat && isPlainFile(stat) && (!singleLink || stat.nlink === 1) &&
    (maxBytes === undefined || (stat.size >= minBytes && stat.size <= maxBytes)) &&
    sameCanonicalPath(fs.realpathSync(file), file, caseInsensitive),
  label + " must be a canonical regular file: " + file);
  return /** @type {fs.Stats} */ (stat);
}

/** Admit a canonical non-symlink directory, creating it if absent when `create` is true.
 * @param {string} directory @param {string} label
 * @param {{allowMissing?: boolean, create?: boolean, mode?: number, caseInsensitive?: boolean}} [options] */
function ensureCanonicalDirectory(directory, label, { allowMissing = false, create = false, mode = 0o700,
  caseInsensitive = false } = {}) {
  let stat = existingEntry(directory);
  if (!stat) {
    if (create) {
      checkBuild(resolvedPath(directory), label + " must be a canonical directory: " + directory);
      const parent = path.dirname(directory), parentStat = existingEntry(parent);
      checkBuild(parentStat && isPlainDirectory(parentStat) &&
        sameCanonicalPath(fs.realpathSync(parent), parent, caseInsensitive),
      label + " parent must be a canonical directory: " + parent);
      fs.mkdirSync(directory, { mode });
      stat = fs.lstatSync(directory);
    } else if (allowMissing) { return false; }
  }
  checkBuild(stat && isPlainDirectory(stat) &&
    sameCanonicalPath(fs.realpathSync(directory), directory, caseInsensitive),
  label + " must be a canonical directory: " + directory);
  return true;
}

/** Admit a brand-new canonical output path disjoint from every existing/declared input root.
 * @param {string} output @param {string} label @param {readonly string[]} [excluded]
 * @param {{caseInsensitive?: boolean, checkPath?: (value: unknown) => value is string}} [options] */
function freshCanonicalOutput(output, label, excluded = [], { caseInsensitive = false, checkPath = resolvedPath } = {}) {
  checkBuild(resolvedPath(output) && checkPath(output) && !existingEntry(output), label + " must be new and canonical");
  const parent = path.dirname(output), parentStat = existingEntry(parent);
  checkBuild(parentStat && isPlainDirectory(parentStat) &&
    sameCanonicalPath(fs.realpathSync(parent), parent, caseInsensitive),
  label + " parent must be a canonical directory");
  for (const input of excluded) {
    const resolved = fs.existsSync(input) ? fs.realpathSync(input) : path.resolve(input);
    checkBuild(!buildPathsOverlap(resolved, output), label + " overlaps an input path");
  }
  return output;
}

/** Non-interactive, file-only Git environment with ambient Git/loader overrides stripped.
 * @param {NodeJS.ProcessEnv} [base] @returns {NodeJS.ProcessEnv} */
function offlineGitEnv(base) {
  /** @type {NodeJS.ProcessEnv} */
  const env = base ? { ...base } : { PATH: "/usr/bin:/bin", LC_ALL: "C" };
  for (const name of Object.keys(env)) { if (/^GIT_|^LD_(?:PRELOAD|AUDIT)$/.test(name)) { delete env[name]; } }
  return Object.assign(env, { GIT_NO_LAZY_FETCH: "1", GIT_NO_REPLACE_OBJECTS: "1", GIT_OPTIONAL_LOCKS: "0",
    GIT_CONFIG_NOSYSTEM: "1", GIT_CONFIG_GLOBAL: "/dev/null", GIT_ATTR_NOSYSTEM: "1", GIT_TERMINAL_PROMPT: "0" });
}

/** Run a synchronous child process with UTF-8 output and fail closed on error, signal, or nonzero exit.
 * @param {string} command @param {readonly string[]} args
 * @param {Omit<import("node:child_process").SpawnSyncOptionsWithStringEncoding, "encoding">} options @param {string} failure */
function runChecked(command, args, options, failure) {
  const result = spawnSync(command, args, { ...options, encoding: "utf8" });
  checkCommand(result, failure);
  return result;
}

/** Run read-only/offline Git with bounded UTF-8 capture.
 * @param {readonly string[]} args
 * @param {{git?: string, cwd?: string, env?: NodeJS.ProcessEnv, timeout?: number, maxBuffer?: number,
 *   failure?: string, rejectStderr?: boolean}} [options] */
function runOfflineGit(args, { git = "/usr/bin/git", cwd, env, timeout = 30000, maxBuffer = 8 << 20,
  failure = "Git command failed", rejectStderr = false } = {}) {
  const result = runChecked(git, args, { cwd, env: env || offlineGitEnv(), timeout, maxBuffer }, failure);
  if (rejectStderr && result.stderr) { throw new Error(failure); }
  return typeof result.stdout === "string" ? result.stdout : "";
}

/** Exclusive copy with post-copy canonical and SHA-256 verification on both source and destination.
 * @param {string} source @param {string} destination @param {string} expectedSha256 @param {string} label
 * @param {number} [mode] */
function copyVerifiedFile(source, destination, expectedSha256, label, mode) {
  canonicalFile(source, label);
  fs.copyFileSync(source, destination, fs.constants.COPYFILE_EXCL);
  if (mode !== undefined) { fs.chmodSync(destination, mode); }
  canonicalFile(destination, label);
  checkBuild(fileHash(source) === expectedSha256 && fileHash(destination) === expectedSha256,
    label + " changed while copying: " + path.basename(destination));
}

/** Verify exact key/value entries in a parsed CMakeCache.txt string.
 * @param {string} text @param {Record<string, string>} expected @param {string} message @param {string} [duplicateMessage] */
function verifyCMakeCache(text, expected, message, duplicateMessage) {
  const values = parseCMakeCache(text, duplicateMessage);
  for (const [ name, value ] of Object.entries(expected)) {
    if (values.get(name) !== value) { throw new Error(message + name); }
  }
  return values;
}

/** Validate CMake `compile_commands.json` entries and derive exact `.o.d` dependency paths inside `build`.
 * @param {string} build @param {unknown} entries @param {number} minCount @param {number} maxCount
 * @param {{graph: string, path: string, leaves: string, duplicate: string}} messages */
function cmakeCompileDepfiles(build, entries, minCount, maxCount, messages) {
  checkBuild(absolutePath(build) && boundedArray(entries, minCount, maxCount), messages.graph);
  const files = (/** @type {readonly unknown[]} */ (entries)).map(row => {
    const output = isRecord(row) && typeof row["output"] === "string" ? row["output"] : "";
    checkBuild(isRecord(row) && row["directory"] === build && output.endsWith(".o") && !/[\\\r\n\0]/.test(output) &&
      !output.split(/[\\/]/).some(part => part === "." || part === ".."), messages.path);
    const object = path.resolve(build, output);
    checkBuild(containedPath(build, object), messages.leaves);
    return object + ".d";
  });
  checkBuild(new Set(files).size === files.length, messages.duplicate);
  return files;
}

/** Verify workflow report files are canonical, single-link, distinct inodes, and disjoint from excluded paths.
 * @param {readonly string[]} files @param {string} label
 * @param {{empty?: readonly boolean[], maxBytes?: number, excluded?: readonly string[]}} [options] */
function verifyWorkflowReportFiles(files, label, { empty, maxBytes = 64 << 20, excluded = []} = {}) {
  const seen = new Set(), stats = [], excludedIds = new Set();
  for (const file of excluded) {
    const stat = fs.lstatSync(file, { bigint: true, throwIfNoEntry: false });
    if (stat) { excludedIds.add(`${stat.dev}:${stat.ino}`); }
  }
  for (const [ index, file ] of files.entries()) {
    checkBuild(resolvedPath(file), label + " must be distinct canonical files");
    const stat = fs.lstatSync(file, { bigint: true }), id = `${stat.dev}:${stat.ino}`;
    checkBuild(!excluded.includes(file) && !excludedIds.has(id),
      label + " must not alias pinned artifacts or build paths");
    checkBuild(!seen.has(id), label + " must be distinct canonical files (reports alias one another)");
    checkBuild(isPlainFile(stat) && stat.nlink === 1n && stat.size <= BigInt(maxBytes) &&
      (!empty?.[index] || stat.size === 0n) && fs.realpathSync(file) === file,
    label + " must be distinct canonical " + (empty?.[index] ? "empty " : "") + "files");
    seen.add(id); stats.push(stat);
  }
  return stats;
}

/** Share argv and sync/async failure handling. Callers check their own require.main because
 * a preload can cache this module before Node assigns the entry point.
 * @param {boolean} isMain @param {(args: string[]) => unknown} fn @param {(error: unknown) => void} [report] */
function invokeCli(isMain, fn, report = error => console.error(error instanceof Error ? error.message : String(error))) {
  if (!isMain) { return; }
  const fail = (/** @type {unknown} */ error) => {
    report(error);
    process.exitCode = 1;
  };
  try {
    const result = fn(process.argv.slice(2));
    if (result && typeof (/** @type {any} */ (result)).then === "function") {
      /** @type {Promise<unknown>} */ (result).catch(fail);
    }
  } catch (error) { fail(error); }
}

/** Run a CLI entrypoint (sync or async) and report failures on stderr with exit code 1.
 * @param {boolean} isMain @param {(args: string[]) => unknown} fn */
function runCliMain(isMain, fn) {
  invokeCli(isMain, fn, error => process.stderr.write((error instanceof Error ? error.message : String(error)) + "\n"));
}

/** Fixed-arity producers require every argument. Preserve each CLI's diagnostic convention:
 * undefined prints the raw error, null prints its message without a fallback for non-Errors.
 * @param {boolean} isMain @param {number} arity @param {string} usage @param {string | null | undefined} fallback
 * @param {(...args: string[]) => unknown} run */
function runPositionalCli(isMain, arity, usage, fallback, run) {
  runProducerCli(isMain, fallback, args => {
    checkBuild(args.length === arity && args.every(Boolean), usage);
    return run(...args);
  });
}

/** @param {boolean} isMain @param {string | null | undefined} fallback @param {(args: string[]) => unknown} run */
function runProducerCli(isMain, fallback, run) {
  invokeCli(isMain, run, error => console.error(fallback === undefined ? error : error instanceof Error ? error.message : fallback ?? error));
}

/** Bind tool descriptors to the bytes parsed, retaining each producer's path policy.
 * @param {boolean} isMain @param {string} usage @param {string} failure @param {(file: string) => boolean} absolute
 * @param {(file: string) => void} admit
 * @param {(archive: string, output: string, config: ReturnType<typeof readBuildJson>, sha256: string, file: string) => void} build */
function runArchiveCli(isMain, usage, failure, absolute, admit, build) {
  runPositionalCli(isMain, 3, usage, failure, (archive, output, file) => {
    checkBuild(absolute(file), usage);
    admit(file);
    const { value, sha256 } = readBuildJsonSnapshot(file);
    build(archive, output, value, sha256, file);
  });
}

module.exports = { acppGpuProfiles, gpuProfileBuildOrder, gpuProfilesSorted, buildScopes, hasBuildScope, isPlainDirectory, isPlainFile, existingEntry, checkCommand, commandSucceeded,
  gypTable, gypConditions, boundedArray, parseHandoffJson, readHandoffJson, validHashMap, archiveTools, archiveDestination,
  loggedProbe, pinSourceArchive, archiveListing, sameInventory, verifyHashes, bindInputHashes, buildDescriptor,
  linkSearchRoots, linkerFiles, staticLinkLibrary, checkBuild, boundedInteger, validJobs, hashesMatch,
  sdkProbe, spawnLoggedPhase, writeBuildReceipt, cmakeLiteral, controllerCmake, cmakeDefinitions, cmakeTargets,
  absolutePath, normalizedPath, resolvedPath, sameBuildFile, sameIdentity, sameBuildIdentity,
  handoffFile, stableHandoffSymlink, verifySameHandoffEntry, copyHandoffFile, writeHandoffManifest,
  walkHandoffTree, admitMarkedWorkspace, freezeTree, writableMode,
  recordedParallelJobs, regularFile, relativeMember, runLoggedCommand, compilerIncludePaths,
  containsBuildPath, containedPath, sameCanonicalPath, checkFields, canonicalFile, ensureCanonicalDirectory,
  freshCanonicalOutput, offlineGitEnv, runChecked, runOfflineGit, copyVerifiedFile, verifyCMakeCache,
  cmakeCompileDepfiles,
  verifyWorkflowReportFiles, invokeCli, runCliMain, runPositionalCli, runProducerCli, runArchiveCli, requireLinuxBuild,
  buildPathsOverlap, isBuildIncludeDirectory, nativeBuildJobs, fileHash, hashFileRange, stableBuildHash,
  inventoryRegularFileTree, directoryEntries, inventoryEntries, sortedBuildEntries, buildTree, walk, sourceInputs, nativeSourceInputs,
  verifySourceInputs, readAtMost, readBuildBytes, readBuildJson, readBuildText,
  hasExactBuildFields, requireBuildFields, canonicalBuildFile, readBuildJsonSnapshot, readCanonicalBuildJson,
  canonicalBuildDirectory, hasBuildDirectoryEntries, verifyBuildDirectoryEntries,
  verifyStableBuildBytes, verifyStableBuildJson, buildDependencies, buildFileInputs, completeBuildInputs,
  isSha256, isUuid, hasControlChar, isRecord, sha256Text, scriptIdentity, writeJsonExclusive, safeAbsolutePath, regularInputFile,
  validateNamedTools, runLoggedSdkStage, cmakeCompilerIdentities, checkManagedRoot, regularFileSnapshot, verifyFileSnapshot,
  freezeDirectoryTree, toolFingerprints, parseCMakeCache };
