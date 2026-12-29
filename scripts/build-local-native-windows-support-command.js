"use strict";

// Windows producer selection, handoff verification, and the native-Windows half of the WSL release build.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual, isDeepStrictEqual: equal } = require("node:util");
const { buildScopes, hasBuildScope, isPlainFile, isPlainDirectory, existingEntry, hasExactBuildFields,
  hasExactBuildFields: exact, requireBuildFields, buildPathsOverlap, fileHash, sameBuildFile, scriptIdentity,
  readBuildJson, readBuildJsonSnapshot, readCanonicalBuildJson, nativeSourceInputs, sourceInputs,
  verifySourceInputs, sha256Text, hasControlChar, isSha256, isRecord, isUuid, boundedInteger, boundedArray,
  relativeMember, sortedBuildEntries, checkBuild, resolvedPath, ensureCanonicalDirectory, runChecked,
  containedPath, sameCanonicalPath, walkHandoffTree, runCliMain } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { ioPins, ioRecipeFiles, nativeIoInputs } = require("./build-native-io"),
  { opensslPin, opensslBuildRecipe, toolNames: opensslToolNames } = require("./build-native-openssl"),
  { hermesPins, hermesRecipeFiles } = require("./build-native-hermes"),
  sources = require("./fetch-native-sdk-sources"),
  { sourceRecipe, origins, ioSourceRecipe, ioArchiveUrls, buildArchiveUrls } = sources,
  { isStaticArchive } = require("./native-audit"), catalog = require("../runtime/windows-intel-runtime.json");
const repo = fs.realpathSync(path.resolve(__dirname, "..")), toolKeys = {
  core: [ "nodeGyp", "msbuild", "dumpbin", "python", "compiler" ], io: [ "cmake", "cc", "ninja" ],
  openssl: opensslToolNames("win32"), hermes: [ "git", "cmake", "cc", "cxx", "ninja" ],
};

const MAX_FILES = 50000, MAX_ENTRIES = 100000, MAX_DEPTH = 64, MAX_BYTES = 512 << 20;

/** @param {unknown} name @returns {name is string} */
function safeRelative(name) {
  return relativeMember(name, 4096) && !hasControlChar(name) && name.split("/").every(part => !/[<>:"|?*]/.test(part) &&
      !/[. ]$/.test(part) && !/^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)/i.test(part));
}

/** Read the entire small handoff inventory with bounded hashing and reject path aliases.
 * @param {string} root @returns {{files:Record<string,{bytes:number,sha256:string}>,dirs:Set<string>,bytes:number}} */
function windowsControllerInventory(root) {
  const caseInsensitive = process.platform === "win32",
    files = /** @type {Record<string,{bytes:number,sha256:string}>} */ (Object.create(null));
  let bytes = 0;
  const { directories } = walkHandoffTree(root, { label: "Windows controller handoff", maxDepth: MAX_DEPTH - 1,
    maxEntries: MAX_ENTRIES, maxFiles: MAX_FILES, allowSymlinks: false, foldCase: true, caseInsensitive,
    checkRelative: safeRelative }, (full, relative) => {
    const stat = fs.lstatSync(full);
    ensure(stat.nlink === 1 && (bytes += stat.size) <= MAX_BYTES &&
      sameCanonicalPath(fs.realpathSync(full), full, caseInsensitive),
    "Windows controller handoff exceeds regular-file bounds");
    files[relative] = { bytes: stat.size, sha256: fileHash(full) };
    return { path: relative };
  });
  return { files, dirs: new Set(directories), bytes };
}

/** @typedef {typeof catalog.libraries[number] & {kind:"library"} |
 * typeof catalog.licenses[number] & {kind:"license"}} RuntimeEntry */
/** @param {string} file @param {string} label @param {string} [message] */
function regular(file, label, message = label + " must be a canonical regular file") {
  const stat = existingEntry(file);
  ensure(path.isAbsolute(file) && stat && isPlainFile(stat) &&
    path.resolve(fs.realpathSync(file)).toLowerCase() === path.resolve(file).toLowerCase(),
  message);
  return stat;
}

// Validate the same catalog before deriving producer paths or admitting a transported receipt.
function readIntelRuntimePins() {
  ensure(exact(catalog, [ "compiler", "libraries", "licenses", "version" ]) &&
    exact(catalog.compiler, [ "sha256", "version" ]) && catalog.version === 1 &&
    typeof catalog.compiler.version === "string" && catalog.compiler.version.length <= 32 &&
    /^\d{4}\.\d+(?:\.\d+)?$/.test(catalog.compiler.version) && isSha256(catalog.compiler.sha256) &&
    Array.isArray(catalog.libraries) && catalog.libraries.length === 5 &&
    Array.isArray(catalog.licenses) && catalog.licenses.length === 3,
  "Intel runtime pin catalog has an unsupported shape or version");
  const destinations = new Set();
  let bytes = 0;
  for (const row of [ ...catalog.libraries, ...catalog.licenses ]) {
    ensure(row && safeRelative(row.source) && safeRelative(row.path) && Number.isSafeInteger(row.bytes) && row.bytes >= 1 &&
      (bytes += row.bytes) <= MAX_BYTES && isSha256(row.sha256) && !destinations.has(row.path.toLowerCase()),
    "Intel runtime pin catalog contains an invalid or duplicate file row");
    destinations.add(row.path.toLowerCase());
  }
  const libraries = catalog.libraries.map(row => {
    ensure(exact(row, [ "bytes", "name", "path", "sha256", "source" ]) && typeof row.name === "string" &&
      /^[a-z0-9_.-]+\.lib$/i.test(row.name) && row.source === "lib/" + row.name && row.path === "intel-runtime/" + row.source,
    "Invalid pinned Windows Intel runtime library row");
    return { name: row.name, path: row.path, bytes: row.bytes, sha256: row.sha256 };
  });
  const licenses = catalog.licenses.map(row => {
    ensure(exact(row, [ "bytes", "path", "sha256", "source" ]) && row.path === "intel-runtime/licenses/" + row.source,
      "Invalid pinned Windows Intel runtime license row");
    return { path: row.path, bytes: row.bytes, sha256: row.sha256 };
  });
  return { compiler: catalog.compiler, libraries, licenses };
}

/** @param {string} compilerFile */
function intelRuntimePlan(compilerFile) {
  const pins = readIntelRuntimePins(), suffix = "/compiler/" + pins.compiler.version + "/bin/icx-cl.exe";
  ensure(typeof compilerFile === "string" && path.isAbsolute(compilerFile) &&
    compilerFile.replaceAll("\\", "/").toLowerCase().endsWith(suffix),
  "Intel runtime export requires the selected catalog icx-cl compiler path");
  const compilerRoot = path.dirname(path.dirname(compilerFile));
  const entries = /** @type {RuntimeEntry[]} */ ([ ...catalog.libraries.map(entry => ({ ...entry, kind: "library" })),
    ...catalog.licenses.map(entry => ({ ...entry, kind: "license" })) ]);
  return { pins, entries: entries.map(entry => ({ ...entry, source: path.join(compilerRoot, ...entry.source.split("/")) })) };
}

/** @param {string} compilerFile @returns {RuntimeEntry[]} */
function windowsControllerIntelRuntimeEntries(compilerFile) { return intelRuntimePlan(compilerFile).entries; }

/** @param {string} compilerFile @param {string} outputRoot @param {Ledger} ledger */
function copyWindowsControllerIntelRuntime(compilerFile, outputRoot, ledger) {
  const compilerStat = regular(compilerFile, "Intel 2026.2 compiler"), compilerSha256 = fileHash(compilerFile),
    { entries, pins } = intelRuntimePlan(compilerFile);
  ensure(compilerStat.size >= 1 && compilerSha256 === pins.compiler.sha256, "Intel compiler content differs from the selected 2026.2 runtime pins");
  for (const entry of entries) {
    const stat = regular(entry.source, "Intel runtime " + entry.path), sha256 = fileHash(entry.source);
    if (stat.size !== entry.bytes || sha256 !== entry.sha256 ||
        entry.kind === "library" && !isStaticArchive(entry.source)) {
      throw new Error("Intel runtime input differs from its selected 2026.2 pin: " + entry.path);
    }
    copyPath(entry.source, path.join(outputRoot, ...entry.path.split("/")), entry.path, ledger);
  }
  const compiler = { path: compilerFile, sha256: compilerSha256 }, sourceFiles = [ compiler,
    ...entries.map(entry => ({ path: entry.source, sha256: entry.sha256 })) ];
  if (sourceFiles.some(row => fileHash(row.path) !== row.sha256)) { throw new Error("Intel runtime source changed"); }
  return { record: { compiler, libraries: pins.libraries, licenses: pins.licenses }, sourceFiles };
}

/** @param {string} file @param {number} maximum @param {string} label */
function readJson(file, maximum, label) {
  const stat = regular(file, label);
  if (stat.size > maximum) { throw new Error(label + " exceeds its size bound"); }
  return readBuildJson(file, maximum);
}

/** @param {unknown} name @returns {name is string} */
function windowsHermesSourceName(name) {
  return typeof name === "string" && name.length <= 160 && /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name) && safeRelative(name);
}

/** @param {unknown} value @returns {value is string} */
function canonicalHermesOriginalRoot(value) {
  return typeof value === "string" && value.length <= 4096 && path.posix.isAbsolute(value) && !hasControlChar(value) &&
    path.posix.normalize(value) === value && path.posix.resolve(value) === value && !value.includes("\\") &&
    value !== "/" &&
    path.posix.basename(value) === "hermes" && path.posix.basename(path.posix.dirname(value)) === "roots";
}

const invalidRoot = "Hermes source original root must be a canonical POSIX roots/hermes path";

/** @param {string} dir */
function isDirectory(dir) {
  const stat = existingEntry(dir);
  return stat?.isDirectory() && fs.realpathSync(dir).toLowerCase() === path.resolve(dir).toLowerCase();
}

/** @param {{hermesExtractRoot:string,hermesSourceName:string}} input */
function validSource({ hermesExtractRoot: root, hermesSourceName }) {
  return windowsHermesSourceName(hermesSourceName) && typeof root === "string" && path.isAbsolute(root) &&
    path.resolve(root) === root && !hasControlChar(root);
}

/** The fetcher records acquisition history. Only the original source reader additionally
 * requires the current fetcher binary. @param {any} row @param {string} target @param {ReturnType<typeof sourceInputs>} recipe */
function matchesControllerFetch(row, target, recipe) {
  return row?.version === 1 && row.target === target && row.status === "PASS" && row.networked === true &&
    row.buildOnly === true && row.compiled === false && row.publicationQualified === false && isSha256(row.fetcherSha256) &&
    equal(row.recipe, { sha256: sha256Text(JSON.stringify(recipe)), files: recipe.graph });
}

/** @param {any} fetch @param {any} roots @param {string} origin */
function matchesHermesFetch(fetch, roots, origin) {
  const bare = fetch?.components?.hermes;
  return matchesControllerFetch(fetch, "hermes", sourceRecipe("hermes")) &&
    exact(fetch.components, [ "hermes" ]) && bare?.origin === origin && bare.revision === hermesPins.revision &&
    bare.gitDirectory === "bare" && bare.shallow === true && bare.partialClone === false &&
    exact(roots, [ "hermes" ]) && bare.root === roots.hermes && typeof roots.hermes === "string" &&
    path.posix.isAbsolute(roots.hermes) && !roots.hermes.split("/").some((/** @type {string} */ part) => part === "." || part === "..") &&
    typeof fetch.git?.path === "string" && path.posix.isAbsolute(fetch.git.path) && isSha256(fetch.git.sha256);
}

/** The original WSL fetch receipts bind source paths but are never rewritten for transport.
 * @param {{hermesExtractRoot:string,hermesSourceName:string}} input @param {string} [originalRoot] */
function readWindowsHermesSource(input, originalRoot) {
  ensure(exact(input, [ "hermesExtractRoot", "hermesSourceName" ]) && validSource(input),
    "Windows Hermes source reader needs its exact canonical extracted root and safe archive root name");
  const { hermesExtractRoot: root, hermesSourceName: name } = input, source = path.join(root, name);
  if (originalRoot === undefined) { originalRoot = "/tmp/" + name + "/roots/hermes"; }
  if (!canonicalHermesOriginalRoot(originalRoot)) { throw new Error(invalidRoot); }
  ensure(isDirectory(path.dirname(root)) && isDirectory(root), "Windows Hermes extracted source root or its parent is missing or redirected");
  if (!isDirectory(source)) { throw new Error("Windows Hermes archive root is missing or redirected"); }
  const rootsFile = path.join(source, "roots.json"), fetchFile = path.join(source, "fetch.json"),
    roots = readJson(rootsFile, 1 << 20, "Hermes source roots receipt"),
    fetch = readJson(fetchFile, 4 << 20, "Hermes source fetch receipt");
  regular(path.join(source, "roots/hermes/config"), "Extracted Hermes bare-source configuration");
  ensure(matchesHermesFetch(fetch, roots, origins.hermes) && roots.hermes === originalRoot && exact(fetch.git, [ "path", "sha256" ]) &&
    fetch.fetcherSha256 === scriptIdentity(path.join(repo, "scripts/fetch-native-sdk-sources.js")),
  "Hermes source receipts do not bind the original pinned bare Git root and current source recipe");
  return { source: path.join(source, "roots/hermes"), rootsFile, fetchFile, fetch,
    fetchSha256: fileHash(fetchFile), rootsSha256: fileHash(rootsFile) };
}

/** The archive comes from the original Linux Hermes source cohort; do not fetch Git on Windows.
 * @param {{kind:string,hermesExtractRoot:string,hermesSourceTar:string,hermesSourceName:string}} state
 * @param {string} tarTool @param {number} timeoutMs @param {string} [originalRoot] */
function extractWindowsHermesSource(state, tarTool, timeoutMs, originalRoot) {
  ensure(state && state.kind === "hermes" && validSource(state) && typeof state.hermesSourceTar === "string" &&
    path.isAbsolute(state.hermesSourceTar) && typeof tarTool === "string" && path.isAbsolute(tarTool),
  "Windows Hermes source extraction needs its exact role, safe root names and absolute paths");
  if (originalRoot !== undefined && !canonicalHermesOriginalRoot(originalRoot)) { throw new Error(invalidRoot); }
  const { hermesSourceName, hermesExtractRoot, hermesSourceTar: archive } = state;
  ensure(isDirectory(path.dirname(hermesExtractRoot)) && !existingEntry(hermesExtractRoot) &&
    Number.isSafeInteger(timeoutMs) && timeoutMs >= 1000 && timeoutMs <= 30 * 60 * 1000,
  "Windows Hermes source extraction needs a safe root, canonical new output and bounded tar timeout");
  regular(tarTool, "Hermes source tar tool");
  const archiveStat = regular(archive, "Same-run Hermes source tar");
  if (archiveStat.size < 1024 || archiveStat.size > 2 ** 31) { throw new Error("Hermes tar outside its 2 GiB bound"); }
  /** @param {string[]} args @param {number} maxBuffer */
  const runTar = (args, maxBuffer) => runChecked(tarTool, args, { windowsHide: true, timeout: timeoutMs, maxBuffer },
    "Same-run Hermes source tar operation failed").stdout || "";
  const names = runTar([ "-tf", archive ], 64 << 20).split(/\r?\n/).filter(Boolean),
    verbose = runTar([ "-tvf", archive ], 64 << 20).split(/\r?\n/).filter(Boolean);
  ensure(names.length && names.length <= 200000 && names.length === verbose.length && !names.some(name => {
    const normalized = name.endsWith("/") ? name.slice(0, -1) : name;
    return !safeRelative(normalized) || normalized.split("/")[0] !== hermesSourceName;
  }) && !verbose.some(line => ![ "-", "d" ].includes(line[0] || "")),
  "Same-run Hermes source tar has unsafe paths, links, special files or roots");
  const required = [ "roots/hermes/config", "fetch.json", "roots.json" ];
  ensure(!required.some(file => !names.includes(hermesSourceName + "/" + file)),
    "Same-run Hermes source tar omits its bare source or original fetch receipts");
  fs.mkdirSync(hermesExtractRoot, { mode: 0o700 });
  runTar([ "-xf", archive, "-C", hermesExtractRoot, "--", hermesSourceName ], 4 << 20);
  return { ...readWindowsHermesSource({ hermesExtractRoot, hermesSourceName }, originalRoot),
    tarSha256: fileHash(archive) };
}

/** Keep the producer's ordinal sort independent of the runner locale. @param {string} a @param {string} b */
function compare(a, b) {
  if (a === b) { return 0; }
  return a < b ? -1 : 1;
}

/** @typedef {{files:Array<{path:string,bytes:number,sha256:string}>,bytes:number}} Ledger */
/** @param {string} source @param {string} target @param {string} relative @param {Ledger} ledger */
function copyPath(source, target, relative, ledger) {
  if (!safeRelative(relative)) { throw new Error("Windows controller selected path is unsafe"); }
  const stat = fs.lstatSync(source);
  ensure(!stat.isSymbolicLink() && fs.realpathSync(source).toLowerCase() === path.resolve(source).toLowerCase(),
    "Windows controller SDK selection contains a symlink or redirected path");
  if (stat.isDirectory()) {
    fs.mkdirSync(target, { recursive: true });
    for (const entry of sortedBuildEntries(source)) {
      ensure(entry.isDirectory() || entry.isFile(), "Windows controller SDK selection contains a special file");
      copyPath(path.join(source, entry.name), path.join(target, entry.name), relative + "/" + entry.name, ledger);
    }
    return;
  }
  if (!stat.isFile() || ledger.files.length >= MAX_FILES || (ledger.bytes += stat.size) > MAX_BYTES) {
    throw new Error("Windows controller selected files exceed their regular-file count/size bound");
  }
  fs.mkdirSync(path.dirname(target), { recursive: true });
  const sha256 = fileHash(source);
  fs.copyFileSync(source, target, fs.constants.COPYFILE_EXCL);
  const copied = fs.lstatSync(target);
  ensure(isPlainFile(copied) && copied.size === stat.size && fileHash(target) === sha256,
    "Windows controller SDK handoff copy differs from the producer output");
  ledger.files.push({ path: relative, bytes: stat.size, sha256 });
}

/** @param {string} root @param {string} name */
function windowsControllerPackageInventory(root, name) {
  const { files, dirs, bytes } = windowsControllerInventory(root);
  const rows = Object.entries(files).map(([ path, row ]) => ({ path, ...row })).sort((a, b) => compare(a.path, b.path));
  if (!rows.length) { throw new Error("Windows controller package is empty"); }
  const members = [ name, ...Array.from(dirs, dir => name + "/" + dir), ...rows.map(row => name + "/" + row.path) ];
  return { files: rows, members: members.sort(), bytes };
}

/** @param {Array<{path:string,bytes:number,sha256:string}>} files @param {unknown} sources */
function verifyWindowsHermesSourceHandoff(files, sources) {
  const prefix = "hermes/source/", selected = files.filter(row => row.path.startsWith(prefix));
  if (!selected.length || !isRecord(sources) || selected.some(row => {
    const sourcePath = row.path.slice(prefix.length);
    return !safeRelative(sourcePath) || !isSha256(row.sha256) || Reflect.get(sources, sourcePath) !== row.sha256;
  })) { throw new Error("Windows Hermes selected source files do not match the producer's tracked-source hashes"); }
  return selected.length;
}

/** Verify the portable COFF archive against the original Core receipt and current header closure.
 * @param {{output:string,include:string}} state */
function auditWindowsNativeCoreOutput(state) {
  const archive = path.join(state.output, "cpu-core.lib"), receiptFile = path.join(state.output, "inputs.json"),
    receiptStat = fs.lstatSync(receiptFile), archiveStat = fs.lstatSync(archive);
  ensure(receiptStat.isFile() && archiveStat.isFile() && isStaticArchive(archive),
    "Windows Core output is not a regular static COFF archive with a regular receipt");
  const { value: receipt, sha256: receiptSha256 } = readBuildJsonSnapshot(receiptFile),
    archiveSha256 = fileHash(archive), { archive: fact, compiler } = receipt;
  ensure(receipt.target === "win32" && receipt.gpu === true && receipt.portable === true &&
    hasBuildScope(receipt, buildScopes.buildOnly) && compiler &&
    /^2026\.2(?:\.|$)/.test(compiler.version || "") && compiler.target === "x86_64-pc-windows-msvc" &&
    receipt.objectSha256 === archiveSha256 && fact && fact.path === archive && fact.sha256 === archiveSha256 &&
    fact.bytes === archiveStat.size && fact.stubs === false && Number.isSafeInteger(fact.coffTableCount) &&
    fact.coffTableCount >= 1 && fact.coffTableCount === fact.machineCount &&
    fact.machineCount === fact.x64MachineCount,
  "Windows Core receipt fails the portable x64 consumer contract");
  verifySourceInputs(receipt.sourceState, nativeSourceInputs(repo, "cpu"), "Windows Core CI handoff");
  ensure(isRecord(receipt.headerHashes) &&
    Object.keys(receipt.headerHashes).length && Object.keys(receipt.headerHashes).length <= 4096,
  "Windows Core receipt has no bounded libuv-header input closure");
  if (!isDirectory(state.include)) { throw new Error("Windows Core libuv include root is redirected"); }
  const headers = new Set();
  for (const [ file, hash ] of Object.entries(receipt.headerHashes)) {
    ensure(path.isAbsolute(file) && isSha256(hash), "Windows Core header receipt is malformed");
    const header = fs.lstatSync(file);
    ensure(containedPath(state.include, file) && /\.(?:h|hpp|inc)$/i.test(file) && header.isFile() &&
      fs.realpathSync(file).toLowerCase() === path.resolve(file).toLowerCase() && fileHash(file) === hash,
    "Windows Core header input changed or escaped the pinned libuv include root");
    headers.add(path.relative(state.include, file).replaceAll("\\", "/"));
  }
  ensure(headers.has("uv.h") && headers.has("uv/win.h"), "Windows Core libuv header closure is incomplete");
  return { archive, receiptFile, archiveSha256, receiptSha256, receipt, bytes: archiveStat.size };
}

/** I/O fingerprints by executable path. OpenSSL records each tool by role.
 * @param {{cmake:string,cc:string,ninja:string}} io @param {Record<string,string>} openssl
 * @param {typeof fileHash} [hash] */
function ioFingerprints({ cmake, cc, ninja }, openssl, hash = fileHash) {
  const ioTools = Object.fromEntries([ cmake, cc, ninja ].map(file => [ file, hash(file) ])),
    sslTools = Object.fromEntries(Object.entries(openssl).map(([ name, file ]) =>
      [ name, { path: file, sha256: hash(file) }]));
  return { ioTools, sslTools };
}

/** @param {{patches:string[]}} plan @param {Record<string,string>} tools @param {typeof fileHash} [hash] */
function hermesEvidence(plan, tools, hash = fileHash) {
  const files = [ ...Object.values(tools), ...plan.patches.map(file => path.join(repo, file)) ];
  return { producerRecipe: sourceInputs(repo, [], hermesRecipeFiles("win32")),
    fingerprints: Object.fromEntries(files.map(file => [ file, hash(file) ])) };
}

/** The build plan owns the commands. Receipts only attest the selected source, tools and artifacts.
 * @param {ReturnType<typeof import("./build-native-hermes").hermesSdkPlan>} plan
 * @param {any} result @param {any} before @param {unknown} recipe @param {unknown} fingerprints */
function matchesHermes(plan, result, before, recipe, fingerprints) {
  const identity = { pins: hermesPins, recipe, fingerprints, sources: result.sources };
  return equal(before, { ...identity, configure: plan.configure, compile: plan.compile }) &&
    exact(result.artifacts, Object.keys(plan.artifacts)) && equal(result, { ...identity, version: 1, target: "win32",
    source: plan.source, build: plan.build, buildOnly: true, publicationQualified: false,
    artifacts: result.artifacts });
}

/** @param {Record<string,string>} files @param {any} artifacts @param {string} label @param {typeof fileHash} [hash] */
function verifyHermesArtifacts(files, artifacts, label, hash = fileHash) {
  for (const [ name, file ] of Object.entries(files)) {
    const row = artifacts[name], stat = regular(file, "Hermes " + name + " output");
    if (row?.path !== file || row.bytes !== stat.size || !isSha256(row.sha256) ||
        hash(file) !== row.sha256 || name !== "compiler" && !isStaticArchive(file)) { throw new Error(label + name); }
  }
}

const hermesLibraries = { runtime: "build/lib/hermesvmlean_a.lib", jsi: "build/jsi/jsi.lib",
    context: "build/external/boost/boost_1_86_0/libs/context/boost_context.lib" },
  hermesSelection = [ "source/LICENSE", "source/include", "source/API", "source/public", "build/lib/config",
    ...Object.values(hermesLibraries), "before.json", "result.json" ],
  sslLibraries = [ "lib/libcrypto.lib", "lib/libssl.lib" ];

/** Select the two static OpenSSL archives and headers, excluding the producer's executable.
 * @param {Record<string,string>} artifacts */
function sslSelection(artifacts) {
  const names = Object.keys(artifacts);
  ensure(!sslLibraries.some(file => !names.includes(file)) && !names.some(file => !safeRelative(file) ||
  !file.startsWith("include/") && file !== "bin/openssl.exe" && !sslLibraries.includes(file)),
  "OpenSSL admission omits a selected library or contains an unexpected artifact");
  return names.filter(file => file !== "bin/openssl.exe").sort();
}

/** @typedef {{root:string,artifacts:Record<string,string>,receipt:string}} SupportSdk */
/** Select and pin the same public files for both transports. The adapter supplies the OpenSSL tool record.
 * @param {string} root @param {SupportSdk} io @param {SupportSdk} ssl @param {string} ioFetch
 * @param {string} opensslFetch @param {Ledger} ledger */
function copyIo(root, io, ssl, ioFetch, opensslFetch, ledger) {
  /** @param {string} source @param {string} relative @param {string} [pin] */
  function copy(source, relative, pin) {
    const output = path.join(root, relative);
    if (pin !== undefined && fileHash(source) !== pin) { throw new Error("Selected artifact changed before handoff"); }
    copyPath(source, output, relative, ledger);
    if (pin !== undefined && fileHash(output) !== pin) { throw new Error("Copied artifact differs from admission"); }
  }
  for (const file of Object.keys(io.artifacts).sort()) {
    ensure(safeRelative(file) && /^(include|lib)\//.test(file), "I/O SDK admission contains a non-selected handoff path");
    copy(path.join(io.root, file), "io-sdk/" + file, io.artifacts[file]);
  }
  copy(io.receipt, "io-sdk/result.json");
  for (const file of sslSelection(ssl.artifacts)) {
    copy(path.join(ssl.root, file), "openssl-sdk/" + file, ssl.artifacts[file]);
  }
  copy(path.join(ssl.root, "source/LICENSE.txt"), "openssl-sdk/source/LICENSE.txt");
  copy(ssl.receipt, "openssl-sdk/result.json");
  copy(ioFetch, "provenance/io-fetch.json");
  copy(opensslFetch, "provenance/openssl-fetch.json");
}

/** @param {string} root @param {string} sdk @param {string} fetch @param {string} roots @param {Ledger} ledger */
function copyHermes(root, sdk, fetch, roots, ledger) {
  for (const file of hermesSelection) {
    copyPath(path.join(sdk, file), path.join(root, "hermes", file), "hermes/" + file, ledger);
  }
  copyPath(fetch, path.join(root, "provenance/hermes-fetch.json"), "provenance/hermes-fetch.json", ledger);
  copyPath(roots, path.join(root, "provenance/hermes-roots.json"), "provenance/hermes-roots.json", ledger);
}

/** Bind the selected producer and source digests, independently of their local or CI transport.
 * @param {"io"|"hermes"} kind @param {string} first @param {string} second @param {string} fetch
 * @param {string} other @param {unknown} [intelRuntime] */
function supportHandoff(kind, first, second, fetch, other, intelRuntime) {
  const common = { version: 1, format: "mom-windows-controller-support-handoff-v1", target: "win32",
    architecture: "x64", kind, ...buildScopes.buildOnly };
  if (kind === "io") {
    return { ...common, scope: "Selected libuv/zlib and OpenSSL headers/static archives and receipts; build only.",
      producers: [{ script: "scripts/build-native-io.js", receipt: "io-sdk/result.json", receiptSha256: first },
        { script: "scripts/build-native-openssl.js", receipt: "openssl-sdk/result.json", receiptSha256: second }],
      sourceReceipts: [{ file: "provenance/io-fetch.json", sha256: fetch,
        archives: { libuv: ioPins.libuv.sha256, zlib: ioPins.zlib.sha256 }},
      { file: "provenance/openssl-fetch.json", sha256: other, archives: { openssl: opensslPin.sha256 }}],
      omitted: [ "OpenSSL source/build trees", "openssl.exe", "compiler/build tools", "DLLs" ]};
  }
  return { ...common, scope: "Selected Hermes headers, configuration, libraries, licenses and receipts; build only.",
    producers: [{ script: "scripts/build-native-hermes.js", receipt: "hermes/result.json", receiptSha256: first,
      plan: "hermes/before.json", planSha256: second }],
    sourceReceipts: [{ file: "provenance/hermes-fetch.json", sha256: fetch, rootsFile: "provenance/hermes-roots.json",
      rootsSha256: other, revision: hermesPins.revision }], ...(intelRuntime ? { intelRuntime } : {}),
    omitted: [ "Hermes Git/build trees", "shermes.exe", "hermesPublic.lib", "compiler/build tools", "DLLs" ]};
}

const hermesRecipeLeaves = hermesRecipeFiles("win32"), intelRuntimePins = readIntelRuntimePins();

/** @type {(value: unknown) => boolean} */ const object = isRecord;

/** Windows producer paths are evidence only; never open them on the Linux consumer. @param {unknown} value */
function windowsPath(value) {
  if (typeof value !== "string" || value.length > 4096 || !path.win32.isAbsolute(value) || hasControlChar(value) || /[<>|?*"]/.test(value) ||
      value.startsWith("\\\\?\\") || value.startsWith("\\\\.\\")) { return false; }
  return path.win32.relative(path.win32.parse(value).root, value).split(/[\\/]/).every(part => !part ||
    part !== "." && part !== ".." && !/[. ]$/.test(part) && !/^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)/i.test(part));
}

/** @param {unknown} rows @param {string} label @returns {{expected:Record<string,{bytes:number,sha256:string}>,parents:Set<string>}} */
function exactInventory(rows, label) {
  if (!Array.isArray(rows) || !rows.length || rows.length > MAX_FILES) { throw new Error("Invalid " + label + " handoff inventory"); }
  const expected = /** @type {Record<string,{bytes:number,sha256:string}>} */ (Object.create(null)), folded = new Set(), parents = new Set(); let bytes = 0, prior = "";
  for (const row of rows) {
    checkBuild(hasExactBuildFields(row, [ "bytes", "path", "sha256" ]) && safeRelative(row.path) &&
      (!prior || row.path > prior) && boundedInteger(row.bytes, 0, Number.MAX_SAFE_INTEGER) && isSha256(row.sha256) && !Object.hasOwn(expected, row.path),
    "Invalid " + label + " handoff inventory row");
    const key = row.path.toLowerCase();
    if (folded.has(key)) { throw new Error("Case-aliased " + label + " handoff inventory"); }
    folded.add(key);
    expected[row.path] = { bytes: row.bytes, sha256: row.sha256 }; bytes += row.bytes;
    if (bytes > MAX_BYTES) { throw new Error(label + " handoff inventory exceeds its byte bound"); }
    for (let slash = row.path.indexOf("/"); slash >= 0; slash = row.path.indexOf("/", slash + 1)) { parents.add(row.path.slice(0, slash)); }
    prior = row.path;
  }
  return { expected, parents };
}

/** Compare every file and directory, then recheck after role-specific receipt validation.
 * @param {string} root @param {any} handoff */
function verifyTree(root, handoff) {
  const { expected, parents } = exactInventory(handoff.files, "Windows controller"), actual = windowsControllerInventory(root);
  const { "handoff.json": receipt, ...payload } = actual.files;
  checkBuild(receipt && isDeepStrictEqual(payload, { ...expected }) && isDeepStrictEqual(actual.dirs, parents) && actual.bytes <= MAX_BYTES,
    "Windows controller handoff tree differs from its pinned inventory");
  return actual;
}

/** @param {string} file @param {string | undefined} expected @param {string} label */
function pinnedControllerJson(file, expected, label) {
  const receipt = readCanonicalBuildJson(file, 8 << 20, label);
  if (receipt.sha256 !== expected) { throw new Error(label + " hash differs"); }
  return receipt.value;
}

/** @typedef {(relative:string, producerPin:string)=>any} ReadControllerReceipt */

function exactPaths(/** @type {any[]} */ actual, /** @type {string[]} */ expected, /** @type {string} */ label) {
  const paths = actual.map(row => row.path).sort(), wanted = [ ...expected ].sort();
  if (!isDeepStrictEqual(paths, wanted)) { throw new Error("Unexpected " + label + " handoff members"); }
}

/** @param {any} row @param {string} target @param {ReturnType<typeof sourceInputs>} recipe
 * @param {Record<string,{fileName:string,url:string,sha256:string,maxBytes:number}>} expectedArchives
 * @returns {Record<string,{path:string,url:string,sha256:string,bytes:number}>} */
function fetchReceipt(row, target, recipe, expectedArchives) {
  checkBuild(object(row) && matchesControllerFetch(row, target, recipe) && hasExactBuildFields(row.archives, Object.keys(expectedArchives)),
    "Windows controller source receipt is stale or incomplete: " + target);
  for (const [ name, expected ] of Object.entries(expectedArchives)) {
    const item = row.archives[name];
    checkBuild(object(item) && windowsPath(item.path) && path.win32.basename(item.path).toLowerCase() === expected.fileName.toLowerCase() &&
      item.url === expected.url && item.sha256 === expected.sha256 &&
      boundedInteger(item.bytes, 1, expected.maxBytes),
    "Windows controller source receipt pin differs: " + target + "/" + name);
  }
  return row.archives;
}

/** @param {string} root @param {any} handoff @param {ReadControllerReceipt} readReceipt
 * @returns {{libraries:{sourceInclude:string,ssl:string,crypto:string,libuv:string,zlib:string,libuvInclude:string,zlibInclude:string,zlibGeneratedInclude:string}}} */
function ioInputs(root, handoff, readReceipt) {
  const ioReceipt = readReceipt("io-sdk/result.json", handoff.producers[0].receiptSha256),
    ioFetch = readReceipt("provenance/io-fetch.json", handoff.sourceReceipts[0].sha256),
    ssl = readReceipt("openssl-sdk/result.json", handoff.producers[1].receiptSha256),
    sslFetch = readReceipt("provenance/openssl-fetch.json", handoff.sourceReceipts[1].sha256),
    ioRecipe = ioSourceRecipe(), opensslRecipe = opensslBuildRecipe(), archives = fetchReceipt(ioFetch, "io", ioRecipe, {
      libuv: { fileName: ioPins.libuv.directory + ".tar.gz", url: ioArchiveUrls.libuv, sha256: ioPins.libuv.sha256, maxBytes: 128 << 20 },
      zlib: { fileName: ioPins.zlib.directory + ".tar.gz", url: ioArchiveUrls.zlib, sha256: ioPins.zlib.sha256, maxBytes: 128 << 20 },
    }), sslArchives = fetchReceipt(sslFetch, "windows-openssl", opensslRecipe, {
      openssl: { fileName: "openssl-" + opensslPin.version + ".tar.gz", url: buildArchiveUrls.openssl, sha256: opensslPin.sha256, maxBytes: 128 << 20 },
    });
  const libuvArchive = archives["libuv"], zlibArchive = archives["zlib"], opensslArchive = sslArchives["openssl"];
  if (!libuvArchive || !zlibArchive || !opensslArchive) { throw new Error("Windows controller source archive cohort is incomplete"); }
  const ioRoot = path.join(root, "io-sdk"), io = nativeIoInputs(ioRoot, "win32"), ioRecord = ioReceipt;
  checkBuild(ioRecord.publicationQualified === false && hasExactBuildFields(ioRecord.inputs, [ libuvArchive.path, zlibArchive.path ]) &&
    ioRecord.inputs[libuvArchive.path] === ioPins.libuv.sha256 && ioRecord.inputs[zlibArchive.path] === ioPins.zlib.sha256 &&
    object(ioRecord.fingerprints) && Object.keys(ioRecord.fingerprints).length === 3 && !Object.entries(ioRecord.fingerprints).some(([ file, sha ]) => !windowsPath(file) || !isSha256(sha)),
  "Windows controller I/O receipt does not bind the current original inputs and tool fingerprints");
  checkBuild(new Set(Object.keys(ioRecord.fingerprints).map(file => path.win32.normalize(file).toLowerCase())).size === 3,
    "Windows controller I/O tool fingerprints contain a case alias");
  verifySourceInputs(ioRecord.recipe, sourceInputs(repo, [], ioRecipeFiles), "Windows I/O SDK producer");

  const opensslRecipeCurrent = opensslBuildRecipe();
  checkBuild(ssl.version === 1 && ssl.platform === "win32" && ssl.target === "VC-WIN64A" && ssl.opensslVersion === opensslPin.version &&
    ssl.sourceDateEpoch === opensslPin.sourceDateEpoch &&
    ssl.archive?.sha256 === opensslPin.sha256 && ssl.archive?.path === opensslArchive.path && ssl.archive.bytes === opensslArchive.bytes &&
    hasBuildScope(ssl, buildScopes.buildOnly) && isSha256(ssl.config?.sha256) &&
    object(ssl.source) && Number.isSafeInteger(ssl.source.files) && ssl.source.files >= 1 && Number.isSafeInteger(ssl.source.bytes) && ssl.source.bytes >= 1 &&
    ssl.source.files <= 100000 && ssl.source.bytes <= (1 << 30) && isSha256(ssl.source.sha256) && ssl.source.notice?.path === "source/LICENSE.txt" && isSha256(ssl.source.notice.sha256) &&
    windowsPath(ssl.archive.path) && ssl.archive.bytes <= (128 << 20) &&
    boundedInteger(ssl.archive.members, 1, 100000),
  "Invalid partial Windows OpenSSL producer receipt");
  verifySourceInputs(ssl.recipe, opensslRecipeCurrent, "Windows OpenSSL producer");
  const toolNames = [ "ar", "cc", "link", "make", "perl", "rc", "tar" ],
    tools = readReceipt("openssl-sdk/producer-tools.json", ssl.config.sha256);
  checkBuild(hasExactBuildFields(tools, [ "version", "jobs", "tools" ]) && tools.version === 1 && [ 2, 4 ].includes(tools.jobs) && hasExactBuildFields(tools.tools, toolNames) &&
    hasExactBuildFields(ssl.tools, toolNames) && !toolNames.some(name =>
    !windowsPath(tools.tools[name]) || ssl.tools[name]?.path !== tools.tools[name] || !isSha256(ssl.tools[name]?.sha256)),
  "Windows OpenSSL tool receipt is not bound to its unchanged build descriptor");
  const artifacts = ssl.artifacts, selected = Object.create(null);
  if (!object(artifacts) || Object.keys(artifacts).length > 100000) { throw new Error("Invalid partial Windows OpenSSL artifact receipt"); }
  for (const [ name, sha ] of Object.entries(artifacts)) {
    checkBuild(isSha256(sha) && (name.startsWith("include/openssl/") || [ "lib/libssl.lib", "lib/libcrypto.lib", "bin/openssl.exe" ].includes(name)),
      "Unexpected Windows OpenSSL producer artifact: " + name);
    if (name.startsWith("include/openssl/")) { selected["openssl-sdk/" + name] = sha; }
  }
  for (const name of [ "lib/libssl.lib", "lib/libcrypto.lib" ]) { selected["openssl-sdk/" + name] = artifacts[name]; }
  if (!artifacts["bin/openssl.exe"] || !artifacts["lib/libssl.lib"] || !artifacts["lib/libcrypto.lib"] ||
      !selected["openssl-sdk/include/openssl/opensslv.h"]) { throw new Error("Windows OpenSSL handoff omits selected headers or libraries"); }
  const handoffRows = Object.fromEntries(handoff.files.map((/** @type {{path:string,bytes:number,sha256:string}} */ row) => [ row.path, row.sha256 ]));
  for (const [ relative, sha ] of Object.entries(selected)) {
    if (handoffRows[relative] !== sha) { throw new Error("Windows OpenSSL selected file differs from its producer receipt: " + relative); }
  }
  exactPaths(handoff.files, [ "io-sdk/result.json", ...Object.keys(ioRecord.artifacts).map(name => "io-sdk/" + name),
    "openssl-sdk/result.json", "openssl-sdk/producer-tools.json", "openssl-sdk/source/LICENSE.txt", ...Object.keys(selected),
    "provenance/io-fetch.json", "provenance/openssl-fetch.json" ], "I/O/OpenSSL");
  const license = path.join(root, "openssl-sdk/source/LICENSE.txt"), licenseHash = fileHash(license), versionHeader = path.join(root, "openssl-sdk/include/openssl/opensslv.h");
  checkBuild(fs.statSync(versionHeader).size <= (1 << 20) && licenseHash === ssl.source.notice.sha256 && fs.readFileSync(versionHeader, "utf8").includes('OPENSSL_VERSION_STR "' + opensslPin.version + '"') &&
    isStaticArchive(path.join(root, "openssl-sdk/lib/libssl.lib")) && isStaticArchive(path.join(root, "openssl-sdk/lib/libcrypto.lib")),
  "Windows OpenSSL partial static/header closure differs from its pinned producer");
  return { libraries: { sourceInclude: path.join(root, "openssl-sdk/include"), ssl: path.join(root, "openssl-sdk/lib/libssl.lib"),
    crypto: path.join(root, "openssl-sdk/lib/libcrypto.lib"), libuv: path.join(ioRoot, "lib/uv_a.lib"), zlib: path.join(ioRoot, "lib/zlibstatic.lib"),
    libuvInclude: io.include, zlibInclude: io.include, zlibGeneratedInclude: io.include }};
}

/** @typedef {{libRoot:string,libraries:Record<string,string>,licenses:Record<string,string>}} IntelRuntimeInputs */
/** Validate the optional Intel runtime manifest. Actual bytes are admitted by verifyTree below.
 * @param {any} handoff @param {string} cc @param {Record<string,string>} fingerprints
 * @returns {{compiler:{path:string,sha256:string},libraries:typeof intelRuntimePins.libraries,licenses:typeof intelRuntimePins.licenses} | undefined} */
function validateIntelRuntimeMetadata(handoff, cc, fingerprints) {
  if (!object(handoff)) { throw new Error("Invalid Windows controller handoff metadata"); }
  if (!Object.hasOwn(handoff, "intelRuntime")) { return undefined; }
  checkBuild(windowsPath(cc) && object(fingerprints) && Array.isArray(handoff.files),
    "Invalid optional Windows Intel runtime compiler fingerprints");
  const runtime = handoff.intelRuntime, compilerKey = Object.keys(fingerprints).find(file =>
      path.win32.normalize(file).toLowerCase() === path.win32.normalize(cc).toLowerCase()),
    expectedFiles = [ ...intelRuntimePins.libraries, ...intelRuntimePins.licenses ];
  checkBuild(hasExactBuildFields(runtime, [ "compiler", "libraries", "licenses" ]) &&
    hasExactBuildFields(runtime.compiler, [ "path", "sha256" ]) && windowsPath(runtime.compiler.path) &&
    path.win32.normalize(runtime.compiler.path).toLowerCase() === path.win32.normalize(cc).toLowerCase() &&
    compilerKey && isSha256(fingerprints[compilerKey]) && runtime.compiler.sha256 === fingerprints[compilerKey] &&
    runtime.compiler.sha256 === intelRuntimePins.compiler.sha256 && Array.isArray(runtime.libraries) &&
    isDeepStrictEqual(runtime.libraries, intelRuntimePins.libraries) && Array.isArray(runtime.licenses) &&
    isDeepStrictEqual(runtime.licenses, intelRuntimePins.licenses),
  "Invalid optional Windows Intel runtime compiler or payload pins");
  for (const expected of expectedFiles) {
    const row = handoff.files.find((/** @type {any} */ file) => object(file) && file.path === expected.path);
    if (!row || row.bytes !== expected.bytes || row.sha256 !== expected.sha256) {
      throw new Error("Windows Intel runtime payload differs from its pinned handoff: " + expected.path);
    }
  }
  return { compiler: runtime.compiler, libraries: intelRuntimePins.libraries, licenses: intelRuntimePins.licenses };
}

/** @param {string} root @param {any} handoff @param {ReadControllerReceipt} readReceipt
 * @returns {{hermes:{source:string,build:string,license?:string},intelRuntime?:IntelRuntimeInputs}} */
function hermesInputs(root, handoff, readReceipt) {
  const result = readReceipt("hermes/result.json", handoff.producers[0].receiptSha256),
    before = readReceipt("hermes/before.json", handoff.producers[0].planSha256),
    fetch = readReceipt("provenance/hermes-fetch.json", handoff.sourceReceipts[0].sha256),
    roots = readReceipt("provenance/hermes-roots.json", handoff.sourceReceipts[0].rootsSha256),
    recipe = sourceInputs(repo, [], hermesRecipeLeaves);
  if (result.version !== 1 || result.target !== "win32" || !isDeepStrictEqual(result.pins, hermesPins) || result.buildOnly !== true ||
      result.publicationQualified !== false || !windowsPath(result.source) || !windowsPath(result.build) || !object(result.artifacts) ||
      path.win32.basename(result.source).toLowerCase() !== "source" || path.win32.basename(result.build).toLowerCase() !== "build" ||
      path.win32.dirname(result.source).toLowerCase() !== path.win32.dirname(result.build).toLowerCase() ||
      !object(result.sources) || Object.keys(result.sources).length > 100000 || !object(result.fingerprints) ||
      !hasExactBuildFields(before, [ "pins", "recipe", "fingerprints", "sources", "configure", "compile" ]) ||
      !isDeepStrictEqual(before.pins, hermesPins) || !isDeepStrictEqual(before.recipe, result.recipe) ||
      !isDeepStrictEqual(before.fingerprints, result.fingerprints) || !isDeepStrictEqual(before.sources, result.sources) ||
      [ before.configure, before.compile ].some(args => !boundedArray(args, 1, 128) ||
        args.some(arg => typeof arg !== "string" || arg.length > 4096 || /[\r\n\0]/.test(arg)))) {
    throw new Error("Invalid same-run Windows Hermes producer receipt");
  }
  verifySourceInputs(result.recipe, recipe, "Windows Hermes producer");
  const expectedPatchHashes = Object.fromEntries(hermesRecipeLeaves.filter(name => name.endsWith(".patch"))
    .map(name => [ name, fileHash(path.join(repo, name)) ]));
  // Select the pin here so it remains part of this consumer's own recipe identity.
  const origin = require("./pins").selectPin("git", "hermes").url;
  checkBuild(matchesHermesFetch(fetch, roots, origin) && object(fetch.git),
    "Windows Hermes source receipt does not bind its pinned original source");
  // One driver may serve C and C++; the role and alias checks below remain exact.
  const artifactKeys = [ "compiler", "context", "jsi", "public", "runtime" ];
  checkBuild(hasExactBuildFields(result.artifacts, artifactKeys) && !Object.entries(result.sources).some(([ name, sha ]) => !safeRelative(name) || !isSha256(sha)) &&
    Object.keys(result.fingerprints).length >= 6 && Object.keys(result.fingerprints).length <= 7 &&
    !Object.entries(result.fingerprints).some(([ file, sha ]) => !windowsPath(file) || !isSha256(sha)),
  "Invalid Windows Hermes source, artifact or tool-fingerprint inventory");
  const fingerprintPaths = new Set(Object.keys(result.fingerprints).map(file => path.win32.normalize(file).toLowerCase()));
  if (fingerprintPaths.size !== Object.keys(result.fingerprints).length) { throw new Error("Windows Hermes tool fingerprints contain a case alias"); }
  const patches = [ "runtime/hermes-host-rejections.patch", "runtime/hermes-clang-cl.patch" ];
  for (const relative of patches) {
    const suffix = "\\" + relative.replaceAll("/", "\\"), matches = Object.entries(result.fingerprints).filter(([ file ]) =>
      path.win32.normalize(file).toLowerCase().endsWith(suffix.toLowerCase()));
    if (matches.length !== 1 || matches[0]?.[1] !== expectedPatchHashes[relative]) { throw new Error("Windows Hermes patch fingerprint is stale: " + relative); }
  }
  const cmake = before.configure[0], cc = before.configure.find((/** @type {string} */ arg) => arg.startsWith("-DCMAKE_C_COMPILER:FILEPATH="))?.slice(28),
    cxx = before.configure.find((/** @type {string} */ arg) => arg.startsWith("-DCMAKE_CXX_COMPILER:FILEPATH="))?.slice(30),
    ninja = before.configure.find((/** @type {string} */ arg) => arg.startsWith("-DCMAKE_MAKE_PROGRAM:FILEPATH="))?.slice(30), knownTools = [ cmake, cc, cxx, ninja ];
  checkBuild(before.compile[0] === cmake && !knownTools.some(file => !windowsPath(file) || !fingerprintPaths.has(path.win32.normalize(file).toLowerCase())) &&
    fingerprintPaths.size === new Set(knownTools.map(file => path.win32.normalize(file).toLowerCase())).size + 3 &&
    Object.keys(result.fingerprints).filter(file => !knownTools.some(tool => typeof tool === "string" &&
      path.win32.normalize(tool).toLowerCase() === path.win32.normalize(file).toLowerCase()) &&
      !patches.some(patch => path.win32.normalize(file).toLowerCase().endsWith("\\" + patch.replaceAll("/", "\\").toLowerCase()))).length === 1,
  "Windows Hermes tool fingerprints do not match the recorded producer commands");
  const tails = /** @type {Record<string,string>} */ ({ compiler: "bin/shermes.exe", context: "external/boost/boost_1_86_0/libs/context/boost_context.lib",
    jsi: "jsi/jsi.lib", public: "public/hermes/Public/hermesPublic.lib", runtime: "lib/hermesvmlean_a.lib" });
  for (const name of artifactKeys) {
    const item = result.artifacts[name], tail = tails[name];
    checkBuild(tail && object(item) && windowsPath(item.path) && path.win32.normalize(item.path).toLowerCase() ===
      path.win32.normalize(path.win32.join(result.build, ...tail.split("/"))).toLowerCase() && isSha256(item.sha256) && Number.isSafeInteger(item.bytes) && item.bytes >= 1,
    "Invalid Windows Hermes artifact metadata: " + name);
  }
  for (const [ name, file ] of Object.entries(hermesLibraries)) {
    const relative = "hermes/" + file;
    const item = result.artifacts[name], row = handoff.files.find((/** @type {{path:string,bytes:number,sha256:string}} */ file) => file.path === relative), target = path.join(root, ...relative.split("/"));
    checkBuild(row && row.sha256 === item.sha256 && row.bytes === item.bytes && path.win32.basename(item.path).toLowerCase() === path.posix.basename(relative).toLowerCase() && isStaticArchive(target),
      "Windows Hermes selected archive differs from its producer receipt: " + name);
  }
  const selectedSources = handoff.files.filter((/** @type {{path:string,bytes:number,sha256:string}} */ row) => row.path.startsWith("hermes/source/")),
    licenseRow = handoff.files.find((/** @type {{path:string,bytes:number,sha256:string}} */ row) => row.path === "hermes/source/LICENSE");
  checkBuild(!licenseRow || (isSha256(result.sources.LICENSE) && licenseRow.sha256 === result.sources.LICENSE),
    "Windows Hermes root LICENSE differs from the same-run source inventory");
  const expectedSources = Object.entries(result.sources).filter(([ name ]) => name.startsWith("include/") || name.startsWith("API/") ||
      name.startsWith("public/") || Boolean(licenseRow) && name === "LICENSE"),
    actualSources = Object.fromEntries(selectedSources.map((/** @type {{path:string,bytes:number,sha256:string}} */ row) => [ row.path.slice("hermes/source/".length), row.sha256 ])),
    intelRuntimeMetadata = validateIntelRuntimeMetadata(handoff, /** @type {string} */ (cc), result.fingerprints),
    intelRuntime = intelRuntimeMetadata && { libRoot: path.join(root, "intel-runtime/lib"),
      libraries: Object.fromEntries(intelRuntimeMetadata.libraries.map(row => [ row.name, path.join(root, ...row.path.split("/")) ])),
      licenses: Object.fromEntries(intelRuntimeMetadata.licenses.map(row => [ row.path, path.join(root, ...row.path.split("/")) ])) };
  checkBuild(!intelRuntimeMetadata || !intelRuntimeMetadata.libraries.some(row => !isStaticArchive(path.join(root, ...row.path.split("/")))),
    "Windows Intel runtime library is not a regular static archive");
  checkBuild(selectedSources.length && isDeepStrictEqual(actualSources, Object.fromEntries(expectedSources)) &&
    handoff.files.some((/** @type {{path:string,bytes:number,sha256:string}} */ row) => row.path.startsWith("hermes/build/lib/config/")),
  "Windows Hermes selected source/config files differ from the same-run producer closure");
  exactPaths(handoff.files, [ "hermes/result.json", "hermes/before.json", "provenance/hermes-fetch.json", "provenance/hermes-roots.json",
    ...selectedSources.map((/** @type {{path:string,bytes:number,sha256:string}} */ row) => row.path),
    ...handoff.files.filter((/** @type {{path:string,bytes:number,sha256:string}} */ row) => row.path.startsWith("hermes/build/lib/config/"))
      .map((/** @type {{path:string,bytes:number,sha256:string}} */ row) => row.path),
    ...Object.values(hermesLibraries).map(file => "hermes/" + file),
    ...(intelRuntimeMetadata ? [ ...intelRuntimeMetadata.libraries, ...intelRuntimeMetadata.licenses ].map(row => row.path) : []) ], "Hermes");
  return { hermes: { source: path.join(root, "hermes/source"), build: path.join(root, "hermes/build"),
    ...(licenseRow ? { license: path.join(root, "hermes/source/LICENSE") } : {}) }, ...(intelRuntime ? { intelRuntime } : {}) };
}

/** @typedef {{kind:"io",handoffSha256:string} | {kind:"hermes",handoffSha256:string}} HandoffExpectation
 * @typedef {{kind:"io",handoff:string,handoffSha256:string,files:Record<string,string>,libraries:ReturnType<typeof ioInputs>["libraries"]} |
 * {kind:"hermes",handoff:string,handoffSha256:string,files:Record<string,string>,hermes:ReturnType<typeof hermesInputs>["hermes"],intelRuntime?:IntelRuntimeInputs}} HandoffInputs
 * @typedef {HandoffInputs} SupportInputs
 * @typedef {{kind:"io"|"hermes",localBuildId:string,handoffSha256:string}} LocalHandoffExpectation
 * Admit a regular, exact, externally hash-pinned Windows controller-support handoff.
 * @param {string} root @param {HandoffExpectation} expected @returns {HandoffInputs} */
function windowsControllerHandoffInputs(root, expected) {
  checkBuild(object(expected) && hasExactBuildFields(expected, [ "kind", "handoffSha256" ]) && [ "io", "hermes" ].includes(expected.kind) &&
    isSha256(expected.handoffSha256) && typeof root === "string" && path.isAbsolute(root),
  "Windows controller handoff needs its exact role and producer hash");
  return admitWindowsControllerHandoff(root, expected, {});
}

/** Local transport carries the local build identity; CI handoffs are bound by their producer hash alone. Original
 * Windows receipts and all content/source/tool checks are shared unchanged. @param {string} root
 * @param {LocalHandoffExpectation} expected @returns {SupportInputs & {localBuildId:string}} */
function windowsLocalControllerHandoffInputs(root, expected) {
  checkBuild(object(expected) && hasExactBuildFields(expected, [ "kind", "localBuildId", "handoffSha256" ]) && [ "io", "hermes" ].includes(expected.kind) &&
    isUuid(expected.localBuildId) &&
    isSha256(expected.handoffSha256) && typeof root === "string" && path.isAbsolute(root),
  "Local Windows controller handoff needs its exact role, local build identity and producer hash");
  return { ...admitWindowsControllerHandoff(root, expected, { localBuildId: expected.localBuildId }), localBuildId: expected.localBuildId };
}

/** Both transport entrypoints admit the same selected closure; identity changes no source policy.
 * Windows producer paths remain evidence only and are never rewritten for WSL.
 * @param {string} root @param {{kind:"io"|"hermes",handoffSha256:string}} expected
 * @param {{localBuildId?:string}} identity @returns {SupportInputs} */
function admitWindowsControllerHandoff(root, expected, identity) {
  root = path.resolve(root);
  const handoffFile = path.join(root, "handoff.json"),
    handoff = pinnedControllerJson(handoffFile, expected.handoffSha256, "Windows controller handoff producer"),
    commonKeys = [ "version", "format", ...Object.keys(identity), "target", "architecture", "kind", "buildOnly",
      "executed", "publicationQualified", "scope", "producers", "sourceReceipts", "omitted", "files" ],
    handoffKeys = expected.kind === "hermes" && object(handoff) && Object.hasOwn(handoff, "intelRuntime") ? [ ...commonKeys, "intelRuntime" ] : commonKeys;
  checkBuild(hasExactBuildFields(handoff, handoffKeys) && handoff.version === 1 && handoff.format === "mom-windows-controller-support-handoff-v1" &&
    !Object.entries(identity).some(([ key, value ]) => handoff[key] !== value) && handoff.kind === expected.kind && handoff.target === "win32" && handoff.architecture === "x64" &&
    hasBuildScope(handoff, buildScopes.buildOnly) && typeof handoff.scope === "string" &&
    handoff.scope && handoff.scope.length <= 2048 && Array.isArray(handoff.producers) && Array.isArray(handoff.sourceReceipts) && Array.isArray(handoff.omitted),
  "Windows controller handoff role or build-only boundary differs");
  // Only the four receipt digests vary within these records. Recreate the producer's exact
  // layout and pins, then bind each digest to the transported file below.
  const { producers, sourceReceipts, omitted } = handoff, io = expected.kind === "io",
    first = producers[0]?.receiptSha256, second = io ? producers[1]?.receiptSha256 : producers[0]?.planSha256,
    fetch = sourceReceipts[0]?.sha256, other = io ? sourceReceipts[1]?.sha256 : sourceReceipts[0]?.rootsSha256,
    recipe = supportHandoff(expected.kind, first, second, fetch, other);
  if (![ first, second, fetch, other ].every(isSha256) || !isDeepStrictEqual(producers, recipe.producers) ||
      !isDeepStrictEqual(sourceReceipts, recipe.sourceReceipts) || !isDeepStrictEqual(omitted, recipe.omitted)) {
    throw new Error("Windows controller " + (io ? "I/O/OpenSSL" : "Hermes") + " handoff producer or source receipts differ");
  }
  const before = verifyTree(root, handoff), files = Object.fromEntries(Object.entries(before.files).map(([ relative, row ]) =>
    [ path.join(root, ...relative.split("/")), row.sha256 ]));
  /** @type {ReadControllerReceipt} */ const readReceipt = (relative, producerPin) => {
    if (!safeRelative(relative)) { throw new Error("Unsafe Windows controller handoff receipt path"); }
    const file = path.join(root, ...relative.split("/")), label = "Windows controller handoff receipt " + relative;
    if (producerPin !== files[file]) { throw new Error(label + " has conflicting pins"); }
    return pinnedControllerJson(file, producerPin, label);
  };
  const common = { handoff: handoffFile, handoffSha256: expected.handoffSha256, files };
  /** @type {SupportInputs} */ const role = io ? { kind: "io", ...common, ...ioInputs(root, handoff, readReceipt) } :
    { kind: "hermes", ...common, ...hermesInputs(root, handoff, readReceipt) };
  const after = windowsControllerInventory(root);
  checkBuild(fileHash(handoffFile) === expected.handoffSha256 && isDeepStrictEqual(before, after) &&
    Object.entries(after.files).every(([ name, row ]) => fs.statSync(path.join(root, name)).size === row.bytes),
  "Windows controller handoff changed during admission");
  return role;
}

const recipes = {
  windowsControllerHandoffInputs, windowsLocalControllerHandoffInputs, validateIntelRuntimeMetadata,
  windowsControllerInventory, safeRelative, MAX_FILES, MAX_BYTES, readIntelRuntimePins,
  compare, matchesControllerFetch, matchesHermesFetch, matchesHermes, verifyHermesArtifacts, toolKeys, hermesLibraries, hermesSelection,
  sslSelection, copyIo, copyHermes, supportHandoff, ioFingerprints, hermesEvidence,
  auditWindowsNativeCoreOutput, canonicalHermesOriginalRoot, copyWindowsControllerIntelRuntime,
  copyWindowsControllerPath: copyPath, extractWindowsHermesSource, readWindowsHermesSource,
  verifyWindowsHermesSourceHandoff, windowsControllerIntelRuntimeEntries, windowsControllerPackageInventory,
  windowsControllerReadJson: readJson, windowsControllerRegularFile: regular, windowsHermesSourceName,
};

const samePath = (/** @type {string} */ left, /** @type {string} */ right) =>
  sameCanonicalPath(left, right, process.platform === "win32");
const loadSupport = () => require("./build-local-native-windows-support");
const maxInputBytes = 64 << 10, maxToolsBytes = 128 << 10, maxOutputBytes = 16 << 20;
const inputKeys = [ "exportWorkspace", "hermesArchive", "workspace" ], archiveKeys = [ "originalRoot", "path", "rootName", "sha256" ];
/** @typedef {{workspace:string,exportWorkspace:string,hermesArchive:{path:string,sha256:string,rootName:string,originalRoot:string}}} WindowsSupportCommandInput */
/** @typedef {import('./build-local-native-windows-support').WindowsSupportTools} WindowsSupportTools */

/** @param {string} file @param {string} label */
function canonicalJsonFile(file, label) {
  checkBuild(resolvedPath(file) && !buildPathsOverlap(file, repo), label + " must be an absolute canonical path outside the checkout");
  const parent = path.dirname(file), parentStat = existingEntry(parent), stat = existingEntry(file);
  checkBuild(parentStat && isPlainDirectory(parentStat) && samePath(fs.realpathSync(parent), parent) &&
    stat && isPlainFile(stat) && stat.nlink === 1 && stat.size <= maxInputBytes && samePath(fs.realpathSync(file), file),
  label + " must be a bounded, canonical, unaliased regular JSON file");
  return /** @type {fs.Stats} */ (stat);
}

/** @param {string} file */
function readStableInput(file) {
  const label = "Windows support command input", before = canonicalJsonFile(file, label),
    bytes = require("./native-windows-application").boundedBytes(file, maxInputBytes, label, samePath),
    value = decodeBoundedJson(bytes, maxInputBytes, label);
  checkBuild(sameBuildFile(before, canonicalJsonFile(file, label)), label + " changed while opening");
  const parsed = requireBuildFields(value, inputKeys, label),
    archive = requireBuildFields(parsed["hermesArchive"], archiveKeys, "Original Hermes archive descriptor");
  for (const [ name, file ] of Object.entries({ workspace: parsed["workspace"], exportWorkspace: parsed["exportWorkspace"], archive: archive["path"] })) {
    checkBuild(typeof file === "string" && path.isAbsolute(file) && !/[\r\n\0]/.test(file) && file.length <= 4096,
      "Windows support command " + name + " path must be absolute and bounded");
  }
  checkBuild(isSha256(archive["sha256"]) && [ archive["rootName"], archive["originalRoot"] ].every(value =>
    typeof value === "string" && value.length > 0 && value.length <= 4096 && !/[\r\n\0]/.test(value)),
  "Original Hermes archive descriptor has invalid pins or source provenance");
  return { input: /** @type {WindowsSupportCommandInput} */ (parsed), sha256: sha256Text(bytes), stat: before };
}

/** @param {string} file @param {{sha256:string,stat:fs.Stats}} snapshot */
function assertStableInput(file, snapshot) {
  checkBuild(sameBuildFile(snapshot.stat, canonicalJsonFile(file, "Windows support command input")) && fileHash(file) === snapshot.sha256,
    "Windows support command input changed during the native build");
}

/** @param {Buffer} bytes @param {number} limit @param {string} label */
function decodeBoundedJson(bytes, limit, label) {
  if (bytes.length === 0 || bytes.length > limit) { throw new Error(label + " is empty or exceeds its byte bound"); }
  let value;
  try { value = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)); } catch (error) { throw new Error(label + " must be valid UTF-8 JSON", { cause: error }); }
  return value;
}

/** @param {unknown} value */
function validateToolsJson(value) {
  const tools = requireBuildFields(value, Object.keys(toolKeys), "Native Windows tools JSON");
  return loadSupport().selectSupportTools(tools, "Native Windows", (file, role, name) => {
    checkBuild(typeof file === "string" && file.length <= 4096 && !/[\r\n\0]/.test(file) && path.win32.isAbsolute(file),
      "Native Windows " + role + " tool " + name + " must be a bounded absolute Windows path");
    return file;
  });
}

/** @param {NodeJS.ReadableStream & {isTTY?:boolean}} stream */
async function readBoundedTools(stream) {
  if (Reflect.get(stream, "isTTY") === true) { throw new Error("Native Windows tools JSON must be piped to stdin"); }
  const chunks = []; let bytes = 0;
  for await (const chunk of stream) {
    const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    bytes += buffer.length;
    if (bytes > maxToolsBytes) { throw new Error("Native Windows tools JSON exceeds its byte bound"); }
    chunks.push(buffer);
  }
  return validateToolsJson(decodeBoundedJson(Buffer.concat(chunks), maxToolsBytes, "Native Windows tools JSON"));
}

/** @param {string} file @param {string} inputFile @param {WindowsSupportCommandInput} input */
function validateNewOutput(file, inputFile, input) {
  checkBuild(typeof file === "string" && path.isAbsolute(file) && path.resolve(file) === file && !/[\r\n\0]/.test(file) && !buildPathsOverlap(file, repo) &&
    !buildPathsOverlap(file, inputFile) && ![ input["workspace"], input["exportWorkspace"], input["hermesArchive"].path ].some(root => typeof root !== "string" || buildPathsOverlap(file, root)),
  "Windows support result path must be a new canonical file outside the checkout and inputs");
  const parent = path.dirname(file), stat = existingEntry(parent);
  checkBuild(stat && isPlainDirectory(stat) && samePath(fs.realpathSync(parent), parent) && !existingEntry(file),
    "Windows support result path must be new under a canonical existing directory");
}

/** @param {string} file @param {unknown} value */
function writeExclusiveJson(file, value) {
  const bytes = Buffer.from(JSON.stringify(value) + "\n", "utf8");
  if (bytes.length > maxOutputBytes) { throw new Error("Windows support command result exceeds its byte bound"); }
  let fd, owned;
  try {
    fd = fs.openSync(file, "wx", 0o600); owned = fs.fstatSync(fd);
    let offset = 0;
    while (offset < bytes.length) {
      const count = fs.writeSync(fd, bytes, offset, bytes.length - offset);
      if (count <= 0) { throw new Error("Unable to complete Windows support command result write"); }
      offset += count;
    }
    fs.fsyncSync(fd); fs.closeSync(fd); fd = undefined;
    const written = fs.lstatSync(file);
    checkBuild(isPlainFile(written) && written.nlink === 1 && written.dev === owned.dev && written.ino === owned.ino &&
      written.size === bytes.length && samePath(fs.realpathSync(file), file),
    "Windows support result file changed during its exclusive write");
  } catch (error) {
    if (fd !== undefined) { try { fs.closeSync(fd); } catch { /* best-effort close before rollback */ } }
    if (owned) {
      const current = existingEntry(file);
      if (current?.isFile() && current.dev === owned.dev && current.ino === owned.ino) { fs.unlinkSync(file); }
    }
    throw error;
  }
}

/** Strict process boundary for the local PowerShell bridge; no command text is evaluated.
 * @param {string[]} argv @param {{stdin?:(NodeJS.ReadableStream & {isTTY?:boolean}),buildCommand?:(input:any,dependencies?:any)=>Promise<any>,buildDependencies?:any}} [dependencies] */
async function runLocalWindowsSupportCommandCli(argv, dependencies = {}) {
  checkBuild(Array.isArray(argv) && argv.length === 3 && argv[0] === "--run",
    "Usage: build-local-native-windows-support-command.js --run <input.json> <new-output.json>");
  const inputFile = argv[1], outputFile = argv[2];
  if (typeof inputFile !== "string" || typeof outputFile !== "string") { throw new Error("Windows support command paths must be supplied"); }
  const snapshot = readStableInput(inputFile);
  validateNewOutput(outputFile, inputFile, snapshot.input);
  const tools = await readBoundedTools(dependencies.stdin || process.stdin), request = { ...snapshot.input, tools },
    { windowsSupportResult } = require("./build-local-native-command"),
    result = windowsSupportResult(await (dependencies.buildCommand || buildLocalWindowsSupportCommand)(request, dependencies.buildDependencies));
  assertStableInput(inputFile, snapshot);
  writeExclusiveJson(outputFile, result);
  return result;
}

/** @param {string} root @param {string} label */
function sourceDirectory(root, label) {
  try { return ensureCanonicalDirectory(root, label, { allowMissing: true, caseInsensitive: true }); } catch (cause) {
    throw new Error(label + " is redirected or not a directory", { cause });
  }
}

/** Prepare the native archive cohorts and the verified transported bare Hermes source.
 * No receipt is converted from POSIX to Windows paths or regenerated on warm reuse.
 * @param {WindowsSupportCommandInput & {tools:WindowsSupportTools}} input
 * @param {{platform?:NodeJS.Platform,admitWorkspace?:typeof import('./build-local-native-windows-support').admitWindowsSupportWorkspace,
 * validateTools?:typeof import('./build-local-native-windows-support').validateWindowsSupportTools,
 * fetchIo?:typeof sources.fetchIoArchives,verifyIo?:typeof sources.verifyIoArchives,
 * fetchOpenSsl?:typeof sources.fetchWindowsOpenSslArchives,verifyOpenSsl?:typeof sources.verifyWindowsOpenSslArchives,
 * extractHermes?:typeof recipes.extractWindowsHermesSource,readHermes?:(state:any,originalRoot:string)=>any,
 * buildSupport?:typeof import('./build-local-native-windows-support').buildLocalNativeWindowsSupport,exportSupport?:(value:any,options:any)=>any,retireSupport?:(candidates:any)=>any,
 * environment?:NodeJS.ProcessEnv}} [dependencies] */
async function buildLocalWindowsSupportCommand(input, dependencies = {}) {
  const support = loadSupport(), { controllerReferences } = require("./build-local-native-command");
  checkBuild((dependencies.platform || process.platform) === "win32" && process.arch === "x64",
    "Local native Windows support production requires Windows x64");
  checkBuild(hasExactBuildFields(input, [ ...inputKeys, "tools" ]) && hasExactBuildFields(input.hermesArchive, archiveKeys) &&
    isSha256(input.hermesArchive.sha256) &&
    recipes.windowsHermesSourceName(input.hermesArchive.rootName) &&
    recipes.canonicalHermesOriginalRoot(input.hermesArchive.originalRoot) &&
    [ input.workspace, input.exportWorkspace, input.hermesArchive.path ].every(file => typeof file === "string" && path.isAbsolute(file) && !/[\r\n\0]/.test(file)),
  "Local Windows support needs explicit workspaces, tools and the original pinned Hermes source archive");
  if (buildPathsOverlap(input.workspace, input.exportWorkspace)) { throw new Error("Windows producer and selected-export workspaces must be disjoint"); }
  // Not localBuildJobs(): the support producer fixes jobs = 2 in its Hermes/IO/OpenSSL cache
  // fingerprints (build-local-native-windows-support.js), so MOM_BUILD_JOBS must not vary here.
  const environment = /** @type {NodeJS.ProcessEnv} */ ({ ...process.env, ...(dependencies.environment || {}),
      MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2", OMP_NUM_THREADS: "2" }),
    tools = (dependencies.validateTools || support.validateWindowsSupportTools)(input.tools, "win32"),
    paths = (dependencies.admitWorkspace || support.admitWindowsSupportWorkspace)(input.workspace), root = path.join(paths.workspace, "sources");
  if (!sourceDirectory(root, "Windows support source cache")) { fs.mkdirSync(root, { mode: 0o700 }); }
  const ioRoot = path.join(root, "io"), sslRoot = path.join(root, "openssl"),
    hermesRoot = path.join(root, "hermes-" + input.hermesArchive.sha256), archive = input.hermesArchive.path,
    archiveStat = fs.lstatSync(archive);
  checkBuild(isPlainFile(archiveStat) && archiveStat.size >= 1024 && archiveStat.size <= 2 * 1024 ** 3 &&
    fs.realpathSync(archive).toLowerCase() === path.resolve(archive).toLowerCase() && fileHash(archive) === input.hermesArchive.sha256,
  "Transported Hermes source archive differs from its original WSL pin");
  if (!sourceDirectory(ioRoot, "Windows I/O source cache")) { await (dependencies.fetchIo || sources.fetchIoArchives)(ioRoot, environment, true); }
  const io = (dependencies.verifyIo || sources.verifyIoArchives)(ioRoot);
  if (!sourceDirectory(sslRoot, "Windows OpenSSL source cache")) { await (dependencies.fetchOpenSsl || sources.fetchWindowsOpenSslArchives)(sslRoot, environment, true); }
  const ssl = (dependencies.verifyOpenSsl || sources.verifyWindowsOpenSslArchives)(sslRoot),
    hermesState = { kind: /** @type {"hermes"} */ ("hermes"), hermesSourceTar: archive,
      hermesSourceName: input.hermesArchive.rootName, hermesExtractRoot: hermesRoot },
    hermes = sourceDirectory(hermesRoot, "Windows Hermes source cache") ?
      (dependencies.readHermes || recipes.readWindowsHermesSource)({ hermesExtractRoot: hermesRoot,
        hermesSourceName: input.hermesArchive.rootName }, input.hermesArchive.originalRoot) :
      (dependencies.extractHermes || recipes.extractWindowsHermesSource)(hermesState,
        path.join(environment["SystemRoot"] || "C:\\Windows", "System32/tar.exe"), 5 * 60 * 1000, input.hermesArchive.originalRoot),
    libuv = io.archives["libuv"]?.path, zlib = io.archives["zlib"]?.path, openssl = ssl.archives["openssl"]?.path;
  if (!libuv || !zlib || !openssl || path.basename(openssl) !== "openssl-" + opensslPin.version + ".tar.gz" ||
      fileHash(archive) !== input.hermesArchive.sha256) { throw new Error("Windows support source cohort changed during preparation"); }
  const built = (dependencies.buildSupport || support.buildLocalNativeWindowsSupport)({ workspace: input.workspace,
      sources: { libuv, zlib, openssl, hermes: hermes.source }, tools }, { environment }),
    exported = (dependencies.exportSupport || support.exportOrAdmitLocalWindowsSupport)(built, { workspace: input.exportWorkspace,
      sourceReceipts: { ioFetch: path.join(ioRoot, "fetch.json"), opensslFetch: path.join(sslRoot, "fetch.json"),
        hermesFetch: hermes.fetchFile, hermesRoots: hermes.rootsFile }});
  if (fileHash(archive) !== input.hermesArchive.sha256) { throw new Error("Original Hermes archive changed during Windows support build"); }
  return { controllerSupport: controllerReferences(exported.localBuildId, exported.io, exported.hermes),
    coreArchive: built.core.archive, coreReceipt: { path: built.core.receipt, sha256: fileHash(built.core.receipt) },
    supportRetirementCandidates: (dependencies.retireSupport || support.retireManagedOutputs)(built.managedOutputCandidates),
    exportRetirementCandidates: exported.retirementCandidates };
}

module.exports = { ...recipes, buildLocalWindowsSupportCommand, runLocalWindowsSupportCommandCli };
runCliMain(require.main === module, runLocalWindowsSupportCommandCli);
