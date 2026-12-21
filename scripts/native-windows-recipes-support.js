"use strict";

// Windows producer selection and verification. Both transports preserve the original receipts.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"),
  { isDeepStrictEqual: equal } = require("node:util");
const { hasExactBuildFields: exact, fileHash, readBuildJson, readBuildJsonSnapshot, nativeSourceInputs,
  sourceInputs, verifySourceInputs, sha256Text, hasControlChar, isSha256, isRecord, relativeMember,
  sortedBuildEntries } = require("./build-source-inputs");
const { ioPins } = require("./build-native-io"),
  { opensslPin } = require("./build-native-openssl"),
  { hermesPins, hermesRecipeFiles } = require("./build-native-hermes"),
  { sourceRecipe, origins } = require("./fetch-native-sdk-sources"),
  { isStaticArchive } = require("./native-audit"), catalog = require("../runtime/windows-intel-runtime.json");
const repo = path.resolve(__dirname, ".."), toolKeys = {
  core: [ "nodeGyp", "msbuild", "dumpbin", "python", "compiler" ], io: [ "cmake", "cc", "ninja" ],
  openssl: [ "ar", "cc", "link", "make", "perl", "rc", "tar" ], hermes: [ "git", "cmake", "cc", "cxx", "ninja" ],
};

/** @param {string} name */
function safeRelative(name) { return relativeMember(name, 4096); }

/** @typedef {typeof catalog.libraries[number] & {kind:"library"} |
 * typeof catalog.licenses[number] & {kind:"license"}} RuntimeEntry */
/** @param {string} file @param {string} label @param {string} [message] */
function regular(file, label, message = label + " must be a canonical regular file") {
  const stat = fs.lstatSync(file, { throwIfNoEntry: false });
  if (!path.isAbsolute(file) || !stat?.isFile() || stat.isSymbolicLink() ||
      path.resolve(fs.realpathSync(file)).toLowerCase() !== path.resolve(file).toLowerCase()) {
    throw new Error(message);
  }
  return stat;
}

/** @param {string} compilerFile @returns {RuntimeEntry[]} */
function windowsControllerIntelRuntimeEntries(compilerFile) {
  const normalized = typeof compilerFile === "string" ? compilerFile.replaceAll("\\", "/").toLowerCase() : "";
  if (!exact(catalog, [ "compiler", "libraries", "licenses", "version" ]) ||
      !exact(catalog.compiler, [ "sha256", "version" ]) || catalog.version !== 1 ||
      !/^\d{4}\.\d+(?:\.\d+)?$/.test(catalog.compiler.version) || !isSha256(catalog.compiler.sha256) ||
      !Array.isArray(catalog.libraries) || catalog.libraries.length !== 5 ||
      !Array.isArray(catalog.licenses) || catalog.licenses.length !== 3) {
    throw new Error("Intel runtime pin catalog has an unsupported shape or version");
  }
  if (typeof compilerFile !== "string" || !path.isAbsolute(compilerFile) ||
      !normalized.endsWith("/compiler/" + catalog.compiler.version + "/bin/icx-cl.exe")) {
    throw new Error("Intel runtime export requires the selected catalog icx-cl compiler path");
  }
  const compilerRoot = path.dirname(path.dirname(compilerFile));
  const entries = /** @type {RuntimeEntry[]} */ ([ ...catalog.libraries.map(entry => ({ ...entry, kind: "library" })),
    ...catalog.licenses.map(entry => ({ ...entry, kind: "license" })) ]);
  const destinations = new Set();
  for (const entry of entries) {
    if (![ entry.source, entry.path ].every(safeRelative) || !Number.isSafeInteger(entry.bytes) || entry.bytes < 1 ||
        !isSha256(entry.sha256) || destinations.has(entry.path.toLowerCase()) ||
        entry.kind === "library" && (!exact(entry, [ "bytes", "kind", "name", "path", "sha256", "source" ]) ||
          !/^[a-z0-9_.-]+\.lib$/i.test(entry.name) || entry.source !== "lib/" + entry.name ||
          entry.path !== "intel-runtime/lib/" + entry.name) ||
        entry.kind === "license" && (!exact(entry, [ "bytes", "kind", "path", "sha256", "source" ]) ||
          entry.path !== "intel-runtime/licenses/" + entry.source)) {
      throw new Error("Intel runtime pin catalog contains an invalid or duplicate file row");
    }
    destinations.add(entry.path.toLowerCase());
  }
  return entries.map(entry => ({ ...entry, source: path.join(compilerRoot, ...entry.source.split("/")) }));
}

/** @param {string} compilerFile @param {string} outputRoot @param {Ledger} ledger */
function copyWindowsControllerIntelRuntime(compilerFile, outputRoot, ledger) {
  const compilerStat = regular(compilerFile, "Intel 2026.2 compiler"), compilerSha256 = fileHash(compilerFile),
    entries = windowsControllerIntelRuntimeEntries(compilerFile);
  if (compilerStat.size < 1 || compilerSha256 !== catalog.compiler.sha256) {
    throw new Error("Intel compiler content differs from the selected 2026.2 runtime pins");
  }
  /** @type {Array<{name:string,path:string,bytes:number,sha256:string}>} */ const libraries = [];
  /** @type {Array<{path:string,bytes:number,sha256:string}>} */ const licenses = [];
  for (const entry of entries) {
    const stat = regular(entry.source, "Intel runtime " + entry.path), sha256 = fileHash(entry.source);
    if (stat.size !== entry.bytes || sha256 !== entry.sha256 ||
        entry.kind === "library" && !isStaticArchive(entry.source)) {
      throw new Error("Intel runtime input differs from its selected 2026.2 pin: " + entry.path);
    }
    copyPath(entry.source, path.join(outputRoot, ...entry.path.split("/")), entry.path, ledger);
    const row = entry.kind === "library" ? { name: entry.name, path: entry.path, bytes: stat.size, sha256 } :
      { path: entry.path, bytes: stat.size, sha256 };
    (entry.kind === "library" ? libraries : licenses).push(row);
  }
  const compiler = { path: compilerFile, sha256: compilerSha256 }, sourceFiles = [ compiler,
    ...entries.map(entry => ({ path: entry.source, sha256: entry.sha256 })) ];
  if (sourceFiles.some(row => fileHash(row.path) !== row.sha256)) { throw new Error("Intel runtime source changed"); }
  return { record: { compiler, libraries, licenses }, sourceFiles };
}

/** @param {string} file @param {number} maximum @param {string} label */
function readJson(file, maximum, label) {
  const stat = regular(file, label);
  if (stat.size > maximum) { throw new Error(label + " exceeds its size bound"); }
  return readBuildJson(file, maximum);
}

/** @param {unknown} name @returns {name is string} */
function windowsHermesSourceName(name) {
  return typeof name === "string" && name.length <= 160 && /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name) &&
    !/[. ]$/.test(name) && !/^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)/i.test(name);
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
  const stat = fs.lstatSync(dir, { throwIfNoEntry: false });
  return stat?.isDirectory() && fs.realpathSync(dir).toLowerCase() === path.resolve(dir).toLowerCase();
}

/** @param {{hermesExtractRoot:string,hermesSourceName:string}} input */
function validSource({ hermesExtractRoot: root, hermesSourceName }) {
  return windowsHermesSourceName(hermesSourceName) && typeof root === "string" && path.isAbsolute(root) &&
    path.resolve(root) === root && !hasControlChar(root);
}

/** The original WSL fetch receipts bind source paths but are never rewritten for transport.
 * @param {{hermesExtractRoot:string,hermesSourceName:string}} input @param {string} [originalRoot] */
function readWindowsHermesSource(input, originalRoot) {
  if (!exact(input, [ "hermesExtractRoot", "hermesSourceName" ]) || !validSource(input)) {
    throw new Error("Windows Hermes source reader needs its exact canonical extracted root and safe archive root name");
  }
  const { hermesExtractRoot: root, hermesSourceName: name } = input, source = path.join(root, name);
  if (originalRoot === undefined) { originalRoot = "/tmp/" + name + "/roots/hermes"; }
  if (!canonicalHermesOriginalRoot(originalRoot)) { throw new Error(invalidRoot); }
  if (!isDirectory(path.dirname(root)) || !isDirectory(root)) {
    throw new Error("Windows Hermes extracted source root or its parent is missing or redirected");
  }
  if (!isDirectory(source)) { throw new Error("Windows Hermes archive root is missing or redirected"); }
  const rootsFile = path.join(source, "roots.json"), fetchFile = path.join(source, "fetch.json"),
    roots = readJson(rootsFile, 1 << 20, "Hermes source roots receipt"),
    fetch = readJson(fetchFile, 4 << 20, "Hermes source fetch receipt"),
    bare = fetch.components?.hermes, recipe = sourceRecipe("hermes");
  regular(path.join(source, "roots/hermes/config"), "Extracted Hermes bare-source configuration");
  if (!equal(roots, { hermes: originalRoot }) || fetch.version !== 1 || fetch.target !== "hermes" ||
      fetch.status !== "PASS" || fetch.networked !== true || fetch.buildOnly !== true || fetch.compiled !== false ||
      fetch.publicationQualified !== false || !exact(fetch.git, [ "path", "sha256" ]) ||
      !path.posix.isAbsolute(fetch.git.path) || !isSha256(fetch.git.sha256) ||
      fetch.fetcherSha256 !== fileHash(path.join(repo, "scripts/fetch-native-sdk-sources.js")) ||
      !equal(fetch.recipe, { sha256: sha256Text(JSON.stringify(recipe)), files: recipe.graph }) ||
      !exact(fetch.components, [ "hermes" ]) || bare?.origin !== origins.hermes ||
      bare?.revision !== hermesPins.revision || bare?.root !== originalRoot ||
      bare?.gitDirectory !== "bare" || bare?.shallow !== true || bare?.partialClone !== false) {
    throw new Error("Hermes source receipts do not bind the original pinned bare Git root and current source recipe");
  }
  return { source: path.join(source, "roots/hermes"), rootsFile, fetchFile, fetch,
    fetchSha256: fileHash(fetchFile), rootsSha256: fileHash(rootsFile) };
}

/** The archive comes from the original Linux Hermes source cohort; do not fetch Git on Windows.
 * @param {{kind:string,hermesExtractRoot:string,hermesSourceTar:string,hermesSourceName:string}} state
 * @param {string} tarTool @param {number} timeoutMs @param {string} [originalRoot] */
function extractWindowsHermesSource(state, tarTool, timeoutMs, originalRoot) {
  if (!state || state.kind !== "hermes" || !validSource(state) || typeof state.hermesSourceTar !== "string" ||
      !path.isAbsolute(state.hermesSourceTar) || typeof tarTool !== "string" || !path.isAbsolute(tarTool)) {
    throw new Error("Windows Hermes source extraction needs its exact role, safe root names and absolute paths");
  }
  if (originalRoot !== undefined && !canonicalHermesOriginalRoot(originalRoot)) { throw new Error(invalidRoot); }
  const { hermesSourceName, hermesExtractRoot, hermesSourceTar: archive } = state;
  if (!isDirectory(path.dirname(hermesExtractRoot)) || fs.lstatSync(hermesExtractRoot, { throwIfNoEntry: false }) ||
      !Number.isSafeInteger(timeoutMs) || timeoutMs < 1000 || timeoutMs > 30 * 60 * 1000) {
    throw new Error("Windows Hermes source extraction needs a safe root, canonical new output and bounded tar timeout");
  }
  regular(tarTool, "Hermes source tar tool");
  const archiveStat = regular(archive, "Same-run Hermes source tar");
  if (archiveStat.size < 1024 || archiveStat.size > 2 ** 31) { throw new Error("Hermes tar outside its 2 GiB bound"); }
  /** @param {string[]} args @param {number} maxBuffer */
  const runTar = (args, maxBuffer) => {
    const result = spawnSync(tarTool, args, { encoding: "utf8", windowsHide: true, timeout: timeoutMs, maxBuffer });
    if (result.error || result.signal || result.status !== 0) {
      throw new Error("Same-run Hermes source tar operation failed", { cause: result.error });
    }
    return result.stdout || "";
  };
  const names = runTar([ "-tf", archive ], 64 << 20).split(/\r?\n/).filter(Boolean),
    verbose = runTar([ "-tvf", archive ], 64 << 20).split(/\r?\n/).filter(Boolean);
  if (!names.length || names.length > 200000 || names.length !== verbose.length || names.some(name => {
    const normalized = name.endsWith("/") ? name.slice(0, -1) : name;
    return !safeRelative(normalized) || normalized.split("/")[0] !== hermesSourceName;
  }) || verbose.some(line => ![ "-", "d" ].includes(line[0] || ""))) {
    throw new Error("Same-run Hermes source tar has unsafe paths, links, special files or roots");
  }
  const required = [ "roots/hermes/config", "fetch.json", "roots.json" ];
  if (required.some(file => !names.includes(hermesSourceName + "/" + file))) {
    throw new Error("Same-run Hermes source tar omits its bare source or original fetch receipts");
  }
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
  if (stat.isSymbolicLink() || fs.realpathSync(source).toLowerCase() !== path.resolve(source).toLowerCase()) {
    throw new Error("Windows controller SDK selection contains a symlink or redirected path");
  }
  if (stat.isDirectory()) {
    fs.mkdirSync(target, { recursive: true });
    for (const entry of sortedBuildEntries(source)) {
      if (!entry.isDirectory() && !entry.isFile()) {
        throw new Error("Windows controller SDK selection contains a special file");
      }
      copyPath(path.join(source, entry.name), path.join(target, entry.name), relative + "/" + entry.name, ledger);
    }
    return;
  }
  if (!stat.isFile() || ledger.files.length >= 50000 || (ledger.bytes += stat.size) > (512 << 20)) {
    throw new Error("Windows controller selected files exceed their regular-file count/size bound");
  }
  fs.mkdirSync(path.dirname(target), { recursive: true });
  const sha256 = fileHash(source);
  fs.copyFileSync(source, target, fs.constants.COPYFILE_EXCL);
  const copied = fs.lstatSync(target);
  if (!copied.isFile() || copied.isSymbolicLink() || copied.size !== stat.size || fileHash(target) !== sha256) {
    throw new Error("Windows controller SDK handoff copy differs from the producer output");
  }
  ledger.files.push({ path: relative, bytes: stat.size, sha256 });
}

/** @param {string} root @param {string} name */
function windowsControllerPackageInventory(root, name) {
  /** @type {Array<{path:string,bytes:number,sha256:string}>} */
  const files = [], members = [ name ]; let bytes = 0;
  const visit = (/** @type {string} */ directory, /** @type {string} */ relative) => {
    if (!isDirectory(directory)) { throw new Error("Windows controller package contains a redirected directory"); }
    for (const entry of sortedBuildEntries(directory)) {
      const item = path.join(directory, entry.name), child = relative ? relative + "/" + entry.name : entry.name;
      if (!safeRelative(child)) { throw new Error("Windows controller package path is unsafe"); }
      if (entry.isSymbolicLink()) { throw new Error("Windows controller package contains a symlink"); }
      members.push(name + "/" + child);
      if (entry.isDirectory()) { visit(item, child); continue; }
      const itemStat = fs.lstatSync(item);
      if (!entry.isFile() || !itemStat.isFile() || files.length >= 50000 || (bytes += itemStat.size) > (512 << 20)) {
        throw new Error("Windows controller package exceeds its regular-file size/count bound");
      }
      files.push({ path: child, bytes: itemStat.size, sha256: fileHash(item) });
    }
  };
  visit(root, "");
  if (!files.length) { throw new Error("Windows controller package is empty"); }
  return { files: files.sort((a, b) => compare(a.path, b.path)), members: members.sort(), bytes };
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
  if (!receiptStat.isFile() || !archiveStat.isFile() || !isStaticArchive(archive)) {
    throw new Error("Windows Core output is not a regular static COFF archive with a regular receipt");
  }
  const { value: receipt, sha256: receiptSha256 } = readBuildJsonSnapshot(receiptFile),
    archiveSha256 = fileHash(archive), { archive: fact, compiler } = receipt;
  if (receipt.target !== "win32" || receipt.gpu !== true || receipt.portable !== true || receipt.buildOnly !== true ||
      receipt.executed !== false || receipt.publicationQualified !== false || !compiler ||
      !/^2026\.2(?:\.|$)/.test(compiler.version || "") || compiler.target !== "x86_64-pc-windows-msvc" ||
      receipt.objectSha256 !== archiveSha256 || !fact || fact.path !== archive || fact.sha256 !== archiveSha256 ||
      fact.bytes !== archiveStat.size || fact.stubs !== false || !Number.isSafeInteger(fact.coffTableCount) ||
      fact.coffTableCount < 1 || fact.coffTableCount !== fact.machineCount ||
      fact.machineCount !== fact.x64MachineCount) {
    throw new Error("Windows Core receipt fails the portable x64 consumer contract");
  }
  verifySourceInputs(receipt.sourceState, nativeSourceInputs(repo, "cpu"), "Windows Core CI handoff");
  if (!isRecord(receipt.headerHashes) ||
      !Object.keys(receipt.headerHashes).length || Object.keys(receipt.headerHashes).length > 4096) {
    throw new Error("Windows Core receipt has no bounded libuv-header input closure");
  }
  if (!isDirectory(state.include)) { throw new Error("Windows Core libuv include root is redirected"); }
  const headers = new Set();
  for (const [ file, hash ] of Object.entries(receipt.headerHashes)) {
    if (!path.isAbsolute(file) || !isSha256(hash)) { throw new Error("Windows Core header receipt is malformed"); }
    const relative = path.relative(state.include, file), header = fs.lstatSync(file);
    if (path.isAbsolute(relative) || relative === ".." || relative.startsWith(".." + path.sep) ||
        !/\.(?:h|hpp|inc)$/i.test(file) || !header.isFile() ||
        fs.realpathSync(file).toLowerCase() !== path.resolve(file).toLowerCase() || fileHash(file) !== hash) {
      throw new Error("Windows Core header input changed or escaped the pinned libuv include root");
    }
    headers.add(relative.replaceAll("\\", "/"));
  }
  if (!headers.has("uv.h") || !headers.has("uv/win.h")) {
    throw new Error("Windows Core libuv header closure is incomplete");
  }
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
  if (sslLibraries.some(file => !names.includes(file)) || names.some(file => !safeRelative(file) ||
    !file.startsWith("include/") && file !== "bin/openssl.exe" && !sslLibraries.includes(file))) {
    throw new Error("OpenSSL admission omits a selected library or contains an unexpected artifact");
  }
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
    if (!safeRelative(file) || !/^(include|lib)\//.test(file)) {
      throw new Error("I/O SDK admission contains a non-selected handoff path");
    }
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
    architecture: "x64", kind, buildOnly: true, executed: false, publicationQualified: false };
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

module.exports = { compare, matchesHermes, verifyHermesArtifacts, toolKeys, hermesLibraries, hermesSelection,
  sslSelection, copyIo, copyHermes, supportHandoff, ioFingerprints, hermesEvidence,
  auditWindowsNativeCoreOutput, canonicalHermesOriginalRoot, copyWindowsControllerIntelRuntime,
  copyWindowsControllerPath: copyPath, extractWindowsHermesSource, readWindowsHermesSource,
  verifyWindowsHermesSourceHandoff, windowsControllerIntelRuntimeEntries, windowsControllerPackageInventory,
  windowsControllerReadJson: readJson, windowsControllerRegularFile: regular, windowsHermesSourceName };
