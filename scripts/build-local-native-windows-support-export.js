"use strict";

const { requireBuildFields: exactRecord, isSha256: isHash, isUuid: isLocalBuildId,
  sha256Text, writeJsonExclusive } = require("./build-source-inputs");

// Export only the selected Windows controller-support closure for WSL consumption.
const fs = require("node:fs"), path = require("node:path"), { randomUUID } = require("node:crypto"),
  { isDeepStrictEqual } = require("node:util");
const { hasExactBuildFields, verifyBuildDirectoryEntries, buildPathsOverlap, fileHash, readBuildJson, sourceInputs } = require("./build-source-inputs");
const { windowsLocalControllerHandoffInputs } = require("./native-windows-controller-handoff"),
  { copyIo, copyHermes, hermesLibraries, hermesSelection, sslSelection, supportHandoff,
    copyWindowsControllerIntelRuntime, windowsControllerPackageInventory } =
    require("./native-windows-recipes-support");
const windowsSupport = require("./build-local-native-windows-support"),
  { samePath, regularFile: canonicalFile } = windowsSupport;
const repo = fs.realpathSync(path.resolve(__dirname, ".."));
const exportMarker = ".mom-native-windows-support-export.json", exportMarkerValue = { version: 1, format: "mom-native-windows-support-export-cache-v1", checkout: repo },
  exportRecipeFiles = [ "scripts/build-local-native-windows-support-export.js", "scripts/build-local-native-windows-support.js", "scripts/build-native-windows-core.js", "scripts/native-windows-controller-handoff.js",
    "scripts/native-windows-recipes-support.js", "scripts/build-source-inputs.js", "scripts/build-native-io.js",
    "scripts/build-native-openssl.js",
    "scripts/build-native-hermes.js", "scripts/fetch-native-sdk-sources.js", "scripts/native-audit.js", "runtime/windows-intel-runtime.json" ],
  sourceReceiptKeys = [ "hermesFetch", "hermesRoots", "ioFetch", "opensslFetch" ], maxExportGenerations = 128;
/** @typedef {{files:Array<{path:string,bytes:number,sha256:string}>,bytes:number}} WindowsControllerFileLedger */

/** @param {string} root @param {string[]} protectedPaths */
function freshRoot(root, protectedPaths) {
  if (typeof root !== "string" || !path.isAbsolute(root)) { throw new Error("Windows support export root must be absolute"); }
  const parent = path.dirname(root), parentStat = fs.lstatSync(parent, { throwIfNoEntry: false });
  if (!path.isAbsolute(root) || path.resolve(root) !== root || /[\r\n\0]/.test(root) || !parentStat?.isDirectory() || parentStat.isSymbolicLink() ||
      !samePath(fs.realpathSync(parent), parent) || buildPathsOverlap(root, repo) || protectedPaths.some(file => buildPathsOverlap(root, file)) ||
      fs.lstatSync(root, { throwIfNoEntry: false })) { throw new Error("Windows support export root must be new, canonical, and separate from its inputs"); }
  return root;
}

/** @param {any} support @param {any} options */
function exportLocalWindowsSupport(support, options) {
  if (!support?.plan || !options || !isLocalBuildId(options.localBuildId) ||
      !options.roots || !hasExactBuildFields(options.roots, [ "hermes", "io" ]) ||
      !options.sourceReceipts || !hasExactBuildFields(options.sourceReceipts, [ "hermesFetch", "hermesRoots", "ioFetch", "opensslFetch" ])) {
    throw new Error("Windows support export needs the finished producer result, UUID, role roots and original source receipts");
  }
  const plan = support.plan, io = support.io, ssl = support.openssl, hermes = support.hermes;
  if (io?.root !== plan.io?.output || ssl?.root !== plan.openssl?.output || hermes?.root !== plan.hermes?.output ||
      io.receipt !== path.join(plan.io.output, "result.json") || ssl.receipt !== path.join(plan.openssl.output, "result.json") ||
      hermes.receipt !== path.join(plan.hermes.output, "result.json") || hermes.before !== path.join(plan.hermes.output, "before.json") ||
      !isDeepStrictEqual(hermes.result, readBuildJson(hermes.receipt))) { throw new Error("Support result no longer matches its admitted roots or Hermes receipt"); }
  const plannedRuntime = plan.hermes.runtimeEntries || [], admittedRuntime = hermes.runtimeEntries || [];
  if (!isDeepStrictEqual(plan.selected.hermes, hermesSelection) ||
      !Array.isArray(plannedRuntime) || !Array.isArray(admittedRuntime) || !isDeepStrictEqual(plannedRuntime, admittedRuntime)) {
    throw new Error("Hermes support plan differs from the selected controller handoff layout");
  }
  const sourceFiles = Object.values(options.sourceReceipts).map((file, index) => canonicalFile(file, "Original source receipt " + index)),
    supportFiles = [ io.receipt, ssl.receipt, hermes.receipt, hermes.before ],
    protectedPaths = [ ...supportFiles, ...sourceFiles, plan.sources.libuv, plan.sources.zlib, plan.sources.openssl, plan.sources.hermes,
      plan.io.output, plan.openssl.output, plan.hermes.output ],
    roots = { io: freshRoot(options.roots.io, protectedPaths),
      hermes: freshRoot(options.roots.hermes, protectedPaths) };
  if (buildPathsOverlap(roots.io, roots.hermes)) { throw new Error("I/O and Hermes export roots must be distinct"); }

  const unchanged = new Map();
  /** @param {string} file @param {string} [expected] */
  const admitFile = (file, expected) => {
    canonicalFile(file, "Admitted support input");
    const actual = fileHash(file);
    if (expected && actual !== expected) { throw new Error("Admitted support input changed: " + file); }
    const previous = unchanged.get(file);
    if (previous && previous !== actual) { throw new Error("Support input changed during export: " + file); }
    unchanged.set(file, actual); return actual;
  };
  for (const [ file, sha ] of Object.entries(io.artifacts || {}).map(([ relative, sha ]) => [ path.join(io.root, ...relative.split("/")), sha ])) { admitFile(file, sha); }
  for (const [ file, sha ] of Object.entries(ssl.files || {})) { admitFile(file, sha); }
  const artifactTails = /** @type {Record<string,string>} */ ({ ...hermesLibraries,
    compiler: "build/bin/shermes.exe", public: "build/public/hermes/Public/hermesPublic.lib" });
  for (const [ name, row ] of Object.entries(hermes.result.artifacts || {})) {
    const artifactPath = artifactTails[name];
    if (!artifactPath) { throw new Error("Hermes admission contains an unknown artifact: " + name); }
    const source = path.join(plan.hermes.output, ...artifactPath.split("/"));
    admitFile(source, row.sha256);
    if (!Number.isSafeInteger(row.bytes) || fs.statSync(source).size !== row.bytes) { throw new Error("Hermes admitted artifact size changed: " + name); }
  }
  for (const [ relative, sha ] of Object.entries(hermes.result.sources || {})) { admitFile(path.join(plan.hermes.output, "source", ...relative.split("/")), sha); }
  for (const file of [ ...supportFiles, ...sourceFiles ]) { admitFile(file); }
  if (fileHash(io.receipt) !== support.io.receiptSha256 || fileHash(ssl.receipt) !== support.openssl.receiptSha256) {
    throw new Error("Support producer receipt changed after admission");
  }

  fs.mkdirSync(roots.io, { mode: 0o700 }); fs.mkdirSync(roots.hermes, { mode: 0o700 });
  const ioLedger = /** @type {WindowsControllerFileLedger} */ ({ files: [], bytes: 0 }),
    hermesLedger = /** @type {WindowsControllerFileLedger} */ ({ files: [], bytes: 0 }),
    { ioFetch, opensslFetch, hermesFetch, hermesRoots } = options.sourceReceipts;
  copyIo(roots.io, io, ssl, ioFetch, opensslFetch, ioLedger);
  const sslReceipt = readBuildJson(ssl.receipt), config = plan.openssl.config,
    toolsRecord = { version: config.version, jobs: config.jobs, tools: config.tools }, toolsBytes = JSON.stringify(toolsRecord),
    toolsSha256 = sha256Text(toolsBytes);
  if (sslReceipt.config?.sha256 !== toolsSha256) { throw new Error("OpenSSL descriptor does not match its unchanged producer receipt"); }
  fs.writeFileSync(path.join(roots.io, "openssl-sdk/producer-tools.json"), toolsBytes, { flag: "wx", mode: 0o600 });
  copyHermes(roots.hermes, plan.hermes.output, hermesFetch, hermesRoots, hermesLedger);
  let intelRuntime;
  if (hermes.runtimeEntries?.length) {
    const runtime = copyWindowsControllerIntelRuntime(plan.tools.hermes.cc, roots.hermes, hermesLedger),
      planned = /** @type {Array<{source:string,sha256:string}>} */ (hermes.runtimeEntries).map(row => ({ path: row.source, sha256: row.sha256 }))
        .sort((a, b) => a.path.localeCompare(b.path)),
      copied = runtime.sourceFiles.map(row => ({ path: row.path, sha256: row.sha256 })).sort((a, b) => a.path.localeCompare(b.path));
    if (!isDeepStrictEqual(planned, copied)) { throw new Error("Windows Intel runtime selection differs from the admitted support plan"); }
    intelRuntime = runtime.record;
  }

  const ioResult = finish("io", roots.io, options.localBuildId, ioLedger),
    hermesResult = finish("hermes", roots.hermes, options.localBuildId, hermesLedger, intelRuntime);
  for (const [ file, sha ] of unchanged) { if (fileHash(file) !== sha) { throw new Error("Original support/source receipt changed during export: " + file); } }
  return { localBuildId: options.localBuildId, io: ioResult, hermes: hermesResult };
}

/** @param {"io"|"hermes"} kind @param {string} root @param {string} localBuildId
 * @param {WindowsControllerFileLedger} ledger @param {unknown} [runtime] */
function finish(kind, root, localBuildId, ledger, runtime) {
  const hash = (/** @type {string} */ file) => fileHash(path.join(root, file)),
    packageState = windowsControllerPackageInventory(root, "native-windows-controller-" + kind),
    record = kind === "io" ? supportHandoff(kind, hash("io-sdk/result.json"), hash("openssl-sdk/result.json"),
      hash("provenance/io-fetch.json"), hash("provenance/openssl-fetch.json")) :
      supportHandoff(kind, hash("hermes/result.json"), hash("hermes/before.json"), hash("provenance/hermes-fetch.json"),
        hash("provenance/hermes-roots.json"), runtime),
    handoff = { ...record, localBuildId, files: packageState.files };
  if (ledger.bytes > (512 << 20) || packageState.bytes > (512 << 20)) { throw new Error("Windows selected support export exceeds its 512 MiB bound"); }
  fs.writeFileSync(path.join(root, "handoff.json"), JSON.stringify(handoff, null, 2) + "\n",
    { flag: "wx", mode: 0o600 });
  const handoffSha256 = fileHash(path.join(root, "handoff.json")), admitted = windowsLocalControllerHandoffInputs(root, { kind, localBuildId, handoffSha256 });
  return { root, handoff: path.join(root, "handoff.json"), handoffSha256, files: packageState.files.length, bytes: packageState.bytes, admitted };
}

/** @param {unknown} value @param {string[]} keys @param {string} label */
function exactHashes(value, keys, label) {
  const record = exactRecord(value, keys, label);
  if (Object.values(record).some(hash => !isHash(hash))) { throw new Error(label + " contains an invalid SHA-256"); }
  return /** @type {Record<string, string>} */ (record);
}

/** @param {string} directory @param {string} label */
function canonicalDirectory(directory, label) {
  const stat = fs.lstatSync(directory, { throwIfNoEntry: false });
  if (!stat?.isDirectory() || stat.isSymbolicLink() || !samePath(fs.realpathSync(directory), directory)) {
    throw new Error(label + " must be a canonical directory");
  }
  return directory;
}

/** @param {string} file @param {string} label @param {number} [maximum] */
function canonicalRecordFile(file, label, maximum = 1 << 20) {
  const stat = fs.lstatSync(file, { throwIfNoEntry: false });
  if (!stat?.isFile() || stat.isSymbolicLink() || stat.nlink !== 1 || stat.size > maximum || !samePath(fs.realpathSync(file), file)) {
    throw new Error(label + " must be a canonical, unaliased regular file");
  }
  return stat;
}

/** @param {string} workspace @param {any} support @param {Record<string,string>} receipts */
function checkExportWorkspacePath(workspace, support, receipts) {
  const plan = support.plan, protectedPaths = [ repo, support.workspace, plan.sources.libuv, plan.sources.zlib, plan.sources.openssl, plan.sources.hermes,
    plan.io.output, plan.openssl.output, plan.hermes.output, ...Object.values(receipts) ];
  if (typeof workspace !== "string" || !path.isAbsolute(workspace) || path.resolve(workspace) !== workspace || /[\r\n\0]/.test(workspace) ||
      protectedPaths.some(file => typeof file !== "string" || buildPathsOverlap(workspace, file))) {
    throw new Error("Windows support export cache must be canonical and outside the checkout, producers and source receipts");
  }
  const parent = path.dirname(workspace);
  canonicalDirectory(parent, "Windows support export cache parent");
  const stat = fs.lstatSync(workspace, { throwIfNoEntry: false });
  if (stat && (!stat.isDirectory() || stat.isSymbolicLink() || !samePath(fs.realpathSync(workspace), workspace))) {
    throw new Error("Windows support export cache must be a canonical directory");
  }
}

/** @param {any} support @param {Record<string,string>} sourceReceipts
 * @param {{planSupport?:typeof windowsSupport.windowsSupportPlan,admitIo?:typeof windowsSupport.admitIoOutput,
 * admitOpenSsl?:typeof windowsSupport.admitOpenSslOutput,admitHermes?:typeof windowsSupport.admitHermesOutput,
 * ioAdmission?:Parameters<typeof windowsSupport.admitIoOutput>[1],openSslAdmission?:Parameters<typeof windowsSupport.admitOpenSslOutput>[1],
 * hermesAdmission?:Parameters<typeof windowsSupport.admitHermesOutput>[1]}} dependencies */
function admitCurrentSupport(support, sourceReceipts, dependencies = {}) {
  if (!support || typeof support !== "object" || !support.plan || typeof support.workspace !== "string" ||
      !support.plan.sources || !support.plan.tools) { throw new Error("Local Windows export needs the current Windows support producer result"); }
  const plan = (dependencies.planSupport || windowsSupport.windowsSupportPlan)({ workspace: support.workspace, sources: support.plan.sources, tools: support.plan.tools });
  if (!isDeepStrictEqual(plan, support.plan)) { throw new Error("Current Windows support producer plan differs from the supplied result"); }
  for (const role of /** @type {const} */ ([ "io", "openssl", "hermes" ])) {
    if (!isHash(plan[role]?.key)) { throw new Error("Current Windows support plan omits a content-addressed " + role + " generation key"); }
  }
  const io = (dependencies.admitIo || windowsSupport.admitIoOutput)(plan, dependencies.ioAdmission),
    ssl = (dependencies.admitOpenSsl || windowsSupport.admitOpenSslOutput)(plan, dependencies.openSslAdmission),
    hermes = (dependencies.admitHermes || windowsSupport.admitHermesOutput)(plan, dependencies.hermesAdmission);
  if (support.io?.root !== plan.io.output || support.io.receipt !== io.receipt || support.io.receiptSha256 !== io.receiptSha256 ||
      !isDeepStrictEqual(support.io.artifacts, io.artifacts) || support.openssl?.root !== plan.openssl.output ||
      support.openssl.receipt !== ssl.receipt || support.openssl.receiptSha256 !== ssl.receiptSha256 ||
      !isDeepStrictEqual(support.openssl.artifacts, ssl.artifacts) || !isDeepStrictEqual(support.openssl.files, ssl.files) ||
      support.hermes?.root !== plan.hermes.output || support.hermes.receipt !== hermes.receipt || support.hermes.before !== hermes.before ||
      !isDeepStrictEqual(support.hermes.result, hermes.result) || !isDeepStrictEqual(support.hermes.runtimeEntries, plan.hermes.runtimeEntries)) {
    throw new Error("Current Windows support result differs from original producer re-admission");
  }
  for (const [ name, file ] of Object.entries(sourceReceipts)) { canonicalFile(file, "Original " + name + " source receipt"); }
  return { plan, io, ssl, hermes };
}

/** @param {string} root @param {Record<string,string>} files @param {Map<string,string>} expected @param {string} label */
function compareHandoffFiles(root, files, expected, label) {
  const actual = new Map();
  for (const [ file, hash ] of Object.entries(files)) {
    const relative = path.relative(root, file).split(path.sep).join("/");
    if (relative === "handoff.json") { continue; }
    if (!relative || path.isAbsolute(relative) || relative === ".." || relative.startsWith("../") || actual.has(relative)) {
      throw new Error(label + " handoff contains an aliased or out-of-root file");
    }
    actual.set(relative, hash);
  }
  const difference = [ ...expected ].find(([ relative, hash ]) => actual.get(relative) !== hash)?.[0] ||
    [ ...actual.keys() ].find(relative => !expected.has(relative));
  if (actual.size !== expected.size || difference) {
    throw new Error(label + " handoff payload differs from current original producer inputs" + (difference ? ": " + difference : ""));
  }
}

/** @param {Map<string,string>} expected @param {string} relative @param {string} file @param {string} sha256 @param {string} label */
function admitSelectedFile(expected, relative, file, sha256, label) {
  canonicalFile(file, label);
  if (!isHash(sha256) || fileHash(file) !== sha256) { throw new Error(label + " changed after original producer admission"); }
  if (expected.has(relative)) { throw new Error("Duplicate selected " + label + " handoff path"); }
  expected.set(relative, sha256);
}

/** @param {any} current @param {Record<string,string>} sourceReceipts @param {Record<string,string>} receiptHashes
 * @param {{io:any,hermes:any}} selected */
function joinCurrentHandoffs(current, sourceReceipts, receiptHashes, selected) {
  const { plan, io, ssl, hermes } = current, expectedIo = new Map(), expectedHermes = new Map(),
    ioRoot = selected.io.root, hermesRoot = selected.hermes.root;
  for (const [ relative, sha256 ] of Object.entries(io.artifacts)) {
    admitSelectedFile(expectedIo, "io-sdk/" + relative, path.join(plan.io.output, ...relative.split("/")), sha256, "Windows I/O artifact");
  }
  admitSelectedFile(expectedIo, "io-sdk/result.json", io.receipt, io.receiptSha256, "Windows I/O receipt");
  const sslConfig = { version: plan.openssl.config.version, jobs: plan.openssl.config.jobs, tools: plan.openssl.config.tools },
    toolsSha256 = sha256Text(JSON.stringify(sslConfig)), sslMembers = sslSelection(ssl.artifacts);
  for (const relative of sslMembers) {
    admitSelectedFile(expectedIo, "openssl-sdk/" + relative, path.join(plan.openssl.output, ...relative.split("/")), ssl.artifacts[relative], "Windows OpenSSL artifact");
  }
  const license = path.join(plan.openssl.output, "source/LICENSE.txt"), licenseSha256 = ssl.files[license];
  admitSelectedFile(expectedIo, "openssl-sdk/source/LICENSE.txt", license, licenseSha256, "Windows OpenSSL license");
  admitSelectedFile(expectedIo, "openssl-sdk/result.json", ssl.receipt, ssl.receiptSha256, "Windows OpenSSL receipt");
  expectedIo.set("openssl-sdk/producer-tools.json", toolsSha256);
  admitSelectedFile(expectedIo, "provenance/io-fetch.json", sourceReceipts["ioFetch"] || "", receiptHashes["ioFetch"] || "", "Original I/O source receipt");
  admitSelectedFile(expectedIo, "provenance/openssl-fetch.json", sourceReceipts["opensslFetch"] || "", receiptHashes["opensslFetch"] || "", "Original OpenSSL source receipt");

  const result = hermes.result, sourceSelection = Object.entries(result.sources).filter(([ name ]) => name === "LICENSE" ||
      name.startsWith("include/") || name.startsWith("API/") || name.startsWith("public/"));
  for (const [ relative, sha256 ] of sourceSelection) {
    admitSelectedFile(expectedHermes, "hermes/source/" + relative, path.join(plan.hermes.output, "source", ...relative.split("/")), sha256, "Windows Hermes source");
  }
  for (const [ name, tail ] of Object.entries(hermesLibraries)) {
    const artifact = result.artifacts[name];
    admitSelectedFile(expectedHermes, "hermes/" + tail, path.join(plan.hermes.output, ...tail.split("/")), artifact?.sha256, "Windows Hermes " + name + " archive");
  }
  const configRoot = path.join(plan.hermes.output, "build/lib/config"), configInventory = windowsControllerPackageInventory(configRoot, "hermes-config");
  for (const row of configInventory.files) {
    admitSelectedFile(expectedHermes, "hermes/build/lib/config/" + row.path, path.join(configRoot, ...row.path.split("/")), row.sha256, "Windows Hermes generated config");
  }
  admitSelectedFile(expectedHermes, "hermes/before.json", hermes.before, fileHash(hermes.before), "Windows Hermes build plan");
  admitSelectedFile(expectedHermes, "hermes/result.json", hermes.receipt, fileHash(hermes.receipt), "Windows Hermes producer receipt");
  admitSelectedFile(expectedHermes, "provenance/hermes-fetch.json", sourceReceipts["hermesFetch"] || "", receiptHashes["hermesFetch"] || "", "Original Hermes source receipt");
  admitSelectedFile(expectedHermes, "provenance/hermes-roots.json", sourceReceipts["hermesRoots"] || "", receiptHashes["hermesRoots"] || "", "Original Hermes roots receipt");
  for (const entry of plan.hermes.runtimeEntries || []) {
    admitSelectedFile(expectedHermes, entry.path, entry.source, entry.sha256, "Pinned Intel runtime input");
  }
  compareHandoffFiles(ioRoot, selected.io.admitted.files, expectedIo, "Windows I/O/OpenSSL");
  compareHandoffFiles(hermesRoot, selected.hermes.admitted.files, expectedHermes, "Windows Hermes");
}

/** @typedef {{version:number,planKeys:{io:string,openssl:string,hermes:string},sourceReceiptHashes:{hermesFetch:string,hermesRoots:string,ioFetch:string,opensslFetch:string},exportRecipeSha256:string}} WindowsExportIdentity */
/** @param {WindowsExportIdentity} identity */
function generationKey(identity) { return sha256Text(JSON.stringify(identity)); }

/** A historical generation is only a retirement candidate, not current-source proof.
 * Read its sealed identity without applying today's recipes to yesterday's payload. @param {string} root */
function generationRecord(root) {
  canonicalDirectory(root, "Windows support export generation");
  verifyBuildDirectoryEntries(root, [ "commit.json", "hermes", "io" ], "Windows support export generation");
  const recordFile = path.join(root, "commit.json"), recordStat = canonicalRecordFile(recordFile, "Windows support export commit"),
    record = readBuildJson(recordFile);
  exactRecord(record, [ "version", "generationKey", "planKeys", "sourceReceiptHashes", "exportRecipeSha256", "localBuildId", "handoffSha256" ], "Windows support export commit");
  const planKeys = /** @type {WindowsExportIdentity["planKeys"]} */ (exactHashes(record.planKeys, [ "io", "openssl", "hermes" ], "Windows support export plan keys")),
    sourceReceiptHashes = /** @type {WindowsExportIdentity["sourceReceiptHashes"]} */ (exactHashes(record.sourceReceiptHashes, sourceReceiptKeys, "Windows support export source receipt pins")),
    pins = /** @type {{io:string,hermes:string}} */ (exactHashes(record.handoffSha256, [ "io", "hermes" ], "Windows support handoff pins")),
    checkedIdentity = { version: record.version, planKeys, sourceReceiptHashes, exportRecipeSha256: record.exportRecipeSha256 };
  if (record.version !== 1 || !isHash(record.exportRecipeSha256) || !isLocalBuildId(record.localBuildId) ||
      record.generationKey !== generationKey(checkedIdentity) || path.basename(root) !== record.generationKey || recordStat.nlink !== 1) {
    throw new Error("Windows support export commit differs from its stable generation identity");
  }
  for (const role of [ "io", "hermes" ]) {
    canonicalDirectory(path.join(root, role), "Windows support historical role");
  }
  return { record, checkedIdentity, pins, sourceReceiptHashes };
}

/** @param {string} root @param {string|undefined} localBuildId @param {{io:string,hermes:string}|undefined} handoffSha256
 * @param {WindowsExportIdentity|undefined} identity @param {typeof windowsLocalControllerHandoffInputs} readHandoff */
function admitGeneration(root, localBuildId, handoffSha256, identity, readHandoff = windowsLocalControllerHandoffInputs) {
  const { record, checkedIdentity, pins, sourceReceiptHashes } = generationRecord(root);
  if (identity !== undefined && !isDeepStrictEqual(checkedIdentity, identity) || localBuildId !== undefined && record.localBuildId !== localBuildId ||
      handoffSha256 !== undefined && !isDeepStrictEqual(pins, handoffSha256)) {
    throw new Error("Windows support export commit differs from its current generation identity");
  }
  const io = readHandoff(path.join(root, "io"), { kind: "io", localBuildId: record.localBuildId, handoffSha256: pins["io"] }),
    hermes = readHandoff(path.join(root, "hermes"), { kind: "hermes", localBuildId: record.localBuildId, handoffSha256: pins["hermes"] });
  if (io.kind !== "io" || hermes.kind !== "hermes" || io.localBuildId !== record.localBuildId || hermes.localBuildId !== record.localBuildId ||
      io.files[path.join(root, "io/provenance/io-fetch.json")] !== sourceReceiptHashes["ioFetch"] ||
      io.files[path.join(root, "io/provenance/openssl-fetch.json")] !== sourceReceiptHashes["opensslFetch"] ||
      hermes.files[path.join(root, "hermes/provenance/hermes-fetch.json")] !== sourceReceiptHashes["hermesFetch"] ||
      hermes.files[path.join(root, "hermes/provenance/hermes-roots.json")] !== sourceReceiptHashes["hermesRoots"]) {
    throw new Error("Windows support export commit does not bind both selected handoffs and original receipts");
  }
  return { record, io, hermes };
}

/** @param {string} workspace @param {any} support @param {Record<string,string>} receipts */
function admitExportWorkspace(workspace, support, receipts) {
  checkExportWorkspacePath(workspace, support, receipts);
  const marker = path.join(workspace, exportMarker), stat = fs.lstatSync(workspace, { throwIfNoEntry: false });
  if (!stat) {
    fs.mkdirSync(workspace, { mode: 0o700 });
    fs.writeFileSync(marker, JSON.stringify(exportMarkerValue) + "\n", { flag: "wx", mode: 0o600 });
  } else {
    canonicalDirectory(workspace, "Windows support export cache");
    canonicalRecordFile(marker, "Windows support export cache marker", 4096);
    if (fs.readFileSync(marker, "utf8") !== JSON.stringify(exportMarkerValue) + "\n") {
      throw new Error("Windows support export cache marker belongs to another checkout or format");
    }
  }
  const entries = fs.readdirSync(workspace, { withFileTypes: true });
  if (entries.length > maxExportGenerations + 1 || entries.some(entry => entry.name !== exportMarker && !/^[a-f0-9]{64}$/.test(entry.name))) {
    throw new Error("Windows support export cache has unknown or excessive entries; preserve it for inspection");
  }
  return entries.filter(entry => entry.name !== exportMarker).map(entry => {
    const root = path.join(workspace, entry.name);
    if (!entry.isDirectory() || entry.isSymbolicLink() || !samePath(fs.realpathSync(root), root)) {
      throw new Error("Windows support export generation is redirected or not a directory");
    }
    const { record } = generationRecord(root);
    return { generationKey: entry.name, localBuildId: record.localBuildId, roots: { io: path.join(root, "io"), hermes: path.join(root, "hermes") },
      handoffSha256: record.handoffSha256, currentSourceAdmitted: false };
  });
}

/** Export the current support closure or re-admit its existing generation, then delete older
 * generations; retirementCandidates lists the deleted ones.
 * @param {any} support @param {{workspace:string,sourceReceipts:{hermesFetch:string,hermesRoots:string,ioFetch:string,opensslFetch:string}}} options
 * @param {{planSupport?:typeof windowsSupport.windowsSupportPlan,admitIo?:typeof windowsSupport.admitIoOutput,
 * admitOpenSsl?:typeof windowsSupport.admitOpenSslOutput,admitHermes?:typeof windowsSupport.admitHermesOutput,
 * ioAdmission?:Parameters<typeof windowsSupport.admitIoOutput>[1],openSslAdmission?:Parameters<typeof windowsSupport.admitOpenSslOutput>[1],
 * hermesAdmission?:Parameters<typeof windowsSupport.admitHermesOutput>[1],export?:typeof exportLocalWindowsSupport,
 * readHandoff?:typeof windowsLocalControllerHandoffInputs,id?:()=>string}} [dependencies]
 * @returns {ReturnType<typeof exportLocalWindowsSupport> & {generationKey:string,reused:boolean,retirementCandidates:Array<any>}} */
function exportOrAdmitLocalWindowsSupport(support, options, dependencies = {}) {
  if (!options || !hasExactBuildFields(options, [ "sourceReceipts", "workspace" ]) || typeof options.workspace !== "string" || !options.sourceReceipts ||
      !hasExactBuildFields(options.sourceReceipts, sourceReceiptKeys)) {
    throw new Error("Windows support export admission needs one stable cache workspace and four original source receipts");
  }
  const receipts = /** @type {Record<string,string>} */ (options.sourceReceipts), current = admitCurrentSupport(support, receipts, dependencies),
    receiptHashes = /** @type {WindowsExportIdentity["sourceReceiptHashes"]} */ (Object.fromEntries(sourceReceiptKeys.map(name => [ name, fileHash(receipts[name] || "") ]))),
    planKeys = /** @type {WindowsExportIdentity["planKeys"]} */ (Object.fromEntries([ "io", "openssl", "hermes" ].map(name => [ name, current.plan[/** @type {"io"|"openssl"|"hermes"} */ (name)].key ]))),
    exportRecipeSha256 = sha256Text(JSON.stringify(sourceInputs(repo, [], exportRecipeFiles))),
    identity = /** @type {WindowsExportIdentity} */ ({ version: 1, planKeys, sourceReceiptHashes: receiptHashes, exportRecipeSha256 }), key = generationKey(identity),
    readHandoff = dependencies.readHandoff || windowsLocalControllerHandoffInputs,
    generations = admitExportWorkspace(options.workspace, support, receipts), existing = generations.find(row => row.generationKey === key);
  const generationRoot = path.join(options.workspace, key), roots = { io: path.join(generationRoot, "io"),
    hermes: path.join(generationRoot, "hermes") };
  /** @type {string|undefined} */ let id;
  /** @type {{io:string,hermes:string}|undefined} */ let pins;

  // Reopen both committed handoffs after the producer checks, on cold and warm paths alike.
  const reopen = () => {
    const checked = admitGeneration(generationRoot, id, pins, identity, readHandoff),
      { localBuildId, handoffSha256 } = checked.record;
    return { localBuildId, io: handoffResult(roots.io, handoffSha256.io, checked.io),
      hermes: handoffResult(roots.hermes, handoffSha256.hermes, checked.hermes) };
  };
  if (existing) { joinCurrentHandoffs(current, receipts, receiptHashes, reopen()); } else {
    if (generations.length >= maxExportGenerations) {
      throw new Error("Windows support export cache reached its generation bound; preserve it for inspection");
    }
    id = (dependencies.id || randomUUID)();
    if (!/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i.test(id)) {
      throw new Error("Windows support export needs a UUIDv4 local build identity");
    }
    fs.mkdirSync(generationRoot, { mode: 0o700 });
    const publish = dependencies.export || exportLocalWindowsSupport,
      result = publish(support, { localBuildId: id, roots, sourceReceipts: receipts });
    if (result.localBuildId !== id || result.io?.root !== roots.io || result.hermes?.root !== roots.hermes) {
      throw new Error("Windows support exporter returned unexpected generation roots or identity");
    }
    const after = admitCurrentSupport(support, receipts, dependencies);
    if (!isDeepStrictEqual(current.plan, after.plan)) {
      throw new Error("Original Windows support plan changed during handoff export");
    }
    pins = { io: result.io.handoffSha256, hermes: result.hermes.handoffSha256 };
    joinCurrentHandoffs(after, receipts, receiptHashes, {
      io: handoffResult(roots.io, pins.io, result.io.admitted),
      hermes: handoffResult(roots.hermes, pins.hermes, result.hermes.admitted) });
    assertSourceReceiptsUnchanged(receipts, receiptHashes, "handoff export");
    const record = { ...identity, generationKey: key, localBuildId: id, handoffSha256: pins };
    writeJsonExclusive(path.join(generationRoot, "commit.json"), record, 0o600);
  }
  const latest = admitCurrentSupport(support, receipts, dependencies), result = reopen();
  if (!isDeepStrictEqual(current.plan, latest.plan)) {
    const phase = existing ? "warm handoff admission" : "handoff commit";
    throw new Error("Original Windows support plan changed during " + phase);
  }
  joinCurrentHandoffs(latest, receipts, receiptHashes, result);
  assertSourceReceiptsUnchanged(receipts, receiptHashes, existing ? "warm export admission" : "handoff commit");
  return { ...result, generationKey: key, reused: Boolean(existing),
    retirementCandidates: retireGenerations(options.workspace, generations, key) };
}

/** Delete every admitted generation except the current one and return the deleted rows. Only the
 * current generation is read by this build, and the held Engineering build lock serializes builds
 * of one checkout. admitExportWorkspace proved each row is a direct 64-hex canonical directory; the
 * re-check here rejects a swap since then, and rmSync unlinks nested links instead of following them.
 * @param {string} workspace @param {ReturnType<typeof admitExportWorkspace>} generations @param {string} current */
function retireGenerations(workspace, generations, current) {
  const retired = generations.filter(row => row.generationKey !== current);
  for (const row of retired) {
    canonicalDirectory(path.join(workspace, row.generationKey), "Retired Windows support export generation");
    fs.rmSync(path.join(workspace, row.generationKey), { recursive: true });
  }
  return retired;
}

/** @param {Record<string,string>} receipts @param {WindowsExportIdentity["sourceReceiptHashes"]} hashes @param {string} phase */
function assertSourceReceiptsUnchanged(receipts, hashes, phase) {
  for (const name of sourceReceiptKeys) {
    const file = Reflect.get(receipts, name), expected = Reflect.get(hashes, name);
    if (typeof file !== "string" || typeof expected !== "string" || fileHash(file) !== expected) {
      throw new Error("Original source receipt changed during " + phase);
    }
  }
}

/** @param {string} root @param {string} handoffSha256 @param {any} admitted */
function handoffResult(root, handoffSha256, admitted) {
  const handoff = path.join(root, "handoff.json"), files = Object.keys(admitted.files).filter(file => file !== handoff),
    bytes = files.reduce((total, file) => total + fs.statSync(file).size, 0);
  if (files.length > 50000 || bytes > (512 << 20)) { throw new Error("Windows support handoff exceeds its public admission bounds"); }
  return { root, handoff: path.join(root, "handoff.json"), handoffSha256, files: files.length, bytes, admitted };
}

module.exports = { exportLocalWindowsSupport, exportOrAdmitLocalWindowsSupport };
