"use strict";

// Select only the pinned Windows CUDA Runtime library and its package license. This is neither a
// complete CUDA SDK nor a redistribution qualification.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { isDeepStrictEqual } = require("node:util");
const { isPlainFile, commandSucceeded, isPlainDirectory, runPositionalCli, checkBuild, hasExactBuildFields, fileHash,
  readBuildJson, readBuildJsonSnapshot, sourceInputs, isSha256, hasControlChar, sha256Text, writeJsonExclusive,
  regularFileSnapshot, verifyFileSnapshot, freezeDirectoryTree, hasBuildDirectoryEntries, freezeTree, writableMode,
  resolvedPath: absolute, sameIdentity: sameSnapshot, boundedInteger, archiveTools, archiveDestination,
  verifyHashes } = require("./build-source-inputs");

const repo = path.resolve(__dirname, ".."), catalogFile = path.join(repo, "runtime/windows-cudart.json");
const catalog = /** @type {CudartCatalog} */ (require("../runtime/windows-cudart.json"));


freezeTree(catalog);
const outputFiles = Object.freeze({ "runtime/cudart_static.lib": catalog.cudartStatic, "licenses/cuda-cudart/LICENSE": catalog.license });
const archiveMaximumBytes = 4 << 20, memberMaximumBytes = 4 << 20, listingMaximumBytes = 2 << 20, commandTimeoutMs = 30000;
const recipeNames = [ "scripts/prepare-native-cudart-windows.js", "runtime/windows-cudart.json", "scripts/build-source-inputs.js" ];
/** @typedef {{member:string,output:string,bytes:number,sha256:string}} CudartMember */
/** @typedef {{version:number,target:string,vendor:string,releaseLabel:string,vendorVersion:string,manifestUrl:string,
 * license:{name:string,manifestPath:string,member:string,output:string,bytes:number,sha256:string},
 * archive:{fileName:string,url:string,origin:string,bytes:number,sha256:string},
 * cudartStatic:{member:string,output:string,bytes:number,sha256:string}}} CudartCatalog */
/** @typedef {ReturnType<typeof memberEvidence>} CudartOutput */
/** @typedef {ReturnType<typeof prepareWindowsCudart>} CudartReceipt */
/** @typedef {{receipt:CudartReceipt,receiptFile:string,receiptSha256:string,cudartStatic:string,license:string,files:Record<string,string>}} CudartInputs */

const receiptFields = Object.freeze({ version: 1, target: "windows-cudart", status: "PASS", networked: false,
  buildOnly: true, compiled: false, vendorPrebuilt: true, publicationQualified: false, redistributionQualified: false });

/** Regenerate every member's evidence from the catalog at both ends of the handoff. @param {CudartMember} row */
function memberEvidence(row) {
  return { kind: /** @type {const} */ ("file"), bytes: row.bytes, sha256: row.sha256, source: { archiveSha256: catalog.archive.sha256, member: row.member }};
}

/** @param {string} archivePath */
function archiveEvidence(archivePath) {
  const { url, sha256, bytes } = catalog.archive;
  return { archivePath, url, sha256, bytes, manifestUrl: catalog.manifestUrl };
}

/** Producer paths are provenance strings; a Windows consumer must not resolve Linux producer paths. @param {unknown} value */
function provenancePath(value) { return typeof value === "string" && value.length > 0 && value.length <= 4096 && !hasControlChar(value); }

/** The distro-owned unzip binary is installed as a zip/unzip hardlink pair. */
function trustedUnzipSnapshot() {
  const file = "/usr/bin/unzip", stat = fs.lstatSync(file, { bigint: true });
  checkBuild(isPlainFile(stat) && stat.nlink >= 1n && stat.nlink <= 2n && stat.size >= 1n &&
    stat.size <= BigInt(128 << 20) && fs.realpathSync(file) === file,
  "Windows CUDA Runtime unzip tool must be a bounded canonical regular file with an allowed link count: " + file);
  return stat;
}

function newDestination(/** @type {string} */ output) {
  if (!absolute(output)) { throw new Error("Windows CUDA Runtime output needs a new canonical absolute directory"); }
  return archiveDestination(output, output, "Windows CUDA Runtime");
}

/** Read the repo-owned lock afresh, validate all semantic pins, and avoid a checkout-EOL hash dependency. */
function windowsCudartCatalog() {
  const snapshot = regularFileSnapshot(catalogFile, "Windows CUDA Runtime catalog", 64 << 10), disk = readBuildJson(catalogFile),
    archiveRoot = "cuda_cudart-windows-x86_64-" + catalog.vendorVersion + "-archive";
  verifyFileSnapshot(snapshot, "Windows CUDA Runtime catalog", 64 << 10);
  if (!isDeepStrictEqual(disk, catalog) || !hasExactBuildFields(catalog,
    [ "version", "target", "vendor", "releaseLabel", "vendorVersion", "manifestUrl", "license", "archive", "cudartStatic" ]) ||
      catalog.version !== 1 || catalog.target !== "windows-cudart" || catalog.vendor !== "NVIDIA" || catalog.releaseLabel !== "12.9.2" ||
      catalog.vendorVersion !== "12.9.79" || catalog.manifestUrl !== "https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.2.json" ||
      !hasExactBuildFields(catalog.archive, [ "fileName", "url", "origin", "bytes", "sha256" ]) || catalog.archive.fileName !== archiveRoot + ".zip" ||
      catalog.archive.url !== "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/" + catalog.archive.fileName ||
      catalog.archive.origin !== "https://developer.download.nvidia.com" ||
      !boundedInteger(catalog.archive.bytes, 1, archiveMaximumBytes) || !isSha256(catalog.archive.sha256) ||
      !hasExactBuildFields(catalog.license, [ "name", "manifestPath", "member", "output", "bytes", "sha256" ]) || catalog.license.name !== "CUDA Toolkit" ||
      catalog.license.manifestPath !== "cuda_cudart/LICENSE.txt" || catalog.license.member !== archiveRoot + "/LICENSE" ||
      catalog.license.output !== "licenses/cuda-cudart/LICENSE" ||
      !boundedInteger(catalog.license.bytes, 1, memberMaximumBytes) || !isSha256(catalog.license.sha256) ||
      !hasExactBuildFields(catalog.cudartStatic, [ "member", "output", "bytes", "sha256" ]) ||
      catalog.cudartStatic.member !== archiveRoot + "/lib/x64/cudart_static.lib" || catalog.cudartStatic.output !== "runtime/cudart_static.lib" ||
      !boundedInteger(catalog.cudartStatic.bytes, 1, memberMaximumBytes) ||
      !isSha256(catalog.cudartStatic.sha256)) { throw new Error("Pinned Windows CUDA Runtime catalog is invalid"); }
  return catalog;
}

/** @returns {ReturnType<typeof sourceInputs>} */
function cudartRecipe() { return sourceInputs(repo, [], recipeNames); }

const { capture, identity } = archiveTools("Windows CUDA Runtime", () =>
  ({ ...process.env, LC_ALL: "C", LANG: "C", UNZIPOPT: "", UNZIP_OPTS: "", ZIPINFOOPT: "" }),
commandTimeoutMs, listingMaximumBytes);

/** This is a build-time system utility. Receipts record its provenance; consumers never execute it.
 * trustedUnzipSnapshot already bounds the size and rejects aliases. */
function findUnzip() {
  const file = "/usr/bin/unzip";
  trustedUnzipSnapshot();
  fs.accessSync(file, fs.constants.X_OK); return file;
}

function toolIdentity(/** @type {string} */ tool) {
  const stat = trustedUnzipSnapshot();
  if (tool !== "/usr/bin/unzip" || (stat.mode & 0o111n) === 0n) { throw new Error("Windows CUDA Runtime extractor is not executable"); }
  return identity(tool, "unzip", "extractor");
}

/** Only literal fixed members are passed to unzip -p; no archive path is ever materialized. @param {string} tool @param {string} archive @param {CudartMember[]} rows */
function stagePinnedZipMembers(tool, archive, rows) {
  const validPath = (/** @type {unknown} */ name) => typeof name === "string" &&
    /^[A-Za-z0-9][A-Za-z0-9._+-]*(?:\/[A-Za-z0-9][A-Za-z0-9._+-]*)+$/.test(name) &&
    !name.split("/").some(part => part === "." || part === "..");
  checkBuild(Array.isArray(rows) && rows.length === 2 && rows.every(row => row && validPath(row.member) && validPath(row.output) &&
    boundedInteger(row.bytes, 1, memberMaximumBytes) && isSha256(row.sha256)) &&
    new Set(rows.map(row => row.member)).size === rows.length && new Set(rows.map(row => row.output)).size === rows.length,
  "Windows CUDA Runtime staging requires exactly two unique pinned members");
  const names = capture(tool, [ "-Z1", archive ], "ZIP member listing").split(/\r?\n/).filter(Boolean);
  checkBuild(names.length && names.length <= 4096 && !names.some(name => name.length > 1024 || /[\0\r\n]/.test(name)),
    "Windows CUDA Runtime ZIP listing is invalid or excessive");
  /** @type {Record<string,{bytes:number,sha256:string}>} */ const staged = {};
  for (const row of rows) {
    if (names.filter(name => name === row.member).length !== 1) { throw new Error("Pinned Windows CUDA Runtime ZIP member is missing or duplicated: " + row.member); }
    const result = spawnSync(tool, [ "-p", archive, row.member ], { encoding: null, timeout: commandTimeoutMs, maxBuffer: row.bytes + 1,
      env: { ...process.env, UNZIPOPT: "", UNZIP_OPTS: "", ZIPINFOOPT: "" }});
    if (!commandSucceeded(result) || !Buffer.isBuffer(result.stdout) || result.stdout.length !== row.bytes ||
        sha256Text(result.stdout) !== row.sha256) {
      throw new Error("Windows CUDA Runtime ZIP member differs from its bounded pin: " + row.member);
    }
    staged[row.output] = { bytes: result.stdout.length, sha256: row.sha256 };
    Object.defineProperty(staged[row.output], "data", { value: result.stdout, enumerable: false });
  }
  return staged;
}

/** @param {string} archivePath @param {string} output */
function prepareWindowsCudart(archivePath, output) {
  const selected = windowsCudartCatalog();
  if (process.platform !== "linux" || process.env["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Windows CUDA Runtime preparation requires Linux and MOM_AOT_BUILD_ONLY=1"); }
  if (!absolute(archivePath) || archivePath === repo || archivePath.startsWith(repo + path.sep)) { throw new Error("Windows CUDA Runtime archive must be canonical and outside the repository"); }
  const destination = newDestination(output), archiveBefore = regularFileSnapshot(archivePath, "Windows CUDA Runtime input archive", archiveMaximumBytes);
  if (archiveBefore.size !== selected.archive.bytes || archiveBefore.sha256 !== selected.archive.sha256) { throw new Error("Windows CUDA Runtime archive differs from its official pin"); }
  const tool = findUnzip(), toolBefore = trustedUnzipSnapshot(), toolInfo = toolIdentity(tool),
    recipe = cudartRecipe(), recipeSha256 = sha256Text(JSON.stringify(recipe)), producerSha256 = fileHash(__filename),
    rows = /** @type {CudartMember[]} */ ([ selected.cudartStatic, selected.license ]);
  if (fileHash(tool) !== toolInfo.sha256) { throw new Error("Windows CUDA Runtime extractor changed while identifying it"); }
  const staged = stagePinnedZipMembers(tool, archivePath, rows);
  fs.mkdirSync(destination, { mode: 0o700 });
  for (const row of rows) {
    const target = path.join(destination, ...row.output.split("/")); fs.mkdirSync(path.dirname(target), { recursive: true, mode: 0o700 });
    const data = Reflect.get(staged[row.output] || {}, "data");
    if (!Buffer.isBuffer(data) || fileHash(archivePath) !== selected.archive.sha256) { throw new Error("Windows CUDA Runtime source changed before promotion"); }
    fs.writeFileSync(target, data, { flag: "wx", mode: 0o600 });
  }
  const files = Object.fromEntries(rows.map(row => [ row.output, memberEvidence(row) ]));
  const receipt = { ...receiptFields, producerSha256, recipe: { sha256: recipeSha256, files: recipe.graph },
    tool: toolInfo, source: archiveEvidence(archivePath), output: destination, files };
  const receiptFile = path.join(destination, "sdk.json");
  writeJsonExclusive(receiptFile, receipt, 0o600);
  freezeDirectoryTree(destination);
  const toolAfter = trustedUnzipSnapshot();
  verifyFileSnapshot(archiveBefore, "Windows CUDA Runtime input archive", archiveMaximumBytes);
  checkBuild(sameSnapshot(toolBefore, toolAfter) && fileHash(tool) === toolInfo.sha256 && fileHash(__filename) === producerSha256 && isDeepStrictEqual(cudartRecipe(), recipe),
    "Windows CUDA Runtime source, extractor or recipe changed during preparation");
  return receipt;
}

/** @param {string} directory @returns {CudartReceipt} */
function admitWindowsCudart(directory) {
  windowsCudartCatalog();
  if (!absolute(directory) || directory === repo || directory.startsWith(repo + path.sep)) { throw new Error("Windows CUDA Runtime admission needs a canonical restored root"); }
  const rootStat = fs.lstatSync(directory);
  checkBuild(isPlainDirectory(rootStat) && fs.realpathSync(directory) === directory &&
    !writableMode(rootStat) && hasBuildDirectoryEntries(directory, [ "licenses", "runtime", "sdk.json" ]),
  "Windows CUDA Runtime output has an invalid or writable top-level layout");
  /** @type {Array<[string,import("node:fs").Stats]>} */ const directories = [[ directory, rootStat ]];
  const selectedDirectories = /** @type {Array<[string,string[]]>} */ ([
    [ "licenses", [ "cuda-cudart" ]], [ "licenses/cuda-cudart", [ "LICENSE" ]], [ "runtime", [ "cudart_static.lib" ]],
  ]);
  for (const [ relative, children ] of selectedDirectories) {
    const file = path.join(directory, ...relative.split("/")), stat = fs.lstatSync(file);
    checkBuild(isPlainDirectory(stat) && !writableMode(stat) && hasBuildDirectoryEntries(file, children),
      "Windows CUDA Runtime output has an invalid directory: " + relative);
    directories.push([ file, stat ]);
  }
  const receiptFile = path.join(directory, "sdk.json"), receiptSnap = regularFileSnapshot(receiptFile, "Windows CUDA Runtime receipt", 1 << 20),
    { sha256: receiptSha256, value: parsed } = readBuildJsonSnapshot(receiptFile, 1 << 20), receipt = /** @type {CudartReceipt} */ (parsed);
  const { producerSha256, output, recipe, source, tool, files } = receipt || {};
  checkBuild(!writableMode(receiptSnap.stat) && isSha256(producerSha256) && provenancePath(output) &&
    hasExactBuildFields(recipe, [ "sha256", "files" ]) && isSha256(recipe.sha256) &&
    hasExactBuildFields(recipe.files, recipeNames) && Object.values(recipe.files).every(isSha256) &&
    provenancePath(source?.archivePath) && hasExactBuildFields(tool, [ "path", "sha256", "version" ]) &&
    provenancePath(tool.path) && isSha256(tool.sha256) && provenancePath(tool.version) &&
    hasExactBuildFields(files, Object.keys(outputFiles)) &&
    isDeepStrictEqual(receipt, { ...receiptFields, producerSha256, recipe, tool, source: archiveEvidence(source.archivePath), output, files }),
  "Windows CUDA Runtime receipt is stale, malformed or incomplete");
  /** @type {ReturnType<typeof regularFileSnapshot>[]} */ const outputs = [];
  for (const [ relative, expected ] of Object.entries(outputFiles)) {
    const file = path.join(directory, ...relative.split("/")), saved = receipt.files[relative],
      actual = regularFileSnapshot(file, "Windows CUDA Runtime member", memberMaximumBytes);
    checkBuild(isDeepStrictEqual(saved, memberEvidence(expected)) &&
      actual.size === expected.bytes && actual.sha256 === expected.sha256 && !writableMode(actual.stat),
    "Windows CUDA Runtime output differs from its pinned member: " + relative);
    outputs.push(actual);
  }
  const catalogSnap = regularFileSnapshot(catalogFile, "Windows CUDA Runtime catalog", 64 << 10);
  checkBuild(receiptSnap.sha256 === receiptSha256, "Windows CUDA Runtime restored inputs changed during admission");
  verifyFileSnapshot(receiptSnap, "Windows CUDA Runtime receipt", 1 << 20);
  verifyFileSnapshot(catalogSnap, "Windows CUDA Runtime catalog", 64 << 10);
  for (const snap of outputs) { verifyFileSnapshot(snap, "Windows CUDA Runtime member", memberMaximumBytes); }
  if (directories.some(([ directoryPath, before ]) => {
    const after = fs.lstatSync(directoryPath);
    return before.dev !== after.dev || before.ino !== after.ino || before.nlink !== after.nlink ||
      before.mode !== after.mode || before.mtimeMs !== after.mtimeMs || before.ctimeMs !== after.ctimeMs;
  })) { throw new Error("Windows CUDA Runtime restored inputs changed during admission"); }
  return receipt;
}

/** @param {string} output @returns {CudartInputs} */
function windowsCudartInputs(output) {
  const directory = path.resolve(output), receiptFile = path.join(directory, "sdk.json"), receipt = admitWindowsCudart(directory),
    receiptSha256 = fileHash(receiptFile), files = /** @type {Record<string,string>} */ ({ [receiptFile]: receiptSha256,
      [path.join(directory, "runtime/cudart_static.lib")]: catalog.cudartStatic.sha256,
      [path.join(directory, "licenses/cuda-cudart/LICENSE")]: catalog.license.sha256,
      [catalogFile]: fileHash(catalogFile) });
  verifyHashes(files, "Windows CUDA Runtime input changed after admission: ");
  return { receipt, receiptFile, receiptSha256, cudartStatic: path.join(directory, "runtime/cudart_static.lib"),
    license: path.join(directory, "licenses/cuda-cudart/LICENSE"), files };
}

runPositionalCli(require.main === module, 2, "Usage: prepare-native-cudart-windows.js /pinned/cuda_cudart-12.9.79.zip /new/cudart-output",
  "Windows CUDA Runtime preparation failed",
  (archive, output) => {
    const receipt = prepareWindowsCudart(archive, output);
    console.log(`[native-sdk] Prepared only pinned CUDA Runtime ${catalog.vendorVersion} library and license at ${receipt.output}; no full SDK, compilation, or publication qualification.`);
  });

module.exports = { prepareWindowsCudart, admitWindowsCudart, windowsCudartInputs, windowsCudartCatalog, cudartRecipe, stagePinnedZipMembers, trustedUnzipSnapshot };
