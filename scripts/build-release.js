"use strict";

const { spawnSync } = require("node:child_process");
const path = require("node:path");
const fs = require("node:fs");
const { isDeepStrictEqual } = require("node:util");
const { releaseBuildEnvironment } = require("./build-environment");
const { isPlainFile, isPlainDirectory, existingEntry, runProducerCli, checkBuild, hasExactBuildFields,
  containsBuildPath, fileHash, readBuildJsonSnapshot, readBuildText, isRecord, isSha256, sha256Text,
  absolutePath, writeJsonExclusive, verifyHashes, sameCanonicalPath } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;

const repo = path.resolve(__dirname, "..");
const version = require("../package.json").version;

/** Normalize the MOM_RELEASE_VERSION override before it can reach a command or archive path.
 * @param {NodeJS.ProcessEnv} env
 */
function releaseVersion(env) {
  const value = (env["MOM_RELEASE_VERSION"] || version).replace(/^[vV]/, "");
  if (!/^[0-9]/.test(value) || /[^0-9A-Za-z.-]/.test(value)) { throw new Error(`Invalid release version: ${value}`); }
  return value;
}

/** Produce Windows Core and every registered GPU graph from their existing source builders.
 * The generated controller descriptor refers only to this run's freshly audited outputs.
 * @param {{nativeSources: {core: string, gpu: Record<string, string>}, application: {defaultCompiler: string, tools: unknown, sdk: unknown}, [key: string]: unknown}} descriptor
 * @param {string} workspace @param {NodeJS.ProcessEnv} environment */
function buildWindowsSources(descriptor, workspace, environment) {
  if (process.platform !== "win32") { throw new Error("Automatic Windows Core production requires a Windows build host"); }
  const core = require("./build-native-windows-core"), gpu = require("./build-native-windows-gpu"), controller = require("./build-native-windows-controller");
  const { nativeApplicationGpu } = require("./build-native-application");
  const sources = descriptor.nativeSources, app = descriptor.application;
  if (!sources || !hasExactBuildFields(sources, [ "core", "gpu" ]) || !absolutePath(sources.core) ||
      !isRecord(sources.gpu) || !app ||
      !hasExactBuildFields(app, [ "defaultCompiler", "sdk", "tools" ])) { throw new Error("Invalid Windows source-build descriptor"); }
  const factories = nativeApplicationGpu(fs.readFileSync(path.join(repo, "runtime/gpu-dispatch.cpp"), "utf8"),
    { defaultCompiler: app.defaultCompiler, flags: [], links: []}).factories;
  const keys = factories.map(name => name.replace("mom_native_gpu_", "").replaceAll("_", "-"));
  if (!hasExactBuildFields(sources.gpu, keys) ||
      keys.some(key => !absolutePath(sources.gpu[key]))) { throw new Error("Windows source build requires every maintained GPU profile"); }
  const parent = path.dirname(workspace);
  ensure(absolutePath(workspace) && fs.statSync(parent, { throwIfNoEntry: false })?.isDirectory() &&
    !existingEntry(workspace),
  "Windows component workspace must be new and outside the repository");
  // Resolve the parent before checking containment so a symlink cannot redirect build outputs into the source tree.
  ensure(!containsBuildPath(fs.realpathSync(repo), path.join(fs.realpathSync(parent), path.basename(workspace))),
    "Windows component workspace must be new and outside the repository");
  /** @type {Record<string, string>} */
  const hashes = {};
  /** @param {string} file */
  const readDescriptor = file => {
    const { value, sha256 } = readBuildJsonSnapshot(file);
    hashes[file] = sha256;
    return value;
  };
  core.validateWindowsCoreDescriptor(readDescriptor(sources.core));
  for (const key of keys) {
    const selected = gpu.validateWindowsGpuConfig(readDescriptor(sources.gpu[key] || ""));
    if (selected.profile !== key) { throw new Error("Windows GPU descriptor profile differs: " + key); }
    const git = gpu.windowsGpuGit(selected, process.platform);
    if (git && !fs.statSync(git, { throwIfNoEntry: false })?.isFile()) { throw new Error("Missing Windows AdaptiveCpp Git executable: " + git); }
  }
  const rank = (/** @type {string} */ key) => key === "oneapi" ? 0 : key === "dpcpp-opencl" ? 1 : key.endsWith("hip") ? 3 : 2;
  keys.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  const coreDirectory = path.join(workspace, "core"), receiptPaths = keys.map(key => path.join(workspace, "gpu", key, "result.json"));
  const template = { ...descriptor, application: { ...app, core: path.join(coreDirectory, "cpu-core.lib"), gpuReceipts: receiptPaths }};
  Reflect.deleteProperty(template, "nativeSources");
  const config = controller.validateWindowsControllerConfig(template);
  for (const file of controller.explicitInputFiles(config)) {
    if (!fs.statSync(file, { throwIfNoEntry: false })?.isFile()) { throw new Error("Missing Windows static SDK input: " + file); }
  }
  const unchanged = () => verifyHashes(hashes, "Windows source descriptor changed: ");
  unchanged(); fs.mkdirSync(workspace); fs.mkdirSync(path.join(workspace, "gpu"));
  const builtCore = core.buildNativeWindowsCore(sources.core, coreDirectory, environment);
  if (builtCore.archive.path !== template.application.core) { throw new Error("Windows Core producer returned an unexpected archive"); }
  unchanged();
  for (const [ index, key ] of keys.entries()) {
    const output = path.dirname(receiptPaths[index] || ""), record = gpu.buildNativeWindowsGpu(sources.gpu[key] || "", output, environment);
    ensure(record.factory === "mom_native_gpu_" + key.replaceAll("-", "_") && record.profile === key && fs.existsSync(receiptPaths[index] || ""),
      "Windows GPU producer returned an unexpected graph: " + key);
    unchanged();
  }
  const generated = path.join(workspace, "controller.json"); writeJsonExclusive(generated, template);
  return { generated, generatedHash: fileHash(generated), hashes };
}

/** @param {string} output @param {string} binary @param {string} sourceHash
 * @param {{upx: string, upxSha256: string}} packing @param {unknown} value */
function bindPackingReceipt(output, binary, sourceHash, packing, value) {
  ensure(isRecord(value), "Native packing result is malformed");
  const receiptPath = path.join(output, "result.json");
  const stat = existingEntry(receiptPath);
  if (!stat || !isPlainFile(stat)) { throw new Error("Native packer did not write a regular result receipt"); }
  const { value: saved, sha256: receiptHash } = readBuildJsonSnapshot(receiptPath);
  const { source, artifact, tool, logs } = value;
  ensure(isDeepStrictEqual(saved, value) && isRecord(source) && isRecord(artifact) && isRecord(tool) && isRecord(logs),
    "Native packing result receipt differs from the packed candidate");
  ensure(source["path"] === binary && source["bytes"] === fs.statSync(binary).size && source["sha256"] === sourceHash &&
    artifact["path"] === path.join(output, path.basename(binary)) && artifact["bytes"] === fs.statSync(artifact["path"]).size &&
    isSha256(artifact["sha256"]) && fileHash(artifact["path"]) === artifact["sha256"] &&
    tool["path"] === packing.upx && tool["sha256"] === packing.upxSha256 && isSha256(value["restoredSha256"]) &&
    value["buildOnly"] === true && value["publicationQualified"] === false,
  "Native packing result receipt does not bind its source, artifact, or tool");
  const stages = [ "pack", "integrity", "restore" ];
  if (!hasExactBuildFields(logs, stages)) { throw new Error("Native packing result receipt has incomplete log evidence"); }
  for (const stage of stages) {
    const log = logs[stage], logPath = path.join(output, stage + ".log");
    ensure(isRecord(log), "Native packing result receipt has invalid log evidence: " + stage);
    const logStat = existingEntry(logPath);
    ensure(logStat && isPlainFile(logStat) && log["path"] === logPath && isSha256(log["sha256"]) && fileHash(logPath) === log["sha256"],
      "Native packing log is missing or changed: " + stage);
  }
  if (fileHash(receiptPath) !== receiptHash) { throw new Error("Native packing result receipt changed during admission"); }
  return { path: receiptPath, sha256: receiptHash };
}

/** Match both receipt formats against the build-only artifact and its producer descriptor.
 * @param {any} producer @param {{path:string, bytes:number, sha256:string}} expected
 * @param {string} configHash @param {string} [windowsTarget] */
function matchesProducerReceipt(producer, expected, configHash, windowsTarget) {
  if (!producer || typeof producer !== "object" || Array.isArray(producer) ||
      producer.buildOnly !== true || producer.publicationQualified !== false || producer.configHash !== configHash) { return false; }
  const targetMatches = windowsTarget ? producer.target === windowsTarget :
    producer.target === undefined || [ "linux", "x86_64-unknown-linux-gnu" ].includes(producer.target);
  const artifact = windowsTarget ? producer.artifact : { path: producer.binary, bytes: producer.bytes, sha256: producer.sha256 };
  return targetMatches && artifact !== null && typeof artifact === "object" && !Array.isArray(artifact) &&
    artifact.path === expected.path && artifact.bytes === expected.bytes && artifact.sha256 === expected.sha256;
}

/** @param {unknown} value @returns {value is string} */
const canonicalAbsolute = value => typeof value === "string" && value.length <= 4096 && path.isAbsolute(value) &&
  path.resolve(value) === value && !/[\0\r\n]/.test(value);

/** Keep shape and binding separate so the packer can diagnose malformed metadata before checking paths.
 * @param {any} entry @param {string} target */
function hasRawEntryShape(entry, target) {
  return isRecord(entry) && entry["version"] === 1 && entry["target"] === target && entry["buildOnly"] === true &&
    entry["publicationQualified"] === false && entry["packingReceipt"] === undefined &&
    [ "source", "artifact", "producerReceipt", "componentHashes", "recipe" ].every(key => isRecord(entry[key]));
}

/** After shape admission, bind the original paths without reopening any file on the producer host.
 * @param {any} entry */
function bindsRawProducer(entry) {
  const { source, artifact, producerReceipt: producer, componentHashes } = entry;
  return canonicalAbsolute(artifact.path) && artifact.path === source.path &&
    isSha256(artifact.sha256) && artifact.sha256 === source.sha256 &&
    Number.isSafeInteger(artifact.bytes) && artifact.bytes > 0 &&
    isSha256(producer.sha256) && canonicalAbsolute(producer.path) &&
    producer.path === path.join(path.dirname(artifact.path), "result.json") &&
    componentHashes[producer.path] === producer.sha256;
}

/** Pack an already-assembled raw candidate without reopening its SDK or invoking a builder.
 * The producer entrypoint remains immutable provenance; only its pinned raw executable and
 * transported producer receipt are consumed at their relocated paths.
 * @param {{entrypointPath:string, entrypointSha256:string, sourcePath:string, sourceSha256:string,
 *   producerReceiptPath:string, target:"linux"|"win32", output:string, upx:string, upxSha256:string}} options
 * @param {typeof spawnSync} [spawn] */
function packNativeEntrypoint(options, spawn = spawnSync) {
  const keys = [ "entrypointPath", "entrypointSha256", "sourcePath", "sourceSha256", "producerReceiptPath", "target", "output", "upx", "upxSha256" ];
  ensure(hasExactBuildFields(options, keys), "Native entrypoint packing requires an exact pinned handoff");
  const { entrypointPath, entrypointSha256, sourcePath, sourceSha256, producerReceiptPath, target, output, upx, upxSha256 } = options;
  /** @param {string} file @param {string} label @param {number} maximum */
  const regularFile = (file, label, maximum) => {
    ensure(canonicalAbsolute(file), "Native entrypoint packing requires a canonical absolute " + label);
    const stat = fs.lstatSync(file, { bigint: true }), sameReal = sameCanonicalPath(fs.realpathSync(file), file, process.platform === "win32");
    ensure(isPlainFile(stat) && stat.nlink === 1n && stat.size >= 1n && stat.size <= BigInt(maximum) && sameReal,
      "Native entrypoint packing requires a bounded, singly-linked regular " + label);
    return stat;
  };
  ensure([ "linux", "win32" ].includes(target) && [ entrypointSha256, sourceSha256, upxSha256 ].every(isSha256) &&
    [ entrypointPath, sourcePath, producerReceiptPath, output, upx ].every(canonicalAbsolute) && !fs.existsSync(output),
  "Native entrypoint packing needs matching platform pins and a fresh absolute output directory");
  ensure(path.basename(entrypointPath) === "entrypoint.json" && path.basename(sourcePath) === (target === "win32" ? "mom.exe" : "mom") &&
    path.basename(producerReceiptPath) === "result.json" && path.dirname(producerReceiptPath) === path.dirname(sourcePath),
  "Native entrypoint packing paths do not identify the expected candidate files");
  const parent = path.dirname(output), parentStat = fs.lstatSync(parent, { bigint: true }),
    sameParent = sameCanonicalPath(fs.realpathSync(parent), parent, process.platform === "win32");
  ensure(isPlainDirectory(parentStat) && sameParent,
    "Native entrypoint packing output parent must be a canonical directory");
  ensure(!containsBuildPath(path.dirname(sourcePath), output) && !containsBuildPath(path.dirname(entrypointPath), output),
    "Native entrypoint packing output must be outside the immutable handoff directories");
  regularFile(entrypointPath, "original entrypoint", 8 << 20);
  const { value: entry, sha256: entryHash } = readBuildJsonSnapshot(entrypointPath, undefined, {
    sha256: entrypointSha256, message: "Native original entrypoint differs from its external SHA-256 pin",
  });
  ensure(fileHash(entrypointPath) === entryHash, "Native original entrypoint changed during admission");
  ensure(hasRawEntryShape(entry, target) && canonicalAbsolute(entry.configFile) &&
    isSha256(entry.configHash),
  "Native original entrypoint is not a raw build-only candidate for the selected target");
  ensure(bindsRawProducer(entry), "Native original entrypoint does not bind its raw executable and producer receipt");
  ensure(entry.generatedDescriptor === undefined || (isRecord(entry.generatedDescriptor) &&
    canonicalAbsolute(entry.generatedDescriptor["path"]) && isSha256(entry.generatedDescriptor["sha256"])),
  "Native original entrypoint has an invalid generated descriptor binding");
  const sourceStat = regularFile(sourcePath, "relocated raw executable", (1 << 30) - 1), sourceHash = fileHash(sourcePath);
  ensure(sourceHash === sourceSha256 && sourceHash === entry.artifact.sha256 &&
    Number(sourceStat.size) === entry.artifact.bytes &&
    (entry.source.bytes === undefined || entry.source.bytes === Number(sourceStat.size)),
  "Native raw executable differs from its external SHA-256 pin or original entrypoint");
  const header = Buffer.alloc(4), sourceFd = fs.openSync(sourcePath, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK);
  try {
    if (fs.readSync(sourceFd, header, 0, header.length, 0) !== header.length ||
        (target === "win32" ? header.readUInt16LE() !== 0x5a4d : header.toString("hex") !== "7f454c46")) {
      throw new Error("Native raw executable format differs from its pinned target");
    }
  } finally { fs.closeSync(sourceFd); }
  if (fileHash(sourcePath) !== sourceHash) { throw new Error("Native raw executable changed during target admission"); }
  regularFile(producerReceiptPath, "transported producer receipt", 8 << 20);
  const { value: producer, sha256: producerHash } = readBuildJsonSnapshot(producerReceiptPath, undefined, {
    sha256: entry.producerReceipt.sha256, message: "Transported producer receipt differs from its entrypoint hash",
  });
  if (fileHash(producerReceiptPath) !== producerHash) { throw new Error("Transported producer receipt changed during admission"); }
  const rawArtifact = { path: entry.artifact.path, bytes: Number(sourceStat.size), sha256: sourceHash };
  ensure(matchesProducerReceipt(producer, rawArtifact, entry.generatedDescriptor?.sha256 || entry.configHash,
    target === "win32" ? "x86_64-pc-windows-msvc" : undefined) &&
    (target !== "win32" || (producer.nativeRuntime === true && producer.executed === false)),
  "Transported producer receipt does not bind the pinned raw executable, target and descriptor");
  const toolStat = regularFile(upx, "pinned UPX tool", 256 << 20);
  if (!(toolStat.mode & 0o111n) || fileHash(upx) !== upxSha256) { throw new Error("Native packing tool differs from its external SHA-256 pin or is not executable"); }

  // Artifact transport normalizes files to 0644; UPX requires an executable ELF.
  // Restore permissions only after admitting every input; the pinned bytes stay unchanged.
  if (target === "linux") { fs.chmodSync(sourcePath, 0o755); }
  const packing = { upx, upxSha256 }, packed = require("./pack-native-executable").packNativeRelease({ source: sourcePath, output, ...packing }, spawn),
    packingReceipt = bindPackingReceipt(output, sourcePath, sourceHash, packing, packed);
  ensure(fileHash(entrypointPath) === entryHash && fileHash(sourcePath) === sourceHash && fileHash(producerReceiptPath) === producerHash &&
    fileHash(upx) === upxSha256 && fileHash(packingReceipt.path) === packingReceipt.sha256,
  "Native packing inputs changed before writing the chained entrypoint");
  const componentHashes = { ...entry.componentHashes };
  if (entry.producerReceipt.path !== producerReceiptPath) { delete componentHashes[entry.producerReceipt.path]; }
  componentHashes[producerReceiptPath] = producerHash;
  const chained = { ...entry,
    source: { path: sourcePath, bytes: Number(sourceStat.size), sha256: sourceHash }, artifact: packed.artifact,
    sourceEntrypoint: { path: entrypointPath, sha256: entryHash }, producerReceipt: { path: producerReceiptPath, sha256: producerHash },
    componentHashes, packingReceipt, buildOnly: true, publicationQualified: false };
  // Distribution notices are supplied and re-admitted later, independently of this build handoff.
  Reflect.deleteProperty(chained, "notices"); Reflect.deleteProperty(chained, "noticeAssembly");
  const chainedPath = path.join(output, "entrypoint.json");
  writeJsonExclusive(chainedPath, chained, 0o600);
  return { entrypoint: chainedPath, entryHash: fileHash(chainedPath), source: chained.source, artifact: packed.artifact, packingReceipt };
}

/** Optional reviewed distribution data, not an application dependency or a claim of
 * license completeness. Check before compilation and preserve the exact selected bytes.
 * @param {unknown} value */
function noticeInput(value) {
  if (value === undefined) { return undefined; }
  const selected = /** @type {{path?: unknown, sha256?: unknown, receipt?: unknown} | null} */ (value);
  const keys = [ "path", "sha256" ], assembled = hasExactBuildFields(selected, [ ...keys, "receipt" ]);
  if (!selected || (!assembled && !hasExactBuildFields(selected, keys)) ||
      !absolutePath(selected.path) || !isSha256(selected.sha256)) { throw new Error("Invalid native distribution notice input"); }
  let assembly;
  if (assembled) {
    const receipt = /** @type {{path?: unknown, sha256?: unknown} | null} */ (selected.receipt);
    ensure(receipt && hasExactBuildFields(receipt, [ "path", "sha256" ]) &&
      typeof receipt.path === "string" && path.isAbsolute(receipt.path) && isSha256(receipt.sha256),
    "Invalid native distribution notice assembly receipt");
    const admitted = require("./prepare-native-notices").readNativeNoticeReceipt(receipt.path, receipt.sha256);
    assembly = { receiptPath: admitted.receiptPath, receiptSha256: admitted.receiptSha256, fingerprint: admitted.fingerprint, notice: admitted.notice };
    ensure(assembly.notice.path === selected.path && assembly.notice.sha256 === selected.sha256,
      "Native notice assembly receipt does not bind the selected notice body");
  }
  const stat = fs.lstatSync(selected.path);
  if (!isPlainFile(stat) || stat.size < 1 || stat.size > (8 << 20)) { throw new Error("Native notices must be bounded, nonempty regular text"); }
  // Bounded reading rejects growth; hashing the UTF-8 round trip also rejects invalid encoding.
  const data = Buffer.from(readBuildText(selected.path));
  ensure(data.length === stat.size && !data.includes(0) && sha256Text(data) === selected.sha256 &&
    fileHash(selected.path) === selected.sha256 && (!assembly || assembly.notice.bytes === data.length),
  "Native notice bytes or hash differ from the selected UTF-8 source");
  return { path: selected.path, sha256: selected.sha256, data, ...(assembly ? { assembly } : {}) };
}

/** Re-admit selected notice inputs at build boundaries; the body-only legacy form remains valid.
 * @param {unknown} value @param {ReturnType<typeof noticeInput>} original */
function verifyNoticeInput(value, original) {
  const current = noticeInput(value);
  if (!isDeepStrictEqual(current, original)) { throw new Error("Native notice receipt or body changed during the build"); }
}

/** Reuse the original source builders, optionally compacting their unchanged executable.
 * SDK selection remains explicit until native SDK production and runtime parity qualify.
 * Unpacked build evidence stays in a new sibling, never overwritten or shipped as libraries.
 * @param {string} configFile @param {string} output
 * @param {{upx: string, upxSha256: string} | undefined} [packing]
 * @param {NodeJS.ProcessEnv} [environment] */
function buildNativeArtifact(configFile, output, packing, environment = process.env) {
  const { sourceInputs, verifySourceInputs } = require("./build-source-inputs");
  if (![ configFile, output ].every(absolutePath) || fs.existsSync(output)) { throw new Error("Select an absolute native SDK and new output directory"); }
  const env = { ...releaseBuildEnvironment(environment), MOM_AOT_BUILD_ONLY: "1" };
  const unpacked = packing === undefined ? output : output + ".unpacked";
  if (packing !== undefined && (!hasExactBuildFields(packing, [ "upx", "upxSha256" ]) || !absolutePath(packing.upx) || !/^[0-9a-f]{64}$/.test(packing.upxSha256) ||
      fileHash(packing.upx) !== packing.upxSha256 || fs.existsSync(unpacked))) { throw new Error("Native packing needs a pinned tool and a new unpacked build directory"); }
  let recipe = sourceInputs(repo, [], [ "scripts/build-release.js", "scripts/build-environment.js" ]);
  const { value: descriptor, sha256: configHash } = readBuildJsonSnapshot(configFile);
  if (fileHash(configFile) !== configHash) { throw new Error("Native release descriptor changed during admission"); }
  if (!descriptor || typeof descriptor !== "object" || Array.isArray(descriptor) || descriptor.version !== 1) { throw new Error("Invalid native release SDK descriptor"); }
  const selectedNotices = noticeInput(descriptor.notices);
  const windows = Object.hasOwn(descriptor, "windowsSdk");
  // Presence only: the Windows controller (and buildWindowsSources for nativeSources) validates the
  // application's Core and per-profile GPU inputs. Without it the controller would link no miner graphs.
  if (windows && !descriptor.application) { throw new Error("Windows native releases require an application descriptor for the Core and all GPU graphs"); }
  if (windows && descriptor.outputName !== undefined && descriptor.outputName !== "mom.exe") { throw new Error("Windows native release output must be mom.exe"); }
  if (!windows && descriptor.nativeSources !== undefined) { throw new Error("Windows source descriptors cannot select a Linux build"); }
  if (windows && descriptor.nativeSources !== undefined) {
    recipe = sourceInputs(repo, [], [ "scripts/build-release.js", "scripts/build-environment.js", "scripts/build-native-windows-core.js",
      "scripts/build-native-windows-gpu.js", "scripts/build-native-windows-controller.js", "scripts/build-native-application.js" ]);
  }
  // Load only the requested source builder after descriptor admission.
  let binary, generatedDescriptor = /** @type {{path: string, sha256: string} | undefined} */ (undefined);
  let componentHashes = /** @type {Record<string, string>} */ ({});
  if (windows) {
    const sourceBuild = descriptor.nativeSources === undefined ? null : buildWindowsSources(descriptor, unpacked + ".components", env);
    if (sourceBuild) { componentHashes = sourceBuild.hashes; generatedDescriptor = { path: sourceBuild.generated, sha256: sourceBuild.generatedHash }; }
    const built = require("./build-native-windows-controller").buildNativeWindowsController(sourceBuild?.generated || configFile, unpacked, env);
    if (!built.application || built.executed !== false || built.buildOnly !== true) { throw new Error("Windows native release did not build the full application"); }
    binary = built.artifact.path;
  } else { binary = require("./build-native-release").buildNativeRelease(configFile, unpacked, env).binary; }
  if (binary !== path.join(unpacked, windows ? "mom.exe" : "mom")) { throw new Error("Native source builder did not return its expected executable"); }
  if (generatedDescriptor && fileHash(generatedDescriptor.path) !== generatedDescriptor.sha256) { throw new Error("Generated Windows controller descriptor changed during compilation"); }
  if (fileHash(configFile) !== configHash) { throw new Error("Native release descriptor changed during compilation"); }
  verifyNoticeInput(descriptor.notices, selectedNotices);
  verifySourceInputs(recipe, sourceInputs(repo, [], Object.keys(recipe.graph)), "Native release entrypoint");
  const sourceHash = fileHash(binary);
  const producerReceiptPath = path.join(unpacked, "result.json");
  if (!fs.existsSync(producerReceiptPath)) { throw new Error("Native source builder did not write its build receipt"); }
  const { value: producer, sha256: producerReceiptHash } = readBuildJsonSnapshot(producerReceiptPath);
  const artifact = { path: binary, bytes: fs.statSync(binary).size, sha256: sourceHash };
  ensure(matchesProducerReceipt(producer, artifact, generatedDescriptor?.sha256 || configHash,
    windows ? descriptor.target || "x86_64-pc-windows-msvc" : undefined),
  "Native producer receipt does not match the build-only executable and target");
  const producerReceipt = { path: producerReceiptPath, sha256: producerReceiptHash };
  componentHashes[producerReceiptPath] = producerReceiptHash;
  if (fileHash(producerReceipt.path) !== producerReceipt.sha256) { throw new Error("Native producer receipt changed before packing"); }
  const result = packing ? require("./pack-native-executable").packNativeRelease({ source: binary, output,
    ...packing }) :
    { artifact, buildOnly: true, publicationQualified: false };
  if (fileHash(producerReceipt.path) !== producerReceipt.sha256) { throw new Error("Native producer receipt changed during packing"); }
  if (fileHash(configFile) !== configHash) { throw new Error("Native release descriptor changed during packing"); }
  if (generatedDescriptor && fileHash(generatedDescriptor.path) !== generatedDescriptor.sha256) { throw new Error("Generated Windows controller descriptor changed during packing"); }
  verifyNoticeInput(descriptor.notices, selectedNotices);
  verifyHashes(componentHashes, "Windows source descriptor changed: ");
  verifySourceInputs(recipe, sourceInputs(repo, [], Object.keys(recipe.graph)), "Native release entrypoint");
  ensure(fileHash(binary) === sourceHash && (!("source" in result) || result.source.sha256 === sourceHash) &&
    result.artifact.path === path.join(output, windows ? "mom.exe" : "mom") && fileHash(result.artifact.path) === result.artifact.sha256,
  "Native release artifact chain changed during packing");
  const packingReceipt = packing ? bindPackingReceipt(output, binary, sourceHash, packing, result) : undefined;
  let notices;
  if (selectedNotices) {
    verifyNoticeInput(descriptor.notices, selectedNotices);
    const file = path.join(output, "THIRD-PARTY-NOTICES.txt");
    fs.writeFileSync(file, selectedNotices.data, { flag: "wx" });
    if (fileHash(file) !== selectedNotices.sha256 || fileHash(selectedNotices.path) !== selectedNotices.sha256) { throw new Error("Native notice input changed during distribution staging"); }
    notices = { path: file, sha256: selectedNotices.sha256, bytes: selectedNotices.data.length };
  }
  writeJsonExclusive(path.join(output, "entrypoint.json"), { version: 1, configFile, configHash,
    target: windows ? "win32" : "linux", source: { path: binary, sha256: sourceHash }, artifact: result.artifact,
    recipe, componentHashes, generatedDescriptor, producerReceipt, ...(packingReceipt ? { packingReceipt } : {}),
    ...(notices ? { notices } : {}), ...(selectedNotices?.assembly ? { noticeAssembly: selectedNotices.assembly } : {}),
    buildOnly: true, publicationQualified: false });
  return result;
}

/** A configured native SDK makes the normal npm command use the same source build as
 * --native. Partial settings must not silently fall through to the old Node archive path.
 * Explicit CLI selection wins, so an installed default cannot redirect a deliberate build.
 * @param {string[]} args @param {NodeJS.ProcessEnv} env */
function nativeReleaseArguments(args, env) {
  if (args[0] === "--native" || ![ "MOM_NATIVE_SDK", "MOM_NATIVE_OUTPUT", "MOM_NATIVE_UPX", "MOM_NATIVE_UPX_SHA256" ].some(key => env[key] !== undefined)) { return args; }
  const sdk = env["MOM_NATIVE_SDK"], output = env["MOM_NATIVE_OUTPUT"], upx = env["MOM_NATIVE_UPX"], sha = env["MOM_NATIVE_UPX_SHA256"];
  ensure(!args.length && sdk && output && ((upx === undefined && sha === undefined) || (upx && sha)),
    "Native release settings require MOM_NATIVE_SDK and MOM_NATIVE_OUTPUT, with both MOM_NATIVE_UPX and MOM_NATIVE_UPX_SHA256 for packing; do not mix archive flags");
  return [ "--native", sdk, output, ...(upx && sha ? [ "--pack", upx, sha ] : []) ];
}

// The default command calls shared helpers which import this module's build APIs.
// Publish them before dispatch, including when this file is the process entrypoint.
module.exports = { buildNativeArtifact, packNativeEntrypoint, matchesProducerReceipt,
  canonicalAbsolute, hasRawEntryShape, bindsRawProducer, nativeReleaseArguments, releaseBuildEnvironment,
  releaseVersion, noticeInput };

runProducerCli(require.main === module, "Native release build failed", (argv) => {
  const args = nativeReleaseArguments(argv, process.env);
  if (args.length === 0) {
    process.exitCode = require("./build-local-native-command").launchLocalNativeRelease();
  } else if (args[0] === "--native") {
    ensure([ 3, 6 ].includes(args.length) && args[1] && args[2] && (args.length !== 6 || (args[3] === "--pack" && args[4] && args[5])),
      "Usage: npm run build:release -- --native /absolute/sdk.json /new/absolute/output [--pack /pinned/upx <sha256>]");
    const result = buildNativeArtifact(args[1], args[2], args.length === 6 ? { upx: args[4] || "", upxSha256: args[5] || "" } : undefined);
    console.log("[native] Built " + result.artifact.path + "; NOT executed or publication-qualified.");
  } else { throw new Error("Usage: npm run build:release [-- --native /absolute/sdk.json /new/output]. Engineering Mode remains npm run dev."); }
});
