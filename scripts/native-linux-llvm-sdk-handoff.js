"use strict";

// Relocatable installed-SDK transport. The producer performs full LLVM admission while its
// original source/build/cache closure is mounted; consumers validate this separately pinned
// installed prefix and receipt chain without dereferencing those historical absolute paths.
const fs = require("node:fs"), path = require("node:path"),
  { isDeepStrictEqual } = require("node:util");
const { checkBuild, stableBuildHash, relativeMember, hasControlChar: hasControl, hasExactBuildFields,
  buildPathsOverlap, containsBuildPath, sourceInputs, verifySourceInputs, sameIdentity, parseHandoffJson,
  boundedInteger, boundedArray } = require("./build-source-inputs");
const { archiveName, archiveSha256, linkedLlvmReceipts } = require("./native-llvm-sdk"),
  llvmBuilder = require("./build-native-llvm-sdk"),
  { availableDiskBytes, canonicalDirectory } = require("./native-ci-tar");

const repo = path.resolve(__dirname, ".."), format = "mom-linux-llvm-sdk-handoff-v1",
  role = "linux-llvm21-installed-sdk", receiptNames = [ "result.json", "configured.json", "install.json", "build-complete.json" ],
  recipeFiles = [ "scripts/native-linux-llvm-sdk-handoff.js", "scripts/build-native-llvm-sdk.js", "scripts/native-llvm-sdk.js",
    "scripts/native-audit.js", "scripts/build-source-inputs.js", "scripts/native-ci-tar.js" ],
  maxFiles = 10000, maxDepth = 32, maxMemberBytes = 512 << 20, maxSdkBytes = 2 * 1024 ** 3,
  maxReceiptBytes = 8 << 20, maxManifestBytes = 16 << 20, reserveBytes = 2 * 1024 ** 3;
/** @typedef {fs.BigIntStats} FsIdentity */

/** @param {unknown} name @returns {name is string} */
function safeRelative(name) { return relativeMember(name, 2048) && !hasControl(name); }

function stableRegular(/** @type {string} */ file, /** @type {number} */ maximum, /** @type {string} */ label) {
  const beforePath = fs.lstatSync(file, { bigint: true }), mode = Number(beforePath.mode & 0o7777n);
  checkBuild(beforePath.isFile() && !beforePath.isSymbolicLink() && beforePath.nlink === 1n &&
    beforePath.size <= BigInt(maximum) && (mode & 0o7022) === 0 && fs.realpathSync(file) === file,
  label + " must be a bounded canonical singly-linked regular file");
  const sha256 = stableBuildHash(file, beforePath, label + " changed while hashing", { label });
  if (fs.realpathSync(file) !== file) { throw new Error(label + " changed while hashing"); }
  return { bytes: Number(beforePath.size), sha256, mode, identity: beforePath };
}

function stableJson(/** @type {string} */ file, /** @type {number} */ maximum, /** @type {string} */ label) {
  const pin = stableRegular(file, maximum, label);
  return { value: parseHandoffJson(file, pin, label), pin };
}

function stableSymlink(/** @type {string} */ root, /** @type {string} */ file, /** @type {string} */ label) {
  const before = fs.lstatSync(file, { bigint: true }), target = fs.readlinkSync(file), resolved = path.resolve(path.dirname(file), target);
  if (!before.isSymbolicLink() || before.nlink !== 1n || !target || hasControl(target) || path.isAbsolute(target) ||
      !containsBuildPath(root, resolved) || !fs.existsSync(resolved) || !containsBuildPath(root, fs.realpathSync(file))) {
    throw new Error(label + " must resolve to an existing path inside the installed SDK");
  }
  return { target, identity: before };
}

/** @param {string} root @param {string} file @param {string} target @param {FsIdentity} identity @param {string} label */
function sameSymlink(root, file, target, identity, label) {
  const stat = fs.lstatSync(file, { bigint: true });
  if (!stat.isSymbolicLink() || !sameIdentity(stat, identity) || fs.readlinkSync(file) !== target ||
      !containsBuildPath(root, path.resolve(path.dirname(file), target)) || !containsBuildPath(root, fs.realpathSync(file))) {
    throw new Error(label + " changed during handoff production");
  }
}

function sameRegular(/** @type {string} */ file, /** @type {FsIdentity} */ identity, /** @type {string} */ label) {
  const stat = fs.lstatSync(file, { bigint: true });
  checkBuild(stat.isFile() && !stat.isSymbolicLink() && sameIdentity(stat, identity) && fs.realpathSync(file) === file,
    label + " changed during handoff production");
}

/** Visit only canonical directories. Alias validation and file contents belong to each inventory.
 * @template {{path: string}} T @param {string} root @param {"handoff" | "bundle"} kind @param {number} entryLimit
 * @param {(file: string, member: string, type: "file" | "symlink", count: number) => T} record */
function inventoryTree(root, kind, entryLimit, record) {
  const files = /** @type {T[]} */ ([]), directories = /** @type {string[]} */ ([]), label = "Linux LLVM SDK " + kind;
  let entries = 0;
  /** @param {string} directory @param {string} relative @param {number} depth */
  const visit = (directory, relative, depth) => {
    if (depth > maxDepth) { throw new Error(label + (kind === "handoff" ? " tree" : "") + " is too deeply nested"); }
    const stat = fs.lstatSync(directory);
    checkBuild(stat.isDirectory() && !stat.isSymbolicLink() && fs.realpathSync(directory) === directory,
      label + " contains an aliased directory");
    if (relative) { directories.push(relative); }
    for (const name of fs.readdirSync(directory).sort()) {
      if (!name || name === "." || name === ".." || name.includes("\\") || hasControl(name) || ++entries > entryLimit) {
        throw new Error(label + " inventory exceeds its entry bound");
      }
      const file = path.join(directory, name), member = relative ? relative + "/" + name : name;
      if (!safeRelative(member)) { throw new Error(label + " contains an unsafe " + (kind === "handoff" ? "member path" : "path")); }
      const item = fs.lstatSync(file);
      if (item.isDirectory() && !item.isSymbolicLink()) { visit(file, member, depth + 1); continue; }
      if (!item.isSymbolicLink() && !item.isFile()) { throw new Error(label + " contains a special file"); }
      files.push(record(file, member, item.isSymbolicLink() ? "symlink" : "file", files.length + 1));
    }
  };
  visit(root, "", 0);
  return { files: files.sort((left, right) => left.path < right.path ? -1 : left.path > right.path ? 1 : 0), directories: directories.sort() };
}

function inventorySdk(/** @type {string} */ root) {
  const identities = new Map();
  let bytes = 0;
  const inventory = inventoryTree(root, "handoff", maxFiles * 2, (file, member, type, count) => {
    const pin = type === "symlink" ? stableSymlink(root, file, "LLVM SDK alias " + member) :
      stableRegular(file, maxMemberBytes, "LLVM SDK file " + member);
    identities.set(member, pin);
    bytes += "target" in pin ? Buffer.byteLength(pin.target) : pin.bytes;
    if (!Number.isSafeInteger(bytes) || bytes > maxSdkBytes || count > maxFiles) {
      throw new Error("Linux LLVM SDK handoff exceeds its inventory or byte bound");
    }
    return "target" in pin ? { path: member, type: /** @type {const} */ ("symlink"), target: pin.target } :
      { path: member, type: /** @type {const} */ ("file"), bytes: pin.bytes, sha256: pin.sha256, mode: pin.mode };
  });
  return { ...inventory, bytes, identities };
}

function bundleInventory(/** @type {string} */ root) {
  const limit = maxFiles + receiptNames.length + 1;
  return inventoryTree(root, "bundle", limit * 2 + 64, (file, member, type, count) => {
    if (type === "symlink") { stableSymlink(root, file, "Bundle alias " + member); }
    if (count > limit) { throw new Error("Linux LLVM SDK bundle contains too many files"); }
    return { path: member, type };
  });
}

/** @param {unknown} value @returns {value is any} */
function object(value) { return !!value && typeof value === "object" && !Array.isArray(value); }

/** @param {string} output @param {any} receipts @param {Record<string, {sha256:string}>} pins
 * @param {{resultSha256:string,runId:string}} identity */
function verifyOriginalReceiptChain(output, receipts, pins, identity) {
  const result = receipts["result.json"], configured = receipts["configured.json"], install = receipts["install.json"], complete = receipts["build-complete.json"],
    plan = result?.plan, sdk = result?.sdk, snapshot = sdk?.snapshot, inputArchive = object(result?.sourceInputs) ? result.sourceInputs[plan?.archive] : undefined;
  if (!result || !configured || !install || !complete || !plan || !sdk || !snapshot || !object(snapshot.files) ||
      result.runId !== identity.runId || result.plan?.output !== output ||
      result.plan?.prefix !== path.join(output, "sdk") ||
      result.sdk.path !== result.plan.prefix || path.basename(plan.archive || "") !== archiveName ||
      ![ plan.output, plan.prefix, plan.source, plan.build, plan.archive ].every(value => typeof value === "string" && path.isAbsolute(value) && path.normalize(value) === value) ||
      plan.source === plan.build || !isDeepStrictEqual(configured.toolIdentity, result.toolIdentity) ||
      inputArchive !== archiveSha256 || !Number.isSafeInteger(result.sdk.files) || result.sdk.files !== Object.keys(snapshot.files).length ||
      !Number.isSafeInteger(result.sdk.bytes) || result.sdk.bytes !== snapshot.bytes || !Number.isSafeInteger(result.archives) || result.archives < 1 ||
      !linkedLlvmReceipts(result, configured, complete, install, archiveSha256,
        pins["build-complete.json"]?.sha256, pins["install.json"]?.sha256)) {
    throw new Error("Linux LLVM installed-SDK handoff has inconsistent original receipt links");
  }
  checkBuild(pins["result.json"]?.sha256 === identity.resultSha256,
    "Linux LLVM result receipt differs from its handoff identity");
  return { result, snapshot };
}

/** @param {string} admittedOutput @param {string} outputRoot
 * @param {(output:string)=>any} [reader] Internal small-fixture seam; production uses full public admission. */
function exportLinuxLlvmSdk(admittedOutput, outputRoot, reader = llvmBuilder.verifyLinuxLlvmAdmission) {
  const sourceOutput = canonicalDirectory(admittedOutput, "Admitted Linux LLVM output"),
    sourceSdk = path.join(sourceOutput, "sdk"), outputParent = canonicalDirectory(path.dirname(outputRoot), "Linux LLVM SDK handoff parent");
  checkBuild(path.isAbsolute(outputRoot) && path.resolve(outputRoot) === outputRoot && !fs.existsSync(outputRoot) &&
    !buildPathsOverlap(sourceOutput, outputRoot), "Linux LLVM installed-SDK handoff requires a fresh disjoint output");
  const admitted = reader(sourceOutput), resultPin = stableJson(path.join(sourceOutput, "result.json"), maxReceiptBytes, "Original LLVM result receipt"),
    result = resultPin.value;
  if (!isDeepStrictEqual(admitted, result)) { throw new Error("Full public LLVM admission result changed before handoff"); }
  const receiptPins = /** @type {Record<string, ReturnType<typeof stableRegular>>} */ ({}), receipts = /** @type {any} */ ({});
  receiptPins["result.json"] = resultPin.pin;
  receipts["result.json"] = result;
  for (const name of receiptNames.slice(1)) {
    const receipt = stableJson(path.join(sourceOutput, name), maxReceiptBytes, "Original LLVM " + name);
    receiptPins[name] = receipt.pin; receipts[name] = receipt.value;
  }
  const { snapshot } = verifyOriginalReceiptChain(sourceOutput, receipts, receiptPins,
    { resultSha256: resultPin.pin.sha256, runId: result.runId });
  checkBuild(result.sdk.path === sourceSdk && fs.realpathSync(sourceSdk) === sourceSdk,
    "Full public LLVM admission does not identify its canonical installed SDK prefix");
  const inventory = inventorySdk(sourceSdk);
  verifySnapshot(snapshot, inventory.files, inventory.bytes, result.sdk);
  const receiptTotal = Object.values(receiptPins).reduce((sum, row) => sum + row.bytes, 0),
    totalBytes = inventory.bytes + receiptTotal, requiredBytes = 3 * totalBytes + reserveBytes;
  if (!Number.isSafeInteger(totalBytes) || totalBytes > maxSdkBytes + receiptNames.length * maxReceiptBytes ||
      !Number.isSafeInteger(requiredBytes) || availableDiskBytes(outputParent) < requiredBytes) {
    throw new Error("Linux LLVM installed-SDK handoff exceeds its payload or disk-space bound");
  }
  const recipe = sourceInputs(repo, [], recipeFiles);
  fs.mkdirSync(outputRoot, { mode: 0o700 }); fs.mkdirSync(path.join(outputRoot, "sdk"), { mode: 0o700 });
  for (const directory of inventory.directories) {
    fs.mkdirSync(path.join(outputRoot, "sdk", ...directory.split("/")), { recursive: true, mode: 0o700 });
  }
  for (const row of inventory.files) {
    const destination = path.join(outputRoot, "sdk", ...row.path.split("/"));
    fs.mkdirSync(path.dirname(destination), { recursive: true, mode: 0o700 });
    if (row.type === "file") {
      const sourcePin = /** @type {ReturnType<typeof stableRegular>} */ (inventory.identities.get(row.path));
      if (!sourcePin) { throw new Error("LLVM SDK file disappeared from the stable inventory"); }
      fs.copyFileSync(path.join(sourceSdk, ...row.path.split("/")), destination, fs.constants.COPYFILE_EXCL);
      fs.chmodSync(destination, row.mode);
      const copied = stableRegular(destination, maxMemberBytes, "Copied LLVM SDK file " + row.path);
      if (copied.bytes !== row.bytes || copied.sha256 !== row.sha256 || copied.mode !== row.mode) {
        throw new Error("Copied LLVM SDK file differs from its admitted snapshot: " + row.path);
      }
    }
  }
  for (const row of inventory.files) {
    if (row.type !== "symlink") { continue; }
    const destination = path.join(outputRoot, "sdk", ...row.path.split("/"));
    fs.symlinkSync(row.target, destination);
  }
  for (const row of inventory.files) {
    if (row.type !== "symlink") { continue; }
    const source = path.join(sourceSdk, ...row.path.split("/")), destination = path.join(outputRoot, "sdk", ...row.path.split("/")),
      copied = stableSymlink(path.join(outputRoot, "sdk"), destination, "Copied LLVM SDK alias " + row.path),
      sourcePin = /** @type {ReturnType<typeof stableSymlink>} */ (inventory.identities.get(row.path));
    if (copied.target !== row.target) { throw new Error("Copied LLVM SDK alias changed: " + row.path); }
    if (!sourcePin) { throw new Error("LLVM SDK alias disappeared from the stable inventory"); }
    sameSymlink(sourceSdk, source, row.target, sourcePin.identity, "LLVM SDK alias " + row.path);
  }
  for (const name of receiptNames) {
    const source = path.join(sourceOutput, name), destination = path.join(outputRoot, name), pin = receiptPins[name];
    if (!pin) { throw new Error("Original LLVM receipt disappeared"); }
    fs.copyFileSync(source, destination, fs.constants.COPYFILE_EXCL); fs.chmodSync(destination, pin.mode);
    const copied = stableRegular(destination, maxReceiptBytes, "Copied LLVM receipt " + name);
    checkBuild(copied.sha256 === pin.sha256 && copied.bytes === pin.bytes && copied.mode === pin.mode,
      "Original LLVM receipt changed during handoff: " + name);
    sameRegular(source, pin.identity, "Original LLVM receipt " + name);
  }
  for (const row of inventory.files) {
    const source = path.join(sourceSdk, ...row.path.split("/")), pin = inventory.identities.get(row.path);
    if (row.type === "file") {
      sameRegular(source, pin.identity, "LLVM SDK file " + row.path);
    } else {
      sameSymlink(sourceSdk, source, row.target, pin.identity, "LLVM SDK alias " + row.path);
    }
  }
  const finalSource = inventorySdk(sourceSdk);
  verifySnapshot(snapshot, finalSource.files, finalSource.bytes, result.sdk);
  if (!isDeepStrictEqual({ files: finalSource.files, directories: finalSource.directories, bytes: finalSource.bytes },
    { files: inventory.files, directories: inventory.directories, bytes: inventory.bytes })) {
    throw new Error("Original LLVM SDK changed during handoff production");
  }
  const copiedSdk = inventorySdk(path.join(outputRoot, "sdk"));
  verifySnapshot(snapshot, copiedSdk.files, copiedSdk.bytes, result.sdk);
  if (!isDeepStrictEqual({ files: copiedSdk.files, directories: copiedSdk.directories, bytes: copiedSdk.bytes },
    { files: inventory.files, directories: inventory.directories, bytes: inventory.bytes })) {
    throw new Error("Copied LLVM SDK changed before handoff finalization");
  }
  for (const name of receiptNames) {
    const pin = receiptPins[name], copied = stableRegular(path.join(outputRoot, name), maxReceiptBytes, "Final LLVM receipt " + name);
    checkBuild(pin && copied.sha256 === pin.sha256 && copied.bytes === pin.bytes && copied.mode === pin.mode,
      "Copied LLVM receipt changed before handoff finalization: " + name);
  }
  verifySourceInputs(recipe, sourceInputs(repo, [], recipeFiles), "Linux LLVM SDK handoff recipe");
  const handoff = { version: 1, format, role, runId: result.runId,
    buildOnly: true, compiled: true, executed: false, publicationQualified: false,
    original: { output: result.plan.output, prefix: result.plan.prefix, resultSha256: receiptPins["result.json"]?.sha256 },
    sourceArchive: { name: archiveName, sha256: archiveSha256, bundled: false },
    sdk: { root: "sdk", files: inventory.files.length, bytes: inventory.bytes, directories: inventory.directories },
    receipts: Object.fromEntries(receiptNames.map(name => [ name, { path: name,
      bytes: receiptPins[name]?.bytes, sha256: receiptPins[name]?.sha256, mode: receiptPins[name]?.mode }])),
    files: inventory.files, recipe };
  const handoffPath = path.join(outputRoot, "handoff.json"), serialized = JSON.stringify(handoff, null, 2) + "\n";
  if (Buffer.byteLength(serialized) > maxManifestBytes) { throw new Error("Linux LLVM SDK handoff manifest exceeds its bound"); }
  fs.writeFileSync(handoffPath, serialized, { flag: "wx", mode: 0o444 });
  const handoffPin = stableRegular(handoffPath, maxManifestBytes, "Linux LLVM SDK handoff manifest");
  const inventoryAfter = bundleInventory(outputRoot), expectedFiles = expectedBundleFiles(handoff), expectedDirectories = expectedBundleDirectories(handoff);
  if (!isDeepStrictEqual(inventoryAfter.files, expectedFiles) || inventoryAfter.directories.join("\0") !== expectedDirectories.join("\0")) {
    throw new Error("Produced Linux LLVM SDK handoff inventory differs from its manifest");
  }
  return { handoffPath, handoffSha256: handoffPin.sha256, fileCount: inventory.files.length, bytes: inventory.bytes };
}

/** @param {unknown} snapshot @param {any[]} files @param {number} bytes @param {any} sdk */
function verifySnapshot(snapshot, files, bytes, sdk) {
  if (!object(snapshot) || !object(snapshot.files) || Object.keys(snapshot.files).length !== files.length ||
      !Number.isSafeInteger(snapshot.bytes) || snapshot.bytes !== bytes || sdk.files !== files.length || sdk.bytes !== bytes) {
    throw new Error("LLVM installed SDK inventory differs from its admitted receipt");
  }
  for (const row of files) {
    const expected = snapshot.files[row.path];
    if (!expected || row.type === "file" && (!hasExactBuildFields(expected, [ "bytes", "sha256", "type" ]) || expected.type !== "file" ||
        expected.bytes !== row.bytes || expected.sha256 !== row.sha256) ||
        row.type === "symlink" && (!hasExactBuildFields(expected, [ "target", "type" ]) || expected.type !== "symlink" || expected.target !== row.target)) {
      throw new Error("LLVM installed SDK member differs from its admitted receipt: " + row.path);
    }
  }
  checkBuild(!Object.keys(snapshot.files).some(name => !files.some(row => row.path === name)),
    "LLVM installed SDK receipt lists a missing member");
}

function expectedBundleFiles(/** @type {any} */ handoff) {
  return [ ...handoff.files.map((/** @type {any} */ row) => ({ path: "sdk/" + row.path, type: row.type })),
    ...receiptNames.map(name => ({ path: name, type: "file" })), { path: "handoff.json", type: "file" }]
    .sort((left, right) => left.path < right.path ? -1 : left.path > right.path ? 1 : 0);
}

function expectedBundleDirectories(/** @type {any} */ handoff) {
  const directories = new Set([ "sdk" ]);
  for (const directory of handoff.sdk.directories) { directories.add("sdk/" + directory); }
  for (const row of handoff.files) {
    const parts = row.path.split("/");
    for (let index = 1; index < parts.length; index++) { directories.add("sdk/" + parts.slice(0, index).join("/")); }
  }
  return [ ...directories ].sort();
}

/** @param {string} bundleRoot @param {{handoffSha256:string}} expectation */
function linuxLlvmSdkHandoffInputs(bundleRoot, expectation) {
  const root = canonicalDirectory(bundleRoot, "Linux LLVM SDK handoff root");
  checkBuild(expectation && typeof expectation === "object" && /^[a-f0-9]{64}$/.test(expectation.handoffSha256 || ""),
    "Linux LLVM SDK handoff requires its external manifest pin");
  const manifestPath = path.join(root, "handoff.json"), manifestPin = stableJson(manifestPath, maxManifestBytes, "Linux LLVM SDK handoff manifest"),
    handoff = manifestPin.value;
  if (!hasExactBuildFields(handoff, [ "version", "format", "role", "runId", "buildOnly", "compiled", "executed", "publicationQualified",
    "original", "sourceArchive", "sdk", "receipts", "files", "recipe" ]) || handoff.version !== 1 || handoff.format !== format ||
      handoff.role !== role || handoff.buildOnly !== true || handoff.compiled !== true ||
      handoff.executed !== false || handoff.publicationQualified !== false || manifestPin.pin.sha256 !== expectation.handoffSha256 ||
      typeof handoff.runId !== "string" || !/^[0-9a-f-]{36}$/i.test(handoff.runId) ||
      !hasExactBuildFields(handoff.original, [ "output", "prefix", "resultSha256" ]) ||
      ![ handoff.original.output, handoff.original.prefix ].every(value => typeof value === "string" && path.isAbsolute(value) && path.normalize(value) === value) ||
      handoff.original.prefix !== path.join(handoff.original.output, "sdk") || !/^[a-f0-9]{64}$/.test(handoff.original.resultSha256 || "") ||
      !hasExactBuildFields(handoff.sourceArchive, [ "name", "sha256", "bundled" ]) || handoff.sourceArchive.name !== archiveName ||
      handoff.sourceArchive.sha256 !== archiveSha256 || handoff.sourceArchive.bundled !== false ||
      !hasExactBuildFields(handoff.sdk, [ "root", "files", "bytes", "directories" ]) || handoff.sdk.root !== "sdk" ||
      !boundedInteger(handoff.sdk.files, 1, maxFiles) || !boundedInteger(handoff.sdk.bytes, 1, maxSdkBytes) ||
      !hasExactBuildFields(handoff.receipts, receiptNames) || !Array.isArray(handoff.files) || handoff.files.length !== handoff.sdk.files ||
      !object(handoff.recipe)) {
    throw new Error("Linux LLVM SDK handoff manifest is invalid or belongs to another run");
  }
  verifySourceInputs(handoff.recipe, sourceInputs(repo, [], recipeFiles), "Linux LLVM SDK handoff recipe");
  const { files: handoffFiles, bytes: handoffBytes } = validateFileRows(handoff.files);
  const sdkDirectories = validateDirectoryRows(handoff.sdk.directories, handoffFiles);
  if (handoffBytes !== handoff.sdk.bytes) { throw new Error("Linux LLVM SDK handoff byte count differs from its manifest"); }
  const receiptPins = /** @type {Record<string, ReturnType<typeof stableRegular>>} */ ({}), receipts = /** @type {any} */ ({});
  for (const name of receiptNames) {
    const row = handoff.receipts[name];
    checkBuild(hasExactBuildFields(row, [ "path", "bytes", "sha256", "mode" ]) && row.path === name &&
      boundedInteger(row.bytes, 1, maxReceiptBytes) && /^[a-f0-9]{64}$/.test(row.sha256 || "") &&
      Number.isSafeInteger(row.mode) && (row.mode & 0o7022) === 0,
    "Linux LLVM SDK handoff receipt pin is malformed: " + name);
    const file = path.join(root, row.path), pin = stableRegular(file, maxReceiptBytes, "LLVM handoff receipt " + name);
    checkBuild(pin.bytes === row.bytes && pin.sha256 === row.sha256 && pin.mode === row.mode,
      "Original LLVM receipt differs from its external handoff pin: " + name);
    const parsed = stableJson(file, maxReceiptBytes, "LLVM handoff receipt " + name);
    if (!sameIdentity(parsed.pin.identity, pin.identity)) {
      throw new Error("LLVM handoff receipt changed while parsing: " + name);
    }
    receiptPins[name] = pin; receipts[name] = parsed.value;
  }
  const { snapshot } = verifyOriginalReceiptChain(handoff.original.output, receipts, receiptPins,
    { resultSha256: receiptPins["result.json"]?.sha256 || "", runId: handoff.runId });
  checkBuild(receiptPins["result.json"]?.sha256 === handoff.original.resultSha256,
    "Original LLVM result receipt differs from the handoff identity");
  const sdkRoot = path.join(root, handoff.sdk.root), inventory = inventorySdk(sdkRoot);
  verifySnapshot(snapshot, inventory.files, inventory.bytes, handoff.sdk);
  checkBuild(isDeepStrictEqual(inventory.files, handoffFiles) &&
    inventory.directories.join("\0") === sdkDirectories.join("\0"),
  "LLVM SDK package files differ from the externally pinned manifest");
  const bundle = bundleInventory(root), expectedFiles = expectedBundleFiles(handoff), expectedDirectories = expectedBundleDirectories(handoff);
  if (!isDeepStrictEqual(bundle.files, expectedFiles) || bundle.directories.join("\0") !== expectedDirectories.join("\0")) {
    throw new Error("Linux LLVM SDK handoff bundle has missing or extra members");
  }
  const finalSdk = inventorySdk(sdkRoot);
  // Reading the files can update atime. Compare mutation-sensitive fields on the same member set.
  if (!isDeepStrictEqual(finalSdk.files, inventory.files) || finalSdk.files.some(({ path }) =>
    !sameIdentity(finalSdk.identities.get(path).identity, inventory.identities.get(path).identity)) ||
      finalSdk.directories.join("\0") !== inventory.directories.join("\0") || receiptNames.some(name => {
    const pin = stableRegular(path.join(root, name), maxReceiptBytes, "Final LLVM handoff receipt " + name),
      expected = receiptPins[name];
    return !expected || pin.sha256 !== expected.sha256 || pin.bytes !== expected.bytes || pin.mode !== expected.mode ||
          !sameIdentity(fs.lstatSync(path.join(root, name), { bigint: true }), expected.identity);
  }) ||
      stableJson(manifestPath, maxManifestBytes, "Linux LLVM SDK handoff manifest").pin.sha256 !== expectation.handoffSha256 ||
      !isDeepStrictEqual(bundleInventory(root), bundle)) {
    throw new Error("Linux LLVM SDK handoff changed during admission");
  }
  const files = Object.fromEntries(handoffFiles.map(row => [ row.path, row ]));
  return { sdkRoot, files, runId: handoff.runId,
    resultSha256: handoff.original.resultSha256, handoffSha256: expectation.handoffSha256,
    sourceArchiveSha256: archiveSha256 };
}

/** @param {unknown} rows @returns {{files:any[],bytes:number}} */
function validateFileRows(rows) {
  if (!boundedArray(rows, 1, maxFiles)) { throw new Error("Linux LLVM SDK handoff file list is outside its bound"); }
  const files = /** @type {any[]} */ ([]), seen = new Set();
  let bytes = 0;
  for (const row of rows) {
    if (!object(row) || !safeRelative(row.path) || seen.has(row.path)) { throw new Error("Linux LLVM SDK handoff contains a duplicate or unsafe file path"); }
    seen.add(row.path);
    if (row.type === "file" && hasExactBuildFields(row, [ "path", "type", "bytes", "sha256", "mode" ]) &&
        boundedInteger(row.bytes, 0, maxMemberBytes) && /^[a-f0-9]{64}$/.test(row.sha256 || "") &&
        boundedInteger(row.mode, 1, 0o777) && (row.mode & 0o7022) === 0) {
      bytes += row.bytes;
    } else if (row.type === "symlink" && hasExactBuildFields(row, [ "path", "type", "target" ]) && typeof row.target === "string" &&
        row.target.length > 0 && row.target.length <= 2048 && !path.isAbsolute(row.target) && !hasControl(row.target)) {
      bytes += Buffer.byteLength(row.target);
    } else { throw new Error("Linux LLVM SDK handoff file row is malformed: " + row.path); }
    if (!Number.isSafeInteger(bytes) || bytes > maxSdkBytes) { throw new Error("Linux LLVM SDK handoff exceeds its byte bound"); }
    files.push(row);
  }
  checkBuild(isDeepStrictEqual(files.map(row => row.path), files.map(row => row.path).slice().sort()),
    "Linux LLVM SDK handoff file rows are not sorted");
  return { files, bytes };
}

/** @param {unknown} rows @param {any[]} files @returns {string[]} */
function validateDirectoryRows(rows, files) {
  checkBuild(boundedArray(rows, 0, maxFiles) && !rows.some(row => !safeRelative(row)),
    "Linux LLVM SDK handoff directory list is malformed");
  const directories = /** @type {string[]} */ (rows), seen = new Set(directories), filePaths = new Set(files.map(row => row.path));
  checkBuild(seen.size === directories.length && isDeepStrictEqual(directories, directories.slice().sort()) &&
    !directories.some(directory => filePaths.has(directory)),
  "Linux LLVM SDK handoff directory list is duplicated, unsorted, or conflicts with a file");
  for (const directory of directories) {
    const parts = directory.split("/");
    for (let index = 1; index < parts.length; index++) {
      if (!seen.has(parts.slice(0, index).join("/"))) { throw new Error("Linux LLVM SDK handoff omits a parent directory"); }
    }
  }
  return directories;
}

module.exports = { exportLinuxLlvmSdk, linuxLlvmSdkHandoffInputs };
