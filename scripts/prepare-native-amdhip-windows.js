"use strict";

// Generate the AMD Windows import library from ROCm's pinned upstream export definition.
const fs = require("node:fs"), path = require("node:path"), childProcess = require("node:child_process");
const { randomUUID } = require("node:crypto"), { isDeepStrictEqual } = require("node:util");
const sourceIO = require("./build-source-inputs");
const { ciSuffix, validCiSuffix } = require("./native-ci-job");
const { readBuildJson, sourceInputs, freezeTree, writableMode, resolvedPath: absolute,
  sameBuildFile: sameSnapshot } = sourceIO;
const localRocm = require("./build-local-native-rocm-sdk"),
  { verifyLinuxLlvmAdmission } = require("./build-native-llvm-sdk"),
  { verifyAdmittedLlvmTool } = require("./native-llvm-sdk"), nativeCi = require("./native-ci-linux-sources");
const repo = path.resolve(__dirname, ".."), catalogFile = path.join(repo, "runtime/windows-amdhip.json");
const catalog = /** @type {AmdhipCatalog} */ (require("../runtime/windows-amdhip.json"));


freezeTree(catalog);
const recipeFiles = [ "scripts/prepare-native-amdhip-windows.js", "runtime/windows-amdhip.json", "scripts/build-source-inputs.js",
  "scripts/native-ci-linux-sources.js", "scripts/fetch-native-sdk-sources.js", "scripts/native-linux-llvm-tools.js",
  "scripts/native-llvm-sdk.js" ];
const deadlineMs = 15 * 60 * 1000, maxCommandOutput = 8 << 20, maxDefinitionBytes = 64 << 10, maxLibraryBytes = 4 << 20;

/** @typedef {{version:number,target:string,source:{origin:string,revision:string,definition:{path:string,blob:string,bytes:number,sha256:string,derivedBytes:number,derivedSha256:string},license:{path:string,blob:string,bytes:number,sha256:string}},
 * library:{fileName:string,dllName:string,bytes:number,sha256:string},toolchain:{llvmRole:string,llvmLibAlias:string,llvmLibTarget:string}}} AmdhipCatalog */
/** @typedef {{path:string,blob:string,bytes:number,sha256:string,actualSha256:string}} AmdhipBlobProof */
/** @typedef {{path:string,blob:string,bytes:number,sha256:string,actualSha256:string,note:string}} AmdhipLicenseProof */
/** @typedef {{origin:string,revision:string,sourceRoot:string,fetchReceiptSha256:string,rootsReceiptSha256:string,
 * git:{path:string,bytes:number,sha256:string},definition:AmdhipBlobProof,license:AmdhipLicenseProof}} AmdhipSourceProof */
/** @typedef {{relative:string,aliasTarget:string,bytes:number,sha256:string}} AmdhipToolAlias */
/** @typedef {{role:string,llvmLib:AmdhipToolAlias,command:string[],handoffRoot?:string,handoffSha256?:string,sdkOutput?:string,sdkResultSha256?:string}} AmdhipToolchainProof */
/** @typedef {{path:string,sourceBlob:string,sourceSha256:string,bytes:number,derivedBytes:number,derivedSha256:string,
 * transformation:string}} AmdhipDefinitionProof */
/** @typedef {{fileName:string,dllName:string,bytes:number,sha256:string}} AmdhipLibraryProof */
/** @typedef {{kind:string,bytes:number,sha256:string,source:{kind:string,path:string,blob:string,sha256?:string}}} AmdhipFileProof */
/** @typedef {{version:2,target:"windows-amdhip64",status:"PASS",networked:false,buildOnly:true,compiled:false,executed:false,
 * vendorPrebuilt:false,sourceGenerated:true,publicationQualified:false,redistributionQualified:false,producerSha256:string,
 * localBuildId?:string,recipe:{sha256:string,files:Record<string,string>},source:AmdhipSourceProof,
 * toolchain:AmdhipToolchainProof,definition:AmdhipDefinitionProof,library:AmdhipLibraryProof,
 * output:string,files:Record<string,AmdhipFileProof>,note:string}} AmdhipReceipt */

const badReceipt = "Windows AMD receipt is stale, malformed or incomplete";

/** @param {unknown} value @returns {value is string} */
function provenancePath(value) { return typeof value === "string" && value.length > 0 && value.length <= 4096 && !/[\r\n\0]/.test(value); }

function safeGitPath(/** @type {unknown} */ value) {
  return typeof value === "string" && value.length > 0 && value.length <= 512 && !value.includes("\\") &&
    value.split("/").every(part => part && part !== "." && part !== ".." && /^[A-Za-z0-9._+-]+$/.test(part));
}

function safeLeaf(/** @type {unknown} */ value) {
  return typeof value === "string" && value.length > 0 && value.length <= 255 && /^[A-Za-z0-9][A-Za-z0-9._+-]*$/.test(value) &&
    !/[. ]$/.test(value) && !/^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)/i.test(value);
}

function safeToolPath(/** @type {unknown} */ value) {
  return typeof value === "string" && value.startsWith("bin/") && safeLeaf(value.slice(4));
}

/** @param {string} file @param {string} label @param {number} bytes @param {string} sha256 @param {number} maximum */
function verifyFile(file, label, bytes, sha256, maximum) {
  const before = sourceIO.canonicalBuildFile(file, "Windows AMD " + label, maximum), actualSha256 = sourceIO.fileHash(file),
    after = sourceIO.canonicalBuildFile(file, "Windows AMD " + label, maximum);
  sourceIO.checkBuild(sameSnapshot(before, after) && after.size === bytes && actualSha256 === sha256,
    "Windows AMD " + label + " differs from its pinned bytes: " + file);
  return { before, bytes, sha256: actualSha256 };
}

/** Re-read the on-disk catalog so the require cache is never the sole trust source. @returns {AmdhipCatalog} */
function windowsAmdhipCatalog() {
  const snapshot = sourceIO.regularFileSnapshot(catalogFile, "Windows AMD catalog", 32 << 10), disk = readBuildJson(catalogFile);
  sourceIO.verifyFileSnapshot(snapshot, "Windows AMD catalog", 32 << 10);
  const sourcePins = require("./fetch-native-sdk-sources"), clr = sourcePins.gitSourceComponents("rocm")["clr"];
  if (!clr) { throw new Error("Maintained ROCm source pins omit CLR"); }
  const roles = { source: [ "origin", "revision", "definition", "license" ], definition: [ "path", "blob", "bytes", "sha256", "derivedBytes", "derivedSha256" ],
    license: [ "path", "blob", "bytes", "sha256" ], library: [ "fileName", "dllName", "bytes", "sha256" ],
    toolchain: [ "llvmRole", "llvmLibAlias", "llvmLibTarget" ]};
  const valid = sourceIO.hasExactBuildFields(catalog, [ "version", "target", "source", "library", "toolchain" ]) && catalog.version === 2 && catalog.target === "windows-amdhip64" &&
      sourceIO.hasExactBuildFields(catalog.source, roles.source) && catalog.source.origin === sourcePins.origins.clr && catalog.source.revision === clr.revision &&
      sourceIO.hasExactBuildFields(catalog.source.definition, roles.definition) && safeGitPath(catalog.source.definition.path) &&
      /^[a-f0-9]{40}$/.test(catalog.source.definition.blob || "") && Number.isSafeInteger(catalog.source.definition.bytes) &&
      catalog.source.definition.bytes > 0 && catalog.source.definition.bytes <= 64 << 10 &&
      sourceIO.isSha256(catalog.source.definition.sha256) && Number.isSafeInteger(catalog.source.definition.derivedBytes) &&
      catalog.source.definition.derivedBytes === catalog.source.definition.bytes + Buffer.byteLength("LIBRARY " + catalog.library.dllName + "\n") &&
      sourceIO.isSha256(catalog.source.definition.derivedSha256) &&
      sourceIO.hasExactBuildFields(catalog.source.license, roles.license) && safeGitPath(catalog.source.license.path) && /^[a-f0-9]{40}$/.test(catalog.source.license.blob || "") &&
      Number.isSafeInteger(catalog.source.license.bytes) && catalog.source.license.bytes > 0 && catalog.source.license.bytes <= 1 << 20 && sourceIO.isSha256(catalog.source.license.sha256) &&
      sourceIO.hasExactBuildFields(catalog.library, roles.library) && safeLeaf(catalog.library.fileName) && catalog.library.fileName.toLowerCase().endsWith(".lib") &&
      safeLeaf(catalog.library.dllName) && catalog.library.dllName.toLowerCase().endsWith(".dll") &&
      path.posix.basename(catalog.source.license.path) !== catalog.library.fileName && path.posix.basename(catalog.source.license.path) !== "sdk.json" &&
      Number.isSafeInteger(catalog.library.bytes) && catalog.library.bytes > 0 && catalog.library.bytes <= maxLibraryBytes && sourceIO.isSha256(catalog.library.sha256) &&
      sourceIO.hasExactBuildFields(catalog.toolchain, roles.toolchain) && /^[a-z0-9][a-z0-9-]{1,80}$/.test(catalog.toolchain.llvmRole || "") &&
      safeToolPath(catalog.toolchain.llvmLibAlias) && safeLeaf(catalog.toolchain.llvmLibTarget) &&
      catalog.toolchain.llvmLibAlias !== "bin/" + catalog.toolchain.llvmLibTarget &&
      path.posix.basename(catalog.toolchain.llvmLibAlias) !== catalog.toolchain.llvmLibTarget;
  sourceIO.checkBuild(isDeepStrictEqual(disk, catalog) && valid, "Pinned Windows AMD import-library catalog is invalid");
  return catalog;
}

/** @returns {ReturnType<typeof sourceInputs>} */
function amdhipRecipe() { return sourceInputs(repo, [], recipeFiles); }

function runPaths(/** @type {NodeJS.ProcessEnv} */ env) {
  const suffix = ciSuffix(env), runnerTemp = env["RUNNER_TEMP"] || "", rocmRoot = "/tmp/mom-native-rocm-prerequisites-" + suffix;
  sourceIO.checkBuild(absolute(runnerTemp) && fs.realpathSync(runnerTemp) === runnerTemp &&
    env["MOM_AOT_BUILD_ONLY"] === "1" && [ "2", "4" ].includes(env["MOM_BUILD_JOBS"] || "") && env["MOM_NATIVE_ROCM_SOURCE_DIR"] === rocmRoot,
  "Windows AMD generation needs the exact run-scoped ROCm source root and build-only CI environment");
  const output = path.join(runnerTemp, "native-windows-amdhip-" + suffix);
  return { suffix, runnerTemp, source: rocmRoot, output };
}

/** @param {string} output @param {string} runnerTemp @param {string} expected */
function newDestination(output, runnerTemp, expected) {
  sourceIO.checkBuild(absolute(output) && output === expected && path.dirname(output) === runnerTemp && !output.startsWith(repo + path.sep),
    "Windows AMD output must be the exact fresh run-scoped artifact directory");
  const stat = fs.lstatSync(output, { throwIfNoEntry: false });
  if (stat) { throw new Error("Windows AMD output must not already exist"); }
  return output;
}

/** Add only the DLL directive required by llvm-lib; leave every source-definition byte intact. */
function deriveDefinition(/** @type {Buffer} */ definition, /** @type {string} */ dllName) {
  sourceIO.checkBuild(Buffer.isBuffer(definition) && definition.length <= maxDefinitionBytes && !definition.includes(0) && safeLeaf(dllName) && dllName.toLowerCase().endsWith(".dll"),
    "Pinned AMD definition or DLL name is invalid or excessive");
  return Buffer.concat([ Buffer.from("LIBRARY " + dllName + "\n", "ascii"), definition ]);
}

/** Admit the externally pinned tool-only handoff; never re-admit the full LLVM SDK here. */
function verifyLinuxToolHandoff(/** @type {string} */ bundleRoot, /** @type {string} */ handoffSha256) {
  if (!sourceIO.isSha256(handoffSha256)) { throw new Error("Windows AMD Linux LLVM handoff SHA-256 is invalid"); }
  const input = require("./native-linux-llvm-tools").linuxLlvmToolHandoffInputs(bundleRoot, { handoffSha256 }),
    root = path.dirname(input.toolRoot), files = input.files, aliasRelative = catalog.toolchain.llvmLibAlias,
    targetRelative = "bin/" + catalog.toolchain.llvmLibTarget,
    aliasRow = files[aliasRelative], targetRow = files[targetRelative];
  sourceIO.checkBuild(aliasRow?.type === "symlink" && aliasRow.target === catalog.toolchain.llvmLibTarget && targetRow?.type === "file",
    "Windows AMD Linux LLVM tool handoff is stale or does not contain the admitted tool aliases");
  return { input, root, llvmLib: path.join(input.toolRoot, path.basename(aliasRelative)),
    llvmLibIdentity: { relative: aliasRelative, aliasTarget: catalog.toolchain.llvmLibTarget, bytes: targetRow.bytes, sha256: targetRow.sha256 }};
}

/** Run one bounded LLVM command; tool output is never treated as an admission record. @param {string} file @param {string[]} args @param {string} cwd @param {number} deadline */
function runTool(file, args, cwd, deadline) {
  const remaining = Math.min(5 * 60 * 1000, deadline - Date.now());
  if (remaining <= 0) { throw new Error("Windows AMD import-library generation deadline exceeded"); }
  const result = childProcess.spawnSync(file, args, { cwd, env: { PATH: "/usr/bin:/bin", LC_ALL: "C", LANG: "C", TZ: "UTC", TMPDIR: cwd },
    encoding: "utf8", timeout: remaining, maxBuffer: maxCommandOutput, windowsHide: true });
  const stdout = result.stdout || "", stderr = result.stderr || "";
  if (result.error || result.signal || result.status !== 0 || Buffer.byteLength(stdout) + Buffer.byteLength(stderr) > maxCommandOutput || stdout.includes("\0") || stderr.includes("\0")) {
    throw new Error("Windows AMD " + path.basename(file) + " failed" + (result.error ? ": " + result.error.message :
      result.signal ? ": signal " + result.signal : ": exit " + result.status) + "; " + stderr.slice(0, 2048));
  }
  return stdout;
}

/** Read one CLR blob by its locked revision, tree object ID, size and digest.
 * @param {string} sourceRoot @param {string} git @param {string} revision @param {string} relative @param {string} blob @param {number} size @param {string} hash */
function readPinnedClrBlob(sourceRoot, git, revision, relative, blob, size, hash) {
  const gitEnv = { PATH: "/usr/bin:/bin", LC_ALL: "C", LANG: "C", TZ: "UTC", GIT_ALLOW_PROTOCOL: "file", GIT_CONFIG_GLOBAL: "/dev/null",
      GIT_CONFIG_NOSYSTEM: "1", GIT_NO_REPLACE_OBJECTS: "1", GIT_OPTIONAL_LOCKS: "0", GIT_TERMINAL_PROMPT: "0" },
    gitDirectory = path.join(sourceRoot, "roots/clr");
  const result = childProcess.spawnSync(git, [ "--git-dir=" + gitDirectory, "show", revision + ":" + relative ],
      { env: gitEnv, encoding: "buffer", timeout: 30_000, maxBuffer: size + 1 }), bytes = result.stdout;
  sourceIO.checkBuild(!result.error && !result.signal && result.status === 0 && Buffer.isBuffer(bytes) && bytes.length === size &&
    (!bytes.includes(0) || !relative.endsWith(".def")) && sourceIO.sha256Text(bytes) === hash,
  "Pinned CLR " + relative + " Git blob differs from its upstream object");
  const check = childProcess.spawnSync(git, [ "--git-dir=" + gitDirectory, "rev-parse", "--verify", revision + ":" + relative ],
    { env: gitEnv, encoding: "utf8", timeout: 30_000, maxBuffer: 4096 });
  if (check.error || check.signal || check.status !== 0 || check.stdout.trim() !== blob) { throw new Error("Pinned CLR Git blob object identity changed: " + relative); }
  return bytes;
}

/** Reconstruct every fixed field from verified pins. Only the checked provenance varies between runs.
 * @param {AmdhipCatalog} selected @param {ReturnType<typeof amdhipRecipe>} recipe
 * @param {Pick<AmdhipReceipt,"producerSha256"|"localBuildId"|"output"|"note"> & {
 * source:Pick<AmdhipSourceProof,"sourceRoot"|"fetchReceiptSha256"|"rootsReceiptSha256"|"git"> &
 * {license:{note:string}},toolchain:Omit<AmdhipToolchainProof,"role"|"command">}} input @returns {AmdhipReceipt} */
function amdhipReceipt(selected, recipe, input) {
  const { origin, revision, definition: def, license } = selected.source,
    { fileName, dllName, bytes, sha256 } = selected.library, { producerSha256, localBuildId, output, note } = input,
    identity = localBuildId ? { localBuildId } : {},
    { sourceRoot, fetchReceiptSha256, rootsReceiptSha256, git } = input.source,
    { sdkOutput, sdkResultSha256, handoffRoot, handoffSha256, llvmLib } = input.toolchain,
    tool = localBuildId ? absolute(sdkOutput) && sourceIO.isSha256(sdkResultSha256) && { sdkOutput, sdkResultSha256 } :
      provenancePath(handoffRoot) && sourceIO.isSha256(handoffSha256) && { handoffRoot, handoffSha256 };
  if (!tool) { throw new Error(badReceipt); }
  return { version: 2, target: "windows-amdhip64", status: "PASS", networked: false,
    buildOnly: true, compiled: false, executed: false, vendorPrebuilt: false, sourceGenerated: true,
    publicationQualified: false, redistributionQualified: false, producerSha256, ...identity,
    recipe: { sha256: sourceIO.sha256Text(JSON.stringify(recipe)), files: recipe.graph },
    source: { origin, revision, sourceRoot, fetchReceiptSha256, rootsReceiptSha256, git,
      definition: { path: def.path, blob: def.blob, bytes: def.bytes, sha256: def.sha256, actualSha256: def.sha256 },
      license: { ...license, actualSha256: license.sha256, note: input.source.license.note }},
    toolchain: { role: selected.toolchain.llvmRole, ...tool, llvmLib,
      command: [ "/def:<staging>/amdhip.def", "/machine:x64", "/out:<staging>/" + fileName ]},
    definition: { path: def.path, sourceBlob: def.blob, sourceSha256: def.sha256, bytes: def.bytes,
      derivedBytes: def.derivedBytes, derivedSha256: def.derivedSha256,
      transformation: "Only a LIBRARY directive is prepended to the unchanged upstream .def bytes." },
    library: { fileName, dllName, bytes, sha256 }, output, files: {
      [fileName]: { kind: "file", bytes, sha256,
        source: { kind: "generated-from-pinned-definition", path: def.path, blob: def.blob, sha256: def.sha256 }},
      [path.posix.basename(license.path)]: { kind: "file", bytes: license.bytes, sha256: license.sha256,
        source: { kind: "original-source-license-blob", path: license.path, blob: license.blob }}
    }, note };
}

/** Produce the shared sealed payload from the same pinned blobs and LLVM tool for CI and local callers.
 * @param {{selected:AmdhipCatalog,sourceRoot:string,destination:string,stagingParent:string,stagingPrefix:string,
 * identity:{localBuildId?:string},recipe:ReturnType<typeof amdhipRecipe>,producerSha256:string,
 * sourcePaths:{rootsFile:string,fetchReceipt:string},verifySources:()=>unknown,
 * verifyTool:()=>{toolPath:string,toolchain:Omit<AmdhipToolchainProof,"role"|"command">}}} input */
async function generateWindowsAmdhipPayload(input) {
  const { selected, sourceRoot, destination, stagingParent, stagingPrefix, sourcePaths, recipe, producerSha256 } = input;
  input.verifySources();
  const rootsReceiptSha256 = sourceIO.fileHash(sourcePaths.rootsFile), fetchReceiptSha256 = sourceIO.fileHash(sourcePaths.fetchReceipt),
    tool = input.verifyTool(), deadline = Date.now() + deadlineMs,
    git = "/usr/bin/git", gitStat = sourceIO.canonicalBuildFile(git, "Windows AMD Git", 64 << 20);
  if ((gitStat.mode & 0o111) === 0) { throw new Error("Pinned source Git verifier is not executable"); }
  const sourceGit = { path: git, bytes: gitStat.size, sha256: sourceIO.fileHash(git) },
    definition = readPinnedClrBlob(sourceRoot, git, selected.source.revision, selected.source.definition.path, selected.source.definition.blob,
      selected.source.definition.bytes, selected.source.definition.sha256),
    license = readPinnedClrBlob(sourceRoot, git, selected.source.revision, selected.source.license.path, selected.source.license.blob,
      selected.source.license.bytes, selected.source.license.sha256);
  if (Date.now() >= deadline) { throw new Error("Windows AMD import-library generation deadline exceeded"); }
  const staging = path.join(stagingParent, stagingPrefix + "-" + randomUUID());
  fs.mkdirSync(staging, { mode: 0o700 });
  let published = false;
  try {
    const licenseName = path.posix.basename(selected.source.license.path), definitionPath = path.join(staging, "amdhip.def"),
      libraryPath = path.join(staging, selected.library.fileName), licensePath = path.join(staging, licenseName), derivedDefinition = deriveDefinition(definition, selected.library.dllName);
    sourceIO.checkBuild(derivedDefinition.length === selected.source.definition.derivedBytes &&
      sourceIO.sha256Text(derivedDefinition) === selected.source.definition.derivedSha256,
    "Derived AMD definition differs from the pinned one-line transformation");
    fs.writeFileSync(definitionPath, derivedDefinition, { flag: "wx", mode: 0o600 });
    fs.writeFileSync(licensePath, license, { flag: "wx", mode: 0o600 });
    runTool(tool.toolPath, [ "/def:" + definitionPath, "/machine:x64", "/out:" + libraryPath ], staging, deadline);
    fs.unlinkSync(definitionPath);
    const archiveStat = sourceIO.canonicalBuildFile(libraryPath, "Windows AMD generated import library", maxLibraryBytes), librarySha256 = sourceIO.fileHash(libraryPath);
    sourceIO.checkBuild(archiveStat.size === selected.library.bytes && librarySha256 === selected.library.sha256,
      "Generated AMD import library differs from the independently verified output pin");
    sourceIO.checkBuild(sourceIO.sha256Text(definition) === selected.source.definition.sha256 &&
      sourceIO.sha256Text(derivedDefinition) === selected.source.definition.derivedSha256 &&
      sourceIO.sha256Text(license) === selected.source.license.sha256,
    "Windows AMD source bytes changed during generation");
    const receipt = amdhipReceipt(selected, recipe, {
      producerSha256, ...input.identity, output: destination, toolchain: tool.toolchain,
      source: { sourceRoot, fetchReceiptSha256, rootsReceiptSha256,
        git: sourceGit, license: {
          note: "Original upstream license text is preserved as evidence; no legal conclusion is asserted." }},
      note:
        "Source-generated Windows AMD import library only; build-only and not publication or redistribution qualified."
    });
    sourceIO.writeJsonExclusive(path.join(staging, "sdk.json"), receipt, 0o600);
    sourceIO.freezeDirectoryTree(staging);
    input.verifySources();
    const currentTool = input.verifyTool(), label = input.identity.localBuildId ? "Local AMD" : "Windows AMD";
    sourceIO.checkBuild(sourceIO.fileHash(sourcePaths.rootsFile) === rootsReceiptSha256 &&
      sourceIO.fileHash(sourcePaths.fetchReceipt) === fetchReceiptSha256 && isDeepStrictEqual(currentTool, tool) &&
      sourceIO.fileHash(__filename) === producerSha256 && isDeepStrictEqual(amdhipRecipe(), recipe) &&
      isDeepStrictEqual(windowsAmdhipCatalog(), selected),
    label + " source, tool, catalog or producer recipe changed during generation");
    fs.renameSync(staging, destination); published = true;
    admitWindowsAmdhip(destination);
    return receipt;
  } catch (error) {
    const owned = published ? destination : staging;
    try {
      const stat = fs.lstatSync(owned, { throwIfNoEntry: false });
      if (stat?.isDirectory() && !stat.isSymbolicLink()) { fs.chmodSync(owned, 0o700); fs.rmSync(owned, { recursive: true }); }
    } catch { /* Keep the original generation failure if owned output cleanup is unavailable. */ }
    throw error;
  }
}

/** @param {string} sourceRoot @param {string} toolBundleRoot @param {string} toolHandoffSha256 @param {string} output @param {NodeJS.ProcessEnv} [environment] */
async function prepareWindowsAmdhip(sourceRoot, toolBundleRoot, toolHandoffSha256, output, environment = process.env) {
  const selected = windowsAmdhipCatalog();
  if (process.platform !== "linux" || environment["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Windows AMD import-library generation requires Linux and MOM_AOT_BUILD_ONLY=1"); }
  const paths = runPaths(environment), destination = newDestination(output, paths.runnerTemp, paths.output);
  sourceIO.checkBuild(sourceRoot === paths.source && absolute(sourceRoot) && absolute(toolBundleRoot) && sourceIO.isSha256(toolHandoffSha256),
    "Windows AMD inputs must be the original ROCm source and externally pinned Linux LLVM tool handoff");
  const recipe = amdhipRecipe(), producerSha256 = sourceIO.fileHash(__filename), git = "/usr/bin/git",
    ci = require("./native-ci-linux-sources"), ciRunPaths = ci.ciPaths(),
    sourceState = ci.rocmSourceStatePaths(ciRunPaths, environment);
  sourceIO.checkBuild(ciRunPaths.suffix === paths.suffix && ciRunPaths.runnerTemp === paths.runnerTemp && sourceState.source === sourceRoot,
    "ROCm source admission path differs from the run-scoped root");
  return generateWindowsAmdhipPayload({ selected, sourceRoot, destination, stagingParent: paths.runnerTemp,
    stagingPrefix: ".native-windows-amdhip-" + paths.suffix, identity: {}, recipe, producerSha256,
    sourcePaths: sourceState, verifySources: () => ci.verifyRocmSources(ciRunPaths, sourceState, git),
    verifyTool() {
      const tools = verifyLinuxToolHandoff(toolBundleRoot, toolHandoffSha256);
      return { toolPath: tools.llvmLib, toolchain: { handoffRoot: tools.root, handoffSha256: toolHandoffSha256, llvmLib: tools.llvmLibIdentity }};
    }
  });
}

/** Admit the caller's Linux LLVM SDK and exact llvm-lib alias without relying on CI transport.
 * @param {{llvmOutput:string,llvmLib:string}} input @param {typeof verifyLinuxLlvmAdmission} verify */
function verifyLocalAmdhipTool(input, verify = verifyLinuxLlvmAdmission) {
  const admitted = verify(input.llvmOutput), prefix = admitted.plan?.prefix, resultFile = path.join(input.llvmOutput, "result.json"),
    alias = path.join(prefix || "", catalog.toolchain.llvmLibAlias);
  sourceIO.checkBuild(absolute(prefix) && admitted.plan.output === input.llvmOutput && input.llvmLib === alias,
    "Local AMD import-library tool differs from the fully admitted Linux LLVM SDK");
  const verified = verifyAdmittedLlvmTool(admitted, prefix, catalog.toolchain.llvmLibAlias,
    "Local AMD import-library tool, llvm-lib alias or admitted llvm-ar bytes changed", catalog.toolchain.llvmLibTarget);
  fs.accessSync(verified.targetFile, fs.constants.X_OK);
  sourceIO.canonicalBuildFile(resultFile, "Windows AMD Linux LLVM SDK receipt", 8 << 20);
  return { path: alias, output: input.llvmOutput, resultSha256: sourceIO.fileHash(resultFile),
    identity: { relative: catalog.toolchain.llvmLibAlias, aliasTarget: catalog.toolchain.llvmLibTarget,
      bytes: verified.bytes, sha256: verified.sha256 }};
}

/** Apply the existing offline ROCm source verifier to the stable local workspace cohort.
 * @param {ReturnType<typeof localRocm.localRocmSdkPaths>} paths @param {NodeJS.ProcessEnv} env @param {string} git */
function verifyLocalAmdhipSources(paths, env, git) {
  for (const directory of [ paths.source, path.join(paths.source, "roots/clr"), paths.pythonSourceRoot ]) {
    sourceIO.canonicalBuildDirectory(directory, "Local AMD pinned source directory");
  }
  for (const file of [ paths.fetchReceipt, paths.rootsFile, paths.pythonArchive, paths.pythonSourceReceipt ]) {
    sourceIO.canonicalBuildFile(file, "Windows AMD local ROCm source receipt/archive", 64 << 20);
  }
  return nativeCi.verifyRocmSources({ env }, paths, git);
}

/** Build this tiny source-generated input from already-admitted local source and Linux LLVM SDKs.
 * No CI identity, fetch, build or output repair is performed.
 * @param {{sourceRoot:string,llvmOutput:string,llvmLib:string,output:string,localBuildId:string}} input
 * @param {NodeJS.ProcessEnv} [environment] @param {{verifySources?:typeof verifyLocalAmdhipSources,
 * verifyLlvm?:typeof verifyLinuxLlvmAdmission}} [dependencies] */
async function prepareLocalAmdhipWindows(input, environment = process.env, dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local Windows AMD import-library generation requires Linux x64 (WSL2)"); }
  if (!environment || environment["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Local Windows AMD generation requires MOM_AOT_BUILD_ONLY=1"); }
  if (!sourceIO.hasExactBuildFields(input, [ "llvmLib", "llvmOutput", "localBuildId", "output", "sourceRoot" ])) {
    throw new Error("Local Windows AMD input has unknown or missing fields: " + (input && typeof input === "object" ? Object.keys(input).sort().join(",") : "not an object"));
  }
  sourceIO.checkBuild([ input.sourceRoot, input.llvmOutput, input.llvmLib, input.output ].every(absolute),
    "Local Windows AMD input paths must be canonical and absolute");
  if (!sourceIO.isUuid(input.localBuildId)) { throw new Error("Local Windows AMD input needs UUID localBuildId"); }
  const selected = windowsAmdhipCatalog(), workspace = path.dirname(input.sourceRoot), sourcePaths = localRocm.localRocmSdkPaths(workspace),
    recipe = amdhipRecipe(), producerSha256 = sourceIO.fileHash(__filename),
    git = "/usr/bin/git", outputStat = fs.lstatSync(input.output, { throwIfNoEntry: false });
  sourceIO.checkBuild(sourcePaths.source === input.sourceRoot && !outputStat && !input.output.startsWith(repo + path.sep) &&
    path.dirname(input.output) === fs.realpathSync(path.dirname(input.output)) && ![ input.sourceRoot, input.llvmOutput ].some(root => sourceIO.buildPathsOverlap(root, input.output)),
  "Local AMD output must be new, canonical, outside the checkout, and disjoint from source and LLVM inputs");
  for (const directory of [ workspace, path.join(workspace, "sources"), input.sourceRoot, path.join(input.sourceRoot, "roots/clr"), input.llvmOutput ]) {
    sourceIO.canonicalBuildDirectory(directory, "Local AMD source or LLVM input directory");
  }
  sourceIO.admitMarkedWorkspace(workspace, ".mom-native-sdk-workspace.json",
    { version: 1, checkout: fs.realpathSync(repo) }, "Local AMD source workspace", { create: false });
  const verifySources = dependencies.verifySources || verifyLocalAmdhipSources, verifyLlvm = dependencies.verifyLlvm || verifyLinuxLlvmAdmission,
    env = { ...environment, MOM_AOT_BUILD_ONLY: "1" };
  const gitStat = sourceIO.canonicalBuildFile(git, "Windows AMD Git", 64 << 20);
  if ((gitStat.mode & 0o111) === 0) { throw new Error("Pinned source Git verifier is not executable"); }
  return generateWindowsAmdhipPayload({ selected, sourceRoot: input.sourceRoot, destination: input.output,
    stagingParent: path.dirname(input.output), stagingPrefix: ".native-windows-amdhip-local-" + input.localBuildId,
    identity: { localBuildId: input.localBuildId }, recipe, producerSha256,
    sourcePaths, verifySources: () => verifySources(sourcePaths, env, git),
    verifyTool() {
      const tool = verifyLocalAmdhipTool(input, verifyLlvm);
      return { toolPath: tool.path, toolchain: { sdkOutput: tool.output, sdkResultSha256: tool.resultSha256, llvmLib: tool.identity }};
    }
  });
}

/** @param {string} directory @returns {AmdhipReceipt} */
function admitWindowsAmdhip(directory) {
  const selected = windowsAmdhipCatalog(), licenseName = path.posix.basename(selected.source.license.path);
  if (!absolute(directory) || fs.realpathSync(directory) !== directory) { throw new Error("Select a canonical Windows AMD input directory"); }
  const rootStat = fs.lstatSync(directory);
  sourceIO.checkBuild(rootStat.isDirectory() && !rootStat.isSymbolicLink() && !writableMode(rootStat) &&
    sourceIO.hasBuildDirectoryEntries(directory, [ licenseName, selected.library.fileName, "sdk.json" ]),
  "Windows AMD input tree has an invalid or writable top-level layout");
  const receiptFile = path.join(directory, "sdk.json"),
    receiptSnap = sourceIO.regularFileSnapshot(receiptFile, "Windows AMD receipt", 1 << 20),
    receipt = /** @type {AmdhipReceipt} */ (readBuildJson(receiptFile)), recipe = amdhipRecipe(),
    source = receipt?.source, llvmLib = receipt?.toolchain?.llvmLib;
  if (typeof source?.sourceRoot !== "string" || !llvmLib) { throw new Error(badReceipt); }
  const local = Object.hasOwn(receipt, "localBuildId"), { sourceRoot, git } = source,
    suffix = path.basename(sourceRoot).slice("mom-native-rocm-prerequisites-".length),
    sourceValid = local ? absolute(sourceRoot) && path.basename(sourceRoot) === "rocm-sources" :
      validCiSuffix(suffix) && sourceRoot === "/tmp/mom-native-rocm-prerequisites-" + suffix;
  sourceIO.checkBuild(!writableMode(receiptSnap.stat) && (!local || sourceIO.isUuid(receipt.localBuildId)) &&
    sourceIO.isSha256(receipt.producerSha256) && provenancePath(receipt.output) &&
    typeof receipt.note === "string" && receipt.note.length <= 512 && sourceValid &&
    sourceIO.isSha256(source.fetchReceiptSha256) && sourceIO.isSha256(source.rootsReceiptSha256) &&
    sourceIO.hasExactBuildFields(git, [ "path", "bytes", "sha256" ]) && git.path === "/usr/bin/git" &&
    Number.isSafeInteger(git.bytes) && git.bytes >= 1 && sourceIO.isSha256(git.sha256) &&
    typeof source.license?.note === "string" && source.license.note.length <= 256 &&
    sourceIO.hasExactBuildFields(llvmLib, [ "relative", "aliasTarget", "bytes", "sha256" ]) &&
    llvmLib.relative === selected.toolchain.llvmLibAlias && llvmLib.aliasTarget === selected.toolchain.llvmLibTarget &&
    Number.isSafeInteger(llvmLib.bytes) && llvmLib.bytes >= 1 && sourceIO.isSha256(llvmLib.sha256), badReceipt);
  sourceIO.checkBuild(isDeepStrictEqual(receipt, amdhipReceipt(selected, recipe, receipt)), badReceipt);
  const files = [{ name: selected.library.fileName, bytes: selected.library.bytes, sha256: selected.library.sha256 },
    { name: licenseName, bytes: selected.source.license.bytes, sha256: selected.source.license.sha256 }];
  const snapshots = files.map(row => {
    const file = path.join(directory, row.name), result = verifyFile(file, row.name, row.bytes, row.sha256, row.bytes);
    if (writableMode(result.before)) { throw new Error("Windows AMD output file is writable: " + row.name); }
    return { file, before: result.before };
  });
  const catalogSnap = sourceIO.regularFileSnapshot(catalogFile, "Windows AMD catalog", 32 << 10);
  sourceIO.verifyFileSnapshot(receiptSnap, "Windows AMD receipt", 1 << 20);
  sourceIO.verifyFileSnapshot(catalogSnap, "Windows AMD catalog", 32 << 10);
  if (snapshots.some(row => !sameSnapshot(row.before, sourceIO.canonicalBuildFile(row.file, "Windows AMD payload", maxLibraryBytes))) ||
      !sameSnapshot(rootStat, fs.lstatSync(directory))) { throw new Error("Windows AMD input changed during admission"); }
  return receipt;
}

/** Consumer API retained: canonical paths and hashes for only the generated import library and its source-license evidence. @param {string} directory */
function windowsAmdhipInputs(directory) {
  const root = path.resolve(directory), receiptFile = path.join(root, "sdk.json"), receipt = admitWindowsAmdhip(root), receiptSha256 = sourceIO.fileHash(receiptFile),
    amdhip64 = path.join(root, catalog.library.fileName), license = path.join(root, path.posix.basename(catalog.source.license.path)), files = {
      [receiptFile]: receiptSha256, [amdhip64]: catalog.library.sha256, [license]: catalog.source.license.sha256, [catalogFile]: sourceIO.fileHash(catalogFile) };
  for (const [ file, hash ] of Object.entries(files)) { if (sourceIO.fileHash(file) !== hash) { throw new Error("Windows AMD input changed after admission: " + file); } }
  return { receipt, receiptFile, receiptSha256, amdhip64, license, files };
}

sourceIO.runPositionalCli(require.main === module, 4, "Usage: prepare-native-amdhip-windows.js /tmp/mom-native-rocm-prerequisites-RUN-ATTEMPT /runner-temp/native-linux-llvm-tools-RUN-ATTEMPT <handoff-sha256> /new/native-windows-amdhip-RUN-ATTEMPT",
  "Windows AMD import-library generation failed",
  async (sourceRoot, toolBundleRoot, handoffSha256, output) => {
    const receipt = await prepareWindowsAmdhip(sourceRoot, toolBundleRoot, handoffSha256, output);
    console.log("[native-sdk] Generated only the pinned AMD amdhip64.lib from the upstream CLR definition; no installer, library redistribution or legal conclusion.");
    console.log("[native-sdk] Output: " + receipt.output + " (" + receipt.library.bytes + " bytes, SHA-256 " + receipt.library.sha256 + ")");
  });

module.exports = { windowsAmdhipCatalog, prepareWindowsAmdhip, admitWindowsAmdhip, windowsAmdhipInputs, amdhipRecipe,
  deriveDefinition, verifyLinuxToolHandoff, prepareLocalAmdhipWindows };
