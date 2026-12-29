"use strict";

// Build the original Windows HIPRTC host source closure and its upstream-generated RTC header.
// This is a static source component only; it neither installs nor executes HIPRTC.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { isDeepStrictEqual } = require("node:util");
const { windowsTarget: targetTriple, sdkCompilerInputs, sdkIncludeFlags,
  validateWindowsLlvmSdkConfig, windowsToolEnvironment, sdkHeaders, dependencyHashes } = require("./build-native-windows-controller");
const { revision: comgrRevision, verifyWindowsDeviceResources } = require("./build-native-windows-comgr-sdk");
const { requireLinuxBuild, buildScopes, existingEntry, checkCommand, runPositionalCli, checkBuild, checkFields, hasExactBuildFields,
  buildPathsOverlap, fileHash, buildFileInputs, readBuildJson, readBuildJsonSnapshot, readBuildText, sourceInputs,
  verifySourceInputs, normalizedPath: literal, hashesMatch, canonicalFile: checkCanonicalFile, ensureCanonicalDirectory,
  copyVerifiedFile, runOfflineGit, isSha256, writeJsonExclusive, walkHandoffTree } = require("./build-source-inputs");
const { auditCoffArchiveInputs } = require("./native-compiler-isolation"), { isStaticArchive } = require("./native-audit");

const repo = path.resolve(__dirname, ".."), clrRevision = require("./pins").selectPin("git", "clr").revision;
const commandTimeout = 180000, commandOutputLimit = 4 << 20;
const sourceFiles = Object.freeze([
  "hipamd/src/hiprtc/hiprtc.cpp", "hipamd/src/hiprtc/hiprtcInternal.cpp", "hipamd/src/hip_comgr_helper.cpp",
  "rocclr/device/comgrctx.cpp", "rocclr/os/os.cpp", "rocclr/os/os_win32.cpp", "rocclr/os/alloc.cpp",
  "rocclr/thread/thread.cpp", "rocclr/utils/debug.cpp", "rocclr/utils/flags.cpp",
]);
const recipeFiles = Object.freeze([ "scripts/build-native-windows-hiprtc-sdk.js", "scripts/build-native-windows-controller.js",
  "scripts/build-native-windows-comgr-sdk.js", "scripts/build-native-rocm-resources.js", "scripts/build-native-comgr-sdk.js",
  "scripts/build-source-inputs.js", "scripts/native-compiler-isolation.js", "scripts/native-audit.js" ]);
const archiveName = "hiprtc-host-intel.lib";

function canonicalFile(/** @type {string} */ file, /** @type {string} */ label) {
  checkCanonicalFile(file, "Windows HIPRTC " + label, { checkPath: literal });
  return file;
}

/** Resolve selected tool aliases once, then run and hash only their canonical targets. */
function canonicalTool(/** @type {string} */ file, /** @type {string} */ label) {
  checkBuild(literal(file), "Windows HIPRTC " + label + " must be an absolute canonical path: " + file);
  return canonicalFile(fs.realpathSync(file), label);
}

function canonicalDirectory(/** @type {string} */ directory, /** @type {string} */ label) {
  checkBuild(literal(directory), "Windows HIPRTC " + label + " must be a canonical directory: " + directory);
  ensureCanonicalDirectory(directory, "Windows HIPRTC " + label);
  return directory;
}

/** Inventory one caller-selected SDK/tool include root, so added headers cannot change precedence silently. */
function directoryInputs(/** @type {string} */ root, /** @type {string} */ label) {
  canonicalDirectory(root, label);
  const { files } = walkHandoffTree(root, { label: "Windows HIPRTC " + label, maxDepth: 65536, maxEntries: 131072,
    maxFiles: 65536, allowSymlinks: false, checkRelative: () => true }, (file, member) => ({ path: member, file }));
  return buildFileInputs(files.map(row => row.file));
}

/** Admit the completed Windows COMGR producer's generated header, not a HIP SDK or host LLVM copy. */
function verifyComgrHeader(/** @type {string} */ resultFile, /** @type {string} */ descriptorFile) {
  canonicalFile(resultFile, "COMGR result receipt");
  const { value: receipt, sha256: receiptSha256 } = readBuildJsonSnapshot(resultFile), plan = receipt.plan;
  checkFields(receipt, { version: 1, role: "windows-comgr-static-host", stage: "complete", ...buildScopes.compiled,
    revision: comgrRevision },
  "Select the completed pinned Windows COMGR header receipt for this Windows SDK descriptor");
  checkBuild(plan && plan.output === path.dirname(resultFile) && path.join(plan.output, "result.json") === resultFile &&
    plan.descriptorFile === descriptorFile && fileHash(path.join(plan.output, "plan.json")) === receipt.planSha256 &&
    receipt.fingerprints?.[descriptorFile] === fileHash(descriptorFile),
  "Select the completed pinned Windows COMGR header receipt for this Windows SDK descriptor");
  const header = path.join(plan.output, "build/include/amd_comgr.h");
  canonicalFile(header, "generated COMGR header");
  checkBuild(receipt.header === header && isSha256(receipt.headerSha256) &&
    fs.statSync(header).size <= (8 << 20) && fileHash(header) === receipt.headerSha256 && fileHash(resultFile) === receiptSha256,
  "Windows COMGR generated header differs from its producer receipt");
  return { receipt, receiptFile: resultFile, receiptSha256, header, headerSha256: receipt.headerSha256 };
}

/** Validate the one-stage, explicit-root recipe before creating a private output tree.
 * @param {{source: string, descriptorFile: string, hipInclude: string, comgrResult: string,
 * deviceReceipt: string, deviceInstall: string, llvmAr: string, output: string}} input */
function windowsHiprtcPlan(input) {
  const keys = [ "comgrResult", "descriptorFile", "deviceInstall", "deviceReceipt", "hipInclude", "llvmAr", "output", "source" ];
  checkBuild(input && hasExactBuildFields(input, keys) && Object.values(input).every(literal),
    "Windows HIPRTC needs explicit canonical absolute source, descriptor, HIP/COMGR/resource SDK, librarian and new output roots");
  canonicalDirectory(input.source, "CLR source root"); canonicalDirectory(input.hipInclude, "official HIP include root");
  canonicalFile(input.descriptorFile, "controller descriptor");
  const parent = canonicalDirectory(path.dirname(input.output), "output parent");
  checkBuild(!existingEntry(input.output) && path.join(parent, path.basename(input.output)) === input.output,
    "Select a new canonical Windows HIPRTC output directory");
  const config = validateWindowsLlvmSdkConfig(readBuildJson(input.descriptorFile));
  const compiler = canonicalTool(config.tools.clangCl, "Intel clang-cl"), llvmNm = canonicalTool(config.tools.llvmNm, "LLVM nm"),
    llvmAr = canonicalTool(input.llvmAr, "LLVM librarian");
  canonicalDirectory(config.tools.clangResourceInclude, "Intel Clang resource include");
  canonicalFile(config.windowsSdk.overlay, "Windows SDK VFS overlay");
  canonicalDirectory(input.deviceInstall, "HIP device install root");
  const resourceReceipt = readBuildJson(input.deviceReceipt);
  const device = verifyWindowsDeviceResources(input.deviceReceipt, input.deviceInstall),
    deviceHeader = resourceReceipt.header, deviceObject = resourceReceipt.object;
  if (!deviceHeader || !deviceObject) { throw new Error("Windows HIPRTC needs the original generated builtins header and COFF object receipt"); }
  const hipCommon = path.join(input.hipInclude, "hip/hip_common.h");
  checkBuild(Object.hasOwn(resourceReceipt.inputs, hipCommon),
    "Windows HIPRTC header object was not generated from the selected official HIP headers");
  const comgr = verifyComgrHeader(input.comgrResult, input.descriptorFile);
  const includeRoots = [ input.source, path.join(input.source, "rocclr"), path.join(input.source, "rocclr/elf"),
    path.join(input.source, "rocclr/include"), path.join(input.source, "hipamd/src"), path.join(input.output, "include"),
    input.hipInclude, path.join(input.source, "hipamd/include"), path.join(input.source, "opencl/khronos/headers/opencl2.2"),
    path.join(input.source, "opencl"), ...config.windowsSdk.includeRoots ];
  const virtual = sdkHeaders(config.windowsSdk);
  if (!virtual.length) { throw new Error("Windows HIPRTC needs mapped Windows SDK headers"); }
  const excluded = [ repo, input.source, input.hipInclude, input.descriptorFile, input.comgrResult, path.dirname(input.comgrResult),
    input.deviceReceipt, path.dirname(input.deviceReceipt), input.deviceInstall, input.llvmAr, compiler, llvmNm, llvmAr, config.tools.clangCl, config.tools.llvmNm,
    ...sdkCompilerInputs(config), ...virtual.map(([ , file ]) => file), comgr.header, deviceHeader.path, deviceObject.path ];
  if (excluded.some(root => buildPathsOverlap(root, input.output))) { throw new Error("Windows HIPRTC output overlaps a source, receipt, tool or SDK input"); }
  const stagedComgrHeader = path.join(input.output, "include/amd_comgr/amd_comgr.h");
  const objects = [ ...sourceFiles.map(name => path.join(input.output, path.basename(name, ".cpp") + ".obj")),
    path.join(input.output, "hipRTC_header.obj") ];
  const flags = [ "--target=" + targetTriple, "/nologo", "/c", "/MT", "/EHsc", "/GR", "/std:c++17", "/O2", "/Gy", "/Gw", "/DNDEBUG",
    "/DWIN32", "/D_WIN32", "/D_WIN64", "/D__HIP_PLATFORM_AMD__", "/DWITH_LIGHTNING_COMPILER", "/DUSE_COMGR_LIBRARY", "/D__HIP_ENABLE_RTC",
    "/DAMD_COMGR_IMPORT_DECORATOR=", "-fms-compatibility-version=19.44",
    ...sdkIncludeFlags(config, config.windowsSdk.overlay, includeRoots) ];
  return { input: { ...input }, config, device, deviceHeader, deviceObject, comgr, sourceFiles: [ ...sourceFiles ], includeRoots, virtual: virtual.map(([ , file ]) => file),
    compiler, llvmNm, llvmAr, toolPaths: { compiler: config.tools.clangCl, llvmNm: config.tools.llvmNm, llvmAr: input.llvmAr }, targetTriple, flags,
    nmakeDependencyArgs: [ "-Xclang", "-MV" ], objects,
    stagedComgrHeader, archive: path.join(input.output, archiveName) };
}

/** Require the selected Intel 2026.2 frontend, not compatible-mode Clang/GCC. */
function verifyIntelCompilerIdentity(/** @type {string} */ version) {
  checkBuild(typeof version === "string" && version.length <= 65536 &&
    /(?:^|\r?\n)Intel\(R\) oneAPI DPC\+\+\/C\+\+ Compiler\b[^\r\n]*\bVersion 2026\.2(?:\.\d+)?(?:\s|$)/i.test(version),
  "Windows HIPRTC requires the selected Intel 2026.2 clang-cl");
  return { version: version.trim() };
}

function verifyLlvmToolIdentity(/** @type {string} */ version, /** @type {string} */ tool) {
  checkBuild(typeof version === "string" && version.length <= 65536 && /\bLLVM version 21\.1\.8\b/.test(version),
    "Windows HIPRTC " + tool + " must be LLVM 21.1.8");
  return { version: "21.1.8", text: version.trim() };
}

/** Keep one direct undefined/defined symbol comparison for the full archive; repeated per-object U rows
 * are expected and must not be mistaken for missing HIPRTC/ROCclr definitions.
 * @param {string} undefinedText @param {string} definedText */
function auditHiprtcSymbolClosure(undefinedText, definedText) {
  if (undefinedText.length > (16 << 20) || definedText.length > (64 << 20)) { throw new Error("Excessive Windows HIPRTC symbol audit output"); }
  const undefinedSymbols = /** @type {Set<string>} */ (new Set()), definedSymbols = /** @type {Set<string>} */ (new Set());
  for (const line of undefinedText.split(/\r?\n/)) { const symbol = line.match(/^\s+U\s+(.+)$/)?.[1]; if (symbol) { undefinedSymbols.add(symbol); } }
  for (const line of definedText.split(/\r?\n/)) { const symbol = line.match(/^\s*[0-9a-fA-F]+\s+[A-Za-z?]\s+(.+)$/)?.[1]; if (symbol) { definedSymbols.add(symbol); } }
  if (!undefinedSymbols.size || !definedSymbols.size) { throw new Error("Windows HIPRTC symbol audit omitted undefined or defined archive symbols"); }
  const unresolved = [ ...undefinedSymbols ].filter(name => !definedSymbols.has(name)).sort();
  const comgrImports = unresolved.filter(name => /^__imp_+amd_comgr_/i.test(name));
  const internal = unresolved.filter(name => /\b(?:hiprtc|hip|amd|rocclr)::/i.test(name) || /^__hipRTC/i.test(name) ||
    /^HIPRTC_/i.test(name) || /^AMD_(?!COMGR_)/i.test(name) || /^GPU_/i.test(name));
  const comgrReferences = unresolved.filter(name => /^_?amd_comgr_[A-Za-z0-9_]+$/.test(name));
  checkBuild(!comgrImports.length && !internal.length && comgrReferences.length &&
    definedSymbols.has("__hipRTC_header") && definedSymbols.has("__hipRTC_header_size"),
  "Windows HIPRTC archive has COMGR DLL imports, missing HIPRTC/ROCclr members, or no direct COMGR references");
  return { undefinedCount: undefinedSymbols.size, definedCount: definedSymbols.size, unresolved,
    comgrReferences: comgrReferences.sort(), driverReferences: unresolved.filter(name => name === "hipGetDevicePropertiesR0600") };
}

function verifyPinnedClrSource(/** @type {string} */ source) {
  /** @param {string[]} args */
  const git = args => runOfflineGit([ "--no-optional-locks", "-C", source, ...args ],
    { failure: "Pinned Windows HIPRTC CLR source check failed" });
  checkBuild(git([ "rev-parse", "HEAD" ]).trim() === clrRevision &&
    git([ "diff", "--quiet", "HEAD", "--", "hipamd", "rocclr" ]) === "" &&
    !git([ "status", "--porcelain=v1", "--untracked-files=all", "--", "hipamd", "rocclr" ]).trim(),
  "Select the unchanged pinned ROCm CLR 7.1.1 HIPRTC source tree");
}

/** Build the original ten Windows HIPRTC/ROCclr TUs plus the original generated builtins object.
 * The one-stage output is new-only; it is not a runtime or publication qualification.
 * @param {Parameters<typeof windowsHiprtcPlan>[0]} input @param {NodeJS.ProcessEnv} [environment] */
function buildNativeWindowsHiprtcSdk(input, environment = process.env) {
  requireLinuxBuild(environment, "Windows HIPRTC source production");
  const plan = windowsHiprtcPlan(input), sourceState = sourceInputs(input.source, [ "hipamd", "rocclr" ], []);
  verifyPinnedClrSource(input.source);
  const git = canonicalFile("/usr/bin/git", "trusted Git executable"), hipFiles = directoryInputs(input.hipInclude, "official HIP include"),
    resourceFiles = directoryInputs(plan.config.tools.clangResourceInclude, "Intel Clang resource include"),
    virtualFiles = buildFileInputs(plan.virtual);
  const selected = [ git, input.descriptorFile, input.comgrResult, plan.comgr.header, input.deviceReceipt, plan.deviceHeader.path,
    plan.deviceObject.path, plan.compiler, plan.llvmAr, plan.llvmNm, plan.config.windowsSdk.overlay,
    ...Object.keys(hipFiles), ...Object.keys(resourceFiles), ...Object.keys(virtualFiles) ];
  const inputs = buildFileInputs(selected), recipe = sourceInputs(repo, [], [ ...recipeFiles ]);
  const outputParent = fs.realpathSync(path.dirname(input.output));
  checkBuild(path.join(outputParent, path.basename(input.output)) === input.output && !existingEntry(input.output),
    "Windows HIPRTC output appeared during admission; use another new output path");
  fs.mkdirSync(input.output, { mode: 0o700 });
  fs.mkdirSync(path.dirname(plan.stagedComgrHeader), { recursive: true, mode: 0o700 });
  const stagingLabel = "Windows HIPRTC staged input", builtinsObject = plan.objects.at(-1) || "";
  copyVerifiedFile(plan.comgr.header, plan.stagedComgrHeader, plan.comgr.headerSha256, stagingLabel);
  copyVerifiedFile(plan.deviceObject.path, builtinsObject, plan.deviceObject.sha256, stagingLabel);
  const env = windowsToolEnvironment(environment);
  for (const key of Object.keys(env)) {
    if (/^(?:CC$|CXX$|AR$|RC$|CL$|_CL_$|LINK$|INCLUDE$|LIB$|LIBPATH$|CMAKE_|LLVM_|CLANG_|HIP|ROCM_|AMD_COMGR|COMGR_)/i.test(key)) { delete env[key]; }
  }
  env["PATH"] = [ path.dirname(plan.llvmAr), path.dirname(plan.compiler), "/usr/bin", "/bin" ].join(path.delimiter);
  env["LC_ALL"] = "C";

  /** @typedef {{probe: string} | {source: string, object: string} | {archive: string} | {symbols: string}} Step */
  /** @type {(Step & {args: string[], logSha256: string})[]} */
  const commands = [];
  /** Record each step with the exact arguments passed to the tool and its bounded diagnostic log.
   * @param {string} name @param {string} tool @param {string[]} args @param {Step} step @param {number} [timeout] */
  function run(name, tool, args, step, timeout = commandTimeout) {
    const log = path.join(input.output, name + ".log"),
      result = spawnSync(tool, args, { cwd: repo, env, encoding: "utf8", timeout, maxBuffer: commandOutputLimit }),
      text = ((result.stdout || "") + (result.stderr || "")).slice(0, commandOutputLimit * 2);
    fs.writeFileSync(log, text || (result.status === 0 ? "" : "No command output\n"), { flag: "wx", mode: 0o600 });
    checkCommand(result, "Windows HIPRTC command failed; inspect " + log);
    commands.push({ ...step, args: [ ...args ], logSha256: fileHash(log) });
    return log;
  }

  /** @param {string} name @param {string} tool */
  const probe = (name, tool) => run(name + "-version", tool, [ "--version" ], { probe: name }, 60000);
  const compilerIdentity = verifyIntelCompilerIdentity(readBuildText(probe("intel-clang", plan.compiler), 8 << 20)),
    arLog = probe("llvm-ar", plan.llvmAr), nmLog = probe("llvm-nm", plan.llvmNm),
    arIdentity = verifyLlvmToolIdentity(readBuildText(arLog, 8 << 20), "librarian"),
    nmIdentity = verifyLlvmToolIdentity(readBuildText(nmLog, 8 << 20), "symbol auditor");
  const startTime = Date.now(), depfiles = [], objects = [];
  for (const [ index, name ] of sourceFiles.entries()) {
    const object = plan.objects[index] || "", source = path.join(input.source, name),
      stem = path.basename(name, ".cpp"), depfile = path.join(input.output, stem + ".d");
    canonicalFile(source, "original translation unit");
    const args = [ ...plan.flags, "-Xclang", "-dependency-file", "-Xclang", depfile, "-Xclang", "-MT", "-Xclang",
      object, ...plan.nmakeDependencyArgs, "-Xclang", "-sys-header-deps", source, "/Fo" + object ];
    run(stem, plan.compiler, args, { source, object });
    const stat = fs.statSync(object, { throwIfNoEntry: false });
    if (!stat?.isFile() || stat.size < 20) { throw new Error("Windows HIPRTC compiler omitted its COFF object: " + name); }
    depfiles.push(depfile); objects.push({ source, object, sha256: fileHash(object), bytes: stat.size });
  }
  run("archive", plan.llvmAr, [ "rcs", plan.archive, ...plan.objects ], { archive: plan.archive });
  if (!isStaticArchive(plan.archive)) { throw new Error("Windows HIPRTC source archive is not a regular ar archive"); }
  const audited = auditCoffArchiveInputs(plan.archive, input.output, plan.objects.map(file => path.basename(file)));
  const symbolLog = (/** @type {"undefined" | "defined"} */ symbols) =>
    run("symbols-" + symbols, plan.llvmNm, [ "-C", "--" + symbols + "-only", plan.archive ], { symbols });
  const undefinedLog = symbolLog("undefined"), definedLog = symbolLog("defined"),
    symbolAudit = auditHiprtcSymbolClosure(readBuildText(undefinedLog, 8 << 20), readBuildText(definedLog, 8 << 20));
  const expectedObjects = [ ...objects.map(row => ({ path: path.basename(row.object), sha256: row.sha256, bytes: row.bytes })),
    { path: "hipRTC_header.obj", sha256: plan.deviceObject.sha256, bytes: fs.statSync(plan.deviceObject.path).size }];
  checkBuild(isDeepStrictEqual(audited.objects, expectedObjects) && fileHash(plan.archive) === audited.archiveSha256,
    "Windows HIPRTC archive members changed after compilation or differ from the admitted generated object");
  const discoveredDependencies = dependencyHashes(depfiles, plan.config.windowsSdk.overlay, input.output, startTime);
  for (const [ file, hash ] of Object.entries(discoveredDependencies)) {
    if (Object.hasOwn(inputs, file) && inputs[file] !== hash) { throw new Error("Windows HIPRTC SDK dependency changed during compilation: " + file); }
  }
  const dependencies = { ...inputs, ...discoveredDependencies };
  verifyPinnedClrSource(input.source);
  verifySourceInputs(recipe, sourceInputs(repo, [], [ ...recipeFiles ]), "Windows HIPRTC recipe");
  checkBuild(isDeepStrictEqual(sourceState, sourceInputs(input.source, [ "hipamd", "rocclr" ], [])) && hashesMatch(inputs) &&
    isDeepStrictEqual(hipFiles, directoryInputs(input.hipInclude, "official HIP include")) &&
    isDeepStrictEqual(resourceFiles, directoryInputs(plan.config.tools.clangResourceInclude, "Intel Clang resource include")) &&
    isDeepStrictEqual(virtualFiles, buildFileInputs(plan.virtual)) &&
    fileHash(input.comgrResult) === plan.comgr.receiptSha256 && fileHash(plan.comgr.header) === plan.comgr.headerSha256 &&
    fileHash(input.deviceReceipt) === plan.device.sha256 && fileHash(plan.deviceObject.path) === plan.deviceObject.sha256 &&
    fileHash(plan.deviceHeader.path) === plan.deviceHeader.sha256 && fileHash(plan.stagedComgrHeader) === plan.comgr.headerSha256 &&
    fileHash(builtinsObject) === plan.deviceObject.sha256 && fileHash(plan.archive) === audited.archiveSha256,
  "Windows HIPRTC source or SDK inputs changed during compilation");
  const deviceFinal = verifyWindowsDeviceResources(input.deviceReceipt, input.deviceInstall);
  if (deviceFinal.sha256 !== plan.device.sha256) { throw new Error("Windows HIPRTC resource receipt changed during compilation"); }
  const result = { version: 1, role: "windows-hiprtc-static-host", targetTriple, sourceRevision: clrRevision,
    comgrRevision, compiler: plan.compiler, compilerIdentity, compilerSha256: inputs[plan.compiler], toolPaths: plan.toolPaths,
    archiver: { path: plan.llvmAr, sha256: inputs[plan.llvmAr], ...arIdentity }, symbolAuditor: { path: plan.llvmNm, sha256: inputs[plan.llvmNm], ...nmIdentity },
    sources: objects, builtins: { kind: "original-upstream-hiprtc-generated-object", object: builtinsObject,
      sha256: plan.deviceObject.sha256, receipt: input.deviceReceipt, receiptSha256: plan.device.sha256,
      preprocessedHeader: plan.deviceHeader.path, preprocessedHeaderSha256: plan.deviceHeader.sha256 },
    comgr: { receipt: input.comgrResult, receiptSha256: plan.comgr.receiptSha256, header: plan.comgr.header, headerSha256: plan.comgr.headerSha256,
      staticImportOverride: "AMD_COMGR_IMPORT_DECORATOR=" }, recipe,
    descriptor: { path: input.descriptorFile, sha256: inputs[input.descriptorFile] }, archive: plan.archive,
    archiveSha256: audited.archiveSha256, archiveBytes: fs.statSync(plan.archive).size, archiveMembers: audited.objects.map(row => row.path),
    sourceState, inputs, dependencies, symbols: symbolAudit, commands, ...buildScopes.compiled,
    scope: "Original ten Windows HIPRTC/ROCclr translation units plus the admitted upstream HIPRTC builtins COFF object; not runtime-qualified." };
  writeJsonExclusive(path.join(input.output, "result.json"), result, 0o600);
  return result;
}

module.exports = { clrRevision, sourceFiles, recipeFiles, windowsHiprtcPlan, verifyComgrHeader, verifyIntelCompilerIdentity,
  verifyLlvmToolIdentity, auditHiprtcSymbolClosure, buildNativeWindowsHiprtcSdk };

runPositionalCli(require.main === module, 1, "Usage: build-native-windows-hiprtc-sdk.js /explicit-hiprtc-config.json",
  "Windows HIPRTC source production failed",
  configFile => buildNativeWindowsHiprtcSdk(readBuildJson(configFile)));
