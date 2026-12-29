"use strict";

// Produce the original Windows LLVM 21 host-library closure from its pinned source archive.
// GPU frontend/plugin artifacts and final application linking are deliberately separate lanes.
const fs = require("node:fs"), path = require("node:path");
const { randomUUID } = require("node:crypto"), { isDeepStrictEqual } = require("node:util");
const { windowsTarget: targetTriple, sdkCompilerInputs, sdkIncludeFlags, sdkLibraries,
  validateWindowsLlvmSdkConfig, windowsToolEnvironment, windowsIntelRuleOverride, sdkHeaders } = require("./build-native-windows-controller");
const { buildScopes, isPlainFile, existingEntry, checkCommand, checkBuild, checkFields, cmakeCompilerIdentities, cmakeDefinitions,
  hasExactBuildFields, buildPathsOverlap, containsBuildPath, fileHash, buildFileInputs, readBuildBytes, readBuildJson,
  readBuildJsonSnapshot, readBuildText, verifyStableBuildBytes, writeBuildReceipt, writeJsonExclusive, spawnLoggedPhase,
  validJobs, hashesMatch, safeAbsolutePath, isSha256, sha256Text, verifyCMakeCache: checkCMakeCache, runChecked, freshCanonicalOutput,
  copyVerifiedFile, runCliMain, buildTree, hasControlChar } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { isStaticArchive } = require("./native-audit");
const { archiveName, archiveSha256, tarTool, sourceDirectories, amdgpulibCallsSource, llvmSourceSnapshot, verifyArchiveCatalog,
  verifyLlvmBuildPath, llvmCmakeModel, llvmAmdgpulibCallsCompileOptionsShim, verifyCmakeVersion, commandArguments,
  verifyLlvmHostCompileFlag } = require("./native-llvm-sdk");

const repo = path.resolve(__dirname, ".."), expectedStaticArchiveCount = 164;
const maximumCompileCommandsBytes = 256 << 20, sourceProjects = Object.freeze([ "llvm", "clang", "lld" ]);
const producerFile = path.join(repo, "scripts/build-native-windows-llvm-sdk.js");
const recipeHelpers = Object.freeze([ "scripts/build-native-windows-controller.js", "scripts/build-source-inputs.js",
  "scripts/native-audit.js", "scripts/native-llvm-sdk.js" ].map(name => path.join(repo, name)));
const phaseTimeout = 3600000;
const hostAbi = Object.freeze({ CMAKE_C_COMPILER_TARGET: targetTriple, CMAKE_CXX_COMPILER_TARGET: targetTriple,
  CMAKE_MSVC_RUNTIME_LIBRARY: "MultiThreaded", CMAKE_INCLUDE_SYSTEM_FLAG_C: "/external:I", CMAKE_INCLUDE_SYSTEM_FLAG_CXX: "/external:I" });
const buildPhases = Object.freeze([
  Object.freeze({ name: "llvm-amdgpu", target: "lib/Target/AMDGPU/all" }),
  Object.freeze({ name: "llvm-nvptx", target: "lib/Target/NVPTX/all" }),
  Object.freeze({ name: "llvm-x86", target: "lib/Target/X86/all" }),
  Object.freeze({ name: "llvm-core", target: "llvm-libraries" }),
  Object.freeze({ name: "clang", target: "tools/clang/clang-libraries" }),
  Object.freeze({ name: "lld", target: "tools/lld/lld-libraries" }),
]);

/** Walk the explicitly selected compiler output tree without following symlinks. A checkpoint
 * binds all bytes. A current admission needs names only, since its separately verified object
 * and archive receipts already carry hashes. Keep the original path rules and diagnostics.
 * @param {string} build @param {boolean} namesOnly */
function compilerOutputInventory(build, namesOnly) {
  const prefix = namesOnly ? "LLVM 21 build output" : "Compiler build";
  /** @type {Record<string,string>} */ const files = {};
  /** @type {string[]} */ const names = [];
  let entries = 0, metadata = 0;
  function enter(/** @type {string} */ _directory, /** @type {number} */ depth) {
    ensure(depth <= 32, prefix + (namesOnly ? "" : " directory") + " nesting exceeds bounds");
  }
  for (const { entry, file, relative: name } of buildTree(build, { enter })) {
    ensure(++entries <= 65536 && name.length <= 4096 && !(namesOnly ? /[\r\n\0]/.test(name) : hasControlChar(name)),
      prefix + " inventory exceeds bounds");
    if (entry.isDirectory()) { continue; }
    ensure(entry.isFile() || entry.isSymbolicLink(), namesOnly ?
      "LLVM 21 build output is not a file or directory" : "Compiler build output is not a regular file or link");
    if (namesOnly) { names.push(name); continue; }
    let value;
    if (entry.isFile()) {
      value = "mode:" + (fs.statSync(file).mode & 0o777).toString(8) + ":sha256:" + fileHash(file);
    } else {
      const link = fs.readlinkSync(file);
      if (link.length > 4096 || hasControlChar(link)) { throw new Error("Invalid compiler output link"); }
      value = "link:" + link;
    }
    metadata += Buffer.byteLength(name) + Buffer.byteLength(value) + 16;
    ensure(metadata <= (6 << 20), "Compiler build metadata exceeds bounds");
    files[name] = value;
  }
  return { files, names };
}

/** @param {string} build */
function llvmBuildOutputs(build) {
  ensure(path.isAbsolute(build) && fs.lstatSync(build).isDirectory(), "Select a real absolute compiler build directory");
  const { files } = compilerOutputInventory(build, false);
  ensure(Object.keys(files).length, "Compiler build output inventory is empty");
  return files;
}

/** @typedef {{name: string, project: string, sourceDirectory: string, artifact: string, id: string, sources: number}} StaticTarget */
/** @typedef {{name: string, target: string}} BuildPhase */
/** @typedef {{sha256: string, files: number, bytes: number}} SourceState */
/** @typedef {{members: number, sha256: string}} ArchiveCatalog */
/** @typedef {{descriptorFile: string, archive: string, source: string, output: string, tools: {cmake: string, ninja: string}, jobs: number,
 * sourceOptionsFile: string, sourceOptionsText: string}} SavedPlan */
/** @typedef {StaticTarget & {sha256: string, bytes: number}} AuditedArchive */
/** @typedef {{version: number, role: string, runId: string, stage: string, plan: SavedPlan, planSha256: string,
 * sourceState: SourceState, catalog: ArchiveCatalog, fingerprints: Record<string, string>, recipeSha256: string,
 * configure: string[],
 * buildOnly: boolean, compiled: boolean, executed: boolean, publicationQualified: boolean, targets: StaticTarget[], phases: BuildPhase[],
 * outputs: Record<string, string>, producerSnapshot: {path: string, sha256: string}, sourceOptions?: {path: string, sha256: string},
 * hostSourceFlag?: {path: string, flag: string, compileCommands: number}, configuredFiles?: Record<string, string>, compileCommandsSha256?: string,
 * archives?: AuditedArchive[], objectProof?: {path: string, sha256: string, count: number},
 * admission?: {path: string, sha256: string},
 * admittedObjects?: {path: string, sha256: string, count: number}}} WindowsLlvmReceipt */

/** CMake paths are literals, not list separators, interpolation or quoted-flag fragments.
 * @param {unknown} value @returns {value is string} */
const literal = value => safeAbsolutePath(value, /[;"$`\\]/);

/** Quote one value as a CMake bracket argument whose `=` run is longer than any `]=*]` inside it, so the value can
 * never close the bracket early. Shared with the COMGR and ACPP producers. @param {string} value */
function cmake(value) {
  ensure(typeof value === "string" && value.length <= 65536 && !/[\r\n\0]/.test(value),
    "Windows CMake values must be bounded literal strings");
  let equals = "==";
  for (const match of value.matchAll(/\](=*)\]/g)) {
    if (match[1] !== undefined && match[1].length >= equals.length) { equals = "=".repeat(match[1].length + 1); }
  }
  return "[" + equals + "[" + value + "]" + equals + "]";
}

/** @typedef {ReturnType<typeof validateWindowsLlvmSdkConfig>["windowsSdk"]} WindowsSdk */

function sdkOverlay(/** @type {ReturnType<typeof sdkHeaders>} */ virtual) {
  return JSON.stringify({ version: 0, "case-sensitive": false, "use-external-names": true,
    roots: virtual.map(([ name, file ]) => ({ type: "file", name, "external-contents": file })) });
}

/** Preserve MSVC, UCRT and import library order for all three cross-builds. @param {WindowsSdk} sdk */
function sdkLinkRules(sdk) {
  const links = [ "/MACHINE:X64", "/INCREMENTAL:NO", ...sdk.libraryRoots.map(root => '/LIBPATH:"' + root + '"') ],
    linkFlags = links.join(" "), libraries = sdkLibraries(sdk);
  // Intel ignores -imsvc under -nostdinc. CMake joins /external:I to each explicit include directory.
  return { linkFlags, rules: windowsIntelRuleOverride(linkFlags, libraries),
    includes: "set(CMAKE_INCLUDE_SYSTEM_FLAG_C /external:I)\nset(CMAKE_INCLUDE_SYSTEM_FLAG_CXX /external:I)\n" };
}

/** Preserve the order of the literal compiler and linker settings in generated CMake files.
 * @param {Record<string,string>} tools @param {string} override @param {string[]} flags */
function compilerSettings(tools, override, flags) {
  const common = flags.map(value => '"' + value + '"').join(" ");
  return { tools: Object.entries(tools).map(([ name, file ]) => `set(${name} ${cmake(file)} CACHE FILEPATH "" FORCE)`),
    targets: [ "C", "CXX" ].map(lang =>
      `set(CMAKE_${lang}_COMPILER_TARGET ${cmake(targetTriple)} CACHE STRING "" FORCE)`),
    flags: [ `set(CMAKE_USER_MAKE_RULES_OVERRIDE_C ${cmake(override)})`,
      `set(CMAKE_USER_MAKE_RULES_OVERRIDE_CXX ${cmake(override)})`, `set(CMAKE_C_FLAGS_INIT ${cmake(common)})`,
      `set(CMAKE_CXX_FLAGS_INIT ${cmake(common + ' "/EHsc" "/GR" "/std:c++17"')})` ]};
}

/** Link target code against the SDK while running only native host tools.
 * @param {string} links @param {string} bin @param {string} root @param {"llvm"|"acpp"|"comgr"} component */
function linkerSettings(links, bin, root, component) {
  return [ ...[ "EXE", "SHARED", "MODULE" ].map(kind => `set(CMAKE_${kind}_LINKER_FLAGS_INIT ${cmake(links)})`),
    ...(component !== "llvm" ? [ `set(CMAKE_STATIC_LINKER_FLAGS_INIT ${cmake("/MACHINE:X64")})` ] : []),
    `set(LLVM_NATIVE_TOOL_DIR ${cmake(bin)} CACHE PATH "" FORCE)`,
    ...(component === "acpp" ? [] : [ "llvm", "clang" ]).map(name =>
      `set(${name.toUpperCase()}_TABLEGEN ${cmake(path.join(bin, name + "-tblgen"))} CACHE FILEPATH "" FORCE)`),
    `set(CMAKE_FIND_ROOT_PATH ${cmake(root)})`,
    ...[ "LIBRARY", "INCLUDE", "PACKAGE" ].map(name => `set(CMAKE_FIND_ROOT_PATH_MODE_${name} ONLY)`),
    "set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)", "" ];
}

/** COMGR uses a static try-compile and native TableGen. ACPP probes executable links and pins Release flags.
 * @param {"comgr"|"acpp"} component @param {WindowsSdk} sdk @param {string} bin @param {string} override
 * @param {Record<string,string>} tools @param {string[]} flags */
function hostToolchain(component, sdk, bin, override, tools, flags) {
  const { linkFlags, rules, includes } = sdkLinkRules(sdk), compiler = compilerSettings(tools, override, flags),
    acpp = component === "acpp", probe = acpp ? "EXECUTABLE" : "STATIC_LIBRARY",
    release = [ "C", "CXX" ].map(lang => `set(CMAKE_${lang}_FLAGS_RELEASE_INIT ${cmake("/O2 /DNDEBUG")})`);
  // Older CMake IntelLLVM platform rules append /MD after toolchain initialization.
  const ruleOverrideText = rules + (acpp ? includes +
    'set(CMAKE_C_FLAGS_RELEASE_INIT "/O2 /DNDEBUG")\nset(CMAKE_CXX_FLAGS_RELEASE_INIT "/O2 /DNDEBUG")\n' :
    release.join("\n") + "\n" + includes);
  const toolchain = [ 'set(CMAKE_SYSTEM_NAME Windows CACHE STRING "" FORCE)', "set(CMAKE_SYSTEM_PROCESSOR AMD64)",
    "set(CMAKE_SYSTEM_VERSION 10.0)", `set(CMAKE_TRY_COMPILE_TARGET_TYPE ${probe} CACHE STRING "" FORCE)`,
    "set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)",
    ...(acpp ? [ 'set(CMAKE_TRY_COMPILE_CONFIGURATION Release CACHE STRING "" FORCE)' ] : []),
    `set(CMAKE_MSVC_RUNTIME_LIBRARY ${cmake("MultiThreaded")} CACHE STRING "" FORCE)`,
    `set(CMAKE_INCLUDE_SYSTEM_FLAG_C ${cmake("/external:I")} CACHE STRING "" FORCE)`,
    `set(CMAKE_INCLUDE_SYSTEM_FLAG_CXX ${cmake("/external:I")} CACHE STRING "" FORCE)`,
    ...compiler.tools, ...compiler.targets, ...compiler.flags, ...(acpp ? release : []),
    ...linkerSettings(linkFlags, bin, sdk.sourceRoot, component) ].join("\n");
  return { linkFlags, toolchain, ruleOverrideText };
}

/** @param {{overlay:string,ruleOverride:string,ruleOverrideText:string,toolchainFile:string,toolchain:string}} plan
 * @param {string} overlay */
function writeToolchain(plan, overlay) {
  fs.writeFileSync(plan.overlay, overlay, { flag: "wx" });
  fs.writeFileSync(plan.ruleOverride, plan.ruleOverrideText, { flag: "wx" });
  fs.writeFileSync(plan.toolchainFile, plan.toolchain, { flag: "wx" });
}

/** Upper-cased `/switch` and `-switch` tokens of a compile command, for runtime-library audits. */
function commandSwitches(/** @type {string} */ command) {
  const switches = /(?:^|[\s"])(\/(?:[A-Za-z][A-Za-z0-9_:+.=-]*)|-[A-Za-z][A-Za-z0-9_:+.=-]*)(?=[\s"]|$)/g;
  return [ ...command.matchAll(switches) ].map(match => (match[1] || "").toUpperCase());
}

/** Both downstream CMake projects build with a selected cross-compiler, without OpenMP.
 * Each project has its own rules for repeated switches, generated sources and object paths.
 * @param {any} entry @param {string} compiler @param {string} message */
function hostCompileSwitches(entry, compiler, message) {
  const command = entry?.command;
  ensure(typeof command === "string" && typeof entry.file === "string" &&
    typeof entry.output === "string" && typeof entry.directory === "string" &&
    command.length <= (1 << 20) && !/[\r\n\0]/.test(command) &&
    (command.startsWith(compiler + " ") || command.startsWith('"' + compiler + '" ')) &&
    command.includes("--target=" + targetTriple) && !/libgomp/i.test(command), message);
  const switches = commandSwitches(command);
  ensure(!switches.some(flag => flag.startsWith("-FOPENMP") || flag.startsWith("/OPENMP")), message);
  return switches;
}

/** @param {string} build @param {string} file @param {"file" | "directory"} finalKind @param {boolean} [optional] */
function verifyWindowsBuildPath(build, file, finalKind, optional = false) {
  return verifyLlvmBuildPath(build, file, finalKind, optional, "Windows LLVM");
}

/** @param {string} directory @param {string} label @param {boolean} [ownerOnly] */
function verifyWindowsPrivateDirectory(directory, label, ownerOnly = false) {
  const stat = existingEntry(directory), uid = typeof process.getuid === "function" ? process.getuid() : -1;
  ensure(stat && !stat.isSymbolicLink() && stat.isDirectory() && fs.realpathSync(directory) === directory && stat.uid === uid &&
    (stat.mode & (ownerOnly ? 0o077 : 0o022)) === 0,
  "Windows LLVM cache " + label + " must be a canonical, privately owned directory");
}

/** Re-derive the source/build layout before any read from a recorded build path. @param {ReturnType<typeof windowsLlvmSdkPlan>} plan */
function verifyWindowsCacheRoots(plan) {
  ensure(literal(plan.output) && path.normalize(plan.output) === plan.output && plan.source === path.join(plan.output, "source") &&
    plan.build === path.join(plan.output, "build") && ![ repo, plan.archive, ...Object.values(plan.tools) ].some(input => buildPathsOverlap(input, plan.output)),
  "Windows LLVM build roots do not match their recorded generation");
  verifyWindowsPrivateDirectory(plan.output, "generation output", true);
  verifyWindowsPrivateDirectory(plan.source, "source"); verifyWindowsPrivateDirectory(plan.build, "build");
  verifyWindowsConfiguration(plan);
}

/** The generated configure helper files still hold the bytes the frozen plan derives. */
function verifyWindowsConfiguration(/** @type {ReturnType<typeof windowsLlvmSdkPlan>} */ plan) {
  const inputs = /** @type {[string, string][]} */ ([[ plan.overlay, plan.overlayText ], [ plan.ruleOverride, plan.ruleOverrideText ],
    [ plan.toolchainFile, plan.toolchain ]]);
  for (const [ file, expected ] of inputs) {
    verifyStableBuildBytes(file, Buffer.from(expected), "Windows LLVM configure input");
  }
  verifyWindowsSourceOptionsFile(plan);
}

/** Bind the host-only source hook to the selected generation root. @param {ReturnType<typeof windowsLlvmSdkPlan>} plan */
function verifyWindowsSourceOptionsFile(plan) {
  ensure(plan.sourceOptionsFile === path.join(plan.output, "llvm-host-source-options.cmake") &&
    plan.sourceOptionsText === llvmAmdgpulibCallsCompileOptionsShim(plan.source),
  "Windows LLVM source-options hook differs from the frozen plan");
  return { path: plan.sourceOptionsFile, sha256: verifyStableBuildBytes(plan.sourceOptionsFile,
    Buffer.from(plan.sourceOptionsText), "Windows LLVM source-options hook") };
}

/** Every recorded input still has its recorded bytes. @param {Record<string, string>} expected */
function windowsBuildInputsCurrent(expected) { return isDeepStrictEqual(expected, buildFileInputs(Object.keys(expected || {}))); }

/** One explicit static Windows COFF toolchain. The C and C++ drivers are the same selected Intel executable; tablegen
 * stays on the recorded native LLVM 21 utility root. @param {unknown} descriptor @param {string} archive
 * @param {string} output @param {{cmake: string, ninja: string}} tools @param {number} jobs */
function windowsLlvmSdkPlan(descriptor, archive, output, tools, jobs) {
  const config = validateWindowsLlvmSdkConfig(descriptor), { windowsSdk, tools: selected } = config;
  ensure(tools && hasExactBuildFields(tools, [ "cmake", "ninja" ]) &&
    [ archive, output, tools.cmake, tools.ninja, selected.clangCl, selected.lldLink, selected.llvmNm, tarTool,
      ...sdkCompilerInputs(config) ].every(literal) &&
    path.basename(archive) === archiveName && path.normalize(output) === output && validJobs(jobs),
  "Windows LLVM 21 SDK needs the pinned source, explicit tools/roots and jobs in 1..16");
  const source = path.join(output, "source"), archiveCopy = path.join(output, archiveName);
  const { build, overlay, ruleOverride, toolchainFile } = hostBuildPaths(output);
  const utilityRoot = path.dirname(selected.llvmNm), sourceOptionsFile = path.join(output, "llvm-host-source-options.cmake"),
    sourceOptionsText = llvmAmdgpulibCallsCompileOptionsShim(source);
  const nativeTools = nativeToolPaths(utilityRoot, "llvm-lib", "llvm-ranlib", "llvm-rc", "llvm-ml", "llvm-tblgen", "clang-tblgen");
  const compilerTools = { ...hostCompilerTools(selected, nativeTools),
    CMAKE_RC_COMPILER: nativeTools["llvm-rc"], CMAKE_ASM_MASM_COMPILER: nativeTools["llvm-ml"] };
  const { linkFlags: links, rules, includes } = sdkLinkRules(windowsSdk), ruleOverrideText = rules + includes,
    virtual = sdkHeaders(windowsSdk);
  if (!virtual.length) { throw new Error("Windows LLVM 21 needs mapped OS SDK headers"); }
  const overlayText = sdkOverlay(virtual);
  const includeFlags = [ "--target=" + targetTriple, "/MT", "/Gy", "/Gw", ...sdkIncludeFlags(config, overlay) ];
  const compiler = compilerSettings(compilerTools, ruleOverride, includeFlags);
  const toolchain = [ "set(CMAKE_SYSTEM_NAME Windows)", "set(CMAKE_SYSTEM_PROCESSOR AMD64)", "set(CMAKE_SYSTEM_VERSION 10.0)",
    "set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)", `set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded CACHE STRING ${cmake("")} FORCE)`,
    // The public target properties let CMake identify the compiler from a COFF object
    // before its link rules are known. ABI/feature probes below still link real executables.
    ...compiler.targets,
    `set(CMAKE_INCLUDE_SYSTEM_FLAG_C ${cmake("/external:I")} CACHE STRING ${cmake("")} FORCE)`,
    `set(CMAKE_INCLUDE_SYSTEM_FLAG_CXX ${cmake("/external:I")} CACHE STRING ${cmake("")} FORCE)`,
    // LLVM doesn't enable ASM_MASM as a CMake language, so set its verifier-owned flag directly in the cache.
    `set(CMAKE_ASM_MASM_FLAGS ${cmake("/nologo --m64")} CACHE STRING ${cmake("")} FORCE)`,
    ...compiler.tools, ...compiler.flags,
    ...linkerSettings(links, utilityRoot, windowsSdk.sourceRoot, "llvm") ].join("\n");
  // MinSizeRel limits embedded compiler-host LLVM only; Core/mining code and device kernels are separate lanes, and JIT performance still needs qualification.
  const definitions = [ "-DCMAKE_TOOLCHAIN_FILE=" + toolchainFile, "-DCMAKE_MAKE_PROGRAM=" + tools.ninja,
    "-DCMAKE_BUILD_TYPE=MinSizeRel", "-DCMAKE_INSTALL_PREFIX=" + path.join(output, "unused-install-prefix"),
    "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + sourceOptionsFile,
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DCMAKE_SUPPRESS_REGENERATION=ON",
    "-DLLVM_ENABLE_PROJECTS=clang;lld", "-DLLVM_TARGETS_TO_BUILD=AMDGPU;NVPTX;X86",
    "-DLLVM_NATIVE_TOOL_DIR=" + utilityRoot, "-DLLVM_TABLEGEN=" + nativeTools["llvm-tblgen"],
    "-DCLANG_TABLEGEN=" + nativeTools["clang-tblgen"], "-DLLVM_BUILD_TOOLS=OFF", "-DLLVM_INCLUDE_TOOLS=ON",
    "-DCLANG_BUILD_TOOLS=OFF", "-DLLD_BUILD_TOOLS=OFF", "-DLLVM_INCLUDE_UTILS=OFF", "-DLLVM_INCLUDE_TESTS=OFF",
    "-DCLANG_INCLUDE_TESTS=OFF", "-DLLVM_INCLUDE_EXAMPLES=OFF",
    "-DLLVM_INCLUDE_BENCHMARKS=OFF", "-DLLVM_BUILD_RUNTIME=OFF", "-DLLVM_ENABLE_RUNTIMES=",
    "-DLLVM_ENABLE_BINDINGS=OFF", "-DLLVM_ENABLE_EH=ON", "-DLLVM_ENABLE_RTTI=ON", "-DLLVM_ENABLE_PIC=OFF",
    "-DLLVM_ENABLE_PLUGINS=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DLLVM_BUILD_LLVM_DYLIB=OFF",
    "-DLLVM_BUILD_LLVM_C_DYLIB=OFF", "-DLLVM_LINK_LLVM_DYLIB=OFF", "-DLIBCLANG_BUILD_STATIC=ON",
    "-DCLANG_ENABLE_ARCMT=OFF", "-DCLANG_ENABLE_STATIC_ANALYZER=OFF",
    "-DLLVM_ENABLE_ZLIB=OFF", "-DLLVM_ENABLE_ZSTD=OFF", "-DLLVM_ENABLE_LIBXML2=OFF",
    "-DLLVM_ENABLE_LIBEDIT=OFF", "-DLLVM_ENABLE_LIBPFM=OFF", "-DLLVM_ENABLE_CURL=OFF" ];
  const configure = [ tools.cmake, "-G", "Ninja", "-S", path.join(source, "llvm"), "-B", build, ...definitions ];
  return { version: 1, role: "windows-llvm21-host-sdk", archive, archiveSha256, archiveCopy, source,
    sourceProjects: [ ...sourceProjects ], output, build, jobs, tools: { ...tools }, tarTool, utilityRoot, nativeTools,
    compilerTools, overlay, overlayText, sourceOptionsFile, sourceOptionsText, toolchainFile, toolchain, ruleOverride, ruleOverrideText, configure,
    definitions, targetTriple, phases: [ ...buildPhases ], phaseTimeout };
}

/** CMake File API target inventory: only upstream static libraries from the three selected projects become build
 * targets. No hand-maintained LLVM archive-name list is used. @param {string} build @param {string} source */
function llvmStaticArchiveTargets(build, source) {
  if (!literal(build) || !literal(source)) { throw new Error("Select explicit LLVM build/source roots"); }
  const { sourceRoot, buildRoot, modelSource, modelBuild, targets: entries } = llvmCmakeModel(build, source, "windows", verifyWindowsBuildPath);
  /** @type {{name: string, project: string, sourceDirectory: string, artifact: string, id: string, sources: number}[]} */ const targets = [];
  for (const { id, target } of entries) {
    const targetSource = typeof target?.paths?.source === "string" ? path.resolve(modelSource, target.paths.source) : "";
    const targetBuild = typeof target?.paths?.build === "string" ? path.resolve(modelBuild, target.paths.build) : "";
    const project = sourceProjects.find(name => containsBuildPath(path.join(sourceRoot, name), targetSource));
    if (!target || !project) { continue; }
    if (!containsBuildPath(buildRoot, targetBuild)) { throw new Error("LLVM 21 target build directory escaped its output"); }
    // File API lists configured tools even when they are excluded from every requested aggregate. Admit only static
    // libraries here; the output audit rejects PE tools/DLLs if one actually enters the selected build closure.
    if (target.type !== "STATIC_LIBRARY") { continue; }
    ensure(typeof target.name === "string" && /^[A-Za-z0-9_.+-]{1,160}$/.test(target.name) &&
      Array.isArray(target.artifacts) && target.artifacts.length === 1 && typeof target.artifacts[0]?.path === "string",
    "Invalid LLVM 21 static target artifact");
    const artifact = path.isAbsolute(target.artifacts[0].path) ? target.artifacts[0].path : path.resolve(modelBuild, target.artifacts[0].path);
    if (!containsBuildPath(buildRoot, artifact) || !artifact.endsWith(".lib")) { throw new Error("LLVM 21 target is not a static COFF archive: " + artifact); }
    targets.push({ name: target.name, project, sourceDirectory: targetSource, artifact, id,
      sources: Array.isArray(target.sources) ? target.sources.length : 0 });
  }
  targets.sort((a, b) => a.project.localeCompare(b.project) || a.artifact.localeCompare(b.artifact));
  ensure(targets.length && targets.length <= 512 && new Set(targets.map(row => row.name)).size === targets.length &&
    new Set(targets.map(row => row.artifact)).size === targets.length && !sourceProjects.some(project => !targets.some(row => row.project === project)),
  "LLVM 21 static target inventory is incomplete or ambiguous");
  for (const backend of [ "AMDGPU", "NVPTX", "X86" ]) {
    const backendRoot = path.join(sourceRoot, "llvm", "lib", "Target", backend);
    ensure(targets.some(row => row.project === "llvm" && containsBuildPath(backendRoot, row.sourceDirectory)),
      "LLVM 21 static target inventory omitted the " + backend + " backend");
  }
  return targets;
}

/** Verify only the selected upstream aggregates exist; each is one explicit <=60-minute phase. */
function verifyBuildPhases(/** @type {string} */ build) {
  const file = path.join(build, "build.ninja"), bytes = readBuildBytes(file, 64 << 20);
  const targets = new Set(bytes.toString("utf8").split(/\r?\n/).map(line => line.match(/^build ([^ :]+):/)?.[1]).filter(Boolean));
  for (const phase of buildPhases) { if (!targets.has(phase.target)) { throw new Error("CMake omitted LLVM 21 phase target: " + phase.target); } }
  return { buildNinjaSha256: sha256Text(bytes), phases: buildPhases.map(phase => ({ ...phase })) };
}

/** Require the compiler-generated host option on only the AMDGPU library helper TU. */
function verifyWindowsLlvmCompileCommands(/** @type {string} */ build, /** @type {string} */ source) {
  const file = path.join(build, "compile_commands.json"); verifyWindowsBuildPath(build, file, "file");
  const { value: rows, sha256 } = readBuildJsonSnapshot(file, maximumCompileCommandsBytes);
  const buildRoot = fs.realpathSync(build), sourceRoot = fs.realpathSync(source),
    target = fs.realpathSync(path.join(sourceRoot, amdgpulibCallsSource));
  if (!containsBuildPath(sourceRoot, target)) { throw new Error("AMDGPULibCalls.cpp escaped the frozen LLVM source tree"); }
  const hostSourceFlag = verifyLlvmHostCompileFlag(rows, target, (directoryPath, filePath) => {
    const directory = fs.realpathSync(directoryPath);
    if (!containsBuildPath(buildRoot, directory)) { throw new Error("LLVM compile command directory escaped its build tree"); }
    const sourceFile = path.resolve(directory, filePath);
    ensure(containsBuildPath(sourceRoot, sourceFile) || containsBuildPath(buildRoot, sourceFile),
      "LLVM compile command references a source outside its frozen trees");
    const actualSource = fs.realpathSync(sourceFile);
    ensure(containsBuildPath(sourceRoot, actualSource) || containsBuildPath(buildRoot, actualSource),
      "LLVM compile command source escaped its frozen trees");
    return actualSource;
  });
  return { hostSourceFlag, compileCommands: { path: file, sha256, count: hostSourceFlag.compileCommands }};
}

/** Standalone objects and archive members use the same x64 machine field, including bigobj.
 * @param {number} fd @param {number} offset */
function x64CoffHeader(fd, offset) {
  const header = Buffer.alloc(20);
  if (fs.readSync(fd, header, 0, header.length, offset) !== header.length) { return false; }
  const machine = header.readUInt16LE(0);
  return machine === 0x8664 || machine === 0 && header.readUInt16LE(2) === 0xffff && header.readUInt16LE(6) === 0x8664;
}

function x64CoffObject(/** @type {string} */ file) {
  const fd = fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK);
  try { return fs.fstatSync(fd).isFile() && x64CoffHeader(fd, 0); } finally { fs.closeSync(fd); }
}

function buildPath(/** @type {string} */ build, /** @type {string} */ directory, /** @type {string} */ value) {
  const file = path.resolve(directory, value), root = fs.realpathSync(build);
  if (!containsBuildPath(root, file)) { throw new Error("LLVM 21 compile command output escaped its build tree"); }
  return file;
}

function commandOutput(/** @type {string[]} */ args) {
  for (let index = 0; index < args.length; index++) {
    const arg = args[index] || "";
    if (arg === "-o" || /^[-/]Fo$/i.test(arg || "")) { return args[index + 1] || ""; }
    if (/^[-/]Fo.+/i.test(arg || "")) { return arg.slice(3); }
  }
  return "";
}

/** Validate the full CMake database, but require object files only for the selected Ninja closure. This intentionally
 * excludes configured tool EXE rows that are not inputs to admitted archives. @param {string} compileCommands
 * @param {string} compiler @param {string} build @param {string} source @param {string[]} [objectClosure] */
function auditCompileCommands(compileCommands, compiler, build, source, objectClosure = []) {
  const { value: entries, sha256 } = readBuildJsonSnapshot(compileCommands, maximumCompileCommandsBytes);
  if (!Array.isArray(entries) || !entries.length || entries.length > 100000) { throw new Error("LLVM 21 compile command inventory is empty or excessive"); }
  const buildRoot = fs.realpathSync(build), sourceRoot = fs.realpathSync(source);
  /** @type {Record<string, {source: string, output: string, compiler: string, compilerIdentity: string, language: string,
   * commandSha256: string, abiSha256: string, sha256?: string, bytes?: number}>} */ const commands = {};
  for (const entry of entries) {
    if (!entry || typeof entry.directory !== "string" || typeof entry.file !== "string" || typeof entry.output !== "string" ||
        typeof entry.command !== "string" || !path.isAbsolute(entry.directory)) { throw new Error("LLVM 21 compile command omitted its directory, source or output"); }
    const directory = fs.realpathSync(entry.directory);
    if (!containsBuildPath(buildRoot, directory)) { throw new Error("LLVM 21 compile command directory escaped its build tree"); }
    const output = buildPath(build, directory, entry.output), sourceFile = path.resolve(directory, entry.file);
    if (!containsBuildPath(sourceRoot, sourceFile) && !containsBuildPath(buildRoot, sourceFile)) { throw new Error("LLVM 21 compile command references a source outside its frozen trees"); }
    const actualSource = fs.realpathSync(sourceFile);
    if (!containsBuildPath(sourceRoot, actualSource) && !containsBuildPath(buildRoot, actualSource)) { throw new Error("LLVM 21 compile command source escaped its frozen trees"); }
    if (!output.endsWith(".obj")) { throw new Error("LLVM 21 compile command output is not a COFF object"); }
    const args = commandArguments(entry.command), extension = path.extname(sourceFile).toLowerCase();
    const language = extension === ".asm" ? "ASM_MASM" : [ ".c", ".m" ].includes(extension) ? "C" :
      [ ".cc", ".cpp", ".cxx", ".c++", ".mm" ].includes(extension) ? "CXX" : "";
    if (!language) { throw new Error("LLVM 21 compile command uses an unsupported source language: " + sourceFile); }
    ensure(args.some(arg => arg === sourceFile || (!arg.startsWith("-") && path.resolve(directory, arg) === sourceFile)) &&
      path.resolve(directory, commandOutput(args)) === output,
    "LLVM 21 compile command has the wrong source or object output");
    if (language !== "ASM_MASM") {
      const target = args.some((arg, index) => arg === "--target=" + targetTriple || arg === "--target" && args[index + 1] === targetTriple);
      ensure(args[0] === compiler && target && args.some(arg => /^\/MTd?$/i.test(arg)) &&
        !args.some(arg => /^\/(?:MD|MDd)$/i.test(arg)) && !args.some(arg => arg === "-isystem" || arg.startsWith("-isystem") || arg === "-imsvc" || arg.startsWith("-imsvc")),
      "LLVM 21 compile command has the wrong compiler, Windows ABI or system include flag");
      for (let index = 0; index < args.length; index++) {
        const arg = args[index] || "";
        if (/^\/external:I$/i.test(arg)) {
          ensure(path.isAbsolute(args[index + 1] || ""), "LLVM 21 external include path is malformed");
        } else if (/^\/external:I/i.test(arg) && !path.isAbsolute(arg.slice(11))) {
          throw new Error("LLVM 21 external include path is malformed");
        }
      }
      if (language === "CXX" && (!args.includes("/EHsc") || !args.includes("/GR"))) { throw new Error("LLVM 21 C++ compile command omitted exceptions or RTTI"); }
    }
    if (Object.hasOwn(commands, output)) { throw new Error("LLVM 21 compile command output is duplicated"); }
    const commandSha256 = sha256Text(JSON.stringify(args)), commandCompiler = args[0] || "";
    ensure(commandCompiler, "LLVM 21 compile command omitted its compiler");
    commands[output] = { source: sourceFile, output, compiler: language === "ASM_MASM" ? commandCompiler : compiler,
      compilerIdentity: language === "ASM_MASM" ? "LLVM llvm-ml" : "IntelLLVM", language, commandSha256,
      abiSha256: sha256Text(JSON.stringify({ compiler: language === "ASM_MASM" ? commandCompiler : compiler,
        compilerIdentity: language === "ASM_MASM" ? "LLVM llvm-ml" : "IntelLLVM", targetTriple,
        runtime: "MultiThreaded", language, exceptions: language === "CXX", rtti: language === "CXX",
        mode: language === "ASM_MASM" ? "x64" : undefined, objectFormat: language === "ASM_MASM" ? "COFF" : undefined })) };
  }
  /** @type {typeof commands[string][]} */ const objects = [], missing = [];
  for (const output of [ ...new Set(objectClosure.map(file => path.resolve(file))) ].sort()) {
    const command = commands[output];
    if (!command) { missing.push(output); continue; }
    const object = existingEntry(output);
    ensure(object && isPlainFile(object) && object.size >= 20 &&
      containsBuildPath(buildRoot, fs.realpathSync(output)) && (command.language === "ASM_MASM" || x64CoffObject(output)),
    "LLVM 21 x64 COFF object is missing or invalid: " + output);
    if (command.language !== "ASM_MASM") { objects.push({ ...command, sha256: fileHash(output), bytes: object.size }); }
  }
  return { sha256, count: entries.length, commands, objects, missing };
}

/** Read the exact direct COFF object inputs of a selected static Ninja target. @param {string} ninja @param {string} build @param {string} artifact */
function queryNinjaArchiveObjects(ninja, build, artifact) {
  const target = path.relative(build, artifact).split(path.sep).join("/");
  if (!target || target.startsWith("../") || path.isAbsolute(target)) { throw new Error("LLVM 21 archive escaped its Ninja build root"); }
  const result = runChecked(ninja, [ "-C", build, "-t", "query", target ], { timeout: 30000, maxBuffer: 32 << 20 },
    "LLVM 21 Ninja archive query failed: " + target);
  ensure(typeof result.stdout === "string", "LLVM 21 Ninja archive query failed: " + target);
  const lines = result.stdout.split(/\r?\n/);
  if (lines[0] !== target + ":") { throw new Error("LLVM 21 Ninja query returned another target: " + target); }
  const members = []; let inputs = false;
  for (const line of lines.slice(1)) {
    if (line === "  input: " || line.startsWith("  input: ")) { inputs = true; continue; }
    if (line === "  outputs:") { inputs = false; continue; }
    if (!inputs || !line.startsWith("    ")) { continue; }
    const value = line.trim();
    if (value.startsWith("||")) { continue; }
    if (!value.endsWith(".obj")) { throw new Error("LLVM 21 static target has a non-object Ninja input: " + value); }
    const file = path.resolve(build, value);
    if (!containsBuildPath(fs.realpathSync(build), file)) { throw new Error("LLVM 21 Ninja object escaped its build root"); }
    members.push(file);
  }
  if (!members.length || new Set(members).size !== members.length) { throw new Error("LLVM 21 static target has no unique object closure: " + target); }
  return members.sort();
}

/** Verify every selected archive member is a real x64 COFF object, not ELF/ar data or an import lib. */
function verifyCoffArchive(/** @type {string} */ archive) {
  if (!isStaticArchive(archive)) { throw new Error("LLVM 21 static target did not produce an ar/COFF archive: " + archive); }
  const fd = fs.openSync(archive, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK), size = fs.fstatSync(fd).size;
  let position = 8, members = 0;
  try {
    while (position < size) {
      const header = Buffer.alloc(60);
      if (fs.readSync(fd, header, 0, 60, position) !== 60 || header.toString("latin1", 58, 60) !== "`\n") { throw new Error("Malformed LLVM 21 COFF archive member header"); }
      const name = header.toString("latin1", 0, 16).trim(), lengthText = header.toString("latin1", 48, 58).trim();
      if (!/^\d+$/.test(lengthText)) { throw new Error("Malformed LLVM 21 COFF archive member size"); }
      const length = Number(lengthText), data = position + 60;
      if (!Number.isSafeInteger(length) || length < 0 || data + length > size) { throw new Error("LLVM 21 COFF archive member escaped its file"); }
      if (name !== "/" && name !== "//" && name !== "/SYM64/" && !name.startsWith("__.SYMDEF")) {
        let offset = data, objectBytes = length;
        if (name.startsWith("#1/")) { const prefix = Number(name.slice(3)); if (!Number.isSafeInteger(prefix) || prefix < 1 || prefix >= length) { throw new Error("Malformed extended COFF archive name"); } offset += prefix; objectBytes -= prefix; }
        ensure(objectBytes >= 20 && x64CoffHeader(fd, offset),
          "LLVM 21 archive contains a non-x64-COFF member: " + name);
        members++;
      }
      position = data + length + (length & 1);
    }
  } finally { fs.closeSync(fd); }
  if (position !== size || members < 1) { throw new Error("LLVM 21 COFF archive is empty or malformed: " + archive); }
  return { members, bytes: size, sha256: fileHash(archive) };
}

/** Verify an assembler object against the exact Ninja edge and 64-bit llvm-ml command.
 * @param {string} ninja @param {string} build @param {string} sourceRoot @param {string} output @param {string} compiler */
function auditNinjaAssemblyObject(ninja, build, sourceRoot, output, compiler) {
  const target = path.relative(build, output).split(path.sep).join("/"),
    query = runChecked(ninja, [ "-C", build, "-t", "query", target ], { timeout: 30000, maxBuffer: 4 << 20 },
      "LLVM 21 MASM object graph query failed: " + target);
  const lines = String(query.stdout).split(/\r?\n/), rule = lines.find(line => line.startsWith("  input: "))?.slice(9) || "";
  const source = lines.slice(lines.indexOf(lines.find(line => line.startsWith("  input: ")) || "") + 1)
    .map(line => line.trim()).find(value => value.endsWith(".asm") && !value.startsWith("||")) || "";
  ensure(lines[0] === target + ":" && rule.startsWith("ASM_MASM_COMPILER") && path.isAbsolute(source) &&
    containsBuildPath(fs.realpathSync(sourceRoot), source), "LLVM 21 object is not a frozen-source MASM edge: " + target);
  const result = runChecked(ninja, [ "-C", build, "-t", "commands", target ], { timeout: 30000, maxBuffer: 4 << 20 },
    "LLVM 21 MASM command query failed: " + target);
  const commands = String(result.stdout).split(/\r?\n/).filter(line => /(?:^|\/)llvm-ml(?:\s|$)/.test(line)), [ command ] = commands;
  ensure(commands.length === 1 && command, "LLVM 21 MASM object has an ambiguous llvm-ml command: " + target);
  const args = commandArguments(command || ""), compilerArg = args[0] || "";
  ensure(compilerArg, "LLVM 21 MASM command omitted llvm-ml: " + target);
  const compilerReal = fs.realpathSync(compiler), selectedReal = fs.realpathSync(compilerArg), outputFlag = args.indexOf("-Fo");
  const emitted = outputFlag >= 0 ? args[outputFlag + 1] || "" : commandOutput(args);
  ensure(selectedReal === compilerReal && (args.includes("--m64") || args.includes("-m64")) &&
    (args.includes("-c") || args.includes("/c")) && emitted && path.resolve(build, emitted) === output && args.includes(source),
  "LLVM 21 MASM command has the wrong compiler, x64 mode or object output: " + target);
  const stat = fs.statSync(output);
  ensure(stat.isFile() && stat.size >= 20 && x64CoffObject(output), "LLVM 21 MASM x64 COFF object is missing or invalid: " + output);
  return { source, output, sha256: fileHash(output), bytes: stat.size, compiler: compilerArg, compilerIdentity: "LLVM llvm-ml",
    commandSha256: sha256Text(JSON.stringify(args)),
    abiSha256: sha256Text(JSON.stringify({ compiler: compilerArg, compilerIdentity: "LLVM llvm-ml", targetTriple, mode: "x64", objectFormat: "COFF" })) };
}

/** Derive the exact object closure from selected Ninja archive edges and bind every object to
 * its CMake command (or separate x64 llvm-ml edge) and every archive to COFF.
 * @param {ReturnType<typeof windowsLlvmSdkPlan>} plan @param {StaticTarget[]} targets */
function auditWindowsLlvmArchives(plan, targets) {
  const { build, source, tools: { ninja }} = plan;
  if (!targets.length || targets.length > 512) { throw new Error("LLVM 21 static archive inventory is empty or excessive"); }
  verifyWindowsTargetPaths(build, targets);
  const buildRoot = fs.realpathSync(build), archiveInputs = new Map();
  for (const target of targets) {
    if (!isStaticArchive(target.artifact) || !containsBuildPath(buildRoot, path.resolve(target.artifact))) {
      throw new Error("LLVM 21 archive target escaped its build tree: " + target.artifact);
    }
    archiveInputs.set(target.artifact, queryNinjaArchiveObjects(ninja, build, target.artifact));
  }
  const closure = [ ...new Set([ ...archiveInputs.values() ].flat()) ].sort();
  const compileCommands = path.join(build, "compile_commands.json");
  const compile = auditCompileCommands(compileCommands, plan.compilerTools.CMAKE_C_COMPILER, build, source, closure);
  const assembly = closure.filter(file => compile.commands[file]?.language === "ASM_MASM");
  ensure(!compile.missing.length && compile.objects.length + assembly.length === closure.length,
    "LLVM 21 archive object closure is not completely represented in compile_commands.json");
  const objects = new Map(compile.objects.map(row => [ row.output, row ]));
  for (const output of assembly) {
    const command = compile.commands[output];
    if (!command) { throw new Error("LLVM 21 MASM object is missing its compiler command: " + output); }
    const row = auditNinjaAssemblyObject(ninja, build, source, output, plan.nativeTools["llvm-ml"]);
    ensure(row.source === command.source && row.output === command.output,
      "LLVM 21 MASM Ninja edge disagrees with compile_commands.json: " + output);
    objects.set(output, { ...row, language: "ASM_MASM" });
  }
  if (objects.size !== closure.length) { throw new Error("LLVM 21 archive object closure has duplicate or unverified commands"); }
  const archives = targets.map(target => {
    const file = target.artifact, stat = fs.lstatSync(file);
    ensure(isPlainFile(stat) && containsBuildPath(buildRoot, fs.realpathSync(file)),
      "LLVM 21 static archive is missing or escaped its build tree: " + file);
    const proof = verifyCoffArchive(file), members = archiveInputs.get(file);
    return { ...target, sha256: proof.sha256, bytes: stat.size, members: proof.members,
      objects: members, objectCount: members.length };
  });
  const objectRows = closure.map(file => {
    const row = objects.get(file);
    if (!row) { throw new Error("LLVM 21 archive object has no verified compiler ABI: " + file); }
    return row;
  });
  return { compileCommands: { path: path.resolve(compileCommands), sha256: compile.sha256, count: compile.count },
    archives, objects: objectRows };
}

/** Shared IntelLLVM CMake compiler-identity check for Windows host cross-builds.
 * @param {string} build @param {string} label
 * @param {{maxBytes?: number, withVersion?: boolean, verifyPath?: typeof verifyWindowsBuildPath}} [options] */
function verifyIntelCmakeCompiler(build, label, { maxBytes = 1 << 20, withVersion = false, verifyPath } = {}) {
  return cmakeCompilerIdentities(build, maxBytes,
    (language, invalid) => invalid ? "Invalid or excessive build receipt: " + invalid : label + " CMake omitted its " + language + " compiler identity",
    (language, file, text) => {
      const id = text.match(new RegExp(`set\\(CMAKE_${language}_COMPILER_ID "([^"]+)"\\)`))?.[1];
      const version = text.match(new RegExp(`set\\(CMAKE_${language}_COMPILER_VERSION "([^"]+)"\\)`))?.[1];
      ensure(id === "IntelLLVM" && (!withVersion || /^2026\.2(?:\.|$)/.test(version || "")),
        withVersion ? label + " must use actual IntelLLVM 2026.2 for " + language :
          label + " CMake compiler is not the selected IntelLLVM driver");
      return withVersion ? { file, id, version } : file;
    }, verifyPath);
}

/** @param {string} build @returns {{c: string, cxx: string}} */
function verifyIntelCompilerIdentity(build) {
  return /** @type {{c: string, cxx: string}} */ (verifyIntelCmakeCompiler(build, "LLVM 21",
    { maxBytes: 2 << 20, verifyPath: verifyWindowsBuildPath }));
}

/** Keep the same required compiler, link and runtime cache entries across the two COFF library builds.
 * @param {{tools:{ninja:string}, compilerTools:ReturnType<typeof hostCompilerTools>}} plan */
function hostCacheSettings(plan) {
  const { CMAKE_C_COMPILER, CMAKE_CXX_COMPILER, CMAKE_LINKER, CMAKE_AR, CMAKE_RANLIB } = plan.compilerTools;
  return { CMAKE_C_COMPILER, CMAKE_CXX_COMPILER, CMAKE_LINKER, CMAKE_AR, CMAKE_RANLIB,
    CMAKE_MAKE_PROGRAM: plan.tools.ninja, ...hostAbi };
}

function verifyCMakeCache(/** @type {string} */ build, /** @type {ReturnType<typeof windowsLlvmSdkPlan>} */ plan) {
  const file = path.join(build, "CMakeCache.txt");
  checkCMakeCache(readBuildText(file, 2 << 20), { ...hostCacheSettings(plan),
    CMAKE_BUILD_TYPE: "MinSizeRel", CMAKE_PROJECT_TOP_LEVEL_INCLUDES: plan.sourceOptionsFile,
    CMAKE_ASM_MASM_COMPILER: plan.nativeTools["llvm-ml"], CMAKE_ASM_MASM_FLAGS: "/nologo --m64",
    LLVM_ENABLE_PROJECTS: "clang;lld",
    LLVM_TARGETS_TO_BUILD: "AMDGPU;NVPTX;X86", LLVM_ENABLE_EH: "ON", LLVM_ENABLE_RTTI: "ON", LLVM_ENABLE_PLUGINS: "OFF",
    LLVM_BUILD_TOOLS: "OFF", CLANG_BUILD_TOOLS: "OFF", LLD_BUILD_TOOLS: "OFF", BUILD_SHARED_LIBS: "OFF",
    LLVM_BUILD_LLVM_DYLIB: "OFF", LLVM_BUILD_LLVM_C_DYLIB: "OFF", LLVM_LINK_LLVM_DYLIB: "OFF", LIBCLANG_BUILD_STATIC: "ON" },
  "LLVM 21 CMake configuration drifted from its frozen plan: ");
  return file;
}

const writeReceipt = writeBuildReceipt.bind(null, "LLVM 21");

/** @param {string} file @param {string} command @param {string[]} args @param {string} cwd
 * @param {NodeJS.ProcessEnv} environment @param {number} [timeout] */
function runLogged(file, command, args, cwd, environment, timeout = phaseTimeout) {
  const result = spawnLoggedPhase(file, command, args, cwd, environment, timeout);
  checkCommand(result, "Windows LLVM 21 phase failed; inspect " + file);
}

function llvmEnvironment(/** @type {NodeJS.ProcessEnv} */ environment) {
  const env = windowsToolEnvironment(environment);
  for (const key of [ "CC", "CXX", "CMAKE_PREFIX_PATH", "CMAKE_TOOLCHAIN_FILE", "CMAKE_GENERATOR",
    "CMAKE_MAKE_PROGRAM", "PKG_CONFIG_PATH" ]) { delete env[key]; }
  return env;
}

/** Inventory compiler headers in receipt order, including package symlinks as leaves.
 * @param {string} source @param {string} [label] @returns {string[]} */
function directoryFiles(source, label = "LLVM 21 include") {
  /** @type {string[]} */ const files = [];
  for (const { entry, file } of buildTree(source)) {
    if (entry.isDirectory()) { continue; }
    if (!entry.isFile() && !entry.isSymbolicLink()) { throw new Error("Invalid " + label + " input: " + file); }
    files.push(file);
    if (files.length > 65536) { throw new Error(label + " inventory exceeds bounds"); }
  }
  return files;
}

/** Configure fingerprints the base before generation. Audit selects both sets from the same manifest.
 * @param {string} descriptorFile @param {string} archive @param {ReturnType<typeof windowsLlvmSdkPlan>} plan */
function windowsLlvmConfiguredInputFiles(descriptorFile, archive, plan) {
  const { tools, windowsSdk } = validateWindowsLlvmSdkConfig(readBuildJson(descriptorFile));
  const source = tools.clangResourceInclude;
  ensure(fs.lstatSync(source).isDirectory(), "LLVM 21 include root is not a real directory: " + source);
  const includeFiles = directoryFiles(source), virtual = sdkHeaders(windowsSdk);
  const base = [ descriptorFile, archive, tarTool, plan.tools.cmake, plan.tools.ninja, tools.clangCl, tools.lldLink,
    windowsSdk.overlay, ...Object.values(plan.nativeTools), ...virtual.map(([ , file ]) => file), ...includeFiles,
    ...sdkLibraries(windowsSdk), producerFile, ...recipeHelpers ];
  return { base, generated: {
    plan: path.join(plan.output, "plan.json"), archiveCopy: plan.archiveCopy, overlay: plan.overlay,
    ruleOverride: plan.ruleOverride, toolchainFile: plan.toolchainFile, sourceOptionsFile: plan.sourceOptionsFile }};
}

/** The build graph is part of the admission: Ninja rules and both compiler identities must still be byte-for-byte
 * current when a downstream SDK consumes the archive set. @param {ReturnType<typeof windowsLlvmSdkPlan>} plan */
function windowsLlvmConfiguredFiles(plan) {
  const identity = verifyIntelCompilerIdentity(plan.build);
  const files = [ path.join(plan.build, "CMakeCache.txt"), path.join(plan.build, "build.ninja"),
    path.join(plan.build, "CMakeFiles", "rules.ninja"), path.join(plan.build, "compile_commands.json"), identity.c, identity.cxx,
    plan.sourceOptionsFile ];
  verifyWindowsSourceOptionsFile(plan);
  for (const file of files) {
    if (file !== plan.sourceOptionsFile) { verifyWindowsBuildPath(plan.build, file, "file"); }
  }
  return buildFileInputs(files);
}

/** Ensure selected archive artifacts stay as ordinary files inside the original Ninja cache.
 * @param {string} build @param {StaticTarget[]} targets @param {boolean} [allowMissing] */
function verifyWindowsTargetPaths(build, targets, allowMissing = false) {
  for (const target of targets) { verifyWindowsBuildPath(build, target.artifact, "file", allowMissing); }
}

/** Create a source/tool/config-bound configure receipt from a fresh extraction of the pinned archive.
 * @param {string} descriptorFile @param {string} archive @param {string} output
 * @param {{cmake: string, ninja: string}} tools @param {number} jobs @param {NodeJS.ProcessEnv} environment */
function configureWindowsLlvmSdk(descriptorFile, archive, output, tools, jobs, environment = process.env) {
  ensure(process.platform === "linux" && environment["MOM_AOT_BUILD_ONLY"] === "1", "Windows LLVM 21 cross-build requires Linux and MOM_AOT_BUILD_ONLY=1");
  const descriptor = validateWindowsLlvmSdkConfig(readBuildJson(descriptorFile)), plan = windowsLlvmSdkPlan(descriptor, archive, output, tools, jobs);
  freshCanonicalOutput(output, "Windows LLVM 21 output", [ repo, path.dirname(archive), descriptor.windowsSdk.sourceRoot,
    ...descriptor.windowsSdk.libraryRoots, path.dirname(descriptor.tools.clangCl), path.dirname(descriptor.tools.lldLink) ], { checkPath: literal });
  const cleanEnvironment = llvmEnvironment(environment),
    cmakeVersion = runChecked(tools.cmake, [ "--version" ], { cwd: repo, env: cleanEnvironment, timeout: 30000, maxBuffer: 1 << 16 },
      "Windows LLVM 21 could not verify its selected CMake version");
  verifyCmakeVersion((cmakeVersion.stdout || "") + (cmakeVersion.stderr || ""));
  ensure(fileHash(archive) === archiveSha256, "Windows LLVM 21 source archive SHA256 mismatch");
  const configuredInputFiles = windowsLlvmConfiguredInputFiles(descriptorFile, archive, plan),
    fingerprints = buildFileInputs(configuredInputFiles.base), planFile = configuredInputFiles.generated.plan,
    resultFile = path.join(output, "result.json"), build = plan.build;
  fs.mkdirSync(output, { mode: 0o700 });
  const producerSnapshotFile = path.join(output, "producer-snapshot.js");
  copyVerifiedFile(producerFile, producerSnapshotFile, fingerprints[producerFile] || "", "Windows LLVM 21 configure producer snapshot");
  const producerSnapshot = evidenceFile(producerSnapshotFile);
  fs.mkdirSync(plan.source, { mode: 0o700 });
  copyVerifiedFile(archive, plan.archiveCopy, archiveSha256, "Pinned LLVM 21 archive");
  const catalog = verifyArchiveCatalog(plan.archiveCopy);
  const members = [ ...sourceDirectories.map(name => "llvm-project-21.1.8.src/" + name + "/"), "llvm-project-21.1.8.src/LICENSE.TXT" ];
  runLogged(path.join(output, "extract.log"), plan.tarTool,
    [ "-xJf", plan.archiveCopy, "--directory", plan.source, "--strip-components=1", "--no-same-owner", "--no-same-permissions", "--", ...members ],
    output, cleanEnvironment, 1200000);
  ensure(fileHash(plan.archiveCopy) === archiveSha256 && fileHash(archive) === archiveSha256, "Pinned LLVM 21 archive changed during extraction");
  const sourceState = llvmSourceSnapshot(plan.source);
  writeToolchain(plan, plan.overlayText);
  fs.writeFileSync(plan.sourceOptionsFile, plan.sourceOptionsText, { flag: "wx", mode: 0o600 });
  const query = path.join(build, ".cmake", "api", "v1", "query", "codemodel-v2");
  fs.mkdirSync(path.dirname(query), { recursive: true });
  fs.writeFileSync(query, "", { flag: "wx" });
  const savedPlan = { descriptorFile, archive, source: plan.source, output, tools: { ...tools }, jobs,
    sourceOptionsFile: plan.sourceOptionsFile, sourceOptionsText: plan.sourceOptionsText };
  writeJsonExclusive(planFile, savedPlan);
  for (const file of Object.values(configuredInputFiles.generated)) { fingerprints[file] = fileHash(file); }
  const recipeSha256 = recipeHash(plan, sourceState, catalog);
  const receipt = { version: 1, role: plan.role, runId: randomUUID(), stage: "configuring", plan: savedPlan,
    planSha256: fileHash(planFile), sourceState, catalog, fingerprints, recipeSha256, configure: plan.configure,
    producerSnapshot, ...buildScopes.uncompiled };
  writeReceipt(resultFile, receipt);
  runLogged(path.join(output, "configure.log"), tools.cmake, plan.configure.slice(1), repo, cleanEnvironment, 1200000);
  const compilerIdentity = verifyIntelCompilerIdentity(build), targets = llvmStaticArchiveTargets(build, plan.source);
  const targetGraph = verifyBuildPhases(build);
  verifyCMakeCache(build, plan);
  const sourceOptions = verifyWindowsSourceOptionsFile(plan), { hostSourceFlag, compileCommands } = verifyWindowsLlvmCompileCommands(build, plan.source);
  const configuredFiles = windowsLlvmConfiguredFiles(plan);
  ensure(configuredFiles[compileCommands.path] === compileCommands.sha256,
    "Windows LLVM compile commands changed during configuration");
  const result = { ...receipt, stage: "configured", compilerIdentity, targets, phases: targetGraph.phases,
    sourceOptions, hostSourceFlag, configuredFiles, compileCommandsSha256: compileCommands.sha256,
    outputs: llvmBuildOutputs(build) };
  ensure(isDeepStrictEqual(sourceState, llvmSourceSnapshot(plan.source)) && hashesMatch(fingerprints) &&
    fileHash(archive) === archiveSha256, "LLVM 21 source or frozen input changed during CMake configuration");
  writeReceipt(resultFile, result, true);
  return result;
}

/** @param {ReturnType<typeof windowsLlvmSdkPlan>} plan @param {SourceState} sourceState @param {ArchiveCatalog} catalog */
function recipeHash(plan, sourceState, catalog) {
  return sha256Text(JSON.stringify({ configure: plan.configure, toolchain: plan.toolchain,
    rules: plan.ruleOverrideText, overlay: plan.overlayText, sourceOptionsFile: plan.sourceOptionsFile,
    sourceOptionsText: plan.sourceOptionsText, sourceState, catalog }));
}

/** @param {string} output @param {NodeJS.ProcessEnv} environment @param {string} stage */
function loadWindowsLlvmState(output, environment, stage) {
  ensure(process.platform === "linux" && environment["MOM_AOT_BUILD_ONLY"] === "1",
    "Windows LLVM 21 " + stage + " requires Linux and MOM_AOT_BUILD_ONLY=1");
  ensure(literal(output) && path.normalize(output) === output && fs.realpathSync(output) === output,
    "Select a canonical Windows LLVM 21 output directory");
  const receiptFile = path.join(output, "result.json"), currentFile = path.join(output, "result-current.json"),
    admissionFile = path.join(output, "admitted.json"), objectsFile = path.join(output, "admitted-objects.json"),
    receipt = /** @type {WindowsLlvmReceipt} */ (readBuildJson(receiptFile));
  const saved = receipt.plan;
  ensure(saved && saved.output === output, "Windows LLVM 21 configured receipt is missing its plan");
  const plan = windowsLlvmSdkPlan(readBuildJson(saved.descriptorFile), saved.archive, output, saved.tools, saved.jobs);
  return { receipt, plan, receiptFile, currentFile, admissionFile, objectsFile };
}

/** @param {WindowsLlvmReceipt} receipt @param {ReturnType<typeof windowsLlvmSdkPlan>} plan
 * @param {Record<string, string>} [expectedOutputs] */
function verifySession(receipt, plan, expectedOutputs = receipt.outputs) {
  verifyWindowsCacheRoots(plan);
  for (const file of Object.keys(receipt.configuredFiles || {})) {
    if (file === plan.sourceOptionsFile) { verifyWindowsSourceOptionsFile(plan); } else { verifyWindowsBuildPath(plan.build, file, "file"); }
  }
  verifyWindowsBuildPath(plan.build, path.join(plan.build, "compile_commands.json"), "file");
  const planExpected = { descriptorFile: receipt.plan.descriptorFile, archive: plan.archive, source: plan.source,
    output: plan.output, tools: plan.tools, jobs: plan.jobs, sourceOptionsFile: plan.sourceOptionsFile, sourceOptionsText: plan.sourceOptionsText };
  const mismatch = "Windows LLVM 21 same-run phase receipt is missing or does not match its frozen plan";
  checkFields(receipt, { version: 1, role: plan.role, stage: "configured", ...buildScopes.buildOnly,
    plan: planExpected }, mismatch);
  ensure(receipt.compiled !== true && receipt.runId && receipt.fingerprints && receipt.outputs &&
    Array.isArray(receipt.targets) && Array.isArray(receipt.phases) && receipt.sourceState && receipt.catalog, mismatch);
  if (!windowsBuildInputsCurrent(receipt.fingerprints)) { throw new Error("Windows LLVM 21 input changed; do not restamp or resume"); }
  verifyEvidenceFile(receipt.producerSnapshot, "configure producer");
  ensure(receipt.fingerprints[producerFile] === receipt.producerSnapshot.sha256,
    "Windows LLVM 21 producer snapshot does not match the configure input");
  ensure(fileHash(path.join(plan.output, "plan.json")) === receipt.planSha256 &&
    isDeepStrictEqual(llvmBuildOutputs(plan.build), expectedOutputs),
  "Windows LLVM 21 build outputs changed since the last completed phase; use a new output directory");
  ensure(isDeepStrictEqual(receipt.sourceOptions, verifyWindowsSourceOptionsFile(plan)) &&
    isDeepStrictEqual(receipt.hostSourceFlag, verifyWindowsLlvmCompileCommands(plan.build, plan.source).hostSourceFlag),
  "Windows LLVM 21 source-specific host option is missing or changed");
  if (!isDeepStrictEqual(llvmSourceSnapshot(plan.source), receipt.sourceState)) { throw new Error("LLVM 21 sources changed between build phases"); }
  if (receipt.recipeSha256 !== recipeHash(plan, receipt.sourceState, receipt.catalog) ||
      !isDeepStrictEqual(receipt.phases, buildPhases)) { throw new Error("Windows LLVM 21 recipe or phase list changed; use a new output directory"); }
}

/** @param {string} output @param {WindowsLlvmReceipt} receipt @param {ReturnType<typeof windowsLlvmSdkPlan>} plan
 * @returns {BuildCheckpoint} */
function readBuildCheckpoint(output, receipt, plan) {
  const file = path.join(output, "build-state.json");
  const state = fs.existsSync(file) ? /** @type {BuildCheckpoint} */ (readBuildJson(file)) : undefined;
  const identity = { version: 1, role: "windows-llvm21-build-checkpoint", runId: receipt.runId,
    configuredReceipt: evidenceFile(path.join(output, "result.json")), producerSnapshot: receipt.producerSnapshot };
  if (state === undefined) {
    return { ...identity, nextPhase: 0, completedPhases: [], phaseProofs: [], outputs: receipt.outputs, stage: "configured" };
  }
  const invalid = "Windows LLVM 21 build checkpoint is invalid or terminal; use a new output directory";
  checkFields(state, identity, invalid);
  const { nextPhase, completedPhases, phaseProofs } = state;
  ensure(Number.isInteger(nextPhase) && nextPhase >= 0 && nextPhase <= buildPhases.length &&
    Array.isArray(completedPhases) && Array.isArray(phaseProofs) &&
    completedPhases.length === nextPhase && phaseProofs.length === nextPhase &&
    isDeepStrictEqual(completedPhases, buildPhases.slice(0, nextPhase).map(row => row.name)) &&
    state.stage === (nextPhase === 0 ? "configured" : nextPhase === buildPhases.length ? "built" : "building"), invalid);
  verifyCurrentPhaseProofs(phaseProofs, plan, nextPhase);
  return state;
}

/** @param {string} output @param {WindowsLlvmReceipt} receipt @param {ReturnType<typeof windowsLlvmSdkPlan>} plan
 * @param {BuildCheckpoint} state */
function writeCurrentResult(output, receipt, plan, state) {
  ensure(state.stage === "built" && state.nextPhase === buildPhases.length && Array.isArray(state.phaseProofs) &&
    state.phaseProofs.length === buildPhases.length && receipt.producerSnapshot,
  "Windows LLVM 21 cannot publish a current result before all six phases pass");
  const sourceOptions = verifyWindowsSourceOptionsFile(plan), { hostSourceFlag, compileCommands } = verifyWindowsLlvmCompileCommands(plan.build, plan.source);
  ensure(compileCommands.sha256 === receipt.compileCommandsSha256 &&
    isDeepStrictEqual(sourceOptions, receipt.sourceOptions) && isDeepStrictEqual(hostSourceFlag, receipt.hostSourceFlag),
  "Windows LLVM 21 current result source-option evidence changed after configuration");
  const current = { version: 1, role: "windows-llvm21-current-result", generationId: receipt.runId, output,
    originalReceipt: evidenceFile(path.join(output, "result.json")), producerSnapshot: receipt.producerSnapshot,
    sourceState: receipt.sourceState, inputs: receipt.fingerprints, configuredFiles: receipt.configuredFiles,
    sourceOptions, hostSourceFlag, compileCommands,
    phaseProofs: state.phaseProofs, ...buildScopes.compiled };
  writeReceipt(path.join(output, "result-current.json"), current);
  return current;
}

/** @param {ReturnType<typeof windowsLlvmSdkPlan>} plan @param {BuildPhase} phase */
function buildPhaseCommand(plan, phase) {
  return { phase, command: plan.tools.cmake,
    args: [ "--build", plan.build, "--target", phase.target, "--parallel", String(plan.jobs), "--", "-k", "0" ]};
}

/** @param {string} output @param {WindowsLlvmReceipt} receipt @param {ReturnType<typeof windowsLlvmSdkPlan>} plan
 * @param {BuildPhase} phase @param {NodeJS.ProcessEnv} environment */
function runBuildPhase(output, receipt, plan, phase, environment) {
  const invocation = buildPhaseCommand(plan, phase);
  const logFile = path.join(output, "build-" + phase.name + "-" + receipt.runId + ".log");
  const result = spawnLoggedPhase(logFile, invocation.command, invocation.args, repo, environment, phaseTimeout);
  const record = { ...invocation, status: result.status, signal: result.signal || null,
    ...(result.error ? { error: String(result.error.message) } : {}), pass: !result.error && !result.signal && result.status === 0,
    log: evidenceFile(logFile), ...buildScopes.buildOnly };
  const proofFile = path.join(output, "phase-" + phase.name + "-" + receipt.runId + ".json");
  writeReceipt(proofFile, record);
  return { record, reference: { ...evidenceFile(proofFile), name: phase.name, target: phase.target, log: record.log }};
}

/** Run exactly one named upstream aggregate per invocation. Completed phases can be resumed;
 * interrupted phases have no receipt and cannot be blessed in place.
 * @param {string} output @param {string} phaseName @param {NodeJS.ProcessEnv} environment */
function buildWindowsLlvmSdk(output, phaseName, environment = process.env) {
  if (process.platform !== "linux" || environment["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Windows LLVM 21 build requires Linux and MOM_AOT_BUILD_ONLY=1"); }
  const resultFile = path.join(output, "result.json"), receipt = /** @type {WindowsLlvmReceipt} */ (readBuildJson(resultFile)), saved = receipt.plan;
  if (!saved || typeof saved.descriptorFile !== "string") { throw new Error("Windows LLVM 21 configure receipt is missing its source descriptor"); }
  const plan = windowsLlvmSdkPlan(readBuildJson(saved.descriptorFile), saved.archive, saved.output, saved.tools, saved.jobs);
  const checkpoint = readBuildCheckpoint(output, receipt, plan);
  verifySession(receipt, plan, checkpoint.outputs);
  if (![ "configured", "building" ].includes(String(checkpoint.stage))) { throw new Error("Select a completed LLVM 21 configure phase before building"); }
  const configFiles = receipt.configuredFiles;
  ensure(configFiles && hashesMatch(configFiles) &&
    fileHash(path.join(plan.build, "compile_commands.json")) === receipt.compileCommandsSha256,
  "LLVM 21 configure, compile database or CMake target graph changed");
  const phases = receipt.phases, selected = phases[checkpoint.nextPhase];
  ensure(selected && selected.name === phaseName && buildPhases.some(row => row.name === phaseName),
    "Select the next named LLVM 21 aggregate phase in order");
  const { record, reference } = runBuildPhase(output, receipt, plan, selected, llvmEnvironment(environment));
  const nextPhase = checkpoint.nextPhase + 1, completedPhases = [ ...checkpoint.completedPhases, phaseName ];
  const phaseProofs = [ ...checkpoint.phaseProofs, reference ];
  const outputs = llvmBuildOutputs(plan.build);
  verifyWindowsTargetPaths(plan.build, receipt.targets, true);
  const inputsCurrent = isDeepStrictEqual(llvmSourceSnapshot(plan.source), receipt.sourceState) &&
    hashesMatch(receipt.fingerprints) && hashesMatch(configFiles);
  const noPeTools = !Object.keys(outputs).some(name => /\.(?:exe|dll)$/i.test(name));
  const phasePass = record.pass && inputsCurrent && noPeTools;
  const nextCheckpoint = { ...checkpoint, nextPhase, completedPhases, phaseProofs, outputs,
    stage: /** @type {BuildCheckpoint["stage"]} */ (phasePass ? (nextPhase === phases.length ? "built" : "building") : "failed"),
    ...(phasePass ? {} : { error: !record.pass ? (record.error || (record.signal ? "signal " + record.signal : "exit " + record.status)) :
      !inputsCurrent ? "LLVM 21 source, tool inputs or configure outputs changed during a build phase" : "unexpected PE tool or DLL in build output" }) };
  writeReceipt(path.join(output, "build-state.json"), nextCheckpoint, true);
  if (!record.pass) { throw new Error("Windows LLVM 21 phase failed; inspect " + reference.log.path); }
  if (!inputsCurrent) { throw new Error("LLVM 21 inputs or configure outputs changed during a build phase"); }
  if (!noPeTools) { throw new Error("Windows LLVM 21 aggregate produced a target executable or DLL"); }
  if (nextCheckpoint.stage === "built") {
    verifyWindowsTargetPaths(plan.build, receipt.targets);
    writeCurrentResult(output, receipt, plan, nextCheckpoint);
  }
  return nextCheckpoint;
}

/** @param {string} build @param {string} failure */
function outputNameProof(build, failure) {
  ensure(literal(build) && fs.lstatSync(build).isDirectory(), "Select a real LLVM 21 build directory");
  const names = compilerOutputInventory(build, true).names.sort();
  ensure(!names.some(name => /\.(?:exe|dll)$/i.test(name)), failure);
  return { count: names.length, sha256: sha256Text(JSON.stringify(names)) };
}

/** Return a stable path/hash record for one generated evidence file. @param {string} file */
function evidenceFile(file) { return { path: file, sha256: fileHash(file) }; }

/** @typedef {{path: string, sha256: string}} EvidenceFile */
/** @typedef {EvidenceFile & {name: string, target: string, log: EvidenceFile}} CurrentPhaseProof */
/** @typedef {{version: number, role: string, runId: string, configuredReceipt: EvidenceFile, producerSnapshot: EvidenceFile,
 * nextPhase: number, completedPhases: string[], phaseProofs: CurrentPhaseProof[], outputs: Record<string, string>,
 * stage: "configured" | "building" | "built" | "failed", error?: string}} BuildCheckpoint */
/** @typedef {{version: number, role: string, generationId: string, output: string, originalReceipt: EvidenceFile,
 * producerSnapshot: EvidenceFile, sourceState: SourceState, inputs: Record<string, string>, configuredFiles: Record<string, string>,
 * sourceOptions: EvidenceFile, hostSourceFlag: {path: string, flag: string, compileCommands: number},
 * compileCommands: {path: string, sha256: string, count: number}, phaseProofs: CurrentPhaseProof[], buildOnly: boolean,
 * compiled: boolean, executed: boolean, publicationQualified: boolean}} CurrentLlvmResult */
/** @typedef {{version: number, generationId: string, sourceState: SourceState,
 * objects: ReturnType<typeof auditWindowsLlvmArchives>["objects"]}} WindowsLlvmObjectProof */
/** @typedef {{version: number, role: string, generationId: string, originalReceipt: EvidenceFile, currentResult: EvidenceFile,
 * sourceState: SourceState, producerSnapshot: EvidenceFile, phaseProofs: CurrentPhaseProof[], configuredFiles: Record<string, string>,
 * sourceOptions: EvidenceFile, hostSourceFlag: {path: string, flag: string, compileCommands: number},
 * compileCommands: {path: string, sha256: string, count: number}, archiveCount: number,
 * archives: ReturnType<typeof auditWindowsLlvmArchives>["archives"], objectProof: EvidenceFile & {count: number},
 * compilerAbi: Record<string, {count: number, compilerIdentity: string, abiSha256: string[]}>,
 * outputInventory: {count: number, sha256: string}, buildOnly: boolean, compiled: boolean, executed: boolean,
 * publicationQualified: boolean}} WindowsLlvmAdmission */

/** Accept only explicit, immutable evidence references; generation layout belongs to the runner.
 * @param {unknown} value @param {string} label @returns {EvidenceFile} */
function verifyEvidenceFile(value, label) {
  const record = /** @type {EvidenceFile | null} */ (value);
  ensure(record && literal(record.path) && path.normalize(record.path) === record.path && isSha256(record.sha256),
    "Invalid Windows LLVM 21 " + label + " reference");
  const ref = /** @type {EvidenceFile} */ (record), stat = existingEntry(ref.path);
  ensure(stat && isPlainFile(stat) && fileHash(ref.path) === ref.sha256,
    "Windows LLVM 21 " + label + " changed: " + ref.path);
  return ref;
}

/** @param {CurrentPhaseProof[]} phaseProofs @param {ReturnType<typeof windowsLlvmSdkPlan>} plan @param {number} [phaseCount] */
function verifyCurrentPhaseProofs(phaseProofs, plan, phaseCount = buildPhases.length) {
  ensure(Array.isArray(phaseProofs) && phaseProofs.length === phaseCount,
    "Windows LLVM 21 current result omitted one or more build phases");
  for (const [ index, phase ] of buildPhases.slice(0, phaseCount).entries()) {
    const reference = phaseProofs[index];
    if (!reference || reference.name !== phase.name || reference.target !== phase.target) { throw new Error("Windows LLVM 21 phase order changed"); }
    const proof = verifyEvidenceFile(reference, phase.name + " phase proof");
    const invalid = "Windows LLVM 21 phase proof is incomplete or unsuccessful: " + phase.name;
    const record = checkFields(readBuildJson(proof.path), { ...buildPhaseCommand(plan, phase), status: 0,
      signal: null, pass: true, ...buildScopes.buildOnly }, invalid);
    ensure(!record["error"] && isDeepStrictEqual(verifyEvidenceFile(reference.log, phase.name + " log"),
      verifyEvidenceFile(record["log"], phase.name + " phase log")), invalid);
  }
}

/** Verify the current-run record without depending on a runner's private generation directory. @param {string} output
 * @param {WindowsLlvmReceipt} receipt @param {ReturnType<typeof windowsLlvmSdkPlan>} plan */
function verifyWindowsLlvmCurrentResult(output, receipt, plan) {
  verifyWindowsCacheRoots(plan);
  const configuredFiles = windowsLlvmConfiguredFiles(plan), { hostSourceFlag, compileCommands } = verifyWindowsLlvmCompileCommands(plan.build, plan.source);
  const resultFile = path.join(output, "result-current.json"), current = /** @type {CurrentLlvmResult} */ (readBuildJson(resultFile)),
    mismatch = "Windows LLVM 21 current result does not match its original configured receipt or build graph";
  checkFields(current, { version: 1, role: "windows-llvm21-current-result", output, ...buildScopes.compiled,
    originalReceipt: evidenceFile(path.join(output, "result.json")),
    sourceState: receipt.sourceState, sourceOptions: verifyWindowsSourceOptionsFile(plan), hostSourceFlag, compileCommands,
    configuredFiles }, mismatch);
  checkFields(receipt, { stage: "configured", ...buildScopes.buildOnly,
    sourceOptions: current.sourceOptions, hostSourceFlag, compileCommandsSha256: compileCommands.sha256 }, mismatch);
  ensure(/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(current.generationId) && receipt.compiled !== true, mismatch);
  verifyEvidenceFile(current.producerSnapshot, "frozen producer");
  if (!isDeepStrictEqual(llvmSourceSnapshot(plan.source), current.sourceState)) { throw new Error("LLVM 21 source tree changed after compilation"); }
  verifyCMakeCache(plan.build, plan);
  const recordedInputs = current.inputs;
  const { base, generated } = windowsLlvmConfiguredInputFiles(receipt.plan.descriptorFile, plan.archive, plan);
  ensure(recordedInputs && Object.hasOwn(recordedInputs, producerFile) && recordedInputs[producerFile] === current.producerSnapshot.sha256,
    "Windows LLVM 21 selected inputs are not bound to the frozen producer");
  // Bind the producer to its verified snapshot, even if the checkout has moved on.
  const selectedInputs = buildFileInputs([ ...base, ...Object.values(generated) ].filter(file => file !== producerFile));
  selectedInputs[producerFile] = current.producerSnapshot.sha256;
  if (!isDeepStrictEqual(recordedInputs, selectedInputs)) { throw new Error("Windows LLVM 21 selected source or tool input changed"); }
  verifyCurrentPhaseProofs(current.phaseProofs, plan);
  const targets = llvmStaticArchiveTargets(plan.build, plan.source);
  ensure(targets.length === expectedStaticArchiveCount && isDeepStrictEqual(targets, receipt.targets),
    "Windows LLVM 21 configured static target graph changed");
  return { current, resultFile, targets };
}

/** Summarize ABI classes while each admitted object retains its detailed ABI digest. */
function windowsLlvmCompilerAbi(/** @type {ReturnType<typeof auditWindowsLlvmArchives>["objects"]} */ objects) {
  return Object.fromEntries([ ...new Set(objects.map(row => row.language)) ].sort().map(language => {
    const rows = objects.filter(row => row.language === language), first = rows[0];
    if (!first) { throw new Error("Windows LLVM 21 compiler ABI class is empty"); }
    return [ language, { count: rows.length, compilerIdentity: first.compilerIdentity,
      abiSha256: [ ...new Set(rows.map(row => row.abiSha256)) ].sort() }];
  }));
}

/** Shared admission header fields binding current-result evidence to the COFF admission receipt.
 * @param {CurrentLlvmResult} current @param {string} currentFile */
function windowsLlvmAdmissionBase(current, currentFile) {
  return { version: 1, role: "windows-llvm21-static-host-admission", generationId: current.generationId,
    originalReceipt: current.originalReceipt, currentResult: evidenceFile(currentFile),
    producerSnapshot: current.producerSnapshot, sourceState: current.sourceState, phaseProofs: current.phaseProofs,
    configuredFiles: current.configuredFiles, sourceOptions: current.sourceOptions, hostSourceFlag: current.hostSourceFlag,
    compileCommands: current.compileCommands, archiveCount: expectedStaticArchiveCount,
    ...buildScopes.compiled };
}

/** Create the COFF archive/object receipt from the current result record; result.json is preserved.
 * @param {string} output @param {NodeJS.ProcessEnv} [environment] */
function auditWindowsLlvmAdmission(output, environment = process.env) {
  const { receipt, plan, receiptFile, currentFile, admissionFile, objectsFile } =
    loadWindowsLlvmState(output, environment, "audit");
  ensure(![ admissionFile, objectsFile, admissionFile + ".next", objectsFile + ".next" ].some(file => fs.existsSync(file)),
    "Windows LLVM 21 admission already exists; do not restamp it");
  verifyWindowsCacheRoots(plan);
  if (!fs.existsSync(currentFile)) {
    const checkpoint = readBuildCheckpoint(output, receipt, plan);
    ensure(checkpoint.stage === "built" && isDeepStrictEqual(checkpoint.outputs, llvmBuildOutputs(plan.build)),
      "Windows LLVM 21 audit needs a complete successful six-phase checkpoint");
    writeCurrentResult(output, receipt, plan, checkpoint);
  }
  const { current } = verifyWindowsLlvmCurrentResult(output, receipt, plan);
  const outputInventory = outputNameProof(plan.build, "Windows LLVM 21 output contains a PE tool or DLL");
  const audited = auditWindowsLlvmArchives(plan, receipt.targets);
  ensure(audited.archives.length === expectedStaticArchiveCount && audited.objects.length, "Windows LLVM 21 archive closure is incomplete");
  writeReceipt(objectsFile, { version: 1, generationId: current.generationId, sourceState: current.sourceState, objects: audited.objects });
  const admission = { ...windowsLlvmAdmissionBase(current, currentFile), archives: audited.archives,
    objectProof: { ...evidenceFile(objectsFile), count: audited.objects.length }, compilerAbi: windowsLlvmCompilerAbi(audited.objects),
    outputInventory };
  writeReceipt(admissionFile, admission);
  return { receipt, admission, receiptFile, admissionFile, objectsFile };
}

/** Re-derive the real Ninja object closure and verify every admitted object/archive byte.
 * @param {string} output @param {NodeJS.ProcessEnv} [environment] */
function verifyWindowsLlvmAdmission(output, environment = process.env) {
  const { receipt, plan, receiptFile, currentFile, admissionFile, objectsFile } =
    loadWindowsLlvmState(output, environment, "admission");
  const checkpoint = readBuildCheckpoint(output, receipt, plan);
  ensure(checkpoint.stage === "built", "Windows LLVM 21 admission needs a complete successful build checkpoint");
  // The configure snapshot predates compiled objects; only the completed checkpoint can
  // describe a built cache. Recheck its phase proofs and bytes, never the old empty tree.
  verifySession(receipt, plan, checkpoint.outputs);
  const { current, targets } = verifyWindowsLlvmCurrentResult(output, receipt, plan),
    admission = /** @type {WindowsLlvmAdmission} */ (readBuildJson(admissionFile)),
    objects = /** @type {WindowsLlvmObjectProof} */ (readBuildJson(objectsFile));
  const mismatch = "Windows LLVM 21 current-result and admission records do not form one proof";
  checkFields(admission, windowsLlvmAdmissionBase(current, currentFile), mismatch);
  checkFields(objects, { version: 1, generationId: current.generationId, sourceState: current.sourceState }, mismatch);
  ensure(Array.isArray(admission.archives) && admission.archives.length === expectedStaticArchiveCount &&
    Array.isArray(objects.objects) && objects.objects.length === admission.objectProof.count &&
    isDeepStrictEqual(admission.objectProof, { ...evidenceFile(objectsFile), count: objects.objects.length }), mismatch);
  const outputInventory = outputNameProof(plan.build, "Windows LLVM 21 output tree contains a PE tool or DLL");
  ensure(isDeepStrictEqual(outputInventory, admission.outputInventory),
    "Windows LLVM 21 output name inventory changed from its admitted checkpoint");
  const audited = auditWindowsLlvmArchives(plan, targets);
  ensure(isDeepStrictEqual(audited.archives, admission.archives) && isDeepStrictEqual(audited.objects, objects.objects) &&
    isDeepStrictEqual(windowsLlvmCompilerAbi(audited.objects), admission.compilerAbi),
  "Windows LLVM 21 archive, object or compiler ABI proof changed");
  return { receipt, admission, receiptFile, admissionFile, objectsFile };
}

/** The archive and SDK consumers reconstitute these exact files from the producer output. */
function hostBuildPaths(/** @type {string} */ output) {
  return { build: path.join(output, "build"), overlay: path.join(output, "windows-sdk-vfs.json"),
    ruleOverride: path.join(output, "intel-link-rules.cmake"), toolchainFile: path.join(output, "toolchain.cmake") };
}

/** @param {{clangCl:string,lldLink:string}} tools @param {Record<"llvm-lib"|"llvm-ranlib",string>} native */
function hostCompilerTools(tools, native) {
  return { CMAKE_C_COMPILER: tools.clangCl, CMAKE_CXX_COMPILER: tools.clangCl,
    CMAKE_LINKER: tools.lldLink, CMAKE_AR: native["llvm-lib"], CMAKE_RANLIB: native["llvm-ranlib"] };
}

/** Derive executable paths in declaration order, retaining the tool names in the plan type.
 * @template {string} T @param {string} bin @param {T[]} names @returns {Record<T,string>} */
function nativeToolPaths(bin, ...names) {
  return /** @type {Record<T,string>} */ (Object.fromEntries(names.map(name => [ name, path.join(bin, name) ])));
}

/** A refreshed target may still use the original configured tree.
 * @param {ReturnType<typeof verifyWindowsLlvmAdmission>} llvm */
function windowsHostComponentLlvmLayout(llvm) {
  const { source, output } = llvm.receipt.plan;
  return { source, build: path.join(output, "build") };
}

/** @param {string} target @param {{source:string,build:string} | undefined} layout @param {string} label */
function targetLlvmLayout(target, layout, label) {
  const source = layout?.source || path.join(target, "source"), build = layout?.build || path.join(target, "build");
  ensure(hostLiteral(source) && hostLiteral(build) && (!layout || hasExactBuildFields(layout, [ "build", "source" ])),
    label + " needs the admitted LLVM source/build layout");
  return { source, build };
}

/** Host projects require normalized paths in addition to LLVM's literal CMake syntax.
 * @param {unknown} value @returns {value is string} */
function hostLiteral(value) { return literal(value) && path.normalize(value) === value; }

function deviceSourceName(/** @type {string} */ name) {
  return !name.startsWith("/") && name.split("/").every(part => part && part !== "." && part !== "..");
}

/** The descriptor, CMake argv and subsequent cache checks must use the same ordered definitions.
 * @param {{cmake:string,ninja:string}} tools @param {string} source @param {string} build @param {string} toolchain
 * @template T @param {T & Record<string,string>} extra */
function hostNinjaPlan(tools, source, build, toolchain, extra) {
  const definitions = { CMAKE_TOOLCHAIN_FILE: toolchain, CMAKE_MAKE_PROGRAM: tools.ninja, CMAKE_BUILD_TYPE: "Release",
    CMAKE_EXPORT_COMPILE_COMMANDS: "ON", CMAKE_SUPPRESS_REGENERATION: "ON", CMAKE_MSVC_RUNTIME_LIBRARY: "MultiThreaded",
    CMAKE_TRY_COMPILE_CONFIGURATION: "Release", ...extra };
  return { definitions, configure: [ tools.cmake, "-S", source, "-B", build, "-G", "Ninja", ...cmakeDefinitions(definitions) ]};
}

/** Inventory immediate native-tool libraries, not target application libraries. Incomplete
 * SDK exports can retain dangling aliases; ignore only those aliases, never loader payloads,
 * escaping links, permission failures or link cycles. Callers still probe every required tool.
 * @param {string[]} roots @param {string} label @returns {string[]} */
function nativeRuntimeLibraries(roots, label) {
  if (!roots.length) { throw new Error(label + " native LLVM runtime roots are empty"); }
  const files = [];
  for (const directory of roots) {
    const stat = fs.lstatSync(directory, { throwIfNoEntry: false });
    if (!stat?.isDirectory() || fs.realpathSync(directory) !== directory) {
      throw new Error(label + " native LLVM runtime root is not a canonical directory: " + directory);
    }
    const entries = fs.readdirSync(directory, { withFileTypes: true }).filter(entry => /\.so(?:\.\d+)*$/.test(entry.name));
    // A canonical SDK lib directory may be empty when its tools use only OS loader libraries.
    if (entries.length > 4096) { throw new Error(label + " native LLVM runtime root exceeds the shared-library bound: " + directory); }
    const root = fs.realpathSync(directory) + path.sep, before = files.length;
    for (const entry of entries) {
      const file = path.join(directory, entry.name);
      let target;
      try { target = fs.realpathSync(file); } catch (error) {
        if (entry.isSymbolicLink() && error instanceof Error && /** @type {NodeJS.ErrnoException} */ (error).code === "ENOENT" &&
            fs.lstatSync(file, { throwIfNoEntry: false })?.isSymbolicLink()) { continue; }
        throw error;
      }
      if ((!entry.isFile() && !entry.isSymbolicLink()) || !target.startsWith(root) || !fs.statSync(file).isFile()) {
        throw new Error(label + " native LLVM runtime library escapes its selected root: " + file);
      }
      files.push(file);
    }
    if (entries.length && files.length === before) { throw new Error(label + " native LLVM runtime root has no available shared libraries: " + directory); }
  }
  return files;
}

/** Strip caller-controlled cross-build and loader settings before restoring the admitted runtime paths.
 * @param {NodeJS.ProcessEnv} env @param {string[]} roots @param {RegExp} component */
function hostEnvironment(env, roots, component) {
  for (const key of Object.keys(env)) {
    if (/^(?:CMAKE_|LLVM_|CLANG_|HIP|ROCM_|CC$|CXX$|AR$|RC$|MAKEFLAGS$|NINJAFLAGS$|PKG_CONFIG_PATH$|GIT_)/i.test(key) ||
        /^(?:LD_PRELOAD|LD_LIBRARY_PATH|LD_AUDIT|OMP_)/i.test(key) || component.test(key)) { delete env[key]; }
  }
  return Object.assign(env, { GIT_OPTIONAL_LOCKS: "0", GIT_NO_REPLACE_OBJECTS: "1", GIT_TERMINAL_PROMPT: "0",
    GIT_NO_LAZY_FETCH: "1", LD_LIBRARY_PATH: roots.join(path.delimiter) });
}

module.exports = { hostEnvironment, nativeRuntimeLibraries, hostCacheSettings, hostBuildPaths, hostCompilerTools, hostAbi, nativeToolPaths,
  windowsHostComponentLlvmLayout, targetLlvmLayout, hostNinjaPlan, hostLiteral, deviceSourceName,
  directoryFiles, llvmBuildOutputs, sdkHeaders, sdkOverlay,
  hostToolchain, writeToolchain, verifyIntelCmakeCompiler, verifyArchiveCatalog,
  archiveSha256, buildPhases, cmake, commandSwitches, hostCompileSwitches, windowsLlvmSdkPlan, llvmSourceSnapshot,
  llvmStaticArchiveTargets, verifyBuildPhases, auditCompileCommands, verifyIntelCompilerIdentity, verifyCMakeCache,
  configureWindowsLlvmSdk, buildWindowsLlvmSdk, auditWindowsLlvmAdmission,
  windowsLlvmConfiguredInputFiles, windowsLlvmConfiguredFiles,
  verifyWindowsLlvmCompileCommands, verifyWindowsLlvmAdmission };

runCliMain(require.main === module, ([ phase, ...args ]) => {
  if (phase === "configure" && args.length === 6) {
    ensure(args.every(Boolean), "Incomplete Windows LLVM 21 configure arguments");
    const [ descriptor, archive, output, cmake, ninja, jobs ] = /** @type {[string,string,string,string,string,string]} */ (args);
    configureWindowsLlvmSdk(descriptor, archive, output, { cmake, ninja }, Number(jobs));
  } else if (phase === "build" && args.length === 2) {
    ensure(Boolean(args[0] && args[1]), "Incomplete Windows LLVM 21 build arguments");
    buildWindowsLlvmSdk(/** @type {string} */ (args[0]), /** @type {string} */ (args[1]));
  } else if (phase === "audit" && args.length === 1) {
    ensure(Boolean(args[0]), "Missing Windows LLVM 21 audit output");
    auditWindowsLlvmAdmission(/** @type {string} */ (args[0]));
  } else { throw new Error("Usage: build-native-windows-llvm-sdk.js configure /descriptor.json /llvm-project-21.1.8.src.tar.xz /new-output /cmake /ninja /jobs | build /configured-output phase | audit /configured-output"); }
});
