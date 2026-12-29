"use strict";

// Build only the pinned LLVM OpenMP host runtime needed by AdaptiveCpp.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { createHash } = require("node:crypto"), { isDeepStrictEqual } = require("node:util");
const { commandSucceeded, isPlainDirectory, isPlainFile, existingEntry, runArchiveCli, checkBuild, hasExactBuildFields,
  buildPathsOverlap, fileHash, sourceInputs, verifySourceInputs, readBuildJsonSnapshot, boundedInteger, isSha256,
  hasControlChar, bindInputHashes, safeAbsolutePath, isRecord, buildTree, writeJsonExclusive, regularInputFile,
  verifyCMakeCache: checkCMakeCache, sha256Text, spawnLoggedPhase, cmakeDefinitions } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { nativeSdkEnvironment } = require("./build-environment");
const { isStaticArchive, nativeDependencies } = require("./native-audit");
const { archiveName, archiveSha256, tarTool, verifyArchiveCatalog } = require("./native-llvm-sdk");
const { verifyBuildArchives } = require("./fetch-native-sdk-sources");
const { requireLinuxSysroot, linuxSysrootRecord, verifyLinuxSysrootRecord, compilerIdentityText } = require("./native-linux-sysroot");

const repo = path.resolve(__dirname, ".."), sourceRootName = "llvm-project-21.1.8.src";
/** @typedef {"cc" | "cmake" | "cxx" | "ninja" | "readelf" | "tar"} ToolName */
/** @typedef {Record<ToolName, string>} ToolPaths */
/** @typedef {Record<ToolName, {path: string, sha256: string}>} ToolHashes */
/** @typedef {Record<ToolName, {firstLine: string, outputSha256: string}>} ToolVersions */
/** @typedef {{path: string, sha256: string, bytes: number}} FileArtifact */
/** @typedef {{path: string, sha256: string, bytes: number, argvSha256: string}} StageLog */
/** @typedef {{version: number, jobs: number, tools: ToolPaths}} OpenmpConfig */
/** @typedef {ReturnType<typeof openmpSdkPlan>} OpenmpPlan */
/** @typedef {{version: number, role: string, platform: string, output: string,
 * archive: {path: string, sha256: string, bytes: number, catalog: unknown, selectedCatalog: unknown},
 * fetchReceipt: {path: string, sha256: string}, source: {path: string, files: number, entries: number, bytes: number, sha256: string},
 * config: {path: string, sha256: string}, tools: ToolHashes, toolVersions: ToolVersions, recipe: ReturnType<typeof sourceInputs>,
 * plan: OpenmpPlan, buildOutput: FileArtifact, sdk: FileArtifact,
 * smoke: {source: {path: string, sha256: string}, header: {path: string, sha256: string}, object: FileArtifact, binary: FileArtifact,
 *   run: {args: string[], status: number, signal: string | null, env: Record<string, string>, logSha256: string}, dynamicDependencies: string[]},
 * logs: Record<string, StageLog>, sysroot: {baseline: string, receiptSha256: string}, buildOnly: boolean, compiled: boolean, executed: boolean, publicationQualified: boolean}} OpenmpReceipt */
/** @type {readonly ToolName[]} */ const toolNames = Object.freeze([ "cc", "cmake", "cxx", "ninja", "readelf", "tar" ]);
// Parallelism only: the CI and local build envelopes; libomp.a bytes do not depend on it.
const buildJobs = Object.freeze([ 2, 4 ]);
const sourceLeaves = Object.freeze([ "scripts/build-native-openmp-sdk.js", "scripts/build-source-inputs.js", "scripts/build-environment.js",
  "scripts/native-audit.js", "scripts/native-llvm-sdk.js", "scripts/native-linux-sysroot.js" ]);

// Acquisition is admitted separately by exact archive pins and immutable receipt identity.
// Only compilation policy belongs in this recipe; unrelated downloader edits do not change libomp.
function openmpBuildRecipe() { return sourceInputs(repo, [], [ ...sourceLeaves ]); }
const sourceEnvironment = Object.freeze({ PYTHONDONTWRITEBYTECODE: "1" });
const smokeEnvironment = Object.freeze({ LD_LIBRARY_PATH: "/nonexistent", OMP_NUM_THREADS: "4", OMP_DYNAMIC: "FALSE", OMP_THREAD_LIMIT: "4" });
const sourceByteLimit = 1 << 30, sourceFileLimit = 100000, sourceEntryLimit = 200000,
  archiveMemberLimit = 250000, archiveBytesLimit = 192 << 20, archiveOutputLimit = 128 << 20, noticeBytesLimit = 8 << 20,
  logBytesLimit = 128 << 20, producerDeadlineMs = 10 * 60 * 1000;
const smokeSource = "#include <omp.h>\nint main(void) {\n  int workers = 0;\n#pragma omp parallel num_threads(4) reduction(+:workers)\n  workers += 1;\n  return workers == 4 ? 0 : 1;\n}\n";

/** @param {unknown} value @returns {value is string} */
function absolute(value) { return safeAbsolutePath(value, /[;"'$\\\r\n\0\x60]/); }

/** @param {unknown} value @returns {ToolPaths} */
function validateTools(value) {
  ensure(hasExactBuildFields(value, toolNames), "Static OpenMP SDK needs the exact explicit Linux tool set");
  const tools = /** @type {ToolPaths} */ (value);
  ensure(!Object.values(tools).some(file => !absolute(file)) && path.basename(tools.cc || "") === "icx" &&
    path.basename(tools.cxx || "") === "icpx" && tools.cc.startsWith("/opt/intel/oneapi/compiler/2026.2/") &&
    tools.cxx.startsWith("/opt/intel/oneapi/compiler/2026.2/") && path.basename(tools.cmake || "") === "cmake" &&
    path.dirname(tools.cmake || "") === "/usr/bin" && path.basename(tools.ninja || "") === "ninja" && path.dirname(tools.ninja || "") === "/usr/bin" &&
    [ "readelf", "x86_64-linux-gnu-readelf" ].includes(path.basename(tools.readelf || "")) &&
    path.dirname(tools.readelf || "") === "/usr/bin" && tools.tar === tarTool,
  "Static OpenMP SDK needs canonical CMake/Ninja/Intel 2026.2/readelf/tar tools");
  return tools;
}

/** Pure command plan for the single static host target.
 * @param {string} archive @param {string} output @param {unknown} tools @param {number} [jobs] @param {string} [platform] */
function openmpSdkPlan(archive, output, tools, jobs = 2, platform = process.platform) {
  ensure(platform === "linux" && process.arch === "x64" && absolute(archive) && path.basename(archive) === archiveName &&
    absolute(output) && !output.includes("=") && path.normalize(output) === output && buildJobs.includes(jobs),
  "Static OpenMP SDK needs the pinned LLVM archive, a canonical Linux x64 output, and two or four jobs");
  const selected = validateTools(tools), source = path.join(output, "source"), build = path.join(output, "build"),
    sdk = path.join(output, "sdk"), smoke = path.join(output, "smoke"), buildArchive = path.join(build, "runtime/src/libomp.a"),
    installArchive = path.join(sdk, "libomp.a"), header = path.join(build, "runtime/src/omp.h"),
    smokeC = path.join(smoke, "openmp-smoke.c"), smokeObject = path.join(smoke, "openmp-smoke.o"), smokeBinary = path.join(smoke, "openmp-smoke");
  const extract = [ selected.tar, "-xJf", archive, "--directory", source, "--strip-components=1", "--no-same-owner", "--no-same-permissions", "--",
    sourceRootName + "/openmp/", sourceRootName + "/cmake/" ];
  // Preserve diagnostics without embedding the temporary SDK prefix in debug data or __FILE__.
  // CMake parses these flag strings; quote spaces and reject '=' in the map's source prefix above.
  const prefixMap = "-ffile-prefix-map=" + JSON.stringify(output + "=/mom/openmp-sdk"),
    compileFlags = "-fno-builtin -ffunction-sections -fdata-sections " + prefixMap;
  // Keep the settings in argv order. The receipt records the verified cache in sorted key order.
  const cache = {
    CMAKE_BUILD_TYPE: "Release", CMAKE_INSTALL_PREFIX: sdk,
    CMAKE_C_COMPILER: selected.cc, CMAKE_CXX_COMPILER: selected.cxx, CMAKE_ASM_COMPILER: selected.cc,
    // Match the release application's section GC so unused upstream helper functions need no extra runtime.
    CMAKE_C_FLAGS: compileFlags, CMAKE_CXX_FLAGS: compileFlags, CMAKE_ASM_FLAGS: prefixMap,
    CMAKE_MAKE_PROGRAM: selected.ninja, CMAKE_POSITION_INDEPENDENT_CODE: "ON", CMAKE_INTERPROCEDURAL_OPTIMIZATION: "OFF",
    CMAKE_EXPORT_COMPILE_COMMANDS: "ON", BUILD_TESTING: "OFF", LIBOMP_USE_QUAD_PRECISION: "ON",
    OPENMP_ENABLE_LIBOMPTARGET: "OFF", OPENMP_ENABLE_OMPT_TOOLS: "OFF",
    LIBOMP_ENABLE_SHARED: "OFF", LIBOMP_OMPT_SUPPORT: "OFF", LIBOMP_OMPD_SUPPORT: "OFF",
    LIBOMP_USE_ITT_NOTIFY: "OFF", LIBOMP_USE_HWLOC: "OFF",
  };
  const configure = [ selected.cmake, "-G", "Ninja", "-S", path.join(source, "openmp"), "-B", build,
    ...cmakeDefinitions(cache) ];
  const buildCommand = [ selected.cmake, "--build", build, "--target", "omp", "--parallel", String(jobs), "--verbose" ];
  const smokeCompile = [ selected.cc, "-O2", "-fPIC", "-ffunction-sections", "-fdata-sections", "-ffreestanding", "-fno-builtin", "-fopenmp", "-I", path.dirname(header),
    "-c", smokeC, "-o", smokeObject ];
  // Mirror the release link's GC; keep -fopenmp off so icx cannot select shared Intel OpenMP.
  const smokeLink = [ selected.cc, "-no-intel-lib", "-pie", "-Wl,--gc-sections", smokeObject, buildArchive,
    "-pthread", "-ldl", "-lm", "-Wl,--no-undefined", "-o", smokeBinary ];
  const smokeReadelf = [ selected.readelf, "--dynamic", "--wide", smokeBinary ];
  return { version: 1, platform, jobs, output, source, build, sdk, smoke, buildArchive, installArchive, header, smokeC, smokeObject, smokeBinary,
    extract, configure, buildCommand, smokeCompile, smokeLink, smokeReadelf, cache, sourceEnvironment: { ...sourceEnvironment }, smokeRun: [ smokeBinary ]};
}

function stageCommands(/** @type {OpenmpPlan} */ plan) {
  return { extract: plan.extract, configure: plan.configure, build: plan.buildCommand,
    "smoke-compile": plan.smokeCompile, "smoke-link": plan.smokeLink, "smoke-readelf": plan.smokeReadelf, "smoke-run": plan.smokeRun };
}

/** Prevent source-side Python imports from adding bytecode to the pinned extraction.
 * @param {NodeJS.ProcessEnv} environment @returns {NodeJS.ProcessEnv} */
function openmpSdkEnvironment(environment) { return { ...nativeSdkEnvironment(environment), ...sourceEnvironment }; }

/** Verify the complete member listing; the shared LLVM catalog validator independently pins all archive roots. */
function validateOpenmpArchiveListing(/** @type {string} */ listing) {
  const rows = listing.split(/\r?\n/); if (rows.at(-1) === "") { rows.pop(); }
  ensure(rows.length && rows.length <= archiveMemberLimit, "Invalid LLVM OpenMP archive member listing");
  const seen = new Set(), selected = [];
  for (const row of rows) {
    const name = row.endsWith("/") ? row.slice(0, -1) : row, parts = name.split("/");
    const isSourceRootDirectory = row === sourceRootName + "/";
    ensure(name && name.length <= 4096 && !/[\\\r\n\0]/.test(name) && !hasControlChar(name) &&
      (isSourceRootDirectory || name.startsWith(sourceRootName + "/")) && !parts.some(part => !part || part === "." || part === "..") && !seen.has(name),
    "Unsafe or duplicate LLVM OpenMP archive member");
    seen.add(name);
    if (name === sourceRootName + "/openmp" || name.startsWith(sourceRootName + "/openmp/") ||
        name === sourceRootName + "/cmake" || name.startsWith(sourceRootName + "/cmake/")) { selected.push(row); }
  }
  for (const root of [ sourceRootName + "/openmp/", sourceRootName + "/cmake/" ]) {
    ensure(rows.includes(root), "Pinned LLVM source archive lacks selected OpenMP/CMake root: " + root);
  }
  /** @param {string[]} values */
  const digest = values => sha256Text(values.join("\n") + "\n");
  return { members: rows.length, sha256: digest(rows), selectedMembers: selected.length, selectedSha256: digest(selected) };
}

/** @param {string} tar @param {string} archive @param {NodeJS.ProcessEnv} env @param {number} timeout @param {string} failure */
function listOpenmpArchive(tar, archive, env, timeout, failure) {
  const listing = spawnSync(tar, [ "-tf", archive, "--quoting-style=literal" ],
    { encoding: "utf8", env, timeout, maxBuffer: 64 << 20 });
  if (!commandSucceeded(listing) || listing.stderr || typeof listing.stdout !== "string") {
    throw new Error(failure, { cause: listing.error });
  }
  return validateOpenmpArchiveListing(listing.stdout);
}

/** Hash only the two extracted, bounded upstream roots; safe relative symlinks are recorded, never followed recursively.
 * Capture the regular top-level OpenMP license from this same inventory for downstream notices.
 * @param {string} root */
function sourceInventory(root) {
  ensure(absolute(root) && fs.realpathSync(root) === root && isDeepStrictEqual(fs.readdirSync(root).sort(), [ "cmake", "openmp" ]),
    "Static OpenMP source must contain only the selected cmake/openmp roots");
  const hash = createHash("sha256"); let count = 0, entries = 0, bytes = 0;
  /** @type {{path: string, sha256: string, bytes: number} | undefined} */ let license;
  function enter(/** @type {string} */ directory) {
    const directoryStat = fs.lstatSync(directory);
    if (!isPlainDirectory(directoryStat)) { throw new Error("Static OpenMP source contains a linked directory"); }
  }
  for (const name of [ "cmake", "openmp" ]) {
    for (const { entry, file, relative } of buildTree(root, { start: path.join(root, name), enter })) {
      if (!relative || relative.length > 4096 || /[\\\r\n\0]/.test(relative) || hasControlChar(relative) ||
        ++entries > sourceEntryLimit) {
        throw new Error("Static OpenMP source inventory has an invalid or excessive path");
      }
      if (entry.isDirectory()) { hash.update("directory\0" + relative + "\n"); continue; }
      const child = fs.lstatSync(file);
      if (entry.isSymbolicLink() && child.isSymbolicLink()) {
        if (relative === "openmp/LICENSE.TXT") { throw new Error("Static OpenMP license must be a regular canonical file"); }
        const target = fs.readlinkSync(file), resolved = path.resolve(path.dirname(file), target), relativeTarget = path.relative(root, resolved), real = fs.realpathSync(file),
          targetStat = fs.statSync(file);
        ensure(target && target.length <= 4096 && !/[\r\n\0]/.test(target) && !path.isAbsolute(target) &&
          !path.isAbsolute(relativeTarget) && relativeTarget !== ".." && !relativeTarget.startsWith(".." + path.sep) &&
          (real === root || real.startsWith(root + path.sep)) && (targetStat.isFile() || targetStat.isDirectory()),
        "Static OpenMP source contains an unsafe symlink: " + relative);
        bytes += Buffer.byteLength(target); hash.update("link\0" + relative + "\0" + target + "\n"); continue;
      }
      if (!entry.isFile() || child.isSymbolicLink() || !child.isFile() || ++count > sourceFileLimit || (bytes += child.size) > sourceByteLimit) {
        throw new Error("Static OpenMP source is not a bounded regular-file tree");
      }
      const digest = fileHash(file);
      if (relative === "openmp/LICENSE.TXT") {
        ensure(child.size >= 1 && child.size <= noticeBytesLimit && fs.realpathSync(file) === file,
          "Static OpenMP license must be bounded, regular and canonical");
        license = { path: "source/openmp/LICENSE.TXT", sha256: digest, bytes: child.size };
      }
      hash.update("file\0" + relative + "\0" + child.size + "\0" + digest + "\n");
    }
  }
  if (!count) { throw new Error("Static OpenMP source tree is empty"); }
  if (!license) { throw new Error("Static OpenMP source is missing its top-level license"); }
  return { count, entries, bytes, sha256: hash.digest("hex"), license };
}

/** Match the full admitted source inventory while retaining its receipt-backed license identity. */
function verifyOpenmpSourceInventory(/** @type {string} */ root, /** @type {OpenmpReceipt["source"]} */ expected) {
  const source = sourceInventory(root);
  ensure(isDeepStrictEqual(expected, { path: "source", files: source.count, entries: source.entries, bytes: source.bytes, sha256: source.sha256 }),
    "Static OpenMP source membership or bytes changed");
  return source;
}

/** Recheck the inventory-derived license as a bounded canonical file before returning it downstream.
 * @param {string} root @param {{path: string, sha256: string, bytes: number}} notice */
function verifyOpenmpNoticeInput(root, notice) {
  ensure(absolute(root) && fs.realpathSync(root) === root && notice && hasExactBuildFields(notice, [ "bytes", "path", "sha256" ]) &&
    notice.path === "source/openmp/LICENSE.TXT" && isSha256(notice.sha256) &&
    boundedInteger(notice.bytes, 1, noticeBytesLimit),
  "Invalid static OpenMP source license binding");
  const file = path.join(root, notice.path), stat = regularInput(file, "source license");
  if (stat.size !== notice.bytes || fileHash(file) !== notice.sha256) { throw new Error("Static OpenMP source license changed"); }
  return { file, notice };
}

/** Parse CMake's small cache and require the exact non-offload static host configuration. */
function verifyCMakeCache(/** @type {string} */ cacheFile, /** @type {Record<string,string>} */ expected) {
  const stat = fs.lstatSync(cacheFile);
  if (!isPlainFile(stat) || stat.size < 1 || stat.size > (8 << 20)) { throw new Error("Invalid or excessive OpenMP CMake cache"); }
  const values = checkCMakeCache(fs.readFileSync(cacheFile, "utf8"), expected,
    "OpenMP CMake cache differs from the static host recipe: ", "Duplicate OpenMP CMake cache variable");
  return Object.fromEntries(Object.keys(expected).sort().map(name => [ name, values.get(name) || "" ]));
}

/** @param {string} file @param {string} label @param {boolean} [executable] */
function regularInput(file, label, executable = false) {
  return regularInputFile(file, "OpenMP " + label, { executable, checkPath: absolute });
}

/** Persisted tool reports must compare equal after JSON reload; only allowlisted tool keys are emitted.
 * @template T @param {(name: ToolName) => T} value @returns {Record<ToolName, T>} */
function toolRecord(value) {
  const record = /** @type {Record<ToolName, T>} */ ({});
  for (const name of toolNames) { record[name] = value(name); }
  return record;
}

/** @param {ToolPaths} tools @returns {ToolHashes} */
function toolIdentity(tools) {
  const selected = validateTools(tools);
  return toolRecord(name => {
    const file = selected[name]; regularInput(file, "tool " + name, true);
    return { path: file, sha256: fileHash(file) };
  });
}

/** @param {string} file @param {string[]} args @param {NodeJS.ProcessEnv} env @param {number} timeout */
function capture(file, args, env, timeout) {
  const result = spawnSync(file, args, { encoding: "utf8", env, timeout, maxBuffer: 1 << 20 });
  if (!commandSucceeded(result) || typeof result.stdout !== "string" || typeof result.stderr !== "string") {
    throw new Error("OpenMP tool command failed: " + path.basename(file), { cause: result.error });
  }
  const output = compilerIdentityText((result.stdout || "") + (result.stderr || ""));
  if (!output.trim() || Buffer.byteLength(output) > (1 << 20)) { throw new Error("OpenMP tool version output is empty or excessive"); }
  return { firstLine: output.trim().split(/\r?\n/, 1)[0] || "", outputSha256: sha256Text(output) };
}

/** @param {ToolPaths} tools @param {NodeJS.ProcessEnv} env @param {number} deadline @returns {ToolVersions} */
function toolVersions(tools, env, deadline) {
  const versions = toolRecord(name => {
    const remaining = deadline - Date.now(); if (remaining <= 0) { throw new Error("Static OpenMP producer deadline exceeded during tool verification"); }
    return capture(tools[name], [ "--version" ], env, Math.min(30000, remaining));
  });
  const intel = /^Intel\(R\) oneAPI DPC\+\+\/C\+\+ Compiler 2026\.2(?:\.|\s|$)/;
  ensure(intel.test(versions.cc.firstLine) && intel.test(versions.cxx.firstLine),
    "Static OpenMP SDK requires the selected Intel 2026.2 icx/icpx toolchain");
  if (!/^(?:GNU readelf|GNU Binutils)\b/.test(versions.readelf.firstLine)) { throw new Error("Static OpenMP SDK requires the selected GNU readelf"); }
  return versions;
}

function remainingMs(/** @type {number} */ deadline) {
  const remaining = deadline - Date.now();
  if (remaining <= 0) { throw new Error("Static OpenMP producer exceeded its ten-minute deadline"); }
  return remaining;
}

/** @param {string[]} command @param {string} cwd @param {NodeJS.ProcessEnv} env @param {string} stage @param {number} deadline */
function runLogged(command, cwd, env, stage, deadline) {
  const relative = "logs/" + stage + ".log", log = path.join(cwd, relative);
  fs.writeFileSync(log + ".argv.json", JSON.stringify(command) + "\n", { flag: "wx", mode: 0o600 });
  const result = spawnLoggedPhase(log, command[0] ?? "", command.slice(1), cwd, env, () => remainingMs(deadline), 0o600);
  const stat = fs.statSync(log);
  if (result?.error || result?.signal || result?.status !== 0 || stat.size > logBytesLimit) {
    throw new Error("Static OpenMP command failed or exceeded its evidence bound: " + path.basename(log), { cause: result?.error });
  }
  return { path: relative, sha256: fileHash(log), bytes: stat.size, argvSha256: fileHash(log + ".argv.json") };
}

/** @param {string} archive @param {string} expectedHash
 * @param {{verify?: (sourceRoot: string) => {archives?: Record<string, {path: string, sha256: string, bytes: number}>}}} [readers] */
function verifyOpenmpArchiveInput(archive, expectedHash = archiveSha256, readers = {}) {
  ensure(absolute(archive) && path.basename(archive) === archiveName && expectedHash === archiveSha256,
    "Static OpenMP SDK needs the exact pinned LLVM 21.1.8 archive path and digest");
  const sourceRoot = path.dirname(archive), verifier = readers.verify || verifyBuildArchives, receipt = verifier(sourceRoot), row = receipt.archives?.["llvm"],
    stat = regularInput(archive, "original source archive");
  ensure(stat.size <= archiveBytesLimit && row && row.path === archive && row.sha256 === archiveSha256 && row.bytes === stat.size && fileHash(archive) === archiveSha256,
    "Static OpenMP source archive differs from the immutable pinned LLVM fetch receipt");
  const fetchReceipt = path.join(sourceRoot, "fetch.json"), fetchReceiptSha256 = fileHash(fetchReceipt);
  return { sourceRoot, archive: { path: archive, sha256: archiveSha256, bytes: stat.size },
    fetchReceipt: { path: fetchReceipt, sha256: fetchReceiptSha256 }, receipt };
}

function smokeDependencies(/** @type {string} */ root) {
  const file = path.join(root, "logs/smoke-readelf.log"), stat = regularInput(file, "readelf evidence");
  if (!stat.size || stat.size > (4 << 20)) { throw new Error("OpenMP readelf evidence is empty or excessive"); }
  return verifyOpenmpDynamicDependencies(fs.readFileSync(file, "utf8"));
}

/** @param {string} file @param {string} label */
function verifyStaticOutput(file, label = "static library") {
  const stat = regularInput(file, label), digest = fileHash(file);
  if (stat.size < 8 || stat.size > archiveOutputLimit || !isStaticArchive(file)) { throw new Error("OpenMP output is not a bounded regular static archive"); }
  return { path: file, sha256: digest, bytes: stat.size };
}

/** @param {string} readelfText */
function verifyOpenmpDynamicDependencies(readelfText) { return nativeDependencies(readelfText); }

/** @param {unknown} value @returns {value is ReturnType<typeof sourceInputs>} */
function isSourceInputRecord(value) {
  const keys = [ "files", "graph" ];
  return isRecord(value) && hasExactBuildFields(value, keys) && keys.every(name => {
    const rows = value[name];
    return isRecord(rows) && Object.entries(rows).every(([ file, hash ]) => file.length > 0 && isSha256(hash));
  });
}

/** @param {unknown} record @returns {OpenmpReceipt} */
function assertOpenmpReceiptShape(record) {
  const keys = [ "archive", "buildOnly", "buildOutput", "compiled", "config", "executed", "fetchReceipt", "logs", "output", "plan",
    "platform", "publicationQualified", "recipe", "role", "sdk", "smoke", "source", "sysroot", "toolVersions", "tools", "version" ];
  if (!isRecord(record)) { throw new Error("Invalid or stale static OpenMP SDK receipt"); }
  const receipt = /** @type {OpenmpReceipt} */ (record);
  ensure(hasExactBuildFields(receipt, keys) && receipt.version === 1 &&
    receipt.role === "linux-static-openmp-sdk" && receipt.platform === "linux" && receipt.buildOnly === true &&
    receipt.compiled === true && receipt.executed === true && receipt.publicationQualified === false &&
    isSourceInputRecord(receipt.recipe) && receipt.config?.path === "tools.json" && isSha256(receipt.config.sha256) &&
    isSha256(receipt.archive?.sha256) && isSha256(receipt.fetchReceipt?.sha256) &&
    receipt.archive.sha256 === archiveSha256 && receipt.smoke?.run?.status === 0 && receipt.smoke.run.signal === null,
  "Invalid or stale static OpenMP SDK receipt");
  verifyLinuxSysrootRecord(receipt.sysroot, "Static OpenMP SDK");
  return receipt;
}

/** Build the pinned source archive with the signed Intel compiler and admit a CPU-only static-link smoke.
 * @param {string} archive @param {string} output @param {OpenmpConfig} config
 * @param {NodeJS.ProcessEnv} environment @param {string} configFile @param {string} configSha256 */
function buildNativeOpenmpSdk(archive, output, config, environment, configFile, configSha256) {
  ensure(environment["MOM_AOT_BUILD_ONLY"] === "1" && process.platform === "linux" && process.arch === "x64",
    "Static OpenMP SDK production requires Linux x64 and MOM_AOT_BUILD_ONLY=1");
  ensure(hasExactBuildFields(config, [ "jobs", "tools", "version" ]) && config.version === 1 &&
    buildJobs.includes(config.jobs) && absolute(configFile) && isSha256(configSha256),
  "Invalid static OpenMP tool descriptor");
  const tools = validateTools(config.tools), selectedOutput = path.resolve(output), parent = path.dirname(selectedOutput),
    plan = openmpSdkPlan(archive, selectedOutput, tools, config.jobs, process.platform), parentStat = existingEntry(parent),
    toolHashes = toolIdentity(tools), deadline = Date.now() + producerDeadlineMs, env = openmpSdkEnvironment(environment);
  ensure(output === selectedOutput && parentStat && isPlainDirectory(parentStat) && fs.realpathSync(parent) === parent &&
    !fs.existsSync(selectedOutput) && path.relative(repo, selectedOutput).startsWith(".." + path.sep) &&
    ![ path.dirname(archive), configFile, archive, ...Object.values(tools) ].some(file => buildPathsOverlap(selectedOutput, file)),
  "Static OpenMP output must be new, canonical and separate from all inputs/repository files");
  regularInput(configFile, "tool descriptor");
  ensure(fs.realpathSync(configFile) === configFile && fileHash(configFile) === configSha256,
    "Static OpenMP tool descriptor changed before compilation");
  const sourceInput = verifyOpenmpArchiveInput(archive), catalog = verifyArchiveCatalog(archive),
    selectedCatalog = listOpenmpArchive(tools.tar, archive, env, Math.min(60000, remainingMs(deadline)),
      "Pinned LLVM OpenMP archive member listing failed"),
    beforeArchive = fileHash(archive), versions = toolVersions(tools, env, deadline);
  ensure(beforeArchive === archiveSha256 && fileHash(configFile) === configSha256 &&
    !toolNames.some(name => fileHash(tools[name]) !== toolHashes[name].sha256),
  "Static OpenMP archive, tool descriptor, or compiler tools changed during preflight");
  const recipe = openmpBuildRecipe();
  for (const directory of [ selectedOutput, plan.source, plan.build, plan.sdk, plan.smoke, path.join(selectedOutput, "logs") ]) {
    fs.mkdirSync(directory, { mode: 0o700 });
  }
  writeJsonExclusive(path.join(selectedOutput, "tools.json"), config, 0o600);
  fs.writeFileSync(plan.smokeC, smokeSource, { flag: "wx", mode: 0o600 });
  const commands = stageCommands(plan), logs = /** @type {Record<string, StageLog>} */ (Object.create(null));
  function run(/** @type {keyof typeof commands} */ stage, stageEnv = env) {
    const entry = runLogged(commands[stage], selectedOutput, stageEnv, stage, deadline);
    logs[stage] = entry;
    return entry;
  }
  run("extract");
  const sourceBefore = sourceInventory(plan.source);
  run("configure");
  const checkedCache = verifyCMakeCache(path.join(plan.build, "CMakeCache.txt"), plan.cache);
  run("build");
  const buildOutput = verifyStaticOutput(plan.buildArchive, "build archive"), headerStat = regularInput(plan.header, "generated OpenMP header");
  if (headerStat.size < 1 || headerStat.size > (1 << 20)) { throw new Error("Generated OpenMP header is empty or excessive"); }
  fs.copyFileSync(plan.buildArchive, plan.installArchive, fs.constants.COPYFILE_EXCL);
  const sdkOutput = verifyStaticOutput(plan.installArchive, "staged archive");
  if (buildOutput.sha256 !== sdkOutput.sha256 || buildOutput.bytes !== sdkOutput.bytes) { throw new Error("Staged OpenMP archive differs from its build output"); }
  run("smoke-compile");
  const smokeObjectStat = regularInput(plan.smokeObject, "CPU smoke object"), smokeObject = { path: plan.smokeObject,
    sha256: fileHash(plan.smokeObject), bytes: smokeObjectStat.size };
  run("smoke-link");
  const smokeBinaryStat = regularInput(plan.smokeBinary, "CPU smoke executable", true), smokeBinary = { path: plan.smokeBinary,
    sha256: fileHash(plan.smokeBinary), bytes: smokeBinaryStat.size };
  run("smoke-readelf");
  const dynamicDependencies = smokeDependencies(selectedOutput);
  const smokeRun = run("smoke-run", { ...env, ...smokeEnvironment });
  const sourceAfter = sourceInventory(plan.source);
  ensure(sourceBefore.sha256 === sourceAfter.sha256 && sourceBefore.entries === sourceAfter.entries && sourceBefore.bytes === sourceAfter.bytes,
    "Pinned OpenMP/CMake source changed during compilation or smoke test");
  verifySourceInputs(recipe, openmpBuildRecipe(), "Static OpenMP SDK producer");
  ensure(fileHash(archive) === archiveSha256 && fileHash(sourceInput.fetchReceipt.path) === sourceInput.fetchReceipt.sha256 &&
    fileHash(configFile) === configSha256 && !toolNames.some(name => fileHash(tools[name]) !== toolHashes[name].sha256),
  "Static OpenMP source archive, fetch receipt, tools or descriptor changed during production");
  const record = { version: 1, role: "linux-static-openmp-sdk", platform: "linux", output: selectedOutput,
    archive: { ...sourceInput.archive, catalog, selectedCatalog }, fetchReceipt: sourceInput.fetchReceipt,
    source: { path: "source", files: sourceAfter.count, entries: sourceAfter.entries, bytes: sourceAfter.bytes, sha256: sourceAfter.sha256 },
    config: { path: "tools.json", sha256: fileHash(path.join(selectedOutput, "tools.json")) }, tools: toolHashes, toolVersions: versions,
    recipe, sysroot: linuxSysrootRecord(requireLinuxSysroot(env)), plan: { ...plan, cache: checkedCache }, buildOutput, sdk: sdkOutput,
    smoke: { source: { path: "smoke/openmp-smoke.c", sha256: fileHash(plan.smokeC) },
      header: { path: path.relative(selectedOutput, plan.header), sha256: fileHash(plan.header) }, object: smokeObject, binary: smokeBinary,
      run: { args: plan.smokeRun, status: 0, signal: null, env: smokeEnvironment, logSha256: smokeRun.sha256 }, dynamicDependencies }, logs,
    buildOnly: true, compiled: true, executed: true, publicationQualified: false };
  writeJsonExclusive(path.join(selectedOutput, "result.json"), record, 0o600);
  const admitted = nativeOpenmpInputs(selectedOutput);
  console.log("[native-sdk] Built and CPU-smoke-tested pinned static LLVM OpenMP host runtime; no offload targets or release qualification.");
  return { root: selectedOutput, ...admitted };
}

/** Re-admit the original source receipt, current compiler tools, source tree, static archive and smoke evidence. */
function nativeOpenmpInputs(/** @type {string} */ root) {
  if (!absolute(root) || fs.realpathSync(root) !== root || buildPathsOverlap(root, repo)) { throw new Error("Select a canonical external static OpenMP SDK root"); }
  const receiptPath = path.join(root, "result.json"); regularInput(receiptPath, "producer receipt");
  const { value, sha256: receiptSha256 } = readBuildJsonSnapshot(receiptPath), record = assertOpenmpReceiptShape(value);
  if (record.output !== root) { throw new Error("Static OpenMP SDK receipt does not bind its selected output root"); }
  const tools = validateTools(Object.fromEntries(Object.entries(record.tools || {}).map(([ name, row ]) => [ name, row?.path ]))),
    currentTools = toolIdentity(tools), env = nativeSdkEnvironment(process.env), versions = toolVersions(tools, env, Date.now() + 2 * 60 * 1000);
  ensure(isDeepStrictEqual(currentTools, record.tools) && isDeepStrictEqual(versions, record.toolVersions),
    "Static OpenMP SDK tool identity/version changed");
  const plan = openmpSdkPlan(record.archive.path, root, tools, record.plan?.jobs, "linux");
  if (!isDeepStrictEqual(record.plan, plan)) { throw new Error("Static OpenMP SDK command plan or path identity is stale"); }
  const sourceRoot = path.dirname(record.archive.path), sourceInput = verifyOpenmpArchiveInput(record.archive.path), catalog = verifyArchiveCatalog(record.archive.path),
    selectedCatalog = listOpenmpArchive(tools.tar, record.archive.path, env, 60000,
      "Pinned LLVM OpenMP archive re-admission failed");
  ensure(record.archive.path === path.join(sourceRoot, archiveName) && record.archive.sha256 === archiveSha256 &&
    record.archive.bytes === fs.statSync(record.archive.path).size && isDeepStrictEqual(record.archive.catalog, catalog) &&
    isDeepStrictEqual(record.archive.selectedCatalog, selectedCatalog) &&
    record.fetchReceipt.path === path.join(sourceRoot, "fetch.json") && record.fetchReceipt.sha256 === sourceInput.fetchReceipt.sha256,
  "Static OpenMP SDK receipt lost its pinned source/fetch provenance");
  const toolsPath = path.join(root, "tools.json"); regularInput(toolsPath, "tool descriptor");
  const { value: toolsConfig, sha256: toolsSha256 } = readBuildJsonSnapshot(toolsPath);
  ensure(isDeepStrictEqual(toolsConfig, { version: 1, jobs: record.plan.jobs, tools }) && toolsSha256 === record.config.sha256,
    "Static OpenMP SDK tool descriptor changed");
  const recipe = openmpBuildRecipe(); verifySourceInputs(record.recipe, recipe, "Static OpenMP SDK producer");
  const source = verifyOpenmpSourceInventory(plan.source, record.source);
  verifyCMakeCache(path.join(plan.build, "CMakeCache.txt"), plan.cache);
  const buildOutput = verifyStaticOutput(plan.buildArchive, "build archive"), sdkOutput = verifyStaticOutput(plan.installArchive, "staged archive");
  ensure(isDeepStrictEqual(record.buildOutput, buildOutput) && isDeepStrictEqual(record.sdk, sdkOutput) &&
    buildOutput.sha256 === sdkOutput.sha256 && buildOutput.bytes === sdkOutput.bytes,
  "Static OpenMP archive output changed");
  const { smoke, logs } = record;
  const sourceStat = regularInput(plan.smokeC, "CPU smoke source"), objectStat = regularInput(plan.smokeObject, "CPU smoke object"),
    binaryStat = regularInput(plan.smokeBinary, "CPU smoke executable", true);
  ensure(sourceStat.size <= 4096 && fs.readFileSync(plan.smokeC, "utf8") === smokeSource &&
    smoke.source.path === "smoke/openmp-smoke.c" && smoke.source.sha256 === fileHash(plan.smokeC) &&
    smoke.header.path === path.relative(root, plan.header) && smoke.header.sha256 === fileHash(plan.header) &&
    smoke.object.path === plan.smokeObject && smoke.object.bytes === objectStat.size && smoke.object.sha256 === fileHash(plan.smokeObject) &&
    smoke.binary.path === plan.smokeBinary && smoke.binary.bytes === binaryStat.size && smoke.binary.sha256 === fileHash(plan.smokeBinary) &&
    isDeepStrictEqual(smoke.run.args, plan.smokeRun) && isDeepStrictEqual(smoke.run.env, smokeEnvironment),
  "Static OpenMP CPU smoke artifact/command receipt is stale");
  const dynamicDependencies = smokeDependencies(root);
  ensure(isDeepStrictEqual(smoke.dynamicDependencies, dynamicDependencies) && smoke.run.logSha256 === logs?.["smoke-run"]?.sha256,
    "Static OpenMP CPU smoke dynamic/runtime evidence changed");
  /** @type {Record<string, string[]>} */ const expectedCommands = stageCommands(plan);
  if (!hasExactBuildFields(logs, Object.keys(expectedCommands))) { throw new Error("Static OpenMP SDK stage logs are incomplete"); }
  const notice = verifyOpenmpNoticeInput(root, source.license),
    logEntries = Object.values(logs).flatMap(entry => {
      ensure(entry && typeof entry.path === "string" && /^logs\/[a-z-]+\.log$/.test(entry.path) &&
        isSha256(entry.sha256) && isSha256(entry.argvSha256) && boundedInteger(entry.bytes, 0, logBytesLimit),
      "Invalid static OpenMP stage log receipt");
      const file = path.join(root, entry.path), argv = file + ".argv.json",
        message = "Static OpenMP stage log changed: " + entry.path;
      if (regularInput(file, "stage log").size !== entry.bytes || fileHash(file) !== entry.sha256 ||
          regularInput(argv, "stage command receipt").size > (1 << 20)) { throw new Error(message); }
      const { value: command } = readBuildJsonSnapshot(argv, 1 << 20, { sha256: entry.argvSha256, message });
      if (!isDeepStrictEqual(command, expectedCommands[path.basename(entry.path, ".log")])) { throw new Error(message); }
      return /** @type {const} */ ([[ file, entry.sha256 ], [ argv, entry.argvSha256 ]]);
    }),
    inputs = bindInputHashes([
      [ record.archive.path, record.archive.sha256 ], [ record.fetchReceipt.path, record.fetchReceipt.sha256 ],
      [ receiptPath, receiptSha256 ], [ notice.file, notice.notice.sha256 ], [ toolsPath, record.config.sha256 ],
      [ plan.buildArchive, buildOutput.sha256 ], [ plan.installArchive, sdkOutput.sha256 ],
      [ plan.smokeC, smoke.source.sha256 ], [ plan.smokeObject, smoke.object.sha256 ], [ plan.smokeBinary, smoke.binary.sha256 ],
      ...Object.values(currentTools).map(row => /** @type {const} */ ([ row.path, row.sha256 ])),
      ...logEntries,
    ], "Conflicting static OpenMP input identity: ", "Static OpenMP SDK input changed: ", absolute);
  ensure(fileHash(receiptPath) === receiptSha256, "Static OpenMP SDK receipt changed during admission");
  return { archive: plan.installArchive, files: inputs, notice: notice.notice, receipt: receiptPath, receiptSha256 };
}

runArchiveCli(require.main === module, "Usage: MOM_AOT_BUILD_ONLY=1 node scripts/build-native-openmp-sdk.js /pinned/llvm-project-21.1.8.src.tar.xz /new/openmp-sdk /absolute/tools.json",
  "Static OpenMP SDK build failed", absolute, file => regularInput(file, "tool descriptor"),
  (archive, output, config, sha256, file) => buildNativeOpenmpSdk(archive, output, config, process.env, file, sha256));

module.exports = { archiveName, archiveSha256, toolNames, openmpBuildRecipe, openmpSdkPlan, validateOpenmpArchiveListing, sourceInventory, verifyCMakeCache,
  validateTools, regularInput, verifyOpenmpArchiveInput, verifyStaticOutput, verifyOpenmpDynamicDependencies, assertOpenmpReceiptShape,
  openmpSdkEnvironment, toolRecord, buildNativeOpenmpSdk, verifyOpenmpSourceInventory, verifyOpenmpNoticeInput, nativeOpenmpInputs };
