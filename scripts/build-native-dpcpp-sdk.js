"use strict";

// Produce the original Linux SYCL/UR/driver-loader SDK from the same target-scoped source
// materializer used on Windows. Reuse the CMake graph and whole-archive audit, never run it.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { verifyPreparedRoots, sdkSourceFiles, validateSourceRoots } = require("./prepare-native-sdk-sources");
const { pins, linuxDpcppCommands, sdkIdentity, auditBuild, auditArtifactNames } = require("./native-dpcpp-pins");
const { buildScopes, hasBuildScope, existingEntry, runProducerCli, checkBuild, runLoggedCommand, hasExactBuildFields,
  buildPathsOverlap, fileHash, readCanonicalBuildJson, sourceInputs, verifySourceInputs, buildFileInputs, validJobs,
  requireLinuxBuild, hasControlChar, verifyHashes, isRecord, isSha256, regularFile: checkFile, canonicalBuildDirectory,
  verifyBuildDirectoryEntries, recordedParallelJobs, safeAbsolutePath } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { nativeSdkEnvironment } = require("./build-environment");
const { compilerEnvironment: sdkCompilerEnvironment, sdkHostEnvironment, verifyCompilerEnvironment } = require("./build-native-sycl-sdk");
const { isStaticArchive } = require("./native-audit");
const { isDeepStrictEqual } = require("node:util");
const { captureRuntimeGraph, exportDpcppComponent, dpcppComponentInputs } = require("./native-dpcpp-component");
const { requireLinuxSysroot, linuxSysrootRecord, verifyLinuxSysrootRecord } = require("./native-linux-sysroot");
const repo = path.resolve(__dirname, "..");
const scope = "Original full Linux SYCL/UR/static loader sources; no GPU, runtime, mining or publication qualification";

/** Share the producer's exact source graph with warm SDK admission instead of copying its file list. */
function linuxStaticSdkRecipe() {
  return sourceInputs(repo, [ "tests/native/dpcpp-static" ], [ "scripts/build-native-dpcpp-sdk.js", "scripts/prepare-native-sdk-sources.js",
    "scripts/build-source-inputs.js", "scripts/build-environment.js", "scripts/build-native-sycl-sdk.js", "scripts/build-native-release.js",
    "scripts/native-sycl-inputs.js", "scripts/native-hcf.js", "scripts/native-jit-link.js", "scripts/build-native-comgr-sdk.js", "scripts/native-dpcpp-pins.js",
    "scripts/native-audit.js", "scripts/native-dpcpp-component.js", "scripts/native-linux-sysroot.js",
    "scripts/native-cuda-adapter.js", "scripts/native-level-zero-adapter.js", "scripts/native-compiler-isolation.js", "runtime/system-driver.h",
    "runtime/driver-library.cpp", "tests/reference/native-dpcpp-static.cpp", "tests/reference/native-static-adapter-selection.cpp",
    "tests/reference/native-umf-static.cpp", "tests/reference/native-level-zero-static.cpp", "tests/reference/native-opencl-binding.cpp", "tests/native/driver-library.cpp" ]);
}

/** CMake tokens must be absolute literals, not list/interpolation fragments.
 * @param {unknown} value @returns {value is string} */
const literal = value => safeAbsolutePath(value, /[;"$\\]/);
/** @typedef {{cmake: string, ninja: string, cc?: string, cxx?: string}} Tools */

/** Full Linux runtime closure, not a different algorithm implementation. @param {Record<string, string>} roots
 * @param {string} sdk @param {string} cuda @param {string} output @param {Tools} tools @param {number} jobs */
function linuxStaticSdkPlan(roots, sdk, cuda, output, tools, jobs) {
  const toolKeys = [ "cmake", "ninja" ];
  ensure(roots && hasExactBuildFields(roots, [ "computeHeaders", "dpcpp", "emhash", "hwloc", "levelZero", "openclHeaders", "openclLoader", "umf" ]) &&
    (hasExactBuildFields(tools, toolKeys) || hasExactBuildFields(tools, [ ...toolKeys, "cc", "cxx" ])) && [ ...Object.values(roots), sdk, cuda, output, ...Object.values(tools) ].every(literal) &&
    validJobs(jobs),
  "Linux static SDK needs all original roots, explicit tools and jobs in 1..16");
  for (const input of [ ...Object.values(roots), sdk, cuda, repo, ...Object.values(tools) ]) {
    if (buildPathsOverlap(input, output)) { throw new Error("Linux static SDK output overlaps an input"); }
  }
  const build = path.join(output, "build"), hostCompilers = { cc: tools.cc || path.join(sdk, "bin/clang"), cxx: tools.cxx || path.join(sdk, "bin/clang++") };
  // Autoconf's deferred $CC expansion needs safe command names, not shell quotes in env values.
  const compilerEnvironment = sdkCompilerEnvironment(hostCompilers);
  const definitions = { MOM_DPCPP_SOURCE: roots["dpcpp"], MOM_DPCPP_SDK: sdk, MOM_DPCPP_EMHASH: roots["emhash"],
    MOM_DPCPP_UMF: roots["umf"], MOM_DPCPP_LEVEL_ZERO_SOURCE: roots["levelZero"], MOM_DPCPP_COMPUTE_HEADERS: roots["computeHeaders"],
    MOM_DPCPP_HWLOC: path.join(output, "hwloc"), MOM_DPCPP_OPENCL_SOURCE: roots["openclLoader"], MOM_DPCPP_OPENCL_HEADERS: roots["openclHeaders"],
    MOM_DPCPP_CUDA_SDK: cuda, MOM_SOURCE_REPO: repo,
    CMAKE_CXX_COMPILER: hostCompilers.cxx, CMAKE_C_COMPILER: hostCompilers.cc, CMAKE_MAKE_PROGRAM: tools.ninja };
  const { configure, compile } = linuxDpcppCommands(repo, build, definitions, jobs);
  return { build, hostCompilers, compilerEnvironment,
    configure: [ tools.cmake, ...configure ], compile: [ tools.cmake, ...compile ]};
}

/** Catch incomplete compiler/driver SDK installs before configuring or mutating output. NVML headers are separate from
 * CUDA on some installations; no driver SO is linked here. @param {string} sdk @param {string} cuda */
function linuxSdkHeaders(sdk, cuda) {
  if (![ sdk, cuda ].every(literal)) { throw new Error("Select absolute Linux compiler/CUDA SDK roots"); }
  for (const [ root, names ] of /** @type {[string, string[]][]} */ ([[ sdk, [ "sycl/sycl.hpp" ]], [ cuda, [ "cuda.h", "nvml.h" ]]])) {
    for (const name of names) {
      const file = path.join(root, "include", name), stat = existingEntry(file);
      if (!stat?.isFile() || stat.size < 1) { throw new Error("Linux static SDK requires a nonempty original header: " + file); }
    }
  }
  return [ path.join(sdk, "include"), path.join(cuda, "include") ].map(root => ({ root, files: sdkSourceFiles(root) }));
}

/** Parse only Ninja's valid completed dependency records. Unknown/stale output fails closed;
 * paths may contain spaces, but no controls or unbounded metadata. @param {string} text @param {string} base */
function linuxSdkDependencies(text, base) {
  if (Buffer.byteLength(text) > (16 << 20) || !literal(base)) { throw new Error("Invalid bounded Ninja SDK dependencies"); }
  const files = new Set(); let record = false;
  for (const line of text.split(/\r?\n/)) {
    if (!line) { record = false; continue; }
    if (/^.+: #deps [0-9]+, deps mtime [0-9]+ \(VALID\)$/.test(line)) { record = true; continue; }
    ensure(record && line.startsWith("    ") && line.slice(4) && !hasControlChar(line),
      "Unrecognized or stale Ninja SDK dependency record");
    files.add(path.resolve(base, line.slice(4))); if (files.size > 65536) { throw new Error("Excessive Ninja SDK dependencies"); }
  }
  if (!files.size) { throw new Error("Missing Ninja SDK dependencies"); }
  return [ ...files ];
}

/** Capture the same prepared sources and compiler files on production and reuse.
 * @param {string} sources @param {string} sourceHash @param {string} sdk @param {Tools} tools */
function linuxStaticInputs(sources, sourceHash, sdk, tools) {
  const files = [ ...Object.values(tools), path.join(sdk, "bin/clang"), path.join(sdk, "bin/clang++"), path.join(sdk,
    ".mom-toolchain-sha256") ];
  return { [sources]: sourceHash, ...Object.fromEntries(files.map(file =>
    [ file, fileHash(file) ])) };
}

/** Build and inspect only. Frozen original sources and SDK headers are rechecked after
 * all independent compiler work; failed stages retain their logs without issuing success.
 * @param {string} sourcesFile @param {string} sdk @param {string} cuda
 * @param {string} output @param {Tools} tools @param {number} jobs @param {NodeJS.ProcessEnv} [environment] */
function buildLinuxStaticSdk(sourcesFile, sdk, cuda, output, tools, jobs, environment = process.env) {
  requireLinuxBuild(environment, "Linux SDK production");
  const env = nativeSdkEnvironment(environment), sysroot = requireLinuxSysroot(env);
  const sourceHash = fileHash(sourcesFile), selected = verifyPreparedRoots(sourcesFile, path.dirname(sourcesFile), "linux");
  const roots = validateSourceRoots(Object.fromEntries(Object.entries(selected.prepared).map(([ name, row ]) => [ name, row.root ])), output);
  const hwloc = roots["hwloc"]; if (!hwloc) { throw new Error("Missing admitted hwloc source root"); }
  if (path.join(fs.realpathSync(path.dirname(output)), path.basename(output)) !== output) { throw new Error("Select a canonical Linux SDK output"); }
  // Reject overlap through symlinked SDK/output parents too, before any build mutation.
  linuxStaticSdkPlan(roots, fs.realpathSync(sdk), fs.realpathSync(cuda),
    path.join(fs.realpathSync(path.dirname(output)), path.basename(output)), tools, jobs);
  const plan = linuxStaticSdkPlan(roots, sdk, cuda, output, tools, jobs), buildEnv = sdkHostEnvironment(env, plan.hostCompilers);
  verifyCompilerEnvironment(plan.hostCompilers, buildEnv);
  if ([ output, output + ".component" ].some(file => existingEntry(file))) { throw new Error("Linux SDK output and installed component must be new"); }
  const recipe = linuxStaticSdkRecipe(), inputs = linuxStaticInputs(sourcesFile, sourceHash, sdk, tools),
    headers = linuxSdkHeaders(sdk, cuda);
  // The host compiler may change without changing the pinned SYCL headers/ABI.
  const compilerVersions = /** @type {Record<string,string>} */ ({});
  for (const compiler of new Set([ path.join(sdk, "bin/clang++"), ...Object.values(plan.hostCompilers) ])) {
    const probe = spawnSync(compiler, [ "--version" ], { env, encoding: "utf8", timeout: 30000, maxBuffer: 1 << 20 });
    if (probe.status !== 0 || probe.error || probe.signal || !probe.stdout?.trim() || probe.stdout.includes("\0")) { throw new Error("Linux SDK compiler identity query failed: " + compiler); }
    compilerVersions[compiler] = probe.stdout;
  }
  sdkIdentity(compilerVersions[path.join(sdk, "bin/clang++")] || "", fs.readFileSync(path.join(sdk, ".mom-toolchain-sha256"), "utf8"));
  fs.mkdirSync(output, { mode: 0o700 });
  // hwloc's original autotools build writes in-source. Its own private snapshot may change;
  // the admitted, shared source-preparation cohort stays immutable for both targets.
  fs.cpSync(hwloc, path.join(output, "hwloc"), { recursive: true, errorOnExist: true, force: false });
  fs.writeFileSync(path.join(output, "before.json"), JSON.stringify({ sourcesFile, inputs, headers, recipe, hostCompilers: plan.hostCompilers,
    compilerEnvironment: plan.compilerEnvironment, compilerVersions, configure: plan.configure, compile: plan.compile }, null, 2) + "\n", { flag: "wx" });
  /** @param {string[]} command @param {string} label @param {boolean} [capture] @param {NodeJS.ProcessEnv} [commandEnv] */
  const run = (command, label, capture = false, commandEnv = env) =>
    runLoggedCommand(command, path.join(output, label + ".log"), repo, commandEnv, 30 * 60 * 1000, 16 << 20, capture, {
      missing: "Missing Linux SDK command", failure: "Linux SDK stage failed: " + label + "; inspect " + output
    });
  console.log("[native-sdk] Building original Linux SYCL/UR and all static driver adapters");
  run(plan.configure, "configure"); run(plan.compile, "build", false, buildEnv);
  const dependencies = buildFileInputs(linuxSdkDependencies(run([ tools.ninja, "-C", plan.build, "-t", "deps" ], "dependencies", true, buildEnv), plan.build));
  verifyPreparedRoots(sourcesFile, path.dirname(sourcesFile), "linux");
  verifySourceInputs(recipe, linuxStaticSdkRecipe(), "Linux SDK producer");
  verifyHashes(inputs, "Linux SDK input changed during compilation: ");
  for (const header of headers) { verifySourceInputs({ files: header.files, graph: {}}, { files: sdkSourceFiles(header.root), graph: {}}, "Linux SDK headers"); }
  const archive = path.join(plan.build, "libmom-sycl-static.a");
  if (!isStaticArchive(archive)) { throw new Error("Linux SDK host runtime is not a static archive"); }
  const audit = auditBuild(plan.build, true, true, true);
  const runtime = captureRuntimeGraph(tools.ninja, plan.build, environment);
  const result = { version: 1, target: "linux", pins, runtime, sourcesFile, inputs, headers, dependencies, recipe, hostCompilers: plan.hostCompilers, compilerVersions,
    archive, sha256: fileHash(archive), audit, sysroot: linuxSysrootRecord(sysroot), ...buildScopes.buildOnly,
    scope };
  fs.writeFileSync(path.join(output, "result.json"), JSON.stringify(result, null, 2) + "\n", { flag: "wx" });
  exportDpcppComponent(path.join(output, "result.json"), tools.ninja, output + ".component", environment);
  console.log("[native-sdk] Built original Linux static SYCL SDK; inspected, not executed.");
  return result;
}

/** Each adapter proof must appear exactly once at its producer path.
 * @param {unknown} rows @param {string} build */
function verifyStaticArtifacts(rows, build) {
  const expected = new Set(auditArtifactNames(true, true, true).map(name => path.join(build, name)));
  const invalid = "Linux static DPC++ audit artifacts are incomplete or changed";
  if (!Array.isArray(rows) || rows.length !== expected.size) { throw new Error(invalid); }
  for (const row of rows) {
    if (!isRecord(row)) { throw new Error(invalid); }
    const { executable, bytes, sha256 } = row;
    if (typeof executable !== "string" || !path.isAbsolute(executable) || !expected.delete(executable) ||
        typeof bytes !== "number" || !Number.isSafeInteger(bytes) || bytes < 1 || !isSha256(sha256)) { throw new Error(invalid); }
    checkFile(executable, "Static DPC++ audit artifact", true);
    if (fs.statSync(executable).size !== bytes || fileHash(executable) !== sha256) { throw new Error(invalid); }
  }
}

/** The public static producer records exact header dependency digests as an absolute-path map.
 * @param {unknown} value */
function verifyStaticDependencies(value) {
  if (!isRecord(value)) { throw new Error("Linux static DPC++ dependencies must be a file-hash map"); }
  const files = Object.keys(value);
  ensure(files.length && files.length <= 65536 && !files.some(file =>
    !path.isAbsolute(file) || path.resolve(file) !== file || !isSha256(value[file])),
  "Linux static DPC++ dependency map is malformed or exceeds bounds");
  const current = buildFileInputs(files);
  ensure(isDeepStrictEqual(value, current), "Linux static DPC++ dependency inputs changed after production");
  return current;
}

/** Read-only admission for a completed static SDK output and its installed component (output + ".component").
 * @param {string} sources @param {string} sdk @param {string} cuda @param {string} output @param {Tools} tools
 * @param {number} [expectedJobs] Fresh CI runs know the launched count. Local resumes retain recorded parallelism. */
function auditLinuxStaticSdk(sources, sdk, cuda, output, tools, expectedJobs) {
  const resultFile = path.join(output, "result.json"), beforeFile = path.join(output, "before.json");
  canonicalBuildDirectory(output, "Linux static DPC++ output");
  verifyBuildDirectoryEntries(output, [ "build", "hwloc", "before.json", "result.json", "configure.log",
    "build.log", "dependencies.log" ], "Static DPC++ output");

  const snapshot = readCanonicalBuildJson(resultFile, 8 << 20, "Linux static DPC++ result"),
    result = /** @type {ReturnType<typeof buildLinuxStaticSdk>} */ (snapshot.value),
    { value: before, sha256: beforeSha256 } = readCanonicalBuildJson(beforeFile, 8 << 20, "Linux static DPC++ before-state");
  ensure(isRecord(before) && isRecord(result) && isRecord(result.compilerVersions) && isRecord(result.inputs) &&
    isRecord(result.audit),
  "Linux static DPC++ result or before-state is malformed");
  const jobs = expectedJobs ?? recordedParallelJobs(before["compile"]),
    { prepared } = verifyPreparedRoots(sources, path.dirname(sources), "linux"),
    roots = Object.fromEntries(Object.entries(prepared).map(([ name, row ]) => [ name, row.root ])),
    plan = linuxStaticSdkPlan(roots, sdk, cuda, output, tools, jobs),
    inputs = linuxStaticInputs(sources, fileHash(sources), sdk, tools),
    headers = linuxSdkHeaders(sdk, cuda), archive = path.join(plan.build, "libmom-sycl-static.a"),
    compilers = new Set([ path.join(sdk, "bin/clang++"), ...Object.values(plan.hostCompilers) ]);
  checkFile(archive, "Linux static DPC++ archive", true);
  ensure(result.version === 1 && result.target === "linux" && isDeepStrictEqual(result.pins, pins) &&
    result.sourcesFile === sources &&
    hasBuildScope(result, buildScopes.buildOnly) && result.archive === archive && isStaticArchive(archive) &&
    fileHash(archive) === result.sha256 && isDeepStrictEqual(result.inputs, inputs) &&
    isDeepStrictEqual(result.headers, headers) && isDeepStrictEqual(result.hostCompilers, plan.hostCompilers) &&
    isDeepStrictEqual(before, { sourcesFile: sources, inputs, headers, recipe: result.recipe,
      hostCompilers: plan.hostCompilers, compilerEnvironment: plan.compilerEnvironment,
      compilerVersions: result.compilerVersions, configure: plan.configure, compile: plan.compile }) &&
    isDeepStrictEqual(Object.keys(result.compilerVersions).sort(), [ ...compilers ].sort()) &&
    !Object.values(result.compilerVersions).some(version => typeof version !== "string" || !version.trim() ||
      version.includes("\0")) &&
    result.scope === scope && fileHash(beforeFile) === beforeSha256,
  "Linux static DPC++ result or component does not bind the admitted inputs");
  sdkIdentity(result.compilerVersions[path.join(sdk, "bin/clang++")] || "", fs.readFileSync(path.join(sdk, ".mom-toolchain-sha256"), "utf8"));
  verifyStaticArtifacts(result.audit.artifacts, plan.build);
  verifyLinuxSysrootRecord(result.sysroot, "Linux static DPC++ SDK");
  verifySourceInputs(result.recipe, linuxStaticSdkRecipe(), "Linux static DPC++ SDK");
  verifyStaticDependencies(result.dependencies);
  dpcppComponentInputs(output + ".component", { path: resultFile, sha256: snapshot.sha256 });
  return result;
}

module.exports = { linuxStaticInputs, linuxStaticSdkRecipe, linuxStaticSdkPlan, linuxSdkHeaders,
  linuxSdkDependencies, buildLinuxStaticSdk, verifyStaticArtifacts, verifyStaticDependencies, auditLinuxStaticSdk };
runProducerCli(require.main === module, "Linux SDK production failed", ([ sources, sdk, cuda, output, cmake, ninja, jobs = "2", cc, cxx, ...extra ]) => {
  ensure(sources && sdk && cuda && output && cmake && ninja && !extra.length && Boolean(cc) === Boolean(cxx),
    "Usage: build-native-dpcpp-sdk.js /sources.json /DPC++ /CUDA /new-output /cmake /ninja [jobs [host-cc host-cxx]]");
  buildLinuxStaticSdk(sources, sdk, cuda, output, { cmake, ninja, ...(cc && cxx ? { cc, cxx } : {}) },
    Number(jobs));
});
