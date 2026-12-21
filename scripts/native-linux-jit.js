"use strict";

// Original Linux source-JIT and static component. Both adapters supply admitted roots.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const { jitPhases, linuxJitPhases } = require("./native-jit-stages");
const { verifyPreparedSdkSources } = require("./prepare-native-sdk-sources");
const { dpcppEntries, compilerArchives } = require("./native-compiler-isolation");
const { linuxStaticSdkRecipe, linuxStaticInputs, linuxSdkHeaders, linuxStaticSdkPlan,
  buildLinuxStaticSdk: _buildLinuxStaticSdk } = require("./build-native-dpcpp-sdk");
const { dpcppComponentInputs } = require("./native-dpcpp-component");
const { pins, auditArtifactNames } = require("./native-dpcpp-pins");
const { isRecord, isSha256, regularFile: checkFile, canonicalBuildDirectory, hasExactBuildFields, fileHash,
  readBuildJson, readBuildText, verifySourceInputs, buildFileInputs, verifyBuildDirectoryEntries,
  recordedParallelJobs } = require("./build-source-inputs");
const { verifyLinuxSysrootRecord } = require("./native-linux-sysroot");
const { isStaticArchive } = require("./native-audit");

/** @param {string} file @param {string} label */
function regularFile(file, label) { checkFile(file, label, true); }

/** @param {string} root */
function jitResourceOutputs(root) {
  return { root, emitter: path.join(root, "emitter"), bootstrap: path.join(root, "bootstrap"),
    bootstrapBuild: path.join(root, "bootstrap/build"), bootstrapOverlay: path.join(root, "bootstrap-overlay"),
    bootstrapOverlayEvidence: path.join(root, "bootstrap-overlay.json"),
    base: path.join(root, "base"), profile: path.join(root, "resource-profile.json"),
    resources: path.join(root, "resources"), configureEvidence: path.join(root, "bootstrap-configure.json") };
}

/** @param {string} root */
function jitSdkOutputs(root) {
  const isolation = path.join(root, "compiler-isolation"), staticOutput = path.join(root, "static-dpcpp-sdk");
  return { output: path.join(root, "compiler-sdk"), isolation, staticOutput,
    isolatedObject: path.join(isolation, "isolated/compiler.o"), staticComponent: staticOutput + ".component" };
}

/** @typedef {ReturnType<typeof jitSdkOutputs> & {configFile:string,
 * linux:{preparedReceipt:string,compilerPreparedReceipt:string},
 * dpcpp:{dpcppRoot:string,cudaRoot:string}, resources:{root:string}}} LinuxJitState */

/** Pure plans use the existing producer CLIs and exact same-run artifact names.
 * @param {LinuxJitState} state @param {string} phase
 * @param {{cmake:string,ninja:string,cc:string,cxx:string}} tools @param {number} [jobs] */
function linuxJitSdkBuildPlan(state, phase, tools, jobs = 4) {
  if (!Number.isInteger(jobs) || jobs < 1 || jobs > 16 || !linuxJitPhases.includes(phase) ||
      !hasExactBuildFields(tools, [ "cc", "cmake", "cxx", "ninja" ]) ||
      Object.values(tools).some(file => typeof file !== "string" || !path.isAbsolute(file) || /[\r\n\0]/.test(file))) {
    throw new Error("Linux source-JIT needs an existing producer phase and four explicit tools");
  }
  if (jitPhases.includes(phase)) {
    /** @type {import("./build-native-jit-sdk").Config} */
    const config = { version: 1, target: "linux", sources: state.linux.compilerPreparedReceipt,
      sdk: state.dpcpp.dpcppRoot, resources: path.join(state.resources.root, "resources"), tools, jobs };
    const args = [ state.configFile, state.output, phase ];
    return { config, commands: [{ script: "scripts/build-native-jit-sdk.js", args }]};
  }
  return { commands: [
    { script: "scripts/native-compiler-isolation.js", args: [ path.join(state.output, "build"), state.isolation ]},
    { script: "scripts/build-native-dpcpp-sdk.js", args: [ state.linux.preparedReceipt, state.dpcpp.dpcppRoot,
      state.dpcpp.cudaRoot, state.isolatedObject, state.staticOutput, tools.cmake, tools.ninja, String(jobs),
      tools.cc, tools.cxx ]},
  ]};
}

/** Verify the producer's stable root map in addition to its content receipt.
 * @param {string} receiptFile @param {string} output @param {"compiler"|"linux"} target */
function verifyPreparedRoots(receiptFile, output, target) {
  const receipt = verifyPreparedSdkSources(receiptFile, target), rows = receipt.prepared;
  for (const name of Object.keys(rows)) {
    const root = path.join(output, name);
    if (rows[name]?.root !== root) { throw new Error("Prepared " + target + " source root changed: " + name); }
    canonicalBuildDirectory(root, "Prepared " + target + " source root");
  }
  return receipt;
}

const isolationScope =
  "Original static compiler graph isolated; NOT execution, host-JIT bridge, GPU or release qualification";

/** @param {LinuxJitState} state */
function linkedCompilerArchives(state) {
  const { output } = state, link = readBuildJson(path.join(output, "stage-link.json")),
    libraries = compilerArchives(readBuildText(path.join(output, "commands.log")), path.join(output, "build"));
  if (!isRecord(link) || !isDeepStrictEqual(link["libraries"], libraries)) {
    throw new Error("JIT SDK archive graph changed after final phase admission");
  }
  return libraries;
}

/** Check the isolation producer's output against the admitted public compiler archive graph.
 * @param {LinuxJitState} state @param {string[]} libraries */
function auditCompilerIsolation(state, libraries) {
  const root = state.isolation, raw = path.join(root, "compiler-raw.o"), receiptFile = path.join(root, "result.json"),
    isolatedReceiptFile = path.join(root, "isolated/result.json"), object = state.isolatedObject;
  canonicalBuildDirectory(root, "Linux compiler isolation output"); regularFile(raw, "Original compiler partial link");
  regularFile(receiptFile, "Compiler isolation receipt"); regularFile(isolatedReceiptFile, "Isolated compiler receipt");
  regularFile(object, "Isolated compiler object");
  canonicalBuildDirectory(path.dirname(object), "Isolated compiler output");
  const logs = (/** @type {string[]} */ labels) => labels.flatMap(label => [ label + ".log", label + ".command.json" ]);
  verifyBuildDirectoryEntries(state.isolation, [ "compiler-raw.o", "isolated", "result.json",
    ...logs([ "original-graph", "partial-link" ]) ], "Compiler partial link");
  verifyBuildDirectoryEntries(path.dirname(state.isolatedObject), [ "compiler.o", "rename.map", "result.json",
    ...logs([ "header", "definitions", "groups", "isolate", "isolated-definitions", "isolated-groups", "undefined" ]) ],
  "Isolated compiler");

  const result = readBuildJson(receiptFile), isolated = readBuildJson(isolatedReceiptFile),
    entryPoints = [ ...dpcppEntries ];
  /** @param {unknown} value @param {number} minimum */
  const count = (value, minimum) => typeof value === "number" && Number.isInteger(value) && value >= minimum;
  if (!isRecord(result) || !isRecord(isolated) ||
      !isDeepStrictEqual(result, { archives: libraries, ...isolated, scope: isolationScope }) ||
      !isDeepStrictEqual(isolated, { input: raw, object, prefix: "mom_dpcpp23_", entryPoints,
        definitions: isolated["definitions"], groups: isolated["groups"], renamed: isolated["renamed"],
        inputSha256: fileHash(raw), objectSha256: fileHash(object) }) ||
      !count(result["definitions"], entryPoints.length) || !count(result["groups"], 0) ||
      !count(result["renamed"], 1) || result["scope"] !== isolationScope) {
    throw new Error("Linux compiler isolation evidence does not bind the original JIT graph and output bytes");
  }
  return result;
}

/** Admit only a static SDK recipe matching the current public producer source footprint.
 * @param {unknown} value */
function verifyStaticSdkRecipe(value) {
  verifySourceInputs(value, linuxStaticSdkRecipe(), "Linux static DPC++ SDK");
  return value;
}

/** The public static producer records exact header dependency digests as an absolute-path map.
 * @param {unknown} value */
function verifyStaticDependencies(value) {
  if (!isRecord(value)) { throw new Error("Linux static DPC++ dependencies must be a file-hash map"); }
  const files = Object.keys(value);
  if (!files.length || files.length > 65536 || files.some(file =>
    !path.isAbsolute(file) || path.resolve(file) !== file || !isSha256(value[file]))) {
    throw new Error("Linux static DPC++ dependency map is malformed or exceeds bounds");
  }
  const current = buildFileInputs(files);
  if (!isDeepStrictEqual(value, current)) {
    throw new Error("Linux static DPC++ dependency inputs changed after production");
  }
  return current;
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
        !Number.isSafeInteger(bytes) || !isSha256(sha256)) { throw new Error(invalid); }
    regularFile(executable, "Static DPC++ audit artifact");
    if (fs.statSync(executable).size !== bytes || fileHash(executable) !== sha256) { throw new Error(invalid); }
  }
}

/** Read-only admission for the completed static DPC++ component and its source-JIT inputs.
 * @param {LinuxJitState} state @param {import("./build-native-jit-sdk").Config} config
 * @param {{cmake:string,ninja:string,cc:string,cxx:string}} tools @param {string[]} libraries
 * @param {number} [expectedJobs] Fresh CI runs know the launched count. Local resumes retain recorded parallelism. */
function auditStaticDpcpp(state, config, tools, libraries, expectedJobs) {
  const { staticOutput: output, staticComponent: componentRoot, isolatedObject, dpcpp, linux } = state,
    resultFile = path.join(output, "result.json"), sources = linux.preparedReceipt;
  canonicalBuildDirectory(output, "Linux static DPC++ output"); regularFile(resultFile, "Linux static DPC++ result");
  canonicalBuildDirectory(componentRoot, "Static DPC++ component");
  verifyBuildDirectoryEntries(state.staticComponent, [ "component.json", "objects", "lib" ], "Static DPC++ component");
  verifyBuildDirectoryEntries(state.staticOutput, [ "build", "hwloc", "before.json", "result.json", "configure.log",
    "build.log", "dependencies.log" ], "Static DPC++ output");

  const result = /** @type {ReturnType<typeof _buildLinuxStaticSdk>} */ (readBuildJson(resultFile)),
    before = readBuildJson(path.join(output, "before.json")),
    receipt = path.join(componentRoot, "component.json"), componentReceipt = readBuildJson(receipt);
  if (!isRecord(before) || !isRecord(result) || !isRecord(result.compilerVersions) || !isRecord(result.inputs) ||
      !isRecord(result.audit) || !isRecord(componentReceipt) || !isRecord(componentReceipt["producer"])) {
    throw new Error("Linux static DPC++ result, before-state or component receipt is malformed");
  }
  const { dpcppRoot: sdk, cudaRoot: cuda } = dpcpp, jobs = expectedJobs ?? recordedParallelJobs(before["compile"]),
    { prepared } = verifyPreparedRoots(sources, path.dirname(sources), "linux"),
    roots = Object.fromEntries(Object.entries(prepared).map(([ name, row ]) => [ name, row.root ])),
    plan = linuxStaticSdkPlan(roots, sdk, cuda, isolatedObject, output, tools, jobs),
    inputs = linuxStaticInputs(sources, fileHash(sources), sdk, isolatedObject, tools),
    headers = linuxSdkHeaders(sdk, cuda), archive = path.join(plan.build, "libmom-sycl-static.a"),
    compilers = new Set([ path.join(sdk, "bin/clang++"), ...Object.values(plan.hostCompilers) ]),
    component = dpcppComponentInputs(componentRoot), producer = componentReceipt["producer"];
  regularFile(archive, "Linux static DPC++ archive");
  if (result.version !== 1 || result.target !== "linux" || !isDeepStrictEqual(result.pins, pins) ||
      result.sourcesFile !== sources || result.buildOnly !== true || result.executed !== false ||
      result.publicationQualified !== false || result.archive !== archive || !isStaticArchive(archive) ||
      fileHash(archive) !== result.sha256 || !isDeepStrictEqual(result.inputs, inputs) ||
      config.sdk !== sdk || config.sources !== linux.compilerPreparedReceipt ||
      config.resources !== path.join(state.resources.root, "resources") || !isDeepStrictEqual(config.tools, tools) ||
      !isDeepStrictEqual(result.headers, headers) || !isDeepStrictEqual(result.hostCompilers, plan.hostCompilers) ||
      !isDeepStrictEqual(before, { sourcesFile: sources, inputs, headers, recipe: result.recipe,
        hostCompilers: plan.hostCompilers, compilerEnvironment: plan.compilerEnvironment,
        compilerVersions: result.compilerVersions, configure: plan.configure, compile: plan.compile }) ||
      !isDeepStrictEqual(Object.keys(result.compilerVersions).sort(), [ ...compilers ].sort()) ||
      Object.values(result.compilerVersions).some(version => typeof version !== "string" || !version.trim() ||
        version.includes("\0")) ||
      result.scope !== "Original full Linux SYCL/UR/static loader sources with isolated source JIT; " +
        "no GPU, runtime, mining or publication qualification" ||
      producer["path"] !== resultFile || producer["sha256"] !== fileHash(resultFile) ||
      component.files[receipt] !== fileHash(receipt)) {
    throw new Error("Linux static DPC++ result or component does not bind the admitted source-JIT inputs");
  }
  verifyStaticArtifacts(result.audit.artifacts, plan.build);
  verifyLinuxSysrootRecord(result.sysroot, "Linux static DPC++ SDK");
  verifyStaticSdkRecipe(result.recipe);
  verifyStaticDependencies(result.dependencies);
  if (!libraries.length || !result.inputs[isolatedObject] ||
      component.files[path.join(componentRoot, "lib/libmom-sycl-static.a")] === undefined) {
    throw new Error("Linux static DPC++ component is incomplete");
  }
  return result;
}

module.exports = { jitResourceOutputs, jitSdkOutputs, linuxJitSdkBuildPlan, verifyPreparedRoots, regularFile,
  linkedCompilerArchives, auditCompilerIsolation, auditStaticDpcpp, verifyStaticArtifacts, verifyStaticSdkRecipe,
  verifyStaticDependencies };
