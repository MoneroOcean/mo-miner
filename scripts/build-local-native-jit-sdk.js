"use strict";

// Continue the admitted local source/LLVM/input/resource cohort through the existing
// build-only JIT and static DPC++ producers. This is deliberately not a release command.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const local = require("./build-local-native-sdk"), nativeCi = require("./native-ci-linux-jit");
const { verifyLinuxLlvmAdmission } = require("./build-native-llvm-sdk");
const { auditDpcppCudaInputs } = require("./native-dpcpp-cuda-inputs");
const { jitSdkConfig } = require("./build-native-jit-sdk");
const { jitInitialEvidence, jitPhaseEvidence, jitPhases: phases } = require("./native-jit-stages");
const { jitSdkOutputs, linuxJitSdkBuildPlan, verifyPreparedRoots, regularFile, linkedCompilerArchives,
  auditCompilerIsolation, auditStaticDpcpp } = require("./native-linux-jit");
const { canonicalBuildDirectory, hasExactBuildFields, readBuildJson, writeJsonExclusive } =
  require("./build-source-inputs");
const repo = fs.realpathSync(path.resolve(__dirname, ".."));

/** Stable outputs are owned by the admitted workspace; interrupted evidence is never cleared.
 * @param {string} workspace */
function localJitSdkPaths(workspace) {
  if (typeof workspace !== "string" || !path.isAbsolute(workspace) || path.resolve(workspace) !== workspace) {
    throw new Error("Local JIT SDK workspace must be a canonical absolute path");
  }
  return { workspace, configFile: path.join(workspace, "compiler-sdk.json"), ...jitSdkOutputs(workspace) };
}

/** Build the explicit context from completed local stages without acquiring or repairing inputs.
 * @param {string} workspace */
function localJitSdkContextFromWorkspace(workspace) {
  const paths = local.supportPaths(workspace);
  return { source: { workspace, compilerFetch: paths.compilerFetch, compilerSources: paths.compilerSources,
    buildInputs: paths.buildInputs, llvmSdk: paths.llvmSdk },
  inputs: { workspace, dpcppRoot: path.join(paths.dpcppCudaRoot, "dpcpp"), cudaRoot: path.join(paths.dpcppCudaRoot, "cuda"),
    manifest: path.join(paths.dpcppCudaRoot, "inputs.json") },
  resources: { workspace, root: paths.linuxJitResources, target: "x86_64-unknown-linux-gnu" }};
}

/** Require exact outputs from the existing source, input, and resource slices.
 * @param {unknown} value */
function localJitSdkContext(value) {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      !hasExactBuildFields(value, [ "inputs", "resources", "source" ])) {
    throw new Error("Local JIT SDK needs only admitted source, DPC++/CUDA, and resource stage results");
  }
  const context = /** @type {{source?:{workspace?:unknown,compilerFetch?:unknown,compilerSources?:unknown,buildInputs?:unknown,llvmSdk?:unknown},
    inputs?:{workspace?:unknown,dpcppRoot?:unknown,cudaRoot?:unknown,manifest?:unknown},
    resources?:{workspace?:unknown,root?:unknown,target?:unknown}}} */ (value),
    source = context.source, inputs = context.inputs, resources = context.resources;
  if (!source || !inputs || !resources || typeof source.workspace !== "string" || source.workspace !== inputs.workspace ||
      source.workspace !== resources.workspace) { throw new Error("Local JIT SDK stage results must share one admitted workspace"); }
  canonicalBuildDirectory(source.workspace, "Admitted native SDK workspace");
  canonicalBuildDirectory(path.join(source.workspace, "sources"), "Native SDK workspace source directory");
  const root = local.admitWorkspace(source.workspace, repo), paths = local.supportPaths(root), expected = localJitSdkContextFromWorkspace(root);
  if (source.compilerFetch !== paths.compilerFetch || source.compilerSources !== paths.compilerSources ||
      source.buildInputs !== paths.buildInputs || source.llvmSdk !== paths.llvmSdk ||
      inputs.dpcppRoot !== expected.inputs.dpcppRoot || inputs.cudaRoot !== expected.inputs.cudaRoot || inputs.manifest !== expected.inputs.manifest ||
      resources.root !== paths.linuxJitResources || resources.target !== expected.resources.target) {
    throw new Error("Local JIT SDK inputs do not match the exact admitted workspace paths and target");
  }
  return { source: expected.source, inputs: expected.inputs, resources: expected.resources, paths: localJitSdkPaths(root), support: paths };
}

/** @param {ReturnType<typeof localJitSdkContext>} context @param {{cmake:string,ninja:string,cc:string,cxx:string}} tools
 * @param {number} jobs */
function localJitSdkConfig(context, tools, jobs) {
  const { cmake, ninja, cc, cxx } = tools;
  return jitSdkConfig(linuxJitSdkBuildPlan(jitState(context), "configure", { cmake, ninja, cc, cxx }, jobs).config);
}

/** @param {ReturnType<typeof localJitSdkContext>} context */
function jitState(context) {
  return { ...context.paths, dpcpp: context.inputs, linux: local.localDpcppCudaState(context.support).linux,
    resources: context.resources };
}

/** Read-only admission for every explicit prerequisite. This runs only after the internal
 * entry has proved its actual systemd cgroup limits. @param {ReturnType<typeof localJitSdkContext>} context
 * @param {{cmake:string,ninja:string,cc:string,cxx:string}} tools */
function auditLocalJitSdkInputs(context, tools) {
  verifyPreparedRoots(path.join(context.support.compilerSources, "sources.json"), context.support.compilerSources, "compiler");
  verifyPreparedRoots(path.join(context.support.linuxSources, "sources.json"), context.support.linuxSources, "linux");
  verifyLinuxLlvmAdmission(context.support.llvmSdk);
  auditDpcppCudaInputs(local.localDpcppCudaState(context.support), readBuildJson(context.inputs.manifest));
  local.runLocalJitResourceChild("audit", context.paths.workspace, tools);
}

/** Return the last complete phase name while rejecting gaps and impossible result ordering.
 * Receipt contents are admitted separately by the public read-only phase auditor.
 * @param {string} output @returns {string} */
function localJitSdkPhasePrefix(output) {
  canonicalBuildDirectory(output, "Local JIT compiler output");
  const names = new Set(fs.readdirSync(output)), allowed = new Set([ "build", ...jitInitialEvidence ]);
  let missing = false, latest = "";
  for (const phase of phases) {
    const evidence = jitPhaseEvidence(phase);
    if (!names.has("stage-" + phase + ".json")) {
      if (evidence.some(name => name.endsWith(".log") && names.has(name))) {
        throw new Error("Local JIT phase has interrupted logs without its completion receipt; preserve the output");
      }
      missing = true;
      continue;
    }
    if (missing) { throw new Error("Local JIT SDK phases are not a contiguous prefix; preserve the output"); }
    for (const name of evidence) { allowed.add(name); }
    latest = phase;
  }
  if (!latest) { throw new Error("Local JIT output is interrupted before the configure receipt; preserve the output"); }
  if (latest !== "link" && names.has("result.json")) {
    throw new Error("Local JIT result exists before the final link phase; preserve the output");
  }
  canonicalBuildDirectory(path.join(output, "build"), "Local JIT build tree");
  for (const name of allowed) {
    if (name !== "build") { regularFile(path.join(output, name), "Local JIT evidence"); }
  }
  for (const name of fs.readdirSync(output)) {
    if (!allowed.has(name)) { throw new Error("Unrecognized local JIT output entry; preserve the output: " + name); }
  }
  return latest;
}

/** Full build-only continuation, called from the internal scope-checked entry.
 * @param {unknown} context @param {{cmake:string,ninja:string,cc:string,cxx:string}} tools
 * @param {{verifyScope?:()=>unknown,run?:typeof local.runCommand,auditInputs?:typeof auditLocalJitSdkInputs,
 *   auditCompiler?:(output:string,config:ReturnType<typeof localJitSdkConfig>,phase:string)=>unknown}} [dependencies] */
function runLocalJitSdkChild(context, { cmake, ninja, cc, cxx }, dependencies = {}) {
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  const selected = localJitSdkContext(context), paths = selected.paths, tools = { cmake, ninja, cc, cxx },
    env = { ...process.env, MOM_AOT_BUILD_ONLY: "1" }, jobs = local.localBuildJobs(env), run = dependencies.run || local.runCommand,
    auditInputs = dependencies.auditInputs || auditLocalJitSdkInputs,
    auditCompiler = dependencies.auditCompiler || nativeCi.auditLinuxJitCompilerState;
  auditInputs(selected, tools);

  const outputStat = fs.lstatSync(paths.output, { throwIfNoEntry: false }),
    configStat = fs.lstatSync(paths.configFile, { throwIfNoEntry: false });
  const isolationStat = fs.lstatSync(paths.isolation, { throwIfNoEntry: false }), staticStat = fs.lstatSync(paths.staticOutput, { throwIfNoEntry: false }),
    componentStat = fs.lstatSync(paths.staticComponent, { throwIfNoEntry: false });
  if (!outputStat && (isolationStat || staticStat || componentStat)) { throw new Error("Local JIT downstream output exists before its compiler SDK; preserve the workspace"); }
  if (Boolean(staticStat) !== Boolean(componentStat) || (staticStat && !isolationStat)) {
    throw new Error("Local static DPC++ output is incomplete or out of order; preserve the workspace");
  }
  // A warm compiler keeps the job count its config recorded; that count is provenance, not an output input.
  if (configStat) { regularFile(paths.configFile, "Local JIT SDK config"); }
  const recorded = configStat ? readBuildJson(paths.configFile) : undefined,
    config = localJitSdkConfig(selected, tools, configStat ? recorded?.jobs : jobs);
  if (configStat) {
    if (!isDeepStrictEqual(recorded, config)) {
      throw new Error("Local JIT SDK config changed; preserve the workspace");
    }
  } else {
    if (outputStat) { throw new Error("Local JIT compiler output exists without its original config; preserve the workspace"); }
    writeJsonExclusive(paths.configFile, config, 0o600);
  }
  const state = jitState(selected), last = outputStat ? localJitSdkPhasePrefix(paths.output) : "";
  if (last) { auditCompiler(paths.output, config, last); }
  /** @param {{script:string,args:string[]} | undefined} command @param {string} label */
  function execute(command, label) {
    if (!command) { throw new Error("Missing Linux JIT producer command"); }
    run(process.execPath, [ path.join(repo, command.script), ...command.args ], { label, env, cwd: repo });
  }
  for (const phase of phases.slice(phases.indexOf(last) + 1)) {
    const plan = linuxJitSdkBuildPlan(state, phase, tools, config.jobs);
    execute(plan.commands[0], phase === "configure" ? "Local JIT SDK configure" : "Local JIT SDK phase " + phase);
    auditCompiler(paths.output, config, phase);
  }
  const libraries = linkedCompilerArchives(state),
    [ isolate, build ] = linuxJitSdkBuildPlan(state, "static-dpcpp", tools, jobs).commands;
  if (!isolationStat) { execute(isolate, "Local compiler isolation"); }
  auditCompilerIsolation(state, libraries);
  if (!staticStat) { execute(build, "Local static DPC++ SDK"); }
  auditStaticDpcpp(state, config, tools, libraries);
  return { workspace: paths.workspace, compilerSdk: paths.output, compilerIsolation: paths.isolation,
    isolatedObject: paths.isolatedObject, staticDpcppSdk: paths.staticOutput, staticComponent: paths.staticComponent,
    buildOnly: true, executed: false, publicationQualified: false };
}

/** Build or readmit the local source-JIT/static-DPC++ slice under the established memory cap.
 * @param {{source:unknown,inputs:unknown,resources:unknown}} context
 * @param {import("./build-local-native-sdk").StageDependencies} [dependencies] */
function buildLocalLinuxJitSdk(context, dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local Linux JIT SDK currently requires Linux x64"); }
  const selected = localJitSdkContext(context), paths = selected.paths,
    { runnerTools, invoke } = local.localStageRunner(dependencies),
    tools = { cmake: runnerTools.cmake, ninja: runnerTools.ninja, cc: runnerTools.cc, cxx: runnerTools.cxx },
    initial = Object.fromEntries([ paths.output, paths.isolation, paths.staticOutput,
      paths.staticComponent ].map(file =>
      [ file, Boolean(fs.lstatSync(file, { throwIfNoEntry: false })) ]));
  local.localJitToolsReceipt(tools);
  invoke("systemd memory-limit preflight", process.execPath, [ __filename, "--memory-probe" ]);
  invoke("Local Linux JIT SDK build-only slice", process.execPath,
    [ __filename, "--local-jit-sdk", paths.workspace, tools.cmake, tools.ninja, tools.cc, tools.cxx ]);
  return { workspace: paths.workspace, compilerSdk: paths.output, compilerIsolation: paths.isolation,
    isolatedObject: paths.isolatedObject, staticDpcppSdk: paths.staticOutput, staticComponent: paths.staticComponent,
    reused: { compilerSdk: initial[paths.output], compilerIsolation: initial[paths.isolation], staticDpcppSdk: initial[paths.staticOutput],
      staticComponent: initial[paths.staticComponent] },
    buildOnly: true, executed: false, publicationQualified: false };
}

/** @param {string[]} argv @param {()=>unknown} [verifyScope]
 * @param {{run?:typeof local.runCommand,auditInputs?:typeof auditLocalJitSdkInputs,
 *   auditCompiler?:(output:string,config:ReturnType<typeof localJitSdkConfig>,phase:string)=>unknown}} [dependencies] */
function main(argv, verifyScope = local.verifyCurrentMemoryScope, dependencies = {}) {
  const [ command, ...args ] = argv;
  if (command === "--memory-probe" && args.length === 0) { verifyScope(); return; }
  if (command === "--workspace" && args.length === 1 && args[0]) {
    const context = localJitSdkContextFromWorkspace(args[0]);
    return buildLocalLinuxJitSdk(context);
  }
  if (command !== "--local-jit-sdk" || args.length !== 5 || args.some(value => !value)) {
    throw new Error("Usage: node scripts/build-local-native-jit-sdk.js --workspace /workspace\n" +
      "       node scripts/build-local-native-jit-sdk.js --local-jit-sdk /workspace /cmake /ninja /icx /icpx");
  }
  const [ workspace, cmake, ninja, cc, cxx ] = args;
  if (![ workspace, cmake, ninja, cc, cxx ].every(value => path.isAbsolute(value || "") && path.resolve(value || "") === value)) {
    throw new Error("Local JIT SDK internal paths must be canonical and absolute");
  }
  return runLocalJitSdkChild(localJitSdkContextFromWorkspace(workspace || ""), { cmake: cmake || "", ninja: ninja || "", cc: cc || "", cxx: cxx || "" },
    { ...dependencies, verifyScope });
}

if (require.main === module) {
  try { main(process.argv.slice(2)); } catch (error) { console.error(error instanceof Error ? error.message : String(error)); process.exitCode = 1; }
}

module.exports = { localJitSdkPaths, localJitSdkContextFromWorkspace, localJitSdkContext, localJitSdkConfig,
  localJitSdkPhasePrefix, runLocalJitSdkChild, buildLocalLinuxJitSdk, main };
