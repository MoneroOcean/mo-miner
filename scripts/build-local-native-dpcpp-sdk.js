"use strict";

// Continue the admitted local compiler inputs through the static Linux SYCL runtime producer.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const local = require("./build-local-native-sdk");
const { requireLinuxSysroot } = require("./native-linux-sysroot");
const { auditLinuxStaticSdk } = require("./build-native-dpcpp-sdk");
const { buildScopes, checkBuild, canonicalBuildDirectory, hasExactBuildFields, runCliMain,
  validateNamedTools } = require("./build-source-inputs");
const repo = fs.realpathSync(path.resolve(__dirname, ".."));

const stage = local.compilerStage(__filename, "static DPC++", "Local static DPC++ SDK build-only slice",
  [ "cmake", "ninja", "cc", "cxx" ]);

/** @param {string} workspace */
function localDpcppSdkPaths(workspace) {
  if (!local.canonicalAbsolute(workspace)) { throw new Error("Local static DPC++ workspace must be canonical and absolute"); }
  const staticOutput = path.join(workspace, "static-dpcpp-sdk");
  return { workspace, staticOutput, staticComponent: staticOutput + ".component" };
}

/** Require the original source and DPC++/CUDA stage paths from one marked workspace.
 * @param {unknown} value */
function localDpcppSdkContext(value) {
  checkBuild(hasExactBuildFields(value, [ "inputs", "source" ]),
    "Local static DPC++ needs only admitted source and DPC++/CUDA stage results");
  const { source, inputs } = /** @type {{source:unknown,inputs:unknown}} */ (value),
    compiler = local.admitCompilerContext(source, inputs, "static DPC++",
      "Local static DPC++ inputs do not match the exact admitted workspace paths");
  return { ...compiler, paths: localDpcppSdkPaths(compiler.source.workspace) };
}

/** A missing half is an interrupted build. Neither half can be regenerated independently.
 * @param {ReturnType<typeof localDpcppSdkPaths>} paths */
function existingSdk(paths) {
  const output = canonicalBuildDirectory(paths.staticOutput, "Local static DPC++ output", true),
    component = canonicalBuildDirectory(paths.staticComponent, "Local static DPC++ component", true);
  if (output !== component) { throw new Error("Local static DPC++ output is incomplete; preserve the workspace"); }
  return output;
}

/** @typedef {{cmake:string,ninja:string,cc:string,cxx:string}} DpcppTools */

/** Internal arguments cannot select a different compiler, CMake or Ninja from the local toolchain.
 * @param {ReturnType<typeof localDpcppSdkContext>} context @param {DpcppTools} tools @param {NodeJS.ProcessEnv} env */
function auditLocalDpcppSdkInputs(context, tools, env) {
  requireLinuxSysroot(env);
  checkBuild(isDeepStrictEqual(tools, stage.select(local.localTools(env))),
    "Local static DPC++ tools differ from the current pinned selection");
  local.auditLocalCompilerInputs(context.support);
}

/** Build or re-admit the static SDK inside the verified memory scope.
 * @param {unknown} context @param {DpcppTools} tools
 * @param {{verifyScope?:()=>unknown,run?:typeof local.runCommand,auditInputs?:typeof auditLocalDpcppSdkInputs,
 *   auditSdk?:typeof auditLinuxStaticSdk}} [dependencies] */
function runLocalDpcppSdkChild(context, tools, dependencies = {}) {
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  const selected = localDpcppSdkContext(context), paths = selected.paths, reused = existingSdk(paths),
    env = { ...process.env, MOM_AOT_BUILD_ONLY: "1", MOM_LINUX_SYSROOT: selected.support.sysroot },
    sources = path.join(selected.support.linuxSources, "sources.json"), { dpcppRoot, cudaRoot } = selected.inputs,
    jobs = local.localBuildJobs(env);
  validateNamedTools(tools, stage.names,
    "Local static DPC++ tools must be canonical absolute paths", local.canonicalAbsolute);
  (dependencies.auditInputs || auditLocalDpcppSdkInputs)(selected, tools, env);
  if (!reused) {
    (dependencies.run || local.runCommand)(process.execPath, [ path.join(repo, "scripts/build-native-dpcpp-sdk.js"),
      sources, dpcppRoot, cudaRoot, paths.staticOutput, tools.cmake, tools.ninja, String(jobs), tools.cc, tools.cxx ],
    { label: "Local static DPC++ SDK", env, cwd: repo });
  }
  // A reused output keeps the parallelism its compile command recorded.
  (dependencies.auditSdk || auditLinuxStaticSdk)(sources, dpcppRoot, cudaRoot, paths.staticOutput, tools,
    reused ? undefined : jobs);
  return { workspace: paths.workspace, staticDpcppSdk: paths.staticOutput, staticComponent: paths.staticComponent,
    ...buildScopes.buildOnly };
}

/** Build or re-admit the static SDK under the established memory cap.
 * @param {{source:unknown,inputs:unknown}} context
 * @param {import("./build-local-native-sdk").StageDependencies} [dependencies] */
function buildLocalLinuxDpcppSdk(context, dependencies = {}) {
  checkBuild(process.platform === "linux" && process.arch === "x64", "Local static DPC++ SDK requires Linux x64");
  const paths = localDpcppSdkContext(context).paths, reused = existingSdk(paths),
    { runnerTools: tools, invoke } = local.localStageRunner(dependencies);
  stage.launch(invoke, paths.workspace, tools);
  return { workspace: paths.workspace, staticDpcppSdk: paths.staticOutput, staticComponent: paths.staticComponent,
    reused, ...buildScopes.buildOnly };
}

/** @param {string[]} argv @param {()=>unknown} [verifyScope]
 * @param {Parameters<typeof runLocalDpcppSdkChild>[2]} [dependencies] */
function main(argv, verifyScope = local.verifyCurrentMemoryScope, dependencies = {}) {
  return stage.cli(argv, verifyScope,
    workspace => buildLocalLinuxDpcppSdk(local.localCompilerContextFromWorkspace(workspace)),
    (workspace, tools) => runLocalDpcppSdkChild(local.localCompilerContextFromWorkspace(workspace), tools, { ...dependencies, verifyScope }));
}

runCliMain(require.main === module, main);

module.exports = { localDpcppSdkPaths, localDpcppSdkContext, runLocalDpcppSdkChild, buildLocalLinuxDpcppSdk, main };
