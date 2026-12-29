"use strict";

// Original COFF adapters share C++/C names; isolate their implementations and retain one
// original opaque dispatch factory each. Driver thunks derive signatures from official headers.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { isDeepStrictEqual } = require("node:util");
const { buildScopes, hasBuildScope, checkCommand, runPositionalCli, checkBuild, containsBuildPath, fileHash,
  sourceInputs, verifySourceInputs, isSha256, buildFileInputs, resolvedPath, verifyHashes, hasExactBuildFields,
  readCanonicalBuildJson, regularFile, canonicalBuildFile, sha256Text, recordedParallelJobs, verifyStableBuildJson,
  verifyStableBuildBytes, readBuildText, canonicalBuildDirectory } = require("./build-source-inputs");
const { verifyPreparedRoots, sdkSourceFiles, sdkSourceEnvironment } = require("./prepare-native-sdk-sources");
const { windowsStaticArtifacts, windowsStaticSdkRecipe, windowsStaticSdkPlan, windowsStaticSdkFiles, intelHostCompiler } = require("./build-native-windows-sdk");
const { isStaticArchive } = require("./native-audit");
const { compileCommand, dependencyHashes, windowsToolEnvironment, sdkLibraries, parseImports, validatePeHeaders } = require("./build-native-windows-controller");
const { windowsResponseFile } = require("./native-windows-application");
const { isolateCoffCompilerArchives, coffExternalFallbacks, rewriteCoffDirectives } = require("./native-compiler-isolation");
const { driverImports } = require("./native-cuda-adapter");
const { windowsDriverBindings, windowsTypedDriverAliases } = require("./native-windows-dpcpp-component"), repo = path.resolve(__dirname, "..");
const adapterKinds = [ "cuda", "level-zero-v2" ];

/** Parse only actual llvm-nm definition rows; archive headings do not name definitions. */
function adapterDefinitions(/** @type {string} */ text) {
  if (Buffer.byteLength(text) > (16 << 20)) { throw new Error("Adapter definition metadata exceeds bounds"); }
  const names = new Set();
  for (const row of text.split(/\r?\n/)) {
    if (!row.trim() || /:\s*$/.test(row)) { continue; }
    const name = row.match(/^(\S+) [A-Za-z] (?:[0-9a-f]|$)/)?.[1];
    if (!name || name.length > 4096 || names.size >= 1000000) { throw new Error("Malformed adapter definition metadata"); }
    names.add(name);
  }
  return names;
}

/** Windows SDK callers may use either a direct function or its dllimport pointer. Preserve both spellings while
 * deriving one underlying API from the actual undefined-symbol rows. @param {string} text */
function windowsDriverRequirements(text) {
  const pointers = [ ...new Set([ ...text.matchAll(/^__imp_((?:cu|nvml)[A-Z]\w*) U(?:\s|$)/gm) ].map(match => match[1] || "")) ].sort();
  const names = driverImports(text.replace(/^__imp_((?:cu|nvml)[A-Z]\w*) U(?=\s|$)/gm, "$1 U"));
  return { names, pointers };
}

/** Select the already-verified original runtime, replacing only the two isolated adapters. Constructor-only SYCL/Level
 * Zero members need whole-archive linking; both explicit CUDA objects must enter the link, since an archive-only alias
 * member can be silently skipped.
 * @param {{path: string}[]} artifacts @param {{kind: string, factory: string, archive?: string | undefined}[]} adapters
 * @param {{path: string}[]} driverObjects */
function windowsRuntimeLinks(artifacts, adapters, driverObjects) {
  if (!Array.isArray(artifacts) || artifacts.length !== windowsStaticArtifacts.length || artifacts.some(row => !row || !resolvedPath(row.path) || !/\.lib$/i.test(row.path)) ||
      !Array.isArray(adapters) || adapters.length !== 2 || !Array.isArray(driverObjects) || driverObjects.length !== 2 ||
      driverObjects.some(row => !row || !resolvedPath(row.path) || !/\.obj$/i.test(row.path))) { throw new Error("Incomplete Windows runtime link selection"); }
  const libraries = new Map(artifacts.map(row => [ path.basename(row.path), row.path ]));
  if (libraries.size !== artifacts.length || new Set(driverObjects.map(row => row.path)).size !== 2) { throw new Error("Duplicate Windows runtime link input"); }
  for (const [ index, kind ] of adapterKinds.entries()) {
    const selected = adapters[index], archive = selected?.archive;
    const original = kind === "cuda" ? "ur_adapter_cuda.lib" : "ur_adapter_level_zero_v2.lib";
    if (selected?.kind !== kind || selected.factory !== "mom_ur_" + kind.replaceAll("-", "_") + "_factory" || !resolvedPath(archive) ||
        path.basename(archive) !== kind + ".lib" || !libraries.has(original) || [ ...libraries.values() ].includes(archive)) { throw new Error("Incomplete isolated Windows adapter link input: " + kind); }
    libraries.set(original, archive);
  }
  const wholeArchives = [ "mom-sycl-static.lib", "ze_loader.lib" ].map(name => {
    const file = libraries.get(name); if (!file) { throw new Error("Missing constructor-bearing Windows runtime: " + name); } libraries.delete(name); return file;
  });
  const all = [ ...libraries.values(), ...wholeArchives ];
  if (new Set(all).size !== all.length) { throw new Error("Duplicate Windows runtime archive"); }
  checkBuild(!artifacts.some((row, i) => path.basename(row.path) !== path.basename(windowsStaticArtifacts[i] || "")) &&
    isDeepStrictEqual(driverObjects.map(row => path.basename(row.path)), [ "drivers.obj", "driver-aliases.obj" ]),
  "Invalid ordered Windows runtime link inputs");
  return { libraries: [ ...libraries.values() ], wholeArchives, objects: driverObjects.map(row => row.path) };
}

/** @typedef {{sdkFile:string, sdkSha256:string, descriptorFile:string, descriptorSha256:string,
 * sourcesFile:string, sourcesSha256:string, dpcppRoot:string, compilerSha256:string}} WindowsSdkSelection */

/** Verify this exact original SDK cohort, selected OS descriptor and official CUDA headers.
 * Build receipts are local provenance, not authentication of arbitrary third-party SDKs.
 * @param {string} sdkFile @param {string} descriptorFile @param {string} cuda @param {WindowsSdkSelection} expected */
function adapterSdkInputs(sdkFile, descriptorFile, cuda, expected) {
  if (![ sdkFile, descriptorFile, cuda ].every(resolvedPath)) { throw new Error("Windows adapters need absolute SDK/descriptor/CUDA inputs"); }
  checkBuild(hasExactBuildFields(expected, [ "sdkFile", "sdkSha256", "descriptorFile", "descriptorSha256", "sourcesFile", "sourcesSha256", "dpcppRoot", "compilerSha256" ]) &&
    expected.sdkFile === sdkFile && expected.descriptorFile === descriptorFile && resolvedPath(expected.sourcesFile) &&
    resolvedPath(expected.dpcppRoot) && [ expected.sdkSha256, expected.descriptorSha256, expected.sourcesSha256, expected.compilerSha256 ].every(isSha256),
  "Windows adapters differ from the selected SDK or descriptor");
  const { sourcesFile, sourcesSha256, dpcppRoot, descriptorSha256 } = expected, compiler = path.join(dpcppRoot, "bin/clang++");
  const { value: sdk, sha256: sdkSha256 } = readCanonicalBuildJson(sdkFile, 8 << 20, "Windows SDK receipt"),
    message = "Incomplete or stale original Windows SDK build receipt";
  if (sdkSha256 !== expected.sdkSha256 || !hasExactBuildFields(sdk, [ "version", "sourcesFile", "fingerprints", "headers", "recipe", "hostCompilerVersion",
    "artifacts", "binding", "buildOnly", "executed", "publicationQualified", "scope" ]) ||
      sdk.version !== 1 || !hasBuildScope(sdk, buildScopes.buildOnly) ||
      !Array.isArray(sdk.artifacts) || sdk.artifacts.length !== windowsStaticArtifacts.length ||
      typeof sdk.scope !== "string" || !sdk.scope || typeof sdk.hostCompilerVersion !== "string" || !sdk.hostCompilerVersion.trim() || sdk.sourcesFile !== sourcesFile ||
      sdk.fingerprints?.[sourcesFile] !== sourcesSha256 || sdk.fingerprints[descriptorFile] !== descriptorSha256 ||
      sdk.fingerprints[compiler] !== expected.compilerSha256) { throw new Error(message); }
  const descriptor = readCanonicalBuildJson(descriptorFile, 8 << 20, "Windows SDK descriptor");
  canonicalBuildFile(sourcesFile, "Prepared Windows sources");
  if (descriptor.sha256 !== descriptorSha256 || fileHash(sourcesFile) !== sourcesSha256) { throw new Error(message); }
  canonicalBuildDirectory(dpcppRoot, "Windows DPC++ SDK");
  canonicalBuildDirectory(path.join(dpcppRoot, "include"), "Windows DPC++ headers");
  // The staged compiler may be an alias to clang inside this same installation.
  if (!containsBuildPath(dpcppRoot, fs.realpathSync(compiler))) { throw new Error("Windows DPC++ compiler escaped its SDK"); }
  verifySourceInputs(sdk.recipe, windowsStaticSdkRecipe(), "Windows SDK producer");
  const source = verifyPreparedRoots(sourcesFile, path.dirname(sourcesFile), "windows"),
    roots = Object.fromEntries(Object.entries(source.prepared).map(([ name, value ]) => [ name, value.root ])),
    output = path.dirname(sdkFile), beforeFile = path.join(output, "before.json"),
    before = readCanonicalBuildJson(beforeFile, 8 << 20, "Windows SDK build plan"),
    plan = windowsStaticSdkPlan(roots, descriptor.value, dpcppRoot, cuda, output, recordedParallelJobs(before.value?.compile),
      intelHostCompiler(sdk.hostCompilerVersion)), { config, build } = plan,
    { files, headerRoots } = windowsStaticSdkFiles(plan, sourcesFile, descriptorFile, dpcppRoot, cuda),
    toolchain = path.join(output, "toolchain.cmake");
  if (!hasExactBuildFields(sdk.fingerprints, [ ...files, toolchain, plan.ruleOverride ]) ||
      sdk.fingerprints[toolchain] !== sha256Text(plan.toolchain) || sdk.fingerprints[plan.ruleOverride] !== sha256Text(plan.ruleOverrideText) ||
      !Array.isArray(sdk.headers) || sdk.headers.length !== headerRoots.length || headerRoots.some((root, index) =>
    !hasExactBuildFields(sdk.headers[index], [ "root", "files" ]) || sdk.headers[index].root !== root)) { throw new Error(message); }
  if (!isDeepStrictEqual(before.value, { sourcesFile, recipe: sdk.recipe, fingerprints: sdk.fingerprints, headers: sdk.headers,
    configure: plan.configure, compile: plan.compile })) { throw new Error("Windows SDK build plan is stale"); }
  const paths = new Map();
  for (const [ index, name ] of windowsStaticArtifacts.entries()) {
    const file = path.join(build, name), artifact = sdk.artifacts[index];
    checkBuild(hasExactBuildFields(artifact, [ "path", "sha256", "bytes" ]) && artifact.path === file && isStaticArchive(regularFile(file, "Windows SDK archive", true)) &&
      fs.statSync(file).size === artifact.bytes && fileHash(file) === artifact.sha256,
    "Windows SDK archive changed or duplicated: " + name);
    paths.set(path.basename(file), file);
  }
  verifyHashes(sdk.fingerprints, "Windows SDK input changed: ");
  for (const header of sdk.headers) { if (!isDeepStrictEqual(header.files, sdkSourceFiles(header.root))) { throw new Error("Windows SDK header tree changed"); } }
  const probe = sdk.binding, file = path.join(build, "native-opencl-binding-static.exe"),
    allowed = new Set(config.windowsSdk.allowedImports.map(name => name.toLowerCase()));
  checkBuild(hasExactBuildFields(probe, [ "path", "imports", "sha256" ]) && probe.path === file &&
    Array.isArray(probe.imports) && probe.imports.length && probe.imports.length <= allowed.size &&
    !probe.imports.some((/** @type {string} */ name, /** @type {number} */ i) => !allowed.has(name) || i && name <= probe.imports[i - 1]) &&
    fileHash(regularFile(file, "Windows OpenCL probe", true)) === probe.sha256,
  "Invalid Windows SDK binding proof");
  const bin = path.dirname(config.tools.llvmReadobj),
    tools = { llvmNm: config.tools.llvmNm, llvmObjcopy: path.join(bin, "llvm-objcopy"), llvmAr: path.join(bin, "llvm-ar") },
    inputs = { [sdkFile]: sdkSha256, [descriptorFile]: descriptorSha256,
      ...buildFileInputs([ config.tools.clangCl, config.tools.lldLink, config.tools.llvmReadobj, path.join(bin, "llvm-lib"), ...Object.values(tools) ]) };
  return { sdk, config, source, paths, tools, inputs, beforeFile, beforeSha256: before.sha256 };
}

function windowsAdapterRecipe() {
  return sourceInputs(repo, [], [ "scripts/prepare-native-windows-adapters.js", "scripts/prepare-native-sdk-sources.js",
    "scripts/build-native-windows-sdk.js", "scripts/build-native-windows-controller.js", "scripts/native-audit.js",
    "scripts/native-compiler-isolation.js", "scripts/native-cuda-adapter.js",
    "scripts/native-windows-dpcpp-component.js", "scripts/native-windows-application.js", "scripts/build-source-inputs.js", "scripts/build-environment.js",
    "tests/native/dpcpp-static/cuda-factory.cpp", "tests/native/dpcpp-static/level-zero-v2-factory.cpp",
    "tests/native/dpcpp-static/windows-runtime.cpp", "tests/native/dpcpp-static/static-windows.h",
    "runtime/system-driver.h", "runtime/windows-cuda-driver.h" ]);
}

/** The driver-only check exercises every thunk. The independent host link must also
 * pull SYCL, the static adapter registry and its transitive dependencies into one PE.
 * @param {import("./build-native-windows-controller").WindowsControllerConfig} config
 * @param {string} output @param {import("./native-windows-dpcpp-component").WindowsDpcppLinks} link
 * @param {boolean} runtime @param {(command:string,args:string[],label:string)=>string} [run] */
function windowsBindingProbe(config, output, link, runtime, run) {
  const sdk = config.windowsSdk, name = runtime ? "runtime" : "binding",
    executable = path.join(output, runtime ? "runtime.exe" : "driver-binding.exe"),
    response = path.join(output, name + "-link.rsp"), inspection = path.join(output, name + "-imports.log"),
    args = windowsResponseFile([ "/nologo", "/machine:x64", "/subsystem:console", "/entry:mainCRTStartup",
      "/opt:ref", "/opt:icf", "/incremental:no", "/out:" + executable,
      ...sdk.libraryRoots.map(root => "/libpath:" + root), path.join(output, name + ".obj"), ...link.objects,
      ...(runtime ? [ "/errorlimit:0", "/threads:2", "/nodefaultlib:sycl-devicelib-host.lib",
        ...link.wholeArchives.map(file => "/wholearchive:" + file), ...link.libraries ] : []),
      ...sdkLibraries(sdk) ]);
  // Warm admission replays the saved inspection and checks the exact linker response
  // without executing anything selected by a receipt.
  if (run) {
    fs.writeFileSync(response, args, { flag: "wx" });
    run(config.tools.lldLink, [ "@" + response ], name + "-link");
  }
  const sha256 = fileHash(regularFile(executable, "Windows binding probe", true));
  if (run) { run(config.tools.llvmReadobj, [ "--file-headers", "--coff-imports", executable ], name + "-imports"); }
  const text = readBuildText(regularFile(inspection, "Windows import inspection", true), 16 << 20);
  validatePeHeaders(text);
  const imports = parseImports(text), allowed = new Set(sdk.allowedImports.map(name => name.toLowerCase()));
  checkBuild(text.match(/^[ \t]*Import \{[ \t]*\r?$/gm)?.length === imports.length && text.match(/^[ \t]*Name:/gm)?.length === imports.length,
    "Malformed Windows binding import inspection");
  if (imports.some(name => !allowed.has(name))) { throw new Error("Windows " + name + " probe imports an unapproved DLL"); }
  const responseSha256 = verifyStableBuildBytes(response, Buffer.from(args), "Windows " + name + " link response"),
    inspectionSha256 = sha256Text(text);
  if (fileHash(executable) !== sha256 || fileHash(inspection) !== inspectionSha256) { throw new Error("Windows binding probe changed during inspection"); }
  return { proof: { path: executable, sha256, imports, inspectionSha256, executed: false },
    files: { [executable]: sha256, [inspection]: inspectionSha256, [response]: responseSha256 }};
}

/** @param {string} output @param {string} overlay @param {number} startedAt */
function windowsAdapterHeaders(output, overlay, startedAt) {
  const names = [ ...adapterKinds.map(kind => kind + "-factory"), "drivers", "driver-aliases", "binding", "runtime" ];
  return dependencyHashes(names.map(name => regularFile(path.join(output, name + ".d"), "Windows adapter dependency", true)),
    overlay, output, startedAt);
}

/** Build-only adaptation of the original static SDK, never driver discovery or execution. The caller enforces a host
 * memory cgroup; no compiler AST or GPU workload is required. Independent CUDA/V2 failures are collected, without
 * accepting a partial final receipt. @param {string} sdkFile @param {string} descriptorFile @param {string} cuda
 * @param {string} output @param {NodeJS.ProcessEnv} environment @param {WindowsSdkSelection} expected */
function prepareWindowsAdapters(sdkFile, descriptorFile, cuda, output, environment, expected) {
  if (process.platform !== "linux" || environment["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Windows adapter preparation requires Linux and MOM_AOT_BUILD_ONLY=1"); }
  const before = adapterSdkInputs(sdkFile, descriptorFile, cuda, expected), config = { ...before.config }; delete config.application;
  if (!path.isAbsolute(output) || /[\r\n\0]/.test(output) || fs.existsSync(output)) { throw new Error("Select a new absolute Windows adapter output"); }
  const target = path.join(fs.realpathSync(path.dirname(output)), path.basename(output));
  for (const root of [ path.dirname(sdkFile), cuda, expected.dpcppRoot, ...Object.values(before.source.prepared).map((/** @type {{root: string}} */ value) => value.root) ]) {
    if (containsBuildPath(fs.realpathSync(root), target)) { throw new Error("Windows adapter output overlaps source or SDK inputs"); }
  }
  const env = sdkSourceEnvironment(windowsToolEnvironment(environment)), startedAt = Date.now(), bin = path.dirname(config.tools.llvmReadobj);
  const { tools, inputs } = before;
  const urHeaders = path.join(before.source.prepared.dpcpp.root, "unified-runtime/include");
  const recipe = windowsAdapterRecipe();
  fs.mkdirSync(output);
  function run(/** @type {string} */ command, /** @type {string[]} */ args, /** @type {string} */ label) {
    fs.writeFileSync(path.join(output, label + ".command.json"), JSON.stringify({ command, args }) + "\n",
      { flag: "wx" });
    const result = spawnSync(command, args, { cwd: repo, env, encoding: "utf8", timeout: 120000, maxBuffer: 16 << 20 });
    fs.writeFileSync(path.join(output, label + ".log"), (result.stdout || "") + (result.stderr || ""), { flag: "wx" });
    checkCommand(result, "Windows adapter stage failed: " + label);
    return result.stdout;
  }
  const adapters = [], failures = [];
  for (const kind of adapterKinds) {
    try {
      const factory = "mom_ur_" + kind.replaceAll("-", "_") + "_factory", bridge = path.join(output, kind + "-factory.obj"), dep = path.join(output, kind + "-factory.d");
      const command = compileCommand(config, path.join(repo, "tests/native/dpcpp-static/" + kind + "-factory.cpp"), bridge, dep, false);
      command.args.push("-I", urHeaders); run(command.command, command.args, kind + "-compile");
      const archive = before.paths.get(kind === "cuda" ? "ur_adapter_cuda.lib" : "ur_adapter_level_zero_v2.lib"), merged = path.join(output, kind + ".lib");
      if (!archive) { throw new Error("Original adapter missing"); }
      run(path.join(bin, "llvm-lib"), [ "/nologo", "/out:" + merged, archive, bridge ], kind + "-archive");
      const definitions = adapterDefinitions(run(tools.llvmNm, [ "-P", "-g", "--defined-only", merged ], kind + "-definitions"));
      if (!definitions.has(factory) || definitions.size < 100) { throw new Error("Incomplete Windows adapter factory closure"); }
      const alternatives = rewriteCoffDirectives(run(config.tools.llvmReadobj, [ "--coff-directives", merged ], kind + "-directives"), new Map()).alternates;
      const shared = coffExternalFallbacks(definitions, alternatives);
      const isolated = isolateCoffCompilerArchives({ archives: [ merged ], tools, output: path.join(output, kind + "-isolated"), prefix: "mom_ur_" + kind.replaceAll("-", "_") + "_private_",
        entryPoints: [ factory ], privateSymbols: [ ...definitions ].filter(name => name !== factory && !shared.has(name)) });
      const isolation = path.join(output, kind + "-isolated/result.json");
      adapters.push({ kind, factory, isolation, isolationSha256: verifyStableBuildJson(isolation, isolated, "Windows adapter isolation"),
        archive: isolated.transformed[0]?.output, sha256: isolated.transformed[0]?.sha256 });
    } catch (error) { failures.push(kind + ": " + (error instanceof Error ? error.message : "Windows adapter preparation failed")); }
  }
  fs.writeFileSync(path.join(output, "adapters.json"), JSON.stringify({ adapters, failures }, null, 2) + "\n", { flag: "wx" });
  if (failures.length) { throw new Error(failures.join("\n")); }
  const archive = adapters.find(value => value.kind === "cuda")?.archive;
  if (!archive) { throw new Error("Missing isolated CUDA adapter"); }
  const { names, pointers } = windowsDriverRequirements(run(tools.llvmNm, [ "-P", "--undefined-only", archive ], "driver-imports"));
  if (names.length < 20 || names.length > 512 || !names.includes("cuInit") || !names.includes("nvmlErrorString")) { throw new Error("Incomplete original CUDA driver imports"); }
  const source = path.join(output, "drivers.cpp"), object = path.join(output, "drivers.obj"), dep = path.join(output, "drivers.d");
  fs.writeFileSync(source, windowsDriverBindings(names, "cuda"), { flag: "wx" });
  const command = compileCommand(config, source, object, dep, false); command.args.push("-I", path.join(cuda, "include"), "-I", repo);
  run(command.command, command.args, "driver-compile");
  const aliases = windowsTypedDriverAliases(run(tools.llvmNm, [ "-P", "--defined-only", object ], "driver-symbols"), names, "cuda");
  // Keep linker aliases in an explicit object, not an archive-only member that could be
  // skipped before resolving a direct CUDA call. Both objects enter the final application.
  const aliasSource = path.join(output, "driver-aliases.c"), aliasObject = path.join(output, "driver-aliases.obj"), aliasDep = path.join(output, "driver-aliases.d");
  fs.writeFileSync(aliasSource, aliases.map(alias => "#pragma comment(linker, " + JSON.stringify(alias) + ")").join("\n") + "\n", { flag: "wx" });
  const aliasCommand = compileCommand(config, aliasSource, aliasObject, aliasDep, true); run(aliasCommand.command, aliasCommand.args, "driver-alias-compile");
  // Link every generated direct/import spelling. The probe compares addresses only: it
  // never calls a driver, and its PE imports must stay ordinary OS libraries.
  const bindingSource = path.join(output, "binding.cpp"), bindingObject = path.join(output, "binding.obj"), bindingDep = path.join(output, "binding.d");
  fs.writeFileSync(bindingSource, [ "#define NVML_STATIC_IMPORT", "#include <cuda.h>", "#include <nvml.h>", "#include <cstdio>",
    ...names.map(name => `extern "C" decltype(&::${name}) __imp_${name};`), "int main() {",
    ...names.map(name => `if (&::${name} != __imp_${name}) return 86;`), 'std::puts("All direct/import NVIDIA driver bindings match without loading a driver"); return 0; }', "" ].join("\n"), { flag: "wx" });
  const bindingCommand = compileCommand(config, bindingSource, bindingObject, bindingDep, false); bindingCommand.args.push("-I", path.join(cuda, "include"));
  run(bindingCommand.command, bindingCommand.args, "binding-compile");
  const driver = { objects: [ object, aliasObject ].map(path => ({ path, sha256: fileHash(path) })), names, pointers, aliases };
  const link = windowsRuntimeLinks(before.sdk.artifacts, adapters, driver.objects);
  const binding = windowsBindingProbe(config, output, link, false, run);
  const runtimeCommand = compileCommand(config, path.join(repo, "tests/native/dpcpp-static/windows-runtime.cpp"),
    path.join(output, "runtime.obj"), path.join(output, "runtime.d"), false);
  runtimeCommand.args.push("-DNOMINMAX", "/FI" + path.join(repo, "tests/native/dpcpp-static/static-windows.h"),
    "-I", path.join(expected.dpcppRoot, "include"));
  run(runtimeCommand.command, runtimeCommand.args, "runtime-compile");
  const runtimeBinding = windowsBindingProbe(config, output, link, true, run);
  const headers = windowsAdapterHeaders(output, config.windowsSdk.overlay, startedAt);
  adapterSdkInputs(sdkFile, descriptorFile, cuda, expected); verifySourceInputs(recipe, windowsAdapterRecipe(), "Windows adapter recipe");
  verifyHashes(inputs, "Windows adapter input changed: ");
  verifyHashes({ ...binding.files, ...runtimeBinding.files }, "Windows binding evidence changed: ");
  for (const row of driver.objects) { if (fileHash(row.path) !== row.sha256) { throw new Error("Windows driver binding object changed"); } }
  for (const adapter of adapters) {
    if (!adapter.archive || fileHash(adapter.archive) !== adapter.sha256 ||
        fileHash(adapter.isolation) !== adapter.isolationSha256) { throw new Error("Isolated Windows adapter changed"); }
  }
  const receipt = { version: 1, sdkFile, descriptorFile, inputs, recipe, adapters, headers, driver, link,
    binding: binding.proof, runtimeBinding: runtimeBinding.proof,
    ...buildScopes.buildOnly,
    scope: "Original isolated Windows CUDA/L0v2 adapters and SDK-typed lazy CUDA/NVML thunks. No GPU/runtime/performance or complete release qualification." };
  fs.writeFileSync(path.join(output, "result.json"), JSON.stringify(receipt, null, 2) + "\n", { flag: "wx" });
  console.log("[native-sdk] Prepared original Windows adapters and " + names.length + " typed driver entries; not executed.");
  return receipt;
}

runPositionalCli(require.main === module, 3, "Usage: prepare-native-windows-adapters.js SDK-selection-JSON /CUDA /new-output",
  "Windows adapter preparation failed",
  (selection, cuda, output) => {
    const expected = JSON.parse(selection);
    prepareWindowsAdapters(expected.sdkFile, expected.descriptorFile, cuda, output, process.env, expected);
  });

module.exports = { adapterDefinitions, windowsDriverRequirements, windowsRuntimeLinks, adapterSdkInputs, windowsAdapterRecipe,
  windowsBindingProbe, windowsAdapterHeaders, prepareWindowsAdapters };
