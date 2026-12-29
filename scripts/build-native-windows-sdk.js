"use strict";

// Original static Windows SYCL/UR SDK production. The controller's explicit Windows build
// descriptor supplies the same tools and OS headers; no audit-cache paths or installed DLLs.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"), { isDeepStrictEqual } = require("node:util");
const { validateWindowsControllerConfig, windowsToolEnvironment, windowsIntelRuleOverride, vfsFiles,
  sdkLibraries, parseImports } = require("./build-native-windows-controller");
const { verifyPreparedRoots, sdkSourceFiles, sdkSourceEnvironment } = require("./prepare-native-sdk-sources");
const { buildScopes, commandSucceeded, checkCommand, runPositionalCli, checkBuild, containsBuildPath, fileHash,
  sourceInputs, verifySourceInputs, readBuildJson, nativeBuildJobs, validJobs, hasControlChar, spawnLoggedPhase,
  verifyHashes, cmakeDefinitions } = require("./build-source-inputs");
const { pins } = require("./native-dpcpp-pins"), { isStaticArchive } = require("./native-audit");
const repo = path.resolve(__dirname, "..");
const windowsStaticArtifacts = Object.freeze([ "mom-sycl-static.lib",
  ...[ "ur_loader", "ur_common", "ur_adapter_cuda", "ur_adapter_level_zero", "ur_adapter_level_zero_v2", "ur_adapter_opencl",
    "ze_loader", "level_zero_utils", "umf", "umf_ba", "umf_coarse", "umf_utils", "hwloc" ].map(name => "lib/" + name + ".lib"),
  "opencl-icd-loader/OpenCL.lib" ]);

/** @param {string} version */
function intelHostCompiler(version) { return /Intel\(R\) oneAPI DPC\+\+\/C\+\+ Compiler/.test(version); }

/** Reconstruct the exact input set on admission, including case-sensitive OS import paths.
 * @param {ReturnType<typeof windowsStaticSdkPlan>} plan @param {string} sourcesFile
 * @param {string} descriptorFile @param {string} sdk @param {string} cuda */
function windowsStaticSdkFiles(plan, sourcesFile, descriptorFile, sdk, cuda) {
  const { tools, windowsSdk } = plan.config, virtual = vfsFiles(windowsSdk.overlay),
    libraries = windowsSdk.libraryRoots.flatMap(root => fs.readdirSync(root).map(entry => path.join(root, entry)));
  const aliases = [ "kernel32", "user32", "gdi32", "winspool", "shell32", "ole32", "oleaut32", "uuid", "comdlg32", "advapi32", "dbghelp", "cfgmgr32", "runtimeobject" ].map(base => {
    const name = base + ".lib", file = libraries.find(file => path.basename(file).toLowerCase() === name);
    if (!file) { throw new Error("Missing Windows OS SDK import: " + name); }
    return { name, file };
  });
  const files = [ sourcesFile, descriptorFile, ...Object.values(plan.compilerTools), tools.llvmReadobj, windowsSdk.overlay,
    path.join(sdk, "bin/clang++"), ...virtual.values(), ...sdkLibraries(windowsSdk), ...aliases.map(row => row.file) ];
  return { files: [ ...new Set(files) ], aliases,
    headerRoots: [ path.join(sdk, "include"), path.join(cuda, "include"), tools.clangResourceInclude ]};
}

/** Literal cross-toolchain paths must not become CMake lists, interpolation or extra flags.
 * @param {unknown} value @returns {value is string} */
const literal = value => typeof value === "string" && path.isAbsolute(value) && !/[;"$\\]/.test(value) &&
  !hasControlChar(value);

/** @param {string} value */
const cmake = value => { if (value.includes("]==]")) { throw new Error("Invalid CMake literal"); } return "[==[" + value + "]==]"; };

/** Admission uses the producer's current recipe, never a receipt-selected subset. */
function windowsStaticSdkRecipe() {
  return sourceInputs(repo, [], [ "scripts/build-native-windows-sdk.js", "scripts/prepare-native-sdk-sources.js",
    "scripts/build-native-windows-controller.js", "scripts/build-environment.js", "scripts/build-source-inputs.js",
    "scripts/native-audit.js", "scripts/native-dpcpp-pins.js", "scripts/native-compiler-isolation.js",
    "tests/native/dpcpp-static/CMakeLists.txt", "tests/native/dpcpp-static/static-windows.h",
    "tests/reference/native-opencl-binding.cpp", "runtime/windows-opencl-driver.h" ]);
}

/** One deterministic original-source recipe, without executing CMake or inspecting a GPU.
 * Linux is the cross-build host; the resulting SDK and binding probe are Windows COFF/PE.
 * @param {Record<string, string>} roots @param {unknown} descriptor @param {string} sdk
 * @param {string} cuda @param {string} output @param {number} jobs @param {boolean} [intelHost] */
function windowsStaticSdkPlan(roots, descriptor, sdk, cuda, output, jobs, intelHost = false) {
  const config = validateWindowsControllerConfig(descriptor), { tools, windowsSdk } = config;
  checkBuild([ sdk, cuda, output, ...Object.values(roots), tools.clangCl, tools.lldLink, tools.clangResourceInclude,
    windowsSdk.overlay, windowsSdk.sourceRoot, ...windowsSdk.includeRoots,
    ...windowsSdk.libraryRoots ].every(literal) && validJobs(jobs) && typeof intelHost === "boolean",
  "Windows SDK build needs literal absolute roots and jobs in 1..16");
  // Intel's compiler need not share a directory with the explicitly selected LLVM utilities.
  const bin = path.dirname(tools.llvmReadobj), build = path.join(output, "build"), aliases = path.join(output, "sdk-aliases");
  const compilerTools = { CMAKE_C_COMPILER: tools.clangCl, CMAKE_CXX_COMPILER: tools.clangCl, CMAKE_LINKER: tools.lldLink,
    CMAKE_RC_COMPILER: path.join(bin, "llvm-rc"), ...(!intelHost ? { CMAKE_MT: path.join(bin, "llvm-mt") } : {}),
    CMAKE_AR: path.join(bin, "llvm-lib"), CMAKE_RANLIB: path.join(bin, "llvm-ranlib") };
  const links = "/machine:x64 /INCREMENTAL:NO " + [ aliases, ...windowsSdk.libraryRoots ].map(root => '/libpath:"' + root + '"').join(" ");
  const ruleOverride = path.join(output, "intel-link-rules.cmake"), ruleOverrideText = windowsIntelRuleOverride(links, sdkLibraries(windowsSdk));
  const flags = [ "-nostdinc", "-I" + tools.clangResourceInclude, "-I" + path.join(cuda, "include"), "--target=x86_64-pc-windows-msvc", "/MT", "/O2", "/Gy", "/Gw",
    "-Xclang", "-ivfsoverlay", "-Xclang", windowsSdk.overlay, ...windowsSdk.includeRoots.map(root => "-I" + root) ].map(flag => '"' + flag + '"').join(" ");
  const toolchain = [ "set(CMAKE_SYSTEM_NAME Windows)", "set(CMAKE_SYSTEM_PROCESSOR AMD64)", "set(CMAKE_SYSTEM_VERSION 10.0)",
    "set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)", "set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)",
    ...Object.entries(compilerTools).map(([ name, file ]) => `set(${name} ${cmake(file)})`),
    ...[ "C", "CXX" ].map(language => `set(CMAKE_USER_MAKE_RULES_OVERRIDE_${language} ${cmake(ruleOverride)})`),
    `set(CMAKE_C_FLAGS_INIT ${cmake(flags)})`, `set(CMAKE_CXX_FLAGS_INIT ${cmake(flags + " /EHsc /std:c++17")})`,
    `set(CMAKE_FIND_ROOT_PATH ${cmake(windowsSdk.sourceRoot)})`, ...[ "LIBRARY", "INCLUDE", "PACKAGE" ].map(name => `set(CMAKE_FIND_ROOT_PATH_MODE_${name} ONLY)`),
    "set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)", "" ].join("\n");
  const definitions = { CMAKE_TOOLCHAIN_FILE: path.join(output, "toolchain.cmake"), CMAKE_BUILD_TYPE: "Release", CMAKE_EXPORT_COMPILE_COMMANDS: "ON",
    CMAKE_EXE_LINKER_FLAGS: links,
    MOM_DPCPP_SOURCE: roots["dpcpp"], MOM_DPCPP_EMHASH: roots["emhash"], MOM_DPCPP_UMF: roots["umf"], MOM_SOURCE_REPO: repo, MOM_DPCPP_SDK: sdk,
    MOM_DPCPP_LEVEL_ZERO_SOURCE: roots["levelZero"], MOM_DPCPP_COMPUTE_HEADERS: roots["computeHeaders"], MOM_DPCPP_CUDA_SDK: cuda, MOM_DPCPP_HWLOC: roots["hwloc"],
    MOM_DPCPP_OPENCL_SOURCE: roots["openclLoader"], MOM_DPCPP_OPENCL_HEADERS: roots["openclHeaders"],
    CMAKE_HAVE_LIBC_PTHREAD: "FALSE", CMAKE_HAVE_PTHREADS_CREATE: "FALSE", CMAKE_HAVE_PTHREAD_CREATE: "FALSE", THREADS_HAVE_PTHREAD_ARG: "FALSE" };
  const targets = [ "mom-static-dpcpp-libs", "ur_adapter_cuda", "ur_adapter_level_zero", "ur_adapter_level_zero_v2", "ur_adapter_opencl", "ze_loader", "umf", "umf_ba", "umf_coarse", "umf_utils", "hwloc" ];
  return { config, compilerTools, toolchain, ruleOverride, ruleOverrideText, build, aliases, definitions, targets,
    artifacts: windowsStaticArtifacts, configure: [ "-S", path.join(repo, "tests/native/dpcpp-static"), "-B", build, "-G", "Ninja", ...cmakeDefinitions(definitions) ],
    compile: [ "--build", build, "--parallel", String(jobs), "--target", ...targets, "--", "-k", "0" ]};
}

/** Build raw original archives with source/SDK/recipe checks on both sides. COFF factory namespace isolation
 * remains a separate recorded input. No compiler installation, VM startup, GPU discovery or
 * execution is performed. @param {string} sourcesFile @param {string} descriptorFile @param {string} sdk
 * @param {string} cuda @param {string} output @param {NodeJS.ProcessEnv} [environment] */
function buildWindowsStaticSdk(sourcesFile, descriptorFile, sdk, cuda, output, environment = process.env) {
  if (process.platform !== "linux" || environment["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Windows SDK cross-build requires Linux and MOM_AOT_BUILD_ONLY=1"); }
  const selected = verifyPreparedRoots(sourcesFile, path.dirname(sourcesFile), "windows"),
    roots = Object.fromEntries(Object.entries(selected.prepared).map(([ name, value ]) => [ name, value.root ]));
  const descriptor = validateWindowsControllerConfig(readBuildJson(descriptorFile)), env = sdkSourceEnvironment(windowsToolEnvironment(environment));
  const hostCompilerSha256 = fileHash(descriptor.tools.clangCl);
  const hostVersion = spawnSync(descriptor.tools.clangCl, [ "--version" ], { env, encoding: "utf8", timeout: 30000, maxBuffer: 1 << 20 });
  if (!commandSucceeded(hostVersion) || fileHash(descriptor.tools.clangCl) !== hostCompilerSha256) {
    throw new Error("Windows SDK host compiler identity query failed or changed", { cause: hostVersion.error });
  }
  // Intel's direct-LLD rules never invoke the manifest wrapper. Do not require an unused
  // llvm-mt binary in the thin utilities cohort; preserve Clang's original platform rules.
  const intelHost = intelHostCompiler(hostVersion.stdout + hostVersion.stderr);
  const plan = windowsStaticSdkPlan(roots, descriptor, sdk, cuda, output, nativeBuildJobs(environment), intelHost);
  const { config } = plan;
  if (fs.existsSync(output) || !fs.statSync(path.dirname(output), { throwIfNoEntry: false })?.isDirectory()) { throw new Error("Select a new Windows SDK build output"); }
  const target = path.join(fs.realpathSync(path.dirname(output)), path.basename(output));
  for (const input of [ ...Object.values(roots), sdk, cuda, config.windowsSdk.sourceRoot, path.dirname(sourcesFile) ]) {
    if (containsBuildPath(fs.realpathSync(input), target)) { throw new Error("Windows SDK output overlaps a selected source or SDK"); }
  }
  const recipe = windowsStaticSdkRecipe(), { files, aliases, headerRoots } = windowsStaticSdkFiles(plan, sourcesFile, descriptorFile, sdk, cuda);
  const headers = headerRoots.map(root => ({ root, files: sdkSourceFiles(root) }));
  const fingerprints = Object.fromEntries(files.map(file => [ file, fileHash(file) ]));
  if (fingerprints[descriptor.tools.clangCl] !== hostCompilerSha256) { throw new Error("Windows SDK host compiler changed after its identity query"); }
  fs.mkdirSync(output); fs.mkdirSync(plan.aliases);
  /** Logs stream to disk; ordinary Ninja errors do not stop independent jobs. A failed stage
   * never issues a compiled receipt or triggers an automatic execution/retry.
   * @param {string} command @param {string[]} args @param {string} name */
  function run(command, args, name) {
    const result = spawnLoggedPhase(path.join(output, name + ".log"), command, args, repo, env, 1800000);
    checkCommand(result, "Windows SDK stage failed; inspect " + name + ".log");
  }
  // Match the Windows OS SDK's case-insensitive import-library names on a Linux host.
  for (const { name, file } of aliases) { fs.symlinkSync(file, path.join(plan.aliases, name)); }
  const probe = spawnSync(path.join(sdk, "bin/clang++"), [ "--version" ], { env, encoding: "utf8", timeout: 30000, maxBuffer: 1 << 20 });
  // Match the existing Windows producer's source ABI and fingerprint all selected tool/header
  // bytes. A local source-built SDK need not impersonate a downloaded archive receipt.
  if (!commandSucceeded(probe) || !probe.stdout.includes(`clang version 23.0.0git (https://github.com/intel/llvm ${pins.source})`)) { throw new Error("DPC++ compiler identity query failed"); }
  fs.writeFileSync(path.join(output, "toolchain.cmake"), plan.toolchain, { flag: "wx" });
  fs.writeFileSync(plan.ruleOverride, plan.ruleOverrideText, { flag: "wx" });
  for (const file of [ path.join(output, "toolchain.cmake"), plan.ruleOverride ]) {
    fingerprints[file] = fileHash(file);
  }
  fs.writeFileSync(path.join(output, "before.json"), JSON.stringify({ sourcesFile, recipe, fingerprints, headers, configure: plan.configure, compile: plan.compile }, null, 2) + "\n", { flag: "wx" });
  run("cmake", plan.configure, "configure"); run("cmake", plan.compile, "build");
  verifyPreparedRoots(sourcesFile, path.dirname(sourcesFile), "windows");
  verifySourceInputs(recipe, windowsStaticSdkRecipe(), "Windows SDK build recipe");
  verifyHashes(fingerprints, "Windows SDK input changed: ");
  for (const header of headers) { if (!isDeepStrictEqual(header.files, sdkSourceFiles(header.root))) { throw new Error("Windows SDK headers changed: " + header.root); } }
  const artifacts = plan.artifacts.map(name => { const file = path.join(plan.build, name); if (!isStaticArchive(file)) { throw new Error("Windows SDK output is not an archive: " + name); } return { path: file, sha256: fileHash(file), bytes: fs.statSync(file).size }; });
  const binding = path.join(plan.build, "native-opencl-binding-static.exe"), inspection = spawnSync(config.tools.llvmReadobj, [ "--coff-imports", binding ], { env, encoding: "utf8", timeout: 30000, maxBuffer: 1 << 20 });
  if (!commandSucceeded(inspection)) { throw new Error("Windows SDK binding probe import audit failed"); }
  const importsFound = parseImports(inspection.stdout);
  if (importsFound.some(name => !config.windowsSdk.allowedImports.map(value => value.toLowerCase()).includes(name))) { throw new Error("Windows SDK binding probe imports an unapproved DLL"); }
  const result = { version: 1, sourcesFile, fingerprints, headers, recipe, hostCompilerVersion: hostVersion.stdout + hostVersion.stderr,
    artifacts, binding: { path: binding, sha256: fileHash(binding), imports: importsFound },
    ...buildScopes.buildOnly,
    scope: "Original static Windows SYCL/UR, all adapters and memory/driver loaders. Raw SDK archives only; factory isolation, runtime and release gates are separate." };
  fs.writeFileSync(path.join(output, "result.json"), JSON.stringify(result, null, 2) + "\n", { flag: "wx" });
  console.log("[native-sdk] Built original Windows static archives; not executed or publication-qualified.");
  return result;
}

runPositionalCli(require.main === module, 5, "Usage: build-native-windows-sdk.js /sources.json /windows-sdk.json /DPC++ /CUDA /new-output",
  "Windows SDK build failed", (sources, config, sdk, cuda, output) => buildWindowsStaticSdk(sources, config, sdk, cuda, output));

module.exports = { windowsStaticArtifacts, windowsStaticSdkRecipe, windowsStaticSdkPlan, windowsStaticSdkFiles, intelHostCompiler, buildWindowsStaticSdk };
