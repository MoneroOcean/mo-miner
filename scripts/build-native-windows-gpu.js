"use strict";

// Compile the original GPU sources for a Windows static application. Each combined object
// supplies both its device image and its retained host half; never recompile that half with
// a different compiler-generated specialization prefix. This builder does not execute GPUs.
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { commandSucceeded, checkCommand, runPositionalCli, checkBuild, hasExactBuildFields, fileHash, nativeSourceInputs,
  verifySourceInputs, buildFileInputs, readBuildJsonSnapshot, containedPath, hashesMatch, writeJsonExclusive,
  gypConditions, boundedArray, isRecord, readAtMost } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { syclSources, gpuProfile, dpcppGpuFlags, dpcppCudaPtxFlags, dpcppUniquePrefixFlags, dpcppSourceFlags, portableOpenclTranslatorFlags,
  pearlhashV4Source, dpcppV4Sources, dpcppSm120aArgs,
  nativeIncludeRoots, writeAdaptiveCppUmbrella, adaptiveCppSourceFlags, intelCompileHelpers, gpuGeneratedInputs, syclTarget } = require("./native-gpu-build");
const { admitSyclSource } = require("./native-sycl-inputs");
const { elfRangeHash: fileRangeHash } = require("./native-pe-audit");
const { deviceLinkArgs } = require("./build-native-gpu");
const { dependencyHashes, absolutePath, vfsFiles, resolveWindowsDependencyPaths } = require("./build-native-windows-controller");
/** @typedef {{number: number, bytes: number, virtualSize: number, characteristics: number, sha256: string}} CoffSectionPayload */
const { gpuTable, isolateCoffObjects, coffSectionPayloads } =
  /** @type {typeof import("./native-compiler-isolation") & {coffSectionPayloads: (file: string) => CoffSectionPayload[]}} */ (
    require("./native-compiler-isolation"));
const { pins } = require("./native-dpcpp-pins");
const { releaseBuildEnvironment } = require("./build-environment");
const { validateDirectory } = require("./check-portable-opencl");
const { cudaHeaderInputs } = require("./native-jit-headers");
const { buildJobs, compileNativeObjects, objectFailure, sourceCompileTimeout } = require("./native-object-cache");
const repo = path.resolve(__dirname, ".."), target = "--target=x86_64-pc-windows-msvc";
const toolKeys = [ "clang", "clangC", "llvmNm", "llvmReadobj", "llvmObjcopy" ];

/** CI transport is not a compiler input. Remove it from the actual child environment too, so moving a receipt/output
 * directory cannot invalidate every unchanged GPU object. @param {NodeJS.ProcessEnv} environment */
function windowsGpuBuildEnvironment(environment) {
  const env = releaseBuildEnvironment(environment);
  for (const key of Object.keys(env)) {
    if (/^(?:GITHUB_|RUNNER_)/i.test(key) || /^MOM_NATIVE_WINDOWS_GPU_DIR$/i.test(key)) { delete env[key]; }
  }
  return env;
}

/** @typedef {{version: 1, profile: string, tools: {clang: string, clangC: string, llvmNm: string, llvmReadobj: string, llvmObjcopy: string}, includeRoots: string[], overlay: string, compilerRoot?: string, cuda?: {sdk: string, nvrtcInclude?: string, headers?: string, images?: string}, acpp?: {source: string, generatedInclude: string, plugin: string, git?: string}}} Config */
/** @typedef {{status: number | null, error?: Error | undefined, signal: NodeJS.Signals | null, stdout: string}} QueryResult */
/** @typedef {(command: string, args: string[], options: import("node:child_process").SpawnSyncOptionsWithStringEncoding) => QueryResult} CompilerQuery */

/** Reject unsupported policy before creating output or looking up tools. SDK paths are
 * explicit trusted build inputs, not an arbitrary list of compiler flags. @param {unknown} value */
function validateWindowsGpuConfig(value) {
  const config = /** @type {Config} */ (value);
  if (!config || typeof config !== "object" || config.version !== 1 ||
      Object.keys(config).some(key => ![ "version", "profile", "tools", "includeRoots", "overlay", "compilerRoot", "cuda", "acpp" ].includes(key)) ||
      ![ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ].includes(config.profile)) { throw new Error("Invalid Windows GPU descriptor/profile"); }
  if (!config.tools || !hasExactBuildFields(config.tools, toolKeys) ||
      Object.values(config.tools).some(file => !absolutePath(file))) { throw new Error("Windows GPU descriptor needs five absolute tool paths"); }
  if (!absolutePath(config.overlay) || !Array.isArray(config.includeRoots) || !config.includeRoots.length || config.includeRoots.length > 32 ||
      config.includeRoots.some(file => !absolutePath(file)) || new Set(config.includeRoots).size !== config.includeRoots.length) { throw new Error("Invalid Windows GPU include roots/overlay"); }
  ensure(config.compilerRoot === undefined || (config.profile === "oneapi" && absolutePath(config.compilerRoot)),
    "Windows Intel compilerRoot is valid only as an absolute oneAPI compiler root");
  if (config.profile === "dpcpp" || config.profile === "acpp-cuda") {
    if (!config.cuda || (!hasExactBuildFields(config.cuda, [ "headers", "nvrtcInclude", "sdk" ]) && !hasExactBuildFields(config.cuda, [ "images", "sdk" ])) || Object.values(config.cuda).some(file => !absolutePath(file))) { throw new Error("Windows DPC++ needs explicit CUDA SDK and image bundle or NVRTC headers"); }
  } else if (config.cuda !== undefined) { throw new Error("CUDA inputs are not valid for this Windows GPU profile"); }
  if (config.profile.startsWith("acpp-")) {
    const keys = [ "generatedInclude", "plugin", "source" ];
    if (!config.acpp || (!hasExactBuildFields(config.acpp, keys) && !hasExactBuildFields(config.acpp, [ ...keys, "git" ])) ||
        Object.values(config.acpp).some(file => !absolutePath(file))) { throw new Error("Windows AdaptiveCpp needs explicit source, generatedInclude and plugin paths"); }
  } else if (config.acpp !== undefined) { throw new Error("AdaptiveCpp inputs are not valid for this Windows GPU profile"); }
  return config;
}

/** Return the canonical selected path after verifying its target stays under compilerRoot.
 * Keep a driver-reported link name intact: Clang-compatible tools may select behavior by argv[0].
 * @param {string} root @param {string} file @param {string} label @param {boolean} [executable] */
function intelRootFile(root, file, label, executable = true) {
  if (!absolutePath(file)) { throw new Error("Windows oneAPI " + label + " is not an absolute path"); }
  const selected = path.resolve(file), stat = fs.statSync(selected, { throwIfNoEntry: false }), real = fs.realpathSync(selected);
  if (!stat?.isFile() || !containedPath(root, selected) || !containedPath(root, real)) { throw new Error("Windows oneAPI " + label + " is not a file under compilerRoot: " + file); }
  if (executable) {
    if (process.platform === "win32" ? path.extname(selected).toLowerCase() !== ".exe" : false) {
      throw new Error("Windows oneAPI " + label + " is not an executable .exe: " + file);
    }
    try { fs.accessSync(selected, fs.constants.X_OK); } catch { throw new Error("Windows oneAPI " + label + " is not executable: " + file); }
  }
  return selected;
}

function intelRootDirectory(/** @type {string} */ root, /** @type {string} */ directory, /** @type {string} */ label) {
  if (!absolutePath(directory)) { throw new Error("Windows oneAPI " + label + " is not an absolute path"); }
  const stat = fs.statSync(directory, { throwIfNoEntry: false }), real = fs.realpathSync(directory);
  if (!stat?.isDirectory() || !containedPath(root, real)) { throw new Error("Windows oneAPI " + label + " is not a directory under compilerRoot: " + directory); }
  return real;
}

/** Intel's `icpx --version` uses the short `Compiler 2026.2.0` spelling while the shared Windows toolchain verifier
 * accepts Intel's `Compiler ... Version 2026.2.0` spelling. Normalize only that pinned vendor prefix and reuse the
 * shared 2026.2 identity gate. @param {string} text @param {string} label */
function intel2026Identity(text, label) {
  const { verifyIntelCompilerIdentity } = require("./build-native-windows-hiprtc-sdk");
  const normalized = typeof text === "string" ? text.replace(
    /(^|\r?\n)(Intel\(R\) oneAPI DPC\+\+\/C\+\+ Compiler)\s+(?=2026\.2(?:\.\d+)?(?:\s|\(|$))/,
    "$1$2 for applications running on Intel(R) 64, Version ") : "";
  try { return verifyIntelCompilerIdentity(normalized); } catch (error) { throw new Error("Windows oneAPI " + label + " must be Intel 2026.2", { cause: error }); }
}

/** Query a compiler executable with bounded UTF-8 capture.
 * @param {CompilerQuery} spawn @param {NodeJS.ProcessEnv} env @param {string} prefix */
function makeCompilerQuery(spawn, env, prefix) {
  /** @param {string} command @param {string[]} args @param {string} label */
  return (command, args, label) => {
    const result = spawn(command, args, { encoding: "utf8", timeout: 10000, maxBuffer: 1 << 20, env });
    if (!commandSucceeded(result) || typeof result.stdout !== "string" || result.stdout.length > (1 << 20)) {
      throw new Error(prefix + " " + label + " query failed", { cause: result.error });
    }
    return result.stdout.trim();
  };
}

/** Resolve and pin the closed Intel frontend's entire required helper set through public driver
 * queries. The descriptor must name the queried resource include first; flags are not rewritten.
 * @param {Config} config @param {NodeJS.ProcessEnv} environment @param {CompilerQuery} [spawn] */
function resolveOneapiCompiler(config, environment, spawn = spawnSync) {
  ensure(config.profile === "oneapi" && config.compilerRoot, "Select an explicit oneAPI compilerRoot");
  const requestedRoot = path.resolve(config.compilerRoot), rootStat = fs.statSync(requestedRoot, { throwIfNoEntry: false }), root = fs.realpathSync(requestedRoot);
  if (!rootStat?.isDirectory() || root !== requestedRoot) { throw new Error("Windows oneAPI compilerRoot must be a canonical directory"); }
  const extension = process.platform === "win32" ? ".exe" : "";
  const icpx = intelRootFile(root, path.join(root, "bin", "icpx" + extension), "icpx");
  const icx = intelRootFile(root, path.join(root, "bin", "icx" + extension), "icx");
  ensure(intelRootFile(root, config.tools.clang, "C++ compiler") === icpx &&
    intelRootFile(root, config.tools.clangC, "C compiler") === icx,
  "Windows oneAPI tools must select compilerRoot/bin/icpx and compilerRoot/bin/icx");
  const query = makeCompilerQuery(spawn, environment, "Windows oneAPI");
  const cxxVersion = query(icpx, [ "--version" ], "icpx version"),
    cVersion = query(icx, [ "--version" ], "icx version");
  intel2026Identity(cxxVersion, "icpx"); intel2026Identity(cVersion, "icx");
  const resourceDir = intelRootDirectory(root, query(icpx, [ "--print-resource-dir" ], "resource directory"), "resource directory");
  const cResourceDir = intelRootDirectory(root, query(icx, [ "--print-resource-dir" ], "icx resource directory"), "icx resource directory");
  if (cResourceDir !== resourceDir) { throw new Error("Windows oneAPI icpx and icx resource directories differ"); }
  const resourceInclude = intelRootDirectory(root, path.join(resourceDir, "include"), "resource include");
  if (config.includeRoots[0] !== resourceInclude) { throw new Error("Windows oneAPI includeRoots[0] must match the queried compiler resource include"); }
  /** @type {Record<string, string>} */ const helpers = {};
  for (const name of intelCompileHelpers) {
    const executable = name + extension, selected = query(icpx, [ "-print-prog-name=" + executable ], executable + " path");
    const cSelected = query(icx, [ "-print-prog-name=" + executable ], "icx " + executable + " path");
    const cppHelper = intelRootFile(root, selected, executable);
    if (path.basename(cppHelper).toLowerCase() !== executable.toLowerCase()) { throw new Error("Windows oneAPI resolved a different helper executable: " + executable); }
    ensure(intelRootFile(root, cSelected, "icx " + executable) === cppHelper,
      "Windows oneAPI icpx and icx resolve different helper paths: " + executable);
    helpers[name] = cppHelper;
  }
  /** @type {{clang: string, clangC: string, llvmNm: string, llvmReadobj: string, llvmObjcopy: string}} */
  const tools = { clang: icpx, clangC: icx, llvmNm: config.tools.llvmNm,
    llvmReadobj: config.tools.llvmReadobj, llvmObjcopy: config.tools.llvmObjcopy };
  const configurationFiles = [];
  for (const [ label,
    version ] of /** @type {Array<[string, string]>} */ ([[ "icpx", cxxVersion ], [ "icx", cVersion ]])) {
    const paths = [ ...version.matchAll(/^\s*Configuration file:\s*(.*?)\s*$/gm) ].map(match => match[1] || "");
    if (paths.length > 1 || paths.some(file => !file)) { throw new Error("Windows oneAPI " + label + " has ambiguous compiler configuration evidence"); }
    if (paths[0]) { configurationFiles.push(intelRootFile(root, paths[0], label + " configuration", false)); }
  }
  const sdkTools = intelCompileHelpers.map(name => helpers[name] || "");
  const identityHelper = path.join(__dirname, "build-native-windows-hiprtc-sdk.js");
  return { root, tools, sdkTools, helperDirectories: [ ...new Set(Object.values(helpers).map(file => path.dirname(file))) ],
    resourceDir, resourceInclude, configurationFiles, cxxVersion, cVersion,
    inputs: buildFileInputs([ ...Object.values(tools), ...Object.values(helpers), ...configurationFiles, identityHelper ]) };
}

/** Select an explicit Git for checkout admission; Windows SDK PATHs omit normal Git installs. */
function windowsGpuGit(/** @type {Config} */ config, /** @type {NodeJS.Platform} */ platform) {
  if (!config.acpp) { return ""; }
  const git = config.acpp.git || (platform === "linux" ? "/usr/bin/git" : "");
  if (!absolutePath(git)) { throw new Error("Windows AdaptiveCpp needs an explicit absolute Git executable"); }
  return git;
}

/** Reuse the target's Windows-only support inventory instead of maintaining another source registry. @param {string} gyp */
function windowsGpuSources(gyp) {
  const main = syclSources(gyp), blocks = gypConditions([ syclTarget(gyp).target ], "OS=='win'");
  if (blocks.length !== 1) { throw new Error("Unrecognized maintained Windows GPU source inventory"); }
  const extra = blocks[0]?.sources;
  if (!Array.isArray(extra) || extra.length < 4 || extra.length > 16 || extra.some(file => typeof file !== "string" || !/^(?:sycl|xmrig)\/[A-Za-z0-9_/-]+\.c(?:pp)?$/.test(file))) { throw new Error("Invalid maintained Windows GPU support sources"); }
  const support = [ ...extra, "sycl/hoohash/host-math.c" ];
  if (new Set([ ...main, ...support ]).size !== main.length + support.length) { throw new Error("Duplicated Windows GPU source"); }
  return { main, support };
}

/** A single static ABI applies to both halves and the generated factory. Never inherit Node addon DLL annotations, the
 * host's C++ headers, or a dynamic MSVC CRT. @param {Config} config @param {string} output @param {boolean} c */
function windowsGpuHostFlags(config, output, c = false) {
  // Release links are non-incremental; do not embed wall-clock COFF object timestamps.
  return [ target, "-mno-incremental-linker-compatible", "-O3", "-DNDEBUG", "-D_MT", "-U_DLL", "-DMOM_NATIVE_RUNTIME", "-D_CRT_SECURE_NO_WARNINGS", "-DNOMINMAX", "-DWIN32_LEAN_AND_MEAN",
    "-Xclang", "--dependent-lib=libcmt", ...(!c ? [ "-std=c++20", "-Xclang", "--dependent-lib=libcpmt" ] : []),
    "-B", path.dirname(config.tools.clang), "-nostdinc", "-Xclang", "-ivfsoverlay", "-Xclang", config.overlay,
    ...config.includeRoots.flatMap(root => [ "-isystem", root ]), "-I", repo, "-I", path.join(repo, "xmrig"), "-I", output,
    ...(!c && !config.acpp ? [ "-include", path.join(repo, "tests/native/dpcpp-static/static-windows.h") ] : []),
    "-fno-strict-aliasing", "-ffunction-sections", "-fdata-sections" ];
}

/** The generic AdaptiveCpp pass embeds HCF/LLVM IR directly in its host object. Keep the
 * original per-source CUDA exceptions: only CN/GPU and Pearl use the native CUDA API path.
 * @param {Config} config @param {string[]} host @param {string} gyp @param {string} wrapper */
function windowsGpuDeviceFlags(config, host, gyp, wrapper) {
  if (config.acpp) {
    // SSCP embeds this Windows module for later GPU retargeting. Host autolink directives
    // are not device libraries: their COFF metadata is invalid in AMD's ELF codegen. The
    // final native host link already names the complete static CRT/SDK closure explicitly.
    return [ ...host, "-fno-autolink", "-ffp-contract=off", "-D_USE_MATH_DEFINES", "-DACPP_STATIC_RUNTIME", "-D__ACPP__", "-DMOM_SYCL_ADAPTIVECPP",
      ...gpuProfile(config.profile.slice(5), Boolean(config.cuda?.images)).definitions, ...(config.profile === "acpp-hip" ? [ "-D__HIP_PLATFORM_AMD__" ] : []),
      "-isystem", path.join(config.acpp.source, "include"), "-isystem", config.acpp.generatedInclude,
      ...(config.cuda ? [ "-isystem", path.join(config.cuda.sdk, "include"), ...(config.cuda.nvrtcInclude ? [ "-isystem", config.cuda.nvrtcInclude ] : []) ] : []),
      "-D__ACPP_ENABLE_LLVM_SSCP_TARGET__", "-include", path.join(config.acpp.source, "include/hipSYCL/glue/llvm-sscp/hcf_registration.hpp"),
      "-fplugin=" + config.acpp.plugin, "-fpass-plugin=" + config.acpp.plugin, "-Xclang", "-disable-O0-optnone", "-mllvm", "-acpp-sscp" ];
  }
  // compilerRoot admits icpx; its host-only selector leaves the device builtin policy unchanged.
  return [ ...host, ...dpcppGpuFlags(gyp, config.profile), "-DMOM_EMBEDDED_SYCL",
    ...(config.profile === "dpcpp-opencl" ? portableOpenclTranslatorFlags(wrapper) : []),
    ...(config.cuda ? [ "--cuda-path=" + config.cuda.sdk, ...dpcppCudaPtxFlags, ...(config.cuda.images ? [ "-DMOM_EMBEDDED_CUDA_IMAGES" ] :
      [ "-isystem", config.cuda.nvrtcInclude || "", "-DMOM_STATIC_NVRTC", "-DMOM_EMBEDDED_NVRTC_HEADERS" ]) ] : [ "-fsycl-targets=spir64" ]),
    ...(config.profile === "oneapi" && config.compilerRoot ? [ "-Xarch_host", "-fno-builtin" ] : []) ];
}

/** Source layout and JIT paths must match the existing compiler profile, not GPU names.
 * @param {Config} config @param {string} file @param {string} wrapper */
function windowsGpuSourceFlags(config, file, wrapper) {
  if (!config.acpp) {
    // Keep host/device specialization names aligned and stable across builds. The shared
    // helper preserves the existing oneAPI ID and qualifies the DPC++ profiles too.
    const prefix = (config.profile === "oneapi" && config.compilerRoot) ||
      config.profile === "dpcpp" || config.profile === "dpcpp-opencl" ? dpcppUniquePrefixFlags(file, config.profile) : [];
    return [ ...dpcppSourceFlags(wrapper, file, config.profile), ...prefix ];
  }
  if (config.profile !== "acpp-cuda" && config.profile !== "acpp-hip") { return []; }
  return adaptiveCppSourceFlags(file, config.profile.slice(5), Boolean(config.cuda?.images));
}

/** Preserve the established host/device source split, flags and generated-header dependencies.
 * @param {{sourceFiles: string[], deviceCount: number, repo: string, output: string, config: Config,
 * gpuFlags: string[], hostFlags: string[], perSourceFlags: string[][]}} plan */
function windowsGpuCompileCommands(plan) {
  return plan.sourceFiles.map((file, index) => {
    const object = path.join(plan.output, index + ".obj"), depfile = path.join(plan.output, index + ".d");
    const c = file.endsWith(".c"), device = index < plan.deviceCount;
    const gpuFlags = file === pearlhashV4Source ? dpcppSm120aArgs(plan.gpuFlags) : plan.gpuFlags;
    const flags = device ? [ ...gpuFlags, ...(plan.perSourceFlags[index] || []) ] :
      c ? windowsGpuHostFlags(plan.config, plan.output, true) : plan.hostFlags;
    // Plain support TUs bypass the mixed-SYCL host selector. Keep their memory builtins,
    // but use the public Intel codegen switch instead of requiring libirc helpers.
    const hostRuntime = !device && plan.config.profile === "oneapi" && plan.config.compilerRoot ? [ "-i_no-use-libirc" ] : [];
    const strict = file === "sycl/hoohash/host-math.c" ? [ "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-builtin" ] : [];
    const generatedInputs = gpuGeneratedInputs(file, plan.output, Boolean(plan.config.acpp), Boolean(plan.config.cuda && !plan.config.cuda.images));
    return { command: c ? plan.config.tools.clangC : plan.config.tools.clang,
      args: [ ...flags, ...hostRuntime, ...strict, "-MD", "-MV", "-MF", depfile, "-c", path.join(plan.repo, file), "-o", object ],
      source: path.join(plan.repo, file), object, depfile, generatedInputs,
      dependencyFormat: /** @type {"nmake"} */ ("nmake"), timeout: sourceCompileTimeout };
  });
}

/** Discard only the original combined object's offload containers, not code or CRT directives.
 * Device linking consumes the untouched original; specialization IDs in the retained host
 * therefore cannot diverge through a second compilation. @param {string} text */
function windowsHostSections(text) {
  const names = [ ...text.matchAll(/^\s*Name:\s*(__CLANG_OFFLOAD_BUNDLE__[^\s(]+)/gm) ].map(match => match[1] || "");
  if (names.length < 2 || names.length > 4 || new Set(names).size !== names.length ||
      names.filter(name => name.startsWith("__CLANG_OFFLOAD_BUNDLE__host-")).length !== 1 ||
      names.some(name => !/^__CLANG_OFFLOAD_BUNDLE__(?:host-x86_64-pc-windows-msvc(?:19\.33\.0)?|sycl-[A-Za-z0-9_-]+)$/.test(name))) { throw new Error("Unrecognized Windows combined host/device containers"); }
  return names;
}

/** Build current maintained sources only; no retained-object or runtime fallback is accepted.
 * The caller supplies a kernel-enforced memory envelope and a fresh external output root.
 * @param {string} configFile @param {string} output @param {NodeJS.ProcessEnv} [environment] */
function buildNativeWindowsGpu(configFile, output, environment = process.env) {
  if (![ "linux", "win32" ].includes(process.platform) || environment["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Windows GPU compilation requires MOM_AOT_BUILD_ONLY=1 on Linux or Windows"); }
  const jobs = buildJobs(/** @type {Record<string, string>} */ (environment));
  if (!absolutePath(configFile) || !absolutePath(output) || fs.existsSync(output)) { throw new Error("Select absolute descriptor and new Windows GPU output paths"); }
  const parent = fs.realpathSync(path.dirname(output)), relative = path.relative(fs.realpathSync(repo), path.join(parent, path.basename(output)));
  if (!relative || (!relative.startsWith(".." + path.sep) && !path.isAbsolute(relative))) { throw new Error("Windows GPU output must be outside the maintained repository"); }
  const { value, sha256: configSha256 } = readBuildJsonSnapshot(configFile), config = validateWindowsGpuConfig(value);
  const cuda = config.cuda, acpp = config.acpp;
  // A Windows compiler SDK need not contain Git. Never rely on the restricted compiler PATH
  // to select the executable that validates the pinned AdaptiveCpp checkout.
  const git = windowsGpuGit(config, process.platform);
  if (fileHash(configFile) !== configSha256) { throw new Error("Windows GPU descriptor changed during admission"); }
  const startedAt = Date.now(), state = nativeSourceInputs(repo, "gpu");
  const gyp = fs.readFileSync(path.join(repo, "binding.gyp"), "utf8"), sources = windowsGpuSources(gyp), profile = config.profile;
  const wrapper = fs.readFileSync(path.join(repo, "scripts/cxx-combined.sh"), "utf8");
  const env = windowsGpuBuildEnvironment(environment);
  for (const key of Object.keys(env)) { if (/^(?:PATH|CL|_CL_|LINK|_LINK_|INCLUDE|LIB|LIBPATH|CPATH|C_INCLUDE_PATH|CPLUS_INCLUDE_PATH|LIBRARY_PATH|CFLAGS|CXXFLAGS|GIT_.*)$/i.test(key)) { delete env[key]; } }
  env["GIT_NO_LAZY_FETCH"] = "1";
  const extension = process.platform === "win32" ? ".exe" : "", bin = path.dirname(config.tools.clang);
  const systemPath = process.platform === "win32" ? [ path.join(env["SystemRoot"] || "C:\\Windows", "System32") ] : [ "/usr/bin", "/bin" ];
  if (config.compilerRoot) {
    for (const key of Object.keys(env)) { if (/^(?:ICXCFG|ICPXCFG)$/i.test(key)) { delete env[key]; } }
  }
  env["PATH"] = [ bin, ...(cuda ? [ path.join(cuda.sdk, "bin") ] : []), ...systemPath ].join(path.delimiter);
  const oneapi = config.compilerRoot ? resolveOneapiCompiler(config, env) : null;
  // This pinned driver does not use optional opt/offload-packager binaries. Every helper it
  // does invoke is mandatory and content-pinned; -B and a restricted PATH prevent SDK fallback.
  const sdkTools = acpp ? [ git, acpp.plugin, path.join(acpp.generatedInclude, "hipSYCL/common/config.hpp") ] :
    oneapi ? oneapi.sdkTools :
      [ "clang-offload-bundler", "sycl-post-link", "llvm-spirv", "clang-offload-wrapper", "clang-linker-wrapper", "llvm-link", "llvm-foreach", "llc" ].map(name => path.join(bin, name + extension));
  if (oneapi) {
    env["PATH"] = [ ...new Set([ bin, ...oneapi.helperDirectories, ...systemPath ]) ].join(path.delimiter);
  }
  const cudaBin = cuda && !acpp ? path.join(cuda.sdk, "bin") : undefined;
  const deviceLinkEnvironment = cudaBin ? { ...env,
    PATH: [ cudaBin, ...(env["PATH"] || "").split(path.delimiter).filter(segment => segment && segment !== cudaBin) ].join(path.delimiter) } : env;
  const images = cuda?.images;
  const headers = cuda?.headers ? cudaHeaderInputs(cuda.headers).files : {};
  const imageInputs = images ? require("./native-cuda-images").cudaImageInputs(images).files : {};
  const initial = {
    ...(oneapi ? oneapi.inputs : buildFileInputs([ ...Object.values(config.tools), ...sdkTools ])),
    ...buildFileInputs([
      config.overlay,
      ...(cuda ? [ path.join(cuda.sdk, "include/cuda.h"),
        ...(!acpp ? [ path.join(cuda.sdk, "nvvm/libdevice/libdevice.10.bc"), ...[ "ptxas", "fatbinary" ].map(name => path.join(cuda.sdk, "bin", name + extension)) ] : []),
        ...(cuda.nvrtcInclude ? [ path.join(cuda.nvrtcInclude, "nvrtc.h") ] : []), ...Object.keys(headers), ...Object.keys(imageInputs) ] : []),
    ]),
  };
  if (Object.entries({ ...headers, ...imageInputs }).some(([ file, sha ]) => initial[file] !== sha)) { throw new Error("CUDA compiler inputs changed after admission"); }
  const version = oneapi ? { error: undefined, signal: null, status: 0, stdout: oneapi.cxxVersion } :
    spawnSync(config.tools.clang, [ "--version" ], { encoding: "utf8", timeout: 10000, maxBuffer: 1 << 20, env });
  if (!commandSucceeded(version) || typeof version.stdout !== "string" ||
      (!oneapi && (acpp ? !/\bclang version 21\.1\.8\b/.test(version.stdout) : !version.stdout.includes(pins.source)))) {
    throw new Error("Select the matching pinned " + (acpp ? "LLVM21 AdaptiveCpp" : "DPC++ source") + " frontend");
  }
  if (cuda && !acpp) {
    // Windows x64 uses 32-bit long and signed char. The selected frontend links this exact
    // intrinsic library as well as CUDA libdevice; neither is a header dependency in .d files.
    const resource = spawnSync(config.tools.clang, [ "--print-resource-dir" ], { encoding: "utf8", timeout: 10000, maxBuffer: 1 << 20, env });
    if (!commandSucceeded(resource) || !absolutePath(resource.stdout.trim())) { throw new Error("Cannot resolve the selected CUDA frontend resource directory"); }
    Object.assign(initial, buildFileInputs([ path.join(resource.stdout.trim(), "lib/nvptx64-nvidia-cuda/libspirv.l32.signed_char.bc") ]));
  }
  const identityHelper = path.join(__dirname, "build-native-windows-hiprtc-sdk.js");
  const compileKeyFiles = [ ...new Set(Object.keys(initial).filter(file => file !== identityHelper && !Object.hasOwn(imageInputs, file)).map(file => fs.realpathSync(file))) ];
  // The PearlHash V4 search follows the main SYCL sources and gets its own sm_120a device link (scripts/native-gpu-build.js).
  const deviceSources = [ ...sources.main, ...dpcppV4Sources(profile) ];
  const hostFlags = windowsGpuHostFlags(config, output),
    perSourceFlags = deviceSources.map(file => windowsGpuSourceFlags(config, file, wrapper));
  const gpuFlags = windowsGpuDeviceFlags(config, hostFlags, gyp, wrapper);
  const device = path.join(output, "device.obj"), deviceLink = acpp ? [] : windowsDeviceLinkArgs(gyp, cuda?.sdk, sources.main.map((_, index) => path.join(output, index + ".obj")), device, profile, wrapper);
  const v4Device = path.join(output, "device-v4.obj"), v4DeviceLink = deviceSources.length > sources.main.length ?
    dpcppSm120aArgs(windowsDeviceLinkArgs(gyp, cuda?.sdk, [ path.join(output, sources.main.length + ".obj") ], v4Device, profile, wrapper)) : [];
  fs.mkdirSync(output);
  /** @param {string} command @param {string[]} args @param {string} label @param {number} [timeout] @param {NodeJS.ProcessEnv} [runEnvironment] */
  const run = (command, args, label, timeout = 300000, runEnvironment) => {
    fs.writeFileSync(path.join(output, label + ".command.json"), JSON.stringify({ command, args }) + "\n",
      { flag: "wx" });
    const result = spawnSync(command, args, { cwd: repo, encoding: "utf8", timeout, maxBuffer: 16 << 20, env: runEnvironment || env });
    fs.writeFileSync(path.join(output, label + ".log"), (result.stdout || "") + (result.stderr || ""), { flag: "wx" });
    if (result.error || result.signal || result.status === null) { throw new Error("Windows GPU compiler lifecycle unresolved: " + label, { cause: result.error }); }
    return result;
  };
  /** @param {string} command @param {string[]} args @param {string} label
   * @param {{cacheHit: boolean, stdout: string, stderr: string, error?: string}} result */
  const recordCompile = (command, args, label, result) => {
    fs.writeFileSync(path.join(output, label + ".command.json"), JSON.stringify({ command, args, cacheHit: result.cacheHit }) + "\n", { flag: "wx" });
    fs.writeFileSync(path.join(output, label + ".log"), (result.stdout || "") + (result.stderr || "") + (result.error ? result.error + "\n" : ""), { flag: "wx" });
  };
  writeJsonExclusive(path.join(output, "inputs-before.json"), { configFile, configSha256, config, startedAt, sourceState: state,
    sdkInputs: initial, hostFlags, gpuFlags, perSourceFlags, deviceLink, ...(v4DeviceLink.length ? { v4DeviceLink } : {}) });
  fs.writeFileSync(path.join(output, "compiler-version.log"), version.stdout, { flag: "wx" });
  if (oneapi) { fs.writeFileSync(path.join(output, "c-compiler-version.log"), oneapi.cVersion, { flag: "wx" }); }
  const admitAcpp = () => acpp && admitSyclSource(acpp.source, output, true, (command, args, log) => {
    const result = spawnSync(command === "git" ? git : command, args, { env, encoding: "utf8", timeout: 30000, maxBuffer: 4 << 20 });
    fs.appendFileSync(log, (result.stdout || "") + (result.stderr || ""));
    checkCommand(result, "AdaptiveCpp source admission failed");
    return result.stdout;
  });
  admitAcpp();
  if (config.acpp) { writeAdaptiveCppUmbrella(config.acpp.source, output); }
  if (cuda?.headers) { fs.copyFileSync(cuda.headers, path.join(output, "nvrtc-headers.inc"), fs.constants.COPYFILE_EXCL); }
  const compiled = [], dependencies = [];
  /** @type {Array<{file: string, object: string, status: number | null, sourceSha256: string, flags: string[], objectSha256: string | null, cacheHit: boolean}>} */
  const results = [], sourceFiles = [ ...deviceSources, ...sources.support ];
  const compileCommands = windowsGpuCompileCommands({ sourceFiles, deviceCount: deviceSources.length, repo, output, config,
    gpuFlags, hostFlags, perSourceFlags });
  const vfs = vfsFiles(config.overlay);
  /** @param {typeof compileCommands} commands */
  const batchInputs = commands => ({
    repo, output, namespace: `windows/gpu/${profile}`, commands, environment: env, jobs,
    includeRoots: [ output, ...nativeIncludeRoots(commands.flatMap(item => item.args), repo, output) ],
    resolveDependencies: (/** @type {{depfileText:string,repo:string}} */ { depfileText, repo: root }) =>
      resolveWindowsDependencyPaths(depfileText, root, vfs, "GPU"),
  });
  const objectBatch = compileNativeObjects({ ...batchInputs(compileCommands), keyFiles: compileKeyFiles, finalize: false });
  /** @type {Parameters<typeof objectFailure>[1]} */
  const rows = [];
  for (const [ index, file ] of sourceFiles.entries()) {
    const command = compileCommands[index], result = objectBatch.objects[index];
    if (!command || !result) { throw new Error("Native object helper returned an incomplete Windows compile batch"); }
    recordCompile(command.command, command.args, "compile-" + index, result);
    rows.push({ log: path.join(output, `compile-${index}.log`), result });
    results.push({ file, object: result.object, status: result.status, sourceSha256: fileHash(path.join(repo, file)), flags: command.args.slice(0, command.args.indexOf("-MD")),
      objectSha256: result.status === 0 ? result.objectSha256 : null, cacheHit: result.cacheHit });
    dependencies.push(result.depfile); compiled.push(result.object);
    console.log("[native-windows] " + file + ": " + (result.status === 0 ? result.cacheHit ? "cached" : "compiled" : "FAILED"));
  }
  writeJsonExclusive(path.join(output, "compilation.json"), results);
  const failure = objectFailure("Windows GPU compilation failed", rows);
  if (failure) { throw failure; }
  const deviceObjects = compiled.slice(0, deviceSources.length);
  const verifyCompiled = () => {
    if (results.some(row => fileHash(row.object) !== row.objectSha256)) { throw new Error("Windows compiled object changed after source compilation"); }
  };
  verifyCompiled();
  if (profile === "dpcpp-opencl") { fs.mkdirSync(path.join(output, "device-images")); }
  if (!acpp && run(config.tools.clang, deviceLink, "device-link", 900000, deviceLinkEnvironment).status !== 0) { throw new Error("Windows device linking failed"); }
  ensure(!v4DeviceLink.length || run(config.tools.clang, v4DeviceLink, "device-link-v4", 900000, deviceLinkEnvironment).status === 0,
    "Windows PearlHash V4 device linking failed");
  verifyCompiled();
  if (profile === "dpcpp-opencl") {
    const portability = validateDirectory(path.join(output, "device-images"));
    writeJsonExclusive(path.join(output, "portability.json"), portability);
    if (portability.errors.length) { throw new Error("Non-portable Windows OpenCL images: " + portability.errors.join("; ")); }
  }
  const retained = [], retention = [], hostIds = new Set(), v4HostIds = new Set();
  /** @type {unknown[]} */ const wrapperReceipts = [];
  if (acpp) { retained.push(...deviceObjects); } else {
    for (const [ index, object ] of deviceObjects.entries()) {
      verifyCompiled();
      const inspection = run(config.tools.llvmReadobj, [ "--sections", object ], "combined-sections-" + index);
      if (inspection.status !== 0) { throw new Error("Cannot inspect Windows combined object"); }
      const host = path.join(output, "host-" + index + ".obj"), sections = windowsHostSections(inspection.stdout);
      const removed = [ ...inspection.stdout.matchAll(/\s+Section \{\r?\n\s+Number:\s+(\d+)\r?\n\s+Name:\s*(\S+)/g) ]
        .filter(match => sections.includes(match[2] || "")).map(match => Number(match[1]));
      if (removed.length !== sections.length) { throw new Error("Windows offload section indices are unresolved"); }
      verifyCompiled();
      if (run(config.tools.llvmObjcopy, [ ...sections.map(name => "--remove-section=" + name), object, host ], "retain-host-" + index).status !== 0) { throw new Error("Cannot retain original Windows host object"); }
      retention.push(verifyWindowsHostRetention(object, host, removed)); verifyCompiled();
      const originalIds = extractSpecializationIds(object), ids = extractSpecializationIds(host);
      if (JSON.stringify(originalIds) !== JSON.stringify(ids)) { throw new Error("Windows host retention changed specialization IDs"); }
      for (const id of ids) { (index < sources.main.length ? hostIds : v4HostIds).add(id); } retained.push(host);
    }
    // Each device link is checked against its own hosts, and each image keeps its own registration wrapper.
    const links = [{ input: device, ids: hostIds, output: "device-registration.obj" },
      ...(v4DeviceLink.length ? [{ input: v4Device, ids: v4HostIds, output: "device-registration-v4.obj" }] : []) ];
    for (const link of links) {
      if (JSON.stringify([ ...link.ids ].sort()) !== JSON.stringify(extractSpecializationIds(link.input))) { throw new Error("Windows full graph specialization IDs do not match its device image"); }
      const registered = path.join(output, link.output); wrapperReceipts.push(transformWindowsWrapper({ input: link.input, output: registered, profile,
        tools: { llvmObjcopy: config.tools.llvmObjcopy, llvmReadobj: config.tools.llvmReadobj, llvmNm: config.tools.llvmNm }}));
      retained.push(registered);
    }
  }
  const factoryName = "mom_native_gpu_" + profile.replaceAll("-", "_"), bridge = gpuTable(fs.readFileSync(path.join(repo, "sycl/lib.h"), "utf8"), factoryName);
  fs.writeFileSync(path.join(output, "gpu-table.h"), bridge.header, { flag: "wx" }); fs.writeFileSync(path.join(output, "gpu-factory.cpp"), bridge.definition, { flag: "wx" });
  const factoryObject = path.join(output, "gpu-factory.obj"), factoryDep = path.join(output, "gpu-factory.d");
  const factoryCommand = { command: config.tools.clang, args: [ ...hostFlags,
    ...(config.profile === "oneapi" && config.compilerRoot ? [ "-i_no-use-libirc" ] : []), "-MD", "-MV", "-MF", factoryDep,
    "-c", path.join(output, "gpu-factory.cpp"), "-o", factoryObject ], source: path.join(output, "gpu-factory.cpp"), object: factoryObject,
  depfile: factoryDep, generatedInputs: [ path.join(output, "gpu-table.h") ], dependencyFormat: /** @type {"nmake"} */ ("nmake"), timeout: sourceCompileTimeout };
  const factoryBatch = compileNativeObjects({ ...batchInputs([ factoryCommand ]), keyFiles: compileKeyFiles, finalize: true,
    liveObjects: [ ...compileCommands.map(item => item.object), factoryObject ]});
  const factoryResult = factoryBatch.objects[0];
  if (!factoryResult) { throw new Error("Native object helper returned an incomplete Windows factory batch"); }
  recordCompile(factoryCommand.command, factoryCommand.args, "factory", factoryResult);
  if (factoryResult.status !== 0 || factoryResult.error || factoryResult.signal) { throw new Error("Windows GPU factory compilation failed"); }
  dependencies.push(factoryResult.depfile);
  const objectCache = { cacheHits: objectBatch.cacheHits + factoryBatch.cacheHits,
    cacheMisses: objectBatch.cacheMisses + factoryBatch.cacheMisses, cacheRoot: objectBatch.cacheRoot, ninja: objectBatch.ninja || factoryBatch.ninja, jobs };
  const isolated = isolateCoffObjects({ tools: { llvmObjcopy: config.tools.llvmObjcopy, llvmReadobj: config.tools.llvmReadobj, llvmNm: config.tools.llvmNm },
    objects: [ ...retained, ...compiled.slice(deviceSources.length), factoryObject ], output: path.join(output, "isolated"),
    prefix: "mom_" + profile.replaceAll("-", "_") + "_gpu_", entryPoints: [ factoryName ]});
  const sdkInputs = { ...initial, ...dependencyHashes(dependencies, config.overlay, output, startedAt) };
  // Hash the admitted tools again independently of dependency discovery; never restamp a
  // changed compiler or source graph as a successful current-source component.
  if (!hashesMatch(sdkInputs) || fileHash(configFile) !== configSha256) { throw new Error("Windows GPU SDK/descriptor changed during compilation"); }
  verifyCompiled();
  admitAcpp();
  verifySourceInputs(state, nativeSourceInputs(repo, "gpu"), "Windows native GPU");
  const receipt = { version: 1, factory: factoryName, profile, configFile, configSha256, sourceState: state, sdkInputs, compiled: results, retention,
    ...(images ? { cudaImages: images } : {}),
    objects: isolated.outputs, objectCache, factoryCacheHit: factoryResult.cacheHit,
    isolation: path.join(output, "isolated/result.json"),
    ...(wrapperReceipts.length ? { wrapper: wrapperReceipts[0] } : {}),
    ...(wrapperReceipts.length > 1 ? { v4Wrapper: wrapperReceipts[1] } : {}),
    specializationIds: [ ...hostIds, ...v4HostIds ].sort(),
    scope: "Original Windows GPU source graph compiled and isolated; build-only, not runtime/GPU/performance/release qualification" };
  writeJsonExclusive(path.join(output, "result.json"), receipt);
  return receipt;
}

const INPUT_CRT = ".CRT$XCA00001", OUTPUT_CRT = ".CRT$XCU99999", MAX_BYTES = 256 * 1024 * 1024;
const MAX_STABLE_ID_LENGTH = 4096, MAX_STABLE_ID_COUNT = 65536;
const IMAGE_SYMBOLS = [ ".sycl_offloading.0.data", ".sycl_offloading.0.info" ],
  PROFILES = new Set([ "dpcpp", "oneapi", "dpcpp-opencl" ]);
/** @typedef {{name: string, raw: number, chars: string[], relocs: Array<{type: string, symbol: string, offset: number}>}} Section */
/** @typedef {{gates: {key: string, register: string, unregister: string}, list: Section[], imageSections: Record<string, string>, raw: {readobj: string, undefined: string}}} Inspection */

/** @param {unknown} profile @returns {{key: string, register: string, unregister: string}} */
function profileGateNames(profile) {
  if (typeof profile !== "string" || !PROFILES.has(profile)) { throw new Error("Invalid Windows wrapper registration profile"); }
  const key = profile.replaceAll("-", "_");
  return { key, register: "mom_native_register_" + key, unregister: "mom_native_unregister_" + key };
}

/** @param {string} file @param {string} label @param {boolean} [required] */
function boundedFile(file, label, required = true) {
  const stat = fs.statSync(file, { throwIfNoEntry: false });
  if (required && (!stat?.isFile() || stat.size > MAX_BYTES)) { throw new Error(label + " must be a bounded regular file"); }
}

/** Read one fixed file generation; a replaced FIFO or growing object must not bypass the cap.
 * @param {string} file @param {string} label @param {number} [maximum] @returns {Buffer} */
function readBounded(file, label, maximum = MAX_BYTES) {
  if (!absolutePath(file)) { throw new Error(label + " must be an absolute path"); }
  const fd = fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK);
  try {
    const before = fs.fstatSync(fd);
    if (!before.isFile() || before.size > maximum) { throw new Error(label + " must be a bounded regular file"); }
    const data = readAtMost(fd, before.size + 1), after = fs.fstatSync(fd);
    checkBuild(data.length === before.size && after.size === before.size && before.mtimeMs === after.mtimeMs && before.ctimeMs === after.ctimeMs,
      label + " changed during inspection");
    return data;
  } finally { fs.closeSync(fd); }
}
const STABLE_ID_RE = /^uid[0-9a-f]{16}____Z[A-Za-z0-9_.$?]+$/;

/** @param {Buffer} data @param {string} label @returns {string[]} */
function stableIds(data, label) {
  const ids = new Set(); let count = 0;
  // COFF padding can contain millions of NULs: splitting the whole object would allocate an
  // enormous array. Visit only candidate string starts, ignoring decorated-symbol fragments.
  for (let index = data.indexOf("uid"); index >= 0; index = data.indexOf("uid", index + 3)) {
    if (index && data[index - 1] !== 0) { continue; }
    let end = data.indexOf(0, index);
    if (end < 0) { end = data.length; }
    const bytes = data.subarray(index, end);
    checkBuild(bytes.length <= MAX_STABLE_ID_LENGTH && !bytes.some(value => value > 0x7f) && STABLE_ID_RE.test(bytes.toString("ascii")),
      "Malformed or unsupported specialization ID in " + label);
    if (++count > MAX_STABLE_ID_COUNT) { throw new Error("Too many specialization IDs in " + label); }
    ids.add(bytes.toString("ascii"));
  }
  return [ ...ids ].sort();
}

/** @param {string} file @returns {string[]} */
function extractSpecializationIds(file) { return stableIds(readBounded(file, "Windows specialization-ID input"), file); }

/** Compare one original combined COFF object with its host-retained derivative. Section numbers
 * may be renumbered after removal, but every kept section's logical payload and flags must stay
 * byte-for-byte equivalent. @param {string} original @param {string} retained @param {number[]} removedSectionNumbers */
function verifyWindowsHostRetention(original, retained, removedSectionNumbers) {
  checkBuild(absolutePath(original) && absolutePath(retained) && path.resolve(original) !== path.resolve(retained),
    "Windows host retention needs distinct absolute objects");
  checkBuild(boundedArray(removedSectionNumbers, 0, 65536) &&
    !removedSectionNumbers.some(number => !Number.isSafeInteger(number) || number < 1) &&
    new Set(removedSectionNumbers).size === removedSectionNumbers.length,
  "Windows host retention section removals must be unique positive integers");
  const originalSha256 = fileHash(original), retainedSha256 = fileHash(retained), originalSections = coffSectionPayloads(original), retainedSections = coffSectionPayloads(retained);
  if (removedSectionNumbers.some(number => number > originalSections.length)) { throw new Error("Windows host retention section removal is out of range"); }
  if (removedSectionNumbers.length + retainedSections.length !== originalSections.length) { throw new Error("Windows host retention section count mismatch"); }
  const removed = new Set(removedSectionNumbers), kept = originalSections.filter(section => !removed.has(section.number));
  if (kept.length !== retainedSections.length) { throw new Error("Windows host retention section count mismatch"); }
  for (const [ index, expected ] of kept.entries()) {
    const actual = retainedSections[index];
    checkBuild(actual && expected.bytes === actual.bytes && expected.virtualSize === actual.virtualSize &&
      expected.characteristics === actual.characteristics && expected.sha256 === actual.sha256,
    "Windows host retention changed a kept section payload or flags");
  }
  checkBuild(fileHash(original) === originalSha256 && fileHash(retained) === retainedSha256,
    "Windows host retention input changed during verification");
  return { version: 1, input: { path: original, bytes: fs.statSync(original).size, sha256: originalSha256 },
    output: { path: retained, bytes: fs.statSync(retained).size, sha256: retainedSha256 },
    originalSectionCount: originalSections.length, retainedSectionCount: retainedSections.length,
    removedSectionCount: removedSectionNumbers.length, removedSectionNumbers: removedSectionNumbers.slice().sort((a, b) => a - b) };
}

/** Reuse the maintained DPC++ device-link recipe for a Windows host object. Drop Linux
 * PIC and disable wall-clock COFF stamps in the generated registration object. @param {string} gyp
 * @param {string | undefined} cuda @param {string[]} objects @param {string} output
 * @param {string} [profile] @param {string} [wrapper] @returns {string[]} */
function windowsDeviceLinkArgs(gyp, cuda, objects, output, profile = "dpcpp", wrapper = "") {
  const args = deviceLinkArgs(gyp, cuda, objects, output, profile, wrapper);
  return [ "--target=x86_64-pc-windows-msvc", "-mno-incremental-linker-compatible",
    ...args.filter((flag) => flag !== "-fPIC") ];
}

function validateTools(/** @type {unknown} */ tools) {
  if (!isRecord(tools)) { throw new Error("Invalid Windows wrapper toolpaths"); }
  const value = /** @type {Record<string, unknown>} */ (tools), names = [ "llvmObjcopy", "llvmReadobj", "llvmNm" ];
  checkBuild(Object.keys(value).length === names.length && !names.some(name => typeof value[name] !== "string" || !absolutePath(value[name])),
    "Windows wrapper toolpaths must name three absolute LLVM tools");
  return /** @type {{llvmObjcopy: string, llvmReadobj: string, llvmNm: string}} */ (tools);
}

/** Keep tool failures actionable without copying an unbounded compiler diagnostic into errors.
 * @param {string} command @param {string[]} args @param {string} cwd @param {string} label @returns {string} */
function runWrapperTool(command, args, cwd, label) {
  boundedFile(command, "Windows wrapper tool");
  const env = { ...process.env }; delete env["MOM_NATIVE_RUNTIME"];
  const result = spawnSync(command, args, { cwd, encoding: "utf8", timeout: 120000, maxBuffer: 32 * 1024 * 1024, env });
  if (!commandSucceeded(result)) {
    const detail = (result.stderr || "").trim().slice(-2048);
    throw new Error("Windows wrapper " + label + " failed (exit " + result.status + ")" + (detail ? ": " + detail : ""), { cause: result.error });
  }
  return result.stdout || "";
}

/** @param {string} object @param {{llvmObjcopy: string, llvmReadobj: string, llvmNm: string}} tools */
function readObject(object, tools) {
  return { readobj: runWrapperTool(tools.llvmReadobj, [ "--file-headers", "--sections", "--section-relocations", "--symbols", object ], path.dirname(object), "llvm-readobj").replace(/\r\n?/g, "\n"),
    undefined: runWrapperTool(tools.llvmNm, [ "--undefined-only", "--format=just-symbols", object ], path.dirname(object), "llvm-nm").replace(/\r\n?/g, "\n") };
}

/** @param {string} text @returns {Array<{name: string, raw: number, chars: string[], relocs: Array<{type: string, symbol: string, offset: number}>}>} */
function sections(text) {
  const result = [];
  for (const match of text.matchAll(/(?:^|\n)\s{2}Section \{\n([\s\S]*?)\n\s{2}\}/g)) {
    const block = match[1];
    if (!block) { throw new Error("Malformed COFF section inspection"); }
    const name = block.match(/^\s*Name:\s*(.*?)\s*$/m)?.[1]?.replace(/\s+\([0-9A-Fa-f ]+\)$/, "").trim();
    const rawText = block.match(/^\s*RawDataSize:\s*(\S+)/m)?.[1];
    if (!name || !rawText) { throw new Error("Malformed COFF section inspection"); }
    const relocs = [ ...block.matchAll(/^\s*(0x[0-9A-Fa-f]+)\s+(IMAGE_REL_AMD64_\S+)\s+(.+?)(?:\s+\(\d+\))?\s*$/gm) ].map(match => {
      const offset = match[1], type = match[2], symbol = match[3];
      if (!offset || !type || !symbol) { throw new Error("Malformed COFF relocation"); }
      return { offset: Number(offset), type, symbol: symbol.trim() };
    });
    const chars = [ ...block.matchAll(/\b(IMAGE_SCN_[A-Z0-9_]+)/g) ].map(match => match[1]).filter((value) => value !== undefined);
    const raw = Number(rawText);
    if (!Number.isSafeInteger(raw) || raw < 0) { throw new Error("Malformed COFF section size"); }
    result.push({ name, raw, chars, relocs });
  }
  if (!result.length || new Set(result.map(section => section.name)).size !== result.length) { throw new Error("Malformed or duplicate COFF sections"); }
  return result;
}

/** @param {string} text @returns {Record<string, string>} */
function symbolSections(text) {
  const result = /** @type {Record<string, string>} */ ({});
  for (const match of text.matchAll(/(?:^|\n)\s{2}Symbol \{\n([\s\S]*?)\n\s{2}\}/g)) {
    const block = match[1];
    if (!block) { continue; }
    const name = block.match(/^\s*Name:\s*(.+)$/m)?.[1]?.trim(), section = block.match(/^\s*Section:\s*(\S+)/m)?.[1];
    if (name && section) { result[name] = section; }
  }
  return result;
}

/** @param {string} text @returns {string[]} */
function undefinedSymbols(text) { return text.split(/\r?\n/).map(line => line.trim()).filter(Boolean); }

/** Admit the compiler's exact lifetime shape; unknown layouts need review, not a best guess.
 * @param {string} object @param {{llvmObjcopy: string, llvmReadobj: string, llvmNm: string}} tools @param {"input"|"output"} phase @param {string} profile @returns {Inspection} */
function inspectWindowsWrapper(object, tools, phase, profile) {
  boundedFile(object, "Windows wrapper input");
  const gates = profileGateNames(profile), raw = readObject(object, tools), list = sections(raw.readobj), names = undefinedSymbols(raw.undefined);
  if (!/^Format:\s*COFF-x86-64\s*$/m.test(raw.readobj)) { throw new Error("Windows wrapper must be x86-64 COFF"); }
  const crtName = phase === "input" ? INPUT_CRT : OUTPUT_CRT, crt = list.filter(section => section.name.startsWith(".CRT$"));
  if (crt.length !== 1 || crt[0]?.name !== crtName) { throw new Error("Unknown or misplaced Windows wrapper CRT section"); }
  const crtSection = crt[0];
  checkBuild(crtSection.raw === 8 && crtSection.relocs.length === 1 && crtSection.chars.includes("IMAGE_SCN_ALIGN_8BYTES") &&
    crtSection.chars.includes("IMAGE_SCN_CNT_INITIALIZED_DATA") && crtSection.chars.includes("IMAGE_SCN_MEM_READ") &&
    !crtSection.chars.includes("IMAGE_SCN_MEM_WRITE") && crtSection.relocs[0]?.type === "IMAGE_REL_AMD64_ADDR64" &&
    crtSection.relocs[0]?.offset === 0 && crtSection.relocs[0]?.symbol === "sycl.descriptor_reg",
  "Invalid Windows wrapper CRT section or descriptor relocation");
  const startup = list.find(section => section.name === ".text.startup"), reg = phase === "input" ? "__sycl_register_lib" : gates.register;
  const unreg = phase === "input" ? "__sycl_unregister_lib" : gates.unregister;
  const expected = [ ".sycl_offloading.descriptor", unreg, ".sycl_offloading.descriptor", reg, "sycl.descriptor_unreg.atexit", "atexit" ];
  checkBuild(startup && startup.raw >= 1 && startup.chars.includes("IMAGE_SCN_CNT_CODE") && startup.chars.includes("IMAGE_SCN_MEM_EXECUTE") &&
    startup.relocs.length === expected.length && !startup.relocs.some((reloc, index) => reloc.type !== "IMAGE_REL_AMD64_REL32" || reloc.symbol !== expected[index]),
  "Windows wrapper startup registration relocations do not match the canonical shape");
  const imports = new Set(names), expectedImports = new Set([ reg, unreg, "atexit" ]);
  if (imports.size !== expectedImports.size || [ ...expectedImports ].some(name => !imports.has(name))) { throw new Error("Windows wrapper imports do not match its profile gates"); }
  const images = symbolSections(raw.readobj), imageSections = /** @type {Record<string, string>} */ ({});
  for (const symbol of IMAGE_SYMBOLS) {
    const section = images[symbol], selected = section && list.find(candidate => candidate.name === section);
    if (!selected || selected.raw < 1) { throw new Error("Windows wrapper is missing image symbol section " + symbol); }
    imageSections[symbol] = section;
  }
  return { gates, list, imageSections, raw };
}

/** LLVM can rewrite COFF even during section dumps. Recopy one scratch object per section,
 * never retain a full object for every section. Hash on disk with bounded storage and compare
 * original payload prefixes so harmless alignment padding cannot hide a kernel change.
 * @param {string} object @param {Array<{name: string, raw: number}>} list @param {{llvmObjcopy: string, llvmReadobj: string, llvmNm: string}} tools
 * @param {Record<string, number>} [prefixLengths] */
function sectionHashes(object, list, tools, prefixLengths = {}) {
  const selected = list.filter(section => section.raw > 0 && !/^\.(?:llvm_|debug|drectve)/.test(section.name));
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), "mom-windows-wrapper-")), hashes = /** @type {Record<string, {bytes: number, sha256: string, prefixSha256: string}>} */ ({});
  try {
    const dump = path.join(temp, "section.bin"), copy = path.join(temp, "object.obj");
    for (const section of selected) {
      fs.copyFileSync(object, copy);
      runWrapperTool(tools.llvmObjcopy, [ "--dump-section", section.name + "=" + dump, copy ], temp, "llvm-objcopy section dump");
      const bytes = fs.statSync(dump).size;
      if (bytes < section.raw) { throw new Error("COFF section dump is shorter than its raw data: " + section.name); }
      const prefixLength = prefixLengths[section.name] || section.raw;
      if (prefixLength > bytes || prefixLength < 1) { throw new Error("COFF section prefix is unavailable: " + section.name); }
      const sha256 = fileRangeHash(dump, 0, section.raw);
      hashes[section.name] = { bytes: section.raw, sha256, prefixSha256: prefixLength === section.raw ? sha256 : fileRangeHash(dump, 0, prefixLength) };
      fs.unlinkSync(dump);
    }
  } finally { fs.rmSync(temp, { recursive: true, force: true }); }
  return hashes;
}

/** Patch only the COFF string-table entry referenced by the one admitted CRT section. */
function patchCoffSectionName(/** @type {string} */ file) {
  const data = fs.readFileSync(file);
  if (data.length < 20 || data.readUInt16LE(0) !== 0x8664) { throw new Error("Windows wrapper metadata edit needs AMD64 COFF"); }
  const count = data.readUInt16LE(2), symbolOffset = data.readUInt32LE(8), symbols = data.readUInt32LE(12), table = symbolOffset + symbols * 18;
  if (!count || count > 96 || !Number.isSafeInteger(table) || table + 4 > data.length || 20 + count * 40 > symbolOffset) { throw new Error("Malformed bounded COFF metadata"); }
  const stringBytes = data.readUInt32LE(table), tableEnd = table + stringBytes;
  if (stringBytes < 4 || tableEnd > data.length) { throw new Error("Malformed COFF string table"); }
  const oldName = Buffer.from(INPUT_CRT), newName = Buffer.from(OUTPUT_CRT); let target = -1, matches = 0;
  for (let index = 0; index < count; index++) {
    const field = data.subarray(20 + index * 40, 28 + index * 40);
    if (field[0] !== 0x2f) { continue; }
    const token = field.subarray(0, field.indexOf(0) < 0 ? field.length : field.indexOf(0)).toString("ascii");
    if (!/^\/\d+$/.test(token)) { throw new Error("Malformed COFF long section name"); }
    const offset = Number(token.slice(1));
    if (!Number.isSafeInteger(offset) || offset < 4 || table + offset + oldName.length + 1 > tableEnd) { throw new Error("COFF section name points outside its string table"); }
    const name = data.subarray(table + offset, table + offset + oldName.length);
    if (name.equals(newName)) { throw new Error("Windows wrapper already has the target CRT name"); }
    if (name.equals(oldName) && data[table + offset + oldName.length] === 0) { target = table + offset; matches++; }
  }
  if (matches !== 1 || target < 0) { throw new Error("COFF metadata has no unique admitted CRT name"); }
  newName.copy(data, target); fs.writeFileSync(file, data);
}

function wrapperPlan(/** @type {unknown} */ value) {
  const options = /** @type {{input: string, output: string, profile: string, tools: unknown, manifestPath?: string, sourceFiles?: string[]}} */ (value);
  checkBuild(options && typeof options === "object" && absolutePath(options.input) && absolutePath(options.output) && path.resolve(options.input) !== path.resolve(options.output),
    "Windows wrapper needs distinct absolute input and output paths");
  const tools = validateTools(options.tools), gates = profileGateNames(options.profile), parent = path.dirname(options.output);
  if (fs.existsSync(options.output) || !fs.statSync(parent, { throwIfNoEntry: false })?.isDirectory()) { throw new Error("Windows wrapper output must be a new path in an existing directory"); }
  if (options.manifestPath !== undefined && (!absolutePath(options.manifestPath) || fs.existsSync(options.manifestPath))) { throw new Error("Windows wrapper manifest must be a new absolute path"); }
  if (options.sourceFiles !== undefined && (!Array.isArray(options.sourceFiles) || options.sourceFiles.some(file => !absolutePath(file)))) { throw new Error("Windows wrapper source files must be absolute"); }
  return { input: options.input, output: options.output, profile: options.profile, tools, gates,
    args: [ "--redefine-sym", "__sycl_register_lib=" + gates.register,
      "--redefine-sym", "__sycl_unregister_lib=" + gates.unregister ], options };
}

/** @param {string[]} files @returns {Record<string, string>} */
function sourceHashes(files) { return Object.fromEntries(files.map(file => { boundedFile(file, "Windows wrapper source"); return [ file, fileHash(file) ]; })); }

/** Change only callback timing and its existing profile gate imports, then prove image and
 * source stability before emitting a reusable receipt. This does not execute or qualify a GPU.
 * @param {{input: string, output: string, profile: string, tools: unknown, manifestPath?: string, sourceFiles?: string[]}} options */
function transformWindowsWrapper(options) {
  const selected = wrapperPlan(options); boundedFile(selected.input, "Windows wrapper input");
  const inputSha256 = fileHash(selected.input);
  const inputReal = fs.realpathSync(selected.input), outputReal = path.join(fs.realpathSync(path.dirname(selected.output)), path.basename(selected.output));
  if (inputReal === outputReal) { throw new Error("Windows wrapper output aliases its input"); }
  const beforeSources = sourceHashes(selected.options.sourceFiles || []), before = inspectWindowsWrapper(selected.input, selected.tools, "input", selected.profile), beforeHashes = sectionHashes(selected.input, before.list, selected.tools);
  const stageDir = fs.mkdtempSync(path.join(os.tmpdir(), "mom-windows-wrapper-transform-"));
  try {
    const stagedInput = path.join(stageDir, "input.obj");
    fs.copyFileSync(selected.input, stagedInput); patchCoffSectionName(stagedInput);
    runWrapperTool(selected.tools.llvmObjcopy, [ ...selected.args, stagedInput, selected.output ], stageDir, "llvm-objcopy wrapper transform");
  } finally { fs.rmSync(stageDir, { recursive: true, force: true }); }
  boundedFile(selected.output, "Windows wrapper output");
  const after = inspectWindowsWrapper(selected.output, selected.tools, "output", selected.profile), outputPrefixes = Object.fromEntries(before.list.map(section =>
    [ section.name === INPUT_CRT ? OUTPUT_CRT : section.name, section.raw ]));
  const afterHashes = sectionHashes(selected.output, after.list, selected.tools, outputPrefixes);
  const beforeNames = new Set(before.list.map(section => section.name === INPUT_CRT ? OUTPUT_CRT : section.name)), afterNames = new Set(after.list.map(section => section.name));
  if (beforeNames.size !== afterNames.size || [ ...beforeNames ].some(name => !afterNames.has(name))) { throw new Error("Windows wrapper changed its section set"); }
  const expectedNames = new Set(Object.keys(beforeHashes).map(name => name === INPUT_CRT ? OUTPUT_CRT : name));
  if (expectedNames.size !== Object.keys(afterHashes).length || [ ...expectedNames ].some(name => !Object.hasOwn(afterHashes, name))) { throw new Error("Windows wrapper changed its section set"); }
  for (const [ name, hash ] of Object.entries(beforeHashes)) {
    const outputName = name === INPUT_CRT ? OUTPUT_CRT : name;
    if (!afterHashes[outputName] || hash.sha256 !== afterHashes[outputName].prefixSha256) { throw new Error("Windows wrapper changed section bytes: " + name); }
  }
  const afterSources = sourceHashes(selected.options.sourceFiles || []);
  if (JSON.stringify(beforeSources) !== JSON.stringify(afterSources)) { throw new Error("Windows wrapper source changed during transform"); }
  const imagesBefore = /** @type {Record<string, {bytes: number, sha256: string}>} */ ({}), imagesAfter = /** @type {Record<string, {bytes: number, sha256: string}>} */ ({});
  for (const symbol of IMAGE_SYMBOLS) {
    const beforeSection = before.imageSections[symbol], afterSection = after.imageSections[symbol];
    if (!beforeSection || !afterSection || !beforeHashes[beforeSection] || !afterHashes[afterSection]) { throw new Error("Windows wrapper image section hash is missing"); }
    imagesBefore[symbol] = { bytes: beforeHashes[beforeSection].bytes, sha256: beforeHashes[beforeSection].sha256 };
    imagesAfter[symbol] = { bytes: beforeHashes[beforeSection].bytes, sha256: afterHashes[afterSection].prefixSha256 };
  }
  if (JSON.stringify(imagesBefore) !== JSON.stringify(imagesAfter)) { throw new Error("Windows wrapper device image changed"); }
  if (fileHash(selected.input) !== inputSha256) { throw new Error("Windows wrapper input changed during transform"); }
  const manifest = { version: 1, kind: "windows-sycl-wrapper-transform", profile: selected.profile, gates: selected.gates,
    input: { path: selected.input, bytes: fs.statSync(selected.input).size, sha256: inputSha256 }, output: { path: selected.output, bytes: fs.statSync(selected.output).size, sha256: fileHash(selected.output) },
    sourceHashes: { before: beforeSources, after: afterSources }, sectionHashes: { before: beforeHashes, after: afterHashes }, imageHashes: { before: imagesBefore, after: imagesAfter },
    renamedSection: { from: INPUT_CRT, to: OUTPUT_CRT },
    plan: { command: selected.tools.llvmObjcopy, args: selected.args,
      sectionMetadataEdit: "COFF string-table entry only" }};
  if (selected.options.manifestPath) { writeJsonExclusive(selected.options.manifestPath, manifest); }
  return manifest;
}


module.exports = { profileGateNames, inspectWindowsWrapper, transformWindowsWrapper,
  extractSpecializationIds, verifyWindowsHostRetention, windowsDeviceLinkArgs, makeCompilerQuery, validateWindowsGpuConfig, resolveOneapiCompiler, windowsGpuGit, windowsGpuBuildEnvironment, windowsGpuSources, windowsGpuHostFlags, windowsGpuDeviceFlags,
  windowsGpuSourceFlags, windowsGpuCompileCommands, windowsHostSections, buildNativeWindowsGpu };
runPositionalCli(require.main === module, 2, "Usage: build-native-windows-gpu.js /absolute/sdk.json /new/output",
  undefined, (configFile, output) => buildNativeWindowsGpu(configFile, output));
