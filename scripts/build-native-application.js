"use strict";

// Shared Linux AOT controller producer, invoked explicitly by the native source builder.
// Engineering Mode never invokes it or pays the AOT/relink cost.
// Use a pinned, separately built Static Hermes; do not download or mutate toolchains here.
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const { spawnSync } = require("node:child_process"), tls = require("node:tls");
const { createHash } = require("node:crypto"), { isDeepStrictEqual } = require("node:util");
const { controllerBundleOptions, controllerAotCommand, verifyBundle,
  nativeApplicationRoot } = require("./native-bundle");
const { isPlainDirectory, checkCommand, runProducerCli, checkBuild, fileHash, sourceInputs, nativeSourceInputs,
  verifySourceInputs, readBuildJson, compilerIncludePaths, containsBuildPath, hashesMatch, isSha256, hasControlChar,
  isRecord } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const nativeResources = require("./native-resources");
const { admittedJitCacheTag, nativeJitCacheHeader, assertUniqueHcfIds } = require("./native-hcf");
const { nativeDependencies, auditNativeGlibc, auditNativeVersionNeeds, auditNativeSymbolFile } = require("./native-audit");
const { linuxGlibcBaseline } = require("./native-linux-sysroot");
const { gpuTable, gpuForwards } = require("./native-compiler-isolation");
const comgrSdk = require("./build-native-comgr-sdk"), { nativeIoInputs } = require("./build-native-io"),
  { boundedOutputExcerpt, compileNativeObjects, objectFailure } = require("./native-object-cache");

const { revision, promiseSha256 } = require("./pins").selectPin("git", "hermes");
/** @type {null | {repo: string, output: string, namespace: string,
 * commands: Array<{command: string, args: string[], source: string, object: string, depfile: string,
 * timeout: number, generatedInputs: string[], log: string}>, includeRoots: Set<string>}} */
let activeObjectBatch = null;

/** @param {string[]} args @param {string} source @param {string} output */
function linuxObjectIncludeRoots(args, source, output) {
  const roots = new Set(), outputRoot = path.resolve(output);
  for (const root of compilerIncludePaths(args)) {
    if (!path.isAbsolute(root)) { continue; }
    const selected = path.resolve(root);
    if (containsBuildPath(outputRoot, selected)) { continue; }
    roots.add(selected);
  }
  const sourceDirectory = path.dirname(path.resolve(source));
  if (!containsBuildPath(outputRoot, sourceDirectory)) { roots.add(sourceDirectory); }
  return [ ...roots ];
}

/** Output-local headers are explicit inputs; the source itself is staged by the cache helper. */
function controllerGeneratedInputs(/** @type {string} */ name, /** @type {string} */ output) {
  const files = [];
  if (name === "services") { files.push(path.join(output, "app-resources.inc")); }
  if (name === "tls") { files.push(path.join(output, "tls-roots.inc")); }
  if (name === "gpu-dispatch" || name === "gpu-forwards") { files.push(path.join(output, "gpu-table.h")); }
  if (name === "cuda-images") { files.push(path.join(output, "cuda-images.inc")); }
  if (name === "main") { files.push(path.join(output, "mom-jit-cache-tag.h")); }
  return files.filter(file => fs.existsSync(file));
}

/** Only Linux stages the NVML header under the output root. */
function linuxGeneratedCompileInputs(/** @type {string} */ source, /** @type {string} */ output) {
  const name = path.basename(source);
  if (name === "nvidia-metadata.cpp") { return [ path.join(output, "nvml", "nvml.h") ].filter(file => fs.existsSync(file)); }
  return name.endsWith(".cpp") ? controllerGeneratedInputs(name.slice(0, -4), output) : [];
}

/** Like run(), make inherited AOT test controls inert; compile batches also drop the AOT build-input selectors. */
function linuxCompileEnvironment() {
  const environment = { ...process.env };
  for (const name of [ "MOM_AOT_PROCESS_EXIT", "MOM_AOT_RUN_CONTROLLER", "MOM_AOT_CHILD_TASK", "MOM_AOT_BULK",
    "MOM_AOT_REJECTION", "MOM_AOT_PROGPOW", "MOM_AOT_FILE_FAULT", "MOM_AOT_FILE_FAULT_PATH",
    "MOM_AOT_CPU_CORE", "MOM_AOT_GPU_INPUTS", "MOM_AOT_IO_SDK", "MOM_AOT_NVML_HEADER", "MOM_AOT_OPENSSL_ROOT",
    "MOM_AOT_BUILD_ONLY" ]) { delete environment[name]; }
  environment["MOM_TEST_NO_POOL_NETWORK"] = "1";
  environment["NODE_TLS_REJECT_UNAUTHORIZED"] = "1";
  return environment;
}

/** Compile queued application objects from a fresh output through the shared content cache. */
function flushLinuxObjectBatch(batch = activeObjectBatch, compile = compileNativeObjects) {
  if (!batch) { return null; }
  if (batch === activeObjectBatch) { activeObjectBatch = null; }
  const { commands, output, repo, namespace, includeRoots } = batch;
  const result = compile({ repo, output, namespace, commands,
    environment: linuxCompileEnvironment(), jobs: 1, includeRoots: [ ...includeRoots ], finalize: true,
    liveObjects: commands.map(command => command.object) });
  if (!Array.isArray(result.objects) || result.objects.length !== commands.length) { throw new Error("Native object cache returned an incomplete Linux batch"); }
  // Retain every log before reporting the failures.
  const objects = result.objects.map((object, index) => {
    const command = commands[index];
    ensure(command && path.resolve(object.object) === path.resolve(command.object) && path.resolve(object.depfile) === path.resolve(command.depfile),
      "Native object cache returned an unexpected Linux output path");
    fs.writeFileSync(command.log, String(object.stdout || "") + String(object.stderr || ""), { flag: "wx" });
    return { source: command.source, log: command.log, command: command.command, args: command.args, object: object.object, depfile: object.depfile,
      status: object.status, cacheHit: object.cacheHit, objectSha256: object.objectSha256, depfileSha256: object.depfileSha256 };
  });
  const failure = objectFailure("Native Linux object compile failed",
    result.objects.map((object, index) => ({ log: commands[index]?.log || "", result: object })));
  if (failure) { throw failure; }
  const summary = { namespace, cacheRoot: result.cacheRoot, ninja: result.ninja, cacheHits: result.cacheHits,
    cacheMisses: result.cacheMisses, objects };
  fs.writeFileSync(path.join(output, "object-cache.json"), JSON.stringify(summary, null, 2) + "\n", { flag: "wx" });
  return summary;
}

/** Optional metadata uses the same reviewed NVML header as the static CUDA adapter. Freeze verified bytes before
 * compilation; production packages no SDK, only uses the system driver. @param {unknown} file */
function nvmlMetadataInput(file) {
  if (file === undefined) { return null; }
  if (typeof file !== "string" || !path.isAbsolute(file) || Array.from(file).some((char) => char.charCodeAt(0) < 32)) { throw new Error("Select an absolute NVML metadata header"); }
  const stat = fs.statSync(file);
  if (!stat.isFile() || stat.size < 1 || stat.size > (2 << 20)) { throw new Error("NVML metadata header must be a bounded regular file"); }
  const data = fs.readFileSync(file), sha256 = createHash("sha256").update(data).digest("hex");
  if (sha256 !== "5a9ed049520b02354b74280f3a1e83b27292cf9f7958beb227461c0bc8676b99") { throw new Error("NVML metadata header does not match the reviewed 12.9.79 input"); }
  return { source: file, sha256, data };
}

/** @param {string} command @param {string[]} args @param {string} output @param {number} [expectedStatus]
 * @param {NodeJS.ProcessEnv} [extraEnv] @param {string} [cwd] @param {typeof spawnSync} [spawn] */
function run(command, args, output, expectedStatus = 0, extraEnv = {}, cwd = process.cwd(), spawn = spawnSync) {
  if (activeObjectBatch && args.includes("-c")) {
    const sourceIndex = args.indexOf("-c"), outputIndex = args.indexOf("-o");
    const source = args[sourceIndex + 1], object = args[outputIndex + 1];
    if (!source || outputIndex < 0 || !object) { throw new Error("Incomplete queued Linux object compile"); }
    const depfile = object + ".d";
    const compileArgs = [ ...args.slice(0, outputIndex), "-MD", "-MF", depfile, ...args.slice(outputIndex) ];
    const roots = linuxObjectIncludeRoots(args, source, activeObjectBatch.output);
    for (const root of roots) { activeObjectBatch.includeRoots.add(root); }
    activeObjectBatch.commands.push({ command, args: compileArgs, source, object, depfile, timeout: 120000,
      generatedInputs: linuxGeneratedCompileInputs(source, activeObjectBatch.output), log: output });
    return "";
  }
  const result = spawn(command, args, { cwd, encoding: "utf8", timeout: 120000, maxBuffer: 8 << 20,
    env: { ...process.env, MOM_AOT_PROCESS_EXIT: undefined, MOM_AOT_RUN_CONTROLLER: undefined,
      MOM_AOT_CHILD_TASK: undefined, MOM_AOT_BULK: undefined, MOM_AOT_REJECTION: undefined, MOM_AOT_PROGPOW: undefined,
      MOM_AOT_FILE_FAULT: undefined, MOM_AOT_FILE_FAULT_PATH: undefined, ...extraEnv,
      MOM_TEST_NO_POOL_NETWORK: "1", NODE_TLS_REJECT_UNAUTHORIZED: "1" }});
  fs.writeFileSync(output, (result.stdout || "") + (result.stderr || ""));
  if (result.error || result.signal || result.status !== expectedStatus) {
    const excerpt = boundedOutputExcerpt(result.stdout, result.stderr);
    throw new Error(`${command} failed (exit ${result.status}, signal ${result.signal}, expected ${expectedStatus}); see ${output}${excerpt}`, { cause: result.error });
  }
  return result.stdout;
}

/** Large static compiler archives have a large demangled symbol table. Preserve it directly
 * rather than hitting a child stdout buffer cap or treating a truncated audit as a pass.
 * @param {string} executable @param {string} output @param {string[]} [requiredSymbols] */
function auditSymbols(executable, output, requiredSymbols = []) {
  const fd = fs.openSync(output, "wx");
  try {
    const result = spawnSync("nm", [ "-gC", executable ], { stdio: [ "ignore", fd, fd ], timeout: 120000 });
    checkCommand(result, `Symbol audit failed: ${output}`);
  } finally { fs.closeSync(fd); }
  auditNativeSymbolFile(output, requiredSymbols);
}

/** The application always executes maintained mom.js, never a test entry. @param {string} repo */
function controllerEntry(repo) { return `require(${JSON.stringify(path.join(repo, "mom.js"))});\n`; }

// WSL2's DXG thunk (the librocdxg family runtime/driver-library.cpp admits there) finds ROCr's HSA entries with
// dlsym(RTLD_DEFAULT); a missing one makes it dlopen libhsa-runtime64.so.1 RTLD_GLOBAL, a second, host ROCr. Export
// the statically linked ROCr's whole public HSA API (hsa_*, including hsa_amd_* and hsa_ext_*), so a newer thunk
// finds what it needs too. Every defined hsa_* symbol of that archive is declared in its public headers (226 in ROCm
// 7.1.1), and no other linked archive defines one.
const wslRocdxgExports = "-Wl,--export-dynamic-symbol=hsa_*";

/** Derive the complete factory set from maintained dispatch declarations, not a parallel list.
 * A real application must link every supported graph and must not inherit a probe's main wrapper.
 * @param {string} source @param {{defaultCompiler?: unknown, flags: string[], links: string[]}} inputs */
function nativeApplicationGpu(source, inputs) {
  const factories = [ ...source.matchAll(/^extern "C" const mom::runtime::GpuTable\* (mom_native_gpu_[a-z0-9_]+)\(\);$/gm) ].map((match) => match[1] || "");
  ensure(factories.length && factories.length <= 64 && new Set(factories).size === factories.length &&
    factories.length === (source.match(/extern "C" const mom::runtime::GpuTable/g) || []).length,
  "Unrecognized maintained native GPU factory declarations");
  const keys = factories.map((name) => name.replace("mom_native_gpu_", "").replaceAll("_", "-"));
  ensure(typeof inputs.defaultCompiler === "string" && keys.includes(inputs.defaultCompiler) &&
    ![ ...inputs.flags, ...inputs.links ].some((flag) => flag.includes("--wrap=main")),
  "Native application needs an explicit linked default compiler and no main wrapper");
  return { factories, definitions: [ "-DMOM_NATIVE_GPU_DEFAULT=" + JSON.stringify(inputs.defaultCompiler),
    ...factories.map((name) => "-DMOM_NATIVE_GPU_" + name.replace("mom_native_gpu_", "").toUpperCase()) ],
  // Driver-only loading is application policy, never an optional SDK manifest setting.
  linkFlags: [ "-Wl,--wrap=dlopen", "-Wl,--wrap=dlerror", "-Wl,--wrap=dlsym,--wrap=dlvsym",
    wslRocdxgExports, ...factories.map(name => "-Wl,--undefined=" + name) ]};
}

/** Static SYCL runtimes must initialize before regular-priority image registrations. Keep
 * their original library closure before the image-bearing objects; a linker group resolves
 * circular references without moving registrations ahead of their owning runtime's lifetime.
 * @param {{flags: string[], libraries: string[], links: string[], objects: {object: string}[], sdkObjects?: {object: string}[]}} inputs */
function nativeGpuLinkArgs(inputs) {
  // The full Level Zero loader has constructor-only context objects. A normal archive
  // search discards them and leaves zeInit with null state, despite a successful link.
  const links = [ ...inputs.libraries, ...inputs.links ].flatMap(flag => path.basename(flag) === "libze_loader.a" ?
    [ "-Wl,--push-state,--whole-archive", flag, "-Wl,--pop-state" ] : [ flag ]);
  return [ ...inputs.flags.filter((flag) => flag.startsWith("--ld-path=") || flag.startsWith("-Wl,")),
    "-Wl,--start-group", ...links, ...(inputs.sdkObjects || []).map((item) => item.object),
    ...inputs.objects.map((item) => item.object), "-Wl,--end-group" ];
}

/** Retain a path-bound map of the application link. Pass the map path as one literal
 * linker argument so commas or spaces in the output root are not parsed by the compiler driver.
 * @param {string} output @param {string[]} args */
function nativeApplicationLinkPlan(output, args) {
  const map = path.join(output, "controller-native.map");
  return { args: [ "-Xlinker", "-Map=" + map, ...args ], map };
}

/** Both CUDA graphs must bind the exact image files selected for the shared application table.
 * @param {unknown} receipt @param {Record<string, string>} inputs @param {string} profile */
function verifyCudaImageReceiptInputs(receipt, inputs, profile) {
  ensure(isRecord(receipt), `Native ${profile} GPU receipt does not bind the admitted CUDA image bundle`);
  const record = /** @type {{sdkInputs?: Record<string, unknown>, cudaImages?: unknown}} */ (receipt), files = record.sdkInputs;
  const include = Object.keys(inputs).find(file => file.endsWith(".inc"));
  ensure(include && Object.keys(inputs).length === 2 && Object.hasOwn(inputs, include + ".json") &&
    record.cudaImages === include && isRecord(files) &&
    !Object.entries(inputs).some(([ file, sha256 ]) => files[file] !== sha256),
  `Native ${profile} GPU receipt does not bind the admitted CUDA image bundle`);
}

/** Resolve a source-admitted bundle from the final SDK's exact two-file hash claim. The reader is injectable only for
 * unit fixtures; production always uses the maintained reader. @param {string} repo @param {unknown} value
 * @param {(file: string, repo: string) => {files: Record<string, string>}} [read] */
function nativeApplicationCudaImages(repo, value, read = require("./native-cuda-images").cudaImageInputs) {
  if (value === undefined) { return null; }
  if (!isRecord(value)) { throw new Error("Native application requires an exact CUDA image hash map"); }
  const files = /** @type {Record<string, unknown>} */ (value), names = Object.keys(files);
  const include = names.find(file => path.isAbsolute(file) && file.endsWith(".inc"));
  ensure(include && names.length === 2 && Object.hasOwn(files, include + ".json") &&
    !Object.values(files).some(hash => typeof hash !== "string" || !/^[0-9a-f]{64}$/.test(hash)),
  "Native application requires the CUDA include and adjacent sidecar hashes");
  const admitted = read(include, repo);
  ensure(isDeepStrictEqual(files, admitted.files) && hashesMatch(admitted.files),
    "Native application CUDA image files differ from source admission");
  return { include, files: admitted.files };
}

/** Hash every absolute linked file while replacing transport-specific library search paths.
 * @param {string[]} links @returns {{files:string[], linkPlan:string[]}} */
function nativeApplicationLinkCacheInputs(links) {
  if (!Array.isArray(links) || links.length > 32768 || links.some(token => typeof token !== "string" || !token.length || token.length > 4096 ||
      hasControlChar(token))) { throw new Error("Invalid native JIT link closure"); }
  const files = [], linkPlan = [];
  let searchIndex = 0;
  /** @param {string | undefined} directory */ const admitSearchDirectory = directory => {
    ensure(typeof directory === "string" && path.isAbsolute(directory) && path.resolve(directory) === directory,
      "Native application link search path must be an absolute canonical directory");
    let stat;
    try { stat = fs.lstatSync(directory); } catch { throw new Error("Native application link search directory is missing: " + directory); }
    ensure(isPlainDirectory(stat) && fs.realpathSync(directory) === directory,
      "Native application link search path must be a canonical directory: " + directory);
  };
  for (let index = 0; index < links.length; index++) {
    const token = links[index] || "";
    if (token.startsWith("-L")) {
      const directory = token === "-L" ? links[++index] : token.slice(2);
      admitSearchDirectory(directory);
      linkPlan.push("-L", "@link-search/" + searchIndex++);
    } else if (path.isAbsolute(token)) {
      linkPlan.push("@link/" + files.length);
      files.push(token);
    } else { linkPlan.push(token); }
  }
  return { files, linkPlan };
}

/** A final application may consume only source-bound Core and factory objects. Older proof
 * receipts deliberately need a rebuild, not a newly stamped digest of unproven cached code.
 * @param {string} repo @param {string} cpuCore
 * @param {{objects: {object: string}[], receipts?: unknown, sdkObjects?: unknown, libraries?: unknown, links?: unknown, cudaImageInputs?: unknown}} inputs @param {string[]} factories
 * @param {Parameters<typeof nativeApplicationCudaImages>[2]} [readImages] */
function nativeApplicationInputs(repo, cpuCore, inputs, factories, readImages) {
  const images = nativeApplicationCudaImages(repo, inputs.cudaImageInputs, readImages), imageFactories = new Set();
  const core = readBuildJson(path.join(path.dirname(cpuCore), "inputs.json"));
  verifySourceInputs(core?.sourceState, nativeSourceInputs(repo, "cpu"), "Native Core");
  if (core.objectSha256 !== fileHash(cpuCore)) { throw new Error("Native Core artifact differs from its source receipt"); }
  // The final link is also an admission boundary: a direct caller cannot bring a host-tuned Core.
  if (core.portable !== true) { throw new Error("Native application requires a portable Core; rebuild it with scripts/build-native-core.js"); }
  ensure(Array.isArray(inputs.receipts) && inputs.receipts.length === factories.length &&
    !inputs.receipts.some(file => typeof file !== "string" || !path.isAbsolute(file)),
  "Native application requires source receipts for every GPU factory");
  const current = nativeSourceInputs(repo, "gpu"), remaining = new Set(factories), objects = new Set(inputs.objects.map(row => row.object));
  if (objects.size !== inputs.objects.length) { throw new Error("Native GPU objects must be unique source-bound factories"); }
  const hcfObjects = /** @type {string[]} */ ([]);
  const graphs = inputs.receipts.map(file => {
    const receipt = readBuildJson(file);
    ensure(receipt && typeof receipt.factory === "string" && remaining.delete(receipt.factory) && objects.delete(receipt.object),
      "Native GPU factory receipt is duplicated, unknown or not a selected object");
    verifySourceInputs(receipt.sourceState, current, "Native GPU");
    if (receipt.objectSha256 !== fileHash(receipt.object)) { throw new Error("Native GPU object differs from its source receipt"); }
    if (receipt.factory.startsWith("mom_native_gpu_acpp_")) { hcfObjects.push(receipt.object); }
    ensure(receipt.cudaImages === undefined || (images && [ "mom_native_gpu_dpcpp", "mom_native_gpu_acpp_cuda" ].includes(receipt.factory)),
      "Image-mode CUDA factory requires its matching shared application image bundle");
    if (images && [ "mom_native_gpu_dpcpp", "mom_native_gpu_acpp_cuda" ].includes(receipt.factory)) {
      verifyCudaImageReceiptInputs(receipt, images.files, receipt.factory);
      imageFactories.add(receipt.factory);
    }
    const comgr = receipt.factory === "mom_native_gpu_acpp_hip" ? nativeComgrLinkInputs(receipt, inputs) : undefined;
    return { factory: receipt.factory, objectSha256: receipt.objectSha256, ...(comgr ? { comgr } : {}) };
  });
  if (hcfObjects.length) { assertUniqueHcfIds(hcfObjects); }
  if (images && imageFactories.size !== 2) { throw new Error("Shared CUDA images require both source-bound CUDA factories"); }
  if (objects.size) { throw new Error("Native application objects must contain only source-bound GPU factories; runtime helpers are compiled automatically"); }
  // SDK objects have a distinct role from maintained application sources. Hash them across
  // the link too; never let an extra cached MoM helper hide among admitted factory objects.
  if (!Array.isArray(inputs.sdkObjects) || inputs.sdkObjects.length > 64) { throw new Error("Native application requires an explicit bounded SDK object list"); }
  const sdkPaths = new Set();
  const sdk = inputs.sdkObjects.map(row => {
    if (!row || typeof row.object !== "string" || row.object.length > 4096 || !path.isAbsolute(row.object) ||
        hasControlChar(row.object) ||
        sdkPaths.has(row.object) || inputs.objects.some(item => item.object === row.object)) { throw new Error("Invalid or duplicate native SDK object"); }
    sdkPaths.add(row.object);
    return { object: row.object, sha256: fileHash(row.object) };
  });
  const libraries = inputs.libraries === undefined ? [] : inputs.libraries, links = inputs.links === undefined ? [] : inputs.links;
  if (!Array.isArray(libraries) || libraries.some(file => typeof file !== "string" || !path.isAbsolute(file)) ||
      !Array.isArray(links) || links.some(file => typeof file !== "string")) { throw new Error("Invalid native JIT link closure"); }
  const linkInputs = nativeApplicationLinkCacheInputs(links);
  const jitCacheTag = admittedJitCacheTag(repo, "linux-x64", {
    library: libraries, link: linkInputs.files,
    sdk: sdk.map(row => row.object), gpu: inputs.objects.map(row => row.object),
  }, linkInputs.linkPlan);
  return { core: core.objectSha256, portableCore: true, graphs, sdk, jitCacheTag, ...(images ? { cudaImages: images } : {}) };
}

/** A verified producer at GPU compilation is insufficient if the final SDK silently links another COMGR. Bind that
 * receipt and the graph's consumed archive to exactly one final archive token, revalidating the source producer before
 * AND after the application link. @param {unknown} value @param {{libraries?: unknown, links?: unknown}} sdk
 * @param {typeof comgrSdk.comgrSdkInputs} [read] */
function nativeComgrLinkInputs(value, sdk, read = comgrSdk.comgrSdkInputs) {
  const record = /** @type {{comgr?: {receipt?: unknown, receiptSha256?: unknown, archive?: unknown, sha256?: unknown}, sdkInputs?: Record<string, string>}} */ (value);
  const claim = record?.comgr;
  ensure(claim && typeof claim.receipt === "string" && path.isAbsolute(claim.receipt) &&
    typeof claim.archive === "string" && path.isAbsolute(claim.archive) && isSha256(claim.sha256) &&
    isSha256(claim.receiptSha256) &&
    [ sdk.libraries, sdk.links ].every(values => Array.isArray(values) && values.every(token => typeof token === "string")),
  "Native HIP graph requires a complete COMGR producer and final SDK link claim");
  const component = read(claim.receipt);
  ensure(component.archive === claim.archive && component.files[claim.archive] === claim.sha256 &&
    component.files[claim.receipt] === claim.receiptSha256 && record.sdkInputs?.[claim.archive] === claim.sha256 &&
    record.sdkInputs?.[claim.receipt] === claim.receiptSha256,
  "Native HIP COMGR provenance differs from its consumed SDK inputs");
  const tokens = [ .../** @type {string[]} */ (sdk.libraries), .../** @type {string[]} */ (sdk.links)
    .flatMap(flag => flag.startsWith("-Wl,") ? flag.slice(4).split(",") : [ flag ]) ];
  const archives = tokens.filter(token => path.basename(token) === "libamd_comgr.a");
  if (archives.length !== 1 || archives[0] !== claim.archive) { throw new Error("Final native SDK must link exactly the source-receipted COMGR archive"); }
  return { ...claim };
}

/** Controller-only build inputs never invalidate Engineering/Core/kernel caches. Freeze both maintained runtime code
 * and its compilation recipe so a mid-build edit cannot be stamped as current merely because the final JavaScript
 * bundle and GPU objects still match. @param {string} repo */
function nativeApplicationBuildInputs(repo) {
  return sourceInputs(repo, [ "runtime" ], [ "package.json", "package-lock.json", "scripts/build-native-application.js", "scripts/native-bundle.js",
    "scripts/native-resources.js", "scripts/native-compiler-isolation.js", "scripts/native-audit.js", "scripts/build-source-inputs.js",
    "scripts/build-native-io.js", "scripts/build-environment.js", "scripts/native-object-cache.js", "scripts/native-hcf.js",
    "scripts/native-linux-sysroot.js", "sycl/cuda-images.cpp", "sycl/cuda-images.h" ]);
}

/** @param {string[]} args */
function main(args) {
  const application = args.pop() === "--app";
  const [ sourceArg, buildArg, outputArg ] = args;
  ensure(process.platform === "linux" && application && sourceArg && buildArg && args.length <= 3 && !args.some((arg) => arg.startsWith("--")),
    "Usage (Linux): node scripts/build-native-application.js <Hermes source> <Hermes build> [output parent] --app");
  if (!process.env["MOM_AOT_CPU_CORE"] || !process.env["MOM_AOT_GPU_INPUTS"] || !process.env["MOM_AOT_IO_SDK"] || process.env["MOM_AOT_BUILD_ONLY"] !== "1") {
    throw new Error("Application build requires the full CPU/GPU/I/O SDK inputs and MOM_AOT_BUILD_ONLY=1");
  }
  const ioRoot = process.env["MOM_AOT_IO_SDK"], io = nativeIoInputs(ioRoot);
  const nvml = nvmlMetadataInput(process.env["MOM_AOT_NVML_HEADER"]), source = path.resolve(sourceArg),
    build = path.resolve(buildArg);
  const output = fs.mkdtempSync(path.join(path.resolve(outputArg || os.tmpdir()), "mom-aot-"));
  if (nvml) {
    fs.mkdirSync(path.join(output, "nvml"));
    fs.writeFileSync(path.join(output, "nvml/nvml.h"), nvml.data, { flag: "wx" });
    fs.writeFileSync(path.join(output, "nvml-metadata-input.json"), JSON.stringify({ source: nvml.source, sha256: nvml.sha256 }) + "\n", { flag: "wx" });
  }
  console.log(`Native application build: ${output}`);
  ensure(run("git", [ "-C", source, "rev-parse", "HEAD" ], path.join(output, "revision.log")).trim() === revision,
    `Expected Static Hermes revision ${revision}`);
  const changed = run("git", [ "-C", source, "diff", "--name-only", "HEAD" ], path.join(output, "toolchain-changed.log")).trim();
  const promiseSource = "lib/InternalJavaScript/01-Promise.js";
  ensure(changed === promiseSource && createHash("sha256").update(fs.readFileSync(path.join(source, promiseSource))).digest("hex") === promiseSha256,
    "Apply only runtime/hermes-host-rejections.patch to the pinned Hermes source and rebuild its static runtime");
  run("git", [ "-C", source, "diff", "HEAD" ], path.join(output, "toolchain-diff.log"));
  const cache = fs.readFileSync(path.join(build, "CMakeCache.txt"), "utf8");
  ensure(/^HERMESVM_INTERNAL_JAVASCRIPT_NATIVE:BOOL=ON$/m.test(cache),
    "Rebuild Hermes with HERMESVM_INTERNAL_JAVASCRIPT_NATIVE=ON (no interpreted builtin JavaScript)");
  const repo = path.resolve(__dirname, ".."), policy = fs.readFileSync(path.join(repo, "GPU-CONFIG.md"));
  fs.writeFileSync(path.join(output, "app-resources.inc"), nativeResources([{ name: "GPU-CONFIG.md", data: policy }]) +
    `static constexpr std::string_view kEmbeddedPolicyPath = ${JSON.stringify(path.posix.join(nativeApplicationRoot("linux"), "GPU-CONFIG.md"))};\n`);
  const appResources = [{ name: "GPU-CONFIG.md", bytes: policy.length, sha256: createHash("sha256").update(policy).digest("hex") }];
  const cpuCore = process.env["MOM_AOT_CPU_CORE"];
  if (!path.isAbsolute(cpuCore) || !fs.existsSync(cpuCore)) { throw new Error("Missing native CPU proof object"); }
  const gpuManifest = process.env["MOM_AOT_GPU_INPUTS"];
  const provenance = readBuildJson(path.join(path.dirname(cpuCore), "inputs.json"));
  if (provenance.gpu !== true || !Array.isArray(provenance.objects) ||
      provenance.objects.some((/** @type {string} */ file) => file.includes("gpu-unavailable"))) {
    throw new Error("GPU controller cannot include CPU-proof stubs; build Core with --gpu");
  }
  const gpuInputs = readBuildJson(gpuManifest);
  if (gpuInputs.version !== 1 || !Array.isArray(gpuInputs.objects) || !gpuInputs.objects.length ||
      ![ gpuInputs.flags, gpuInputs.libraries, gpuInputs.links ].every((values) => Array.isArray(values) && values.every((value) => typeof value === "string")) ||
      gpuInputs.objects.some((/** @type {{object: string}} */ item) => !path.isAbsolute(item.object) || !fs.existsSync(item.object))) {
    throw new Error("Missing maintained GPU build inputs");
  }
  const applicationGpu = nativeApplicationGpu(fs.readFileSync(path.join(repo, "runtime/gpu-dispatch.cpp"), "utf8"), gpuInputs);
  const sourceFreshness = nativeApplicationInputs(repo, cpuCore, gpuInputs, applicationGpu.factories);
  fs.writeFileSync(path.join(output, "mom-jit-cache-tag.h"), nativeJitCacheHeader(sourceFreshness.jitCacheTag), { flag: "wx" });
  const verifyCopiedCudaImages = () => {
    ensure(fs.readFileSync(path.join(output, "mom-jit-cache-tag.h"), "utf8") === nativeJitCacheHeader(sourceFreshness.jitCacheTag),
      "Generated native JIT cache identity changed during application compilation");
    const images = sourceFreshness.cudaImages;
    ensure(!images || fileHash(path.join(output, "cuda-images.inc")) === images.files[images.include],
      "Shared CUDA image copy changed during application compilation");
  };
  const runtimeState = nativeApplicationBuildInputs(repo);
  const opensslRoot = path.resolve(process.env["MOM_AOT_OPENSSL_ROOT"] || "build/cache/native-openssl-3.5.9");
  for (const archive of [ "libssl.a", "libcrypto.a" ]) {
    if (!fs.existsSync(path.join(opensslRoot, "lib", archive))) {
      throw new Error(`Missing pinned static OpenSSL; set MOM_AOT_OPENSSL_ROOT (${archive})`);
    }
  }
  const openssl = path.join(opensslRoot, "bin", "openssl");
  ensure(/^OpenSSL 3\.5\.9\b/.test(run(openssl, [ "version" ], path.join(output, "openssl-version.log"))),
    "Native TLS probe requires pinned OpenSSL 3.5.9");
  const entry = path.join(output, "entry.js");
  fs.writeFileSync(entry, controllerEntry(repo));
  const bundle = path.join(output, "controller.js");
  // Exported admission helpers are also used on SDK-free QA hosts; only a build needs the bundler.
  const esbuild = require("esbuild");
  const bundled = esbuild.buildSync(controllerBundleOptions(entry, bundle, false, "linux"));
  fs.writeFileSync(path.join(output, "source-graph.json"), JSON.stringify(bundled.metafile, null, 2) + "\n");
  const cSource = path.join(output, "controller.c");
  const aot = controllerAotCommand(path.join(build, "bin", "shermes"), bundle, cSource);
  run(aot.command, aot.args, path.join(output, "aot.log"), 0, {}, aot.cwd);
  const includes = [ path.join(source, "include"), path.join(build, "lib", "config"), io.include ];
  const profile = String(gpuInputs.defaultCompiler || "default").replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 48) || "default";
  activeObjectBatch = { repo, output, namespace: `linux/controller/app-${profile}`, commands: [], includeRoots: new Set() };
  const object = path.join(output, "controller.o");
  // Intel's driver need not inherit a distro compiler's PIE default. All host objects must
  // remain relocatable when the final executable explicitly enables ASLR below.
  run(process.env["CC"] || "cc", [ "-std=gnu11", "-O2", "-fPIC", "-DNDEBUG", "-fno-strict-aliasing",
    "-fno-strict-overflow", ...includes.flatMap((dir) => [ "-I", dir ]),
    "-c", cSource, "-o", object ], path.join(output, "compile.log"));
  const cxx = gpuInputs.cxx || process.env["CXX"] || "c++";
  const jsi = path.join(source, "API", "jsi"), sslFlags = [ "-isystem", path.join(opensslRoot, "include") ];
  const hostIncludes = [ ...includes, path.join(source, "API"), jsi, path.join(source, "public") ].flatMap(dir => [ "-isystem", dir ]);
  /** All controller TUs use the same codegen and warnings; each keeps its own include order. */
  function compileRuntime(/** @type {string} */ name, /** @type {string[]} */ flags) {
    const object = path.join(output, name + ".o");
    run(cxx, [ "-std=c++17", "-O2", "-fPIC", "-DNDEBUG", "-Wall", "-Wextra", "-Werror", ...flags,
      "-c", path.join(repo, "runtime", name + ".cpp"), "-o", object ], path.join(output, name + ".log"));
    return object;
  }
  const host = compileRuntime("host", [ "-DMOM_NATIVE_RUNTIME", ...hostIncludes ]);
  const processObjects = [ "process", "main", "services", "nvidia-metadata" ].map(name => compileRuntime(name, [
    ...(name === "services" ? [ "-DMOM_EMBEDDED_APP_RESOURCES", "-I", output ] : []),
    ...(name === "main" ? [ "-DMOM_NATIVE_ACPP_CACHE", "-I", output ] : []),
    ...(name === "nvidia-metadata" && nvml ? [ "-DMOM_NATIVE_NVML_METADATA", "-I", path.join(output, "nvml") ] : []),
    ...hostIncludes, ...sslFlags ]));
  const loop = compileRuntime("event-loop", [ "-isystem", jsi, ...sslFlags, "-isystem", io.include ]);
  fs.writeFileSync(path.join(output, "tls-roots.inc"),
    `static constexpr char kTlsRoots[] = ${JSON.stringify(tls.rootCertificates.join("\n"))};\n`);
  const crypto = compileRuntime("tls", [ "-I", output, ...sslFlags ]),
    executable = path.join(output, "controller-native"), applicationObjects = [];
  const api = fs.readFileSync(path.join(repo, "sycl/lib.h"), "utf8");
  fs.writeFileSync(path.join(output, "gpu-table.h"), gpuTable(api, applicationGpu.factories[0] || "").header);
  fs.writeFileSync(path.join(output, "gpu-forwards.cpp"), gpuForwards(api));
  for (const name of [ "gpu-dispatch", "gpu-forwards", "driver-library", "compiler-gate" ]) {
    const input = path.join(name === "gpu-forwards" ? output : path.join(repo, "runtime"), name + ".cpp");
    const object = path.join(output, `${name}.o`);
    run(cxx, [ "-std=c++20", "-O2", "-fPIC", ...applicationGpu.definitions, "-I", repo, "-I", output, "-c", input, "-o", object ], path.join(output, `${name}.log`));
    applicationObjects.push(object);
  }
  if (sourceFreshness.cudaImages) {
    const images = sourceFreshness.cudaImages, include = path.join(output, "cuda-images.inc");
    fs.copyFileSync(images.include, include, fs.constants.COPYFILE_EXCL);
    if (fileHash(include) !== images.files[images.include]) { throw new Error("Shared CUDA image copy changed before application compilation"); }
    const object = path.join(output, "cuda-images.o");
    run(cxx, [ "-std=c++20", "-O2", "-fPIC", "-ffunction-sections", "-fdata-sections", "-I", output,
      "-c", path.join(repo, "sycl/cuda-images.cpp"), "-o", object ], path.join(output, "cuda-images.log"));
    applicationObjects.push(object);
  }
  const objectCache = flushLinuxObjectBatch();
  verifyCopiedCudaImages();
  // No DT_RELR (-z pack-relative-relocs): it adds a GLIBC_ABI_DT_RELR need that glibc < 2.36 refuses to load.
  const linkArgs = [ "-pie", "-Wl,--gc-sections", "-static-libstdc++", "-static-libgcc", object, host, loop, crypto, ...processObjects, ...applicationObjects,
    ...applicationGpu.linkFlags, cpuCore, ...nativeGpuLinkArgs(gpuInputs),
    path.join(build, "lib", "libhermesvmlean_a.a"), path.join(build, "jsi", "libjsi.a"),
    path.join(build, "public", "hermes", "Public", "libhermesPublic.a"),
    path.join(build, "external", "boost", "boost_1_86_0", "libs", "context", "libboost_context.a"),
    path.join(opensslRoot, "lib", "libssl.a"), path.join(opensslRoot, "lib", "libcrypto.a"),
    // librt: shm_open lives there before glibc 2.34; newer glibc keeps it as a compatibility stub.
    ...io.libraries, "-lm", "-ldl", "-lpthread", "-lrt" ];
  const linkPlan = nativeApplicationLinkPlan(output, linkArgs);
  fs.writeFileSync(path.join(output, "link-inputs.json"), JSON.stringify({ cxx, args: [ ...linkPlan.args, "-o", executable ],
    linkMap: linkPlan.map }, null, 2) + "\n");
  run(cxx, [ ...linkPlan.args, "-o", executable ], path.join(output, "link.log"));
  const stat = fs.lstatSync(linkPlan.map);
  if (!stat.isFile() || !stat.size) { throw new Error("Native application link did not emit a regular nonempty link map"); }
  const linkMap = { path: linkPlan.map, bytes: stat.size, sha256: fileHash(linkPlan.map) };
  verifyCopiedCudaImages();
  if (!isDeepStrictEqual(io, nativeIoInputs(ioRoot))) { throw new Error("Native I/O SDK changed during compilation"); }
  ensure(isDeepStrictEqual(sourceFreshness, nativeApplicationInputs(repo, cpuCore, gpuInputs, applicationGpu.factories)),
    "Native Core/GPU artifacts changed during compilation");
  verifySourceInputs(runtimeState, nativeApplicationBuildInputs(repo), "Native controller build");
  const fresh = esbuild.buildSync(controllerBundleOptions(entry, bundle, true, "linux"));
  verifyBundle(fresh.outputFiles?.[0]?.contents || new Uint8Array(), fs.readFileSync(bundle));
  if (fileHash(path.join(repo, "GPU-CONFIG.md")) !== appResources[0]?.sha256) { throw new Error("Embedded GPU policy changed during compilation"); }
  const needed = nativeDependencies(run("readelf", [ "-d", executable ], path.join(output, "dependencies.log")), { cudaDriver: true });
  auditSymbols(executable, path.join(output, "runtime-symbols.log"), [ ...applicationGpu.factories, "__wrap_dlopen",
    ...(sourceFreshness.cudaImages ? [ "mom_cuda_images_select_embedded" ] : []) ]);
  const versions = run("readelf", [ "--version-info", executable ], path.join(output, "versions.log")),
    glibc = auditNativeGlibc(versions, linuxGlibcBaseline);
  auditNativeVersionNeeds(versions);
  fs.writeFileSync(path.join(output, "result.json"), JSON.stringify({ revision, needed, bytes: fs.statSync(executable).size,
    gpuManifest, cpuCore, appResources, nvmlMetadataSha256: nvml?.sha256 || null,
    application, entrypoint: "mom.js", gpuFactories: applicationGpu.factories, glibc, sourceFreshness, linkMap,
    applicationInputs: runtimeState, ioSdk: io, objectCache,
    buildOnly: true, scope: "Original AOT controller + maintained Core/GPU sources; NOT executed or qualified" }, null, 2) + "\n");
  console.log("Native GPU controller built; NOT executed. Verify fresh device ownership before a bounded run.");
}

module.exports = { controllerGeneratedInputs, nvmlMetadataInput, controllerEntry, run, nativeApplicationGpu, nativeGpuLinkArgs, nativeApplicationLinkPlan, nativeApplicationInputs, nativeApplicationLinkCacheInputs, nativeApplicationBuildInputs, nativeComgrLinkInputs,
  nativeApplicationCudaImages, verifyCudaImageReceiptInputs, flushLinuxObjectBatch, linuxCompileEnvironment };
runProducerCli(require.main === module, undefined, main);
