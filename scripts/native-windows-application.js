"use strict";

// Full-application admission shared by Windows planning and final source freshness checks.
// This module compiles nothing, loads no GPU driver, and never accepts a partial factory set.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const { buildScopes, hasBuildScope, isPlainDirectory, isPlainFile, checkBuild, canonicalBuildDirectory,
  canonicalBuildFile, hasBuildDirectoryEntries, hasExactBuildFields, hasExactBuildFields: exact, fileHash,
  readAtMost, readBuildBytes, readBuildJsonSnapshot, readCanonicalBuildJson, nativeSourceInputs,
  verifySourceInputs, verifyHashes, sameBuildIdentity, boundedInteger, boundedArray, absolutePath,
  sha256Text, gpuProfilesSorted, isRecord, isSha256 } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { windowsHostSdkCatalog } = require("./fetch-native-sdk-sources"),
  handoffs = require("./build-local-native-windows-support-command"),
  { safeRelative, walkTree, defaultWindowsNativeLibraryPolicy } = require("./prepare-native-windows-sdk"),
  catalog = require("../runtime/windows-intel-runtime.json");
const { nativeApplicationGpu } = require("./build-native-application");
const { isStaticArchive, auditNativeSymbols } = require("./native-audit");
const { coffSectionPayloads } = require("./native-compiler-isolation");
const { windowsDpcppSdkInputs } = require("./native-windows-dpcpp-component");
const { cudaKernelSources } = require("./native-gpu-build");
const nativeCudaImages = require("./native-cuda-images"),
  { admittedJitCacheTag, assertUniqueHcfIds } = require("./native-hcf");
const { StringDecoder } = require("node:string_decoder"), { createHash } = require("node:crypto");

/** @typedef {{core: string, gpuReceipts: string[], defaultCompiler: string,
 * gpuHandoffs?: Array<{profile: string, receiptSha256: string, configSha256: string, handoffSha256: string}>,
 * tools: {llvmObjcopy: string, llvmAr: string},
 * sdk: {libraries: string[], wholeArchives: string[], objects: string[], includeRoots: string[], nvmlHeader: string, hipDriverLibrary: string, dpcppComponent?: string, hostComponent?: string, nvrtcSdk?: string, cudaImages?: string}}} WindowsApplication */

const embeddedCudaProfiles = new Set([ "dpcpp", "acpp-cuda" ]);
const staticNvrtcArchiveStems = new Set([ "nvrtc_static", "nvrtc-builtins_static", "nvptxcompiler_static" ]);
const staticNvrtcInputs = new Set([ "nvrtc.h", "nvptxcompiler.h", "nvrtc-headers.inc" ]);
/** @typedef {{compiled?: Array<{file?: string, flags?: unknown}>,
 * sdkInputs?: Record<string, string>, profile?: string}} CudaImageGraphEvidence */

function isStaticNvrtcArchive(/** @type {string} */ file) {
  const basename = path.basename(file).toLowerCase(), stem = basename.replace(/^lib/, "").replace(/\.(?:a|lib)$/i, "");
  return staticNvrtcArchiveStems.has(stem);
}

/** Require each maintained CUDA factory to prove it compiled the selected image cohort, instead of trusting only the
 * application-level descriptor. @param {CudaImageGraphEvidence} graph @param {Record<string, string>} imageFiles */
function requireEmbeddedCudaReceipt(graph, imageFiles) {
  ensure(boundedArray(graph.compiled, 0, 256) && isRecord(graph.sdkInputs), "Embedded CUDA factory receipt lacks compiled-image evidence");
  for (const source of cudaKernelSources) {
    const rows = graph.compiled.filter((row) => row && row.file === source), row = rows[0];
    if (rows.length !== 1 || !row || !Array.isArray(row.flags) || !row.flags.includes("-DMOM_EMBEDDED_CUDA_IMAGES") ||
        row.flags.some((/** @type {unknown} */ flag) => typeof flag !== "string" ||
          flag.startsWith("-DMOM_STATIC_NVRTC") || flag.startsWith("-DMOM_EMBEDDED_NVRTC_HEADERS") ||
          /nvrtc-headers\.inc/i.test(flag))) {
      throw new Error(`Embedded CUDA factory ${graph.profile} did not compile ${source} with the image-only route`);
    }
  }
  for (const [ file, hash ] of Object.entries(imageFiles)) {
    if (graph.sdkInputs[file] !== hash) { throw new Error(`Embedded CUDA factory ${graph.profile} did not consume the selected image cohort: ${file}`); }
  }
  for (const input of Object.keys(graph.sdkInputs)) {
    ensure(!staticNvrtcInputs.has(path.basename(input).toLowerCase()) && !isStaticNvrtcArchive(input),
      `Embedded CUDA factory ${graph.profile} has a static NVRTC dependency: ${input}`);
  }
}

function rejectStaticNvrtcArchives(/** @type {string[]} */ archives) {
  ensure(!archives.some(isStaticNvrtcArchive), "Embedded CUDA images cannot be mixed with static NVRTC libraries");
}

function usesEmbeddedCudaImages(/** @type {CudaImageGraphEvidence} */ graph) {
  return Array.isArray(graph.compiled) && graph.compiled.some((row) =>
    Array.isArray(row?.flags) && row.flags.includes("-DMOM_EMBEDDED_CUDA_IMAGES"));
}

/** @param {unknown} value @param {string} label @param {number} maximum @param {boolean} [empty] @returns {string[]} */
function paths(value, label, maximum, empty = false) {
  if (!Array.isArray(value) || (!empty && !value.length) || value.length > maximum || value.some(item => !absolutePath(item)) || new Set(value).size !== value.length) { throw new Error("Invalid Windows application " + label); }
  return value;
}

/** Validate only explicit, literal build inputs before creating output or invoking tools.
 * @param {unknown} value @param {string} root @returns {WindowsApplication} */
function validateWindowsApplication(value, root) {
  const app = /** @type {WindowsApplication} */ (value);
  const keys = [ "core", "defaultCompiler", "gpuReceipts", "sdk", "tools" ];
  if (!app || (!hasExactBuildFields(app, keys) && !hasExactBuildFields(app, [ ...keys, "gpuHandoffs" ])) ||
      !absolutePath(app.core) || !/\.lib$/i.test(app.core)) { throw new Error("Invalid Windows application Core/descriptor"); }
  paths(app.gpuReceipts, "GPU receipts", 64);
  const policy = nativeApplicationGpu(fs.readFileSync(path.join(root, "runtime/gpu-dispatch.cpp"), "utf8"), { defaultCompiler: app.defaultCompiler, flags: [], links: []});
  if (Object.hasOwn(app, "gpuHandoffs")) {
    const profiles = policy.factories.map(factory => factory.slice("mom_native_gpu_".length).replaceAll("_", "-"));
    ensure(gpuPinsValid(app.gpuHandoffs, profiles), "Windows application GPU handoffs must pin every maintained profile exactly once");
  }
  if (!app.tools || !hasExactBuildFields(app.tools, [ "llvmAr", "llvmObjcopy" ]) || Object.values(app.tools).some(file => !absolutePath(file))) { throw new Error("Invalid Windows application LLVM tools"); }
  const sdk = app.sdk;
  const sdkKeys = Object.keys(sdk || {}).sort(), sdkShape = sdkKeys.filter(key => ![ "dpcppComponent", "hostComponent", "nvrtcSdk", "cudaImages" ].includes(key)).join(",");
  if (!sdk || sdkShape !== "hipDriverLibrary,includeRoots,libraries,nvmlHeader,objects,wholeArchives" ||
      Object.hasOwn(sdk, "dpcppComponent") && !absolutePath(sdk.dpcppComponent) ||
      Object.hasOwn(sdk, "hostComponent") && !absolutePath(sdk.hostComponent) ||
      Object.hasOwn(sdk, "nvrtcSdk") && !absolutePath(sdk.nvrtcSdk) ||
      Object.hasOwn(sdk, "cudaImages") && (!absolutePath(sdk.cudaImages) || path.extname(sdk.cudaImages) !== ".inc") ||
      Object.hasOwn(sdk, "cudaImages") && Object.hasOwn(sdk, "nvrtcSdk") ||
      !absolutePath(sdk.nvmlHeader) || path.basename(sdk.nvmlHeader).toLowerCase() !== "nvml.h" ||
      !absolutePath(sdk.hipDriverLibrary) || !/\.lib$/i.test(sdk.hipDriverLibrary)) { throw new Error("Invalid Windows application SDK"); }
  for (const name of [ "libraries", "wholeArchives" ]) {
    if (paths(Reflect.get(sdk, name), name, 512, Object.hasOwn(sdk, "dpcppComponent")).some(file => !/\.(?:lib|a)$/i.test(file))) { throw new Error("Windows application SDK requires static archives"); }
  }
  if (paths(sdk.objects, "SDK objects", 64, true).some(file => !/\.(?:obj|o)$/i.test(file))) { throw new Error("Windows application SDK requires COFF objects"); }
  paths(sdk.includeRoots, "SDK include roots", 32);
  const libraries = [ ...sdk.libraries, ...sdk.wholeArchives, sdk.hipDriverLibrary ];
  if (new Set(libraries).size !== libraries.length) { throw new Error("Duplicate Windows application SDK archive"); }
  return app;
}

/** Verify a complete immutable file cohort. Hash receipts too, so replacing metadata during
 * compilation cannot silently substitute a second build. @param {Record<string, string>} files */
function verifyWindowsApplicationFiles(files) { verifyHashes(files, "Windows application input changed: "); }

/** Quote literal linker response-file tokens, not cmd.exe commands. In particular, ordinary Windows path separators
 * stay literal; only quotes and a trailing backslash run need escape. @param {string[]} args */
function windowsResponseFile(args) {
  ensure(boundedArray(args, 0, 8192) && !args.some(arg => typeof arg !== "string" || arg.length > 16384 ||
  /[\0\r\n]/.test(arg)),
  "Invalid Windows linker response tokens");
  return args.map(arg => '"' + arg.replace(/(\\*)"/g, '$1$1\\"').replace(/(\\+)$/, "$1$1") + '"').join("\r\n") + "\r\n";
}

/** Full static GPU/compiler links have large text maps, not large individual symbol lines. Audit a stable regular file
 * with bounded storage instead of reading hundreds of MiB into the controller heap. Never truncate inspection or skip
 * symbols after a size threshold. @param {string} file @param {RegExp} forbidden @param {string[]} [required] */
function auditWindowsLinkMap(file, forbidden, required = []) {
  if (!boundedArray(required, 0, 32) || new Set(required).size !== required.length ||
      required.some(name => typeof name !== "string" || !/^[A-Za-z0-9_?@$%.]{1,4096}$/.test(name))) { throw new Error("Invalid required Windows link symbols"); }
  const missing = new Set(required), fd = fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK);
  try {
    const before = fs.fstatSync(fd, { bigint: true });
    if (!before.isFile() || before.size < 1n || before.size > 512n * 1024n * 1024n) { throw new Error("Windows link map is not a bounded regular file"); }
    const chunk = Buffer.allocUnsafe(64 << 10), decoder = new StringDecoder("utf8"), hash = createHash("sha256");
    const pattern = new RegExp(forbidden.source, forbidden.flags.replace(/[gy]/g, ""));
    let pending = "", bytes = 0n, lines = 0, maxLineBytes = 0;
    /** @param {string} line */ const inspect = line => {
      const length = Buffer.byteLength(line);
      if (length > 1 << 20) { throw new Error("Windows link map symbol line exceeds bounds"); }
      auditNativeSymbols(line);
      // LLD's map retains MSVC mangling. Match outer namespace roots only; SYCL's
      // nested graph::node types are legitimate and must not be mistaken for Node.js.
      if (/@(?:node|v8)@@/.test(line)) { throw new Error("Unexpected Node/V8/N-API symbols in Windows link map"); }
      if (pattern.test(line)) { throw new Error("Windows link map contains a forbidden shim or intrinsic helper"); }
      // Match a real public-symbol row, never map commentary, literals or a private prefix.
      const linked = missing.size ? line.match(/^\s*[0-9a-f]{4}:[0-9a-f]{8,16}\s+(\S+)\s+[0-9a-f]{16}(?:\s|$)/i)?.[1] : undefined;
      if (linked) { missing.delete(linked); }
      maxLineBytes = Math.max(maxLineBytes, length); lines++;
    };
    for (;;) {
      const size = fs.readSync(fd, chunk, 0, chunk.length, null); if (!size) { break; }
      bytes += BigInt(size); if (bytes > before.size) { throw new Error("Windows link map grew during audit"); }
      hash.update(chunk.subarray(0, size)); pending += decoder.write(chunk.subarray(0, size));
      let start = 0, end;
      while ((end = pending.indexOf("\n", start)) >= 0) { inspect(pending.slice(start, end)); start = end + 1; }
      pending = pending.slice(start);
      if (Buffer.byteLength(pending) > 1 << 20) { throw new Error("Windows link map symbol line exceeds bounds"); }
    }
    pending += decoder.end(); if (pending) { inspect(pending); }
    const after = fs.fstatSync(fd, { bigint: true });
    if (bytes !== before.size || before.size !== after.size || before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs) { throw new Error("Windows link map changed during audit"); }
    if (missing.size) { throw new Error("Windows link omits required adapter symbols: " + [ ...missing ].join(", ")); }
    return { bytes: Number(bytes), sha256: hash.digest("hex"), lines, maxLineBytes };
  } finally { fs.closeSync(fd); }
}

/** Admit current-source Core and all original Windows GPU object graphs. Guest-side absolute paths in a Core receipt
 * are historical provenance; the exported sibling archive is matched by content, never by restamping the receipt after
 * transfer between build hosts. @param {WindowsApplication} value @param {string} root */
function windowsApplicationInputs(value, root) {
  const app = validateWindowsApplication(value, root), { cudaImages: imagePath, ...sdkDescriptor } = app.sdk,
    selected = windowsDpcppSdkInputs(sdkDescriptor), sdk = selected.link;
  const embeddedImages = imagePath ? nativeCudaImages.cudaImageInputs(imagePath, root) : null;
  if (embeddedImages) { rejectStaticNvrtcArchives([ ...sdk.libraries, ...sdk.wholeArchives ]); }
  const files = /** @type {Record<string, string>} */ ({ ...selected.files });
  for (const [ file, hash ] of Object.entries(embeddedImages?.files || {})) {
    if (Object.hasOwn(files, file) && files[file] !== hash) { throw new Error("Windows CUDA image input conflicts with an admitted SDK component: " + file); }
    files[file] = hash;
  }
  /** @param {string} file @param {string} [expected] */ const admit = (file, expected) => {
    const hash = fileHash(file);
    ensure(expected === undefined || (isSha256(expected) && hash === expected), "Windows application component hash differs: " + file);
    files[file] = hash;
  };
  /** @param {string} file @param {number} [maximum] */ const admitJson = (file, maximum) => {
    const { value, sha256 } = readBuildJsonSnapshot(file, maximum);
    files[file] = sha256;
    return value;
  };
  const core = admitJson(path.join(path.dirname(app.core), "inputs.json"));
  verifySourceInputs(core.sourceState, nativeSourceInputs(root, "cpu"), "Windows application Core");
  if (core.target !== "win32" || core.gpu !== true || core.portable !== true || core.archive?.stubs !== false ||
      !isStaticArchive(app.core) || core.archive?.sha256 !== core.objectSha256 || !Number.isSafeInteger(core.archive?.coffTableCount) || core.archive.coffTableCount < 1 ||
      core.archive.coffTableCount !== core.archive.machineCount || core.archive.machineCount !== core.archive.x64MachineCount) { throw new Error("Windows application requires a complete portable x64 Core archive"); }
  admit(app.core, core.objectSha256);
  const policy = nativeApplicationGpu(fs.readFileSync(path.join(root, "runtime/gpu-dispatch.cpp"), "utf8"), { defaultCompiler: app.defaultCompiler, flags: [], links: []});
  const remaining = new Set(policy.factories), current = nativeSourceInputs(root, "gpu"), objects = [], graphs = [], hcfObjects = [], embeddedProfiles = new Set(),
    gpuHandoffMode = Object.hasOwn(app, "gpuHandoffs"), gpuHandoffPins = app.gpuHandoffs || [];
  if (app.gpuReceipts.length !== remaining.size) { throw new Error("Windows application requires every maintained GPU profile"); }
  for (const file of app.gpuReceipts) {
    const receiptSha256 = gpuHandoffMode ? fileHash(file) : "", matchingPins = gpuHandoffMode ? gpuHandoffPins.filter(pin => pin.receiptSha256 === receiptSha256) : [],
      pin = matchingPins[0], handoff = pin ? windowsGpuHandoffInputs(file, pin) : null,
      graph = handoff?.graph || (gpuHandoffMode ? null : admitJson(file, 16 << 20));
    ensure(!gpuHandoffMode || handoff, "Windows application GPU receipt has no matching pinned handoff");
    if (gpuHandoffMode && matchingPins.length !== 1) { throw new Error("Windows application GPU receipt does not have exactly one handoff pin"); }
    for (const [ member, hash ] of Object.entries(handoff?.files || {})) {
      if (Object.hasOwn(files, member) && files[member] !== hash) { throw new Error("Windows GPU handoff conflicts with an admitted application input: " + member); }
      files[member] = hash;
    }
    if (handoff) { admit(file, receiptSha256); }
    ensure(remaining.delete(graph.factory) && graph.factory === "mom_native_gpu_" + String(graph.profile).replaceAll("-", "_") &&
      absolutePath(graph.isolation) && boundedArray(graph.objects, 1, 128),
    "Invalid or duplicate Windows application GPU factory");
    verifySourceInputs(graph.sourceState, current, "Windows application GPU");
    const isolated = admitJson(graph.isolation, 16 << 20);
    if (!matchesGpuIsolation(graph, isolated)) { throw new Error("Windows GPU isolation receipt differs from selected graph"); }
    for (const row of graph.objects) {
      if (!absolutePath(row.path) || !/\.obj$/i.test(row.path)) { throw new Error("Invalid Windows GPU object path"); }
      coffSectionPayloads(row.path); admit(row.path, row.sha256); objects.push(row.path);
      if (graph.profile.startsWith("acpp-")) { hcfObjects.push(row.path); }
    }
    ensure(isRecord(graph.sdkInputs) && Object.keys(graph.sdkInputs).length <= 16384 && absolutePath(graph.configFile),
      "Missing Windows GPU SDK/recipe inputs");
    for (const [ input, hash ] of Object.entries(graph.sdkInputs)) {
      ensure(absolutePath(input) && isSha256(hash || ""), "Invalid Windows GPU SDK input");
      if (!handoff) { admit(input, hash); }
    }
    if (embeddedCudaProfiles.has(graph.profile)) {
      if (embeddedImages) {
        requireEmbeddedCudaReceipt(graph, embeddedImages.files);
        embeddedProfiles.add(graph.profile);
      } else if (usesEmbeddedCudaImages(graph)) {
        throw new Error("Embedded CUDA factory receipts require the matching sdk.cudaImages cohort");
      }
    }
    admit(graph.configFile, graph.configSha256);
    graphs.push({ factory: graph.factory, receipt: file, receiptSha256: files[file] });
  }
  ensure(!embeddedImages || ![ ...embeddedCudaProfiles ].some(profile => !embeddedProfiles.has(profile)),
    "Windows application requires embedded CUDA images in both dpcpp and acpp-cuda factories");
  const allObjects = [ ...objects, ...sdk.objects ];
  if (hcfObjects.length) { assertUniqueHcfIds(hcfObjects); }
  if (new Set(allObjects.map(file => fs.realpathSync(file))).size !== allObjects.length) { throw new Error("Duplicate Windows application/SDK object"); }
  const libraries = [ ...sdk.libraries, ...sdk.wholeArchives, app.sdk.hipDriverLibrary ];
  if (new Set(libraries.map(file => file.toLowerCase())).size !== libraries.length) { throw new Error("Duplicate Windows application SDK archive"); }
  for (const file of libraries) {
    if (!isStaticArchive(file)) { throw new Error("Windows application SDK library is not a regular archive"); } admit(file, files[file]);
  }
  for (const file of sdk.objects) { coffSectionPayloads(file); }
  for (const file of [ ...sdk.objects, app.sdk.nvmlHeader, ...Object.values(app.tools) ]) { admit(file, files[file]); }
  if (embeddedImages) { verifyWindowsApplicationFiles(embeddedImages.files); }
  const jitCacheTag = admittedJitCacheTag(root, "windows-x64", { library: sdk.libraries,
    whole: sdk.wholeArchives, driver: [ app.sdk.hipDriverLibrary ], sdk: sdk.objects, gpu: objects });
  return { core: app.core, objects, graphs, files, jitCacheTag, definitions: policy.definitions };
}

const intelRoot = "/opt/intel/oneapi/compiler/2026.2", systemLib = "/usr/lib/x86_64-linux-gnu";
const maxBytes = 512 << 20, maxHandoffBytes = 8 << 20, maxGraphBytes = 16 << 20;
/** @type {(value:unknown)=>value is Record<string,any>} */
const record = isRecord;

/** The static DPC++ descriptor has a narrower import set than the final application.
 * @param {unknown} llvmDescriptor @param {{io:unknown,hermes:unknown}} support
 * @param {{artifacts:Record<string,string>}} hermesAot @param {string} toolRoot @param {string[]} [allowedImports] */
function controllerInputs(llvmDescriptor, { io, hermes }, hermesAot, toolRoot, allowedImports = [
  "advapi32.dll", "cfgmgr32.dll", "dbghelp.dll", "kernel32.dll", "ntdll.dll", "ole32.dll", "oleaut32.dll",
  "setupapi.dll", "shell32.dll", "shlwapi.dll", "version.dll" ]) {
  return { llvmDescriptor, io, hermes, hermesAot,
    tools: { shermaot: hermesAot.artifacts["compiler"], llvmReadobj: path.join(toolRoot, "llvm-readobj") },
    allowedImports };
}

/** CI adds the transfer pins after validating the same five GPU graphs.
 * @param {string} core @param {string[]} gpuReceipts @param {string} bin @param {string} cudaRoot
 * @param {string} hipInclude @param {string} hipDriverLibrary @param {string} dpcppComponent
 * @param {string} hostComponent @param {string} cudaImages @param {unknown[]} [gpuHandoffs] */
function applicationInputs(core, gpuReceipts, bin, cudaRoot, hipInclude, hipDriverLibrary,
  dpcppComponent, hostComponent, cudaImages, gpuHandoffs) {
  const cudaInclude = path.join(cudaRoot, "include");
  return { core, gpuReceipts, ...(gpuHandoffs ? { gpuHandoffs } : {}),
    defaultCompiler: "dpcpp", tools: { llvmAr: path.join(bin, "llvm-ar"), llvmObjcopy: path.join(bin, "llvm-objcopy") },
    sdk: { libraries: [], wholeArchives: [], objects: [], includeRoots: [ cudaInclude, hipInclude ],
      nvmlHeader: path.join(cudaInclude, "nvml.h"), hipDriverLibrary, dpcppComponent, hostComponent, cudaImages }};
}

/** Keep workspace tools ahead of ambient PATH and load only the selected DPC++ and Intel runtimes.
 * @param {string} dpcpp @param {string} intel @param {string} llvm @param {string[]} [localBins] */
function dpcppEnvironment(dpcpp, intel, llvm, localBins) {
  const bin = path.join(dpcpp, "bin"), intelBin = path.join(intel, "bin"),
    bins = localBins ? [ ...localBins, intelBin, bin, llvm ] : [ bin, intelBin, llvm, "/usr/local/bin" ];
  return { PATH: [ ...new Set([ ...bins, "/usr/bin", "/bin" ]) ].join(":"),
    LD_LIBRARY_PATH: [ path.join(dpcpp, "lib"), path.join(intel, "lib"), systemLib ].join(":") };
}

/** @param {any} graph @param {string} profile @param {string} config @param {string} hash */
function matchesGpuReceipt(graph, profile, config, hash) {
  return graph.version === 1 && graph.profile === profile && graph.configFile === config &&
    graph.factory === "mom_native_gpu_" + profile.replaceAll("-", "_") &&
    isSha256(graph.configSha256) && graph.configSha256 === hash;
}

/** Freeze one descriptor and its pathname through a bounded read, including nanosecond timestamps.
 * @param {string} file @param {number} limit @param {string} label
 * @param {(actual:string,expected:string)=>boolean} [samePath] */
function boundedBytes(file, limit, label, samePath = (a, b) => a === b) {
  const inspect = () => fs.lstatSync(file, { bigint: true, throwIfNoEntry: false }), before = inspect();
  if (!before?.isFile() || before.nlink !== 1n || before.size < 1n || before.size > BigInt(limit) ||
      !samePath(fs.realpathSync(file), file)) {
    throw new Error(label + " is missing, aliased or unbounded; expected a bounded canonical regular file: " + file);
  }
  const matches = (/** @type {fs.BigIntStats | undefined} */ stat) => stat && sameBuildIdentity(before, stat, false),
    flags = fs.constants, fd = fs.openSync(file, flags.O_RDONLY | flags.O_NONBLOCK | (flags.O_NOFOLLOW || 0));
  try {
    if (!matches(fs.fstatSync(fd, { bigint: true }))) { throw new Error(label + " changed while opening: " + file); }
    const data = readAtMost(fd, limit + 1);
    ensure(BigInt(data.length) === before.size && matches(fs.fstatSync(fd, { bigint: true })) &&
      matches(inspect()) && samePath(fs.realpathSync(file), file),
    label + " changed during its bounded read: " + file);
    return data;
  } finally { fs.closeSync(fd); }
}

/** Keep the bare CLR transport offline and independent of user and system Git configuration.
 * @param {NodeJS.ProcessEnv} env */
function hiprtcEnvironment(env) {
  const clean = Object.fromEntries(Object.entries(env).filter(([ key ]) => !key.startsWith("GIT_")));
  return { ...clean, GIT_ALLOW_PROTOCOL: "file", GIT_ATTR_NOSYSTEM: "1", GIT_CONFIG_GLOBAL: "/dev/null",
    GIT_CONFIG_NOSYSTEM: "1", GIT_NO_LAZY_FETCH: "1", GIT_NO_REPLACE_OBJECTS: "1", GIT_OPTIONAL_LOCKS: "0",
    GIT_TERMINAL_PROMPT: "0" };
}

/** Clone exactly the pinned commit. Each adapter supplies its own process runner.
 * @param {string} bare @param {string} output @param {string} revision
 * @param {(args:string[],label:string)=>string} git */
function checkoutHiprtc(bare, output, revision, git) {
  ensure(git([ "-C", bare, "rev-parse", "--verify", revision + "^{commit}" ], "source pin").trim() === revision,
    "The selected ROCm CLR bare source does not contain the pinned HIPRTC revision");
  git([ "clone", "--shared", "--no-checkout", "--", bare, output ], "source clone");
  git([ "-C", output, "checkout", "--detach", revision ], "source checkout");
  ensure(git([ "-C", output, "rev-parse", "HEAD" ], "pinned source check").trim() === revision,
    "Windows HIPRTC checkout differs from its pinned ROCm CLR source revision");
}

/** @param {string} source @param {string} descriptorFile @param {string} hipInclude @param {string} comgrResult
 * @param {string} resources @param {string} llvmAr @param {string} output */
function hiprtcConfig(source, descriptorFile, hipInclude, comgrResult, resources, llvmAr, output) {
  return { source, descriptorFile, hipInclude, comgrResult, deviceReceipt: path.join(resources, "result.json"),
    deviceInstall: path.join(resources, "install"), llvmAr, output };
}

/** @param {{bytes:number,url:string}} archive @param {string} output @param {number} seconds */
function cudartArgs(archive, output, seconds) {
  return [ "--fail", "--show-error", "--location", "--proto", "=https", "--proto-redir", "=https",
    "--max-redirs", "5", "--retry", "3", "--connect-timeout", "15", "--max-time", String(seconds),
    "--max-filesize", String(archive.bytes), "--output", output, archive.url ];
}

/** @typedef {{profile:string,receiptSha256:string,configSha256:string,handoffSha256:string}} GpuPins */

/** Only the incoming transport has a bundle pin. The sealed application binds the extracted files.
 * @param {unknown} pins @param {readonly string[]} profiles @param {boolean} [incoming] */
function gpuPinsValid(pins, profiles, incoming = false) {
  const keys = [ "configSha256", "handoffSha256", "profile", "receiptSha256" ];
  if (incoming) { keys.push("bundleSha256"); }
  return Array.isArray(pins) && pins.length === profiles.length && pins.every(pin =>
    isRecord(pin) && exact(pin, keys) && typeof pin["profile"] === "string" &&
    profiles.includes(pin["profile"]) && keys.every(key => key === "profile" || isSha256(pin[key]))) &&
    new Set(pins.map(pin => pin.profile)).size === profiles.length;
}

/** Read the original graph and bind every transported file to its position in that graph.
 * @param {string} root @param {string} profile @param {GpuPins} [pins] */
function windowsGpuPayload(root, profile, pins) {
  const output = path.join(root, "output"), isolatedRoot = path.join(output, "isolated"),
    receipt = path.join(output, "result.json"), isolation = path.join(isolatedRoot, "result.json"), configFile = path.join(root, "config.json");
  for (const dir of [ root, output, isolatedRoot ]) { canonicalBuildDirectory(dir, "Windows GPU handoff"); }
  const graphRecord = readCanonicalBuildJson(receipt, maxGraphBytes, "Windows GPU factory receipt"), graph = graphRecord.value;
  checkBuild(!pins || graphRecord.sha256 === pins.receiptSha256, "Windows GPU factory receipt differs from its external pin");
  const config = readCanonicalBuildJson(configFile, 4 << 20, "Windows GPU profile configuration");
  checkBuild((!pins || config.sha256 === pins.configSha256) && config.value.profile === profile,
    "Windows GPU configuration differs from its external pin");
  checkBuild(matchesGpuReceipt(graph, profile, configFile, config.sha256) && graph.isolation === isolation &&
    boundedArray(graph.objects, 1, 128) && isRecord(graph.sdkInputs) && Object.keys(graph.sdkInputs).length <= 16384 &&
    Object.entries(graph.sdkInputs).every(([ file, hash ]) => absolutePath(file) && isSha256(hash)),
  "Windows GPU handoff pins differ from its factory receipt");
  checkBuild(Object.keys(graph.sdkInputs).length > 0, "Windows GPU handoff omits its SDK input cohort");
  const isolated = readCanonicalBuildJson(isolation, maxGraphBytes, "Windows GPU isolation receipt");
  const files = [
    { path: receipt, bytes: graphRecord.identity.size, sha256: graphRecord.sha256, role: "factory receipt" },
    { path: isolation, bytes: isolated.identity.size, sha256: isolated.sha256, role: "isolation receipt" },
    { path: configFile, bytes: config.identity.size, sha256: config.sha256, role: "profile configuration" },
  ];
  const names = new Set(), isolatedNames = [ "result.json" ];
  let selectedBytes = files.reduce((sum, row) => sum + row.bytes, 0);
  for (const row of graph.objects) {
    const name = typeof row?.path === "string" ? path.basename(row.path) : "";
    checkBuild(/^object-[0-9]{4}\.obj$/i.test(name) && row.path === path.join(isolatedRoot, name) &&
      !names.has(name.toLowerCase()) && isSha256(row.sha256), "Windows GPU object is duplicated or outside its exact output directory");
    names.add(name.toLowerCase()); isolatedNames.push(name);
    const stat = canonicalBuildFile(row.path, "Windows GPU isolated object", maxBytes);
    selectedBytes += stat.size;
    checkBuild(selectedBytes <= maxBytes && stat.size === row.bytes && fileHash(row.path) === row.sha256,
      "Windows GPU handoff payload differs from the bounded factory receipt: " + name);
    files.push({ path: row.path, bytes: stat.size, sha256: row.sha256, role: "isolated object" });
  }
  const inventory = files.map(row => ({ path: path.relative(root, row.path).split(path.sep).join("/"), bytes: row.bytes, sha256: row.sha256 }))
    .sort((a, b) => a.path < b.path ? -1 : a.path > b.path ? 1 : 0);
  return { graph, config: config.value, isolated: isolated.value, files, inventory, isolatedNames, selectedBytes,
    graphSha256: graphRecord.sha256, configSha256: config.sha256, isolationSha256: isolated.sha256 };
}

/** @param {any} graph @param {any} isolated */
function matchesGpuIsolation(graph, isolated) {
  return isolated.prefix === "mom_" + graph.profile.replaceAll("-", "_") + "_gpu_" &&
    isDeepStrictEqual(isolated.entryPoints, [ graph.factory ]) && JSON.stringify(isolated.outputs) === JSON.stringify(graph.objects) &&
    [ "nonDirectivePayloadsPreserved", "nonDirectiveMetadataPreserved", "comdatSelectionPreserved", "associativeXdataPreserved",
      "linkerDirectiveReferencesPreserved", "externalUndefinedImportsPreserved", "privateUndefinedReferencesRenamed" ]
      .every(key => isolated.checks?.[key] === true) && isolated.checks.oldCollisionDefinitions === 0 && isolated.checks.oldCollisionReferences === 0;
}

/** @param {string} receiptFile @param {GpuPins} expected */
function windowsGpuHandoffInputs(receiptFile, expected) {
  checkBuild(absolutePath(receiptFile) && exact(expected, [ "profile", "receiptSha256", "configSha256", "handoffSha256" ]) &&
    gpuProfilesSorted.includes(expected.profile) && [ expected.receiptSha256, expected.configSha256, expected.handoffSha256 ].every(isSha256),
  "Windows GPU handoff needs exact profile and external SHA-256 pins");
  const output = path.dirname(receiptFile), root = path.dirname(output), handoffPath = path.join(root, "handoff.json");
  checkBuild(receiptFile === path.resolve(root, "output", "result.json"), "Windows GPU handoff receipt is outside its exact output/result.json location");
  const { graph, inventory, isolatedNames, files } = windowsGpuPayload(root, expected.profile, expected);
  const { value: handoff, sha256 } = readCanonicalBuildJson(handoffPath, maxHandoffBytes, "Windows GPU handoff receipt");
  checkBuild(sha256 === expected.handoffSha256 &&
    exact(handoff, [ "format", "profile", "files", "sdkInputs", "buildOnly", "executed", "publicationQualified" ]) &&
    handoff.format === "mom-windows-gpu-handoff-v1" && handoff.profile === expected.profile &&
    hasBuildScope(handoff, buildScopes.buildOnly) &&
    isDeepStrictEqual(handoff.sdkInputs, graph.sdkInputs) && isDeepStrictEqual(Object.keys(handoff.sdkInputs), Object.keys(graph.sdkInputs).sort()),
  "Windows GPU handoff receipt differs from its external pin or factory SDK map");
  checkBuild(isDeepStrictEqual(handoff.files, inventory), "Windows GPU handoff file inventory differs from the exact factory cohort");
  checkBuild(hasBuildDirectoryEntries(root, [ "config.json", "handoff.json", "output" ]) &&
    hasBuildDirectoryEntries(output, [ "isolated", "result.json" ]) &&
    hasBuildDirectoryEntries(path.join(output, "isolated"), isolatedNames),
  "Windows GPU handoff bundle has extra, missing or substituted members");
  const hashes = Object.fromEntries(files.map(row => [ row.path, row.sha256 ]));
  hashes[handoffPath] = sha256;
  return { profile: expected.profile, graph, files: hashes, handoffFile: handoffPath, handoffSha256: sha256 };
}

/** @param {string} root */
function windowsHostSdkPins(root) {
  const hash = (/** @type {string} */ name) => {
    const file = path.join(root, name + ".json");
    const stat = canonicalBuildFile(file, "Windows host-SDK metadata", 8 << 20);
    return sha256Text(readBuildBytes(file, 8 << 20, stat));
  };
  return { resultSha256: hash("result"), descriptorSha256: hash("sdk"), filesSha256: hash("files"),
    overlaySha256: hash("vfs-overlay") };
}

/** @param {ReturnType<typeof windowsHostSdkPins>} pins */
function validHostSdkPins(pins) {
  return exact(pins, [ "resultSha256", "descriptorSha256", "filesSha256", "overlaySha256" ]) &&
    Object.values(pins).every(isSha256);
}

/** Local LLVM supplies the admitted snapshot hashes. CI hashes the restored thin tools.
 * @param {string} root @param {{lldLink:string,llvmNm:string}} tools @param {typeof fileHash} [hash]
 * @param {{lldLink:string,llvmNm:string}} [snapshot] */
function llvmTools(root, tools, hash = fileHash, snapshot) {
  const clangCl = path.join(root, "bin/icx-cl");
  return { clangCl: { path: clangCl, sha256: hash(clangCl) },
    lldLink: { path: tools.lldLink, sha256: snapshot?.lldLink ?? hash(tools.lldLink), linkTarget: "lld" },
    llvmNm: { path: tools.llvmNm, sha256: snapshot?.llvmNm ?? hash(tools.llvmNm) },
    clangResourceInclude: path.join(root, "lib/clang/23/include") };
}

/** Property order binds the original and recomposed LLVM state byte for byte.
 * @param {string} windowsSdkRoot @param {ReturnType<typeof windowsHostSdkPins>} windowsSdkPins
 * @param {string} hermesRoot @param {string} handoffSha256
 * @param {Parameters<typeof llvmTools>[1]} tools @param {typeof fileHash} [hash] */
function llvmDescriptorInput(windowsSdkRoot, windowsSdkPins, hermesRoot, handoffSha256, tools, hash) {
  const hermesExpectation = /** @type {const} */ ({ kind: "hermes", handoffSha256 });
  return { windowsSdkRoot, windowsSdkPins, hermesRoot, hermesExpectation, tools: llvmTools(intelRoot, tools, hash) };
}

/** Validate the explicit link-order policy before opening any of its input paths.
 * @param {unknown} value @returns {{msvcLibraries:string[],ucrtLibraries:string[],importLibraries:string[]}} */
function validateWindowsLlvmLibraryPolicy(value) {
  const groups = [ "msvcLibraries", "ucrtLibraries", "importLibraries" ];
  if (!exact(value, groups)) { throw new Error("Windows LLVM library policy must name all ordered library groups"); }
  const seen = new Set(), policy = /** @type {Record<string,unknown>} */ (value),
    result = /** @type {Record<string,string[]>} */ ({});
  for (const group of groups) {
    const names = policy[group];
    ensure(Array.isArray(names) && names.length >= 1 && names.length <= 256, "Windows LLVM library policy group is empty or excessive: " + group);
    result[group] = names.map(name => {
      ensure(typeof name === "string" && /^[A-Za-z0-9_.+-]{1,128}\.lib$/i.test(name) &&
        safeRelative(name) === name && !name.includes("/") && !seen.has(name.toLowerCase()),
      "Windows LLVM library policy contains an unsafe or duplicate basename");
      seen.add(name.toLowerCase()); return name;
    });
  }
  return /** @type {{msvcLibraries:string[],ucrtLibraries:string[],importLibraries:string[]}} */ (result);
}

/** Hash-pin a regular Linux tool file; permit only the explicitly declared sibling alias.
 * @param {ToolPin} pin @param {string} label */
function auditTool(pin, label) {
  const keys = pin && Object.hasOwn(pin, "linkTarget") ? [ "path", "sha256", "linkTarget" ] : [ "path", "sha256" ];
  ensure(exact(pin, keys) && path.isAbsolute(pin.path) && !/[\r\n\0]/.test(pin.path) && isSha256(pin.sha256),
    "Windows LLVM tool pin is malformed: " + label);
  const stat = fs.lstatSync(pin.path); let file = pin.path;
  if (stat.isSymbolicLink()) {
    const { linkTarget } = pin;
    ensure(typeof linkTarget === "string" && /^[A-Za-z0-9_.+-]{1,128}$/.test(linkTarget) &&
      fs.readlinkSync(pin.path) === linkTarget,
    "Windows LLVM tool alias differs from its pin: " + label);
    file = path.join(path.dirname(pin.path), linkTarget);
  } else if (Object.hasOwn(pin, "linkTarget")) { throw new Error("Windows LLVM tool pin missing alias: " + label); }
  const target = fs.lstatSync(file);
  ensure(target.isFile() && target.nlink === 1 && fs.realpathSync(file) === path.resolve(file) &&
    target.size >= 1 && target.size <= (512 << 20) && fileHash(file) === pin.sha256,
  "Windows LLVM tool bytes or canonical path differ from their pin: " + label);
  return { path: pin.path, resolvedPath: file, bytes: target.size, sha256: pin.sha256,
    ...(Object.hasOwn(pin, "linkTarget") ? { linkTarget: pin.linkTarget } : {}) };
}

/** Map one ordered basename list to exactly one selected, manifest-bound SDK archive per name.
 * @param {string[]} names @param {string[]} roots @param {Map<string,any>} files
 * @param {string} sdkRoot @param {string} label */
function mapLibraries(names, roots, files, sdkRoot, label) {
  return names.map(name => {
    const found = roots.map(root => files.get((root + "/" + name).normalize("NFC").toLowerCase())).filter(Boolean);
    ensure(found.length === 1, "Windows LLVM " + label + " library must resolve to exactly one source file: " + name);
    const row = found[0], file = path.join(sdkRoot, row.path), stat = fs.lstatSync(file);
    ensure(isPlainFile(stat) && stat.nlink === 1 && fs.realpathSync(file) === file &&
      stat.size === row.bytes && fileHash(file) === row.sha256 && isStaticArchive(file),
    "Windows LLVM selected " + label + " archive changed or is not regular: " + name);
    return { path: file, manifestPath: row.path, bytes: stat.size, sha256: row.sha256,
      origins: row.origins.map((/** @type {any} */ origin) =>
        ({ package: origin.package, packageSha256: origin.packageSha256, member: origin.member })) };
  });
}

/** @typedef {{path:string,sha256:string,linkTarget?:string}} ToolPin */
/** @typedef {{windowsSdkRoot:string,windowsSdkPins:ReturnType<typeof windowsHostSdkPins>,hermesRoot:string,
 * hermesExpectation:{kind:"hermes",handoffSha256:string},
 * libraryPolicy?:ReturnType<typeof validateWindowsLlvmLibraryPolicy>,
 * tools:{clangCl:ToolPin,lldLink:ToolPin,llvmNm:ToolPin,clangResourceInclude:string}}} DescriptorInput */
/** Compose only the maintained Windows LLVM descriptor from pinned inputs. @param {DescriptorInput} input */
function composeWindowsLlvmSdkDescriptor(input) { return composeWindowsLlvmDescriptor(input, []); }

/** Local builds retain the same SDK/tool/runtime admission without inventing CI provenance.
 * @param {Omit<DescriptorInput,"hermesExpectation"> &
 * {hermesExpectation:{kind:"hermes",localBuildId:string,handoffSha256:string}}} input */
function composeLocalWindowsLlvmSdkDescriptor(input) { return composeWindowsLlvmDescriptor(input, [ "localBuildId" ]); }

/** Only the transport entrypoint differs; the descriptor and source policy stay shared.
 * @param {DescriptorInput | Parameters<typeof composeLocalWindowsLlvmSdkDescriptor>[0]} input
 * @param {string[]} identityKeys */
function composeWindowsLlvmDescriptor(input, identityKeys) {
  const toolKeys = [ "clangCl", "lldLink", "llvmNm", "clangResourceInclude" ],
    { libraryPolicy = defaultWindowsNativeLibraryPolicy() } = input || {},
    policy = validateWindowsLlvmLibraryPolicy(libraryPolicy);
  ensure(input && path.isAbsolute(input.windowsSdkRoot) && !/[\r\n\0]/.test(input.windowsSdkRoot) &&
    validHostSdkPins(input.windowsSdkPins) &&
    exact(input.hermesExpectation, [ "kind", ...identityKeys, "handoffSha256" ]) &&
    input.hermesExpectation.kind === "hermes" &&
    exact(input.tools, toolKeys) && typeof input.tools.clangResourceInclude === "string" &&
    path.isAbsolute(input.tools.clangResourceInclude) && !/[\r\n\0]/.test(input.tools.clangResourceInclude),
  "Windows LLVM descriptor composition requires explicit source pins and tool paths");
  const hermes = "localBuildId" in input.hermesExpectation ?
    handoffs.windowsLocalControllerHandoffInputs(input.hermesRoot, input.hermesExpectation) :
    handoffs.windowsControllerHandoffInputs(input.hermesRoot, input.hermesExpectation);
  if (hermes.kind !== "hermes") { throw new Error("Windows LLVM descriptor requires a Hermes handoff"); }
  const { intelRuntime } = hermes;
  if (!intelRuntime) { throw new Error("Windows LLVM descriptor requires Intel runtime inputs in the Hermes handoff"); }
  const { root, sdkRoot, sdk, files, actualTree } = windowsHostSdkInputs(input.windowsSdkRoot, input.windowsSdkPins);

  const toolProof = { clangCl: auditTool(input.tools.clangCl, "clangCl"),
      lldLink: auditTool(input.tools.lldLink, "lldLink"), llvmNm: auditTool(input.tools.llvmNm, "llvmNm") },
    resource = input.tools.clangResourceInclude, resourceStat = fs.lstatSync(resource);
  ensure(resourceStat.isDirectory() && fs.realpathSync(resource) === path.resolve(resource),
    "Windows LLVM Clang resource include directory is not canonical");
  const compilerRoot = path.resolve(path.dirname(input.tools.clangCl.path), ".."),
    relativeResource = path.relative(compilerRoot, resource);
  ensure(!path.isAbsolute(relativeResource) && relativeResource !== ".." && !relativeResource.startsWith(".." + path.sep),
    "Windows LLVM resource headers are outside the pinned compiler root");
  const runtimeByName = new Map(catalog.libraries.map(row => [ row.name.toLowerCase(), row ])),
    runtimeMap = intelRuntime.libraries;
  ensure(isDeepStrictEqual(Object.keys(runtimeMap).sort(), catalog.libraries.map(row => row.name).sort()),
    "Windows Hermes handoff Intel library set differs from its shared pin catalog");
  const msvcLibraries = policy.msvcLibraries.map(name => {
    const pin = runtimeByName.get(name.toLowerCase());
    if (!pin) {
      const row = mapLibraries([ name ], [ "msvc/lib" ], files, sdkRoot, "MSVC")[0];
      if (!row) { throw new Error("Windows LLVM MSVC library is absent: " + name); } return row;
    }
    const file = runtimeMap[pin.name], expectedPath = path.resolve(input.hermesRoot, "intel-runtime/lib", pin.name);
    if (!file) { throw new Error("Windows Intel runtime archive is absent from its handoff: " + pin.name); }
    const stat = fs.lstatSync(file);
    if (file !== expectedPath || !stat.isFile() || stat.nlink !== 1 || fs.realpathSync(file) !== file ||
        stat.size !== pin.bytes || fileHash(file) !== pin.sha256 || !isStaticArchive(file)) {
      throw new Error("Windows Intel runtime archive differs from the admitted Hermes handoff: " + pin.name);
    }
    return { path: file, manifestPath: "intel-runtime/lib/" + pin.name, bytes: stat.size, sha256: pin.sha256,
      origin: { handoffSha256: hermes.handoffSha256, catalog: "runtime/windows-intel-runtime.json" }};
  });
  ensure(!catalog.libraries.some(row => !policy.msvcLibraries.some(lib => lib.toLowerCase() === row.name.toLowerCase())),
    "Windows LLVM MSVC policy omits a pinned Intel runtime library");
  const ucrtLibraries = mapLibraries(policy.ucrtLibraries, [ "msvc/lib", "sdk/lib/ucrt" ], files, sdkRoot, "UCRT"),
    importLibraries = mapLibraries(policy.importLibraries, [ "sdk/lib/um" ], files, sdkRoot, "Windows import"),
    intelLibraryRoot = intelRuntime.libRoot,
    expectedRoots = [ "sdk/lib/ucrt", "sdk/lib/um", "msvc/lib" ].map(name => path.join(sdkRoot, name));
  ensure(isDeepStrictEqual(sdk.libraryRoots, expectedRoots) && !expectedRoots.some(dir =>
    !path.isAbsolute(dir) || !fs.lstatSync(dir).isDirectory() || fs.realpathSync(dir) !== dir ||
    dir.toLowerCase() === intelLibraryRoot.toLowerCase()),
  "Windows host-SDK library roots are redirected, incomplete or collide with Intel runtime");
  const descriptor = { version: 1, tools: llvmToolPaths(input.tools),
    windowsSdk: { sourceRoot: sdk.sourceRoot, overlay: sdk.overlay,
      includeRoots: sdk.includeRoots, libraryRoots: [ ...sdk.libraryRoots, intelLibraryRoot ],
      msvcLibraries: msvcLibraries.map(row => row.path), ucrtLibraries: ucrtLibraries.map(row => row.path),
      importLibraries: importLibraries.map(row => row.path) }};
  require("./build-native-windows-controller").validateWindowsLlvmSdkConfig(descriptor);
  const finalPins = windowsHostSdkPins(root);
  ensure(isDeepStrictEqual(finalPins, input.windowsSdkPins), "Windows LLVM descriptor source changed during composition");
  return { descriptor, provenance: { version: 1, role: "windows-llvm21-descriptor-input-map", status: "PASS",
    ...buildScopes.uncompiled,
    sourceTrust: { windowsCatalogPublisherAuthenticated: false, windowsChannelCatalogBindingVerified: false },
    windowsSdk: { root, ...finalPins, selectedFileCount: actualTree.files.length, selectedBytes: actualTree.bytes },
    hermes: { root: path.resolve(input.hermesRoot),
      ...("localBuildId" in hermes ? { localBuildId: hermes.localBuildId } : {}), handoffSha256: hermes.handoffSha256,
      intelRuntime: { libraries: catalog.libraries.map(row => ({ name: row.name, path: intelRuntime.libraries[row.name],
        manifestPath: row.path, bytes: row.bytes, sha256: row.sha256 })),
      licenses: catalog.licenses.map(row => ({ path: intelRuntime.licenses[row.path], manifestPath: row.path,
        bytes: row.bytes, sha256: row.sha256 })) }},
    tools: { ...toolProof, clangResourceInclude: resource }, libraryPolicy: policy,
    libraries: { msvcLibraries, ucrtLibraries, importLibraries }}};
}

/** Builder descriptors hold paths. The admissions that selected those paths also hold their hashes.
 * @param {DescriptorInput["tools"]} pins */
function llvmToolPaths(pins) {
  return { clangCl: pins.clangCl.path, lldLink: pins.lldLink.path, llvmNm: pins.llvmNm.path,
    clangResourceInclude: pins.clangResourceInclude };
}

/**
 * Re-admit the existing composed Windows host-SDK tree and its package-origin inventory.
 * This stops at SDK inputs; tool, Hermes, and compiler-runtime admission belong to callers.
 * @param {string} windowsSdkRoot
 * @param {{resultSha256:string,descriptorSha256:string,filesSha256:string,overlaySha256:string}} pins
 */
function windowsHostSdkInputs(windowsSdkRoot, pins) {
  const pinKeys = [ "resultSha256", "descriptorSha256", "filesSha256", "overlaySha256" ];
  checkBuild(typeof windowsSdkRoot === "string" && path.isAbsolute(windowsSdkRoot) && !/[\r\n\0]/.test(windowsSdkRoot) &&
    exact(pins, pinKeys) && !Object.values(pins).some(hash => !isSha256(hash)),
  "Windows host-SDK inputs require a canonical root and four explicit file pins");
  const root = path.resolve(windowsSdkRoot), rootStat = fs.lstatSync(root);
  checkBuild(isPlainDirectory(rootStat) && fs.realpathSync(root) === root,
    "Windows host-SDK composition root is not canonical");
  const filesPath = path.join(root, "files.json"), sdkPath = path.join(root, "sdk.json"),
    overlayPath = path.join(root, "vfs-overlay.json"), resultPath = path.join(root, "result.json"),
    sdkRoot = path.join(root, "sdk"), lock = windowsHostSdkCatalog();
  function readPinnedJson(/** @type {string} */ file, /** @type {string} */ expected, /** @type {string} */ label) {
    const stat = fs.lstatSync(file), message = "Windows host-SDK receipt differs from its external pin: " + label;
    if (!stat.isFile() || stat.nlink !== 1 || fs.realpathSync(file) !== file ||
        stat.size < 1 || stat.size > (8 << 20)) { throw new Error(message); }
    const { value } = readBuildJsonSnapshot(file, undefined, { sha256: expected, message });
    if (fileHash(file) !== expected) { throw new Error("Windows host-SDK receipt changed while reading: " + label); }
    return value;
  }
  const result = readPinnedJson(resultPath, pins.resultSha256, "result"),
    sdk = readPinnedJson(sdkPath, pins.descriptorSha256, "descriptor"),
    manifest = readPinnedJson(filesPath, pins.filesSha256, "file inventory"), overlayStat = fs.lstatSync(overlayPath);
  checkBuild(isPlainFile(overlayStat) && overlayStat.nlink === 1 && fs.realpathSync(overlayPath) === overlayPath &&
    overlayStat.size >= 1 && overlayStat.size <= (8 << 20) && fileHash(overlayPath) === pins.overlaySha256,
  "Windows host-SDK VFS overlay differs from its pin");
  checkBuild(result.version === 1 && result.status === "PASS" && result.target === "windows-host" &&
    hasBuildScope(result, buildScopes.uncompiled) &&
    result.sourceCatalogPublisherAuthenticated === false && result.sourceCatalogBindingVerified === false &&
    result.sourceCatalog?.publisherAuthenticated === false && result.sourceCatalog?.channelCatalogBindingVerified === false &&
    result.sourceCatalog?.sha256 === lock.sourceCatalog.sha256 && result.packageCount === Object.keys(lock.packages).length &&
    result.cabinetCount === Object.keys(lock.cabinets).length &&
    boundedInteger(result.selectedFileCount, 1, 50000) &&
    Array.isArray(result.roots) && result.roots.length === lock.roots.length &&
    !result.roots.some((/** @type {unknown} */ name, /** @type {number} */ index) => name !== lock.roots[index]) &&
    result.descriptor?.path === sdkPath && result.descriptor.sha256 === pins.descriptorSha256 &&
    result.overlay?.path === overlayPath && result.overlay.sha256 === pins.overlaySha256 &&
    result.provenance?.path === filesPath && result.provenance.sha256 === pins.filesSha256 &&
    exact(sdk, [ "sourceRoot", "overlay", "includeRoots", "libraryRoots" ]) && sdk.sourceRoot === sdkRoot && sdk.overlay === overlayPath &&
    Array.isArray(sdk.includeRoots) && sdk.includeRoots.length && Array.isArray(sdk.libraryRoots) && sdk.libraryRoots.length &&
    Array.isArray(manifest.files) && manifest.files.length === result.selectedFileCount && manifest.files.length <= 50000 &&
    Array.isArray(manifest.origins),
  "Windows host-SDK source composition receipt or descriptor is outside its build-only contract");

  const actualTree = walkTree(sdkRoot), files = new Map(), originCounts = new Map(); let inventoryBytes = 0;
  for (const row of manifest.files) {
    checkBuild(row && exact(row, [ "path", "sha256", "bytes", "origins" ]) && safeRelative(row.path) === row.path &&
      /^[a-f0-9]{64}$/.test(row.sha256 || "") && Number.isSafeInteger(row.bytes) && row.bytes >= 0 &&
      boundedArray(row.origins, 1, 128) && (inventoryBytes += row.bytes) <= (2 * 1024 ** 3),
    "Windows host-SDK file inventory row is invalid");
    const key = row.path.normalize("NFC").toLowerCase();
    if (files.has(key)) { throw new Error("Windows host-SDK inventory has a case alias"); }
    files.set(key, row);
    for (const origin of row.origins) {
      const packagePin = lock.packages[origin?.package];
      checkBuild(exact(origin, [ "package", "packageSha256", "member", "sha256", "bytes" ]) &&
        /^[a-z0-9.-]{1,128}$/.test(origin.package || "") && /^[a-f0-9]{64}$/.test(origin.packageSha256 || "") &&
        packagePin && origin.packageSha256 === packagePin.sha256 && safeRelative(origin.member) === origin.member &&
        origin.sha256 === row.sha256 && origin.bytes === row.bytes, "Windows host-SDK source origin is malformed");
      const key = JSON.stringify({ destination: row.path, ...origin }); originCounts.set(key, (originCounts.get(key) || 0) + 1);
    }
  }
  checkBuild(actualTree.files.length === files.size && actualTree.bytes === inventoryBytes && manifest.origins.length <= 100000,
    "Windows host-SDK tree differs from its bounded pinned inventory");
  for (const file of actualTree.files) {
    const row = files.get(file.path.normalize("NFC").toLowerCase());
    if (!row || row.path !== file.path || row.bytes !== file.bytes || fileHash(file.full) !== row.sha256) {
      throw new Error("Windows host-SDK file differs from its pinned inventory: " + file.path);
    }
  }
  for (const origin of manifest.origins) {
    checkBuild(exact(origin, [ "destination", "package", "packageSha256", "member", "sha256", "bytes" ]) &&
      safeRelative(origin.destination) === origin.destination && /^[a-f0-9]{64}$/.test(origin.sha256 || ""),
    "Windows host-SDK origin index is malformed");
    const key = JSON.stringify(origin), count = originCounts.get(key) || 0;
    if (!count) { throw new Error("Windows host-SDK origin index is not bound to a selected file"); }
    if (count === 1) { originCounts.delete(key); } else { originCounts.set(key, count - 1); }
  }
  if (originCounts.size) { throw new Error("Windows host-SDK selected file is missing a source origin"); }
  const metadataPins = /** @type {Array<[string,string]>} */ ([[ resultPath, pins.resultSha256 ], [ sdkPath, pins.descriptorSha256 ],
    [ filesPath, pins.filesSha256 ], [ overlayPath, pins.overlaySha256 ]]);
  for (const [ file, expected ] of metadataPins) {
    if (fileHash(file) !== expected) { throw new Error("Windows host-SDK inputs changed during admission"); }
  }
  return { root, sdkRoot, resultPath, sdkPath, filesPath, overlayPath, pins: { ...pins }, result, sdk, manifest, files, actualTree };
}


module.exports = { validateWindowsApplication, windowsApplicationInputs, verifyWindowsApplicationFiles,
  rejectStaticNvrtcArchives, windowsResponseFile, auditWindowsLinkMap,
  windowsHostSdkInputs, validHostSdkPins, llvmToolPaths, windowsHostSdkPins, intelRoot, llvmTools, llvmDescriptorInput,
  composeWindowsLlvmSdkDescriptor, composeLocalWindowsLlvmSdkDescriptor, validateWindowsLlvmLibraryPolicy,
  auditWindowsLlvmToolFile: auditTool, mapWindowsLlvmSdkLibraries: mapLibraries,
  checkoutHiprtc, hiprtcEnvironment, hiprtcConfig, cudartArgs, boundedBytes, applicationInputs,
  controllerInputs, dpcppEnvironment, matchesGpuReceipt, systemLib, record,
  gpuPinsValid, windowsGpuHandoffInputs, windowsGpuPayload, matchesGpuIsolation, maxBytes, maxHandoffBytes };
