"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { validatePearlHashShape } = require("./gpu-tuning");
const { PROGPOW_ALGOS } = require("./miner/algorithms");
const { isSafeIntegerAtLeast, ownValue } = require("./helper/validate");

/** @typedef {{m: number, n: number, k: number, rank: number}} PearlHashProfile */
/** @typedef {{linux: string, win32: string}} CompilerArtifact */
/** @typedef {{compiler?: string, backend?: string}} CompilerOverride */
/**
 * @typedef {{
 *   os: string,
 *   gpu: string,
 *   defaultCompiler: string,
 *   defaultBackend: string,
 *   overrides: Record<string, CompilerOverride>,
 *   pearlhashProfile: PearlHashProfile | null,
 * }} CompilerPolicy
 */
/**
 * @typedef {{
 *   artifacts: Record<string, CompilerArtifact>,
 *   policies: CompilerPolicy[],
 * }} CompilerConfig
 */
/**
 * @typedef {{
 *   key: string,
 *   addon: string,
 *   backend: string,
 *   pearlhashProfile: PearlHashProfile | null,
 * }} CompilerSelection
 */

const policyFile = path.join(__dirname, "GPU-CONFIG.md");
/** @type {CompilerConfig | undefined} */
let cached;
/** @type {Map<string, number[]>} */
const cachedNvidiaCapabilities = new Map();
const nvidiaGpuUuidPattern = /^GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}$/;
const legacyNvidiaPortableAlgos = new Set([ "cn/gpu", "pearlhash", "octopus", "nexapow" ]);
const genericBackends = new Set([ "sycl", "sycl-opencl", "sycl-l0" ]);
const adaptiveCppBackends = new Set([ "auto", "sycl", "sycl-native", "native" ]);
const dpcppCompilerKeys = new Set([ "oneapi", "dpcpp", "dpcpp-opencl" ]);
// The Intel compute runtime compresses device memory by default. For tables read at random that compression, not the
// memory, sets the rate: an Arc B580 reads random 32-128-byte rows about 31% faster without it. Workers of these
// algorithms therefore start the runtime with compression off. B580 Linux, same build, compression on -> off:
// FishHash +31.2%, Etchash +30.5%, MeowPoW +30.1%, KawPoW +29.7%, KarlsenHashV2 +29.5%, FiroPoW +29.0%,
// EvrProgPoW +28.7%, Verthash +26.9%, XelisHashV3 +37%, Autolykos2 +32%, Octopus +22%, NexaPow +4.1%, BeamHash III
// +3.1%. The others keep it: ZelHash -10.9%, ZHash -6.3%, C29 -4.8%, Equihash 192,7 -3.9%, C30 -3.7%, WalaHash -3.4%;
// HooHash and CN/GPU are unchanged. A value the user sets is kept. The Windows driver reads no debug keys, so there
// these workers ask Level Zero for uncompressed Battlemage allocations instead (MOM_INTEL_UNCOMPRESSED, see
// sycl/intel-uncompressed.inc): B580 Windows Etchash +30.4%, Autolykos2 +32.0%, XelisHashV3 +38.9%.
const intelUncompressedAlgos = new Set([
  "fishhash", "etchash", "meowpow", "kawpow", "karlsenhashv2", "firopow", "evrprogpow", "progpowz", "progpow", "verthash",
  "xelishashv3", "autolykos2", "octopus", "nexapow", "beamhash3",
]);
/** @type {Record<string, {name: string, mask: string}>} */
const adaptiveCppTargets = { "acpp-cuda": { name: "CUDA", mask: "cuda" }, "acpp-hip": { name: "HIP", mask: "hip" }};
/** @type {Record<string, string>} */
const syclNativeVariables = {
  octopus: "MOM_OCTOPUS_SYCL_NATIVE",
  xelishashv3: "MOM_XELISHASHV3_SYCL_NATIVE",
  walahash: "MOM_WALAHASH_SYCL_NATIVE",
};
const policyKeyPattern = /^[a-z0-9][a-z0-9-]*$/;

/** @param {string} line */
function cells(line) { return line.trim().replace(/^\||\|$/g, "").split("|").map((v) => v.trim().replace(/`/g, "")); }

/** @param {string[]} row */
function isSeparator(row) { return row.every((v) => /^:?-{3,}:?$/.test(v)); }

// Keep the first table under each heading, skipping its header and separator row.
/** @param {string} markdown */
function policyTables(markdown) {
  /** @type {Map<string, string[][]>} */
  const tables = new Map();
  /** @type {string[][] | undefined} */
  let rows;
  for (const line of markdown.split(/\r?\n/)) {
    if (!/^\s*\|.*\|\s*$/.test(line)) { rows = undefined; continue; }
    const row = cells(line);
    if (rows) { rows.push(row); continue; }
    rows = [];
    const title = row[0] ?? "";
    if (!tables.has(title)) { tables.set(title, rows); }
  }
  /** @param {string} title */
  return (title) => {
    const table = tables.get(title);
    if (!table) { throw new Error("GPU-CONFIG.md tables are missing"); }
    return table.slice(1).filter((row) => !isSeparator(row));
  };
}

/** @param {string} value @returns {PearlHashProfile | null} */
function parsePearlHashProfile(value) {
  if (!optionalPolicyValue(value)) { return null; }
  const match = value.match(/^(\d+)x(\d+)x(\d+)\/(\d+)$/);
  if (!match) { throw new Error(`Invalid PearlHash profile: ${value}`); }
  try {
    return validatePearlHashShape(match[1], match[2], match[3], match[4], "PearlHash profile");
  } catch (error) {
    throw new Error(`Invalid PearlHash profile: ${value}`, { cause: error });
  }
}

/** @param {string | undefined} value @returns {string | undefined} */
function optionalPolicyValue(value) { return !value || value === "—" || value === "-" ? undefined : value; }

// Parse GPU-CONFIG.md's artifact, default-policy, and per-algorithm override tables, rejecting
// unknown compiler keys, invalid backends, and duplicate rows.
/** @param {string} [markdown] @returns {CompilerConfig} */
function parse(markdown = fs.readFileSync(policyFile, "utf8")) {
  const table = policyTables(markdown);
  const artifactsRows = table("Key"), policiesRows = table("OS"), overridesRows = table("Algorithm");
  /** @type {Record<string, CompilerArtifact>} */
  const artifacts = {};
  for (const [ key, linux, win32 ] of artifactsRows) {
    if (!key || !linux || !win32) { throw new Error("GPU artifact row is incomplete"); }
    if (!policyKeyPattern.test(key) || Object.hasOwn(artifacts, key)) {
      throw new Error(`Invalid or duplicate GPU artifact key: ${key}`);
    }
    artifacts[key] = { linux, win32 };
  }
  /** @type {Map<string, CompilerPolicy>} */
  const policies = new Map();
  for (const [ os, gpu, defaultCompiler, defaultBackend, profile = "" ] of policiesRows) {
    if (!os || !gpu || !defaultCompiler || !defaultBackend) { throw new Error("GPU policy row is incomplete"); }
    const normalizedOs = os.toLowerCase();
    const normalizedGpu = gpu.toLowerCase();
    const policyKey = `${normalizedOs}/${normalizedGpu}`;
    if (policies.has(policyKey)) { throw new Error(`Duplicate GPU policy row: ${policyKey}`); }
    if (!Object.hasOwn(artifacts, defaultCompiler)) { throw new Error(`Unknown GPU compiler key: ${defaultCompiler}`); }
    validateBackend(defaultBackend);
    policies.set(policyKey, {
      os: normalizedOs, gpu: normalizedGpu, defaultCompiler, defaultBackend,
      overrides: {}, pearlhashProfile: parsePearlHashProfile(profile),
    });
  }
  for (const [ algo, os, gpu, compiler = "", backend = "" ] of overridesRows) {
    if (!algo || !os || !gpu) { throw new Error("GPU override row is incomplete"); }
    const policyKey = `${os.toLowerCase()}/${gpu.toLowerCase()}`;
    const policy = policies.get(policyKey);
    if (!policy) { throw new Error(`Unknown GPU policy row: ${policyKey}`); }
    if (Object.hasOwn(policy.overrides, algo)) { throw new Error(`Duplicate GPU override: ${policyKey}/${algo}`); }
    const compilerValue = optionalPolicyValue(compiler);
    const backendValue = optionalPolicyValue(backend);
    if (!compilerValue && !backendValue) { throw new Error(`GPU override row is empty: ${policyKey}/${algo}`); }
    if (compilerValue && !Object.hasOwn(artifacts, compilerValue)) {
      throw new Error(`Unknown GPU compiler key: ${compilerValue}`);
    }
    if (backendValue) { validateBackend(backendValue); }
    /** @type {CompilerOverride} */
    const override = {};
    if (compilerValue) { override.compiler = compilerValue; }
    if (backendValue) { override.backend = backendValue; }
    Object.defineProperty(policy.overrides, algo, {
      configurable: true, enumerable: true, value: override, writable: true,
    });
  }
  return { artifacts, policies: [ ...policies.values() ]};
}

/** @param {string} platform */
function osName(platform) { return platform === "win32" ? "windows" : "linux"; }

/** @returns {CompilerConfig} */
function policyConfig() { return cached || (cached = parse()); }

// The platform's worker addon path for a compiler key from the artifact table.
/** @param {string} key @param {unknown} platform */
function artifactAddon(key, platform) {
  const artifact = ownValue(policyConfig().artifacts, key);
  if (!artifact) { throw new Error(`Unknown GPU compiler key: ${key}`); }
  return artifact[platform === "win32" ? "win32" : "linux"];
}

// The algorithms output is user-facing and annotates each GPU job with the selected backend. Callers that feed a
// reported job back to mom must remove that annotation first; otherwise mom would append it again and eventually hand
// an invalid device string such as gpu1*[intensity=8]:auto[sycl]:auto[sycl] to a worker.
/** @param {unknown} value */
function parseReportedAlgoParam(value) {
  if (typeof value !== "string") { throw new Error("Reported algorithm parameters must be a string"); }
  const text = value;
  const colon = text.lastIndexOf(":");
  if (colon < 0) { return { dev: text }; }
  const shownBackend = text.slice(colon + 1);
  const auto = shownBackend.match(/^auto\[([^\]]+)\]$/);
  if (auto && auto[1] && validBackends.has(auto[1])) { return { dev: text.slice(0, colon), backend: "auto" }; }
  if (validBackends.has(shownBackend)) { return { dev: text.slice(0, colon), backend: shownBackend }; }
  return { dev: text };
}

// Choose the compiler artifact and backend for an algorithm on a GPU vendor and OS. NVIDIA GPUs
// below SM80 use the AdaptiveCpp CUDA worker, with portable kernels where native ones need SM80.
/**
 * @param {unknown} algo
 * @param {unknown} gpu
 * @param {unknown} [platform]
 * @param {number | null} [nvidiaSm]
 * @param {(number | null)[]} [nvidiaSms]
 * @returns {CompilerSelection | null}
 */
function selection(algo, gpu, platform = process.platform, nvidiaSm = null, nvidiaSms = [ nvidiaSm ]) {
  if (typeof algo !== "string") { throw new Error("GPU algorithm must be a string"); }
  if (typeof gpu !== "string") { throw new Error("GPU name must be a string"); }
  if (typeof platform !== "string") { throw new Error("Platform must be a string"); }
  if (nvidiaSm !== null && !isSafeIntegerAtLeast(nvidiaSm, 0)) {
    throw new Error("Invalid NVIDIA compute capability: expected a non-negative safe integer or null");
  }
  const row = policyConfig().policies.find((p) => p.os === osName(platform) && p.gpu === gpu.toLowerCase());
  if (!row) { return null; }
  const override = ownValue(row.overrides, algo);
  let key = override?.compiler ?? row.defaultCompiler;
  const legacyNvidia = row.gpu === "nvidia" && nvidiaSm !== null && nvidiaSm < 80;
  if (legacyNvidia) { key = "acpp-cuda"; }
  // Equihash 192,7's bin-range rounds with non-coherent partner loads exist in the AdaptiveCpp CUDA build only; on
  // SM 8.6 they beat the DPC++ build's rounds (sycl/equihash192-7/session.h cuda_ranges_sm).
  if (row.gpu === "nvidia" && algo === "equihash192_7" && nvidiaSm === 86) { key = "acpp-cuda"; }
  const addon = artifactAddon(key, platform);
  let backend = override?.backend ?? row.defaultBackend;
  if (legacyNvidia && (legacyNvidiaPortableAlgos.has(algo) || (algo === "walahash" && nvidiaSm < 61))) {
    backend = "sycl";
  }
  // The minimum SM selects a compatible compiler. Any card in the set may be the selected worker.
  if (algo === "pearlhash" && row.gpu === "nvidia" && platform === "linux" && !legacyNvidia &&
      (nvidiaSms.includes(86) || nvidiaSms.includes(89))) {
    backend = "auto";
  }
  // Pearl's packed integer dot path needs DP4A, not the SM80 tensor/copy instructions.
  if (legacyNvidia && algo === "pearlhash" && nvidiaSm >= 61) { backend = "sycl-native"; }
  // Octopus's polynomial GEMM runs exactly on SM 7.x Tensor Cores (FP16 on Volta, int8 on Turing) and on DP4A on the
  // architectures of sycl/nvidia-features.h octopus_dp4a_gemm (SM 6.1).
  if (legacyNvidia && algo === "octopus" && (nvidiaSm >= 70 || nvidiaSm === 61)) { backend = "sycl-native"; }
  return { key, addon, backend, pearlhashProfile: row.pearlhashProfile };
}

// The selection for the GPU vendor that env names. An NVIDIA GPU of unknown compute capability counts
// as legacy (SM 0), so the SM80-only default worker is never chosen for it.
/** @param {string} algo @param {NodeJS.ProcessEnv} [env] @param {NodeJS.Platform} [platform] */
function envSelection(algo, env = process.env, platform = process.platform) {
  const gpu = gpuFromEnv(env);
  if (gpu !== "nvidia") { return gpu ? selection(algo, gpu, platform) : null; }
  const sms = nvidiaCapabilities(env);
  return selection(algo, gpu, platform, sms.length ? Math.min(...sms) : 0, sms);
}

// Parse a compute capability ("8.6", "86", or a number) into its SM number, or null.
/** @param {unknown} value @returns {number | null} */
function parseNvidiaSm(value) {
  if (typeof value !== "number" && typeof value !== "string") { return null; }
  const text = typeof value === "string" ? value.trim() : value.toString();
  const match = text.match(/^([1-9]\d*)(?:\.(\d))?$/);
  if (!match) { return null; }
  const major = Number(match[1]);
  if (!Number.isSafeInteger(major)) { return null; }
  const sm = match[2] === undefined && major >= 10 ? major : major * 10 + Number(match[2] || 0);
  return Number.isSafeInteger(sm) && sm > 0 ? sm : null;
}

// Masks may reorder devices. Only the lowest known capability is safe for compiler selection.
/** @param {NodeJS.ProcessEnv} [env] @returns {number | null} */
function nvidiaComputeCapability(env = process.env) {
  const sms = nvidiaCapabilities(env);
  return sms.length ? Math.min(...sms) : null;
}

/** @param {NodeJS.ProcessEnv} env @returns {number[]} */
function nvidiaCapabilities(env) {
  gpuIndex(env);
  if (env["MOM_NVIDIA_COMPUTE_CAPABILITY"]) {
    const sm = parseNvidiaSm(env["MOM_NVIDIA_COMPUTE_CAPABILITY"]);
    if (sm === null) { throw new Error("Invalid MOM_NVIDIA_COMPUTE_CAPABILITY"); }
    return [ sm ];
  }
  const nativeCore = globalThis.__momNativeCore;
  const mask = env["CUDA_VISIBLE_DEVICES"];
  const uuid = !nativeCore && typeof mask === "string" && mask.length === 40 && nvidiaGpuUuidPattern.test(mask) ? mask : "";
  const key = nativeCore ? "native" : uuid;
  const cachedSms = cachedNvidiaCapabilities.get(key);
  if (cachedSms !== undefined) { return cachedSms; }

  /** @type {unknown[]} */
  let rows = [];
  if (nativeCore) {
    // Standalone metadata enumerates physical devices. The Linux launcher supplies a UUID-specific override.
    const values = nativeCore.nvidiaComputeCapabilities?.();
    if (Array.isArray(values)) { rows = values; }
  } else {
    const args = [ "--query-gpu=compute_cap", "--format=csv,noheader,nounits" ];
    if (uuid) { args.unshift(`--id=${uuid}`); }
    const result = spawnSync("nvidia-smi", args, { encoding: "utf8", timeout: 2000, windowsHide: true });
    if (!result.error && result.status === 0 && typeof result.stdout === "string") {
      rows = result.stdout.replace(/\r?\n$/, "").split(/\r?\n/);
    }
  }
  // A physical UUID identifies one card. An invalid row makes the whole set unknown.
  const sms = rows.map(parseNvidiaSm);
  const capabilities = (!uuid || sms.length === 1) && sms.every((sm) => sm !== null) ? sms : [];
  cachedNvidiaCapabilities.set(key, capabilities);
  return capabilities;
}

const validBackends = new Set([ "auto", "sycl", "sycl-opencl", "sycl-l0", "sycl-native", "native" ]);

/** @param {unknown} value @returns {string} */
function validateBackend(value) {
  if (value === undefined || value === null || value === "") { return "auto"; }
  if (typeof value !== "string") { throw new Error(`Invalid GPU backend type: ${typeof value}`); }
  const backend = value.toLowerCase();
  if (!validBackends.has(backend)) {
    throw new Error(`Invalid GPU backend: ${value}; expected ${[ ...validBackends ].join(", ")}`);
  }
  return backend;
}

/** @param {NodeJS.ProcessEnv} [env] */
function gpuFromEnv(env = process.env) {
  const value = (env["MOM_GPU_BACKEND"] || "").toLowerCase();
  return value === "intel" || value === "intel_igpu" || value === "nvidia" || value === "amd" || value === "opencl"
    ? value : "";
}

/** @param {NodeJS.ProcessEnv} env @returns {string | null} */
function gpuIndex(env) {
  if (typeof env["MOM_GPU_INDEX"] === "undefined" || env["MOM_GPU_INDEX"] === "") { return null; }
  if (typeof env["MOM_GPU_INDEX"] !== "string") { throw new Error("Invalid MOM_GPU_INDEX: expected a string"); }
  const index = env["MOM_GPU_INDEX"];
  const number = Number(index);
  if (!/^\d+$/.test(index) || !Number.isSafeInteger(number) || number > 1023) {
    throw new Error(`Invalid MOM_GPU_INDEX: ${index}`);
  }
  return index;
}

// Translate MOM_GPU_INDEX into a CUDA/HIP visibility mask so the worker sees one device as ordinal
// 0. Refuses to narrow an inherited mask it cannot interpret safely.
/** @param {NodeJS.ProcessEnv} env @returns {NodeJS.ProcessEnv} */
function vendorDeviceEnv(env) {
  const gpu = gpuFromEnv(env);
  const index = gpuIndex(env);
  if (index === null || (gpu !== "nvidia" && gpu !== "amd")) { return {}; }
  const visible = gpu === "nvidia" ? "CUDA_VISIBLE_DEVICES" : "HIP_VISIBLE_DEVICES";
  // HIP also accepts CUDA_VISIBLE_DEVICES when its own mask is absent. Never replace either
  // inherited restriction, including an empty mask or a list truncated by an invalid token.
  const masks = gpu === "amd" ? [ visible, "CUDA_VISIBLE_DEVICES" ] : [ visible ];
  const inherited = masks.filter((name) => env[name] !== undefined);
  for (const name of inherited) {
    const mask = env[name];
    if (Number(index) !== 0 || typeof mask !== "string" || !mask || mask === "-1" || mask.includes(",")) {
      throw new Error(`MOM_GPU_INDEX cannot safely select within inherited ${name}; ` +
        "use a single-device visibility mask with MOM_GPU_INDEX=0, or omit MOM_GPU_INDEX " +
        "and select a reported --job.dev");
    }
  }
  // Once isolated, zero is the runtime's logical ordinal. Repeated worker-policy calls must
  // preserve the one-device mask rather than reinterpret the original index against it.
  return inherited.length ? { MOM_GPU_INDEX: "0" } : { [visible]: String(Number(index)), MOM_GPU_INDEX: "0" };
}

/** @param {NodeJS.ProcessEnv} env */
function openclDeviceType(env) {
  const value = env["MOM_OPENCL_DEVICE_TYPE"];
  if (value !== undefined && value !== "" && typeof value !== "string") {
    throw new Error("Invalid MOM_OPENCL_DEVICE_TYPE: expected a string; expected gpu or cpu");
  }
  const type = (value || "gpu").toLowerCase();
  if (type !== "gpu" && type !== "cpu") {
    throw new Error(`Invalid MOM_OPENCL_DEVICE_TYPE: ${type}; expected gpu or cpu`);
  }
  return type;
}

/** @param {string} name @param {NodeJS.ProcessEnv} env @returns {string | null} */
function executableFromPath(name, env) {
  for (const directory of (env["PATH"] || "").split(path.delimiter)) {
    if (!directory) { continue; }
    const candidate = path.join(directory, name);
    try {
      fs.accessSync(candidate, fs.constants.X_OK);
      return fs.realpathSync(candidate);
    } catch {
      // Match normal PATH lookup: an absent or unusable candidate does not hide later entries.
    }
  }
  return null;
}

// Search toolkit roots in order. A directory is usable only if all required libraries are present.
/** @param {(string | undefined)[]} roots @param {string[]} libraries @returns {string | null} */
function runtimeLibraryDirectory(roots, libraries) {
  for (const root of roots) {
    if (!root) { continue; }
    for (const name of [ "lib", "lib64" ]) {
      const directory = path.join(root, name);
      let entries;
      try { entries = fs.readdirSync(directory); } catch { continue; }
      if (libraries.every((library) => entries.some((entry) =>
        (entry === library || entry.startsWith(`${library}.`)) && fs.existsSync(path.join(directory, entry))))) {
        return directory;
      }
    }
  }
  return null;
}

/**
 * Keep the loader on the same vendor toolkit selected by its standard environment/tool. Otherwise
 * coinstalled ROCm versions can make hipconfig and libamdhip disagree and crash before a kernel is
 * launched. Packaged compiler libraries still come first; this only disambiguates host runtimes.
 * @param {string} gpu
 * @param {NodeJS.ProcessEnv} env
 * @returns {string | null}
 */
function linuxVendorRuntimeDirectory(gpu, env) {
  if (gpu === "amd") {
    const hipconfig = executableFromPath("hipconfig", env);
    const roots = [ env["ROCM_PATH"], env["HIP_PATH"], hipconfig ? path.dirname(path.dirname(hipconfig)) : undefined ];
    return runtimeLibraryDirectory(roots, [
      "libamdhip64.so.7", "libamd_comgr.so.3", "libhsa-runtime64.so.1", "libhiprtc.so.7", "libhiprtc-builtins.so.7",
    ]);
  }
  if (gpu === "nvidia") { return runtimeLibraryDirectory([ env["CUDA_PATH"], env["CUDA_HOME"] ], [ "libnvrtc.so" ]); }
  return null;
}

// Environment for a hashing worker of this algorithm: the selected addon and its runtime directory
// first on the loader path, the compiler key, kernel device selection, and SYCL cache settings.
// An explicit MOM_NATIVE_PATH is honoured and only gets the device mask; a missing addon falls back
// to the default worker unless the selected image is required.
/**
 * @param {string} algo
 * @param {NodeJS.ProcessEnv} [env]
 * @param {NodeJS.Platform} [platform]
 * @param {string} [requestedBackend]
 * @returns {NodeJS.ProcessEnv}
 */
function workerEnv(algo, env = process.env, platform = process.platform, requestedBackend = "auto") {
  // An explicit addon path is an intentional compiler override (used by focused validation and
  // advanced deployments). Do not silently replace it with the table default for this algorithm.
  if (globalThis.__momNativeCore === undefined && env["MOM_NATIVE_PATH"] &&
      env["MOM_NATIVE_PATH"] !== env["MOM_NATIVE_PATH_LAUNCHER_DEFAULT"]) {
    return vendorDeviceEnv(env);
  }
  const gpu = gpuFromEnv(env);
  if (!gpu) { return {}; }
  const intelGpu = gpu === "intel" || gpu === "intel_igpu";
  const deviceEnv = vendorDeviceEnv(env);
  let selected = envSelection(algo, env, platform);
  if (!selected || !selected.addon || selected.addon === "—") { return deviceEnv; }
  const explicitBackend = validateBackend(requestedBackend);
  const backend = explicitBackend === "auto" ? selected.backend : explicitBackend;
  // Intel's tuned fat image contains ESIMD/DPAS code that XeLP cannot even link when an unrelated generic kernel is
  // requested. An explicit different generic transport therefore uses the standards-only artifact. Keep auto on the
  // measured policy compiler, including cn/gpu's oneAPI OpenCL path. NexaPoW's explicit NVIDIA SYCL path uses the
  // generic AdaptiveCpp image because the DPC++ image intentionally contains its NVPTX-tuned field representation.
  if (explicitBackend !== "auto" && genericBackends.has(backend) && backend !== selected.backend) {
    const portableNexa = gpu === "nvidia" && algo === "nexapow";
    if (gpu === "intel" || gpu === "opencl" || portableNexa) {
      const key = portableNexa ? "acpp-cuda" : "dpcpp-opencl";
      if (selected.key !== key) { selected = { ...selected, key, addon: artifactAddon(key, platform) }; }
    }
  }
  // Native workers use the same policy, but never search for an addon or set application-DLL paths.
  if (globalThis.__momNativeCore !== undefined) {
    return {
      MOM_SYCL_COMPILER: selected.key,
      ...kernelWorkerEnv(algo, gpu, selected.key, backend, env, platform, deviceEnv),
    };
  }
  const platformBuild = platform === "win32" ? "win" : "lin";
  const roots = [ path.join(__dirname, "libs"), path.join(__dirname, "build", platformBuild, "Release") ];
  // The Windows multicompiler build exports worker/runtime pairs separately from node-gyp.
  // Keep packaged and legacy workers first, and resolve runtimes beside the selected addon.
  if (platform === "win32") { roots.push(path.join(__dirname, "build", "win", "compilers")); }
  if (env["MOM_NATIVE_DIR"]) { roots.unshift(env["MOM_NATIVE_DIR"]); }
  const addon = roots.map((root) => path.resolve(root, selected.addon)).find(fs.existsSync);
  if (!addon) {
    const missing = `Missing ${selected.addon} for ${gpu}/${algo}`;
    // Falling back to the default tuned image is not safe on integrated Intel GPUs: XeLP
    // can fail linking its ESIMD/DPAS code before the requested portable kernel is submitted.
    if (env["MOM_COMPILER_POLICY_STRICT"] === "1" || gpu === "intel_igpu") { throw new Error(missing); }
    const sm = gpu === "nvidia" ? nvidiaComputeCapability(env) : null;
    if (gpu === "nvidia" && (sm ?? 0) < 80) {
      const capability = sm === null ? "unknown NVIDIA compute capability" : `NVIDIA compute capability SM${sm}`;
      throw new Error(`${missing}: ${capability} cannot use the SM80-only default worker`);
    }
    // Only the AdaptiveCpp CUDA worker specializes the per-period program on NVIDIA.
    if (gpu === "nvidia" && PROGPOW_ALGOS.has(algo)) { throw new Error(missing); }
    return kernelWorkerEnv(algo, gpu, null, backend, env, platform, deviceEnv);
  }
  const libDir = path.dirname(addon);
  /** @type {NodeJS.ProcessEnv} */
  const result = {
    MOM_NATIVE_PATH: addon,
    MOM_RUNTIME_DIR: libDir,
    MOM_SYCL_COMPILER: selected.key,
    ...kernelWorkerEnv(algo, gpu, selected.key, backend, env, platform, deviceEnv),
  };
  const localBuild = path.join(__dirname, "build", platformBuild);
  if (fs.existsSync(localBuild)) { result["MOM_JIT_CACHE_DIR"] = path.join(localBuild, ".jit-cache"); }
  if (dpcppCompilerKeys.has(selected.key)) {
    Object.assign(result, dpcppCacheEnv(algo, selected.key, intelGpu, platform, env, localBuild));
  }
  return Object.assign(result, runtimeSearchPathEnv(libDir, selected.key, gpu, platform, env));
}

// Runtime caching defaults off; avoid recompiling large GPU kernels on every miner restart.
// Windows Intel workers isolate algorithms because sharing one persistent cache can make a
// WalaHash compile return incorrect XelisHashV3 code. Other workers preserve their cache path.
/** @param {string} algo @param {string} key @param {boolean} intelGpu
 * @param {NodeJS.Platform} platform @param {NodeJS.ProcessEnv} env @param {string} localBuild
 * @returns {NodeJS.ProcessEnv} */
function dpcppCacheEnv(algo, key, intelGpu, platform, env, localBuild) {
  /** @type {NodeJS.ProcessEnv} */
  const result = { SYCL_CACHE_PERSISTENT: env["SYCL_CACHE_PERSISTENT"] ?? "1" };
  if (platform === "win32" && intelGpu) {
    const cacheRoot = env["SYCL_CACHE_DIR"] || (fs.existsSync(localBuild)
      ? path.join(localBuild, ".sycl-cache")
      : env["LOCALAPPDATA"] && path.join(env["LOCALAPPDATA"], "mom-sycl-cache"));
    if (cacheRoot) {
      const algoKey = algo.replace(/[^A-Za-z0-9_.-]/g, "_");
      result["SYCL_CACHE_DIR"] = path.join(cacheRoot, key, algoKey);
    }
  } else if (platform === "win32" && fs.existsSync(localBuild) && env["SYCL_CACHE_DIR"] === undefined) {
    result["SYCL_CACHE_DIR"] = path.join(localBuild, ".sycl-cache");
  }
  return result;
}

// Each compiler ships beside its own SYCL runtime. Workers are separate processes, so putting
// only the selected directory first avoids same-SONAME collisions (notably DPC++ libsycl) while
// still allowing the policy to switch compilers when an algorithm changes.
// Windows portable SYCL/UR uses oneAPI. Linux keeps DPC++.
/** @param {string} libDir @param {string} key @param {string} gpu @param {NodeJS.Platform} platform
 * @param {NodeJS.ProcessEnv} env @returns {NodeJS.ProcessEnv} */
function runtimeSearchPathEnv(libDir, key, gpu, platform, env) {
  const isWin = platform === "win32";
  const sharedRuntime = key === "dpcpp-opencl"
    ? path.join(path.dirname(libDir), isWin ? "oneapi" : "dpcpp")
    : null;
  // Windows loads compiler runtimes and AdaptiveCpp backend-plugin dependencies through PATH. Keep the selected worker
  // ahead of the shared package root so same-named oneAPI/DPC++/ACPP DLLs cannot cross-load when policy switches
  // compiler for the next algorithm. Use the inherited key as enumerated, like helper.js normalizeWindowsPathKey:
  // Windows environments answer hasOwn("Path") for an inherited "PATH" too, and a second spelling would sit beside it.
  const envKey = isWin ? Object.keys(env).find((name) => name.toLowerCase() === "path") || "PATH" : "LD_LIBRARY_PATH";
  const extra = isWin ? null : linuxVendorRuntimeDirectory(gpu, env);
  return {
    [envKey]: [ libDir, path.join(libDir, "hipSYCL"), sharedRuntime, extra, env[envKey] ]
      .filter(Boolean).join(path.delimiter),
  };
}

/** Kernel/device selection is shared by static workers and Engineering addons; it must not
 * depend on finding an application library on disk.
 * @param {string} algo @param {string} gpu @param {string | null} key @param {string} backend
 * @param {NodeJS.ProcessEnv} env @param {NodeJS.Platform} platform @param {NodeJS.ProcessEnv} deviceEnv */
function kernelWorkerEnv(algo, gpu, key, backend, env, platform, deviceEnv) {
  /** @type {NodeJS.ProcessEnv} */
  const result = { ...deviceEnv };
  const syclNativeVariable = syclNativeVariables[algo];
  if (syclNativeVariable) { result[syclNativeVariable] = backend === "sycl-native" ? "1" : "0"; }
  // A launcher fallback still uses the requested kernel, but its compiler is unknown.
  if (key === null) { return result; }
  const index = gpuIndex({ ...env, ...result });
  // Select only the matching backend; an ACPP CUDA image must not be sent through llvm-spirv.
  const acppTarget = adaptiveCppTargets[key];
  if (acppTarget) {
    if (!adaptiveCppBackends.has(backend)) {
      throw new Error(`${backend} is incompatible with the AdaptiveCpp ${acppTarget.name} worker`);
    }
    result["ACPP_VISIBILITY_MASK"] = acppTarget.mask;
    // AdaptiveCpp never evicts these programs. KawPoW alone adds about 480 entries of 70 KB each per day.
    // Skipping writes also means recompiling the few fixed kernels at worker startup.
    if (PROGPOW_ALGOS.has(algo)) {
      result["ACPP_RT_NO_JIT_CACHE_POPULATION"] = env["ACPP_RT_NO_JIT_CACHE_POPULATION"] || "1";
    }
  }
  if (key === "dpcpp" && gpu === "nvidia") {
    if (backend === "sycl-opencl" || backend === "sycl-l0") {
      throw new Error(`${backend} is incompatible with the DPC++ CUDA worker`);
    }
    result["ONEAPI_DEVICE_SELECTOR"] = index === null ? "cuda:gpu" : `cuda:${index}`;
  }
  if ((key === "dpcpp" || key === "oneapi") && gpu === "intel") {
    result["ONEAPI_DEVICE_SELECTOR"] = backend === "sycl-opencl" ? "opencl:gpu" : "level_zero:gpu";
  }
  if (gpu === "intel" && dpcppCompilerKeys.has(key)) {
    // Full-ReBAR allocations still fail safely if they exceed physical VRAM.
    result["UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"] = env["UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"] || "1";
    if (intelUncompressedAlgos.has(algo)) {
      if (platform === "win32") {
        result["MOM_INTEL_UNCOMPRESSED"] = env["MOM_INTEL_UNCOMPRESSED"] || "1";
      } else if (env["RenderCompressedBuffersEnabled"] === undefined) {
        result["NEOReadDebugKeys"] = "1";
        result["RenderCompressedBuffersEnabled"] = "0";
      }
    }
    // Arc A770 (Alchemist) has no FP64 units. HooHash's filter keeps FP64 only for each nonlinear term's argument, and
    // the Linux compute runtime emulates it in integer code when NEO_FP64_EMULATION=1 (a release variable). Emulated
    // operations matched host math on 2^20 arguments; the worker's device test still checks the filter at start. Only
    // this worker gets the variable: with FP64 reported, Alchemist would lose the tuning that detects it by its lack.
    if (algo === "hoohash" && platform !== "win32" && env["NEO_FP64_EMULATION"] === undefined) {
      result["NEO_FP64_EMULATION"] = "1";
    }
  }
  if (key === "dpcpp-opencl") {
    const intelGpu = gpu === "intel" || gpu === "intel_igpu";
    const genericDefaultL0 = backend === "sycl" && intelGpu;
    result["ONEAPI_DEVICE_SELECTOR"] = backend === "sycl-l0" || genericDefaultL0
      ? "level_zero:gpu" : `opencl:${openclDeviceType(env)}`;
  }
  return result;
}

module.exports = {
  parse, parseReportedAlgoParam, selection, envSelection, workerEnv, gpuFromEnv, nvidiaComputeCapability,
  validateBackend, validBackends, vendorDeviceEnv,
};
