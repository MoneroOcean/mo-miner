"use strict";

const { errorMessage, isObject, isReservedKey, ownValue } = require("../helper/validate");

/** @typedef {{cpu_sockets: number, cpu_threads: number, cpu_l3cache: number}} CpuInfo */
/** @typedef {{
 *   existsSync(path: string): boolean,
 *   readFileSync(path: string, encoding: "utf8"): string,
 *   readdirSync(path: string): string[],
 * }} EnvironmentFileSystem */
/** @typedef {{cpus(): import("node:os").CpuInfo[]}} EnvironmentOperatingSystem */
/** @typedef {{platform: NodeJS.Platform, env: NodeJS.ProcessEnv}} EnvironmentProcess */

/**
 * @param {{
 *   fs: EnvironmentFileSystem,
 *   os: EnvironmentOperatingSystem,
 *   process: EnvironmentProcess,
 *   opt: MinerOptions,
 *   compilerPolicy: typeof import("../compiler-policy"),
 *   gpuTuning: typeof import("../gpu-tuning"),
 *   normalizeAlgoName(algo: string | null | undefined): string | null | undefined,
 *   requestedJobBackend(algo: string): string,
 *   jobBackend(algo: string): string,
 *   resolvedDeviceList(algo: string, configured: string, heuristic: string | DeviceEntry[], tuning?: GpuTuning,
 *     saved?: string, boundedDevices?: Set<string>): string,
 *   configuredTuning(algo: string): GpuTuning,
 * }} dependencies
 */
module.exports = ({
  fs, os, process, opt, compilerPolicy, gpuTuning, normalizeAlgoName,
  requestedJobBackend, jobBackend, resolvedDeviceList, configuredTuning,
}) => {

  // Device selection and donation respect discovery's per-device/VRAM eligibility.
  /** @type {Map<string, ReturnType<typeof gpuTuning.parseDeviceList>>} */
  const discoveredDevices = new Map();

  // Keep the original inline settings separate from the completed profiles used for rate comparisons.
  const savedPearlDev = ownValue(opt.algo_params, "pearlhash")?.dev;

  /** @returns {CpuInfo} */
  function fallbackCpuInfo() { return { cpu_sockets: 1, cpu_threads: os.cpus().length || 1, cpu_l3cache: 0 }; }

  /** @param {string} cpuinfo */
  function cpuSocketCount(cpuinfo) {
    const physicalIds = new Set();
    for (const match of cpuinfo.matchAll(/^physical id\s*:\s*(.+)$/gm)) { physicalIds.add(match[1]); }
    return physicalIds.size || 1;
  }

  /** @param {string} sizeText */
  function cacheSizeBytes(sizeText) {
    const size = sizeText.match(/^(\d+)([KMG])$/i);
    if (!size) { return 0; }
    const unit = size[2] && size[2].toUpperCase();
    const multiplier = unit === "K" ? 1024 : unit === "M" ? 1024 * 1024 : unit === "G" ? 1024 * 1024 * 1024 : 0;
    const bytes = Number(size[1]) * multiplier;
    return Number.isSafeInteger(bytes) ? bytes : 0;
  }

  /** @param {string} base @param {Set<string>} l3Ids */
  function l3CacheEntryBytes(base, l3Ids) {
    try {
      if (fs.readFileSync(`${base}/type`, "utf8").trim() !== "Unified" ||
          fs.readFileSync(`${base}/level`, "utf8").trim() !== "3") { return 0; }
      const sharedCpuList = `${base}/shared_cpu_list`;
      const id = fs.existsSync(sharedCpuList) ? fs.readFileSync(sharedCpuList, "utf8").trim() : base;
      if (l3Ids.has(id)) { return 0; }
      l3Ids.add(id);
      return cacheSizeBytes(fs.readFileSync(`${base}/size`, "utf8").trim());
    } catch {
      return 0;
    }
  }

  function l3CacheBytes() {
    let l3cache = 0;
    const l3Ids = new Set();
    const cpuDirs = fs.readdirSync("/sys/devices/system/cpu").filter((name) => /^cpu\d+$/.test(name));
    for (const index of cpuDirs) {
      const cacheDir = `/sys/devices/system/cpu/${index}/cache`;
      if (!fs.existsSync(cacheDir)) { continue; }
      for (const entry of fs.readdirSync(cacheDir)) { l3cache += l3CacheEntryBytes(`${cacheDir}/${entry}`, l3Ids); }
    }
    return l3cache;
  }

  // CPU sockets, logical threads, and total distinct L3 bytes from Linux procfs/sysfs; elsewhere, or
  // on any read failure, fall back to os.cpus() with an unknown L3 size.
  function detectCpu() {
    const fallback = fallbackCpuInfo();
    try {
      if (process.platform === "win32" || !fs.existsSync("/proc/cpuinfo")) { return fallback; }
      const cpuinfo = fs.readFileSync("/proc/cpuinfo", "utf8");
      const processorCount = (cpuinfo.match(/^processor\s*:/gm) || []).length;
      return {
        cpu_sockets: cpuSocketCount(cpuinfo),
        cpu_threads: processorCount || fallback.cpu_threads,
        cpu_l3cache: l3CacheBytes(),
      };
    } catch {
      return fallback;
    }
  }

  function useMsrTuning() { return process.platform !== "win32" && process.env["MOM_SKIP_MSR"] !== "1"; }

  // Split discovery's device lists and @backend:<algo> hints before either consumer uses them.
  // Validate every entry first, including hints without a device list.
  /** @param {Record<string, string>} params @returns {{devices: Map<string, string>, backends: Map<string, string>}} */
  function discoveryEntries(params) {
    if (!isObject(params)) { throw new Error("Algorithm parameters must be an object"); }
    const devices = new Map(), backends = new Map();
    const prefix = "@backend:";
    for (const [ key, value ] of Object.entries(params)) {
      const hint = key.startsWith(prefix), algo = hint ? key.slice(prefix.length) : key;
      if (!/^[a-z0-9][a-z0-9_./-]*$/i.test(algo) || isReservedKey(algo)) {
        throw new Error(`Invalid algorithm parameter key: ${key}`);
      }
      if (typeof value !== "string" || value === "") { throw new Error(`Invalid algorithm parameters for ${key}`); }
      (hint ? backends : devices).set(algo, value);
    }
    return { devices, backends };
  }

  // Merge the core's device discovery into opt.algo_params: apply backend hints to auto entries, add
  // newly discovered algorithms, and complete configured device lists with discovered tuning.
  /** @param {Record<string, string>} params */
  function addAlgoParams(params) {
    const { devices, backends } = discoveryEntries(params);
    discoveredDevices.clear();
    for (const [ algo, value ] of backends) {
      const configured = ownValue(opt.algo_params, algo);
      if (configured && (!configured.backend || configured.backend === "auto")) {
        configured.backend = compilerPolicy.validateBackend(value);
      }
    }
    for (const [ algo, rawDev ] of devices) {
      const discovered = gpuTuning.parseDeviceList(rawDev, algo);
      discoveredDevices.set(algo, discovered);
      const configured = ownValue(opt.algo_params, algo);
      if (!configured) {
        opt.algo_params[algo] = {
          dev: gpuTuning.formatDeviceList(discovered),
          perf: null,
          backend: compilerPolicy.validateBackend(backends.get(algo) ?? "auto"),
          tuning: {},
        };
      } else {
        configured.dev = resolvedDeviceList(algo, configured.dev, discovered, configured.tuning);
      }
    }
  }

  /** @param {string} algo @param {string} dev */
  function donationAlgoSupported(algo, dev) {
    const discovered = discoveredDevices.get(algo);
    if (!discovered) { return false; }
    return gpuTuning.parseDeviceList(dev, algo).every((entry) =>
      discovered.some((candidate) => candidate.device === entry.device));
  }

  // Report each discovered algorithm's resolved device list, annotated with its GPU backend, for the
  // algorithms directive.
  /** @param {Record<string, string>} params @returns {Record<string, string>} */
  function publicAlgoParams(params) {
    const { devices, backends } = discoveryEntries(params);
    /** @type {Record<string, string>} */
    const result = {};
    for (const [ algo, rawDev ] of devices) {
      const configured = ownValue(opt.algo_params, algo)?.dev || rawDev;
      const dev = resolvedDeviceList(algo, configured, rawDev, configuredTuning(algo));
      if (!/\bgpu\d+/i.test(dev)) {
        result[algo] = dev;
        continue;
      }
      const requested = requestedJobBackend(algo);
      const hinted = backends.get(algo);
      const resolved = requested === "auto" ? compilerPolicy.validateBackend(hinted || jobBackend(algo)) : requested;
      const label = requested === "auto" && resolved !== "auto" ? `auto[${resolved}]` : resolved;
      result[algo] = `${dev}:${label}`;
    }
    return result;
  }

  // Narrow opt.algo_params to what this run may mine. A fixed algorithm gets its own entry with --job.dev
  // applied and keeps every other discovered algorithm narrowed to its devices, so donation can fall back
  // to a measured algorithm; automatic mode keeps discovered algorithms restricted to the requested
  // devices and per-device process budget. Measured perf is reset when the effective device geometry
  // changed. Returns false when nothing remains. Requires addAlgoParams to have run first.
  function prepareAlgoParams() {
    const algo = normalizeAlgoName(opt.job.algo);
    const requestedDev = opt.job.dev_request;
    if (!algo && requestedDev === undefined) { return true; }
    const detected = algo ? ownValue(opt.algo_params, algo) : undefined;
    let algoParam = detected || { dev: opt.job.dev, perf: null, backend: "auto", tuning: {}};
    // An explicit device, including "cpu", overrides discovery while inheriting omitted GPU tuning.
    if (algo && requestedDev !== undefined) {
      algoParam = {
        ...algoParam,
        dev: algo === "pearlhash"
          ? resolvedDeviceList(algo, requestedDev, discoveredDevices.get(algo) ?? [], algoParam.tuning, savedPearlDev)
          : resolvedDeviceList(algo, requestedDev, detected ? detected.dev : requestedDev, algoParam.tuning),
      };
    }
    if (algo) { opt.job.algo = algo; }
    // Donation must never widen the user's mining device set or process count. Retain discovery's
    // per-algorithm capability and VRAM decisions within the selected per-device process budget.
    const selectedProcesses = new Map();
    const selectedEntries = gpuTuning.parseDeviceList(
      algo ? algoParam.dev : /** @type {string} */ (requestedDev), algo || "");
    const boundedDevices = new Set();
    const requestedParts = requestedDev?.split(",") || [];
    for (const [ index, entry ] of selectedEntries.entries()) {
      // Bare auto selectors retain discovery's optimized worker geometry. An explicit process
      // suffix (including ^1), or repeated entries for one device, sets a concrete total budget.
      if (requestedParts[index]?.includes("^") || selectedProcesses.has(entry.device)) {
        boundedDevices.add(entry.device);
      }
      selectedProcesses.set(entry.device, (selectedProcesses.get(entry.device) || 0) + entry.processes);
    }

    /** @type {Record<string, AlgoParam>} */
    const compatible = {};
    for (const [ candidateAlgo, candidate ] of Object.entries(opt.algo_params)) {
      const discovery = discoveredDevices.get(candidateAlgo);
      if (!discovery) { continue; }
      const discovered = new Set(discovery.map((entry) => entry.device));
      let selectedDev = candidateAlgo === algo ? algoParam.dev : candidate.dev;
      if (!algo) {
        // Filter before parsing *B, whose meaning depends on the selected algorithm.
        const parts = requestedParts.filter((_, i) => discovered.has(selectedEntries[i]?.device ?? ""));
        if (!parts.length) { continue; }
        try {
          selectedDev = resolvedDeviceList(candidateAlgo, parts.join(","), discovery, candidate.tuning,
            candidateAlgo === "pearlhash" ? savedPearlDev : candidate.dev, boundedDevices);
        } catch (error) {
          throw new Error(`Selected device tuning is not supported for ${candidateAlgo}: ` +
            errorMessage(error), { cause: error });
        }
      }
      const resolved = gpuTuning.parseDeviceList(selectedDev, candidateAlgo);
      const remainingProcesses = new Map(selectedProcesses);
      const entries = [];
      for (const entry of resolved) {
        if (!discovered.has(entry.device)) { continue; }
        // Unbounded auto selections already carry the discovered geometry.
        if (!algo && !boundedDevices.has(entry.device)) {
          entries.push(entry);
          continue;
        }
        const remaining = remainingProcesses.get(entry.device) || 0;
        if (!remaining) { continue; }
        const processes = Math.min(entry.processes, remaining);
        remainingProcesses.set(entry.device, remaining - processes);
        entries.push({ ...entry, processes });
      }
      if (entries.length) {
        const dev = gpuTuning.formatDeviceList(entries);
        // A measured rate belongs to its effective device geometry, not a narrowed selection.
        // Disabled (zero) entries must remain disabled rather than becoming missing benchmarks.
        const previous = candidate.dev.split(",").sort().join(",");
        const selected = dev.split(",").sort().join(",");
        compatible[candidateAlgo] = {
          ...candidate,
          dev,
          perf: !algo && candidate.perf !== null && candidate.perf > 0 && previous !== selected ? null : candidate.perf,
        };
      }
    }
    if (algo) { compatible[algo] = algoParam; }
    opt.algo_params = compatible;
    return Object.keys(compatible).length > 0;
  }

  return { detectCpu, useMsrTuning, addAlgoParams, publicAlgoParams, prepareAlgoParams, donationAlgoSupported };
};
