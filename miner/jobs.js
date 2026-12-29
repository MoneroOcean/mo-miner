"use strict";

const crypto = require("node:crypto");
const { nonceMaskHex, reverseHex } = require("../helper/hash");
const { hexWithoutPrefix, isValidNonce } = require("./submission");
const { normalizeAlgoName, algorithmRecord } = require("./algorithms");
const { PEARLHASH_V4_INPUT_BYTES, invalidLiveField, isNonceHex } =
  require("../helper/worker-protocol");
const { isPositiveNumber, isSafeIntegerAtLeast, ownValue } = require("../helper/validate");

// Supported headers are small; leave ample room without forwarding an unbounded pool blob.
const MAX_MINING_BLOB_HEX_CHARS = 64 * 1024 * 2;

/**
 * @param {{
 *   h: typeof import("../helper"),
 *   opt: MinerOptions,
 *   process: NodeJS.Process,
 *   compilerPolicy: typeof import("../compiler-policy"),
 *   gpuTuning: typeof import("../gpu-tuning"),
 *   messageHandler: WorkerMessageHandler,
 *   isExiting(): boolean,
 *   getComputeCore(): ComputeCore | null,
 *   getLastJob(): MiningJob | null,
 *   setLastJob(job: MiningJob): void,
 * }} dependencies
 */
module.exports = ({
  h, opt, process, compilerPolicy, gpuTuning,
  messageHandler, isExiting,
  getComputeCore, getLastJob, setLastJob,
}) => {

  // Pool job IDs may be reused, so live results also carry our own per-job identity.
  let liveJobToken = 0n;

  // Apply an algorithm preset over the saved MSRs, or restore those MSRs unchanged at shutdown.
  /** @param {string} [algo] */
  function writeMsrs(algo) {
    const computeCore = getComputeCore();
    if (!computeCore || !Object.keys(opt.default_msrs).length) { return; }
    const msrs = h.pack_msr(opt.default_msrs);
    if (algo !== undefined) { msrs["algo"] = algo; }
    computeCore.emit_to("write_msr", msrs);
  }

  /** @param {string} algo */
  function requestedJobBackend(algo) {
    const algoParam = ownValue(opt.algo_params, algo);
    const configured = algoParam && algoParam.backend !== "auto" ? algoParam.backend : opt.job.backend;
    return compilerPolicy.validateBackend(configured || "auto");
  }

  // Resolve "auto" to the compiler policy's backend for the detected GPU vendor and NVIDIA SM.
  /** @param {string} algo @param {string} [requested] */
  function jobBackend(algo, requested = requestedJobBackend(algo)) {
    return requested !== "auto" ? requested
      : compilerPolicy.envSelection(algo, process.env, process.platform)?.backend ?? "auto";
  }

  /**
   * @param {string} algo
   * @param {GpuTuning} heuristic
   * @param {GpuTuning} named
   * @param {GpuTuning} entry
   * @returns {GpuTuning}
   */
  function mergeDeviceTuning(algo, heuristic, named, entry) {
    const tuning = { ...heuristic, ...named, ...entry };
    // Explicit M can bypass discovery in bench/test. Rank 1024 still needs K >= 16 * rank.
    if (algo === "pearlhash" && tuning.rank === 1024 && tuning.k === undefined) { tuning.k = 16384; }
    // Larger M can overflow M*K at the paired discovery depth.
    if (algo === "pearlhash" && heuristic.k === 16384 && heuristic.rank === 128 &&
        (heuristic.m === 65536 || heuristic.m === 16384) && heuristic.n === 4 * heuristic.m &&
        entry.k === undefined && named.k === undefined && tuning.rank !== 1024 &&
        (tuning.m !== heuristic.m || tuning.n !== heuristic.n || tuning.rank !== heuristic.rank)) {
      tuning.k = 8192;
    }
    // Beam's automatic workgroup depends on the selected memory layout. Discovery reports the
    // default layout's workgroup; when a user changes only the layout, leave workgroup unresolved
    // so the hashing worker derives the correct device-specific value for that layout.
    const requestedBeamLayout = entry.layout ?? named.layout;
    if (algo === "beamhash3" && requestedBeamLayout && requestedBeamLayout !== "auto" &&
      entry.workgroup === undefined && named.workgroup === undefined) {
      delete tuning.workgroup;
    }
    return tuning;
  }

  // Match workers before merging any fields. Only the original discovery profile can supply an
  // implicit depth. Named tuning, saved inline fields, and the job selector override it in that order.
  /**
   * @param {string} algo
   * @param {string} configuredDev
   * @param {string | DeviceEntry[]} heuristicDev
   * @param {GpuTuning} [namedTuning]
   * @param {string} [savedDev]
   * @param {Set<string>} [boundedDevices]
   */
  function resolvedDeviceList(algo, configuredDev, heuristicDev, namedTuning = {}, savedDev, boundedDevices) {
    const configured = gpuTuning.parseDeviceList(configuredDev, algo);
    const heuristic = typeof heuristicDev === "string" ? gpuTuning.parseDeviceList(heuristicDev, algo) : heuristicDev;
    const saved = savedDev ? gpuTuning.parseDeviceList(savedDev, algo) : [];
    const primaryField = gpuTuning.primaryTuningField(algo);
    const parts = configuredDev.split(","), savedParts = savedDev?.split(",");
    const offsets = new Map();
    const result = [];
    for (const [ index, entry ] of configured.entries()) {
      const { device } = entry;
      const gpu = device.startsWith("gpu");
      if (!gpu && !boundedDevices) {
        result.push(entry);
        continue;
      }
      const defaults = heuristic.filter((candidate) => candidate.device === device);
      const inline = saved.filter((candidate) => candidate.device === device);
      const pearl = algo === "pearlhash" && gpu;
      // An explicit ^1 is a budget even though the parsed process count equals the default.
      const bare = pearl && inline.length === 1 && inline[0]?.tuning.m === undefined &&
        inline[0]?.processes === 1 && !savedParts?.[saved.indexOf(inline[0])]?.includes("^");
      const profiles = inline.length && !bare ? inline : defaults;
      // Each repeated Pearl selector addresses one worker in order. A process suffix repeats
      // one profile, whereas a bare selector expands to all available profiles for the device.
      const offset = offsets.get(device) || 0;
      if (pearl) { offsets.set(device, offset + 1); }
      const expand = boundedDevices ? !boundedDevices.has(device) :
        entry.tuning[primaryField] === undefined && entry.processes === 1 &&
        (!pearl || !parts[index]?.includes("^")) &&
        !configured.some((other) => other !== entry && other.device === device);
      const count = expand || !gpu ? Math.max(1, profiles.length) : 1;
      for (let i = offset; i < offset + count; ++i) {
        const profile = profiles[i] ?? profiles[0];
        const savedWorker = inline[i] ?? inline[0];
        const processes = boundedDevices && expand ? (savedWorker ?? profile)?.processes ?? 1 : entry.processes;
        // Only intensity is additive. Matrix rows and seed workgroups describe a single worker.
        const base = !boundedDevices && !expand && primaryField === "intensity" && defaults.length > 1
          ? { intensity: defaults.reduce((sum, candidate) => sum + (candidate.tuning.intensity || 0), 0) }
          : (pearl ? defaults[i] ?? defaults[0] : profile)?.tuning ?? {};
        const overrides = pearl ? { ...savedWorker?.tuning, ...entry.tuning } : entry.tuning;
        const tuning = gpu ? mergeDeviceTuning(algo, base, namedTuning, overrides) : { ...base, ...overrides };
        result.push({ device, processes, tuning });
      }
    }
    return gpuTuning.formatDeviceList(result);
  }

  /** @param {string} algo @returns {GpuTuning} */
  function configuredTuning(algo) { return ownValue(opt.algo_params, algo)?.tuning || {}; }

  // The job-wide PearlHash matrix shape: explicit tuning, else the GPU policy profile, else defaults.
  /** @param {string | undefined} dev */
  function pearlhashShape(dev) {
    const entries = typeof dev === "string" ? gpuTuning.parseDeviceList(dev, "pearlhash") : [];
    // CPU workers cannot share every GPU profile. Use a CPU entry as the common job shape when
    // present; complete GPU tuning is applied independently at the worker boundary.
    const baseEntry = entries.find((entry) => !entry.device.startsWith("gpu")) || entries[0];
    const tuning = { ...configuredTuning("pearlhash"), ...baseEntry?.tuning };
    const gpu = baseEntry?.device.startsWith("gpu") ? compilerPolicy.gpuFromEnv(process.env) : "";
    const profile = gpu ? compilerPolicy.selection("pearlhash", gpu, process.platform)?.pearlhashProfile : null;
    const m = tuning.m ?? profile?.m ?? 131072;
    return {
      m,
      // An explicit M alone means a square matrix, matching per-worker tuning.
      n: tuning.n ?? tuning.m ?? profile?.n ?? m,
      k: tuning.k ?? profile?.k ?? 4096,
      rank: tuning.rank ?? profile?.rank ?? 256,
    };
  }

  /** Parse a 32-bit unsigned seed, slot, or stride in decimal, hex, or decimal-first auto mode.
   * @param {unknown} value @param {"decimal" | "hex" | "auto"} [mode] @returns {number | null} */
  function pearlSeedValue(value, mode = "auto") {
    if (isSafeIntegerAtLeast(value, 0) && value <= 0xffffffff) { return value; }
    const pattern = mode === "decimal" ? /^\d{1,16}$/ : /^[0-9a-f]{1,16}$/i;
    if (typeof value !== "string" || !pattern.test(value)) { return null; }
    const hex = mode === "hex" || (mode === "auto" && !/^\d+$/.test(value));
    const parsed = BigInt(hex ? "0x" + value : value);
    return parsed <= 0xffffffffn ? Number(parsed) : null;
  }

  /** @param {unknown} value @returns {number | null} */
  function pearlSeedStride(value) {
    const stride = pearlSeedValue(value, "decimal");
    return stride !== null && stride > 0 && (stride & (stride - 1)) === 0 ? stride : null;
  }

  /** @param {number} slot @param {number} stride @param {number} threadCount @returns {string} */
  function randomPearlSeed(slot, stride, threadCount) {
    const maximum = 0xffffffffn - BigInt(threadCount - 1) * BigInt(stride);
    const slotWide = BigInt(slot);
    if (threadCount < 1 || maximum < slotWide) { throw new Error("PearlHash seed range is exhausted"); }
    const choices = (maximum - slotWide) / BigInt(stride) + 1n;
    const random = BigInt(crypto.randomBytes(4).readUInt32BE(0));
    const start = (random % choices) * BigInt(stride) + slotWide;
    return Number(start).toString(16).padStart(8, "0");
  }

  // Resume a PearlHash seed for the same job input and seed partition: the pool job's nonce (carried by the pool, or the
  // workers' recorded progress) when seed splitting was negotiated, else the controller's last seed for this pool and
  // header. That last seed is the start of a search, so a pool job whose workers already reported progress (they stopped)
  // never reuses it: without negotiated splitting it gets a fresh random seed.
  /** @param {PoolJob} poolJob @param {number} pool_id @param {number} slot @param {number} stride
   * @param {boolean} accepted @returns {string | undefined} */
  function reusablePearlSeed(poolJob, pool_id, slot, stride, accepted) {
    if (accepted && poolJob.nonce !== undefined) {
      const carried = pearlSeedValue(poolJob.nonce, "hex");
      if (carried !== null && carried % stride === slot) { return carried.toString(16).padStart(8, "0"); }
    }
    const last = getLastJob();
    if (poolJob.nonce !== undefined || !last || last.algo !== "pearlhash" || last.pool_id !== pool_id ||
        (last.nonce_stride !== undefined) !== accepted) { return undefined; }
    const input = poolJob.blob || poolJob.blob_hex || "";
    if (!input || last.blob_hex !== input) { return undefined; }
    const lastStride = last.nonce_stride === undefined ? 1 : pearlSeedStride(last.nonce_stride);
    const lastSeed = pearlSeedValue(last.nonce, "hex");
    if (lastStride !== stride || lastSeed === null || lastSeed % stride !== slot) { return undefined; }
    return lastSeed.toString(16).padStart(8, "0");
  }

  // Choose the PearlHash start seed inside the negotiated slot/stride partition (slot 0, stride 1
  // without the pearl-seed-split extension). A fresh seed is random so restarts do not overlap.
  /** @param {MiningJob} job @param {PoolJob} poolJob @param {number} pool_id */
  function finalizePearlSeed(job, poolJob, pool_id) {
    const accepted = opt.pools[pool_id]?.extensions?.includes("pearl-seed-split") === true;
    const rawStride = accepted ? poolJob.nonce_stride : undefined;
    const stride = rawStride === undefined ? 1 : pearlSeedStride(rawStride);
    if (stride === null) { throw new Error("Invalid PearlHash seed stride"); }
    const slot = accepted && poolJob.nonce_slot !== undefined ? pearlSeedValue(poolJob.nonce_slot) : 0;
    if (slot === null || slot >= stride) { throw new Error("Invalid PearlHash seed slot"); }
    const resumed = reusablePearlSeed(poolJob, pool_id, slot, stride, accepted);
    job.nonce = resumed || randomPearlSeed(slot, stride, h.get_dev_threads(job.dev));
    if (accepted) {
      // Carry the validated effective stride even when the proxy omitted its default of one.
      job.nonce_stride = stride;
    } else {
      // A downstream proxy may include these fields without an acknowledged extension. Ignore
      // them, while still assigning a random direct-pool seed to avoid an all-zero overlap.
      delete job.nonce_stride;
    }
  }

  // Certificate V4 (FP8) jobs use one fixed shape on every device: V3 tuning (k, rank) never applies to them. B stays
  // resident per parent, so a wide n amortizes its preparation, a deep k amortizes each attempt's A preparation, and
  // m = 4096 keeps A (24 MiB) inside a 32 MiB L2 while halving B's DRAM read bandwidth vs 2048.
  const PEARLHASH_V4_SHAPE = Object.freeze({ m: 4096, n: 589824, k: 6144, rank: 32 });

  // Set the certificate version and matrix shape PearlHash jobs carry to the native core.
  /** @param {MiningJob} job */
  function addPearlHashJobFields(job) {
    const v4 = job.pearlhash_cert_version === 4;
    const shape = v4 ? PEARLHASH_V4_SHAPE : pearlhashShape(job.dev);
    if (job.pearlhash_cert_version === undefined) { job.pearlhash_cert_version = 3; }
    if (!v4 && job.pearlhash_cert_version !== 3) { throw new Error("Unsupported PearlHash certificate version"); }
    job.noncebytes = 8;
    gpuTuning.setPearlJobShape(job, shape);
  }

  // The algorithm-independent part of a mining job built from a pool job.
  /** @param {PoolJob} poolJob @param {string} algo @param {string} dev @param {number} pool_id @returns {MiningJob} */
  function baseJob(poolJob, algo, dev, pool_id) {
    const pool = opt.pools[pool_id];
    if (!pool) { throw new Error(`Unknown pool ${pool_id}`); }
    const backendRequest = requestedJobBackend(algo);
    /** @type {MiningJob} */
    const job = {
      algo:       algo,
      dev:        dev,
      worker_id:  poolJob.id ?? poolJob.worker_id ?? pool.worker_id ?? pool.login,
      job_id:     poolJob.job_id ?? "",
      header_hash: poolJob.header_hash || "",
      nonce:      algo === "pearlhash" ? 0 : poolJob.nonce ?? 0,
      height:     poolJob.height ?? 0,
      pool_id:    pool_id,
      backend_request: backendRequest,
      backend:    jobBackend(algo, backendRequest),
    };
    if (typeof poolJob.job_token === "string") { job.job_token = poolJob.job_token; }
    const seed = poolJob.seed_hash || poolJob.seed_hex;
    if (seed !== undefined) { job.seed_hex = seed; }
    if (poolJob.difficulty !== undefined) { job.difficulty = poolJob.difficulty; }
    if (algo === "pearlhash") {
      if (poolJob.pearlhash_cert_version !== undefined) { job.pearlhash_cert_version = poolJob.pearlhash_cert_version; }
      if (poolJob.pearlhash_base_target !== undefined) { job.pearlhash_base_target = poolJob.pearlhash_base_target; }
      addPearlHashJobFields(job);
    }
    job.target = jobTarget(poolJob, job);
    return job;
  }

  // Nonce offsets of the fixed header kinds (AlgorithmRecord.header); all three carry an 8-byte nonce.
  const headerNonceOffsets = { hash32: 32, kaspa: 72, zcash: 108 };

  // Iron Fish pool jobs use a 180-byte header with the big-endian nonce at byte 172. Header values
  // do not affect benchmark cost, so keep the production shape deterministic and otherwise empty.
  const FISHHASH_BENCH_BLOB = "00".repeat(180);

  // Apply the fixed header layout shared by pool jobs and benchmarks. A bare hash needs space for its nonce.
  /** @param {MiningJob} job */
  function applyHeaderLayout(job) {
    const record = algorithmRecord(job.algo);
    const { header, nonce } = record;
    const layout = header ? { noncebytes: 8, nonceoffset: headerNonceOffsets[header] } : nonce;
    if (layout) { Object.assign(job, layout); }
    if (header === "hash32" && job.blob_hex?.length === 64) { job.blob_hex += "0000000000000000"; }
    if (job.algo === "c30") { job.proofsize = 42; }
    return record;
  }

  /** @param {unknown} value @param {string} algo @returns {number | bigint} */
  function validDifficulty(value, algo) {
    if (isPositiveNumber(value) || (typeof value === "bigint" && value > 0n)) { return value; }
    throw new Error(`Invalid ${algo} job difficulty`);
  }

  // The 256-bit or compact target hex the algorithm's native search compares against, from the
  // pool's target or, when absent, its difficulty.
  /** @param {PoolJob} poolJob @param {MiningJob} job */
  function jobTarget(poolJob, job) {
    const { algo } = job, record = algorithmRecord(algo);
    const explicitTarget = poolJob.target || "";
    if (algo === "pearlhash" && poolJob.pearlhash_base_target) {
      if (!job.pearlhash_k || !job.pearlhash_rank) { throw new Error("PearlHash job shape is incomplete"); }
      return h.pearlhashTarget(
        poolJob.pearlhash_base_target, job.pearlhash_k, job.pearlhash_rank,
        job.pearlhash_cert_version);
    }
    // These pools accept a 256-bit target (QPoW: the top half of its 512-bit bound, which is the same number).
    // Verthash applies its own Stratum difficulty scale.
    if (record.fullTarget) {
      if (explicitTarget) { return hexWithoutPrefix(explicitTarget).padStart(64, "0"); }
      const difficulty = validDifficulty(poolJob.difficulty, algo);
      return algo === "verthash" ? h.ethDiff2Target(difficulty, 256n) : h.fullDiff2Target(difficulty);
    }
    if (record.header !== "hash32") {
      if (explicitTarget) { return explicitTarget; }
      const difficulty = validDifficulty(poolJob.difficulty, algo);
      if (typeof difficulty === "number" && !Number.isInteger(difficulty)) {
        throw new Error(`Invalid ${algo} job difficulty`);
      }
      return h.diff2target(difficulty);
    }
    // Pool adapters normalize full targets to hexadecimal, including Ergo's decimal wire target.
    // Generic MoneroOcean jobs may still carry compact targets, converted through difficulty below.
    const targetHex = hexWithoutPrefix(explicitTarget);
    if (targetHex.length > 16) { return targetHex.padStart(64, "0"); }
    const difficulty = poolJob.difficulty ?? (explicitTarget ? h.target2diff(explicitTarget) : undefined);
    return h.ethDiff2Target(validDifficulty(difficulty, algo));
  }

  // Lay out a C29 job for Grin (pre_pow then nonce) or Tari (nonce then blob).
  /** @param {MiningJob} job @param {PoolJob} poolJob */
  function addC29JobFields(job, poolJob) {
    job.proofsize = poolJob.proofsize || 42;
    const { pre_pow, blob } = poolJob;
    if (pre_pow || blob) {
      job.noncebytes = poolJob.noncebytes || (pre_pow ? 4 : 8);
      const placeholder = "00".repeat(job.noncebytes);
      job.blob_hex = pre_pow ? pre_pow + placeholder : placeholder + blob;
      job.nonceoffset = pre_pow ? pre_pow.length / 2 : 0;
    } else {
      if (poolJob.noncebytes !== undefined) { job.noncebytes = poolJob.noncebytes; }
      if (poolJob.blob_hex !== undefined) { job.blob_hex = poolJob.blob_hex; }
      if (poolJob.nonceoffset !== undefined) { job.nonceoffset = poolJob.nonceoffset; }
    }
  }

  // Apply the pool's optional overrides and retain the fields needed for share submission.
  /** @param {MiningJob} job @param {PoolJob} poolJob */
  function addPoolHeaderFields(job, poolJob) {
    // Pools send work as blob or blob_hex. Leave the job's default alone if both are absent.
    const blob = poolJob.blob || poolJob.blob_hex;
    if (blob !== undefined) { job.blob_hex = blob; }
    const { header } = applyHeaderLayout(job);
    // C30 and Verthash fix their nonce slots. Other layouts accept the pool's offset, including zero.
    if (job.algo !== "c30" && job.algo !== "verthash") {
      job.noncebytes = poolJob.noncebytes || job.noncebytes || 4;
      job.nonceoffset = poolJob.nonceoffset !== undefined ? poolJob.nonceoffset :
        // CryptoNote blobs carry the nonce at byte 39; GhostRider's 80-byte Bitcoin header at 76.
        job.nonceoffset ?? (job.algo === "ghostrider" ? 76 : 39);
    }

    if (header === "zcash") {
      // ZIP-301: the 32-byte nonce starts at byte 108. The search counter follows the pool's nonce1;
      // retain ntime and nonce1 length so submission can reconstruct nonce2.
      job.ntime       = poolJob.ntime || "";
      job.nonce1_len  = poolJob.nonce1_len || 0;
    }
    if (job.algo === "verthash") {
      job.extranonce2 = poolJob.extranonce2 || "";
      job.ntime = poolJob.ntime || "";
    }
  }

  // BeamHash III blob = prework(32) || nonce(8) || extranonce(4). The pool's nonce prefix occupies the
  // leading physical nonce bytes. Native code stores the numeric counter in big-endian byte order.
  /** @param {MiningJob} job @param {PoolJob} poolJob @param {PoolConfig | undefined} pool */
  function addBeamhash3JobFields(job, poolJob, pool) {
    applyHeaderLayout(job);
    // prework(64hex) || nonce(16hex, zero placeholder) || extranonce(8hex, zero) = 88 hex = 44 bytes.
    const prework = poolJob.header_hash || poolJob.blob_hex || "";
    if (!/^[0-9a-f]{64}$/i.test(prework)) { throw new Error("Invalid BeamHash III prework"); }
    job.blob_hex = prework + "000000000000000000000000";

    // The native writes the nonce to the blob BIG-endian (native set_job and its loop both bswap), so the
    // 8-byte nonce field's PHYSICAL bytes equal m_nonce64's bytes most-significant-first. Beam's nonceprefix
    // must occupy the LEADING physical bytes -> the HIGH bytes of m_nonce64. So job.nonce (read big-endian
    // by the native) and the nicehash mask are the plain {prefix || counter} layout, prefix at the front.
    // The low bytes are the free search counter; seed its top free byte to 1 so the first m_nonce64 is
    // never 0 (the native loop treats m_nonce64==0 as a test dispatch).
    const rawPrefix = poolJob.xn ?? pool?.job_state.beam_nonceprefix;
    if (rawPrefix !== undefined && typeof rawPrefix !== "string") { throw new Error("Invalid Beam nonce prefix"); }
    const prefix = hexWithoutPrefix(rawPrefix || "");
    if (!/^(?:[0-9a-f]{2}){0,6}$/i.test(prefix)) { throw new Error("Invalid Beam nonce prefix"); }
    // The prefix leaves at least two counter bytes. Seed the first to keep the nonce nonzero.
    job.nonce = poolJob.nonce === undefined ? (prefix + "01").padEnd(16, "0") : poolJob.nonce;
    if (!isValidNonce(job.nonce, 8, prefix, true)) { throw new Error("Invalid Beam nonce"); }
    poolJob.xn = prefix;
    job.nicehash_mask = nonceMaskHex(prefix.length / 2, 8);
  }

  // Check the blob, nonce, mask, and nonce offset before a job reaches the native core.
  /** @param {MiningJob} job @param {boolean} [requireNonceOffset] @returns {NativeJob} */
  function validateMiningBlob(job, requireNonceOffset = true) {
    if (!job.blob_hex || job.blob_hex.length > MAX_MINING_BLOB_HEX_CHARS ||
        job.blob_hex.length % 2 !== 0 || /[^0-9a-f]/i.test(job.blob_hex) ||
        (job.algo === "pearlhash" && job.pearlhash_cert_version === 4 &&
         job.blob_hex.length !== PEARLHASH_V4_INPUT_BYTES * 2)) {
      throw new Error(`Invalid ${job.algo} job blob`);
    }
    const noncebytes = nonceByteCount(job);
    const nonceHexLength = noncebytes * 2;
    const nonce = job.nonce;
    if (nonce !== undefined && !isValidNonce(nonce, noncebytes)) { throw new Error(`Invalid ${job.algo} nonce`); }
    const nonceMask = job.nicehash_mask;
    if (nonceMask !== undefined && (!isNonceHex(nonceMask) || nonceMask.length > nonceHexLength)) {
      throw new Error(`Invalid ${job.algo} nonce mask`);
    }
    const nonceoffset = job.nonceoffset;
    const invalidNonceOffset = nonceoffset === undefined
      ? requireNonceOffset
      : !isSafeIntegerAtLeast(nonceoffset, 0) || nonceoffset + noncebytes > job.blob_hex.length / 2;
    if (invalidNonceOffset) { throw new Error(`Invalid ${job.algo} nonce offset`); }
    return /** @type {NativeJob} */ (job);
  }

  // A live job additionally needs a target and the identifiers that route its results back.
  /** @param {MiningJob} job @returns {LiveNativeJob} */
  function validateLiveMiningJob(job) {
    const nativeJob = validateMiningBlob(job);
    // Every native target parser also rejects zero, which a zero pool target or a difficulty too
    // large for the target width produces. Fail such a job once here, not as "Bad target hex" in
    // every worker. The "0x" prefix has no nonzero digit.
    const invalid = invalidLiveField(nativeJob, true);
    if (invalid) { throw new Error(`Invalid ${job.algo} ${invalid}`); }
    return /** @type {LiveNativeJob} */ (nativeJob);
  }

  /** @param {MiningJob} job */
  function nonceByteCount(job) {
    if (job.noncebytes !== 4 && job.noncebytes !== 8) { throw new Error(`Invalid ${job.algo} nonce size`); }
    return job.noncebytes;
  }

  // Seed the nonce with the pool's extranonce (xn) prefix and mask that prefix as fixed.
  /** @param {MiningJob} job @param {PoolJob} poolJob */
  function addNoncePrefix(job, poolJob) {
    const noncebytes = nonceByteCount(job), xn = poolJob.xn || "";
    if (typeof xn !== "string" || xn.length % 2 !== 0 || /[^0-9a-f]/i.test(xn)) {
      throw new Error("Invalid extranonce");
    }
    const prefix = xn.slice(0, noncebytes * 2).toLowerCase(), freeBytes = noncebytes - prefix.length / 2;
    job.nicehash_mask = nonceMaskHex(prefix.length / 2, noncebytes);
    if (poolJob.nonce !== undefined) {
      // Resume only this accepted job's counter, keeping its protected prefix unchanged.
      job.nonce = poolJob.nonce;
    } else if (job.algo === "c29" && freeBytes > 0) {
      // A same-template C29 job after an algorithm switch must not replay deterministic proof search.
      const suffix = crypto.randomBytes(freeBytes);
      suffix[0] = (suffix[0] ?? 0) & 0x7f; // Leave room to advance without crossing the pool prefix.
      job.nonce = prefix + suffix.toString("hex");
    } else { job.nonce = prefix.padEnd(noncebytes * 2, "0"); }
    if (!isValidNonce(job.nonce, noncebytes, prefix)) { throw new Error(`Invalid ${job.algo} nonce`); }
  }

  /** @param {MiningJob} job @param {number} pool_id */
  function defaultNicehashMask(job, pool_id) {
    const pool = opt.pools[pool_id];
    if (!pool) { throw new Error(`Unknown pool ${pool_id}`); }
    const noncebytes = nonceByteCount(job);
    const nicehash = pool.is_nicehash || pool.negotiated_nicehash === true;
    if (nicehash && noncebytes === 4 && job.algo !== "c29" && job.algo !== "verthash") { return "000000ff"; }
    return nonceMaskHex(nicehash ? 1 : 0, noncebytes);
  }

  // Choose the nicehash mask and start nonce, resuming the last job's position for the same pool.
  /** @param {MiningJob} job @param {PoolJob} poolJob @param {number} pool_id */
  function addNonceFields(job, poolJob, pool_id) {
    if (poolJob.xn) { return addNoncePrefix(job, poolJob); }

    const lastJob = getLastJob();
    const reusable = lastJob && lastJob.pool_id === pool_id && lastJob.algo === job.algo ? lastJob : null;
    // Reuse the existing mask or choose the protocol-specific default for this nonce layout.
    job.nicehash_mask = poolJob.nicehash_mask ?? (reusable?.nicehash_mask || defaultNicehashMask(job, pool_id));
    job.nonce = poolJob.nonce ?? (reusable?.nonce !== undefined ? reusable.nonce : "0");
  }

  // Environment for one worker process: compiler policy plus the entry's GPU tuning variables.
  /** @param {string} algo @param {string | null} [devEntry] */
  function workerRuntimeEnv(algo, devEntry = null) {
    // Preserve "auto" so compiler policy can distinguish its measured default from an explicit
    // generic fallback. The resolved backend still travels in the job and status output.
    const env = compilerPolicy.workerEnv(algo, process.env, process.platform, requestedJobBackend(algo));
    // Linux Intel GPUs: keep Level Zero copies off the copy engine, to avoid a GPU reset in the xe kernel driver.
    // - The Intel user-mode driver feeds each queue from a ring of command buffers. At a queue's first ring switch it
    //   binds one more ring buffer into the process's GPU address space from a helper thread.
    // - For the copy-engine queue that carries offloaded copies, that switch comes 8-14 minutes into mining, since
    //   workers read results and progress back several times a second.
    // - On an Arc B580 (xe driver, compute-runtime 26.31) that bind was sometimes never started: it timed out, the
    //   kernel reset the GPU, and every later dispatch of the worker failed. All eight resets seen in production
    //   (December 2026) timed out on this job; why it is never started lies in the kernel driver or firmware.
    // - UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 is a documented SYCL Level Zero V2 adapter variable. It withdraws the
    //   adapter's request to offload copies, so they run on the compute engine that already runs the worker's
    //   kernels, and the offload queue, the one with the ring, gets no work. PearlHash's routine copies are 32 bytes;
    //   larger copies (dataset and DAG uploads, share data) also run on the compute engine. The driver still
    //   migrates shared USM buffers on the copy engine, through plain submissions without a ring.
    // - The compute engine binds its own extra ring once, about 30 s after a worker starts; that bind has not hung.
    // Only the V2 adapter reads the variable: the legacy-list algorithms below and other vendors ignore it. Windows
    // runs another kernel driver and keeps the default. An explicit value in the environment wins.
    if (process.platform === "linux" && process.env["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] === undefined) {
      env["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] = "1";
    }
    const parsedEntry = devEntry ? gpuTuning.parseDeviceEntry(devEntry, algo) : null;
    const entryTuning = { ...(parsedEntry?.tuning || {}) };
    // cpu*B selects the native CPU hash batch/thread shape; it is not an algorithm tuning option.
    // Numbered cpuN entries are SYCL CPU devices, so retain their compute tuning.
    if (parsedEntry?.device === "cpu") { delete entryTuning.intensity; }
    const tuningEnv = gpuTuning.tuningEnvironment(algo, { ...configuredTuning(algo), ...entryTuning });
    if (algo !== "c29" && algo !== "equihash192_7" && algo !== "zhash") { return Object.assign(env, tuningEnv); }

    // C29's short kernels and the Equihash solvers' ordered stages otherwise take the one-core immediate-list path on
    // Intel. Legacy Level Zero lists cut that CPU load without reducing measured GPU work.
    return Object.assign(env, {
      SYCL_UR_USE_LEVEL_ZERO_V2: "0",
      SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS: "0",
    }, tuningEnv);
  }

  /** Start fresh workers for dev, each with its algorithm runtime environment.
   * @param {string} algo @param {string} dev */
  function recreateWorkers(algo, dev) {
    h.recreate_threads(dev, messageHandler, (entry) => workerRuntimeEnv(algo, entry));
  }

  // Start fresh workers after failedJob's workers were closed and re-dispatch the active pool job, which resumes past the
  // progress its workers reported. A later job for another algorithm or device list already started its own workers.
  /** @param {MiningJob} failedJob */
  function restartLiveJob(failedJob) {
    const job = getLastJob();
    if (isExiting() || !job || job.algo !== failedJob.algo || job.dev !== failedJob.dev) { return; }
    // The closed workers are always replaced: the next job for this algorithm and device list starts none of its own
    // (see ensureWorkersForJob). When the pool lost its job meanwhile, the fresh workers wait for that next job.
    recreateWorkers(job.algo, job.dev);
    const poolJob = opt.pools[opt.pool_ids.active]?.last_job;
    if (poolJob && poolJob.job_token === job.job_token) { setJob(poolJob); }
  }

  /** @param {string} algo @param {string} dev */
  function ensureWorkersForJob(algo, dev) {
    const lastJob = getLastJob();
    if (!lastJob || lastJob.algo !== algo || lastJob.dev !== dev) { recreateWorkers(algo, dev); }
  }

  // poolJob can be either job json from the pool or
  // previous job restored from the pool switch (with nonce that we need to take into account)
  /** @param {PoolJob} poolJob */
  function setJob(poolJob) {
    const algo = normalizeAlgoName(poolJob.algo || opt.job.algo);
    if (!algo) { throw new Error("Pool job has no algorithm"); }
    poolJob.job_token = (++liveJobToken).toString();
    const dev = ownValue(opt.algo_params, algo)?.dev || opt.job.dev;
    const pool_id = opt.pool_ids.active;
    const job = baseJob(poolJob, algo, dev, pool_id);
    if (algo === "c29") {
      addC29JobFields(job, poolJob);
    } else if (algo === "beamhash3") {
      addBeamhash3JobFields(job, poolJob, opt.pools[pool_id]);
    } else {
      addPoolHeaderFields(job, poolJob);
    }
    // BeamHash III owns its prefixed nonce layout; generic defaults would clobber it.
    if (algo !== "beamhash3") { addNonceFields(job, poolJob, pool_id); }
    if (algo === "pearlhash") { finalizePearlSeed(job, poolJob, pool_id); }
    const nativeJob = validateLiveMiningJob(job);
    poolJob.noncebytes = nonceByteCount(nativeJob);
    // Pool notifications can arrive while the already-closed workers are draining.
    if (isExiting()) { return nativeJob; }
    // Refuse a job the workers cannot take before it replaces the live job or its workers.
    h.workerCommandLine({ type: "job", job: nativeJob });
    ensureWorkersForJob(algo, dev);
    writeMsrs(algo);
    setLastJob(nativeJob);
    h.messageWorkers({ type: "job", job: nativeJob });
    return nativeJob;
  }

  // Resolve the backend and PearlHash shape for a bench or test job that did not come from a pool.
  /** @param {MiningJob} job */
  function addDirectJobDefaults(job) {
    job.algo = normalizeAlgoName(job.algo) || job.algo;
    const requestedBackend = compilerPolicy.validateBackend(job.backend);
    job.backend_request = requestedBackend;
    job.backend = requestedBackend === "auto" ? jobBackend(job.algo) : requestedBackend;
    job.noncebytes ??= 4;
    if (job.algo === "pearlhash") {
      // Direct pool/bench/test jobs have no negotiated downstream extension. Ignore a stray
      // proxy-only stride rather than allowing it to alter the established seed-0/stride-1 path.
      delete job.nonce_stride;
      delete job.nonce_slot;
      job.nonce ??= 0;
      addPearlHashJobFields(job);
    }
  }

  /** @param {MiningJob} job @returns {NativeJob} */
  function prepareTestJob(job) {
    addDirectJobDefaults(job);
    // These test-only paths hash/solve the supplied blob without mutating an embedded nonce. Keep
    // the offset optional only at that boundary; every test path which reads a nonce remains strict.
    const skipsNonce = gpuTuning.isNativeCpuOnly(job.dev, job.algo) ||
      job.algo === "c29" || job.algo === "cn/gpu" || job.algo === "pearlhash";
    return validateMiningBlob(job, !skipsNonce);
  }

  // Complete a bench job with a live-like nonce layout and, where the algorithm needs one, a
  // deterministic default header and benchmark height. A supplied blob of the wrong size is replaced.
  /** @param {MiningJob} job @returns {NativeJob} */
  function prepareBenchmarkJob(job) {
    addDirectJobDefaults(job);
    // A V4 benchmark of a bare 76-byte header uses a zero parent: only pool jobs check the parent link.
    if (job.algo === "pearlhash" && job.pearlhash_cert_version === 4 && job.blob_hex?.length === 76 * 2) {
      job.blob_hex += "00".repeat(PEARLHASH_V4_INPUT_BYTES - 76);
    }
    job.nonceoffset ??= 39;
    // The native core historically supplied these defaults. Make them explicit at the JavaScript
    // boundary so every benchmark command has the same complete nonce layout as a live job.
    const record = applyHeaderLayout(job);
    if (job.algo === "c30" && job.blob_hex?.length === 80) {
      // Normalize the old test-vector header||nonce form to the one live search representation:
      // a 32-byte Cortex seal hash plus an external 64-bit nonce counter.
      if (/[^0-9a-f]/i.test(job.blob_hex)) { throw new Error("Invalid c30 job blob"); }
      job.nonce ||= reverseHex(job.blob_hex.slice(64));
      job.blob_hex = job.blob_hex.slice(0, 64);
    }
    if (job.algo === "fishhash" && job.blob_hex?.length !== 80) {
      if (job.blob_hex?.length !== 360) { job.blob_hex = FISHHASH_BENCH_BLOB; }
      // FishHash v3 stores its 8-byte randomness at the end of the 180-byte header.
      job.nonceoffset = 172;
    }
    if (record.bench) {
      if (job.blob_hex?.length !== record.bench.blob.length) { job.blob_hex = record.bench.blob; }
      if (record.bench.nonce) { job.nonce = job.nonce || record.bench.nonce; }
    }
    if (record.header === "zcash" && job.blob_hex) {
      // The solver's search counter starts at zero inside the 32-byte header nonce.
      job.blob_hex = job.blob_hex.slice(0, 216) + "0".repeat(16) + job.blob_hex.slice(232);
    }
    if (job.algo === "beamhash3") { job.nicehash_mask = job.nicehash_mask || "0000000000000000"; }
    // Benchmark the steady no-share path, not the all-candidate test target.
    if (job.algo === "nexapow") { job.target = "00".repeat(32); }
    if (record.benchHeight) { job.height = job.height || record.benchHeight; }
    if (job.algo === "etchash") { job.seed_hex = ""; }
    return validateMiningBlob(job);
  }

  return {
    writeMsrs, requestedJobBackend, jobBackend, resolvedDeviceList,
    configuredTuning, recreateWorkers, restartLiveJob, workerRuntimeEnv, setJob,
    prepareTestJob, prepareBenchmarkJob,
  };
};
