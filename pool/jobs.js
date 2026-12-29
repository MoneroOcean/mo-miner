"use strict";

const crypto = require("node:crypto");
const h = require("../helper");
const { canFailOverTo } = require("../opts");
const { normalizeAlgoName } = require("../miner/algorithms");
const { decimalInteger, isObject, ownValue, parseUnsignedDecimal, parseUint64Decimal } = require("../helper/validate");
const { MAX_WORKER_ID_CHARS, hasValidJobFields, isIdentifier, isJobId } = require("../helper/worker-protocol");
const { hexWithoutPrefix, reverseHexBytes } = require("../miner/submission");
const { compactToTarget256, fullDiff2Target, keccak256, nonceMaskHex, reverseHex, target256CompactFloor, UINT256_MAX } =
  require("../helper/hash");

/** @typedef {{
 *   notify?: (pool: PoolConfig, json: PoolMessage, protocol: string, poolId: number) => PoolJob | null,
 *   subscribe?: boolean,
 *   noKeepalive?: boolean,
 *   workProxyPrefix?: string,
 *   heightRetention?: boolean,
 *   targetField?: "eth_target" | "zelhash_target" | "ironfish_target",
 *   padTarget?: boolean,
 *   diffField?: "verthash_difficulty" | "pearlhash_difficulty" | "kaspa_difficulty" | "nexa_difficulty",
 *   diffTarget?: "kaspa_target" | "nexa_target",
 *   xnField?: "ironfish_xn" | "beam_nonceprefix",
 *   maxXnChars?: number,
 * }} DialectSpec */

/**
 * @param {{
 *   poolAt(poolId: number): PoolConfig,
 *   poolProtocol(pool: PoolConfig): string,
 *   beamPackedDifficulty(value: unknown): number | null,
 *   discardEarlierJobs(pool: PoolConfig): void,
 *   softClosePool(poolId: number): unknown,
 *   poolLog(poolId: number, message: string): void,
 *   poolLogErr(poolId: number, message: string): void,
 *   poolErrorText(poolId: number, error: unknown): string,
 *   poolName(poolId: number): string,
 *   algoFromPass(pool: PoolConfig): string,
 *   connectPoolThrottle(poolId: number, setJob: (job: PoolJob) => MiningJob): unknown,
 * }} dependencies
 */
module.exports = ({
  poolAt, poolProtocol, beamPackedDifficulty, discardEarlierJobs, softClosePool,
  poolLog, poolLogErr, poolErrorText, poolName, algoFromPass, connectPoolThrottle,
}) => {

  // A single dialect selects both how we receive settings and how we decode the next notification.
  /** @type {DialectSpec} */
  const kaspaSpec = {
    notify: arrayNotify(3, kaspaNotifyJob), subscribe: true, diffField: "kaspa_difficulty", diffTarget: "kaspa_target",
  };
  /** @type {Readonly<Record<string, DialectSpec>>} */
  const dialects = Object.freeze({
    login:     { heightRetention: true },
    raven:     { notify: arrayNotify(6, seededHeaderJob), subscribe: true, heightRetention: true },
    eth:       { notify: arrayNotify(4, seededHeaderJob), subscribe: true, targetField: "eth_target" },
    erg:       { notify: arrayNotify(7, heightHeaderJob), subscribe: true, heightRetention: true },
    conflux:   { notify: arrayNotify(4, heightHeaderJob), subscribe: true, heightRetention: true },
    zelhash:   { notify: arrayNotify(8, equihashNotifyJob), subscribe: true, targetField: "zelhash_target", padTarget: true },
    echelon: {
      notify: arrayNotify(4, nexaNotifyJob), subscribe: true, heightRetention: true,
      diffField: "nexa_difficulty", diffTarget: "nexa_target",
    },
    kaspa:     kaspaSpec,
    hoosat:    kaspaSpec,
    verthash:  { notify: arrayNotify(9, verthashNotifyJob), subscribe: true, diffField: "verthash_difficulty" },
    xelis:     { notify: arrayNotify(5, xelisNotifyJob), subscribe: true },
    ironfish: {
      notify: ironfishNotifyJob, noKeepalive: true,
      targetField: "ironfish_target", padTarget: true, xnField: "ironfish_xn",
    },
    beam:      { notify: beamNotifyJob, xnField: "beam_nonceprefix", maxXnChars: 12 },
    cortex:    { notify: workProxyJob, noKeepalive: true, workProxyPrefix: "ctxc_", heightRetention: true },
    ethproxy:  { notify: workProxyJob, noKeepalive: true, workProxyPrefix: "eth_" },
    epic:      { notify: epicJob, noKeepalive: true, heightRetention: true },
    pearlhash: { heightRetention: true, diffField: "pearlhash_difficulty" },
  });

  /** @param {string} protocol @returns {DialectSpec} */
  function dialectSpec(protocol) { return ownValue(dialects, protocol) ?? {}; }

  /** @param {unknown} value @returns {string | number | null} */
  function poolJobId(value) { return isJobId(value) ? value : null; }

  // Admit a pushed or login job object only when every known field has its documented type, so
  // setJob never sees a wrong-typed field. Algorithm-specific checks happen when the job is built.
  /** @param {unknown} value @returns {value is PoolJob} */
  function isPoolJob(value) {
    if (!isObject(value) || (value["algo"] != null && (typeof value["algo"] !== "string" ||
        value["algo"].length > 128 || !/^[a-z0-9][a-z0-9_./-]*$/iu.test(value["algo"])))) {
      return false;
    }
    if (!hasValidJobFields(value, "pool")) { return false; }
    for (const key of [ "pool_id", "worker_id" ]) {
      const field = value[key];
      const maxStringChars = key === "worker_id" ? MAX_WORKER_ID_CHARS : 256;
      if (field !== undefined &&
          (!isIdentifier(field) || (typeof field === "string" && field.length > maxStringChars))) {
        return false;
      }
    }
    // Results echo the header hash, which isWorkerResult admits as 32 to 256 bytes of hex, and seeds select a DAG:
    // admit only whole-byte hex in those bounds, or an empty string.
    for (const [ key, minimumBytes, maximumBytes ] of
      /** @type {const} */ ([[ "header_hash", 32, 256 ], [ "seed_hash", 0, 512 ], [ "seed_hex", 0, 512 ]])) {
      const hex = value[key] ? hexWithoutPrefix(value[key]) : "";
      if (hex && (hex.length % 2 || hex.length < minimumBytes * 2 || hex.length > maximumBytes * 2 ||
          /[^0-9a-f]/i.test(hex))) {
        return false;
      }
    }
    if (!isJobId(value["job_id"]) ||
        ![ "blob", "blob_hex", "header_hash", "pre_pow" ].some((key) =>
          typeof value[key] === "string" && value[key].length > 0)) {
      return false;
    }
    // Only the PearlHash dialect checks a V4 job's parent chain, so other jobs stay V3.
    return value["pearlhash_cert_version"] !== 4;
  }

  // Array dialects share the wire envelope. Keep field validation in each decoder.
  /** @param {number} minimum
   * @param {(pool: PoolConfig, json: ArrayPoolMessage, protocol: string) => PoolJob | null} decode
   * @returns {NonNullable<DialectSpec["notify"]>} */
  function arrayNotify(minimum, decode) {
    /** @param {PoolMessage} json @returns {json is ArrayPoolMessage} */
    const matches = (json) => json.method === "mining.notify" &&
      Array.isArray(json.params) && json.params.length >= minimum;
    return (pool, json, protocol) => matches(json) ? decode(pool, json, protocol) : null;
  }

  // A work proxy's [header hash, seed hash, target, height?] reply. The router already dropped a getWork reply (id 100)
  // that was not asked for.
  /** @param {PoolMessage} json @returns {json is ResultArrayPoolMessage} */
  function isWorkProxyResponse(json) {
    return typeof json.method !== "string" && Array.isArray(json.result) && json.result.length >= 3;
  }

  // Dialects without an extranonce start every connection at its own random nonce: two rigs can get the same header
  // (Zano) or the same template (Epic). 52 random bits keep every nonce below 2^53, an exact JSON number.
  /** @param {PoolConfig} pool @returns {string} */
  function sessionNonce(pool) {
    pool.job_state.session_nonce ??= "000" + crypto.randomBytes(7).toString("hex").slice(1);
    return pool.job_state.session_nonce;
  }

  /** @param {unknown} value @returns {string} */
  function validExtraNonce(value) {
    const hex = boundedHex(value, 8);
    return hex.length % 2 === 0 ? hex : "";
  }

  /** @param {unknown} value @param {number} bytes @returns {string} */
  function validHexBytes(value, bytes) {
    const hex = boundedHex(value, bytes);
    return hex.length === bytes * 2 ? hex : "";
  }

  /** @param {unknown} value @param {number} maximumBytes @returns {string} */
  function boundedHex(value, maximumBytes) {
    const hex = hexWithoutPrefix(value);
    return hex.length > 0 && hex.length <= maximumBytes * 2 && !/[^0-9a-f]/i.test(hex) ? hex : "";
  }

  // A login or pushed job envelope may require a clean switch even when the inner job omits the flag.
  /** @param {string | null} mode @param {PoolJob | null} job @param {unknown} [cleanJobs] */
  function commitSubmitMode(mode, job, cleanJobs) {
    if (!job) { return null; }
    job.submit_mode = mode;
    if (cleanJobs !== undefined && cleanJobs !== false) { job.clean_jobs = true; }
    return job;
  }

  // extra_nonce2_size is a byte count (0..8) sent as a number or decimal string. Only the optional
  // hint in a subscribe tuple may be ignored when malformed.
  /** @param {unknown} value */
  function parseExtraNonce2Size(value, subscribeHint = false) {
    if (value === undefined) { return undefined; }
    const size = decimalInteger(value);
    if (Number.isInteger(size) && size >= 0 && size <= 8) { return size; }
    if (subscribeHint) { return undefined; }
    throw new Error("Invalid extra_nonce2_size");
  }

  // Login metadata can explicitly clear the prefix with an empty string.
  /** @param {PoolConfig} pool @param {UnknownRecord} result */
  function rememberLoginExtraNonce(pool, result) {
    const prefix = validExtraNonce(result["extra_nonce"]);
    if (prefix || result["extra_nonce"] === "") { pool.job_state.extra_nonce = prefix; }
    const size = parseExtraNonce2Size(result["extra_nonce2_size"]);
    if (size !== undefined) { pool.job_state.extra_nonce2_size = size; }
  }

  /** @param {PoolConfig} pool @param {unknown} result */
  function rememberSubscribeExtraNonce(pool, result) {
    if (!Array.isArray(result)) { return; }
    const state = pool.job_state;
    if (poolProtocol(pool) === "xelis") {
      state.xelis_extra_nonce = validHexBytes(result[1], 32);
      state.xelis_public_key = validHexBytes(result[3], 32);
      return;
    }
    // Field 1 is the extranonce in every array reply; a string field 0 is a session id (for example
    // ["082c9771","a6"]). Only the standard subscribe tuple carries a separate extranonce2 size.
    const subscription = Array.isArray(result[0]) || result[0] == null;
    const prefix = validExtraNonce(result[1]);
    if (prefix) { state.extra_nonce = prefix; }
    if (subscription) {
      const size = parseExtraNonce2Size(result[2], true);
      if (size !== undefined) { state.extra_nonce2_size = size; }
    }
  }

  /** @param {PoolConfig} pool @param {unknown[]} params */
  function rememberXelisExtranonce(pool, params) {
    const extraNonce = validHexBytes(params[0], 32);
    if (params.length >= 3) {
      const publicKey = validHexBytes(params[2], 32);
      pool.job_state.xelis_extra_nonce = extraNonce && publicKey ? extraNonce : "";
      pool.job_state.xelis_public_key = extraNonce && publicKey ? publicKey : "";
    } else if (extraNonce) { pool.job_state.xelis_extra_nonce = extraNonce; }
  }

  /** @param {PoolConfig} pool */
  function poolExtraNonce(pool) { return hexWithoutPrefix(pool.job_state.extra_nonce || ""); }

  /** @param {unknown} value */
  function parseCortexHeight(value) {
    if (value === undefined || value === null || value === "") { return 0; }
    const hex = hexWithoutPrefix(value);
    if (!hex || /[^0-9a-f]/i.test(hex)) { return null; }
    const height = Number.parseInt(hex, 16);
    return Number.isSafeInteger(height) ? height : null;
  }

  // A non-negative safe integer sent as a JSON number or a decimal/0x-hex string.
  /** @param {unknown} value @param {string} label */
  function poolUnsignedInteger(value, label) {
    if (typeof value !== "number" && typeof value !== "string") { throw new Error(`Invalid ${label}`); }
    const text = String(value);
    if (typeof value === "string" && !/^(?:\d+|0x[0-9a-f]+)$/i.test(text)) { throw new Error(`Invalid ${label}`); }
    const number = Number(text);
    if (!Number.isSafeInteger(number) || number < 0) { throw new Error(`Invalid ${label}`); }
    return number;
  }

  // A full 256-bit share target sent as an unsigned decimal (Erg always, Conflux optionally).
  /** @param {unknown} value @param {string} label */
  function decimalTarget(value, label) {
    return positiveDecimal(value, `${label} target`).toString(16).padStart(64, "0");
  }

  /** @param {unknown} value @param {string} label */
  function positiveDecimal(value, label, maximum = UINT256_MAX) {
    const number = parseUnsignedDecimal(value, maximum, label);
    if (number === 0n) { throw new Error(`${label} must be positive`); }
    return number;
  }

  const QPOW_HASH_MAX = (1n << 512n) - 1n;

  // Quantus pools speak the login dialect with their own job object: {job_id, mining_hash, extranonce, difficulty,
  // target}, pushed as params.job. A share is hash < (2^512 - 1) / difficulty; the native search compares the top
  // 256 bits of that bound (sycl/qpow/qpow.cpp). The pool's `target` is the whole 64-byte bound or only its top bytes,
  // so it is checked against the difficulty instead of being used: read as a 256-bit or compact target, it would
  // mine at the wrong difficulty.
  // The native blob is mining_hash || nonce high half (the pool extranonce, then random bytes) || search counter.
  /** @param {UnknownRecord} raw @returns {PoolJob} */
  function qpowJob(raw) {
    const jobId = poolJobId(raw["job_id"]);
    const miningHash = validHexBytes(raw["mining_hash"], 32);
    const rawExtraNonce = raw["extranonce"] ?? "";
    const extraNonce = rawExtraNonce === "" ? "" : boundedHex(rawExtraNonce, 24);
    if (jobId === null || !miningHash || (rawExtraNonce !== "" && (!extraNonce || extraNonce.length % 2 !== 0))) {
      throw new Error("Malformed QPoW job");
    }
    const difficulty = positiveDecimal(raw["difficulty"], "QPoW difficulty", QPOW_HASH_MAX);
    const bound = QPOW_HASH_MAX / difficulty;
    if (raw["target"] !== undefined) {
      const top = boundedHex(raw["target"], 64);
      if (!top) { throw new Error("Malformed QPoW pool target"); }
      // The pool may round its top bits from 2^512 / difficulty, one unit away from this bound's.
      const expected = bound >> BigInt(512 - 4 * top.length);
      const value = BigInt("0x" + top);
      if (value !== expected && value !== expected + 1n) { throw new Error("QPoW pool target disagrees with its difficulty"); }
    }
    const highHalf = extraNonce.toLowerCase() + crypto.randomBytes(32 - extraNonce.length / 2).toString("hex");
    return {
      algo: "qpow", job_id: jobId, blob: miningHash.toLowerCase() + highHalf + "00".repeat(8),
      target: (bound >> 256n).toString(16).padStart(64, "0"),
      // The bound is exact; the number only describes the share.
      difficulty: Number(difficulty), noncebytes: 8, nonceoffset: 64, nonce: "0000000000000000",
    };
  }

  // Only Quantus jobs carry a mining_hash instead of a blob.
  /** @param {unknown} value @returns {value is UnknownRecord} */
  function isQpowJob(value) { return isObject(value) && typeof value["mining_hash"] === "string" && !("blob" in value); }

  // Build a NexaPoW job from the four-field short job dialect (fixed 4-byte extranonce prefix) or the
  // official five-field form (8-byte extranonce plus ntime). Returns null for malformed fields.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function nexaNotifyJob(pool, json) {
    if (json.params.length > 5) { return null; }
    const { params: p } = json;
    const shortNonce = p.length === 4, prefixBytes = shortNonce ? 4 : 8;
    const jobId = poolJobId(p[0]), header = validHexBytes(p[1], 32), nbits = validHexBytes(p[shortNonce ? 3 : 2], 4);
    const state = pool.job_state, extraNonce = validHexBytes(state.extra_nonce, prefixBytes);
    if (jobId === null || !header || !extraNonce || state.extra_nonce2_size !== prefixBytes) { return null; }
    // Only the short dialect serializes the header in reverse of the native display order.
    // Both put the fixed pool prefix before the worker's eight-byte search nonce.
    const difficulty = state.nexa_difficulty || 1;
    const common = {
      algo: "nexapow", job_id: jobId, extra_nonce: extraNonce, noncebytes: 8, nonceoffset: 32 + prefixBytes,
      blob: (shortNonce ? reverseHex(header) : header) + extraNonce + "00".repeat(8),
      nbits, difficulty, target: state.nexa_target || h.ethDiff2Target(difficulty),
    };
    if (!nbits) { return null; }
    if (shortNonce) {
      return {
        ...common, height: poolUnsignedInteger(p[2], "Nexa height"), extra_nonce2_size: prefixBytes,
        nonce: "0000000000000000", nicehash_mask: "0000000000000000",
      };
    }
    const ntime = validHexBytes(p[3], 8);
    if (!ntime || typeof p[4] !== "boolean") { return null; }
    return { ...common, ntime };
  }

  // Build a ZIP-301 Equihash job from mining.notify. The 8 notify fields go straight into the 140-byte Zcash header at
  // the fixed offsets (prev/merkle/reserved already in header byte order -- concat directly, NO reversal); the 32-byte
  // nonce at offset 108 starts as nonce1 (the subscribe extranonce prefix) followed by a zero nonce2 region the solver
  // fills. The solver's 8-byte search counter is written at nonceoffset = 108 + nonce1_len so it lands inside nonce2,
  // never clobbering the pool's fixed nonce1 prefix. Notify params: [job_id, version(LE 8hex), prevhash(64),
  // merkleroot(64), reserved(64), time(8), bits(8), clean].
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function equihashNotifyJob(pool, json) {
    const p = json.params;
    const jobId = poolJobId(p[0]);
    if (jobId === null) { return null; }
    const fields = [ 4, 32, 32, 32, 4, 4 ].map((size, i) => validHexBytes(p[i + 1], size));
    const ntime = fields[4];
    if (!ntime || fields.some((field) => !field)) { return null; }

    const nonce1 = poolExtraNonce(pool);
    const prefixBytes = nonce1.length / 2;
    /** @type {PoolJob} */
    const job = {
      algo: fixedAlgoJobName(json, "zelhash"),
      blob: fields.join("") + nonce1.padEnd(64, "0").slice(0, 64),
      job_id: jobId,
      clean_jobs: p[7] !== false,
      ntime,
      nonce1_len: prefixBytes,
      noncebytes: 8,
      nonceoffset: 108 + prefixBytes,
    };
    if (typeof pool.job_state.zelhash_target === "string") {
      job.target = pool.job_state.zelhash_target;
    } else if (typeof pool.job_state.stratum_target === "string") {
      job.target = hexWithoutPrefix(pool.job_state.stratum_target).padStart(64, "0");
    }
    return job;
  }

  // Kaspa diff -> 256-bit BE share target. The difficulty-1 base is 28 bytes of one-bits
  // (2^224-1); fullDiff2Target keeps that numerator and clamps only at the full 256-bit maximum.
  // KarlsenHashV2 compares its 32-byte output little-endian against this big-endian boundary.
  /** @param {unknown} diff */
  function kaspaDiffToTarget(diff) {
    const DIFF1_TARGET = (1n << 224n) - 1n;
    positiveDifficulty(diff, "Kaspa");
    return h.fullDiff2Target(diff, DIFF1_TARGET);
  }

  // In [id, [u0,u1,u2,u3], timestamp], uint64s can exceed Number.MAX_SAFE_INTEGER.
  // The connection preserves the pre-pow words and timestamp as exact decimal strings.
  // Build the KarlsenHashV2 80-byte header job from a Kaspa-family mining.notify. Header layout (LE) =
  //   pre_pow_hash(32) || timestamp(8) || zero(32) || nonce(8).
  // The 4 pre-pow uint64 words go in LITTLE-endian at offsets 0,8,16,24; the timestamp LE at 32. The
  // 8-byte search nonce at offset 72 is seeded so the pool's extranonce occupies its HIGH bytes (the
  // pool parses the submitted nonce big-endian with the extranonce as the leading bytes). The native
  // search counter advances the LOW bytes (nonce2); nicehash_mask fixes the extranonce high bytes.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function kaspaNotifyJob(pool, json) {
    if (!Array.isArray(json.params[1]) || json.params[1].length < 4) { return null; }
    const p = json.params;
    const jobId = poolJobId(p[0]);
    if (jobId === null) { return null; }
    const exactWords = json.__kaspa_words;
    if (!Array.isArray(exactWords) || exactWords.length < 4 || json.__kaspa_timestamp === undefined) {
      throw new Error("Missing exact Kaspa pre-pow values");
    }
    const words = Array.from(exactWords.slice(0, 4), parseUint64Decimal);
    words.push(parseUint64Decimal(json.__kaspa_timestamp));
    const difficulty = pool.job_state.kaspa_difficulty || 1;
    return {
      algo: fixedAlgoJobName(json,
        algoFromPass(pool) || (poolProtocol(pool) === "hoosat" ? "hoohash" : "karlsenhashv2")),
      blob: words.map(le8Hex).join("") + "00".repeat(40),
      job_id: jobId,
      target: pool.job_state.kaspa_target || kaspaDiffToTarget(difficulty),
      difficulty,
      ...searchNonce(pool, 72),
    };
  }

  // parseUint64Decimal has already checked the full unsigned 64-bit range.
  /** @param {bigint} value */
  function le8Hex(value) { return reverseHex(value.toString(16).padStart(16, "0")); }

  // XELIS sends timestamps as hexadecimal strings or safe integer JSON numbers.
  /** @param {unknown} value */
  function xelisHex(value) {
    if (typeof value !== "number") { return hexWithoutPrefix(value); }
    if (!Number.isSafeInteger(value) || value < 0) { throw new Error("Invalid XELIS timestamp"); }
    return value.toString(16);
  }

  // XELIS difficulty is a full 256-bit target: U256::MAX / difficulty, serialized big-endian.
  /** @param {unknown} difficulty */
  function xelisDiffToTarget(difficulty) {
    const diff = positiveDecimal(difficulty, "XELIS difficulty");
    return (UINT256_MAX / diff).toString(16).padStart(64, "0");
  }

  /** @param {unknown} value @param {string} label */
  function positiveDifficulty(value, label) {
    if (typeof value !== "number" &&
        !(typeof value === "string" && /^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(value))) {
      throw new Error(`Invalid ${label} difficulty`);
    }
    const difficulty = typeof value === "number" ? value : Number(value);
    if (!Number.isFinite(difficulty) || difficulty <= 0) { throw new Error(`Invalid ${label} difficulty`); }
    return difficulty;
  }

  // XELIS mining.notify: [job_id, timestamp_ms_hex, header_work_hash, algorithm, clean_jobs].
  // Build a XELIS v3 job: header work hash, big-endian timestamp, zero nonce, then the extranonce and
  // miner public key from subscribe. Returns null until subscribe supplied both. Pools set the clean flag
  // on every notify but still accept shares of earlier jobs, so only validate its type.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function xelisNotifyJob(pool, json) {
    const p = json.params;
    if (typeof p[3] !== "string" || normalizeAlgoName(p[3]) !== "xelishashv3" || typeof p[4] !== "boolean") {
      return null;
    }
    // The pool's job ID is an opaque token, not part of the hashed header.
    const job_id = poolJobId(p[0]);
    const headerWorkHash = validHexBytes(p[2], 32);
    const timestampHex = xelisHex(p[1]);
    if (job_id === null || !headerWorkHash || !/^[0-9a-f]{1,16}$/i.test(timestampHex) ||
        !pool.job_state.xelis_extra_nonce || !pool.job_state.xelis_public_key) {
      return null;
    }
    const rawDifficulty = pool.job_state.xelis_difficulty ?? 1;
    const target = xelisDiffToTarget(rawDifficulty);
    const difficulty = Number(rawDifficulty);
    return {
      algo: "xelishashv3",
      blob: headerWorkHash + timestampHex.padStart(16, "0") + "00".repeat(8) +
            pool.job_state.xelis_extra_nonce + pool.job_state.xelis_public_key,
      header_hash: headerWorkHash,
      job_id,
      target,
      noncebytes: 8,
      nonceoffset: 40,
      ...(Number.isSafeInteger(difficulty) && difficulty > 0 ? { difficulty } : {}),
    };
  }

  /** @param {PoolConfig} pool @param {unknown} notifyTarget */
  function ravenTarget(pool, notifyTarget) {
    const rawTarget = notifyTarget === undefined || notifyTarget === null || notifyTarget === ""
      ? pool.job_state.raven_target || pool.job_state.stratum_target || "" : notifyTarget;
    const target = hexWithoutPrefix(rawTarget);
    if (!boundedHex(target, 32)) { throw new Error("Invalid Raven target"); }
    return target.padEnd(64, "0");
  }

  /** @param {PoolConfig} pool */
  function ethTarget(pool) {
    const target = hexWithoutPrefix(pool.job_state.eth_target || pool.job_state.stratum_target || "");
    if (!target) { return h.ethDiff2Target(pool.job_state.eth_difficulty || 1); }
    if (!boundedHex(target, 32)) { throw new Error("Invalid Ethash target"); }
    return target.padStart(64, "0");
  }

  /** @param {UnknownRecord} result @param {UnknownRecord} rawJob @returns {PoolJob | null} */
  function loginJobWithResultMetadata(result, rawJob) {
    const job = { ...rawJob };
    for (const key of [
      "algo", "height", "seed_hash", "seed_hex", "target", "difficulty", "extra_nonce", "extra_nonce2_size",
      "noncebytes", "nonceoffset", "xn", "nicehash_mask", "pearlhash_cert_version", "worker_id",
    ]) {
      if (!Object.hasOwn(job, key) && Object.hasOwn(result, key)) { job[key] = result[key]; }
    }
    return isPoolJob(job) ? job : null;
  }

  // The job's certificate version. One pool dialect marks V4 work with required_cert_version instead of
  // cert_version; a job carrying both must agree. Absent, it is V3.
  /** @param {UnknownRecord} params @returns {3 | 4} */
  function pearlHashCertVersion(params) {
    const versions = [ "cert_version", "required_cert_version" ].filter((key) => params[key] !== undefined)
      .map((key) => poolUnsignedInteger(params[key], "PearlHash certificate version"));
    if (versions.length === 2 && versions[0] !== versions[1]) {
      throw new Error("PearlHash certificate versions disagree");
    }
    const version = versions[0] ?? 3;
    if (version !== 3 && version !== 4) { throw new Error("Unsupported PearlHash certificate version"); }
    return version;
  }

  // Ancestor wire headers, parent first. Absent, null or empty means none (a V3 job).
  /** @param {unknown} value @returns {string[]} */
  function pearlHashAncestors(value) {
    if (value === undefined || value === null) { return []; }
    if (!Array.isArray(value) || value.length > 4) { throw new Error("Invalid PearlHash ancestor headers"); }
    return value.map((ancestor) => {
      const hex = validHexBytes(ancestor, 108);
      if (!hex) { throw new Error("Invalid PearlHash ancestor header"); }
      return hex.toLowerCase();
    });
  }

  // Both PearlHash ancestor links and Verthash Merkle nodes use the raw double-SHA256 digest.
  /** @param {Buffer} data */
  function sha256d(data) {
    const once = crypto.createHash("sha256").update(data).digest();
    return crypto.createHash("sha256").update(once).digest();
  }

  // A V4 job keys its B side by the parent header, so the 1 to 4 ancestors must form the header's
  // chain: each header's prev_block (bytes 4..36, raw, not byte-reversed) is SHA256d of the next ancestor.
  /** @param {unknown} value @param {string} header @returns {string} the parent header */
  function pearlHashParent(value, header) {
    const ancestors = pearlHashAncestors(value);
    if (ancestors.length === 0) { throw new Error("PearlHash V4 job has no ancestor headers"); }
    let child = header.toLowerCase();
    for (const ancestor of ancestors) {
      if (child.slice(8, 72) !== sha256d(Buffer.from(ancestor, "hex")).toString("hex")) {
        throw new Error("PearlHash ancestor headers do not form a linked parent-first chain");
      }
      child = ancestor;
    }
    return ancestors[0] ?? "";
  }

  // A V4 base share target is a 256-bit target or the compact share_bits of another pool dialect;
  // with both, the harder one. The verifier compacts the share target, so a 256-bit target is rounded
  // down to compact precision and every share sent passes that check. A subscribe pool opted into final
  // jackpot targets keeps that meaning for target. network_bits is only validated and kept.
  /** @param {PoolConfig} pool @param {UnknownRecord} params @param {PoolJob} job @param {string} target */
  function addPearlHashV4Target(pool, params, job, target) {
    const shareBits = params["share_bits"], networkBits = params["network_bits"];
    if (networkBits !== undefined) {
      compactToTarget256(networkBits);
      job.pearlhash_network_bits = hexWithoutPrefix(networkBits).toLowerCase();
    }
    if (target && shareBits === undefined && pool.use_subscribe && pool.pearlhash_target_format === "jackpot") {
      job.target = target;
      return job;
    }
    const bases = [
      ...shareBits === undefined ? [] : [ compactToTarget256(shareBits) ],
      ...target ? [ target256CompactFloor(BigInt("0x" + target)) ] : [],
    ];
    if (bases.length === 0) { throw new Error("PearlHash V4 job has no share target"); }
    const base = bases.reduce((left, right) => left < right ? left : right);
    if (base === 0n) { throw new Error("Invalid PearlHash target"); }
    job.pearlhash_base_target = base.toString(16).padStart(64, "0");
    return job;
  }

  // HeroMiners encodes difficulty in the "<hex>_<diff>" suffix of a validated job ID.
  /** @param {string | number} jobId */
  function pearlhashDiffFromJobId(jobId) {
    const difficulty = Number(String(jobId).match(/_(\d+)$/)?.[1]);
    return Number.isSafeInteger(difficulty) && difficulty > 0 ? difficulty : undefined;
  }

  // Build a PearlHash job from object params. The target is either a base target scaled later by the
  // final matrix shape or, for opted-in subscribe pools, the final jackpot threshold.
  /** @param {PoolConfig} pool @param {UnknownRecord} params @param {unknown} messageAlgo @returns {PoolJob | null} */
  function pearlHashJob(pool, params, messageAlgo) {
    const jobId = poolJobId(params["job_id"]);
    const header = validHexBytes(params["header"], 76);
    if (jobId === null || !header) { return null; }
    const rawTarget = params["target"];
    const target = typeof rawTarget === "string" ? hexWithoutPrefix(rawTarget) : "";
    if (rawTarget !== undefined) {
      if (typeof rawTarget !== "string") { throw new Error("Invalid PearlHash target"); }
      h.target256ToWork(target);
    }
    // LuckyPool calls this field "diff"; variable difficulty may arrive separately.
    const suppliedDifficulty = params["difficulty"] ?? params["diff"];
    const difficulty = suppliedDifficulty === undefined
      ? pearlhashDiffFromJobId(jobId) || pool.job_state.pearlhash_difficulty
      : positiveDifficulty(suppliedDifficulty, "PearlHash");
    const certVersion = pearlHashCertVersion(params);
    const advertisedEncodings = params["proof_encodings"];
    const proofEncodings = Array.isArray(advertisedEncodings) && advertisedEncodings.length <= 8 &&
      advertisedEncodings.every((encoding) => typeof encoding === "string")
      ? [ ...new Set(advertisedEncodings.filter((encoding) => encoding === "none" || encoding === "gzip")) ]
      : [];
    const markedAlgo = typeof messageAlgo === "string" ? messageAlgo :
      typeof params["algo"] === "string" ? params["algo"] : null;
    /** @type {PoolJob} */
    const job = {
      algo: normalizeAlgoName(markedAlgo || global.opt.job.algo || "pearlhash") || "pearlhash",
      // The kernel input: the 76-byte incomplete header, followed for V4 by the 108-byte parent header.
      blob: certVersion === 4 ? header + pearlHashParent(params["ancestor_headers"], header) : header,
      job_id: jobId,
      height: params["height"] === undefined ? 0 : poolUnsignedInteger(params["height"], "PearlHash height"),
      clean_jobs: params["clean_jobs"] !== undefined && params["clean_jobs"] !== false,
      pearlhash_cert_version: certVersion,
      pearlhash_proof_encodings: proofEncodings,
    };
    if (difficulty !== undefined) { job.difficulty = difficulty; }
    // Preserve the proxy's negotiated seed partition for finalizePearlSeed(). That boundary owns
    // validation and ignores these fields unless pearl-seed-split was acknowledged.
    for (const key of /** @type {const} */ ([ "nonce_slot", "nonce_stride" ])) {
      const value = params[key];
      if (value === undefined) { continue; }
      if (typeof value !== "number" && typeof value !== "string") {
        throw new Error("Invalid PearlHash seed " + (key === "nonce_slot" ? "slot" : "stride"));
      }
      job[key] = value;
    }
    if (certVersion === 4) { return addPearlHashV4Target(pool, params, job, target); }
    if (pearlHashAncestors(params["ancestor_headers"]).length !== 0) {
      throw new Error("PearlHash V3 job carries ancestor headers");
    }
    // Default base targets are scaled after final K/rank tuning. Subscribe pools that already
    // supply the final jackpot threshold can opt out; the login dialect stays unchanged.
    if (target) {
      if (pool.use_subscribe && pool.pearlhash_target_format === "jackpot") {
        job.target = target;
      } else {
        job.pearlhash_base_target = target;
      }
    }
    return job;
  }

  // Inactive pools store parsed jobs that setJob validates only on reactivation. A rejected job is dropped and that
  // pool skipped, since failover runs from socket and timer callbacks that must not throw.
  /** @param {number} pool_id @param {(job: PoolJob) => MiningJob} setJob @param {string} label */
  function activateAlivePool(pool_id, setJob, label) {
    const pool = poolAt(pool_id);
    const job = pool.last_job;
    if (!job) { return null; }
    // Results of earlier jobs were not mined since the pool lost its active status; submit only this job's.
    delete pool.retained_jobs;
    poolLog(pool_id, "Making " + label + " pool " + poolName(pool_id) + " active again");
    const previousPool = global.opt.pool_ids.active;
    global.opt.pool_ids.active = pool_id;
    try {
      return setJob(job);
    } catch (error) {
      global.opt.pool_ids.active = previousPool;
      poolAt(pool_id).last_job = null;
      poolLogErr(pool_id, "Can't use the stored pool job" + poolErrorText(pool_id, error));
      return null;
    }
  }

  // Prefer a live connection when the active pool fails. A donation pool is never a failover target.
  /** @param {number} pool_id @param {(job: PoolJob) => MiningJob} setJob */
  function switchPool(pool_id, setJob) {
    softClosePool(pool_id);

    if (pool_id !== global.opt.pool_ids.active) { return; }

    // Try stored jobs in priority order before pausing the workers to reconnect.
    const primary = global.opt.pool_ids.primary;
    const primaryJob = primary !== null && activateAlivePool(primary, setJob, "the primary");
    if (primaryJob) { return primaryJob; }
    for (let i = 0; i < global.opt.pools.length; ++i) {
      if (i === pool_id || !canFailOverTo(global.opt, i)) { continue; }
      const job = activateAlivePool(i, setJob, "backup");
      if (job) { return job; }
    }

    // The lost pool's job can no longer be submitted. The next pool job resumes the workers.
    h.messageWorkers({ type: "pause" });
    const count = global.opt.pools.length;
    for (let offset = 1; offset <= count; ++offset) {
      const next = (pool_id + offset) % count;
      if (!canFailOverTo(global.opt, next)) { continue; }
      global.opt.pool_ids.active = next;
      // An Epic pool that went off-turn during donation waits on its open socket.
      if (poolAt(next).job_state.epic_off_turn) { logEpicOffTurn(next); }
      return connectPoolThrottle(next, setJob);
    }
    return undefined;
  }

  // Apply a live or deferred control in the dialect of the job that will use it.
  /** @param {PoolConfig} pool @param {PoolControl} control */
  function applyPoolControl(pool, { kind, params }) {
    const protocol = poolProtocol(pool), spec = dialectSpec(protocol), state = pool.job_state, value = params[0];
    if (kind === "target") {
      if (typeof value !== "string") { throw new Error("Invalid pool target message"); }
      // Raven right-pads its compact target. Full 256-bit targets keep their numeric left alignment.
      if (protocol === "raven") {
        state.raven_target = ravenTarget(pool, value);
        return;
      }
      const hex = hexWithoutPrefix(value);
      h.target256ToWork(hex);
      state[spec.targetField ?? "stratum_target"] = spec.padTarget ? hex.padStart(64, "0") : hex;
      return;
    }

    if (kind === "difficulty") {
      if (protocol === "xelis") {
        // XELIS difficulty is an integer up to 256 bits, so keep its decimal string exact.
        const exactDifficulty = positiveDecimal(value, "XELIS difficulty");
        state.xelis_difficulty = typeof value === "string" ? value : Number(exactDifficulty);
        return;
      }
      const difficulty = positiveDifficulty(value, "pool");
      state.eth_difficulty = difficulty;
      if (spec.diffField) { state[spec.diffField] = difficulty; }
      if (spec.diffTarget === "kaspa_target") { state.kaspa_target = kaspaDiffToTarget(value); }
      if (spec.diffTarget === "nexa_target") { state.nexa_target = h.ethDiff2Target(difficulty); }
      return;
    }

    if (protocol === "xelis") { return rememberXelisExtranonce(pool, params); }
    const prefix = validExtraNonce(value);
    if (!prefix && value !== "") { throw new Error("Invalid pool extranonce"); }
    if (spec.maxXnChars && prefix.length > spec.maxXnChars) { throw new Error("Invalid Beam nonce prefix"); }
    const size = parseExtraNonce2Size(params[1]);
    if (prefix !== state.extra_nonce || (size !== undefined && size !== state.extra_nonce2_size)) {
      discardEarlierJobs(pool);
    }
    state.extra_nonce = prefix;
    if (spec.xnField) { state[spec.xnField] = prefix; }
    if (size !== undefined) { state.extra_nonce2_size = size; }
  }

  // A dialect without an extranonce asks for the connection's random start nonce instead.
  /** @param {PoolConfig} pool @param {number} nonceoffset */
  function searchNonce(pool, nonceoffset, sessionStart = false) {
    const prefix = sessionStart ? "" : poolExtraNonce(pool);
    const nonce = sessionStart ? sessionNonce(pool) : prefix.padEnd(16, "0").slice(0, 16);
    return { nonce, nicehash_mask: nonceMaskHex(prefix.length / 2, 8), noncebytes: 8, nonceoffset };
  }

  /** @param {PoolConfig} pool @param {PoolJob & {algo: string, header_hash: string}} job @returns {PoolJob} */
  function nonceAt32Job(pool, job, sessionStart = false) {
    const counter = searchNonce(pool, 32, sessionStart);
    return { ...job, blob: job.header_hash + reverseHexBytes(counter.nonce), ...counter };
  }

  // Build a Verthash job from Bitcoin-style stratum: compute the Merkle root from the coinbase parts
  // and an all-zero extranonce2, then lay out the 80-byte header the reference miner hashes.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function verthashNotifyJob(pool, json) {
    const p = json.params;
    const extraNonce2Size = pool.job_state.extra_nonce2_size ?? 4;
    if (!Number.isSafeInteger(extraNonce2Size) || extraNonce2Size < 0 || extraNonce2Size > 8) {
      throw new Error("Invalid Verthash extranonce2 size");
    }
    const xnonce2 = "00".repeat(extraNonce2Size);
    const jobId = poolJobId(p[0]);
    if (!Array.isArray(p[4]) || p[4].length > 64) { throw new Error("Invalid Verthash merkle branch"); }
    const branches = p[4].map((branch) => validHexBytes(branch, 32));
    if (branches.some((branch) => !branch)) { throw new Error("Invalid Verthash merkle branch"); }
    if (typeof p[2] !== "string" || typeof p[3] !== "string") { throw new Error("Invalid Verthash job fields"); }
    const previousHash = validHexBytes(p[1], 32);
    const coinbase1 = hexWithoutPrefix(p[2]);
    const coinbase2 = hexWithoutPrefix(p[3]);
    const version = validHexBytes(p[5], 4);
    const bits = validHexBytes(p[6], 4);
    const ntime = validHexBytes(p[7], 4);
    if (jobId === null || !previousHash || !version || !bits || !ntime ||
        /[^0-9a-f]/i.test(coinbase1 + coinbase2) || coinbase1.length % 2 !== 0 ||
        coinbase2.length % 2 !== 0) {
      throw new Error("Invalid Verthash job fields");
    }
    let merkle = sha256d(Buffer.from(coinbase1 + poolExtraNonce(pool) + xnonce2 + coinbase2, "hex"));
    for (const branch of branches) { merkle = sha256d(Buffer.concat([ merkle, Buffer.from(branch, "hex") ])); }
    const previousHeader = previousHash.replace(/.{8}/g, (word) => reverseHex(word));
    // Verthash hashes the reference miner's internal 32-bit-word header: Stratum scalars and the
    // previous hash are byte-reversed per word, while the computed Merkle digest stays unchanged.
    return {
      algo: "verthash", job_id: jobId,
      blob: reverseHex(version) + previousHeader + merkle.toString("hex") +
        reverseHex(ntime) + reverseHex(bits) + "00000000",
      noncebytes: 4, nonceoffset: 76, difficulty: pool.job_state.verthash_difficulty || 1,
      extranonce2: xnonce2, ntime, clean_jobs: p[8] !== false,
    };
  }

  /** @param {PoolMessage} json @param {string} fallback @returns {string} */
  function fixedAlgoJobName(json, fallback) {
    const messageAlgo = typeof json.algo === "string" ? json.algo : null;
    return normalizeAlgoName(messageAlgo || global.opt.job.algo || fallback) || fallback;
  }

  // Cortex and ethProxy identify work by header hash. Only ethProxy needs the seed hash and
  // appends the connection's nonce to the header. Cortex searches a separate nonce counter.
  /** @param {PoolConfig} pool @param {PoolMessage} json @param {string} protocol @returns {PoolJob | null} */
  function workProxyJob(pool, json, protocol) {
    if (!isWorkProxyResponse(json)) { return null; }
    const header = validHexBytes(json.result[0], 32);
    const target = validHexBytes(json.result[2], 32);
    const height = parseCortexHeight(json.result[3]);
    if (!header || !target || height === null) { return null; }
    if (protocol === "cortex") {
      return {
        algo: "c30", blob: header, header_hash: "0x" + header, job_id: header,
        target, proofsize: 42, noncebytes: 8, nonceoffset: 0, nonce: sessionNonce(pool), height,
      };
    }
    const seedHash = validHexBytes(json.result[1], 32);
    if (!seedHash) { return null; }
    return nonceAt32Job(pool, {
      algo: fixedAlgoJobName(json, "progpowz"), header_hash: header, seed_hash: seedHash, job_id: header,
      target, height,
    }, true);
  }

  // An Epic `job` push or `getjobtemplate` result. The header hash is Keccak-256 of `pre_pow`, the header without its
  // nonce; the share target is the progpow entry of `difficulty`. A node without a block template sends height 0 or
  // zero difficulties: that job is ignored, so the miner keeps its current one.
  /** @param {PoolConfig} pool @param {PoolMessage} json @param {string} _protocol @param {number} poolId
   * @returns {PoolJob | null} */
  function epicJob(pool, json, _protocol, poolId) {
    // The router drops the method of a getjobtemplate reply, so it arrives as a bare result.
    const params = json.method === "job" ? json.params : typeof json.method !== "string" ? json.result : null;
    if (!isObject(params) || !Object.hasOwn(params, "pre_pow")) { return null; }
    if (params["algorithm"] !== "progpow" && params["algorithm"] !== undefined) {
      return epicOffTurn(poolId, params["algorithm"]);
    }
    if (typeof params["pre_pow"] !== "string" || !/^(?:[0-9a-f]{2}){1,1024}$/i.test(params["pre_pow"]) ||
        !Array.isArray(params["difficulty"])) {
      throw new Error("Invalid Epic job");
    }
    const height = poolUnsignedInteger(params["height"], "Epic height");
    const jobId = poolUnsignedInteger(params["job_id"], "Epic job id");
    const entry = params["difficulty"].find((item) => Array.isArray(item) && item[0] === "progpow");
    const difficulty = entry ? poolUnsignedInteger(entry[1], "Epic difficulty") : 0;
    if (height === 0 || difficulty === 0) { return null; }
    const job = nonceAt32Job(pool, {
      algo: "progpow", job_id: String(jobId), height,
      header_hash: keccak256(Buffer.from(params["pre_pow"], "hex")), target: fullDiff2Target(difficulty),
    }, true);
    delete pool.job_state.epic_off_turn;
    return job;
  }

  // The node builds each template for one PoW, its `algorithm` (stratumserver.rs job_template: `pow.to_str()`): a progpow
  // share on a randomx or cuckoo template is never a block, and pools reject it ("Not the progpow turn"). Drop the job
  // and pause the workers until a progpow template arrives. Without a job the results of the old one are not
  // submitted and the stall watchdog does not restart the paused workers. `epic_off_turn` holds the current block's
  // PoW from the first off-turn template to the next progpow job. The pause is sent and logged once when the active
  // pool enters it (also from a first template, which stops the last benchmark job) or when switchPool makes a
  // waiting pool active. The first-job timeout counts such a template as a usable answer (a pool that sends nothing
  // still fails it; a silent pool later hits the idle deadline).
  /** @param {number} pool_id */
  function logEpicOffTurn(pool_id) {
    poolLog(pool_id, "Waiting for the progpow turn (the current block is " + poolAt(pool_id).job_state.epic_off_turn + ")");
  }

  /** @param {number} pool_id @param {unknown} algorithm @returns {null} */
  function epicOffTurn(pool_id, algorithm) {
    const pool = poolAt(pool_id);
    const entering = !pool.job_state.epic_off_turn;
    pool.job_state.epic_off_turn = typeof algorithm === "string" && /^[a-z0-9]{1,16}$/i.test(algorithm) ? algorithm
      : "another PoW";
    delete pool.retained_jobs;
    pool.last_job = null;
    if (entering && pool_id === global.opt.pool_ids.active) {
      h.messageWorkers({ type: "pause" });
      logEpicOffTurn(pool_id);
    }
    return null;
  }

  // Raven sends [id, header, seed, target, clean, height]. EthereumStratum swaps the hashes,
  // omits height and takes its target from the pool's last difficulty.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @param {string} protocol @returns {PoolJob | null} */
  function seededHeaderJob(pool, json, protocol) {
    const raven = protocol === "raven";
    const p = json.params;
    const jobId = poolJobId(p[0]);
    const headerHash = validHexBytes(p[raven ? 1 : 2], 32);
    const seedHash = validHexBytes(p[raven ? 2 : 1], 32);
    if (jobId === null || !headerHash || !seedHash) { return null; }
    // Raven is shared by kawpow/firopow/evrprogpow. Honor the pass when no algorithm was configured.
    return nonceAt32Job(pool, {
      algo: fixedAlgoJobName(json, raven ? algoFromPass(pool) || "kawpow" : "etchash"),
      header_hash: headerHash,
      seed_hash: seedHash,
      target: raven ? ravenTarget(pool, p[3]) : ethTarget(pool),
      job_id: jobId,
      ...(raven ? { height: poolUnsignedInteger(p[5], "Raven height"), clean_jobs: p[4] !== false } : {}),
    });
  }

  // Conflux pools send either 0x-prefixed hex or a decimal integer.
  /** @param {unknown} rawTarget */
  function confluxTarget(rawTarget) {
    if (typeof rawTarget !== "string") { throw new Error("Invalid Conflux target"); }
    const target = /^0x[0-9a-f]{1,64}$/i.test(rawTarget)
      ? rawTarget.slice(2).padStart(64, "0") : decimalTarget(rawTarget, "Conflux");
    if (/^0+$/.test(target)) { throw new Error("Conflux target must be positive"); }
    return target;
  }

  // Conflux sends [id, height, header, target]. Ergo sends the same first three fields,
  // then three unused fields, the decimal target and optional ntime and clean flags.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @param {string} protocol @returns {PoolJob | null} */
  function heightHeaderJob(pool, json, protocol) {
    const ergo = protocol === "erg";
    const p = json.params;
    const jobId = poolJobId(p[0]);
    const headerHash = validHexBytes(p[2], 32);
    if (jobId === null || !headerHash) { return null; }
    const rawNtime = ergo ? p[7] : undefined;
    const ntime = validHexBytes(rawNtime, 4);
    if (rawNtime !== undefined && rawNtime !== "" && !ntime) { return null; }
    const target = ergo ? decimalTarget(p[6], "Autolykos2") : confluxTarget(p[3]);
    const extraNonce = poolExtraNonce(pool);
    return nonceAt32Job(pool, {
      algo: ergo ? fixedAlgoJobName(json, "autolykos2") : "octopus",
      header_hash: headerHash,
      target,
      job_id: jobId,
      height: poolUnsignedInteger(p[1], ergo ? "Autolykos2 height" : "Conflux height"),
      ...(ergo ? {
        clean_jobs: p.length >= 9 && p[8] !== false,
        ntime,
        extra_nonce: extraNonce,
        extra_nonce2_size: pool.job_state.extra_nonce2_size ?? Math.max(0, 8 - Math.ceil(extraNonce.length / 2)),
      } : {}),
    });
  }

  // Iron Fish mining.notify body {miningRequestId, header} with the subscribed nonce prefix and
  // the last mining.set_target.
  /** @param {PoolConfig} pool @param {PoolMessage} json @returns {PoolJob | null} */
  function ironfishNotifyJob(pool, json) {
    if (json.method !== "mining.notify" || !isObject(json.body)) { return null; }
    const requestId = poolJobId(json.body["miningRequestId"]);
    const header = validHexBytes(json.body["header"], 180);
    if (requestId === null || !header) { return null; }
    const { ironfish_target: target, ironfish_xn } = pool.job_state;
    return {
      algo: fixedAlgoJobName(json, "fishhash"),
      blob: header,
      job_id: requestId,
      noncebytes: 8,
      nonceoffset: 172,
      xn: ironfish_xn || "",
      ...(target !== undefined ? { target } : {}),
    };
  }

  // Beam job {id, input, difficulty?}: a packed difficulty, remembered for jobs that omit it.
  /** @param {PoolConfig} pool @param {PoolMessage} json @returns {PoolJob | null} */
  function beamNotifyJob(pool, json) {
    if (json.method !== "job") { return null; }
    const jobId = poolJobId(json.id);
    const input = validHexBytes(json.input, 32);
    if (jobId === null || !input) { return null; }
    const packed = beamPackedDifficulty(json.difficulty ?? pool.job_state.beam_difficulty);
    if (packed === null) { throw new Error("Invalid Beam packed difficulty"); }
    const job = {
      algo:        "beamhash3",
      header_hash: input,                           // 64hex = 32-byte prework (goes at blob offset 0)
      job_id:      jobId,
      difficulty:  packed,                          // raw packed int32, for reporting
      target: packed.toString(16).padStart(64, "0"), // native reads the packed int from the low four bytes
      // A retained job resumes with its accepted prefix, even after later pool settings change.
      xn: pool.job_state.beam_nonceprefix ?? "",
    };
    pool.job_state.beam_difficulty = packed;
    return job;
  }

  // Decode a pool message into a PoolJob for the pool's dialect, or return null if it is not a job.
  // A login result with an embedded job also marks the pool logged in. Each job records its submit
  // mode so results are submitted in the dialect that produced the job. Malformed fields of a
  // recognized job either return null or throw, which the caller reports as a pool error.
  /** @param {number} pool_id @param {PoolMessage} json @returns {PoolJob | null} */
  function jobFromPoolMessage(pool_id, json) {
    const pool = poolAt(pool_id);
    // The login response (id 1) may carry the first job.
    if (json.id === 1 && !("error" in json && json.error !== null) &&
        isObject(json.result) && Object.hasOwn(json.result, "job")) {
      const rawJob = json.result["job"];
      if (!isObject(rawJob)) { throw new Error("Malformed login job: expected a job object"); }
      const messageAlgo = json.result["algo"] ?? rawJob["algo"];
      const loginAlgo = typeof messageAlgo === "string" ? normalizeAlgoName(messageAlgo) : null;
      const nativePearl = (loginAlgo === "pearlhash" || poolProtocol(pool) === "pearlhash") &&
        typeof rawJob["header"] === "string";
      const job = nativePearl ? pearlHashJob(pool, rawJob, messageAlgo)
        : isQpowJob(rawJob) ? qpowJob(rawJob) : loginJobWithResultMetadata(json.result, rawJob);
      if (!job) { throw new Error("Malformed login job"); }
      pool.logged_in = true;
      return commitSubmitMode(nativePearl ? "pearlhash" : null, job, json.result["clean_jobs"]);
    }
    if (!pool.logged_in) { return null; }
    const protocol = poolProtocol(pool);

    // Pearl pools push object params with mining.notify. XMRig Proxy uses job for later updates.
    if (isObject(json.params)) {
      if ((json.method === "mining.notify" || json.method === "job") && typeof json.params["header"] === "string" &&
          (protocol === "pearlhash" || pool.last_job?.submit_mode === "pearlhash")) {
        return commitSubmitMode("pearlhash", pearlHashJob(pool, json.params, json.algo));
      }
      if (json.method === "job" && protocol !== "pearlhash" && protocol !== "epic") {
        const pushed = json.params["job"];
        if (isQpowJob(pushed)) { return commitSubmitMode(null, qpowJob(pushed), json.params["clean_jobs"]); }
        if (!isPoolJob(json.params)) { throw new Error("Invalid generic pool job"); }
        return commitSubmitMode(null, json.params);
      }
    }
    const decoder = dialectSpec(protocol).notify;
    return decoder ? commitSubmitMode(protocol, decoder(pool, json, protocol, pool_id)) : null;
  }

  return {
    dialectSpec, applyPoolControl, validExtraNonce, rememberLoginExtraNonce, rememberSubscribeExtraNonce,
    switchPool, jobFromPoolMessage, isWorkProxyResponse,
  };
};
