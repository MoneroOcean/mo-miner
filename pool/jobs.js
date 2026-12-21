"use strict";

const crypto = require("node:crypto");
const { decimalInteger, isObject, parseUnsignedDecimal, parseUint64Decimal } = require("../helper/validate");
const { MAX_WORKER_ID_CHARS, hasValidJobNumbers, isIdentifier, isJobId, isJobNonce, sharedJobStringFields } =
  require("../helper/worker-protocol");
const { hexWithoutPrefix, reverseHexBytes } = require("../miner/submission");
const { compactToTarget256, nonceMaskHex, reverseHex, target256CompactFloor, UINT256_MAX } = require("../helper/hash");

/**
 * @param {{
 *   h: typeof import("../helper"),
 *   normalizeAlgoName(algo: string | null | undefined): string | null | undefined,
 *   poolAt(poolId: number): PoolConfig,
 *   poolProtocol(pool: PoolConfig): string,
 *   pearlhashDiffFromJobId(jobId: unknown): number | undefined,
 *   beamPackedTarget(difficulty: unknown): string,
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
  h, normalizeAlgoName, poolAt, poolProtocol,
  pearlhashDiffFromJobId, beamPackedTarget, softClosePool,
  poolLog, poolLogErr, poolErrorText, poolName, algoFromPass, connectPoolThrottle,
}) => {

  // Accommodates a 64-KiB field encoded as hexadecimal while bounding every generic job string.
  const MAX_POOL_JOB_STRING_CHARS = 128 * 1024;

  const poolJobStringFields = [ ...sharedJobStringFields, "blob_hex", "dev", "nbits" ];

  /** @param {unknown} value @returns {string | number | null} */
  function poolJobId(value) { return isJobId(value) ? value : null; }

  // Admit a pushed or login job object only when every known field has its documented type, so
  // setJob never sees a wrong-typed field. Algorithm-specific checks happen when the job is built.
  /** @param {unknown} value @returns {value is PoolJob} */
  function isPoolJob(value) {
    if (!isObject(value) || (value["algo"] != null &&
        (typeof value["algo"] !== "string" || value["algo"].length > 128))) {
      return false;
    }
    for (const key of poolJobStringFields) {
      // A generic job's id becomes the worker ID carried back in each result.
      const maxStringChars = key === "id" ? MAX_WORKER_ID_CHARS : MAX_POOL_JOB_STRING_CHARS;
      if (value[key] !== undefined && (typeof value[key] !== "string" || value[key].length > maxStringChars)) {
        return false;
      }
    }
    for (const key of [ "pool_id", "worker_id" ]) {
      const field = value[key];
      const maxStringChars = key === "worker_id" ? MAX_WORKER_ID_CHARS : 256;
      if (field !== undefined &&
          (!isIdentifier(field) || (typeof field === "string" && field.length > maxStringChars))) {
        return false;
      }
    }
    if (!isJobId(value["job_id"]) ||
        ![ "blob", "blob_hex", "header_hash", "pre_pow" ].some((key) =>
          typeof value[key] === "string" && value[key].length > 0)) {
      return false;
    }
    // Only the PearlHash dialect checks a V4 job's parent chain, so other jobs stay V3.
    return hasValidJobNumbers(value) && value["pearlhash_cert_version"] !== 4 &&
      (value["nonce"] === undefined || isJobNonce(value["nonce"]));
  }

  /** @param {PoolMessage} json @returns {json is ObjectParamsPoolMessage} */
  function isJobNotification(json) { return json.method === "job" && isObject(json.params); }

  // Most pool notifications use mining.notify; control messages name their method explicitly.
  /** @param {PoolMessage} json @param {number} minimumParams @param {string} [method]
   * @returns {json is ArrayPoolMessage} */
  function isArrayNotification(json, minimumParams, method = "mining.notify") {
    return json.method === method && Array.isArray(json.params) && json.params.length >= minimumParams;
  }

  // Beam JSON-RPC `job`: TOP-LEVEL {input(64hex), difficulty(int32), id, method:"job"} (no params array).
  /** @param {PoolMessage} json @returns {json is PoolMessage & {input: string}} */
  function isBeamJobNotification(json) { return json.method === "job" && typeof json["input"] === "string"; }

  // Kaspa-family mining.notify carries 3 params:
  // [jobId(string), [u0,u1,u2,u3] (4 uint64 LE pre-pow words), timestamp(ms uint64)]. The 4 words are the
  // 32-byte BLAKE2b pre-pow hash (TS=0,Nonce=0) split into little-endian uint64s. They overflow JS
  // Number, so parsePoolLine re-extracts them from the raw line into json.__kaspa_words (decimal strings).
  /** @param {PoolMessage} json @returns {json is ArrayPoolMessage} */
  function isKaspaJobNotification(json) {
    return isArrayNotification(json, 3) && Array.isArray(json.params[1]) && json.params[1].length >= 4;
  }

  // XELIS mining.notify: [job_id, timestamp_ms_hex, header_work_hash, algorithm, clean_jobs].
  /** @param {PoolMessage} json @returns {json is ArrayPoolMessage} */
  function isXelisJobNotification(json) {
    if (!isArrayNotification(json, 5)) { return false; }
    const algo = typeof json.params[3] === "string" ? normalizeAlgoName(json.params[3]) : null;
    return algo === "xelishashv3" && typeof json.params[4] === "boolean";
  }

  // Echelon accepts the four-field short job dialect plus the official five-field form.
  // Pearl pools push mining.notify with OBJECT params; XMRig Proxy uses method "job" for later
  // updates with the same payload.
  /** @param {PoolMessage} json @returns {json is ObjectParamsPoolMessage} */
  function isPearlHashJobNotification(json) {
    return (json.method === "mining.notify" || json.method === "job") && isObject(json.params) &&
      typeof json.params["header"] === "string";
  }

  // Iron Fish uses a custom OBJECT-based stratum: every push is {id, method, body:{...}} (NOT params).
  // mining.notify carries the 180-byte FishHash v3 header; randomness is at byte offset 172.
  /** @param {PoolMessage} json @returns {json is BodyPoolMessage} */
  function isIronfishJobNotification(json) {
    return json.method === "mining.notify" && isObject(json.body) && typeof json.body["header"] === "string";
  }

  // Iron Fish mining.set_target carries a 64-hex BE 256-bit target in body.target.
  /** @param {PoolMessage} json @returns {json is BodyPoolMessage} */
  function isIronfishSetTargetNotification(json) {
    return json.method === "mining.set_target" && isObject(json.body) && typeof json.body["target"] === "string";
  }

  /** @param {PoolMessage} json @returns {json is ResultArrayPoolMessage} */
  function isCortexWorkResponse(json) {
    return typeof json.method !== "string" && (json.id === 100 || json.id === 0) &&
      Array.isArray(json.result) && json.result.length >= 3;
  }

  /** @param {PoolMessage} json @returns {json is ArrayPoolMessage} */
  function isSetTargetNotification(json) { return isArrayNotification(json, 1, "mining.set_target"); }

  /** @param {PoolMessage} json @returns {json is ArrayPoolMessage} */
  function isSetDifficultyNotification(json) { return isArrayNotification(json, 1, "mining.set_difficulty"); }

  // Kaspa pushes a standalone set_extranonce (NO "mining." prefix) carrying [extranonce_hex, size]; it
  // also rides in the subscribe result. Either way the extranonce becomes the leading bytes of the nonce.
  /** @param {PoolMessage} json @returns {json is ArrayPoolMessage} */
  function isSetExtranonceNotification(json) {
    return isArrayNotification(json, 1, "set_extranonce") || isArrayNotification(json, 1, "mining.set_extranonce");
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

  /** @param {string | null} mode @param {PoolJob | null} job */
  function commitSubmitMode(mode, job) {
    if (job) { job.submit_mode = mode; }
    return job;
  }

  // extra_nonce2_size is a byte count (0..8) sent as a number or a decimal string.
  /** @param {unknown} value @returns {number | null} */
  function parseExtraNonce2Size(value) {
    const size = decimalInteger(value);
    return Number.isInteger(size) && size >= 0 && size <= 8 ? size : null;
  }

  /** @param {number} pool_id @param {unknown} value */
  function rememberPoolExtraNonceHex(pool_id, value) {
    const extraNonce = validExtraNonce(value);
    const pool = poolAt(pool_id);
    if (extraNonce || value === "") { pool.job_state.extra_nonce = extraNonce; }
  }

  /** @param {number} pool_id @param {unknown} result */
  function rememberSubscribeExtraNonce(pool_id, result) {
    if (!Array.isArray(result)) { return; }
    const pool = poolAt(pool_id);
    const state = pool.job_state;
    if (poolProtocol(pool) === "xelis") {
      state.xelis_extra_nonce = validHexBytes(result[1], 32);
      state.xelis_public_key = validHexBytes(result[3], 32);
      return;
    }
    // Only the standard subscribe tuple carries a separate extranonce2 size.
    const subscription = Array.isArray(result[0]) || result[0] == null;
    for (const candidate of subscription ? [ result[1] ] : result) {
      const prefix = validExtraNonce(candidate);
      if (prefix) {
        state.extra_nonce = prefix;
        break;
      }
    }
    if (subscription) {
      const size = parseExtraNonce2Size(result[2]);
      if (size !== null) { state.extra_nonce2_size = size; }
    }
  }

  /** @param {number} pool_id @param {unknown[]} params */
  function rememberXelisExtranonce(pool_id, params) {
    const pool = poolAt(pool_id);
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
    return positiveUint256(value, `${label} target`).toString(16).padStart(64, "0");
  }

  /** @param {unknown} value @param {string} label */
  function positiveUint256(value, label) {
    const number = parseUnsignedDecimal(value, UINT256_MAX, label);
    if (number === 0n) { throw new Error(`${label} must be positive`); }
    return number;
  }

  // Build a NexaPoW job from the four-field short job dialect (fixed 4-byte extranonce prefix) or the
  // official five-field form (8-byte extranonce plus ntime). Returns null for malformed fields.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function nexaNotifyJob(pool, json) {
    const p = json.params;
    const shortNonce = p.length === 4;
    const jobId = poolJobId(p[0]);
    const header = validHexBytes(p[1], 32);
    const extraNonce = validHexBytes(pool.job_state.extra_nonce, shortNonce ? 4 : 8);
    if (jobId === null || !header || !extraNonce || pool.job_state.extra_nonce2_size !== (shortNonce ? 4 : 8)) {
      return null;
    }
    const common = {
      algo: "nexapow", job_id: jobId, extra_nonce: extraNonce, noncebytes: 8,
      target: pool.job_state.nexa_target || h.ethDiff2Target(pool.job_state.nexa_difficulty || 1),
      difficulty: pool.job_state.nexa_difficulty || 1,
    };
    if (shortNonce) {
      const nbits = validHexBytes(p[3], 4);
      if (!nbits) { return null; }
      // Normalize the wire's serialized header to the native display-order ABI. The fixed pool
      // prefix is separate from the worker's eight-byte search nonce.
      return {
        ...common,
        blob: reverseHex(header) + extraNonce + "00".repeat(8),
        height: poolUnsignedInteger(p[2], "Nexa height"), nbits, extra_nonce2_size: 4, nonceoffset: 36,
        nonce: "0000000000000000", nicehash_mask: "0000000000000000",
      };
    }
    const nbits = validHexBytes(p[2], 4);
    const ntime = validHexBytes(p[3], 8);
    if (!nbits || !ntime || typeof p[4] !== "boolean") { return null; }
    return { ...common, blob: header + extraNonce + "00".repeat(8), nbits, ntime, nonceoffset: 40 };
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
    const version = validHexBytes(p[1], 4);
    const prevhash = validHexBytes(p[2], 32);
    const merkle = validHexBytes(p[3], 32);
    const reserved = validHexBytes(p[4], 32);
    const ntime = validHexBytes(p[5], 4);
    const bits = validHexBytes(p[6], 4);
    if (!version || !prevhash || !merkle || !reserved || !ntime || !bits) { return null; }

    const nonce1 = poolExtraNonce(pool);                 // pool nonce prefix (var length 2-4 bytes)
    const nonce  = (nonce1 + "0".repeat(64)).slice(0, 64); // 32-byte nonce = nonce1 || zero nonce2
    const blob   = version + prevhash + merkle + reserved + ntime + bits + nonce; // 280 hex = 140 bytes

    /** @type {PoolJob} */
    const job = {
      algo: fixedAlgoJobName(json, "zelhash"),
      blob: blob,
      job_id: jobId,
      clean_jobs: p[7] !== false,
      ntime: ntime,
      nonce1_len: nonce1.length / 2,   // bytes of the fixed pool prefix; the rest of the 32 B is nonce2
      noncebytes: 8,                   // the solver's incrementing search counter is 8 bytes
      nonceoffset: 108 + nonce1.length / 2,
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

  // Build the KarlsenHashV2 80-byte header job from a Kaspa-family mining.notify. Header layout (LE) =
  //   pre_pow_hash(32) || timestamp(8) || zero(32) || nonce(8).
  // The 4 pre-pow uint64 words go in LITTLE-endian at offsets 0,8,16,24; the timestamp LE at 32. The
  // 8-byte search nonce at offset 72 is seeded so the pool's extranonce occupies its HIGH bytes (the
  // pool parses the submitted nonce big-endian with the extranonce as the leading bytes). The native
  // search counter advances the LOW bytes (nonce2); nicehash_mask fixes the extranonce high bytes.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function kaspaNotifyJob(pool, json) {
    const p = json.params;
    const jobId = poolJobId(p[0]);
    if (jobId === null) { return null; }
    const exactWords = json.__kaspa_words;
    if (!Array.isArray(exactWords) || exactWords.length < 4 || json.__kaspa_timestamp === undefined) {
      throw new Error("Missing exact Kaspa pre-pow values");
    }
    const words = exactWords.slice(0, 4).map(parseUint64Decimal);
    const timestamp = parseUint64Decimal(json.__kaspa_timestamp);

    let blob = "";
    for (const word of words) { blob += le8Hex(word); }
    blob += le8Hex(timestamp);          // timestamp word (offset 32)
    blob += "00".repeat(32);            // zero padding (offsets 40..71)

    // Extranonce is the leading (high) bytes of the 8-byte nonce. Seed job.nonce with it in the high
    // bytes; the native writes the nonce LE at offset 72, so the high bytes land at the top of the field.
    const xn = poolExtraNonce(pool);                       // 0..3 byte hex (e.g. "56e0")
    const nonceSeedHex = (xn + "0".repeat(16)).slice(0, 16); // 8-byte uint64 hex, xn in the high bytes
    blob += "0000000000000000";         // nonce placeholder at offset 72 (native re-embeds the seed)

    return {
      algo: fixedAlgoJobName(json,
        algoFromPass(pool) || (poolProtocol(pool) === "hoosat" ? "hoohash" : "karlsenhashv2")),
      blob: blob,                        // 160 hex = 80 bytes
      job_id: jobId,
      target: pool.job_state.kaspa_target || kaspaDiffToTarget(pool.job_state.kaspa_difficulty || 1),
      difficulty: pool.job_state.kaspa_difficulty || 1,
      noncebytes: 8,
      nonceoffset: 72,
      nonce: nonceSeedHex,
      nicehash_mask: nonceMaskHex(xn.length / 2, 8),
    };
  }

  // 8-byte little-endian hex of a uint64 (BigInt).
  /** @param {bigint} value */
  function le8Hex(value) {
    let v = value;
    let out = "";
    for (let i = 0; i < 8; ++i) {
      out += (v & 0xFFn).toString(16).padStart(2, "0");
      v >>= 8n;
    }
    return out;
  }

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
    const diff = positiveUint256(difficulty, "XELIS difficulty");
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

  // Build a XELIS v3 job: header work hash, big-endian timestamp, zero nonce, then the extranonce and
  // miner public key from subscribe. Returns null until subscribe supplied both.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function xelisNotifyJob(pool, json) {
    const p = json.params;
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
    /** @type {PoolJob} */
    const job = {
      algo: "xelishashv3",
      blob: headerWorkHash + timestampHex.padStart(16, "0") + "00".repeat(8) +
            pool.job_state.xelis_extra_nonce + pool.job_state.xelis_public_key,
      header_hash: headerWorkHash,
      job_id,
      target,
      noncebytes: 8,
      nonceoffset: 40,
    };
    if (Number.isSafeInteger(difficulty) && difficulty > 0) { job.difficulty = difficulty; }
    return job;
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

  /** @param {string} hex */
  function sha256dHex(hex) {
    const once = crypto.createHash("sha256").update(Buffer.from(hex, "hex")).digest();
    return crypto.createHash("sha256").update(once).digest("hex");
  }

  // A V4 job keys its B side by the parent header, so the 1 to 4 ancestors must form the header's
  // chain: each header's prev_block (bytes 4..36, raw, not byte-reversed) is SHA256d of the next ancestor.
  /** @param {unknown} value @param {string} header @returns {string} the parent header */
  function pearlHashParent(value, header) {
    const ancestors = pearlHashAncestors(value);
    if (ancestors.length === 0) { throw new Error("PearlHash V4 job has no ancestor headers"); }
    let child = header.toLowerCase();
    for (const ancestor of ancestors) {
      if (child.slice(8, 72) !== sha256dHex(ancestor)) {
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
    const nonceSlot = params["nonce_slot"];
    if (nonceSlot !== undefined) {
      if (typeof nonceSlot !== "number" && typeof nonceSlot !== "string") {
        throw new Error("Invalid PearlHash seed slot");
      }
      job.nonce_slot = nonceSlot;
    }
    const nonceStride = params["nonce_stride"];
    if (nonceStride !== undefined) {
      if (typeof nonceStride !== "number" && typeof nonceStride !== "string") {
        throw new Error("Invalid PearlHash seed stride");
      }
      job.nonce_stride = nonceStride;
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

  /** @param {number} activePool @param {(job: PoolJob) => MiningJob} setJob */
  function reactivateBackupPool(activePool, setJob) {
    for (let pool_id = 0; pool_id < global.opt.pools.length; ++pool_id) {
      if (pool_id === global.opt.pool_ids.donate || pool_id === activePool) { continue; }
      const job = activateAlivePool(pool_id, setJob, "backup");
      if (job) { return job; }
    }
    return null;
  }

  /** @param {number} pool_id */
  function nextNonDonatePool(pool_id) {
    const count = global.opt.pools.length;
    for (let offset = 1; offset <= count; ++offset) {
      const candidate = (pool_id + offset) % count;
      if (candidate !== global.opt.pool_ids.donate) { return candidate; }
    }
    return null;
  }

  // switch active pool to the next available pool (except donate pool) preferring pool with already alive socket if any
  /** @param {number} pool_id @param {(job: PoolJob) => MiningJob} setJob */
  function switchPool(pool_id, setJob) {
    softClosePool(pool_id);

    const activePool  = global.opt.pool_ids.active;

    // do not care about not active pool
    if (pool_id !== activePool) { return; }

    // select already alive pool if possible, except donate pool (starting from primary pool)
    const primaryPool = global.opt.pool_ids.primary;
    const aliveJob = (primaryPool !== null && activateAlivePool(primaryPool, setJob, "the primary")) ||
      reactivateBackupPool(activePool, setJob);
    if (aliveJob) { return aliveJob; }

    // The lost pool's job can no longer be submitted (its results are dropped), so stop hashing
    // it; the next pool job resumes the workers.
    h.messageWorkers({ type: "pause" });

    // select the next available pool except donate pool
    const nextPool = nextNonDonatePool(pool_id);
    if (nextPool === null) { return; }
    global.opt.pool_ids.active = nextPool;
    return connectPoolThrottle(nextPool, setJob);
  }

  /** @type {Record<string, "eth_target" | "zelhash_target" | "ironfish_target">} */
  const protocolTargetFields = {
    eth: "eth_target",
    zelhash: "zelhash_target",
    ironfish: "ironfish_target",
  };

  // mining.set_target is shared by several dialects, but Raven right-pads its compact target while
  // full 256-bit targets keep their numeric left alignment.
  /** @param {number} pool_id @param {unknown} target */
  function handleSetTarget(pool_id, target) {
    const pool = poolAt(pool_id);
    if (typeof target !== "string") { throw new Error("Invalid pool target message"); }
    const protocol = poolProtocol(pool);
    if (protocol === "raven") {
      pool.job_state.raven_target = ravenTarget(pool, target);
      return;
    }
    const hex = hexWithoutPrefix(target);
    h.target256ToWork(hex);
    const field = protocolTargetFields[protocol] ?? "stratum_target";
    pool.job_state[field] = protocol === "zelhash" || protocol === "ironfish" ? hex.padStart(64, "0") : hex;
  }

  // Store a set_difficulty push in the field the pool's dialect reads when it builds the next job.
  /** @param {number} pool_id @param {ArrayPoolMessage} json */
  function handleSetDifficulty(pool_id, json) {
    const pool = poolAt(pool_id);
    const protocol = poolProtocol(pool);
    const raw = json.params[0];
    if (protocol === "xelis") {
      // XELIS difficulty is an integer up to 256 bits, so keep its decimal string exact.
      const exactDifficulty = positiveUint256(raw, "XELIS difficulty");
      pool.job_state.xelis_difficulty = typeof raw === "string" ? raw : Number(exactDifficulty);
      return;
    }
    const difficulty = positiveDifficulty(raw, "pool");
    pool.job_state.eth_difficulty = difficulty;
    if (protocol === "verthash") { pool.job_state.verthash_difficulty = difficulty; }
    // Var-diff PearlHash pools may push a standalone set_difficulty; stash it so the next job picks
    // it up if the notify itself omits a diff field (otherwise jobTarget would fall back to MAX).
    if (protocol === "pearlhash") { pool.job_state.pearlhash_difficulty = difficulty; }
    // Kaspa pushes mining.set_difficulty [diff] (a float). Stash it and precompute the BE share target;
    // the next mining.notify (which carries no target) picks it up via kaspaNotifyJob.
    if (protocol === "kaspa" || protocol === "hoosat") {
      pool.job_state.kaspa_difficulty = difficulty;
      pool.job_state.kaspa_target = kaspaDiffToTarget(raw);
    }
    if (protocol === "echelon") {
      pool.job_state.nexa_difficulty = difficulty;
      pool.job_state.nexa_target = h.ethDiff2Target(difficulty);
    }
  }

  /** @param {PoolConfig} pool @param {PoolJob & {algo: string, header_hash: string}} job @returns {PoolJob} */
  function nonceAt32Job(pool, job) {
    const prefix = poolExtraNonce(pool), nonce = prefix.padEnd(16, "0").slice(0, 16);
    return {
      ...job,
      blob: job.header_hash + reverseHexBytes(nonce),
      nonce,
      nicehash_mask: nonceMaskHex(prefix.length / 2, 8),
      noncebytes: 8,
      nonceoffset: 32,
    };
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
    /** @param {Buffer} data @returns {Buffer} */
    const hash256 = (data) => crypto.createHash("sha256").update(
      crypto.createHash("sha256").update(data).digest()).digest();
    let merkle = hash256(Buffer.from(coinbase1 + poolExtraNonce(pool) + xnonce2 + coinbase2, "hex"));
    for (const branch of branches) { merkle = hash256(Buffer.concat([ merkle, Buffer.from(branch, "hex") ])); }
    const previousHeader = [ ...Array(8).keys() ]
      .map((i) => reverseHex(previousHash.slice(i * 8, i * 8 + 8)))
      .join("");
    // Verthash hashes the reference miner's internal 32-bit-word header: Stratum scalars and the
    // previous hash are byte-reversed per word, while the computed Merkle digest stays unchanged.
    const job = {
      algo: "verthash", job_id: jobId,
      blob: reverseHex(version) + previousHeader + merkle.toString("hex") +
        reverseHex(ntime) + reverseHex(bits) + "00000000",
      noncebytes: 4, nonceoffset: 76, difficulty: pool.job_state.verthash_difficulty || 1,
      extranonce2: xnonce2, ntime, clean_jobs: p[8] !== false,
    };
    return job;
  }

  /** @param {PoolMessage} json @param {string} fallback @returns {string} */
  function fixedAlgoJobName(json, fallback) {
    const messageAlgo = typeof json.algo === "string" ? json.algo : null;
    return normalizeAlgoName(messageAlgo || global.opt.job.algo || fallback) || fallback;
  }

  /** @param {PoolConfig} pool @param {ResultArrayPoolMessage} json @returns {PoolJob | null} */
  function cortexWorkJob(pool, json) {
    const header = validHexBytes(json.result[0], 32);
    const target = validHexBytes(json.result[2], 32);
    const height = parseCortexHeight(json.result[3]);
    if (!header || !target || height === null) { return null; }
    pool.job_state.cortex_nonce ??= crypto.randomBytes(6).toString("hex");
    return {
      algo: "c30", blob: header, header_hash: "0x" + header, job_id: header,
      target, proofsize: 42, noncebytes: 8, nonceoffset: 0, nonce: pool.job_state.cortex_nonce,
      height,
    };
  }

  // mining.notify [job_id, header_hash, seed_hash, target, clean, height] of the raven dialect.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function ravenNotifyJob(pool, json) {
    const jobId = poolJobId(json.params[0]);
    const headerHash = validHexBytes(json.params[1], 32);
    const seedHash = validHexBytes(json.params[2], 32);
    if (jobId === null || !headerHash || !seedHash) { return null; }
    return nonceAt32Job(pool, {
      // raven dialect is shared by kawpow/firopow/evrprogpow; resolve the actual algo from the job,
      // the configured global job, or the pool pass (falling back to kawpow) so firopow/evrprogpow
      // pools select the right seal/epoch instead of always hashing kawpow.
      algo: fixedAlgoJobName(json, algoFromPass(pool) || "kawpow"),
      header_hash: headerHash,
      seed_hash: seedHash,
      target: ravenTarget(pool, json.params[3]),
      job_id: jobId,
      height: poolUnsignedInteger(json.params[5], "Raven height"),
      clean_jobs: json.params[4] !== false,
    });
  }

  // EthereumStratum mining.notify [job_id, seed_hash, header_hash, clean]; the target comes from
  // the pool's last difficulty.
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function ethNotifyJob(pool, json) {
    const jobId = poolJobId(json.params[0]);
    const seedHash = validHexBytes(json.params[1], 32);
    const headerHash = validHexBytes(json.params[2], 32);
    if (jobId === null || !seedHash || !headerHash) { return null; }
    return nonceAt32Job(pool, {
      algo: fixedAlgoJobName(json, "etchash"),
      header_hash: headerHash,
      seed_hash: seedHash,
      target: ethTarget(pool),
      job_id: jobId,
    });
  }

  // Conflux mining.notify [job_id, height, header_hash, target].
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function confluxNotifyJob(pool, json) {
    const jobId = poolJobId(json.params[0]);
    const headerHash = validHexBytes(json.params[2], 32);
    if (jobId === null || !headerHash) { return null; }
    const rawTarget = json.params[3];
    if (typeof rawTarget !== "string") { throw new Error("Invalid Conflux target"); }
    // Conflux pools send either 0x-prefixed hex or a decimal integer.
    const target = /^0x[0-9a-f]{1,64}$/i.test(rawTarget)
      ? rawTarget.slice(2).padStart(64, "0") : decimalTarget(rawTarget, "Conflux");
    if (/^0+$/.test(target)) { throw new Error("Conflux target must be positive"); }
    return nonceAt32Job(pool, {
      algo: "octopus",
      header_hash: headerHash,
      target,
      job_id: jobId,
      height: poolUnsignedInteger(json.params[1], "Conflux height"),
    });
  }

  // Ergo mining.notify [job_id, height, header_hash, , , , target, ntime?, clean?].
  /** @param {PoolConfig} pool @param {ArrayPoolMessage} json @returns {PoolJob | null} */
  function ergNotifyJob(pool, json) {
    const jobId = poolJobId(json.params[0]);
    const headerHash = validHexBytes(json.params[2], 32);
    const rawNtime = json.params[7];
    const ntime = rawNtime === undefined || rawNtime === "" ? "" : validHexBytes(rawNtime, 4);
    if (jobId === null || !headerHash || (rawNtime !== undefined && rawNtime !== "" && !ntime)) { return null; }
    const target = decimalTarget(json.params[6], "Autolykos2");
    const extraNonce = poolExtraNonce(pool);
    return nonceAt32Job(pool, {
      algo: fixedAlgoJobName(json, "autolykos2"),
      header_hash: headerHash,
      target,
      job_id: jobId,
      height: poolUnsignedInteger(json.params[1], "Autolykos2 height"),
      clean_jobs: json.params.length >= 9 && json.params[8] !== false,
      ntime,
      extra_nonce: extraNonce,
      extra_nonce2_size: pool.job_state.extra_nonce2_size ?? Math.max(0, 8 - Math.ceil(extraNonce.length / 2)),
    });
  }

  // Iron Fish mining.notify body {miningRequestId, header} with the subscribed nonce prefix and
  // the last mining.set_target.
  /** @param {PoolConfig} pool @param {BodyPoolMessage} json @returns {PoolJob | null} */
  function ironfishNotifyJob(pool, json) {
    const body = json.body;
    const requestId = poolJobId(body["miningRequestId"]);
    const header = validHexBytes(body["header"], 180);
    if (requestId === null || !header) { return null; }
    /** @type {PoolJob} */
    const job = {
      algo: fixedAlgoJobName(json, "fishhash"),
      blob: header, // 180-byte FishHash v3 header; the 8-byte randomness field starts at offset 172.
      job_id: requestId,
      noncebytes: 8,
      nonceoffset: 172,
      xn: pool.job_state.ironfish_xn || "",
    };
    if (pool.job_state.ironfish_target !== undefined) { job.target = pool.job_state.ironfish_target; }
    return job;
  }

  // Beam job {id, input, difficulty?}: a packed difficulty, remembered for jobs that omit it.
  /** @param {PoolConfig} pool @param {PoolMessage & {input: string}} json @returns {PoolJob | null} */
  function beamNotifyJob(pool, json) {
    const jobId = poolJobId(json.id);
    const input = validHexBytes(json.input, 32);
    if (jobId === null || !input) { return null; }
    const rawPacked = json.difficulty ?? pool.job_state.beam_difficulty;
    const target = beamPackedTarget(rawPacked);
    const packed = typeof rawPacked === "number" ? rawPacked : Number(rawPacked);
    const job = {
      algo:        "beamhash3",
      header_hash: input,                           // 64hex = 32-byte prework (goes at blob offset 0)
      job_id:      jobId,
      difficulty:  packed,                          // raw packed int32, for reporting
      target,                                       // native re-derives the packed int from the target
      // A retained job resumes with its accepted prefix, even after later pool settings change.
      xn: pool.job_state.beam_nonceprefix ?? "",
    };
    pool.job_state.beam_difficulty = packed;
    return job;
  }

  // Protocol-specific job notifications. A pool has one protocol, so at most one entry applies.
  /** @type {ReadonlyMap<string, (pool: PoolConfig, json: PoolMessage) => PoolJob | null>} */
  const notifyDialects = new Map([
    [ "raven", (pool, json) => isArrayNotification(json, 6) ? ravenNotifyJob(pool, json) : null ],
    [ "verthash", (pool, json) => isArrayNotification(json, 9) ? verthashNotifyJob(pool, json) : null ],
    [ "eth", (pool, json) => isArrayNotification(json, 4) ? ethNotifyJob(pool, json) : null ],
    [ "conflux", (pool, json) => isArrayNotification(json, 4) ? confluxNotifyJob(pool, json) : null ],
    [ "erg", (pool, json) => isArrayNotification(json, 7) ? ergNotifyJob(pool, json) : null ],
    [ "zelhash", (pool, json) => isArrayNotification(json, 8) ? equihashNotifyJob(pool, json) : null ],
    [ "echelon", (pool, json) =>
      isArrayNotification(json, 4) && json.params.length <= 5 ? nexaNotifyJob(pool, json) : null ],
    [ "ironfish", (pool, json) => isIronfishJobNotification(json) ? ironfishNotifyJob(pool, json) : null ],
    [ "kaspa", (pool, json) => isKaspaJobNotification(json) ? kaspaNotifyJob(pool, json) : null ],
    [ "hoosat", (pool, json) => isKaspaJobNotification(json) ? kaspaNotifyJob(pool, json) : null ],
    [ "xelis", (pool, json) => isXelisJobNotification(json) ? xelisNotifyJob(pool, json) : null ],
    [ "beam", (pool, json) => isBeamJobNotification(json) ? beamNotifyJob(pool, json) : null ],
  ]);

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
      const job = nativePearl ? pearlHashJob(pool, rawJob, messageAlgo) : loginJobWithResultMetadata(json.result, rawJob);
      if (!job) { throw new Error("Malformed login job"); }
      if (json.result["clean_jobs"] !== undefined && json.result["clean_jobs"] !== false) { job.clean_jobs = true; }
      pool.logged_in = true;
      return commitSubmitMode(nativePearl ? "pearlhash" : null, job);
    }
    if (!pool.logged_in) { return null; }
    const protocol = poolProtocol(pool);

    if (protocol === "cortex" && isCortexWorkResponse(json)) {
      return commitSubmitMode("cortex", cortexWorkJob(pool, json));
    }
    if (isPearlHashJobNotification(json) && (protocol === "pearlhash" || pool.last_job?.submit_mode === "pearlhash")) {
      return commitSubmitMode("pearlhash", pearlHashJob(pool, json.params, json.algo));
    }
    if (protocol !== "pearlhash" && isJobNotification(json)) {
      if (!isPoolJob(json.params)) { throw new Error("Invalid generic pool job"); }
      return commitSubmitMode(null, json.params);
    }
    const decoder = notifyDialects.get(protocol);
    return decoder ? commitSubmitMode(protocol, decoder(pool, json)) : null;
  }

  return {
    isIronfishSetTargetNotification, isSetTargetNotification,
    isSetDifficultyNotification, isSetExtranonceNotification, parseExtraNonce2Size,
    validExtraNonce, rememberPoolExtraNonceHex, rememberSubscribeExtraNonce,
    switchPool, handleSetTarget, rememberXelisExtranonce, handleSetDifficulty,
    jobFromPoolMessage,
  };
};
