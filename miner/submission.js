"use strict";

const zlib = require("node:zlib");
const { edge_hex2arr, reverseHex } = require("../helper/hash");
const { MAX_PEARL_PROOF_BYTES, MAX_PEARL_PROOF_BASE64, isJobNonce, isNonceHex } = require("../helper/worker-protocol");
const { isSafeIntegerAtLeast, ownValue } = require("../helper/validate");

// Pool and job hex fields may carry a 0x prefix. A missing or non-string value yields "", which
// every caller then rejects through its own length or digit check.
/** @param {unknown} value */
function hexWithoutPrefix(value) { return typeof value === "string" ? value.replace(/^0x/i, "") : ""; }

/** @param {unknown} value */
function normalizedFullNonce(value) {
  const hex = hexWithoutPrefix(value);
  if (!isNonceHex(hex)) { throw new Error("Invalid nonce"); }
  return hex.padStart(16, "0");
}

/** @param {unknown} value @param {number} noncebytes @param {string} [prefix]
 * @param {boolean} [requireNonzero] */
function isValidNonce(value, noncebytes, prefix = "", requireNonzero = false) {
  if ((noncebytes !== 4 && noncebytes !== 8) || !isJobNonce(value)) { return false; }
  const hex = typeof value === "number" ? value.toString(16) : value, width = noncebytes * 2;
  return hex.length <= width && (!requireNonzero || /[1-9a-f]/i.test(hex)) &&
    hex.padStart(width, "0").toLowerCase().startsWith(prefix.slice(0, width).toLowerCase());
}

/** @param {unknown} value */
function reverseHexBytes(value) {
  const hex = hexWithoutPrefix(value);
  if (!/^[0-9a-f]+$/i.test(hex) || hex.length % 2 !== 0) { throw new Error("Invalid nonce"); }
  return reverseHex(hex);
}

/** @param {Pick<PoolConfig, "login">} pool @param {PoolJob} job @param {ShareResult} value */
function ergSubmitParams(pool, job, value) {
  const size = job.extra_nonce2_size;
  if (size === undefined) { return null; }
  const nonce = normalizedFullNonce(value.nonce);
  const extraNonce2HexLength = size * 2;
  const extraNonce2 = extraNonce2HexLength ? nonce.slice(16 - extraNonce2HexLength) : "";
  return [ pool.login, job.job_id, extraNonce2, hexWithoutPrefix(job.ntime), nonce ];
}

// Nexa submit params for the job's dialect (see nexaNotifyJob in pool/jobs.js).
/** @param {Pick<PoolConfig, "login">} pool @param {PoolJob} job @param {ShareResult} value */
function nexaSubmitParams(pool, job, value) {
  const extraNonce = hexWithoutPrefix(job.extra_nonce), nonce = normalizedFullNonce(value.nonce);
  if (job.extra_nonce2_size === 4) {
    if (!/^[0-9a-f]{8}$/i.test(extraNonce)) { throw new Error("Invalid Nexa fixed nonce prefix"); }
    // Four-field jobs have no time field. This dialect ignores the timestamp slot and hashes
    // the concatenation of submit fields 2 and 4 (MagicPool's ParseWork):
    // fixed extranonce(4) || complete worker nonce(8).
    return [ pool.login, job.job_id, extraNonce, "00000000", nonce ];
  }
  return [ pool.login, job.job_id, extraNonce + nonce, hexWithoutPrefix(job.ntime) ];
}

// The submit nonce2 = the 32-byte header nonce after the pool's nonce1 prefix. The header nonce is
// nonce1 (nonce1_len bytes) || nonce2; the solver advances an 8-byte counter at the start of nonce2,
// the remaining nonce2 bytes stay as the job delivered them (zeros). Returns wire-order hex.
/** @param {PoolJob} job @param {unknown} nonceHex */
function equihashNonce2(job, nonceHex) {
  const nonce1_len = job.nonce1_len ?? 0;
  if (!isSafeIntegerAtLeast(nonce1_len, 0) || nonce1_len > 24) {
    throw new Error("Invalid Equihash nonce prefix length");
  }
  // full 32-byte nonce (64 hex) lives at the end of the 280-hex header blob
  const blob = hexWithoutPrefix(job.blob || job.blob_hex || "");
  if (!/^[0-9a-f]{280}$/i.test(blob)) { throw new Error("Invalid Equihash job blob"); }
  const fullNonce = blob.slice(-64);
  // The native prints the counter big-endian; the header stores its eight bytes little-endian.
  const counterLE = reverseHexBytes(normalizedFullNonce(nonceHex));
  // nonce2 = the counter (start of nonce2) || the nonce2 tail past the counter (job-delivered zeros);
  // the nonce1 prefix (fullNonce[0 .. nonce1_len]) is intentionally excluded per ZIP-301.
  const tail = fullNonce.slice(nonce1_len * 2 + 16);
  return (counterLE + tail).padEnd(64 - nonce1_len * 2, "0");
}

// A native ZIP-301 proof includes its canonical CompactSize prefix.
/** @type {ReadonlyMap<string, [number, string]>} */
const equihashProofs = new Map([[ "zelhash", [ 52, "34" ]], [ "zhash", [ 100, "64" ]],
  [ "equihash192_7", [ 400, "fd9001" ]]]);

/** @param {Pick<PoolConfig, "login">} pool @param {PoolJob} job
 * @param {Pick<WorkerResult, "nonce" | "solution">} value */
function equihashSubmitParams(pool, job, value) {
  const layout = equihashProofs.get(job.algo || "");
  const { solution } = value;
  if (!layout || typeof solution !== "string") { return null; }
  const [ bytes, prefix ] = layout;
  if (solution.length !== bytes * 2 + prefix.length ||
      solution.slice(0, prefix.length).toLowerCase() !== prefix) { return null; }
  return [ pool.login, job.job_id, hexWithoutPrefix(job.ntime), equihashNonce2(job, value.nonce), solution ];
}

// QPoW `submit` params: the 64-byte nonce a native search counter stands for and the 64-byte hash, whose halves the
// worker reports as hash and mix_hash. The nonce is the job blob's high half followed by sycl/qpow/poseidon2.h's
// low_nonce of the counter: eight little-endian u32 felts, 2^30 + (A0 t0 + A1 t1, -(A0 t0 + A1 t1)) for
// t0 = counter / 2^6 % 2^25 and t1 = counter % 2^6, with A0 = (4, -17, 11, -3) and A1 = (-3, 4, -17, 11), felts 6 and
// 7 also carrying counter / 2^31 in 30 + 3 bits.
const QPOW_DIRECTION = [ 4, -17, 11, -3 ];
/** @param {PoolJob} job @param {Pick<WorkerResult, "nonce" | "hash" | "mix_hash" | "worker_id">} value */
function qpowSubmitParams(job, value) {
  const blob = hexWithoutPrefix(job.blob || job.blob_hex);
  if (!/^[0-9a-f]{144}$/i.test(blob) || !value.hash || !value.mix_hash) { return null; }
  const counter = BigInt("0x" + normalizedFullNonce(value.nonce));
  const segment = counter >> 31n, t0 = Number(counter >> 6n & 0x1ffffffn), t1 = Number(counter & 0x3fn);
  const felts = new Array(8).fill(2 ** 30);
  felts[6] += Number(segment & 0x3fffffffn);
  felts[7] += Number(segment >> 30n);
  const low = Buffer.alloc(32);
  for (let i = 0; i < 8; ++i) {
    const step = (QPOW_DIRECTION[i % 4] ?? 0) * t0 + (QPOW_DIRECTION[(i + 3) % 4] ?? 0) * t1;
    low.writeUInt32LE((felts[i] ?? 0) + (i < 4 ? step : -step), 4 * i);
  }
  return { id: value.worker_id, job_id: job.job_id, nonce: blob.slice(64, 128).toLowerCase() + low.toString("hex"),
    result: (value.hash + value.mix_hash).toLowerCase() };
}

// Wallet and worker for the PearlHash and XELIS mining.authorize (XELIS submits repeat the worker, and pools may bind
// them to the authorized name). Both coins use bech32 addresses ("prl1...", "xel:..."), which contain no dot, so the
// first dot ends the wallet and a dotted worker name stays whole. A configured worker wins over the login's suffix;
// "mom" is the last resort. A leading dot is not a separator: it would leave an empty wallet.
/** @param {Pick<PoolConfig, "login" | "worker">} pool @returns {{wallet: string, worker: string}} */
function loginWorker(pool) {
  const separator = pool.login.indexOf(".");
  const split = separator > 0;
  const wallet = split ? pool.login.slice(0, separator) : pool.login;
  const suffix = split ? pool.login.slice(separator + 1) : "";
  return { wallet, worker: pool.worker || suffix || "mom" };
}

/** @param {string} proof @returns {Buffer | null} */
function decodePearlProof(proof) {
  if (proof.length > MAX_PEARL_PROOF_BASE64) { return null; }
  const raw = Buffer.from(proof, "base64");
  return raw.length > 0 && raw.length <= MAX_PEARL_PROOF_BYTES && raw.toString("base64") === proof ? raw : null;
}

/** @param {WorkerResult} value @param {PoolJob} job */
function resultHeaderHash(value, job) {
  const headerHash = value.header_hash || job.header_hash || job.blob || job.blob_hex;
  const raw = hexWithoutPrefix(headerHash);
  return raw.length >= 64 && /^[0-9a-f]+$/i.test(raw) ? raw.slice(0, 64) : "";
}

// PearlHash mining.submit object, re-encoding the proof with gzip when the pool advertised it.
/** @param {PoolJob} job @param {string | number} jobId @param {WorkerResult} v @returns {UnknownRecord | null} */
function pearlhashSubmitParams(job, jobId, v) {
  if (typeof v.plain_proof !== "string" || typeof v.jackpot !== "string" ||
      typeof v.adjustment_factor !== "string") { return null; }
  const rawProof = decodePearlProof(v.plain_proof);
  if (rawProof === null) { return null; }
  const gzip = job.pearlhash_proof_encodings?.includes("gzip") === true;
  let plainProof = v.plain_proof;
  if (gzip) {
    try { plainProof = zlib.gzipSync(rawProof).toString("base64"); } catch { return null; }
  }
  return {
    job_id: jobId, plain_proof: plainProof, ...(gzip ? { proof_encoding: "gzip" } : {}),
    jackpot: v.jackpot, adjustment_factor: Number(v.adjustment_factor),
  };
}

// XMR `login` dialect submit params; the result's proof fields select the extra fields.
/** @param {PoolJob} job @param {string | number} jobId @param {WorkerResult} v @returns {SubmitParams | null} */
function loginSubmitParams(job, jobId, v) {
  if (!v.hash && !v.mix_hash && !v.commitment && !v.edges) { return null; }
  /** @type {SubmitParams} */
  const params = { job_id: jobId, nonce: v.nonce, id: v.worker_id };
  if (v.hash !== undefined) { params.result = v.hash; }
  if (v.mix_hash) {
    const headerHash = resultHeaderHash(v, job);
    params.mixhash = v.mix_hash;
    if (headerHash) { params.header_hash = headerHash; }
  }
  if (v.commitment) { params.commitment = v.commitment; }
  if (v.edges) {
    const proofsize = job.proofsize ?? 42;
    if (!isSafeIntegerAtLeast(proofsize, 1) || v.edges.length !== proofsize * 8) { return null; }
    params.pow = edge_hex2arr(v.edges);
    // for proofsize == 42 (Tari C29) we return nonce hex as usual
    if (params.pow.length !== 42) { params.nonce = Number.parseInt(v.nonce, 16); }
  }
  return params;
}

// Conflux omits the mix hash from the otherwise identical Raven and Ethereum submit layout.
/** @param {PoolConfig} pool @param {PoolJob} job @param {WorkerResult} v @param {string | number} jobId */
function headerSubmitParams(pool, job, v, jobId) {
  const headerHash = resultHeaderHash(v, job);
  if (!headerHash) { return null; }
  const params = [ pool.login, jobId, "0x" + v.nonce, "0x" + headerHash ];
  if (job.submit_mode === "conflux") { return params; }
  if (typeof v.mix_hash !== "string") { return null; }
  params.push("0x" + v.mix_hash);
  return params;
}

/** @type {Record<string, (pool: PoolConfig, job: PoolJob, v: WorkerResult, jobId: string | number) =>
 *   unknown[] | UnknownRecord | null>} */
const miningSubmitParams = {
  pearlhash: (_pool, job, v, jobId) => pearlhashSubmitParams(job, jobId, v),
  erg: ergSubmitParams,
  verthash: (pool, job, v, jobId) => [ pool.login, jobId, job.extranonce2, job.ntime, v.nonce ],
  echelon: nexaSubmitParams,
  zelhash: equihashSubmitParams,
  kaspa: (pool, _job, v, jobId) => [ pool.login, jobId, "0x" + v.nonce ],
  hoosat: (pool, _job, v, jobId) => typeof v.hash === "string" ? [ pool.login, jobId, "0x" + v.nonce, v.hash ] : null,
  xelis: (pool, _job, v, jobId) => [ loginWorker(pool).worker, jobId, v.nonce ],
  conflux: headerSubmitParams,
  raven: headerSubmitParams,
  eth: headerSubmitParams,
};

// Build the dialect-specific share submission payload; returns null for a malformed worker result.
/** @param {PoolConfig} pool @param {PoolJob} job @param {string | number} jobId @param {WorkerResult} v
 * @returns {UnknownRecord | null} */
function shareSubmitBody(pool, job, jobId, v) {
  const mode = job.submit_mode;
  const encoder = mode && ownValue(miningSubmitParams, mode);
  if (encoder) {
    const params = encoder(pool, job, v, jobId);
    return params ? { method: "mining.submit", params } : null;
  }
  if (mode === "ironfish") {
    return { id: 2, method: "mining.submit", body: { miningRequestId: jobId, randomness: v.nonce }};
  }
  if (mode === "cortex" || mode === "ethproxy") {
    const headerHash = resultHeaderHash(v, job);
    const proof = mode === "cortex" ? v.edges : v.mix_hash;
    if (!headerHash || typeof proof !== "string" ||
        !(mode === "cortex" ? proof.length === 42 * 8 : /^[0-9a-f]{64}$/i.test(proof))) { return null; }
    return {
      method: (mode === "cortex" ? "ctxc_" : "eth_") + "submitWork",
      params: [ "0x" + v.nonce, "0x" + headerHash, "0x" + proof ],
      worker: pool.worker || "mom",
    };
  }
  if (mode === "epic") {
    const nonce = typeof v.nonce === "string" && /^[0-9a-f]{16}$/i.test(v.nonce) ? Number.parseInt(v.nonce, 16) : -1;
    if (!isSafeIntegerAtLeast(nonce, 0) || typeof v.mix_hash !== "string" || !/^[0-9a-f]{64}$/i.test(v.mix_hash) ||
        !Number.isSafeInteger(job.height)) { return null; }
    return { method: "submit", params: { height: job.height, job_id: Number(jobId), nonce,
      pow: { ProgPow: [ ...Buffer.from(v.mix_hash, "hex") ]}}};
  }
  if (mode === "beam") {
    if (typeof v.nonce !== "string" || typeof v.solution !== "string" || !/^[0-9a-f]{208}$/i.test(v.solution) ||
        !/^[0-9a-f]{16}$/i.test(v.nonce)) { return null; }
    return { id: jobId, method: "solution", nonce: reverseHexBytes(v.nonce), output: v.solution };
  }
  const params = job.algo === "qpow" ? qpowSubmitParams(job, v) : loginSubmitParams(job, jobId, v);
  return params ? { method: "submit", params } : null;
}

module.exports = {
  ergSubmitParams,
  nexaSubmitParams,
  hexWithoutPrefix,
  isValidNonce,
  reverseHexBytes,
  loginWorker,
  equihashSubmitParams,
  qpowSubmitParams,
  shareSubmitBody,
};
