"use strict";

const { isPositiveNumber, isSafeIntegerAtLeast } = require("./validate");

// Keep proof admission and worker framing on the same raw-byte budget.
const MAX_PEARL_PROOF_BYTES = 8 * 1024 * 1024;
const MAX_PEARL_PROOF_BASE64 = Math.ceil(MAX_PEARL_PROOF_BYTES / 3) * 4;
const MAX_PROOF_EVENT_OVERHEAD = 64 * 1024;
const MAX_WORKER_ID_CHARS = 4096;
const MAX_JOB_TOKEN_CHARS = 256;
// A certificate-V4 PearlHash input is the 76-byte header followed by the 108-byte parent header that keys its B side.
const PEARLHASH_V4_INPUT_BYTES = 76 + 108;

// Opaque string fields that pool jobs and native worker jobs both carry.
const sharedJobStringFields = Object.freeze([
  "backend", "backend_request", "blob", "extra_nonce", "extranonce2", "header_hash", "id",
  "nicehash_mask", "ntime", "pearlhash_base_target", "pre_pow", "seed_hex", "seed_hash", "solution",
  "submit_mode", "target", "xn",
]);

const poolJobStrings = [ ...sharedJobStringFields, "blob_hex", "dev", "nbits" ];
const nativeJobStrings = [ ...sharedJobStringFields, "job_token" ];
// Allow a 64-KiB field encoded as hex. A pool's id becomes the worker ID echoed in each result.
const MAX_POOL_JOB_STRING_CHARS = 128 * 1024;

// An oversized native unsigned key would leave the job unmined while the pool stays connected.
const nativeUnsignedMinimums = {
  height: 0, nonceoffset: 0, thread_id: 0, intensity: 1, noncebytes: 1,
  pearlhash_k: 1, pearlhash_n: 1, pearlhash_rank: 1, proofsize: 1, thread_num: 1,
};
const jobIntegerMinimums = Object.entries({ ...nativeUnsignedMinimums, extra_nonce2_size: 0, nonce1_len: 0 });

// Shared optional fields. The caller checks required fields and algorithm-specific constraints.
/** @param {Record<string, unknown>} job @param {"pool" | "native"} source */
function hasValidJobFields(job, source) {
  for (const field of source === "pool" ? poolJobStrings : nativeJobStrings) {
    const value = job[field];
    if (value === undefined) { continue; }
    if (typeof value !== "string") { return false; }
    if (source === "pool" && value.length > (field === "id" ? MAX_WORKER_ID_CHARS : MAX_POOL_JOB_STRING_CHARS)) {
      return false;
    }
  }
  for (const [ field, minimum ] of jobIntegerMinimums) {
    const value = job[field];
    if (value !== undefined && (!isSafeIntegerAtLeast(value, minimum) ||
        (Object.hasOwn(nativeUnsignedMinimums, field) && value > 0xffffffff))) { return false; }
  }
  if (job["nonce"] !== undefined && !isJobNonce(job["nonce"])) { return false; }
  const difficulty = job["difficulty"];
  const certVersion = job["pearlhash_cert_version"];
  return (difficulty === undefined || isPositiveNumber(difficulty)) &&
    (certVersion === undefined || certVersion === 3 || certVersion === 4);
}

// Pool, worker, and native job identifiers are opaque strings or safe integers.
/** @param {unknown} value @returns {value is string | number} */
function isIdentifier(value) {
  return typeof value === "string" || (typeof value === "number" && Number.isSafeInteger(value));
}

// A pool job ID as received from the wire: non-empty and bounded when it is a string.
/** @param {unknown} value @returns {value is string | number} */
function isJobId(value) {
  return typeof value === "string" ? value.length > 0 && value.length <= 256 : isIdentifier(value);
}

// A nonce or nonce mask in the 1..8-byte hexadecimal form workers report.
/** @param {unknown} value @returns {value is string} */
function isNonceHex(value) { return typeof value === "string" && /^[0-9a-f]{1,16}$/i.test(value); }

// A share target as the native core parses it: 1..32 whole bytes of hex, optionally 0x-prefixed.
// An odd digit count is invalid because a compact little-endian target cannot be padded.
/** @param {unknown} value @returns {value is string} */
function isTargetHex(value) { return typeof value === "string" && /^(?:0x)?(?:[0-9a-f]{2}){1,32}$/i.test(value); }

// The controller's per-job token (a counter string) that workers echo with every result.
/** @param {unknown} value @returns {value is string} */
function isJobToken(value) {
  return typeof value === "string" && value.length > 0 && value.length <= MAX_JOB_TOKEN_CHARS;
}

// The controller rejects zero targets before dispatch. IPC also accepts historical
// zero-target fixtures, but always requires the full set of live routing fields.
/** @param {MiningJob} job */
function invalidLiveField(job, requireNonzero = false) {
  if (!isTargetHex(job.target) || (requireNonzero && !/[1-9a-f]/i.test(job.target))) { return "target"; }
  if (!isJobToken(job.job_token)) { return "job token"; }
  for (const key of /** @type {const} */ ([ "job_id", "pool_id", "worker_id" ])) {
    if (!isIdentifier(job[key])) { return key; }
  }
  return null;
}

// Jobs may also carry a resumable nonce as a non-negative safe integer.
/** @param {unknown} value @returns {value is string | number} */
function isJobNonce(value) { return isNonceHex(value) || isSafeIntegerAtLeast(value, 0); }

module.exports = {
  MAX_PEARL_PROOF_BYTES, MAX_PEARL_PROOF_BASE64, MAX_PROOF_EVENT_OVERHEAD, MAX_WORKER_ID_CHARS,
  PEARLHASH_V4_INPUT_BYTES, hasValidJobFields, isIdentifier, isJobId, isJobToken, isNonceHex,
  isJobNonce, isTargetHex, invalidLiveField,
};
