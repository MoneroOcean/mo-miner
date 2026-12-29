"use strict";

// Decimal unit prefixes, largest first: hash counts go up to EH, hash rates up to PH/s.
const hashCountUnits = [ "E", "P", "T", "G", "M", "K" ]
  .map((prefix, index) => ({ value: 1000n ** BigInt(6 - index), suffix: prefix + "H" }));
const hashrateUnits = hashCountUnits.slice(1).map(({ value, suffix }) => ({
  value: Number(value), suffix: suffix + "/s",
}));

/** @param {string | number} hashrate */
module.exports.formatHashrate = function(hashrate) {
  const rate = Number.parseFloat(String(hashrate));
  if (!Number.isFinite(rate)) { return String(hashrate); }
  for (const unit of hashrateUnits) {
    if (Math.abs(rate) >= unit.value) { return (rate / unit.value).toFixed(2) + " " + unit.suffix; }
  }
  return rate.toFixed(2) + " H/s";
};

/** @param {bigint} count @param {{value: bigint, suffix: string}} unit */
function formatHashCountValue(count, unit) {
  const scaled = (count * 100n + unit.value / 2n) / unit.value;
  const whole = scaled / 100n;
  const fraction = scaled % 100n;
  return whole.toString() + "." + fraction.toString().padStart(2, "0") + " " + unit.suffix;
}

/** @param {bigint | number | string} hashes */
module.exports.formatHashCount = function(hashes) {
  const text = typeof hashes === "string" ? hashes.trim() : "";
  let count = typeof hashes === "bigint" ? hashes
    : /^[+-]?\d+$/.test(text) ? BigInt(text) : BigInt(Math.round(Number(hashes) || 0));
  if (count < 0n) { count = 0n; } // counts are unsigned; clamp negatives to zero
  for (const unit of hashCountUnits) {
    if (count >= unit.value) { return formatHashCountValue(count, unit); }
  }
  return count.toString() + " H";
};

// pack opt.default_msrs so it can be more easily passed into the compute core
/** @param {Record<string, MsrSetting>} msrs @returns {Record<string, string>} */
module.exports.pack_msr = function(msrs) {
  return Object.fromEntries(Object.entries(msrs).map(([ key, { value, mask }]) =>
    [ "msr:" + key, value + "," + mask ]));
};

/** @param {Record<string, string>} msrs @returns {Record<string, MsrSetting>} */
module.exports.unpack_msr = function(msrs) {
  /** @type {Record<string, MsrSetting>} */
  const unpacked = {};
  for (const [ key, val ] of Object.entries(msrs)) {
    if (!key.startsWith("msr:0x")) { continue; }
    const parts = val.split(",");
    const [ value, mask ] = parts;
    if (parts.length !== 2 || value === undefined || mask === undefined) { continue; }
    unpacked[key.substring(4)] = { value, mask };
  }
  return unpacked;
};

/** @param {unknown} target @param {number} maxLength */
function targetHex(target, maxLength) {
  const hex = typeof target === "string" ? target.replace(/^0x/i, "") : "";
  if (!hex || hex.length > maxLength || /[^0-9a-f]/i.test(hex)) { throw new Error("Invalid target"); }
  return hex;
}

const UINT64_MAX = (1n << 64n) - 1n;
const UINT256_MAX = (1n << 256n) - 1n;
module.exports.UINT64_MAX = UINT64_MAX;
module.exports.UINT256_MAX = UINT256_MAX;

/** Reverse the byte order of an even-length hexadecimal string, preserving digit case.
 * @param {string} hex @returns {string} */
function reverseHex(hex) {
  let reversed = "";
  for (let i = hex.length - 2; i >= 0; i -= 2) { reversed += hex.slice(i, i + 2); }
  return reversed;
}
module.exports.reverseHex = reverseHex;

/** Build a big-endian nicehash mask with `prefixBytes` fixed (0xff) leading bytes.
 * @param {number} prefixBytes @param {number} totalBytes @returns {string} */
module.exports.nonceMaskHex = function(prefixBytes, totalBytes) {
  const fixed = Math.max(0, Math.min(prefixBytes, totalBytes));
  return "ff".repeat(fixed) + "00".repeat(totalBytes - fixed);
};

// Difficulty of a CryptoNote-style compact target: up to 8 little-endian bytes, where the
// common 4-byte form carries only the high half of the 64-bit boundary.
/** @param {unknown} target */
module.exports.target2diff = function(target) {
  let hex = targetHex(target, 16);
  if (hex.length % 2 !== 0) { throw new Error("Invalid target"); }
  if (hex.length === 8) { hex = "00000000" + hex; }
  // Reverse the little-endian bytes into big-endian hex for BigInt.
  const div = BigInt("0x" + reverseHex(hex));
  if (div === 0n) { return 0; }
  return UINT64_MAX / div;
};

/** @param {unknown} target */
module.exports.kawpowTarget2diff = function(target) {
  const hex = targetHex(target, 64);
  const div = BigInt("0x" + hex.slice(0, 16).padEnd(16, "0"));
  if (div === 0n) { return 0; }
  return UINT64_MAX / div;
};

const ETH_STRATUM_DIFF1_TARGET = BigInt("0x00000000ffff0000000000000000000000000000000000000000000000000000");

// Parse a decimal number or string (with optional exponent) exactly as [numerator, denominator].
/** @param {unknown} value @returns {[bigint, bigint]} */
function decimalToRatio(value) {
  if (typeof value !== "string" && typeof value !== "number" && typeof value !== "bigint") {
    throw new Error("Invalid decimal value");
  }
  if (typeof value === "number" && !Number.isFinite(value)) { throw new Error("Invalid decimal value"); }
  const raw = String(value);
  if (raw.length > 4096) { throw new Error("Decimal value is too large"); }
  const text = raw.trim().toLowerCase();
  const m = text.match(/^([+-])?(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:e([+-]?\d+))?$/);
  if (!m) { throw new Error("Invalid decimal value"); }
  const fraction = m[3] ?? m[4] ?? "";
  const digits = ((m[2] || "0") + fraction).replace(/^0+/, "") || "0";
  const exp = BigInt(m[5] || "0");
  // Targets/difficulties are 256-bit (< ~78 decimal digits); bound every decimal component before
  // exponentiation so hostile pool input cannot synchronously exhaust the event loop or memory.
  if (exp > 1000n || exp < -1000n || digits.length > 1000 || fraction.length > 1000) {
    throw new Error("Decimal value is too large");
  }
  const scale = BigInt(fraction.length);
  let numerator = BigInt(digits);
  let denominator = 10n ** scale;
  if (exp > 0n) { numerator *= 10n ** exp; } else if (exp < 0n) { denominator *= 10n ** (-exp); }
  if (m[1] === "-") { numerator = -numerator; }
  return [ numerator, denominator ];
}

// clamp a 256-bit target to UINT256_MAX and render as 64 lowercase hex chars
/** @param {bigint} target */
function target256ToHex(target) { return (target > UINT256_MAX ? UINT256_MAX : target).toString(16).padStart(64, "0"); }

// parse a (possibly 0x-prefixed, short) 256-bit target hex string into a BigInt
/** @param {unknown} target */
function parseTarget256(target) {
  const hex = targetHex(target, 64);
  return BigInt("0x" + hex.padStart(64, "0"));
}

/** @param {unknown} diff @param {bigint} [multiplier=1n] */
module.exports.ethDiff2Target = function(diff, multiplier = 1n) {
  if (typeof multiplier !== "bigint" || multiplier <= 0n) {
    throw new Error("Eth difficulty multiplier must be a positive bigint");
  }
  const [ numerator, denominator ] = decimalToRatio(diff);
  if (numerator <= 0n) { return "0".repeat(64); }
  return target256ToHex((ETH_STRATUM_DIFF1_TARGET * multiplier * denominator) / numerator);
};

/** @param {unknown} diff @param {bigint} [base=UINT256_MAX] */
module.exports.fullDiff2Target = function(diff, base = UINT256_MAX) {
  if (typeof base !== "bigint" || base <= 0n) { throw new Error("Full difficulty base must be a positive bigint"); }
  const [ numerator, denominator ] = decimalToRatio(diff);
  if (numerator <= 0n) { return target256ToHex(UINT256_MAX); }
  return target256ToHex((base * denominator) / numerator);
};

/** @param {unknown} target */
module.exports.target256ToWork = function(target) {
  const div = parseTarget256(target);
  if (div === 0n) { return 0n; }
  return UINT256_MAX / div;
};

const PEARLHASH_MAX_DIMENSION = 1 << 24;
const PEARLHASH_MAX_K = 1 << 16;
const PEARLHASH_MAX_RANK = 1024;

// Certificate V4 (FP8) has no low-rank factor: MoM fixes the lottery tile at 16x16 and its persistent
// search covers blocks of 256 A rows by 192 B rows, so m and n are whole blocks; the native contract fixes
// rank at 32. The depth is a multiple of 1024 (the protocol admits 32 | k; MoM keeps whole Merkle chunks per row).
// The one copy of the PearlHash m/n/k/rank limits, shared by target scaling here and by GPU tuning
// and job shapes in gpu-tuning.js. Absent fields (and the K/rank relation when either is absent)
// are skipped so partial tuning can be checked; complete shapes pass all four. The rank >= 128
// floor is also what certificate v3's rank-128 target normalization relies on.
/** @param {{m?: number, n?: number, k?: number, rank?: number}} shape @param {string} context
 * @param {unknown} [certVersion] */
function checkPearlHashLimits(shape, context, certVersion = 3) {
  const v4 = certVersion === 4;
  if (!v4 && certVersion !== 3) { throw new Error("Unsupported PearlHash certificate version"); }
  const { k, rank } = shape;
  // Rank first for V4 to distinguish a V3 shape sent to a V4 job.
  if (v4 && rank !== undefined && rank !== 32) { throw new Error(`${context}.rank must be 32 for V4`); }
  /** @type {Array<["m" | "n", number]>} */
  const blocks = v4 ? [[ "m", 256 ], [ "n", 192 ]] : [[ "m", 32 ], [ "n", 32 ]];
  for (const [ field, block ] of blocks) {
    const value = shape[field];
    if (value !== undefined && (!Number.isSafeInteger(value) || value < (v4 ? block : 128) ||
        value > PEARLHASH_MAX_DIMENSION || value % block !== 0)) {
      const range = v4 ? `up to ${PEARLHASH_MAX_DIMENSION} for V4` : `between 128 and ${PEARLHASH_MAX_DIMENSION}`;
      throw new Error(`${context}.${field} must be a multiple of ${block} ${range}`);
    }
  }
  const step = v4 ? 1024 : 64;
  if (k !== undefined && (!Number.isSafeInteger(k) || k < 1024 || k > PEARLHASH_MAX_K || k % step !== 0)) {
    throw new Error(`${context}.k must be a multiple of ${step} between 1024 and ${PEARLHASH_MAX_K}` + (v4 ? " for V4" : ""));
  }
  if (v4) { return; }
  if (rank !== undefined && (!Number.isSafeInteger(rank) ||
      rank < 128 || rank > PEARLHASH_MAX_RANK || (rank & (rank - 1)) !== 0)) {
    throw new Error(`${context}.rank must be a power of two between 128 and ${PEARLHASH_MAX_RANK}`);
  }
  if (k !== undefined && rank !== undefined && (k < 16 * rank || k > 4 * rank * rank)) {
    throw new Error(`${context}.k must be between 16*rank and 4*rank^2`);
  }
}
module.exports.checkPearlHashLimits = checkPearlHashLimits;

// The jackpot threshold per base-target unit: V3 normalizes to rank 128, so the miner reports
// rank-128-equivalent GEMM MACs; V4 credits every 16x16 tile of depth k with its 16*16*k MACs.
/** @param {number} k @param {number} rank @param {unknown} [certVersion] */
function pearlhashScale(k, rank, certVersion = 3) {
  if (k === undefined || rank === undefined) { throw new Error("PearlHash K/rank is missing"); }
  checkPearlHashLimits({ k, rank }, "PearlHash", certVersion);
  if (certVersion === 4) { return 16n * 16n * BigInt(k); }
  return 16n * 16n * BigInt((k - (k % rank)) / rank * 128);
}

/** @param {unknown} baseTarget @param {number} k @param {number} rank
 * @param {unknown} [certVersion] */
module.exports.pearlhashTarget = function(baseTarget, k, rank, certVersion = 3) {
  if (certVersion !== 3 && certVersion !== 4) { throw new Error("Unsupported PearlHash certificate version"); }
  const base = parseTarget256(baseTarget);
  return target256ToHex(base * pearlhashScale(k, rank, certVersion));
};

/** @param {unknown} target @param {number} k @param {number} rank @param {unknown} [certVersion] */
module.exports.pearlhashTargetWork = function(target, k, rank, certVersion = 3) {
  return module.exports.target256ToWork(target) * pearlhashScale(k, rank, certVersion);
};

// Bitcoin compact ("nBits") targets: an exponent byte and a 24-bit mantissa whose top bit is a
// sign. Negative, zero and over-256-bit values are invalid share targets.
/** @param {unknown} bits @returns {bigint} */
module.exports.compactToTarget256 = function(bits) {
  const hex = typeof bits === "string" ? bits.replace(/^0x/i, "") : "";
  if (!/^[0-9a-f]{8}$/i.test(hex)) { throw new Error("Invalid compact target"); }
  const word = Number.parseInt(hex, 16);
  const exponent = word >>> 24, mantissa = BigInt(word & 0x7fffff);
  const target = exponent <= 3 ? mantissa >> BigInt(8 * (3 - exponent)) : mantissa << BigInt(8 * (exponent - 3));
  if ((word & 0x800000) !== 0 || target === 0n || target > UINT256_MAX) { throw new Error("Invalid compact target"); }
  return target;
};

// Round a 256-bit target down to compact precision, as a verifier that compacts it to nBits does.
/** @param {bigint} target @returns {bigint} */
module.exports.target256CompactFloor = function(target) {
  // The mantissa keeps three bytes, or two when the top one would set the sign bit.
  let size = Math.ceil(target.toString(16).length / 2);
  if ((target >> BigInt(8 * (size - 1))) >= 0x80n) { ++size; }
  const shift = BigInt(8 * Math.max(0, size - 3));
  return (target >> shift) << shift;
};

// Inverse of target2diff: diff -> little-endian compact target hex, shortened to the 4-byte form
// when the boundary's low four bytes are zero.
/** @param {string | number | bigint} diff */
module.exports.diff2target = function(diff) {
  const d = BigInt(diff);
  if (d <= 0n) { return "0000000000000000"; }
  const hexLE = reverseHex((UINT64_MAX / d).toString(16).padStart(16, "0"));
  return hexLE.startsWith("00000000") ? hexLE.slice(8) : hexLE;
};

/** @param {string} hex */
module.exports.edge_hex2arr = function(hex) {
  if (!/^(?:[0-9a-f]{8})+$/i.test(hex)) { throw new Error("Invalid edge proof"); }
  const pow = [];
  for (let i = 0; i < hex.length; i += 8) { pow.push(Number.parseInt(hex.slice(i, i + 8), 16)); }
  return pow;
};

// Keccak-256 (the pre-standard padding Ethereum and Epic use), for the few headers a pool sends per minute.
const KECCAK_ROTATIONS = [ 0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14 ]
  .map(BigInt);
const KECCAK_ROUND_CONSTANTS = (() => {
  /** @type {bigint[]} */
  const constants = [];
  for (let round = 0, lfsr = 1; round < 24; ++round) {
    let constant = 0n;
    for (let j = 0; j < 7; ++j) {
      lfsr = ((lfsr << 1) ^ ((lfsr >> 7) * 0x71)) & 0xff;
      if (lfsr & 2) { constant ^= 1n << BigInt((1 << j) - 1); }
    }
    constants.push(constant);
  }
  return constants;
})();

/** @param {bigint} value @param {bigint} bits */
const rotl64 = (value, bits) => (value << bits) | (value >> ((64n - bits) % 64n));

// BigUint64Array stores every lane modulo 2^64. Reads are cast: the indices are in range by construction.
/** @param {BigUint64Array} lanes @param {number} i */
const lane = (lanes, i) => /** @type {bigint} */ (lanes[i]);

/** @param {BigUint64Array} s */
function keccakF1600(s) {
  const c = new BigUint64Array(5), b = new BigUint64Array(25);
  for (const constant of KECCAK_ROUND_CONSTANTS) {
    for (let x = 0; x < 5; ++x) { c[x] = lane(s, x) ^ lane(s, x + 5) ^ lane(s, x + 10) ^ lane(s, x + 15) ^ lane(s, x + 20); }
    for (let i = 0; i < 25; ++i) { s[i] = lane(s, i) ^ lane(c, (i + 4) % 5) ^ rotl64(lane(c, (i + 1) % 5), 1n); }
    for (let x = 0; x < 5; ++x) {
      for (let y = 0; y < 5; ++y) {
        b[y + 5 * ((2 * x + 3 * y) % 5)] = rotl64(lane(s, x + 5 * y), /** @type {bigint} */ (KECCAK_ROTATIONS[x + 5 * y]));
      }
    }
    for (let i = 0; i < 25; ++i) {
      const row = i - (i % 5);
      s[i] = lane(b, i) ^ (~lane(b, row + ((i + 1) % 5)) & lane(b, row + ((i + 2) % 5)));
    }
    s[0] = lane(s, 0) ^ constant;
  }
}

/** @param {Uint8Array} bytes @returns {string} the digest as 64 hex digits */
module.exports.keccak256 = function(bytes) {
  const rate = 136;
  const padded = Buffer.alloc((Math.floor(bytes.length / rate) + 1) * rate);
  padded.set(bytes);
  padded.writeUInt8(0x01, bytes.length);
  padded.writeUInt8(padded.readUInt8(padded.length - 1) | 0x80, padded.length - 1);
  const s = new BigUint64Array(25);
  for (let offset = 0; offset < padded.length; offset += rate) {
    for (let i = 0; i < rate / 8; ++i) { s[i] = lane(s, i) ^ padded.readBigUInt64LE(offset + 8 * i); }
    keccakF1600(s);
  }
  const digest = Buffer.alloc(32);
  for (let i = 0; i < 4; ++i) { digest.writeBigUInt64LE(lane(s, i), 8 * i); }
  return digest.toString("hex");
};
