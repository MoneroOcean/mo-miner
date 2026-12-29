"use strict";

const { UINT64_MAX, checkPearlHashLimits, pearlhashTarget } = require("./helper/hash");
const { isObject } = require("./helper/validate");
const { algorithmRecord } = require("./miner/algorithms");

const zeroAllowedFields = new Set([ "dag_chunk", "table_chunk", "cache_block" ]);
// Allowed spellings and the corresponding worker setting. "auto" always leaves the environment alone.
/** @type {Partial<Record<keyof GpuTuning, Record<string, string>>>} */
const enumFields = {
  search_mode: { auto: "", scalar: "0", cooperative: "1" },
  layout: { auto: "", compact: "1", full: "0" },
  tile: { auto: "", "1x1": "1x1", "2x2": "2x2", "2x4": "2x4", "4x2": "4x2", "4x4": "4x4", "8x2": "8x2" },
};
const INT32_MAX = 0x7fffffff;

// Every tuning field, in the order formatDeviceEntry writes them.
const tuningFieldOrder = [
  "intensity", "seed_workgroup", "m", "slots", "workgroup",
  "seed_blocks", "dag_workgroup", "dag_chunk", "prehash_workgroup",
  "table_chunk", "search_mode", "n", "k", "rank", "cache_block", "tile",
  "compact_workgroup", "scatter_workgroup", "layout",
];
const tuningFieldPosition = new Map(tuningFieldOrder.map((field, index) => [ field, index ]));

/** @param {string} field @returns {field is keyof GpuTuning} */
function isTuningField(field) { return tuningFieldPosition.has(field); }

// Parse a tuning or PearlHash shape integer given as a number or as base-10 digits (device-list
// text) and check its range.
/** @param {unknown} value @param {string} label @param {number} minimum @param {number} maximum */
function parseInteger(value, label, minimum, maximum) {
  if (typeof value !== "number" && (typeof value !== "string" || !/^\d+$/.test(value))) {
    throw new Error(`${label} must be a base-10 integer`);
  }
  const number = Number(value);
  if (!Number.isSafeInteger(number) || number < minimum || number > maximum) {
    throw new Error(`${label} must be an integer between ${minimum} and ${maximum}`);
  }
  return number;
}

// Parse one integer tuning value and apply its field-specific allowed values.
/** @param {keyof GpuTuning} field @param {unknown} value @param {string} label */
function validateInteger(field, value, label) {
  const number = parseInteger(value, label, zeroAllowedFields.has(field) ? 0 : 1, 0xffffffff);
  if (field === "seed_workgroup" && ![ 64, 128, 256 ].includes(number)) {
    throw new Error(`${label} must be 64, 128, or 256`);
  }
  if (field === "seed_blocks" && ![ 4, 8, 16, 32 ].includes(number)) {
    throw new Error(`${label} must be 4, 8, 16, or 32`);
  }
  if (field === "slots" && number % 16 !== 0) { throw new Error(`${label} must be a multiple of 16`); }
  return number;
}

/**
 * Validate and normalize a complete PearlHash matrix shape.
 * @param {unknown} m
 * @param {unknown} n
 * @param {unknown} k
 * @param {unknown} rank
 * @param {string} [context]
 * @param {unknown} [certVersion]
 * @returns {{m: number, n: number, k: number, rank: number}}
 */
function validatePearlHashShape(m, n, k, rank, context = "PearlHash shape", certVersion = 3) {
  /** @param {unknown} value @param {string} field */
  const normalize = (value, field) => parseInteger(value, `${context}.${field}`, 1, INT32_MAX);
  const shape = { m: normalize(m, "m"), n: normalize(n, "n"), k: normalize(k, "k"), rank: normalize(rank, "rank") };
  checkPearlHashLimits(shape, context, certVersion);
  if (shape.m * shape.rank > INT32_MAX || shape.n * shape.rank > INT32_MAX || shape.m * shape.k > INT32_MAX) {
    throw new Error(`${context} exceeds the supported signed-index range`);
  }
  if ((shape.m / 16) * (shape.n / 16) > INT32_MAX) { throw new Error(`${context} exceeds the supported tile range`); }
  if (BigInt(shape.m) * BigInt(shape.n) * BigInt(shape.k) > UINT64_MAX) {
    throw new Error(`${context} exceeds the supported matrix-product range`);
  }
  return shape;
}

/**
 * Validate an untrusted tuning object and return its normalized form.
 * @param {string} algo
 * @param {unknown} tuning
 * @param {string} [context]
 * @returns {GpuTuning}
 */
function validateTuning(algo, tuning, context = "tuning") {
  if (!isObject(tuning)) { throw new Error(`${context} must be an object`); }
  const { tuning: allowed, fixedIntensity, workgroups } = algorithmRecord(algo);
  /** @type {GpuTuning} */
  const result = {};
  for (const [ field, value ] of Object.entries(tuning)) {
    if (!isTuningField(field) || (algo && (!allowed || !Object.hasOwn(allowed, field)))) {
      throw new Error(`${context}.${field} is not supported for ${algo}`);
    }
    const choices = enumFields[field];
    let normalized;
    if (!choices) {
      normalized = validateInteger(field, value, `${context}.${field}`);
    } else {
      normalized = typeof value === "string" ? value.toLowerCase() : "";
      if (!Object.hasOwn(choices, normalized)) {
        throw new Error(`${context}.${field} must be one of ${Object.keys(choices).join(", ")}`);
      }
    }
    Object.assign(result, { [field]: normalized });
  }
  if (fixedIntensity && result.intensity !== undefined && result.intensity !== 1) {
    throw new Error(`${context}.intensity must be 1 for ${algo}`);
  }
  /** @type {Array<[keyof GpuTuning, number[] | undefined]>} */
  const workgroupChoices = [
    [ "workgroup", workgroups ],
    [ "dag_workgroup", [ 32, 64, 128, 256, 512 ]],
    [ "prehash_workgroup", [ 32, 64, 128, 256 ]],
  ];
  for (const [ field, choices ] of workgroupChoices) {
    const value = result[field];
    if (choices && typeof value === "number" && !choices.includes(value)) {
      throw new Error(`${context}.${field} must be one of ${choices.join(", ")}`);
    }
  }
  /** @type {(keyof GpuTuning)[]} */
  const beamWorkgroupFields = [ "workgroup", "compact_workgroup", "scatter_workgroup" ];
  for (const field of beamWorkgroupFields) {
    const value = result[field];
    if (algo !== "beamhash3" || typeof value !== "number") { continue; }
    const maximum = field === "compact_workgroup" ? 512 : 1024;
    if (value < 16 || value > maximum || value % 16 !== 0) {
      throw new Error(`${context}.${field} must be a multiple of 16 between 16 and ${maximum}`);
    }
  }
  if (algo === "pearlhash") { checkPearlHashLimits(result, context); }
  return result;
}

// Parse the `name=value;...` list of a `*[...]` device suffix into validated tuning.
/** @param {string} algo @param {string | undefined} text @param {string} context */
function parseExpandedTuning(algo, text, context) {
  if (text === undefined) { return {}; }
  if (!text) { throw new Error(`${context} tuning list must not be empty`); }
  /** @type {Record<string, string>} */
  const raw = {};
  for (const part of text.split(";")) {
    const separator = part.indexOf("=");
    if (separator <= 0 || separator === part.length - 1) {
      throw new Error(`${context} tuning values must use name=value`);
    }
    const key = part.slice(0, separator).trim().toLowerCase();
    if (!/^[a-z][a-z0-9_]*$/.test(key) || key in raw) {
      throw new Error(`${context} has an invalid or duplicate tuning key: ${key}`);
    }
    raw[key] = part.slice(separator + 1).trim();
  }
  return validateTuning(algo, raw, context);
}

// Parse one `<dev>[*MAIN|*[name=value;...]][^P]` entry. MAIN sets the algorithm's primary tuning
// field (intensity for CPUs), so an entry without an algorithm only gets the shared checks.
/** @param {unknown} entry @param {string} [algo] @returns {DeviceEntry} */
function parseDeviceEntry(entry, algo = "") {
  if (typeof entry !== "string") { throw new Error("device entry must be a string"); }
  const text = entry.trim();
  const match = text.match(/^(cpu\d*|gpu\d+)(?:\*([1-9]\d*)|\*\[([^\]]*)\])?(?:\^([1-9]\d*))?$/i);
  if (!match || !match[1]) { throw new Error(`invalid device entry: ${entry}`); }
  const device = match[1].toLowerCase();
  const deviceIndex = Number((device.match(/\d+$/) || [ 0 ])[0]);
  if (!Number.isSafeInteger(deviceIndex) || deviceIndex > 1023) {
    throw new Error(`${device} index must be at most 1023`);
  }
  let tuning = parseExpandedTuning(algo, match[3], text);
  // `*N` and `*[...]` are alternatives in the pattern, so N is the entry's only tuning value. On a GPU it is
  // exactly `*[<main field>=N]`, with the same per-algorithm checks; on a CPU it is the batch size.
  if (match[2] && device.startsWith("gpu")) {
    tuning = validateTuning(algo, { [primaryTuningField(algo)]: match[2] }, text);
  } else if (match[2]) {
    const intensity = validateInteger("intensity", match[2], `${text}.intensity`);
    if (algorithmRecord(algo).fixedIntensity && intensity !== 1) {
      throw new Error(`${text}.intensity must be 1 for ${algo}`);
    }
    tuning = { intensity };
  }
  const processes = match[4] ? Number(match[4]) : 1;
  if (!Number.isSafeInteger(processes) || processes > 1024) {
    throw new Error(`${text} process count must be at most 1024`);
  }
  return { device, tuning, processes };
}

/** @param {unknown} dev @param {string} [algo] @returns {DeviceEntry[]} */
function parseDeviceList(dev, algo = "") {
  if (typeof dev !== "string" || !dev.trim()) { throw new Error("device list must be a string"); }
  return dev.split(",").map((entry) => parseDeviceEntry(entry, algo));
}

/** @param {string} algo @returns {keyof GpuTuning} */
function primaryTuningField(algo) { return algorithmRecord(algo).main || "intensity"; }

/** @param {string} dev @param {string} [algo] */
function isNativeCpuOnly(dev, algo = "") {
  return parseDeviceList(dev, algo).every((entry) => entry.device === "cpu");
}

/** @param {string} dev @param {string} algo */
function needsPrimaryTuning(dev, algo) {
  const field = primaryTuningField(algo);
  return parseDeviceList(dev, algo).some(
    (entry) => entry.device.startsWith("gpu") && entry.tuning[field] === undefined
  );
}

// Inverse of parseDeviceEntry with fields in a stable order; CPU intensity uses the `*N` form.
/** @param {DeviceEntry} entry */
function formatDeviceEntry(entry) {
  const isCpu = entry.device.startsWith("cpu");
  const fields = Object.entries(entry.tuning).filter(
    ([ key ]) => !(isCpu && key === "intensity")
  ).sort(([ left ], [ right ]) =>
    (tuningFieldPosition.get(left) ?? tuningFieldOrder.length) -
    (tuningFieldPosition.get(right) ?? tuningFieldOrder.length));
  const tuning = fields.length ? `*[${fields.map(([ key, value ]) => `${key}=${value}`).join(";")}]` : "";
  const processes = entry.processes > 1 ? `^${entry.processes}` : "";
  return nativeJobDevice(entry) + tuning + processes;
}

/** @param {DeviceEntry[]} entries */
function formatDeviceList(entries) { return entries.map(formatDeviceEntry).join(","); }

/** @param {DeviceEntry} entry */
function nativeJobDevice(entry) {
  if (!entry.device.startsWith("cpu")) { return entry.device; }
  const intensity = entry.tuning.intensity;
  return `${entry.device}${intensity ? `*${intensity}` : ""}`;
}

/** @param {DeviceEntry} entry @param {string} [algo] */
function nativeJobIntensity(entry, algo = "") {
  if (!entry.device.startsWith("gpu")) { return 0; }
  const value = entry.tuning[algo === "pearlhash" ? "m" : "intensity"];
  if (value === undefined) { return 1; }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error("GPU tuning intensity must be a finite number");
  }
  return value;
}

// Both the incoming envelope and the retuned worker must validate a shape in full once
// any dimension beyond the generic intensity is present. Some jobs also require it explicitly.
/** @param {{intensity?: unknown, pearlhash_n?: unknown, pearlhash_k?: unknown,
 * pearlhash_rank?: unknown, pearlhash_cert_version?: unknown}} job
 * @param {boolean} required @param {string} context */
function pearlJobShape(job, required, context) {
  const { intensity: m, pearlhash_n: n, pearlhash_k: k, pearlhash_rank: rank } = job;
  if (!required && n === undefined && k === undefined && rank === undefined) { return null; }
  if (m === undefined || n === undefined || k === undefined || rank === undefined) {
    throw new Error("PearlHash job shape is incomplete");
  }
  return validatePearlHashShape(m, n, k, rank, context, job.pearlhash_cert_version);
}

/** @param {MiningJob} job @param {ReturnType<typeof validatePearlHashShape>} shape */
function setPearlJobShape(job, shape) {
  job.intensity = shape.m;
  job.pearlhash_n = shape.n;
  job.pearlhash_k = shape.k;
  job.pearlhash_rank = shape.rank;
}

// Apply one worker's device entry to its copy of the job. For PearlHash the worker's own matrix
// shape is validated as a whole and the base target is rescaled to that shape.
/** @param {MiningJob} job @param {DeviceEntry} entry @param {string} [algo] */
function applyNativeJobTuning(job, entry, algo = "") {
  job.dev = nativeJobDevice(entry);
  if (algo !== "pearlhash") {
    job.intensity = nativeJobIntensity(entry, algo);
    return job;
  }
  // V3 tuning overrides the controller defaults. An explicit M alone selects a square matrix.
  // A V4 (FP8) job keeps the controller's shape.
  const tuning = job.pearlhash_cert_version === 4 ? {} : entry.tuning;
  job.intensity = tuning.m ?? job.intensity ?? nativeJobIntensity(entry, algo);
  const n = tuning.n ?? tuning.m;
  if (n !== undefined) { job.pearlhash_n = n; }
  if (tuning.k !== undefined) { job.pearlhash_k = tuning.k; }
  if (tuning.rank !== undefined) { job.pearlhash_rank = tuning.rank; }
  const shape = pearlJobShape(job, Boolean(job.pearlhash_base_target), "PearlHash job");
  if (!shape) { return job; }
  setPearlJobShape(job, shape);
  if (job.pearlhash_base_target) {
    // Retuning a worker's matrix must preserve the job's certificate scaling.
    job.target = pearlhashTarget(job.pearlhash_base_target, shape.k, shape.rank, job.pearlhash_cert_version);
  }
  return job;
}

// Translate validated tuning into the MOM_* environment variables the algorithm's kernels read.
/** @param {string} algo @param {unknown} tuning @returns {NodeJS.ProcessEnv} */
function tuningEnvironment(algo, tuning) {
  const normalized = validateTuning(algo, tuning, `${algo} tuning`);
  /** @type {NodeJS.ProcessEnv} */
  const env = {};
  for (const [ field, envNames ] of Object.entries(algorithmRecord(algo).tuning || {})) {
    if (!isTuningField(field)) { continue; }
    const value = normalized[field];
    if (value === undefined || value === "auto") { continue; }
    const setting = enumFields[field]?.[String(value)] ?? String(value);
    for (const envName of Array.isArray(envNames) ? envNames : [ envNames ]) {
      if (envName) { env[envName] = setting; }
    }
  }
  return env;
}

/** @param {DeviceEntry} entry @param {Partial<GpuTuning>} changes @returns {DeviceEntry} */
function tuningCandidate(entry, changes) {
  return { device: entry.device, processes: entry.processes, tuning: { ...entry.tuning, ...changes }};
}

/** @param {number} value @param {number} numerator @param {number} denominator @param {number} [alignment] */
function alignedScale(value, numerator, denominator, alignment = 256) {
  const scaled = Math.floor(value * numerator / denominator / alignment) * alignment;
  const maximum = Math.floor(0xffffffff / alignment) * alignment;
  return Math.min(maximum, Math.max(alignment, scaled));
}

// Return a deliberately bounded empirical-search set around the device heuristic. Variants change
// one launch dimension at a time: this keeps the optional first-run tuner useful without turning it
// into a combinatorial multi-hour search for every algorithm. Dataset-construction-only controls
// remain on their stability-oriented heuristics because steady-state hashrate cannot rank them.
/** @param {string} algo @param {DeviceEntry} entry @returns {DeviceEntry[]} */
function autotuneCandidates(algo, entry) {
  if (!entry.device.startsWith("gpu")) { return [ entry ]; }
  const base = entry.tuning;
  const candidates = [ tuningCandidate(entry, {}) ];
  /** @param {keyof GpuTuning} field @param {(number | string)[]} values */
  const add = (field, values) => {
    for (const value of values) {
      if (base[field] === value) { continue; }
      candidates.push(tuningCandidate(entry, { [field]: value }));
    }
  };
  const intensity = Number(base.intensity || 0);
  const { fixedIntensity, workgroups, tuneSearchMode } = algorithmRecord(algo);
  if (intensity && !fixedIntensity) {
    const cn = algo === "cn/gpu";
    const quarters = cn ? [ 2, 3 ] : [ 2, 3, 5 ];
    add("intensity", quarters.map((q) => alignedScale(intensity, q, 4, cn ? 8 : 256)));
  }
  if (workgroups) { add("workgroup", workgroups.filter((size) => size <= 256)); }
  if (algo === "c29") {
    add("seed_workgroup", [ 64, 128, 256 ]);
    add("seed_blocks", [ 8, 16, 32 ]);
  } else if (tuneSearchMode) {
    add("search_mode", [ "scalar", "cooperative" ]);
  } else if (algo === "pearlhash" && base.m) {
    // Smaller user shapes would scale below PearlHash's m >= 128 minimum; skip those variants.
    add("m", [ alignedScale(base.m, 1, 4, 64), alignedScale(base.m, 1, 2, 64) ].filter((m) => m >= 128));
  } else if (algo === "beamhash3" && base.workgroup) {
    const maximum = base.workgroup;
    add("workgroup", [ 384, 512, 640, 768, 1024 ].filter((value) => value <= maximum));
    add("scatter_workgroup", [ 64, 128, 256 ]);
  }
  const unique = new Map();
  for (const candidate of candidates) {
    candidate.tuning = validateTuning(algo, candidate.tuning, `${algo} auto-tune candidate`);
    unique.set(formatDeviceEntry(candidate), candidate);
  }
  return [ ...unique.values() ];
}

module.exports = {
  applyNativeJobTuning,
  autotuneCandidates,
  formatDeviceEntry,
  formatDeviceList,
  isNativeCpuOnly,
  needsPrimaryTuning,
  parseDeviceEntry,
  parseDeviceList,
  primaryTuningField,
  tuningEnvironment,
  validatePearlHashShape,
  pearlJobShape,
  setPearlJobShape,
  validateTuning,
};
