// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

"use strict";

const fs = require("node:fs");
const path = require("node:path");
const h = require("./helper.js");
const compilerPolicy = require("./compiler-policy.js");
const gpuTuning = require("./gpu-tuning.js");
const { normalizeAlgoName, POOL_PROTOCOL_BY_ALGO } = require("./miner/algorithms");
const { normalizeFingerprint: normalizeTlsFingerprint } = require("./pool/tls");
const { errorMessage, isObject, isReservedKey, isSafeIntegerAtLeast } = require("./helper/validate");

const VERSION = require("./package.json").version;
const momMultiAlgoProxyHost = "mom.moneroocean.stream";
const gulfPoolHost = "gulf.moneroocean.stream";

/** @param {unknown} url */
function normalizedPoolHost(url) {
  return typeof url === "string" ? url.toLowerCase().replace(/\.$/, "") : "";
}

/** A field is [ default, help ]; an undefined default marks a field that must be given.
 * @typedef {[unknown, string]} Field */
/** One command-line option. `fields`: a JSON object, or one --<name>.<field> at a time. `add` and `new`: the entry
 * template of the <name>s array (--add.<name>) or map (--new.<name>.<key>), checked by `validate`. Otherwise one value:
 * an integer from 0 to `max`, or a string.
 * @typedef {{help: string, fields?: Record<string, Field>, add?: Record<string, Field>, new?: Record<string, Field>,
 *   validate?: (arg: string, parsed: UnknownRecord, value: UnknownRecord, mapKey: string) => UnknownRecord,
 *   default?: unknown, max?: number}} Option */

module.exports.agent_str = "mom v" + VERSION;
const releaseCommandNames = new Set([ "mom", "mom.exe" ]);

// Pool fields with their defaults and help. Public keys are pool options (undefined marks a
// required one); "_" keys are per-connection runtime state that set_internal_opts resets.
/** @type {Record<string, Field>} */
const poolTemplate = {
  url:                [ undefined, "pool DNS or IP address" ],
  port:               [ undefined, "pool port" ],
  is_tls:             [ false, "is pool port is encrypted using TLS/SSL" ],
  protocol:           [ null, "pool protocol override (normally inferred from the algorithm)" ],
  tls_verify:         [ false, "verify pool TLS/SSL certificate" ],
  tls_fingerprint:    [ "", "pin TLS leaf certificate SHA-256 (64 hex digits, optional colons)" ],
  is_nicehash:        [ false, "nicehash nonce mining mode support; nicehash hosts default to true" ],
  is_keepalive:       [ true, "sends keepalive messages to the pool to avoid disconnect" ],
  use_subscribe:      [ true, "use the algorithm's normal pool handshake; false forces XMR login with pushed jobs" +
    ` (defaults to false for ${gulfPoolHost})` ],
  worker:             [ "", "PearlHash/XELIS worker name (mining.authorize); overrides a login's .worker suffix" ],
  pearlhash_target_format: [ "base", "PearlHash subscribe target: base (scaled) or jackpot (final)" ],
  login:              [ undefined, "pool login data" ],
  pass:               [ "", "pool password" ],
  _socket:            [ null, "network socket object" ],
  _keepalive:         [ null, "keepalive timer object" ],
  _pending_subscribe: [ false, "subscribe request is waiting for response" ],
  _pending_authorize: [ false, "authorize request is waiting for response" ],
  _pending_submit_count: [ 0, "share submissions waiting for responses" ],
  _logged_in:         [ false, "pool login completed" ],
  _last_connect_time: [ 0, "last connect time for throttling purposes" ],
  _last_job:          [ null, "last job object" ],
  _job_state:         [{}, "negotiated job controls" ],
  _good_shares:       [ 0, "number of accepted shares" ],
  _bad_shares:        [ 0, "number of invalid shares" ],
};

// Gulf and the MoM donation proxy use JSON login for pushed jobs. NiceHash assigns the nonce's high byte.
// Positional, --add.pool and config-file pools share these defaults. Explicit pool fields take precedence.
/** @param {unknown} url */
function hostPoolDefaults(url) {
  const host = normalizedPoolHost(url);
  return {
    is_nicehash: host.includes("nicehash"),
    use_subscribe: host !== momMultiAlgoProxyHost && host !== gulfPoolHost,
  };
}

/** @param {MinerOptions} opt @param {number} id */
function isDonationProxy(opt, id) { return normalizedPoolHost(opt.pools[id]?.url) === momMultiAlgoProxyHost; }

// Setting donate to null leaves the proxy in saved pools. Only an explicit primary may reconnect to it on failover.
/** @param {MinerOptions} opt @param {number} id */
module.exports.canFailOverTo = function(opt, id) {
  return id !== opt.pool_ids.donate && (id === opt.pool_ids.primary || !isDonationProxy(opt, id));
};

/** @param {MinerOptions} opt */
module.exports.primary_pool_warning = function(opt) {
  const id = opt.pool_ids.primary;
  if (id === null || !isDonationProxy(opt, id)) { return null; }
  return `WARNING: ${momMultiAlgoProxyHost} is the donation proxy and credits the donation wallet. ` +
    `For personal payouts, use ${gulfPoolHost} as your primary pool (pool_ids.primary in config.json).`;
};

// A pool with every field at its template default, fresh runtime state, and the host defaults.
/**
 * @param {string} url
 * @param {number} port
 * @param {boolean} is_tls
 * @param {string} login
 * @param {string} pass
 * @returns {PoolConfig}
 */
module.exports.pool_create = function(url, port, is_tls, login, pass) {
  const pool = { ...fieldDefaults(poolTemplate), url, port, is_tls, login, pass, ...hostPoolDefaults(url) };
  return /** @type {PoolConfig} */ (/** @type {unknown} */ (pool));
};

// The MO donation endpoint: the multi-algo MoM proxy, which the host defaults put on the XMR `login` dialect. mom.js
// re-applies it before mining, so this is also what a config's donation pool is reset to.
/** @returns {PoolConfig} */
module.exports.donation_pool_create = function() {
  return module.exports.pool_create(momMultiAlgoProxyHost, 20001, true, "user", "mom");
};

const dev_help = 'device config "[<dev>[*MAIN|*[name=value;...]][^P],]+", dev = ' +
                 "{cpu, gpu<N>, cpu<N>}, N = device number, MAIN = algorithm primary tuning value, " +
                 "P = number of parallel processes";

/** @type {Record<string, Field>} */
const jobFields = {
  algo:         [ null,  'algo name of the job (only used with "mine" directive)' ],
  dev:          [ "cpu", dev_help + "; in mine auto mode, restrict switching to these devices" ],
  blob_hex: [ "0305A0DBD6BF05CF16E503F3A66F78007CBF34144332ECBFC22ED95C8700383B309ACE1923A0964B"
            + "00000008BA939A62724C0D7581FCE5761E9D8A0E6A1C3F924FDD8493D1115649C05EB601",
  "hexadecimal string of input blob" ],
  seed_hex: [ "3132333435363738393031323334353637383930313233343536373839303132",
    "hexadecimal string of seed hash blob (used for rx algos)" ],
  height:   [ 0, "Block height used by some algos" ],
  backend:  [ "auto", "GPU implementation (see GPU-CONFIG.md backend table)" ],
  pearlhash_cert_version: [ undefined, "PearlHash certificate version (3 or 4)" ],
};
/** @type {Record<string, Field>} */
const poolTimeFields = {
  stats:             [ 10*60,  "time to show pool mining stats" ],
  connect_throttle:  [ 60,     "time between pool connection attempts" ],
  primary_reconnect: [ 90,     "time to try to use primary pool if currently on backup pool" ],
  first_job_wait:    [ 15,     "consider pool bad if no first job after connection" ],
  close_wait:        [ 10,     "keep pool socket to submit delayed jobs" ],
  donate_interval:   [ 100*60, "time before donation pool is activated" ],
  donate_length:     [ 1*60,   "donation pool work time" ],
  keepalive:         [ 5*60,   "interval to send keepalive messages" ],
};

// Every command-line option, in help order. The config file's pool_ids has no command-line form.
/** @type {Record<string, Option>} */
module.exports.opt_help = {
  job: { help: "JSON string of the default job params (mostly used in test/bench mode)", fields: jobFields },
  pool_time: { help: "JSON string of pool related timings (in seconds)", fields: poolTimeFields },
  pool: { help: "add backup pool, defined by the following keys:", add: poolTemplate, validate: validatePoolOption },
  default_msr: {
    help: "stores default MSR register values to restore them without reboot, " +
          "keys should be hex strings with 0x prefix",
    new: {
      value:  [ undefined, "MSR register value in hex string with 0x prefix format" ],
      mask:   [ "0xFFFFFFFFFFFFFFFF", "MSR register mask in hex string with 0x prefix format" ],
    },
    validate: validateDefaultMsrOption,
  },
  algo_param: {
    help: "new algo params, defined by the following keys:",
    new: {
      dev:      [ "cpu", dev_help ],
      perf:     [ null, "local algo hashrate (pool protocol normalization is automatic)" ],
      backend:  [ "auto", "GPU implementation (see GPU-CONFIG.md backend table)" ],
      tuning:   [{}, "partial algorithm-specific GPU tuning object; omitted fields use auto heuristics" ],
    },
    validate: validateAlgoParamOption,
  },
  log_level: { help: "log level: 0=minimal, 1=verbose, 2=network debug, 3=compute core debug", default: 0, max: 3 },
  bench_algo_params: { help: "benchmark algo params before mining: 0=skip, 1=active MoneroOcean coin algos plus rx/2 and pearlhash, 2=all supported algos", default: 1, max: 2 },
  gpu_tune: { help: "one-shot empirical tuning before missing GPU benchmarks: 0=off, 1=bounded search (slow)", default: 0, max: 1 },
  save_config: { help: "file name to save config in JSON format (only for mine directive)", default: "" },
};

// Plain object from this process or a VM realm (excludes arrays, class instances, and null).
/** @param {unknown} value @returns {value is UnknownRecord} */
function isPlainObject(value) {
  if (!isObject(value)) { return false; }
  const prototype = Object.getPrototypeOf(value);
  return prototype === null || Object.getPrototypeOf(prototype) === null;
}

const jobStringFields = new Set([ "blob_hex", "seed_hex", "target", "nicehash_mask" ]);
const jobIntegerFields = new Set([ "height", "noncebytes", "nonceoffset", "proofsize" ]);
const jobJsonFields = new Set([
  "algo", "dev", "backend", "nonce", "pearlhash_cert_version", ...jobStringFields, ...jobIntegerFields,
]);
const poolBooleanFields = [ "is_tls", "tls_verify", "is_nicehash", "is_keepalive", "use_subscribe" ];
const poolRuntimeFields = new Set(Object.keys(poolTemplate).filter((key) => key.startsWith("_")).map((key) => key.slice(1)));
const poolProtocols = new Set([ "login", ...POOL_PROTOCOL_BY_ALGO.values() ]);
const maxTimerSeconds = 0x7fffffff / 1000;

/** @param {unknown} val @returns {unknown} */
function cloneDefault(val) {
  if (Array.isArray(val)) { return val.map(cloneDefault); }
  if (!isPlainObject(val)) { return val; }
  return Object.fromEntries(Object.entries(val).map(([ key, value ]) => [ key, cloneDefault(value) ]));
}

/** @param {string} key */
function isPublicKey(key) { return !key.startsWith("_"); }

/** Fresh defaults of a field table, with "_" taken off runtime fields.
 * @param {Record<string, Field>} fields @param {(key: string) => boolean} [only] */
function fieldDefaults(fields, only = () => true) {
  return Object.fromEntries(Object.entries(fields).filter(([ key ]) => only(key))
    .map(([ key, [ value ]]) => [ key.replace(/^_/, ""), cloneDefault(value) ]));
}

/** @param {unknown} value */
function numberValue(value) {
  if (typeof value === "number") { return value; }
  if (typeof value === "string" && /^-?\d+(?:\.\d+)?$/.test(value)) { return Number(value); }
  return Number.NaN;
}

// Validate and normalize a merged pool template in place; returns an error text or null.
/** @param {UnknownRecord} pool */
function validatePool(pool) {
  if (typeof pool["url"] !== "string" || pool["url"] === "") { return "url must be a non-empty string"; }
  const port = numberValue(pool["port"]);
  if (!Number.isInteger(port) || port < 1 || port > 65535) { return "port must be an integer from 1 to 65535"; }
  pool["port"] = port;
  const invalidBoolean = poolBooleanFields.find((key) => typeof pool[key] !== "boolean");
  if (invalidBoolean) { return invalidBoolean + " must be boolean"; }
  for (const key of [ "login", "pass", "worker" ]) {
    if (typeof pool[key] !== "string") { return key + " must be a string"; }
  }
  try { pool["tls_fingerprint"] = normalizeTlsFingerprint(pool["tls_fingerprint"]); } catch (error) {
    return errorMessage(error);
  }
  if (pool["tls_fingerprint"] && !pool["is_tls"]) { return "tls_fingerprint requires is_tls"; }
  if (pool["pearlhash_target_format"] !== "base" && pool["pearlhash_target_format"] !== "jackpot") {
    return "pearlhash_target_format must be base or jackpot";
  }
  if (pool["protocol"] === null) { return null; }
  if (typeof pool["protocol"] !== "string") { return "protocol must be a string or null"; }
  const protocol = pool["protocol"].toLowerCase();
  pool["protocol"] = protocol;
  return poolProtocols.has(protocol) ? null : "protocol is not supported: " + protocol;
}

/** @param {unknown} defaultValue */
function defaultSuffix(defaultValue) {
  // null marks a public option with no default value (internal options are "_"-prefixed).
  if (defaultValue == null) { return ""; }
  const text = typeof defaultValue === "string" ? `"${defaultValue}"` : JSON.stringify(defaultValue);
  return " (" + text + " by default)";
}

// Parse an option's JSON value into a plain object.
/** @param {string} arg @param {string} val @returns {UnknownRecord} */
function parseJsonObject(arg, val) {
  let parsed;
  try {
    parsed = JSON.parse(val);
  } catch (err) {
    const message = errorMessage(err);
    return module.exports.print_help("Can't parse option " + arg + " JSON param: " + message);
  }
  if (!isPlainObject(parsed)) { return optionError(arg, "JSON param must be an object"); }
  return parsed;
}

// Timers allow fractional seconds. Other numeric options require a safe integer.
/** @param {string} arg @param {unknown} val @param {string} [timer] */
function parseNumberOption(arg, val, timer) {
  const num = numberValue(val);
  if (!Number.isFinite(num)) { return optionError(arg, "param must be a number: " + val); }
  if (num < 0) { return optionError(arg, "param must be non-negative: " + val); }
  if (timer !== undefined) {
    if (!num && timer !== "connect_throttle" && timer !== "close_wait") {
      return optionError(arg, "param must be positive: " + val);
    }
    if (num > maxTimerSeconds) { return optionError(arg, "param exceeds the maximum timer delay: " + val); }
  } else if (!Number.isSafeInteger(num)) { return optionError(arg, "param must be a safe integer: " + val); }
  return num;
}

// Translate shared validators' exceptions to the option parser's help/exit path.
/** @template T @param {string} arg @param {() => T} parse @param {(message: string) => string} [describe] */
function checkedOption(arg, parse, describe = (message) => message) {
  try {
    return parse();
  } catch (error) {
    return optionError(arg, describe(errorMessage(error)));
  }
}

/**
 * Validates one job field; `--job '{...}'` and dotted `--job.<field>` both come through here so
 * neither form can skip a check. Dev tuning fields are checked against the normalized algorithm
 * from the same option; a dev given alone gets only the shared grammar check, because the
 * algorithm may come from a later option and resolution checks it per algorithm.
 * @param {string} arg @param {string} field @param {unknown} value @param {unknown} algo
 */
function parseJobField(arg, field, value, algo) {
  if (field === "algo" && value === null) { return null; }
  if (field === "algo" || jobStringFields.has(field)) {
    if (typeof value !== "string") { return optionError(arg, "has invalid " + field + " value"); }
    return value;
  }
  if (field === "dev") {
    const name = normalizeAlgoName(typeof algo === "string" ? algo : null) || "";
    checkedOption(arg, () => gpuTuning.parseDeviceList(value, name),
      (message) => "has invalid dev value: " + value + " (" + message + ")");
    return value;
  }
  if (field === "backend") { return checkedOption(arg, () => compilerPolicy.validateBackend(value)); }
  if (!jobIntegerFields.has(field) && field !== "pearlhash_cert_version") { return value; }
  const number = parseNumberOption(arg, value);
  if (field === "pearlhash_cert_version" && number !== 3 && number !== 4) {
    return optionError(arg, "only supports PearlHash certificate version 3 or 4: " + value);
  }
  return number;
}

// Merge a template option's JSON over the template defaults; unknown fields and missing required
// fields (default undefined) are usage errors.
/**
 * @param {string} arg
 * @param {string} key
 * @param {Record<string, Field>} template
 * @param {UnknownRecord} values
 * @returns {UnknownRecord}
 */
function templateDefaults(arg, key, template, values) {
  const unknown = Object.keys(values).find((field) => !isPublicKey(field) || !Object.hasOwn(template, field));
  if (unknown !== undefined) { return optionError(arg, `has unsupported field: ${unknown}`); }
  const result = fieldDefaults(template, isPublicKey);
  for (const field of Object.keys(result)) {
    if (Object.hasOwn(values, field)) {
      result[field] = values[field];
    } else if (result[field] === undefined) {
      return module.exports.print_help(`Need to specify key value "${field}" in ${key} JSON`);
    }
  }
  return result;
}

// Validators receive both `parsed` (the raw JSON the user passed) and `value` (parsed merged with
// template defaults). Errors report from `parsed` so the message shows the user's original input,
// not a value that coercion may have already turned into NaN.
/** @param {string} arg @param {UnknownRecord} parsed @param {UnknownRecord} value */
function validatePoolOption(arg, parsed, value) {
  const err = validatePool(value);
  if (err) { return optionError(arg, "has invalid pool " + err); }
  for (const [ field, fallback ] of Object.entries(hostPoolDefaults(value["url"]))) {
    if (!Object.hasOwn(parsed, field)) { value[field] = fallback; }
  }
  return value;
}

/** @param {string} arg @param {UnknownRecord} parsed @param {UnknownRecord} value @param {string} register */
function validateDefaultMsrOption(arg, parsed, value, register) {
  if (!/^0x[0-9a-f]{1,8}$/i.test(register)) { return optionError(arg, "has invalid MSR register"); }
  for (const field of [ "value", "mask" ]) {
    if (typeof value[field] !== "string" || !/^0x[0-9a-f]{1,16}$/i.test(value[field])) {
      return optionError(arg, `has invalid MSR ${field}: ${parsed[field]}`);
    }
  }
  return value;
}

/** @param {string} arg @param {UnknownRecord} parsed @param {UnknownRecord} value @param {string} algo */
function validateAlgoParamOption(arg, parsed, value, algo) {
  value["tuning"] = checkedOption(arg, () => {
    gpuTuning.parseDeviceList(value["dev"], algo);
    return gpuTuning.validateTuning(algo, value["tuning"], `${arg}.tuning`);
  }, (message) => "has invalid GPU tuning: " + message);
  if (value["perf"] !== null) {
    const perf = numberValue(value["perf"]);
    if (!Number.isFinite(perf) || perf < 0) { return optionError(arg, "has invalid perf value: " + parsed["perf"]); }
    value["perf"] = perf;
  }
  value["backend"] = checkedOption(arg, () => compilerPolicy.validateBackend(value["backend"]));
  return value;
}

// Apply --add.<key> or --new.<key>.<name>. Normalize map keys before the reserved-key check
// and validate the complete entry before mutating either collection.
/** @param {UnknownRecord} opt @param {string} key @param {Option} option @param {Record<string, Field>} template
 * @param {string} arg @param {string} val @param {string} [name] */
function parseTemplateOption(opt, key, option, template, arg, val, name) {
  const parsed = parseJsonObject(arg, val);
  let mapKey = name ?? "";
  if (name !== undefined) {
    if (key === "algo_param") {
      mapKey = normalizeAlgoName(name) || "";
      if (!mapKey) { return optionError(arg, "has invalid algorithm name"); }
    }
    if (!mapKey || isReservedKey(mapKey)) { return module.exports.print_help("Invalid option map key: " + mapKey); }
  }
  const defaults = templateDefaults(arg, key, template, parsed);
  const value = option.validate ? option.validate(arg, parsed, defaults, mapKey) : defaults;
  const collection = /** @type {UnknownRecord[] | UnknownRecord} */ (opt[key + "s"]);
  if (Array.isArray(collection)) { collection.push(value); } else { collection[mapKey] = value; }
  return true;
}

// Apply a plain JSON object option field by field. Job fields share the dotted --job.<field>
// validation; --job's dev is also kept as dev_request so automatic mode can save it.
/**
 * @param {UnknownRecord} opt
 * @param {string} key
 * @param {Record<string, Field>} fields
 * @param {string} arg
 * @param {UnknownRecord} parsed
 */
function applyJsonOption(opt, key, fields, arg, parsed) {
  const target = /** @type {UnknownRecord} */ (opt[key]);
  for (const [ field, value ] of Object.entries(parsed)) {
    const supported = key === "job" ? jobJsonFields.has(field) : isPublicKey(field) && Object.hasOwn(fields, field);
    if (!supported) { return optionError(arg, `has unsupported field: ${field}`); }
    const label = arg + "." + field;
    target[field] = key === "job" ? parseJobField(label, field, value, parsed["algo"])
      : parseNumberOption(label, value, field);
  }
  if (key === "job" && Object.hasOwn(parsed, "dev")) { target["dev_request"] = parsed["dev"]; }
  return true;
}

// Defaults in the order a saved config lists them: the donation pool alone, no maps, the table's values.
/** @returns {MinerOptions} */
module.exports.create_default_opts = function() {
  const { log_level, bench_algo_params, gpu_tune, save_config } = module.exports.opt_help;
  const options = { job: fieldDefaults(jobFields), pool_time: fieldDefaults(poolTimeFields),
    pools: [ module.exports.donation_pool_create() ], default_msrs: {}, pool_ids: { primary: null, donate: 0, active: 0 },
    algo_params: {}, log_level: log_level?.default, bench_algo_params: bench_algo_params?.default,
    gpu_tune: gpu_tune?.default, save_config: save_config?.default };
  return /** @type {MinerOptions} */ (/** @type {unknown} */ (options));
};

// The durable config: public options without the transient job, runtime pool state, or active id.
/** @param {MinerOptions} opt */
module.exports.saved_config = function(opt) {
  const { job: _job, save_config: _saveConfig, ...saved } = opt;
  const { active: _active, ...pool_ids } = opt.pool_ids;
  return {
    ...saved,
    // Keep automatic-mode selection durable without saving transient jobs or changing fixed mode.
    ...(!opt.job.algo && opt.job.dev_request !== undefined ? { job: { dev: opt.job.dev_request }} : {}),
    pools: opt.pools.map((pool) => poolFields(pool, "save")),
    pool_ids,
  };
};

/** @param {MinerOptions} opt */
module.exports.redacted_options = function(opt) {
  return { ...opt, pools: opt.pools.map((pool) => ({ ...pool, login: "<redacted>", pass: "<redacted>" })) };
};

/** @param {string} arg @param {string} message @returns {never} */
function optionError(arg, message) { return module.exports.print_help("Option " + arg + " " + message); }

/** @param {string} message @returns {never} */
function configError(message) { return module.exports.print_help("Invalid config: " + message); }

/** @param {MinerOptions} opt @param {string} arg @param {unknown} value */
function applyConfigOption(opt, arg, value) {
  const encoded = typeof value === "string" ? value : JSON.stringify(value);
  if (encoded === undefined) { return configError("unsupported undefined value: " + arg); }
  if (!module.exports.parse_opt(opt, arg, encoded)) {
    return configError("unsupported field: " + arg.replace(/^--/, ""));
  }
}

/** @param {MinerOptions} opt @param {"default_msrs" | "algo_params"} key
 * @param {unknown} values */
function applyConfigMap(opt, key, values) {
  const option = key.slice(0, -1);
  if (!isPlainObject(values)) { return configError(key + " must be an object"); }
  opt[key] = {};
  for (const [ name, value ] of Object.entries(values)) {
    if (!name || isReservedKey(name)) { return configError("invalid " + key + " key: " + name); }
    applyConfigOption(opt, "--new." + option + "." + name, value);
  }
}

// On load retain unknown keys for typo detection, skipping only legacy runtime state.
// On save serialize only recognized public fields.
/** @param {unknown} value @param {"load" | "save"} mode */
function poolFields(value, mode) {
  if (!isPlainObject(value)) { return configError("pool must be an object"); }
  return Object.fromEntries(Object.entries(value).filter(([ key ]) =>
    mode === "load" ? !poolRuntimeFields.has(key) : isPublicKey(key) && Object.hasOwn(poolTemplate, key)));
}

/** @param {MinerOptions} opt @param {unknown} value */
function applyPoolIds(opt, value) {
  if (!isPlainObject(value)) { return configError("pool_ids must be an object"); }
  const unknown = Object.keys(value).find((key) => key !== "primary" && key !== "donate");
  if (unknown) { return configError("unsupported field: pool_ids." + unknown); }
  for (const [ key, id ] of Object.entries(value)) {
    if (key === "donate" && id === null) {
      opt.pool_ids.donate = null;
      continue;
    }
    if (!isSafeIntegerAtLeast(id, 0)) { return configError("pool_ids." + key + " must be a non-negative integer"); }
    opt.pool_ids[key === "primary" ? "primary" : "donate"] = id;
  }
}

/** @param {MinerOptions} opt */
function validateConfigPoolIds(opt) {
  const validId = (/** @type {unknown} */ id) => isSafeIntegerAtLeast(id, 0) && id < opt.pools.length;
  if (!validId(opt.pool_ids.primary)) { return configError("pool_ids.primary does not select a pool"); }
  if (opt.pool_ids.donate !== null && !validId(opt.pool_ids.donate)) {
    return configError("pool_ids.donate does not select a pool");
  }
  if (opt.pool_ids.primary === opt.pool_ids.donate) {
    return configError("pool_ids.primary and pool_ids.donate must select different pools");
  }
}

// Apply a parsed config file through the same option parser as the command line. Configured pools
// and maps replace their defaults; the result must name valid, distinct primary and donation pools.
/** @param {MinerOptions} opt @param {unknown} values */
module.exports.apply_config = function(opt, values) {
  if (!isPlainObject(values)) { return configError("root must be an object"); }
  for (const [ key, value ] of Object.entries(values)) {
    if (key === "pools") {
      if (!Array.isArray(value)) { return configError("pools must be an array"); }
      opt.pools = [];
      for (const pool of value) { applyConfigOption(opt, "--add.pool", poolFields(pool, "load")); }
    } else if (key === "default_msrs" || key === "algo_params") {
      applyConfigMap(opt, key, value);
    } else if (key === "pool_ids") {
      applyPoolIds(opt, value);
    } else {
      // Only ordinary options share their CLI names with the config. Never accept a dotted CLI path here.
      const option = Object.hasOwn(module.exports.opt_help, key) && module.exports.opt_help[key];
      if (!option || option.add || option.new) { return configError("unsupported field: " + key); }
      if (!option.fields && (isPlainObject(value) || Array.isArray(value) || value === null)) {
        return configError(key + " must be a scalar");
      }
      applyConfigOption(opt, "--" + key, value);
    }
  }
  // Configured pools replace the defaults, including the donation pool at index 0. Unless the
  // config names a donation pool (an index or null), keep the default one after the user's pools
  // rather than letting pool_ids.donate=0 silently turn the user's first pool into it.
  if (Object.hasOwn(values, "pools") &&
      !(isPlainObject(values["pool_ids"]) && Object.hasOwn(values["pool_ids"], "donate"))) {
    opt.pools.push(module.exports.donation_pool_create());
    opt.pool_ids.donate = opt.pools.length - 1;
  }
  validateConfigPoolIds(opt);
};

/** @param {MinerOptions} opt @param {string} configFile */
module.exports.load_config = function(opt, configFile) {
  const filename = path.resolve(configFile);
  h.log("Loading config file " + filename);
  let values;
  try {
    values = JSON.parse(fs.readFileSync(filename, "utf8"));
  } catch (error) {
    const message = errorMessage(error);
    return module.exports.print_help("Can't load config file " + filename + ": " + message);
  }
  module.exports.apply_config(opt, values);
};

/** @param {string} file */
module.exports.is_config_file = function(file) { return path.extname(file).toLowerCase() === ".json"; };

/** @param {string} label @param {string} help */
function printHelpLine(label, help) { console.log(label.padEnd(36, " ") + help); }

// Option help from opt_help: an object or template option is followed by its fields and a blank line.
function printOptHelp() {
  for (const [ name, option ] of Object.entries(module.exports.opt_help)) {
    const fields = option.add || option.new || option.fields;
    if (!fields) {
      printHelpLine("--" + name + ": ", option.help + defaultSuffix(option.default));
      continue;
    }
    if (option.fields) {
      printHelpLine("--" + name + " '{...}': ", option.help);
    } else {
      const flag = option.add ? "--add." + name : "--new." + name + ".<name>";
      printHelpLine(flag + " '{[\"<key>\": <value>,]+}': ", option.help);
    }
    const prefix = option.fields ? "  --" + name + "." : "  ";
    for (const [ key, [ value, help ]] of Object.entries(fields)) {
      if (isPublicKey(key)) { printHelpLine(prefix + key + ": ", help + defaultSuffix(value)); }
    }
    console.log();
  }
}

function helpCommand() {
  if (process.env["MOM_COMMAND"]) { return process.env["MOM_COMMAND"]; }
  const exe = path.basename(process.argv[1] || "");
  return releaseCommandNames.has(exe) ? "./" + exe : "node mom.js";
}

/** @param {string} [errorText] @returns {never} */
module.exports.print_help = function(errorText) {
  const str = `
# MoM CPU/GPU miner v${VERSION}
Copyright (c) 2023-2026 MoneroOcean. GNU GPLv3.
$ ${helpCommand()} <directive> <parameter>+ [<option>+]

Directives:
  mine  (<pool_address:port[tls]> <login> [<pass>]|<config.json>)
  test  <algo> <result_hash_hex_str>
  bench <algo>
  algos       List supported algorithms and automatic device settings

Mining TLS option:
  --tls-fingerprint <SHA256>  Pin the primary pool certificate (requires a TLS port).
  Self-signed certificates are accepted by default; tls_verify enables CA/hostname checks.

Options:`;
  console.log(str);
  printOptHelp();
  if (errorText) { h.log_err(errorText); }
  process.exit(errorText ? 1 : 0);
};

// Apply one command-line option: --<name> <value>, --<name>.<field> <value>, --add.<name> <JSON> or
// --new.<name>.<key> <JSON>. Returns false for an option this table does not have; errors print the help and exit.
/** @param {MinerOptions} opt @param {string} arg @param {string} val */
module.exports.parse_opt = function(opt, arg, val) {
  const [ , verb, name = "", rest ] = /^--(?:(add|new)\.)?([a-z_]+)(?:\.(.*))?$/s.exec(arg) || [];
  const option = Object.hasOwn(module.exports.opt_help, name) ? module.exports.opt_help[name] : undefined;
  const target = /** @type {UnknownRecord} */ (/** @type {unknown} */ (opt));
  if (!option) { return false; }
  if (verb === "add" && option.add && rest === undefined) {
    return parseTemplateOption(target, name, option, option.add, arg, val);
  }
  if (verb === "new" && option.new && rest !== undefined) {
    return parseTemplateOption(target, name, option, option.new, arg, val, rest);
  }
  if (verb || option.add || option.new) { return false; }
  if (option.fields) {
    if (rest === undefined) { return applyJsonOption(target, name, option.fields, arg, parseJsonObject(arg, val)); }
    // A dotted field takes the JSON form's path, so both forms share one set of checks.
    if (!Object.hasOwn(option.fields, rest)) { return false; }
    return applyJsonOption(target, name, option.fields, "--" + name, { [rest]: val });
  }
  if (rest !== undefined) { return false; }
  if (option.max === undefined) {
    target[name] = val;
  } else {
    const num = parseNumberOption(arg, val);
    if (num > option.max) { return optionError(arg, "param must be at most " + option.max + ": " + val); }
    target[name] = num;
  }
  return true;
};

// Fresh per-connection state (the "_" fields of the pool template) for every pool.
/** @param {MinerOptions} opt */
module.exports.set_internal_opts = function(opt) {
  for (const pool of opt.pools) { Object.assign(pool, fieldDefaults(poolTemplate, (key) => key.startsWith("_"))); }
};
