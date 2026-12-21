// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

"use strict";

const net = require("node:net");
const tls = require("node:tls");
const h = require("./helper.js");
const o = require("./opts.js");
const {
  normalizeAlgoName, usesCryptoNoteHeader, PROGPOW_ALGOS, ZCASH_HEADER_ALGOS, POOL_PROTOCOL_BY_ALGO,
} = require("./miner/algorithms");
const { hexWithoutPrefix, loginWorker } = require("./miner/submission");
const { decimalInteger, isObject } = require("./helper/validate");
const { isIdentifier, isJobId } = require("./helper/worker-protocol");

// Correctness tests may use normal network services, but must never contact a mining pool. Capture
// the actual socket functions before logic tests substitute their in-memory sockets, so the guard
// blocks only a real pool connection and leaves the protocol fixtures testable.
const systemNetConnect = net.connect;
const systemTlsConnect = tls.connect;

const MAX_POOL_DATA_BUFFER = 1024 * 1024;
const MAX_PENDING_BEAM_JOB_IDS = 4096;
// Liveness deadlines. A hung pool process or a silently dropped path (NAT/conntrack expiry,
// sleep/resume, address change) leaves TCP open: the kernel notices only after ~15 min of
// retransmitting our own writes, and never for dialects that write only when a share is found.
// Plain timers also work in the native runtime, whose sockets have no setTimeout/setKeepAlive.
// - A healthy pool answers a request within seconds (xmrig allows 20 s); 60 s also covers an
//   overloaded pool. Any received line satisfies it, because it proves the path is alive.
// - Pools push work at least once per block (most also rebroadcast every 30-60 s), and login pools
//   answer keepalived every pool_time.keepalive (5 min). Twenty silent minutes is four mean block
//   intervals of the slowest supported chain (Firo, 5 min), so only a dead connection reaches it.
const POOL_RESPONSE_TIMEOUT_MS = 60 * 1000;
const POOL_IDLE_TIMEOUT_MS = 20 * 60 * 1000;
const fullTargetAlgos = new Set([
  "etchash", "octopus", "autolykos2", "fishhash", "c30", ...ZCASH_HEADER_ALGOS,
  "karlsenhashv2", "walahash", "hoohash", "verthash", "xelishashv3", "nexapow",
]);

/** @typedef {(job: PoolJob) => MiningJob} SetJobCallback */
/** @typedef {(pool_id: number, isError: boolean, isOk: boolean, errorText: string,
 * json: PoolMessage, setJob: SetJobCallback) => void} PoolResponseHandler */
/** @typedef {PoolMessage & {code: number, description?: unknown, nonceprefix?: unknown}} BeamResultMessage */

/**
 * Resolve a pool id at the boundary where pool state is consumed. Pool ids are produced by the
 * validated options layer, but this guard also keeps malformed protocol/test inputs from turning an
 * out-of-range array access into an unrelated TypeError.
 * @param {number} pool_id
 * @returns {PoolConfig}
 */
function poolAt(pool_id) {
  const pool = global.opt.pools[pool_id];
  if (!pool) { throw new Error("Invalid pool id"); }
  return pool;
}

/** @param {number} pool_id @returns {string} */
function poolName(pool_id) {
  const pool = poolAt(pool_id);
  return pool.url + ":" + pool.port + (pool.is_tls ? "tls" : "");
}

/** @param {number} pool_id @param {string} str @returns {string} */
function poolLogText(pool_id, str) { return global.opt.log_level >= 1 ? "[" + poolName(pool_id) + "] " + str : str; }

/** @param {number} pool_id @param {string} str @returns {void} */
function poolLog(pool_id, str) { h.log(poolLogText(pool_id, str)); }

/** @param {number} pool_id @param {string} str @returns {void} */
function poolLog1(pool_id, str) { h.log1(poolLogText(pool_id, str)); }

/** @param {number} pool_id @param {string} str @returns {void} */
function poolLogErr(pool_id, str) { h.log_err(poolLogText(pool_id, str)); }

// Remove the pool's login, wallet, worker, and password (including their JSON-escaped forms) from
// text that is about to be logged. Short credentials are replaced only as whole tokens. The login is
// split at its first dot (the loginWorker() wallet and worker suffix) and, since a pool may echo a
// dotted login in its own way, also at its last dot.
/** @param {number} pool_id @param {unknown} value @returns {string} */
function redactPoolText(pool_id, value) {
  const pool = poolAt(pool_id);
  const login = String(pool.login || "");
  const firstSeparator = login.indexOf(".");
  const lastSeparator = login.lastIndexOf(".");
  let text = String(value);
  const credentials = [
    login,
    login.split(".")[0] || "",
    firstSeparator > 0 ? login.slice(firstSeparator + 1) : "",
    lastSeparator > 0 ? login.slice(0, lastSeparator) : "",
    lastSeparator > 0 ? login.slice(lastSeparator + 1) : "",
    String(pool.worker || ""),
    String(pool.pass || ""),
  ].filter(Boolean);
  const needles = [ ...new Set(credentials.flatMap((credential) => [
    credential, JSON.stringify(credential).slice(1, -1),
  ])) ].sort((left, right) => right.length - left.length);
  for (const needle of needles) {
    if (text === needle) {
      text = "<redacted>";
    } else if (needle.length >= 4) {
      text = text.split(needle).join("<redacted>");
    } else {
      const escaped = needle.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      text = text.replace(new RegExp(`(^|[^a-z0-9])${escaped}(?=$|[^a-z0-9])`, "gi"), "$1<redacted>");
    }
  }
  return text;
}

/** @param {number} pool_id @param {number} level @param {string} prefix @param {PoolMessage | PoolJob | MiningJob} json @returns {void} */
function poolLogJson(pool_id, level, prefix, json) {
  if (global.opt.log_level < level) { return; }
  let message;
  try {
    message = redactPoolText(pool_id, JSON.stringify(json, (key, value) =>
      key === "plain_proof" ? "<redacted>" : value) ?? "undefined");
  } catch {
    message = '"<unprintable pool JSON>"';
  }
  (level === 1 ? h.log1 : h.log2)(poolLogText(pool_id, prefix + message));
}

// Per-connection deadlines, and the session fields a new connection negotiates again.
const connectionTimers = /** @type {const} */ ([ "first_job_timer", "response_timer", "idle_timer" ]);
const sessionFields = /** @type {const} */ ([ "inferred_protocol", "negotiated_keepalive", "negotiated_nicehash",
  "worker_id", "extensions", "requested_extensions", "requested_algos", "job_algo", "pending_controls",
  "pending_beam_login", "pending_beam_submit_ids", "pending_cortex_submit_ids", "pending_ironfish_submit_count", "retained_jobs",
  "pending_retained_share", "retention_disabled" ]);

// Tear down the pool's connection and all session state. A stale socket (one that was already
// replaced) is ignored, so its late events cannot clear the current connection.
/** @param {number} pool_id @param {PoolSocket | null} socket @returns {boolean} */
function clearPoolConnection(pool_id, socket) {
  const pool = poolAt(pool_id);
  if (socket && !isCurrentPoolSocket(pool_id, socket)) { return false; }
  clearPoolKeepalive(pool);
  for (const key of connectionTimers) {
    clearTimeout(pool[key]);
    delete pool[key];
  }
  if (pool.socket) { pool.socket.destroy(); }
  pool.socket = null;
  pool.last_job = null;
  pool.job_state = {};
  for (const key of sessionFields) { delete pool[key]; }
  pool.pending_cortex_login = false;
  pool.pending_cortex_work = false;
  pool.pending_subscribe = false;
  pool.logged_in = false;
  pool.pending_authorize = false;
  pool.pending_submit_count = 0;
  return true;
}

/** @param {PoolConfig} pool @returns {void} */
function clearPoolKeepalive(pool) {
  if (pool.keepalive !== null) { clearTimeout(pool.keepalive); }
  pool.keepalive = null;
}

/**
 * Arm a liveness deadline for the socket. On expiry the socket emits "timeout" with the reason,
 * which connect_pool handles like a socket error; clearPoolConnection cancels pending deadlines.
 * @param {PoolSocket} socket @param {number} delay @param {string} reason
 * @returns {NodeJS.Timeout}
 */
function poolDeadline(socket, delay, reason) { return setTimeout(() => socket.emit("timeout", reason), delay); }

/**
 * Handle one line from the pool's current socket: it proves the pool is alive, so it satisfies a
 * pending response deadline and restarts the idle deadline before the message is processed.
 * @param {number} pool_id @param {PoolMessage} json @param {SetJobCallback} setJob
 */
function receivePoolMessage(pool_id, json, setJob) {
  const pool = poolAt(pool_id);
  clearTimeout(pool.response_timer);
  delete pool.response_timer;
  clearTimeout(pool.idle_timer);
  if (pool.socket) {
    pool.idle_timer = poolDeadline(pool.socket, POOL_IDLE_TIMEOUT_MS,
      `No data from the pool for ${POOL_IDLE_TIMEOUT_MS / 60000} minutes`);
  }
  return routePoolMessage(pool_id, json, setJob);
}

/** @param {number} pool_id @param {PoolSocket} socket @returns {boolean} */
function isCurrentPoolSocket(pool_id, socket) { return poolAt(pool_id).socket === socket; }

/** @param {string | null | undefined} algo @returns {string | null} */
function protocolForAlgo(algo) { return POOL_PROTOCOL_BY_ALGO.get(normalizeAlgoName(algo) || "") ?? null; }

// Beam packs the network difficulty into a 32-bit int (top 8 bits = order, low 24 = mantissa). The
// native beamhash3 solver re-derives it from the low 4 bytes of the 32-byte big-endian target, so the
// JS job carries the packed int there. We keep a per-pool copy so a job that omits `difficulty` (some
// pools push it only on the login/set) can still resolve a target.
/** @param {unknown} packed @returns {string} */
function beamPackedTarget(packed) {
  const numeric = decimalInteger(packed);
  if (!Number.isSafeInteger(numeric) || numeric <= 0 || numeric > 0xFFFFFFFF) {
    throw new Error("Invalid Beam packed difficulty");
  }
  const p = (numeric >>> 0).toString(16).padStart(8, "0");
  return "0".repeat(56) + p;   // 64 hex = 32 bytes big-endian, packed int32 in the low 4 bytes
}

/** @returns {string} */
function defaultPoolProtocol() {
  const protocol = protocolForAlgo(global.opt.job.algo);
  return protocol || "login";
}

/** @param {PoolConfig} pool @returns {string} */
function poolProtocol(pool) {
  if (pool.extensions?.includes("mo-native") && pool.inferred_protocol) { return pool.inferred_protocol; }
  return normalizeAlgoName(pool.protocol || pool.inferred_protocol || defaultPoolProtocol()) || "login";
}

const miningSubscribeProtocols = new Set([
  "raven", "eth", "erg", "conflux", "zelhash", "kaspa", "hoosat", "verthash", "xelis", "echelon",
]);

/** @param {PoolConfig} pool @returns {boolean} */
function usesMiningSubscribe(pool) {
  return pool.use_subscribe !== false && miningSubscribeProtocols.has(poolProtocol(pool));
}

/** @param {PoolConfig} pool @returns {boolean} */
function usesIronfish(pool) { return poolProtocol(pool) === "ironfish"; }

/** @param {PoolConfig} pool @returns {boolean} */
function usesCortex(pool) { return poolProtocol(pool) === "cortex"; }

// Standard Pearl handshake (HeroMiners/LuckyPool/etc.): mining.subscribe + mining.authorize
// {wallet,worker,pass}. This is the default for PearlHash pools. pearlpool.cloud uses the older single
// `login` dialect instead -- opt OUT of subscribe there with "use_subscribe": false (the MoneroOcean
// donate pool also sets it false so donation keeps using login). Both dialects push the same
// object-param PearlHash mining.notify and take the same mining.submit{job_id,plain_proof}.
/** @param {PoolConfig} pool @returns {boolean} */
function pearlhashUsesSubscribe(pool) {
  // MOM_PEARLHASH_LOGIN forces pearlpool.cloud's login dialect for CLI mining.
  // The MO donate pool opts out via use_subscribe:false, so this env never affects donation.
  if (process.env["MOM_PEARLHASH_LOGIN"]) { return false; }
  return poolProtocol(pool) === "pearlhash" && pool.use_subscribe !== false;
}

// Pearl difficulty is carried in the job_id suffix "<hex>_<diff>" (HeroMiners omits the difficulty
// field that pearlpool.cloud sends); used to derive the 2^256/diff kernel target.
/** @param {unknown} job_id @returns {number | undefined} */
function pearlhashDiffFromJobId(job_id) {
  const m = (isIdentifier(job_id) ? String(job_id) : "").match(/_(\d+)$/);
  const difficulty = m && m[1] ? Number(m[1]) : Number.NaN;
  return Number.isSafeInteger(difficulty) && difficulty > 0 ? difficulty : undefined;
}

// Send one JSON-RPC line, arm the response deadline, and (for login dialects with keepalive)
// reschedule the next keepalived. Write failures surface asynchronously as socket errors.
/** @param {number} pool_id @param {UnknownRecord} json @param {string} [retainedMode] @returns {void} */
module.exports.pool_write = function(pool_id, json, retainedMode) {
  const message = JSON.stringify(json);
  const pool = poolAt(pool_id);
  const socket = pool.socket;
  if (!socket || socket.destroyed) { return poolLogJson(pool_id, 2, "Sent to the closed pool socket: ", json); }
  const id = json["id"];
  const method = json["method"];
  const retained = retainedMode && typeof id === "number" ? { id, mode: retainedMode } : null;
  if (retainedMode && (!retained || pool_id !== global.opt.pool_ids.active ||
      pool.pending_retained_share || pool.retention_disabled)) { return; }
  // These submit shapes identify their sending dialect even if the connection changes algorithms.
  const beamId = method === "solution" && isJobId(id) ? String(id) : null;
  const ironfishSubmit = method === "mining.submit" && id === 2 && isObject(json["body"]);
  if (beamId !== null && pool.pending_beam_submit_ids?.size === MAX_PENDING_BEAM_JOB_IDS &&
      !pool.pending_beam_submit_ids.has(beamId)) {
    return poolLogErr(pool_id, "Too many pending Beam submit job IDs");
  }

  poolLogJson(pool_id, 2, "Sent to the pool: ", json);
  try {
    socket.write(message + "\n");
  } catch (error) {
    // The native runtime refuses to queue more than 32 MiB on a stalled socket (Node never
    // throws here). Report it like any stream error: asynchronously, through the socket.
    process.nextTick(() => socket.emit("error", error));
    return;
  }
  if (!isCurrentPoolSocket(pool_id, socket)) { return; }
  if (retained) {
    pool.pending_retained_share = retained;
    poolLog(pool_id, "Submitting a share of the earlier job");
  } else if (id === 3 && (method === "mining.submit" || method === "submit")) {
    ++pool.pending_submit_count;
  } else if (id === "login" && method === "login") {
    pool.pending_beam_login = true;
  } else if (beamId !== null) {
    pool.pending_beam_submit_ids ??= new Map();
    const pending = pool.pending_beam_submit_ids;
    pending.set(beamId, (pending.get(beamId) ?? 0) + 1);
  } else if (ironfishSubmit) {
    pool.pending_ironfish_submit_count = Math.min(Number.MAX_SAFE_INTEGER, (pool.pending_ironfish_submit_count ?? 0) + 1);
  }
  // A pong answers the pool, and Iron Fish submit results are an optional extension push.
  const expectsResponse = method !== "mining.pong" && !ironfishSubmit;
  if (expectsResponse && !pool.response_timer) {
    pool.response_timer = poolDeadline(socket, POOL_RESPONSE_TIMEOUT_MS,
      `No response from the pool for ${POOL_RESPONSE_TIMEOUT_MS / 1000} s`);
  }
  // sends keepalive if no submit/keepalive to pool for more than global.opt.pool_time.keepalive
  if (!(pool.is_keepalive || pool.negotiated_keepalive) || usesMiningSubscribe(pool) ||
      pearlhashUsesSubscribe(pool) || usesIronfish(pool) || usesCortex(pool)) {
    return;
  }
  clearPoolKeepalive(pool);
  pool.keepalive = setTimeout(function() {
    pool.keepalive = null;
    const params = pool.worker_id === undefined ? {} : { id: pool.worker_id };
    module.exports.pool_write(pool_id, { jsonrpc: "2.0", id: 2, method: "keepalived", params });
  }, global.opt.pool_time.keepalive * 1000);
};

// Native cleanup may emit a final share. Let its response arrive before controlled shutdown,
// but never let an unresponsive pool keep the process alive indefinitely.
/** @param {number} [timeoutMs] @returns {Promise<void>} */
module.exports.waitForPendingShares = function(timeoutMs = 5000) {
  if (!Number.isFinite(timeoutMs) || timeoutMs < 0 || timeoutMs > 5000) {
    throw new RangeError("Share drain timeout must be between 0 and 5000 ms");
  }
  const deadline = performance.now() + timeoutMs;
  return new Promise((resolve) => {
    const poll = () => {
      const pending = global.opt.pools.some((pool) => pool.socket &&
        (pool.pending_submit_count > 0 || pool.pending_beam_submit_ids?.size || pool.pending_cortex_submit_ids?.size ||
          pool.pending_retained_share));
      if (!pending || performance.now() >= deadline) { resolve(); } else { setTimeout(poll, 25); }
    };
    poll();
  });
};

// soft kill pool connection
/** @param {number} pool_id @returns {void} */
function softClosePool(pool_id) {
  const socket = poolAt(pool_id).socket;
  if (!socket) { return; }
  poolLog1(pool_id, "Soft closing the pool connection");
  setTimeout(function() {
    // do not do soft close if this pool became active again
    if (pool_id === global.opt.pool_ids.active || !isCurrentPoolSocket(pool_id, socket)) { return; }
    poolLog1(pool_id, "Soft closed the pool connection");
    clearPoolConnection(pool_id, socket);
  }, global.opt.pool_time.close_wait * 1000);
}

/** @param {number} pool_id @returns {string} */
function poolShareStats(pool_id) {
  const pool = poolAt(pool_id);
  return "(" + pool.good_shares + "/" + pool.bad_shares + ")";
}

/** @param {number} pool_id @param {unknown} error @returns {string} */
function poolErrorText(pool_id, error) {
  const message = typeof error === "string" ? error :
    error instanceof Error ? error.message :
      Array.isArray(error) && typeof error[1] === "string" ? error[1] :
        isObject(error) && typeof error["message"] === "string" ? error["message"] :
          isObject(error) && typeof error["msg"] === "string" ? error["msg"] : "";
  return message ? ": " + JSON.stringify(redactPoolText(pool_id, message).slice(0, 200)) : "";
}

/** @param {number} pool_id @param {unknown} extensions @returns {void} */
function applyLoginExtensions(pool_id, extensions) {
  if (!Array.isArray(extensions)) { return; }
  const pool = poolAt(pool_id);
  pool.extensions = (pool.requested_extensions || []).filter((name) => extensions.includes(name));
  pool.negotiated_nicehash = extensions.includes("nicehash");
  pool.negotiated_keepalive = extensions.includes("keepalive");
}

/** @param {PoolConfig} pool @returns {string} */
function algoFromPass(pool) {
  for (const field of String(pool.pass || "").split(/[~;,]/)) {
    const algo = normalizeAlgoName(field.replace(/^algo=/i, ""));
    if (algo && POOL_PROTOCOL_BY_ALGO.has(algo)) { return algo; }
  }
  return "";
}

/** @param {PoolConfig} pool @returns {string[]} */
function xelisAuthorizeParams(pool) {
  const { wallet, worker } = loginWorker(pool);
  return [ wallet, worker, pool.pass ];
}

/** @param {unknown} value @param {boolean} [includeParams] @returns {string} */
function messageAlgorithm(value, includeParams = true) {
  if (!isObject(value)) { return ""; }
  const nested = includeParams && isObject(value["params"]) ? value["params"]
    : isObject(value["job"]) ? value["job"] : null;
  const outer = typeof value["algo"] === "string" ? normalizeAlgoName(value["algo"]) || "" : "";
  const inner = typeof nested?.["algo"] === "string" ? normalizeAlgoName(nested["algo"]) || "" : "";
  if (outer && inner && outer !== inner) { throw new Error("Conflicting pool algorithm markers"); }
  return outer || inner;
}

// Infer the dialect of a pool without an explicit protocol from the algorithm named by a login
// result or push, a single offered algorithm, or the password's algo marker.
/** @param {number} pool_id @param {unknown} result @returns {void} */
function rememberPoolProtocol(pool_id, result) {
  const pool = poolAt(pool_id);
  if (pool.protocol && !pool.extensions?.includes("mo-native")) { return; }
  const offered = pool.use_subscribe === false && pool.algo_params ? Object.keys(pool.algo_params) : [];
  const resultAlgo = messageAlgorithm(result, false);
  const protocol = protocolForAlgo(resultAlgo || (offered.length === 1 ? offered[0] : null) || algoFromPass(pool));
  if (!protocol && !resultAlgo) { return; }
  pool.inferred_protocol = protocol || "login";
  if (usesMiningSubscribe(pool)) { clearPoolKeepalive(pool); }
}

/** @param {number} pool_id @param {string} algo */
function preparePoolFamily(pool_id, algo) {
  const pool = poolAt(pool_id);
  if (!pool.requested_algos?.includes(algo)) { throw new Error("Pool assigned an unadvertised algorithm: " + algo); }
  if (pool.job_algo && pool.job_algo !== algo) { pool.job_state = {}; }
  pool.job_algo = algo;
  pool.inferred_protocol = protocolForAlgo(algo) || "login";
  // Keep recognizing Iron Fish's reply envelopes for this socket after the next switch.
  if (pool.inferred_protocol === "ironfish") { pool.pending_ironfish_submit_count ??= 0; }
}

/** @param {PoolConfig} pool @param {unknown} value */
function rememberExtraNonceSize(pool, value) {
  if (value === undefined) { return; }
  const size = parseExtraNonce2Size(value);
  if (size === null) { throw new Error("Invalid extra_nonce2_size"); }
  pool.job_state.extra_nonce2_size = size;
}

/** @param {PoolMessage} json @returns {string} */
function controlKind(json) {
  if (isSetTargetNotification(json) || isIronfishSetTargetNotification(json)) { return "target"; }
  if (isSetDifficultyNotification(json)) { return "difficulty"; }
  return isSetExtranonceNotification(json) ? "extranonce" : "";
}

// Apply a set_target, set_difficulty, or set_extranonce push to the pool's current job state.
/** @param {number} pool_id @param {PoolMessage} json @param {string} [kind] */
function applyPoolControl(pool_id, json, kind = controlKind(json)) {
  const pool = poolAt(pool_id);
  if (kind === "target") {
    const target = Array.isArray(json.params) ? json.params[0] : /** @type {BodyPoolMessage} */ (json).body["target"];
    return handleSetTarget(pool_id, target);
  }
  if (kind === "difficulty") { return handleSetDifficulty(pool_id, /** @type {ArrayPoolMessage} */ (json)); }
  if (kind !== "extranonce") { return; }
  const params = /** @type {ArrayPoolMessage} */ (json).params;
  const protocol = poolProtocol(pool);
  if (protocol === "xelis") { return rememberXelisExtranonce(pool_id, params); }
  const value = params[0];
  const prefix = validExtraNonce(value);
  if (!prefix && value !== "") { throw new Error("Invalid pool extranonce"); }
  const size = params[1] === undefined ? undefined : parseExtraNonce2Size(params[1]);
  if (protocol === "beam" && prefix.length > 12) { throw new Error("Invalid Beam nonce prefix"); }
  if (size === null) { throw new Error("Invalid extra_nonce2_size"); }
  if (prefix !== pool.job_state.extra_nonce || (size !== undefined && size !== pool.job_state.extra_nonce2_size)) {
    discardEarlierJobs(pool);
  }
  pool.job_state.extra_nonce = prefix;
  if (protocol === "ironfish") { pool.job_state.ironfish_xn = prefix; }
  if (protocol === "beam") { pool.job_state.beam_nonceprefix = prefix; }
  if (size !== undefined) { pool.job_state.extra_nonce2_size = size; }
}

const poolJobs = require("./pool/jobs")({
  h, normalizeAlgoName, poolAt, poolProtocol,
  pearlhashDiffFromJobId, beamPackedTarget, softClosePool,
  poolLog, poolLogErr, poolErrorText, poolName, algoFromPass,
  connectPoolThrottle: (...args) => module.exports.connect_pool_throttle(...args),
});
const {
  isIronfishSetTargetNotification, isSetTargetNotification,
  isSetDifficultyNotification, isSetExtranonceNotification, parseExtraNonce2Size,
  validExtraNonce, rememberPoolExtraNonceHex, rememberSubscribeExtraNonce,
  switchPool, handleSetTarget, rememberXelisExtranonce, handleSetDifficulty,
  jobFromPoolMessage,
} = poolJobs;
module.exports.switch_pool = switchPool;

// Expected work per share, in the unit each algorithm reports its hashrate in; null if unknown.
/** @param {PoolJob} job @returns {bigint | number | null} */
function jobTargetWork(job) {
  const target = job.target;
  if (typeof job.algo !== "string") { throw new Error("Pool job has no algorithm"); }
  // BeamHash III carries a PACKED 32-bit network difficulty (not a 256-bit boundary); the share rate is
  // in solutions, so report the packed difficulty itself rather than decoding job.target as a boundary.
  if (job.algo === "beamhash3") { return job.difficulty ? BigInt(job.difficulty) : null; }
  if (!target) { return null; }
  if (PROGPOW_ALGOS.has(job.algo)) { return h.kawpowTarget2diff(target); }
  // PearlHash reports rank-128-equivalent GEMM MACs. V3 normalizes the target to rank 128, so
  // work/share = tiles/share * 16*16*k*128/rank and remains comparable across valid ranks. V4 credits
  // each 16x16 tile its 16*16*k MACs.
  if (job.algo === "pearlhash") {
    if (typeof job.pearlhash_k !== "number" || typeof job.pearlhash_rank !== "number") {
      throw new Error("Invalid PearlHash K/rank");
    }
    return h.pearlhashTargetWork(target, job.pearlhash_k, job.pearlhash_rank, job.pearlhash_cert_version);
  }
  // These algorithms carry a full 256-bit target and report hashes, so convert it to hashes/share.
  if (fullTargetAlgos.has(job.algo)) { return h.target256ToWork(target); }
  return h.target2diff(target);
}

/** @param {PoolJob} job @returns {string} */
function jobTargetDescription(job) {
  const work = jobTargetWork(job);
  return work !== null ? h.formatHashCount(work) + "/share target" : job.difficulty + " diff";
}

/** @param {number} pool_id @param {number} activePool @returns {void} */
function activatePoolForJob(pool_id, activePool) {
  // only switch active pool once for its first job here
  if (pool_id === activePool || poolAt(pool_id).last_job) { return; }
  if (pool_id === global.opt.pool_ids.primary) {
    poolLog(pool_id, "Switching active pool to primary " + poolName(pool_id) + " pool");
    delete poolAt(activePool).retained_jobs;
    softClosePool(activePool);
    global.opt.pool_ids.active = pool_id;
  } else if (pool_id === global.opt.pool_ids.donate) {
    poolLog(pool_id, "Switching active pool to donate " + poolName(pool_id) + " pool");
    delete poolAt(activePool).retained_jobs;
    global.opt.pool_ids.active = pool_id;
  }
}

// A worker reports a result when its batch ends, so the result can name a job that the pool has replaced since.
// A pool keeps the earlier jobs of a block valid after a same-block refresh (MoneroOcean: a miner's last 10), so
// the active connection keeps the latest ones and submits their results under their own job IDs, one at a time.
const RETAINED_JOBS = 3;
// When a dialect only provides height, a fork or pool chain switch can preserve that height. Use
// the advertised algorithm and seed too, then let the one-in-flight rejection guard bound that risk.
const heightBlockModes = new Set([ "login", "raven", "conflux", "erg", "echelon", "cortex", "pearlhash" ]);

// CryptoNote puts the previous block hash between three varints and the nonce. Only use the
// hash when the layout agrees with the nonce offset the worker will use.
/** @param {PoolJob} job @param {string} blob */
function cryptoNoteParent(job, blob) {
  const start = ((job.nonceoffset ?? 39) - 32) * 2;
  if (start < 6 || start > 60 || blob.length < start + 72) { return ""; }
  const vars = blob.slice(0, start);
  const parent = blob.slice(start, start + 64);
  return /^(?:(?:[89a-f][0-9a-f]){0,9}[0-7][0-9a-f]){3}$/i.test(vars) && /^[0-9a-f]{64}$/i.test(parent)
    ? parent.toLowerCase() : "";
}

/** @param {PoolJob} job */
function retentionGroup(job) {
  const mode = job.submit_mode ?? "login";
  const algo = job.algo ?? "";
  const scope = [ mode, job.protocol, algo, job.xn, job.extra_nonce, job.extra_nonce2_size ];
  // A late V3 PearlHash proof is useless to a V4 job and the reverse, so a certificate switch retains no earlier job.
  if (mode === "pearlhash") { scope.push(job.pearlhash_cert_version ?? 3); }
  const blob = hexWithoutPrefix(job.blob || job.blob_hex);
  // The first four bytes of these headers carry version, then the previous block hash.
  if (mode === "zelhash" || mode === "verthash") {
    return JSON.stringify([ ...scope, blob.slice(8, 72).toLowerCase() ]);
  }
  const height = job.height;
  if (!heightBlockModes.has(mode) || typeof height !== "number" || !Number.isSafeInteger(height) || height <= 0) {
    return "";
  }
  let parent = "";
  if (mode === "login") {
    if (usesCryptoNoteHeader(algo)) {
      parent = cryptoNoteParent(job, blob);
    } else if (((algo === "ghostrider" || algo === "verthash") && blob.length === 160) ||
        (ZCASH_HEADER_ALGOS.has(algo) && blob.length === 280)) {
      parent = blob.slice(8, 72).toLowerCase();
    }
  }
  return JSON.stringify([ ...scope, height, hexWithoutPrefix(job.seed_hash || job.seed_hex).toLowerCase(), parent ]);
}

/** @param {PoolConfig} pool */
function discardEarlierJobs(pool) {
  delete pool.retained_jobs;
  if (pool.last_job) { delete pool.last_job.retention_group; }
}

// A worker uses a local token, but the pool can only identify its work by the wire ID. When
// a notify reuses an ID, remove every earlier job with that ID even if its token still matches.
/** @param {PoolConfig} pool @param {PoolJob} job */
function rememberEarlierJobs(pool, job) {
  const previous = pool.last_job;
  const group = job.retention_group;
  const id = String(job.job_id);
  pool.retained_jobs = group && previous?.retention_group === group && !job.clean_jobs
    ? [ previous, ...(pool.retained_jobs ?? []) ].filter((earlier) => String(earlier.job_id) !== id).slice(0, RETAINED_JOBS)
    : [];
}

// Accept a decoded pool job: validate its target, switch the active pool on a primary or donation
// pool's first job, and dispatch it to the workers when the pool is active (otherwise keep it).
/** @param {number} pool_id @param {PoolJob} job @param {SetJobCallback} setJob @returns {void} */
function handlePoolJob(pool_id, job, setJob) {
  const pool = poolAt(pool_id);
  const algo = normalizeAlgoName(job.algo || pool.job_algo || global.opt.job.algo);
  if (!algo) { throw new Error("Pool job has no algorithm"); }
  if (pool.extensions?.includes("mo-native")) {
    if (algo !== pool.job_algo) { throw new Error("Decoded pool job does not match its algorithm marker"); }
    if (job.submit_mode == null && job.xn === undefined && pool.job_state.extra_nonce !== undefined &&
        pool.job_state.extra_nonce2_size !== undefined) {
      const width = job.noncebytes ?? (algo === "c29" && job.blob ? 8 : 4);
      if ((width !== 4 && width !== 8) || pool.job_state.extra_nonce.length / 2 + pool.job_state.extra_nonce2_size !== width) {
        throw new Error("Pool extranonce does not fit the job nonce");
      }
      job.xn ??= pool.job_state.extra_nonce;
      job.extra_nonce ??= pool.job_state.extra_nonce;
      job.extra_nonce2_size ??= pool.job_state.extra_nonce2_size;
      job.noncebytes ??= width;
      if (job.xn === "") { job.nicehash_mask ??= "00".repeat(width); }
    }
  }
  job.algo = algo;
  if (!donationJobSupported(pool_id, algo, setJob)) { return; }
  if (job.target) {
    // Pearl's K/rank are selected by setJob; validate the final threshold before that selection.
    if (algo === "pearlhash") { h.target256ToWork(job.target); } else { jobTargetWork(job); }
  } // throws early on a malformed target before we store the job
  activatePoolForJob(pool_id, global.opt.pool_ids.active);

  job.submit_mode ??= null;
  job.protocol = poolProtocol(pool);
  job.submit_result = pool.extensions?.includes("submit-result") === true;
  job.clean_jobs = job.clean_jobs !== undefined && job.clean_jobs !== false;
  // An inactive job can become the next active job after failover. Keep its identity so the first
  // refresh after it is dispatched can retain it, while discarding all history from before failover.
  job.retention_group = pool.retention_disabled ? "" : retentionGroup(job);
  if (pool_id === global.opt.pool_ids.active) { rememberEarlierJobs(pool, job); } else { delete pool.retained_jobs; }
  pool.last_job = job;
  if (pool_id === global.opt.pool_ids.active) {
    const miningJob = setJob(job);
    poolLog(pool_id, "Got new " + miningJob.algo + " algo job with " + jobTargetDescription(miningJob) +
                     (miningJob.height ? " and " + miningJob.height + " height" : "")
    );
  } else {
    poolLogJson(pool_id, 2, "Storing not active pool job ", job);
  }
}

// Donation work is accepted only inside the donation window and for an algorithm in the donation
// capability map; anything else ends the donation connection.
/**
 * @param {number} pool_id
 * @param {string} algo Canonical algorithm name.
 * @param {SetJobCallback} setJob
 * @returns {boolean}
 */
function donationJobSupported(pool_id, algo, setJob) {
  if (pool_id !== global.opt.pool_ids.donate) { return true; }
  const pool = poolAt(pool_id);
  const inWindow = Date.now() < (pool.donation_until ?? 0);
  if (inWindow && pool.algo_params && Object.hasOwn(pool.algo_params, algo)) { return true; }
  // The donation capability map already carries discovery's device and VRAM checks. Refuse any
  // proxy/pool assignment outside it before switching pools or allocating algorithm workers.
  // A queued job can arrive as the window expires; normal expiry is not a pool error.
  if (inWindow) { poolLogErr(pool_id, "Donation pool returned unsupported " + algo + " work"); }
  if (pool_id === global.opt.pool_ids.active) {
    switchPool(pool_id, setJob);
  } else {
    clearPoolConnection(pool_id, pool.socket);
  }
  return false;
}

/** @param {number} pool_id @returns {void} */
function loginSucceeded(pool_id) {
  poolAt(pool_id).logged_in = true;
  return poolLog(pool_id, "Login to the pool succeeded");
}

/** @param {number} pool_id @param {string} reason @returns {void} */
function loginFailed(pool_id, reason) {
  poolAt(pool_id).logged_in = false;
  return poolLogErr(pool_id, "Login to the pool failed" + reason);
}

/**
 * @param {number} pool_id
 * @param {boolean} isError
 * @param {boolean} isOk
 * @param {string} errorText
 * @param {PoolMessage} _json
 * @returns {void}
 */
function handleLoginResponse(pool_id, isError, isOk, errorText, _json) {
  const pool = poolAt(pool_id);
  if (usesCortex(pool)) { pool.pending_cortex_login = false; }
  if (isError || !isOk) {
    delete pool.job_state.pending_job;
    return loginFailed(pool_id, errorText || ": Login rejected");
  }
  loginSucceeded(pool_id);
  if (usesCortex(pool)) {
    pool.pending_cortex_work = true;
    return module.exports.pool_write(pool_id, { id: 100, jsonrpc: "2.0", method: "ctxc_getWork", params: [ "" ]});
  }
}

/**
 * @param {number} pool_id
 * @param {boolean} isError
 * @param {boolean} isOk
 * @param {string} errorText
 * @param {PoolMessage} json
 * @returns {void}
 */
function handleSubscribeResponse(pool_id, isError, isOk, errorText, json) {
  poolAt(pool_id).pending_subscribe = false;
  if (isError || !isOk) {
    delete poolAt(pool_id).job_state.pending_job;
    return isError ? poolLogErr(pool_id, "Subscribe to the pool failed" + errorText) : undefined;
  }
  rememberSubscribeExtraNonce(pool_id, json.result);
  const pool = poolAt(pool_id);
  if (pool.logged_in) { return; }
  pool.pending_authorize = true;
  const params = poolProtocol(pool) === "xelis" ? xelisAuthorizeParams(pool) : [ pool.login, pool.pass ];
  return module.exports.pool_write(pool_id, { jsonrpc: "2.0", id: 2, method: "mining.authorize", params });
}

// Route the job a pool sent before its login completed, now that the session accepts work.
/** @param {number} pool_id @param {SetJobCallback} setJob @returns {void} */
function releasePendingJob(pool_id, setJob) {
  const state = poolAt(pool_id).job_state;
  const pendingJob = state.pending_job;
  delete state.pending_job;
  if (pendingJob) { routePoolMessage(pool_id, pendingJob, setJob); }
}

/**
 * @param {number} pool_id
 * @param {boolean} isError
 * @param {boolean} _isOk
 * @param {string} errorText
 * @param {PoolMessage} json
 * @param {SetJobCallback} setJob
 * @returns {void}
 */
function handleAuthorizeResponse(pool_id, isError, _isOk, errorText, json, setJob) {
  const pool = poolAt(pool_id);
  pool.pending_authorize = false;
  if (!isError && json.result === true) {
    loginSucceeded(pool_id);
    return releasePendingJob(pool_id, setJob);
  }
  delete pool.job_state.pending_job;
  return loginFailed(pool_id, errorText || ": Authorization rejected");
}

/** @param {number} pool_id @param {boolean} accepted @param {string} errorText */
function recordShareResponse(pool_id, accepted, errorText, retained = false) {
  const pool = poolAt(pool_id);
  const subject = retained ? "Share of the earlier job" : "Share";
  if (!accepted) {
    ++pool.bad_shares;
    poolLogErr(pool_id, subject + " rejected by the pool " + poolShareStats(pool_id) + errorText);
    // Even a current-job rejection while the earlier job's share is outstanding disables
    // further attempts on this connection. Each share still keeps its own outcome.
    if ((retained || pool.pending_retained_share) && !pool.retention_disabled) {
      pool.retention_disabled = true;
      discardEarlierJobs(pool);
      poolLogErr(pool_id, "Dropping results of earlier jobs on this connection after a rejected share");
    }
    return;
  }
  ++pool.good_shares;
  return poolLog(pool_id, subject + " accepted by the pool " + poolShareStats(pool_id));
}

/** @param {number} pool_id @param {PoolMessage} json
 * @param {{conflux?: boolean, retained?: boolean}} [options] */
function handleShareReply(pool_id, json, { conflux = false, retained = false } = {}) {
  const { result, error } = json;
  const isError = error !== undefined && error !== null;
  let accepted = result === true || (!retained && result !== undefined && result !== null && result !== false);
  let reason = error;
  // Conflux can reply with [accepted, reason]. Login and native proxies can return status objects.
  if (conflux && Array.isArray(result)) {
    accepted = result[0] === true;
    if (!isError) { reason = result[1]; }
  } else if (isObject(result)) {
    const hasStatus = Object.hasOwn(result, "status");
    const hasAccepted = Object.hasOwn(result, "accepted");
    if (hasStatus || hasAccepted) {
      accepted = (!hasStatus || result["status"] === "OK") && (!hasAccepted || result["accepted"] === true);
    }
  }
  return recordShareResponse(pool_id, !isError && accepted, poolErrorText(pool_id, reason), retained);
}

/** @param {number} pool_id @param {boolean} isError @param {boolean} _isOk @param {string} errorText @returns {void} */
function handleCortexWorkResponse(pool_id, isError, _isOk, errorText) {
  poolAt(pool_id).pending_cortex_work = false;
  return poolLogErr(pool_id, "Cortex getWork failed" + (isError && errorText ? errorText : ": Invalid work response"));
}

// Route an {id, result|error} reply to the handler for the request it answers.
/** @param {number} pool_id @param {PoolMessage} json @param {SetJobCallback} setJob @returns {void} */
function handlePoolResponse(pool_id, json, setJob) {
  const isError  = "error" in json && json.error !== null;
  const errorText = isError ? poolErrorText(pool_id, json.error) : "";
  const isOk   = "result" in json && json.result !== null && json.result !== false;
  const handler = poolResponseHandler(pool_id, json.id);
  const result = handler(pool_id, isError, isOk, errorText, json, setJob);
  if (handler !== ignorePoolResponse && !isError && isOk && json.id === 1) {
    rememberPoolResponseMetadata(pool_id, json.result);
  }
  return result;
}

// Store worker id, negotiated extensions, extranonce, and dialect from a successful login result.
/** @param {number} pool_id @param {unknown} result @returns {void} */
function rememberPoolResponseMetadata(pool_id, result) {
  if (!isObject(result)) { return; }

  const pool = poolAt(pool_id);
  const workerId = result["id"];
  if (isIdentifier(workerId)) { pool.worker_id = workerId; }
  applyLoginExtensions(pool_id, result["extensions"]);
  const algo = messageAlgorithm(result);
  if (algo && pool.extensions?.includes("mo-native")) { preparePoolFamily(pool_id, algo); }
  rememberPoolExtraNonceHex(pool_id, result["extra_nonce"]);
  rememberExtraNonceSize(pool, result["extra_nonce2_size"]);
  rememberPoolProtocol(pool_id, result);
}

/** @returns {undefined} */
function ignorePoolResponse() { return undefined; }

/** @param {unknown} id @returns {unknown} */
function normalizedResponseId(id) {
  if (typeof id !== "string" || !/^(?:0|[1-9]\d*)$/.test(id)) { return id; }
  const numeric = Number(id);
  return Number.isSafeInteger(numeric) ? numeric : id;
}

// Pick the response handler from the reply id and the dialect's request numbering. Replies that do
// not match an outstanding request are ignored.
/** @param {number} pool_id @param {unknown} id @returns {PoolResponseHandler} */
function poolResponseHandler(pool_id, id) {
  const pool = poolAt(pool_id);
  if (!isIdentifier(id)) { return ignorePoolResponse; }
  if (usesCortex(pool)) {
    if (id === 72 && pool.pending_cortex_login) { return handleLoginResponse; }
    if (id === 100 && pool.pending_cortex_work) { return handleCortexWorkResponse; }
    return ignorePoolResponse;
  }
  if (usesIronfish(pool)) { return ignorePoolResponse; }
  const subscribeDialect = pool.use_subscribe !== false && poolProtocol(pool) !== "conflux";
  if (id === 1) {
    if (pool.requested_extensions !== undefined || !subscribeDialect) { return handleLoginResponse; }
    if (pearlhashUsesSubscribe(pool)) { return ignorePoolResponse; } // subscribe ack/err (authorize already sent)
    if (usesMiningSubscribe(pool)) {
      return pool.pending_subscribe ? handleSubscribeResponse : ignorePoolResponse; // mining.subscribe response
    }
    return handleLoginResponse;
  }
  if (id === 2 && subscribeDialect && (pearlhashUsesSubscribe(pool) || usesMiningSubscribe(pool))) {
    return pool.pending_authorize ? handleAuthorizeResponse : ignorePoolResponse;
  }
  return ignorePoolResponse;
}

// Iron Fish handshake replies are pushes. Their outer ID is assigned by the server.
/** @param {number} pool_id @param {PoolMessage} json @returns {void} */
function handleIronfishSubscribed(pool_id, json) {
  const pool = poolAt(pool_id);
  const body = isObject(json.body) ? json.body : {};
  const xn = body["xn"];
  const extraNonce = xn === undefined || xn === "" ? "" : validExtraNonce(xn);
  if (!extraNonce && xn !== undefined && xn !== "") { throw new Error("Invalid Iron Fish extranonce"); }
  pool.job_state.ironfish_xn = extraNonce;
  return loginSucceeded(pool_id);
}

// A nested Iron Fish error carries the request ID inside the error object. Its outer ID is
// assigned by the server and can coincide with a JSON-RPC submit ID from a different dialect.
/** @param {number} pool_id @param {PoolMessage} json @returns {boolean} */
function handleIronfishSubmitReply(pool_id, json) {
  const pool = poolAt(pool_id);
  const pending = pool.pending_ironfish_submit_count;
  const isError = json.error !== undefined && json.error !== null;
  if (json.method !== "mining.submitted") {
    if (!isError || typeof json.method === "string") { return false; }
    const nestedId = isObject(json.error) ? json.error["id"] : undefined;
    const earlierDialect = (pending ?? 0) > 0 && nestedId !== undefined && nestedId !== null;
    if (normalizedResponseId(nestedId ?? json.id) !== 2 || !(earlierDialect || usesIronfish(pool))) { return false; }
  }
  const result = isObject(json.body) ? json.body["result"] : undefined;
  if (pending && (isError || typeof result === "boolean")) {
    pool.pending_ironfish_submit_count = pending - 1;
    recordShareResponse(pool_id, !isError && result === true, isError ? poolErrorText(pool_id, json.error) : ": rejected");
  }
  return true;
}

/** @param {number} pool_id @param {PoolMessage} json @param {SetJobCallback} setJob @returns {boolean} */
function handleIronfishMessage(pool_id, json, setJob) {
  const pool = poolAt(pool_id);
  if (!usesIronfish(pool)) { return false; }
  const isError = json.error !== undefined && json.error !== null;
  if (isError) {
    const nestedId = isObject(json.error) ? json.error["id"] : undefined;
    const responseId = normalizedResponseId(nestedId ?? json.id);
    const errMsg = poolErrorText(pool_id, json.error);
    // handleLoginResponse also drops a job held for authorization.
    if (json.method === "mining.subscribed" || responseId === 1 || !pool.logged_in || pool.job_state.pending_job) {
      handleLoginResponse(pool_id, true, false, errMsg, json);
    } else {
      poolLogErr(pool_id, "Iron Fish error" + errMsg);
    }
    return true;
  }
  if (json.method === "mining.subscribed") {
    handleIronfishSubscribed(pool_id, json);
    releasePendingJob(pool_id, setJob);
    return true;
  }
  return false;
}

// Beam replies (to login and to solution submits) are `method:"result"` messages carrying a `code`
// field (0 = login OK, 1 = share accepted; anything else = error/reject) plus an optional description.
// The login reply may carry `nonceprefix` (0-6 bytes) -- the 8-byte mining nonce's leading bytes
// MUST match it, so we stash a supplied prefix and seed the job nonce + nicehash mask from it.
/** @param {PoolMessage} json @returns {json is BeamResultMessage} */
function isBeamResult(json) {
  return json.method === "result" && typeof json["code"] === "number" && Number.isSafeInteger(json["code"]);
}

/** @param {number} pool_id @param {BeamResultMessage} json @returns {void} */
function handleBeamResult(pool_id, json) {
  const pool = poolAt(pool_id);
  const hasPrefix = Object.hasOwn(json, "nonceprefix");
  const loginId = json.id === "login";
  const pendingLogin = pool.pending_beam_login && (loginId || hasPrefix);
  // A replayed prefixless login acknowledgment can have the same ID as a pending solution.
  if (loginId && json.code === 0 && !hasPrefix && !pendingLogin) { return; }
  if (pendingLogin || (hasPrefix && json.code === 0)) {
    if (poolProtocol(pool) !== "beam") { return; }
    delete pool.pending_beam_login;
    if (json.code === 0) {
      if (json.nonceprefix !== undefined) {
        if (typeof json.nonceprefix !== "string") { return loginFailed(pool_id, ": Invalid Beam nonce prefix"); }
        const prefix = hexWithoutPrefix(json.nonceprefix);
        if (!/^(?:[0-9a-f]{2}){0,6}$/i.test(prefix)) { return loginFailed(pool_id, ": Invalid Beam nonce prefix"); }
        pool.job_state.beam_nonceprefix = prefix;
      }
      return loginSucceeded(pool_id);
    }
    return loginFailed(pool_id, poolErrorText(pool_id, json.description) || ": Login rejected");
  }
  if (hasPrefix || !isJobId(json.id)) { return; }
  const id = String(json.id);
  const pending = pool.pending_beam_submit_ids;
  const count = pending?.get(id);
  if (!pending || !count) { return; }
  if (count === 1) { pending.delete(id); } else { pending.set(id, count - 1); }
  return recordShareResponse(pool_id, json.code === 1, poolErrorText(pool_id, json.description));
}

// A mo-native pool may push a control before the job that selects its algorithm family. Retain one
// control per kind and advertised family (plus unmarked) until that job arrives; a stale marked
// control must not overwrite an unmarked setting intended for the next job.
/** @param {PoolConfig} pool @param {PoolMessage} json @param {string} kind */
function deferNativeControl(pool, json, kind) {
  const algo = messageAlgorithm(json);
  if (algo && !pool.requested_algos?.includes(algo)) { return; }
  pool.pending_controls = (pool.pending_controls || []).filter((pending) =>
    controlKind(pending) !== kind || messageAlgorithm(pending) !== algo);
  pool.pending_controls.push(json);
}

// Switch a mo-native pool to its new job's family (the marked algorithm, else the current one) and apply the controls
// deferred for that family or left unmarked. Returns the job tagged with its algorithm.
/** @param {number} pool_id @param {PoolMessage} json @param {string} markedAlgo @returns {PoolMessage} */
function startNativeJob(pool_id, json, markedAlgo) {
  const pool = poolAt(pool_id);
  const algo = markedAlgo || pool.job_algo;
  if (!algo) { throw new Error("Native pool job has no algorithm"); }
  preparePoolFamily(pool_id, algo);
  const controls = pool.pending_controls || [];
  delete pool.pending_controls;
  for (const control of controls) {
    const controlAlgo = messageAlgorithm(control);
    if (!controlAlgo || controlAlgo === algo) { applyPoolControl(pool_id, control); }
  }
  return { ...json, algo };
}

// Dispatch one parsed pool message: normalize response ids, queue or apply controls (mo-native pools defer controls
// until the job for their algorithm arrives), hold jobs that arrive before authorization, then decode jobs or route
// responses. Throws on malformed protocol data; the connection layer turns that into a pool error.
/** @param {number} pool_id @param {PoolMessage} json @param {SetJobCallback} setJob @returns {void} */
function routePoolMessage(pool_id, json, setJob) {
  const responseEnvelope = typeof json.method !== "string" && Object.hasOwn(json, "id") &&
    (Object.hasOwn(json, "result") || Object.hasOwn(json, "error"));
  const versionedResponse = responseEnvelope && json.jsonrpc === "2.0";
  const pool = poolAt(pool_id);
  if (!versionedResponse) {
    if (handleIronfishSubmitReply(pool_id, json)) { return; }
    if (typeof json.method !== "string" && isObject(json.error) && isIdentifier(json.error["id"])) {
      // An Iron Fish non-submit error also carries a server-assigned outer ID.
      if (handleIronfishMessage(pool_id, json, setJob) ||
          (pool.pending_ironfish_submit_count !== undefined &&
           normalizedResponseId(json.id) !== normalizedResponseId(json.error["id"]))) { return; }
    }
  }
  if (responseEnvelope) {
    const responseId = normalizedResponseId(json.id);
    if (responseId !== json.id) { json = { ...json, id: responseId }; }
    // A native pool can change algorithm and wire dialect with shares still in flight.
    const retained = pool.pending_retained_share;
    if (retained && responseId === retained.id) {
      delete pool.pending_retained_share;
      return handleShareReply(pool_id, json, { conflux: retained.mode === "conflux", retained: true });
    }
    if (responseId === 3 && pool.pending_submit_count > 0) {
      --pool.pending_submit_count;
      // A native pool can return a Conflux tuple after it has moved to a different dialect.
      return handleShareReply(pool_id, json, {
        conflux: poolProtocol(pool) === "conflux" || pool.extensions?.includes("mo-native") === true,
      });
    }
    if (typeof responseId === "number" && pool.pending_cortex_submit_ids?.delete(responseId)) {
      return handleShareReply(pool_id, json);
    }
  }
  // A login response must be routed using the dialect that sent the login. Pushed messages may
  // announce the assigned algorithm before their protocol-specific fields are decoded.
  const nativeSwitching = pool.extensions?.includes("mo-native") === true;
  const jobAnnouncement = json.method === "job" || json.method === "mining.notify";
  // A Pearl login reply is a bare `true`, so negotiated extensions may be unknown; a marked job must
  // still name an advertised algorithm before it can select its family.
  const markedAlgo = jobAnnouncement ? messageAlgorithm(json) : "";
  if (markedAlgo && pool.requested_algos?.length && !pool.requested_algos.includes(markedAlgo)) {
    throw new Error("Pool assigned an unadvertised algorithm: " + markedAlgo);
  }
  if (!nativeSwitching && typeof json.method === "string") { rememberPoolProtocol(pool_id, json); }
  const kind = controlKind(json);
  if (kind) { return nativeSwitching ? deferNativeControl(pool, json, kind) : applyPoolControl(pool_id, json, kind); }
  if (nativeSwitching && jobAnnouncement) { json = startNativeJob(pool_id, json, markedAlgo); }
  if (isBeamResult(json)) { return handleBeamResult(pool_id, json); }
  if (!versionedResponse && handleIronfishMessage(pool_id, json, setJob)) { return; }
  if (poolProtocol(pool) === "xelis" && json.method === "mining.ping") {
    return module.exports.pool_write(pool_id, { jsonrpc: "2.0", id: json.id, method: "mining.pong" });
  }
  if (!pool.logged_in && jobAnnouncement && (pool.pending_authorize || usesIronfish(pool))) {
    pool.job_state.pending_job = json;
    return;
  }
  const cortexWork = usesCortex(pool) && typeof json.method !== "string" &&
    (normalizedResponseId(json.id) === 0 || (json.id === 100 && pool.pending_cortex_work));
  if (cortexWork && json.error !== undefined && json.error !== null) {
    discardEarlierJobs(pool);
    return handlePoolResponse(pool_id, json, setJob);
  }
  // Miningcore answers the initial getWork as id 100, then pushes new protocol-v1 work as id 0.
  if (usesCortex(pool) && json.id === 100 && !pool.pending_cortex_work) { return; }
  const job = jobFromPoolMessage(pool_id, json);
  if (job) {
    if (usesCortex(pool) && json.id === 100) { pool.pending_cortex_work = false; }
    if (json.id === 1 && isObject(json.result) && Object.hasOwn(json.result, "job")) {
      rememberPoolResponseMetadata(pool_id, json.result);
    }
    if (json["clean_jobs"] !== undefined && json["clean_jobs"] !== false) { job.clean_jobs = true; }
    return handlePoolJob(pool_id, job, setJob);
  }
  if (jobAnnouncement || cortexWork) {
    discardEarlierJobs(pool);
    if (nativeSwitching && jobAnnouncement) { throw new Error("Invalid native pool job"); }
  }
  if (responseEnvelope) { return handlePoolResponse(pool_id, json, setJob); }

  poolLogJson(pool_id, 1, "Unknown message from the pool: ", json);
}

const { connectPoolThrottle } = require("./pool/connection")({
  h, o, net, tls, systemNetConnect, systemTlsConnect, max_pool_data_buffer: MAX_POOL_DATA_BUFFER,
  clear_pool_connection: clearPoolConnection, isCurrentPoolSocket, pearlhashUsesSubscribe,
  poolProtocol, pool_log: poolLog, pool_log_str: poolLogText,
  pool_log1: poolLog1,
  poolErrorText, pool_log_json: poolLogJson, pool_message: receivePoolMessage, pool_str: poolName,
  usesMiningSubscribe,
  // Late-bound: tests replace module.exports.pool_write and switch_pool after this module loads.
  poolWrite: (...args) => module.exports.pool_write(...args),
  switchPool: (...args) => module.exports.switch_pool(...args),
});
module.exports.connect_pool_throttle = connectPoolThrottle;
