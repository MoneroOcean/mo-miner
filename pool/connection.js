"use strict";

const net = require("node:net");
const tls = require("node:tls");
const { StringDecoder } = require("node:string_decoder");
const h = require("../helper");
const o = require("../opts");
const { normalizeAlgoName } = require("../miner/algorithms");
const { loginWorker } = require("../miner/submission");
const { normalizeFingerprint } = require("./tls");
const { isObject, isPositiveNumber, parseUint64Decimal } = require("../helper/validate");

// Capture the real transports before logic tests substitute in-memory sockets. Only real pool connections
// are forbidden in correctness tests, so ordinary network services and protocol fixtures stay usable.
const systemNetConnect = net.connect, systemTlsConnect = tls.connect;
const MAX_POOL_DATA_BUFFER = 1024 * 1024;

/**
 * @param {{
 *   clearPoolConnection: (pool_id: number, socket: PoolSocket) => boolean,
 *   isCurrentPoolSocket: (pool_id: number, socket: PoolSocket) => boolean,
 *   pearlhashUsesSubscribe: (pool: PoolConfig) => boolean,
 *   poolProtocol: (pool: PoolConfig) => string,
 *   poolLog: (pool_id: number, message: string) => void,
 *   poolLog1: (pool_id: number, message: string) => void,
 *   poolLogErr: (pool_id: number, message: string) => void,
 *   poolErrorText: (pool_id: number, error: unknown) => string,
 *   poolLogJson: (pool_id: number, level: number, prefix: string, json: PoolMessage) => void,
 *   receivePoolMessage: (pool_id: number, json: PoolMessage, set_job: (job: PoolJob) => MiningJob) => unknown,
 *   poolName: (pool_id: number) => string,
 *   usesMiningSubscribe: (pool: PoolConfig) => boolean,
 *   workProxyPrefix: (pool: PoolConfig) => string,
 *   poolWrite: (pool_id: number, json: UnknownRecord) => unknown,
 *   switchPool: (pool_id: number, set_job: (job: PoolJob) => MiningJob) => unknown,
 * }} dependencies
 */
module.exports = ({
  clearPoolConnection, isCurrentPoolSocket, poolProtocol, pearlhashUsesSubscribe, usesMiningSubscribe, workProxyPrefix,
  poolLog, poolLog1, poolLogErr, poolErrorText, poolLogJson, receivePoolMessage, poolName, poolWrite, switchPool,
}) => {

  // Correctness tests must fail loudly, never retry, if they would reach a real mining pool.
  /** @param {PoolConfig} pool */
  function assertPoolNetworkAllowed(pool) {
    const loopback = pool.url === "127.0.0.1" || pool.url === "::1";
    const systemConnect = pool.is_tls ? tls.connect === systemTlsConnect : net.connect === systemNetConnect;
    if (process.env["MOM_TEST_NO_POOL_NETWORK"] === "1" && systemConnect && !loopback) {
      throw new Error("Pool network access is disabled during mom correctness tests");
    }
  }

  /** @param {PoolConfig} pool @returns {PoolSocket} */
  function connectSocket(pool) {
    // High-latency pool routes can exceed Node's 250ms per-address default.
    const options = { host: pool.url, port: pool.port, autoSelectFamilyAttemptTimeout: 1000 };
    if (pool.is_tls) { return tls.connect({ ...options, rejectUnauthorized: pool.tls_verify === true }); }
    return net.connect(options);
  }

  // Build login params for an XMR-style login. With measured (or fixed-algo) capabilities, advertise
  // them so a mo-native proxy can choose the algorithm, and request the matching extensions.
  /** @param {PoolConfig} pool @returns {UnknownRecord} */
  function poolLoginParams(pool) {
    const algos = [];
    /** @type {Record<string, number>} */
    const algo_perfs = {};
    const algoParams = pool.algo_params || global.opt.algo_params;
    const fixedAlgo = normalizeAlgoName(global.opt.job.algo);
    for (const [ algo, params ] of Object.entries(algoParams)) {
      const perf = params?.perf;
      const measured = isPositiveNumber(perf);
      // A fixed unbenchmarked job still advertises its capability so a proxy cannot assign a
      // default algorithm; omitting its unknown rate is safer than inventing one.
      if (!measured && algo !== fixedAlgo) { continue; }
      // The pool's historical KawPow identifier is kawpow1, and cycle-algorithm performance is
      // reported in solutions rather than raw edges.
      const poolAlgo = algo === "kawpow" ? "kawpow1" : algo;
      algos.push(poolAlgo);
      if (measured) { algo_perfs[poolAlgo] = algo === "c29" ? perf / 42 : perf; }
    }
    pool.requested_algos = algos.map((algo) => normalizeAlgoName(algo) || algo);
    pool.requested_extensions = algos.length ? [ "mo-native" ] : [];
    // PearlHash seed slots are meaningful only when the native object-login capability is
    // advertised.  The pool-side extension filter will retain this request only after the pool
    // acknowledges it; until then any proxy-only slot/stride fields stay inert.
    if (pool.requested_algos.includes("pearlhash")) { pool.requested_extensions.push("pearl-seed-split"); }
    // The proxy treats submit-result as a connection-wide promise, including after a switch.
    if (algos.length) { pool.requested_extensions.push("submit-result"); }
    return {
      login: pool.login, pass: pool.pass, agent: o.agent_str,
      algo: algos, "algo-perf": algo_perfs,
      ...(pool.requested_extensions.length ? { extensions: pool.requested_extensions } : {}),
    };
  }

  // The Kaspa mining.notify pre-pow words are 64-bit unsigned ints that exceed Number.MAX_SAFE_INTEGER,
  // so JSON.parse silently rounds them. Re-extract the exact integer literals from the raw line (decimal
  // strings) and stash them as BigInt-safe fields the kaspa job builder reads instead of the lossy array.
  /** @param {PoolMessage} json @param {string} message */
  function attachKaspaPrecisePrePow(json, message) {
    if (json.method !== "mining.notify" || !Array.isArray(json.params) ||
      !Array.isArray(json.params[1])) { return; }
    const exact = JSON.parse(message, preserveJsonNumber);
    if (!isObject(exact) || !Array.isArray(exact["params"]) || !Array.isArray(exact["params"][1])) { return; }
    const words = exact["params"][1].map((word) => parseUint64Decimal(word).toString());
    if (words.length < 4) { return; }
    // Store as exact decimal strings (NOT BigInt) so the debug logger's JSON.stringify(json) still works.
    json.__kaspa_words = words.slice(0, 4);
    json.__kaspa_timestamp = parseUint64Decimal(exact["params"][2]).toString();
  }

  /** @param {string} _key @param {unknown} value @param {{source?: string}=} context @returns {unknown} */
  function preserveJsonNumber(_key, value, context = {}) {
    return typeof value === "number" && typeof context.source === "string" ? context.source : value;
  }

  // Keep a decoder and a byte-limited framer per socket. A line can close or replace the socket,
  // in which case returning false discards the rest of that chunk.
  /** @param {number} poolId @param {PoolSocket} socket @param {(job: PoolJob) => MiningJob} setJob
   * @param {(message: string) => unknown} failPool */
  function readPoolMessages(poolId, socket, setJob, failPool) {
    const current = () => isCurrentPoolSocket(poolId, socket);
    const decoder = new StringDecoder("utf8");
    const framer = h.lineFramer({
      maxBytes: () => MAX_POOL_DATA_BUFFER,
      onLimit: () => failPool("Pool message buffer limit exceeded"),
      onLine(message, bytes) {
        if (!current()) { return false; }
        if (message.trim() === "") { return true; }
        /** @type {unknown} */
        let json;
        try {
          json = JSON.parse(message);
          if (!isObject(json)) { throw new Error("Expected pool message object"); }
          attachKaspaPrecisePrePow(json, message);
        } catch {
          failPool(`Can't parse ${bytes}-byte message from the pool`);
          return false;
        }
        poolLogJson(poolId, 2, "Got from the pool: ", json);
        try {
          receivePoolMessage(poolId, json, setJob);
        } catch (error) {
          failPool("Can't process message from the pool" + poolErrorText(poolId, error));
          return false;
        }
        return current();
      },
    });
    socket.on("data", (/** @type {string | Buffer} */ data) => {
      if (current()) { framer.push(typeof data === "string" ? data : decoder.write(data)); }
    });
  }

  // Send the dialect's opening handshake once the transport (and TLS pin) is ready.
  /** @param {number} pool_id @param {PoolSocket} socket @param {PoolConfig} pool */
  function handlePoolConnect(pool_id, socket, pool) {
    if (!isCurrentPoolSocket(pool_id, socket)) { return; }
    poolLog1(pool_id, "Connected to the pool");
    const protocol = poolProtocol(pool), proxyPrefix = workProxyPrefix(pool);
    if (proxyPrefix) {
      pool.pending_cortex_login = true;
      return poolWrite(pool_id, {
        id: 72, jsonrpc: "2.0", method: proxyPrefix + "submitLogin",
        params: protocol === "cortex" ? [ pool.login ] : [ pool.login, pool.pass ?? "x" ], worker: pool.worker || "mom",
      });
    }
    if (pearlhashUsesSubscribe(pool)) {
      // Send subscribe and authorize back-to-back: HeroMiners acks subscribe, LuckyPool rejects it and drops idle sockets.
      pool.pending_authorize = true;
      poolWrite(pool_id, { jsonrpc: "2.0", id: 1, method: "mining.subscribe", params: [ o.agent_str ]});
      return poolWrite(pool_id, { jsonrpc: "2.0", id: 2, method: "mining.authorize",
        params: { ...loginWorker(pool), pass: pool.pass }});
    }
    if (protocol === "ironfish") {
      return poolWrite(pool_id, { id: 1, method: "mining.subscribe",
        body: { version: 3, agent: o.agent_str, publicAddress: pool.login, extend: [ "mining.submitted" ]}});
    }
    if (protocol === "epic") {
      return poolWrite(pool_id, { jsonrpc: "2.0", id: 1, method: "login",
        params: { login: pool.login, pass: pool.pass ?? "x", agent: o.agent_str }});
    }
    if (protocol === "beam" && pool.use_subscribe !== false) {
      return poolWrite(pool_id, { jsonrpc: "2.0", id: "login", method: "login", api_key: pool.login });
    }
    if (usesMiningSubscribe(pool)) {
      if (protocol === "conflux") {
        return poolWrite(pool_id, { jsonrpc: "2.0", id: 1, method: "mining.subscribe", params: [ pool.login, "" ]});
      }
      pool.pending_subscribe = true;
      return poolWrite(pool_id, { jsonrpc: "2.0", id: 1, method: "mining.subscribe",
        params: protocol === "xelis" ? [ o.agent_str, [ "xel/v3" ]] : [ o.agent_str ]});
    }
    return poolWrite(pool_id, { jsonrpc: "2.0", id: 1, method: "login", params: poolLoginParams(pool) });
  }

  // Recheck the donation window both when scheduling and when opening a throttled connection.
  /** @param {number} poolId */
  function connectablePool(poolId) {
    const pool = global.opt.pools[poolId];
    if (poolId !== global.opt.pool_ids.donate) { return pool; }
    return pool?.donation_until && pool.donation_until > Date.now() ? pool : undefined;
  }

  // Open the pool's connection unless it already has one or its donation window has closed.
  // Every listener is bound to this socket, so a replaced socket's late events change nothing.
  /** @param {number} pool_id @param {(job: PoolJob) => MiningJob} setJob */
  function connect_pool(pool_id, setJob) {
    const pool = connectablePool(pool_id);
    if (!pool || pool.socket) { return; }

    const poolType = pool_id === global.opt.pool_ids.primary ? "primary" :
      pool_id === global.opt.pool_ids.donate ? "donate" : "backup";
    poolLog(pool_id, "Connecting to " + poolType + " " + poolName(pool_id) + " pool");
    pool.last_connect_time = Date.now();
    const fingerprint = normalizeFingerprint(pool.tls_fingerprint);
    if (fingerprint && !pool.is_tls) { throw new Error("tls_fingerprint requires a TLS pool"); }
    assertPoolNetworkAllowed(pool);
    /** @type {PoolSocket} */
    let socket;
    try {
      socket = connectSocket(pool);
    } catch (error) {
      // The native runtime can reject a host or TLS setup synchronously (Node reports those
      // asynchronously). Fail over like a socket error, but on a later turn so a pool that always
      // throws cannot recurse; last_connect_time already throttles the retries.
      poolLogErr(pool_id, "Can't connect to the pool" + poolErrorText(pool_id, error));
      setImmediate(switchPool, pool_id, setJob);
      return;
    }
    pool.socket = socket;
    pool.last_job = null;

    /** @param {string} reason */
    const failPool = (reason) => {
      if (!clearPoolConnection(pool_id, socket)) { return; }
      poolLogErr(pool_id, reason);
      return switchPool(pool_id, setJob);
    };
    pool.first_job_timer = setTimeout(() => {
      if (!isCurrentPoolSocket(pool_id, socket) || pool.last_job || pool.job_state.epic_off_turn) { return; }
      return failPool("No usable initial job from " + poolName(pool_id) + " pool");
    }, global.opt.pool_time.first_job_wait * 1000);

    // TCP connect precedes certificate verification. Never queue login credentials until the
    // TLS handshake and optional leaf pin have both passed (in Node and the native runtime).
    socket.once(pool.is_tls ? "secureConnect" : "connect", function () {
      if (!isCurrentPoolSocket(pool_id, socket)) { return; }
      if (fingerprint) {
        let actual = "";
        try { actual = normalizeFingerprint(socket.getPeerCertificate?.().fingerprint256); } catch {
          // Missing or malformed peer metadata is a failed pin, never permission to log in.
        }
        if (actual !== fingerprint) {
          failPool("TLS certificate fingerprint mismatch");
          return;
        }
      }
      handlePoolConnect(pool_id, socket, pool);
    });

    readPoolMessages(pool_id, socket, setJob, failPool);

    socket.on("end", () => failPool("Socket closed from the pool"));

    socket.on("error", function(error) {
      const code = error && typeof error.code === "string" && /^[A-Z0-9_]+$/.test(error.code) ? ` (${error.code})` : "";
      return failPool("Socket error from the pool" + code);
    });

    // pool.js liveness deadlines report an unresponsive pool with the reason as the argument.
    socket.on("timeout", (reason) => failPool(String(reason)));
  }

  // Connect now, or once pool_time.connect_throttle has passed since the pool's last attempt.
  /** @param {number} pool_id @param {(job: PoolJob) => MiningJob} setJob @returns {void | NodeJS.Timeout} */
  function connectPoolThrottle(pool_id, setJob) {
    const pool = connectablePool(pool_id);
    if (!pool) { return; }
    const waitTime = global.opt.pool_time.connect_throttle * 1000 - (Date.now() - pool.last_connect_time);
    if (waitTime <= 0) { return connect_pool(pool_id, setJob); }
    poolLog(pool_id, "Waiting " + Math.floor(waitTime / 1000) + "s to connect to the pool");
    return setTimeout(function() {
      // A failover connect can be overtaken while it waits (the primary returned first). Opening
      // a pool that is no longer active, primary or donating would leave an unused connection.
      const ids = global.opt.pool_ids;
      if (pool_id !== ids.active && pool_id !== ids.primary && pool_id !== ids.donate) { return; }
      return connect_pool(pool_id, setJob);
    }, waitTime);
  }

  return { connectPoolThrottle };
};
