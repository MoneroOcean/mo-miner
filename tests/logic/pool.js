"use strict";

const crypto = require("node:crypto");
const net = require("node:net");
const { fs, assertFields, assertRows, testRows, testCases } = require("../common/host-test");
const { minerTest, sentJob } = require("../common/logic-win-miner");
const {
  describe, test, assert, events, tls, opts, helper, pool, noOp,
  mockPoolConfig, mockPoolOptions, clearPoolTimers, withMockPool, withConnectedPool,
  unexpectedPoolJob, completeMiningJob, sendLines, captureLogs, captureErrorLogs, withEnv, flushImmediate, submitResult,
} = require("./support");
const {
  loginResult, subscribeOk, authorizeOk, shareTarget, noConnect, noConnectOrJob, poolTest, poolCases, jobPool,
  poolErrors, poolErrorTest, assertPoolClosed,
} = require("../common/logic-win-pool");

const testGlobal = globalThis;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const pearlNotify = (job_id, fields) => ({ id: null, method: "mining.notify", params: { header: "00".repeat(76), job_id, ...fields }});
const verthashNotify = (jobId) => ({ method: "mining.notify", params: [ jobId, "22".repeat(32), "", "", [], "01000000", "ffff001d", "12345678", true ]});
const newMockSocket = () => Object.assign(new events.EventEmitter(), { write: noOp, destroy: noOp });
const destroyableSocket = () => Object.assign(new events.EventEmitter(), { destroy() { this.destroyed = true; } });
const fixedPool = (protocol, algo = protocol) => ({ pool: { protocol }, opt: { job: { algo }}});
const rxParams = () => ({ "rx/0": { dev: "cpu", perf: 1 }});
const donationOptions = (donation_until, active = 1) => ({
  pool: { donation_until, algo_params: rxParams() },
  opt: { pool_ids: { active, primary: 1, donate: 0 }, job: { algo: null }, algo_params: rxParams() },
});
const unsupportedDonation = { id: 1, error: null, result: { id: "w", job: { algo: "etchash", blob: "00", job_id: "1", target: "01" }}};

function withFakeTimeouts(t, callback) {
  t.mock.timers.enable({ apis: [ "setTimeout" ]});
  try { callback(); } finally { t.mock.timers.reset(); }
}

function installOptions(t, options = {}, ...extraPools) {
  const previous = testGlobal.opt, opt = mockPoolOptions(options);
  opt.pools.push(...extraPools.map((cfg) => mockPoolConfig(cfg)));
  testGlobal.opt = opt;
  t.after(() => {
    for (const config of opt.pools) { clearPoolTimers(config); }
    if (previous === undefined) { delete testGlobal.opt; } else { testGlobal.opt = previous; }
  });
  return opt;
}

function capturePoolWrite(t, overrides, message) {
  const writes = [], logs = [], socket = { write: (wire) => { writes.push(wire); return true; } };
  installOptions(t, { pool: { socket, ...overrides }, opt: { log_level: 2 }});
  t.mock.method(helper, "log2", (entry) => logs.push(entry));
  pool.pool_write(0, message);
  return { writes, logs };
}

function assertSafeLog(logs, expected, forbidden) {
  assert.ok(logs.length === 1 && logs[0] && !logs[0].includes("\u001b"));
  assert.doesNotMatch(logs[0], forbidden);
  assert.match(logs[0], expected);
}

function assertRedacted(logs, marker, ...secrets) {
  const entry = logs.find((message) => message.includes(marker));
  assert.ok(entry, marker);
  for (const secret of secrets) { assert.equal(entry.includes(secret), false); }
  assert.match(entry, /<redacted>/);
}

describe("Wire logging and credential redaction", () => {
  testCases([
    [ "pool debug logs redact credentials without changing wire messages",
      { login: "wallet.worker", pass: "top-secret" },
      { id: 2, method: "mining.authorize", params: [ "wallet", "worker", "top-secret", "wallet.worker rejected top-secret\u001b[31m" ]},
      '{"id":2,"method":"mining.authorize","params":["wallet","worker","top-secret","wallet.worker rejected top-secret\\u001b[31m"]}\n',
      /<redacted>/, /wallet|top-secret/ ],
    [ "pool debug logs redact Pearl proof bodies without changing wire messages", {},
      { id: 3, method: "mining.submit", params: { job_id: "job", plain_proof: "proof-payload", proof_encoding: "gzip" }},
      '{"id":3,"method":"mining.submit","params":{"job_id":"job","plain_proof":"proof-payload","proof_encoding":"gzip"}}\n',
      /"plain_proof":"<redacted>"/, /proof-payload/ ],
    [ "short credentials are redacted only at text boundaries",
      { login: "u", pass: "x" }, { id: 1, error: "rejected x", note: "extranonce" },
      '{"id":1,"error":"rejected x","note":"extranonce"}\n', /rejected <redacted>.*extranonce/, /rejected x/ ],
  ], (t, poolCfg, message, wire, expected, forbidden) => {
    const { writes, logs } = capturePoolWrite(t, poolCfg, message);
    assert.equal(writes[0], wire);
    assertSafeLog(logs, expected, forbidden);
  });

  test("pool debug logs redact credentials in object keys and tolerate deeply nested JSON", async () => {
    const password = 'top-"secret"\n', hostileKey = `prl.wallet.rig rejected ${password}`;
    const message = { id: 1, result: { [hostileKey]: { [password]: "prl.wallet named-worker rig rejected" }}};
    const logs = await captureLogs("log2", () => withConnectedPool({
      pool: { login: "prl.wallet.rig", worker: "named-worker", pass: password },
      opt: { log_level: 2 }, onJob: unexpectedPoolJob,
    }, ({ send }) => send(message)));
    assertRedacted(logs, "Got from the pool:");
    assert.doesNotMatch(logs.find((v) => v.includes("Got from the pool:")) ?? "", /prl|wallet|rig|top|secret|named-worker/);
    assert.ok(Object.hasOwn(message.result, hostileKey) && Object.hasOwn(message.result[hostileKey], password));

    const deep = '{"next":'.repeat(10000) + "null" + "}".repeat(10000) + "\n";
    const deepLogs = await captureLogs("log2", () => withConnectedPool({ opt: { log_level: 2 }, onJob: unexpectedPoolJob },
      ({ socket }) => assert.doesNotThrow(() => socket.emit("data", Buffer.from(deep)))));
    assert.ok(deepLogs.some((value) => value.includes("<unprintable pool JSON>")));
  });
});

describe("Failover and donation eligibility", () => {
  test("disabling donation in a saved config never turns the proxy into a backup", (t) => {
    const initial = opts.create_default_opts();
    initial.pools.push(opts.pool_create("gulf.moneroocean.stream", 20001, true, "wallet", ""));
    initial.pool_ids.primary = 1;
    const saved = opts.saved_config(initial);
    saved.pool_ids.donate = null;

    const opt = installOptions(t), attempts = [];
    opts.apply_config(opt, saved);
    opts.set_internal_opts(opt);
    opt.pool_ids.active = 1;
    t.mock.method(helper, "messageWorkers", () => []);
    t.mock.method(pool, "connect_pool_throttle", (id) => attempts.push(id));
    pool.switch_pool(1, unexpectedPoolJob);
    assert.deepEqual(attempts, [ 1 ]);

    opt.pools[0].url = "MOM.MONEROOCEAN.STREAM.";
    opt.pools[0].last_job = { algo: "rx/0", job_id: "proxy" };
    opt.pools.push(mockPoolConfig());
    pool.switch_pool(1, unexpectedPoolJob);
    assert.deepEqual(attempts, [ 1, 2 ]);

    // The existing warning still permits a user to select the proxy explicitly as primary.
    opt.pool_ids.primary = 0;
    opt.pools[0].last_job = null;
    pool.switch_pool(2, unexpectedPoolJob);
    assert.deepEqual(attempts, [ 1, 2, 0 ]);
  });

  test("switch_pool restores numeric backup IDs, skips rejected/donation pools, and pauses when none remain", async (t) => {
    const restored = { algo: "cn/gpu", dev: "cpu", job_id: "backup" };
    let opt = installOptions(t, {}, { last_job: restored }), selected = null;
    pool.switch_pool(0, (job) => { selected = job; return completeMiningJob(job); });
    assert.ok(opt.pool_ids.active === 1 && selected === restored);

    const tried = [];
    opt = installOptions(t, {}, { last_job: { algo: "rx/0", job_id: "bad" }}, { last_job: { algo: "cn/gpu", job_id: "good" }});
    const logs = await captureErrorLogs(() => pool.switch_pool(0, (job) => {
      tried.push(job.job_id);
      if (job.job_id === "bad") { throw new Error("Invalid rx/0 job blob"); }
      return completeMiningJob(job);
    }));
    assert.deepEqual(tried, [ "bad", "good" ]);
    assert.ok(opt.pool_ids.active === 2 && opt.pools[1]?.last_job === null);
    assert.match(logs.join("\n"), /Can't use the stored pool job: "Invalid rx\/0 job blob"/);

    opt = installOptions(t, { opt: { pool_ids: { active: 0, primary: 0, donate: 1 }}}, {}, { socket: {}});
    pool.switch_pool(0, completeMiningJob);
    assert.equal(opt.pool_ids.active, 2);

    const messages = [];
    t.mock.method(helper, "messageWorkers", (msg) => { messages.push(msg); return []; });
    opt = installOptions(t, {}, { socket: {}});
    pool.switch_pool(0, unexpectedPoolJob);
    assert.equal(opt.pool_ids.active, 1);
    assert.deepEqual(messages, [{ type: "pause" }]);
  });

  poolTest("an active donation pool returns to the primary after unsupported work",
    { ...donationOptions(Infinity, 0), pool_time: { close_wait: 0.001 }}, ({ jobs, send }) => {
      const primaryJob = { algo: "rx/0", dev: "cpu", job_id: "primary" };
      testGlobal.opt.pools.push(mockPoolConfig({ last_job: primaryJob }));
      send(unsupportedDonation);
      assert.ok(testGlobal.opt.pool_ids.active === 1 && jobs[0] === primaryJob);
    });

  poolTest("inactive donation pools close on unsupported work without dispatching",
    { ...donationOptions(Infinity), pool_time: { close_wait: 0.001 }, onJob: unexpectedPoolJob },
    ({ socket, send }) => { send(unsupportedDonation); assert.equal(socket.destroyed, true); });

  const kawpowTarget = "00000000117edbe19772d0000000000000000000000000000000000000000000";
  poolCases("pool jobs canonicalize alias and configured algorithms before target work",
    ({ configured }) => jobPool({ logged_in: true }, configured), [
      { job_id: "kawpow-alias", algo: "kawpow1", target: kawpowTarget, configured: "kawpow", expected: "kawpow" },
      { job_id: "cuckaroo-alias", algo: "cuckaroo", target: "ffffffff", configured: null, expected: "c29" },
      { job_id: "fallback", target: kawpowTarget, configured: "kawpow", expected: "kawpow" },
    ], ({ jobs, send }, { job_id, algo, target, expected }) => {
      send({ method: "job", params: { algo, blob: "00", job_id, target }});
      assert.equal(jobs[0]?.algo, expected, job_id);
    });

  poolTest("MoneroOcean login jobs canonicalize cuckaroo before mining starts", noConnect, ({ jobs, send }) => {
    send(loginResult({ id: "worker", job: { algo: "cuckaroo", blob: "00", job_id: "initial-cuckaroo", target: "ffffffff" }}));
    assert.equal(jobs[0]?.algo, "c29");
  });
});

describe("Socket chunks and donation connection windows", () => {
  const work = (job_id, algo = "rx/0") => ({ algo, blob: "00", job_id, target: "ffffffff" });
  const line = (id) => JSON.stringify({ method: "job", params: work(id) }) + "\n";

  test("pool chunks stop on closed donation or replaced sockets and reassemble fragmented lines", async () => {
    const options = donationOptions(Date.now() + 10000);
    options.pool.logged_in = true;
    await withConnectedPool({ ...options, connect: false }, ({ socket, poolConfig, jobs, send }) => {
      testGlobal.opt.pools.push(mockPoolConfig());
      send({ method: "job", params: work("unsupported", "etchash") }, loginResult({ id: "worker", job: work("after-close") }));
      assert.ok(socket.destroyed === true && testGlobal.opt.pool_ids.active === 1 && jobs.length === 0);
      assertFields(poolConfig, { socket: null, logged_in: false });
    });

    const replacement = destroyableSocket(), seenJobs = [];
    await withMockPool({ pool: { logged_in: true }}, ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, (job) => {
        seenJobs.push(job.job_id);
        if (job.job_id === "first") { poolConfig.socket = replacement; }
        return completeMiningJob(job);
      });
      const tail = line("old-remainder");
      socket.emit("data", Buffer.from(line("first") + line("old-complete") + tail.slice(0, -5)));
      socket.emit("data", Buffer.from(tail.slice(-5)));
      socket.emit("end");
      assert.deepEqual(seenJobs, [ "first" ]);
      assert.ok(poolConfig.socket === replacement && replacement.destroyed === undefined && poolConfig.last_job?.job_id === "first");
    });

    await withConnectedPool({ connect: false, pool: { logged_in: true }}, ({ socket, poolConfig, jobs }) => {
      const tail = line("third");
      socket.emit("data", Buffer.from(line("first") + line("second") + tail.slice(0, -5)));
      assert.deepEqual(jobs.map((j) => j.job_id), [ "first", "second" ]);
      socket.emit("data", Buffer.from(tail.slice(-5)));
      assert.deepEqual(jobs.map((j) => j.job_id), [ "first", "second", "third" ]);
      assert.ok(poolConfig.socket === socket && socket.destroyed === undefined && poolConfig.last_job?.job_id === "third");
    });
  });

  poolTest("an expired donation window does not open a pool connection",
    { ...donationOptions(0), ...noConnectOrJob }, ({ socket, poolConfig }) => {
      assert.ok(poolConfig.socket === null && socket.listenerCount("connect") === 0);
    });

  poolErrorTest("late donation work after window expiry returns to primary without an error", {
    pool: { donation_until: Infinity, algo_params: rxParams() }, pool_time: { close_wait: 0.001 },
    opt: { pool_ids: { active: 0, primary: 1, donate: 0 }, job: { algo: null }},
  }, ({ poolConfig, jobs, send }) => {
    const primaryJob = { algo: "rx/0", dev: "cpu", job_id: "primary" };
    testGlobal.opt.pools.push(mockPoolConfig({ last_job: primaryJob }));
    Object.assign(poolConfig, { donation_until: 0, logged_in: true });
    send({ method: "job", params: work("late") });
    assert.equal(testGlobal.opt.pool_ids.active, 1);
    assert.deepEqual(jobs, [ primaryJob ]);
  }, (errors) => assert.deepEqual(errors, []));

  test("throttled donation and failover connects recheck active eligibility before opening", async (t) => {
    const now = Date.now(), options = donationOptions(now + 1000);
    options.pool.last_connect_time = now;
    await withMockPool(options, ({ socket, poolConfig }) => withFakeTimeouts(t, () => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig.donation_until = 0;
      t.mock.timers.tick(60 * 1000);
      assert.ok(poolConfig.socket === null && socket.listenerCount("connect") === 0);
    }));

    await withMockPool({}, () => withFakeTimeouts(t, () => {
      const backup = mockPoolConfig({ last_connect_time: Date.now() });
      testGlobal.opt.pools.push(backup);
      testGlobal.opt.pool_ids.active = 1;
      pool.connect_pool_throttle(1, unexpectedPoolJob);
      testGlobal.opt.pool_ids.active = 0;
      t.mock.timers.tick(60 * 1000);
      assert.equal(backup.socket, null);
    }));
  });
});

describe("Malformed input and transport errors", () => {
  async function rejectedLine(text, chunkSize = text.length) {
    const logs = await poolErrors(noConnectOrJob, ({ socket, switched }) => {
      for (let start = 0; start < text.length && !socket.destroyed; start += chunkSize) {
        socket.emit("data", Buffer.from(text.slice(start, start + chunkSize)));
      }
      assert.ok(socket.destroyed === true && switched() === true);
    });
    assert.equal(logs.length, 1);
    return logs;
  }

  test("malformed pool lines and lines exceeding the 1 MiB buffer limit fail safely without leaking input", async () => {
    assertSafeLog(await rejectedLine("\u001b[31msecret\n"), /Can't parse 11-byte message from the pool/, /secret/);
    for (const ending of [ "", "\n" ]) {
      const logs = await rejectedLine("x".repeat(1024 * 1024 + 1) + ending, 65536);
      assert.match(logs[0] ?? "", /Pool message buffer limit exceeded/);
    }
  });

  poolErrorTest("a login response whose job is not an object is a malformed login job", noConnectOrJob,
    ({ socket, send }) => { send(loginResult({ id: "worker", job: "x" })); assert.equal(socket.destroyed, true); },
    (logs) => assert.match(logs.join("\n"), /Malformed login job: expected a job object/));

  testRows("a login job must name an advertised algorithm in a plain algorithm form",
    [ "rx/0", "x\u001b[2J\nERROR: forged" ], async (algo) => {
      const logs = await poolErrors({ opt: { algo_params: { "cn/gpu": { perf: 1000 }}}}, ({ socket, writes, jobs, send }) => {
        assert.deepEqual(writes[0]?.params?.algo, [ "cn/gpu" ]);
        send(loginResult({ id: "w", status: "OK", job: { algo, blob: "00".repeat(76), job_id: "1", target: "ffff0000" }}));
        assertPoolClosed({ jobs, socket, poolConfig: testGlobal.opt.pools[0] }, 0);
      });
      assert.equal(logs.join("\n").includes("\u001b"), false);
    });

  const kawpowLogin = (fields) => loginResult({
    id: "w", status: "OK", job: { algo: "kawpow", blob: "00".repeat(32), job_id: "1", target: "ffff0000", height: 1, ...fields },
  });

  poolCases("a login job's header/seed hashes must be whole-byte hex and numeric fields must fit 32-bit keys", noConnect, [
    [{ header_hash: "zz" }, false ], [{ header_hash: "11".repeat(31) }, false ], [{ header_hash: "1".repeat(65) }, false ],
    [{ seed_hash: "zz" }, false ], [{ seed_hex: "11".repeat(513) }, false ],
    [{ header_hash: "0x" + "11".repeat(32), seed_hash: "22".repeat(32) }, true ], [{ header_hash: "", seed_hash: "" }, true ],
    [{ height: 2 ** 32 }, false ], [{ height: 2 ** 40 }, false ], [{ proofsize: 2 ** 32 }, false ], [{ height: 2 ** 32 - 1 }, true ],
  ], ({ jobs, send }, [ fields, admitted ]) => {
    send(kawpowLogin(fields));
    assert.equal(jobs.length, admitted ? 1 : 0, JSON.stringify(fields));
  });

  poolErrorTest("a job that the compute core refused fails its pool once", {
    connect: false, onJob: (job) => { job.job_token = "9"; return completeMiningJob(job); },
  }, ({ socket, switched, poolConfig, send }) => {
    send(kawpowLogin());
    pool.fail_pool_job("8", "stale refusal", completeMiningJob);
    assert.equal(socket.destroyed, undefined);
    pool.fail_pool_job("9", "Compute core error: refused", completeMiningJob);
    assertFields(poolConfig, { last_job: null });
    assert.equal(socket.destroyed && switched(), true);
  }, (logs) => assert.equal(logs.filter((line) => line.includes("Compute core error: refused")).length, 1));

  poolErrorTest("socket errors log only a safe transport code", noConnectOrJob,
    ({ socket }) => socket.emit("error", Object.assign(new Error("remote private detail"), { code: "ECONNRESET" })),
    (logs) => assertSafeLog(logs, /Socket error from the pool \(ECONNRESET\)/, /remote private detail/));
});

const stratumSubscription = loginResult([[[ "mining.notify", "1" ], "080c" ], "080c", 6 ]);
const nonceTemplate = { nonce: "080c000000000000", nicehash_mask: "ffff000000000000" };
const setTarget = (target) => ({ method: "mining.set_target", params: [ target ]});
const setDifficulty = (difficulty) => ({ jsonrpc: "2.0", method: "mining.set_difficulty", params: [ difficulty ]});
const ravenParams = (target) => [ "203d", "00".repeat(32), "11".repeat(32), target, true, 4390582, "1b01e5f2" ];

function stratumTest(name, { algo, login, handshake, params, marker, state, expected }) {
  poolTest(name, { pool: { is_keepalive: true, login }, pool_time: { keepalive: 0.001 }, opt: { job: { algo }}},
    ({ writes, poolConfig, jobs, send }) => {
      assert.equal(writes[0]?.method, "mining.subscribe");
      send(...handshake, { id: null, jsonrpc: "2.0", method: "mining.notify", params, ...marker });
      assertFields(writes[1], { method: "mining.authorize", params: [ login, "x" ]});
      assertFields(poolConfig.job_state, state);
      assertFields(jobs[0], { job_id: "203d", ...expected });
      assert.equal(writes.length, 2);
    });
}

describe("Subscription authorization and early jobs", () => {
  const evrNotify = (jobId) => ({ method: "mining.notify", params: [ jobId, "00".repeat(32), "11".repeat(32), "", true, 1 ], algo: "evrprogpow" });

  testRows("MOM_PEARLHASH_LOGIN switches PearlHash pools to the login dialect", [ false, true ], (forced) =>
    withEnv({ MOM_PEARLHASH_LOGIN: forced ? "1" : undefined }, () => withConnectedPool(
      { pool: { protocol: "pearlhash" }, onJob: unexpectedPoolJob },
      ({ writes }) => assert.equal(writes[0]?.method, forced ? "login" : "mining.subscribe"))));

  poolCases("subscribe opt-out keeps Beam, Conflux, and XELIS on login requests",
    (protocol) => ({ pool: { protocol, use_subscribe: false }, onJob: unexpectedPoolJob }),
    [ "beam", "conflux", "xelis" ], ({ writes }, protocol) => {
      assert.equal(writes.length, 1, protocol);
      assertFields(writes[0], { method: "login", jsonrpc: "2.0", id: 1,
        params: { login: "wallet", pass: "x", agent: opts.agent_str, algo: [], "algo-perf": {}}}, protocol);
    });

  stratumTest("fixed KawPow pools use Raven stratum subscribe and authorize", {
    algo: "kawpow", login: "RVNwallet.rig01",
    handshake: [ loginResult([ "0a1fa6c0", "e0" ]), authorizeOk, setTarget(shareTarget) ],
    params: ravenParams(""), state: { extra_nonce: "e0", raven_target: shareTarget },
    expected: { target: shareTarget, blob: "00".repeat(32) + "00000000000000e0", nonce: "e000000000000000", nicehash_mask: "ff00000000000000" },
  });

  test("pre-authorization EVR, Verthash and Pearl jobs retain only the latest announcement and discard on auth failure or disconnect", async () => {
    for (const [ protocol, algo, control, value, job ] of [
      [ "raven", "evrprogpow", "target", shareTarget, evrNotify ],
      [ "pearlhash", "pearlhash", "difficulty", 20000, (id) => pearlNotify(id, { height: 1 }) ],
      [ "verthash", "verthash", "difficulty", 1, verthashNotify ],
    ]) {
      await withConnectedPool(fixedPool(protocol, algo), ({ writes, poolConfig, jobs, send }) => {
        assert.equal(writes[0]?.method, "mining.subscribe");
        send(subscribeOk);
        assert.equal(writes[1]?.method, "mining.authorize");
        send({ method: "mining.set_" + control, params: [ value ]}, job("old-job"), job("latest-job"));
        assert.equal(poolConfig.job_state[protocol + "_" + control], value);
        assertFields(poolConfig, { logged_in: false, bad_shares: 0 });
        assert.ok(jobs.length === 0 && poolConfig.job_state.pending_job);
        send(authorizeOk);
        assertFields(poolConfig, { logged_in: true, bad_shares: 0 });
        assert.equal(poolConfig.job_state.pending_job, undefined);
        assert.deepEqual(jobs.map((j) => j.job_id), [ "latest-job" ]);
      });
    }

    for (const [ options, job, disconnect, subscribe ] of [
      [ fixedPool("pearlhash"), pearlNotify("early", { difficulty: 20000 }), false, false ],
      [ fixedPool("pearlhash"), pearlNotify("early", { difficulty: 20000 }), true, false ],
      [ fixedPool("verthash"), verthashNotify("queued-job"), false, true ],
      [ fixedPool("raven", "evrprogpow"), evrNotify("queued-job"), true, true ],
    ]) {
      await withConnectedPool(options, ({ socket, poolConfig, jobs, send }) => {
        if (subscribe) { send(subscribeOk); }
        send(job);
        assert.ok(jobs.length === 0 && poolConfig.job_state.pending_job);
        if (disconnect) {
          socket.emit("error", new Error("reconnect"));
        } else if (subscribe) {
          send({ jsonrpc: "2.0", id: 2, error: { message: "authorization rejected" }, result: false });
        } else {
          send({ id: 2, error: null, result: false }, job);
        }
        assert.ok(poolConfig.job_state.pending_job === undefined && jobs.length === 0);
        assertFields(poolConfig, { logged_in: false, bad_shares: 0 });
      });
    }
  });

  poolTest("ordered subscribe authorization still delivers the following job once", fixedPool("verthash"), ({ poolConfig, jobs, send }) => {
    send(subscribeOk, authorizeOk);
    assert.equal(poolConfig.logged_in, true);
    send({ method: "mining.set_difficulty", params: [ 1 ]}, verthashNotify("ordered-job"));
    assert.ok(poolConfig.job_state.pending_job === undefined && jobs.length === 1);
  });
});

const confluxJob = (id, byte, target, height = "123") => ({
  jsonrpc: "2.0", method: "mining.notify", params: [ id, height, "0x" + byte.repeat(32), target ],
});

describe("Protocol inference and difficulty targets", () => {
  const headerHash = "22".repeat(32), seedHash = "11".repeat(32), params = [ "203d", seedHash, headerHash, true ];

  stratumTest("fixed Etchash pools use Eth stratum notify jobs", {
    algo: "etchash", login: "0xwallet.worker", handshake: [ stratumSubscription, setDifficulty(1), authorizeOk ],
    params, state: { extra_nonce: "080c", eth_difficulty: 1 },
    expected: { ...nonceTemplate, algo: "etchash", seed_hash: seedHash, header_hash: headerHash,
      blob: headerHash + "0000000000000c08", target: shareTarget },
  });

  const ethNotify = { jsonrpc: "2.0", id: null, method: "mining.notify", params, algo: "etchash" };
  for (const [ control, state, target ] of [
    [ setDifficulty(100), { eth_difficulty: 100 }, helper.ethDiff2Target(100) ],
    [ setTarget("0x1234"), { stratum_target: "1234", eth_target: undefined }, "1234".padStart(64, "0") ],
  ]) {
    poolTest("late Eth inference retains a preceding " + control.method,
      { pool: { use_subscribe: false }, opt: { job: {}}}, ({ poolConfig, jobs, send }) => {
        send(loginResult({ id: "worker" }), control, ethNotify);
        assert.equal(poolConfig.inferred_protocol, "eth");
        assertFields(poolConfig.job_state, state);
        assertFields(jobs[0], { target, algo: "etchash" });
      });
  }

  const checkInference = (login, inferred_protocol, credentials) => withConnectedPool(
    { ...noConnectOrJob, pool: { use_subscribe: false, ...credentials }, opt: { job: {}}},
    ({ send, poolConfig }) => {
      send(login);
      assertFields(poolConfig, { logged_in: true, inferred_protocol }, credentials?.pass ?? login.result.algo);
    });

  test("login result and password markers infer canonical protocols in field order", async () => {
    for (const algo of [ "xel/2", "xel/3", "xel/v3" ]) { await checkInference(loginResult({ id: "worker", algo }), "xelis"); }
    for (const [ pass, protocol ] of [[ "x;ALGO=KAWPOW1,etchash", "raven" ], [ "algo=kawpow1extra;octopus", "conflux" ],
      [ "x,algo=c30ctx", "cortex" ], [ "beamhash3", "beam" ]]) {
      await checkInference(loginResult({ id: "worker" }), protocol, { pass });
    }
  });

  const confluxOptions = () => ({ pool: { is_keepalive: true, login: "cfx:wallet.rig" }, opt: { job: { algo: "octopus" }}});

  poolTest("fixed Octopus pools use Conflux subscribe-only stratum jobs", confluxOptions(), ({ writes, poolConfig, jobs, send }) => {
    assert.deepEqual(writes[0], { jsonrpc: "2.0", id: 1, method: "mining.subscribe", params: [ "cfx:wallet.rig", "" ]});
    send(loginResult(true), confluxJob("job1", "22", "0x" + shareTarget, "152521905"));
    assert.ok(poolConfig.logged_in && writes.length === 1);
    assertFields(jobs[0], { submit_mode: "conflux", algo: "octopus", job_id: "job1", height: 152521905,
      header_hash: headerHash, blob: headerHash + "0000000000000000", target: shareTarget });
  });

  const decimal = "1".repeat(64), shortHex = "ab".repeat(28);
  poolCases("Conflux notify targets normalize valid decimal/hex values and reject malformed or out-of-range targets", confluxOptions, [
    [ "decimal-job", "33", decimal, BigInt(decimal).toString(16).padStart(64, "0") ],
    [ "short-hex-job", "55", "0x" + shortHex, "0".repeat(8) + shortHex ],
    ...[ "0", "01", "not-decimal", (1n << 256n).toString(), "a".repeat(64), "0x0", "0x" + "00".repeat(32) ].map((t) => [ "invalid-job", "44", t ]),
    [ "overlong-hex-job", "66", "0x" + "ab".repeat(33) ],
  ], (ctx, [ jobId, byte, target, expected ]) => {
    ctx.send(loginResult(true), confluxJob(jobId, byte, target));
    if (expected === undefined) {
      assertPoolClosed(ctx, 0, target);
      assert.equal(ctx.switched(), true, target);
      return;
    }
    assert.equal(ctx.poolConfig.logged_in, true);
    assertFields(ctx.jobs[0], { submit_mode: "conflux", target: expected });
    assert.match(ctx.jobs[0].target, /^[0-9a-f]{64}$/);
  });

  poolTest("MO login-inferred Etchash ignores stale keepalive response",
    { pool: { is_keepalive: true, pass: "x~etchash" }, pool_time: { keepalive: 60, first_job_wait: 0.001 }},
    ({ writes, poolConfig, jobs, send }) => {
      assert.ok(writes[0]?.method === "login" && poolConfig.keepalive !== null);
      send(loginResult({ id: "worker", algo: "etchash", extra_nonce: "080c" }));
      assertFields(poolConfig, { logged_in: true, inferred_protocol: "eth", keepalive: null });
      send({ jsonrpc: "2.0", id: 2, error: { message: "Authorization rejected" }, result: false }, ethNotify);
      assert.equal(poolConfig.logged_in, true);
      assertFields(jobs[0], { job_id: "203d", seed_hash: seedHash, header_hash: headerHash });
    });
});

describe("Keepalive and fixed protocol selection", () => {
  const worker = "upstream-session";
  for (const [ name, delay, result, params ] of [
    [ "carries the upstream worker id and reschedules", 20, { id: worker, extensions: [ "keepalive" ]}, { id: worker }],
    [ "omits an unavailable worker id", 10, {}, {}],
  ]) {
    poolTest("login-dialect keepalived " + name,
      { pool: { is_keepalive: true, use_subscribe: false }, onJob: unexpectedPoolJob, pool_time: { keepalive: delay / 1000 }},
      async ({ writes, poolConfig, send }) => {
        poolConfig.last_job = {};
        send(loginResult(result));
        if (result.id) { assert.equal(poolConfig.worker_id, worker); }
        await sleep(delay + 5);
        const keepalives = () => writes.filter((message) => message.method === "keepalived");
        assert.deepEqual(keepalives()[0], { jsonrpc: "2.0", id: 2, method: "keepalived", params });
        if (!result.id) { return; }
        send(authorizeOk);
        assertFields(poolConfig, { good_shares: 0, bad_shares: 0 });
        await sleep(25);
        assert.ok(keepalives().length >= 2);
      });
  }

  poolTest("subscribe-only pools do not schedule login-dialect keepalived",
    { pool: { is_keepalive: true, protocol: "eth" }, pool_time: { keepalive: 0.01 }, onJob: unexpectedPoolJob },
    async ({ writes, poolConfig }) => {
      poolConfig.last_job = {};
      assert.equal(writes[0]?.method, "mining.subscribe");
      await sleep(15);
      assert.ok(!writes.some((message) => message.method === "keepalived") && poolConfig.keepalive === null);
    });

  poolCases("pass-only Kaspa-family metadata selects the matching jobs and submit mode",
    ([ algo ]) => ({ pool: { pass: "x~" + algo, use_subscribe: false }}),
    [[ "karlsenhashv2", "kaspa" ], [ "walahash", "kaspa" ], [ "hoohash", "hoosat" ]],
    ({ poolConfig, jobs, send }, [ algo, protocol ]) => {
      send(loginResult({ id: "worker" }), { id: null, method: "mining.set_difficulty", params: [ 4.25 ]},
        { id: null, method: "mining.notify", params: [ "job", [ 1, 2, 3, 4 ], 1781909733171 ]});
      assert.equal(poolConfig.inferred_protocol, protocol, algo);
      assertFields(jobs[0], { submit_mode: protocol, algo }, algo);
    });

  const header = "54".repeat(32), bound = "7067388259113537318333190002971674063283542741642755394446115914399301849";
  stratumTest("fixed Autolykos2 pools use Ergo stratum notify jobs", {
    algo: "autolykos2", login: "9ergwallet.worker", handshake: [ stratumSubscription, authorizeOk ],
    marker: { algo: "autolykos2" }, params: [ "203d", 614400, header, "", "", 2, bound, "", true ],
    state: { extra_nonce: "080c", extra_nonce2_size: 6 },
    expected: { ...nonceTemplate, algo: "autolykos2", header_hash: header, blob: header + "0000000000000c08",
      height: 614400, ntime: "", target: "0003fffffffffffffffffffffffffffffffaeabb739abd2280eeff497a3340d9" },
  });
});

describe("Connection deadlines and TLS policy", () => {
  const minute = 60 * 1000;
  testCases([
    [ "an unanswered pool request fails over after the response deadline", minute, /No response from the pool for 60 s/ ],
    [ "a pool that stops sending data fails over after the idle deadline", 20 * minute, /No data from the pool for 20 minutes/ ],
  ], async (t, delay, reason) => {
    const errors = await captureErrorLogs(() => withMockPool({ pool_time: { first_job_wait: 3600 }},
      ({ socket, switched }) => withFakeTimeouts(t, () => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("connect");
        if (delay === 20 * minute) {
          sendLines(socket, loginResult({ id: "w" }));
          t.mock.timers.tick(19 * minute);
          sendLines(socket, { id: 2, error: null, result: { status: "KEEPALIVED" }});
        }
        t.mock.timers.tick(delay - 1);
        assert.equal(switched(), false);
        t.mock.timers.tick(1);
        assert.equal(switched(), true);
      })));
    assert.match(errors.join("\n"), reason);
  });

  test("socket connect/write errors fail over cleanly and stale timeouts spare replacement sockets", async () => {
    const errors = await captureErrorLogs(() => withMockPool({}, async ({ poolConfig, switched }) => {
      net.connect = () => { throw new Error("Native TCP connect failed"); };
      assert.doesNotThrow(() => pool.connect_pool_throttle(0, unexpectedPoolJob));
      assert.ok(poolConfig.socket === null && !switched());
      await flushImmediate(1);
      assert.equal(switched(), true);
    }));
    assert.match(errors.join("\n"), /Can't connect to the pool: "Native TCP connect failed"/);

    await withMockPool({ write: () => { throw new Error("Socket write queue exceeded 32 MiB"); } }, async ({ socket, switched }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      assert.doesNotThrow(() => socket.emit("connect"));
      await flushImmediate(1);
      assert.equal(switched() && socket.destroyed, true);
    });

    const replacementSocket = destroyableSocket();
    await withMockPool({ socket: new events.EventEmitter(), pool_time: { first_job_wait: 0.001 }}, async ({ poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig.socket = replacementSocket;
      await sleep(10);
      assert.equal(replacementSocket.destroyed, undefined);
    });
  });

  poolTest("queued pre-authorization job still requires timely authorization",
    { ...fixedPool("verthash"), pool_time: { first_job_wait: 0.005 }, onJob: unexpectedPoolJob },
    async ({ socket, poolConfig, send }) => {
      send(subscribeOk, verthashNotify("queued-job"));
      assert.ok(!poolConfig.logged_in && poolConfig.job_state.pending_job);
      await sleep(15);
      assert.ok(socket.destroyed === true && poolConfig.job_state.pending_job === undefined);
    });

  test("pool sockets retain dual-stack 1s connect budget and default TLS self-signed policy unless overridden", async (t) => {
    async function connectOptions(transports, ...endpoints) {
      const seen = [], opt = installOptions(t, { pool_time: { connect_throttle: 0 }});
      for (const transport of transports) { t.mock.method(transport, "connect", (options) => { seen.push(options); return newMockSocket(); }); }
      for (const [ port, is_tls, verification = [ undefined ] ] of endpoints) {
        const config = mockPoolConfig({ port, is_tls });
        opt.pools[0] = config;
        for (const verify of verification) {
          if (verify !== undefined) { config.tls_verify = verify; }
          pool.connect_pool_throttle(0, unexpectedPoolJob);
          config.socket = null;
        }
        await sleep(10);
        clearPoolTimers(config);
      }
      t.mock.restoreAll();
      return seen;
    }
    assert.deepEqual(await connectOptions([ net, tls ], [ 10001, false ], [ 20001, true ]), [
      { host: "pool.example", port: 10001, autoSelectFamilyAttemptTimeout: 1000 },
      { host: "pool.example", port: 20001, autoSelectFamilyAttemptTimeout: 1000, rejectUnauthorized: false },
    ]);
    assert.equal(opts.pool_create("pool.example", 443, true, "user", "x").tls_verify, false);
    const tlsSeen = await connectOptions([ tls ], [ 443, true, [ undefined, true, false ]]);
    assert.deepEqual(tlsSeen.map((entry) => entry.rejectUnauthorized), [ false, true, false ]);
  });
});

describe("Extranonce and malformed job validation", () => {
  poolCases("pool extranonce updates accept [0, 8] byte endpoints and reject out-of-range sizes",
    noConnectOrJob, [ 0, 8, -1, 9, "many", {}], ({ socket, poolConfig, send }, size) => {
      const accepted = typeof size === "number" && size >= 0 && size <= 8;
      send({ method: "mining.set_extranonce", params: [ "aabb", size ]});
      if (accepted) { assert.equal(poolConfig.job_state.extra_nonce2_size, size); }
      assert.equal(socket.destroyed, accepted ? undefined : true, String(size));
    });

  poolTest("malformed or array job params close or reject without throwing",
    { ...noConnectOrJob, pool: { logged_in: true }, pool_time: { first_job_wait: 0.001 }},
    async ({ socket, poolConfig, switched, send }) => {
      send({ method: "job", params: []});
      assert.equal(poolConfig.last_job, null);
      testGlobal.opt.pools.push(mockPoolConfig());
      testGlobal.opt.pool_ids.active = 1;
      assert.doesNotThrow(() => send({ method: "job", params: { target: "zz" }}));
      assert.ok(socket.destroyed && switched() && testGlobal.opt.pools[0].socket === null && testGlobal.opt.pool_ids.active === 1);
      await sleep(10);
    });

  poolErrorTest("malformed Conflux jobs log a redacted parser reason", {
    pool: { login: "cfx:secret-wallet.worker", pass: "secret-pass" },
    opt: { job: { algo: "octopus" }}, onJob: unexpectedPoolJob,
  }, ({ socket, switched, send }) => {
    send(loginResult(true), confluxJob("malformed-job", "44", "0"));
    assert.equal(socket.destroyed && switched(), true);
  }, (logs) => assertSafeLog(logs, /Can't process message from the pool: "Conflux target must be positive"/, /secret-wallet|secret-pass/));

  poolCases("generic PearlHash jobs default to certificate V3 and reject other versions",
    { connect: false, pool: { logged_in: true }}, [ undefined, 0, 1, 2, 3, 4 ],
    ({ socket, poolConfig, jobs, send }, version) => {
      send({ method: "job", params: { algo: "pearlhash", blob: "00", job_id: "pearl-job", pearlhash_cert_version: version }});
      const accepted = version === undefined || version === 3, label = String(version);
      assert.ok(jobs.length === (accepted ? 1 : 0) && (poolConfig.last_job === null) === !accepted, label);
      assert.equal(socket.destroyed, accepted ? undefined : true, label);
    });
});

const etchashLogin = { algo: "etchash", blob: "00".repeat(32), job_id: "login-job", target: shareTarget };
const autolykosLogin = { algo: "autolykos2", blob: "00".repeat(32), target: "ff", height: 1 };

describe("Login authorization and reconnect state", () => {
  poolErrorTest("errored login response with job does not start mining",
    { ...noConnectOrJob, pool: { login: "wallet.worker", pass: "top-secret" }},
    ({ poolConfig, send }) => {
      send({ id: 1, jsonrpc: "2.0", error: { message: "wallet.worker rejected top-secret\u001b[31m" },
        result: { id: "worker", job: autolykosLogin }});
      assert.equal(poolConfig.last_job, null);
    }, (logs) => assertSafeLog(logs, /Login to the pool failed/, /wallet|top-secret/));

  poolCases("malformed or wrong-id login jobs cannot authorize or start mining", noConnect,
    [[ 2, etchashLogin ], [ 1, { job_id: "malformed" }]], ({ poolConfig, jobs, send }, [ id, job ]) => {
      send({ id, jsonrpc: "2.0", error: null, result: { id: "worker", extra_nonce: "beef", extensions: [ "nicehash" ], job }});
      assert.equal(jobs.length, 0, job.job_id);
      assertFields(poolConfig, { logged_in: false, worker_id: undefined }, job.job_id);
      assert.equal(poolConfig.job_state.extra_nonce, undefined, job.job_id);
    });

  poolTest("pool reconnect clears transient protocol state while pre-login jobs are ignored",
    { ...noConnectOrJob, pool: { protocol: "eth" }}, ({ socket, poolConfig, switched, send }) => {
      send({ method: "job", params: autolykosLogin },
        { id: 1, jsonrpc: "2.0", error: { message: "No double login is allowed" }, result: false });
      assertFields(poolConfig, { last_job: null, logged_in: false });

      const transient = [ "inferred_protocol", "negotiated_keepalive", "negotiated_nicehash", "pending_cortex_submit_ids", "worker_id" ];
      const preserved = { last_connect_time: 12345, good_shares: 7, bad_shares: 8, donation_until: 67890 };
      for (const field of transient) { poolConfig[field] = "transient"; }
      Object.assign(poolConfig, preserved, {
        job_state: { eth_target: "1234", extra_nonce: "beef" }, last_job: { job_id: "old-job", submit_mode: "eth" },
      });
      socket.emit("error", new Error("reconnect"));
      assertRows(transient, (field) => assert.equal(poolConfig[field], undefined, field));
      assertFields(poolConfig, { ...preserved, protocol: "eth", job_state: {}, last_job: null });
      assert.equal(switched(), true);
    });
});

describe("Login metadata and PearlHash targets", () => {
  const pearlShape = { pearlhash_k: 4096, pearlhash_rank: 256 };
  const proxyJob = (job_id) => ({ job_id, header: "12".repeat(76), target: "0f".repeat(32), cert_version: 3 });
  const proxyLogin = (job) => loginResult({ id: "worker", algo: "pearlhash", job });

  test("login jobs inherit height/cert metadata, use Pearl notify parsing, and persist PearlHash proxy inference", async () => {
    await withConnectedPool(noConnect, ({ poolConfig, jobs, send }) => {
      send(loginResult({ id: "worker", height: 1799914, job: { ...etchashLogin, seed_hash: "11".repeat(32) }}));
      assertFields(jobs[0], { height: 1799914 });
      assert.equal(poolConfig.inferred_protocol, "eth");
      send({ method: "mining.notify", params: [ "notify-job", "11".repeat(32), "22".repeat(32), true ]});
      assert.equal(jobs.length, 2);
      assertFields(jobs[1], { job_id: "notify-job", algo: "etchash" });
    });

    await withConnectedPool(noConnect, ({ jobs, send }) => {
      send(loginResult({ pearlhash_cert_version: 3, job: {
        algo: "pearlhash", blob: "00".repeat(76), job_id: "pearl-login-job", ...pearlShape, target: "1".padStart(64, "0"),
      }}));
      assert.equal(jobs[0]?.pearlhash_cert_version, 3);
    });

    await withConnectedPool({ connect: false, pool: { use_subscribe: false, pearlhash_target_format: "jackpot" }}, ({ jobs, send }) => {
      const job = { algo: "pearlhash", ...proxyJob("proxy-pearl-login"), height: 42 };
      send(proxyLogin(job));
      assertFields(jobs[0], {
        algo: "pearlhash", blob: job.header, pearlhash_base_target: job.target, pearlhash_cert_version: 3,
        height: 42, submit_mode: "pearlhash", target: undefined,
      });
    });

    await withConnectedPool({ connect: false, pool: { protocol: "login" }}, ({ jobs, send }) => {
      send(proxyLogin(proxyJob("login")), { id: null, jsonrpc: "2.0", method: "job", params: proxyJob("update") });
      assert.deepEqual(jobs.map((j) => [ j.job_id, j.submit_mode ]), [[ "login", "pearlhash" ], [ "update", "pearlhash" ]]);
    });
  });

  test("PearlHash subscribe pools distinguish base and final jackpot targets", async () => {
    const target = "00000000d1b71758e219652bd3c36113404ea4a8c154c985f06f694467381d7d";
    for (const format of [ "default", "base", "jackpot" ]) {
      const jobs = [], jackpot = format === "jackpot";
      await withConnectedPool({
        pool: { protocol: "pearlhash", use_subscribe: true, ...(format === "default" ? {} : { pearlhash_target_format: format }) },
        opt: { job: { algo: "pearlhash" }},
        onJob: (job) => { jobs.push(job); return completeMiningJob({ ...job, ...pearlShape }); },
      }, ({ socket, poolConfig, send }) => {
        send({ id: 1, result: true, error: null }, { id: 2, result: true, error: null }, pearlNotify("target", { target: "0x" + target }));
        assert.ok(jobs.length === 1 && socket.destroyed !== true);
        assertFields(jobs[0], { target: jackpot ? target : undefined, pearlhash_base_target: jackpot ? undefined : target });
        assertFields(poolConfig, { logged_in: true, bad_shares: 0 });
      });
    }
  });

  poolCases("Pearl rejects malformed final jackpot targets before accepting a job", () => ({
    ...noConnectOrJob, opt: { job: { algo: "pearlhash" }},
    pool: { protocol: "pearlhash", use_subscribe: true, logged_in: true, pearlhash_target_format: "jackpot" },
  }), [ null, 0, {}, "", "0x", "not-hex", "f".repeat(65) ], (ctx, target) => {
    ctx.send(pearlNotify("invalid", { target }));
    assertPoolClosed(ctx, 0, JSON.stringify(target));
  });
});

describe("Input limits and notification metadata", () => {
  const oversizedJob = (field, size) => ({ send }) =>
    send({ method: "job", params: { algo: "cn/gpu", blob: "00", job_id: "job", target: "01", [field]: "x".repeat(size) }});

  for (const [ name, deliver, poolCfg ] of [
    [ "oversized pool line buffer closes the pool", ({ socket }) => socket.emit("data", Buffer.alloc(1024 ** 2 + 1, "a")) ],
    [ "pool line limit counts UTF-8 bytes instead of JavaScript characters", ({ socket }) => socket.emit("data", Buffer.from("é".repeat(1024 * 512 + 1))) ],
    [ "oversized generic pool-job fields close the pool", oversizedJob("backend_request", 128 * 1024 + 1), { logged_in: true }],
    [ "oversized generic pool worker IDs close the pool", oversizedJob("id", 4097), { logged_in: true }],
  ]) {
    poolTest(name, { ...noConnectOrJob, pool: poolCfg }, async (ctx) => {
      deliver(ctx);
      assert.ok(ctx.socket.destroyed && ctx.switched() && testGlobal.opt.pools[0].socket === null);
      await sleep(10);
    });
  }

  poolTest("KawPow login response id is reused for later notify jobs",
    { connect: false, pool: { pass: "~kawpow" }, pool_time: { first_job_wait: 0.001 }},
    async ({ poolConfig, jobs, send }) => {
      send(loginResult({ id: "5122080", algo: "kawpow", extra_nonce: "ff81" }), {
        method: "mining.notify", algo: "kawpow", id: null, jsonrpc: "2.0",
        params: ravenParams("0000005eb993eef1b05c00000000000000000000000000000000000000000000"),
      });
      assert.ok(poolConfig.worker_id === "5122080" && poolConfig.job_state.extra_nonce === "ff81");
      assertFields(jobs[0], { job_id: "203d", blob: "00".repeat(32) + "00000000000081ff",
        nonce: "ff81000000000000", nicehash_mask: "ffff000000000000" });
      await sleep(10);
    });
});

async function checkPendingDrain(reply) {
  let finished = false;
  const drain = pool.waitForPendingShares(250).then(() => { finished = true; });
  await flushImmediate(1);
  assert.equal(finished, false);
  reply();
  await drain;
}

describe("Share response accounting and error routing", () => {
  test("share drain awaits replies, bounds timeouts, tracks Cortex/Beam IDs, skips Iron Fish, and validates budgets", async () => {
    for (const answered of [ true, false ]) {
      await withConnectedPool(noConnectOrJob, async ({ poolConfig, send }) => {
        Object.assign(poolConfig, { last_job: { job_id: "ready" }, pending_submit_count: 1 });
        await (answered ? checkPendingDrain(() => send({ id: 3, result: true })) : pool.waitForPendingShares(25));
        assertFields(poolConfig, { pending_submit_count: answered ? 0 : 1, good_shares: answered ? 1 : 0 });
      });
    }

    await withConnectedPool(noConnectOrJob, async ({ poolConfig }) => {
      Object.assign(poolConfig, { last_job: { job_id: "ready" }, pending_cortex_submit_ids: new Set([ 73 ]) });
      await checkPendingDrain(() => poolConfig.pending_cortex_submit_ids.clear());
      Object.assign(poolConfig, { pending_submit_count: 1, socket: null });
      await pool.waitForPendingShares(0);
    });

    await withConnectedPool({ ...noConnectOrJob, pool: { protocol: "beam" }}, async ({ poolConfig, send }) => {
      poolConfig.last_job = { job_id: "job" };
      for (const nonce of [ "0000000000000001", "0000000000000002" ]) {
        pool.pool_write(0, { id: "job", method: "solution", nonce, output: "00" });
      }
      const reply = { id: "job", method: "result", code: 1 };
      await checkPendingDrain(() => {
        send({ ...reply, id: "unknown" }, reply);
        assert.ok(poolConfig.good_shares === 1 && poolConfig.pending_beam_submit_ids?.get("job") === 1);
        send(reply, reply);
      });
      assertFields(poolConfig, { pending_submit_count: 0, good_shares: 2 });
      assert.equal(poolConfig.pending_beam_submit_ids?.size, 0);
    });

    await withConnectedPool({ ...noConnectOrJob, pool: { protocol: "ironfish" }}, async ({ poolConfig }) => {
      poolConfig.last_job = { job_id: "job" };
      pool.pool_write(0, { id: 2, method: "mining.submit", body: { miningRequestId: "job" }});
      assertFields(poolConfig, { pending_ironfish_submit_count: 1, pending_submit_count: 0, response_timer: undefined });
      let finished = false;
      const drain = pool.waitForPendingShares(250).then(() => { finished = true; });
      await Promise.resolve();
      assert.equal(finished, true);
      await drain;
    });

    for (const timeout of [ -1, Number.NaN, Infinity, 5001 ]) {
      assert.throws(() => pool.waitForPendingShares(timeout), RangeError);
    }
  });

  poolErrorTest("Beam limits outstanding job IDs and resumes tracking when a reply arrives",
    { ...noConnectOrJob, pool: { protocol: "beam" }}, ({ socket, poolConfig, writes, send }) => {
      for (let id = 0; id <= 4096; ++id) { pool.pool_write(0, { id, method: "solution" }); }
      assert.ok(writes.length === 4096 && poolConfig.pending_beam_submit_ids?.size === 4096);
      send({ id: "12", method: "result", code: 1 });
      pool.pool_write(0, { id: 4096, method: "solution" });
      assert.ok(writes.length === 4097 && poolConfig.pending_beam_submit_ids?.size === 4096);
      socket.emit("error", new Error("reconnect"));
      assert.equal(poolConfig.pending_beam_submit_ids, undefined);
    }, (logs) => assert.ok(logs.some((line) => line.includes("Too many pending Beam submit job IDs"))));

  test("share accounting handles boolean, stringified ID 3, Cortex out-of-order IDs, Conflux arrays, and ignores noise", async () => {
    const checkShareResponse = (result, accepted, poolCfg, error = null) =>
      withConnectedPool({ ...noConnectOrJob, pool: poolCfg }, ({ poolConfig, send }) => {
        poolConfig.pending_submit_count = 1;
        send({ jsonrpc: "2.0", id: 3, error, result });
        assertFields(poolConfig, accepted ? { good_shares: 1, bad_shares: 0 } : { good_shares: 0, bad_shares: 1 }, JSON.stringify(result));
      });
    await checkShareResponse(false, false);
    await checkShareResponse(true, true);

    await withConnectedPool(noConnectOrJob, ({ poolConfig, send }) => {
      send({ id: 3, result: true });
      assert.equal(poolConfig.good_shares, 0);
      pool.pool_write(0, { jsonrpc: "2.0", id: 3, method: "mining.submit", params: []});
      assert.equal(poolConfig.pending_submit_count, 1);
      send({ id: 4, result: true }, { id: "unknown", result: true },
        { method: "mining.notify", id: 3, params: []}, { method: "mining.notify", id: null, params: []},
        { method: "mining.notify", params: []}, { id: null, result: true }, { id: {}, result: true });
      assertFields(poolConfig, { good_shares: 0, bad_shares: 0 });
      send({ id: "3", result: true }, { id: 3, result: true });
      assertFields(poolConfig, { good_shares: 1, bad_shares: 0 });
    });

    await withConnectedPool({ ...noConnectOrJob, pool: { protocol: "cortex" }}, ({ poolConfig, send }) => {
      poolConfig.pending_cortex_submit_ids = new Set([ 73, 74 ]);
      send(...[ 4, 72, 75, 100, "073" ].map((id) => ({ id, result: true })));
      assertFields(poolConfig, { good_shares: 0, bad_shares: 0 });
      send({ id: 74, result: [ "11".repeat(32), "", "22".repeat(32), 1 ]},
        { id: 73, result: false, error: { code: -1, message: "rejected" }}, { id: 74, result: true });
      assertFields(poolConfig, { good_shares: 1, bad_shares: 1 });
    });

    const credentials = { login: "cfx-test-user.worker", pass: "cfx-test-password" };
    const logs = await captureErrorLogs(async () => {
      for (const [ result, accepted, error, overrides ] of [
        [ true, true ], [ false, false ], [[ true ], true ], [[ false, "array rejection reason" ], false ],
        [[], false ], [[ 1 ], false ], [[ true ], false, { code: 31, message: "rpc rejection reason" }],
        [[ false, "array-reason-marker cfx-test-user.worker cfx-test-password" ], false, null, credentials ],
      ]) { await checkShareResponse(result, accepted, { protocol: "conflux", ...overrides }, error); }
    });
    assert.ok(logs.some((m) => m.includes("array rejection reason")));
    const rpcErrors = logs.filter((m) => m.includes("rpc rejection reason"));
    assert.ok(rpcErrors.length === 1 && !rpcErrors[0]?.includes("array rejection reason"));
    assertRedacted(logs, "array-reason-marker", credentials.login, credentials.pass);
  });

  poolTest("duplicate subscribe responses do not disturb pending authorization",
    { pool: { protocol: "raven", use_subscribe: true }, opt: { job: { algo: "kawpow" }}, onJob: unexpectedPoolJob },
    ({ poolConfig, send }) => {
      assert.equal(poolConfig.pending_subscribe, true);
      send({ id: 1, result: true, error: null }, { id: 1, result: { id: "mutated" }, error: null }, { id: 1, result: null, error: { code: -1 }});
      assertFields(poolConfig, { pending_subscribe: false, worker_id: undefined, pending_authorize: true });
      send({ id: 2, result: true, error: null });
      assertFields(poolConfig, { logged_in: true, pending_authorize: false });
    });

  poolErrorTest("Iron Fish nested errors accept string IDs and route unknown handshake errors",
    { ...noConnectOrJob, pool: { protocol: "ironfish", login: "ironfish-wallet", pass: "secret" }},
    ({ poolConfig, send }) => {
      for (const id of [ 1, "1" ]) {
        send({ id: 0, error: { id, message: `Iron Fish ${typeof id === "string" ? "string " : ""}login failed` }});
        assertFields(poolConfig, { logged_in: false, bad_shares: 0 });
      }
      for (let req = 0; req < 3; ++req) { pool.pool_write(0, { id: 2, method: "mining.submit", body: { miningRequestId: req }}); }
      send({ id: 0, error: { id: 2, message: "Iron Fish submit failed" }});
      assert.equal(poolConfig.bad_shares, 1);
      send({ id: 0, error: { id: "2", message: "Iron Fish string submit failed" }});
      assert.equal(poolConfig.bad_shares, 2);
      send({ id: 0, method: "mining.subscribed", error: { id: 2, message: "Iron Fish method login failed" }});
      assertFields(poolConfig, { logged_in: false, bad_shares: 2 });
      poolConfig.logged_in = true;
      send({ id: 0, method: "mining.submitted", error: { id: 1, message: "Iron Fish method submit failed" }},
        { id: 0, error: { id: 99, message: "Iron Fish unknown error ironfish-wallet secret" }});
      assert.equal(poolConfig.bad_shares, 3);
    }, (logs) => {
      assertRows([ "Login to the pool failed", "Iron Fish submit failed", "Iron Fish string submit failed", "Iron Fish method submit failed" ],
        (expected) => assert.ok(logs.some((m) => m.includes(expected)), expected));
      assertRedacted(logs, "Iron Fish unknown error", "ironfish-wallet", "secret");
    });

  poolErrorTest("Stratum object and array errors are shown with credentials redacted",
    { ...noConnectOrJob, pool: { protocol: "pearlhash", login: "pearl-wallet", pass: "pearl-secret" }},
    ({ poolConfig, send }) => {
      poolConfig.pending_submit_count = 2;
      send({ id: 3, error: { msg: "pearl-wallet rejected pearl-secret" }}, { id: 3, error: [ 23, "pearl-wallet rejected pearl-secret", null ]});
      assertFields(poolConfig, { good_shares: 0, bad_shares: 2 });
    }, (logs) => assertRedacted(logs, "rejected", "pearl-wallet", "pearl-secret"));

  minerTest("non-C29 pool jobs preserve provided blob_hex and nonceoffset", (miner) => {
    const fields = { blob_hex: "ab".repeat(11), nonceoffset: 7 };
    miner.getSetJob()({ algo: "cn/gpu", ...fields, difficulty: 1, id: "worker", job_id: "job" });
    assertFields(sentJob(miner, "job"), fields);
  });
});

describe("Earlier pool job shares", () => {
  const realSwitchPool = pool.switch_pool;
  const createMessages = require("../../miner/messages");
  const submission = require("../../miner/submission");
  const nativePool = (...algos) => ({ use_subscribe: false, extensions: [ "mo-native" ], requested_algos: algos });
  const moJob = (job_id, height, parent = "ab") => ({ method: "job", params: {
    algo: "rx/0", blob: "10108181818101" + parent.repeat(32) + "00".repeat(4), job_id,
    target: "ffffffff", height, seed_hash: "11".repeat(32) }});
  const confluxNotify = (id) => ({ algo: "octopus", method: "mining.notify", params: [ id, 100, "11".repeat(32), "0xffff" ]});
  const fishhashNotify = (id = 1) => ({ algo: "fishhash", method: "mining.notify", body: { miningRequestId: id, header: "00".repeat(180) }});
  const cortexPush = (byte) => ({ id: 0, result: [ byte.repeat(32), "00".repeat(32), "ff".repeat(32), "0x64" ]});
  const beamJob = (id, difficulty) => ({ algo: "beamhash3", id, method: "job", input: "11".repeat(32), difficulty });
  const stratumJob = (params, extra) => ({ method: "mining.notify", params, ...extra });
  const ravenJob = (id, clean, parent) => [ id, id.padEnd(64, "0"), parent, "00000000ff" + "00".repeat(27), clean, 100 ];
  const pearlProof = { plain_proof: "AQID", jackpot: "00".repeat(32), adjustment_factor: "1" };
  const cortexProof = { edges: "00000001".repeat(42) };
  const currentJob = Symbol("current pool job");
  const loginRefresh = (sendJobs) => sendJobs(moJob("a", 100), moJob("b", 100));
  const shareTest = (name, options, check) => test(name, () => withResults(options, check));

  async function withResults(options, callback) {
    await withMockPool({ ...options, pool: { logged_in: true, ...options.pool }}, async ({ socket, writes, poolConfig }) => {
      await captureLogs([ "log", "log1", "log2", "log_err" ], async (logs) => {
        let token = 0;
        const setJob = (job) => { job.job_token = String(++token); return completeMiningJob(job); };
        const { messageHandler } = createMessages({
          fs, h: helper, p: pool, opt: testGlobal.opt, submission, directive: "mine",
          test: { result: "", result_hash_hex: null, thread_tested: 0 },
          exit: () => false, isExiting: () => false, getLastJob: () => null, getAlgoParamsBenchCallback: () => null,
          restartWorkers: () => Promise.resolve(), failPoolJob: noOp, setTimeout: noOp,
        });
        pool.connect_pool_throttle(0, setJob);
        const notify = (...messages) => { sendLines(socket, ...messages); return poolConfig.last_job; };
        const sendJobs = (...messages) => messages.map((message) => notify(message));
        const checkShares = (...rows) => {
          for (const [ target, ids, proof, label ] of rows) {
            const job = target === currentJob ? poolConfig.last_job : target, before = writes.length;
            submitResult({ messageHandler }, {
              job_id: String(job?.job_id), job_token: job?.job_token, nonce: "0000000000000001", mix_hash: "22".repeat(32), ...proof,
            });
            const submitted = writes.slice(before).map(({ params, body, id }) =>
              Array.isArray(params) ? params[1] : (params ?? body)?.job_id ?? (params ?? body)?.miningRequestId ?? id);
            assert.deepEqual(submitted, ids, label);
          }
        };
        await callback({ socket, poolConfig, logs, writes, setJob, sendJobs, notify, checkShares });
      });
    });
  }

  shareTest("a refresh submits an earlier share under its own job ID and tracks one in flight", {},
    async ({ poolConfig, logs, writes, sendJobs, notify, checkShares }) => {
      const [ first ] = loginRefresh(sendJobs);
      checkShares([ first, [ "a" ]], [ first, []], [ currentJob, [ "b" ]]);
      const firstRequest = writes[0]?.id;
      assert.ok(typeof firstRequest === "number" && firstRequest !== 3 && writes[1]?.id === 3);
      notify({ id: 3, result: true }, { id: 71, result: false });
      checkShares([ first, []]);
      await checkPendingDrain(() => notify({ id: String(firstRequest), result: { status: "OK" }}, { id: firstRequest, result: false }));
      assertFields(poolConfig, { good_shares: 2, bad_shares: 0 });
      checkShares([ first, [ "a" ]]);
      assert.ok(writes[2]?.id !== firstRequest && logs.filter((l) => l.includes("Share of the earlier job accepted")).length === 1);
    });

  testRows("Beam job logs decode the packed difficulty into solutions per share",
    [[ 0x01000000, "2 H" ], [ 0x04000000, "16 H" ], [ 0x05800000, "48 H" ]], ([ difficulty, work ]) =>
      withResults({ pool: nativePool("beamhash3") }, ({ logs, notify }) => {
        notify(beamJob("1", difficulty));
        assert.equal(logs.filter((line) => line.includes(`job with ${work}/share target`)).length, 1, logs.join("\n"));
      }));

  test("new blocks, retention cap of three, wire ID reuse, and accepted=false replies bound retained login shares", async () => {
    await withResults({}, ({ sendJobs, notify, checkShares }) => {
      const [ first ] = sendJobs(moJob("a", 100), moJob("b", 101));
      checkShares([ first, []]);
      const sameChain = notify(moJob("c", 101));
      notify({ method: "job", params: { ...moJob("d", 101).params, seed_hash: "33".repeat(32) }});
      checkShares([ sameChain, []]);
      const [ priorParent ] = sendJobs(moJob("e", 101), moJob("f", 101, "cd"));
      checkShares([ priorParent, []], [ currentJob, [ "f" ]]);
    });

    await withResults({}, ({ poolConfig, sendJobs, checkShares }) => {
      const jobs = sendJobs(...[ "a", "b", "c", "d", "e", "f" ].map((id) => moJob(id, 100)));
      assert.deepEqual(poolConfig.retained_jobs.map((j) => j.job_id), [ "e", "d", "c" ]);
      checkShares([ jobs[1], []], [ jobs[2], [ "c" ]]);
    });

    await withResults({}, ({ sendJobs, notify, checkShares }) => {
      const [ first, second ] = sendJobs(moJob(1, 100), moJob("b", 100));
      const third = notify(moJob("1", 100));
      checkShares([ first, []], [ third, [ "1" ]]);
      notify(moJob("1", 100));
      checkShares([ third, []]);
      notify(moJob("c", 100));
      checkShares([ first, []], [ third, []], [ second, [ "b" ]]);
    });

    await withResults({}, ({ poolConfig, sendJobs, notify, checkShares, writes }) => {
      const [ first ] = loginRefresh(sendJobs);
      checkShares([ first, [ "a" ]]);
      notify({ id: writes[0]?.id, result: { accepted: false }});
      assertFields(poolConfig, { good_shares: 0, bad_shares: 1, retention_disabled: true });
      checkShares([ first, []]);
    });
  });

  test("CryptoNote, XELIS, seed-field, and Verthash parent-hash rules govern retained login shares", async () => {
    const checkParent = (id, initial, refresh, change, current) =>
      withResults({}, ({ sendJobs, notify, checkShares, writes }) => {
        const [ first ] = sendJobs(initial, refresh);
        checkShares([ first, [ id ]]);
        const second = notify({ id: writes[0]?.id, result: true });
        notify(change);
        checkShares([ first, []], [ second, []], ...(current === undefined ? [] : [[ currentJob, [ current ]]]));
      });
    for (const algo of [ "rx/0", "rx/2", "rx/wow", "panthera", "cn/gpu" ]) {
      const job = (id, parent) => ({ method: "job", params: { ...moJob(id, 100, parent).params, algo }});
      await checkParent("a", job("a", "ab"), job("b", "ab"), job("c", "cd"), "c");
    }
    await withResults({}, ({ sendJobs, checkShares }) => {
      const xelis = (id, bytes) => { const j = moJob(id, 100, bytes); return { ...j, params: { ...j.params, algo: "xelishashv3", blob: j.params.blob.padEnd(224, "0") }}; };
      const [ first ] = sendJobs(xelis("a", "ab"), xelis("b", "cd"));
      checkShares([ first, [ "a" ]]);
    });
    const withSeed = (id, seed) => ({ method: "job", params: { ...moJob(id, 100).params, seed_hash: undefined, seed_hex: seed.repeat(32) }});
    const verthash = (id, parent) => ({ method: "job", params: {
      algo: "verthash", job_id: id, height: 100, difficulty: 1, blob_hex: "20000000" + parent.repeat(32) + id.toString(16).padStart(88, "0"),
    }});
    await checkParent("a", moJob("a", 100), withSeed("b", "11"), withSeed("c", "22"));
    await checkParent(1, verthash(1, "11"), verthash(2, "11"), verthash(3, "22"));
  });

  test("reconnects and donation switches drop earlier job results", async () => {
    await withResults({}, ({ socket, poolConfig, setJob, sendJobs, notify, checkShares, writes }) => {
      const [ first ] = loginRefresh(sendJobs);
      checkShares([ first, [ "a" ]]);
      const firstRequestId = writes[0]?.id;
      socket.emit("error", new Error("reconnect"));
      assert.equal(poolConfig.pending_retained_share, undefined);
      checkShares([ first, []]);
      const next = Object.assign(new events.EventEmitter(), { write: (msg) => { writes.push(JSON.parse(msg)); }, destroy: noOp });
      net.connect = () => next;
      poolConfig.last_connect_time = 0;
      pool.connect_pool_throttle(0, setJob);
      poolConfig.logged_in = true;
      sendLines(next, moJob("a", 100));
      const restarted = poolConfig.last_job;
      sendLines(next, moJob("b", 100));
      checkShares([ first, []], [ restarted, [ "a" ]]);
      const secondRequestId = writes[1]?.id;
      assert.notEqual(secondRequestId, firstRequestId);
      notify({ id: firstRequestId, result: false }, { id: secondRequestId, result: false });
      sendLines(next, { id: firstRequestId, result: false }, { id: secondRequestId, result: true });
      assertFields(poolConfig, { good_shares: 1, bad_shares: 0 });
    });

    await withResults({ opt: { pool_ids: { active: 0, primary: 0, donate: 1 }}}, ({ poolConfig, setJob, sendJobs, notify, checkShares }) => {
      testGlobal.opt.pools.push(mockPoolConfig());
      const [ first, second ] = loginRefresh(sendJobs);
      testGlobal.opt.pool_ids.active = 1;
      checkShares([ first, []]);
      const inactive = notify(moJob("c", 100));
      realSwitchPool(1, setJob);
      assert.ok(testGlobal.opt.pool_ids.active === 0 && poolConfig.last_job === inactive);
      checkShares([ first, []], [ second, []], [ inactive, [ "c" ]]);
      notify(moJob("d", 100));
      checkShares([ inactive, [ "c" ]]);
    });
  });

  test("clean/malformed flags, undecodable notifies, and identity-less dialects invalidate earlier Stratum jobs", async () => {
    for (const [ protocol, algo, params ] of [
      [ "raven", "kawpow", ravenJob ],
      [ "erg", "autolykos2", (id, clean) => [ id, 100, id.padEnd(64, "0"), "", "", 2, "999", "00000001", clean ] ],
      [ "zelhash", "zelhash", (id, clean, parent) => [ id, "04000000", parent, id.padEnd(64, "0"), "00".repeat(32), "00000001", "1d00ffff", clean ] ],
      [ "verthash", "verthash", (id, clean, parent) => [ id, parent, "aa", "bb", [], "20000000", "1d00ffff", "00000001", clean ] ],
    ]) {
      await withResults(fixedPool(protocol, algo), ({ poolConfig, sendJobs, notify, checkShares, writes }) => {
        const job = (id, clean, parent = "11") => stratumJob(params(id, clean, parent.repeat(32)));
        const proof = { solution: "34" + "ff".repeat(52) };
        const [ first, second ] = sendJobs(job("a", true), job("b", false));
        checkShares([ first, [ "a" ], proof, protocol ]);
        notify({ id: writes[0]?.id, result: true }, job("c", true));
        checkShares([ second, [], proof, protocol ]);
        const third = poolConfig.last_job;
        notify(job("d", "false"));
        checkShares([ third, [], proof, protocol ], [ currentJob, [ "d" ], proof, protocol ]);
        if (protocol !== "erg") {
          const fourth = poolConfig.last_job;
          notify(job("e", false, "22"));
          checkShares([ fourth, [], proof, protocol ]);
        }
      });
    }

    await withResults(fixedPool("raven", "kawpow"), ({ sendJobs, notify, checkShares }) => {
      const raven = (id) => stratumJob(ravenJob(id, false, "11".repeat(32)));
      const [ first, second ] = sendJobs(raven("a"), raven("b"));
      notify(stratumJob([ "c", "22".repeat(32), "11".repeat(32) ]));
      checkShares([ first, []]);
      notify(raven("d"));
      checkShares([ second, []], [ currentJob, [ "d" ]]);
    });

    const eth = (id) => stratumJob([ id, "11".repeat(32), id.padEnd(64, "0"), false ]);
    await withResults(fixedPool("eth", "etchash"), ({ sendJobs, checkShares }) => {
      const [ first ] = sendJobs(eth("a"), eth("b"));
      checkShares([ first, []], [ currentJob, [ "b" ]]);
    });
    await withResults({}, ({ sendJobs, checkShares }) => {
      const [ first ] = sendJobs(moJob("a"), moJob("b"));
      checkShares([ first, []]);
    });
  });

  test("Kaspa, Hoosat, and XELIS pools retain earlier template shares until the target changes", async () => {
    for (const [ protocol, algo ] of [[ "kaspa", "karlsenhashv2" ], [ "hoosat", "hoohash" ]]) {
      await withResults({ pool: { protocol, login: protocol + ":qzwallet.mom" }, opt: { job: { algo }}},
        ({ poolConfig, sendJobs, notify, checkShares, writes }) => {
          const kaspa = (id, word) => stratumJob([ id, [ word, 2, 3, 4 ], 1781909733171 ], { id: null });
          const [ first ] = sendJobs(kaspa("1", 1), kaspa("2", 5));
          checkShares([ first, [ "1" ]]);
          assert.equal(writes.at(-1)?.method, "mining.submit");
          const second = notify({ id: writes.at(-1)?.id, result: true });
          assert.equal(poolConfig.good_shares, 1);
          notify({ id: null, method: "mining.set_difficulty", params: [ 8 ]}, kaspa("3", 6));
          checkShares([ second, []], [ currentJob, [ "3" ]]);
        });
    }
    await withResults(jobPool({ protocol: "xelis", job_state: { xelis_extra_nonce: "aa".repeat(32), xelis_public_key: "bb".repeat(32) }}, "xelishashv3"),
      ({ sendJobs, checkShares }) => {
        const xelis = (id, byte) => stratumJob([ id, "19b4f2c1e00", byte.repeat(32), "xel/v3", true ], { id: null });
        const [ first ] = sendJobs(xelis(0, "11"), xelis(1, "22"));
        checkShares([ first, [ 0 ]]);
      });
  });

  shareTest("a concurrent current-job rejection stops retention while preserving the earlier share's acceptance", {},
    ({ socket, poolConfig, logs, writes, sendJobs, notify, checkShares }) => {
      const [ first, second ] = loginRefresh(sendJobs);
      checkShares([ second, [ "b" ]]);
      notify({ id: 3, error: { message: "Low difficulty share" }});
      checkShares([ second, [ "b" ]], [ first, [ "a" ]]);
      notify({ id: 3, result: { status: "REJECTED" }}, { id: writes.at(-1)?.id, result: true }, moJob("c", 100));
      checkShares([ second, []], [ currentJob, [ "c" ]]);
      assertFields(poolConfig, { good_shares: 1, bad_shares: 2 });
      assert.equal(logs.filter((l) => l.includes("Share of the earlier job accepted")).length, 1);
      assert.equal(logs.filter((l) => l.includes("Dropping results of earlier jobs")).length, 1);
      socket.emit("error", new Error("reconnect"));
      assert.equal(poolConfig.retention_disabled, undefined);
    });

  shareTest("malformed earlier shares and missing or failed sockets leave no pending share", {},
    async ({ socket, poolConfig, logs, sendJobs, notify, checkShares }) => {
      const [ first, second ] = loginRefresh(sendJobs);
      checkShares([ first, [], { hash: undefined, mix_hash: undefined }]);
      assert.equal(poolConfig.pending_retained_share, undefined);
      checkShares([ second, [ "b" ]]);
      notify({ id: 3, result: false });
      assert.equal(poolConfig.retention_disabled, undefined);
      poolConfig.socket = null;
      checkShares([ first, []]);
      assert.equal(poolConfig.pending_retained_share, undefined);
      poolConfig.socket = socket;
      socket.write = () => { throw new Error("write failed"); };
      checkShares([ first, []]);
      assert.equal(poolConfig.pending_retained_share, undefined);
      assert.ok(logs.some((l) => l.includes("Invalid compute core message")) && logs.every((l) => !l.includes("Submitting a share of the earlier job")));
      await flushImmediate(1);
      assert.equal(poolConfig.socket, null);
    });

  shareTest("earlier-job submits and cross-dialect Conflux/Iron Fish rejections redact credentials and disable retention",
    { pool: { ...nativePool("octopus", "fishhash"), pass: "mock-secret-job-id" }, opt: { log_level: 2 }},
    async ({ poolConfig, logs, writes, sendJobs, notify, checkShares }) => {
      const pwd = "mock-secret-job-id", [ first, second ] = sendJobs(confluxNotify(pwd), confluxNotify("b"));
      checkShares([ first, [ pwd ]]);
      const firstRequest = writes[0]?.id;
      assert.notEqual(firstRequest, 3);
      checkShares([ second, [ "b" ]]);
      notify(fishhashNotify(1));
      assert.equal(poolConfig.inferred_protocol, "ironfish");
      notify({ id: firstRequest, result: [ false, "Invalid job " + pwd ]});
      assertFields(poolConfig, { good_shares: 0, bad_shares: 1, retention_disabled: true, pending_retained_share: undefined, pending_submit_count: 1 });
      notify({ id: 3, result: true }, { id: firstRequest, result: true }, confluxNotify("c"));
      assertFields(poolConfig, { pending_submit_count: 0, good_shares: 1, bad_shares: 1 });
      checkShares([ second, []]);
      assert.ok(logs.some((l) => l.includes("Share of the earlier job rejected") && l.includes('"Invalid job <redacted>"')) && logs.every((l) => !l.includes(pwd)));
    });

  shareTest("earlier-job submits and reject reasons redact login and password",
    { pool: { login: "wallet-address.rig", pass: "pool-secret" }, opt: { log_level: 2 }},
    ({ socket, poolConfig, logs, writes, sendJobs, notify, checkShares }) => {
      const login = "wallet-address.rig", share = { worker_id: login }, [ first ] = loginRefresh(sendJobs);
      poolConfig.socket = null;
      checkShares([ first, [], share ]);
      assert.equal(logs.filter((l) => l.includes("Sent to the closed pool socket: ")).length, 1);
      poolConfig.socket = socket;
      checkShares([ first, [ "a" ], share ]);
      const request = writes[0]?.id, sent = logs.filter((l) => l.includes("Sent to the pool: "));
      assert.ok(sent.length === 1 && sent[0]?.includes(`"id":${request},"method":"submit","params":{"job_id":"a",`) && sent[0].includes('"id":"<redacted>"'));
      notify({ id: request, error: { message: `Block expired for ${login} pool-secret` }});
      assert.ok(logs.some((l) => l.includes('Share of the earlier job rejected by the pool (0/1): "Block expired for <redacted> <redacted>"')));
      assert.ok(logs.every((l) => !/wallet-address|pool-secret/.test(l)));
    });

  shareTest("a current Conflux rejection disables retention after a native switch to Iron Fish",
    { pool: nativePool("octopus", "fishhash") }, ({ poolConfig, writes, sendJobs, notify, checkShares }) => {
      const [ first ] = sendJobs(confluxNotify("a"), confluxNotify("b"));
      checkShares([ first, [ "a" ]], [ currentJob, [ "b" ]]);
      notify(fishhashNotify(1), { id: 3, result: [ false, "Low difficulty share" ]});
      assertFields(poolConfig, { pending_submit_count: 0, bad_shares: 1, retention_disabled: true });
      notify({ id: writes[0]?.id, result: true });
      assert.equal(poolConfig.good_shares, 1);
    });

  for (const switchBack of [ false, true ]) {
    shareTest(`JSON-RPC share errors route separately from Iron Fish errors ${switchBack ? "after switching back" : "while active"}`,
      { pool: nativePool("rx/0", "fishhash") }, ({ poolConfig, sendJobs, notify, checkShares, writes }) => {
        const [ first ] = loginRefresh(sendJobs);
        checkShares([ first, [ "a" ]], [ currentJob, [ "b" ]]);
        const retainedId = writes[0]?.id;
        assert.equal(retainedId, 73);
        notify(fishhashNotify(1), ...(switchBack ? [ moJob("c", 100) ] : []));
        const error = { id: "1", message: "Iron Fish subscription failed" };
        notify({ id: retainedId, error }, { id: 3, error });
        assert.equal(poolConfig.pending_retained_share?.id, retainedId);
        assertFields(poolConfig, { logged_in: switchBack, pending_submit_count: 1, bad_shares: 0, retention_disabled: undefined });
        for (const id of [ 3, retainedId ]) { notify({ jsonrpc: "2.0", id, error: { code: -32602, id, message: "Invalid submission" }}); }
        assertFields(poolConfig, { pending_retained_share: undefined, pending_submit_count: 0, bad_shares: 2, retention_disabled: true });
      });
  }

  const password = "native-submit-password", description = `delayed share failure ${password}`;
  for (const { source, secondId, work, proof, accepted, noise, rejected, postNoise } of [
    {
      source: "beamhash3", secondId: "login", work: (id) => beamJob(id, 1), proof: { solution: "00".repeat(104) },
      accepted: { id: "81", method: "result", code: 1 },
      noise: () => [
        { id: "login", method: "result", code: 2, description },
        { id: "81", method: "result", code: 0, nonceprefix: "aabb" },
        { id: "99", method: "result", code: 2, description },
      ],
      postNoise: (poolConfig) => assert.equal(poolConfig.job_state.beam_nonceprefix, undefined),
      rejected: () => [{ id: "login", method: "result", code: 2, description }, { id: "login", method: "result", code: 2, description }],
    },
    {
      source: "fishhash", secondId: 82, work: fishhashNotify, proof: {},
      accepted: { id: 0, method: "mining.submitted", body: { result: true }},
      noise: (retainedId) => [
        { id: 2, error: { message: description }}, { id: 0, method: "mining.submitted", body: { result: "invalid" }},
        { id: 0, method: "mining.subscribed", error: { id: 2, message: description }}, { id: retainedId, error: { id: 1, message: description }},
      ],
      rejected: (retainedId) => { const error = { id: "2", message: description }; return [{ id: retainedId, error }, { id: 3, error }]; },
    },
  ]) {
    shareTest(`delayed ${source} share outcomes apply after a native switch to login`,
      { pool: { ...nativePool(source, "rx/0"), pass: password }, opt: { log_level: 2 }},
      ({ poolConfig, logs, sendJobs, notify, checkShares }) => {
        const round = (id) => {
          notify(work(id));
          checkShares([ currentJob, [ id ], proof ]);
          const [ earlier ] = loginRefresh(sendJobs);
          assert.equal(poolConfig.inferred_protocol, "login");
          checkShares([ earlier, [ "a" ]]);
          return poolConfig.pending_retained_share?.id;
        };
        const firstRetained = round(81);
        notify(...noise(firstRetained));
        postNoise?.(poolConfig);
        assertFields(poolConfig, { logged_in: true, good_shares: 0, bad_shares: 0 });
        notify(accepted, accepted);
        assertFields(poolConfig, { good_shares: 1, retention_disabled: undefined });
        notify({ id: firstRetained, result: { status: "OK" }});

        const retainedId = round(secondId);
        assert.notEqual(retainedId, undefined);
        checkShares([ currentJob, [ "b" ]]);
        notify(...rejected(retainedId));
        assertFields(poolConfig, { good_shares: 2, bad_shares: 1, retention_disabled: true, pending_submit_count: 1 });
        assert.equal(poolConfig.pending_retained_share?.id, retainedId);
        notify({ id: retainedId, result: true }, { id: 3, result: true });
        assertFields(poolConfig, { good_shares: 4, bad_shares: 1 });
        assertRedacted(logs, "delayed share failure", password);
      });
  }

  test("PearlHash earlier shares preserve proof encoding, drop across cert switches, and check parent hashes", async () => {
    await withResults(fixedPool("pearlhash"), ({ writes, sendJobs, checkShares }) => {
      const job = (id, encoding) => pearlNotify(id, { height: 100, difficulty: 1, proof_encodings: [ encoding ]});
      const [ first ] = sendJobs(job("a", "gzip"), job("b", "none"));
      checkShares([ first, [ "a" ], pearlProof ], [ currentJob, [ "b" ], pearlProof ]);
      assert.equal(writes[0]?.params?.proof_encoding, "gzip");
      assertFields(writes[1]?.params, { proof_encoding: undefined, plain_proof: pearlProof.plain_proof });
    });

    await withResults(fixedPool("pearlhash"), ({ sendJobs, notify, checkShares }) => {
      const parent = "02000000" + "11".repeat(104);
      const link = crypto.createHash("sha256").update(crypto.createHash("sha256").update(Buffer.from(parent, "hex")).digest()).digest("hex");
      const v4Header = "02000000" + link + "00".repeat(40);
      const job = (id, version) => pearlNotify(id, {
        height: 100, difficulty: 1, cert_version: version,
        ...(version === 4 ? { header: v4Header, ancestor_headers: [ parent ], target: "01" } : {}),
      });
      const [ v3, v4 ] = sendJobs(job("a", 3), job("b", 4));
      checkShares([ v3, [], pearlProof ]);
      const lateV4 = notify(job("c", 4));
      checkShares([ v4, [ "b" ], pearlProof ]);
      notify(job("d", 3));
      checkShares([ lateV4, [], pearlProof ], [ currentJob, [ "d" ], pearlProof ]);
    });

    await withResults(fixedPool("pearlhash"), ({ poolConfig, sendJobs, notify, checkShares }) => {
      const job = (id, parent, rest) => ({ method: "job", params: {
        job_id: id, header: "02000000" + parent.repeat(32) + rest.repeat(40), target: "0f".repeat(32), cert_version: 3,
      }});
      const [ first ] = sendJobs(job("a", "ab", "01"), job("b", "ab", "02"));
      checkShares([ first, [ "a" ], pearlProof ]);
      const second = poolConfig.last_job;
      notify(job("c", "cd", "02"));
      checkShares([ second, [], pearlProof ], [ currentJob, [ "c" ], pearlProof ]);
    });
  });

  test("Cortex earlier shares use distinct out-of-order IDs and undecodable pushes clear retention", async () => {
    await withResults(fixedPool("cortex", "c30"), ({ poolConfig, logs, writes, sendJobs, notify, checkShares }) => {
      const [ first ] = sendJobs(cortexPush("aa"), cortexPush("bb"));
      checkShares([ currentJob, [ "0x" + "bb".repeat(32) ], cortexProof ], [ first, [ "0x" + "aa".repeat(32) ], cortexProof ]);
      const currentRequest = writes[0]?.id, firstRequest = writes[1]?.id;
      assert.notEqual(currentRequest, firstRequest);
      checkShares([ first, [], cortexProof ]);
      notify({ id: firstRequest, result: true }, { id: currentRequest, result: false });
      assertFields(poolConfig, { good_shares: 1, bad_shares: 1 });
      assert.ok(logs.some((l) => l.includes("Share of the earlier job accepted")));
      checkShares([ first, [ "0x" + "aa".repeat(32) ], cortexProof ]);
    });

    await withResults(fixedPool("cortex", "c30"), ({ poolConfig, sendJobs, notify, checkShares }) => {
      const [ first, second ] = sendJobs(cortexPush("aa"), cortexPush("bb"));
      notify({ id: "0", result: []});
      assert.equal(poolConfig.last_job, second);
      checkShares([ first, [], cortexProof ]);
      notify(cortexPush("cc"));
      checkShares([ second, [], cortexProof ], [ currentJob, [ "0x" + "cc".repeat(32) ], cortexProof ]);
    });
  });

  shareTest("zero pending Iron Fish submits do not swallow a later dialect authorize error",
    { pool: { extensions: [ "mo-native" ], requested_algos: [ "fishhash", "kawpow" ]}},
    ({ poolConfig, logs, notify, checkShares }) => {
      const kawpowNotify = { algo: "kawpow", method: "mining.notify", params: [ "k1", "11".repeat(32), "22".repeat(32), "00000000ff" + "00".repeat(27), false, 100 ]};
      notify(fishhashNotify(1), kawpowNotify);
      assertFields(poolConfig, { inferred_protocol: "raven", pending_ironfish_submit_count: 0 });
      poolConfig.pending_authorize = true;
      notify({ id: 2, error: { id: 2, message: "Authorize failed" }});
      assertFields(poolConfig, { pending_authorize: false, logged_in: false, bad_shares: 0 });
      assert.ok(logs.some((l) => l.includes("Login to the pool failed") && l.includes("Authorize failed")));

      poolConfig.logged_in = true;
      notify(fishhashNotify(1));
      checkShares([ currentJob, [ 1 ]]);
      assert.equal(poolConfig.pending_ironfish_submit_count, 1);
      notify(kawpowNotify);
      poolConfig.pending_authorize = true;
      notify({ id: 2, error: { id: 2, message: "Late fishhash reject" }});
      assertFields(poolConfig, { pending_ironfish_submit_count: 0, bad_shares: 1, pending_authorize: true, logged_in: true });
    });

  shareTest('an Epic earlier-job share answered "ok" or "blockfound" counts as accepted and keeps retention on',
    fixedPool("epic", "progpow"), ({ poolConfig, logs, writes, sendJobs, notify, checkShares }) => {
      const epic = (job_id) => ({ id: "Stratum", jsonrpc: "2.0", method: "job", params: {
        algorithm: "progpow", height: 3854223, job_id, pre_pow: "ab".repeat(100), difficulty: [[ "progpow", 75000000 ]],
      }});
      const [ first ] = sendJobs(epic(4), epic(5));
      for (const [ index, reply ] of [ "ok", "blockfound - " + "cd".repeat(32) ].entries()) {
        checkShares([ first, [ 4 ]]);
        notify({ id: writes.at(-1)?.id, jsonrpc: "2.0", method: "submit", result: reply, error: null });
        assertFields(poolConfig, { bad_shares: 0, good_shares: index + 1, retention_disabled: undefined });
      }
      assert.equal(logs.filter((l) => l.includes("Share of the earlier job accepted")).length, 2);
    });
});
