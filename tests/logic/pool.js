"use strict";

const s = require("./support");
const {
  describe, test, events, tls, opts, helper, pool, noOp, loadMinerWithStubs,
  mockPoolConfig, mockPoolOptions, clearPoolTimers, withMockPool, unexpectedPoolJob, sendLines,
} = s;
/** @type {typeof import("node:assert/strict")} */
const assert = s.assert;
/** @type {(job: PoolJob) => MiningJob} */
const completeMiningJob = s.completeMiningJob;
const testGlobal = /** @type {{opt: ReturnType<typeof mockPoolOptions>}} */
  (/** @type {unknown} */ (globalThis));
/** @typedef {import("node:events").EventEmitter & {
 *   write?: (message: string) => void, destroy?: () => void, destroyed?: boolean
 * }} PoolMockSocket */

// Pool deadlines are minutes long; drive them with node:test's fake setTimeout. Real timers return
// before withMockPool's cleanup, and the reset discards any fake timer still pending.
/** @param {import("node:test").TestContext} t @param {() => void} callback */
function withFakeTimeouts(t, callback) {
  t.mock.timers.enable({ apis: [ "setTimeout" ]});
  try {
    callback();
  } finally {
    t.mock.timers.reset();
  }
}

/** @param {PoolJob} job @returns {MiningJob} */
function keepMiningJob(job) { return completeMiningJob(job); }

/** @param {PoolJob[]} jobs @returns {(job: PoolJob) => MiningJob} */
function recordJobs(jobs) {
  return (job) => {
    jobs.push(job);
    return keepMiningJob(job);
  };
}

/** @returns {PoolMockSocket} */
function newMockSocket() {
  const socket = /** @type {PoolMockSocket} */ (new events.EventEmitter());
  socket.write = () => undefined;
  socket.destroy = () => undefined;
  return socket;
}

/** @param {() => unknown} run @returns {Promise<string[]>} the pool error logs written while `run` ran */
async function captureErrorLogs(run) {
  const previousLogError = helper.log_err;
  /** @type {string[]} */
  const logs = [];
  helper.log_err = (message) => logs.push(message);
  try {
    await run();
  } finally {
    helper.log_err = previousLogError;
  }
  return logs;
}

/** Options for a pool that is both active and primary, with rx/0 on the CPU. */
const donationPoolOpts = () => ({
  pool_ids: { active: 1, primary: 1, donate: 0 }, job: { algo: null }, algo_params: { "rx/0": { dev: "cpu", perf: 1 }},
});

describe("Wire logging and credential redaction", () => {
  test("pool debug logs redact credentials without changing wire messages", () => {
    const previousOpt = testGlobal.opt;
    const previousLog2 = helper.log2;
    /** @type {string[]} */
    const writes = [];
    /** @type {string[]} */
    const logs = [];
    testGlobal.opt = mockPoolOptions({
      pool: {
        login: "wallet.worker", pass: "top-secret",
        socket: {
          write: (message) => {
            writes.push(message);
            return true;
          },
        },
      },
      opt: { log_level: 2 },
    });
    helper.log2 = (message) => logs.push(message);
    try {
      pool.pool_write(0, {
        id: 2, method: "mining.authorize",
        params: [ "wallet", "worker", "top-secret", "wallet.worker rejected top-secret\u001b[31m" ],
      });
    } finally {
      helper.log2 = previousLog2;
      clearPoolTimers(testGlobal.opt.pools[0]);
      testGlobal.opt = previousOpt;
    }
    assert.equal(writes[0],
      '{"id":2,"method":"mining.authorize","params":["wallet","worker","top-secret",' +
    '"wallet.worker rejected top-secret\\u001b[31m"]}\n');
    assert.equal(logs.length, 1);
    assert.ok(logs[0]);
    assert.doesNotMatch(logs[0], /wallet|top-secret/);
    assert.equal(logs[0].includes(String.fromCharCode(27)), false);
    assert.match(logs[0], /<redacted>/);
  });

  test("pool debug logs redact Pearl proof bodies without changing wire messages", () => {
    const previousOpt = testGlobal.opt;
    const previousLog2 = helper.log2;
    /** @type {string[]} */
    const writes = [];
    /** @type {string[]} */
    const logs = [];
    testGlobal.opt = mockPoolOptions({
      pool: { socket: { write: (message) => { writes.push(message); return true; } }},
      opt: { log_level: 2 },
    });
    helper.log2 = (message) => logs.push(message);
    try {
      pool.pool_write(0, {
        id: 3, method: "mining.submit",
        params: { job_id: "job", plain_proof: "proof-payload", proof_encoding: "gzip" },
      });
    } finally {
      helper.log2 = previousLog2;
      clearPoolTimers(testGlobal.opt.pools[0]);
      testGlobal.opt = previousOpt;
    }
    assert.equal(writes[0], '{"id":3,"method":"mining.submit","params":{"job_id":"job",' +
    '"plain_proof":"proof-payload","proof_encoding":"gzip"}}\n');
    assert.equal(logs.length, 1);
    assert.doesNotMatch(logs[0] || "", /proof-payload/);
    assert.match(logs[0] || "", /"plain_proof":"<redacted>"/);
  });

  test("pool debug logs redact credentials embedded in object keys", async () => {
    const previousLog2 = helper.log2;
    /** @type {string[]} */
    const logs = [];
    const password = 'top-"secret"\n';
    const hostileKey = `prl.wallet.rig rejected ${password}`;
    const message = { id: 1, result: { [hostileKey]: { [password]: "prl.wallet named-worker rig rejected" }}};
    helper.log2 = (value) => logs.push(value);
    try {
      await withMockPool({
        pool: { login: "prl.wallet.rig", worker: "named-worker", pass: password },
        opt: { log_level: 2 },
      }, async ({ socket }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("connect");
        socket.emit("data", Buffer.from(JSON.stringify(message) + "\n"));
      });
    } finally {
      helper.log2 = previousLog2;
    }
    const received = logs.find((value) => value.includes("Got from the pool:"));
    assert.ok(received);
    assert.doesNotMatch(received, /prl|wallet|rig|top|secret|named-worker/);
    assert.match(received, /<redacted>/);
    assert.ok(Object.hasOwn(message.result, hostileKey));
    assert.ok(Object.hasOwn(message.result[hostileKey], password));
  });

  test("pool debug logging tolerates deeply nested input", async () => {
    const previousLog2 = helper.log2;
    /** @type {string[]} */
    const logs = [];
    const depth = 10000;
    const message = '{"next":'.repeat(depth) + "null" + "}".repeat(depth) + "\n";
    helper.log2 = (value) => logs.push(value);
    try {
      await withMockPool({ opt: { log_level: 2 }}, async ({ socket }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("connect");
        assert.doesNotThrow(() => socket.emit("data", Buffer.from(message)));
      });
    } finally {
      helper.log2 = previousLog2;
    }
    assert.ok(logs.some((value) => value.includes("<unprintable pool JSON>")));
  });

  test("short credentials are redacted only at text boundaries", () => {
    const previousOpt = testGlobal.opt;
    const previousLog2 = helper.log2;
    /** @type {string[]} */
    const logs = [];
    testGlobal.opt = mockPoolOptions({ pool: { login: "u", pass: "x", socket: { write: noOp }}, opt: { log_level: 2 }});
    helper.log2 = (message) => logs.push(message);
    try {
      pool.pool_write(0, { id: 1, error: "rejected x", note: "extranonce" });
    } finally {
      helper.log2 = previousLog2;
      clearPoolTimers(testGlobal.opt.pools[0]);
      testGlobal.opt = previousOpt;
    }
    assert.ok(logs[0]);
    assert.doesNotMatch(logs[0], /rejected x/);
    assert.match(logs[0], /rejected <redacted>/);
    assert.match(logs[0], /extranonce/);
  });
});

describe("Failover and donation eligibility", () => {
  test("backup reactivation preserves numeric pool IDs", (t) => {
    const previousOpt = testGlobal.opt;
    const restored = { algo: "cn/0", dev: "cpu", job_id: "backup" };
    testGlobal.opt = mockPoolOptions();
    testGlobal.opt.pools.push(mockPoolConfig({ last_job: restored }));
    /** @type {PoolJob | null} */
    let selected = null;
    t.after(() => { testGlobal.opt = previousOpt; });
    pool.switch_pool(0, /** @param {PoolJob} job */ (job) => {
      selected = job;
      assert.ok(typeof job.algo === "string");
      return keepMiningJob(job);
    });
    assert.equal(testGlobal.opt.pool_ids.active, 1);
    assert.equal(selected, restored);
  });

  test("failover skips a stored backup job that set_job rejects", () => {
    const previousOpt = testGlobal.opt;
    const previousLogError = helper.log_err;
    /** @type {string[]} */
    const logs = [];
    helper.log_err = (message) => logs.push(message);
    testGlobal.opt = mockPoolOptions();
    testGlobal.opt.pools.push(
      mockPoolConfig({ last_job: { algo: "rx/0", job_id: "bad" }}),
      mockPoolConfig({ last_job: { algo: "cn/0", job_id: "good" }}),
    );
    /** @type {unknown[]} */
    const tried = [];
    try {
      pool.switch_pool(0, /** @param {PoolJob} job */ (job) => {
        tried.push(job.job_id);
        if (job.job_id === "bad") { throw new Error("Invalid rx/0 job blob"); }
        return keepMiningJob(job);
      });
      assert.deepEqual(tried, [ "bad", "good" ]);
      assert.equal(testGlobal.opt.pool_ids.active, 2);
      assert.equal(testGlobal.opt.pools[1]?.last_job, null);
      assert.match(logs.join("\n"), /Can't use the stored pool job: "Invalid rx\/0 job blob"/);
    } finally {
      helper.log_err = previousLogError;
      testGlobal.opt = previousOpt;
    }
  });

  test("pool failover skips a donation pool at any index", (t) => {
    const previousOpt = testGlobal.opt;
    testGlobal.opt = mockPoolOptions({ opt: { pool_ids: { active: 0, primary: 0, donate: 1 }}});
    testGlobal.opt.pools.push(mockPoolConfig(), mockPoolConfig({ socket: {}}));
    t.after(() => { testGlobal.opt = previousOpt; });
    pool.switch_pool(0, /** @param {PoolJob} job */ (job) => {
      assert.ok(typeof job.algo === "string");
      return keepMiningJob(job);
    });
    assert.equal(testGlobal.opt.pool_ids.active, 2);
  });

  test("losing the active pool with no alive replacement pauses the workers", () => {
    const previousOpt = testGlobal.opt;
    const previousMessageWorkers = helper.messageWorkers;
    /** @type {unknown[]} */
    const messages = [];
    helper.messageWorkers = (message) => {
      messages.push(message);
      return [];
    };
    testGlobal.opt = mockPoolOptions();
    // A backup that is already connecting but has no job yet.
    testGlobal.opt.pools.push(mockPoolConfig({ socket: {}}));
    try {
      pool.switch_pool(0, unexpectedPoolJob);
      assert.equal(testGlobal.opt.pool_ids.active, 1);
      assert.deepEqual(messages, [{ type: "pause" }]);
    } finally {
      helper.messageWorkers = previousMessageWorkers;
      testGlobal.opt = previousOpt;
    }
  });

  test("donation jobs outside the advertised capability map are refused", async () => {
    await withMockPool({
      pool: { donation_until: Infinity, algo_params: { "rx/0": { dev: "cpu", perf: 1 }}},
      pool_time: { close_wait: 0.001 },
      opt: donationPoolOpts(),
    }, async ({ socket }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      socket.emit("data", Buffer.from(
        '{"id":1,"error":null,"result":{"id":"w","job":' +
      '{"algo":"etchash","blob":"00","job_id":"1","target":"01"}}}\n'
      ));
      assert.equal(socket.destroyed, true);
    });
  });

  test("pool jobs canonicalize alias and configured algorithms before target work", async () => {
    const kawpowTarget = "00000000117edbe19772d0000000000000000000000000000000000000000000";
    for (const { job, configuredAlgo, expectedAlgo } of [
      {
        job: { algo: "kawpow1", blob: "00", job_id: "kawpow-alias", target: kawpowTarget },
        configuredAlgo: "kawpow", expectedAlgo: "kawpow",
      },
      {
        job: { algo: "cuckaroo", blob: "00", job_id: "cuckaroo-alias", target: "ffffffff" },
        configuredAlgo: null, expectedAlgo: "c29",
      },
      { job: { blob: "00", job_id: "fallback", target: kawpowTarget }, configuredAlgo: "kawpow",
        expectedAlgo: "kawpow" },
    ]) {
    /** @type {PoolJob | undefined} */
      let received;
      await withMockPool({ pool: { logged_in: true }, opt: { job: { algo: configuredAlgo }}}, async ({ socket }) => {
        pool.connect_pool_throttle(0, /** @param {PoolJob} next */ (next) => {
          received = next;
          return keepMiningJob(next);
        });
        socket.emit("data", Buffer.from(JSON.stringify({ method: "job", params: job }) + "\n"));
      });
      assert.ok(received);
      assert.equal(received.algo, expectedAlgo);
    }
  });

  test("MoneroOcean login jobs canonicalize cuckaroo before mining starts", async () => {
  /** @type {PoolJob | undefined} */
    let received;
    await withMockPool({}, async ({ socket }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} next */ (next) => {
        received = next;
        return keepMiningJob(next);
      });
      socket.emit("data", Buffer.from(JSON.stringify({
        id: 1,
        error: null,
        result: { id: "worker", job: { algo: "cuckaroo", blob: "00", job_id: "initial-cuckaroo", target: "ffffffff" }},
      }) + "\n"));
    });
    assert.ok(received);
    assert.equal(received.algo, "c29");
  });

  test("an active donation pool returns to the primary after unsupported work", async () => {
    const primaryJob = { algo: "rx/0", dev: "cpu", job_id: "primary" };
    /** @type {PoolJob | null} */
    let restoredJob = null;
    await withMockPool({
      pool: { donation_until: Infinity, algo_params: { "rx/0": { dev: "cpu", perf: 1 }}},
      pool_time: { close_wait: 0.001 },
      opt: {
        pool_ids: { active: 0, primary: 1, donate: 0 },
        job: { algo: null },
        algo_params: { "rx/0": { dev: "cpu", perf: 1 }},
      },
    }, async ({ socket }) => {
      testGlobal.opt.pools.push(mockPoolConfig({ last_job: primaryJob }));
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        restoredJob = job;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      socket.emit("data", Buffer.from(
        '{"id":1,"error":null,"result":{"id":"w","job":' +
      '{"algo":"etchash","blob":"00","job_id":"1","target":"01"}}}\n'
      ));
      assert.equal(testGlobal.opt.pool_ids.active, 1);
      assert.equal(restoredJob, primaryJob);
    });
  });
});

describe("Socket chunks and donation connection windows", () => {
  test("pool chunk stops after unsupported donation work closes its socket", async () => {
    await withMockPool({
      pool: { logged_in: true, donation_until: Date.now() + 10000, algo_params: { "rx/0": { dev: "cpu", perf: 1 }}},
      opt: {
        pool_ids: { active: 1, primary: 1, donate: 0 }, job: { algo: null },
        algo_params: { "rx/0": { dev: "cpu", perf: 1 }},
      },
    }, async ({ socket, poolConfig }) => {
      testGlobal.opt.pools.push(mockPoolConfig());
      /** @type {Array<string | number | undefined>} */
      const jobs = [];
      pool.connect_pool_throttle(0, (job) => {
        jobs.push(job.job_id);
        return keepMiningJob(job);
      });
      socket.emit("data", Buffer.from(
        JSON.stringify({ method: "job", params: {
          algo: "etchash", blob: "00", job_id: "unsupported", target: "ffffffff",
        }}) + "\n" +
      JSON.stringify({ id: 1, error: null, result: { id: "worker", job: {
        algo: "rx/0", blob: "00", job_id: "after-close", target: "ffffffff",
      }}}) + "\n"
      ));
      assert.equal(socket.destroyed, true);
      assert.equal(poolConfig.socket, null);
      assert.equal(poolConfig.logged_in, false);
      assert.equal(testGlobal.opt.pool_ids.active, 1);
      assert.deepEqual(jobs, []);
    });
  });

  test("pool chunk stops after its socket is replaced", async () => {
    await withMockPool({ pool: { logged_in: true }}, async ({ socket, poolConfig }) => {
      const replacement = /** @type {PoolMockSocket} */ (new events.EventEmitter());
      replacement.destroy = function() { this.destroyed = true; };
      /** @type {Array<string | number | undefined>} */
      const jobs = [];
      pool.connect_pool_throttle(0, (job) => {
        jobs.push(job.job_id);
        if (job.job_id === "first") { poolConfig.socket = replacement; }
        return keepMiningJob(job);
      });
      const line = (/** @type {string} */ job_id) => JSON.stringify({ method: "job", params: {
        algo: "rx/0", blob: "00", job_id, target: "ffffffff",
      }}) + "\n";
      const tail = line("old-remainder");
      socket.emit("data", Buffer.from(line("first") + line("old-complete") + tail.slice(0, -5)));
      socket.emit("data", Buffer.from(tail.slice(-5)));
      socket.emit("end");
      assert.deepEqual(jobs, [ "first" ]);
      assert.equal(poolConfig.socket, replacement);
      assert.equal(replacement.destroyed, undefined);
      assert.equal(poolConfig.last_job?.job_id, "first");
    });
  });

  test("pool chunk preserves valid lines and a fragmented remainder", async () => {
    await withMockPool({ pool: { logged_in: true }}, async ({ socket, poolConfig }) => {
    /** @type {Array<string | number | undefined>} */
      const jobs = [];
      pool.connect_pool_throttle(0, (job) => {
        jobs.push(job.job_id);
        return keepMiningJob(job);
      });
      const line = (/** @type {string} */ job_id) => JSON.stringify({ method: "job", params: {
        algo: "rx/0", blob: "00", job_id, target: "ffffffff",
      }}) + "\n";
      const tail = line("third");
      socket.emit("data", Buffer.from(line("first") + line("second") + tail.slice(0, -5)));
      assert.deepEqual(jobs, [ "first", "second" ]);
      socket.emit("data", Buffer.from(tail.slice(-5)));
      assert.deepEqual(jobs, [ "first", "second", "third" ]);
      assert.equal(poolConfig.socket, socket);
      assert.equal(socket.destroyed, undefined);
      assert.equal(poolConfig.last_job?.job_id, "third");
    });
  });

  test("an expired donation window does not open a pool connection", async () => {
    await withMockPool({
      pool: { donation_until: 0, algo_params: { "rx/0": { dev: "cpu", perf: 1 }}},
      opt: donationPoolOpts(),
    }, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      assert.equal(poolConfig.socket, null);
      assert.equal(socket.listenerCount("connect"), 0);
    });
  });

  test("late donation work after window expiry returns to primary without an error", async (t) => {
    const primaryJob = { algo: "rx/0", dev: "cpu", job_id: "primary" };
    const previousLogError = helper.log_err;
    /** @type {string[]} */
    const errors = [];
    helper.log_err = (message) => errors.push(message);
    t.after(() => { helper.log_err = previousLogError; });
    await withMockPool({
      pool: { donation_until: Infinity, algo_params: { "rx/0": { dev: "cpu", perf: 1 }}},
      pool_time: { close_wait: 0.001 },
      opt: { pool_ids: { active: 0, primary: 1, donate: 0 }, job: { algo: null }},
    }, async ({ socket, poolConfig }) => {
      testGlobal.opt.pools.push(mockPoolConfig({ last_job: primaryJob }));
      /** @type {PoolJob[]} */
      const jobs = [];
      pool.connect_pool_throttle(0, recordJobs(jobs));
      socket.emit("connect");
      poolConfig.donation_until = 0;
      poolConfig.logged_in = true;
      socket.emit("data", Buffer.from(JSON.stringify({ method: "job", params: {
        algo: "rx/0", blob: "00", job_id: "late", target: "ffffffff",
      }}) + "\n"));
      assert.equal(testGlobal.opt.pool_ids.active, 1);
      assert.deepEqual(jobs, [ primaryJob ]);
      assert.deepEqual(errors, []);
    });
  });

  test("a throttled donation connection rechecks the window before opening", async (t) => {
    const now = Date.now();
    await withMockPool({
      pool: { donation_until: now + 1000, last_connect_time: now, algo_params: { "rx/0": { dev: "cpu", perf: 1 }}},
      opt: donationPoolOpts(),
    }, async ({ socket, poolConfig }) => withFakeTimeouts(t, () => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig.donation_until = 0;
      t.mock.timers.tick(60 * 1000);
      assert.equal(poolConfig.socket, null);
      assert.equal(socket.listenerCount("connect"), 0);
    }));
  });

  test("a queued failover connect is dropped when the primary becomes active first", async (t) => {
    await withMockPool({}, async () => withFakeTimeouts(t, () => {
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
  test("malformed pool input is not copied into logs", async () => {
    const logs = await captureErrorLogs(async () => {
      await withMockPool({}, async ({ socket, switched }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("data", Buffer.from("\u001b[31msecret\n"));
        assert.equal(socket.destroyed, true);
        assert.equal(switched(), true);
      });
    });
    assert.equal(logs.length, 1);
    assert.ok(logs[0]);
    assert.match(logs[0], /Can't parse 11-byte message from the pool/);
    assert.doesNotMatch(logs[0], /secret/);
    assert.equal(logs[0].includes(String.fromCharCode(27)), false);
  });

  test("a login response whose job is not an object is a malformed login job", async () => {
    const logs = await captureErrorLogs(async () => {
      await withMockPool({}, async ({ socket }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("data",
          Buffer.from(JSON.stringify({ id: 1, error: null, result: { id: "worker", job: "x" }}) + "\n"));
        assert.equal(socket.destroyed, true);
      });
    });
    assert.match(logs.join("\n"), /Malformed login job: expected a job object/);
  });

  test("socket errors log only a safe transport code", async () => {
    const logs = await captureErrorLogs(async () => {
      await withMockPool({}, async ({ socket }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("error", Object.assign(new Error("remote private detail"), { code: "ECONNRESET" }));
      });
    });
    assert.match(logs.join("\n"), /Socket error from the pool \(ECONNRESET\)/);
    assert.doesNotMatch(logs.join("\n"), /remote private detail/);
  });
});

describe("Subscription authorization and early jobs", () => {
  test("MOM_PEARLHASH_LOGIN switches PearlHash pools to the login dialect", async () => {
    for (const forced of [ false, true ]) {
      if (forced) { process.env["MOM_PEARLHASH_LOGIN"] = "1"; }
      try {
        await withMockPool({ pool: { protocol: "pearlhash" }}, async ({ socket, writes }) => {
          pool.connect_pool_throttle(0, unexpectedPoolJob);
          socket.emit("connect");
          assert.equal(writes[0]?.method, forced ? "login" : "mining.subscribe");
        });
      } finally {
        delete process.env["MOM_PEARLHASH_LOGIN"];
      }
    }
  });

  test("subscribe opt-out keeps Beam, Conflux, and XELIS on login requests", async () => {
    for (const protocol of [ "beam", "conflux", "xelis" ]) {
      await withMockPool({ pool: { protocol, use_subscribe: false }}, async ({ socket, writes }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("connect");

        assert.equal(writes.length, 1);
        assert.equal(writes[0]?.method, "login");
        assert.equal(writes[0]?.["jsonrpc"], "2.0");
        assert.equal(writes[0]?.id, 1);
        assert.deepEqual(writes[0]?.params, {
          login: "wallet", pass: "x", agent: opts.agent_str,
          algo: [], "algo-perf": {},
        });
      });
    }
  });

  test("fixed KawPow pools use Raven stratum subscribe and authorize", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const shareTarget = "00000000ffff0000000000000000000000000000000000000000000000000000";
    await withMockPool({
      pool: { is_keepalive: true, login: "RVNwallet.rig01" },
      pool_time: { keepalive: 0.001 },
      opt: { job: { algo: "kawpow" }},
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      assert.ok(writes[0]);
      assert.equal(writes[0].method, "mining.subscribe");

      socket.emit("data", Buffer.from(
        '{"jsonrpc":"2.0","id":1,"error":null,"result":["0a1fa6c0","e0"]}\n' +
      '{"jsonrpc":"2.0","id":2,"error":null,"result":true}\n' +
      '{"method":"mining.set_target","params":["' + shareTarget + '"]}\n' +
      '{"method":"mining.notify","params":["203d","' + "00".repeat(32) + '","' + "11".repeat(32) + '","' +
      '",true,4390582,"1b01e5f2"],"id":null,"jsonrpc":"2.0"}\n'
      ));

      assert.ok(writes[1]);
      assert.ok(jobMessage);
      assert.equal(writes[1].method, "mining.authorize");
      assert.deepEqual(writes[1].params, [ "RVNwallet.rig01", "x" ]);
      assert.equal(poolConfig.job_state.extra_nonce, "0a1fa6c0");
      assert.equal(poolConfig.job_state["raven_target"], shareTarget);
      assert.equal(jobMessage.job_id, "203d");
      assert.equal(jobMessage.target, shareTarget);
      assert.equal(jobMessage.blob, "00".repeat(32) + "00000000c0a61f0a");
      assert.equal(jobMessage.nonce, "0a1fa6c000000000");
      assert.equal(jobMessage.nicehash_mask, "ffffffff00000000");
      assert.equal(writes.length, 2);
    });
  });

  test("pre-authorization EVR, Verthash and Pearl jobs retain only the latest announcement", async () => {
    const ravenTarget = "00000000ffff" + "00".repeat(26);
    for (const scenario of [
      {
        protocol: "raven", algo: "evrprogpow",
        control: { method: "mining.set_target", params: [ ravenTarget ]},
        controlField: "raven_target",
        job: (/** @type {string} */ jobId) => ({
          method: "mining.notify",
          params: [ jobId, "00".repeat(32), "11".repeat(32), "", true, 1 ],
          algo: "evrprogpow",
        }),
      },
      {
        protocol: "pearlhash", algo: "pearlhash",
        control: { method: "mining.set_difficulty", params: [ 20000 ]},
        controlField: "pearlhash_difficulty",
        job: (/** @type {string} */ jobId) => ({
          id: null, method: "mining.notify",
          params: { header: "00".repeat(76), job_id: jobId, height: 1 },
        }),
      },
      {
        protocol: "verthash", algo: "verthash",
        control: { method: "mining.set_difficulty", params: [ 1 ]},
        controlField: "verthash_difficulty",
        job: (/** @type {string} */ jobId) => ({
          method: "mining.notify",
          params: [ jobId, "22".repeat(32), "", "", [], "01000000", "ffff001d", "12345678", true ],
        }),
      },
    ]) {
    /** @type {PoolJob[]} */
      const jobs = [];
      await withMockPool({
        pool: { protocol: scenario.protocol },
        opt: { job: { algo: scenario.algo }},
      }, async ({ socket, writes, poolConfig }) => {
        pool.connect_pool_throttle(0, recordJobs(jobs));
        socket.emit("connect");
        assert.ok(writes[0]);
        assert.equal(writes[0].method, "mining.subscribe");
        socket.emit("data", Buffer.from(JSON.stringify({
          jsonrpc: "2.0", id: 1, error: null,
          result: [[ "mining.notify", "1" ], "080c", 6 ],
        }) + "\n"));
        assert.ok(writes[1]);
        assert.equal(writes[1].method, "mining.authorize");

        socket.emit("data", Buffer.from(JSON.stringify(scenario.control) + "\n"));
        socket.emit("data", Buffer.from(JSON.stringify(scenario.job("old-job")) + "\n"));
        socket.emit("data", Buffer.from(JSON.stringify(scenario.job("latest-job")) + "\n"));
        assert.equal(poolConfig.job_state[/** @type {keyof PoolJobState} */ (scenario.controlField)], scenario.control.params[0]);
        assert.equal(poolConfig.logged_in, false);
        assert.equal(poolConfig.bad_shares, 0);
        assert.equal(jobs.length, 0);
        assert.ok(poolConfig.job_state.pending_job);

        socket.emit("data", Buffer.from(JSON.stringify({ jsonrpc: "2.0", id: 2, error: null, result: true }) + "\n"));
        assert.equal(poolConfig.logged_in, true);
        assert.equal(poolConfig.bad_shares, 0);
        assert.equal(poolConfig.job_state.pending_job, undefined);
        assert.equal(jobs.length, 1);
        assert.ok(jobs[0]);
        assert.equal(jobs[0].job_id, "latest-job");
      });
    }
  });

  test("Pearl discards an early job on authorization failure or disconnect", async () => {
    for (const disconnected of [ false, true ]) {
      await withMockPool({ pool: { protocol: "pearlhash" }, opt: { job: { algo: "pearlhash" }}},
        async ({ socket, poolConfig }) => {
          let jobs = 0;
          pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
            ++jobs;
            return keepMiningJob(job);
          });
          socket.emit("connect");
          const notify = { id: null, method: "mining.notify", params: {
            header: "00".repeat(76), job_id: "early", difficulty: 20000,
          }};
          socket.emit("data", Buffer.from(JSON.stringify(notify) + "\n"));
          assert.ok(poolConfig.job_state.pending_job);
          if (disconnected) {
            socket.emit("error", new Error("reconnect"));
          } else {
            socket.emit("data", Buffer.from(JSON.stringify({ id: 2, error: null, result: false }) + "\n"));
            socket.emit("data", Buffer.from(JSON.stringify(notify) + "\n"));
          }
          assert.equal(poolConfig.job_state.pending_job, undefined);
          assert.equal(poolConfig.logged_in, false);
          assert.equal(poolConfig.bad_shares, 0);
          assert.equal(jobs, 0);
        });
    }
  });

  test("pre-authorization job is discarded on authorization failure", async () => {
    await withMockPool({ pool: { protocol: "verthash" }, opt: { job: { algo: "verthash" }}},
      async ({ socket, poolConfig }) => {
        let jobs = 0;
        pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
          ++jobs;
          return keepMiningJob(job);
        });
        socket.emit("connect");
        socket.emit("data", Buffer.from(JSON.stringify({
          jsonrpc: "2.0", id: 1, error: null,
          result: [[ "mining.notify", "1" ], "080c", 6 ],
        }) + "\n"));
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify",
          params: [ "queued-job", "22".repeat(32), "", "", [], "01000000", "ffff001d", "12345678", true ],
        }) + "\n"));
        assert.equal(jobs, 0);
        assert.ok(poolConfig.job_state.pending_job);

        socket.emit("data", Buffer.from(JSON.stringify({
          jsonrpc: "2.0", id: 2, error: { message: "authorization rejected" }, result: false,
        }) + "\n"));
        assert.equal(poolConfig.job_state.pending_job, undefined);
        assert.equal(poolConfig.logged_in, false);
        assert.equal(jobs, 0);
      });
  });

  test("pool reconnect discards a pre-authorization job", async () => {
    await withMockPool({ pool: { protocol: "raven" }, opt: { job: { algo: "evrprogpow" }}},
      async ({ socket, poolConfig }) => {
        let jobs = 0;
        pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
          ++jobs;
          return keepMiningJob(job);
        });
        socket.emit("connect");
        socket.emit("data", Buffer.from(JSON.stringify({
          jsonrpc: "2.0", id: 1, error: null,
          result: [[ "mining.notify", "1" ], "080c", 6 ],
        }) + "\n"));
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify",
          params: [ "queued-job", "00".repeat(32), "11".repeat(32), "", true, 1 ],
          algo: "evrprogpow",
        }) + "\n"));
        assert.ok(poolConfig.job_state.pending_job);
        socket.emit("error", new Error("reconnect"));
        assert.equal(poolConfig.job_state.pending_job, undefined);
        assert.equal(poolConfig.logged_in, false);
        assert.equal(jobs, 0);
      });
  });

  test("ordered subscribe authorization still delivers the following job once", async () => {
    await withMockPool({ pool: { protocol: "verthash" }, opt: { job: { algo: "verthash" }}},
      async ({ socket, poolConfig }) => {
        let jobs = 0;
        pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
          ++jobs;
          return keepMiningJob(job);
        });
        socket.emit("connect");
        socket.emit("data", Buffer.from(JSON.stringify({
          jsonrpc: "2.0", id: 1, error: null,
          result: [[ "mining.notify", "1" ], "080c", 6 ],
        }) + "\n"));
        socket.emit("data", Buffer.from(JSON.stringify({ jsonrpc: "2.0", id: 2, error: null, result: true }) + "\n"));
        assert.equal(poolConfig.logged_in, true);
        socket.emit("data", Buffer.from(JSON.stringify({ method: "mining.set_difficulty", params: [ 1 ]}) + "\n"));
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify",
          params: [ "ordered-job", "22".repeat(32), "", "", [], "01000000", "ffff001d", "12345678", true ],
        }) + "\n"));
        assert.equal(poolConfig.job_state.pending_job, undefined);
        assert.equal(jobs, 1);
      });
  });
});

describe("Protocol inference and difficulty targets", () => {
  test("fixed Etchash pools use Eth stratum notify jobs", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const headerHash = "22".repeat(32);
    const seedHash = "11".repeat(32);
    await withMockPool({
      pool: { is_keepalive: true, login: "0xwallet.worker" },
      opt: { job: { algo: "etchash" }},
      pool_time: { keepalive: 0.001, first_job_wait: 0.001 },
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      assert.ok(writes[0]);
      assert.equal(writes[0].method, "mining.subscribe");

      socket.emit("data", Buffer.from(
        '{"jsonrpc":"2.0","id":1,"error":null,"result":[[["mining.notify","1"],"080c"],"080c",6]}\n' +
      '{"jsonrpc":"2.0","method":"mining.set_difficulty","params":[1]}\n' +
      '{"jsonrpc":"2.0","id":2,"error":null,"result":true}\n' +
      '{"method":"mining.notify","params":["203d","' + seedHash + '","' + headerHash + '",true],"id":null,"jsonrpc":"2.0"}\n'
      ));

      assert.ok(writes[1]);
      assert.ok(jobMessage);
      assert.equal(writes[1].method, "mining.authorize");
      assert.deepEqual(writes[1].params, [ "0xwallet.worker", "x" ]);
      assert.equal(poolConfig.job_state.extra_nonce, "080c");
      assert.equal(poolConfig.job_state["eth_difficulty"], 1);
      assert.equal(jobMessage.algo, "etchash");
      assert.equal(jobMessage.job_id, "203d");
      assert.equal(jobMessage.seed_hash, seedHash);
      assert.equal(jobMessage.header_hash, headerHash);
      assert.equal(jobMessage.blob, headerHash + "0000000000000c08");
      assert.equal(jobMessage.nonce, "080c000000000000");
      assert.equal(jobMessage.nicehash_mask, "ffff000000000000");
      assert.equal(jobMessage.target, "00000000ffff0000000000000000000000000000000000000000000000000000");
      assert.equal(writes.length, 2);
    });
  });

  test("late Eth inference retains a preceding mining.set_difficulty", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const headerHash = "22".repeat(32);
    const seedHash = "11".repeat(32);
    await withMockPool({ pool: { use_subscribe: false }, opt: { job: {}}}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return completeMiningJob(job);
      });
      socket.emit("connect");
      socket.emit("data", Buffer.from(
        JSON.stringify({ jsonrpc: "2.0", id: 1, error: null, result: { id: "worker" }}) + "\n" +
      '{"jsonrpc":"2.0","method":"mining.set_difficulty","params":[100]}\n' +
      JSON.stringify({
        jsonrpc: "2.0", id: null, method: "mining.notify",
        params: [ "203d", seedHash, headerHash, true ], algo: "etchash",
      }) + "\n"
      ));

      assert.ok(jobMessage);
      assert.equal(poolConfig.inferred_protocol, "eth");
      assert.equal(poolConfig.job_state["eth_difficulty"], 100);
      assert.equal(jobMessage.target, helper.ethDiff2Target(100));
      assert.equal(jobMessage.algo, "etchash");
    });
  });

  test("login result infers XELIS from every supported algorithm marker", async () => {
    for (const algo of [ "xel/2", "xel/3", "xel/v3" ]) {
      await withMockPool({ pool: { use_subscribe: false }, opt: { job: {}}}, async ({ socket, poolConfig }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("data", Buffer.from(JSON.stringify({
          jsonrpc: "2.0", id: 1, error: null,
          result: { id: "worker", algo },
        }) + "\n"));
        assert.equal(poolConfig.logged_in, true);
        assert.equal(poolConfig.inferred_protocol, "xelis");
      });
    }
  });

  test("password markers use canonical pool algorithm names in field order", async () => {
    for (const { pass, protocol } of [
      { pass: "x;ALGO=KAWPOW1,etchash", protocol: "raven" },
      { pass: "algo=kawpow1extra;octopus", protocol: "conflux" },
      { pass: "x,algo=c30ctx", protocol: "cortex" },
      { pass: "beamhash3", protocol: "beam" },
    ]) {
      await withMockPool({ pool: { pass, use_subscribe: false }, opt: { job: {}}},
        async ({ socket, poolConfig }) => {
          pool.connect_pool_throttle(0, unexpectedPoolJob);
          socket.emit("data", Buffer.from('{"id":1,"error":null,"result":{"id":"worker"}}\n'));
          assert.equal(poolConfig.logged_in, true);
          assert.equal(poolConfig.inferred_protocol, protocol);
        });
    }
  });

  test("late Eth inference retains a preceding mining.set_target", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const headerHash = "22".repeat(32);
    const seedHash = "11".repeat(32);
    const suppliedTarget = "0x1234";
    const expectedTarget = "0".repeat(60) + "1234";
    await withMockPool({ pool: { use_subscribe: false }, opt: { job: {}}}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return completeMiningJob(job);
      });
      socket.emit("connect");
      socket.emit("data", Buffer.from(
        JSON.stringify({ jsonrpc: "2.0", id: 1, error: null, result: { id: "worker" }}) + "\n" +
      JSON.stringify({ method: "mining.set_target", params: [ suppliedTarget ]}) + "\n" +
      JSON.stringify({
        jsonrpc: "2.0", id: null, method: "mining.notify",
        params: [ "203d", seedHash, headerHash, true ], algo: "etchash",
      }) + "\n"
      ));

      assert.ok(jobMessage);
      assert.equal(poolConfig.inferred_protocol, "eth");
      assert.equal(poolConfig.job_state.stratum_target, "1234");
      assert.equal(poolConfig.job_state["eth_target"], undefined);
      assert.equal(jobMessage.target, expectedTarget);
      assert.equal(jobMessage.algo, "etchash");
    });
  });

  test("fixed Octopus pools use Conflux subscribe-only stratum jobs", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const headerHash = "22".repeat(32);
    const boundary = "00000000ffff" + "00".repeat(26);
    await withMockPool({
      pool: { is_keepalive: true, login: "cfx:wallet.rig" },
      opt: { job: { algo: "octopus" }},
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      assert.ok(writes[0]);
      assert.deepEqual(writes[0],
        { jsonrpc: "2.0", id: 1, method: "mining.subscribe", params: [ "cfx:wallet.rig", "" ]});

      socket.emit("data", Buffer.from(
        '{"jsonrpc":"2.0","id":1,"error":null,"result":true}\n' +
      '{"jsonrpc":"2.0","method":"mining.notify","params":["job1","152521905","0x' +
      headerHash + '","0x' + boundary + '"]}\n'
      ));

      assert.ok(jobMessage);
      assert.equal(poolConfig.logged_in, true);
      assert.equal(jobMessage.submit_mode, "conflux");
      assert.equal(jobMessage.algo, "octopus");
      assert.equal(jobMessage.job_id, "job1");
      assert.equal(jobMessage.height, 152521905);
      assert.equal(jobMessage.header_hash, headerHash);
      assert.equal(jobMessage.blob, headerHash + "0000000000000000");
      assert.equal(jobMessage.target, boundary);
      assert.equal(writes.length, 1);
    });
  });

  test("Conflux decimal notify targets reach the job as full-width hex", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const headerHash = "33".repeat(32);
    const decimalTarget = "1".repeat(64);
    const expectedTarget = BigInt(decimalTarget).toString(16).padStart(64, "0");
    await withMockPool({
      pool: { is_keepalive: true, login: "cfx:wallet.rig" },
      opt: { job: { algo: "octopus" }},
    }, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      socket.emit("data", Buffer.from(
        JSON.stringify({ jsonrpc: "2.0", id: 1, error: null, result: true }) + "\n" +
      JSON.stringify({
        jsonrpc: "2.0", method: "mining.notify",
        params: [ "decimal-job", "123", "0x" + headerHash, decimalTarget ],
      }) + "\n"
      ));

      assert.ok(jobMessage);
      assert.equal(poolConfig.logged_in, true);
      assert.equal(jobMessage.submit_mode, "conflux");
      assert.equal(jobMessage.target, expectedTarget);
      assert.equal(jobMessage.target.length, 64);
      assert.match(jobMessage.target, /^[0-9a-f]{64}$/);
    });
  });

  test("Conflux prefixed short hex notify targets are left-padded", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const shortHexTarget = "0x" + "ab".repeat(28);
    const expectedTarget = "0".repeat(8) + "ab".repeat(28);
    await withMockPool({
      pool: { is_keepalive: true, login: "cfx:wallet.rig" },
      opt: { job: { algo: "octopus" }},
    }, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      socket.emit("data", Buffer.from(
        JSON.stringify({ jsonrpc: "2.0", id: 1, error: null, result: true }) + "\n" +
      JSON.stringify({
        jsonrpc: "2.0", method: "mining.notify",
        params: [ "short-hex-job", "123", "0x" + "55".repeat(32), shortHexTarget ],
      }) + "\n"
      ));

      assert.ok(jobMessage);
      assert.equal(poolConfig.logged_in, true);
      assert.equal(jobMessage.target, expectedTarget);
      assert.equal(jobMessage.target.length, 64);
    });
  });

  /** Sends a Conflux notify with `target` after login and expects the pool to be dropped before dispatch.
   * @param {string} jobId @param {string} headerByte @param {string} target */
  async function expectConfluxNotifyRejected(jobId, headerByte, target) {
    let dispatched = false;
    await withMockPool({
      pool: { is_keepalive: true, login: "cfx:wallet.rig" },
      opt: { job: { algo: "octopus" }},
    }, async ({ socket, switched }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        dispatched = true;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      socket.emit("data", Buffer.from(
        JSON.stringify({ jsonrpc: "2.0", id: 1, error: null, result: true }) + "\n" +
      JSON.stringify({
        jsonrpc: "2.0", method: "mining.notify",
        params: [ jobId, "123", "0x" + headerByte.repeat(32), target ],
      }) + "\n"
      ));

      assert.equal(dispatched, false, target);
      assert.equal(socket.destroyed, true, target);
      assert.equal(switched(), true, target);
    });
  }

  test("Conflux invalid notify targets are rejected before dispatch", async () => {
    for (const target of [
      "0", "01", "not-decimal", (1n << 256n).toString(),
      "a".repeat(64), "0x0", "0x" + "00".repeat(32),
    ]) {
      await expectConfluxNotifyRejected("invalid-job", "44", target);
    }
  });

  test("Conflux overlong prefixed hex notify targets are rejected before dispatch", async () => {
    await expectConfluxNotifyRejected("overlong-hex-job", "66", "0x" + "ab".repeat(33));
  });

  test("MO login-inferred Etchash ignores stale keepalive response", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const headerHash = "22".repeat(32);
    const seedHash = "11".repeat(32);
    await withMockPool({
      pool: { is_keepalive: true, pass: "x~etchash" },
      pool_time: { keepalive: 60, first_job_wait: 0.001 },
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      assert.ok(writes[0]);
      assert.equal(writes[0].method, "login");
      assert.notEqual(poolConfig.keepalive, null);

      socket.emit("data", Buffer.from(JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        error: null,
        result: { id: "worker", algo: "etchash", extra_nonce: "080c" },
      }) + "\n"));

      assert.equal(poolConfig.logged_in, true);
      assert.equal(poolConfig.inferred_protocol, "eth");
      assert.equal(poolConfig.keepalive, null);

      socket.emit("data", Buffer.from(JSON.stringify({
        jsonrpc: "2.0",
        id: 2,
        error: { message: "Authorization rejected" },
        result: false,
      }) + "\n"));

      assert.equal(poolConfig.logged_in, true);

      socket.emit("data", Buffer.from(
        '{"method":"mining.notify","params":["203d","' + seedHash + '","' + headerHash + '",true],"algo":"etchash","id":null,"jsonrpc":"2.0"}\n'
      ));

      assert.ok(jobMessage);
      assert.equal(jobMessage.job_id, "203d");
      assert.equal(jobMessage.seed_hash, seedHash);
      assert.equal(jobMessage.header_hash, headerHash);
    });
  });
});

describe("Keepalive and fixed protocol selection", () => {
  test("login-dialect keepalived carries the upstream worker id and reschedules", async () => {
    await withMockPool({
      pool: { is_keepalive: true, use_subscribe: false },
      pool_time: { keepalive: 0.02, first_job_wait: 0.001 },
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      poolConfig.last_job = {};
      socket.emit("data", Buffer.from(JSON.stringify({
        jsonrpc: "2.0", id: 1, error: null,
        result: { id: "upstream-session", extensions: [ "keepalive" ]},
      }) + "\n"));
      assert.equal(poolConfig.worker_id, "upstream-session");
      await new Promise((resolve) => setTimeout(resolve, 25));

      const firstKeepalive = writes.find((message) => message.method === "keepalived");
      assert.deepEqual(firstKeepalive,
        { jsonrpc: "2.0", id: 2, method: "keepalived", params: { id: "upstream-session" }});
      socket.emit("data", Buffer.from('{"jsonrpc":"2.0","id":2,"error":null,"result":true}\n'));
      assert.equal(poolConfig.good_shares, 0);
      assert.equal(poolConfig.bad_shares, 0);

      await new Promise((resolve) => setTimeout(resolve, 25));
      assert.ok(writes.filter((message) => message.method === "keepalived").length >= 2);
    });
  });

  test("login-dialect keepalived omits an unavailable worker id", async () => {
    await withMockPool({
      pool: { is_keepalive: true, use_subscribe: false },
      pool_time: { keepalive: 0.01, first_job_wait: 0.001 },
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      poolConfig.last_job = {};
      socket.emit("data", Buffer.from('{"jsonrpc":"2.0","id":1,"error":null,"result":{}}\n'));
      await new Promise((resolve) => setTimeout(resolve, 15));
      assert.deepEqual(writes.find((message) => message.method === "keepalived"), {
        jsonrpc: "2.0", id: 2, method: "keepalived", params: {},
      });
    });
  });

  test("subscribe-only pools do not schedule login-dialect keepalived", async () => {
    await withMockPool({
      pool: { is_keepalive: true, protocol: "eth" },
      pool_time: { keepalive: 0.01 },
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      poolConfig.last_job = {};
      assert.ok(writes[0]);
      assert.equal(writes[0].method, "mining.subscribe");
      await new Promise((resolve) => setTimeout(resolve, 15));
      assert.equal(writes.some((message) => message.method === "keepalived"), false);
      assert.equal(poolConfig.keepalive, null);
    });
  });

  test("pass-only Kaspa-family metadata selects the matching jobs and submit mode", async () => {
    for (const { algo, protocol } of [
      { algo: "karlsenhashv2", protocol: "kaspa" },
      { algo: "walahash", protocol: "kaspa" },
      { algo: "hoohash", protocol: "hoosat" },
    ]) {
    /** @type {PoolJob | undefined} */
      let jobMessage;
      await withMockPool({ pool: { pass: `x~${algo}`, use_subscribe: false }}, async ({ socket, poolConfig }) => {
        pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
          jobMessage = job;
          return completeMiningJob(job);
        });
        socket.emit("connect");
        socket.emit("data", Buffer.from(JSON.stringify({
          jsonrpc: "2.0", id: 1, error: null, result: { id: "worker" },
        }) + "\n"));
        socket.emit("data", Buffer.from([
          { id: null, method: "mining.set_difficulty", params: [ 4.25 ]},
          { id: null, method: "mining.notify", params: [ "job", [ 1, 2, 3, 4 ], 1781909733171 ]},
        ].map((message) => JSON.stringify(message)).join("\n") + "\n"));
        assert.equal(poolConfig.inferred_protocol, protocol, algo);
        assert.equal(jobMessage?.submit_mode, protocol, algo);
        assert.equal(jobMessage?.algo, algo);
      });
    }
  });

  test("fixed Autolykos2 pools use Ergo stratum notify jobs", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    const headerHash = "54".repeat(32);
    const bound = "7067388259113537318333190002971674063283542741642755394446115914399301849";
    await withMockPool({
      pool: { is_keepalive: true, login: "9ergwallet.worker" },
      opt: { job: { algo: "autolykos2" }},
      pool_time: { keepalive: 0.001, first_job_wait: 0.001 },
    }, async ({ socket, writes, poolConfig }) => {
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return keepMiningJob(job);
      });
      socket.emit("connect");
      assert.ok(writes[0]);
      assert.equal(writes[0].method, "mining.subscribe");

      socket.emit("data", Buffer.from(
        '{"jsonrpc":"2.0","id":1,"error":null,"result":[[["mining.notify","1"],"080c"],"080c",6]}\n' +
      '{"jsonrpc":"2.0","id":2,"error":null,"result":true}\n' +
      '{"method":"mining.notify","params":["203d",614400,"' + headerHash + '","","",2,"' + bound + '","",true],"algo":"autolykos2","id":null,"jsonrpc":"2.0"}\n'
      ));

      assert.ok(writes[1]);
      assert.ok(jobMessage);
      assert.equal(writes[1].method, "mining.authorize");
      assert.deepEqual(writes[1].params, [ "9ergwallet.worker", "x" ]);
      assert.equal(poolConfig.job_state.extra_nonce, "080c");
      assert.equal(poolConfig.job_state.extra_nonce2_size, 6);
      assert.equal(jobMessage.algo, "autolykos2");
      assert.equal(jobMessage.job_id, "203d");
      assert.equal(jobMessage.header_hash, headerHash);
      assert.equal(jobMessage.blob, headerHash + "0000000000000c08");
      assert.equal(jobMessage.nonce, "080c000000000000");
      assert.equal(jobMessage.nicehash_mask, "ffff000000000000");
      assert.equal(jobMessage.height, 614400);
      assert.equal(jobMessage.ntime, "");
      assert.equal(jobMessage.target, "0003fffffffffffffffffffffffffffffffaeabb739abd2280eeff497a3340d9");
      assert.equal(writes.length, 2);
    });
  });
});

describe("Connection deadlines and TLS policy", () => {
  test("an unanswered pool request fails over after the response deadline", async (t) => {
    const errors = await captureErrorLogs(async () => {
      await withMockPool({ pool_time: { first_job_wait: 3600 }}, async ({ socket, switched }) =>
        withFakeTimeouts(t, () => {
          pool.connect_pool_throttle(0, unexpectedPoolJob);
          socket.emit("connect");
          t.mock.timers.tick(60 * 1000 - 1);
          assert.equal(switched(), false);
          t.mock.timers.tick(1);
          assert.equal(switched(), true);
        }));
    });
    assert.match(errors.join("\n"), /No response from the pool for 60 s/);
  });

  test("a pool that stops sending data fails over after the idle deadline", async (t) => {
    const minute = 60 * 1000;
    const errors = await captureErrorLogs(async () => {
      await withMockPool({ pool_time: { first_job_wait: 3600 }}, async ({ socket, switched }) =>
        withFakeTimeouts(t, () => {
          pool.connect_pool_throttle(0, unexpectedPoolJob);
          socket.emit("connect");
          socket.emit("data", Buffer.from('{"id":1,"error":null,"result":{"id":"w"}}\n'));
          t.mock.timers.tick(19 * minute);
          // Any line restarts the idle deadline.
          socket.emit("data", Buffer.from('{"id":2,"error":null,"result":{"status":"KEEPALIVED"}}\n'));
          t.mock.timers.tick(20 * minute - 1);
          assert.equal(switched(), false);
          t.mock.timers.tick(1);
          assert.equal(switched(), true);
        }));
    });
    assert.match(errors.join("\n"), /No data from the pool for 20 minutes/);
  });

  test("a synchronous socket creation failure becomes a pool failover", async () => {
    const net = require("node:net");
    const errors = await captureErrorLogs(async () => {
      await withMockPool({}, async ({ poolConfig, switched }) => {
        net.connect = () => { throw new Error("Native TCP connect failed"); };
        assert.doesNotThrow(() => pool.connect_pool_throttle(0, unexpectedPoolJob));
        assert.equal(poolConfig.socket, null);
        assert.equal(switched(), false);
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(switched(), true);
      });
    });
    assert.match(errors.join("\n"), /Can't connect to the pool: "Native TCP connect failed"/);
  });

  test("a socket write that throws is handled as a pool connection error", async () => {
    await withMockPool({
      write: () => { throw new Error("Socket write queue exceeded 32 MiB"); },
    }, async ({ socket, switched }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      assert.doesNotThrow(() => socket.emit("connect"));
      await new Promise((resolve) => setImmediate(resolve));
      assert.equal(switched(), true);
      assert.equal(socket.destroyed, true);
    });
  });

  test("stale pool timeout does not destroy a replacement socket", async () => {
  /** @type {PoolMockSocket} */
    const staleSocket = /** @type {PoolMockSocket} */ (new events.EventEmitter());
    /** @type {PoolMockSocket} */
    const replacementSocket = /** @type {PoolMockSocket} */ (new events.EventEmitter());
    replacementSocket.destroy = function() { this.destroyed = true; };

    await withMockPool({ socket: staleSocket, pool_time: { first_job_wait: 0.001 }}, async ({ poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig.socket = replacementSocket;
      await new Promise((resolve) => setTimeout(resolve, 10));
      assert.equal(replacementSocket.destroyed, undefined);
    });
  });

  test("queued pre-authorization job still requires timely authorization", async () => {
    await withMockPool({
      pool: { protocol: "verthash" },
      opt: { job: { algo: "verthash" }},
      pool_time: { first_job_wait: 0.005 },
    }, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      socket.emit("data", Buffer.from(JSON.stringify({
        jsonrpc: "2.0", id: 1, error: null,
        result: [[ "mining.notify", "1" ], "01020304", 4 ],
      }) + "\n"));
      socket.emit("data", Buffer.from(JSON.stringify({
        method: "mining.notify",
        params: [ "queued-job", "22".repeat(32), "", "", [], "01000000", "ffff001d", "12345678", true ],
      }) + "\n"));
      assert.equal(poolConfig.logged_in, false);
      assert.ok(poolConfig.job_state.pending_job);
      await new Promise((resolve) => setTimeout(resolve, 15));
      assert.equal(socket.destroyed, true);
      assert.equal(poolConfig.job_state.pending_job, undefined);
    });
  });

  test("pool sockets retain both IP families with a one-second connection attempt budget", async () => {
    const net = require("node:net");
    const originalNetConnect = net.connect;
    const originalTlsConnect = tls.connect;
    const previousOpt = testGlobal.opt;
    /** @type {import("node:tls").ConnectionOptions[]} */
    const optionsSeen = [];
    /** @param {import("node:tls").ConnectionOptions} options */
    function connect(options) {
      optionsSeen.push(options);
      return newMockSocket();
    }
    net.connect = /** @type {typeof net.connect} */ (/** @type {unknown} */ (connect));
    tls.connect = /** @type {typeof tls.connect} */ (/** @type {unknown} */ (connect));
    try {
      for (const is_tls of [ false, true ]) {
        testGlobal.opt = mockPoolOptions({
          pool: { url: "pool.example", port: is_tls ? 20001 : 10001, is_tls },
          pool_time: { first_job_wait: 0.001, connect_throttle: 0 },
        });
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        testGlobal.opt.pools[0].socket = null;
      }
      assert.deepEqual(optionsSeen, [
        { host: "pool.example", port: 10001, autoSelectFamilyAttemptTimeout: 1000 },
        { host: "pool.example", port: 20001, autoSelectFamilyAttemptTimeout: 1000, rejectUnauthorized: false },
      ]);
    } finally {
      await new Promise((resolve) => setTimeout(resolve, 10));
      net.connect = originalNetConnect;
      tls.connect = originalTlsConnect;
      testGlobal.opt = previousOpt;
    }
  });

  test("TLS pools accept self-signed certificates unless verification is explicitly enabled", async () => {
    const originalConnect = tls.connect;
    const previousOpt = testGlobal.opt;
    /** @type {Array<{rejectUnauthorized?: boolean | undefined}>} */
    const optionsSeen = [];
    assert.equal(opts.pool_create("pool.example", 443, true, "user", "x").tls_verify, false);
    tls.connect = /** @type {typeof tls.connect} */ (/** @type {unknown} */ (
    /** @param {import("node:tls").ConnectionOptions} options */
      function(options) {
        const tlsOptions = typeof options === "object" && options !== null ? options : {};
        optionsSeen.push({ rejectUnauthorized: tlsOptions.rejectUnauthorized });
        return newMockSocket();
      }
    ));
    testGlobal.opt = mockPoolOptions({
      pool: { url: "pool.example", port: 443, is_tls: true, is_keepalive: false },
      pool_time: { first_job_wait: 0.001, connect_throttle: 0 },
    });

    try {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      testGlobal.opt.pools[0].socket = null;
      testGlobal.opt.pools[0].tls_verify = true;
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      testGlobal.opt.pools[0].socket = null;
      testGlobal.opt.pools[0].tls_verify = false;
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      testGlobal.opt.pools[0].socket = null;
      await new Promise((resolve) => setTimeout(resolve, 10));
      assert.ok(optionsSeen[0]);
      assert.ok(optionsSeen[1]);
      assert.ok(optionsSeen[2]);
      assert.equal(optionsSeen[0].rejectUnauthorized, false);
      assert.equal(optionsSeen[1].rejectUnauthorized, true);
      assert.equal(optionsSeen[2].rejectUnauthorized, false);
    } finally {
      tls.connect = originalConnect;
      testGlobal.opt = previousOpt;
    }
  });
});

describe("Extranonce and malformed job validation", () => {
  test("pool extranonce updates accept the supported size endpoints", async () => {
    for (const size of [ 0, 8 ]) {
      await withMockPool({}, async ({ socket, poolConfig }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.set_extranonce", params: [ "aabb", size ],
        }) + "\n"));
        assert.equal(poolConfig.job_state.extra_nonce2_size, size);
        assert.equal(socket.destroyed, undefined);
      });
    }
  });

  test("pool extranonce updates reject sizes outside the supported byte range", async () => {
    for (const size of [ -1, 9, "many", {}]) {
      await withMockPool({}, async ({ socket }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.set_extranonce", params: [ "aabb", size ],
        }) + "\n"));
        assert.equal(socket.destroyed, true, String(size));
      });
    }
  });

  test("malformed pool job data closes the pool instead of throwing", async () => {
    await withMockPool({ pool: { logged_in: true }, pool_time: { first_job_wait: 0.001 }},
      async ({ socket, switched }) => {
        testGlobal.opt.pools.push(mockPoolConfig());
        testGlobal.opt.pool_ids.active = 1;
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        assert.doesNotThrow(() => { socket.emit("data", Buffer.from('{"method":"job","params":{"target":"zz"}}\n')); });
        assert.equal(socket.destroyed, true);
        assert.equal(testGlobal.opt.pools[0].socket, null);
        assert.equal(testGlobal.opt.pool_ids.active, 1);
        assert.equal(switched(), true);
        await new Promise((resolve) => setTimeout(resolve, 10));
      });
  });

  test("malformed Conflux jobs log a redacted parser reason", async () => {
    const logs = await captureErrorLogs(async () => {
      await withMockPool({
        pool: { login: "cfx:secret-wallet.worker", pass: "secret-pass" },
        opt: { job: { algo: "octopus" }},
      }, async ({ socket, switched }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("connect");
        socket.emit("data", Buffer.from(
          JSON.stringify({ jsonrpc: "2.0", id: 1, error: null, result: true }) + "\n" +
        JSON.stringify({
          jsonrpc: "2.0", method: "mining.notify",
          params: [ "malformed-job", "123", "0x" + "44".repeat(32), "0" ],
        }) + "\n"
        ));
        assert.equal(socket.destroyed, true);
        assert.equal(switched(), true);
      });
    });
    assert.equal(logs.length, 1);
    assert.ok(logs[0]);
    assert.match(logs[0], /Can't process message from the pool: "Conflux target must be positive"/);
    assert.doesNotMatch(logs[0], /secret-wallet|secret-pass/);
  });

  test("array job params are not accepted as object jobs", async () => {
    await withMockPool({ pool: { logged_in: true }}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("data", Buffer.from('{"method":"job","params":[]}\n'));
      assert.equal(poolConfig.last_job, null);
    });
  });

  test("generic PearlHash jobs default to certificate V3 and reject other versions", async () => {
    for (const version of [ undefined, 0, 1, 2, 3, 4 ]) {
      await withMockPool({ pool: { logged_in: true }}, async ({ socket, poolConfig }) => {
        let jobs = 0;
        pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
          ++jobs;
          return keepMiningJob(job);
        });
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "job",
          params: {
            algo: "pearlhash", blob: "00", job_id: "pearl-job",
            ...(version === undefined ? {} : { pearlhash_cert_version: version }),
          },
        }) + "\n"));
        const accepted = version === undefined || version === 3;
        assert.equal(jobs, accepted ? 1 : 0);
        assert.equal(poolConfig.last_job === null, !accepted);
        assert.equal(socket.destroyed, accepted ? undefined : true);
      });
    }
  });
});

describe("Login authorization and reconnect state", () => {
  test("errored login response with job does not start mining", async () => {
    const logs = await captureErrorLogs(async () => {
      await withMockPool({ pool: { login: "wallet.worker", pass: "top-secret" }},
        async ({ socket, poolConfig }) => {
          pool.connect_pool_throttle(0, unexpectedPoolJob);
          socket.emit("data", Buffer.from(JSON.stringify({
            id: 1,
            jsonrpc: "2.0",
            error: { message: "wallet.worker rejected top-secret\u001b[31m" },
            result: { id: "worker", job: { algo: "autolykos2", blob: "00".repeat(32), target: "ff", height: 1 }},
          }) + "\n"));

          assert.equal(poolConfig.last_job, null);
        }
      );
    });
    assert.equal(logs.length, 1);
    assert.ok(logs[0]);
    assert.doesNotMatch(logs[0], /wallet|top-secret/);
    assert.equal(logs[0].includes(String.fromCharCode(27)), false);
    assert.match(logs[0], /Login to the pool failed/);
  });

  test("malformed or wrong-id login jobs cannot authorize or start mining", async () => {
    const validJob = {
      algo: "etchash",
      blob: "00".repeat(32),
      job_id: "login-job",
      target: "00000000ffff0000000000000000000000000000000000000000000000000000",
    };
    for (const { id, result } of [
      { id: 2, result: { id: "worker", extra_nonce: "beef", extensions: [ "nicehash" ], job: { ...validJob }}},
      { id: 1, result: { id: "worker", extra_nonce: "beef", extensions: [ "nicehash" ], job: { job_id: "malformed" }}},
    ]) {
      await withMockPool({}, async ({ socket, poolConfig }) => {
        let jobs = 0;
        pool.connect_pool_throttle(0, /** @param {PoolJob} _job */ (_job) => {
          ++jobs;
          return keepMiningJob(validJob);
        });
        socket.emit("data", Buffer.from(JSON.stringify({ id, jsonrpc: "2.0", error: null, result }) + "\n"));
        assert.equal(jobs, 0);
        assert.equal(poolConfig.logged_in, false);
        assert.equal(poolConfig.worker_id, undefined);
        assert.equal(poolConfig.job_state.extra_nonce, undefined);
      });
    }
  });

  test("pool reconnect clears transient protocol state and submit metadata", async () => {
    const transientFields = [
      "inferred_protocol", "negotiated_keepalive", "negotiated_nicehash", "pending_cortex_submit_ids", "worker_id",
    ];
    await withMockPool({ pool: { protocol: "eth" }}, async ({ socket, poolConfig, switched }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      for (const field of transientFields) { poolConfig[field] = "transient"; }
      poolConfig.job_state = { eth_target: "1234", extra_nonce: "beef" };
      poolConfig.last_job = { job_id: "old-job", submit_mode: "eth" };
      poolConfig.last_connect_time = 12345;
      poolConfig.good_shares = 7;
      poolConfig.bad_shares = 8;
      poolConfig.donation_until = 67890;
      const preserved = {
        last_connect_time: poolConfig.last_connect_time,
        good_shares: poolConfig.good_shares,
        bad_shares: poolConfig.bad_shares,
        donation_until: poolConfig.donation_until,
        protocol: poolConfig.protocol,
      };

      socket.emit("error", new Error("reconnect"));

      for (const field of transientFields) { assert.equal(poolConfig[field], undefined, field); }
      assert.deepEqual(poolConfig.job_state, {});
      assert.equal(poolConfig.last_job, null);
      assert.deepEqual({
        last_connect_time: poolConfig.last_connect_time,
        good_shares: poolConfig.good_shares,
        bad_shares: poolConfig.bad_shares,
        donation_until: poolConfig.donation_until,
        protocol: poolConfig.protocol,
      }, preserved);
      assert.equal(switched(), true);
    });
  });

  test("job notification before login success does not start mining", async () => {
    await withMockPool({}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("data", Buffer.from(
        JSON.stringify({
          method: "job",
          params: { algo: "autolykos2", blob: "00".repeat(32), target: "ff", height: 1 },
        }) + "\n" +
      JSON.stringify({ id: 1, jsonrpc: "2.0", error: { message: "No double login is allowed" }, result: false }) + "\n"
      ));

      assert.equal(poolConfig.last_job, null);
      assert.equal(poolConfig.logged_in, false);
    });
  });
});

describe("Login metadata and PearlHash targets", () => {
  test("login job inherits height from login result metadata", async () => {
  /** @type {PoolJob[]} */
    const jobs = [];
    await withMockPool({}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, recordJobs(jobs));
      socket.emit("data", Buffer.from(JSON.stringify({
        id: 1,
        jsonrpc: "2.0",
        error: null,
        result: {
          id: "worker",
          height: 1799914,
          job: {
            algo: "etchash",
            blob: "00".repeat(32),
            job_id: "login-job",
            seed_hash: "11".repeat(32),
            target: "00000000ffff0000000000000000000000000000000000000000000000000000",
          },
        },
      }) + "\n"));

      assert.equal(jobs.length, 1);
      const firstJob = jobs[0];
      assert.ok(firstJob);
      assert.equal(firstJob.height, 1799914);
      assert.equal(poolConfig.inferred_protocol, "eth");

      socket.emit("data", Buffer.from(JSON.stringify({
        method: "mining.notify",
        params: [ "notify-job", "11".repeat(32), "22".repeat(32), true ],
      }) + "\n"));

      assert.equal(jobs.length, 2);
      const secondJob = jobs[1];
      assert.ok(secondJob);
      assert.equal(secondJob.job_id, "notify-job");
      assert.equal(secondJob.algo, "etchash");
    });
  });

  test("login job inherits PearlHash certificate version from result metadata", async () => {
  /** @type {PoolJob[]} */
    const jobs = [];
    await withMockPool({}, async ({ socket }) => {
      pool.connect_pool_throttle(0, recordJobs(jobs));
      socket.emit("data", Buffer.from(JSON.stringify({
        id: 1,
        jsonrpc: "2.0",
        error: null,
        result: {
          pearlhash_cert_version: 3,
          job: {
            algo: "pearlhash",
            blob: "00".repeat(76),
            job_id: "pearl-login-job",
            pearlhash_k: 4096,
            pearlhash_rank: 256,
            target: "1".padStart(64, "0"),
          },
        },
      }) + "\n"));

      assert.equal(jobs.length, 1);
      assert.equal(jobs[0]?.pearlhash_cert_version, 3);
    });
  });

  test("PearlHash subscribe pools distinguish base and final jackpot targets", async () => {
    const target = "00000000d1b71758e219652bd3c36113404ea4a8c154c985f06f694467381d7d";
    for (const format of [ "default", "base", "jackpot" ]) {
      await withMockPool({
        pool: {
          protocol: "pearlhash", use_subscribe: true,
          ...(format === "default" ? {} : { pearlhash_target_format: format }),
        },
        opt: { job: { algo: "pearlhash" }},
      }, async ({ socket, poolConfig }) => {
      /** @type {PoolJob[]} */
        const jobs = [];
        pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
          jobs.push(job);
          return keepMiningJob({ ...job, pearlhash_k: 4096, pearlhash_rank: 256 });
        });
        socket.emit("connect");
        socket.emit("data", Buffer.from('{"id":1,"result":true,"error":null}\n'));
        socket.emit("data", Buffer.from('{"id":2,"result":true,"error":null}\n'));
        socket.emit("data", Buffer.from(JSON.stringify({ id: null, method: "mining.notify", params: {
          header: "00".repeat(76), job_id: "target", target: "0x" + target,
        }}) + "\n"));
        assert.equal(jobs.length, 1);
        assert.equal(jobs[0]?.target, format === "jackpot" ? target : undefined);
        assert.equal(jobs[0]?.pearlhash_base_target, format === "jackpot" ? undefined : target);
        assert.notEqual(socket.destroyed, true);
        assert.equal(poolConfig.logged_in, true);
        assert.equal(poolConfig.bad_shares, 0);
      });
    }
  });

  test("Pearl rejects malformed final jackpot targets before accepting a job", async () => {
    for (const target of [ null, 0, {}, "", "0x", "not-hex", "f".repeat(65) ]) {
      await withMockPool({
        pool: { protocol: "pearlhash", use_subscribe: true, logged_in: true, pearlhash_target_format: "jackpot" },
        opt: { job: { algo: "pearlhash" }},
      }, async ({ socket, poolConfig }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("data", Buffer.from(JSON.stringify({ id: null, method: "mining.notify", params: {
          header: "00".repeat(76), job_id: "invalid", target,
        }}) + "\n"));
        assert.equal(poolConfig.last_job, null);
        assert.equal(socket.destroyed, true);
      });
    }
  });

  test("native PearlHash login jobs use the Pearl notification parser", async () => {
  /** @type {PoolJob[]} */
    const jobs = [];
    const header = "12".repeat(76);
    const baseTarget = "0f".repeat(32);
    await withMockPool({ pool: { use_subscribe: false, pearlhash_target_format: "jackpot" }}, async ({ socket }) => {
      pool.connect_pool_throttle(0, recordJobs(jobs));
      socket.emit("data", Buffer.from(JSON.stringify({
        id: 1,
        jsonrpc: "2.0",
        error: null,
        result: {
          id: "worker",
          algo: "pearlhash",
          job: {
            algo: "pearlhash",
            job_id: "proxy-pearl-login",
            header,
            target: baseTarget,
            cert_version: 3,
            height: 42,
          },
        },
      }) + "\n"));
    });

    assert.equal(jobs.length, 1);
    assert.equal(jobs[0]?.algo, "pearlhash");
    assert.equal(jobs[0]?.blob, header);
    assert.equal(jobs[0]?.pearlhash_base_target, baseTarget);
    assert.equal(jobs[0]?.pearlhash_cert_version, 3);
    assert.equal(jobs[0]?.height, 42);
    assert.equal(jobs[0]?.submit_mode, "pearlhash");
    assert.equal(jobs[0]?.target, undefined);
  });

  test("PearlHash login inference persists for later untagged proxy jobs", async () => {
  /** @type {PoolJob[]} */
    const jobs = [];
    const header = "12".repeat(76);
    const target = "0f".repeat(32);
    await withMockPool({ pool: { protocol: "login" }}, async ({ socket }) => {
      pool.connect_pool_throttle(0, recordJobs(jobs));
      socket.emit("data", Buffer.from([
        {
          id: 1,
          jsonrpc: "2.0",
          error: null,
          result: { id: "worker", algo: "pearlhash", job: { job_id: "login", header, target, cert_version: 3 }},
        },
        { id: null, jsonrpc: "2.0", method: "job", params: { job_id: "update", header, target, cert_version: 3 }},
      ].map((message) => JSON.stringify(message)).join("\n") + "\n"));
    });

    assert.deepEqual(jobs.map((job) => job.job_id), [ "login", "update" ]);
    assert.deepEqual(jobs.map((job) => job.submit_mode), [ "pearlhash", "pearlhash" ]);
  });
});

describe("Input limits and notification metadata", () => {
  test("oversized pool line buffer closes the pool", async () => {
    await withMockPool({ pool_time: { first_job_wait: 0.001 }}, async ({ socket, switched }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("data", Buffer.alloc(1024 * 1024 + 1, "a"));
      assert.equal(socket.destroyed, true);
      assert.equal(testGlobal.opt.pools[0].socket, null);
      assert.equal(switched(), true);
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
  });

  test("oversized generic pool-job fields close the pool", async () => {
    await withMockPool({ pool: { logged_in: true }, pool_time: { first_job_wait: 0.001 }},
      async ({ socket, switched }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "job",
          params: { algo: "cn/0", blob: "00", job_id: "job", target: "01",
            backend_request: "x".repeat(128 * 1024 + 1) },
        }) + "\n"));
        assert.equal(socket.destroyed, true);
        assert.equal(switched(), true);
        await new Promise((resolve) => setTimeout(resolve, 10));
      });
  });

  test("oversized generic pool worker IDs close the pool", async () => {
    await withMockPool({ pool: { logged_in: true }, pool_time: { first_job_wait: 0.001 }},
      async ({ socket, switched }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "job",
          params: { algo: "cn/0", blob: "00", job_id: "job", target: "01", id: "x".repeat(4097) },
        }) + "\n"));
        assert.equal(socket.destroyed, true);
        assert.equal(switched(), true);
        await new Promise((resolve) => setTimeout(resolve, 10));
      });
  });

  test("pool line limit counts UTF-8 bytes instead of JavaScript characters", async () => {
    await withMockPool({ pool_time: { first_job_wait: 0.001 }}, async ({ socket, switched }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("data", Buffer.from("é".repeat(1024 * 512 + 1)));
      assert.equal(socket.destroyed, true);
      assert.equal(switched(), true);
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
  });

  test("KawPow login response id is reused for later notify jobs", async () => {
  /** @type {PoolJob | undefined} */
    let jobMessage;
    await withMockPool({ pool: { pass: "~kawpow" }, pool_time: { first_job_wait: 0.001 }},
      async ({ socket, poolConfig }) => {
        pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
          jobMessage = job;
          return keepMiningJob(job);
        });
        socket.emit("data", Buffer.from(
          '{"jsonrpc":"2.0","id":1,"error":null,"result":{"id":"5122080","algo":"kawpow","extra_nonce":"ff81"}}\n' +
      '{"method":"mining.notify","params":["203d","' + "00".repeat(32) + '","' + "11".repeat(32) + '","' +
      "0000005eb993eef1b05c00000000000000000000000000000000000000000000" +
      '",true,4390582,"1b01e5f2"],"algo":"kawpow","id":null,"jsonrpc":"2.0"}\n'
        ));
        assert.ok(jobMessage);
        assert.equal(poolConfig.worker_id, "5122080");
        assert.equal(poolConfig.job_state.extra_nonce, "ff81");
        assert.equal(jobMessage.job_id, "203d");
        assert.equal(jobMessage.blob, "00".repeat(32) + "00000000000081ff");
        assert.equal(jobMessage.nonce, "ff81000000000000");
        assert.equal(jobMessage.nicehash_mask, "ffff000000000000");
        await new Promise((resolve) => setTimeout(resolve, 10));
      });
  });
});

describe("Share response accounting and error routing", () => {
  test("share drain waits for a pending response without changing accounting", async () => {
    await withMockPool({}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig["last_job"] = { job_id: "ready" };
      poolConfig["pending_submit_count"] = 1;
      let finished = false;
      const drain = pool.waitForPendingShares(250).then(() => { finished = true; });
      await new Promise((resolve) => setImmediate(resolve));
      assert.equal(finished, false);
      socket.emit("data", Buffer.from('{"id":3,"result":true}\n'));
      await drain;
      assert.equal(poolConfig.good_shares, 1);
      assert.equal(poolConfig["pending_submit_count"], 0);
    });
  });

  test("share drain is bounded when a pool never acknowledges", async () => {
    await withMockPool({}, async ({ poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig["last_job"] = { job_id: "ready" };
      poolConfig["pending_submit_count"] = 1;
      await pool.waitForPendingShares(25);
      assert.equal(poolConfig["pending_submit_count"], 1);
      assert.equal(poolConfig.good_shares, 0);
    });
  });

  test("share drain includes Cortex IDs and ignores disconnected pools", async () => {
    await withMockPool({}, async ({ poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig["last_job"] = { job_id: "ready" };
      poolConfig.pending_cortex_submit_ids = new Set([ 73 ]);
      let finished = false;
      const drain = pool.waitForPendingShares(250).then(() => { finished = true; });
      await new Promise((resolve) => setImmediate(resolve));
      assert.equal(finished, false);
      poolConfig.pending_cortex_submit_ids.clear();
      await drain;
      poolConfig["pending_submit_count"] = 1;
      poolConfig.socket = null;
      await pool.waitForPendingShares(0);
    });
  });

  test("Beam solutions drain on their results and optional Iron Fish replies do not delay shutdown", async () => {
    await withMockPool({ pool: { protocol: "beam" }}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig.last_job = { job_id: "job" };
      for (const nonce of [ "0000000000000001", "0000000000000002" ]) {
        pool.pool_write(0, { id: "job", method: "solution", nonce, output: "00" });
      }
      let finished = false;
      const drain = pool.waitForPendingShares(250).then(() => { finished = true; });
      await new Promise(resolve => setImmediate(resolve));
      assert.equal(finished, false);
      const reply = { id: "job", method: "result", code: 1 };
      sendLines(socket, { ...reply, id: "unknown" }, reply);
      assert.equal(poolConfig.good_shares, 1);
      assert.equal(poolConfig.pending_beam_submit_ids?.get("job"), 1);
      sendLines(socket, reply, reply);
      await drain;
      assert.equal(poolConfig["pending_submit_count"], 0);
      assert.equal(poolConfig.good_shares, 2);
      assert.equal(poolConfig.pending_beam_submit_ids?.size, 0);
    });
    await withMockPool({ pool: { protocol: "ironfish" }}, async ({ poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig.last_job = { job_id: "job" };
      pool.pool_write(0, { id: 2, method: "mining.submit", body: { miningRequestId: "job" }});
      assert.equal(poolConfig.pending_ironfish_submit_count, 1);
      assert.equal(poolConfig["pending_submit_count"], 0);
      assert.equal(poolConfig.response_timer, undefined);
      let finished = false;
      const drain = pool.waitForPendingShares(250).then(() => { finished = true; });
      await Promise.resolve();
      assert.equal(finished, true);
      await drain;
    });
  });

  test("Beam limits outstanding job IDs and resumes tracking when a reply arrives", async () => {
    const logs = await captureErrorLogs(async () => {
      await withMockPool({ pool: { protocol: "beam" }}, async ({ socket, poolConfig, writes }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        const solution = (/** @type {number} */ id) => ({ id, method: "solution" });
        for (let id = 0; id < 4096; ++id) { pool.pool_write(0, solution(id)); }
        pool.pool_write(0, solution(4096));
        assert.equal(writes.length, 4096);
        assert.equal(poolConfig.pending_beam_submit_ids?.size, 4096);
        sendLines(socket, { id: "12", method: "result", code: 1 });
        pool.pool_write(0, solution(4096));
        assert.equal(writes.length, 4097);
        assert.equal(poolConfig.pending_beam_submit_ids?.size, 4096);
        socket.emit("error", new Error("reconnect"));
        assert.equal(poolConfig.pending_beam_submit_ids, undefined);
      });
    });
    assert.ok(logs.some((line) => line.includes("Too many pending Beam submit job IDs")));
  });

  test("share drain rejects invalid timeout budgets", () => {
    for (const timeout of [ -1, Number.NaN, Infinity, 5001 ]) {
      assert.throws(() => pool.waitForPendingShares(timeout), RangeError);
    }
  });

  test("pool share response false is counted as rejected", async () => {
    await withMockPool({}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig["pending_submit_count"] = 1;
      socket.emit("data", Buffer.from('{"jsonrpc":"2.0","id":3,"error":null,"result":false}\n'));
      assert.equal(poolConfig.good_shares, 0);
      assert.equal(poolConfig.bad_shares, 1);
    });
  });

  test("pool share response true is counted as accepted", async () => {
    await withMockPool({}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig["pending_submit_count"] = 1;
      socket.emit("data", Buffer.from('{"jsonrpc":"2.0","id":3,"error":null,"result":true}\n'));
      assert.equal(poolConfig.good_shares, 1);
      assert.equal(poolConfig.bad_shares, 0);
    });
  });

  test("normal submit response id 3 counts once when stringified", async () => {
    await withMockPool({}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("data", Buffer.from('{"id":3,"result":true}\n'));
      assert.equal(poolConfig.good_shares, 0);
      poolConfig["pending_submit_count"] = 0;
      pool.pool_write(0, { jsonrpc: "2.0", id: 3, method: "mining.submit", params: []});
      assert.equal(poolConfig["pending_submit_count"], 1);
      for (const id of [ 4, "unknown" ]) {
        socket.emit("data", Buffer.from(JSON.stringify({ id, result: true }) + "\n"));
      }
      assert.equal(poolConfig.good_shares, 0);
      assert.equal(poolConfig.bad_shares, 0);
      socket.emit("data", Buffer.from('{"id":"3","result":true}\n'));
      assert.equal(poolConfig.good_shares, 1);
      assert.equal(poolConfig.bad_shares, 0);
      socket.emit("data", Buffer.from('{"id":3,"result":true}\n'));
      assert.equal(poolConfig.good_shares, 1);
    });
  });

  test("Cortex counts only pending submit response ids, once and out of order", async () => {
    await withMockPool({ pool: { protocol: "cortex" }}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      poolConfig.pending_cortex_submit_ids = new Set([ 73, 74 ]);
      for (const id of [ 4, 72, 75, 100, "073" ]) {
        socket.emit("data", Buffer.from(JSON.stringify({ id, result: true }) + "\n"));
      }
      assert.equal(poolConfig.good_shares, 0);
      assert.equal(poolConfig.bad_shares, 0);
      socket.emit("data", Buffer.from([
        { id: 74, result: [ "11".repeat(32), "", "22".repeat(32), 1 ]},
        { id: 73, result: false, error: { code: -1, message: "rejected" }},
      ].map((message) => JSON.stringify(message)).join("\n") + "\n"));
      assert.equal(poolConfig.good_shares, 1);
      assert.equal(poolConfig.bad_shares, 1);
      socket.emit("data", Buffer.from('{"id":74,"result":true}\n'));
      assert.equal(poolConfig.good_shares, 1);
    });
  });

  test("duplicate subscribe responses do not disturb pending authorization", async () => {
    await withMockPool({
      pool: { protocol: "raven", use_subscribe: true },
      opt: { job: { algo: "kawpow" }},
    }, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      socket.emit("connect");
      assert.equal(poolConfig["pending_subscribe"], true);
      socket.emit("data", Buffer.from('{"id":1,"result":true,"error":null}\n'));
      assert.equal(poolConfig["pending_subscribe"], false);
      assert.equal(poolConfig.pending_authorize, true);
      socket.emit("data", Buffer.from('{"id":1,"result":{"id":"mutated"},"error":null}\n'));
      assert.equal(poolConfig.worker_id, undefined);
      assert.equal(poolConfig.pending_authorize, true);
      socket.emit("data", Buffer.from('{"id":1,"result":null,"error":{"code":-1}}\n'));
      assert.equal(poolConfig.pending_authorize, true);
      socket.emit("data", Buffer.from('{"id":2,"result":true,"error":null}\n'));
      assert.equal(poolConfig.logged_in, true);
      assert.equal(poolConfig.pending_authorize, false);
    });
  });

  test("Conflux share result arrays require an explicit true", async () => {
    const responses = [
      { result: true, good: 1, bad: 0 },
      { result: false, good: 0, bad: 1 },
      { result: [ true ], good: 1, bad: 0 },
      { result: [ false, "array rejection reason" ], good: 0, bad: 1 },
      { result: [], good: 0, bad: 1 },
      { result: [ 1 ], good: 0, bad: 1 },
      { result: [ true ], error: { code: 31, message: "rpc rejection reason" }, good: 0, bad: 1 },
      {
        result: [ false, "array-reason-marker cfx-test-user.worker cfx-test-password" ],
        pool: { login: "cfx-test-user.worker", pass: "cfx-test-password" }, good: 0, bad: 1,
      },
    ];
    const logs = await captureErrorLogs(async () => {
      for (const response of responses) {
        await withMockPool({ pool: { protocol: "conflux", ...response.pool }}, async ({ socket, poolConfig }) => {
          pool.connect_pool_throttle(0, unexpectedPoolJob);
          poolConfig["pending_submit_count"] = 1;
          socket.emit("data", Buffer.from(JSON.stringify({
            jsonrpc: "2.0", id: 3, error: response.error || null, result: response.result,
          }) + "\n"));
          assert.equal(poolConfig.good_shares, response.good);
          assert.equal(poolConfig.bad_shares, response.bad);
        });
      }
    });
    assert.ok(logs.some((message) => message.includes("array rejection reason")));
    const rpcErrors = logs.filter((message) => message.includes("rpc rejection reason"));
    assert.equal(rpcErrors.length, 1);
    const rpcError = rpcErrors[0];
    assert.ok(rpcError);
    assert.equal(rpcError.includes("array rejection reason"), false);
    const redactedArrayReason = logs.find((message) => message.includes("array-reason-marker"));
    assert.ok(redactedArrayReason);
    assert.equal(redactedArrayReason.includes("cfx-test-user.worker"), false);
    assert.equal(redactedArrayReason.includes("cfx-test-password"), false);
    assert.match(redactedArrayReason, /<redacted>/);
  });

  test("unknown notifications and invalid response IDs do not count as shares", async () => {
    await withMockPool({}, async ({ socket, poolConfig }) => {
      pool.connect_pool_throttle(0, unexpectedPoolJob);
      for (const message of [
        { method: "mining.notify", id: 3, params: []},
        { method: "mining.notify", id: null, params: []},
        { method: "mining.notify", params: []},
        { id: null, result: true },
        { id: {}, result: true },
      ]) {
        socket.emit("data", Buffer.from(JSON.stringify(message) + "\n"));
      }
      assert.equal(poolConfig.good_shares, 0);
      assert.equal(poolConfig.bad_shares, 0);
    });
  });

  test("Iron Fish nested errors accept string IDs and route unknown handshake errors", async () => {
    const logs = await captureErrorLogs(async () => {
      await withMockPool({ pool: { protocol: "ironfish", login: "ironfish-wallet", pass: "secret" }},
        async ({ socket, poolConfig }) => {
          pool.connect_pool_throttle(0, unexpectedPoolJob);
          socket.emit("data", Buffer.from(JSON.stringify({
            id: 0, error: { id: 1, message: "Iron Fish login failed" },
          }) + "\n"));
          assert.equal(poolConfig.logged_in, false);
          assert.equal(poolConfig.bad_shares, 0);

          socket.emit("data", Buffer.from(JSON.stringify({
            id: 0, error: { id: "1", message: "Iron Fish string login failed" },
          }) + "\n"));
          assert.equal(poolConfig.logged_in, false);
          assert.equal(poolConfig.bad_shares, 0);

          for (let request = 0; request < 3; ++request) {
            pool.pool_write(0, { id: 2, method: "mining.submit", body: { miningRequestId: request }});
          }
          socket.emit("data", Buffer.from(JSON.stringify({
            id: 0, error: { id: 2, message: "Iron Fish submit failed" },
          }) + "\n"));
          assert.equal(poolConfig.bad_shares, 1);

          socket.emit("data", Buffer.from(JSON.stringify({
            id: 0, error: { id: "2", message: "Iron Fish string submit failed" },
          }) + "\n"));
          assert.equal(poolConfig.bad_shares, 2);

          socket.emit("data", Buffer.from(JSON.stringify({
            id: 0, method: "mining.subscribed",
            error: { id: 2, message: "Iron Fish method login failed" },
          }) + "\n"));
          assert.equal(poolConfig.logged_in, false);
          assert.equal(poolConfig.bad_shares, 2);

          poolConfig.logged_in = true;
          socket.emit("data", Buffer.from(JSON.stringify({
            id: 0, method: "mining.submitted",
            error: { id: 1, message: "Iron Fish method submit failed" },
          }) + "\n"));
          assert.equal(poolConfig.bad_shares, 3);

          poolConfig.logged_in = true;
          socket.emit("data", Buffer.from(JSON.stringify({
            id: 0, error: { id: 99, message: "Iron Fish unknown error ironfish-wallet secret" },
          }) + "\n"));
          assert.equal(poolConfig.bad_shares, 3);
        }
      );
    });
    assert.ok(logs.some((message) => message.includes("Login to the pool failed")));
    assert.ok(logs.some((message) => message.includes("Iron Fish submit failed")));
    assert.ok(logs.some((message) => message.includes("Iron Fish string submit failed")));
    assert.ok(logs.some((message) => message.includes("Iron Fish method submit failed")));
    const unknownError = logs.find((message) => message.includes("Iron Fish unknown error"));
    assert.ok(unknownError);
    assert.equal(unknownError.includes("ironfish-wallet"), false);
    assert.equal(unknownError.includes("secret"), false);
    assert.match(unknownError, /<redacted>/);
  });

  test("Stratum object and array errors are shown with credentials redacted", async () => {
    const logs = await captureErrorLogs(async () => {
      await withMockPool({ pool: {
        protocol: "pearlhash", login: "pearl-wallet", pass: "pearl-secret",
      }}, async ({ socket, poolConfig }) => {
        pool.connect_pool_throttle(0, unexpectedPoolJob);
        poolConfig["pending_submit_count"] = 2;
        for (const error of [
          { msg: "pearl-wallet rejected pearl-secret" },
          [ 23, "pearl-wallet rejected pearl-secret", null ],
        ]) {
          socket.emit("data", Buffer.from(JSON.stringify({ id: 3, error }) + "\n"));
        }
        assert.equal(poolConfig.good_shares, 0);
        assert.equal(poolConfig.bad_shares, 2);
      });
    });
    assert.ok(logs.some((message) => message.includes("rejected")));
    assert.ok(logs.some((message) => message.includes("<redacted>")));
    assert.ok(logs.every((message) => !message.includes("pearl-wallet")));
    assert.ok(logs.every((message) => !message.includes("pearl-secret")));
  });

  test("non-C29 pool jobs preserve provided blob_hex and nonceoffset", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    assert.equal(typeof setJob, "function");

    setJob({ algo: "cn/0", blob_hex: "ab".repeat(11), nonceoffset: 7, difficulty: 1, id: "worker", job_id: "job" });

    const jobMessage = miner.sentMessages.find((msg) => msg.type === "job");
    assert.ok(jobMessage);
    assert.ok(jobMessage.job);
    assert.equal(jobMessage.job.blob_hex, "ab".repeat(11));
    assert.equal(jobMessage.job.nonceoffset, 7);
  });
});

describe("Earlier pool job shares", () => {
  // Captured before withMockPool stubs it, so a test can return to the primary through the real failover path.
  const realSwitchPool = pool.switch_pool;
  const createMessages = require("../../miner/messages");
  const submission = require("../../miner/submission");
  const net = require("node:net");
  /** @param {string | number} job_id @param {number} height */
  const moJob = (job_id, height, parent = "ab") => ({ method: "job", params: {
    algo: "rx/0", blob: "10108181818101" + parent.repeat(32) + "00".repeat(4), job_id,
    target: "ffffffff", height, seed_hash: "11".repeat(32) }});

  /**
   * Run the real pool and result handler against a logged-in mock pool. Its setJob issues a fresh token per dispatch
   * like miner/jobs.js, and `result` reports a share of a job object and returns the job IDs it submitted.
   * @param {Pick<Parameters<typeof withMockPool>[0], "pool" | "opt">} options
   * @param {(harness: {socket: NonNullable<Parameters<typeof withMockPool>[0]["socket"]>,
   *   poolConfig: ReturnType<typeof mockPoolConfig>, logs: string[], writes: UnknownRecord[],
   *   setJob: (job: PoolJob) => MiningJob, notify: (...messages: unknown[]) => void,
   *   result: (job: {job_id?: unknown, job_token?: unknown} | null | undefined, extra?: UnknownRecord) => unknown[]}
   * ) => unknown} callback
   */
  async function withResults(options, callback) {
    await withMockPool({ ...options, pool: { logged_in: true, ...options.pool }}, async ({ socket, writes, poolConfig }) => {
      /** @type {string[]} */
      const logs = [];
      const capture = (/** @type {string} */ message) => { logs.push(message); };
      const previousLogs = { log: helper.log, log1: helper.log1, log2: helper.log2, log_err: helper.log_err };
      Object.assign(helper, { log: capture, log1: capture, log2: capture, log_err: capture });
      try {
        let token = 0;
        const setJob = (/** @type {PoolJob} */ job) => {
          job.job_token = String(++token);
          return keepMiningJob(job);
        };
        const { messageHandler } = createMessages({
          fs: require("node:fs"), h: helper, p: pool, opt: /** @type {MinerOptions} */ (/** @type {unknown} */ (testGlobal.opt)),
          submission, test: { result: "", result_hash_hex: null, thread_tested: 0 }, exit: () => false,
          getLastJob: () => null, getAlgoParamsBenchCallback: () => null, restartWorkers: () => Promise.resolve(),
          setTimeout: () => undefined,
        });
        pool.connect_pool_throttle(0, setJob);
        const result = (/** @type {{job_id?: unknown, job_token?: unknown} | null | undefined} */ job,
          /** @type {UnknownRecord} */ extra = {}) => {
          const before = writes.length;
          messageHandler({ thread_id: 0, type: "result", value: {
            pool_id: "0", job_id: String(job?.job_id), job_token: job?.job_token, worker_id: "worker",
            nonce: "0000000000000001", hash: "00".repeat(32), mix_hash: "22".repeat(32), ...extra }});
          return writes.slice(before).map((write) => {
            const params = write["params"];
            if (Array.isArray(params)) { return params[1]; }
            const submit = /** @type {UnknownRecord | undefined} */ (params ?? write["body"]);
            return submit?.["job_id"] ?? submit?.["miningRequestId"] ?? write["id"];
          });
        };
        await callback({ socket, poolConfig, logs, writes, setJob, notify: (...messages) => sendLines(socket, ...messages),
          result });
      } finally {
        Object.assign(helper, previousLogs);
      }
    });
  }

  test("a refresh submits an earlier share under its own job ID and tracks one in flight", async () => {
    await withResults({}, async ({ poolConfig, logs, writes, notify, result }) => {
      notify(moJob("a", 100));
      const first = poolConfig.last_job;
      notify(moJob("b", 100));
      assert.deepEqual(result(first), [ "a" ]);
      assert.deepEqual(result(first), []);
      assert.deepEqual(result(poolConfig.last_job), [ "b" ]);
      const firstRequest = writes[0]?.["id"];
      assert.equal(typeof firstRequest, "number");
      assert.notEqual(firstRequest, 3);
      assert.equal(writes[1]?.["id"], 3);
      notify({ id: 3, result: true }, { id: 71, result: false });
      assert.deepEqual(result(first), []);
      let complete = false;
      const drain = pool.waitForPendingShares(250).then(() => { complete = true; });
      await new Promise((resolve) => setImmediate(resolve));
      assert.equal(complete, false);
      notify({ id: String(firstRequest), result: { status: "OK" }}, { id: firstRequest, result: false });
      await drain;
      assert.equal(poolConfig.good_shares, 2);
      assert.equal(poolConfig.bad_shares, 0);
      assert.deepEqual(result(first), [ "a" ]);
      assert.notEqual(writes[2]?.["id"], firstRequest);
      assert.equal(logs.filter((line) => line.includes("Share of the earlier job accepted")).length, 1);
    });
  });

  test("a new block drops the earlier job's results", async () => {
    await withResults({}, ({ poolConfig, notify, result }) => {
      notify(moJob("a", 100));
      const first = poolConfig.last_job;
      notify(moJob("b", 101));
      assert.deepEqual(result(first), []);
      // Different seeds and observable same-height reorganizations also clear the history.
      notify(moJob("c", 101));
      const sameChain = poolConfig.last_job;
      notify({ method: "job", params: { ...moJob("d", 101).params, seed_hash: "33".repeat(32) }});
      assert.deepEqual(result(sameChain), []);
      notify(moJob("e", 101));
      const priorParent = poolConfig.last_job;
      notify(moJob("f", 101, "cd"));
      assert.deepEqual(result(priorParent), []);
      assert.deepEqual(result(poolConfig.last_job), [ "f" ]);
    });
  });

  for (const algo of [ "rx/0", "panthera", "cn/0", "cn/gpu", "cn-heavy/xhv", "cn-lite/0", "cn-pico/0",
    "argon2/chukwa", "argon2/chukwav2", "argon2/wrkz" ]) {
    test(`${algo} login jobs retain only shares with the same CryptoNote parent`, async () => {
      await withResults({}, ({ poolConfig, notify, result, writes }) => {
        const publish = (/** @type {string} */ id, /** @type {string} */ parent) => {
          const job = moJob(id, 100, parent);
          notify({ ...job, params: { ...job.params, algo }});
        };
        publish("a", "ab");
        const first = poolConfig.last_job;
        publish("b", "ab");
        assert.deepEqual(result(first), [ "a" ]);
        notify({ id: writes[0]?.["id"], result: true });
        const second = poolConfig.last_job;
        publish("c", "cd");
        assert.deepEqual(result(first), []);
        assert.deepEqual(result(second), []);
        assert.deepEqual(result(poolConfig.last_job), [ "c" ]);
      });
    });
  }

  test("a CryptoNote-shaped byte sequence in a different header family is not a parent hash", async () => {
    await withResults({}, ({ poolConfig, notify, result }) => {
      const publish = (/** @type {string} */ id, /** @type {string} */ bytes) => {
        const job = moJob(id, 100, bytes);
        notify({ ...job, params: { ...job.params, algo: "xelishashv3", blob: job.params.blob.padEnd(224, "0") }});
      };
      publish("a", "ab");
      const first = poolConfig.last_job;
      publish("b", "cd");
      assert.deepEqual(result(first), [ "a" ]);
    });
  });

  test("login jobs use either seed field and compare the previous hash in Verthash headers", async () => {
    await withResults({}, ({ poolConfig, notify, result, writes }) => {
      notify(moJob("a", 100));
      const first = poolConfig.last_job;
      const publish = (/** @type {string} */ id, /** @type {string} */ seed) =>
        notify({ method: "job", params: { ...moJob(id, 100).params, seed_hash: undefined, seed_hex: seed.repeat(32) }});
      publish("b", "11");
      assert.deepEqual(result(first), [ "a" ]);
      notify({ id: writes[0]?.["id"], result: true });
      const second = poolConfig.last_job;
      publish("c", "22");
      assert.deepEqual(result(first), []);
      assert.deepEqual(result(second), []);
    });
    await withResults({}, ({ poolConfig, notify, result, writes }) => {
      const publish = (/** @type {number} */ id, /** @type {string} */ parent) => notify({ method: "job", params: {
        algo: "verthash", job_id: id, height: 100, difficulty: 1,
        blob_hex: "20000000" + parent.repeat(32) + id.toString(16).padStart(88, "0"),
      }});
      publish(1, "11");
      const first = poolConfig.last_job;
      publish(2, "11");
      assert.deepEqual(result(first), [ 1 ]);
      notify({ id: writes[0]?.["id"], result: true });
      const second = poolConfig.last_job;
      publish(3, "22");
      assert.deepEqual(result(first), []);
      assert.deepEqual(result(second), []);
    });
  });

  test("a reconnect drops the earlier job's results", async () => {
    await withResults({}, ({ socket, poolConfig, setJob, notify, result, writes }) => {
      notify(moJob("a", 100));
      const first = poolConfig.last_job;
      notify(moJob("b", 100));
      assert.deepEqual(result(first), [ "a" ]);
      const firstRequestId = writes[0]?.["id"];
      socket.emit("error", new Error("reconnect"));
      assert.equal(poolConfig["pending_retained_share"], undefined);
      assert.deepEqual(result(first), []);
      const next = Object.assign(new events.EventEmitter(), {
        write: (/** @type {string} */ message) => { writes.push(JSON.parse(message)); }, destroy: noOp,
      });
      net.connect = /** @type {typeof net.connect} */ (/** @type {unknown} */ (() => next));
      poolConfig.last_connect_time = 0;
      pool.connect_pool_throttle(0, setJob);
      poolConfig.logged_in = true;
      sendLines(next, moJob("a", 100));
      const restarted = poolConfig.last_job;
      sendLines(next, moJob("b", 100));
      assert.deepEqual(result(first), []);
      assert.deepEqual(result(restarted), [ "a" ]);
      const secondRequestId = writes[1]?.["id"];
      assert.notEqual(secondRequestId, firstRequestId);
      notify({ id: firstRequestId, result: false }, { id: secondRequestId, result: false });
      sendLines(next, { id: firstRequestId, result: false }, { id: secondRequestId, result: true });
      assert.equal(poolConfig.good_shares, 1);
      assert.equal(poolConfig.bad_shares, 0);
    });
  });

  test("a donation switch and the return to the primary drop the earlier job's results", async () => {
    await withResults({ opt: { pool_ids: { active: 0, primary: 0, donate: 1 }}}, ({ poolConfig, setJob, notify, result }) => {
      testGlobal.opt.pools.push(mockPoolConfig());
      notify(moJob("a", 100));
      const first = poolConfig.last_job;
      notify(moJob("b", 100));
      const second = poolConfig.last_job;
      // The donation pool's first job makes it active; the primary keeps only its current job.
      testGlobal.opt.pool_ids.active = 1;
      assert.deepEqual(result(first), []);
      // A primary job received during donation becomes the first dispatched job on reactivation.
      notify(moJob("c", 100));
      const inactive = poolConfig.last_job;
      // Donation ends through failover, which re-dispatches the primary's stored job under a new token.
      realSwitchPool(1, setJob);
      assert.equal(testGlobal.opt.pool_ids.active, 0);
      assert.equal(poolConfig.last_job, inactive);
      assert.deepEqual(result(first), []);
      assert.deepEqual(result(second), []);
      assert.deepEqual(result(inactive), [ "c" ]);
      notify(moJob("d", 100));
      assert.deepEqual(result(inactive), [ "c" ]);
    });
  });

  test("clean and malformed flags invalidate earlier Raven, Ergo, Equihash and Verthash jobs", async () => {
    const fixtures = [
      {
        protocol: "raven", algo: "kawpow",
        params: (/** @type {string} */ id, /** @type {unknown} */ clean, parent = "11") =>
          [ id, id.padEnd(64, "0"), parent.repeat(32), "00000000ff" + "00".repeat(27), clean, 100 ],
      },
      {
        protocol: "erg", algo: "autolykos2",
        params: (/** @type {string} */ id, /** @type {unknown} */ clean) =>
          [ id, 100, id.padEnd(64, "0"), "", "", 2, "999", "00000001", clean ],
      },
      {
        protocol: "zelhash", algo: "zelhash",
        params: (/** @type {string} */ id, /** @type {unknown} */ clean, parent = "11") =>
          [ id, "04000000", parent.repeat(32), id.padEnd(64, "0"), "00".repeat(32), "00000001", "1d00ffff", clean ],
      },
      {
        protocol: "verthash", algo: "verthash",
        params: (/** @type {string} */ id, /** @type {unknown} */ clean, parent = "11") =>
          [ id, parent.repeat(32), "aa", "bb", [], "20000000", "1d00ffff", "00000001", clean ],
      },
    ];
    for (const { protocol, algo, params } of fixtures) {
      await withResults({ pool: { protocol }, opt: { job: { algo }}}, ({ poolConfig, notify, result, writes }) => {
        const publish = (/** @type {string} */ id, /** @type {unknown} */ clean, parent = "11") =>
          notify({ method: "mining.notify", params: params(id, clean, parent) });
        const proof = { solution: "34" + "ff".repeat(52) };
        publish("a", true);
        const first = poolConfig.last_job;
        publish("b", false);
        const second = poolConfig.last_job;
        assert.deepEqual(result(first, proof), [ "a" ], protocol);
        notify({ id: writes[0]?.["id"], result: true });
        publish("c", true);
        assert.deepEqual(result(second, proof), [], protocol);
        const third = poolConfig.last_job;
        publish("d", "false");
        assert.deepEqual(result(third, proof), [], protocol);
        assert.deepEqual(result(poolConfig.last_job, proof), [ "d" ], protocol);
        const fourth = poolConfig.last_job;
        if (protocol !== "erg") {
          publish("e", false, "22");
          assert.deepEqual(result(fourth, proof), [], protocol);
        }
      });
    }
  });

  test("an undecodable notify clears earlier-job eligibility before the next valid job", async () => {
    await withResults({ pool: { protocol: "raven" }, opt: { job: { algo: "kawpow" }}}, ({ poolConfig, notify, result }) => {
      const publish = (/** @type {string} */ id) => notify({ method: "mining.notify",
        params: [ id, id.padEnd(64, "0"), "11".repeat(32), "00000000ff" + "00".repeat(27), false, 100 ]});
      publish("a");
      const first = poolConfig.last_job;
      publish("b");
      const second = poolConfig.last_job;
      notify({ method: "mining.notify", params: [ "c", "22".repeat(32), "11".repeat(32) ]});
      assert.deepEqual(result(first), []);
      publish("d");
      assert.deepEqual(result(second), []);
      assert.deepEqual(result(poolConfig.last_job), [ "d" ]);
    });
  });

  test("dialects without a provable block identity keep dropping earlier jobs' results", async () => {
    const eth = (/** @type {string} */ job_id) => ({ method: "mining.notify",
      params: [ job_id, "11".repeat(32), job_id.padEnd(64, "0"), false ]});
    await withResults({ pool: { protocol: "eth" }, opt: { job: { algo: "etchash" }}}, ({ poolConfig, notify, result }) => {
      notify(eth("a"));
      const first = poolConfig.last_job;
      notify(eth("b"));
      assert.deepEqual(result(first), []);
      assert.deepEqual(result(poolConfig.last_job), [ "b" ]);
    });
    // A login job without a height proves no block either.
    await withResults({}, ({ poolConfig, notify, result }) => {
      notify({ method: "job", params: { ...moJob("a", 1).params, height: undefined }});
      const first = poolConfig.last_job;
      notify({ method: "job", params: { ...moJob("b", 1).params, height: undefined }});
      assert.deepEqual(result(first), []);
    });
  });

  test("a concurrent current-job rejection stops retention while preserving the earlier share's acceptance", async () => {
    await withResults({}, ({ socket, poolConfig, logs, writes, notify, result }) => {
      notify(moJob("a", 100));
      const first = poolConfig.last_job;
      notify(moJob("b", 100));
      const second = poolConfig.last_job;
      // A reject with no earlier-job share pending leaves retention on.
      assert.deepEqual(result(second), [ "b" ]);
      notify({ id: 3, error: { message: "Low difficulty share" }});
      assert.deepEqual(result(second), [ "b" ]);
      assert.deepEqual(result(first), [ "a" ]);
      const retainedId = writes.at(-1)?.["id"];
      notify({ id: 3, result: { status: "REJECTED" }}, { id: retainedId, result: true });
      assert.equal(poolConfig.bad_shares, 2);
      notify(moJob("c", 100));
      assert.deepEqual(result(second), []);
      assert.deepEqual(result(poolConfig.last_job), [ "c" ]);
      assert.equal(poolConfig.good_shares, 1);
      assert.equal(logs.filter((line) => line.includes("Share of the earlier job accepted")).length, 1);
      assert.equal(logs.filter((line) => line.includes("Dropping results of earlier jobs")).length, 1);
      // The next connection starts retaining again.
      socket.emit("error", new Error("reconnect"));
      assert.equal(poolConfig["retention_disabled"], undefined);
    });
  });

  test("an accepted=false reply counts as a rejection for an earlier login share", async () => {
    await withResults({}, ({ poolConfig, notify, result, writes }) => {
      notify(moJob("a", 100));
      const first = poolConfig.last_job;
      notify(moJob("b", 100));
      assert.deepEqual(result(first), [ "a" ]);
      notify({ id: writes[0]?.["id"], result: { accepted: false }});
      assert.equal(poolConfig.good_shares, 0);
      assert.equal(poolConfig.bad_shares, 1);
      assert.equal(poolConfig["retention_disabled"], true);
      assert.deepEqual(result(first), []);
    });
  });

  test("the connection keeps only the three latest earlier jobs", async () => {
    await withResults({}, ({ poolConfig, notify, result }) => {
      const jobs = [];
      for (const id of [ "a", "b", "c", "d", "e", "f" ]) {
        notify(moJob(id, 100));
        jobs.push(poolConfig.last_job);
      }
      const ring = /** @type {PoolJob[]} */ (poolConfig["retained_jobs"]);
      assert.deepEqual(ring.map((job) => job.job_id), [ "e", "d", "c" ]);
      assert.deepEqual(result(jobs[1]), []);
      assert.deepEqual(result(jobs[2]), [ "c" ]);
    });
  });

  test("wire ID reuse evicts old tokens, including numeric IDs and A to B to A reuse", async () => {
    await withResults({}, ({ poolConfig, notify, result }) => {
      notify(moJob(1, 100));
      const first = poolConfig.last_job;
      notify(moJob("b", 100));
      const second = poolConfig.last_job;
      notify(moJob("1", 100));
      const third = poolConfig.last_job;
      assert.deepEqual(result(first), []);
      assert.deepEqual(result(third), [ "1" ]);
      notify(moJob("1", 100));
      assert.deepEqual(result(third), []);
      notify(moJob("c", 100));
      assert.deepEqual(result(first), []);
      assert.deepEqual(result(third), []);
      assert.deepEqual(result(second), [ "b" ]);
    });
  });

  test("malformed earlier shares and missing or failed sockets leave no pending share", async () => {
    await withResults({}, async ({ socket, poolConfig, logs, notify, result }) => {
      notify(moJob("a", 100));
      const first = poolConfig.last_job;
      notify(moJob("b", 100));
      const second = poolConfig.last_job;
      assert.deepEqual(result(first, { hash: undefined, mix_hash: undefined }), []);
      assert.equal(poolConfig["pending_retained_share"], undefined);
      assert.deepEqual(result(second), [ "b" ]);
      notify({ id: 3, result: false });
      assert.equal(poolConfig["retention_disabled"], undefined);
      poolConfig.socket = null;
      assert.deepEqual(result(first), []);
      assert.equal(poolConfig["pending_retained_share"], undefined);
      poolConfig.socket = socket;
      socket.write = () => { throw new Error("write failed"); };
      assert.deepEqual(result(first), []);
      assert.equal(poolConfig["pending_retained_share"], undefined);
      assert.ok(logs.some((line) => line.includes("Invalid compute core message")));
      assert.ok(logs.every((line) => !line.includes("Submitting a share of the earlier job")));
      await new Promise((resolve) => setImmediate(resolve));
      assert.equal(poolConfig.socket, null);
    });
  });

  test("a retained Conflux rejection is tracked after a switch to Iron Fish on the same connection", async () => {
    const password = "mock-secret-job-id";
    const conflux = (/** @type {string} */ id) => ({
      algo: "octopus", method: "mining.notify", params: [ id, 100, "11".repeat(32), "0xffff" ],
    });
    await withResults({ pool: { use_subscribe: false, pass: password, extensions: [ "mo-native" ],
      requested_algos: [ "octopus", "fishhash" ]}, opt: { log_level: 2 }},
    ({ poolConfig, logs, writes, notify, result }) => {
      notify(conflux(password));
      const first = poolConfig.last_job;
      notify(conflux("b"));
      const second = poolConfig.last_job;
      assert.deepEqual(result(first), [ password ]);
      const firstRequest = writes[0]?.["id"];
      assert.notEqual(firstRequest, 3);
      assert.deepEqual(result(second), [ "b" ]);
      notify({
        algo: "fishhash", method: "mining.notify", body: { miningRequestId: 1, header: "00".repeat(180) },
      });
      assert.equal(poolConfig.inferred_protocol, "ironfish");
      notify({ id: firstRequest, result: [ false, "Invalid job " + password ]});
      assert.equal(poolConfig.good_shares, 0);
      assert.equal(poolConfig.bad_shares, 1);
      assert.equal(poolConfig["retention_disabled"], true);
      assert.equal(poolConfig["pending_retained_share"], undefined);
      assert.equal(poolConfig["pending_submit_count"], 1);
      notify({ id: 3, result: true }, { id: firstRequest, result: true });
      assert.equal(poolConfig["pending_submit_count"], 0);
      assert.equal(poolConfig.good_shares, 1);
      assert.equal(poolConfig.bad_shares, 1);
      notify(conflux("c"));
      assert.deepEqual(result(second), []);
      assert.ok(logs.some((line) => line.includes("Share of the earlier job rejected") &&
        line.includes('"Invalid job <redacted>"')));
      assert.ok(logs.every((line) => !line.includes(password)));
    });
  });

  test("earlier-job submits and their reject reasons are logged like any share, with credentials redacted", async () => {
    const login = "wallet-address.rig";
    await withResults({ pool: { login, pass: "pool-secret" }, opt: { log_level: 2 }},
      ({ socket, poolConfig, logs, writes, notify, result }) => {
        notify(moJob("a", 100));
        const first = poolConfig.last_job;
        notify(moJob("b", 100));
        // Without a pool-assigned ID the login dialect submits the login itself as the worker ID.
        const share = { worker_id: login };
        poolConfig.socket = null;
        assert.deepEqual(result(first, share), []);
        assert.equal(logs.filter((line) => line.includes("Sent to the closed pool socket: ")).length, 1);
        poolConfig.socket = socket;
        assert.deepEqual(result(first, share), [ "a" ]);
        const request = writes[0]?.["id"];
        const sent = logs.filter((line) => line.includes("Sent to the pool: "));
        assert.equal(sent.length, 1);
        assert.ok(sent[0]?.includes(`"id":${request},"method":"submit","params":{"job_id":"a",`));
        assert.ok(sent[0]?.includes('"id":"<redacted>"'));
        notify({ id: request, error: { message: `Block expired for ${login} pool-secret` }});
        assert.ok(logs.some((line) => line.includes(
          'Share of the earlier job rejected by the pool (0/1): "Block expired for <redacted> <redacted>"')));
        assert.ok(logs.every((line) => !/wallet-address|pool-secret/.test(line)));
      });
  });

  test("a current Conflux rejection disables retention after a native switch to Iron Fish", async () => {
    await withResults({ pool: { use_subscribe: false, extensions: [ "mo-native" ],
      requested_algos: [ "octopus", "fishhash" ]}}, ({ poolConfig, writes, notify, result }) => {
      const conflux = (/** @type {string} */ id) => ({
        algo: "octopus", method: "mining.notify", params: [ id, 100, "11".repeat(32), "0xffff" ],
      });
      notify(conflux("a"));
      const first = poolConfig.last_job;
      notify(conflux("b"));
      assert.deepEqual(result(first), [ "a" ]);
      assert.deepEqual(result(poolConfig.last_job), [ "b" ]);
      notify({ algo: "fishhash", method: "mining.notify", body: { miningRequestId: 1, header: "00".repeat(180) }});
      notify({ id: 3, result: [ false, "Low difficulty share" ]});
      assert.equal(poolConfig["pending_submit_count"], 0);
      assert.equal(poolConfig.bad_shares, 1);
      assert.equal(poolConfig["retention_disabled"], true);
      notify({ id: writes[0]?.["id"], result: true });
      assert.equal(poolConfig.good_shares, 1);
    });
  });

  for (const switchBack of [ false, true ]) {
    const state = switchBack ? "after switching back" : "while active";
    test(`JSON-RPC share errors route separately from Iron Fish errors ${state}`, async () => {
      await withResults({ pool: { use_subscribe: false, extensions: [ "mo-native" ],
        requested_algos: [ "rx/0", "fishhash" ]}}, ({ poolConfig, notify, result, writes }) => {
        notify(moJob("a", 100));
        const first = poolConfig.last_job;
        notify(moJob("b", 100));
        assert.deepEqual(result(first), [ "a" ]);
        assert.deepEqual(result(poolConfig.last_job), [ "b" ]);
        const retainedId = writes[0]?.["id"];
        assert.equal(retainedId, 73);
        notify({ algo: "fishhash", method: "mining.notify", body: { miningRequestId: 1, header: "00".repeat(180) }});
        if (switchBack) { notify(moJob("c", 100)); }
        const error = { id: "1", message: "Iron Fish subscription failed" };
        notify({ id: retainedId, error }, { id: 3, error });
        assert.equal(poolConfig.logged_in, switchBack);
        assert.equal(poolConfig.pending_retained_share?.id, retainedId);
        assert.equal(poolConfig["pending_submit_count"], 1);
        assert.equal(poolConfig.bad_shares, 0);
        assert.equal(poolConfig["retention_disabled"], undefined);
        for (const id of [ 3, retainedId ]) {
          notify({ jsonrpc: "2.0", id, error: { code: -32602, id, message: "Invalid submission" }});
        }
        assert.equal(poolConfig.pending_retained_share, undefined);
        assert.equal(poolConfig["pending_submit_count"], 0);
        assert.equal(poolConfig.bad_shares, 2);
        assert.equal(poolConfig["retention_disabled"], true);
      });
    });
  }

  for (const source of [ "beamhash3", "fishhash" ]) {
    test(`delayed ${source} share outcomes apply after a native switch to login`, async () => {
      const password = "native-submit-password";
      const isBeam = source === "beamhash3";
      const description = `delayed share failure ${password}`;
      await withResults({ pool: { use_subscribe: false, pass: password, extensions: [ "mo-native" ],
        requested_algos: [ source, "rx/0" ]}, opt: { log_level: 2 }}, ({ poolConfig, logs, notify, result }) => {
        const publish = (/** @type {number | string} */ id) => notify(isBeam
          ? { algo: source, id, method: "job", input: "11".repeat(32), difficulty: 1 }
          : { algo: source, method: "mining.notify", body: { miningRequestId: id, header: "00".repeat(180) }});
        const sourceShare = (/** @type {number | string} */ id) => {
          publish(id);
          assert.deepEqual(result(poolConfig.last_job, isBeam ? { solution: "00".repeat(104) } : {}), [ id ]);
        };
        const switchToLogin = () => {
          notify(moJob("a", 100));
          const earlier = poolConfig.last_job;
          notify(moJob("b", 100));
          assert.equal(poolConfig.inferred_protocol, "login");
          assert.deepEqual(result(earlier), [ "a" ]);
        };

        sourceShare(81);
        switchToLogin();
        const accepted = isBeam ? { id: "81", method: "result", code: 1 }
          : { id: 0, method: "mining.submitted", body: { result: true }};
        if (isBeam) {
          notify({ id: "login", method: "result", code: 2, description },
            { id: "81", method: "result", code: 0, nonceprefix: "aabb" },
            { id: "99", method: "result", code: 2, description });
          assert.equal(poolConfig.job_state.beam_nonceprefix, undefined);
        } else {
          notify({ id: 2, error: { message: description }},
            { id: 0, method: "mining.submitted", body: { result: "invalid" }},
            { id: 0, method: "mining.subscribed", error: { id: 2, message: description }},
            { id: poolConfig.pending_retained_share?.id, error: { id: 1, message: description }});
        }
        assert.equal(poolConfig.logged_in, true);
        assert.equal(poolConfig.good_shares, 0);
        assert.equal(poolConfig.bad_shares, 0);
        notify(accepted, accepted);
        assert.equal(poolConfig.good_shares, 1);
        assert.equal(poolConfig["retention_disabled"], undefined);
        notify({ id: poolConfig["pending_retained_share"]?.id, result: { status: "OK" }});

        sourceShare(isBeam ? "login" : 82);
        switchToLogin();
        const retainedId = poolConfig.pending_retained_share?.id;
        assert.notEqual(retainedId, undefined);
        assert.deepEqual(result(poolConfig.last_job), [ "b" ]);
        if (isBeam) {
          const rejected = { id: "login", method: "result", code: 2, description };
          notify(rejected, rejected);
        } else {
          // The outer ID on an Iron Fish error belongs to the server, not to a JSON-RPC submit.
          const error = { id: "2", message: description };
          notify({ id: retainedId, error }, { id: 3, error });
        }
        assert.equal(poolConfig.good_shares, 2);
        assert.equal(poolConfig.bad_shares, 1);
        assert.equal(poolConfig["retention_disabled"], true);
        assert.equal(poolConfig.pending_retained_share?.id, retainedId);
        assert.equal(poolConfig["pending_submit_count"], 1);
        notify({ id: retainedId, result: true }, { id: 3, result: true });
        assert.equal(poolConfig.good_shares, 4);
        assert.equal(poolConfig.bad_shares, 1);
        assert.ok(logs.some((line) => line.includes("delayed share failure <redacted>")));
        assert.ok(logs.every((line) => !line.includes(password)));
      });
    });
  }

  test("PearlHash earlier submits use their own job's proof encoding", async () => {
    await withResults({ pool: { protocol: "pearlhash" }, opt: { job: { algo: "pearlhash" }}},
      ({ poolConfig, writes, notify, result }) => {
        const publish = (/** @type {string} */ id, /** @type {string} */ encoding) =>
          notify({ method: "mining.notify", params: {
            job_id: id, header: "00".repeat(76), height: 100, difficulty: 1, proof_encodings: [ encoding ],
          }});
        const proof = { plain_proof: "AQID", jackpot: "00".repeat(32), adjustment_factor: "1" };
        publish("a", "gzip");
        const first = poolConfig.last_job;
        publish("b", "none");
        assert.deepEqual(result(first, proof), [ "a" ]);
        assert.deepEqual(result(poolConfig.last_job, proof), [ "b" ]);
        const earlier = /** @type {UnknownRecord} */ (writes[0]?.["params"]);
        const current = /** @type {UnknownRecord} */ (writes[1]?.["params"]);
        assert.equal(earlier["proof_encoding"], "gzip");
        assert.equal(current["proof_encoding"], undefined);
        assert.equal(current["plain_proof"], proof.plain_proof);
      });
  });

  test("PearlHash keeps no earlier job across a certificate switch", async () => {
    const crypto = require("node:crypto");
    const parent = "02000000" + "11".repeat(104);
    const link = crypto.createHash("sha256")
      .update(crypto.createHash("sha256").update(Buffer.from(parent, "hex")).digest()).digest("hex");
    const v4Header = "02000000" + link + "00".repeat(40);
    await withResults({ pool: { protocol: "pearlhash" }, opt: { job: { algo: "pearlhash" }}},
      ({ poolConfig, notify, result }) => {
        /** @param {string} id @param {3 | 4} version */
        const publish = (id, version) => notify({ method: "mining.notify", params: {
          job_id: id, height: 100, difficulty: 1, cert_version: version,
          ...(version === 4 ? { header: v4Header, ancestor_headers: [ parent ], target: "01" } : { header: "00".repeat(76) }),
        }});
        const proof = { plain_proof: "AQID", jackpot: "00".repeat(32), adjustment_factor: "1" };
        publish("a", 3);
        const v3 = poolConfig.last_job;
        publish("b", 4);
        const v4 = poolConfig.last_job;
        // A late V3 share is dropped once a V4 job arrives at the same height, and the reverse.
        assert.deepEqual(result(v3, proof), []);
        publish("c", 4);
        assert.deepEqual(result(v4, proof), [ "b" ]);
        const lateV4 = poolConfig.last_job;
        publish("d", 3);
        assert.deepEqual(result(lateV4, proof), []);
        assert.deepEqual(result(poolConfig.last_job, proof), [ "d" ]);
      });
  });

  test("current and earlier Cortex shares use distinct IDs and account for out-of-order replies", async () => {
    await withResults({ pool: { protocol: "cortex" }, opt: { job: { algo: "c30" }}},
      ({ poolConfig, logs, writes, notify, result }) => {
        const publish = (/** @type {string} */ headerByte) => notify({
          id: 0, result: [ headerByte.repeat(32), "00".repeat(32), "ff".repeat(32), "0x64" ],
        });
        const proof = { edges: "00000001".repeat(42) };
        publish("aa");
        const first = poolConfig.last_job;
        publish("bb");
        assert.deepEqual(result(poolConfig.last_job, proof), [ "0x" + "bb".repeat(32) ]);
        assert.deepEqual(result(first, proof), [ "0x" + "aa".repeat(32) ]);
        const currentRequest = writes[0]?.["id"];
        const firstRequest = writes[1]?.["id"];
        assert.notEqual(currentRequest, firstRequest);
        assert.deepEqual(result(first, proof), []);
        notify({ id: firstRequest, result: true }, { id: currentRequest, result: false });
        assert.equal(poolConfig.good_shares, 1);
        assert.equal(poolConfig.bad_shares, 1);
        assert.ok(logs.some((line) => line.includes("Share of the earlier job accepted")));
        assert.deepEqual(result(first, proof), [ "0x" + "aa".repeat(32) ]);
      });
  });

  test("an undecodable Cortex push clears retention without dispatching work", async () => {
    await withResults({ pool: { protocol: "cortex" }, opt: { job: { algo: "c30" }}},
      ({ poolConfig, notify, result }) => {
        const publish = (/** @type {string} */ headerByte) => notify({
          id: 0, result: [ headerByte.repeat(32), "00".repeat(32), "ff".repeat(32), "0x64" ],
        });
        const proof = { edges: "00000001".repeat(42) };
        publish("aa");
        const first = poolConfig.last_job;
        publish("bb");
        const second = poolConfig.last_job;
        notify({ id: "0", result: []});
        assert.equal(poolConfig.last_job, second);
        assert.deepEqual(result(first, proof), []);
        publish("cc");
        assert.deepEqual(result(second, proof), []);
        assert.deepEqual(result(poolConfig.last_job, proof), [ "0x" + "cc".repeat(32) ]);
      });
  });

  test("zero pending Iron Fish submits do not swallow a later dialect authorize error", async () => {
    const kawpowNotify = {
      algo: "kawpow", method: "mining.notify",
      params: [ "k1", "11".repeat(32), "22".repeat(32), "00000000ff" + "00".repeat(27), false, 100 ],
    };
    const fishhashNotify = {
      algo: "fishhash", method: "mining.notify", body: { miningRequestId: 1, header: "00".repeat(180) },
    };
    await withResults({ pool: { extensions: [ "mo-native" ], requested_algos: [ "fishhash", "kawpow" ]}},
      ({ poolConfig, logs, notify, result }) => {
        notify(fishhashNotify, kawpowNotify);
        assert.equal(poolConfig.inferred_protocol, "raven");
        assert.equal(poolConfig["pending_ironfish_submit_count"], 0);
        poolConfig.pending_authorize = true;
        notify({ id: 2, error: { id: 2, message: "Authorize failed" }});
        assert.equal(poolConfig.pending_authorize, false);
        assert.equal(poolConfig.logged_in, false);
        assert.equal(poolConfig.bad_shares, 0);
        assert.ok(logs.some((line) => line.includes("Login to the pool failed") && line.includes("Authorize failed")));

        // An actual in-flight Iron Fish share after switching still consumes matching nested ID 2 errors.
        poolConfig.logged_in = true;
        notify(fishhashNotify);
        assert.deepEqual(result(poolConfig.last_job), [ 1 ]);
        assert.equal(poolConfig["pending_ironfish_submit_count"], 1);
        notify(kawpowNotify);
        poolConfig.pending_authorize = true;
        notify({ id: 2, error: { id: 2, message: "Late fishhash reject" }});
        assert.equal(poolConfig["pending_ironfish_submit_count"], 0);
        assert.equal(poolConfig.bad_shares, 1);
        assert.equal(poolConfig.pending_authorize, true);
        assert.equal(poolConfig.logged_in, true);
      });
  });
});
