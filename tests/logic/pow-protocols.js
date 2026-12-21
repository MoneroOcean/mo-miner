"use strict";

const s = require("./support");
const { describe, test, pool, loadMinerWithStubs, withMockPool } = s;
const zlib = require("node:zlib");
/** @type {typeof import("node:assert/strict")} */
const assert = s.assert;

describe("Raven, Eth, and Conflux jobs and submissions", () => {
  test("KawPow pool jobs append the nonce field to a header hash", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    const headerHash = "00".repeat(32);

    setJob({ algo: "kawpow", blob: headerHash, difficulty: 1, id: "worker", job_id: "job", submit_mode: "raven" });

    const jobMessage = miner.sentMessages.find((msg) => msg.type === "job");
    assert.ok(jobMessage);
    assert.ok(jobMessage.job);
    assert.equal(jobMessage.job.blob_hex, headerHash + "0000000000000000");
    assert.equal(jobMessage.job.noncebytes, 8);
    assert.equal(jobMessage.job.nonceoffset, 32);
    assert.equal(jobMessage.job.worker_id, "worker");
    assert.equal(Object.hasOwn(jobMessage.job, "submit_mode"), false);
  });

  test("KawPow stratum jobs can use pool login as worker id", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    const headerHash = "00".repeat(32);

    setJob({ algo: "kawpow", blob: headerHash, difficulty: 1, job_id: "job" });

    const jobMessage = miner.sentMessages.find((msg) => msg.type === "job");
    assert.ok(jobMessage);
    assert.ok(jobMessage.job);
    assert.equal(jobMessage.job.worker_id, "user");
  });

  test("malformed pool jobs fail before worker replacement", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    const initialMessages = miner.sentMessages.length;

    assert.throws(() => setJob({
      algo: "cn/0", blob: "00".repeat(43), job_id: "missing-difficulty",
    }), /Invalid cn\/0 job difficulty/);
    assert.throws(() => setJob({ algo: "cn/0", difficulty: 1, job_id: "missing-blob" }), /Invalid cn\/0 job blob/);
    assert.throws(() => setJob({
      algo: "cn/0", blob: "00".repeat(64 * 1024 + 1), difficulty: 1, job_id: "oversized-blob",
    }), /Invalid cn\/0 job blob/);
    assert.throws(() => setJob({
      algo: "beamhash3", difficulty: 1, header_hash: "00", job_id: "short-prework",
    }), /Invalid BeamHash III prework/);
    const numericMaskJob = { algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "numeric-mask" };
    Reflect.set(numericMaskJob, "nicehash_mask", 1);
    assert.throws(() => setJob(numericMaskJob), /Invalid cn\/0 nonce mask/);
    // Zero targets passed JS admission and then failed in every worker as "Bad target hex".
    assert.throws(() => setJob({
      algo: "cn/0", blob_hex: "00".repeat(43), target: "0x00000000", job_id: "zero-target",
    }), /Invalid cn\/0 target/);
    assert.throws(() => setJob({
      algo: "kawpow", blob: "00".repeat(32), difficulty: 1e100, job_id: "oversized-difficulty",
    }), /Invalid kawpow target/);
    assert.equal(miner.sentMessages.length, initialMessages);
  });

  test("pool jobs preserve an explicit zero nonce", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();

    setJob({ algo: "cn/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "zero-nonce", nonce: 0 });

    const jobMessage = miner.sentMessages.find((msg) => msg.type === "job");
    assert.ok(jobMessage?.job);
    assert.equal(jobMessage.job.nonce, 0);
  });

  test("KawPow pool jobs preserve provided nonce template", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    const headerHash = "00".repeat(32);
    const extraNonce = "00000000000081ff";

    setJob({
      algo: "kawpow",
      blob: headerHash + extraNonce,
      header_hash: headerHash,
      nonce: "ff81000000000000",
      nicehash_mask: "ffff000000000000",
      difficulty: 1,
      id: "worker",
      job_id: "job",
    });

    const jobMessage = miner.sentMessages.find((msg) => msg.type === "job");
    assert.ok(jobMessage);
    assert.ok(jobMessage.job);
    assert.equal(jobMessage.job.blob_hex, headerHash + extraNonce);
    assert.equal(jobMessage.job.header_hash, headerHash);
    assert.equal(jobMessage.job.nonce, "ff81000000000000");
    assert.equal(jobMessage.job.nicehash_mask, "ffff000000000000");
  });

  test("KawPow submit uses the header hash carried by the worker result", async () => {
    const miner = await loadMinerWithStubs();
    const oldHeaderHash = "11".repeat(32);
    const newHeaderHash = "22".repeat(32);
    miner.global.opt.pools[0].last_job = {
      job_id: "old",
      job_token: "token",
      submit_mode: "raven",
      header_hash: newHeaderHash,
    };

    miner.messageHandler({
      thread_id: 0,
      type: "result",
      value: {
        pool_id: "0",
        worker_id: "worker",
        job_id: "old",
        job_token: "token",
        nonce: "ff81000000000001",
        hash: "00".repeat(32),
        mix_hash: "33".repeat(32),
        header_hash: "0x" + oldHeaderHash + "aa",
      },
    });

    assert.equal(miner.poolWrites.length, 1);
    const write = miner.poolWrites[0];
    assert.ok(write);
    assert.equal(JSON.stringify(write.json.params), JSON.stringify([
      "user",
      "old",
      "0xff81000000000001",
      "0x" + oldHeaderHash,
      "0x" + "33".repeat(32),
    ]));
  });

  test("EVRProgPoW Raven completes login, target, job, and submit", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    const headerHash = "00".repeat(32);
    const seedHash = "11".repeat(32);
    const shareTarget = "00000000ffff" + "00".repeat(26);

    await withMockPool({
      pool: { protocol: "raven", login: "RVNwallet.rig01" },
      opt: { job: { algo: "evrprogpow" }},
    }, async ({ socket, writes, poolConfig }) => {
      miner.global.opt.pools[0] = poolConfig;
      pool.connect_pool_throttle(0, setJob);
      socket.emit("connect");
      assert.equal(writes[0]?.method, "mining.subscribe");

      socket.emit("data", Buffer.from([
        { jsonrpc: "2.0", id: 1, error: null, result: [[ "mining.notify", "1" ], "080c", 6 ]},
        { jsonrpc: "2.0", id: 2, error: null, result: true },
        { method: "mining.set_target", params: [ shareTarget ]},
        {
          method: "mining.notify",
          params: [ "203d", headerHash, seedHash, "", true, 4390582, "1b01e5f2" ],
          algo: "evrprogpow",
        },
      ].map((message) => JSON.stringify(message)).join("\n") + "\n"));

      assert.equal(poolConfig.logged_in, true);
      assert.deepEqual(writes[1]?.params, [ "RVNwallet.rig01", "x" ]);
      const job = poolConfig.last_job;
      assert.ok(job);
      assert.equal(job.algo, "evrprogpow");
      assert.equal(job.target, shareTarget);
      assert.equal(job["submit_mode"], "raven");

      miner.messageHandler({ thread_id: 0, type: "result", value: {
        pool_id: "0", worker_id: "worker", job_id: "203d", job_token: job["job_token"],
        nonce: "080c000000000001", hash: "00".repeat(32), mix_hash: "33".repeat(32),
      }});

      const write = miner.poolWrites[0];
      assert.ok(write);
      assert.deepEqual(write.json.params, [
        "RVNwallet.rig01", "203d", "0x080c000000000001", "0x" + headerHash,
        "0x" + "33".repeat(32),
      ]);
    });
  });

  test("Etchash submit uses Eth mining.submit format", async () => {
    const miner = await loadMinerWithStubs();
    const headerHash = "22".repeat(32);
    miner.global.opt.pools[0].last_job = { job_id: "203d", job_token: "token", submit_mode: "eth" };

    miner.messageHandler({
      thread_id: 0,
      type: "result",
      value: {
        pool_id: "0",
        worker_id: "worker",
        job_id: "203d",
        job_token: "token",
        nonce: "080c000000000001",
        hash: "00".repeat(32),
        mix_hash: "33".repeat(32),
        header_hash: "0X" + headerHash + "bb",
      },
    });

    assert.equal(miner.poolWrites.length, 1);
    const write = miner.poolWrites[0];
    assert.ok(write);
    assert.equal(JSON.stringify(write.json.params), JSON.stringify([
      "user",
      "203d",
      "0x080c000000000001",
      "0x" + headerHash,
      "0x" + "33".repeat(32),
    ]));
  });

  test("Octopus submit uses Conflux mining.submit format", async () => {
    const miner = await loadMinerWithStubs();
    const headerHash = "22".repeat(32);
    miner.global.opt.pools[0].login = "cfx:wallet.rig";
    miner.global.opt.pools[0].last_job = {
      submit_mode: "conflux",
      job_id: "job1", job_token: "token", header_hash: headerHash,
    };

    miner.messageHandler({
      thread_id: 0,
      type: "result",
      value: {
        pool_id: "0", worker_id: "worker", job_id: "job1", job_token: "token", nonce: "0000000000000001",
        hash: "00".repeat(32), header_hash: "0x" + headerHash + "cc",
      },
    });

    const write = miner.poolWrites[0];
    assert.ok(write);
    assert.equal(JSON.stringify(write.json.params), JSON.stringify([
      "cfx:wallet.rig", "job1", "0x0000000000000001", "0x" + headerHash,
    ]));
  });

  test("generic submit uses the normalized raw pool header hash", async () => {
    const miner = await loadMinerWithStubs();
    const headerHash = "44".repeat(32);
    miner.global.opt.pools[0].last_job = { job_id: "job", job_token: "token", blob: "0x" + headerHash + "aa" };

    miner.messageHandler({ thread_id: 0, type: "result", value: {
      pool_id: "0", worker_id: "worker", job_id: "job", job_token: "token", nonce: "00000001",
      hash: "00".repeat(32), mix_hash: "55".repeat(32),
    }});

    const write = miner.poolWrites[0];
    assert.ok(write);
    const params = /** @type {{header_hash?: string}} */ (write.json.params);
    assert.equal(params.header_hash, headerHash);
  });
});

describe("PearlHash proof negotiation and claims", () => {
  test("PearlHash pools default to V3 and advertise supported proof encodings", async () => {
    for (const version of [ undefined, 1, 2, 3, "3", 4, 0, null, 2.5 ]) {
      await withMockPool({ pool: { protocol: "pearlhash", logged_in: true, use_subscribe: true },
        opt: { job: { algo: "pearlhash" }}}, async ({ socket, poolConfig }) => {
      /** @type {PoolJob[]} */
        const jobs = [];
        pool.connect_pool_throttle(0, (job) => {
          jobs.push(job);
          return s.completeMiningJob(job);
        });
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify", params: {
            job_id: "pearl-job", header: "00".repeat(76), target: "1", height: 1,
            proof_encodings: [ "none", "gzip" ],
            ...(version === undefined ? {} : { cert_version: version }),
          },
        }) + "\n"));
        const expected = version === undefined ? 3 : Number(version);
        assert.deepEqual(jobs.map((job) => job.pearlhash_cert_version), expected === 3 ? [ 3 ] : []);
        assert.deepEqual(poolConfig.last_job?.["pearlhash_proof_encodings"],
          expected === 3 ? [ "none", "gzip" ] : undefined);
      });
    }
  });

  test("PearlHash pools name a malformed certificate version in the pool error", async () => {
    const previousLogError = s.helper.log_err;
    /** @type {string[]} */
    const logs = [];
    s.helper.log_err = (message) => logs.push(message);
    try {
      await withMockPool({ pool: { protocol: "pearlhash", logged_in: true, use_subscribe: true },
        opt: { job: { algo: "pearlhash" }}}, async ({ socket, switched }) => {
        pool.connect_pool_throttle(0, s.unexpectedPoolJob);
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify",
          params: { job_id: "pearl-job", header: "00".repeat(76), cert_version: "v3" },
        }) + "\n"));
        assert.equal(switched(), true);
      });
    } finally {
      s.helper.log_err = previousLogError;
    }
    assert.match(logs.join("\n"), /: "Invalid PearlHash certificate version"$/m);
  });

  test("PearlHash login-dialect jobs preserve a supplied target", async () => {
    await withMockPool({ pool: { protocol: "pearlhash", logged_in: true, use_subscribe: false },
      opt: { job: { algo: "pearlhash" }}}, async ({ socket }) => {
    /** @type {PoolJob[]} */
      const jobs = [];
      pool.connect_pool_throttle(0, (job) => {
        jobs.push(job);
        return s.completeMiningJob(job);
      });
      const target = "01".repeat(32);
      socket.emit("data", Buffer.from(JSON.stringify({
        method: "mining.notify", params: { job_id: "451610", header: "00".repeat(76), target, cert_version: 3 },
      }) + "\n"));
      assert.equal(jobs.length, 1);
      assert.equal(jobs[0]?.pearlhash_base_target, target);
      assert.equal(jobs[0]?.difficulty, undefined);
    });
  });

  test("PearlHash accepts proxy job updates after out-of-order handshake replies", async () => {
    await withMockPool({
      pool: { protocol: "pearlhash", use_subscribe: true },
      opt: { job: { algo: "pearlhash" }},
    }, async ({ socket, switched, poolConfig }) => {
    /** @type {PoolJob[]} */
      const jobs = [];
      pool.connect_pool_throttle(0, (job) => {
        jobs.push(job);
        return s.completeMiningJob(job);
      });
      socket.emit("connect");
      const target = "01".repeat(32);
      /** @param {string} job_id */
      const params = (job_id) => ({ job_id, header: "00".repeat(76), target, cert_version: 3 });
      socket.emit("data", Buffer.from([
        { id: 2, jsonrpc: "2.0", error: null, result: true },
        { method: "mining.notify", params: params("first"), id: null, jsonrpc: "2.0" },
        { id: 1, jsonrpc: "2.0", error: null,
          result: [[ "mining.notify", "session", "EthereumStratum/1.0.0" ], "ff81ee", 5 ]},
        { method: "job", params: { ...params("second"), id: "session" }},
      ].map((message) => JSON.stringify(message)).join("\n") + "\n"));

      assert.equal(poolConfig.logged_in, true);
      assert.deepEqual(jobs.map((job) => job.job_id), [ "first", "second" ]);
      assert.equal(switched(), false);
      assert.notEqual(socket.destroyed, true);
    });
  });

  test("PearlHash submit uses its canonical submit mode", async () => {
    const miner = await loadMinerWithStubs();
    miner.global.opt.pools[0].last_job = { job_id: "job1", job_token: "token", submit_mode: "pearlhash" };
    const proof = Buffer.from("proof").toString("base64");

    miner.messageHandler({
      thread_id: 0,
      type: "result",
      value: {
        pool_id: "0",
        job_id: "job1",
        job_token: "token",
        worker_id: "worker",
        nonce: "0000000000000001",
        plain_proof: proof,
        jackpot: "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        adjustment_factor: "524288",
      },
    });

    assert.equal(miner.poolWrites.length, 1);
    const write = miner.poolWrites[0];
    assert.ok(write);
    assert.deepEqual(JSON.parse(JSON.stringify(write.json)), {
      jsonrpc: "2.0",
      id: 3,
      method: "mining.submit",
      params: {
        job_id: "job1",
        plain_proof: proof,
        jackpot: "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        adjustment_factor: 524288,
      },
    });
  });

  test("PearlHash prefers advertised gzip and leaves unadvertised proofs unchanged", async () => {
    const proof = Buffer.from("Pearl proof bytes ".repeat(256)).toString("base64");
    const result = {
      pool_id: "0",
      job_id: "job1",
      job_token: "token",
      worker_id: "worker",
      nonce: "0000000000000001",
      plain_proof: proof,
      jackpot: "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
      adjustment_factor: "524288",
    };

    const mo = await loadMinerWithStubs();
    mo.global.opt.pools[0].last_job = { job_id: "job1", job_token: "token", submit_mode: "pearlhash",
      pearlhash_proof_encodings: [ "none", "gzip" ]};
    mo.messageHandler({ thread_id: 0, type: "result", value: result });
    mo.messageHandler({ thread_id: 0, type: "result", value: { ...result }});
    const first = /** @type {Record<string, unknown>} */ (mo.poolWrites[0]?.json.params);
    const second = /** @type {Record<string, unknown>} */ (mo.poolWrites[1]?.json.params);
    const compressedProof = first["plain_proof"];
    assert.equal(first["proof_encoding"], "gzip");
    assert.equal(compressedProof, second["plain_proof"]);
    assert.ok(typeof compressedProof === "string");
    assert.equal(zlib.gunzipSync(Buffer.from(compressedProof, "base64")).toString("base64"), proof);

    const external = await loadMinerWithStubs();
    external.global.opt.pools[0].last_job = { job_id: "job1", job_token: "token", submit_mode: "pearlhash",
      pearlhash_proof_encodings: [ "none" ]};
    external.messageHandler({ thread_id: 0, type: "result", value: result });
    const externalParams = /** @type {Record<string, unknown>} */ (external.poolWrites[0]?.json.params);
    assert.equal(externalParams["plain_proof"], proof);
    assert.equal(Object.hasOwn(externalParams, "proof_encoding"), false);
  });

  test("PearlHash claims are atomic, native-endian, and stable across retries", async () => {
    const miner = await loadMinerWithStubs();
    miner.global.opt.pools[0].last_job = { job_id: "job1", job_token: "token", submit_mode: "pearlhash" };
    const base = {
      pool_id: "0", job_id: "job1", job_token: "token", worker_id: "worker",
      nonce: "0000000000000001", plain_proof: Buffer.from("proof").toString("base64"),
      jackpot: "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
      adjustment_factor: "65536",
    };
    for (let retry = 0; retry < 2; retry++) {
      miner.messageHandler({ thread_id: 0, type: "result", value: { ...base }});
    }
    assert.equal(miner.poolWrites.length, 2);
    const first = JSON.stringify(miner.poolWrites[0]?.json);
    const second = JSON.stringify(miner.poolWrites[1]?.json);
    assert.equal(second, first);
    assert.match(first, /"jackpot":"0001020304050607/);
    assert.doesNotMatch(first, /"jackpot":"1f1e1d1c1b1a1918/);
    assert.match(first, /"adjustment_factor":65536/);

    const next = { ...base, nonce: "0000000000000002",
      plain_proof: Buffer.from("next proof").toString("base64"), jackpot: "12".repeat(32) };
    miner.messageHandler({ thread_id: 0, type: "result", value: next });
    assert.equal(miner.poolWrites.length, 3);
    const nextParams = /** @type {Record<string, unknown>} */ (miner.poolWrites[2]?.json.params);
    assert.equal(nextParams["plain_proof"], next.plain_proof);
    assert.equal(nextParams["jackpot"], next.jackpot);
    miner.messageHandler({ thread_id: 0, type: "result", value: { ...next, job_token: "stale" }});
    assert.equal(miner.poolWrites.length, 3);

    for (const value of [
      { ...base, jackpot: undefined },
      { ...base, adjustment_factor: undefined },
      { ...base, jackpot: base.jackpot.toUpperCase() },
      { ...base, adjustment_factor: "0" },
      { ...base, adjustment_factor: "4294967296" },
      { ...base, plain_proof: "not canonical base64" },
      { ...base, plain_proof: Buffer.alloc(8 * 1024 * 1024 + 1).toString("base64") },
      { ...base, job_token: "stale" },
    ]) {
      miner.messageHandler({ thread_id: 0, type: "result", value });
    }
    assert.equal(miner.poolWrites.length, 3);
  });

  test("PearlHash claim fields cannot change another algorithm's submission", async () => {
    const result = {
      pool_id: "0", worker_id: "worker", job_id: "job", job_token: "token",
      nonce: "0000000000000001", hash: "00".repeat(32), mix_hash: "11".repeat(32),
      header_hash: "22".repeat(32),
    };
    const serialize = async (extra = {}) => {
      const miner = await loadMinerWithStubs();
      miner.global.opt.pools[0].last_job = { job_id: "job", job_token: "token", submit_mode: "eth" };
      miner.messageHandler({ thread_id: 0, type: "result", value: { ...result, ...extra }});
      return JSON.stringify(miner.poolWrites[0]?.json);
    };
    const baseline = await serialize();
    const withClaim = await serialize({ jackpot: "0123456789abcdef".repeat(4), adjustment_factor: "524288" });
    assert.equal(withClaim, baseline);
  });
});

describe("Ergo submission metadata and targets", () => {
  test("Autolykos2 submit uses Ergo mining.submit format", async () => {
    const miner = await loadMinerWithStubs();
    miner.global.opt.pools[0].last_job = {
      job_id: "203d", job_token: "token", submit_mode: "erg",
      extra_nonce: "080c", extra_nonce2_size: 6, ntime: "00000002",
    };

    miner.messageHandler({
      thread_id: 0,
      type: "result",
      value: {
        pool_id: "0",
        worker_id: "worker",
        job_id: "203d",
        job_token: "token",
        nonce: "080c000000000001",
        hash: "00".repeat(32),
      },
    });

    assert.equal(miner.poolWrites.length, 1);
    const write = miner.poolWrites[0];
    assert.ok(write);
    assert.equal(JSON.stringify(write.json.params), JSON.stringify([
      "user",
      "203d",
      "000000000001",
      "00000002",
      "080c000000000001",
    ]));
  });

  test("a reused pool job ID resets the previous submission dialect", async () => {
    const miner = await loadMinerWithStubs();
    await withMockPool({ pool: { protocol: "eth", logged_in: true }, opt: { job: { algo: "etchash" }}},
      async ({ socket, poolConfig }) => {
        miner.global.opt.pools[0] = poolConfig;
        let token = 0;
        pool.connect_pool_throttle(0, (job) => {
          job.job_token = String(++token);
          return s.completeMiningJob(job);
        });
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify", params: [ "reused", "11".repeat(32), "22".repeat(32), true ],
        }) + "\n"));
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "job", params: { algo: "cn/0", job_id: "reused", blob: "00".repeat(43), target: "ff".repeat(8) },
        }) + "\n"));
        poolConfig.inferred_protocol = "eth";
        const value = { pool_id: "0", worker_id: "worker", job_id: "reused", nonce: "00000001", hash: "33".repeat(32) };
        miner.messageHandler({ type: "result", thread_id: 0, value: { ...value, job_token: "1" }});
        assert.equal(miner.poolWrites.length, 0);
        miner.messageHandler({ type: "result", thread_id: 0, value: { ...value, job_token: "2" }});
        assert.equal(miner.poolWrites.length, 1);
        assert.deepEqual(miner.poolWrites[0]?.json, {
          jsonrpc: "2.0", id: 3, method: "submit",
          params: { job_id: "reused", nonce: "00000001", id: "worker", result: "33".repeat(32) },
        });
        assert.equal(poolConfig.last_job?.["submit_mode"], null);
      });
  });

  test("Ergo submissions retain their accepted job's nonce metadata", async () => {
    for (const { extraNonce, size, nonce2 } of [
      { extraNonce: "", size: undefined, nonce2: "123456789abcdef0" },
      { extraNonce: "080c", size: 6, nonce2: "56789abcdef0" },
      { extraNonce: "0123456789abcdef", size: 0, nonce2: "" },
    ]) {
      const miner = await loadMinerWithStubs();
      await withMockPool({
        pool: { protocol: "erg", logged_in: true, job_state: { extra_nonce: extraNonce,
          ...(size === undefined ? {} : { extra_nonce2_size: size }) }},
        opt: { job: { algo: "autolykos2" }},
      }, async ({ socket, poolConfig }) => {
        miner.global.opt.pools[0] = poolConfig;
        pool.connect_pool_throttle(0, (job) => {
          job.job_token = "erg-token";
          return s.completeMiningJob(job);
        });
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify",
          params: [ "erg-job", 1, "11".repeat(32), "", "", 0, "1", "00000002" ],
        }) + "\n"));
        const job = poolConfig.last_job;
        assert.ok(job);
        const { blob, nonce } = job;
        miner.global.opt.pools.push(s.mockPoolConfig());
        miner.global.opt.pool_ids.active = 1;
        socket.emit("data",
          Buffer.from(JSON.stringify({ method: "mining.set_extranonce", params: [ "ffff", 2 ]}) + "\n"));
        poolConfig.inferred_protocol = "echelon";
        miner.messageHandler({ type: "result", thread_id: 0, value: {
          pool_id: "0", worker_id: "worker", job_id: "erg-job", job_token: "erg-token",
          nonce: "123456789abcdef0", hash: "00".repeat(32),
        }});
        assert.equal(miner.poolWrites.length, 1);
        assert.deepEqual(miner.poolWrites[0]?.json.params,
          [ "wallet", "erg-job", nonce2, "00000002", "123456789abcdef0" ]);
        assert.equal(job.blob, blob);
        assert.equal(job.nonce, nonce);
      });
    }
  });

  for (const [ decimalTarget, hexTarget ] of [
    [ "16", "10".padStart(64, "0") ],
    [ "26", "1a".padStart(64, "0") ],
    [ ((1n << 256n) - 1n).toString(), "ff".repeat(32) ],
  ]) {
    test(`Ergo decimal target ${decimalTarget} reaches the worker as hexadecimal`, async () => {
      const miner = await loadMinerWithStubs();
      const setJob = miner.getSetJob();
      await withMockPool({
        pool: { protocol: "erg", logged_in: true }, opt: { job: { algo: "autolykos2" }},
      }, async ({ socket, poolConfig }) => {
        miner.global.opt.pools[0] = poolConfig;
        pool.connect_pool_throttle(0, setJob);
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify",
          params: [ "erg-target", 1, "11".repeat(32), "", "", 0, decimalTarget ],
        }) + "\n"));
        assert.equal(poolConfig.last_job?.target, hexTarget);
        const jobs = miner.sentMessages.filter((message) => message.type === "job");
        assert.equal(jobs.length, 1);
        assert.equal(jobs[0]?.job?.target, hexTarget);
      });
    });
  }

  for (const { name, fields, expectedTarget } of [
    { name: "digit-only compact target", fields: { target: "10000000" },
      expectedTarget: s.helper.ethDiff2Target(s.helper.target2diff("10000000")) },
    { name: "compact target with hex letters", fields: { target: "c6100000" },
      expectedTarget: s.helper.ethDiff2Target(s.helper.target2diff("c6100000")) },
    { name: "explicit difficulty before compact target", fields: { target: "10000000", difficulty: 2 },
      expectedTarget: s.helper.ethDiff2Target(2) },
    { name: "difficulty without target", fields: { difficulty: 2 }, expectedTarget: s.helper.ethDiff2Target(2) },
  ]) {
    test(`Autolykos MoneroOcean jobs preserve ${name} conversion`, async () => {
      const miner = await loadMinerWithStubs();
      const setJob = miner.getSetJob();
      await withMockPool({ pool: { logged_in: true }}, async ({ socket, poolConfig }) => {
        miner.global.opt.pools[0] = poolConfig;
        pool.connect_pool_throttle(0, setJob);
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "job", params: { algo: "autolykos2", job_id: "mo-target", blob: "11".repeat(32), ...fields },
        }) + "\n"));
        const jobs = miner.sentMessages.filter((message) => message.type === "job");
        assert.equal(jobs.length, 1);
        assert.equal(jobs[0]?.job?.target, expectedTarget);
      });
    });
  }

  test("Ergo rejects zero, malformed, and out-of-range decimal targets before mining", async () => {
    for (const target of [ "0", "-1", "1.5", "1e3", "0x10", "zz", (1n << 256n).toString() ]) {
      await withMockPool({
        pool: { protocol: "erg", logged_in: true }, opt: { job: { algo: "autolykos2" }},
      }, async ({ socket, poolConfig }) => {
        let startedJobs = 0;
        pool.connect_pool_throttle(0, (job) => {
          ++startedJobs;
          return s.completeMiningJob(job);
        });
        socket.emit("data", Buffer.from(JSON.stringify({
          method: "mining.notify",
          params: [ "invalid-target", 1, "11".repeat(32), "", "", 0, target ],
        }) + "\n"));
        assert.equal(startedJobs, 0, target);
        assert.equal(poolConfig.last_job, null, target);
        assert.equal(socket.destroyed, true, target);
      });
    }
  });
});

describe("NiceHash nonce prefixes and saved progress", () => {
  test("nicehash xn prefixes longer than noncebytes are truncated", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();

    assert.doesNotThrow(() => setJob({
      algo: "cn/0",
      blob_hex: "00".repeat(4),
      noncebytes: 4,
      nonceoffset: 0,
      xn: "001122334455",
      difficulty: 1,
      id: "worker",
      job_id: "job",
    }));

    const jobMessage = miner.sentMessages.find((msg) => msg.type === "job");
    assert.ok(jobMessage);
    assert.ok(jobMessage.job);
    assert.equal(jobMessage.job.nonce, "00112233");
    assert.equal(jobMessage.job.nicehash_mask, "ffffffff");
  });

  test("nicehash xn jobs preserve valid saved nonce values and types", async () => {
    const miner = await loadMinerWithStubs();
    for (const { noncebytes, xn, nonce } of [
      { noncebytes: 4, xn: "a1b2", nonce: "A1B20017" },
      { noncebytes: 4, xn: "00", nonce: "123" },
      { noncebytes: 4, xn: "00", nonce: 0 },
      { noncebytes: 4, xn: "a1b2", nonce: 0xa1b20017 },
      { noncebytes: 8, xn: "a1b2", nonce: "a1b2000000000017" },
      { noncebytes: 8, xn: "00", nonce: Number.MAX_SAFE_INTEGER },
      { noncebytes: 4, xn: "001122334455", nonce: "00112233" },
    ]) {
      const job = miner.getSetJob()({
        algo: "cn/0", blob_hex: "00".repeat(noncebytes), noncebytes, nonceoffset: 0,
        xn, nonce, difficulty: 1, job_id: "resume",
      });
      assert.equal(job.nonce, nonce);
      assert.equal(job.nicehash_mask, "ff".repeat(Math.min(xn.length / 2, noncebytes)).padEnd(noncebytes * 2, "0"));
    }
  });

  test("nicehash xn jobs reject invalid saved progress before dispatch", async () => {
    const miner = await loadMinerWithStubs();
    for (const { noncebytes, xn, nonce } of [
      { noncebytes: 4, xn: "a1", nonce: "a2000000" },
      { noncebytes: 4, xn: "00", nonce: "100000000" },
      { noncebytes: 4, xn: "00", nonce: 0x100000000 },
      { noncebytes: 4, xn: "00", nonce: -1 },
      { noncebytes: 4, xn: "00", nonce: 0.5 },
      { noncebytes: 8, xn: "00", nonce: Number.MAX_SAFE_INTEGER + 1 },
      { noncebytes: 8, xn: "00", nonce: "10000000000000000" },
      { noncebytes: 8, xn: "00", nonce: "0x10" },
      { noncebytes: 8, xn: "00", nonce: "" },
      { noncebytes: 8, xn: "00", nonce: "xyz" },
    ]) {
      assert.throws(() => miner.getSetJob()({
        algo: "cn/0", blob_hex: "00".repeat(noncebytes), noncebytes, nonceoffset: 0,
        xn, nonce, difficulty: 1, job_id: "invalid-resume",
      }), /Invalid .*nonce/);
    }
    assert.deepEqual(miner.sentMessages, []);
  });
});

describe("PearlHash certificate V4 jobs", () => {
  const crypto = require("node:crypto");
  /** @param {string} hex */
  const sha256d = (hex) => crypto.createHash("sha256")
    .update(crypto.createHash("sha256").update(Buffer.from(hex, "hex")).digest()).digest("hex");
  // A 76-byte header whose prev_block (bytes 4..36, raw) links a parent-first chain of 108-byte ancestors.
  /** @param {number} depth */
  const chain = (depth) => {
    /** @type {string[]} */
    const ancestors = [];
    let previous = "11".repeat(32);
    for (let index = depth - 1; index >= 0; --index) {
      const ancestor = "02000000" + previous + String(index + 1).padStart(2, "0").repeat(32) +
        "00".repeat(8) + "66".repeat(32);
      ancestors.unshift(ancestor);
      previous = sha256d(ancestor);
    }
    return { header: "02000000" + previous + "33".repeat(32) + "00000000ffff7f20", ancestors };
  };
  const { header, ancestors } = chain(1);
  // 0x1a33783e: mantissa 0x33783e, exponent 26 bytes.
  const shareBitsTarget = (0x33783en << 184n).toString(16).padStart(64, "0");

  const subscribed = { logged_in: true, use_subscribe: true };
  /** @param {UnknownRecord[]} messages @param {Parameters<typeof withMockPool>[0]["pool"]} [poolOverrides] */
  async function parse(messages, poolOverrides = subscribed) {
    /** @type {PoolJob[]} */
    const jobs = [];
    const previousLogError = s.helper.log_err;
    /** @type {string[]} */
    const errors = [];
    s.helper.log_err = (message) => errors.push(message);
    try {
      await withMockPool({ pool: { protocol: "pearlhash", ...poolOverrides }, opt: { job: { algo: "pearlhash" }}},
        async ({ socket }) => {
          pool.connect_pool_throttle(0, (job) => {
            jobs.push(job);
            return s.completeMiningJob(job);
          });
          s.sendLines(socket, ...messages);
        });
    } finally {
      s.helper.log_err = previousLogError;
    }
    return { jobs, errors };
  }
  /** @param {UnknownRecord} params */
  const notify = (params) => ({ method: "mining.notify", params: { job_id: "v4", header, height: 7, ...params }});
  // The same job as a mining.notify push to a subscribed pool, or embedded in a login result.
  /** @param {UnknownRecord} params @param {boolean} viaLogin
   * @returns {[UnknownRecord[], Parameters<typeof withMockPool>[0]["pool"]]} */
  const forms = (params, viaLogin) => viaLogin ? [[ login(params) ], { use_subscribe: false }] :
    [[ notify(params) ], subscribed ];
  /** @param {UnknownRecord} params */
  const login = (params) => ({ id: 1, jsonrpc: "2.0", error: null, result: {
    id: "worker", algo: "pearlhash", job: { algo: "pearlhash", job_id: "v4", header, height: 7, ...params },
  }});

  test("gateway-dialect jobs carry the parent and a compact-precision base target", async () => {
    // 0x1d00ffff style: the 256-bit target keeps its top two bytes once compacted (sign bit).
    const target = "00000000" + "ff".repeat(28);
    const compacted = "00000000ffff" + "00".repeat(26);
    const params = { cert_version: 4, ancestor_headers: ancestors, target, proof_encodings: [ "gzip" ]};
    for (const viaLogin of [ false, true ]) {
      const { jobs, errors } = await parse(...forms(params, viaLogin));
      assert.deepEqual(errors, []);
      assert.equal(jobs.length, 1);
      const job = jobs[0];
      assert.ok(job);
      assert.equal(job.pearlhash_cert_version, 4);
      assert.equal(job.blob, header + ancestors[0]);
      assert.equal(job.pearlhash_base_target, compacted);
      assert.equal(job.target, undefined);
      assert.deepEqual(job.pearlhash_proof_encodings, [ "gzip" ]);
      assert.equal(job.submit_mode, "pearlhash");
    }
  });

  test("required_cert_version jobs take their base target from compact share bits", async () => {
    const dialect = { required_cert_version: 4, ancestor_headers: ancestors, share_bits: "1a33783e",
      network_bits: "207fffff" };
    for (const viaLogin of [ false, true ]) {
      const { jobs, errors } = await parse(...forms(dialect, viaLogin));
      assert.deepEqual(errors, []);
      const job = jobs[0];
      assert.ok(job);
      assert.equal(job.pearlhash_cert_version, 4);
      assert.equal(job.blob, header + ancestors[0]);
      assert.equal(job.pearlhash_base_target, shareBitsTarget);
      assert.equal(job.pearlhash_network_bits, "207fffff");
    }
    // With a 256-bit target as well (and an agreeing cert_version), the harder of the two targets wins.
    const easier = "00".repeat(5) + "ff".repeat(27);
    const both = await parse([ notify({ ...dialect, cert_version: 4, target: easier }) ]);
    assert.equal(both.jobs[0]?.pearlhash_base_target, shareBitsTarget);
    const harder = "00".repeat(7) + "01" + "00".repeat(24);
    const harderJob = await parse([ notify({ ...dialect, target: harder }) ]);
    assert.equal(harderJob.jobs[0]?.pearlhash_base_target, harder);
  });

  test("V4 jobs accept linked chains of up to four ancestors", async () => {
    const deep = chain(4);
    const { jobs } = await parse([
      { method: "mining.notify", params: {
        job_id: "deep", header: deep.header, cert_version: 4, ancestor_headers: deep.ancestors, target: "01" },
      },
    ]);
    assert.equal(jobs[0]?.blob, deep.header + deep.ancestors[0]);
  });

  test("V4 jobs reject a broken chain, wrong ancestor sizes and counts, and bad targets", async () => {
    const deep = chain(5);
    const broken = chain(2);
    const unlinked = [ ...broken.ancestors ];
    unlinked[1] = "02000000" + "11".repeat(32) + "77".repeat(72);
    const v4 = { cert_version: 4, ancestor_headers: ancestors, target: "01" };
    /** @type {Array<[string, UnknownRecord, RegExp]>} */
    const cases = [
      [ "no ancestors", { cert_version: 4, target: "01" }, /no ancestor headers/ ],
      [ "empty ancestors", { ...v4, ancestor_headers: []}, /no ancestor headers/ ],
      [ "wrong parent", { ...v4, ancestor_headers: [ chain(1).ancestors[0]?.replace(/66$/, "67") ]}, /linked/ ],
      [ "wrong grandparent", { ...v4, header: broken.header, ancestor_headers: unlinked }, /linked/ ],
      [ "107-byte ancestor", { ...v4, ancestor_headers: [ ancestors[0]?.slice(2) ]}, /ancestor header/ ],
      [ "109-byte ancestor", { ...v4, ancestor_headers: [ ancestors[0] + "00" ]}, /ancestor header/ ],
      [ "five ancestors", { ...v4, header: deep.header, ancestor_headers: deep.ancestors }, /ancestor headers/ ],
      [ "ancestors not a list", { ...v4, ancestor_headers: ancestors[0] }, /ancestor headers/ ],
      [ "V3 with ancestors", { cert_version: 3, ancestor_headers: ancestors, target: "01" }, /V3 job carries/ ],
      [ "cert 5", { ...v4, cert_version: 5 }, /Unsupported PearlHash certificate version/ ],
      [ "required cert 5", { required_cert_version: 5, ancestor_headers: ancestors, share_bits: "1a33783e" },
        /Unsupported PearlHash certificate version/ ],
      [ "disagreeing versions", { ...v4, required_cert_version: 3 }, /versions disagree/ ],
      [ "no share target", { cert_version: 4, ancestor_headers: ancestors, difficulty: 1 }, /no share target/ ],
      [ "integer share bits", { ...v4, share_bits: 0x1a33783e }, /compact target/ ],
      [ "short share bits", { ...v4, share_bits: "33783e" }, /compact target/ ],
      [ "negative share bits", { ...v4, share_bits: "1a83783e" }, /compact target/ ],
      [ "zero share bits", { ...v4, share_bits: "1a000000" }, /compact target/ ],
      [ "overflowing share bits", { ...v4, share_bits: "2300ffff" }, /compact target/ ],
      [ "bad network bits", { ...v4, network_bits: "207fffffff" }, /compact target/ ],
      [ "zero target", { ...v4, target: "00" }, /Invalid PearlHash target/ ],
    ];
    for (const [ name, params, error ] of cases) {
      const { jobs, errors } = await parse([ notify(params) ]);
      assert.deepEqual(jobs, [], name);
      assert.match(errors.join("\n"), error, name);
    }
  });

  test("V4 jobs reach the worker with the parent input, the fixed FP8 shape and a 16x16xk target", async () => {
    const { jobs } = await parse([ notify({ cert_version: 4, ancestor_headers: ancestors, target: "01" }) ]);
    const poolJob = jobs[0];
    assert.ok(poolJob);
    // V3 device tuning (m, k, rank) never reaches a V4 job.
    const miner = await loadMinerWithStubs({
      env: { MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: "12.0" },
      algoParams: { pearlhash: "gpu1*[m=256;k=4096;rank=256]" },
      argv: [ "node", "mom.js", "mine", "pool.example:1", "user", "--job.dev", "gpu1*[m=256;k=4096;rank=256]",
        "--bench_algo_params", "0" ],
    });
    const job = miner.getSetJob()({ ...poolJob, submit_mode: "pearlhash" });
    assert.equal(job.blob_hex, header + ancestors[0]);
    assert.equal(job.blob_hex.length, 184 * 2);
    assert.equal(job.pearlhash_cert_version, 4);
    assert.deepEqual([ job.intensity, job.pearlhash_n, job.pearlhash_k, job.pearlhash_rank ], [ 4096, 589824, 6144, 32 ]);
    assert.equal(job.target, (1n * 16n * 16n * 6144n).toString(16).padStart(64, "0"));
    const gpuTuning = require("../../gpu-tuning");
    const tuned = gpuTuning.applyNativeJobTuning(
      { ...job }, gpuTuning.parseDeviceEntry("gpu1*[m=256;k=4096;rank=256]", "pearlhash"), "pearlhash");
    assert.deepEqual([ tuned.intensity, tuned.pearlhash_n, tuned.pearlhash_k, tuned.pearlhash_rank, tuned.target ],
      [ 4096, 589824, 6144, 32, job.target ]);
    // A later V3 job returns to the V3 shape.
    const v3 = miner.getSetJob()({ algo: "pearlhash", blob: header, job_id: "v3", pearlhash_base_target: "1" });
    assert.equal(v3.pearlhash_cert_version, 3);
    assert.equal(v3.pearlhash_rank, 256);
    assert.equal(v3.pearlhash_k, 4096);
    // A V4 job whose input lacks the parent never reaches the workers.
    assert.throws(() => miner.getSetJob()({ ...poolJob, blob: header }), /Invalid pearlhash job blob/);
  });

  test("V4 targets scale by 16x16xk and V4 shares count 16x16xk MACs per tile", () => {
    assert.equal(s.helper.pearlhashTarget("1", 1024, 32, 4), "0".repeat(59) + "40000");
    assert.equal(s.helper.pearlhashTarget("3", 65536, 32, 4), (3n << 24n).toString(16).padStart(64, "0"));
    assert.equal(s.helper.pearlhashTarget("f".repeat(64), 1024, 32, 4), "f".repeat(64));
    const target = s.helper.pearlhashTarget("1", 1024, 32, 4);
    assert.equal(s.helper.pearlhashTargetWork(target, 1024, 32, 4), s.helper.target256ToWork(target) * 262144n);
    for (const [ k, rank ] of /** @type {Array<[number, number]>} */ ([[ 1024, 128 ], [ 1536, 32 ], [ 512, 32 ],
      [ 131072, 32 ]])) {
      assert.throws(() => s.helper.pearlhashTarget("1", k, rank, 4), /for V4/);
    }
    // V3 is unchanged.
    assert.equal(s.helper.pearlhashTarget("1", 2048, 128, 3), "0".repeat(59) + "80000");
  });

  test("compact targets decode and round 256-bit targets down like nBits", () => {
    const hash = require("../../helper/hash");
    assert.equal(hash.compactToTarget256("207fffff"), 0x7fffffn << 232n);
    assert.equal(hash.compactToTarget256("0x1a33783e"), 0x33783en << 184n);
    assert.equal(hash.compactToTarget256("03123456"), 0x123456n);
    assert.equal(hash.compactToTarget256("02123456"), 0x1234n);
    for (const bits of [ "1a83783e", "1a000000", "01003456", "2300ffff", "1a33783", 0x1a33783e ]) {
      assert.throws(() => hash.compactToTarget256(bits), /compact target/, String(bits));
    }
    assert.equal(hash.target256CompactFloor(0x123456789an), 0x1234560000n);
    assert.equal(hash.target256CompactFloor(0x800001n), 0x800000n);
    assert.equal(hash.target256CompactFloor(0x7fffffn), 0x7fffffn);
    assert.equal(hash.target256CompactFloor(0xffn), 0xffn);
    assert.equal(hash.target256CompactFloor((1n << 256n) - 1n), 0xffffn << 240n);
  });

  test("worker commands admit V4 jobs only with the 184-byte input and a V4 shape", () => {
    /** @type {NativeJob} */
    const v4 = {
      algo: "pearlhash", dev: "cpu", blob_hex: header + ancestors[0], intensity: 2048,
      pearlhash_n: 589824, pearlhash_k: 6144, pearlhash_rank: 32, pearlhash_cert_version: 4,
    };
    /** @param {NativeJob} job @param {boolean} accepted */
    const check = (job, accepted) => {
      if (accepted) {
        assert.doesNotThrow(() => s.helper.messageWorkers({ type: "bench", job }));
      } else {
        assert.throws(() => s.helper.messageWorkers({ type: "bench", job }), /Invalid worker command/);
      }
    };
    check(v4, true);
    check({ ...v4, intensity: 256, pearlhash_n: 192, pearlhash_k: 65536 }, true);
    check({ ...v4, intensity: 128, pearlhash_n: 192 }, false); // V4 blocks are 256 x 192
    check({ ...v4, intensity: 256, pearlhash_n: 128 }, false);
    check({ ...v4, blob_hex: header }, false);
    check({ ...v4, blob_hex: header + ancestors[0] + "00" }, false);
    check({ ...v4, blob_hex: header + ancestors[0]?.slice(2) }, false);
    check({ ...v4, pearlhash_rank: 256 }, false);
    check({ ...v4, pearlhash_k: 1536 }, false);
    check({ ...v4, intensity: 2304 + 128 }, false);
    check({ ...v4, pearlhash_n: 8 }, false);
    /** @type {NativeJob} */
    const noShape = { ...v4 };
    delete noShape.pearlhash_n;
    delete noShape.pearlhash_k;
    delete noShape.pearlhash_rank;
    check(noShape, false);
    check({ ...v4, pearlhash_cert_version: /** @type {4} */ (/** @type {unknown} */ (5)) }, false);
  });

  test("a device without an FP8 route idles on V4 jobs without restarts and resumes on V3", async () => {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    const v4Job = { algo: "pearlhash", blob: header + ancestors[0], job_id: "v4", pearlhash_cert_version: 4,
      pearlhash_base_target: "1" };
    const live = setJob(v4Job);
    miner.global.opt.pools[0].last_job = { ...v4Job, job_token: live.job_token };
    const unsupported = { type: "error", thread_id: 0, value: {
      message: "Compute function exception: PearlHash V4 unsupported: no bit-exact FP8 route on this device",
      device_failed: true,
    }};
    const recreated = miner.recreatedThreadCount();
    miner.messageHandler(unsupported);
    miner.messageHandler(unsupported);
    setJob({ ...v4Job, job_id: "v4b" });
    miner.messageHandler(unsupported);
    const lines = miner.loggedErrors.filter((line) => line.includes("no bit-exact FP8 route"));
    assert.equal(lines.length, 1);
    assert.match(lines[0] || "", /^PearlHash V4 job: compute worker 0 has no bit-exact FP8 route/);
    assert.equal(miner.timers.some(({ delay }) => delay === 5000), false);
    assert.equal(miner.recreatedThreadCount(), recreated);
    assert.deepEqual(miner.exitCodes, []);

    // The next V3 job hashes again; a later V4 job reports the device once more.
    setJob({ algo: "pearlhash", blob: header, job_id: "v3", pearlhash_base_target: "1" });
    miner.messageHandler(unsupported);
    assert.equal(miner.loggedErrors.filter((line) => line.includes("no bit-exact FP8 route")).length, 1);
    miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "100" }});
    setJob({ ...v4Job, job_id: "v4c" });
    miner.messageHandler(unsupported);
    assert.equal(miner.loggedErrors.filter((line) => line.includes("no bit-exact FP8 route")).length, 2);
    assert.equal(miner.timers.some(({ delay }) => delay === 5000), false);
  });

  test("V4 benchmarks append a zero parent to a bare header", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "bench", "pearlhash", "--job.dev", "gpu1*[m=256;k=4096;rank=256]",
        "--job.pearlhash_cert_version", "4" ],
      env: { MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: "12.0", MOM_SKIP_MSR: "1" },
    });
    const job = miner.sentMessages.find((item) => item.type === "bench")?.job;
    assert.ok(job);
    assert.equal(job.pearlhash_cert_version, 4);
    assert.equal(job.blob_hex?.length, 184 * 2);
    assert.ok(job.blob_hex?.endsWith("00".repeat(108)));
    assert.deepEqual([ job["intensity"], job["pearlhash_n"], job.pearlhash_k, job.pearlhash_rank ],
      [ 4096, 589824, 6144, 32 ]);
  });
});
