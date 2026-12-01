"use strict";

const s = require("./support");
const { test, pool, loadMinerWithStubs, withMockPool } = s;
/** @type {typeof import("node:assert/strict")} */
const assert = s.assert;
/** @type {(job: PoolJob) => MiningJob} */
const completeMiningJob = s.completeMiningJob;

/** @typedef {PoolJob} ZelJob */

test("ZelHash-family pools build the 140-byte header from the ZIP-301 notify", async () => {
  const version  = "04000000";
  const prevhash = "a8675c842f7a1342fadd00cd9b4e4909526b1c0ab5a747c5529b4deb13000000";
  const merkle   = "ce7d6ea2452245925fc70c3a08a3c3dd2ca4beab7481f237a19751666bfd25c3";
  const reserved = "0fd282d94b1e1a7f2c57eb3fb9e2853d990753fa137e13c99bd43f220d4fce69";
  const ntime    = "90e44f5d";
  const bits     = "ce28421d";
  const target   = "0000000a42ce000000000000000000000000000000000000000000000000000c";
  for (const algo of [ "zelhash", "zhash", "equihash192_7" ]) {
    await withMockPool({
      pool: { is_keepalive: true, login: "t1fluxwallet.worker" },
      opt: { job: { algo }}, pool_time: { keepalive: 0.001, first_job_wait: 0.001 },
    }, async ({ socket, writes, poolConfig }) => {
      /** @type {ZelJob | undefined} */
      let jobMessage;
      pool.connect_pool_throttle(0, /** @param {PoolJob} job */ (job) => {
        jobMessage = job;
        return completeMiningJob(job);
      });
      socket.emit("connect");
      assert.ok(writes[0]);
      assert.equal(writes[0].method, "mining.subscribe");

      // subscribe result -> [[["mining.notify",session]], NONCE1]; NONCE1 = "0a1b" (2-byte prefix)
      socket.emit("data", Buffer.from(
        '{"jsonrpc":"2.0","id":1,"error":null,"result":[[["mining.notify","sess"]],"0a1b"]}\n' +
        '{"jsonrpc":"2.0","id":2,"error":null,"result":true}\n' +
        '{"id":null,"method":"mining.set_target","params":["' + target + '"]}\n' +
        '{"id":null,"method":"mining.notify","params":["job1","' + version + '","' + prevhash + '","' +
          merkle + '","' + reserved + '","' + ntime + '","' + bits + '",true]}\n'
      ));

      assert.ok(writes[1]);
      assert.ok(jobMessage);
      assert.equal(writes[1].method, "mining.authorize");
      assert.deepEqual(writes[1].params, [ "t1fluxwallet.worker", "x" ]);
      assert.equal(poolConfig.job_state.extra_nonce, "0a1b");
      assert.equal(poolConfig.job_state.zelhash_target, target);
      assert.equal(jobMessage.algo, algo);
      assert.equal(jobMessage.job_id, "job1");
      assert.equal(jobMessage.target, target);
      assert.equal(jobMessage.ntime, ntime);
      assert.equal(jobMessage.nonce1_len, 2);
      assert.equal(jobMessage.noncebytes, 8);
      assert.equal(jobMessage.nonceoffset, 110); // 108 + nonce1_len
      // 280-hex = 140 bytes; nonce field (last 64 hex) = nonce1(0a1b) || zero nonce2 region.
      assert.ok(jobMessage.blob);
      assert.equal(jobMessage.blob.length, 280);
      assert.equal(jobMessage.blob.slice(0, 8), version);
      assert.equal(jobMessage.blob.slice(8, 72), prevhash);
      assert.equal(jobMessage.blob.slice(72, 136), merkle);
      assert.equal(jobMessage.blob.slice(136, 200), reserved);
      assert.equal(jobMessage.blob.slice(200, 208), ntime);
      assert.equal(jobMessage.blob.slice(208, 216), bits);
      assert.equal(jobMessage.blob.slice(216), "0a1b" + "0".repeat(60));
      socket.emit("data",
        Buffer.from(JSON.stringify({ method: "mining.set_extranonce", params: [ "abcd1234" ]}) + "\n"));
      assert.equal(poolConfig.job_state.extra_nonce, "abcd1234");
      assert.equal(jobMessage.nonce1_len, 2);
      assert.equal(jobMessage.ntime, ntime);
      assert.equal(jobMessage.blob.slice(216), "0a1b" + "0".repeat(60));
    });
  }
});

test("ZelHash submit uses stored ZIP-301 metadata for its current job", async () => {
  const miner = await loadMinerWithStubs();
  const solution = "34" + "ab".repeat(52); // 0x34 compactSize + 52-byte compressed proof = 106 hex
  miner.global.opt.pools[0].inferred_protocol = "echelon";
  miner.global.opt.pools[0].login = "t1fluxwallet.worker";
  miner.global.opt.pools[0].last_job = {
    job_id: "job1", job_token: "token", submit_mode: "zelhash", algo: "zelhash",
    ntime: "90e44f5d",
    nonce1_len: 2,
    // 280-hex header; only the 32-byte nonce (last 64 hex) is read here = nonce1 "0a1b" || zero nonce2.
    blob: "0".repeat(216) + "0a1b" + "0".repeat(60),
  };

  miner.messageHandler({
    thread_id: 0,
    type: "result",
    value: {
      pool_id: "0",
      worker_id: "worker",
      job_id: "job1",
      job_token: "token",
      nonce: "0000000000000007", // 8-byte search counter, big-endian (native %016 PRIx64)
      hash: "00".repeat(32),
      solution: solution,
    },
  });

  assert.equal(miner.poolWrites.length, 1);
  const write = miner.poolWrites[0];
  assert.ok(write);
  assert.equal(write.json.method, "mining.submit");
  // nonce2 = counter(LE) || nonce2 tail past the counter; nonce1 prefix excluded.
  // counter 0x...07 -> wire LE "0700000000000000"; tail = zeros; total = 32 - 2 = 30 bytes = 60 hex.
  assert.equal(JSON.stringify(write.json.params), JSON.stringify([
    "t1fluxwallet.worker",
    "job1",
    "90e44f5d",
    "0700000000000000" + "0".repeat(60 - 16),
    solution,
  ]));
});

test("ZelHash counter serialization preserves padding, byte order, and the job tail", async () => {
  const { equihashSubmitParams } = require("../../miner/submission");
  const miner = await loadMinerWithStubs();
  const poolConfig = miner.global.opt.pools[0];
  assert.ok(poolConfig);
  const solution = "34" + "ab".repeat(52);
  const cases = [
    [ "7", "0700000000000000" ],
    [ "0", "0000000000000000" ],
    [ "0123456789abcdef", "efcdab8967452301" ],
    [ "0x0123456789ABCDEF", "EFCDAB8967452301" ],
  ];
  for (const prefixBytes of [ 0, 2, 24 ]) {
    const tail = "ab".repeat(24 - prefixBytes);
    const job = {
      job_id: "counter-job", ntime: "01020304", nonce1_len: prefixBytes, algo: "zelhash",
      blob: "00".repeat(108) + "cd".repeat(prefixBytes) + "77".repeat(8) + tail,
    };
    const original = { ...job };
    for (const [ nonce, wire ] of cases) {
      assert.ok(nonce && wire);
      assert.deepEqual(equihashSubmitParams(poolConfig, job, { nonce, solution }),
        [ poolConfig.login, "counter-job", "01020304", wire + tail, solution ]);
    }
    for (const nonce of [ "", "gg", "f".repeat(17), "0x" ]) {
      assert.throws(() => equihashSubmitParams(poolConfig, job, { nonce, solution }), /Invalid nonce/);
    }
    assert.deepEqual(job, original);
  }
});

test("ZHash variants submit their full CompactSize-prefixed proofs", async () => {
  const variants = /** @type {Array<[string, string, number]>} */
    ([[ "zhash", "64", 100 ], [ "equihash192_7", "fd9001", 400 ]]);
  for (const [ algo, prefix, bytes ] of variants) {
    const miner = await loadMinerWithStubs();
    const solution = prefix + "cd".repeat(bytes);
    miner.global.opt.pools[0].inferred_protocol = "zelhash";
    miner.global.opt.pools[0].login = `${algo}.worker`;
    miner.global.opt.pools[0].last_job = {
      job_id: "job1", job_token: "token", submit_mode: "zelhash", ntime: "90e44f5d", nonce1_len: 2, algo,
      blob: "0".repeat(216) + "0a1b" + "0".repeat(60),
    };
    const result = {
      pool_id: "0", worker_id: "worker", job_id: "job1", job_token: "token", nonce: "0000000000000007",
      hash: "00".repeat(32), solution,
    };
    for (const invalid of [ solution.slice(0, -2), "00" + solution.slice(2) ]) {
      miner.messageHandler({ thread_id: 0, type: "result", value: { ...result, solution: invalid }});
    }
    assert.equal(miner.poolWrites.length, 0);
    miner.messageHandler({ thread_id: 0, type: "result", value: result });
    const write = miner.poolWrites[0];
    assert.ok(write);
    assert.deepEqual(write.json.params, [
      `${algo}.worker`, "job1", "90e44f5d",
      "0700000000000000" + "0".repeat(60 - 16), solution,
    ]);
  }
});
