"use strict";

const { assert, test, loadMinerWithStubs, withConnectedPool, submitResult } = require("./support");
const { assertFields, assertProperties, assertRows } = require("../common/host-test");
const { assertJob, assertStratumSubmit, stratumSubmitTest } = require("../common/logic-win-pool");

test("ZelHash-family pools build the 140-byte header from the ZIP-301 notify", async () => {
  const version = "04000000";
  const prevhash = "a8675c842f7a1342fadd00cd9b4e4909526b1c0ab5a747c5529b4deb13000000";
  const merkle = "ce7d6ea2452245925fc70c3a08a3c3dd2ca4beab7481f237a19751666bfd25c3";
  const reserved = "0fd282d94b1e1a7f2c57eb3fb9e2853d990753fa137e13c99bd43f220d4fce69";
  const ntime = "90e44f5d", bits = "ce28421d";
  const target = "0000000a42ce000000000000000000000000000000000000000000000000000c";
  for (const algo of [ "zelhash", "zhash", "equihash192_7" ]) {
    await withConnectedPool({
      pool: { is_keepalive: true, login: "t1fluxwallet.worker" },
      opt: { job: { algo }}, pool_time: { keepalive: 0.001, first_job_wait: 0.001 },
    }, ({ send, writes, poolConfig, jobs }) => {
      assert.equal(writes[0]?.method, "mining.subscribe");
      // subscribe result -> [[["mining.notify",session]], NONCE1]; NONCE1 = "0a1b" (2-byte prefix)
      send(
        { jsonrpc: "2.0", id: 1, error: null, result: [[[ "mining.notify", "sess" ]], "0a1b" ]},
        { jsonrpc: "2.0", id: 2, error: null, result: true },
        { id: null, method: "mining.set_target", params: [ target ]},
        { id: null, method: "mining.notify", params: [ "job1", version, prevhash, merkle, reserved, ntime, bits, true ]});
      assertFields(writes[1], { method: "mining.authorize", params: [ "t1fluxwallet.worker", "x" ]}, algo);
      assertFields(poolConfig.job_state, { extra_nonce: "0a1b", zelhash_target: target }, algo);
      // The nonce offset follows the 108-byte header and the two-byte nonce1.
      const job = assertJob(jobs[0], {
        algo, job_id: "job1", target, ntime, nonce1_len: 2, noncebytes: 8, nonceoffset: 110,
      }, algo);
      // 280-hex = 140 bytes; nonce field (last 64 hex) = nonce1(0a1b) || zero nonce2 region.
      assert.equal(job.blob, version + prevhash + merkle + reserved + ntime + bits + "0a1b" + "0".repeat(60));
      send({ method: "mining.set_extranonce", params: [ "abcd1234" ]});
      assert.equal(poolConfig.job_state.extra_nonce, "abcd1234");
      assertProperties(job, { nonce1_len: 2, ntime });
      assert.equal(job.blob.slice(216), "0a1b" + "0".repeat(60));
    });
  }
});

const zipJob = (algo) => ({
  job_id: "job1", submit_mode: "zelhash", algo, ntime: "90e44f5d", nonce1_len: 2,
  blob: "0".repeat(216) + "0a1b" + "0".repeat(60),
});
// nonce2 = counter(LE) || nonce2 tail past the counter; nonce1 prefix excluded.
const zipParams = (login, solution) => [ login, "job1", "90e44f5d", "0700000000000000" + "0".repeat(44), solution ];
const zelProof = "34" + "ab".repeat(52); // 0x34 compactSize + 52-byte compressed proof = 106 hex

stratumSubmitTest("ZelHash submit uses stored ZIP-301 metadata for its current job", zipJob("zelhash"),
  { nonce: "0000000000000007", solution: zelProof }, zipParams("t1fluxwallet.worker", zelProof),
  { inferred_protocol: "echelon", login: "t1fluxwallet.worker" });

test("ZelHash counter serialization preserves padding, byte order, and the job tail", async () => {
  const { equihashSubmitParams } = require("../../miner/submission");
  const miner = await loadMinerWithStubs();
  const poolConfig = miner.global.opt.pools[0];
  assert.ok(poolConfig);
  const solution = zelProof;
  const cases = [
    [ "7", "0700000000000000" ], [ "0", "0000000000000000" ],
    [ "0123456789abcdef", "efcdab8967452301" ], [ "0x0123456789ABCDEF", "EFCDAB8967452301" ],
  ];
  for (const prefixBytes of [ 0, 2, 24 ]) {
    const tail = "ab".repeat(24 - prefixBytes);
    const job = {
      job_id: "counter-job", ntime: "01020304", nonce1_len: prefixBytes, algo: "zelhash",
      blob: "00".repeat(108) + "cd".repeat(prefixBytes) + "77".repeat(8) + tail,
    };
    const original = { ...job };
    assertRows(cases, ([ nonce, wire ]) => assert.deepEqual(equihashSubmitParams(poolConfig, job, { nonce, solution }),
      [ poolConfig.login, "counter-job", "01020304", wire + tail, solution ]));
    for (const nonce of [ "", "gg", "f".repeat(17), "0x" ]) {
      assert.throws(() => equihashSubmitParams(poolConfig, job, { nonce, solution }), /Invalid nonce/);
    }
    assert.deepEqual(job, original);
  }
});

test("ZHash variants submit their full CompactSize-prefixed proofs", async () => {
  for (const [ algo, prefix, bytes ] of [[ "zhash", "64", 100 ], [ "equihash192_7", "fd9001", 400 ]]) {
    const miner = await loadMinerWithStubs();
    const solution = prefix + "cd".repeat(bytes);
    Object.assign(miner.global.opt.pools[0], {
      inferred_protocol: "zelhash", login: `${algo}.worker`,
      last_job: { ...zipJob(algo), job_token: "token" },
    });
    const base = { job_id: "job1", nonce: "0000000000000007", solution };
    for (const invalid of [ solution.slice(0, -2), "00" + solution.slice(2) ]) {
      submitResult(miner, { ...base, solution: invalid });
    }
    assert.equal(miner.poolWrites.length, 0);
    submitResult(miner, base);
    assertStratumSubmit(miner, zipParams(algo + ".worker", solution));
  }
});
