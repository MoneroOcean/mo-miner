"use strict";

const { test, assert, helper, opts, submitResult, testSubmit } = require("./support");
const { assertFields } = require("../common/logic-win-contracts");
const { sentJob } = require("../common/logic-win-miner");
const {
  jobPool, poolTest, minerPoolTest, assertJob, assertStratumSubmit, stratumSubmitTest,
} = require("../common/logic-win-pool");

const login = "nexa:wallet.worker", extraNonce = "0000000000000001", ntime = "0000000063b1fb60";
const echelonPool = (extra_nonce, extra_nonce2_size, overrides) => jobPool({
  protocol: "echelon", logged_in: true, job_state: { extra_nonce, extra_nonce2_size }, ...overrides,
}, "nexapow");

poolTest("Nexa pools use Echelon jobs and exact Stratum difficulty targets",
  { pool: { login }, opt: { job: { algo: "nexapow" }}}, ({ send, writes, poolConfig, jobs }) => {
    const header = "e9c64cfd6711c5eaa8d20dc4c4a430b1e22141ecc1ad701471492420432d8a4b";
    const notify = (id, time, clean) => ({
      id: null, method: "mining.notify", params: [ id, header, "1b02fab2", time, clean ],
    });
    assert.deepEqual(writes[0], { jsonrpc: "2.0", id: 1, method: "mining.subscribe", params: [ opts.agent_str ]});
    send(
      { id: 1, result: [[[ "mining.set_difficulty", "session" ]], extraNonce, 8 ], error: null },
      { id: 2, result: true, error: null },
      { id: null, method: "mining.set_difficulty", params: [ 2.5 ]}, notify("4f", ntime, true));
    assert.deepEqual(writes[1]?.params, [ login, "x" ]);
    assertJob(jobs[0], {
      submit_mode: "echelon", blob: header + extraNonce + "00".repeat(8), target: helper.ethDiff2Target(2.5),
      noncebytes: 8, nonceoffset: 40, extra_nonce: extraNonce, ntime,
    });
    send(notify("__proto__", "0000000063b1fb61", false));
    assertJob(poolConfig.last_job, { job_id: "__proto__", extra_nonce: extraNonce, ntime: "0000000063b1fb61" });
  });

minerPoolTest("Nexa numeric job IDs survive native result matching and submission",
  echelonPool("01".repeat(8), 8, { login }), ({ send, poolConfig, miner }) => {
    const jobId = Number.MAX_SAFE_INTEGER - 1;
    const numericId = (id, stage) => {
      assert.equal(id, jobId, stage);
      assert.equal(typeof id, "number", stage);
    };
    send({ method: "mining.notify", params: [ jobId, "e9".repeat(32), "1b02".repeat(2), "63b1fb60".repeat(2), true ]});
    const job = assertJob(poolConfig.last_job, { submit_mode: "echelon" });
    numericId(job.job_id, "pool");
    const native = sentJob(miner, "job");
    numericId(native.job_id, "native");
    assert.equal(typeof native.job_token, "string");
    submitResult(miner, { job_id: String(jobId), job_token: native.job_token, nonce: "00".repeat(7) + "01" });
    assert.equal(miner.loggedErrors.length, 0);
    assert.equal(miner.poolWrites.length, 1);
    const request = miner.poolWrites[0]?.json;
    assert.equal(request?.method, "mining.submit");
    numericId(request.params[1], "submit");
  });

function rejectedNotify(name, options, ...fields) {
  poolTest(name, options, ({ send, jobs }) => {
    send({ method: "mining.notify", params: [ "invalid", "00".repeat(32), ...fields ]});
    assert.equal(jobs.length, 0);
  });
}

rejectedNotify("Nexa official Echelon jobs require the clean-jobs boolean",
  echelonPool(extraNonce, 8), "1d00ffff", ntime, 1);

stratumSubmitTest("Nexa submit preserves the job's complete 128-bit Echelon nonce",
  { job_id: "old", submit_mode: "echelon", extra_nonce: extraNonce, ntime }, { nonce: "00003e05486566fd" },
  [ login, "old", "000000000000000100003e05486566fd", ntime ],
  { login, job_state: { extra_nonce: "0000000000000002" }});

minerPoolTest("Nexa four-field jobs separate the pool prefix from the eight-byte worker nonce",
  echelonPool("10203040", 4), ({ send, poolConfig, miner }) => {
    const wireHeader = Buffer.from(Array.from({ length: 32 }, (_, index) => index));
    send({ method: "mining.notify", params: [ "short-job", wireHeader.toString("hex"), 1234567, "1d00ffff" ]});
    const job = assertJob(poolConfig.last_job, {
      blob: Buffer.from(wireHeader).reverse().toString("hex") + "10203040" + "00".repeat(8),
      height: 1234567, nbits: "1d00ffff", ntime: undefined, extra_nonce2_size: 4, xn: undefined,
    });
    assertFields(sentJob(miner, "job"), {
      blob_hex: job.blob, noncebytes: 8, nonceoffset: 36, nonce: "00".repeat(8), nicehash_mask: "00".repeat(8),
    });
  });

test("Nexa four-field submission sends the complete worker nonce with the job's fixed prefix", async () => {
  const miner = await testSubmit(
    { job_id: "short-job", job_token: "short-token", submit_mode: "echelon",
      extra_nonce: "10203040", extra_nonce2_size: 4, noncebytes: 8, nonceoffset: 36 },
    { job_token: "short-token", nonce: "5060708090a0b0c0" },
    { job_state: { extra_nonce: "99887766", extra_nonce2_size: 8 }},
  );
  assertStratumSubmit(miner,
    [ miner.global.opt.pools[0].login, "short-job", "10203040", "00000000", "5060708090a0b0c0" ]);
});

test("Nexa four-field submission rejects an invalid fixed prefix", () => {
  const { nexaSubmitParams } = require("../../miner/submission");
  assert.throws(() => nexaSubmitParams({ login: "user" },
    { extra_nonce: "102030", extra_nonce2_size: 4 },
    { nonce: "5060708090a0b0c0", job_id: "short-job" }), /fixed nonce prefix/);
});

for (const [ name, prefix, size, height, bits ] of [
  [ "wrong prefix width", "1020", 4, 1234567, "1d00ffff" ],
  [ "wrong suffix width", "10203040", 8, 1234567, "1d00ffff" ],
  [ "invalid height", "10203040", 4, -1, "1d00ffff" ],
  [ "invalid compact bits", "10203040", 4, 1234567, "zz" ],
]) {
  rejectedNotify(`Nexa four-field jobs reject ${name} before dispatch`, echelonPool(prefix, size), height, bits);
}
