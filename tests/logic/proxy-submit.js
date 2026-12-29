"use strict";

const s = require("./support");
const { test, loadMinerWithStubs, submitResult } = s;
const assert = s.assert;

const HASH = "AB".repeat(32);
const MIX_HASH = "CD".repeat(32);
const HEADER_HASH = "EF".repeat(32);
const EDGES = "00000001".repeat(42);
const SOLUTION = "12".repeat(104);
const PROOF = Buffer.from("proof").toString("base64");
const HASH_LO = HASH.toLowerCase();

const nativeSubmit = (params, result) =>
  ({ jsonrpc: "2.0", id: 3, method: "mining.submit", params, ...(result === undefined ? {} : { result }) });

const mixHashCase = (job, expectedResult) => ({
  job: { ...job, header_hash: HEADER_HASH },
  value: { header_hash: "0x" + HEADER_HASH, mix_hash: MIX_HASH },
  expected: nativeSubmit([ "wallet", "job", "0x0000000000000001", "0x" + HEADER_HASH, "0x" + MIX_HASH ], expectedResult),
});

test("native submit-result negotiation changes only supported submit envelopes", async () => {
  const cases = [
    { name: "Raven native submit", ...mixHashCase({ submit_mode: "raven", submit_result: true }, HASH_LO) },
    { name: "Eth native submit", ...mixHashCase({ submit_mode: "eth", submit_result: true }, HASH_LO) },
    { name: "Ergo native submit", job: { submit_mode: "erg", submit_result: true, extra_nonce2_size: 6, ntime: "00000002" },
      expected: nativeSubmit([ "wallet", "job", "000000000001", "00000002", "0000000000000001" ], HASH_LO) },
    { name: "Kaspa native submit", job: { submit_mode: "kaspa", submit_result: true },
      expected: nativeSubmit([ "wallet", "job", "0x0000000000000001" ], HASH_LO) },
    { name: "FishHash custom submit keeps its envelope", job: { submit_mode: "ironfish", submit_result: true },
      expected: { id: 2, method: "mining.submit", body: { miningRequestId: "job", randomness: "0000000000000001" }, result: HASH_LO }},
    { name: "pool negotiation mutation does not alter the matched job", mutatePool: true,
      ...mixHashCase({ submit_mode: "raven", submit_result: true }, HASH_LO) },
    { name: "unset submit-result flag", ...mixHashCase({ submit_mode: "raven" }) },
    { name: "false submit-result flag", ...mixHashCase({ submit_mode: "raven", submit_result: false }) },
    { name: "proof-only PearlHash submit", job: { submit_mode: "pearlhash", submit_result: true }, omitHash: true,
      value: { plain_proof: PROOF, jackpot: "0123456789abcdef".repeat(4), adjustment_factor: "524288" },
      expected: nativeSubmit({ job_id: "job", plain_proof: PROOF, jackpot: "0123456789abcdef".repeat(4), adjustment_factor: 524288 }) },
    { name: "C29 generic submit keeps result and edges", job: { submit_mode: null, submit_result: true },
      value: { edges: EDGES }, expected: { jsonrpc: "2.0", id: 3, method: "submit",
        params: { job_id: "job", nonce: "0000000000000001", id: "worker", result: HASH, pow: Array(42).fill(1) }}},
    { name: "Cortex submit has no native result member",
      job: { submit_mode: "cortex", submit_result: true, header_hash: HEADER_HASH }, value: { edges: EDGES },
      expected: { jsonrpc: "2.0", id: 73, method: "ctxc_submitWork",
        params: [ "0x0000000000000001", "0x" + HEADER_HASH, "0x" + EDGES ], worker: "mom" }},
    { name: "Beam submit has no native result member", job: { submit_mode: "beam", submit_result: true },
      value: { solution: SOLUTION },
      expected: { jsonrpc: "2.0", id: "job", method: "solution", nonce: "0100000000000000", output: SOLUTION }},
  ];
  for (const { name, job, mutatePool, omitHash, value, expected } of cases) {
    const miner = await loadMinerWithStubs();
    const pool = miner.global.opt.pools[0];
    pool.login = "wallet";
    pool.last_job = { job_id: "job", job_token: "token", ...job };
    if (mutatePool) { pool["extensions"] = [ "mo-native" ]; }
    // Send the worker message directly because submitResult fills in a missing hash.
    miner.messageHandler({ thread_id: 0, type: "result", value: {
      pool_id: "0", worker_id: "worker", job_id: "job", job_token: "token",
      ...(omitHash ? {} : { hash: HASH }), nonce: "0000000000000001", ...value,
    }});
    assert.equal(miner.poolWrites.length, 1, name);
    const actual = miner.poolWrites[0]?.json;
    assert.deepEqual(actual, expected, name);
    assert.equal(Object.hasOwn(actual, "result"), Object.hasOwn(expected, "result"), name);
  }
});

test("C29 submissions match the worker edge count to the job proof size", async () => {
  const miner = await loadMinerWithStubs();
  miner.global.opt.pools[0].last_job = { job_id: "job", job_token: "token", proofsize: 32 };
  submitResult(miner, { nonce: "00000001", hash: HASH, edges: EDGES });
  assert.equal(miner.poolWrites.length, 0);
  submitResult(miner, { nonce: "00000001", hash: HASH, edges: "00000001".repeat(32) });
  assert.equal(miner.poolWrites.length, 1);
  assert.equal(miner.poolWrites[0]?.json.params.pow?.length, 32);
});
