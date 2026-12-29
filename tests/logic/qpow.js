"use strict";
const { assertProperties } = require("../common/host-test");

const s = require("./support");
const { test, loadMinerWithStubs, withConnectedPool, submitResult } = s;
const assert = s.assert;

const MINING_HASH = "8d".repeat(32);
const BOUND = ((1n << 512n) - 1n) / 18253611008n;
// A Quantus pool job as the default login dialect delivers it, with the whole 64-byte bound as its target.
const POOL_JOB = { difficulty: 18253611008, extranonce: "3a37e843", job_id: "j1", mining_hash: MINING_HASH,
  target: BOUND.toString(16).padStart(128, "0") };

async function withQpowPool(body, { connect = false, logged_in = true } = {}) {
  const miner = await loadMinerWithStubs();
  miner.global.opt.job.algo = "qpow";
  await withConnectedPool({ pool: { logged_in }, opt: { job: { algo: "qpow" }}, connect, miner }, (ctx) => body(miner, ctx));
}

function qpowTest(name, body, options) {
  test(name, () => withQpowPool(body, options));
}

// Native jobs the miner sent, with the fields every QPoW job carries.
function nativeJobs(miner) {
  return miner.sentMessages.filter((message) => message.type === "job").map(({ job }) => ({
    ...job, target: String(job?.target), blob_hex: String(job?.blob_hex), job_token: String(job?.["job_token"]),
  }));
}

qpowTest("QPoW pool jobs derive the 512-bit share bound from the difficulty and lay out the native blob", (miner, { send, poolConfig }) => {
  send({ jsonrpc: "2.0", method: "job", params: { clean_jobs: true, job: POOL_JOB }});
  const [ job ] = nativeJobs(miner);
  assert.ok(job);
  assert.equal(job.algo, "qpow");
  assert.equal(job.target, (BOUND >> 256n).toString(16).padStart(64, "0"));
  assert.equal(job.target.slice(0, 16), "000000003c3c3c3c");
  assertProperties(job, { noncebytes: 8, nonceoffset: 64 });
  assert.match(job.blob_hex, new RegExp(`^${MINING_HASH}3a37e843[0-9a-f]{56}${"00".repeat(8)}$`));
  assert.equal(poolConfig.last_job?.["clean_jobs"], true);
  // The high half's free bytes are random per job.
  send({ jsonrpc: "2.0", method: "job", params: { job: { ...POOL_JOB, job_id: "j2" }}});
  assert.notEqual(nativeJobs(miner)[1]?.blob_hex.slice(72, 128), job.blob_hex.slice(72, 128));
  // Pools may send only the bound's top bytes.
  send({ jsonrpc: "2.0", method: "job", params: { job: { ...POOL_JOB, job_id: "j3", target: "000000003c3c3c3c" }}});
  assert.equal(nativeJobs(miner)[2]?.target, job.target);
});

qpowTest("Generic QPoW login jobs mine the same 512-bit bound as Quantus pool jobs", (miner, { send }) => {
  send({ jsonrpc: "2.0", method: "job", params: { algo: "qpow", job_id: "j", blob: "00".repeat(72), difficulty: 18253611008 }});
  assert.equal(nativeJobs(miner)[0]?.target, POOL_JOB.target.slice(0, 64));
});

test("QPoW difficulty is exact as a decimal string and refused where it would be wrong", async () => {
  const large = (1n << 200n) + 12345n;
  await withQpowPool((miner, { send }) => {
    send({ method: "job", params: { job: { ...POOL_JOB, difficulty: large.toString(), target: undefined }}});
    assert.equal(nativeJobs(miner)[0]?.target, ((((1n << 512n) - 1n) / large) >> 256n).toString(16).padStart(64, "0"));
  });
  // A refused job ends the session, so each bad case gets its own.
  for (const bad of [{ difficulty: 2 ** 60 }, { difficulty: 1.5 }, { difficulty: 0 }, { difficulty: "0" },
    { target: "000000003c3c3c3e" }, { target: (BOUND - 1n).toString(16).padStart(128, "0") },
    { target: ((BOUND >> 440n) + 5n).toString(16).padStart(18, "0") }, { target: "zz" }, { target: "" },
    { target: "0".repeat(130) }, { mining_hash: "8d" }, { extranonce: "3a3" }, { extranonce: "00".repeat(25) }]) {
    await withQpowPool((miner, { send }) => {
      send({ method: "job", params: { job: { ...POOL_JOB, ...bad }}});
      assert.equal(nativeJobs(miner).length, 0, JSON.stringify(bad));
    });
  }
});

qpowTest("QPoW login replies carry the first job", (miner, { send, writes }) => {
  assert.equal(writes[0]?.["method"], "login");
  send({ id: 1, error: null, result: { extensions: [ "keepalive" ], id: "session-1", status: "OK", job: POOL_JOB }});
  const [ job ] = nativeJobs(miner);
  assert.ok(job);
  assert.equal(job.target.slice(0, 16), "000000003c3c3c3c");
  assert.equal(job.worker_id, "session-1");
}, { connect: true, logged_in: false });

// The share nonce of a search counter is sycl/qpow/poseidon2.h's low_nonce (tests/native/qpow-host.cpp `print`).
test("QPoW share nonces map search counters as the native low_nonce does", () => {
  const { qpowSubmitParams } = require("../../miner/submission");
  for (const [ counter, low ] of [
    [ "000000000000003f", "43ffff3ffc000040d1fbff3fb5020040bd00004004ffff3f2f0400404bfdff3f" ],
    [ "000000007fffffff", "3fffff470d01001ec6fbff55b802003ac1000038f3feff613a04002a48fdff45" ],
    [ "0000000080000000", "0000004000000040000000400000004000000040000000400100004000000040" ],
    [ "2000000000000000", "0000004000000040000000400000004000000040000000400000004001000040" ],
    [ "1fffffff80000001", "fdffff3f04000040efffff3f0b00004003000040fcffff3f10000080f5ffff3f" ],
    [ "ffffffffffffffff", "3fffff470d01001ec6fbff55b802003ac1000038f3feff613904006a4ffdff45" ],
  ]) {
    const params = qpowSubmitParams({ job_id: "j", blob: "00".repeat(72) },
      { worker_id: "w", nonce: counter, hash: "81".repeat(32), mix_hash: "82".repeat(32) });
    assert.equal(params?.nonce, "00".repeat(32) + low, counter);
  }
});

qpowTest("QPoW shares submit the 64-byte nonce of the search counter and the 64-byte hash", (miner, { send, poolConfig }) => {
  poolConfig.worker_id = "session-1";
  send({ method: "job", params: { job: { ...POOL_JOB, extranonce: "" }}});
  const [ job ] = nativeJobs(miner);
  assert.ok(job && poolConfig.last_job);
  poolConfig.last_job.blob = MINING_HASH + "2a".repeat(32) + "00".repeat(8);
  submitResult(miner, {
    worker_id: "session-1", job_id: "j1", job_token: job.job_token,
    nonce: "1234567890abcdef", hash: "81".repeat(32), mix_hash: "82".repeat(32),
  });
  assert.equal(miner.loggedErrors.length, 0);
  assert.deepEqual(miner.poolWrites[0]?.json, {
    jsonrpc: "2.0", id: 3, method: "submit",
    params: { id: "session-1", job_id: "j1", result: "81".repeat(32) + "82".repeat(32),
      nonce: "2a".repeat(32) + "4fbc0a41155e923b3e84dd4260f4373fb143f53eeba16d44b3288b61a00bc840" },
  });
  for (const hashes of [{ hash: "81".repeat(32) }, { hash: "81".repeat(64), mix_hash: "82".repeat(32) }]) {
    submitResult(miner, { worker_id: "session-1", job_id: "j1", job_token: job.job_token, nonce: "01", ...hashes });
  }
  assert.equal(miner.poolWrites.length, 1);
});
