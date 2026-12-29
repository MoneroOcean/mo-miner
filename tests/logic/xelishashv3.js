"use strict";

const { test, assert, opts, withConnectedPool, unexpectedPoolJob, testSubmit } = require("./support");
const { assertFields } = require("../common/logic-win-contracts");
const { minerTest, sentJob } = require("../common/logic-win-miner");
const { poolTest, poolCases, assertJob, assertStratumSubmit, stratumSubmitTest } = require("../common/logic-win-pool");

const EXTRA = "22".repeat(32), PUBKEY = "33".repeat(32);
const xelisPool = (pool = {}) => ({
  pool: { protocol: "xelis", login: "xel:wallet", ...pool }, opt: { job: { algo: "xelishashv3" }},
});
const subscribeReply = (session = "session", extra = EXTRA, pubkey = PUBKEY) => ({
  jsonrpc: "2.0", id: 1, result: [ session, extra, 32, pubkey ],
});
const authOk = { jsonrpc: "2.0", id: 2, result: true };
const noJob = () => ({ ...xelisPool(), onJob: unexpectedPoolJob });

poolTest("XELIS v3 jobs infer the versioned subscribe and authorize protocol", {
  pool: { login: "xel:wallet.worker", is_keepalive: true }, opt: { job: { algo: "xelishashv3" }},
}, ({ send, writes, poolConfig, jobs }) => {
  const jobId = "aa".repeat(16), header = "11".repeat(32);
  assert.deepEqual(writes[0], {
    jsonrpc: "2.0", id: 1, method: "mining.subscribe", params: [ opts.agent_str, [ "xel/v3" ]],
  });
  send(subscribeReply(), { method: "mining.set_difficulty", params: [ 512 ]}, authOk,
    { method: "mining.notify", params: [ jobId, "19726D97F49", header, "XEL/V3", true ]});
  assert.deepEqual(writes[1]?.params, [ "xel:wallet", "worker", "x" ]);
  assert.equal(poolConfig.logged_in, true);
  assertFields(poolConfig.job_state, { xelis_extra_nonce: EXTRA, xelis_public_key: PUBKEY });
  assertJob(jobs[0], {
    algo: "xelishashv3", submit_mode: "xelis", job_id: jobId, noncebytes: 8, nonceoffset: 40,
    blob: header + "0000019726D97F49" + "00".repeat(8) + EXTRA + PUBKEY,
    target: (((1n << 256n) - 1n) / 512n).toString(16).padStart(64, "0"),
  });
  send({ jsonrpc: "2.0", id: 4, method: "mining.ping" });
  assert.deepEqual(writes[2], { jsonrpc: "2.0", id: 4, method: "mining.pong" });
});

for (const [ name, ids, accepted ] of [
  [ "XELIS pool version and opaque job IDs preserve their wire values", [ "0", "work:7", 0 ], true ],
  [ "XELIS rejects empty and oversized opaque job IDs", [ "", "x".repeat(257) ], false ],
]) {
  poolCases(name, () => xelisPool(), ids, ({ send, poolConfig, jobs }, jobId) => {
    const label = JSON.stringify(jobId);
    send(subscribeReply(""), authOk, { id: 1, method: "mining.set_difficulty", params: [ 250000 ]},
      { id: 1, method: "mining.notify", params: [ jobId, "1", "11".repeat(32), "xel/3", true ]});
    if (accepted) {
      assertJob(jobs[0], { job_id: jobId, algo: "xelishashv3" }, label);
      assert.equal(poolConfig.bad_shares, 0, label);
    } else {
      assert.equal(jobs.length, 0, label);
      assert.equal(poolConfig.last_job, null, label);
    }
  });
}

const updateKeys = (send, key, params) => send(
  subscribeReply("session", "44".repeat(32), "55".repeat(32)), authOk,
  { method: "mining.set_extranonce", params: [ "66".repeat(32), 32, key ]},
  { method: "mining.notify", params });

poolTest("XELIS legacy v3 alias accepts extranonce and public-key updates",
  xelisPool({ protocol: "XELIS" }), ({ send, writes, jobs }) => {
    const newPubkey = "77".repeat(32);
    updateKeys(send, newPubkey, [ "bb".repeat(16), "1", "aa".repeat(32), "xel/2", false ]);
    assert.deepEqual(writes[1]?.params, [ "xel:wallet", "mom", "x" ]);
    assert.equal(jobs[0]?.blob, "aa".repeat(32) + "0000000000000001" + "00".repeat(8) + "66".repeat(32) + newPubkey);
  });

poolTest("XELIS rejects a mixed stale key pair after a malformed update", noJob(), ({ send, poolConfig }) => {
  updateKeys(send, "invalid-key", [ "job", "1", "aa".repeat(32), "xel/v3", true ]);
  assertFields(poolConfig.job_state, { xelis_extra_nonce: "", xelis_public_key: "" });
  assert.equal(poolConfig.last_job, null);
});

const sendJob = (send, difficulty, timestamp = "1") => send(
  subscribeReply(), authOk, { method: "mining.set_difficulty", params: [ difficulty ]},
  { method: "mining.notify", params: [ "aa".repeat(16), timestamp, "11".repeat(32), "xel/v3", true ]});

poolCases("XELIS rejects invalid pool difficulty before building a job", noJob,
  [ 0, -1, "1.5", "not-a-number", "1".repeat(79) ], ({ socket, send }, difficulty) => {
    sendJob(send, difficulty);
    assert.equal(socket.destroyed, true, String(difficulty));
  });

poolTest("XELIS keeps full 256-bit pool difficulty exact", xelisPool(), ({ send, poolConfig, jobs }) => {
  const difficulty = (1n << 200n).toString();
  sendJob(send, difficulty);
  assert.equal(poolConfig.job_state.xelis_difficulty, difficulty);
  assertJob(jobs[0], { target: (((1n << 256n) - 1n) / BigInt(difficulty)).toString(16).padStart(64, "0"),
    difficulty: undefined });
});

poolTest("XELIS rejects timestamps that JavaScript cannot represent exactly", noJob(), ({ socket, send }) => {
  sendJob(send, 1, Number.MAX_SAFE_INTEGER + 1);
  assert.equal(socket.destroyed, true);
});

const nonce = "0011223344556677";
function checkWorker(login, worker) {
  const options = xelisPool({ protocol: undefined, login, worker });
  return withConnectedPool({ ...options, onJob: unexpectedPoolJob }, ({ send, writes }) => {
    send(subscribeReply());
    assert.deepEqual(writes[1]?.params, [ "xel:wallet", worker, "x" ]);
  });
}

test("XELIS authorize falls back to the configured worker after an empty login suffix", () =>
  checkWorker("xel:wallet.", "rig"));

test("XELIS configured worker overrides the login suffix in authorize and submit", async () => {
  const login = "xel:wallet.embedded", worker = "configured";
  const miner = await testSubmit({ submit_mode: "xelis" }, { nonce }, { login, worker });
  assertStratumSubmit(miner, [ "configured", "job", nonce ]);
  await checkWorker(login, worker);
});

stratumSubmitTest("XELIS submit uses the worker suffix without a 0x nonce prefix",
  { submit_mode: "xelis" }, { nonce }, [ "worker", "job", nonce ], { login: "xel:wallet.worker" });

stratumSubmitTest("XELIS submit preserves a numeric pool job ID",
  { job_id: 0, submit_mode: "xelis" }, { job_id: "0", nonce }, [ "worker", 0, nonce ], { login: "xel:wallet.worker" });

minerTest("XELIS jobs keep the 112-byte blob and nonce offset", (miner) => {
  miner.getSetJob()({
    algo: "xelishashv3", blob: "00".repeat(112), target: "ff".repeat(32), job_id: "job", difficulty: 1,
  });
  const job = sentJob(miner, "job");
  assert.equal(job.blob_hex?.length, 224);
  assertFields(job, { noncebytes: 8, nonceoffset: 40 });
});
