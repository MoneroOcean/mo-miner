"use strict";

const { assert, test, pool, helper, mockPoolConfig, withConnectedPool, recordJobs, unexpectedPoolJob,
  submitResult, testSubmit } = require("./support");
const { assertFields } = require("../common/logic-win-contracts");
const { poolTest, poolCases, assertJob, assertSessionNonce } = require("../common/logic-win-pool");
// Captured before withMockPool stubs it, so a test can end a donation window through the real failover path.
const realSwitchPool = pool.switch_pool;
const testGlobal = globalThis;

const zanoAddress = "aZx" + "1".repeat(94);
const zanoPool = (overrides = {}) => ({
  pool: { protocol: "ethproxy", login: zanoAddress, ...overrides }, opt: { job: { algo: "progpowz" }},
});
const header = "76dac0560240227a80590dfad239da2e9efd0117fa7f54c5b22de71be3a35d2d";
const zanoWork = (headerHash) => [ "0x" + headerHash, "0x" + "00".repeat(32),
  "0x00000000894ab5e93a7ad9f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6", "0x00000000003c6478" ];

// ProgPoW uses the session nonce in little-endian order after the header hash.
function assertProgPowJob(job, fields) {
  assertJob(job, { ...fields, nonceoffset: 32, nicehash_mask: "0000000000000000" });
  assertSessionNonce(job.nonce);
  assert.equal(job.blob, fields.header_hash + Buffer.from(job.nonce, "hex").reverse().toString("hex"));
}

poolTest("ethProxy logs in, asks for work and builds ProgPowZ jobs from replies and pushes with any id",
  zanoPool({ pass: "d=500000000", worker: "rig" }), ({ send, writes, poolConfig, jobs }) => {
    assert.deepEqual(writes[0], { id: 72, jsonrpc: "2.0", method: "eth_submitLogin",
      params: [ zanoAddress, "d=500000000" ], worker: "rig" });
    send({ jsonrpc: "2.0", result: true, id: 72 });
    assert.equal(poolConfig.logged_in, true);
    assert.deepEqual(writes[1], { id: 100, jsonrpc: "2.0", method: "eth_getWork", params: []});
    send({ jsonrpc: "2.0", id: 100, result: zanoWork(header) });
    assert.equal(jobs.length, 1);
    const job = jobs[0];
    assertProgPowJob(job, {
      algo: "progpowz", job_id: header, header_hash: header, height: 3957880, noncebytes: 8,
      target: "00000000894ab5e93a7ad9f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6",
    });
    // K1Pool pushes new work without an id, LuckyPool with id 5.
    send({ jsonrpc: "2.0", result: zanoWork("11".repeat(32)) }, { jsonrpc: "2.0", id: 5, result: zanoWork("22".repeat(32)) });
    assert.deepEqual(jobs.map(({ job_id }) => job_id), [ header, "11".repeat(32), "22".repeat(32) ]);
    assert.ok(jobs.every(({ nonce }) => nonce === job.nonce));
    poolConfig.pending_cortex_submit_ids = new Set([ 73, 74 ]);
    send({ jsonrpc: "2.0", id: 73, result: true }, { jsonrpc: "2.0", id: 74, result: false });
    assertFields(poolConfig, { good_shares: 1, bad_shares: 1 });
  });

test("ethProxy connections start at different random nonces", async () => {
  const nonces = [];
  for (let i = 0; i < 2; ++i) {
    await withConnectedPool(zanoPool(), ({ send, jobs }) => {
      send({ id: 72, result: true }, { id: 100, result: zanoWork(header) });
      nonces.push(jobs[0]?.nonce);
    });
  }
  assert.equal(nonces.length, 2);
  nonces.forEach(assertSessionNonce);
  assert.notEqual(nonces[0], nonces[1]);
});

test("ethProxy submits nonce, header hash and mix hash and counts the replies", async () => {
  const value = { nonce: "0001a2b3c4d5e6f7", mix_hash: "4ad5f5e8".repeat(8) };
  const miner = await testSubmit(
    { job_id: header, submit_mode: "ethproxy", header_hash: header }, value, { worker: "rig" });
  const poolConfig = miner.global.opt.pools[0];
  assert.deepEqual(miner.poolWrites[0]?.json, {
    jsonrpc: "2.0", id: 73, method: "eth_submitWork",
    params: [ "0x0001a2b3c4d5e6f7", "0x" + header, "0x" + "4ad5f5e8".repeat(8) ], worker: "rig",
  });
  assert.deepEqual([ ...poolConfig.pending_cortex_submit_ids ], [ 73 ]);
  submitResult(miner, { job_id: header, ...value, mix_hash: undefined });
  assert.equal(miner.poolWrites.length, 1);
});

test("Keccak-256 matches the reference digests around the 136-byte rate", () => {
  const { keccak256 } = require("../../helper/hash");
  for (const [ input, expected ] of [
    [ Buffer.alloc(0), "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470" ],
    [ Buffer.from("abc"), "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45" ],
    [ Buffer.alloc(135), "29e3704feeca7fb9ba229f0fa04d9b36449cf3ad6e1d85d9cfff3a10df9abc3e" ],
    [ Buffer.alloc(136), "3a5912a7c5faa06ee4fe906253e339467a9ce87d533c65be3c15cb231cdb25f9" ],
  ]) { assert.equal(keccak256(input), expected); }
});

// From the Epic stratum documentation; the pool sends the header without its nonce.
const prePow = "00010000000000003c4d0171369781424b39c81eb39de10cdf4a7cc27bbc6769203c7c9bc02cc6a1dfc6000000005b50f82100000000" +
  "00395f123c6856055aab2369fe325c3d709b129dee5c96f2db60cdbc0dc123a80cb0b89e883ae2614f8dbd169888a95c0513b1ac7e069de82e5d47" +
  "9cf838281f7838b4bf75ea7c9222a1ad7406a4cab29af4e018c402f70dc8e9ef3d085169391c78741c656ec0f11f62d41b463c82737970afaa431c" +
  "5cabb9b759cdfa52d761ac451276084366d1ba9efff2db9ed07eec1bcd8da352b32227f452dfa987ad249f689d9780000000000000b9e000000000" +
  "00009954";
const prePowHash = "9e668b0ca937de195c94a5532da5ea87bb9acefd27c422d670f7f59aa87b94e7";
const epicJob = (height, jobId, progpow, pre = prePow, algorithm = "progpow") => ({
  algorithm, height, job_id: jobId, pre_pow: pre,
  difficulty: [[ "cuckoo", 10000 ], [ "randomx", 40000 ], [ "progpow", progpow ]], block_difficulty: [], epochs: [],
});
const EPIC_LOGIN_OK = { id: 1, jsonrpc: "2.0", method: "login", result: "ok", error: null };

const epicPool = { protocol: "epic", login: "sharetest.rig1" };
const epicLogin = { ...epicPool, pass: "x" };
const progpowOptions = () => ({ job: { algo: "progpow" }});
const epicNotify = (params) => ({ id: "Stratum", jsonrpc: "2.0", method: "job", params });
const template = (result) => ({ id: 4, jsonrpc: "2.0", method: "getjobtemplate", result, error: null });

poolTest("Epic logs in, asks for a template and decodes replies and pushes that carry a method",
  { pool: epicLogin, opt: progpowOptions() }, ({ send, writes, poolConfig, jobs }) => {
    assert.equal(writes[0]?.method, "login");
    const login = writes[0]?.params;
    assert.equal(typeof login.agent, "string");
    assert.deepEqual(login, { login: "sharetest.rig1", pass: "x", agent: login.agent });
    send(EPIC_LOGIN_OK);
    assert.equal(poolConfig.logged_in, true);
    assert.deepEqual(writes[1], { jsonrpc: "2.0", id: 4, method: "getjobtemplate", params: { algorithm: "progpow" }});
    send(template(epicJob(3852820, 4, 75000000)));
    assertProgPowJob(jobs[0], {
      algo: "progpow", job_id: "4", height: 3852820, header_hash: prePowHash,
      target: "000000394427b08175efa9a9eb59b9123e2969bf19bf272b20787ed022fbe6cf",
    });
    send(epicNotify(epicJob(3852821, 5, 75000000)));
    assert.deepEqual(jobs.map(({ job_id, height }) => [ job_id, height ]), [[ "4", 3852820 ], [ "5", 3852821 ]]);
    // A node without a block template sends height 0 or zero difficulties: keep the current job.
    send(epicNotify(epicJob(0, 6, 75000000)), epicNotify(epicJob(3852822, 7, 0)));
    assert.equal(jobs.length, 2);
    // Share replies keep the request's method.
    poolConfig["pending_submit_count"] = 3;
    send({ id: 3, jsonrpc: "2.0", method: "submit", result: "ok", error: null },
      { id: 3, jsonrpc: "2.0", method: "submit", result: null, error: { code: -32501, message: "no" }},
      { id: 3, jsonrpc: "2.0", method: "submit", result: null, error: { code: -32503, message: "no" }});
    assertFields(poolConfig, { good_shares: 1, bad_shares: 2, pending_submit_count: 0 });
  });

test("Epic pauses and logs each off-turn wait once, also on the return from a donation window", async (t) => {
  const jobs = [], messages = [], logs = [];
  t.mock.method(helper, "messageWorkers", (message) => { messages.push(message); return []; });
  t.mock.method(helper, "log", (message) => { logs.push(String(message)); });
  const waits = () => logs.filter((message) => message.includes("Waiting for the progpow turn"));
  const setJob = recordJobs(jobs);
  await withConnectedPool({
    pool: epicLogin,
    opt: { ...progpowOptions(), pool_ids: { active: 0, primary: 0, donate: 1 }},
    pool_time: { connect_throttle: 0 }, onJob: setJob,
  }, async ({ socket, send, poolConfig, switched }) => {
    const opt = testGlobal.opt;
    opt.pools.push(mockPoolConfig());
    const notify = (height, jobId, algorithm) => send(epicNotify(epicJob(height, jobId, 75000000, prePow, algorithm)));
    send(EPIC_LOGIN_OK, template(epicJob(3854018, 0, 75000000, prePow, "randomx")));
    notify(3854018, 1, "randomx");
    assert.equal(jobs.length, 0);
    assert.equal(poolConfig.job_state.epic_off_turn, "randomx");
    assert.deepEqual(messages, [{ type: "pause" }]);
    assert.deepEqual(waits(), [ "Waiting for the progpow turn (the current block is randomx)" ]);
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(switched() || socket.destroyed === true, false);
    notify(3854019, 0);
    assert.equal(jobs.length, 1);
    assert.equal(poolConfig.job_state.epic_off_turn, undefined);
    notify(3854020, 0, "randomx");
    notify(3854020, 1, "cuckoo");
    assert.equal(jobs.length, 1);
    assert.equal(poolConfig.last_job, null);
    assert.deepEqual(messages, [{ type: "pause" }, { type: "pause" }]);
    assert.equal(waits().length, 2);
    notify(3854021, 0);
    assert.equal(poolConfig.last_job?.height, 3854021);
    opt.pool_ids.active = 1;
    notify(3854022, 0, "cuckoo");
    assert.equal(messages.length, 2);
    assert.equal(waits().length, 2);
    realSwitchPool(1, setJob);
    assert.equal(opt.pool_ids.active, 0);
    assert.equal(messages.length, 3);
    assert.deepEqual(waits().slice(2), [ "Waiting for the progpow turn (the current block is cuckoo)" ]);
    notify(3854023, 0);
    assert.deepEqual(jobs.map(({ height }) => height), [ 3854019, 3854021, 3854023 ]);
  });
});

const rejectEpic = () => ({ pool: epicPool, opt: progpowOptions(), onJob: unexpectedPoolJob });
poolCases("Epic rejects malformed templates", rejectEpic, [
  epicJob(3852820, 4, 75000000, "0".repeat(2050)), epicJob(3852820, 4, 75000000, "zz"),
  { ...epicJob(3852820, 4, 75000000), difficulty: "75000000" }, epicJob(2 ** 53, 4, 75000000),
], ({ socket, send, switched }, params, index) => {
  send(EPIC_LOGIN_OK, epicNotify(params));
  assert.ok(socket.destroyed || switched(), "template " + index);
});

test("Epic submits height, job id, a numeric nonce and the mix bytes", async () => {
  const mix = "faeb1be51075b03a4ff44b335067951ead07a3b078539ace76fd56fc410557a3";
  const miner = await testSubmit(
    { job_id: "5", submit_mode: "epic", height: 3852821, header_hash: prePowHash },
    { nonce: "000fedcba9876543", mix_hash: mix },
  );
  assert.deepEqual(miner.poolWrites[0]?.json, { jsonrpc: "2.0", id: 3, method: "submit", params: {
    height: 3852821, job_id: 5, nonce: 0xfedcba9876543, pow: { ProgPow: [ ...Buffer.from(mix, "hex") ]}}});
  // A nonce that a JSON number cannot carry exactly is never sent.
  submitResult(miner, { job_id: "5", nonce: "0020000000000001", mix_hash: mix });
  assert.equal(miner.poolWrites.length, 1);
});
