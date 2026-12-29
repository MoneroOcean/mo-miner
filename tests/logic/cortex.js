"use strict";

const { assert, test, withConnectedPool, captureErrorLogs, unexpectedPoolJob, submitResult } = require("./support");
const { minerTest } = require("../common/logic-win-miner");
const { poolTest, poolErrorTest, assertJob, assertSessionNonce } = require("../common/logic-win-pool");
const { assertFields } = require("../common/logic-win-contracts");

const HEADER = "ab".repeat(32);
const EDGES = "00000001".repeat(42);
const cortexWork = (id, headerByte, heightHex) => ({
  jsonrpc: "2.0", id, result: [ "0x" + headerByte.repeat(32), "0x" + "00".repeat(32), "0x" + "ff".repeat(32), heightHex ],
});

poolTest("Cortex RPC builds c30 jobs from ctxc_getWork", {
  pool: { protocol: "cortex", login: "0xwallet", worker: "rig" }, opt: { job: { algo: "c30" }},
}, ({ send, writes, jobs }) => {
  assert.equal(writes.length, 1);
  assert.equal(writes[0]?.method, "ctxc_submitLogin");
  assert.deepEqual(writes[0]?.params, [ "0xwallet" ]);
  send({ jsonrpc: "2.0", id: "72", result: true });
  assert.equal(writes[1]?.method, "ctxc_getWork");
  send({ jsonrpc: "2.0", id: 72, result: true });
  assert.equal(writes.length, 2);
  send(cortexWork("100", "ab", "0x1234"));
  const { nonce } = assertJob(jobs[0], {
    algo: "c30", blob: HEADER, target: "ff".repeat(32), proofsize: 42, height: 0x1234,
  });
  assertSessionNonce(nonce);
  assert.equal(jobs.length, 1);
  send(cortexWork(100, "cd", "0x1235"));
  assert.equal(jobs.length, 1);
  send(cortexWork(0, "ef", "0x1236"));
  assert.equal(jobs.length, 2);
  assert.equal(jobs[1]?.nonce, nonce);
});

poolTest("Cortex keeps its RPC handshake when subscribe mode is disabled", {
  pool: { protocol: "cortex", use_subscribe: false, login: "cortex-wallet" }, onJob: unexpectedPoolJob,
}, ({ send, writes, poolConfig }) => {
  assertFields(writes[0], { method: "ctxc_submitLogin", id: 72 });
  assert.equal(poolConfig.pending_cortex_login, true);
  send({ id: 72, result: true });
  assertFields(writes[1], { method: "ctxc_getWork", id: 100 });
});

poolErrorTest("Cortex getWork errors and malformed replies clear pending work and redact logs", {
  pool: { protocol: "cortex", login: "cortex-wallet", pass: "cortex-secret" },
}, ({ send, poolConfig, jobs }) => {
  send({ id: 72, result: true });
  assert.equal(poolConfig.pending_cortex_work, true);
  const error = { message: "cortex-wallet rejected cortex-secret" };
  const result = [ "0x" + HEADER, "0x" + "00".repeat(32), "0x" + "ff".repeat(32), "1" ];
  for (const reply of [{ error, result }, { result: {}}]) {
    if (!reply.error) { poolConfig.pending_cortex_work = true; }
    send({ id: 100, ...reply });
    assert.equal(poolConfig.pending_cortex_work, false);
    assert.equal(jobs.length, 0);
  }
}, (logs) => {
  assert.equal(logs.length, 2);
  assert.ok(logs.every((message) => message.includes("Cortex getWork failed")));
  assert.ok(logs.every((message) => !message.includes("cortex-wallet") && !message.includes("cortex-secret")));
  assert.ok(logs.some((message) => message.includes("<redacted>")));
  assert.ok(logs.some((message) => message.includes("Invalid work response")));
});

test("Cortex invalid login results report failure and clear login pending state", async () => {
  const logs = await captureErrorLogs(async () => {
    for (const response of [{ id: 72, error: null }, { id: 72, result: null }, { id: 72, result: false }]) {
      await withConnectedPool({ pool: { protocol: "cortex" }, onJob: unexpectedPoolJob }, ({ send, poolConfig }) => {
        send(response);
        assertFields(poolConfig, { logged_in: false, pending_cortex_login: false }, JSON.stringify(response));
      });
    }
  });
  assert.equal(logs.length, 3);
  assert.ok(logs.every((message) => message.includes("Login to the pool failed")));
});

function cortexSubmitTest(name, check) {
  minerTest(name, (miner, opt) => {
    const config = opt.pools[0];
    config.last_job = { job_id: "job", job_token: "token", submit_mode: "cortex", header_hash: "0x" + HEADER };
    const submit = (fields) => submitResult(miner, { nonce: "0000000000000002", edges: EDGES, ...fields });
    check(config, submit, miner.poolWrites);
  });
}

cortexSubmitTest("Cortex submit relays nonce, seal hash, and 42 proof edges", (poolConfig, submit, writes) => {
  poolConfig.worker = "rig";
  submit();
  assert.deepEqual(writes[0]?.json, {
    jsonrpc: "2.0", id: 73, method: "ctxc_submitWork",
    params: [ "0x0000000000000002", "0x" + HEADER, "0x" + EDGES ], worker: "rig",
  });
  assert.deepEqual([ ...poolConfig.pending_cortex_submit_ids ], [ 73 ]);
  submit({ nonce: "0000000000000003" });
  assert.equal(writes[1]?.json.id, 74);
  assert.deepEqual([ ...poolConfig.pending_cortex_submit_ids ], [ 73, 74 ]);
});

cortexSubmitTest("Cortex submit rejects a proof without exactly 42 edges", (_poolConfig, submit, writes) => {
  submit({ edges: "00000001".repeat(41) });
  assert.equal(writes.length, 0);
});

cortexSubmitTest("Cortex submit IDs respect the pending limit and skip the reserved work ID",
  (poolConfig, submit, writes) => {
    poolConfig.pending_cortex_submit_ids = new Set(Array.from({ length: 4096 }, (_, index) => index));
    submit();
    assert.equal(writes.length, 0);
    poolConfig.pending_cortex_submit_ids.clear();

    for (let i = 0; i < 28; ++i) { submit(); }
    assert.equal(writes[26]?.json.id, 99);
    assert.equal(writes[27]?.json.id, 101);
    assert.ok(writes.every(({ json }) => json.id !== 100));
  });
