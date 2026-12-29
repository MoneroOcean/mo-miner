"use strict";

const {
  assert, describe, test, helper, loadMinerWithStubs, withConnectedPool, unexpectedPoolJob, submitResult,
} = require("./support");
const { assertFields, testRows } = require("../common/host-test");
const { loadBench, sentJob } = require("../common/logic-win-miner");
const {
  poolTest, poolCases, minerPoolTest, assertJob, assertStratumSubmit, stratumSubmitTest,
  loginResult, authorizeOk, noConnectOrJob,
} = require("../common/logic-win-pool");

describe("Iron Fish jobs, handshake, and submission", () => {
  const pool = { pool: { login: "ironfishwallet.worker", protocol: "ironfish" }, opt: { job: { algo: "fishhash" }}};
  const header = "11".repeat(180), target = "0f".repeat(32);
  const notify = { method: "mining.notify", body: { miningRequestId: 17, header }};
  const subscribed = { method: "mining.subscribed", body: { xn: "a1b2" }};
  const sendWork = (send) => send(subscribed, { method: "mining.set_target", body: { target }}, notify);

  poolTest("Iron Fish pools build FishHash v3 jobs from object stratum notify", pool,
    ({ send, writes, poolConfig, jobs }) => {
      assert.equal(writes[0]?.method, "mining.subscribe");
      assert.equal(writes[0]?.body.version, 3);
      sendWork(send);
      assertFields(poolConfig.job_state, { ironfish_xn: "a1b2", ironfish_target: target });
      assertJob(jobs[0], { algo: "fishhash", job_id: 17, blob: header, target, noncebytes: 8, nonceoffset: 172 });
    });

  poolTest("Iron Fish keeps its object handshake when login mode is disabled",
    { pool: { protocol: "ironfish", use_subscribe: false }, onJob: unexpectedPoolJob },
    ({ writes }) => assertFields(writes[0], { method: "mining.subscribe", id: 1 }));

  // An early notification stays queued only until the first subscription response.
  function checkQueued(reply, accepted) {
    return withConnectedPool(pool, ({ send, poolConfig, jobs }) => {
      const label = JSON.stringify(reply);
      send(notify);
      assert.equal(jobs.length, 0, label);
      assert.ok(poolConfig.job_state.pending_job, label);
      send(reply);
      assert.equal(poolConfig.logged_in, accepted, label);
      assert.equal(poolConfig.job_state.pending_job, undefined, label);
      assert.equal(jobs.length, accepted ? 1 : 0, label);
      if (accepted) {
        assertJob(jobs[0], { job_id: 17, algo: "fishhash" });
        send(subscribed);
        assert.equal(jobs.length, 1);
      }
    });
  }

  test("Iron Fish queues a pre-subscription notify and dispatches it once", () => checkQueued(subscribed, true));

  testRows("Iron Fish clears a queued notify on subscription failure", [
    { id: 0, error: { id: 1, message: "subscription failed" }},
    { id: 1, error: "subscription failed" },
    { method: "mining.subscribed", error: "subscription failed" },
    { error: "subscription failed" },
  ], async (failure) => { await checkQueued(failure, false); });

  minerPoolTest("Iron Fish set_job applies xn at the FishHash v3 randomness offset", pool, ({ send, jobs }) => {
    sendWork(send);
    const job = assertJob(jobs[0], { nonceoffset: 172 });
    assert.equal(String(job.nonce).slice(0, 4), "a1b2");
    assert.equal(String(job.blob_hex).slice(0, 64), header.slice(0, 64));
    assert.equal(String(job.blob_hex).slice(344), header.slice(344));
  });

  testRows("FishHash benchmark jobs use v3 and legacy header nonce offsets", () => [
    [[], 172, 360 ],
    [[ "--job", JSON.stringify({ blob_hex: "00".repeat(40) }) ], 32, 80 ],
  ], async ([ extraArgs, offset, len ]) => {
    const miner = await loadBench("fishhash", extraArgs, { algoParams: { fishhash: "gpu1*[intensity=1]" }});
    const job = sentJob(miner, "bench");
    assertFields(job, { noncebytes: 8, nonceoffset: offset });
    assert.equal(job.blob_hex?.length, len);
  });

  testRows("Iron Fish submit preserves pool ID and emits the v3 body", [ 17, "17" ], async (job_id) => {
    const miner = await loadMinerWithStubs();
    const job = { job_id, job_token: "token", submit_mode: "ironfish" };
    miner.global.opt.pools[0].last_job = job;
    const nonce = "0000000000000005";
    const value = { pool_id: "0", worker_id: "internal-worker", job_id: "17", job_token: "token", nonce, hash: "00".repeat(32) };
    miner.messageHandler({ thread_id: 0, type: "result", value });
    assert.equal(miner.poolWrites.length, 1);
    assertFields(miner.poolWrites[0]?.json, {
      id: 2, method: "mining.submit", body: { miningRequestId: job_id, randomness: nonce },
    });
    assert.equal(value.nonce, nonce);
    assert.equal(miner.global.opt.pools[0].last_job, job);
  });

  poolCases("Iron Fish pools reject malformed 180-byte notify headers", { ...pool, onJob: unexpectedPoolJob },
    [ undefined, "00".repeat(179), "gg".repeat(180) ], ({ send, poolConfig }, header) => {
      send({ method: "mining.notify", body: { miningRequestId: 17, header }});
      assert.equal(poolConfig.last_job, null, String(header));
    });
});

const kaspaLogin = [ loginResult([ null, "56e0" ]), authorizeOk ];
const setDifficulty = (difficulty) => ({ id: null, method: "mining.set_difficulty", params: [ difficulty ]});

describe("Kaspa-family exact jobs, targets, and submission", () => {
  const login = "kaspa:qzwallet.mom";
  const pool = { pool: { login, protocol: "kaspa" }, opt: { job: { algo: "karlsenhashv2" }}};
  const noJob = { ...pool, ...noConnectOrJob };

  poolTest("Kaspa-family pools build 80-byte jobs from exact 64-bit notify words", pool,
    ({ socket, writes, poolConfig, jobs }) => {
      assert.equal(writes[0]?.method, "mining.subscribe");
      socket.emit("data", Buffer.from(
        '{"jsonrpc":"2.0","id":1,"error":null,"result":[null,"56e0"]}\n' +
        '{"jsonrpc":"2.0","id":2,"error":null,"result":true}\n' +
        '{"id":null,"method":"mining.set_difficulty","params":[4.25]}\n' +
        '{"id":null,"meta":{"params":["wrong",[9,9,9,9],9]},' +
        '"method":"mining.notify","params":["7\\"a",[' +
          "18446744073709551615,9223372036854775808,72623859790382856,4909777105915057546" +
          "],1781909733171]}\n"
      ));
      assertFields(poolConfig.job_state, { extra_nonce: "56e0", kaspa_difficulty: 4.25 });
      assertJob(jobs[0], {
        algo: "karlsenhashv2", job_id: '7"a', nonce: "56e0000000000000", nicehash_mask: "ffff000000000000",
        nonceoffset: 72, blob: "ffffffffffffffff000000000000008008070605040302018a9569c44308234433bf18e29e010000" +
          "00".repeat(32) + "0000000000000000",
      });
    });

  test("Kaspa-family jobs preserve exact words with a safe numeric job ID", async () => {
    const jobId = 73;
    const words = [ (1n << 64n) - 1n, 1n << 63n, (1n << 56n) + 0x07060504030201n, (0x12n << 56n) | (0x34n << 48n) | 0x5678n ];
    const timestamp = (1n << 53n) + 0x1234n;
    const littleEndian = (value) => { const bytes = Buffer.alloc(8); bytes.writeBigUInt64LE(value); return bytes.toString("hex"); };
    const notify = `{"id":null,"method":"mining.notify","params":[${jobId},[${words.join(",")}],${timestamp}]}\n`;
    await withConnectedPool(pool, ({ socket, send, poolConfig, jobs }) => {
      send(...kaspaLogin);
      socket.emit("data", Buffer.from(notify));
      const job = assertJob(jobs[0], { job_id: jobId, algo: "karlsenhashv2" });
      assert.equal(typeof job.job_id, "number");
      assert.equal(job.blob?.slice(0, 64), words.map(littleEndian).join(""));
      assert.equal(job.blob?.slice(64, 80), littleEndian(timestamp));
      assert.equal(job.blob?.slice(96, 160), "00".repeat(32));
      assert.equal(poolConfig.job_state.extra_nonce, "56e0");
    });
  });

  for (const [ label, raw ] of [
    [ "decimal words outside uint64", '{"id":null,"method":"mining.notify","params":["7a",[18446744073709551616,1,2,3],4]}\n' ],
    [ "timestamps outside uint64", '{"id":null,"method":"mining.notify","params":["7a",[1,2,3,4],18446744073709551616]}\n' ],
  ]) {
    poolTest(`Kaspa-family jobs reject ${label}`, noJob, ({ socket }) => {
      socket.emit("data", Buffer.from(raw));
      assert.equal(socket.destroyed, true);
    });
  }

  poolTest("Kaspa-family exact target conversion handles huge finite difficulty", noJob, ({ socket, poolConfig }) => {
    socket.emit("data", Buffer.from('{"id":null,"method":"mining.set_difficulty","params":[1e300]}\n'));
    assert.equal(poolConfig.job_state["kaspa_target"], "0".repeat(64));
    assert.equal(socket.destroyed, undefined);
  });

  test("Kaspa and HooHash targets preserve fractional difficulty exactly", async () => {
    const base = (1n << 224n) - 1n;
    const targetHex = (value) => value.toString(16).padStart(64, "0");
    for (const [ protocol, difficulty, expected ] of [
      [ "kaspa", 1, base ], [ "kaspa", 0.01, base * 100n ], [ "kaspa", 0.1, base * 10n ],
      [ "kaspa", 0.5, base * 2n ], [ "kaspa", ".5", base * 2n ], [ "kaspa", "1.", base ],
      [ "kaspa", "1.e2", base / 100n ], [ "kaspa", 2.5, base * 2n / 5n ], [ "kaspa", 0.05, base * 20n ],
      [ "hoosat", 0.5, base * 2n ], [ "kaspa", 1e-100, (1n << 256n) - 1n ],
      [ "kaspa", "1.0000000000000000001", base * 10000000000000000000n / 10000000000000000001n ],
    ]) {
      const algo = protocol === "hoosat" ? "hoohash" : "karlsenhashv2";
      const label = JSON.stringify([ protocol, difficulty ]);
      await withConnectedPool({ pool: { protocol }, opt: { job: { algo }}, ...noConnectOrJob },
        ({ socket, send, poolConfig }) => {
          send(setDifficulty(difficulty));
          assert.equal(socket.destroyed, undefined, label);
          assert.equal(poolConfig.job_state.kaspa_target, targetHex(expected), label);
        });
    }
    assert.equal(helper.fullDiff2Target(1, base), targetHex(base));
    assert.equal(helper.fullDiff2Target(1), targetHex((1n << 256n) - 1n));
  });

  poolCases("Kaspa-family jobs reject malformed, oversized, and nonpositive difficulties", noJob,
    [ 0, -1, "bad-difficulty", "." + "0".repeat(1001) + "1", "1".repeat(4097) ], ({ socket, send }, difficulty) => {
      send(setDifficulty(difficulty));
      assert.equal(socket.destroyed, true, String(difficulty));
    });

  // Native nonces are big-endian, with the pool's extranonce in the high bytes.
  stratumSubmitTest("Kaspa-family submit uses mining.submit [wallet.worker, job_id, 0x+nonce]",
    { job_id: "7a", submit_mode: "kaspa" }, { nonce: "56e0000000abcdef" },
    [ login, "7a", "0x56e0000000abcdef" ], { login });
});

describe("Hoosat and HooHash protocol", () => {
  const login = "hoosat:qzwallet.mom", pool = { login, protocol: "hoosat" };
  const share = { nonce: "56e0000000abcdef", hash: "12".repeat(32) };
  const params = [ login, "7a", "0x56e0000000abcdef", "12".repeat(32) ];
  function sendWork({ send, writes }, difficulty) {
    assert.equal(writes[0]?.method, "mining.subscribe");
    send(...kaspaLogin, setDifficulty(difficulty),
      { id: null, method: "mining.notify", params: [ "7a", [ 1, 2, 3, 4 ], 1781909733171 ]});
  }

  poolTest("fixed Hoosat pools build Kaspa-shaped jobs for HooHash", { pool }, (ctx) => {
    sendWork(ctx, 4.25);
    assert.equal(ctx.poolConfig.job_state.kaspa_difficulty, 4.25);
    const job = assertJob(ctx.jobs[0], { submit_mode: "hoosat", algo: "hoohash", nonceoffset: 72 });
    assert.equal(job.blob?.length, 160);
  });

  minerPoolTest("HooHash completes subscribe, authorize, job, and submit",
    { pool, opt: { job: { algo: "hoohash" }}}, (ctx) => {
      const { writes, poolConfig, miner } = ctx;
      sendWork(ctx, 0.01);
      assert.equal(poolConfig.logged_in, true);
      assertFields(writes[1], { method: "mining.authorize", params: [ login, "x" ]});
      const job = assertJob(poolConfig.last_job, { algo: "hoohash", submit_mode: "hoosat" });
      assert.equal(job.target, poolConfig.job_state.kaspa_target);
      assert.equal(job.target, (((1n << 224n) - 1n) * 100n).toString(16).padStart(64, "0"));
      submitResult(miner, { job_id: "7a", job_token: job.job_token, ...share });
      assertStratumSubmit(miner, params);
    });

  stratumSubmitTest("Hoosat submit includes the exact verified HooHash",
    { job_id: "7a", submit_mode: "hoosat" }, share, params, { login });
});
