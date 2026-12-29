"use strict";

const { assert, test, pool, loadMinerWithStubs, withConnectedPool, unexpectedPoolJob, submitResult, testSubmit } =
  require("./support");
const { assertFields, assertRows } = require("../common/host-test");
const { poolTest, poolCases, assertJob } = require("../common/logic-win-pool");
const { minerTest, reportProgress } = require("../common/logic-win-miner");

const beamPool = (login) => ({ pool: { login, protocol: "beam" }, opt: { job: { algo: "beamhash3" }}});
const loginOk = { id: "login", method: "result", code: 0 };
const noJob = { ...beamPool("beamwallet.worker"), onJob: unexpectedPoolJob };
const beamWork = (job_id, fields) => ({
  algo: "beamhash3", header_hash: "22".repeat(32), difficulty: 1, job_id, ...fields,
});

poolTest("BeamHash III share statuses use the common accepted/rejected accounting",
  { ...beamPool("beam-wallet"), onJob: unexpectedPoolJob }, ({ send, poolConfig }) => {
    send(loginOk);
    for (const id of [ 1, 2, "login" ]) { pool.pool_write(0, { id, method: "solution" }); }
    send({ id: 1, method: "result", code: 1 }, { id: 2, method: "result", code: 2, description: "rejected" });
    assertFields(poolConfig, { good_shares: 1, bad_shares: 1 });
    send(loginOk);
    assert.equal(poolConfig.pending_beam_submit_ids?.get("login"), 1);
    send({ id: "login", method: "result", code: 1 });
    assertFields(poolConfig, { good_shares: 2, bad_shares: 1 });
    pool.pool_write(0, { id: "login", method: "solution" });
    const collision = { id: "login", method: "result", code: 2 };
    send(collision, collision);
    assertFields(poolConfig, { good_shares: 2, bad_shares: 2 });
    assert.equal(poolConfig.logged_in, true);
    assert.equal(poolConfig.pending_beam_submit_ids?.size, 0);
  });

poolTest("BeamHash III pools build jobs from login nonceprefix and job push",
  beamPool("beamwallet.worker"), ({ send, writes, poolConfig, jobs }) => {
    const input = "22".repeat(32);
    assert.deepEqual(writes[0], { jsonrpc: "2.0", id: "login", method: "login", api_key: "beamwallet.worker" });
    send({ ...loginOk, nonceprefix: "a1b2", forkheight: 321 }, { id: "17", method: "job", input, difficulty: 881445 });
    assert.equal(poolConfig.job_state.beam_nonceprefix, "a1b2");
    const job = assertJob(jobs[0], { algo: "beamhash3", job_id: "17", header_hash: input, difficulty: 881445 });
    assert.equal(job.target?.slice(-8), "000d7325");
  });

for (const [ name, prefixes, accepted ] of [
  [ "rejects malformed login nonceprefix values", [ "a", "gg", "00112233445566" ], false ],
  [ "accepts an omitted zero-byte login nonceprefix", [ undefined ], true ],
]) {
  poolCases("BeamHash III " + name, noJob, prefixes, ({ send, poolConfig }, nonceprefix) => {
    send({ ...loginOk, nonceprefix });
    assert.equal(poolConfig.logged_in, accepted, String(nonceprefix));
    assert.equal(poolConfig.job_state.beam_nonceprefix, undefined, String(nonceprefix));
  });
}

poolTest("BeamHash III clears the login nonce prefix when a socket reconnects", noJob,
  ({ socket, send, poolConfig }) => {
    send({ ...loginOk, nonceprefix: "a1b2" });
    assert.equal(poolConfig.job_state.beam_nonceprefix, "a1b2");
    socket.emit("error", new Error("reconnect"));
    assert.equal(poolConfig.job_state.beam_nonceprefix, undefined);
  });

minerTest("BeamHash III job construction rejects malformed prefixes", (miner, opt) => {
  opt.pools[0].job_state.beam_nonceprefix = "00112233445566";
  const job = beamWork("job", { header_hash: "00".repeat(32) });
  assert.throws(() => miner.getSetJob()(job), /Invalid Beam nonce prefix/);
});

minerTest("BeamHash III resumes valid saved counters and preserves its nonzero seed", (miner) => {
  const setJob = miner.getSetJob();
  for (const xn of [ "", "a1b2", "001122334455" ]) {
    const fields = beamWork("resume", { xn });
    assert.equal(setJob(fields).nonce, (xn + "01").padEnd(16, "0"));
    const nonce = (xn + "02").padEnd(16, "0");
    assert.equal(setJob({ ...fields, nonce }).nonce, nonce);
  }
  assert.equal(setJob(beamWork("numeric", { xn: "00", nonce: 0x123 })).nonce, 0x123);
});

minerTest("BeamHash III rejects invalid saved counters before dispatch", (miner) => {
  for (const [ xn, nonce ] of [
    [ "", 0 ], [ "", "0000000000000000" ], [ "a1b2", "a1b3000000000001" ],
    [ "", "10000000000000000" ], [ "", "xyz" ], [ "", Number.MAX_SAFE_INTEGER + 1 ],
  ]) {
    const work = beamWork("invalid-resume", { xn, nonce });
    assert.throws(() => miner.getSetJob()(work), /Invalid .*nonce/, JSON.stringify([ xn, nonce ]));
  }
  assert.deepEqual(miner.sentMessages, []);
});

test("BeamHash III snapshots each accepted prefix and resumes only current-job progress", async () => {
  for (const prefix of [ "a1b2", "" ]) {
    const miner = await loadMinerWithStubs();
    const setJob = miner.getSetJob();
    await withConnectedPool({
      pool: { protocol: "beam" }, opt: { job: { algo: "beamhash3" }}, miner,
      onJob: (job) => {
        assert.equal(job.xn, miner.global.opt.pools[0].job_state.beam_nonceprefix ?? "");
        return setJob(job);
      },
    }, ({ socket, send, poolConfig }) => {
      send({ ...loginOk, nonceprefix: prefix },
        { id: "same", method: "job", input: "22".repeat(32), difficulty: 1 });
      const previous = poolConfig.last_job;
      assert.ok(previous);
      const token = previous["job_token"];
      const saved = (prefix + "02").padEnd(16, "0");
      miner.global.opt.pool_ids.active = 1;
      const progress = (nonce, job_token = token) =>
        reportProgress(miner, { pool_id: 0, job_id: "same", job_token }, nonce);
      progress("0000000000000000");
      assert.equal(previous.nonce, undefined);
      progress(saved);
      progress(prefix ? "ff00000000000000" : "0000000000000000");
      assert.equal(previous.nonce, saved);
      send({ ...loginOk, nonceprefix: "ccdd" });
      assert.equal(poolConfig.job_state.beam_nonceprefix, "ccdd");
      assert.equal(previous.xn, prefix);
      miner.global.opt.pool_ids.active = 0;
      const resumed = setJob(previous);
      assert.equal(resumed.nonce, saved);
      assert.equal(resumed.nicehash_mask, "ff".repeat(prefix.length / 2).padEnd(16, "0"));

      send({ id: "same", method: "job", input: "33".repeat(32), difficulty: 1 });
      const next = poolConfig.last_job;
      assert.ok(next && next !== previous);
      assert.equal(next.xn, "ccdd");
      assert.equal(miner.sentMessages.at(-1)?.job?.nonce, "ccdd010000000000");
      miner.global.opt.pool_ids.active = 1;
      progress("ccdd020000000000", resumed.job_token);
      assert.equal(next.nonce, undefined);
      progress("ccdd020000000000", next["job_token"]);
      assert.equal(next.nonce, "ccdd020000000000");
      socket.emit("error", new Error("reconnect"));
      assert.equal(poolConfig.last_job, null);
      assert.equal(poolConfig.job_state.beam_nonceprefix, undefined);
      progress("ccdd030000000000", next["job_token"]);
      assert.equal(poolConfig.last_job, null);
    });
  }
});

test("BeamHash III submit uses solution message with raw nonce byte order", async () => {
  const solution = "ab".repeat(104);
  const miner = await testSubmit(
    { job_id: "beam-job", submit_mode: "beam" },
    { nonce: "a1b2000000000007", solution },
    { login: "beamwallet.worker" },
  );
  assert.equal(miner.poolWrites.length, 1);
  assert.deepEqual(miner.poolWrites[0]?.json, {
    jsonrpc: "2.0", id: "beam-job", method: "solution", nonce: "070000000000b2a1", output: solution,
  });
});

minerTest("BeamHash III rejects malformed worker result fields", (miner, opt) => {
  opt.pools[0].last_job = { job_id: "beam-job", job_token: "token", submit_mode: "beam" };
  assertRows([
    { nonce: "a1b20000000007", solution: "ab".repeat(104) },
    { nonce: 7, solution: "ab".repeat(104) },
    { nonce: "a1b2000000000007", solution: "ab".repeat(103) },
  ], (value) => assert.doesNotThrow(() => submitResult(miner, { job_id: "beam-job", ...value })));
  assert.equal(miner.poolWrites.length, 0);
});
