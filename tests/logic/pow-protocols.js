"use strict";

const crypto = require("node:crypto");
const zlib = require("node:zlib");
const {
  assert, describe, test, helper, mockPoolConfig, loadMinerWithStubs, withConnectedPool,
  unexpectedPoolJob, submitResult, testSubmit, completeMiningJob,
} = require("./support");
const { minerTest, sentJob, assertBenchCommand, workerError } = require("../common/logic-win-miner");
const { assertFields, assertRows, assertThrowsEach } = require("../common/host-test");
const {
  loginResult, subscribeOk, authorizeOk, shareTarget, jobPool, poolTest, poolErrors, poolErrorTest, assertPoolClosed,
  minerPoolTest, withMinerPool, poolCases, assertStratumSubmit, stratumSubmitTest, assertJob,
} = require("../common/logic-win-pool");

describe("Raven, Eth, and Conflux jobs and submissions", () => {
  const header = "00".repeat(32), template = header + "00000000000081ff";
  const kawpow = { algo: "kawpow", blob: header, difficulty: 1, job_id: "job" };
  const nonce = "ff81000000000000", mask = "ffff000000000000";
  for (const [ name, work, expected ] of [
    [ "KawPow pool jobs append the nonce field to a header hash",
      { ...kawpow, id: "worker", submit_mode: "raven" },
      { blob_hex: header + "0000000000000000", noncebytes: 8, nonceoffset: 32, worker_id: "worker" }],
    [ "KawPow stratum jobs can use pool login as worker id", { ...kawpow }, { worker_id: "user" }],
    [ "pool jobs preserve an explicit zero nonce",
      { algo: "cn/gpu", blob_hex: "00".repeat(43), difficulty: 1, job_id: "zero-nonce", nonce: 0 }, { nonce: 0 }],
    [ "KawPow pool jobs preserve provided nonce template",
      { ...kawpow, id: "worker", blob: template, header_hash: header, nonce, nicehash_mask: mask },
      { blob_hex: template, header_hash: header, nonce, nicehash_mask: mask }],
  ]) {
    minerTest(name, (miner) => {
      miner.getSetJob()(work);
      const job = sentJob(miner, "job");
      assertFields(job, expected);
      assert.equal(Object.hasOwn(job, "submit_mode"), false);
    });
  }

  minerTest("malformed pool jobs fail before worker replacement", (miner) => {
    const setJob = miner.getSetJob(), initialMessages = miner.sentMessages.length;
    const blob_hex = "00".repeat(43), cn = { algo: "cn/gpu", difficulty: 1 };
    assertThrowsEach(setJob, [
      [{ algo: "cn/gpu", blob: blob_hex, job_id: "missing-difficulty" }, /Invalid cn\/gpu job difficulty/ ],
      [{ ...cn, job_id: "missing-blob" }, /Invalid cn\/gpu job blob/ ],
      [{ ...cn, blob: "00".repeat(64 * 1024 + 1), job_id: "oversized-blob" }, /Invalid cn\/gpu job blob/ ],
      [{ algo: "beamhash3", difficulty: 1, header_hash: "00", job_id: "short-prework" }, /Invalid BeamHash III prework/ ],
      [{ ...cn, blob_hex, job_id: "numeric-mask", nicehash_mask: 1 }, /Invalid cn\/gpu nonce mask/ ],
      [{ algo: "cn/gpu", blob_hex, target: "0x00000000", job_id: "zero-target" }, /Invalid cn\/gpu target/ ],
      [{ ...kawpow, difficulty: 1e100, job_id: "oversized-difficulty" }, /Invalid kawpow target/ ],
    ]);
    assert.equal(miner.sentMessages.length, initialMessages);
  });

  const mix = "33".repeat(32), oldHeader = "11".repeat(32), currentHeader = "22".repeat(32);
  for (const [ name, job, result, expected, pool ] of [
    [ "KawPow submit uses the header hash carried by the worker result",
      { job_id: "old", submit_mode: "raven", header_hash: currentHeader },
      { nonce: "ff81000000000001", mix_hash: mix, header_hash: "0x" + oldHeader + "aa" },
      [ "user", "old", "0xff81000000000001", "0x" + oldHeader, "0x" + mix ]],
    [ "Etchash submit uses Eth mining.submit format", { job_id: "203d", submit_mode: "eth" },
      { nonce: "080c000000000001", mix_hash: mix, header_hash: "0X" + currentHeader + "bb" },
      [ "user", "203d", "0x080c000000000001", "0x" + currentHeader, "0x" + mix ]],
    [ "Octopus submit uses Conflux mining.submit format",
      { job_id: "job1", submit_mode: "conflux", header_hash: currentHeader },
      { nonce: "0000000000000001", header_hash: "0x" + currentHeader + "cc" },
      [ "cfx:wallet.rig", "job1", "0x0000000000000001", "0x" + currentHeader ], { login: "cfx:wallet.rig" }],
  ]) { stratumSubmitTest(name, job, result, expected, pool); }

  minerPoolTest("EVRProgPoW Raven completes login, target, job, and submit", {
    pool: { protocol: "raven", login: "RVNwallet.rig01" }, opt: { job: { algo: "evrprogpow" }},
  }, ({ send, writes, poolConfig, miner }) => {
    assert.equal(writes[0]?.method, "mining.subscribe");
    send(subscribeOk, authorizeOk, { method: "mining.set_target", params: [ shareTarget ]},
      { method: "mining.notify", params: [ "203d", header, oldHeader, "", true, 4390582, "1b01e5f2" ], algo: "evrprogpow" });
    assert.equal(poolConfig.logged_in, true);
    assert.deepEqual(writes[1]?.params, [ "RVNwallet.rig01", "x" ]);
    const job = assertJob(poolConfig.last_job, { algo: "evrprogpow", target: shareTarget, submit_mode: "raven" });
    submitResult(miner, { job_id: "203d", job_token: job["job_token"], nonce: "080c000000000001", mix_hash: mix });
    assertStratumSubmit(miner, [ "RVNwallet.rig01", "203d", "0x080c000000000001", "0x" + header, "0x" + mix ]);
  });

  test("generic submit uses the normalized raw pool header hash", async () => {
    const hash = "44".repeat(32);
    const miner = await testSubmit({ blob: "0x" + hash + "aa" }, { nonce: "00000001", mix_hash: "55".repeat(32) });
    assert.equal(miner.poolWrites[0]?.json.params.header_hash, hash);
  });
});

const subscribed = { logged_in: true, use_subscribe: true };
const pearlJobPool = (overrides) => jobPool({ protocol: "pearlhash", ...overrides }, "pearlhash");

describe("PearlHash proof negotiation and claims", () => {
  const JACKPOT = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
  const pearlJob = (fields) => ({ method: "mining.notify", params: { job_id: "pearl-job", header: "00".repeat(76), ...fields }});
  const proxyJob = (job_id) => ({ job_id, header: "00".repeat(76), target: "01".repeat(32), cert_version: 3 });

  poolCases("PearlHash pools default to V3 and advertise supported proof encodings",
    () => pearlJobPool(subscribed), [ undefined, 1, 2, 3, "3", 4, 0, null, 2.5 ],
    ({ send, poolConfig, jobs }, version) => {
      const proof_encodings = [ "none", "gzip" ];
      send(pearlJob({ target: "1", height: 1, proof_encodings, cert_version: version }));
      const accepted = version === undefined || Number(version) === 3, label = JSON.stringify(version) ?? "omitted";
      assert.deepEqual(jobs.map((job) => job.pearlhash_cert_version), accepted ? [ 3 ] : [], label);
      assert.deepEqual(poolConfig.last_job?.pearlhash_proof_encodings, accepted ? proof_encodings : undefined, label);
    });

  poolErrorTest("PearlHash pools name a malformed certificate version in the pool error",
    { ...pearlJobPool(subscribed), onJob: unexpectedPoolJob },
    ({ send, switched }) => { send(pearlJob({ cert_version: "v3" })); assert.equal(switched(), true); },
    (logs) => assert.match(logs.join("\n"), /: "Invalid PearlHash certificate version"$/m));

  poolTest("PearlHash login-dialect jobs preserve a supplied target",
    pearlJobPool({ logged_in: true, use_subscribe: false }), ({ send, jobs }) => {
      send({ method: "mining.notify", params: proxyJob("451610") });
      assert.equal(jobs.length, 1);
      assertFields(jobs[0], { pearlhash_base_target: "01".repeat(32), difficulty: undefined });
    });

  poolTest("PearlHash accepts proxy job updates after out-of-order handshake replies",
    { ...pearlJobPool({ use_subscribe: true }), connect: true }, ({ socket, send, switched, poolConfig, jobs }) => {
      send(authorizeOk, { method: "mining.notify", params: proxyJob("first"), id: null, jsonrpc: "2.0" },
        loginResult([[ "mining.notify", "session", "EthereumStratum/1.0.0" ], "ff81ee", 5 ]),
        { method: "job", params: { ...proxyJob("second"), id: "session" }});
      assert.equal(poolConfig.logged_in, true);
      assert.deepEqual(jobs.map((job) => job.job_id), [ "first", "second" ]);
      assert.ok(!switched() && !socket.destroyed);
    });

  const proofJob = { job_id: "job1", submit_mode: "pearlhash" };
  const proofResult = (proof, adjustment_factor = "524288") => ({
    job_id: "job1", nonce: "0000000000000001", plain_proof: Buffer.from(proof).toString("base64"),
    jackpot: JACKPOT, adjustment_factor,
  });
  const canonical = proofResult("proof");
  stratumSubmitTest("PearlHash submit uses its canonical submit mode", proofJob, canonical,
    { job_id: "job1", plain_proof: canonical.plain_proof, jackpot: JACKPOT, adjustment_factor: 524288 });

  test("PearlHash prefers advertised gzip and leaves unadvertised proofs unchanged", async () => {
    const result = proofResult("Pearl proof bytes ".repeat(256)), proof = result.plain_proof;
    const mo = await testSubmit({ ...proofJob, pearlhash_proof_encodings: [ "none", "gzip" ]}, result);
    submitResult(mo, { ...result });
    const first = mo.poolWrites[0]?.json.params, second = mo.poolWrites[1]?.json.params;
    assert.equal(first["proof_encoding"], "gzip");
    assert.equal(first["plain_proof"], second["plain_proof"]);
    assert.equal(zlib.gunzipSync(Buffer.from(first["plain_proof"], "base64")).toString("base64"), proof);

    const externalParams = (await testSubmit({ ...proofJob, pearlhash_proof_encodings: [ "none" ]}, result)).poolWrites[0]?.json.params;
    assert.equal(externalParams["plain_proof"], proof);
    assert.equal(Object.hasOwn(externalParams, "proof_encoding"), false);
  });

  test("PearlHash claims are atomic, native-endian, and stable across retries", async () => {
    const base = proofResult("proof", "65536"), miner = await testSubmit({ ...proofJob }, base);
    submitResult(miner, { ...base });
    assert.equal(miner.poolWrites.length, 2);
    const first = JSON.stringify(miner.poolWrites[0]?.json);
    assert.equal(JSON.stringify(miner.poolWrites[1]?.json), first);
    assert.match(first, /"jackpot":"0001020304050607/);
    assert.doesNotMatch(first, /"jackpot":"1f1e1d1c1b1a1918/);
    assert.match(first, /"adjustment_factor":65536/);

    const next = { ...proofResult("next proof", "65536"), nonce: "0000000000000002", jackpot: "12".repeat(32) };
    submitResult(miner, next);
    assert.equal(miner.poolWrites.length, 3);
    assertFields(miner.poolWrites[2].json.params, { plain_proof: next.plain_proof, jackpot: next.jackpot });
    for (const invalid of [
      { ...next, job_token: "stale" }, { ...base, jackpot: undefined }, { ...base, adjustment_factor: undefined },
      { ...base, jackpot: JACKPOT.toUpperCase() }, { ...base, adjustment_factor: "0" },
      { ...base, adjustment_factor: "4294967296" }, { ...base, plain_proof: "not canonical base64" },
      { ...base, plain_proof: Buffer.alloc(8 * 1024 * 1024 + 1).toString("base64") }, { ...base, job_token: "stale" },
    ]) { submitResult(miner, invalid); }
    assert.equal(miner.poolWrites.length, 3);
  });

  test("PearlHash claim fields cannot change another algorithm's submission", async () => {
    const result = { nonce: "0000000000000001", mix_hash: "11".repeat(32), header_hash: "22".repeat(32) };
    const serialize = async (extra) => JSON.stringify((await testSubmit({ submit_mode: "eth" }, { ...result, ...extra })).poolWrites[0]?.json);
    assert.equal(await serialize({ jackpot: "0123456789abcdef".repeat(4), adjustment_factor: "524288" }), await serialize());
  });
});

describe("Ergo submission metadata and targets", () => {
  const ergoNotify = (id, target, ...time) => ({ method: "mining.notify", params: [ id, 1, "11".repeat(32), "", "", 0, target, ...time ]});
  const ergoPool = (overrides = {}) => jobPool({ protocol: "erg", logged_in: true, ...overrides }, "autolykos2");

  stratumSubmitTest("Autolykos2 submit uses Ergo mining.submit format",
    { job_id: "203d", submit_mode: "erg", extra_nonce: "080c", extra_nonce2_size: 6, ntime: "00000002" },
    { nonce: "080c000000000001" }, [ "user", "203d", "000000000001", "00000002", "080c000000000001" ]);

  minerTest("a reused pool job ID resets the previous submission dialect", async (miner) => {
    let token = 0;
    await withConnectedPool({
      ...jobPool({ protocol: "eth", logged_in: true }, "etchash"), miner,
      onJob: (job) => { job.job_token = String(++token); return completeMiningJob(job); },
    }, ({ send, poolConfig }) => {
      send({ method: "mining.notify", params: [ "reused", "11".repeat(32), "22".repeat(32), true ]},
        { method: "job", params: { algo: "cn/gpu", job_id: "reused", blob: "00".repeat(43), target: "ff".repeat(8) }});
      poolConfig.inferred_protocol = "eth";
      submitResult(miner, { job_id: "reused", job_token: "1", nonce: "00000001", hash: "33".repeat(32) });
      assert.equal(miner.poolWrites.length, 0);
      submitResult(miner, { job_id: "reused", job_token: "2", nonce: "00000001", hash: "33".repeat(32) });
      assert.equal(miner.poolWrites.length, 1);
      assert.deepEqual(miner.poolWrites[0]?.json, {
        jsonrpc: "2.0", id: 3, method: "submit",
        params: { job_id: "reused", nonce: "00000001", id: "worker", result: "33".repeat(32) },
      });
      assert.equal(poolConfig.last_job?.["submit_mode"], null);
    });
  });

  test("Ergo submissions retain their accepted job's nonce metadata", async () => {
    for (const [ extra_nonce, size, nonce2 ] of [
      [ "", undefined, "123456789abcdef0" ], [ "080c", 6, "56789abcdef0" ], [ "0123456789abcdef", 0, "" ],
    ]) {
      const job_state = { extra_nonce, ...(size === undefined ? {} : { extra_nonce2_size: size }) };
      await withMinerPool({ ...ergoPool({ job_state }), onJob: (job) => { job.job_token = "erg-token"; return completeMiningJob(job); } },
        ({ send, poolConfig, miner }) => {
          send(ergoNotify("erg-job", "1", "00000002"));
          const job = poolConfig.last_job, { blob, nonce } = job;
          miner.global.opt.pools.push(mockPoolConfig());
          miner.global.opt.pool_ids.active = 1;
          send({ method: "mining.set_extranonce", params: [ "ffff", 2 ]});
          poolConfig.inferred_protocol = "echelon";
          submitResult(miner, { job_id: "erg-job", job_token: "erg-token", nonce: "123456789abcdef0" });
          assertStratumSubmit(miner, [ "wallet", "erg-job", nonce2, "00000002", "123456789abcdef0" ]);
          assertFields(job, { blob, nonce });
        });
    }
  });

  const targetTest = (name, options, message, expected, checkWire = false) =>
    minerPoolTest(name, options, ({ send, poolConfig, miner }) => {
      send(message);
      if (checkWire) { assert.equal(poolConfig.last_job?.target, expected); }
      const jobs = miner.sentMessages.filter((item) => item.type === "job");
      assert.equal(jobs.length, 1);
      assert.equal(jobs[0]?.job?.target, expected);
    });

  for (const [ decimal, hex ] of [[ "16", "10".padStart(64, "0") ], [ "26", "1a".padStart(64, "0") ], [ ((1n << 256n) - 1n).toString(), "ff".repeat(32) ]]) {
    targetTest(`Ergo decimal target ${decimal} reaches the worker as hexadecimal`, ergoPool(), ergoNotify("erg-target", decimal), hex, true);
  }

  for (const [ name, fields, difficulty ] of [
    [ "digit-only compact target", { target: "10000000" }, helper.target2diff("10000000") ],
    [ "compact target with hex letters", { target: "c6100000" }, helper.target2diff("c6100000") ],
    [ "explicit difficulty before compact target", { target: "10000000", difficulty: 2 }, 2 ],
    [ "difficulty without target", { difficulty: 2 }, 2 ],
  ]) {
    targetTest(`Autolykos MoneroOcean jobs preserve ${name} conversion`, { pool: { logged_in: true }, connect: false },
      { method: "job", params: { algo: "autolykos2", job_id: "mo-target", blob: "11".repeat(32), ...fields }}, helper.ethDiff2Target(difficulty));
  }

  poolCases("Ergo rejects zero, malformed, and out-of-range decimal targets before mining", () => ergoPool(),
    [ "0", "-1", "1.5", "1e3", "0x10", "zz", (1n << 256n).toString() ], (ctx, target) => {
      ctx.send(ergoNotify("invalid-target", target));
      assertPoolClosed(ctx, 0, target);
    });
});

describe("NiceHash nonce prefixes and saved progress", () => {
  const prefixJob = (job_id, noncebytes, xn, fields) => ({
    algo: "cn/gpu", blob_hex: "00".repeat(noncebytes), noncebytes, nonceoffset: 0, xn, difficulty: 1, job_id, ...fields,
  });

  minerTest("nicehash xn prefixes longer than noncebytes are truncated", (miner) => {
    assert.doesNotThrow(() => miner.getSetJob()(prefixJob("job", 4, "001122334455", { id: "worker" })));
    assertFields(sentJob(miner, "job"), { nonce: "00112233", nicehash_mask: "ffffffff" });
  });

  minerTest("nicehash xn jobs preserve valid saved nonce values and types", (miner) => {
    assertRows([
      [ 4, "a1b2", "A1B20017" ], [ 4, "00", "123" ], [ 4, "00", 0 ], [ 4, "a1b2", 0xa1b20017 ],
      [ 8, "a1b2", "a1b2000000000017" ], [ 8, "00", Number.MAX_SAFE_INTEGER ], [ 4, "001122334455", "00112233" ],
    ], ([ bytes, xn, nonce ]) => assertFields(miner.getSetJob()(prefixJob("resume", bytes, xn, { nonce })),
      { nonce, nicehash_mask: "ff".repeat(Math.min(xn.length / 2, bytes)).padEnd(bytes * 2, "0") }, String(nonce)));
  });

  minerTest("nicehash xn jobs reject invalid saved progress before dispatch", (miner) => {
    assertThrowsEach(([ bytes, xn, nonce ]) => miner.getSetJob()(prefixJob("invalid-resume", bytes, xn, { nonce })), [
      [ 4, "a1", "a2000000" ], [ 4, "00", "100000000" ], [ 4, "00", 0x100000000 ], [ 4, "00", -1 ], [ 4, "00", 0.5 ],
      [ 8, "00", Number.MAX_SAFE_INTEGER + 1 ], [ 8, "00", "10000000000000000" ],
      [ 8, "00", "0x10" ], [ 8, "00", "" ], [ 8, "00", "xyz" ],
    ], /Invalid .*nonce/);
    assert.deepEqual(miner.sentMessages, []);
  });
});

describe("PearlHash certificate V4 jobs", () => {
  const sha256d = (hex) => crypto.createHash("sha256")
    .update(crypto.createHash("sha256").update(Buffer.from(hex, "hex")).digest()).digest("hex");
  function chain(depth) {
    const ancestors = [];
    let previous = "11".repeat(32);
    for (let index = depth - 1; index >= 0; --index) {
      const ancestor = "02000000" + previous + String(index + 1).padStart(2, "0").repeat(32) + "00".repeat(8) + "66".repeat(32);
      ancestors.unshift(ancestor);
      previous = sha256d(ancestor);
    }
    return { header: "02000000" + previous + "33".repeat(32) + "00000000ffff7f20", ancestors };
  }
  const { header, ancestors } = chain(1), shareBitsTarget = (0x33783en << 184n).toString(16).padStart(64, "0");
  const v4 = { cert_version: 4, ancestor_headers: ancestors, target: "01" };
  const shape = { intensity: 4096, pearlhash_n: 589824, pearlhash_k: 6144, pearlhash_rank: 32 };
  const v3Job = { algo: "pearlhash", blob: header, job_id: "v3", pearlhash_base_target: "1" };
  const dev = "gpu1*[m=256;k=4096;rank=256]";
  const env = { MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: "12.0" };

  async function parse(params, viaLogin = false) {
    const job = { job_id: "v4", header, height: 7, ...params };
    const message = viaLogin ? loginResult({ id: "worker", algo: "pearlhash", job: { algo: "pearlhash", ...job }})
      : { method: "mining.notify", params: job };
    let jobs;
    const errors = await poolErrors(pearlJobPool(viaLogin ? { use_subscribe: false } : subscribed), (ctx) => {
      ctx.send(message);
      jobs = ctx.jobs;
    });
    return { jobs, errors };
  }

  async function checkDialects(params, expected) {
    for (const viaLogin of [ false, true ]) {
      const { jobs, errors } = await parse(params, viaLogin);
      assert.deepEqual(errors, []);
      assert.equal(jobs.length, 1);
      assertJob(jobs[0], { pearlhash_cert_version: 4, blob: header + ancestors[0], ...expected });
    }
  }

  test("gateway-dialect jobs carry the parent and a compact-precision base target", () =>
    checkDialects({ ...v4, target: "00000000" + "ff".repeat(28), proof_encodings: [ "gzip" ]},
      { pearlhash_base_target: shareTarget, target: undefined, pearlhash_proof_encodings: [ "gzip" ], submit_mode: "pearlhash" }));

  test("required_cert_version jobs take their base target from compact share bits", async () => {
    const dialect = { required_cert_version: 4, ancestor_headers: ancestors, share_bits: "1a33783e", network_bits: "207fffff" };
    await checkDialects(dialect, { pearlhash_base_target: shareBitsTarget, pearlhash_network_bits: "207fffff" });
    const harder = "00".repeat(7) + "01" + "00".repeat(24);
    assert.equal((await parse({ ...dialect, cert_version: 4, target: "00".repeat(5) + "ff".repeat(27) })).jobs[0]?.pearlhash_base_target, shareBitsTarget);
    assert.equal((await parse({ ...dialect, target: harder })).jobs[0]?.pearlhash_base_target, harder);
  });

  test("V4 jobs accept linked chains of up to four ancestors", async () => {
    const deep = chain(4), { jobs } = await parse({ ...v4, job_id: "deep", header: deep.header, ancestor_headers: deep.ancestors, height: undefined });
    assert.equal(jobs[0]?.blob, deep.header + deep.ancestors[0]);
  });

  test("V4 jobs reject a broken chain, wrong ancestor sizes and counts, and bad targets", async () => {
    const deep = chain(5), broken = chain(2), unlinked = [ broken.ancestors[0], "02000000" + "11".repeat(32) + "77".repeat(72) ];
    for (const [ name, params, error ] of [
      [ "no ancestors", { cert_version: 4, target: "01" }, /no ancestor headers/ ],
      [ "empty ancestors", { ...v4, ancestor_headers: []}, /no ancestor headers/ ],
      [ "wrong parent", { ...v4, ancestor_headers: [ chain(1).ancestors[0]?.replace(/66$/, "67") ]}, /linked/ ],
      [ "wrong grandparent", { ...v4, header: broken.header, ancestor_headers: unlinked }, /linked/ ],
      [ "107-byte ancestor", { ...v4, ancestor_headers: [ ancestors[0]?.slice(2) ]}, /ancestor header/ ],
      [ "109-byte ancestor", { ...v4, ancestor_headers: [ ancestors[0] + "00" ]}, /ancestor header/ ],
      [ "five ancestors", { ...v4, header: deep.header, ancestor_headers: deep.ancestors }, /ancestor headers/ ],
      [ "ancestors not a list", { ...v4, ancestor_headers: ancestors[0] }, /ancestor headers/ ],
      [ "V3 with ancestors", { cert_version: 3, ancestor_headers: ancestors, target: "01" }, /V3 job carries/ ],
      [ "cert 5", { ...v4, cert_version: 5 }, /Unsupported PearlHash certificate version/ ],
      [ "required cert 5", { required_cert_version: 5, ancestor_headers: ancestors, share_bits: "1a33783e" }, /Unsupported PearlHash certificate version/ ],
      [ "disagreeing versions", { ...v4, required_cert_version: 3 }, /versions disagree/ ],
      [ "no share target", { cert_version: 4, ancestor_headers: ancestors, difficulty: 1 }, /no share target/ ],
      [ "integer share bits", { ...v4, share_bits: 0x1a33783e }, /compact target/ ],
      [ "short share bits", { ...v4, share_bits: "33783e" }, /compact target/ ],
      [ "negative share bits", { ...v4, share_bits: "1a83783e" }, /compact target/ ],
      [ "zero share bits", { ...v4, share_bits: "1a000000" }, /compact target/ ],
      [ "overflowing share bits", { ...v4, share_bits: "2300ffff" }, /compact target/ ],
      [ "bad network bits", { ...v4, network_bits: "207fffffff" }, /compact target/ ],
      [ "zero target", { ...v4, target: "00" }, /Invalid PearlHash target/ ],
    ]) {
      const { jobs, errors } = await parse(params);
      assert.deepEqual(jobs, [], name);
      assert.match(errors.join("\n"), error, name);
    }
  });

  test("V4 jobs reach the worker with the parent input, the fixed FP8 shape and a 16x16xk target", async () => {
    const poolJob = (await parse(v4)).jobs[0];
    assert.ok(poolJob);
    const miner = await loadMinerWithStubs({
      env: { ...env }, algoParams: { pearlhash: dev },
      argv: [ "node", "mom.js", "mine", "pool.example:1", "user", "--job.dev", dev, "--bench_algo_params", "0" ],
    });
    const job = miner.getSetJob()({ ...poolJob, submit_mode: "pearlhash" });
    assertFields(job, { ...shape, blob_hex: header + ancestors[0], pearlhash_cert_version: 4,
      target: (16n * 16n * 6144n).toString(16).padStart(64, "0") });
    const gpuTuning = require("../../gpu-tuning");
    assertFields(gpuTuning.applyNativeJobTuning({ ...job }, gpuTuning.parseDeviceEntry(dev, "pearlhash"), "pearlhash"),
      { ...shape, target: job.target });
    assertFields(miner.getSetJob()({ ...v3Job }), { pearlhash_cert_version: 3, pearlhash_rank: 256, pearlhash_k: 4096 });
    assert.throws(() => miner.getSetJob()({ ...poolJob, blob: header }), /Invalid pearlhash job blob/);
  });

  test("V4 targets scale by 16x16xk and V4 shares count 16x16xk MACs per tile", () => {
    const target = helper.pearlhashTarget("1", 1024, 32, 4);
    assert.equal(target, "0".repeat(59) + "40000");
    assert.equal(helper.pearlhashTarget("3", 65536, 32, 4), (3n << 24n).toString(16).padStart(64, "0"));
    assert.equal(helper.pearlhashTarget("f".repeat(64), 1024, 32, 4), "f".repeat(64));
    assert.equal(helper.pearlhashTargetWork(target, 1024, 32, 4), helper.target256ToWork(target) * 262144n);
    assertThrowsEach(([ k, rank ]) => helper.pearlhashTarget("1", k, rank, 4),
      [[ 1024, 128 ], [ 1536, 32 ], [ 512, 32 ], [ 131072, 32 ]], /for V4/);
    assert.equal(helper.pearlhashTarget("1", 2048, 128, 3), "0".repeat(59) + "80000");
  });

  test("compact targets decode and round 256-bit targets down like nBits", () => {
    const hash = require("../../helper/hash");
    assertRows([[ "207fffff", 0x7fffffn << 232n ], [ "0x1a33783e", 0x33783en << 184n ], [ "03123456", 0x123456n ], [ "02123456", 0x1234n ]],
      ([ bits, expected ]) => assert.equal(hash.compactToTarget256(bits), expected));
    assertThrowsEach(hash.compactToTarget256, [ "1a83783e", "1a000000", "01003456", "2300ffff", "1a33783", 0x1a33783e ], /compact target/);
    assertRows([[ 0x123456789an, 0x1234560000n ], [ 0x800001n, 0x800000n ], [ 0x7fffffn, 0x7fffffn ], [ 0xffn, 0xffn ], [ (1n << 256n) - 1n, 0xffffn << 240n ]],
      ([ value, expected ]) => assert.equal(hash.target256CompactFloor(value), expected));
  });

  test("worker commands admit V4 jobs only with the 184-byte input and a V4 shape", () => {
    const noShape = { algo: "pearlhash", dev: "cpu", blob_hex: header + ancestors[0], intensity: 2048, pearlhash_cert_version: 4 };
    const full = { ...shape, ...noShape };
    assertRows([
      [ full, true ], [{ ...full, intensity: 256, pearlhash_n: 192, pearlhash_k: 65536 }, true ],
      [{ ...full, intensity: 128, pearlhash_n: 192 }, false ], [{ ...full, intensity: 256, pearlhash_n: 128 }, false ],
      [{ ...full, blob_hex: header }, false ], [{ ...full, blob_hex: header + ancestors[0] + "00" }, false ],
      [{ ...full, blob_hex: header + ancestors[0]?.slice(2) }, false ], [{ ...full, pearlhash_rank: 256 }, false ],
      [{ ...full, pearlhash_k: 1536 }, false ], [{ ...full, intensity: 2304 + 128 }, false ],
      [{ ...full, pearlhash_n: 8 }, false ], [ noShape, false ], [{ ...full, pearlhash_cert_version: 5 }, false ],
    ], ([ job, accepted ]) => assertBenchCommand(job, accepted));
  });

  minerTest("a device without an FP8 route idles on V4 jobs without restarts and resumes on V3", (miner) => {
    const setJob = miner.getSetJob();
    const v4Job = { ...v3Job, blob: header + ancestors[0], job_id: "v4", pearlhash_cert_version: 4 };
    const live = setJob(v4Job);
    miner.global.opt.pools[0].last_job = { ...v4Job, job_token: live.job_token };
    const unsupported = workerError(
      "Compute function exception: PearlHash V4 unsupported: no bit-exact FP8 route on this device", { device_failed: true });
    const recreated = miner.recreatedThreadCount();
    miner.messageHandler(unsupported);
    miner.messageHandler(unsupported);
    setJob({ ...v4Job, job_id: "v4b" });
    miner.messageHandler(unsupported);
    const routeErrors = () => miner.loggedErrors.filter((line) => line.includes("no bit-exact FP8 route"));
    assert.equal(routeErrors().length, 1);
    assert.match(routeErrors()[0], /^PearlHash V4 job: compute worker 0 has no bit-exact FP8 route/);
    assert.ok(!miner.timers.some(({ delay }) => delay === 5000));
    assert.equal(miner.recreatedThreadCount(), recreated);
    assert.deepEqual(miner.exitCodes, []);

    setJob({ ...v3Job });
    miner.messageHandler(unsupported);
    assert.equal(routeErrors().length, 1);
    miner.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "100" }});
    setJob({ ...v4Job, job_id: "v4c" });
    miner.messageHandler(unsupported);
    assert.equal(routeErrors().length, 2);
    assert.ok(!miner.timers.some(({ delay }) => delay === 5000));
  });

  test("V4 benchmarks append a zero parent to a bare header", async () => {
    const miner = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "bench", "pearlhash", "--job.dev", dev, "--job.pearlhash_cert_version", "4" ],
      env: { ...env, MOM_SKIP_MSR: "1" },
    });
    const job = sentJob(miner, "bench");
    assertFields(job, { ...shape, pearlhash_cert_version: 4 });
    assert.equal(job.blob_hex?.length, 184 * 2);
    assert.ok(job.blob_hex?.endsWith("00".repeat(108)));
  });
});
