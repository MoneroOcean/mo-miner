"use strict";

const { assert, describe, test, pool, withConnectedPool, positiveAlgoParams } = require("./support");
const { loginResult, poolTest, poolCases, withMinerPool, assertPoolClosed } = require("../common/logic-win-pool");
const { assertFields, assertProperties, assertThrowsEach, testRows } = require("../common/host-test");
const { loadBench, loadPearlMiner, sentJob } = require("../common/logic-win-miner");

const HEADER = "11".repeat(32), SEED = "22".repeat(32), TARGET = "33".repeat(32);
const native = [ "mo-native", "submit-result" ], pearlNative = [ "mo-native", "pearl-seed-split", "submit-result" ];
const nativeLogin = (extensions = native, fields) => loginResult({ id: "worker", extensions, ...fields });
const setExtraNonce = (prefix, size, algo) => ({
  method: "mining.set_extranonce", ...(algo === undefined ? {} : { algo }), params: [ prefix, size ],
});
const kawpowNotify = (jobId, height) => ({
  method: "mining.notify", algo: "kawpow1", params: [ jobId, HEADER, SEED, TARGET, true, height ],
});
const genericJob = (algo, jobId, fields = {}) => ({
  method: "job", params: { algo, job_id: jobId, blob_hex: "00".repeat(43), ...fields, difficulty: 1 },
});

function nativeOptions(algos, algo = "rx/0", { pool: poolCfg, ...extra } = {}) {
  const algo_params = Array.isArray(algos) ? positiveAlgoParams(algos) : algos;
  return { pool: { use_subscribe: false, ...poolCfg }, opt: { job: { algo }, algo_params }, ...extra };
}

describe("Capability negotiation and PearlHash seeds", () => {
  test("object login advertises only accepted native capabilities", async () => {
    const gpu = (perf) => ({ dev: "gpu1", perf });
    for (const { name, algos, perfs, extensions = native, ack = native, accepted = ack, job, replay } of [
      { name: "zero positive perfs keep legacy login", algos: { kawpow: gpu(0), c29: gpu(-1) },
        perfs: {}, extensions: [], ack: [], job: genericJob("cn/gpu", "legacy").params },
      { name: "hash algorithms request both extensions", algos: [ "kawpow", "rx/0" ],
        perfs: { kawpow1: 1, "rx/0": 2 }, ack: [ "mo-native", "future" ], accepted: [ "mo-native" ], replay: true },
      { name: "C29 retains its divided performance", algos: { c29: gpu(84) }, perfs: { c29: 2 }},
      { name: "mixed hash and proof capabilities request submit-result",
        algos: { kawpow: gpu(7), c30: gpu(42) }, perfs: { kawpow1: 7, c30: 42 }},
      { name: "Pearl seed split is retained only after acknowledgement",
        algos: { pearlhash: gpu(1) }, perfs: { pearlhash: 1 }, extensions: pearlNative },
    ]) {
      const advertised = Object.keys(perfs);
      await withConnectedPool(nativeOptions(algos), ({ send, writes, poolConfig, jobs }) => {
        assert.equal(writes.length, 1, name);
        assert.equal(writes[0]?.method, "login", name);
        assertFields(writes[0].params, {
          algo: advertised, "algo-perf": perfs, extensions: extensions.length ? extensions : undefined,
        }, name);
        assertFields(poolConfig, {
          requested_algos: advertised.map((a) => a === "kawpow1" ? "kawpow" : a), requested_extensions: extensions,
        }, name);
        send(nativeLogin(ack, { job }));
        assertFields(poolConfig, { extensions: accepted, logged_in: true }, name);
        if (job) {
          assert.equal(jobs.length, 1, name);
          assertFields(jobs[0], { algo: "cn/gpu", submit_mode: null, protocol: "login", submit_result: false }, name);
        }
        if (replay) {
          send({ id: 99, result: { extensions: [ "submit-result" ]}},
            { method: "pool.extensions", extensions: [ "submit-result" ]},
            { id: 1, result: [[ "mining.notify" ], "aabb", 4 ]});
          assert.deepEqual(poolConfig.extensions, accepted, name);
          assert.equal(writes.length, 1, name);
        }
      });
    }
  });

  const pearlWork = { algo: "pearlhash", blob_hex: "00".repeat(76), difficulty: 1 };

  test("Pearl seed slots are validated, randomized, and resumed only when negotiated", async () => {
    const work = { ...pearlWork, job_id: "pearl-1", nonce_slot: 7, nonce_stride: 256 };
    const setNegotiatedJob = (await loadPearlMiner([ "mo-native", "pearl-seed-split" ], "cpu")).getSetJob();
    const first = setNegotiatedJob(work), firstNonce = String(first.nonce), firstSeed = Number.parseInt(firstNonce, 16);
    assert.equal(first.nonce_stride, 256);
    assert.ok(firstSeed % 256 === 7 && firstSeed >= 0 && firstSeed <= 0xffffffff);
    assert.equal(setNegotiatedJob({ ...work, job_id: "pearl-2" }).nonce, first.nonce);
    assert.equal(setNegotiatedJob({ ...work, job_id: "pearl-3", nonce: firstNonce }).nonce, first.nonce);

    const directJob = (await loadPearlMiner([], "cpu")).getSetJob()({ ...work, job_id: "direct" });
    assert.equal(directJob.nonce_stride, undefined);
    assert.match(String(directJob.nonce), /^[0-9a-f]{8}$/i);

    assertThrowsEach((invalid) => setNegotiatedJob({ ...work, ...invalid }), [
      { nonce_slot: 256, nonce_stride: 256 }, { nonce_slot: 0, nonce_stride: 0 },
      { nonce_slot: 0, nonce_stride: "4294967296" }, { nonce_slot: 1, nonce_stride: 3 },
    ], /PearlHash seed/);

    const crowded = await loadPearlMiner([ "mo-native", "pearl-seed-split" ], "cpu^3");
    assert.throws(() => crowded.getSetJob()({ ...work, nonce_slot: 0, nonce_stride: 2147483648 }),
      /PearlHash seed range is exhausted/);
    assertFields(sentJob(await loadBench("pearlhash"), "bench"), { nonce: 0, nonce_stride: undefined });
  });

  test("Pearl seed metadata strings are bounded before bigint conversion", async (t) => {
    const miner = await loadPearlMiner([ "mo-native", "pearl-seed-split" ]);
    const setJob = miner.getSetJob(), work = { ...pearlWork, job_id: "seed-bounds" };
    const originalBigInt = global.BigInt;
    let oversizedConversions = 0;
    global.BigInt = new Proxy(originalBigInt, {
      apply(target, thisArg, args) {
        if (typeof args[0] === "string" && args[0].length > 16 && /^\d+$/.test(args[0])) { oversizedConversions++; }
        return Reflect.apply(target, thisArg, args);
      },
    });
    t.after(() => { global.BigInt = originalBigInt; });
    for (const value of [ "0".repeat(16) + "1", "0".repeat(100000) + "1", "9".repeat(100000) ]) {
      const before = miner.sentMessages.length;
      assert.throws(() => setJob({ ...work, nonce_stride: value }), /Invalid PearlHash seed stride/);
      assert.equal(miner.sentMessages.length, before);
    }
    const maximum = setJob({ ...work, nonce_slot: "2147483647", nonce_stride: "2147483648" });
    assert.equal(maximum.nonce_stride, 2147483648);
    assert.equal(Number.parseInt(String(maximum.nonce), 16) % 2147483648, 2147483647);
    const padded = setJob({ ...work, nonce_slot: "0000000000000000", nonce_stride: "0000000000000001" });
    assert.equal(padded.nonce_stride, 1);
    assert.match(String(padded.nonce), /^[0-9a-f]{8}$/i);
    assert.equal(setJob({ ...work, nonce_slot: 2147483647, nonce_stride: 2147483648 }).nonce_stride, 2147483648);
    assert.throws(() => setJob({ ...work, nonce_slot: "0".repeat(17), nonce_stride: 1 }), /Invalid PearlHash seed slot/);
    miner.global.opt.pools[miner.global.opt.pool_ids.active].extensions = [];
    const ignored = { ...work, nonce_slot: "0".repeat(100000), nonce_stride: "0".repeat(100000) + "1" };
    assert.equal(setJob({ ...ignored }).nonce_stride, undefined);
    assert.equal(setJob({ ...ignored, algo: "cn/gpu" }).algo, "cn/gpu");
    assert.equal(oversizedConversions, 0);
  });

  test("Pearl proxy login jobs preserve the negotiated seed partition", async () => {
    const onJob = () => assert.fail("malformed Pearl seed partition reached the miner");
    for (const [ job_id, nonce_stride ] of [[ "pearl-login", 256 ], [ "pearl-bad", null ]]) {
      const job = { algo: "pearlhash", header: "00".repeat(76), target: "01".repeat(32), cert_version: 3, nonce_slot: 7, job_id, nonce_stride };
      await withConnectedPool(nativeOptions([ "pearlhash" ], "pearlhash", nonce_stride === null ? { onJob } : {}), ({ send, jobs, socket }) => {
        send(nativeLogin(pearlNative, { algo: "pearlhash", job }));
        if (nonce_stride === null) { assert.equal(socket.destroyed, true); return; }
        assert.equal(jobs.length, 1);
        assertFields(jobs[0], { nonce_slot: 7, nonce_stride: 256 });
      });
    }
  });

  test("login metadata survives a generic job and malformed login jobs close the pool", async () => {
    await withConnectedPool(nativeOptions({}), ({ send, poolConfig, jobs }) => {
      const metadata = {
        algo: "rx/0", extra_nonce: "a1b2", extra_nonce2_size: 4, noncebytes: 8,
        nonceoffset: 39, xn: "a1b2", nicehash_mask: "ffff000000000000",
      };
      send(loginResult({ id: "worker-7", ...metadata, job: { job_id: "login-job", blob_hex: "00".repeat(43), difficulty: 1 }}));
      assertFields(jobs[0], metadata);
      assertFields(poolConfig, { worker_id: "worker-7", logged_in: true });
    });
    await withConnectedPool(nativeOptions({}), (ctx) => {
      ctx.send(loginResult({ id: "worker-7", algo: "rx/0", job: { job_id: "bad-login" }}));
      assertPoolClosed(ctx, 0);
    });
  });
});

describe("Native family switching and controls", () => {
  poolTest("native job markers switch generic and protocol-specific families",
    nativeOptions([ "rx/0", "kawpow", "etchash", "autolykos2", "c29", "cn/gpu" ]), ({ send, writes, poolConfig, jobs }) => {
      assert.equal(writes.length, 1);
      send(nativeLogin(native, { algo: "rx/0" }), genericJob("rx/0", "rx"));
      assert.equal(jobs.length, 1);
      poolConfig.job_state.extra_nonce = "a1b2";
      send(kawpowNotify("raven", 100));
      assert.equal(poolConfig.job_state.extra_nonce, undefined);
      send({ method: "mining.notify", algo: "etchash", params: [ "eth", SEED, HEADER, true ]},
        { method: "mining.notify", algo: "autolykos2", params: [ "erg", 200, HEADER, "", "", 0, "1", "00000002" ]},
        genericJob("cuckaroo", "c29", { blob_hex: "44".repeat(43) }),
        genericJob("cn/gpu", "cn", { blob_hex: "55".repeat(43) }));
      assert.deepEqual(jobs.map((job) => [ job.algo, job.submit_mode, job.protocol, job.submit_result ]), [
        [ "rx/0", null, "login", true ], [ "kawpow", "raven", "raven", true ], [ "etchash", "eth", "eth", true ],
        [ "autolykos2", "erg", "erg", true ], [ "c29", null, "login", true ], [ "cn/gpu", null, "login", true ],
      ]);
    });

  poolTest("native controls coalesce by marker and apply only to the next family",
    nativeOptions([ "kawpow", "etchash" ]), ({ send, poolConfig, jobs }) => {
      const oldTarget = "44".repeat(32), newTarget = "55".repeat(32);
      send(nativeLogin(), kawpowNotify("old", 100),
        { method: "mining.set_target", params: [ "66".repeat(32) ]},
        { method: "mining.set_target", params: [ newTarget ]},
        { method: "mining.set_target", algo: "kawpow1", params: [ oldTarget ]},
        { method: "mining.set_difficulty", params: [ 3 ]},
        { method: "mining.set_difficulty", params: [ 4 ]},
        { method: "mining.set_difficulty", algo: "kawpow1", params: [ 5 ]},
        setExtraNonce("0102", 6), setExtraNonce("0304", 6), setExtraNonce("badc0ffe", 4, "kawpow1"));
      assert.equal(poolConfig["pending_controls"]?.length, 6);
      send({ method: "mining.notify", algo: "etchash", params: [ "new", SEED, HEADER, true ]});
      assert.equal(jobs.length, 2);
      assert.equal(jobs[0]?.submit_mode, "raven");
      assertFields(jobs[1], {
        algo: "etchash", submit_mode: "eth", target: newTarget, difficulty: undefined,
        nonce: "0304000000000000", nicehash_mask: "ffff000000000000",
      });
      assertFields(poolConfig.job_state, {
        eth_target: newTarget, eth_difficulty: 4, extra_nonce: "0304", extra_nonce2_size: 6, raven_target: undefined,
      });
    });

  testRows("native nonce prefix snapshots preserve four, eight, and empty-byte controls", [
    [ "a1b2c3d4", "ffffffff00000000", "00000000d4c3b2a1" ],
    [ "0102030405060708", "ffffffffffffffff", "0807060504030201" ],
  ], ([ initial, initialMask, initialBlob ]) => withConnectedPool(nativeOptions([ "kawpow" ]), ({ send, jobs }) => {
    send(nativeLogin(), setExtraNonce(initial, 8 - initial.length / 2), kawpowNotify("first", 100),
      setExtraNonce("aabbccdd", 4), kawpowNotify("second", 101),
      setExtraNonce("", 8), kawpowNotify("third", 102));
    assert.deepEqual(jobs.map((job) => [ job.nonce, job.nicehash_mask ]), [
      [ initial.padEnd(16, "0"), initialMask ],
      [ "aabbccdd00000000", "ffffffff00000000" ],
      [ "0000000000000000", "0000000000000000" ],
    ]);
    assert.equal(jobs[0]?.blob?.slice(-16), initialBlob);
    for (const job of jobs.slice(0, 2)) { assertFields(job, { noncebytes: 8, nonceoffset: 32 }); }
  }));
});

describe("Generic nonce prefix adaptation", () => {
  const withGenericPool = (callback, poolCfg) => withMinerPool(nativeOptions([ "cn/gpu" ], "cn/gpu", { pool: poolCfg }), callback);

  testRows("negotiated generic jobs convert pool nonce prefixes through the real miner adapter", [
    [ 4, "a1b2", 2, 43, "a1b20000", "ffff0000" ],
    [ 8, "a1b2c3", 5, 47, "a1b2c30000000000", "ffffff0000000000" ],
  ], ([ noncebytes, prefix, remaining, blobBytes, expectedNonce, expectedMask ]) =>
    withGenericPool(({ send, writes, poolConfig, jobs }) => {
      const job = (id, byte) => genericJob("cn/gpu", id, { blob_hex: byte.repeat(blobBytes), noncebytes, nonceoffset: 39 });
      assert.deepEqual(writes[0]?.params["algo"], [ "cn/gpu" ]);
      send(nativeLogin([ "mo-native" ]), setExtraNonce(prefix, remaining), job("first", "00"));
      const firstWire = poolConfig.last_job, firstNative = jobs[0];
      assert.ok(firstWire && firstNative);
      const checkFirst = () => {
        assertFields(firstWire, { xn: prefix, noncebytes, nonceoffset: 39 });
        assertFields(firstNative, { nonce: expectedNonce, nicehash_mask: expectedMask });
      };
      checkFirst();
      send(setExtraNonce(noncebytes === 8 ? "ddeeff" : "ddee", remaining), job("second", "11"));
      checkFirst();
      assert.equal(jobs.length, 2);
    }));

  const checkGenericPrefix = ({ prefix, remaining, id, fields, pool: poolCfg }, expected) =>
    withGenericPool(({ send, poolConfig, miner }) => {
      send(nativeLogin([ "mo-native" ]), setExtraNonce(prefix, remaining),
        genericJob("cn/gpu", id, { noncebytes: 4, nonceoffset: 39, ...fields }));
      const job = miner.sentMessages.at(-1)?.job;
      assert.deepEqual([ poolConfig.last_job?.xn, job?.nonce, job?.nicehash_mask ], expected);
    }, poolCfg);

  test("negotiated generic nonce controls reject mismatches and preserve explicit prefixes", async () => {
    await withGenericPool((ctx) => {
      ctx.send(nativeLogin([ "mo-native" ]), setExtraNonce("a1b2", 1),
        genericJob("cn/gpu", "mismatch", { noncebytes: 4, nonceoffset: 39 }));
      assertPoolClosed(ctx, 0);
    });
    await checkGenericPrefix({ prefix: "a1b2", remaining: 2, id: "explicit", fields: { xn: "c3d4" }},
      [ "c3d4", "c3d40000", "ffff0000" ]);
  });

  test("negotiated empty generic prefix uses a zero mask on a NiceHash pool", () =>
    checkGenericPrefix({ prefix: "", remaining: 4, id: "empty", pool: { is_nicehash: true }}, [ "", "0", "00000000" ]));
});

describe("Reconnect, algorithm aliases, and invalid markers", () => {
  poolTest("reconnect clears native negotiation and pending controls",
    nativeOptions([ "kawpow" ], "rx/0", { pool: { is_keepalive: false, is_nicehash: false }}),
    ({ socket, send, poolConfig, switched }) => {
      send(nativeLogin([ ...native, "keepalive", "nicehash" ], { algo: "kawpow" }),
        setExtraNonce("aabb", 2), kawpowNotify("job", 100), { method: "mining.set_target", params: [ TARGET ]});
      assert.ok(poolConfig["extensions"]?.includes("mo-native") && poolConfig.last_job && poolConfig["pending_controls"]);
      assertFields(poolConfig, { is_keepalive: false, is_nicehash: false, negotiated_keepalive: true, negotiated_nicehash: true });

      socket.emit("error", new Error("test reconnect"));
      assert.equal(socket.destroyed && switched(), true);
      for (const key of [
        "extensions", "requested_extensions", "requested_algos", "job_algo", "pending_controls",
        "inferred_protocol", "negotiated_keepalive", "negotiated_nicehash", "worker_id",
      ]) { assert.equal(poolConfig[key], undefined, key); }
      assertFields(poolConfig, { job_state: {}, last_job: null, logged_in: false });
    });

  const mapped = [ "autolykos2", "c29", "cn/gpu", "etchash", "ghostrider", "kawpow1", "panthera", "rx/0", "rx/2" ];
  poolCases("MO-mapped generic algorithms retain their normalized names", () => nativeOptions(mapped), mapped,
    ({ send, jobs }, advertised) => {
      send(nativeLogin(), genericJob(advertised, advertised));
      assert.equal(jobs.length, 1, advertised);
      assertFields(jobs[0], { algo: advertised === "kawpow1" ? "kawpow" : advertised, submit_mode: null, submit_result: true }, advertised);
    });

  poolTest("native switching canonicalizes XELIS protocol aliases",
    nativeOptions([ "xelishashv3" ], "xelishashv3"), ({ send, jobs }) => {
      send(nativeLogin(), genericJob("xel/3", "xelis-job", { blob_hex: "00".repeat(112) }));
      assert.deepEqual(jobs.map((j) => j.algo), [ "xelishashv3" ]);
    });

  poolCases("unadvertised and conflicting native markers fail before set_job",
    ([ algos ]) => nativeOptions(algos), [
      ...[ "astrobwt/v2", "ethash", "flex" ].map((algo) => [[ "rx/0" ], nativeLogin(), genericJob(algo, algo), algo ]),
      [[ "rx/0", "kawpow" ], nativeLogin([ "mo-native" ]), { ...genericJob("kawpow", "conflict"), algo: "rx/0" }],
    ], (ctx, [ , login, job, label ]) => { ctx.send(login, job); assertPoolClosed(ctx, 0, label); });

  poolTest("a malformed negotiated notify closes instead of retaining its new family",
    nativeOptions([ "rx/0", "kawpow" ]), (ctx) => {
      ctx.send(loginResult({ id: "worker", algo: "rx/0", extensions: [ "mo-native" ]}), genericJob("rx/0", "initial"),
        { method: "mining.notify", algo: "kawpow1", params: [ "bad", "not-a-header", SEED, TARGET, true, 100 ]});
      assertPoolClosed(ctx, 1);
      assertFields(ctx.poolConfig, { job_algo: undefined, inferred_protocol: undefined });
    });
});

describe("MoneroOcean split logins and Pearl jobs", () => {
  const PEARL_HEADER = "ab".repeat(76), PEARL_TARGET = "0000ffff" + "f".repeat(56);
  const pearlNotify = (jobId, { algo = "pearlhash", header = PEARL_HEADER } = {}) => ({
    method: "mining.notify", id: null, ...(algo ? { algo } : {}),
    params: { header, job_id: jobId, target: PEARL_TARGET, cert_version: 3, proof_encodings: [ "none", "gzip" ]},
  });
  const etchashMessages = (jobId) => [
    { method: "mining.set_difficulty", algo: "etchash", id: null, params: [ 2 ]},
    { method: "mining.notify", algo: "etchash", id: null, params: [ jobId, SEED, HEADER, true ]},
  ];
  const submitShare = (send, params, result, error = null) => {
    pool.pool_write(0, { jsonrpc: "2.0", id: 3, method: "mining.submit", params });
    send({ id: 3, jsonrpc: "2.0", error, result });
  };
  const autoOptions = (algos = [ "etchash", "pearlhash" ]) => nativeOptions(algos, null);
  const families = (jobs) => jobs.map((job) => [ job.algo, job.submit_mode, job.job_id ]);

  poolTest("a bare Pearl login accepts tagged Pearl and Etchash jobs on one connection",
    autoOptions(), ({ send, poolConfig, jobs }) => {
      send(loginResult(true));
      assertProperties(poolConfig, { logged_in: true, last_job: null });
      assert.ok(poolConfig.first_job_timer);
      send(pearlNotify("p1"));
      submitShare(send, { job_id: "p1" }, { status: "OK" });
      send(setExtraNonce("abcd", 6, "etchash"), ...etchashMessages("e1"));
      submitShare(send, { job_id: "e1" }, true);
      send(pearlNotify("p2"));
      assert.deepEqual(families(jobs), [[ "pearlhash", "pearlhash", "p1" ], [ "etchash", "eth", "e1" ], [ "pearlhash", "pearlhash", "p2" ]]);
      assert.equal(jobs[0]?.pearlhash_base_target, PEARL_TARGET);
      assert.equal(jobs[1]?.nonce, "abcd000000000000");
      assertFields(poolConfig, { good_shares: 2, bad_shares: 0 });
    });

  poolTest("a native Etchash split login switches to a tagged Pearl job and back",
    autoOptions(), ({ send, poolConfig, jobs }) => {
      send(nativeLogin(native, { algo: "etchash", extra_nonce: "abcd" }));
      assert.equal(poolConfig.last_job, null);
      send(...etchashMessages("e1"));
      submitShare(send, { job_id: "e1" }, true);
      send(pearlNotify("p1"));
      submitShare(send, { job_id: "p1" }, { status: "OK" });
      send(setExtraNonce("abce", 6, "etchash"), ...etchashMessages("e2"));
      submitShare(send, [ "e2" ], null, { code: -1, message: "Low difficulty share" });
      assert.deepEqual(families(jobs), [[ "etchash", "eth", "e1" ], [ "pearlhash", "pearlhash", "p1" ], [ "etchash", "eth", "e2" ]]);
      assert.equal(jobs[0]?.nonce, "abcd000000000000");
      assert.equal(jobs[2]?.nonce, "abce000000000000");
      assertFields(poolConfig, { good_shares: 2, bad_shares: 1 });
    });

  test("embedded login jobs are unchanged when Pearl is advertised", async () => {
    await withConnectedPool(autoOptions([ "rx/0", "pearlhash" ]), ({ send, jobs }) => {
      send(loginResult({ id: "worker", algo: "rx/0", status: "OK", extensions: native,
        job: genericJob("rx/0", "rx").params }), pearlNotify("p1"));
      assert.deepEqual(families(jobs), [[ "rx/0", null, "rx" ], [ "pearlhash", "pearlhash", "p1" ]]);
    });
    await withConnectedPool(autoOptions(), ({ send, jobs }) => {
      send(loginResult({ id: "worker", algo: "pearlhash", status: "OK", extensions: [ "mo-native" ],
        job: { job_id: "p0", header: PEARL_HEADER, target: PEARL_TARGET }}));
      assert.deepEqual(families(jobs), [[ "pearlhash", "pearlhash", "p0" ]]);
    });
  });

  poolTest("a tagged Pearl job for an unadvertised algorithm closes the pool without a job",
    autoOptions([ "etchash" ]), (ctx) => { ctx.send(loginResult(true), pearlNotify("p1")); assertPoolClosed(ctx, 0); });

  poolTest("an unmarked Pearl notify is not a job and keeps the first-job timeout armed",
    autoOptions(), ({ send, poolConfig, jobs }) => {
      send(loginResult(true), pearlNotify("p1", { algo: "" }));
      assert.ok(jobs.length === 0 && poolConfig.last_job === null && poolConfig.first_job_timer);
    });
});
