"use strict";
const { assertProperties } = require("../common/host-test");

const crypto = require("node:crypto");
const { assert, test, helper, loadMinerWithStubs, withConnectedPool, testSubmit } = require("./support");
const { jobPool, poolCases, noConnectOrJob, assertJob, assertStratumSubmit } = require("../common/logic-win-pool");

const VECTOR_VERSION = "01020304";
const VECTOR_PREVIOUS_HASH = "00112233445566778899aabbccddeeff102132435465768798a9bacbdcedfe0f";
const VECTOR_COINBASE1 = "aa55cc";
const VECTOR_COINBASE2 = "deadc0";
const VECTOR_BRANCH = "ffeeddccbbaa998877665544332211000123456789abcdeffedcba9876543210";
const VECTOR_NTIME = "11223344";
const VECTOR_BITS = "a1b2c3d4";
const VECTOR_EXTRA_NONCE1 = "10203040";
const VECTOR_EXTRA_NONCE2 = "00000000";

const standardNotify = (branches = [], coinbase1 = "00", coinbase2 = "00") =>
  [ "job", "01".repeat(32), coinbase1, coinbase2, branches, "20000000", "1d00ffff", "65000000", true ];

function doubleSha256(data) {
  return crypto.createHash("sha256").update(crypto.createHash("sha256").update(data).digest()).digest();
}

function referenceVectorHeader() {
  let merkle = doubleSha256(Buffer.from(
    VECTOR_COINBASE1 + VECTOR_EXTRA_NONCE1 + VECTOR_EXTRA_NONCE2 + VECTOR_COINBASE2, "hex"
  ));
  merkle = doubleSha256(Buffer.concat([ merkle, Buffer.from(VECTOR_BRANCH, "hex") ]));
  const reverseWord = (value) => Buffer.from(value, "hex").reverse();
  const words = VECTOR_PREVIOUS_HASH.match(/.{8}/g);
  if (!words) { throw new Error("Invalid Verthash previous-hash vector"); }
  return Buffer.concat([
    reverseWord(VECTOR_VERSION),
    Buffer.concat(words.map(reverseWord)),
    merkle,
    reverseWord(VECTOR_NTIME),
    reverseWord(VECTOR_BITS),
    Buffer.alloc(4),
  ]);
}

// Each header comes from a fresh subscription with its own coinbase nonce split.
function verthashJob(params, prefix = "01020304", size = 4, login = "vtc-address.worker") {
  const options = { pool: { login, protocol: "verthash" }, opt: { job: { algo: "verthash" }}};
  return withConnectedPool(options, ({ send, writes, jobs }) => {
    assert.equal(writes[0]?.method, "mining.subscribe");
    send(
      { id: 1, result: [[ "mining.notify", "1" ], prefix, size ], error: null },
      { id: 2, result: true, error: null },
      { id: null, method: "mining.set_difficulty", params: [ 2 ]},
      { id: null, method: "mining.notify", params });
    return assertJob(jobs[0], { nonceoffset: 76, noncebytes: 4, difficulty: 2, extranonce2: "00".repeat(size) });
  });
}

test("Verthash pools build the standard 80-byte Bitcoin header", async () => {
  const job = await verthashJob(standardNotify());
  assert.equal(job.blob?.length, 160);
});

test("Verthash serializes non-palindromic fields in the upstream word order", async () => {
  const job = await verthashJob([
    "vector-job", VECTOR_PREVIOUS_HASH, VECTOR_COINBASE1, VECTOR_COINBASE2,
    [ VECTOR_BRANCH ], VECTOR_VERSION, VECTOR_BITS, VECTOR_NTIME, true,
  ], VECTOR_EXTRA_NONCE1, 4, "vtc-address.vector");
  const actual = Buffer.from(job.blob || "", "hex"), expected = referenceVectorHeader();
  assert.equal(actual.length, 80);
  assert.deepEqual(actual.subarray(0, 36), expected.subarray(0, 36));
  assert.deepEqual(actual.subarray(36, 68), expected.subarray(36, 68));
  assert.deepEqual(actual.subarray(68), expected.subarray(68));
  assertProperties(job, { extranonce2: VECTOR_EXTRA_NONCE2, ntime: VECTOR_NTIME });
});

test("Verthash preserves a zero-length extranonce2", async () => {
  const job = await verthashJob(standardNotify(), "", 0);
  assert.equal(job.extranonce2, "");
});

test("Verthash targets apply the upstream difficulty multiplier", async () => {
  async function targetFor(difficulty, explicitTarget) {
    const miner = await loadMinerWithStubs();
    return miner.getSetJob()({
      algo: "verthash", blob_hex: "00".repeat(80), difficulty, job_id: "target-job",
      ...(explicitTarget === undefined ? {} : { target: explicitTarget }),
    }).target;
  }
  const bitcoinDiff1Target = BigInt("0x00000000ffff0000000000000000000000000000000000000000000000000000");
  const maxTarget = (1n << 256n) - 1n;
  const expectedTarget = (numerator, denominator = 1n, multiplier = 256n) => {
    const target = bitcoinDiff1Target * multiplier * denominator / numerator;
    return (target > maxTarget ? maxTarget : target).toString(16).padStart(64, "0");
  };
  assert.equal(await targetFor(2), expectedTarget(2n));
  assert.equal(await targetFor(2.5), expectedTarget(5n, 2n));
  assert.equal(helper.ethDiff2Target(2n, 256n), expectedTarget(2n));
  assert.equal(await targetFor(1e-100), "f".repeat(64));
  assert.equal(await targetFor(2, "1234"), "0".repeat(60) + "1234");
  assert.equal(helper.ethDiff2Target(2), expectedTarget(2n, 1n, 1n));
});

test("Verthash merkle branches hash identically with or without a 0x prefix", async () => {
  const branch = "ab".repeat(32);
  const buildBlob = async (value) => (await verthashJob(standardNotify([ value ]))).blob || "";
  assert.equal(await buildBlob(branch), await buildBlob("0x" + branch));
});

for (const [ name, cases ] of [
  [ "malformed or oversized merkle branches",
    [ "00".repeat(32), [ "00" ], Array(65).fill("00".repeat(32)) ].map((branches) => standardNotify(branches)) ],
  [ "non-string coinbase fields",
    [[ null, "00" ], [ "00", null ], [ 1, "" ]].map(([ a, b ]) => standardNotify([], a, b)) ],
]) {
  const options = () => ({ ...jobPool({ protocol: "verthash", logged_in: true }, "verthash"), ...noConnectOrJob });
  poolCases("Verthash pools reject " + name, options, cases,
    ({ socket, send, switched }, params, index) => {
      send({ id: null, method: "mining.notify", params });
      assert.equal(socket.destroyed, true, name + " case " + index);
      assert.equal(switched(), true, name + " case " + index);
    });
}

test("Verthash submit uses stored metadata for its current job", async () => {
  const miner = await testSubmit(
    { job_id: "old", submit_mode: "verthash", extranonce2: "00000000", ntime: "65000000" },
    { nonce: "12345678" },
    { inferred_protocol: "echelon" },
  );
  assertStratumSubmit(miner, [ "user", "old", "00000000", "65000000", "12345678" ]);
  const params = miner.poolWrites[0].json.params;
  assert.equal(params[3], miner.global.opt.pools[0].last_job.ntime);
  assert.equal(params[4], "12345678");
});
