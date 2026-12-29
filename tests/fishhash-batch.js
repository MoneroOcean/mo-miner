"use strict";

const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const policy = require("../compiler-policy");
const { hashTests } = require("./vectors");
const { runWorker } = require("./common/rest-worker");

const vendor = process.env["MOM_GPU_BACKEND"] || "";
const root = path.join(__dirname, "..");

function miningJob({ job }, id) {
  const fields = Object.fromEntries(Object.entries(job).map(([ key, value ]) => [ key, String(value) ]));
  return {
    ...fields, dev: "gpu1", backend: policy.selection(job.algo, vendor, process.platform)?.backend || "sycl",
    target: "f".repeat(64), pool_id: "offline", worker_id: "offline", job_id: id, job_token: id,
  };
}

// Opt-in full-DAG test: run through development container with one vendor selected. One-nonce vectors cannot detect
// lanes overwriting the leader's nonce with the original header during a mining batch. Autolykos2 runs the same check:
// a mined batch goes through the precomputed table and the split index/search kernels, which its one-nonce vector
// (table-free test path) never executes.
async function checkBatch(core, definition) {
  const { algo, blob_hex, nonceoffset } = definition.job;
  assert.equal(typeof blob_hex, "string");
  const header = Buffer.from(String(blob_hex), "hex");
  const offset = Number(nonceoffset);
  assert.ok(Number.isInteger(offset) && offset >= 0 && offset + 8 <= header.length);
  header.fill(0, offset, offset + 8);
  const job = {
    ...miningJob(definition, "nonce-batch"), intensity: "32", blob_hex: header.toString("hex"), nonce: "0".repeat(16),
  };
  let phase = "mining", seen = 0, expected = "";
  await runWorker(core, {
    steps: [[ "job", job ]], waitForClose: true,
    timeoutMs: 12 * 60 * 1000, timeoutMessage: "Nonce-batch validation timed out",
    onEvent(name, values, { send, close }) {
      if (name === "error") { throw new Error("Native nonce-batch worker reported an error"); }
      if (phase === "mining" && name === "result") {
        const nonceHex = values["nonce"];
        const hash = values["hash"];
        assert.ok(nonceHex && /^[0-9a-f]{16}$/i.test(nonceHex), "Missing or invalid mining nonce");
        assert.ok(hash && /^[0-9a-f]{64}$/i.test(hash), "Missing or invalid mining hash");
        const nonce = BigInt("0x" + nonceHex);
        if (nonce % 32n === 0n) {
          if (++seen >= 8) { throw new Error("No noninitial batch candidate was observed"); }
          return;
        }
        expected = hash;
        const candidate = Buffer.from(header);
        if (algo === "fishhash" && header.length === 180) {
          candidate.writeBigUInt64BE(nonce, offset);
        } else {
          candidate.writeBigUInt64LE(nonce, offset);
        }
        phase = "scalar";
        send("pause");
        send("test", {
          ...job, intensity: "1", blob_hex: candidate.toString("hex"),
          nonce: nonceHex, target: "0".repeat(64),
        });
      } else if (phase === "scalar" && name === "test") {
        if (values["result"] !== expected) { throw new Error("Batch/scalar digest mismatch"); }
        phase = "closing";
        close();
      }
    },
    onComplete() { assert.equal(phase, "closing", "Worker closed before scalar verification"); },
  });
  console.log(`NONCE_BATCH_LAYOUT algo=${algo} header_bytes=${header.length} scalar_match=true`);
}

// Unequal batches (dc9557d4): a single-blob worker searches [batch_offset, batch_offset + batch) of every round of
// batch_stride counters. Worker 1 of 2 at batch 2, offset 3 and stride 5 from counter ...f6 searches f9 fa, then fe ff,
// and ends at the last counter, whose QPoW vector fixes its hash. thread_id * batch and thread_num * batch would give
// f8 f9 fc fd instead.
async function checkSlice(core, definition) {
  const [ hash, mixHash ] = String(definition.expected).split(" ");
  const job = miningJob(definition, "nonce-slice");
  Object.assign(job, {
    intensity: "2", blob_hex: job["blob_hex"]?.slice(0, 128) + "00".repeat(8), nonce: "fffffffffffffff6",
    thread_id: "1", thread_num: "2", batch_offset: "3", batch_stride: "5",
  });
  const results = [];
  await runWorker(core, {
    steps: [[ "job", job ]], waitForClose: true,
    timeoutMs: 5 * 60 * 1000, timeoutMessage: "Nonce-slice validation timed out",
    onEvent(name, values, { close }) {
      if (name === "result") {
        results.push(values);
      } else if (name === "last_nonce") {
        assert.equal(values["nonce"], "ffffffffffffffff");
        close();
      } else if (name === "error" && values["message"] !== "Nonce overflow") {
        throw new Error("Native nonce-slice worker reported " + JSON.stringify(values));
      }
    },
    onComplete({ isClosed }) { assert.ok(isClosed(), "Worker closed before its last nonce"); },
  });
  assert.deepEqual(results.map((values) => values["nonce"]).sort(),
    [ "fffffffffffffff9", "fffffffffffffffa", "fffffffffffffffe", "ffffffffffffffff" ]);
  const last = results.find((values) => values["nonce"] === "ffffffffffffffff");
  assert.equal(last?.["hash"], hash);
  assert.equal(last?.["mix_hash"], mixHash);
  console.log("NONCE_SLICE algo=qpow counters=f9,fa,fe,ff");
}

if (process.argv[2] === "--worker") {
  (async () => {
    const autolykos = process.argv[3] === "autolykos2";
    assert.equal(process.env["MOM_FISHHASH_FULL_TEST"], undefined);
    if (!autolykos) { assert.equal(process.env["MOM_FISHHASH_COOP"], "1"); }
    const nativePath = process.env["MOM_NATIVE_PATH"];
    assert.ok(nativePath, "No worker selected");
    const core = require(nativePath);
    if (process.argv[3] === "qpow") {
      const last = hashTests.filter(({ job }) => job.algo === "qpow").at(-1);
      assert.ok(last && String(last.job.blob_hex).endsWith("ffffffffffffffff"), "Expected the last QPoW counter vector");
      await checkSlice(core, last);
      return;
    }
    const algos = autolykos ? [ "autolykos2" ] : [ "fishhash", "karlsenhashv2" ];
    const vectors = hashTests.filter(({ job }) => algos.includes(job.algo));
    assert.equal(vectors.length, autolykos ? 1 : 3,
      autolykos ? "Expected the Autolykos2 header" : "Expected both FishHash headers and the Karlsen header");
    for (const definition of vectors) { await checkBatch(core, definition); }
    console.log(`NONCE_BATCH_COMPLETE layouts=${vectors.length}`);
  })().catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
} else {
  test.describe("FishHash/Karlsen/Autolykos2 mining batches and QPoW worker slices", { concurrency: false }, () => {
    test("FishHash/Karlsen/Autolykos2 mining batches match the independent scalar path; QPoW searches its worker slice", () => {
      assert.ok([ "intel", "nvidia", "amd" ].includes(vendor), "Set MOM_GPU_BACKEND to one GPU vendor");
      const base = { ...process.env, MOM_COMPILER_POLICY_STRICT: "1", MOM_FISHHASH_COOP: "1" };
      delete base["MOM_NATIVE_PATH"];
      delete base["MOM_NATIVE_PATH_LAUNCHER_DEFAULT"];
      delete base["MOM_NATIVE_DIR"];
      // Mining uses the full DAG; test mode uses its independent scalar/light-cache oracle.
      // Set flags before loading the addon, including on Windows where CRT getenv is separate.
      delete base["MOM_FISHHASH_FULL_TEST"];
      for (const algo of [ "fishhash", "autolykos2", "qpow" ]) {
        const env = { ...base, ...policy.workerEnv(algo, base) };
        assert.ok(env["MOM_NATIVE_PATH"] && fs.existsSync(env["MOM_NATIVE_PATH"]), algo + " worker is missing");
        const result = spawnSync(process.execPath, [ __filename, "--worker", algo ],
          { cwd: root, env, stdio: "inherit" });
        if (result.error) { throw result.error; }
        assert.equal(result.signal, null, "Nonce-batch child did not exit naturally");
        assert.equal(result.status, 0, algo + " nonce-batch scalar comparison failed");
      }
    });
  });
}
