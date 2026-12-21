"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const test = require("node:test");

const vectors = require("./vectors/memory-hard");

const root = path.join(__dirname, "..");
const strict = [ "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-builtin" ];
const hostMath = [ "-ldl", "-lpthread", "-Wl,--no-as-needed", "-lm", "-Wl,--as-needed" ];

/** @param {string} source @param {string} start @param {string} end */
function extractBetween(source, start, end) {
  const first = source.indexOf(start);
  const last = source.indexOf(end, first);
  assert.ok(first >= 0 && last > first, start);
  return source.slice(first, last);
}

/** @param {import("node:test").TestContext} t */
function temporaryDirectory(t) {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), "mom-hoohash-host-"));
  t.after(() => fs.rmSync(temporary, { recursive: true, force: true }));
  return temporary;
}

/** @param {string} compiler @param {string[]} args */
function compile(compiler, args) {
  const result = spawnSync(process.env[compiler === "cc" ? "CC" : "CXX"] || compiler, args, { encoding: "utf8" });
  assert.equal(result.status, 0, result.error?.message || result.stderr);
}

function canonicalVector() {
  const vector = vectors.find(({ name }) => name.includes("hoohash canonical-host") && name.includes("intensity=1"));
  assert.ok(vector, "canonical HooHash vector is missing");
  return vector;
}

test.describe("HooHash host verification", { concurrency: false }, () => {
  test("HooHash strict host verifier matches the canonical rejected-case vector", {
    skip: process.platform === "win32",
  }, (t) => {
    const vector = canonicalVector();
    const executable = path.join(temporaryDirectory(t), "hoohash-host");
    compile("cc", [ "-std=c11", ...strict, path.join(root, "tests/reference/hoohash-host.c"),
      path.join(root, "sycl/hoohash/host-math.c"), ...hostMath, "-o", executable ]);

    const verify = spawnSync(executable, [],
      { encoding: "utf8", input: `${vector.job.blob_hex}\n${vector.expected}\n` });
    assert.equal(verify.status, 0, "strict HooHash host verifier disagrees with canonical output");
  });

  // The GPU filter is approximate, so a share is valid only because the mining loop recomputes every candidate, and
  // a device mines only after its search kernel passed the device check.
  test("HooHash mining loop checks the device first and returns only nonces whose canonical hash meets the target", {
    skip: process.platform === "win32",
  }, (t) => {
    const temporary = temporaryDirectory(t);
    const source = fs.readFileSync(path.join(root, "sycl/hoohash/hoohash.cpp"), "utf8");
    const loop = extractBetween(source, "  // A mis-lowered search kernel would report the full rate", "\n}\n");
    const accept = "    if (mom_meets_target_le(hash, target)) {\n", check = "  if (is_test || !state.filter_checked) {\n";
    assert.ok(loop.includes(accept) && loop.includes(check) && loop.trimEnd().endsWith("return hits;"));
    // Without its target test or its device check the loop must fail the fixture, which proves that the fixture
    // depends on each.
    for (const { name, recheck, failure } of [
      { name: "verified", recheck: loop, failure: null },
      { name: "unverified", recheck: loop.replace(accept, "    if (mom_meets_target_le(hash, target) || true) {\n"),
        failure: /does not carry a canonical hash that meets the target/ },
      { name: "unchecked", recheck: loop.replace(check, "  if (is_test) {\n"),
        failure: /mining started without the device check/ },
    ]) {
      const directory = path.join(temporary, name);
      const executable = path.join(directory, "hoohash-recheck");
      fs.mkdirSync(directory);
      fs.writeFileSync(path.join(directory, "recheck.inc"), recheck);
      compile("c++", [ "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-I", directory,
        path.join(root, "tests/native/hoohash-recheck.cpp"), "-o", executable ]);
      const run = spawnSync(executable, [], { encoding: "utf8", timeout: 20000 });
      assert.equal(run.error, undefined);
      assert.equal(run.status, failure ? 1 : 0, name + ": " + run.stdout + run.stderr);
      if (failure) {
        assert.match(run.stderr, failure);
      } else {
        assert.match(run.stdout, /^PASS actual-source HooHash host recheck/);
        assert.match(run.stdout, /^failed device check: HooHash GPU filter on gpu1 differs .* 1024 nonces; 0 searches$/m);
      }
    }
  });

  test("HooHash GPU filter matches canonical math on host arithmetic", {
    skip: process.platform === "win32",
  }, (t) => {
    const temporary = temporaryDirectory(t);
    const executable = path.join(temporary, "hoohash-filter"), mathObject = path.join(temporary, "host-math.o");
    const source = fs.readFileSync(path.join(root, "sycl/hoohash/hoohash.cpp"), "utf8");
    fs.writeFileSync(path.join(temporary, "first.inc"),
      extractBetween(source, "inline uint32_t prepare_first(", "\n// Retain the earliest filter candidate"));
    compile("cc", [ "-std=c11", ...strict, "-c", path.join(root, "sycl/hoohash/host-math.c"), "-o", mathObject ]);
    compile("c++", [ "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
      "-I", temporary, path.join(root, "tests/native/hoohash-filter.cpp"), mathObject, ...hostMath, "-o", executable ]);
    const run = spawnSync(executable, [ canonicalVector().job.blob_hex, "8192" ],
      { encoding: "utf8", timeout: 120000 });
    assert.equal(run.error, undefined);
    assert.equal(run.status, 0, run.stdout + run.stderr);
    assert.match(run.stdout, /^0 of 49152 filter digests differ from canonical math$/m);
    // The fixture can see a difference: on this nonce a row of linear terms sums exactly to the integer 23900, the
    // reference's FP64 chain rounds just below it, and the filter is known to take the other side.
    const integerRow = "2cb9d9d2cc35304a68ca72d1d1b63dd44c49eed65233c6ea39925d55937787f7e9ed27f5f5b38c66" +
      "86200f1eb089230d6d257129fdb7b9f2116fb9ae60aac3deb551fd2627740b5c741f2722e265edcb";
    const differing = spawnSync(executable, [ integerRow, "1" ], { encoding: "utf8", timeout: 20000 });
    assert.equal(differing.error, undefined);
    assert.equal(differing.status, 1, differing.stdout + differing.stderr);
    assert.match(differing.stdout, /^6 of 6 filter digests differ from canonical math$/m);
  });
});
