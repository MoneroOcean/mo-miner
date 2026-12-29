"use strict";

const {
  test, assert, fs, path, spawnSync, repo, buildCpp, mkdir, native, plainDirectoryTest, plainTempDir, read,
  writeFile,
} = require("./common/host-test");

const vectors = require("./vectors/memory-hard");

const { cppWarnings, expectRun, extractBetween, spawnOk } = require("./common/cpp-source");
const mathSource = path.join(repo, "sycl/hoohash/host-math.c");
const strict = [ "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-builtin" ];
const hostMath = [ "-ldl", "-lpthread", "-Wl,--no-as-needed", "-lm", "-Wl,--as-needed" ];

const compileC = args => spawnOk(process.env["CC"] || "cc", [ "-std=c11", ...strict, ...args ], { encoding: "utf8" });

function canonicalVector() {
  const vector = vectors.find(({ name }) => name.includes("hoohash canonical-host") && name.includes("intensity=1"));
  assert.ok(vector, "canonical HooHash vector is missing");
  return vector;
}

const hostOnly = { skip: process.platform === "win32" };

test.describe("HooHash host verification", { concurrency: false }, () => {
  test("HooHash strict host verifier matches the canonical rejected-case vector", hostOnly, t => {
    const vector = canonicalVector();
    const executable = path.join(plainTempDir(t, "mom-hoohash-host-"), "hoohash-host");
    compileC([ path.join(repo, "tests/reference/hoohash-host.c"), mathSource, ...hostMath, "-o", executable ]);

    spawnOk(executable, [], { encoding: "utf8", input: `${vector.job.blob_hex}\n${vector.expected}\n` },
      "strict HooHash host verifier disagrees with canonical output");
  });

  // The GPU filter is approximate, so a share is valid only because the mining loop recomputes every candidate, and
  // a device mines only after its search kernel passed the device check.
  test("HooHash mining loop checks the device first and returns only nonces whose canonical hash meets the target", hostOnly, t => {
    const temporary = plainTempDir(t, "mom-hoohash-host-");
    const source = read("sycl/hoohash/hoohash.cpp");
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
      const directory = mkdir(path.join(temporary, name));
      writeFile(path.join(directory, "recheck.inc"), recheck);
      const executable = buildCpp(path.join(directory, "hoohash-recheck"), [ "-I", directory, native("hoohash-recheck.cpp") ],
        { flags: [ "-std=c++17", "-O1", ...cppWarnings ], timeout: 0 });
      const run = expectRun(executable, [], { status: failure ? 1 : 0, stderr: failure || undefined, timeout: 20000 });
      if (!failure) {
        assert.match(run.stdout, /^PASS actual-source HooHash host recheck/);
        assert.match(run.stdout, /^failed device check: HooHash GPU filter on gpu1 differs .* 1024 nonces; 0 searches$/m);
      }
    }
  });

  plainDirectoryTest("HooHash GPU filter matches canonical math on host arithmetic", "mom-hoohash-host-", hostOnly, (temporary) => {
    const executable = path.join(temporary, "hoohash-filter"), mathObject = path.join(temporary, "host-math.o");
    const source = read("sycl/hoohash/hoohash.cpp");
    fs.writeFileSync(path.join(temporary, "first.inc"),
      extractBetween(source, "inline uint32_t prepare_first(", "\n// Retain the earliest filter candidate"));
    compileC([ "-c", mathSource, "-o", mathObject ]);
    buildCpp(executable, [ "-I", temporary, native("hoohash-filter.cpp"), mathObject, ...hostMath ],
      { flags: [ "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off", ...cppWarnings ], timeout: 0 });
    function filterCounts(blob, count) {
      const run = spawnSync(executable, [ blob, String(count) ],
        { encoding: "utf8", timeout: count === 1 ? 20000 : 120000 });
      assert.equal(run.error, undefined);
      function differences(filter) {
        const pattern = new RegExp(`^${filter}: (\\d+) of ${count} filter digests differ from canonical math$`, "m");
        const counted = pattern.exec(run.stdout);
        assert.ok(counted, run.stdout + run.stderr);
        return Number(counted[1]);
      }
      const generic = differences("generic"), g21 = differences("G21");
      assert.equal(run.status, generic || g21 ? 1 : 0, run.stdout + run.stderr);
      return { generic, g21 };
    }
    // Q22 rounding moves a row floor or a branch test on about one nonce in 5,000 (18 of 98,304 random nonces); a
    // coarser fixed point or truncated coefficients exceed one in 1,024. Every vector nonce matches.
    const canonical = canonicalVector().job.blob_hex;
    const counts = filterCounts(canonical, 32768);
    assert.ok(counts.generic <= 32, `generic differences: ${counts.generic}`);
    assert.ok(counts.g21 <= 32, `G21 differences: ${counts.g21}`);
    // The filter's division is exact on its whole range, not only on the nonces above.
    expectRun(executable, [ "divide", "4000000" ], { timeout: 60000, stdout: /^0 of 4000000 quotients differ$/m });
    for (const vector of vectors.filter(({ job }) => job.algo === "hoohash")) {
      assert.deepEqual(filterCounts(vector.job.blob_hex, 1), { generic: 0, g21: 0 }, vector.name);
    }
    // The fixture can see a difference: on this nonce a row of linear terms sums exactly to the integer 23900, the
    // reference's FP64 chain rounds just below it, and the filter is known to take the other side.
    const integerRow = "2cb9d9d2cc35304a68ca72d1d1b63dd44c49eed65233c6ea39925d55937787f7e9ed27f5f5b38c66" +
      "86200f1eb089230d6d257129fdb7b9f2116fb9ae60aac3deb551fd2627740b5c741f2722e265edcb";
    assert.deepEqual(filterCounts(integerRow, 1), { generic: 1, g21: 1 });
    // Only the Linux fixture builds the G21 specialization. Its rounding can move a row floor in either direction.
    if (process.platform === "linux") {
      const blob = Buffer.from(canonical, "hex");
      blob.writeBigUInt64LE(4172866530145634458n, 72);
      assert.deepEqual(filterCounts(blob.toString("hex"), 1), { generic: 1, g21: 0 });
      blob.writeBigUInt64LE(4172866530145644602n, 72);
      assert.deepEqual(filterCounts(blob.toString("hex"), 1), { generic: 0, g21: 1 });
    }
  });
});
