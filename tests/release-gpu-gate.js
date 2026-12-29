"use strict";

const { test, assert, fs, path, spawnSync, assertProperties, plainTempDir } = require("./common/host-test");
const { ratePasses, unpackReleaseArchive } = require("../scripts/check-release-gpu");
const { fileHash } = require("../scripts/build-source-inputs");

test("ratePasses rejects 0 H/s when a README cell exists and enforces minShare", () => {
  const ok = (value) => ({ status: "ok", samples: [{ value, unit: "H/s", value_per_second: value }]});
  const zero = ratePasses(ok(0), { value: 100 }, 0.97);
  assertProperties(zero, { passed: false, share: 0 });
  assert.equal(ratePasses(ok(96), { value: 100 }, 0.97).passed, false);
  assert.equal(ratePasses(ok(97), { value: 100 }, 0.97).passed, true);
  assert.equal(ratePasses(ok(10), undefined, 0.97).passed, true);
});

test("the GPU release gate runs only the published archive with exactly its two members", (t) => {
  if (process.platform !== "linux") { t.skip("the gate unpacks the Linux .tgz on Linux"); return; }
  const temp = plainTempDir(t, "mom-release-gpu-test-");
  const input = path.join(temp, "input");
  fs.mkdirSync(input);
  fs.writeFileSync(path.join(input, "mom"), "#!/bin/sh\n", { mode: 0o755 });
  fs.writeFileSync(path.join(input, "THIRD-PARTY-NOTICES.txt"), "notices\n");
  fs.writeFileSync(path.join(input, "extra"), "extra\n");
  const publish = (name, members) => {
    const archive = path.join(temp, name);
    assert.equal(spawnSync("tar", [ "-czf", archive, "-C", input, ...members ]).status, 0);
    fs.writeFileSync(archive + ".sha256", fileHash(archive) + "  " + name + "\n");
    return archive;
  };
  const stage = () => fs.mkdtempSync(path.join(temp, "stage-"));

  const archive = publish("mom-v1-lin.tgz", [ "mom", "THIRD-PARTY-NOTICES.txt" ]);
  assert.equal(unpackReleaseArchive(archive, stage()).sha256, fileHash(path.join(input, "mom")));
  fs.writeFileSync(archive + ".sha256", "0".repeat(64) + "  mom-v1-lin.tgz\n");
  assert.throws(() => unpackReleaseArchive(archive, stage()), /does not match its published/);
  const extra = publish("mom-v2-lin.tgz", [ "mom", "THIRD-PARTY-NOTICES.txt", "extra" ]);
  assert.throws(() => unpackReleaseArchive(extra, stage()), /must hold exactly mom and THIRD-PARTY-NOTICES.txt/);
});
