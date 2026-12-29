"use strict";

const {
  test, fixtureTest, assert, fs, path, assertProperties, assertRows, assertThrowsEach, readJson, runNode, tempDir,
} = require("./common/host-test");
const { releaseVersion, noticeInput } = require("../scripts/build-release");
const { releaseBuilder, selectAssembly, noticeAssembly, unconfiguredEnv } = require("./common/rest-build-release");

test.describe("Native release notice assembly admission", () => {
  test("optional notice receipts bind the assembled body while body-only inputs remain compatible", t => {
    const root = tempDir(t, "mom-build-release-notice-"), { assembly, input } = noticeAssembly(root);
    const { path: body, sha256 } = assembly.notice;
    assert.deepEqual(noticeInput(input)?.assembly, assembly);
    const bodyOnly = noticeInput({ path: body, sha256 });
    assert.deepEqual(bodyOnly?.data, fs.readFileSync(body));
    assert.equal(bodyOnly?.assembly, undefined);
    assert.throws(() => noticeInput({ ...input, receipt: { ...input.receipt, sha256: "0".repeat(64) }}), /external SHA-256/);
    assert.throws(() => noticeInput({ ...input, path: path.join(root, "unrelated.txt") }), /selected notice body/);
  });

  test("build records the admitted assembly reference and rechecks it after compilation", t => {
    const f = releaseBuilder(t), { assembly } = selectAssembly(f);
    f.run();
    const entry = readJson(f.entry);
    assert.deepEqual(entry.noticeAssembly, assembly);
    assert.deepEqual(entry.notices, { ...assembly.notice, path: path.join(f.output, "THIRD-PARTY-NOTICES.txt") });
  });

  fixtureTest("a source-license change during compilation prevents entrypoint admission", releaseBuilder, (f) => {
    f.state.noticeChanged = selectAssembly(f).source;
    assert.throws(f.run, /hash differs|changed during admission/);
    assert.equal(fs.existsSync(f.entry), false);
  });
});

test.describe("Release command line", { concurrency: false }, () => {
  test("npm development and release entrypoints use native platform dispatchers", () => {
    const scripts = require("../package.json").scripts;
    assertProperties(scripts, { dev: "node scripts/dev.js", "build:release": "node scripts/build-release.js" });
    assert.equal(Object.hasOwn(scripts, "test:deploy"), false);
  });

  test("unknown release arguments, including the retired archive flags, are refused before building", () => {
    const env = unconfiguredEnv();
    for (const args of [[ "--package-only" ], [ "--engineering-archive" ], [ "--engineering-archive", "--clean" ]]) {
      const result = runNode("scripts/build-release.js", args, { timeout: 10000, env });
      assert.equal(result.status, 1, args.join(" "));
      assert.match(result.stderr, /Usage: npm run build:release \[-- --native/);
      assert.equal(result.stdout, "");
    }
  });

  test("release version overrides normalize and reject unsafe values", () => {
    assertRows([ "9.8.7", "v9.8.7", "V9.8.7" ], (version) =>
      assert.equal(releaseVersion({ MOM_RELEASE_VERSION: version }), "9.8.7"));
    assert.equal(releaseVersion({}), require("../package.json").version);
    assertThrowsEach(version => releaseVersion({ MOM_RELEASE_VERSION: version }),
      [ "../9", "v", "9/8", "9'; exit 0", "9\n8", "9\n" ], /Invalid release version/);
  });
});
