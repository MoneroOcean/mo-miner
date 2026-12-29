"use strict";

const { test, assert, fs, path, repo, directoryTest, fixtureTests, plainTempDir, readJson, sha256, testCases,
  writeFile } = require("./common/host-test");
const { dependencyPins, dependencyPinsSha256,
  checkNativeNoticeReview } = require("../scripts/check-native-notices");
const { nativePathSource } = require("../scripts/native-bundle");
const { execFileSync } = require("node:child_process");

// The files dependencyPins() reads from a root; the fixture copies them so a test can change one.
const pinFiles = [ "package-lock.json", "scripts/install-cutlass.sh", "scripts/native-packing-tool.json",
  ...[ "linux-cudart", "windows-host-sdk", "windows-intel-runtime", "windows-cudart", "windows-amdhip" ].map(name => `runtime/${name}.json`) ];

const evidence = [ "runtime/license-evidence/sdk_license.rtf", "runtime/license-evidence/sdk_third_party_notices.rtf" ];
const noticeName = "THIRD-PARTY-NOTICES.txt";
const trackedNotices = () => fs.readFileSync(path.join(repo, noticeName), "utf8");
const noticePin = body => ({ bytes: Buffer.byteLength(body), sha256: sha256(body) });

function copyTracked(root, files) {
  for (const name of files) { writeFile(path.join(root, name), fs.readFileSync(path.join(repo, name))); }
}

function licenseSection(notice, component) {
  const heading = "=".repeat(80) + "\nComponents: ", marker = heading + component + "\n\n", start = notice.indexOf(marker);
  assert.notEqual(start, -1, "tracked notice must include " + component);
  const bodyStart = start + marker.length, end = notice.indexOf("\n" + heading, bodyStart);
  const section = notice.slice(start, end < 0 ? notice.length : end);
  return { section, body: section.slice(marker.length) };
}

function fixture(t) {
  const root = plainTempDir(t, "mom-native-notice-review-"), pins = dependencyPins(), notice = trackedNotices();
  const components = [ ...pins.archives.llvm.licenseMembers.map(({ component }) => component), pins.runtime.linuxCudart.license.noticeComponent ];
  const body = Buffer.from("Reviewed notice fixture\n" + components.map(c => licenseSection(notice, c).section).join("\n"));
  copyTracked(root, [ ...evidence, ...pinFiles ]);
  const noticePath = writeFile(path.join(root, noticeName), body), manifestPath = path.join(root, "runtime/native-notice-review.json");
  const manifest = { version: 2, notice: noticePin(body), buildNode: pins.buildNode.version, dependenciesSha256: dependencyPinsSha256(pins) };
  const save = () => fs.writeFileSync(manifestPath, JSON.stringify(manifest));
  save();
  const review = () => checkNativeNoticeReview(manifestPath, noticePath);
  const reviewRoot = () => checkNativeNoticeReview(manifestPath, noticePath, root);
  return { root, manifestPath, noticePath, body, manifest, review, reviewRoot, save };
}

test.describe("native notice review", () => {
  directoryTest("Git preserves pinned notice and license bytes across clean checkouts", "mom-notice-checkout-", (root) => {
    const files = [ noticeName, ...evidence ];
    const git = (args) => execFileSync("git", [ "-c", "core.autocrlf=true", ...args ], { cwd: root, stdio: "pipe", maxBuffer: 4 << 20 });
    git([ "init", "--quiet", "--object-format=sha1" ]);
    copyTracked(root, [ ".gitattributes", ...files ]);
    git([ "add", "--", ".gitattributes", ...files ]);
    const checkout = path.join(root, "checkout"); fs.mkdirSync(checkout);
    git([ "checkout-index", "--all", "--prefix=" + checkout + path.sep ]);
    for (const file of files) {
      const expected = sha256(fs.readFileSync(path.join(repo, file)));
      assert.equal(sha256(git([ "show", ":" + file ])), expected, "indexed bytes: " + file);
      assert.equal(sha256(fs.readFileSync(path.join(checkout, file))), expected, "checked-out bytes: " + file);
    }
  });

  test("pin snapshot covers exact native-source cohorts and semantic runtime inputs", () => {
    const pins = JSON.parse(JSON.stringify(dependencyPins()));
    assert.deepEqual(Object.keys(pins).sort(), [ "archives", "buildNode", "bundledModules", "cutlass", "git", "nvrtc", "packingTool", "runtime" ]);
    assert.deepEqual(Object.keys(pins.git).sort(), [ "acpp", "compiler", "hermes", "linux", "rocm", "windows" ]);
    assert.equal(pins.nvrtc.linux12_6.cohort, "linux-12.6");
    assert.equal(pins.nvrtc.linux13_3.version, "13.3.33");
    assert.equal(pins.archives.openssl.version, "3.5.9");
    assert.equal(pins.archives.zstd.version, "1.5.7");
    assert.match(pins.buildNode.version, /^v\d+\.\d+\.\d+$/);
    assert.match(pins.buildNode.pathSourceSha256, /^[0-9a-f]{64}$/);
    assert.equal(pins.buildNode.pathSourceSha256, sha256(nativePathSource().source));
    assert.equal(pins.cutlass.version, "v4.6.1");
    assert.equal(pins.cutlass.licenseSha256, "ad1513ca983da737a6843364ad19e8424a56d860736c2da773b8c5be527e1475");
    assert.equal(pins.packingTool.version, "5.2.1");
    assert.equal(pins.packingTool.source.notices.some((row) => row.member.includes("lzma-sdk")), true);
    assert.deepEqual(Object.keys(pins.bundledModules).sort(),
      [ "base64-js", "buffer", "core-js-pure", "events", "ieee754", "safe-buffer", "string_decoder" ]);
    assert.equal(pins.bundledModules["buffer"].version, "6.0.3");
    assert.equal(pins.bundledModules["buffer"].integrity.startsWith("sha512-"), true);
    assert.deepEqual(Object.keys(pins.runtime).sort(), [ "linuxCudart", "windowsAmdhip", "windowsCudart", "windowsHostSdk", "windowsIntelRuntime" ]);
    assert.equal(pins.runtime.linuxCudart.manifest.sha256, "236b051e6c7915a31ed9da369ea74ddb5b0fbf77eb1dffc10640e7ce6ed10257");
    assert.equal(pins.runtime.linuxCudart.archive.sha256, "1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99");
    assert.equal(pins.runtime.linuxCudart.libraries.cudartStatic.sha256, "c5d91439cd095c7c158763ca0ee4968ede70608a1536634f6b2abbf1826f5356");
    assert.equal(pins.runtime.linuxCudart.libraries.culibos.sha256, "5d40c715335829f8c3564255169433efad83802ce456d67821308cbc92bd2122");
    assert.equal(pins.runtime.linuxCudart.license.sha256, "213f2f1cc4bfecd53eb1579edc89d6e3a024ddd2f77413b69b40e2bf3c114d84");
  });

  test("LLVM Clang and LLD attributions match their pinned license members", () => {
    const notices = trackedNotices(), llvm = dependencyPins().archives.llvm;
    assert.ok(notices.includes("Copyright (c) 2007-2019 University of Illinois at Urbana-Champaign."), "Clang NCSA attribution is retained");
    assert.ok(notices.includes("Copyright (c) 2011-2019 by the contributors listed in CREDITS.TXT"), "LLD NCSA attribution is retained");
    assert.deepEqual(llvm.licenseMembers, [
      { component: "LLVM Clang subproject license (llvm-project-21.1.8.src/clang/LICENSE.TXT)",
        member: "llvm-project-21.1.8.src/clang/LICENSE.TXT", sha256: "ebcd9bbf783a73d05c53ba4d586b8d5813dcdf3bbec50265860ccc885e606f47" },
      { component: "LLVM LLD subproject license (llvm-project-21.1.8.src/lld/LICENSE.TXT)",
        member: "llvm-project-21.1.8.src/lld/LICENSE.TXT", sha256: "f7891568956e34643eb6a0db1462db30820d40d7266e2a78063f2fe233ece5a0" },
    ]);
  });

  const reviewTest = fixtureTests({}, fixture);
  reviewTest("matching reviewed bytes and current semantic pins pass", f => {
    const result = f.reviewRoot();
    assert.equal(result.notice.bytes, f.body.length);
    assert.deepEqual(result.dependencies, dependencyPins());
    assert.match(JSON.stringify(result.redistributionEvidence), /"sdkVersion":"10\.0\.26100\.0"/);
  });

  reviewTest("Windows SDK redistribution evidence pins both preserved raw files", f => {
    for (const [ index, name ] of evidence.entries()) {
      const asset = path.join(f.root, name), kind = index ? "third-party notice" : "license";
      fs.unlinkSync(asset);
      assert.throws(f.review, new RegExp("Windows SDK " + kind + " evidence is missing or unreadable"));
      copyTracked(f.root, [ name ]);
      fs.appendFileSync(asset, "changed");
      assert.throws(f.review, new RegExp("Windows SDK " + kind + " evidence differs from its reviewed byte pin"));
      copyTracked(f.root, [ name ]);
    }
  });

  testCases([
    [ "changed notice body is rejected", f => fs.appendFileSync(f.noticePath, "drift\n"), /differ from the reviewed byte pin/ ],
    [ "malformed manifest JSON is rejected", f => fs.writeFileSync(f.manifestPath, "{"), SyntaxError ],
    [ "non-UTF-8 notice bytes are rejected", f => fs.writeFileSync(f.noticePath, Buffer.from([ 0xff, 0xfe ])), /valid UTF-8/ ],
    [ "notice bytes containing NUL are rejected", f => fs.writeFileSync(f.noticePath, Buffer.from([ 0x61, 0, 0x62 ])), /NUL/ ],
  ], (t, change, expected) => {
    const f = fixture(t);
    change(f);
    assert.throws(f.review, expected);
  });

  testCases([
    [ "re-pinning changed LLVM license text does not satisfy its archive-member pin",
      body => body.toString("utf8").replace("Copyright (c) 2007-2019 University of Illinois at Urbana-Champaign.",
        "Copyright (c) 2007-2019 Unreviewed replacement."), /pinned license member: llvm-project-21\.1\.8\.src\/clang\/LICENSE\.TXT/ ],
    [ "re-pinning a non-newline CUDA license suffix does not satisfy its archive-member pin", body => {
      assert.equal(body.at(-1), 0x0a, "fixture ends with the archived CUDA license's source LF");
      return Buffer.concat([ body.subarray(0, -1), Buffer.from("XY") ]);
    }, /pinned license member: cuda_cudart-linux-x86_64-12\.9\.79-archive\/LICENSE/ ],
  ], (t, change, expected) => {
    const f = fixture(t);
    fs.writeFileSync(f.noticePath, change(fs.readFileSync(f.noticePath)));
    f.manifest.notice = noticePin(fs.readFileSync(f.noticePath));
    f.save();
    assert.throws(f.review, expected);
  });

  test("Linux CUDART license member is retained under its reviewed notice heading", t => {
    const { license } = readJson(path.join(repo, "runtime/linux-cudart.json"));
    const { body } = licenseSection(trackedNotices(), license.noticeComponent);
    assert.deepEqual(noticePin(body), { bytes: license.bytes, sha256: license.sha256 });
    assert.doesNotThrow(fixture(t).review);
  });

  reviewTest("one changed byte in any pin file fails the reviewed hash", f => {
    for (const name of pinFiles) {
      const file = path.join(f.root, name), original = fs.readFileSync(file, "utf8");
      // Change one character of the first digest (in the lock: of a bundled package): the file still parses, one pin differs.
      const from = name === "package-lock.json" ? original.indexOf('"node_modules/buffer": {') : 0,
        digest = /(?:[0-9a-f]{64}|sha512-[A-Za-z0-9+/]{20})/.exec(original.slice(from));
      assert.ok(from >= 0 && digest, name + " has a digest to change");
      const at = from + digest.index + digest[0].length - 1, flipped = original[at] === "a" ? "b" : "a";
      fs.writeFileSync(file, original.slice(0, at) + flipped + original.slice(at + 1));
      assert.throws(f.reviewRoot, /dependency pins differ.*reviewed [0-9a-f]{64}, current/, name);
      fs.writeFileSync(file, original);
    }
    assert.doesNotThrow(f.reviewRoot);
  });

  reviewTest("a recorded pin hash that differs fails, and another build Node is named", f => {
    f.manifest.dependenciesSha256 = "0".repeat(64);
    f.save(); assert.throws(f.reviewRoot, /dependency pins differ/);
    f.manifest.dependenciesSha256 = dependencyPinsSha256(dependencyPins()); f.manifest.buildNode = "v0.0.1";
    f.save(); assert.throws(f.reviewRoot, /pins build Node\.js v0\.0\.1; current runtime is v/);
  });

  testCases([
    [ "notice length and digest are both reviewed pins", m => { m.notice.bytes++; }, /reviewed byte pin/ ],
    [ "extra manifest fields are rejected", m => { m.legalComplete = true; } ],
    [ "unsupported manifest version is rejected", m => { m.version = 1; } ],
  ], (t, change, expected = /unsupported schema/) => {
    const f = fixture(t);
    change(f.manifest);
    f.save();
    assert.throws(f.review, expected);
  });

  reviewTest("notice schema rejects additional fields and malformed hashes", f => {
    Reflect.set(f.manifest.notice, "extra", true);
    f.save(); assert.throws(f.review, /unsupported schema/);
    Reflect.deleteProperty(f.manifest.notice, "extra"); f.manifest.notice.sha256 = "A".repeat(64);
    f.save(); assert.throws(f.review, /unsupported schema/);
    f.manifest.notice.sha256 = "a".repeat(64); f.manifest.dependenciesSha256 = "A".repeat(64);
    f.save(); assert.throws(f.review, /unsupported schema/);
    f.manifest.dependenciesSha256 = "a".repeat(64); f.manifest.buildNode = "24.15.0";
    f.save(); assert.throws(f.review, /unsupported schema/);
  });

  reviewTest("relative and non-regular paths are rejected", f => {
    assert.throws(() => checkNativeNoticeReview(f.manifestPath, "relative-notices.txt"), /absolute/);
    assert.throws(() => checkNativeNoticeReview(f.root, f.noticePath), /Invalid or excessive build receipt/);
  });

  reviewTest("missing manifest path does not fall back to another review", f => {
    const missing = path.join(f.root, "missing.json");
    assert.throws(() => checkNativeNoticeReview(missing, f.noticePath), /ENOENT/);
  });

  reviewTest("executable notice files are rejected", (f, t) => {
    if (process.platform === "win32") { t.skip("Windows does not expose POSIX executable mode bits"); return; }
    fs.chmodSync(f.noticePath, 0o744);
    assert.throws(f.review, /non-executable/);
  });

  reviewTest("symlinked parent paths are rejected for metadata and notice files", (f, t) => {
    if (process.platform === "win32") { t.skip("Directory symlinks may require elevated Windows privileges"); return; }
    const alias = path.join(f.root, "alias"); fs.symlinkSync(f.root, alias, "dir");
    assert.throws(() => checkNativeNoticeReview(path.join(alias, "runtime", path.basename(f.manifestPath)), f.noticePath), /canonical absolute path/);
    assert.throws(() => checkNativeNoticeReview(f.manifestPath, path.join(alias, path.basename(f.noticePath))), /symlink/);
  });
});
