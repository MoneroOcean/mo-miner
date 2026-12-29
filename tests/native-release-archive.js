"use strict";

const { test, testRows, assert, fs, path, assertFields, assertThrowsEach, editJson, mkdir, mockEnv, readJson,
  sha256, writeFile, writeJson } = require("./common/host-test");
const { setTimeout: delay } = require("node:timers/promises");
const { packageNativeRelease } = require("../scripts/package-native-release");
const { fileHash } = require("../scripts/build-source-inputs");
const { auditNativeRelease } = require("../scripts/check-native-release");
const { noticeAssembly, fileBinding, archiveCandidate, noticeName } = require("./common/rest-build-release");

const skipLinuxCandidateArchives = process.platform !== "linux" && "Linux candidate archives require ELF and POSIX executable metadata";
const fixtureAudit = (raw, target) => { assert.equal(target, "linux"); assert.ok(fs.statSync(raw).isFile()); };
const auditArchive = (f, archivePath) => auditNativeRelease(f.entry, { archive: { path: archivePath, tool: f.tool }, spawn: f.spawn, audit: fixtureAudit });

// The standalone packager accepts only the magic bytes. Archive audits need full provenance.
const fixture = (t, windows = process.platform === "win32") => archiveCandidate(t, windows ? "win32" : "linux", { minimal: true });
const candidateFixture = (t, options) => archiveCandidate(t, "linux", options);

function latePackageInputs(t, f, notices = writeFile(path.join(f.root, "draft", noticeName), "Reviewed final notice fixture.\n", 0o644)) {
  const output = path.join(path.dirname(f.root), path.basename(f.root) + "-late-package");
  t.after(() => fs.rmSync(output, { recursive: true, force: true }));
  return { output, notices };
}

function assembledFixture(t, { late = false } = {}) {
  const f = candidateFixture(t);
  const { source, receipt, assembly: binding } = late
    ? noticeAssembly(f.root, "late fixture", "Late reviewed license text.\n") : noticeAssembly(f.root);
  if (late) {
    return { f, source, binding, inputs: { ...latePackageInputs(t, f, binding.notice.path), receipt }};
  }
  fs.copyFileSync(binding.notice.path, f.notice);
  f.receipt.notices = fileBinding(f.notice);
  f.receipt.noticeAssembly = binding;
  f.write();
  return { f, source, binding };
}

test.describe("Standalone native release archives", () => {
  function rejectEach(t, cases, check) {
    for (const [ setup, match, verify ] of cases) {
      const f = fixture(t); setup(f); f.write();
      assert.throws(f.run, match);
      check(f);
      if (verify) { verify(f); }
    }
  }

  for (const windows of [ false, true ]) {
    test(`${windows ? "Windows" : "Linux"} ships its executable and data-only notices with exact restored bytes`, {
      skip: !windows && process.platform === "win32" && "Linux archive validation requires POSIX executable metadata",
    }, t => {
      const f = fixture(t, windows), r = f.run(), name = windows ? "mom.exe" : "mom";
      assert.deepEqual(r.members, [ name, noticeName ]); assert.equal(r.exactOriginalBytes, true); assert.equal(r.publicationQualified, false);
      assert.deepEqual(r.notices, fileBinding(f.notice));
      assert.equal(r.archive.path, path.join(f.root, "mom-v0.9.4-" + (windows ? "win.zip" : "lin.tgz")));
      assert.equal(fileHash(r.archive.path), r.archive.sha256); assert.equal(fileHash(f.binary), r.executable.sha256);
      assert.equal(f.calls[0]?.args.includes("--mtime=1980-01-01 00:00:00 UTC"), !windows);
      assert.equal(f.calls.length, 3); assert.deepEqual(f.calls[0]?.args.slice(-4), [ "--format=" + (windows ? "zip" : "gnutar"), "--", name, noticeName ]);
      assert.equal(fs.readdirSync(f.root).some(n => n.startsWith(".package-native-")), false);
    });
  }
  test("SDK files, Node, logs and libraries beside the image never enter archive arguments", t => {
    const f = fixture(t), excluded = [ "node", "mom.node", "libsycl.so", "compiler.exe", "secret.json" ];
    for (const name of excluded) { writeFile(path.join(f.root, name), "not shipped"); }
    f.run(); assert.deepEqual(f.calls[0]?.args.slice(-3), [ "--", f.name, noticeName ]);
    assert.equal(f.calls[0]?.args.some(value => excluded.includes(value)), false);
  });
  test("existing outputs, invalid labels, relative paths, and tampered inputs fail before archive commands", t => {
    const setNotice = (f, data) => { f.receipt.notices = fileBinding(writeFile(f.notice, data)); };
    const symlink = file => { fs.renameSync(file, file + ".actual"); fs.symlinkSync(file + ".actual", file); };
    rejectEach(t, [
      [ f => writeFile(f.archive, "preserve"), /already exists/, f => assert.equal(fs.readFileSync(f.archive, "utf8"), "preserve") ],
      [ f => writeFile(path.join(f.root, "native-package.json"), "preserve"), /already exists/ ],
      [ f => { f.receipt.artifact.sha256 = "0".repeat(64); }, /bind/ ],
      [ f => { f.receipt.artifact.bytes++; }, /bind/ ],
      [ f => { f.receipt.artifact.path += ".other"; }, /bind/ ],
      [ f => { f.receipt.artifact = fileBinding(writeFile(f.binary, "node archive")); }, /format differs/ ],
      [ f => Reflect.deleteProperty(f.receipt, "notices"), /receipt does not bind its notices/ ],
      [ f => { f.receipt.notices.path = path.join(f.root, "other.txt"); }, /receipt does not bind its notices/ ],
      [ f => { f.receipt.notices.sha256 = "0".repeat(64); }, /receipt does not bind its notices/ ],
      [ f => fs.unlinkSync(f.notice), /notice/ ],
      [ f => setNotice(f, Buffer.from([ 0x61, 0x00, 0x62 ])), /NUL/ ],
      [ f => setNotice(f, Buffer.from([ 0xff ])), /UTF-8/ ],
      [ f => setNotice(f, Buffer.alloc((8 << 20) + 1, 0x61)), /notice/ ],
      [ f => { writeFile(f.notice, Buffer.from([ 0xf0, 0x90, 0x80 ])); f.receipt.notices = { path: f.notice, bytes: 3, sha256: sha256("\ufffd") }; }, /UTF-8/ ],
      ...(process.platform === "win32" ? [] : [
        [ f => symlink(f.notice), /notice/ ],
        [ f => fs.chmodSync(f.notice, 0o755), /notice/ ],
        [ f => symlink(f.binary), /bind/ ],
      ]),
    ], f => assert.equal(f.calls.length, 0));
    const f = fixture(t);
    assertThrowsEach(version => packageNativeRelease(f.entry, f.tool, version, f.spawn), [ "", "../outside", "0.9.4/other", "0.9.4\n", "0.9.4;echo bad" ], /release version/);
    assert.throws(() => packageNativeRelease("relative", f.tool, "0.9.4", f.spawn), /absolute/);
    assert.throws(() => packageNativeRelease(f.entry, "cmake", "0.9.4", f.spawn), /absolute/);
    assert.equal(f.calls.length, 0);
  });
  test("unexpected members, altered extraction, raced inputs, and failed stages never publish a package", t => {
    rejectEach(t, [
      [ f => { f.state.listing.push("libsycl.so"); }, /contain only/, f => assert.equal(f.calls.length, 2) ],
      [ f => { f.state.corrupt = "binary"; }, /changed executable bytes/ ],
      [ f => { f.state.corrupt = "notice"; }, /changed notice bytes/ ],
      ...(process.platform === "win32" ? [] : [[ f => { f.state.corrupt = "mode"; }, /notice/ ]]),
      ...[ "entry", "tool", "notice" ].map(k => [ f => { f.state.edit = f[k]; }, k === "notice" ? /notice/ : /inputs changed/ ]),
      [ f => { f.state.fail = f.windows ? "cf" : "czf"; }, /stage failed: create/,
        f => assert.ok(f.calls.length === 1 && fs.readdirSync(f.root).some(n => n.startsWith(".package-native-"))) ],
    ], f => assert.ok(!fs.existsSync(f.archive) && !fs.existsSync(path.join(f.root, "native-package.json"))));
  });

  test.describe("Linux candidate archive admission", { skip: skipLinuxCandidateArchives }, () => {
    test("late notice packaging preserves the admitted candidate and v2 archive admission binds both notices", t => {
      const f = candidateFixture(t), inputs = latePackageInputs(t, f);
      const entryHash = fileHash(f.entry), binaryHash = fileHash(f.binary), oldNotices = fileBinding(f.notice);
      f.state.captureModes = true;
      const oldUmask = process.umask(0o077); let packaged;
      try { packaged = f.run(inputs); } finally { process.umask(oldUmask); }
      assert.equal(packaged.version, 2); assert.equal(packaged.entryHash, entryHash);
      assertFields(packaged, { originNotices: oldNotices, members: [ "mom", noticeName ]}); assert.equal(packaged.publicationQualified, false);
      assert.equal(fileHash(f.entry), entryHash); assert.equal(fileHash(f.binary), binaryHash); assert.equal(fileHash(f.notice), oldNotices.sha256);
      assert.equal(fileHash(path.join(inputs.output, noticeName)), fileHash(inputs.notices));
      assert.deepEqual(f.state.stagedModes, [ fs.statSync(f.binary).mode & 0o777, 0o644 ]);
      assert.equal(fs.statSync(path.join(inputs.output, noticeName)).mode & 0o777, 0o644);
      const checked = auditArchive(f, packaged.archive.path);
      assert.equal(checked.archiveChecked, true); assert.equal(checked.sha256, binaryHash); assert.equal(checked.publicationQualified, false);
    });
    test("normal packaging re-admits notice source proof and rejects tampered assembly receipts or candidate bindings", t => {
      const { f, source, binding } = assembledFixture(t), packaged = f.run(), packagePath = path.join(f.root, "native-package.json");
      assert.deepEqual(packaged.noticeAssembly, binding);
      fs.unlinkSync(source); fs.unlinkSync(binding.receiptPath);
      const checked = auditArchive(f, packaged.archive.path);
      assert.equal(checked.archiveChecked, true); assert.equal(checked.sha256, fileHash(f.binary));
      assert.deepEqual(readJson(packagePath).noticeAssembly, binding);
      editJson(packagePath, rec => { rec.noticeAssembly.fingerprint = "0".repeat(64); });
      assert.throws(() => auditArchive(f, packaged.archive.path), /does not bind the selected candidate/);

      const { f: tampered } = assembledFixture(t);
      tampered.receipt.noticeAssembly.receiptSha256 = "0".repeat(64); tampered.write();
      assert.throws(tampered.run, /external SHA-256/); assert.equal(tampered.calls.length, 0);
    });
    testRows("late notice overrides inherit proof only when bytes still match", [ false, true ], (sameBytes, t) => {
      const { f, binding } = assembledFixture(t), inputs = latePackageInputs(t, f);
      if (sameBytes) { fs.copyFileSync(f.notice, inputs.notices); }
      const packaged = f.run(inputs);
      if (sameBytes) { assert.deepEqual(packaged.noticeAssembly, binding); } else { assert.equal(Object.hasOwn(packaged, "noticeAssembly"), false); }
      assert.equal(auditArchive(f, packaged.archive.path).archiveChecked, true);
    });
    test("late notice packaging binds a pinned assembler receipt and rejects invalid or mutated assembly inputs", t => {
      const { f, inputs, binding } = assembledFixture(t, { late: true }), packaged = f.run(inputs);
      assert.deepEqual(packaged.originNotices, f.receipt.notices);
      assert.deepEqual(packaged.notices, { path: path.join(inputs.output, noticeName), sha256: binding.notice.sha256, bytes: binding.notice.bytes });
      assert.deepEqual(packaged.noticeAssembly, binding);
      const checked = auditArchive(f, packaged.archive.path);
      assert.equal(checked.archiveChecked, true); assert.equal(checked.publicationQualified, false);
      editJson(path.join(inputs.output, "native-package.json"), rec => { rec.noticeAssembly.notice.sha256 = "0".repeat(64); });
      assert.throws(() => auditArchive(f, packaged.archive.path), /does not bind/);

      for (const [ label, change ] of [
        [ "missing receipt", ({ receipt }) => { receipt.path = path.join(path.dirname(receipt.path), "missing", "native-notices.json"); receipt.sha256 = "a".repeat(64); } ],
        [ "malformed receipt hash", ({ receipt }) => { receipt.sha256 = "A".repeat(64); } ],
        [ "wrong receipt pin", ({ receipt }) => { receipt.sha256 = "f".repeat(64); } ],
        [ "malformed receipt body", ({ receipt }) => { writeFile(receipt.path, "not a native notice receipt\n"); receipt.sha256 = fileHash(receipt.path); } ],
        [ "changed assembled body", inputs => fs.appendFileSync(inputs.notices, "tampered\n") ],
        [ "different notice path", (inputs, src) => {
          const copy = path.join(mkdir(path.join(path.dirname(src), "same-bytes-notice")), noticeName);
          fs.copyFileSync(inputs.notices, copy); inputs.notices = copy;
        } ],
      ]) {
        const { f: g, inputs: selected, source } = assembledFixture(t, { late: true });
        change(selected, source);
        assert.throws(() => g.run(selected), /./, label);
        assert.equal(g.calls.length, 0, label);
        assert.equal(fs.existsSync(path.join(selected.output, "native-package.json")), false, label);
      }
      const { f: raced, inputs: racedInputs, source } = assembledFixture(t, { late: true });
      raced.state.edit = source;
      assert.throws(() => raced.run(racedInputs), /Notice input hash differs/);
      assert.equal(fs.existsSync(path.join(racedInputs.output, "native-package.json")), false);
    });
  });

  test("late notice packaging supports Windows without origin notices and rejects invalid late-notice paths", t => {
    const win = fixture(t, true); Reflect.deleteProperty(win.receipt, "notices"); win.write();
    const originalEntryHash = fileHash(win.entry), winInputs = latePackageInputs(t, win), packaged = win.run(winInputs);
    assert.equal(packaged.version, 2); assert.equal(packaged.originNotices, null);
    assert.equal(packaged.notices.path, path.join(winInputs.output, noticeName)); assert.equal(packaged.executable.sha256, fileHash(win.binary));
    assert.equal(fileHash(win.entry), originalEntryHash);

    const f = fixture(t), inputs = latePackageInputs(t, f);
    assert.throws(() => f.run({ output: path.join(f.root, "nested"), notices: f.notice }), /sibling or external/);
    mkdir(inputs.output); assert.throws(() => f.run(inputs), /fresh absolute/);
    const wrongName = writeFile(path.join(f.root, "draft", "other.txt"), "no");
    assert.throws(() => f.run({ output: path.join(path.dirname(f.root), path.basename(f.root) + "-other"), notices: wrongName }), /named/);
    assert.equal(f.calls.length, 0);
  });

  test.describe("Linux v2 candidate admission", { skip: skipLinuxCandidateArchives }, () => {
    test("v2 archive admission enforces origin bindings, accepts absent origin notices, and rejects nested outputs", t => {
      const altered = candidateFixture(t), alteredInputs = latePackageInputs(t, altered), alteredPkg = altered.run(alteredInputs);
      editJson(path.join(alteredInputs.output, "native-package.json"), rec => { rec.originNotices.sha256 = "0".repeat(64); });
      assert.throws(() => auditArchive(altered, alteredPkg.archive.path), /does not bind the selected candidate/);

      const noOrigin = candidateFixture(t, { noOriginNotice: true }), noOriginPkg = noOrigin.run(latePackageInputs(t, noOrigin));
      assert.equal(noOriginPkg.originNotices, null);
      const checked = auditArchive(noOrigin, noOriginPkg.archive.path);
      assert.equal(checked.archiveChecked, true); assert.equal(checked.sha256, fileHash(noOrigin.binary));

      const f = candidateFixture(t), inputs = latePackageInputs(t, f), packaged = f.run(inputs);
      const nested = mkdir(path.join(f.root, "nested-package")), nestedArchive = path.join(nested, path.basename(packaged.archive.path)), nestedNotice = path.join(nested, noticeName);
      fs.copyFileSync(packaged.archive.path, nestedArchive); fs.copyFileSync(path.join(inputs.output, noticeName), nestedNotice);
      const receipt = readJson(path.join(inputs.output, "native-package.json"));
      receipt.archive = fileBinding(nestedArchive); receipt.notices.path = nestedNotice;
      writeJson(path.join(nested, "native-package.json"), receipt);
      assert.throws(() => auditArchive(f, nestedArchive), /fresh notice package/);
    });
  });
});

test.describe("Native release archive reproducibility", () => {
  for (const windows of [ false, true ]) {
    test(`${windows ? "Windows ZIP" : "Linux TGZ"} repeat packaging ignores source mtimes and local timezone`, {
      skip: !process.env["MOM_TEST_CMAKE"] && "Set MOM_TEST_CMAKE to exercise the real archive tool",
    }, async t => {
      mockEnv(t, {}, [ "TZ" ]);
      const cmake = process.env["MOM_TEST_CMAKE"] || "", passes = [ fixture(t, windows), fixture(t, windows) ];
      const times = [ new Date("2001-02-03T04:05:06Z"), new Date("2025-07-08T09:10:12Z") ];
      const accesses = [ new Date("2031-02-03T04:05:06Z"), new Date("2041-07-08T09:10:12Z") ];
      assert.ok(path.isAbsolute(cmake), "The real CMake tool must be selected explicitly");
      const archives = [];
      for (const [ index, f ] of passes.entries()) {
        if (windows && index) { await delay(2100); }
        const time = times[index], access = accesses[index]; assert.ok(time && access);
        fs.utimesSync(f.binary, access, time); fs.utimesSync(f.notice, access, time);
        const metadata = () => [ f.binary, f.notice ].map(file => ({ mtime: fs.statSync(file).mtimeMs, atime: fs.statSync(file).atimeMs }));
        const before = metadata();
        assert.ok(before.every(stat => Math.abs(stat.atime - access.getTime()) < 2000 && Math.abs(stat.mtime - time.getTime()) < 2000));
        process.env["TZ"] = index ? "America/Los_Angeles" : "UTC";
        const result = packageNativeRelease(f.entry, cmake, "0.9.4");
        assert.deepEqual(metadata().map(stat => stat.mtime), before.map(stat => stat.mtime));
        archives.push(result.archive);
      }
      assert.equal(archives[0]?.sha256, archives[1]?.sha256);
    });
  }
});
