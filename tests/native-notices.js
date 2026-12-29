"use strict";

const { test, assert, fs, path, assertFields, editJson, expectRun, fixtureTests, mkdir, sha256, tempDir,
  writeFile } = require("./common/host-test");
const { binding } = require("./common/rest-build-release");
const { assembleNativeNotices, readNativeNoticeReceipt } = require("../scripts/prepare-native-notices");
const { fileHash, readBuildJson } = require("../scripts/build-source-inputs");

function fixture(t) {
  const root = tempDir(t, "mom-native-notices-");
  const openmpBody = Buffer.from("The LLVM Project license header.\n\nOpenMP Runtime Team\nCopyright (c) 1997-2019 Intel Corporation\n\nSoftware Grant License Agreement (\"Agreement\")\nFull preserved text.\n", "utf8");
  const acppBody = Buffer.from("\nCopyright The AdaptiveCpp Contributors\nAll rights reserved.\n", "utf8");
  const openmp = writeFile(path.join(root, "openmp-license.txt"), openmpBody, 0o644);
  const acpp = writeFile(path.join(root, "acpp-license.txt"), acppBody, 0o644);
  const inputs = [{ component: "LLVM OpenMP runtime", ...binding(openmp) }, { component: "AdaptiveCpp", ...binding(acpp) }];
  const assemble = (name, rows = inputs, options) => assembleNativeNotices(rows, path.join(root, name), options);
  return { root, openmp, acpp, openmpBody, acppBody, inputs, assemble };
}

function assemblyReceipt(directory) {
  const receiptPath = path.join(directory, "native-notices.json"), receiptHash = fileHash(receiptPath);
  return { receiptPath, receiptHash, read: () => readNativeNoticeReceipt(receiptPath, receiptHash) };
}

function tarFixture(args) {
  expectRun("tar", args, { timeout: 10000, maxBuffer: 1 << 20 });
}

test.describe("Maintained native notice assembly", () => {
  const noticeTest = fixtureTests({}, fixture);
  noticeTest("preserves whole ordered source bodies and stable source fingerprints", f => {
    const first = f.assemble("notice-a"), second = f.assemble("notice-b");
    const firstBytes = fs.readFileSync(first.notice.path), secondBytes = fs.readFileSync(second.notice.path);
    assert.deepEqual(firstBytes, secondBytes); assert.equal(first.notice.sha256, fileHash(first.notice.path));
    assert.equal(first.notice.bytes, firstBytes.length); assert.equal(first.fingerprint, second.fingerprint);
    assert.deepEqual(first.inputs.map(row => row.component), [ "LLVM OpenMP runtime", "AdaptiveCpp" ]);
    assert.ok(firstBytes.indexOf(f.openmpBody) >= 0, "the complete OpenMP-specific license block remains contiguous");
    assert.ok(firstBytes.indexOf(f.acppBody) > firstBytes.indexOf(f.openmpBody), "input ordering is retained");
    assert.equal(first.buildOnly, true); assert.equal(first.publicationQualified, false);
    if (process.platform !== "win32") { assert.equal(fs.statSync(first.notice.path).mode & 0o777, 0o644); }
    const receipt = readBuildJson(path.join(f.root, "notice-a", "native-notices.json"));
    assert.equal(receipt.notice.sha256, first.notice.sha256); assert.equal(receipt.fingerprint, first.fingerprint);
    assert.deepEqual(receipt.inputs, first.inputs);
    assert.deepEqual(fs.readdirSync(path.join(f.root, "notice-a")).sort(), [ "THIRD-PARTY-NOTICES.txt", "native-notices.json" ]);
    const reversed = f.assemble("notice-reversed", [ ...f.inputs ].reverse());
    assert.notEqual(reversed.fingerprint, first.fingerprint); assert.notDeepEqual(fs.readFileSync(reversed.notice.path), firstBytes);
  });

  noticeTest("stages ordered literal inputs and re-admits a round-tripped bundle at its canonical destination", f => {
    const firstInput = f.inputs[0]; assert.ok(firstInput);
    const inputs = [ firstInput, { ...firstInput, component: "Second OpenMP consumer" }],
      output = path.join(f.root, "native-release-notices-123-1"), inputDirectory = path.join(output, "inputs"),
      assembled = assembleNativeNotices(inputs, output, { bundleInputs: true }), receiptPath = path.join(output, "native-notices.json"),
      expectedNames = inputs.map((input, index) => String(index).padStart(3, "0") + "-" + input.sha256 + ".txt").sort();
    assert.deepEqual(fs.readdirSync(output).sort(), [ "THIRD-PARTY-NOTICES.txt", "inputs", "native-notices.json" ]);
    assert.deepEqual(fs.readdirSync(inputDirectory).sort(), expectedNames, "duplicate bodies get distinct ordinal-and-hash paths");
    assert.deepEqual(assembled.inputs.map(row => row.path), expectedNames.map(name => path.join(inputDirectory, name)));
    assert.deepEqual(assembled.inputs.map(row => row.sha256), inputs.map(row => row.sha256));
    assert.deepEqual(assembled.inputs.map(row => row.bytes), inputs.map(() => f.openmpBody.length));
    for (const row of assembled.inputs) { assert.deepEqual(fs.readFileSync(row.path), f.openmpBody); }

    const bundleTar = path.join(f.root, "notices.tar");
    tarFixture([ "-cf", bundleTar, "-C", f.root, path.basename(output) ]);
    fs.rmSync(output, { recursive: true, force: true });
    tarFixture([ "-xf", bundleTar, "-C", f.root ]);
    const receiptHash = fileHash(receiptPath), admitted = readNativeNoticeReceipt(receiptPath, receiptHash);
    assert.equal(admitted.receiptSha256, receiptHash);
    assert.equal(admitted.notice.path, path.join(output, "THIRD-PARTY-NOTICES.txt"));
    assert.deepEqual(admitted.inputs.map(row => row.path), assembled.inputs.map(row => row.path));
    assert.equal(admitted.fingerprint, assembled.fingerprint);

    const relocated = path.join(f.root, "other-destination", path.basename(output));
    fs.mkdirSync(path.dirname(relocated));
    tarFixture([ "-xf", bundleTar, "-C", path.dirname(relocated) ]);
    assert.throws(assemblyReceipt(relocated).read,
      /invalid notice binding/, "receipt paths intentionally bind to the canonical absolute destination");
  });

  noticeTest("rejects malformed bundle options before output creation", f => {
    const output = path.join(f.root, "malformed-options");
    for (const options of [ null, [], { bundleInputs: "true" }, { unknown: true },
      { bundleInputs: true, unknown: false }]) {
      assert.throws(() => assembleNativeNotices(f.inputs, output, options), /assembly options/);
      assert.equal(fs.existsSync(output), false);
    }
    assert.throws(() => assembleNativeNotices(f.inputs, "relative-output", { bundleInputs: true }),
      /absolute directory/);
  });

  noticeTest("rechecks source immutability and staged-body hashes in bundle mode", (f, t) => {
    const output = path.join(f.root, "mutating-source-bundle"), inputDirectory = path.join(output, "inputs"),
      originalMkdir = fs.mkdirSync;
    try {
      fs.mkdirSync = function(directory, options) {
        const result = originalMkdir.call(fs, directory, options);
        if (directory === inputDirectory) { fs.appendFileSync(f.openmp, "changed during assembly\n"); }
        return result;
      };
      assert.throws(() => assembleNativeNotices(f.inputs, output, { bundleInputs: true }), /input changed during assembly/);
    } finally { fs.mkdirSync = originalMkdir; }
    assert.equal(fs.existsSync(path.join(output, "native-notices.json")), false, "a changed source never receives an assembly receipt");

    const stable = fixture(t), stableOutput = path.join(stable.root, "staged-mutation"),
      assembled = assembleNativeNotices(stable.inputs, stableOutput, { bundleInputs: true }),
      receiptPath = path.join(stableOutput, "native-notices.json"), receiptHash = fileHash(receiptPath);
    const stagedPath = assembled.inputs[0]?.path;
    assert.ok(stagedPath);
    fs.appendFileSync(stagedPath, "changed after assembly\n");
    assert.throws(() => readNativeNoticeReceipt(receiptPath, receiptHash), /hash differs/);
  });

  noticeTest("accepts 65 unique notice inputs and rejects 129 before creating output", f => {
    const inputs = Array.from({ length: 65 }, (_, index) => {
        const bodyPath = path.join(f.root, "notice-" + index + ".txt"); fs.writeFileSync(bodyPath, "Unique notice body " + index + "\n");
        return { component: "Additional component " + index, path: bodyPath, sha256: fileHash(bodyPath) };
      }), output = path.join(f.root, "notice-65"), assembled = assembleNativeNotices(inputs, output),
      admitted = assemblyReceipt(output).read();
    assert.equal(assembled.inputs.length, 65); assert.equal(admitted.inputs.length, 65);
    assert.deepEqual(assembled.inputs.map(row => row.component), inputs.map(row => row.component));
    const tooMany = Array.from({ length: 129 }, (_, index) => ({ ...f.inputs[0], component: "Over-limit component " + index })), rejectedOutput = path.join(f.root, "notice-129");
    assert.throws(() => assembleNativeNotices(tooMany, rejectedOutput), /bounded ordered array/);
    assert.equal(fs.existsSync(rejectedOutput), false, "over-limit input count fails before creating output");
  });

  noticeTest("admits an existing assembly receipt only with its external pin and unchanged bodies", f => {
    const output = path.join(f.root, "notice-admission"), assembled = assembleNativeNotices(f.inputs, output),
      { receiptPath, receiptHash, read } = assemblyReceipt(output), admitted = read();
    assertFields(admitted, { receiptPath, receiptSha256: receiptHash, fingerprint: assembled.fingerprint,
      notice: assembled.notice, inputs: assembled.inputs, buildOnly: true, publicationQualified: false });
    assert.throws(() => readNativeNoticeReceipt(receiptPath, "0".repeat(64)), /external SHA-256/);
    fs.writeFileSync(f.openmp, f.openmpBody.toString("utf8") + "changed\n");
    assert.throws(() => readNativeNoticeReceipt(receiptPath, receiptHash), /hash differs/);
  });

  noticeTest("rejects changed notice bytes and a receipt with a forged fingerprint", f => {
    const output = path.join(f.root, "notice-admission"), assembled = assembleNativeNotices(f.inputs, output),
      { receiptPath, read } = assemblyReceipt(output);
    fs.appendFileSync(assembled.notice.path, "extra text\n");
    assert.throws(read, /notice bytes differ/);
    fs.writeFileSync(assembled.notice.path, fs.readFileSync(assembled.notice.path).subarray(0, -11));
    editJson(receiptPath, receipt => { receipt.fingerprint = "0".repeat(64); });
    assert.throws(assemblyReceipt(output).read, /fingerprint differs/);
  });

  noticeTest("keeps notice bytes and content fingerprint independent of checkout paths", f => {
    const otherRoot = mkdir(path.join(f.root, "other-checkout"));
    const otherInputs = f.inputs.map(({ component, path: sourcePath, sha256 }) => {
      const copy = path.join(otherRoot, path.basename(sourcePath)); fs.copyFileSync(sourcePath, copy);
      return { component, path: copy, sha256 };
    });
    const original = f.assemble("notice-original");
    const relocated = f.assemble("notice-relocated", otherInputs);
    assert.deepEqual(fs.readFileSync(relocated.notice.path), fs.readFileSync(original.notice.path));
    assert.equal(relocated.notice.sha256, original.notice.sha256);
    assert.equal(relocated.fingerprint, original.fingerprint);
    const text = fs.readFileSync(relocated.notice.path, "utf8");
    assert.equal(text.includes(f.root), false, "host input and output paths stay out of the shipped notice");
    assert.ok(text.includes("Components: LLVM OpenMP runtime\n"));
  });

  noticeTest("rejects malformed rows, labels, hashes, invalid UTF-8 and NUL input", f => {
    const output = path.join(f.root, "bad-output");
    assert.throws(() => assembleNativeNotices([{ ...f.inputs[0], sha256: "0".repeat(64) }], output), /hash differs/);
    assert.throws(() => assembleNativeNotices([{ ...f.inputs[0], extra: true }], output), /input row/);
    assert.throws(() => assembleNativeNotices([{ ...f.inputs[0], component: "bad\nlabel" }], output), /labels/);
    assert.throws(() => assembleNativeNotices([ f.inputs[0], { ...f.inputs[1], component: "llvm openmp RUNTIME" }], output), /labels/);
    assert.throws(() => assembleNativeNotices([{ ...f.inputs[0], sha256: "A".repeat(64) }], output), /SHA-256/);
    fs.writeFileSync(f.openmp, Buffer.from([ 0xff ]));
    assert.throws(() => assembleNativeNotices([{ ...f.inputs[0], sha256: fileHash(f.openmp) }], output), /UTF-8/);
    fs.writeFileSync(f.openmp, Buffer.from([ 0x61, 0x00, 0x62 ]));
    assert.throws(() => assembleNativeNotices([{ ...f.inputs[0], sha256: fileHash(f.openmp) }], output), /NUL/);
    assert.equal(fs.existsSync(output), false, "invalid inputs fail before creating output");
  });

  noticeTest("rejects non-file and over-limit inputs", f => {
    const directory = mkdir(path.join(f.root, "directory"));
    assert.throws(() => assembleNativeNotices([{ component: "directory", path: directory, sha256: "0".repeat(64) }], path.join(f.root, "out-directory")), /regular file/);
    const large = path.join(f.root, "large.txt"); fs.writeFileSync(large, Buffer.alloc((8 << 20) + 1, 0x61));
    assert.throws(() => assembleNativeNotices([{ component: "large", path: large, sha256: sha256("unused") }], path.join(f.root, "out-large")), /bounded/);
  });

  noticeTest("rejects hard-linked inputs", f => {
    const hardlink = path.join(f.root, "hardlink.txt"); fs.linkSync(f.openmp, hardlink);
    assert.throws(() => assembleNativeNotices([{ component: "unsafe", path: hardlink, sha256: fileHash(f.openmp) }], path.join(f.root, "out-hardlink")), /regular file/);
  });

  test("rejects symlinked inputs", { skip: process.platform === "win32" }, t => {
    const f = fixture(t), link = path.join(f.root, "symlink.txt"); fs.symlinkSync(f.openmp, link);
    assert.throws(() => assembleNativeNotices([{ component: "unsafe", path: link, sha256: fileHash(f.openmp) }], path.join(f.root, "out-symlink")), /canonical|symlink|regular/);
  });

  noticeTest("requires a fresh canonical output path and refuses clobbering", f => {
    const existing = mkdir(path.join(f.root, "existing")); fs.writeFileSync(path.join(existing, "keep"), "unchanged");
    assert.throws(() => assembleNativeNotices(f.inputs, existing), /fresh absolute directory/);
    assert.equal(fs.readFileSync(path.join(existing, "keep"), "utf8"), "unchanged");
    assert.throws(() => assembleNativeNotices(f.inputs, path.join(f.root, "missing-parent", "new")));
    assert.throws(() => assembleNativeNotices(f.inputs, "relative-output"), /absolute directory/);
    assert.throws(() => assembleNativeNotices(f.inputs, null), /absolute directory/);
  });

  test("rejects symlinked output parents", { skip: process.platform === "win32" }, t => {
    const f = fixture(t), parentLink = path.join(f.root, "parent-link"); fs.symlinkSync(f.root, parentLink, "dir");
    assert.throws(() => assembleNativeNotices(f.inputs, path.join(parentLink, "new-output")), /symlink/);
    assert.throws(() => assembleNativeNotices(f.inputs, path.join(parentLink, "new-bundle"), { bundleInputs: true }), /symlink/);
  });
});
