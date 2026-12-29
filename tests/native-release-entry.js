"use strict";

const { fixtureTests, fs, path, test, assert, spawnSync, assertThrowsEach, editJson, mkdir, readJson, repo,
  writeFile, writeJson, tempDir, assertAbsent, plainTempDir, runNode, sha256: hash, testRows, assertFields, os,
  assertRows, describe, assertMatches, packTarFixture, sha256, testThrows, mockFileOpen,
  assertProperties } = require("./common/host-test");
const { buildNativeArtifact, nativeReleaseArguments } = require("../scripts/build-release");
const { fileHash, readBuildJsonSnapshot } = require("../scripts/build-source-inputs");
const { releaseBuilder: fixture, selectAssembly, releaseKeys, unconfiguredEnv, packagedCandidate, noticeName,
  assertTransientRewrite, makeSummary } = require("./common/rest-build-release");
const linux = require("../scripts/build-native-release");
const { checkNativeRelease, auditNativeRelease, suiteTimeoutMs } = require("../scripts/check-native-release");
const { packageNativeRelease } = require("../scripts/package-native-release");
const { hashTests } = require("./vectors");
const job = require("../scripts/ci/job");
const { cacheKey } = require("../scripts/ci/cache");
const { appendWorkflowOutputs, appendWorkflowEnv, boundedStepMs,
  canonicalRunnerTemp } = require("../scripts/native-ci-job");
const { reuseCachedLinuxLlvm } = require("../scripts/native-ci-linux-release");
const job_1 = require("../scripts/ci/windows-application");
const { windowsLlvmDescriptor, controllerHandoffs } = require("./common/local-native-windows");

const cliPath = path.join(repo, "scripts/build-release.js");

test.describe("Native release entrypoint SDK admission", () => {
  test("rejects relative, control-char, existing, malformed, unconfigured, overridden, and unpinned SDK/packing inputs", t => {
    for (const [ win, invoke, match, keepOut ] of [
      [ false, f => buildNativeArtifact("relative", f.output), /absolute/ ],
      [ false, f => buildNativeArtifact(f.config, f.output + "\n"), /absolute/ ],
      [ false, f => { mkdir(f.output); return f.run(); }, /new output/, true ],
      [ false, f => { writeFile(f.config, "{"); return f.run(); }, /JSON|Expected|SyntaxError/i ],
      [ false, f => { writeJson(f.config, { version: 2 }); return f.run(); }, /descriptor/ ],
      [ true, f => { writeJson(f.config, { version: 1, windowsSdk: {}}); return f.run(); }, /Core and all GPU/ ],
      [ true, f => { writeJson(f.config, { version: 1, windowsSdk: {}, application: {}, outputName: "other.exe" }); return f.run(); }, /output must be mom.exe/ ],
      [ false, f => f.run(false, { MOM_CPU_MARCH: "native" }), /MOM_CPU_MARCH/ ],
      [ false, f => { f.packing.upx = "relative"; return f.run(true); }, /pinned tool/ ],
      [ false, f => buildNativeArtifact(f.config, f.output, null), /pinned tool/ ],
      [ false, f => { f.packing.upxSha256 = ""; return f.run(true); }, /pinned tool/ ],
      [ false, f => { fs.appendFileSync(f.packing.upx, "changed"); return f.run(true); }, /pinned tool/ ],
      [ false, f => { mkdir(f.output + ".unpacked"); return f.run(true); }, /new unpacked/ ],
      [ false, f => { Object.assign(f.packing, { source: "/unrelated", output: "/unrelated" }); return f.run(true); }, /pinned tool/ ],
    ]) {
      const f = fixture(t, win);
      assert.throws(() => invoke(f), match); assert.equal(f.calls.length, 0);
      if (!keepOut) { assert.ok(!fs.existsSync(f.output)); }
    }
  });
  test("a symlinked missing output ancestor cannot redirect into maintained sources", { skip: process.platform !== "linux" || process.arch !== "x64" }, t => {
    const root = tempDir(t, "mom-native-output-alias-"), source = fs.realpathSync(path.join(repo, "runtime")), alias = path.join(root, "source-alias");
    const relative = path.join("native-output-" + path.basename(root), "deep", "candidate");
    fs.symlinkSync(source, alias, "dir");
    assert.throws(() => linux.buildNativeRelease(path.join(root, "missing-sdk.json"), path.join(alias, relative)), /cannot enter a maintained source tree/);
    assert.equal(fs.lstatSync(path.join(source, relative), { throwIfNoEntry: false }), undefined);
  });
});

const releaseTest = fixtureTests({}, fixture);

test.describe("Native distribution notice source binding", () => {
  const select = (f, content = "Synthetic third-party fixture notice\n", patch) => {
    const source = writeFile(path.join(f.root, "selected-notices.txt"), content);
    editJson(f.config, cfg => { cfg.notices = { path: source, sha256: fileHash(source), ...patch }; });
    return source;
  };
  for (const win of [ false, true ]) {
    test((win ? "Windows" : "Linux") + " copies only the selected notice data and binds its bytes", t => {
      const f = fixture(t, win), source = select(f); f.run(true);
      const entry = readJson(f.entry), output = path.join(f.output, "THIRD-PARTY-NOTICES.txt");
      assert.deepEqual(entry.notices, { path: output, sha256: fileHash(source), bytes: fs.statSync(source).size });
      assert.equal(fileHash(output), fileHash(source));
    });
  }
  test("Windows assembled notice receipts are staged and bound to the entrypoint", t => {
    const f = fixture(t, true), { assembly: binding } = selectAssembly(f);
    f.run();
    const entry = readJson(f.entry), output = path.join(f.output, "THIRD-PARTY-NOTICES.txt");
    assert.equal(f.calls[0]?.kind, "windows"); assert.equal(fileHash(output), binding.notice.sha256);
    assert.deepEqual(entry.notices, { path: output, sha256: binding.notice.sha256, bytes: binding.notice.bytes });
    assert.deepEqual(entry.noticeAssembly, binding);
  });
  releaseTest("unselected notices are absent rather than presented as a complete inventory", f => {
    f.run();
    assert.equal(Object.hasOwn(readJson(f.entry), "notices"), false);
  });
  test("Windows assembled notice receipt pin tampering fails before the build", t => {
    const f = fixture(t, true); selectAssembly(f, "0".repeat(64));
    assert.throws(f.run, /external SHA-256/); assert.equal(f.calls.length, 0); assert.equal(fs.existsSync(f.output), false);
  });
  test("invalid, stale, oversized, relative and symlinked notice sources fail before compilation", t => {
    for (const setup of [
      f => fs.appendFileSync(select(f), "changed"),
      f => select(f, ""),
      f => select(f, "notices\0payload"),
      f => select(f, Buffer.from([ 0xff, 0xff ])),
      f => { const s = select(f); fs.truncateSync(s, (8 << 20) + 1); editJson(f.config, c => { c.notices.sha256 = fileHash(s); }); },
      f => select(f, undefined, { path: "relative.txt" }),
      ...(process.platform === "win32" ? [] : [ f => { const s = select(f); fs.renameSync(s, s + ".real"); fs.symlinkSync(s + ".real", s); } ]),
    ]) {
      const f = fixture(t); setup(f);
      assert.throws(f.run, /notice/i); assert.equal(f.calls.length, 0); assert.equal(fs.existsSync(f.output), false);
    }
  });
  releaseTest("notice bytes changing during compilation prevent an entrypoint", f => {
    f.state.noticeChanged = select(f);
    assert.throws(f.run, /notice/i); assert.equal(fs.existsSync(f.entry), false);
  });
});

test.describe("Native release entrypoint shared source builders", () => {
  for (const win of [ false, true ]) {
    const label = win ? "Windows" : "Linux", exe = win ? "mom.exe" : "mom";
    test(`${label} dispatch reuses its original source builder and explicit paths`, t => {
      const f = fixture(t, win), result = f.run();
      assert.equal(f.calls.length, 1); assert.equal(f.calls[0]?.kind, win ? "windows" : "linux");
      assert.equal(f.calls[0]?.config, f.config); assert.equal(f.calls[0]?.output, f.output); assert.equal(f.calls[0]?.env?.["MOM_AOT_BUILD_ONLY"], "1");
      assert.equal(f.packs.length, 0); assert.equal(result.buildOnly, true); assert.equal(result.publicationQualified, false);
    });
    test(`${label} packs only the newly source-built executable and retains unpacked evidence`, t => {
      const f = fixture(t, win), result = f.run(true), unpacked = f.output + ".unpacked";
      assert.equal(f.calls[0]?.output, unpacked); assert.equal(f.packs[0]?.source, path.join(unpacked, exe));
      assert.equal(f.packs[0]?.upxSha256, f.packing.upxSha256); assert.equal(result.artifact.path, path.join(f.output, exe));
      const receipt = readJson(f.entry), prodPath = path.join(unpacked, "result.json"), packPath = path.join(f.output, "result.json");
      assert.equal(receipt.configHash, fileHash(f.config)); assert.equal(receipt.source.sha256, fileHash(f.packs[0]?.source || ""));
      assert.equal(receipt.artifact.sha256, fileHash(result.artifact.path)); assert.equal(receipt.publicationQualified, false);
      assert.deepEqual(receipt.producerReceipt, { path: prodPath, sha256: fileHash(prodPath) });
      assert.equal(receipt.componentHashes[prodPath], receipt.producerReceipt.sha256);
      assert.deepEqual(receipt.packingReceipt, { path: packPath, sha256: fileHash(packPath) });
    });
  }
  releaseTest("unpacked entrypoints do not claim packing evidence", f => {
    f.run(false);
    assert.ok(!Object.hasOwn(readJson(f.entry), "packingReceipt"));
  });
  test("producer, descriptor and packing chain faults fail closed before publishing an entrypoint", t => {
    const reject = (fault, match, { win = false, packed = true, expectedPacks = 0, noOut = false } = {}) => {
      const f = fixture(t, win, { [fault]: true });
      assert.throws(() => f.run(packed), match);
      assert.equal(f.packs.length, expectedPacks);
      assert.ok(!fs.existsSync(noOut ? f.output : f.entry));
    };
    reject("missingReceipt", /did not write its build receipt/);
    reject("badReceiptHash", /producer receipt does not match/);
    reject("wrongReceiptTarget", /producer receipt does not match/, { win: true });
    reject("receiptChangedDuringPack", /producer receipt changed during packing/, { expectedPacks: 1 });
    reject("fail", /compile failed/);
    for (const fault of [ "probe", "executed" ]) { reject(fault, /full application/, { win: true, packed: false }); }
    reject("badOutput", /expected executable/, { packed: false });
    reject("changed", /descriptor changed/);
    reject("packFail", /packing failed/, { expectedPacks: 1, noOut: true });
    reject("packChanged", /descriptor changed during packing/, { expectedPacks: 1 });
    for (const fault of [ "changedSource", "changedArtifact" ]) { reject(fault, /artifact chain/, { expectedPacks: 1 }); }
    reject("packMissingReceipt", /packer did not write a regular result receipt/, { expectedPacks: 1 });
    reject("packMissingLog", /incomplete log evidence/, { expectedPacks: 1 });
    reject("packBadLogHash", /packing log is missing or changed: integrity/, { expectedPacks: 1 });
    reject("packMismatchReceipt", /packing result receipt differs from the packed candidate/, { expectedPacks: 1 });
  });
  for (const [ at, phase ] of [[ 2, "before" ], [ 3, "after" ]]) {
    releaseTest(`entrypoint recipe changes ${phase} packing fail closed`, (f, t) => {
      const inputs = require("../scripts/build-source-inputs"), original = inputs.sourceInputs; let calls = 0;
      t.mock.method(inputs, "sourceInputs", (root, dirs = [], leaves = []) => {
        const result = original(root, dirs, leaves); if (++calls === at) { result.graph["scripts/build-release.js"] = "0".repeat(64); } return result;
      });
      assert.throws(() => f.run(true), /Native release entrypoint source inputs are stale/); assert.equal(f.packs.length, phase === "before" ? 0 : 1);
    });
  }
});

test.describe("Native release command-line dispatch", () => {
  releaseTest("default native preparation rejects invalid versions without a legacy archive fallback", f => {
    const preload = writeFile(path.join(f.root, "no-compiler.cjs"),
      'require("node:child_process").spawnSync=()=>{console.log("LEGACY_ARCHIVE");return {status:0};};' +
      'if(process.env.FIXTURE_RELEASE_PLATFORM)Object.defineProperty(process,"platform",{value:process.env.FIXTURE_RELEASE_PLATFORM});');
    const env = { ...unconfiguredEnv(), MOM_RELEASE_VERSION: "../bad" };
    for (const platform of [ "", "win32" ]) {
      const result = spawnSync(process.execPath, [ "--require", preload, cliPath ], { encoding: "utf8", timeout: 10000, env: { ...env, FIXTURE_RELEASE_PLATFORM: platform }});
      assert.notEqual(result.status, 0); assert.match(result.stderr, /Invalid release version/i);
      assert.doesNotMatch(result.stdout, /LEGACY_ARCHIVE|Built mom-v/);
    }
  });
  for (const mode of [ "explicit", "environment", "environment-unpacked" ]) {
    releaseTest(`the actual CLI uses ${mode} native inputs without an archive-builder fallback`, f => {
      const preload = writeFile(path.join(f.root, "preload.cjs"),
        `require(${JSON.stringify(require.resolve("./common/rest-build-release"))}).installReleaseStubs();`);
      const packed = mode !== "environment-unpacked", env = { ...process.env, MOM_NATIVE_SDK: f.config, MOM_NATIVE_OUTPUT: f.output,
        MOM_NATIVE_UPX: packed ? f.packing.upx : undefined, MOM_NATIVE_UPX_SHA256: packed ? f.packing.upxSha256 : undefined };
      const args = mode === "explicit" ? [ "--native", f.config, f.output, "--pack", f.packing.upx, f.packing.upxSha256 ] : [];
      const result = spawnSync(process.execPath, [ "--require", preload, cliPath, ...args ], { encoding: "utf8", timeout: 10000, env });
      assert.equal(result.status, 0, result.stderr); assert.match(result.stdout, /NOT executed or publication-qualified/);
      const receipt = readJson(path.join(f.output, "entrypoint.json")), producerOut = packed ? f.output + ".unpacked" : f.output;
      assert.equal(receipt.source.path, path.join(producerOut, "mom")); assert.equal(receipt.artifact.path, path.join(f.output, "mom"));
      assert.equal(receipt.publicationQualified, false); assert.equal(receipt.producerReceipt.path, path.join(producerOut, "result.json"));
      assert.equal(receipt.componentHashes[receipt.producerReceipt.path], receipt.producerReceipt.sha256);
      if (packed) {
        assert.equal(receipt.packingReceipt.path, path.join(f.output, "result.json"));
        assert.equal(receipt.packingReceipt.sha256, fileHash(receipt.packingReceipt.path));
      } else { assert.ok(!Object.hasOwn(receipt, "packingReceipt")); }
    });
  }
  releaseTest("unexpected native flags fail before touching a descriptor or output", f => {
    const result = spawnSync(process.execPath, [ cliPath, "--native", f.config, f.output, "--unexpected" ], { encoding: "utf8", timeout: 10000 });
    assert.notEqual(result.status, 0); assert.match(result.stderr, /Usage: npm run build:release -- --native/); assert.ok(!fs.existsSync(f.output));
  });
});

test.describe("Native release environment selection", () => {
  const env = { MOM_NATIVE_SDK: "/sdk/selected.json", MOM_NATIVE_OUTPUT: "/new/output" };
  test("configured source builds, packing pins, and explicit CLI overrides resolve cleanly", () => {
    assert.deepEqual(nativeReleaseArguments([], env), [ "--native", env.MOM_NATIVE_SDK, env.MOM_NATIVE_OUTPUT ]);
    assert.deepEqual(nativeReleaseArguments([], { ...env, MOM_NATIVE_UPX: "/tools/upx", MOM_NATIVE_UPX_SHA256: "a".repeat(64) }),
      [ "--native", env.MOM_NATIVE_SDK, env.MOM_NATIVE_OUTPUT, "--pack", "/tools/upx", "a".repeat(64) ]);
    const args = [ "--native", "/other/sdk.json", "/other/output" ];
    assert.deepEqual(nativeReleaseArguments(args, { ...env, MOM_NATIVE_UPX: "unselected" }), args);
  });
  test("partial, empty, or mixed archive/native settings fail closed without legacy fallback", () => {
    assertThrowsEach(key => nativeReleaseArguments([], { [key]: "only" }), releaseKeys, /Native release settings/);
    assertThrowsEach(key => nativeReleaseArguments([], { ...env, [key]: "" }), Object.keys(env), /Native release settings/);
    assertThrowsEach(fields => nativeReleaseArguments([], { ...env, ...fields }),
      [{ MOM_NATIVE_UPX: "/upx" }, { MOM_NATIVE_UPX_SHA256: "a".repeat(64) }, { MOM_NATIVE_UPX: "", MOM_NATIVE_UPX_SHA256: "" }], /both MOM_NATIVE_UPX/);
    assertThrowsEach(flag => nativeReleaseArguments([ flag ], env), [ "--clean", "--package-only", "--unknown" ], /do not mix archive flags/);
  });
});

function fixture_1(t, variant = "valid") {
  const runnerTemp = plainTempDir(t, "mom-linux-app-metadata-", fs.realpathSync("/var/tmp")), attempt = "1",
    outputFile = path.join(runnerTemp, "github-output");
  let nextRun = BigInt(Date.now()) * 100000n + BigInt(process.pid) * 100n;
  let run, suffix, appRoot, evidenceRoot, archive;
  do {
    run = String(nextRun++);
    suffix = "ci-" + run + "-" + attempt;
    appRoot = path.join("/tmp", "mom-native-linux-application-" + suffix);
    evidenceRoot = path.join("/tmp", "native-linux-application-build-" + suffix);
    archive = path.join(runnerTemp, "native-linux-application-build-" + suffix + ".tar");
  } while ([ appRoot, evidenceRoot, archive ].some(file => fs.existsSync(file)));
  const runtimeDirectory = path.join(runnerTemp, "mom-native-runtime-" + suffix);
  const configPath = path.join(runnerTemp, "native-linux-assembly-config-" + suffix + ".json");
  fs.mkdirSync(appRoot, { mode: 0o700 });
  const binary = path.join(appRoot, "mom"), receiptPath = path.join(appRoot, "result.json"), entrypointPath = path.join(appRoot, "entrypoint.json"),
    executable = Buffer.alloc(64);
  executable.set([ 0x7f, 0x45, 0x4c, 0x46, 2, 1, 1 ]);
  fs.writeFileSync(binary, executable, { flag: "wx", mode: 0o755 }); fs.chmodSync(binary, 0o755);
  fs.writeFileSync(configPath, JSON.stringify({ version: 1, target: "linux", application: { application: true }}) + "\n", { flag: "wx" });
  fs.writeFileSync(outputFile, "", { flag: "wx" });
  const executableHash = hash(executable), executableBytes = executable.length, configHash = hash(fs.readFileSync(configPath)),
    receipt = { binary, sha256: executableHash, bytes: executableBytes, configHash, buildOnly: true,
      publicationQualified: false, application: { application: true, entrypoint: "mom.js", buildOnly: true }},
    receiptBytes = Buffer.from(JSON.stringify(receipt) + "\n");
  fs.writeFileSync(receiptPath, receiptBytes, { flag: "wx" });
  const receiptHash = hash(receiptBytes), entrypoint = { version: 1, target: variant === "target" ? "win32" : "linux", configFile: configPath,
    configHash, source: { path: binary, sha256: executableHash }, artifact: { path: binary, bytes: executableBytes, sha256: executableHash },
    recipe: { version: 1 }, componentHashes: { [receiptPath]: receiptHash }, producerReceipt: { path: receiptPath, sha256: receiptHash },
    buildOnly: true, publicationQualified: false };
  if (variant === "extra-component") { entrypoint.componentHashes[configPath] = configHash; }
  fs.writeFileSync(entrypointPath, JSON.stringify(entrypoint, null, 2) + "\n", { flag: "wx" });
  if (variant === "raw-hash") { fs.writeFileSync(binary, Buffer.concat([ executable, Buffer.from("tamper") ]), { mode: 0o755 }); }
  t.after(() => {
    fs.rmSync(appRoot, { recursive: true, force: true }); fs.rmSync(evidenceRoot, { recursive: true, force: true });
  });
  const env = { ...process.env, RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix,
    MOM_NATIVE_APPLICATION_DEADLINE_EPOCH: String(Math.floor(Date.now() / 1000) + 600), GITHUB_OUTPUT: outputFile };
  return { env, runnerTemp, run, attempt, suffix, appRoot, binary, receiptPath, entrypointPath, configPath,
    evidenceRoot, archive, runtimeDirectory, outputFile, executableHash, executableBytes, configHash, receiptHash };
}

/** Run the CI bind command exactly as the workflow does. */
function runHandoff(env) {
  return runNode("scripts/ci/linux-application.js", [ "application-bind" ], { env, timeout: 15_000 });
}

test.describe("Linux compact application build handoff", { skip: process.platform !== "linux" }, () => {
  test("preserves exact raw provenance in a compact four-file bundle", t => {
    const f = fixture_1(t), originalEntrypointHash = hash(fs.readFileSync(f.entrypointPath)), originalReceiptHash = hash(fs.readFileSync(f.receiptPath)),
      result = runHandoff(f.env);
    assert.equal(result.status, 0, result.stderr || result.stdout);
    assert.equal(hash(fs.readFileSync(f.binary)), f.executableHash);
    assert.equal(hash(fs.readFileSync(f.entrypointPath)), originalEntrypointHash);
    assert.equal(hash(fs.readFileSync(f.receiptPath)), originalReceiptHash);
    assert.equal(hash(fs.readFileSync(path.join(f.runtimeDirectory, "mom"))), f.executableHash);

    const outputs = Object.fromEntries(fs.readFileSync(f.outputFile, "utf8").trim().split("\n").map(line => {
      const index = line.indexOf("="); return [ line.slice(0, index), line.slice(index + 1) ];
    }));
    assert.deepEqual(Object.keys(outputs), [ "sha256", "build_handoff_bundle_sha256", "build_handoff_sha256" ]);
    assert.equal(outputs["sha256"], f.executableHash);
    assert.equal(outputs["build_handoff_bundle_sha256"], hash(fs.readFileSync(f.archive)));

    const ci = require("../scripts/native-ci-job"),
      rootName = `native-linux-application-build-${f.suffix}`, members = ci.listState(f.archive, [ rootName ]).map(name => name.replace(/\/$/, "")).sort(),
      expected = [ rootName, ...[ "application-config.json", "entrypoint.json", "handoff.json", "result.json" ].map(name => `${rootName}/${name}`) ].sort(),
      extraction = plainTempDir(t, "extract-", f.runnerTemp);
    assert.deepEqual(members, expected);
    assert.ok(fs.statSync(f.archive).size < 128 * 1024 * 1024);
    ci.extractState(f.archive, extraction, [ rootName ]);
    const evidence = path.join(extraction, rootName), handoffPath = path.join(evidence, "handoff.json"), handoff = readJson(handoffPath);
    assert.deepEqual(handoff, { version: 1, format: "mom-linux-application-build-handoff-v1",
      target: "x86_64-unknown-linux-gnu", artifact: { file: "mom", bytes: f.executableBytes, sha256: f.executableHash },
      config: { file: "application-config.json", sha256: f.configHash },
      producerReceipt: { file: "result.json", sha256: f.receiptHash },
      entrypointReceipt: { file: "entrypoint.json", sha256: originalEntrypointHash },
      buildOnly: true, executed: false, publicationQualified: false });
    assert.equal(outputs["build_handoff_sha256"], hash(fs.readFileSync(handoffPath)));
    assert.equal(hash(fs.readFileSync(path.join(evidence, "application-config.json"))), f.configHash);
    assert.equal(hash(fs.readFileSync(path.join(evidence, "entrypoint.json"))), originalEntrypointHash);
    assert.equal(hash(fs.readFileSync(path.join(evidence, "result.json"))), originalReceiptHash);
  });

  for (const [ variant, reason ] of [[ "raw-hash", /producer receipt/ ], [ "target", /entrypoint, config or producer receipt/ ],
    [ "extra-component", /entrypoint, config or producer receipt/ ]]) {
    test(`refuses ${variant} mismatch before creating output`, t => {
      const f = fixture_1(t, variant), result = runHandoff(f.env);
      assert.notEqual(result.status, 0);
      assert.match(result.stderr, reason);
      assertAbsent([ f.evidenceRoot, f.archive, f.runtimeDirectory ]);
      assert.equal(fs.readFileSync(f.outputFile, "utf8"), "");
    });
  }

  test("refuses an expired application deadline or an existing runtime directory before creating output", t => {
    const expired = fixture_1(t), result = runHandoff({ ...expired.env, MOM_NATIVE_APPLICATION_DEADLINE_EPOCH: String(Math.floor(Date.now() / 1000) - 1) });
    assert.equal(result.status, 1);
    assert.match(result.stderr, /^\[native-ci\] Linux application handoff paths are not the fresh canonical CI work-root plan/);
    fs.mkdirSync(expired.runtimeDirectory);
    const occupied = runHandoff(expired.env);
    assert.match(occupied.stderr, /fresh canonical CI work-root plan/);
    assert.equal(fs.existsSync(expired.evidenceRoot), false);
    assert.equal(fs.readFileSync(expired.outputFile, "utf8"), "");
  });
});

const hostPlatform = process.platform === "win32" ? "win32" : "linux";
const successfulCpuSummary = makeSummary(hashTests.filter(definition => !definition.gpu).length);

/** Structural candidate/archive fixture; all process execution is stubbed. */
function fixture_2(t, platform = hostPlatform) {
  const { root, binary: executable, entry: entrypoint, tool, archive, name: archiveExecutableName, receipt: candidate,
    calls, extractions, state, spawn: cmake, packageFile, packageReceipt, writePackage } = packagedCandidate(t, platform);
  function spawn(command, args, options) {
    if (state.toolCommands.has(command)) { return cmake(command, args, options); }
    calls.push({ command, args, options });
    const node = command === process.execPath;
    if (!node && path.basename(command) !== archiveExecutableName) { throw new Error("Unexpected command: " + command); }
    assert.ok(options.env);
    assert.equal(options.env.MOM_TEST_NO_POOL_NETWORK, "1");
    if (node && args[0] === path.join(path.dirname(require.resolve("./vectors")), "run-hash.js")) {
      assert.equal(options.timeout, suiteTimeoutMs);
      assert.equal(path.basename(options.env.MOM_TEST_EXECUTABLE || ""), archiveExecutableName);
      assertFields(options.env, { MOM_SKIP_MSR: "1", MOM_GPU_BACKEND: "" });
      if (state.mutateArchive) { fs.appendFileSync(archive, "changed"); }
      return { status: 0, stdout: successfulCpuSummary, stderr: "" };
    }
    if (!node) { assert.equal(options.env.MOM_COMMAND, "./mom"); }
    const reason = args.at(-1) === "invalid-directive" ? "Unknown directive invalid-directive" : "No directive specified";
    return { status: 1, stdout: reason + "\n--save_config:\n", stderr: "" };
  }

  function qualify({ suite = "cpu", tool: selected = tool, spawn: runner = spawn, env } = {}) {
    return checkNativeRelease(entrypoint, suite, { platform, arch: "x64", audit: () => undefined,
      archive: { path: archive, tool: selected }, spawn: runner, env });
  }
  return { root, executable, entrypoint, tool, archive, archiveExecutableName, packageFile, candidate,
    packageReceipt, writePackage, state, calls, extractions, spawn, qualify };
}

test.describe("Flat native archive qualification", () => {
  const archiveTest = fixtureTests({}, fixture_2);
  function rejectArchive(f, pattern, steps) {
    assert.throws(f.qualify, pattern);
    if (steps) { assert.deepEqual(f.calls.map(call => call.args[2]), steps); }
    assert.equal(f.calls.some(call => call.command === process.execPath), false, "rejected archives must not launch vectors");
  }
  const selectedTool = f => {
    const selected = writeFile(path.join(f.root, "qualification-cmake"), "independently selected qualification tool");
    f.state.toolCommands.add(selected);
    return selected;
  };
  function qualifyCpu(f, env) {
    const result = f.qualify({ env });
    assertFields(result, { suitePassed: true, archive: f.archive, executable: f.executable });
    assert.equal(f.calls.length, f.candidate.target === "win32" ? 5 : 4);
    assert.deepEqual(f.calls.slice(0, 3).map(call => call.args[2]), [ "tf", "tvf", "xf" ]);
    const run = f.calls.at(-1);
    assert.equal(run.command, process.execPath);
    return { result, run };
  }
  archiveTest("CPU vectors run against the extracted member with pool networking disabled", f => {
    const { run } = qualifyCpu(f, { MOM_TEST_EXECUTABLE: "/old/mom", MOM_TEST_NO_POOL_NETWORK: "0",
      NODE_OPTIONS: "--require=untrusted.js", LD_LIBRARY_PATH: "/sdk/lib" });
    assert.deepEqual(run?.args, [ path.join(path.dirname(require.resolve("./vectors")), "run-hash.js"), "cpu" ]);
    assert.equal(run?.options.env?.["MOM_TEST_NO_POOL_NETWORK"], "1");
    for (const key of [ "NODE_OPTIONS", "LD_LIBRARY_PATH" ]) { assert.equal(Object.hasOwn(run?.options.env || {}, key), false); }
    assert.equal(fs.existsSync(path.dirname(run?.options.env?.["MOM_TEST_EXECUTABLE"] || "")), false, "private extraction is removed after qualification");
  });

  test("Windows PE candidates use the flat ZIP member names and CRLF listing format", t => {
    const f = fixture_2(t, "win32"); f.state.crlfListings = true;
    f.packageReceipt.tool.path = f.tool.toUpperCase(); f.writePackage();
    const { result, run } = qualifyCpu(f);
    assert.deepEqual(f.calls[2]?.args.slice(-2), [ "mom.exe", noticeName ]);
    const cold = f.calls[3]; assert.equal(path.basename(cold?.command || ""), "mom.exe");
    assert.deepEqual(cold?.args, [ "invalid-directive" ]);
    assert.equal(result.coldStartPreflight?.executable, cold?.command);
    assert.equal(path.basename(run?.options.env?.["MOM_TEST_EXECUTABLE"] || ""), "mom.exe");
  });

  archiveTest("complete CLI parity also launches the extracted flat member", f => {
    const platform = f.candidate.target, result = f.qualify({ suite: "cli" });
    assertFields(result, { suitePassed: true, archive: f.archive });
    const nativeRuns = f.calls.filter(call => path.basename(call.command) === f.archiveExecutableName &&
      call.options.env?.["MOM_TEST_EXECUTABLE"]?.startsWith(os.tmpdir()));
    assert.equal(nativeRuns.length, platform === "win32" ? 3 : 2); assert.ok(nativeRuns.every(call => call.options.env?.["MOM_TEST_EXECUTABLE"]?.startsWith(os.tmpdir())));
    assert.ok(nativeRuns.every(call => call.options.env?.["MOM_TEST_NO_POOL_NETWORK"] === "1"));
  });

  archiveTest("traversal, duplicate and foreign members fail before extraction", f => {
    const name = f.archiveExecutableName;
    for (const listing of [[ name, "../outside" ], [ name, name ], [ name, "README.md" ]]) {
      f.state.listing = listing;
      rejectArchive(f, /two members|foreign|flat/, [ "tf" ]);
      f.calls.length = 0;
    }
  });

  for (const [ kind, prefix ] of [[ "symlink", "l" ], [ "hard link", "h" ]]) {
    test(`${kind} members are rejected from verbose listing before extraction`, t => {
      const f = fixture_2(t), link = prefix === "h" ? " link to " : " -> ";
      f.state.types[1] = prefix + "rw-r--r-- 0 fixture fixture 0 Jun 1 00:00 " + noticeName + link + f.archiveExecutableName;
      rejectArchive(f, /regular files/, [ "tf", "tvf" ]);
    });
  }

  archiveTest("oversized declared members fail before extraction", f => {
    const size = String(fs.statSync(f.executable).size);
    f.state.types[0] = f.state.types[0]?.replace(` ${size} `, " 1048576 ") || "";
    rejectArchive(f, /declared member size/, [ "tf", "tvf" ]);
  });

  testRows("hard-linked or symlinked extracted files are rejected", [ "link", "symlink" ], (kind, t) => {
    const f = fixture_2(t);
    f.state.corrupt = kind;
    rejectArchive(f, /hard-linked|regular file/);
  });

  testRows("setuid executable members are rejected before vector launch", [ "listing", "extracted" ], (location, t) => {
    const f = fixture_2(t, "linux");
    if (location === "listing") { f.state.types[0] = f.state.types[0]?.replace(/^-[rwxStTs-]{9}/, "-rwsr-xr-x") || ""; } else { f.state.corrupt = "setuid"; }
    rejectArchive(f, /permission bits/);
    assert.equal(f.extractions.length, location === "extracted" ? 1 : 0);
  }, { skip: process.platform === "win32" });

  test("CMake tool symlinks are admitted only through the caller-selected resolved target", { skip: process.platform === "win32" }, t => {
    const f = fixture_2(t), selectedTool = path.join(f.root, "cmake-selected");
    fs.unlinkSync(f.archive); fs.unlinkSync(f.packageFile); fs.symlinkSync(f.tool, selectedTool); f.state.toolCommands.add(selectedTool);
    const packaged = packageNativeRelease(f.entrypoint, selectedTool, "0.9.4", f.spawn);
    assert.equal(packaged.tool.path, selectedTool); assert.equal(packaged.tool.sha256, fileHash(f.tool));
    const result = f.qualify({ tool: selectedTool });
    assertFields(result, { suitePassed: true, archive: f.archive });
    assert.ok(f.calls.some(call => call.command === selectedTool));
    assert.ok(f.calls.some(call => call.command === fs.realpathSync(selectedTool)));
  });

  archiveTest("qualification uses the caller's tool, not the original build-only packaging tool", f => {
    const selected = selectedTool(f);
    // Producer paths are historical data and need not exist on the clean test host.
    f.packageReceipt.tool.path = "C:\\build-only\\cmake.exe"; f.writePackage();
    const original = fs.readFileSync(f.packageFile);
    const result = f.qualify({ tool: selected });
    assert.equal(result.suitePassed, true);
    assert.ok(f.calls.slice(0, 3).every(call => call.command === selected));
    assert.deepEqual(fs.readFileSync(f.packageFile), original, "qualification must not restamp producer metadata");
  });

  test("real CMake archives can be qualified through a different tool installation path", { skip: process.platform !== "linux" || !fs.existsSync("/usr/bin/cmake") }, t => {
    const f = fixture_2(t, "linux"), selected = path.join(f.root, "qualification-cmake");
    fs.unlinkSync(f.archive); fs.unlinkSync(f.packageFile); fs.symlinkSync("/usr/bin/cmake", selected);
    packageNativeRelease(f.entrypoint, "/usr/bin/cmake", "0.9.4");
    const original = fs.readFileSync(f.packageFile);
    // Exercise real create/list/extract commands, but never execute the structural ELF fixture.
    function run(command, args, options) {
      return command === process.execPath ? f.spawn(command, args, options) : spawnSync(command, args, options);
    }
    const result = f.qualify({ tool: selected, spawn: run });
    assert.equal(result.suitePassed, true);
    assert.deepEqual(fs.readFileSync(f.packageFile), original);
  });

  test("malformed packaging-tool provenance fails before any tool or candidate launch", t => {
    for (const change of [{ path: "relative-cmake" }, { path: "/tool\n" }, { sha256: "not-a-hash" }]) {
      const f = fixture_2(t); Object.assign(f.packageReceipt.tool, change); f.writePackage();
      rejectArchive(f, /does not bind|provenance/, []);
    }
  });

  archiveTest("a different qualification tool still cannot change during archive inspection", f => {
    const selected = selectedTool(f);
    f.state.edit = selected;
    assert.throws(() => f.qualify({ tool: selected }), /tool changed during qualification/);
    assert.deepEqual(f.calls.map(call => call.command), [ selected ]);
  });

  testRows("archive, receipt or tool mutation after listing fails before extraction", [ "archive", "receipt", "tool" ], (item, t) => {
    const f = fixture_2(t); f.state.edit = item === "receipt" ? f.packageFile : f[item];
    rejectArchive(f, /changed during qualification/, [ "tf" ]);
  });

  test("archive mutation during the suite invalidates an otherwise passing vector summary", t => {
    const f = fixture_2(t); f.state.mutateArchive = true;
    assert.throws(f.qualify, /file changed during qualification/);
    assert.equal(f.calls.some(call => call.command === process.execPath), true);
  });
});

test.describe("Build-only candidate and archive audit", () => {
  test("audits a Windows archive on Linux without launching the candidate or rewriting receipts", t => {
    const f = fixture_2(t, "win32"), originalEntry = fs.readFileSync(f.entrypoint), originalPackage = fs.readFileSync(f.packageFile);
    const auditTargets = [];
    const result = auditNativeRelease(f.entrypoint, { audit: (raw, target) => {
      assert.equal(raw, f.executable); auditTargets.push(target);
    }, archive: { path: f.archive, tool: f.tool }, spawn: f.spawn });
    assertFields(result, { scope: "build-audit", target: "win32", buildEvidencePassed: true, runtimeTested: false,
      executable: f.executable, sha256: fileHash(f.executable), sourceSha256: fileHash(f.executable), bytes: fs.statSync(f.executable).size,
      archive: f.archive, archiveSha256: fileHash(f.archive) });
    assert.deepEqual(auditTargets, [ "win32" ]); assert.equal(f.calls.length, 3);
    assert.deepEqual(f.calls.map(call => call.args[2]), [ "tf", "tvf", "xf" ]);
    assert.equal(f.calls.some(call => call.command === process.execPath), false, "audit mode must not launch vectors");
    assert.deepEqual(fs.readFileSync(f.entrypoint), originalEntry); assert.deepEqual(fs.readFileSync(f.packageFile), originalPackage);
    assert.equal(f.extractions.length, 1);
    assert.equal(fs.existsSync(f.extractions[0]), false, "audit extraction must be removed on success");
  });

  function assertAuditStopsAtListing(f, pattern) {
    assert.throws(() => auditNativeRelease(f.entrypoint, { audit: () => undefined,
      archive: { path: f.archive, tool: f.tool }, spawn: f.spawn }), pattern);
    assert.deepEqual(f.calls.map(call => call.args[2]), [ "tf" ]);
    assert.equal(f.calls.some(call => call.command === process.execPath), false);
  }

  test("archive mutation fails closed before extraction and never launches vectors", t => {
    const f = fixture_2(t, "win32"); f.state.edit = f.archive;
    assertAuditStopsAtListing(f, /changed during qualification/);
  });

  testRows("archive and tool transient rewrites remain detectable after restoring bytes and mtime", [ "archive", "tool" ], (kind, t) => {
    const f = fixture_2(t, "win32"), file = kind === "archive" ? f.archive : f.tool;
    assertTransientRewrite(file, () => {
      f.state.rewriteBeforeTf = file;
      assertAuditStopsAtListing(f, /changed during qualification/i);
    }, kind);
  });
});

// A producer's recipe hash decides when a cached SDK output is stale. Every module it requires
// directly must either be listed in that recipe or be excluded here because it only admits,
// hashes or verifies inputs that are pinned separately and cannot shape the produced bytes.
const scripts = path.join(__dirname, "..", "scripts");
// Shared hashing, path, process and CI-job helpers check or run inputs; they never choose them. The pins a script selects
// through pins.js are part of that script's own identity (build-source-inputs.js).
const sharedHelpers = new Set([ "build-source-inputs", "native-ci-job", "native-paths", "native-process", "pins" ]);
const { staticSyclRecipeFiles } = require("../scripts/native-sycl-inputs");
const producers = {
  "build-native-llvm-sdk": {},
  "build-native-windows-llvm-sdk": {},
  "build-native-windows-comgr-sdk": {},
  "build-native-windows-hiprtc-sdk": {},
  "build-native-windows-acpp-sdk": {},
  "build-native-windows-sdk": {},
  "build-native-rocm-host-runtime": {},
  "build-native-rocm-resources": {},
  "build-native-hermes": {},
  "build-native-io": {},
  "build-native-openssl": {},
  "build-native-zstd": {},
  "build-native-libdrm": {},
  "native-linux-llvm-tools": {},
  "native-rocm-hip-headers": {},
  "build-native-comgr-sdk": {},
  "prepare-native-windows-sdk": {},
  "prepare-native-cudart-windows": {},
  "pack-native-executable": {},
  "build-native-release": {
    "native-audit": "post-link audit of the produced executable; it rejects but never changes bytes",
    "build-native-zstd": "SDK receipt reader; the zstd SDK files are hashed into sdkInputs",
    "build-native-openssl": "SDK receipt reader; the OpenSSL SDK files are hashed into sdkInputs",
  },
  "build-native-sycl-sdk": {
    "build-native-comgr-sdk": "admits the COMGR SDK selection, whose files are hashed as inputs",
  },
  "build-native-openmp-sdk": {
    "fetch-native-sdk-sources": "acquisition is admitted by exact archive pins; only compilation policy is in the recipe",
  },
  "prepare-native-amdhip-windows": {
    "build-local-native-rocm-sdk": "local ROCm source path layout",
    "build-native-llvm-sdk": "admits the pinned LLVM tool output it runs",
  },
};

test.describe("SDK producer recipes", () => {
  testRows("list or explicitly exclude every direct local require", () => Object.entries(producers), ([ producer, exclusions ]) => {
    const source = fs.readFileSync(path.join(scripts, producer + ".js"), "utf8");
    const required = new Set([ ...source.matchAll(/require\("\.\/([a-z0-9-]+)"\)/g) ].map(match => match[1] || ""));
    for (const module of required) {
      const listed = producer === "build-native-sycl-sdk" ? staticSyclRecipeFiles.includes(`scripts/${module}.js`) : source.includes(`"scripts/${module}.js"`);
      assert.ok(listed || sharedHelpers.has(module) || Object.hasOwn(exclusions, module),
        `${producer} requires ${module} but neither lists it in its recipe nor excludes it with a reason`);
    }
    assertRows(Object.keys(exclusions), (module) =>
      assert.ok(required.has(module), `${producer} no longer requires excluded ${module}; drop the exclusion`));
  });

  test("exported recipe lists cover their producer's local modules", () => {
    // The Windows CI controller and handoff admissions compare producer receipts against these
    // exported lists. Private copies went stale when the producers gained the sysroot module and
    // rejected every Windows controller build, so consumers must import the list instead.
    const { hermesRecipeFiles, hermesSdkPlan } = require("../scripts/build-native-hermes");
    const { linuxStaticSdkRecipe } = require("../scripts/build-native-dpcpp-sdk");
    const { ioRecipeFiles } = require("../scripts/build-native-io"), { opensslBuildRecipe } = require("../scripts/build-native-openssl");
    const tools = { git: "/t/git", cmake: "/t/cmake", cc: "/t/cc", cxx: "/t/cxx", ninja: "/t/ninja" };
    const lists = [[ "build-native-io", [ ...ioRecipeFiles ]], [ "build-native-openssl", Object.keys(opensslBuildRecipe().graph) ],
      [ "build-native-dpcpp-sdk", Object.keys(linuxStaticSdkRecipe().graph) ],
      ...([ "linux", "win32" ]).map(platform => [ "build-native-hermes", hermesRecipeFiles(platform) ]) ];
    for (const [ producer, files ] of lists) {
      const source = fs.readFileSync(path.join(scripts, producer + ".js"), "utf8");
      assertRows([ producer, ...[ ...source.matchAll(/require\("\.\/([a-z0-9-]+)"\)/g) ].map(match => match[1] || "")
        .filter(module => module !== "pins") ], (module) =>
        assert.ok(files.includes(`scripts/${module}.js`), `${producer} recipe lacks scripts/${module}.js`));
    }
    assertRows([ "linux", "win32" ], (platform) =>
      assert.deepEqual(hermesRecipeFiles(platform).filter(file => file.endsWith(".patch")),
        hermesSdkPlan("/source/hermes", "/sdk/new-hermes", tools, 2, platform).patches));
  });
});

function workspace(t) {
  const root = fs.realpathSync(tempDir(t, "mom-ci-jobs-")), epoch = String(Math.floor(Date.now() / 1000) + 600),
    files = { GITHUB_ENV: writeFile(path.join(root, "env"), ""), GITHUB_OUTPUT: writeFile(path.join(root, "output"), "") },
    environment = { MOM_NATIVE_CI_SUFFIX: "ci-123-2", RUNNER_TEMP: root, ...files },
    context = (deadline = epoch) => job.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: deadline });
  return { root, files, epoch, environment, context, seal: (out, fn, opts) => job.sealArtifacts(context(), epoch, out, fn, opts),
    readEnv: () => fs.readFileSync(files.GITHUB_ENV, "utf8"), readOutput: () => fs.readFileSync(files.GITHUB_OUTPUT, "utf8") };
}

const workspaceTest = fixtureTests({}, workspace);

describe("Native CI job preparation", { skip: process.platform !== "linux" }, () => {
  workspaceTest("exports work roots and pins and plans exact transfers", (w) => {
    job.prepareJob({ ...w.environment, NATIVE_JOB_PINS: "MOM_NATIVE_WINDOWS_GPU_PROFILE=oneapi\nMOM_X_SHA256=" + "a".repeat(64) + "\n",
      NATIVE_JOB_DOWNLOAD: "native-a-@.tar\n native-b-@.tar", NATIVE_JOB_UPLOAD: "native-c-@.tar native-exe-@=out-@/mom",
      NATIVE_JOB_DIAGNOSTICS: "logs-@=/tmp/x-@/*.log" }, w.root);
    const env = w.readEnv(), output = w.readOutput();
    assert.match(env, /^MOM_NATIVE_LINUX_SDK_DIR=\/tmp\/mom-native-llvm21-sdk-ci-123-2$/m);
    assert.match(env, /^MOM_NATIVE_LINUX_DPCPP_STATIC_DIR=\/tmp\/mom-native-linux-dpcpp-static-ci-123-2$/m);
    assertMatches(env, [ /^MOM_NATIVE_WINDOWS_GPU_DIR=\/tmp\/mom-native-windows-gpu-oneapi-ci-123-2$/m, /^MOM_X_SHA256=a{64}$/m ]);
    assert.match(output, /^pattern=\{native-a-ci-123-2\.tar,native-b-ci-123-2\.tar\}$/m);
    assert.match(output, new RegExp(`^upload_1=${path.join(w.root, "native-c-ci-123-2.tar")}$\\nupload_1_name=$`, "m"));
    assert.match(output, new RegExp(`^upload_2=${path.join(w.root, "out-ci-123-2/mom")}$\\nupload_2_name=native-exe-ci-123-2$`, "m"));
    assert.match(output, /^diagnostics_name=logs-ci-123-2$\ndiagnostics_path=\/tmp\/x-ci-123-2\/\*\.log$/m);
  });

  workspaceTest("rejects a work root left by an earlier job on the same runner", (w) => {
    mkdir(path.join(w.root, "mom-native-llvm21-sdk-ci-123-2"));
    assert.throws(() => job.prepareJob(w.environment, w.root), /work roots from an earlier job/);
    assert.equal(w.readEnv(), "");
  });

  test("rejects empty, repeated or unprefixed pins and malformed transfers", () => {
    assertThrowsEach(job.parsePins, [[ "MOM_A=", /malformed, empty or repeated/ ],
      [ "MOM_A=1\nMOM_A=2", /malformed, empty or repeated/ ], [ "PATH=/tmp", /malformed/ ]]);
    assert.throws(() => job.downloadPattern([ "../x.tar" ]), /plain file names/);
    assertThrowsEach(rows => job.uploadPlan(rows, "/r"), [[[ "a", "b", "c", "d", "e" ], /at most 4/ ],
      [[ "raw-*.tar" ], /malformed/ ], [[ "dist=out/a.tar=old" ], /malformed/ ], [[ "=a.tar" ], /malformed/ ]]);
    assert.deepEqual(job.uploadPlan([ "dist=out/*.tar", "a.tar", "/abs/b.tar" ], "/r"), [
      { name: "dist", path: "/r/out/*.tar" }, { name: "", path: "/r/a.tar" }, { name: "", path: "/abs/b.tar" },
    ]);
    assert.equal(job.downloadPattern([ "one.tar" ]), "one.tar");
    assert.throws(() => job.nativeCiEnvironment({ MOM_NATIVE_CI_SUFFIX: "../x" }), /MOM_NATIVE_CI_SUFFIX/);
  });
});

describe("Chained CI phases", { skip: process.platform !== "linux" }, () => {
  workspaceTest("keeps workflow files out of child processes", ({ environment }) => {
    assert.deepEqual(job.childEnvironment({ ...environment, GITHUB_PATH: "p", GITHUB_STEP_SUMMARY: "s", GITHUB_STATE: "st" }),
      { RUNNER_TEMP: environment.RUNNER_TEMP, MOM_NATIVE_CI_SUFFIX: "ci-123-2" });
  });

  workspaceTest("private build workspaces reject permission changes, redirection and directory replacement", ({ root }) => {
    const output = mkdir(path.join(root, "sdk"), 0o700), saved = output + "-saved",
      verify = job.privateWorkspace(output);
    writeFile(path.join(output, "result.json"));
    verify();
    fs.chmodSync(output, 0o755);
    assert.throws(verify, /private directory/);
    fs.chmodSync(output, 0o700);
    fs.renameSync(output, saved);
    fs.symlinkSync(saved, output);
    assert.throws(verify, /private directory/);
    fs.unlinkSync(output);
    mkdir(output, 0o700);
    assert.throws(verify, /private directory/);
  });

  workspaceTest("retains original input bytes, identities, modes and complete directory inventories across children", ({ root, epoch }) => {
    for (const [ name, mutate ] of [
      [ "content", ({ file }) => writeFile(file, "forged") ],
      [ "same bytes", ({ file, extra }) => { writeFile(extra, "source"); fs.renameSync(extra, file); } ],
      [ "mode", ({ file }) => fs.chmodSync(file, 0o400) ], [ "extra", ({ extra }) => writeFile(extra, "new") ],
      [ "empty", ({ extra }) => mkdir(extra) ],
      [ "swap", ({ dir }) => { fs.renameSync(dir, dir + "-old"); fs.symlinkSync(dir + "-old", dir); } ],
      [ "missing", ({ file }) => fs.unlinkSync(file) ], [ "alias", ({ file, extra }) => fs.linkSync(file, extra) ],
      [ "symlink", ({ extra }) => fs.symlinkSync(root, extra) ],
    ]) {
      const dir = mkdir(path.join(root, name), 0o700), file = writeFile(path.join(dir, "source"), "source"), extra = path.join(dir, "extra");
      fs.symlinkSync("source", path.join(dir, "link"));
      const verify = job.pinInputs([ dir ], epoch);
      verify(epoch);
      mutate({ dir, file, extra });
      assert.throws(() => verify(epoch), /changed|aliased|symlink|canonical|ENOENT/, name);
    }
  });

  workspaceTest("a literal replacement character cannot hide malformed UTF-8 names or link targets", ({ root, epoch }) => {
    const dir = mkdir(path.join(root, "input")), raw = Buffer.from([ 0xff ]),
      file = Buffer.concat([ Buffer.from(dir + "/"), raw ]);
    writeFile(path.join(dir, "\uFFFD"), "valid");
    writeFile(path.join(dir, "\uFEFFname"), "BOM");
    const verify = job.pinInputs([ dir ], epoch);
    verify(epoch);
    try {
      fs.writeFileSync(file, "hidden payload");
      assert.throws(() => job.pinInputs([ dir ], epoch), /utf-8/i);
      fs.unlinkSync(file);
      fs.symlinkSync("../output", file);
      assert.throws(() => verify(epoch), /utf-8/i);
    } finally { fs.unlinkSync(file); }
    fs.symlinkSync(raw, path.join(dir, "invalid-target"));
    assert.throws(() => job.pinInputs([ dir ], epoch), /utf-8/i);
  });

  workspaceTest("toolchain aliases bind the exact admitted SDK and library roots", ({ root, epoch }) => {
    const sdk = path.join(root, "sdk"), aliases = mkdir(path.join(root, "bin")),
      tool = writeFile(path.join(sdk, "llvm-ar"), "tool"), alias = path.join(aliases, "llvm-lib");
    fs.symlinkSync(tool, alias);
    assert.throws(() => job.pinInputs([ aliases ], epoch), /symlink escapes/);
    const verify = job.pinInputs([ sdk, aliases ], epoch);
    verify(epoch);
    writeFile(tool, "substituted");
    assert.throws(() => verify(epoch), /inventory changed/);
    fs.unlinkSync(alias);
    fs.symlinkSync(path.join(root, "output"), alias);
    assert.throws(() => job.pinInputs([ sdk, aliases ], epoch), /symlink escapes/);
  });

  workspaceTest("refuses expired inventories, special paths and insufficient disk before packing", ({ root }, t) => {
    const stat = fs.statfsSync(root, { bigint: true });
    assert.throws(() => job.inventory(root, Date.now()), /time bound/);
    fs.truncateSync(writeFile(path.join(root, "oversized"), ""), 16 * 1024 ** 3 + 1);
    assert.throws(() => job.inventory(root, Date.now() + 10000), /oversized/);
    t.mock.method(fs, "statfsSync", () => ({ ...stat, bsize: 1024n ** 3n, bavail: 5n }));
    job.checkSpace(root, 1024 ** 3);
    assertThrowsEach(bytes => job.checkSpace(root, bytes), [ 1024 ** 3 + 1, 6 * 1024 ** 3 ], /Insufficient disk/);
  });

  workspaceTest("bounds each phase by 55 minutes, the job deadline and one original run", w => {
    const now = Date.now(), context = w.context(), deadline = Number(w.epoch);
    assert.equal(job.phaseDeadline(context, now), w.epoch);
    assert.equal(job.phaseDeadline({ ...context, deadlineEpoch: deadline + 7200 }, now), String(Math.floor(now / 1000) + 3300));
    assert.throws(() => job.phaseDeadline(context, (deadline - 60) * 1000), /no time for the next phase/);
    assert.ok(context.runDeadlineEpoch > deadline);
    assert.throws(() => job.remaining(w.epoch, 500000, 600000), /deadline expired/);
    assert.throws(() => w.context("1000000000"), /MOM_CI_DEADLINE_EPOCH aggregate deadline is invalid or expired/);
  });

  workspaceTest("a failed seal exposes no partial upload, preserves competing files, and never publishes early", async w => {
    const output = { bundle: path.join(w.root, "state.tar"), manifest: path.join(w.root, "state.json") },
      pins = { bundle_sha256: sha256("archive"), manifest_sha256: sha256("manifest"), bundle_bytes: "7" };
    for (const [ failure, pattern ] of [[ "missing", /ENOENT/ ], [ "race", /EEXIST/ ], [ "pin", /pins changed/ ], [ "size", /pins changed/ ]]) {
      await assert.rejects(w.seal(output, staged => {
        writeFile(staged.bundle, "archive");
        if (failure !== "missing") { writeFile(staged.manifest, "manifest"); }
        if (failure === "race") { writeFile(output.manifest, "another writer"); }
        if (failure === "size") { return { ...pins, bundle_bytes: "6" }; }
        return failure === "pin" ? { ...pins, manifest_sha256: sha256("other") } : pins;
      }), pattern);
      if (failure === "race") {
        assert.equal(fs.readFileSync(output.manifest, "utf8"), "another writer");
        fs.unlinkSync(output.manifest);
      }
      assert.ok(!fs.existsSync(output.bundle) && !fs.existsSync(output.manifest));
      assert.equal(w.readOutput(), "");
    }
    await w.seal(output, staged => {
      writeFile(staged.bundle, "archive");
      writeFile(staged.manifest, "manifest");
      assert.ok(!fs.existsSync(output.bundle) && !fs.existsSync(output.manifest));
      return pins;
    });
    assert.equal(fs.statSync(output.bundle).nlink, 1);
    assert.equal(fs.readFileSync(output.manifest, "utf8"), "manifest");
    assert.equal(w.readOutput(), Object.entries(pins).map(([ k, v ]) => `${k}=${v}\n`).join(""));
  });

  workspaceTest("sealing rehashes a staged file rewritten after pinning with the original size and mtime", async (w, t) => {
    const bundle = path.join(w.root, "bundle"), link = fs.linkSync;
    t.mock.method(fs, "linkSync", (source, target) => {
      fs.writeFileSync(source, "CHANGED");
      fs.utimesSync(source, 100, 100);
      link(source, target);
    });
    await assert.rejects(w.seal({ bundle }, staged => {
      fs.writeFileSync(staged.bundle, "archive");
      fs.utimesSync(staged.bundle, 100, 100);
      return { bundle_sha256: sha256("archive"), bundle_bytes: "7" };
    }), /pins changed: bundle_sha256/);
    assert.ok(!fs.existsSync(bundle));
    assert.equal(fs.statSync(w.files.GITHUB_OUTPUT).size, 0);
  });

  workspaceTest("sealing verifies the requested archive member before publishing any pins", async w => {
    const bundle = path.join(w.root, "bundle.tar"),
      fixture = packTarFixture(path.join(w.root, "input.tar"), w.root, "sdk", { "result.json": "receipt" }),
      seal = result => w.seal({ bundle }, staged => {
        fs.copyFileSync(fixture.archive, staged.bundle);
        return { bundle_sha256: fixture.sha256, result_sha256: result };
      }, { members: { result: "sdk/result.json" }});
    await assert.rejects(seal(sha256("forged")), /pins changed: result_sha256/);
    assert.equal(w.readOutput(), "");
    assert.ok(!fs.existsSync(bundle));
    await seal(sha256("receipt"));
    assert.equal(w.readOutput(), `bundle_sha256=${fixture.sha256}\nresult_sha256=${sha256("receipt")}\n`);
  });

  workspaceTest("an unlink failure during rollback preserves the seal error and does not strand later files", async (w, t) => {
    const bundle = path.join(w.root, "state.tar"), manifest = path.join(w.root, "state.json"),
      unlink = fs.unlinkSync, denied = Object.assign(new Error("denied"), { code: "EACCES" }),
      report = t.mock.method(console, "error", () => undefined);
    t.mock.method(fs, "unlinkSync", file => { if (file === bundle) { throw denied; } unlink(file); });
    await assert.rejects(w.seal({ bundle, manifest }, staged => {
      writeFile(staged.bundle, "archive");
      writeFile(staged.manifest, "manifest");
      return { bundle_sha256: sha256("wrong"), manifest_sha256: sha256("manifest") };
    }), /pins changed/);
    assert.equal(report.mock.calls[0]?.arguments[1], denied);
    assert.ok(fs.existsSync(bundle) && !fs.existsSync(manifest));
    assert.equal(fs.statSync(w.files.GITHUB_OUTPUT).size, 0);
  });

  workspaceTest("a short workflow write followed by ENOSPC rolls back both the output and the installed bundle", async (w, t) => {
    const bundle = path.join(w.root, "bundle"), write = fs.writeSync,
      full = Object.assign(new Error("full"), { code: "ENOSPC" }), outputIno = fs.statSync(w.files.GITHUB_OUTPUT).ino;
    let writes = 0;
    t.mock.method(fs, "writeSync", (fd, data, ...args) => {
      if (fs.fstatSync(fd).ino !== outputIno) { return Reflect.apply(write, fs, [ fd, data, ...args ]); }
      if (++writes === 1) { return write(fd, data, 0, 4, null); }
      throw full;
    });
    await assert.rejects(w.seal({ bundle }, staged => { writeFile(staged.bundle, "archive"); return { bundle_sha256: sha256("archive") }; }),
      error => error === full);
    assert.equal(writes, 2);
    assert.equal(fs.statSync(w.files.GITHUB_OUTPUT).size, 0);
    assert.ok(!fs.existsSync(bundle));
  });

  workspaceTest("a stalled workflow append preserves any previously published records", (w, t) => {
    const previous = "earlier=record\n", write = fs.writeSync;
    writeFile(w.files.GITHUB_OUTPUT, previous);
    let writes = 0;
    t.mock.method(fs, "writeSync", (fd, data) => {
      if (++writes === 1) { return write(fd, data, 0, 4, null); }
      if (writes > 2) { assert.fail("retried a stalled append"); }
      return 0;
    });
    assert.throws(() => appendWorkflowOutputs(w.environment, { key: "value" }), /no progress/);
    assert.equal(w.readOutput(), previous);
  });

  workspaceTest("a swap just before the append stat cannot substitute a fresh output file", (w, t) => {
    const output = w.files.GITHUB_OUTPUT, lstat = fs.lstatSync, context = w.context();
    t.mock.method(fs, "lstatSync", (file, options) => {
      if (file === output && options?.throwIfNoEntry === false) {
        fs.renameSync(output, output + ".original");
        fs.writeFileSync(output, "");
      }
      return lstat(file, options);
    });
    assert.throws(() => context.publish({ manifest_sha256: sha256("config") }), /changed before append/);
    assert.equal(fs.statSync(output).size, 0);
    assert.equal(fs.statSync(output + ".original").size, 0);
  });

  workspaceTest("publishes final pins together only to the untouched original workflow file", w => {
    const context = w.context(), hash = "a".repeat(64);
    for (const bad of [ "", "bad", hash + "\nforged=x" ]) {
      assert.throws(() => context.publish({ bundle_sha256: hash, manifest_sha256: bad }), /pins changed/);
      assert.equal(w.readOutput(), "");
    }
    assert.throws(() => context.publish({ bundle_sha256: hash, bundle_bytes: "9007199254740992" }), /pins changed/);
    fs.renameSync(w.files.GITHUB_OUTPUT, w.files.GITHUB_OUTPUT + ".old");
    writeFile(w.files.GITHUB_OUTPUT, "");
    assert.throws(() => context.publish({ manifest_sha256: hash }), /changed before append/);
    assert.equal(w.readOutput(), "");
  });
});

describe("Cached SDK work roots", { skip: process.platform !== "linux" }, () => {
  workspaceTest("a restored Linux LLVM root that fails admission is removed so the job rebuilds it", ({ root }) => {
    const sdkRoot = path.join(root, "mom-native-llvm21-sdk-ci-123-2"), output = path.join(sdkRoot, "linux-llvm21-sdk");
    assert.equal(reuseCachedLinuxLlvm({ sdkRoot, output }), false);
    fs.chmodSync(mkdir(path.join(output, "build")), 0o500);
    writeFile(path.join(output, "result.json"), "{}\n");
    assert.equal(reuseCachedLinuxLlvm({ sdkRoot, output }), false);
    assert.equal(fs.existsSync(sdkRoot), false);
  });

  testThrows("cache keys exist only for the maintained SDK roots",
    () => cacheKey("windows-everything", { MOM_NATIVE_CI_SUFFIX: "ci", MOM_BUILD_JOBS: "4" }), /Unknown native CI cache/);
});

describe("Workflow stage deadlines", () => {
  test("every stage deadline a CI script reads is set by a workflow or derived by a CI wrapper", () => {
    const readDir = dir => fs.readdirSync(dir).filter(name => /\.(js|yml)$/.test(name))
      .map(name => fs.readFileSync(path.join(dir, name), "utf8")).join("\n");
    const scripts = readDir(path.join(repo, "scripts")), wrappers = readDir(path.join(repo, "scripts/ci")),
      workflowText = readDir(path.join(repo, ".github/workflows")),
      readNames = new Set([ ...scripts.matchAll(/(?:environment|env|process\.env)\[\s*"(MOM_[A-Z_]*DEADLINE_EPOCH)"\s*\]/g) ].map(m => m[1] || ""));
    assert.ok(readNames.has("MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH"));
    const sdkEnvironment = require("../scripts/native-ci-windows-llvm").windowsHostSdkEnvironment("/tmp", "ci", 1);
    assertRows(readNames, (name) =>
      assert.ok(Object.hasOwn(sdkEnvironment, name) || new RegExp(`\\b${name}=`).test(workflowText) || new RegExp(`\\b${name}:`).test(wrappers), name));
  });
});

describe("Shared CI workflow file, runner temp, and timeout helpers", { skip: process.platform !== "linux" }, () => {
  workspaceTest("appendWorkflowOutputs and appendWorkflowEnv validate paths, links, keys, and single-line values", ({ root, files, environment, readOutput, readEnv }) => {
    appendWorkflowOutputs(environment, { bundle_sha256: "a".repeat(64), status: "ok" });
    appendWorkflowEnv(environment, { MOM_TEST_FLAG: "enabled", MOM_RUN_ID: "42" });
    assert.equal(readOutput(), `bundle_sha256=${"a".repeat(64)}\nstatus=ok\n`);
    assert.equal(readEnv(), "MOM_TEST_FLAG=enabled\nMOM_RUN_ID=42\n");

    assertThrowsEach(r => appendWorkflowOutputs(environment, r), [{}, { BAD_KEY: "1" }], /existing regular GITHUB_OUTPUT/);
    assert.throws(() => appendWorkflowEnv(environment, { bad_key: "1" }), /existing regular GITHUB_ENV/);
    assertThrowsEach(bad => appendWorkflowOutputs(environment, { out_key: bad }), [ "a\nb", "a\rb", "a\0b" ], /single-line values/);

    const linked = path.join(root, "linked-output"), hard = path.join(root, "hard-env");
    fs.symlinkSync(files.GITHUB_OUTPUT, linked);
    fs.linkSync(files.GITHUB_ENV, hard);
    assertThrowsEach(file => appendWorkflowOutputs({ GITHUB_OUTPUT: file }, { out_key: "1" }),
      [ "relative-output", path.join(root, "missing"), root, linked ], /existing regular GITHUB_OUTPUT/);
    assert.throws(() => appendWorkflowEnv({ GITHUB_ENV: hard }, { MOM_X: "1" }), /existing regular GITHUB_ENV/);
  });

  workspaceTest("appendWorkflowFile rejects a symlink swap between lstat and open/fstat", ({ root, readOutput }, t) => {
    const decoy = writeFile(path.join(root, "decoy"), "decoy\n"),
      swapped = writeFile(path.join(root, "swapped-output"), "");
    mockFileOpen(t, swapped, open => {
      fs.unlinkSync(swapped);
      fs.symlinkSync(decoy, swapped);
      return open();
    });
    assert.throws(() => appendWorkflowOutputs({ GITHUB_OUTPUT: swapped }, { out_key: "1" }), /ELOOP|changed before append/);
    assert.equal(readOutput(), "");
    assert.equal(fs.readFileSync(decoy, "utf8"), "decoy\n");
  });

  workspaceTest("canonicalRunnerTemp and boundedStepMs reject invalid directories and exhausted budgets", ({ root, files }) => {
    const alias = path.join(root, "temp-alias");
    fs.symlinkSync(root, alias, "dir");
    assert.equal(canonicalRunnerTemp({ RUNNER_TEMP: root }), root);
    assertThrowsEach(bad => canonicalRunnerTemp({ RUNNER_TEMP: bad }, "Fixture CI"),
      [ "", "relative-temp", path.join(root, "missing"), files.GITHUB_OUTPUT, alias ], /Fixture CI needs a canonical RUNNER_TEMP/);
    assert.equal(boundedStepMs(100_000, 30_000, 5_000, "Expired", 50_000), 30_000);
    assert.equal(boundedStepMs(100_000, 60_000, 5_000, "Expired", 80_000), 15_000);
    assertThrowsEach(([ d, now ]) => boundedStepMs(d, 60_000, 5_000, "Expired", now), [[ 100_000, 94_500 ], [ NaN, 0 ]], /Expired/);
  });
});

const profiles = job_1.profiles;
const pinNames = [
  "CORE_BUNDLE", "CORE_HANDOFF", "DPCPP_COMPONENT_BUNDLE", "DPCPP_COMPONENT_MANIFEST", "HOST_COMPONENT_BUNDLE",
  "HOST_COMPONENT_MANIFEST", "IO_BUNDLE", "IO_HANDOFF", "HERMES_BUNDLE", "HERMES_HANDOFF", "LINUX_HERMES_BUNDLE",
  "LINUX_TOOLS_BUNDLE", "LINUX_TOOLS_HANDOFF", "DPCPP_INPUTS_BUNDLE", "DPCPP_INPUTS_MANIFEST", "LINUX_SOURCES_BUNDLE",
  "HIP_HEADERS_BUNDLE", "HIP_HEADERS_HANDOFF", "CUDA_IMAGES_BUNDLE",
];
const ordinaryWindowsImports = [
  "advapi32.dll", "bcrypt.dll", "cfgmgr32.dll", "crypt32.dll", "dbghelp.dll", "dnsapi.dll", "gdi32.dll",
  "iphlpapi.dll", "kernel32.dll", "ncrypt.dll", "ntdll.dll", "ole32.dll", "oleaut32.dll", "powrprof.dll", "psapi.dll",
  "rpcrt4.dll", "secur32.dll", "setupapi.dll", "shell32.dll", "shlwapi.dll", "user32.dll", "userenv.dll", "uuid.dll",
  "version.dll", "winhttp.dll", "winmm.dll", "wsock32.dll", "ws2_32.dll",
];
const deadlineIn = seconds => String(Math.floor(Date.now() / 1000) + seconds);
const appPin = name => `MOM_NATIVE_WINDOWS_APPLICATION_${name}_SHA256`;
const defaultPins = () => Object.fromEntries(pinNames.map(name => [ appPin(name), "a".repeat(64) ]));
const putReadOnly = (file, value = "fixture\n", mode = 0o444) => { mkdir(path.dirname(file), 0o700); return writeFile(file, value, { flag: "wx", mode }); };
const parseGithubOutput = file => Object.fromEntries(fs.readFileSync(file, "utf8").trim().split("\n").map(l => l.split("=")));

function applicationJob(t) {
  const temp = plainTempDir(t, "mom-windows-application-job-", fs.realpathSync("/var/tmp"));
  const suffix = `ci-${Date.now()}${process.pid}-1`, buildRoot = path.join(temp, `native-windows-application-output-${suffix}`);
  const paths = {
    BUILD_OUTPUT: buildRoot, CONFIG_FILE: path.join(temp, `native-windows-application-config-${suffix}.json`),
    EXECUTABLE: path.join(buildRoot, "mom.exe"), RESULT_FILE: path.join(buildRoot, "result.json"),
    ENTRYPOINT_FILE: path.join(buildRoot, "entrypoint.json"),
  };
  return { temp, suffix, paths };
}

function appBuildReceipt(executable, configHash, hash = fileHash) {
  return {
    target: "x86_64-pc-windows-msvc", nativeRuntime: true, buildOnly: true, executed: false, publicationQualified: false,
    configHash, artifact: { path: executable, bytes: fs.statSync(executable).size, sha256: hash(executable) },
    application: { graphs: profiles.map(p => ({ factory: "mom_native_gpu_" + p.replaceAll("-", "_") })) },
  };
}

function composeFixture(suffix, allowedImports = ordinaryWindowsImports) {
  const { composeWindowsApplicationConfig } = require("../scripts/native-ci-windows-controller");
  const gpuHandoffs = profiles.map((profile, i) => ({
    profile, receiptSha256: String(i + 1).repeat(64), configSha256: String(i + 2).repeat(64), handoffSha256: String(i + 3).repeat(64),
  }));
  return composeWindowsApplicationConfig({
    ...controllerHandoffs({
      llvmDescriptor: windowsLlvmDescriptor(`/tmp/windows-host-sdk-${suffix}`), allowedImports,
      ioRoot: `/tmp/native-windows-controller-io-${suffix}`, compiler: `/tmp/linux-hermes-${suffix}/build/bin/shermes`,
      hermesRoot: `/tmp/native-windows-controller-hermes-${suffix}`,
    }),
    application: {
      core: "/app/core.lib", gpuReceipts: profiles.map(p => `/app/${p}/output/result.json`), gpuHandoffs,
      defaultCompiler: "dpcpp", tools: { llvmAr: "/tools/llvm-ar.exe", llvmObjcopy: "/tools/llvm-objcopy.exe" },
      sdk: {
        libraries: [], wholeArchives: [], objects: [], includeRoots: [ "/cuda/include", "/hip/include" ],
        nvmlHeader: "/cuda/include/nvml.h", hipDriverLibrary: "/host/runtime/amdhip64.lib",
        dpcppComponent: "/components/dpcpp", hostComponent: "/components/host", cudaImages: "/images/cuda-images.inc",
      },
    },
  });
}

function pinEnvironment(suffix) {
  const gpuPins = profiles.map((profile, i) => ({
    profile, bundleSha256: String(i + 1).repeat(64), receiptSha256: String(i + 2).repeat(64),
    configSha256: String(i + 3).repeat(64), handoffSha256: String(i + 4).repeat(64),
  }));
  return {
    ...defaultPins(),
    MOM_NATIVE_WINDOWS_APPLICATION_GPU_HANDOFFS_JSON: JSON.stringify(gpuPins), MOM_NATIVE_CI_SUFFIX: suffix,
  };
}

function fakeBuildDependencies(suffix, temp, manifests) {
  const restoreCalls = [], observed = { compose: null, imageAudit: null, buildArgs: null, buildEnvironment: null };
  const hash = file => file === "/opt/intel/oneapi/compiler/2026.2/bin/icx-cl" ? "f".repeat(64) : fileHash(file);
  const hermesCompiler = putReadOnly(path.join(temp, "fixture-hermes/shermes"), "fixture hermes compiler\n");
  const restoredFiles = {
    [`mom-native-dpcpp-cuda-inputs-${suffix}`]: r => { putReadOnly(path.join(r, "cuda/include/nvml.h")); putReadOnly(path.join(r, "cuda/include/cuda.h")); },
    [`native-windows-dpcpp-static-${suffix}`]: r => putReadOnly(path.join(r, "component.json"), manifests.dpcppManifest),
    [`native-windows-host-component-${suffix}`]: r => { putReadOnly(path.join(r, "component.json"), manifests.hostManifest); putReadOnly(path.join(r, "runtime/amdhip64.lib")); },
    [`native-rocm-hip-headers-${suffix}`]: r => putReadOnly(path.join(r, "include/hip/hip_runtime_api.h")),
    [`mom-native-cuda-images-handoff-${suffix}`]: r => putReadOnly(path.join(r, "cuda-images.inc")),
    [`native-linux-llvm-tools-${suffix}`]: r => { for (const n of [ "lld-link", "llvm-nm", "llvm-ar", "llvm-objcopy", "llvm-readobj" ]) { putReadOnly(path.join(r, "bin", n)); } },
  };
  const ci = {
    ciPaths: () => ({ suffix, runnerTemp: temp }),
    linuxSourceStatePaths: () => ({ sourceName: `mom-native-linux-source-prerequisites-${suffix}`, sourceTar: path.join(temp, `native-linux-sdk-state-${suffix}-sources.tar`) }),
    dpcppCudaInputsStatePaths: () => ({ name: `mom-native-dpcpp-cuda-inputs-${suffix}`, sdkTar: path.join(temp, `native-linux-dpcpp-cuda-inputs-${suffix}.tar`),
      manifest: `/tmp/mom-native-dpcpp-cuda-inputs-${suffix}/inputs.json`, cudaRoot: `/tmp/mom-native-dpcpp-cuda-inputs-${suffix}/cuda` }),
    hermesStatePaths: () => ({ sourceName: `mom-native-hermes-prerequisites-${suffix}`, sdkName: `mom-native-hermes-sdk-${suffix}`, sdkRoot: `/tmp/mom-native-hermes-sdk-${suffix}` }),
    cudaImagesStatePaths: () => ({ handoffRoot: `/tmp/mom-native-cuda-images-handoff-${suffix}` }),
    listState: (_file, roots) => roots,
    tarExpandedBytes: () => 1024,
    extractState: (file, destination, roots) => {
      restoreCalls.push({ file, destination, roots });
      for (const r of roots) { mkdir(path.join(destination, r), 0o700); restoredFiles[r]?.(path.join(destination, r)); }
    },
    verifyLinuxSources: () => undefined,
    auditDpcppCudaInputs: () => ({}),
    auditLinuxNativeSdkDescriptorCudaImages: state => {
      observed.imageAudit = Object.keys(state).sort();
      return { include: path.join(state.images.handoffRoot, "cuda-images.inc"), includeSha256: "e".repeat(64) };
    },
    buildWindowsHostSdkSourcesCi: () => ({ sdk_receipt_sha256: "a".repeat(64), descriptor_sha256: "b".repeat(64), files_provenance_sha256: "c".repeat(64) }),
    composeWindowsLlvmSdkDescriptor: () => ({ descriptor: { version: 1, tools: {}, windowsSdk: {}}}),
  };
  const deps = {
    ci, sourceInputs: { fileHash: hash, readBuildJsonSnapshot },
    linuxLlvmToolHandoffInputs: r => ({ toolRoot: path.join(r, "bin"), lldLink: path.join(r, "bin/lld-link"), llvmNm: path.join(r, "bin/llvm-nm") }),
    windowsControllerHandoffInputs: (r, exp) => ({ kind: exp.kind, handoff: path.join(r, "handoff.json"), handoffSha256: exp.handoffSha256,
      files: {}, ...(exp.kind === "hermes" ? { intelRuntime: {}} : { libraries: {}}) }),
    windowsNativeCoreHandoffInputs: r => ({ archive: path.join(r, "cpu-core.lib") }),
    windowsDpcppComponentInputs: r => ({ files: { [path.join(r, "component.json")]: hash(path.join(r, "component.json")) }}),
    windowsHostComponentInputs: r => ({ files: { [path.join(r, "component.json")]: hash(path.join(r, "component.json")) },
      runtimeInputs: { amdhip64: path.join(r, "runtime/amdhip64.lib") }}),
    windowsGpuHandoffInputs: (_f, exp) => ({ profile: exp.profile }),
    rocmHipHeaderInputs: r => ({ include: path.join(r, "include"), files: {}}),
    nativeHermesInputs: () => ({ artifacts: { compiler: hermesCompiler }, files: { [hermesCompiler]: hash(hermesCompiler) }}),
    composeWindowsApplicationConfig: input => { observed.compose = input; return { application: input.application }; },
    windowsSystemImports: () => ordinaryWindowsImports,
    windowsGpu: {
      windowsGpuHostSdkPins: () => ({ resultSha256: "a".repeat(64), descriptorSha256: "b".repeat(64), filesSha256: "c".repeat(64), overlaySha256: "d".repeat(64) }),
      windowsGpuDpcppManifest: (_f, manifestSha256, sourceSha256) => ({ source: { tarSha256: sourceSha256 }, manifestSha256 }),
    },
    spawnSync: (command, args, options) => {
      observed.buildArgs = { command, args };
      observed.buildEnvironment = options.env;
      const idx = args.indexOf("--native"), config = args[idx + 1], output = mkdir(args[idx + 2], 0o700);
      const binary = putReadOnly(path.join(output, "mom.exe"), "MZ\n");
      putReadOnly(path.join(output, "result.json"), JSON.stringify(appBuildReceipt(binary, hash(config), hash)) + "\n");
      putReadOnly(path.join(output, "entrypoint.json"), "{}\n");
      return { status: 0, signal: null, error: null };
    },
  };
  return { deps, restoreCalls, observed };
}

test.describe("Windows full-application CI job", { skip: process.platform !== "linux" && "Linux CI job harness" }, () => {
  test("admits the maintained ordinary Windows DLL set and rejects application DLLs", () => {
    const selected = require("../scripts/build-native-windows-controller").windowsSystemImports();
    assert.deepEqual(selected, ordinaryWindowsImports);
    assert.deepEqual(composeFixture(`ci-${Date.now()}${process.pid}-1`, selected).windowsSdk.allowedImports, ordinaryWindowsImports);
    assert.throws(() => composeFixture(`${Date.now()}${process.pid}-2`, [ ...selected, "mom.exe.dll" ]), /ordinary system DLLs/);
  });

  test("build restores the planned flat cohort and invokes the public release command", t => {
    const { temp, suffix, paths } = applicationJob(t), deadline = deadlineIn(900);
    const tempRoots = [ `native-windows-controller-io-${suffix}`, `native-windows-controller-hermes-${suffix}`, `native-linux-llvm-tools-${suffix}` ];
    const restoreRoots = [
      `native-windows-core-${suffix}`, `native-windows-dpcpp-static-${suffix}`, `native-windows-host-component-${suffix}`,
      ...tempRoots, `mom-native-hermes-prerequisites-${suffix}`, `mom-native-hermes-sdk-${suffix}`,
      `mom-native-dpcpp-cuda-inputs-${suffix}`, `mom-native-linux-source-prerequisites-${suffix}`,
      `native-rocm-hip-headers-${suffix}`, `mom-native-cuda-images-handoff-${suffix}`,
      ...profiles.map(p => `mom-native-windows-gpu-${p}-${suffix}`),
    ];
    for (const r of restoreRoots) {
      const location = path.join(tempRoots.includes(r) ? temp : "/tmp", r);
      assert.equal(fs.existsSync(location), false);
      t.after(() => fs.rmSync(location, { recursive: true, force: true }));
    }
    const manifests = { dpcppManifest: '{"fixture":"dpcpp"}\n', hostManifest: '{"fixture":"host"}\n' };
    const incoming = mkdir(path.join(temp, "incoming"), 0o700);
    const download = name => fileHash(putReadOnly(path.join(incoming, name), `bounded fixture archive: ${name}\n`));
    const bundles = {
      CORE_BUNDLE: `native-windows-core-${suffix}.tar`, DPCPP_COMPONENT_BUNDLE: `native-windows-dpcpp-static-${suffix}.tar`,
      HOST_COMPONENT_BUNDLE: `native-windows-host-component-${suffix}.tar`, IO_BUNDLE: `native-windows-controller-io-${suffix}.tar`,
      HERMES_BUNDLE: `native-windows-controller-hermes-${suffix}.tar`, LINUX_HERMES_BUNDLE: `native-linux-hermes-sdk-${suffix}.tar`,
      LINUX_TOOLS_BUNDLE: `native-linux-llvm-tools-${suffix}.tar`, DPCPP_INPUTS_BUNDLE: `native-linux-dpcpp-cuda-inputs-${suffix}.tar`,
      LINUX_SOURCES_BUNDLE: `native-linux-sdk-state-${suffix}-sources.tar`, HIP_HEADERS_BUNDLE: `native-rocm-hip-headers-${suffix}.tar`,
      CUDA_IMAGES_BUNDLE: `native-linux-cuda-images-${suffix}.tar`,
    };
    const pins = defaultPins();
    for (const [ name, file ] of Object.entries(bundles)) { pins[appPin(name)] = download(file); }
    pins[appPin("DPCPP_COMPONENT_MANIFEST")] = sha256(manifests.dpcppManifest);
    pins[appPin("HOST_COMPONENT_MANIFEST")] = sha256(manifests.hostManifest);
    pins["MOM_NATIVE_WINDOWS_APPLICATION_GPU_HANDOFFS_JSON"] = JSON.stringify(profiles.map(profile => ({
      profile, bundleSha256: download(`native-windows-gpu-${profile}-${suffix}.tar`),
      receiptSha256: "b".repeat(64), configSha256: "c".repeat(64), handoffSha256: "d".repeat(64),
    })));
    const { BUILD_OUTPUT: output, CONFIG_FILE: configFile } = paths;
    const githubOutput = writeFile(path.join(temp, "github-output"), "", { flag: "wx" });
    const environment = {
      PATH: process.env["PATH"], RUNNER_TEMP: temp, MOM_NATIVE_CI_SUFFIX: suffix, GITHUB_OUTPUT: githubOutput,
      MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2", MOM_CI_DEADLINE_EPOCH: deadline, ...pins,
    };
    const { deps, restoreCalls, observed } = fakeBuildDependencies(suffix, temp, manifests);
    job_1.runBuild(environment, deps);

    assert.equal(restoreCalls.length, 16);
    for (const row of restoreCalls) {
      assert.equal(path.dirname(row.file), incoming);
      assert.equal(fs.existsSync(row.file), false);
      assert.ok(row.roots.every(r => fs.statSync(path.join(row.destination, r)).isDirectory()));
    }
    assert.deepEqual(restoreCalls.filter(r => tempRoots.includes(r.roots[0])).map(r => r.destination), Array(3).fill(temp));
    assert.ok(restoreCalls.filter(r => !tempRoots.includes(r.roots[0])).every(r => r.destination === "/tmp"));

    const app = observed.compose.application, cudaInclude = `/tmp/mom-native-dpcpp-cuda-inputs-${suffix}/cuda/include`;
    assert.deepEqual(app.gpuHandoffs.map(r => r.profile).sort(), [ ...profiles ].sort());
    assert.equal(app.core, `/tmp/native-windows-core-${suffix}/cpu-core.lib`);
    assert.deepEqual(app.sdk.includeRoots, [ cudaInclude, `/tmp/native-rocm-hip-headers-${suffix}/include` ]);
    assert.equal(app.sdk.nvmlHeader, path.join(cudaInclude, "nvml.h"));
    assert.equal(app.sdk.hipDriverLibrary, `/tmp/native-windows-host-component-${suffix}/runtime/amdhip64.lib`);
    assert.deepEqual(observed.compose.allowedImports, ordinaryWindowsImports);
    assert.deepEqual(observed.imageAudit, [ "images" ]);
    assert.equal(environment["MOM_NATIVE_WINDOWS_HOST_SDK_DEADLINE_EPOCH"], deadline);
    assert.equal(environment["MOM_NATIVE_WINDOWS_HOST_SDK_OUTPUT_DIR"], path.join(temp, `mom-native-windows-host-sdk-${suffix}/native-windows-host-sdk-${suffix}`));
    assert.equal(environment["MOM_NATIVE_WINDOWS_HOST_SDK_METADATA_TAR"], path.join(temp, `native-windows-host-sdk-${suffix}-metadata.tar`));

    assert.deepEqual(Object.keys(observed.buildEnvironment).filter(k => k.startsWith("MOM_NATIVE_WINDOWS_APPLICATION_") || k === "MOM_CI_DEADLINE_EPOCH"), []);
    assertProperties(observed.buildEnvironment, { MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2" });
    assert.equal(observed.buildArgs.command, path.join(repo, "scripts/run-bounded-native-ci.sh"));
    assert.equal(observed.buildArgs.args[0], fs.realpathSync("/usr/bin/timeout"));
    assert.deepEqual(observed.buildArgs.args.slice(observed.buildArgs.args.indexOf("--native") - 4),
      [ "npm", "run", "build:release", "--", "--native", configFile, output ]);
    assert.equal(fs.existsSync(path.join(output, "mom.exe")), true);
    assert.deepEqual(parseGithubOutput(githubOutput), {
      build_output: output, config_file: configFile, executable: path.join(output, "mom.exe"),
      result_file: path.join(output, "result.json"), entrypoint_file: path.join(output, "entrypoint.json"),
    });
  });

  test("validates job envelopes, tampered downloads, pin cohorts, and aggregate seal deadlines", t => {
    const { temp, suffix, paths } = applicationJob(t);
    const minDeps = { ci: { ciPaths: () => ({ suffix, runnerTemp: temp }) }};
    const buildEnv = { ...pinEnvironment(suffix), RUNNER_TEMP: temp, MOM_AOT_BUILD_ONLY: "1", MOM_CI_DEADLINE_EPOCH: deadlineIn(900) };
    assert.throws(() => job_1.runBuild({ ...buildEnv, MOM_BUILD_JOBS: "3" }, minDeps), /MOM_BUILD_JOBS/);
    assert.throws(() => job_1.runBuild({ ...buildEnv, MOM_BUILD_JOBS: "4", MOM_CI_DEADLINE_EPOCH: "1" }, minDeps), /aggregate deadline is invalid or expired/);

    const download = putReadOnly(path.join(temp, `incoming/native-windows-core-${suffix}.tar`), "tampered\n");
    const { deps, restoreCalls } = fakeBuildDependencies(suffix, temp, { dpcppManifest: "{}\n", hostManifest: "{}\n" });
    assert.throws(() => job_1.runBuild({ ...buildEnv, MOM_BUILD_JOBS: "4" }, deps), /differs from its external same-run SHA-256: native-windows-core-/);
    assert.deepEqual(restoreCalls, []);
    assert.equal(fs.existsSync(download), true);

    const output = writeFile(path.join(temp, "github-output"), "", { flag: "wx" });
    const basePins = { ...pinEnvironment(suffix), GITHUB_OUTPUT: output };
    job_1.runPins(basePins);
    const gpuJson = JSON.parse(basePins.MOM_NATIVE_WINDOWS_APPLICATION_GPU_HANDOFFS_JSON);
    const duplicated = structuredClone(gpuJson), extraKey = structuredClone(gpuJson);
    duplicated[4].profile = duplicated[0].profile;
    extraKey[1].note = "x";
    assertThrowsEach(overrides => job_1.runPins({ ...basePins, ...overrides }), [
      [{ MOM_NATIVE_WINDOWS_APPLICATION_GPU_HANDOFFS_JSON: JSON.stringify(duplicated) }, /exact five/ ],
      [{ MOM_NATIVE_WINDOWS_APPLICATION_GPU_HANDOFFS_JSON: JSON.stringify(extraKey) }, /exact five/ ],
      [{ MOM_NATIVE_WINDOWS_APPLICATION_GPU_HANDOFFS_JSON: "[" }, /invalid JSON/ ],
      [{ MOM_NATIVE_WINDOWS_APPLICATION_CORE_BUNDLE_SHA256: "bad" }, /malformed/ ],
      [{ MOM_NATIVE_CI_SUFFIX: "0/1" }, /MOM_NATIVE_CI_SUFFIX/ ],
    ]);
    assert.equal(fs.readFileSync(output, "utf8"), "");

    const sealBase = { RUNNER_TEMP: temp, MOM_NATIVE_CI_SUFFIX: suffix };
    const badDeadline = { ...sealBase, MOM_CI_DEADLINE_EPOCH: "1", ...paths };
    assertThrowsEach(job_1.runSeal, [{ ...sealBase, ...paths }, { ...badDeadline }], /aggregate deadline is invalid or expired/);
    const cli = runNode("scripts/ci/windows-application.js", [ "seal" ], { env: { ...process.env, ...badDeadline }});
    assert.equal(cli.status, 1);
    assert.match(cli.stderr, /^\[native-ci\] .*aggregate deadline is invalid or expired/m);
    assert.ok(!fs.existsSync(`/tmp/native-windows-application-build-${suffix}`) &&
      !fs.existsSync(path.join(temp, `native-windows-application-build-${suffix}.tar`)));
  });

  test("composes config and seals only the raw executable plus compact evidence", t => {
    const ci = require("../scripts/native-ci-job"), { temp, suffix, paths } = applicationJob(t);
    mkdir(paths.BUILD_OUTPUT, 0o700);
    const configFile = putReadOnly(paths.CONFIG_FILE, JSON.stringify(composeFixture(suffix), null, 2) + "\n");
    const executable = putReadOnly(paths.EXECUTABLE, Buffer.from("MZ\0fixture-only\n"), 0o555);
    const evidenceName = `native-windows-application-build-${suffix}`, archive = path.join(temp, evidenceName + ".tar");
    t.after(() => fs.rmSync(`/tmp/${evidenceName}`, { recursive: true, force: true }));

    const executableSha256 = fileHash(executable), configSha256 = fileHash(configFile), result = appBuildReceipt(executable, configSha256);
    const resultFile = putReadOnly(paths.RESULT_FILE, JSON.stringify(result, null, 2) + "\n");
    putReadOnly(paths.ENTRYPOINT_FILE, JSON.stringify({
      version: 1, target: "win32", configFile, configHash: configSha256, source: { path: executable, sha256: executableSha256 },
      artifact: result.artifact, producerReceipt: { path: resultFile, sha256: fileHash(resultFile) }, buildOnly: true, publicationQualified: false,
    }, null, 2) + "\n");
    const output = writeFile(path.join(temp, "github-output"), "", { flag: "wx" });

    job_1.runSeal({ RUNNER_TEMP: temp, MOM_NATIVE_CI_SUFFIX: suffix, GITHUB_OUTPUT: output, MOM_CI_DEADLINE_EPOCH: deadlineIn(300), ...paths });
    const values = parseGithubOutput(output);
    assert.deepEqual(Object.keys(values), [ "executable_sha256", "build_handoff_bundle_sha256", "build_handoff_sha256" ]);
    assert.equal(values.executable_sha256, executableSha256);
    assert.equal(values.build_handoff_bundle_sha256, fileHash(archive));
    assert.deepEqual(ci.listState(archive, [ evidenceName ]).map(m => m.replace(/\/$/, "")).sort(),
      [ evidenceName, ...[ "application-config.json", "entrypoint.json", "handoff.json", "result.json" ].map(n => `${evidenceName}/${n}`) ].sort());

    const restored = mkdir(path.join(temp, "restored-evidence"), 0o700);
    ci.extractState(archive, restored, [ evidenceName ], [ evidenceName ], 30000);
    const handoffFile = path.join(restored, evidenceName, "handoff.json"), handoff = readJson(handoffFile);
    assert.equal(values.build_handoff_sha256, fileHash(handoffFile));
    assert.equal(handoff.artifact.sha256, executableSha256);
    assert.deepEqual(handoff.gpuHandoffs.map(r => r.profile).sort(), [ ...profiles ].sort());
  });
});
