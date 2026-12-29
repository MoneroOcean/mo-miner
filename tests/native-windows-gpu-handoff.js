"use strict";

const { test, assert, fs, path, editJson, fixtureTests, readJson, tempDir, writeJson, testRows, repo, fixtureTest,
  trySymlink, writeArchive, os, assertProperties, assertThrowsEach, mkdir, sha256: sha, writeFile, sha256, describe,
  storedZip, writeFiles, withEnv, rewriteReadOnly } = require("./common/host-test");
const sourceIO = require("../scripts/build-source-inputs");

const { fileHash, nativeSourceInputs, scriptIdentity } = sourceIO;
const { windowsGpuHandoffInputs } = require("../scripts/native-windows-application");
const { gpuHandoff, controllerHandoffs, save, writeIoSupport, writeHermesSupport,
  handoffFiles } = require("./common/local-native-windows");
const { ioPins } = require("../scripts/build-native-io");
const { windowsNativeCoreHandoffInputs, composeWindowsApplicationConfig,
  composeWindowsApplicationDescriptor } = require("../scripts/native-ci-windows-controller");
const { windowsControllerHandoffInputs, windowsLocalControllerHandoffInputs,
  validateIntelRuntimeMetadata } = require("../scripts/build-local-native-windows-support-command");
const { opensslPin } = require("../scripts/build-native-openssl");
const { hermesPins } = require("../scripts/build-native-hermes");
const intelRuntimeCatalog = require("../runtime/windows-intel-runtime.json");

function fixture(t) {
  const root = tempDir(t, "mom-windows-gpu-handoff-");
  const output = path.join(root, "output"), isolated = path.join(output, "isolated");
  fs.mkdirSync(isolated, { recursive: true });
  const profile = "dpcpp", configFile = writeJson(path.join(root, "config.json"), { profile }),
    objectFile = path.join(isolated, "object-0000.obj");
  fs.writeFileSync(objectFile, Buffer.from([ 0x64, 0x86, 0, 0 ]));
  const objects = [{ path: objectFile, bytes: fs.statSync(objectFile).size, sha256: fileHash(objectFile) }],
    isolationFile = writeJson(path.join(isolated, "result.json"), { profile }),
    // Deliberately unsorted: producer receipts preserve original receipt insertion order.
    sdkInputs = { "/original/producer/zeta.exe": "a".repeat(64), [configFile]: fileHash(configFile), "/original/producer/alpha.h": "b".repeat(64) },
    { graphFile: receiptFile, handoffFile, pin: expected } = gpuHandoff(root, {
      version: 1, profile, factory: "mom_native_gpu_dpcpp", configFile, configSha256: fileHash(configFile),
      isolation: isolationFile, objects, sdkInputs, sourceState: {},
    });
  return { root, output, isolated, profile, configFile, receiptFile, isolationFile, objectFile, handoffFile, expected,
    read: () => windowsGpuHandoffInputs(receiptFile, expected) };
}

test.describe("Windows GPU compact handoff admission", () => {
  const handoffTest = fixtureTests({}, fixture);
  handoffTest("a compact same-run handoff admits producer SDK provenance without opening those historical paths", f => {
    const result = f.read();
    assert.equal(result.profile, f.profile);
    assert.equal(result.graph.sdkInputs["/original/producer/zeta.exe"], "a".repeat(64));
    assert.equal(result.files[f.objectFile], fileHash(f.objectFile));
    assert.equal(result.files[f.handoffFile], f.expected.handoffSha256);
    assert.equal(Object.hasOwn(result.files, "/original/producer/zeta.exe"), false);
  });

  handoffTest("receipt, config and handoff require their distinct external pins", f => {
    for (const changed of [
      { receiptSha256: "0".repeat(64) }, { configSha256: "1".repeat(64) }, { handoffSha256: "2".repeat(64) },
    ]) {
      const selected = { ...f.expected, ...changed };
      assert.throws(() => windowsGpuHandoffInputs(f.receiptFile, selected), /pin|receipt|configuration/i);
    }
  });

  function rejectRepinned(name, mutate, error) {
    handoffTest(name, f => {
      editJson(f.handoffFile, h => mutate(h, f));
      f.expected.handoffSha256 = fileHash(f.handoffFile);
      assert.throws(() => f.read(), error);
    });
  }
  rejectRepinned("receipt and handoff SDK maps must match, while original receipt key order is preserved", (h, f) => {
    assert.deepEqual(Object.keys(readJson(f.receiptFile).sdkInputs), [ "/original/producer/zeta.exe", f.configFile, "/original/producer/alpha.h" ]);
    h.sdkInputs["/original/producer/zeta.exe"] = "c".repeat(64);
  }, /SDK map/);
  rejectRepinned("handoff rejects an incomplete or substituted inventory even under a new external pin",
    h => { h.files.pop(); }, /inventory/);

  test("payload byte changes and extra extracted files are rejected", t => {
    const changed = fixture(t); fs.appendFileSync(changed.objectFile, "changed");
    assert.throws(() => changed.read(), /payload differs/);

    const extra = fixture(t); fs.writeFileSync(path.join(extra.isolated, "unexpected.obj"), "extra");
    assert.throws(() => extra.read(), /extra, missing or substituted/);
  });

  handoffTest("profile and descriptor shape cannot be substituted", f => {
    assert.throws(() => windowsGpuHandoffInputs(f.receiptFile, { ...f.expected, profile: "acpp-cuda" }), /pin|receipt/);
    assert.throws(() => windowsGpuHandoffInputs(f.receiptFile, { ...f.expected, extra: true }), /external SHA/);
  });
});

const currentSources = nativeSourceInputs(repo, "cpu");

function fixture_1(t) {
  const root = fs.realpathSync(tempDir(t, "mom-native-win-core-handoff-")),
    bundle = path.join(root, "native-windows-core-ci-654321-3"),
    archive = writeArchive(path.join(bundle, "cpu-core.lib")),
    archiveSha256 = fileHash(archive), archiveBytes = fs.statSync(archive).size, producerPath = "C:\\agent\\_temp\\core\\cpu-core.lib",
    receiptFile = writeJson(path.join(bundle, "inputs.json"), {
      version: 1, target: "win32", gpu: true, portable: true,
      compiler: { version: "2026.2.0", target: "x86_64-pc-windows-msvc" }, objectSha256: archiveSha256, objects: [ producerPath ],
      archive: { path: producerPath, bytes: archiveBytes, sha256: archiveSha256, coffTableCount: 1, machineCount: 1, x64MachineCount: 1, stubs: false },
      sourceState: currentSources,
      headerHashes: { "C:\\agent\\_temp\\libuv\\include\\uv.h": "1".repeat(64), "C:\\agent\\_temp\\libuv\\include\\uv\\win.h": "2".repeat(64) },
      buildOnly: true, executed: false, publicationQualified: false,
    }),
    handoffFile = writeJson(path.join(bundle, "handoff.json"), {
      format: "mom-native-windows-core-handoff-v1", target: "win32", architecture: "x64",
      archive: { file: "cpu-core.lib", bytes: archiveBytes, sha256: archiveSha256 },
      producer: { script: "scripts/build-native-windows-core.js", receipt: "inputs.json", receiptSha256: fileHash(receiptFile) },
      libuv: { version: "1.51.0", archiveSha256: ioPins.libuv.sha256, fetchReceiptSha256: "3".repeat(64) },
      buildOnly: true, executed: false, publicationQualified: false,
    });
  return { bundle, archive, receiptFile, handoffFile, handoffSha256: fileHash(handoffFile), receiptBytes: fs.readFileSync(receiptFile) };
}

/** Mutations deliberately exercise malformed receipt shapes. */
function rewriteReceipt(f, update) {
  editJson(f.receiptFile, update);
  editJson(f.handoffFile, handoff => { handoff.producer.receiptSha256 = fileHash(f.receiptFile); });
  return fileHash(f.handoffFile);
}

const admit = (f, pin = fileHash(f.handoffFile)) => windowsNativeCoreHandoffInputs(f.bundle, { handoffSha256: pin });
const rejects = (f, pattern) => assert.throws(() => admit(f), pattern);

test.describe("Windows native Core handoff admission", () => {
  test("admits the exact source-current portable Core handoff without rewriting its receipt", t => {
    const f = fixture_1(t), admitted = admit(f, f.handoffSha256);
    assert.equal(admitted.kind, "core"); assert.equal(admitted.archive, f.archive);
    assert.equal(admitted.archiveSha256, fileHash(f.archive)); assert.equal(admitted.receiptSha256, fileHash(f.receiptFile));
    assert.equal(fs.readFileSync(f.receiptFile).compare(f.receiptBytes), 0);
    assert.deepEqual(Object.keys(admitted.files).sort(), [ f.archive, f.handoffFile, f.receiptFile ].sort());
  });

  fixtureTest("requires the externally pinned handoff hash", fixture_1, (f) => {
    assert.throws(() => admit(f, "0".repeat(64)), /producer contract/);
    assert.throws(() => windowsNativeCoreHandoffInputs(f.bundle, { handoffSha256: "not-a-hash" }), /external handoff SHA/);
  });

  test("rejects a non-ar static archive even when its hash is consistently rebound", t => {
    const f = fixture_1(t); fs.writeFileSync(f.archive, "!<thin>\n");
    const digest = fileHash(f.archive), bytes = fs.statSync(f.archive).size;
    const pin = rewriteReceipt(f, r => { r.objectSha256 = digest; r.archive.sha256 = digest; r.archive.bytes = bytes; });
    editJson(f.handoffFile, h => { h.archive.sha256 = digest; h.archive.bytes = bytes; });
    rejects(f, /archive differs/);
    assert.notEqual(pin, fileHash(f.handoffFile));
  });

  testRows("rejects drifted, malformed, oversized, stale, or unlisted receipts and bundle members", () => [
    [ f => fs.writeFileSync(f.archive, "changed\n"), /archive differs/ ],
    [ f => fs.appendFileSync(f.receiptFile, " "), /producer contract/ ],
    [ f => fs.writeFileSync(f.receiptFile, "{invalid\n"), /invalid JSON/ ],
    [ f => fs.truncateSync(f.receiptFile, 8 * 1024 * 1024 + 1), /bounded canonical regular file/ ],
    [ f => fs.writeFileSync(path.join(f.bundle, "unexpected.txt"), "not part of the handoff\n"), /unexpected members/ ],
    [ f => rewriteReceipt(f, r => { r.target = "linux"; }), /producer receipt fails/ ],
    [ f => rewriteReceipt(f, r => { r.compiler.version = "2025.1.0"; }), /producer receipt fails/ ],
    [ f => rewriteReceipt(f, r => { r.compiler.target = "x86_64-unknown-linux-gnu"; }), /producer receipt fails/ ],
    [ f => rewriteReceipt(f, r => { r.archive.stubs = true; }), /producer receipt fails/ ],
    [ f => rewriteReceipt(f, r => { r.archive.x64MachineCount = 0; }), /producer receipt fails/ ],
    [ f => rewriteReceipt(f, r => { r.sourceState = { ...r.sourceState, files: { ...r.sourceState.files, "native/not-a-real-source.cpp": "4".repeat(64) }}; }), /source inputs are stale/ ],
    [ f => rewriteReceipt(f, r => { r.headerHashes = { "C:\\agent\\_temp\\libuv\\include\\uv.h": "1".repeat(64) }; }), /omits its exact libuv/ ],
  ], ([ mutate, pattern ], t) => {
    const f = fixture_1(t); mutate(f); rejects(f, pattern);
  });

  test("rejects symlinked, hard-linked, noncanonical, and redirected archive or bundle paths", t => {
    const sym = fixture_1(t), target = path.join(path.dirname(sym.bundle), "archive-target.lib");
    fs.renameSync(sym.archive, target);
    if (trySymlink(sym.archive, target, "file")) { rejects(sym, /archive differs/); }

    const hard = fixture_1(t);
    try { fs.linkSync(hard.archive, path.join(path.dirname(hard.bundle), "archive-hardlink.lib")); rejects(hard, /archive differs/); } catch (error) { if (process.platform !== "win32") { throw error; } }

    const f = fixture_1(t), noncanonical = path.dirname(f.bundle) + path.sep + "." + path.sep + path.basename(f.bundle);
    assert.throws(() => windowsNativeCoreHandoffInputs(noncanonical, { handoffSha256: f.handoffSha256 }), /canonical root/);
    const link = path.join(path.dirname(f.bundle), "bundle-link");
    if (trySymlink(link, f.bundle, "junction")) {
      assert.throws(() => windowsNativeCoreHandoffInputs(link, { handoffSha256: f.handoffSha256 }), /redirected/);
    }
  });
});

// Reader-result fixtures. Malformed cases intentionally mutate this shape.
function inputs() {
  const root = path.join(os.tmpdir(), "native-windows-controller-42-1"), sdkRoot = path.join(root, "windows-host-sdk"),
    sdk = file => path.join(sdkRoot, file);
  return controllerHandoffs({
    ioRoot: path.join(root, "io"), hermesRoot: path.join(root, "hermes"),
    compiler: "/tmp/linux-hermes-sdk/build/bin/shermes", allowedImports: [ "kernel32.dll", "ws2_32.dll" ],
    llvmDescriptor: { version: 1,
      tools: { clangCl: "/tools/icx-cl.exe", lldLink: "/tools/lld-link.exe", llvmNm: "/tools/llvm-nm.exe",
        clangResourceInclude: "/tools/resource/include" },
      windowsSdk: { sourceRoot: sdkRoot, overlay: sdk("overlay.json"),
        includeRoots: [ sdk("msvc/include"), sdk("sdk/include") ],
        libraryRoots: [ sdk("sdk/lib/ucrt"), sdk("sdk/lib/um"), sdk("msvc/lib") ],
        msvcLibraries: [ sdk("msvc/lib/libcmt.lib") ], ucrtLibraries: [ sdk("sdk/lib/ucrt/libvcruntime.lib") ],
        importLibraries: [ sdk("sdk/lib/um/kernel32.lib") ]}},
  });
}

function application() {
  return { core: "/app/core.lib", gpuReceipts: [ "/app/gpu-result.json" ], defaultCompiler: "acpp-hip",
    tools: { llvmAr: "/tools/llvm-ar.exe", llvmObjcopy: "/tools/llvm-objcopy.exe" },
    sdk: { libraries: [ "/app/gpu.lib" ], wholeArchives: [ "/app/runtime.lib" ], objects: [],
      includeRoots: [ "/app/include" ],
      nvmlHeader: "/app/include/nvml.h", hipDriverLibrary: "/app/amdhip64.lib" }};
}

test.describe("Windows full-controller descriptor composer", () => {
  test("local reader results compose the same descriptor without CI handoff records", () => {
    const ci = inputs(), local = structuredClone(ci);
    local.io = { libraries: local.io.libraries };
    local.hermes = { hermes: local.hermes.hermes, intelRuntime: local.hermes.intelRuntime };
    assert.deepEqual(composeWindowsApplicationDescriptor(local), composeWindowsApplicationConfig(ci));
    assert.throws(() => composeWindowsApplicationConfig(local), /same-run admitted io handoff/);
  });

  testRows("local composition retains tool, Intel runtime, import and application guards", () => [
    row => { delete row.allowedImports; },
    row => { row.allowedImports = [ "unreviewed-runtime.dll" ]; },
    row => { row.llvmDescriptor.windowsSdk.libraryRoots.pop(); },
    row => { row.hermesAot.files = {}; },
    row => { row.application = { core: "/app/core.lib" }; },
  ], (mutate) => {
    const selected = inputs(); mutate(selected);
    assert.throws(() => composeWindowsApplicationDescriptor(selected));
  });

  test("preserves the admitted LLVM arrays, composes same-run IO/Hermes values, and passes optional application", () => {
    const selected = inputs(), original = structuredClone(selected.llvmDescriptor), config = composeWindowsApplicationConfig(selected);
    assert.deepEqual(config.tools, { ...original.tools, ...selected.tools });
    assert.deepEqual(config.hermes, { ...selected.hermes.hermes, shermaot: selected.tools.shermaot });
    assert.deepEqual(config.libraries, selected.io.libraries);
    assert.deepEqual(config.windowsSdk, { ...original.windowsSdk, allowedImports: selected.allowedImports });
    assert.equal(Object.hasOwn(config, "application"), false);
    const app = application();
    selected.application = app;
    selected.tools.llvmObjdump = "/tools/llvm-objdump.exe";
    const full = composeWindowsApplicationConfig(selected);
    assert.deepEqual(full.application, app);
    assert.equal(full.tools.llvmObjdump, selected.tools.llvmObjdump);
  });

  test("rejects wrong role, missing Intel runtime paths, unbound shermaot, bad imports, and partial application", () => {
    assert.equal(Object.hasOwn(composeWindowsApplicationConfig(inputs()), "application"), false);
    for (const [ mutate, pattern ] of [
      [ row => { delete row.io.handoffSha256; }, /same-run admitted io handoff/ ],
      [ row => { row.io.kind = "hermes"; }, /same-run admitted io handoff/ ],
      [ row => { row.llvmDescriptor.windowsSdk.libraryRoots.pop(); }, /does not retain the admitted Hermes Intel runtime/ ],
      [ row => { row.llvmDescriptor.windowsSdk.msvcLibraries.pop(); }, /does not retain the admitted Hermes Intel runtime/ ],
      [ row => { row.tools.shermaot = "/tools/other-shermaot"; }, /not bound to the admitted Linux Hermes/ ],
      [ row => { row.hermesAot.files = {}; }, /not bound to the admitted Linux Hermes/ ],
      [ row => { delete row.allowedImports; }, /input is incomplete/ ],
      [ row => { row.allowedImports = [ "kernel32.dll", "unreviewed-runtime.dll" ]; }, /ordinary system DLLs/ ],
      [ row => { row.application = { core: "/app/core.lib" }; }, /Invalid Windows application Core/ ],
    ]) {
      const selected = inputs(); mutate(selected);
      assert.throws(() => composeWindowsApplicationConfig(selected), pattern);
    }
  });
});

const suffix = "ci-12345-1", historicalFetcherSha256 = "235a3d8ca4cd3b78fd5f1c5f7da74db4241acf501e2e84d47fb8470253fa1ac6";

// Controller bundles inventory the whole tree except for the handoff itself.
function seal(root, handoff) {
  const files = fs.readdirSync(root, { recursive: true, withFileTypes: true })
    .filter(e => !e.isDirectory()).map(e => path.join(e.parentPath, e.name));
  handoff.files = handoffFiles(root, files.filter(file => file !== path.join(root, "handoff.json")));
  return fileHash(save(root, "handoff.json", handoff));
}

function reseal(root, handoff) {
  for (const p of handoff.producers) {
    p.receiptSha256 = fileHash(path.join(root, p.receipt));
    if (p.plan) { p.planSha256 = fileHash(path.join(root, p.plan)); }
  }
  return seal(root, handoff);
}

function makeHandoff(root, kind, scope, producers, sourceReceipts, omitted) {
  for (const receipt of sourceReceipts) {
    receipt.sha256 = fileHash(path.join(root, receipt.file));
    if (receipt.rootsFile) { receipt.rootsSha256 = fileHash(path.join(root, receipt.rootsFile)); }
  }
  const handoff = {
    version: 1, format: "mom-windows-controller-support-handoff-v1", target: "win32", architecture: "x64", kind,
    buildOnly: true, executed: false, publicationQualified: false, scope, producers, sourceReceipts, omitted,
  };
  return { root, handoff, expected: { kind, handoffSha256: reseal(root, handoff) }};
}

function ioFixture(t) {
  const root = path.join(tempDir(t, "mom-win-handoff-"), "io");
  writeIoSupport(root, path.join(root, "provenance"), { handoff: true });
  return makeHandoff(root, "io", "Selected build-only I/O/OpenSSL source closure.", [
    { script: "scripts/build-native-io.js", receipt: "io-sdk/result.json" },
    { script: "scripts/build-native-openssl.js", receipt: "openssl-sdk/result.json" },
  ], [
    { file: "provenance/io-fetch.json", archives: { libuv: ioPins.libuv.sha256, zlib: ioPins.zlib.sha256 }},
    { file: "provenance/openssl-fetch.json", archives: { openssl: opensslPin.sha256 }},
  ], [ "OpenSSL source/build trees", "openssl.exe", "compiler/build tools", "DLLs" ]);
}

function hermesFixture(t, shareCCompiler = false, includeRootLicense = false) {
  const root = path.join(tempDir(t, "mom-win-handoff-"), "hermes"),
    gitRoot = `/tmp/mom-native-hermes-prerequisites-${suffix}/roots/hermes`;
  writeHermesSupport(path.join(root, "hermes"), path.join(root, "provenance"), gitRoot,
    { handoff: true, shareCCompiler, includeRootLicense });
  return makeHandoff(root, "hermes", "Selected build-only Hermes source/config/static closure; AOT compiler is separate.",
    [{ script: "scripts/build-native-hermes.js", receipt: "hermes/result.json", plan: "hermes/before.json" }],
    [{ file: "provenance/hermes-fetch.json", rootsFile: "provenance/hermes-roots.json", revision: hermesPins.revision }],
    [ "Hermes Git/build trees", "shermes.exe", "hermesPublic.lib", "compiler/build tools", "DLLs" ]);
}

function updateSourceFetch(f, relative, update, rebindHandoff = true) {
  const file = path.join(f.root, relative);
  editJson(file, update, true);
  if (rebindHandoff) {
    f.handoff.sourceReceipts.find(r => r.file === relative).sha256 = fileHash(file);
    f.expected.handoffSha256 = seal(f.root, f.handoff);
  }
}

function updateHermesProducer(f, update) {
  const result = readJson(path.join(f.root, "hermes/result.json")), before = readJson(path.join(f.root, "hermes/before.json"));
  update(result, before);
  save(f.root, "hermes/result.json", result);
  save(f.root, "hermes/before.json", before);
  f.expected.handoffSha256 = reseal(f.root, f.handoff);
}

test.describe("Windows controller support handoff admission", () => {
  test("admits local Windows-to-WSL transport identities without rewriting receipts and rejects bad IDs or tampering", t => {
    const localBuildId = "12345678-1234-4234-9234-123456789abc";
    for (const [ kind, makeFixture ] of [[ "io", ioFixture ], [ "hermes", hermesFixture ]]) {
      const f = makeFixture(t), ci = windowsControllerHandoffInputs(f.root, f.expected);
      const receipts = f.handoff.producers.map(r => [ r.receipt, fileHash(path.join(f.root, r.receipt)) ]);
      f.handoff.localBuildId = localBuildId;
      const handoffSha256 = seal(f.root, f.handoff);
      const local = windowsLocalControllerHandoffInputs(f.root, { kind, localBuildId, handoffSha256 });
      assertProperties(local, { localBuildId, kind: ci.kind });
      assert.deepEqual(local.files, { ...ci.files, [ci.handoff]: handoffSha256 });
      for (const [ file, hash ] of receipts) { assert.equal(fileHash(path.join(f.root, file)), hash); }
      assert.throws(() => windowsControllerHandoffInputs(f.root, { ...f.expected, handoffSha256 }), /role or build-only boundary/);
    }

    const f = ioFixture(t);
    f.handoff.localBuildId = localBuildId;
    let pin = seal(f.root, f.handoff);
    assert.throws(() => windowsLocalControllerHandoffInputs(f.root, { kind: "io", localBuildId: "not-a-local-build", handoffSha256: pin }), /local build identity/);
    assert.throws(() => windowsLocalControllerHandoffInputs(f.root, { kind: "io", localBuildId: "12345678-1234-4234-9234-123456789abd", handoffSha256: pin }), /role or build-only boundary/);
    delete f.handoff.localBuildId;
    pin = seal(f.root, f.handoff);
    assert.throws(() => windowsLocalControllerHandoffInputs(f.root, { kind: "io", localBuildId, handoffSha256: pin }), /role or build-only boundary/);

    f.handoff.localBuildId = localBuildId;
    pin = seal(f.root, f.handoff);
    fs.appendFileSync(path.join(f.root, "io-sdk/lib/uv_a.lib"), "corrupted");
    assert.throws(() => windowsLocalControllerHandoffInputs(f.root, { kind: "io", localBuildId, handoffSha256: pin }));
  });

  test("validates optional Intel runtime manifests against both producer and catalog pins", t => {
    assert.equal(validateIntelRuntimeMetadata({ files: []}, "C:\\Tools\\icx-cl.exe", {}), undefined);
    const f = hermesFixture(t, true), cc = "C:\\Tools\\icx-cl.exe";
    updateHermesProducer(f, (res, bef) => { res.fingerprints[cc] = intelRuntimeCatalog.compiler.sha256; bef.fingerprints = res.fingerprints; });
    const fingerprints = readJson(path.join(f.root, "hermes/result.json")).fingerprints;
    const makeMeta = () => ({
      compiler: { path: cc, sha256: fingerprints[cc] },
      libraries: intelRuntimeCatalog.libraries.map(r => ({ name: r.name, path: r.path, bytes: r.bytes, sha256: r.sha256 })),
      licenses: intelRuntimeCatalog.licenses.map(r => ({ path: r.path, bytes: r.bytes, sha256: r.sha256 })),
    });
    const rowsOf = m => [ ...m.libraries, ...m.licenses ].map(r => ({ path: r.path, bytes: r.bytes, sha256: r.sha256 }));
    const meta = makeMeta(), admitted = validateIntelRuntimeMetadata({ intelRuntime: meta, files: rowsOf(meta) }, cc, fingerprints);
    assert.equal(admitted.compiler.sha256, intelRuntimeCatalog.compiler.sha256);
    assert.deepEqual([ admitted.libraries, admitted.licenses ], [ meta.libraries, meta.licenses ]);
    assert.equal(Object.hasOwn(admitted.libraries[0], "source"), false);

    assertThrowsEach(mutate => {
      const m = makeMeta(), rows = rowsOf(m);
      mutate(m, rows);
      return validateIntelRuntimeMetadata({ intelRuntime: m, files: rows }, cc, fingerprints);
    }, [
      [ m => { m.compiler.sha256 = sha("different compiler"); }, /compiler or payload pins/ ],
      [ (_m, rows) => { rows.shift(); }, /payload differs/ ],
      [ (_m, rows) => { rows[0].bytes++; }, /payload differs/ ],
      [ m => { m.libraries.push({ ...m.libraries[0], name: "extra.lib", path: "intel-runtime/lib/extra.lib" }); }, /compiler or payload pins/ ],
      [ m => { m.licenses[0].path = m.licenses[0].path.toUpperCase(); }, /compiler or payload pins/ ],
    ]);
  });

  test("admits I/O/OpenSSL closures, supports historical fetcher hashes, and rejects recipe, pin, or epoch drift", t => {
    const f = ioFixture(t), result = windowsControllerHandoffInputs(f.root, f.expected);
    assertProperties(result, { kind: "io", handoffSha256: f.expected.handoffSha256 });
    assert.equal(result.libraries.ssl, path.join(f.root, "openssl-sdk/lib/libssl.lib"));
    assert.equal(result.libraries.libuv, path.join(f.root, "io-sdk/lib/uv_a.lib"));
    assert.equal(result.libraries.zlibGeneratedInclude, path.join(f.root, "io-sdk/include"));
    assert.equal(Object.hasOwn(result.libraries, "sourceHeaders"), false);

    assert.notEqual(historicalFetcherSha256, scriptIdentity(path.join(repo, "scripts/fetch-native-sdk-sources.js")));
    updateSourceFetch(f, "provenance/io-fetch.json", d => { d.fetcherSha256 = historicalFetcherSha256; });
    updateSourceFetch(f, "provenance/openssl-fetch.json", d => { d.fetcherSha256 = historicalFetcherSha256; });
    assert.equal(windowsControllerHandoffInputs(f.root, f.expected).kind, "io");

    const ioFetch = fn => n => updateSourceFetch(n, "provenance/io-fetch.json", fn);
    const sslFetch = fn => n => updateSourceFetch(n, "provenance/openssl-fetch.json", fn);
    const editReceipt = (rel, fn) => n => {
      editJson(path.join(n.root, rel), fn, true);
      n.expected.handoffSha256 = reseal(n.root, n.handoff);
    };
    assertThrowsEach(mutate => { const next = ioFixture(t); mutate(next); return windowsControllerHandoffInputs(next.root, next.expected); }, [
      [ ioFetch(d => { delete d.fetcherSha256; }), /source receipt is stale or incomplete: io/ ],
      [ ioFetch(d => { d.fetcherSha256 = "g".repeat(64); }), /source receipt is stale or incomplete: io/ ],
      [ sslFetch(d => { delete d.fetcherSha256; }), /source receipt is stale or incomplete: windows-openssl/ ],
      [ sslFetch(d => { d.fetcherSha256 = "g".repeat(64); }), /source receipt is stale or incomplete: windows-openssl/ ],
      [ ioFetch(d => { d.fetcherSha256 = historicalFetcherSha256; d.recipe.files["scripts/build-native-io.js"] = sha("stale"); d.recipe.sha256 = sha("stale"); }),
        /source receipt is stale or incomplete: io/ ],
      [ sslFetch(d => {
        d.fetcherSha256 = historicalFetcherSha256;
        d.recipe.files["scripts/build-native-openssl.js"] = "d5d299d070357e3323446b50cd392861ba00e42a44f4c719c39595ec930cdacc";
        d.recipe.sha256 = "16f09bd7a6c6154aefec51c1ab61d19735a84ab137c735f21869e0d2a51a70f9";
      }), /source receipt is stale or incomplete: windows-openssl/ ],
      [ ioFetch(d => { d.fetcherSha256 = historicalFetcherSha256; d.archives.libuv.sha256 = sha("substituted"); }), /source receipt pin differs: io\/libuv/ ],
      [ sslFetch(d => { d.fetcherSha256 = historicalFetcherSha256; d.archives.openssl.sha256 = sha("substituted"); }), /source receipt pin differs: windows-openssl\/openssl/ ],
      [ editReceipt("openssl-sdk/result.json", r => { r.recipe.graph["scripts/build-native-openssl.js"] = sha("stale"); }), /Windows OpenSSL producer source inputs are stale/ ],
      [ editReceipt("io-sdk/result.json", r => { r.pins.zlib.sha256 = sha("substituted"); }), /SDK receipt/ ],
      [ editReceipt("openssl-sdk/result.json", r => { r.sourceDateEpoch = 1; }), /OpenSSL producer receipt/ ],
      [ n => { fs.unlinkSync(path.join(n.root, "openssl-sdk/lib/libssl.lib")); n.expected.handoffSha256 = seal(n.root, n.handoff); }, /./ ],
    ]);
  });

  test("admits Hermes subsets, root LICENSE, shared drivers, and historical fetcher hashes while rejecting drift", t => {
    const f = hermesFixture(t), result = windowsControllerHandoffInputs(f.root, f.expected);
    assertProperties(result.hermes, { source: path.join(f.root, "hermes/source"),
      build: path.join(f.root, "hermes/build"), license: undefined });
    assert.equal(Object.hasOwn(result.hermes, "shermaot"), false);

    updateSourceFetch(f, "provenance/hermes-fetch.json", d => { d.fetcherSha256 = historicalFetcherSha256; });
    assert.equal(windowsControllerHandoffInputs(f.root, f.expected).kind, "hermes");
    const sharedDriver = hermesFixture(t, true);
    assert.equal(windowsControllerHandoffInputs(sharedDriver.root, sharedDriver.expected).kind, "hermes");

    const withLicense = hermesFixture(t, false, true), licResult = windowsControllerHandoffInputs(withLicense.root, withLicense.expected);
    const licensePath = path.join(withLicense.root, "hermes/source/LICENSE"), expectedLicSha = readJson(path.join(withLicense.root, "hermes/result.json")).sources.LICENSE;
    assert.equal(licResult.hermes.license, licensePath);
    assert.equal(fileHash(licensePath), expectedLicSha);
    assert.equal(licResult.files[licensePath], expectedLicSha);
    writeFile(licensePath, "tampered root license\n");
    withLicense.expected.handoffSha256 = seal(withLicense.root, withLicense.handoff);
    assert.throws(() => windowsControllerHandoffInputs(withLicense.root, withLicense.expected), /root LICENSE differs from the same-run source inventory/);

    const hFetch = (fn, rebind = true) => [ false, n => updateSourceFetch(n, "provenance/hermes-fetch.json", fn, rebind) ];
    assertThrowsEach(([ shared, mutate ]) => { const next = hermesFixture(t, shared); mutate(next); return windowsControllerHandoffInputs(next.root, next.expected); }, [
      [ hFetch(d => { delete d.fetcherSha256; }), /Windows Hermes source receipt/ ],
      [ hFetch(d => { d.fetcherSha256 = "g".repeat(64); }), /Windows Hermes source receipt/ ],
      [ hFetch(d => { d.components.hermes.revision = "d".repeat(40); }), /Windows Hermes source receipt/ ],
      [ hFetch(d => { d.recipe.files["scripts/build-native-hermes.js"] = sha("changed"); }), /Windows Hermes source receipt/ ],
      [ hFetch(d => { d.components.hermes.root += "/stale"; }), /Windows Hermes source receipt/ ],
      [ hFetch(d => { d.git.sha256 = "not-a-git-hash"; }), /Windows Hermes source receipt/ ],
      [ hFetch(d => { d.fetcherSha256 = "g".repeat(64); }, false), /handoff tree differs from its pinned inventory/ ],
      [[ false, n => updateHermesProducer(n, (res, bef) => { res.recipe.graph["scripts/build-native-hermes.js"] = sha("stale"); bef.recipe = res.recipe; }) ],
        /Windows Hermes producer source inputs are stale/ ],
      [[ false, n => { n.handoff.producers[0].receiptSha256 = sha("other"); n.expected.handoffSha256 = seal(n.root, n.handoff); } ], /hermes\/result\.json has conflicting pins/ ],
      [[ false, n => updateHermesProducer(n, (res, bef) => { delete res.fingerprints["C:\\Tools\\icx.exe"]; bef.fingerprints = res.fingerprints; }) ], /tool fingerprints do not match/ ],
      [[ true, n => updateHermesProducer(n, (res, bef) => { res.fingerprints["C:\\Tools\\extra.exe"] = sha("extra"); bef.fingerprints = res.fingerprints; }) ], /tool fingerprints do not match/ ],
      [[ false, n => updateHermesProducer(n, (res, bef) => {
        res.fingerprints["c:\\TOOLS\\ICX-CL.EXE"] = res.fingerprints["C:\\Tools\\icx-cl.exe"];
        delete res.fingerprints["C:\\Tools\\git.exe"];
        bef.fingerprints = res.fingerprints;
      }) ], /case alias/ ],
    ]);
  });

  test("enforces tree integrity, directory flood/depth bounds, path hygiene, and symlink rejection", t => {
    assertThrowsEach(mutate => {
      const f = ioFixture(t);
      mutate(f);
      return windowsControllerHandoffInputs(f.root, f.expected);
    }, [
      [ f => fs.appendFileSync(path.join(f.root, "io-sdk/include/uv.h"), " substituted"), /tree differs/ ],
      [ f => writeFile(path.join(f.root, "openssl-sdk/bin/unexpected.exe"), "extra"), /tree differs/ ],
      [ f => mkdir(path.join(f.root, ...Array(65).fill("d"))), /entry or nesting bound/ ],
      [ f => { f.handoff.files[0].path = "io-sdk/include/uv\u0001.h"; f.expected.handoffSha256 = fileHash(save(f.root, "handoff.json", f.handoff)); }, /Invalid .*inventory/ ],
      [ f => { f.handoff.files[0].path = "../escape"; f.expected.handoffSha256 = fileHash(save(f.root, "handoff.json", f.handoff)); }, /Invalid .*inventory/ ],
    ]);

    if (process.platform !== "win32") {
      const f = ioFixture(t), target = path.join(f.root, "io-sdk/include/uv.h");
      fs.unlinkSync(target);
      fs.symlinkSync("zlib.h", target);
      assert.throws(() => windowsControllerHandoffInputs(f.root, f.expected), /unsafe or case-aliased/);
    }

    const flood = ioFixture(t), origOpen = fs.opendirSync, origLstat = fs.lstatSync, origReal = fs.realpathSync;
    const prefix = flood.root + path.sep + "empty-";
    Object.defineProperty(fs, "opendirSync", { configurable: true, value: dir => {
      if (dir !== flood.root) { return { readSync: () => null, closeSync: () => false }; }
      let idx = 0;
      return { readSync: () => idx < 100001 ? { name: "empty-" + idx++, isSymbolicLink: () => false, isDirectory: () => true, isFile: () => false } : null, closeSync: () => false };
    } });
    Object.defineProperty(fs, "lstatSync", { configurable: true, value: (file, opt) => file.startsWith(prefix) ? { isDirectory: () => true } : origLstat(file, opt) });
    Object.defineProperty(fs, "realpathSync", { configurable: true, value: file => file.startsWith(prefix) ? file : origReal(file) });
    try {
      assert.throws(() => windowsControllerHandoffInputs(flood.root, flood.expected), /entry or nesting bound/);
    } finally {
      Object.defineProperty(fs, "realpathSync", { configurable: true, value: origReal });
      Object.defineProperty(fs, "opendirSync", { configurable: true, value: origOpen });
      Object.defineProperty(fs, "lstatSync", { configurable: true, value: origLstat });
    }
  });
});

const { fileHash: fileHash_1 } = sourceIO;
const sourcePins = require("../scripts/fetch-native-sdk-sources");
const { windowsHostSdkCatalog } = sourcePins;
const { windowsHostSdkInputs } = require("../scripts/native-windows-application");
const { windowsCudartCatalog, stagePinnedZipMembers, prepareWindowsCudart, admitWindowsCudart, cudartRecipe,
  trustedUnzipSnapshot } = require("../scripts/prepare-native-cudart-windows");
const childProcess = require("node:child_process");
const llvmTools = require("../scripts/native-linux-llvm-tools");
const ci = require("../scripts/native-ci-linux-sources");
const localSdk = require("../scripts/build-local-native-sdk");
const localRocm = require("../scripts/build-local-native-rocm-sdk");
const { windowsAmdhipCatalog, prepareWindowsAmdhip, admitWindowsAmdhip, windowsAmdhipInputs, amdhipRecipe,
  deriveDefinition, verifyLinuxToolHandoff,
  prepareLocalAmdhipWindows } = require("../scripts/prepare-native-amdhip-windows");

const catalog = windowsHostSdkCatalog();

function fixture_2(t) {
  const root = fs.realpathSync(tempDir(t, "mom-windows-host-sdk-inputs-")), sdkRoot = path.join(root, "sdk"),
    filesPath = path.join(root, "files.json"), sdkPath = path.join(root, "sdk.json"), overlayPath = path.join(root, "vfs-overlay.json"),
    resultPath = path.join(root, "result.json"), packageKey = Object.keys(catalog.packages).find(key => /^[a-z0-9.-]{1,128}$/.test(key));
  assert.ok(packageKey, "fixture needs a real locked package key");
  const packageRow = catalog.packages[packageKey]; assert.ok(packageRow);
  const selected = [
    { relative: "include/shared/fixture.h", member: "Contents/fixture/fixture.h", bytes: Buffer.from("header fixture\n") },
    { relative: "lib/ucrt/fixture.lib", member: "Contents/fixture/fixture.lib", bytes: Buffer.from("library fixture\n") },
  ];
  const origins = selected.map(row => {
    writeFile(path.join(sdkRoot, ...row.relative.split("/")), row.bytes, { flag: "wx", mode: 0o644 });
    return { package: packageKey, packageSha256: packageRow.sha256, member: row.member, sha256: sha256(row.bytes), bytes: row.bytes.length };
  });
  writeJson(filesPath, {
    files: selected.map((row, index) => ({ path: row.relative, sha256: sha256(row.bytes), bytes: row.bytes.length, origins: [ origins[index] ]})),
    origins: selected.map((row, index) => ({ destination: row.relative, ...origins[index] })),
  }, true);
  writeFile(overlayPath, "{\"version\":0,\"case-sensitive\":false,\"roots\":[]}\n", { flag: "wx", mode: 0o644 });
  writeJson(sdkPath, { sourceRoot: sdkRoot, overlay: overlayPath, includeRoots: [ "/mom-sdk/sdk/include/shared" ], libraryRoots: [ "/mom-sdk/sdk/lib/ucrt" ]}, true);
  writeJson(resultPath, {
    version: 1, status: "PASS", target: "windows-host", buildOnly: true, compiled: false, executed: false,
    publicationQualified: false, sourceCatalogPublisherAuthenticated: false, sourceCatalogBindingVerified: false,
    sourceCatalog: { sha256: catalog.sourceCatalog.sha256, publisherAuthenticated: false, channelCatalogBindingVerified: false },
    packageCount: Object.keys(catalog.packages).length, cabinetCount: Object.keys(catalog.cabinets).length,
    selectedFileCount: selected.length, roots: catalog.roots,
    descriptor: { path: sdkPath, sha256: fileHash_1(sdkPath) }, overlay: { path: overlayPath, sha256: fileHash_1(overlayPath) },
    provenance: { path: filesPath, sha256: fileHash_1(filesPath) },
  }, true);
  return { root, sdkRoot, filesPath, sdkPath, overlayPath, resultPath,
    pins: { resultSha256: fileHash_1(resultPath), descriptorSha256: fileHash_1(sdkPath), filesSha256: fileHash_1(filesPath), overlaySha256: fileHash_1(overlayPath) }};
}

/** Re-pin only synthetic metadata after an intentional fixture mutation. */
function repinMetadata(f) {
  editJson(f.resultPath, result => {
    result.descriptor.sha256 = fileHash_1(f.sdkPath); result.overlay.sha256 = fileHash_1(f.overlayPath);
    result.provenance.sha256 = fileHash_1(f.filesPath);
  }, true);
  f.pins = { resultSha256: fileHash_1(f.resultPath), descriptorSha256: fileHash_1(f.sdkPath),
    filesSha256: fileHash_1(f.filesPath), overlaySha256: fileHash_1(f.overlayPath) };
}

test.describe("Windows host-SDK input admission", () => {
  test("admits exact selected files and leaves all pinned inputs unchanged", t => {
    const f = fixture_2(t), before = [ f.resultPath, f.sdkPath, f.filesPath, f.overlayPath,
        path.join(f.sdkRoot, "include/shared/fixture.h"), path.join(f.sdkRoot, "lib/ucrt/fixture.lib") ].map(fileHash_1),
      admitted = windowsHostSdkInputs(f.root, f.pins);
    assert.equal(admitted.root, f.root); assert.equal(admitted.sdkRoot, f.sdkRoot);
    assert.equal(admitted.files.size, 2); assert.equal(admitted.actualTree.files.length, 2);
    assert.equal(admitted.actualTree.bytes, Buffer.byteLength("header fixture\n") + Buffer.byteLength("library fixture\n"));
    assert.deepEqual([ f.resultPath, f.sdkPath, f.filesPath, f.overlayPath,
      path.join(f.sdkRoot, "include/shared/fixture.h"), path.join(f.sdkRoot, "lib/ucrt/fixture.lib") ].map(fileHash_1), before);
  });

  test("rejects malformed or wrong pins and a symlinked root alias", t => {
    const f = fixture_2(t), missing = { ...f.pins }; Reflect.deleteProperty(missing, "overlaySha256");
    assert.throws(() => windowsHostSdkInputs(f.root, missing), /four explicit file pins/);
    assert.throws(() => windowsHostSdkInputs(f.root, { ...f.pins, resultSha256: "f".repeat(64) }), /external pin/);
    const extra = { ...f.pins, extra: "0".repeat(64) };
    assert.throws(() => windowsHostSdkInputs(f.root, extra), /four explicit file pins/);
    const alias = f.root + "-alias";
    if (!trySymlink(alias, f.root, "dir")) { t.skip("host cannot create directory symlinks"); return; }
    t.after(() => fs.rmSync(alias, { force: true }));
    assert.throws(() => windowsHostSdkInputs(alias, f.pins), /canonical/);
  });

  test("rejects drifted, extra, missing, hard-linked, or symlinked selected files", t => {
    for (const [ label, mutate, pattern ] of [
      [ "drift", f => fs.writeFileSync(path.join(f.sdkRoot, "include/shared/fixture.h"), "changed header\n"), /tree differs|pinned inventory/i ],
      [ "extra", f => fs.writeFileSync(path.join(f.sdkRoot, "extra.h"), "extra\n"), /tree differs/i ],
      [ "missing", f => fs.unlinkSync(path.join(f.sdkRoot, "lib/ucrt/fixture.lib")), /tree differs/i ],
      [ "hardlink", f => fs.linkSync(path.join(f.sdkRoot, "include/shared/fixture.h"), path.join(f.sdkRoot, "linked.h")), /hard-linked path/i ],
    ]) {
      const f = fixture_2(t); mutate(f);
      assert.throws(() => windowsHostSdkInputs(f.root, f.pins), pattern, label);
    }
    const linked = fixture_2(t);
    if (!trySymlink(path.join(linked.sdkRoot, "include/shared/link.h"), "fixture.h", "file")) { t.skip("host cannot create file symlinks"); return; }
    assert.throws(() => windowsHostSdkInputs(linked.root, linked.pins), /link\/special\/hard-linked/i);
  });

  test("rejects case aliases, origin drift, empty roots, catalog mismatch, and bad package origins even when repinned", t => {
    for (const [ label, mutate, pattern ] of [
      [ "case alias", f => {
        const m = editJson(f.filesPath, data => {
          const alias = { ...data.files[0], path: "INCLUDE/shared/fixture.h" };
          data.files.push(alias); data.origins.push({ destination: alias.path, ...alias.origins[0] });
        }, true);
        editJson(f.resultPath, r => { r.selectedFileCount = m.files.length; }, true);
      }, /case alias/i ],
      [ "missing origin", f => editJson(f.filesPath, m => { m.origins.pop(); }, true), /missing a source origin/i ],
      [ "empty includeRoots", f => editJson(f.sdkPath, s => { s.includeRoots = []; }, true), /outside its build-only contract/ ],
      [ "empty libraryRoots", f => editJson(f.sdkPath, s => { s.libraryRoots = []; }, true), /outside its build-only contract/ ],
      [ "catalog sha256", f => editJson(f.resultPath, r => { r.sourceCatalog.sha256 = "e".repeat(64); }, true), /outside its build-only contract/ ],
      [ "origin sha256", f => editJson(f.filesPath, m => { for (const o of [ m.files[0].origins[0], m.origins[0] ]) { o.packageSha256 = "e".repeat(64); } }, true), /source origin is malformed/ ],
      [ "unknown package", f => editJson(f.filesPath, m => { for (const o of [ m.files[0].origins[0], m.origins[0] ]) { o.package = "unlisted-package"; } }, true), /source origin is malformed/ ],
    ]) {
      const f = fixture_2(t); mutate(f); repinMetadata(f);
      assert.throws(() => windowsHostSdkInputs(f.root, f.pins), pattern, label);
    }
  });
});

const fixtureRoot = t => fs.realpathSync(tempDir(t, "mom-win-cudart-"));
const unzip = "/usr/bin/unzip";

function zipFixture(t, suffix = "") {
  const root = fixtureRoot(t), catalog = windowsCudartCatalog();
  const library = Buffer.from("runtime" + suffix), license = Buffer.from("license" + suffix);
  const pin = ({ member, output }, data) => ({ member, output, bytes: data.length, sha256: sha256(data) });
  const rows = [ pin(catalog.cudartStatic, library), pin(catalog.license, license) ];
  const writeZip = (name, entries) => writeFile(path.join(root, name), storedZip(entries));
  return { root, rows, library, license, writeZip };
}

describe("Pinned Windows CUDA Runtime inputs", { skip: process.platform !== "linux" }, () => {
  test("catalog pins exactly the CUDA 12.9 runtime archive, library, and license", () => {
    const catalog = windowsCudartCatalog();
    assert.equal(catalog.archive.url, "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.9.79-archive.zip");
    assert.equal(catalog.archive.sha256, "179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8");
    assert.equal(catalog.cudartStatic.bytes, 2904506);
    assert.equal(catalog.cudartStatic.sha256, "dd650c41593ba90e9c6ea346b935ec62200b1f34c228aa7ea41f81c8c56f2b20");
    assert.equal(catalog.license.bytes, 63522);
    assert.equal(catalog.license.sha256, "213f2f1cc4bfecd53eb1579edc89d6e3a024ddd2f77413b69b40e2bf3c114d84");
    assert.ok(Object.isFrozen(catalog) && Object.isFrozen(catalog.archive) && Object.isFrozen(catalog.license));
  });

  test("stages the two pinned plaintext members and never materializes unselected paths", t => {
    const { root, rows, library, license, writeZip } = zipFixture(t, " fixture");
    const archive = writeZip("fixture.zip", [[ rows[0].member, library ], [ "../../escape", "ignored" ], [ rows[1].member, license ]]);
    const staged = stagePinnedZipMembers(unzip, archive, rows);
    const libraryStage = staged[rows[0].output], licenseStage = staged[rows[1].output];
    assert.deepEqual(Object.keys(staged).sort(), rows.map(row => row.output).sort());
    assert.ok(libraryStage && licenseStage);
    assert.equal(Reflect.get(libraryStage, "bytes"), library.length);
    assert.equal(sha256(Reflect.get(libraryStage, "data")), sha256(library));
    assert.equal(sha256(Reflect.get(licenseStage, "data")), sha256(license));
    assert.equal(fs.existsSync(path.join(root, "escape")), false);
  });

  test("rejects missing or duplicate selected names, wrong member bytes, and traversal selectors", t => {
    const { rows, library, license, writeZip } = zipFixture(t);
    const libraryRow = [ rows[0].member, library ], licenseRow = [ rows[1].member, license ];
    for (const [ name, members ] of [
      [ "missing.zip", [ libraryRow ]], [ "duplicate.zip", [ libraryRow, libraryRow, licenseRow ]],
    ]) {
      const file = writeZip(name, members);
      assert.throws(() => stagePinnedZipMembers(unzip, file, rows), /missing or duplicated/, name);
    }
    const complete = writeZip("wrong-bytes.zip", [ libraryRow, licenseRow ]);
    assert.throws(() => stagePinnedZipMembers(unzip, complete, [{ ...rows[0], sha256: "0".repeat(64) }, rows[1] ]), /bounded pin/);
    assert.throws(() => stagePinnedZipMembers(unzip, complete, [ rows[0], { ...rows[1], output: "../escape" }]), /unique pinned members/);
  });

  test("rejects an unpinned local ZIP before creating the output", t => {
    const root = fixtureRoot(t), archive = writeFile(path.join(root, "wrong.zip"), "not the pinned archive"), output = path.join(root, "not-created");
    withEnv({ MOM_AOT_BUILD_ONLY: "1" }, () => assert.throws(() => prepareWindowsCudart(archive, output), /archive differs from its official pin/));
    assert.equal(fs.existsSync(output), false);
  });

  test("accepts the packaged two-link unzip binary", { skip: fs.lstatSync("/usr/bin/unzip", { bigint: true }).nlink !== 2n }, () => {
    assert.equal(trustedUnzipSnapshot().nlink, 2n);
  });

  test("prepares and admits the official ZIP when explicitly supplied", { skip: !process.env["MOM_WINDOWS_CUDART_TEST_ARCHIVE"] }, t => {
    const archive = process.env["MOM_WINDOWS_CUDART_TEST_ARCHIVE"], root = fixtureRoot(t), output = path.join(root, "prepared");
    assert.ok(archive && path.isAbsolute(archive));
    withEnv({ MOM_AOT_BUILD_ONLY: "1" }, () => {
      const prepared = prepareWindowsCudart(archive, output), admitted = admitWindowsCudart(output);
      assert.equal(prepared.output, output);
      assert.deepEqual(admitted.files, prepared.files);
      assert.equal(admitted.source.sha256, windowsCudartCatalog().archive.sha256);
      assert.equal(fs.realpathSync(output), output);
    });
  });

  test("consumer ignores missing producer archive and never executes receipt-supplied tool paths", t => {
    const root = fixtureRoot(t), output = path.join(root, "restored"), catalog = windowsCudartCatalog(), recipe = cudartRecipe(), marker = path.join(root, "ran-tool"),
      maliciousTool = writeFile(path.join(root, "receipt-tool"), "#!/bin/sh\nprintf executed > " + JSON.stringify(marker) + "\n", 0o700);
    writeFiles(output, { "runtime/cudart_static.lib": Buffer.from("wrong library"), "licenses/cuda-cudart/LICENSE": Buffer.from("wrong license") });
    const receiptFiles = {};
    for (const { output, bytes, sha256, member } of [ catalog.cudartStatic, catalog.license ]) {
      receiptFiles[output] = { kind: "file", bytes, sha256, source: { archiveSha256: catalog.archive.sha256, member }};
    }
    const receipt = { version: 1, target: "windows-cudart", status: "PASS", networked: false, buildOnly: true, compiled: false,
      vendorPrebuilt: true, publicationQualified: false, redistributionQualified: false,
      producerSha256: fileHash_1(path.join(__dirname, "../scripts/prepare-native-cudart-windows.js")),
      recipe: { sha256: sha256(Buffer.from(JSON.stringify(recipe))), files: recipe.graph },
      tool: { path: maliciousTool, sha256: fileHash_1(maliciousTool), version: "receipt fixture" },
      source: { archivePath: path.join(root, "missing-original.zip"), url: catalog.archive.url, sha256: catalog.archive.sha256,
        bytes: catalog.archive.bytes, manifestUrl: catalog.manifestUrl }, output: "/producer/host/output", files: receiptFiles };
    fs.writeFileSync(path.join(output, "sdk.json"), JSON.stringify(receipt), { mode: 0o444 });
    fs.chmodSync(path.join(output, "runtime"), 0o555); fs.chmodSync(path.join(output, "licenses/cuda-cudart"), 0o555);
    fs.chmodSync(path.join(output, "licenses"), 0o555); fs.chmodSync(output, 0o555);
    assert.throws(() => admitWindowsCudart(output), /differs from its pinned member/);
    assert.equal(fs.existsSync(marker), false);
  });
});

const writePrivate = (file, value) => writeFile(file, value, { flag: "wx", mode: 0o600 });
const fixtureRoot_2 = t => fs.realpathSync(tempDir(t, "mom-win-amdhip-"));

function receiptFixture(t) {
  const root = fixtureRoot_2(t), c = windowsAmdhipCatalog(), recipe = amdhipRecipe(), output = mkdir(path.join(root, "input"), 0o700);
  const { definition: defPin, license: licPin } = c.source, libPin = c.library, licenseBase = path.posix.basename(licPin.path);
  const { derivedBytes, derivedSha256, ...sourceDef } = defPin;
  const library = Buffer.alloc(libPin.bytes, 0x41), license = Buffer.alloc(licPin.bytes, 0x42);
  const libraryPath = writePrivate(path.join(output, libPin.fileName), library);
  const licensePath = writePrivate(path.join(output, licenseBase), license);
  const receipt = {
    version: 2, target: "windows-amdhip64", status: "PASS", networked: false, buildOnly: true, compiled: false, executed: false,
    vendorPrebuilt: false, sourceGenerated: true, publicationQualified: false, redistributionQualified: false, producerSha256: "a".repeat(64),
    recipe: { sha256: sha256(JSON.stringify(recipe)), files: recipe.graph },
    source: {
      origin: c.source.origin, revision: c.source.revision, sourceRoot: "/tmp/mom-native-rocm-prerequisites-123456-1",
      fetchReceiptSha256: "b".repeat(64), rootsReceiptSha256: "c".repeat(64), git: { path: "/usr/bin/git", bytes: 123456, sha256: "d".repeat(64) },
      definition: { ...sourceDef, actualSha256: sourceDef.sha256 },
      license: { ...licPin, actualSha256: licPin.sha256, note: "Original upstream license text is preserved as evidence; no legal conclusion is asserted." },
    },
    toolchain: {
      role: c.toolchain.llvmRole, handoffRoot: "/runner-temp/tools/native-linux-llvm-tools-123456-1", handoffSha256: "e".repeat(64),
      llvmLib: { relative: c.toolchain.llvmLibAlias, aliasTarget: c.toolchain.llvmLibTarget, bytes: 4567, sha256: "f".repeat(64) },
      command: [ "/def:<staging>/amdhip.def", "/machine:x64", `/out:<staging>/${libPin.fileName}` ],
    },
    definition: {
      path: defPin.path, sourceBlob: defPin.blob, sourceSha256: defPin.sha256, bytes: defPin.bytes, derivedBytes, derivedSha256,
      transformation: "Only a LIBRARY directive is prepended to the unchanged upstream .def bytes.",
    },
    library: { ...libPin }, output: "C:\\removed\\amdhip-output",
    files: {
      [libPin.fileName]: { kind: "file", bytes: libPin.bytes, sha256: libPin.sha256,
        source: { kind: "generated-from-pinned-definition", path: defPin.path, blob: defPin.blob, sha256: defPin.sha256 }},
      [licenseBase]: { kind: "file", bytes: licPin.bytes, sha256: licPin.sha256,
        source: { kind: "original-source-license-blob", path: licPin.path, blob: licPin.blob }},
    },
    note: "Source-generated Windows AMD import library only; build-only and not publication or redistribution qualified.",
  };
  const receiptFile = writePrivate(path.join(output, "sdk.json"), JSON.stringify(receipt));
  for (const file of [ libraryPath, licensePath, receiptFile ]) { fs.chmodSync(file, 0o444); }
  fs.chmodSync(output, 0o555);
  const realHash = sourceIO.fileHash;
  t.mock.method(sourceIO, "fileHash", file => {
    if (path.basename(file) === libPin.fileName) { const b = fs.readFileSync(file); return b.equals(library) ? libPin.sha256 : sha256(b); }
    if (path.basename(file) === licenseBase) { const b = fs.readFileSync(file); return b.equals(license) ? licPin.sha256 : sha256(b); }
    return realHash(file);
  });
  const withWritableOutput = fn => { fs.chmodSync(output, 0o700); try { fn(); } finally { fs.chmodSync(output, 0o555); } };
  return { root, c, licenseBase, output, libraryPath, licensePath, receiptFile, receipt, withWritableOutput };
}

function mockAmdhipGeneration(t, options = {}) {
  const c = windowsAmdhipCatalog();
  const definition = fs.readFileSync(path.join(__dirname, "fixtures/native-windows-amdhip/amdhip.def"));
  const license = fs.readFileSync(path.join(__dirname, "fixtures/native-windows-amdhip/LICENSE.md"));
  const fakeLibrary = Buffer.alloc(c.library.bytes, 0x41);
  assert.equal(sha256(definition), c.source.definition.sha256);
  assert.equal(sha256(license), c.source.license.sha256);

  let generatedDefinition = "";
  const realHash = sourceIO.fileHash;
  t.mock.method(sourceIO, "fileHash", file => {
    if (path.basename(file) === c.library.fileName) { const b = fs.readFileSync(file); return b.equals(fakeLibrary) ? c.library.sha256 : sha256(b); }
    return realHash(file);
  });
  t.mock.method(childProcess, "spawnSync", (file, args) => {
    if (file === "/usr/bin/git" && (args[1] === "show" || args[1] === "rev-parse")) {
      const spec = args[args.length - 1] || "", rel = spec.slice(spec.indexOf(":") + 1), isDef = rel === c.source.definition.path;
      assert.ok(isDef || rel === c.source.license.path, "Unexpected Git blob path: " + rel);
      return args[1] === "show"
        ? { error: null, signal: null, status: 0, stdout: isDef ? definition : license, stderr: Buffer.alloc(0) }
        : { error: null, signal: null, status: 0, stdout: (isDef ? c.source.definition.blob : c.source.license.blob) + "\n", stderr: "" };
    }
    if (options.llvmLib ? file === options.llvmLib : path.basename(file) === "llvm-lib") {
      const defArg = args.find(a => a.startsWith("/def:")), outArg = args.find(a => a.startsWith("/out:"));
      assert.ok(defArg && outArg);
      generatedDefinition = defArg.slice(5);
      const derived = fs.readFileSync(generatedDefinition);
      assert.ok(derived.equals(Buffer.concat([ Buffer.from("LIBRARY " + c.library.dllName + "\n"), definition ])));
      assert.equal(sha256(derived), c.source.definition.derivedSha256);
      writePrivate(outArg.slice(5), fakeLibrary);
      if (options.mutateToolPath) { writeFile(options.mutateToolPath, "drifted llvm-ar fixture\n", 0o755); }
      return { error: null, signal: null, status: 0, stdout: "", stderr: "" };
    }
    throw new Error("Unexpected external process: " + file);
  });
  return { c, get generatedDefinition() { return generatedDefinition; } };
}

function localWorkspaceFixture(t) {
  const root = fixtureRoot_2(t), workspace = path.join(root, "workspace");
  localSdk.admitWorkspace(workspace, fs.realpathSync(repo));
  const sourcePaths = localRocm.localRocmSdkPaths(workspace), sourceRoot = sourcePaths.source;
  const llvmOutput = path.join(workspace, "llvm21"), sdk = path.join(llvmOutput, "sdk"), bin = mkdir(path.join(sdk, "bin"));
  const llvmAr = writeFile(path.join(bin, "llvm-ar"), "admitted llvm-ar fixture\n", 0o755), llvmLib = path.join(bin, "llvm-lib");
  fs.symlinkSync("llvm-ar", llvmLib);
  mkdir(path.join(sourceRoot, "roots/clr"));
  mkdir(sourcePaths.pythonSourceRoot);
  for (const file of [ sourcePaths.fetchReceipt, sourcePaths.rootsFile, sourcePaths.pythonArchive, sourcePaths.pythonSourceReceipt, path.join(llvmOutput, "result.json") ]) {
    writePrivate(file, path.basename(file) + " fixture\n");
  }
  const output = path.join(workspace, "windows-amdhip"), localBuildId = "12345678-1234-4234-9234-123456789abc";
  return { root, workspace, sourceRoot, llvmOutput, sdk, llvmAr, llvmLib, output, localBuildId,
    input: { sourceRoot, llvmOutput, llvmLib, output, localBuildId }};
}

describe("Source-generated Windows AMD import-library input", { skip: process.platform !== "linux", concurrency: false }, () => {
  test("catalog ties source identity to maintained CLR pins and derives the single DLL directive", () => {
    const c = windowsAmdhipCatalog(), clr = sourcePins.gitSourceComponents("rocm")["clr"];
    assert.ok(clr && Object.isFrozen(c) && Object.isFrozen(c.source) && Object.isFrozen(c.library));
    assertProperties(c.source, { origin: sourcePins.origins.clr, revision: clr.revision });
    for (const digest of [ c.source.definition.sha256, c.source.license.sha256, c.library.sha256 ]) { assert.match(digest, /^[a-f0-9]{64}$/); }
    const prefix = Buffer.from("LIBRARY " + c.library.dllName + "\n"), source = Buffer.from("EXPORTS\n hipInit\n hipGetDevice\n");
    assert.equal(c.source.definition.derivedBytes, c.source.definition.bytes + prefix.length);
    const derived = deriveDefinition(source, c.library.dllName);
    assert.deepEqual(derived.subarray(0, prefix.length), prefix);
    assert.ok(derived.subarray(prefix.length).equals(source));
    assertThrowsEach(bad => deriveDefinition(bad, c.library.dllName),
      [ Buffer.from("EXPORTS\0bad"), Buffer.alloc(64 << 10) ], /invalid or excessive/);
  });

  test("rejects wrong roots and missing public source state before creating output", async t => {
    const root = fixtureRoot_2(t), suffix = "ci-99999999999999999999-4", source = "/tmp/mom-native-rocm-prerequisites-" + suffix;
    const env = { MOM_NATIVE_CI_SUFFIX: suffix, RUNNER_TEMP: root, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2", MOM_NATIVE_ROCM_SOURCE_DIR: source };
    const bundle = path.join(root, "native-linux-llvm-tools-" + suffix), output = path.join(root, "native-windows-amdhip-" + suffix);
    await assert.rejects(prepareWindowsAmdhip(source + "-wrong", bundle, "f".repeat(64), output, env), /original ROCm source/);
    await assert.rejects(prepareWindowsAmdhip(source, bundle, "not-a-hash", output, env), /externally pinned/);
    await assert.rejects(prepareWindowsAmdhip(source, bundle, "f".repeat(64), output, env));
    assert.equal(fs.existsSync(output), false);
  });

  test("removes the temporary generated definition before sealing and admitting the CI handoff", async t => {
    const root = fixtureRoot_2(t), suffix = "ci-99999999999999999998-5", runnerTemp = mkdir(path.join(root, "runner-temp"));
    const sourceRoot = "/tmp/mom-native-rocm-prerequisites-" + suffix, output = path.join(runnerTemp, "native-windows-amdhip-" + suffix);
    const bundle = path.join(runnerTemp, "tool-bundle"), bin = mkdir(path.join(bundle, "bin"));
    const fetchReceipt = writePrivate(path.join(root, "source-state/fetch.json"), "pinned mocked source acquisition receipt\n");
    const rootsFile = writePrivate(path.join(root, "source-state/roots.json"), "pinned mocked root inventory\n");
    const gen = mockAmdhipGeneration(t), c = gen.c;
    let sourceVerifications = 0;
    t.mock.method(ci, "ciPaths", () => ({ suffix, runnerTemp }));
    t.mock.method(ci, "rocmSourceStatePaths", () => ({ source: sourceRoot, rootsFile, fetchReceipt }));
    t.mock.method(ci, "verifyRocmSources", () => { sourceVerifications++; });
    t.mock.method(llvmTools, "linuxLlvmToolHandoffInputs", () => ({
      toolRoot: bin,
      files: { [c.toolchain.llvmLibAlias]: { type: "symlink", target: c.toolchain.llvmLibTarget },
        ["bin/" + c.toolchain.llvmLibTarget]: { type: "file", bytes: 1234, sha256: "1".repeat(64) }},
    }));
    const env = { MOM_NATIVE_CI_SUFFIX: suffix, RUNNER_TEMP: runnerTemp, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2", MOM_NATIVE_ROCM_SOURCE_DIR: sourceRoot };
    const receipt = await prepareWindowsAmdhip(sourceRoot, bundle, "a".repeat(64), output, env);
    assert.equal(sourceVerifications, 2);
    assert.ok(gen.generatedDefinition && !fs.existsSync(gen.generatedDefinition));
    assert.deepEqual(fs.readdirSync(output).sort(), [ path.posix.basename(c.source.license.path), c.library.fileName, "sdk.json" ].sort());
    assert.equal(receipt.library.sha256, c.library.sha256);
    assert.equal(admitWindowsAmdhip(output).status, "PASS");
  });

  test("generates local receipts without CI identity and rejects malformed IDs, existing output, or tool drift", async t => {
    const f = localWorkspaceFixture(t), env = { MOM_AOT_BUILD_ONLY: "1" };
    await assert.rejects(prepareLocalAmdhipWindows({ ...f.input, localBuildId: "42-1" }, env), /UUID localBuildId/);
    assert.equal(fs.existsSync(f.output), false);

    const mockLocal = (fixture, mutateTool = false) => {
      const gen = mockAmdhipGeneration(t, { llvmLib: fixture.llvmLib, mutateToolPath: mutateTool ? fixture.llvmAr : "" });
      let sourceVerifications = 0, llvmAdmissions = 0;
      t.mock.method(ci, "verifyRocmSources", (wrapper, paths, git) => {
        sourceVerifications++;
        assert.equal(paths.source, fixture.sourceRoot);
        assert.equal(wrapper.env["MOM_AOT_BUILD_ONLY"], "1");
        assert.equal(git, "/usr/bin/git");
        return { version: 1, target: "rocm" };
      });
      const verifyLlvm = out => {
        llvmAdmissions++;
        assert.equal(out, fixture.llvmOutput);
        return { plan: { output: out, prefix: fixture.sdk }, sdk: { path: fixture.sdk, snapshot: { files: {
          [gen.c.toolchain.llvmLibAlias]: { type: "symlink", target: gen.c.toolchain.llvmLibTarget },
          ["bin/" + gen.c.toolchain.llvmLibTarget]: { type: "file", bytes: fs.statSync(fixture.llvmAr).size, sha256: sourceIO.fileHash(fixture.llvmAr) },
        }}}};
      };
      return { c: gen.c, verifyLlvm, counts: () => [ sourceVerifications, llvmAdmissions ]};
    };

    const ok = mockLocal(f), receipt = await prepareLocalAmdhipWindows(f.input, env, { verifyLlvm: ok.verifyLlvm });
    assert.equal(receipt.localBuildId, f.localBuildId);
    assert.equal(Object.hasOwn(receipt, "runAttempt"), false);
    assert.equal(receipt.source.sourceRoot, f.sourceRoot);
    assert.equal(receipt.toolchain.sdkOutput, f.llvmOutput);
    assert.deepEqual(ok.counts(), [ 2, 2 ]);
    assert.equal(windowsAmdhipInputs(f.output).amdhip64, path.join(f.output, ok.c.library.fileName));
    assert.deepEqual(fs.readdirSync(f.output).sort(), [ path.basename(ok.c.source.license.path), ok.c.library.fileName, "sdk.json" ].sort());

    await assert.rejects(prepareLocalAmdhipWindows(f.input, env), /must be new/);
    t.mock.restoreAll();

    const drifted = localWorkspaceFixture(t), bad = mockLocal(drifted, true);
    await assert.rejects(prepareLocalAmdhipWindows(drifted.input, env, { verifyLlvm: bad.verifyLlvm }), /changed during generation/);
    assert.deepEqual(bad.counts(), [ 2, 2 ]);
    assert.equal(fs.existsSync(drifted.output), false);
    assert.equal(fs.readdirSync(drifted.workspace).some(name => name.startsWith(".native-windows-amdhip-local-")), false);
  });

  test("admits only an externally pinned same-run thin LLVM tool handoff", t => {
    const bundle = path.join(fixtureRoot_2(t), "bundle"), bin = path.join(bundle, "bin"), c = windowsAmdhipCatalog();
    const targetLeaf = c.toolchain.llvmLibTarget, alias = path.join(bin, path.posix.basename(c.toolchain.llvmLibAlias));
    const input = {
      toolRoot: bin,
      files: {
        [c.toolchain.llvmLibAlias]: { type: "symlink", target: targetLeaf },
        ["bin/" + targetLeaf]: { type: "file", bytes: 18, sha256: "1".repeat(64) },
      },
    };
    t.mock.method(llvmTools, "linuxLlvmToolHandoffInputs", (root, exp) => {
      assert.equal(root, bundle); assert.equal(exp.handoffSha256, "0".repeat(64)); return input;
    });
    assert.throws(() => verifyLinuxToolHandoff(bundle, "bad"), /SHA-256 is invalid/);
    assert.equal(verifyLinuxToolHandoff(bundle, "0".repeat(64)).llvmLib, alias);
    input.files[c.toolchain.llvmLibAlias].target = "other-ar";
    assert.throws(() => verifyLinuxToolHandoff(bundle, "0".repeat(64)), /stale or does not contain/);
  });

  test("admits sealed payloads across relocation and rejects tampered, extra, stale, or linked files", t => {
    const f = receiptFixture(t), { c, licenseBase } = f;
    const admitted = admitWindowsAmdhip(f.output), first = windowsAmdhipInputs(f.output);
    assert.ok(!admitted.vendorPrebuilt && admitted.sourceGenerated);
    assert.equal(first.amdhip64, f.libraryPath);
    assert.equal(first.files[first.amdhip64], c.library.sha256);
    assert.equal(first.files[f.licensePath], c.source.license.sha256);

    const moved = mkdir(path.join(f.root, "moved"), 0o700);
    for (const name of [ c.library.fileName, licenseBase, "sdk.json" ]) {
      fs.copyFileSync(path.join(f.output, name), path.join(moved, name), fs.constants.COPYFILE_EXCL);
      fs.chmodSync(path.join(moved, name), 0o444);
    }
    fs.chmodSync(moved, 0o555);
    assert.equal(windowsAmdhipInputs(moved).amdhip64, path.join(moved, c.library.fileName));

    for (const [ target, size ] of [[ f.libraryPath, c.library.bytes ], [ f.licensePath, c.source.license.bytes ]]) {
      const saved = fs.readFileSync(target);
      f.withWritableOutput(() => rewriteReadOnly(target, Buffer.alloc(size, 0x43)));
      assert.throws(() => admitWindowsAmdhip(f.output), /differs from its pinned bytes/);
      f.withWritableOutput(() => rewriteReadOnly(target, saved));
    }

    const extra = path.join(f.output, "extra.lib");
    f.withWritableOutput(() => writePrivate(extra, "extra"));
    assert.throws(() => admitWindowsAmdhip(f.output), /invalid or writable top-level layout/);
    f.withWritableOutput(() => fs.unlinkSync(extra));

    const stale = mkdir(path.join(f.root, "stale"), 0o700);
    for (const name of [ c.library.fileName, licenseBase ]) {
      fs.copyFileSync(path.join(f.output, name), path.join(stale, name));
      fs.chmodSync(path.join(stale, name), 0o444);
    }
    writeFile(path.join(stale, "sdk.json"), JSON.stringify({ ...f.receipt, recipe: { ...f.receipt.recipe, files: {}}}), 0o444);
    fs.chmodSync(stale, 0o555);
    assert.throws(() => admitWindowsAmdhip(stale), /receipt is stale, malformed or incomplete/);

    if (process.platform !== "win32") {
      const backup = path.join(f.root, "amdhip64.original");
      f.withWritableOutput(() => { fs.renameSync(f.libraryPath, backup); fs.symlinkSync(backup, f.libraryPath); });
      assert.throws(() => admitWindowsAmdhip(f.output), /bounded canonical regular file/);
      f.withWritableOutput(() => {
        fs.unlinkSync(f.libraryPath);
        fs.renameSync(backup, f.libraryPath);
        fs.linkSync(f.libraryPath, path.join(f.root, "hardlink"));
      });
      assert.throws(() => admitWindowsAmdhip(f.output), /bounded canonical regular file/);
    }
  });
});
