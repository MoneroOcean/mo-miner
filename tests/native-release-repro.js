"use strict";

const { randomUUID } = require("node:crypto");
const {
  test, assert, fs, path, repo, os, describe, assertFields, assertRows, assertThrowsEach, editJson, expectRun,
  fileHashes, fixtureTests, mkdir, plainTempDir, readJson, sha256, tempDir, testRows, withEnv, writeArchive,
  writeFile, writeFiles, writeJson,
} = require("./common/host-test");
const { buildNativeArtifact } = require("../scripts/build-release");
const { packageNativeRelease } = require("../scripts/package-native-release");
const { fileHash, readBuildJson, sourceInputs } = require("../scripts/build-source-inputs");
const { hermesPins } = require("../scripts/build-native-hermes");
const rocmProducer = require("../scripts/build-native-rocm-host-runtime");
const { staticSyclRecipeFiles } = require("../scripts/native-sycl-inputs");
const { nativeStaticRuntimeInputs, nativeHermesInputs, nativeRocmHostInputs, nativeNvrtcInputs, gitOutput } = require("../scripts/native-release-sdk-inputs");
const { linuxSysrootRecord, linuxSysrootReceiptSha256 } = require("../scripts/native-linux-sysroot");
const { fileBinding: fileRecord } = require("./common/rest-build-release");

const enabled = process.env["MOM_TEST_NATIVE_REPRO"] === "1";
const keys = [ "MOM_TEST_NATIVE_REPRO_CONFIG", "MOM_TEST_NATIVE_REPRO_UPX", "MOM_TEST_NATIVE_REPRO_UPX_SHA256",
  "MOM_TEST_NATIVE_REPRO_CMAKE", "MOM_TEST_NATIVE_REPRO_ROOT" ];
const lateNoticeKeys = [ "MOM_TEST_NATIVE_REPRO_NOTICES", "MOM_TEST_NATIVE_REPRO_NOTICES_SHA256",
  "MOM_TEST_NATIVE_REPRO_NOTICE_REVIEW", "MOM_TEST_NATIVE_REPRO_NOTICE_REVIEW_SHA256" ];
const markerName = ".native-repro-test-owner.json", summaryName = "repro-summary.json";
const isObj = (v) => Boolean(v && typeof v === "object" && !Array.isArray(v));
const normPath = (p) => process.platform === "win32" ? p.toLowerCase() : p;
const requireHex64 = (key, val) => { if (!/^[a-f0-9]{64}$/.test(val)) { throw new Error(key + " must be a lowercase SHA-256"); } };
const requireAbsPath = (key, val) => { if (!path.isAbsolute(val) || val.length > 4096 || /[\0\r\n]/.test(val)) { throw new Error(key + " must be an absolute path"); } };
const inside = (root, candidate) => {
  const rel = path.relative(root, candidate);
  return rel === "" || (rel !== ".." && !rel.startsWith(".." + path.sep) && !path.isAbsolute(rel));
};

function settingsFromEnvironment(env) {
  if (env["MOM_TEST_NATIVE_REPRO"] !== "1") { return null; }
  for (const key of keys) { if (!env[key]) { throw new Error("Missing " + key); } }
  const [ config = "", upx = "", upxSha256 = "", cmake = "", root = "" ] = keys.map((k) => env[k]);
  const noticeValues = lateNoticeKeys.map((k) => env[k]);
  let lateNotice;
  if (noticeValues.some((v) => v !== undefined)) {
    if (noticeValues.some((v) => !v)) { throw new Error("Late-notice A/B requires a notice body and review manifest, each with an explicit SHA-256 pin"); }
    const [ notices = "", noticesSha256 = "", review = "", reviewSha256 = "" ] = noticeValues;
    requireHex64(lateNoticeKeys[1], noticesSha256); requireHex64(lateNoticeKeys[3], reviewSha256);
    lateNotice = { notices, noticesSha256, review, reviewSha256 };
  }
  const cacheMode = env["MOM_TEST_NATIVE_REPRO_CACHE_MODE"] || "disabled";
  if (cacheMode !== "disabled" && cacheMode !== "warm") { throw new Error("MOM_TEST_NATIVE_REPRO_CACHE_MODE must be disabled or warm"); }
  for (const [ key, val ] of [[ keys[0], config ], [ keys[1], upx ], [ keys[3], cmake ], [ keys[4], root ],
    ...(lateNotice ? [[ lateNoticeKeys[0], lateNotice.notices ], [ lateNoticeKeys[2], lateNotice.review ]] : []) ]) { requireAbsPath(key, val); }
  requireHex64(keys[2], upxSha256);
  const keep = env["MOM_TEST_NATIVE_REPRO_KEEP"];
  if (keep !== undefined && keep !== "0" && keep !== "1") { throw new Error("MOM_TEST_NATIVE_REPRO_KEEP must be 0 or 1"); }
  return { config, upx, upxSha256, cmake, root: path.resolve(root), keep: keep === "1", ...(lateNotice ? { lateNotice } : {}), cacheMode };
}

function requireEmptyCacheOverlay(directory) {
  const stat = fs.lstatSync(directory, { throwIfNoEntry: false });
  assert.ok(stat?.isDirectory() && !stat.isSymbolicLink(), "Warm-cache mode requires a real cache overlay directory");
  assert.equal(normPath(fs.realpathSync(directory)), normPath(directory), "Warm-cache overlay must be canonical, not a symlink path");
  assert.deepEqual(fs.readdirSync(directory), [], "Warm-cache mode requires a fresh empty cache overlay");
}

const outputDirectories = (root) => [ path.join(root, "pass-a", "release"), path.join(root, "pass-b", "deep", "release") ];
const canonical = (val) => Array.isArray(val) ? val.map(canonical) : !isObj(val) ? val
  : Object.fromEntries(Object.entries(val).sort(([ a ], [ b ]) => a.localeCompare(b)).map(([ k, v ]) => [ k, canonical(v) ]));
const stableJson = (value) => JSON.stringify(canonical(value));

function sortedHashMap(value) {
  assert.ok(isObj(value));
  const rows = Object.entries(value).sort(([ a ], [ b ]) => a.localeCompare(b));
  for (const [ name, hash ] of rows) { assert.equal(typeof name, "string"); assert.match(String(hash), /^[a-f0-9]{64}$/); }
  return Object.fromEntries(rows);
}

function stableComponentHashes(entry, producerPath) {
  assert.ok(isObj(entry));
  const map = sortedHashMap(entry["componentHashes"]), producerReceiptSha256 = map[producerPath];
  assert.match(producerReceiptSha256 || "", /^[a-f0-9]{64}$/); delete map[producerPath];
  return { map, producerReceiptSha256 };
}

const cacheObjectRows = (cache) => !isObj(cache) ? [] : Array.isArray(cache.objects) ? cache.objects
  : Array.isArray(cache.batches) ? cache.batches.flatMap((b) => isObj(b) && Array.isArray(b.objects) ? b.objects : []) : [];

function stableInputEvidence(producer, rawRoot) {
  assert.ok(isObj(producer));
  const app = isObj(producer.application) ? producer.application : {}, appIn = isObj(app.applicationInputs) ? app.applicationInputs : {};
  const objects = new Map(cacheObjectRows(producer.objectCache || app.objectCache)
    .filter((r) => isObj(r) && typeof r.object === "string" && path.isAbsolute(r.object) && inside(rawRoot, r.object) && /\.(?:obj|o)$/.test(r.object))
    .map((r) => [ r.object, r.objectSha256 ]));
  const stableExternal = (value) => {
    const selected = {};
    for (const [ file, hash ] of Object.entries(sortedHashMap(value))) {
      assert.ok(path.isAbsolute(file), "Public build-input receipt paths must be absolute");
      if (objects.has(file)) { assert.equal(hash, objects.get(file), "Generated object differs from its declared build input"); } else {
        selected[inside(rawRoot, file) ? "$output/" + path.relative(rawRoot, file).split(path.sep).join("/") : file] = hash;
      }
    }
    return selected;
  };
  const optMap = (v) => isObj(v) ? sortedHashMap(v) : null;
  const evidence = {
    recipe: producer.recipe || null, sourceHashes: isObj(producer.sourceHashes) ? producer.sourceHashes : null,
    windowsInputs: optMap(app.files), windowsGraphs: app.graphs || null,
    linuxApplicationFiles: optMap(appIn.files), linuxApplicationGraph: optMap(appIn.graph),
    sdk: optMap(producer.sdkInputs?.hashes), components: optMap(producer.components?.hashes),
    dependencies: producer.dependencyHashes ? stableExternal(producer.dependencyHashes) : null,
    externalBuildInputs: isObj(producer.inputHashes) ? stableExternal(producer.inputHashes) : null,
  };
  assert.ok(evidence.windowsInputs || evidence.linuxApplicationFiles, "Producer receipt is missing admitted application inputs");
  const serialized = stableJson(evidence);
  return { sha256: sha256(serialized), bytes: Buffer.byteLength(serialized), fields: Object.keys(evidence) };
}

function regularInput(file, label) {
  const stat = fs.lstatSync(file);
  assert.ok(stat.isFile() && !stat.isSymbolicLink(), label + " must be a regular non-symlink file");
  return { path: file, realpath: fs.realpathSync(file), bytes: stat.size, sha256: fileHash(file) };
}
const verifyInputPin = (pin, label) => assert.deepEqual(regularInput(pin.path, label), pin, label + " changed during A/B build");
const artifactRecord = (file, expected, label) => {
  const input = regularInput(file, label);
  assert.equal(input.sha256, expected, label + " hash differs from its public receipt");
  return { bytes: input.bytes, sha256: input.sha256 };
};

function verifyLateNoticeReview(pins) {
  const review = require("../scripts/check-native-notices").checkNativeNoticeReview(pins.review.path, pins.notices.path);
  assert.deepEqual(review.notice, { sha256: pins.notices.sha256, bytes: pins.notices.bytes });
}

function pinLateNoticeInputs(settings) {
  const pins = {
    notices: regularInput(settings.notices, "Late notice body"), review: regularInput(settings.review, "Late notice review manifest"),
    reviewRecipe: regularInput(require.resolve("../scripts/check-native-notices"), "Notice review recipe"),
  };
  assert.equal(pins.notices.sha256, settings.noticesSha256, "Late notice body differs from its explicit SHA-256");
  assert.equal(pins.review.sha256, settings.reviewSha256, "Late notice review manifest differs from its explicit SHA-256");
  verifyLateNoticeReview(pins);
  return pins;
}

function verifyLateNoticeInputs(pins) {
  for (const [ pin, label ] of [[ pins.notices, "Late notice body" ], [ pins.review, "Late notice review manifest" ], [ pins.reviewRecipe, "Notice review recipe" ]]) { verifyInputPin(pin, label); }
  verifyLateNoticeReview(pins);
}

const fixturePath = (name) => path.join(os.tmpdir(), "native-repro-fixture", name);
const validEnvironment = (pair) => ({
  MOM_TEST_NATIVE_REPRO: "1", MOM_TEST_NATIVE_REPRO_CONFIG: fixturePath("config.json"),
  MOM_TEST_NATIVE_REPRO_UPX: fixturePath("upx"), MOM_TEST_NATIVE_REPRO_UPX_SHA256: "0".repeat(64),
  MOM_TEST_NATIVE_REPRO_CMAKE: fixturePath("cmake"), MOM_TEST_NATIVE_REPRO_ROOT: fixturePath("fresh-output"),
  ...(pair ? { MOM_TEST_NATIVE_REPRO_NOTICES: pair.notices, MOM_TEST_NATIVE_REPRO_NOTICES_SHA256: pair.noticesSha256,
    MOM_TEST_NATIVE_REPRO_NOTICE_REVIEW: pair.review, MOM_TEST_NATIVE_REPRO_NOTICE_REVIEW_SHA256: pair.reviewSha256 } : {}),
});

test.describe("Native build reproducibility opt-in admission", () => {
  testRows("default invocation opts out without resolving any SDK, tool, or output path",
    [{}, { MOM_TEST_NATIVE_REPRO: "0", MOM_TEST_NATIVE_REPRO_CONFIG: "/must/not/be-read" },
      { MOM_TEST_NATIVE_REPRO: "0", MOM_TEST_NATIVE_REPRO_NOTICES: "relative.txt" }],
    (env) => assert.equal(settingsFromEnvironment(env), null));

  test("opt-in requires explicit immutable inputs, valid paths/hashes, cache overlays, and late-notice pairs", (t) => {
    assert.throws(() => settingsFromEnvironment({ MOM_TEST_NATIVE_REPRO: "1" }), /MOM_TEST_NATIVE_REPRO_CONFIG/);
    const env = validEnvironment();
    assertFields(settingsFromEnvironment(env), { root: path.resolve(env["MOM_TEST_NATIVE_REPRO_ROOT"]), cacheMode: "disabled", lateNotice: undefined });
    assert.equal(settingsFromEnvironment({ ...env, MOM_TEST_NATIVE_REPRO_CACHE_MODE: "warm" })?.cacheMode, "warm");
    for (const key of keys) { assert.throws(() => settingsFromEnvironment({ ...env, [key]: undefined }), new RegExp(key)); }
    assertThrowsEach((patch) => settingsFromEnvironment({ ...env, ...patch }), [
      [{ MOM_TEST_NATIVE_REPRO_CACHE_MODE: "force" }, /CACHE_MODE/ ], [{ MOM_TEST_NATIVE_REPRO_CONFIG: "config.json" }, /absolute path/ ],
      [{ MOM_TEST_NATIVE_REPRO_UPX_SHA256: "bad" }, /SHA-256/ ], [{ MOM_TEST_NATIVE_REPRO_KEEP: "yes" }, /KEEP/ ],
    ]);

    const pair = { notices: fixturePath("THIRD-PARTY-NOTICES.txt"), noticesSha256: "a".repeat(64),
        review: fixturePath("native-notice-review.json"), reviewSha256: "b".repeat(64) }, late = validEnvironment(pair);
    assert.deepEqual(settingsFromEnvironment(late)?.lateNotice, pair);
    for (const key of lateNoticeKeys) { assert.throws(() => settingsFromEnvironment({ ...late, [key]: undefined }), /Late-notice A\/B requires/); }
    assertThrowsEach((key) => settingsFromEnvironment({ ...late, [key]: "relative-input" }), [ lateNoticeKeys[0], lateNoticeKeys[2] ], /absolute path/);
    assertThrowsEach((key) => settingsFromEnvironment({ ...late, [key]: "bad" }), [ lateNoticeKeys[1], lateNoticeKeys[3] ], /lowercase SHA-256/);
    assertRows([ keys[0], keys[1], keys[3], keys[4], lateNoticeKeys[0], lateNoticeKeys[2] ], (key) =>
      assertThrowsEach((suffix) => settingsFromEnvironment({ ...late, [key]: late[key] + suffix }), [ "\0", "\r", "\n", "x".repeat(4097) ], /absolute path/));

    const overlayRoot = tempDir(t, "native-repro-cache-overlay-"), cache = mkdir(path.join(overlayRoot, "cache"));
    assert.doesNotThrow(() => requireEmptyCacheOverlay(cache));
    const sentinel = writeFile(path.join(cache, "existing"), "preserve");
    assert.throws(() => requireEmptyCacheOverlay(cache), /fresh empty cache overlay/);
    assert.equal(fs.readFileSync(sentinel, "utf8"), "preserve");
    assert.throws(() => requireEmptyCacheOverlay(path.join(overlayRoot, "missing")), /real cache overlay directory/);
    if (process.platform !== "win32") {
      const link = path.join(overlayRoot, "cache-link"); fs.symlinkSync(cache, link, "dir");
      assert.throws(() => requireEmptyCacheOverlay(link), /real cache overlay directory/);
    }
  });

  const reviewedBuildNode = require("../runtime/native-notice-review.json").buildNode;
  test("late notice body and review manifest hashes are checked against maintained review",
    { skip: process.platform !== "linux" || process.version !== reviewedBuildNode }, (t) => {
      const root = tempDir(t, "native-repro-notice-review-"), notices = path.join(repo, "THIRD-PARTY-NOTICES.txt"),
        reviewPath = path.join(repo, "runtime/native-notice-review.json");
      const late = settingsFromEnvironment(validEnvironment({ notices, noticesSha256: fileHash(notices), review: reviewPath, reviewSha256: fileHash(reviewPath) }))?.lateNotice;
      assert.ok(late);
      const pins = pinLateNoticeInputs(late);
      assert.ok(pins.notices.sha256 === late.noticesSha256 && pins.review.sha256 === late.reviewSha256);
      assertThrowsEach((key) => pinLateNoticeInputs({ ...late, [key]: "0".repeat(64) }), [ "noticesSha256", "reviewSha256" ], /explicit SHA-256/);
      const altered = path.join(root, "native-notice-review.json"); fs.copyFileSync(late.review, altered);
      editJson(altered, (rev) => { rev.notice.sha256 = "0".repeat(64); });
      assert.throws(() => pinLateNoticeInputs({ ...late, review: altered, reviewSha256: fileHash(altered) }), /tracked third-party notices differ/i);
    });

  test("pass roots, canonical JSON, component hashes, input evidence, and artifact rehashes enforce exact boundaries", (t) => {
    const root = path.join(os.tmpdir(), "native-repro-root"), [ a, b ] = outputDirectories(root);
    assert.ok(a !== b && inside(root, a) && inside(root, b) && !inside(root, path.join(os.tmpdir(), "native-repro-root-escape", "pass-a")));
    assert.equal(path.relative(root, a), path.join("pass-a", "release")); assert.equal(path.relative(root, b), path.join("pass-b", "deep", "release"));
    assert.equal(stableJson({ z: 1, a: { y: 2, x: 3 }}), stableJson({ a: { x: 3, y: 2 }, z: 1 }));
    assert.notEqual(stableJson({ rows: [ 1, 2 ]}), stableJson({ rows: [ 2, 1 ]}));

    const [ hashA, hashB, hashC, hashD ] = [ "a", "b", "c", "d" ].map((c) => c.repeat(64));
    const component = (file, producer, library) => stableComponentHashes({ componentHashes: { [file]: producer, "/sdk/lib.a": library }}, file);
    const compA = component("/a/raw/result.json", hashA, hashB), compB = component("/b/raw/result.json", hashC, hashB);
    assert.deepEqual(compA.map, compB.map); assert.notEqual(compA.producerReceiptSha256, compB.producerReceiptSha256);
    assert.throws(() => stableComponentHashes({ componentHashes: { "/sdk/lib.a": hashB }}, "/missing/result.json"));
    assert.notDeepEqual(compA.map, component("/b/result.json", hashC, hashD).map);

    const base = path.join(os.tmpdir(), "native-repro-evidence"), application = { files: { "/sdk/lib.a": hashA }};
    for (const [ name, inputs, relocate ] of [
      [ "compiler", (h, out) => ({ application: { ...application, graphs: [ "fixed graph" ]},
        objectCache: { objects: [{ object: path.join(out, "controller.obj"), objectSha256: hashA }]},
        inputHashes: { [path.join(out, "controller.obj")]: hashA, "/tool/compiler": h }}), true ],
      [ "policy", (h, out) => ({ inputHashes: { [path.join(out, "policy.json")]: h }}), true ],
      [ "Windows sources", (h) => ({ sourceHashes: { before: { "mom.js": h }, after: { "mom.js": h }}}) ],
      [ "dependencies", (h) => ({ application: { files: { "/source/controller.js": hashA }}, dependencyHashes: { "/sdk/hip/device.h": h }}) ],
      [ "undeclared object", (h) => ({ inputHashes: { [path.join(base, "not-generated.obj")]: h }}) ],
    ]) {
      const left = relocate ? path.join(base, "a") : base, right = relocate ? path.join(base, "b") : base;
      const digest = (hash, dir) => stableInputEvidence({ application, ...inputs(hash, dir) }, dir).sha256;
      if (relocate) { assert.equal(digest(hashA, left), digest(hashA, right), name); }
      assert.notEqual(digest(hashA, left), digest(hashB, left), name);
    }
    const object = path.join(base, "controller.obj");
    assert.throws(() => stableInputEvidence({ application, objectCache: { batches: [{ objects: [{ object, objectSha256: hashB }]}]},
      inputHashes: { [object]: hashA }}, base), /Generated object differs/);

    const file = writeFile(path.join(tempDir(t, "native-repro-artifact-"), "mom"), "original"), origHash = fileHash(file);
    assert.equal(artifactRecord(file, origHash, "Artifact").bytes, 8);
    writeFile(file, "modified"); assert.throws(() => artifactRecord(file, origHash, "Artifact"), /hash differs/);
  });
});

test.describe("Native build reproducibility full A/B", () => {
  test("two fresh public native builds, packing passes, and archives are byte-identical", {
    skip: !enabled && "Set MOM_TEST_NATIVE_REPRO=1 and explicit CONFIG, UPX, UPX_SHA256, CMAKE, and ROOT; optional late notices require NOTICES, NOTICES_SHA256, NOTICE_REVIEW, NOTICE_REVIEW_SHA256",
  }, () => {
    assert.ok(enabled && process.arch === "x64");
    const settings = settingsFromEnvironment(process.env); assert.ok(settings);
    const { root } = settings, parent = path.dirname(root);
    assert.equal(normPath(fs.realpathSync(parent)), normPath(parent), "The caller-selected existing output parent must be canonical");
    assert.equal(inside(repo, root), false, "Output cannot enter the maintained repository");
    assert.equal(fs.lstatSync(root, { throwIfNoEntry: false }), undefined, "Select a new output root; existing data is never overwritten");
    const configPin = regularInput(settings.config, "Native SDK descriptor"), upxPin = regularInput(settings.upx, "Pinned UPX"),
      cmakePin = regularInput(settings.cmake, "Pinned CMake"), packageRecipePin = regularInput(require.resolve("../scripts/package-native-release"), "Archive recipe");
    const pinnedInputs = [[ configPin, "Native SDK descriptor" ], [ upxPin, "Pinned UPX" ], [ cmakePin, "Pinned CMake" ], [ packageRecipePin, "Archive recipe" ]];
    assert.equal(upxPin.sha256, settings.upxSha256, "Selected UPX differs from its explicit SHA-256");
    const lateNoticePins = settings.lateNotice ? pinLateNoticeInputs(settings.lateNotice) : undefined;
    if (process.platform !== "win32") { fs.accessSync(settings.upx, fs.constants.X_OK); fs.accessSync(settings.cmake, fs.constants.X_OK); }
    const descriptor = readBuildJson(settings.config);
    assert.ok(isObj(descriptor) && descriptor.version === 1, "Configuration must be an explicit version-1 native descriptor");
    const windows = Object.hasOwn(descriptor, "windowsSdk");
    if (windows) {
      assert.ok(descriptor.application && !descriptor.nativeSources, "Pair testing requires a pre-admitted Windows application descriptor");
      require("../scripts/build-native-windows-controller").validateWindowsControllerConfig(descriptor);
    } else {
      assert.ok(descriptor.components && !descriptor.nativeSources, "Pair testing requires explicit pre-admitted Linux components");
      require("../scripts/build-native-release").nativeSdkConfig(descriptor, repo);
    }
    if (settings.cacheMode === "warm") {
      assert.ok(process.platform === "linux" && !windows, "Warm-cache qualification requires Linux and a Linux SDK descriptor");
      requireEmptyCacheOverlay(path.join(repo, "build", "cache"));
    }

    const token = randomUUID(), passes = [], summaryPath = path.join(root, summaryName);
    let owned = false, success = false;
    const summary = {
      version: 1, buildOnly: true, publicationQualified: false, freshRuntimeRequired: true,
      scope: "Two fresh public builds from one admitted fixed-SDK descriptor, public in-memory UPX and archive APIs; no miner execution or runtime/performance/publication claim. A full cold SDK-chain reproducibility claim is not made.",
      cacheDisabled: settings.cacheMode === "disabled", cacheMode: settings.cacheMode,
      inputs: { config: configPin, upx: upxPin, cmake: cmakePin, packageRecipe: packageRecipePin, ...(lateNoticePins ? { lateNotice: lateNoticePins } : {}) },
      passes, comparisons: {}, pairByteIdentical: false,
    };
    try {
      fs.mkdirSync(root, { mode: 0o700 }); owned = true;
      fs.writeFileSync(path.join(root, markerName), token, { flag: "wx", mode: 0o600 });
      const environment = { ...process.env, MOM_NATIVE_CACHE: settings.cacheMode === "warm" ? "1" : "0", TZ: "UTC", LC_ALL: "C" };
      if (settings.cacheMode === "warm") { delete environment["MOM_FORCE_REBUILD"]; }
      const { version } = require("../package.json");
      for (const [ index, output ] of outputDirectories(root).entries()) {
        mkdir(path.dirname(output));
        const packageOutput = settings.lateNotice ? output + ".late-notice" : undefined;
        assert.ok(!fs.existsSync(output) && !fs.existsSync(output + ".unpacked") && (!packageOutput || !fs.existsSync(packageOutput)));
        const built = buildNativeArtifact(settings.config, output, { upx: settings.upx, upxSha256: settings.upxSha256 }, environment);
        assert.ok(built.buildOnly === true && built.publicationQualified === false && built.source && built.artifact);
        const unpacked = output + ".unpacked", entryPath = path.join(output, "entrypoint.json"), producerPath = path.join(unpacked, "result.json");
        const entry = readBuildJson(entryPath), producer = readBuildJson(producerPath);
        if (windows) { assert.ok(producer.dependencyHashes && Object.keys(sortedHashMap(producer.dependencyHashes)).length > 0); }
        assert.ok(entry.buildOnly === true && !entry.publicationQualified && producer.buildOnly === true && !producer.publicationQualified);
        assertFields(entry, { configHash: configPin.sha256, generatedDescriptor: undefined });
        const raw = artifactRecord(built.source.path, built.source.sha256, "Unpacked executable"); assert.equal(built.source.bytes, raw.bytes);
        const packed = artifactRecord(built.artifact.path, built.artifact.sha256, "Packed executable");
        assert.ok(entry.source.sha256 === raw.sha256 && entry.artifact.sha256 === packed.sha256 && (producer.artifact?.sha256 || producer.sha256) === raw.sha256);
        const cache = producer.objectCache || producer.application?.objectCache, cacheRows = cacheObjectRows(cache);
        assert.ok(cache && cacheRows.length > 0);
        const warm = settings.cacheMode === "warm", hit = warm && index === 1;
        if (warm) { assert.equal(cacheRows.length, 13); }
        if (hit) { assert.equal(cacheRows.length, passes[0]?.objectCache.rows); }
        assertFields(cache, { cacheHits: hit ? cacheRows.length : 0, cacheMisses: hit ? 0 : cacheRows.length });
        for (const row of cacheRows) { assert.equal(row.cacheHit, hit, row.object); }
        if (lateNoticePins) { verifyLateNoticeInputs(lateNoticePins); }
        const packaged = settings.lateNotice && packageOutput
          ? packageNativeRelease(entryPath, settings.cmake, version, undefined, { output: packageOutput, notices: settings.lateNotice.notices })
          : packageNativeRelease(entryPath, settings.cmake, version);
        assert.ok(packaged.buildOnly === true && !packaged.publicationQualified && packaged.exactOriginalBytes === true);
        const packageReceipt = readBuildJson(path.join(packageOutput || output, "native-package.json"));
        assertFields(packageReceipt.tool, { path: cmakePin.path, sha256: cmakePin.sha256 });
        if (lateNoticePins && packageOutput) {
          assert.equal(packageReceipt.version, 2);
          assert.deepEqual(packageReceipt.notices, { path: path.join(packageOutput, "THIRD-PARTY-NOTICES.txt"), sha256: lateNoticePins.notices.sha256, bytes: lateNoticePins.notices.bytes });
          if (!entry.noticeAssembly) { assert.ok(packageReceipt.noticeAssembly === undefined && packaged.noticeAssembly === undefined); }
        } else { assert.equal(packageReceipt.version, 1); }
        const archive = artifactRecord(packaged.archive.path, packaged.archive.sha256, "Release archive");
        assert.equal(packageReceipt.archive.sha256, archive.sha256);
        const stableComponents = stableComponentHashes(entry, producerPath);
        assert.equal(stableComponents.producerReceiptSha256, fileHash(producerPath));
        const inputEvidence = stableInputEvidence(producer, unpacked);
        for (const [ pin, label ] of pinnedInputs) { verifyInputPin(pin, label); }
        if (lateNoticePins) { verifyLateNoticeInputs(lateNoticePins); }
        const packCommand = built.commands?.find((c) => c.args?.includes("--best")); assert.ok(packCommand?.command === settings.upx);
        passes.push({ label: index === 0 ? "pass-a" : "pass-b", output, unpacked, ...(packageOutput ? { packageOutput } : {}),
          raw, packed, archive, configHash: entry.configHash, recipe: entry.recipe, stableComponents, inputEvidence,
          objectCache: { cacheHits: cache.cacheHits, cacheMisses: cache.cacheMisses, rows: cacheRows.length },
          packing: { toolSha256: upxPin.sha256, flags: packCommand.args.filter((arg) => !path.isAbsolute(arg) || !inside(root, arg)), recipe: built.recipe }});
      }
      const [ a, b ] = passes, name = windows ? "mom.exe" : "mom";
      for (const pass of passes) {
        artifactRecord(path.join(pass.unpacked, name), pass.raw.sha256, "Final raw executable");
        artifactRecord(path.join(pass.output, name), pass.packed.sha256, "Final packed executable");
        artifactRecord(path.join(pass.packageOutput || pass.output, `mom-v${version}-${windows ? "win.zip" : "lin.tgz"}`), pass.archive.sha256, "Final release archive");
      }
      const comparisons = Object.fromEntries([ "raw", "packed", "archive" ].map((k) => [ k, {
        sha256A: a[k].sha256, sha256B: b[k].sha256, bytesA: a[k].bytes, bytesB: b[k].bytes,
        identical: a[k].sha256 === b[k].sha256 && a[k].bytes === b[k].bytes,
      }]));
      const stable = a.configHash === b.configHash && [ "recipe", "inputEvidence", "packing" ].every((k) => stableJson(a[k]) === stableJson(b[k])) &&
        stableJson(a.stableComponents.map) === stableJson(b.stableComponents.map);
      Object.assign(summary, { comparisons, stableSourceConfigToolInputs: stable, pairByteIdentical: stable && Object.values(comparisons).every((v) => v.identical) });
      assert.equal(summary.pairByteIdentical, true, "A/B raw executable, packed executable, archive, or selected source/tool inputs differ; both passes were retained");
      fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + "\n", { flag: "wx", mode: 0o600 }); success = true;
      console.log(JSON.stringify({ pairByteIdentical: true, comparisons, stableSourceConfigToolInputs: stable,
        evidence: settings.keep ? summaryPath : "printed only; set MOM_TEST_NATIVE_REPRO_KEEP=1 to retain successful outputs" }));
    } catch (error) {
      const text = error instanceof Error ? error.stack || error.message : String(error);
      summary.failure = text.length > 2048 ? text.slice(0, 2048) + "…" : text;
      if (owned && !fs.existsSync(summaryPath)) { fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + "\n", { flag: "wx", mode: 0o600 }); }
      throw error;
    } finally {
      if (success && owned && !settings.keep) {
        const marker = path.join(root, markerName), stat = fs.lstatSync(marker);
        assert.ok(stat.isFile() && !stat.isSymbolicLink() && fs.readFileSync(marker, "utf8") === token && normPath(fs.realpathSync(root)) === normPath(root));
        fs.rmSync(root, { recursive: true });
      }
    }
  });
});

const sysroot = linuxSysrootRecord({ receiptSha256: linuxSysrootReceiptSha256 });
const syclRecipe = [ "scripts/build-native-sycl-sdk.js", "scripts/native-sycl-inputs.js", "scripts/native-hcf.js", "scripts/native-jit-link.js",
  "scripts/native-linux-sysroot.js", "tests/reference/native-sycl-hcf-repro.cpp", "tests/reference/native-jit-cache.cpp",
  "scripts/build-environment.js", "scripts/native-audit.js", "scripts/native-resources.js", "runtime/adaptivecpp-static.patch", "runtime/adaptivecpp-jit.patch" ];
const hermesRecipe = [ "scripts/build-native-hermes.js", "scripts/build-source-inputs.js", "scripts/build-environment.js",
  "scripts/native-audit.js", "scripts/native-linux-sysroot.js", "runtime/hermes-host-rejections.patch" ];
const rocmRecipe = [ "scripts/build-native-rocm-host-runtime.js", "scripts/build-native-sycl-sdk.js", "scripts/build-native-comgr-sdk.js",
  "scripts/prepare-native-sdk-sources.js", "scripts/build-native-release.js", "scripts/build-source-inputs.js",
  "scripts/build-environment.js", "scripts/native-audit.js", "scripts/native-sycl-inputs.js", "scripts/native-hcf.js",
  "scripts/native-linux-sysroot.js", "scripts/build-native-libdrm.js" ];
const syclRevision = "da2463e45aa90aa36306c45abcfc05b87de51bc6";
const archive = (file) => writeArchive(file, "fixture\n");
const recipe = (files) => sourceInputs(repo, [], files);
const copyX64 = (file) => { mkdir(path.dirname(file)); fs.copyFileSync("/bin/true", file); return file; };
const gitProbe = (responses) => (_cmd, args) => {
  for (const [ token, text ] of Object.entries(responses)) { if (args.includes(token)) { return text; } }
  throw new Error("Unexpected Git fixture request: " + args.join(" "));
};

function comgrFixture(parent, separateLlvm = false) {
  const comgrArchive = archive(path.join(parent, "comgr/libamd_comgr.a")), header = writeFile(path.join(parent, "comgr/include/amd_comgr.h"));
  const receipt = writeJson(path.join(parent, "comgr/result.json"), { version: 1 });
  const lld = mkdir(path.join(parent, "lld")), llvm = separateLlvm ? mkdir(path.join(parent, "llvm")) : lld, device = mkdir(path.join(parent, "device"));
  return { receipt, archive: comgrArchive, header, llvmVersion: "21.1.8", roots: { llvm, lld, device }, files: fileHashes([ receipt, comgrArchive, header ]) };
}

function createStaticFixture(scratch, name, cuda = false) {
  const parent = path.join(scratch, "static-" + name), root = mkdir(path.join(parent, "acpp")), receipt = path.join(root, "result.json");
  const source = mkdir(path.join(parent, "acpp-source")), build = mkdir(path.join(root, "build")), rocm = mkdir(path.join(parent, "rocm"));
  const hip = archive(path.join(rocm, "lib/libamdhip64.a"));
  let cudaInputs;
  if (cuda) {
    const sdk = mkdir(path.join(parent, "cuda-12.9")), libRoot = mkdir(path.join(sdk, "targets/x86_64-linux/lib")), alias = path.join(parent, "cuda");
    const libraries = [ archive(path.join(libRoot, "libcudart_static.a")), archive(path.join(libRoot, "libculibos.a")) ];
    fs.symlinkSync(sdk, alias, "dir"); fs.symlinkSync(libRoot, path.join(sdk, "lib64"), "dir");
    cudaInputs = { libraries, cachePaths: libraries.map((f) => path.join(alias, "lib64", path.basename(f))) };
  }
  const cc = writeFile(path.join(parent, "tools/icx")), cxx = writeFile(path.join(parent, "tools/icpx")), comgr = comgrFixture(parent);
  const compilerMetadata = { hostCompilers: { cc, cxx }, hostCompilerInputs: fileHashes([ cc, cxx ]), compilerVersions: { [cc]: "Intel C fixture", [cxx]: "Intel C++ fixture" }};
  const fingerprints = { ...compilerMetadata.hostCompilerInputs, ...comgr.files }, producerRecipe = recipe(syclRecipe);
  const inputs = { source, build, revision: syclRevision, cxx, flags: [], libraries: [ hip, ...(cudaInputs?.libraries || []) ], links: [ "-ldl" ], comgr };
  const plan = { admitted: { source, revision: syclRevision }, version: "21.1.8", ...compilerMetadata,
    commands: [[ "cmake", "-S", source ], [ "cmake", "--build", build ]], fingerprints, recipe: producerRecipe };
  const cacheFile = writeFile(path.join(build, "CMakeCache.txt"), [
    `CMAKE_HOME_DIRECTORY:INTERNAL=${source}`, "ACPP_STATIC_RUNTIME:BOOL=ON", `WITH_CUDA_BACKEND:BOOL=${cuda ? "ON" : "OFF"}`,
    "WITH_ROCM_BACKEND:BOOL=ON", "WITH_OPENCL_BACKEND:BOOL=OFF", "WITH_LEVEL_ZERO_BACKEND:BOOL=OFF", "WITH_VULKAN_BACKEND:BOOL=OFF",
    "ACPP_CUSTOM_PROFILE_WITH_SSCP_COMPILER:BOOL=ON", "ACPP_CUSTOM_PROFILE_WITH_STDPAR_COMPILER:BOOL=OFF", "ACPP_CUSTOM_PROFILE_WITH_ACCELERATED_CPU:BOOL=OFF",
    `ACPP_RESOURCE_GENERATOR:FILEPATH=${path.join(repo, "scripts/native-resources.js")}`,
    ...(cudaInputs ? [ `CUDA_cudart_static_LIBRARY:FILEPATH=${cudaInputs.cachePaths[0]}`, `CUDA_culibos_LIBRARY:FILEPATH=${cudaInputs.cachePaths[1]}` ] : []),
    "CMAKE_DISABLE_FIND_PACKAGE_HIP:UNINITIALIZED=ON", `ROCM_PATH:PATH=${rocm}`,
    `ROCM_DEVICE_LIBS_PATH:PATH=${path.join(comgr.roots.device, "amdgcn/bitcode")}`, `LLD_DIR:PATH=${path.join(comgr.roots.lld, "lib/cmake/lld")}`,
  ].join("\n") + "\n");
  const record = { version: 1, backend: cuda ? "cuda-hip" : "hip", ...(cuda ? { cudaVersion: 12090 } : {}),
    revision: syclRevision, inputs, ...compilerMetadata, fingerprints, libraries: fileHashes(inputs.libraries),
    recipe: producerRecipe, sysroot, buildOnly: true, publicationQualified: false, scope: "Fixture of the current build-only AdaptiveCpp result schema." };
  const save = () => { plan.fingerprints = record.fingerprints; writeJson(path.join(root, "plan.json"), plan); writeJson(receipt, record); };
  save();
  const patchText = [ "runtime/adaptivecpp-static.patch", "runtime/adaptivecpp-jit.patch" ].map((n) => fs.readFileSync(path.join(repo, n), "utf8")).join("");
  const gitRunner = gitProbe({ "rev-parse": syclRevision + "\n", diff: patchText, "ls-files": "" });
  return { root, receipt, record, comgr, save, cacheFile, cuda: cudaInputs, admit: (extra = {}) => nativeStaticRuntimeInputs(receipt, { gitRunner, readComgr: () => comgr, ...extra }) };
}

function openmpFixture(f) {
  const root = mkdir(path.join(f.root, "openmp-sdk")), receipt = writeJson(path.join(root, "result.json"), { version: 1 });
  const archiveFile = archive(path.join(root, "sdk/libomp.a")), files = fileHashes([ receipt, archiveFile ]);
  const admitted = { receipt, receiptSha256: fileHash(receipt), archive: archiveFile, files };
  return { root, archive: archiveFile, files, admitted,
    admit: (readOpenmp = (sel) => { assert.equal(sel, root); return admitted; }) => f.admit({ openmpSdkRoot: root, readOpenmp }),
    select(library = "/openmp/libomp.a", links = [], hash) {
      f.record.inputs.libraries.push(library); f.record.inputs.links.push(...links);
      f.record.libraries[library] = hash ?? fileHash(archiveFile); f.save();
    } };
}

function hermesFixture(parent, promiseSource) {
  const root = mkdir(path.join(parent, "hermes")), receipt = path.join(root, "result.json"), source = mkdir(path.join(root, "source"));
  const build = mkdir(path.join(root, "build")), promise = "lib/InternalJavaScript/01-Promise.js";
  writeFile(path.join(source, promise), fs.readFileSync(promiseSource));
  writeFile(path.join(build, "CMakeCache.txt"), [ "HERMESVM_INTERNAL_JAVASCRIPT_NATIVE:BOOL=ON", "HERMESVM_ALLOW_JIT:STRING=0",
    "HERMES_ENABLE_NAPI:BOOL=OFF", "HERMES_BUILD_SHARED_JSI:BOOL=OFF", "CMAKE_BUILD_TYPE:STRING=Release" ].join("\n") + "\n");
  const tools = [ "git", "cmake", "cc", "cxx", "ninja" ].map((n) => writeFile(path.join(parent, "tools", n)));
  const artifacts = Object.fromEntries(Object.entries({
    compiler: copyX64(path.join(build, "bin/shermes")),
    context: archive(path.join(build, "external/boost/boost_1_86_0/libs/context/libboost_context.a")),
    jsi: archive(path.join(build, "jsi/libjsi.a")), public: archive(path.join(build, "public/hermes/Public/libhermesPublic.a")),
    runtime: archive(path.join(build, "lib/libhermesvmlean_a.a")),
  }).map(([ k, f ]) => [ k, fileRecord(f) ]));
  writeJson(receipt, { version: 1, target: "linux", pins: hermesPins, source, build, artifacts,
    fingerprints: fileHashes([ ...tools, path.join(repo, "runtime/hermes-host-rejections.patch") ]),
    sources: { [promise]: fileHash(path.join(source, promise)) }, recipe: recipe(hermesRecipe), sysroot, buildOnly: true, publicationQualified: false });
  return { receipt, admit: () => nativeHermesInputs(receipt, { gitRunner: gitProbe({ "rev-parse": hermesPins.revision + "\n", diff: promise + "\n", "--others": "", "-z": promise + "\0" }) }) };
}

function rocmFixture(parent) {
  const root = mkdir(path.join(parent, "rocm-host")), prefix = mkdir(path.join(root, "sdk")), lib = mkdir(path.join(prefix, "lib"));
  const build = mkdir(path.join(root, "build")), sourceArchives = {};
  for (const name of [ "clr", "hip", "rocr" ]) {
    writeFile(path.join(root, "source", name, "CMakeLists.txt"));
    sourceArchives[name] = fileRecord(writeFile(path.join(root, `source-${name}.tar`), `source archive ${name}\n`));
  }
  const beforeDirs = { amdhip64: "clr/hipamd/lib", hiprtc: "clr/hipamd/lib", hsa: "rocr/runtime/hsa-runtime", hsakmt: "rocr/libhsakmt" };
  const archivesBefore = {}, archivesAfter = {};
  for (const [ name, basename ] of Object.entries(rocmProducer.archiveNames)) {
    archivesBefore[name] = fileRecord(archive(path.join(build, beforeDirs[name], basename)));
    archivesAfter[name] = fileRecord(archive(path.join(lib, basename)));
  }
  const installerOnlyArchives = { hsakmt: fileRecord(archive(path.join(build, "rocr/libhsakmt/archive", rocmProducer.hsakmtInstallArchiveName))) };
  writeFiles(path.join(prefix, "include/hip"), [ "hip_runtime.h", "hip_runtime_api.h", "hiprtc.h", "hip_version.h" ]);
  const osOrigins = {}, stagedDependencies = {};
  for (const [ name, basename, pkg ] of [[ "drm", "libdrm.a", "libdrm" ], [ "drmAmdgpu", "libdrm_amdgpu.a", "libdrm" ],
    [ "elf", "libelf.a", "libelf-dev" ], [ "numa", "libnuma.a", "libnuma-dev" ]]) {
    const original = archive(path.join(parent, "os", basename)), staged = archive(path.join(lib, basename));
    osOrigins[name] = { path: original, sha256: fileHash(original), package: pkg, architecture: "amd64", version: "1.2.3-1", status: pkg === "libdrm" ? "source" : "sysroot" };
    stagedDependencies[name] = { ...osOrigins[name], staged, stagedSha256: fileHash(staged) };
  }
  const comgr = comgrFixture(parent, true), overlayRoot = path.join(root, "comgr-install-include"), overlayDest = path.join(overlayRoot, "amd_comgr/amd_comgr.h");
  mkdir(path.dirname(overlayDest)); fs.copyFileSync(comgr.header, overlayDest);
  const hostCompilers = { cc: writeFile(path.join(parent, "tools/icx")), cxx: writeFile(path.join(parent, "tools/icpx")) };
  const sdkInputs = { ...comgr.files, ...fileHashes([ ...Object.values(osOrigins).map((o) => o.path), ...Object.values(hostCompilers) ]) };
  const dependencies = fileHashes([ writeFile(path.join(parent, "external/include/fixture.h")) ]);
  const consumerAdmission = { include: path.join(prefix, "include"), libraries: Object.values(archivesAfter).map((r) => r.path), comgr,
    links: [ "-Wl,--whole-archive", archivesAfter["hsa"].path, "-Wl,--no-whole-archive" ]};
  const configured = [ "rocr", "clr" ].map((name) => {
    const buildRoot = mkdir(path.join(build, name)), cache = writeFile(path.join(buildRoot, "CMakeCache.txt"), "fixture cache\n");
    const rows = Array.from({ length: 8 }, (_, i) => ({ directory: buildRoot, output: `object${i}.o`, command: `${hostCompilers.cxx} -c fixture.c -o object${i}.o` }));
    const depfiles = rows.map(({ output }) => writeFile(path.join(buildRoot, output + ".d"), `${output}: fixture.c\n`));
    return { name, cache, database: writeJson(path.join(buildRoot, "compile_commands.json"), rows), depfiles, commandCount: rows.length };
  });
  const receipt = path.join(root, "result.json"), record = {
    version: 1, pins: rocmProducer.pins, sources: sourceInputs(root, [ "source/clr", "source/hip", "source/rocr" ], []), sourceArchives,
    hostCompilers, hostCompilerInputs: fileHashes(Object.values(hostCompilers)),
    compilerVersions: { [hostCompilers.cc]: "Intel(R) 2026.2", [hostCompilers.cxx]: "Intel(R) 2026.2" },
    toolVersions: {}, toolOrigins: {}, osOrigins, python: {}, hipPchTools: {},
    comgrHeaderOverlay: { source: comgr.header, destination: overlayDest, includeRoot: overlayRoot, sha256: fileHash(comgr.header) },
    comgr: { receipt: comgr.receipt, archive: comgr.archive, llvmVersion: comgr.llvmVersion, roots: comgr.roots },
    sdkInputs, dependencies, configured, archivesBefore, archivesAfter, installerOnlyArchives, stagedDependencies,
    consumerAdmission, prefix, recipe: recipe(rocmRecipe), sysroot, buildOnly: true, executed: false, publicationQualified: false, scope: "ROCm host runtime fixture.",
  };
  writeJson(receipt, record);
  return { receipt, record, comgr, consumerAdmission, admit: () => nativeRocmHostInputs(receipt, { readComgr: () => comgr, readConsumer: () => consumerAdmission }) };
}

function nvrtcFixture(parent) {
  const root = mkdir(path.join(parent, "nvrtc")), sdk = mkdir(path.join(root, "sdk")), output = mkdir(path.join(root, "proof"));
  const archives = [ "libnvrtc_static.a", "libnvrtc-builtins_static.a", "libnvptxcompiler_static.a" ].map((n) => archive(path.join(sdk, "lib64", n)));
  const files = [ "compute_120.ptx", "compute_80.ptx", "sm_120.cubin", "sm_80.cubin" ].map((name) => {
    for (const dir of [ "actual", "expected", "lld" ]) { writeFile(path.join(output, dir, name), `output ${name}\n`); }
    const file = path.join(output, "actual", name);
    return { name, bytes: fs.statSync(file).size, sha256: fileHash(file) };
  });
  const executable = copyX64(path.join(output, "nvrtc-native")), lld = copyX64(path.join(output, "nvrtc-lld"));
  const sourceFile = "tests/reference/nvrtc-probe-kernel.inc", receipt = path.join(output, "result.json");
  const record = { sdk, bytes: fs.statSync(executable).size, needed: [ "libm.so.6", "libc.so.6" ],
    archives: archives.map((file) => ({ file, sha256: fileHash(file) })), files,
    source: { file: sourceFile, sha256: fileHash(path.join(repo, sourceFile)) },
    lld: { bytes: fs.statSync(lld).size, constructorScript: fileHash(path.join(repo, "runtime/static-constructors.ld")), byteExactOracle: true },
    scope: "Maintained NVRTC probe source compiled statically, byte-exact shared compiler oracle; CPU only, no GPU/runtime/performance qualification" };
  writeJson(receipt, record);
  return { receipt, record, output, sdk, archives, admit: () => nativeNvrtcInputs(receipt), admitVendor: () => nativeNvrtcInputs(receipt, { requireVendorProvenance: true }) };
}

function nvrtcVendorFixture(fixture) {
  const source = mkdir(path.join(path.dirname(fixture.sdk), "vendor-source")), sourceReceipt = path.join(source, "fetch.json");
  const tool = writeFile(path.join(source, "tools/tar"));
  const sourceArchives = [ "nvrtc", "nvptxcompiler" ].map((n) => writeFile(path.join(source, n + ".tar.xz"), `original ${n} archive\n`));
  const sdkOutputs = [ ...fixture.archives, ...Object.values(writeFiles(fixture.sdk, {
    "include/nvrtc.h": "NVRTC header\n", "include/nvPTXCompiler.h": "NVPTX header\n",
    "licenses/nvrtc/LICENSE": "NVRTC license\n", "licenses/nvptxcompiler/LICENSE": "NVPTX license\n",
  })) ];
  writeJson(sourceReceipt, { version: 1, archives: sourceArchives.map((file) => ({ file, sha256: fileHash(file) })) });
  const sdkReceipt = writeJson(path.join(fixture.sdk, "sdk.json"), { version: 1, source: "fixture" });
  const vendorRecipe = recipe([ "scripts/prepare-native-nvrtc-sdk.js", "scripts/fetch-native-sdk-sources.js", "scripts/probe-static-nvrtc.js", "scripts/build-source-inputs.js" ]).graph;
  const files = fileHashes([ ...new Set([ sdkReceipt, sourceReceipt, tool, ...sourceArchives, ...sdkOutputs, ...Object.keys(vendorRecipe).map((rel) => path.join(repo, ...rel.split("/"))) ]) ]);
  return { inputs: { receipt: { version: 1 }, receiptFile: sdkReceipt, receiptSha256: "a".repeat(64), files }, sdkOutputs, recipe: vendorRecipe };
}

describe("Linux native release SDK receipt admission", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  const sdkTest = fixtureTests({}, (t) => {
    const scratch = plainTempDir(t, "native-release-sdk-inputs-");
    return { scratch, staticFixture: (name, cuda) => createStaticFixture(scratch, name, cuda) };
  });

  sdkTest("shares SDK recipe closures and isolates source Git probes from ambient PATH/env overrides", ({ scratch }) => {
    assert.deepEqual([ ...staticSyclRecipeFiles ].sort(), [ ...syclRecipe ].sort());
    assert.deepEqual([ ...rocmProducer.recipeFiles ].sort(), [ ...rocmRecipe ].sort());
    const source = mkdir(path.join(scratch, "git-probe")), shadow = mkdir(path.join(scratch, "shadow"));
    expectRun("/usr/bin/git", [ "-c", "init.defaultBranch=main", "init", source ]);
    writeFile(path.join(shadow, "git"), "#!/bin/sh\nprintf 'shadowed\\n'\n", 0o700);
    withEnv({ PATH: shadow, GIT_DIR: path.join(scratch, "missing"), GIT_CONFIG_COUNT: "invalid" }, () => {
      assert.equal(gitOutput("git", [ "-C", source, "rev-parse", "--show-toplevel" ]).trim(), source);
    });
  });

  sdkTest("AdaptiveCpp reader binds result, plan, recipe, archive hashes, and OpenMP remapped/direct paths", ({ staticFixture }) => {
    const f = staticFixture("positive"), before = fs.readdirSync(f.root).sort(), admitted = f.admit();
    assertFields(admitted, { libraries: f.record.inputs.libraries, backend: "hip" });
    assert.equal(admitted.files[f.record.inputs.libraries[0]], f.record.libraries[f.record.inputs.libraries[0]]);
    assert.deepEqual(fs.readdirSync(f.root).sort(), before);

    const omp = openmpFixture(staticFixture("openmp")); omp.select("/openmp/libomp.a", [ "/openmp/libomp.a" ]);
    const admittedOmp = omp.admit();
    assert.ok(admittedOmp.libraries.at(-1) === omp.archive && admittedOmp.links.at(-1) === omp.archive);
    assertFields(admittedOmp, { openmp: omp.admitted });
    assert.ok(admittedOmp.pathBindings["/openmp/libomp.a"] === omp.archive && admittedOmp.files[omp.archive] === fileHash(omp.archive));

    const directOmp = openmpFixture(staticFixture("openmp-direct"));
    directOmp.select(directOmp.archive, [ directOmp.archive, `-Wl,--whole-archive,${directOmp.archive},--no-whole-archive` ]);
    const admittedDirect = directOmp.admit();
    assert.equal(admittedDirect.libraries.at(-1), directOmp.archive);
    assert.deepEqual(admittedDirect.links.slice(-2), [ directOmp.archive, `-Wl,--whole-archive,${directOmp.archive},--no-whole-archive` ]);
    assert.ok(admittedDirect.pathBindings["/openmp/libomp.a"] === undefined && admittedDirect.files[directOmp.archive] === directOmp.files[directOmp.archive]);
  });

  sdkTest("AdaptiveCpp OpenMP binding rejects second libraries, alternate link flags, ambient mounts, and stale provenance", ({ staticFixture }, t) => {
    for (const [ i, name ] of [ "libiomp5.a", "libgomp.a" ].entries()) {
      const f = staticFixture("openmp-second-" + i), omp = openmpFixture(f), alt = archive(path.join(f.root, "alternate-provider", name));
      f.record.inputs.libraries.push(omp.archive, alt); Object.assign(f.record.libraries, fileHashes([ omp.archive, alt ])); f.save();
      assert.throws(omp.admit, /must select exactly the admitted OpenMP SDK archive/, name);
    }
    const archiveFlags = [[ "libiomp5.a", "-liomp5" ], [ "libgomp.a", "-lgomp" ], [ "libomp.a", "-l:libomp.a" ]];
    for (const [ i, [ file, makeLinks ]] of [
      [ "libomp.a", (p) => [ p ] ], [ "libgomp.so.1", (p) => [ "-Wl," + p ] ], [ "libiomp5.so", (p) => [ p ] ],
      ...archiveFlags.map(([ f, flag ]) => [ f, (_, dir) => [ "-L", dir, flag ] ]),
      ...archiveFlags.map(([ f, flag ]) => [ f, () => [ "-Wl," + flag ] ]), [ "libomp.a", () => [ "-Wl,-l,omp" ] ],
    ].entries()) {
      const f = staticFixture("openmp-alt-link-" + i), omp = openmpFixture(f), dir = path.join(f.root, "alternate-provider");
      const provider = (file.endsWith(".a") ? archive : writeFile)(path.join(dir, file));
      f.record.fingerprints[provider] = fileHash(provider); omp.select("/openmp/libomp.a", makeLinks(provider, dir));
      assert.throws(omp.admit, /AdaptiveCpp link bypasses the admitted OpenMP archive/);
    }
    const amb = staticFixture("openmp-ambient"), ambOmp = openmpFixture(amb), ambient = path.join(amb.root, "ambient-libomp.a");
    fs.copyFileSync(ambOmp.archive, ambient); ambOmp.select();
    try {
      for (const method of [ "lstatSync", "statSync", "realpathSync" ]) {
        const original = fs[method];
        t.mock.method(fs, method, (file, ...args) => original(file === "/openmp/libomp.a" ? ambient : file, ...args));
      }
      assert.throws(ambOmp.admit, /Ambient OpenMP mount conflicts with the admitted SDK archive/);
    } finally { t.mock.restoreAll(); }

    const prov = staticFixture("openmp-prov"), provOmp = openmpFixture(prov); provOmp.select();
    assertThrowsEach(provOmp.admit, [
      () => ({ ...provOmp.admitted, receiptSha256: "0".repeat(64) }), () => ({ ...provOmp.admitted, archive: provOmp.archive + ".other" }),
      (root) => ({ ...provOmp.admitted, receipt: path.join(root, "other.json") }),
    ], /does not bind the admitted OpenMP SDK receipt and archive/);
    prov.record.inputs.libraries.pop(); delete prov.record.libraries["/openmp/libomp.a"]; prov.save();
    assert.throws(provOmp.admit, /must select exactly the admitted OpenMP SDK archive/);

    const dirNeg = staticFixture("openmp-direct-neg"), dirOmp = openmpFixture(dirNeg);
    dirOmp.select(dirOmp.archive, [], "0".repeat(64)); assert.throws(dirOmp.admit, /must select exactly the admitted OpenMP SDK archive/);
    const other = archive(path.join(dirNeg.root, "other/libomp.a"));
    dirNeg.record.libraries[dirOmp.archive] = fileHash(dirOmp.archive); dirOmp.select(other, [], fileHash(other));
    assert.throws(dirOmp.admit, /must select exactly the admitted OpenMP SDK archive/);
  });

  sdkTest("AdaptiveCpp reader validates CUDA symlinks, revision, fingerprints, resource generator, and COMGR bitcode path", ({ scratch, staticFixture }, t) => {
    const f = staticFixture("cuda-symlink", true), { cuda } = f;
    try {
      t.mock.method(require("../scripts/build-native-sycl-sdk"), "admitCudaLibraries", (libs) => assert.deepEqual(libs, cuda.libraries));
      const admitted = f.admit();
      assert.equal(admitted.backend, "cuda-hip"); assert.deepEqual(admitted.libraries.slice(1), cuda.libraries);
      const otherSdk = mkdir(path.join(f.root, "cuda-13.2")), otherLibs = mkdir(path.join(otherSdk, "targets/x86_64-linux/lib"));
      fs.copyFileSync(cuda.libraries[0], path.join(otherLibs, "libcudart_static.a"));
      fs.symlinkSync(otherSdk, path.join(f.root, "cuda-other"), "dir"); fs.symlinkSync(otherLibs, path.join(otherSdk, "lib64"), "dir");
      writeFile(f.cacheFile, fs.readFileSync(f.cacheFile, "utf8").replace(/^CUDA_cudart_static_LIBRARY:[^\r\n]+$/m,
        `CUDA_cudart_static_LIBRARY:FILEPATH=${path.join(f.root, "cuda-other/lib64/libcudart_static.a")}`));
      assert.throws(() => f.admit(), /Native SDK CUDA cache differs: CUDA_cudart_static_LIBRARY/);
    } finally { t.mock.restoreAll(); }

    const changed = staticFixture("cuda-changed", true);
    writeArchive(changed.cuda.libraries[0], "changed target bytes\n"); assert.throws(() => changed.admit(), /SDK input differs from its receipt/);

    const neg = staticFixture("negative"), lib = neg.record.inputs.libraries[0], libHash = fileHash(lib);
    neg.record.revision = "0".repeat(40); neg.save(); assert.throws(() => neg.admit(), /Invalid static AdaptiveCpp/);
    neg.record.revision = syclRevision; neg.record.libraries[lib] = "0".repeat(64); neg.save(); assert.throws(() => neg.admit(), /differs from its receipt/);
    const omp = openmpFixture(neg); neg.record.libraries[lib] = libHash; omp.select("/openmp/libomp.a", [], "0".repeat(64));
    assert.throws(omp.admit, /must select exactly the admitted OpenMP SDK archive/);

    const malformed = staticFixture("malformed-map");
    malformed.record.libraries[Object.keys(malformed.record.libraries)[0]] = "not-a-sha256"; malformed.save();
    assert.throws(() => malformed.admit(), /Invalid SDK input hash row/);

    const genFix = staticFixture("generator-checkout");
    const generator = writeFile(path.join(scratch, "original-checkout/scripts/native-resources.js"), fs.readFileSync(path.join(repo, "scripts/native-resources.js")));
    writeFile(genFix.cacheFile, fs.readFileSync(genFix.cacheFile, "utf8").replace(/^ACPP_RESOURCE_GENERATOR:[^\r\n]+$/m, `ACPP_RESOURCE_GENERATOR:FILEPATH=${generator}`));
    const originalReceipt = fs.readFileSync(genFix.receipt);
    assert.equal(genFix.admit().backend, "hip"); assert.deepEqual(fs.readFileSync(genFix.receipt), originalReceipt);
    fs.appendFileSync(generator, "\n// different generator\n"); assert.throws(() => genFix.admit(), /resource generator differs/);
    fs.unlinkSync(generator); fs.symlinkSync(path.join(repo, "scripts/native-resources.js"), generator); assert.throws(() => genFix.admit(), /canonical/);

    const devFix = staticFixture("device-path"), devRoot = devFix.comgr.roots.device, origCache = fs.readFileSync(devFix.cacheFile, "utf8");
    for (const wrong of [ devRoot, path.join(devRoot, "amdgcn/not-bitcode") ]) {
      writeFile(devFix.cacheFile, origCache.replace(/^ROCM_DEVICE_LIBS_PATH:[^\r\n]+$/m, `ROCM_DEVICE_LIBS_PATH:PATH=${wrong}`));
      assert.throws(() => devFix.admit(), /Native SDK CMake cache differs: ROCM_DEVICE_LIBS_PATH/);
    }
  });

  sdkTest("Hermes and ROCm host readers bind source snapshots, patch fingerprints, and reject hash collisions", ({ scratch }) => {
    const patch = path.join(repo, "runtime/hermes-host-rejections.patch");
    assert.throws(hermesFixture(path.join(scratch, "hermes-promise-mismatch"), patch).admit, /Hermes source tree differs/);

    const f = hermesFixture(path.join(scratch, "hermes-patch-checkout"), patch), record = readJson(f.receipt);
    const original = writeFile(path.join(scratch, "original-hermes/runtime/hermes-host-rejections.patch"), fs.readFileSync(patch));
    record.fingerprints[original] = record.fingerprints[patch]; delete record.fingerprints[patch]; writeJson(f.receipt, record);
    const before = fs.readFileSync(f.receipt);
    assert.throws(f.admit, /Hermes source tree differs/); assert.deepEqual(fs.readFileSync(f.receipt), before);
    fs.appendFileSync(original, "\nchanged patch\n"); record.fingerprints[original] = fileHash(original); writeJson(f.receipt, record);
    assert.throws(f.admit, /tool\/patch fingerprints are incomplete/);
    fs.writeFileSync(original, fs.readFileSync(patch)); record.fingerprints[original] = fileHash(original);
    const other = writeFile(path.join(scratch, "duplicate-hermes/hermes-host-rejections.patch"), fs.readFileSync(patch));
    const ninja = Object.keys(record.fingerprints).find((file) => path.basename(file) === "ninja");
    delete record.fingerprints[ninja]; record.fingerprints[other] = fileHash(other); writeJson(f.receipt, record);
    assert.throws(f.admit, /tool\/patch fingerprints are incomplete/);
    delete record.fingerprints[other]; record.fingerprints[ninja] = fileHash(ninja);
    fs.unlinkSync(original); fs.symlinkSync(patch, original); writeJson(f.receipt, record);
    assert.throws(f.admit, /Hermes patch must be an absolute canonical path|Hermes patch must be a canonical/);

    const badRoot = mkdir(path.join(scratch, "hermes-negative"));
    assert.throws(() => nativeHermesInputs(writeJson(path.join(badRoot, "result.json"), {
      version: 1, target: "linux", pins: { revision: "0".repeat(40), promiseSha256: hermesPins.promiseSha256 },
      buildOnly: true, publicationQualified: false, source: path.join(badRoot, "source"), build: path.join(badRoot, "build"),
    })), /Invalid static Hermes SDK receipt/);

    const rocm = rocmFixture(path.join(scratch, "rocm-positive")), rocmDir = path.dirname(rocm.receipt), rocmBefore = fs.readdirSync(rocmDir).sort();
    const admittedRocm = rocm.admit();
    assert.ok(admittedRocm.prefix === path.join(rocmDir, "sdk") && admittedRocm.libraries.length === 4 && admittedRocm.files[path.join(admittedRocm.prefix, "lib/libnuma.a")]);
    assert.deepEqual(fs.readdirSync(rocmDir).sort(), rocmBefore);
    const negRocm = rocmFixture(path.join(scratch, "rocm-negative"));
    negRocm.record.dependencies[Object.keys(negRocm.record.sdkInputs)[0]] = "0".repeat(64); writeJson(negRocm.receipt, negRocm.record);
    assert.throws(() => negRocm.admit(), /Conflicting SDK hashes/);
  });

  sdkTest("NVRTC reader and CLI enforce proof outputs, vendor provenance, symlink bounds, and pre-compile admission", ({ scratch }, t) => {
    const f = nvrtcFixture(path.join(scratch, "nvrtc-positive")), before = fs.readdirSync(f.output).sort(), admitted = f.admit();
    assert.deepEqual(admitted.archives, f.archives); assert.equal(Object.keys(admitted.files).length, 3);
    assert.throws(f.admitVendor, /require NVRTC vendor provenance/);
    assert.deepEqual(fs.readdirSync(f.output).sort(), before);

    const first = f.record.archives[0], origHash = first.sha256;
    first.sha256 = "0".repeat(64); writeJson(f.receipt, f.record); assert.throws(f.admit, /NVRTC archive differs/);
    first.sha256 = origHash; writeJson(f.receipt, f.record);
    writeFile(path.join(f.output, "actual/unrecorded.ptx")); assert.throws(f.admit, /output membership differs: actual/);

    const vf = nvrtcFixture(path.join(scratch, "nvrtc-vendor")), vendor = nvrtcVendorFixture(vf);
    vf.record["vendor"] = { receiptSha256: vendor.inputs.receiptSha256 }; writeJson(vf.receipt, vf.record);
    let currentInputs = vendor.inputs, calls = 0;
    t.mock.method(require("../scripts/prepare-native-nvrtc-sdk"), "nvrtcSdkInputs", (platform, root) => {
      assert.ok(platform === "linux" && root === vf.sdk); calls++;
      for (const [ file, sha ] of Object.entries(currentInputs.files)) {
        if (fileHash(file) !== sha) { throw new Error("mock admission reports changed SDK input: " + file); }
      }
      return currentInputs;
    });
    const vendorAdmitted = vf.admitVendor();
    assert.ok(calls === 1 && Object.keys(vendor.recipe).length === 4);
    assert.deepEqual(vendorAdmitted.archives, vf.archives);
    assertFields(vendorAdmitted.files, vendor.inputs.files);
    assertFields(vendor.inputs.files, fileHashes(Object.keys(vendor.recipe).map((rel) => path.join(repo, rel))));
    const license = vendor.sdkOutputs.find((file) => file.endsWith("/licenses/nvrtc/LICENSE")), origLicense = fs.readFileSync(license);
    try { fs.appendFileSync(license, "changed\n"); assert.throws(vf.admitVendor, /mock admission reports changed SDK input/); } finally { fs.writeFileSync(license, origLicense); }
    currentInputs = { ...vendor.inputs, receiptSha256: "0".repeat(64) }; assert.throws(vf.admitVendor, /NVRTC vendor SDK receipt differs from compiler proof/);
    currentInputs = vendor.inputs; editJson(vf.receipt, (rec) => { rec.vendor = { receiptSha256: "0".repeat(64) }; });
    assert.throws(vf.admitVendor, /NVRTC vendor SDK receipt differs from compiler proof/);

    const esc = nvrtcFixture(path.join(scratch, "nvrtc-escape"));
    fs.unlinkSync(esc.archives[0]); fs.symlinkSync(archive(path.join(scratch, "outside-sdk.a")), esc.archives[0]);
    assert.throws(esc.admit, /escapes its selected input root/);

    const swap = nvrtcFixture(path.join(scratch, "nvrtc-path-swap"));
    fs.unlinkSync(swap.archives[0]); fs.symlinkSync(writeArchive(path.join(swap.sdk, "lib64/replacement.a"), "different archive bytes\n"), swap.archives[0]);
    assert.throws(swap.admit, /NVRTC archive differs/);

    const cliRoot = mkdir(path.join(scratch, "nvrtc-cli")), sdk = mkdir(path.join(cliRoot, "sdk")), evidence = mkdir(path.join(cliRoot, "evidence")), invoked = path.join(cliRoot, "compiler-invoked");
    writeFile(path.join(sdk, "sdk.json"), "{}\n", 0o444); fs.chmodSync(sdk, 0o555);
    const compiler = writeFile(path.join(cliRoot, "compiler"), `#!/bin/sh\nprintf invoked > ${JSON.stringify(invoked)}\nexit 77\n`, 0o755);
    let result;
    try {
      result = expectRun(process.execPath, [ path.join(repo, "scripts/probe-static-nvrtc.js"), sdk, evidence ],
        { status: 1, stderr: /ENOENT|NVRTC SDK receipt/, timeout: 10000, maxBuffer: 65536, env: { ...process.env, CXX: compiler }});
    } finally { fs.chmodSync(sdk, 0o700); fs.chmodSync(path.join(sdk, "sdk.json"), 0o600); }
    assert.doesNotMatch(result.stderr, /Cannot read properties of undefined/);
    assert.ok(!fs.existsSync(invoked) && fs.readdirSync(evidence).length === 0);
  });
});
