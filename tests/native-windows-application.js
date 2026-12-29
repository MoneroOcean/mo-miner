"use strict";

const { test, assert, fs, path, repo, assertRows, assertThrowsEach, editJson, mkdir, readJson, tempDir,
  writeArchive, writeFile, writeJson, withSymlinkSwap, assertProperties, fileHashes, fixtureTests,
  testRejections } = require("./common/host-test");
const { nativeSourceInputs, fileHash, scriptIdentity, sourceInputs } = require("../scripts/build-source-inputs");
const { nativeApplicationGpu } = require("../scripts/build-native-application");
const { validateWindowsApplication, windowsApplicationInputs, verifyWindowsApplicationFiles,
  windowsResponseFile } = require("../scripts/native-windows-application");
const nativeCudaImages = require("../scripts/native-cuda-images");
const hostComponentReader = require("../scripts/native-windows-host-component");
const { windowsAcppStaticHostPlan, verifyAcppCache, auditAcppCompileCommands, buildWindowsAcppStaticHost,
  verifyIntelCompilerIdentity, verifyWindowsRocmResources, nativeRuntimeInputs, cleanEnvironment, targets,
  artifacts, forbiddenOutputs, admitSource,
  archiveObjectInputs } = require("../scripts/build-native-windows-acpp-sdk");
const { commandSwitches } = require("../scripts/build-native-windows-llvm-sdk");
const { windowsIntelRuleOverride, dependencyHashes } = require("../scripts/build-native-windows-controller");
const { windowsLlvmDescriptor, windowsSdkIncludeRoots, writeWindowsDeviceResourcesFixture,
  assertNativeRuntimeRootGuards } = require("./common/local-native-windows");
const { revision: comgrRevision } = require("../scripts/build-native-windows-comgr-sdk");
const { sourceFiles, recipeFiles, windowsHiprtcPlan, verifyComgrHeader,
  verifyIntelCompilerIdentity: verifyIntelCompilerIdentity_1, verifyLlvmToolIdentity,
  auditHiprtcSymbolClosure } = require("../scripts/build-native-windows-hiprtc-sdk");

const { exportWindowsHostComponent, windowsHostComponentInputs, windowsHostComponentLlvmLayout, copyRuntimeInput,
  matchWindowsHostComponent } = hostComponentReader;
const nvrtcProducer = require("../scripts/prepare-native-nvrtc-sdk");
const { coffObject: object, fixture: componentFixture, vendorNvrtcFixture, gpuHandoff,
  windowsHostComponentFixture } = require("./common/local-native-windows");
const { sourceFiles: hiprtcSourceFiles } = require("../scripts/build-native-windows-hiprtc-sdk");

const states = { cpu: {}, gpu: {}};
const factories = nativeApplicationGpu(fs.readFileSync(path.join(repo, "runtime/gpu-dispatch.cpp"), "utf8"),
  { defaultCompiler: "oneapi", flags: [], links: []}).factories;
const isolationChecks = {
  nonDirectivePayloadsPreserved: true, nonDirectiveMetadataPreserved: true, comdatSelectionPreserved: true,
  associativeXdataPreserved: true, linkerDirectiveReferencesPreserved: true, externalUndefinedImportsPreserved: true,
  privateUndefinedReferencesRenamed: true, oldCollisionDefinitions: 0, oldCollisionReferences: 0,
};

function fixture(t, options = {}) {
  const root = tempDir(t, "mom-windows-application-"), at = (n, d = "!<arch>\n") => writeFile(path.join(root, n), d);
  const core = at("cpu-core.lib"), cudaImages = options.embeddedCudaImages ? at("cuda-images.inc", "synthetic CUDA images\n") : undefined;
  if (cudaImages) { at("cuda-images.inc.json", "synthetic CUDA image receipt\n"); }
  writeJson(path.join(root, "inputs.json"), {
    target: "win32", gpu: true, portable: true, objectSha256: fileHash(core), sourceState: states.cpu,
    archive: { stubs: false, sha256: fileHash(core), coffTableCount: 1, machineCount: 1, x64MachineCount: 1 },
  });
  const gpuReceipts = factories.map((factory, index) => {
    const profile = factory.slice("mom_native_gpu_".length).replaceAll("_", "-"), bytes = object();
    const payload = profile.startsWith("acpp-")
      ? Buffer.concat([ bytes, Buffer.from(`object-id=${index + 1}\ngenerator=hipSYCL SSCP\nstart=0\nsize=4\n__acpp_hcf_binary_appendix`, "latin1"), Buffer.from([ 0x42, 0x43, 0xc0, 0xde ]) ])
      : bytes;
    payload.writeUInt32LE(payload.length - 60, 36);
    const selected = at(index + ".obj", payload), objects = [{ path: selected, sha256: fileHash(selected) }];
    const isolation = writeJson(path.join(root, index + "-isolation.json"), {
      prefix: "mom_" + profile.replaceAll("-", "_") + "_gpu_", entryPoints: [ factory ], outputs: objects, checks: { ...isolationChecks },
    });
    const configFile = at(index + "-sdk.json", "{}"), isCuda = cudaImages && [ "dpcpp", "acpp-cuda" ].includes(profile);
    const sdkInputs = { [configFile]: fileHash(configFile), ...(isCuda ? { [cudaImages]: fileHash(cudaImages), [cudaImages + ".json"]: fileHash(cudaImages + ".json") } : {}) };
    const compiled = isCuda ? [ "sycl/cn-gpu/cn-gpu.cpp", "sycl/pearlhash/pearlhash.cpp" ].map(file => ({ file, flags: [ "-DMOM_EMBEDDED_CUDA_IMAGES" ]})) : undefined;
    return writeJson(path.join(root, index + "-result.json"), {
      version: 1, factory, profile, sourceState: states.gpu, isolation, objects, sdkInputs, compiled, configFile, configSha256: fileHash(configFile),
    });
  });
  const app = {
    core, gpuReceipts, defaultCompiler: "oneapi", tools: { llvmObjcopy: at("objcopy", "tool"), llvmAr: at("ar", "tool") },
    sdk: {
      libraries: [ at("runtime.lib") ], wholeArchives: [ at("constructors.lib") ], objects: [ at("sdk.obj", object()) ],
      includeRoots: [ root ], nvmlHeader: at("nvml.h", "header"), hipDriverLibrary: at("amdhip64.lib"),
      ...(cudaImages ? { cudaImages } : {}),
    },
  };
  return { root, app, edit: (target, change) => editJson(target, change), cudaImages };
}

function compactGpuHandoffs(f) {
  const states = new Map(), pins = [];
  f.app.gpuReceipts = f.app.gpuReceipts.map(receipt => {
    const graph = readJson(receipt), profile = graph.profile;
    const root = path.join(f.root, `mom-native-windows-gpu-${profile}-ci-123456789-1`), output = path.join(root, "output");
    const isolated = mkdir(path.join(output, "isolated")), configFile = writeJson(path.join(root, "config.json"), { profile });
    const objects = graph.objects.map((row, idx) => {
      const objectFile = path.join(isolated, `object-${String(idx).padStart(4, "0")}.obj`);
      fs.copyFileSync(row.path, objectFile);
      return { path: objectFile, bytes: fs.statSync(objectFile).size, sha256: fileHash(objectFile) };
    });
    delete graph.sdkInputs[graph.configFile];
    graph.sdkInputs = { "/historical/sdk/z-tool.exe": "a".repeat(64), [configFile]: fileHash(configFile), ...graph.sdkInputs, "/historical/sdk/a-header.h": "b".repeat(64) };
    const isolation = writeJson(path.join(isolated, "result.json"), { ...readJson(graph.isolation), outputs: objects });
    Object.assign(graph, { configFile, configSha256: fileHash(configFile), isolation, objects });
    const state = gpuHandoff(root, graph);
    pins.push(state.pin);
    states.set(profile, state);
    return state.graphFile;
  });
  f.app.gpuHandoffs = pins;
  return { states, resign: (profile, syncSdkMap = true) => states.get(profile).resign(syncSdkMap) };
}

const receiptFor = (receipts, profile) => receipts.find(selected => readJson(selected).profile === profile);

test.describe("Complete Windows native application admission", () => {
  test.before(() => { states.cpu = nativeSourceInputs(repo, "cpu"); states.gpu = nativeSourceInputs(repo, "gpu"); });

  test("admits the maintained factory set, distinguishes archive selection mode, and rejects HCF collisions", t => {
    const f = fixture(t), result = windowsApplicationInputs(f.app, repo);
    assert.deepEqual(new Set(result.graphs.map(r => r.factory)), new Set(factories));
    assert.equal(result.objects.length, factories.length);
    assert.equal(result.core, f.app.core);
    assert.equal(result.definitions.length, factories.length + 1);
    verifyWindowsApplicationFiles(result.files);

    const extra = path.join(f.root, "ordinary-extra.lib");
    fs.copyFileSync(f.app.sdk.libraries[0], extra);
    f.app.sdk.libraries.unshift(extra);
    const before = windowsApplicationInputs(f.app, repo).jitCacheTag;
    f.app.sdk.wholeArchives.unshift(f.app.sdk.libraries.pop());
    assert.notEqual(windowsApplicationInputs(f.app, repo).jitCacheTag, before);

    const acppReceipts = f.app.gpuReceipts.filter(file => readJson(file).profile.startsWith("acpp-"));
    assert.equal(acppReceipts.length, 2);
    const first = readJson(acppReceipts[0]), second = readJson(acppReceipts[1]);
    fs.copyFileSync(first.objects[0].path, second.objects[0].path);
    second.objects[0].sha256 = fileHash(second.objects[0].path);
    f.edit(second.isolation, v => { v.outputs = second.objects; });
    writeJson(acppReceipts[1], second);
    assert.throws(() => windowsApplicationInputs(f.app, repo), /Duplicate HCF object ID/);
  });

  test("binds DPC++, host, and vendor NVRTC components and rejects mid-admission or schema drift", t => {
    const f = fixture(t), component = componentFixture(t), installed = component.produce();
    f.app.sdk.dpcppComponent = component.output;
    const dpcppResult = windowsApplicationInputs(f.app, repo);
    for (const [ file, hash ] of Object.entries(installed.files)) { assert.equal(dpcppResult.files[file], hash); }
    verifyWindowsApplicationFiles(dpcppResult.files);
    assert.throws(() => windowsApplicationInputs({ ...f.app, sdk: { ...f.app.sdk, hipDriverLibrary: installed.link.libraries[0] }}, repo),
      /Duplicate Windows application SDK archive/);
    component.edit(r => { r.producer.sha256 = "2".repeat(64); });
    assert.throws(() => verifyWindowsApplicationFiles(dpcppResult.files), /input changed/);

    const race = fixture(t), raceComp = componentFixture(t), raceInstalled = raceComp.produce(), open = fs.openSync;
    race.app.sdk.dpcppComponent = raceComp.output;
    let mutated = false;
    t.mock.method(fs, "openSync", (...args) => {
      if (!mutated && args[0] === path.join(race.root, "inputs.json")) { mutated = true; fs.appendFileSync(raceInstalled.link.libraries[0], "changed"); }
      return Reflect.apply(open, fs, args);
    });
    assert.throws(() => windowsApplicationInputs(race.app, repo), /component hash differs/);
    assert.equal(mutated, true);
    t.mock.restoreAll();

    const hostF = fixture(t), hostRoot = path.join(hostF.root, "host-component");
    const hostLib = writeArchive(path.join(hostRoot, "lib/acpp.lib")), hostManifest = writeFile(path.join(hostRoot, "component.json"), "host component receipt\n");
    const hostFiles = { [hostManifest]: fileHash(hostManifest), [hostLib]: fileHash(hostLib) };
    t.mock.method(hostComponentReader, "windowsHostComponentInputs", root => {
      assert.equal(root, hostRoot);
      return { link: { libraries: [ hostLib ]}, files: hostFiles, provenance: {}, runtimeInputs: { amdhip64: hostF.app.sdk.hipDriverLibrary, cudartStatic: hostLib }};
    });
    hostF.app.sdk.hostComponent = hostRoot;
    const hostResult = windowsApplicationInputs(hostF.app, repo);
    assert.equal(hostResult.files[hostManifest], hostFiles[hostManifest]);
    assert.equal(hostResult.files[hostLib], hostFiles[hostLib]);
    verifyWindowsApplicationFiles(hostResult.files);
    fs.appendFileSync(hostLib, "changed");
    assert.throws(() => verifyWindowsApplicationFiles(hostResult.files), /input changed/);
    writeArchive(hostLib);
    fs.appendFileSync(hostManifest, "changed");
    assert.throws(() => verifyWindowsApplicationFiles(hostResult.files), /input changed/);

    if (process.platform === "linux") {
      const nvrtcF = fixture(t), vendor = vendorNvrtcFixture(nvrtcF.root);
      t.mock.method(nvrtcProducer, "nvrtcSdkInputs", (platform, root) => {
        assert.equal(platform, "windows"); assert.equal(root, vendor.root);
        return { receipt: vendor.receipt, receiptFile: vendor.receiptFile, receiptSha256: vendor.receiptSha256, files: vendor.files };
      });
      nvrtcF.app.sdk.nvrtcSdk = vendor.root;
      nvrtcF.app.sdk.libraries.push(...vendor.libraries);
      const nvrtcResult = windowsApplicationInputs(nvrtcF.app, repo);
      for (const [ file, hash ] of Object.entries(vendor.files)) { assert.equal(nvrtcResult.files[file], hash); }
      verifyWindowsApplicationFiles(nvrtcResult.files);
      for (const file of Object.keys(vendor.files).filter(p => p.startsWith(nvrtcF.root + path.sep))) {
        const saved = fs.readFileSync(file);
        fs.appendFileSync(file, "changed");
        assert.throws(() => verifyWindowsApplicationFiles(nvrtcResult.files), /input changed/);
        fs.writeFileSync(file, saved);
      }
    }

    assertRows([ "dpcppComponent", "hostComponent", "nvrtcSdk" ], (key) =>
      assertThrowsEach(val => validateWindowsApplication({ ...hostF.app, sdk: { ...hostF.app.sdk, [key]: val }}, repo),
        [ undefined, null, "relative", 1 ], /Invalid Windows application SDK/));
    assert.throws(() => validateWindowsApplication({ ...hostF.app, sdk: { ...hostF.app.sdk, hostComponent: "/valid/host-component", unrecognized: true }}, repo),
      /Invalid Windows application SDK/);
  });

  test("binds embedded CUDA image cohorts and excludes static NVRTC dependencies", t => {
    t.mock.method(nativeCudaImages, "cudaImageInputs", (file, selectedRoot) => {
      assert.equal(selectedRoot, repo);
      return { files: { [file]: fileHash(file), [file + ".json"]: fileHash(file + ".json") }, manifest: {}};
    });
    const f = fixture(t, { embeddedCudaImages: true }), result = windowsApplicationInputs(f.app, repo);
    assert.equal(result.files[f.cudaImages], fileHash(f.cudaImages));
    assert.equal(result.files[f.cudaImages + ".json"], fileHash(f.cudaImages + ".json"));
    for (const profile of [ "dpcpp", "acpp-cuda" ]) {
      const graph = readJson(receiptFor(f.app.gpuReceipts, profile));
      assert.equal(graph.sdkInputs[f.cudaImages], fileHash(f.cudaImages));
      assert.equal(graph.sdkInputs[f.cudaImages + ".json"], fileHash(f.cudaImages + ".json"));
      assertRows([ "sycl/cn-gpu/cn-gpu.cpp", "sycl/pearlhash/pearlhash.cpp" ], (source) =>
        assert.ok(graph.compiled.find(r => r.file === source)?.flags.includes("-DMOM_EMBEDDED_CUDA_IMAGES")));
    }
    verifyWindowsApplicationFiles(result.files);

    assert.throws(() => validateWindowsApplication({ ...f.app, sdk: { ...f.app.sdk, nvrtcSdk: "/vendor/nvrtc-sdk" }}, repo), /Invalid Windows application SDK/);
    const { cudaImages: _omitted, ...sdkWithoutImages } = f.app.sdk;
    assert.throws(() => windowsApplicationInputs({ ...f.app, sdk: sdkWithoutImages }, repo), /require the matching sdk.cudaImages cohort/);
    const staticLib = writeArchive(path.join(f.root, "nvrtc_static.lib"));
    assert.throws(() => windowsApplicationInputs({ ...f.app, sdk: { ...f.app.sdk, libraries: [ ...f.app.sdk.libraries, staticLib ]}}, repo), /static NVRTC libraries/);

    const nvrtcHeader = writeFile(path.join(f.root, "nvrtc.h"), "hdr\n");
    for (const [ profile, mutate, pattern ] of [
      [ "acpp-cuda", g => { delete g.sdkInputs[f.cudaImages + ".json"]; }, /did not consume the selected image cohort/ ],
      [ "dpcpp", g => { g.sdkInputs[f.cudaImages] = "0".repeat(64); }, /component hash differs/ ],
      [ "dpcpp", g => { g.compiled.find(r => r.file === "sycl/pearlhash/pearlhash.cpp").flags = [ "-DMOM_STATIC_NVRTC" ]; }, /image-only route/ ],
      [ "acpp-cuda", g => { g.sdkInputs[nvrtcHeader] = fileHash(nvrtcHeader); }, /static NVRTC dependency/ ],
    ]) {
      const target = receiptFor(f.app.gpuReceipts, profile), saved = fs.readFileSync(target);
      f.edit(target, mutate);
      assert.throws(() => windowsApplicationInputs(f.app, repo), pattern);
      fs.writeFileSync(target, saved);
    }
  });

  test("pins compact GPU handoffs without reopening historical SDK files and rejects drift", t => {
    const f = fixture(t), cohort = compactGpuHandoffs(f), result = windowsApplicationInputs(f.app, repo);
    assert.equal(result.graphs.length, factories.length);
    assert.equal(result.objects.length, factories.length);
    for (const { graphFile, handoffFile, objects } of cohort.states.values()) {
      assert.equal(result.files[graphFile], fileHash(graphFile));
      assert.equal(result.files[handoffFile], fileHash(handoffFile));
      for (const row of objects) { assert.equal(result.files[row.path], row.sha256); }
    }
    assert.equal(Object.keys(result.files).some(file => file.startsWith("/historical/sdk/")), false);
    verifyWindowsApplicationFiles(result.files);

    const repeated = structuredClone(f.app);
    repeated.gpuHandoffs[1].profile = repeated.gpuHandoffs[0].profile;
    assert.throws(() => validateWindowsApplication(repeated, repo), /every maintained profile/);

    const s = cohort.states.get("oneapi"), savedGraph = structuredClone(s.graph), savedCfg = fs.readFileSync(s.configFile), savedObj = fs.readFileSync(s.objects[0].path);
    s.graph.sourceState = { files: {}, graph: {}};
    cohort.resign("oneapi");
    assert.throws(() => windowsApplicationInputs(f.app, repo), /GPU source inputs are stale/);

    s.graph = structuredClone(savedGraph);
    s.graph.sdkInputs["/historical/sdk/z-tool.exe"] = "c".repeat(64);
    cohort.resign("oneapi", false);
    assert.throws(() => windowsApplicationInputs(f.app, repo), /SDK map/);

    s.graph = savedGraph;
    cohort.resign("oneapi");
    fs.appendFileSync(s.configFile, " ");
    assert.throws(() => windowsApplicationInputs(f.app, repo), /configuration|payload differs/);
    fs.writeFileSync(s.configFile, savedCfg);

    fs.appendFileSync(s.objects[0].path, "changed");
    assert.throws(() => windowsApplicationInputs(f.app, repo), /payload differs/);
    fs.writeFileSync(s.objects[0].path, savedObj);
  });

  test("rejects incomplete profiles, stale/non-portable Core, tampered GPU/isolation/SDK inputs, and unsafe response tokens", t => {
    const f = fixture(t), admitted = windowsApplicationInputs(f.app, repo);
    assert.throws(() => windowsApplicationInputs({ ...f.app, gpuReceipts: f.app.gpuReceipts.slice(0, -1) }, repo), /every maintained GPU/);
    assert.throws(() => windowsApplicationInputs({ ...f.app, gpuReceipts: [ f.app.gpuReceipts[0], f.app.gpuReceipts[0], ...f.app.gpuReceipts.slice(2) ]}, repo), /GPU receipts/);
    assert.throws(() => validateWindowsApplication({ ...f.app, sdk: { ...f.app.sdk, libraries: [ path.join(f.root, "runtime.dll") ]}}, repo), /static archives/);
    assert.throws(() => validateWindowsApplication({ ...f.app, sdk: { ...f.app.sdk, libraries: [ ...f.app.sdk.wholeArchives ]}}, repo), /Duplicate.*SDK archive/);

    const coreFile = path.join(f.root, "inputs.json"), coreSaved = fs.readFileSync(coreFile);
    assertThrowsEach(mutate => { fs.writeFileSync(coreFile, coreSaved); f.edit(coreFile, mutate); return windowsApplicationInputs(f.app, repo); }, [
      [ v => { v.sourceState = { files: {}, graph: {}}; }, /Core source inputs are stale/ ],
      [ v => { v.portable = false; }, /complete portable x64 Core/ ],
      [ v => { v.archive.stubs = true; }, /complete portable x64 Core/ ],
      [ v => { v.archive.x64MachineCount = 0; }, /complete portable x64 Core/ ],
    ]);
    fs.writeFileSync(coreFile, coreSaved);

    const receipt0 = f.app.gpuReceipts[0], receiptSaved = fs.readFileSync(receipt0), graph = readJson(receipt0);
    f.edit(receipt0, v => { v.sourceState = { files: {}, graph: {}}; });
    assert.throws(() => windowsApplicationInputs(f.app, repo), /GPU source inputs are stale/);
    fs.writeFileSync(receipt0, receiptSaved);

    for (const target of [ graph.objects[0].path, graph.configFile ]) {
      const saved = fs.readFileSync(target);
      fs.appendFileSync(target, " ");
      assert.throws(() => windowsApplicationInputs(f.app, repo), /component hash differs/);
      fs.writeFileSync(target, saved);
    }

    const isoSaved = fs.readFileSync(graph.isolation);
    assertThrowsEach(mutate => { fs.writeFileSync(graph.isolation, isoSaved); f.edit(graph.isolation, mutate); return windowsApplicationInputs(f.app, repo); }, [
      ...[ "comdatSelectionPreserved", "associativeXdataPreserved", "privateUndefinedReferencesRenamed" ].map(k => v => { v.checks[k] = false; }),
      v => { v.entryPoints = [ "mom_native_gpu_unknown" ]; },
    ], /isolation receipt differs/);
    fs.writeFileSync(graph.isolation, isoSaved);

    assert.throws(() => windowsApplicationInputs({ ...f.app, sdk: { ...f.app.sdk, objects: [ graph.objects[0].path ]}}, repo), /Duplicate Windows application\/SDK object/);
    const sdkObjSaved = fs.readFileSync(f.app.sdk.objects[0]);
    fs.writeFileSync(f.app.sdk.objects[0], "not a COFF object");
    assert.throws(() => windowsApplicationInputs(f.app, repo), /COFF payload/);
    fs.writeFileSync(f.app.sdk.objects[0], sdkObjSaved);

    fs.appendFileSync(receipt0, " ");
    assert.throws(() => verifyWindowsApplicationFiles(admitted.files), /input changed/);

    assert.equal(windowsResponseFile([ "C:\\SDK path\\lib.lib", "C:\\SDK path\\", 'quote"value', "%USERPROFILE%&$(no-shell)" ]),
      '"C:\\SDK path\\lib.lib"\r\n"C:\\SDK path\\\\"\r\n"quote\\"value"\r\n"%USERPROFILE%&$(no-shell)"\r\n');
    assertThrowsEach(val => windowsResponseFile([ val ]), [ "bad\n/injected", "bad\rline", "bad\0byte", "x".repeat(16385) ], /response tokens/);
  });
});

const hiprtcArchiveMembers = [ ...hiprtcSourceFiles.map(file => path.basename(file, ".cpp") + ".obj"), "hipRTC_header.obj" ];

function fixture_1(t) {
  const base = fs.realpathSync(tempDir(t, "mom-windows-host-component-")), root = path.join(base, "component");
  const manifest = windowsHostComponentFixture(root), manifestFile = path.join(root, "component.json");
  return { base, root, manifest, manifestFile, edit: change => editJson(manifestFile, change, true) };
}

function originalProducer(f) {
  const sourceRoot = fs.mkdirSync(path.join(f.base, "source"), { recursive: true }) || path.join(f.base, "source");
  const copy = (relative, name) => {
    const file = path.join(sourceRoot, name);
    fs.copyFileSync(path.join(f.root, relative), file);
    return { file, sha256: fileHash(file), bytes: fs.statSync(file).size };
  };
  const sources = Object.fromEntries(Object.entries(f.manifest.link).map(([ group, rows ]) => [
    group, rows.map(rel => copy(rel, path.basename(rel).replace(/^\d{3}-/, ""))),
  ]));
  const runtimeInputs = Object.fromEntries(Object.entries(f.manifest.runtimeInputs).map(([ name, row ]) => [
    name, copy(row.path, path.basename(row.path)),
  ]));
  const files = Object.fromEntries([ ...Object.values(sources).flat(), ...Object.values(runtimeInputs) ].map(r => [ r.file, r.sha256 ]));
  return { sources, provenance: f.manifest.provenance, acpp: { runtimeInputs }, files };
}

test.describe("Relocatable Windows host SDK component", () => {
  test("warm matching joins original producer order and hashes, and rejects drift", t => {
    const f = fixture_1(t), original = originalProducer(f), before = fs.readFileSync(f.manifestFile);
    assert.equal(matchWindowsHostComponent(f.root, original).link.libraries.length, 176);
    assert.deepEqual(fs.readFileSync(f.manifestFile), before);
    f.edit(v => { v.link.acpp.reverse(); });
    assert.throws(() => matchWindowsHostComponent(f.root, original), /archive order/);

    const drifted = fixture_1(t), driftedOriginal = originalProducer(drifted);
    fs.appendFileSync(driftedOriginal.sources.acpp[0].file, "changed");
    assert.throws(() => matchWindowsHostComponent(drifted.root, driftedOriginal), /original producer.*changed/);

    const repinned = fixture_1(t), repinnedOriginal = originalProducer(repinned);
    const relative = repinned.manifest.link.acpp[0], file = path.join(repinned.root, relative);
    fs.appendFileSync(file, "changed");
    repinned.edit(v => { v.files[relative] = { sha256: fileHash(file), bytes: fs.statSync(file).size }; });
    assert.throws(() => matchWindowsHostComponent(repinned.root, repinnedOriginal), /payload differs/);
  });

  test("admits reviewed archives and runtime inputs as relative-component paths only", t => {
    const f = fixture_1(t), selected = windowsHostComponentInputs(f.root), libs = selected.link.libraries;
    assert.equal(libs.length, 176);
    assert.deepEqual(libs.slice(0, 2).map(file => path.basename(file)), [ "000-acpp-000.lib", "001-acpp-001.lib" ]);
    for (const [ index, expected ] of [[ 9, "000-hiprtc-host-intel.lib" ], [ 10, "000-amd_comgr.lib" ], [ 11, "000-llvm-000.lib" ], [ 175, "cudart_static.lib" ]]) {
      assert.equal(path.basename(libs[index]), expected);
    }
    assert.deepEqual(selected.provenance.hiprtc.archiveMembers, hiprtcArchiveMembers);

    const { cudartStatic: cudart, amdhip64 } = selected.runtimeInputs;
    assert.equal(path.basename(cudart), "cudart_static.lib");
    assert.equal(path.basename(amdhip64), "amdhip64.lib");
    assert.equal(libs.filter(file => file === cudart).length, 1);
    assert.ok(!libs.includes(amdhip64));
    assert.ok([ ...libs, ...Object.values(selected.runtimeInputs) ].every(file => file.startsWith(f.root + path.sep)));
    assert.equal(Object.keys(selected.files).length, 178);
    assert.equal(selected.files[f.manifestFile], fileHash(f.manifestFile));
    assert.equal(selected.provenance.llvm.generationId, f.manifest.provenance.llvm.generationId);
  });

  test("rejects manifest provenance, membership, proof, pin, and runtime schema violations", t => {
    const f = fixture_1(t), initial = fs.readFileSync(f.manifestFile);
    assertThrowsEach(mutate => {
      fs.writeFileSync(f.manifestFile, initial);
      f.edit(mutate);
      return windowsHostComponentInputs(f.root);
    }, [
      [ v => { v.provenance.acpp.llvmGenerationId = "223e4567-e89b-42d3-a456-426614174000"; }, /provenance/ ],
      [ v => { v.provenance.hiprtc.comgrReceiptSha256 = "3".repeat(64); }, /provenance/ ],
      [ v => { v.provenance.hiprtc.resourceReceiptSha256 = "4".repeat(64); }, /provenance/ ],
      [ v => { v.provenance.llvm.generationId = "not-a-generation"; }, /provenance/ ],
      [ v => { v.link.llvm.pop(); }, /archive group/ ],
      [ v => { v.link.hiprtc.pop(); }, /archive group/ ],
      [ v => { v.link.hiprtc[0] = "lib/hiprtc/000-other.lib"; }, /HIPRTC component archive/ ],
      [ v => { v.link.comgr[0] = v.link.llvm[0]; }, /archive path/ ],
      [ v => { v.link.acpp[1] = v.link.acpp[0]; }, /duplicate/ ],
      [ v => { v.link.llvm[0] = "lib/llvm/../../escape.lib"; }, /Invalid Windows host component|archive path/ ],
      [ v => { v.link.llvm[0] = "/outside.lib"; }, /Invalid Windows host component|archive path/ ],
      [ v => { v.link.llvm[0] = "lib/llvm/payload.dll"; }, /Invalid Windows host component|archive path/ ],
      [ v => { v.files[v.link.acpp[0]].sha256 = "z".repeat(64); }, /proof/ ],
      [ v => { v.files[v.link.acpp[0]].bytes = 0; }, /proof/ ],
      [ v => { v.files[v.link.acpp[0]].bytes = 256 * 1024 * 1024 + 1; }, /proof/ ],
      [ v => { v.executed = true; }, /receipt/ ],
      [ v => { v.publicationQualified = true; }, /receipt/ ],
      [ v => { v.pins.comgr.sourceRevision = "0".repeat(40); }, /receipt/ ],
      [ v => { v.version = 2; v.pins.version = 2; }, /receipt/ ],
      [ v => { delete v.link.hiprtc; }, /receipt/ ],
      [ v => { delete v.runtimeInputs; }, /receipt/ ],
      [ v => { delete v.runtimeInputs.amdhip64; }, /receipt/ ],
      [ v => { v.runtimeInputs.amdhip64 = { path: "runtime/extra.lib", bytes: 8, sha256: "a".repeat(64) }; }, /proof/ ],
      [ v => { v.runtimeInputs.amdhip64 = { ...v.runtimeInputs.cudartStatic }; }, /proof/ ],
      [ v => { v.runtimeInputs.extra = { ...v.runtimeInputs.cudartStatic }; }, /receipt/ ],
      [ v => { v.files[v.runtimeInputs.cudartStatic.path].sha256 = "a".repeat(64); }, /runtime input proof/ ],
    ]);
  });

  test("rejects tampered, missing, or unrecorded archive, runtime, and root files", t => {
    const f = fixture_1(t), selected = windowsHostComponentInputs(f.root);
    for (const [ target, pattern ] of [
      [ selected.link.libraries[0], /changed/ ],
      [ selected.link.libraries[9], /differs|changed/ ],
      [ selected.runtimeInputs.cudartStatic, /changed/ ],
    ]) {
      const saved = fs.readFileSync(target);
      fs.appendFileSync(target, "changed");
      assert.throws(() => windowsHostComponentInputs(f.root), pattern);
      fs.writeFileSync(target, saved);
    }
    for (const target of [ selected.link.libraries[0], selected.runtimeInputs.amdhip64 ]) {
      const saved = fs.readFileSync(target);
      fs.unlinkSync(target);
      assert.throws(() => windowsHostComponentInputs(f.root), /canonical regular file/);
      fs.writeFileSync(target, saved);
    }
    for (const extra of [ "lib/llvm/unrecorded.lib", "README", "runtime/extra.lib" ]) {
      const file = writeArchive(path.join(f.root, extra));
      assert.throws(() => windowsHostComponentInputs(f.root), /Unrecorded/);
      fs.unlinkSync(file);
    }
  });

  test("rejects symlinked archives, runtime inputs, and component roots", { skip: process.platform === "win32" }, t => {
    const f = fixture_1(t), selected = windowsHostComponentInputs(f.root);
    for (const target of [ selected.link.libraries[0], selected.runtimeInputs.cudartStatic ]) {
      withSymlinkSwap(target, path.join(f.root, "swapped.lib"), false, () => {
        assert.throws(() => windowsHostComponentInputs(f.root), /canonical regular file/);
      });
    }
    const rootLink = f.root + "-link";
    fs.symlinkSync(f.root, rootLink);
    assert.throws(() => windowsHostComponentInputs(rootLink), /canonical Windows host component root/);
  });
});

test.describe("Windows host component exporter preflight", { skip: process.platform !== "linux" && "Linux cross-build exporter" }, () => {
  test("runtime staging copies reviewed archives and rejects unreviewed or traversing roles", t => {
    const root = fs.realpathSync(tempDir(t, "mom-host-runtime-copy-"));
    const source = writeArchive(path.join(root, "cudart_static.lib")), out = path.join(root, "staged");
    fs.mkdirSync(path.join(out, "runtime"), { recursive: true });
    assert.equal(copyRuntimeInput({ file: source, bytes: fs.statSync(source).size, sha256: fileHash(source) },
      "runtime/cudart_static.lib", out, {}).path, "runtime/cudart_static.lib");
    const missing = { file: "/missing/cudart_static.lib", sha256: "a".repeat(64), bytes: 8 };
    assertThrowsEach(relative => copyRuntimeInput(missing, relative, "/missing/output", {}),
      [ "runtime/extra.lib", "runtime/../escape.lib", "../runtime/cudart_static.lib" ], /runtime input path/);
  });

  test("resolves LLVM source/build roots and enforces build-only explicit exporter inputs", () => {
    assert.deepEqual(windowsHostComponentLlvmLayout({ receipt: { plan: {
      output: "/private/original-output", source: "/private/original-output/source",
    }}}), { source: "/private/original-output/source", build: "/private/original-output/build" });
    assert.throws(() => exportWindowsHostComponent({
      llvmOutput: "/missing", comgrResult: "/missing/result.json", acppResult: "/missing/result.json",
      hiprtcResult: "/missing/hiprtc.json", output: "/new/component",
    }, {}), /MOM_AOT_BUILD_ONLY/);
    assertThrowsEach(input => exportWindowsHostComponent(input, { MOM_AOT_BUILD_ONLY: "1" }), [
      { llvmOutput: "/missing" },
      { llvmOutput: "/missing", comgrResult: "/missing/comgr.json", acppResult: "/missing/acpp.json", output: "/new/component" },
    ], /explicit roots/);
  });
});

/** Small explicit inputs; no CMake, compiler, VM, network or GPU is invoked. */
function fixture_2(t) {
  const root = tempDir(t, "mom-windows-acpp-plan-"), at = name => path.join(root, name);
  const descriptor = windowsLlvmDescriptor(root);
  descriptor.tools.clangCl = "/opt/intel/bin/icx-cl";
  descriptor.tools.lldLink = "/not-used/descriptor/lld-link";
  for (const dir of [ ...descriptor.windowsSdk.includeRoots, ...descriptor.windowsSdk.libraryRoots, descriptor.tools.clangResourceInclude ]) {
    mkdir(dir);
  }
  const header = writeFile(path.join(descriptor.windowsSdk.includeRoots[0], "windows.h"));
  writeJson(descriptor.windowsSdk.overlay, {
    version: 0, "case-sensitive": false, roots: [{ type: "file", name: header, "external-contents": header }],
  });
  const descriptorFile = writeJson(at("windows-descriptor.json"), descriptor);
  const input = {
    source: at("adaptivecpp"), descriptorFile, descriptor, targetLlvm: at("windows-llvm21-output"),
    nativeTools: at("linux-llvm21/bin"), cuda: at("cuda-root"), cudartStatic: at("windows/cuda/cudart_static.lib"),
    cudaDeviceLibs: at("windows/cuda/nvvm/libdevice"), rocm: at("rocm-root"), rocmReceipt: at("rocm-root/result.json"),
    amdhip64: at("rocm-root/lib/amdhip64.lib"), rocmDeviceLibs: at("rocm-root/amdgcn/bitcode"), output: at("new-output"),
    jobs: 2, tools: { cmake: "/tools/cmake", ninja: "/tools/ninja" },
  };
  return { root, input, descriptor };
}

test.describe("Windows AdaptiveCpp static host archive recipe", { skip: process.platform !== "linux" && "Linux Windows cross-build plan" }, () => {
  test("inventories native runtime libraries safely without OS library globs or escaping aliases", t => {
    const f = fixture_2(t), plan = windowsAcppStaticHostPlan(f.input), runtime = plan.nativeRuntimeRoots[0];
    assert.deepEqual(plan.nativeRuntimeRoots, [ path.join(path.dirname(f.input.nativeTools), "lib") ]);
    mkdir(runtime);
    assert.deepEqual(nativeRuntimeInputs(plan), []);
    const env = cleanEnvironment({ LD_LIBRARY_PATH: "/attacker/loader" }, plan.nativeRuntimeRoots);
    assert.equal(env["LD_LIBRARY_PATH"], runtime);
    assertNativeRuntimeRootGuards(f.root, runtime, () => nativeRuntimeInputs(plan));

    const hostileTools = path.join(f.root, "linux-llvm]==]tools]=]/bin"), hostilePlan = windowsAcppStaticHostPlan({ ...f.input, nativeTools: hostileTools });
    assert.match(hostilePlan.toolchain, /set\(LLVM_NATIVE_TOOL_DIR \[===\[[\s\S]*\]==\]tools\]=\]\/bin\]===\]/);
    const hostileEnv = cleanEnvironment({ LD_LIBRARY_PATH: "/attacker/loader", GIT_NO_REPLACE_OBJECTS: "0", GIT_DIR: "/foreign/repository" },
      hostilePlan.nativeRuntimeRoots);
    assert.equal(hostileEnv["LD_LIBRARY_PATH"], path.join(path.dirname(hostileTools), "lib"));
    assertProperties(hostileEnv, { GIT_NO_REPLACE_OBJECTS: "1", GIT_DIR: undefined });
    assert.deepEqual(commandSwitches('icx-cl "/MT" "/EHsc" "/GR-" -fopenmp=libomp'), [ "/MT", "/EHSC", "/GR-", "-FOPENMP=LIBOMP" ]);
  });

  test("selects nine upstream archives and separates target Windows LLVM exports from Linux tools", t => {
    const f = fixture_2(t), plan = windowsAcppStaticHostPlan(f.input);
    assert.equal(Object.hasOwn(f.descriptor, "hermes") || Object.hasOwn(f.descriptor, "libraries"), false);
    assert.deepEqual(Object.keys(plan.config).sort(), [ "tools", "version", "windowsSdk" ]);
    assert.deepEqual(plan.config.windowsSdk.msvcLibraries, f.descriptor.windowsSdk.msvcLibraries);
    assert.deepEqual(plan.targets, [
      "acpp-rt", "rt-backend-cuda", "rt-backend-hip", "rt-backend-omp", "acpp-common",
      "llvm-to-backend", "llvm-to-ptx", "llvm-to-amdgpu", "llvm-to-host",
    ]);
    assert.deepEqual(plan.artifacts.map(file => path.relative(plan.build, file).split(path.sep).join("/")), [ ...artifacts ]);
    assert.deepEqual(plan.compile.slice(plan.compile.indexOf("--target") + 1, plan.compile.indexOf("--")), [ ...targets ]);
    assert.deepEqual(plan.compile.slice(-3), [ "--", "-k", "0" ]);
    assert.equal(plan.forbiddenOutputs.length, forbiddenOutputs.length);
    assert.doesNotMatch(plan.compile.join(" "), /acpp-clang|\.exe|--target all/);

    assert.equal(plan.targetLlvmDir, path.join(f.input.targetLlvm, "build/lib/cmake/llvm"));
    assert.equal(plan.llvmDir, path.join(f.input.output, "llvm-cmake"));
    assert.ok(plan.llvmConfigText.includes(path.join(plan.targetLlvmDir, "LLVMConfig.cmake")));
    assert.ok(plan.llvmConfigText.includes(`set(LLVM_TOOLS_BINARY_DIR [==[${f.input.nativeTools}]==])`));
    assert.ok(plan.llvmVersionText.includes(path.join(plan.targetLlvmDir, "LLVMConfigVersion.cmake")));
    assert.equal(plan.lldDir, path.join(f.input.targetLlvm, "build/lib/cmake/lld"));
    assert.equal(plan.definitions.LLVM_NATIVE_TOOL_DIR, f.input.nativeTools);
    assert.equal(plan.definitions.CLANG_EXECUTABLE_PATH, path.join(f.input.nativeTools, "clang"));
    assert.equal(plan.definitions.ACPP_LLC_PATH, path.join(f.input.nativeTools, "llc"));
    assert.equal(plan.definitions.ACPP_LLD_PATH, path.join(f.input.nativeTools, "lld-link"));
    assert.equal(plan.definitions.ACPP_OPT_PATH, path.join(f.input.nativeTools, "opt"));
    assertProperties(plan.hostCompilers, { cc: f.descriptor.tools.clangCl, cxx: f.descriptor.tools.clangCl });
    assert.equal(plan.config.tools.lldLink, f.descriptor.tools.lldLink);
    assert.equal(plan.compilerTools["CMAKE_LINKER"], path.join(f.input.nativeTools, "lld-link"));
    assert.ok(plan.toolchain.includes(path.join(f.input.nativeTools, "lld-link")));
    assert.ok(Object.values(plan.native).every(file => file.startsWith(f.input.nativeTools + path.sep)));

    const layout = { source: path.join(f.root, "original-cache/source"), build: path.join(f.root, "original-cache/build") };
    const refreshed = windowsAcppStaticHostPlan(f.input, layout);
    assertProperties(refreshed, { targetLlvmSource: layout.source, targetBuild: layout.build });
    assert.equal(refreshed.targetLlvmDir, path.join(layout.build, "lib/cmake/llvm"));
    assert.equal(refreshed.lldDir, path.join(layout.build, "lib/cmake/lld"));
    assert.ok(refreshed.llvmConfigText.includes(path.join(layout.build, "lib/cmake/llvm/LLVMConfig.cmake")));
    assert.ok(refreshed.includeFlags.includes("-I" + path.join(layout.source, "clang/include")));
    assert.ok(refreshed.includeFlags.includes("-I" + path.join(layout.build, "tools/clang/include")));
  });

  test("pins Intel archive/link rules, static MT Windows ABI, sequential OMP, and explicit CUDA/HIP roots", t => {
    const f = fixture_2(t), plan = windowsAcppStaticHostPlan(f.input);
    const sdkLibs = [ ...plan.config.windowsSdk.msvcLibraries, ...plan.config.windowsSdk.ucrtLibraries, ...plan.config.windowsSdk.importLibraries ];
    assert.ok(plan.ruleOverrideText.startsWith(windowsIntelRuleOverride(plan.linkFlags, sdkLibs) +
      "set(CMAKE_INCLUDE_SYSTEM_FLAG_C /external:I)\nset(CMAKE_INCLUDE_SYSTEM_FLAG_CXX /external:I)\n"));
    for (const pattern of [
      /CMAKE_USER_MAKE_RULES_OVERRIDE_C/, /CMAKE_USER_MAKE_RULES_OVERRIDE_CXX/, /x86_64-pc-windows-msvc/,
      /"\/MT"/, /"\/EHsc"/, /"\/GR"/, /CMAKE_MSVC_RUNTIME_LIBRARY \[==\[MultiThreaded\]==\]/,
      /CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE/, /CMAKE_INCLUDE_SYSTEM_FLAG_C .*CACHE STRING/, /CMAKE_INCLUDE_SYSTEM_FLAG_CXX .*CACHE STRING/,
    ]) { assert.match(plan.toolchain, pattern); }
    assert.match(plan.ruleOverrideText, /if\(NOT CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM"[\s\S]*CMAKE_CXX_CREATE_STATIC_LIBRARY/);
    assert.match(plan.ruleOverrideText, /set\(CMAKE_C_FLAGS_RELEASE_INIT "\/O2 \/DNDEBUG"\)/);
    assert.match(plan.ruleOverrideText, /set\(CMAKE_CXX_FLAGS_RELEASE_INIT "\/O2 \/DNDEBUG"\)/);
    assert.doesNotMatch(plan.toolchain + plan.ruleOverrideText, /-imsvc|-isystem|set\s*\(\s*CMAKE_(?:C|CXX)_COMPILER_ID|SKIP_(?:C|CXX)_COMPILER/i);
    assert.doesNotMatch(plan.configure.join(" ") + plan.toolchain, /libgomp|fopenmp|\/MD\b| -static-libgcc|--sysroot=/i);
    assert.equal(plan.compilerTools["CMAKE_AR"], path.join(f.input.output, "bin/llvm-lib"));
    assert.ok(plan.includeFlags.includes("-DNOMINMAX") && plan.includeFlags.includes("-DWIN32_LEAN_AND_MEAN"));

    const expectedDefs = {
      ACPP_STATIC_RUNTIME: "ON", ACPP_COMPILER_FEATURE_PROFILE: "custom-deprecated",
      ACPP_CUSTOM_PROFILE_WITH_SSCP_COMPILER: "ON", ACPP_CUSTOM_PROFILE_WITH_STDPAR_COMPILER: "OFF",
      ACPP_CUSTOM_PROFILE_WITH_ACCELERATED_CPU: "OFF", WITH_CUDA_BACKEND: "ON", WITH_ROCM_BACKEND: "ON",
      WITH_OPENCL_BACKEND: "OFF", WITH_LEVEL_ZERO_BACKEND: "OFF", WITH_VULKAN_BACKEND: "OFF", WITH_METAL_BACKEND: "OFF",
      CMAKE_MSVC_RUNTIME_LIBRARY: "MultiThreaded", CMAKE_TRY_COMPILE_CONFIGURATION: "Release",
      CMAKE_INCLUDE_SYSTEM_FLAG_C: "/external:I", CMAKE_INCLUDE_SYSTEM_FLAG_CXX: "/external:I",
      CMAKE_DISABLE_FIND_PACKAGE_HIP: "TRUE", CMAKE_DISABLE_FIND_PACKAGE_OpenCL: "TRUE", CMAKE_DISABLE_FIND_PACKAGE_OpenMP: "TRUE",
      ACPP_RESOURCE_GENERATOR: path.join(repo, "scripts/native-resources.js"), ACPP_RESOURCE_NODE: process.execPath,
      CUDA_TOOLKIT_ROOT_DIR: f.input.cuda, CUDA_CUDART_STATIC_LIBRARY: f.input.cudartStatic, CUDA_CUDART: f.input.cudartStatic,
      CUDAToolkit_BIN_DIR: path.join(f.input.cuda, "bin"), CUDAToolkit_LIBRARY_ROOT: f.input.cuda, CUDA_DEVICE_LIBS_PATH: f.input.cudaDeviceLibs,
      ROCM_PATH: f.input.rocm, AMDHIP64_LIBRARY: f.input.amdhip64, ROCM_DEVICE_LIBS_PATH: f.input.rocmDeviceLibs,
    };
    for (const [ name, value ] of Object.entries(expectedDefs)) { assert.equal(plan.definitions[name], value, name); }
    assert.equal(Object.hasOwn(plan.definitions, "HIPCC_COMPILER"), false);

    const exactLibs = sdkLibs.map(file => `"${file}"`).join(" ");
    assertRows([ "C", "CXX" ], (lang) =>
      assert.ok(plan.ruleOverrideText.split("\n").find(line => line.startsWith(`set(CMAKE_${lang}_LINK_EXECUTABLE `))?.includes(exactLibs)));
    for (const inc of [
      path.join(f.input.cuda, "include"), path.join(f.input.rocm, "include"),
      path.join(f.input.targetLlvm, "source/clang/include"), path.join(f.input.targetLlvm, "build/tools/clang/include"),
    ]) { assert.ok(plan.toolchain.includes(`"-I${inc}"`), inc); }
    assert.doesNotMatch(plan.toolchain, /cuda-root.*cudart_static|rocm-root.*amdhip64/i);
  });

  test("binds ROCm resource bitcode receipts and rejects unsafe paths, archive suffixes, overlaps, and job counts", t => {
    const { bitcodeRoot: deviceRoot, bitcode, receiptFile } = writeWindowsDeviceResourcesFixture(
      tempDir(t, "mom-windows-rocm-resources-"),
      { bitcodeNames: [ "hip.bc", "ockl.bc", "ocml.bc", "oclc_abi_version_600.bc" ]},
    );
    const verified = verifyWindowsRocmResources(receiptFile, deviceRoot);
    assert.deepEqual(verified.files, [ ...bitcode ].sort());
    assert.equal(Object.keys(verified.device).length, 5);
    fs.appendFileSync(bitcode[0], "changed");
    assert.throws(() => verifyWindowsRocmResources(receiptFile, deviceRoot), /differs from its Windows target receipt/);

    const f = fixture_2(t);
    assertThrowsEach(cuda => windowsAcppStaticHostPlan({ ...f.input, cuda }),
      [ "relative", "/bad;list", "/bad" + String.fromCharCode(36) + "{INJECT}", "/bad\\root", "/bad\nroot" ], /absolute literal/);
    assert.throws(() => windowsAcppStaticHostPlan({ ...f.input, cudartStatic: "/cuda/cudart_static.a" }), /COFF archives/);
    assert.throws(() => windowsAcppStaticHostPlan({ ...f.input, output: path.join(f.input.source, "output") }), /overlaps/);
    assertThrowsEach(jobs => windowsAcppStaticHostPlan({ ...f.input, jobs }), [ 0, 17, 1.5, NaN, Infinity ], /jobs/);
    for (const jobs of [ 1, 2, 16 ]) { assert.equal(windowsAcppStaticHostPlan({ ...f.input, jobs }).compile[4], String(jobs)); }
  });

  test("verifies CMake cache, IntelLLVM identity, compile_commands ABI, source admission, build gates, and Ninja graph", t => {
    const f = fixture_2(t), plan = windowsAcppStaticHostPlan(f.input), source = mkdir(f.input.source), build = mkdir(plan.build);
    writeFile(plan.toolchainFile, plan.toolchain);
    const values = {
      ...plan.definitions, CMAKE_C_COMPILER: plan.hostCompilers.cc, CMAKE_CXX_COMPILER: plan.hostCompilers.cxx,
      CMAKE_C_COMPILER_TARGET: "x86_64-pc-windows-msvc", CMAKE_CXX_COMPILER_TARGET: "x86_64-pc-windows-msvc",
      CMAKE_TRY_COMPILE_TARGET_TYPE: "EXECUTABLE", CMAKE_HOME_DIRECTORY: fs.realpathSync(source),
      OMP_LINK_LINE: "", SEQUENTIAL_LINK_LINE: "",
      OMP_CXX_FLAGS: "-D_ENABLE_EXTENDED_ALIGNED_STORAGE", SEQUENTIAL_CXX_FLAGS: "-D_ENABLE_EXTENDED_ALIGNED_STORAGE",
    };
    const validCache = Object.entries(values).map(([ k, v ]) => `${k}:STRING=${v}`).join("\n") +
      "\nCMAKE_DISABLE_FIND_PACKAGE_HIP:UNINITIALIZED=TRUE\nCMAKE_DISABLE_FIND_PACKAGE_OpenCL:UNINITIALIZED=TRUE\nCMAKE_DISABLE_FIND_PACKAGE_OpenMP:UNINITIALIZED=TRUE\n";
    const cache = writeFile(path.join(f.root, "CMakeCache.txt"), validCache);
    assert.doesNotThrow(() => verifyAcppCache(cache, plan, source));
    assertThrowsEach(mutated => { writeFile(cache, mutated); return verifyAcppCache(cache, plan, source); }, [
      [ validCache + "CMAKE_SYSTEM_NAME:STRING=Linux\n", /CMAKE_SYSTEM_NAME/ ],
      [ validCache + "CMAKE_INCLUDE_SYSTEM_FLAG_CXX:STRING=-imsvc\n", /CMAKE_INCLUDE_SYSTEM_FLAG_CXX/ ],
      [ validCache.replace("OMP_LINK_LINE:STRING=", "OMP_LINK_LINE:STRING=-fopenmp"), /OMP_LINK_LINE/ ],
    ]);

    const cpp = writeFile(path.join(source, "src/runtime.cpp"), "int f() { return 0; }\n"), compiler = f.descriptor.tools.clangCl;
    const cmd = `"${compiler}" --target=x86_64-pc-windows-msvc "/MT" "/EHsc" "/GR" -c "${cpp}" -o "runtime.obj"`;
    const entry = { directory: build, file: cpp, output: path.join(build, "runtime.obj"), command: cmd };
    const commandFile = writeJson(path.join(f.root, "compile_commands.json"), [{ ...entry, file: path.relative(build, cpp), output: "runtime.obj" }]);
    const audit = () => auditAcppCompileCommands(commandFile, source, build, compiler);
    assert.deepEqual(audit(), { receipt: { path: commandFile, sha256: fileHash(commandFile), commands: 1 }, objects: [ "runtime.obj" ]});
    writeFile(commandFile, JSON.stringify([{ ...entry, command: cmd + " /EHsc /EHs /GR" }]) + " ".repeat(8 << 20));
    assert.equal(audit().receipt.commands, 1);
    for (const command of [
      cmd.replace("/MT", "/MD"), cmd.replace("/MT", "/MTd"), cmd.replace("/EHsc", ""), cmd.replace("/EHsc", "/EHsc /EH-"),
      cmd.replace("/GR", ""), cmd.replace("/GR", "/GR-"), cmd + " -fopenmp", cmd + " -fopenmp=libomp",
      cmd + " -imsvc " + f.root, cmd + " -isystem " + f.root, cmd + " -imsvc/" + f.root, cmd + " -isystem/" + f.root,
    ]) {
      writeJson(commandFile, [{ ...entry, command }]);
      assert.throws(audit, /./);
    }
    writeJson(commandFile, [{ ...entry, output: "../outside.obj" }]);
    assert.throws(audit, /output outside/);

    const idBuild = path.join(f.root, "id-build"), cmakeVersion = path.join(idBuild, "CMakeFiles/3.28.3");
    const c = writeFile(path.join(cmakeVersion, "CMakeCCompiler.cmake"), 'set(CMAKE_C_COMPILER_ID "IntelLLVM")\n');
    const cxx = writeFile(path.join(cmakeVersion, "CMakeCXXCompiler.cmake"), 'set(CMAKE_CXX_COMPILER_ID "IntelLLVM")\n');
    assert.deepEqual(verifyIntelCompilerIdentity(idBuild), { c, cxx });
    writeFile(c, 'set(CMAKE_C_COMPILER_ID "Clang")\n');
    assert.throws(() => verifyIntelCompilerIdentity(idBuild), /IntelLLVM/);

    const logs = mkdir(path.join(f.root, "admission")), failed = mkdir(path.join(f.root, "failed"));
    const patches = [ "adaptivecpp-static.patch", "adaptivecpp-jit.patch" ].map(n => fs.readFileSync(path.join(repo, "runtime", n), "utf8")).join("");
    const revision = "da2463e45aa90aa36306c45abcfc05b87de51bc6";
    assert.deepEqual(admitSource("/source", logs, {}, (command, args) => {
      assert.equal(command, "/usr/bin/git");
      return { status: 0, stdout: args.includes("rev-parse") ? revision + "\n" : args.includes("diff") ? patches : "" };
    }), { source: "/source", revision });
    assert.deepEqual(fs.readdirSync(logs).sort(), [ "revision.log", "runtime-patch.log", "untracked.log" ]);
    assert.equal(fs.readFileSync(path.join(logs, "revision.log"), "utf8"), revision + "\n");
    assert.throws(() => admitSource("/source", failed, {}, () => ({ status: 1, stderr: "git input failure\n" })), /pinned-source admission failed/);
    assert.equal(fs.readFileSync(path.join(failed, "revision.log"), "utf8"), "git input failure\n");

    assert.throws(() => buildWindowsAcppStaticHost(f.input, { MOM_AOT_BUILD_ONLY: "0" }), /MOM_AOT_BUILD_ONLY=1/);
    if (process.arch === "x64") {
      assert.throws(() => buildWindowsAcppStaticHost(f.input, { MOM_AOT_BUILD_ONLY: "1" }), /unexpected input fields/);
    }

    const artifact = "src/compiler/llvm-to-host.lib", objects = [
      "src/compiler/CMakeFiles/llvm-to-host.dir/host.cpp.obj",
      "src/compiler/CMakeFiles/acpp-clang-cbs.dir/cbs/SyncDependenceAnalysis.cpp.obj",
    ];
    const graph = `${artifact}:\n  input: CXX_STATIC_LIBRARY_LINKER__llvm-to-host_Release\n` +
      objects.map(file => "    " + file + "\n").join("") + "    | src/libkernel/resources.inc\n    || generated\n  outputs:\n    all\n";
    assert.deepEqual(archiveObjectInputs(graph, artifact, objects), objects);
    assert.throws(() => archiveObjectInputs(graph.replace(objects[1], "../foreign.obj"), artifact, objects), /exact configured/);
    assert.throws(() => archiveObjectInputs(graph.replace(objects[1], objects[0]), artifact, objects), /exact configured/);
    assert.throws(() => archiveObjectInputs(graph, "other.lib", objects), /Unrecognized/);
  });
});

const resourceRevision = comgrRevision;
const clrRevision = "5b591b2ff64aac4c1c08be879b0d5f89fd713d50";
const linuxPlanSkip = process.platform !== "linux" ? "requires Linux-hosted POSIX cross-build paths" : false;

function fixture_1_1(t) {
  const root = fs.realpathSync(tempDir(t, "mom-win-hiprtc-sdk-")), at = name => path.join(root, name);
  const source = at("clr"), hipInclude = at("hip-sdk/include"), windowsSource = at("windows-source"), include = at("clang/include");
  for (const name of sourceFiles) { writeFile(path.join(source, name), "// pinned source fixture: " + name + "\n"); }
  const hipCommon = writeFile(path.join(hipInclude, "hip/hip_common.h"));
  writeFile(path.join(hipInclude, "amd_comgr/amd_comgr.h"), "/* official header fixture */\n");
  const clangCl = writeFile(at("tools/icx-cl"), "intel compiler fixture\n");
  const llvmAr = writeFile(at("tools/llvm-ar"), "llvm librarian fixture\n");
  const llvmNm = writeFile(at("tools/llvm-nm"), "llvm nm fixture\n");
  writeFile(path.join(include, "stddef.h"));
  const sdkHeader = writeFile(path.join(windowsSource, "msvc/include/vector"));
  const overlay = writeJson(at("windows-vfs.json"), { version: 0, "case-sensitive": false, "use-external-names": true,
    roots: [{ type: "file", name: "/mom-sdk/msvc/include/vector", "external-contents": sdkHeader }]});
  const lib = name => path.join(root, "windows-libs", name),
    config = { version: 1, tools: { clangCl, lldLink: lib("lld-link"), llvmNm, clangResourceInclude: include },
      windowsSdk: { overlay, sourceRoot: windowsSource, includeRoots: [ ...windowsSdkIncludeRoots ],
        libraryRoots: [ lib("msvc/lib"), lib("sdk/lib/ucrt"), lib("sdk/lib/um") ],
        msvcLibraries: [ lib("msvc/lib/libcmt.lib"), lib("msvc/lib/libcpmt.lib"), lib("msvc/lib/oldnames.lib") ],
        ucrtLibraries: [ lib("sdk/lib/ucrt/libucrt.lib") ], importLibraries: [ lib("sdk/lib/um/kernel32.lib") ]}};
  const descriptorFile = writeJson(at("windows-sdk.json"), config, true);
  const resourceInputs = fileHashes([ hipCommon ]),
    { install: deviceInstall, header: hipHeader, object: builtinObject, receiptFile: deviceReceipt } =
      writeWindowsDeviceResourcesFixture(at("resources"), {
        revision: resourceRevision, clrRevision, inputs: resourceInputs, dependencies: resourceInputs,
      });

  const comgrRoot = at("comgr"), comgrHeader = writeFile(path.join(comgrRoot, "build/include/amd_comgr.h"), "/* generated Windows COMGR header */\n"),
    comgrPlan = { source: at("comgr-source"), descriptorFile, targetLlvm: at("llvm-sdk"), nativeLlvm: "/opt/llvm21-ubuntu24",
      hostCompiler: "/opt/intel/oneapi/compiler/2026.2/bin/icx", deviceReceipt, deviceInstall, output: comgrRoot, jobs: 2,
      tools: { cmake: "/usr/bin/cmake", ninja: "/usr/bin/ninja" }},
    planFile = writeJson(path.join(comgrRoot, "plan.json"), { version: 1 }),
    comgrResult = writeJson(path.join(comgrRoot, "result.json"), { version: 1, role: "windows-comgr-static-host", stage: "complete", revision: comgrRevision,
      buildOnly: true, compiled: true, executed: false, publicationQualified: false, plan: comgrPlan, planSha256: fileHash(planFile),
      fingerprints: fileHashes([ descriptorFile ]), header: comgrHeader, headerSha256: fileHash(comgrHeader) }, true);
  const input = { source, descriptorFile, hipInclude, comgrResult, deviceReceipt, deviceInstall, llvmAr, output: at("out") };
  return { root, input, config, sdkHeader, source, hipInclude, descriptorFile, builtinObject, hipHeader, comgrHeader, comgrResult };
}

const planTest = fixtureTests({ skip: linuxPlanSkip }, fixture_1_1);

test.describe("Windows HIPRTC source SDK admission", () => {
  test("fingerprints the producer recipe for receipt provenance", () => {
    const recipe = sourceInputs(repo, [], [ ...recipeFiles ]);
    assert.deepEqual(Object.keys(recipe.graph).sort(), [ ...recipeFiles ].sort());
    assert.equal(recipe.graph["scripts/build-native-windows-hiprtc-sdk.js"], scriptIdentity(path.join(repo, "scripts/build-native-windows-hiprtc-sdk.js")));
  });

  planTest("accepts the thin Windows LLVM descriptor and plans ten host TUs plus the generated builtins object", f => {
    const plan = windowsHiprtcPlan(f.input);
    assert.deepEqual(Object.keys(f.config).sort(), [ "tools", "version", "windowsSdk" ]);
    assert.deepEqual(Object.keys(f.config.tools).sort(), [ "clangCl", "clangResourceInclude", "lldLink", "llvmNm" ]);
    assert.deepEqual(Object.keys(f.config.windowsSdk).sort(), [ "importLibraries", "includeRoots", "libraryRoots", "msvcLibraries", "overlay", "sourceRoot", "ucrtLibraries" ]);
    assert.equal(plan.sourceFiles.length, 10);
    assert.equal(plan.objects.length, 11);
    assert.equal(path.basename(plan.objects[10] || ""), "hipRTC_header.obj");
    assert.equal(plan.deviceObject.path, f.builtinObject);
    assert.equal(plan.deviceHeader.path, f.hipHeader);
    assert.equal(plan.comgr.header, f.comgrHeader);
    assert.ok(plan.includeRoots.indexOf(path.join(f.input.output, "include")) < plan.includeRoots.indexOf(f.hipInclude));
  });

  planTest("rejects missing inputs from the thin Windows LLVM descriptor", f => {
    editJson(f.descriptorFile, d => { delete d.windowsSdk.importLibraries; });
    assert.throws(() => windowsHiprtcPlan(f.input), /import libraries/);
  });

  test("uses static CRT, the selected target, and a direct COMGR declaration override", { skip: linuxPlanSkip }, t => {
    const plan = windowsHiprtcPlan(fixture_1_1(t).input);
    assertRows([ "--target=x86_64-pc-windows-msvc", "/MT", "/EHsc", "/GR", "/DAMD_COMGR_IMPORT_DECORATOR=" ], (flag) =>
      assert.ok(plan.flags.includes(flag), flag));
    assert.equal(plan.flags.some(flag => /^\/(?:MD|MDd)$/.test(flag)), false);
  });

  test("writes system-header dependencies in the existing NMake format", { skip: linuxPlanSkip }, t => {
    assert.deepEqual(windowsHiprtcPlan(fixture_1_1(t).input).nmakeDependencyArgs, [ "-Xclang", "-MV" ]);
  });

  planTest("resolves Intel compiler VFS dependency names through the selected Windows SDK overlay", f => {
    const output = f.input.output, depfile = path.join(f.root, "hiprtc.d");
    fs.mkdirSync(output);
    const virtual = "/mom-sdk/msvc/include/vector";
    fs.writeFileSync(depfile, path.join(output, "hiprtc.obj") + ": \\\n  " + virtual + "\n");
    const dependencies = dependencyHashes([ depfile ], f.config.windowsSdk.overlay, output, Date.now() + 1000);
    assert.equal(dependencies[fs.realpathSync(f.sdkHeader)], fileHash(f.sdkHeader));
    assert.equal(Object.hasOwn(dependencies, virtual), false, "receipts use the resolved SDK header path, not the compiler's virtual name");
  });

  planTest("requires every root explicitly and rejects noncanonical path spellings", f => {
    const incomplete = { ...f.input }; delete incomplete["deviceReceipt"];
    assert.throws(() => windowsHiprtcPlan(incomplete), /explicit canonical absolute source/);
    assert.throws(() => windowsHiprtcPlan({ ...f.input, source: f.source + "/../clr" }), /explicit canonical absolute/);
  });

  planTest("rejects an existing output instead of overwriting producer evidence", f => {
    fs.mkdirSync(f.input.output);
    assert.throws(() => windowsHiprtcPlan(f.input), /new canonical/);
  });

  planTest("rejects outputs inside source or selected SDK roots", f => {
    assertThrowsEach(root => windowsHiprtcPlan({ ...f.input, output: path.join(root, "out") }), [ f.source, f.hipInclude ], /overlaps/);
  });

  planTest("rejects symlinked source and HIP include roots", f => {
    const alias = path.join(f.root, "clr-alias"); fs.symlinkSync(f.source, alias);
    assert.throws(() => windowsHiprtcPlan({ ...f.input, source: alias }), /canonical directory/);
    const hipAlias = path.join(f.root, "hip-alias"); fs.symlinkSync(f.hipInclude, hipAlias);
    assert.throws(() => windowsHiprtcPlan({ ...f.input, hipInclude: hipAlias }), /canonical directory/);
  });

  planTest("resolves selected compiler, librarian, and symbol-auditor aliases once", f => {
    const compilerAlias = path.join(f.root, "icx-cl"), nmAlias = path.join(f.root, "llvm-nm"), arAlias = path.join(f.root, "llvm-ar");
    fs.symlinkSync(f.config.tools.clangCl, compilerAlias); fs.symlinkSync(f.config.tools.llvmNm, nmAlias); fs.symlinkSync(f.input.llvmAr, arAlias);
    editJson(f.descriptorFile, cfg => { cfg.tools.clangCl = compilerAlias; cfg.tools.llvmNm = nmAlias; }, true);
    editJson(f.comgrResult, value => { value.fingerprints[f.descriptorFile] = fileHash(f.descriptorFile); }, true);
    const plan = windowsHiprtcPlan({ ...f.input, llvmAr: arAlias });
    assert.equal(plan.compiler, fs.realpathSync(compilerAlias)); assert.equal(plan.llvmNm, fs.realpathSync(nmAlias)); assert.equal(plan.llvmAr, fs.realpathSync(arAlias));
    assert.deepEqual(plan.toolPaths, { compiler: compilerAlias, llvmNm: nmAlias, llvmAr: arAlias });
  });

  test("admits only completed pinned COMGR receipts bound to the descriptor and regular header", t => {
    const f = fixture_1_1(t), selected = verifyComgrHeader(f.comgrResult, f.descriptorFile);
    assert.equal(selected.header, f.comgrHeader); assert.equal(selected.headerSha256, fileHash(f.comgrHeader));
    for (const mutate of [
      value => { value.revision = "0".repeat(40); },
      value => { value.stage = "configured"; },
      value => { value.compiled = false; },
      value => { value.publicationQualified = true; },
      (value, base) => { value.plan.descriptorFile = path.join(base.root, "other.json"); },
      (value, base) => { value.fingerprints[base.descriptorFile] = "0".repeat(64); },
    ]) {
      const g = fixture_1_1(t); editJson(g.comgrResult, v => mutate(v, g), true);
      assert.throws(() => verifyComgrHeader(g.comgrResult, g.descriptorFile), /completed pinned/);
    }
    const drifted = fixture_1_1(t); fs.appendFileSync(drifted.comgrHeader, "changed\n");
    assert.throws(() => verifyComgrHeader(drifted.comgrResult, drifted.descriptorFile), /generated header differs/);
    const linked = fixture_1_1(t), target = writeFile(path.join(linked.root, "other-comgr.h"));
    fs.unlinkSync(linked.comgrHeader); fs.symlinkSync(target, linked.comgrHeader);
    assert.throws(() => verifyComgrHeader(linked.comgrResult, linked.descriptorFile), /canonical regular file/);
  });

  planTest("rejects wrong HIP header root, drifted builtins outputs, and invalid device install root", (wrongHip, t) => {
    const other = path.join(wrongHip.root, "other-hip"); writeFile(path.join(other, "hip/hip_common.h"));
    assert.throws(() => windowsHiprtcPlan({ ...wrongHip.input, hipInclude: other }), /selected official HIP headers/);
    for (const field of [ "builtinObject", "hipHeader" ]) {
      const drifted = fixture_1_1(t); fs.appendFileSync(drifted[field], "changed\n");
      assert.throws(() => windowsHiprtcPlan(drifted.input), /resource output differs/);
    }
    const wrongInstall = fixture_1_1(t), badDir = path.join(wrongInstall.root, "not-install"); fs.mkdirSync(badDir);
    assert.throws(() => windowsHiprtcPlan({ ...wrongInstall.input, deviceInstall: badDir }), /Windows HIP resource receipt and install directory/);
  });

  test("accepts only Intel 2026.2 and rejects a compatible but unselected compiler", () => {
    assert.match(verifyIntelCompilerIdentity_1("Intel(R) oneAPI DPC++/C++ Compiler for applications running on Intel(R) 64, Version 2026.2.0 Build 20261001").version, /2026\.2/);
    assertThrowsEach(verifyIntelCompilerIdentity_1, [
      "Ubuntu clang version 21.1.8", "clang version 23", "Intel compiler 2025.1",
      "Unrelated text ending in Intel, Version 2026.2.0", "Intel(R) oneAPI DPC++/C++ Compiler, Version 2026.20.0",
    ], /Intel 2026\.2/);
  });

  test("pins the archive and symbol-audit tools to LLVM 21.1.8", () => {
    assert.equal(verifyLlvmToolIdentity("LLVM version 21.1.8", "librarian").version, "21.1.8");
    assert.throws(() => verifyLlvmToolIdentity("LLVM version 22.0.0", "symbol auditor"), /LLVM 21\.1\.8/);
  });

  const comgrRef = "         U amd_comgr_create_data", driverRef = "         U hipGetDevicePropertiesR0600";
  const builtins = "00000000 D __hipRTC_header\n00000010 D __hipRTC_header_size";
  test("U-minus-defined audit allows system/driver externals but requires direct COMGR and generated builtins", () => {
    const undefinedText = [ "hiprtc.obj:", comgrRef, driverRef, "         U __imp_CreateFileA",
      "         U public: bool __cdecl hip::LinkProgram::run(void)" ].join("\n");
    const definedText = [ "hiprtc.obj:", "00000000 T public: bool __cdecl hip::LinkProgram::run(void)", builtins ].join("\n");
    const audit = auditHiprtcSymbolClosure(undefinedText, definedText);
    assert.equal(audit.undefinedCount, 4);
    assert.deepEqual(audit.comgrReferences, [ "amd_comgr_create_data" ]);
    assert.deepEqual(audit.driverReferences, [ "hipGetDevicePropertiesR0600" ]);
    assert.ok(audit.unresolved.includes("__imp_CreateFileA"));
  });

  test("deduplicates per-member references before closure comparison", () => {
    const audit = auditHiprtcSymbolClosure([ comgrRef, comgrRef, driverRef ].join("\n"), builtins);
    assert.equal(audit.undefinedCount, 2);
    assert.equal(audit.unresolved.filter(name => name === "amd_comgr_create_data").length, 1);
  });

  testRejections("rejects COMGR DLL imports, unresolved internal symbols, missing builtins, and missing COMGR refs",
    ([ undef, def ]) => auditHiprtcSymbolClosure(undef, def), () => [
      [[ comgrRef + "\n         U __imp_amd_comgr_create_data", builtins ], /COMGR DLL imports/ ],
      [[ comgrRef + "\n         U public: bool __cdecl amd::Os::commitMemory(void)", builtins ], /missing HIPRTC\/ROCclr/ ],
      [[ comgrRef, "00000000 D __hipRTC_header" ], /missing HIPRTC\/ROCclr/ ],
      [[ "         U __imp_CreateFileA", builtins ], /no direct COMGR references/ ],
    ]);
});
