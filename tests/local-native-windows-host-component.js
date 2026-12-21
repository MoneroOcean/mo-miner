"use strict";

const { describe, test } = require("node:test"), assert = require("node:assert/strict"),
  fs = require("node:fs"), path = require("node:path");
const local = require("../scripts/build-local-native-sdk"), rocm = require("../scripts/build-local-native-rocm-sdk"),
  acpp = require("../scripts/build-local-native-acpp-sdk"),
  windowsLlvm = require("../scripts/build-local-native-windows-llvm-sdk"),
  { fileHash, sha256Text } = require("../scripts/build-source-inputs"),
  { localWindowsHostComponentPaths, buildLocalNativeWindowsHostComponent } =
    require("../scripts/build-local-native-windows-host-component");
const { localBuildId, workspaceFixture, toolsFixture, hostSdk, write } = require("./common/local-native-windows");

/** @param {import("node:test").TestContext} t */
function fixture(t) {
  const { base, workspace, support } = workspaceFixture(t, "host-component"),
    dpcpp = local.localDpcppCudaState(support),
    paths = localWindowsHostComponentPaths(workspace, "fixture.zip"),
    rocmPaths = rocm.localRocmSdkPaths(workspace), acppPaths = acpp.localAcppSdkPaths(workspace),
    targetLlvm = windowsLlvm.localWindowsLlvmSdkPaths(workspace),
    windowsHostSdk = hostSdk(workspace, "1", "2", "3", "4"),
    { root: sdkRoot, pins } = windowsHostSdk, hermesRoot = path.join(base, "windows-hermes"),
    tools = toolsFixture("/fixture", "/fixture/intel"),
    input = {
      workspace, windowsHostSdk,
      hermes: { root: hermesRoot, localBuildId, handoffSha256: "5".repeat(64) }, tools,
    },
    archiveBytes = Buffer.from("pinned-cudart"), archiveSha256 = sha256Text(archiveBytes),
    calls = /** @type {string[]} */ ([]),
    component = { files: { fixture: true }, provenance: { localBuildId }},
    linux = {
      role: "linux-llvm21-source-sdk", stage: "audited",
      buildOnly: true, compiled: true, executed: false, publicationQualified: false,
      sdk: { path: path.join(support.llvmSdk, "sdk"), snapshot: { files: {}}},
    },
    original = {
      provenance: { localBuildId },
      llvm: { admission: { generationId: "11111111-2222-4333-8444-555555555555" }},
    };
  fs.mkdirSync(hermesRoot);
  for (const directory of [
    support.llvmSdk, dpcpp.dpcppRoot, path.join(dpcpp.cudaRoot, "include"),
    rocmPaths.source, rocmPaths.hipHeadersRoot, rocmPaths.resourcesRoot,
    rocmPaths.sdkRoot, rocmPaths.hostSdkRoot, rocmPaths.runtimeOutput,
  ]) {
    fs.mkdirSync(directory, { recursive: true });
  }
  fs.writeFileSync(dpcpp.manifest, "{}\n");
  let amdhipBuildId = /** @type {string | undefined} */ (undefined);
  const dependencies = /** @type {Parameters<typeof buildLocalNativeWindowsHostComponent>[1]} */ ({
    // Fixtures assert the local default; a CI job's own MOM_BUILD_JOBS must not leak in.
    environment: { MOM_BUILD_JOBS: "2" },
    verifyScope() { calls.push("scope"); },
    resolveTools() { calls.push("tools"); return tools; },
    readWindowsHostSdk(root, selectedPins) { calls.push("host-sdk"); assert.equal(root, sdkRoot); assert.deepEqual(selectedPins, pins); return /** @type {any} */ ({ root, pins }); },
    readHermes(root, expected) { calls.push("hermes"); assert.equal(root, hermesRoot); return /** @type {any} */ ({ ...expected, intelRuntime: { libraries: {}}}); },
    verifyLinuxLlvm(root) { calls.push("linux-llvm"); assert.equal(root, support.llvmSdk); return /** @type {any} */ (linux); },
    auditRocmComgrInputs(context) {
      calls.push("rocm-inputs"); const selected = /** @type {any} */ (context); assert.equal(selected.workspace, workspace);
      const state = rocm.localRocmBuildState(selected);
      return /** @type {any} */ ({ state, hip: { include: state.hipIncludeRoot }, comgr: { sources: true }, receipt: { source: "pinned" }});
    },
    auditDpcppCuda(state, manifest) { calls.push("dpcpp-cuda"); assert.equal(state.manifest, dpcpp.manifest); assert.deepEqual(manifest, {}); return /** @type {any} */ ({ manifest: state.manifest }); },
    prepareAcppSources(context) {
      calls.push("acpp-sources"); assert.equal(/** @type {any} */ (context).paths.preparedCheckout, acppPaths.preparedCheckout);
      fs.mkdirSync(acppPaths.preparedCheckout, { recursive: true }); return { sources: true, prepared: true };
    },
    verifyAcppSource() { calls.push("verify-acpp-source"); return /** @type {any} */ ({ revision: "da2463e45aa90aa36306c45abcfc05b87de51bc6" }); },
    buildWindowsLlvm(selected) {
      calls.push("windows-llvm"); assert.equal(selected.workspace, workspace);
      fs.mkdirSync(targetLlvm.output, { recursive: true });
      writeOnce(targetLlvm.descriptor, JSON.stringify({ version: 1, localBuildId }) + "\n");
      writeOnce(targetLlvm.provenance, JSON.stringify({ localBuildId }) + "\n");
      return /** @type {any} */ ({ workspace, ...targetLlvm,
        descriptorSha256: fileHash(targetLlvm.descriptor), provenanceSha256: fileHash(targetLlvm.provenance),
        admission: { admission: { generationId: original.llvm.admission.generationId }}, jobs: 2,
        buildOnly: true, compiled: true, executed: false, publicationQualified: false, reused: calls.filter(name => name === "windows-llvm").length > 1 });
    },
    buildResources(config, output, environment) {
      calls.push("resources"); assert.equal(/** @type {any} */ (config).target, "win32");
      assert.equal(environment?.["MOM_BUILD_JOBS"], "2");
      fs.mkdirSync(path.join(output, "install"), { recursive: true }); fs.writeFileSync(path.join(output, "result.json"), "resource\n");
      return /** @type {any} */ ({ version: 1, target: "win32" });
    },
    verifyDeviceResources(receipt, install) { calls.push("device-resources"); assert.equal(install, path.join(path.dirname(receipt), "install")); return /** @type {any} */ ({ sha256: fileHash(receipt) }); },
    configureComgr(config, environment) {
      calls.push("comgr-configure"); const selected = /** @type {any} */ (config);
      assert.equal(selected.jobs, 2); assert.equal(environment?.["MOM_AOT_BUILD_ONLY"], "1"); fs.mkdirSync(selected.output);
      return /** @type {any} */ ({ version: 1, role: "windows-comgr-static-host", stage: "configured" });
    },
    buildComgr(output) { calls.push("comgr-build"); fs.writeFileSync(path.join(output, "result.json"), "comgr\n"); },
    prepareHiprtcSource(source, output) { calls.push("hiprtc-source"); assert.equal(source, path.join(rocmPaths.source, "roots/clr")); fs.mkdirSync(output); return output; },
    verifyHiprtcSource(source) {
      calls.push("verify-hiprtc-source"); assert.equal(source, paths.hiprtcSource);
      return { source, revision: "5b591b2ff64aac4c1c08be879b0d5f89fd713d50" };
    },
    buildHiprtc(config, environment) {
      calls.push("hiprtc-build"); assert.equal(config.output, paths.hiprtc);
      assert.equal(environment?.["MOM_BUILD_JOBS"], "2"); fs.mkdirSync(config.output); fs.writeFileSync(path.join(config.output, "result.json"), "hiprtc\n");
      return /** @type {any} */ ({ version: 1, role: "windows-hiprtc-static-host" });
    },
    cudartCatalog() {
      calls.push("cudart-catalog"); return /** @type {any} */ ({ archive: { fileName: "fixture.zip", bytes: archiveBytes.length,
        sha256: archiveSha256, url: "https://example.invalid/fixture.zip" }});
    },
    downloadCudart(output) { calls.push("cudart-download"); fs.writeFileSync(output, archiveBytes); return output; },
    prepareCudart(archive, output) {
      calls.push("cudart-prepare"); assert.equal(fileHash(archive), archiveSha256);
      write(path.join(output, "runtime/cudart_static.lib"), "cudart");
      return /** @type {any} */ (undefined);
    },
    readCudart(output) {
      calls.push("cudart-read"); return /** @type {any} */ ({ cudartStatic: path.join(output, "runtime/cudart_static.lib"),
        receipt: { source: { archivePath: paths.archive, sha256: archiveSha256 }}});
    },
    amdhipCatalog() { return /** @type {any} */ ({ library: { fileName: "amdhip64.lib" }}); },
    async prepareAmdhip(value) {
      calls.push("amdhip-prepare"); assert.match(value.localBuildId, /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i);
      assert.notEqual(value.localBuildId, localBuildId); amdhipBuildId = value.localBuildId; fs.mkdirSync(value.output);
      fs.writeFileSync(path.join(value.output, "amdhip64.lib"), "amdhip"); return /** @type {any} */ ({ localBuildId: amdhipBuildId });
    },
    readAmdhip(output) { calls.push("amdhip-read"); return /** @type {any} */ ({ amdhip64: path.join(output, "amdhip64.lib"), receipt: { localBuildId: amdhipBuildId }}); },
    buildAcpp(config, environment) {
      calls.push("acpp-build"); assert.equal(config.jobs, 2); assert.equal(environment?.["MOM_AOT_BUILD_ONLY"], "1");
      fs.mkdirSync(config.output); fs.writeFileSync(path.join(config.output, "result.json"), "acpp\n");
      return /** @type {any} */ ({ version: 1, role: "windows-acpp-static-host" });
    },
    exportComponent(value, environment) {
      calls.push("export"); assert.equal(value.output, paths.component);
      assert.equal(environment?.["MOM_BUILD_JOBS"], "2"); fs.mkdirSync(value.output); fs.writeFileSync(path.join(value.output, "component.json"), "component\n");
      return /** @type {any} */ (undefined);
    },
    verifyProducers(value) { calls.push("verify-producers"); assert.equal(value.llvmOutput, targetLlvm.output); return /** @type {any} */ (original); },
    matchComponent(root) {
      calls.push("match-component"); assert.equal(root, paths.component); return /** @type {any} */ (component);
    },
    readComponent(root) {
      calls.push("read-component"); assert.equal(root, paths.component); return /** @type {any} */ (component);
    },
  });
  return { workspace, input, dependencies, calls,
    paths, get amdhipBuildId() { return amdhipBuildId; } };
}

/** @param {string} file @param {string} contents */
function writeOnce(file, contents) { if (!fs.existsSync(file)) { fs.writeFileSync(file, contents, { flag: "wx" }); } }

describe("Local Windows host-component coordinator", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("checks the active scope before inspecting inputs", async () => {
    const calls = /** @type {string[]} */ ([]);
    const dependencies = /** @type {any} */ ({
      verifyScope() { calls.push("scope"); throw new Error("scope missing"); },
      resolveTools() { calls.push("tools"); return {}; },
    });
    await assert.rejects(
      buildLocalNativeWindowsHostComponent(/** @type {any} */ (null), dependencies), /scope missing/,
    );
    assert.deepEqual(calls, [ "scope" ]);
  });

  test("builds the original producer sequence with jobs=2 and re-admits its unchanged component", async t => {
    const f = fixture(t), result = await buildLocalNativeWindowsHostComponent(f.input, f.dependencies),
      producerCalls = f.calls.filter(name => [ "resources", "comgr-configure", "comgr-build", "hiprtc-source", "hiprtc-build",
        "cudart-download", "cudart-prepare", "amdhip-prepare", "acpp-build", "export" ].includes(name));
    assert.deepEqual(producerCalls, [ "resources", "comgr-configure", "comgr-build", "hiprtc-source", "hiprtc-build", "cudart-download",
      "cudart-prepare", "amdhip-prepare", "acpp-build", "export" ]);
    assert.equal(result.workspace, f.workspace); assert.equal(result.componentRoot, f.paths.component);
    assert.equal(result.jobs, 2); assert.equal(result.reused, false); assert.equal(result.buildOnly, true);
    assert.equal(result.compiled, true); assert.equal(result.executed, false); assert.equal(result.publicationQualified, false);
    assert.equal(Object.hasOwn(result, "runAttempt"), false);
    assert.match(f.amdhipBuildId || "", /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i);
    assert.deepEqual(fs.readdirSync(f.paths.root).sort(), [ "acpp", "amdhip", "archives", "comgr", "component", "cudart", "hiprtc",
      "hiprtc-config.json", "hiprtc-source", "resources", "resources-config.json" ].sort());
    assert.equal(JSON.parse(fs.readFileSync(f.paths.resourcesConfig, "utf8")).target, "win32");
    assert.equal(JSON.parse(fs.readFileSync(f.paths.hiprtcConfig, "utf8")).source, f.paths.hiprtcSource);
  });

  test("warm readmission uses original readers/matcher and never re-runs producers", async t => {
    const f = fixture(t), first = await buildLocalNativeWindowsHostComponent(f.input, f.dependencies), before = f.calls.length,
      second = await buildLocalNativeWindowsHostComponent(f.input, f.dependencies), later = f.calls.slice(before);
    assert.equal(first.componentRoot, second.componentRoot);
    assert.equal(second.reused, true);
    assert.ok(later.includes("verify-producers")); assert.ok(later.includes("match-component")); assert.ok(later.includes("read-component"));
    assert.deepEqual(later.filter(name => [ "resources", "comgr-configure", "comgr-build", "hiprtc-source", "hiprtc-build", "cudart-download",
      "cudart-prepare", "amdhip-prepare", "acpp-build", "export" ].includes(name)), []);
    assert.equal(fs.readFileSync(f.paths.component + "/component.json", "utf8"), "component\n");
  });

  test("rejects a Windows LLVM generation change during production", async t => {
    const f = fixture(t), deps = /** @type {any} */ (f.dependencies), originalBuild = deps.buildWindowsLlvm;
    let admissions = 0;
    const buildWithDrift = /** @type {(...args: any[]) => any} */ ((...args) => {
      const result = originalBuild(...args);
      if (++admissions === 2) { result.admission.admission.generationId = "22222222-2222-4222-8222-222222222222"; }
      return result;
    });
    deps.buildWindowsLlvm = buildWithDrift;
    await assert.rejects(buildLocalNativeWindowsHostComponent(f.input, f.dependencies), /inputs changed during production/);
  });

  test("rejects unknown managed output without deleting or overwriting it", async t => {
    const f = fixture(t); fs.mkdirSync(f.paths.root); fs.writeFileSync(path.join(f.paths.root, "operator-data"), "preserve");
    await assert.rejects(buildLocalNativeWindowsHostComponent(f.input, f.dependencies), /unknown entries/);
    assert.equal(fs.readFileSync(path.join(f.paths.root, "operator-data"), "utf8"), "preserve");
    assert.deepEqual(f.calls, [ "scope", "tools", "cudart-catalog" ]);
  });

  test("rejects a partial managed output without repairing it", async t => {
    const f = fixture(t); fs.mkdirSync(f.paths.root); fs.mkdirSync(f.paths.resources);
    await assert.rejects(buildLocalNativeWindowsHostComponent(f.input, f.dependencies), /incomplete or contains unknown entries/);
    assert.deepEqual(fs.readdirSync(f.paths.root), [ "resources" ]);
    assert.deepEqual(f.calls, [ "scope", "tools", "cudart-catalog" ]);
  });

  test("preserves and rejects a stale descriptor on warm readmission", async t => {
    const f = fixture(t); await buildLocalNativeWindowsHostComponent(f.input, f.dependencies);
    fs.appendFileSync(f.paths.resourcesConfig, "stale\n");
    await assert.rejects(buildLocalNativeWindowsHostComponent(f.input, f.dependencies), /resource config is stale/);
    assert.equal(fs.readFileSync(f.paths.resourcesConfig, "utf8").endsWith("stale\n"), true);
    assert.equal(fs.existsSync(path.join(f.paths.component, "component.json")), true);
  });
});
