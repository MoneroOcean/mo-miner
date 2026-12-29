"use strict";

const { test, assert, fs, path, spawnSync, repo, assertFields, assertRows, assertThrowsEach, expectRun, fileHashes,
  fixtureTests, mkdir, mockEnv, plainTempDir, readJson, tempDir, testCases, testRows, writeFile, writeFiles,
  writeJson, mockFileOpen, rejectChanges, assertImportExcludes, runNode, trySymlink, os, setStableMtime,
  transientRewriteRestore } = require("./common/host-test");
const { runInNewContext } = require("node:vm");
const { buildLinuxComponent, absolutePath, nativeSdkConfig, nativeSdkLinkInputs, nativeSdkSourceInputs,
  nativeReleaseComponents, nativeStage, compactNativeRelease,
  buildNativeRelease } = require("../scripts/build-native-release");
const { run: runNativeControllerCommand, flushLinuxObjectBatch } = require("../scripts/build-native-application");
const { buildNativeArtifact, nativeReleaseArguments, packNativeEntrypoint } = require("../scripts/build-release");
const { packageNativeRelease } = require("../scripts/package-native-release");
const { ioPins } = require("../scripts/build-native-io");
const { fileHash, nativeSourceInputs, writeJsonExclusive } = require("../scripts/build-source-inputs");
const { elfSections, elfRangeHash, nativeElf, verifyNativeStrip } = require("../scripts/native-pe-audit");
const { linuxSysrootRecord, linuxSysrootReceiptSha256 } = require("../scripts/native-linux-sysroot");
const { archiveTool, binding, fileBinding, packingFixture, assertTransientRewrite, makeSummary, releaseCandidate,
  packagedCandidate, noticeName } = require("./common/rest-build-release");
const { checkNativeRelease, auditNativeRelease, checkNativeExecutable,
  suiteTimeoutMs } = require("../scripts/check-native-release");
const gpuTuning = require("../gpu-tuning");
const { hashTests } = require("./vectors");
const { openclSyclEnv } = require("./common/gpu-test-modes");

const sysroot = linuxSysrootRecord({ receiptSha256: linuxSysrootReceiptSha256 });
// Invoke the component through its real stage boundary, publishing a fresh receipt only at spawn.
function checkComponent(t, sdk, key, { script, args, env, ci, publish, reject }) {
  const output = tempDir(t, "mom-native-release-"), core = key === "core";
  const directory = core ? path.join(output, "core") : path.join(output, "gpu", key);
  const receipt = path.join(directory, core ? "inputs.json" : "result.json");
  fs.mkdirSync(path.join(output, "logs"));
  let object;
  const spawn = (command, actual, options) => {
    assert.equal(command, process.execPath);
    assert.deepEqual(actual, [ "--max-old-space-size=256", path.join(repo, "scripts", script), ...args, directory ]);
    if (env) { assertFields(options.env, env); }
    fs.mkdirSync(directory);
    const result = publish(directory);
    object = result.object;
    writeJson(receipt, result.record);
    return { pid: 1, output: [], stdout: Buffer.alloc(0), stderr: Buffer.alloc(0), status: 0, signal: null };
  };
  const build = () => buildLinuxComponent(sdk, key, output, {}, undefined, { spawn, ci });
  if (reject) { return assert.throws(build, reject); }
  const result = build();
  assert.deepEqual(result, { receipt, object });
}

function configuration() {
  return { version: 1, cpu: { env: { CC: "/sdk/icx", CXX: "/sdk/icpx" }},
    controller: { source: "/sdk/hermes", build: "/sdk/hermes-build", openssl: "/sdk/openssl", io: "/sdk/io", cc: "/sdk/cc", nvml: "/sdk/nvml.h" },
    sdk: { defaultCompiler: "oneapi", cxx: "/sdk/cxx", flags: [], libraries: [],
      links: [], sdkObjects: []},
    gpu: { oneapi: { args: [ "/sdk/dpcpp" ]}, dpcpp: { args: [ "/sdk/dpcpp", "/sdk/cuda" ]}, "dpcpp-opencl": { args: [ "/sdk/dpcpp" ]},
      "acpp-cuda": { args: [ "/sdk/acpp", "/sdk/cuda-runtime" ]},
      "acpp-hip": { args: [ "/sdk/acpp", "/sdk/hip-runtime" ]}}};
}

test.describe("Post-assembly native entrypoint packing", () => {
  function assertPackingRejected(f, options, expected) {
    assert.throws(() => packNativeEntrypoint(options, f.packSpawn), expected);
    assert.equal(fs.existsSync(f.output), false);
    assert.equal(f.calls.length, 0);
  }
  test("transported Linux executable permissions are restored without changing pinned bytes", { skip: process.platform !== "linux" }, t => {
    const f = packingFixture(t); fs.chmodSync(f.sourcePath, 0o644);
    const before = fileHash(f.sourcePath);
    packNativeEntrypoint(f.options(), f.packSpawn);
    assert.equal(fs.statSync(f.sourcePath).mode & 0o777, 0o755);
    assert.equal(fileHash(f.sourcePath), before);
  });
  for (const [ title, file, expected ] of [
    [ "rejected transported inputs retain their original permissions", "producerReceiptPath", /producer receipt differs/ ],
    [ "a rejected packer never changes transported executable permissions", "upx", /packing tool differs/ ],
  ]) {
    test(title, { skip: process.platform !== "linux" }, t => {
      const f = packingFixture(t), options = f.options();
      fs.chmodSync(f.sourcePath, 0o644);
      fs.appendFileSync(f[file], "tampered\n");
      assertPackingRejected(f, options, expected);
      assert.equal(fs.statSync(f.sourcePath).mode & 0o777, 0o644);
    });
  }
  test("external entrypoint and raw executable pins fail before creating output", t => {
    const f = packingFixture(t), options = f.options();
    assertRows([
      [ "entrypointSha256", /entrypoint.*external SHA-256/ ],
      [ "sourceSha256", /raw executable.*external SHA-256/ ],
    ], ([ field, pattern ]) => assertPackingRejected(f, { ...options, [field]: "0".repeat(64) }, pattern));
  });
  test("selected target, entrypoint flags and transported producer bytes are re-admitted", t => {
    const f = packingFixture(t), options = f.options(); options.target = "win32";
    assertPackingRejected(f, options);
    options.target = "linux";
    fs.appendFileSync(f.producerReceiptPath, "tampered\n");
    assertPackingRejected(f, options, /producer receipt differs/);
    fs.copyFileSync(f.originalProducer, f.producerReceiptPath);
    f.entry.publicationQualified = true; f.writeEntry(); options.entrypointSha256 = fileHash(f.entrypointPath);
    assertPackingRejected(f, options, /build-only candidate/);
  });
  test("relocated source packs once, chains the raw handoff and remains packageable", { skip: process.platform !== "linux" }, t => {
    const f = packingFixture(t), beforeEntry = fileHash(f.entrypointPath), beforeSource = fileHash(f.sourcePath), options = f.options(),
      packed = packNativeEntrypoint(options, f.packSpawn), entry = readJson(packed.entrypoint),
      packReceiptPath = path.join(f.output, "result.json"), packReceipt = readJson(packReceiptPath);
    assert.equal(f.calls.length, 3); assert.equal(fileHash(f.entrypointPath), beforeEntry); assert.equal(fileHash(f.sourcePath), beforeSource);
    assert.deepEqual(entry.sourceEntrypoint, { path: f.entrypointPath, sha256: beforeEntry });
    assert.deepEqual(entry.source, { path: f.sourcePath, bytes: fs.statSync(f.sourcePath).size, sha256: beforeSource });
    assert.deepEqual(entry.producerReceipt, { path: f.producerReceiptPath, sha256: f.producerHash });
    assert.deepEqual(entry.packingReceipt, { path: packReceiptPath, sha256: fileHash(packReceiptPath) });
    assertFields(entry, { target: "linux", version: 1, buildOnly: true, publicationQualified: false });
    assert.deepEqual(entry.artifact, packReceipt.artifact); assert.equal(entry.artifact.path, path.join(f.output, "mom"));
    assert.equal(packReceipt.source.sha256, beforeSource); assert.equal(packReceipt.tool.sha256, options.upxSha256);

    const cmake = writeFile(path.join(f.root, "cmake"), "fixture CMake archiver\n");
    const notice = writeFile(path.join(f.root, "notices/THIRD-PARTY-NOTICES.txt"), "Reviewed notice fixture.\n", 0o644);
    const packageDirectory = path.join(f.root, "package"), members = [ "mom", "THIRD-PARTY-NOTICES.txt" ];
    const { spawn: packageSpawn } = archiveTool(packed.artifact.path, notice, cmake, { staged: true });
    const result = packageNativeRelease(packed.entrypoint, cmake, "0.9.4", packageSpawn, { output: packageDirectory, notices: notice });
    assert.deepEqual(result.members, members);
    assert.equal(result.entryHash, packed.entryHash); assert.equal(result.executable.sha256, packed.artifact.sha256);
    assert.equal(path.basename(result.archive.path), "mom-v0.9.4-lin.tgz");
    assert.equal(fs.existsSync(path.join(packageDirectory, "native-package.json")), true);
  });
  test("the existing source-build API and explicit native CLI selection remain available", () => {
    assert.equal(typeof buildNativeArtifact, "function");
    assert.deepEqual(nativeReleaseArguments([ "--native", "/sdk.json", "/output" ], {}), [ "--native", "/sdk.json", "/output" ]);
  });
});

test.describe("Native source-build SDK descriptor admission", () => {
  test("complete SDK describes exactly every maintained compiler", () => { assert.equal(nativeSdkConfig(configuration(), repo).keys.length, 5); });
  test("Linux GPU components bind every profile to its producer, factory and object", t => {
    const sdk = configuration(), backends = new Map([[ "acpp-cuda", "cuda" ], [ "acpp-hip", "hip" ]]);
    for (const [ key, profile ] of Object.entries(sdk.gpu)) {
      const backend = backends.get(key), script = backend ? "native-gpu-build.js" : "build-native-gpu.js",
        factory = "mom_native_gpu_" + key.replaceAll("-", "_"), object = __filename;
      for (const record of [{ factory, object }, { factory: "mom_native_gpu_other", object }, null,
        { factory, object: 1 }, { factory, object: "relative" }]) {
        const ci = record?.factory !== "mom_native_gpu_other";
        const failure = ci ? /Native GPU factory producer receipt is incomplete/ : /Unexpected built native GPU/;
        checkComponent(t, sdk, key, {
          script, args: profile.args, ci, publish: () => ({ record, object }),
          env: { [backend ? "MOM_AOT_SYCL_BACKEND" : "MOM_AOT_DPCPP_PROFILE"]: backend || key, MOM_AOT_BUILD_ONLY: "1" },
          reject: record?.object === object && record.factory === factory ? null : failure,
        });
      }
    }
    Reflect.deleteProperty(sdk.gpu, "oneapi");
    assert.throws(() => buildLinuxComponent(sdk, "oneapi", "", {}, undefined, { ci: true }),
      /Admitted SDK descriptor is missing the selected GPU factory: oneapi/);
  });

  test("Linux Core admits only a portable GPU receipt bound to the produced archive", t => {
    const sdk = configuration();
    for (const invalid of [ undefined, null, { portable: false }, { gpu: false }, { objectSha256: "0".repeat(64) }]) {
      checkComponent(t, sdk, "core", {
        script: "build-native-core.js", args: [ path.join("/sdk/io", "include") ],
        publish: directory => {
          const object = writeFile(path.join(directory, "cpu-core.a"), "fixture");
          const valid = { portable: true, gpu: true, objectSha256: fileHash(object) };
          return { object, record: invalid === null ? null : { ...valid, ...invalid }};
        },
        reject: invalid === undefined ? null : /original portable Core receipt/,
      });
    }
  });
  testRows("Core names its compilers by absolute path", [{}, { CC: "icx", CXX: "/sdk/icpx" }, { CC: "/sdk/icx" }], (env) => {
    const c = configuration(); c.cpu.env = env; assert.throws(() => nativeSdkConfig(c, repo), /roots/);
  });
  test("a DPC++ component selector is optional but must be an explicit absolute root", () => {
    const c = configuration(); Object.assign(c.sdk, { dpcppComponent: "/sdk/component" }); assert.ok(nativeSdkConfig(c, repo));
    Object.assign(c.sdk, { dpcppComponent: "relative" }); assert.throws(() => nativeSdkConfig(c, repo), /descriptor/);
  });
  rejectChanges(configuration, c => nativeSdkConfig(c, repo), [
    [ "unknown SDK versions fail before any compiler", /descriptor/, c => { c.version = 2; } ],
    [ "a missing compiler cannot silently narrow the release", /every maintained/, c => { delete c.gpu["acpp-hip"]; } ],
    [ "unrecognized extra profiles are rejected", /every maintained/, c => { c.gpu.unknown = { args: []}; } ],
    [ "SDK link descriptors cannot carry prebuilt application objects", /descriptor/, c => { c.sdk.objects = []; } ],
    [ "SDK templates cannot carry old factory receipts", /descriptor/, c => { c.sdk.receipts = []; } ],
    [ "profile SDK root counts follow the actual producer", /source roots/, c => c.gpu.oneapi.args.push("/unexpected") ],
    [ "relative SDK roots cannot resolve through an incidental cwd", /source roots/, c => { c.gpu.dpcpp.args[0] = "relative"; } ],
    [ "runner prefixes require an explicit absolute executable", /runner/, c => { c.cpu.runner = [ "relative" ]; } ],
    [ "SDK environment values cannot inject NUL tokens", /environment/, c => { c.cpu.env = { SDK: "bad\0value" }; } ],
    [ "controller SDK roots are absolute too", /roots/, c => { c.controller.openssl = "relative"; } ],
    [ "CUDA image selection requires a source-admitted image bundle", /admitted sdkSources.cudaImages/,
      c => Object.assign(c.gpu["dpcpp"], { env: { MOM_AOT_CUDA_IMAGES: "/sdk/cuda-images.inc" }}) ],
    [ "native releases cannot silently find libuv/zlib through the build host", /roots/, c => Reflect.deleteProperty(c.controller, "io") ],
  ]);
  test("control and oversized output paths are refused", () => { assert.equal(absolutePath("/tmp/a\n"), false); assert.equal(absolutePath("/" + "x".repeat(4096)), false); });
  test("malformed descriptors never create the output directory", { skip: process.platform !== "linux" }, t => {
    const root = tempDir(t, "mom-native-release-"), file = path.join(root, "sdk.json"), output = path.join(root, "output");
    fs.writeFileSync(file, "{}"); assert.throws(() => buildNativeRelease(file, output), /descriptor/); assert.equal(fs.existsSync(output), false);
  });
  test("existing artifacts are never overwritten", { skip: process.platform !== "linux" }, t => {
    const root = tempDir(t, "mom-native-release-"); assert.throws(() => buildNativeRelease(path.join(root, "missing.json"), root), /new absolute/);
  });
  test("outputs cannot contaminate maintained source inventories", { skip: process.platform !== "linux" }, () => {
    assert.throws(() => buildNativeRelease("/missing/sdk.json", path.join(repo, "native/new-build-output")), /maintained source tree/);
  });
  test("npm native-mode arity fails before SDK or compiler access", () => {
    expectRun(process.execPath, [ path.join(repo, "scripts/build-release.js"), "--native" ],
      { status: 1, stdout: "", stderr: /Usage: npm run build:release -- --native/, timeout: 10000 });
  });
});

test.describe("Parallel native component assembly admission", () => {
  function config() { const c = configuration(); return { ...c, components: { core: "/components/cpu-core.a", gpu: Object.fromEntries(Object.keys(c.gpu).map(key => [ key, "/components/" + key + "/result.json" ])) }}; }

  function fixture(t) {
    const root = tempDir(t, "mom-native-release-"), core = path.join(root, "cpu-core.a"), object = path.join(root, "gpu.o"), receipt = path.join(root, "result.json");
    fs.writeFileSync(core, "!<arch>\n"); fs.writeFileSync(object, "object");
    const cpu = { gpu: true, portable: true, objectSha256: fileHash(core),
      sourceState: nativeSourceInputs(repo, "cpu") };
    const gpu = { factory: "mom_native_gpu_oneapi", object, objectSha256: fileHash(object), sourceState: nativeSourceInputs(repo, "gpu") };
    const save = () => { fs.writeFileSync(path.join(root, "inputs.json"), JSON.stringify(cpu)); fs.writeFileSync(receipt, JSON.stringify(gpu)); };
    save();
    const components = { core, gpu: { oneapi: receipt }}, sdk = configuration().sdk;
    return { root, core, object, receipt, cpu, gpu, save, invoke: () => nativeReleaseComponents(components, [ "oneapi" ], sdk, repo) };
  }
  test("a complete explicit component set preserves every maintained profile", () => { assert.equal(nativeSdkConfig(config(), repo).keys.length, 5); });
  rejectChanges(config, c => nativeSdkConfig(c, repo), [
    [ "partial GPU component sets cannot narrow the final release", /every GPU profile/, c => { delete c.components.gpu["dpcpp"]; } ],
    [ "unknown component profiles fail before file access", /every GPU profile/, c => { c.components.gpu["other"] = "/extra.json"; } ],
    [ "relative component paths cannot depend on the assembly working directory", /explicit Core/,
      c => { c.components.core = "relative.a"; } ],
    [ "extra component controls cannot bypass receipt admission", /explicit Core/, c => Object.assign(c.components, { trust: true }) ],
  ]);
  test("existing source receipts are consumed without being rewritten", t => {
    const f = fixture(t), before = fileHash(f.receipt), r = f.invoke();
    assert.equal(r.provenance.portableCore, true); assert.equal(r.hashes[f.receipt], before); assert.equal(fileHash(f.receipt), before);
    assert.deepEqual(r.objects, [{ object: f.object }]); assert.equal(r.core, f.core);
  });
  test("CUDA component receipts must bind the admitted image include and sidecar", t => {
    const f = fixture(t), bundle = path.join(f.root, "cuda-images.inc"), sidecar = bundle + ".json";
    fs.writeFileSync(bundle, "image include"); fs.writeFileSync(sidecar, "image sidecar");
    const imageInputs = { [bundle]: fileHash(bundle), [sidecar]: fileHash(sidecar) };
    const gpuRecord = f.gpu;
    f.gpu.factory = "mom_native_gpu_dpcpp"; gpuRecord["sdkInputs"] = { ...imageInputs }; gpuRecord["cudaImages"] = bundle; f.save();
    const secondObject = path.join(f.root, "cuda-second.o"), secondReceipt = path.join(f.root, "cuda-second.json");
    // AdaptiveCpp admission inspects its embedded HCF even when CUDA images are shared.
    fs.writeFileSync(secondObject, Buffer.concat([ Buffer.from(
      "object-id=123\ngenerator=hipSYCL SSCP\nstart=0\nsize=4\n__acpp_hcf_binary_appendix"),
    Buffer.from([ 0x42, 0x43, 0xc0, 0xde ]) ]));
    fs.writeFileSync(secondReceipt, JSON.stringify({ ...f.gpu, factory: "mom_native_gpu_acpp_cuda", object: secondObject, objectSha256: fileHash(secondObject) }));
    const components = { core: f.core, gpu: { dpcpp: f.receipt, "acpp-cuda": secondReceipt }}, sdk = configuration().sdk, keys = [ "dpcpp", "acpp-cuda" ];
    const reader = (file, selectedRepo) => {
      assert.equal(file, bundle); assert.equal(selectedRepo, repo); return { files: imageInputs };
    };
    assert.doesNotThrow(() => nativeReleaseComponents(components, keys, sdk, repo, imageInputs, reader));
    assert.throws(() => nativeReleaseComponents(components, keys, sdk, repo), /matching shared application image bundle/);
    const recordedInputs = gpuRecord["sdkInputs"];
    for (const file of [ bundle, sidecar ]) {
      delete recordedInputs[file]; f.save();
      assert.throws(() => nativeReleaseComponents(components, keys, sdk, repo, imageInputs, reader), /does not bind/);
      recordedInputs[file] = fileHash(file);
    }
  });
  rejectChanges(fixture, f => f.invoke(), [
    [ "host-specific Core objects are refused even when their source hash matches", /portable Core/,
      f => { f.cpu.portable = false; f.save(); } ],
    [ "stale source recipes request an actual rebuild instead of a restamp", /source inputs are stale/,
      f => { f.gpu.sourceState.graph["scripts/build-native-release.js"] = "0".repeat(64); f.save(); } ],
    [ "modified source-bound objects cannot enter assembly", /object differs/, f => fs.writeFileSync(f.object, "modified") ],
    [ "a receipt cannot substitute another factory", /assembled GPU factory/, f => { f.gpu.factory = "mom_native_gpu_dpcpp"; f.save(); } ],
  ]);
  test("component continuity covers Core, receipts and object bytes", t => {
    const f = fixture(t), r = f.invoke();
    assert.deepEqual(Object.keys(r.hashes).sort(), [ f.core, f.object, f.receipt, path.join(f.root, "inputs.json") ].sort());
  });
});

function sdkFixture(t) {
  const root = tempDir(t, "mom-native-release-"), c = configuration();
  const put = (name, data = "!<arch>\n") => writeFile(path.join(root, name), data);
  c.sdk.cxx = put("cxx", "compiler"); c.controller.cc = put("cc", "compiler"); c.controller.nvml = put("nvml.h", "header");
  return { root, c, put };
}

test.describe("Receipt-derived Linux SDK assembly", { skip: process.platform !== "linux" }, () => {
  /** Readers are separately tested against real producer schemas. These small admitted
   * values isolate assembly/order checks without a compiler, SDK, network or GPU. */
  function fixture(t) {
    const { root, c, put } = sdkFixture(t);
    // Every admitted cohort binds its own receipt and its exact set of files.
    const cohort = (receipt, files = [ receipt ]) => ({ receipt, receiptSha256: fileHash(receipt), files: fileHashes(files) });
    const notice = (component, file) => ({ component, ...binding(file) });
    const artifacts = files => Object.fromEntries(Object.entries(files).map(([ key, file ]) => [ key, fileHash(file) ]));
    const sources = { acpp: put("acpp.json", "{}"), hermes: put("hermes.json", "{}"), rocm: put("rocm.json", "{}"),
      nvrtc: put("nvrtc.json", "{}"), openmpSdk: path.join(root, "openmp-sdk"), zstd: path.join(root, "zstd-sdk") };
    const config = { ...c, sdkSources: sources };
    c.controller.io = path.join(root, "io");
    c.controller.openssl = path.join(root, "openssl-sdk");
    const io = writeFiles(c.controller.io, {
      "lib/libz.a": "!<arch>\n", "lib/libuv.a": "!<arch>\n", "include/uv.h": "uv",
      "include/zlib.h": "zlib", "include/zconf.h": "zconf",
    });
    writeJson(path.join(c.controller.io, "result.json"), {
      version: 1, target: "linux", pins: ioPins, buildOnly: true, sysroot, artifacts: artifacts(io),
    });
    const ompReceipt = put("openmp-sdk/result.json", "{}"), openmpArchive = put("openmp-sdk/sdk/libomp.a");
    const license = put("openmp-sdk/source/openmp/LICENSE.TXT", "LLVM OpenMP license fixture\n");
    const openmp = { ...cohort(ompReceipt, [ ompReceipt, openmpArchive, license ]), archive: openmpArchive,
      notice: { ...fileBinding(license), path: "source/openmp/LICENSE.TXT" }};
    const zstdReceipt = put("zstd-sdk/result.json", "{}"), archive = put("zstd-sdk/lib/libzstd.a");
    const notices = [ notice("zstd LICENSE", put("zstd-sdk/source/LICENSE", "zstd license fixture\n")),
      notice("zstd COPYING", put("zstd-sdk/source/COPYING", "zstd COPYING fixture\n")) ];
    const zstd = { archive, notices, artifacts: artifacts({ "lib/libzstd.a": archive }),
      ...cohort(zstdReceipt, [ archive, put("zstd-sdk/build/static/libzstd.a"), zstdReceipt,
        put("zstd-input/zstd-1.5.7.tar.gz", "original source archive"), ...notices.map(n => n.path),
        put("zstd-sdk/source/lib/zstd.h", "zstd source"),
        ...[ "ar", "cc", "make", "mkdir", "tar" ].map(name => put("zstd-tools/" + name, "tool identity: " + name)) ]) };
    const sslReceipt = put("openssl-sdk/result.json", "{}"), sslLicense = put("openssl-sdk/source/LICENSE.txt", "OpenSSL license fixture\n");
    const ssl = writeFiles(c.controller.openssl, { "lib/libcrypto.a": "!<arch>\n", "lib/libssl.a": "!<arch>\n",
      "include/openssl/ssl.h": "OpenSSL header fixture\n", "bin/openssl": "OpenSSL CLI fixture\n" });
    const openssl = { ...cohort(sslReceipt, [ sslReceipt, sslLicense, ...Object.values(ssl) ]),
      include: path.join(c.controller.openssl, "include"), headers: path.join(c.controller.openssl, "include/openssl"),
      executable: ssl["bin/openssl"], libraries: [ ssl["lib/libcrypto.a"], ssl["lib/libssl.a"] ],
      artifacts: artifacts(ssl), notices: [ notice("OpenSSL LICENSE", sslLicense) ]};
    const original = put("system/libnuma.a"), staged = put("rocm/libnuma.a"), hip = put("rocm/libamdhip64.a");
    const libraries = [ put("runtime.a"), openmpArchive, original, hip, staged ], llvm = put("libLLVMFixture.a");
    const runtime = { ...cohort(sources.acpp, [ ...libraries, llvm ]), source: c.gpu["acpp-cuda"].args[0], backend: "cuda-hip",
      revision: "da2463e45aa90aa36306c45abcfc05b87de51bc6", cudaVersion: 12090, build: c.controller.build, cxx: c.sdk.cxx,
      libraries, links: [ "-lLLVMFixture", "-Wl,--whole-archive", hip, "-Wl,--no-whole-archive", "-lz", "-lzstd", "-ldl" ],
      resolvedLinks: { "-lLLVMFixture": llvm },
      pathBindings: { "/openmp/libomp.a": openmpArchive }, openmp,
      comgr: { archive: "/sdk/comgr.a", header: "/sdk/comgr.h", receipt: "/sdk/comgr.json", llvmVersion: "fixture",
        roots: { llvm: "/sdk/llvm", lld: "/sdk/lld", device: "/sdk/device" }, files: {}}};
    const hermes = { ...cohort(sources.hermes), source: c.controller.source, build: c.controller.build };
    const rocm = { ...cohort(sources.rocm, [ hip, staged ]), libraries: [ hip, staged ],
      comgr: runtime.comgr, numa: { original, staged }};
    const archives = [ put("nvrtc.a") ], nvrtc = { ...cohort(sources.nvrtc, archives), archives };
    const reader = (input, options, result) => (actual, received) => {
      assert.equal(actual, input);
      assert.deepEqual(received, options);
      return result;
    };
    const readers = {
      nativeStaticRuntimeInputs: reader(sources.acpp, { openmpSdkRoot: sources.openmpSdk }, runtime),
      nativeHermesInputs: () => hermes, nativeRocmHostInputs: () => rocm,
      nativeNvrtcInputs: reader(sources.nvrtc, { requireVendorProvenance: true }, nvrtc),
      nativeZstdInputs: sdkRoot => { assert.equal(sdkRoot, sources.zstd, "Unadmitted zstd SDK root"); return zstd; },
      nativeOpenSslInputs: reader(c.controller.openssl, "linux", openssl),
    };
    const invoke = overrides => nativeSdkSourceInputs(config, { ...readers, ...overrides });
    const captureLinks = overrides => nativeSdkLinkInputs(config, { ...readers, ...overrides });
    const selectImages = bundle => {
      for (const key of [ "dpcpp", "acpp-cuda" ]) { config.gpu[key].env = { MOM_AOT_CUDA_IMAGES: bundle }; }
    };
    /** Configure the alternative embedded-image cohort without admitting NVRTC archives. */
    function imageMode() {
      const bundle = put("cuda/cuda-images.inc", "embedded image include\n"), sidecar = writeFile(bundle + ".json", "{}\n");
      const imageFiles = fileHashes([ bundle, sidecar ]);
      config.sdkSources = { ...sources, cudaImages: bundle };
      delete config.sdkSources.nvrtc;
      selectImages(bundle);
      readers.nativeNvrtcInputs = () => { throw new Error("NVRTC reader must not run for embedded images"); };
      readers.cudaImageInputs = reader(bundle, repo, { files: imageFiles, manifest: {}});
      return { bundle, sidecar, imageFiles };
    }
    return { root, config, runtime, openmp, hermes, rocm, nvrtc, sources, zstd, openssl, put, llvm,
      readers, selectImages, imageMode, invoke, captureLinks };
  }
  const sdkTest = fixtureTests({}, fixture);
  sdkTest("accepts only a complete explicit source cohort distinct from GPU receipts", f => {
    assert.equal(nativeSdkConfig(f.config, repo).sdk.sdkSources, f.sources);
    const { openmpSdk, ...withoutOpenmp } = f.sources;
    assert.ok(openmpSdk);
    assertThrowsEach(sdkSources => nativeSdkConfig({ ...f.config, sdkSources }, repo), [
      {}, { ...f.sources, acpp: "relative" }, { ...f.sources, unused: "/other" },
      withoutOpenmp, { ...withoutOpenmp, openmpArchive: f.openmp.archive },
    ], /SDK sources/);
  });
  sdkTest("embedded CUDA images replace only NVRTC and preserve every other admitted archive", f => {
    const images = f.imageMode(), extra = f.put("application-extra.a");
    f.config.sdk.libraries.push(extra);
    assert.equal(nativeSdkConfig(f.config, repo).sdk.sdkSources, f.config["sdkSources"]);
    const result = f.invoke();
    assert.deepEqual(result.libraries, [ f.runtime.libraries[0], f.openmp.archive, ...f.rocm.libraries, extra ]);
    assert.ok(!result.libraries.includes(f.nvrtc.archives[0] || ""));
    assertFields(result.hashes, images.imageFiles);
    assert.deepEqual(result.receipts.cudaImages, { path: images.sidecar, sha256: images.imageFiles[images.sidecar] });
  });
  const rejectNvrtc = (name, mutate) => sdkTest(name, f => {
    f.imageMode();
    mutate(f);
    assert.throws(f.invoke, /static NVRTC archives/);
  });
  rejectNvrtc("embedded CUDA images reject a leftover static NVRTC archive",
    f => f.config.sdk.libraries.push(f.put("sdk/libnvrtc_static.a")));
  for (const token of [ "-lnvrtc_static", "-l:libnvrtc-builtins_static.a", "-Wl,--whole-archive,/sdk/libnvptxcompiler_static.a,--no-whole-archive" ]) {
    rejectNvrtc("image-only SDK links reject hidden NVRTC (" + token + ")", f => f.config.sdk.links.push(token));
    rejectNvrtc("image-only runtime closure rejects hidden NVRTC (" + token + ")", f => f.runtime.links.push(token));
  }
  sdkTest("image mode requires the same bundle on both CUDA-bearing profiles", f => {
    const images = f.imageMode();
    Object.assign(f.config.gpu["acpp-cuda"], { env: {}});
    assert.throws(() => nativeSdkConfig(f.config, repo), /dpcpp and acpp-cuda/);
    Object.assign(f.config.gpu["acpp-cuda"], { env: { MOM_AOT_CUDA_IMAGES: images.bundle + ".other" }});
    assert.throws(() => nativeSdkConfig(f.config, repo), /dpcpp and acpp-cuda/);
  });
  sdkTest("a CUDA image selector cannot mix with source-composed NVRTC", f => {
    const bundle = f.put("cuda/mixed.inc", "images");
    f.selectImages(bundle);
    assert.throws(() => nativeSdkConfig(f.config, repo), /sdkSources.cudaImages/);
    f.config["sdkSources"] = { ...f.sources, cudaImages: bundle };
    assert.throws(() => nativeSdkConfig(f.config, repo), /SDK sources/);
  });
  sdkTest("CUDA image inputs are rechecked after admission", f => {
    const images = f.imageMode();
    const cudaImageInputs = (...args) => {
      const admitted = f.readers.cudaImageInputs(...args);
      fs.appendFileSync(images.bundle, "tampered after admission");
      return admitted;
    };
    assert.throws(() => f.invoke({ cudaImageInputs }), /current include and sidecar/);
  });
  test("invalid image profile selection fails before creating release output", { skip: process.platform !== "linux" }, t => {
    const f = fixture(t), images = f.imageMode(), configFile = path.join(f.root, "image-sdk.json"), output = path.join(f.root, "output");
    Object.assign(f.config.gpu["acpp-cuda"], { env: {}});
    fs.writeFileSync(configFile, JSON.stringify(f.config));
    assert.throws(() => buildNativeRelease(configFile, output), /dpcpp and acpp-cuda/);
    assert.equal(fs.existsSync(output), false);
    assert.ok(images.bundle);
  });
  sdkTest("derives library order from the producer and removes only its proven NUMA duplicate", f => {
    const result = f.invoke();
    assert.deepEqual(result.libraries, [ f.runtime.libraries[0], f.openmp.archive, ...f.rocm.libraries, ...f.nvrtc.archives ]);
    assert.ok(!result.libraries.includes(f.rocm.numa.original));
  });
  sdkTest("projects only admitted OpenMP, zstd and OpenSSL bodies into final link hashes", f => {
    const result = f.captureLinks(), receipt = path.join(f.root, "openssl-sdk/result.json");
    const expected = (component, relative) => ({ component, ...binding(path.join(f.root, relative)) });
    assert.deepEqual(result.noticeSources, [
      expected("LLVM OpenMP runtime", "openmp-sdk/source/openmp/LICENSE.TXT"),
      expected("zstd LICENSE", "zstd-sdk/source/LICENSE"), expected("zstd COPYING", "zstd-sdk/source/COPYING"),
      expected("OpenSSL LICENSE", "openssl-sdk/source/LICENSE.txt"),
    ]);
    assert.equal(result.sources?.openssl?.path, receipt);
    const selected = [ "lib/libssl.a", "lib/libcrypto.a", "include/openssl/ssl.h" ];
    assertFields(result.hashes, fileHashes([ ...result.noticeSources.map(row => row.path), receipt,
      ...selected.map(name => path.join(f.root, "openssl-sdk", name)) ]));
  });
  sdkTest("missing or wrong selected notice rows fail closed", f => {
    const badHash = "0".repeat(64);
    for (const [ reader, input, pattern ] of [
      [ "nativeZstdInputs", f.zstd, /zstd notice rows/ ], [ "nativeOpenSslInputs", f.openssl, /OpenSSL notice rows/ ],
    ]) {
      const [ first, ...rest ] = input.notices;
      const cases = [[], [{ ...first, sha256: badHash }, ...rest ]];
      if (input === f.openssl) { cases.push([{ ...first, path: path.join(f.root, "unselected-license.txt") }]); }
      assertThrowsEach(notices => f.invoke({ [reader]: () => ({ ...input, notices }) }), cases, pattern);
    }
    const files = { ...f.openssl.files }, libraries = [ path.join(f.config.controller.openssl, "lib/libcrypto.a"), f.put("openssl-sdk/lib/libother.a") ];
    delete files[f.openssl.libraries[0]];
    assertThrowsEach(changes => f.invoke({ nativeOpenSslInputs: () => ({ ...f.openssl, ...changes }) }), [
      [{ libraries }, /controller link inputs/ ], [{ files }, /omit a controller-selected static archive/ ],
    ]);
    const nativeStaticRuntimeInputs = () => ({ ...f.runtime, openmp: { ...f.openmp, notice: undefined }});
    assert.throws(() => f.invoke({ nativeStaticRuntimeInputs }), /OpenMP notice/);
  });
  test("source bodies and OpenSSL receipt cannot change after their readers return", t => {
    for (const [ relative, pattern ] of [
      [ "source/LICENSE.txt", /absent from admitted link hashes/ ], [ "result.json", /changed during assembly/ ],
    ]) {
      const f = fixture(t), file = path.join(f.root, "openssl-sdk", relative);
      const nativeOpenSslInputs = () => { fs.appendFileSync(file, "changed\n"); return f.openssl; };
      assert.throws(() => f.captureLinks({ nativeOpenSslInputs }), pattern);
    }
  });
  sdkTest("preserves static groups and substitutes exact bound LLVM and compression archives", f => {
    const result = f.invoke();
    assert.deepEqual(result.links, [ f.llvm, "-Wl,--whole-archive", f.rocm.libraries[0], "-Wl,--no-whole-archive",
      path.join(f.config.controller.io, "lib/libz.a"), f.zstd.archive, "-ldl" ]);
  });
  sdkTest("source-reader injection cannot omit zstd or OpenSSL receipt admission", f => {
    for (const name of [ "nativeZstdInputs", "nativeOpenSslInputs" ]) {
      const readers = { ...f.readers };
      Reflect.deleteProperty(readers, name);
      assert.throws(() => nativeSdkSourceInputs(f.config, readers), /require zstd and OpenSSL receipt admission/, name);
    }
  });
  sdkTest("final source closure requires the admitted OpenMP path to be the actual ACPP library", f => {
    const ambient = f.put("ambient/libomp.a");
    f.runtime.pathBindings["/openmp/libomp.a"] = ambient;
    assert.throws(f.invoke, /does not resolve ACPP's OpenMP input to the admitted SDK archive/);
    f.runtime.pathBindings["/openmp/libomp.a"] = f.openmp.archive;
    f.runtime.libraries = f.runtime.libraries.filter(file => file !== f.openmp.archive);
    assert.throws(f.invoke, /does not resolve ACPP's OpenMP input to the admitted SDK archive/);
  });
  sdkTest("source composer accepts an admitted canonical OpenMP archive without a container alias", f => {
    f.runtime.pathBindings = {};
    f.runtime.links.push(f.openmp.archive);
    const result = f.invoke();
    assert.ok(result.libraries.includes(f.openmp.archive));
    assert.ok(result.links.includes(f.openmp.archive));
    assert.equal(result.hashes[f.openmp.archive], f.openmp.files[f.openmp.archive]);
    assert.deepEqual(result.receipts["openmp"], { path: f.openmp.receipt, sha256: f.openmp.receiptSha256 });
  });
  sdkTest("keeps application linker controls before the closure and other additions after it", f => {
    f.config.sdk.links = [ "-Wl,--threads=2", "-Wl,-T,/app/constructors.ld" ];
    assert.equal(f.invoke().links[0], "-Wl,--threads=2");
    assert.equal(f.invoke().links.at(-1), "-Wl,-T,/app/constructors.ld");
  });
  sdkTest("retains all source receipt and dependency hashes for final continuity checks", f => {
    const result = f.invoke();
    const io = [ "result.json", "include/uv.h", "include/zlib.h", "include/zconf.h" ];
    const files = [ f.sources.acpp, f.sources.hermes, f.sources.rocm, f.sources.nvrtc, ...f.runtime.libraries,
      f.openmp.receipt, f.openmp.archive, ...io.map(name => path.join(f.config.controller.io, name)) ];
    assertFields(result.hashes, fileHashes(files));
    assertFields(result.hashes, f.zstd.files);
    assert.deepEqual(Object.keys(result.receipts).sort(), [ "acpp", "hermes", "nvrtc", "openmp", "openssl", "rocm", "zstd" ]);
    assert.deepEqual(result.receipts["openmp"], { path: f.openmp.receipt, sha256: f.openmp.receiptSha256 });
    const opensslReceipt = path.join(f.config.controller.openssl, "result.json");
    assert.deepEqual(result.receipts["openssl"], { path: opensslReceipt, sha256: fileHash(opensslReceipt) });
  });
  sdkTest("does not refresh admitted I/O hashes after a file swap during link planning", (f, t) => {
    const zlib = path.join(f.config.controller.io, "lib/libz.a"), receipt = path.join(f.config.controller.io, "result.json"),
      expected = fileHashes([ zlib, receipt ]);
    let changed = false;
    mockFileOpen(t, f.zstd.archive, open => {
      const fd = open();
      changed = true;
      fs.appendFileSync(zlib, "changed");
      fs.appendFileSync(receipt, "\n");
      return fd;
    });
    const result = f.invoke(); assert.equal(changed, true);
    for (const [ file, hash ] of Object.entries(expected)) { assert.equal(result.hashes[file], hash); assert.notEqual(hash, fileHash(file)); }
  });
  sdkTest("does not delete unrelated same-basename application archives", f => {
    const other = f.put("other/libnuma.a"); f.config.sdk.libraries.push(other); assert.ok(f.invoke().libraries.includes(other));
  });
  rejectChanges(fixture, f => f.invoke(), [
    [ "raw zstd archives are not accepted as source SDK descriptors", /producer-admitted SDK root, not a raw archive/,
      f => { f.config.sdkSources.zstd = f.zstd.archive; } ],
    [ "rejects manual archive duplication instead of silently deduplicating by basename", /duplicated/,
      f => f.config.sdk.libraries.push(f.rocm.libraries[0]) ],
    [ "rejects conflicting SDK dependency hashes", /Conflicting/, f => { f.rocm.files[f.rocm.libraries[0] || ""] = "0".repeat(64); } ],
    [ "rejects a Hermes checkout not used by the controller", /selected controller/, f => { f.hermes.source = "/other/hermes"; } ],
    [ "requires the combined CUDA and HIP runtime", /CUDA\/HIP runtime cohort/, f => { f.runtime.backend = "cuda"; } ],
    [ "requires the same source and COMGR selection", /runtime cohort/,
      f => { f.runtime.comgr = { ...f.runtime.comgr, receipt: "/other/comgr.json" }; } ],
    [ "rejects a missing staged ROCm library", /runtime cohort/,
      f => { f.runtime.libraries = f.runtime.libraries.filter(file => file !== f.rocm.numa.staged); } ],
    [ "rejects a shared or thin compression archive", /admitted static zstd SDK archive/,
      f => fs.writeFileSync(f.zstd.archive, "!<thin>\n") ],
  ]);
  test("low-level explicit SDK probes stay unchanged without source selectors", () => {
    const c = configuration(), result = nativeSdkSourceInputs(c); assert.equal(result.libraries, c.sdk.libraries); assert.equal(result.links, c.sdk.links);
  });
  sdkTest("CLI exports path helpers before lazy SDK readers load original producer modules", f => {
    const config = path.join(f.root, "config.json"), preload = path.join(f.root, "preload.cjs");
    fs.writeFileSync(config, JSON.stringify(f.config));
    fs.writeFileSync(preload, `const Module=require('module'),original=Module._load;
Module._load=function(name,parent,main){
if(name==='./build-native-io' && parent?.filename.endsWith('build-native-release.js'))return {nativeIoInputs(){return {}}};
if(name==='./native-release-sdk-inputs')return {nativeStaticRuntimeInputs(){
 const r=require(${JSON.stringify(path.join(repo, "scripts/build-native-release.js"))});
 if(typeof r.absolutePath!=='function')throw Error('CLI_HELPERS_NOT_EXPORTED');
 require(${JSON.stringify(path.join(repo, "scripts/build-native-sycl-sdk.js"))});
 throw Error('CLI_SDK_READER_REACHED');}};
return original.apply(this,arguments);};\n`);
    const result = expectRun(process.execPath, [ "--require", preload, path.join(repo, "scripts/build-native-release.js"), config,
      path.join(f.root, "output") ], { timeout: 10000, status: 1, stderr: /CLI_SDK_READER_REACHED/ });
    assert.doesNotMatch(result.stderr, /CLI_HELPERS_NOT_EXPORTED|circular dependency/);
    assert.equal(fs.existsSync(path.join(f.root, "output")), false);
  });
});

test.describe("Native SDK link files are explicit and content-bound", () => {
  function fixture(t) {
    const { root, c, put } = sdkFixture(t);
    c.sdk.links = [ "-L", root, "-lLLVMFixture" ]; put("libLLVMFixture.a", "!<arch>\n");
    return { root, c, put, capture: () => nativeSdkLinkInputs(c) };
  }
  test("SDK short names resolve to exact archive paths", t => { const f = fixture(t), r = f.capture(); assert.equal(r.links[2], path.join(f.root, "libLLVMFixture.a")); });
  test("explicit SDK archives participate in the hash receipt", t => { const f = fixture(t), file = f.put("explicit.a", "!<arch>\n"); f.c.sdk.libraries.push(file); assert.ok(f.capture().hashes[file]); });
  test("linker scripts participate in the hash receipt", t => { const f = fixture(t), file = f.put("script.ld", "SECTIONS {}"); f.c.sdk.links.push("-Wl,-T," + file); assert.ok(f.capture().hashes[file]); });
  test("SDK object changes alter the content receipt", t => { const f = fixture(t), file = f.put("compiler.o", "before"); f.c.sdk.sdkObjects.push({ object: file }); const before = f.capture(); f.put("compiler.o", "after"); assert.notEqual(f.capture().hashes[file], before.hashes[file]); });
  test("repeated SDK objects fail before costly compilation instead of a final duplicate-symbol link", t => {
    const f = fixture(t), file = f.put("compiler.o", "fixture"); f.c.sdk.sdkObjects.push({ object: file }, { object: file }); assert.throws(f.capture, /duplicated/);
  });
  test("SDK activation wrapper bytes are pinned too", t => { const f = fixture(t), file = f.put("runner", "activate SDK"); Object.assign(f.c.cpu, { runner: [ file ]}); assert.ok(f.capture().hashes[file]); });
  rejectChanges(fixture, f => f.capture(), [
    [ "missing named archives fail before compilation", /Missing static/, f => f.c.sdk.links.push("-lMissing") ],
    [ "relative SDK search roots cannot depend on cwd", /search root/, f => { f.c.sdk.links = [ "-Lrelative" ]; } ],
    [ "a missing -L value is rejected", /search root/, f => { f.c.sdk.links = [ "-L" ]; } ],
    [ "SDK library names cannot traverse the search roots", /library name/, f => f.c.sdk.links.push("-l../outside") ],
    [ "shared or thin libraries cannot replace static SDK archives", /static archive/, f => f.put("libLLVMFixture.a", "!<thin>\n") ],
  ]);
  test("OS and compiler support lookup remains owned by the baseline toolchain", t => { const f = fixture(t); f.c.sdk.links.push("-ldl", "-lm", "-lstdc++fs"); assert.deepEqual(f.capture().links.slice(-3), [ "-ldl", "-lm", "-lstdc++fs" ]); });
  test("directories are not recorded as opaque file hashes", t => { const f = fixture(t), r = f.capture(); assert.equal(r.hashes[f.root], undefined); });
  test("assembly preserves the C++ driver name through the actual manifest and link", { skip: process.platform !== "linux" }, t => {
    const found = spawnSync("sh", [ "-c", "command -v clang++ || command -v clang++-21 || command -v clang++-20" ], { encoding: "utf8", timeout: 5000 });
    if (found.status !== 0) { t.skip("Clang C++ driver unavailable"); return; }
    const output = tempDir(t, "mom-native-release-"), c = configuration(); c.sdk.cxx = found.stdout.trim();
    const source = fs.readFileSync(path.join(repo, "scripts/build-native-release.js"), "utf8");
    const alias = source.indexOf("  for (const [name, target]"), manifest = source.indexOf('  const manifest = path.join(output, "gpu-inputs.json");');
    const end = source.indexOf("\n  node({ ...sdk.controller", manifest);
    assert.ok(manifest >= 0 && end > manifest);
    const imageFiles = { [path.join(output, "cuda-images.inc")]: "a".repeat(64), [path.join(output, "cuda-images.inc.json")]: "b".repeat(64) };
    const file = runInNewContext(source.slice(alias >= 0 ? alias : manifest, end) + "\nmanifest;",
      { fs, path, writeJsonExclusive, output, sdk: c, sdkInputs: { cudaImageInputs: imageFiles }, objects: [], receipts: []});
    const selected = readJson(file);
    assert.deepEqual(selected.cudaImageInputs, imageFiles, "The application must receive the admitted image hashes, not merely its compiler objects");
    const input = path.join(output, "source.cpp");
    fs.writeFileSync(input, "#include <string>\nint main(int argc, char **argv) { return std::string(argv[0]).size() < static_cast<unsigned>(argc); }\n");
    expectRun(selected.cxx, [ input, "-o", path.join(output, "linked") ], { timeout: 30000 });
    assert.equal(selected.cxx, c.sdk.cxx, "Compiler argv[0] must preserve the selected SDK driver, not a renamed alias");
  });
});

test.describe("Native release and SDK stages share the portable release policy", () => {
  for (const [ name, value ] of [[ "MOM_CPU_MARCH", "native" ], [ "MOM_DPCPP_IMPL", "custom" ],
    [ "MOM_COMBINED_TARGETS", "local" ], [ "MOM_LINUX_BUILD_PLAN_ONLY", "1" ], [ "MOM_FORCE_REBUILD", "yes" ]]) {
    test("inherited " + name + " fails before descriptor access or output mutation", { skip: process.platform !== "linux" }, t => {
      const root = tempDir(t, "mom-native-release-"), output = path.join(root, "output");
      assert.throws(() => buildNativeRelease(path.join(root, "missing.json"), output, { [name || ""]: value }), new RegExp(name || ""));
      assert.equal(fs.existsSync(output), false);
    });
    test("SDK " + name + " cannot bypass release admission", () => {
      const c = configuration(); Object.assign(c.controller, { env: { [name || ""]: value }});
      assert.throws(() => nativeSdkConfig(c, repo), new RegExp(name || ""));
    });
  }
  test("archive and native builders use the very same policy function", () => {
    assert.equal(require("../scripts/build-environment").releaseBuildEnvironment, require("../scripts/build-release").releaseBuildEnvironment);
  });
});

test.describe("Native build stages retain literal commands and bounded logging", () => {
  function stage(t, runner, result = { status: 0 }, logOutput = "") {
    const output = tempDir(t, "mom-native-release-"); fs.mkdirSync(path.join(output, "logs"));
    const calls = [];
    const fake = (command, args, options) => {
      calls.push({ command, args: [ ...(args || []) ], options: options || {}});
      const fd = options?.stdio?.[1]; if (typeof fd === "number") { fs.writeSync(fd, logOutput); }
      return result;
    };
    const invoke = () => {
      const log = console.log; console.log = () => undefined;
      try { nativeStage(runner, "/sdk/node", [ "literal;$(false)", "space name" ], { MOM_AOT_BUILD_ONLY: "0" }, repo, output, "fixture", fake); } finally { console.log = log; }
    };
    return { calls, output, invoke };
  }
  test("SDK runners receive tokens without a shell", t => { const f = stage(t, { runner: [ "/sdk/runner", "arg" ]}); f.invoke(); assert.equal(f.calls[0]?.command, "/sdk/runner"); assert.deepEqual(f.calls[0]?.args, [ "arg", "/sdk/node", "literal;$(false)", "space name" ]); assert.equal(f.calls[0]?.options.shell, undefined); });
  test("the normal path invokes the maintained command directly", t => { const f = stage(t, {}); f.invoke(); assert.equal(f.calls[0]?.command, "/sdk/node"); });
  testCases([
    [ "build-only mode cannot be disabled by inherited or profile environment", { MOM_AOT_BUILD_ONLY: "0" }, { MOM_AOT_BUILD_ONLY: "1" }],
    [ "SDK environments cannot disable the portable build profile",
      { MOM_PORTABLE_BUILD: "0", MOM_REUSE_BUILT_WORKER: "1" }, { MOM_PORTABLE_BUILD: "1", MOM_REUSE_BUILT_WORKER: "0" }],
    [ "a stage cannot narrow the release compiler or backend selection",
      { MOM_GPU_BACKEND: "intel", MOM_LINUX_BUILD_COMPILER: "oneapi" }, { MOM_GPU_BACKEND: "all", MOM_LINUX_BUILD_COMPILER: "all" }],
    [ "runner environment retains SDK activation data", { SDK: "/sdk" }, { SDK: "/sdk" }],
  ], (t, env, expected) => {
    const f = stage(t, { env });
    f.invoke();
    assert.equal(f.calls.length, 1);
    assertFields(f.calls[0].options.env, expected);
  });
  test("SDK host CPU overrides fail before spawn", t => { const f = stage(t, { env: { MOM_CPU_MARCH: "native" }}); assert.throws(f.invoke, /MOM_CPU_MARCH/); assert.equal(f.calls.length, 0); });
  test("output and stage identity are explicit to containment wrappers", t => { const f = stage(t, {}); f.invoke(); assert.equal(f.calls[0]?.options.env?.["MOM_NATIVE_BUILD_OUTPUT"], f.output); assert.equal(f.calls[0]?.options.env?.["MOM_NATIVE_BUILD_STAGE"], "fixture"); });
  test("compiler output uses a file descriptor, not a parent stdout buffer", t => { const f = stage(t, {}); f.invoke(); const stdio = f.calls[0]?.options.stdio || []; assert.equal(typeof stdio[1], "number"); assert.equal(f.calls[0]?.options.encoding, undefined); });
  test("a nonzero compiler result stops the lifecycle", t => { const f = stage(t, {}, { status: 1 }); assert.throws(f.invoke, /inspect.*before retrying/); assert.equal(f.calls.length, 1); });
  function failureDiagnostic(f, expected = /Native build failed/) {
    const errors = [], oldError = console.error;
    console.error = message => { errors.push(String(message)); };
    try { assert.throws(f.invoke, expected); } finally { console.error = oldError; }
    return errors.join("\n");
  }
  test("a failed compiler stage emits only a bounded tail while retaining its log and failure", t => {
    const output = "early compiler context\n" + "x".repeat(20000) + "\nlate compiler reason\n", f = stage(t, {}, { status: 2 }, output);
    const diagnostic = failureDiagnostic(f, /Native build failed: fixture; inspect .*fixture\.log before retrying/);
    assert.match(diagnostic, /exit 2, signal none/); assert.match(diagnostic, /late compiler reason/); assert.doesNotMatch(diagnostic, /early compiler context/);
    assert.ok(Buffer.byteLength(diagnostic) <= 17000); assert.equal(fs.readFileSync(path.join(f.output, "logs/fixture.log"), "utf8"), output);
    assert.equal(f.calls.length, 1);
  });
  testCases([
    [ "a compiler signal is unresolved even with status zero", { status: 0, signal: "SIGTERM" }, /exit 0, signal SIGTERM/ ],
    [ "a missing compiler returns a clear stage failure",
      { status: null, error: new Error("ENOENT") }, /exit null, signal none, error ENOENT/ ],
  ], (t, result, expected) => assert.match(failureDiagnostic(stage(t, {}, result)), expected));
  test("a stage cannot overwrite earlier diagnostic evidence", t => { const f = stage(t, {}); f.invoke(); assert.throws(f.invoke, /EEXIST/); assert.equal(f.calls.length, 1); });
  test("a failed controller command preserves its status and bounded compiler output", t => {
    const root = tempDir(t, "mom-native-release-"), log = path.join(root, "controller.log"), output = "early controller context\n" + "x".repeat(40000) + "\nactual compiler error\n";
    const cause = new Error("fixture spawn error"), result = { status: 2, stdout: output.slice(0, output.length - 24), stderr: "actual compiler error\n", error: cause };
    let calls = 0;
    const fake = () => { calls++; return result; };
    let failure;
    try { runNativeControllerCommand("fixture-compiler", [ "-c" ], log, 0, {}, root, fake); } catch (error) { failure = error; }
    assert.ok(failure instanceof Error); assert.match(failure.message, /exit 2/); assert.match(failure.message, /actual compiler error/);
    assert.doesNotMatch(failure.message, /early controller context/); assert.ok(Buffer.byteLength(failure.message) < 18000);
    assert.equal(fs.readFileSync(log, "utf8"), result.stdout + result.stderr); assert.equal(failure.cause, cause); assert.equal(calls, 1);
  });
  // Only the last edge has a diagnostic. The full per-object logs must survive even if Ninja
  // cannot report an exit status for individual commands.
  testCases([
    [ "a failed controller object compile keeps its full log and emits a bounded tail once",
      [ "gpu-dispatch" ], 2, "fixture compiler launch failure", "early object compiler context", "actual object compiler error" ],
    [ "a failed Ninja batch retains every object log and exposes a later edge error",
      [ "gpu-dispatch", "driver-library" ], null, "Ninja failed with status 1", "early edge context", "actual later compiler error" ],
  ], (t, names, status, cause, early, late) => {
    const root = tempDir(t, "mom-native-release-"), output = mkdir(path.join(root, "application"));
    const commands = names.map(name => {
      const object = path.join(output, name + ".o"), source = path.join(repo, "runtime", name + ".cpp");
      const args = status === null ? [] : [ "-c", source, "-o", object ];
      return { command: "/sdk/cxx", args, source, object, depfile: object + ".d", timeout: 120000,
        generatedInputs: [], log: path.join(output, name + ".log") };
    });
    const fullOutput = early + "\n" + "x".repeat(40000) + "\n" + late + "\n";
    const expectedLogs = names.map((_, i) => i === names.length - 1 ? fullOutput : "");
    const expectedObjects = commands.map(c => c.object);
    const objects = commands.map(({ object, depfile }, i) => ({ object, depfile, cacheHit: false, status,
      stdout: expectedLogs[i], stderr: "", error: cause,
      signal: null, objectSha256: null, depfileSha256: null }));
    const result = { objects, cacheRoot: path.join(root, "cache"), cacheHits: 0, cacheMisses: objects.length,
      ninja: "/usr/bin/ninja" };
    const calls = [], fake = options => { calls.push(options); return result; };
    const batch = { repo, output, namespace: "linux/controller/test", commands: commands.slice(), includeRoots: new Set([ "/sdk/include" ]) };
    assert.throws(() => flushLinuxObjectBatch(batch, fake), error => {
      assert.ok(error instanceof Error);
      if (status === 2) { assert.match(error.message, /Native Linux object compile failed \(exit 2, signal none\)/); }
      assert.match(error.message, new RegExp(late));
      assert.doesNotMatch(error.message, new RegExp(early));
      assert.ok(Buffer.byteLength(error.message) < 18000);
      assert.equal(error.cause, cause);
      return true;
    });
    for (const [ i, { log }] of commands.entries()) { assert.equal(fs.readFileSync(log, "utf8"), expectedLogs[i], log); }
    assert.equal(calls.length, 1);
    assertFields(calls[0], { commands, jobs: 1, finalize: true,
      liveObjects: expectedObjects, includeRoots: [ "/sdk/include" ]});
  });
});

test.describe("Native ELF strip payload boundaries", () => {
  const section = "  [ 1] .text PROGBITS 0000000000001000 001000 000008 00 AX 0 0 16\n",
    parsed = () => elfSections(section, () => "hash"), base = () => ({ sha256: "", bytes: 1, programHeaders: "layout", sections: parsed() });
  test("preserves wide section metadata, NOBITS, identical strip payloads, and regular-file bounds", t => {
    assertFields(parsed()[0], { section: ".text", sha256: "hash", flags: "AX" });
    assert.equal(elfSections(section.replace("PROGBITS", "NOBITS"), () => { throw new Error("unexpected"); })[0]?.sha256, null);
    const r = base(); verifyNativeStrip(r, r);
    const file = writeFile(path.join(tempDir(t, "mom-native-release-"), "file"), "123");
    assertThrowsEach(([ off, len ]) => elfRangeHash(file, off, len), [[ 0, 4 ], [ -1, 1 ]], /Invalid/);
  });
  test("rejects malformed/missing/excessive/duplicate section metadata and mutated strip layouts", () => {
    for (const [ txt, re ] of [[ "[1] .text unexpected", /metadata/ ], [ "nothing", /Missing/ ],
      [ "x".repeat((1 << 20) + 1), /Excessive/ ], [ section.replace("000008", "ffffffffffffffff"), /Excessive/ ]]) {
      assert.throws(() => elfSections(txt, () => { throw new Error("unexpected"); }), re);
    }
    assert.throws(() => elfSections(section + section, () => ""), /Duplicate/);
    const r = base(), nonAlloc = { ...r, sections: parsed().map(row => ({ ...row, flags: "" })) };
    assert.throws(() => verifyNativeStrip(r, { ...r, programHeaders: "changed" }), /loaded layout/);
    assert.throws(() => verifyNativeStrip(nonAlloc, { ...nonAlloc, sections: nonAlloc.sections.map(row => ({ ...row, sha256: "changed" })) }), /payload/);
    assert.throws(() => verifyNativeStrip(r, { ...r, sections: []}), /payload/);
  });
});

test.describe("Legacy constructor metadata normalization preserves runtime payloads", () => {
  const original = () => ({ sha256: "", bytes: 1, programHeaders: "layout", sections:
    elfSections("  [ 1] .init_array PROGBITS 0000000000001000 001000 000008 00 WA 0 0 8\n", () => "hash") });
  const section = r => { const row = r.sections[0]; assert.ok(row); return row; };
  const stripped = () => { const r = original(); r.sections = r.sections.map(row => ({ ...row, type: "INIT_ARRAY", entry: "08" })); return r; };
  test("GNU strip may canonicalize legacy .ctors collected into PROGBITS .init_array", () => { verifyNativeStrip(original(), stripped()); });
  test("unchanged legacy constructor sections remain admissible", () => { verifyNativeStrip(original(), original()); });
  test("an unrelated PROGBITS section cannot change type", () => {
    const a = original(), b = stripped(); section(a).section = ".data"; section(b).section = ".data";
    assert.throws(() => verifyNativeStrip(a, b), /payload/);
  });
  for (const [ field, value ] of [[ "sha256", "changed" ], [ "address", "0000000000002000" ], [ "flags", "A" ], [ "offset", "002000" ], [ "align", "16" ]]) {
    test("constructor normalization cannot conceal changed " + field, () => {
      const b = stripped(); Reflect.set(section(b), field, value); assert.throws(() => verifyNativeStrip(original(), b), /payload/);
    });
  }
  test("malformed pointer-array length is not normalized", () => {
    const a = original(), b = stripped(); section(a).size = "000007"; section(b).size = "000007";
    assert.throws(() => verifyNativeStrip(a, b), /pointer-array/);
  });
  test("unexpected legacy pointer entry sizes fail closed", () => {
    const a = original(); section(a).entry = "04"; assert.throws(() => verifyNativeStrip(a, stripped()), /pointer-array/);
  });
});

test.describe("Native release compaction uses actual ELF tooling", { skip: process.platform !== "linux", concurrency: false }, () => {
  const root = plainTempDir(test, "mom-native-elf-"), original = path.join(root, "original");
  test.before(() => {
    // The release audit admits only glibc 2.31 symbol versions; a host C runtime start file would
    // need __libc_start_main@GLIBC_2.34, so this never-executed fixture provides its own entry point.
    const source = path.join(root, "source.cpp");
    fs.writeFileSync(source, "#include <unistd.h>\nstatic int touched;\n__attribute__((constructor)) static void touch() {touched = 1;}\n" +
      "extern \"C\" void _start() {_exit(touched ? 0 : 1);}\n");
    expectRun("c++", [ "-fPIC", "-pie", "-nostartfiles", source, "-o", original ], { timeout: 30000 });
  });
  test("a real stripped executable retains every required section byte", () => {
    const output = path.join(root, "out"); fs.mkdirSync(output); const r = compactNativeRelease(original, output);
    assert.equal(fs.existsSync(r.binary), false); assert.equal(fs.existsSync(r.pendingBinary), true);
    assert.ok(r.bytes < fs.statSync(original).size); assert.ok(r.needed.includes("libc.so.6"));
  });
  test("compaction ignores PATH binutils and records the exact strip and readelf identities", t => {
    const shadow = path.join(root, "shadow-bin"), output = path.join(root, "pinned-tools"), savedPath = process.env["PATH"];
    fs.mkdirSync(shadow); fs.mkdirSync(output);
    for (const name of [ "strip", "readelf" ]) { fs.writeFileSync(path.join(shadow, name), "#!/bin/sh\nexit 7\n", { mode: 0o755 }); }
    mockEnv(t, { PATH: shadow + path.delimiter + savedPath });
    const r = compactNativeRelease(original, output);
    for (const tool of [ r.tools.strip, r.tools.readelf ]) {
      assert.ok(path.isAbsolute(tool.path) && !tool.path.startsWith(shadow), tool.path);
      assert.equal(tool.sha256, fileHash(tool.path)); assert.match(tool.version, /\S/);
    }
  });
  test("compaction does not leave a redundant compressed intermediate", () => {
    const output = path.join(root, "single"); fs.mkdirSync(output); compactNativeRelease(original, output);
    assert.deepEqual(fs.readdirSync(output), [ "mom.pending" ]);
  });
  for (const [ name, flags ] of [[ "fixed-address executable", [ "-fno-pie", "-no-pie" ]], [ "shared library", [ "-fPIC", "-shared" ]]]) {
    test(`release admission rejects a real ${name} before stripping`, () => {
      const input = path.join(root, name), output = path.join(root, name + "-output"); fs.mkdirSync(output);
      expectRun("c++", [ ...flags, "-nostartfiles", path.join(root, "source.cpp"), "-o", input ], { timeout: 30000 });
      assert.throws(() => compactNativeRelease(input, output), /position-independent executable/);
      assert.deepEqual(fs.readdirSync(output), [], "rejected input must not create a release candidate");
    });
  }
  test("native snapshots do not execute their input", () => { const r = nativeElf(original); assert.ok(r.sections.length > 10); assert.ok(r.sha256.length === 64); });
  test("malformed regular files cannot masquerade as an executable", () => { const file = path.join(root, "bad"); fs.writeFileSync(file, "not an ELF"); assert.throws(() => nativeElf(file), /inspect native ELF/); });
  test("directory inputs fail before running tools", () => { assert.throws(() => nativeElf(root), /regular file/); });
  test("FIFO inputs cannot block waiting for a producer", () => { const file = path.join(root, "pipe"); assert.equal(spawnSync("mkfifo", [ file ]).status, 0); assert.throws(() => nativeElf(file), /regular file/); });
  testCases([
    [ "already published executables are never replaced", "occupied", "mom" ],
    [ "failed-build pending artifacts are preserved too", "pending", "mom.pending" ],
  ], (_t, directory, name) => {
    const output = mkdir(path.join(root, directory)), file = writeFile(path.join(output, name), "preserve");
    assert.throws(() => compactNativeRelease(original, output), /fresh output/);
    assert.equal(fs.readFileSync(file, "utf8"), "preserve");
  });
  test("stripping preserves executable permissions without a symlink", () => {
    const output = path.join(root, "mode"); fs.mkdirSync(output); const r = compactNativeRelease(original, output), stat = fs.lstatSync(r.pendingBinary);
    assert.equal(stat.isFile(), true); assert.ok(stat.mode & 0o111);
  });
  test("non-ALLOC GPU image metadata survives real compaction", () => {
    const file = path.join(root, "image.bin"), input = path.join(root, "with-image"), output = path.join(root, "image");
    fs.writeFileSync(file, "immutable GPU image fixture"); fs.mkdirSync(output);
    expectRun("objcopy", [ "--add-section", ".mom_image=" + file, "--set-section-flags", ".mom_image=readonly", original, input ]);
    const artifact = compactNativeRelease(input, output), image = artifact.sections.find(row => row.section === ".mom_image");
    assert.ok(image); assert.equal(image.flags.includes("A"), false);
  });
  test("a real legacy constructor type is repaired by strip without changing its runtime bytes", () => {
    const legacy = path.join(root, "legacy-constructors"), output = path.join(root, "legacy-output"), bytes = fs.readFileSync(original);
    // LLD may inherit PROGBITS from a .ctors input in our constructor collection script.
    // Reproduce only those section-header fields; do not alter any loader segment/payload.
    assert.equal(bytes[4], 2); assert.equal(bytes[5], 1);
    const table = Number(bytes.readBigUInt64LE(40)), size = bytes.readUInt16LE(58), count = bytes.readUInt16LE(60);
    let found = false;
    for (let i = 1; i < count; i++) {
      const offset = table + i * size;
      if (bytes.readUInt32LE(offset + 4) === 14) {
        bytes.writeUInt32LE(1, offset + 4); bytes.writeBigUInt64LE(0n, offset + 56); found = true; break;
      }
    }
    assert.equal(found, true); fs.writeFileSync(legacy, bytes, { mode: 0o755 }); fs.mkdirSync(output);
    const before = nativeElf(legacy), result = compactNativeRelease(legacy, output), after = nativeElf(result.pendingBinary);
    assert.equal(before.sections.find(row => row.section === ".init_array")?.type, "PROGBITS");
    assert.equal(after.sections.find(row => row.section === ".init_array")?.type, "INIT_ARRAY");
    assert.equal(before.sections.find(row => row.section === ".init_array")?.sha256,
      after.sections.find(row => row.section === ".init_array")?.sha256);
    verifyNativeStrip(before, after);
  });
});

const cpuVectorCount = hashTests.filter(d => !d.gpu).length;
const portableCpuVectors = hashTests.filter(d => d.syclCpu);
const portableCpuTestCount = portableCpuVectors.length + new Set(portableCpuVectors.map(d => d.job.algo)).size * 2 + 1;
const successfulCpuSummary = makeSummary(cpuVectorCount);
const portableSummary = makeSummary(portableCpuTestCount);
const gpuTestCount = algo => hashTests.filter(v => v.gpu && !v.portableOnly && v.job.algo === algo).length + 2;
const hostTarget = process.platform === "win32" ? "win32" : "linux";
const syntheticTargets = process.platform === "win32" ? [ "win32" ] : [ "linux", "win32" ];
const spawnSuccess = (stdout = "") => ({ status: 0, signal: null, error: undefined, stdout, stderr: "" });
const helpStdout = "Options:\n--save_config: file\n";
const preflightOk = { status: 1, signal: null, error: undefined, stdout: helpStdout, stderr: "ERROR: Unknown directive invalid-directive\n" };
const isPreflight = (target, exe, cmd, args) => target === "win32" && cmd === exe && args?.length === 1 && args[0] === "invalid-directive";
const suiteCalls = target => target === "win32" ? 2 : 1;
const runtimeOnly = { skip: ![ "linux", "win32" ].includes(process.platform) || process.arch !== "x64" };
const absAudit = raw => assert.ok(path.isAbsolute(raw));
const badSummaries = count => [
  "PASSED\n", makeSummary(0), makeSummary(count - 1),
  makeSummary(count, count - 1, 1), makeSummary(count, count - 1, 0, 1),
];

function assertEnvContract(env = {}, expected = {}, forbidden = []) {
  assertFields(env, expected);
  for (const k of forbidden) { assert.equal(Object.hasOwn(env, k), false, k); }
}

/** Bind rewrites and launches to the same candidate, even after packing relocates its receipts. */
function bindFixture(target, files, defaultExecutable) {
  const { entrypoint, record, producerFile, producer, packingFile, packing } = files, calls = [];
  const write = () => writeJson(entrypoint, record);
  function saveProducer() {
    const hash = fileHash(writeJson(producerFile, producer));
    record.producerReceipt.sha256 = hash;
    record.componentHashes[producerFile] = hash;
    write();
  }
  function savePacking() {
    record.packingReceipt.sha256 = fileHash(writeJson(packingFile, packing));
    write();
  }
  const spawn = makeRunner(target, calls, defaultExecutable);
  const runner = (onSuite, onPreflight) => makeRunner(target, calls, files.executable, onSuite, onPreflight);
  const check = (suite, options) => checkNativeRelease(entrypoint, suite, { spawn, ...options });
  return { ...files, write, saveProducer, savePacking, calls, spawn, runner, check };
}

function makeRunner(target, calls, executable, onSuite = successfulCpuSummary, onPreflight) {
  return (command, args = [], options) => {
    calls.push({ command, args, options });
    // The default fixture also serves runtime-only copies relocated by the caller.
    if (isPreflight(target, executable ?? command, command, args)) {
      return onPreflight?.(command, args, options) ?? preflightOk;
    }
    const out = typeof onSuite === "function" ? onSuite(command, args, options) : onSuite;
    return typeof out === "string" ? spawnSuccess(out) : { ...spawnSuccess(successfulCpuSummary), ...out };
  };
}

function fixture(t, target = hostTarget, options) {
  return bindFixture(target, releaseCandidate(t, target, options));
}

/** Check the real packer's relocated handoff, including the persisted receipts it wrote. */
function transportedFixture(t, target) {
  const f = packingFixture(t, { target, missingSdk: false }), packed = packNativeEntrypoint(f.options(), f.packSpawn);
  const source = f.sourcePath, executable = path.join(f.output, path.basename(source));
  const entrypoint = path.join(f.output, "entrypoint.json"), packingFile = path.join(f.output, "result.json");
  assert.equal(packed.entrypoint, entrypoint);
  assert.equal(packed.source.path, source);
  return bindFixture(target, { root: path.dirname(f.entrypointPath), originEntrypoint: f.entrypointPath,
    executable, source, entrypoint, record: readJson(entrypoint), packingFile, packing: readJson(packingFile),
    producerFile: f.producerReceiptPath, producer: readJson(f.producerReceiptPath) }, executable);
}

const runReleaseCli = args => runNode("scripts/check-native-release.js", args, { env: { ...process.env, NODE_OPTIONS: "" }, maxBuffer: 1 << 20 });
const nativeTraceRoot = () => fs.realpathSync(process.env["RUNNER_TEMP"] || os.tmpdir());
function removePreservedTrace(directory) {
  assert.equal(path.dirname(directory), nativeTraceRoot());
  assert.match(path.basename(directory), /^mom-native-trace-/);
  fs.rmSync(directory, { recursive: true });
}

/** A strace fixture that writes only synthetic records; the structural candidate is never run. */
function nativeTraceRunner(f, cliTrace = "", oversized = false) {
  return (command, args, options) => {
    f.calls.push({ command, args, options });
    assert.equal(command, "/usr/bin/strace");
    assert.deepEqual(args.slice(0, 6), [ "-f", "-qq", "-s", "4096", "-e", "trace=file,process" ]);
    const traceOption = args.indexOf("-o"), boundary = args.indexOf("--"), tracePath = args[traceOption + 1];
    assert.ok(traceOption > 0 && boundary === traceOption + 2 && typeof tracePath === "string");
    assert.equal(fs.existsSync(tracePath), false);
    assert.equal(fs.statSync(path.dirname(tracePath)).mode & 0o077, 0);
    assert.equal(args[boundary + 1], f.executable);
    const invocation = args.slice(boundary + 2), isCli = invocation.length === 1 && invocation[0] === "invalid-directive";
    const launches = Array.from({ length: isCli ? 1 : 2 }, (_, i) => `${100 + i} execve(${JSON.stringify(f.executable)}, [${JSON.stringify(f.executable)}], 0x1) = 0`);
    if (oversized && isCli) {
      const fd = fs.openSync(tracePath, "wx", 0o600);
      try { fs.ftruncateSync(fd, (32 << 20) + 1); } finally { fs.closeSync(fd); }
    } else { fs.writeFileSync(tracePath, launches.join("\n") + "\n" + (isCli ? cliTrace : "")); }
    assertFields(options.env, { PATH: "/unavailable-native-runtime-tools", MOM_TEST_EXECUTABLE: f.executable,
      MOM_TEST_NO_POOL_NETWORK: "1", LD_PRELOAD: undefined, NODE_OPTIONS: undefined });
    return isCli ? preflightOk : spawnSuccess("PASSED\n");
  };
}

function checkWindowsCpu(f, spawn = f.spawn) {
  return f.check("cpu", { platform: "win32", arch: "x64", spawn });
}

function assertCpuRejectedBeforeLaunch(f, pattern, audit = absAudit) {
  assert.throws(() => f.check("cpu", { audit }), pattern);
  assert.equal(f.calls.length, 0);
}

test.describe("Native release provenance admission", () => {
  test("runtime qualification imports do not load JavaScript build tooling", () => {
    assertImportExcludes("scripts/check-native-release.js", [ "esbuild" ], [
      'const assert = require("node:assert/strict");',
      `assert.equal(typeof require(${JSON.stringify(path.join(repo, "scripts/check-native-release.js"))}).checkNativeExecutable, "function");`,
      `assert.equal(typeof require(${JSON.stringify(path.join(repo, "scripts/package-native-release.js"))}).nativeNoticeFile, "function");`,
    ].join("\n"));
  });

  testRows("descriptor, producer, component, and packing provenance mismatches fail before candidate launch", () => [
    [ false, f => fs.appendFileSync(f.record.configFile, " "), /provenance|receipt|descriptor/i ],
    [ false, f => fs.appendFileSync(f.producerFile, " "), /provenance|receipt|descriptor/i ],
    [ false, f => { f.producer.configHash = "0".repeat(64); f.saveProducer(); }, /producer receipt/i ],
    ...(hostTarget === "linux" ? [[ false, f => { Object.assign(f.producer, { target: [ "linux" ]}); f.saveProducer(); }, /producer receipt/i, assert.fail ]] : []),
    [ false, f => { const extra = writeFile(path.join(f.root, "gpu-descriptor.json"), "{}"); f.record.componentHashes[extra] = "0".repeat(64); f.write(); }, /provenance|component/i ],
    [ false, f => { delete f.record.componentHashes[f.producerFile]; f.write(); }, /producer|component/i ],
    [ true, f => { f.record.packingReceipt = undefined; f.write(); }, /packing receipt/i ],
    [ true, f => { f.packing.source.sha256 = "0".repeat(64); f.savePacking(); }, /packing receipt/i ],
    [ true, f => fs.appendFileSync(f.packing.logs["restore"].path, "changed"), /provenance|packing/i ],
    [ false, f => { f.record.packingReceipt = binding(f.producerFile); f.write(); }, /cannot claim a packing receipt/ ],
    [ false, f => { const copy = path.join(f.root, "unrelated.json"); fs.copyFileSync(f.producerFile, copy); f.record.producerReceipt.path = copy; f.write(); }, /unexpected producer receipt/ ],
  ], ([ packed, mutate, re, audit = absAudit ], t) => {
    const f = fixture(t, hostTarget, { packed }); mutate(f);
    assertCpuRejectedBeforeLaunch(f, re, audit);
  });

  test("Windows generated descriptors, runner metadata mutations, and notice proofs are hash-bound without opening build sources", t => {
    const wf = fixture(t, "win32"), generated = writeJson(path.join(wf.root, "generated-controller.json"), { sdk: { libraries: [ "/not-mounted/build-only.lib" ]}});
    wf.record.generatedDescriptor = binding(generated);
    wf.producer.configHash = wf.record.generatedDescriptor.sha256; wf.saveProducer();
    const wRes = checkWindowsCpu(wf);
    assert.equal(wRes.suitePassed, true); assert.equal(wRes.coldStartPreflight?.phase, "windows-cold-start-preflight");
    fs.appendFileSync(generated, " ");
    assert.throws(() => checkWindowsCpu(wf), /provenance|descriptor/i);
    assert.equal(wf.calls.length, 2);

    const mf = fixture(t);
    assert.throws(() => mf.check("cpu", {
      audit: absAudit, spawn: (cmd, args, opts) => { fs.appendFileSync(mf.producerFile, " "); return mf.spawn(cmd, args, opts); },
    }), /provenance.*changed|producer.*changed/i);
    assert.equal(mf.calls.length, 1);

    const nf = fixture(t);
    const noticeFile = writeFile(path.join(nf.root, noticeName), "fixture notices\n");
    nf.record.notices = fileBinding(noticeFile); nf.write();
    assert.equal(nf.check("cpu", { audit: absAudit }).suitePassed, true);
    fs.appendFileSync(noticeFile, "changed");
    assert.throws(() => nf.check("cpu", { audit: absAudit }), /provenance|notice/i);
    assert.equal(nf.calls.length, suiteCalls(hostTarget));

    for (const target of syntheticTargets) {
      const f = fixture(t, target), absent = path.join(f.root, "unavailable");
      f.record.notices = fileBinding(writeFile(path.join(f.root, noticeName), "fixture notices\n"));
      const notice = { ...f.record.notices, path: path.join(absent, noticeName) };
      f.record.noticeAssembly = { receiptPath: path.join(absent, "native-notices.json"), receiptSha256: "a".repeat(64),
        fingerprint: "b".repeat(64), notice };
      f.write();
      const check = () => f.check("cpu", { platform: target, arch: "x64", audit: absAudit });
      assert.equal(check().suitePassed, true);
      assert.equal(f.calls.length, suiteCalls(target));
      notice.path = path.join(f.root, "other-source", noticeName); f.write();
      assert.throws(check, /sibling/);
      notice.path = path.join(absent, noticeName); notice.sha256 = "0".repeat(64); f.write();
      assert.throws(check, /does not bind the candidate notice bytes/);
      assert.equal(f.calls.length, suiteCalls(target));
    }
  });
});

test.describe("Native CPU release qualification entrypoint", () => {
  test("Windows cold-start ctime change is isolated before the strict CPU baseline and preserves packed raw baselines", t => {
    for (const packed of [ false, true ]) {
      const f = fixture(t, "win32", { packed });
      setStableMtime(f.executable);
      const before = fs.statSync(f.executable, { bigint: true }), raw = fs.statSync(f.source, { bigint: true });
      const srcHash = fileHash(f.source), spawn = f.runner(successfulCpuSummary, () => { transientRewriteRestore(f.executable); });
      const result = checkWindowsCpu(f, spawn), stat = fs.statSync(f.executable), big = fs.statSync(f.executable, { bigint: true });
      assertFields(result, { suitePassed: true, stdout: successfulCpuSummary });
      assert.deepEqual(result.coldStartPreflight, {
        phase: "windows-cold-start-preflight", executable: f.executable, args: [ "invalid-directive" ],
        status: 1, expectedStatus: 1, outputMarkers: [ "Unknown directive invalid-directive", "--save_config:" ],
        sha256: fileHash(f.executable), bytes: stat.size,
        identity: { mode: stat.mode, dev: big.dev.toString(), ino: big.ino.toString(), nlink: 1, mtimeNs: big.mtimeNs.toString() },
        ctimeNs: { before: before.ctimeNs.toString(), after: big.ctimeNs.toString() },
      });
      assert.notEqual(big.ctimeNs, before.ctimeNs);
      assert.equal(f.calls.length, 2);
      assert.equal(f.calls[1].command, process.execPath);
      assertFields(f.calls[0], { command: f.executable, args: [ "invalid-directive" ]});
      assertEnvContract(f.calls[0].options.env, {
        MOM_COMMAND: "./mom", MOM_TEST_EXECUTABLE: f.executable, MOM_TEST_NO_POOL_NETWORK: "1", MOM_SKIP_MSR: "1",
      }, [ "NODE_OPTIONS", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "MOM_NATIVE_RUNTIME" ]);
      if (packed) {
        assert.equal(fileHash(f.source), srcHash);
        assertFields(fs.statSync(f.source, { bigint: true }), { ctimeNs: raw.ctimeNs, ino: raw.ino, mtimeNs: raw.mtimeNs });
      }
    }
  });

  test("Windows cold-start preflight enforces bounded response, rejects non-ctime/provenance mutations, and keeps formal suite strict", t => {
    function rejectPreflight(f, name, onPreflight, expected) {
      assert.throws(() => checkWindowsCpu(f, f.runner(successfulCpuSummary, onPreflight)), expected, name);
      assert.equal(f.calls.length, 1, name);
      assertFields(f.calls[0], { command: f.executable, args: [ "invalid-directive" ]}, name);
    }

    for (const [ name, changes ] of [
      [ "zero status", { status: 0 }], [ "signal", { signal: "SIGTERM" }],
      [ "spawn error", { error: new Error("fixture spawn failure") }],
      [ "missing marker", { stderr: "ERROR: startup failed\n" }],
      [ "missing footer", { stdout: "Options:\n" }],
      [ "non-string output", { stdout: undefined }],
    ]) {
      const response = { ...preflightOk, ...changes };
      rejectPreflight(fixture(t, "win32"), name, () => response, err => {
        assert.match(err.message, /cold-start preflight/i);
        assert.match(err.message, response.error ? /fixture spawn failure/ : new RegExp("exit " + response.status));
        assertFields(err, { stdout: response.stdout || "", stderr: response.stderr || "" }, name);
        return true;
      });
    }

    for (const [ name, mutate, re = /changed executable|regular file|symlink|link/i ] of [
      [ "bytes", f => { const d = fs.readFileSync(f.executable); d[0] = (d[0] || 0) ^ 0xff; fs.writeFileSync(f.executable, d); setStableMtime(f.executable); } ],
      [ "mtime", f => fs.utimesSync(f.executable, new Date(1700000000000), new Date(1700000000000)) ],
      ...(process.platform === "win32" ? [] : [[ "mode", f => fs.chmodSync(f.executable, fs.statSync(f.executable).mode ^ 0o100) ]]),
      [ "link count", f => fs.linkSync(f.executable, f.executable + ".extra-link") ],
      [ "file identity", f => {
        const moved = f.executable + ".old", before = fs.statSync(f.executable);
        fs.renameSync(f.executable, moved); fs.copyFileSync(moved, f.executable);
        fs.chmodSync(f.executable, before.mode & 0o777); fs.utimesSync(f.executable, before.atime, before.mtime);
      } ],
      [ "provenance", f => fs.appendFileSync(f.producerFile, " "), /provenance changed/i ],
    ]) {
      const f = fixture(t, "win32"); setStableMtime(f.executable);
      rejectPreflight(f, name, () => { mutate(f); }, re);
    }

    const f = fixture(t, "win32"); setStableMtime(f.executable);
    assert.throws(() => checkWindowsCpu(f, f.runner(() => {
      transientRewriteRestore(f.executable); return successfulCpuSummary;
    })), /changed during qualification/i);
    assert.equal(f.calls.length, 2);
  });

  test("uses maintained CPU vectors, raw-source audit hook, guarded environment, and Windows PE/archive handling", t => {
    if (process.platform !== "win32") {
      const f = fixture(t, "linux", { packed: true }), auditPaths = [];
      const result = f.check("cpu", {
        platform: "linux", arch: "x64", audit: raw => auditPaths.push(raw),
        spawn: (cmd, args, opts) => { auditPaths.push("launch"); return f.spawn(cmd, args, opts); },
        env: { MOM_TEST_EXECUTABLE: "/old/mom", MOM_GPU_BACKEND: "nvidia", MOM_GPU_TEST_VENDORS: "nvidia", MOM_SKIP_MSR: "0",
          MOM_TEST_NO_POOL_NETWORK: "0", NODE_OPTIONS: "--require=untrusted.js", CUDA_VISIBLE_DEVICES: "0",
          LD_LIBRARY_PATH: "/sdk/lib", FORCE_COLOR: "1", NO_COLOR: "0", PATH: "/sdk/compiler/bin:/usr/bin" },
      });
      assert.deepEqual(auditPaths, [ f.source, "launch" ]);
      assert.equal(result.suitePassed, true); assert.equal(result.executable, f.executable);
      assert.equal(Object.hasOwn(result, "coldStartPreflight"), false); assert.notEqual(f.source, f.executable);
      assertVectorRunner(f, "cpu", {
        MOM_GPU_BACKEND: "", MOM_SKIP_SYCL_ALGO_PARAMS: "1", NO_COLOR: "1", PATH: "/unavailable-native-runtime-tools",
      }, [ "MOM_GPU_TEST_VENDORS", "NODE_OPTIONS", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "FORCE_COLOR" ]);
      assert.ok(suiteTimeoutMs < 30 * 60 * 1000);
    }

    const pe = fixture(t, "win32"), peRes = checkWindowsCpu(pe);
    assert.ok(peRes.suitePassed && peRes.gpu === undefined && pe.calls.length === 2 && peRes.coldStartPreflight?.phase === "windows-cold-start-preflight");

    const af = packagedCandidate(t, "win32", {
      toolName: "cmake.exe", producerTool: { path: "/historical/cmake.exe", sha256: "a".repeat(64) },
    });
    af.state.types = [
      `-rwxr-xr-x 1 user group ${fs.statSync(af.binary).size} date mom.exe`,
      `-rw-r--r-- 1 user group ${af.receipt.notices.bytes} date ${noticeName}`,
    ];
    const protectedFiles = [ af.entry, af.producerFile, af.binary, af.archive, af.packageFile, af.tool, af.notice ];
    const before = new Map(protectedFiles.map(file => [ file, fs.statSync(file, { bigint: true }).ctimeNs.toString() ]));
    let extractedExe = "", preflightPath = "";
    const runCandidate = makeRunner("win32", af.calls);
    const archRes = checkNativeRelease(af.entry, "cpu", {
      platform: "win32", arch: "x64", archive: { path: af.archive, tool: af.tool },
      spawn: (cmd, args, opts) => {
        if (cmd === af.tool) {
          const result = af.spawn(cmd, args, opts);
          if (args[2] === "xf") {
            extractedExe = path.join(opts.cwd, "mom.exe");
            setStableMtime(extractedExe);
          }
          return result;
        }
        if (isPreflight("win32", extractedExe, cmd, args)) { preflightPath = cmd; transientRewriteRestore(cmd); return preflightOk; }
        return runCandidate(cmd, args, opts);
      },
    });
    assert.ok(archRes.suitePassed && archRes.archive === af.archive && archRes.coldStartPreflight?.executable === extractedExe);
    assert.ok(preflightPath === extractedExe && preflightPath !== af.binary);
    for (const file of protectedFiles) { assert.equal(fs.statSync(file, { bigint: true }).ctimeNs.toString(), before.get(file)); }
  });

  test("rejects malformed receipts, format/target/PIE mismatches, bad runner statuses/summaries, and mid-run mutations", t => {
    const malformed = fixture(t); writeFile(malformed.entrypoint, "{");
    assertCpuRejectedBeforeLaunch(malformed, /JSON|receipt/i);

    const changed = fixture(t); fs.appendFileSync(changed.executable, "changed");
    assertCpuRejectedBeforeLaunch(changed, /hash\/size/);

    const wf = fixture(t), win = wf.record.target === "win32", invalidImage = Buffer.alloc(win ? 4096 : 128);
    invalidImage.write(win ? "not a PE image" : "not an ELF");
    writeFile(wf.executable, invalidImage, 0o755);
    wf.record.artifact = fileBinding(wf.executable); wf.record.source.sha256 = wf.record.artifact.sha256; wf.write();
    assertCpuRejectedBeforeLaunch(wf, win ? /Windows x86-64 PE executable/ : /Linux x86-64 ELF executable/);

    const wrongTarget = fixture(t, "win32");
    assert.throws(() => wrongTarget.check("cpu", { platform: "linux", arch: "x64", audit: absAudit }), /wrong-target/);
    assert.throws(() => wrongTarget.check("gpu"), /explicit supported vendor and algorithm/);
    assert.throws(() => wrongTarget.check("cpu", { platform: "darwin", arch: "x64" }), /supports Linux\/Windows/);
    assert.equal(wrongTarget.calls.length, 0);

    if (process.platform !== "win32") {
      const pie = fixture(t, "linux"), data = fs.readFileSync(pie.executable);
      data.writeUInt16LE(2, 16); fs.writeFileSync(pie.executable, data);
      const sha = fileHash(pie.executable);
      pie.record.artifact.sha256 = sha; pie.record.source.sha256 = sha; pie.producer.sha256 = sha; pie.saveProducer();
      assertCpuRejectedBeforeLaunch(pie, /position-independent/, () => undefined);
    }

    for (const target of syntheticTargets) {
      const run = (f, outcome) => f.check("cpu", { platform: target, audit: absAudit, spawn: f.runner(outcome) });
      const failed = fixture(t, target);
      assert.throws(() => run(failed, { status: 7, stdout: "FAIL algo-a\nFAIL algo-b\n" }),
        err => /failed \(exit 7\)/.test(err.message) && /algo-a/.test(err.stdout) && /algo-b/.test(err.stdout));
      const unknown = fixture(t, target);
      assert.throws(() => run(unknown, { status: null, stdout: "PASSED\n" }), /exit null/);

      const f = fixture(t, target);
      assertThrowsEach(stdout => run(f, stdout), badSummaries(cpuVectorCount), /every maintained vector passing without skips/);
      assert.equal(f.record.publicationQualified, false);
      assert.equal(f.calls.length, 5 * suiteCalls(target));
    }

    const beforeLaunch = fixture(t);
    assertCpuRejectedBeforeLaunch(beforeLaunch, /artifact changed during qualification/,
      () => fs.appendFileSync(beforeLaunch.executable, "changed during audit"));

    const duringRun = fixture(t);
    assert.throws(() => duringRun.check("cpu", {
      audit: absAudit, spawn: duringRun.runner(() => { fs.appendFileSync(duringRun.executable, "changed during run"); return successfulCpuSummary; }),
    }), /artifact changed during qualification/);
    assert.equal(duringRun.calls.length, suiteCalls(duringRun.record.target));
  });
});

/** All three vector lanes must use the guarded Node runner, including relocated runtime-only copies. */
function assertVectorRunner(f, mode, expected, forbidden, executable = f.executable) {
  assert.equal(f.calls.length, suiteCalls(f.record.target));
  const call = f.calls.at(-1); assert.ok(call);
  assertFields(call, { command: process.execPath, args: [ path.join(repo, "tests/run-hash.js"), mode ]});
  assertFields(call.options, { timeout: suiteTimeoutMs, cwd: repo });
  assertEnvContract(call.options.env, {
    MOM_TEST_EXECUTABLE: executable, MOM_TEST_NO_POOL_NETWORK: "1", MOM_SKIP_MSR: "1", ...expected,
  }, forbidden);
}

test.describe("Native release single-algorithm GPU qualification", () => {
  const gpu = { vendor: "intel", algo: "pearlhash" };
  const count = gpuTestCount(gpu.algo), gpuSummary = makeSummary(count);

  test("reuses the discrete vector runner with one explicit vendor/algorithm and rejects invalid selections, summaries, or mutations", t => {
    const f = fixture(t), result = f.check("gpu", {
      gpu, audit: () => undefined, spawn: f.runner(gpuSummary),
      env: { MOM_GPU_TEST_VENDORS: "nvidia,amd", MOM_GPU_TEST_ALGO: "c29", MOM_GPU_INDEX: "99",
        MOM_SKIP_SYCL_ALGO_PARAMS: "1", MOM_NATIVE_PATH: "/old/addon", NODE_OPTIONS: "--require=untrusted.js" },
    });
    assert.equal(result.suitePassed, true); assert.deepEqual(result.gpu, gpu); assert.notEqual(result.gpu, gpu);
    assertVectorRunner(f, "gpu-discrete", {
      MOM_GPU_BACKEND: "intel", MOM_GPU_TEST_VENDORS: "intel", MOM_GPU_TEST_ALGO: "pearlhash", MOM_REQUIRE_GPU_TESTS: "1",
    }, [ "MOM_SKIP_SYCL_ALGO_PARAMS", "MOM_GPU_INDEX", "MOM_NATIVE_PATH", "NODE_OPTIONS" ]);

    const sel = fixture(t);
    assertThrowsEach(selected => sel.check("gpu", selected && { gpu: selected }),
      [ undefined, { ...gpu, vendor: "all" }, { ...gpu, vendor: "intel,nvidia" }, { ...gpu, algo: "rx/0" }, { ...gpu, algo: "unknown" }],
      /explicit supported vendor and algorithm/);
    assert.throws(() => sel.check("cpu", { gpu }), /only to the gpu suite/);
    assert.equal(sel.calls.length, 0);

    // Production retains failure evidence. Keep these synthetic caches under test cleanup.
    const cacheRoot = plainTempDir(t, "mom-failed-qualification-");
    t.mock.method(os, "tmpdir", () => cacheRoot);
    const sf = fixture(t);
    assertThrowsEach(stdout => sf.check("gpu", { gpu, audit: () => undefined, spawn: sf.runner(stdout) }),
      badSummaries(count), /selected algorithm passing without skips/);

    const mf = fixture(t);
    assert.throws(() => mf.check("gpu", {
      gpu, audit: () => undefined, spawn: mf.runner(() => { fs.appendFileSync(mf.executable, "changed"); return gpuSummary; }),
    }), /artifact changed/);
  });
});

test.describe("Native GPU private AdaptiveCpp cache lifecycle", () => {
  const gpu = { vendor: "nvidia", algo: "pearlhash" };
  const gpuSummary = makeSummary(gpuTestCount(gpu.algo));

  test("creates private per-run writable caches, deletes on pass, preserves on failures, and scrubs ACPP/HIPSYCL from CPU lanes", t => {
    const f = fixture(t, hostTarget), inherited = path.join(os.tmpdir(), "caller-selected-acpp-cache"), created = [];
    t.after(() => { for (const dir of created) { fs.rmSync(dir, { recursive: true, force: true }); } });

    // Validate the cache before recording it for cleanup, including on failed runs.
    const run = (probe, env) => {
      const spawn = f.runner((_cmd, _args, opts) => {
        const dir = opts.env?.["ACPP_APPDB_DIR"]; assert.ok(dir && dir !== inherited);
        assert.equal(path.dirname(dir), fs.realpathSync(os.tmpdir()));
        const info = fs.lstatSync(dir);
        assert.ok(info.isDirectory() && !info.isSymbolicLink()); assert.deepEqual(fs.readdirSync(dir), []);
        if (process.platform !== "win32") { assert.equal(info.mode & 0o077, 0); }
        created.push(dir);
        return { stdout: gpuSummary, stderr: "synthetic GPU fixture", ...probe(dir) };
      });
      return f.check("gpu", { gpu, platform: hostTarget, audit: () => undefined, spawn, env });
    };
    for (let i = 0; i < 2; i++) {
      const env = { ACPP_APPDB_DIR: inherited };
      const result = run(dir => fs.writeFileSync(path.join(dir, "writable-probe"), "owned cache\n", { flag: "wx" }), env);
      assert.equal(result.suitePassed, true);
      assert.deepEqual(env, { ACPP_APPDB_DIR: inherited });
      assert.equal(fs.existsSync(created[i]), false);
    }
    assert.notEqual(created[0], created[1]);

    for (const [ name, outcome, throws ] of [
      [ "nonzero exit", { status: 7 }],
      [ "signal", { status: null, signal: "SIGTERM" }],
      [ "timeout", { status: null, signal: "SIGTERM", error: Object.assign(new Error("timed out"), { code: "ETIMEDOUT" }) }],
      [ "invalid summary", { status: 0, stdout: "not a test summary\n" }],
      [ "unknown runner exception", null, true ],
    ]) {
      assert.throws(() => run(dir => {
        fs.writeFileSync(path.join(dir, "failure-evidence"), name, { flag: "wx" });
        if (throws) { throw new Error("unexpected synthetic runner failure"); }
        return outcome;
      }), err => {
        const retained = created.at(-1); assert.ok(retained);
        assert.match(err.message, throws ? /unexpected synthetic runner failure/ : /ACPP AppDB cache preserved at/);
        return err.message.includes(retained);
      }, name);
      const retained = created.at(-1);
      assert.ok(retained && fs.statSync(retained).isDirectory() && fs.existsSync(path.join(retained, "failure-evidence")));
      fs.rmSync(retained, { recursive: true });
    }

    const inheritedEnv = { ACPP_APPDB_DIR: "/caller/cache", ACPP_CACHE_DIR: "/caller/other", HIPSYCL_APPDB_DIR: "/caller/legacy-cache", HIPSYCL_DEBUG_LEVEL: "0" };
    const callerEnv = { ...inheritedEnv };
    for (const [ suite, out ] of [[ "cpu", successfulCpuSummary ], [ "gpu-portable-cpu", portableSummary ]]) {
      const spawn = f.runner((_cmd, _args, opts) => {
        assert.deepEqual(Object.keys(opts.env || {}).filter(k => /^(?:ACPP|HIPSYCL)_/i.test(k)), []);
        return out;
      });
      assert.equal(f.check(suite, { platform: hostTarget, audit: () => undefined, spawn, env: callerEnv }).suitePassed, true);
    }
    assert.deepEqual(callerEnv, inheritedEnv);
  });
});

test.describe("Native release portable SYCL/OpenCL CPU qualification", () => {
  test("standalone candidate uses native OpenCL selectors without development addons and enforces full portable vector coverage", t => {
    const f = fixture(t, hostTarget), missingRoot = path.join(f.root, "absent-native-sdk");
    mockEnv(t, {
      MOM_TEST_EXECUTABLE: f.executable, MOM_NATIVE_DIR: missingRoot,
      MOM_NATIVE_PATH: path.join(missingRoot, "stale", "mom.node"), MOM_NATIVE_PATH_LAUNCHER_DEFAULT: path.join(missingRoot, "stale", "mom.node"),
      MOM_GPU_BACKEND: "nvidia", MOM_OPENCL_DEVICE_TYPE: "gpu", ONEAPI_DEVICE_SELECTOR: "level_zero:gpu",
    });
    const origExists = fs.existsSync;
    let oclEnv;
    fs.existsSync = file => String(file).endsWith(path.join("dpcpp-opencl", "mom.node")) ? false : origExists(file);
    try { oclEnv = openclSyclEnv("cpu"); } finally { fs.existsSync = origExists; }
    assertEnvContract(oclEnv, {
      MOM_GPU_BACKEND: "opencl", MOM_OPENCL_DEVICE_TYPE: "cpu", MOM_SYCL_COMPILER: "dpcpp-opencl",
      ONEAPI_DEVICE_SELECTOR: "opencl:cpu", MOM_NATIVE_PATH: undefined,
    }, [ "MOM_RUNTIME_DIR", "LD_LIBRARY_PATH" ]);

    const g = fixture(t, hostTarget);
    const run = (outcome, options) => g.check("gpu-portable-cpu", {
      platform: hostTarget, arch: "x64", audit: () => undefined, spawn: g.runner(outcome), ...options,
    });
    const result = run(portableSummary, {
      env: { MOM_GPU_BACKEND: "nvidia", MOM_OPENCL_DEVICE_TYPE: "gpu", ONEAPI_DEVICE_SELECTOR: "level_zero:gpu",
        MOM_GPU_TEST_VENDORS: "nvidia", MOM_GPU_TEST_ALGO: "c29", MOM_GPU_INDEX: "99",
        MOM_SKIP_SYCL_ALGO_PARAMS: "1", MOM_NATIVE_PATH: "/old/addon", NODE_OPTIONS: "--require=untrusted.js",
        SYCL_DEVICE_FILTER: "cuda", OCL_ICD_VENDORS: "/untrusted/vendor.icd" },
    });
    assert.ok(result.suite === "gpu-portable-cpu" && result.suitePassed && result.sha256 === g.record.artifact.sha256 && result.executable === g.executable);
    assertVectorRunner(g, "gpu-portable-cpu", {
      MOM_GPU_BACKEND: "opencl", MOM_OPENCL_DEVICE_TYPE: "cpu", ONEAPI_DEVICE_SELECTOR: "opencl:cpu", MOM_REQUIRE_PORTABLE_CPU_TESTS: "1",
    }, [ "MOM_SKIP_SYCL_ALGO_PARAMS", "MOM_GPU_TEST_VENDORS", "MOM_GPU_TEST_ALGO", "MOM_GPU_INDEX", "MOM_NATIVE_PATH", "NODE_OPTIONS", "SYCL_DEVICE_FILTER", "OCL_ICD_VENDORS" ]);

    assertThrowsEach(run, badSummaries(portableCpuTestCount), /portable SYCL\/OpenCL CPU.*complete maintained vector coverage passing without skips/);
    assert.throws(() => run({ status: 7, stdout: portableSummary }), /failed \(exit 7\)/);
    assert.throws(() => run({ status: 0, signal: "SIGTERM", stdout: portableSummary }), /signal SIGTERM/);
  });

  test("runtime-only lane rechecks the exact executable hash and accepts the public CLI name", runtimeOnly, t => {
    const f = fixture(t, hostTarget), expected = fileHash(f.executable), spawn = f.runner(portableSummary);
    const result = checkNativeExecutable(f.executable, expected, "gpu-portable-cpu", { spawn });
    assert.ok(result.scope === "runtime-only" && result.suitePassed && result.sha256 === expected);
    assertVectorRunner(f, "gpu-portable-cpu");
    const before = f.calls.length;
    assert.throws(() => checkNativeExecutable(f.executable, "0".repeat(64), "gpu-portable-cpu", { spawn }), /SHA256/);
    assert.equal(f.calls.length, before);
    const missing = path.join(f.root, "not-created");
    const parsed = runReleaseCli([ missing, "gpu-portable-cpu", "--sha256", "0".repeat(64) ]);
    assert.equal(parsed.status, 1); assert.doesNotMatch(parsed.stderr, /Usage:/i); assert.match(parsed.stderr, /ENOENT|no such file/i);
    const narrowed = runReleaseCli([ missing, "gpu-portable-cpu", "--sha256", "0".repeat(64), "--vendor", "intel", "--algo", "pearlhash" ]);
    assert.equal(narrowed.status, 1); assert.match(narrowed.stderr, /Usage:/i);
  });

  test("Linux runtime trace checks same-executable workers and fails closed on external exec, DSO load/extraction, and oversized logs", {
    skip: process.platform !== "linux" || process.arch !== "x64",
  }, t => {
    const f = fixture(t), vector = hashTests.find(d => !d.gpu && d.job.algo === "ghostrider");
    assert.ok(vector && typeof vector.job.dev === "string" && vector.expected !== undefined);
    assert.equal(gpuTuning.parseDeviceList(vector.job.dev, vector.job.algo).reduce((sum, e) => sum + e.processes, 0), 1);
    const result = checkNativeExecutable(f.executable, fileHash(f.executable), "trace", {
      spawn: nativeTraceRunner(f),
      env: { PATH: "/tmp/untrusted", LD_PRELOAD: "/tmp/untrusted.so", NODE_OPTIONS: "--require=untrusted.js", MOM_TEST_NO_POOL_NETWORK: "0", MOM_GPU_BACKEND: "nvidia" },
    });
    const traceDir = result.stdout.match(/trace logs: (.+)$/m)?.[1]; assert.ok(traceDir);
    t.after(() => fs.rmSync(traceDir, { recursive: true, force: true }));
    assert.equal(path.dirname(traceDir), nativeTraceRoot());
    assert.match(path.basename(traceDir), /^mom-native-trace-(?:\d{1,20}-\d{1,4}|local)-/);
    assert.ok(result.scope === "runtime-only" && result.suite === "trace" && result.suitePassed && result.sha256 === fileHash(f.executable));
    assert.equal(f.calls.length, 2); assert.ok(f.calls.every(c => c.command === "/usr/bin/strace"));
    assert.equal(f.calls[0]?.args.slice(f.calls[0].args.indexOf("--") + 1).join(" "), `${f.executable} invalid-directive`);
    const cpuInv = f.calls[1]?.args.slice(f.calls[1].args.indexOf("--") + 1);
    assert.deepEqual(cpuInv?.slice(0, 5), [ f.executable, "test", vector.job.algo, Array.isArray(vector.expected) ? vector.expected.join("|") : vector.expected, "--job" ]);
    assert.deepEqual(JSON.parse(cpuInv?.[5] || "null"), vector.job);
    assert.deepEqual(fs.readdirSync(traceDir), [ "cli.strace", "cpu.strace" ]);
    for (const name of [ "cli.strace", "cpu.strace" ]) { assert.match(fs.readFileSync(path.join(traceDir, name), "utf8"), /execve\(/); }
    assert.throws(() => checkNativeRelease(f.entrypoint, "trace"), /runtime-only.*SHA256/i);

    const malformed = fixture(t), oversized = fixture(t), forbidden = /unexpected worker launch|external runtime\/compiler/i;
    for (const [ candidate, line, pattern, logPattern ] of [
      [ malformed, '101 execve("/usr/bin/llc", ["llc"], 0x1) = 0\n', forbidden, /\/usr\/bin\/llc/ ],
      [ malformed, '101 openat(AT_FDCWD, "/opt/plugin.so", O_RDONLY) = 4\n', forbidden, /\.so/ ],
      [ malformed, '101 creat("/tmp/extracted.so", 0600) = 4\n', forbidden, /\.so/ ],
      [ oversized, "", /post-run read limit|bounded regular file/i ],
    ]) {
      const { executable } = candidate, spawn = nativeTraceRunner(candidate, line, candidate === oversized);
      assert.throws(() => checkNativeExecutable(executable, fileHash(executable), "trace", { spawn }), err => {
        assert.match(err.message, pattern);
        const dir = err.message.match(/syscall traces preserved at (.+)$/)?.[1]; assert.ok(dir);
        t.after(() => removePreservedTrace(dir));
        assert.deepEqual(fs.readdirSync(dir), [ "cli.strace" ]);
        const log = path.join(dir, "cli.strace");
        if (candidate === oversized) { assert.equal(fs.statSync(log).size, (32 << 20) + 1); } else {
          assert.match(fs.readFileSync(log, "utf8"), logPattern);
        }
        return true;
      });
    }
    assert.equal(malformed.calls.length, 3);
    assert.equal(oversized.calls.length, 1);
  });
});

test.describe("Native release CLI transcript qualification", () => {
  function checkCli(f, change = () => ({}), options) {
    let index = 0, preflightDone = false;
    const spawn = (command, args, options) => {
      f.calls.push({ command, args, options });
      if (!preflightDone && isPreflight(f.record.target, f.executable, command, args)) { preflightDone = true; return preflightOk; }
      const role = command === process.execPath ? "node" : "native", current = Math.floor(index++ / 2);
      return { status: 1, signal: null, stdout: helpStdout,
        stderr: `2026-11-03 12:34:56 ERROR: ${current === 0 ? "No directive specified" : "Unknown directive invalid-directive"}\n`,
        ...change(role, current) };
    };
    return f.check("cli", { audit: () => undefined, spawn, ...options });
  }

  for (const target of [ "linux", "win32" ]) {
    const skip = target === "linux" && process.platform === "win32" && "Linux ELF fixtures require POSIX executable metadata";
    test(`compares complete Node/controller transcripts and rejects post-preflight truncation on ${target}`, { skip }, t => {
      const f = fixture(t, target), options = { platform: target, arch: "x64" }, result = checkCli(f, undefined, options);
      assert.equal(result.suitePassed, true); assert.equal(f.calls.length, target === "win32" ? 5 : 4);
      assert.deepEqual(f.calls.filter(c => c.command === f.executable).map(c => c.args),
        target === "win32" ? [[ "invalid-directive" ], [], [ "invalid-directive" ]] : [[], [ "invalid-directive" ]]);
      assert.equal(result.coldStartPreflight?.phase, target === "win32" ? "windows-cold-start-preflight" : undefined);
      for (const call of f.calls) {
        assert.ok(call.options.timeout && call.options.timeout <= 30000);
        assert.equal(call.options.env?.["MOM_COMMAND"], "./mom"); assert.equal(call.options.env?.["MOM_TEST_NO_POOL_NETWORK"], "1");
      }
      assert.deepEqual(f.calls.find(c => c.command === process.execPath)?.args,
        [ "--max-old-space-size=128", "--require", path.join(repo, "tests/common/no-pool-network.js"), path.join(repo, "mom.js") ]);

      const tf = fixture(t, target);
      const truncate = (role, idx) => role === "native" && idx === 1 ? { stdout: "Options:\n" } : {};
      assert.throws(() => checkCli(tf, truncate, options), /CLI/);
      assert.equal(tf.calls.filter(c => c.command === tf.executable).length, target === "win32" ? 3 : 2);
    });
  }

  test("enforces exact CLI status/stream integrity, normalizes only CRLF and timestamps, and detects mid-run mutation", t => {
    for (const change of [{ stdout: "" }, { stdout: "Options:\n" }, { stderr: "" }, { status: 0 }, { status: null }, { signal: "SIGTERM" }, { error: new Error("fixture failure") }]) {
      const f = fixture(t);
      assert.throws(() => checkCli(f, role => role === "native" ? change : {}), /CLI/);
    }
    const crlf = fixture(t);
    assert.equal(checkCli(crlf, (role, idx) => role === "native" ? {
      stdout: helpStdout.replaceAll("\n", "\r\n"),
      stderr: "2026-11-04 05:06:07 ERROR: " + (idx === 0 ? "No directive specified" : "Unknown directive invalid-directive") + "\r\n",
    } : {}).suitePassed, true);

    const oracle = fixture(t), mf = fixture(t);
    assert.throws(() => checkCli(oracle, () => ({ stdout: "Options:\n" })), /CLI/);
    assert.throws(() => checkCli(mf, () => fs.appendFileSync(mf.executable, "changed")), /changed during qualification/);
    assert.equal(mf.calls.length, suiteCalls(mf.record.target));
  });
});

test.describe("Transported packed provenance", {
  skip: process.platform !== "linux" && "UPX transport fixtures require a POSIX executable-mode host; Linux CI covers both targets",
}, () => {
  for (const target of [ "linux", "win32" ]) {
    test.describe(target, () => {
      const check = (f, spawn = f.spawn, audit = () => undefined) => f.check("cpu", { platform: target, arch: "x64", audit, spawn });

      test("admits a real packNativeEntrypoint handoff with its raw source relocated", t => {
        const f = transportedFixture(t, target), audited = [];
        const result = check(f, f.spawn, raw => audited.push(raw));
        assert.ok(result.suitePassed && result.executable === f.executable);
        assert.deepEqual(audited, [ f.source ]);
        assert.notEqual(f.source, path.join(path.dirname(f.entrypoint) + ".unpacked", path.basename(f.executable)));
      });

      test("rejects broken, recursive, rehashed, substituted, or mutated origin provenance chains", t => {
        for (const [ mutate, re ] of [
          [ f => { delete f.record["sourceEntrypoint"]; f.write(); }, /original entrypoint binding/i ],
          [ f => fs.appendFileSync(f.originEntrypoint, " "), /original entrypoint/i ],
          [ f => {
            const orig = readJson(f.originEntrypoint);
            orig.sourceEntrypoint = { path: f.originEntrypoint, sha256: "0".repeat(64) };
            writeJson(f.originEntrypoint, orig);
            f.record.sourceEntrypoint.sha256 = fileHash(f.originEntrypoint); f.write();
          }, /original entrypoint does not bind/i ],
          [ f => {
            const raw = fs.readFileSync(f.source); raw[raw.length - 1] = (raw.at(-1) ?? 0) ^ 1; fs.writeFileSync(f.source, raw);
            const binding = fileBinding(f.source);
            Object.assign(f.record.source, { sha256: binding.sha256, bytes: binding.bytes });
            Object.assign(f.packing.source, { sha256: binding.sha256, bytes: binding.bytes });
            f.packing.restoredSha256 = binding.sha256; f.savePacking();
          }, /original entrypoint|provenance chain/i ],
          [ f => { f.producer.configHash = "0".repeat(64); f.saveProducer(); }, /original raw provenance chain/i ],
          [ f => {
            const alt = f.record.configFile + ".alternate";
            fs.copyFileSync(f.record.configFile, alt); fs.appendFileSync(alt, " ");
            f.record.configFile = alt; f.record.configHash = fileHash(alt); f.write();
          }, /original raw provenance chain/i ],
          [ f => { delete f.record.componentHashes[f.producerFile]; f.write(); }, /component hashes do not preserve/i ],
          [ f => { const extra = writeFile(path.join(f.root, "extra-component.json"), "{}"); f.record.componentHashes[extra] = fileHash(extra); f.write(); }, /component hashes do not preserve/i ],
          [ f => { f.record.recipe = { version: 1, graph: { fixture: "substituted" }}; f.write(); }, /original raw provenance chain/i ],
          [ f => { f.record.generatedDescriptor = { path: f.record.configFile, sha256: f.record.configHash }; f.write(); }, /original raw provenance chain/i ],
        ]) {
          const f = transportedFixture(t, target); mutate(f);
          assert.throws(() => check(f), re); assert.equal(f.calls.length, 0);
        }

        const mf = transportedFixture(t, target); let mutated = false;
        assert.throws(() => check(mf, (cmd, args, opts) => {
          const res = mf.spawn(cmd, args, opts);
          if (cmd === process.execPath && !mutated) { mutated = true; fs.appendFileSync(mf.originEntrypoint, " "); }
          return res;
        }), /provenance changed during qualification/i);
        assert.ok(mutated && mf.calls.length === suiteCalls(target));
      });

      test("rejects symlinked and case-aliased parents for relocated raw sources and original entrypoints", t => {
        for (const [ field, suffix, pattern ] of [
          [ "source", ".alias", /symlinked parent/i ], [ "sourceEntrypoint", ".origin-alias", /canonical file/i ],
        ]) {
          for (const caseAlias of target === "win32" ? [ false, true ] : [ false ]) {
            const f = transportedFixture(t, target), binding = f.record[field], dir = path.dirname(binding.path);
            const flipped = path.basename(dir).replace(/[a-z]/, c => c.toUpperCase());
            const alias = caseAlias ? path.join(path.dirname(dir), flipped) : dir + suffix;
            assert.notEqual(alias, dir);
            if (!trySymlink(alias, dir, "dir")) { continue; }
            binding.path = path.join(alias, path.basename(binding.path)); f.write();
            assert.throws(() => check(f), pattern);
            assert.equal(f.calls.length, 0);
          }
        }
      });
    });
  }
});

test.describe("Native build-only audit and exact-hash runtime split", () => {
  test("audits unpacked and packed Windows PE candidates without execution and detects stale/mutated/transient rewrites", t => {
    const f = fixture(t, "win32"), res = auditNativeRelease(f.entrypoint);
    assert.ok(res.scope === "build-audit" && res.target === "win32" && res.buildEvidencePassed && !res.runtimeTested);
    assert.equal(res.entrypoint, f.entrypoint); assert.equal(res.entryHash, fileHash(f.entrypoint));
    assert.equal(res.sourceSha256, fileHash(f.source)); assert.equal(res.sha256, fileHash(f.executable));
    assert.equal(res.bytes, fs.statSync(f.executable).size); assert.equal(res.executable, f.executable);
    assert.equal(Object.hasOwn(res, "coldStartPreflight"), false); assert.equal(f.calls.length, 0);

    const pf = fixture(t, "win32", { packed: true }), prodBefore = fs.readFileSync(pf.producerFile);
    fs.appendFileSync(pf.executable, "packed fixture payload");
    pf.packing.artifact = fileBinding(pf.executable); pf.record.artifact = pf.packing.artifact; pf.savePacking();
    const pRes = auditNativeRelease(pf.entrypoint);
    assert.ok(pRes.scope === "build-audit" && pRes.buildEvidencePassed && !pRes.runtimeTested && pRes.sha256 !== pRes.sourceSha256);
    assert.equal(pRes.sourceSha256, fileHash(pf.source)); assert.equal(pRes.sha256, fileHash(pf.executable));
    assert.deepEqual(fs.readFileSync(pf.producerFile), prodBefore); assert.equal(pf.calls.length, 0);

    for (const [ mutate, re ] of [[ g => writeFile(g.entrypoint, "{"), /JSON|receipt/i ], [ g => fs.appendFileSync(g.record.configFile, " "), /provenance|descriptor/i ]]) {
      const g = fixture(t, "win32"); mutate(g); let audited = false;
      assert.throws(() => auditNativeRelease(g.entrypoint, { audit: () => { audited = true; } }), re);
      assert.ok(!audited && g.calls.length === 0);
    }

    const mf = fixture(t, "win32"), beforeEntry = fs.readFileSync(mf.entrypoint), beforeProd = fs.readFileSync(mf.producerFile);
    assert.throws(() => auditNativeRelease(mf.entrypoint, { audit: raw => fs.appendFileSync(raw, "changed during audit") }), /changed during qualification/);
    assert.deepEqual(fs.readFileSync(mf.entrypoint), beforeEntry); assert.deepEqual(fs.readFileSync(mf.producerFile), beforeProd);

    for (const field of [ "executable", "producerFile" ]) {
      const g = fixture(t, "win32"), file = g[field];
      assertTransientRewrite(file, () => {
        assert.throws(() => auditNativeRelease(g.entrypoint, { audit: () => transientRewriteRestore(file) }), /changed during qualification/i);
        assert.equal(g.calls.length, 0);
      });
    }

    assertThrowsEach(opts => auditNativeRelease(f.entrypoint, opts),
      [{ platform: "linux" }, { arch: "arm64" }, { gpu: { vendor: "intel", algo: "pearlhash" }, audit: () => undefined }, { env: {}}],
      /option|unsupported|only|audit/i);
  });

  test("runtime-only CPU/GPU lanes check relocated executables by exact SHA without provenance and reject invalid inputs or mid-run rewrites", runtimeOnly, t => {
    const f = fixture(t, hostTarget), relocated = path.join(f.root, hostTarget === "win32" ? "transported.exe" : "transported-mom");
    fs.copyFileSync(f.executable, relocated); const expected = fileHash(relocated);
    for (const file of [ f.entrypoint, f.record.configFile, f.producerFile ]) { fs.unlinkSync(file); }
    const res = checkNativeExecutable(relocated, expected, "cpu", {
      spawn: f.spawn,
      env: { MOM_TEST_EXECUTABLE: "/old/candidate", MOM_TEST_NO_POOL_NETWORK: "0", MOM_GPU_BACKEND: "nvidia", NODE_OPTIONS: "--require=untrusted.js" },
    });
    assert.ok(res.scope === "runtime-only" && res.target === hostTarget && !res.buildProvenanceChecked && !res.publicationQualified && res.suitePassed);
    assert.equal(res.executable, relocated); assert.equal(res.sha256, expected);
    if (hostTarget === "win32") { assert.equal(res.coldStartPreflight?.executable, relocated); }
    assertVectorRunner(f, "cpu", { MOM_GPU_BACKEND: "" }, [ "NODE_OPTIONS" ], relocated);

    const hf = fixture(t, hostTarget);
    assertThrowsEach(h => checkNativeExecutable(hf.executable, h, "cpu", { spawn: hf.spawn }),
      [ undefined, "", "A".repeat(64), "g".repeat(64), "0".repeat(64) ], /SHA|hash|digest/i);
    const wrong = writeFile(path.join(hf.root, "wrong-format"), "not a native executable");
    assert.throws(() => checkNativeExecutable(wrong, fileHash(wrong), "cpu", { spawn: hf.spawn }), /ELF|PE|executable/i);
    if (process.platform !== "win32") {
      const link = path.join(hf.root, "linked-runtime"); fs.symlinkSync(hf.executable, link);
      assert.throws(() => checkNativeExecutable(link, fileHash(hf.executable), "cpu", { spawn: hf.spawn }), /regular|symlink|link/i);
    }
    assertThrowsEach(opts => checkNativeExecutable(hf.executable, fileHash(hf.executable), "cpu", { ...opts, spawn: hf.spawn }),
      [{ platform: "win32" }, { arch: "arm64" }, { audit: () => undefined }, { archive: { path: "/tmp/a.zip", tool: "/tmp/cmake" }}],
      /option|unsupported|runtime/i);
    assert.equal(hf.calls.length, 0);

    const mf = fixture(t, hostTarget), mutable = path.join(mf.root, hostTarget === "win32" ? "mutable.exe" : "mutable-mom");
    fs.copyFileSync(mf.executable, mutable);
    assert.throws(() => checkNativeExecutable(mutable, fileHash(mutable), "cpu", {
      spawn: (cmd, args = [], opts) => {
        const out = mf.spawn(cmd, args, opts);
        if (!isPreflight(hostTarget, mutable, cmd, args)) { fs.appendFileSync(mutable, "changed during run"); }
        return out;
      },
    }), /changed during qualification/i);
    assert.equal(mf.calls.length, suiteCalls(hostTarget));

    if (process.platform === "linux") {
      const tf = fixture(t), transient = path.join(tf.root, "transient-mom");
      fs.copyFileSync(tf.executable, transient);
      assertTransientRewrite(transient, hash => {
        assert.throws(() => checkNativeExecutable(transient, hash, "cpu", {
          spawn: (cmd, args, opts) => { const out = tf.spawn(cmd, args, opts); transientRewriteRestore(transient); return out; },
        }), /changed during qualification/i);
        assert.equal(tf.calls.length, 1);
      });
    }

    const gf = fixture(t, hostTarget), gSpawn = gf.runner(makeSummary(gpuTestCount("pearlhash"))), selected = { vendor: "intel", algo: "pearlhash" };
    const run = (suite, gpu) => checkNativeExecutable(gf.executable, fileHash(gf.executable), suite, { ...(gpu ? { gpu } : {}), spawn: gSpawn });
    const gRes = run("gpu", selected);
    assertFields(gRes, { suitePassed: true, gpu: selected });
    assertVectorRunner(gf, "gpu-discrete", { MOM_REQUIRE_GPU_TESTS: "1" });
    if (hostTarget === "win32") { assert.equal(gRes.coldStartPreflight?.executable, gf.executable); }
    const gCalls = gf.calls.length;
    assert.throws(() => run("gpu"), /explicit supported vendor and algorithm/);
    assertThrowsEach(suite => run(suite, selected), [ "cpu", "cli" ], /only to the gpu suite/);
    assertThrowsEach(bad => run("gpu", bad), [{ vendor: "bad", algo: "pearlhash" }, { vendor: "intel", algo: "unknown" }],
      /explicit supported vendor and algorithm/);
    assert.equal(gf.calls.length, gCalls);
  });

  test("CLI audit and runtime hash parsing fail closed without running the structural fixture", t => {
    const f = fixture(t, "win32"), audit = runReleaseCli([ f.entrypoint, "audit" ]);
    assert.equal(audit.status, 0, audit.stderr);
    const report = JSON.parse(audit.stdout);
    assert.ok(report.scope === "build-audit" && !report.runtimeTested && !report.archiveChecked && !report.publicationQualified && report.sha256 === fileHash(f.executable));

    for (const [ args, re ] of [
      [[ f.executable, "cpu", "--sha256", "g".repeat(64) ], /explicit expected SHA256/i ],
      [[ f.executable, "trace" ], /trace is runtime-only.*SHA256/i ],
      [[ f.executable, "trace", "--sha256", "g".repeat(64) ], process.platform === "win32" ? /supports Linux only/i : /explicit expected SHA256/i ],
      [[ f.executable, "cpu", "0".repeat(64), "--sha256" ], /Usage:/i ],
      [[ f.entrypoint, "audit", "--tool", "/tmp/cmake", "--archive", "/tmp/package.zip" ], /Usage:/i ],
      [[ f.executable, "gpu", "--vendor", "intel", "--algo", "pearlhash", "--sha256", "g".repeat(64) ], /Usage:/i ],
    ]) {
      const res = runReleaseCli(args);
      assert.equal(res.status, 1); assert.match(res.stderr, re);
      assert.doesNotMatch(res.stdout + res.stderr, /suite passed/i);
    }
    assert.equal(f.calls.length, 0);
  });
});
