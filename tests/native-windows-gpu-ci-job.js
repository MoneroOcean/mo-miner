"use strict";

const { test, assert, fs, path, assertThrowsEach, fixtureTests, mockEnv, tempDir, withEnv, writeFile, writeJson,
  assertProperties } = require("./common/host-test");
const { fileHash } = require("../scripts/build-source-inputs");
const { windowsGpuCiJobPlan, windowsGpuCiJobPreflight, windowsGpuHostSdkPins, windowsGpuDpcppManifest,
  admitWindowsGpuDpcppInputs, windowsGpuLibraryPath,
  windowsGpuAcppConfigInput } = require("../scripts/run-native-windows-gpu-ci");

let runCounter = 0;
const nativeDirs = {
  SOURCE: "mom-native-prerequisites", LINUX_SDK: "mom-native-llvm21-sdk",
  IO_SOURCE: "mom-native-io-prerequisites", IO_SDK: "mom-native-io-openssl-sdk",
  LINUX_SOURCES: "mom-native-linux-source-prerequisites", ZSTD_SOURCE: "mom-native-zstd-prerequisites",
  ZSTD_SDK: "mom-native-zstd-sdk",
  ROCM_COMGR_SDK: "mom-native-rocm-comgr-sdk", ROCM_RESOURCES: "mom-native-rocm-resources",
  ROCM_HIP_HEADERS: "mom-native-rocm-hip-headers", ROCM_HOST_SDK: "mom-native-rocm-host-sdk",
  LINUX_SDK_DESCRIPTOR: "mom-native-linux-sdk-descriptor", DPCPP_CUDA_INPUTS: "mom-native-dpcpp-cuda-inputs",
  WINDOWS_GPU: "mom-native-windows-gpu-oneapi",
};
const pinNames = [
  "SOURCE_BUNDLE", "DPCPP_BUNDLE", "DPCPP_MANIFEST", "TOOLS_BUNDLE", "TOOLS_HANDOFF", "IMAGES_BUNDLE",
  "HIP_HEADERS_BUNDLE", "HIP_HEADERS_HANDOFF", "ACPP_SOURCE_BUNDLE", "ACPP_SDK_BUNDLE", "FRONTEND_BUNDLE", "FRONTEND_HANDOFF",
];
const gpuPin = name => `MOM_NATIVE_WINDOWS_GPU_${name}_SHA256`;
const deadlineInMinutes = minutes => String(Math.ceil((Date.now() + minutes * 60 * 1000) / 1000));
const managedKeys = [
  "RUNNER_TEMP", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY",
  "MOM_AOT_BUILD_ONLY", "MOM_BUILD_JOBS", "MOM_NATIVE_ACPP_SOURCE_DIR", "MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH",
  ...Object.keys(nativeDirs).map(name => `MOM_NATIVE_${name}_DIR`), ...pinNames.map(gpuPin),
];

function writePinnedArchive(incoming, filename, pinName, payload = "metadata fixture " + pinName) {
  const file = writeFile(path.join(incoming, filename), payload, { flag: "wx" });
  process.env[gpuPin(pinName)] = fileHash(file);
  return file;
}

function fixture(t) {
  const runnerTemp = tempDir(t, "mom-native-gpu-ci-"), incoming = path.join(runnerTemp, "incoming");
  const suffix = `ci-${Date.now()}${String(++runCounter).padStart(4, "0")}-1`;
  const output = writeFile(path.join(runnerTemp, "github-output"), "");
  const summary = writeFile(path.join(runnerTemp, "github-summary"), "");
  mockEnv(t, {
    RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix, GITHUB_OUTPUT: output, GITHUB_STEP_SUMMARY: summary,
    MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2", MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH: deadlineInMinutes(40),
    ...Object.fromEntries(Object.entries(nativeDirs).map(([ key, dir ]) => [ `MOM_NATIVE_${key}_DIR`, `/tmp/${dir}-${suffix}` ])),
    [gpuPin("DPCPP_MANIFEST")]: "0".repeat(64), [gpuPin("TOOLS_HANDOFF")]: "0".repeat(64),
  }, managedKeys);
  const files = [
    writePinnedArchive(incoming, `native-linux-sdk-state-${suffix}-sources.tar`, "SOURCE_BUNDLE"),
    writePinnedArchive(incoming, `native-linux-dpcpp-cuda-inputs-${suffix}.tar`, "DPCPP_BUNDLE"),
    writePinnedArchive(incoming, `native-linux-llvm-tools-${suffix}.tar`, "TOOLS_BUNDLE"),
  ];
  return { runnerTemp, incoming, output, summary, files, suffix };
}

function addAcppArtifacts(f, profile) {
  process.env["MOM_NATIVE_WINDOWS_GPU_DIR"] = `/tmp/mom-native-windows-gpu-${profile}-${f.suffix}`;
  process.env["MOM_NATIVE_ACPP_SOURCE_DIR"] = `/tmp/mom-native-acpp-prerequisites-${f.suffix}`;
  writePinnedArchive(f.incoming, `native-acpp-state-${f.suffix}-sources.tar`, "ACPP_SOURCE_BUNDLE");
  writePinnedArchive(f.incoming, `native-linux-acpp-cuda-hip-sdk-${f.suffix}.tar`, "ACPP_SDK_BUNDLE");
  writePinnedArchive(f.incoming, `native-linux-llvm-acpp-frontend-${f.suffix}.tar`, "FRONTEND_BUNDLE");
  process.env[gpuPin("FRONTEND_HANDOFF")] = "f".repeat(64);
  if (profile === "acpp-cuda") {
    writePinnedArchive(f.incoming, `native-linux-cuda-images-${f.suffix}.tar`, "IMAGES_BUNDLE");
  } else {
    delete process.env[gpuPin("DPCPP_BUNDLE")];
    delete process.env[gpuPin("DPCPP_MANIFEST")];
    process.env[gpuPin("IMAGES_BUNDLE")] = "";
    writePinnedArchive(f.incoming, `native-rocm-hip-headers-${f.suffix}.tar`, "HIP_HEADERS_BUNDLE");
    process.env[gpuPin("HIP_HEADERS_HANDOFF")] = "e".repeat(64);
  }
}

const jobTest = fixtureTests({}, fixture);

test.describe("Windows GPU CI job preflight", { skip: process.platform !== "linux" && "Linux Windows GPU factory job" }, () => {
  jobTest("derives exact same-run paths, requires external pins, and leaves producer roots uncreated", f => {
    const plan = windowsGpuCiJobPreflight("oneapi");
    assert.equal(plan.suffix, f.suffix);
    assert.deepEqual([ plan.sourceTar, plan.dpcppTar, plan.toolsTar ], f.files);
    assertProperties(plan.factory, { profile: "oneapi", root: `/tmp/mom-native-windows-gpu-oneapi-${f.suffix}` });
    assert.equal(plan.configSource, path.join(f.runnerTemp, `windows-gpu-oneapi-config-${f.suffix}.json`));
    assert.equal(fs.readFileSync(f.output, "utf8"), "");
    assert.equal(fs.readFileSync(f.summary, "utf8"), "");
    assert.ok([ plan.factory.root, plan.dpcpp?.root || "", plan.toolsParent ].every(dir => !fs.existsSync(dir)));
    assert.match(plan.pins["DPCPP_MANIFEST"] || "", /^[a-f0-9]{64}$/);
    assert.ok(f.files.every(file => fs.existsSync(file)));

    assert.throws(() => windowsGpuCiJobPlan("unsupported"), /five maintained factories/);
    withEnv({ [gpuPin("TOOLS_HANDOFF")]: "not-a-sha" }, () => {
      assert.throws(() => windowsGpuCiJobPlan("oneapi"), /every selected input's external same-run SHA-256 pin/);
    });

    process.env["MOM_NATIVE_WINDOWS_GPU_DIR"] = `/tmp/mom-native-windows-gpu-dpcpp-opencl-${f.suffix}`;
    const opencl = windowsGpuCiJobPreflight("dpcpp-opencl");
    assert.equal(opencl.factory.profile, "dpcpp-opencl");
    assert.equal(opencl.configSource, path.join(f.runnerTemp, `windows-gpu-dpcpp-opencl-config-${f.suffix}.json`));
    assert.equal(opencl.sourceTar, f.files[0]);
    assert.equal(fs.existsSync(opencl.factory.root), false);
  });

  jobTest("rejects bad deadlines, unsupported job counts, report aliases, changed tars, and stale outputs before mutation", f => {
    const plan = windowsGpuCiJobPlan("oneapi");
    assertThrowsEach(overrides => withEnv(overrides, () => windowsGpuCiJobPlan("oneapi")), [
      [{ MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH: String(Math.floor(Date.now() / 1000) - 1) }, /deadline is expired or exceeds the 60-minute job bound/ ],
      [{ MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH: deadlineInMinutes(12) }, /Insufficient aggregate job time/ ],
      [{ MOM_BUILD_JOBS: "3" }, /MOM_BUILD_JOBS set to 2 or 4/ ],
    ]);
    assertThrowsEach(overrides => withEnv(overrides, () => windowsGpuCiJobPreflight("oneapi")), [
      [{ GITHUB_STEP_SUMMARY: f.output }, /reports alias one another/ ],
      [{ GITHUB_OUTPUT: plan.sourceTar }, /canonical empty files/ ],
    ]);

    writeFile(plan.factory.archive, "stale output", { flag: "wx" });
    assert.throws(() => windowsGpuCiJobPreflight("oneapi"), /fresh canonical input\/output roots/);
    assert.equal(fs.readFileSync(plan.factory.archive, "utf8"), "stale output");
    fs.unlinkSync(plan.factory.archive);

    fs.appendFileSync(plan.dpcppTar || "", "tamper");
    assert.throws(() => windowsGpuCiJobPreflight("oneapi"), /differs from its external pin/);
    assert.equal(fs.readFileSync(f.output, "utf8"), "");
    assert.ok(f.files.every(file => fs.existsSync(file)));
    assert.ok(!fs.existsSync(plan.factory.root) && !fs.existsSync(plan.dpcpp?.root || ""));
  });

  jobTest("binds host-SDK pins and DPC++ manifests to verified producer and source pins", (f, t) => {
    const root = path.join(f.runnerTemp, "host-sdk");
    const values = { descriptor: { sha256: "a".repeat(64) }, provenance: { sha256: "b".repeat(64) }, overlay: { sha256: "c".repeat(64) }};
    const resultFile = writeJson(path.join(root, "result.json"), values);
    const producer = {
      sdk_receipt_sha256: fileHash(resultFile),
      descriptor_sha256: values.descriptor.sha256,
      files_provenance_sha256: values.provenance.sha256,
    };
    assert.deepEqual(windowsGpuHostSdkPins(root, producer), {
      resultSha256: producer.sdk_receipt_sha256, descriptorSha256: producer.descriptor_sha256,
      filesSha256: producer.files_provenance_sha256, overlaySha256: values.overlay.sha256,
    });
    writeJson(resultFile, { ...values, descriptor: { sha256: "d".repeat(64) }});
    assert.throws(() => windowsGpuHostSdkPins(root, producer), /receipt changed after its producer/);
    assert.throws(() => windowsGpuHostSdkPins(root, { ...producer, sdk_receipt_sha256: fileHash(resultFile) }),
      /metadata differs from its producer pins/);

    const ciSources = require("../scripts/native-ci-linux-sources"), dpcppInputs = require("../scripts/native-dpcpp-cuda-inputs");
    const state = { ...ciSources.dpcppCudaInputsStatePaths({ suffix: f.suffix, runnerTemp: f.runnerTemp }),
      manifest: path.join(f.runnerTemp, "inputs.json") };
    const sourceSha256 = fileHash(f.files[0]), manifest = { source: { tarSha256: sourceSha256 }};
    const manifestSha256 = fileHash(writeJson(state.manifest, manifest));
    assert.deepEqual(windowsGpuDpcppManifest(state.manifest, manifestSha256, sourceSha256), manifest);
    assert.throws(() => windowsGpuDpcppManifest(state.manifest, manifestSha256, "f".repeat(64)), /different source artifact/);
    assert.throws(() => windowsGpuDpcppManifest(state.manifest, "0".repeat(64), sourceSha256), /external pin/);

    let calls = 0;
    t.mock.method(dpcppInputs, "auditDpcppCudaInputs", (actualState, actualManifest, actualPin) => {
      calls++;
      assert.equal(actualState, state);
      assert.deepEqual(actualManifest, manifest);
      assert.equal(actualPin, manifestSha256);
      return actualManifest;
    });
    assert.deepEqual(admitWindowsGpuDpcppInputs(state, manifestSha256, sourceSha256), manifest);
    assert.throws(() => admitWindowsGpuDpcppInputs(state, "0".repeat(64), sourceSha256), /external pin/);
    assert.throws(() => admitWindowsGpuDpcppInputs(state, manifestSha256, "f".repeat(64)), /different source artifact/);
    assert.equal(calls, 1);
  });

  jobTest("requires pinned CUDA images for DPC++ and rejects them for oneAPI", f => {
    process.env["MOM_NATIVE_WINDOWS_GPU_DIR"] = `/tmp/mom-native-windows-gpu-dpcpp-${f.suffix}`;
    assert.throws(() => windowsGpuCiJobPlan("dpcpp"), /external image-bundle SHA-256/);
    const archive = writePinnedArchive(f.incoming, `native-linux-cuda-images-${f.suffix}.tar`, "IMAGES_BUNDLE");
    const dpcpp = windowsGpuCiJobPreflight("dpcpp");
    assert.equal(dpcpp.cudaImages?.archive, archive);
    assert.equal(dpcpp.cudaImages?.root, `/tmp/mom-native-cuda-images-handoff-${f.suffix}`);
    fs.appendFileSync(archive, "changed");
    assert.throws(() => windowsGpuCiJobPreflight("dpcpp"), /differs from its external pin/);
    assert.equal(fs.existsSync(dpcpp.factory.root), false);
    process.env["MOM_NATIVE_WINDOWS_GPU_DIR"] = `/tmp/mom-native-windows-gpu-oneapi-${f.suffix}`;
    assert.throws(() => windowsGpuCiJobPlan("oneapi"), /Only the DPC\+\+ CUDA or ACPP CUDA factories/);
  });

  jobTest("ACPP CUDA requires the pinned frontend and DPC++ inputs", fCuda => {
    addAcppArtifacts(fCuda, "acpp-cuda");
    const cudaPlan = windowsGpuCiJobPreflight("acpp-cuda");
    assert.equal(cudaPlan.acpp?.sourceTar, path.join(fCuda.incoming, `native-acpp-state-${fCuda.suffix}-sources.tar`));
    assert.equal(cudaPlan.acpp?.sdkRoot, `/tmp/mom-native-acpp-cuda-hip-sdk-${fCuda.suffix}`);
    assert.equal(cudaPlan.acpp?.frontendRoot, `/tmp/native-linux-llvm-acpp-frontend-${fCuda.suffix}`);
    assert.equal(cudaPlan.dpcpp?.name, `mom-native-dpcpp-cuda-inputs-${fCuda.suffix}`);
    assert.equal(cudaPlan.cudaImages?.bundleSha256, process.env[gpuPin("IMAGES_BUNDLE")]);
    const composerInput = windowsGpuAcppConfigInput(cudaPlan, `/tmp/native-windows-host-sdk-${fCuda.suffix}`,
      { resultSha256: "a".repeat(64), descriptorSha256: "b".repeat(64), filesSha256: "c".repeat(64), overlaySha256: "d".repeat(64) });
    assert.equal(composerInput.acpp.sourceRoot, cudaPlan.acpp?.source.preparedCheckout);
    assert.notEqual(composerInput.acpp.sourceRoot, cudaPlan.acpp?.source.source);
    assert.ok([ "ACPP_SOURCE_BUNDLE", "ACPP_SDK_BUNDLE", "FRONTEND_BUNDLE", "FRONTEND_HANDOFF", "DPCPP_BUNDLE", "DPCPP_MANIFEST" ]
      .every(key => /^[a-f0-9]{64}$/.test(cudaPlan.pins[key] || "")));
    process.env[gpuPin("FRONTEND_HANDOFF")] = "";
    assert.throws(() => windowsGpuCiJobPlan("acpp-cuda"), /every selected input's external same-run SHA-256 pin/);
    assert.equal(fs.existsSync(cudaPlan.factory.root), false);
  });

  jobTest("ACPP HIP requires pinned HIP headers and excludes DPC++ and CUDA images", fHip => {
    process.env[gpuPin("HIP_HEADERS_HANDOFF")] = "e".repeat(64);
    assert.throws(() => windowsGpuCiJobPlan("oneapi"), /unused by its selected profile/);
    addAcppArtifacts(fHip, "acpp-hip");
    const hipPlan = windowsGpuCiJobPreflight("acpp-hip");
    assert.equal(hipPlan.acpp?.sdkRoot, `/tmp/mom-native-acpp-cuda-hip-sdk-${fHip.suffix}`);
    assert.deepEqual([ hipPlan.dpcpp, hipPlan.dpcppTar, hipPlan.cudaImages ], [ null, null, null ]);
    assert.equal(hipPlan.hipHeaders?.root, `/tmp/native-rocm-hip-headers-${fHip.suffix}`);
    assert.deepEqual(windowsGpuAcppConfigInput(hipPlan, "/tmp/sdk", {}).hipHeaders,
      { root: hipPlan.hipHeaders?.root, handoffSha256: "e".repeat(64) });
    assert.equal(Object.hasOwn(hipPlan.pins, "DPCPP_BUNDLE"), false);
    assert.equal(windowsGpuLibraryPath("acpp-hip", null), "/usr/lib/x86_64-linux-gnu");
    assert.equal(windowsGpuLibraryPath("acpp-cuda", null), "/usr/lib/x86_64-linux-gnu");
    assert.throws(() => windowsGpuLibraryPath("dpcpp", null), /require their admitted compiler root/);

    withEnv({ [gpuPin("HIP_HEADERS_HANDOFF")]: undefined }, () => {
      assert.throws(() => windowsGpuCiJobPreflight("acpp-hip"), /every selected input's external same-run SHA-256 pin/);
    });
    fs.appendFileSync(hipPlan.hipHeaders?.archive || "", "changed");
    assert.throws(() => windowsGpuCiJobPreflight("acpp-hip"), /differs from its external pin/);
    assert.equal(fs.existsSync(hipPlan.factory.root), false);
  });
});
