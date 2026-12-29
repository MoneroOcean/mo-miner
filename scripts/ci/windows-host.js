"use strict";

const { externalPins, stageDescriptorInput } = require("../native-ci-windows-controller");

const { boundedBytes, checkoutHiprtc, hiprtcEnvironment, hiprtcConfig, cudartArgs,
  llvmDescriptorInput, windowsHostSdkPins, intelRoot } = require("../native-windows-application");

// Windows static host-component CI job: pin validation, same-run input restore and admission,
// COMGR/HIPRTC/ACPP builds, component export, and the archive-only final seal.

const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const ciJob = require("../native-ci-job"), ciRocm = require("../native-ci-linux-rocm"),
  ciSources = require("../native-ci-linux-sources"), ciTar = ciJob,
  ciWindowsLlvm = require("../native-ci-windows-llvm"), dpcppInputs = require("../native-dpcpp-cuda-inputs"),
  { buildScopes, existingEntry, checkBuild, checkFields, fileHash, isRecord, isSha256, readBuildJson, readBuildJsonSnapshot,
    regularFileSnapshot, runChecked, sha256Text, writeJsonExclusive } = require("../build-source-inputs");
const { ciSuffix, validCiSuffix } = ciJob,
  { ciDeadline, boundedStepMs, runBoundedNode } = require("./job");

const repo = path.resolve(__dirname, "../.."), epochPattern = /^\d{10}$/,
  intelBin = path.join(intelRoot, "bin"), sourceGit = "/usr/bin/git",
  maxRunSeconds = 8 * 60 * 60, minJobSeconds = 300, minute = 60 * 1000;

/** External same-run artifact pins, by label, as exported in the job environment. */
const inputPins = {
  WINDOWS_STATE_BUNDLE: "MOM_NATIVE_WINDOWS_LLVM_STATE_BUNDLE_SHA256",
  WINDOWS_STATE_MANIFEST: "MOM_NATIVE_WINDOWS_LLVM_STATE_MANIFEST_SHA256",
  WINDOWS_ADMISSION: "MOM_NATIVE_WINDOWS_LLVM_ADMISSION_SHA256",
  HERMES_BUNDLE: "MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256",
  HERMES_HANDOFF: "MOM_NATIVE_WINDOWS_LLVM_HERMES_HANDOFF_SHA256",
  LINUX_TOOLS_BUNDLE: "MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256",
  LINUX_TOOLS_HANDOFF: "MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256",
  LINUX_SDK_BUNDLE: "MOM_NATIVE_LINUX_SDK_BUNDLE_SHA256", LINUX_SOURCES_BUNDLE: "MOM_NATIVE_LINUX_SOURCE_BUNDLE_SHA256",
  DPCPP_CUDA_BUNDLE: "MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256",
  DPCPP_CUDA_MANIFEST: "MOM_NATIVE_LINUX_DPCPP_CUDA_MANIFEST_SHA256",
  ROCM_SOURCES_BUNDLE: "MOM_NATIVE_ROCM_SOURCE_BUNDLE_SHA256",
  ACPP_SOURCES_BUNDLE: "MOM_NATIVE_ACPP_SOURCE_BUNDLE_SHA256",
  HIP_HEADERS_BUNDLE: "MOM_NATIVE_ROCM_HIP_HEADERS_BUNDLE_SHA256",
  HIP_HEADERS_HANDOFF: "MOM_NATIVE_ROCM_HIP_HEADERS_HANDOFF_SHA256",
};

/** @typedef {{suffix: string, runnerTemp: string, sdkName: string, deadlineMs: number}} RestoreContext */

/** Same-run artifact (and incoming file) names keyed by their workflow output names. @param {string} suffix */
function artifactNames(suffix) {
  return {
    windows_state_archive: `native-windows-llvm-state-${suffix}-audited.tar`,
    windows_state_manifest: `native-windows-llvm-state-${suffix}-audited.json`,
    hermes_archive: `native-windows-controller-hermes-${suffix}.tar`,
    linux_tools_archive: `native-linux-llvm-tools-${suffix}.tar`,
    linux_sdk_archive: `native-linux-llvm21-sdk-${suffix}.tar`,
    linux_sources_archive: `native-linux-sdk-state-${suffix}-sources.tar`,
    dpcpp_cuda_archive: `native-linux-dpcpp-cuda-inputs-${suffix}.tar`,
    rocm_sources_archive: `native-rocm-state-${suffix}-sources.tar`,
    acpp_sources_archive: `native-acpp-state-${suffix}-sources.tar`,
    hip_headers_archive: `native-rocm-hip-headers-${suffix}.tar`,
  };
}

/** Flat download location of one same-run artifact. @param {NodeJS.ProcessEnv} env @param {string} name */
function incoming(env, name) {
  const runnerTemp = env["RUNNER_TEMP"] || "";
  if (!path.isAbsolute(runnerTemp)) { throw new Error("Windows host-component job needs an absolute RUNNER_TEMP"); }
  return path.join(runnerTemp, "incoming", name);
}

/** Bound the job by both the workflow deadline and the original Windows LLVM run deadline recorded in
 * its admitted state manifest; the state transport rejects any other run deadline.
 * @param {NodeJS.ProcessEnv} env @param {unknown} runDeadlineEpoch @param {number} nowSeconds */
function jobDeadlines(env, runDeadlineEpoch, nowSeconds) {
  const jobLimit = ciDeadline(env, nowSeconds * 1000);
  checkBuild(typeof runDeadlineEpoch === "string" && epochPattern.test(runDeadlineEpoch), "Invalid original Windows LLVM run deadline");
  const runEpoch = Number(runDeadlineEpoch);
  if (runEpoch <= nowSeconds || runEpoch - nowSeconds > maxRunSeconds) {
    throw new Error("Original Windows LLVM run deadline is expired or exceeds eight hours");
  }
  return { runEpoch, jobEpoch: Math.min(jobLimit, runEpoch) };
}

/** Derived per-job environment consumed by the host-SDK, LLVM-state and descriptor helpers.
 * @param {string} runnerTemp @param {string} suffix @param {{runEpoch: number, jobEpoch: number}} deadlines */
function jobEnvironment(runnerTemp, suffix, deadlines) {
  return {
    MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: String(deadlines.runEpoch),
    MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: String(deadlines.jobEpoch),
    ...ciWindowsLlvm.windowsHostSdkEnvironment(runnerTemp, suffix, deadlines.jobEpoch),
    MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(runnerTemp, "mom-native-windows-llvm21-descriptor-" + suffix),
  };
}

/** Fail fast at job start: validate pins and budget, then publish the exact same-run artifact names.
 * @param {NodeJS.ProcessEnv} env @param {number} [nowSeconds] */
function validatePins(env, nowSeconds = Math.floor(Date.now() / 1000)) {
  const suffix = ciSuffix(env), output = env["GITHUB_OUTPUT"] || "";
  externalPins(env, inputPins);
  const remaining = ciDeadline(env, nowSeconds * 1000) - nowSeconds;
  if (remaining > maxRunSeconds) { throw new Error("MOM_CI_DEADLINE_EPOCH exceeds eight hours"); }
  if (remaining < minJobSeconds) { throw new Error("Insufficient budget remains for a bounded host-component job"); }
  if (!path.isAbsolute(output)) { throw new Error("Windows host-component pins need an absolute GITHUB_OUTPUT"); }
  const names = artifactNames(suffix);
  ciJob.appendWorkflowOutputs(env, names);
  return names;
}

/** Hash-admit one single-link canonical regular file and reject it if it changes while hashed.
 * @param {string} file @param {string} expectedSha256 */
function pinnedFile(file, expectedSha256) {
  const snapshot = regularFileSnapshot(file, "Same-run input", Number.MAX_SAFE_INTEGER);
  checkBuild(snapshot.sha256 === expectedSha256, "Same-run input differs from its external SHA-256 pin: " + path.basename(file));
  return snapshot.size;
}

/** Read a small pinned manifest once through one descriptor so the parsed bytes are the hashed bytes.
 * @param {string} file @param {string} expectedSha256 @param {number} [maxBytes] */
function pinnedManifest(file, expectedSha256, maxBytes = 1 << 20) {
  checkBuild(isSha256(expectedSha256) && Number.isSafeInteger(maxBytes) && maxBytes >= 1 && maxBytes <= 1 << 20,
    "Windows LLVM state manifest pin or byte bound is invalid");
  const bytes = boundedBytes(file, maxBytes, "Windows LLVM state manifest"), sha256 = sha256Text(bytes);
  checkBuild(sha256 === expectedSha256, "Windows LLVM state manifest changed or differs from its external SHA-256 pin");
  return { bytes, sha256 };
}

/** Admit the job identity, pins, Windows LLVM state manifest and the derived deadlines/environment.
 * @param {NodeJS.ProcessEnv} env @param {number} [nowMs] */
function admitHostJob(env, nowMs = Date.now()) {
  const suffix = ciSuffix(env), pins = externalPins(env, inputPins), names = artifactNames(suffix),
    runnerTemp = env["RUNNER_TEMP"] || "", nowSeconds = Math.floor(nowMs / 1000);
  ciDeadline(env, nowSeconds * 1000);
  const manifestPin = pinnedManifest(incoming(env, names.windows_state_manifest), pins.WINDOWS_STATE_MANIFEST),
    manifest = /** @type {unknown} */ (JSON.parse(manifestPin.bytes.toString("utf8"))),
    runDeadline = isRecord(manifest) ? manifest["runDeadlineEpoch"] : undefined,
    deadlines = jobDeadlines(env, runDeadline, nowSeconds);
  return { suffix, pins, names, runnerTemp, manifest, manifestSha256: manifestPin.sha256, deadlines,
    environment: jobEnvironment(runnerTemp, suffix, deadlines) };
}

/** Cap one phase by its own limit and by the job deadline minus a reserve for final reporting.
 * @param {number} deadlineMs @param {number} capMs @param {number} [reserveMs] */
function boundedTimeout(deadlineMs, capMs, reserveMs = minute) {
  return boundedStepMs(deadlineMs, capMs, reserveMs, "Windows host-component job deadline exhausted");
}

/** Restore exact roots from a pinned same-run tar, re-admitting the archive around every tar pass.
 * The Linux LLVM tools must land under their configure-time absolute root, created fresh here.
 * @param {RestoreContext} context @param {string} file @param {string} expectedSha256 @param {string[]} roots
 * @param {string} base @param {number} maxExpandedBytes @param {number} [timeoutCapMs] @param {boolean} [createBase] */
function restore(context, file, expectedSha256, roots, base, maxExpandedBytes, timeoutCapMs = 25 * minute, createBase = false) {
  pinnedFile(file, expectedSha256);
  return ciTar.restorePinnedState(file, expectedSha256, roots, base, maxExpandedBytes,
    capMs => boundedTimeout(context.deadlineMs, capMs, capMs === timeoutCapMs ? 90_000 : minute),
    { extractCapMs: timeoutCapMs, sizeCapMs: 15 * minute, reverify: true, checkReserve: !createBase,
      beforeExtract(expandedBytes) {
        if (roots.includes(context.sdkName)) {
          ciTar.linuxNativeSdkDiskPreflight(expandedBytes, ciTar.availableDiskBytes(base), ciTar.availableDiskBytes(context.runnerTemp));
        }
        if (createBase) {
          const expectedBase = path.join(context.runnerTemp, `linux-llvm-tools-extracted-${context.suffix}`);
          checkBuild(base === expectedBase && roots.length === 1 && roots[0] === `native-linux-llvm-tools-${context.suffix}` &&
            !existingEntry(base),
          "Linux LLVM tool restore requires its fresh exact same-run extraction root");
          fs.mkdirSync(base, { mode: 0o700 });
        }
      } });
}

/** Restore the pinned dependencies, then admit each payload through its public verifier.
 * @param {RestoreContext} context @param {ReturnType<typeof admitHostJob>} job
 * @param {ReturnType<typeof ciSources.ciPaths>} paths */
function restoreSameRunInputs(context, { pins, names }, paths) {
  const { suffix, runnerTemp, sdkName } = context, env = process.env, gib = 1024 ** 3,
    toolName = path.basename(names.linux_tools_archive, ".tar"), hermesName = path.basename(names.hermes_archive, ".tar"),
    hipName = path.basename(names.hip_headers_archive, ".tar"),
    toolsRoot = path.join(runnerTemp, `linux-llvm-tools-extracted-${suffix}`),
    toolsBundle = path.join(toolsRoot, toolName), hermesRoot = path.join(runnerTemp, hermesName);
  /** @param {string} file @param {string} pin @param {string[]} roots @param {number} limit
   * @param {string} [base] @param {number} [timeout] @param {boolean} [create] */
  function unpack(file, pin, roots, limit, base = "/tmp", timeout, create) {
    restore(context, incoming(env, file), pin, roots, base, limit, timeout, create);
  }
  unpack(names.hermes_archive, pins.HERMES_BUNDLE, [ hermesName ], 8 * gib, runnerTemp);
  unpack(names.linux_tools_archive, pins.LINUX_TOOLS_BUNDLE, [ toolName ], gib, toolsRoot, 25 * minute, true);
  unpack(names.linux_sdk_archive, pins.LINUX_SDK_BUNDLE, [ paths.sourceName, sdkName ], 64 * gib, "/tmp", 30 * minute);
  unpack(names.linux_sources_archive, pins.LINUX_SOURCES_BUNDLE, [ "mom-native-linux-source-prerequisites-" + suffix ], 8 * gib);
  unpack(names.dpcpp_cuda_archive, pins.DPCPP_CUDA_BUNDLE, [ "mom-native-dpcpp-cuda-inputs-" + suffix ], 32 * gib);
  unpack(names.rocm_sources_archive, pins.ROCM_SOURCES_BUNDLE, [ "mom-native-rocm-prerequisites-" + suffix ], 16 * gib);
  unpack(names.acpp_sources_archive, pins.ACPP_SOURCES_BUNDLE, [ "mom-native-acpp-prerequisites-" + suffix ], 8 * gib);
  unpack(names.hip_headers_archive, pins.HIP_HEADERS_BUNDLE, [ hipName ], 128 * 1024 ** 2);

  const linuxSdk = require("../build-native-llvm-sdk").verifyLinuxLlvmAdmission(paths.output),
    linuxSources = ciSources.linuxSourceStatePaths(paths), dpcpp = ciSources.dpcppCudaInputsStatePaths(paths),
    rocm = ciSources.rocmSourceStatePaths(paths), acpp = ciSources.acppStatePaths(paths),
    toolInputs = require("../native-linux-llvm-tools").linuxLlvmToolHandoffInputs(toolsBundle,
      { handoffSha256: pins.LINUX_TOOLS_HANDOFF }),
    hermes = require("../build-local-native-windows-support-command").windowsControllerHandoffInputs(hermesRoot,
      { kind: "hermes", handoffSha256: pins.HERMES_HANDOFF }),
    hipHeaders = require("../native-rocm-hip-headers").rocmHipHeaderInputs(path.join("/tmp", hipName),
      { handoffSha256: pins.HIP_HEADERS_HANDOFF });
  checkBuild(linuxSdk.sdk && linuxSdk.sdk.path && hermes.kind === "hermes" && hermes.intelRuntime &&
    toolInputs.toolRoot === path.join(toolsBundle, "bin"),
  "Restored same-run SDK, Hermes runtime or thin Linux LLVM tool handoff is incomplete");
  ciSources.verifyLinuxSources(paths, linuxSources, sourceGit);
  const dpcppManifest = readBuildJson(dpcpp.manifest);
  checkBuild(ciSources.dpcppSourceArchivePin(dpcpp.incomingSourceTar, pins.LINUX_SOURCES_BUNDLE) === dpcppManifest.source?.tarSha256,
    "DPC++/CUDA manifest source cohort is not the externally pinned Linux source archive");
  dpcppInputs.auditDpcppCudaInputs(dpcpp, dpcppManifest, pins.DPCPP_CUDA_MANIFEST);
  ciSources.verifyRocmSources(paths, rocm, sourceGit);
  ciSources.verifyAcppSource(paths, acpp, sourceGit);
  return { linuxSdkPath: linuxSdk.sdk.path, dpcpp, rocm, acpp, toolInputs, toolsBundle, hermesRoot, hipHeaders };
}

/** Recompose the descriptor with this job's SDK, then verify the audited Windows LLVM state against it.
 * @param {RestoreContext} context @param {ReturnType<typeof admitHostJob>} job
 * @param {ReturnType<typeof restoreSameRunInputs>} inputs */
function restoreWindowsLlvm({ runnerTemp, suffix }, job, { hermesRoot, toolInputs }) {
  const hostSdkMetadata = ciWindowsLlvm.buildWindowsHostSdkSourcesCi(),
    windowsSdkRoot = ciWindowsLlvm.windowsHostSdkPaths(runnerTemp, suffix).sdkOutput,
    windowsSdkPins = windowsHostSdkPins(windowsSdkRoot);
  checkBuild(hostSdkMetadata && Object.values(windowsSdkPins).every(isSha256),
    "Locally reacquired Windows host SDK is missing its hash-pinned composition receipts");
  const descriptor = stageDescriptorInput(runnerTemp, suffix,
      llvmDescriptorInput(windowsSdkRoot, windowsSdkPins, hermesRoot, job.pins.HERMES_HANDOFF, toolInputs)),
    archive = incoming(process.env, job.names.windows_state_archive),
    windowsState = require("../native-ci-windows-llvm").restoreWindowsNativeLlvmState(archive,
      job.pins.WINDOWS_STATE_BUNDLE, job.manifest, job.manifestSha256, process.env).state,
    windowsLlvm = require("../build-native-windows-llvm-sdk").verifyWindowsLlvmAdmission(windowsState.output, process.env),
    admissionSha = fileHash(path.join(windowsState.output, "admitted.json"));
  checkBuild(admissionSha === job.pins.WINDOWS_ADMISSION, "Restored Windows LLVM admission receipt differs from the external pin");
  const composed = ciWindowsLlvm.composeWindowsLlvmSdkDescriptor(descriptor.input),
    originalInput = fs.readFileSync(path.join(windowsState.root, "descriptor-input.json")),
    originalProvenance = readBuildJson(path.join(windowsState.root, "descriptor-provenance.json")),
    expectedDescriptor = Buffer.from(JSON.stringify(composed.descriptor, null, 2) + "\n");
  checkBuild(descriptor.bytes.equals(originalInput) && originalProvenance.status === "PASS" &&
    originalProvenance.input?.sha256 === fileHash(descriptor.file) &&
    isDeepStrictEqual(originalProvenance.composition, composed.provenance) &&
    expectedDescriptor.equals(fs.readFileSync(windowsState.descriptor)),
  "Restored Windows LLVM descriptor no longer recomposes from this job's SDK, tools and Hermes handoff");
  checkBuild(windowsLlvm.admission && fileHash(windowsLlvm.admissionFile) === admissionSha,
    "Windows LLVM state did not pass the public full admission verifier");
  return windowsState;
}

/** Run each step of the pinned CLR checkout with a clean, file-only Git environment.
 * @param {number} deadlineMs @param {string} bareSource @param {string} checkout @param {string} revision */
function checkoutPinnedSource(deadlineMs, bareSource, checkout, revision) {
  checkoutHiprtc(bareSource, checkout, revision, args => {
    const timeoutMs = boundedTimeout(deadlineMs, 2 * minute), seconds = Math.floor(timeoutMs / 1000);
    return runChecked("/usr/bin/timeout", [ "--signal=TERM", "--kill-after=5s", seconds + "s", sourceGit, ...args ],
      { cwd: repo, env: hiprtcEnvironment(process.env), maxBuffer: 4 << 20, timeout: timeoutMs + 7_000 },
      "Bounded pinned HIPRTC source preparation failed").stdout || "";
  });
}

/** Bind the host stages to the same admitted inputs, canonical runner directory and deadline. */
function prepareHostBuild() {
  const job = admitHostJob(process.env);
  Object.assign(process.env, job.environment);
  const paths = ciSources.ciPaths(), { runnerTemp, sdkName } = paths, { suffix } = job,
    deadlineMs = job.deadlines.jobEpoch * 1000, context = { runnerTemp, suffix, sdkName, deadlineMs },
    inputs = restoreSameRunInputs(context, job, paths),
    { descriptor, output: llvmOutput } = restoreWindowsLlvm(context, job, inputs);
  /** @param {string} stem */
  function stagePath(stem) { return path.join(runnerTemp, `native-windows-${stem}-${suffix}`); }
  /** @param {string} script @param {string[]} args @param {number} capMs */
  function run(script, args, capMs) {
    runBoundedNode(script, args, boundedTimeout(deadlineMs, capMs), "Bounded native host-component phase failed");
  }
  return { inputs, descriptor, llvmOutput, toolsHandoff: job.pins.LINUX_TOOLS_HANDOFF, suffix, runnerTemp, deadlineMs, stagePath, run };
}

/** Build COMGR and HIPRTC against the same device resources and LLVM descriptor.
 * @param {ReturnType<typeof prepareHostBuild>} plan */
function buildRocm({ inputs, descriptor, llvmOutput, stagePath, run, deadlineMs }) {
  const { rocm, linuxSdkPath, hipHeaders, toolInputs } = inputs,
    resourcesRoot = stagePath("rocm-resources"), configFile = stagePath("rocm-resources-config") + ".json",
    config = ciRocm.rocmResourcesConfig({ source: rocm.source, llvmSdk: linuxSdkPath, hipIncludeRoot: hipHeaders.include },
      { cmake: "/usr/bin/cmake", cc: intelBin + "/icx", cxx: intelBin + "/icpx" }, "win32");
  writeJsonExclusive(configFile, config, 0o600);
  run("scripts/build-native-rocm-resources.js", [ configFile, resourcesRoot ], 12 * minute);
  const resourceResult = path.join(resourcesRoot, "result.json"), comgrRoot = stagePath("comgr");
  run("scripts/build-native-windows-comgr-sdk.js", [ "configure", rocm.source + "/roots/rocmLlvm", descriptor,
    llvmOutput, linuxSdkPath, intelBin + "/icx", resourceResult, comgrRoot, ciJob.ciBuildJobs() ], 12 * minute);
  run("scripts/build-native-windows-comgr-sdk.js", [ "build", comgrRoot ], 12 * minute);

  const comgrResult = path.join(comgrRoot, "result.json"), llvmAr = path.join(toolInputs.toolRoot, "llvm-ar"),
    builder = require("../build-native-windows-hiprtc-sdk"),
    checkout = stagePath("hiprtc-source"), output = stagePath("hiprtc"), hiprtcFile = stagePath("hiprtc-config") + ".json";
  checkBuild([ checkout, output, hiprtcFile ].every(file => !fs.existsSync(file)),
    "Windows HIPRTC source and output paths must be fresh for this run");
  checkoutPinnedSource(deadlineMs, path.join(rocm.source, "roots/clr"), checkout, builder.clrRevision);
  writeJsonExclusive(hiprtcFile, hiprtcConfig(checkout, descriptor, hipHeaders.include, comgrResult, resourcesRoot, llvmAr, output), 0o600);
  run("scripts/build-native-windows-hiprtc-sdk.js", [ hiprtcFile ], 5 * minute);
  const hiprtcResult = path.join(output, "result.json"), receipt = readBuildJson(hiprtcResult);
  checkFields(receipt, { role: "windows-hiprtc-static-host", sourceRevision: builder.clrRevision, ...buildScopes.compiled },
    "Windows HIPRTC source builder did not return its expected build-only receipt");
  return { resourcesRoot, resourceResult, comgrResult, hiprtcResult };
}

/** Download the locked Windows CUDA Runtime archive over HTTPS and admit it by exact size and SHA-256.
 * @param {ReturnType<typeof prepareHostBuild>} plan */
function prepareCudart({ deadlineMs, runnerTemp, stagePath }) {
  const cudart = require("../prepare-native-cudart-windows"), catalog = cudart.windowsCudartCatalog(),
    archive = path.join(runnerTemp, catalog.archive.fileName), root = stagePath("cudart"),
    timeoutMs = boundedTimeout(deadlineMs, 5 * minute),
    args = cudartArgs(catalog.archive, archive, Math.max(1, Math.floor(timeoutMs / 1000)));
  runChecked("/usr/bin/curl", args, { cwd: runnerTemp, env: process.env, stdio: "inherit", timeout: timeoutMs + 5_000 },
    "Pinned Windows CUDA Runtime archive download failed size/SHA-256 admission");
  checkBuild(fs.statSync(archive).size === catalog.archive.bytes && fileHash(archive) === catalog.archive.sha256,
    "Pinned Windows CUDA Runtime archive download failed size/SHA-256 admission");
  cudart.prepareWindowsCudart(archive, root);
  return cudart.windowsCudartInputs(root);
}

/** Build each producer and export the relocatable static Windows host component. */
function buildHostComponent() {
  const plan = prepareHostBuild(), { inputs, stagePath, run, descriptor, llvmOutput } = plan,
    { resourcesRoot, resourceResult, comgrResult, hiprtcResult } = buildRocm(plan),
    cudart = prepareCudart(plan), amdRoot = stagePath("amdhip");
  run("scripts/prepare-native-amdhip-windows.js", [ inputs.rocm.source, inputs.toolsBundle, plan.toolsHandoff, amdRoot ], 16 * minute);
  const amdhip = require("../prepare-native-amdhip-windows").windowsAmdhipInputs(amdRoot),
    acppRoot = stagePath("acpp"), { cudaRoot } = inputs.dpcpp;
  run("scripts/build-native-windows-acpp-sdk.js", [ inputs.acpp.preparedCheckout, descriptor,
    llvmOutput, path.join(inputs.linuxSdkPath, "bin"), cudaRoot, cudart.cudartStatic,
    path.join(cudaRoot, "nvvm/libdevice"), inputs.hipHeaders.root, amdhip.amdhip64,
    path.join(resourcesRoot, "install/amdgcn/bitcode"), resourceResult, acppRoot ], 24 * minute);
  require("../native-windows-host-component").exportWindowsHostComponent({ llvmOutput,
    comgrResult, acppResult: path.join(acppRoot, "result.json"), hiprtcResult, output: componentRoot(plan.suffix) });
}

/** Reserved final component root of this CI job. @param {string} suffix */
function componentRoot(suffix) { return path.join("/tmp", "native-windows-host-component-" + suffix); }

/** Re-admit, pack and recheck the exact build-only component as the single archive-only artifact,
 * then write bundle_sha256, manifest_sha256 and artifact_name to GITHUB_OUTPUT.
 * @param {{suffix: string, runnerTemp: string, jobDeadlineEpoch: number, outputFile: string}} input @param {number} [nowMs] */
function sealHostComponent(input, nowMs = Date.now()) {
  const { windowsHostComponentInputs } = require("../native-windows-host-component"),
    root = componentRoot(input.suffix), name = path.basename(root), runnerTemp = fs.realpathSync(input.runnerTemp),
    archive = path.join(runnerTemp, name + ".tar"), receipt = path.join(root, "component.json"),
    deadlineMs = Math.min(nowMs + 5 * minute, input.jobDeadlineEpoch * 1000 - 30_000);
  if (!validCiSuffix(input.suffix) || !Number.isSafeInteger(deadlineMs) || deadlineMs - Date.now() < 2_000 ||
      archive.startsWith("/tmp/") || !path.isAbsolute(input.outputFile)) {
    throw new Error("Windows host-component seal paths or inherited job deadline are invalid");
  }
  const operationTimeout = () => boundedTimeout(deadlineMs, Number.MAX_SAFE_INTEGER, 0);
  const before = windowsHostComponentInputs(root), { value: metadata, sha256: manifestSha256 } = readBuildJsonSnapshot(receipt);
  checkBuild(!fs.existsSync(archive) && before.files[receipt] === manifestSha256 && metadata.buildOnly === true &&
    metadata.publicationQualified === false, "Windows host component differs from its fresh build-only manifest before sealing");
  const expected = ciTar.memberTree([ name, ...Object.keys(before.files).map(file => name + "/" + path.relative(root, file).split(path.sep).join("/")) ]),
    sealFailure = "Final Windows host-component tar is incomplete, changed, or outside its archive-only closure",
    { bundleSha256 } = ciTar.sealComponentTar(archive, root, expected, 1024 ** 3, sealFailure, operationTimeout(), operationTimeout),
    after = windowsHostComponentInputs(root);
  checkBuild(isDeepStrictEqual(after.files, before.files) && fileHash(receipt) === manifestSha256, sealFailure);
  operationTimeout();
  ciJob.appendWorkflowOutputs({ GITHUB_OUTPUT: input.outputFile },
    { bundle_sha256: bundleSha256, manifest_sha256: manifestSha256, artifact_name: name + ".tar" });
  return { archive, bundleSha256, manifestSha256, artifactName: name + ".tar" };
}

/** Seal command: derive the job deadline from the admitted job state, then seal. @param {NodeJS.ProcessEnv} env */
function sealFromEnvironment(env) {
  const job = admitHostJob(env);
  return sealHostComponent({ suffix: job.suffix, runnerTemp: job.runnerTemp, jobDeadlineEpoch: job.deadlines.jobEpoch,
    outputFile: env["GITHUB_OUTPUT"] || "" });
}

module.exports = { inputPins, artifactNames, jobDeadlines, jobEnvironment, validatePins, pinnedFile, pinnedManifest,
  admitHostJob, restore, checkoutPinnedSource, buildHostComponent, sealHostComponent };

ciJob.runNativeCiCli(require.main === module, args => ciJob.ciCommand(args, "windows-host.js", {
  pins: () => { validatePins(process.env); },
  build: buildHostComponent,
  seal: () => { sealFromEnvironment(process.env); },
}, undefined, " | "));
