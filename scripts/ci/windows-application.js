#!/usr/bin/env node
"use strict";

const { externalPins } = require("../native-ci-windows-controller");
const { controllerInputs, applicationInputs, systemLib, llvmDescriptorInput, intelRoot,
  gpuPinsValid, windowsGpuHandoffInputs } = require("../native-windows-application");

// Final Windows application CI job: admit the external same-run pins, restore every pinned
// handoff, compose the current SDK descriptor, link the build-only mom.exe, and seal the raw
// executable plus compact build evidence. Workflow provisioning and artifact transfer stay in YAML.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util"),
  { windowsHostSdkEnvironment, windowsHostSdkPaths } = require("../native-ci-windows-llvm"),
  { buildScopes, hasBuildScope, isPlainFile, checkCommand, fileHash, readCanonicalBuildJson, regularFileSnapshot, sha256Text,
    writeJsonExclusive, checkBuild, gpuProfilesSorted: profiles } = require("../build-source-inputs"),
  { appendWorkflowOutputs, applicationFiles, applicationBuildName, ciCommand, sealApplicationEvidence, ciSuffix, ciBuildJobs,
    runNativeCiCli } = require("../native-ci-job"),
  { ciDeadline, boundedStepMs, spawnBounded } = require("./job");

const restoreReserve = 4n * 1024n ** 3n, GiB = 1024 ** 3, MiB = 1024 ** 2;

// Environment segment of each MOM_NATIVE_WINDOWS_APPLICATION_<NAME>_SHA256 pin.
const pinVariables = {
  coreBundle: "CORE_BUNDLE", coreHandoff: "CORE_HANDOFF", dpcppComponentBundle: "DPCPP_COMPONENT_BUNDLE",
  dpcppComponentManifest: "DPCPP_COMPONENT_MANIFEST", hostComponentBundle: "HOST_COMPONENT_BUNDLE",
  hostComponentManifest: "HOST_COMPONENT_MANIFEST", ioBundle: "IO_BUNDLE", ioHandoff: "IO_HANDOFF",
  hermesBundle: "HERMES_BUNDLE", hermesHandoff: "HERMES_HANDOFF", linuxHermesBundle: "LINUX_HERMES_BUNDLE",
  linuxToolsBundle: "LINUX_TOOLS_BUNDLE", linuxToolsHandoff: "LINUX_TOOLS_HANDOFF", dpcppInputsBundle: "DPCPP_INPUTS_BUNDLE",
  dpcppInputsManifest: "DPCPP_INPUTS_MANIFEST", linuxSourcesBundle: "LINUX_SOURCES_BUNDLE",
  hipHeadersBundle: "HIP_HEADERS_BUNDLE", hipHeadersHandoff: "HIP_HEADERS_HANDOFF", cudaImagesBundle: "CUDA_IMAGES_BUNDLE",
};

/** @typedef {Record<keyof typeof pinVariables, string>} ApplicationPins */
/** @typedef {{profile:string,bundleSha256:string,configSha256:string,handoffSha256:string,receiptSha256:string}} GpuPin */
/** @typedef {{key:string,file:string,pin:string,roots:string[],maxArchive:number,maxExpanded:number,destination:string}} InputRow */
/** @typedef {{dev:number,ino:number,size:number,mtimeMs:number}} FileIdentity */
/** Keep the injected reader contract limited to the APIs the job actually invokes.
 * @typedef {ReturnType<typeof realBuildDependencies>} Readers
 * @typedef {Omit<Readers, "ci" | "sourceInputs" | "windowsGpu"> & {
 *   ci: Pick<Readers["ci"], "listState" | "tarExpandedBytes" | "extractState" | "ciPaths" | "linuxSourceStatePaths" |
 *     "dpcppCudaInputsStatePaths" | "hermesStatePaths" | "verifyLinuxSources" | "auditDpcppCudaInputs" | "cudaImagesStatePaths" |
 *     "auditLinuxNativeSdkDescriptorCudaImages" | "composeWindowsLlvmSdkDescriptor" | "buildWindowsHostSdkSourcesCi">,
 *   sourceInputs: Pick<Readers["sourceInputs"], "fileHash" | "readBuildJsonSnapshot">,
 *   windowsGpu: Pick<Readers["windowsGpu"], "windowsGpuHostSdkPins" | "windowsGpuDpcppManifest">
 * }} BuildDependencies */

/** Production readers and composers; tests substitute recorded fakes for the whole set. */
function realBuildDependencies() {
  return {
    ci: { ...require("../native-ci-job"), ...require("../native-ci-linux-sources"), ...require("../native-dpcpp-cuda-inputs"),
      ...require("../native-ci-linux-release"), ...require("../native-ci-windows-llvm") },
    sourceInputs: require("../build-source-inputs"),
    linuxLlvmToolHandoffInputs: require("../native-linux-llvm-tools").linuxLlvmToolHandoffInputs,
    windowsControllerHandoffInputs: require("../build-local-native-windows-support-command").windowsControllerHandoffInputs,
    windowsNativeCoreHandoffInputs: require("../native-ci-windows-controller").windowsNativeCoreHandoffInputs,
    windowsDpcppComponentInputs: require("../native-windows-dpcpp-component").windowsDpcppComponentInputs,
    windowsHostComponentInputs: require("../native-windows-host-component").windowsHostComponentInputs,
    windowsGpuHandoffInputs,
    rocmHipHeaderInputs: require("../native-rocm-hip-headers").rocmHipHeaderInputs,
    nativeHermesInputs: require("../native-release-sdk-inputs").nativeHermesInputs,
    composeWindowsApplicationConfig: require("../native-ci-windows-controller").composeWindowsApplicationConfig,
    windowsSystemImports: require("../build-native-windows-controller").windowsSystemImports,
    windowsGpu: require("../native-ci-windows-controller"), spawnSync: require("node:child_process").spawnSync,
  };
}

/** Admit the 19 external bundle/receipt pins and exactly one GPU handoff pin per maintained profile.
 * @param {NodeJS.ProcessEnv} environment @returns {{pins:ApplicationPins,gpuPins:GpuPin[]}} */
function admitPins(environment) {
  const pins = externalPins(environment, pinVariables, "MOM_NATIVE_WINDOWS_APPLICATION_",
      "Missing or malformed external Windows application bundle/receipt pin"),
    raw = environment["MOM_NATIVE_WINDOWS_APPLICATION_GPU_HANDOFFS_JSON"] || "";
  checkBuild(raw && Buffer.byteLength(raw, "utf8") <= 64 * 1024, "GPU handoff pins are empty or excessive");
  /** @type {unknown} */
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (error) { throw new Error("GPU handoff pins are invalid JSON", { cause: error }); }
  checkBuild(gpuPinsValid(parsed, profiles, true), "GPU handoff pins must cover the exact five maintained profiles once each");
  return { pins, gpuPins: /** @type {GpuPin[]} */ (parsed) };
}

/** Bound one child operation by its cap and the aggregate deadline (Unix seconds) minus a reserve.
 * @param {number} deadline @param {number} capMs @param {number} reserveMs */
function remainingMs(deadline, capMs, reserveMs) {
  return boundedStepMs(deadline * 1000, capMs, reserveMs, "Windows application aggregate deadline expired");
}

/** `pins` command: fail fast on malformed external pins before provisioning starts.
 * @param {NodeJS.ProcessEnv} [environment] */
function runPins(environment = process.env) {
  ciSuffix(environment);
  admitPins(environment);
}

/** Every flat download in RUNNER_TEMP/incoming with its pin, restore roots and size bounds.
 * @param {string} incoming @param {string} temp @param {string} suffix @param {ApplicationPins} pins @param {GpuPin[]} gpuPins
 * @param {{hermes:{sourceName:string,sdkName:string},dpcpp:{name:string,sdkTar:string},linuxSource:{sourceName:string,sourceTar:string}}} state
 * @returns {InputRow[]} */
function inputRows(incoming, temp, suffix, pins, gpuPins, state) {
  // Ordinary single-root bundles use their archive stem as the restore root.
  /** @param {string} key @param {string} file @param {string} pin @param {number} maxArchive
   * @param {{roots?:string[],maxExpanded?:number,destination?:string}} [options] */
  function row(key, file, pin, maxArchive, { roots = [ file.replace(/\.tar$/, "") ], maxExpanded = maxArchive, destination = "/tmp" } = {}) {
    return { key, file: path.join(incoming, file), pin, roots, maxArchive, maxExpanded, destination };
  }
  return [
    row("core", `native-windows-core-${suffix}.tar`, pins.coreBundle, 512 * MiB),
    row("dpcppComponent", `native-windows-dpcpp-static-${suffix}.tar`, pins.dpcppComponentBundle, 2 * GiB),
    row("hostComponent", `native-windows-host-component-${suffix}.tar`, pins.hostComponentBundle, 2 * GiB),
    row("io", `native-windows-controller-io-${suffix}.tar`, pins.ioBundle, GiB, { destination: temp }),
    row("windowsHermes", `native-windows-controller-hermes-${suffix}.tar`, pins.hermesBundle, GiB, { destination: temp }),
    row("linuxHermes", `native-linux-hermes-sdk-${suffix}.tar`, pins.linuxHermesBundle, 16 * GiB,
      { roots: [ state.hermes.sourceName, state.hermes.sdkName ], maxExpanded: 12 * GiB }),
    row("linuxTools", `native-linux-llvm-tools-${suffix}.tar`, pins.linuxToolsBundle, 2 * GiB, { destination: temp }),
    row("dpcppInputs", path.basename(state.dpcpp.sdkTar), pins.dpcppInputsBundle, 16 * GiB,
      { roots: [ state.dpcpp.name ], maxExpanded: 8 * GiB }),
    row("linuxSources", path.basename(state.linuxSource.sourceTar), pins.linuxSourcesBundle, 16 * GiB,
      { roots: [ state.linuxSource.sourceName ], maxExpanded: 8 * GiB }),
    row("hipHeaders", `native-rocm-hip-headers-${suffix}.tar`, pins.hipHeadersBundle, GiB, { maxExpanded: 128 * MiB }),
    row("cudaImages", `native-linux-cuda-images-${suffix}.tar`, pins.cudaImagesBundle, GiB,
      { roots: [ `mom-native-cuda-images-handoff-${suffix}` ]}),
    ...profiles.map(profile => row(`gpu:${profile}`, `native-windows-gpu-${profile}-${suffix}.tar`,
      gpuPins.find(pin => pin.profile === profile)?.bundleSha256 || "", GiB, { roots: [ `mom-native-windows-gpu-${profile}-${suffix}` ]})),
  ];
}

/** @param {fs.Stats} stat @param {number} limit */
function boundedFile(stat, limit) {
  return isPlainFile(stat) && stat.nlink === 1 && stat.size >= 1 && stat.size <= limit;
}

/** @param {fs.Stats} stat @param {FileIdentity} identity */
function sameIdentity(stat, identity) {
  return stat.dev === identity.dev && stat.ino === identity.ino && stat.size === identity.size && stat.mtimeMs === identity.mtimeMs;
}

/** @param {string} destination @param {number} bytes */
function hasRestoreSpace(destination, bytes) {
  const { bavail, bsize } = fs.statfsSync(destination, { bigint: true });
  return BigInt(bytes) + restoreReserve <= bavail * bsize;
}

/** All restores sharing one filesystem must leave the four-GiB build reserve free. @param {{row:InputRow,expanded:number}[]} inputs */
function assertAggregateSpace(inputs) {
  /** @type {Map<number, {destination:string,bytes:number}>} */
  const byDevice = new Map();
  for (const { row, expanded } of inputs) {
    const device = fs.statSync(row.destination).dev, prior = byDevice.get(device);
    byDevice.set(device, { destination: prior ? prior.destination : row.destination, bytes: (prior ? prior.bytes : 0) + expanded });
  }
  for (const { destination, bytes } of byDevice.values()) {
    checkBuild(hasRestoreSpace(destination, bytes), "Windows application aggregate restore would consume the four-GiB build reserve");
  }
}

/** Check every downloaded bundle pin before GNU tar parses even the first header, then
 * restore the whole cohort before retiring any transport.
 * @param {InputRow[]} rows @param {number} deadline @param {BuildDependencies} deps */
function restoreInputs(rows, deadline, deps) {
  const { ci, sourceInputs: { fileHash }} = deps;
  const inputs = rows.map(row => {
    const stat = fs.lstatSync(row.file);
    checkBuild(boundedFile(stat, row.maxArchive) && fs.realpathSync(row.file) === row.file && fileHash(row.file) === row.pin,
      "Windows application archive differs from its external same-run SHA-256: " + path.basename(row.file));
    const { dev, ino, size, mtimeMs } = stat;
    return { row, identity: { dev, ino, size, mtimeMs }};
  }).map(({ row, identity }) => {
    const members = ci.listState(row.file, row.roots, remainingMs(deadline, 5 * 60 * 1000, 60000)),
      expanded = ci.tarExpandedBytes(row.file, members.length, remainingMs(deadline, 8 * 60 * 1000, 60000));
    checkBuild(expanded <= row.maxExpanded, "Windows application input exceeds its extraction-size bound: " + row.key);
    return { row, identity, expanded };
  });
  assertAggregateSpace(inputs);
  for (const { row, identity, expanded } of inputs) {
    checkBuild(hasRestoreSpace(row.destination, expanded), "Windows application input restore would consume the four-GiB build reserve: " + row.key);
    for (const root of row.roots) { checkBuild(!fs.existsSync(path.join(row.destination, root)), "Restore root already exists: " + root); }
    ci.extractState(row.file, row.destination, row.roots, row.roots, remainingMs(deadline, 15 * 60 * 1000, 60000));
    checkBuild(sameIdentity(fs.lstatSync(row.file), identity) && fileHash(row.file) === row.pin,
      "Windows application archive changed during extraction: " + path.basename(row.file));
  }
  // Restored payloads now stand alone. Recheck each transport immediately before unlinking.
  for (const { row, identity } of inputs) {
    const stat = fs.lstatSync(row.file);
    checkBuild(isPlainFile(stat) && stat.nlink === 1 && sameIdentity(stat, identity) &&
      fs.realpathSync(row.file) === row.file && fileHash(row.file) === row.pin,
    "Windows application transport changed before cleanup: " + path.basename(row.file));
    fs.unlinkSync(row.file);
  }
}

/** Re-admit each restored GPU factory handoff against its external receipt/config/handoff pins.
 * @param {string} suffix @param {GpuPin[]} gpuPins @param {BuildDependencies} deps */
function admitGpuHandoffs(suffix, gpuPins, deps) {
  const byProfile = new Map(gpuPins.map(pin => [ pin.profile, pin ])), gpuReceipts = [], gpuHandoffs = [];
  for (const profile of profiles) {
    const receipt = path.join("/tmp", `mom-native-windows-gpu-${profile}-${suffix}`, "output/result.json"), pin = byProfile.get(profile);
    if (!pin) { throw new Error("Missing Windows GPU profile bundle pin: " + profile); }
    const expected = { profile, receiptSha256: pin.receiptSha256, configSha256: pin.configSha256,
        handoffSha256: pin.handoffSha256 }, admitted = deps.windowsGpuHandoffInputs(receipt, expected);
    gpuReceipts.push(receipt);
    gpuHandoffs.push(expected);
    if (admitted.profile !== profile) { throw new Error("GPU handoff reader returned another profile"); }
  }
  return { gpuReceipts, gpuHandoffs };
}

/** Re-admit every restored handoff, reacquire the current Windows SDK, and write the composed
 * application descriptor exactly once. Returns the HIP header admission so the build can be
 * checked against it afterwards.
 * @param {{suffix:string,temp:string,configFile:string,pins:ApplicationPins,gpuPins:GpuPin[],
 * paths:ReturnType<BuildDependencies["ci"]["ciPaths"]>,environment:NodeJS.ProcessEnv}} plan @param {BuildDependencies} deps */
function composeApplication(plan, deps) {
  const { ci, sourceInputs: { fileHash }} = deps, { suffix, temp, pins, paths, environment } = plan,
    linuxSource = ci.linuxSourceStatePaths(paths, environment), dpcpp = ci.dpcppCudaInputsStatePaths(paths, environment),
    hermes = ci.hermesStatePaths(paths, environment);
  ci.verifyLinuxSources(paths, linuxSource, fs.realpathSync("/usr/bin/git"));
  const dpcppManifest = deps.windowsGpu.windowsGpuDpcppManifest(dpcpp.manifest, pins.dpcppInputsManifest, pins.linuxSourcesBundle),
    dpcppInputs = ci.auditDpcppCudaInputs(dpcpp, dpcppManifest, pins.dpcppInputsManifest),
    { gpuReceipts, gpuHandoffs } = admitGpuHandoffs(suffix, plan.gpuPins, deps);
  const coreRoot = path.join("/tmp", `native-windows-core-${suffix}`), hipRoot = path.join("/tmp", `native-rocm-hip-headers-${suffix}`),
    hipExpectation = { handoffSha256: pins.hipHeadersHandoff },
    hipHeaders = deps.rocmHipHeaderInputs(hipRoot, hipExpectation),
    core = deps.windowsNativeCoreHandoffInputs(coreRoot, { handoffSha256: pins.coreHandoff }),
    hermesRoot = path.join(temp, `native-windows-controller-hermes-${suffix}`),
    io = deps.windowsControllerHandoffInputs(path.join(temp, `native-windows-controller-io-${suffix}`),
      { kind: "io", handoffSha256: pins.ioHandoff }),
    windowsHermes = deps.windowsControllerHandoffInputs(hermesRoot, { kind: "hermes", handoffSha256: pins.hermesHandoff }),
    dpcppComponentRoot = path.join("/tmp", `native-windows-dpcpp-static-${suffix}`),
    hostComponentRoot = path.join("/tmp", `native-windows-host-component-${suffix}`),
    dpcppComponent = deps.windowsDpcppComponentInputs(dpcppComponentRoot), hostComponent = deps.windowsHostComponentInputs(hostComponentRoot),
    hipDriverLibrary = hostComponent.runtimeInputs["amdhip64"] || "",
    dpcppFile = path.join(dpcppComponentRoot, "component.json"), hostFile = path.join(hostComponentRoot, "component.json");
  checkBuild(dpcppComponent.files[dpcppFile] === pins.dpcppComponentManifest && hostComponent.files[hostFile] === pins.hostComponentManifest &&
    fileHash(dpcppFile) === pins.dpcppComponentManifest && fileHash(hostFile) === pins.hostComponentManifest &&
    io.kind === "io" && windowsHermes.kind === "hermes" && windowsHermes.intelRuntime && hipDriverLibrary,
  "Windows application component or support manifest differs from its external pin");
  const hermesInputs = deps.nativeHermesInputs(path.join(hermes.sdkRoot, "result.json")),
    toolsParent = path.join(temp, `native-linux-llvm-tools-${suffix}`),
    tools = deps.linuxLlvmToolHandoffInputs(toolsParent, { handoffSha256: pins.linuxToolsHandoff }),
    hermesCompiler = hermesInputs.artifacts["compiler"] || "";
  checkBuild(hermesCompiler && hermesInputs.files[hermesCompiler] === fileHash(hermesCompiler) &&
    tools.toolRoot === path.join(toolsParent, "bin"), "Linux Hermes AOT or thin LLVM tools did not re-admit");
  const imagesState = ci.cudaImagesStatePaths(paths, environment),
    imageAdmission = ci.auditLinuxNativeSdkDescriptorCudaImages({ images: imagesState }, dpcppInputs),
    imagePath = imageAdmission.include, cudaInclude = path.join(dpcpp.cudaRoot, "include"), hipInclude = hipHeaders.include,
    nvmlHeader = path.join(cudaInclude, "nvml.h");
  checkBuild(imagePath === path.join(imagesState.handoffRoot, "cuda-images.inc") && imageAdmission.includeSha256 &&
    fs.lstatSync(nvmlHeader).isFile() && fs.lstatSync(path.join(cudaInclude, "cuda.h")).isFile() &&
    fs.lstatSync(path.join(hipInclude, "hip/hip_runtime_api.h")).isFile() &&
    /\.lib$/i.test(hipDriverLibrary) && fs.lstatSync(hipDriverLibrary).isFile(),
  "Windows application did not admit the exact CUDA, HIP or embedded-image include roots");
  const hostSdkRoot = windowsHostSdkPaths(temp, suffix).sdkOutput,
    sdkPins = deps.windowsGpu.windowsGpuHostSdkPins(hostSdkRoot, ci.buildWindowsHostSdkSourcesCi()),
    toolRoot = tools.toolRoot, llvmDescriptor = ci.composeWindowsLlvmSdkDescriptor(
      llvmDescriptorInput(hostSdkRoot, sdkPins, hermesRoot, pins.hermesHandoff, tools, fileHash)),
    application = applicationInputs(core.archive, gpuReceipts, toolRoot, dpcpp.cudaRoot, hipInclude,
      hipDriverLibrary, dpcppComponentRoot, hostComponentRoot, imagePath, gpuHandoffs),
    config = deps.composeWindowsApplicationConfig({ ...controllerInputs(llvmDescriptor.descriptor,
      { io, hermes: windowsHermes }, hermesInputs, toolRoot, deps.windowsSystemImports()), application });
  writeJsonExclusive(plan.configFile, config, 0o444);
  checkBuild(fileHash(plan.configFile) === sha256Text(JSON.stringify(config, null, 2) + "\n"),
    "Composed Windows application descriptor changed during admission");
  return { hipRoot, hipExpectation, hipHeaders, toolRoot };
}

/** Run the public release command inside the host memory scope and the aggregate deadline.
 * Admission pins and the aggregate deadline belong to transport, not compilation: the
 * descriptor binds actual inputs and the outer timeout keeps the deadline without poisoning every object-cache key.
 * @param {NodeJS.ProcessEnv} environment @param {string} toolRoot @param {string} configFile @param {string} output
 * @param {number} deadline @param {BuildDependencies} deps */
function runReleaseBuild(environment, toolRoot, configFile, output, deadline, deps) {
  /** @type {NodeJS.ProcessEnv} */
  const buildEnvironment = { ...environment, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: ciBuildJobs(environment),
    PATH: [ path.join(intelRoot, "bin"), toolRoot, environment["PATH"] || "", "/usr/local/bin", "/usr/bin", "/bin" ].filter(Boolean).join(":"),
    LD_LIBRARY_PATH: [ path.join(intelRoot, "lib"), systemLib ].join(":") };
  for (const key of Object.keys(buildEnvironment)) {
    if (key.startsWith("MOM_NATIVE_WINDOWS_APPLICATION_") || key === "MOM_CI_DEADLINE_EPOCH") { delete buildEnvironment[key]; }
  }
  const timeoutMs = remainingMs(deadline, 45 * 60 * 1000, 5 * 60 * 1000),
    build = spawnBounded([ "npm", "run", "build:release", "--", "--native", configFile, output ],
      timeoutMs, buildEnvironment, deps.spawnSync);
  checkCommand(build, "Bounded Windows native application build failed");
}

/** Prove the producer receipt binds the raw build-only executable at its planned path.
 * @param {ReturnType<typeof applicationFiles>} files @param {BuildDependencies} deps */
function admitBuildOutput({ configFile, executable, resultFile, entrypoint }, deps) {
  const { fileHash, readBuildJsonSnapshot } = deps.sourceInputs,
    resultIdentity = fs.lstatSync(resultFile), entrypointIdentity = fs.lstatSync(entrypoint);
  checkBuild(boundedFile(resultIdentity, 128 * MiB) && boundedFile(entrypointIdentity, 128 * MiB),
    "Windows application result and entrypoint receipts are not bounded canonical files");
  const { value: receipt, sha256: resultSha256 } = readBuildJsonSnapshot(resultFile), entrypointSha256 = fileHash(entrypoint),
    stat = fs.lstatSync(executable);
  checkBuild(boundedFile(stat, (1 << 30) - 1) &&
    fs.realpathSync(executable) === executable && receipt.target === "x86_64-pc-windows-msvc" && receipt.nativeRuntime === true &&
    hasBuildScope(receipt, buildScopes.buildOnly) &&
    receipt.configHash === fileHash(configFile) && receipt.artifact?.path === executable && receipt.artifact.bytes === stat.size &&
    receipt.artifact.sha256 === fileHash(executable) && receipt.application && receipt.application.graphs?.length === profiles.length &&
    fileHash(resultFile) === resultSha256 && fileHash(entrypoint) === entrypointSha256 &&
    sameIdentity(fs.lstatSync(resultFile), resultIdentity) && sameIdentity(fs.lstatSync(entrypoint), entrypointIdentity),
  "Windows application producer receipt does not bind the raw build-only executable");
}

/** `build` command: restore the pinned cohort from RUNNER_TEMP/incoming, compose the
 * application descriptor, link mom.exe, and publish the planned paths for `seal`.
 * In CI `environment` is process.env, so the host-SDK settings reach the SDK producer.
 * @param {NodeJS.ProcessEnv} [environment] @param {BuildDependencies} [deps] */
function runBuild(environment = process.env, deps = realBuildDependencies()) {
  const { ci } = deps, paths = ci.ciPaths(), suffix = paths.suffix, temp = paths.runnerTemp, deadline = ciDeadline(environment),
    files = applicationFiles("windows", temp, suffix), { output, configFile, executable, resultFile, entrypoint } = files;
  checkBuild(environment["MOM_AOT_BUILD_ONLY"] === "1" && environment["MOM_BUILD_JOBS"] === ciBuildJobs(environment) &&
    fs.realpathSync(temp) === temp && !fs.existsSync(output) && !fs.existsSync(configFile),
  "Windows application inputs or fresh output paths differ from the bounded run plan");
  const { pins, gpuPins } = admitPins(environment);
  Object.assign(environment, windowsHostSdkEnvironment(temp, suffix, deadline));
  const rows = inputRows(path.join(temp, "incoming"), temp, suffix, pins, gpuPins, { hermes: ci.hermesStatePaths(paths, environment),
    dpcpp: ci.dpcppCudaInputsStatePaths(paths, environment), linuxSource: ci.linuxSourceStatePaths(paths, environment) });
  restoreInputs(rows, deadline, deps);
  const { hipRoot, hipExpectation, hipHeaders, toolRoot } = composeApplication({ suffix, temp, configFile, pins, gpuPins, paths, environment }, deps);
  runReleaseBuild(environment, toolRoot, configFile, output, deadline, deps);
  checkBuild(isDeepStrictEqual(hipHeaders.files, deps.rocmHipHeaderInputs(hipRoot, hipExpectation).files),
    "HIP header files changed during the Windows application build");
  admitBuildOutput(files, deps);
  appendWorkflowOutputs(environment, { build_output: output, config_file: configFile, executable,
    result_file: resultFile, entrypoint_file: entrypoint });
}

/** Cross-check config, producer receipt, entrypoint receipt and executable before sealing.
 * @param {any} config @param {any} result @param {any} entrypoint @param {ReturnType<typeof applicationFiles>} plan
 * @param {{configSha256:string,resultSha256:string,artifact:ReturnType<typeof regularFileSnapshot>}} records */
function sealedReceiptsValid(config, result, entrypoint, plan, records) {
  const { executable, configFile, resultFile } = plan, { artifact } = records;
  return Boolean(config.application) && gpuPinsValid(config.application.gpuHandoffs, profiles) &&
    result.target === "x86_64-pc-windows-msvc" && result.nativeRuntime === true &&
    hasBuildScope(result, buildScopes.buildOnly) && result.configHash === records.configSha256 &&
    result.artifact?.path === executable && result.artifact.bytes === artifact.size && result.artifact.sha256 === artifact.sha256 &&
    Array.isArray(result.application?.graphs) && result.application.graphs.length === profiles.length &&
    new Set(result.application.graphs.map((/** @type {any} */ row) => row.factory)).size === profiles.length &&
    result.application.graphs.every((/** @type {any} */ row) =>
      profiles.includes(String(row.factory).replace("mom_native_gpu_", "").replaceAll("_", "-"))) &&
    entrypoint.version === 1 && entrypoint.target === "win32" && entrypoint.configFile === configFile &&
    entrypoint.configHash === records.configSha256 && entrypoint.source?.path === executable && entrypoint.source.sha256 === artifact.sha256 &&
    entrypoint.artifact?.path === executable && entrypoint.artifact.sha256 === artifact.sha256 && entrypoint.artifact.bytes === artifact.size &&
    entrypoint.producerReceipt?.path === resultFile && entrypoint.producerReceipt.sha256 === records.resultSha256 &&
    entrypoint.buildOnly === true && entrypoint.publicationQualified === false;
}

/** `seal` command: copy the config and both receipts into a compact evidence tar beside a
 * handoff.json, re-prove that nothing changed, and publish the artifact names and digests.
 * @param {NodeJS.ProcessEnv} [environment] */
function runSeal(environment = process.env) {
  const suffix = ciSuffix(environment), temp = environment["RUNNER_TEMP"] || "",
    files = applicationFiles("windows", temp, suffix), { output, configFile, executable, resultFile, entrypoint: entrypointFile } = files,
    evidenceName = applicationBuildName("windows", suffix),
    evidenceRoot = path.join("/tmp", evidenceName), archive = path.join(temp, evidenceName + ".tar");
  const deadline = ciDeadline(environment);
  if (fs.realpathSync(temp) !== temp ||
      environment["BUILD_OUTPUT"] !== output || environment["CONFIG_FILE"] !== configFile || environment["EXECUTABLE"] !== executable ||
      environment["RESULT_FILE"] !== resultFile || environment["ENTRYPOINT_FILE"] !== entrypointFile ||
      fs.existsSync(evidenceRoot) || fs.existsSync(archive)) { throw new Error("Windows application seal paths differ from the CI work-root plan"); }
  const { value: config, sha256: configSha256 } = readCanonicalBuildJson(configFile, 8 << 20, "Windows application composed config"),
    { value: result, sha256: resultSha256 } = readCanonicalBuildJson(resultFile, 8 << 20, "Windows application producer receipt"),
    { value: entrypoint, sha256: entrypointSha256 } = readCanonicalBuildJson(entrypointFile, 8 << 20, "Windows application entrypoint receipt"),
    artifact = regularFileSnapshot(executable, "Windows application runtime executable", (1 << 30) - 1);
  checkBuild(sealedReceiptsValid(config, result, entrypoint, files, { configSha256, resultSha256, artifact }) && !fs.existsSync(evidenceRoot),
    "Windows application receipts, same-run GPU cohort or runtime executable failed sealing");
  const handoffSha256 = sealApplicationEvidence({ platform: "windows", evidenceName, archive, artifact, gpuHandoffs: config.application.gpuHandoffs,
    config: [ configFile, configSha256 ], producer: [ resultFile, resultSha256 ], entrypoint: [ entrypointFile, entrypointSha256 ],
    remainingMs: () => remainingMs(deadline, 5 * 60 * 1000, 0) });
  appendWorkflowOutputs(environment, {
    executable_sha256: artifact.sha256, build_handoff_bundle_sha256: fileHash(archive), build_handoff_sha256: handoffSha256,
  });
}

module.exports = { profiles, inputRows, runPins, runBuild, runSeal };

runNativeCiCli(require.main === module, args => ciCommand(args, "windows-application.js", {
  pins: runPins, build: runBuild, seal: runSeal,
}));
