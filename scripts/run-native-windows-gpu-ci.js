"use strict";

const { intelRoot, systemLib } = require("./native-windows-application");

// One Windows factory job reuses the original source/input producers and GPU builder.
// Downloaded tars are retired only after successful pinned restoration and admission.
const fs = require("node:fs"), path = require("node:path"), childProcess = require("node:child_process"),
  { spawnSync } = childProcess, { isDeepStrictEqual } = require("node:util");
const ciJob = require("./native-ci-job"), { validCiSuffix, canonicalDirectory } = ciJob, ciTar = ciJob,
  ciSources = require("./native-ci-linux-sources"), ciWindowsGpu = require("./native-ci-windows-controller"),
  ciWindowsLlvm = require("./native-ci-windows-llvm"), dpcppInputs = require("./native-dpcpp-cuda-inputs"),
  { invokeCli, buildPathsOverlap, commandSucceeded, checkBuild, hasExactBuildFields, fileHash, readBuildJson,
    readBuildJsonSnapshot, readHandoffJson, verifySourceInputs, handoffFile, isSha256, sha256Text,
    resolvedPath: absolutePath, containsBuildPath, canonicalFile, walkHandoffTree, sameIdentity, runChecked,
    verifyWorkflowReportFiles, acppGpuProfiles,
    gpuProfileBuildOrder: windowsGpuProfiles } = require("./build-source-inputs");
const { currentStaticSyclRecipe } = require("./native-release-sdk-inputs"),
  windowsHostSdkReader = require("./native-windows-application"),
  linuxLlvmToolReader = require("./native-linux-llvm-tools"),
  { windowsHostSdkInputs } = windowsHostSdkReader,
  { linuxLlvmToolHandoffInputs, linuxLlvmAcppFrontendInputs } = linuxLlvmToolReader,
  { vfsFiles } = require("./build-native-windows-controller"),
  { makeCompilerQuery, resolveOneapiCompiler, validateWindowsGpuConfig } = require("./build-native-windows-gpu"),
  { releaseBuildEnvironment, nativeSdkEnvironment } = require("./build-environment"),
  { pins: dpcppPins, sdkIdentity: dpcppSdkIdentity } = require("./native-dpcpp-pins"),
  { syclRevision } = require("./native-sycl-inputs"),
  hipHeaderReader = require("./native-rocm-hip-headers"),
  { windowsGpuHostSdkPins, windowsGpuDpcppManifest, windowsSourceRoots } = ciWindowsGpu,
  { boundedStepMs } = require("./ci/job");
// Reserve the producer's five-minute build minimum, seven-minute pack budget and admission margin.
const factoryReserveMs = 14 * 60 * 1000;

/** Keep ACPP plugin/frontend execution free of unrelated DPC++ or Intel loader state. @param {string} profile @param {string|null} dpcppRoot */
function windowsGpuLibraryPath(profile, dpcppRoot) {
  if (profile === "oneapi") { return path.join(intelRoot, "lib") + ":" + systemLib; }
  if (profile === "dpcpp" || profile === "dpcpp-opencl") {
    if (!dpcppRoot) { throw new Error("DPC++ profiles require their admitted compiler root"); }
    return path.join(dpcppRoot, "lib") + ":" + systemLib;
  }
  if (acppGpuProfiles.includes(profile)) { return systemLib; }
  throw new Error("Unsupported Windows GPU profile loader environment");
}

/** Build the exact ACPP input object passed to the public config composer.
 * @param {ReturnType<typeof windowsGpuCiJobPlan>} plan @param {string} windowsSdkRoot
 * @param {ReturnType<typeof windowsGpuHostSdkPins>} windowsSdkPins */
function windowsGpuAcppConfigInput(plan, windowsSdkRoot, windowsSdkPins) {
  const { acpp, dpcpp, cudaImages, hipHeaders, pins } = plan;
  if (!acpp) { throw new Error("The selected Windows GPU profile has no admitted ACPP inputs"); }
  return { windowsSdkRoot, windowsSdkPins, toolsRoot: plan.toolsRoot,
    toolsExpectation: { handoffSha256: pins["TOOLS_HANDOFF"] || "" }, frontendRoot: acpp.frontendRoot,
    frontendExpectation: { handoffSha256: pins["FRONTEND_HANDOFF"] || "" }, suffix: plan.suffix,
    acpp: { archive: acpp.sdkTar, bundleSha256: pins["ACPP_SDK_BUNDLE"] || "", root: acpp.sdkRoot,
      sourceRoot: acpp.source.preparedCheckout },
    ...(dpcpp ? { dpcppState: dpcpp, dpcppManifestSha256: pins["DPCPP_MANIFEST"] || "" } : {}),
    ...(cudaImages ? { cudaImages } : {}),
    ...(hipHeaders ? { hipHeaders: { root: hipHeaders.root, handoffSha256: pins["HIP_HEADERS_HANDOFF"] || "" }} : {}) };
}

/** Validate caller pins and derive only the maintained same-run paths; no mutation or compiler queries.
 * @param {string} profile */
function windowsGpuCiJobPlan(profile) {
  const environment = process.env;
  checkBuild(windowsGpuProfiles.includes(profile) && environment["MOM_BUILD_JOBS"] === ciJob.ciBuildJobs(environment),
    "Windows GPU CI stages only the five maintained factories with a valid job count");
  const paths = ciSources.ciPaths(), dpcpp = profile === "acpp-hip" ? null : ciSources.dpcppCudaInputsStatePaths(paths, environment),
    linux = dpcpp?.linux || ciSources.linuxSourceStatePaths(paths, environment),
    acppSource = acppGpuProfiles.includes(profile) ? ciSources.acppStatePaths(paths, environment) : null,
    factory = ciWindowsGpu.windowsGpuHandoffStatePaths(profile, environment), suffix = paths.suffix,
    dpcppPins = [ "DPCPP_BUNDLE", "DPCPP_MANIFEST" ], hipPins = [ "HIP_HEADERS_BUNDLE", "HIP_HEADERS_HANDOFF" ],
    acppPins = [ "ACPP_SOURCE_BUNDLE", "ACPP_SDK_BUNDLE", "FRONTEND_BUNDLE", "FRONTEND_HANDOFF" ],
    selected = [ "SOURCE_BUNDLE", "TOOLS_BUNDLE", "TOOLS_HANDOFF", ...(dpcpp ? dpcppPins : hipPins),
      ...(acppSource ? acppPins : []) ],
    pin = (/** @type {string} */ name) => environment["MOM_NATIVE_WINDOWS_GPU_" + name + "_SHA256"] || "",
    pins = Object.fromEntries(selected.map(name => [ name, pin(name) ]));
  checkBuild(Object.values(pins).every(isSha256),
    "Windows GPU CI requires every selected input's external same-run SHA-256 pin");
  checkBuild(![ ...dpcppPins, ...hipPins, ...acppPins ].some(name => !selected.includes(name) && pin(name)),
    "Windows GPU job received an input pin unused by its selected profile");
  const imagesPin = pin("IMAGES_BUNDLE"), needsImages = profile === "dpcpp" || profile === "acpp-cuda";
  checkBuild(needsImages ? isSha256(imagesPin) : imagesPin === "",
    "Only the DPC++ CUDA or ACPP CUDA factories require an external image-bundle SHA-256");
  const deadlineEpoch = environment["MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH"] || "";
  ciWindowsGpu.windowsGpuDeadlineBudget(deadlineEpoch, "build");
  const toolsName = "native-linux-llvm-tools-" + suffix, incoming = path.join(paths.runnerTemp, "incoming"),
    toolsParent = path.join(paths.runnerTemp, "windows-gpu-tools-" + suffix),
    configSource = path.join(paths.runnerTemp, "windows-gpu-" + profile + "-config-" + suffix + ".json"),
    windowsRootsFile = path.join(paths.runnerTemp, "windows-gpu-" + profile + "-source-roots-" + suffix + ".json"),
    { workRoot: sdkBase, metadataTar: sdkMetadata } = ciWindowsLlvm.windowsHostSdkPaths(paths.runnerTemp, suffix),
    imagesName = "mom-native-cuda-images-handoff-" + suffix,
    cudaImages = needsImages ? { archive: path.join(incoming, "native-linux-cuda-images-" + suffix + ".tar"),
      bundleSha256: imagesPin, root: path.join("/tmp", imagesName) } : null;
  const hipHeadersName = "native-rocm-hip-headers-" + suffix,
    hipHeaders = profile === "acpp-hip" ? { name: hipHeadersName, root: path.join("/tmp", hipHeadersName),
      archive: path.join(incoming, hipHeadersName + ".tar") } : null;
  const acpp = acppSource ? { source: acppSource, sourceTar: acppSource.incomingTar,
    sdkName: "mom-native-acpp-cuda-hip-sdk-" + suffix,
    sdkRoot: path.join("/tmp", "mom-native-acpp-cuda-hip-sdk-" + suffix),
    sdkTar: path.join(incoming, "native-linux-acpp-cuda-hip-sdk-" + suffix + ".tar"),
    frontendName: "native-linux-llvm-acpp-frontend-" + suffix,
    frontendRoot: path.join("/tmp", "native-linux-llvm-acpp-frontend-" + suffix),
    frontendTar: path.join(incoming, "native-linux-llvm-acpp-frontend-" + suffix + ".tar") } : null;
  return { paths, linux, dpcpp, acpp, hipHeaders, factory, suffix, pins, deadlineEpoch, toolsName, toolsParent,
    toolsRoot: path.join(toolsParent, toolsName), sourceTar: linux.incomingTar,
    dpcppTar: dpcpp ? path.join(incoming, path.basename(dpcpp.sdkTar)) : null, toolsTar: path.join(incoming, toolsName + ".tar"),
    configSource, windowsRootsFile, sdkBase, sdkMetadata, cudaImages, imagesName };
}

/** Reject path/report aliases and stale outputs before restoring or retiring any input. @param {string} profile */
function windowsGpuCiJobPreflight(profile) {
  const plan = windowsGpuCiJobPlan(profile), reports = [ process.env["GITHUB_OUTPUT"] || "", process.env["GITHUB_STEP_SUMMARY"] || "" ],
    fresh = [ plan.configSource, plan.windowsRootsFile, plan.toolsParent, plan.factory.root,
      plan.linux.source, plan.linux.prepared, ...(plan.dpcpp ? [ plan.dpcpp.root ] : []),
      ...(plan.acpp ? [ plan.acpp.source.source, plan.acpp.sdkRoot, plan.acpp.frontendRoot ] : []),
      ...(plan.hipHeaders ? [ plan.hipHeaders.root ] : []), plan.sdkBase, plan.sdkMetadata, plan.factory.archive,
      ...(plan.cudaImages ? [ plan.cudaImages.root ] : []) ];
  checkBuild(fs.realpathSync("/tmp") === "/tmp" && !fresh.some(file => fs.existsSync(file)),
    "Windows GPU CI requires fresh canonical input/output roots");
  verifyWorkflowReportFiles(reports, "Windows GPU workflow reports", { empty: [ true, true ]});
  checkBuild(!reports.some(file => fresh.some(root => buildPathsOverlap(root, file))),
    "Windows GPU workflow reports must be canonical empty files outside artifact roots");
  for (const { archive, pin } of windowsGpuDownloads(plan)) { ciTar.admitPinnedArchive(archive, pin); }
  return plan;
}

/** Keep every subprocess and restore within the original job deadline.
 * @param {ReturnType<typeof windowsGpuCiJobPlan>} plan @param {number} capMs @param {number} [reserveMs] */
function remaining(plan, capMs, reserveMs = 60000) {
  return boundedStepMs(Number(plan.deadlineEpoch) * 1000, capMs, reserveMs, "Windows GPU input preparation exhausted its job deadline");
}

/** Re-admit the restored same-run DPC++ bundle with its already verified manifest pin.
 * The caller must first verify the external bundle pin and restore this root from that tar.
 * @param {ReturnType<typeof ciSources.dpcppCudaInputsStatePaths>} state @param {string} manifestSha256 @param {string} sourceSha256 */
function admitWindowsGpuDpcppInputs(state, manifestSha256, sourceSha256) {
  const manifest = windowsGpuDpcppManifest(state.manifest, manifestSha256, sourceSha256);
  return dpcppInputs.auditDpcppCudaInputs(state, manifest, manifestSha256);
}

/** Preflight checks every external pin before the first restore. An archive without an immediate
 * reader stays on disk until the config composer has admitted it.
 * @param {ReturnType<typeof windowsGpuCiJobPlan>} plan */
function windowsGpuDownloads(plan) {
  const { paths, linux, dpcpp, acpp, cudaImages, hipHeaders, pins } = plan;
  /** @param {string} archive @param {string} pin @param {string} root
   * @param {(git:string)=>unknown} [admit] @param {string} [destination] */
  function input(archive, pin, root, admit, destination = "/tmp") {
    return { archive, pin, root, admit, destination };
  }
  const sourcePin = pins["SOURCE_BUNDLE"] || "",
    rows = [ input(plan.sourceTar, sourcePin, linux.sourceName, git => ciSources.verifyLinuxSources(paths, linux, git)) ];
  if (dpcpp) {
    rows.push(input(plan.dpcppTar || "", pins["DPCPP_BUNDLE"] || "", dpcpp.name,
      () => admitWindowsGpuDpcppInputs(dpcpp, pins["DPCPP_MANIFEST"] || "", sourcePin)));
  }
  rows.push(input(plan.toolsTar, pins["TOOLS_BUNDLE"] || "", plan.toolsName,
    () => linuxLlvmToolHandoffInputs(plan.toolsRoot, { handoffSha256: pins["TOOLS_HANDOFF"] || "" }), plan.toolsParent));
  if (acpp) {
    rows.push(input(acpp.sourceTar, pins["ACPP_SOURCE_BUNDLE"] || "", acpp.source.sourceName,
      git => ciSources.verifyAcppSource(paths, acpp.source, git)));
    rows.push(input(acpp.frontendTar, pins["FRONTEND_BUNDLE"] || "", acpp.frontendName,
      () => linuxLlvmAcppFrontendInputs(acpp.frontendRoot, { handoffSha256: pins["FRONTEND_HANDOFF"] || "" })));
    rows.push(input(acpp.sdkTar, pins["ACPP_SDK_BUNDLE"] || "", acpp.sdkName));
  }
  if (cudaImages) { rows.push(input(cudaImages.archive, cudaImages.bundleSha256, plan.imagesName)); }
  if (hipHeaders) { rows.push(input(hipHeaders.archive, pins["HIP_HEADERS_BUNDLE"] || "", hipHeaders.name)); }
  return rows;
}

/** Run one existing factory producer; no runtime or hardware test is performed. @param {string} profile */
function runWindowsGpuCiJob(profile) {
  const plan = windowsGpuCiJobPreflight(profile), { paths, linux, dpcpp, acpp, pins } = plan,
    git = fs.realpathSync("/usr/bin/git"), downloads = windowsGpuDownloads(plan);
  for (const { archive, pin, root, admit, destination } of downloads) {
    if (destination === plan.toolsParent) { fs.mkdirSync(destination, { mode: 0o700 }); }
    // restorePinnedState enforces the four-GiB disk reserve for each cohort.
    ciTar.restorePinnedState(archive, pin, [ root ], destination, Number.POSITIVE_INFINITY, capMs => remaining(plan, capMs));
    if (admit) {
      admit(git);
      fs.unlinkSync(archive);
    }
  }

  const windowsSources = windowsSourceRoots(linux, plan.windowsRootsFile);
  // GNU timeout owns a process group, so deadline expiry also terminates Git/patch children.
  const prepareMs = remaining(plan, 10 * 60 * 1000, factoryReserveMs);
  runChecked("/usr/bin/timeout", [ "--signal=TERM", "--kill-after=5s", Math.floor(prepareMs / 1000) + "s", process.execPath,
    path.join(__dirname, "prepare-native-sdk-sources.js"), "windows", plan.windowsRootsFile, windowsSources ],
  { env: paths.env, stdio: "inherit", timeout: prepareMs + 10000 }, "Bounded Windows GPU source preparation failed");
  remaining(plan, 25 * 60 * 1000, factoryReserveMs);
  const sdkDeadline = Math.floor(Math.min(Date.now() + 25 * 60 * 1000,
      Number(plan.deadlineEpoch) * 1000 - factoryReserveMs) / 1000),
    sdkEnvironment = ciWindowsLlvm.windowsHostSdkEnvironment(paths.runnerTemp, plan.suffix, sdkDeadline),
    sdkRoot = sdkEnvironment.MOM_NATIVE_WINDOWS_HOST_SDK_OUTPUT_DIR;
  Object.assign(process.env, sdkEnvironment);
  const sdkProducer = ciWindowsLlvm.buildWindowsHostSdkSourcesCi();
  // Match standalone compiler queries/builds without borrowing another profile's runtime.
  process.env["LD_LIBRARY_PATH"] = windowsGpuLibraryPath(profile, dpcpp?.dpcppRoot || null);
  const windowsSdkPins = windowsGpuHostSdkPins(sdkRoot, sdkProducer),
    toolsExpectation = { handoffSha256: pins["TOOLS_HANDOFF"] || "" };
  /** @type {{configBytes:Buffer,configSha256:string}} */
  let produced;
  if (acpp) {
    produced = windowsNativeAcppGpuConfig(/** @type {"acpp-cuda"|"acpp-hip"} */ (profile),
      windowsGpuAcppConfigInput(plan, sdkRoot, windowsSdkPins));
  } else {
    if (!dpcpp) { throw new Error("The selected DPC++ factory has no admitted compiler input"); }
    produced = windowsNativeGpuConfig(profile, { windowsSdkRoot: sdkRoot, windowsSdkPins,
      windowsSourcesFile: path.join(windowsSources, "sources.json"), dpcppState: dpcpp,
      dpcppManifestSha256: pins["DPCPP_MANIFEST"] || "", toolsRoot: plan.toolsRoot,
      toolsExpectation, suffix: plan.suffix, compilerRoot: profile === "oneapi" ? intelRoot : dpcpp.dpcppRoot,
      ...(plan.cudaImages ? { cudaImages: plan.cudaImages } : {}) });
  }
  for (const { archive, admit } of downloads) { if (!admit) { fs.unlinkSync(archive); } }
  fs.writeFileSync(plan.configSource, produced.configBytes, { flag: "wx", mode: 0o444 });
  ciWindowsGpu.buildWindowsGpuProfileCi(profile, plan.configSource, produced.configSha256);
}

const dpcppSdkHeaders = Object.freeze([
  "CL/cl.h", "CL/cl_ext.h", "CL/cl_platform.h", "CL/cl_version.h",
  "sycl/device_aspect_macros.hpp", "sycl/feature_test.hpp", "sycl/version.hpp",
  "unified-runtime/ur_api.h", "unified-runtime/ur_api_funcs.def",
]);
const toolNames = [ "bin/llvm-nm", "bin/llvm-readobj", "bin/llvm-objcopy" ];
const urHeaders = Object.freeze([ "ur_api.h", "ur_api_funcs.def" ]);
const windowsSdkVirtualIncludeRoots = Object.freeze([
  "/mom-sdk/msvc/include", "/mom-sdk/sdk/include/ucrt", "/mom-sdk/sdk/include/shared",
  "/mom-sdk/sdk/include/um", "/mom-sdk/sdk/include/winrt",
]);
/** @typedef {ReturnType<typeof import("./native-ci-linux-sources").dpcppCudaInputsStatePaths>} DpcppCudaInputsState */
/** @typedef {{resourceInclude:string,syclInclude:string,dpcppInclude:string,dpcppSyclInclude:string,urInclude:string,windowsSdkIncludeRoots:string[]}} WindowsGpuIncludePlanInput */
/** @typedef {WindowsGpuIncludePlanInput} WindowsOneapiIncludePlanInput */
/** @typedef {{root:string,archiveSha256:string,marker:{path:string,sha256:string},clang:{path:string,sha256:string},clangxx:{path:string,sha256:string},clangVersion:string}} DpcppCompilerRecord */

function stableRegular(/** @type {string} */ file, /** @type {string} */ label, /** @type {number} */ maximum) {
  const { bytes, sha256 } = handoffFile(file, maximum, label);
  return { bytes, sha256 };
}

/** Read the externally pinned bytes before parsing, retaining stable canonical-file checks.
 * @param {string} file @param {string} label @param {number} maximum @param {string} expectedSha256 */
function readPinnedRegularJson(file, label, maximum, expectedSha256) {
  const pin = stableRegular(file, label, maximum), message = label + " differs from its external pin";
  checkBuild(pin.sha256 === expectedSha256, message);
  return { value: readBuildJsonSnapshot(file, maximum, { sha256: expectedSha256, message }).value, pin };
}

function containedFile(/** @type {string} */ root, /** @type {string} */ file, /** @type {string} */ label) {
  canonicalFile(file, label);
  checkBuild(containsBuildPath(root, file), label + " is not a regular file beneath its admitted root");
  return file;
}

/** Shared bounded tar inspection budget & listing check for ACPP SDK and CUDA images.
 * @param {string} archive @param {string} rootName @param {number} maxExpanded @param {string} label */
function inspectPinnedTar(archive, rootName, maxExpanded, label) {
  const ci = require("./native-ci-job"), deadline = Date.now() + maxWindowsAcppTarInspectionMs,
    remainingMs = () => {
      const ms = deadline - Date.now();
      checkBuild(ms >= 1000, label + " tar inspection exceeded its shared five-minute budget");
      return ms;
    }, members = ci.listState(archive, [ rootName ], remainingMs());
  checkBuild(members.length <= 200000 && new Set(members.map(name => name.endsWith("/") ? name.slice(0, -1) : name)).size === members.length,
    label + " tar has duplicate or excessive members");
  const expandedBytes = ci.tarExpandedBytes(archive, members.length, remainingMs());
  checkBuild(expandedBytes <= maxExpanded, label + " tar exceeds its expanded-size bound");
  const memberPin = (/** @type {string} */ member, /** @type {number} */ limit) =>
    tarMemberPin(archive, member, limit, remainingMs());
  return { members, memberPin };
}

/** Strip ambient toolchain/loader environment variables and pin PATH/LC_ALL to `binDir`.
 * @param {NodeJS.ProcessEnv} base @param {string} binDir @param {RegExp} strip */
function isolatedToolEnv(base, binDir, strip) {
  const env = { ...base };
  for (const key of Object.keys(env)) { if (strip.test(key)) { delete env[key]; } }
  env["PATH"] = [ binDir, "/usr/bin", "/bin" ].join(path.delimiter);
  env["LC_ALL"] = "C"; env["LANG"] = "C";
  return env;
}

const maxWindowsAcppSdkArchiveBytes = 16 * 1024 ** 3, maxWindowsAcppSdkExpandedBytes = 32 * 1024 ** 3,
  maxWindowsAcppGeneratedFiles = 64, maxWindowsAcppGeneratedBytes = 16 * 1024 ** 2,
  maxWindowsAcppGeneratedDirectories = 128, maxWindowsAcppGeneratedDepth = 8, maxWindowsAcppTarInspectionMs = 5 * 60 * 1000;

/** Admit only the selected compiler plugin and generated headers from the externally pinned,
 * unchanged same-run ACPP build handoff. The tar SHA is a trusted workflow handoff pin, not publisher authentication.
 * @param {{archive:string,bundleSha256:string,root:string,sourceRoot:string}} input @param {string} suffix */
function windowsNativeAcppInputs(input, suffix) {
  checkBuild(process.platform === "linux" && process.arch === "x64" && hasExactBuildFields(input, [ "archive", "bundleSha256", "root", "sourceRoot" ]) &&
    validCiSuffix(suffix) && isSha256(input.bundleSha256),
  "Windows ACPP inputs require the exact same-run Linux handoff and archive pin");
  const runnerTemp = process.env["RUNNER_TEMP"] || "", incoming = path.join(runnerTemp, "incoming"),
    sdkName = "mom-native-acpp-cuda-hip-sdk-" + suffix, sdkRoot = path.join("/tmp", sdkName), build = path.join(sdkRoot, "build"),
    sourceName = "mom-native-acpp-prerequisites-" + suffix, sourceRoot = path.join("/tmp", sourceName, "prepared", "acpp"),
    archive = path.join(incoming, "native-linux-acpp-cuda-hip-sdk-" + suffix + ".tar");
  checkBuild(path.isAbsolute(runnerTemp) && path.resolve(runnerTemp) === runnerTemp && fs.realpathSync(runnerTemp) === runnerTemp &&
    fs.realpathSync(incoming) === incoming && input.archive === archive && input.root === sdkRoot && input.sourceRoot === sourceRoot,
  "Windows ACPP input paths differ from the canonical same-run roots");
  canonicalDirectory(sdkRoot, "Restored ACPP SDK root"); canonicalDirectory(build, "Restored ACPP build root");
  canonicalDirectory(sourceRoot, "Prepared ACPP source root");

  const archivePin = stableRegular(archive, "ACPP SDK bundle", maxWindowsAcppSdkArchiveBytes);
  checkBuild(archivePin.sha256 === input.bundleSha256, "ACPP SDK tar differs from its external same-run pin");
  const { members, memberPin } = inspectPinnedTar(archive, sdkName, maxWindowsAcppSdkExpandedBytes, "ACPP SDK");

  const resultFile = path.join(sdkRoot, "result.json"), planFile = path.join(sdkRoot, "plan.json"),
    { pin: resultPin, value: result } = readHandoffJson(resultFile, 8 << 20, "Original ACPP producer result"),
    { pin: planPin, value: plan } = readHandoffJson(planFile, 8 << 20, "Original ACPP producer plan"),
    inputs = result.inputs;
  checkBuild(result.version === 1 && result.backend === "cuda-hip" && result.revision === syclRevision && result.cudaVersion === 12090 &&
    result.buildOnly === true && result.publicationQualified === false && result.executed !== true &&
    inputs && typeof inputs === "object" && !Array.isArray(inputs) && inputs.source === sourceRoot && inputs.build === build &&
    absolutePath(inputs.cxx) && Array.isArray(inputs.flags) && inputs.flags.length <= 128 &&
    !inputs.flags.some((/** @type {unknown} */ flag) => typeof flag !== "string" || flag.length > 4096 || flag.includes("\0")) &&
    Array.isArray(inputs.libraries) && inputs.libraries.length && inputs.libraries.length <= 512 &&
    !inputs.libraries.some((/** @type {unknown} */ file) => !absolutePath(file)) && Array.isArray(inputs.links) && inputs.links.length && inputs.links.length <= 4096 &&
    !inputs.links.some((/** @type {unknown} */ flag) => typeof flag !== "string" || flag.length > 4096 || flag.includes("\0")) &&
    plan && typeof plan === "object" && plan.version === "21.1.8" &&
    isDeepStrictEqual(plan.admitted, { source: sourceRoot, revision: syclRevision }) && Array.isArray(plan.commands) && plan.commands.length === 2 &&
    !plan.commands.some((/** @type {unknown} */ command) => !Array.isArray(command) || !command.length || command.length > 1024 ||
      command.some((/** @type {unknown} */ token) => typeof token !== "string" || token.length > 4096 || token.includes("\0"))) &&
    isDeepStrictEqual(plan.hostCompilers, result.hostCompilers) && isDeepStrictEqual(plan.hostCompilerInputs, result.hostCompilerInputs) &&
    isDeepStrictEqual(plan.compilerVersions, result.compilerVersions) && isDeepStrictEqual(plan.fingerprints, result.fingerprints) &&
    isDeepStrictEqual(plan.recipe, result.recipe),
  "Original ACPP receipt/plan does not bind the pinned same-run source and build");
  verifySourceInputs(result.recipe, currentStaticSyclRecipe(), "Transported AdaptiveCpp SDK recipe");
  const plugin = path.join(build, "src/compiler/libacpp-clang.so"), pluginFlags = inputs.flags.filter((/** @type {string} */ flag) => flag.startsWith("-fplugin=")),
    passPluginFlags = inputs.flags.filter((/** @type {string} */ flag) => flag.startsWith("-fpass-plugin="));
  checkBuild(pluginFlags.length === 1 && passPluginFlags.length === 1 && pluginFlags[0] === "-fplugin=" + plugin &&
    passPluginFlags[0] === "-fpass-plugin=" + plugin,
  "Original ACPP flags do not select the exact in-tree LLVM plugin");
  const pluginFile = containedFile(sdkRoot, plugin, "Restored ACPP LLVM plugin"), pluginPin = stableRegular(pluginFile, "Restored ACPP LLVM plugin", 128 << 20),
    pluginMember = sdkName + "/build/src/compiler/libacpp-clang.so";
  checkBuild(members.includes(pluginMember) && members.includes(sdkName + "/result.json") && members.includes(sdkName + "/plan.json"),
    "Pinned ACPP tar omits a selected plugin or original producer receipt");

  const generatedInclude = path.join(build, "include"), generatedRelative = "build/include",
    configMember = sdkName + "/" + generatedRelative + "/hipSYCL/common/config.hpp",
    configFile = path.join(generatedInclude, "hipSYCL/common/config.hpp");
  if (!members.includes(configMember)) { throw new Error("Pinned ACPP tar omits the generated hipSYCL config header"); }
  canonicalDirectory(generatedInclude, "Restored ACPP generated include root");
  const configPin = stableRegular(containedFile(sdkRoot, configFile, "Restored ACPP generated config header"),
    "Restored ACPP generated config header", 16 << 20);

  const generatedFiles = generatedIncludeInventory(generatedInclude);
  const generatedMembers = members.filter(name => !name.endsWith("/") && name.startsWith(sdkName + "/" + generatedRelative + "/"))
    .map(name => name.slice((sdkName + "/" + generatedRelative + "/").length)).sort();
  checkBuild(isDeepStrictEqual(generatedMembers, generatedFiles.map(file => file.path)),
    "Restored ACPP generated headers differ from the pinned tar member set");
  for (const file of generatedFiles) {
    const pin = memberPin(sdkName + "/" + generatedRelative + "/" + file.path, 16 << 20);
    checkBuild(pin.bytes === file.bytes && pin.sha256 === file.sha256,
      "Restored ACPP generated header differs from the externally pinned tar member");
  }

  const sourceReceiptFile = path.join(path.dirname(sourceRoot), "sources.json"), sourceReceiptPin = stableRegular(sourceReceiptFile,
      "Prepared ACPP source receipt", 16 << 20), sourceHeaderRelative = "include/hipSYCL/glue/llvm-sscp/hcf_registration.hpp",
    sourceHeader = path.join(sourceRoot, ...sourceHeaderRelative.split("/"));
  /** @param {string} file */ const admitSource = (file) => {
    const sourceReceipt = require("./prepare-native-sdk-sources").verifyPreparedSdkSources(file, "acpp"), acpp = sourceReceipt?.prepared?.acpp,
      headerPin = stableRegular(sourceHeader, "Prepared ACPP HCF registration header", 16 << 20);
    checkBuild(sourceReceipt.version === 2 && sourceReceipt.target === "acpp" && acpp?.root === sourceRoot &&
      acpp?.revision === syclRevision && acpp.files?.[sourceHeaderRelative] === headerPin.sha256,
    "Prepared ACPP source receipt does not bind the required HCF registration header");
    return { receipt: sourceReceipt, header: headerPin };
  };
  const sourceBefore = admitSource(sourceReceiptFile),
    restored = [ resultPin, planPin, pluginPin ].map(({ bytes, sha256 }) => ({ bytes, sha256 })),
    pinned = [ memberPin(sdkName + "/result.json", 16 << 20), memberPin(sdkName + "/plan.json", 16 << 20),
      memberPin(pluginMember, 128 << 20) ];
  checkBuild(isDeepStrictEqual(restored, pinned),
    "Restored ACPP receipt, plugin or config header differs from the externally pinned tar member");
  const sourceAfter = admitSource(sourceReceiptFile), generatedAfter = generatedIncludeInventory(generatedInclude);
  checkBuild(isDeepStrictEqual(sourceBefore, sourceAfter) && sourceReceiptPin.sha256 === stableRegular(sourceReceiptFile, "Prepared ACPP source receipt", 16 << 20).sha256 &&
    sourceBefore.header.sha256 === fileHash(sourceHeader) && isDeepStrictEqual(generatedFiles, generatedAfter) &&
    pluginPin.sha256 === stableRegular(pluginFile, "Restored ACPP LLVM plugin", 128 << 20).sha256 &&
    configPin.sha256 === stableRegular(configFile, "Restored ACPP generated config header", 16 << 20).sha256 &&
    archivePin.sha256 === stableRegular(archive, "ACPP SDK bundle", maxWindowsAcppSdkArchiveBytes).sha256 &&
    resultPin.sha256 === stableRegular(resultFile, "Original ACPP producer result", 16 << 20).sha256 &&
    planPin.sha256 === stableRegular(planFile, "Original ACPP producer plan", 16 << 20).sha256,
  "ACPP source, bundle, receipt, plugin or generated headers changed during admission");
  return { source: sourceRoot, generatedInclude, plugin,
    hashes: { bundleSha256: archivePin.sha256, bundleBytes: archivePin.bytes, resultSha256: resultPin.sha256, planSha256: planPin.sha256,
      sourceReceiptSha256: sourceReceiptPin.sha256, sourceHeaderSha256: sourceBefore.header.sha256,
      pluginSha256: pluginPin.sha256, generatedConfigSha256: configPin.sha256,
      generatedIncludeSha256: sha256Text(JSON.stringify(generatedFiles)) },
    generatedFiles };
}

/** Hash one exact selected file from the pinned GNU tar member without extracting anything else.
 * @param {string} archive @param {string} member @param {number} maximum @param {number} timeoutMs */
function tarMemberPin(archive, member, maximum, timeoutMs) {
  checkBuild(Number.isSafeInteger(timeoutMs) && timeoutMs >= 1000 && timeoutMs <= maxWindowsAcppTarInspectionMs,
    "ACPP tar member read is outside its shared inspection budget");
  const result = spawnSync("/usr/bin/tar", [ "--extract", "--to-stdout", "--file", archive, "--", member ],
    { timeout: timeoutMs, maxBuffer: maximum });
  if (!commandSucceeded(result) || !Buffer.isBuffer(result.stdout) || result.stdout.length > maximum) {
    throw new Error("Cannot read selected ACPP member from the pinned tar: " + path.posix.basename(member), { cause: result.error });
  }
  return { bytes: result.stdout.length, sha256: sha256Text(result.stdout) };
}

/** @param {string} root @returns {Array<{path:string,bytes:number,sha256:string}>} */
function generatedIncludeInventory(root) {
  let bytes = 0;
  return walkHandoffTree(root, { label: "Generated ACPP include tree", maxDepth: maxWindowsAcppGeneratedDepth,
    maxEntries: maxWindowsAcppGeneratedFiles + maxWindowsAcppGeneratedDirectories,
    maxFiles: maxWindowsAcppGeneratedFiles, maxDirectories: maxWindowsAcppGeneratedDirectories, allowSymlinks: false },
  (file, relative) => {
    const pin = stableRegular(file, "Generated ACPP header", 16 << 20);
    bytes += pin.bytes;
    checkBuild(Number.isSafeInteger(bytes) && bytes <= maxWindowsAcppGeneratedBytes,
      "Generated ACPP include tree exceeds its byte bound");
    return { path: relative, ...pin };
  }).files;
}

/** @param {unknown} value */
function canonicalIncludePath(value) {
  return typeof value === "string" && path.isAbsolute(value) && path.resolve(value) === value && !/[\r\n\0]/.test(value);
}

/** @param {unknown} roots */
function validVirtualRoots(roots) {
  return Array.isArray(roots) && roots.length === windowsSdkVirtualIncludeRoots.length &&
    roots.every((root, index) => root === windowsSdkVirtualIncludeRoots[index]);
}

/** Derive ordered include and selected-header paths without treating SDK VFS names as host paths. */
function windowsNativeGpuIncludePlan(/** @type {WindowsGpuIncludePlanInput} */ input) {
  const keys = [ "resourceInclude", "syclInclude", "dpcppInclude", "dpcppSyclInclude", "urInclude", "windowsSdkIncludeRoots" ];
  if (!hasExactBuildFields(input, keys)) { throw new Error("Windows GPU include roots do not match the pinned physical and SDK VFS layout"); }
  const physicalRoots = [ input.resourceInclude, input.syclInclude, input.dpcppInclude, input.dpcppSyclInclude, input.urInclude ];
  checkBuild(physicalRoots.every(canonicalIncludePath) && validVirtualRoots(input.windowsSdkIncludeRoots),
    "Windows GPU include roots do not match the pinned physical and SDK VFS layout");
  checkBuild(input.dpcppSyclInclude === path.join(input.dpcppInclude, "sycl"),
    "Windows GPU DPC++ SYCL include root is not beneath the admitted SDK include root");
  const includeRoots = [ ...physicalRoots, ...input.windowsSdkIncludeRoots ];
  if (new Set(includeRoots).size !== includeRoots.length) { throw new Error("Windows GPU config has duplicate include roots"); }
  return {
    includeRoots, dpcppHeaders: dpcppSdkHeaders.map(relative => path.join(input.dpcppInclude, ...relative.split("/"))),
    urHeaders: urHeaders.map(relative => path.join(input.urInclude, "unified-runtime", relative)),
  };
}

/** Resolve only the pinned DPC++ SDK's two frontend drivers and resource headers.
 * @param {string} root @param {DpcppCompilerRecord} record @param {NodeJS.ProcessEnv} environment
 * @param {(command:string,args:string[],options:import("node:child_process").SpawnSyncOptionsWithStringEncoding)=>import("node:child_process").SpawnSyncReturns<string>} [spawn] */
function resolveDpcppCompiler(root, record, environment, spawn = spawnSync) {
  canonicalDirectory(root, "DPC++ SDK compiler root");
  checkBuild(record && typeof record === "object", "DPC++ frontend does not match the admitted SDK record");
  const rows = /** @type {Array<[string, DpcppCompilerRecord["marker"]]>} */ ([
    [ ".mom-toolchain-sha256", record.marker ], [ "bin/clang", record.clang ], [ "bin/clang++", record.clangxx ]]);
  if (record.root !== root || record.archiveSha256 !== dpcppPins.sdk || typeof record.clangVersion !== "string" || !record.clangVersion ||
      rows.some(([ relative, row ]) => !hasExactBuildFields(row, [ "path", "sha256" ]) || row.path !== path.join(root, relative) ||
        !isSha256(row.sha256))) { throw new Error("DPC++ frontend does not match the admitted SDK record"); }
  const inputs = /** @type {Record<string,string>} */ ({});
  for (const [ relative, row ] of rows) {
    const file = /** @type {string} */ (row.path), before = fs.statSync(file, { bigint: true }), real = fs.realpathSync(file);
    checkBuild(before.isFile() && containsBuildPath(root, real) &&
      (!relative.startsWith("bin/") || (before.mode & 0o111n) !== 0n),
    "DPC++ frontend input is missing, non-executable, or outside its SDK: " + relative);
    const sha256 = fileHash(file), after = fs.statSync(file, { bigint: true });
    checkBuild(sameIdentity(before, after, false) && sha256 === row.sha256,
      "DPC++ frontend input changed or differs from its receipt: " + relative);
    if (relative === ".mom-toolchain-sha256") { dpcppSdkIdentity(record.clangVersion, fs.readFileSync(file, "utf8")); }
    inputs[file] = sha256;
  }
  const query = makeCompilerQuery(spawn, environment, "DPC++");
  const clang = path.join(root, "bin/clang"), clangxx = path.join(root, "bin/clang++");
  for (const [ file, label ] of /** @type {Array<[string,string]>} */ ([[ clangxx, "clang++" ], [ clang, "clang" ]])) {
    const version = query(file, [ "--version" ], label + " version");
    dpcppSdkIdentity(version, fs.readFileSync(path.join(root, ".mom-toolchain-sha256"), "utf8"));
    if (version !== record.clangVersion) { throw new Error("DPC++ " + label + " version differs from the admitted SDK record"); }
  }
  const resourceDirs = /** @type {string[]} */ ([ clangxx, clang ].map((file, index) => canonicalSdkDirectory(root,
    query(file, [ "--print-resource-dir" ], index === 0 ? "clang++ resource directory" : "clang resource directory"))));
  const resourceDir = resourceDirs[0] || "";
  if (!resourceDir || resourceDir !== resourceDirs[1]) { throw new Error("DPC++ clang and clang++ resource directories differ"); }
  const resourceInclude = canonicalSdkDirectory(root, path.join(resourceDir, "include"));
  for (const [ , row ] of rows) {
    if (fileHash(row.path) !== row.sha256) { throw new Error("DPC++ frontend input changed during compiler queries: " + row.path); }
  }
  return { root, tools: { clang: clangxx, clangC: clang }, resourceDir, resourceInclude, inputs };
}

function canonicalSdkDirectory(/** @type {string} */ root, /** @type {string} */ directory) {
  checkBuild(canonicalIncludePath(directory), "DPC++ resource directory is not canonical");
  const stat = fs.statSync(directory), real = fs.realpathSync(directory);
  checkBuild(stat.isDirectory() && containsBuildPath(root, real),
    "DPC++ resource directory is outside the admitted SDK");
  return real;
}

/** Validate virtual SDK roots against the admitted VFS and physical file inventory. */
function validateWindowsSdkVfsRoots(/** @type {ReturnType<typeof windowsHostSdkInputs>} */ host) {
  const overlay = readBuildJson(host.overlayPath), virtualFiles = vfsFiles(host.overlayPath), insensitive = overlay?.["case-sensitive"] === false;
  checkBuild(overlay && Array.isArray(overlay.roots) && overlay.roots.length === virtualFiles.size &&
    validVirtualRoots(host.sdk.includeRoots),
  "Windows host-SDK virtual include roots differ from the pinned VFS layout");
  const rootKeys = host.sdk.includeRoots.map((/** @type {string} */ root) => insensitive ? root.toLowerCase() : root),
    counts = new Map(rootKeys.map((/** @type {string} */ root) => [ root, 0 ]));
  for (const [ virtualFile, physicalFile ] of virtualFiles) {
    const virtualKey = insensitive ? virtualFile.toLowerCase() : virtualFile;
    const matches = rootKeys.filter((/** @type {string} */ root) => virtualKey.startsWith(root + "/"));
    checkBuild(matches.length === 1 && path.isAbsolute(physicalFile) && path.resolve(physicalFile) === physicalFile,
      "Windows host-SDK VFS file is outside its virtual include roots");
    const relative = path.relative(host.sdkRoot, physicalFile), row = host.files.get(relative.normalize("NFC").toLowerCase());
    checkBuild(containsBuildPath(host.sdkRoot, physicalFile) && row &&
      row.path === relative && path.join(host.sdkRoot, row.path) === physicalFile,
    "Windows host-SDK VFS target is not in its admitted physical inventory");
    counts.set(matches[0], (counts.get(matches[0]) || 0) + 1);
  }
  if ([ ...counts.values() ].some(count => count < 1)) { throw new Error("Windows host-SDK VFS has an empty declared include root"); }
  return host.sdk.includeRoots;
}

/**
 * Build a deterministic oneAPI, DPC++, or DPC++ OpenCL GPU descriptor without compiling or writing receipts.
 * @param {string} profile
 * @param {{windowsSdkRoot:string,windowsSdkPins:{resultSha256:string,descriptorSha256:string,filesSha256:string,overlaySha256:string},
 * windowsSourcesFile:string,dpcppState:DpcppCudaInputsState,dpcppManifestSha256:string,
 * toolsRoot:string,toolsExpectation:{handoffSha256:string},compilerRoot:string,suffix:string,
 * cudaImages?:{archive:string,bundleSha256:string,root:string}}} input
 */
function windowsNativeGpuConfig(profile, input) {
  const baseInputKeys = [ "windowsSdkRoot", "windowsSdkPins", "windowsSourcesFile", "dpcppState", "dpcppManifestSha256",
      "toolsRoot", "toolsExpectation", "compilerRoot", "suffix" ], inputKeys = profile === "dpcpp" ? [ ...baseInputKeys, "cudaImages" ] : baseInputKeys;
  checkBuild(hasExactBuildFields(input, inputKeys) && isSha256(input.dpcppManifestSha256) &&
    hasExactBuildFields(input.toolsExpectation, [ "handoffSha256" ]) && validCiSuffix(input.suffix) &&
    isSha256(input.toolsExpectation.handoffSha256) && typeof input.windowsSdkRoot === "string" &&
    path.isAbsolute(input.windowsSdkRoot) && typeof input.windowsSourcesFile === "string" &&
    path.isAbsolute(input.windowsSourcesFile) && typeof input.toolsRoot === "string" &&
    path.isAbsolute(input.toolsRoot) && typeof input.compilerRoot === "string" && path.isAbsolute(input.compilerRoot),
  "Windows GPU config requires exact same-run inputs and external pins");
  if (![ "oneapi", "dpcpp", "dpcpp-opencl" ].includes(profile)) { throw new Error("Unsupported Windows GPU config profile"); }
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Windows GPU config is composed on Linux x64 only"); }

  const { suffix, dpcppState: state } = input;
  verifyCudaInputPaths(state, suffix);
  const expectedSourcesFile = path.join(state.linux.prepared, "windows", "sources.json");
  if (input.windowsSourcesFile !== expectedSourcesFile) { throw new Error("Windows SYCL source receipt must be the same-run prepared Windows view"); }
  const sourceReceiptPin = stableRegular(input.windowsSourcesFile, "Windows SYCL source receipt", 8 << 20);
  const sources = require("./prepare-native-sdk-sources").verifyPreparedSdkSources(input.windowsSourcesFile, "windows");
  checkBuild(fileHash(input.windowsSourcesFile) === sourceReceiptPin.sha256 && sources.target === "windows" &&
    sources.prepared?.dpcpp?.root === path.join(state.linux.prepared, "windows", "dpcpp"),
  "Windows SYCL source receipt changed or has a different run-scoped root");
  const sourceRoot = canonicalDirectory(sources.prepared.dpcpp.root, "Prepared Windows DPC++ source root");

  const { manifest: dpcppManifest, manifestPin } = admitCudaManifest(state, input.dpcppManifestSha256);
  const tools = linuxLlvmToolHandoffInputs(input.toolsRoot, input.toolsExpectation);
  for (const name of toolNames) {
    const row = tools.files[name];
    checkBuild(row && row.type === "file" && isSha256(row.sha256),
      "Linux LLVM handoff is missing a selected Windows GPU tool: " + name);
  }
  // Reject a foreign-run metadata archive before any compiler subprocess is invoked.
  verifySdkRoot(input.windowsSdkRoot, suffix);
  const host = windowsHostSdkInputs(input.windowsSdkRoot, input.windowsSdkPins);
  /** @type {ReturnType<typeof windowsNativeGpuCudaImages> | null} */ let cudaImages = null;
  if (profile === "dpcpp") {
    if (!input.cudaImages) { throw new Error("DPC++ requires its same-run CUDA image handoff"); }
    cudaImages = windowsNativeGpuCudaImages(input.cudaImages, suffix);
  }
  const built = composeWindowsDpcppGpuConfig(profile, { compilerRoot: input.compilerRoot, sourceRoot,
    dpcppRoot: state.dpcppRoot, cudaRoot: state.cudaRoot, dpcppManifest, host, tools, cudaImages });
  const admittedInputHashes = {
    windowsSdk: { ...host.pins }, windowsSources: { receipt: sourceReceiptPin.sha256, dpcppPreparedInventorySha256:
      sha256Text(JSON.stringify(sources.prepared.dpcpp.files)) },
    dpcppCuda: { manifestSha256: manifestPin.sha256, sourceTarSha256: dpcppManifest.source.tarSha256,
      sdkArchiveSha256: dpcppManifest.dpcpp.archiveSha256, selectedHeaders: built.selectedHeaders },
    linuxLlvmTools: toolEvidence(tools, input.toolsExpectation.handoffSha256),
    ...(cudaImages ? { cudaImages: cudaImages.hashes } : {}),
    compiler: built.compiler,
  };
  return { config: built.config, configBytes: built.configBytes, configSha256: built.configSha256,
    admittedInputHashes };
}

/** Shared local/CI construction AFTER the caller admits source, SDK and tool receipts.
 * No transport identity is invented here. Keep header-ABI and compiler checks shared;
 * CI's wrapper additionally binds its exact run-scoped paths and external handoff pins.
 * @param {string} profile
 * @param {{compilerRoot:string,sourceRoot:string,dpcppRoot:string,cudaRoot?:string,dpcppManifest:any,
 * host:ReturnType<typeof windowsHostSdkInputs>,tools:{llvmNm:string,toolRoot:string},
 * cudaImages:Pick<ReturnType<typeof windowsNativeGpuCudaImages>,"include">|null}} input */
function composeWindowsDpcppGpuConfig(profile, input) {
  checkBuild([ "oneapi", "dpcpp", "dpcpp-opencl" ].includes(profile) && process.platform === "linux" && process.arch === "x64",
    "Windows DPC++ GPU descriptors require a maintained profile on Linux x64");
  const { host, tools, dpcppManifest, cudaImages } = input,
    sourceRoot = canonicalDirectory(input.sourceRoot, "Prepared Windows DPC++ source root"),
    dpcppRoot = canonicalDirectory(input.dpcppRoot, "Pinned DPC++ SDK root"),
    compiler = canonicalDirectory(input.compilerRoot, profile === "oneapi" ? "Intel oneAPI compiler root" : "DPC++ compiler root"),
    hostIncludeRoots = validateWindowsSdkVfsRoots(host),
    syclInclude = canonicalDirectory(path.join(sourceRoot, "sycl/include"), "Prepared SYCL headers"),
    urInclude = canonicalDirectory(path.join(sourceRoot, "unified-runtime/include"), "Prepared Unified Runtime headers"),
    dpcppInclude = canonicalDirectory(path.join(dpcppRoot, "include"), "Pinned DPC++ SDK headers"),
    dpcppSyclInclude = canonicalDirectory(path.join(dpcppInclude, "sycl"), "Pinned DPC++ SYCL headers");
  checkBuild(profile === "oneapi" || compiler === dpcppRoot,
    "DPC++ OpenCL compiler root must be the same-run admitted DPC++ SDK");
  checkBuild((profile === "dpcpp") === Boolean(cudaImages) && (!cudaImages || input.cudaRoot),
    "Only the DPC++ profile requires admitted CUDA images and SDK inputs");
  const bin = path.join(compiler, "bin"), intel = profile === "oneapi";
  const compilerTools = gpuTools(tools, path.join(bin, intel ? "icpx" : "clang++"), path.join(bin, intel ? "icx" : "clang"));
  const cleanCompilerEnvironment = () => isolatedToolEnv(releaseBuildEnvironment(process.env), bin,
    /^(?:PATH|CL|_CL_|LINK|_LINK_|INCLUDE|LIB|LIBPATH|CPATH|C_INCLUDE_PATH|CPLUS_INCLUDE_PATH|LIBRARY_PATH|CFLAGS|CXXFLAGS|GIT_.*)$/i);
  const expected = intel ? canonicalDirectory(path.join(compiler, "lib/clang/23/include"), "Expected Intel 2026.2 resource headers") : "";
  const { resourceInclude, inputs } = intel
    ? resolveOneapiCompiler({ version: 1, profile, tools: compilerTools, includeRoots: [ expected ], overlay: host.sdk.overlay,
      compilerRoot: compiler }, cleanCompilerEnvironment())
    : resolveDpcppCompiler(compiler, dpcppManifest.dpcpp, cleanCompilerEnvironment());
  checkBuild(!intel || resourceInclude === expected, "Intel compiler resource headers differ from the pinned 2026.2 layout");
  const includePlan = windowsNativeGpuIncludePlan({ resourceInclude, syclInclude, dpcppInclude, dpcppSyclInclude,
    urInclude, windowsSdkIncludeRoots: hostIncludeRoots });
  const includeRoots = includePlan.includeRoots;
  const draft = { version: /** @type {1} */ (1), profile, tools: compilerTools, includeRoots,
    overlay: host.sdk.overlay, ...(profile === "oneapi" ? { compilerRoot: compiler } : {}),
    ...(cudaImages ? { cuda: { sdk: input.cudaRoot, images: cudaImages.include }} : {}) };
  const headerHashes = /** @type {Record<string, string>} */ ({});
  /** @param {string} root @param {string} label @param {readonly string[]} names @param {string[]} selected */
  const pinHeaders = (root, label, names, selected) => {
    for (const [ index, name ] of names.entries()) {
      const file = selected[index];
      if (!name || !file) { throw new Error(label + " selected header plan is incomplete"); }
      const header = label + " header " + name;
      containedFile(root, file, header);
      headerHashes[file] = stableRegular(file, header, 16 << 20).sha256;
      // The SDK include root wins the search order. Its UR ABI must match the prepared source.
      checkBuild(names !== urHeaders || headerHashes[path.join(dpcppInclude, "unified-runtime", name)] === headerHashes[file],
        "Pinned DPC++ SDK Unified Runtime headers differ from the prepared source");
    }
  };
  pinHeaders(dpcppRoot, "DPC++ SDK", dpcppSdkHeaders, includePlan.dpcppHeaders);
  pinHeaders(sourceRoot, "Prepared Unified Runtime", urHeaders, includePlan.urHeaders);
  return { ...gpuDescriptor(draft), selectedHeaders: headerHashes, compiler: { root: compiler, resourceInclude, files: inputs }};
}

/** Compose an ACPP device profile from independently admitted same-run inputs. CUDA-only DPC++ state is audited for its
 * retained CUDA payload; its compiler is never queried. @param {"acpp-cuda"|"acpp-hip"} profile @param {any} input */
function windowsNativeAcppGpuConfig(profile, input) {
  checkBuild([ "acpp-cuda", "acpp-hip" ].includes(profile), "Unsupported Windows ACPP GPU config profile");
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Windows ACPP config is composed on Linux x64 only"); }
  const commonKeys = [ "windowsSdkRoot", "windowsSdkPins", "toolsRoot", "toolsExpectation", "frontendRoot", "frontendExpectation", "acpp", "suffix" ],
    cudaKeys = [ "dpcppState", "dpcppManifestSha256", "cudaImages" ],
    inputKeys = profile === "acpp-cuda" ? [ ...commonKeys, ...cudaKeys ] : [ ...commonKeys, "hipHeaders" ];
  checkBuild(hasExactBuildFields(input, inputKeys) && absolutePath(input.windowsSdkRoot) && absolutePath(input.toolsRoot) &&
    absolutePath(input.frontendRoot) && hasExactBuildFields(input.toolsExpectation, [ "handoffSha256" ]) &&
    (profile !== "acpp-hip" || hasExactBuildFields(input.hipHeaders, [ "root", "handoffSha256" ])) &&
    hasExactBuildFields(input.frontendExpectation, [ "handoffSha256" ]) && validCiSuffix(input.suffix) &&
    isSha256(input.toolsExpectation.handoffSha256) &&
    isSha256(input.frontendExpectation.handoffSha256),
  "Windows ACPP config requires exact same-run SDK, tool and frontend inputs");
  const suffix = input.suffix;
  verifySdkRoot(input.windowsSdkRoot, suffix);
  const host = windowsHostSdkReader.windowsHostSdkInputs(input.windowsSdkRoot, input.windowsSdkPins),
    tools = linuxLlvmToolReader.linuxLlvmToolHandoffInputs(input.toolsRoot, input.toolsExpectation),
    frontend = linuxLlvmToolReader.linuxLlvmAcppFrontendInputs(input.frontendRoot, input.frontendExpectation),
    acpp = windowsNativeAcppInputs(input.acpp, suffix), resolvedFrontend = resolveAcppFrontend(input.frontendRoot, frontend);
  checkBuild(tools.llvmNm === path.join(tools.toolRoot, "llvm-nm") &&
    !toolNames.some(name => !tools.files[name] || tools.files[name].type !== "file" || !isSha256(tools.files[name].sha256)),
  "Linux LLVM handoff is missing a selected Windows GPU tool");
  // Native HIP interop consumes upstream HIP declarations as well as SYCL headers. CUDA
  // must not inherit this separate platform's include tree or dependency chain.
  const hipHeaders = profile === "acpp-hip" ? hipHeaderReader.rocmHipHeaderInputs(input.hipHeaders?.root,
    { handoffSha256: input.hipHeaders?.handoffSha256 }) : null;
  /** @type {ReturnType<typeof windowsNativeGpuCudaImages>|null} */ let cudaImages = null, dpcpp = null;
  if (profile === "acpp-cuda") {
    checkBuild(isSha256(input.dpcppManifestSha256), "ACPP CUDA inputs do not match the selected DPC++/CUDA inputs");
    verifyCudaInputPaths(input.dpcppState, suffix, true);
    dpcpp = admitCudaManifest(input.dpcppState, input.dpcppManifestSha256);
    cudaImages = windowsNativeGpuCudaImages(input.cudaImages, suffix);
  }
  const built = composeWindowsAcppGpuConfig(profile, { host, tools, acpp, frontend: resolvedFrontend,
    ...(hipHeaders ? { hipInclude: hipHeaders.include } : {}),
    cuda: dpcpp && cudaImages ? { sdk: dpcpp.state.cudaRoot, images: cudaImages.include } : null });
  const acppFiles = Object.fromEntries(acpp.generatedFiles.map(file => [ path.join(acpp.generatedInclude, ...file.path.split("/")), file.sha256 ]));
  const admittedInputHashes = {
    windowsSdk: { ...host.pins }, acpp: { ...acpp.hashes, generatedFiles: acppFiles },
    ...(hipHeaders ? { hipHeaders: { handoffSha256: hipHeaders.handoffSha256,
      manifestSha256: hipHeaders.manifestSha256, files: hipHeaders.files }} : {}),
    linuxLlvmTools: toolEvidence(tools, input.toolsExpectation.handoffSha256),
    linuxLlvmAcppFrontend: { handoffSha256: input.frontendExpectation.handoffSha256,
      version: resolvedFrontend.version, resourceInclude: resolvedFrontend.resourceInclude,
      files: Object.fromEntries(Object.entries(frontend.files).filter(([ , row ]) => row.type === "file")
        .sort(([ left ], [ right ]) => left < right ? -1 : left > right ? 1 : 0).map(([ name, row ]) => [ path.join(input.frontendRoot, name), row.sha256 ])) },
    compiler: { version: resolvedFrontend.version, resourceDir: resolvedFrontend.resourceDir,
      queries: resolvedFrontend.queryHashes },
    ...(dpcpp && cudaImages ? { dpcppCuda: { manifestSha256: dpcpp.manifestPin.sha256,
      sourceTarSha256: dpcpp.manifest.source.tarSha256, sdkArchiveSha256: dpcpp.manifest.dpcpp.archiveSha256 }, cudaImages: cudaImages.hashes } : {}),
  };
  return { config: built.config, configBytes: built.configBytes, configSha256: built.configSha256,
    admittedInputHashes };
}

/** Shared descriptor construction from admitted local/CI ACPP, compiler and SDK inputs.
 * Source/transport admission belongs to the caller; backend separation and header
 * selection stay here so a local build cannot silently select a different recipe.
 * @param {string} profile
 * @param {{host:ReturnType<typeof windowsHostSdkInputs>,tools:{llvmNm:string,toolRoot:string},
 * acpp:{source:string,generatedInclude:string,plugin:string},frontend:{clang:string,clangxx:string,resourceInclude:string},
 * hipInclude?:string,cuda:{sdk:string,images:string}|null}} input */
function composeWindowsAcppGpuConfig(profile, input) {
  checkBuild([ "acpp-cuda", "acpp-hip" ].includes(profile) && process.platform === "linux" && process.arch === "x64",
    "Windows ACPP GPU descriptors require a maintained profile on Linux x64");
  const { host, tools, acpp, frontend, hipInclude, cuda } = input;
  if (profile === "acpp-cuda" ? !cuda || Boolean(hipInclude) : Boolean(cuda) || !hipInclude) {
    throw new Error("Windows ACPP descriptor requires only its selected CUDA or HIP inputs");
  }
  const includeRoots = [ frontend.resourceInclude, ...(hipInclude ? [ hipInclude ] : []),
    path.join(acpp.source, "include"), acpp.generatedInclude, ...validateWindowsSdkVfsRoots(host) ];
  for (const [ directory, label ] of /** @type {Array<[string,string]>} */ ([[ frontend.resourceInclude, "LLVM 21 resource headers" ],
    [ path.join(acpp.source, "include"), "Prepared ACPP source headers" ], [ acpp.generatedInclude, "Generated ACPP headers" ],
    ...(hipInclude ? [[ hipInclude, "Pinned HIP headers" ]] : []) ])) {
    canonicalDirectory(directory, label);
  }
  if (new Set(includeRoots).size !== includeRoots.length) { throw new Error("Windows ACPP config has duplicate include roots"); }
  return gpuDescriptor({ version: 1, profile, tools: gpuTools(tools, frontend.clangxx, frontend.clang),
    includeRoots, overlay: host.sdk.overlay, acpp: { source: acpp.source, generatedInclude: acpp.generatedInclude,
      plugin: acpp.plugin }, ...(cuda ? { cuda } : {}) });
}

/** @param {string} root @param {string} suffix */
function verifySdkRoot(root, suffix) {
  const leaf = "native-windows-host-sdk-" + suffix;
  checkBuild(path.basename(path.dirname(root)) === "mom-" + leaf && path.basename(root) === leaf,
    "Windows SDK root does not match the CI work-root suffix");
}

/** @param {ReturnType<typeof linuxLlvmToolHandoffInputs>} tools @param {string} handoffSha256 */
function toolEvidence(tools, handoffSha256) {
  return { handoffSha256, files: Object.fromEntries(toolNames.map(name =>
    [ path.join(tools.toolRoot, path.basename(name)), tools.files[name].sha256 ])) };
}

/** @param {{llvmNm:string,toolRoot:string}} tools @param {string} clang @param {string} clangC */
function gpuTools(tools, clang, clangC) {
  return { clang, clangC, llvmNm: tools.llvmNm, llvmReadobj: path.join(tools.toolRoot, "llvm-readobj"),
    llvmObjcopy: path.join(tools.toolRoot, "llvm-objcopy") };
}

function gpuDescriptor(/** @type {unknown} */ draft) {
  const config = validateWindowsGpuConfig(draft), configBytes = Buffer.from(JSON.stringify(config, null, 2) + "\n", "utf8");
  return { config, configBytes, configSha256: sha256Text(configBytes) };
}

/** ACPP also requires both work roots directly below /tmp and an admitted CUDA SDK.
 * @param {DpcppCudaInputsState} state @param {string} suffix @param {boolean} [acpp] */
function verifyCudaInputPaths(state, suffix, acpp = false) {
  const name = "mom-native-dpcpp-cuda-inputs-" + suffix, sourceName = "mom-native-linux-source-prerequisites-" + suffix;
  checkBuild(state && typeof state === "object" && state.name === name && typeof state.root === "string" &&
    path.isAbsolute(state.root) && path.basename(state.root) === name && state.dpcppRoot === path.join(state.root, "dpcpp") &&
    state.manifest === path.join(state.root, "inputs.json") && state.linux?.sourceName === sourceName &&
    typeof state.linux.source === "string" && path.basename(state.linux.source) === sourceName &&
    state.linux.prepared === path.join(state.linux.source, "prepared") &&
    (!acpp || (state.root === path.join("/tmp", name) && state.linux.source === path.join("/tmp", sourceName) &&
      state.cudaRoot === path.join(state.root, "cuda"))),
  acpp ? "ACPP CUDA inputs do not match the selected DPC++/CUDA inputs" : "Windows GPU DPC++ input paths do not match the CI work-root suffix");
  canonicalDirectory(state.root, "DPC++/CUDA input root");
  canonicalDirectory(state.dpcppRoot, "DPC++ SDK root");
  if (acpp) { canonicalDirectory(state.cudaRoot, "CUDA SDK root"); }
  canonicalDirectory(state.linux.source, "Linux SDK source root");
}

/** @param {DpcppCudaInputsState} state @param {string} expectedManifestSha256 */
function admitCudaManifest(state, expectedManifestSha256) {
  const { value: manifest, pin: manifestPin } = readPinnedRegularJson(
      state.manifest, "DPC++/CUDA input manifest", 8 << 20, expectedManifestSha256),
    { auditDpcppCudaInputs } = require("./native-dpcpp-cuda-inputs");
  // Preserve acquisition provenance across unrelated CI edits, retaining all payload checks.
  auditDpcppCudaInputs(state, manifest, expectedManifestSha256);
  if (fileHash(state.manifest) !== manifestPin.sha256) { throw new Error("DPC++/CUDA manifest changed during admission"); }
  return { state, manifest, manifestPin };
}

/** Query the admitted LLVM 21 frontend without allowing ambient include/toolchain variables.
 * @param {string} root @param {Pick<ReturnType<typeof linuxLlvmToolReader.linuxLlvmAcppFrontendInputs>,"clang"|"clangxx"|"resourceInclude"|"files">} frontend
 * @param {(command:string,args:string[],options:import("node:child_process").SpawnSyncOptionsWithStringEncoding)=>import("node:child_process").SpawnSyncReturns<string>} [spawn] */
function resolveAcppFrontend(root, frontend, spawn = childProcess.spawnSync) {
  canonicalDirectory(root, "LLVM 21 ACPP frontend root");
  const clang = path.join(root, "bin/clang"), clangxx = path.join(root, "bin/clang++"), resourceDir = path.join(root, "lib/clang/21"),
    resourceInclude = path.join(resourceDir, "include");
  checkBuild(frontend.clang === clang && frontend.clangxx === clangxx && frontend.resourceInclude === resourceInclude &&
    fs.lstatSync(clang).isSymbolicLink() === true && fs.readlinkSync(clang) === "clang-21" &&
    fs.lstatSync(clangxx).isSymbolicLink() === true && fs.readlinkSync(clangxx) === "clang",
  "LLVM 21 ACPP frontend handoff paths or relative aliases differ");
  const selected = [ clangxx, clang ];
  for (const file of selected) {
    const stat = fs.statSync(file), real = fs.realpathSync(file);
    checkBuild(stat.isFile() && (stat.mode & 0o111) && containsBuildPath(root, real),
      "LLVM 21 ACPP compiler is missing, non-executable, or outside its handoff");
  }
  canonicalDirectory(resourceDir, "LLVM 21 Clang resource directory"); canonicalDirectory(resourceInclude, "LLVM 21 Clang resource headers");
  const environment = isolatedToolEnv(nativeSdkEnvironment(process.env), path.join(root, "bin"),
      /^(?:PATH|CL|_CL_|LINK|_LINK_|INCLUDE|LIB|LIBPATH|CPATH|C_INCLUDE_PATH|CPLUS_INCLUDE_PATH|LIBRARY_PATH|CFLAGS|CXXFLAGS|GIT_.*|LD_.*|DYLD_.*)$/i),
    query = makeCompilerQuery(spawn, environment, "LLVM 21 ACPP");
  const versions = selected.map((file, index) => query(file, [ "--version" ], index ? "clang" : "clang++"));
  checkBuild(!versions.some(version => !/^clang version 21\.1\.8(?:\s|$)/m.test(version)) && versions[0] === versions[1],
    "ACPP frontend must be the same pinned LLVM 21.1.8 Clang for C and C++");
  const resourceDirs = selected.map((file, index) => query(file, [ "--print-resource-dir" ], index ? "clang resource" : "clang++ resource"));
  checkBuild(!resourceDirs.some(directory => directory !== resourceDir), "ACPP Clang resource directory differs from its exact LLVM 21 handoff");
  const queryHashes = Object.fromEntries(selected.flatMap((file, index) => [
    [ file + " --version", sha256Text(versions[index] || "") ],
    [ file + " --print-resource-dir", sha256Text(resourceDirs[index] || "") ],
  ]));
  for (const [ name, row ] of Object.entries(frontend.files)) {
    const file = path.join(root, ...name.split("/"));
    checkBuild(row.type !== "file" || stableRegular(file, "LLVM frontend input " + name, row.bytes).sha256 === row.sha256,
      "LLVM frontend input changed during compiler queries: " + name);
    checkBuild(row.type !== "symlink" || (fs.lstatSync(file).isSymbolicLink() && fs.readlinkSync(file) === row.target),
      "LLVM frontend alias changed during compiler queries: " + name);
  }
  return { clang, clangxx, resourceDir, resourceInclude, version: "21.1.8", queryHashes };
}

/** Admit the externally pinned same-run image tar and its restored, source-checked handoff.
 * The maintained job restores the tar with its full root/member checks before this composer runs;
 * the archive pin alone is not treated as proof that the extracted tree is unchanged.
 * @param {{archive:string,bundleSha256:string,root:string}} input @param {string} suffix */
function windowsNativeGpuCudaImages(input, suffix) {
  const runnerTemp = process.env["RUNNER_TEMP"] || "",
    incoming = path.join(runnerTemp, "incoming"), archiveName = "native-linux-cuda-images-" + suffix + ".tar",
    handoffName = "mom-native-cuda-images-handoff-" + suffix;
  checkBuild(hasExactBuildFields(input, [ "archive", "bundleSha256", "root" ]) && validCiSuffix(suffix) &&
    isSha256(input.bundleSha256) && path.isAbsolute(runnerTemp) &&
    fs.realpathSync(runnerTemp) === runnerTemp && fs.realpathSync(incoming) === incoming &&
    input.archive === path.join(incoming, archiveName) && input.root === path.join("/tmp", handoffName),
  "Windows CUDA image handoff differs from the exact same-run artifact contract");
  canonicalDirectory(input.root, "CUDA image handoff root");
  const archive = stableRegular(input.archive, "CUDA image archive", 640 * 1024 * 1024);
  checkBuild(archive.sha256 === input.bundleSha256, "CUDA image archive differs from its external same-run pin");
  const { members, memberPin } = inspectPinnedTar(input.archive, handoffName, 1024 ** 3, "CUDA image"),
    include = path.join(input.root, "cuda-images.inc"), resultFile = path.join(input.root, "result.json"),
    files = [
      { file: include, label: "CUDA image include", limit: 512 << 20 },
      { file: include + ".json", label: "CUDA image sidecar", limit: 8 << 20 },
      { file: resultFile, label: "CUDA image result", limit: 1 << 20 },
    ].map(row => ({ ...row, member: handoffName + "/" + path.basename(row.file) }));
  checkBuild(files.every(row => members.includes(row.member)), "CUDA image archive omits a selected result");
  const restored = () => files.map(row => stableRegular(row.file, row.label, row.limit));
  const pins = restored(), [ includePin, sidecarPin, resultPin ] = pins;
  if (!includePin || !sidecarPin || !resultPin) { throw new Error("CUDA image archive omits a selected result"); }
  const admitted = require("./native-cuda-images").cudaImageInputs(include, path.resolve(__dirname, "..")),
    result = readBuildJson(resultFile), expectedOrigin = path.join("/tmp", "mom-native-cuda-images-" + suffix, "bundle", "cuda-images.inc"),
    versions = Array.isArray(result.compilerVersions) ? [ ...result.compilerVersions ].sort() : [],
    manifestImages = admitted.manifest["images"], manifestBytes = admitted.manifest["resourceBytes"];
  checkBuild(hasExactBuildFields(result, [ "format", "include", "sidecar", "compilerVersions", "plannedImages", "embeddedBytes", "sourceSha256" ]) &&
    result.format === "mom-cuda-image-build-v1" && result.include === expectedOrigin && result.sidecar === expectedOrigin + ".json" &&
    versions.join(",") === "12.6,13.3" && Array.isArray(manifestImages) && result.plannedImages === manifestImages.length &&
    typeof manifestBytes === "number" && result.embeddedBytes === manifestBytes &&
    result.sourceSha256 === includePin.sha256 && result.sourceSha256 === admitted.manifest["sourceSha256"] &&
    fileHash(input.archive) === archive.sha256 && files.every((row, index) => fileHash(row.file) === pins[index]?.sha256),
  "CUDA image result, current-source sidecar, and same-run include do not agree");
  checkBuild(isDeepStrictEqual(files.map(row => memberPin(row.member, row.limit)), pins),
    "Restored CUDA image files differ from the original externally pinned tar members");
  checkBuild(archive.sha256 === stableRegular(input.archive, "CUDA image archive", 640 * 1024 * 1024).sha256 &&
    isDeepStrictEqual(restored(), pins), "CUDA image tar or restored files changed during admission");
  return { include, hashes: { bundleSha256: archive.sha256, includeSha256: includePin.sha256,
    sidecarSha256: sidecarPin.sha256, resultSha256: resultPin.sha256 }};
}


module.exports = { windowsNativeGpuConfig, composeWindowsDpcppGpuConfig, composeWindowsAcppGpuConfig,
  windowsNativeAcppInputs, windowsNativeAcppGpuConfig, windowsNativeGpuIncludePlan, generatedIncludeInventory,
  resolveDpcppCompiler, resolveAcppFrontend, windowsNativeGpuCudaImages, windowsGpuCiJobPlan, windowsGpuCiJobPreflight, windowsGpuHostSdkPins, windowsGpuDpcppManifest,
  admitWindowsGpuDpcppInputs, windowsGpuLibraryPath, windowsGpuAcppConfigInput };
invokeCli(require.main === module, ([ profile, ...extra ]) => {
  if (extra.length || !profile) { throw new Error("Usage: run-native-windows-gpu-ci.js oneapi|dpcpp|dpcpp-opencl|acpp-cuda|acpp-hip"); }
  runWindowsGpuCiJob(profile);
}, error => process.stderr.write("[native-ci] Windows GPU factory failed: " +
  (error instanceof Error ? error.message : String(error)) + "\n"));
