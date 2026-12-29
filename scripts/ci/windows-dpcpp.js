"use strict";

const { controllerInputs, dpcppEnvironment, llvmDescriptorInput, intelRoot } =
  require("../native-windows-application");
// Windows original static DPC++ component job: deadline/pin preflight, same-run input re-admission and
// producer chain, and the relocatable component seal. Run from the repository checkout on a Linux x64 runner.
const fs = require("node:fs"), path = require("node:path");
const ciSources = require("../native-ci-linux-sources"), ciTar = require("../native-ci-job"),
  ciWindowsLlvm = require("../native-ci-windows-llvm"), dpcppInputs = require("../native-dpcpp-cuda-inputs");
const { appendWorkflowEnv, appendWorkflowOutputs, ciSuffix, ciCommand, runNativeCiCli } = ciTar,
  { ciDeadline, boundedStepMs, runBoundedNode } = require("./job"),
  { existingEntry, checkBuild, fileHash, readBuildJsonSnapshot, verifyStableBuildJson,
    writeJsonExclusive } = require("../build-source-inputs"),
  { linuxLlvmToolHandoffInputs } = require("../native-linux-llvm-tools"),
  { windowsControllerHandoffInputs } = require("../build-local-native-windows-support-command"),
  { nativeHermesInputs } = require("../native-release-sdk-inputs"),
  { windowsDpcppComponentInputs } = require("../native-windows-dpcpp-component"),
  { windowsGpuHostSdkPins, windowsGpuDpcppManifest, externalPins, windowsSourceRoots } =
    require("../native-ci-windows-controller");

const GiB = 1024 ** 3, minute = 60_000;
const pinNames = { source: "SOURCE_BUNDLE", dpcpp: "DPCPP_BUNDLE", dpcppManifest: "DPCPP_MANIFEST",
  tools: "TOOLS_BUNDLE", toolsHandoff: "TOOLS_HANDOFF", io: "IO_BUNDLE", ioHandoff: "IO_HANDOFF",
  hermes: "HERMES_BUNDLE", hermesHandoff: "HERMES_HANDOFF", linuxHermes: "LINUX_HERMES_BUNDLE" };

/** Read a required, non-empty environment value (the shell step ran under `set -u`).
 * @param {NodeJS.ProcessEnv} environment @param {string} name */
function requiredEnv(environment, name) {
  const value = environment[name];
  if (!value) { throw new Error("Windows DPC++ CI requires " + name); }
  return value;
}

/** Check the job deadline and all pins before any mutation, then derive the Windows host-SDK paths and
 * deadline that the in-process host-SDK producer reads from its environment.
 * @param {NodeJS.ProcessEnv} environment @param {number} [nowSeconds] */
function jobEnvironment(environment, nowSeconds = Math.floor(Date.now() / 1000)) {
  const deadline = ciDeadline(environment, nowSeconds * 1000),
    pins = externalPins(environment, pinNames, "MOM_NATIVE_WINDOWS_DPCPP_STATIC_",
      "Missing or malformed external artifact/handoff SHA-256 pin");
  if (deadline - nowSeconds < 120) { throw new Error("Insufficient time remains before the job deadline"); }
  const hostSdk = ciWindowsLlvm.windowsHostSdkEnvironment(
    requiredEnv(environment, "RUNNER_TEMP"), ciSuffix(environment), deadline);
  return { deadline, pins, hostSdk };
}

/** Re-admit every same-run input, reacquire the local Windows host SDK, and run the original static SDK,
 * adapter and component producers. Mutates process.env for the in-process host-SDK
 * producer and the child toolchain PATH, then exports the component root through GITHUB_ENV. */
function buildComponent() {
  const env = process.env, { deadline, pins, hostSdk } = jobEnvironment(env),
    composeWindowsApplicationConfig = require("../native-ci-windows-controller").composeWindowsApplicationConfig;
  Object.assign(env, hostSdk);
  const suffix = ciSuffix(env), paths = ciSources.ciPaths(), temp = paths.runnerTemp,
    rootsFile = path.join(temp, `windows-dpcpp-static-source-roots-${suffix}.json`),
    descriptorFile = path.join(temp, `windows-dpcpp-static-descriptor-${suffix}.json`),
    componentRoot = path.join("/tmp", `native-windows-dpcpp-static-${suffix}`),
    sdkRoot = path.join("/tmp", `mom-native-windows-dpcpp-sdk-${suffix}`),
    adaptersRoot = path.join("/tmp", `mom-native-windows-dpcpp-adapters-${suffix}`),
    toolsParent = path.join(temp, `windows-dpcpp-static-tools-${suffix}`);
  const source = ciSources.linuxSourceStatePaths(paths, env), dpcpp = ciSources.dpcppCudaInputsStatePaths(paths, env),
    hermes = ciSources.hermesStatePaths(paths, env),
    sourceTar = path.basename(source.sourceTar), dpcppTar = path.basename(dpcpp.sdkTar);
  for (const output of [ rootsFile, descriptorFile, componentRoot, toolsParent, sdkRoot, adaptersRoot ]) {
    if (existingEntry(output)) { throw new Error("Windows DPC++ CI refuses an existing CI work-root output: " + path.basename(output)); }
  }

  // Both tar passes and child producers keep one minute in reserve.
  const remainingMs = (/** @type {number} */ capMs) =>
    boundedStepMs(deadline * 1000, capMs, minute, "Job deadline expired before Windows DPC++ preparation");
  /** @type {string[]} */
  const downloads = [];
  /** @param {string} file @param {string} pin @param {number} limit @param {string} base
   * @param {[string,...string[]]} [roots] */
  function restore(file, pin, limit, base, roots = [ path.basename(file, ".tar") ]) {
    const archive = path.join(temp, "incoming", file), firstRoot = roots[0];
    ciTar.restorePinnedState(archive, pin, roots, base, limit, remainingMs);
    downloads.push(archive);
    return path.join(base, firstRoot);
  }
  restore(sourceTar, pins.source, 8 * GiB, "/tmp", [ source.sourceName ]);
  ciSources.verifyLinuxSources(paths, source, fs.realpathSync("/usr/bin/git"));
  restore(dpcppTar, pins.dpcpp, 8 * GiB, "/tmp", [ dpcpp.name ]);
  const manifest = windowsGpuDpcppManifest(dpcpp.manifest, pins.dpcppManifest, pins.source);
  dpcppInputs.auditDpcppCudaInputs(dpcpp, manifest, pins.dpcppManifest);
  fs.mkdirSync(toolsParent, { mode: 0o700 });
  const toolsRoot = restore(`native-linux-llvm-tools-${suffix}.tar`, pins.tools, 2 * GiB, toolsParent),
    windowsIoRoot = restore(`native-windows-controller-io-${suffix}.tar`, pins.io, 2 * GiB, temp),
    windowsHermesRoot = restore(`native-windows-controller-hermes-${suffix}.tar`, pins.hermes, 2 * GiB, temp);
  restore(`native-linux-hermes-sdk-${suffix}.tar`, pins.linuxHermes, 12 * GiB, "/tmp", [ hermes.sourceName, hermes.sdkName ]);

  const tools = linuxLlvmToolHandoffInputs(toolsRoot, { handoffSha256: pins.toolsHandoff }),
    io = windowsControllerHandoffInputs(windowsIoRoot, { kind: "io", handoffSha256: pins.ioHandoff }),
    windowsHermes = windowsControllerHandoffInputs(windowsHermesRoot, { kind: "hermes", handoffSha256: pins.hermesHandoff }),
    linuxHermes = nativeHermesInputs(path.join(hermes.sdkRoot, "result.json"));
  checkBuild(io.kind === "io" && windowsHermes.kind === "hermes" && windowsHermes.intelRuntime,
    "Windows DPC++ composition requires admitted same-run I/O and Hermes handoffs");
  /** @param {string} script @param {string[]} args @param {number} capMs */
  function runNode(script, args, capMs) {
    runBoundedNode(script, args, remainingMs(capMs), "Bounded Windows DPC++ child failed");
  }
  const preparedWindows = windowsSourceRoots(source, rootsFile);
  runNode("scripts/prepare-native-sdk-sources.js", [ "windows", rootsFile, preparedWindows ], 10 * minute);
  const sourcesFile = path.join(preparedWindows, "sources.json"), sourcesSha256 = fileHash(sourcesFile),
    hostState = ciWindowsLlvm.windowsHostSdkStatePaths(),
    hostProducer = ciWindowsLlvm.buildWindowsHostSdkSourcesCi(), hostPins = windowsGpuHostSdkPins(hostState.sdkOutput, hostProducer),
    llvmDescriptor = ciWindowsLlvm.composeWindowsLlvmSdkDescriptor(
      llvmDescriptorInput(hostState.sdkOutput, hostPins, windowsHermesRoot, pins.hermesHandoff, tools)),
    config = composeWindowsApplicationConfig(controllerInputs(llvmDescriptor.descriptor,
      { io, hermes: windowsHermes }, linuxHermes, tools.toolRoot));
  writeJsonExclusive(descriptorFile, config, 0o444);
  const descriptorSha256 = verifyStableBuildJson(descriptorFile, config, "Windows DPC++ CI descriptor");

  Object.assign(env, dpcppEnvironment(dpcpp.dpcppRoot, intelRoot, tools.toolRoot));
  runNode("scripts/build-native-windows-sdk.js", [ sourcesFile, descriptorFile, dpcpp.dpcppRoot, dpcpp.cudaRoot, sdkRoot ], 30 * minute);
  const sdkFile = path.join(sdkRoot, "result.json"), selection = JSON.stringify({ sdkFile, sdkSha256: fileHash(sdkFile),
    descriptorFile, descriptorSha256, sourcesFile, sourcesSha256, dpcppRoot: dpcpp.dpcppRoot, compilerSha256: manifest.dpcpp.clangxx.sha256 });
  runNode("scripts/prepare-native-windows-adapters.js", [ selection, dpcpp.cudaRoot, adaptersRoot ], 10 * minute);
  runNode("scripts/native-windows-dpcpp-component.js",
    [ path.join(adaptersRoot, "result.json"), dpcpp.cudaRoot, componentRoot, selection ], 5 * minute);
  const admitted = windowsDpcppComponentInputs(componentRoot);
  for (const file of downloads) { fs.unlinkSync(file); }
  appendWorkflowEnv(env, { MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_ROOT: componentRoot,
    MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_SHA256: admitted.files[path.join(componentRoot, "component.json")] || "" });
}

/** Revalidate the fresh same-run component, pack exactly its manifest-listed members into
 * RUNNER_TEMP/native-windows-dpcpp-static-<suffix>.tar, and write the hash-bound job outputs.
 * @param {NodeJS.ProcessEnv} env */
function sealComponent(env) {
  const name = `native-windows-dpcpp-static-${ciSuffix(env)}`, root = path.join("/tmp", name),
    archive = path.join(fs.realpathSync(requiredEnv(env, "RUNNER_TEMP")), name + ".tar"),
    receipt = path.join(root, "component.json"), result = windowsDpcppComponentInputs(root),
    { value: metadata, sha256: receiptSha256 } = readBuildJsonSnapshot(receipt);
  checkBuild(env["MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_ROOT"] === root && !fs.existsSync(archive) &&
    result.files[receipt] && result.files[receipt] === receiptSha256 &&
    env["MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_SHA256"] === receiptSha256,
  "Windows DPC++ component does not match the fresh same-run seal paths");
  const rows = [ ...metadata.link.libraries, ...metadata.link.wholeArchives, ...metadata.link.objects ],
    expected = [ name, name + "/component.json", name + "/lib", name + "/objects", ...rows.map(row => name + "/" + row) ],
    sealFailure = "Windows DPC++ component bundle is incomplete or changed while packing",
    { bundleSha256 } = ciTar.sealComponentTar(archive, root, expected, GiB, sealFailure, 5 * minute);
  checkBuild(fileHash(receipt) === result.files[receipt], sealFailure);
  appendWorkflowOutputs(env, { bundle_sha256: bundleSha256, component_manifest_sha256: receiptSha256,
    artifact_name: name + ".tar" });
}

/** Dispatch one workflow step by name. @param {string | undefined} command */
function main(command) {
  ciCommand([ command || "" ], "node scripts/ci/windows-dpcpp.js", {
    preflight: () => { jobEnvironment(process.env); },
    build: buildComponent,
    seal: () => sealComponent(process.env),
  });
}

runNativeCiCli(require.main === module, ([ command ]) => main(command));

module.exports = { jobEnvironment, sealComponent };
