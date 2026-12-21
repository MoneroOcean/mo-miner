"use strict";

const { controllerInputs, dpcppEnvironment, isolationTools } = require("../native-windows-recipes");
const { llvmDescriptorInput, intelRoot } = require("../native-windows-recipes-llvm");
// Windows original static DPC++ component job: deadline/pin preflight, same-run input re-admission and
// producer chain, and the relocatable component seal. Run from the repository checkout on a Linux x64 runner.
const fs = require("node:fs"), path = require("node:path");
const ciSources = require("../native-ci-linux-sources"), ciTar = require("../native-ci-tar"),
  ciWindowsLlvm = require("../native-ci-windows-llvm"), dpcppInputs = require("../native-dpcpp-cuda-inputs");
const { appendWorkflowEnv, appendWorkflowOutputs, ciSuffix, runNativeCiCli } = require("../native-ci-job"),
  { ciDeadline, boundedStepMs, runBoundedNode } = require("./job"),
  { fileHash, readBuildJsonSnapshot, writeJsonExclusive } = require("../build-source-inputs"),
  { linuxLlvmToolHandoffInputs } = require("../native-linux-llvm-tools"),
  { windowsControllerHandoffInputs } = require("../native-windows-controller-handoff"),
  { nativeHermesInputs } = require("../native-release-sdk-inputs"),
  { composeWindowsApplicationConfig } = require("../native-windows-application-config"),
  { windowsDpcppComponentInputs } = require("../native-windows-dpcpp-component"),
  { windowsGpuHostSdkPins, windowsGpuDpcppManifest, externalPins, windowsSourceRoots } =
    require("../native-ci-windows-job");

const pinNames = { source: "SOURCE_BUNDLE", dpcpp: "DPCPP_BUNDLE", dpcppManifest: "DPCPP_MANIFEST",
  jit: "JIT_BUNDLE", tools: "TOOLS_BUNDLE", toolsHandoff: "TOOLS_HANDOFF", io: "IO_BUNDLE", ioHandoff: "IO_HANDOFF",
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

/** Milliseconds a phase may use: its cap, keeping a one-minute reserve before the deadline.
 * @param {number} deadline Unix seconds @param {number} capMs */
function remainingMs(deadline, capMs) {
  return boundedStepMs(deadline * 1000, capMs, 60000, "Job deadline expired before Windows DPC++ preparation");
}

/** Run a repository Node producer under GNU timeout inside the bounded-memory scope.
 * @param {number} deadline @param {string} script @param {string[]} args @param {number} capMs */
function runNode(deadline, script, args, capMs) {
  runBoundedNode(script, args, remainingMs(deadline, capMs), "Bounded Windows DPC++ child failed");
}

/** Extract a pinned state tar under base within the job deadline (see restorePinnedState).
 * @param {number} deadline @param {string} archive @param {string} sha256 @param {string[]} roots
 * @param {string} base @param {number} maximumExpandedBytes */
function restore(deadline, archive, sha256, roots, base, maximumExpandedBytes) {
  ciTar.restorePinnedState(archive, sha256, roots, base, maximumExpandedBytes, capMs => remainingMs(deadline, capMs));
}

/** Re-admit every same-run input, reacquire the local Windows host SDK, and run the original source-JIT
 * isolator, static SDK, adapter and component producers. Mutates process.env for the in-process host-SDK
 * producer and the child toolchain PATH, then exports the component root through GITHUB_ENV. */
function buildComponent() {
  const env = process.env, { deadline, pins, hostSdk } = jobEnvironment(env);
  Object.assign(env, hostSdk);
  const suffix = ciSuffix(env), paths = ciSources.ciPaths(), temp = paths.runnerTemp,
    incoming = path.join(temp, "incoming"),
    rootsFile = path.join(temp, `windows-dpcpp-static-source-roots-${suffix}.json`),
    descriptorFile = path.join(temp, `windows-dpcpp-static-descriptor-${suffix}.json`),
    toolsManifest = path.join(temp, `windows-dpcpp-static-jit-tools-${suffix}.json`),
    componentRoot = path.join("/tmp", `native-windows-dpcpp-static-${suffix}`),
    jitIsolation = path.join("/tmp", `mom-native-windows-dpcpp-jit-isolated-${suffix}`),
    sdkRoot = path.join("/tmp", `mom-native-windows-dpcpp-sdk-${suffix}`),
    adaptersRoot = path.join("/tmp", `mom-native-windows-dpcpp-adapters-${suffix}`);
  const source = ciSources.linuxSourceStatePaths(paths, env), dpcpp = ciSources.dpcppCudaInputsStatePaths(paths, env),
    hermes = ciSources.hermesStatePaths(paths, env), jitName = `mom-native-windows-jit-${suffix}`,
    toolsName = `native-linux-llvm-tools-${suffix}`, ioName = `native-windows-controller-io-${suffix}`,
    windowsHermesName = `native-windows-controller-hermes-${suffix}`,
    sourceTar = path.join(incoming, path.basename(source.sourceTar)),
    dpcppTar = path.join(incoming, path.basename(dpcpp.sdkTar)),
    jitTar = path.join(incoming, `native-windows-jit-sdk-${suffix}-link.tar`),
    toolsTar = path.join(incoming, toolsName + ".tar"), ioTar = path.join(incoming, ioName + ".tar"),
    windowsHermesTar = path.join(incoming, windowsHermesName + ".tar"),
    linuxHermesTar = path.join(incoming, `native-linux-hermes-sdk-${suffix}.tar`),
    toolsParent = path.join(temp, `windows-dpcpp-static-tools-${suffix}`),
    windowsIoRoot = path.join(temp, ioName), windowsHermesRoot = path.join(temp, windowsHermesName),
    jitRoot = path.join("/tmp", jitName), jitSdk = path.join(jitRoot, "sdk");
  for (const output of [ rootsFile, descriptorFile, toolsManifest, componentRoot, toolsParent, jitIsolation, sdkRoot, adaptersRoot ]) {
    if (fs.existsSync(output)) { throw new Error("Windows DPC++ CI refuses an existing CI work-root output: " + path.basename(output)); }
  }

  restore(deadline, sourceTar, pins.source, [ source.sourceName ], "/tmp", 8 * 1024 ** 3);
  ciSources.verifyLinuxSources(paths, source, fs.realpathSync("/usr/bin/git"));
  restore(deadline, dpcppTar, pins.dpcpp, [ dpcpp.name ], "/tmp", 8 * 1024 ** 3);
  dpcppInputs.auditDpcppCudaInputs(dpcpp, windowsGpuDpcppManifest(dpcpp.manifest, pins.dpcppManifest, pins.source), pins.dpcppManifest);
  restore(deadline, jitTar, pins.jit, [ jitName ], "/tmp", 12 * 1024 ** 3);
  fs.mkdirSync(toolsParent, { mode: 0o700 });
  restore(deadline, toolsTar, pins.tools, [ toolsName ], toolsParent, 2 * 1024 ** 3);
  restore(deadline, ioTar, pins.io, [ ioName ], temp, 2 * 1024 ** 3);
  restore(deadline, windowsHermesTar, pins.hermes, [ windowsHermesName ], temp, 2 * 1024 ** 3);
  restore(deadline, linuxHermesTar, pins.linuxHermes, [ hermes.sourceName, hermes.sdkName ], "/tmp", 12 * 1024 ** 3);

  const tools = linuxLlvmToolHandoffInputs(path.join(toolsParent, toolsName), { handoffSha256: pins.toolsHandoff }),
    io = windowsControllerHandoffInputs(windowsIoRoot, { kind: "io", handoffSha256: pins.ioHandoff }),
    windowsHermes = windowsControllerHandoffInputs(windowsHermesRoot, { kind: "hermes", handoffSha256: pins.hermesHandoff }),
    linuxHermes = nativeHermesInputs(path.join(hermes.sdkRoot, "result.json"));
  if (io.kind !== "io" || windowsHermes.kind !== "hermes" || !windowsHermes.intelRuntime) {
    throw new Error("Windows DPC++ composition requires admitted same-run I/O and Hermes handoffs");
  }
  const preparedWindows = windowsSourceRoots(source, rootsFile);
  runNode(deadline, "scripts/prepare-native-sdk-sources.js", [ "windows", rootsFile, preparedWindows ], 10 * 60 * 1000);
  const sourcesFile = path.join(preparedWindows, "sources.json"), hostState = ciWindowsLlvm.windowsHostSdkStatePaths(),
    hostProducer = ciWindowsLlvm.buildWindowsHostSdkSourcesCi(), hostPins = windowsGpuHostSdkPins(hostState.sdkOutput, hostProducer),
    llvmDescriptor = ciWindowsLlvm.composeWindowsLlvmSdkDescriptor(
      llvmDescriptorInput(hostState.sdkOutput, hostPins, windowsHermesRoot, pins.hermesHandoff, tools)),
    config = composeWindowsApplicationConfig(controllerInputs(llvmDescriptor.descriptor,
      { io, hermes: windowsHermes }, linuxHermes, tools.toolRoot));
  writeJsonExclusive(descriptorFile, config, 0o444);
  writeJsonExclusive(toolsManifest, { version: 1, tools: isolationTools(tools.toolRoot, tools.llvmNm) }, 0o444);

  const sourceJitResultSha256 = fileHash(path.join(jitSdk, "result.json"));
  Object.assign(env, dpcppEnvironment(dpcpp.dpcppRoot, intelRoot, tools.toolRoot));
  runNode(deadline, "scripts/isolate-native-windows-jit.js", [ jitSdk, sourceJitResultSha256, toolsManifest, jitIsolation ], 15 * 60 * 1000);
  env["MOM_AOT_DPCPP_JIT_RECEIPT"] = path.join(jitIsolation, "result.json");
  runNode(deadline, "scripts/build-native-windows-sdk.js", [ sourcesFile, descriptorFile, dpcpp.dpcppRoot, dpcpp.cudaRoot, sdkRoot ], 30 * 60 * 1000);
  runNode(deadline, "scripts/prepare-native-windows-adapters.js",
    [ path.join(sdkRoot, "result.json"), descriptorFile, dpcpp.cudaRoot, adaptersRoot ], 10 * 60 * 1000);
  runNode(deadline, "scripts/native-windows-dpcpp-component.js", [ path.join(adaptersRoot, "result.json"), dpcpp.cudaRoot, componentRoot ], 5 * 60 * 1000);
  windowsDpcppComponentInputs(componentRoot);
  for (const file of [ sourceTar, dpcppTar, jitTar, toolsTar, ioTar, windowsHermesTar, linuxHermesTar ]) { fs.unlinkSync(file); }
  appendWorkflowEnv(env, { MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_ROOT: componentRoot });
}

/** Revalidate the fresh same-run component, pack exactly its manifest-listed members into
 * RUNNER_TEMP/native-windows-dpcpp-static-<run>-<attempt>.tar, and write the hash-bound job outputs.
 * @param {NodeJS.ProcessEnv} env */
function sealComponent(env) {
  const suffix = ciSuffix(env), root = path.join("/tmp", `native-windows-dpcpp-static-${suffix}`),
    archive = path.join(fs.realpathSync(requiredEnv(env, "RUNNER_TEMP")), `native-windows-dpcpp-static-${suffix}.tar`),
    receipt = path.join(root, "component.json"), result = windowsDpcppComponentInputs(root),
    { value: metadata, sha256: receiptSha256 } = readBuildJsonSnapshot(receipt);
  if (env["MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_ROOT"] !== root || fs.existsSync(archive) ||
      !result.files[receipt] || result.files[receipt] !== receiptSha256) {
    throw new Error("Windows DPC++ component does not match the fresh same-run seal paths");
  }
  const name = path.basename(root), rows = [ ...metadata.link.libraries, ...metadata.link.wholeArchives, ...metadata.link.objects ],
    expected = [ name, name + "/component.json", name + "/lib", name + "/objects", ...rows.map(row => name + "/" + row) ].sort(),
    packed = ciTar.packState(archive, path.dirname(root), [ name ], 5 * 60 * 1000),
    members = ciTar.listState(archive, [ name ]).map(member => member.replace(/\/$/, "")).sort();
  if (!packed.bytes || !Number.isSafeInteger(packed.bytes) || members.join("\0") !== expected.join("\0") ||
      ciTar.tarExpandedBytes(archive, members.length) > 1024 ** 3 || fileHash(receipt) !== result.files[receipt]) {
    throw new Error("Windows DPC++ component bundle is incomplete or changed while packing");
  }
  appendWorkflowOutputs(env, { bundle_sha256: fileHash(archive), component_manifest_sha256: fileHash(receipt),
    artifact_name: `native-windows-dpcpp-static-${suffix}.tar` });
}

/** Dispatch one workflow step by name. @param {string | undefined} command */
function main(command) {
  if (command === "preflight") { return jobEnvironment(process.env); }
  if (command === "build") { return buildComponent(); }
  if (command === "seal") { return sealComponent(process.env); }
  throw new Error("Usage: node scripts/ci/windows-dpcpp.js preflight|build|seal");
}

if (require.main === module) { runNativeCiCli(() => main(process.argv[2])); }

module.exports = { jobEnvironment, sealComponent };
