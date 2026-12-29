"use strict";

// Native CI stage dispatcher used by the workflows: `node scripts/run-native-ci.js stage <name> [...]`.
const path = require("node:path");
const { runNode, runNativeCiCli, packState, temp } = require("./native-ci-job");
const { buildDpcppCudaInputs, ciPaths, fetchAcppSource, fetchHermesSource,
  fetchLinuxSources, fetchRocmSources, fetchZstdSource, prepareLinuxSysrootCi, sourcesTarName, verifyIoSource } = require("./native-ci-linux-sources");
const { buildLinuxCudaImages } = require("./native-dpcpp-cuda-inputs");
const { buildAcppCudaHipSdk, buildRocmComgrSdk, buildRocmHostSdk } = require("./native-ci-linux-rocm");
const { buildHermesSdk, buildIoOpenSsl, buildLinuxDpcppStatic, buildLinuxLlvmCi, buildLinuxLlvmSdkHandoff,
  buildLinuxLlvmToolsCi, buildLinuxNativeApplication, buildLinuxNativeComponent, buildLinuxNativeSdkDescriptor,
  buildOpenmpSdk, buildZstdSdk } = require("./native-ci-linux-release");
const { buildWindowsControllerHermesCi, buildWindowsControllerIoCi, buildWindowsGpuProfileCi,
  buildWindowsNativeCoreCi } = require("./native-ci-windows-controller");
const { buildWindowsHostSdkSourcesCi, buildWindowsNativeLlvmDescriptorCi } = require("./native-ci-windows-llvm");

/** Stages that take no argument beyond their name; each runs on its own native-job.yml job. */
const linuxStages = Object.freeze({
  sources: fetchLlvmSources, "linux-sysroot": prepareLinuxSysrootCi, "linux-llvm": buildLinuxLlvmCi,
  "linux-llvm-installed-sdk": buildLinuxLlvmSdkHandoff,
  "linux-llvm-tools": buildLinuxLlvmToolsCi, "acpp-sources": fetchAcppSource, "linux-sources": fetchLinuxSources,
  "dpcpp-cuda-inputs": buildDpcppCudaInputs, "linux-dpcpp-static": buildLinuxDpcppStatic, "rocm-sources": fetchRocmSources,
  "rocm-comgr-sdk": buildRocmComgrSdk, "rocm-host-sdk": buildRocmHostSdk, "hermes-sources": fetchHermesSource, "hermes-sdk": buildHermesSdk,
  "zstd-sources": fetchZstdSource, "zstd-sdk": buildZstdSdk, "openmp-sdk": buildOpenmpSdk, "acpp-cuda-hip-sdk": buildAcppCudaHipSdk,
  "cuda-images-linux": buildLinuxCudaImages, "linux-sdk-descriptor": buildLinuxNativeSdkDescriptor,
  "linux-native-application": buildLinuxNativeApplication, "io-openssl": buildIoOpenSsl,
});

/** Fetch the pinned LLVM/OpenSSL and libuv/zlib sources into one state tar. @param {ReturnType<typeof ciPaths>} paths */
function fetchLlvmSources(paths) {
  runNode("scripts/fetch-native-sdk-sources.js", [ "build", paths.source, "--allow-network" ], paths.env,
    25 * 60 * 1000);
  runNode("scripts/fetch-native-sdk-sources.js", [ "verify-build", paths.source ], paths.env, 2 * 60 * 1000);
  runNode("scripts/fetch-native-sdk-sources.js", [ "io", paths.ioSource, "--allow-network" ], paths.env,
    25 * 60 * 1000);
  verifyIoSource(paths);
  packState(path.join(paths.runnerTemp, sourcesTarName(paths)), temp, [ paths.sourceName, paths.ioSourceName ]);
}

/** @param {string[]} args */
async function runStage(args) {
  const [ stage = "", ...rest ] = args;
  if (stage === "linux-native-component") {
    if (rest.length !== 1) { throw new Error("Linux native component stage requires exactly core or one GPU profile"); }
    buildLinuxNativeComponent(ciPaths(), rest[0] || ""); return;
  }
  if (stage === "windows-native-gpu") {
    if (rest.length !== 3) { throw new Error("Windows GPU profile stage requires an explicit profile, config path and config SHA-256"); }
    buildWindowsGpuProfileCi(rest[0] || "", rest[1] || "", rest[2] || ""); return;
  }
  if (stage === "windows-native-llvm21-descriptor") {
    if (rest.length !== 2) {
      throw new Error("Windows LLVM descriptor stage needs one input JSON and its SHA-256 pin");
    }
    buildWindowsNativeLlvmDescriptorCi(rest); return;
  }
  if (rest.length) { throw new Error("Native CI stage takes no extra arguments"); }
  if (stage === "windows-native-core") { buildWindowsNativeCoreCi(); return; }
  if (stage === "windows-host-sdk-sources") { buildWindowsHostSdkSourcesCi(); return; }
  if (stage === "windows-controller-io") { await buildWindowsControllerIoCi(); return; }
  if (stage === "windows-controller-hermes") { buildWindowsControllerHermesCi(); return; }
  if (!Object.hasOwn(linuxStages, stage)) { throw new Error("Unknown native CI stage: " + stage); }
  await linuxStages[/** @type {keyof typeof linuxStages} */ (stage)](ciPaths());
}

module.exports = { runStage };

runNativeCiCli(require.main === module, ([ action, ...args ]) => {
  if (action !== "stage" || !args.length) {
    const stages = [ ...Object.keys(linuxStages),
      "linux-native-component <profile>", "windows-native-core", "windows-host-sdk-sources", "windows-controller-io",
      "windows-controller-hermes", "windows-native-gpu <profile> <config.json> <config-sha256>", "windows-native-llvm21-descriptor <input.json> <sha256>" ];
    console.error("Usage: run-native-ci.js stage " + stages.join("|"));
    return 1;
  }
  return runStage(args);
});
