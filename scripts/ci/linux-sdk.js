"use strict";

// Linux SDK prerequisite CI steps that need more than a plain seal: restoring the pinned source
// cohort and exporting admitted HIP headers and the ACPP frontend. Every input tar is read from `${RUNNER_TEMP}/incoming`.

const fs = require("node:fs"), path = require("node:path");
const ciRocm = require("../native-ci-linux-rocm"),
  ciSources = require("../native-ci-linux-sources"),
  ciTar = require("../native-ci-job"),
  { appendWorkflowOutputs, ciCommand, runNativeCiCli } = ciTar;
const { fileHash } = require("../build-source-inputs");

/** @typedef {ReturnType<typeof ciSources.ciPaths>} CiPaths */

/** Restore the pinned original Linux source cohort for CUDA image admission, then drop its tar.
 * @param {CiPaths} paths @param {NodeJS.ProcessEnv} [environment] */
function restoreCudaImageSources(paths, environment = process.env) {
  const state = ciSources.linuxSourceStatePaths(paths);
  ciSources.dpcppSourceArchivePin(state.incomingTar, environment["MOM_NATIVE_LINUX_SOURCE_BUNDLE_SHA256"] || "");
  ciTar.extractState(state.incomingTar, "/tmp", [ state.sourceName ]);
  ciSources.verifyLinuxSources(paths, state, "/usr/bin/git");
  fs.unlinkSync(state.incomingTar);
}

/** Export the already admitted HIP headers into a small same-run tar without rebuilding ROCm.
 * @param {CiPaths} paths @returns {{bundle_sha256: string, handoff_sha256: string}} */
function exportRocmHipHeadersCi(paths) {
  const { exportRocmHipHeaders } = require("../native-rocm-hip-headers");
  const state = ciRocm.rocmComgrStatePaths(paths, paths.env), name = "native-rocm-hip-headers-" + paths.suffix,
    root = path.join("/tmp", name), archive = path.join(paths.runnerTemp, name + ".tar");
  exportRocmHipHeaders(state.hipHeadersRoot, root, paths.suffix);
  ciTar.packState(archive, "/tmp", [ name ]);
  return { bundle_sha256: fileHash(archive), handoff_sha256: fileHash(path.join(root, "handoff.json")) };
}

/** Export the ACPP frontend matching the installed LLVM SDK, admit it, and pack it without LLVM libraries.
 * @param {CiPaths} paths @returns {{frontend_bundle_sha256: string, frontend_handoff_sha256: string}} */
function exportAcppFrontendCi(paths) {
  const { exportLinuxLlvmAcppFrontend, linuxLlvmAcppFrontendInputs } = require("../native-linux-llvm-tools");
  const name = "native-linux-llvm-acpp-frontend-" + paths.suffix, parent = path.join(paths.runnerTemp, "acpp-frontend-export-" + paths.suffix);
  fs.mkdirSync(parent, { mode: 0o700 });
  const bundle = path.join(parent, name), archive = path.join(paths.runnerTemp, name + ".tar");
  const produced = exportLinuxLlvmAcppFrontend(paths.output, bundle);
  linuxLlvmAcppFrontendInputs(bundle, { handoffSha256: produced.handoffSha256 });
  ciTar.packState(archive, parent, [ name ]);
  return { frontend_bundle_sha256: fileHash(archive), frontend_handoff_sha256: produced.handoffSha256 };
}

/** Dispatch one Linux SDK CI command; outputs are appended to GITHUB_OUTPUT. @param {string[]} args */
function main(args) {
  ciCommand(args, "linux-sdk.js", {
    "cuda-images-sources": () => restoreCudaImageSources(ciSources.ciPaths()),
    "rocm-hip-headers": () => appendWorkflowOutputs(process.env, exportRocmHipHeadersCi(ciSources.ciPaths())),
    "acpp-frontend": () => appendWorkflowOutputs(process.env, exportAcppFrontendCi(ciSources.ciPaths())),
  }, "Linux SDK CI commands take no further arguments");
}

module.exports = { main };

runNativeCiCli(require.main === module, main);
