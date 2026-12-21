"use strict";

const { runNativeCiCli } = require("../native-ci-job");
const { runWindowsLlvmCiJob, stages: phases } = require("../run-native-windows-llvm-ci");
const { chainContext, windowsPhaseEnvironment } = require("./chain");

/** @param {NodeJS.ProcessEnv} [environment] */
function runWindowsLlvmChain(environment = process.env) {
  const context = chainContext(environment);
  return runWindowsLlvmCiJob(context, () => windowsPhaseEnvironment(context, environment));
}

module.exports = { phases, runWindowsLlvmChain };

if (require.main === module) {
  runNativeCiCli(() => {
    if (process.argv.length !== 2) { throw new Error("Usage: windows-llvm.js"); }
    return runWindowsLlvmChain();
  });
}
