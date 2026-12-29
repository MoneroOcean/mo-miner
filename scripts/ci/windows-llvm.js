"use strict";

const { runNativeCiCli } = require("../native-ci-job");
const { runWindowsLlvmCiJob, stages: phases } = require("../native-ci-windows-llvm");
const { chainContext, windowsPhaseEnvironment } = require("./job");

/** @param {NodeJS.ProcessEnv} [environment] */
function runWindowsLlvmChain(environment = process.env) {
  const context = chainContext(environment);
  return runWindowsLlvmCiJob(context, () => windowsPhaseEnvironment(context, environment));
}

module.exports = { phases, runWindowsLlvmChain };

runNativeCiCli(require.main === module, args => {
  if (args.length) { throw new Error("Usage: windows-llvm.js"); }
  return runWindowsLlvmChain();
});
