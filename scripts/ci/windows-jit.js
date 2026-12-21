"use strict";

const { runNativeCiCli } = require("../native-ci-job");
const { runWindowsJitCiJob } = require("../run-native-windows-jit-ci");
const { chainContext, jitPhases: phases, windowsPhaseEnvironment } = require("./chain");

/** @param {NodeJS.ProcessEnv} [environment] */
function runWindowsJitChain(environment = process.env) {
  const context = chainContext(environment);
  return runWindowsJitCiJob(context, () => {
    const env = windowsPhaseEnvironment(context, environment);
    return { ...env, MOM_NATIVE_WINDOWS_JIT_RUN_DEADLINE_EPOCH: env.MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH,
      MOM_NATIVE_WINDOWS_JIT_DEADLINE_EPOCH: env.MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH };
  });
}

module.exports = { phases, runWindowsJitChain };

if (require.main === module) {
  runNativeCiCli(() => {
    if (process.argv.length !== 3 || process.argv[2] !== "chain") { throw new Error("Usage: windows-jit.js chain"); }
    return runWindowsJitChain();
  });
}
