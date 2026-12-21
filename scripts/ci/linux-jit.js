"use strict";

const { runNativeCiCli } = require("../native-ci-job");
const { ciPaths } = require("../native-ci-linux-sources");
const { buildLinuxJitSdk } = require("../native-ci-linux-jit");
const { linuxJitPhases: phases } = require("./chain");

function runLinuxJitChain() { return buildLinuxJitSdk(ciPaths()); }

module.exports = { phases, runLinuxJitChain };

if (require.main === module) {
  runNativeCiCli(() => {
    if (process.argv.length !== 2) { throw new Error("Usage: linux-jit.js"); }
    return runLinuxJitChain();
  });
}
