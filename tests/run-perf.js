"use strict";

const { resolveNodeRunner, spawnAndExit } = require("./common/miner-command");
const { perfTests } = require("./vectors");

const algo = process.argv[2];
const availableAlgos = perfTests.map((definition) => definition.algo);
if (algo && algo !== "gpu" && !availableAlgos.includes(algo)) {
  console.error(`Unknown perf algo: ${algo}`);
  console.error(`Available algos: gpu, ${availableAlgos.join(", ")}`);
  process.exit(1);
}

const testArgs = [
  "--require",
  "./tests/common/test-output-buffer.js",
  "--test",
  "--test-reporter=./tests/common/spec-reporter.js",
  "--test-concurrency=1",
  "tests/perf.js",
];
// perf.js reads these; MOM_PERF_SAMPLES is forwarded as-is when set.
/** @type {Record<string, string | undefined>} */
const testEnv = {};
if (algo === "gpu") { testEnv["MOM_PERF_GPU_ONLY"] = "1"; } else if (algo) { testEnv["MOM_PERF_ALGO"] = algo; }
if (process.env["MOM_PERF_SAMPLES"]) { testEnv["MOM_PERF_SAMPLES"] = process.env["MOM_PERF_SAMPLES"]; }

const runner = resolveNodeRunner(testArgs, testEnv);
spawnAndExit(runner.command, runner.args, { env: runner.env });
