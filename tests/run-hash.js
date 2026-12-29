"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { repoRoot, resolveNodeRunner, spawnAndExit } = require("./common/miner-command");

// Release packages contain hash vectors but omit source-only policy and build tests.
const hasLogicSuite = fs.existsSync(path.join(repoRoot, "opts.js"));
// A standalone candidate has no N-API addon. Its CPU vectors exercise the real Core through
// the application; development-addon lifecycle checks remain part of Engineering Mode.
const addonSuite = process.env["MOM_TEST_EXECUTABLE"] ? [] : [ "tests/native-addon.js" ];
// Every other top-level file is logic coverage, so a new source test cannot be left out of the dispatcher:
// runners and shared modules, hardware-bound suites, and the Windows PowerShell checks source-gates runs directly.
const outsideLogic = new Set([ "run-hash.js", "run-perf.js", "perf.js", "vectors.js", "ipc-followon.js",
  "all.js", "cpu.js", "gpu.js", "discrete-gpu.js", "integrated-gpu.js", "multi-gpu.js", "fishhash-batch.js",
  "pearlhash-fixed-b.js", "portable-gpu-cpu.js", "native-addon.js", "host.js", "hoohash-host.js", "qpow-host.js",
  "pearlhash-claim.js", "windows-script-safety.js" ]);
const logicSuite = hasLogicSuite ? fs.readdirSync(path.join(repoRoot, "tests")).filter(name => name.endsWith(".js") &&
  !outsideLogic.has(name)).sort().map(name => "tests/" + name) : [];

const suites = {
  all: [ ...(hasLogicSuite ? [ ...logicSuite, ...addonSuite ] : []), "tests/all.js" ],
  logic: logicSuite,
  host: [ "tests/host.js", ...logicSuite, "tests/hoohash-host.js", "tests/qpow-host.js", "tests/pearlhash-claim.js" ],
  cpu: [ "tests/cpu.js", ...addonSuite ],
  engineering: [ "tests/cpu.js", ...addonSuite, "tests/portable-gpu-cpu.js" ],
  gpu: [ "tests/gpu.js" ],
  "gpu-discrete": [ "tests/discrete-gpu.js" ],
  "gpu-fishhash-batch": [ "tests/fishhash-batch.js" ],
  "gpu-integrated": [ "tests/integrated-gpu.js" ],
  "gpu-multi": [ "tests/multi-gpu.js" ],
  "gpu-pearlhash-fixed-b": [ "tests/pearlhash-fixed-b.js" ],
  "gpu-portable-cpu": [ "tests/portable-gpu-cpu.js" ],
};

const suite = process.argv[2] || "all";
const selectedSuites = Object.hasOwn(suites, suite) ? suites[suite] : undefined;
if (!selectedSuites) {
  console.error(`Unknown test suite: ${suite}. Choose: ${Object.keys(suites).join(", ")}`);
  process.exit(1);
}
const sourceOnly = suite === "logic" || suite === "host";
if (sourceOnly && !hasLogicSuite) {
  console.error(`The ${suite} suite requires a source checkout.`);
  process.exit(1);
}
if (suite === "host" && process.platform !== "linux") {
  console.error("The host suite requires Linux, Bash and a C++ compiler. Use the logic suite on Windows.");
  process.exit(1);
}

const testArgs = [
  "--require",
  "./tests/common/no-pool-network.js",
  "--require",
  "./tests/common/test-output-buffer.js",
  "--test",
  "--test-reporter=./tests/common/spec-reporter.js",
  // Some suites touch the same physical GPU through different backends. Keep top-level files
  // serialized; the algorithm-centric GPU matrix controls safe device-level concurrency itself.
  "--test-concurrency=1",
  ...selectedSuites,
];

const usesVendorMatrix = suite === "all" || suite === "gpu" || suite === "gpu-discrete";
const portableOpencl = (process.env["MOM_GPU_BACKEND"] || "").toLowerCase() === "opencl";
const configuredVendors = process.env["MOM_GPU_TEST_VENDORS"];
// OpenCL owns the generic matrix. Clear inherited vendor labels before either runner can schedule
// the same physical GPU again through a native backend.
const vendorEnv = usesVendorMatrix && configuredVendors
  ? { MOM_GPU_TEST_VENDORS: portableOpencl ? undefined : configuredVendors }
  : {};
// Source suites assert maintained build policy; documented developer build controls (tuned CPU,
// forced rebuilds, disabled caches, plan-only builds) would otherwise change it.
const developerBuildControls = [ "MOM_CPU_MARCH", "MOM_FORCE_REBUILD", "MOM_NATIVE_CACHE", "MOM_LINUX_BUILD_PLAN_ONLY",
  "MOM_DPCPP_IMPL", "MOM_COMBINED_TARGETS" ];
const runnerEnv = sourceOnly
  ? { ...vendorEnv, ...Object.fromEntries(developerBuildControls.map(key => [ key, undefined ])) }
  : vendorEnv;
// Source checks must not build a development container or probe GPU runtimes.
const runner = sourceOnly
  ? { command: process.execPath, args: testArgs, env: runnerEnv }
  : resolveNodeRunner(testArgs, runnerEnv);
spawnAndExit(runner.command, runner.args, { env: runner.env });
