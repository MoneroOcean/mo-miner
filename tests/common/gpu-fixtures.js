"use strict";

const assert = require("node:assert/strict");
const { addIntegratedCases } = require("./gpu-test-matrix");

// Keep caller policy instances intact. Some probes load a private copy with a recording driver query.
function testJobApi(env = process.env, {
  opt = require("../../opts").create_default_opts(), policy = require("../../compiler-policy"), platform,
} = {}) {
  const stub = Object.assign(Object.create(process), { env });
  if (platform !== undefined) { Object.defineProperty(stub, "platform", { value: platform }); }
  return require("../../miner/jobs")({
    h: require("../../helper"), opt, process: stub, compilerPolicy: policy, gpuTuning: require("../../gpu-tuning"),
    messageHandler: () => undefined, isExiting: () => false,
    getComputeCore: () => null, getLastJob: () => null, setLastJob: () => undefined,
  });
}

function discreteDevice(algo, dev, description, selection = dev) {
  return { skipped: false, devices: [{ dev, description, integrated: false }], params: { [algo]: selection }};
}

function selectedDefinition(entry) {
  const first = entry.definitions[0];
  assert.ok(first && entry.select, entry.name);
  return entry.select(first);
}

// Only the integrated result is available. Strict fixtures reject probing either other route.
async function integratedPlan(algo, devices, strict = false) {
  const plan = new Map();
  const unused = name => async () => {
    if (strict) { throw new Error("unexpected " + name + " discovery"); }
    return { skipped: true, reason: "unused" };
  };
  await addIntegratedCases(plan, algo, {
    openclCpu: unused("CPU"), openclGpu: unused("OpenCL"),
    intelIntegrated: async () => ({ skipped: false, devices, params: {}}),
  });
  return plan;
}

module.exports = { testJobApi, discreteDevice, selectedDefinition, integratedPlan };
