"use strict";

const assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path"),
  { test } = require("node:test");
const { acppGpuProfiles, gpuProfileBuildOrder, gpuProfilesSorted } = require("../scripts/native-gpu-profiles");
const repo = path.resolve(__dirname, "..");

test("GPU build order and sorted inventory are distinct", () => {
  assert.deepEqual(gpuProfileBuildOrder, [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]);
  assert.deepEqual(gpuProfilesSorted, [ "acpp-cuda", "acpp-hip", "dpcpp", "dpcpp-opencl", "oneapi" ]);
  assert.deepEqual(acppGpuProfiles, [ "acpp-cuda", "acpp-hip" ]);
});

test("the shared profile set matches documented artifacts and runtime factory declarations", () => {
  const gpuConfig = fs.readFileSync(path.join(repo, "GPU-CONFIG.md"), "utf8"),
    table = gpuConfig.split("## Compiler artifacts")[1]?.split("\n## ")[0] || "",
    rows = table.split("\n").filter(line => line.startsWith("|")).slice(2);
  assert.deepEqual(rows.map(line => line.split("|").slice(1, -1).map(cell => cell.trim())),
    gpuProfileBuildOrder.map(key => [ key, key + "/mom.node", key + "/mom.node" ]));
  const dispatch = fs.readFileSync(path.join(repo, "runtime/gpu-dispatch.cpp"), "utf8"),
    declaredProfiles =
      [ ...dispatch.matchAll(/\bextern "C"\s+const mom::runtime::GpuTable\*\s+mom_native_gpu_([a-z][a-z0-9_]*)\(\);/g) ]
        .map(row => String(row[1]).replaceAll("_", "-")).sort(),
    branches = dispatch.split(/std::strcmp\(key,\s*"([a-z][a-z0-9-]*)"\)\s*==\s*0/);
  assert.deepEqual(declaredProfiles, gpuProfilesSorted);
  const selected = [];
  for (let i = 1; i < branches.length; i += 2) {
    const key = branches[i], factory = branches[i + 1]?.match(/table\s*=\s*mom_native_gpu_(\w+)\(\);/)?.[1];
    assert.ok(key);
    selected.push(key);
    assert.equal(factory, key.replaceAll("-", "_"), key);
  }
  assert.deepEqual(selected.sort(), gpuProfilesSorted);
});
