"use strict";

const { test, assert, spawnSync, read, suiteFixture, testCases, testRows } = require("./common/host-test");
const { cppWarnings, expectRun, extractCppBlock, writeCppProbe } = require("./common/cpp-source");

test.describe("Native Intel device selection", { skip: process.platform === "win32" }, () => {
  const fixture = suiteFixture("mom-intel-selection-", temporary => {
    const runtime = read("sycl/runtime.inc"), internal = read("sycl/lib-internal.h"), params = read("sycl/algo-params.inc");
    // update_str2dev is a function-try-block: its handler follows the extracted try body.
    const update = extractCppBlock(runtime, "static void update_str2dev(").trimEnd();
    const handler = extractCppBlock(runtime.slice(runtime.indexOf(update) + update.length).trimStart(), "catch (...)");
    const discovery = [ "static std::string gpu_identity_key(", "static unsigned gpu_number(",
      "static std::string selected_gpu_backend(", "static unsigned selected_stable_gpu_number(",
      "static void sort_gpus_by_name(" ].map(anchor => extractCppBlock(runtime, anchor)).join("") +
      update + " " + handler + extractCppBlock(runtime, "static std::string available_dev_str() {");
    const source = String.raw`
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace sycl {
namespace info {
namespace device { struct name {}; struct vendor {}; struct vendor_id {}; struct host_unified_memory {}; }
namespace platform { struct name {}; }
}
struct platform;
struct device {
  std::string name, vendor, api;
  bool integrated, cpu, fault = false;
  // A real default SYCL device performs its own runtime selection, which discovery must avoid.
  device(const char* name, const char* vendor, const char* api, bool integrated, bool cpu = false)
    : name(name), vendor(vendor), api(api), integrated(integrated), cpu(cpu) {}
  bool is_cpu() const { return cpu; }
  bool is_gpu() const { return !cpu; }
  platform get_platform() const;
  template<class T> auto get_info() const {
    if constexpr (std::is_same_v<T, info::device::host_unified_memory>) {
      if (fault) throw std::runtime_error("metadata fault");
      return integrated;
    } else if constexpr (std::is_same_v<T, info::device::vendor_id>) {
      if (fault) throw std::runtime_error("metadata fault");
      return vendor == "AMD" ? 1022u : vendor == "Advanced Micro Devices" ? 0x1002u : vendor == "NVIDIA Corporation" ? 0x10deu : 0x8086u;
    } else if constexpr (std::is_same_v<T, info::device::vendor>) {
      return vendor;
    } else {
      return name;
    }
  }
};
struct platform {
  std::string name;
  std::vector<device> devices;
  static std::vector<platform> fixtures;
  static std::vector<platform> get_platforms() { return fixtures; }
  std::vector<device> get_devices() const { return devices; }
  template<class T> std::string get_info() const { return name; }
};
std::vector<platform> platform::fixtures;
platform device::get_platform() const { return {api, {}}; }
}
bool mom_is_cuda(const sycl::device& d) { return d.api == "CUDA"; }
bool mom_is_hip(const sycl::device& d) { return d.api == "HIP"; }
bool mom_is_opencl(const sycl::device& d) { return d.api == "OpenCL"; }
bool sycl_is_level_zero_gpu(const sycl::device& d) { return d.is_gpu() && d.api == "Level-Zero"; }
static std::map<std::string, sycl::device> str2dev;
static std::string available_dev_str();
` + extractCppBlock(internal, "inline bool mom_parse_env_ulong(") +
      extractCppBlock(internal, "inline bool is_integrated_gpu(") +
      discovery +
      extractCppBlock(params, "sycl::device get_dev(") + String.raw`
int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "mixed";
  const sycl::device cpu{"CPU", "Host", "OpenCL", false, true};
  // Misleading names ensure memory metadata, not product-name heuristics, decides the split.
  const sycl::device integrated{"Z Discrete-looking", "Intel Corporation", "OpenCL", true};
  const sycl::device discrete{"B Integrated-looking", "Intel Corporation", "OpenCL", false};
  const sycl::device amd{"A AMD", "Advanced Micro Devices", "OpenCL", false};
  const sycl::device nvidia{"N NVIDIA", "NVIDIA Corporation", "CUDA", false};
  sycl::platform::fixtures = {{"OpenCL", {integrated, discrete, amd, cpu}}, {"CUDA", {nvidia}}};
  if (mode == "igpu-only") sycl::platform::fixtures = {{"OpenCL", {integrated, cpu}}};
  if (mode == "dgpu-only") sycl::platform::fixtures = {{"OpenCL", {discrete, cpu}}};
  if (mode == "amd-worker") {
    auto hip = amd;
    hip.api = "HIP";
    hip.vendor = "AMD"; // AdaptiveCpp HIP exposes the non-PCI numeric vendor ID 1022.
    sycl::platform::fixtures = {{"HIP", {hip, cpu}}};
  }
  if (mode == "nvidia-worker") sycl::platform::fixtures = {{"CUDA", {nvidia, cpu}}};
  if (mode == "two-amd") {
    auto second = amd;
    second.name = "Y AMD";
    sycl::platform::fixtures = {{"OpenCL", {second, integrated, amd, cpu}}, {"CUDA", {nvidia}}};
  }
  if (mode == "duplicates") {
    auto preferred = discrete;
    preferred.api = "Level-Zero";
    auto preferred_integrated = integrated;
    preferred_integrated.api = "Level-Zero";
    sycl::platform::fixtures = {{"OpenCL", {integrated, discrete, cpu}},
                                {"Level-Zero", {preferred_integrated, preferred}}};
  }
  if (mode == "fault" || mode == "retry-fault") {
    auto failed = discrete;
    failed.fault = true;
    sycl::platform::fixtures = {{"OpenCL", {failed, cpu}}};
  }
  if (mode == "retry-fault" || mode == "retry-index") {
    try {
      update_str2dev();
    } catch (...) {
      const bool cleared = str2dev.empty();
      try {
        get_dev(mode == "retry-fault" ? "gpu1" : "gpu2");
      } catch (...) {
        std::cout << (cleared ? "cleared;retry rejected\n" : "retained;retry rejected\n");
        return cleared ? 0 : 4;
      }
    }
    std::cerr << "unvalidated device admitted\n";
    return 4;
  }
  if (mode == "verbose" || mode == "verbose-cpu-only") {
    if (mode == "verbose-cpu-only") sycl::platform::fixtures = {{"OpenCL", {cpu}}};
    update_str2dev(true);
    return 0;
  }
  try {
    update_str2dev();
    for (const auto& [key, device] : str2dev)
      std::cout << key << ":" << device.name << ":" << device.api << "\n";
  } catch (const std::string& error) {
    std::cerr << error << "\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 3;
  }
}
`;
    const probe = writeCppProbe(temporary, "selection", source);
    expectRun(process.env["CXX"] || "c++", [ "-std=c++20", "-O0", ...cppWarnings, probe.source, "-o", probe.executable ]);
    return probe.executable;
  });

  function run(backend, mode = "mixed", index = "") {
    const env = { ...process.env };
    delete env["MOM_GPU_BACKEND"];
    delete env["MOM_GPU_INDEX"];
    if (backend) { env["MOM_GPU_BACKEND"] = backend; }
    if (index) { env["MOM_GPU_INDEX"] = index; }
    return spawnSync(fixture.executable, [ mode ], { env, encoding: "utf8" });
  }

  function expectSuccess(result, expected) {
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stdout, expected);
  }

  const cpu = "cpu1:CPU:OpenCL\n";
  const discrete = "gpu2:B Integrated-looking:OpenCL\n";
  const integrated = "gpu4:Z Discrete-looking:OpenCL\n";
  const all = cpu + "gpu1:A AMD:OpenCL\n" + discrete + "gpu3:N NVIDIA:CUDA\n" + integrated;

  function discovery(backends, description, expected) {
    for (const backend of backends) {
      test((backend || "unset") + " " + description, () => expectSuccess(run(backend), expected));
    }
  }
  const intelClass = "selects only the requested Intel memory class";
  discovery([ "intel", "INTEL" ], intelClass, cpu + discrete);
  discovery([ "intel_igpu", "INTEL_IGPU" ], intelClass, cpu + integrated);
  discovery([ "", "all", "opencl", "cpu" ], "leaves generic native discovery unchanged", all);
  const vendorClass = "discovers only its vendor and numbers devices in the worker's namespace";
  discovery([ "amd", "AMD" ], vendorClass, cpu + "gpu1:A AMD:OpenCL\n");
  discovery([ "nvidia", "NVIDIA" ], vendorClass, cpu + "gpu1:N NVIDIA:CUDA\n");

  test("a selected vendor with no usable GPU says what to check", () => {
    const message = (backend) =>
      `No ${backend} GPU found: check its driver, or update MoM if the GPU is newer than this release\n`;
    for (const backend of [ "amd", "NVIDIA", "intel", "intel_igpu" ]) {
      expectSuccess(run(backend, "verbose-cpu-only"), message(backend.toLowerCase()) + "cpu1: CPU via OpenCL\n");
    }
    for (const backend of [ "", "opencl" ]) {
      const result = run(backend, "verbose-cpu-only");
      assert.equal(result.stdout, "cpu1: CPU via OpenCL\n", backend);
    }
    for (const backend of [ "amd", "nvidia" ]) {
      const result = run(backend, "verbose");
      assert.equal(result.status, 0, result.stderr);
      assert.doesNotMatch(result.stdout, /No .* GPU found/);
      assert.match(result.stdout, /^gpu1: /m);
    }
  });

  function metadataFailure(name, backends) {
    testRows(name, () => backends, (backend) => {
      const result = run(backend, "fault");
      assert.equal(result.status, 3, result.stderr);
      assert.equal(result.stdout, "", backend);
      assert.equal(result.stderr, "metadata fault\n", backend);
    });
  }
  metadataFailure("vendor metadata failures cannot admit an unverified AMD or NVIDIA device", [ "amd", "nvidia" ]);

  test("multiple selected-vendor GPUs keep deterministic local numbering", () => {
    expectSuccess(run("amd", "two-amd"), cpu + "gpu1:A AMD:OpenCL\ngpu2:Y AMD:OpenCL\n");
  });

  test("mixed control discovery and vendor-only workers agree on device names", () => {
    for (const [ backend, mode ] of [[ "amd", "amd-worker" ], [ "nvidia", "nvidia-worker" ]]) {
      const names = (output) => output.trim().split("\n").filter(row => row.startsWith("gpu")).map(row => row.split(":")[0]);
      const control = run(backend), worker = run(backend, mode);
      assert.equal(control.status, 0, control.stderr); assert.equal(worker.status, 0, worker.stderr);
      assert.deepEqual(names(control.stdout), names(worker.stdout));
    }
  });

  test("a missing requested vendor does not silently select another GPU", () => {
    for (const backend of [ "amd", "nvidia" ]) {
      expectSuccess(run(backend, "igpu-only"), cpu);
    }
    // An out-of-range HIP visibility mask can leave only CUDA visible in a combined runtime.
    expectSuccess(run("amd", "nvidia-worker"), cpu);
  });

  testCases([
    [ "Intel index selects the original stable name, not a filtered ordinal", "intel", "1", discrete ],
    [ "uppercase iGPU index selects the original stable name", "INTEL_IGPU", "3", integrated ],
  ], (_t, backend, index, expected) => expectSuccess(run(backend, "mixed", index), cpu + expected));

  test("excluded and absent indices fail without fallback or remapping", () => {
    const cases = [[ "intel", "0" ], [ "intel", "3" ], [ "intel_igpu", "1" ],
      [ "intel_igpu", "0" ], [ "intel", "9" ], [ "intel_igpu", "9" ]];
    for (const [ backend, index ] of cases) {
      const result = run(backend, "mixed", index);
      assert.equal(result.status, 2, `${backend}:${index} ${result.stderr}`);
      assert.equal(result.stdout, "");
      assert.match(result.stderr, /MOM_GPU_INDEX selects gpu/);
    }
  });

  test("missing Intel memory class never admits the opposite class", () => {
    const cases = [[ "intel", "igpu-only" ], [ "intel_igpu", "dgpu-only" ]];
    for (const [ backend, mode ] of cases) {
      expectSuccess(run(backend, mode), cpu);
      assert.equal(run(backend, mode, "0").status, 2);
    }
  });

  test("duplicate API devices retain one stable identity and Level Zero preference", () => {
    expectSuccess(run("intel", "duplicates"), cpu + "gpu1:B Integrated-looking:Level-Zero\n");
    expectSuccess(run("intel_igpu", "duplicates", "1"), cpu + "gpu2:Z Discrete-looking:Level-Zero\n");
  });

  metadataFailure("Intel metadata query failure cannot classify a GPU as discrete", [ "intel", "intel_igpu" ]);

  test("generic OpenCL index behavior stays stable", () => {
    assert.equal(run("opencl", "fault").status, 0);
    expectSuccess(run("opencl", "mixed", "0"), cpu + "gpu1:A AMD:OpenCL\n");
  });

  test("metadata failure clears cached inventory and actual get_dev retries fail closed", () => {
    expectSuccess(run("intel", "retry-fault"), "cleared;retry rejected\n");
  });

  test("excluded index failure cannot be bypassed by an actual get_dev retry", () => {
    expectSuccess(run("intel", "retry-index", "0"), "cleared;retry rejected\n");
  });
});
