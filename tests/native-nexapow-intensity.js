"use strict";

const assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const { spawnSync } = require("node:child_process"), test = require("node:test");
const { extractCppBlock } = require("./common/cpp-source");
const { tempDir } = require("./common/temp-dir");

const repo = path.resolve(__dirname, "..");
/** @param {string} file */
const read = file => fs.readFileSync(path.join(repo, file), "utf8");
const compiler = process.env["CXX"] || "c++";

test.describe("NexaPoW intensity selector", { skip: process.platform !== "linux" }, () => {
  test("the production selector keeps CUDA memory tiers, overrides, and other backends", t => {
    const root = tempDir(t, "mom-nexapow-intensity-");
    const source = path.join(root, "selector.cpp"), executable = path.join(root, "selector");
    const fixture = [
      "#include <algorithm>", "#include <cstdint>", "#include <cstdlib>", "#include <cstdio>", "#include <limits>", "#include <type_traits>",
      "constexpr uint64_t MiB = 1ULL << 20, GiB = 1ULL << 30;",
      extractCppBlock(read("sycl/intensity.inc"), "static constexpr uint64_t card_class_reserved ="),
      "namespace sycl { namespace info { namespace device { struct global_mem_size {}; struct max_compute_units {}; } }",
      "class device {",
      " public:",
      "  device(uint64_t memory, unsigned compute_units, bool cuda, bool level_zero, bool alchemist, int sm)",
      "      : memory_(memory), compute_units_(compute_units), cuda_(cuda), level_zero_(level_zero), alchemist_(alchemist), sm_(sm) {}",
      "  template <typename Info> auto get_info() const {",
      "    if constexpr (std::is_same_v<Info, info::device::global_mem_size>) return memory_;",
      "    else if constexpr (std::is_same_v<Info, info::device::max_compute_units>) return compute_units_;",
      "    else return 0u;",
      "  }",
      "  uint64_t memory_; unsigned compute_units_; bool cuda_, level_zero_, alchemist_; int sm_;",
      "};",
      "}",
      "namespace mom::nvidia { inline int compute_capability(const sycl::device& device) noexcept { return device.sm_; } }",
      "inline bool mom_has_usm_device(const sycl::device&) { return true; }",
      "inline bool mom_is_cuda(const sycl::device& device) { return device.cuda_; }",
      "inline bool sycl_is_level_zero_gpu(const sycl::device& device) { return device.level_zero_; }",
      "inline bool mom_is_linux_alchemist(const sycl::device& device) { return device.alchemist_; }",
      extractCppBlock(read("sycl/pow-intensity.h"), "inline unsigned round_down_to_multiple(const unsigned value, const unsigned step)"),
      extractCppBlock(read("sycl/lib-internal.h"), "inline bool mom_parse_env_ulong(const char* const name, unsigned long& out)"),
      extractCppBlock(read("sycl/intensity.inc"), "static unsigned parse_pow_intensity_override(const unsigned local, const char* const env_name)"),
      extractCppBlock(read("sycl/intensity.inc"), "static unsigned nexapow_intensity(const sycl::device& dev)"),
      "static int check(const char* label, uint64_t memory, bool cuda, bool level_zero, bool alchemist, unsigned expected, const char* override_value = nullptr, int sm = 0) {",
      "  if (override_value) setenv(\"MOM_NEXAPOW_INTENSITY\", override_value, 1);",
      "  else unsetenv(\"MOM_NEXAPOW_INTENSITY\");",
      "  const unsigned actual = nexapow_intensity(sycl::device(memory, 80, cuda, level_zero, alchemist, sm));",
      "  if (actual == expected) return 0;",
      "  std::fprintf(stderr, \"%s: expected %u, got %u\\n\", label, expected, actual);",
      "  return 1;",
      "}",
      "#ifdef MOM_SYCL_ADAPTIVECPP_CUDA",
      "int main() {",
      "  return check(\"CUDA 5 GiB\", 5 * GiB, true, false, false, 1u << 20) ||",
      "         check(\"CUDA 8 GiB\", 8 * GiB, true, false, false, 1u << 20) ||",
      "         check(\"CUDA immediately below 10 GiB\", 10 * GiB - 1, true, false, false, 1u << 20) ||",
      "         check(\"CUDA 10 GiB boundary\", 10 * GiB, true, false, false, 1u << 22) ||",
      "         check(\"CUDA 15 GiB boundary\", 15 * GiB, true, false, false, 1u << 23) ||",
      "         check(\"CUDA below 5 GiB\", 5 * GiB - 1, true, false, false, 80 * 64) ||",
      "         check(\"override takes precedence over CUDA tier\", 5 * GiB, true, false, false, 12345, \"12345\");",
      "}",
      "#else",
      "int main() {",
      "  return check(\"non-CUDA 5 GiB\", 5 * GiB, false, false, false, 80 * 64) ||",
      "         check(\"CUDA 8 GiB on the DPC++ worker\", 8 * GiB, true, false, false, 1u << 20) ||",
      "         check(\"Ada 8 GiB on the DPC++ worker\", 8 * GiB, true, false, false, 1u << 21, nullptr, 89) ||",
      "         check(\"Ampere 8 GiB on the DPC++ worker\", 8 * GiB, true, false, false, 1u << 20, nullptr, 86) ||",
      "         check(\"Ada 16 GiB keeps the 15 GiB tier\", 16 * GiB, true, false, false, 1u << 23, nullptr, 89) ||",
      "         check(\"Ada 8 GiB override\", 8 * GiB, true, false, false, 12345, \"12345\", 89) ||",
      "         check(\"non-CUDA 10 GiB\", 10 * GiB, false, false, false, 1u << 22) ||",
      "         check(\"Level Zero 10 GiB\", 10 * GiB, false, true, false, 1u << 21) ||",
      "         check(\"Alchemist 10 GiB\", 10 * GiB, false, true, true, 1u << 22) ||",
      "         check(\"override takes precedence over generic tier\", 5 * GiB, false, false, false, 12345, \"12345\");",
      "}",
      "#endif",
      "",
    ].join("\n");
    fs.writeFileSync(source, fixture);
    // The DPC++ lane defines MOM_SYCL_HAS_CUDA as its NVIDIA worker does; without it the SM 8.9 line is compiled out.
    const lanes = { cuda: [ "-DMOM_SYCL_ADAPTIVECPP_CUDA=1" ], dpcpp: [ "-DMOM_SYCL_HAS_CUDA=1" ]};
    for (const [ lane, flags ] of Object.entries(lanes)) {
      const laneExecutable = executable + "-" + lane;
      const compiled = spawnSync(compiler, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", ...flags, source, "-o", laneExecutable ],
        { encoding: "utf8", timeout: 30000 });
      assert.equal(compiled.status, 0, compiled.error?.message || compiled.stderr);
      const result = spawnSync(laneExecutable, [], { encoding: "utf8", timeout: 10000 });
      assert.equal(result.status, 0, result.error?.message || result.stderr);
    }
  });
});
