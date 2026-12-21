// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#include "core.h"
#include "cpu-scheduling.h"
#include "../sycl/lib.h"

#include "backend/cpu/Cpu.h"
#include "crypto/cn/CnCtx.h"
#include "crypto/cn/CryptoNight.h"
#include "crypto/ghostrider/ghostrider.h"
#include "crypto/randomx/configuration.h"
#include "crypto/randomx/aes_hash.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>

const constexpr unsigned MAX_BLOB_LEN = 512;
#include "job/algorithms.inc"

#include "job/setup.inc"

// Publish the first GPU job's SYCL program build options from the loop thread before the compute
// thread starts; compute threads never write the environment (other threads read it concurrently).
// DPC++ applies the options at the process's first program build, so later jobs cannot change them.
void Core::prepare(const Message& first) {
  if (first.name != "job" && first.name != "bench" && first.name != "test") return;
  const auto algo = first.values.find("algo");
  const auto dev = first.values.find("dev");
  if (algo == first.values.end() || dev == first.values.end() || !gpu_algos.contains(algo->second)) return;
  // Any call below delay-loads the optional Windows SYCL DLL, which CPU-only addons lack: a failed
  // delay load is not a C++ exception, so jobs that need neither setting must not reach it. Nor
  // must a job without a SYCL device: "cpu" selects the native CPU backend, as in set_job().
  const std::string dev_name = dev->second.substr(0, dev->second.find('*'));
  if (dev_name == "cpu") return;
  const SyclCompileOptions options = sycl_compile_options_for(algo->second);
  const bool strict_checks = algo->second == "c29"; // the only kernel with a strict device check
  if (options == SyclCompileOptions::none && !strict_checks) return;
  try {
    // Tests and benchmarks fail on device states that only slow mining down (see sycl/lib.h).
    if (strict_checks) sycl_set_strict_device_checks(first.name != "job");
    if (options != SyclCompileOptions::none) sycl_set_compile_options(algo->second, dev_name);
  } catch (...) {
    // The job itself reports an unusable device or missing GPU runtime.
  }
}

// Answer "algo_params": every supported algorithm with its default devices and tuning for this
// host, from the controller's CPU topology plus SYCL GPU discovery (skipped for CPU-only runs).
void Core::get_algo_params(const MessageValues& v) {
  const auto topology = [&](const char* const key) {
    const auto it = v.find(key);
    if (it == v.end()) throw std::string("Missing ") + key + " algo_params key";
    unsigned value = 0;
    if (!mom::job_boundary::parse_unsigned(it->second, value))
      throw std::string("Invalid unsigned algo_params topology");
    return value;
  };
  const unsigned cpu_sockets = topology("cpu_sockets"), cpu_threads = topology("cpu_threads");
  const unsigned cpu_l3cache = topology("cpu_l3cache");
  const auto cpu = mom::cpu::normalize_cpu_topology(cpu_sockets, cpu_threads, cpu_l3cache);
  MessageValues result;
  for (const auto& [name, id] : cpu_name2algo)
    result[name] = mom::cpu::cpu_algo_devs(name, MAX_CN_CPU_WAYS, cpu, xmrig::Algorithm(id).l3());

  // CPU-only Windows workers must not delay-load the optional SYCL DLL.
  if (!mom_native_env_enabled("MOM_SKIP_SYCL_ALGO_PARAMS")) {
    std::map<std::string, DEV> families;
    for (const auto& [name, algo] : gpu_algos) families.emplace(name, algo.dev);
    algo_params(families, result);
  }
  send_msg("algo_params", std::move(result));
}
