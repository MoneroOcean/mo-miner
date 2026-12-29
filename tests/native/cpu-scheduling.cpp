// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#include "../../native/cpu-scheduling.h"

#include "test-common.h"

namespace {

constexpr unsigned KiB = 1024, MiB = 1024 * KiB;

struct SchedulingCase {
  const char* algo;
  unsigned socket_count, thread_count, l3cache, batch_mem;
  std::vector<unsigned> expected_threads;
  const char* expected_devices;
};

void test_scheduling_cases() {
  const SchedulingCase cases[] = {
      {"rx/0", 2, 8, 8 * MiB, 2 * MiB, {2, 2}, "cpu*2^2"},
      {"rx/wow", 1, 32, MiB, 2 * MiB, {1}, "cpu"},
      // panthera is a RandomX configuration: one process per socket, not one per thread.
      {"panthera", 1, 16, 32 * MiB, 256 * KiB, {16}, "cpu*16"},
      {"ghostrider", 2, 2, 32 * MiB, 2 * MiB, {8, 8}, "cpu*8^2"},
      // The L3 cache limits the eight-hash processes, but never below one: GhostRider has no smaller batch.
      {"ghostrider", 1, 4, 4 * MiB, 2 * MiB, {8, 8}, "cpu*8^2"},
      {"ghostrider", 1, 2, MiB, 2 * MiB, {8}, "cpu*8"},
  };

  for (const auto& [algo, sockets, count, cache, memory, expected, names] : cases) {
    const auto threads = mom::cpu::cpu_thread_batches(algo, sockets, count, cache, memory);
    assert(std::vector<unsigned>(threads.begin(), threads.end()) == expected);
    std::string devices;
    mom::cpu::append_grouped_cpu_devs(devices, threads);
    assert(devices == names);
  }
}

void test_result_separator() {
  std::string devices;
  mom::cpu::add_result_dev(devices, "cpu");
  mom::cpu::add_result_dev(devices, "cpu*2");
  assert(devices == "cpu,cpu*2");
  devices.clear();
  mom::cpu::append_grouped_cpu_devs(devices, {2, 2, 1});
  assert(devices == "cpu*2^2,cpu");
}

} // namespace

int main() {
  test_scheduling_cases();
  test_result_separator();
}
