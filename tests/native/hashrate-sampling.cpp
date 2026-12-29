// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#include "../../native/hashrate-sampling.h"

#include "test-check.h"

namespace {

TestChecks expect{"Hashrate sampling regression: "};

void test_gpu_dispatches_are_sampling_points() {
  unsigned remaining = 10;
  for (unsigned dispatch = 0; dispatch < 3; ++dispatch) {
    expect(mom::hashrate_check_due(1, true, remaining, 10), "GPU dispatch is due");
    expect(remaining == 10, "GPU dispatch resets counter");
  }
}

void test_zero_hash_dispatch_is_inert() {
  unsigned remaining = 7;
  expect(!mom::hashrate_check_due(0, false, remaining, 10), "zero CPU dispatch is not due");
  expect(remaining == 7, "zero CPU dispatch preserves counter");

  remaining = 3;
  expect(!mom::hashrate_check_due(0, true, remaining, 10), "zero GPU dispatch is not due");
  expect(remaining == 3, "zero GPU dispatch preserves counter");
}

void test_cpu_dispatch_interval_is_unchanged() {
  unsigned remaining = 10;
  for (unsigned interval = 0; interval < 2; ++interval) {
    for (unsigned dispatch = 1; dispatch < 10; ++dispatch) {
      expect(!mom::hashrate_check_due(1, false, remaining, 10), "CPU dispatch waits for interval");
      expect(remaining == 10 - dispatch, "CPU dispatch decrements counter");
    }
    expect(mom::hashrate_check_due(1, false, remaining, 10), "tenth CPU dispatch is due");
    expect(remaining == 10, "tenth CPU dispatch resets counter");
  }
}

void test_cpu_gpu_transitions_reset_sampling_state() {
  unsigned remaining = 10;
  for (unsigned dispatch = 0; dispatch < 3; ++dispatch)
    expect(!mom::hashrate_check_due(1, false, remaining, 10), "CPU pre-transition waits");
  expect(remaining == 7, "CPU pre-transition decrements");

  expect(mom::hashrate_check_due(1, true, remaining, 10), "GPU transition is due");
  expect(remaining == 10, "GPU transition resets counter");
  expect(!mom::hashrate_check_due(0, false, remaining, 10), "zero dispatch after GPU is inert");
  expect(remaining == 10, "zero dispatch after GPU preserves counter");

  for (unsigned dispatch = 1; dispatch < 10; ++dispatch)
    expect(!mom::hashrate_check_due(1, false, remaining, 10), "CPU post-transition waits");
  expect(mom::hashrate_check_due(1, false, remaining, 10), "CPU post-transition is due");
  expect(remaining == 10, "CPU post-transition resets counter");
}

} // namespace

int main() {
  for (auto check : {test_gpu_dispatches_are_sampling_points, test_zero_hash_dispatch_is_inert,
                     test_cpu_dispatch_interval_is_unchanged, test_cpu_gpu_transitions_reset_sampling_state})
    check();
  std::puts("Hashrate sampling host test passed");
}
