// Shared host stand-ins for the two source-extracted CUDA scheduling policies.
#pragma once

#include "test-check.h"

#include <chrono>
#include <cmath>
#include <memory>
#include <optional>

using test::require;
struct Device {
  bool cuda = true;
};
struct Control;
struct Queue {
  Device device;
  Control* control = nullptr;
  Device get_device() const { return device; }
};
inline bool mom_is_cuda(Device device) { return device.cuda; }

template <typename Run> void expect_runtime_error(Run run, const char* message) {
  try {
    run();
  } catch (const std::runtime_error& error) {
    require(error.what() == std::string_view(message), "runtime fault replaced");
    return;
  }
  throw std::logic_error("runtime fault masked");
}

// The second route returns the same two full proofs in reverse order when requested.
// Corrupt a byte or remove an entire proof to exercise the two comparison failures.
template <typename Solution> std::vector<Solution> proof_pair(bool reverse, bool mismatch, bool truncate) {
  std::vector<Solution> pair(2);
  pair[0].encoded = {1, 2};
  pair[1].encoded = {3, 4};
  if (reverse) std::reverse(pair.begin(), pair.end());
  if (truncate) pair.pop_back();
  else if (mismatch) pair.back().encoded[1] ^= 1;
  return pair;
}
