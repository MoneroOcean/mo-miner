// Host-only coverage for PearlHash capacity admission and shared matrix allocation.
#include "pow-intensity.h"

#include "fault-harness.h"

namespace fixture_allocator {

enum class Action { success, null_result, memory_allocation, feature_not_supported, invalid, runtime, unrelated_error };

inline Action action;
inline unsigned calls;
inline std::vector<void*> freed;
alignas(std::max_align_t) inline std::byte token[64];

template <typename T> T* allocate() {
  require(++calls == 1, "optional transcript allocator call count changed");
  if (action == Action::null_result) return nullptr;
  if (action == Action::memory_allocation) throw sycl::exception{sycl::errc::memory_allocation};
  if (action == Action::feature_not_supported) throw sycl::exception{sycl::errc::feature_not_supported};
  if (action == Action::invalid) throw sycl::exception{sycl::errc::invalid};
  if (action == Action::runtime) throw sycl::exception{sycl::errc::runtime};
  if (action == Action::unrelated_error) throw std::runtime_error("fixture allocator failure");
  return reinterpret_cast<T*>(token);
}

} // namespace fixture_allocator

namespace sycl {
template <typename T> T* malloc_shared(const std::size_t, const queue&) { return fixture_allocator::allocate<T>(); }
template <typename T> T* malloc_device(const std::size_t, const queue&) { return fixture_allocator::allocate<T>(); }
inline void free(void* const pointer, const queue&) noexcept { fixture_allocator::freed.push_back(pointer); }
} // namespace sycl

struct Result {};

struct Buffers {
  int proof_rows = 16, proof_cols = 16;
  int8_t *EAL = nullptr, *EBR = nullptr, *EBRt = nullptr, *Ap = nullptr, *Bp = nullptr;
  int32_t *EARp1 = nullptr, *EARp2 = nullptr, *EBLq1 = nullptr, *EBLq2 = nullptr;
  uint8_t *cA = nullptr, *cB = nullptr, *key = nullptr, *target = nullptr, *CVA = nullptr, *CVB = nullptr;
  uint32_t* transcript = nullptr;
  int transcript_rows = 0;
  Result* result = nullptr;
};

#include "pearlhash_allocation_policy.inc"
#include "pearlhash_native_allocation.inc"

static bool hip_layout_admitted(const Buffers& b, const int) {
#include "hip-layout-admission.inc"
}

using fixture_allocator::Action;

static void expect_optional_transcript(Action action) {
  fixture_allocator::action = action;
  fixture_allocator::calls = 0;
  auto& freed = fixture_allocator::freed;
  freed.clear();
  sycl::queue queue;
  Buffers b{};
  b.proof_rows = 4;
  b.proof_cols = 64;
  int8_t portable_a{}, portable_b{};
  b.Ap = &portable_a;
  b.Bp = &portable_b;
  const bool expected_success = action == Action::success;
  const bool expected_sycl_propagated = action == Action::invalid || action == Action::runtime;
  const bool expected_unrelated = action == Action::unrelated_error;
  bool sycl_propagated = false, unrelated = false;
  try {
    b.transcript = alloc_optional<uint32_t>(queue, 1);
  } catch (const sycl::exception& error) {
    sycl_propagated = true;
    TEST_REQUIRE(error.code() == (action == Action::invalid ? sycl::errc::invalid : sycl::errc::runtime));
  } catch (const std::runtime_error&) { unrelated = true; } catch (...) {
    require(false, "optional transcript allocation changed the propagated exception type");
  }
  TEST_REQUIRE(sycl_propagated == expected_sycl_propagated);
  require(unrelated == expected_unrelated, "optional transcript exception policy changed");
  require((b.transcript != nullptr) == expected_success, "optional transcript allocation result changed");
  require(b.Ap == &portable_a && b.Bp == &portable_b, "optional transcript allocation changed shared matrices");
  require(b.proof_rows == 4 && b.proof_cols == 64, "optional transcript allocation changed proof geometry");
  require(fixture_allocator::calls == 1, "optional transcript allocator call count changed");
  if (expected_success) { TEST_REQUIRE(b.transcript == reinterpret_cast<uint32_t*>(fixture_allocator::token)); }
  // This is the same owner cleanup used by the state object. It must free the shared matrices
  // exactly once whether the optional allocation declined, succeeded, or propagated a fault.
  free_allocations(queue, b);
  std::vector<void*> expected{&portable_a, &portable_b};
  if (expected_success) expected.push_back(fixture_allocator::token);
  require(std::is_permutation(expected.begin(), expected.end(), freed.begin(), freed.end()),
          expected_success ? "shared matrices/transcript were not freed exactly once"
                           : "failed optional allocation changed shared cleanup");
  TEST_REQUIRE(b.Ap == nullptr && b.Bp == nullptr && b.transcript == nullptr);
}

static void run() {
  constexpr uint64_t reserve = pearlhash_runtime_reserve_bytes;
  const pearlhash_profile_t shape = {131072, 131072, 2048, 128};
  PearlHashAllocationCounts portable{};
  require(pearlhash_allocation_counts(shape, portable), "ordinary shape was rejected");

  const uint64_t limit = portable.total_bytes + reserve, largest = portable.max_alloc;
  const auto admitted = [&](uint64_t global, uint64_t maximum) {
    return pearlhash_required_layout_admitted({1, global, maximum}, portable);
  };
  require(admitted(limit, largest), "exact required capacity was rejected");
  require(!admitted(limit - 1, largest), "oversize required layout was admitted");
  require(!admitted(limit, largest - 1), "per-allocation limit was ignored");

  // Unknown limits do not waive a different limit that the runtime did report.
  require(!admitted(0, largest - 1), "known per-allocation limit was ignored when global memory was unknown");
  require(!admitted(limit - 1, 0), "known global limit was ignored when max allocation was unknown");
  require(admitted(0, largest), "unknown global capacity stopped an otherwise admitted layout");
  require(admitted(limit, 0), "unknown per-allocation capacity stopped an otherwise admitted layout");
  require(admitted(0, 0), "both unknown capacity limits changed existing behavior");

  Buffers layout{};
  require(!hip_layout_admitted(layout, 1024), "HIP launch guard admitted a layout with no native matrices");
  int8_t native_a = 0, native_b = 0;
  uint32_t transcript = 0;
  layout.Ap = &native_a;
  layout.transcript = &transcript;
  layout.transcript_rows = 512;
  require(!hip_layout_admitted(layout, 1024), "HIP launch guard admitted a layout with no native B matrix");
  layout.Bp = &native_b;
  layout.Ap = nullptr;
  require(!hip_layout_admitted(layout, 1024), "HIP launch guard admitted a layout with no native A matrix");
  layout.Ap = &native_a;
  layout.transcript = nullptr;
  layout.transcript_rows = 0;
  require(hip_layout_admitted(layout, 1024), "HIP launch guard retained an unnecessary transcript requirement");

  for (auto action : {Action::null_result, Action::memory_allocation, Action::feature_not_supported, Action::success,
                      Action::invalid, Action::runtime, Action::unrelated_error})
    expect_optional_transcript(action);
}

int main() { return run_checked_test("PearlHash allocation admission and native fallback passed", run); }
