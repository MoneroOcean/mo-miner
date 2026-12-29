#include "selection-fixture.h"
#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)

namespace fixture_clock {
static double seconds;
struct steady_clock {
  static std::chrono::duration<double> now() { return std::chrono::duration<double>(seconds); }
};
using std::chrono::duration;
} // namespace fixture_clock
// These layout types are tags for the extracted dispatcher. Their values are the recorded routes.
using ProductionArena = std::integral_constant<int, 0>;
using RetryArena = std::integral_constant<int, 1>;
using HybridArena = std::integral_constant<int, 2>;
using TiledHybridArena = std::integral_constant<int, 3>;
struct Spec {
  static constexpr unsigned header_length = 1;
};
struct Solution {
  std::array<unsigned char, 2> encoded;
};
struct BucketArenaOverflow : std::runtime_error {
  BucketArenaOverflow() : std::runtime_error("bucket overflow") {}
};
template <typename Arena = ProductionArena> struct Session {
  Queue queue_;
  bool level_zero_ = false, tiled_ = false;
  int cuda_arena_ = -1;
  std::vector<int> calls;
  double elapsed[4]{1, .9, 1, 1};
  int fault_call = -1, second_fault_call = -1, fault_kind = 0, proof_call = -1;
  int overflows = 0; // the first calls overflow their bucket arena
  bool count_mismatch = false, empty_proofs = false;
  template <typename Layout, bool CacheInput>
  std::vector<Solution> run_layout(const std::uint8_t (&)[Spec::header_length]) {
    static_assert(!CacheInput, "fixture exercises the CUDA uncached path");
    constexpr int layout = Layout::value;
    calls.push_back(layout);
    fixture_clock::seconds += elapsed[layout];
    const int call = static_cast<int>(calls.size());
    if (call <= overflows) throw BucketArenaOverflow();
    if (call == fault_call || call == second_fault_call) {
      if (fault_kind == 0) throw BucketArenaOverflow();
      throw std::runtime_error(fault_kind == 1 ? "GPU runtime fault" : "root capacity fault");
    }
    if (empty_proofs) return {};
    const bool mismatch = call == proof_call;
    return proof_pair<Solution>(false, mismatch, mismatch && count_mismatch);
  }
#include "run_with_cache.inc"
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
#include "select_cuda_arena.inc"
#endif
};

static const std::uint8_t header[1]{};
static constexpr const char* overrides[] = {"MOM_EQUIHASH192_7_PROFILE", "MOM_EQUIHASH192_7_RETRY_ARENA",
                                            "MOM_EQUIHASH192_7_HYBRID_ARENA"};
static void clear_environment() {
  for (auto name : overrides) unsetenv(name);
}
static void expect_calls(const Session<>& session, std::initializer_list<int> expected) {
  require(session.calls == std::vector<int>(expected), "layout dispatch order");
}
[[maybe_unused]] static void expect_error(Session<>& session, const char* expected) {
  expect_runtime_error([&] { session.run_with_cache<false>(header); }, expected);
}

static void run_checks() {
  clear_environment();
  Session<> plain;
  plain.run_with_cache<false>(header);
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
  expect_calls(plain, {0, 1, 0, 1, 1, 0});
  require(plain.cuda_arena_ == 1, "material gain selects retry");
  plain.run_with_cache<false>(header);
  expect_calls(plain, {0, 1, 0, 1, 1, 0, 1});
  Session<> empty;
  empty.empty_proofs = true;
  require(empty.run_with_cache<false>(header).empty(), "empty proof set was changed");
  expect_calls(empty, {0, 1, 0, 1, 1, 0});
  require(empty.cuda_arena_ == 1, "empty proof set prevented calibration");
  for (double timing : {1.0, .99}) {
    Session<> noise;
    noise.elapsed[1] = timing;
    noise.run_with_cache<false>(header);
    require(noise.cuda_arena_ == 0, "noise must retain production");
    noise.run_with_cache<false>(header);
    expect_calls(noise, {0, 1, 0, 1, 1, 0, 0});
  }
  for (int step = 2; step <= 6; ++step)
    for (bool count : {false, true}) {
      Session<> mismatch;
      mismatch.proof_call = step;
      mismatch.count_mismatch = count;
      expect_error(mismatch, "Equihash(192,7) CUDA arena proof mismatch");
      require(mismatch.cuda_arena_ == -1, "failed proof comparison cached a choice");
      TEST_REQUIRE(mismatch.calls.size() == static_cast<unsigned>(step));
    }
  for (int step = 1; step <= 6; ++step) {
    Session<> overflow;
    overflow.fault_call = step;
    overflow.run_with_cache<false>(header);
    require(overflow.calls.size() == static_cast<unsigned>(step + 1), "overflow continued calibration");
    require(overflow.calls.back() == 1 - overflow.calls[step - 1], "calibration fallback arena");
    require(overflow.cuda_arena_ == overflow.calls.back(), "fallback choice not cached");
    overflow.run_with_cache<false>(header);
    require(overflow.calls.back() == overflow.cuda_arena_, "fallback choice not reused");
  }
  // -1 is a fresh calibration, 0/1 exercise both cached choices.
  for (int choice : {-1, 0, 1}) {
    const int first = choice < 0 ? 0 : choice;
    for (bool exhausted : {true, false}) {
      if (choice < 0 && !exhausted) continue; // covered for every calibration step above
      Session<> retry;
      retry.cuda_arena_ = choice;
      retry.fault_call = 1;
      if (exhausted) {
        retry.second_fault_call = 2;
        expect_error(retry, "bucket overflow");
        require(retry.cuda_arena_ == choice, "overflow changed the cached choice");
      } else retry.run_with_cache<false>(header);
      expect_calls(retry, {first, 1 - first});
    }
    for (int kind : {1, 2}) {
      Session<> fault;
      fault.cuda_arena_ = choice;
      fault.fault_call = choice < 0 ? 2 : 1;
      fault.fault_kind = kind;
      expect_error(fault, kind == 1 ? "GPU runtime fault" : "root capacity fault");
      require(fault.calls.size() == static_cast<unsigned>(fault.fault_call) && fault.cuda_arena_ == choice,
              "non-bucket fault retried or changed cached choice");
    }
  }
#else
  expect_calls(plain, {0});
#endif
  const auto non_cuda = [] {
    Session<> off;
    off.queue_.device.cuda = false;
    off.run_with_cache<false>(header);
    expect_calls(off, {0});
  };
  non_cuda();
  for (int expected : {0, 1, 2}) {
    const auto name = overrides[expected];
    setenv(name, "0", 1);
    non_cuda();
    setenv(name, "1", 1);
    Session<> diagnostic;
    diagnostic.run_with_cache<false>(header);
    expect_calls(diagnostic, {expected});
    require(diagnostic.cuda_arena_ == -1, "diagnostic changed automatic choice");
    clear_environment();
  }
  setenv("MOM_EQUIHASH192_7_HYBRID_ARENA", "1", 1);
  setenv("MOM_EQUIHASH192_7_RETRY_ARENA", "1", 1);
  Session<> priority;
  priority.run_with_cache<false>(header);
  expect_calls(priority, {2});
  clear_environment();
  // Level Zero steps down one layout per bucket overflow: Hybrid (Battlemage's tiled one, where compiled), Retry, full.
  for (bool tiled : {false, true}) {
    std::vector<int> chain{2, 1, 0};
#ifdef MOM_EQUIHASH192_7_TILED_ARENA
    if (tiled) chain[0] = 3;
#endif
    for (std::size_t overflows = 0; overflows <= chain.size(); ++overflows) {
      Session<> level_zero;
      level_zero.queue_.device.cuda = false;
      level_zero.level_zero_ = true;
      level_zero.tiled_ = tiled;
      level_zero.overflows = static_cast<int>(overflows);
      if (overflows == chain.size()) {
        expect_error(level_zero, "bucket overflow");
        require(level_zero.calls == chain, "exhausted Level Zero chain");
      } else {
        level_zero.run_with_cache<false>(header);
        TEST_REQUIRE(level_zero.calls == std::vector<int>(chain.begin(), chain.begin() + overflows + 1));
      }
    }
  }
  Session<RetryArena> retry_session;
  retry_session.run_with_cache<false>(header);
  require(retry_session.calls == std::vector<int>{1}, "non-production session calibrated");
}

int main() { return run_checked_test("PASS actual-source Equihash 192,7 arena selection", run_checks, "FAIL: "); }
