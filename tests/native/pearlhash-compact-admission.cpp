// Source-derived host admission fixture: no SYCL SDK, compiler runtime or GPU.
#include "test-check.h"
#include "claim.h"
#include "job-boundary.h"
using test::require;

using namespace mom_pearlhash; // ProofAxis and the canonical opening axes

struct CompactProfile {
  static constexpr int k = 65536, rank = 128, rows = 24, cols = 8;
  static constexpr ProofAxis row_axis = kCompactRows, col_axis = kCompactCols;
#include "shape.inc"
};
struct Buffers {
  // Deliberately stale geometry. Every selection must replace it.
  ProofAxis proof_rows = ProofAxis::make(1, 10), proof_cols = ProofAxis::make(1, 16);
};
struct Native {
  bool admitted = false, compact = false, fault = false;
  bool ensure(int&, const Buffers&, int, int, int, int) {
    if (fault) throw std::runtime_error("submitted mock failure");
    return admitted;
  }
};
struct State {
  Native hip, cuda;
};
struct Result {
  ProofAxis row_axis, col_axis;
  int rows, cols;
  bool compact, pair;
};
static Result choose(State& st, Buffers& b, bool hip_jit, bool cuda_jit, int k = 65536, int rank = 128,
                     bool sycl_pair = false) {
  constexpr std::string_view backend = "auto";
  constexpr bool native_requested = backend == "auto";
  int q = 0, m = 16320, n = 15360;
#include "admission.inc"
  return {b.proof_rows, b.proof_cols, int(b.proof_rows.count()), int(b.proof_cols.count()), compact_mode, pair_dist8};
}
static void check_target(const Result& r, uint32_t expected) {
  uint32_t factor = 0;
  require(mom_pearlhash::pearlhash_adjustment_factor(r.rows, r.cols, 65536, 128, &factor) && factor == expected,
          "wrong effective factor");
  std::array<uint8_t, 32> base{}, out{};
  base[31] = 1;
  require(mom_pearlhash::pearlhash_search_target_le(nullptr, base.data(), r.rows, r.cols, 65536, 128, out.data()),
          "target rejected");
  for (unsigned i = 0; i < 32; ++i)
    require(out[i] == (i < 4 ? uint8_t(expected >> (8 * i)) : 0), "wrong effective target");
}

int main() {
  return run_checked_main([] {
    // The same legal shape must work without a private environment prerequisite.
    unsetenv("MOM_PRIVATE_COMPACT");
    require(CompactProfile::supports(16320, 15360, 65536, 128), "private flag still required");
    setenv("MOM_PRIVATE_COMPACT", "0", 1);
    require(CompactProfile::supports(16320, 15360, 65536, 128), "private flag changes admission");
    const int unsupported[][4] = {{16321, 15360, 65536, 128},
                                  {16320, 15361, 65536, 128},
                                  {16320, 15360, 8192, 128},
                                  {16320, 15360, 65536, 256},
                                  {0, 15360, 65536, 128}};
    for (const auto& [m, n, k, rank] : unsupported)
      require(!CompactProfile::supports(m, n, k, rank), "unsupported shape admitted");
    unsigned cases = 0;
    for (bool hip_jit : {false, true})
      for (bool cuda_jit : {false, true})
        for (bool hip_ok : {false, true})
          for (bool cuda_ok : {false, true})
            for (bool cuda_compact : {false, true}) {
              State st{{hip_ok}, {cuda_ok, cuda_compact}};
              Buffers b;
              const auto r = choose(st, b, hip_jit, cuda_jit);
              const bool compact = (!hip_jit || !hip_ok) && cuda_jit && cuda_ok && cuda_compact;
              require(r.compact == compact, "wrong compact admission");
              const auto rows = compact ? kCompactRows : hip_jit ? kAmdLaneRows : kSquareAxis;
              const auto cols = compact ? kCompactCols : hip_jit ? kAmdLaneCols : kSquareAxis;
              require(r.row_axis == rows && r.col_axis == cols, "fallback leaked compact geometry");
              require(r.pair == compact, "pair mode changed");
              check_target(r, uint32_t(r.rows * r.cols * 65536));
              ++cases;
            }
    State legacy{{}, {true}};
    Buffers b;
    const auto r = choose(legacy, b, false, true, 8192, 128);
    require(!r.compact && r.pair && r.row_axis == kPairDist8Axis && r.col_axis == kPairDist8Axis,
            "legacy pair changed");
    const auto pair = choose(legacy, b, false, false, 16384, 128, true);
    require(!pair.compact && pair.pair && pair.row_axis == kPairDist8Axis && pair.col_axis == kPairDist8Axis,
            "SYCL pair axes changed");
    State broken{{}, {true, true, true}};
    require(test::throws<std::runtime_error>([&] { choose(broken, b, false, true); }), "submitted fault was swallowed");
    std::printf("COMPACT_ADMISSION_PASS cases=%u stale_geometry_reset=1 actual_factor_target=1 GPU_calls=0\n", cases);
  }, "COMPACT_ADMISSION_FAIL ");
}
