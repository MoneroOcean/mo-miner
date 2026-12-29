#include "../../sycl/pow-intensity.h"

#include "test-common.h"

namespace {

constexpr uint64_t kMiB = 1ULL << 20, kGiB = 1ULL << 30;

unsigned assertions = 0;

void expect_equal(const char* const label, const uint64_t actual, const uint64_t expected) {
  ++assertions;
  if (actual != expected) {
    std::fprintf(stderr, "%s: got %llu, expected %llu\n", label, static_cast<unsigned long long>(actual),
                 static_cast<unsigned long long>(expected));
    std::abort();
  }
}

void expect_true(const char* label, bool condition) { expect_equal(label, condition, true); }

void expect_scale(const char* label, const PowDeviceProfile& device, const PowIntensityScale& expected) {
  const auto actual = select_pow_intensity_scale(device, progpow_intensity_heuristic);
  expect_equal(label, actual.fallback_workgroup, expected.fallback_workgroup);
  expect_equal(label, actual.base_work_items, expected.base_work_items);
  expect_equal(label, actual.compute_unit_divisor, expected.compute_unit_divisor);
}

void check_profile(const char* const label, const pearlhash_profile_t& actual, const pearlhash_profile_t& expected) {
  expect_equal(label, actual.m, expected.m);
  expect_equal(label, actual.n, expected.n);
  expect_equal(label, actual.k, expected.k);
  expect_equal(label, actual.rank, expected.rank);
}

constexpr pearlhash_profile_t ordinary = {131072, 131072, 2048, 128};

PearlHashAllocationCounts required_counts(const char* label, const pearlhash_profile_t& shape) {
  PearlHashAllocationCounts counts{};
  expect_true(label, pearlhash_allocation_counts(shape, counts));
  return counts;
}

PowDeviceProfile exact_fit(unsigned units, const PearlHashAllocationCounts& counts) {
  return {units, counts.total_bytes + pearlhash_runtime_reserve_bytes, counts.max_alloc};
}

void test_pearlhash_capacity() {
  const pearlhash_profile_t wide = {131072, 524288, 8192, 128};
  const pearlhash_profile_t compact = {65536, 65536, 4096, 256};
  const uint64_t usable = 12 * kGiB - card_class_reserved;
  const PowDeviceProfile ampere{28, usable, 4 * kGiB};
  const pearlhash_profile_t paired = {65536, 262144, 16384, 128};
  const auto check_pair = [](const char* label, int sm, const PowDeviceProfile& device,
                             const pearlhash_profile_t& expected) {
    check_profile(label, pearlhash_sycl_pair_profile(sm, device), expected);
  };
  check_pair("RTX 3060 paired SYCL", 86, ampere, paired);
  check_pair("Different SM count", 86, {30, usable, 4 * kGiB}, {});
  check_pair("Smaller memory class", 86, {28, usable - 1, 4 * kGiB}, {});
  check_pair("Full 12 GiB", 86, {28, 12 * kGiB, 4 * kGiB}, paired);
  check_pair("Larger memory class", 86, {28, 12 * kGiB + 1, 4 * kGiB}, {});
  check_pair("Paired B cannot fit", 86, {28, usable, 4 * kGiB - 1}, {});
  check_pair("Blackwell retains compact", 120, ampere, {});
  const uint64_t ada = 8 * kGiB - card_class_reserved;
  check_pair("RTX 4060 Ti paired SYCL", 89, {34, ada, kGiB}, {16384, 65536, 16384, 128});
  check_pair("Other Ada GPU", 89, {32, ada, kGiB}, {});
  check_pair("16 GiB model", 89, {34, 16 * kGiB, 2 * kGiB}, {});
  check_pair("Below 8 GiB class", 89, {34, ada - 1, kGiB}, {});
  check_pair("Ada B cannot fit", 89, {34, ada, kGiB - 1}, {});
  const pearlhash_profile_t small_pascal = {8192, 8192, 8192, 128};
  const pearlhash_profile_t large_pascal = {16384, 16384, 8192, 128};
  check_profile("Pascal incomplete device clock", pearlhash_sm61_profile(28, 0), small_pascal);
  check_profile("GTX 1050 Ti", pearlhash_sm61_profile(6, 1480), small_pascal);
  check_profile("GTX 1060", pearlhash_sm61_profile(10, 1708), small_pascal);
  check_profile("P102", pearlhash_sm61_profile(25, 1683), large_pascal);
  check_profile("GTX 1080 Ti", pearlhash_sm61_profile(28, 1582), {4096, 57344, 8192, 128});
  check_profile("Pascal below 24000 SM-MHz", pearlhash_sm61_profile(28, 857), small_pascal);
  check_profile("Other large Pascal", pearlhash_sm61_profile(30, 1582), large_pascal);
  constexpr uint64_t reserve = 512 * kMiB;
  const auto wide_counts = required_counts("Pearl wide legal", wide);
  expect_equal("Pearl wide Bp spans full uint32 byte domain", wide_counts.n_k, 4 * kGiB);
  expect_equal("Pearl wide Ap", wide_counts.m_k, kGiB);
  expect_equal("Pearl wide EAL", wide_counts.m_rank, 16 * kMiB);
  expect_equal("Pearl wide EBR", wide_counts.n_rank, 64 * kMiB);
  expect_equal("Pearl wide CVA", wide_counts.cva_bytes, 64 * kMiB + 64);
  expect_equal("Pearl wide CVB", wide_counts.cvb_bytes, 256 * kMiB + 64);
  expect_equal("Pearl wide required maximum", wide_counts.max_alloc, 4 * kGiB);
  expect_equal("Pearl wide complete required budget", wide_counts.total_bytes, 5855382288ULL);
  const auto compact_counts = required_counts("Pearl compact legal", compact);
  expect_equal("Pearl compact required maximum", compact_counts.max_alloc, 256 * kMiB);
  expect_equal("Pearl compact complete required budget", compact_counts.total_bytes, 620825360ULL);
  auto ordinary_counts = required_counts("Pearl ordinary legal", ordinary);
  expect_equal("Pearl ordinary complete required budget", ordinary_counts.total_bytes, 620792592ULL);

  constexpr uint64_t transcript = 1 * kGiB;
  const uint64_t total = compact_counts.total_bytes + reserve + transcript;
  const auto transcript_fits = [&](uint64_t global_mem, uint64_t max_alloc) {
    return pearlhash_optional_allocation_fits({80, global_mem, max_alloc}, compact_counts, transcript);
  };
  expect_true("Pearl optional transcript exact capacity", transcript_fits(total, transcript));
  expect_true("Pearl optional transcript preserves reserve", !transcript_fits(total - 1, transcript));
  expect_true("Pearl optional transcript respects maximum allocation", !transcript_fits(total, transcript - 1));
  expect_true("Pearl compact two GiB skips one GiB transcript", !transcript_fits(2 * kGiB, 512 * kMiB));

  check_profile("Pearl adequate modern memory unchanged", pearlhash_capacity_profile({48, 16 * kGiB, 8 * kGiB}, wide),
                wide);
  const auto allocation = [&](uint64_t limit, const pearlhash_profile_t& expected) {
    check_profile("Pearl max-single boundary", pearlhash_capacity_profile({80, 32 * kGiB, limit}, wide), expected);
  };
  const auto global = [&](uint64_t limit, const pearlhash_profile_t& expected) {
    check_profile("Pearl total and reserve boundary", pearlhash_capacity_profile({80, limit, 4 * kGiB}, wide),
                  expected);
  };
  const auto boundary = [](auto check, uint64_t limit, pearlhash_profile_t below, pearlhash_profile_t at) {
    check(limit - 1, below);
    check(limit, at);
    check(limit + 1, at);
  };
  boundary(allocation, 4 * kGiB, compact, wide);
  allocation(2 * kGiB, compact);
  boundary(allocation, 256 * kMiB, {}, compact);
  boundary(global, wide_counts.total_bytes + reserve, compact, wide);
  boundary(global, compact_counts.total_bytes + reserve, {}, compact);
  global(reserve - 1, {});

  for (const auto& device :
       {PowDeviceProfile{80, 0, 4 * kGiB}, PowDeviceProfile{80, 32 * kGiB, 0}, PowDeviceProfile{80, 0, 0}}) {
    check_profile("Pearl unknown capacity preserves preferred", pearlhash_capacity_profile(device, wide), wide);
    expect_true("Pearl unknown capacity never claims fit", !pearlhash_required_memory_fits(device, wide));
  }
  check_profile("Pearl UINT64 capacity does not overflow reserve arithmetic",
                pearlhash_capacity_profile({80, UINT64_MAX, UINT64_MAX}, wide), wide);
  expect_true("Pearl last aligned signed-index shape legal",
              pearlhash_allocation_counts({262112, 131072, 8192, 128}, ordinary_counts));
  expect_true("Pearl signed2GiB A-side boundary rejected",
              !pearlhash_allocation_counts({262144, 131072, 8192, 128}, ordinary_counts));
  expect_equal("Pearl invalid counts clear stale state", ordinary_counts.total_bytes, 0);
  expect_true("Pearl overflowing dimensions rejected before multiplication",
              !pearlhash_allocation_counts({UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX}, ordinary_counts));
  expect_true("Pearl signed tile-index overflow rejected",
              !pearlhash_allocation_counts({131072, 4194304, 2048, 128}, ordinary_counts));
  expect_true("Pearl zero shape rejected", !pearlhash_allocation_counts({}, ordinary_counts));
}

// Both native profile ladders must step down at either memory boundary. The NVIDIA allocation tests use a
// roomy card to isolate the single-allocation limit, AMD uses the exact global fit.
template <typename Select>
void expect_fallback(Select select, PowDeviceProfile fit, pearlhash_profile_t preferred, pearlhash_profile_t fallback,
                     uint64_t allocation_test_memory) {
  check_profile("Pearl native exact fit", select(fit, true), preferred);
  const PowDeviceProfile short_total{fit.compute_units, fit.global_mem - 1, fit.max_alloc};
  const PowDeviceProfile short_alloc{fit.compute_units, allocation_test_memory, fit.max_alloc - 1};
  check_profile("Pearl native global boundary", select(short_total, true), fallback);
  check_profile("Pearl native allocation boundary", select(short_alloc, true), fallback);
}

void test_pearlhash_amd_native_profile() {
  // m is whole 208-row lane-proof groups of the native HIP kernel.
  const pearlhash_profile_t candidate = {262080, 262144, 2048, 128};
  const pearlhash_profile_t native = {524160, 524288, 2048, 128};
  expect_true("Pearl AMD native rows are whole lane-proof groups", candidate.m % 208 == 0 && native.m % 208 == 0);
  for (auto shape : {native, candidate}) {
    expect_true("Pearl AMD shape legal",
                mom::job_boundary::valid_pearlhash_shape(shape.m, shape.n, shape.k, shape.rank));
    const auto fit = exact_fit(80, required_counts("Pearl AMD allocation counts", shape));
    expect_fallback(pearlhash_amd_native_profile_for, fit, shape, shape.m == native.m ? candidate : ordinary,
                    fit.global_mem);
  }
  check_profile("Pearl AMD unadmitted route fallback",
                pearlhash_amd_native_profile_for({80, 16 * kGiB, 8 * kGiB}, false), ordinary);
  check_profile("Pearl AMD unknown capacity fallback", pearlhash_amd_native_profile_for({80, 0, 0}, true), ordinary);
}

void test_pearlhash_intel_capability_profile() {
  const pearlhash_profile_t wide = {131072, 131072, 4096, 128};
  const pearlhash_profile_t b580 = {65536, 524288, 4096, 128}, b580_small_allocations = {262144, 131072, 4096, 128};
  const uint64_t eight_gib = 8 * kGiB;
  const PowDeviceProfile roomy = {0, eight_gib, UINT64_MAX};

  const auto check_device = [](const char* label, const PowDeviceProfile& device, pearlhash_profile_t expected,
                               unsigned width = 16, bool level_zero = true, bool discrete = true, unsigned units = 0) {
    check_profile(label, pearlhash_intel_capability_profile(device, width, level_zero, discrete, units), expected);
  };
  check_device("Pearl Intel width16 Level Zero profile", roomy, wide);
  check_device("Pearl Intel width16 larger memory profile", {0, 12 * kGiB, UINT64_MAX}, wide);
  const auto check_eus = [&](const char* label, unsigned width, unsigned units, const pearlhash_profile_t& expected) {
    check_device(label, roomy, expected, width, true, true, units);
  };
  check_eus("Pearl Linux Intel width16 160-EU profile", 16, 160, b580);
  for (const unsigned units : {159u, 161u}) check_eus("Pearl Linux Intel width16 other EU counts", 16, units, wide);
  check_eus("Pearl Linux Intel width8 160-EU profile", 8, 160, ordinary);
  for (const unsigned width : {0u, 8u, 32u})
    check_device("Pearl Intel unsupported width fallback", roomy, ordinary, width);
  check_device("Pearl Intel width16 low memory fallback", {0, eight_gib - 1, UINT64_MAX}, ordinary);
  check_device("Pearl Intel width16 non-Level-Zero fallback", roomy, ordinary, 16, false, true);
  check_device("Pearl integrated width16 fallback", roomy, ordinary, 16, true, false);
  const pearlhash_profile_t largest_narrow = {524288, 131072, 2048, 128};
  check_eus("Pearl Intel narrow larger device", 8, 512, largest_narrow);
  check_eus("Pearl Intel narrow intermediate device", 8, 511, {262144, 131072, 2048, 128});
  check_eus("Pearl Intel narrow smaller device", 8, 255, ordinary);
  check_device("Pearl Intel narrow low memory fallback", {0, eight_gib - 1, UINT64_MAX}, ordinary, 8, true, true, 512);
  check_eus("Pearl Intel narrow row count capped", 8, std::numeric_limits<unsigned>::max(), largest_narrow);
  check_eus("Pearl Intel wide profile does not inherit narrow scaling", 16, 512, wide);

  const auto b580_counts = required_counts("Pearl B580 profile allocation counts", b580);
  const auto small_counts = required_counts("Pearl B580 smaller-allocation profile counts", b580_small_allocations);
  const auto wide_counts = required_counts("Pearl previous Intel width16 allocation counts", wide);
  const auto select_b580 = [](const PowDeviceProfile& device) {
    return pearlhash_intel_capability_profile(device, 16, true, true, 160);
  };
  check_profile("Pearl Linux B580 exact allocation fit", select_b580({160, eight_gib, b580_counts.max_alloc}), b580);
  // The tall shape's B is one 2-GiB allocation: a device that cannot make it keeps the 262144-row shape.
  check_profile("Pearl Linux B580 tall-shape max-allocation fallback",
                select_b580({160, eight_gib, b580_counts.max_alloc - 1}), b580_small_allocations);
  check_profile("Pearl Linux B580 max-allocation fallback", select_b580({160, eight_gib, small_counts.max_alloc - 1}),
                wide);
  const PowDeviceProfile previous_fails = {160, eight_gib, wide_counts.max_alloc - 1};
  const auto fallback = select_b580(previous_fails);
  check_profile("Pearl Linux B580 previous profile allocation fallback", fallback, wide);
  expect_true("Pearl Linux B580 outer admission still rejects previous profile",
              !pearlhash_required_memory_fits(previous_fails, fallback));
}

// Exercise the real policy across hardware sizes and exact allocation limits;
// no SDK or GPU is required to catch signed overflow or lost fallback paths.
void test_pearlhash_nvidia_compact_profile() {
  constexpr pearlhash_profile_t fast = {27648, 32768, 65536, 128};
  constexpr pearlhash_profile_t large = {32256, 15360, 65536, 128};
  constexpr pearlhash_profile_t small = {16128, 15360, 65536, 128};
  const PowDeviceProfile roomy = {36, 16 * kGiB, 8 * kGiB};
  check_profile("Pearl native larger preferred", pearlhash_nvidia_compact_profile_for(roomy, true), fast);
  for (unsigned units = 1; units <= 512; ++units) {
    const PowDeviceProfile d = {units, 16 * kGiB, 8 * kGiB};
    const auto p = pearlhash_nvidia_compact_profile_for(d, true);
    const uint64_t quantum = uint64_t(192) * units / std::gcd(units, 60u);
    const uint64_t minimum = (16000 + quantum - 1) / quantum * quantum;
    const uint64_t bound = uint64_t(INT32_MAX) / 65536;
    if (minimum > bound) {
      expect_equal("Pearl impossible complete wave", p.m, 0);
    } else {
      check_profile("Pearl measured or largest complete wave", p,
                    units == 36 ? fast : pearlhash_profile_t{unsigned(bound / quantum * quantum), 15360, 65536, 128});
      expect_equal("Pearl complete native CTA rows", p.m % 192, 0);
      expect_equal("Pearl complete native CTA columns", p.n % 256, 0);
      expect_equal("Pearl no partial SM wave", (uint64_t(p.m) / 192 * (p.n / 256)) % units, 0);
      expect_true("Pearl signed M*K", uint64_t(p.m) * p.k <= uint64_t(INT32_MAX));
      expect_true("Pearl disjoint raw streams", (uint64_t(p.m) + p.n) * p.k <= (uint64_t(1) << 32));
      expect_true("Pearl whole allocation admission", pearlhash_required_memory_fits(d, p));
    }
    expect_equal("Pearl no native admission", pearlhash_nvidia_compact_profile_for(d, false).m, 0);
  }
  for (unsigned units : {0u, 65535u, 26843546u, std::numeric_limits<unsigned>::max()})
    expect_equal("Pearl unknown/extreme CU decline",
                 pearlhash_nvidia_compact_profile_for({units, 16 * kGiB, 8 * kGiB}, true).m, 0);
  const auto fast_counts = required_counts("Pearl fast required counts", fast);
  expect_equal("Pearl fast memory budget", fast_counts.total_bytes, 4219865872ULL);
  expect_equal("Pearl fast largest allocation", fast_counts.max_alloc, 2 * kGiB);
  expect_fallback(pearlhash_nvidia_compact_profile_for, exact_fit(36, fast_counts), fast, large, roomy.global_mem);
  const auto large_fit = exact_fit(36, required_counts("Pearl larger required counts", large));
  expect_fallback(pearlhash_nvidia_compact_profile_for, large_fit, large, small, roomy.global_mem);
  const auto small_fit = exact_fit(36, required_counts("Pearl smaller required counts", small));
  check_profile("Pearl smaller exact memory", pearlhash_nvidia_compact_profile_for(small_fit, true), small);
  for (const auto d : {PowDeviceProfile{36, small_fit.global_mem - 1, small_fit.max_alloc},
                       {36, 16 * kGiB, small_fit.max_alloc - 1},
                       {36, 0, 8 * kGiB},
                       {36, 16 * kGiB, 0},
                       {36, pearlhash_runtime_reserve_bytes - 1, 8 * kGiB}})
    expect_equal("Pearl insufficient/unknown capacity", pearlhash_nvidia_compact_profile_for(d, true).m, 0);
}

void test_batch_times() {
  const auto check_ms = [](const char* label, unsigned batch, std::initializer_list<double> rates, double lower,
                           double upper) {
    for (double mhs : rates) {
      const double ms = batch / (mhs * 1e3);
      expect_true(label, ms >= lower);
      expect_true(label, ms <= upper);
    }
  };
  // B580 and A770 under about one WalaHash template per second.
  check_ms("WalaHash Level Zero batch", walahash_level_zero_batch, {630.0, 748.0}, 15, 30);
  // Octopus on Intel: two walk passes at 20.35 MH/s (A770) last 206 ms against 0.94 heights/s.
  const unsigned octopus = octopus_intel_walk_passes * octopus_intel_walk_pass;
  expect_equal("Octopus Intel walk batch", octopus, 1u << 22);
  expect_true("Octopus Intel batch at most 0.21 s", octopus / (20.35 * 1e3) <= 210);
  // B580, RTX 5060 Ti, A770 and V100 stay under 1% of MoneroOcean's 19.3 s between ETC jobs.
  check_ms("Etchash batch", etchash_batch_limit, {27.56, 51.99, 29.67, 93.0}, 40, 200);
}

} // namespace

int main() {
  const PowDeviceProfile wide_12_gib = {512, 12 * kGiB, 4 * kGiB};
  expect_scale("wide selection", wide_12_gib, progpow_intensity_heuristic.wide);
  expect_scale("compact selection", {32, 4 * kGiB, kGiB}, progpow_intensity_heuristic.compact);
  expect_scale("balanced selection", {64, 6 * kGiB, kGiB}, progpow_intensity_heuristic.balanced);

  // Synthetic high-EU profiles exercise the shared ProgPoW cap without naming a device.
  for (unsigned gib : {8, 12, 16}) {
    const PowDeviceProfile device{512, gib * kGiB, 4 * kGiB};
    expect_equal("wide memory cap", pow_intensity(device, progpow_intensity_heuristic, 256),
                 progpow_intensity_heuristic.max_work_items_per_gib * gib * kMiB);
  }

  PowIntensityHeuristic uncapped_progpow = progpow_intensity_heuristic;
  uncapped_progpow.max_work_items_per_gib = 0;
  expect_equal("cap zero", pow_intensity(wide_12_gib, uncapped_progpow, 256), 119304448u);
  expect_equal("explicit cap 4", pow_intensity(wide_12_gib, uncapped_progpow, 256, 4), 4 * 12 * kMiB);
  expect_equal("explicit cap 9", pow_intensity(wide_12_gib, uncapped_progpow, 256, 9), 9 * 12 * kMiB);

  const PowDeviceProfile b580_like = {160, 12 * kGiB, 4 * kGiB};
  expect_equal("B580-like profile remains below cap", pow_intensity(b580_like, progpow_intensity_heuristic, 256),
               37282560u);

  const auto uniform = [](PowIntensityScale scale) { return PowIntensityHeuristic{scale, scale, scale}; };
  const PowDeviceProfile arithmetic_profile = {5, 8 * kGiB, 1 * kGiB};
  const unsigned aligned = pow_intensity(arithmetic_profile, uniform({64, 3001, 3}), 64);
  expect_equal("minimum and alignment", aligned, 320064u);
  expect_true("alignment", aligned % 64 == 0);

  const PowDeviceProfile minimum_profile = {1, 1 * kGiB, 1 * kGiB};
  expect_equal("minimum intensity", pow_intensity(minimum_profile, uniform({256, 1, 1}), 256), 256u * 4096u);

  const PowDeviceProfile large_valid_profile = {std::numeric_limits<unsigned>::max(), 8 * kGiB, 4 * kGiB};
  expect_equal("UINT32 clamp", pow_intensity(large_valid_profile, uniform({1, 2, 1}), 1),
               std::numeric_limits<unsigned>::max());

  const PowDeviceProfile sub_gib_profile = {512, 512 * kMiB, 4 * kGiB};
  expect_equal("cap minimum one GiB", pow_intensity(sub_gib_profile, progpow_intensity_heuristic, 256), 4 * kMiB);

  test_batch_times();

  const unsigned before_pearl = assertions;
  for (auto check : {test_pearlhash_intel_capability_profile, test_pearlhash_capacity,
                     test_pearlhash_amd_native_profile, test_pearlhash_nvidia_compact_profile})
    check();
  std::printf("Pearl capacity host test passed (%u assertions)\n", assertions - before_pearl);
  std::printf("Pow intensity host test passed (%u assertions total)\n", assertions);
}
