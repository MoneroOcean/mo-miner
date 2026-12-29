namespace {

#if defined(MOM_SYCL_HAS_HIP)
constexpr unsigned NativeGroups = 4096, NativeParallel = 1;
#elif defined(OCTOPUS_ESIMD)
constexpr unsigned NativeGroups = 65536, NativeParallel = 2;
#else
// A larger batch exposes enough independent GEMM tiles without adding split-K reduction state. This is the buffer
// and plane-stride size; NVIDIA launches native_groups() of them at a time.
constexpr unsigned NativeGroups = 1024;
#endif
constexpr unsigned NativeM = NativeGroups, NativeN = 1024, NativeK = 1024;
using NativeProduct = int32_t;
#if defined(OCTOPUS_ESIMD) || (defined(MOM_SYCL_HAS_HIP) && defined(_WIN32))
// B580 retains its three-slot throughput with two slots while using one-third less scratch. Windows HIP keeps two
// slots: RX 9060 XT 34.0 MH/s with the tiled WMMA operands.
constexpr unsigned NativeSlots = 2;
#elif defined(MOM_SYCL_HAS_HIP)
// Linux HIP with the tiled WMMA operands: two slots settle at either 31.8 or 34.1 MH/s on the RX 9060 XT, run to
// run and sometimes within a run, with the same code objects; three slots hold 33.0-33.1.
constexpr unsigned NativeSlots = 3;
#else
// RTX 5060 Ti: 45.60 MH/s with three slots, 44.15 with two and 44.82 with four.
constexpr unsigned NativeSlots = 3;
#endif
constexpr unsigned NativeSubgroup = 32, NativeWorkgroup = 128, NativeFinishSubgroup = NativeSubgroup;
#if defined(OCTOPUS_ESIMD)
static_assert(NativeGroups * NativeSubgroup == octopus_intel_walk_pass, "the default batch counts these passes");
#endif
constexpr unsigned NativeFinishPolynomial = POLYNOMIAL_SIZE * NativeFinishSubgroup / NativeSubgroup;
constexpr unsigned NativeFinishSubgroups = NativeWorkgroup / NativeFinishSubgroup;
#if defined(MOM_SYCL_HAS_HIP) || defined(OCTOPUS_ESIMD)
constexpr unsigned NativeTile = 64, NativeBlock = 128;
#else
constexpr unsigned NativeTile = 32, NativeBlock = 64;
#endif
#if defined(OCTOPUS_ESIMD)
namespace octopus_esimd = sycl::ext::intel::esimd;
#endif

class OctopusSyclNativeMakeA;
class OctopusSyclNativeMakeB;
class OctopusSyclNativeMakeBToom;
class OctopusSyclNativeGemm;
#if defined(OCTOPUS_ESIMD)
template <unsigned Width> class OctopusSyclNativeGemmIntel;
#endif
class OctopusSyclNativeFinish;
class OctopusSyclNativeFinishCoalesced;
class OctopusSyclNativeFinishPair;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(OCTOPUS_ESIMD)
class OctopusSyclNativeGemmDp4a;
#endif

constexpr unsigned NativeToomProducts = 5;
#if defined(MOM_SYCL_HAS_HIP)
constexpr unsigned NativeProducts = 6;
#else
constexpr unsigned NativeProducts = NativeToomProducts;
#endif

// Five Toom-3 planes: a field value v is written as radix-128 digits (a, b, c) with a + 128 b + 128^2 c == v
// (mod MOD) and stored as their evaluations at 0, infinity, 1, -1 and 2: (a, c, a+b+c, a-b+c, a+2b+4c). The dot of
// two vectors' planes at one point is their digit polynomials' product evaluated there, so the five dots interpolate
// that product, whose value at 128 is the field dot product. The planes span [-64, 63], [-94, 94], [-127, 126],
// [-128, 127] and [-126, 126] (exhaustive check over every residue), so every product is at most 2^14 and every
// 1024-term sum at most 2^24 in magnitude, as with the six radix-128 Karatsuba planes this replaces, with one GEMM
// plane fewer: B580 42.47 -> 44.13 MH/s (GEMM 126.6 -> 104.3 ms, make_a 42.0 -> 34.3 ms per 16 batches), RTX 5060 Ti
// 50.21 -> 50.63 MH/s.
// From the centered value: a balanced low digit, b in [l, l + 127] with l = floor((a - 126) / 2), and one correction
// by +-MOD = +-(1 + 63 * 128^2) on a and c when a + 2b + 4c leaves [-126, 126].
template <bool Toom = NativeProducts == NativeToomProducts>
inline void native_split_field(const uint32_t value, int8_t* out) {
  if constexpr (Toom) {
    const int z = static_cast<int>(value) - (value > MOD / 2 ? static_cast<int>(MOD) : 0);
    int a = ((z + 64) & 127) - 64;
    const int q = (z - a) >> 7, low = (a - 126) >> 1;
    const int b = low + ((q - low) & 127);
    int c = (q - b) >> 7;
    const int two = a + 2 * b + 4 * c;
    const int k = (two < -126) - (two > 126);
    a += k;
    c += 63 * k;
    out[0] = static_cast<int8_t>(a);
    out[1] = static_cast<int8_t>(c);
    out[2] = static_cast<int8_t>(a + b + c);
    out[3] = static_cast<int8_t>(a - b + c);
    out[4] = static_cast<int8_t>(a + 2 * b + 4 * c);
  } else {
    int8_t limb[3];
    uint32_t remaining = value;
#pragma unroll
    for (unsigned i = 0; i < 3; ++i) {
      int digit = static_cast<int>(remaining & 127U);
      if (digit >= 64) digit -= 128;
      limb[i] = static_cast<int8_t>(digit);
      remaining = static_cast<uint32_t>((static_cast<int>(remaining) - digit) / 128);
    }
    out[0] = limb[0];
    out[1] = limb[1];
    out[2] = limb[2];
    out[3] = static_cast<int8_t>(limb[0] + limb[1]);
    out[4] = static_cast<int8_t>(limb[0] + limb[2]);
    out[5] = static_cast<int8_t>(limb[1] + limb[2]);
  }
}

#if defined(MOM_SYCL_HAS_HIP)
// Return the radix weight used to reconstruct one signed-int8 product plane.
inline int64_t native_weight(const unsigned product) {
  constexpr int64_t b = 128, b2 = b * b, b3 = b2 * b, b4 = b2 * b2;
  switch (product) {
  case 0: return 1 - b - b2;
  case 1: return -b + b2 - b3;
  case 2: return -b2 - b3 + b4;
  case 3: return b;
  case 4: return b2;
  default: return b3;
  }
}
#else
// Return the weight that folds one plane's dot product into the field value. Toom-3 interpolation of the product at
// 128 has denominators 2 and 6, so the weights are kept reduced modulo MOD and centred (|w| < 2^19): the weighted sum
// of the five dots equals the field dot product only modulo MOD and can be negative (hence NativeToomBias on Intel).
constexpr int64_t native_weight(const unsigned product) {
  constexpr int64_t weights[NativeProducts] = {-64, -16384, -8063, -341376, 349504};
  return weights[product];
}
#endif

#if defined(OCTOPUS_ESIMD)
constexpr unsigned NativeModBits = 20, NativeModFoldShift = 14;
constexpr uint64_t NativeModMask = (uint64_t{1} << NativeModBits) - 1;
constexpr uint64_t NativeModFoldFactor = (uint64_t{1} << NativeModFoldShift) - 1;
static_assert(MOD == (uint64_t{1} << NativeModBits) - NativeModFoldFactor);
// The ESIMD GEMM folds the five signed Toom weights: its totals start at this multiple of MOD so they stay positive.
// Each dot is at most 2^24 in magnitude.
static_assert(NativeProducts == 5, "the bias below covers the five Toom-3 planes");
constexpr int64_t native_max_weight() {
  int64_t largest = 0;
  for (unsigned product = 0; product < NativeProducts; ++product) {
    const int64_t weight = native_weight(product) < 0 ? -native_weight(product) : native_weight(product);
    largest = weight > largest ? weight : largest;
  }
  return largest;
}
constexpr int64_t NativeToomBias = static_cast<int64_t>(MOD) << 26;
static_assert(int64_t{NativeProducts} * (int64_t{1} << 24) * native_max_weight() < NativeToomBias);
constexpr uint64_t NativeMaxTotal = 2 * static_cast<uint64_t>(NativeToomBias);
static_assert(NativeMaxTotal < (uint64_t{1} << 50));

// Upper bound of a value <= max after one 2^NativeModBits fold of the field reduction; chaining it
// proves how many folds bring a GEMM accumulator below the modulus range.
constexpr uint64_t native_max_after_fold(const uint64_t max) {
  const uint64_t quotient = max >> NativeModBits;
  const uint64_t remainder = max & NativeModMask;
  const uint64_t last_full = quotient == 0 ? remainder : (quotient - 1) * NativeModFoldFactor + NativeModMask;
  const uint64_t tail = quotient * NativeModFoldFactor + remainder;
  return last_full > tail ? last_full : tail;
}

constexpr uint64_t NativeFold1Bound = native_max_after_fold(NativeMaxTotal);
constexpr uint64_t NativeFold2Bound = native_max_after_fold(NativeFold1Bound);
constexpr uint64_t NativeFold3Bound = native_max_after_fold(NativeFold2Bound);
constexpr uint64_t NativeFold4Bound = native_max_after_fold(NativeFold3Bound);
constexpr uint64_t NativeFold5Bound = native_max_after_fold(NativeFold4Bound);
static_assert(NativeFold3Bound < (uint64_t{1} << 32));
static_assert(NativeFold5Bound < static_cast<uint64_t>(MOD) * 2);

// MOD = 2^20 - (2^14 - 1). Five shift/subtract folds normalize every biased weighted total without vector
// division; switching to 32-bit after the third fold also halves Intel's GEMM-to-finish scratch traffic.
template <int N> inline octopus_esimd::simd<int32_t, N> native_reduce(const octopus_esimd::simd<int64_t, N> total) {
  octopus_esimd::simd<uint64_t, N> value = octopus_esimd::convert<uint64_t>(total);
#pragma unroll
  for (unsigned fold = 0; fold < 3; ++fold) {
    const octopus_esimd::simd<uint64_t, N> high = value >> NativeModBits;
    value = (value & NativeModMask) + ((high << NativeModFoldShift) - high);
  }
  octopus_esimd::simd<uint32_t, N> reduced = octopus_esimd::convert<uint32_t>(value);
#pragma unroll
  for (unsigned fold = 0; fold < 2; ++fold) {
    const octopus_esimd::simd<uint32_t, N> high = reduced >> NativeModBits;
    reduced = (reduced & static_cast<uint32_t>(NativeModMask)) + ((high << NativeModFoldShift) - high);
  }
  const octopus_esimd::simd<uint32_t, N> mod = MOD;
  reduced.merge(reduced - mod, reduced >= mod);
  return octopus_esimd::convert<int32_t>(reduced);
}
#endif

// Fold weighted matrix products back into an exact Octopus prime-field value.
inline uint32_t native_field_value(const NativeProduct* const products, const unsigned group, const unsigned column) {
  const size_t index = static_cast<size_t>(group) * NativeN + column;
  return static_cast<uint32_t>(products[index]);
}

#if defined(MOM_SYCL_HAS_HIP)
// gfx12 WMMA operand order: the 16 vectors x 16 K bytes one wave loads are one contiguous 256-byte block (vector in
// the low 16 lanes' K bytes 0..7, K bytes 8..15 in the high 16 lanes). Row-major planes made every load touch 16
// cache lines 1 KiB apart; this order is one block of four. RX 9060 XT: matrix stage alone 118.7 -> 165.3
// MH/s-equivalent.
inline size_t octopus_wmma_tile_index(const unsigned vector, const unsigned k) {
  return static_cast<size_t>(vector / 16) * (NativeK / 16) * 256 + static_cast<size_t>(k / 16) * 256 +
         ((k & 8U) ? 128U : 0U) + (vector & 15U) * 8U + (k & 7U);
}
#endif

// Column 32 point + nonce column n of the products, at 64 (n >> 1) + 2 point + (n & 1) in the producer/walker split's
// B: its producer wave n >> 1 (of 16 virtual waves) owns 64 consecutive columns, lane = point.
inline unsigned octopus_split_column(const unsigned column) {
  return (column & 31U) / 2 * 64U + (column >> 5) * 2U + (column & 1U);
}

// Prepare nonce-group coefficient planes for the native GEMM slots.
static sycl::event native_make_a(sycl::queue& queue, const uint8_t* const header, const uint64_t start,
                                 int8_t* const digits, const unsigned groups = NativeGroups) {
  const size_t global = static_cast<size_t>(groups / 4) * NativeWorkgroup;
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<OctopusSyclNativeMakeA>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(NativeWorkgroup)),
        [header, start, digits](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned local = static_cast<unsigned>(item.get_local_id(0));
      const unsigned lane = local & (NativeSubgroup - 1);
      const unsigned group = static_cast<unsigned>(item.get_group(0)) * 4 + local / NativeSubgroup;
      DeviceSipHash sip{load64_le_dev(header), load64_le_dev(header + 8), load64_le_dev(header + 16),
                        load64_le_dev(header + 24)};
      sip.hash<2, 4>((start & ~31ULL) + static_cast<uint64_t>(group) * 32ULL + lane);
      for (unsigned row = 0; row < 32; ++row) {
        sip.round();
        int8_t value[NativeProducts];
        native_split_field(static_cast<uint32_t>(sip.value()) % MOD, value);
#if defined(MOM_SYCL_HAS_HIP)
        const size_t index = octopus_wmma_tile_index(group, row * NativeSubgroup + lane);
#elif !defined(OCTOPUS_ESIMD)
        const size_t index = static_cast<size_t>(group) * NativeK + row * NativeSubgroup + lane;
#endif
#pragma unroll
        for (unsigned product = 0; product < NativeProducts; ++product) {
#if defined(OCTOPUS_ESIMD)
          const size_t tiled = static_cast<size_t>(group / 8) * (NativeK / 32) * 256 + static_cast<size_t>(row) * 256 +
                               (group & 7) * 32 + lane;
          digits[static_cast<size_t>(product) * NativeGroups * NativeK + tiled] = value[product];
#else
          digits[static_cast<size_t>(product) * NativeGroups * NativeK + index] = value[product];
#endif
        }
      }
    });
  });
}

#if defined(OCTOPUS_ESIMD)
class OctopusSyclNativeMakeAEsimd;

// One SipHash word as two 32-bit halves across the 32 nonce lanes of a group.
struct OctopusEsimdWord {
  octopus_esimd::simd<uint32_t, NativeSubgroup> lo, hi;
};

SYCL_ESIMD_FUNCTION inline void octopus_esimd_add(OctopusEsimdWord& a, const OctopusEsimdWord& b) {
  octopus_esimd::simd<uint32_t, NativeSubgroup> carry;
  a.lo = octopus_esimd::addc(carry, a.lo, b.lo);
  a.hi = a.hi + b.hi + carry;
}

template <unsigned R> SYCL_ESIMD_FUNCTION inline OctopusEsimdWord octopus_esimd_rotl(const OctopusEsimdWord& x) {
  if constexpr (R == 32) return {x.hi, x.lo};
  else return {(x.lo << R) | (x.hi >> (32 - R)), (x.hi << R) | (x.lo >> (32 - R))};
}

SYCL_ESIMD_FUNCTION inline void octopus_esimd_xor(OctopusEsimdWord& a, const OctopusEsimdWord& b) {
  a.lo ^= b.lo;
  a.hi ^= b.hi;
}

SYCL_ESIMD_FUNCTION inline void octopus_esimd_sip_round(OctopusEsimdWord v[4]) {
  octopus_esimd_add(v[0], v[1]);
  octopus_esimd_add(v[2], v[3]);
  v[1] = octopus_esimd_rotl<13>(v[1]);
  octopus_esimd_xor(v[1], v[0]);
  v[3] = octopus_esimd_rotl<16>(v[3]);
  octopus_esimd_xor(v[3], v[2]);
  v[0] = octopus_esimd_rotl<32>(v[0]);
  octopus_esimd_add(v[2], v[1]);
  octopus_esimd_add(v[0], v[3]);
  v[1] = octopus_esimd_rotl<17>(v[1]);
  octopus_esimd_xor(v[1], v[2]);
  v[3] = octopus_esimd_rotl<21>(v[3]);
  octopus_esimd_xor(v[3], v[0]);
  v[2] = octopus_esimd_rotl<32>(v[2]);
}

// The coefficient planes of nonce group `id`: the 32 nonce lanes' SipHash states live in vector registers and each
// row's five digit planes leave as 32-byte block stores, into `digits` in the GEMM's layout or, with Slm, into the
// band's rows of the work-group's SLM (NativeWalkEsimd). Inlined before any optimization: the make_a kernel stays
// the code it was with this as its body.
template <bool Slm>
[[gnu::always_inline]] SYCL_ESIMD_FUNCTION inline void
octopus_esimd_make_a(const uint8_t* const header, const uint64_t start, const sycl::id<1> id, int8_t* const digits) {
  using Lanes = octopus_esimd::simd<uint32_t, NativeSubgroup>;
  using Signed = octopus_esimd::simd<int32_t, NativeSubgroup>;
  const unsigned group = static_cast<unsigned>(id[0]);
  const octopus_esimd::simd<uint32_t, 8> key =
      octopus_esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(header));
  OctopusEsimdWord v[4];
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) v[i] = {Lanes(key[2 * i]), Lanes(key[2 * i + 1])};
  // The group's first nonce is a multiple of 32, so adding the lane never carries into the high half.
  const uint64_t first = (start & ~31ULL) + static_cast<uint64_t>(group) * 32ULL;
  const OctopusEsimdWord nonce{Lanes(static_cast<uint32_t>(first), 1), Lanes(static_cast<uint32_t>(first >> 32))};
  octopus_esimd_xor(v[3], nonce);
  octopus_esimd_sip_round(v);
  octopus_esimd_sip_round(v);
  octopus_esimd_xor(v[0], nonce);
  v[2].lo ^= 0xffU;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) octopus_esimd_sip_round(v);
  [[maybe_unused]] int8_t* const base =
      Slm ? nullptr : digits + static_cast<size_t>(group / 8) * (NativeK / 32) * 256 + (group & 7) * 32;
  for (unsigned row = 0; row < 32; ++row) {
    octopus_esimd_sip_round(v);
    // value % MOD by the shift/subtract folds of native_reduce: 2^20 = 2^14 - 1 (mod MOD).
    Lanes value = v[0].lo ^ v[1].lo ^ v[2].lo ^ v[3].lo;
#pragma unroll
    for (unsigned fold = 0; fold < 3; ++fold) {
      const Lanes high = value >> NativeModBits;
      value = (value & static_cast<uint32_t>(NativeModMask)) + ((high << NativeModFoldShift) - high);
    }
    value.merge(value - MOD, value >= MOD);
    // native_split_field across the lanes.
    const Signed field = value;
    Signed z = field;
    z.merge(field - static_cast<int>(MOD), field > static_cast<int>(MOD / 2));
    Signed a = ((z + 64) & 127) - 64;
    const Signed q = (z - a) >> 7, low = (a - 126) >> 1;
    const Signed b = low + ((q - low) & 127);
    Signed c = (q - b) >> 7;
    const Signed two = a + 2 * b + 4 * c;
    Signed k = 0;
    k.merge(Signed(1), two < -126);
    k.merge(Signed(-1), two > 126);
    a += k;
    c += 63 * k;
    const Signed planes[NativeProducts] = {a, c, a + b + c, a - b + c, a + 2 * b + 4 * c};
#pragma unroll
    for (unsigned product = 0; product < NativeProducts; ++product) {
      if constexpr (Slm)
        octopus_esimd::slm_block_store<int8_t, NativeSubgroup>(product * 8 * NativeK + row * 256 + (group & 7) * 32,
                                                               octopus_esimd::convert<int8_t>(planes[product]));
      else
        octopus_esimd::block_store<int8_t, NativeSubgroup>(
            base + static_cast<size_t>(product) * NativeGroups * NativeK + static_cast<size_t>(row) * 256,
            octopus_esimd::convert<int8_t>(planes[product]));
    }
  }
}

// native_make_a with one EU thread per nonce group. The per-lane kernel writes the planes as byte scatters: Arc A770
// make_a 22.2 -> 1.86 ms per 4,194,304 nonces.
static sycl::event native_make_a_esimd(sycl::queue& queue, const uint8_t* const header, const uint64_t start,
                                       int8_t* const digits) {
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<OctopusSyclNativeMakeAEsimd>(sycl::range<1>(NativeGroups),
                                                      [header, start, digits](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      octopus_esimd_make_a<false>(header, start, id, digits);
    });
  });
}
#endif

// Prepare header-dependent evaluation-point planes in the native GEMM layout.
// `halves`: Intel width-8 DPAS planes; HIP: the producer/walker split's column order (see octopus_split_column).
template <bool Toom = NativeProducts == NativeToomProducts>
static sycl::event native_make_b(sycl::queue& queue, const uint32_t* const points, int8_t* const digits,
                                 [[maybe_unused]] const bool halves = false) {
  using Kernel = std::conditional_t<Toom && NativeProducts != NativeToomProducts, OctopusSyclNativeMakeBToom,
                                    OctopusSyclNativeMakeB>;
  constexpr unsigned products = Toom ? NativeToomProducts : NativeProducts;
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<Kernel>(sycl::nd_range<1>(sycl::range<1>(NativeN), sycl::range<1>(NativeWorkgroup)),
                                 [points, digits, halves](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned column = static_cast<unsigned>(item.get_global_id(0));
      uint64_t power = 1;
      const uint32_t x = points[column];
      for (unsigned k = 0; k < NativeK; ++k) {
        int8_t value[products];
        native_split_field<Toom>(static_cast<uint32_t>(power), value);
#if defined(MOM_SYCL_HAS_HIP)
        const size_t index = octopus_wmma_tile_index(halves ? octopus_split_column(column) : column, k);
#elif !defined(OCTOPUS_ESIMD)
        const size_t index = static_cast<size_t>(column) * NativeK + k;
#endif
#pragma unroll
        for (unsigned product = 0; product < products; ++product) {
#if defined(OCTOPUS_ESIMD)
          // Width-8 DPAS (halves): each 16-column tile is two 8-column planes, K-major, so one K step of a half is
          // one contiguous 256-byte operand.
          const size_t tiled = halves ? static_cast<size_t>(column / 16) * NativeK * 16 +
                                            ((column >> 3) & 1) * NativeK * 8 + static_cast<size_t>(k / 4) * 32 +
                                            (column & 7) * 4 + (k & 3)
                                      : static_cast<size_t>(column / 16) * NativeK * 16 +
                                            static_cast<size_t>(k / 4) * 64 + (column & 15) * 4 + (k & 3);
          digits[static_cast<size_t>(product) * NativeK * NativeN + tiled] = value[product];
#else
          digits[static_cast<size_t>(product) * NativeK * NativeN + index] = value[product];
#endif
        }
        power = power * x % MOD;
      }
    });
  });
}

struct NativeGemmContext {
#if defined(OCTOPUS_ESIMD)
  unsigned dpas_width = 0;
#endif
#if defined(MOM_SYCL_HAS_HIP)
  OctopusAmdWmma wmma;

  // Initialize the selected native GEMM resources; unsupported hardware leaves the portable path available.
  bool ensure(sycl::queue& queue) { return wmma.ensure(queue, NativeM); }
#elif defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // coalesced_walk: the four-lane walk on Turing and DPC++, the pair walk elsewhere on AdaptiveCpp.
  bool checked = false, supported = false, coalesced_walk = false;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  bool dp4a = false, turing = false;
#endif

  // Initialize the selected native GEMM resources; unsupported hardware leaves the portable path available.
  bool ensure(sycl::queue& queue) {
    if (!mom_is_cuda(queue.get_device())) return true;
    if (!checked) {
      const int sm = mom::nvidia::compute_capability(queue.get_device());
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      dp4a = mom::nvidia::octopus_dp4a_gemm(sm);
      supported = mom::nvidia::octopus_acpp_native_gemm(sm);
      turing = sm == 75;
      const bool walk = turing || mom::nvidia::octopus_pair_walk(sm);
#else
      supported = mom::nvidia::has_int8_async_matrix(sm);
      const bool walk = mom::nvidia::octopus_coalesced_walk(sm);
#endif
      // Diagnostic for tests only: MOM_OCTOPUS_COALESCED_WALK=1/0 picks either finish kernel this worker carries.
      coalesced_walk = mom_env_flag("MOM_OCTOPUS_COALESCED_WALK").value_or(walk);
      checked = true;
    }
    return supported;
  }
#else
  // Initialize the selected native GEMM resources; unsupported hardware leaves the portable path available.
  bool ensure(sycl::queue&) { return true; }
#endif
};

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
// One m16n8k32 int8 tensor-core MMA accumulating into this lane's four s32 fragments.
inline void octopus_cuda_mma(int32_t accumulators[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(accumulators[0]), "+r"(accumulators[1]), "+r"(accumulators[2]), "+r"(accumulators[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Convert a generic pointer into shared memory to the 32-bit address cp.async/ldmatrix expect.
inline uint32_t octopus_cuda_shared_address(const void* const pointer) {
  uint32_t address;
  asm("{ .reg .u64 shared; cvta.to.shared.u64 shared, %1; cvt.u32.u64 %0, shared; }" : "=r"(address) : "l"(pointer));
  return address;
}

inline void octopus_cuda_copy16(const uint32_t shared, const int8_t* const global) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" : : "r"(shared), "l"(global));
}

inline void octopus_cuda_copy_commit() { asm volatile("cp.async.commit_group;\n"); }

template <unsigned Pending> inline void octopus_cuda_copy_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(Pending));
}

inline void octopus_cuda_load_matrix_a(uint32_t values[4], const uint32_t shared) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3])
               : "r"(shared));
}

inline void octopus_cuda_load_matrix_b(uint32_t values[2], const uint32_t shared) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(values[0]), "=r"(values[1])
               : "r"(shared));
}

// Load 16 bytes of streamed global data without keeping them in L1.
inline void octopus_cuda_load4(uint32_t values[4], const uint32_t* const source) {
  asm volatile("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3])
               : "l"(source)
               : "memory");
}

// Store two adjacent s32 results with one vector store.
inline void octopus_cuda_store2(int32_t* const destination, const int32_t first, const int32_t second) {
  asm volatile("st.global.v2.s32 [%0], {%1,%2};\n" : : "l"(destination), "r"(first), "r"(second) : "memory");
}

inline unsigned octopus_cuda_swizzle(const unsigned offset) { return offset ^ ((offset & 0x380U) >> 3); }
#endif

#if defined(OCTOPUS_ESIMD) && defined(__linux__) && !defined(_WIN32) && defined(MOM_OCTOPUS_INTEL_LARGE_GRF) && \
    defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
#define MOM_OCTOPUS_G10 1
#endif

#if defined(MOM_OCTOPUS_G10) || \
    ((defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)) && !defined(MOM_SYCL_HAS_HIP) && \
     !defined(OCTOPUS_ESIMD))
// The tensor-core GEMM carries one s32 residue per output from plane to plane in the MMA accumulator: after plane p's
// dots it multiplies by r_p = w_p / w_(p+1) (mod MOD, centred; w_5 = 1), so the accumulator ends at sum_p w_p dot_p.
// q = floor(x * s_p / 2^32) with s_p = round(2^32 r_p / MOD) leaves x r_p - q MOD in (-2141, MOD + 2141) for every
// |x| < 2^24 + MOD + 2200 (an error of at most |x| MOD / 2^33), and the next plane adds at most 2^24: s32 holds every
// step, and the stores correct once each way.
constexpr int64_t native_carry_inverse(const int64_t value) { // value^(MOD - 2) mod MOD, MOD prime
  int64_t result = 1, base = (value % MOD + MOD) % MOD;
  for (int64_t e = MOD - 2; e; e >>= 1, base = base * base % MOD)
    if (e & 1) result = result * base % MOD;
  return result;
}
constexpr int32_t native_carry_ratio(const unsigned product) {
  const int64_t next = product + 1 < NativeProducts ? native_weight(product + 1) : 1;
  const int64_t ratio = (native_weight(product) % MOD + MOD) * native_carry_inverse(next) % MOD;
  return static_cast<int32_t>(ratio > MOD / 2 ? ratio - MOD : ratio);
}
constexpr int32_t native_carry_scale(const unsigned product) { // round(2^32 r / MOD)
  return static_cast<int32_t>(((int64_t{native_carry_ratio(product)} << 33) + MOD + (int64_t{MOD} << 34)) / (2 * MOD) -
                              (int64_t{1} << 33));
}
static_assert((int64_t{1} << 24) + MOD + 2200 < (int64_t{1} << 31) &&
                  ((int64_t{1} << 24) + MOD + 2200) * MOD < int64_t{2200} << 33,
              "a carried residue stays inside (-2200, MOD + 2200)");
// The ratio or scale of a plane the unrolled-once plane loop knows only at run time, as selects (no indexed table).
inline int32_t native_carry_select(const unsigned product, const bool scale) {
  int32_t selected = 0;
#pragma unroll
  for (unsigned p = 0; p < NativeProducts; ++p)
    selected = product == p ? (scale ? native_carry_scale(p) : native_carry_ratio(p)) : selected;
  return selected;
}

inline int32_t native_carry_step(const int32_t x, const uint32_t ratio, const int64_t scale) {
  const uint32_t q = static_cast<uint32_t>((x * scale) >> 32);
  return static_cast<int32_t>(static_cast<uint32_t>(x) * ratio - q * MOD);
}

inline int32_t native_carry_normalize(const int32_t x) {
  constexpr int32_t mod = MOD;
  return x < 0 ? x + mod : x >= mod ? x - mod : x;
}
#endif

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// Load 16 bytes of a DAG page in either walk. A page is read once, so on a reflected NVIDIA PTX target it loads with
// `.cs` (evict-first in L1 and L2; LDG.E.EF on SM 7.0) and does not push the GEMM's A and B planes out of the L2. The
// JIT's PTX version (6.0 on Volta) has no L1::evict_first. `%{ %}`: SSCP parses inline assembly with host rules. Not
// volatile: the compiler may issue the independent hashes' loads together.
inline void octopus_acpp_stream_load4(uint32_t values[4], const uint32_t* const source) {
#if defined(__acpp_if_target_sscp)
  __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60) != 0) {
    asm("ld.global.cs.v4.u32 %{%0,%1,%2,%3%}, [%4];\n"
        : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3])
        : "l"(source));
    return;
  })
#endif
#pragma unroll
      for (unsigned word = 0; word < 4; ++word) values[word] = source[word];
}
#endif

#if defined(OCTOPUS_ESIMD)
// Combine weighted int8 polynomial products, widening each DPAS result before modular reduction.
template <unsigned Width> struct NativeIntelGemm {
  const int8_t* a;
  const int8_t* b;
  NativeProduct* products;
  unsigned rotate_step; // Xe2: K offset between neighbouring column tiles (32), or 0 for the plain walk
#if defined(MOM_OCTOPUS_INTEL_LARGE_GRF)
  // 32-byte-register Intel width-8 tiles use two row fragments; 64-byte-register tiles retain four.
  static constexpr unsigned Fragments = Width == 8 ? 2 : 4;
#else
  static constexpr unsigned Fragments = 2;
#endif
  static constexpr unsigned Rows = 8 * Fragments;

  MOM_SYCL_KERNEL_ARGS_RESTRICT
  SYCL_ESIMD_KERNEL void operator()(sycl::id<1> id) const {
    constexpr size_t tiles_n = NativeN / 16;
    const size_t tile = id[0];
    const unsigned row = static_cast<unsigned>(tile / tiles_n) * Rows;
    const unsigned column = static_cast<unsigned>(tile % tiles_n) * 16;
    octopus_esimd::simd<int64_t, 128> totals[Fragments];
#pragma unroll
    for (unsigned fragment = 0; fragment < Fragments; ++fragment) totals[fragment] = NativeToomBias;
    for (unsigned product = 0; product < NativeProducts; ++product) {
      octopus_esimd::simd<int32_t, 128> accumulators[Fragments];
#pragma unroll
      for (unsigned fragment = 0; fragment < Fragments; ++fragment) accumulators[fragment] = 0;
      const int8_t* const ap = a + product * NativeM * NativeK;
      const int8_t* const bp = b + product * NativeK * NativeN;
      const size_t a_origin = static_cast<size_t>(row / 8) * (NativeK / 32) * 256;
      const size_t b_origin = static_cast<size_t>(column / 16) * NativeK * 16;
      // Every column tile of a row band reads the same A fragments, and the band's tiles run at the same time: walking
      // K in step, they all miss on each freshly written A block together. A dot product does not depend on its K
      // order, so each column tile starts at its own K tile and the band asks for 32 different blocks at once. Arc
      // B580: GEMM 228 -> 118 ms per 16 batches, 31.25 -> 34.82 MH/s, bit-identical products.
      static_assert((NativeK & (NativeK - 1)) == 0, "the rotated K walk wraps with a mask");
      const unsigned rotate = Width == 16 ? (column / 16 * rotate_step) & (NativeK - 1) : 0;
      octopus_esimd::simd<int8_t, 256> current_a[Fragments];
#pragma unroll
      for (unsigned fragment = 0; fragment < Fragments; ++fragment)
        current_a[fragment] = octopus_esimd::block_load<int8_t, 256>(
            ap + a_origin + static_cast<size_t>(fragment) * (NativeK / 32) * 256 +
            static_cast<size_t>(rotate / 32) * 256);
      octopus_esimd::simd<int8_t, 512> current_b =
          octopus_esimd::block_load<int8_t, 512>(bp + b_origin + static_cast<size_t>(rotate / 4) * 64);
      // Load the next bounded K tile before using this tile's matrix accumulators.
      // The final tile is consumed after the loop, with no speculative out-of-range read.
      for (unsigned step = 32; step < NativeK; step += 32) {
        const unsigned k = (step + rotate) & (NativeK - 1);
        const octopus_esimd::simd<int8_t, 512> next_b =
            octopus_esimd::block_load<int8_t, 512>(bp + b_origin + static_cast<size_t>(k / 4) * 64);
        octopus_esimd::simd<int8_t, 256> next_a[Fragments];
#pragma unroll
        for (unsigned fragment = 0; fragment < Fragments; ++fragment)
          next_a[fragment] = octopus_esimd::block_load<int8_t, 256>(
              ap + a_origin + static_cast<size_t>(fragment) * (NativeK / 32) * 256 + static_cast<size_t>(k / 32) * 256);
#pragma unroll
        for (unsigned fragment = 0; fragment < Fragments; ++fragment)
          accumulators[fragment] =
              mom::intel_matrix::dpas_8x16x32<Width>(accumulators[fragment], current_b, current_a[fragment]);
        current_b = next_b;
#pragma unroll
        for (unsigned fragment = 0; fragment < Fragments; ++fragment) current_a[fragment] = next_a[fragment];
      }
#pragma unroll
      for (unsigned fragment = 0; fragment < Fragments; ++fragment)
        accumulators[fragment] =
            mom::intel_matrix::dpas_8x16x32<Width>(accumulators[fragment], current_b, current_a[fragment]);
#pragma unroll
      for (unsigned fragment = 0; fragment < Fragments; ++fragment)
        totals[fragment] += octopus_esimd::convert<int64_t>(accumulators[fragment]) * native_weight(product);
    }
    int32_t* const out = products + static_cast<size_t>(row) * NativeN + column;
#pragma unroll
    for (unsigned fragment = 0; fragment < Fragments; ++fragment) {
      octopus_esimd::simd<int32_t, 128> output = native_reduce(totals[fragment]);
#pragma unroll
      for (unsigned r = 0; r < 8; ++r)
        octopus_esimd::block_store<int32_t, 16>(out + static_cast<size_t>(fragment * 8 + r) * NativeN,
                                                output.template select<16, 1>(r * 16));
    }
  }

#if defined(MOM_OCTOPUS_INTEL_LARGE_GRF)
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }
#endif
};

class OctopusSyclNativeGemmIntelHalves;

// Width-8 DPAS (Alchemist) on the halves B layout: every dpas reads its 8-column B half and its 8x8 accumulator in
// place. The 16-column view (NativeIntelGemm<8>) copied the B half and the accumulator around every dpas, about 100
// moves per four dpas in the K loop. The K walk is rotated per column tile as on Xe2. Arc A770 GEMM per 4,194,304
// nonces: 36.0 ms plain, 22.8 ms rotated in the 16-column view, 20.6 ms rotated on the halves.
struct NativeIntelGemmHalves {
  const int8_t* a;
  const int8_t* b;
  NativeProduct* products;
  unsigned rotate_step; // K offset between neighbouring column tiles (32), or 0 for the plain walk
  static constexpr unsigned Fragments = 2, Rows = 8 * Fragments;

  MOM_SYCL_KERNEL_ARGS_RESTRICT
  SYCL_ESIMD_KERNEL void operator()(sycl::id<1> id) const {
    constexpr size_t tiles_n = NativeN / 16;
    const size_t tile = id[0];
    const unsigned row = static_cast<unsigned>(tile / tiles_n) * Rows;
    const unsigned column = static_cast<unsigned>(tile % tiles_n) * 16;
    octopus_esimd::simd<int64_t, 64> totals[Fragments][2];
#pragma unroll
    for (unsigned fragment = 0; fragment < Fragments; ++fragment)
      totals[fragment][0] = totals[fragment][1] = NativeToomBias;
    for (unsigned product = 0; product < NativeProducts; ++product) {
      octopus_esimd::simd<int32_t, 64> accumulators[Fragments][2];
#pragma unroll
      for (unsigned fragment = 0; fragment < Fragments; ++fragment)
        accumulators[fragment][0] = accumulators[fragment][1] = 0;
      const int8_t* const ap = a + product * NativeM * NativeK;
      const int8_t* const bp = b + product * NativeK * NativeN;
      const size_t a_origin = static_cast<size_t>(row / 8) * (NativeK / 32) * 256;
      const size_t b_origin = static_cast<size_t>(column / 16) * NativeK * 16;
      const unsigned rotate = (column / 16 * rotate_step) & (NativeK - 1);
      octopus_esimd::simd<int8_t, 256> current_a[Fragments], current_b[2];
#pragma unroll
      for (unsigned fragment = 0; fragment < Fragments; ++fragment)
        current_a[fragment] = octopus_esimd::block_load<int8_t, 256>(
            ap + a_origin + static_cast<size_t>(fragment) * (NativeK / 32) * 256 +
            static_cast<size_t>(rotate / 32) * 256);
#pragma unroll
      for (unsigned half = 0; half < 2; ++half)
        current_b[half] = octopus_esimd::block_load<int8_t, 256>(bp + b_origin + half * NativeK * 8 +
                                                                 static_cast<size_t>(rotate / 4) * 32);
      // Two steps per pass let the compiler alternate the operand registers instead of copying next into current.
#pragma unroll 2
      for (unsigned step = 32; step < NativeK; step += 32) {
        const unsigned k = (step + rotate) & (NativeK - 1);
        octopus_esimd::simd<int8_t, 256> next_a[Fragments], next_b[2];
#pragma unroll
        for (unsigned half = 0; half < 2; ++half)
          next_b[half] = octopus_esimd::block_load<int8_t, 256>(bp + b_origin + half * NativeK * 8 +
                                                                static_cast<size_t>(k / 4) * 32);
#pragma unroll
        for (unsigned fragment = 0; fragment < Fragments; ++fragment)
          next_a[fragment] = octopus_esimd::block_load<int8_t, 256>(
              ap + a_origin + static_cast<size_t>(fragment) * (NativeK / 32) * 256 + static_cast<size_t>(k / 32) * 256);
#pragma unroll
        for (unsigned fragment = 0; fragment < Fragments; ++fragment)
#pragma unroll
          for (unsigned half = 0; half < 2; ++half)
            accumulators[fragment][half] = octopus_esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                accumulators[fragment][half], current_b[half], current_a[fragment]);
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) current_b[half] = next_b[half];
#pragma unroll
        for (unsigned fragment = 0; fragment < Fragments; ++fragment) current_a[fragment] = next_a[fragment];
      }
#pragma unroll
      for (unsigned fragment = 0; fragment < Fragments; ++fragment)
#pragma unroll
        for (unsigned half = 0; half < 2; ++half)
          accumulators[fragment][half] = octopus_esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
              accumulators[fragment][half], current_b[half], current_a[fragment]);
#pragma unroll
      for (unsigned fragment = 0; fragment < Fragments; ++fragment)
#pragma unroll
        for (unsigned half = 0; half < 2; ++half)
          totals[fragment][half] +=
              octopus_esimd::convert<int64_t>(accumulators[fragment][half]) * native_weight(product);
    }
    int32_t* const out = products + static_cast<size_t>(row) * NativeN + column;
#pragma unroll
    for (unsigned fragment = 0; fragment < Fragments; ++fragment) {
#pragma unroll
      for (unsigned half = 0; half < 2; ++half) {
        octopus_esimd::simd<int32_t, 64> output = native_reduce(totals[fragment][half]);
#pragma unroll
        for (unsigned r = 0; r < 8; ++r)
          octopus_esimd::block_store<int32_t, 8>(out + static_cast<size_t>(fragment * 8 + r) * NativeN + half * 8,
                                                 output.template select<8, 1>(r * 8));
      }
    }
  }

#if defined(MOM_OCTOPUS_INTEL_LARGE_GRF)
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }
#endif
};

#if defined(MOM_OCTOPUS_G10)
static sycl::event native_gemm_g10(sycl::queue& queue, const int8_t* a, const int8_t* b, NativeProduct* products,
                                   unsigned rotate_step);

// Only the G10 die uses the larger tile. Missing architecture information retains the halves kernel.
inline bool octopus_g10(const sycl::device& device) {
  namespace exp = sycl::ext::oneapi::experimental;
  try {
    return device.get_info<exp::info::device::architecture>() == exp::architecture::intel_gpu_acm_g10;
  } catch (const sycl::exception&) {
    return false;
  }
}
#endif

// The Arc B580 class on Linux runs a search as one persistent walk (NativeWalkEsimd), whose gain is measured on that
// die only; MOM_OCTOPUS_INTEL_WALK=0 keeps the three kernels per batch, as Windows does until the walk is measured
// there.
inline bool octopus_intel_walk([[maybe_unused]] const sycl::device& device) {
#if defined(__linux__) && defined(MOM_OCTOPUS_INTEL_LARGE_GRF)
  static const bool enabled = mom_env_flag("MOM_OCTOPUS_INTEL_WALK").value_or(true);
  return enabled && mom_is_bmg_g21(device);
#else
  return false;
#endif
}

// Linux Alchemist (width-8 DPAS) reads B as two 8-column halves; MOM_OCTOPUS_B_HALVES=0 keeps the 16-column view.
// make_b and the GEMM must agree, so both ask here.
inline bool octopus_b_halves(const sycl::device& device) {
  static const bool enabled = mom_env_flag("MOM_OCTOPUS_B_HALVES").value_or(true);
  return enabled && mom_is_linux_alchemist(device);
}

// Submit Intel DPAS polynomial products with the selected accumulator width.
template <unsigned Width>
static sycl::event native_gemm_intel(sycl::queue& queue, const int8_t* a, const int8_t* b, NativeProduct* products) {
  constexpr size_t tiles_m = NativeM / NativeIntelGemm<Width>::Rows, tiles_n = NativeN / 16;
  // This kernel rotates its K walk on Xe2 (16-column DPAS) only; Linux Alchemist rotates in NativeIntelGemmHalves.
  // MOM_OCTOPUS_ROTATE_K=0 turns both off.
  static const unsigned rotate_step = mom_env_flag("MOM_OCTOPUS_ROTATE_K").value_or(true) ? 32u : 0u;
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<OctopusSyclNativeGemmIntel<Width>>(sycl::range<1>(tiles_m * tiles_n),
                                                            NativeIntelGemm<Width>{a, b, products, rotate_step});
  });
}
#endif

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(OCTOPUS_ESIMD)
// NVIDIA GPUs below SM 8.0 run the AdaptiveCpp CUDA worker. Turing multiplies the int8 limbs directly. On Volta every
// signed int8 limb is an exact FP16 value, each limb product is at most 2^14 in magnitude and every partial 1024-term
// sum at most 2^24, so FP16 WMMA with FP32 accumulation reproduces the int8 GEMM exactly. WMMA GEMM: each 128-item
// group computes one 64x64 product block as four warps of 32x32 (2x2 tiles). Every stage copies 64 K columns of int8
// limbs into 16x16 shared tiles (converted to FP16 on Volta): A tiles row-major, B tiles column-major, both with
// leading dimension 16.
static sycl::event native_gemm_wmma(sycl::queue& queue, const int8_t* const a, const int8_t* const b,
                                    NativeProduct* const products, const unsigned groups) {
  constexpr unsigned tile = 16, stage_k = 64, k_tiles = stage_k / tile;
  constexpr unsigned f16_tile_words = tile * tile / 2;            // f16x2 words per tile
  constexpr unsigned f16_stage_words = NativeBlock * stage_k / 2; // per operand
  constexpr unsigned copies = NativeBlock * k_tiles;              // 16-limb segments per operand
  constexpr unsigned warp_tiles = NativeTile / tile;
  static_assert(NativeBlock == 64 && NativeTile == 32 && NativeWorkgroup == 128 && NativeK % stage_k == 0,
                "the WMMA GEMM maps four 32x32 warps onto one 64x64 block");
  const size_t global = static_cast<size_t>(groups / NativeBlock) * (NativeN / NativeBlock) * NativeWorkgroup;
  return queue.submit([&](sycl::handler& handler) {
    // ACPP's dynamic shared base is only 4-byte aligned; eight spare words allow 32-byte tiles.
    sycl::local_accessor<uint32_t, 1> shared(sycl::range<1>(2 * f16_stage_words + 8), handler);
    handler.parallel_for<OctopusSyclNativeGemm>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(NativeWorkgroup)),
        [a, b, products, shared](sycl::nd_item<1> item)
            [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned local = static_cast<unsigned>(item.get_local_id(0));
      const unsigned warp = local / NativeSubgroup;
      const unsigned block = static_cast<unsigned>(item.get_group(0));
      const unsigned row_base = block / (NativeN / NativeBlock) * NativeBlock;
      const unsigned column_base = block % (NativeN / NativeBlock) * NativeBlock;
      const unsigned warp_row = warp / 2 * warp_tiles, warp_column = (warp & 1) * warp_tiles;
      uint32_t* const base = shared.get_multi_ptr<sycl::access::decorated::no>().get();
      uint32_t* const a_tiles =
          reinterpret_cast<uint32_t*>((reinterpret_cast<uintptr_t>(base) + 31) & ~static_cast<uintptr_t>(31));
      // Uniform per JIT target: int8 tiles take half the words of FP16 tiles.
      const bool s8 = mom::nvidia::wmma_s8_target();
      const unsigned tile_words = s8 ? f16_tile_words / 2 : f16_tile_words;
      uint32_t* const b_tiles = a_tiles + (s8 ? f16_stage_words / 2 : f16_stage_words);
      // Each stage copies 64 A rows and 64 B columns of four 16-limb segments: two per item.
      // The next stage's segments are fetched into registers before this stage's multiplies,
      // so their global latency overlaps Tensor Core work; one flat loop crosses the planes.
      struct alignas(16) Segment {
        uint32_t w[4];
      };
      constexpr unsigned per_item = copies / NativeWorkgroup;
      constexpr unsigned plane_stages = NativeK / stage_k;
      Segment next_a[per_item], next_b[per_item];
      const auto fetch = [&](const unsigned stage) {
        const size_t product = stage / plane_stages, k = stage % plane_stages * stage_k;
        const int8_t* const a_plane = a + product * NativeM * NativeK;
        const int8_t* const b_plane = b + product * NativeK * NativeN;
#pragma unroll
        for (unsigned c = 0; c < per_item; ++c) {
          const unsigned copy = local + c * NativeWorkgroup;
          const size_t column = k + copy % k_tiles * tile;
          next_a[c] = *reinterpret_cast<const Segment*>(
              a_plane + static_cast<size_t>(row_base + copy / k_tiles) * NativeK + column);
          next_b[c] = *reinterpret_cast<const Segment*>(
              b_plane + static_cast<size_t>(column_base + copy / k_tiles) * NativeK + column);
        }
      };
      // Integer WMMA can carry directly. Adding a carry to an FP32 dot could exceed 2^24,
      // so Volta adds it only after conversion to s32 and starts each new dot at zero.
      int32_t carry[warp_tiles][warp_tiles][8]{};
      uint32_t accumulators[warp_tiles][warp_tiles][8]{}; // s32 or FP32 +0.0 bit patterns
      fetch(0);
#pragma unroll 1
      for (unsigned stage = 0; stage < NativeProducts * plane_stages; ++stage) {
#pragma unroll
        for (unsigned c = 0; c < per_item; ++c) {
          const unsigned copy = local + c * NativeWorkgroup;
          const unsigned line = copy / k_tiles, k_tile = copy % k_tiles;
          const unsigned offset = (line / tile * k_tiles + k_tile) * tile_words + line % tile * (tile_words / tile);
#pragma unroll
          for (unsigned word = 0; word < 4; ++word) {
            if (s8) {
              a_tiles[offset + word] = next_a[c].w[word];
              b_tiles[offset + word] = next_b[c].w[word];
            } else {
              mom::nvidia::s8x4_to_f16x2(next_a[c].w[word], a_tiles[offset + word * 2], a_tiles[offset + word * 2 + 1]);
              mom::nvidia::s8x4_to_f16x2(next_b[c].w[word], b_tiles[offset + word * 2], b_tiles[offset + word * 2 + 1]);
            }
          }
        }
        sycl::group_barrier(item.get_group());
        if (stage + 1 < NativeProducts * plane_stages) fetch(stage + 1);
#pragma unroll
        for (unsigned k_tile = 0; k_tile < k_tiles; ++k_tile) {
          const uint32_t* const a_tile[warp_tiles] = {a_tiles + (warp_row * k_tiles + k_tile) * tile_words,
                                                      a_tiles + ((warp_row + 1) * k_tiles + k_tile) * tile_words};
          const uint32_t* const b_tile[warp_tiles] = {b_tiles + (warp_column * k_tiles + k_tile) * tile_words,
                                                      b_tiles + ((warp_column + 1) * k_tiles + k_tile) * tile_words};
          mom::nvidia::wmma_grid<warp_tiles, warp_tiles>(s8, accumulators, a_tile, b_tile);
        }
        sycl::group_barrier(item.get_group());
        if ((stage + 1) % plane_stages != 0) continue;
        const uint32_t ratio = native_carry_select(stage / plane_stages, false);
        const int64_t scale = native_carry_select(stage / plane_stages, true);
#pragma unroll
        for (unsigned row = 0; row < warp_tiles; ++row) {
#pragma unroll
          for (unsigned column = 0; column < warp_tiles; ++column) {
#pragma unroll
            for (unsigned value = 0; value < 8; ++value) {
              uint32_t& bits = accumulators[row][column][value];
              const int32_t dot = s8 ? static_cast<int32_t>(bits) : static_cast<int32_t>(sycl::bit_cast<float>(bits));
              int32_t& prior = carry[row][column][value];
              const int32_t next = native_carry_step(dot + (s8 ? 0 : prior), ratio, scale);
              if (!s8) prior = next;
              bits = s8 ? static_cast<uint32_t>(next) : 0u;
            }
          }
        }
      }
#pragma unroll
      for (unsigned row = 0; row < warp_tiles; ++row) {
#pragma unroll
        for (unsigned column = 0; column < warp_tiles; ++column) {
#pragma unroll
          for (unsigned value = 0; value < 8; ++value) {
            uint32_t& bits = accumulators[row][column][value];
            bits = native_carry_normalize(s8 ? static_cast<int32_t>(bits) : carry[row][column][value]);
          }
          mom::nvidia::wmma_store_m16n16k16_f32(products +
                                                    static_cast<size_t>(row_base + (warp_row + row) * tile) * NativeN +
                                                    column_base + (warp_column + column) * tile,
                                                accumulators[row][column], NativeN);
        }
      }
    });
  });
}
#endif

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(OCTOPUS_ESIMD)
constexpr unsigned NativeDp4aStageK = 64, NativeDp4aStride = NativeDp4aStageK / 4 + 4;
constexpr unsigned NativeDp4aSharedWords = 2 * NativeBlock * NativeDp4aStride + 4;
// Resident GEMM groups per SM 6.1 multiprocessor (64K registers, 96 KiB shared memory), which size native_groups().
// NativeDp4aRegisters is the kernel's lowered register count rounded up to the allocation unit (ptxas sm_61: 150 ->
// 152); the offline lowering check fails when the kernel exceeds it. Three groups fit by registers, nine by tiles.
constexpr unsigned NativeDp4aRegisters = 152;
constexpr unsigned NativeDp4aResidentPerSm =
    std::min(65536 / (NativeWorkgroup * NativeDp4aRegisters), 98304 / (NativeDp4aSharedWords * 4));

// SM 6.1 has no Tensor Cores but full-rate DP4A (GTX 1080 Ti: 12.24 -> 16.66 MH/s against the cooperative route's
// per-nonce Horner products). Each 128-item group computes one 64x64 product block; item (ty, tx) owns rows ty + 16i
// and columns tx + 8j. A stage stages 64 K bytes of the block's A rows and B columns in shared memory with an 80-byte
// line stride, so the 16-byte reads of four rows or eight columns fall in distinct banks. Signed int8 limb dots are
// exact in s32: |dot| <= 1024 * 128 * 128 = 2^24.
static sycl::event native_gemm_dp4a(sycl::queue& queue, const int8_t* const a, const int8_t* const b,
                                    NativeProduct* const products, const unsigned groups) {
  constexpr unsigned stage_k = NativeDp4aStageK, stride = NativeDp4aStride, plane_stages = NativeK / stage_k;
  constexpr unsigned tile_words = NativeBlock * stride, per_item = NativeBlock * stage_k / 16 / NativeWorkgroup;
  static_assert(NativeBlock == 64 && NativeWorkgroup == 128 && per_item == 2, "16 x 8 items own a 64x64 block");
  static_assert(int64_t{NativeK} * 128 * 128 <= int64_t{1} << 24, "signed int8 limb dots must stay within 2^24");
  const size_t global = static_cast<size_t>(groups / NativeBlock) * (NativeN / NativeBlock) * NativeWorkgroup;
  return queue.submit([&](sycl::handler& handler) {
    // Four spare words let the tiles start on a 16-byte boundary.
    sycl::local_accessor<uint32_t, 1> shared(sycl::range<1>(NativeDp4aSharedWords), handler);
    handler.parallel_for<OctopusSyclNativeGemmDp4a>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(NativeWorkgroup)),
        [a, b, products, shared](sycl::nd_item<1> item)
            [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      // Four words as one 16-byte vector: whole-vector loads and stores of shared and global memory.
      typedef uint32_t Words __attribute__((vector_size(16)));
      const unsigned local = static_cast<unsigned>(item.get_local_id(0));
      const unsigned block = static_cast<unsigned>(item.get_group(0));
      const unsigned row_base = block / (NativeN / NativeBlock) * NativeBlock;
      const unsigned column_base = block % (NativeN / NativeBlock) * NativeBlock;
      const unsigned tx = local % 8, ty = local / 8;
      uint32_t* const base = shared.get_multi_ptr<sycl::access::decorated::no>().get();
      // Offsetting the shared pointer (not rebuilding it from an integer) keeps its address space for the compiler.
      uint32_t* const a_tile = static_cast<uint32_t*>(
          __builtin_assume_aligned(base + ((16 - (reinterpret_cast<uintptr_t>(base) & 15)) & 15) / 4, 16));
      uint32_t* const b_tile = a_tile + tile_words;
      Words next_a[per_item], next_b[per_item];
      uint32_t dots[4][8]{};
#pragma unroll
      for (unsigned c = 0; c < per_item; ++c) {
        const unsigned copy = local + c * NativeWorkgroup;
        next_a[c] =
            *reinterpret_cast<const Words*>(a + static_cast<size_t>(row_base + copy / 4) * NativeK + copy % 4 * 16);
        next_b[c] =
            *reinterpret_cast<const Words*>(b + static_cast<size_t>(column_base + copy / 4) * NativeK + copy % 4 * 16);
      }
#pragma unroll 1
      for (unsigned stage = 0; stage < NativeProducts * plane_stages; ++stage) {
#pragma unroll
        for (unsigned c = 0; c < per_item; ++c) {
          const unsigned copy = local + c * NativeWorkgroup, offset = copy / 4 * stride + copy % 4 * 4;
          *reinterpret_cast<Words*>(a_tile + offset) = next_a[c];
          *reinterpret_cast<Words*>(b_tile + offset) = next_b[c];
        }
        sycl::group_barrier(item.get_group());
        // Fetch the next stage's segments before this stage's dot products, so their latency overlaps the math.
        if (stage + 1 < NativeProducts * plane_stages) {
          const size_t plane = (stage + 1) / plane_stages, k = (stage + 1) % plane_stages * stage_k;
#pragma unroll
          for (unsigned c = 0; c < per_item; ++c) {
            const unsigned copy = local + c * NativeWorkgroup;
            next_a[c] = *reinterpret_cast<const Words*>(
                a + plane * NativeM * NativeK + static_cast<size_t>(row_base + copy / 4) * NativeK + k + copy % 4 * 16);
            next_b[c] = *reinterpret_cast<const Words*>(b + plane * NativeK * NativeN +
                                                        static_cast<size_t>(column_base + copy / 4) * NativeK + k +
                                                        copy % 4 * 16);
          }
        }
#pragma unroll
        for (unsigned part = 0; part < stage_k / 16; ++part) {
          Words rows[4];
#pragma unroll
          for (unsigned i = 0; i < 4; ++i)
            rows[i] = *reinterpret_cast<const Words*>(a_tile + (ty + 16 * i) * stride + part * 4);
#pragma unroll
          for (unsigned j = 0; j < 8; ++j) {
            const Words column = *reinterpret_cast<const Words*>(b_tile + (tx + 8 * j) * stride + part * 4);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
#pragma unroll
              for (unsigned word = 0; word < 4; ++word)
                dots[i][j] = mom::nvidia::dot4_s8<true>(rows[i][word], column[word], dots[i][j]);
          }
        }
        sycl::group_barrier(item.get_group());
        if ((stage + 1) % plane_stages != 0) continue;
        const uint32_t ratio = native_carry_select(stage / plane_stages, false);
        const int64_t scale = native_carry_select(stage / plane_stages, true);
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
#pragma unroll
          for (unsigned j = 0; j < 8; ++j) {
            dots[i][j] = native_carry_step(static_cast<int32_t>(dots[i][j]), ratio, scale);
          }
        }
      }
#pragma unroll
      for (unsigned i = 0; i < 4; ++i)
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
          products[static_cast<size_t>(row_base + ty + 16 * i) * NativeN + column_base + tx + 8 * j] =
              native_carry_normalize(static_cast<int32_t>(dots[i][j]));
    });
  });
}
#endif

// Dispatch exact polynomial products to the supported GPU matrix implementation.
static sycl::event native_gemm(sycl::queue& queue, NativeGemmContext& context, const int8_t* const a,
                               const int8_t* const b, NativeProduct* const products,
                               [[maybe_unused]] const unsigned groups = NativeGroups) {
#if defined(MOM_SYCL_HAS_HIP)
  return octopus_amd_gemm(queue, context.wmma, a, b, products);
#elif defined(OCTOPUS_ESIMD)
  context.dpas_width = mom::intel_matrix::dpas_width(queue.get_device());
  if (octopus_b_halves(queue.get_device())) {
    static const unsigned rotate_step = mom_env_flag("MOM_OCTOPUS_ROTATE_K").value_or(true) ? 32u : 0u;
#if defined(MOM_OCTOPUS_G10)
    if (octopus_g10(queue.get_device())) return native_gemm_g10(queue, a, b, products, rotate_step);
#endif
    constexpr size_t tiles = NativeM / NativeIntelGemmHalves::Rows * (NativeN / 16);
    return queue.submit([&](sycl::handler& handler) {
      handler.parallel_for<OctopusSyclNativeGemmIntelHalves>(sycl::range<1>(tiles),
                                                             NativeIntelGemmHalves{a, b, products, rotate_step});
    });
  }
  if (context.dpas_width == 8) return native_gemm_intel<8>(queue, a, b, products);
  return native_gemm_intel<16>(queue, a, b, products);
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (context.dp4a) return native_gemm_dp4a(queue, a, b, products, groups);
  return native_gemm_wmma(queue, a, b, products, groups);
#else
  (void)context;
  constexpr unsigned stage_k = 64;
  constexpr unsigned stages = 3;
  constexpr unsigned chunks = NativeK / stage_k;
  constexpr size_t stage_elements = NativeBlock * stage_k;
  constexpr unsigned stage_copies = stage_elements / 16;
  constexpr size_t blocks_n = NativeN / NativeBlock;
  const size_t global = static_cast<size_t>(groups / NativeBlock) * blocks_n * NativeWorkgroup;
  // A 64x64 tile doubles operand reads but keeps all weighted products in registers,
  // replacing one product buffer per plane and their weighted rereads with one normalized buffer.
  return queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<int8_t, 1> a_stages(sycl::range<1>(stages * stage_elements), handler);
    sycl::local_accessor<int8_t, 1> b_stages(sycl::range<1>(stages * stage_elements), handler);
    handler.parallel_for<OctopusSyclNativeGemm>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(NativeWorkgroup)),
        [a, b, products, a_stages, b_stages](sycl::nd_item<1> item)
            [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
      const unsigned local = static_cast<unsigned>(item.get_local_id(0));
      const unsigned lane = local & (NativeSubgroup - 1);
      const unsigned subgroup = local / NativeSubgroup;
      const unsigned block = static_cast<unsigned>(item.get_group(0));
      const unsigned block_row = block / (NativeN / NativeBlock);
      const unsigned block_column = block % (NativeN / NativeBlock);
      const unsigned row_base = block_row * NativeBlock;
      const unsigned column_base = block_column * NativeBlock;
      const unsigned warp_row = (subgroup / 2) * NativeTile, warp_column = (subgroup & 1) * NativeTile;
      int8_t* const a_shared = a_stages.get_multi_ptr<sycl::access::decorated::no>().get();
      int8_t* const b_shared = b_stages.get_multi_ptr<sycl::access::decorated::no>().get();

      auto load_stage = [&](const unsigned buffer, const unsigned chunk, const int8_t* const a_source,
                            const int8_t* const b_source) {
        int8_t* const a_destination = a_shared + buffer * stage_elements;
        int8_t* const b_destination = b_shared + buffer * stage_elements;
        const unsigned chunk_offset = chunk * stage_k;
        for (unsigned copy = local; copy < stage_copies; copy += NativeWorkgroup) {
          const unsigned byte = copy * 16;
          const unsigned line = byte / stage_k;
          const unsigned k = byte % stage_k;
          const unsigned shared = octopus_cuda_swizzle(line * stage_k + k);
          octopus_cuda_copy16(octopus_cuda_shared_address(a_destination + shared),
                              a_source + static_cast<size_t>(row_base + line) * NativeK + chunk_offset + k);
          octopus_cuda_copy16(octopus_cuda_shared_address(b_destination + shared),
                              b_source + static_cast<size_t>(column_base + line) * NativeK + chunk_offset + k);
        }
        octopus_cuda_copy_commit();
      };

      int32_t accumulators[2][4][4]{}; // the carried residues (native_carry_ratio)
#pragma unroll 1
      for (unsigned product = 0; product < NativeProducts; ++product) {
        const int8_t* const a_source = a + static_cast<size_t>(product) * NativeM * NativeK;
        const int8_t* const b_source = b + static_cast<size_t>(product) * NativeK * NativeN;
        load_stage(0, 0, a_source, b_source);
        load_stage(1, 1, a_source, b_source);
#pragma unroll 1
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
          const bool has_next = chunk + 2 < chunks;
          if (has_next) load_stage((chunk + 2) % stages, chunk + 2, a_source, b_source);
          if (has_next) octopus_cuda_copy_wait<2>();
          else if (chunk + 1 < chunks) octopus_cuda_copy_wait<1>();
          else octopus_cuda_copy_wait<0>();
          sycl::group_barrier(item.get_group());

          const int8_t* const a_stage = a_shared + (chunk % stages) * stage_elements;
          const int8_t* const b_stage = b_shared + (chunk % stages) * stage_elements;

#pragma unroll
          for (unsigned k = 0; k < stage_k; k += 32) {
            uint32_t a_fragments[2][4], b_fragments[4][2];
#pragma unroll
            for (unsigned row = 0; row < 2; ++row) {
              // ldmatrix.x4 takes one row address from each eight-lane matrix group. The four
              // matrices are A's top-left, bottom-left, top-right, and bottom-right quadrants.
              const unsigned matrix = lane >> 3;
              const unsigned logical =
                  (warp_row + row * 16 + (lane & 7U) + (matrix & 1U) * 8) * stage_k + k + (matrix >> 1) * 16;
              octopus_cuda_load_matrix_a(a_fragments[row],
                                         octopus_cuda_shared_address(a_stage + octopus_cuda_swizzle(logical)));
            }
#pragma unroll
            for (unsigned column = 0; column < 4; ++column) {
              // x2 consumes rows from lanes 0..15; mirror those addresses into the upper lanes
              // so every supported PTX target sees valid pointers.
              const unsigned address_lane = lane & 15U;
              const unsigned logical =
                  (warp_column + column * 8 + (address_lane & 7U)) * stage_k + k + (address_lane >> 3) * 16;
              octopus_cuda_load_matrix_b(b_fragments[column],
                                         octopus_cuda_shared_address(b_stage + octopus_cuda_swizzle(logical)));
            }
#pragma unroll
            for (unsigned column = 0; column < 4; ++column) {
#pragma unroll
              for (unsigned row = 0; row < 2; ++row)
                octopus_cuda_mma(accumulators[row][column], a_fragments[row], b_fragments[column]);
            }
          }
          sycl::group_barrier(item.get_group());
        }

        const uint32_t ratio = static_cast<uint32_t>(native_carry_select(product, false));
        const int64_t scale = native_carry_select(product, true);
#pragma unroll
        for (unsigned row = 0; row < 2; ++row) {
#pragma unroll
          for (unsigned column = 0; column < 4; ++column) {
#pragma unroll
            for (unsigned value = 0; value < 4; ++value) {
              int32_t& x = accumulators[row][column][value];
              x = native_carry_step(x, ratio, scale);
            }
          }
        }
        sycl::group_barrier(item.get_group());
      }

#pragma unroll
      for (unsigned row = 0; row < 2; ++row) {
#pragma unroll
        for (unsigned column = 0; column < 4; ++column) {
          int32_t normalized[4];
#pragma unroll
          for (unsigned value = 0; value < 4; ++value)
            normalized[value] = native_carry_normalize(accumulators[row][column][value]);
          int32_t* const destination = products +
                                       static_cast<size_t>(row_base + warp_row + row * 16 + (lane >> 2)) * NativeN +
                                       column_base + warp_column + column * 8 + (lane & 3U) * 2;
          octopus_cuda_store2(destination, normalized[0], normalized[1]);
          octopus_cuda_store2(destination + 8 * NativeN, normalized[2], normalized[3]);
        }
      }
#else
      (void)item;
      (void)a;
      (void)b;
      (void)products;
      (void)a_stages;
      (void)b_stages;
#endif
    });
  });
#endif
}

#if !defined(OCTOPUS_ESIMD)
// NVIDIA finish walks: the default walk, the coalesced walk with whole-sector page loads (Turing and
// octopus_coalesced_walk) and the wide walk with 16-lane teams and evict-first loads (AdaptiveCpp worker,
// octopus_pair_walk).
enum class FinishWalk { Default, Coalesced, Pair };

// Consume polynomial products, mix the DAG, and test only nonces in the requested range. Other targets than NVIDIA
// ignore Walk.
template <FinishWalk Walk>
static sycl::event native_finish(sycl::queue& queue, const uint8_t* const header, const uint32_t* const dag,
                                 const FastModData page_mod, const NativeProduct* const products, const uint64_t start,
                                 const uint32_t count, const uint8_t* const target, Result* const result,
                                 const bool is_test, const unsigned groups = NativeGroups) {
  const size_t global = static_cast<size_t>(groups / 4) * NativeWorkgroup;
  return queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<uint32_t, 1> polynomial(sycl::range<1>(NativeFinishSubgroups * NativeFinishPolynomial),
                                                 handler);
    const sycl::nd_range<1> range{sycl::range<1>(global), sycl::range<1>(NativeWorkgroup)};
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    // The page modulus is a job constant. AdaptiveCpp folds it into the kernel only at adaptivity level 2 and when
    // its app DB holds that variant; otherwise the generic kernel runs 9% slower on the RX 9060 XT (29.9 against
    // 32.7 MH/s). Requesting the specialization makes every run take the folded kernel.
    const sycl::specialized<FastModData> page_mod_arg{page_mod};
#else
    const FastModData page_mod_arg = page_mod;
#endif
    auto finish_kernel =
        [header, dag, page_mod_arg, products, start, count, target, result, is_test, polynomial](sycl::nd_item<1> item)
            [[sycl::reqd_sub_group_size(NativeFinishSubgroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const FastModData page_mod = page_mod_arg;
      const unsigned local = static_cast<unsigned>(item.get_local_id(0));
      const unsigned lane = local & (NativeFinishSubgroup - 1);
      const unsigned subgroup_index = local / NativeFinishSubgroup;
      const unsigned nonce_index = static_cast<unsigned>(item.get_group(0)) * NativeWorkgroup + local;
      const unsigned group = nonce_index / NativeSubgroup, group_lane = nonce_index & (NativeSubgroup - 1);
      const uint64_t nonce = (start & ~31ULL) + nonce_index;
      const size_t polynomial_base = static_cast<size_t>(subgroup_index) * NativeFinishPolynomial;
      uint64_t polynomial_hash = 0;
#pragma unroll
      for (unsigned point = 0; point < NativeSubgroup; ++point) {
        const uint32_t value = native_field_value(products, group, group_lane + point * NativeSubgroup);
        polynomial[polynomial_base + point * NativeFinishSubgroup + lane] = value;
        polynomial_hash = fnv64(polynomial_hash, value);
      }
      const sycl::sub_group subgroup = item.get_sub_group();
      sycl::group_barrier(subgroup);

      uint32_t seed[CACHE_NODE_WORDS];
      keccak512Header(header, polynomial_hash, seed);
      sycl::group_barrier(subgroup);

#if defined(MOM_SYCL_HAS_HIP)
      const unsigned team_base = lane & ~15U, team_lane = lane & 15U;
      const unsigned mix_part = team_lane & 3U;
      uint32_t final_mix[8]{};
      for (unsigned first = 0; first < 16; first += NativeParallel) {
        uint32_t mix[NativeParallel][4], initial[NativeParallel];
        for (unsigned parallel = 0; parallel < NativeParallel; ++parallel) {
          const unsigned source = team_base + first + parallel;
          initial[parallel] = mom_select_from_group(subgroup, seed[0], source);
#pragma unroll
          for (unsigned part = 0; part < 4; ++part) {
#pragma unroll
            for (unsigned word = 0; word < 4; ++word) {
              const uint32_t selected = mom_select_from_group(subgroup, seed[part * 4 + word], source);
              if (mix_part == part) mix[parallel][word] = selected;
            }
          }
        }

        for (unsigned access = 0; access < ACCESSES; access += 4) {
          const unsigned address_lane = team_base + access / 4;
          for (unsigned step = 0; step < 4; ++step) {
#pragma unroll
            for (unsigned parallel = 0; parallel < NativeParallel; ++parallel) {
              const unsigned hash_lane = team_base + first + parallel;
              const uint32_t polynomial_value =
                  polynomial[polynomial_base + (access + step) * NativeFinishSubgroup + hash_lane];
              uint32_t page = fast_mod_dev(
                  fnv_dev(initial[parallel] ^ (access + step) ^ polynomial_value, mix[parallel][step]), page_mod);
              page = mom_select_from_group(subgroup, page, address_lane);
              const size_t dag_offset = static_cast<size_t>(page) * PAGE_WORDS + static_cast<size_t>(team_lane) * 4;
#pragma unroll
              for (unsigned word = 0; word < 4; ++word)
                mix[parallel][word] = fnv_dev(mix[parallel][word], dag[dag_offset + word]);
            }
          }
        }

#pragma unroll
        for (unsigned parallel = 0; parallel < NativeParallel; ++parallel) {
          uint32_t reduced = fnv_dev(mix[parallel][0], mix[parallel][1]);
          reduced = fnv_dev(reduced, mix[parallel][2]);
          reduced = fnv_dev(reduced, mix[parallel][3]);
          const unsigned hash_lane = team_base + first + parallel;
#pragma unroll
          for (unsigned word = 0; word < 8; ++word) {
            const uint32_t compressed = fnv_dev(mom_select_from_group(subgroup, reduced, team_base + word),
                                                mom_select_from_group(subgroup, reduced, team_base + 8 + word));
            if (lane == hash_lane) final_mix[word] = compressed;
          }
        }
      }
#else
      // NVIDIA's four-lane teams keep eight independent DAG pages in flight per warp while
      // only one lane computes each page index. The old 16-lane layout repeated that arithmetic
      // for four hashes on every lane. Reuse the polynomial scratch for the compressed mix so
      // the larger per-lane page slice does not extend another array across the DAG loop.
      constexpr unsigned DagTeam = 4;
      constexpr unsigned HashesPerBatch = NativeFinishSubgroup / DagTeam;
      constexpr unsigned MixWordsPerLane = PAGE_WORDS / DagTeam;
      const unsigned team_base = lane & ~(DagTeam - 1), team_lane = lane & (DagTeam - 1);
      const unsigned team_index = lane / DagTeam;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      if constexpr (Walk == FinishWalk::Pair) {
        // SM 7.0's walk: 16-lane teams, so one warp load fetches two whole pages (lane t reads bytes 16t..16t+15 and
        // holds mix words 4t..4t+3) where four-lane teams split each page into four row requests. Every lane computes
        // each hash's page from its own word and the owner of mix word `access` (lane access / 4) supplies it. Tesla
        // V100 at 300 W against four-lane teams with two hashes each: 49.97 -> 67.26 MH/s, now at the power cap. Eight
        // hashes per team walked faster alone (104.2 against 97.7 MH/s) but matched four in the pipeline at 9 W more.
        static_assert(ACCESSES == 32 && PAGE_WORDS == 64 && CACHE_NODE_WORDS == 16 && NativeFinishSubgroup == 32,
                      "the wide walk hard-codes 32 accesses, 64-word pages and two 16-lane teams");
        constexpr unsigned WideHashes = 4; // hashes a team walks at once
        const unsigned wide_base = lane & ~15U, wide_lane = lane & 15U;
        for (unsigned first = 0; first < 16; first += WideHashes) {
          unsigned sources[WideHashes];
          uint32_t initials[WideHashes], mix[WideHashes][4];
#pragma unroll
          for (unsigned hash = 0; hash < WideHashes; ++hash) {
            sources[hash] = wide_base + first + hash;
            initials[hash] = mom_select_from_group(subgroup, seed[0], sources[hash]);
            // Mix word 4t + w starts as seed word 4 (t % 4) + w.
#pragma unroll
            for (unsigned part = 0; part < 4; ++part)
#pragma unroll
              for (unsigned word = 0; word < 4; ++word) {
                const uint32_t selected = mom_select_from_group(subgroup, seed[part * 4 + word], sources[hash]);
                if ((wide_lane & 3U) == part) mix[hash][word] = selected;
              }
          }
#pragma clang loop unroll(full)
          for (unsigned access = 0; access < ACCESSES; ++access) {
            uint32_t values[WideHashes][4];
#pragma unroll
            for (unsigned hash = 0; hash < WideHashes; ++hash) {
              const uint32_t polynomial_value =
                  polynomial[polynomial_base + access * NativeFinishSubgroup + sources[hash]];
              const uint32_t own = fast_mod_dev(
                  fnv_dev(initials[hash] ^ access ^ polynomial_value, mix[hash][access & 3]), page_mod);
              const uint32_t page = mom_select_from_group(subgroup, own, wide_base + access / 4);
              octopus_acpp_stream_load4(values[hash], dag + static_cast<size_t>(page) * PAGE_WORDS + wide_lane * 4);
            }
#pragma unroll
            for (unsigned hash = 0; hash < WideHashes; ++hash)
#pragma unroll
              for (unsigned word = 0; word < 4; ++word) mix[hash][word] = fnv_dev(mix[hash][word], values[hash][word]);
          }
#pragma unroll
          for (unsigned hash = 0; hash < WideHashes; ++hash) {
            // Lane t reduces group t; compressed word c folds groups c and c + 8.
            const uint32_t reduced =
                fnv_dev(fnv_dev(fnv_dev(mix[hash][0], mix[hash][1]), mix[hash][2]), mix[hash][3]);
            const uint32_t upper = mom_select_from_group(subgroup, reduced, wide_base + ((wide_lane + 8) & 15U));
            if (wide_lane < 8)
              polynomial[polynomial_base + wide_lane * NativeFinishSubgroup + sources[hash]] = fnv_dev(reduced, upper);
          }
        }
      } else
#endif
      for (unsigned first = 0; first < NativeFinishSubgroup; first += HashesPerBatch) {
        const unsigned source = first + team_index;
        const uint32_t initial = mom_select_from_group(subgroup, seed[0], source);
        if constexpr (Walk == FinishWalk::Coalesced) {
          // Lane t of a team reads bytes 16t..16t+15 of each of a page's four 64-byte rows, so a team's four loads of
          // one row fill two whole 32-byte sectors (the default slices touch half of each of four sectors). Lane t
          // holds the mix's four-word groups t, t+4, t+8 and t+12 as register rows 0-3. Every index is a constant,
          // which keeps the mix out of local memory, and an access needs one shuffle: all four lanes compute the page.
          static_assert(ACCESSES == 32 && DagTeam == 4 && PAGE_WORDS == 64 && CACHE_NODE_WORDS == 16,
                        "the walk hard-codes 32 accesses, four-lane teams and 16-word seed groups");
          uint32_t mix[MixWordsPerLane];
#pragma unroll
          for (unsigned word = 0; word < 4; ++word) {
            uint32_t value = 0;
#pragma unroll
            for (unsigned owner = 0; owner < DagTeam; ++owner) {
              const uint32_t selected = mom_select_from_group(subgroup, seed[owner * 4 + word], source);
              if (team_lane == owner) value = selected;
            }
            // Mix word 16r + 4t + w starts as seed word 4t + w in every row r.
#pragma unroll
            for (unsigned row = 0; row < 4; ++row) mix[row * 4 + word] = value;
          }
          for (unsigned half = 0; half < ACCESSES / 16; ++half) {
#pragma unroll
            for (unsigned step = 0; step < 16; ++step) {
              const unsigned access = half * 16 + step;
              // Mix word `access` is word step % 4 of group access / 4: lane step / 4, register row `half`.
              const uint32_t owned = half ? mix[4 + (step & 3)] : mix[step & 3];
              const uint32_t address_mix = mom_select_from_group(subgroup, owned, team_base + step / 4);
              const uint32_t polynomial_value = polynomial[polynomial_base + access * NativeFinishSubgroup + source];
              const uint32_t page = fast_mod_dev(fnv_dev(initial ^ access ^ polynomial_value, address_mix), page_mod);
              const uint32_t* const words = dag + static_cast<size_t>(page) * PAGE_WORDS + team_lane * 4;
#pragma unroll
              for (unsigned row = 0; row < 4; ++row) {
                uint32_t values[4];
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
                octopus_cuda_load4(values, words + row * 16);
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
                octopus_acpp_stream_load4(values, words + row * 16);
#else
                for (unsigned word = 0; word < 4; ++word) values[word] = words[row * 16 + word];
#endif
#pragma unroll
                for (unsigned word = 0; word < 4; ++word)
                  mix[row * 4 + word] = fnv_dev(mix[row * 4 + word], values[word]);
              }
            }
          }
          uint32_t reduced[4];
#pragma unroll
          for (unsigned row = 0; row < 4; ++row)
            reduced[row] =
                fnv_dev(fnv_dev(fnv_dev(mix[row * 4], mix[row * 4 + 1]), mix[row * 4 + 2]), mix[row * 4 + 3]);
          // Compressed word c folds groups c and c + 8: this lane owns words t (rows 0, 2) and t + 4 (rows 1, 3).
          polynomial[polynomial_base + team_lane * NativeFinishSubgroup + source] = fnv_dev(reduced[0], reduced[2]);
          polynomial[polynomial_base + (team_lane + 4) * NativeFinishSubgroup + source] =
              fnv_dev(reduced[1], reduced[3]);
          continue;
        }
        uint32_t mix[MixWordsPerLane];
#pragma unroll
        for (unsigned word = 0; word < MixWordsPerLane; ++word)
          mix[word] = mom_select_from_group(subgroup, seed[word], source);

        for (unsigned access = 0; access < ACCESSES; ++access) {
          const uint32_t address_mix = mom_select_from_group(subgroup, mix[access & (MixWordsPerLane - 1)],
                                                             team_base + access / MixWordsPerLane);
          uint32_t page = 0;
          if (team_lane == 0) {
            const uint32_t polynomial_value = polynomial[polynomial_base + access * NativeFinishSubgroup + source];
            page = fast_mod_dev(fnv_dev(initial ^ access ^ polynomial_value, address_mix), page_mod);
          }
          page = mom_select_from_group(subgroup, page, team_base);
          const size_t dag_offset =
              static_cast<size_t>(page) * PAGE_WORDS + static_cast<size_t>(team_lane) * MixWordsPerLane;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
          // DAG offsets advance in 16-byte units. Vector loads avoid scalar lowering, and the
          // one-pass random pages are marked evict-first instead of displacing reusable L1 data.
#pragma unroll
          for (unsigned first_word = 0; first_word < MixWordsPerLane; first_word += 4) {
            uint32_t values[4];
            octopus_cuda_load4(values, dag + dag_offset + first_word);
#pragma unroll
            for (unsigned word = 0; word < 4; ++word)
              mix[first_word + word] = fnv_dev(mix[first_word + word], values[word]);
          }
#else
#pragma unroll
          for (unsigned word = 0; word < MixWordsPerLane; ++word)
            mix[word] = fnv_dev(mix[word], dag[dag_offset + word]);
#endif
        }

        uint32_t reduced[MixWordsPerLane / 4];
#pragma unroll
        for (unsigned word = 0; word < MixWordsPerLane / 4; ++word)
          reduced[word] =
              fnv_dev(fnv_dev(fnv_dev(mix[word * 4], mix[word * 4 + 1]), mix[word * 4 + 2]), mix[word * 4 + 3]);
#pragma unroll
        for (unsigned word = 0; word < MixWordsPerLane / 4; ++word) {
          const unsigned half = team_lane & 1U;
          const uint32_t left = mom_select_from_group(subgroup, reduced[word], team_base + half);
          const uint32_t right = mom_select_from_group(subgroup, reduced[word], team_base + half + 2);
          if (team_lane < 2) {
            const unsigned compressed_word = half * (MixWordsPerLane / 4) + word;
            polynomial[polynomial_base + compressed_word * NativeFinishSubgroup + source] = fnv_dev(left, right);
          }
        }
      }
      sycl::group_barrier(subgroup);
      uint32_t final_mix[8];
#pragma unroll
      for (unsigned word = 0; word < 8; ++word)
        final_mix[word] = polynomial[polynomial_base + word * NativeFinishSubgroup + lane];
#endif

      uint8_t output[HASH_LEN];
      keccak256SeedMix(seed, final_mix, output);
      const bool active = nonce >= start && nonce - start < count;
      if (active && (is_test ? nonce == start : mom_meets_target_be(output, target)))
        mom_store_pow_hit(result, nonce, output);
    };
    // The default walk keeps its kernel name, so its device image is the one of earlier builds.
    using Name = std::conditional_t<Walk == FinishWalk::Default, OctopusSyclNativeFinish,
                                    std::conditional_t<Walk == FinishWalk::Coalesced, OctopusSyclNativeFinishCoalesced,
                                                       OctopusSyclNativeFinishPair>>;
    handler.parallel_for<Name>(range, finish_kernel);
  });
}
#endif

#include "esimd-finish.inc"

} // namespace

// Groups per pipeline launch. HIP and Intel launch the whole buffer. On NVIDIA the three slots overlap only while
// their finish kernels fit the card together: that kernel keeps five 128-thread blocks (four groups each) resident
// per SM, so the launch is sized to a third of that capacity, as a power of two the 64-row GEMM blocks divide.
// RTX 5060 Ti (36 SMs), groups x slots: 128x3 45.54, 256x3 50.61, 256x4 49.50, 384x3 45.76, 512x2 47.78, 512x3 48.49,
// 512x4 45.66, 1024x3 45.62, 2048x3 43.13, 8192x3 42.06 MH/s. Cards with more SMs keep larger launches.
inline unsigned native_groups([[maybe_unused]] const sycl::device& device, [[maybe_unused]] const bool dp4a) {
#if defined(MOM_SYCL_HAS_HIP) || defined(OCTOPUS_ESIMD)
  return NativeGroups;
#else
  if (!mom_is_cuda(device)) return NativeGroups;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // The SM 6.1 DP4A route runs one slot, so its GEMM grid sizes the launch instead: each 64 groups are NativeN / 64
  // blocks, NativeDp4aResidentPerSm of them resident per SM. Launch the most 64-group rows one wave holds, at least
  // one. GTX 1080 Ti (28 SMs, 84 resident): 320 groups (80 blocks) 22.42 MH/s, GEMM alone 60.1, against 256 (64
  // blocks) 19.63 and 50.7, 384 (96 blocks, two waves) 17.70 and 448 10.63; shares at the live batch +12.6 %.
  // GTX 1070 (15 SMs, 45 resident, epoch 180): 128 groups 10.73, 192 10.61, 256 7.29, 320 7.48.
  if (dp4a) {
    const unsigned rows = device.get_info<sycl::info::device::max_compute_units>() * NativeDp4aResidentPerSm /
                          (NativeN / NativeBlock);
    return std::clamp(rows, 1u, NativeGroups / NativeBlock) * NativeBlock;
  }
#endif
  const unsigned fitting = device.get_info<sycl::info::device::max_compute_units>() * 5U * 4U / NativeSlots;
  unsigned groups = 256;
  // Round to the nearest power of two on a log scale: double while the next size is closer than this one.
  while (groups < NativeGroups && static_cast<uint64_t>(fitting) * fitting >= 2ULL * groups * groups) groups *= 2;
  return groups;
#endif
}

class OctopusSyclNativeSearch {
  // Both the persistent walk and each pipeline slot can carry one batch while returning the other.
  struct ResultBanks {
    Result* dev_results = nullptr;
    Result* host_results = nullptr;

    void release(sycl::queue* queue) noexcept {
      free_usm(host_results, queue);
      free_usm(dev_results, queue);
    }
  };

  struct Slot : ResultBanks {
    int8_t* a = nullptr;
    NativeProduct* products = nullptr;
    std::unique_ptr<sycl::queue> queue;
  };

  struct Carry {
    bool active = false, amd_walk = false, benchmark = false;
    unsigned generation = 0, active_slots = 0, bank = 0, chunk_index = 0;
    uint32_t epoch = 0, count = 0, carried_count = 0;
    uint64_t start = 0, points_version = 0;
    std::array<uint8_t, HASH_LEN> header{}, target{};
    std::array<sycl::event, NativeSlots> slot_events{};
    sycl::event walk_event{};
  };

  int8_t* b_ = nullptr;
#if defined(MOM_SYCL_HAS_HIP)
  int32_t* walk_c_ = nullptr; // persistent walk: OctopusAmdWmma::walk_words() per workgroup
  ResultBanks walk_;
  bool walk_carry_checked_ = false;
#endif
  std::array<Slot, NativeSlots> slots_{};
  NativeGemmContext gemm_;
  sycl::queue* base_queue_ = nullptr;
  std::pair<uint64_t, unsigned> b_version_{~uint64_t(0), 0u}; // points, layout: bit 0 Toom-3 planes, bit 1 split columns
  bool ready_ = false, slot_carry_checked_ = false;
  unsigned groups_ = NativeGroups, slot_count_ = NativeSlots;
  Carry carry_{};

  static void merge_hits(Result& dst, const Result& src) noexcept {
    const uint32_t take = std::min<uint32_t>(src.count, GPU_MAX_HITS);
    for (uint32_t i = 0; i < take && dst.count < GPU_MAX_HITS; ++i) {
      const uint32_t slot = dst.count++;
      dst.nonce[slot] = src.nonce[i];
      std::memcpy(dst.hash[slot], src.hash[i], HASH_LEN);
    }
  }

  void record_carry(const bool amd_walk, const unsigned generation, const uint32_t epoch,
                    const uint8_t* const host_header, const uint8_t* const host_target, const uint64_t points_version,
                    const uint64_t start, const uint32_t count, const uint32_t carried_count, const unsigned bank,
                    const unsigned active_slots, const unsigned chunk_index, const bool is_benchmark) noexcept {
    carry_.active = true;
    carry_.amd_walk = amd_walk;
    carry_.benchmark = is_benchmark;
    carry_.generation = generation;
    carry_.active_slots = active_slots;
    carry_.bank = bank;
    carry_.chunk_index = chunk_index;
    carry_.epoch = epoch;
    carry_.count = count;
    carry_.carried_count = carried_count;
    carry_.start = start;
    carry_.points_version = points_version;
    std::memcpy(carry_.header.data(), host_header, HASH_LEN);
    std::memcpy(carry_.target.data(), host_target, HASH_LEN);
  }

  // Initialize the selected native GEMM resources; unsupported hardware leaves the portable path available.
  bool ensure(sycl::queue& base) {
    if (ready_) return true;
    base_queue_ = &base;
    // Interop/JIT exceptions must propagate before the allocation-only fallback boundary.
    if (!gemm_.ensure(base)) return false;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP)
    groups_ = native_groups(base.get_device(), gemm_.dp4a);
    // The DP4A GEMM and the walk both stream from DRAM on SM 6.1; overlapping batches only adds interference there.
    slot_count_ = gemm_.dp4a ? 1 : NativeSlots;
#else
    groups_ = native_groups(base.get_device(), false);
#endif
    try {
      for (Slot& slot : slots_) {
        slot.queue = std::make_unique<sycl::queue>(base.get_context(), base.get_device(),
                                                   sycl::property_list{sycl::property::queue::in_order{}});
      }
      b_ = sycl::malloc_device<int8_t>(static_cast<size_t>(NativeProducts) * NativeK * NativeN, base);
      if (!b_) return false;
      for (Slot& slot : slots_) {
        slot.a = sycl::malloc_device<int8_t>(static_cast<size_t>(NativeProducts) * NativeM * NativeK, base);
        slot.products = sycl::aligned_alloc_device<NativeProduct>(8, static_cast<size_t>(NativeM) * NativeN, base);
        if (!slot.a || !slot.products) return false;
      }
#if defined(MOM_SYCL_HAS_HIP)
      if (const size_t walk_words = gemm_.wmma.walk_words()) {
        walk_c_ = sycl::malloc_device<int32_t>(static_cast<size_t>(gemm_.wmma.units) * walk_words, base);
        if (!walk_c_) return false;
      }
#endif
      ready_ = true;
      return true;
    } catch (...) { return false; }
  }

  // Both allocation rollback and final teardown must try every pointer, even
  // when the runtime rejects one free. Rollback uses the allocating queue.
  template <typename T> static void free_usm(T*& pointer, sycl::queue* queue) noexcept {
    if (queue && pointer) {
      try {
        sycl::free(pointer, *queue);
      } catch (...) {}
    }
    pointer = nullptr;
  }

  // Probe once per route. Allocate two banks for each active queue, rolling back the whole set on
  // failure. With at least one queue, the first device pointer then records success for later calls.
  template <typename Bank>
  static bool ensure_carry(sycl::queue& base, bool& checked, Bank* banks, unsigned count) noexcept {
    if (checked) return banks[0].dev_results != nullptr;
    checked = true;
    unsigned allocated = 0;
    try {
      for (; allocated < count; ++allocated) {
        ResultBanks& pair = banks[allocated];
        pair.dev_results = sycl::malloc_device<Result>(2, base);
        pair.host_results = sycl::malloc_host<Result>(2, base);
        if (!pair.dev_results || !pair.host_results) break;
      }
    } catch (...) {}
    if (allocated == count) return true;
    for (unsigned i = 0; i < count; ++i) {
      free_usm(banks[i].dev_results, &base);
      free_usm(banks[i].host_results, &base);
    }
    return false;
  }

  // The five-plane persistent walk and its six-plane fallback share the buffer with different encodings.
  void prepare_b(sycl::queue& base, const uint32_t* const points, const uint64_t points_version,
                 const bool toom = false, const bool split = false) {
    const std::pair version{points_version, (toom ? 1u : 0u) | (split ? 2u : 0u)};
    if (b_version_ == version) return;
#if defined(MOM_SYCL_HAS_HIP)
    sycl_wait_and_throw(toom ? native_make_b<true>(base, points, b_, split) : native_make_b(base, points, b_, split),
                        base.get_device());
#elif defined(OCTOPUS_ESIMD)
    sycl_wait_and_throw(native_make_b(base, points, b_, octopus_b_halves(base.get_device())), base.get_device());
#else
    sycl_wait_and_throw(native_make_b(base, points, b_), base.get_device());
#endif
    b_version_ = version;
  }

public:
  ~OctopusSyclNativeSearch() { release(); }

  bool has_carry() const noexcept { return carry_.active; }

  bool matches_carry(const unsigned generation, const uint32_t epoch, const uint8_t* const host_header,
                     const uint8_t* const host_target, const uint64_t start, const uint32_t count, const bool is_test,
                     const bool is_benchmark, const bool scalar) const noexcept {
    return carry_.active && !is_test && !scalar && host_header && host_target && carry_.generation == generation &&
           carry_.epoch == epoch && carry_.start == start && carry_.count == count &&
           carry_.benchmark == is_benchmark && std::memcmp(carry_.header.data(), host_header, HASH_LEN) == 0 &&
           std::memcmp(carry_.target.data(), host_target, HASH_LEN) == 0;
  }

  void drain(const sycl::device& device) {
    if (!carry_.active) return;
    Carry pending = std::exchange(carry_, Carry{});
    try {
      if (pending.amd_walk) {
        sycl_wait_and_throw(pending.walk_event, device);
      } else {
        for (unsigned slot = 0; slot < pending.active_slots; ++slot)
          sycl_wait_and_throw(pending.slot_events[slot], device);
      }
    } catch (...) {
      release();
      throw;
    }
  }

  void drain_generation(const unsigned generation, const sycl::device& device) {
    if (carry_.active && carry_.generation == generation) drain(device);
  }

  // Drain base/slot queues before freeing shared planes and each pipelined slot.
  void release() noexcept {
    const auto drain_queue = [](auto* const queue) {
      if (queue) try {
          queue->wait_and_throw();
        } catch (...) {}
    };
    carry_ = Carry{};
    for (Slot& slot : slots_) drain_queue(slot.queue.get());
    drain_queue(base_queue_);
    for (Slot& slot : slots_) {
      slot.release(base_queue_);
      free_usm(slot.products, base_queue_);
      free_usm(slot.a, base_queue_);
      slot.queue.reset();
    }
    free_usm(b_, base_queue_);
#if defined(MOM_SYCL_HAS_HIP)
    walk_.release(base_queue_);
    free_usm(walk_c_, base_queue_);
    walk_carry_checked_ = false;
#endif
    base_queue_ = nullptr;
    b_version_ = {~uint64_t(0), 0u};
    ready_ = slot_carry_checked_ = false;
  }

  // Pipeline requested nonce groups through coefficient generation, GEMM, and final DAG mixing.
  bool search(sycl::queue& base, const uint8_t* const header, const uint32_t* const dag, const FastModData page_mod,
              const uint32_t* const points, const uint64_t points_version, const uint64_t start, const uint32_t count,
              const uint8_t* const target, Result* const result, const bool is_test, const unsigned generation = 0,
              const uint32_t epoch = 0, const uint8_t* const host_header = nullptr,
              const uint8_t* const host_target = nullptr, const bool has_next = false, const uint64_t next_start = 0,
              const bool is_benchmark = false, Result* const host_result = nullptr) try {
    if (!ensure(base)) {
      release();
      return false;
    }
    // Preparation and search submit work; a failure must abort instead of retrying that queue.
    const unsigned search_count = is_test ? 1u : count;
    // Defense-in-depth: never adopt a carry if caller/version/range diverges, and drain before touching B.
    Result& out = host_result ? *host_result : *result;
    if (carry_.active && (is_test || carry_.points_version != points_version || carry_.start != start ||
                          carry_.count != search_count)) {
      drain(base.get_device());
      *result = Result{};
    }
    static const bool carry_enabled = mom_env_flag("MOM_OCTOPUS_CARRY").value_or(true);
#if defined(MOM_SYCL_HAS_HIP)
    // gfx12, gfx11 and packed-dot GPUs: one persistent kernel walks the DAG for one batch while its WMMAs or dot
    // products evaluate the next batch's polynomials in the walk's load latency. RX 9060 XT Linux: 32.84 -> 36.31 MH/s.
    // RX 7900 XT (gfx11): 61.73 -> 63.26 MH/s. Radeon Pro W6800 (packed dot products, bound by its fixed 213 W cap):
    // 33.2 -> 34.6-36.2 MH/s. MOM_OCTOPUS_AMD_WALK=0 keeps the three-kernel pipeline below.
    static const bool walk = mom_env_flag("MOM_OCTOPUS_AMD_WALK").value_or(true);
    const bool persistent = walk && gemm_.wmma.ensure_walk(page_mod.divisor);
    if (carry_.active && carry_.amd_walk != persistent) {
      drain(base.get_device());
      *result = Result{};
    }
    prepare_b(base, points, points_version, persistent && gemm_.wmma.walk_toom, persistent && gemm_.wmma.walk_split);
    if (persistent) {
#if defined(_WIN32)
      constexpr unsigned CarryIters = 4u;
#else
      constexpr unsigned CarryIters = 2u;
#endif
      const uint64_t head_span =
          static_cast<uint64_t>(CarryIters) * gemm_.wmma.units * OctopusAmdWmma::WalkRows * 32ULL;
      const bool adopted = carry_.active && carry_.amd_walk;
      const bool can_carry_next = carry_enabled && !is_test && !gemm_.wmma.walk_split && has_next && host_header &&
                                  host_target && head_span > 0 &&
                                  static_cast<uint64_t>(search_count) >= 2 * head_span &&
                                  ensure_carry(base, walk_carry_checked_, &walk_, 1);
      if (!adopted && !can_carry_next) {
        sycl_wait_and_throw(octopus_amd_walk(base, gemm_.wmma, header, dag, b_, walk_c_, start, search_count, target,
                                             result, is_test ? 1u : 0u, 0),
                            base.get_device());
        if (host_result) *host_result = *result;
        return true;
      }
      const unsigned cur = adopted ? carry_.bank : 0u;
      const uint32_t body_offset = adopted ? carry_.carried_count : 0u;
      carry_.active = false;
      [[maybe_unused]] sycl::event zero_cur, body_ev, zero_next;
      if (!adopted) zero_cur = base.memset(&walk_.dev_results[cur].count, 0, sizeof(uint32_t));
      const uint32_t body_flags = (adopted ? 2u : 0u) | (can_carry_next ? 4u : 0u);
      body_ev =
          octopus_amd_walk(base, gemm_.wmma, header, dag, b_, walk_c_, start + body_offset, search_count - body_offset,
                           target, &walk_.dev_results[cur], body_flags, can_carry_next ? (next_start & ~31ULL) : 0ULL);
      const sycl::event wait_ev = base.memcpy(&walk_.host_results[cur], &walk_.dev_results[cur], sizeof(Result));
      if (can_carry_next) {
        const unsigned next_bank = cur ^ 1u;
        const uint64_t next_split = (next_start & ~31ULL) + head_span;
        const uint32_t next_head_count = static_cast<uint32_t>(next_split - next_start);
        zero_next = base.memset(&walk_.dev_results[next_bank].count, 0, sizeof(uint32_t));
        carry_.walk_event = octopus_amd_walk(base, gemm_.wmma, header, dag, b_, walk_c_, next_start, next_head_count,
                                             target, &walk_.dev_results[next_bank], 2u | 4u, next_split);
        record_carry(true, generation, epoch, host_header, host_target, points_version, next_start, search_count,
                     next_head_count, next_bank, 0, 0, is_benchmark);
      }
      sycl_wait_and_throw(wait_ev, base.get_device());
      out.count = 0;
      merge_hits(out, walk_.host_results[cur]);
      return true;
    }
#else
    prepare_b(base, points, points_version);
#endif
#if defined(OCTOPUS_ESIMD)
    // One persistent kernel walks the DAG for one batch and computes the next batch's products between a step's page
    // loads and their use. B580 Linux: 44.31 -> 47.43 MH/s.
    if (octopus_intel_walk(base.get_device())) {
      sycl_wait_and_throw(
          native_walk_esimd(*slots_[0].queue, header, dag, page_mod, b_, start, search_count, target, result, is_test),
          base.get_device());
      if (host_result) *host_result = *result;
      return true;
    }
#endif
#if defined(OCTOPUS_ESIMD)
    const bool alchemist = mom_is_linux_alchemist(base.get_device());
    // Every Intel ESIMD device takes the ESIMD make_a (A770 22.2 -> 1.86 ms per 4M nonces; B580 Linux +0.8 %);
    // MOM_OCTOPUS_ESIMD_MAKE_A=0 restores the per-lane kernel.
    static const bool esimd_make_a = mom_env_flag("MOM_OCTOPUS_ESIMD_MAKE_A").value_or(true);
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_HIP)
    const auto finish = !gemm_.coalesced_walk ? native_finish<FinishWalk::Default>
                        : gemm_.turing        ? native_finish<FinishWalk::Coalesced>
                                              : native_finish<FinishWalk::Pair>;
#elif defined(MOM_SYCL_HAS_CUDA)
    const auto finish =
        gemm_.coalesced_walk ? native_finish<FinishWalk::Coalesced> : native_finish<FinishWalk::Default>;
#else
    const auto finish = native_finish<FinishWalk::Default>;
#endif
#if !defined(OCTOPUS_ESIMD)
#if defined(_WIN32)
    const unsigned carry_chunks = 2u * slot_count_;
#else
    const unsigned carry_chunks = slot_count_;
#endif
    const uint64_t chunk_span = static_cast<uint64_t>(groups_) * NativeSubgroup;
    const bool adopted = carry_.active && !carry_.amd_walk;
    const bool can_carry_next = carry_enabled && !is_test && has_next && host_header && host_target &&
                                static_cast<uint64_t>(search_count) >= (carry_chunks + slot_count_) * chunk_span &&
                                ensure_carry(base, slot_carry_checked_, slots_.data(), slot_count_);
    const bool use_slot_results = adopted || can_carry_next;
#else
    constexpr bool adopted = false, can_carry_next = false, use_slot_results = false;
#endif
    const unsigned cur = adopted ? carry_.bank : 0u;
    unsigned offset = adopted ? carry_.carried_count : 0u;
    unsigned chunk_index = adopted ? carry_.chunk_index : 0u;
    const unsigned carried_slots = adopted ? carry_.active_slots : 0u;
    if (adopted) carry_.active = false;
    std::array<sycl::event, NativeSlots> completed{};
    while (offset < search_count) {
      const unsigned slot_index = chunk_index % slot_count_;
      Slot& slot = slots_[slot_index];
      const uint64_t batch_start = start + offset;
      const unsigned capacity = groups_ * NativeSubgroup - static_cast<unsigned>(batch_start & 31ULL);
      const unsigned chunk = std::min(search_count - offset, capacity);
#if defined(OCTOPUS_ESIMD)
      // Keep both events alive until the in-order slot has accepted its finish kernel.
      [[maybe_unused]] const auto make_a = esimd_make_a ? native_make_a_esimd(*slot.queue, header, batch_start, slot.a)
                                                        : native_make_a(*slot.queue, header, batch_start, slot.a);
      [[maybe_unused]] const auto gemm = native_gemm(*slot.queue, gemm_, slot.a, b_, slot.products);
      const auto finish = alchemist               ? native_finish_esimd<1>
                          : gemm_.dpas_width == 8 ? native_finish_esimd<2>
                                                  : native_finish_esimd<4>;
      completed[slot_index] =
          finish(*slot.queue, header, dag, page_mod, slot.products, batch_start, chunk, target, result, is_test);
#else
      if (use_slot_results && !adopted && chunk_index < slot_count_)
        slot.queue->memset(&slot.dev_results[cur].count, 0, sizeof(uint32_t));
      Result* const chunk_result = use_slot_results ? &slot.dev_results[cur] : result;
      native_make_a(*slot.queue, header, batch_start, slot.a, groups_);
      native_gemm(*slot.queue, gemm_, slot.a, b_, slot.products, groups_);
      completed[slot_index] = finish(*slot.queue, header, dag, page_mod, slot.products, batch_start, chunk, target,
                                     chunk_result, is_test, groups_);
#endif
      offset += chunk;
      ++chunk_index;
    }
    const unsigned active_slots = std::max(carried_slots, std::min<unsigned>(chunk_index, slot_count_));
#if !defined(OCTOPUS_ESIMD)
    if (use_slot_results) {
      for (unsigned slot = 0; slot < active_slots; ++slot)
        completed[slot] =
            slots_[slot].queue->memcpy(&slots_[slot].host_results[cur], &slots_[slot].dev_results[cur], sizeof(Result));
      if (can_carry_next) {
        const unsigned next_bank = cur ^ 1u;
        unsigned head_offset = 0;
        for (unsigned c = 0; c < carry_chunks; ++c) {
          const unsigned slot_index = c % slot_count_;
          Slot& slot = slots_[slot_index];
          if (c < slot_count_) slot.queue->memset(&slot.dev_results[next_bank].count, 0, sizeof(uint32_t));
          const uint64_t batch_start = next_start + head_offset;
          const unsigned capacity = groups_ * NativeSubgroup - static_cast<unsigned>(batch_start & 31ULL);
          const unsigned chunk = std::min(search_count - head_offset, capacity);
          native_make_a(*slot.queue, header, batch_start, slot.a, groups_);
          native_gemm(*slot.queue, gemm_, slot.a, b_, slot.products, groups_);
          carry_.slot_events[slot_index] = finish(*slot.queue, header, dag, page_mod, slot.products, batch_start, chunk,
                                                  target, &slot.dev_results[next_bank], false, groups_);
          head_offset += chunk;
        }
        record_carry(false, generation, epoch, host_header, host_target, points_version, next_start, search_count,
                     head_offset, next_bank, std::min(carry_chunks, slot_count_), carry_chunks, is_benchmark);
      }
      for (unsigned slot = 0; slot < active_slots; ++slot) sycl_wait_and_throw(completed[slot], base.get_device());
      out.count = 0;
      for (unsigned slot = 0; slot < active_slots; ++slot) merge_hits(out, slots_[slot].host_results[cur]);
      return true;
    }
#endif
    for (unsigned slot = 0; slot < active_slots; ++slot) sycl_wait_and_throw(completed[slot], base.get_device());
    if (host_result) *host_result = *result;
    return true;
  } catch (...) {
    // Slot queues are not tracked by base. Retire every producer before another job can reuse
    // the header/result or pipeline buffers, preserving the original failure even if cleanup fails.
    release();
    throw;
  }
};

#if defined(MOM_OCTOPUS_G10)
namespace {
// Keep this kernel after the existing launches so oneAPI preserves their SPIR-V type names.
class OctopusSyclNativeGemmG10;

// Four 8-row bands and four 8-column B halves give twice the operand reuse of the 16x16 tile.
// A single s32 carry per output leaves room for all sixteen accumulators in 256 GRFs.
struct NativeGemmG10 {
  const int8_t* a;
  const int8_t* b;
  NativeProduct* products;
  unsigned rotate_step;
  static constexpr unsigned Tile = 32, Bands = Tile / 8;
  static_assert(NativeM % Tile == 0 && NativeN % Tile == 0 && NativeK % 32 == 0);

  MOM_SYCL_KERNEL_ARGS_RESTRICT
  SYCL_ESIMD_KERNEL void operator()(sycl::id<1> id) const {
    using Dot = octopus_esimd::simd<int32_t, 64>;
    constexpr unsigned tiles_n = NativeN / Tile;
    const unsigned tile = static_cast<unsigned>(id[0]);
    const unsigned row = tile / tiles_n * Tile, column = tile % tiles_n * Tile;
    const unsigned rotate = tile % tiles_n * rotate_step;
    Dot sums[Bands][Bands];
#pragma unroll
    for (unsigned i = 0; i < Bands; ++i)
#pragma unroll
      for (unsigned j = 0; j < Bands; ++j) sums[i][j] = 0;

    for (unsigned p = 0; p < NativeProducts; ++p) {
      const int8_t* const ap = a + (p * NativeM + row) * NativeK;
      const int8_t* const bp = b + (p * NativeN + column) * NativeK;
      // Alchemist synthesizes 64-bit adds with carries. Advance the eight addresses as one vector.
      octopus_esimd::simd<uintptr_t, 2 * Bands> bases;
#pragma unroll
      for (unsigned i = 0; i < Bands; ++i) {
        bases[i] = reinterpret_cast<uintptr_t>(ap + i * 8 * NativeK);
        bases[i + Bands] = reinterpret_cast<uintptr_t>(bp + i * 8 * NativeK);
      }
#pragma unroll 2
      for (unsigned step = 0; step < NativeK; step += 32) {
        const unsigned offset = (step + rotate) % NativeK * 8;
        const octopus_esimd::simd<uintptr_t, 2 * Bands> addresses = bases + static_cast<uintptr_t>(offset);
        octopus_esimd::simd<int8_t, 256> left[Bands], right[Bands];
#pragma unroll
        for (unsigned j = 0; j < Bands; ++j)
          right[j] = octopus_esimd::block_load<int8_t, 256>(
              reinterpret_cast<const int8_t*>(uintptr_t(addresses[j + Bands])));
#pragma unroll
        for (unsigned i = 0; i < Bands; ++i)
          left[i] = octopus_esimd::block_load<int8_t, 256>(
              reinterpret_cast<const int8_t*>(uintptr_t(addresses[i])));
#pragma unroll
        for (unsigned i = 0; i < Bands; ++i)
#pragma unroll
          for (unsigned j = 0; j < Bands; ++j)
            sums[i][j] = octopus_esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                sums[i][j], right[j], left[i]);
      }

      // The plane index is dynamic. A constexpr table keeps the inverses out of the device loop.
      static constexpr auto carry = [] {
        std::array<std::pair<uint32_t, int32_t>, NativeProducts> values{};
        for (unsigned i = 0; i < NativeProducts; ++i)
          values[i] = {static_cast<uint32_t>(native_carry_ratio(i)), native_carry_scale(i)};
        return values;
      }();
      const auto [ratio, scale] = carry[p];
#pragma unroll
      for (unsigned i = 0; i < Bands; ++i)
#pragma unroll
        for (unsigned j = 0; j < Bands; ++j) {
          // As in native_carry_step, take the signed high word and form the bounded residue modulo 2^32.
          Dot& x = sums[i][j];
          const auto q = octopus_esimd::convert<uint32_t>((octopus_esimd::convert<int64_t>(x) * scale) >> 32);
          x = octopus_esimd::convert<int32_t>(octopus_esimd::convert<uint32_t>(x) * ratio - q * MOD);
        }
    }
    constexpr int32_t mod = MOD;
#pragma unroll
    for (unsigned i = 0; i < Bands; ++i)
#pragma unroll
      for (unsigned j = 0; j < Bands; ++j) {
        Dot x = sums[i][j];
        x.merge(x + mod, x < 0);
        x.merge(x - mod, x >= mod);
#pragma unroll
        for (unsigned r = 0; r < 8; ++r)
          octopus_esimd::block_store<int32_t, 8>(products + (row + i * 8 + r) * NativeN + column + j * 8,
                                                 x.select<8, 1>(r * 8));
      }
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }
};

// The halves layout packs every eight columns into one contiguous K-major band.
static sycl::event native_gemm_g10(sycl::queue& queue, const int8_t* a, const int8_t* b, NativeProduct* products,
                                   unsigned rotate_step) {
  constexpr size_t tiles = NativeM / NativeGemmG10::Tile * (NativeN / NativeGemmG10::Tile);
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<OctopusSyclNativeGemmG10>(sycl::range<1>(tiles), NativeGemmG10{a, b, products, rotate_step});
  });
}
} // namespace
#endif
