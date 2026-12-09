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
constexpr unsigned NativeM = NativeGroups, NativeN = 1024, NativeK = 1024, NativeProducts = 6;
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
class OctopusSyclNativeGemm;
#if defined(OCTOPUS_ESIMD)
template <unsigned Width> class OctopusSyclNativeGemmIntel;
#endif
class OctopusSyclNativeFinish;

// Decompose a field value into signed int8 products for exact native-matrix reconstruction.
inline void native_split_field(const uint32_t value, int8_t out[NativeProducts]) {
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

#if defined(OCTOPUS_ESIMD)
constexpr unsigned NativeModBits = 20, NativeModFoldShift = 14;
constexpr uint64_t NativeModMask = (uint64_t{1} << NativeModBits) - 1;
constexpr uint64_t NativeModFoldFactor = (uint64_t{1} << NativeModFoldShift) - 1;
static_assert(MOD == (uint64_t{1} << NativeModBits) - NativeModFoldFactor);
constexpr uint64_t NativeMaxTotal =
    static_cast<uint64_t>(NativeK) * (static_cast<uint64_t>(MOD) - 1) * (static_cast<uint64_t>(MOD) - 1);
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

// MOD = 2^20 - (2^14 - 1). Five shift/subtract folds normalize every legal 1024-term dot product without vector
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

// native_make_a with one EU thread per nonce group: the 32 nonce lanes' SipHash states live in vector registers
// and each row's six digit planes leave as 32-byte block stores. The per-lane kernel writes them as byte scatters:
// Arc A770 make_a 22.2 -> 1.86 ms per 4,194,304 nonces.
static sycl::event native_make_a_esimd(sycl::queue& queue, const uint8_t* const header, const uint64_t start,
                                       int8_t* const digits) {
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<OctopusSyclNativeMakeAEsimd>(
        sycl::range<1>(NativeGroups), [header, start, digits](sycl::id<1> id) SYCL_ESIMD_KERNEL {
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
      int8_t* const base = digits + static_cast<size_t>(group / 8) * (NativeK / 32) * 256 + (group & 7) * 32;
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
        // native_split_field: three balanced base-128 digits and their pairwise sums.
        Signed remaining = value, limb[3];
#pragma unroll
        for (unsigned i = 0; i < 3; ++i) {
          Signed digit = remaining & 127;
          digit.merge(digit - 128, digit >= 64);
          limb[i] = digit;
          remaining = (remaining - digit) >> 7;
        }
        const Signed planes[NativeProducts] = {limb[0], limb[1], limb[2], limb[0] + limb[1], limb[0] + limb[2],
                                               limb[1] + limb[2]};
#pragma unroll
        for (unsigned product = 0; product < NativeProducts; ++product)
          octopus_esimd::block_store<int8_t, NativeSubgroup>(
              base + static_cast<size_t>(product) * NativeGroups * NativeK + static_cast<size_t>(row) * 256,
              octopus_esimd::convert<int8_t>(planes[product]));
      }
    });
  });
}
#endif

// Prepare header-dependent evaluation-point planes in the native GEMM layout.
static sycl::event native_make_b(sycl::queue& queue, const uint32_t* const points, int8_t* const digits,
                                 [[maybe_unused]] const bool halves = false) {
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<OctopusSyclNativeMakeB>(
        sycl::nd_range<1>(sycl::range<1>(NativeN), sycl::range<1>(NativeWorkgroup)),
        [points, digits, halves](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned column = static_cast<unsigned>(item.get_global_id(0));
      uint64_t power = 1;
      const uint32_t x = points[column];
      for (unsigned k = 0; k < NativeK; ++k) {
        int8_t value[NativeProducts];
        native_split_field(static_cast<uint32_t>(power), value);
#if defined(MOM_SYCL_HAS_HIP)
        const size_t index = octopus_wmma_tile_index(column, k);
#elif !defined(OCTOPUS_ESIMD)
        const size_t index = static_cast<size_t>(column) * NativeK + k;
#endif
#pragma unroll
        for (unsigned product = 0; product < NativeProducts; ++product) {
#if defined(OCTOPUS_ESIMD)
          // Width-8 DPAS (halves): each 16-column tile is two 8-column planes, K-major, so one K step of a half is
          // one contiguous 256-byte operand.
          const size_t tiled =
              halves ? static_cast<size_t>(column / 16) * NativeK * 16 + ((column >> 3) & 1) * NativeK * 8 +
                           static_cast<size_t>(k / 4) * 32 + (column & 7) * 4 + (k & 3)
                     : static_cast<size_t>(column / 16) * NativeK * 16 + static_cast<size_t>(k / 4) * 64 +
                           (column & 15) * 4 + (k & 3);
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
  bool logged = false;

  // Initialize the selected native GEMM resources; unsupported hardware leaves the portable path available.
  bool ensure(sycl::queue& queue) { return wmma.ensure(queue, NativeM); }
#elif defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  bool checked = false, supported = false;

  // Initialize the selected native GEMM resources; unsupported hardware leaves the portable path available.
  bool ensure(sycl::queue& queue) {
    if (!mom_is_cuda(queue.get_device())) return true;
    if (!checked) {
      const int sm = mom::nvidia::compute_capability(queue.get_device());
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      supported = mom::nvidia::has_f16_mma_8x8x4(sm);
#else
      supported = mom::nvidia::has_int8_async_matrix(sm);
#endif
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
    for (unsigned fragment = 0; fragment < Fragments; ++fragment) totals[fragment] = 0;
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
    for (unsigned fragment = 0; fragment < Fragments; ++fragment) totals[fragment][0] = totals[fragment][1] = 0;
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

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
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
      // Field values in [0, MOD): each plane's exact dot product folds in modulo MOD, so the
      // weighted sums need no 64-bit accumulators.
      uint32_t totals[warp_tiles][warp_tiles][8]{};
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
        const int64_t signed_weight = native_weight(stage / plane_stages) % MOD;
        const uint64_t weight = static_cast<uint64_t>(signed_weight < 0 ? signed_weight + MOD : signed_weight);
#pragma unroll
        for (unsigned row = 0; row < warp_tiles; ++row) {
#pragma unroll
          for (unsigned column = 0; column < warp_tiles; ++column) {
#pragma unroll
            for (unsigned value = 0; value < 8; ++value) {
              uint32_t& bits = accumulators[row][column][value];
              const int32_t dot = s8 ? static_cast<int32_t>(bits) : static_cast<int32_t>(sycl::bit_cast<float>(bits));
              const int32_t residue = dot % static_cast<int32_t>(MOD);
              const uint64_t field = static_cast<uint32_t>(residue < 0 ? residue + MOD : residue);
              totals[row][column][value] = static_cast<uint32_t>((totals[row][column][value] + field * weight) % MOD);
              bits = 0;
            }
          }
        }
      }
#pragma unroll
      for (unsigned row = 0; row < warp_tiles; ++row) {
#pragma unroll
        for (unsigned column = 0; column < warp_tiles; ++column) {
          mom::nvidia::wmma_store_m16n16k16_f32(products +
                                                    static_cast<size_t>(row_base + (warp_row + row) * tile) * NativeN +
                                                    column_base + (warp_column + column) * tile,
                                                totals[row][column], NativeN);
        }
      }
    });
  });
}
#endif

// Dispatch exact polynomial products to the supported GPU matrix implementation.
static sycl::event native_gemm(sycl::queue& queue, NativeGemmContext& context, const int8_t* const a,
                               const int8_t* const b, NativeProduct* const products,
                               [[maybe_unused]] const unsigned groups = NativeGroups) {
#if defined(MOM_SYCL_HAS_HIP)
  return octopus_amd_gemm(queue, context.wmma, a, b, products, context.logged);
#elif defined(OCTOPUS_ESIMD)
  context.dpas_width = mom::intel_matrix::dpas_width(queue.get_device());
  if (octopus_b_halves(queue.get_device())) {
    static const unsigned rotate_step = mom_env_flag("MOM_OCTOPUS_ROTATE_K").value_or(true) ? 32u : 0u;
    constexpr size_t tiles = NativeM / NativeIntelGemmHalves::Rows * (NativeN / 16);
    return queue.submit([&](sycl::handler& handler) {
      handler.parallel_for<OctopusSyclNativeGemmIntelHalves>(sycl::range<1>(tiles),
                                                             NativeIntelGemmHalves{a, b, products, rotate_step});
    });
  }
  if (context.dpas_width == 8) return native_gemm_intel<8>(queue, a, b, products);
  return native_gemm_intel<16>(queue, a, b, products);
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  (void)context;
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
  // A 64x64 tile doubles operand reads but keeps all six weighted products in registers,
  // replacing six product buffers and their weighted rereads with one normalized buffer.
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

      int64_t totals[2][4][4]{};
#pragma unroll 1
      for (unsigned product = 0; product < NativeProducts; ++product) {
        const int8_t* const a_source = a + static_cast<size_t>(product) * NativeM * NativeK;
        const int8_t* const b_source = b + static_cast<size_t>(product) * NativeK * NativeN;
        int32_t accumulators[2][4][4]{};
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

        const int64_t weight = native_weight(product);
#pragma unroll
        for (unsigned row = 0; row < 2; ++row) {
#pragma unroll
          for (unsigned column = 0; column < 4; ++column) {
#pragma unroll
            for (unsigned value = 0; value < 4; ++value)
              totals[row][column][value] += static_cast<int64_t>(accumulators[row][column][value]) * weight;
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
          for (unsigned value = 0; value < 4; ++value) {
            int64_t field_value = totals[row][column][value] % static_cast<int64_t>(MOD);
            if (field_value < 0) field_value += MOD;
            normalized[value] = static_cast<int32_t>(field_value);
          }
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
// Consume polynomial products, mix the DAG, and test only nonces in the requested range.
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

#if defined(OCTOPUS_ESIMD) || defined(MOM_SYCL_HAS_HIP)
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
      for (unsigned first = 0; first < NativeFinishSubgroup; first += HashesPerBatch) {
        const unsigned source = first + team_index;
        const uint32_t initial = mom_select_from_group(subgroup, seed[0], source);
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
    handler.parallel_for<OctopusSyclNativeFinish>(range, finish_kernel);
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
inline unsigned native_groups([[maybe_unused]] const sycl::device& device) {
#if defined(MOM_SYCL_HAS_HIP) || defined(OCTOPUS_ESIMD)
  return NativeGroups;
#else
  if (!mom_is_cuda(device)) return NativeGroups;
  // Diagnostic: MOM_OCTOPUS_NATIVE_GROUPS pins the launch size (a multiple of the 64-row GEMM block up to the buffer).
  unsigned long pinned = 0;
  if (mom_parse_env_ulong("MOM_OCTOPUS_NATIVE_GROUPS", pinned) && pinned >= NativeBlock && pinned <= NativeGroups &&
      pinned % NativeBlock == 0)
    return static_cast<unsigned>(pinned);
  const unsigned fitting = device.get_info<sycl::info::device::max_compute_units>() * 5U * 4U / NativeSlots;
  unsigned groups = 256;
  // Round to the nearest power of two on a log scale: double while the next size is closer than this one.
  while (groups < NativeGroups && static_cast<uint64_t>(fitting) * fitting >= 2ULL * groups * groups) groups *= 2;
  return groups;
#endif
}

class OctopusSyclNativeSearch {
  struct Slot {
    int8_t* a = nullptr;
    NativeProduct* products = nullptr;
    std::unique_ptr<sycl::queue> queue;
  };

  int8_t* b_ = nullptr;
#if defined(MOM_SYCL_HAS_HIP)
  int32_t* walk_c_ = nullptr;  // persistent walk: OctopusAmdWmma::walk_words() per workgroup
#endif
  std::array<Slot, NativeSlots> slots_{};
  NativeGemmContext gemm_;
  sycl::queue* base_queue_ = nullptr;
  uint64_t points_version_ = ~uint64_t(0);
  bool ready_ = false;
  unsigned groups_ = NativeGroups;
#if defined(OCTOPUS_ESIMD)
  // Diagnostic: report per-stage native search timings.
  const bool profile_ = mom_env_flag("MOM_OCTOPUS_PROFILE").value_or(false);
  unsigned profile_reports_ = 0;
#endif

  // Initialize the selected native GEMM resources; unsupported hardware leaves the portable path available.
  bool ensure(sycl::queue& base) {
    if (ready_) return true;
    base_queue_ = &base;
    // Interop/JIT exceptions must propagate before the allocation-only fallback boundary.
    if (!gemm_.ensure(base)) return false;
    groups_ = native_groups(base.get_device());
    try {
      for (Slot& slot : slots_) {
#if defined(OCTOPUS_ESIMD)
        if (profile_) {
          slot.queue = std::make_unique<sycl::queue>(
              base.get_context(), base.get_device(),
              sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
          continue;
        }
#endif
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
      walk_c_ = sycl::malloc_device<int32_t>(static_cast<size_t>(gemm_.wmma.units) * gemm_.wmma.walk_words(), base);
      if (!walk_c_) return false;
#endif
      ready_ = true;
      return true;
    } catch (...) { return false; }
  }

  // Regenerate shared B planes only when the header-derived point version changes.
  void prepare_b(sycl::queue& base, const uint32_t* const points, const uint64_t points_version) {
    if (points_version_ == points_version) return;
#if defined(OCTOPUS_ESIMD)
    sycl_wait_and_throw(native_make_b(base, points, b_, octopus_b_halves(base.get_device())), base.get_device());
#else
    sycl_wait_and_throw(native_make_b(base, points, b_), base.get_device());
#endif
    points_version_ = points_version;
  }

public:
  ~OctopusSyclNativeSearch() { release(); }

  // Drain base/slot queues before freeing shared planes and each pipelined slot.
  void release() noexcept {
    for (Slot& slot : slots_)
      if (slot.queue) try {
          slot.queue->wait_and_throw();
        } catch (...) {}
    if (base_queue_) try {
        base_queue_->wait_and_throw();
      } catch (...) {}

    if (base_queue_) {
      for (Slot& slot : slots_) {
        if (slot.products) try {
            sycl::free(slot.products, *base_queue_);
          } catch (...) {}
        if (slot.a) try {
            sycl::free(slot.a, *base_queue_);
          } catch (...) {}
        slot.products = nullptr;
        slot.a = nullptr;
        slot.queue.reset();
      }
      if (b_) try {
          sycl::free(b_, *base_queue_);
        } catch (...) {}
#if defined(MOM_SYCL_HAS_HIP)
      if (walk_c_) try {
          sycl::free(walk_c_, *base_queue_);
        } catch (...) {}
#endif
    } else {
      for (Slot& slot : slots_) {
        slot.products = nullptr;
        slot.a = nullptr;
        slot.queue.reset();
      }
    }
    b_ = nullptr;
#if defined(MOM_SYCL_HAS_HIP)
    walk_c_ = nullptr;
#endif
    base_queue_ = nullptr;
    points_version_ = ~uint64_t(0);
    ready_ = false;
  }

  // Pipeline requested nonce groups through coefficient generation, GEMM, and final DAG mixing.
  bool search(sycl::queue& base, const uint8_t* const header, const uint32_t* const dag, const FastModData page_mod,
              const uint32_t* const points, const uint64_t points_version, const uint64_t start, const uint32_t count,
              const uint8_t* const target, Result* const result, const bool is_test) try {
    if (!ensure(base)) {
      release();
      return false;
    }
    // Preparation and search submit work; a failure must abort instead of retrying that queue.
    prepare_b(base, points, points_version);

    const unsigned search_count = is_test ? 1u : count;
#if defined(MOM_SYCL_HAS_HIP)
    // gfx12, gfx11 and packed-dot GPUs: one persistent kernel walks the DAG for one batch while its WMMAs or dot
    // products evaluate the next batch's polynomials in the walk's load latency. RX 9060 XT Linux: 32.84 -> 36.31 MH/s.
    // RX 7900 XT (gfx11): 61.73 -> 63.26 MH/s. Radeon Pro W6800 (packed dot products, bound by its fixed 213 W cap):
    // 33.2 -> 34.6-36.2 MH/s. MOM_OCTOPUS_AMD_WALK=0 keeps the three-kernel pipeline below.
    static const bool walk = mom_env_flag("MOM_OCTOPUS_AMD_WALK").value_or(true);
    if (walk && gemm_.wmma.ensure_walk(page_mod.divisor)) {
      sycl_wait_and_throw(octopus_amd_walk(base, gemm_.wmma, header, dag, b_, walk_c_, start, search_count, target,
                                           result, is_test, gemm_.logged),
                          base.get_device());
      return true;
    }
#endif
    unsigned offset = 0, chunk_index = 0;
    std::array<sycl::event, NativeSlots> completed{};
#if defined(OCTOPUS_ESIMD)
    const bool alchemist = mom_is_linux_alchemist(base.get_device());
    // Every Intel ESIMD device takes the ESIMD make_a (A770 22.2 -> 1.86 ms per 4M nonces; B580 Linux +0.8 %);
    // MOM_OCTOPUS_ESIMD_MAKE_A=0 restores the per-lane kernel.
    static const bool esimd_make_a = mom_env_flag("MOM_OCTOPUS_ESIMD_MAKE_A").value_or(true);
    const bool collect_profile = profile_ && profile_reports_ < 8;
    std::vector<std::array<sycl::event, 3>> profile_events;
#endif
    while (offset < search_count) {
      const unsigned slot_index = chunk_index % NativeSlots;
      Slot& slot = slots_[slot_index];
      const uint64_t batch_start = start + offset;
      const unsigned capacity = groups_ * NativeSubgroup - static_cast<unsigned>(batch_start & 31ULL);
      const unsigned chunk = std::min(search_count - offset, capacity);
#if defined(OCTOPUS_ESIMD)
      const sycl::event make_a = esimd_make_a ? native_make_a_esimd(*slot.queue, header, batch_start, slot.a)
                                              : native_make_a(*slot.queue, header, batch_start, slot.a);
      const sycl::event gemm = native_gemm(*slot.queue, gemm_, slot.a, b_, slot.products);
      const auto finish = alchemist               ? native_finish_esimd<1>
                          : gemm_.dpas_width == 8 ? native_finish_esimd<2>
                                                  : native_finish_esimd<4>;
      completed[slot_index] =
          finish(*slot.queue, header, dag, page_mod, slot.products, batch_start, chunk, target, result, is_test);
      if (collect_profile) profile_events.push_back({make_a, gemm, completed[slot_index]});
#else
      native_make_a(*slot.queue, header, batch_start, slot.a, groups_);
      native_gemm(*slot.queue, gemm_, slot.a, b_, slot.products, groups_);
      completed[slot_index] = native_finish(*slot.queue, header, dag, page_mod, slot.products, batch_start, chunk,
                                            target, result, is_test, groups_);
#endif
      offset += chunk;
      ++chunk_index;
    }
    const unsigned active_slots = std::min<unsigned>(chunk_index, NativeSlots);
    for (unsigned slot = 0; slot < active_slots; ++slot) sycl_wait_and_throw(completed[slot], base.get_device());
#if defined(OCTOPUS_ESIMD)
    if (collect_profile) {
      ++profile_reports_;
      try {
        std::array<double, 3> elapsed{};
        for (const auto& batch : profile_events) {
          for (unsigned stage = 0; stage < elapsed.size(); ++stage) {
            const uint64_t begin = batch[stage].get_profiling_info<sycl::info::event_profiling::command_start>();
            const uint64_t end = batch[stage].get_profiling_info<sycl::info::event_profiling::command_end>();
            elapsed[stage] += static_cast<double>(end - begin) / 1.0e6;
          }
        }
        std::fprintf(stderr,
                     "Octopus ESIMD fused profile make_a_ms=%.3f gemm_ms=%.3f "
                     "finish_ms=%.3f batches=%zu\n",
                     elapsed[0], elapsed[1], elapsed[2], profile_events.size());
      } catch (...) { std::fprintf(stderr, "Octopus ESIMD profile unavailable\n"); }
    }
#endif
    return true;
  } catch (...) {
    // Slot queues are not tracked by base. Retire every producer before another job can reuse
    // the header/result or pipeline buffers, preserving the original failure even if cleanup fails.
    release();
    throw;
  }
};
