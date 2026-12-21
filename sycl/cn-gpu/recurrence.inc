// Expand one 512-byte scratchpad stripe `idx` from the Keccak state `in` (three permutations).
template <bool IntelNative64 = false> void generate512(const unsigned idx, const uint64_t* const in, uint64_t* out) {
  uint64_t hash[25];
  hash[0] = in[0] ^ idx;
#if defined(__clang__)
#pragma unroll
#endif
  for (unsigned i = 1; i < 25; ++i) hash[i] = in[i];

  // Three Keccak rounds emit one 512-byte chunk (20 + 22 + 22 = 64 uint64 words).
  // Constant lane indices keep the width-8 Intel expansion in registers instead of private memory.
#if defined(__clang__)
#pragma unroll
#endif
  for (unsigned a = 0; a < 3; ++a) {
    keccak<IntelNative64>(hash);
    const unsigned skip = a == 0 ? 20U : 22U;
#if defined(__clang__)
#pragma unroll
#endif
    for (unsigned i = 0; i < skip; ++i) out[i] = hash[i];
    out += skip;
  }
}

// Mask the recurrence byte offset before selecting a 16-byte scratchpad lane.
inline int32_t* lpad_ptr(const unsigned idx, const unsigned n, int32_t* const lpad) {
  return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(lpad) + (idx & CN_GPU_MASK) + n * 16);
}

// Correctly-rounded f32 division. The cn/gpu reference (Intel/Level-Zero with
// -cl-fp32-correctly-rounded-divide-sqrt) computes the recurrence's one division
// with an IEEE correctly-rounded result. DPC++'s CUDA backend emits a division that is 1 ULP low
// for some operands (not correctly rounded), and a single 1-ULP error desyncs the chaotic
// recurrence into a wrong hash. Force the PTX correctly-rounded div.rn.f32 per component in the
// nvptx device pass (__NVPTX__); everywhere else use the plain operator/ (unchanged Intel codegen).
inline sycl::float4 div_rn(const sycl::float4 a, const sycl::float4 b) {
#if defined(__NVPTX__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(__CUDA_ARCH__))
  sycl::float4 r;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float q;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(q) : "f"(a[k]), "f"(b[k]));
    r[k] = q;
  }
  return r;
#else
  return a / b;
#endif
}

inline sycl::float4 and_or_ps(const sycl::float4 x, const uint32_t _and,
                              const uint32_t _or) { // Float bit shaping used by cn/gpu recurrence.
  const sycl::uint4 i = (sycl::bit_cast<sycl::uint4>(x) & _and) | _or;
  return sycl::bit_cast<sycl::float4>(i);
}

inline sycl::float4 fma_break(const sycl::float4 x) { // Breaks the FMA dependency chain.
  return and_or_ps(x, 0xFEFFFFFF, 0x00800000);
}

// Retain correctly rounded division and prevent backend reassociation of the chaotic recurrence.
inline const char* cn_gpu_fp_compile_options(const sycl::device& dev) {
  constexpr const char* optimized = "-cl-fp32-correctly-rounded-divide-sqrt -cl-mad-enable "
                                    "-cl-fast-relaxed-math -cl-no-signed-zeros";
  constexpr const char* stable = "-cl-fp32-correctly-rounded-divide-sqrt -cl-mad-enable "
                                 "-cl-fast-relaxed-math -cl-no-signed-zeros -cl-opt-disable";

  if constexpr (mom_sycl_portable_opencl) {
    (void)dev;
    (void)optimized;
    return stable;
  } else {
    if (sycl_is_level_zero_gpu(dev)) return "-cl-fp32-correctly-rounded-divide-sqrt";
    return dev.is_cpu() ? stable : optimized; // CPU backends otherwise reassociate the fp recurrence.
  }
}

// The recurrence's bit shaping, keyed on the lane seed. Each and_or_ps(x, A, O) forces the bits under A's zeros and
// O's ones; on NVIDIA one LOP3 takes those bits from the seed instead of a second constant, which the two-constant
// form reloads into a register before each of its 81 uses per round loop (RTX 5060 Ti: 344 of 2,892 SASS slots per
// iteration). Every seed is in [1, 1.5) (static_assert after cn_lane_count): exponent 127, fraction bit 22 clear. So
// ~seed carries exponent bits 1000'0000 (bit 30 set, bit 23 clear) and ~(seed << 1) carries bits 24..23 = 01, and
// each merge below equals its constant form for every x. Other backends keep the constant forms.
struct CnSeed {
  uint32_t bits;    // the seed's float bits
  uint32_t shifted; // bits << 1
  explicit CnSeed(const float seed) : bits(sycl::bit_cast<uint32_t>(seed)), shifted(bits << 1) {}
};

// DPC++ compiles NVPTX directly (MOM_CN_SEED_LOP3 1). AdaptiveCpp's CUDA worker (NVIDIA below SM 8.0) compiles generic
// SSCP code until its JIT picks a device (2): there the LOP3 sits behind PTX target reflection, which the JIT folds,
// and stays out of the host pass. Every other backend keeps the constant forms.
#if defined(__NVPTX__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(__CUDA_ARCH__))
#define MOM_CN_SEED_LOP3 1
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp)
#define MOM_CN_SEED_LOP3 2
#endif

#if defined(MOM_CN_SEED_LOP3)
template <uint32_t Mask> inline sycl::float4 seed_lop3(const sycl::float4 x, const uint32_t src) {
  sycl::float4 r;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t v; // (x & ~Mask) | (~src & Mask)
    asm("lop3.b32 %0, %1, %2, %3, 0x74;" : "=r"(v) : "r"(sycl::bit_cast<uint32_t>(x[k])), "n"(Mask), "r"(src));
    r[k] = sycl::bit_cast<float>(v);
  }
  return r;
}

// Whether seed_merge takes the LOP3 (lop3.b32 needs PTX 4.3).
inline bool cn_seed_merges() {
#if MOM_CN_SEED_LOP3 == 1
  return true;
#else
  __acpp_if_target_sscp(return mom::nvidia::ptx_target_sm(43) != 0;) return false;
#endif
}

// and_or_ps(x, And, Or), or the same bits taken from the seed by one LOP3 under Mask = ~And | Or.
template <uint32_t And, uint32_t Or> inline sycl::float4 seed_merge(const sycl::float4 x, const uint32_t src) {
#if MOM_CN_SEED_LOP3 == 1
  return seed_lop3<~And | Or>(x, src);
#else
  __acpp_if_target_sscp(if (cn_seed_merges()) return seed_lop3<~And | Or>(x, src);) return and_or_ps(x, And, Or);
#endif
}
inline sycl::float4 seed_break(const sycl::float4 x, const CnSeed s) {
  return seed_merge<0xFEFFFFFF, 0x00800000>(x, s.shifted); // fma_break's constants
}
inline sycl::float4 seed_exp(const sycl::float4 x, const CnSeed s) {
  return seed_merge<0x807FFFFF, 0x40000000>(x, s.bits);
}
inline sycl::float4 seed_div(const sycl::float4 x, const CnSeed s) {
  return seed_merge<0xFF7FFFFF, 0x40000000>(x, s.bits);
}
#else
consteval bool cn_seed_merges() { return false; } // folds even in unoptimized SSCP IR
inline sycl::float4 seed_break(const sycl::float4 x, CnSeed) { return fma_break(x); }
inline sycl::float4 seed_exp(const sycl::float4 x, CnSeed) { return and_or_ps(x, 0x807FFFFF, 0x40000000); }
inline sycl::float4 seed_div(const sycl::float4 x, CnSeed) { return and_or_ps(x, 0xFF7FFFFF, 0x40000000); }
#endif

// Accumulate one numerator/divisor step in the consensus floating-point operation order. First starts the sums:
// seed_break forces bits 24..23 to 01, so nn and dd are never zero, infinite or NaN and 0 + nn == nn exactly. The
// compiler folds the add through the constant forms but not through the NVIDIA merge, so that path spells it out.
template <bool First = false>
inline void sub_round(const sycl::float4 n0, const sycl::float4 n1, const sycl::float4 n2, const sycl::float4 n3,
                      const sycl::float4 rnd_c, const CnSeed seed, sycl::float4* const pn, sycl::float4* const pd,
                      sycl::float4* const pc) {
  const sycl::float4 nn2 = n0 * *pc;
  const sycl::float4 nn = seed_break((n1 + *pc) * (nn2 * nn2), seed);
  *pn = First && cn_seed_merges() ? nn : *pn + nn;

  const sycl::float4 dd2 = n2 * *pc;
  const sycl::float4 dd = seed_break((n3 - *pc) * (dd2 * dd2), seed);
  *pd = First && cn_seed_merges() ? dd : *pd + dd;
  *pc = ((*pc + rnd_c) + sycl::float4(0.734375f)) + seed_exp(nn + dd, seed); // order matters
}

// One cn/gpu FP round: eight sub-rounds accumulate a numerator/denominator pair that is divided
// into *pr. The divisor mask also prevents divide-by-near-zero overflow.
inline void round_compute(const sycl::float4 n0, const sycl::float4 n1, const sycl::float4 n2, const sycl::float4 n3,
                          const sycl::float4 rnd_c, const CnSeed seed, sycl::float4* const pc,
                          sycl::float4* const pr) {
  sycl::float4 n = sycl::float4(0.0f), d = sycl::float4(0.0f);

  sub_round<true>(n0, n1, n2, n3, rnd_c, seed, &n, &d, pc);
  sub_round(n1, n2, n3, n0, rnd_c, seed, &n, &d, pc);
  sub_round(n2, n3, n0, n1, rnd_c, seed, &n, &d, pc);
  sub_round(n3, n0, n1, n2, rnd_c, seed, &n, &d, pc);
  sub_round(n3, n2, n1, n0, rnd_c, seed, &n, &d, pc);
  sub_round(n2, n1, n0, n3, rnd_c, seed, &n, &d, pc);
  sub_round(n1, n0, n3, n2, rnd_c, seed, &n, &d, pc);
  sub_round(n0, n3, n2, n1, rnd_c, seed, &n, &d, pc);
  *pr += div_rn(n, seed_div(d, seed));
}

// Run four recurrence rounds and convert the shaped result with round-to-nearest-even.
inline sycl::int4 single_compute(const sycl::float4 n0, const sycl::float4 n1, const sycl::float4 n2,
                                 const sycl::float4 n3, const float cnt, const sycl::float4 rnd_c,
                                 sycl::float4* const psum) {
  sycl::float4 c = sycl::float4(cnt), r = sycl::float4(0.0f);

  // Partial unroll improves pipeline utilization.
  const CnSeed seed(cnt);
  for (int i = 0; i < 4; ++i) round_compute(n0, n1, n2, n3, rnd_c, seed, &c, &r);

  const sycl::float4 r2 = seed_exp(r, seed);
  *psum = r2;
  return (r2 * sycl::float4(536870880.0f)).convert<int32_t, sycl::rounding_mode::rte>();
}

// Rotate the 128-bit result by a nonzero byte count, preserving bits across signed lanes.
inline sycl::int4 alignr_epi8(const sycl::int4 a, const unsigned rot) {
  const unsigned right = 8 * rot;
  const unsigned left = 32 - right;
  // Reinterpret int->uint (bit-preserving) by explicit construction.
  const sycl::uint4 u(static_cast<uint32_t>(a[0]), static_cast<uint32_t>(a[1]), static_cast<uint32_t>(a[2]),
                      static_cast<uint32_t>(a[3]));

  return sycl::int4((u[0] >> right) | (u[1] << left), (u[1] >> right) | (u[2] << left),
                    (u[2] >> right) | (u[3] << left), (u[3] >> right) | (u[0] << left));
}

// Convert integer lanes to float, run recurrence, and apply the lane-specific byte rotation.
inline void single_compute_wrap(const sycl::int4 v0, const sycl::int4 v1, const sycl::int4 v2, const sycl::int4 v3,
                                const unsigned rot, const float cnt, const sycl::float4 rnd_c, sycl::float4* const psum,
                                sycl::int4* const pout) {
  const sycl::float4 n0 = v0.convert<float, sycl::rounding_mode::rte>(),
                     n1 = v1.convert<float, sycl::rounding_mode::rte>(),
                     n2 = v2.convert<float, sycl::rounding_mode::rte>(),
                     n3 = v3.convert<float, sycl::rounding_mode::rte>();
  const sycl::int4 r = single_compute(n0, n1, n2, n3, cnt, rnd_c, psum);

  *pout = rot == 0 ? r : alignr_epi8(r, rot);
}

template <bool NarrowSupported = !mom_sycl_adaptivecpp && !mom_sycl_portable_opencl>
// Use subgroup fencing only for a validated narrow team; otherwise synchronize the workgroup.
inline void cn_recurrence_barrier(const sycl::nd_item<1>& item, const sycl::sub_group& subgroup,
                                  const bool use_narrow) {
  if constexpr (NarrowSupported) {
    if (use_narrow) {
      sycl::group_barrier(subgroup);
      return;
    }
  }
  item.barrier(sycl::access::fence_space::local_space);
}

// Use subgroup fencing only for a validated narrow team; otherwise synchronize the workgroup.
inline void cn_recurrence_barrier(const sycl::nd_item<1>& item, const bool use_narrow) {
  if constexpr (mom_sycl_portable_opencl) {
    item.barrier(sycl::access::fence_space::local_space);
  } else {
    cn_recurrence_barrier(item, item.get_sub_group(), use_narrow);
  }
}

template <bool Portable = mom_sycl_portable_opencl>
// Select the reference lane permutation, using packed constants for portable compilation.
inline unsigned cn_lane_select(const unsigned lane, const unsigned column) {
  if constexpr (Portable) {
    uint32_t packed;
    switch (lane) {
    case 0: packed = 0xe4; break;
    case 1: packed = 0x78; break;
    case 2: packed = 0x9c; break;
    case 3: packed = 0x6c; break;
    case 4: packed = 0xe1; break;
    case 5: packed = 0x39; break;
    case 6: packed = 0x8d; break;
    case 7: packed = 0x2d; break;
    case 8: packed = 0xc6; break;
    case 9: packed = 0x72; break;
    case 10: packed = 0x1e; break;
    case 11: packed = 0x4e; break;
    case 12: packed = 0x27; break;
    case 13: packed = 0x4b; break;
    case 14: packed = 0x93; break;
    default: packed = 0x63; break;
    }
    return (packed >> (2U * column)) & 3U;
  } else {
    const unsigned lanes[16][4] = {{0, 1, 2, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1}, {1, 0, 2, 3}, {1, 2, 3, 0},
                                   {1, 3, 0, 2}, {1, 3, 2, 0}, {2, 1, 0, 3}, {2, 0, 3, 1}, {2, 3, 1, 0}, {2, 3, 0, 1},
                                   {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 0, 1, 2}, {3, 0, 2, 1}};
    return lanes[lane][column];
  }
}

template <bool Portable = mom_sycl_portable_opencl>
// Return the reference lane-dependent recurrence seed without portable global table loads.
constexpr float cn_lane_count(const unsigned lane) {
  if constexpr (Portable) {
    unsigned numerator;
    switch (lane) {
    case 0: numerator = 172; break;
    case 1: numerator = 164; break;
    case 2: numerator = 174; break;
    case 3: numerator = 175; break;
    case 4: numerator = 183; break;
    case 5: numerator = 179; break;
    case 6: numerator = 177; break;
    case 7: numerator = 167; break;
    case 8: numerator = 181; break;
    case 9: numerator = 163; break;
    case 10: numerator = 161; break;
    case 11: numerator = 165; break;
    case 12: numerator = 169; break;
    case 13: numerator = 173; break;
    case 14: numerator = 171; break;
    default: numerator = 187; break;
    }
    return static_cast<float>(numerator) * (1.0f / 128.0f);
  } else {
    const float counts[16] = {1.34375f,   1.28125f,   1.359375f,  1.3671875f, 1.4296875f, 1.3984375f,
                              1.3828125f, 1.3046875f, 1.4140625f, 1.2734375f, 1.2578125f, 1.2890625f,
                              1.3203125f, 1.3515625f, 1.3359375f, 1.4609375f};
    return counts[lane];
  }
}

// seed_merge's LOP3 (LUT 0x74: (x & ~Mask) | (~src & Mask)) must equal each constant form for every lane seed in both
// table forms; it does while every seed lies in [1, 1.5). Each result bit depends only on the same bit of x, so
// x = 0 and x = ~0 cover every input.
constexpr bool cn_lane_seeds_fit_merges() {
  for (unsigned lane = 0; lane < 16; ++lane)
    for (const float seed : {cn_lane_count<false>(lane), cn_lane_count<true>(lane)})
      for (const uint32_t x : {0u, ~0u}) {
        const uint32_t u = std::bit_cast<uint32_t>(seed);
        const auto merge = [x](const uint32_t mask, const uint32_t src) { return (x & ~mask) | (~src & mask); };
        if (merge(0x01800000, u << 1) != ((x & 0xFEFFFFFF) | 0x00800000) || // seed_break
            merge(0x7F800000, u) != ((x & 0x807FFFFF) | 0x40000000) ||      // seed_exp
            merge(0x40800000, u) != ((x & 0xFF7FFFFF) | 0x40000000))        // seed_div
          return false;
      }
  return true;
}
static_assert(cn_lane_seeds_fit_merges(), "cn/gpu lane seeds must lie in [1, 1.5) for seed_merge");

// Apply the AES S-box to each byte of a key-expansion word.
inline uint32_t sw(const uint32_t inw) {
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
  static const uint8_t sbox[256] = {
      0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76, 0xCA, 0x82, 0xC9,
      0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0, 0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F,
      0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15, 0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07,
      0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75, 0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3,
      0x29, 0xE3, 0x2F, 0x84, 0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58,
      0xCF, 0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8, 0x51, 0xA3,
      0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2, 0xCD, 0x0C, 0x13, 0xEC, 0x5F,
      0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73, 0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88,
      0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB, 0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC,
      0x62, 0x91, 0x95, 0xE4, 0x79, 0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A,
      0xAE, 0x08, 0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A, 0x70,
      0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E, 0xE1, 0xF8, 0x98, 0x11,
      0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF, 0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42,
      0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16};
#endif
  union {
    uint8_t b[4];
    uint32_t u;
  };
  u = inw;
#if defined(MOM_SYCL_PORTABLE_OPENCL)
  b[0] = cn_aes_sbox(b[0]);
  b[1] = cn_aes_sbox(b[1]);
  b[2] = cn_aes_sbox(b[2]);
  b[3] = cn_aes_sbox(b[3]);
#else
  b[0] = sbox[b[0]];
  b[1] = sbox[b[1]];
  b[2] = sbox[b[2]];
  b[3] = sbox[b[3]];
#endif
  return u;
}

// Expand the 8-word AES-256 key in keybuf[0..7] into the 40-word schedule used by cn/gpu.
void aes_expand_key(uint32_t* const keybuf) {
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
  static const uint32_t rcon[8] = {0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40};
#endif

  for (unsigned c = 8, i = 1; c < 40; ++c) {
    const uint32_t t = ((!(c & 7)) || ((c & 7) == 4)) ? sw(keybuf[c - 1]) : keybuf[c - 1];
    if (!(c & 7)) {
#if defined(MOM_SYCL_PORTABLE_OPENCL)
      uint32_t round_constant = 1;
      for (unsigned step = 1; step < i; ++step) round_constant = cn_aes_xtime(static_cast<uint8_t>(round_constant));
      ++i;
#else
      const uint32_t round_constant = rcon[i++];
#endif
      keybuf[c] = keybuf[c - 8] ^ mom_rotate(t, 24U) ^ round_constant;
    } else {
      keybuf[c] = keybuf[c - 8] ^ t;
    }
  }
}

// Local-memory T-table: AES base table rotated by 0/8/16/24 bytes.
using AesTable = sycl::local_accessor<uint32_t, 1>;

// Cooperatively fill the four rotated T-tables; caller must barrier before first use.
// Populate local AES round tables cooperatively before their workgroup consumers run.
inline void aes_fill_tables(const AesTable& aes0, const AesTable& aes1, const AesTable& aes2, const AesTable& aes3,
                            const sycl::nd_item<2>& nd) {
  const unsigned linear = nd.get_local_id(0) * nd.get_local_range(1) + nd.get_local_id(1);
  const unsigned threads = nd.get_local_range(0) * nd.get_local_range(1);
  for (unsigned i = linear; i < 256; i += threads) {
#if defined(MOM_SYCL_PORTABLE_OPENCL)
    const uint32_t a = cn_aes_table(static_cast<uint8_t>(i));
#else
    const uint32_t a = AES[i];
#endif
    aes0[i] = a;
    aes1[i] = mom_rotate(a, 8U);
    aes2[i] = mom_rotate(a, 16U);
    aes3[i] = mom_rotate(a, 24U);
  }
}

#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#include <hipSYCL/sycl/jit.hpp>

// True when AdaptiveCpp's JIT compiles the kernel for AMDGPU.
[[gnu::always_inline]] inline bool cn_aes_amdgpu_target() {
  __acpp_if_target_sscp(namespace jit = sycl::AdaptiveCpp_jit; namespace query = jit::reflection_query;
                        return jit::knows<query::compiler_backend>() &&
                               jit::reflect<query::compiler_backend>() == jit::compiler_backend::amdgpu;)
  return false;
}
#endif

// T-table index from byte B (1-3) of a state word. On AMDGPU, LLVM folds the x4 entry scaling into the byte mask
// ((w >> 6) & 0x3fc) and then needs a separate add of AdaptiveCpp's dynamic local-memory base, which is only known
// (as 0) after linking: twelve adds of zero per round, 240 of the implode loop's 1,059 VALU. An opaque bit-field
// extract lets the scaling and the base share one v_lshl_add_u32, as byte 0 already does.
template <unsigned B> [[gnu::always_inline]] inline uint32_t aes_byte(const uint32_t word) {
  static_assert(B >= 1 && B <= 3);
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  __acpp_if_target_sscp(if (cn_aes_amdgpu_target()) {
    uint32_t index;
    if constexpr (B == 1) asm("v_bfe_u32 %0, %1, 8, 8" : "=v"(index) : "v"(word));
    else if constexpr (B == 2) asm("v_bfe_u32 %0, %1, 16, 8" : "=v"(index) : "v"(word));
    else asm("v_lshrrev_b32 %0, 24, %1" : "=v"(index) : "v"(word));
    return index;
  })
#endif
  return (word >> (8 * B)) & 0xffU;
}

// Apply one table-based AES round with the reference lane-byte layout (byte k of each little-endian state word).
inline void aes_round(sycl::uint4* const px, const sycl::uint4 key, const AesTable& aes0, const AesTable& aes1,
                      const AesTable& aes2, const AesTable& aes3) {
  const uint32_t a = px->x(), b = px->y(), c = px->z(), d = px->w();

  px->x() = key[0] ^ aes0[a & 0xffU] ^ aes1[aes_byte<1>(b)] ^ aes2[aes_byte<2>(c)] ^ aes3[aes_byte<3>(d)];
  px->y() = key[1] ^ aes0[b & 0xffU] ^ aes1[aes_byte<1>(c)] ^ aes2[aes_byte<2>(d)] ^ aes3[aes_byte<3>(a)];
  px->z() = key[2] ^ aes0[c & 0xffU] ^ aes1[aes_byte<1>(d)] ^ aes2[aes_byte<2>(a)] ^ aes3[aes_byte<3>(b)];
  px->w() = key[3] ^ aes0[d & 0xffU] ^ aes1[aes_byte<1>(a)] ^ aes2[aes_byte<2>(b)] ^ aes3[aes_byte<3>(c)];
}

// The four rotated 256-entry T-tables (4 KiB per work-group).
struct AesTables {
  static constexpr bool cache_keys = false;
  AesTable t0, t1, t2, t3;
  void fill(const sycl::nd_item<2>& nd) const { aes_fill_tables(t0, t1, t2, t3, nd); }
  void round(sycl::uint4* const px, const sycl::uint4 key) const { aes_round(px, key, t0, t1, t2, t3); }
};

#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// CUDA SM 8.9 and 12.0 (nvidia-features.h cn_gpu_banked_aes): one 32 KiB table holds T[32 * byte + bank] = AES[byte] in
// each of the 32 four-byte shared-memory banks. Lane L of a warp always reads bank L, so a round's 16 lookups never
// conflict; with the four 256-entry tables 32 random byte indices put about three distinct words in the busiest bank.
// The other columns rotate the base entry instead of reading their own table. Rows of 8 lanes run in 32-lane warps
// here, so the bank is the low five bits of the local linear id. column points at T[bank]: a lookup is one byte extract
// and one scaled add, as with the four tables.
inline constexpr unsigned CN_AES_BANKED_WORDS = 256 * 32;
template <bool CacheKeys> struct AesBankedTable {
  static constexpr bool cache_keys = CacheKeys;
  AesTable t;
  const uint32_t* column;
  void fill(const sycl::nd_item<2>& nd) const {
    const unsigned threads = nd.get_local_range(0) * nd.get_local_range(1);
    for (unsigned i = nd.get_local_linear_id(); i < CN_AES_BANKED_WORDS; i += threads) t[i] = AES[i >> 5];
  }
  template <unsigned B> uint32_t lookup(const uint32_t word) const {
    uint32_t byte = (word >> (8 * B)) & 0xffU;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp)
    // Expose the byte before widening so the 128-byte stride folds into one address operation.
    if constexpr (CacheKeys) {
      __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60)) {
        asm("bfe.u32 %0, %1, %2, 8;" : "=r"(byte) : "r"(word), "n"(8 * B));
      })
    }
#endif
    const uint32_t value = column[CacheKeys ? static_cast<size_t>(byte) * 32 : byte * 32];
    if constexpr (B == 0) return value;
    else return mom_rotate(value, 8U * B);
  }
  void round(sycl::uint4* const px, const sycl::uint4 key) const {
    const uint32_t a = px->x(), b = px->y(), c = px->z(), d = px->w();
    px->x() = key[0] ^ lookup<0>(a) ^ lookup<1>(b) ^ lookup<2>(c) ^ lookup<3>(d);
    px->y() = key[1] ^ lookup<0>(b) ^ lookup<1>(c) ^ lookup<2>(d) ^ lookup<3>(a);
    px->z() = key[2] ^ lookup<0>(c) ^ lookup<1>(d) ^ lookup<2>(a) ^ lookup<3>(b);
    px->w() = key[3] ^ lookup<0>(d) ^ lookup<1>(a) ^ lookup<2>(b) ^ lookup<3>(c);
  }
};
#endif

union AesKey {
  uint32_t u[40];
  sycl::uint4 u4[10];
  sycl::uint8 u8[5]; // aligned at use sites for vector loads
  AesKey() {
  } // explicit default ctor: sycl::vec has a non-trivial default ctor, so the union needs one to stay default-constructible (uninitialized).
};
