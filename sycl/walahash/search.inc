// Portable and accelerated search submissions; in-order queues connect the staged routes.
#if defined(MOM_SYCL_HAS_CUDA)
// One m16n8k32 int8 tensor-core MMA (PTX fragment layout: lane -> gid = lane / 4, tid = lane % 4;
// A 16x32 row: a[0] = A[gid][tid*4..], a[1] = A[gid+8][tid*4..], a[2] = A[gid][16+tid*4..], a[3] = A[gid+8][16+tid*4..];
// B 32x8 col: b[0] = B[tid*4..][gid], b[1] = B[16+tid*4..][gid];
// C 16x8: c[0] = C[gid][tid*2], c[1] = C[gid][tid*2+1], c[2] = C[gid+8][tid*2], c[3] = C[gid+8][tid*2+1]).
inline void walahash_mma(int32_t c[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c, (void)a, (void)b0, (void)b1;
#endif
}
// Shared row per nonce: its 16 vector words, later its 64 result nibbles. 20 words keep the B-fragment reads of a warp
// on 32 distinct banks and the rows 16-byte aligned.
constexpr unsigned WalaMmaRow = 20;
#endif

// Mma (NVIDIA SM 8.0+): each warp multiplies its 32 nonces' nibble vectors as one 64x64 by 64x32 int8 product on the
// tensor cores instead of 1024 DP4A and 1024 matrix loads per nonce, with the matrix held as A fragments in 32 registers
// per lane. RTX 5060 Ti: 22.5% fewer instructions per launch, 883 -> 987 MH/s, below the 150 W cap.
// SharedMatrix (AdaptiveCpp CUDA, mom::nvidia::walahash_shared_matrix): each work-group first copies the matrix to
// shared memory, and the DP4A product reads it there as 16-byte rows of four words.
// Keccak folds theta into three-input XORs (sha3f, keccak_round) on the AdaptiveCpp CUDA worker's 64-bit Keccak
// (WalaFoldTheta: 198 -> 186 instructions per round at SM 6.1, 7.0 and 7.5) and on the split Keccak beside the tensor
// cores (Mma, SM 12.0 on Linux: 192 -> 183); ptxas does not fold it by itself. SharedMatrix and both MMA paths
// also build the vector from the hash words, and SharedMatrix keeps the mixed hash in registers (the DP4A product
// below). Production A/B, rates to three digits above 1 GH/s: GTX 1080 Ti at its stock 250 W, both levers, 708.5 ->
// 750.6 and 706.1 -> 751.3 MH/s (+5.9%, +6.4%; the fold alone +3.8% and +4.1%); Tesla V100 at its stock 300 W, both
// levers, 1.0725 -> 1.170 and 1.070 -> 1.160 GH/s (+9.1%, +8.4%); RTX 2060 SUPER at its stock 175 W, the fold alone on
// the global-matrix route, 558.1 -> 576.8 and 558.4 -> 576.6 MH/s (+3.3%, +3.3%); RTX 5060 Ti (Linux), fold and vector,
// 1.03 -> 1.06 GH/s in all eight legs (+2.9%). The 64-bit MMA path also folds theta and peels the first round.
// Its SM 8.6/8.9 loop falls from 199 to 187 instructions and SM 12.0 from 224 to 217 (offline ptxas 12.9).
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
constexpr bool WalaFoldTheta = true;
#else
constexpr bool WalaFoldTheta = false;
#endif
// AmdPacked (HIP, mom::amd::prefers_walahash_amd_packed): ordinary-halves Keccak with a plain chi and the product of the
// hash words against the nibble-packed matrix of walahash_pack_matrix (v_dot8_u32_u4, eight dots per matrix load).
template <bool Native, bool FixedHashes, bool SplitKeccak = false, bool Mma = false, bool SharedMatrix = false,
          bool AmdPacked = false>
static sycl::event search(State& s, uint64_t first, unsigned count, bool is_test, const unsigned work_group,
                          const bool amd_fold = false) {
  const size_t global = mom_round_up_size(count, work_group);
  const uint8_t* matrix = s.matrix;
  const uint8_t* input = s.input;
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_HIP)
  const Blake3Cv prehash_cv = s.prehash_cv;
#endif
  const uint8_t* target = s.target;
  PowHits<>* result = s.result;
  return s.queue.submit([&](sycl::handler& h) {
#if defined(MOM_SYCL_HAS_CUDA)
    sycl::local_accessor<uint32_t, 1> stage(sycl::range<1>(Mma ? work_group * WalaMmaRow : 1), h);
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> shared_matrix(sycl::range<1>(SharedMatrix ? 256 : 1), h);
#endif
    h.parallel_for<SearchKernel<Native, FixedHashes, SplitKeccak, Mma, SharedMatrix, AmdPacked>>(
        sycl::nd_range<1>(global, work_group),
#ifdef MOM_SYCL_HAS_CUDA
        [=](sycl::nd_item<1> it) [[sycl::work_group_size_hint(128)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
#else
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
#endif
      const unsigned gid = it.get_global_id(0);
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      // Every work-item, padding included, copies its share before the barrier.
      if constexpr (SharedMatrix) {
        const auto* const rows = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(matrix);
        for (unsigned q = it.get_local_id(0); q < 256; q += work_group) shared_matrix[q] = rows[q];
        sycl::group_barrier(it.get_group());
      }
#endif
      // The warp-wide MMA needs every lane, so the padding lanes of the last group compute too and report nothing.
      if (!Mma && gid >= count) return;
      const uint64_t nonce = first + gid;
      uint32_t pow_words[8];
      uint8_t* pow = reinterpret_cast<uint8_t*>(pow_words);
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_HIP)
      if constexpr (FixedHashes) {
        b3_80_from_cv(pow_words, prehash_cv, input + 64, nonce);
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
        if constexpr (AmdPacked) sha3_words_halves(pow_words);
        else
#endif
        if constexpr (SplitKeccak) {
          // HIP: theta folded into v_xor3_b32 on the JIT targets that measured it (walahash_xor3, amd_fold).
          if (amd_fold) sha3_words<true>(pow_words);
          else sha3_words<Mma>(pow_words);
        } else sha3_words64<WalaFoldTheta || Mma>(pow_words);
      } else
#endif
      {
        uint8_t pre[80];
        for (unsigned i = 0; i < 72; ++i) pre[i] = input[i];
        for (unsigned i = 0; i < 8; ++i) pre[72 + i] = nonce >> (8 * i);
        blake3_dev(pow, 32, pre, 80);
        sha3_256(pow, pow);
      }
      [[maybe_unused]] uint32_t vec[16];
      if constexpr (AmdPacked) {
        // The packed product reads the hash words themselves.
      } else if constexpr (FixedHashes && (SharedMatrix || Mma)) walahash_vector(pow_words, vec);
      else
#pragma unroll
      for (unsigned k = 0; k < 16; ++k) {
        const unsigned j = 4 * k;
        vec[k] = static_cast<uint32_t>(pow[j >> 1] >> 4) | static_cast<uint32_t>(pow[j >> 1] & 15) << 8 |
                 static_cast<uint32_t>(pow[(j + 2) >> 1] >> 4) << 16 |
                 static_cast<uint32_t>(pow[(j + 2) >> 1] & 15) << 24;
      }
      auto m4 = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
          reinterpret_cast<const uint32_t*>(matrix));
      uint32_t mixed_words[8];
      uint8_t* mixed = reinterpret_cast<uint8_t*>(mixed_words);
#if defined(MOM_SYCL_HAS_CUDA)
      if constexpr (Mma) {
        const auto sg = it.get_sub_group();
        const unsigned lane = sg.get_local_linear_id(), g = lane >> 2, t = lane & 3;
        uint32_t* const rows = &stage[(it.get_local_id(0) - lane) * WalaMmaRow];
        uint32_t* const own = rows + lane * WalaMmaRow;
#pragma unroll
        for (unsigned k = 0; k < 16; ++k) own[k] = vec[k];
        sycl::group_barrier(sg);
        // A fragments of the 64x64 matrix (row-major words of four int8): 4 row tiles x 2 K tiles.
        uint32_t a[4][2][4];
#pragma unroll
        for (unsigned mt = 0; mt < 4; ++mt)
#pragma unroll
          for (unsigned kt = 0; kt < 2; ++kt) {
            const unsigned row = (mt * 16 + g) * 16 + kt * 8 + t;
            a[mt][kt][0] = m4[row];
            a[mt][kt][1] = m4[row + 8 * 16];
            a[mt][kt][2] = m4[row + 4];
            a[mt][kt][3] = m4[row + 8 * 16 + 4];
          }
#pragma unroll
        for (unsigned nt = 0; nt < 4; ++nt) {
          // B fragments: nonce nt*8+g, K words kt*8+t and kt*8+t+4.
          const uint32_t* const column = rows + (nt * 8 + g) * WalaMmaRow;
          const uint32_t b00 = column[t], b01 = column[t + 4], b10 = column[8 + t], b11 = column[12 + t];
          int32_t acc[4][4] = {};
#pragma unroll
          for (unsigned mt = 0; mt < 4; ++mt) {
            walahash_mma(acc[mt], a[mt][0], b00, b01);
            walahash_mma(acc[mt], a[mt][1], b10, b11);
          }
          sycl::group_barrier(sg);
          // Result nibble of (row, nonce) into byte `row` of the nonce's shared row.
#pragma unroll
          for (unsigned mt = 0; mt < 4; ++mt)
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
              const int32_t v = acc[mt][i];
              const unsigned row = mt * 16 + g + (i >> 1) * 8, nonce = nt * 8 + t * 2 + (i & 1);
              reinterpret_cast<uint8_t*>(rows + nonce * WalaMmaRow)[row] =
                  static_cast<uint8_t>((v ^ (v >> 4) ^ (v >> 8)) & 15);
            }
        }
        sycl::group_barrier(sg);
        // Byte 2b of a nonce's mixed hash takes rows 2b (high nibble) and 2b+1.
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) {
          const uint32_t lo = own[2 * w], hi = own[2 * w + 1];
          const uint32_t packed = (lo << 4 & 0xf0u) | (lo >> 8 & 0x0fu) | ((lo >> 16) << 12 & 0xf000u) |
                                  (lo >> 24 & 0x0fu) << 8 | (hi << 20 & 0xf00000u) | (hi >> 8 & 0x0fu) << 16 |
                                  ((hi >> 16) << 28 & 0xf0000000u) | (hi >> 24 & 0x0fu) << 24;
          mixed_words[w] = pow_words[w] ^ packed;
        }
      } else
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      // The shared-matrix product keeps the mixed hash in registers: with all 16 row groups unrolled, each pair of
      // nibbles lands in its word directly (no byte array, no stack frame). Rows are read four words per load, in the
      // same summation order as below. The global-matrix route lost about 10% with this form (RTX 2060 SUPER).
      if constexpr (SharedMatrix && FixedHashes) {
#pragma unroll
        for (unsigned i = 0; i < 64; i += 4) {
          int32_t acc[4]{};
#pragma unroll
          for (unsigned q = 0; q < 4; ++q)
#pragma unroll
            for (unsigned r = 0; r < 4; ++r) {
              const sycl::vec<uint32_t, 4> m = shared_matrix[(i + r) * 4 + q];
              acc[r] = dot4<Native>(m.x(), vec[4 * q], acc[r]);
              acc[r] = dot4<Native>(m.y(), vec[4 * q + 1], acc[r]);
              acc[r] = dot4<Native>(m.z(), vec[4 * q + 2], acc[r]);
              acc[r] = dot4<Native>(m.w(), vec[4 * q + 3], acc[r]);
            }
          const uint32_t pair = walahash_nibble_byte(acc[0], acc[1]) | walahash_nibble_byte(acc[2], acc[3]) << 8;
          if (i & 4) mixed_words[i / 8] |= pair << 16;
          else mixed_words[i / 8] = pair;
        }
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) mixed_words[w] ^= pow_words[w];
      } else
#endif
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
      // The same product on v_dot8_u32_u4 where the target has it (walahash_dot8_target). Field 2b of an operand takes
      // byte b of word 2j and field 2b + 1 byte b of word 2j + 1 (every entry is below 16), alike for the matrix and
      // the vector, so the sums are the DP4A sums. W6800 harness of this kernel: 635 -> 1056 MH/s, digests identical.
      if constexpr (AmdPacked) {
        // Word k of the hash holds vector elements 8k..8k+7 in nibble fields 2b + 1 (byte b's high nibble, element
        // 8k + 2b) and 2b (low nibble), which walahash_pack_matrix gives the matrix words, so pow_words feed the dots.
        for (unsigned i = 0; i < 8; ++i) {
          uint32_t acc[8]{};
#pragma unroll
          for (unsigned k = 0; k < 8; ++k)
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) acc[j] = walahash_dot8(m4[(i * 8 + j) * 8 + k], pow_words[k], acc[j]);
          // Rows 8i + 2n and 8i + 2n + 1 are byte n of mixed word i.
          mixed_words[i] =
              pow_words[i] ^ walahash_pack_bytes(walahash_fold_pair(acc[0], acc[1]), walahash_fold_pair(acc[2], acc[3]),
                                                 walahash_fold_pair(acc[4], acc[5]), walahash_fold_pair(acc[6], acc[7]));
        }
      } else if (FixedHashes && walahash_dot8_target()) {
        uint32_t vec8[8];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) vec8[j] = vec[2 * j] | vec[2 * j + 1] << 4;
        for (unsigned i = 0; i < 64; i += 4) {
          uint32_t acc[4]{};
#pragma unroll
          for (unsigned j = 0; j < 8; ++j)
#pragma unroll
            for (unsigned r = 0; r < 4; ++r)
              acc[r] = walahash_dot8(m4[(i + r) * 16 + 2 * j] | m4[(i + r) * 16 + 2 * j + 1] << 4, vec8[j], acc[r]);
          uint8_t nibble[4];
          for (unsigned r = 0; r < 4; ++r) nibble[r] = (acc[r] & 15) ^ ((acc[r] >> 4) & 15) ^ ((acc[r] >> 8) & 15);
          mixed[i / 2] = pow[i / 2] ^ static_cast<uint8_t>(nibble[0] << 4 | nibble[1]);
          mixed[i / 2 + 1] = pow[i / 2 + 1] ^ static_cast<uint8_t>(nibble[2] << 4 | nibble[3]);
        }
      } else
#endif
        for (unsigned i = 0; i < 64; i += 4) {
          int32_t acc[4]{};
#pragma unroll
          for (unsigned k = 0; k < 16; ++k) {
            const uint32_t b = vec[k];
#pragma unroll
            for (unsigned r = 0; r < 4; ++r) acc[r] = dot4<Native>(m4[(i + r) * 16 + k], b, acc[r]);
          }
          uint8_t nibble[4];
          for (unsigned r = 0; r < 4; ++r) nibble[r] = (acc[r] & 15) ^ ((acc[r] >> 4) & 15) ^ ((acc[r] >> 8) & 15);
          mixed[i / 2] = pow[i / 2] ^ static_cast<uint8_t>(nibble[0] << 4 | nibble[1]);
          mixed[i / 2 + 1] = pow[i / 2 + 1] ^ static_cast<uint8_t>(nibble[2] << 4 | nibble[3]);
        }
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_HIP)
      if constexpr (FixedHashes) b3_32(pow_words, mixed_words);
      else
#endif
        blake3_dev(pow, 32, mixed, 32);
      if (gid >= count) return;
      if ((is_test && gid == 0) || mom_meets_target_le(pow, target)) mom_store_pow_hit(result, nonce, pow);
    });
  });
}

#ifdef WALAHASH_ESIMD
// The ESIMD matrix kernels need Intel matrix support and a non-OpenCL device.
static bool supportsEsimd(const sycl::device& d) {
  return d.is_gpu() && d.has(sycl::aspect::ext_intel_matrix) && d.get_backend() != sycl::backend::opencl;
}

// Hash each nonce and pack its nibble vector into 16-nonce DPAS tiles.
static sycl::event prehash(State& s, uint64_t first, unsigned count) {
  const uint8_t* input = s.input;
  const Blake3Cv prehash_cv = s.prehash_cv;
  uint8_t* hashes = s.hashes;
  auto* vectors = reinterpret_cast<uint32_t*>(s.vectors.get());
  return s.queue.submit([&](sycl::handler& h) {
    h.parallel_for<PrehashKernel>(sycl::range<1>(count), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned gid = id[0], lane = gid & 15, tile = gid >> 4;
      uint32_t pow[8];
      b3_80_from_cv(pow, prehash_cv, input + 64, first + gid);
      sha3_words(pow);
      auto hash32 = reinterpret_cast<uint32_t*>(hashes);
      for (unsigned i = 0; i < 8; ++i) hash32[(size_t)gid * 8 + i] = pow[i];
      // Each DPAS lane consumes four consecutive nibble values as one word.
      for (unsigned k = 0; k < 16; ++k) {
        const uint32_t bytes = pow[k >> 1] >> (16 * (k & 1));
        vectors[static_cast<size_t>(tile) * 256 + k * 16 + lane] =
            ((bytes >> 4) & 15u) | ((bytes & 15u) << 8) | (((bytes >> 12) & 15u) << 16) | (((bytes >> 8) & 15u) << 24);
      }
    });
  });
}

// Multiply packed vectors by the job matrix and fold nibble products into the original hashes.
template <unsigned Width> static sycl::event multiply_esimd(State& s, unsigned count) {
  const int8_t* matrix = reinterpret_cast<int8_t*>(s.matrix.get());
  const int8_t* vectors = reinterpret_cast<int8_t*>(s.vectors.get());
  const uint8_t* hashes = s.hashes;
  uint8_t* mixed = s.mixed;
  const unsigned stride = s.capacity;
  return s.queue.submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(mom_round_up_size(count, 16) / 16),
                   [=](sycl::id<1> id) SYCL_ESIMD_KERNEL MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const size_t tile = id[0];
      for (unsigned band = 0; band < 8; ++band) {
        esimd::simd<int32_t, 128> acc = 0;
        for (unsigned chunk = 0; chunk < 2; ++chunk) {
          auto a = esimd::block_load<int8_t, 256>(matrix + (band * 2 + chunk) * 256);
          auto b = esimd::block_load<int8_t, 512>(vectors + tile * 1024 + chunk * 512);
          acc = mom::intel_matrix::dpas_8x16x32<Width>(acc, b, a);
        }
        esimd::simd<uint32_t, 128> nibble = (acc & 15) ^ ((acc >> 4) & 15) ^ ((acc >> 8) & 15);
        const esimd::simd<uint32_t, 16> hash_offsets(0, 32);
        for (unsigned pair = 0; pair < 4; ++pair) {
          const unsigned byte = band * 4 + pair;
          const auto hi = nibble.template select<16, 1>(pair * 32), lo = nibble.template select<16, 1>(pair * 32 + 16);
          const esimd::simd<uint8_t, 16> packed = esimd::convert<uint8_t>((hi << 4) | lo);
          const auto original = esimd::gather<uint8_t, 16>(hashes + tile * 512 + byte, hash_offsets);
          esimd::block_store<uint8_t, 16>(mixed + (size_t)byte * stride + tile * 16, original ^ packed);
        }
      }
    });
  });
}

// Hash the ESIMD mixed output and atomically publish one qualifying nonce.
static sycl::event finalize(State& s, uint64_t first, unsigned count, bool is_test) {
  const uint8_t* mixed = s.mixed;
  const unsigned stride = s.capacity;
  const uint8_t* target = s.target;
  PowHits<>* result = s.result;
  return s.queue.submit([&](sycl::handler& h) {
    h.parallel_for<FinalKernel>(sycl::range<1>(count), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned gid = id[0];
      uint32_t block[8], pow[8];
      for (unsigned i = 0; i < 32; ++i) reinterpret_cast<uint8_t*>(block)[i] = mixed[(size_t)i * stride + gid];
      b3_32(pow, block);
      // ESIMD runs only on little-endian Intel GPUs, matching the packed block view above.
      const uint8_t* const hash = reinterpret_cast<const uint8_t*>(pow);
      if ((is_test && gid == 0) || mom_meets_target_le(hash, target)) mom_store_pow_hit(result, first + gid, hash);
    });
  });
}
#endif

#ifdef MOM_SYCL_HAS_HIP
// Hash each nonce into the row-major nibble-vector layout consumed by HIP WMMA.
static sycl::event prehash_amd(State& s, uint64_t first, unsigned count) {
  const uint8_t* input = s.input;
  const Blake3Cv prehash_cv = s.prehash_cv;
  uint8_t* hashes = s.hashes;
  return s.queue.submit([&](sycl::handler& h) {
    h.parallel_for<AmdPrehashKernel>(sycl::range<1>(count), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned gid = id[0];
      uint32_t pow[8];
      b3_80_from_cv(pow, prehash_cv, input + 64, first + gid);
      sha3_words(pow);
      const uint8_t* bytes = reinterpret_cast<const uint8_t*>(pow);
      for (unsigned i = 0; i < 32; ++i) hashes[(size_t)gid * 32 + i] = bytes[i];
    });
  });
}

// Fold HIP WMMA products into the original hashes before the final target check.
static sycl::event finalize_amd(State& s, uint64_t first, unsigned count, bool is_test) {
  const uint8_t* mixed = s.mixed;
  const uint8_t* target = s.target;
  PowHits<>* result = s.result;
  return s.queue.submit([&](sycl::handler& h) {
    h.parallel_for<AmdFinalKernel>(sycl::range<1>(count), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned gid = id[0];
      uint32_t pow_words[8];
      uint8_t* pow = reinterpret_cast<uint8_t*>(pow_words);
      uint32_t block_words[8];
      uint8_t* block = reinterpret_cast<uint8_t*>(block_words);
      for (unsigned i = 0; i < 32; ++i) block[i] = mixed[(size_t)gid * 32 + i];
      b3_32(pow_words, block_words);
      if ((is_test && gid == 0) || mom_meets_target_le(pow, target)) mom_store_pow_hit(result, first + gid, pow);
    });
  });
}
#endif
