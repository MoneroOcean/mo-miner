// Scratch access and consensus stages; host-only operation fixtures exclude these kernels.
template <bool Native> inline uint64_t scratch_load(const uint64_t* p) {
#if defined(__NVPTX__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(__CUDA_ARCH__))
  if constexpr (Native) {
    uint64_t value;
    asm("ld.global.cg.u64 %0, [%1];" : "=l"(value) : "l"(p));
    return value;
  }
#else
  (void)Native;
#endif
  return *p;
}

// Load two neighbouring scratch words in one ordered 16-byte access (p 16-byte aligned). Volatile keeps it after the
// preceding dependent stores, which the stage-3 window below relies on.
template <bool Native> inline void scratch_load2(const uint64_t* p, uint64_t& x, uint64_t& y) {
#if defined(__NVPTX__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(__CUDA_ARCH__))
  if constexpr (Native) {
    asm volatile("ld.global.cg.v2.u64 {%0,%1}, [%2];" : "=l"(x), "=l"(y) : "l"(p));
    return;
  }
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if constexpr (Native) {
    __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60)) {
      asm volatile("ld.global.v2.u64 %{%0,%1%}, [%2];" : "=l"(x), "=l"(y) : "l"(p) : "memory");
      return;
    })
  }
#else
  (void)Native;
#endif
  x = p[0];
  y = p[1];
}

// Store dependent scratch words with the cache policy paired with scratch_load.
template <bool Native> inline void scratch_store(uint64_t* p, uint64_t value) {
#if defined(__NVPTX__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(__CUDA_ARCH__))
  if constexpr (Native) {
    asm volatile("st.global.wt.u64 [%0], %1;" ::"l"(p), "l"(value));
    return;
  }
#else
  (void)Native;
#endif
  *p = value;
}

// Read one stage-3 scratch word through the backend-specific gather path.
template <bool Esimd> inline uint64_t stage3_load(const uint64_t* p) {
#ifdef MOM_XELISHASHV3_ESIMD
  if constexpr (Esimd) {
    constexpr auto properties = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                  esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<8>};
    return esimd::gather<uint64_t, 1, 1>(p, esimd::simd<uint64_t, 1>(0), properties)[0];
  } else return *p;
#else
  (void)Esimd;
  return *p;
#endif
}

// Write one stage-3 scratch word through the backend-specific scatter path.
template <bool Esimd> inline void stage3_store(uint64_t* p, uint64_t value) {
#ifdef MOM_XELISHASHV3_ESIMD
  if constexpr (Esimd) {
    constexpr auto properties =
        esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                          esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<8>};
    esimd::scatter<uint64_t, 1, 1>(p, esimd::simd<uint64_t, 1>(0), esimd::simd<uint64_t, 1>(value), properties);
    return;
  } else *p = value;
#else
  (void)Esimd;
  *p = value;
#endif
}
// Order scratch scatters before dependent gathers on the affected Windows ESIMD runtime.
template <bool Esimd> inline void stage3_order_writes() {
#if defined(MOM_XELISHASHV3_ESIMD) && defined(_WIN32)
  if constexpr (Esimd) {
    // Windows Level Zero has returned stale L2 data after the dependent scatters on some boots.
    // Keep the narrow group scope, but clean dirty lines before this work-item reads them again.
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::clean, esimd::fence_scope::group>();
  }
#else
  (void)Esimd;
#endif
}

// Generate one ChaCha stream block from the stage key and nonce words, counter, and round count.
inline void chacha_block_words(uint32_t out[16], const uint32_t key[8], const uint32_t nonce[3], uint32_t counter) {
  uint32_t x[16] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
  for (unsigned i = 0; i < 8; ++i) x[4 + i] = key[i];
  x[12] = counter;
  for (unsigned i = 0; i < 3; ++i) x[13 + i] = nonce[i];
  uint32_t v[16];
  for (unsigned i = 0; i < 16; ++i) v[i] = x[i];
#define QR(a, b, c, d)                 \
  v[a] += v[b];                        \
  v[d] = mom_rotate(v[d] ^ v[a], 16u); \
  v[c] += v[d];                        \
  v[b] = mom_rotate(v[b] ^ v[c], 12u); \
  v[a] += v[b];                        \
  v[d] = mom_rotate(v[d] ^ v[a], 8u);  \
  v[c] += v[d];                        \
  v[b] = mom_rotate(v[b] ^ v[c], 7u)
  for (unsigned round = 0; round < 4; ++round) {
    QR(0, 4, 8, 12);
    QR(1, 5, 9, 13);
    QR(2, 6, 10, 14);
    QR(3, 7, 11, 15);
    QR(0, 5, 10, 15);
    QR(1, 6, 11, 12);
    QR(2, 7, 8, 13);
    QR(3, 4, 9, 14);
  }
#undef QR
  for (unsigned i = 0; i < 16; ++i) out[i] = v[i] + x[i];
}

// Generate one ChaCha stream block from the little-endian key and nonce bytes.
inline void chacha_block(uint32_t out[16], const uint8_t key[32], const uint8_t nonce[12], uint32_t counter) {
  uint32_t key_words[8], nonce_words[3];
  for (unsigned i = 0; i < 8; ++i) key_words[i] = load32_le_dev(key + 4 * i);
  for (unsigned i = 0; i < 3; ++i) nonce_words[i] = load32_le_dev(nonce + 4 * i);
  chacha_block_words(out, key_words, nonce_words, counter);
}

// Stage 1 derives one nonce's scratchpad with BLAKE3-keyed ChaCha blocks.
template <unsigned Lanes>
inline void stage1(const uint8_t source[112], uint64_t* scratch, uint64_t nonce, unsigned lane) {
  uint8_t input[112], buffer[64], key[32], chain_nonce[12];
  for (unsigned i = 0; i < 112; ++i) input[i] = source[i];
  for (unsigned i = 0; i < 8; ++i) input[40 + i] = nonce >> (8 * (7 - i));
  blake3_dev(buffer, 32, input, 112);
  for (unsigned i = 0; i < 12; ++i) chain_nonce[i] = buffer[i];
  uint32_t* dst = reinterpret_cast<uint32_t*>(scratch);
  constexpr unsigned blocks = (BYTES / 4) / 64;
  for (unsigned chunk = 0; chunk < 4; ++chunk) {
    if (chunk)
      for (unsigned i = 0; i < 32; ++i) buffer[i] = key[i];
    for (unsigned i = 0; i < 32; ++i) buffer[32 + i] = chunk * 32 + i < 112 ? input[chunk * 32 + i] : 0;
    blake3_dev(key, 32, buffer, 64);
    uint32_t* const chunk_words = dst + chunk * blocks * 16;
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // Decode the key and nonce once per chunk, and write each block with four 16-byte stores (blocks are 64-byte
    // aligned): byte-wise key reads and scalar stores cost NVIDIA more than the ChaCha rounds' share of stage 1.
    uint32_t key_words[8], nonce_words[3];
    for (unsigned i = 0; i < 8; ++i) key_words[i] = load32_le_dev(key + 4 * i);
    for (unsigned i = 0; i < 3; ++i) nonce_words[i] = load32_le_dev(chain_nonce + 4 * i);
    for (unsigned block = lane; block < blocks - 1; block += Lanes) {
      uint32_t words[16];
      chacha_block_words(words, key_words, nonce_words, block);
      auto* const out = reinterpret_cast<sycl::uint4*>(chunk_words + block * 16);
      for (unsigned q = 0; q < 4; ++q)
        out[q] = sycl::uint4(words[4 * q], words[4 * q + 1], words[4 * q + 2], words[4 * q + 3]);
    }
#else
    for (unsigned block = lane; block < blocks - 1; block += Lanes)
      chacha_block(chunk_words + block * 16, key, chain_nonce, block);
#endif
    // All lanes need the final block to seed the next chunk. Only its owning lane writes it.
    if (chunk + 1 < 4 || lane == (blocks - 1) % Lanes) {
      uint32_t last[16];
      chacha_block(last, key, chain_nonce, blocks - 1);
      if (lane == (blocks - 1) % Lanes)
        for (unsigned i = 0; i < 16; ++i) chunk_words[(blocks - 1) * 16 + i] = last[i];
      for (unsigned i = 0; i < 12; ++i) chain_nonce[i] = static_cast<uint8_t>(last[13 + i / 4] >> (8 * (i & 3)));
    }
  }
}

// Delayed-walk scratch accesses: NVPTX cache-policy loads and stores, or ESIMD gathers and scatters.
template <bool Native, bool Esimd> inline uint64_t walk_load(const uint64_t* p) {
  if constexpr (Esimd) return stage3_load<true>(p);
  else return scratch_load<Native>(p);
}
template <bool Native, bool Esimd> inline void walk_store(uint64_t* p, uint64_t value) {
  if constexpr (Esimd) stage3_store<true>(p, value);
  else scratch_store<Native>(p, value);
}

// The next iteration's A-row word. AdaptiveCpp's generic IR leaves this load at the loop head, behind the use of t (SM
// 7.0 and 7.5 SASS). Issue it beside t on both, independently of the arithmetic selection.
template <bool Native, bool Esimd> inline uint64_t walk_load_next_a(const uint64_t* p) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const int sm = mom::nvidia::ptx_target_sm(60);
  if (sm == 75 || mom::nvidia::xelishashv3_merged_walk(sm)) return *static_cast<const volatile uint64_t*>(p);
#endif
  return walk_load<Native, Esimd>(p);
}

// Run the data-dependent mixing loop in one work-item per nonce; scratch accesses remain sequential.
template <bool Native, bool Esimd = false, bool Fp64 = true, bool Runs = false, bool Delayed = false>
inline void stage3(uint64_t* scratch, const double* lut) {
  // Stage 3 is the consensus-critical dependent walk. NVPTX, and ESIMD when Delayed (Linux Battlemage, State), overlap
  // one iteration's reads/writes; other devices keep the straight-line ordering.
  uint64_t* a_mem = scratch;
  uint64_t* b_mem = scratch + HALF;
  uint64_t addr_a = stage3_load<Esimd>(b_mem + HALF - 1), addr_b = stage3_load<Esimd>(a_mem + HALF - 1) >> 32;
  uint32_t r = 0;
  for (uint32_t i = 0; i < 2; ++i) {
    uint64_t ma = stage3_load<Esimd>(a_mem + map_index<Esimd>(addr_a)),
             mb = stage3_load<Esimd>(b_mem + map_index<Esimd>(ma ^ addr_b));
    aes_round<Esimd>(mb, ma);
    uint64_t result = ~(mb ^ ma);
    // The NVIDIA schedule delays each dependent load and store by one step. AdaptiveCpp's single-pass
    // CUDA build defines neither __NVPTX__ nor __CUDA_ARCH__, so its worker (NVIDIA below SM 8.0) names
    // the route explicitly: Tesla V100S 6.26 -> 6.79 KH/s.
#if defined(__NVPTX__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(__CUDA_ARCH__)) || \
    defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    constexpr bool delayed = true;
#else
    constexpr bool delayed = Delayed;
#endif
    if constexpr (delayed) {
      uint64_t read_a = map_index<Esimd>(result), next_a = walk_load<Native, Esimd>(a_mem + read_a), write_a = HALF + 1,
               write_b = HALF + 1, pending_t = 0;
      uint32_t pending_ij = 0;
      bool pending = false;
      // The sequential word c = scratch[r] is read as whole 128-byte runs (16 words, r advances by one per iteration
      // and the scratchpad is 128-byte aligned): the run costs the DRAM about what one 8-byte read did, which a
      // same-board probe puts at 2.3 % of the stage at 2,304 scratchpads (463 -> 474 M iterations/s). Every store into
      // the run after it was read also updates the copy; the pending store of the previous iteration is forwarded below.
      // Both CUDA workers can specialize the load on targets where the sequential line is evicted between steps.
#if (defined(__NVPTX__) && !defined(MOM_SYCL_ADAPTIVECPP)) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      constexpr bool runs = Runs;
#else
      constexpr bool runs = false;
#endif
      // DPC++ scalarizes the fixed-index window. AdaptiveCpp on SM 6.1 keeps it
      // addressable even with unrolling, so retain the indexed buffer there.
#if defined(__NVPTX__) && !defined(MOM_SYCL_ADAPTIVECPP)
      constexpr bool shift_run = runs;
#else
      constexpr bool shift_run = false;
#endif
      uint64_t run[16];
      uint32_t run_base = 0;
      for (uint32_t j = 0; j < HALF; ++j) {
        const uint64_t a = pending && write_a == read_a ? pending_t : next_a,
                       baddr = map_index<Esimd>(a ^ ~rotr64(result, r));
        if (runs && !(r & 15)) {
          run_base = r;
          for (unsigned q = 0; q < 16; q += 2) scratch_load2<Native>(scratch + r + q, run[q], run[q + 1]);
        }
        uint64_t b = walk_load<Native, Esimd>(b_mem + baddr), old_a = 0, old_b = 0, pending_b = 0,
                 c = runs ? run[shift_run ? 0 : r & 15] : walk_load<Native, Esimd>(scratch + r);
        if (pending) {
          old_a = walk_load<Native, Esimd>(a_mem + write_a);
          old_b = walk_load<Native, Esimd>(b_mem + write_b);
          pending_b = old_b ^ old_a ^ rotr64(pending_t, pending_ij);
          if (write_a == r) c = pending_t;
          else if (write_b + HALF == r) c = pending_b;
        }
        r = r < WORDS - 1 ? r + 1 : 0;
        const uint32_t op = rotl64(result, static_cast<uint32_t>(c)) & 15;
        if (pending) {
          if (write_b == baddr) b = pending_b;
          walk_store<Native, Esimd>(b_mem + write_b, pending_b);
          walk_store<Native, Esimd>(a_mem + write_a, pending_t);
          stage3_order_writes<Esimd>();
          if constexpr (runs && !shift_run) {
            if (write_b + HALF - run_base < 16) run[write_b + HALF - run_base] = pending_b;
            if (write_a - run_base < 16) run[write_a - run_base] = pending_t;
          }
        }
        if constexpr (shift_run) {
          // Each pass consumes one half in complete runs. Only its own pending write
          // can affect a future word. The current word has already been forwarded.
          static_assert(HALF % 16 == 0);
          const uint64_t offset = (i ? write_b : write_a) - j;
          if (pending && offset < 16) {
#pragma unroll
            for (unsigned q = 1; q < 16; ++q)
              if (offset == q) run[q] = i ? pending_b : pending_t;
          }
#pragma unroll
          for (unsigned q = 0; q < 15; ++q) run[q] = run[q + 1];
        }
        const uint64_t v = operation<Esimd, Fp64>(op, a, b, c, r, result, i, j, lut);
        const uint64_t seed = v ^ result;
        result = rotl64(seed, r);
        const uint64_t idx = map_index<Esimd>(seed);
        read_a = map_index<Esimd>(result);
        next_a = walk_load_next_a<Native, Esimd>(a_mem + read_a);
#if defined(__NVPTX__) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
        // Select the half before loading. Both halves fit in one 32-bit word index,
        // and NVPTX can issue one warp load instead of two complementary predicates.
        const uint32_t row = (murmur(v) >> 58) & 1;
        pending_t = walk_load<Native, Esimd>(scratch + (row * uint32_t{HALF} + static_cast<uint32_t>(idx))) ^ result;
#else
        pending_t =
            (murmur(v) & (1ULL << 58) ? walk_load<Native, Esimd>(b_mem + idx) : walk_load<Native, Esimd>(a_mem + idx)) ^
            result;
#endif
        write_a = map_index<Esimd>(pending_t ^ result ^ 0x9e3779b97f4a7c15ULL);
        write_b = map_index<Esimd>(write_a ^ ~result ^ 0xd2b74407b1ce6e93ULL);
        pending_ij = i + j;
        pending = true;
      }
      if (pending) {
        const uint64_t old_a = walk_load<Native, Esimd>(a_mem + write_a),
                       old_b = walk_load<Native, Esimd>(b_mem + write_b);
        walk_store<Native, Esimd>(b_mem + write_b, old_b ^ old_a ^ rotr64(pending_t, pending_ij));
        walk_store<Native, Esimd>(a_mem + write_a, pending_t);
        stage3_order_writes<Esimd>();
      }
    } else {
      for (uint32_t j = 0; j < HALF; ++j) {
        const uint64_t a = stage3_load<Esimd>(a_mem + map_index<Esimd>(result)),
                       b = stage3_load<Esimd>(b_mem + map_index<Esimd>(a ^ ~rotr64(result, r))),
                       c = stage3_load<Esimd>(scratch + r);
        r = r < WORDS - 1 ? r + 1 : 0;
        const uint64_t v = operation<Esimd, Fp64>(rotl64(result, static_cast<uint32_t>(c)) & 15, a, b, c, r, result, i,
                                                  j, lut),
                       seed = v ^ result;
        result = rotl64(seed, r);
        const uint64_t idx = map_index<Esimd>(seed),
                       t = (murmur(v) & (1ULL << 58) ? stage3_load<Esimd>(b_mem + idx)
                                                     : stage3_load<Esimd>(a_mem + idx)) ^
                           result,
                       ia = map_index<Esimd>(t ^ result ^ 0x9e3779b97f4a7c15ULL),
                       ib = map_index<Esimd>(ia ^ ~result ^ 0xd2b74407b1ce6e93ULL),
                       old = stage3_load<Esimd>(a_mem + ia), old_b = stage3_load<Esimd>(b_mem + ib);
        stage3_store<Esimd>(a_mem + ia, t);
        stage3_store<Esimd>(b_mem + ib, old_b ^ old ^ rotr64(t, i + j));
        // Only this work-item consumes the dependent stores; avoid a system-wide commit fence.
        stage3_order_writes<Esimd>();
      }
    }
    addr_a = modpow<Esimd, Fp64>(addr_a, addr_b, result);
    addr_b = isqrt64<Esimd>(result) * (r + 1) * isqrt64<Esimd>(addr_a);
  }
}

// Compress one scratch block while retaining the BLAKE3 chaining-value word layout.
inline void b3_scratch_cv(uint32_t cv[8], const uint32_t* m, uint64_t counter, uint32_t flags) {
  uint32_t st[16];
  b3_compress_words(cv, m, counter, 64, flags, st);
  for (unsigned i = 0; i < 8; ++i) cv[i] = st[i];
}

// Combine two BLAKE3 tree nodes; only the final parent sets ROOT.
inline void b3_parent(const uint32_t left[8], const uint32_t right[8], uint32_t out[8], bool root) {
  uint32_t m[16], cv[8];
  for (unsigned i = 0; i < 8; ++i) {
    cv[i] = B3_IV[i];
    m[i] = left[i];
    m[i + 8] = right[i];
  }
  b3_scratch_cv(cv, m, 0, 4u | (root ? 8u : 0u));
  for (unsigned i = 0; i < 8; ++i) out[i] = cv[i];
}

inline void b3_scratch_chunk(const uint32_t* words, unsigned chunk, uint32_t cv[8]) {
  for (unsigned i = 0; i < 8; ++i) cv[i] = B3_IV[i];
  for (unsigned block = 0; block < 16; ++block) {
    const uint32_t* const m = words + chunk * 256 + block * 16;
    const uint32_t flags = (block == 0 ? 1u : 0u) | (block == 15 ? 2u : 0u);
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // Neighbouring lanes hash chunks 1 KiB apart, so every word load touched a separate line per lane; read each
    // 64-byte block with four 16-byte loads instead (blocks are 64-byte aligned within the scratchpad).
    uint32_t block_words[16];
    for (unsigned q = 0; q < 4; ++q) {
      const sycl::uint4 v = reinterpret_cast<const sycl::uint4*>(m)[q];
      block_words[4 * q] = v.x();
      block_words[4 * q + 1] = v.y();
      block_words[4 * q + 2] = v.z();
      block_words[4 * q + 3] = v.w();
    }
    b3_scratch_cv(cv, block_words, chunk, flags);
#else
    b3_scratch_cv(cv, m, chunk, flags);
#endif
  }
}

#ifdef MOM_XELISHASHV3_PARALLEL_SCRATCH
// Each group reduces one scratchpad. Lane zero emits the root after the last merge. Node words are stored word-major
// (word i of node c at nodes[i * ScratchChunks + c]), so the lanes of one merge level read and write neighbouring
// banks; node-major storage put up to sixteen lanes on one bank.
inline bool stage4_parallel(sycl::nd_item<1> it, const uint64_t* scratch, uint32_t* nodes, uint8_t hash[32]) {
  const unsigned lane = it.get_local_linear_id();
  const auto* words = reinterpret_cast<const uint32_t*>(scratch);
  for (unsigned chunk = lane; chunk < ScratchChunks; chunk += ScratchLanes) {
    uint32_t cv[8];
    b3_scratch_chunk(words, chunk, cv);
    for (unsigned i = 0; i < 8; ++i) nodes[i * ScratchChunks + chunk] = cv[i];
  }
  // An unpaired subtree stays in place until its sibling is ready at a larger stride.
  for (unsigned stride = 1; stride < ScratchChunks; stride *= 2) {
    sycl::group_barrier(it.get_group());
    for (unsigned left = 2 * stride * lane; left + stride < ScratchChunks; left += 2 * stride * ScratchLanes) {
      uint32_t l[8], r[8];
      for (unsigned i = 0; i < 8; ++i) {
        l[i] = nodes[i * ScratchChunks + left];
        r[i] = nodes[i * ScratchChunks + left + stride];
      }
      b3_parent(l, r, l, 2 * stride >= ScratchChunks);
      for (unsigned i = 0; i < 8; ++i) nodes[i * ScratchChunks + left] = l[i];
    }
  }
  if (lane != 0) return false;
  for (unsigned i = 0; i < 8; ++i) store32_le_dev(hash + 4 * i, nodes[i * ScratchChunks]);
  return true;
}
#endif

// Stage 4 reduces the scratchpad through the algorithm's BLAKE3 tree and emits the final hash.
inline void stage4(const uint64_t* scratch, uint8_t hash[32]) {
  const uint32_t* words = reinterpret_cast<const uint32_t*>(scratch);
  uint32_t stack[10][8];
  unsigned n = 0;
  for (unsigned chunk = 0; chunk < ScratchChunks; ++chunk) {
    b3_scratch_chunk(words, chunk, stack[n]);
    ++n;
    for (uint64_t merges = chunk + 1; !(merges & 1) && n > 1; merges >>= 1) {
      b3_parent(stack[n - 2], stack[n - 1], stack[n - 2], false);
      --n;
    }
  }
  while (n > 2) {
    b3_parent(stack[n - 2], stack[n - 1], stack[n - 2], false);
    --n;
  }
  uint32_t root[8];
  b3_parent(stack[0], stack[1], root, true);
  for (unsigned i = 0; i < 8; ++i) store32_le_dev(hash + 4 * i, root[i]);
}
