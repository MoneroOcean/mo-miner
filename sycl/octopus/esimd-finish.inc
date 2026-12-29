#if defined(OCTOPUS_ESIMD)

// Permute independent Keccak states across ESIMD lanes without changing scalar lane order.
template <int Width> inline void native_keccak_esimd(octopus_esimd::simd<uint64_t, Width> (&state)[25]) {
  using Word = octopus_esimd::simd<uint64_t, Width>;
  static constexpr uint64_t round_constants[24] = {
      0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808AULL, 0x8000000080008000ULL, 0x000000000000808BULL,
      0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008AULL, 0x0000000000000088ULL,
      0x0000000080008009ULL, 0x000000008000000AULL, 0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL,
      0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800AULL, 0x800000008000000AULL,
      0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
  };
  static constexpr unsigned rotations[24] = {
      1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
  };
  static constexpr unsigned permutation[24] = {
      10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
  };

  // Keep the round loop visible to the compiler; the fixed-width Keccak steps stay in registers.
#pragma unroll 1
  for (unsigned round = 0; round < 24; ++round) {
    Word column[5];
#pragma unroll
    for (unsigned x = 0; x < 5; ++x)
      column[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
#pragma unroll
    for (unsigned x = 0; x < 5; ++x) {
      const Word rotated = (column[(x + 1) % 5] << 1) | (column[(x + 1) % 5] >> 63);
      const Word d = column[(x + 4) % 5] ^ rotated;
#pragma unroll
      for (unsigned y = 0; y < 25; y += 5) state[x + y] ^= d;
    }

    Word t = state[1];
#pragma unroll
    for (unsigned i = 0; i < 24; ++i) {
      const unsigned index = permutation[i];
      const Word previous = state[index];
      state[index] = (t << rotations[i]) | (t >> (64 - rotations[i]));
      t = previous;
    }
#pragma unroll
    for (unsigned y = 0; y < 25; y += 5) {
#pragma unroll
      for (unsigned x = 0; x < 5; ++x) column[x] = state[y + x];
#pragma unroll
      for (unsigned x = 0; x < 5; ++x) state[y + x] = column[x] ^ ((~column[(x + 1) % 5]) & column[(x + 2) % 5]);
    }
    state[0] ^= Word(round_constants[round]);
  }
}

template <unsigned HashesPerThread> class OctopusSyclNativeFusedIntel;
class OctopusSyclNativeWalkIntel;

// A walk that computes its products (NativeWalkEsimd) keeps a band of 8 nonce groups in its work-group's SLM: the
// A planes of the batch whose products it computes, then two generations of the band's products (8 rows of NativeN),
// the batch's own and the one its hashes read.
constexpr unsigned NativeWalkSlmA = NativeProducts * 8 * NativeK;
constexpr unsigned NativeWalkSlmProducts = 8 * NativeN * sizeof(NativeProduct);
constexpr unsigned native_walk_slm_products(const unsigned batch) {
  return NativeWalkSlmA + (batch & 1) * NativeWalkSlmProducts;
}

// Keccak and the DAG mix share an ESIMD work-item, avoiding intermediate USM buffers.
// Two independent hashes reduce per-work-item state on width-8 devices and width-16 retains four; Linux Alchemist
// (A770) runs one per work-item, which lowers register pressure there. Persistent: the hashes of NativeWalkEsimd.
template <unsigned HashesPerThread, bool Persistent = false> struct NativeFinishEsimd {
  const uint8_t* header;
  const uint32_t* dag;
  FastModData page_mod;
  const NativeProduct* products;
  uint64_t start;
  uint32_t count;
  const uint8_t* target;
  Result* result;
  bool is_test;

  // HashesPerThread hashes of the batch at `start`. With Persistent their products are the band's rows at SLM offset
  // slm_products, the pages bypass L3, and between(access) runs between issuing a step's page loads and consuming
  // them. Inlined before any optimization: the finish kernels stay the code they were with this as their body.
  template <class Between>
  [[gnu::always_inline]] SYCL_ESIMD_FUNCTION void
  hashes(const sycl::id<1> id, [[maybe_unused]] const unsigned slm_products, const Between between) const {
    using Word = octopus_esimd::simd<uint64_t, HashesPerThread>;
    constexpr auto properties = octopus_esimd::properties{
        octopus_esimd::cache_hint_L1<octopus_esimd::cache_hint::uncached>,
        octopus_esimd::cache_hint_L2<octopus_esimd::cache_hint::cached>, octopus_esimd::alignment<4>};
    const unsigned first_nonce = static_cast<unsigned>(id[0]) * HashesPerThread;
    const octopus_esimd::simd<uint32_t, ACCESSES> offsets(0, NativeSubgroup * 4);
    octopus_esimd::simd<uint32_t, ACCESSES> polynomial[HashesPerThread];

#pragma unroll
    for (unsigned parallel = 0; parallel < HashesPerThread; ++parallel) {
      const unsigned nonce_index = first_nonce + parallel;
      const unsigned group = nonce_index / NativeSubgroup, group_lane = nonce_index & (NativeSubgroup - 1);
      if constexpr (Persistent) {
        polynomial[parallel] = octopus_esimd::slm_gather<uint32_t, ACCESSES>(
            offsets + (slm_products + (group & 7) * NativeN * 4 + group_lane * 4));
      } else {
        const uint32_t* const row =
            reinterpret_cast<const uint32_t*>(products) + static_cast<size_t>(group) * NativeN + group_lane;
        polynomial[parallel] = octopus_esimd::gather<uint32_t, ACCESSES>(row, offsets);
      }
    }

    octopus_esimd::simd<uint64_t, HashesPerThread> polynomial_hash = 0;
#pragma unroll
    for (unsigned point = 0; point < ACCESSES; ++point) {
      octopus_esimd::simd<uint64_t, HashesPerThread> value;
#pragma unroll
      for (unsigned parallel = 0; parallel < HashesPerThread; ++parallel)
        value[parallel] = static_cast<uint64_t>(polynomial[parallel][point]);
      polynomial_hash = polynomial_hash * static_cast<uint64_t>(FNV_PRIME) ^ value;
    }

    Word state[25];
#pragma unroll
    for (unsigned word = 0; word < 25; ++word) state[word] = Word(0);
#pragma unroll
    for (unsigned word = 0; word < 4; ++word) state[word] = Word(load64_le_dev(header + word * 8));
    state[4] = polynomial_hash;
    state[5] = Word(1);
    state[8] = Word(0x8000000000000000ULL);
    native_keccak_esimd<HashesPerThread>(state);

    Word seed_state[8];
#pragma unroll
    for (unsigned word = 0; word < 8; ++word) seed_state[word] = state[word];

    octopus_esimd::simd<uint32_t, PAGE_WORDS> mix[HashesPerThread];
    uint32_t initial[HashesPerThread];
#pragma unroll
    for (unsigned parallel = 0; parallel < HashesPerThread; ++parallel) {
      initial[parallel] = static_cast<uint32_t>(seed_state[0][parallel]);
#pragma unroll
      for (unsigned word = 0; word < CACHE_NODE_WORDS; ++word) {
        const uint64_t seed_word = seed_state[word / 2][parallel];
        const uint32_t value = (word & 1U) ? static_cast<uint32_t>(seed_word >> 32) : static_cast<uint32_t>(seed_word);
#pragma unroll
        for (unsigned repeat = 0; repeat < PAGE_WORDS / CACHE_NODE_WORDS; ++repeat)
          mix[parallel][repeat * CACHE_NODE_WORDS + word] = value;
      }
    }

#pragma unroll
    for (unsigned access = 0; access < ACCESSES; ++access) {
      octopus_esimd::simd<uint32_t, PAGE_WORDS> values[HashesPerThread];
#pragma unroll
      for (unsigned parallel = 0; parallel < HashesPerThread; ++parallel) {
        const uint32_t address =
            fnv_dev(initial[parallel] ^ access ^ polynomial[parallel][access], mix[parallel][access]);
        const uint32_t page = fast_mod_dev(address, page_mod);
        if constexpr (Persistent) {
          constexpr auto past_l3 = octopus_esimd::properties{
              octopus_esimd::cache_hint_L1<octopus_esimd::cache_hint::streaming>,
              octopus_esimd::cache_hint_L2<octopus_esimd::cache_hint::uncached>, octopus_esimd::alignment<4>};
          values[parallel] =
              octopus_esimd::block_load<uint32_t, PAGE_WORDS>(dag + static_cast<size_t>(page) * PAGE_WORDS, past_l3);
        } else {
          values[parallel] =
              octopus_esimd::block_load<uint32_t, PAGE_WORDS>(dag + static_cast<size_t>(page) * PAGE_WORDS, properties);
        }
      }
      between(access);
#pragma unroll
      for (unsigned parallel = 0; parallel < HashesPerThread; ++parallel)
        mix[parallel] = (mix[parallel] * FNV_PRIME) ^ values[parallel];
    }

    Word final_state[25];
#pragma unroll
    for (unsigned word = 0; word < 25; ++word) final_state[word] = Word(0);
#pragma unroll
    for (unsigned word = 0; word < 8; ++word) final_state[word] = seed_state[word];
#pragma unroll
    for (unsigned parallel = 0; parallel < HashesPerThread; ++parallel) {
      octopus_esimd::simd<uint32_t, 16> reduced = mix[parallel].template select<16, 4>(0);
      reduced = (reduced * FNV_PRIME) ^ mix[parallel].template select<16, 4>(1);
      reduced = (reduced * FNV_PRIME) ^ mix[parallel].template select<16, 4>(2);
      reduced = (reduced * FNV_PRIME) ^ mix[parallel].template select<16, 4>(3);
      octopus_esimd::simd<uint32_t, 8> compressed = reduced.select<8, 1>(0);
      compressed = (compressed * FNV_PRIME) ^ reduced.select<8, 1>(8);
#pragma unroll
      for (unsigned word = 0; word < 4; ++word) {
        const uint64_t low = compressed[word * 2];
        const uint64_t high = compressed[word * 2 + 1];
        final_state[8 + word][parallel] = low | (high << 32);
      }
    }
    final_state[12] = Word(1);
    final_state[16] = Word(0x8000000000000000ULL);
    native_keccak_esimd<HashesPerThread>(final_state);

#pragma unroll
    for (unsigned parallel = 0; parallel < HashesPerThread; ++parallel) {
      const uint64_t nonce = (start & ~31ULL) + first_nonce + parallel;
      uint8_t output[HASH_LEN];
#pragma unroll
      for (unsigned word = 0; word < 4; ++word) {
        const uint64_t value = final_state[word][parallel];
        store32_le_dev(output + word * 8, static_cast<uint32_t>(value));
        store32_le_dev(output + word * 8 + 4, static_cast<uint32_t>(value >> 32));
      }
      const bool active = nonce >= start && nonce - start < count;
      if (active && (is_test ? nonce == start : mom_meets_target_be(output, target))) {
        const octopus_esimd::simd<uint32_t, 1> old_index = octopus_esimd::atomic_update<octopus_esimd::atomic_op::add>(
            &result->count, octopus_esimd::simd<uint32_t, 1>(0), octopus_esimd::simd<uint32_t, 1>(1),
            octopus_esimd::simd_mask<1>(1));
        const uint32_t index = old_index[0];
        if (index < GPU_MAX_HITS) {
          result->nonce[index] = nonce;
#pragma unroll
          for (unsigned byte = 0; byte < HASH_LEN; ++byte) result->hash[index][byte] = output[byte];
        }
      }
    }
  }

  SYCL_ESIMD_KERNEL MOM_SYCL_KERNEL_ARGS_RESTRICT void operator()(sycl::id<1> id) const {
    hashes(id, 0, [](unsigned) SYCL_ESIMD_FUNCTION {});
  }
};

template <unsigned HashesPerThread>
static sycl::event native_finish_esimd(sycl::queue& queue, const uint8_t* const header, const uint32_t* const dag,
                                       const FastModData page_mod, const NativeProduct* const products,
                                       const uint64_t start, const uint32_t count, const uint8_t* const target,
                                       Result* const result, const bool is_test) {
  static_assert(HashesPerThread == 1 || HashesPerThread == 2 || HashesPerThread == 4);
  static_assert(NativeSubgroup % HashesPerThread == 0);
  const size_t hashes = static_cast<size_t>(NativeGroups) * NativeSubgroup;
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<OctopusSyclNativeFusedIntel<HashesPerThread>>(
        sycl::range<1>(hashes / HashesPerThread),
        NativeFinishEsimd<HashesPerThread>{header, dag, page_mod, products, start, count, target, result, is_test});
  });
}

// One persistent kernel walks a whole search and computes its products: neither make_a nor the GEMM is a kernel,
// during which no page would be read. A work-group is one band of 8 nonce groups for every batch. Pass p makes batch
// p's A into SLM (8 work-items, one nonce group's planes each), and each of the 32 work-items then walks its eight
// hashes of batch p - 1 in two calls of four, while step s of a call runs K tile s of one of its two 8-row x 16-column
// tiles of batch p's products (K rotated per column tile, as in NativeIntelGemm). The products stay in SLM for the
// next pass, so no A and no product reaches global memory; B must stay in L3, so the pages bypass it.
// The walk stays below its page bound (55.2 MH/s) because the EUs are nearly as scarce as page reads: with every
// page cached this kernel runs at 61 MH/s (123 without its tiles), so a page that returns waits for an EU that other
// threads' Keccak and DPAS hold. The layout is the best of those measured (B580 Linux, MH/s; three kernels per batch
// 44.31): a tile in each call and a step's ten operands loaded before its five DPAS 47.43; each operand loaded right
// before its DPAS 44.7; both tiles in the first call 42.9; the 128-GRF file with 64 work-items of four hashes, where
// the tile fits only plane by plane, 43.7; two hashes per call, which double the Keccak instructions per hash, 32.0.
// The operand loads are not the limit: fixed operands in registers (wrong products) give 48.7.
struct NativeWalkEsimd {
  NativeFinishEsimd<4, true> finish;
  const int8_t* b;
  unsigned batches; // the first pass has no hashes to walk and the last no products to compute

  static constexpr size_t Hashes = static_cast<size_t>(NativeGroups) * NativeSubgroup;
  static constexpr unsigned WorkGroup = 8 * NativeSubgroup / 8; // a band's hashes, eight per work-item
  // A work-item has a column tile for each of its two calls, and a hash as many steps as K has tiles.
  static_assert(2 * WorkGroup == NativeN / 16 && ACCESSES == NativeK / 32);

  SYCL_ESIMD_KERNEL MOM_SYCL_KERNEL_ARGS_RESTRICT void operator()(sycl::nd_item<1> item) const {
    octopus_esimd::slm_init<NativeWalkSlmA + 2 * NativeWalkSlmProducts>();
    const size_t id = item.get_global_id(0);
    const unsigned local = static_cast<unsigned>(item.get_local_id(0));
    for (unsigned batch = 0; batch <= batches; ++batch) {
      if (local < 8 && batch < batches)
        octopus_esimd_make_a<true>(finish.header, finish.start + batch * Hashes,
                                   sycl::id<1>(item.get_group(0) * 8 + local), nullptr);
      octopus_esimd::barrier();
#pragma unroll
      for (unsigned call = 0; call < 2; ++call) {
        const unsigned column_tile = local * 2 + call;
        const int8_t* const tile_b = b + static_cast<size_t>(column_tile) * NativeK * 16;
        // Step `step` of the tile: B from L3, the band's A from SLM. The sums begin at the first step and the
        // products leave at the last: the walk branches after its steps, and the kernel compiler moves DPAS whose
        // sums are first used past that branch there, so that every operand loaded on the way waits in scratch
        // memory.
        octopus_esimd::simd<int32_t, 128> accumulators[NativeProducts];
        const auto tile = [&](const unsigned step) SYCL_ESIMD_FUNCTION {
          constexpr auto in_l3 = octopus_esimd::properties{
              octopus_esimd::cache_hint_L1<octopus_esimd::cache_hint::cached>,
              octopus_esimd::cache_hint_L2<octopus_esimd::cache_hint::cached>, octopus_esimd::alignment<8>};
          const unsigned k = (step + column_tile) % (NativeK / 32);
          octopus_esimd::simd<int8_t, 512> tile_bs[NativeProducts];
          octopus_esimd::simd<int8_t, 256> band_as[NativeProducts];
#pragma unroll
          for (unsigned product = 0; product < NativeProducts; ++product) {
            tile_bs[product] = octopus_esimd::block_load<int8_t, 512>(
                tile_b + static_cast<size_t>(product) * NativeK * NativeN + k * 512, in_l3);
            band_as[product] = octopus_esimd::slm_block_load<int8_t, 256>(product * 8 * NativeK + k * 256);
          }
#pragma unroll
          for (unsigned product = 0; product < NativeProducts; ++product) {
            if (step == 0) accumulators[product] = 0;
            accumulators[product] =
                mom::intel_matrix::dpas_8x16x32<16>(accumulators[product], tile_bs[product], band_as[product]);
          }
          if (step + 1 != NativeK / 32) return;
          octopus_esimd::simd<int64_t, 128> total = NativeToomBias;
#pragma unroll
          for (unsigned product = 0; product < NativeProducts; ++product)
            total += octopus_esimd::convert<int64_t>(accumulators[product]) * native_weight(product);
          octopus_esimd::simd<int32_t, 128> output = native_reduce(total);
#pragma unroll
          for (unsigned row = 0; row < 8; ++row)
            octopus_esimd::slm_block_store<int32_t, 16>(native_walk_slm_products(batch) + row * NativeN * 4 +
                                                            column_tile * 64,
                                                        output.template select<16, 1>(row * 16));
        };
        if (batch == 0) {
          for (unsigned step = 0; step < NativeK / 32; ++step) tile(step);
        } else {
          // The batch before: its nonces, as the host loop cuts a search into batches, and the products its pass
          // wrote.
          const uint64_t first = (finish.start & ~31ULL) + (batch - 1) * Hashes, end = finish.start + finish.count;
          NativeFinishEsimd<4, true> previous = finish;
          previous.start = batch == 1 ? finish.start : first;
          previous.count = static_cast<uint32_t>((end < first + Hashes ? end : first + Hashes) - previous.start);
          // The last pass has no next batch to compute products for: it only walks.
          if (batch == batches)
            previous.hashes(sycl::id<1>(id * 2 + call), native_walk_slm_products(batch - 1),
                            [](unsigned) SYCL_ESIMD_FUNCTION {});
          else previous.hashes(sycl::id<1>(id * 2 + call), native_walk_slm_products(batch - 1), tile);
        }
      }
      // The next pass overwrites A and the generation this pass read.
      octopus_esimd::barrier();
    }
  }

#if defined(MOM_OCTOPUS_INTEL_LARGE_GRF)
  // A work-group and its SLM are one sub-slice's EU threads: 32 of them with the 256-GRF file.
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }
#endif
};

static sycl::event native_walk_esimd(sycl::queue& queue, const uint8_t* const header, const uint32_t* const dag,
                                     const FastModData page_mod, const int8_t* const b, const uint64_t start,
                                     const uint32_t count, const uint8_t* const target, Result* const result,
                                     const bool is_test) {
  constexpr size_t hashes = NativeWalkEsimd::Hashes;
  const unsigned batches = static_cast<unsigned>(((start & 31ULL) + count + hashes - 1) / hashes);
  return queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<OctopusSyclNativeWalkIntel>(
        sycl::nd_range<1>(sycl::range<1>(hashes / 8), sycl::range<1>(NativeWalkEsimd::WorkGroup)),
        NativeWalkEsimd{{header, dag, page_mod, nullptr, start, count, target, result, is_test}, b, batches});
  });
}

#endif // defined(OCTOPUS_ESIMD)
