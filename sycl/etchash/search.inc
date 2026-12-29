// A word at a time across the warp gives consecutive banks, even for the initial seed stores.
// Keep the original layout and page selection on SPIR-V, where the change raises SIMD16 spills.
inline uint32_t etchash_seed_index(uint32_t lane, uint32_t word, [[maybe_unused]] unsigned group_size) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_HAS_HIP)
  return word * group_size + lane;
#else
  return lane * 16 + word;
#endif
}

// Distribute fast_mod_dev's multiply so the increment term is loop invariant. make_fast_mod_data
// sets increment to 0 or 1, so that term fits in 32 bits even when hash is UINT32_MAX.
inline uint32_t etchash_page(const uint32_t hash, const FastModData mod) {
  const uint64_t product = static_cast<uint64_t>(hash) * mod.reciprocal + mod.increment * mod.reciprocal;
  return hash - static_cast<uint32_t>(product >> mod.shift) * mod.divisor;
}

template <bool INLINE_PAIR, unsigned WIDTH> class EtchashSearchKernel; // distinct kernel name per instantiation

// Run body(j) for each of N interleaved hashes. One hash takes no loop at all: an unroll hint on a loop the compiler
// keeps (here, one that runs once) becomes an Intel-only SPIR-V loop control in the portable OpenCL image, while the
// SIMD8 kernel needs the hint (without it the A770 lost 25%).
template <unsigned N, class Body> inline void for_each_hash(Body&& body) {
  if constexpr (N == 1) {
    body(0u);
  } else {
#pragma unroll
    for (unsigned j = 0; j < N; ++j) body(j);
  }
}

inline sycl::vec<uint64_t, 4> etchash_dag_load4(const uint32_t* const p) {
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // The completed DAG is read-only during search, and each lane reads a 32-byte aligned slice.
  // The SSCP JIT selects the read-only cache on SM 6.1.
  __acpp_if_target_sscp(
      if (mom::nvidia::ptx_target_sm(60) == 61) {
        sycl::vec<uint64_t, 4> values;
        asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(values[0]) : "l"(p));
        asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(values[1]) : "l"(p + 2));
        asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(values[2]) : "l"(p + 4));
        asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(values[3]) : "l"(p + 6));
        return values;
      })
#endif
  return *reinterpret_cast<const sycl::vec<uint64_t, 4>*>(p);
}

// GPU etchash search kernel, instantiated for the inlined (fast) and noinline (always-correct) pair
// Keccak. Identical to the 0.7.0 kernel except the two per-nonce Keccaks select their permutation by
// INLINE_PAIR. The caller picks the instantiation per device from State::use_inline_pair().
template <bool INLINE_PAIR, unsigned WIDTH>
static sycl::event etchash_search_kernel(sycl::queue& q, const uint8_t* const d_input, const uint64_t start_nonce,
                                         const uint32_t* const __restrict__ d_dag, const FastModData dag_mod,
                                         const uint32_t intensity, const uint8_t* const d_target,
                                         EtchashResult* const d_result, const bool is_test) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // NVIDIA below SM 8.0: at this kernel's ~92 registers an SM keeps about 20 warps resident. Groups
  // of 64 fill them with half the barrier width; 256 fits only two groups (16 warps), and 32 would
  // hit Turing's 16-block limit (16 warps).
  constexpr unsigned GROUP4_WORKGROUP = 64;
#else
  constexpr unsigned GROUP4_WORKGROUP = 128;
#endif
  constexpr unsigned GROUP4_SEED_WORDS = GROUP4_WORKGROUP * 16;
  if (intensity > std::numeric_limits<uint32_t>::max() - (GROUP4_WORKGROUP - 1))
    throw std::string("Etchash intensity is too large");
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> seeds(sycl::range<1>(GROUP4_SEED_WORDS), h);
#if defined(MOM_SYCL_PORTABLE_OPENCL)
    // Standards-only SPIR-V must not depend on SPV_INTEL_subgroups. The portable specialization
    // exchanges each four-lane team's page/mix words through work-group local memory instead.
    sycl::local_accessor<uint32_t, 1> exchange(sycl::range<1>(GROUP4_WORKGROUP * 2), h);
#endif
    h.parallel_for<EtchashSearchKernel<INLINE_PAIR, WIDTH>>(
        sycl::nd_range<1>(sycl::range<1>(mom_round_up_size(intensity, GROUP4_WORKGROUP)),
                          sycl::range<1>(GROUP4_WORKGROUP)),
        [=](sycl::nd_item<1> item) MOM_REQD_SG(WIDTH) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
      const uint32_t group_hash_base = static_cast<uint32_t>(item.get_group(0)) * GROUP4_WORKGROUP;
      const uint32_t own_hash = group_hash_base + lid;

      if constexpr (mom_sycl_portable_opencl) {
        uint32_t seed[16] = {};
        if (own_hash < intensity) {
          keccak_512_header_nonce_pair_dev<INLINE_PAIR>(d_input, start_nonce + own_hash, seed);
        }
#pragma unroll
        for (unsigned w = 0; w < 16; ++w) seeds[etchash_seed_index(lid, w, GROUP4_WORKGROUP)] = seed[w];
      } else if (own_hash < intensity) {
        uint32_t seed[16];
        keccak_512_header_nonce_pair_dev<INLINE_PAIR>(d_input, start_nonce + own_hash, seed);
#pragma unroll
        for (unsigned w = 0; w < 16; ++w) seeds[etchash_seed_index(lid, w, GROUP4_WORKGROUP)] = seed[w];
      }
      item.barrier(sycl::access::fence_space::local_space);

#if !defined(MOM_SYCL_PORTABLE_OPENCL)
      const auto sg = item.get_sub_group();
      const uint32_t sg_lane = static_cast<uint32_t>(sg.get_local_id()[0]), sg_group4_base = sg_lane & ~3U;
#endif
      const uint32_t lane4 = lid & 3U;
      const uint32_t group4_base = lid & ~3U;

      // On Alchemist, issue four independent DAG reads before consuming their results.
      constexpr unsigned parallel_hashes = WIDTH == 8 ? 4 : 1;
      for (unsigned first = 0; first < 4; first += parallel_hashes) {
        if constexpr (parallel_hashes == 1 && !mom_sycl_portable_opencl) {
          if (group_hash_base + group4_base + first >= intensity) continue;
        }
        uint32_t seed0[parallel_hashes], mixes[parallel_hashes][8];
        for_each_hash<parallel_hashes>([&](unsigned j) {
          const uint32_t owner_lid = group4_base + first + j;
          const bool active = group_hash_base + owner_lid < intensity;
          seed0[j] = active ? seeds[etchash_seed_index(owner_lid, 0, GROUP4_WORKGROUP)] : 0;
#pragma unroll
          for (unsigned w = 0; w < 8; ++w)
            mixes[j][w] = active ? seeds[etchash_seed_index(owner_lid, (lane4 * 8 + w) & 15U, GROUP4_WORKGROUP)] : 0;
        });

        // Each run of eight accesses takes its page seeds from one lane's mix words in order.
        // Unrolling the run makes the word index static, keeping mix in registers; a dynamic
        // index sent mix through local memory on every access (AdaptiveCpp CUDA on Volta).
        for (unsigned run = 0; run < ETHASH_ACCESSES; run += 8) {
          const uint32_t selected_lane = (run & (ETHASH_MIX_WORDS - 1)) >> 3;
#pragma unroll
          for (unsigned selected_word = 0; selected_word < 8; ++selected_word) {
            const unsigned i = run + selected_word;
            sycl::vec<uint64_t, 4> pages[parallel_hashes];
            for_each_hash<parallel_hashes>([&](unsigned j) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_HAS_HIP)
              // Only the selected lane's page is consumed. The others may compute it too,
              // keeping the warp converged through the reciprocal and the shuffle.
              const uint32_t page_candidate = etchash_page(fnv_dev(seed0[j] ^ i, mixes[j][selected_word]), dag_mod);
#else
              const uint32_t page_candidate =
                  lane4 == selected_lane ? fast_mod_dev(fnv_dev(seed0[j] ^ i, mixes[j][selected_word]), dag_mod) : 0;
#endif
              uint32_t page;
#if defined(MOM_SYCL_PORTABLE_OPENCL)
              exchange[lid] = page_candidate;
              item.barrier(sycl::access::fence_space::local_space);
              page = exchange[group4_base + selected_lane];
              item.barrier(sycl::access::fence_space::local_space);
#else
              page = mom_select_from_group(sg, page_candidate, sg_group4_base + selected_lane);
#endif
              const uint32_t base = page * ETHASH_MIX_WORDS + lane4 * 8;
              pages[j] = etchash_dag_load4(d_dag + base);
            });
            for_each_hash<parallel_hashes>([&](unsigned j) {
              auto& mix = mixes[j];
#pragma unroll
              for (unsigned w = 0; w < 4; ++w) {
                const uint64_t dag_pair = pages[j][w];
                mix[w * 2] = fnv_dev(mix[w * 2], static_cast<uint32_t>(dag_pair));
                mix[w * 2 + 1] = fnv_dev(mix[w * 2 + 1], static_cast<uint32_t>(dag_pair >> 32));
              }
            });
          }
        }

        for_each_hash<parallel_hashes>([&](unsigned j) {
          const unsigned owner = first + j;
          const uint32_t owner_lid = group4_base + owner;
          const uint32_t hash_index = group_hash_base + owner_lid;
          const auto& mix = mixes[j];
          const uint32_t compressed0 = fnv_fold4_dev(mix);
          const uint32_t compressed1 = fnv_fold4_dev(mix + 4);

          uint32_t compressed_mix[8];
#if defined(MOM_SYCL_PORTABLE_OPENCL)
          exchange[lid * 2] = compressed0;
          exchange[lid * 2 + 1] = compressed1;
          item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
          for (unsigned lane = 0; lane < 4; ++lane) {
            compressed_mix[lane * 2] = exchange[(group4_base + lane) * 2];
            compressed_mix[lane * 2 + 1] = exchange[(group4_base + lane) * 2 + 1];
          }
          item.barrier(sycl::access::fence_space::local_space);
#else
#pragma unroll
          for (unsigned lane = 0; lane < 4; ++lane) {
            compressed_mix[lane * 2] = mom_select_from_group(sg, compressed0, sg_group4_base + lane);
            compressed_mix[lane * 2 + 1] = mom_select_from_group(sg, compressed1, sg_group4_base + lane);
          }
#endif

          if (hash_index < intensity && lane4 == owner) {
            uint32_t seed[16];
#pragma unroll
            for (unsigned w = 0; w < 16; ++w) seed[w] = seeds[etchash_seed_index(owner_lid, w, GROUP4_WORKGROUP)];

            uint8_t final_hash[32];
            keccak_256_seed_mix_pair_dev<INLINE_PAIR>(seed, compressed_mix, final_hash);
            if ((is_test && hash_index == 0) || mom_meets_target_be(final_hash, d_target)) {
              store_etchash_result(d_result, start_nonce + hash_index, final_hash, compressed_mix);
            }
          }
        });
      }
    });
  });
}

#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#include "team-search.inc"
#endif

template <bool INLINE_PAIR>
static sycl::event submit_etchash_search_gpu(sycl::queue& q, const uint8_t* input, uint64_t start_nonce,
                                             const uint32_t* dag, FastModData mod, uint32_t count,
                                             const uint8_t* target, EtchashResult* result, bool test) {
  auto kernel = etchash_search_kernel<INLINE_PAIR, 16>;
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const auto teams = mom::nvidia::etchash_team_search(mom::nvidia::compute_capability(q.get_device()));
  if (teams.lanes == 8 && teams.hashes == 2) kernel = etchash_team_search_kernel<INLINE_PAIR, 8, 2>;
  if (teams.lanes == 4 && teams.hashes == 1) kernel = etchash_team_search_kernel<INLINE_PAIR, 4, 1>;
#endif
#if defined(__linux__) && defined(PEARLHASH_ESIMD)
  // The startup self-test checks Alchemist's faster SIMD8 kernel against the original reference.
  if constexpr (INLINE_PAIR) {
    if (mom_is_linux_alchemist(q.get_device())) kernel = etchash_search_kernel<true, 8>;
  }
#endif
  return kernel(q, input, start_nonce, dag, mod, count, target, result, test);
}
