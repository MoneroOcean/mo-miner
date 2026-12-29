template <bool INLINE_PAIR, unsigned TEAM, unsigned PAR> class EtchashTeamSearchKernel; // a name per instantiation

// Four DAG words with one read-only 128-bit load on SM 6.1 (etchash_dag_load4 takes four 64-bit loads for eight).
inline void etchash_dag_load_words4(uint32_t out[4], const uint32_t* const p) {
  __acpp_if_target_sscp(
      if (mom::nvidia::ptx_target_sm(60) == 61) {
        uint32_t a, b, c, d;
        // `%{ %}`: the generic SSCP pass parses inline assembly with host rules, where bare braces select dialects.
        asm volatile("ld.global.nc.v4.u32 %{%0,%1,%2,%3%}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
        out[0] = a;
        out[1] = b;
        out[2] = c;
        out[3] = d;
        return;
      })
  const sycl::vec<uint32_t, 4> values = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(p);
#pragma unroll
  for (unsigned w = 0; w < 4; ++w) out[w] = values[w];
}

// Etchash search for the AdaptiveCpp CUDA worker where mom::nvidia::etchash_team_search selects it. It computes what
// etchash_search_kernel computes, with the work split differently: a team is TEAM lanes, each holding WORDS words of
// a hash's mix and reading its slice of a DAG page (eight lanes: 16 bytes in one load); PAR of a team's hashes walk
// together; and every lane seals its own hash with the final Keccak after its team's walks (stock: once per hash at a
// quarter of the lanes), so nothing but the permutation state is live across either Keccak.
template <bool INLINE_PAIR, unsigned TEAM, unsigned PAR>
static sycl::event etchash_team_search_kernel(sycl::queue& q, const uint8_t* const d_input, const uint64_t start_nonce,
                                              const uint32_t* const __restrict__ d_dag, const FastModData dag_mod,
                                              const uint32_t intensity, const uint8_t* const d_target,
                                              EtchashResult* const d_result, const bool is_test) {
  // The Keccak state sets the register count, and that sets how many DAG reads an SM keeps in flight. On SM 6.1,
  // eight-lane teams walking two hashes keep eight pages in flight per warp, as the stock kernel's eight four-lane
  // teams do, at 78 registers instead of 96: 24 resident warps instead of 20, so 192 pages per SM instead of 160. Four
  // hashes per walk took 96 registers again (20 warps); one hash per walk halves the pages per warp.
  constexpr unsigned WORDS = ETHASH_MIX_WORDS / TEAM, FOLDS = WORDS / 4; // FOLDS: compressed words a lane folds
  constexpr unsigned WORKGROUP = 64; // as the stock kernel on this worker
  // A team stays inside one 32-lane warp, and a work-group holds whole teams.
  static_assert(32 % TEAM == 0 && WORKGROUP % 32 == 0 && TEAM % PAR == 0 && (WORDS == 4 || WORDS == 8));
  if (intensity > std::numeric_limits<uint32_t>::max() - (WORKGROUP - 1))
    throw std::string("Etchash intensity is too large");
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> seeds(sycl::range<1>(WORKGROUP * 16), h);
    h.parallel_for<EtchashTeamSearchKernel<INLINE_PAIR, TEAM, PAR>>(
        sycl::nd_range<1>(sycl::range<1>(mom_round_up_size(intensity, WORKGROUP)), sycl::range<1>(WORKGROUP)),
        [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
      const uint32_t group_hash_base = static_cast<uint32_t>(item.get_group(0)) * WORKGROUP;
      const uint32_t own_hash = group_hash_base + lid;
      if (own_hash < intensity) {
        uint32_t seed[16];
        keccak_512_header_nonce_pair_dev<INLINE_PAIR>(d_input, start_nonce + own_hash, seed);
#pragma unroll
        for (unsigned w = 0; w < 16; ++w) seeds[etchash_seed_index(lid, w, WORKGROUP)] = seed[w];
      }
      item.barrier(sycl::access::fence_space::local_space);

      const auto sg = item.get_sub_group();
      const uint32_t sg_team_base = static_cast<uint32_t>(sg.get_local_id()[0]) & ~(TEAM - 1U);
      const uint32_t team_lane = lid & (TEAM - 1U), team_base = lid & ~(TEAM - 1U);

      uint32_t own_mix[8] = {}; // this lane's hash: its compressed mix, complete after its walk
      for (unsigned first = 0; first < TEAM; first += PAR) {
        // Hashes are in lane order, so the rest of a team is past the batch too.
        if (group_hash_base + team_base + first >= intensity) break;
        uint32_t seed0[PAR], mixes[PAR][WORDS];
        for_each_hash<PAR>([&](unsigned j) {
          const uint32_t owner_lid = team_base + first + j;
          const bool active = group_hash_base + owner_lid < intensity;
          seed0[j] = active ? seeds[etchash_seed_index(owner_lid, 0, WORKGROUP)] : 0;
#pragma unroll
          for (unsigned w = 0; w < WORDS; ++w)
            mixes[j][w] = active ? seeds[etchash_seed_index(owner_lid, (team_lane * WORDS + w) & 15U, WORKGROUP)] : 0;
        });

        // Each run of WORDS accesses takes its page seeds from one lane's mix words in order; the unrolled run keeps
        // the word index static and the mix in registers (see etchash_search_kernel).
        for (unsigned run = 0; run < ETHASH_ACCESSES; run += WORDS) {
          const uint32_t selected_lane = (run & (ETHASH_MIX_WORDS - 1)) / WORDS;
#pragma unroll
          for (unsigned selected_word = 0; selected_word < WORDS; ++selected_word) {
            const unsigned i = run + selected_word;
            uint32_t slices[PAR][WORDS];
            for_each_hash<PAR>([&](unsigned j) {
              // On eight-word teams (SM 7.0), keeping page selection on the owner lane bounds ptxas's
              // basic block so each step's two 128-bit DAG loads issue together at 76 registers instead
              // of splitting across steps at 80 registers (79.82 -> 92.70 MH/s on Tesla V100).
              const uint32_t page_candidate =
                  WORDS == 8 ? (team_lane == selected_lane
                                    ? fast_mod_dev(fnv_dev(seed0[j] ^ i, mixes[j][selected_word]), dag_mod)
                                    : 0)
                             : etchash_page(fnv_dev(seed0[j] ^ i, mixes[j][selected_word]), dag_mod);
              const uint32_t page = mom_select_from_group(sg, page_candidate, sg_team_base + selected_lane);
              const uint32_t base = page * ETHASH_MIX_WORDS + team_lane * WORDS;
              if constexpr (WORDS == 4) {
                etchash_dag_load_words4(slices[j], d_dag + base);
              } else {
                const sycl::vec<uint64_t, 4> values = etchash_dag_load4(d_dag + base); // the stock kernel's loads
#pragma unroll
                for (unsigned w = 0; w < 4; ++w) {
                  slices[j][w * 2] = static_cast<uint32_t>(values[w]);
                  slices[j][w * 2 + 1] = static_cast<uint32_t>(values[w] >> 32);
                }
              }
            });
            for_each_hash<PAR>([&](unsigned j) {
#pragma unroll
              for (unsigned w = 0; w < WORDS; ++w) mixes[j][w] = fnv_dev(mixes[j][w], slices[j][w]);
            });
          }
        }

        // Lane l of the team folds compressed mix words l * FOLDS ..; the hash's owner keeps all eight.
        uint32_t compressed[PAR][8];
        for_each_hash<PAR>([&](unsigned j) {
          uint32_t folded[FOLDS];
#pragma unroll
          for (unsigned f = 0; f < FOLDS; ++f) folded[f] = fnv_fold4_dev(mixes[j] + f * 4);
#pragma unroll
          for (unsigned lane = 0; lane < TEAM; ++lane) {
#pragma unroll
            for (unsigned f = 0; f < FOLDS; ++f)
              compressed[j][lane * FOLDS + f] = mom_select_from_group(sg, folded[f], sg_team_base + lane);
          }
        });
        for_each_hash<PAR>([&](unsigned j) {
          const bool own = team_lane == first + j;
#pragma unroll
          for (unsigned w = 0; w < 8; ++w) own_mix[w] = own ? compressed[j][w] : own_mix[w];
        });
      }

      if (own_hash < intensity) {
        uint32_t seed[16];
#pragma unroll
        for (unsigned w = 0; w < 16; ++w) seed[w] = seeds[etchash_seed_index(lid, w, WORKGROUP)];
        // No lane reads another lane's seed after its team's last exchange, so the slot is free: park the compressed
        // mix there (volatile, or the compiler forwards the registers) to keep it out of the permutation's registers.
        volatile uint32_t* const parked = &seeds[lid];
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) parked[w * WORKGROUP] = own_mix[w];

        uint8_t final_hash[32];
        keccak_256_seed_mix_pair_dev<INLINE_PAIR>(seed, own_mix, final_hash);
        if ((is_test && own_hash == 0) || mom_meets_target_be(final_hash, d_target)) {
          uint32_t compressed_mix[8];
#pragma unroll
          for (unsigned w = 0; w < 8; ++w) compressed_mix[w] = parked[w * WORKGROUP];
          store_etchash_result(d_result, start_nonce + own_hash, final_hash, compressed_mix);
        }
      }
    });
  });
}
