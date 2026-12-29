// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

// Adapted from friskens' Alchemist PearlHash search: https://github.com/MoneroOcean/mo-miner/pull/3.
// The combined AOT profile keeps ordinary ESIMD: Xe2 cannot compile a DPASW entry even if unselected.
#if defined(PEARLHASH_ESIMD) && !defined(MOM_PEARLHASH_ESIMD_TU)
// Gate split DPASW to the supported Intel device family; discovery failure leaves ordinary DPAS available.
static bool dpasw_esimd_device(const sycl::device& device) noexcept {
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
  try {
    namespace exp = sycl::ext::oneapi::experimental;
    const auto arch = device.get_info<exp::info::device::architecture>();
    return arch == exp::architecture::intel_gpu_dg2_g10 || arch == exp::architecture::intel_gpu_dg2_g11 ||
           arch == exp::architecture::intel_gpu_dg2_g12;
  } catch (...) { return false; }
#else
  (void)device;
  return false;
#endif
}

// DG2 SIMD8: C=8x8, B=32x8 VNNI, A=8x32; DPASW pairs share A.
constexpr int pearlhash_dpasw_rows = 2, pearlhash_dpasw_columns = 1, pearlhash_dpasw_block_rows = 64;
constexpr int pearlhash_dpasw_block_columns = 64;

// Accumulate one split DPASW tile using the paired-lane layout selected by the caller.
template <int AN>
static inline esimd_ns::simd<int32_t, 64> dpasw_mad(esimd_ns::simd<int32_t, 64> c, esimd_ns::simd<int8_t, 256> b,
                                                    esimd_ns::simd<int8_t, AN> a) {
  return esimd_ns::xmx::dpasw<8, 8, int32_t, int8_t, int8_t>(c, b, a);
}

// Submit the selected DPASW tile variant while preserving the common winning-tile transcript.
template <int FixedRank, int Columns = pearlhash_dpasw_columns, int Rows = pearlhash_dpasw_rows, int FixedK = 0>
static sycl::event search_esimd_dpasw_impl(sycl::queue& q, const Buffers& bb, uint32_t seed, int m, int n,
                                           int requested_k, int rank, bool dbg) {
  const int k = FixedK ? FixedK : requested_k;
  constexpr int ER = Rows, EC = Columns, HT = 16;
  // Four-row tiles favor B reuse over a 4096x2048 matrix window (12 MiB at K2048).
  // Smaller tiles retain the original square proof-tile block.
  constexpr int BH = pearlhash_dpasw_block_rows, BW = ER == 4 ? 128 : pearlhash_dpasw_block_columns;
  constexpr int AN = 128;
  // Linux Alchemist, four fixed-K tile rows: each thread of a pair loads one whole 256-byte A band per tile row instead
  // of its 128-byte half of both bands. The pair then multiplies tile rows 0-3 with 8-11 and 4-7 with 12-15: the same
  // 256 sums per tile under another accumulator order, which the XOR fold does not see. Six loads per K step instead
  // of ten leave the multipliers less idle time between two steps and the card more clock under its power cap.
#if defined(__linux__)
  constexpr bool WholeBands = ER == 4 && FixedK > 0;
#else
  constexpr bool WholeBands = false;
#endif
  constexpr int Tiles = ER * EC;
  // An ESIMD kernel receives its captures in each thread's payload, and on the A770 the compiler's register placement
  // for the K loop follows that payload: its size, the offsets of the fields read, and where the kernel first reads
  // them. This is the v0.9.4 payload (the five pointers at their old Buffers offsets, first read after the tile
  // coordinates), which compiles to the v0.9.4 K loop. Packing the pointers costs 0.5-1.1% there and a larger payload
  // 3-5%, so check the A770 kernel code before changing this struct or moving its first use.
  struct KernelArgs {
    uint64_t reserved0[4];
    const int8_t *Ap, *Bp;
    uint64_t reserved1[4];
    const uint8_t* key;
    uint64_t reserved2[2];
    const uint8_t* target;
    uint64_t reserved3[4];
    Result* result;
    uint64_t reserved4;
  };
  static_assert(sizeof(KernelArgs) == 160 && offsetof(KernelArgs, Ap) == 32 && offsetof(KernelArgs, key) == 80 &&
                    offsetof(KernelArgs, target) == 104 && offsetof(KernelArgs, result) == 144,
                "A770 K-loop payload layout changed");
  KernelArgs args{};
  args.Ap = bb.Ap;
  args.Bp = bb.Bp;
  args.key = bb.cA;
  args.target = bb.target;
  args.result = bb.result;
  const int tilesH = m / (HT * ER), tilesW = n / (HT * EC);
  const size_t nWI = size_t(tilesH) * tilesW;
  const bool blocked = tilesW % BW == 0 && tilesH % BH == 0;
  const int blocksW = blocked ? tilesW / BW : 0;
  // Validated N is a multiple of 32: every row has an even number of paired column tiles.
  constexpr size_t preferredLocal = ER == 4 ? 16 : 32;
  const size_t localSize = nWI % preferredLocal == 0 ? preferredLocal : 2;
  return q.submit([&](sycl::handler& h) {
    const auto kernel = [=](sycl::nd_item<1> id) SYCL_ESIMD_KERNEL MOM_SYCL_KERNEL_ARGS_RESTRICT {
      using esimd_ns::simd;
      const int wi = int(id.get_global_id(0));
      // Consecutive local work-items share an A row band and supply different 128-byte halves.
      const size_t aHalfOffset = (id.get_local_id(0) & 1) * 128;
      int Rg, Cg;
      if (blocked) {
        const int blk = wi / (BH * BW), intra = wi % (BH * BW);
        Rg = (blk / blocksW) * BH + intra / BW;
        Cg = (blk % blocksW) * BW + intra % BW;
      } else {
        Rg = wi / tilesW;
        Cg = wi % tilesW;
      }
      const int rowBase = Rg * HT * ER, colBase = Cg * EC;
      const int8_t* Ap = args.Ap;
      const int8_t* Bp = args.Bp;
      const int8_t *aBand0[ER], *aBand1[ER], *bBand[2 * EC];
      // Matrix-band bases do not change along K; only the bounded inner-byte offset advances.
      MU<ER>([&](auto r) {
        const size_t band = static_cast<size_t>((rowBase + int(r) * HT) >> 3);
        if constexpr (WholeBands) aBand0[r] = Ap + (band + (id.get_local_id(0) & 1)) * k * 8;
        else {
          aBand0[r] = Ap + band * k * 8 + aHalfOffset;
          aBand1[r] = Ap + (band + 1) * k * 8 + aHalfOffset;
        }
      });
      MU<2 * EC>([&](auto i) { bBand[i] = Bp + static_cast<size_t>(2 * colBase + int(i)) * k * 8; });
      // DG2 synthesizes each 64-bit addition with carry. Advance the six whole-band
      // addresses in one SIMD vector, keeping the original 256-byte block loads.
      simd<uintptr_t, 8> bases = 0;
      if constexpr (WholeBands) {
        static_assert(ER + 2 * EC <= 8);
        MU<ER>([&](auto r) { bases[r] = reinterpret_cast<uintptr_t>(aBand0[r]); });
        MU<2 * EC>([&](auto i) { bases[ER + i] = reinterpret_cast<uintptr_t>(bBand[i]); });
      }
      simd<int32_t, 64> accTL[ER * EC], accTR[ER * EC];
      simd<int32_t, 64> accBL[ER * EC], accBR[ER * EC];
      MU<ER * EC>([&](auto t) {
        accTL[t] = 0;
        accTR[t] = 0;
        accBL[t] = 0;
        accBR[t] = 0;
      });
      // Keep one tile per vector lane through folding and the shared keyed jackpot hash.
      simd<uint32_t, ER * EC> tr[16];
      MU<16>([&](auto i) { tr[i] = 0; });
      int rc = 0;
#pragma unroll 4
      for (int p = 0; p < k; p += 32) {
        const unsigned innerOffset = static_cast<unsigned>(p) * 8;
        simd<uintptr_t, 8> addresses;
        if constexpr (WholeBands) addresses = bases + uintptr_t(innerOffset);
        simd<int8_t, AN> a0[ER], a1[ER];
        MU<ER>([&](auto r) {
          if constexpr (WholeBands) {
            const auto* src = reinterpret_cast<const int8_t*>(uintptr_t(addresses[r]));
            simd<int8_t, 2 * AN> band = esimd_ns::block_load<int8_t, 2 * AN>(src);
            a0[r] = band.template select<AN, 1>(0).read();
            a1[r] = band.template select<AN, 1>(AN).read();
          } else {
            a0[r] = esimd_ns::block_load<int8_t, AN>(aBand0[r] + innerOffset);
            a1[r] = esimd_ns::block_load<int8_t, AN>(aBand1[r] + innerOffset);
          }
        });
        MU<EC>([&](auto c) {
          simd<int8_t, 256> earlyB[2];
          MU<2>([&](auto half) {
            if constexpr (WholeBands) {
              const auto* src = reinterpret_cast<const int8_t*>(uintptr_t(addresses[ER + 2 * c + half]));
              earlyB[half] = esimd_ns::block_load<int8_t, 256>(src);
            } else earlyB[half] = esimd_ns::block_load<int8_t, 256>(bBand[2 * c + half] + innerOffset);
          });
          MU<2>([&](auto half) {
            simd<int8_t, 256> bf = earlyB[half];
            MU<ER>([&](auto r) {
              constexpr int idx = decltype(r)::value * EC + decltype(c)::value;
              if constexpr (decltype(half)::value == 0) {
                accTL[idx] = dpasw_mad(accTL[idx], bf, a0[r]);
                accBL[idx] = dpasw_mad(accBL[idx], bf, a1[r]);
              } else {
                accTR[idx] = dpasw_mad(accTR[idx], bf, a0[r]);
                accBR[idx] = dpasw_mad(accBR[idx], bf, a1[r]);
              }
            });
          });
        });
        if ((p + 32) % (FixedRank ? FixedRank : rank) == 0) {
          simd<uint32_t, ER * EC> folded;
          MU<ER * EC>([&](auto t) {
            simd<uint32_t, 64> x =
                accTL[t].template bit_cast_view<uint32_t>() ^ accTR[t].template bit_cast_view<uint32_t>() ^
                accBL[t].template bit_cast_view<uint32_t>() ^ accBR[t].template bit_cast_view<uint32_t>();
            folded[t] = esimd_xor_reduce<64>(x);
          });
          if constexpr (FixedK > 0 && FixedRank > 0 && FixedK <= 16 * FixedRank)
            // Every slot is written once, so its previous value is zero and needs no rotation.
            tr[p / FixedRank] = folded;
          else tr[rc % 16] = ((tr[rc % 16] << 13) | (tr[rc % 16] >> 19)) ^ folded;
          rc++;
        }
      }
      if (dbg) {
        for (int t = 0; t < Tiles; ++t) {
          uint32_t tile_transcript[16];
          MU<16>([&](auto i) { tile_transcript[i] = tr[i][t]; });
          const uint32_t mx =
              tile_mix(uint32_t(rowBase + (t / EC) * HT), uint32_t((colBase + t % EC) * HT), tile_transcript);
          esimd_ns::atomic_update<esimd_ns::atomic_op::add>(&args.result->chk, simd<uint32_t, 1>(0),
                                                            simd<uint32_t, 1>(mx), esimd_ns::simd_mask<1>(1));
        }
      }
      simd<uint32_t, Tiles> jackpots[8];
      esimd_jackpots(tr, args.key, jackpots);
      auto target_bytes = esimd_ns::block_load<uint8_t, 32>(args.target);
      simd<uint32_t, 8> target_words = target_bytes.template bit_cast_view<uint32_t>().read();
      esimd_ns::simd_mask<Tiles> less = 0, equal = 1;
      MU<8>([&](auto i) {
        constexpr int word = 7 - decltype(i)::value;
        const uint32_t bound = target_words[word];
        less |= equal & (jackpots[word] < bound);
        equal &= jackpots[word] == bound;
      });
      const auto wins = less | equal;
      for (int t = 0; t < Tiles; ++t) {
        if (!wins[t]) continue;
        simd<int, 1> old = esimd_ns::atomic_update<esimd_ns::atomic_op::add>(
            &args.result->found, simd<uint32_t, 1>(0), simd<int, 1>(1), esimd_ns::simd_mask<1>(1));
        if (const int slot = old[0]; slot < kPearlhashWinners) {
          Winner& winner = args.result->winners[slot];
          if (slot == 0) args.result->seed = seed;
          winner.row = uint32_t(rowBase + (t / EC) * HT);
          winner.col = uint32_t((colBase + t % EC) * HT);
          for (int i = 0; i < 32; ++i) winner.jackpot[i] = static_cast<uint8_t>(jackpots[i / 4][t] >> (8 * (i % 4)));
        }
      }
    };
#if defined(MOM_PEARLHASH_INTEL_LARGE_GRF)
    if constexpr (ER * EC > 2) {
      // Four proof tiles need more than 128 GRFs, but still share the paired A layout.
      namespace exp = sycl::ext::oneapi::experimental;
      exp::nd_launch(h,
                     exp::launch_config{sycl::nd_range<1>{sycl::range<1>(nWI), sycl::range<1>(localSize)},
                                        exp::properties{sycl::ext::intel::experimental::grf_size<256>}},
                     kernel);
    } else
#endif
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(nWI), sycl::range<1>(localSize)), kernel);
  });
}

// Choose the DPASW tile variant from the explicit runtime tuning configuration.
static sycl::event search_esimd_dpasw(sycl::queue& q, const Buffers& bb, uint32_t seed, int m, int n, int k, int rank,
                                      bool dbg) {
  if (rank == 256) return search_esimd_dpasw_impl<256>(q, bb, seed, m, n, k, rank, dbg);
#if defined(MOM_PEARLHASH_INTEL_LARGE_GRF)
  if (rank == 128 && m % 64 == 0 && k == 2048)
    return search_esimd_dpasw_impl<128, 1, 4, 2048>(q, bb, seed, m, n, k, rank, dbg);
  if (rank == 128 && m % 64 == 0) return search_esimd_dpasw_impl<128, 1, 4>(q, bb, seed, m, n, k, rank, dbg);
  // Keep each pair on one A band: widening columns requires an even number of wider groups.
  if (rank == 128 && n % 64 == 0) return search_esimd_dpasw_impl<128, 2>(q, bb, seed, m, n, k, rank, dbg);
#endif
  if (rank == 128) return search_esimd_dpasw_impl<128>(q, bb, seed, m, n, k, rank, dbg);
  return search_esimd_dpasw_impl<0>(q, bb, seed, m, n, k, rank, dbg);
}
#endif // oneAPI main-TU ESIMD only
