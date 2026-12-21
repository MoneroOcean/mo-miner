// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream> NexaPow/Echelon portable SYCL search.
//
// Work blob ABI:
//   40 bytes: [0..31] header hash, [32..39] miner nonce
//   44 bytes: [0..31] header hash, [32..35] fixed extranonce, [36..43] miner nonce
//   48 bytes: [0..31] header hash, [32..39] fixed extranonce, [40..47] miner nonce
// All fields are in display/big-endian order. `target` and the returned hash are also display/big-endian. `pnonce`
// carries the 64-bit miner nonce; the fixed Echelon prefix, when present, remains separate in the work blob.
//
// Performance/portability notes:
// - The capacity-selected 7-GiB table raised B580 from 19.65 to 21.27 MH/s on Linux and from 18.60
//   to 20.23 MH/s on Windows. Fixed-base secp256k1 scalar multiplication and its carry-heavy 256-bit
//   integer arithmetic still consume most of the pipeline and dominate the remaining gap.
// - The staged fixed-base table selects its layout by capacity, or by L2 size on Ada; this changes the
//   fixed-base window count while field representation remains backend-selected. The portable 8x32
//   field representation remains the production baseline for CPU, iGPU, OpenCL, and unsupported
//   devices; profiles that select the 10x26 field representation retain it. Table construction and
//   each search complete through the shared low-CPU GPU event wait before host-copy submission. The
//   tested ESIMD SIMD8/SIMD16 gather variants were exact but slower, so they are not built.
// - On Windows HIP a single allocation of 4 GiB or more serves random reads about 12% slower, so the 7 GiB large
//   table is backed by smaller allocations there (hip-split-table.inc): RX 9060 XT 27.70-27.74 MH/s against 26.30
//   MH/s for the same table in one allocation and 26.21-26.35 MH/s for the small table.
// - The Schnorr nonce point only contributes its x coordinate: the last table addition of its multiplication skips
//   y, its store keeps X and ZZ as they are, the finish kernel stages a nonce when either signature (nonce k or
//   n - k) meets the target, and a residue pass redoes the multiplication with y for the staged nonces only.
//   RTX 5060 Ti 78.1 -> 79.9 MH/s; Arc B580 +1.2% once the skip is a flag inside the one addition body (a separate
//   last addition gained nothing there).
// - The batch inversion of the two points' Z factors runs as serial chains without work-group barriers on Level
//   Zero and HIP (Arc B580: product pass, back pass and finish 0.9 + 1.4 + 5.5 ms per 2^21 nonces against 1.3 + 9.6
//   for the work-group trees; RX 9060 XT 3.7 + 4.9 + 16.3 ms per 2^23 against 5.7 + 31.2). Building the tree inside
//   the nonce kernel lost on both other cards (B580 nonce stage 24.4 -> 27.2 ms, RTX 28.4 -> 37.7 ms); two tree
//   levels per barrier lost on the B580 (29.7 -> 28.3 MH/s).
// - The CUDA PTX field adds every 32x32 product to a fixed pair of limbs, so a row of products is one chain of wide
//   multiply-adds (field-8x32-hybrid-ptx.inc): RTX 5060 Ti 78.1 -> 82.5 MH/s. The curve kernels follow the field,
//   not the table: additions per second per MHz are the same from a 4 MiB and from the 7 GiB table, but the random
//   reads cost power at the 150 W cap (SM clock about 2450 instead of 2690 MHz).
// - Ada (SM 8.9) is the opposite: its curve kernels are bound by the big tables' random DRAM gathers. With a 32 MiB
//   or larger L2 an 18-row, 22 MiB table that stays in L2 is faster despite 1.5-1.6x the additions (kL2Table in
//   sycl-pipeline.inc): RTX 4060 Ti 8 GB 45.4 -> 61.6 MH/s at 2^18 nonces per batch, reaching its 160 W limit; RTX
//   4070 68.9 -> 83.3 MH/s at 2^22. Prefetching later rows' points into L2 with the big table gained less (two rows
//   ahead +14% and +16%; all rows ahead lost 8% on the RTX 4070), and a 19-row, 14 MiB table lost 2.4% and 3.8%
//   against the 18 rows.
// - Four DRAM rows next to L2 rows suit Ada better still (kMixedTable, 14 additions instead of 17): RTX 4060 Ti 8 GB
//   64.56 -> 70.38 MH/s at 2^20 with the L2 rows added first, 69.97 with the DRAM rows first. RTX 4070 at 2^22: 64.63
//   -> 71.3 MH/s in either order at 1.91-1.95 GHz, and 76.50 -> 83.46 (L2 rows first) in the legs the card ran at
//   2.17-2.24 GHz. Requesting the four DRAM points at entry (prefetch.global.L2) lost: 59.85 MH/s on the RTX 4060 Ti
//   with the L2 rows first, 69.51 with the DRAM rows first. The L2-first runs added the 14-bit row before the DRAM
//   rows; the layout has it last, where the kernels' table order reaches it, so no kernel changed.
// - AMD's HIP worker computes the field in nine 29-bit limbs (field-9x29.inc): a product is 81 wide multiply-adds
//   whose column sums need no carries (100 in 10x26), and each compound value of a table addition (a*b - c,
//   a^2 - b - 2c, a*b - c*d) is reduced once, nine reductions for the addition. Without its table reads the
//   addition runs 21.9% faster on the RX 9060 XT (1.09 -> 1.32 G/s), a product 18.2% and a square 17.4%.
// - A 32 MiB Infinity Cache card then reads the large table at its random-read rate (RX 9060 XT: 22 gathers per nonce
//   at 1.13 G/s against 1.25 G/s random 64-byte reads). The cache table (kCacheTable) holds four 16-bit rows in the
//   Infinity Cache and needs 8 DRAM gathers per multiplication instead of 11 for one more addition: RX 9060 XT
//   36.50 -> 37.87 MH/s, with the curve kernels back at the VALU and power limit. With 64 or 80 MiB the large table
//   is not read-bound and the extra addition loses: RX 9070 XT 65.38 -> 62.80, RX 7900 XT 82.51 -> 77.53 MH/s. On the
//   RX 9060 XT, ten 24-bit DRAM rows after one 16-bit row (10 GiB) ran 37.85-37.88, the DRAM rows first 37.48, two
//   64 MiB rows in place of the cache rows 36.30 (they do not stay in a 32 MB cache), non-temporal loads of the DRAM
//   rows made no difference, and Ada's mixed table ran 32.78.
// - This is a compiler/code-generation and algorithm-structure gap, not proof that Intel/NVIDIA parity
//   is impossible. Native paths must remain capability-gated with the portable fallback intact.

#ifndef MOM_NEXAPOW_HOST_TEST
#include <sycl/sycl.hpp>
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#include <hipSYCL/sycl/jit.hpp>
#endif

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>

#include "../lib-internal.h"
#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#include "../hiprtc-api.h"
#endif
#else
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#endif
#include <vector>

#include "../../native/consts.h"
#include "../../native/job-boundary.h"
#include "../pow-target.h"
#include "../sha256.h"

namespace mom_nexapow {

#if !defined(MOM_NEXAPOW_HOST_TEST) && (defined(__clang__) || defined(__GNUC__))
#define MOM_NEXAPOW_SHA_ATTR inline __attribute__((always_inline))
#endif
#include "device.inc"
#undef MOM_NEXAPOW_SHA_ATTR
#include "glv.inc"

struct Result {
  static constexpr uint32_t kCapacity = 15;
  uint32_t count;
  uint64_t miner_nonce[kCapacity];
  uint8_t hash[kCapacity][32];
};

static constexpr uint8_t kRecordedHeader[32] = {
    0x0a, 0x4a, 0xc4, 0x9b, 0x2d, 0x02, 0xe3, 0xc8, 0xd1, 0x2c, 0x70, 0x93, 0x25, 0x5b, 0xa7, 0xc4,
    0x96, 0x24, 0xf9, 0xc3, 0x74, 0xd9, 0xf1, 0xc2, 0xf8, 0xe3, 0x7c, 0x58, 0x70, 0x5e, 0x74, 0xb0,
};
static constexpr uint8_t kRecordedExtranonce[8] = {0x10, 0, 0, 0, 0, 0, 0, 0};
static constexpr uint8_t kRecordedMinerNonceBytes[8] = {0x11, 0x82, 0xdc, 0x58, 0, 0, 0, 0};
static constexpr uint64_t kRecordedMinerNonce = 0x1182dc5800000000ULL;
static constexpr uint8_t kRecordedHash[32] = {
    0x00, 0x00, 0x00, 0x42, 0xcb, 0xc2, 0x40, 0x37, 0x52, 0x42, 0xe1, 0x46, 0x41, 0x48, 0x8a, 0x0e,
    0x2d, 0xca, 0x7b, 0x54, 0x45, 0x8a, 0x2c, 0xea, 0x23, 0xdc, 0x1d, 0x2c, 0x17, 0x8b, 0xb1, 0x88,
};
static constexpr uint8_t kRecordedMiningHash[32] = {
    0xef, 0xdf, 0xd3, 0x3a, 0x56, 0x0f, 0x2e, 0x9f, 0xca, 0x9b, 0xc7, 0x5b, 0x1b, 0x68, 0xea, 0xf6,
    0x71, 0xc1, 0xbb, 0x91, 0x22, 0x1c, 0x68, 0xff, 0x01, 0x80, 0x08, 0x9e, 0x54, 0xc3, 0x77, 0x70,
};

static_assert(Result::kCapacity == GPU_MAX_HITS);

inline bool np_equal(const uint8_t* a, const uint8_t* b, const unsigned count) {
  uint8_t difference = 0;
  for (unsigned i = 0; i < count; ++i) difference |= static_cast<uint8_t>(a[i] ^ b[i]);
  return difference == 0;
}

// Evaluate the complete requested nonce batch with consensus ECC and report its first
// Result::kCapacity qualifying hashes. The caller accounts for the entire batch, so keep hashing it.
static int scan_host(const uint8_t* input, unsigned extra_bytes, uint64_t first, unsigned count, const uint8_t* target,
                     bool is_test, uint8_t* output, uint64_t* pnonce) {
  int hits = 0;
  for (unsigned i = 0; i < count; ++i) {
    uint8_t hash[32];
    const uint64_t nonce = first + i;
    if (np_hash_one(input, input + 32, nonce, hash, extra_bytes) && (is_test || mom_meets_target_be(hash, target)) &&
        hits < static_cast<int>(Result::kCapacity)) {
      pnonce[hits] = nonce;
      std::memcpy(output + hits * 32, hash, 32);
      ++hits;
    }
  }
  return hits;
}

// Re-hash staged device candidates with consensus math and keep those inside the batch that meet
// the target. A failing candidate (for example from an unstable GPU) is logged and dropped so the
// rest of the job keeps mining instead of stopping until the pool's next job.
static int verify_candidates(const uint8_t* input, unsigned extra_bytes, uint64_t first, unsigned count,
                             const uint8_t* target, const uint64_t* candidates, unsigned candidate_count,
                             uint8_t* output, uint64_t* pnonce) {
  int hits = 0;
  for (unsigned i = 0; i < candidate_count && hits < static_cast<int>(Result::kCapacity); ++i) {
    const uint64_t candidate = candidates[i];
    uint8_t hash[32];
    if (candidate - first >= count || !np_hash_one(input, input + 32, candidate, hash, extra_bytes) ||
        !mom_meets_target_be(hash, target)) {
      std::fprintf(stderr, "NexaPoW dropped GPU candidate %llu that failed host verification\n",
                   static_cast<unsigned long long>(candidate));
      continue;
    }
    std::memcpy(output + hits * 32, hash, sizeof(hash));
    pnonce[hits++] = candidate;
  }
  return hits;
}

// MOM_NEXAPOW_CROSSCHECK validation: compare the staged search's verified hits with the consensus scan of the same
// nonces on the host. Both sides keep their first kCapacity hits in their own order, so full lists are not compared.
// The host test build has no device search to call it, but its fault tests compile that caller.
[[maybe_unused]] static void cross_check(const uint8_t* input, unsigned extra_bytes, uint64_t first, unsigned count,
                        const uint8_t* target, const uint64_t* nonces, int hits) {
  uint8_t host_output[Result::kCapacity * 32];
  uint64_t host_nonces[Result::kCapacity];
  const int host_hits = scan_host(input, extra_bytes, first, count, target, false, host_output, host_nonces);
  const int capacity = static_cast<int>(Result::kCapacity);
  bool agree = hits == host_hits || hits == capacity || host_hits == capacity;
  if (hits != capacity && host_hits != capacity)
    for (int i = 0; i < hits && agree; ++i) {
      bool known = false;
      for (int j = 0; j < host_hits; ++j) known |= nonces[i] == host_nonces[j];
      agree = known;
    }
  if (!agree)
    throw std::string("NexaPoW cross-check failed: the staged search found ") + std::to_string(hits) +
        " hits, the host scan " + std::to_string(host_hits);
  std::fprintf(stderr, "NexaPoW cross-check: %d staged and %d host hits agree over %u nonces from %llu\n", hits,
               host_hits, count, static_cast<unsigned long long>(first));
}

#ifndef MOM_NEXAPOW_HOST_TEST
#include "sycl-pipeline.inc"

#include "state.inc"

// The staged search writes at most this many candidates for the host to re-verify.
static_assert(sycl_pipeline::SearchResult::kCapacity == Result::kCapacity);

// Release device state before the compiler runtime unloads without escaping exceptions.
void nexapow_cleanup_states() noexcept { clearPersistentDeviceStates<State>("nexapow"); }

#include "host.inc"
#endif

} // namespace mom_nexapow

using namespace mom_nexapow;

// Validate the work-blob ABI and dispatch a serialized nonce batch without altering its fixed extranonce.
int nexapow(unsigned, uint32_t, const uint8_t* input, unsigned input_size, uint8_t* output, uint8_t*, uint64_t* pnonce,
            const uint8_t* target, const uint8_t*, unsigned intensity, bool is_test, bool is_benchmark,
            const std::string& dev) {
  if (!mom::job_boundary::valid_nexapow_size(input_size) || !intensity)
    throw std::string("nexapow requires a 40-, 44-, or 48-byte work blob and nonzero intensity");
  if (!input || !output || !pnonce || (!target && !is_test)) throw std::string("nexapow received null work pointers");
#ifndef MOM_NEXAPOW_HOST_TEST
  if (!mom::job_boundary::padded_u32_range_fits(intensity, sycl_pipeline::kWorkGroup))
    throw std::string("nexapow intensity is too large");
#endif
  const unsigned extra_bytes = input_size - 40;
  const bool recorded_test = is_test && input_size == 48u;
  if (recorded_test && (!np_equal(input, kRecordedHeader, 32) || !np_equal(input + 32, kRecordedExtranonce, 8) ||
                        !np_equal(input + 40, kRecordedMinerNonceBytes, 8)))
    throw std::string("nexapow test requires the recorded Echelon vector");

#ifndef MOM_NEXAPOW_HOST_TEST
  State& state = persistentDeviceState<State>(dev);
  std::lock_guard<std::mutex> lock(state.mutex);
#endif
  const uint64_t first = recorded_test ? kRecordedMinerNonce : *pnonce;
  const unsigned count = is_test ? 1u : intensity;
#ifdef MOM_NEXAPOW_HOST_TEST
  (void)is_benchmark;
  (void)dev;
  const int hits = scan_host(input, extra_bytes, first, count, target, is_test, output, pnonce);
  if (hits && recorded_test && !np_equal(output, kRecordedHash, 32)) throw std::string("nexapow host vector mismatch");
  return hits;
#else
  // Validation knobs: test or require the staged GPU search instead of the recorded/host routes.
  const bool staged_test = is_test && mom_env_flag("MOM_NEXAPOW_STAGED_TEST").value_or(false);
  const bool staged_required = staged_test || mom_env_flag("MOM_NEXAPOW_STAGED_REQUIRE").value_or(false);
  // CPU CI runs the existing one-nonce SYCL ECC/search fallback, not just the SHA probe plus
  // host ECC. This test-only route avoids the multi-GiB staged table without changing mining.
  const bool portable_cpu_test = is_test && !is_benchmark && state.device.is_cpu() && mom_portable_test_requested();
  if (portable_cpu_test && staged_required)
    throw std::string("NexaPoW monolithic CPU test conflicts with required staged search");
  if (recorded_test && !staged_test && !portable_cpu_test) {
    test_recorded_vector(state, input, output, pnonce);
    return 1;
  }
  // Explicit CPU work reuses host consensus math instead of building GPU tables/search kernels.
  if (state.device.is_cpu() && !staged_required && !portable_cpu_test)
    return scan_host(input, extra_bytes, first, count, target, is_test, output, pnonce);

  std::string reason;
  if (!portable_cpu_test && state.portable.ensure(state.queue, state.device, count, &reason)) {
    if (mom_env_flag("MOM_NEXAPOW_STAGED_LOG").value_or(false) && !state.staged_logged) {
      std::fprintf(
          stderr,
          "NexaPoW staged SYCL active (field=%s, table=%s, points=%u, bytes=%llu, count=%u, defer_y=%d, nonce_peel=%d)\n",
          staged_field_name(state.device), state.portable.table_name(), state.portable.table_points(),
          static_cast<unsigned long long>(state.portable.table_bytes()), count, state.portable.defer_y(),
          state.portable.nonce_peel());
      state.staged_logged = true;
    }
    uint64_t candidates[Result::kCapacity];
    uint8_t test_target[32];
    if (is_test) std::memset(test_target, 0xff, sizeof(test_target));
    // Validation knob (never set while mining: it reports no hits): MOM_NEXAPOW_CROSSCHECK=<bits> searches against
    // a target of that many leading zero bits and checks the verified hits against the host's scan of the batch.
    // Tests and benchmarks only use targets that every hash or none meets, which do not exercise the device's curve
    // arithmetic; pick a small intensity, the host scans about 7,000 nonces per second.
    const char* const crosscheck = is_test ? nullptr : std::getenv("MOM_NEXAPOW_CROSSCHECK");
    if (crosscheck) {
      const int bits = std::atoi(crosscheck);
      std::memset(test_target, 0xff, sizeof(test_target));
      for (int bit = 0; bit < bits && bit < 64; ++bit)
        test_target[bit / 8] = static_cast<uint8_t>(test_target[bit / 8] & ~(0x80u >> (bit % 8)));
    }
    const uint8_t* portable_target = is_test || crosscheck ? test_target : target;
    // Once search can submit work, a failure must abort rather than reuse its queue for fallback.
    const uint32_t candidate_count =
        state.portable.search(state.queue, input, input + 32, first, portable_target, count, extra_bytes, candidates);
    if (!candidate_count) {
      if (recorded_test) throw std::string("NexaPoW staged SYCL recorded vector found no candidate");
      if (is_test) throw std::string("NexaPoW staged SYCL test found no candidate");
      if (crosscheck) cross_check(input, extra_bytes, first, count, portable_target, pnonce, 0);
      return 0;
    }
    const int hits = verify_candidates(input, extra_bytes, first, count, portable_target, candidates, candidate_count,
                                       output, pnonce);
    if (crosscheck) {
      cross_check(input, extra_bytes, first, count, portable_target, pnonce, hits);
      return 0;
    }
    if (is_test && !hits) throw std::string("NexaPoW staged SYCL candidate verification failed");
    if (recorded_test && (pnonce[0] != kRecordedMinerNonce || !np_equal(output, kRecordedHash, 32)))
      throw std::string("NexaPoW staged SYCL recorded vector mismatch");
    return hits;
  }

  if (!portable_cpu_test && !state.staged_failure_logged) {
    std::fprintf(stderr, "NexaPoW staged SYCL unavailable: %s; using monolithic fallback\n",
                 reason.empty() ? "unknown initialization failure" : reason.c_str());
    state.staged_failure_logged = true;
  }
  if (staged_required)
    throw std::string("NexaPoW staged SYCL required but unavailable: ") +
        (reason.empty() ? "unknown initialization failure" : reason);

  state.init_portable();
  Result found{};
  MomSyclHostTransferGuard host_transfers(state.queue, "nexapow monolithic host transfers");
  state.queue.memcpy(state.header, input, 32);
  if (extra_bytes) state.queue.memcpy(state.extranonce, input + 32, extra_bytes);
  if (is_test) state.queue.memset(state.target, 0xff, 32);
  else state.queue.memcpy(state.target, target, 32);
  state.queue.memset(state.result, 0, sizeof(Result));
  const uint8_t* header = state.header;
  const uint8_t* extranonce = state.extranonce;
  const uint8_t* device_target = state.target;
  Result* result = state.result;
  const auto generator = state.generator.get();
  const sycl::event search_event = state.queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<SearchKernel>(sycl::range<1>(count), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint64_t miner_nonce = first + id[0];
      uint8_t hash[32];
      if (!np_hash_one(header, extranonce, miner_nonce, hash, extra_bytes, generator)) return;
      if (mom_meets_target_be(hash, device_target)) {
        using Atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>;
        const uint32_t index = Atomic(result->count).fetch_add(1);
        if (index < Result::kCapacity) {
          result->miner_nonce[index] = miner_nonce;
          for (unsigned i = 0; i < 32; ++i) result->hash[index][i] = hash[i];
        }
      }
    });
  });
  sycl_wait_and_throw(search_event, state.device);
  sycl_wait_and_throw(state.queue.memcpy(&found, state.result, sizeof(found)), state.device);
  if (!found.count) return 0;
  const uint32_t hits = std::min(found.count, Result::kCapacity);
  for (uint32_t index = 0; index < hits; ++index) {
    pnonce[index] = found.miner_nonce[index];
    std::memcpy(output + index * 32, found.hash[index], 32);
  }
  return static_cast<int>(hits);
#endif
}
