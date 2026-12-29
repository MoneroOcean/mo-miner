// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream> HooHash v1.1.0 GPU search, ported from
// HoosatNetwork/HTND.
//
// Consensus uses FP64 transcendental functions whose last bits are not portable across GPU stacks. The GPU path
// (phased.inc) is therefore only a search filter: every candidate is recomputed on the host in the reference operation
// order before its target test and submission. A rejected filter candidate resumes the remaining batch instead of
// discarding later nonces.

#include <sycl/sycl.hpp>

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "../lib-internal.h"
#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#include "../hiprtc-api.h"
#endif
#include "../pow-target.h"
#include "../../native/consts.h"
#include "host-math.h"

namespace mom_hoohash {

#include "../blake3-device.inc"

#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif

struct Result {
  uint32_t offset;
};
template <unsigned RunForm, bool EmulatedFp64> class SearchKernel;

// Canonical host recomputation must not inherit a caller's nondefault rounding mode.
class RoundingToNearest {
  int previous_;

public:
  RoundingToNearest() : previous_(std::fegetround()) {
    if (previous_ < 0 || (previous_ != FE_TONEAREST && std::fesetround(FE_TONEAREST)))
      throw std::string("hoohash cannot select round-to-nearest arithmetic");
  }
  ~RoundingToNearest() {
    if (previous_ != FE_TONEAREST) std::fesetround(previous_);
  }
};

#include "phased.inc"

static constexpr unsigned MAX_FILTER_RETRIES = 8;
// The device test compares this many filter digests with canonical math. A lowering fault differs on most of them;
// one on fewer than about 0.5% of nonces passes unseen. The filter's Q22 sums differ on about one nonce in 5,000 and
// a device whose FP64 division is not correctly rounded on a few in 1e5 (Arc B580: 13 of 524,288), so about 0.2
// differences are expected and a test passes with up to CHECK_TOLERANCE; more fail a sound device about once in 6e6.
static constexpr unsigned CHECK_NONCES = 1024, CHECK_TOLERANCE = 5;

// Runs of PHASED_WINDOW linear steps per nonlinear evaluation and how they issue their steps (PhasedRunForm), by
// architecture; one looped run elsewhere.
struct PhasedShape {
  unsigned runs = 1, form = PHASED_RUN_LOOP; // G21 uses its own fixed schedule.
  bool emulated_fp64 = false;
};
static PhasedShape phased_shape(const sycl::device& device) {
#if defined(_WIN32)
  // The Windows B580 fails the filter check with the two-run SG16 default. Keep one looped run on G21.
  if (mom_is_bmg_g21(device)) return {};
#endif
  PhasedShape shape;
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const auto tuning = mom::nvidia::hoohash_tuning(mom::nvidia::compute_capability(device));
  shape = {tuning.runs, tuning.run_form};
#endif
  // Battlemage with the Q22 sums, Arc B580 (190 W), ABBA: one looped run 13.41 -> two preloaded 17.31 MH/s (+29.1 %).
  if (mom_is_bmg(device)) {
    shape = {2, PHASED_RUN_PRELOADED};
#if defined(MOM_HOOHASH_G21)
    if (mom_is_bmg_g21(device)) shape.form = PHASED_RUN_G21;
#endif
  }
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  try {
    sycl::queue queue{device};
    std::string architecture;
    if (mom_is_hip(device) && mom::hip_queue_architecture(queue, architecture, nullptr)) {
      const auto amd = mom::amd::hoohash_shape(architecture);
      shape = {amd.runs, amd.form};
#if defined(MOM_HOOHASH_RDNA)
      const auto arch = mom::amd::base_architecture(architecture);
      if (arch == "gfx1200" || arch == "gfx1201" || arch == "gfx1030") shape = {2, PHASED_RUN_RDNA};
#endif
    }
  } catch (...) {
    // Optional performance information must not make an otherwise usable device fail.
  }
#endif
  // The worker enables NEO_FP64_EMULATION, so even Alchemist reports aspect::fp64 here.
  shape.emulated_fp64 = mom_is_linux_alchemist(device, /*allow_emulated_fp64=*/true);
  return shape;
}

struct State : MomInOrderState {
  PhasedShape shape;
  unsigned workgroup;
  UsmPtr<double> matrix;
  double canonical_matrix[4096]{};
  UsmPtr<uint32_t> scaled;
  UsmPtr<PhasedEntry> exp_table, sin2_table;
#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)
  UsmPtr<G21Entry> exp_g21, sin2_g21;
#endif
  UsmPtr<uint8_t> input, digests;
  UsmPtr<uint32_t> target; // little-endian words
  UsmPtr<Result> result;
  Header header{};
  uint8_t matrix_seed[32]{};
  bool matrix_ready = false, filter_checked = false;

  // Require FP64/device USM and upload the immutable function tables once per device.
  explicit State(const std::string& dev_str)
      : MomInOrderState(dev_str),
        shape(phased_shape(device)),
        // 256 is admitted only as an explicit override; G21 uses one SIMD16 sub-group per work-group
        // so finished sub-groups retire without waiting on sibling sub-groups.
        workgroup(sycl_env_workgroup(device, "MOM_HOOHASH_WORKGROUP", {1, 2, 4, 8, 16, 32, 64, 128, 256},
#if defined(MOM_HOOHASH_RDNA)
                                     shape.form == PHASED_RUN_RDNA ? 32 :
#endif
                                     mom_is_cuda(device) ? 128 : shape.form == PHASED_RUN_G21 ? 16 : 64)) {
    if (!device.has(sycl::aspect::fp64) || !mom_has_usm_device(device))
      throw std::string("hoohash requires FP64 and SYCL device USM");
    const char* const failure = "Can't allocate hoohash buffers";
    constexpr size_t entries = size_t{1} << PHASED_LUT_BITS;
    matrix = mom_usm_alloc<double>(queue, 4096, false, failure);
    scaled = mom_usm_alloc<uint32_t>(queue, PHASED_TABLE, false, failure);
    if (shape.emulated_fp64) input = mom_usm_alloc<uint8_t>(queue, 72, false, failure);
    target = mom_usm_alloc<uint32_t>(queue, 8, false, failure);
    digests = mom_usm_alloc<uint8_t>(queue, size_t{CHECK_NONCES} * HASH_LEN, false, failure);
    result = mom_usm_alloc<Result>(queue, 1, false, failure);
    auto exp_host = std::make_unique<PhasedEntry[]>(entries);
    auto sin2_host = std::make_unique<PhasedEntry[]>(entries);
    phased_fill_tables(exp_host.get(), sin2_host.get());
    MomSyclHostTransferGuard host_transfers(queue, "hoohash table uploads");
#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)
#if defined(MOM_HOOHASH_G21)
    if (shape.form == PHASED_RUN_G21) {
#else
    if (shape.form == PHASED_RUN_RDNA) {
#endif
      exp_g21 = mom_usm_alloc<G21Entry>(queue, entries, false, failure);
      sin2_g21 = mom_usm_alloc<G21Entry>(queue, entries, false, failure);
      auto exp_packed = std::make_unique<G21Entry[]>(entries);
      auto sin2_packed = std::make_unique<G21Entry[]>(entries);
      for (size_t i = 0; i < entries; ++i) {
        exp_packed[i] = g21_pack_entry(exp_host[i]);
        sin2_packed[i] = g21_pack_entry(sin2_host[i]);
      }
      queue.memcpy(exp_g21, exp_packed.get(), sizeof(G21Entry) * entries);
      sycl_wait_and_throw(queue.memcpy(sin2_g21, sin2_packed.get(), sizeof(G21Entry) * entries), device);
    } else
#endif
    {
      exp_table = mom_usm_alloc<PhasedEntry>(queue, entries, false, failure);
      sin2_table = mom_usm_alloc<PhasedEntry>(queue, entries, false, failure);
      queue.memcpy(exp_table, exp_host.get(), sizeof(PhasedEntry) * entries);
      sycl_wait_and_throw(queue.memcpy(sin2_table, sin2_host.get(), sizeof(PhasedEntry) * entries), device);
    }
  }

  ~State() { drainForCleanup("hoohash wait"); }
};

// Release device state before the compiler runtime unloads without escaping exceptions.
void hoohash_cleanup_states() noexcept { clearPersistentDeviceStates<State>("hoohash"); }

// Alchemist keeps the byte BLAKE3 path and indexed nibbles across emulated FP64 calls.
inline uint32_t prepare_first(const uint8_t* input, uint64_t nonce, uint8_t first[32]) {
  uint8_t pre[80];
  for (unsigned i = 0; i < 72; ++i) pre[i] = input[i];
  for (unsigned i = 0; i < 8; ++i) pre[72 + i] = static_cast<uint8_t>(nonce >> (8 * i));
  blake3_dev(first, 32, pre, 80);
  uint32_t hash_mod = 0;
  for (unsigned i = 0; i < 8; ++i)
    hash_mod ^= static_cast<uint32_t>(first[4 * i]) << 24 | static_cast<uint32_t>(first[4 * i + 1]) << 16 |
                static_cast<uint32_t>(first[4 * i + 2]) << 8 | first[4 * i + 3];
  return hash_mod;
}

inline __attribute__((always_inline)) void
filter_emulated(const uint8_t* input, uint64_t nonce, const double* matrix, const uint32_t* scaled,
                const PhasedEntry* exp_table, const PhasedEntry* sin2_table, uint8_t out[32]) {
  uint8_t first[32];
  const uint32_t hash_mod = prepare_first(input, nonce, first);
  // Nibble j of the hash is nibble j & 15 of word j >> 4, most significant first.
  uint64_t nibbles[4];
  for (unsigned i = 0; i < 4; ++i) {
    uint64_t word = 0;
    for (unsigned j = 0; j < 8; ++j) word = word << 8 | first[8 * i + j];
    nibbles[i] = word;
  }
  uint64_t sums[4]{};
#if defined(MOM_HOOHASH_ACM)
  acm_mix(nibbles, hash_mod, nonce, matrix, scaled, exp_table, sin2_table, sums);
#else
  mix_phased<PHASED_RUN_LOOP, true>(nibbles, hash_mod, nonce, matrix, scaled, exp_table, sin2_table, 1, sums);
#endif
  uint8_t mixed[32];
  for (unsigned i = 0; i < 32; ++i) mixed[i] = first[i] ^ static_cast<uint8_t>(sums[3 - i / 8] >> (56 - 8 * (i & 7)));
  blake3_dev(out, 32, mixed, 32);
}

template <unsigned RunForm>
inline uint32_t phased_bswap(uint32_t w) {
#if defined(MOM_HOOHASH_G21)
  if constexpr (RunForm == PHASED_RUN_G21) return g21_bswap(w);
#endif
  return w >> 24 | (w >> 8 & 0xff00u) | (w << 8 & 0xff0000u) | w << 24;
}

// Hash the nonce-bearing tail, then read each group of eight digest bytes most significant nibble first.
template <unsigned RunForm, typename Table = PhasedEntry>
inline __attribute__((always_inline)) void
filter_phased(const Header& header, uint64_t nonce, const double* matrix, const uint32_t* scaled,
              const Table* exp_table, const Table* sin2_table, uint32_t runs, uint32_t out[8]) {
  const uint32_t tail[16] = {header.tail0, header.tail1, static_cast<uint32_t>(nonce),
                             static_cast<uint32_t>(nonce >> 32)};
  uint32_t first[8], folded = 0;
  b3_fixed(first, header.cv, tail, 16, 10);
  for (unsigned i = 0; i < 8; ++i) folded ^= first[i];
  const auto pack = [&](unsigned i) {
    return static_cast<uint64_t>(phased_bswap<RunForm>(first[2 * i])) << 32 | phased_bswap<RunForm>(first[2 * i + 1]);
  };
  const uint64_t nibbles[4] = {pack(0), pack(1), pack(2), pack(3)};
  uint64_t sums[4]{};
#if defined(MOM_HOOHASH_G21)
  if constexpr (RunForm == PHASED_RUN_G21)
    mix_g21<RunForm>(nibbles, phased_bswap<RunForm>(folded), nonce, matrix, scaled, exp_table, sin2_table, sums);
  else
#elif defined(MOM_HOOHASH_RDNA)
  if constexpr (RunForm == PHASED_RUN_RDNA)
    mix_rdna(nibbles, phased_bswap<RunForm>(folded), nonce, matrix, scaled, exp_table, sin2_table, sums);
  else
#endif
    mix_phased<RunForm, false>(nibbles, phased_bswap<RunForm>(folded), nonce, matrix, scaled, exp_table, sin2_table,
                               runs, sums);

  // Recover the first digest from the packed words, so it need not stay live through the matrix loop.
  uint32_t mixed[16]{};
  const auto unpack = [&](unsigned i) {
    const uint64_t word = nibbles[i] ^ sums[3 - i];
    mixed[2 * i] = phased_bswap<RunForm>(static_cast<uint32_t>(word >> 32));
    mixed[2 * i + 1] = phased_bswap<RunForm>(static_cast<uint32_t>(word));
  };
  unpack(0);
  unpack(1);
  unpack(2);
  unpack(3);
  b3_fixed(out, B3_IV, mixed, 32, 11);
}

inline bool meets_target(const uint32_t hash[8], const uint32_t target[8]) {
  for (int i = 7; i >= 0; --i) {
    if (hash[i] != target[i]) return hash[i] < target[i];
  }
  return true;
}

// Retain the earliest filter candidate so host rejection can resume the remaining range. With `digests` the kernel
// stores every nonce's filter digest instead, so the device test runs the code that mines.
template <unsigned RunForm, bool EmulatedFp64 = false>
static sycl::event search_form(State& s, uint64_t first_nonce, unsigned count, uint8_t* digests) {
  const double* matrix = s.matrix;
  const uint32_t* scaled = s.scaled;
  const PhasedEntry* exp_table = s.exp_table;
  const PhasedEntry* sin2_table = s.sin2_table;
#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)
  const G21Entry* exp_g21 = s.exp_g21;
  const G21Entry* sin2_g21 = s.sin2_g21;
#endif
  const uint8_t* input = s.input;
  const Header header = s.header;
  const uint32_t* target = s.target;
  Result* result = s.result;
  const uint32_t runs = s.shape.runs;
  const size_t global = mom_round_up_size(count, s.workgroup);
  return s.queue.submit([&](sycl::handler& h) {
    const sycl::nd_range<1> range(global, s.workgroup);
    using Kernel = SearchKernel<RunForm, EmulatedFp64>;
    const auto search_item = [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const size_t id = item.get_global_linear_id();
      if (id >= count) return;
      const uint64_t nonce = first_nonce + id;
      uint32_t out[8];
      if constexpr (EmulatedFp64)
        filter_emulated(input, nonce, matrix, scaled, exp_table, sin2_table, reinterpret_cast<uint8_t*>(out));
#if defined(MOM_HOOHASH_G21)
      else if constexpr (RunForm == PHASED_RUN_G21)
        filter_phased<RunForm>(header, nonce, matrix, scaled, exp_g21, sin2_g21, runs, out);
#elif defined(MOM_HOOHASH_RDNA)
      else if constexpr (RunForm == PHASED_RUN_RDNA)
        filter_phased<RunForm>(header, nonce, matrix, scaled, exp_g21, sin2_g21, runs, out);
#endif
      else filter_phased<RunForm>(header, nonce, matrix, scaled, exp_table, sin2_table, runs, out);
      if (digests) {
        for (unsigned i = 0; i < 8; ++i) store32_le_dev(digests + id * HASH_LEN + 4 * i, out[i]);
      } else if (meets_target(out, target)) {
        using Atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>;
        Atomic(result->offset).fetch_min(static_cast<uint32_t>(id));
      }
    };
    // Both preloaded forms request SIMD16 on Battlemage. Without the pin IGC picks SIMD32; Alchemist keeps SIMD8.
    if constexpr (RunForm == PHASED_RUN_PRELOADED || RunForm == PHASED_RUN_G21)
      h.parallel_for<Kernel>(range, [=](sycl::nd_item<1> item)
                                        MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT { search_item(item); });
    else h.parallel_for<Kernel>(range, search_item);
  });
}

static sycl::event search(State& s, uint64_t first_nonce, unsigned count, uint8_t* digests = nullptr) {
#if defined(__linux__) && defined(PEARLHASH_ESIMD) && !defined(MOM_SYCL_ADAPTIVECPP)
  if (s.shape.emulated_fp64) return search_form<PHASED_RUN_LOOP, true>(s, first_nonce, count, digests);
#endif
#if defined(MOM_HOOHASH_G21)
  if (s.shape.form == PHASED_RUN_G21) return search_form<PHASED_RUN_G21>(s, first_nonce, count, digests);
#elif defined(MOM_HOOHASH_RDNA)
  if (s.shape.form == PHASED_RUN_RDNA) return search_form<PHASED_RUN_RDNA>(s, first_nonce, count, digests);
#endif
  if (s.shape.form == PHASED_RUN_PRELOADED) return search_form<PHASED_RUN_PRELOADED>(s, first_nonce, count, digests);
  return search_form<PHASED_RUN_LOOP>(s, first_nonce, count, digests);
}

// The device test: the search kernel's digests of CHECK_NONCES nonces against canonical host math.
static void check_filter(State& state, const uint8_t* input, uint64_t first_nonce, const std::string& dev_str) {
  sycl_wait_and_throw(search(state, first_nonce, CHECK_NONCES, state.digests), state.device);
  std::vector<uint8_t> digests(size_t{CHECK_NONCES} * HASH_LEN);
  MomSyclHostTransferGuard digest_transfer(state.queue, "hoohash test digest readback");
  sycl_wait_and_throw(state.queue.memcpy(digests.data(), state.digests, digests.size()), state.device);
  unsigned differing = 0;
  for (unsigned i = 0; i < CHECK_NONCES; ++i) {
    uint8_t hash[HASH_LEN];
    mom_hoohash_canonical_hash(input, first_nonce + i, hash);
    differing += std::memcmp(hash, digests.data() + size_t{i} * HASH_LEN, HASH_LEN) != 0;
  }
  if (differing > CHECK_TOLERANCE)
    throw "HooHash GPU filter on " + dev_str + " (" + state.device.get_info<sycl::info::device::name>() +
        ") differs from canonical math on " + std::to_string(differing) + " of " + std::to_string(CHECK_NONCES) +
        " nonces";
}

} // namespace mom_hoohash

using namespace mom_hoohash;
// Search with the GPU filter, then recompute each candidate under canonical host math.
int hoohash(unsigned, uint32_t, const uint8_t* input, unsigned input_size, uint8_t* output, uint8_t*, uint64_t* pnonce,
            const uint8_t* target, const uint8_t*, unsigned intensity, bool is_test, bool, const std::string& dev_str) {
  if (!input || !output || !pnonce || !target || input_size != 80 || !intensity)
    throw std::string("hoohash requires input, output, nonce, target, an 80-byte header, and nonzero intensity");
  if (const char* error = mom_hoohash_math_error()) throw std::string(error);
  RoundingToNearest rounding;
  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> lock(state.mutex);
  std::unique_ptr<uint32_t[]> scaled;
  MomSyclHostTransferGuard host_transfers(state.queue, "hoohash host transfers");
  if (!state.matrix_ready || std::memcmp(state.matrix_seed, input, 32)) {
    state.matrix_ready = false;
    mom_hoohash_make_matrix(input, state.canonical_matrix);
    state.queue.memcpy(state.matrix, state.canonical_matrix, sizeof(state.canonical_matrix));
    // The spare entries stay zero.
    scaled = std::make_unique<uint32_t[]>(PHASED_TABLE);
    for (unsigned k = 0; k < 4096; ++k) scaled[k] = phased_coefficient(state.canonical_matrix[k]);
    sycl_wait_and_throw(state.queue.memcpy(state.scaled, scaled.get(), sizeof(uint32_t) * PHASED_TABLE), state.device);
    std::memcpy(state.matrix_seed, input, 32);
    state.matrix_ready = true;
  }
  state.queue.memcpy(state.target, target, 32);
  if (state.shape.emulated_fp64) state.queue.memcpy(state.input, input, 72);
  else state.header = prepare_header(input);
  // A mis-lowered search kernel would report the full rate and never find a share: prove it once per device first.
  if (is_test || !state.filter_checked) {
    check_filter(state, input, *pnonce, dev_str);
    state.filter_checked = true;
  }
  if (is_test) {
    mom_hoohash_canonical_hash(input, *pnonce, output);
    return 1;
  }

  // The filter reports the lowest candidate offset. Resume after each candidate so every verified
  // hit is reported and the batch is hashed to its end, as native's hash count assumes; only the
  // GPU_MAX_HITS cap or the rejected-candidate bound stops earlier.
  uint64_t first_nonce = *pnonce;
  unsigned remaining = intensity, rejected_candidates = 0;
  int hits = 0;
  while (remaining && hits < static_cast<int>(GPU_MAX_HITS)) {
    state.queue.memset(state.result, 0xff, sizeof(uint32_t));
    const sycl::event work_event = search(state, first_nonce, remaining);
    // Some runtimes busy-spin while submitting a host copy behind live kernels. Complete the GPU
    // work with the shared low-CPU wait before enqueuing the already-ready result copy.
    sycl_wait_and_throw(work_event, state.device);
    Result result;
    MomSyclHostTransferGuard result_transfer(state.queue, "hoohash result readback");
    sycl_wait_and_throw(state.queue.memcpy(&result.offset, state.result, sizeof(result.offset)), state.device);
    if (result.offset == UINT32_MAX) break;

    if (result.offset >= remaining) throw std::string("hoohash GPU returned a nonce outside its search range");
    const uint64_t candidate_nonce = first_nonce + result.offset;
    uint8_t* const hash = output + hits * HASH_LEN;
    mom_hoohash_canonical_hash(input, candidate_nonce, hash);
    if (mom_meets_target_le(hash, target)) {
      pnonce[hits++] = candidate_nonce;
    } else if (++rejected_candidates == MAX_FILTER_RETRIES) {
      // Bound work controlled by an untrusted pool target while retaining later candidates in the
      // ordinary rare-mismatch case.
      break;
    }
    const unsigned consumed = result.offset + 1;
    remaining -= consumed;
    first_nonce = candidate_nonce + 1;
  }
  return hits;
}
