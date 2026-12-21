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
template <unsigned RunForm> class SearchKernel;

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
// one on fewer than about 0.3% of nonces passes unseen. The filter's approximations differ on about one nonce in 3e7
// and a device whose FP64 division is not correctly rounded on a few in 1e5 (Arc B580: 13 of 524,288), so a test
// passes with up to CHECK_TOLERANCE differences.
static constexpr unsigned CHECK_NONCES = 1024, CHECK_TOLERANCE = 2;

// Runs of PHASED_WINDOW linear steps per nonlinear evaluation, by architecture; one off NVIDIA.
static unsigned phased_runs(const sycl::device& device) {
  int sm = 0;
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  sm = mom::nvidia::compute_capability(device);
#else
  (void)device;
#endif
  return mom::nvidia::hoohash_tuning(sm).runs;
}

// How the linear runs issue their steps (PhasedRunForm), by architecture; MOM_HOOHASH_RUN_FORM (0-2) overrides it.
static unsigned phased_run_form(const sycl::device& device) {
  uint32_t form = PHASED_RUN_LOOP;
  if (mom_parse_env_u32("MOM_HOOHASH_RUN_FORM", form)) return form <= PHASED_RUN_PRELOADED ? form : PHASED_RUN_LOOP;
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  try {
    sycl::queue queue{device};
    std::string architecture;
    if (mom_is_hip(device) && mom::hip_queue_architecture(queue, architecture, nullptr))
      form = mom::amd::hoohash_run_form(architecture);
  } catch (...) {
    // Optional performance information must not make an otherwise usable device fail.
  }
#else
  (void)device;
#endif
  return form;
}

class State {
public:
  sycl::device device;
  sycl::queue queue;
  unsigned workgroup;
  unsigned runs, run_form;
  UsmPtr<double> matrix;
  double canonical_matrix[4096]{};
  UsmPtr<uint64_t> scaled;
  UsmPtr<PhasedEntry> exp_table, sin2_table;
  UsmPtr<uint8_t> input, target, digests;
  UsmPtr<Result> result;
  std::mutex mutex;
  uint8_t matrix_seed[32]{};
  bool matrix_ready = false, filter_checked = false;
  // Require FP64/device USM and upload the immutable function tables once per device.
  explicit State(const std::string& dev_str)
      : device(get_dev(dev_str)), queue(device, sycl::property_list{sycl::property::queue::in_order{}}),
        // 256 is admitted only as an explicit override; the defaults stop at 128.
        workgroup(sycl_env_workgroup(device, "MOM_HOOHASH_WORKGROUP", {1, 2, 4, 8, 16, 32, 64, 128, 256},
                                     mom_is_cuda(device) ? 128 : 64)),
        runs(phased_runs(device)), run_form(phased_run_form(device)) {
    if (!device.has(sycl::aspect::fp64) || !mom_has_usm_device(device))
      throw std::string("hoohash requires FP64 and SYCL device USM");
    const char* const failure = "Can't allocate hoohash buffers";
    constexpr size_t entries = size_t{1} << PHASED_LUT_BITS;
    matrix = mom_usm_alloc<double>(queue, 4096, false, failure);
    scaled = mom_usm_alloc<uint64_t>(queue, PHASED_TABLE, false, failure);
    exp_table = mom_usm_alloc<PhasedEntry>(queue, entries, false, failure);
    sin2_table = mom_usm_alloc<PhasedEntry>(queue, entries, false, failure);
    input = mom_usm_alloc<uint8_t>(queue, 72, false, failure);
    target = mom_usm_alloc<uint8_t>(queue, 32, false, failure);
    digests = mom_usm_alloc<uint8_t>(queue, size_t{CHECK_NONCES} * HASH_LEN, false, failure);
    result = mom_usm_alloc<Result>(queue, 1, false, failure);
    auto exp_host = std::make_unique<PhasedEntry[]>(entries);
    auto sin2_host = std::make_unique<PhasedEntry[]>(entries);
    phased_fill_tables(exp_host.get(), sin2_host.get());
    MomSyclHostTransferGuard host_transfers(queue, "hoohash table uploads");
    queue.memcpy(exp_table, exp_host.get(), sizeof(PhasedEntry) * entries);
    sycl_wait_and_throw(queue.memcpy(sin2_table, sin2_host.get(), sizeof(PhasedEntry) * entries), device);
  }

  // Drain accepted work before the members release device storage; teardown cannot throw.
  ~State() {
    sycl_cleanup_noexcept("hoohash wait", [&] { queue.wait_and_throw(); });
  }
};

// Release device state before the compiler runtime unloads without escaping exceptions.
void hoohash_cleanup_states() noexcept { clearPersistentDeviceStates<State>("hoohash"); }

// Append the little-endian nonce and derive the first digest plus its big-endian word XOR.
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

// Retain the earliest filter candidate so host rejection can resume the remaining range. With `digests` the kernel
// stores every nonce's filter digest instead, so the device test runs the code that mines.
template <unsigned RunForm>
static sycl::event search_form(State& s, uint64_t first_nonce, unsigned count, uint8_t* digests) {
  const double* matrix = s.matrix;
  const uint64_t* scaled = s.scaled;
  const PhasedEntry* exp_table = s.exp_table;
  const PhasedEntry* sin2_table = s.sin2_table;
  const uint8_t* input = s.input;
  const uint8_t* target = s.target;
  Result* result = s.result;
  const uint32_t runs = s.runs;
  const size_t global = mom_round_up_size(count, s.workgroup);
  return s.queue.submit([&](sycl::handler& h) {
    h.parallel_for<SearchKernel<RunForm>>(sycl::nd_range<1>(global, s.workgroup),
                                          [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const size_t id = item.get_global_linear_id();
      if (id >= count) return;
      const uint64_t nonce = first_nonce + id;
      uint8_t first[32], out[32];
      const uint32_t hash_mod = prepare_first(input, nonce, first);
      filter_phased<RunForm>(first, hash_mod, nonce, matrix, scaled, exp_table, sin2_table, runs, out);
      if (digests) {
        for (unsigned i = 0; i < HASH_LEN; ++i) digests[id * HASH_LEN + i] = out[i];
      } else if (mom_meets_target_le(out, target)) {
        using Atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>;
        Atomic(result->offset).fetch_min(static_cast<uint32_t>(id));
      }
    });
  });
}

static sycl::event search(State& s, uint64_t first_nonce, unsigned count, uint8_t* digests = nullptr) {
  if (s.run_form == PHASED_RUN_PRELOADED) return search_form<PHASED_RUN_PRELOADED>(s, first_nonce, count, digests);
  if (s.run_form == PHASED_RUN_UNROLLED) return search_form<PHASED_RUN_UNROLLED>(s, first_nonce, count, digests);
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
  std::unique_ptr<uint64_t[]> scaled;
  MomSyclHostTransferGuard host_transfers(state.queue, "hoohash host transfers");
  if (!state.matrix_ready || std::memcmp(state.matrix_seed, input, 32)) {
    state.matrix_ready = false;
    mom_hoohash_make_matrix(input, state.canonical_matrix);
    state.queue.memcpy(state.matrix, state.canonical_matrix, sizeof(state.canonical_matrix));
    // The linear coefficients in Q54; an entry is below 2^61 and the spare entries stay zero.
    scaled = std::make_unique<uint64_t[]>(PHASED_TABLE);
    for (unsigned k = 0; k < 4096; ++k) scaled[k] = static_cast<uint64_t>(state.canonical_matrix[k] * .0001 * 0x1p54);
    sycl_wait_and_throw(state.queue.memcpy(state.scaled, scaled.get(), sizeof(uint64_t) * PHASED_TABLE), state.device);
    std::memcpy(state.matrix_seed, input, 32);
    state.matrix_ready = true;
  }
  state.queue.memcpy(state.input, input, 72);
  state.queue.memcpy(state.target, target, 32);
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
