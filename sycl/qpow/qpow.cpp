// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream> QPoW (Quantus) portable SYCL search.
//
// Work blob ABI (72 bytes): [0..31] mining hash, [32..63] the nonce's high half (pool extranonce first), [64..71] the
// little-endian search counter. The counter stands for the low nonce half of poseidon2.h's low_nonce, so a share is
// submitted as nonce = blob[32..63] || low_nonce(counter). `target` is the top 256 bits of (2^512 - 1) / difficulty,
// big-endian; the inclusive compare of those bits differs from the consensus `hash < target` only when the hash's
// top 256 bits equal the target's, about 2^-226 per share. Each hit returns its 64-byte hash as `output` (bytes 0..31)
// and `mix_hash` (bytes 32..63).

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>

#include "../lib-internal.h"
#include "../pow-hits.h"
#include "field32.h"

namespace mom_qpow {

template <unsigned W> class SearchKernel;

// Eight 128-wide groups per SM cap NVPTX at 64 registers (32 warps); the driver JIT takes no register option.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
#pragma clang diagnostic ignored "-Wc++23-lambda-attributes" // a lambda takes the attribute only before its parameters
#define MOM_QPOW_OCCUPANCY [[intel::min_work_groups_per_cu(8)]]
#else
#define MOM_QPOW_OCCUPANCY
#endif
constexpr unsigned kWorkGroup = 128;

class State {
public:
  sycl::device device;
  sycl::queue queue;
  UsmPtr<PowHits<uint64_t>> result;
  UsmPtr<Steps> steps;
  StepsCache steps_cache; // what `steps` holds
  unsigned width;         // field32.h's sub-group width, or 0 for poseidon2.h's kernel
  std::mutex mutex;

  explicit State(const std::string& dev) : device(get_dev(dev)), queue(device, sycl::property::queue::in_order{}) {
    if (!mom_has_usm_device(device)) throw std::string("qpow requires SYCL device USM");
    const char* const failure = "Can't allocate qpow buffers";
    result = mom_usm_alloc<PowHits<uint64_t>>(queue, 1, false, failure);
    steps = mom_usm_alloc<Steps>(queue, 1, false, failure);
    sycl_wait_and_throw(queue.memset(result, 0, sizeof(PowHits<uint64_t>)), device);
    // Intel GPUs take the field32.h kernel at their narrowest sub-group width, where it does not spill. Offline it
    // issues 0.71x the instructions per hash of poseidon2.h's kernel on Alchemist (both SIMD8) and 0.42x on Xe-LP
    // (SIMD8 against poseidon2.h's SIMD16, whose instructions take two passes of its eight-lane ALUs).
#if defined(MOM_SYCL_PORTABLE_OPENCL) || defined(MOM_SYCL_ADAPTIVECPP)
    width = 0;
#elif defined(MOM_SYCL_HAS_CUDA)
    // No SIMD8 kernel in this build (see qpow()), and the SIMD16 one needs Xe2 (field32.h add64): SIMD8 GPUs take 0.
    width = sycl_is_level_zero_gpu(device) && !sycl_supports_subgroup_size(device, 8) ? 16 : 0;
#else
    width = !sycl_is_level_zero_gpu(device) ? 0 : sycl_supports_subgroup_size(device, 8) ? 8 : 16;
#endif
  }

  // Drain outstanding kernels before the members release their USM.
  ~State() {
    sycl_cleanup_noexcept("qpow wait", [&] { queue.wait_and_throw(); });
  }
};

void qpow_cleanup_states() noexcept { clearPersistentDeviceStates<State>("qpow"); }

// Hash counters first .. first + count - 1 of one segment: one work-item per 64 counters, hits where the hash's top
// word is at most `top`. Block edges outside the range are computed but not reported (segments are whole blocks).
constexpr unsigned kHashesPerItem = 64;
static_assert(kHashesPerItem == 1u << kStepBits, "a work-item's counters share t0 and run all of t1");

// V = 0 keeps the plain field32 arithmetic for SIMD8 devices without add3 and bfn.
template <unsigned W, unsigned V = W>
static void search(State& s, const Segment& g, const uint64_t first, const uint64_t count, const uint64_t top) {
  const uint64_t blocks = (first % kHashesPerItem + count + kHashesPerItem - 1) / kHashesPerItem;
  const uint64_t first_block = first / kHashesPerItem;
  PowHits<uint64_t>* const result = s.result;
  const Steps* const steps = s.steps;
  // DPC++ fills the device pass's closure from the host pass's bytes, so which captures the body uses, and in which
  // order, must not depend on device-only macros.
  const auto body = [=](const sycl::nd_item<1>& it) {
#if !defined(__SPIR__) || defined(MOM_SYCL_PORTABLE_OPENCL)
    if constexpr (W != 0) return; // launched on Level Zero only: other device images get an empty kernel
#endif
    const uint64_t block = it.get_global_id(0);
    if (block >= blocks) return;
    // The caller splits ranges at segment boundaries, so counters differ from `first` only in their low 31 bits; lanes
    // before the range wrap past count.
    const uint32_t t = static_cast<uint32_t>((first_block + block) * kHashesPerItem & kSegmentMask);
    const uint32_t start = static_cast<uint32_t>(first & kSegmentMask);
    // The item's counters share t0 = t / 64 and run t1 = jj (poseidon2.h low_felts).
    uint64_t o0, o4;
    if constexpr (W != 0) field32::item_boxes<V>(g, t >> kStepBits, o0, o4);
    else item_boxes(g, t >> kStepBits, o0, o4);
    for (unsigned jj = 0; jj < kHashesPerItem; ++jj) {
      uint64_t word;
      if constexpr (W != 0) word = field32::first_word<V>(g, o0, o4, steps->p[jj]);
      else word = first_word(g, o0, o4, *steps, jj);
      if (t + jj - start < static_cast<uint32_t>(count) && bswap64(word) <= top) {
#if defined(MOM_QPOW_NVPTX_SSCP)
        // Scalar stores keep SSCP from materializing the zero tail in a 24-byte local array.
        uint64_t hash[4];
        hash[0] = word;
        hash[1] = hash[2] = hash[3] = 0;
#else
        const uint64_t hash[4] = {word, 0, 0, 0};
#endif
        mom_store_pow_hit(result, (first & ~kSegmentMask) | (t + jj), hash);
      }
    }
  };
  const sycl::nd_range<1> range(mom_round_up_size(blocks, kWorkGroup), kWorkGroup);
  sycl_wait_and_throw(s.queue.submit([&](sycl::handler& h) {
    // always_inline keeps body in the kernel entry: without it DPC++ calls it out of line (NVPTX: 62 -> 114 registers).
    using Kernel = std::conditional_t<V == W, SearchKernel<W>, field32::PlainKernel>;
    if constexpr (W != 0)
      h.parallel_for<Kernel>(range, [=](sycl::nd_item<1> it) __attribute__((always_inline)) MOM_REQD_SG(W)
                                        MOM_SYCL_KERNEL_ARGS_RESTRICT { body(it); });
    else
      h.parallel_for<SearchKernel<W>>(
          range, [=] MOM_QPOW_OCCUPANCY(sycl::nd_item<1> it) __attribute__((always_inline))
                 [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT { body(it); });
  }),
                      s.device);
}

} // namespace mom_qpow

using namespace mom_qpow;

int qpow(unsigned, uint32_t, const uint8_t* input, unsigned input_size, uint8_t* output, uint8_t* mix_hash,
         uint64_t* pnonce, const uint8_t* target, const uint8_t*, unsigned intensity, bool is_test, bool,
         const std::string& dev) {
  if (!input || !output || !pnonce || (!target && !is_test) || input_size != 72 || !intensity)
    throw std::string("qpow requires input, output, nonce, target, a 72-byte blob, and nonzero intensity");
  State& s = persistentDeviceState<State>(dev);
  std::lock_guard<std::mutex> lock(s.mutex);
  const uint64_t first = *pnonce, count = is_test ? 1 : intensity;
  uint64_t top = ~uint64_t{0};
  if (!is_test) {
    top = 0;
    for (unsigned b = 0; b < 8; ++b) top = top << 8 | target[b];
  }
  uint64_t mid[12];
  midstate(input, input + 32, mid);
  // One launch per segment the range touches: the segment constants are kernel arguments, the steps a device table.
  for (uint64_t done = 0; done < count;) {
    const uint64_t c = first + done, n = std::min(count - done, kSegmentMask + 1 - (c & kSegmentMask));
    Steps steps;
    const Segment g = segment_setup(mid, c >> kSegmentBits, steps, s.width ? kNoRc : kExternalRc[1]);
    s.steps_cache.use(steps, [&](const Steps& rows) {
      MomSyclHostTransferGuard upload(s.queue, "qpow steps upload"); // the source is this frame's `steps`
      sycl_wait_and_throw(s.queue.memcpy(s.steps, &rows, sizeof(Steps)), s.device);
    });
    if (s.width == 16) search<16>(s, g, c, n, top);
    // The CUDA build also compiles its SPIR-V kernels ahead of time for Battlemage, whose IGC rejects SIMD8.
#if !defined(MOM_SYCL_HAS_CUDA)
#if defined(PEARLHASH_ESIMD) && defined(__linux__)
    else if (s.width == 8 && mom_is_linux_alchemist(s.device)) search<8>(s, g, c, n, top);
#endif
    else if (s.width == 8) search<8, 0>(s, g, c, n, top);
#endif
    else search<0>(s, g, c, n, top);
    done += n;
  }
  PowHits<uint64_t> hits;
  {
    MomSyclHostTransferGuard result_transfer(s.queue, "qpow result readback");
    sycl_wait_and_throw(s.queue.memcpy(&hits, s.result, sizeof(hits)), s.device);
    // The kernel only adds hits, so the buffer needs a clear only after it held some: one host wait less per launch.
    if (hits.count) sycl_wait_and_throw(s.queue.memset(s.result, 0, sizeof(PowHits<uint64_t>)), s.device);
  }
  // keep_candidate judges every candidate by its exact host hash: the lazy reductions leave about 4 in 10^7 NVPTX,
  // 1 in 10^8 AMD and 1.6 in 10^12 Intel device words different from it (poseidon2.h kLazy, field-amd.h lazy, field32.h
  // reduce; the counts measured in DEVELOPMENT.md, "Pending references", qpow).
  static_assert(HASH_LEN == 32, "take_hits writes 32-byte hashes");
  const int found = take_hits(input, hits, first, is_test ? nullptr : target, pnonce, output, mix_hash);
  if (found < 0)
    throw std::string("QPoW test: the device reported " + std::to_string(hits.count) +
                      " hits, not the one requested counter");
  if (is_test && !found) throw std::string("QPoW test: the device word differs from the host hash");
  return found;
}
