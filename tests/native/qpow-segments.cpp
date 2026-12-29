// QPoW mining calls across a 2^31 segment boundary (tests/qpow-host.js): the production qpow() and search() of
// sycl/qpow/qpow.cpp run on host work-groups (host-sycl.h) over a stand-in of its State. Such a call takes one launch
// per segment, with that segment's steps table uploaded before it. Every counter of the range must be searched once,
// and a counter planted just past the boundary must come back with its consensus hash, which takes the second
// segment's table in the second launch.
#include <map>
#include <memory>

#include "hex-fixture.h"
#include "host-sycl.h"
#include "test-check.h"

#include "../../sycl/pow-hits.h"
#include "../../sycl/qpow/field32.h"

// lib-internal.h's kernel attributes and queue helpers, as no-ops on the host.
#define MOM_QPOW_OCCUPANCY
#define MOM_REQD_SG(width)
#define MOM_SYCL_KERNEL_ARGS_RESTRICT
struct MomSyclHostTransferGuard {
  MomSyclHostTransferGuard(sycl::queue&, const char*) {}
};
inline void sycl_wait_and_throw(sycl::event, int) {}
#include "round_up_size.inc"

namespace mom_qpow {
// qpow.cpp's launch constants.
template <unsigned W> class SearchKernel;
constexpr unsigned kWorkGroup = 128, kHashesPerItem = 1u << kStepBits;

// The State members qpow() and search() use, in host memory. Width 0 selects poseidon2.h's kernel: field32.h's are
// empty outside SPIR-V images.
struct State {
  explicit State(const std::string&) {}
  int device = 0;
  sycl::queue queue;
  PowHits<uint64_t> result_memory{};
  Steps steps_memory{};
  PowHits<uint64_t>* const result = &result_memory;
  Steps* const steps = &steps_memory;
  StepsCache steps_cache;
  unsigned width = 0;
  std::mutex mutex;
};

// The kernels' attributes steer device code only. GCC parses no standard attribute after a GNU one on a lambda, and the
// SYCL ones are unknown on the host.
#define __attribute__(attributes)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#include "qpow_search.inc"
#pragma GCC diagnostic pop
#undef __attribute__
} // namespace mom_qpow

template <typename State> static State& persistentDeviceState(const std::string& key) {
  static std::map<std::string, std::unique_ptr<State>> states;
  std::unique_ptr<State>& state = states[key];
  if (!state) state = std::make_unique<State>(key);
  return *state;
}

using namespace mom_qpow;
#include "qpow_entry.inc"

// Boundaries at bit 31 and at a 32-bit carry, for header 00..1f and nonce high half 2a..2a (tests/vectors): the first
// counter of the new segment has the lowest hash of the 14 searched, 7 on each side. Its low nonce half and consensus
// hash are from tests/native/qpow-host.cpp `print`.
struct Boundary {
  uint64_t counter;
  const char *low, *hash;
};
static const Boundary kBoundaries[] = {
    {573ull << kSegmentBits, "0000004000000040000000400000004000000040000000403d02004000000040",
     "000302cb50b41823618eb098101ec29b1264ad341f4ac88396d43fc7e0aee38f"
     "9bfcb75de8622c345eca63dd1e16733cd41dab7bfad30986b838be896639c60b"},
    {290ull << kSegmentBits, "0000004000000040000000400000004000000040000000402201004000000040",
     "0007b28ad2a40800db10b0a9b773e989accf2c44574e53812cafb01cb160a422"
     "2b3c560f4089dfd4293f01f3d511af45745fc90ddcd8c83dbdc2fb23a3572c60"},
};

int main() {
  test::Failures check{"FAIL ", stdout};
  uint8_t blob[72] = {};
  for (unsigned i = 0; i < 32; ++i) {
    blob[i] = static_cast<uint8_t>(i);
    blob[32 + i] = 0x2a;
  }
  uint64_t mid[12];
  midstate(blob, blob + 32, mid);
  constexpr unsigned count = 14; // a stray or repeated hit still fits in the 15 slots
  for (const Boundary& b : kBoundaries) {
    const std::string at = " at counter " + std::to_string(b.counter);
    uint64_t nonces[GPU_MAX_HITS] = {b.counter - 7};
    uint8_t target[32], digest[64], low[32], output[GPU_MAX_HITS * 32], mix[GPU_MAX_HITS * 32];
    // An all-ones target makes every searched counter a hit.
    std::memset(target, 0xff, sizeof(target));
    const int all = qpow(0, 0, blob, 72, output, mix, nonces, target, nullptr, count, false, false, "gpu1");
    std::sort(nonces, nonces + count);
    bool once = all == count;
    for (unsigned i = 0; once && i < count; ++i) once = nonces[i] == b.counter - 7 + i;
    check(once, "every counter of the two launches once" + at);

    // The planted counter's hash as the target: only it meets the target, and only with the device word the second
    // segment's table gives it. The previous segment's table gives a word above the target.
    from_hex(b.hash, digest);
    from_hex(b.low, low);
    std::memcpy(target, digest, 32);
    Steps steps, stale;
    const Segment g = segment_setup(mid, b.counter >> kSegmentBits, steps);
    segment_setup(mid, (b.counter >> kSegmentBits) - 1, stale);
    uint64_t o0, o4;
    item_boxes(g, 0, o0, o4);
    check(bswap64(first_word(g, o0, o4, stale, 0)) > topWord(target),
          "the previous segment's table misses the target" + at);
    nonces[0] = b.counter - 7;
    const int planted = qpow(0, 0, blob, 72, output, mix, nonces, target, nullptr, count, false, false, "gpu1");
    uint8_t nonce_low[32];
    low_nonce(nonces[0], nonce_low);
    check(planted == 1 && nonces[0] == b.counter && !std::memcmp(nonce_low, low, 32) &&
              !std::memcmp(output, digest, 32) && !std::memcmp(mix, digest + 32, 32),
          "the planted counter, its nonce bytes and hash" + at);
  }
  if (check.count) return 1;
  std::printf("PASS qpow segments\n");
}
