// Fixture for tests/hoohash-host.js: the device check and mining loop of sycl/hoohash/hoohash.cpp (recheck.inc is
// their actual source) against a scripted device check, device filter and canonical hash. The device filter is
// approximate, so the loop may return a nonce only with the canonical hash of that nonce, and only when that hash
// meets the target; and a device must pass the check before its first batch.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>

static constexpr unsigned HASH_LEN = 32, GPU_MAX_HITS = 15, MAX_FILTER_RETRIES = 8;

static void require(bool condition, const char* message) {
  if (!condition) throw std::logic_error(message);
}

namespace sycl {
struct event {};
} // namespace sycl
struct Result {
  uint32_t offset;
};
struct Queue {
  void memset(void* destination, int value, size_t bytes) { std::memset(destination, value, bytes); }
  sycl::event memcpy(void* destination, const void* source, size_t bytes) {
    std::memcpy(destination, source, bytes);
    return {};
  }
};
struct State {
  Queue queue;
  int device = 0;
  Result storage{};
  Result* result = &storage;
  bool filter_checked = false;
};
struct MomSyclHostTransferGuard {
  MomSyclHostTransferGuard(Queue&, const char*) {}
};
static void sycl_wait_and_throw(sycl::event, int) {}

// The scripted device reports the lowest nonce of `reported` in its range, right or wrong; `valid` holds the nonces
// whose canonical hash meets the target. A rogue device reports an offset outside its range.
static std::set<uint64_t> reported, valid;
static bool rogue, faulty;
static unsigned searches, recomputations, checks;
// The scripted device check fails on a faulty device, as check_filter does above its tolerance.
static void check_filter(State&, const uint8_t*, uint64_t, const std::string& dev_str) {
  ++checks;
  if (faulty) throw "HooHash GPU filter on " + dev_str + " differs from canonical math on 999 of 1024 nonces";
}
static sycl::event search(State& state, uint64_t first_nonce, unsigned count) {
  ++searches;
  const auto next = reported.lower_bound(first_nonce);
  if (rogue) state.result->offset = count;
  else if (next != reported.end() && *next - first_nonce < count)
    state.result->offset = static_cast<uint32_t>(*next - first_nonce);
  return {};
}
// The canonical hash names its nonce in the low bytes; its top byte decides the target test.
static void mom_hoohash_canonical_hash(const uint8_t*, uint64_t nonce, uint8_t* hash) {
  ++recomputations;
  std::memset(hash, valid.count(nonce) ? 0 : 0xff, HASH_LEN);
  std::memcpy(hash, &nonce, sizeof(nonce));
}
static bool mom_meets_target_le(const uint8_t* hash, const uint8_t* target) { return hash[31] <= target[31]; }

static int mine(State& state, const uint8_t* input, uint8_t* output, uint64_t* pnonce, const uint8_t* target,
                unsigned intensity, bool is_test = false) {
  const std::string dev_str = "gpu1";
#include "recheck.inc"
}

struct Run {
  int hits;
  uint64_t nonces[GPU_MAX_HITS];
  uint8_t hashes[GPU_MAX_HITS * HASH_LEN];
};
static Run run(uint64_t first_nonce, unsigned intensity) {
  State state;
  Run result{};
  const uint8_t input[72]{}, target[HASH_LEN]{};
  result.nonces[0] = first_nonce;
  searches = recomputations = 0;
  result.hits = mine(state, input, result.hashes, result.nonces, target, intensity);
  // Whatever the device reported, each returned nonce carries its own canonical hash and that hash meets the target.
  for (int i = 0; i < result.hits; ++i) {
    uint64_t named;
    std::memcpy(&named, result.hashes + i * HASH_LEN, sizeof(named));
    require(named == result.nonces[i] && result.hashes[i * HASH_LEN + 31] == 0 && valid.count(result.nonces[i]),
            "a returned nonce does not carry a canonical hash that meets the target");
    require(result.nonces[i] >= first_nonce && result.nonces[i] - first_nonce < intensity,
            "a returned nonce is outside the batch");
    require(!i || result.nonces[i] > result.nonces[i - 1], "a nonce was returned twice or out of order");
  }
  return result;
}

int main() {
  try {
    // A false candidate is dropped and the batch resumes behind it; an unreported valid nonce is simply not found.
    reported = {1005, 1009, 1020};
    valid = {1009, 1020, 1030};
    Run result = run(1000, 64);
    require(result.hits == 2 && result.nonces[0] == 1009 && result.nonces[1] == 1020, "false candidate handling");
    require(searches == 4 && recomputations == 3, "the batch was not resumed once per candidate");

    // A device that reports only wrong candidates returns nothing, after a bounded number of recomputations.
    reported.clear();
    for (uint64_t nonce = 2000; nonce < 2040; ++nonce) reported.insert(nonce);
    valid = {2039};
    result = run(2000, 64);
    require(result.hits == 0 && recomputations == MAX_FILTER_RETRIES, "rejected candidates were not bounded");

    // Hits found before the bound are kept.
    valid = {2001, 2039};
    result = run(2000, 64);
    require(result.hits == 1 && result.nonces[0] == 2001 && recomputations == MAX_FILTER_RETRIES + 1,
            "a hit before the rejection bound was lost");

    // The hit buffer bounds a batch in which every nonce is valid.
    valid = reported;
    result = run(2000, 64);
    require(result.hits == static_cast<int>(GPU_MAX_HITS) && result.nonces[GPU_MAX_HITS - 1] == 2014, "hit cap");

    // Candidates outside the requested range are never reported back.
    result = run(2030, 5);
    require(result.hits == 5 && result.nonces[4] == 2034, "range end");
    reported = {3000, 3064};
    valid = reported;
    result = run(3000, 64);
    require(result.hits == 1 && result.nonces[0] == 3000, "a nonce behind the batch was returned");

    // An offset outside the range is a device fault, not a candidate.
    rogue = true;
    bool thrown = false;
    try {
      run(4000, 64);
    } catch (const std::string&) { thrown = true; }
    require(thrown && recomputations == 0, "an out-of-range device offset was accepted");
    rogue = false;

    // A State runs the device check once, before its first batch; a vector test's check counts as that one.
    const uint8_t input[72]{}, target[HASH_LEN]{};
    uint8_t output[GPU_MAX_HITS * HASH_LEN];
    for (const bool tested : {false, true}) {
      State state;
      uint64_t nonces[GPU_MAX_HITS]{5000};
      checks = searches = 0;
      if (tested) mine(state, input, output, nonces, target, 64, true);
      require(checks == (tested ? 1u : 0u) && searches == 0, "a vector test did not run the device check alone");
      for (unsigned batch = 0; batch < 3; ++batch) mine(state, input, output, nonces, target, 64);
      require(searches == 3, "a batch did not search");
      require(checks == 1, "mining started without the device check, or repeated it");
    }

    // A failing check fails every call of that State before any search, so the device never mines, although its
    // range holds a valid nonce.
    faulty = true;
    reported = valid = {6001};
    State state;
    unsigned failed = 0;
    std::string failure;
    checks = searches = 0;
    for (unsigned batch = 0; batch < 2; ++batch) {
      uint64_t nonces[GPU_MAX_HITS]{6000};
      try {
        mine(state, input, output, nonces, target, 64);
      } catch (const std::string& error) {
        failed += error.find("HooHash GPU filter on gpu1 differs from canonical math") == 0;
        failure = error;
      }
    }
    require(failed == 2 && checks == 2 && searches == 0, "mining started without the device check, or after it failed");
    std::printf("PASS actual-source HooHash host recheck\nfailed device check: %s; %u searches\n", failure.c_str(),
                searches);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
