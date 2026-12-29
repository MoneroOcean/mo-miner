#include "test-common.h"
#include "../../native/consts.h"
#include "../../sycl/etchash/ethash.h"
#include "../../xmrig/base/crypto/sha3.h"

// Compile-only stand-ins for the SYCL hit store, which the epoch helpers never touch.
template <typename Word = uint8_t> struct PowHits {
  uint32_t count;
};
template <typename Word> uint32_t mom_store_pow_hit(PowHits<Word>*, uint64_t, const Word*) { return GPU_MAX_HITS; }

// Deterministic seed chain: each epoch's seed hash encodes that epoch, so tests name pool seeds. Both stand-ins count
// the Keccak steps the real chain would take: ethash_get_seedhash(e) costs e, one chain step costs 1.
static uint64_t keccak_steps = 0;
ethash_h256_t ethash_get_seedhash(const uint64_t epoch) {
  keccak_steps += epoch;
  ethash_h256_t seed{};
  seed.b[0] = static_cast<uint8_t>(epoch);
  seed.b[1] = static_cast<uint8_t>(epoch >> 8);
  seed.b[31] = 0xa5;
  return seed;
}
extern "C" sha3_return_t sha3_HashBuffer(unsigned bits, SHA3_FLAGS flags, const void* in, unsigned in_bytes, void* out,
                                         unsigned out_bytes) {
  assert(bits == 256 && flags == SHA3_FLAGS_KECCAK && in_bytes == HASH_LEN && out_bytes == HASH_LEN);
  ++keccak_steps;
  ethash_h256_t seed;
  std::memcpy(seed.b, in, HASH_LEN);
  const unsigned next = (seed.b[0] | seed.b[1] << 8) + 1u;
  seed.b[0] = static_cast<uint8_t>(next);
  seed.b[1] = static_cast<uint8_t>(next >> 8);
  std::memcpy(out, seed.b, HASH_LEN);
  return SHA3_RETURN_OK;
}

// The whole production device file: epoch constants, height helpers, is_zero_hash and the bounded pool-seed search.
#include "../../sycl/etchash/device.inc"

struct EpochResolver {
  uint8_t cached_seed_hash[HASH_LEN]{};
  uint32_t cached_seed_epoch = UINT32_MAX;
#include "etchash_resolve_epochs.inc"
};

static bool resolves(const uint32_t height, const uint8_t* const seed, uint32_t& epoch, uint32_t& seed_epoch) {
  EpochResolver resolver;
  try {
    resolver.resolve_epochs(height, seed, epoch, seed_epoch);
    return true;
  } catch (const std::string& error) {
    // Both are pool fields the miner cannot mine: Core reports them as a refused job, not a device failure.
    assert(error == std::string(JOB_REFUSED) + "etchash epoch past the size tables" ||
           error == std::string(JOB_REFUSED) + "unknown etchash seed hash");
    return false;
  }
}

int main() {
  const uint8_t zero_seed[HASH_LEN] = {};
  uint32_t epoch = 0, seed_epoch = 0;

  assert(resolves(0, nullptr, epoch, seed_epoch) && epoch == 0 && seed_epoch == 0);
  assert(resolves(11699999, zero_seed, epoch, seed_epoch) && epoch == 389 && seed_epoch == 389);
  assert(resolves(11700000, zero_seed, epoch, seed_epoch) && epoch == 195 && seed_epoch == 390);
  // ECIP-1099 seeds a doubled epoch from its first block, so the seed index stays even across the whole epoch.
  for (const uint32_t height : {24660000u, 24690000u, 24719999u})
    assert(resolves(height, nullptr, epoch, seed_epoch) && epoch == 411 && seed_epoch == 822);
  // The last height whose doubled epoch still has a libethash size-table entry.
  assert(resolves(122879999, zero_seed, epoch, seed_epoch) && epoch == 2047);
  // Pool-controlled heights past the tables must be rejected before cache_sizes/dag_sizes indexing.
  assert(!resolves(122880000, nullptr, epoch, seed_epoch));
  assert(!resolves(UINT32_MAX, zero_seed, epoch, seed_epoch));

  // A pool seed overrides the height and keeps pre-fork epochs below the fork's seed epoch.
  const ethash_h256_t pre_fork = ethash_get_seedhash(389);
  assert(resolves(UINT32_MAX, pre_fork.b, epoch, seed_epoch) && epoch == 389 && seed_epoch == 389);
  const ethash_h256_t last = ethash_get_seedhash(4095);
  assert(resolves(0, last.b, epoch, seed_epoch) && epoch == 2047 && seed_epoch == 4095);
  // The seed chain search is bounded; an unknown seed is rejected rather than guessed, after one walk of the chain.
  ethash_h256_t unknown = ethash_get_seedhash(4096);
  keccak_steps = 0;
  assert(!resolves(0, unknown.b, epoch, seed_epoch));
  assert(keccak_steps <= 4096);
  unknown.b[31] = 0;
  assert(!resolves(0, unknown.b, epoch, seed_epoch));
  std::printf("Etchash epoch bounds: height and seed resolution stay within %u table entries\n", ETHASH_MAX_EPOCH);
}
