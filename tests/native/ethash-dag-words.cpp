#include "test-common.h"
#include "../../sycl/etchash/ethash.h"

// Production ethash_dag_words_addressable from sycl/ethash-dag.inc, shared by Etchash and KawPow.
#include "ethash_dag_words.inc"
// Production mom_ethash_epoch_fits from sycl/lib-internal.h, the device-memory check of the shared DAG rebuild.
#include "ethash_epoch_fits.inc"

int main() {
  constexpr uint64_t words = uint64_t{1} << 32;
  for (uint64_t count : {words - 1, words, words + 1, uint64_t{0}, UINT64_MAX})
    assert(ethash_dag_words_addressable(count) == (count <= words));
  // MeowPow at height 2188000 (epoch 291, sized as 1164): DAG 10838078336 B, cache 169344832 B.
  constexpr uint64_t meow_dag = UINT64_C(10838078336), meow_cache = UINT64_C(169344832);
  assert(!mom_ethash_epoch_fits(meow_dag, meow_cache, UINT64_C(8589934592))); // 8 GB RTX 2060 SUPER
  assert(mom_ethash_epoch_fits(meow_dag, meow_cache, UINT64_C(12622168064))); // 12 GB RTX 3060
  assert(mom_ethash_epoch_fits(meow_dag, meow_cache, meow_dag + meow_cache));
  assert(!mom_ethash_epoch_fits(meow_dag, meow_cache, meow_dag + meow_cache - 1));
  assert(!mom_ethash_epoch_fits(UINT64_MAX, 1, UINT64_MAX)); // no wrap-around
  constexpr unsigned epochs = ETHASH_MAX_EPOCH;
  static_assert(epochs == 2048);
  unsigned first = epochs;
  for (unsigned epoch = 0; epoch < epochs; ++epoch) {
    const uint64_t dag_size = ethash_calculate_datasize(epoch);
    assert(dag_size % 128 == 0);
    assert(ethash_calculate_cachesize(epoch) % 64 == 0);
    const bool accepted = ethash_dag_words_addressable(dag_size / sizeof(uint32_t));
    assert(accepted == (epoch < 1921));
    if (!accepted && first == epochs) first = epoch;
  }
  assert(first == 1921);
  assert(ethash_calculate_datasize(first) == UINT64_C(17188256896));
  std::printf("Ethash DAG word limit: 5 boundaries + %u immutable epochs; "
              "first rejected=%u, DAG=%llu bytes\n",
              epochs, first, static_cast<unsigned long long>(ethash_calculate_datasize(first)));
}
