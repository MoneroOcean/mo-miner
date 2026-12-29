// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define ETHASH_MIX_BYTES 128
#define ETHASH_HASH_BYTES 64
#define ETHASH_DATASET_PARENTS 256
#define ETHASH_CACHE_ROUNDS 3
#define ETHASH_ACCESSES 64
#define ETHASH_MAX_EPOCH 2048U

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ethash_h256 {
  uint8_t b[32];
} ethash_h256_t;

ethash_h256_t ethash_get_seedhash(uint64_t epoch);
bool ethash_compute_cache_nodes(void* nodes, uint64_t cache_size, const ethash_h256_t* seed);

#ifdef __cplusplus
}
#endif

static inline bool ethash_is_odd_prime(uint64_t n) {
  for (uint64_t d = 3; d <= n / d; d += 2) {
    if (n % d == 0) return false;
  }
  return true;
}

static inline uint64_t ethash_find_largest_prime(uint64_t n) {
  if (n < 2) return 0;
  if (n == 2) return 2;
  if ((n & 1u) == 0) --n;
  while (!ethash_is_odd_prime(n)) n -= 2;
  return n;
}

// Consensus Ethash/Etchash epoch DAG and light-cache sizes: largest prime item count <= init + epoch * growth.
static inline uint64_t ethash_calculate_datasize(uint32_t epoch) {
  const uint64_t items = (UINT64_C(1) << 30) / ETHASH_MIX_BYTES + (uint64_t)epoch * ((UINT64_C(1) << 23) / ETHASH_MIX_BYTES);
  return ethash_find_largest_prime(items) * ETHASH_MIX_BYTES;
}

static inline uint64_t ethash_calculate_cachesize(uint32_t epoch) {
  const uint64_t items = (UINT64_C(1) << 24) / ETHASH_HASH_BYTES + (uint64_t)epoch * ((UINT64_C(1) << 17) / ETHASH_HASH_BYTES);
  return ethash_find_largest_prime(items) * ETHASH_HASH_BYTES;
}
