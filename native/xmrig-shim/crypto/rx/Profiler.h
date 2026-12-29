// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
#pragma once

#include <stddef.h>
#include "crypto/randomx/blake2/blake2.h"

#define PROFILE_SCOPE(x)

struct rx_blake2b_wrapper {
  static inline void run(void* out, size_t outlen, const void* in, size_t inlen) {
    rx_blake2b(out, outlen, in, inlen);
  }
};
