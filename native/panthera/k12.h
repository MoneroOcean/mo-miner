// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Single-block KangarooTwelve(in[64], out[32], customization="") for Panthera initial hash.
// Uses Keccak-p[1600, 12] (the last 12 rounds of Keccak-f[1600]) with rate = 168 bytes.
static inline void panthera_k12_64_to_32(const uint8_t in[64], uint8_t out[32]) {
  static const uint64_t rc[12] = {
      0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
      0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
      0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
  };
  static const uint8_t pi[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
  static const uint8_t rho[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                                  27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};
  uint64_t st[25] = {0};
  memcpy(st, in, 64);
  uint8_t* b = (uint8_t*)st;
  // Message (64 B) || right_encode(0) (0x00 at byte 64) || domain delimiter 0x07 at byte 65 || 0x80 at rate-1 (167).
  b[65] ^= 0x07;
  b[167] ^= 0x80;
  for (int r = 0; r < 12; ++r) {
    uint64_t bc[5];
    for (int i = 0; i < 5; ++i) bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
    for (int i = 0; i < 5; ++i) {
      const uint64_t x = bc[(i + 1) % 5];
      const uint64_t t = bc[(i + 4) % 5] ^ ((x << 1) | (x >> 63));
      for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
    }
    uint64_t t = st[1];
    for (int i = 0; i < 24; ++i) {
      const int j = pi[i];
      const uint64_t tmp = st[j];
      st[j] = (t << rho[i]) | (t >> (64 - rho[i]));
      t = tmp;
    }
    for (int j = 0; j < 25; j += 5) {
      for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
      for (int i = 0; i < 5; ++i) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
    }
    st[0] ^= rc[r];
  }
  memcpy(out, st, 32);
}
