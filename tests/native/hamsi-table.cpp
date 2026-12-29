// The Hamsi-512 expansion table that sph_hamsi_table.cpp builds from 64 base rows must equal, byte for byte, the
// 8 x 256-row table it replaced (sph_hamsi_helper.c with SPH_HAMSI_EXPAND_BIG == 8 at f2a4e34e).
#include "test-common.h"

#include "../../sycl/sha256.h"
#include "../../xmrig/crypto/ghostrider/sph_hamsi_table.h"

// SHA-256 of the 131072 table bytes, each word little-endian, rows in [j][x][w] order.
static const char* const expected = "e30832da052f6422dc6913fcb5ac8ceecae184a08871bcd351c47c87a1097bb5";

int main() {
  static_assert(sizeof sph_hamsi_T512.rows == 8 * 256 * 16 * 4, "table size");
  static uint8_t bytes[sizeof sph_hamsi_T512.rows];
  size_t n = 0;
  for (const auto& table : sph_hamsi_T512.rows)
    for (const auto& row : table)
      for (const sph_u32 word : row)
        for (int shift = 0; shift < 32; shift += 8) bytes[n++] = static_cast<uint8_t>(word >> shift);
  uint8_t digest[32];
  mom_sha256::hash(bytes, n, digest);
  char hex[65];
  for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
  if (std::strcmp(hex, expected) != 0)
    return test::failure("FAIL Hamsi-512 table sha256 %s, expected %s\n", hex, expected);
  std::puts("Hamsi-512 table matches the former 8-bit expansion table");
}
