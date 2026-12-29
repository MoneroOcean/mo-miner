// The split search's register-only index hash must equal the byte-wise reference for every
// message, nonce and table row, and its truncated-table checks must match the reference indices.
// Compiles the device routines for the host.

#include "autolykos2-host.h"

int main() {
  uint64_t seed = 0x9E3779B97F4A7C15ULL;
  const auto next = [&] { // splitmix64
    uint64_t z = (seed += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  // Small, power-of-two and odd row counts: the row index is a 64-bit remainder by this count.
  for (const uint32_t n_len : {1U, 2U, 255U, 256U, 65537U, 1U << 20, 104729U}) {
    std::vector<uint32_t> table(static_cast<size_t>(n_len) * 8U);
    for (uint32_t& word : table) word = static_cast<uint32_t>(next());
    const uint64_t divisor = divM64(n_len);
    for (unsigned round = 0; round < 2000; ++round) {
      uint8_t message[32];
      for (uint8_t& byte : message) byte = static_cast<uint8_t>(next());
      // Nonces with every byte position exercised, including the all-ones and zero edges.
      const uint64_t nonce = round == 0 ? 0 : round == 1 ? UINT64_MAX : next();
      uint8_t reference[32];
      autolykos_index_hash_dev(message, nonce, table.data(), 0, n_len, divisor, reference);
      uint64_t message_words[4];
      std::memcpy(message_words, message, sizeof(message_words));
      uint32_t words[8];
      if (!autolykos_index_words_dev(message_words, nonce, table.data(), n_len, n_len, divisor, words)) return 1;
      for (unsigned i = 0; i < 8; ++i) {
        if (words[i] != load32_be_dev(reference + i * 4))
          return test::failure("n_len=%u round=%u word %u differs\n", n_len, round, i);
      }
      // A truncated table of `rows` rows: the first row decides the index words' flag, all 32 others the hold check.
      const uint32_t rows = n_len - n_len / 16U;
      uint8_t h1_input[40], h1[32];
      std::memcpy(h1_input, message, 32);
      for (unsigned i = 0; i < 8; ++i) h1_input[32 + i] = static_cast<uint8_t>(nonce >> ((7U - i) * 8U));
      blake2b256_oneblock_dev(h1_input, sizeof(h1_input), h1);
      const bool first_held = mod_u64(load64_be_dev(h1 + 24), n_len, divisor) < rows;
      uint32_t truncated[8];
      const bool flag = autolykos_index_words_dev(message_words, nonce, table.data(), rows, n_len, divisor, truncated);
      if (flag != first_held || (first_held && std::memcmp(truncated, words, sizeof(words)) != 0))
        return test::failure("n_len=%u round=%u first-row flag differs\n", n_len, round);
      bool held = true;
      for (unsigned k = 0; k < K_LEN; ++k) {
        const uint32_t idx = (static_cast<uint32_t>(reference[k & 31U]) << 24) |
                             (static_cast<uint32_t>(reference[(k + 1) & 31U]) << 16) |
                             (static_cast<uint32_t>(reference[(k + 2) & 31U]) << 8) | reference[(k + 3) & 31U];
        held &= idx % n_len < rows;
      }
      if (autolykos_rows_held_dev(words, rows, n_len, modM(n_len)) != held)
        return test::failure("n_len=%u round=%u row hold check differs\n", n_len, round);
    }
  }
}
