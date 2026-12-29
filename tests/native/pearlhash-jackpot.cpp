// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
#include "fixture-random.h"
#include "pearlhash-host.h"

int main() {
  uint32_t state = 0x713acf09u;
  for (unsigned sample = 0; sample < 512; ++sample) {
    uint32_t words[16];
    uint8_t key[32], input[64], expected[32], actual[32], unrolled[32];
    for (auto& word : words) {
      nextWord(state);
      word = sample == 0 ? 0u : sample == 1 ? UINT32_MAX : state;
    }
    for (unsigned i = 0; i < sizeof(input); ++i) input[i] = static_cast<uint8_t>(words[i / 4] >> (8 * (i % 4)));
    for (unsigned i = 0; i < sizeof(key); ++i) key[i] = static_cast<uint8_t>(state + i * 37u + sample);
    pearlhash_b3::b3(input, sizeof(input), key, expected);
    pearlhash_b3::b3_keyed_64_words(words, key, actual);
    pearlhash_b3::b3_keyed_64_words(words, key, unrolled, true);
    if (std::memcmp(expected, actual, sizeof(actual)) != 0 || std::memcmp(expected, unrolled, sizeof(unrolled)) != 0)
      return test::failure("PearlHash fixed-block jackpot mismatch at sample %u\n", sample);
  }
  std::puts("PearlHash fixed-block jackpot matches general keyed BLAKE3 (512 fixtures)");
}
