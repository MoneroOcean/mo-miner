// Byte-wise loads and stores accept unaligned headers and produce the same words on every host.
static inline uint32_t load32_le_dev(const uint8_t* const input) {
  return (uint32_t)(input[0]) | ((uint32_t)(input[1]) << 8) |
         ((uint32_t)(input[2]) << 16) | ((uint32_t)(input[3]) << 24);
}

static inline uint64_t load64_le_dev(const uint8_t* const input) {
  return (uint64_t)(load32_le_dev(input)) |
         ((uint64_t)(load32_le_dev(input + 4)) << 32);
}

static inline void store32_le_dev(uint8_t* const output, const uint32_t value) {
  output[0] = (uint8_t)(value);
  output[1] = (uint8_t)(value >> 8);
  output[2] = (uint8_t)(value >> 16);
  output[3] = (uint8_t)(value >> 24);
}
