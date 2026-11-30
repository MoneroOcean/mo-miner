// Byte-wise loads and stores accept unaligned headers and produce the same words on every host.
inline uint32_t load32_le_dev(const uint8_t* const input) {
  return static_cast<uint32_t>(input[0]) | (static_cast<uint32_t>(input[1]) << 8) |
         (static_cast<uint32_t>(input[2]) << 16) | (static_cast<uint32_t>(input[3]) << 24);
}

inline uint64_t load64_le_dev(const uint8_t* const input) {
  return static_cast<uint64_t>(load32_le_dev(input)) |
         (static_cast<uint64_t>(load32_le_dev(input + 4)) << 32);
}

inline void store32_le_dev(uint8_t* const output, const uint32_t value) {
  output[0] = static_cast<uint8_t>(value);
  output[1] = static_cast<uint8_t>(value >> 8);
  output[2] = static_cast<uint8_t>(value >> 16);
  output[3] = static_cast<uint8_t>(value >> 24);
}
