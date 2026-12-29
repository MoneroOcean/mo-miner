#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace reference {

using byte = std::uint8_t;

constexpr int hex_digit(const char c) {
  return c >= '0' && c <= '9'   ? c - '0'
         : c >= 'a' && c <= 'f' ? c - 'a' + 10
         : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                : -1;
}

template <std::size_t N> constexpr bool parse_hex(std::string_view text, std::array<byte, N>& bytes) {
  if (text.size() != 2 * N) return false;
  for (std::size_t i = 0; i < N; ++i) {
    const int hi = hex_digit(text[2 * i]);
    const int lo = hex_digit(text[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    bytes[i] = static_cast<byte>((hi << 4) | lo);
  }
  return true;
}

template <std::size_t N, std::size_t Characters> constexpr auto from_hex(const char (&text)[Characters]) {
  static_assert(Characters == N * 2 + 1, "wrong hexadecimal length");
  std::array<byte, N> bytes{};
  if (!parse_hex({text, Characters - 1}, bytes)) throw "invalid hex";
  return bytes;
}

inline std::string to_hex(const byte* bytes, std::size_t length) {
  constexpr char digits[] = "0123456789abcdef";
  std::string text;
  text.reserve(2 * length);
  for (std::size_t i = 0; i < length; ++i) {
    text += digits[bytes[i] >> 4];
    text += digits[bytes[i] & 15];
  }
  return text;
}

template <std::size_t N> std::string to_hex(const std::array<byte, N>& bytes) {
  return to_hex(bytes.data(), bytes.size());
}

template <std::size_t Bytes> constexpr std::array<byte, Bytes> reversed(const std::array<byte, Bytes>& input) {
  std::array<byte, Bytes> output{};
  for (std::size_t i = 0; i < Bytes; ++i) { output[i] = input[Bytes - 1 - i]; }
  return output;
}

template <std::size_t... Sizes> constexpr auto concatenate(const std::array<byte, Sizes>&... parts) {
  std::array<byte, (Sizes + ...)> result{};
  std::size_t offset = 0;
  const auto append = [&](const auto& part) {
    for (byte value : part) result[offset++] = value;
  };
  (append(parts), ...);
  return result;
}

constexpr std::uint32_t load_le32(const byte* p) {
  std::uint32_t value = 0;
  for (unsigned i = 0; i < 4; ++i) value |= std::uint32_t(p[i]) << (8 * i);
  return value;
}

template <typename Word> constexpr void store_le(byte* dest, Word value) {
  for (unsigned i = 0; i < sizeof(Word); ++i) dest[i] = static_cast<byte>(value >> (8 * i));
}

} // namespace reference
