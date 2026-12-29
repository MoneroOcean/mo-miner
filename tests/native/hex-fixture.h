#pragma once

#include "test-common.h"
#include <charconv>
#include <iterator>

// The first eight digest or target bytes hold the high word in big-endian order.
template <std::size_t N> std::uint64_t topWord(const std::uint8_t (&bytes)[N]) {
  static_assert(N >= 8);
  std::uint64_t word = 0;
  for (unsigned b = 0; b < 8; ++b) word = word << 8 | bytes[b];
  return word;
}

// Proof dumps, replay digests and QPoW vectors use the same lowercase byte order.
template <typename Bytes> std::string hex(const Bytes& bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string out;
  for (std::uint8_t byte : bytes) {
    out += digits[byte >> 4];
    out += digits[byte & 15];
  }
  return out;
}

// Require two complete hex digits per byte, including for the QPoW print command's input.
template <typename Bytes> void from_hex(std::string_view text, Bytes& out) {
  const auto invalid = [] {
    std::fputs("Invalid hexadecimal fixture\n", stderr);
    std::exit(EXIT_FAILURE);
  };
  if (text.size() % 2 || text.size() / 2 != std::size(out)) invalid();
  for (std::uint8_t& byte : out) {
    const char* end = text.data() + 2;
    const auto result = std::from_chars(text.data(), end, byte, 16);
    if (result.ec != std::errc{} || result.ptr != end) invalid();
    text.remove_prefix(2);
  }
}

template <typename Bytes, std::size_t Characters> void from_hex(const char (&text)[Characters], Bytes& out) {
  static_assert(Characters == 2 * std::size(Bytes{}) + 1, "fixture hex length mismatch");
  from_hex(std::string_view(text, Characters - 1), out);
}
