#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <boost/multiprecision/cpp_int.hpp>

namespace reference {

using boost::multiprecision::cpp_int;

template <std::size_t Bytes> cpp_int from_big_endian(const std::array<std::uint8_t, Bytes>& bytes) {
  cpp_int value = 0;
  for (const std::uint8_t item : bytes) {
    value <<= 8;
    value += item;
  }
  return value;
}

inline std::array<std::uint8_t, 32> to_big_endian_256(cpp_int value) {
  std::array<std::uint8_t, 32> bytes{};
  for (std::size_t i = bytes.size(); i-- > 0;) {
    bytes[i] = static_cast<std::uint8_t>((value & 0xff).convert_to<unsigned>());
    value >>= 8;
  }
  return bytes;
}

} // namespace reference
