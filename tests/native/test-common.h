#pragma once

// Common C++17 surface for standalone host tests and source-extracted probes.
// Keep threading, file I/O and platform headers local to the fixtures that need them.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdarg>
#include <cstddef>
#include <stddef.h>
#include <cstdint>
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace test {
// A failed check in a status-returning fixture reports its original diagnostic before unwinding.
#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
inline int failure(const char* format, ...) {
  std::va_list args;
  va_start(args, format);
  std::vfprintf(stderr, format, args);
  va_end(args);
  return 1;
}
} // namespace test

// The local checker owns counting and failure policy. Evaluate once, using the source expression as the
// diagnostic for self-describing checks. Keep explicit messages for mutation tests and contextual failures.
#define TEST_REQUIRE(...) require((__VA_ARGS__), #__VA_ARGS__)
#define TEST_CHECK(...)   check((__VA_ARGS__), #__VA_ARGS__)
