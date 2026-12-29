#pragma once

#include "test-common.h"

namespace test {
inline void require(bool condition, const char* message) {
  if (!condition) throw std::logic_error(message);
}

// Some suites collect independent failures so a single run can diagnose all of them.
struct Failures {
  const char* prefix;
  std::FILE* output = stderr;
  unsigned count = 0, limit = std::numeric_limits<unsigned>::max();
  void operator()(bool ok, const char* message) {
    if (ok) return;
    if (++count <= limit) std::fprintf(output, "%s%s\n", prefix, message);
  }
  void operator()(bool ok, const std::string& message) { (*this)(ok, message.c_str()); }
};

// An unexpected exception still escapes to the runner, including failures in the checked operation.
template <typename Error, typename Fn, typename Match> bool throws(Fn&& operation, Match matches) {
  try {
    operation();
  } catch (const Error& error) { return matches(error); }
  return false;
}

template <typename Error, typename Fn> bool throws(Fn&& operation) {
  return throws<Error>(operation, [](const Error&) { return true; });
}
} // namespace test

// Host executables that report the number of checks stop before using an invalid index or size.
struct TestChecks {
  const char* prefix;
  unsigned assertions = 0;

  void operator()(bool condition, const char* message) {
    ++assertions;
    if (condition) return;
    std::fprintf(stderr, "%s%s\n", prefix, message);
    std::abort();
  }
};

template <typename Fn> int run_checked_main(Fn&& fn, const char* prefix = "") {
  try {
    if constexpr (std::is_void_v<decltype(fn())>) {
      fn();
      return 0;
    } else return fn();
  } catch (const std::exception& error) { return test::failure("%s%s\n", prefix, error.what()); }
}

// Print the success marker only after every check has completed. Status-returning fixtures use run_checked_main.
template <typename Fn> int run_checked_test(const char* success, Fn&& fn, const char* prefix = "") {
  static_assert(std::is_void_v<decltype(fn())>);
  return run_checked_main([&] {
    fn();
    std::puts(success);
  }, prefix);
}
