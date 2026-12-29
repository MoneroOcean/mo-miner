#pragma once

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <new>
#include <sstream>
#include "fault-harness.h"

static bool fail_allocation = false;
static unsigned allocation_faults = 0;
// Keep custom allocation hooks opaque to GCC's inlined new/delete mismatch analysis.
[[gnu::noinline]] void* operator new(std::size_t size) {
  if (fail_allocation) {
    fail_allocation = false;
    ++allocation_faults;
    throw std::bad_alloc();
  }
  if (void* memory = std::malloc(size ? size : 1)) return memory;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* memory) noexcept { std::free(memory); }
[[gnu::noinline]] void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

static int fault = 0;
static int handles[8];
static bool program_live = false;
struct RtcMockCounts {
  unsigned creates = 0, destroys = 0, null_destroys = 0;
  unsigned compile = 0, log_size = 0, log = 0;
  unsigned code_size = 0, code = 0, cubin_size = 0;
  unsigned cubin = 0, ptx_size = 0, ptx = 0;
  unsigned module_load = 0, late_load = 0, release_with_program = 0;
  unsigned load_with_program = 0;
} counts;

static int rtc_mock_get_log_size(void* program, std::size_t* size) {
  ++counts.log_size;
  if (!program || fault == 5) return 1;
  *size = 4096;
  if (fault == 9) fail_allocation = true;
  return 0;
}
static int rtc_mock_get_log(void*, char* output) {
  ++counts.log;
  if (fault == 6) return 1;
  std::strcpy(output, "fake compiler diagnostic");
  return 0;
}
static int rtc_mock_destroy_program(void** program) {
  if (*program) {
    ++counts.destroys;
    program_live = false;
  } else {
    ++counts.null_destroys;
  }
  // Do not clear the API out-parameter: the owner must clear its own record.
  return 0;
}
static const char* rtc_mock_error_string(int) { return "fake compiler error"; }

template <typename Program, typename Api, typename CreateFn>
static int run_rtc_owner_case(const int case_id, Api& api, CreateFn create_fn) {
  static_assert(!std::is_copy_constructible_v<Program>);
  static_assert(!std::is_copy_assignable_v<Program>);
  if (case_id == 13) {
    {
      Program program(api);
      require(program.get() == nullptr, "empty program is not null");
      program.reset();
      program.reset();
    }
    require(counts.destroys == 0 && counts.null_destroys == 0, "empty program was destroyed");
    std::puts("PASS empty owner");
    return 0;
  }
  {
    Program program(api);
    require(create_fn(program.address(), "source", "owner", 0, nullptr, nullptr) == 0, "owner creation failed");
    program.reset();
    require(program.get() == nullptr, "reset retained handle");
    program.reset();
  }
  require(counts.destroys == 1 && !program_live, "reset/destructor repeated destruction");
  std::puts("PASS explicit reset");
  return 0;
}

// Both compiler fixtures use the same fault numbers for cases 0 through 14.
static int rtc_mock_create_handle(void** output) {
  ++counts.creates;
  if (fault == 2) return 1;
  if (fault == 12) {
    *output = nullptr;
    return 0;
  }
  *output = &handles[0];
  program_live = true;
  return fault == 3 ? 1 : 0;
}

static bool rtc_mock_compile_fails(void* program) {
  return !program || fault == 4 || fault == 5 || fault == 6 || fault == 9;
}

struct RtcApi {
  static int create_program(void**, const char*, const char*, int, const char* const*, const char* const*);
  static int compile_program(void*, int, const char* const*);
  static constexpr auto get_log_size = rtc_mock_get_log_size;
  static constexpr auto get_log = rtc_mock_get_log;
  static constexpr auto destroy_program = rtc_mock_destroy_program;
  static constexpr auto error_string = rtc_mock_error_string;
};

// The two boundary faults are consecutive in each runner. Never copy into a rejected image.
struct RtcImage {
  int empty;
  std::size_t limit;

  int size(std::size_t* bytes) const {
    ++counts.code_size;
    if (fault == 7) return 1;
    *bytes = fault == empty ? 0 : fault == empty + 1 ? limit + 1 : 4096;
    if (fault == 10) fail_allocation = true;
    return 0;
  }
  int read(char* output) const {
    ++counts.code;
    if (fault == 8 || fault == empty || fault == empty + 1) return 1;
    std::memset(output, 0, 4096);
    std::memcpy(output, "fake code", 9);
    return 0;
  }
};

static int rtc_handle(void** out, unsigned index) {
  *out = &handles[index];
  return 0;
}

static int rtc_load_module(void** module, unsigned index) {
  ++counts.module_load;
  if (program_live) ++counts.load_with_program;
  return rtc_handle(module, index);
}

static void check_rtc_programs(unsigned creates) {
  require(counts.load_with_program == 0, "module loaded before compiler program destruction");
  // A failed create can still transfer ownership (case 3), and success can return null (case 12).
  const unsigned owned = fault == 2 || fault == 12 ? 0u : creates;
  require(counts.creates == creates, "create count changed");
  require(counts.destroys == owned, "temporary program not destroyed once");
  require(!program_live, "temporary program leaked");
  require(counts.null_destroys == 0, "null program passed to destroy");
  require(allocation_faults == (fault == 9 || fault == 10 ? 1u : 0u), "allocation injection did not execute");
  const unsigned failure_calls[] = {counts.compile, counts.log_size, counts.log, counts.code_size, counts.code};
  if (fault >= 4 && fault <= 8) require(failure_calls[fault - 4] == 1, "fault injection stage was not reached");
}
