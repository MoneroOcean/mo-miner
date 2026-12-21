// Native Windows binds HIP to the installed AMD display driver, never a bundled runtime.
#pragma once
#ifndef _WIN32
#error The HIP system-driver bridge is Windows-only; Linux HIP remains statically linked.
#endif
#include "system-driver.h"
#include <hip/hip_runtime_api.h>
#include <type_traits>

namespace mom::runtime {
struct WindowsHipPolicy {
  template <class> static constexpr SystemDriver driver() { return SystemDriver::hip; }

  template <class Result, const char*, class... Args> static Result fallback(Args...) {
    if constexpr (std::is_same_v<Result, hipError_t>) return hipErrorNoDevice;
    else if constexpr (std::is_same_v<Result, const char*>) return "AMD HIP system driver is unavailable";
    else
      static_assert(std::is_same_v<Result, hipError_t>, "Review the missing-driver fallback for this HIP result type");
  }
};

// Generated __imp_ bindings retain the official SDK signature. Nothing loads during static
// initialization: the first actual HIP call resolves only System32, then caches success/failure
// for process lifetime. Absent drivers/exports must never fabricate successful GPU operations.
template <class Signature> using WindowsHipCall = WindowsDriverCall<WindowsHipPolicy, Signature>;
} // namespace mom::runtime
