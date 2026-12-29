#pragma once

#include <cstring>

// The SDK-free module, queue and compiler fixtures share handle types but model distinct driver faults.
using hipDevice_t = int;
using hipStream_t = void*;
using hipModule_t = void*;
using hipFunction_t = void*;
using hipEvent_t = void*;
using hipError_t = int;
using hiprtcProgram = void*;
using hiprtcResult = int;
inline constexpr hipError_t hipSuccess = 0;
inline constexpr hiprtcResult HIPRTC_SUCCESS = 0;

inline bool hipCompileOptions(int count, const char* const* options, const char* target) {
  return count == 3 && options && std::strcmp(options[0], "-O3") == 0 && std::strcmp(options[1], "--std=c++17") == 0 &&
         std::strcmp(options[2], target) == 0;
}
