#pragma once

// SDK-free types for the extracted compiler, module loader and device-selection methods.
using CUdevice = int;
using CUresult = int;
using CUmodule = void*;
using CUfunction = void*;
using nvrtcProgram = void*;
using nvrtcResult = int;
inline constexpr CUresult CUDA_SUCCESS = 0;
inline constexpr nvrtcResult NVRTC_SUCCESS = 0;
