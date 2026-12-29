#pragma once

// Use the same compiler flags as the source snippets. These describe the test build, never the host devices.
namespace profile {
#ifdef __linux__
inline constexpr bool linuxHost = true;
#else
inline constexpr bool linuxHost = false;
#endif
#ifdef MOM_SYCL_PORTABLE_OPENCL
inline constexpr bool portable = true;
#else
inline constexpr bool portable = false;
#endif
#ifdef MOM_SYCL_ADAPTIVECPP
inline constexpr bool adaptive = true;
#else
inline constexpr bool adaptive = false;
#endif
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
inline constexpr bool adaptiveCuda = true;
#else
inline constexpr bool adaptiveCuda = false;
#endif
#ifdef MOM_SYCL_HAS_CUDA
inline constexpr bool cuda = true;
#else
inline constexpr bool cuda = false;
#endif
inline constexpr bool hasCuda = cuda || adaptiveCuda;
inline constexpr bool linuxCuda = linuxHost && adaptiveCuda;
} // namespace profile
