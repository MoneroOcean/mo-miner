#pragma once
// Headerless ABI fixture only; real Windows builds use the official HIP SDK declarations.
#include <cstddef>
enum hipError_t { hipSuccess = 0, hipErrorNoDevice = 100 };
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };
struct hipDeviceProp_tR0600 {
  char gcnArchName[256];
  int warpSize;
  size_t totalGlobalMem;
};
typedef hipDeviceProp_tR0600 hipDeviceProp_t;
#define hipGetDeviceProperties hipGetDevicePropertiesR0600
hipError_t hipRuntimeGetVersion(int*);
hipError_t hipDriverGetVersion(int*);
hipError_t hipGetDeviceCount(int*);
hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int);
hipError_t hipSetDevice(int);
hipError_t hipMalloc(void**, size_t);
hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind);
hipError_t hipFree(void*);
