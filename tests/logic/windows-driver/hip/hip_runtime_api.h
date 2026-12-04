#pragma once
// Headerless ABI fixture only; real Windows builds use the official HIP SDK declarations.
#include <cstddef>
enum hipError_t { hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorNoDevice = 100 };
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };
// HIP 6 numbering (CUDA's); HIP 5 numbered Host 0, Device 1, Array 2, Unified 3, Managed 4.
enum hipMemoryType {
  hipMemoryTypeUnregistered = 0,
  hipMemoryTypeHost = 1,
  hipMemoryTypeDevice = 2,
  hipMemoryTypeManaged = 3,
  hipMemoryTypeArray = 10,
  hipMemoryTypeUnified = 11
};
struct hipDeviceArch_t {
  unsigned hasGlobalInt32Atomics : 1;
};
// Every property HIP 5 and HIP 6 share, in HIP 5 order; the structures below place them at different offsets.
#define MOM_TEST_HIP_SHARED_PROPERTIES                                                                                \
  char name[256];                                                                                                     \
  size_t totalGlobalMem, sharedMemPerBlock;                                                                           \
  int regsPerBlock, warpSize, maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3], clockRate, memoryClockRate,       \
      memoryBusWidth;                                                                                                 \
  size_t totalConstMem;                                                                                               \
  int major, minor, multiProcessorCount, l2CacheSize, maxThreadsPerMultiProcessor, computeMode, clockInstructionRate; \
  hipDeviceArch_t arch;                                                                                               \
  int concurrentKernels, pciDomainID, pciBusID, pciDeviceID;                                                          \
  size_t maxSharedMemoryPerMultiProcessor;                                                                            \
  int isMultiGpuBoard, canMapHostMemory;                                                                              \
  char gcnArchName[256];                                                                                              \
  int integrated, cooperativeLaunch, cooperativeMultiDeviceLaunch, maxTexture1DLinear, maxTexture1D, maxTexture2D[2], \
      maxTexture3D[3];                                                                                                \
  unsigned *hdpMemFlushCntl, *hdpRegFlushCntl;                                                                        \
  size_t memPitch, textureAlignment, texturePitchAlignment;                                                           \
  int kernelExecTimeoutEnabled, ECCEnabled, tccDriver, cooperativeMultiDeviceUnmatchedFunc,                           \
      cooperativeMultiDeviceUnmatchedGridDim, cooperativeMultiDeviceUnmatchedBlockDim,                                \
      cooperativeMultiDeviceUnmatchedSharedMem, isLargeBar, asicRevision, managedMemory,                              \
      directManagedMemAccessFromHost, concurrentManagedAccess, pageableMemoryAccess,                                  \
      pageableMemoryAccessUsesHostPageTables;
struct hipDeviceProp_tR0600 {
  char uuid[16];
  MOM_TEST_HIP_SHARED_PROPERTIES
  int hipReserved[32];
};
typedef hipDeviceProp_tR0600 hipDeviceProp_t;
struct hipPointerAttribute_t {
  hipMemoryType type;
  int device;
  void *devicePointer, *hostPointer;
  int isManaged;
  unsigned allocationFlags;
};
#define hipGetDeviceProperties hipGetDevicePropertiesR0600
hipError_t hipRuntimeGetVersion(int*);
hipError_t hipDriverGetVersion(int*);
hipError_t hipGetDeviceCount(int*);
hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int);
hipError_t hipPointerGetAttributes(hipPointerAttribute_t*, const void*);
hipError_t hipSetDevice(int);
hipError_t hipMalloc(void**, size_t);
hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind);
hipError_t hipFree(void*);
