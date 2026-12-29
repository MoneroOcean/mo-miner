// CPU-only dependency/lifecycle baseline; no queue or GPU kernel is dispatched.
#include "../../runtime/windows-stack.h"
#include <sycl/sycl.hpp>
#include <cstdio>
#include <stdexcept>
#if defined(MOM_NATIVE_DPCPP_L0) || defined(MOM_NATIVE_DPCPP_CUDA) || defined(MOM_NATIVE_DPCPP_OPENCL)
#include <unified-runtime/ur_api.h>
#include <unified-runtime/ur_ddi.h>
#endif
#ifdef MOM_NATIVE_DPCPP_OPENCL
#include <CL/cl.h>
#include <CL/cl_ext.h>
namespace ur::opencl { ur_result_t urAdapterGetDdiTables(ur_dditable_t*); }
namespace ocl {
extern decltype(::clGetPlatformIDs)* clGetPlatformIDs_ptr;
bool loadOCLLibrary();
void unloadOCLLibrary();
} // namespace ocl
#endif
#ifdef MOM_NATIVE_DPCPP_L0
namespace ur::level_zero { ur_result_t urAdapterGetDdiTables(ur_dditable_t*); }
namespace umf { ur_result_t getProviderNativeError(const char*, int32_t); }
extern "C" ur_result_t mom_ur_level_zero_v2_factory(ur_dditable_t*);
#endif
#ifdef MOM_NATIVE_DPCPP_CUDA
extern "C" ur_result_t mom_ur_cuda_factory(ur_dditable_t*);
#endif

int main() try {
#ifdef MOM_NATIVE_DPCPP_OPENCL
  // Exercise the linked ORIGINAL ICD entrypoint and complete UR dispatch population. Merely
  // finding no devices would also pass with a missing adapter or a rejected libOpenCL dlopen.
  if (!ocl::loadOCLLibrary() || ocl::clGetPlatformIDs_ptr != &::clGetPlatformIDs)
    throw std::runtime_error("OpenCL adapter did not bind its linked ICD entrypoint");
  ocl::unloadOCLLibrary();
  if (!ocl::loadOCLLibrary() || ocl::clGetPlatformIDs_ptr != &::clGetPlatformIDs)
    throw std::runtime_error("Static OpenCL entrypoint lifetime changed");
  cl_uint platforms = 123;
  if (clGetPlatformIDs(0, nullptr, &platforms) != CL_PLATFORM_NOT_FOUND_KHR || platforms)
    throw std::runtime_error("Unexpected static OpenCL no-driver result");
  ur_dditable_t opencl{};
  uint32_t adapters = 123;
  if (ur::opencl::urAdapterGetDdiTables(&opencl) != UR_RESULT_SUCCESS || !opencl.Adapter.pfnGet ||
      !opencl.Platform.pfnGet || !opencl.EnqueueExp.pfnKernelLaunchWithArgsExp ||
      urLoaderInit(0, nullptr) != UR_RESULT_SUCCESS ||
      opencl.Adapter.pfnGet(0, nullptr, &adapters) != UR_RESULT_ERROR_UNINITIALIZED || adapters)
    throw std::runtime_error("Static OpenCL adapter/ICD registration failed");
#endif
#ifdef MOM_NATIVE_DPCPP_CUDA
  ur_dditable_t cuda{};
  if (mom_ur_cuda_factory(nullptr) != UR_RESULT_ERROR_INVALID_NULL_POINTER ||
      mom_ur_cuda_factory(&cuda) != UR_RESULT_SUCCESS || !cuda.Adapter.pfnGet || !cuda.Platform.pfnGet ||
      !cuda.Device.pfnGet || !cuda.EnqueueExp.pfnKernelLaunchWithArgsExp ||
      urLoaderInit(0, nullptr) != UR_RESULT_SUCCESS)
    throw std::runtime_error("Static CUDA adapter/loader registration failed");
  uint32_t cuda_count = 0;
  if (urAdapterGet(0, nullptr, &cuda_count) != UR_RESULT_SUCCESS || cuda_count != 1)
    throw std::runtime_error("Static CUDA adapter was not registered exactly once");
#endif
#ifdef MOM_NATIVE_DPCPP_L0
  // A shared static image must retain this provider's real translator, not OpenCL's unused stub.
  if (umf::getProviderNativeError("Level Zero", UR_RESULT_ERROR_OUT_OF_HOST_MEMORY) !=
          UR_RESULT_ERROR_OUT_OF_HOST_MEMORY ||
      umf::getProviderNativeError("OpenCL", UR_RESULT_ERROR_OUT_OF_HOST_MEMORY) != UR_RESULT_ERROR_UNKNOWN)
    throw std::runtime_error("Static adapters changed provider-specific error translation");
  // An absent-device check alone could pass with a broken static registry. Admit the complete
  // adapter table and loader first; neither action dispatches any kernel or needs a driver.
  ur_dditable_t table{};
  if (ur::level_zero::urAdapterGetDdiTables(&table) != UR_RESULT_SUCCESS || !table.Adapter.pfnGet ||
      urLoaderInit(0, nullptr) != UR_RESULT_SUCCESS)
    throw std::runtime_error("Static Level Zero adapter/loader registration failed");
  uint32_t count = 123;
  // Query the L0 table directly: a simultaneously registered empty CUDA adapter must not be
  // mistaken for an Intel driver, nor change this adapter's own absent-driver result.
  const auto result = table.Adapter.pfnGet(0, nullptr, &count);
  // This upstream adapter reports UNSUPPORTED_VERSION for its empty driver list, not an ABI
  // mismatch. Check both its explicit result and zero count rather than hiding init failures.
  if (count || result != UR_RESULT_ERROR_UNSUPPORTED_VERSION)
    throw std::runtime_error("Unexpected Level Zero no-driver result");
  // V2 shares only opaque handles/table ABI with V1, never its implementation symbols.
  ur_dditable_t v2{};
  if (mom_ur_level_zero_v2_factory(nullptr) != UR_RESULT_ERROR_INVALID_NULL_POINTER ||
      mom_ur_level_zero_v2_factory(&v2) != UR_RESULT_SUCCESS || !v2.Adapter.pfnGet || !v2.Platform.pfnGet ||
      !v2.EnqueueExp.pfnKernelLaunchWithArgsExp)
    throw std::runtime_error("Static Level Zero V2 dispatch table is incomplete");
  count = 123;
  if (v2.Adapter.pfnGet(0, nullptr, &count) != UR_RESULT_ERROR_UNSUPPORTED_VERSION || count)
    throw std::runtime_error("Unexpected Level Zero V2 no-driver result");
#endif
  for (int attempt = 0; attempt < 3; ++attempt) {
#ifdef MOM_NATIVE_DPCPP_CUDA
    // This original adapter exposes a CUDA platform even without devices/driver. Do not
    // mistake its empty platform for actual hardware, or silently admit a usable device.
    for (const auto& platform : sycl::platform::get_platforms()) {
      if (platform.get_backend() != sycl::backend::ext_oneapi_cuda || !platform.get_devices().empty())
        throw std::runtime_error("The absent-driver CUDA baseline unexpectedly found a device");
    }
#else
    if (!sycl::platform::get_platforms().empty())
      throw std::runtime_error("This baseline must have no GPU driver/device access");
#endif
    bool missing = false;
    try {
      const sycl::device device{sycl::gpu_selector_v};
      (void)device;
    } catch (const sycl::exception&) { missing = true; }
    if (!missing) throw std::runtime_error("Unavailable device unexpectedly admitted");
    if (sycl::range<3>{2, 3, 5}.size() != 30 || sycl::sqrt(25.0f) != 5.0f)
      throw std::runtime_error("Maintained host SYCL API mismatch");
  }
  std::puts("Static DPC++ core: repeated absent-device/lifecycle and host API checks passed");
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
