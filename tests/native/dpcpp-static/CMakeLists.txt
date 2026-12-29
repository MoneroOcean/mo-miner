cmake_minimum_required(VERSION 3.20)
project(mom_static_dpcpp_probe LANGUAGES C CXX)
include(CheckCXXCompilerFlag)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(WIN32)
  set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
  set(MOM_STATIC_WINDOWS ON CACHE BOOL "Native Windows archives share the application's static CRT" FORCE)
  file(READ "${MOM_DPCPP_UMF}/cmake/helpers.cmake" umf_compile_options LIMIT 65536)
  string(FIND "${umf_compile_options}" "MOM_STATIC_WINDOWS" umf_static_crt)
  if(umf_static_crt EQUAL -1)
    message(FATAL_ERROR "Native Windows UMF requires runtime/umf-static-windows.patch")
  endif()
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffunction-sections -fdata-sections")
endif()
set(SYCL_SOURCE_DIR "${MOM_DPCPP_SOURCE}/sycl")
set(sycl_inc_dir "${SYCL_SOURCE_DIR}/include")
set(SYCL_MAJOR_VERSION 9)
set(SYCL_VERSION_STRING 9.0.0-0)
set(SYCL_ENABLE_MAJOR_RELEASE_PREVIEW_LIB OFF)
# The static runtime carries no source compiler; kernels arrive as device images.
set(SYCL_ENABLE_EXTENSION_JIT OFF)
set(SYCL_ENABLE_XPTI_TRACING OFF)
set(SYCL_ENABLE_STACK_PRINTING OFF)
set(LLVM_ENABLE_ZSTD OFF)
set(UR_STATIC_LOADER ON)
if(WIN32)
  # The optional mock adapter is not a mining backend and otherwise adds an application DLL.
  set(UR_BUILD_ADAPTER_MOCK OFF CACHE BOOL "" FORCE)
endif()
set(UR_STATIC_ADAPTER_OPENCL OFF)
foreach(backend L0 L0_V2 CUDA HIP OPENCL NATIVE_CPU OFFLOAD ALL)
  set(UR_BUILD_ADAPTER_${backend} OFF CACHE BOOL "" FORCE)
endforeach()
set(UR_BUILD_TESTS OFF CACHE BOOL "")
set(UR_BUILD_EXAMPLES OFF CACHE BOOL "")
set(UR_BUILD_TOOLS OFF CACHE BOOL "")
set(UR_ENABLE_SANITIZER OFF CACHE BOOL "")
set(UR_ENABLE_SYMBOLIZER OFF CACHE BOOL "")
set(UR_ENABLE_TRACING OFF CACHE BOOL "")
set(UR_USE_EXTERNAL_UMF OFF CACHE BOOL "")
set(UMF_BUILD_SHARED_LIBRARY OFF CACHE BOOL "")
set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "")
set(FETCHCONTENT_SOURCE_DIR_UNIFIED-MEMORY-FRAMEWORK "${MOM_DPCPP_UMF}" CACHE PATH "")
# Reuse generated headers from the checksum-pinned SDK, without installing over it or duplicating
# upstream's header generator. The build helper verifies matching source/compiler revisions.
add_custom_target(sycl-headers)
if(MOM_DPCPP_LEVEL_ZERO_SOURCE OR MOM_DPCPP_CUDA_SDK)
  if(NOT MOM_DPCPP_HWLOC)
    message(FATAL_ERROR "Static adapter allocation needs its private pinned hwloc source")
  endif()
  set(UMF_LINK_HWLOC_STATICALLY ON CACHE BOOL "" FORCE)
  set(FETCHCONTENT_SOURCE_DIR_HWLOC_TARG "${MOM_DPCPP_HWLOC}" CACHE PATH "" FORCE)
endif()
if(MOM_DPCPP_LEVEL_ZERO_SOURCE)
  set(UR_BUILD_ADAPTER_L0 ON CACHE BOOL "" FORCE)
  set(UR_BUILD_ADAPTER_L0_V2 ON CACHE BOOL "" FORCE)
  set(UR_STATIC_ADAPTER_L0 ON CACHE BOOL "" FORCE)
  set(BUILD_STATIC ON CACHE BOOL "" FORCE)
  # BUILD_STATIC alone is only a dispatch stub requiring libze_loader.so at runtime.
  set(MOM_EMBEDDED_LEVEL_ZERO ON CACHE BOOL "" FORCE)
  set(BUILD_L0_LOADER_TESTS OFF CACHE BOOL "" FORCE)
  set(UMF_STATIC_LEVEL_ZERO ON CACHE BOOL "" FORCE)
  add_subdirectory("${MOM_DPCPP_LEVEL_ZERO_SOURCE}" level-zero-loader)
  # Upstream's FetchLevelZero would copy aliases into its source tree. Copy the headers into
  # the build directory instead so the pinned source stays read-only and no external symlink
  # enters the sealed SDK archive.
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/l0-include/level_zero")
  file(COPY "${MOM_DPCPP_LEVEL_ZERO_SOURCE}/include/" DESTINATION "${CMAKE_BINARY_DIR}/l0-include/level_zero")
  set(LEVEL_ZERO_INCLUDE_DIR "${MOM_DPCPP_LEVEL_ZERO_SOURCE}/include")
  add_library(LevelZeroLoader INTERFACE)
  # Keep original constructor-only context members when consuming the full static archive.
  if(WIN32)
    target_link_libraries(LevelZeroLoader INTERFACE ze_loader)
    target_link_options(LevelZeroLoader INTERFACE "/wholearchive:$<TARGET_FILE:ze_loader>")
  else()
    target_link_libraries(LevelZeroLoader INTERFACE -Wl,--push-state,--whole-archive ze_loader -Wl,--pop-state)
  endif()
  target_include_directories(LevelZeroLoader INTERFACE "${LEVEL_ZERO_INCLUDE_DIR}")
  add_library(LevelZeroLoader-Headers INTERFACE)
  target_include_directories(LevelZeroLoader-Headers INTERFACE "${LEVEL_ZERO_INCLUDE_DIR}" "${CMAKE_BINARY_DIR}/l0-include")
  add_library(ComputeRuntimeLevelZero-Headers INTERFACE)
  target_include_directories(ComputeRuntimeLevelZero-Headers INTERFACE "${MOM_DPCPP_COMPUTE_HEADERS}" "${MOM_DPCPP_COMPUTE_HEADERS}/level_zero/include")
endif()
if(MOM_DPCPP_CUDA_SDK)
  # The isolated object keeps upstream's link dependencies in this parent directory. Imported
  # targets created only inside the original adapter's subdirectory are not visible here.
  find_package(Threads REQUIRED)
  set(UR_BUILD_ADAPTER_CUDA ON CACHE BOOL "" FORCE)
  set(UR_STATIC_ADAPTER_CUDA ON CACHE BOOL "" FORCE)
  set(CUDAToolkit_ROOT "${MOM_DPCPP_CUDA_SDK}" CACHE PATH "" FORCE)
  set(UMF_BUILD_CUDA_PROVIDER ON CACHE BOOL "" FORCE)
  set(UMF_CUDA_INCLUDE_DIR "${MOM_DPCPP_CUDA_SDK}/include" CACHE PATH "" FORCE)
  if(WIN32)
    # UMF uses only these headers when GPU tests/examples are off. Do not invoke a
    # Linux nvcc, an unexecutable Windows nvcc, or a fabricated version-query stub.
    set(CMAKE_DISABLE_FIND_PACKAGE_CUDA ON)
    if(NOT IS_ABSOLUTE "${MOM_DPCPP_CUDA_SDK}" OR NOT EXISTS "${MOM_DPCPP_CUDA_SDK}/include/nvml.h")
      message(FATAL_ERROR "Native Windows CUDA needs its explicit official SDK headers")
    endif()
    file(STRINGS "${MOM_DPCPP_CUDA_SDK}/include/cuda.h" cuda_header_version REGEX "^#define CUDA_VERSION +[0-9]+")
    if(NOT cuda_header_version MATCHES "^#define CUDA_VERSION +([0-9]+)$" OR CMAKE_MATCH_1 LESS 10010)
      message(FATAL_ERROR "Native Windows CUDA needs CUDA headers version 10.1 or later")
    endif()
    set(CUDAToolkit_INCLUDE_DIRS "${MOM_DPCPP_CUDA_SDK}/include")
  endif()
endif()
if(MOM_DPCPP_OPENCL_SOURCE OR MOM_DPCPP_OPENCL_HEADERS)
  if(NOT MOM_DPCPP_OPENCL_SOURCE OR NOT MOM_DPCPP_OPENCL_HEADERS)
    message(FATAL_ERROR "Static OpenCL requires its pinned ICD loader source and headers")
  endif()
  set(OPENCL_ICD_LOADER_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(OPENCL_ICD_LOADER_HEADERS_DIR "${MOM_DPCPP_OPENCL_HEADERS}" CACHE PATH "" FORCE)
  set(ENABLE_OPENCL_LAYERS OFF CACHE BOOL "" FORCE)
  set(ENABLE_OPENCL_LAYERINFO OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  add_subdirectory("${MOM_DPCPP_OPENCL_SOURCE}" opencl-icd-loader)
  if(WIN32)
    # A CMake option alone cannot secure an unpatched cached ICD source tree.
    file(READ "${MOM_DPCPP_OPENCL_SOURCE}/loader/icd.c" opencl_env_source LIMIT 65536)
    file(READ "${MOM_DPCPP_OPENCL_SOURCE}/loader/windows/icd_windows.c" opencl_driver_source LIMIT 65536)
    string(FIND "${opencl_env_source}" "MOM_NATIVE_STATIC_OPENCL_WINDOWS" opencl_env_guard)
    string(FIND "${opencl_driver_source}" "mom_native_opencl_load_driver" opencl_driver_guard)
    if(opencl_env_guard EQUAL -1 OR opencl_driver_guard EQUAL -1)
      message(FATAL_ERROR "Native Windows OpenCL requires runtime/opencl-static-windows.patch")
    endif()
    target_compile_definitions(OpenCL PRIVATE MOM_NATIVE_STATIC_OPENCL_WINDOWS)
    target_include_directories(OpenCL PRIVATE "${MOM_SOURCE_REPO}/runtime")
    # A static ICD is part of mom.exe, not a separately versioned OpenCL DLL. Do not
    # import its DLL version resource (or require another resource-compiler SDK path).
    get_target_property(opencl_sources OpenCL SOURCES)
    list(FILTER opencl_sources EXCLUDE REGEX "(^|/)loader/windows/OpenCL\\.rc$")
    set_property(TARGET OpenCL PROPERTY SOURCES "${opencl_sources}")
  endif()
  set(UR_BUILD_ADAPTER_OPENCL ON CACHE BOOL "" FORCE)
  set(UR_STATIC_ADAPTER_OPENCL ON CACHE BOOL "" FORCE)
  set(UR_STATIC_OPENCL_ICD ON CACHE BOOL "" FORCE)
endif()
add_subdirectory("${MOM_DPCPP_SOURCE}/unified-runtime" ur-runtime)
if(WIN32)
  # Upstream UR explicitly selects /MD. All static application components must share /MT.
  foreach(target ur_loader ur_common ur_adapter_opencl ur_adapter_cuda ur_adapter_level_zero ur_adapter_level_zero_v2)
    if(TARGET ${target})
      set_property(TARGET ${target} PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
    endif()
  endforeach()
  if(MOM_DPCPP_LEVEL_ZERO_SOURCE OR MOM_DPCPP_CUDA_SDK OR MOM_DPCPP_OPENCL_SOURCE)
    # Native Windows profiles own their linked UR factories; disable the UR application-DLL fallback.
    target_compile_definitions(ur_loader PRIVATE MOM_NATIVE_STATIC_ADAPTERS)
  endif()
endif()
if(MOM_DPCPP_LEVEL_ZERO_SOURCE AND NOT WIN32)
  find_program(MOM_NODE node REQUIRED)
  set(l0_v2_output "${CMAKE_BINARY_DIR}/level-zero-v2-native")
  set(l0_v2_object "${l0_v2_output}/adapter.o")
  add_custom_command(OUTPUT "${l0_v2_object}"
      COMMAND ${CMAKE_COMMAND} -E env MOM_AOT_BUILD_ONLY=1 "${MOM_NODE}"
          "${MOM_SOURCE_REPO}/scripts/native-level-zero-adapter.js" $<TARGET_FILE:ur_adapter_level_zero_v2>
          "${CMAKE_CXX_COMPILER}" "${MOM_DPCPP_SOURCE}/unified-runtime/include" "${l0_v2_output}"
      DEPENDS ur_adapter_level_zero_v2 "${MOM_SOURCE_REPO}/scripts/native-level-zero-adapter.js"
          "${MOM_SOURCE_REPO}/scripts/native-compiler-isolation.js" "${MOM_SOURCE_REPO}/scripts/native-audit.js"
          "${MOM_SOURCE_REPO}/scripts/build-source-inputs.js"
          "${MOM_SOURCE_REPO}/tests/native/dpcpp-static/level-zero-v2-factory.cpp"
      VERBATIM)
  add_custom_target(mom-ur-level-zero-v2-isolation DEPENDS "${l0_v2_object}")
  add_library(mom-ur-level-zero-v2-static INTERFACE)
  get_target_property(l0_v2_dependencies ur_adapter_level_zero_v2 LINK_LIBRARIES)
  target_link_libraries(mom-ur-level-zero-v2-static INTERFACE "${l0_v2_object}" ${l0_v2_dependencies})
  add_dependencies(mom-ur-level-zero-v2-static mom-ur-level-zero-v2-isolation)
elseif(MOM_DPCPP_LEVEL_ZERO_SOURCE)
  # Produce original COFF archives here. The Windows application build separately
  # isolates their factories; never run ELF partial-link/objcopy helpers on these inputs.
  add_library(mom-ur-level-zero-v2-static INTERFACE)
  target_link_libraries(mom-ur-level-zero-v2-static INTERFACE ur_adapter_level_zero_v2)
endif()
if(MOM_DPCPP_CUDA_SDK AND NOT WIN32)
  find_program(MOM_NODE node REQUIRED)
  set(cuda_output "${CMAKE_BINARY_DIR}/cuda-native")
  set(cuda_object "${cuda_output}/adapter.o")
  add_custom_command(OUTPUT "${cuda_object}"
      COMMAND ${CMAKE_COMMAND} -E env MOM_AOT_BUILD_ONLY=1 "${MOM_NODE}"
          "${MOM_SOURCE_REPO}/scripts/native-cuda-adapter.js" $<TARGET_FILE:ur_adapter_cuda>
          "${MOM_DPCPP_CUDA_SDK}" "${CMAKE_CXX_COMPILER}" "${MOM_DPCPP_SOURCE}/unified-runtime/include" "${cuda_output}"
      DEPENDS ur_adapter_cuda "${MOM_SOURCE_REPO}/scripts/native-cuda-adapter.js"
          "${MOM_SOURCE_REPO}/scripts/native-compiler-isolation.js" "${MOM_SOURCE_REPO}/runtime/system-driver.h"
          "${MOM_SOURCE_REPO}/scripts/native-audit.js"
          "${MOM_SOURCE_REPO}/scripts/build-source-inputs.js"
          "${MOM_SOURCE_REPO}/tests/native/dpcpp-static/cuda-factory.cpp"
          "${MOM_DPCPP_CUDA_SDK}/include/cuda.h" "${MOM_DPCPP_CUDA_SDK}/include/nvml.h"
      VERBATIM)
  add_custom_target(mom-ur-cuda-isolation DEPENDS "${cuda_object}")
  add_library(mom-ur-cuda-static INTERFACE)
  get_target_property(cuda_dependencies ur_adapter_cuda LINK_LIBRARIES)
  target_link_libraries(mom-ur-cuda-static INTERFACE "${cuda_object}" ${cuda_dependencies})
  add_dependencies(mom-ur-cuda-static mom-ur-cuda-isolation)
elseif(MOM_DPCPP_CUDA_SDK)
  add_library(mom-ur-cuda-static INTERFACE)
  target_link_libraries(mom-ur-cuda-static INTERFACE ur_adapter_cuda)
endif()
add_library(UnifiedRuntime-Headers INTERFACE)
target_include_directories(UnifiedRuntime-Headers INTERFACE "${MOM_DPCPP_SOURCE}/unified-runtime/include")
add_library(OpenCL-Headers INTERFACE)
if(MOM_DPCPP_OPENCL_HEADERS)
  target_include_directories(OpenCL-Headers INTERFACE "${MOM_DPCPP_OPENCL_HEADERS}")
else()
  target_include_directories(OpenCL-Headers INTERFACE "${MOM_DPCPP_SDK}/include")
endif()
add_library(UnifiedRuntimeLoader ALIAS ur_loader)
add_library(emhash INTERFACE)
target_include_directories(emhash INTERFACE "${MOM_DPCPP_EMHASH}")
add_library(emhash::emhash ALIAS emhash)
function(add_common_options)
endfunction()
if(WIN32)
  # clang-cl ignores -imsvc under -nostdinc; the cross toolchain supplies explicit SDK paths.
  include_directories("${MOM_DPCPP_SDK}/include")
else()
  include_directories(SYSTEM "${MOM_DPCPP_SDK}/include")
endif()
if(WIN32)
  # Only the original object/static targets below are built, not either upstream DLL variant.
  add_custom_target(unified-runtimed-build)
  add_library(ur_win_proxy_loader INTERFACE)
  function(add_stripped_pdb)
  endfunction()
endif()
add_subdirectory("${SYCL_SOURCE_DIR}/source" runtime)
# No second runtime source registry: archive the original upstream host object target. Force
# every member and disable GC so a tiny fixture cannot hide unresolved application dependencies.
add_library(mom-sycl-static STATIC $<TARGET_OBJECTS:sycl_object>)
if(WIN32)
  # This target contains only the SYCL host runtime, not mining/device kernels. Keep
  # standard CRT math/memory calls instead of compiler-private Intel helper dependencies.
  target_compile_options(sycl_object PRIVATE -fno-builtin)
  target_compile_options(sycl_object PRIVATE /FI${CMAKE_CURRENT_LIST_DIR}/static-windows.h)
  target_compile_definitions(sycl_object PRIVATE NOMINMAX)
  get_target_property(sycl_options sycl_object COMPILE_OPTIONS)
  list(REMOVE_ITEM sycl_options /MD)
  set_property(TARGET sycl_object PROPERTY COMPILE_OPTIONS "${sycl_options}")
  set_property(TARGET sycl_object PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
  add_custom_target(mom-static-dpcpp-libs DEPENDS mom-sycl-static ur_loader ur_common)
  if(MOM_DPCPP_OPENCL_SOURCE)
    # Link the actual adapter archive, not a separately recompiled binding TU: a stale SDK
    # with UR_STATIC_OPENCL_ICD missing must fail --bindings-only even without GPU hardware.
    # icx-cl treats a root-absolute /workspace source token as an option, so stage this TU
    # in the build tree before handing it to the Windows-compatible compiler driver.
    configure_file("${MOM_SOURCE_REPO}/tests/reference/native-opencl-binding.cpp"
      "${CMAKE_CURRENT_BINARY_DIR}/native-opencl-binding.cpp" COPYONLY)
    add_executable(native-opencl-binding-static "${CMAKE_CURRENT_BINARY_DIR}/native-opencl-binding.cpp")
    target_include_directories(native-opencl-binding-static PRIVATE "${MOM_DPCPP_OPENCL_HEADERS}")
    target_compile_definitions(native-opencl-binding-static PRIVATE MOM_NATIVE_OPENCL_LINKED)
    target_link_libraries(native-opencl-binding-static PRIVATE ur_adapter_opencl OpenCL)
    set_property(TARGET native-opencl-binding-static PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
    add_dependencies(mom-static-dpcpp-libs native-opencl-binding-static)
  endif()
  # Linux fixtures below use ELF interposition; Windows PE/runtime checks are separate.
  return()
endif()
add_executable(native-dpcpp-core "${MOM_SOURCE_REPO}/tests/reference/native-dpcpp-static.cpp"
    "${MOM_SOURCE_REPO}/runtime/driver-library.cpp")
if(MOM_DPCPP_CUDA_SDK)
  target_compile_definitions(native-dpcpp-core PRIVATE MOM_NATIVE_DPCPP_CUDA)
endif()
if(MOM_DPCPP_OPENCL_SOURCE)
  target_compile_definitions(native-dpcpp-core PRIVATE MOM_NATIVE_DPCPP_OPENCL)
  # Compile the original binding TU in both modes. An absent-device check alone cannot
  # distinguish a genuinely linked ICD from an adapter whose dynamic load was rejected.
  foreach(mode static dynamic)
    set(probe "native-opencl-binding-${mode}")
    add_executable(${probe} "${MOM_SOURCE_REPO}/tests/reference/native-opencl-binding.cpp"
        "${MOM_SOURCE_REPO}/runtime/driver-library.cpp"
        "${MOM_DPCPP_SOURCE}/unified-runtime/source/adapters/opencl/ocl_dynamic_lib.cpp")
    get_target_property(adapter_includes ur_adapter_opencl INCLUDE_DIRECTORIES)
    target_include_directories(${probe} PRIVATE ${adapter_includes})
    target_compile_definitions(${probe} PRIVATE UR_STATIC_ADAPTER_OPENCL)
    if(mode STREQUAL static)
      target_compile_definitions(${probe} PRIVATE UR_STATIC_OPENCL_ICD MOM_NATIVE_OPENCL_LINKED)
    endif()
    target_link_libraries(${probe} PRIVATE OpenCL unified-runtime::headers unified-runtime::common Threads::Threads dl)
    target_link_options(${probe} PRIVATE -Wl,--wrap=dlopen -Wl,--wrap=dlerror -Wl,--wrap=dlsym,--wrap=dlvsym -static-libstdc++ -static-libgcc)
    add_dependencies(native-dpcpp-core ${probe})
  endforeach()
  # A loader spy exercises actual Khronos ICD forwarding without loading any GPU driver.
  add_executable(native-opencl-driver "${MOM_SOURCE_REPO}/tests/native/driver-library.cpp"
      "${MOM_SOURCE_REPO}/runtime/driver-library.cpp")
  target_compile_definitions(native-opencl-driver PRIVATE MOM_TEST_KHRONOS_ICD)
  target_link_libraries(native-opencl-driver PRIVATE OpenCL Threads::Threads dl)
  target_link_options(native-opencl-driver PRIVATE -Wl,--wrap=dlopen -Wl,--wrap=dlerror -Wl,--wrap=dlsym,--wrap=dlvsym -static-libstdc++ -static-libgcc)
  add_dependencies(native-dpcpp-core native-opencl-driver)
endif()
if(MOM_DPCPP_LEVEL_ZERO_SOURCE)
  target_compile_definitions(native-dpcpp-core PRIVATE MOM_NATIVE_DPCPP_L0)
  add_executable(native-level-zero-driver "${MOM_SOURCE_REPO}/tests/reference/native-level-zero-static.cpp"
      "${MOM_SOURCE_REPO}/runtime/driver-library.cpp")
  target_link_libraries(native-level-zero-driver PRIVATE LevelZeroLoader dl pthread m)
  target_link_options(native-level-zero-driver PRIVATE -Wl,--wrap=dlopen -Wl,--wrap=dlerror -Wl,--wrap=dlsym,--wrap=dlvsym -static-libstdc++ -static-libgcc)
  add_executable(native-umf-static "${MOM_SOURCE_REPO}/tests/reference/native-umf-static.cpp"
      "${MOM_SOURCE_REPO}/runtime/driver-library.cpp")
  target_link_libraries(native-umf-static PRIVATE umf::umf LevelZeroLoader dl pthread m)
  target_include_directories(native-umf-static PRIVATE "${LEVEL_ZERO_INCLUDE_DIR}")
  target_link_options(native-umf-static PRIVATE -Wl,--wrap=dlopen -Wl,--wrap=dlerror -Wl,--wrap=dlsym,--wrap=dlvsym -Wl,--wrap=zeMemAllocHost
      -Wl,--wrap=zeMemGetAllocProperties -Wl,--wrap=zeMemFree -static-libstdc++ -static-libgcc)
  add_dependencies(native-dpcpp-core native-umf-static native-level-zero-driver)
endif()
target_link_libraries(native-dpcpp-core PRIVATE -Wl,--whole-archive mom-sycl-static
    -Wl,--no-whole-archive UnifiedRuntimeLoader dl pthread m)
target_link_options(native-dpcpp-core PRIVATE -Wl,--no-gc-sections -Wl,--wrap=dlopen -Wl,--wrap=dlerror -Wl,--wrap=dlsym,--wrap=dlvsym -static-libstdc++ -static-libgcc)
if(MOM_DPCPP_LEVEL_ZERO_SOURCE OR MOM_DPCPP_CUDA_SDK OR MOM_DPCPP_OPENCL_SOURCE)
  add_executable(native-static-adapter-selection
      "${MOM_SOURCE_REPO}/tests/reference/native-static-adapter-selection.cpp"
      "${MOM_SOURCE_REPO}/runtime/driver-library.cpp")
  # Link only the original loader/common archives: spies replace adapter factories, not
  # the parser/registry. Transitive real adapters would invalidate this GPU-free fixture.
  target_link_libraries(native-static-adapter-selection PRIVATE "$<TARGET_FILE:ur_loader>" unified-runtime::common dl pthread m)
  target_include_directories(native-static-adapter-selection PRIVATE
      "${MOM_DPCPP_SOURCE}/unified-runtime/source/loader"
      "${MOM_DPCPP_SOURCE}/unified-runtime/source/common")
  target_link_options(native-static-adapter-selection PRIVATE -Wl,--wrap=dlopen -Wl,--wrap=dlerror -Wl,--wrap=dlsym,--wrap=dlvsym -static-libstdc++ -static-libgcc)
  add_dependencies(native-static-adapter-selection ur_loader)
  add_dependencies(native-dpcpp-core native-static-adapter-selection)
endif()
