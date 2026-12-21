namespace {

// The persistent search kernel (amd-walk.hip.inc) as a raw string literal.
static const char octopus_amd_walk_source[] =
#include "amd-walk.hip.inc"
    ;

struct OctopusAmdWmma {
  hipModule_t module = nullptr, walk_module = nullptr;
  hipFunction_t kernel = nullptr, walk = nullptr;
  hipDevice_t device = -1;
  std::string arch;
  unsigned rows = 0, units = 0;
  uint32_t walk_pages = 0;
  bool checked = false, walk_wmma = false, walk_gfx11 = false, walk_toom = false, walk_split = false;
  int walk_dot4 = 0; // packed-dot variant (1 or 2) of the persistent walk's GEMM on GPUs without WMMA
  static constexpr unsigned WalkThreads = 512, WalkRows = 16;

  // Load a compiled code object and resolve `name`, unloading the module if symbol lookup fails.
  static bool load_module(const hipDevice_t target_device, hipModule_t& target_module, hipFunction_t& target_kernel,
                          const void* const image, const char* const name) {
    if (hipSetDevice(target_device) != hipSuccess) return false;
    if (target_module) (void)hipModuleUnload(target_module);
    target_module = nullptr;
    target_kernel = nullptr;
    if (!image || hipModuleLoadData(&target_module, image) != hipSuccess) {
      target_module = nullptr;
      return false;
    }
    if (hipModuleGetFunction(&target_kernel, target_module, name) != hipSuccess) {
      (void)hipModuleUnload(target_module);
      target_module = nullptr;
      target_kernel = nullptr;
      return false;
    }
    return true;
  }

  // Compile/cache the gfx12 WMMA or the packed int8 dot specialization for the requested row count.
  bool ensure(sycl::queue& queue, const unsigned requested_rows) {
    if (!requested_rows || requested_rows % 64 || !mom_is_hip(queue.get_device())) return false;
    if (checked) return kernel != nullptr && rows == requested_rows;
    mom::hip_queue_device(queue, device);
    checked = true;
    rows = requested_rows;
    if (hipSetDevice(device) != hipSuccess) return false;
    hipDeviceProp_t properties{};
    mom::HiprtcApi& rtc = mom::HiprtcApi::instance();
    if (hipGetDeviceProperties(&properties, device) != hipSuccess || !rtc.available()) return false;
    const int kind = octopus_hip_kernel(properties);
    if (kind == -1) return false;
    walk_wmma = kind == 0; // the persistent walk takes gfx12 WMMA, gfx11 WMMA or packed dot products (walk_dot4)
    // gfx11 needs the 1,536-entry VGPR file for the walk's 192 VGPRs at 8 waves per SIMD (Navi 31/32, Strix Halo);
    // the other gfx11 parts would compile it to 128 VGPRs and spill, and keep the three-kernel pipeline.
    const std::string_view base = mom::amd::base_architecture(properties.gcnArchName);
    walk_gfx11 = kind == 3 && mom::amd::has_gfx11_large_vgpr_file(base);
    walk_toom = walk_gfx11 && (base == "gfx1100" || base == "gfx1101");
    arch = properties.gcnArchName;
    // multiProcessorCount counts WGPs on gfx11/gfx12 (two compute units each); the walk runs one workgroup per
    // compute unit. Both fit a WGP at once (2 x 48 KiB LDS, gfx11 2 x 64 KiB; 8 waves per SIMD at 192 VGPRs) although
    // the HIP occupancy query reports one: RX 9060 XT walk alone 36.13 MH/s with 16 workgroups, 37.85 with 32 and
    // 37.81 with 64.
    units = 2 * static_cast<unsigned>(std::max(properties.multiProcessorCount, 1));
    // WMMA lanes read aligned eight-byte operands in tile order (octopus_wmma_tile_index): one wave load is one
    // contiguous 256-byte block, lane l at byte 8 * l. Without WMMA (OCTOPUS_DOT4: 1 v_dot4_i32_i8, 2 v_dot4_i32_iu8)
    // each lane computes the same outputs with packed dot products.
    const char* const body = R"(
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
#if OCTOPUS_DOT4
__device__ __forceinline__ int octopus_dot4(int a, int b, int c) {
#if OCTOPUS_DOT4 == 1
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
}
#endif
// The host launches 256 threads; the dot4 and gfx11 lanes need the register budget that allows.
#if OCTOPUS_DOT4 || OCTOPUS_GFX11
#define OCTOPUS_BOUNDS __launch_bounds__(256)
#else
#define OCTOPUS_BOUNDS
#endif
extern "C" __global__ OCTOPUS_BOUNDS void octopus_wmma(const signed char* A, const signed char* B, int* C) {
  constexpr int M = OCTOPUS_M, N = 1024, K = 1024, P = 6, ER = 2, EC = 2;
  constexpr long long base = 128, base2 = base * base, base3 = base2 * base;
  constexpr long long weights[P] = {
      1 - base - base2, -base + base2 - base3,
      -base2 - base3 + base2 * base2, base, base2, base3};
  const unsigned lane = threadIdx.x & 31;
  const unsigned wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const unsigned tiles = (M / (16 * ER)) * (N / (16 * EC));
  if (wave >= tiles) {
    return;
  }
  const unsigned br = wave / (N / (16 * EC));
  const unsigned bc = wave % (N / (16 * EC));
  const unsigned row = br * 16 * ER;
  const unsigned col = bc * 16 * EC;
  const unsigned rc = lane & 15;
  // Normalize the six digit products here so finish reads one matrix instead of six.
  long long totals[ER][EC][8] = {};
  #pragma unroll 1
  for (int product = 0; product < P; ++product) {
    const int* aw = (const int*)(A + (unsigned long long)product * M * K);
    const int* bw = (const int*)(B + (unsigned long long)product * N * K);
    v8i acc[ER][EC] = {};
    for (int k = 0; k < K; k += 16) {
#if OCTOPUS_DOT4
      // The outputs a gfx12 WMMA lane holds: rows 8 * (lane / 16) + e and column lane % 16 of each tile. A row's 16 K
      // bytes are its eight-byte piece in the block's first half and the one 128 bytes later.
      v2i b[EC][2];
      #pragma unroll
      for (int j = 0; j < EC; ++j) {
        const unsigned long long w = ((unsigned long long)(col / 16 + j) * (K / 16) + k / 16) * 64 + rc * 2;
        b[j][0] = *reinterpret_cast<const v2i*>(bw + w);
        b[j][1] = *reinterpret_cast<const v2i*>(bw + w + 32);
      }
      #pragma unroll
      for (int i = 0; i < ER; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          const unsigned long long w =
              ((unsigned long long)(row / 16 + i) * (K / 16) + k / 16) * 64 + (8 * (lane >> 4) + e) * 2;
          const v2i a0 = *reinterpret_cast<const v2i*>(aw + w), a1 = *reinterpret_cast<const v2i*>(aw + w + 32);
          #pragma unroll
          for (int j = 0; j < EC; ++j)
            acc[i][j][e] = octopus_dot4(a1.y, b[j][1].y, octopus_dot4(a1.x, b[j][1].x,
                           octopus_dot4(a0.y, b[j][0].y, octopus_dot4(a0.x, b[j][0].x, acc[i][j][e]))));
        }
      }
#elif OCTOPUS_GFX11
      v4i a[ER], b[EC];
      #pragma unroll
      for (int i = 0; i < ER; ++i) {
        const unsigned long long w = ((unsigned long long)(row / 16 + i) * (K / 16) + k / 16) * 64 + rc * 2;
        const v2i low = *reinterpret_cast<const v2i*>(aw + w), high = *reinterpret_cast<const v2i*>(aw + w + 32);
        a[i] = v4i{low.x, low.y, high.x, high.y};
      }
      #pragma unroll
      for (int j = 0; j < EC; ++j) {
        const unsigned long long w = ((unsigned long long)(col / 16 + j) * (K / 16) + k / 16) * 64 + rc * 2;
        const v2i low = *reinterpret_cast<const v2i*>(bw + w), high = *reinterpret_cast<const v2i*>(bw + w + 32);
        b[j] = v4i{low.x, low.y, high.x, high.y};
      }
      #pragma unroll
      for (int i = 0; i < ER; ++i) {
        #pragma unroll
        for (int j = 0; j < EC; ++j)
          acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[i], true, b[j], acc[i][j], false);
      }
#else
      v2i a[ER], b[EC];
      #pragma unroll
      for (int i = 0; i < ER; ++i) {
        const unsigned long long w = ((unsigned long long)(row / 16 + i) * (K / 16) + k / 16) * 64 + lane * 2;
        a[i] = *reinterpret_cast<const v2i*>(aw + w);
      }
      #pragma unroll
      for (int j = 0; j < EC; ++j) {
        const unsigned long long w = ((unsigned long long)(col / 16 + j) * (K / 16) + k / 16) * 64 + lane * 2;
        b[j] = *reinterpret_cast<const v2i*>(bw + w);
      }
      #pragma unroll
      for (int i = 0; i < ER; ++i) {
        #pragma unroll
        for (int j = 0; j < EC; ++j) {
          acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
              true, a[i], true, b[j], acc[i][j], false);
        }
      }
#endif
    }
    #pragma unroll
    for (int i = 0; i < ER; ++i) {
      #pragma unroll
      for (int j = 0; j < EC; ++j) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          totals[i][j][e] += (long long)acc[i][j][e] * weights[product];
        }
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < ER; ++i) {
    #pragma unroll
    for (int j = 0; j < EC; ++j) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
#if OCTOPUS_GFX11
        const unsigned long long index = (row + i * 16 + 2 * e + (lane >> 4)) * N + col + j * 16 + rc;
#else
        const unsigned long long index =
            (row + i * 16 + 8 * (lane >> 4) + e) * N + col + j * 16 + rc;
#endif
        long long value = totals[i][j][e] % 1032193LL;
        if (value < 0) {
          value += 1032193LL;
        }
        C[index] = (int)value;
      }
    }
  }
})";
    // An unlisted architecture tries the packed-dot variants until HIPRTC accepts one (mom::hip_int8_kernel_candidates).
    const std::vector<int> candidates = mom::hip_int8_kernel_candidates(kind, properties.gcnArchName);
    for (size_t attempt = 0; attempt < candidates.size(); ++attempt) {
      // gfx11 WMMA (kind 3) wants a vector's 16 K bytes in one lane, the same in both half-waves: its lanes join the
      // two eight-byte halves 128 bytes apart and get rows 2e + half back instead of 8 * half + e.
      const int variant = candidates[attempt];
      const std::string source = "#define OCTOPUS_M " + std::to_string(rows) + "\n#define OCTOPUS_DOT4 " +
                                 std::to_string(variant == 3 ? 0 : variant) + "\n#define OCTOPUS_GFX11 " +
                                 std::to_string(variant == 3) + body;
      const auto code = mom::compileHipKernel(rtc, source.c_str(), "octopus-wmma.hip", properties.gcnArchName,
                                              "Octopus", kind != mom::hip_int8_kernel_probe);
      if (code.empty()) continue;
      if (kind == mom::hip_int8_kernel_probe) mom::hip_int8_probe_store(properties.gcnArchName, candidates[attempt]);
      if (variant == 1 || variant == 2) {
        walk_dot4 = variant;
        // MOM_OCTOPUS_DOT4_TOOM=0 or 1 overrides the per-architecture default of five Toom-3 planes for this walk.
        const char* const forced = std::getenv("MOM_OCTOPUS_DOT4_TOOM");
        walk_toom = forced && *forced ? *forced != '0' : mom::amd::prefers_octopus_dot4_toom(properties.gcnArchName);
        // The producer/walker split needs 512-thread groups, 64 KiB of LDS and wave32 (MOM_OCTOPUS_SPLIT=0 or 1 overrides).
        // Default off on Windows until measured there: the Windows HIP SDK compiler holds register budgets differently,
        // and the split kernel sits at 123 of 128 VGPRs on Linux.
#if defined(_WIN32)
        constexpr bool split_platform = false;
#else
        constexpr bool split_platform = true;
#endif
        walk_split = walk_toom && static_cast<unsigned>(properties.maxThreadsPerBlock) >= WalkThreads &&
                     properties.sharedMemPerBlock >= 65536 && properties.warpSize == 32 &&
                     mom_env_flag("MOM_OCTOPUS_SPLIT")
                         .value_or(split_platform && mom::amd::prefers_octopus_split(properties.gcnArchName));
      }
      return load_module(device, module, kernel, code.data(), "octopus_wmma");
    }
    return false;
  }

  // Launch the compiled WMMA tile with the supplied stream and exact matrix strides.
  bool launch(const int8_t* a, const int8_t* b, int32_t* c, hipStream_t stream) {
    if (hipSetDevice(device) != hipSuccess) return false;
    void* aa = const_cast<int8_t*>(a);
    void* bb = const_cast<int8_t*>(b);
    void* cc = c;
    void* args[] = {&aa, &bb, &cc};
    constexpr unsigned threads = 256;
    const unsigned waves = (rows / 32) * (1024 / 32);
    const unsigned blocks = (waves * 32 + threads - 1) / threads;
    return hipModuleLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr) == hipSuccess;
  }

  // Compile/cache the persistent walk + GEMM kernel for one DAG page count (a job constant the compiler folds into
  // the page modulus). A page count the runtime compiler rejected stays rejected: the three-kernel pipeline runs.
  bool ensure_walk(const uint32_t pages) {
    if (!kernel || !(walk_wmma || walk_gfx11 || walk_dot4)) return false;
    if (walk_pages == pages) return walk != nullptr;
    if (hipSetDevice(device) != hipSuccess) return false;
    if (walk_module) (void)hipModuleUnload(walk_module);
    walk_module = nullptr;
    walk = nullptr;
    walk_pages = pages;
    // The split walk falls back to the single-role walk (same planes) when HIPRTC rejects it.
    for (;; walk_split = false) {
      const std::string source = "#define OCTOPUS_PAGES " + std::to_string(pages) + "u\n#define OCTOPUS_MAX_HITS " +
                                 std::to_string(GPU_MAX_HITS) + "\n" +
                                 (walk_wmma    ? ""
                                  : walk_gfx11 ? "#define OCTOPUS_GFX11 1\n"
                                               : "#define OCTOPUS_DOT4 " + std::to_string(walk_dot4) + "\n") +
                                 (walk_toom ? "#define OCTOPUS_TOOM 1\n" : "") +
                                 (walk_split ? "#define OCTOPUS_SPLIT 1\n" : "") + octopus_amd_walk_source;
      const auto code = mom::compileHipKernel(mom::HiprtcApi::instance(), source.c_str(), "octopus-walk.hip",
                                              arch.c_str(), "Octopus walk");
      if (!code.empty()) return load_module(device, walk_module, walk, code.data(), "octopus_walk");
      if (!walk_split) return false;
    }
  }

  // Each workgroup walks its batches of 512 nonces while it evaluates the next batch's polynomials; `c` holds two
  // WalkRows x 1024 product buffers per workgroup.
  bool launch_walk(const uint8_t* header, const uint32_t* dag, const int8_t* b, int32_t* c, uint64_t start,
                   uint32_t count, const uint8_t* target, void* hits, uint32_t is_test, hipStream_t stream) {
    if (hipSetDevice(device) != hipSuccess) return false;
    // The packed-dot walk also reads its A planes from `c` (a tenth argument); the gfx12 kernel ignores it.
    void* args[] = {&header, &dag, &b, &c, &start, &count, &target, &hits, &is_test, &c};
    return hipModuleLaunchKernel(walk, units, 1, 1, WalkThreads, 1, 1, 0, stream, args, nullptr) == hipSuccess;
  }

  // int32 words of one workgroup's buffer: two product buffers, plus the six A planes of the packed-dot walk.
  unsigned walk_words() const {
    if (!(walk_wmma || walk_gfx11 || walk_dot4)) return 0u;
    return 2 * WalkRows * 1024 + (walk_wmma || walk_gfx11 ? 0 : 6 * WalkRows * 1024 / 4);
  }

  ~OctopusAmdWmma() {
    if (device >= 0) (void)hipSetDevice(device);
    if (module) (void)hipModuleUnload(module);
    if (walk_module) (void)hipModuleUnload(walk_module);
  }
};

// Launch the HIP-compiled WMMA polynomial kernel with the caller's stream ordering.
static sycl::event octopus_amd_gemm(sycl::queue& queue, OctopusAmdWmma& wmma, const int8_t* a, const int8_t* b,
                                    int32_t* c, bool& logged) {
  // Diagnostic: confirm once that the WMMA route is active.
  if (!logged && mom_env_flag("MOM_OCTOPUS_AMD_WMMA_LOG").value_or(false)) {
    std::fprintf(stderr, "Octopus HIP matrix kernel active\n");
    logged = true;
  }
  return queue.AdaptiveCpp_enqueue_custom_operation([&wmma, a, b, c](sycl::interop_handle& handle) {
    if (!wmma.launch(a, b, c, handle.get_native_queue<sycl::backend::hip>()))
      throw std::string("Octopus HIP matrix kernel launch failed");
  });
}

// Launch the persistent walk + GEMM kernel over the whole nonce range in the caller's stream order.
static sycl::event octopus_amd_walk(sycl::queue& queue, OctopusAmdWmma& wmma, const uint8_t* header,
                                    const uint32_t* dag, const int8_t* b, int32_t* c, uint64_t start, uint32_t count,
                                    const uint8_t* target, void* hits, bool is_test, bool& logged) {
  // Diagnostic: confirm once that the persistent route is active.
  if (!logged && mom_env_flag("MOM_OCTOPUS_AMD_WMMA_LOG").value_or(false)) {
    std::fprintf(stderr, "Octopus persistent walk active (%s): %u workgroups\n",
                 wmma.walk_wmma    ? "WMMA"
                 : wmma.walk_gfx11 ? "gfx11 WMMA"
                 : wmma.walk_split ? "dot4 split"
                                   : "dot4",
                 wmma.units);
    logged = true;
  }
  return queue.AdaptiveCpp_enqueue_custom_operation(
      [&wmma, header, dag, b, c, start, count, target, hits, is_test](sycl::interop_handle& handle) {
    if (!wmma.launch_walk(header, dag, b, c, start, count, target, hits, is_test ? 1u : 0u,
                          handle.get_native_queue<sycl::backend::hip>()))
      throw std::string("Octopus walk launch failed");
  });
}

} // namespace
