namespace {

struct WalaHashAmdWmma {
  hipModule_t module = nullptr;
  hipFunction_t kernel = nullptr;
  hipDevice_t device = -1;
  bool checked = false;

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

  // Compile/cache the optional gfx11 or gfx12 WMMA mix kernel in the owning SYCL context.
  bool ensure(sycl::queue& queue) {
    if (!mom_is_hip(queue.get_device())) return false;
    if (checked) return kernel != nullptr;
    mom::hip_queue_device(queue, device);
    checked = true;
    if (hipSetDevice(device) != hipSuccess) return false;
    hipDeviceProp_t properties{};
    mom::HiprtcApi& rtc = mom::HiprtcApi::instance();
    if (hipGetDeviceProperties(&properties, device) != hipSuccess || !rtc.available()) return false;
    const bool gfx11 = mom::amd::has_gfx11_int8_wmma(properties.gcnArchName);
    if (!gfx11 && !mom::amd::has_gfx12_int8_wmma(properties.gcnArchName)) return false;
    const std::string source = std::string("#define WALAHASH_GFX11 ") + (gfx11 ? "1" : "0") + R"(
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
__device__ __forceinline__ unsigned expand_nibbles(unsigned x) {
  return ((x >> 4) & 15) | ((x & 15) << 8) | ((x & 0xf000) << 4) |
         ((x & 0x0f00) << 16);
}
// The host launches 256 threads; gfx11 lanes need the register budget that allows (Navi 33 otherwise spills).
#if WALAHASH_GFX11
#define WALAHASH_BOUNDS __launch_bounds__(256)
#else
#define WALAHASH_BOUNDS
#endif
extern "C" __global__ WALAHASH_BOUNDS void walahash_wmma(
    const signed char* A, const unsigned char* hashes, unsigned char* mixed, unsigned N) {
  constexpr unsigned K = 64, ER = 4, EC = 4;
  const unsigned lane = threadIdx.x & 31;
  const unsigned wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const unsigned tiles = N / 64;
  if (wave >= tiles) {
    return;
  }
  const unsigned col = wave * 64;
  const unsigned rc = lane & 15;
  const unsigned kh = (lane & 16) ? 8 : 0;
  const int* aw = (const int*)A;
  const unsigned* hw = (const unsigned*)hashes;
  unsigned* mw = (unsigned*)mixed;
  v8i acc[ER][EC] = {};
  for (unsigned k = 0; k < K; k += 16) {
#if WALAHASH_GFX11
    // gfx11 WMMA takes a row's 16 K bytes in each half-wave and returns row 2e + half. Lane rc feeds matrix row
    // 8 * (rc % 2) + rc / 2, so the products arrive in the gfx12 order (row 8 * half + e) the packing below expects.
    v4i a[ER], b[EC];
    #pragma unroll
    for (unsigned i = 0; i < ER; ++i) {
      const unsigned long long w = ((unsigned long long)(i * 16 + 8 * (rc & 1) + (rc >> 1)) * K + k) / 4;
      a[i] = {aw[w], aw[w + 1], aw[w + 2], aw[w + 3]};
    }
    #pragma unroll
    for (unsigned j = 0; j < EC; ++j) {
      const unsigned long long x = (unsigned long long)(col + j * 16 + rc) * 8 + k / 8;
      b[j] = {(int)expand_nibbles(hw[x]), (int)expand_nibbles(hw[x] >> 16), (int)expand_nibbles(hw[x + 1]),
              (int)expand_nibbles(hw[x + 1] >> 16)};
    }
    #pragma unroll
    for (unsigned i = 0; i < ER; ++i) {
      #pragma unroll
      for (unsigned j = 0; j < EC; ++j)
        acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[i], true, b[j], acc[i][j], false);
    }
#else
    v2i a[ER], b[EC];
    #pragma unroll
    for (unsigned i = 0; i < ER; ++i) {
      const unsigned long long w =
          ((unsigned long long)(i * 16 + rc) * K + k + kh) / 4;
      a[i] = {aw[w], aw[w + 1]};
    }
    #pragma unroll
    for (unsigned j = 0; j < EC; ++j) {
      const unsigned x = hw[(unsigned long long)(col + j * 16 + rc) * 8 + (k + kh) / 8];
      b[j] = {(int)expand_nibbles(x), (int)expand_nibbles(x >> 16)};
    }
    #pragma unroll
    for (unsigned i = 0; i < ER; ++i) {
      #pragma unroll
      for (unsigned j = 0; j < EC; ++j) {
        acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            true, a[i], true, b[j], acc[i][j], false);
      }
    }
#endif
  }
  #pragma unroll
  for (unsigned i = 0; i < ER; ++i) {
    #pragma unroll
    for (unsigned j = 0; j < EC; ++j) {
      const unsigned sample = col + j * 16 + rc;
      const unsigned row = i * 16 + 8 * (lane >> 4);
      // Each half-wave row starts on a word boundary; combine its four output bytes.
      unsigned packed = 0;
      #pragma unroll
      for (unsigned e = 0; e < 8; e += 2) {
        const int a = acc[i][j][e];
        const int b = acc[i][j][e + 1];
        const unsigned char na = (a & 15) ^ ((a >> 4) & 15) ^ ((a >> 8) & 15);
        const unsigned char nb = (b & 15) ^ ((b >> 4) & 15) ^ ((b >> 8) & 15);
        packed |= (unsigned)(na << 4 | nb) << (4 * e);
      }
      const unsigned long long word = (unsigned long long)sample * 8 + row / 8;
      mw[word] = hw[word] ^ packed;
    }
  }
})";
    const auto code =
        mom::compileHipKernel(rtc, source.c_str(), "walahash-wmma.hip", properties.gcnArchName, "WalaHash");
    return !code.empty() && load_module(device, module, kernel, code.data(), "walahash_wmma");
  }

  // Launch the matrix mix on the supplied native stream with the padded nonce layout.
  bool launch(const int8_t* a, const uint8_t* hashes, uint8_t* mixed, const unsigned count, hipStream_t stream) {
    if (hipSetDevice(device) != hipSuccess) return false;
    void* aa = const_cast<int8_t*>(a);
    void* hh = const_cast<uint8_t*>(hashes);
    void* mm = mixed;
    unsigned n = count;
    void* args[] = {&aa, &hh, &mm, &n};
    constexpr unsigned threads = 256;
    const unsigned waves = count / 64, blocks = (waves * 32 + threads - 1) / threads;
    return hipModuleLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr) == hipSuccess;
  }

  ~WalaHashAmdWmma() {
    if (device >= 0) (void)hipSetDevice(device);
    if (module) (void)hipModuleUnload(module);
  }
};

// Launch the runtime-compiled HIP WMMA mix on the caller's stream.
static sycl::event walahash_amd_mix(sycl::queue& queue, WalaHashAmdWmma& wmma, const int8_t* matrix,
                                    const uint8_t* hashes, uint8_t* mixed, const unsigned count) {
  return queue.AdaptiveCpp_enqueue_custom_operation(
      [&wmma, matrix, hashes, mixed, count](sycl::interop_handle& handle) {
    if (!wmma.launch(matrix, hashes, mixed, count, handle.get_native_queue<sycl::backend::hip>()))
      throw std::string("WalaHash WMMA launch failed");
  });
}

} // namespace
