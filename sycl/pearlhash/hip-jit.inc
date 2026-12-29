struct PearlHashHipSearch {
#if defined(MOM_SYCL_HAS_HIP)
  hipModule_t module = nullptr;
  hipFunction_t kernel = nullptr;
  hipEvent_t started = nullptr, done = nullptr;
  hipStream_t native_stream = nullptr;
  hipDevice_t native_device = -1;
  bool checked = false, enabled = false;
  unsigned stats_printed = 0;
  bool packed_k16 = false;
  // One wave's 13x4 WMMA tiles hold exactly the lane openings the host keys and proves.
  static constexpr int tile_er = static_cast<int>(kAmdLaneRows.length[1]);
  static constexpr int tile_ec = static_cast<int>(kAmdLaneCols.length[0]);
  int compiled_k = 0, compiled_rank = 0;
  // A band height in row groups; launch() slices by it and the kernel walks it (PEARLHASH_CACHE_ROWS).
  int cache_rows = 64;

  // Launch shape: blocks of wmma_threads, units_per_block launch units each, units_per_group units per row group and
  // group_columns column groups. gfx12 WMMA: one 64-lane unit per 13x4-tile group, four to a block. Split kernels: two
  // units per group (half the accumulators each). Scalar-operand dot4: one block of thirteen 32-lane waves per quarter
  // pair (two per row group) and pair of column groups.
  unsigned wmma_threads = 256, units_per_block = 4, units_per_group = 1, group_columns = 1;

  static void hip_check(hipError_t status, const char* operation) {
    if (status != hipSuccess) throw std::string(operation) + ": " + hipGetErrorString(status);
  }

  // Require HIP and gfx12 int8 WMMA or packed int8 dot products before enabling the optional runtime-compiled route.
  static bool supports(sycl::queue& q, std::string* const reason = nullptr) {
    if (mom_is_hip(q.get_device())) return mom::hip_int8_kernel_supported(q, reason);
    if (reason) *reason = "the selected SYCL device is not HIP";
    return false;
  }

  // Admit complete proof rectangles; the WMMA kernel masks partial wave tiles at matrix edges.
  static bool supports_shape(const int m, const int n, const int k, const int rank) {
    if (m < 128 || n < 128 || k <= 0 || rank <= 0 || m % 64 || n % 64 || k % 32 || rank % 32) return false;
    constexpr uint64_t rows_per_wave = 16 * 12;
    const uint64_t waves = ((m + rows_per_wave - 1) / rows_per_wave) * (n / 64);
    // A bounded row slice keeps local transcript offsets within uint32_t even for large profiles.
    // Complete rank groups beyond the first 16 fold into the same canonical rolling transcript.
    return k % rank == 0 && k / rank >= 16 && k / rank <= 64 && waves <= std::numeric_limits<uint32_t>::max() / 2;
  }

  // Best-effort release on the owning HIP device; reset handles so partial setup remains retryable.
  void release() noexcept {
    if (native_device >= 0) (void)hipSetDevice(native_device);
    if (done) (void)hipEventDestroy(done);
    if (started) (void)hipEventDestroy(started);
    if (module) (void)hipModuleUnload(module);
    done = started = nullptr;
    native_stream = nullptr;
    native_device = -1;
    module = nullptr;
    kernel = nullptr;
    compiled_k = compiled_rank = 0;
    enabled = packed_k16 = checked = false;
  }

  void activate() const { hip_check(hipSetDevice(native_device), "hipSetDevice(PearlHash)"); }

  // Release partial HIPRTC/module setup after a candidate compile or load failure.
  bool handle_ensure_failure(const char* const message, const bool probe) noexcept {
    release();
    checked = true;
    if (probe) return true;
    std::fprintf(stderr, "PearlHash HIP kernel unavailable, using portable dp4a: %s\n", message);
    return false;
  }

  // Compile/cache the selected HIP WMMA specialization using the shared matrix buffers.
  bool ensure(sycl::queue& q, const Buffers& b, int m, int n, int k, int rank) {
    // Allocation slices keep the shared 512-row granularity; launch() chooses cache-aligned
    // sub-slices and rounds wave blocks up, masking unused waves in the kernel.
    if (!b.Ap || !b.Bp) return false;
    if (!mom_is_hip(q.get_device())) return false;
    hipDevice_t queue_device = -1;
    hipStream_t queue_stream = nullptr;
    mom::hip_queue_identity(q, queue_device, queue_stream);
    if (native_device >= 0 && native_device != queue_device) return false;
    native_device = queue_device;
    native_stream = queue_stream;
    activate();
    hipDeviceProp_t queue_properties{};
    if (hipGetDeviceProperties(&queue_properties, native_device) != hipSuccess) return false;
    // gfx12 multiplies on WMMA (kind 0); packed dot product GPUs compute each lane's opening directly (same proofs).
    const int kind = mom::hip_int8_kernel(queue_properties.gcnArchName);
    if (kind == -1) return false;
    // This source-JIT path implements the fixed rolling transcript for ratios 16..64. Profiles
    // outside that bounded range use the shared SYCL path before choosing a matrix layout.
    if (!supports_shape(m, n, k, rank)) return false;
    if (checked) return compiled_k == k && compiled_rank == rank && enabled;
    // An unlisted architecture tries the packed-dot variants until HIPRTC accepts one, quietly; the cache keeps the
    // accepted kind (mom::hip_int8_kernel_candidates).
    const bool probe = kind == mom::hip_int8_kernel_probe;
    for (const int variant : mom::hip_int8_kernel_candidates(kind, queue_properties.gcnArchName)) {
      native_device = queue_device; // a failed attempt's release() cleared the device binding
      native_stream = queue_stream;
      try {
        activate();
        checked = true;
        std::string arch = queue_properties.gcnArchName;
        if (const size_t colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
        const std::string source(
#include "hip-kernel.inc"
        );
        cache_rows = std::clamp(131072 / k, 16, 64);
        // gfx11 WMMA: buffer-resource operand loads, and one unit per 13x4 group where the 1,536-entry VGPR file holds
        // its 250 VGPRs at 3 waves per SIMD (RX 7900 XT: +18 % over the split kernel, +11.5 % for buffer loads alone);
        // smaller gfx11 register files keep the split kernel with plain loads.
        const bool use_k16 = mom::amd::pearlhash_packed_k16(arch, queue_properties.multiProcessorCount, k, rank);
        const int gfx11_buffer = variant != 3 ? 0 : use_k16 ? 3 : mom::amd::has_gfx11_large_vgpr_file(arch) ? 2 : 0;
        // The unit-per-group gfx11 kernel loads A tiles ahead of their WMMAs where that is measured to pay.
        const int gfx11_prefetch = gfx11_buffer == 3   ? 3
                                   : gfx11_buffer != 2 ? 0
                                                       : mom::amd::pearlhash_gfx11_prefetch(arch);
        // Keep option order and the optional gfx11 suffix identical in the compiler and cache key.
        const bool scalar_a = variant == 1 && queue_properties.warpSize == 32;
        const char* loop_option = "-DPEARLHASH_K_UNROLL=1";
#if defined(__linux__)
        if (variant == 0 && tile_er == 13 && tile_ec == 4 && k == 2048 && rank == 128)
          loop_option = "-DPEARLHASH_GFX12_PIPELINE=1";
#endif
        const std::string flags[] = {
            "-O3", "--std=c++17",
            variant == 1 || variant == 2 ? "-DPEARLHASH_DOT4=" + std::to_string(variant) : "-mwavefrontsize64",
            "-DPEARLHASH_SCALAR_A=" + std::to_string(scalar_a), "--offload-arch=" + arch,
            "-DPEARLHASH_ER=" + std::to_string(tile_er), "-DPEARLHASH_EC=" + std::to_string(tile_ec),
            "-DPEARLHASH_K=" + std::to_string(k), "-DPEARLHASH_RANK=" + std::to_string(rank),
            loop_option, "-DPEARLHASH_CACHE_ROWS=" + std::to_string(cache_rows),
            "-DPEARLHASH_GFX11_BUFFER=" + std::to_string(gfx11_buffer),
            "-DPEARLHASH_GFX11_PREFETCH=" + std::to_string(gfx11_prefetch)};
        const size_t option_count = std::size(flags) - (variant != 3 ? 2 : gfx11_prefetch ? 0 : 1);
        const char* options[std::size(flags)];
        std::ostringstream key_stream;
        key_stream << source << '\0' << arch;
        for (size_t i = 0; i < option_count; ++i) {
          options[i] = flags[i].c_str();
          key_stream << '\0' << options[i];
        }
        key_stream << '\0' << "pearlhash-hip-cache-v1";
        std::ostringstream filename;
        filename << "pearlhash-" << arch << '-' << std::hex << std::setw(16) << std::setfill('0')
                 << mom::jit_cache::hash(key_stream.str()) << ".hsaco";
        const auto cache_path = mom::jit_cache::file(filename.str());
        if (!mom::jit_cache::load(
                cache_path, [&](const char* image) { return hipModuleLoadData(&module, image) == hipSuccess; })) {
          mom::HiprtcApi& rtc = mom::HiprtcApi::instance();
          if (!rtc.available()) throw rtc.error;
          const auto code = mom::compile_rtc_binary<mom::HiprtcApi, hiprtcProgram>(
              rtc, HIPRTC_SUCCESS, source.c_str(), "pearlhash-wmma.hip", 0, nullptr, nullptr,
              static_cast<int>(option_count), options, rtc.get_code_size, rtc.get_code, 64 * 1024 * 1024,
              "hiprtcCreateProgram", "hiprtcCompileProgram", "hiprtcGetCodeSize", "hiprtcGetCode", nullptr,
              [&](const char* const operation, const hiprtcResult status, const hiprtcProgram program) {
            if (!operation) throw std::string("PearlHash HIPRTC output size is outside its cache bound");
            throw mom::rtc_error(rtc, status, program, std::string(operation) + "(PearlHash)");
          });
          hip_check(hipModuleLoadData(&module, code.data()), "hipModuleLoadData(PearlHash)");
          mom::jit_cache::write(cache_path, code);
        }
        hip_check(hipModuleGetFunction(&kernel, module, "pearlhash_wmma_hash_fused"),
                  "hipModuleGetFunction(PearlHash fused)");
        hip_check(hipEventCreate(&started), "hipEventCreate(PearlHash start)");
        hip_check(hipEventCreate(&done), "hipEventCreate(PearlHash done)");
        compiled_k = k;
        compiled_rank = rank;
        wmma_threads = scalar_a ? tile_er * 32 : 256;
        units_per_block = scalar_a ? 1 : 4;
        units_per_group = variant && !gfx11_buffer ? 2 : 1;
        packed_k16 = gfx11_buffer == 3;
        group_columns = scalar_a ? 2 : 1;
        enabled = true;
        if (probe) mom::hip_int8_probe_store(queue_properties.gcnArchName, variant);
        return true;
      } catch (const std::string& error) {
        if (handle_ensure_failure(error.c_str(), probe)) continue;
        return false;
      } catch (const std::exception& error) {
        if (handle_ensure_failure(error.what(), probe)) continue;
        return false;
      }
    }
    if (probe)
      std::fprintf(stderr, "PearlHash HIP kernel: %s compiles no packed-dot variant, using portable dp4a\n",
                   queue_properties.gcnArchName);
    return false;
  }

  // Enqueue the fused WMMA/transcript/hash kernel in native-stream order, then record completion.
  void launch(const Buffers& b, uint32_t seed, int m, int n, int k, int rank, bool debug) {
    activate();
    void *B = b.Bp, *key = b.cA, *target = b.target, *result = b.result;
    int debug_int = debug ? 1 : 0;
    // Match wave_groups' bounded A band (the compiled PEARLHASH_CACHE_ROWS). The fused kernel uses LDS, so its launch
    // slices need not fit the unused global transcript; small jobs and tails remain masked.
    const int row_group = cache_rows * tile_er * 16;
    // Slices start at whole row groups so every lane opening keeps its canonical origin.
    const int group_rows = tile_er * 16;
    const int debug_rows = std::min(row_group, std::max(group_rows, (m / 2 / group_rows) * group_rows));
    const int chunk_rows = std::min(m, debug ? debug_rows : row_group);
    try {
      hip_check(hipEventRecord(started, native_stream), "hipEventRecord(PearlHash start)");
      for (int row_offset = 0; row_offset < m; row_offset += chunk_rows) {
        int rows = std::min(chunk_rows, m - row_offset);
        void* A = b.Ap + static_cast<size_t>(row_offset) * k;
        const uint64_t column_groups = n / (16 * tile_ec) + (n % (16 * tile_ec) != 0);
        const uint64_t units = static_cast<uint64_t>(rows / (16 * tile_er) + (rows % (16 * tile_er) != 0)) *
                               ((column_groups + group_columns - 1) / group_columns) * units_per_group;
        const unsigned blocks = static_cast<unsigned>((units + units_per_block - 1) / units_per_block);
        void* fused_args[] = {&A, &B, &key, &target, &result, &seed, &rows, &n, &row_offset, &debug_int};
        hip_check(
            hipModuleLaunchKernel(kernel, blocks, 1, 1, wmma_threads, 1, 1, 0, native_stream, fused_args, nullptr),
            "hipModuleLaunchKernel(PearlHash fused)");
      }
      hip_check(hipEventRecord(done, native_stream), "hipEventRecord(PearlHash)");
    } catch (...) {
      // SYCL cannot track these native submissions. Retire any earlier slice before its shared
      // buffers can be reused or freed, even if a later launch/completion record was rejected.
      (void)hipStreamSynchronize(native_stream);
      throw;
    }
  }

  // hipEventSynchronize can spin a complete CPU core for the many-second production GEMM. Querying
  // at a sub-millisecond cadence is effectively zero-cost for hashrate and keeps the miner idle while
  // the GPU works. The caller first sleeps through 90% of its learned attempt duration.
  void wait(double learned_us) {
    try {
      activate();
#if !defined(_WIN32)
      const auto poll = learned_us > 20000.0 ? std::chrono::microseconds(500) : std::chrono::microseconds(100);
#else
      (void)learned_us;
#endif
      for (;;) {
        const hipError_t status = hipEventQuery(done);
        if (status == hipSuccess) {
          if (mom_env_flag("MOM_PEARLHASH_STATS").value_or(false) && stats_printed++ < 4) {
            float search_ms = 0.0f;
            hip_check(hipEventElapsedTime(&search_ms, started, done), "hipEventElapsedTime(PearlHash search)");
            std::fprintf(stderr, "PEARLHASH_HIP_STATS search=%.3fms\n", search_ms);
          }
          return;
        }
        if (status != hipErrorNotReady) {
          // SYCL cannot retire work submitted directly to this HIP stream. The outer handler
          // drains this stream for activation, query, and elapsed-time failures alike.
          hip_check(status, "hipEventQuery(PearlHash)");
        }
#if defined(_WIN32)
        mom_sycl_poll_pause();
#else
        std::this_thread::sleep_for(poll);
#endif
      }
    } catch (...) {
      // SYCL cannot retire native work; preserve the original error while draining this stream.
      (void)hipStreamSynchronize(native_stream);
      throw;
    }
  }

  ~PearlHashHipSearch() { release(); }
#else
  static bool supports(sycl::queue&, std::string* const reason = nullptr) {
    if (reason) *reason = "HIP source-JIT support is not part of this worker";
    return false;
  }
  static bool supports_shape(int, int, int, int) { return false; }
  bool ensure(sycl::queue&, const Buffers&, int, int, int, int) { return false; }
  void wait(double) {}
  void release() noexcept {}
#endif
};
