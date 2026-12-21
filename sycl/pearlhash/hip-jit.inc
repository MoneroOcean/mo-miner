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
  int k_unroll = 1, compiled_k = 0, compiled_rank = 0;
  // A band height in row groups; launch() slices by it and the kernel walks it (PEARLHASH_CACHE_ROWS).
  int cache_rows = 64;

  // Internal test knobs (not for mining) that let one session on a rented card sweep the launch shape without a
  // rebuild: MOM_PEARLHASH_LB_WAVES, MOM_PEARLHASH_K_UNROLL_OVERRIDE, MOM_PEARLHASH_CACHE_ROWS,
  // MOM_PEARLHASH_CACHE_COLUMNS, MOM_PEARLHASH_GFX11_BUFFER (0-2) and MOM_PEARLHASH_GFX11_PREFETCH (0-3).
  // Explicit buffer or prefetch tests keep the ordinary layout. Only automatic selection uses packed K16.
  static int test_override(const char* const name, const unsigned long low, const unsigned long high) {
    unsigned long value = 0;
    return mom_parse_env_ulong(name, value) && value >= low && value <= high ? static_cast<int>(value) : -1;
  }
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
    const auto unavailable = [&](const std::string& message) {
      if (reason) *reason = message;
      return false;
    };
    if (!mom_is_hip(q.get_device())) return unavailable("the selected SYCL device is not HIP");
    return mom::hip_int8_kernel_supported(q, reason);
  }

  // Admit complete proof rectangles; the WMMA kernel masks partial wave tiles at matrix edges.
  static bool supports_shape(const int m, const int n, const int k, const int rank) {
    constexpr int rows_per_wave = 16 * 12;
    constexpr int columns_per_wave = 16 * 4;
    const uint64_t waves = m > 0 && n > 0
                               ? static_cast<uint64_t>(m / rows_per_wave + (m % rows_per_wave != 0)) *
                                     static_cast<uint64_t>(n / columns_per_wave + (n % columns_per_wave != 0))
                               : 0;
    // A bounded row slice keeps local transcript offsets within uint32_t even for large profiles.
    // Complete rank groups beyond the first 16 fold into the same canonical rolling transcript.
    return m >= 128 && n >= 128 && k > 0 && rank > 0 && m % 64 == 0 && n % 64 == 0 && k % 32 == 0 && rank % 32 == 0 &&
           k % rank == 0 && k / rank >= 16 && k / rank <= 64 && waves > 0 &&
           waves <= std::numeric_limits<uint32_t>::max() / 2; // dot4 launches two units per wave group
  }

  // Best-effort release on the owning HIP device; reset handles so partial setup remains retryable.
  void release() noexcept {
    if (native_device >= 0) (void)hipSetDevice(native_device);
    if (done) (void)hipEventDestroy(done);
    if (started) (void)hipEventDestroy(started);
    if (module) (void)hipModuleUnload(module);
    done = nullptr;
    started = nullptr;
    native_stream = nullptr;
    native_device = -1;
    module = nullptr;
    kernel = nullptr;
    compiled_k = 0;
    compiled_rank = 0;
    enabled = false;
    packed_k16 = false;
    checked = false;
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
    if (!supports_shape(m, n, k, rank)) { return false; }
    if (checked && (compiled_k != k || compiled_rank != rank)) { return false; }
    if (!checked) {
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
          const std::string arch_option = "--offload-arch=" + arch;
          const std::string er_option = "-DPEARLHASH_ER=" + std::to_string(tile_er);
          const std::string ec_option = "-DPEARLHASH_EC=" + std::to_string(tile_ec);
          const std::string k_option = "-DPEARLHASH_K=" + std::to_string(k);
          const std::string rank_option = "-DPEARLHASH_RANK=" + std::to_string(rank);
          const int unroll_override = test_override("MOM_PEARLHASH_K_UNROLL_OVERRIDE", 1, 8);
          const int lb_waves = test_override("MOM_PEARLHASH_LB_WAVES", 0, 16);
          const int rows_override = test_override("MOM_PEARLHASH_CACHE_ROWS", 1, 1024);
          const int columns_override = test_override("MOM_PEARLHASH_CACHE_COLUMNS", 1, 256);
          if (unroll_override > 0) k_unroll = unroll_override;
          cache_rows = rows_override > 0 ? rows_override : std::max(16, std::min(64, 131072 / k));
          const std::string unroll_option = "-DPEARLHASH_K_UNROLL=" + std::to_string(k_unroll);
          const std::string rows_option = "-DPEARLHASH_CACHE_ROWS=" + std::to_string(cache_rows);
          const std::string columns_option =
              "-DPEARLHASH_CACHE_COLUMNS=" + std::to_string(columns_override > 0 ? columns_override : 8);
          const std::string lb_option = "-DPEARLHASH_LB_WAVES=" + std::to_string(lb_waves > 0 ? lb_waves : 0);
          // gfx11 WMMA: buffer-resource operand loads, and one unit per 13x4 group where the 1,536-entry VGPR file holds
          // its 250 VGPRs at 3 waves per SIMD (RX 7900 XT: +18 % over the split kernel, +11.5 % for buffer loads alone);
          // smaller gfx11 register files keep the split kernel with plain loads.
          const int buffer_override = variant == 3 ? test_override("MOM_PEARLHASH_GFX11_BUFFER", 0, 2) : -1;
          const int prefetch_override = variant == 3 ? test_override("MOM_PEARLHASH_GFX11_PREFETCH", 0, 3) : -1;
          const bool use_k16 = prefetch_override < 0 &&
                               mom::amd::pearlhash_packed_k16(arch, queue_properties.multiProcessorCount, k, rank);
          const int gfx11_buffer = variant != 3                                ? 0
                                   : buffer_override >= 0                      ? buffer_override
                                   : use_k16                                   ? 3
                                   : mom::amd::has_gfx11_large_vgpr_file(arch) ? 2
                                                                               : 0;
          const std::string buffer_option = "-DPEARLHASH_GFX11_BUFFER=" + std::to_string(gfx11_buffer);
          // The unit-per-group gfx11 kernel loads A tiles ahead of their WMMAs where that is measured to pay.
          const int gfx11_prefetch = gfx11_buffer == 3        ? 3
                                     : gfx11_buffer != 2       ? 0
                                     : prefetch_override >= 0 ? prefetch_override
                                                              : mom::amd::pearlhash_gfx11_prefetch(arch);
          const std::string prefetch_option = "-DPEARLHASH_GFX11_PREFETCH=" + std::to_string(gfx11_prefetch);
          // The dot4 body works per lane in 64-thread units, so it keeps the architecture's native wave size.
          const std::string variant_option =
              variant == 1 || variant == 2 ? "-DPEARLHASH_DOT4=" + std::to_string(variant) : "-mwavefrontsize64";
          // v_dot4_i32_i8 GPUs with 32-lane waves take the scalar-operand kernel, whose wave mapping needs that size.
          const bool scalar_a = variant == 1 && queue_properties.warpSize == 32;
          const std::string scalar_a_option = "-DPEARLHASH_SCALAR_A=" + std::to_string(scalar_a);
          const char* options[] = {"-O3",
                                   "--std=c++17",
                                   variant_option.c_str(),
                                   scalar_a_option.c_str(),
                                   arch_option.c_str(),
                                   er_option.c_str(),
                                   ec_option.c_str(),
                                   k_option.c_str(),
                                   rank_option.c_str(),
                                   unroll_option.c_str(),
                                   rows_option.c_str(),
                                   columns_option.c_str(),
                                   lb_option.c_str(),
                                   buffer_option.c_str(),
                                   prefetch_option.c_str()};
          // Only gfx11 WMMA takes the buffer option and only a prefetching kernel the last one; other kernels keep
          // their earlier option lists.
          const size_t option_count = std::size(options) - (variant != 3 ? 2 : gfx11_prefetch ? 0 : 1);
          std::ostringstream key_stream;
          key_stream << source << '\0' << arch;
          for (size_t i = 0; i < option_count; ++i) key_stream << '\0' << options[i];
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
          units_per_group = variant && gfx11_buffer < 2 ? 2 : 1;
          packed_k16 = gfx11_buffer == 3;
          group_columns = scalar_a ? 2 : 1;
          enabled = true;
          if (probe) mom::hip_int8_probe_store(queue_properties.gcnArchName, variant);
        } catch (const std::string& error) {
          if (handle_ensure_failure(error.c_str(), probe)) continue;
          return false;
        } catch (const std::exception& error) {
          if (handle_ensure_failure(error.what(), probe)) continue;
          return false;
        }
        if (enabled) break;
      }
      if (probe && !enabled)
        std::fprintf(stderr, "PearlHash HIP kernel: %s compiles no packed-dot variant, using portable dp4a\n",
                     queue_properties.gcnArchName);
    }
    return enabled;
  }

  // Enqueue the fused WMMA/transcript/hash kernel in native-stream order, then record completion.
  void launch(const Buffers& b, uint32_t seed, int m, int n, int k, int rank, bool debug) {
    activate();
    const unsigned threads = wmma_threads;
    void* B = b.Bp;
    void* key = b.cA;
    void* target = b.target;
    void* result = b.result;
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
        hip_check(hipModuleLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, native_stream, fused_args, nullptr),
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
  // Require HIP and gfx12 int8 WMMA before enabling the optional runtime-compiled route.
  static bool supports(sycl::queue&, std::string* const reason = nullptr) {
    if (reason) *reason = "HIP source-JIT support is not part of this worker";
    return false;
  }
  // Require complete WMMA wave tiles and the kernel's fixed K/rank noise profile.
  static bool supports_shape(int, int, int, int) { return false; }
  // Compile/cache the selected HIP WMMA specialization using the shared bounded transcript owner.
  bool ensure(sycl::queue&, const Buffers&, int, int, int, int) { return false; }
  void wait(double) {}
  // Best-effort release on the owning HIP device; reset handles so partial setup remains retryable.
  void release() noexcept {}
#endif
};
