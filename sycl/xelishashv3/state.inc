// Per-device scratch/LUT ownership; callers serialize resizing and search through State::mutex.
class State {
public:
  sycl::device device;
  sycl::queue queue;
  UsmPtr<uint8_t> input, target;
  UsmPtr<uint64_t> scratch;
  UsmPtr<double> lut;
  UsmPtr<PowHits<>> result;
  unsigned capacity = 0;
  std::mutex mutex;
  const bool profile;
  unsigned profile_reports = 0;
  bool stage3_runs = false;
  uint64_t stage3_runs_l2 = 0; // CUDA: the L2 bytes; batches whose stage-3 step overflows them take the runs (search.inc)
  unsigned stage3_wave = 0; // Chains per stage-3 ESIMD launch with the delayed walk; 0: one straight-walk launch.
  // Allocate fixed work/LUT state on an in-order queue.
  explicit State(const std::string& dev)
      : device(get_dev(dev)), queue(device, sycl::async_handler([](sycl::exception_list errors) {
                                      for (const std::exception_ptr& error : errors) std::rethrow_exception(error);
                                    }),
                                    sycl::property_list{sycl::property::queue::in_order{}}),
        // Diagnostic: report per-stage search timings.
        profile(mom_env_flag("MOM_XELISHASHV3_PROFILE").value_or(false)) {
    if (!xelishashv3_supported(device)) throw std::string("xelishashv3 requires SYCL device USM");
    const char* const failure = "Can't allocate xelishashv3 buffers";
    input = mom_usm_alloc<uint8_t>(queue, 112, false, failure);
    target = mom_usm_alloc<uint8_t>(queue, 32, false, failure);
    result = mom_usm_alloc<PowHits<>>(queue, 1, false, failure);
    bool reciprocal_table = device.has(sycl::aspect::fp64);
#ifdef MOM_SYCL_HAS_CUDA
    const int sm = mom::nvidia::compute_capability(device);
    // SM 12.0 runs FP64 at 1/64 rate, so the reciprocal-table division (about 150 FP64 instructions per operation
    // path) is slower than the integer quotient estimates there: RTX 5060 Ti 6.47 -> 6.50 KH/s.
    reciprocal_table = reciprocal_table && sm != 120;
    // Stage 3's 128-byte runs pay at SM 12.0's batch of 64 scratchpads per SM (intensity.inc) but cost about 1 % at
    // the 12,032-scratchpad batch other NVIDIA devices keep (RTX 5060 Ti at 12032: 6.51 -> 6.44 KH/s).
    stage3_runs = sm == 120;
    if (mom_is_cuda(device)) stage3_runs_l2 = device.get_info<sycl::info::device::global_mem_cache_size>();
#elif defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // The AdaptiveCpp CUDA worker takes the runs on SM 6.1 where its batch overflows the L2 (search.inc): GTX 1080 Ti
    // at 8,448 scratchpads against 2.75 MiB, stage 3 2,340 -> 2,181 ms per batch, 3.50 -> 3.75 KH/s in both halves of
    // a same-session A/B. SM 7.0 and 7.5 are unmeasured.
    if (mom::nvidia::compute_capability(device) == 61)
      stage3_runs_l2 = device.get_info<sycl::info::device::global_mem_cache_size>();
#endif
#if defined(__linux__) && defined(MOM_XELISHASHV3_ESIMD)
    // Linux Battlemage only: the gain needs compression off (compiler-policy.js), and Windows ordering and rate are
    // unmeasured. Its stage-3 random reads are served fastest with about 3.2 chains per vector engine in flight, not
    // the 8 resident threads; search.inc splits the batch into equal launches near this size. B580 (160 engines),
    // KH/s at 9,216 hashes: one launch 2.94; delayed walk in launches of 512 3.13, 576 3.12, 640 3.07 (a partial last
    // launch costs about 1.5 %); at 8,960: 320 2.66 (-15 %), 448 3.12, 560 3.13, 640 3.11, 896 3.05, 1,280 3.00, and
    // the straight walk in 640s 3.06.
    constexpr unsigned stage3_chains_per_engine_fifths = 16;
    if (mom_is_bmg(device))
      stage3_wave = device.get_info<sycl::info::device::max_compute_units>() * stage3_chains_per_engine_fifths / 5;
#endif
    if (reciprocal_table) {
      lut = mom_usm_alloc<double>(queue, 512, false, "Can't allocate xelishashv3 reciprocal table");
      double host[512];
      for (unsigned i = 0; i < 512; ++i) host[i] = 1.0 / ((512.5 + i) * (1u << 22));
      sycl_wait_and_throw(queue.memcpy(lut, host, sizeof(host)), device);
    }
  }

  // Drain kernels before the members free their work, LUT, result, and scratch allocations.
  ~State() {
    sycl_cleanup_noexcept("xelishashv3 wait", [&] { queue.wait_and_throw(); });
  }

  // Grow per-nonce scratch within both allocation and total-memory limits. A failed allocation
  // keeps the previous scratch; the old buffer is released only after its replacement exists.
  void ensure(unsigned count) {
    if (static_cast<uint64_t>(count) > xelishashv3_scratch_capacity(device))
      throw std::string("xelishashv3 intensity exceeds device memory limit");
    const size_t max_count = std::numeric_limits<size_t>::max() / WORDS;
    if (static_cast<uint64_t>(count) > max_count) throw std::string("xelishashv3 intensity is too large");
    if (count <= capacity) return;
    queue.wait_and_throw();
    scratch = mom_usm_alloc<uint64_t>(queue, static_cast<size_t>(count) * WORDS, false,
                                      "Can't allocate xelishashv3 scratchpads");
    capacity = count;
  }
};
