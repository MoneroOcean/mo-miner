enum class PearlHashSearchBackend { sycl, hip_jit, cuda_jit };

// Battlemage's ESIMD search reads B' in the tiles its producer wrote, so B', B's commitment and B's noise serve every
// attempt of one header, and only A is prepared again per attempt. pearlhash() keeps B's seed exactly as it does for
// the native CUDA pair route. A device that takes another search after all only prepares B' again: compute_ab skips
// B' for the tile layout alone.
static bool pearlhash_esimd_fixed_b(const sycl::device& device, const std::string& backend) {
  return (backend == "auto" || backend == "sycl-native" || backend == "native") && mom_is_bmg_g21(device);
}

// Prepare this seed's commitments/matrices, select a compatible search, and report the backend used.
static PearlHashSearchBackend attempt(sycl::queue& q, Buffers& b, uint32_t seed, int m, int n, int k, int rank,
                                      const std::string& backend, PearlHashHipSearch* hip, PearlHashCudaSearch* cuda,
                                      sycl::queue* hip_prep_queue, bool validate_native = false,
                                      bool cuda_tensor = false, [[maybe_unused]] bool tensor_search = false,
                                      bool pair_dist8 = false,
                                      bool fixed_b_reuse = false, const sycl::event* roots_override = nullptr,
                                      [[maybe_unused]] bool cuda_dot_only = false, bool tensor_fixed_b = false) {
  const sycl::device device = q.get_device();
  b.fixed_b_reuse = fixed_b_reuse && (pair_dist8 || tensor_fixed_b || pearlhash_esimd_fixed_b(device, backend));
  // A second producer queue belongs only to HIP; CUDA/portable preparation stays on q.
  if (!hip || (hip_prep_queue && !mom_is_hip(device))) hip_prep_queue = nullptr;
  // Diagnostic: MOM_PEARLHASH_STATS times the first few searches' stages.
  static thread_local unsigned stats_attempts = 0;
  const bool stats = mom_env_flag("MOM_PEARLHASH_STATS").value_or(false) && stats_attempts++ < 3;
  auto stats_last = std::chrono::steady_clock::now();
  auto mark = [&](const char* stage) {
    if (!stats) return;
    q.wait_and_throw();
    if (hip_prep_queue) hip_prep_queue->wait_and_throw();
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - stats_last).count();
    std::fprintf(stderr, "PEARLHASH_SYCL_STATS %s=%.3fms\n", stage, ms);
    stats_last = now;
  };
  sycl::queue& prep = hip_prep_queue ? *hip_prep_queue : q;
  PearlHashEventPair noise_ready;
#if defined(_WIN32)
  if (device.is_cpu()) {
    q.wait_and_throw();
    prepare_roots_cpu(b, seed, m, n, k);
    mark("roots");
    prepare_noise_cpu(b, m, n, k, rank);
  } else
#endif
  {
    const auto roots_ready = roots_override ? *roots_override : k_roots(q, b, seed, m, n, k);
    mark("roots");
    noise_ready = k_noise(q, prep, b, m, n, k, rank, roots_ready);
  }
  mark("noise");

  // Pick the kernel before compute_ab lays out A'/B'. CUDA tensor and Intel ESIMD use
  // specialized layouts. The portable layout is shared by CPUs and ordinary OpenCL devices.
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const bool is_cuda = mom_is_cuda(device);
#else
  [[maybe_unused]] constexpr bool is_cuda = false;
#endif
  // MOM_PEARLHASH_CHK cross-validates the search checksum on every path (diagnostic).
  const bool dbg = validate_native || mom_env_flag("MOM_PEARLHASH_CHK").value_or(false);
  [[maybe_unused]] const bool try_jit = backend == "auto" || backend == "native";
  [[maybe_unused]] const bool tuned_sycl = try_jit || backend == "sycl-native";
#if defined(MOM_SYCL_HAS_CUDA)
  const bool cuda_sycl = is_cuda && tuned_sycl && cuda_tensor && cuda_sycl_search_supports_shape(m, n);
#else
  (void)cuda_tensor;
  constexpr bool cuda_sycl = false;
#endif
#if defined(PEARLHASH_ESIMD) || defined(MOM_PEARLHASH_HAS_ESIMD)
  const unsigned esimd_width = [&] {
    if (!tuned_sycl || is_cuda) return 0u;
    try {
      // MOM_PEARLHASH_ESIMD also admits Intel OpenCL devices to the ESIMD route (diagnostic).
      const bool supported_backend = sycl_is_level_zero_gpu(device) ||
                                     (mom_is_opencl(device) && mom_env_flag("MOM_PEARLHASH_ESIMD").value_or(false));
      // Integrated Intel GPUs can lack the LSC prefetch used by this search even with matrix support.
      const bool discrete_gpu = device.is_gpu() && !is_integrated_gpu(device);
      const bool intel_matrix = discrete_gpu && device.has(sycl::aspect::ext_intel_matrix);
      // Query the DPAS layout before preparation; unknown widths retain the portable reference.
      const unsigned width = supported_backend && intel_matrix ? esimd_search_width(device) : 0u;
      return pearlhash_esimd_route(tuned_sycl, supported_backend, discrete_gpu, intel_matrix, width) ? width : 0u;
    } catch (...) {
      // An unavailable capability query keeps the portable search.
      return 0u;
    }
  }();
#else
  constexpr unsigned esimd_width = 0;
#endif
  const bool use_portable = !cuda_sycl && esimd_width == 0u;

  // Only JIT unavailability permits fallback. Preparation, launch and completion faults must
  // escape: retrying another kernel on the same potentially invalid queue is not recovery.
#if defined(MOM_SYCL_HAS_HIP)
  if (try_jit && hip && hip->ensure(q, b, m, n, k, rank)) {
    const auto pack = hip->packed_k16 ? compute_ab_amd_wmma<true> : compute_ab_amd_wmma<false>;
    PearlHashEventPair ready = pack(q, prep, b, seed, m, n, k, rank, noise_ready.a, noise_ready.b);
    // Reuse the shared low-CPU wait, including its query-fault retirement and OpenCL policy.
    sycl_wait_and_throw(ready.a, device);
    sycl_wait_and_throw(ready.b, prep.get_device());
    mark("ab");
    hip->launch(b, seed, m, n, k, rank, dbg);
    return PearlHashSearchBackend::hip_jit;
  }
#endif
#if defined(MOM_SYCL_HAS_CUDA)
#if defined(MOM_PEARLHASH_HAS_SYCL_PAIR)
  if (pair_dist8 && backend == "sycl-native") {
    compute_ab<false, true>(q, b, seed, m, n, k, rank, /*portable=*/true, /*keep_b=*/b.fixed_b_reuse);
    mark("ab");
    search_sycl_pair<16384>(q, b, seed, m, n, dbg);
    mark("search_sycl_pair");
    return PearlHashSearchBackend::sycl;
  }
#endif
  if (try_jit && is_cuda && cuda && cuda->ensure(q, b, m, n, k, rank)) {
    // Rank-128 native CUTE consumes the producer-packed A/B representation. Rank-256
    // deliberately retains the ordinary row/column layout used by the staged payload.
    if (cuda->compact) {
      // Ap/Bp are unused by the raw solver; reuse their first K words for
      // canonical packed input and sorted output instead of another allocation.
      q.parallel_for(sycl::range<1>(static_cast<size_t>(k)), [=](sycl::id<1> id) {
        const size_t i = id[0];
        reinterpret_cast<uint32_t*>(b.Ap)[i] =
            static_cast<uint32_t>(b.EARp1[i]) | (static_cast<uint32_t>(b.EARp2[i]) << 8) |
            (static_cast<uint32_t>(b.EBLq1[i]) << 16) | (static_cast<uint32_t>(b.EBLq2[i]) << 24);
      });
    } else if (rank == 128)
      compute_ab<false, true>(q, b, seed, m, n, k, rank, /*portable=*/true, /*keep_b=*/b.fixed_b_reuse);
    else compute_ab(q, b, seed, m, n, k, rank, /*portable=*/true);
    q.wait_and_throw();
    mark("ab");
    cuda->launch(b, seed, m, n, k, dbg);
    return PearlHashSearchBackend::cuda_jit;
  }
  if (pair_dist8) throw std::string("PearlHash pair-dist8 CUDA route became unavailable after admission");
#endif
  // If the optional native route declined after split submission, rejoin the prep queue before
  // the shared path reads the noise tables. Successful native dispatches already returned above.
  if (hip_prep_queue) {
    sycl_wait_and_throw(noise_ready.a, device);
    sycl_wait_and_throw(noise_ready.b, prep.get_device());
  }
#if defined(PEARLHASH_ESIMD)
  // Paired DG2 proofs/rates are qualified on oneAPI Level Zero; combined AOT/OpenCL stay ordinary.
  const bool use_dpasw = pearlhash_dpasw_route(!use_portable && q.get_backend() == sycl::backend::ext_oneapi_level_zero,
                                               esimd_width, esimd_width == 8u && dpasw_esimd_device(device), rank);
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // Register-direct searches read packed K32 packets (SM 7.5) or FP16 K8 / biased byte K16 slabs (SM 7.0).
  // The SM 6.1 shared search packs only the reusable B operand.
  const PearlTensorDirect tensor_direct =
      tensor_search ? pearlhash_tensor_direct(device, m, n, rank, cuda_dot_only) : PearlTensorDirect::none;
#endif
  if (device.is_cpu()) {
    q.wait_and_throw();
    compute_ab_cpu(b, seed, m, n, k, rank);
  } else {
    // CUDA uses the same column-major B' layout in both generators. Tile an oversized B' to
    // avoid DPC++'s signed 1D range limit without changing the selected CUDA search.
    const bool tiled_cuda_b =
        cuda_sycl && checked_elements(n, k, "N*K") > static_cast<size_t>(std::numeric_limits<int>::max());
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    if (tensor_direct == PearlTensorDirect::pascal_dp4a)
      compute_ab<false, false, false, false, true>(q, b, seed, m, n, k, rank, /*portable=*/true, b.fixed_b_reuse);
    else if (tensor_direct == PearlTensorDirect::turing)
      compute_ab<false, true>(q, b, seed, m, n, k, rank, /*portable=*/true, /*keep_b=*/b.fixed_b_reuse);
    else if (tensor_direct == PearlTensorDirect::volta && b.volta_half)
      compute_ab<false, false, true, true>(q, b, seed, m, n, k, rank, /*portable=*/true);
    else if (tensor_direct == PearlTensorDirect::volta)
      compute_ab<false, false, true>(q, b, seed, m, n, k, rank, /*portable=*/true);
    else
#endif
#if defined(PEARLHASH_ESIMD)
    if (use_dpasw) compute_ab<true>(q, b, seed, m, n, k, rank, /*portable=*/false);
    else
#endif
      compute_ab(q, b, seed, m, n, k, rank, /*portable=*/use_portable || tiled_cuda_b,
                 /*keep_b=*/tensor_fixed_b && b.fixed_b_reuse);
  }
  mark("ab");
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (tensor_search) {
    search_tensor(q, b, seed, m, n, k, rank, dbg, cuda_dot_only, tensor_direct);
    mark(cuda_dot_only ? "search_dp4a" : "search_tensor");
    return PearlHashSearchBackend::sycl;
  }
#endif
#if defined(MOM_SYCL_HAS_CUDA)
  if (cuda_sycl) {
    search_cuda(q, b, seed, m, n, k, rank, dbg);
    mark("search_cuda");
    return PearlHashSearchBackend::sycl;
  }
#endif
#if defined(PEARLHASH_ESIMD) || defined(MOM_PEARLHASH_HAS_ESIMD)
  if (esimd_width != 0u) {
#if defined(PEARLHASH_ESIMD)
    if (use_dpasw) {
      search_esimd_dpasw(q, b, seed, m, n, k, rank, dbg);
      mark("search_esimd_dpasw");
      return PearlHashSearchBackend::sycl;
    }
#endif
    search_esimd(q, b, seed, m, n, k, rank, dbg, esimd_width);
    mark("search_esimd");
    return PearlHashSearchBackend::sycl;
  }
#endif
  if (device.is_cpu()) search_cpu(q, b, seed, m, n, k, rank, dbg);
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  else if (is_cuda && tuned_sycl)
    search_t<pearlhash_portable_er, pearlhash_portable_ec, true>(q, b, seed, m, n, k, rank, dbg);
#endif
  else search(q, b, seed, m, n, k, rank, dbg);
  mark("search_portable");
  return PearlHashSearchBackend::sycl;
}
