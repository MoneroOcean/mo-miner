class KawpowSgKernel;

// Admit shuffles only when selected subgroup widths can hold complete 16-lane teams.
static bool kawpow_subgroup_exchange_supported(const sycl::device& device) {
  if (!device.is_gpu() || mom_sycl_portable_opencl) return false;
  try {
    if (!sycl_reqd_subgroup_16_supported(device)) return false;
    if (!mom_sycl_adaptivecpp || mom_is_cuda(device)) return true;
    // AdaptiveCpp drops the required-width attribute. Every possible native width must hold a
    // complete ProgPoW team; knowing that some wider subgroup exists does not force its selection.
    const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
    return !sizes.empty() && std::all_of(sizes.begin(), sizes.end(), [](const size_t size) {
      return mom_subgroup_supports_team(size, KAWPOW_LANES);
    });
  } catch (...) { return false; }
}

// Choose exchange policy while retaining driver-correctness and EU-width workarounds.
static bool kawpow_default_subgroup_exchange(const sycl::device& device) {
  if (!kawpow_subgroup_exchange_supported(device)) return false;
  if (!sycl_is_level_zero_gpu(device)) return true;
  const uint32_t build = mom_driver_build(device);
  // Keep the affected NEO driver family's local-memory correctness workaround. Native Level Zero
  // EU width 8 also benefits from local-memory exchange (+4.5--5.4% in matched runs); unknown and
  // other widths retain the subgroup default. MOM_KAWPOW_EXCHANGE=sg|slm remains an override.
  return (build < 30000u || build >= 35000u) && mom_intel_eu_simd_width(device) != 8;
}

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// The AdaptiveCpp CUDA worker serves NVIDIA below SM 8.0 (and every card of a rig whose lowest card is). Its JIT lowers
// the stock search with each round's DAG load right before its first use, and on SM 7.x with mix in a 128-byte stack
// frame. The overlapped form (kawpow_search_dev's OVERLAP, with kawpow.cpp's cold seed and digest words) removes both
// and pays for the 32/11/18 program of KawPoW, FiroPoW and EvrProgPoW. MeowPoW's 16/6/9 program lost 1.6-12.3% with
// it, so the gate is the program shape. nvidia-features.h's kawpow_overlap_form admits the architectures (SM 6.1 and
// SM 7.0 or newer; not an unknown architecture (0) nor AMD devices of a combined CUDA and HIP build).
// MOM_KAWPOW_ACPP_OVERLAP=0 returns NVIDIA to the stock form, for A/B runs and as a field fallback.
static bool kawpow_overlap_search(const sycl::device& device, const unsigned regs) {
  return regs == KAWPOW_REGS && mom_is_cuda(device) &&
         mom::nvidia::kawpow_overlap_form(mom::nvidia::compute_capability(device)) &&
         mom_env_flag("MOM_KAWPOW_ACPP_OVERLAP").value_or(true);
}

// Within the overlapped form, the seed and digest words live in volatile thread-local memory where nvidia-features.h's
// kawpow_overlap_cold_words admits the architecture (kawpow.cpp search_nonce).
static bool kawpow_cold_words(const sycl::device& device, const unsigned regs) {
  return kawpow_overlap_search(device, regs) &&
         mom::nvidia::kawpow_overlap_cold_words(mom::nvidia::compute_capability(device));
}

// Within the overlapped form, each round's DAG entry loads evict-first where nvidia-features.h's kawpow_stream_dag
// admits the architecture (device.inc kawpow_dag_entry).
static bool kawpow_stream_dag_load(const sycl::device& device, const unsigned regs) {
  return kawpow_overlap_search(device, regs) && mom::nvidia::kawpow_stream_dag(mom::nvidia::compute_capability(device));
}

// MeowPoW's program searches in 256-wide work-groups where nvidia-features.h's meowpow_workgroup_256 admits the
// architecture; MOM_KAWPOW_WORKGROUP still overrides every program (State::kawpow_workgroup).
static bool kawpow_meowpow_workgroup_256(const sycl::device& device, const unsigned regs) {
  return regs == MEOWPOW_REGS && mom_is_cuda(device) &&
         mom::nvidia::meowpow_workgroup_256(mom::nvidia::compute_capability(device));
}
#endif

class State {
public:
  sycl::device device;
  sycl::queue queue;
  bool shared_io, shared_dag;
  UsmPtr<uint8_t> input;
  UsmPtr<uint32_t> light_cache;
  UsmPtr<uint32_t> dag;
  UsmPtr<KawpowResult> result;
  uint32_t input_cap = 0;
  uint64_t light_cache_words = 0, dag_words = 0;
  uint32_t epoch = UINT32_MAX;
  uint64_t period = UINT64_MAX;
  KawpowProgram program{};
  // Search work-group of the 32/11/18 programs and of MeowPoW's 16/6/9 program.
  unsigned workgroup, meowpow_workgroup;
  bool default_subgroup_exchange;
  std::mutex mutex;

  // Active ProgPoW seal (set per-call from the variant, under `mutex`). On CUDA it is baked into the
  // JIT source (kawpow_emit_seal); on Intel/spir64 it rides in via SealParams. A device's State
  // is shared across the kawpow/firopow/evrprogpow entrypoints, so the seal can change between calls
  // and participates in the bundle cache key below (a seal change forces a rebuild).
  SealMode seal = SealMode::KAWPOW;
  uint32_t magic[15] = {};
  // Active inner-loop shape (set per-call from the variant, under `mutex`, like seal/magic). MeowPow
  // (16/6/9) differs from the 32/11/18 of the other variants; it drives make_program() and selects the
  // search-kernel template instantiation. Participates in the bundle cache key (a shape change rebuilds:
  // the CUDA JIT bakes a different program; the Intel kernel branches on it but the baked program
  // changes shape). regs<=KAWPOW_REGS, cnt_cache<=KAWPOW_CNT_CACHE, cnt_math<=KAWPOW_CNT_MATH.
  uint32_t regs = KAWPOW_REGS, cnt_cache = KAWPOW_CNT_CACHE, cnt_math = KAWPOW_CNT_MATH;

  // Per-period executable bundles (Intel: program/dag spec constants baked in; CUDA: source-JIT'd
  // kernel). The next period's bundle is built on a worker thread while the current one mines, so
  // the period switch no longer stalls hashing on the build.
  std::unique_ptr<MomExecutableKernelBundle> period_bundle;
  uint64_t period_bundle_period = UINT64_MAX;
  uint32_t period_bundle_epoch = UINT32_MAX;
  uint32_t period_bundle_dag_items = 0; // bundles bake the DAG modulus (compact test vs full DAG)
  SealMode period_bundle_seal = SealMode::KAWPOW;
  uint32_t period_bundle_magic[15] = {}, period_bundle_regs = KAWPOW_REGS, period_bundle_cnt_cache = KAWPOW_CNT_CACHE;
  uint32_t period_bundle_cnt_math = KAWPOW_CNT_MATH;
  std::unique_ptr<MomExecutableKernelBundle> next_bundle;
  uint64_t next_bundle_period = UINT64_MAX;
  uint32_t next_bundle_epoch = UINT32_MAX, next_bundle_dag_items = 0;
  SealMode next_bundle_seal = SealMode::KAWPOW;
  uint32_t next_bundle_magic[15] = {}, next_bundle_regs = KAWPOW_REGS, next_bundle_cnt_cache = KAWPOW_CNT_CACHE;
  uint32_t next_bundle_cnt_math = KAWPOW_CNT_MATH;
  std::thread prefetch_thread;

  // CUDA kawpow path (decided once, then stable for this device's lifetime): the source-JIT folds
  // the per-period ProgPoW program for full speed, but needs a working runtime kernel_compiler
  // (libsycl-jit + a CUDA target). If the first build's JIT throws (e.g. an old driver or a host
  // missing libdevice), fall back permanently to the AOT spec-constant kernel -- correct, just
  // unfolded (~3x slower). -1 = undecided, 1 = JIT, 0 = spec-const. MOM_KAWPOW_JIT=0/1 forces a path.
  // Atomic because the prefetch thread reads/writes it while the launch path reads it.
  std::atomic<int> cuda_use_jit{-1};
  // DAG pages the CUDA source-JIT search keeps L2-resident (kawpow_l2_keep_pages); fixed per device.
  uint32_t l2_keep_pages = 0;

  // Bind allocations and launch policy to one device shared by all variants.
  explicit State(const std::string& dev_str)
      : device(get_dev(dev_str)), queue(device, sycl::property_list{sycl::property::queue::in_order{}}),
        shared_io(mom_io_usm_shared(device)), shared_dag(shared_io), workgroup(kawpow_workgroup(device, KAWPOW_REGS)),
        meowpow_workgroup(kawpow_workgroup(device, MEOWPOW_REGS)),
        default_subgroup_exchange(kawpow_default_subgroup_exchange(device)) {
    if (!mom_has_usm_shared(device)) { throw std::string("kawpow SYCL device does not support required allocations"); }
#if defined(MOM_SYCL_HAS_CUDA)
    if (mom_is_cuda(device))
      l2_keep_pages = kawpow_l2_keep_pages(device, mom::nvidia::compute_capability(device) == 120);
#endif

    if (device.is_gpu() && sycl_is_level_zero_gpu(device) && !default_subgroup_exchange) {
      std::fprintf(stderr, "kawpow: Intel driver build %u uses stable local-memory exchange\n",
                   mom_driver_build(device));
    }
  }

  // Join background compilation and drain kernels before releasing their state.
  ~State() {
    if (prefetch_thread.joinable()) prefetch_thread.join();
    sycl_cleanup_noexcept("kawpow wait", [&] { queue.wait_and_throw(); });
    sycl_cleanup_noexcept("kawpow release", [&] { release(); });
  }

  // Choose the backend search default, then apply its validated override.
  static unsigned kawpow_workgroup(const sycl::device& dev, [[maybe_unused]] const unsigned regs) {
    // Windows CUDA, Intel, and HIP use 256 as before. On Linux CUDA, compact GPUs benefit from local 256 (36-CU RTX
    // 5060 Ti: +5--6%), while wider GPUs have enough resident blocks at local 128 (60-CU L4 winner). Use the portable
    // compute-unit count rather than a product-name list so future devices choose a reasonable side of the same
    // occupancy tradeoff. NVIDIA below SM 8.0 (this AdaptiveCpp worker on Linux) prefers 128 at every width: a Tesla
    // V100S limited by CUDA MPS to 80/40/20 SMs ran 42.44/32.23/18.48 MH/s at 128 against 39.32/25.94/14.08 at 256;
    // MeowPoW's shorter program is the exception where kawpow_meowpow_workgroup_256 admits the architecture.
#if defined(_WIN32)
    const unsigned gpu_default = 256;
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    const unsigned gpu_default = kawpow_meowpow_workgroup_256(dev, regs) ? 256 : 128;
#else
    const bool wide_cuda = mom_is_cuda(dev) && dev.get_info<sycl::info::device::max_compute_units>() >= 48;
    const unsigned gpu_default = wide_cuda ? 128 : 256;
#endif
    // Both exchanges use the cache; reserve the exact share[WG] and offsets[WG/16] footprint so
    // changing to the SLM fallback never inherits a workgroup that only fits the subgroup path.
    // intensity.inc admits the same override set when it sizes the batch.
    return sycl_env_workgroup(dev, "MOM_KAWPOW_WORKGROUP", {64, 128, 256, 512}, dev.is_cpu() ? 128 : gpu_default,
                              KAWPOW_CACHE_WORDS * sizeof(uint32_t), sizeof(uint32_t), sizeof(uint32_t), KAWPOW_LANES);
  }

  // DAG nodes per dispatch, or 0 for one dispatch; MOM_KAWPOW_DAG_CHUNK_NODES overrides.
  static uint32_t kawpow_dag_chunk_nodes(const sycl::device& dev) {
#if defined(_WIN32)
    // Bound WDDM dispatch time for CUDA/HIP drivers.
    const uint32_t gpu_default = (mom_is_cuda(dev) || mom_is_hip(dev)) ? (1u << 18) : 0;
#else
    constexpr uint32_t gpu_default = 0;
#endif
    // Other discrete GPUs use one full-DAG dispatch unless the operator overrides this default.
    return ethash_dag_chunk_nodes(dev, "MOM_KAWPOW_DAG_CHUNK_NODES", gpu_default);
  }

  // Invalidate DAG/program keys along with their persistent allocations.
  void release() {
    // Source-built bundles must die while DPC++'s ProgramManager is still alive. In particular, the
    // CUDA kernel_compiler registers dynamic device images whose bundle destructor calls
    // ProgramManager::removeImages(). Keep this explicit (rather than relying on member destruction)
    // so shutdown never leaves an outstanding prefetch/period image behind the queue allocations.
    next_bundle.reset();
    period_bundle.reset();
    input.reset();
    light_cache.reset();
    dag.reset();
    result.reset();
    input_cap = 0;
    light_cache_words = 0;
    dag_words = 0;
    epoch = UINT32_MAX;
    period = UINT64_MAX;
  }

  // Grow job buffers only after queued consumers finish.
  void ensure_input(const unsigned input_size) {
    mom_ensure_pow_io(queue, shared_io, input, input_cap, input_size, nullptr, result,
                      "Can't allocate kawpow SYCL input buffers");
  }

  // Variants may change buffer sizes at the same epoch. Even when MeowPow scales the sizes,
  // the seed uses the unscaled epoch.
  void ensure_epoch(const uint32_t new_epoch, const uint64_t new_cache_bytes, const uint64_t new_dag_bytes,
                    const bool should_log) {
    if (new_epoch >= 2048 || !new_cache_bytes || !new_dag_bytes ||
        new_cache_bytes % (NODE_WORDS * sizeof(uint32_t)) != 0 ||
        new_dag_bytes % (NODE_WORDS * sizeof(uint32_t)) != 0) {
      throw std::string("Bad kawpow epoch");
    }

    const uint64_t new_light_cache_words = new_cache_bytes / sizeof(uint32_t);
    const uint64_t new_dag_words = new_dag_bytes / sizeof(uint32_t);
    if (!ethash_dag_words_addressable(new_dag_words)) throw std::string("KawPow DAG exceeds 32-bit word addressing");
    if (epoch == new_epoch && light_cache_words == new_light_cache_words && dag_words == new_dag_words && light_cache &&
        dag)
      return;

    // Invalidate the old key before an in-place rebuild can fail; it must not remain reusable.
    epoch = UINT32_MAX;
    const uint64_t elapsed_ms = mom_rebuild_ethash_epoch_dag(
        queue, device, light_cache, light_cache_words, dag, dag_words, new_cache_bytes, new_dag_bytes, new_epoch,
        shared_dag, ethash_dag_workgroup(device, "MOM_KAWPOW_DAG_WORKGROUP"), kawpow_dag_chunk_nodes(device),
        "Can't calculate kawpow light cache", "Can't allocate kawpow DAG buffers", "kawpow cache upload",
        compute_light_cache, upload_ethash_light_cache, generate_ethash_dag<KAWPOW_DATASET_PARENTS>,
        [](bool, uint64_t) {});

    epoch = new_epoch;
    if (should_log) {
      char elapsed[32];
      mom_format_duration_ms(elapsed, sizeof(elapsed), elapsed_ms);
      std::fprintf(stderr, "KawPow DAG for epoch %u calculated (%s)\n", new_epoch, elapsed);
    }
  }

  // Regenerate the deterministic program when period or variant shape changes.
  void ensure_period(const uint64_t new_period) {
    // The program shape (regs/cnt_*) can change with the algo even at an unchanged period, so rebuild
    // when either changes. period_shape tracks the shape the cached program was generated with.
    if (period == new_period && program_shape_regs == regs && program_shape_cnt_cache == cnt_cache &&
        program_shape_cnt_math == cnt_math)
      return;
    program = make_program(new_period, regs, cnt_cache, cnt_math);
    period = new_period;
    program_shape_regs = regs;
    program_shape_cnt_cache = cnt_cache;
    program_shape_cnt_math = cnt_math;
  }
  uint32_t program_shape_regs = KAWPOW_REGS, program_shape_cnt_cache = KAWPOW_CNT_CACHE;
  uint32_t program_shape_cnt_math = KAWPOW_CNT_MATH;

  // build_seal / build_magic / build_regs+cnt are passed by value (not read from the members) so the
  // prefetch thread, which calls this off the state mutex, never races kawpow_core writing state.*. Only
  // the source-JIT path bakes the seal/shape; the Intel spec-const path gets seal+shape via SealParams at
  // launch (and the per-shape make_program already bakes the right program into the spec constant).
  std::unique_ptr<MomExecutableKernelBundle>
  build_period_bundle(const uint64_t new_period, const FastModData dag_mod, const SealMode build_seal,
                      const uint32_t build_magic[15], const uint32_t build_regs, const uint32_t build_cnt_cache,
                      const uint32_t build_cnt_math) {
#if defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_SYCL_PORTABLE_OPENCL)
    (void)new_period;
    (void)dag_mod;
    (void)build_seal;
    (void)build_magic;
    (void)build_regs;
    (void)build_cnt_cache;
    (void)build_cnt_math;
    return std::make_unique<MomExecutableKernelBundle>();
#else
#if defined(MOM_SYCL_HAS_CUDA)
    // CUDA: the source-JIT folds the per-period program to straight-line const ops (full speed); the
    // AOT spec-constant kernel below is correct but ~3x slower because spec constants do NOT fold on
    // the nvptx backend. Default to JIT; fall back to spec-const if the runtime kernel_compiler is
    // unavailable (see cuda_use_jit). MOM_KAWPOW_JIT=0/1 forces a path (1 = JIT, no fallback).
    if (mom_is_cuda(device)) {
      if (cuda_use_jit.load() < 0) {
        if (const std::optional<bool> forced = mom_env_flag("MOM_KAWPOW_JIT")) cuda_use_jit.store(*forced ? 1 : 0);
      }
      if (cuda_use_jit.load() != 0) { // 1 (committed JIT) or -1 (undecided -> try JIT)
        try {
          // Compile the search kernel from SYCL source with the period program baked in as a const struct (folds the
          // random-math interpreter). Device body is sycl/kawpow/device.inc. The per-algo keccak seal (mode + magic) is
          // also baked in (kawpow_emit_seal) so firopow / evrprogpow compute the correct seal on CUDA; emitted after
          // kawpow_device_src() (defines SealMode) and before the WRAPPER (reads JIT_SEAL/JIT_MAGIC).
          namespace syclex = sycl::ext::oneapi::experimental;
          const std::string kernel_name = kawpow_jit_kernel_name(
              new_period, dag_mod, build_seal, build_magic, build_regs, build_cnt_cache, build_cnt_math, l2_keep_pages);
          const std::string src =
              kawpow_emit_l2_keep(l2_keep_pages) + KAWPOW_JIT_PRELUDE + kawpow_device_src() +
              kawpow_emit_baked(make_program(new_period, build_regs, build_cnt_cache, build_cnt_math), dag_mod) +
              kawpow_emit_seal(build_seal, build_magic) +
              kawpow_emit_shape(build_regs, build_cnt_cache, build_cnt_math) + kawpow_named_jit_wrapper(kernel_name);
          auto kb_src =
              syclex::create_kernel_bundle_from_source(queue.get_context(), syclex::source_language::sycl, src);
          // Diagnostic: MOM_KAWPOW_JIT_OPTS passes extra kernel_compiler build options.
          const char* const jit_opts = std::getenv("MOM_KAWPOW_JIT_OPTS");
          // Build for THIS device explicitly: without the device list the kernel_compiler targets a
          // generic nvptx default (sm_75 -> CUDA_ERROR_NO_BINARY on newer GPUs / needs sm_75 libdevice).
          // Passing the device makes it compile for the device's actual arch (e.g. sm_89 on an L4).
          const std::vector<sycl::device> jit_devs{device};
          auto exe =
              (jit_opts && *jit_opts)
                  ? syclex::build(kb_src, jit_devs, syclex::properties{syclex::build_options{std::string(jit_opts)}})
                  : syclex::build(kb_src, jit_devs);
          cuda_use_jit.store(1);
          return std::make_unique<sycl::kernel_bundle<sycl::bundle_state::executable>>(std::move(exe));
        } catch (const std::exception& e) {
          // Committed to JIT (user forced it, or an earlier period already JIT'd): a failure now is a
          // real error. Undecided (first build probing): fall back permanently to spec-const.
          if (cuda_use_jit.load() == 1) throw;
          fprintf(stderr,
                  "kawpow: CUDA source-JIT unavailable (%s); using the slower AOT "
                  "spec-constant kernel\n",
                  e.what());
          cuda_use_jit.store(0);
        }
      }
      // cuda_use_jit == 0: fall through to the spec-constant build below.
    }
#endif
    // Intel/spir64: SYCL-2020 specialization constants fold the per-period program at JIT time.
    auto input = sycl::get_kernel_bundle<sycl::bundle_state::input>(queue.get_context(), {device},
                                                                    {sycl::get_kernel_id<KawpowSgKernel>()});
    input.set_specialization_constant<kawpow_program_id>(
        make_program(new_period, build_regs, build_cnt_cache, build_cnt_math));
    input.set_specialization_constant<kawpow_dag_mod_id>(dag_mod);
    return std::make_unique<sycl::kernel_bundle<sycl::bundle_state::executable>>(sycl::build(input));
#endif
  }

  // The seal AND the inner-loop shape participate in the cache key: a device's State is shared
  // across the kawpow/firopow/evrprogpow/meowpow entrypoints, so an algo switch can change the seal or
  // shape even when period/epoch are unchanged -- it must force a rebuild. `b*` are the current call's.
  static bool bundle_key_eq(const SealMode a, const uint32_t am[15], const uint32_t ar, const uint32_t ac,
                            const uint32_t amth, const SealMode b, const uint32_t bm[15], const uint32_t br,
                            const uint32_t bc, const uint32_t bmth) {
    if (a != b || ar != br || ac != bc || amth != bmth) return false;
    for (unsigned i = 0; i < 15; ++i)
      if (am[i] != bm[i]) return false;
    return true;
  }

  // Reuse or await the matching executable, then prefetch the following period.
  void ensure_period_bundle(const uint64_t new_period, const uint32_t new_epoch, const FastModData dag_mod,
                            const bool prefetch_next) {
    const bool current_matches =
        period_bundle && period_bundle_period == new_period && period_bundle_epoch == new_epoch &&
        period_bundle_dag_items == dag_mod.divisor &&
        bundle_key_eq(period_bundle_seal, period_bundle_magic, period_bundle_regs, period_bundle_cnt_cache,
                      period_bundle_cnt_math, seal, magic, regs, cnt_cache, cnt_math);
    if (current_matches) {
      // A mining job following a benchmark may reuse the benchmark's current bundle. Start the
      // normal next-period prefetch then, without rebuilding the current period.
      if (!prefetch_next || prefetch_thread.joinable() || next_bundle) return;
    } else {
      if (prefetch_thread.joinable()) prefetch_thread.join();
      if (next_bundle && next_bundle_period == new_period && next_bundle_epoch == new_epoch &&
          next_bundle_dag_items == dag_mod.divisor &&
          bundle_key_eq(next_bundle_seal, next_bundle_magic, next_bundle_regs, next_bundle_cnt_cache,
                        next_bundle_cnt_math, seal, magic, regs, cnt_cache, cnt_math)) {
        period_bundle = std::move(next_bundle);
      } else {
        period_bundle = build_period_bundle(new_period, dag_mod, seal, magic, regs, cnt_cache, cnt_math);
      }
      period_bundle_period = new_period;
      period_bundle_epoch = new_epoch;
      period_bundle_dag_items = dag_mod.divisor;
      period_bundle_seal = seal;
      for (unsigned i = 0; i < 15; ++i) period_bundle_magic[i] = magic[i];
      period_bundle_regs = regs;
      period_bundle_cnt_cache = cnt_cache;
      period_bundle_cnt_math = cnt_math;

      next_bundle.reset();
    }

    if (!prefetch_next) return;

    next_bundle_period = new_period + 1;
    next_bundle_epoch = new_epoch;
    next_bundle_dag_items = dag_mod.divisor;
    next_bundle_seal = seal;
    for (unsigned i = 0; i < 15; ++i) next_bundle_magic[i] = magic[i];
    next_bundle_regs = regs;
    next_bundle_cnt_cache = cnt_cache;
    next_bundle_cnt_math = cnt_math;
    // Capture seal/magic/shape by value so the prefetch build is race-free w.r.t. a concurrent algo
    // switch writing state.* on the next call (FiroPow rebuilds every block, so this runs).
    SealMode pf_seal = seal;
    std::array<uint32_t, 15> pf_magic;
    for (unsigned i = 0; i < 15; ++i) pf_magic[i] = magic[i];
    const uint32_t pf_regs = regs, pf_cnt_cache = cnt_cache, pf_cnt_math = cnt_math;
    prefetch_thread = std::thread(
        [this, next_period = new_period + 1, dag_mod, pf_seal, pf_magic, pf_regs, pf_cnt_cache, pf_cnt_math] {
      try {
        next_bundle =
            build_period_bundle(next_period, dag_mod, pf_seal, pf_magic.data(), pf_regs, pf_cnt_cache, pf_cnt_math);
      } catch (...) { next_bundle.reset(); }
    });
  }
};
