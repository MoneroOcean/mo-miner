// Submit the dependent scratch initialization, mixing, and final-hash stages.
template <bool Native>
static void search(State& s, uint64_t first, unsigned count, bool test, bool use_esimd = false,
                   bool parallel_scratch = false) {
  const uint8_t* input = s.input;
  uint64_t* scratch = s.scratch;
  const uint8_t* target = s.target;
  PowHits<>* result = s.result;
  const double* lut = s.lut;
  using Clock = std::chrono::steady_clock;
  const auto total_start = s.profile ? Clock::now() : Clock::time_point{};
  // Profiling needs per-stage barriers for meaningful timings. Portable OpenCL also completes one
  // kernel at a time because some runtimes reject the full queued chain during kernel setup.
  // Windows Level Zero requires the same barriers around ESIMD despite the queue being in order.
  const auto run_stage = [&](const char* stage, bool required, const auto& submit) {
#ifdef MOM_SYCL_PORTABLE_OPENCL
    required = true;
#endif
#ifdef _WIN32
    required = required || use_esimd;
#endif
    try {
      const sycl::event event = submit();
      if (required || s.profile) sycl_wait_and_throw(event, s.device);
      return event;
    } catch (...) {
      std::fprintf(stderr, "XelisHashV3 %s failed\n", stage);
      throw;
    }
  };
  const auto stage1_start = s.profile ? Clock::now() : Clock::time_point{};
  // Keep stage events owned until the final wait. This defensively avoids pending-handle reuse
  // in AdaptiveCpp's HIP event pool without adding barriers; it does not establish a stall cause.
  [[maybe_unused]] const auto stage1_event = run_stage("stage 1", false, [&] {
    return s.queue.submit([&](sycl::handler& h) {
      const auto submit = [&]<unsigned Lanes>() {
        h.parallel_for<Stage1Kernel<Native, Lanes>>(sycl::range<1>(static_cast<size_t>(count) * Lanes),
                                                    [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const size_t nonce = id[0] / Lanes;
          stage1<Lanes>(input, scratch + nonce * WORDS, first + nonce, id[0] % Lanes);
        });
      };
#ifdef MOM_XELISHASHV3_PARALLEL_SCRATCH
      // Eight lanes fill independent ChaCha blocks for the same nonce.
      if (parallel_scratch) return submit.template operator()<8>();
#endif
      submit.template operator()<1>();
    });
  });
  const auto stage1_end = s.profile ? Clock::now() : Clock::time_point{};
  const auto stage3_start = s.profile ? Clock::now() : Clock::time_point{};
  // Specialize at dispatch, so the no-FP64 device kernel contains no double arithmetic.
  const auto submit_stage3 = [&]<bool Fp64, bool Runs>() {
#ifdef MOM_XELISHASHV3_ESIMD
    if constexpr (Native && !Runs) {
      if (use_esimd) {
        // A nonzero stage3_wave (State) runs the delayed walk in in-order launches of about that many chains. Equal
        // launches keep the last one full: one partial launch cost the B580 about 1.5 %.
        const auto submit_esimd = [&]<bool Delayed>() {
          const unsigned launches = s.stage3_wave ? (count + s.stage3_wave - 1) / s.stage3_wave : 1,
                         step = (count + launches - 1) / launches;
          const auto launch = [&](unsigned base, unsigned n) {
            // Offset the scratch on the host: indexing it in the kernel cost the B580 stage 3 1.6 %.
            uint64_t* const part = scratch + static_cast<size_t>(base) * WORDS;
            return run_stage("stage 3", false, [&] {
              return s.queue.submit([&](sycl::handler& h) {
                h.parallel_for<Stage3EsimdKernel<Native, Fp64, Delayed>>(
                    sycl::range<1>(n), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL MOM_SYCL_KERNEL_ARGS_RESTRICT {
                  stage3<Native, true, Fp64, false, Delayed>(part + id[0] * WORDS, lut);
                });
              });
            });
          };
          // The in-order queue orders the launches; the last one's event stands for the stage.
          unsigned base = 0;
          for (; count - base > step; base += step) launch(base, step);
          return launch(base, count - base);
        };
        return s.stage3_wave ? submit_esimd.template operator()<true>() : submit_esimd.template operator()<false>();
      }
    }
#endif
    return run_stage("stage 3", false, [&] {
      return s.queue.submit([&](sycl::handler& h) {
        h.parallel_for<Stage3Kernel<Native, Fp64, Runs>>(sycl::range<1>(count),
                                                         [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          stage3<Native, false, Fp64, Runs>(scratch + id[0] * WORDS, lut);
        });
      });
    });
  };
  const auto dispatch_stage3 = [&] {
#ifdef MOM_SYCL_HAS_CUDA
    // One stage-3 step brings in five random 128-byte lines per chain. Once those overflow the L2 (RTX 3060: 5.7 MB at
    // its 8,960 chains against 3 MiB), a chain's sequential line is evicted before its next step, and the runs fetch it
    // once per 16 steps. Their kernel is the table-free one: the FP64 table serves only modpow there.
    if (s.stage3_runs || (s.stage3_runs_l2 && uint64_t{count} * 5 * 128 > s.stage3_runs_l2))
      return submit_stage3.template operator()<false, true>();
#elif defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // The unmerged operation uses the reciprocal table inside the loop. Keep that path unchanged.
    if constexpr (Native)
      if (lut && s.stage3_runs_l2 && uint64_t{count} * 5 * 128 > s.stage3_runs_l2)
        return submit_stage3.template operator()<true, true>();
#endif
    if (lut) return submit_stage3.template operator()<true, false>();
    return submit_stage3.template operator()<false, false>();
  };
  [[maybe_unused]] const auto stage3_event = dispatch_stage3();
  const auto stage3_end = s.profile ? Clock::now() : Clock::time_point{};
  const auto stage4_start = s.profile ? Clock::now() : Clock::time_point{};
  run_stage("stage 4", true, [&] {
    return s.queue.submit([&](sycl::handler& h) {
#ifdef MOM_XELISHASHV3_PARALLEL_SCRATCH
      if (parallel_scratch) {
        sycl::local_accessor<uint32_t, 1> tree(ScratchChunks * 8, h);
        const sycl::nd_range<1> range{static_cast<size_t>(count) * ScratchLanes, ScratchLanes};
        return h.parallel_for<ParallelStage4Kernel<Native>>(range,
                                                            [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const size_t nonce = it.get_group_linear_id();
          auto* nodes = tree.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint8_t hash[32];
          if (stage4_parallel(it, scratch + nonce * WORDS, nodes, hash) &&
              (test ? nonce == 0 : mom_meets_target_be(hash, target)))
            mom_store_pow_hit(result, first + nonce, hash);
        });
      }
#endif
      h.parallel_for<Stage4Kernel<Native>>(sycl::range<1>(count), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        uint8_t hash[32];
        stage4(scratch + id[0] * WORDS, hash);
        if (test ? id[0] == 0 : mom_meets_target_be(hash, target)) mom_store_pow_hit(result, first + id[0], hash);
      });
    });
  });
  const auto stage4_end = s.profile ? Clock::now() : Clock::time_point{};
  const auto total_end = s.profile ? Clock::now() : Clock::time_point{};
  if (s.profile && s.profile_reports++ < 8) {
    const double wall_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();
    const double stage1_ms = std::chrono::duration<double, std::milli>(stage1_end - stage1_start).count();
    const double stage3_ms = std::chrono::duration<double, std::milli>(stage3_end - stage3_start).count();
    const double stage4_ms = std::chrono::duration<double, std::milli>(stage4_end - stage4_start).count();
    std::fprintf(stderr, "XelisHashV3 profile count=%u native=%u esimd=%u wall_ms=%.3f stage_ms=%.3f,%.3f,%.3f\n",
                 s.profile_reports, Native ? 1u : 0u, use_esimd ? 1u : 0u, wall_ms, stage1_ms, stage3_ms, stage4_ms);
  }
}
