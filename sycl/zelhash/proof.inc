template <bool GPU_COMPACT, bool CUDA_DIRECT = false, bool PACKED_L2 = CUDA_DIRECT>
// Return the events so their native handles stay owned until recovery completes the whole chain.
// Optional per-stage waits remain diagnostic/backend policy only.
static std::array<sycl::event, 4> run_collision_rounds(State& state, unsigned wg, bool wait_stages, bool prof,
                                                       uint64_t t_round[4]) {
  sycl::queue& q = state.queue;
#if defined(MOM_SYCL_HAS_CUDA)
  const bool tiled_r0 = CUDA_DIRECT && state.cuda_tiled_r0;
  const bool tiled_r1 = CUDA_DIRECT && state.cuda_tiled_r1;
#else
  constexpr bool tiled_r0 = false, tiled_r1 = false;
#endif
  // The packed tiled rounds 0 and 2 may run in two passes (State::two_passes), each storing only its half of the
  // destination buckets; the State keeps the first passes' events, as the returned ones, until the next solve.
  bool two_passes = false;
#if defined(MOM_ZELHASH_CUDA_TILES)
  if constexpr (PACKED_L2 && !CUDA_DIRECT) two_passes = state.two_passes;
#endif
  const auto run = [&]<unsigned R, bool Direct, bool Packed = PACKED_L2>() {
    ParentTags tags;
#if defined(MOM_ZELHASH_CUDA_TILES)
    if constexpr (R == 1) tags = {state.parent_tags, state.parent_snap};
#endif
    const auto pass = [&](uint32_t lo, uint32_t hi) {
      return submit_round<R, GPU_COMPACT, Direct, Packed>(
          q, state.level[R], state.level[R + 1], state.nslots + R * NBUCKETS, state.nslots + (R + 1) * NBUCKETS, wg,
          state.slot_capacity, nullptr, nullptr, 0, tags, lo, hi);
    };
    // Round 1 writes the parent tags in a single launch.
    const bool split = R != 1 && two_passes;
    auto event = pass(0, split ? NBUCKETS / 2u : NBUCKETS);
#if defined(MOM_ZELHASH_CUDA_TILES)
    if (split) {
      if (wait_stages) sycl_wait_and_throw(event, state.device);
      state.pass_events[R / 2] = event;
      event = pass(NBUCKETS / 2u, NBUCKETS);
    }
#endif
    if (wait_stages) sycl_wait_and_throw(event, state.device);
    if (prof) t_round[R] = mom_now_ms();
    return event;
  };
  auto r0 = tiled_r0 ? run.template operator()<0, false, false>() : run.template operator()<0, CUDA_DIRECT>();
  auto r1 = tiled_r1 ? run.template operator()<1, false>() : run.template operator()<1, CUDA_DIRECT>();
  auto r2 = run.template operator()<2, CUDA_DIRECT>();
  auto r3 =
      submit_round<3, GPU_COMPACT, CUDA_DIRECT>(q, state.level[3], nullptr, state.nslots + 3u * NBUCKETS, nullptr, wg,
                                                state.slot_capacity, state.ref, state.ref_count, State::CAND_CAP);
  if (wait_stages) sycl_wait_and_throw(r3, state.device);
  if (prof) t_round[3] = mom_now_ms();
  return {r0, r1, r2, r3};
}
