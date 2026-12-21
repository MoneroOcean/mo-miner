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
  const uint32_t half = two_passes ? NBUCKETS / 2u : NBUCKETS;
  const auto round0 = [&](const uint32_t lo, const uint32_t hi) {
    return tiled_r0 ? submit_round<0, GPU_COMPACT, false>(q, state.level[0], state.level[1],
                                                          state.nslots + 0u * NBUCKETS, state.nslots + 1u * NBUCKETS,
                                                          wg, state.slot_capacity)
                    : submit_round<0, GPU_COMPACT, CUDA_DIRECT, PACKED_L2>(
                          q, state.level[0], state.level[1], state.nslots + 0u * NBUCKETS, state.nslots + 1u * NBUCKETS,
                          wg, state.slot_capacity, nullptr, nullptr, 0, ParentTags{}, lo, hi);
  };
  auto r0 = round0(0, half);
#if defined(MOM_ZELHASH_CUDA_TILES)
  if (two_passes) {
    if (wait_stages) sycl_wait_and_throw(r0, state.device);
    state.pass_events[0] = r0;
    r0 = round0(half, NBUCKETS);
  }
#endif
  if (wait_stages) sycl_wait_and_throw(r0, state.device);
  if (prof) t_round[0] = mom_now_ms();
  ParentTags parent_tags; // only a round 1 that packs level 2 writes them
#if defined(MOM_ZELHASH_CUDA_TILES)
  parent_tags = {state.parent_tags, state.parent_snap};
#endif
  // Round 1 runs once: it gained nothing from passes, and its parent tags assume one launch.
  const auto round1 = [&]<bool DIRECT>() {
    return submit_round<1, GPU_COMPACT, DIRECT, PACKED_L2>(q, state.level[1], state.level[2],
                                                           state.nslots + 1u * NBUCKETS, state.nslots + 2u * NBUCKETS,
                                                           wg, state.slot_capacity, nullptr, nullptr, 0, parent_tags);
  };
  auto r1 = tiled_r1 ? round1.template operator()<false>() : round1.template operator()<CUDA_DIRECT>();
  if (wait_stages) sycl_wait_and_throw(r1, state.device);
  if (prof) t_round[1] = mom_now_ms();
  const auto round2 = [&](const uint32_t lo, const uint32_t hi) {
    return submit_round<2, GPU_COMPACT, CUDA_DIRECT, PACKED_L2>(q, state.level[2], state.level[3],
                                                                state.nslots + 2u * NBUCKETS,
                                                                state.nslots + 3u * NBUCKETS, wg, state.slot_capacity,
                                                                nullptr, nullptr, 0, ParentTags{}, lo, hi);
  };
  auto r2 = round2(0, half);
#if defined(MOM_ZELHASH_CUDA_TILES)
  if (two_passes) {
    if (wait_stages) sycl_wait_and_throw(r2, state.device);
    state.pass_events[1] = r2;
    r2 = round2(half, NBUCKETS);
  }
#endif
  if (wait_stages) sycl_wait_and_throw(r2, state.device);
  if (prof) t_round[2] = mom_now_ms();
  auto r3 =
      submit_round<3, GPU_COMPACT, CUDA_DIRECT>(q, state.level[3], nullptr, state.nslots + 3u * NBUCKETS, nullptr, wg,
                                                state.slot_capacity, state.ref, state.ref_count, State::CAND_CAP);
  if (wait_stages) sycl_wait_and_throw(r3, state.device);
  if (prof) t_round[3] = mom_now_ms();
  return {r0, r1, r2, r3};
}
