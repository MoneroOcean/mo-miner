// Bound the aligned bucket capacity by total memory and single-allocation limits. Return 0 below MIN_SLOTS so discovery
// skips the device without throwing; MOM_ZELHASH_SLOTS applies only to the workload process (zelhash_configured_slots).
unsigned zelhash_slot_capacity(const sycl::device& device) {
  const bool gpu_compact = mom_is_cuda(device) || mom_is_hip(device);
  // Preserve the statistically selected fast capacity when it fits. On smaller or conservatively
  // reported devices, derive a reduced aligned stride from both total memory and the largest legal
  // allocation instead of recognizing individual products or failing at the first arena allocation.
  uint64_t capacity = MAX_SLOTS;
  const uint64_t global_mem = device.get_info<sycl::info::device::global_mem_size>();
  const uint64_t max_alloc = device.get_info<sycl::info::device::max_mem_alloc_size>();
  const uint64_t reserve = std::min<uint64_t>(1ull << 30, global_mem / 8u);
  const uint64_t arena_budget = global_mem > reserve ? global_mem - reserve : global_mem;

  uint64_t words_per_slot = 0;
  for (unsigned level = 0; level < NSTORED_LEVELS; ++level) {
    const uint64_t level_words = level_u32(level, gpu_compact);
    words_per_slot += level_words;
    if (max_alloc) capacity = std::min(capacity, max_alloc / (NBUCKETS * level_words * sizeof(uint32_t)));
  }
  if (level_u32(0, gpu_compact) == 4u) {
    ++words_per_slot; // separate level-0 recovery index
    if (max_alloc) capacity = std::min(capacity, max_alloc / (NBUCKETS * sizeof(uint32_t)));
  }
  if (arena_budget) capacity = std::min(capacity, arena_budget / (NBUCKETS * words_per_slot * sizeof(uint32_t)));

  const unsigned aligned = round_down(
      static_cast<unsigned>(std::min<uint64_t>(capacity, std::numeric_limits<unsigned>::max())), SLOT_ALIGNMENT);
  return aligned < MIN_SLOTS ? 0u : aligned;
}

// Resolve the workload's slot stride, rejecting an unusable device or MOM_ZELHASH_SLOTS value.
static unsigned zelhash_configured_slots(const sycl::device& device) {
  const unsigned capacity = zelhash_slot_capacity(device);
  if (!capacity) throw std::string("zelhash device has insufficient allocation capacity");

  // Keep the public tuning override bounded by this device-derived capacity. This lets additional
  // architectures sweep a safe stride with one binary while automatic mode remains portable.
  if (const char* value = std::getenv("MOM_ZELHASH_SLOTS"); value && *value) {
    unsigned long requested = 0;
    if (!mom_parse_env_ulong("MOM_ZELHASH_SLOTS", requested) || requested < MIN_SLOTS || requested > capacity ||
        requested % SLOT_ALIGNMENT != 0u)
      throw std::string("MOM_ZELHASH_SLOTS must be a supported 16-slot-aligned capacity");
    return static_cast<unsigned>(requested);
  }
  return capacity;
}

// Per-device state: queue + USM arenas. The Wagner arenas are allocated lazily on the first solve;
// the generation test path only needs the small base-state and rows buffers.
class State {
public:
  sycl::device device;
  sycl::queue queue;
  bool shared_io, gpu_compact;
  unsigned slot_capacity;
#if defined(MOM_SYCL_HAS_CUDA)
  bool cuda_direct;
  bool cuda_tiled_r0; // direct rounds 1-3 after the tiled round 0 (its level-1 records are the same)
  bool cuda_tiled_r1; // the tiled round 1 that packs level 2 as well, before the direct rounds 2 and 3
#endif
#if defined(MOM_ZELHASH_CUDA_TILES)
  // Level 2 as packed eight-byte records, found again by recovery through round 1's parent tags (layout.inc): the
  // direct rounds, and AdaptiveCpp's tiled rounds on SM 6.1.
  bool packed_l2 = false;
  // The tiled rounds 0 and 2 in two passes, each storing only half of the destination buckets (round-cuda.inc), and
  // the first passes' events, kept until the next solve (run_collision_rounds).
  bool two_passes = false;
  std::array<sycl::event, 2> pass_events;
#endif
  // Generation-test I/O
  UsmPtr<uint64_t> base_h;      // 8 words
  UsmPtr<uint8_t> base_pending; // 12 bytes
  UsmPtr<uint8_t> rows;         // EQUIHASH_TEST_ROWS * HASH_LENGTH
  // Four compact bucket levels plus counters and tiny recovery lists. The final round emits only
  // zero-field pairs; their parent trees are reconstructed after that filter.
  UsmPtr<uint32_t> level[NSTORED_LEVELS]; // level[L]: materialized bucketed collision records
  UsmPtr<uint32_t> l0_index;              // CUDA compact level-0 leaf mapping (cold recovery stream)
  UsmPtr<uint32_t> nslots;                // NSTORED_LEVELS * NBUCKETS atomic counters
  UsmPtr<EqCandidateRef> ref;             // zero-node references awaiting compact recovery
  UsmPtr<uint32_t> ref_count;             // shared: zero-node reference counter
  UsmPtr<EqCandidate> cand;               // final candidate list (recovered leaf indices)
  UsmPtr<uint32_t> cand_count;            // shared: atomic candidate counter
#if defined(MOM_ZELHASH_CUDA_TILES)
  // Packed level 2 (layout.inc): round 1's per-group tag bitmaps and the level-2 counter rows; recovery finds a
  // level-2 record's parent bucket through them.
  UsmPtr<uint32_t> parent_tags;
  UsmPtr<uint16_t> parent_snap;
#endif
  static constexpr uint32_t CAND_CAP = 4096;
  bool arenas_built = false;
  MomSyclRateWindow solutionRate;
  std::mutex mutex;

  // Select backend record layout and capacity before creating persistent ordered solver state.
  explicit State(const std::string& dev_str)
      : device(get_dev(dev_str)), queue(device, sycl::property_list{sycl::property::queue::in_order{}}),
        shared_io(mom_io_usm_shared(device)), gpu_compact(mom_is_cuda(device) || mom_is_hip(device)),
        slot_capacity(zelhash_configured_slots(device)) {
#if defined(MOM_SYCL_HAS_CUDA)
    // SM 8.6 and 8.9 keep the tiled round 0 and run rounds 1-3 direct: RTX 3060 38.5 -> 40.8 Sol/s, where all four
    // direct rounds lost 15%; RTX 4060 Ti 49.2 -> 55.5 Sol/s, where all four direct rounds gained nothing.
    const int sm = mom::nvidia::compute_capability(device);
    const bool tiled_r0 = sm == 86 || sm == 89;
    cuda_direct = (sm == 120 || tiled_r0) && sycl_local_memory_fits(device, CUDA_DIRECT_MAX_BYTES);
    cuda_tiled_r0 = cuda_direct && tiled_r0;
    // The direct round 1 reads each bucket twice and needs the second read to hit the L2. With one 64-KiB group per SM,
    // the buckets in flight hold SMs x the mean bucket's 16-byte level-1 records; past the L2 (RTX 3060: 28 x 7662 x 16 B
    // = 3.4 MB against 3 MiB) the second read goes back to DRAM, and the tiled round 1, which reads level 1 once and
    // packs level 2 with the same parent tags, takes its place.
    const uint64_t l2 = device.get_info<sycl::info::device::global_mem_cache_size>();
    const uint64_t in_flight = uint64_t{device.get_info<sycl::info::device::max_compute_units>()} *
                               (NUM_ENTRIES / NBUCKETS) * level_u32(1, true) * sizeof(uint32_t);
    cuda_tiled_r1 = cuda_tiled_r0 && l2 && l2 < in_flight;
    packed_l2 = cuda_direct;
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // SM 6.1 packs level 2 in its tiled rounds and runs rounds 0 and 2 in two passes (GTX 1080 Ti, 250 W: 32.20 ->
    // 34.60 Sol/s with the packed level 2, 39.79 with the passes as well; round 1 gained nothing from them). SM 7.0
    // does the same: two Tesla V100 SXM2 16 GB cards at 300 W gained 47.62 -> 61.12 and 47.65 -> 59.67 Sol/s, but a
    // V100S PCIe 32 GB at 250 W lost 13.6% (97.8 -> 84.5). Neither its power cap (the passes drew less power there) nor
    // its 26% more bandwidth explains that card running both MoM and the peer about twice as fast as the SXM2 cards, so
    // the gate follows the SXM2, the common mining part.
    // SM 7.5 packs level 2 in one pass (RTX 2060 SUPER, 175 W: 43.35 -> 44.62 Sol/s, 48.6 -> 47.4 ms per solve at
    // equal yield); with the passes it lost 13%: its 4 MiB L2 already keeps the single pass's appends.
    const int sm = mom_is_cuda(device) ? mom::nvidia::compute_capability(device) : 0;
    packed_l2 = sm == 61 || sm == 70 || sm == 75;
    two_passes = sm == 61 || sm == 70;
#endif
    mom_require_io_usm(device, "zelhash SYCL device does not support required allocations");
  }

  // Drain submitted work before the USM members free their allocations.
  ~State() {
    sycl_cleanup_noexcept("zelhash wait", [&] { queue.wait_and_throw(); });
  }

  // Allocate I/O-placed USM (shared on CPUs and devices without device USM).
  template <typename T> UsmPtr<T> alloc(const size_t n, const char* const failure) {
    return mom_usm_alloc<T>(queue, n, shared_io, failure);
  }

  // Clear layout-specific arenas and recovery scratch so failed construction can be retried cleanly.
  void free_all_arenas() {
    for (auto& arena : level) arena.reset();
    l0_index.reset();
    nslots.reset();
    ref.reset();
    ref_count.reset();
    cand.reset();
    cand_count.reset();
#if defined(MOM_ZELHASH_CUDA_TILES)
    parent_tags.reset();
    parent_snap.reset();
#endif
    arenas_built = false;
  }

  // Lazily allocate the tiny header/test buffers; a failure leaves none of them allocated.
  void ensure_io() {
    if (base_h && base_pending && rows) return;
    // Both the host (base-state write, test-row readback) and the device touch these, so keep them
    // shared even on discrete GPUs.
    constexpr const char* failure = "Can't allocate zelhash I/O buffers";
    auto new_base_h = mom_usm_alloc<uint64_t>(queue, 8, true, failure);
    auto new_base_pending = mom_usm_alloc<uint8_t>(queue, 12, true, failure);
    auto new_rows = mom_usm_alloc<uint8_t>(queue, (size_t)EQUIHASH_TEST_ROWS * HASH_LENGTH, true, failure);
    base_h = std::move(new_base_h);
    base_pending = std::move(new_base_pending);
    rows = std::move(new_rows);
  }

  // Allocate the capacity-selected Wagner levels, per-level counters and bounded recovery output on
  // the first solve; any failure releases every arena so a later solve retries from scratch.
  void ensure_arenas(bool log) {
    if (arenas_built) return;
    const uint64_t t0 = mom_now_ms();
    free_all_arenas();
    try {
      const size_t slots_per_level = (size_t)NBUCKETS * slot_capacity;
      size_t total = 0;
      for (unsigned L = 0; L < NSTORED_LEVELS; ++L) {
#if defined(MOM_ZELHASH_CUDA_TILES)
        // The packed level 2 and its recovery address eight-byte records (layout.inc).
        const size_t lvl_u32 = slots_per_level * (packed_l2 && L == 2u ? 2u : level_u32(L, gpu_compact));
#else
        const size_t lvl_u32 = slots_per_level * level_u32(L, gpu_compact);
#endif
        level[L] = alloc<uint32_t>(lvl_u32, "Can't allocate zelhash level arena");
        total += lvl_u32 * 4;
      }
      if (level_u32(0, gpu_compact) == 4u) {
        l0_index = alloc<uint32_t>(slots_per_level, "Can't allocate zelhash level-0 index arena");
        total += slots_per_level * sizeof(uint32_t);
      }
      constexpr const char* counters = "Can't allocate zelhash counters/candidates";
      nslots = alloc<uint32_t>((size_t)NSTORED_LEVELS * NBUCKETS, counters);
      total += (size_t)NSTORED_LEVELS * NBUCKETS * 4;
      ref = alloc<EqCandidateRef>(CAND_CAP, counters);
      ref_count = mom_usm_alloc<uint32_t>(queue, 1, true, counters);
      cand = alloc<EqCandidate>(CAND_CAP, counters);
      cand_count = mom_usm_alloc<uint32_t>(queue, 1, true, counters); // host reads the count
#if defined(MOM_ZELHASH_CUDA_TILES)
      if (packed_l2) {
        constexpr size_t tag_words = (size_t)NBUCKETS * PARENT_TAG_WORDS;
        constexpr size_t snap_entries = (size_t)PARENT_SNAP_ROWS * NBUCKETS;
        parent_tags = alloc<uint32_t>(tag_words, counters);
        parent_snap = alloc<uint16_t>(snap_entries, counters);
        total += tag_words * sizeof(uint32_t) + snap_entries * sizeof(uint16_t);
      }
#endif
      // Touch the counter array (lazily mapped USM device allocs surface OOM here, not mid-kernel).
      sycl_wait_and_throw(queue.memset(nslots, 0, (size_t)NSTORED_LEVELS * NBUCKETS * sizeof(uint32_t)), device);
      arenas_built = true;
      if (log) {
        std::fprintf(stderr, "zelhash Wagner arenas (~%.1f GiB, %u slots/bucket) allocated (%llu ms)\n",
                     (double)total / (1024.0 * 1024.0 * 1024.0), slot_capacity,
                     (unsigned long long)(mom_now_ms() - t0));
        std::fflush(stderr);
      }
    } catch (...) {
      free_all_arenas();
      throw;
    }
  }
};

// Drain persistent device states during ordered shutdown without propagating cleanup errors.
void zelhash_cleanup_states() noexcept { clearPersistentDeviceStates<State>("zelhash"); }
