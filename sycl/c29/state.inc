
// Cuckaroo Cycle algorithm constants and fixed kernel sizing. Buffer A holds every edge after seeding and buffer B the
// 63% that survive the first trim round. Paired stores (see seed.inc) leave holes: up to 3.3% more slots than edges
// after seeding, which A's 5.5% spare covers, and 5.6% more after a paired first round, for which B needs
// DUCK_SIZE_B_PAIRED rather than DUCK_SIZE_B units per bucket.
const constexpr uint64_t DUCK_SIZE_A = 131, DUCK_SIZE_B = 83, DUCK_SIZE_B_PAIRED = 88, MAX_INITIAL_INDEX_SIZE = 65536;

const constexpr uint64_t BUFFER_SIZE_A1 = DUCK_SIZE_A * 1024 * (4096 - 128) * 2,
                         BUFFER_SIZE_A2 = DUCK_SIZE_A * 1024 * 256 * 2;

const constexpr uint32_t COMPUTE_THREADS = 1024, PORTABLE_TRIMMING_ROUNDS = 80, INTEL_TRIMMING_ROUNDS = 42,
                         BATTLEMAGE_TRIMMING_ROUNDS = 12, BATTLEMAGE_BUSY_HOST_TRIMMING_ROUNDS = 20,
                         EDGE_BLOCK_SIZE = 64, EDGE_BITS = mom_c29::kEdgeBits;
#ifdef MOM_C29_INTEL
const constexpr uint32_t MAX_TRIMMED_EDGE_COUNT = 512 * COMPUTE_THREADS, DEFAULT_SEED_BLOCKS = 4,
                         DEFAULT_SEED_LOCAL_SIZE = 256;
#elif defined(MOM_SYCL_HAS_HIP)
// AMD pairs seed edges best in larger work groups (see seed.inc).
const constexpr uint32_t MAX_TRIMMED_EDGE_COUNT = 128 * COMPUTE_THREADS, DEFAULT_SEED_BLOCKS = 16,
                         DEFAULT_SEED_LOCAL_SIZE = 256;
#else
const constexpr uint32_t MAX_TRIMMED_EDGE_COUNT = 128 * COMPUTE_THREADS, DEFAULT_SEED_BLOCKS = 16,
                         DEFAULT_SEED_LOCAL_SIZE = 128;
#endif

// Trimming uses fixed-capacity GPU buckets and a bounded host handoff. An overfull bucket or final
// handoff discards excess edges, which can make this nonce miss a cycle but cannot fabricate one:
// recovery accepts only edges regenerated from the nonce. Raising these limits is therefore a
// measured memory/performance trade-off, not a correctness fallback to add to the mining hot path.
const constexpr uint32_t EDGE_BLOCK_MASK = EDGE_BLOCK_SIZE - 1, NUM_EDGES = mom_c29::kNumEdges,
                         EDGE_MASK = NUM_EDGES - 1;

enum class C29ProfileMode { disabled, host, device };

// Sample once: "host" measures submission/readback without changing queue properties or retaining
// device events. Other nonzero values preserve the existing GPU-timestamp diagnostic mode.
static C29ProfileMode c29_profile_mode() {
  static const C29ProfileMode v = []() {
    const char* e = std::getenv("MOM_C29_PROFILE");
    if (!e || !e[0] || e[0] == '0') return C29ProfileMode::disabled;
    return std::strcmp(e, "host") == 0 ? C29ProfileMode::host : C29ProfileMode::device;
  }();
  return v;
}

// Bound diagnostic graph sampling; explicit zero means unlimited profiling.
static uint32_t c29_profile_limit() {
  static const uint32_t v = []() {
    unsigned long parsed = 0;
    if (!mom_parse_env_ulong("MOM_C29_PROFILE_LIMIT", parsed) || parsed > std::numeric_limits<uint32_t>::max())
      return 1u;
    return parsed == 0 ? UINT32_MAX : static_cast<uint32_t>(parsed);
  }();
  return v;
}

// Restrict the seed workgroup override to the kernel's supported launch sizes.
uint32_t c29_seed_local_size() {
  static const uint32_t v = []() {
    uint32_t r = DEFAULT_SEED_LOCAL_SIZE;
    mom_parse_env_u32("MOM_C29_SEED_LOCAL_SIZE", r);
    return (r == 64u || r == 128u || r == 256u) ? r : DEFAULT_SEED_LOCAL_SIZE;
  }();
  return v;
}

// Restrict per-item seed work to the supported divisors of the edge space.
uint32_t c29_seed_blocks_per_item() {
  static const uint32_t v = []() {
    uint32_t r = DEFAULT_SEED_BLOCKS;
    mom_parse_env_u32("MOM_C29_SEED_BLOCKS", r);
    return (r == 4u || r == 8u || r == 16u || r == 32u) ? r : DEFAULT_SEED_BLOCKS;
  }();
  return v;
}

#ifdef MOM_C29_INTEL
// Tile shift of the seed arenas (see seed.inc): Linux Alchemist's default, or the diagnostic MOM_C29_SEED_TILE (0:
// bucket-major; larger tiles than 2^10 slots would leave a bucket fewer slots than it fills).
static uint32_t c29_seed_tile_shift(const sycl::device& device) {
  static const uint32_t requested = []() {
    uint32_t r = UINT32_MAX;
    mom_parse_env_u32("MOM_C29_SEED_TILE", r);
    return r;
  }();
  return requested <= 10u ? requested : mom_is_linux_alchemist(device) ? 9u : 0u;
}

// Arena slot of a seed bucket's `index`-th edge where the arena's `buckets` buckets interleave in tiles of
// 2^tile_shift slots: each bucket's next tile follows every bucket's current one.
inline uint32_t c29_tile_slot(const uint32_t bucket, const uint32_t index, const uint32_t buckets,
                              const uint32_t tile_shift) {
  return (((index >> tile_shift) * buckets + bucket) << tile_shift) | (index & ((1u << tile_shift) - 1u));
}
#endif

#ifdef MOM_C29_CUDA_PAIRS
// Interleave full 64-slot tiles within one arena. Its last row packs the even-sized remainders
// bucket-major, so no aligned pair straddles a tile and no capacity is lost to padding.
inline uint32_t c29_pair_slot(const uint32_t bucket, const uint32_t index, const uint32_t buckets,
                              const uint32_t pitch) {
  const uint32_t full = pitch & ~63u;
  if (index >= full) return full * buckets + bucket * (pitch - full) + (index - full);
  return (index & ~63u) * buckets + bucket * 64u + (index & 63u);
}
#endif

// Trim-pair count for the device: Intel uses the shallower 42-pair depth. Battlemage trims 12 pairs while the host keeps
// up with the cycle searches, 20 while one earlier search is behind and 42 while two or more are (see c29.cpp notes).
static uint32_t c29_trim_rounds(const sycl::device& device, const size_t searches_behind) {
#ifdef MOM_C29_INTEL
  // The combined DPC++ artifact also contains a CUDA image; keep its established trim depth.
  if (mom_is_cuda(device)) return PORTABLE_TRIMMING_ROUNDS;
  if (!mom_is_bmg_g21(device) || searches_behind > 1) return INTEL_TRIMMING_ROUNDS;
  return searches_behind ? BATTLEMAGE_BUSY_HOST_TRIMMING_ROUNDS : BATTLEMAGE_TRIMMING_ROUNDS;
#else
  (void)device;
  (void)searches_behind;
  return PORTABLE_TRIMMING_ROUNDS;
#endif
}

// Capacity of the host handoff in edges. After its 12 pairs Battlemage hands over about 2.5 M edges (20 MiB), which the
// host leaf-peel (cycle.h) reduces to the 2-core; 4 M fit.
static uint32_t c29_max_trimmed_edges(const sycl::device& device) {
  return mom_is_bmg_g21(device) ? 4096 * COMPUTE_THREADS : MAX_TRIMMED_EDGE_COUNT;
}

struct C29ProfileEvent {
  const char* name;
  sycl::event event;
};

struct C29Profile {
  bool enabled;
  uint64_t start_us, last_us;
  std::vector<C29ProfileEvent> events;
  // Sample a bounded number of graphs across callers; profiling never changes graph parameters.
  C29Profile(const unsigned job_ref, const uint64_t nonce, const unsigned proof_size, const sycl::device& device,
             const uint32_t trim_rounds)
      : enabled(false), start_us(mom_now_us()), last_us(start_us) {
    static std::atomic<uint32_t> profiled_graphs{0};
    enabled = c29_profile_mode() != C29ProfileMode::disabled &&
              profiled_graphs.fetch_add(1, std::memory_order_relaxed) < c29_profile_limit();
    if (!enabled) return;

    std::printf("[c29-profile] graph start job=%u nonce=%llu proof=%u device=\"%s\" platform=\"%s\" "
                "trim_rounds=%u compute_threads=%u seed_local=%u seed_blocks=%u\n",
                job_ref, static_cast<unsigned long long>(nonce), proof_size,
                device.get_info<sycl::info::device::name>().c_str(),
                device.get_platform().get_info<sycl::info::platform::name>().c_str(), trim_rounds,
                COMPUTE_THREADS, c29_seed_local_size(), c29_seed_blocks_per_item());
  }

  // Measure host progress since the prior mark, independently of device event timings.
  void mark(const char* name) {
    if (!enabled) return;

    const uint64_t now_us = mom_now_us();
    std::printf("[c29-profile] host %-28s %.3f ms\n", name, (now_us - last_us) / 1000.0);
    last_us = now_us;
  }

  void add_event(const char* name, const sycl::event& event) {
    if (enabled && c29_profile_mode() == C29ProfileMode::device) events.push_back({name, event});
  }

  // Read completed profiling events; unsupported runtime timestamps remain diagnostic failures only.
  void print_events() {
    if (!enabled || c29_profile_mode() != C29ProfileMode::device) return;

    double total_ms = 0.0;

    for (const C29ProfileEvent& entry : events) {
      try {
        const double ms = mom_event_ms(entry.event);
        total_ms += ms;
        std::printf("[c29-profile] device %-26s %.3f ms\n", entry.name, ms);
      } catch (const sycl::exception& e) {
        std::printf("[c29-profile] device %-26s unavailable: %s\n", entry.name, e.what());
      }
    }
    std::printf("[c29-profile] device total                    %.3f ms\n", total_ms);
  }

  // Report end-to-end host time, the bounded host handoff size and an order-independent digest of its edges, by which
  // two layouts or builds compare graph by graph (the same nonce leaves the same survivors).
  void finish(const std::vector<sycl::uint2>& trimmed_edges) {
    if (!enabled) return;

    // Order-independent digest of the trimmed edges: equal survivor multisets print equal values.
    uint64_t survivors = 0;
    for (const sycl::uint2& edge : trimmed_edges) {
      const uint64_t mixed = (static_cast<uint64_t>(edge.y()) << 32 | edge.x()) * 0x9e3779b97f4a7c15ull;
      survivors += mixed ^ (mixed >> 29);
    }
    const uint64_t now_us = mom_now_us();
    std::printf("[c29-profile] graph end trimmed=%zu survivors=%016llx host_total=%.3f ms\n", trimmed_edges.size(),
                static_cast<unsigned long long>(survivors), (now_us - start_us) / 1000.0);
  }
};

// Buffer B units per bucket. Only a CUDA device pairs the first trim round (see seed.inc), and only one with memory
// beyond the documented 8 GiB minimum is given the 160 MiB that the pairs' holes take.
static uint64_t c29_duck_size_b(const sycl::device& device) {
  return mom_is_cuda(device) && device.get_info<sycl::info::device::global_mem_size>() >= (9ull << 30)
             ? DUCK_SIZE_B_PAIRED
             : DUCK_SIZE_B;
}

struct C29Buffers {
  explicit C29Buffers(const sycl::device& device)
      : buffer_b{sycl::range<1>{c29_duck_size_b(device) * 1024 * 4096 * 2}},
        buffer_trimmed_edges_u2{sycl::range<1>{c29_max_trimmed_edges(device)}} {}

  sycl::buffer<uint32_t, 1> buffer_a1{sycl::range<1>{BUFFER_SIZE_A1}};
  sycl::buffer<uint32_t, 1> buffer_a2{sycl::range<1>{BUFFER_SIZE_A2}};
  sycl::buffer<uint32_t, 1> buffer_b;
  sycl::buffer<uint32_t, 1> buffer_i1{sycl::range<1>{MAX_INITIAL_INDEX_SIZE}};
  sycl::buffer<uint32_t, 1> buffer_i2{sycl::range<1>{MAX_INITIAL_INDEX_SIZE}};
  sycl::buffer<uint32_t, 1> buffer_trimmed_edge_count{sycl::range<1>{1}};
  sycl::buffer<sycl::uint2, 1> buffer_trimmed_edges_u2;
};

using C29GlobalAtomicRef = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                            sycl::access::address_space::global_space>;

template <typename Accessor> inline C29GlobalAtomicRef c29_global_atomic(const Accessor& accessor, const size_t index) {
  auto pointer = accessor.template get_multi_ptr<sycl::access::decorated::yes>();
  return C29GlobalAtomicRef{pointer[index]};
}

struct C29QueuedSolution {
  std::vector<sycl::uint2> edges;
  uint64_t seed[4];
  unsigned job_ref;
  uint64_t nonce;
};

struct C29ResultState {
  std::mutex mutex;
  std::vector<C29QueuedSolution> solutions;
  std::map<unsigned, uint32_t> running_searches;
  unsigned active_job_ref = 0;
  // Working memory of the host leaf-peel, kept by finished searches for the next ones: one per search that ran at once.
  std::vector<std::unique_ptr<mom_c29::PeelScratch>> peel_scratch;
};

#if defined(_WIN32) && defined(MOM_SYCL_HAS_HIP)
// Windows can put part of the graph buffers into shared GPU memory (system RAM) when the commit limit, RAM plus page
// file, is nearly reached. Nothing fails: on an RX 9060 XT one 2.7 GiB buffer there turned 7.4 g/s into 0.10 g/s, with
// 2,669 MiB of this process in the shared segment against 13 MiB in a normal run. Checked after the first graph, when
// every buffer has been used, and now and then afterwards because Windows may demote a buffer later. A test or
// benchmark fails; mining warns once.
inline void c29_check_gpu_memory_placement() {
  static std::atomic<uint32_t> graphs{0};
  static std::atomic<bool> warned{false};
  if (graphs.fetch_add(1, std::memory_order_relaxed) % 64 != 0) return;
  constexpr uint64_t tolerated = 256ull << 20; // drivers keep a few MiB there in normal runs
  const MomGpuMemoryUse use = mom_windows_gpu_memory_use(0x1002);
  if (!use.valid || use.shared < tolerated) return;
  const std::string message =
      "c29: Windows placed " + std::to_string(use.shared >> 20) +
      " MiB of the GPU buffers in shared (system) memory instead of video memory, so hashing runs "
      "at a small fraction of the card's speed. This happens when the commit limit (RAM plus page "
      "file) is nearly reached: free memory or enlarge the page file, then restart.";
  if (mom_strict_device_checks()) throw message;
  if (!warned.exchange(true)) std::fprintf(stderr, "WARNING: %s\n", message.c_str());
}
#endif

struct C29SearchCompletionGuard {
  std::shared_ptr<C29ResultState> result_state;
  unsigned job_ref;

  // Count a graph as a running search from its submission; transferred ownership decrements it on every exit.
  C29SearchCompletionGuard(std::shared_ptr<C29ResultState> state, const unsigned ref)
      : result_state(std::move(state)), job_ref(ref) {
    std::lock_guard<std::mutex> lock(result_state->mutex);
    ++result_state->running_searches[job_ref];
  }

  C29SearchCompletionGuard(const C29SearchCompletionGuard&) = delete;
  C29SearchCompletionGuard& operator=(const C29SearchCompletionGuard&) = delete;
  C29SearchCompletionGuard(C29SearchCompletionGuard&& other) noexcept
      : result_state(std::move(other.result_state)), job_ref(other.job_ref) {}

  // Release this job's running count without disturbing searches belonging to other jobs.
  ~C29SearchCompletionGuard() noexcept {
    if (!result_state) return;

    std::lock_guard<std::mutex> lock(result_state->mutex);
    const auto it = result_state->running_searches.find(job_ref);
    if (it == result_state->running_searches.end()) return;
    if (it->second > 1) --it->second;
    else result_state->running_searches.erase(it);
  }
};

// A host slot for one graph's trimmed edges. C29State alternates two of them, so the host reads one graph's edges
// while the next graph trims toward the other slot. A device without host USM (some generic OpenCL drivers) gets
// empty slots and reads each graph through c29_read_buffer() before it queues the next one.
struct C29HostOutput {
  UsmPtr<uint32_t> count;
  UsmPtr<sycl::uint2> edges;
};

// A graph whose kernels are queued: `done` completes when its trimmed edges are in host slot `slot`, or, without host
// slots, in C29Buffers.
struct C29PendingGraph {
  sycl::event done;
  unsigned slot;
  uint64_t seed[4];
  unsigned job_ref;
  uint64_t nonce;
  C29Profile profile;
  C29SearchCompletionGuard completion_guard;
};

struct C29State {
  sycl::device device;
  sycl::queue queue;
  C29Buffers buffers;
  C29HostOutput outputs[2];
  std::shared_ptr<C29ResultState> result_state;
  std::vector<std::future<void>> search_futures;
  // The previous graph, still trimming on the device while the host submits the next one (see c29()).
  std::optional<C29PendingGraph> pending;
  // Battlemage copies each graph's handoff to its host slot on this second queue (see trim.inc); empty elsewhere.
  std::optional<sycl::queue> publish_queue;
  unsigned next_slot = 0;
  // Serialize graph submission and buffer readback; an in-order queue does not serialize host callers.
  std::mutex mutex;

  // Bind buffers and results to one ordered device queue, enabling timestamps only on diagnostic runs.
  explicit C29State(const std::string& dev_str)
      : device(get_dev(dev_str)), queue(device, mom_sycl_async_rethrow("c29"),
                                        mom_in_order_properties(c29_profile_mode() == C29ProfileMode::device)),
        buffers(device) {
    result_state = std::make_shared<C29ResultState>();
    if (!device.has(sycl::aspect::usm_host_allocations)) return;
    for (C29HostOutput& output : outputs) {
      output.count = UsmPtr<uint32_t>(sycl::malloc_host<uint32_t>(1, queue), queue);
      output.edges = UsmPtr<sycl::uint2>(sycl::malloc_host<sycl::uint2>(c29_max_trimmed_edges(device), queue), queue);
      if (!output.count || !output.edges) throw std::string("c29 host output allocation failed");
    }
    if (mom_is_bmg_g21(device))
      publish_queue.emplace(queue.get_context(), device, mom_sycl_async_rethrow("c29"), sycl::property::queue::in_order{});
  }

  // Drain graph submissions before buffer destruction and join owned host searches before the
  // SYCL runtime can unload underneath their result-state owner.
  ~C29State() {
    sycl_cleanup_noexcept("c29", [&] {
      queue.wait_and_throw();
      if (publish_queue) publish_queue->wait_and_throw();
    });
    search_futures.clear();
  }
};

// Destroy persistent device states through the ordered cleanup path without throwing at shutdown.
void c29_cleanup_states() noexcept { clearPersistentDeviceStates<C29State>("c29"); }

template <typename T>
// Copy only the requested prefix through the queue, then wait before host consumption.
static void c29_read_buffer(sycl::queue& queue, sycl::buffer<T, 1>& buffer, T* const dest, const size_t count) {
  if (count == 0) return;

  // A failed device query must not strand an accepted copy into caller-owned memory.
  const sycl::device device = queue.get_device();
  MomSyclHostTransferGuard host_transfers(queue, "c29 buffer readback");
  const sycl::event event = queue.submit([&](sycl::handler& handler) {
    sycl::accessor accessor{buffer, handler, sycl::range<1>{count}, sycl::id<1>{0}, sycl::read_only};
    handler.copy(accessor, dest);
  });
  sycl_wait_and_throw(event, device);
}

// Device-profile diagnostic: the fullest bucket of a stage, the edges that found no slot and the slots taken (edges and
// the paired stores' holes). It waits for the stage.
static void c29_profile_fill(const char* stage, const C29Profile& profile, sycl::queue& queue,
                             sycl::buffer<uint32_t, 1>& counters, const uint32_t buckets, const uint32_t stride,
                             const uint32_t capacity) {
  if (!profile.enabled || c29_profile_mode() != C29ProfileMode::device) return;
  std::vector<uint32_t> fill(static_cast<size_t>(buckets) * stride);
  c29_read_buffer(queue, counters, fill.data(), fill.size());
  uint32_t fullest = 0, overfull = 0;
  uint64_t lost = 0, slots = 0;
  for (size_t bucket = 0; bucket < buckets; bucket++) {
    const uint32_t edges = fill[bucket * stride];
    fullest = std::max(fullest, edges);
    slots += edges;
    if (edges > capacity) overfull++, lost += edges - capacity;
  }
  std::printf("[c29-profile] %s buckets fullest=%u capacity=%u overfull=%u lost=%llu slots=%llu\n", stage, fullest,
              capacity, overfull, static_cast<unsigned long long>(lost), static_cast<unsigned long long>(slots));
}

// Publish the active job and discard stale queued proofs while holding the result mutex.
static void c29_activate_job(const std::shared_ptr<C29ResultState>& result_state, const unsigned job_ref) {
  std::lock_guard<std::mutex> lock(result_state->mutex);
  if (result_state->active_job_ref == job_ref) return;

  result_state->active_job_ref = job_ref;
  // Keep owned host searches isolated to the device's current job.
  for (auto it = result_state->solutions.begin(); it != result_state->solutions.end();) {
    if (it->job_ref != job_ref) it = result_state->solutions.erase(it);
    else ++it;
  }
}
