// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// PearlHash certificate V4 (FP8) attempts: SYCL operand producers (v4-kernels.inc) and the sm_120a quantizer and
// lottery search (v4-search.cpp). Only an SM 12.0 device that passes the startup known-answer run mines V4; every
// other device throws "PearlHash V4 unsupported: ..." so the miner leaves it out of V4 jobs.
//
// B depends on the parent alone (its key) and on its seed, the first attempt seed after a parent change, so the
// quantized B, its Merkle layers and the F noise lines stay resident while headers change; a header change only
// refreshes A's key, scale tree and the attempt constants. An attempt hashes, noises and quantizes A, then searches.
// Attempts are pipelined one deep: each call enqueues its seed's attempt, then collects the previous one while the
// GPU runs, and an attempt never syncs with the host (its transcript keys come from a device kernel). Collected
// winners go to host threads that replay each one against the host model before building its proof; a later call
// reports the finished claims, so the replay never stalls the GPU.

namespace pearlhash_v4 {

constexpr uint32_t kInputBytes = kHeaderBytes + kParentBytes; // header76 || parent108
constexpr uint32_t kTestRowsA = 256, kTestRowsB = 384;          // the known-answer shape: whole panels and blocks
constexpr size_t kMaxQueuedWinners = 256;                      // winners queued, in replay or replayed but not reported
constexpr auto kDropLogInterval = std::chrono::seconds(30);
// Windowed anchored operands (v4.h): holds columns 0..5887 at a fixed base sign at k 6144 and signs the final 256
// columns in 8-column blocks from row_key, cutting locked 2392 MHz power by 7.5 W vs anchored row-wide signs.
constexpr uint32_t kOperandPattern = kWindowed;

// Host-visible outputs of one in-flight attempt.
struct Slot {
  uint8_t* leaves = nullptr; // A's leaf CVs, or just the last leaf of each row when its prefix is cached
  uint8_t* root = nullptr;   // A's values root
  uint8_t* bound = nullptr;  // the attempt's little-endian bound, read by the device
  SearchResult* result = nullptr;
  uint32_t* bad = nullptr;
  std::optional<sycl::event> done; // engaged while the slot has an uncollected attempt
  uint32_t seed = 0;
};

// What a parent and B seed fix: B's value and scale layers and the F noise lines of A and B.
struct BSide {
  uint32_t seed = 0;
  Hash root{}, seed_key{};
  CVLayers values, scales;
  std::array<std::vector<uint8_t>, 2> lines;
};

// Windowed A changes only in the last KiB of each row (kWindowedSeedCols <= 1024); other depths use row-wide signs.
inline bool reuse_a_prefix(const uint32_t k) {
  static_assert(kWindowedSeedCols <= 1024);
  return kOperandPattern == kWindowed && k == kAnchoredMaxK;
}

// Everything the host replay of one job's attempts reads. Immutable once published, so replay threads share it.
struct Context {
  Job job;
  std::shared_ptr<const BSide> b;
  std::vector<Hash> a_template; // seed-zero leaves under this header's key; per-row tails are replaced on a win
  uint64_t generation = 0; // bumped by every job change; claims of older generations are stale
};

// One collected attempt's winners, queued for the replay.
struct Collected {
  std::shared_ptr<const Context> ctx;
  uint32_t seed = 0;
  Hash root_a{};
  std::vector<Hash> leaves;
  std::vector<std::array<uint32_t, 2>> tiles;
  std::vector<Hash> jackpots;
};

struct ReadyClaim {
  uint64_t generation;
  uint32_t seed;
  PearlHashClaim claim;
};

// The device's leaves of operand `side` under rows [first_row, first_row + rows) match the host plane, so an
// opening built from them proves the root the transcript used.
inline bool leaves_match(const Job& job, const uint32_t seed, const uint32_t side, const CVLayers& layers,
                         const uint32_t first_row, const uint32_t rows) {
  const auto plane = values_plane(job, seed, side);
  const Hash& key = side ? job.key_b : job.key_a;
  const size_t first = size_t(first_row) * job.k / 1024, last = size_t(first_row + rows) * job.k / 1024;
  for (size_t leaf = first; leaf < last; leaf++)
    if (plane.leaf_cv(leaf, key, layers.front().size() == 1) != layers.front()[leaf]) return false;
  return true;
}

// The host replay of one collected attempt: A's root from its leaves, then per winner the jackpot from the host model
// and the leaves its opening uses, then its proof. Throws when the device and the host model disagree.
inline std::vector<ReadyClaim> replay(Collected& c) {
  const Context& x = *c.ctx;
  const Job& job = x.job;
  const CVLayers layers_a = pearlhash_merkle::build_parent_layers(std::move(c.leaves), job.key_a.data());
  if (layers_root(layers_a, job.key_a) != c.root_a)
    throw std::string("PearlHash V4 device A leaves do not match the attempt's root");
  const Seeds seeds = derive_seeds(job, c.root_a, x.b->root);
  std::vector<ReadyClaim> out;
  for (size_t i = 0; i < c.tiles.size(); i++) {
    const uint32_t row = c.tiles[i][0], col = c.tiles[i][1];
    // Validate device coordinates before indexing the captured leaf vectors.
    if (row >= job.m / job.h || col >= job.n / job.w ||
        tile_jackpot(job, seeds, c.seed, x.b->seed, row, col, nullptr, &x.b->lines) != c.jackpots[i] ||
        !leaves_match(job, c.seed, 0, layers_a, row * job.h, job.h) ||
        !leaves_match(job, x.b->seed, 1, x.b->values, col * job.w, job.w))
      throw std::string("PearlHash V4 device winner does not match the host replay");
    ReadyClaim ready{x.generation, c.seed, {}};
    ready.claim.row = int(row), ready.claim.col = int(col);
    std::memcpy(ready.claim.jackpot, c.jackpots[i].data(), 32);
    ready.claim.adjustment_factor = job.h * job.w * job.k;
    ready.claim.proof =
        base64(plain_proof(job, c.seed, x.b->seed, row, col, {&layers_a, &x.b->values, &x.b->scales}));
    out.push_back(std::move(ready));
  }
  return out;
}

struct DeviceState {
  sycl::queue q; // in order: reduce_tree's levels and every attempt step depend on it
  std::mutex mutex;
  bool tested = false;
  std::string reason;
  uint32_t sms = 0; // work-groups of the persistent search
  // The loaded job: B for (parent, n, k, seed_b), A for the header and m.
  std::shared_ptr<const Context> ctx; // null when no job is loaded
  uint64_t generation = 0;
  uint32_t rows_a = 0, rows_b = 0, depth = 0; // allocated shape
  uint8_t *magnitudes = nullptr, *keys = nullptr, *constants = nullptr, *cvs = nullptr, *e = nullptr, *f = nullptr,
          *a = nullptr, *b = nullptr;
  SearchResult* result = nullptr;
  uint32_t* bad = nullptr;
  Slot slots[2];
  uint32_t next_slot = 0;

  // The replay threads and their queues (replay_mutex): collected attempts in, claims out.
  std::mutex replay_mutex;
  std::condition_variable replay_wake;
  std::deque<Collected> queued;
  std::deque<ReadyClaim> ready;
  size_t queued_winners = 0; // winners queued or being replayed
  std::string failure;       // the first replay error, thrown by the next call
  bool stopping = false;
  std::vector<std::thread> workers;
  // Winners not reported, by reason, since the last log line (mutex).
  uint64_t dropped_cap = 0, dropped_backlog = 0, dropped_stale = 0;
  std::chrono::steady_clock::time_point last_drop_log{};
  uint64_t warned_generation = 0;

  explicit DeviceState(const std::string& dev_str) : q(get_dev(dev_str), sycl::property::queue::in_order{}) {
    sms = q.get_device().get_info<sycl::info::device::max_compute_units>();
  }
  ~DeviceState() {
    {
      std::lock_guard<std::mutex> lock(replay_mutex);
      stopping = true;
    }
    replay_wake.notify_all();
    for (std::thread& worker : workers) worker.join();
    release();
  }

  void release() noexcept {
    sycl_cleanup_noexcept("pearlhash v4 queue", [&] { q.wait_and_throw(); });
    for (Slot& slot : slots) slot.done.reset();
    const auto free_buffers = [&](std::initializer_list<void*> buffers) {
      for (void* p : buffers)
        if (p) sycl_cleanup_noexcept("pearlhash v4 free", [&] { sycl::free(p, q); });
    };
    free_buffers({magnitudes, keys, constants, cvs, e, f, a, b, result, bad});
    for (Slot& slot : slots) {
      free_buffers({slot.leaves, slot.root, slot.bound, slot.result, slot.bad});
      slot = Slot{};
    }
    magnitudes = keys = constants = cvs = e = f = a = b = nullptr;
    result = nullptr;
    bad = nullptr;
    rows_a = rows_b = depth = 0;
    ctx.reset();
  }

  template <typename T> T* checked(T* const p) {
    if (!p) throw std::string("PearlHash V4 allocation failed");
    return p;
  }
  template <typename T> T* device(const size_t count) { return checked(sycl::malloc_device<T>(count, q)); }
  template <typename T> T* host(const size_t count) { return checked(sycl::malloc_host<T>(count, q)); }

  void ensure(const uint32_t m, const uint32_t n, const uint32_t k) {
    if (magnitudes && rows_a == m && rows_b == n && depth == k) return;
    release();
    const size_t rows = std::max(m, n), chunks = rows * (k / 1024), leaves_a = size_t(m) * (k / 1024);
    magnitudes = device<uint8_t>(k);
    keys = device<uint8_t>(4 * 32); // key A, key B, a noise-line key, the jackpot key
    constants = device<uint8_t>(kConstBytes);
    cvs = device<uint8_t>(2 * chunks * 32 + 64); // leaves plus reduce_tree's levels (scale planes are 4x smaller)
    e = device<uint8_t>(rows * kRank);
    f = device<uint8_t>(2 * size_t(k) * kRank); // F_A, then F_B
    a = device<uint8_t>(size_t(m) * k);
    b = device<uint8_t>(size_t(n) * k);
    result = device<SearchResult>(1);
    bad = device<uint32_t>(1);
    for (Slot& slot : slots) {
      slot.leaves = host<uint8_t>((reuse_a_prefix(k) ? m : leaves_a) * 32);
      slot.root = host<uint8_t>(32);
      slot.bound = host<uint8_t>(32);
      slot.result = host<SearchResult>(1);
      slot.bad = host<uint32_t>(1);
    }
    rows_a = m, rows_b = n, depth = k;
  }

  // Drop the in-flight attempts' outputs (a job change or a failure); their winners are never reported.
  void drain() {
    q.wait_and_throw();
    for (Slot& slot : slots) slot.done.reset();
  }

  // The Merkle layers over `leaves` leaf CVs at cvs: reduce_tree keeps the complete power-of-two levels on the device
  // when the leaf count allows it, the host finishes the rest, and the device root must match.
  CVLayers device_layers(const size_t leaves, const uint8_t* const key_device, const Hash& key) {
    size_t kept = leaves;
    const size_t at = leaves % 4096 ? reduce_tree(q, cvs, key_device, int(leaves))
                                    : reduce_tree(q, cvs, key_device, int(leaves), true, &kept);
    std::vector<Hash> all(kept);
    Hash root;
    {
      MomSyclHostTransferGuard transfer(q, "pearlhash v4 Merkle readback");
      q.memcpy(all.data(), cvs, kept * 32);
      q.memcpy(root.data(), cvs + at * 32, 32).wait_and_throw();
    }
    CVLayers layers;
    if (kept == leaves) {
      layers.push_back(std::move(all));
    } else {
      for (size_t start = 0, count = leaves; start < kept; start += count, count /= 2) {
        if (!count || count > kept - start) throw std::string("Invalid PearlHash V4 Merkle prefix");
        layers.emplace_back(all.begin() + start, all.begin() + start + count);
      }
    }
    pearlhash_merkle::append_parents(layers, key.data());
    if (layers_root(layers, key) != root) throw std::string("PearlHash V4 device Merkle levels do not match their root");
    return layers;
  }

  // Load B for the input's parent, then A (load_a): B's seed is b_seed.
  void load_b(const uint8_t* const input_bytes, const uint32_t m, const uint32_t n, const uint32_t k,
              const uint32_t b_seed) {
    drain();
    ctx.reset();
    ensure(m, n, k);
    const uint8_t* const parent = input_bytes + kHeaderBytes;
    const Hash key_b = hash_labelled({parent, parent + kParentBytes}, "pearl/v4/FP8/key-B");
    auto side = std::make_shared<BSide>();
    side->seed = b_seed;
    // All local upload and readback storage must outlive a drain on exceptional exit.
    Job job;
    Seeds seeds;
    uint32_t b_bad = 0;
    MomSyclHostTransferGuard transfer(q, "pearlhash v4 B setup");
    q.memcpy(keys + 32, key_b.data(), 32);
    q.memset(bad, 0, sizeof(uint32_t));
    const size_t scale_chunks = size_t(n) * (k / kBlock) * 2 / 1024;
    scale_leaf_cvs(q, scale_chunks, keys + 32, cvs);
    side->scales = device_layers(scale_chunks, keys + 32, key_b);
    const Hash scales_root_b = layers_root(side->scales, key_b);
    job = make_job(input_bytes, parent, m, n, k, kSearchTile, kSearchTile, &scales_root_b, kOperandPattern);
    q.memcpy(magnitudes, job.magnitudes.data(), k);
    leaf_cvs(q, magnitudes, k, b_seed, 1, n, keys + 32, cvs, kOperandPattern);
    side->values = device_layers(size_t(n) * (k / 1024), keys + 32, key_b);
    side->root = layers_root(side->values, key_b);
    // Both B keys survive header changes. A's root is only a placeholder here.
    seeds = derive_seeds(job, side->root, side->root);
    side->seed_key = seeds.seed_b;
    q.memcpy(keys + 64, seeds.line_key_b.data(), 32);
    noise_lines(q, keys + 64, 1, 0, n, e, bad);
    noise_lines(q, keys + 64, 1, 1, k, f + size_t(k) * kRank, bad);
    quantize(q, magnitudes, k, b_seed, 1, n, job.row, e, f + size_t(k) * kRank, b, bad, kOperandPattern, kPanelRowsB);
    noise_lines(q, keys + 64, 0, 1, k, f, bad);
    for (uint32_t s = 0; s < 2; s++) {
      side->lines[s].resize(size_t(k) * kRank);
      q.memcpy(side->lines[s].data(), f + s * size_t(k) * kRank, side->lines[s].size());
    }
    q.memcpy(&b_bad, bad, sizeof(b_bad)).wait_and_throw();
    if (b_bad) throw std::string("PearlHash V4 job B operand is not finite");
    load_a(std::move(job), std::move(side));
  }

  // Publish the new header only after its constants and optional prefix are complete.
  void load_a(Job job, std::shared_ptr<const BSide> side) {
    drain();
    std::array<uint8_t, kConstBytes> c{};
    if (job.p_a.size() != kParamsBytes) throw std::string("PearlHash V4 A parameters have an unexpected size");
    std::memcpy(c.data() + kConstScalesRootA, job.scales_root_a.data(), 32);
    std::memcpy(c.data() + kConstKeyA, job.key_a.data(), 32);
    std::memcpy(c.data() + kConstSeedB, side->seed_key.data(), 32);
    std::memcpy(c.data() + kConstSeedALabelKey, subkey("pearl/v4/FP8/seed-A", nullptr).data(), 32);
    std::memcpy(c.data() + kConstParamsA, job.p_a.data(), kParamsBytes);
    std::memcpy(c.data() + kConstLineLabel, "pearl/v4/FP8/noise-line", kLineLabelBytes);
    std::memcpy(c.data() + kConstJackpotLabel, "pearl/v4/FP8/jackpot", kJackpotLabelBytes);
    auto next = std::make_shared<Context>();
    MomSyclHostTransferGuard transfer(q, "pearlhash v4 A setup");
    q.memcpy(constants, c.data(), kConstBytes);
    q.memcpy(keys, job.key_a.data(), 32).wait_and_throw();
    if (reuse_a_prefix(job.k)) {
      // B has finished with cvs. reduce_tree writes above the leaves, so these prefixes survive every attempt.
      next->a_template.resize(size_t(job.m) * (job.k / 1024));
      leaf_cvs(q, magnitudes, job.k, 0, 0, job.m, keys, cvs, kOperandPattern);
      q.memcpy(next->a_template.data(), cvs, next->a_template.size() * 32).wait_and_throw();
    }
    next->job = std::move(job);
    next->b = std::move(side);
    next->generation = ++generation;
    ctx = std::move(next);
  }

  // Enqueue one attempt with A from `seed` into the next slot; the host may read the slot after slot.done.
  Slot& enqueue(const uint32_t seed, const uint8_t bound_le[32]) {
    const Job& job = ctx->job;
    Slot& slot = slots[next_slot];
    next_slot ^= 1;
    if (slot.done) slot.done->wait_and_throw(); // never reached: the caller collects every attempt first
    slot.seed = seed;
    std::memcpy(slot.bound, bound_le, 32);
    const size_t leaves = size_t(job.m) * (job.k / 1024);
    // The in-order queue finishes the previous search before reusing A; borrow its first 32 * m bytes for the compact
    // host transfer before quantize overwrites them.
    uint8_t* const tails = ctx->a_template.empty() ? nullptr : a;
    leaf_cvs(q, magnitudes, job.k, seed, 0, job.m, keys, cvs, kOperandPattern, tails);
    const size_t at = reduce_tree(q, cvs, keys, int(leaves));
    q.memcpy(slot.leaves, tails ? tails : cvs, (tails ? job.m : leaves) * 32);
    q.memcpy(slot.root, cvs + at * 32, 32);
    attempt_keys(q, constants, cvs + at * 32, keys + 64, keys + 96);
    q.memset(result, 0, sizeof(uint32_t)); // the count; the search writes only the slots it reports
    q.memset(bad, 0, sizeof(uint32_t));
    noise_lines(q, keys + 64, 0, 0, job.m, e, bad);
    quantize(q, magnitudes, job.k, seed, 0, job.m, job.row, e, f, a, bad, kOperandPattern, kPanelRowsA);
    search_panels(q, a, b, job.m, job.n, job.k, keys + 96, slot.bound, result, sms);
    q.memcpy(slot.result, result, sizeof(SearchResult));
    slot.done = q.memcpy(slot.bad, bad, sizeof(uint32_t));
    return slot;
  }

  // A ready claim of a replaced job, or one that the target in `bound` no longer admits (replay_mutex held).
  bool claim_stale(const ReadyClaim& ready_claim, const uint8_t bound[32]) const {
    Hash jackpot;
    std::memcpy(jackpot.data(), ready_claim.claim.jackpot, 32);
    return !ctx || ready_claim.generation != ctx->generation || !jackpot_wins(jackpot, bound, 1, 1, 1);
  }

  // Drop an attempt's winners that the target in `bound` no longer admits; returns how many went.
  static size_t drop_missed(Collected& c, const uint8_t bound[32]) {
    size_t kept = 0;
    for (size_t i = 0; i < c.tiles.size(); i++) {
      if (!jackpot_wins(c.jackpots[i], bound, 1, 1, 1)) continue;
      c.tiles[kept] = c.tiles[i];
      c.jackpots[kept++] = c.jackpots[i];
    }
    const size_t dropped = c.tiles.size() - kept;
    c.tiles.resize(kept);
    c.jackpots.resize(kept);
    return dropped;
  }

  // Queue a collected attempt's winners for the replay threads (started on first use). Stale ready claims, the queued
  // attempts of replaced jobs and winners the current target misses go first: take_claims would drop them unreported,
  // and until then they held the room of live winners.
  void submit(Collected collected, const uint8_t bound[32]) {
    std::lock_guard<std::mutex> lock(replay_mutex);
    if (workers.empty()) {
      const unsigned threads = std::clamp(std::thread::hardware_concurrency() / 4, 1u, 4u);
      for (unsigned i = 0; i < threads; i++) workers.emplace_back([this] { replay_loop(); });
    }
    const size_t ready_before = ready.size();
    ready.erase(std::remove_if(ready.begin(), ready.end(), [&](const ReadyClaim& c) { return claim_stale(c, bound); }),
                ready.end());
    dropped_stale += ready_before - ready.size();
    for (auto attempt = queued.begin(); attempt != queued.end();) {
      const bool live = ctx && attempt->ctx && attempt->ctx->generation == ctx->generation;
      const size_t dropped = live ? drop_missed(*attempt, bound) : attempt->tiles.size();
      queued_winners -= dropped;
      dropped_stale += dropped;
      attempt = live && !attempt->tiles.empty() ? std::next(attempt) : queued.erase(attempt);
    }
    dropped_stale += drop_missed(collected, bound);
    const size_t room = kMaxQueuedWinners - std::min(kMaxQueuedWinners, queued_winners + ready.size());
    if (collected.tiles.size() > room) {
      dropped_backlog += collected.tiles.size() - room;
      collected.tiles.resize(room);
      collected.jackpots.resize(room);
    }
    if (collected.tiles.empty()) return;
    queued_winners += collected.tiles.size();
    queued.push_back(std::move(collected));
    replay_wake.notify_one();
  }

  void replay_loop() {
    std::unique_lock<std::mutex> lock(replay_mutex);
    for (;;) {
      replay_wake.wait(lock, [&] { return stopping || !queued.empty(); });
      if (stopping) return;
      Collected c = std::move(queued.front());
      queued.pop_front();
      lock.unlock();
      std::vector<ReadyClaim> claims;
      std::string error;
      try {
        claims = replay(c);
      } catch (const std::string& e) { error = e; } catch (const std::exception& e) {
        error = std::string("PearlHash V4 replay failed: ") + e.what();
      }
      lock.lock();
      queued_winners -= c.tiles.size();
      if (!error.empty() && failure.empty()) failure = error;
      for (ReadyClaim& claim : claims) ready.push_back(std::move(claim));
    }
  }

  // Up to `max` finished claims of one attempt of the current job that still win under `bound`; older ones are
  // dropped as stale. A call reports a single attempt because its results share one seed.
  int take_claims(const uint8_t bound[32], PearlHashClaim* const out, const int max, uint32_t* const seed) {
    std::lock_guard<std::mutex> lock(replay_mutex);
    if (!failure.empty()) throw std::exchange(failure, std::string{});
    int taken = 0;
    while (taken < max && !ready.empty()) {
      ReadyClaim& front = ready.front();
      if (taken && front.seed != *seed) break;
      if (claim_stale(front, bound)) {
        dropped_stale++; // a replaced job, or a target that moved since the attempt
      } else {
        if (!taken) *seed = front.seed;
        out[taken++] = std::move(front.claim);
      }
      ready.pop_front();
    }
    return taken;
  }

  // One stderr line per interval while winners are being dropped, by reason.
  void log_drops() {
    std::lock_guard<std::mutex> lock(replay_mutex);
    const auto now = std::chrono::steady_clock::now();
    if (!(dropped_cap + dropped_backlog + dropped_stale) || now - last_drop_log < kDropLogInterval) return;
    std::fprintf(stderr,
                 "PearlHash V4: winners not reported: %llu over the per-attempt cap of %u, %llu behind the host "
                 "replay, %llu from replaced jobs or moved targets\n",
                 (unsigned long long)dropped_cap, kMaxWinners, (unsigned long long)dropped_backlog,
                 (unsigned long long)dropped_stale);
    dropped_cap = dropped_backlog = dropped_stale = 0;
    last_drop_log = now;
  }
};

// The SM 12.0 property gate: the a-suffixed MMA runs on exactly this compute capability.
inline bool device_supported(const sycl::device& device, std::string* const reason) {
  if (!search_built()) return *reason = "this worker has no sm_120a FP8 search", false;
  if (!mom_is_cuda(device)) return *reason = "no bit-exact FP8 route on this device", false;
  if (mom::nvidia::compute_capability(device) != 120)
    return *reason = "the FP8 search needs an SM 12.0 GPU", false;
  return true;
}

// Expected winning tiles per attempt: tiles * bound / 2^256.
inline double expected_winners(const Job& job, const uint8_t bound[32]) {
  double value = 0;
  for (int i = 31; i >= 0; i--) value = value * 256.0 + bound[i];
  return double(job.m / job.h) * double(job.n / job.w) * std::ldexp(value, -256);
}

// One 256x384xk attempt where every tile must win: both roots, every quantized code and the first recorded winners
// must match the host model bit for bit. It covers the producers, the MMA noise, the device keys, the MMA chain, the
// fold and the ticket.
inline bool known_answer_depth(DeviceState& st, const uint32_t k) {
  uint8_t input[kInputBytes];
  for (uint32_t i = 0; i < kInputBytes; i++) input[i] = uint8_t(i * 29 + 7);
  constexpr uint32_t seed_a = 0x51ed2701u, b_seed = 0x0badf00du;
  st.load_b(input, kTestRowsA, kTestRowsB, k, b_seed);
  uint8_t bound[32];
  std::memset(bound, 0xff, 32);
  Slot& slot = st.enqueue(seed_a, bound);
  slot.done->wait_and_throw();
  slot.done.reset();
  const Context& x = *st.ctx;
  Hash root_a;
  std::memcpy(root_a.data(), slot.root, 32);
  const uint32_t tiles = (kTestRowsA / kSearchTile) * (kTestRowsB / kSearchTile);
  const Seeds seeds = derive_seeds(x.job, root_a, x.b->root);
  // Every code of both quantized operands (in the search's layout), then the first eight winners' jackpots.
  bool ok = x.b->root == values_root(x.job, b_seed, 1) && root_a == values_root(x.job, seed_a, 0) &&
            x.job.scales_root_b == layers_root(plane_layers(scale_plane(kTestRowsB, k), x.job.key_b), x.job.key_b) &&
            !*slot.bad && slot.result->count == tiles;
  for (uint32_t side = 0; ok && side < 2; side++) {
    const uint32_t rows = side ? kTestRowsB : kTestRowsA, panel_rows = side ? kPanelRowsB : kPanelRowsA;
    std::vector<uint8_t> device(size_t(rows) * k);
    {
      MomSyclHostTransferGuard transfer(st.q, "pearlhash v4 known-answer readback");
      st.q.memcpy(device.data(), side ? st.b : st.a, device.size()).wait_and_throw();
    }
    const auto codes = quantized_rows(x.job, seeds, side ? b_seed : seed_a, side, 0, rows, &x.b->lines[side]);
    for (uint32_t r = 0; ok && r < rows; r++)
      for (uint32_t j = 0; ok && j < k; j++)
        ok = codes[size_t(r) * k + j] == device[panel_offset(r, j, k, panel_rows)];
  }
  for (uint32_t i = 0; ok && i < 8; i++) {
    const Hash expected = tile_jackpot(x.job, seeds, seed_a, b_seed, slot.result->tiles[i][0],
                                       slot.result->tiles[i][1], nullptr, &x.b->lines);
    ok = !std::memcmp(slot.result->jackpots[i], expected.data(), 32);
  }
  st.ctx.reset(); // never mine on the test job
  return ok;
}

inline bool known_answer(DeviceState& st) {
  return known_answer_depth(st, 1024) && known_answer_depth(st, kAnchoredMaxK);
}

// Certificate V4 counterpart of pearlhash(): enqueue the attempt for seed = *pseed, collect the previous attempt for
// the replay threads, and report up to kPearlhashWinners replayed claims of one attempt (each with its own jackpot and
// proof; *pseed becomes that attempt's seed). input = header76 || parent108.
inline int mine(const uint8_t* const input, const unsigned input_size, uint64_t* const pseed,
                const uint8_t* const target, const uint8_t* const base_target, const unsigned m, const unsigned n,
                const unsigned k, const unsigned rank, const std::string& dev_str) {
  if (input_size != kInputBytes) throw std::string("PearlHash V4 input must be the 76-byte header and its parent");
  if (!target && !base_target) throw std::string("PearlHash V4 target is required");
  if (!mom::job_boundary::valid_pearlhash_v4_shape(m, n, k, rank))
    throw std::string("Invalid PearlHash V4 M/N/K/rank profile");
  // The jackpot policy admits the anchored operands only at these depths (v4.h); the known-answer run covers k 1024 and k 6144.
  if (k < kAnchoredMinK || k > kAnchoredMaxK) throw std::string("PearlHash V4 depth is outside the anchored range");
  DeviceState& st = persistentDeviceState<DeviceState>(dev_str);
  std::lock_guard<std::mutex> lock(st.mutex);
  if (!st.tested) {
    if (device_supported(st.q.get_device(), &st.reason)) {
      try {
        if (!known_answer(st)) st.reason = "the FP8 known-answer run did not match";
      } catch (const std::string& error) { st.reason = "the FP8 known-answer run failed: " + error; }
    }
    st.tested = true;
  }
  if (!st.reason.empty()) throw std::string("PearlHash V4 unsupported: ") + st.reason;

  const uint32_t seed = static_cast<uint32_t>(*pseed);
  // A new parent or shape reloads B (seeded by this attempt); a new header reloads A only. Either drops the in-flight
  // attempt and makes unreported claims stale: their winners belong to the old job.
  const bool same_b = st.ctx && st.rows_a == m && st.rows_b == n && st.depth == k &&
                      !std::memcmp(st.ctx->job.parent.data(), input + kHeaderBytes, kParentBytes);
  try {
    if (!same_b)
      st.load_b(input, m, n, k, seed);
    else if (std::memcmp(st.ctx->job.header.data(), input, kHeaderBytes))
      st.load_a(make_job(input, input + kHeaderBytes, m, n, k, kSearchTile, kSearchTile,
                         &st.ctx->job.scales_root_b, kOperandPattern), st.ctx->b);
  } catch (...) {
    st.ctx.reset();
    throw;
  }
  // The V3 helper with rank 128 scales by rows * columns * k, V4's h * w * k credit; it saturates at U256::MAX.
  uint8_t bound[32];
  if (!pearlhash_search_target_le(target, base_target, kSearchTile, kSearchTile, k, 128, bound))
    throw std::string("PearlHash V4 target scaling failed");
  if (st.warned_generation != st.ctx->generation) {
    st.warned_generation = st.ctx->generation;
    const double expected = expected_winners(st.ctx->job, bound);
    if (expected > kMaxWinners / 8)
      std::fprintf(stderr, "PearlHash V4: the share target gives about %.0f winners per attempt (cap %u)\n", expected,
                   kMaxWinners);
  }
  Slot& previous = st.slots[st.next_slot ^ 1];
  try {
    st.enqueue(seed, bound);
  } catch (...) {
    sycl_cleanup_noexcept("pearlhash v4 drain", [&] { st.drain(); });
    throw;
  }
  if (previous.done) {
    previous.done->wait_and_throw();
    previous.done.reset();
    const uint32_t count = previous.result->count, stored = std::min(count, kMaxWinners);
    if (!*previous.bad && stored) { // a bad flag: the protocol rejects that attempt's A operand
      Collected c;
      c.ctx = st.ctx;
      c.seed = previous.seed;
      std::memcpy(c.root_a.data(), previous.root, 32);
      if (c.ctx->a_template.empty()) {
        c.leaves.resize(size_t(m) * (k / 1024));
        std::memcpy(c.leaves.data(), previous.leaves, c.leaves.size() * 32);
      } else {
        c.leaves = c.ctx->a_template;
        for (size_t row = 0; row < m; row++)
          std::memcpy(c.leaves[(row + 1) * (k / 1024) - 1].data(), previous.leaves + row * 32, 32);
      }
      c.tiles.resize(stored);
      c.jackpots.resize(stored);
      for (uint32_t i = 0; i < stored; i++) {
        std::copy_n(previous.result->tiles[i], 2, c.tiles[i].begin());
        std::memcpy(c.jackpots[i].data(), previous.result->jackpots[i], 32);
      }
      {
        std::lock_guard<std::mutex> drops(st.replay_mutex);
        st.dropped_cap += count - stored;
      }
      st.submit(std::move(c), bound);
    }
  }
  uint32_t claim_seed = seed;
  const int winners = st.take_claims(bound, g_pf.claims, kPearlhashWinners, &claim_seed);
  st.log_drops();
  *pseed = claim_seed;
  g_pf.seed = claim_seed, g_pf.b_seed = st.ctx->b->seed;
  g_pf.count = winners;
  return winners;
}

} // namespace pearlhash_v4
