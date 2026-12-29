struct LoopStats {
  uint64_t window_start = 0, dispatch = 0, msg = 0, post = 0, iters = 0, jobs = 0, max_msg = 0, max_post = 0,
           dispatch_end = 0;
  uint64_t c29_input_graphs = 0, c29_empty_polls = 0, c29_proofs = 0, c29_drained = 0, c29_other = 0;
  double cpu_start = -1.0;

  // C29 result zero means either a nonempty graph start or an empty-input active-search poll.
  void record_c29(const unsigned input_len, const int result) noexcept {
    if (result == 0) {
      ++(input_len ? c29_input_graphs : c29_empty_polls);
    } else if (result == 1) {
      ++c29_proofs;
    } else if (result == -1) {
      ++c29_drained;
    } else {
      ++c29_other;
    }
  }

  bool has_c29_activity() const noexcept {
    return c29_input_graphs || c29_empty_polls || c29_proofs || c29_drained || c29_other;
  }
};

static uint64_t loop_now_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

static double loop_cpu_seconds() {
#if defined(_WIN32)
  // MSVC clock() is elapsed wall time. Sum every thread's kernel and user time so the worker's
  // aggregate process load remains comparable with POSIX clock(), including values above 100%.
  FILETIME creation_time{}, exit_time{}, kernel_time{}, user_time{};
  if (!GetProcessTimes(GetCurrentProcess(), &creation_time, &exit_time, &kernel_time, &user_time)) return -1.0;
  const auto ticks = [](FILETIME t) { return (uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
  return static_cast<double>(ticks(kernel_time) + ticks(user_time)) / 10000000.0;
#else
  const std::clock_t value = std::clock();
  if (value == static_cast<std::clock_t>(-1)) return -1.0;
  return static_cast<double>(value) / static_cast<double>(CLOCKS_PER_SEC);
#endif
}

// log a one-off stall line when a single loop phase blocks the compute loop for >100ms
static void loop_stall(const char* phase, const uint64_t us) {
  if (us > 100000)
    fprintf(stderr, "LOOPSTALL t=%llu %s=%.1fms\n", static_cast<unsigned long long>(time(nullptr)), phase, us / 1e3);
}

// Print one MOM_LOOP_STATS window (CPU load, dispatch share, message/post time, C29 activity)
// and start the next window at `now`.
static void loop_stats_report(LoopStats& ls, const uint64_t now) {
  const uint64_t wall = now - ls.window_start;
  const double cpu_now = loop_cpu_seconds();
  const bool valid_cpu = ls.cpu_start >= 0.0 && cpu_now >= ls.cpu_start;
  const double cpu_percent = valid_cpu ? 100.0 * (cpu_now - ls.cpu_start) / (wall / 1.0e6) : -1.0;
  fprintf(stderr,
          "LOOPSTAT t=%llu wall=%.1fs cpu=%.1f%% dispatch=%.1f%% msg=%.3fs post=%.3fs"
          " iters=%llu jobs=%llu"
          " max_msg=%.1fms max_post=%.1fms\n",
          static_cast<unsigned long long>(time(nullptr)), wall / 1e6, cpu_percent, 100.0 * ls.dispatch / wall,
          ls.msg / 1e6, ls.post / 1e6, static_cast<unsigned long long>(ls.iters),
          static_cast<unsigned long long>(ls.jobs), ls.max_msg / 1e3, ls.max_post / 1e3);
  if (ls.has_c29_activity()) {
    fprintf(stderr, "C29DISPATCH t=%llu graphs=%llu empty_polls=%llu proofs=%llu drained=%llu other=%llu\n",
            static_cast<unsigned long long>(time(nullptr)), static_cast<unsigned long long>(ls.c29_input_graphs),
            static_cast<unsigned long long>(ls.c29_empty_polls), static_cast<unsigned long long>(ls.c29_proofs),
            static_cast<unsigned long long>(ls.c29_drained), static_cast<unsigned long long>(ls.c29_other));
  }
  fflush(stderr);
  ls = LoopStats{};
  ls.window_start = now;
  ls.cpu_start = cpu_now;
}

// Embed the prepared start of the next single-blob batch in the header and prepare the one after
// it. The Ethash DAG routes report "Nonce overflow" at exhaustion. Other routes report the
// final nonce so the controller can resume the job elsewhere.
void Core::advance_blob_nonce() {
  if (m_nonce_exhausted) {
    clear_fn();
    if (is_ethash_dag_gpu_dev(m_dev)) send_error("Nonce overflow");
    else send_last_nonce(last_nonce(), m_shape.nonce_bytes, m_pool_id, m_job_id, m_job_token);
    return;
  }
  const bool big_endian = mom::job_boundary::nonce_big_endian(m_algo_str, m_shape.input_len);
  if (m_shape.nonce_bytes == 4) m_nonce32 = prepare_blob_batch(m_nonce32, big_endian);
  else m_nonce64 = prepare_blob_batch(m_nonce64, big_endian);
}

// Report the hits of a generic multi-lane batch (CPU, cn/gpu, C29) and lay out the next one:
// lane i hashes its own input copy whose big-endian nonce is first + i * m_nonce_step. `nonce`
// is m_nonce32 or m_nonce64; an exhausted range reports "Nonce overflow" and stops.
template <typename UInt> void Core::finish_lane_batch(UInt& nonce, const int dev_sols, const uint64_t dev_nonce) {
  if (m_dev != DEV::C29_GPU) {
    for (unsigned i = 0; i != m_batch; ++i) {
      if (m_target && result_word(i) < m_target)
        send_result(mom::job_boundary::load_nonce<UInt>(nonce_address(i), true), m_output + HASH_LEN * i);
    }
  } else if (dev_sols == 1 && m_target && result_word() < m_target) {
    send_cycle_result(dev_nonce);
  }

  if (m_nonce_exhausted) {
    send_error("Nonce overflow");
    clear_fn();
    return;
  }
  nonce = prepare_lane_batch(nonce);
}

// Run the compute loop on the worker thread: drain controller messages, then dispatch one batch of
// the active function and report its results, hashrate and nonce progress. Message and dispatch
// failures are reported as "error" messages; a dispatch failure also stops the function.
void Core::Execute() try {
  debug_async_worker("Core::Execute entered");
  // MOM_LOOP_STATS=1 prints, every ~10s on stderr, worker-process CPU use and how the compute-loop wall
  // time splits between GPU/CPU dispatch calls and the host work around them (plus one-off stall lines).
  const bool loop_stats = mom_native_env_enabled("MOM_LOOP_STATS");
  LoopStats ls;
  bool runtime_initialized = false;
  auto init_runtime = [&]() {
    if (runtime_initialized) return;
    runtime_initialized = true;
    debug_async_worker("runtime init start");

    // binding.gyp builds the SSE4.1/AVX2 BLAKE2b objects only for non-Windows x64, so Windows keeps the portable hooks.
#if !defined(_WIN32)
    const xmrig::ICpuInfo* const cpu = xmrig::Cpu::info();
    if (cpu->arch() == xmrig::ICpuInfo::ARCH_ZEN) xmrig::RxFix::setupMainLoopExceptionFrame();
    if (cpu->has(xmrig::ICpuInfo::FLAG_SSE41)) { rx_blake2b_compress = rx_blake2b_compress_sse41; }
    if (cpu->hasAVX2()) { rx_blake2b = blake2b_avx2; }
#endif

    randomx_set_scratchpad_prefetch_mode(0);
#if defined(_WIN32)
    randomx_set_huge_pages_jit(false);
    randomx_set_optimized_dataset_init(0);
#else
    randomx_set_huge_pages_jit(true);
    randomx_set_optimized_dataset_init(1);
#endif
    debug_async_worker("runtime init done");
  };

  void (*drain_preview)(unsigned, const std::string&) = nullptr;
  unsigned hashrate_check_counter = HASHRATE_COUNTER_INTERVAL;
  while (true) {
    const uint64_t t_loop_start = loop_stats ? loop_now_us() : 0;
    if (loop_stats) {
      if (ls.dispatch_end) {
        const uint64_t post_us = t_loop_start - ls.dispatch_end;
        ls.post += post_us;
        if (post_us > ls.max_post) { ls.max_post = post_us; }
        loop_stall("post", post_us);
        ls.dispatch_end = 0;
      }
      if (!ls.window_start) {
        ls.window_start = t_loop_start;
        ls.cpu_start = loop_cpu_seconds();
      } else if (t_loop_start - ls.window_start > 10 * 1000 * 1000) {
        loop_stats_report(ls, t_loop_start);
      }
    }

    const std::deque<Message> messages = fromNode.drain();
    if (drain_preview && !messages.empty()) {
      const auto drain = std::exchange(drain_preview, nullptr);
      try {
        drain(m_job_ref.load(std::memory_order_relaxed), m_dev_str);
      } catch (...) {
        send_error(describe_current_exception("GPU preview drain"), true);
        clear_fn();
      }
    }
    for (const auto& message : messages) {
      try {
        debug_async_worker("message ", message.name);
        if (message.name == "job" || message.name == "bench" || message.name == "test") init_runtime();
        if (loop_stats && (message.name == "job" || message.name == "bench")) { ++ls.jobs; }
        if (!process_message(message.name, message.values)) return;
      } catch (...) {
        // A failed command (including sycl::exception or std::bad_alloc) must not end the worker. Only a refused job
        // (a check of its own fields, or a device function that cannot mine it) names its token, so that the
        // controller fails its pool. A local fault while a GPU job is set up (runtime init, allocation) is a device
        // failure: the controller replaces this worker instead of dropping a healthy pool.
        const std::string error = describe_current_exception("Message processing exception");
        if (current_exception_refuses_job()) send_job_refusal(error, optional_value(message.values, "job_token"));
        else send_error(error, optional_value(message.values, "dev").starts_with("gpu"));
      }
    }
    if (loop_stats && !messages.empty()) {
      const uint64_t msg_us = loop_now_us() - t_loop_start;
      ls.msg += msg_us;
      if (msg_us > ls.max_msg) { ls.max_msg = msg_us; }
      loop_stall("msg", msg_us);
    }

    // we skip first hash function run using m_hash_count check to exclude GPU compile time
    // that effectively skips it in test mode too
    const uint64_t hash_count = m_hash_count.load(std::memory_order_relaxed);
    // GPU batches can last seconds: check the 10 s benchmark / 60 s mining clock after each.
    // Keep ten-batch clock sampling for short CPU dispatches.
    const bool is_gpu = !is_cpu_dev(m_dev);
    if (mom::hashrate_check_due(hash_count, is_gpu, hashrate_check_counter, HASHRATE_COUNTER_INTERVAL)) {
      const uint64_t new_timestamp =
          std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now())
              .time_since_epoch()
              .count();
      const uint64_t interval_ms = m_job_mode == JobMode::bench ? 10 * 1000 : 60 * 1000;
      if (!m_timestamp || new_timestamp - m_timestamp > interval_ms) {
        const uint64_t completed = m_hash_count.exchange(0, std::memory_order_relaxed);
        if (m_timestamp) {
          const auto rate = static_cast<float>(completed) / (new_timestamp - m_timestamp) * 1000.0f;
          send_msg("hashrate", {{"hashrate", std::to_string(rate)}});
        }
        m_timestamp = new_timestamp;
      }
    }

    if (!m_has_fn) {
      if (drain_preview) {
        const auto drain = std::exchange(drain_preview, nullptr);
        try {
          drain(m_job_ref.load(std::memory_order_relaxed), m_dev_str);
        } catch (...) {
          send_error(describe_current_exception("GPU preview drain"), true);
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }

    { // A compute function is active here (early-continue above), so compute a batch.
      init_runtime();
      // Only one device runs per dispatch, so a single solution-count + nonce/seed pair is shared across all the GPU
      // cases. dev_nonce doubles as the kernel's in/out found-nonce slot (and as pearlhash's search seed); dev_sols is
      // the per-call solution count (or C29's -1 EOL / 0 pending). Single-blob PoW entries instead take their start
      // nonce in hit_nonces[0] and return one nonce per hit there, with dev_sols as the hit count (sycl/lib.h).
      int dev_sols = 0;
      uint64_t dev_nonce = 0, hit_nonces[GPU_MAX_HITS]{}, dev_hashes = m_batch;
      const bool is_test = m_job_mode == JobMode::test, is_benchmark = m_job_mode == JobMode::bench;
      const unsigned dispatch_job_ref = m_job_ref.load(std::memory_order_relaxed);
      const uint64_t t_dispatch = loop_stats ? loop_now_us() : 0;
      try {
        switch (m_dev) {
        case DEV::CPU: xmrig::ghostrider::hash_octa(m_input, m_shape.input_len, m_output, m_ctx); break;
        case DEV::CN_GPU: m_fn.gpu_cn(m_input, m_shape.input_len, m_output, m_batch, m_dev_str); break;
        case DEV::C29_GPU:
        case DEV::C30_GPU:
          // C29 test blobs need not contain a nonce. C30 always uses its external counter.
          if (m_dev == DEV::C30_GPU) dev_nonce = m_nonce64;
          else if (is_test) dev_nonce = 0;
          else if (m_shape.nonce_bytes == 4) dev_nonce = mom::job_boundary::load_nonce<uint32_t>(nonce_address(), true);
          else dev_nonce = mom::job_boundary::load_nonce<uint64_t>(nonce_address(), true);
          dev_sols = m_fn.gpu_cuckaroo(dispatch_job_ref, m_shape.cuckaroo_proof_size, m_input, m_shape.input_len,
                                       m_output, static_cast<uint32_t*>(m_gpu_aux), &dev_nonce, m_dev_str);
          if (loop_stats && m_dev == DEV::C29_GPU) { ls.record_c29(m_shape.input_len, dev_sols); }
          break;
        case DEV::PROGPOW_GPU:
          hit_nonces[0] = mom::job_boundary::load_nonce<uint64_t>(nonce_address(), false);
          dev_sols = m_fn.gpu_progpow(dispatch_job_ref, m_shape.height, m_input, m_shape.input_len, m_output,
                                      static_cast<uint8_t*>(m_gpu_aux), hit_nonces, m_target, m_batch, is_test,
                                      is_benchmark, m_dev_str);
          break;
        case DEV::AUTOLYKOS2_GPU:
          hit_nonces[0] = mom::job_boundary::load_nonce<uint64_t>(nonce_address(), false);
          dev_sols = m_fn.gpu_autolykos2(dispatch_job_ref, m_shape.height, m_input, m_shape.input_len, m_output,
                                         hit_nonces, m_target_bin, m_batch, is_test, is_benchmark, m_dev_str,
                                         &dev_hashes);
          break;
        case DEV::PEARLHASH_GPU:
          dev_nonce = m_nonce64; // the search seed is internal (not embedded in the blob)
          dev_sols = m_fn.gpu_pearlhash(dispatch_job_ref, m_shape.height, m_input, m_shape.input_len, m_output,
                                        &dev_nonce, m_target_bin, m_batch, is_test, is_benchmark, m_dev_str, m_backend,
                                        m_shape.pearlhash_n, m_shape.pearlhash_k, m_shape.pearlhash_rank,
                                        m_shape.pearlhash_cert_version,
                                        m_pearlhash_has_base_target ? m_pearlhash_base_target_bin : nullptr);
          break;
        case DEV::KARLSENHASHV2_GPU:
        case DEV::ETHASH_FAMILY_GPU:
        case DEV::FISHHASH_GPU:
        case DEV::MISC_GPU:
        case DEV::VERTHASH_GPU: {
          const bool karlsen = m_dev == DEV::KARLSENHASHV2_GPU;
          if (!karlsen) {
            const bool big_endian = mom::job_boundary::nonce_big_endian(m_algo_str, m_shape.input_len);
            hit_nonces[0] = m_dev == DEV::VERTHASH_GPU
                                ? mom::job_boundary::load_nonce<uint32_t>(nonce_address(), big_endian)
                                : mom::job_boundary::load_nonce<uint64_t>(nonce_address(), big_endian);
          }
          // prepare_blob_batch already checked the whole successor with next_nonce_batch, including
          // worker stride and protected bits. At exhaustion m_nonce64 holds the last nonce instead.
          // Passing the next legal nonce lets Karlsen/Octopus backends keep one preview slice in flight.
          const bool preview_algo = karlsen || m_algo_str == "octopus";
          const bool preview = preview_algo && !is_test && !m_nonce_exhausted;
          uint8_t next[8];
          if (preview) mom::job_boundary::store_nonce(next, m_nonce64, false);
          drain_preview = nullptr;
          dev_sols = m_fn.gpu_hash(dispatch_job_ref, m_shape.height, m_input, m_shape.input_len, m_output,
                                   karlsen ? nullptr : static_cast<uint8_t*>(m_gpu_aux), hit_nonces, m_target_bin,
                                   preview_algo ? (preview ? next : nullptr) : m_seed, m_batch, is_test, is_benchmark,
                                   m_dev_str);
          if (preview) {
            auto* const drain = karlsen ? &karlsenhashv2_drain : &octopus_drain;
            if (dispatch_job_ref != m_job_ref.load(std::memory_order_relaxed)) {
              drain(dispatch_job_ref, m_dev_str);
              continue;
            }
            drain_preview = drain;
          }
          break;
        }
        case DEV::ZCASH_EQUIHASH_GPU:
        case DEV::BEAMHASH3_GPU:
          // Both solvers return proofs or test rows through m_gpu_aux. Read the Beam counter
          // little-endian here so submission can reverse it back to the solved header bytes.
          dev_nonce = mom::job_boundary::load_nonce<uint64_t>(nonce_address(), false);
          dev_sols = m_fn.gpu_equihash(dispatch_job_ref, m_shape.height, m_input, m_shape.input_len,
                                       static_cast<uint8_t*>(m_gpu_aux), &dev_nonce, m_target_bin, m_batch, is_test,
                                       is_benchmark, m_dev_str);
          break;
        case DEV::RX_CPU:
          // RandomX work runs only in the per-job thread pool.
          break;
        }
      } catch (...) {
        // The device's persistent state stays untouched: tearing it down against a lost context can fault or hang,
        // and a new queue would join the same dead context. Only a fresh worker process recovers the device. A job
        // the device function refused leaves the device healthy: no restart, the controller fails its pool.
        const std::string error = describe_current_exception("Compute function exception");
        if (current_exception_refuses_job()) send_job_refusal(error, m_job_token);
        else send_error(error, is_gpu);
        clear_fn();
        continue;
      }
      if (loop_stats) {
        ls.dispatch_end = loop_now_us();
        ls.dispatch += ls.dispatch_end - t_dispatch;
        ++ls.iters;
      }

      if (is_test) {
        m_shape.input_len = 0; // do not produce any more test jobs for async GPU code like in c29
        // C29 keeps polling after each proof and stops at EOL. Other tests always finish in one call.
        const bool cycle = m_dev == DEV::C29_GPU;
        std::string result;
        bool found = true;
        if (is_hit_list_gpu_dev(m_dev)) {
          found = dev_sols > 0;
          result = bin2hex(m_output, HASH_LEN);
          if (m_gpu_aux) result += " " + bin2hex(static_cast<uint8_t*>(m_gpu_aux), HASH_LEN);
        } else if (m_dev == DEV::PEARLHASH_GPU) {
          found = dev_sols == 1;
          result = "ok";
        } else if (is_equihash_gpu_dev(m_dev)) {
          // Emit the entire generation or solution buffer for the reference oracle.
          found = dev_sols == 1;
          result = bin2hex(static_cast<const uint8_t*>(m_gpu_aux), SMALL_BLOB_SOL_LEN);
        } else if (cycle && dev_sols == -1) {
          result = "EOL";
        } else if (cycle && dev_sols != 1) {
          if (dev_sols == 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
          continue;
        } else {
          for (unsigned i = 0; i < m_batch; ++i) {
            if (i) result += " ";
            result += bin2hex(m_output + i * HASH_LEN, HASH_LEN);
          }
        }
        if (found) send_msg("test", {{"result", std::move(result)}});
        else send_error("No " + m_algo_str + " test result");
        if (!cycle || dev_sols == -1) clear_fn();
        continue;
      }

      // C29 counts new graphs, not proof recovery. PearlHash counts rank-128-equivalent GEMM MACs. Equihash 192,7
      // counts input headers (solvers that count them); the other Equihash solvers return their distinct proofs (Sol/s) and count the
      // target-passing ones in the m_gpu_aux payload. Autolykos2 counts the nonces it evaluated, fewer than the batch
      // over a truncated table. All remaining GPU paths count the requested batch.
      uint64_t completed = m_batch;
      if (m_dev == DEV::C29_GPU) {
        completed = mom::job_boundary::c29_completed_graphs(dev_sols);
      } else if (m_dev == DEV::PEARLHASH_GPU) {
        completed = pearlhash_attempt_hashes(m_batch, m_shape.pearlhash_n, m_shape.pearlhash_k, m_shape.pearlhash_rank);
      } else if (m_dev == DEV::AUTOLYKOS2_GPU) {
        completed = dev_hashes;
      } else if ((m_dev == DEV::ZCASH_EQUIHASH_GPU && m_algo_str != "equihash192_7") || m_dev == DEV::BEAMHASH3_GPU) {
        completed = static_cast<uint64_t>(dev_sols < 0 ? 0 : dev_sols);
      }
      m_hash_count.fetch_add(completed, std::memory_order_relaxed);
      if (is_hit_list_gpu_dev(m_dev)) {
        if (!send_gpu_hits(dev_sols, hit_nonces)) {
          clear_fn();
          continue;
        }
        advance_blob_nonce();
        continue;
      }
      if (is_equihash_gpu_dev(m_dev)) {
        // The solvers write the target-passing proofs into m_gpu_aux as [count:u8][proofs]. Zcash-family
        // shares prefix each proof with its CompactSize (ZIP-301); Beam submits its 104-byte solution
        // as is, already filtered against the packed difficulty in m_target_bin.
        if (dev_sols > 0 && m_target)
          send_equihash_results(dev_nonce, m_fn.solution_size, m_dev == DEV::ZCASH_EQUIHASH_GPU);
        advance_blob_nonce();
        continue;
      }
      if (m_dev == DEV::PEARLHASH_GPU) {
        const uint64_t prev_nonce = m_nonce64;
        // Distinct winning seeds, and distinct winning tiles of one seed, are separate shares.
        for (int winner = 0; m_target && winner < dev_sols; ++winner) {
          uint8_t jackpot[HASH_LEN];
          uint32_t adjustment_factor = 0;
          const char* const plain_proof = pearlhash_claim(static_cast<unsigned>(winner), jackpot, &adjustment_factor);
          if (!plain_proof) {
            send_error("PearlHash proof claim unavailable");
          } else {
            send_msg("result", {{"nonce", nonce_to_hex(dev_nonce, 8)}, // winning seed, for logging/traceability
                                {"plain_proof", plain_proof},          // builds the proof for the captured tile
                                {"jackpot", bin2hex(jackpot, HASH_LEN)},
                                {"adjustment_factor", std::to_string(adjustment_factor)},
                                {"pool_id", m_pool_id},
                                {"worker_id", m_worker_id},
                                {"job_id", m_job_id},
                                {"job_token", m_job_token}});
          }
        }
        // PearlHash kernels consume only the low 32 bits of the external seed. Advance in the
        // negotiated worker partition and stop before the next value would wrap/repeat there.
        std::uint32_t next_seed = 0;
        const std::uint64_t pearl_seed_step =
            static_cast<std::uint64_t>(m_shape.thread_num) * m_shape.pearlhash_seed_stride;
        if (!mom::job_boundary::pearl_seed_next(static_cast<std::uint32_t>(prev_nonce), pearl_seed_step, next_seed)) {
          clear_fn();
          if (m_target) { send_last_nonce(prev_nonce, 8, m_pool_id, m_job_id, m_job_token); }
        } else {
          m_nonce64 = next_seed;
        }
        continue;
      }
      if (m_dev == DEV::C30_GPU) {
        const uint64_t prev_nonce = m_nonce64;
        if (dev_sols == 1 && m_target && std::memcmp(m_output, m_target_bin, HASH_LEN) <= 0)
          send_cycle_result(dev_nonce);
        const uint64_t next_nonce = prev_nonce + m_nonce_step;
        if (m_target && mom::job_boundary::nonce_overflowed(prev_nonce, next_nonce, m_shape.nicehash_mask)) {
          // A later close or job replacement also reads m_nonce64 to report progress.
          clear_fn();
          send_last_nonce(prev_nonce, 8, m_pool_id, m_job_id, m_job_token);
        } else {
          m_nonce64 = next_nonce;
        }
        continue;
      }
      if (m_shape.nonce_bytes == 4) {
        finish_lane_batch(m_nonce32, dev_sols, dev_nonce);
      } else {
        finish_lane_batch(m_nonce64, dev_sols, dev_nonce);
      }
    }
  }
} catch (...) {
  // The normal close message releases these resources in process_message(). If the compute loop
  // unwinds first, release them here while the Core object is still alive.
  free_memory();
  throw;
}

// Create the worker on the loop thread, before its compute thread exists.
std::unique_ptr<AsyncWorker> create_worker(std::unique_ptr<WorkerEvents> events) {
  return std::make_unique<Core>(std::move(events));
}
