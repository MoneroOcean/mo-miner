// Adapt GhostRider to the CPU hash-function ABI (height is unused).
void ghostrider(const uint8_t* input, const size_t input_size, uint8_t* const output, cryptonight_ctx** const ctx,
                const uint64_t /*height*/
) {
  xmrig::ghostrider::hash_octa(input, input_size, output, ctx, nullptr);
}

// Initialise one slice of the RandomX dataset. xmrig's AVX2 dataset code processes items in groups
// of five, so a slice whose length is not a multiple of five is split: the bulk in whole groups,
// then the final five items (overlapping already-written ones, which is harmless).
static void init_rx_dataset_thread(randomx_dataset* const dataset, randomx_cache* const cache,
                                   const unsigned long start, const unsigned long count) {
  if (!count) { return; }
  if (xmrig::Cpu::info()->hasAVX2() && count >= 5 && (count % 5)) {
    randomx_init_dataset(dataset, cache, start, count - (count % 5));
    randomx_init_dataset(dataset, cache, start + (count - 5), 5);
  } else randomx_init_dataset(dataset, cache, start, count);
}

// VM flags for the CPU and allocation in use: large pages only for a huge-page dataset (not
// Panthera's), full-memory mode when a dataset exists, JIT unless cache creation fell back.
static randomx_flags get_rx_vm_flags(const std::string& algo, const bool is_rx_jit,
                                     const randomx_dataset* const m_rx_dataset,
                                     const xmrig::VirtualMemory* const m_rx_dataset_mem) {
  const xmrig::ICpuInfo* const cpu = xmrig::Cpu::info();
  unsigned rx_flags = RANDOMX_FLAG_DEFAULT;
  if (algo != "panthera" && m_rx_dataset_mem->isHugePages()) { rx_flags |= RANDOMX_FLAG_LARGE_PAGES; }
  if (cpu->hasAES()) { rx_flags |= RANDOMX_FLAG_HARD_AES; }
  if (m_rx_dataset) { rx_flags |= RANDOMX_FLAG_FULL_MEM; }
  if (is_rx_jit) { rx_flags |= RANDOMX_FLAG_JIT; }
  const auto assembly = cpu->assembly();
  if (assembly == xmrig::Assembly::RYZEN || assembly == xmrig::Assembly::BULLDOZER) rx_flags |= RANDOMX_FLAG_AMD;
  return static_cast<randomx_flags>(rx_flags);
}

// Embed this worker's first single-blob batch start, base + m_thread_id * m_batch, and return the next batch start.
// Throws when the first batch leaves the counter range or the pool-owned (NiceHash) prefix bits while mining.
template <typename UInt> UInt Core::first_blob_batch(const UInt base, const bool big_endian) {
  const UInt mask = static_cast<UInt>(m_nicehash_mask);
  UInt first = static_cast<UInt>(base + static_cast<UInt>(m_thread_id) * m_batch), last = 0;
  if (m_target && (!mom::job_boundary::nonce_with_offset<UInt>(base, m_thread_id, m_batch, mask, first) ||
                   !mom::job_boundary::nonce_with_offset<UInt>(first, m_batch - 1, 1, mask, last)))
    throw std::string("Initial worker nonce range overflows");
  return prepare_blob_batch(first, big_endian);
}

// Lay out this worker's first generic multi-lane batch: lane i stores the big-endian nonce first + i * m_nonce_step,
// where first = base + m_thread_id * nonce_unit keeps the NiceHash prefix bits of the job blob `input`. Returns the
// next batch start; throws when the first batch already leaves the worker's range while mining.
template <typename UInt> UInt Core::first_lane_batch(const UInt base, uint8_t* const input, const unsigned nonce_unit) {
  const UInt mask = static_cast<UInt>(m_nicehash_mask);
  UInt first = static_cast<UInt>(base + static_cast<UInt>(m_thread_id) * nonce_unit);
  if (m_target && !mom::job_boundary::nonce_with_offset<UInt>(base, m_thread_id, nonce_unit, 0, first))
    throw std::string("Initial worker nonce overflows");
  if (mask) first |= mom::job_boundary::load_nonce<UInt>(nonce_address(input), true) & mask;
  UInt last = 0;
  if (m_target && !mom::job_boundary::nonce_with_offset<UInt>(first, m_batch - 1, m_nonce_step, mask, last))
    throw std::string("Initial worker nonce range overflows");
  return prepare_lane_batch(first);
}

struct Core::ParsedJob {
  std::string dev_str, dev_name, algo_str, input_hex, seed_hex, backend;
  unsigned height = 0, batch = 1, mem_size = 0, input_len = 0, nonce_bytes = 4, nonce_offset = 39, thread_id = 0,
           thread_num = 1, cuckaroo_proof_size = 32, pearlhash_n = 131072, pearlhash_k = 4096, pearlhash_rank = 256,
           pearlhash_cert_version = 3, nonce_unit = 1, seed_len = HASH_LEN;
  uint32_t pearlhash_seed_stride = 1, pearlhash_seed_start = 0;
  uint64_t nonce = 0, nicehash_mask = 0, nonce_prefix = 0;
  DEV dev = DEV::CPU;
  FN fn{};
  const RandomX_ConfigurationBase* rx_config = nullptr;
  uint8_t seed[MAX_BLOB_LEN]{}, input[MAX_BLOB_LEN]{};
  bool is_set_nonce = true, has_gpu_algo = false, external_nonce = false, single_blob = false;
};

static bool valid_gpu_backend(const std::string_view backend) {
  return backend == "auto" || backend == "sycl" || backend == "sycl-opencl" || backend == "sycl-l0" ||
         backend == "sycl-native" || backend == "native";
}

Core::ParsedJob Core::parse_and_validate_job(const JobMode mode, const MessageValues& v) {
  if (!v.contains("dev")) throw std::string("Missing dev job key");
  if (!v.contains("algo")) throw std::string("Missing algo job key");
  if (!v.contains("blob_hex")) throw std::string("Missing blob_hex job key");

  const auto parse_uint = [](const std::string& value, const unsigned base, const uint64_t max, const char* const key) {
    uint64_t parsed = 0;
    if (!mom::job_boundary::parse_unsigned(value, parsed, base, base == 16) || parsed > max)
      throw std::string("Invalid unsigned job key: ") + key;
    return parsed;
  };
  const auto opt_uint = [&](const char* k, unsigned def) {
    return v.contains(k) ? static_cast<unsigned>(parse_uint(v.at(k), 10, std::numeric_limits<unsigned>::max(), k))
                         : def;
  };
  const auto opt_u64_hex = [&](const char* k) {
    return v.contains(k) ? parse_uint(v.at(k), 16, std::numeric_limits<uint64_t>::max(), k) : 0ull;
  };

  ParsedJob job;
  job.is_set_nonce = mode != JobMode::test;
  job.dev_str = v.at("dev");
  job.algo_str = v.at("algo");
  job.input_hex = v.at("blob_hex");
  job.seed_hex = optional_value(v, "seed_hex");
  job.backend = v.contains("backend") && !v.at("backend").empty() ? v.at("backend") : "auto";
  job.height = opt_uint("height", 0);
  job.thread_id = opt_uint("thread_id", 0);
  job.thread_num = opt_uint("thread_num", 1);
  job.nonce_bytes = opt_uint("noncebytes", 4);
  job.nonce_offset = opt_uint("nonceoffset", 39);
  job.cuckaroo_proof_size = opt_uint("proofsize", 32);
  job.pearlhash_n = opt_uint("pearlhash_n", 131072);
  job.pearlhash_k = opt_uint("pearlhash_k", 4096);
  job.pearlhash_rank = opt_uint("pearlhash_rank", 256);
  job.pearlhash_cert_version = opt_uint("pearlhash_cert_version", 3);
  job.nonce = opt_u64_hex("nonce");
  job.nicehash_mask = opt_u64_hex("nicehash_mask");

  // GPU launch depth is an explicit job field. CPU keeps cpu*B because B selects a
  // compiled multi-way CPU hash function rather than an algorithm tuning profile.
  std::string_view dev_name_view = job.dev_str, dev_batch_view;
  const bool has_dev_batch = job.dev_str.find('*') != std::string::npos;
  if (has_dev_batch && !mom::job_boundary::split_once(job.dev_str, '*', dev_name_view, dev_batch_view))
    throw std::string("Invalid dev specification");
  if (dev_name_view.empty()) throw std::string("Invalid dev specification");
  job.dev_name.assign(dev_name_view);
  if (job.dev_name.starts_with("gpu") && has_dev_batch)
    throw std::string("GPU intensity must use the explicit job intensity field");
  job.batch =
      job.dev_name.starts_with("gpu")
          ? opt_uint("intensity", 1)
          : (has_dev_batch ? static_cast<unsigned>(parse_uint(std::string(dev_batch_view), 10,
                                                              std::numeric_limits<unsigned>::max(), "dev batch"))
                           : 1);

  const auto* const gpu_algo = job.dev_name == "cpu" ? nullptr : &algo_lookup(gpu_algos, job.algo_str);
  job.has_gpu_algo = gpu_algo != nullptr;
  job.dev = gpu_algo ? gpu_algo->dev : (rx_cpu_name2config.contains(job.algo_str) ? DEV::RX_CPU : DEV::CPU);
  if (job.dev == DEV::PEARLHASH_GPU) {
    if (v.contains("nonce_stride")) {
      const uint64_t stride =
          parse_uint(v.at("nonce_stride"), 10, std::numeric_limits<std::uint32_t>::max(), "nonce_stride");
      if (!stride || (stride & (stride - 1)) != 0)
        throw std::string("PearlHash nonce stride must be a positive power of two");
      job.pearlhash_seed_stride = static_cast<std::uint32_t>(stride);
    }
    if (job.nonce > std::numeric_limits<std::uint32_t>::max())
      throw std::string("PearlHash seed slot exceeds uint32_t");
    if (!mom::job_boundary::pearl_seed_start(static_cast<std::uint32_t>(job.nonce), job.thread_id, job.thread_num,
                                             job.pearlhash_seed_stride, job.pearlhash_seed_start))
      throw std::string("PearlHash seed partition overflows uint32_t");
  }
  // NiceHash reserves physical nonce byte 3; BE generic counters therefore advance in increments of 256.
  job.nonce_unit = job.nonce_bytes == 4 && job.nicehash_mask == 0xff &&
                           (job.dev == DEV::CPU || job.dev == DEV::RX_CPU || job.dev == DEV::CN_GPU)
                       ? 256
                       : 1;

  if (job.batch == 0) throw std::string("Batch size must be positive");
  if (job.thread_num == 0 || job.thread_id >= job.thread_num) throw std::string("Invalid worker thread index/count");
  if (job.batch > std::numeric_limits<unsigned>::max() / job.thread_num / job.nonce_unit)
    throw std::string("Worker nonce step is too large");
  if ((job.dev == DEV::C29_GPU || job.dev == DEV::C30_GPU) && job.batch != 1)
    throw std::string("Cycle solvers require batch size 1");
  if (is_equihash_gpu_dev(job.dev) && job.batch != 1) throw std::string("Single-header solvers require intensity 1");
  if (job.dev == DEV::C29_GPU && job.cuckaroo_proof_size != 32 && job.cuckaroo_proof_size != 42)
    throw std::string("c29 requires proof size 32 or 42");
  if (job.dev == DEV::C30_GPU && job.cuckaroo_proof_size != 42) throw std::string("c30 requires proof size 42");
  if (!valid_gpu_backend(job.backend)) throw std::string("Invalid GPU backend");
  if (job.dev == DEV::PEARLHASH_GPU) {
    if (job.pearlhash_cert_version == 4) {
      // V4 runs the requested shape as is, test jobs included (the worker's known-answer run is separate).
      if (!mom::job_boundary::valid_pearlhash_v4_shape(job.batch, job.pearlhash_n, job.pearlhash_k, job.pearlhash_rank))
        throw std::string("Invalid PearlHash V4 M/N/K/rank profile");
    } else {
      if (job.pearlhash_cert_version != 3) throw std::string("Unsupported PearlHash certificate version");
      const uint64_t pearlhash_m =
          mom::job_boundary::pearlhash_effective_m(mode == JobMode::test, job.backend == "native", job.batch);
      const uint64_t pearlhash_n = mode == JobMode::test ? pearlhash_m : job.pearlhash_n;
      // Align effective matrices before allocation so transcript, tile, matrix and PlainProof accesses stay bounded.
      if (!mom::job_boundary::valid_pearlhash_shape(pearlhash_m, pearlhash_n, job.pearlhash_k, job.pearlhash_rank))
        throw std::string("Invalid PearlHash M/N/K/rank profile");
    }
  }
  if (job.nonce_bytes != 4 && job.nonce_bytes != 8) throw std::string("Only support 4 or 8 bytes long nonces");
  if (job.dev == DEV::PEARLHASH_GPU && job.nonce_bytes != 8)
    throw std::string("PearlHash requires an 8-byte external seed");
  if (job.nonce_bytes == 4 &&
      (job.nonce > std::numeric_limits<uint32_t>::max() || job.nicehash_mask > std::numeric_limits<uint32_t>::max()))
    throw std::string("Nonce and mask must fit the configured 4-byte width");
  if (job.dev == DEV::RX_CPU && job.nonce_bytes != 4) throw std::string("RandomX requires a 4-byte nonce");

  const auto require_nonce64 = [&](const unsigned offset) {
    if (job.nonce_bytes != 8 || job.nonce_offset != offset)
      throw job.algo_str + " requires an 8-byte nonce at offset " + std::to_string(offset);
  };
  if (is_nonce_at_32_gpu_dev(job.dev) || job.dev == DEV::BEAMHASH3_GPU) require_nonce64(32);
  if (job.dev == DEV::MISC_GPU && job.algo_str != "nexapow") require_nonce64(job.algo_str == "xelishashv3" ? 40 : 72);
  if (job.dev == DEV::VERTHASH_GPU && (job.nonce_bytes != 4 || job.nonce_offset != 76))
    throw std::string("verthash requires a 4-byte nonce at offset 76");
  // Zcash-family headers carry a 32-byte nonce at offset 108. Advance an 8-byte counter after any
  // fixed pool prefix while keeping it entirely inside that nonce.
  if (job.dev == DEV::ZCASH_EQUIHASH_GPU && (job.nonce_bytes != 8 || job.nonce_offset < 108 || job.nonce_offset > 132))
    throw std::string(job.algo_str + " requires an 8-byte counter inside its 32-byte nonce");

  switch (job.dev) {
  case DEV::CPU: {
    const auto algo = algo_lookup(cpu_name2algo, job.algo_str);
    if (algo == xmrig::Algorithm::GHOSTRIDER_RTM) {
      if (job.batch != 8) throw std::string("Bad CPU batch");
      job.fn.cpu = ghostrider;
    } else {
      if (job.batch > MAX_CN_CPU_WAYS) throw std::string("Bad CPU batch");
      job.fn.cpu = xmrig::CnHash::fn(algo, cpu_params2variant[job.batch - 1][xmrig::Cpu::info()->hasAES() ? 0 : 1],
                                     xmrig::Assembly::AUTO);
      if (!job.fn.cpu) throw std::string("Unsupported CPU algorithm/batch combination");
    }
    break;
  }
  case DEV::RX_CPU:
    if (job.seed_hex.empty()) throw std::string("No seed_hex job key");
    if ((job.seed_hex.size() & 1) || job.seed_hex.size() > MAX_BLOB_LEN * 2) throw std::string("Bad seed length");
    job.seed_len = static_cast<unsigned>(job.seed_hex.size() / 2);
    if (!mom::job_boundary::decode_hex(job.seed_hex, job.seed)) throw std::string("Bad seed hex");
    job.rx_config = algo_lookup(rx_cpu_name2config, job.algo_str);
    break;
  case DEV::ETHASH_FAMILY_GPU:
    if (!job.seed_hex.empty()) {
      if (job.seed_hex.size() != HASH_LEN * 2) throw std::string("Bad seed length");
      if (!mom::job_boundary::decode_hex(job.seed_hex, job.seed)) throw std::string("Bad seed hex");
    }
    [[fallthrough]];
  default: job.fn = gpu_algo->fn; break;
  }

  const std::size_t input_hex_size = job.input_hex.size();
  if ((input_hex_size & 1) || input_hex_size / 2 > MAX_BLOB_LEN) throw std::string("Bad input length");
  job.input_len = static_cast<unsigned>(input_hex_size / 2);
  if (!mom::job_boundary::decode_hex(job.input_hex, job.input)) throw std::string("Bad input hex");

  if (job.dev == DEV::C30_GPU) {
    const bool canonical_search = job.input_len == 32 && job.nonce_bytes == 8 && job.nonce_offset == 0;
    const bool test_vector =
        mode == JobMode::test && job.input_len == 40 && job.nonce_bytes == 8 && job.nonce_offset == 32;
    if (!canonical_search && !test_vector)
      throw std::string("c30 requires a canonical 32-byte search header with an 8-byte nonce at offset 0; "
                        "only test mode accepts the 40-byte header-plus-nonce vector at offset 32");
  }

  const auto valid_input_length = [&] {
    switch (job.dev) {
    case DEV::MISC_GPU:
      if (job.algo_str == "nexapow")
        return job.nonce_bytes == 8 && mom::job_boundary::valid_nexapow_layout(job.input_len, job.nonce_offset);
      return job.input_len == (job.algo_str == "xelishashv3" ? 112u : 80u);
    case DEV::BEAMHASH3_GPU: return mom::job_boundary::valid_beamhash3_input(job.input_len);
    case DEV::PEARLHASH_GPU: return job.input_len == (job.pearlhash_cert_version == 4 ? 184u : 76u); // V4: + parent
    case DEV::VERTHASH_GPU: return job.input_len == 80;
    case DEV::ZCASH_EQUIHASH_GPU: return job.input_len == 140;
    case DEV::FISHHASH_GPU: return job.input_len >= 40;
    case DEV::KARLSENHASHV2_GPU: return job.input_len >= 80;
    default: return !is_nonce_at_32_gpu_dev(job.dev) || job.input_len >= 40;
    }
  };
  if (!valid_input_length()) throw std::string("Bad " + job.algo_str + " input length");
  if (job.dev == DEV::CN_GPU && !mom::job_boundary::valid_cn_gpu_input(job.input_len))
    throw std::string("cn/gpu input must be 1 to 135 bytes");
  if (job.dev == DEV::FISHHASH_GPU &&
      (job.nonce_bytes != 8 || !mom::job_boundary::valid_fishhash_layout(job.input_len, job.nonce_offset)))
    throw std::string("fishhash requires a 40-byte header with nonce at offset 32 or a 180-byte header with "
                      "nonce at offset 172");
  if (job.dev == DEV::KARLSENHASHV2_GPU &&
      (job.nonce_bytes != 8 || !mom::job_boundary::valid_karlsenhashv2_layout(job.input_len, job.nonce_offset)))
    throw std::string("karlsenhashv2 requires an 80-byte header with nonce at offset 72");

  // Test-only CPU/CN jobs hash arbitrary bytes and C29 solves the supplied header; C30 and PearlHash
  // keep counters outside the blob. Other routes embed their counter in the validated header.
  job.external_nonce = job.dev == DEV::C30_GPU || job.dev == DEV::PEARLHASH_GPU;
  job.single_blob = is_small_blob_gpu_dev(job.dev);
  const bool validates_embedded_nonce =
      !job.external_nonce && (job.is_set_nonce || job.single_blob || v.contains("nonceoffset"));
  if (validates_embedded_nonce &&
      (job.nonce_offset > job.input_len || job.nonce_bytes > job.input_len - job.nonce_offset))
    throw std::string("Nonce falls outside input blob");
  if (job.nonce_unit == 256 && job.is_set_nonce) {
    const uint32_t blob_nonce = mom::job_boundary::load_nonce<uint32_t>(job.input + job.nonce_offset, true);
    job.nonce = (job.nonce & ~uint64_t{0xff}) | (blob_nonce & 0xff);
  }
  if (job.dev == DEV::RX_CPU && job.is_set_nonce) {
    uint32_t first_initial_nonce = 0, last_initial_nonce = 0;
    if (!mom::job_boundary::nonce_with_offset<uint32_t>(static_cast<uint32_t>(job.nonce),
                                                        static_cast<uint64_t>(job.thread_id) * job.batch,
                                                        job.nonce_unit, 0, first_initial_nonce) ||
        !mom::job_boundary::nonce_with_offset<uint32_t>(first_initial_nonce, job.batch - 1, job.nonce_unit, 0,
                                                        last_initial_nonce))
      throw std::string("Initial RandomX worker nonce overflows");
  }

  job.mem_size = gpu_algo ? 0 : xmrig::Algorithm(cpu_name2algo.at(job.algo_str)).l3();
  job.nonce_prefix = job.nonce & job.nicehash_mask;
  return job;
}

bool Core::same_job_shape(const JobMode mode, const ParsedJob& job) const noexcept {
  return mode != JobMode::test && m_job_mode == mode && m_batch == job.batch && m_mem_size == job.mem_size &&
         m_seed_hex == job.seed_hex && m_algo_str == job.algo_str && m_dev == job.dev && m_dev_str == job.dev_name &&
         m_height == job.height && m_nonce_bytes == job.nonce_bytes && m_nonce_offset == job.nonce_offset &&
         m_cuckaroo_proof_size == job.cuckaroo_proof_size && m_input_len == job.input_len &&
         m_nicehash_mask == job.nicehash_mask && m_thread_id == job.thread_id && m_thread_num == job.thread_num &&
         m_pearlhash_seed_start == job.pearlhash_seed_start && m_pearlhash_seed_stride == job.pearlhash_seed_stride &&
         m_backend == job.backend && m_pearlhash_n == job.pearlhash_n && m_pearlhash_k == job.pearlhash_k &&
         m_pearlhash_rank == job.pearlhash_rank && m_pearlhash_cert_version == job.pearlhash_cert_version;
}

void Core::clear_mining_state() {
  // Bench/test nonces must never be reported as resumable work for the previous pool job.
  m_target = 0;
  std::memset(m_target_bin, 0, HASH_LEN);
  m_pearlhash_has_base_target = false;
  std::memset(m_pearlhash_base_target_bin, 0, HASH_LEN);
  m_pool_id.clear();
  m_worker_id.clear();
  m_job_id.clear();
  m_job_token.clear();
  m_header_hash.clear();
}

void Core::apply_job_metadata(const JobMode mode, const ParsedJob& job) {
  m_input_hex = job.input_hex;
  m_dev = job.dev;
  m_dev_str = job.dev_name;
  m_height = job.height;
  m_nonce_bytes = job.nonce_bytes;
  m_nonce_offset = job.nonce_offset;
  m_cuckaroo_proof_size = job.cuckaroo_proof_size;
  m_input_len = job.input_len;
  m_nicehash_mask = job.nicehash_mask;
  m_nonce_prefix = job.nonce_prefix;
  m_thread_id = job.thread_id;
  m_thread_num = job.thread_num;
  m_pearlhash_seed_start = job.pearlhash_seed_start;
  m_pearlhash_seed_stride = job.pearlhash_seed_stride;
  m_backend = job.backend;
  m_pearlhash_n = job.pearlhash_n;
  m_pearlhash_k = job.pearlhash_k;
  m_pearlhash_rank = job.pearlhash_rank;
  m_pearlhash_cert_version = job.pearlhash_cert_version;
  m_job_mode = mode;
  std::memcpy(m_seed, job.seed, HASH_LEN);
}

void Core::setup_rx_resources(const ParsedJob& job, const bool is_algo_changed) {
  randomx_apply_config(*job.rx_config);
  // Size the cache (1 KiB Argon2 blocks) and dataset from the applied config rather than the
  // compile-time maxima so panthera fits its smaller footprint cleanly.
  if (!m_rx_cache_mem) m_rx_cache_mem = alloc_huge_mem(allocation_size(RandomX_CurrentConfig.ArgonMemory, 1024));
  if (!m_rx_dataset_mem)
    m_rx_dataset_mem =
        alloc_huge_mem(allocation_size(static_cast<unsigned>(randomx_dataset_item_count()), RANDOMX_DATASET_ITEM_SIZE));
  if (!m_rx_cache) {
    const bool try_jit_cache = job.algo_str != "panthera" && m_is_rx_jit;
    m_rx_cache = randomx_create_cache(try_jit_cache ? RANDOMX_FLAG_JIT : RANDOMX_FLAG_DEFAULT, m_rx_cache_mem->raw());
    if (!m_rx_cache && try_jit_cache) {
      m_is_rx_jit = false;
      m_rx_cache = randomx_create_cache(RANDOMX_FLAG_DEFAULT, m_rx_cache_mem->raw());
    }
    if (!m_rx_cache) throw std::string("Can't create RandomX cache");
  }
  if (!m_rx_dataset) {
    m_rx_dataset = randomx_create_dataset(m_rx_dataset_mem->raw());
    if (!m_rx_dataset) throw std::string("Can't create RandomX dataset");
  }
  if (m_seed_hex != job.seed_hex || is_algo_changed) {
    randomx_init_cache(m_rx_cache, job.seed, job.seed_len);
    const unsigned long item_count = randomx_dataset_item_count();
    const unsigned thread_count = std::thread::hardware_concurrency();
    if (job.algo_str == "panthera") {
      randomx_init_dataset(m_rx_dataset, m_rx_cache, 0, item_count);
    } else if (thread_count > 1) {
      std::vector<std::thread> threads;
      threads.reserve(thread_count);
      try {
        for (unsigned i = 0; i < thread_count; ++i) {
          const auto a = static_cast<unsigned long>((static_cast<uint64_t>(item_count) * i) / thread_count);
          const auto b = static_cast<unsigned long>((static_cast<uint64_t>(item_count) * (i + 1)) / thread_count);
          threads.emplace_back(init_rx_dataset_thread, m_rx_dataset, m_rx_cache, a, b - a);
        }
      } catch (...) {
        join_threads(threads);
        throw;
      }
      join_threads(threads);
    } else {
      init_rx_dataset_thread(m_rx_dataset, m_rx_cache, 0, item_count);
    }
  }
  if (m_vms.empty()) {
    std::vector<std::unique_ptr<randomx_vm, RandomXVmDeleter>> new_vms;
    new_vms.reserve(job.batch);
    for (unsigned i = 0; i != job.batch; ++i) {
      std::unique_ptr<randomx_vm, RandomXVmDeleter> vm(
          randomx_create_vm(get_rx_vm_flags(job.algo_str, m_is_rx_jit, m_rx_dataset, m_rx_dataset_mem), nullptr,
                            m_rx_dataset, m_lpads->scratchpad() + i * job.mem_size, 0));
      if (!vm) throw std::string("Can't create RandomX VM");
      new_vms.emplace_back(std::move(vm));
    }
    m_vms = std::move(new_vms);
  }
}

void Core::setup_job_buffers(const ParsedJob& job) {
  // Small-blob solvers share one header across a batch and report at most GPU_MAX_HITS.
  if (!m_input)
    m_input = static_cast<uint8_t*>(alloc_mem(allocation_size(job.single_blob ? 1 : job.batch, MAX_BLOB_LEN)));
  if (!m_output)
    m_output = static_cast<uint8_t*>(alloc_mem(allocation_size(job.single_blob ? GPU_MAX_HITS : job.batch, HASH_LEN)));
  // A C29 retarget can switch between 32 and 42 edges without reallocating.
  if (!m_gpu_aux) {
    if (job.dev == DEV::C29_GPU || job.dev == DEV::C30_GPU) m_gpu_aux = alloc_mem(42 * sizeof(uint32_t));
    else if (is_equihash_gpu_dev(job.dev)) m_gpu_aux = alloc_mem(EQUIHASH_SOL_BUFFER_LEN);
    else if (is_ethash_dag_gpu_dev(job.dev) && job.algo_str != "octopus")
      m_gpu_aux = alloc_mem(GPU_MAX_HITS * HASH_LEN);
  }
  if (job.dev == DEV::CPU && !m_ctx) {
    m_ctx = new cryptonight_ctx* [job.batch] {};
    xmrig::CnCtx::create(m_ctx, m_lpads->scratchpad(), job.mem_size, job.batch);
  }
}

void Core::start_rx_workers(const ParsedJob& job) {
  std::array<uint8_t, MAX_BLOB_LEN> job_input{};
  std::memcpy(job_input.data(), job.input, m_input_len);
  if (!xmrig::Cpu::info()->hasAES()) { SelectSoftAESImpl(m_batch); }
  m_rx_threads.reserve(m_batch);

  const unsigned job_ref = m_job_ref.load(std::memory_order_relaxed);
  const bool is_rx_v2 = job.algo_str == "rx/2";
  const unsigned input_len = m_input_len, nonce_offset = m_nonce_offset, thread_count = m_batch;
  const uint32_t nicehash_mask = static_cast<uint32_t>(m_nicehash_mask);
  const uint32_t nonce_step = static_cast<uint32_t>(static_cast<uint64_t>(job.thread_num) * m_batch * job.nonce_unit);
  const uint64_t target = m_target;
  const std::string pool_id = m_pool_id, job_id = m_job_id, job_token = m_job_token;
  const bool is_mining = m_job_mode == JobMode::mine, is_test = m_job_mode == JobMode::test;
  // The worker's range is exhausted once every thread's lane is; report that once, not per thread.
  const auto exhausted_threads = std::make_shared<std::atomic<unsigned>>(0);
  try {
    for (unsigned batch_id = 0; batch_id != m_batch; ++batch_id) {
      randomx_vm* const vm = m_vms[batch_id].get();
      const auto initial_nonce = static_cast<uint32_t>(
          job.nonce + (static_cast<uint64_t>(job.thread_id) * m_batch + batch_id) * job.nonce_unit);
      m_rx_threads.emplace_back([this, job_input, job_ref, is_rx_v2, input_len, nonce_offset, nicehash_mask, nonce_step,
                                 target, pool_id, job_id, job_token, is_mining, is_test, vm, initial_nonce,
                                 exhausted_threads, thread_count]() {
        try {
          alignas(16) uint8_t input[MAX_BLOB_LEN], output[HASH_LEN], raw_hash[HASH_LEN];
          if (is_test) {
            randomx_calculate_hash(vm, job_input.data(), input_len, output);
            if (is_rx_v2) {
              std::memcpy(raw_hash, output, HASH_LEN);
              randomx_calculate_commitment(job_input.data(), input_len, raw_hash, output);
            }
            send_msg("test", {{"result", bin2hex(output, HASH_LEN)}});
            return;
          }

          alignas(16) uint8_t prev_input[MAX_BLOB_LEN];
          alignas(16) uint64_t temp_hash[8];
          std::memcpy(input, job_input.data(), input_len);
          uint32_t nonce = initial_nonce;
          if (nicehash_mask) {
            nonce |= mom::job_boundary::load_nonce<uint32_t>(job_input.data() + nonce_offset, true) & nicehash_mask;
          }
          mom::job_boundary::store_nonce(input + nonce_offset, nonce, true);
          if (is_rx_v2) { std::memcpy(prev_input, input, input_len); }
          randomx_calculate_hash_first(vm, temp_hash, input, input_len);

          unsigned pending_hashes = 0;
          bool nonce_exhausted = false;
          while (job_ref == m_job_ref.load(std::memory_order_relaxed)) {
            const uint32_t next_nonce = nonce + nonce_step;
            nonce_exhausted = mom::job_boundary::nonce_overflowed(nonce, next_nonce, nicehash_mask);
            if (!nonce_exhausted) { mom::job_boundary::store_nonce(input + nonce_offset, next_nonce, true); }
            randomx_calculate_hash_next(vm, temp_hash, input, input_len, output);

            const uint8_t* commitment = nullptr;
            if (is_rx_v2) {
              std::memcpy(raw_hash, output, HASH_LEN);
              randomx_calculate_commitment(prev_input, input_len, raw_hash, output);
              std::memcpy(prev_input, input, input_len);
              commitment = raw_hash;
            }

            if (++pending_hashes == HASHRATE_COUNTER_INTERVAL) {
              m_hash_count.fetch_add(pending_hashes, std::memory_order_relaxed);
              pending_hashes = 0;
            }
            if (target && result_word(output, 0) < target) {
              MessageValues fields;
              if (commitment) fields["commitment"] = bin2hex(commitment, HASH_LEN);
              send_result(nonce, output, std::move(fields));
            }
            if (nonce_exhausted) break;
            nonce = next_nonce;
          }
          if (pending_hashes) { m_hash_count.fetch_add(pending_hashes, std::memory_order_relaxed); }
          // An exhausted lane reports its final hashed nonce, so resuming this job continues
          // past the shares it already found (and is then rejected as overflowed).
          if (is_mining) { send_last_nonce(nonce, 4, pool_id, job_id, job_token); }
          if (nonce_exhausted && exhausted_threads->fetch_add(1) + 1 == thread_count) { send_error("Nonce overflow"); }
        } catch (...) { send_error(describe_current_exception("Compute function thread exception")); }
      });
    }
  } catch (...) {
    stop_rx_threads();
    throw;
  }
}

void Core::init_job_nonces(const ParsedJob& job) {
  // Single-blob searches (including those with external counters) share the header across lanes.
  const unsigned copies = job.single_blob ? 1 : m_batch;
  for (unsigned i = 0; i < copies; ++i) std::memcpy(m_input + i * m_input_len, job.input, m_input_len);

  if (job.external_nonce) {
    m_nonce_step = job.thread_num;
    if (!job.is_set_nonce) return;
    if (job.dev == DEV::PEARLHASH_GPU) {
      m_nonce64 = job.pearlhash_seed_start;
      return;
    }
    uint64_t start_nonce = job.nonce + job.thread_id;
    if (m_target &&
        !mom::job_boundary::nonce_with_offset<uint64_t>(job.nonce, job.thread_id, 1, job.nicehash_mask, start_nonce))
      throw std::string("Initial worker nonce overflows");
    m_nonce64 = start_nonce;
    return;
  }

  m_nonce_step = job.thread_num * (job.single_blob ? m_batch : job.nonce_unit);
  if (!job.is_set_nonce) return;
  const bool big_endian = mom::job_boundary::nonce_big_endian(job.algo_str, m_input_len);
  const auto first_batch = [&](auto base) {
    return job.single_blob ? first_blob_batch(base, big_endian) : first_lane_batch(base, m_input, job.nonce_unit);
  };
  if (m_nonce_bytes == 4) m_nonce32 = first_batch(static_cast<uint32_t>(job.nonce));
  else m_nonce64 = first_batch(job.nonce);
}

// Validate a job/bench/test message and switch the worker to it. Key and layout validation runs before any state
// changes, so such a rejection keeps the previous job running.
void Core::set_job(const JobMode mode, const MessageValues& v, std::function<void(void)> fn_extra_setup) {
  const ParsedJob job = parse_and_validate_job(mode, v);
  const bool is_algo_changed = m_algo_str != job.algo_str;
  const bool same_shape = same_job_shape(mode, job);
  const bool same_hashrate_domain = same_shape && (m_has_fn || job.dev == DEV::RX_CPU);
  const bool same_compute_input =
      same_shape && m_has_fn && job.input_hex == m_input_hex && m_nonce_prefix == job.nonce_prefix;
  if (m_dev == DEV::RX_CPU) { stop_rx_threads(); }
  if (same_compute_input) {
    // A new Karlsen token can replace identical work. Keep the nonce cursor but retire its generation.
    if (m_dev == DEV::KARLSENHASHV2_GPU) {
      m_has_fn = false;
      next_job_ref();
    }
    // Pools can retarget c29 by sending the same work with a new target/job id.
    m_job_mode = mode;
    if (mode != JobMode::mine) clear_mining_state();
    fn_extra_setup();
    if (m_dev == DEV::KARLSENHASHV2_GPU) m_has_fn = true;
    return;
  }

  // A failed replacement leaves the loop idle instead of dispatching the previous function against released state.
  clear_fn(!same_hashrate_domain);
  next_job_ref();
  if (m_batch != job.batch || m_mem_size != job.mem_size || m_seed_hex != job.seed_hex || is_algo_changed ||
      m_dev != job.dev) {
    if (m_dev == DEV::RX_CPU && job.dev == DEV::RX_CPU && m_seed_hex != job.seed_hex) m_vms.clear();
    free_memory(m_batch != job.batch || m_dev != job.dev || (job.has_gpu_algo && is_algo_changed),
                m_mem_size != job.mem_size, m_dev == DEV::RX_CPU && (job.dev != DEV::RX_CPU || is_algo_changed));
    try {
      if (!job.has_gpu_algo && !m_lpads) m_lpads = alloc_huge_mem(allocation_size(job.batch, job.mem_size));
      if (job.dev == DEV::RX_CPU) setup_rx_resources(job, is_algo_changed);
      else setup_job_buffers(job);
      m_batch = job.batch;
      m_mem_size = job.mem_size;
      m_seed_hex = job.seed_hex;
      m_algo_str = job.algo_str;
    } catch (...) {
      // Use the new batch count for cleanup and force allocation and seed initialization on retry.
      m_batch = job.batch;
      free_memory();
      m_algo_str.clear();
      throw;
    }
  }

  apply_job_metadata(mode, job);
  if (mode != JobMode::mine) clear_mining_state();
  fn_extra_setup();
  m_nonce_exhausted = false;
  m_nonce32 = 0;
  m_nonce64 = 0;
  if (job.dev == DEV::RX_CPU) {
    start_rx_workers(job);
    return;
  }
  init_job_nonces(job);
  m_fn = job.fn;
  m_has_fn = true;
}
