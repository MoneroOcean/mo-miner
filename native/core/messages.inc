// Definitions of RandomX's extern BLAKE2b hooks (xmrig/crypto/randomx/blake2/blake2.h); init_runtime()
// switches them to the SSE4.1/AVX2 versions when the CPU supports them.
void (*rx_blake2b_compress)(blake2b_state* S, const uint8_t* block) = rx_blake2b_compress_integer;
int (*rx_blake2b)(void* out, size_t outlen, const void* in, size_t inlen) = rx_blake2b_default;

struct MsrValue {
  uint64_t value, mask;
  MsrValue() {}
  MsrValue(const uint64_t value, const uint64_t mask = ~0) : value(value), mask(mask) {}
};
typedef std::map<uint32_t, MsrValue> MsrItems;
static const MsrItems msr_mod_zen4_zen5 = {{0xC0011020, MsrValue(0x0004400000000000ULL)},
                                           {0xC0011021, MsrValue(0x0004000000000040ULL, ~0x20ULL)},
                                           {0xC0011022, MsrValue(0x8680000401570000ULL)},
                                           {0xC001102b, MsrValue(0x2040cc10ULL)}};
static const std::map<xmrig::ICpuInfo::MsrMod, MsrItems> msr_mods = {
    {xmrig::ICpuInfo::MSR_MOD_RYZEN_17H, MsrItems{{0xC0011020, MsrValue(0ULL)},
                                                  {0xC0011021, MsrValue(0x40ULL, ~0x20ULL)},
                                                  {0xC0011022, MsrValue(0x1510000ULL)},
                                                  {0xC001102b, MsrValue(0x2000cc16ULL)}}},
    {xmrig::ICpuInfo::MSR_MOD_RYZEN_19H, MsrItems{{0xC0011020, MsrValue(0x0004480000000000ULL)},
                                                  {0xC0011021, MsrValue(0x001c000200000040ULL, ~0x20ULL)},
                                                  {0xC0011022, MsrValue(0xc000000401570000ULL)},
                                                  {0xC001102b, MsrValue(0x2000cc10ULL)}}},
    {xmrig::ICpuInfo::MSR_MOD_RYZEN_19H_ZEN4, msr_mod_zen4_zen5},
    {xmrig::ICpuInfo::MSR_MOD_RYZEN_1AH_ZEN5, msr_mod_zen4_zen5},
    {xmrig::ICpuInfo::MSR_MOD_INTEL, MsrItems{{0x1a4, MsrValue(0xf)}}}};

// Lower-case hex of `size` bytes, as the controller expects for hashes, proofs and test rows.
std::string Core::bin2hex(const uint8_t* const data, const size_t size) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string hex(size * 2, '0');
  for (size_t i = 0; i < size; ++i) {
    hex[i * 2] = digits[data[i] >> 4];
    hex[i * 2 + 1] = digits[data[i] & 0xF];
  }
  return hex;
}

void Core::send_msg(const std::string& key, MessageValues values) {
  debug_async_worker("Core::send_msg ", key);
  sendToNode(Message(key, std::move(values)));
  debug_async_worker("Core::send_msg done ", key);
}

// device_failed marks an exception from a device dispatch. Its context may be lost for good (a driver GPU reset leaves
// every later submission failing at once), so the controller replaces this worker process rather than resubmitting.
// The job's progress goes first, as on close: the replacement resumes past it even if this process dies while closing.
void Core::send_error(const std::string& str, const bool device_failed) {
  if (device_failed && last_nonce())
    send_last_nonce(last_nonce(), m_shape.nonce_bytes, m_pool_id, m_job_id, m_job_token);
  MessageValues values{{"message", str}};
  if (device_failed) values["device_failed"] = "1";
  send_msg("error", std::move(values));
}

// Format a nonce as fixed-width little-endian-display hex: 8 digits for 4-byte nonces, else 16.
static std::string nonce_to_hex(const uint64_t nonce, const unsigned noncebytes) {
  char hex[sizeof(uint64_t) * 2 + 1];
  if (noncebytes == 4) {
    snprintf(hex, sizeof(hex), "%08x", static_cast<uint32_t>(nonce));
  } else {
    snprintf(hex, sizeof(hex), "%016" PRIx64, nonce);
  }
  return hex;
}

// Attach common submit metadata to the owning solver's proof, commitment or mix fields.
void Core::send_result(const uint64_t nonce, const uint8_t* const hash, MessageValues values) {
  values["nonce"] = nonce_to_hex(nonce, m_shape.nonce_bytes);
  if (hash) values["hash"] = bin2hex(hash, HASH_LEN);
  values["pool_id"] = m_pool_id;
  values["worker_id"] = m_worker_id;
  values["job_id"] = m_job_id;
  if (!m_job_token.empty()) { values["job_token"] = m_job_token; }
  if (!m_header_hash.empty()) { values["header_hash"] = m_header_hash; }
  send_msg("result", std::move(values));
}

// A cycle proof is a sequence of fixed-width hexadecimal edge indices in solver order.
void Core::send_cycle_result(const uint64_t nonce) {
  const auto* const edges = static_cast<const uint32_t*>(m_gpu_aux);
  MessageValues fields;
  auto& proof = fields["edges"];
  proof.reserve(m_shape.cuckaroo_proof_size * 8);
  for (unsigned i = 0; i < m_shape.cuckaroo_proof_size; ++i) proof += nonce_to_hex(edges[i], 4);
  send_result(nonce, m_output, std::move(fields));
}

// Report every hit of a single-blob GPU dispatch (benchmarks report none). Each slot holds a
// distinct nonce of the batch, so no nonce is sent twice. Returns false after reporting an
// impossible hit count; the caller then stops the function instead of trusting its buffers.
bool Core::send_gpu_hits(const int hits, const uint64_t* const nonces) {
  const auto* const mix_hash = static_cast<const uint8_t*>(m_gpu_aux);
  const bool valid = mom::job_boundary::for_each_gpu_hit(hits, GPU_MAX_HITS, [&](unsigned i) {
    if (!m_target) return;
    MessageValues fields;
    if (mix_hash) fields["mix_hash"] = bin2hex(mix_hash + i * HASH_LEN, HASH_LEN);
    send_result(nonces[i], m_output + i * HASH_LEN, std::move(fields));
  });
  if (!valid) send_error("Invalid " + m_algo_str + " GPU hit count " + std::to_string(hits));
  return valid;
}

// Send each proof an Equihash solver left in m_gpu_aux as [count:u8][count * solution_size bytes]. ZIP-301 pools take
// each proof with its CompactSize length prefix (1 byte below 253, else 0xfd plus a little-endian uint16); Beam takes
// the bare solution. A count beyond the buffer is an invalid solver result and is reported instead.
void Core::send_equihash_results(const uint64_t nonce, const unsigned solution_size, const bool compact_size_prefix) {
  const uint8_t* const solutions = static_cast<const uint8_t*>(m_gpu_aux);
  const unsigned count = solutions[0];
  uint8_t submit[3 + 400];
  if (!solution_size || solution_size > sizeof(submit) - 3) {
    send_error("Invalid " + m_algo_str + " solution size");
    return;
  }
  const unsigned capacity = (EQUIHASH_SOL_BUFFER_LEN - 1) / solution_size;
  if (count > capacity) {
    send_error("Invalid " + m_algo_str + " solution count");
    return;
  }

  const unsigned prefix_size =
      compact_size_prefix ? mom::job_boundary::write_compact_size16(static_cast<uint16_t>(solution_size), submit) : 0;
  for (unsigned i = 0; i < count; ++i) {
    const uint8_t* proof = solutions + 1 + static_cast<size_t>(i) * solution_size;
    if (compact_size_prefix) {
      std::memcpy(submit + prefix_size, proof, solution_size);
      proof = submit;
    }
    send_result(nonce, nullptr, {{"solution", bin2hex(proof, prefix_size + solution_size)}});
  }
}

// Report how far a pool job got so the controller can resume it later; bench/test jobs have no
// pool ids and report nothing.
void Core::send_last_nonce(const uint64_t nonce, const unsigned noncebytes, const std::string& pool_id,
                           const std::string& job_id, const std::string& job_token) {
  if (pool_id.empty() || job_token.empty()) { return; }
  MessageValues result;
  result["nonce"] = nonce_to_hex(nonce, noncebytes);
  result["pool_id"] = pool_id;
  result["job_id"] = job_id;
  result["job_token"] = job_token;
  send_msg("last_nonce", std::move(result));
}

void Core::stop_rx_threads() noexcept {
  if (m_rx_threads.empty()) { return; }
  next_job_ref();
  join_threads(m_rx_threads);
  m_rx_threads.clear();
}

// A layout change replaces the per-job buffers. CPU contexts point into the large pages,
// and RandomX VMs and threads must stop before any memory they reference is released.
void Core::free_memory(const bool layout_changed, const bool is_mem_size_changed, const bool is_free_rx) {
  if (layout_changed || is_mem_size_changed || is_free_rx) {
    stop_rx_threads();
    m_vms.clear();
  }
  if (layout_changed || is_mem_size_changed) delete std::exchange(m_lpads, nullptr);
  if (layout_changed) {
    _mm_free(std::exchange(m_input, nullptr));
    _mm_free(std::exchange(m_output, nullptr));
    _mm_free(std::exchange(m_gpu_aux, nullptr));
  }
  if (m_ctx && (layout_changed || is_mem_size_changed)) {
    xmrig::CnCtx::release(m_ctx, m_batch);
    delete[] std::exchange(m_ctx, nullptr);
  }
  if (is_free_rx) {
    if (m_rx_dataset) {
      randomx_release_dataset(m_rx_dataset);
      m_rx_dataset = nullptr;
    }
    if (m_rx_cache) {
      randomx_release_cache(m_rx_cache);
      m_rx_cache = nullptr;
    }
    delete std::exchange(m_rx_dataset_mem, nullptr);
    delete std::exchange(m_rx_cache_mem, nullptr);
  }
}

void Core::clear_fn(const bool reset_hashrate) {
  m_fn = {};
  m_has_fn = false;
  if (reset_hashrate) {
    m_timestamp = 0;
    m_hash_count.store(0, std::memory_order_relaxed);
  }
}
