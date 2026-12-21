// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include "async-worker.h"
#include "job-boundary.h"
#include "crypto/common/VirtualMemory.h"
#include "crypto/cn/CnHash.h"
#include "crypto/randomx/randomx.h"
#include "consts.h"
#include "../sycl/lib.h"

#include <memory>
#include <thread>
#include <vector>

// GPU call shapes are the maintained entry declarations in sycl/lib.h; each alias names one entry
// of its family, and every other member must keep the same signature to fill the FN slot.
using gpu_cn_hash_fun = decltype(&::cn_gpu);
using gpu_cuckaroo_solve_fun = decltype(&::c29);
using gpu_progpow_hash_fun = decltype(&::kawpow);
// Etchash returns a mix hash and accepts an epoch seed. Other algorithms sharing this call
// shape can leave either buffer unused.
using gpu_hash_with_mix_and_seed_fun = decltype(&::etchash);
using gpu_autolykos2_hash_fun = decltype(&::autolykos2);
// PearlHash extends the Autolykos2 call shape with backend, matrix, and certificate controls.
// pseed carries the search seed; a hit exposes its PlainProof and trusted-share claim together.
using gpu_pearlhash_hash_fun = decltype(&::pearlhash);
// Zcash-family and Beam Equihash solvers share this call shape. Each solver owns its header
// layout, uses pnonce as the current counter, and writes proofs into solution_out.
using gpu_equihash_solve_fun = decltype(&::zhash);
struct FN {
  xmrig::cn_hash_fun cpu{};
  gpu_cn_hash_fun gpu_cn{};
  gpu_cuckaroo_solve_fun gpu_cuckaroo{};
  gpu_progpow_hash_fun gpu_progpow{};
  gpu_hash_with_mix_and_seed_fun gpu_hash{};
  gpu_autolykos2_hash_fun gpu_autolykos2{};
  gpu_pearlhash_hash_fun gpu_pearlhash{};
  gpu_equihash_solve_fun gpu_equihash{};
};

enum class JobMode {
  mine,
  bench,
  test,
};

// "<context>: <detail>" for the exception being handled (call only from a catch block). Commands
// throw std::string; SYCL, allocation and system failures derive from std::exception.
inline std::string describe_current_exception(const char* const context) {
  try {
    throw;
  } catch (const std::string& error) {
    return std::string(context) + ": " + error;
  } catch (const std::exception& error) { return std::string(context) + ": " + error.what(); } catch (...) {
    return context;
  }
}

struct RandomXVmDeleter {
  void operator()(randomx_vm* const vm) const noexcept {
    if (vm) { randomx_destroy_vm(vm); }
  }
};

// These routes use the Ethash DAG construction and 32-byte header hash followed by the nonce.
inline bool is_ethash_dag_gpu_dev(const DEV dev) { return dev == DEV::PROGPOW_GPU || dev == DEV::ETHASH_FAMILY_GPU; }
// These hit-list searches always hash a 32-byte header followed by their nonce.
inline bool is_nonce_at_32_gpu_dev(const DEV dev) { return is_ethash_dag_gpu_dev(dev) || dev == DEV::AUTOLYKOS2_GPU; }
// Single-header hash searches: a test returns one hash, mining returns a list of hit nonces.
inline bool is_hit_list_gpu_dev(const DEV dev) {
  return is_nonce_at_32_gpu_dev(dev) || dev == DEV::FISHHASH_GPU || dev == DEV::KARLSENHASHV2_GPU ||
         dev == DEV::MISC_GPU || dev == DEV::VERTHASH_GPU;
}
// Equihash solvers return proofs out-of-band instead of running a conventional hash loop.
inline bool is_equihash_gpu_dev(const DEV dev) { return dev == DEV::ZCASH_EQUIHASH_GPU || dev == DEV::BEAMHASH3_GPU; }

struct EquihashSpec {
  const char* algo;
  unsigned solution_size;
  bool compact_size_prefix;
};

// Submission proof size and CompactSize framing for each supported Equihash algorithm.
inline const EquihashSpec* equihash_spec(const std::string_view algo) {
  static constexpr EquihashSpec table[] = {
      {"equihash192_7", 400, true},
      {"zhash", 100, true},
      {"zelhash", 52, true},
      {"beamhash3", 104, false},
  };
  for (const auto& entry : table) {
    if (entry.algo == algo) return &entry;
  }
  return nullptr;
}
// GPU pow devices that allocate a single small input blob + small output (not a per-batch buffer).
// Equihash also has an out-of-band proof buffer.
inline bool is_small_blob_gpu_dev(const DEV dev) {
  return is_hit_list_gpu_dev(dev) || dev == DEV::PEARLHASH_GPU || dev == DEV::C30_GPU || is_equihash_gpu_dev(dev);
}

class Core : public AsyncWorker {
  static constexpr unsigned HASHRATE_COUNTER_INTERVAL = 10; // iterations to skip to update/check hashrate
  inline static std::atomic<unsigned> s_job_ref_source{0};
  FN m_fn;
  DEV m_dev;
  xmrig::VirtualMemory *m_lpads, *m_rx_cache_mem, *m_rx_dataset_mem;
  void* m_gpu_aux; // Host output for cycle edges, Equihash proofs/test rows, or hit-list mix hashes.
  struct cryptonight_ctx** m_ctx;
  uint8_t *m_input, *m_output;
  uint8_t m_target_bin[HASH_LEN]{}, m_seed[HASH_LEN]{}, m_pearlhash_base_target_bin[HASH_LEN]{};
  std::atomic<unsigned> m_job_ref;
  // Scalar layout and work parameters that must all match before a retarget can reuse computation.
  struct JobShape {
    unsigned height = 0, input_len = 0, nonce_bytes = 4, nonce_offset = 39, thread_id = 0, thread_num = 1,
             cuckaroo_proof_size = 32, pearlhash_n = 131072, pearlhash_k = 4096, pearlhash_rank = 256,
             pearlhash_cert_version = 3;
    uint32_t pearlhash_seed_stride = 1, pearlhash_seed_start = 0;
    uint64_t nicehash_mask = 0;

    bool operator==(const JobShape&) const = default;
  };
  JobShape m_shape;
  unsigned m_batch, m_mem_size, m_nonce_step;
  // The next batch start, or the final nonce of the prepared batch once exhausted.
  uint32_t m_nonce32;
  uint64_t m_nonce64, m_nonce_prefix, m_target, m_timestamp;
  std::atomic<uint64_t> m_hash_count;
  std::string m_algo_str, m_dev_str, m_seed_hex, m_input_hex, m_pool_id, m_worker_id, m_job_id, m_job_token,
      m_header_hash, m_backend;
  bool m_has_fn, m_is_rx_jit, m_nonce_exhausted, m_pearlhash_has_base_target;
  JobMode m_job_mode;
  randomx_cache* m_rx_cache;
  randomx_dataset* m_rx_dataset;
  std::vector<std::thread> m_rx_threads;
  std::vector<std::unique_ptr<randomx_vm, RandomXVmDeleter>> m_vms;
  static void join_threads(std::vector<std::thread>& threads) noexcept {
    for (auto& thread : threads) {
      if (thread.joinable()) { thread.join(); }
    }
  }
  inline uint8_t* nonce_address(uint8_t* const input, const unsigned batch = 0) const {
    return input + (batch * m_shape.input_len) + m_shape.nonce_offset;
  }
  inline uint8_t* nonce_address(const unsigned batch = 0) const { return nonce_address(m_input, batch); }

  // last nonce reached on the current device; pearlhash keeps its 64-bit search seed in m_nonce64
  inline uint64_t last_nonce() const {
    if (m_dev == DEV::RX_CPU) { return 0; }
    return (m_shape.nonce_bytes == 4 && m_dev != DEV::PEARLHASH_GPU) ? m_nonce32 : m_nonce64;
  }

  // Read the most-significant uint64_t of the 32-byte hash as a little-endian word.
  inline uint64_t result_word(const uint8_t* const output, const unsigned batch) const {
    return mom::job_boundary::load_nonce<uint64_t>(output + (batch * HASH_LEN) + HASH_LEN - sizeof(uint64_t), false);
  }
  inline uint64_t result_word(const unsigned batch = 0) const { return result_word(m_output, batch); }

  // Return the start of the batch after one starting at `first`. While mining, a batch that would
  // leave the counter range or the pool-owned mask sets m_nonce_exhausted and returns the final
  // nonce of the current batch instead (bench/test nonces may wrap freely).
  template <typename UInt>
  inline UInt next_nonce_after_batch(UInt first, uint64_t count, uint64_t lane_stride, uint64_t batch_stride,
                                     UInt protected_mask) {
    if (!m_target) return static_cast<UInt>(first + static_cast<UInt>(batch_stride));
    UInt last = first, next = first;
    if (!mom::job_boundary::next_nonce_batch(first, count, lane_stride, batch_stride, protected_mask, last, next)) {
      m_nonce_exhausted = true;
      return last;
    }
    return next;
  }

  // Write the current single-blob start nonce and compute the following batch start.
  template <typename UInt> UInt prepare_blob_batch(UInt first, bool big_endian) {
    mom::job_boundary::store_nonce(nonce_address(), first, big_endian);
    return next_nonce_after_batch(first, m_batch, 1, m_nonce_step, static_cast<UInt>(m_shape.nicehash_mask));
  }

  // Write big-endian nonces first + i * m_nonce_step across all lanes and return the next start.
  template <typename UInt> UInt prepare_lane_batch(UInt first) {
    for (unsigned i = 0; i != m_batch; ++i)
      mom::job_boundary::store_nonce(nonce_address(i), static_cast<UInt>(first + static_cast<UInt>(i) * m_nonce_step),
                                     true);
    return next_nonce_after_batch(first, m_batch, m_nonce_step, static_cast<uint64_t>(m_batch) * m_nonce_step,
                                  static_cast<UInt>(m_shape.nicehash_mask));
  }

  static std::string bin2hex(const uint8_t* data, size_t size);
  void send_msg(const std::string& key, MessageValues values);
  void send_error(const std::string& str, bool device_failed = false);
  void send_result(uint64_t nonce, const uint8_t* hash, MessageValues fields = {});
  void send_cycle_result(uint64_t nonce);
  void send_last_nonce(uint64_t nonce, unsigned noncebytes, const std::string& pool_id, const std::string& job_id,
                       const std::string& job_token);
  bool send_gpu_hits(int hits, const uint64_t* nonces);
  void send_equihash_results(uint64_t nonce, unsigned solution_size, bool compact_size_prefix);
  void advance_blob_nonce();
  template <typename UInt> void finish_lane_batch(UInt& nonce, int dev_sols, uint64_t dev_nonce);
  template <typename UInt> UInt first_blob_batch(UInt base, bool big_endian);
  template <typename UInt> UInt first_lane_batch(UInt base, uint8_t* input, unsigned nonce_unit);
  void stop_rx_threads() noexcept;
  void free_memory(const bool layout_changed = true, const bool is_mem_size_changed = true,
                   const bool is_free_rx = true);
  void clear_fn(bool reset_hashrate = true);
  struct ParsedJob;
  static ParsedJob parse_and_validate_job(JobMode mode, const MessageValues& v);
  bool same_job_shape(JobMode mode, const ParsedJob& job) const noexcept;
  void clear_mining_state();
  void apply_job_metadata(JobMode mode, const ParsedJob& job);
  void setup_rx_resources(const ParsedJob& job, bool is_algo_changed);
  void setup_job_buffers(const ParsedJob& job);
  void start_rx_workers(const ParsedJob& job);
  void init_job_nonces(const ParsedJob& job);
  void set_job(JobMode mode, const MessageValues& v, std::function<void(void)> fn_extra_setup);
  void replace_job(JobMode mode, const MessageValues& v, std::function<void(void)> fn_extra_setup = []() {});
  void get_algo_params(const MessageValues& v);
  void prepare(const Message& first) override;
  bool process_message(const std::string& type, const MessageValues& v);

  inline void next_job_ref() {
    m_job_ref.store(s_job_ref_source.fetch_add(1, std::memory_order_relaxed), std::memory_order_relaxed);
  }

public:
  explicit Core(std::unique_ptr<WorkerEvents> events)
      : AsyncWorker(std::move(events)), m_dev(DEV::CPU), m_lpads(nullptr), m_rx_cache_mem(nullptr),
        m_rx_dataset_mem(nullptr), m_gpu_aux(nullptr), m_ctx(nullptr), m_input(nullptr), m_output(nullptr),
        m_job_ref(s_job_ref_source.fetch_add(1, std::memory_order_relaxed)), m_batch(0), m_mem_size(0), m_nonce_step(1),
        m_nonce32(0), m_nonce64(0), m_nonce_prefix(0), m_target(0), m_timestamp(0), m_hash_count(0), m_has_fn(false),
        m_is_rx_jit(true), m_nonce_exhausted(false), m_pearlhash_has_base_target(false), m_job_mode(JobMode::mine),
        m_rx_cache(nullptr), m_rx_dataset(nullptr) {}

  ~Core() override {
    // The worker's close handler still needs the derived resources and job metadata.
    stop();
  }

  void Execute() override;
};
