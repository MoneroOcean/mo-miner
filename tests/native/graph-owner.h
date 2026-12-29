// Core fields used by both graph solvers. Each fixture includes its locally extracted dispatch, catch and
// accounting blocks inside compute(), with either C29 telemetry or C30 result publication and nonce commit.
// The generated compute-catch.inc supplies the closing brace of the try block in each method.
#pragma once

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#define MOM_TEST_CUSTOM_EVENT
#define MOM_TEST_CUSTOM_QUEUE
#include "fault-harness.h"
#include "submitted-worker.h"

// Count a dispatch at the common Cuckaroo ABI before entering the corresponding solver.
static int call(unsigned, unsigned, const uint8_t*, unsigned, uint8_t*, uint32_t*, uint64_t*, const std::string&);

enum class DEV { C29_GPU, C30_GPU, PEARLHASH_GPU, AUTOLYKOS2_GPU, ZCASH_EQUIHASH_GPU, BEAMHASH3_GPU };
static uint64_t pearlhash_attempt_hashes(unsigned, unsigned, unsigned, unsigned) { return 0; }
static std::atomic<uint64_t> m_hash_count{0};

// Poison both outputs before dispatch so a partial commit is observable after a cleanup fault.
template <class State> struct GraphFixture : SubmittedState<State> {
  uint8_t output[HASH_LEN];
  uint32_t edges[42];
  uint64_t nonce = 71;

  explicit GraphFixture(uint32_t sentinel) {
    std::memset(output, 23, sizeof(output));
    std::fill_n(edges, 42, sentinel);
  }
};

struct GraphOwner {
  const DEV m_dev;
  const std::string m_algo_str, m_dev_str = "fixture";
  static constexpr bool is_test = false, is_gpu = true, loop_stats = true;
  static constexpr unsigned dispatch_job_ref = 9, m_batch = 1;
  std::atomic<unsigned> m_job_ref{dispatch_job_ref};
  void (*drain_preview)(unsigned, const std::string&) = nullptr;
  struct Shape {
    unsigned nonce_bytes, cuckaroo_proof_size, input_len;
    unsigned pearlhash_n = 1, pearlhash_k = 1, pearlhash_rank = 1;
    uint64_t nicehash_mask = 0;
  };
  struct {
    decltype(&call) gpu_cuckaroo = call;
  } m_fn{};

  void compute(uint8_t* m_output, void* m_gpu_aux);

  // Queued graphs count immediately. The faulted call itself must never commit.
  static void check_dispatch(int faulted_call, const char* detail) {
    require(calls == (faulted_call ? faulted_call : 2), "Core dispatched past a faulted graph");
    require(m_hash_count == static_cast<uint64_t>(faulted_call ? faulted_call - 1 : 2), "Core hash count changed");
    require(worker_outcome(faulted_call != 0), "Core report or clear count changed");
    if (faulted_call)
      require(last_device_failed && last_error == std::string("Compute function exception: ") + detail,
              "Core lost the original fault or its device failure");
  }
};
