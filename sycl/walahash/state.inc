// Per-device USM and backend scratch ownership; callers hold State::mutex.
class State {
public:
  sycl::device device;
  sycl::queue queue;
  UsmPtr<uint8_t> matrix, input, target;
  uint8_t matrix_seed[32]{};
  UsmPtr<PowHits<>> result;
  bool matrix_ready = false;
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const int cuda_sm = mom::nvidia::compute_capability(device);
#endif
  std::mutex mutex;
#ifdef MOM_SYCL_HAS_HIP
  WalaHashAmdHash amd_hash;
  WalaHashAmdWmma amd_wmma;
  int amd_fold = -1; // the fused HIP kernel's theta fold (walahash_amd_fold), queried once
  int amd_packed = -1; // the fused HIP kernel's packed form (walahash_amd_packed), queried once

  // mom::amd::prefers_walahash_amd_packed for this device, MOM_WALAHASH_AMD_PACKED=0 or 1 overriding it.
  bool walahash_amd_packed() {
    if (amd_packed < 0) {
      bool packed = false;
#if defined(MOM_SYCL_ADAPTIVECPP)
      try {
        std::string architecture;
        packed = mom_is_hip(device) && mom::hip_queue_architecture(queue, architecture, nullptr) &&
                 mom::amd::prefers_walahash_amd_packed(architecture);
      } catch (...) {
        // Optional performance information must not make an otherwise usable device fail.
      }
#endif
      amd_packed = mom_env_flag("MOM_WALAHASH_AMD_PACKED").value_or(packed) ? 1 : 0;
    }
    return amd_packed != 0;
  }

  // mom::amd::prefers_walahash_theta_fold for this device, MOM_WALAHASH_AMD_FOLD=0 or 1 overriding it.
  bool walahash_amd_fold() {
    if (amd_fold < 0) {
      bool fold = false;
#if defined(MOM_SYCL_ADAPTIVECPP)
      try {
        std::string architecture;
        fold = mom_is_hip(device) && mom::hip_queue_architecture(queue, architecture, nullptr) &&
               mom::amd::prefers_walahash_theta_fold(architecture);
      } catch (...) {
        // Optional performance information must not make an otherwise usable device fail.
      }
#endif
      amd_fold = mom_env_flag("MOM_WALAHASH_AMD_FOLD").value_or(fold) ? 1 : 0;
    }
    return amd_fold != 0;
  }
#endif
#if defined(WALAHASH_ESIMD) || defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || \
    defined(MOM_SYCL_HAS_HIP)
  Blake3Cv prehash_cv{};
#endif
#if defined(WALAHASH_ESIMD) || defined(MOM_SYCL_HAS_HIP)
  UsmPtr<uint8_t> hashes, mixed;
  unsigned capacity = 0;
#if defined(WALAHASH_ESIMD)
  UsmPtr<uint8_t> vectors;
#endif
#endif
  // Create per-device in-order ownership and fixed work buffers.
  explicit State(const std::string& dev) : device(get_dev(dev)), queue(device, sycl::property::queue::in_order{}) {
    if (!mom_has_usm_device(device)) throw std::string("walahash requires SYCL device USM");
    const char* const failure = "Can't allocate walahash buffers";
    matrix = mom_usm_alloc<uint8_t>(queue, 4096, false, failure);
    input = mom_usm_alloc<uint8_t>(queue, 72, false, failure);
    target = mom_usm_alloc<uint8_t>(queue, 32, false, failure);
    result = mom_usm_alloc<PowHits<>>(queue, 1, false, failure);
  }

  // Drain outstanding kernels before the members release their USM.
  ~State() {
    sycl_cleanup_noexcept("walahash wait", [&] { queue.wait_and_throw(); });
  }
#if defined(WALAHASH_ESIMD) || defined(MOM_SYCL_HAS_HIP)
  // Grow nonce scratch to the padded backend capacity; a failed allocation leaves capacity zero.
  void ensure(unsigned count) {
    if (count <= capacity) return;
    constexpr unsigned alignment =
#if defined(MOM_SYCL_HAS_HIP)
        64;
#else
        16;
#endif
    const unsigned next_capacity = mom_round_up_size(count, alignment);
    queue.wait_and_throw();
    capacity = 0;
    const char* const failure = "Can't allocate accelerated walahash buffers";
#if defined(WALAHASH_ESIMD)
    vectors.reset();
#endif
    mixed.reset();
    hashes.reset();
#if defined(WALAHASH_ESIMD)
    vectors = mom_usm_alloc<uint8_t>(queue, static_cast<size_t>(next_capacity) * 64, false, failure);
#endif
    hashes = mom_usm_alloc<uint8_t>(queue, static_cast<size_t>(next_capacity) * 32, false, failure);
    mixed = mom_usm_alloc<uint8_t>(queue, static_cast<size_t>(next_capacity) * 32, false, failure);
    capacity = next_capacity;
  }
#endif
};
