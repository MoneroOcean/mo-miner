// Shared by Etchash and the ProgPoW variants after ethash-dag.inc. The derived state drains
// work first, then frees its job input before the light cache, DAG and shared search result.
template <typename Result> struct EthashState : MomInOrderState {
  using MomInOrderState::MomInOrderState;
  const bool shared_io = mom_io_usm_shared(device);
  UsmPtr<Result> result;
  UsmPtr<uint32_t> dag, light_cache;
  uint64_t light_cache_words = 0, dag_words = 0;
  uint32_t input_cap = 0, epoch = UINT32_MAX;
};

// Validate dimensions before testing the cached key. A failed in-place rebuild must leave the old key invalid.
template <typename State>
bool ethash_epoch_ready(const State& state, const uint32_t epoch, const bool same_variant,
                        const uint64_t cache_bytes, const uint64_t dag_bytes, const unsigned item_bytes,
                        const char* const bad_epoch, const char* const too_large) {
  if (epoch >= ETHASH_MAX_EPOCH || !cache_bytes || !dag_bytes ||
      cache_bytes % ETHASH_HASH_BYTES != 0 || dag_bytes % item_bytes != 0)
    throw std::string(bad_epoch);
  const uint64_t words = dag_bytes / sizeof(uint32_t);
  if (!ethash_dag_words_addressable(words)) throw std::string(too_large);
  return state.epoch == epoch && same_variant && state.light_cache_words == cache_bytes / sizeof(uint32_t) &&
         state.dag_words == words && state.light_cache && state.dag;
}

template <typename State, typename GenerateDag, typename OnDagAllocated>
uint64_t rebuild_ethash_epoch(State& state, const uint64_t new_cache_bytes, const uint64_t new_dag_bytes,
                              const uint32_t seed_epoch, const unsigned dag_workgroup, const uint32_t chunk_nodes,
                              const char* const cache_failure, const char* const dag_failure,
                              const char* const upload_scope, GenerateDag&& generate_dag,
                              OnDagAllocated&& on_dag_allocated) {
  sycl::queue& queue = state.queue;
  const sycl::device& device = state.device;
  const bool shared_dag = state.shared_io;
  const uint64_t start_ms = mom_now_ms();
  const uint64_t new_light_cache_words = new_cache_bytes / sizeof(uint32_t);
  const uint64_t new_dag_words = new_dag_bytes / sizeof(uint32_t);
  const uint64_t new_dag_nodes = new_dag_bytes / (ETHASH_DAG_NODE_WORDS * sizeof(uint32_t));
  // An epoch larger than the device's memory can never be allocated, and AdaptiveCpp aborts the worker on the failed
  // allocation's recorded CUDA error; refuse it first with both sizes (MeowPow epoch 291: a 10.09 GiB DAG on 8 GB).
  if (!shared_dag) {
    const uint64_t memory = device.get_info<sycl::info::device::global_mem_size>();
    if (!mom_ethash_epoch_fits(new_dag_bytes, new_cache_bytes, memory)) {
      char text[192];
      std::snprintf(text, sizeof(text), "%s: DAG %.2f GiB and light cache %.1f MiB exceed the device's %.2f GiB",
                    dag_failure, static_cast<double>(new_dag_bytes) / GiB, static_cast<double>(new_cache_bytes) / MiB,
                    static_cast<double>(memory) / GiB);
      throw std::string(text);
    }
  }
  std::vector<uint32_t> host_cache;
  compute_light_cache(host_cache, new_cache_bytes, seed_epoch, cache_failure);
  queue.wait_and_throw();
  mom_resize_usm(queue, state.light_cache, state.light_cache_words, new_light_cache_words, shared_dag, dag_failure);
  const bool fresh_dag = !state.dag || state.dag_words != new_dag_words;
  mom_resize_usm(queue, state.dag, state.dag_words, new_dag_words, shared_dag, dag_failure);
  on_dag_allocated(fresh_dag, new_dag_words);
  upload_ethash_light_cache(queue, device, state.light_cache, host_cache, shared_dag, upload_scope);
  const uint32_t light_nodes = static_cast<uint32_t>(new_light_cache_words / ETHASH_DAG_NODE_WORDS);
  generate_dag(queue, device, state.light_cache, light_nodes, state.dag, static_cast<uint32_t>(new_dag_nodes), dag_workgroup,
               chunk_nodes);
  return mom_now_ms() - start_ms;
}
