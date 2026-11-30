class FishDagKernel;
// Generate a bounded dataset slice; callers retire chunks to limit watchdog exposure.
static sycl::event submit_fishhash_dag_gen(sycl::queue& q, const uint64_t* __restrict d_cache,
                                           uint64_t* __restrict d_dag, uint32_t start,
                                           uint32_t count) {
  constexpr unsigned WG = 64;
  const size_t global = mom_round_up_size(count, WG);
  return q.submit([&](sycl::handler& h) {
    h.parallel_for<FishDagKernel>(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
                                  [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
                                    const uint32_t i = (uint32_t)it.get_global_id(0);
                                    if (i >= count)
                                      return;
                                    const uint32_t idx = start + i;
                                    uint64_t item[16];
                                    fish_dataset_item(d_cache, idx, item);
                                    for (unsigned k = 0; k < 16; ++k)
                                      d_dag[(size_t)idx * 16 + k] = item[k];
                                  });
  });
}

// Each cache round reads the newest previous node and the indexed parent before replacing this node.
static void build_light_cache_host(std::vector<uint64_t>& cache) {
  cache.resize(static_cast<size_t>(LIGHT_CACHE_NUM_ITEMS) * 8);
  uint64_t seed[4];
  for (unsigned i = 0; i < 4; ++i)
    seed[i] = load64_le_dev(FISH_SEED + 8 * i);
  keccak512<4>(cache.data(), seed);
  for (int i = 1; i < LIGHT_CACHE_NUM_ITEMS; ++i) {
    auto* node = cache.data() + static_cast<size_t>(i) * 8;
    keccak512<8>(node, node - 8);
  }
  for (int round = 0; round < LIGHT_CACHE_ROUNDS; ++round) {
    for (int i = 0; i < LIGHT_CACHE_NUM_ITEMS; ++i) {
      auto* node = cache.data() + static_cast<size_t>(i) * 8;
      const auto parent = static_cast<uint32_t>(node[0]) % LIGHT_CACHE_NUM_ITEMS;
      const auto previous = i == 0 ? LIGHT_CACHE_NUM_ITEMS - 1 : i - 1;
      uint64_t mixed[8];
      for (unsigned k = 0; k < 8; ++k)
        mixed[k] = cache[static_cast<size_t>(parent) * 8 + k] ^
                   cache[static_cast<size_t>(previous) * 8 + k];
      keccak512<8>(node, mixed);
    }
  }
}
