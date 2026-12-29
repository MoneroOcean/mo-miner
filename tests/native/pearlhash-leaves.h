#pragma once

// Included after the fixture's own host.inc so mutations and production builds use the same leaf setup.
namespace mom_pearlhash {
static std::vector<CV> leaf_cvs(char which, uint32_t seed, int m, int n, int k, const uint8_t* key,
                                bool positive_inputs = false, bool prefix = false) {
  const size_t total = checked_elements(which == 'A' ? m : n, k, "fixture matrix");
  const size_t count = checked_chunk_count(total, "fixture matrix");
  std::vector<CV> result(count);
  uint8_t chunk[1024];
  for (size_t i = 0; i < count; ++i) {
    const size_t len = gen_leaf(which, seed, i, m, n, k, chunk, positive_inputs, prefix);
    pearlhash_b3::chunk_cv(chunk, static_cast<uint32_t>(len), static_cast<uint64_t>(i), key, result[i].data());
  }
  return result;
}

static CV merged_root(const std::vector<CV>& leaves, const uint8_t* key) {
  CV result{};
  if (leaves.size() > UINT32_MAX) throw std::string("invalid leaf count");
  pearlhash_b3::merge_root(reinterpret_cast<const uint8_t*>(leaves.data()), uint32_t(leaves.size()), key,
                           result.data());
  return result;
}
} // namespace mom_pearlhash
