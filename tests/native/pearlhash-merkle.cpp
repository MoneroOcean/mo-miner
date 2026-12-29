#define MOM_TEST_CUSTOM_QUEUE
#include "fault-harness.h"
#include "sycl/blake3-device.inc"
#include "sycl/pearlhash/blake3.inc"

namespace fixture {
struct State {
  uint8_t* base;
  const uint8_t* leaves;
  size_t n, capacity;
  bool prefix;
  size_t cnt = n, rd = 0, wr = n, first = n, second = n + (n + 1) / 2, parent_writes = 0, root_index = size_t(-1);
  unsigned roots = 0;
  std::vector<uint8_t> written{};
};
State* active = nullptr;
[[noreturn]] void fail(const char* text) { throw std::runtime_error(text); }
size_t index_of(const uint8_t* p) {
  const uintptr_t begin = reinterpret_cast<uintptr_t>(active->base);
  const uintptr_t at = reinterpret_cast<uintptr_t>(p);
  const size_t capacity = active->capacity;
  if (at < begin || at - begin > capacity * 32 - 32 || (at - begin) % 32) fail("CV access outside Merkle allocation");
  return (at - begin) / 32;
}
} // namespace fixture

namespace pearlhash_b3 {
void checked_parent_cv(const uint8_t* left, const uint8_t* right, const uint8_t* key, bool root, uint8_t* out) {
  auto& s = *fixture::active;
  const size_t li = fixture::index_of(left), ri = fixture::index_of(right), oi = fixture::index_of(out);
  if (li < s.rd || ri != li + 1 || ri >= s.rd + s.cnt || (li - s.rd) % 2 || oi < s.wr || oi >= s.wr + s.cnt / 2 ||
      oi < s.n || (s.prefix && root))
    fixture::fail(s.prefix ? "retained parent range mismatch" : "parent range or cached-leaf invariant failed");
  if (s.written[oi]) fixture::fail(s.prefix ? "duplicate retained parent writer" : "duplicate parent writer");
  s.written[oi] = 1;
  ++s.parent_writes;
  if (root) {
    ++s.roots;
    s.root_index = oi;
  }
  parent_cv(left, right, key, root, out);
}
} // namespace pearlhash_b3

namespace sycl {
struct queue {
  bool reverse;
  template <class F> void parallel_for(range<1> r, F body) {
    auto& s = *fixture::active;
    const size_t pairs = s.cnt / 2, parents = pairs + s.cnt % 2;
    if (s.prefix && (s.cnt <= 2 || s.cnt % 2 || r.size != pairs)) fixture::fail("wrong retained parent launch size");
    if (r.size != parents) fixture::fail("wrong parent launch size");
    std::array<uint8_t, 32> tail{};
    if (s.cnt % 2) std::memcpy(tail.data(), s.base + (s.rd + s.cnt - 1) * 32, 32);
    s.written.assign(s.capacity, 0);
    s.parent_writes = 0;
    for (size_t i = 0; i < r.size; ++i) body(id<1>{reverse ? r.size - 1 - i : i});
    if (s.cnt % 2) {
      if (std::memcmp(tail.data(), s.base + (s.wr + pairs) * 32, 32))
        fixture::fail("odd carry was not copied to the next level");
      if (s.written[s.wr + pairs]) fixture::fail("odd carry unexpectedly used parent_cv");
    }
    if (std::memcmp(s.base, s.leaves, s.n * 32))
      fixture::fail(s.prefix ? "retained reduction changed leaves" : "cached leaves changed");
    if (s.parent_writes != pairs)
      fixture::fail(s.prefix ? "retained paired write count changed" : "paired write count changed");
    for (size_t i = 0; i < pairs; ++i)
      if (!s.written[s.wr + i])
        fixture::fail(s.prefix ? "retained parent output missing" : "paired parent output missing");

    s.rd = s.wr;
    s.cnt = parents;
    if (!s.prefix) s.wr = s.wr == s.first ? s.second : s.first;
    else {
      s.wr += parents;
      // Complete levels occupy a contiguous prefix. At the residual level the two scratch regions begin.
      if (parents <= 2 || parents % 2) {
        s.prefix = false;
        s.first = s.wr;
        s.second = s.first + (parents + 1) / 2;
      }
    }
  }
  template <class F> void single_task(F body) { body(); }
};
} // namespace sycl

#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#define parent_cv checked_parent_cv
namespace extracted_tree {
#include "reduce_tree.inc"
}
#undef parent_cv

int main() try {
  // Official BLAKE3 keyed vector for three chunks, with only one byte in the last leaf.
  // This pins ROOT independently of the shared reduction used by both raw and prehashed inputs.
  {
    uint8_t input[2049], root[32], leaves[3][32];
    const uint8_t key[] = "whats the Elvish word for friend";
    const uint8_t expected[] = {0x9f, 0x29, 0x70, 0x09, 0x02, 0xf7, 0xc8, 0x6e, 0x51, 0x4d, 0xdc,
                                0x4d, 0xf1, 0xe3, 0x04, 0x9f, 0x25, 0x8b, 0x24, 0x72, 0xb6, 0xdd,
                                0x52, 0x67, 0xf6, 0x1b, 0xf1, 0x39, 0x83, 0xb7, 0x8d, 0xd5};
    for (size_t i = 0; i < sizeof(input); ++i) input[i] = static_cast<uint8_t>(i % 251);
    pearlhash_b3::b3(input, sizeof(input), key, root);
    if (std::memcmp(root, expected, sizeof(root))) fixture::fail("three-chunk keyed BLAKE3 digest mismatch");
    for (unsigned i = 0; i < 3; ++i) pearlhash_b3::chunk_cv(input + i * 1024, i == 2 ? 1 : 1024, i, key, leaves[i]);
    pearlhash_b3::merge_root(reinterpret_cast<const uint8_t*>(leaves), 3, key, root);
    if (std::memcmp(root, expected, sizeof(root))) fixture::fail("three-chunk keyed Merkle root mismatch");
  }

  std::vector<int> counts;
  for (int n = 1; n <= 129; ++n) counts.push_back(n);
  for (int n : {255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097}) counts.push_back(n);
  unsigned cases = 0, retained_cases = 0, odd_suffix_cases = 0;
  const auto exercise = [&](size_t n, bool reverse, unsigned seed, bool retained) {
    std::array<uint8_t, 32> key{}, root_bytes{};
    for (unsigned i = 0; i < key.size(); ++i) key[i] = uint8_t(seed + i * (retained ? 29 : 17));
    const size_t capacity = 2 * n + (retained ? 2 : 0);
    std::vector<uint8_t> storage(capacity * 32 + 128, 0xee);
    std::fill_n(storage.begin(), 64, uint8_t(0xa5));
    std::fill(storage.end() - 64, storage.end(), uint8_t(0x5a));
    uint8_t* cv = storage.data() + 64;
    for (unsigned reuse = 0; reuse < (retained ? 1u : 2u); ++reuse) {
      if (!retained) std::fill_n(cv, n * 64, uint8_t(0x40 + reuse));
      for (size_t i = 0; i < n * 32; ++i)
        cv[i] = retained ? uint8_t(i * 73u + seed + (i >> 3)) : uint8_t(i * 131u + seed + reuse * 37u + (i >> 4));
      const std::vector<uint8_t> leaves(cv, cv + n * 32);
      auto oracle = leaves;
      pearlhash_b3::merge_root(oracle.data(), int(n), key.data(), root_bytes.data());

      fixture::State s{cv, leaves.data(), n, capacity, retained};
      fixture::active = &s;
      sycl::queue q{reverse};
      size_t prefix = 0;
      const size_t root = retained ? extracted_tree::reduce_tree(q, cv, key.data(), int(n), true, &prefix)
                                   : extracted_tree::reduce_tree(q, cv, key.data(), int(n));
      fixture::active = nullptr;
      if (root >= capacity || std::memcmp(cv + root * 32, root_bytes.data(), 32) ||
          std::memcmp(cv, leaves.data(), leaves.size()) || s.roots != unsigned(n > 1) ||
          (n > 1 && s.root_index != root))
        fixture::fail(retained ? "retained canonical root/leaf-cache/bounds/ROOT mismatch"
                               : "canonical root/leaf/ROOT mismatch");
      if (!std::all_of(storage.begin(), storage.begin() + 64, [](uint8_t x) { return x == 0xa5; }) ||
          !std::all_of(storage.end() - 64, storage.end(), [](uint8_t x) { return x == 0x5a; }))
        fixture::fail(retained ? "retained allocation guard changed" : "allocation guard changed");
      if (!retained) {
        ++cases;
        continue;
      }

      // Independently reduce the saved leaves and compare every retained parent, including the residual top.
      oracle = leaves;
      size_t count = n, cursor = n;
      while (count > 2 && count % 2 == 0) {
        count /= 2;
        std::vector<uint8_t> next(count * 32);
        for (size_t i = 0; i < count; ++i)
          pearlhash_b3::parent_cv(oracle.data() + 64 * i, oracle.data() + 64 * i + 32, key.data(), false,
                                  next.data() + 32 * i);
        if (std::memcmp(cv + cursor * 32, next.data(), next.size())) fixture::fail("retained parent prefix changed");
        cursor += count;
        oracle.swap(next);
      }
      if (prefix != cursor || s.first != cursor) fixture::fail("retained prefix length mismatch");
      if (count % 2) ++odd_suffix_cases;
      ++retained_cases;
    }
  };
  for (bool reverse : {false, true}) {
    for (int n : counts)
      for (unsigned seed : {7u, 123u}) exercise(n, reverse, seed, false);
    for (int n : {4096, 8192, 12288, 20480, 28672})
      for (unsigned seed : {11u, 91u}) exercise(n, reverse, seed, true);
  }
  if (!odd_suffix_cases || odd_suffix_cases == retained_cases)
    fixture::fail("compact retained-prefix cases did not cover odd and even suffixes");
  std::printf("PARALLEL_TREE_SOURCE %u canonical-root/leaf-cache/bounds/ROOT/layout/reuse cases PASS "
              "retained_prefix=%u odd_suffix=%u\n",
              cases, retained_cases, odd_suffix_cases);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "PARALLEL_TREE_SOURCE_FAIL %s\n", e.what());
  return 2;
}
