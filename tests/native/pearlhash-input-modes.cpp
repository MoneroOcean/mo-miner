// Host-only isolation and proof-cache regression; all generator bodies are
// extracted from actual source, not substitutes for GPU arithmetic.
#include "hex-fixture.h"
#include "pearlhash-input-reference.h"
#include <fstream>
#include "../../native/job-boundary.h"
namespace mom_pearlhash {
#include "bounds.inc"
#include "gv.inc"
#include "host.inc"
#include "../../sycl/pearlhash/compact-policy.inc"
} // namespace mom_pearlhash
#include "pearlhash-leaves.h"
#include "test-check.h"
using test::require;
using namespace mom_pearlhash;
// Check the host shortcut against the independent scalar streams, including
// large wrapped indices without allocating the corresponding GPU matrices.
static void check_leaf_modes() {
  constexpr int shapes[][3] = {{1, 1, 1},
                               {1, 1, 31},
                               {1, 1, 32},
                               {3, 5, 67},
                               {160, 256, 65536},
                               {32640, 15360, 65536},
                               {65536, 65536, 65536},
                               {32768, 65536, 65536},
                               {1, 65536, 65536}};
  for (const auto& [m, n, k] : shapes)
    for (char which : {'A', 'B'}) {
      const size_t total = size_t(which == 'A' ? m : n) * k, count = (total + 1023) / 1024;
      for (size_t leaf : std::set<size_t>{0, count / 2, count - 1, std::min(size_t{32}, count - 1)})
        for (uint32_t seed : {0u, 1u, 17u, 0x12345678u, UINT32_MAX})
          for (bool positive : {false, true})
            for (bool prefix : {false, true}) {
              const size_t offset = leaf * 1024, len = std::min(size_t{1024}, total - offset);
              std::array<uint8_t, 1024> actual{}, expected{};
              actual.fill(0xa5);
              for (size_t t = 0; t < len; ++t) {
                const size_t byte = offset + t;
                const uint32_t index =
                    static_cast<uint32_t>(which == 'A' ? byte : size_t(m) * k + (byte % k) * size_t(n) + byte / k);
                expected[t] = static_cast<uint8_t>(positive && prefix ? qualified_gv(seed, index)
                                                                      : old_gv(seed, index, positive));
              }
              TEST_REQUIRE(gen_leaf(which, seed, leaf, m, n, k, actual.data(), positive, prefix) == len);
              require(actual == expected, "compact leaf bytes");
            }
    }
}
static bool select(bool compact_mode, bool positive) {
  struct {
    bool positive_inputs, seed_prefix_inputs;
  } b{positive, true};
#include "select.inc"
  return b.seed_prefix_inputs;
}
struct CapturedTree {
  std::vector<std::vector<CV>> levels;
  CV root;
};
static CapturedTree captured_tree(const std::vector<CV>& leaves, const uint8_t* key) {
  CapturedTree result;
  auto& levels = result.levels;
  levels = build_layers('A', 0, int(leaves.size()), 192, 256, 65536, key, &leaves, true, true);
  require(levels.back().size() == 2, "unexpected compact root width");
  result.root = merged_root(levels.back(), key);
  // Capture the complete prefix only, including its first odd level.
  size_t keep = 1;
  for (size_t count = leaves.size(); count > 2 && count % 2 == 0; count /= 2) ++keep;
  require(keep <= levels.size(), "missing compact prefix level");
  levels.resize(keep);
  return result;
}

int main() {
  try {
    unsigned long long checks = 0;
    for (bool compact : {false, true})
      for (bool positive : {false, true})
        require(select(compact, positive) == (compact && positive), "stale seed-prefix mode");
    for (uint32_t seed : {0u, 1u, 17u, 0x12345678u, UINT32_MAX}) {
      for (uint32_t i = 0; i < 131072; ++i)
        for (bool positive : {false, true}) {
          require(gv(seed, i, positive) == old_gv(seed, i, positive), "legacy generator changed");
          require(gv(seed, i, positive, false) == old_gv(seed, i, positive), "disabled prefix changed bytes");
          require(gv(seed, i, false, true) == old_gv(seed, i, false), "prefix escaped positive gate");
          TEST_REQUIRE(gv(seed, i, true, true) == qualified_gv(seed, i));
          ++checks;
        }
      for (uint32_t i : {0u, 1u, 31u, 32u, UINT32_MAX - 31u, UINT32_MAX}) {
        require(gv(seed, i, true, true) == qualified_gv(seed, i), "prefix boundary changed");
        ++checks;
      }
    }
    check_leaf_modes();
    std::array<uint8_t, 76> header{};
    header[0] = 3;
    for (size_t i = 4; i < header.size(); ++i) header[i] = uint8_t(i * 29 + 7);
    std::array<uint8_t, 32> key{};
    CompactProfile::derive_key(header.data(), key.data());
    constexpr int m = 192, n = 256;
    auto a = leaf_cvs('A', 0, m, n, 65536, key.data(), true, true);
    const auto b = leaf_cvs('B', 0, m, n, 65536, key.data(), true, true);
    const auto captured_a = captured_tree(a, key.data());
    const auto captured_b = captured_tree(b, key.data());
    CompactRootPath cache;
    const auto capture = [&](const auto& levels_a, const auto& levels_b) {
      cache.capture(key, m, n, 65536, 128, 0, levels_a, levels_b, captured_a.root, captured_b.root);
    };
    capture(captured_a.levels, captured_b.levels);
    const auto expect_rejection_and_restore = [&](const auto& levels_a, const auto& levels_b, const char* why) {
      require(test::throws<std::string>([&] { capture(levels_a, levels_b); }) && !cache.valid(), why);
      capture(captured_a.levels, captured_b.levels);
    };

    auto malformed = captured_a.levels;
    malformed.pop_back();
    expect_rejection_and_restore(malformed, captured_b.levels, "malformed compact capture remained available");

    malformed = captured_a.levels;
    malformed.back()[0][0] ^= 1u;
    expect_rejection_and_restore(malformed, captured_b.levels, "mismatched compact GPU root was accepted");

    auto malformed_b = captured_b.levels;
    malformed_b.back()[0][0] ^= 1u;
    expect_rejection_and_restore(captured_a.levels, malformed_b, "mismatched compact B root was accepted");

    unsigned proofs = 0;
    for (uint32_t seed : {0u, 1u, 17u, UINT32_MAX}) {
      cache.update(key, m, n, 65536, 128, seed);
      uint8_t bytes[1024];
      const size_t size = gen_leaf('A', seed, 0, m, n, 65536, bytes, true, true);
      pearlhash_b3::chunk_cv(bytes, uint32_t(size), 0, key.data(), a[0].data());
      for (const auto& rc : std::array<std::array<int, 2>, 2>{{{0, 0}, {14, 55}}}) {
        std::vector<int> rows, cols;
        require(CompactProfile::lists(rc[0], rc[1], m, n, rows, cols), "invalid fixture origin");
        uint32_t expected_factor = 0, actual_factor = 0, retry_factor = 0;
        const auto expected = build_plain_proof_lists(seed, m, n, 65536, 128, key.data(), rows, cols, &expected_factor,
                                                      &a, &b, true, nullptr, nullptr, nullptr, true);
        const auto actual = cache.proof(key, m, n, 65536, 128, seed, rc[0], rc[1], &actual_factor);
        require(!actual.empty() && actual == expected, "prefix cached proof mismatch");
        TEST_REQUIRE(actual == cache.proof(key, m, n, 65536, 128, seed, rc[0], rc[1], &retry_factor));
        TEST_REQUIRE(expected_factor == 12582912 && actual_factor == expected_factor && retry_factor == actual_factor);
        const char* export_proofs = std::getenv("MOM_TEST_EXPORT_PROOFS");
        if (export_proofs && std::strcmp(export_proofs, "1") == 0) {
          std::ofstream out("claim-" + std::to_string(++proofs) + ".json");
          out << "{\"header\":\"" << hex(header) << "\",\"plain_proof\":\"" << actual << "\",\"m\":" << m
              << ",\"n\":" << n << ",\"seed\":" << seed << ",\"factor\":" << actual_factor << "}\n";
          require(bool(out), "proof output failed");
        }
      }
    }
    std::printf("PEARL_INPUT_MODES_PASS comparisons=%llu proofs=8 immutable_retries=1 legacy_unchanged=1 GPU_calls=0\n",
                checks);
    return 0;
  } catch (const std::exception& e) { return test::failure("FAIL %s\n", e.what()); } catch (const std::string& e) {
    return test::failure("FAIL %s\n", e.c_str());
  }
}
