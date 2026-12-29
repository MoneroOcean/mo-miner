#include "job-boundary.h"

#include "test-common.h"
#include <cinttypes>
#include <set>

namespace {

using namespace mom::job_boundary;

// Decimal parsers must accept the full width, reject overflow and leave the last result intact on failure.
template <typename UInt>
void checkDecimal(UInt initial, std::string_view maximum, std::initializer_list<std::string_view> invalid) {
  assert(parse_unsigned("0", initial) && initial == 0);
  assert(parse_unsigned(maximum, initial) && initial == std::numeric_limits<UInt>::max());
  for (auto text : invalid) assert(!parse_unsigned(text, initial) && initial == std::numeric_limits<UInt>::max());
}

void test_parse_unsigned() {
  checkDecimal<uint32_t>(7, "4294967295", {"", "+1", "-1", " 1", "1 ", "12x", "4294967296", "0x10"});
  checkDecimal<uint64_t>(9, "18446744073709551615", {"", "+1", "-1", " ", "\t1", "1\n", "1z", "18446744073709551616"});
  uint32_t value32 = UINT32_MAX;
  assert(parse_unsigned("0x10", value32, 16, true) && value32 == 16);
  assert(parse_unsigned("0XFF", value32, 16, true) && value32 == 255);
  assert(!parse_unsigned("0x", value32, 16, true) && value32 == 255); // Failure leaves the value intact.
  uint8_t byte = 0;
  assert(parse_unsigned("73", byte, 36) && byte == 255);
  assert(!parse_unsigned("74", byte, 36) && byte == 255);
  assert(!parse_unsigned("1!", byte, 16) && byte == 255);
  assert(!parse_unsigned("1", byte, 1) && !parse_unsigned("1", byte, 37));
}

void test_split_once() {
  std::string_view left, right;
  const std::string_view text = "alpha:beta";
  assert(split_once(text, ':', left, right));
  assert(left == "alpha" && right == "beta");
  assert(left.data() == text.data() && right.data() == text.data() + 6);
  for (auto invalid : {":beta", "alpha:", "alpha::beta", "alpha:beta:gamma", "alpha", ""})
    assert(!split_once(invalid, ':', left, right));
}

// Each supported length has exactly one valid offset. Neither adjacent length can use it.
void checkLayouts(bool (*valid)(size_t, size_t), std::initializer_list<size_t> sizes) {
  for (auto size : sizes) {
    const auto offset = size - 8;
    assert(valid(size, offset));
    assert(!valid(size - 1, offset) && !valid(size + 1, offset));
    for (auto other : sizes)
      if (size != other) assert(!valid(size, other - 8));
  }
}

void test_layouts() {
  checkLayouts(valid_fishhash_layout, {40, 180});
  checkLayouts(valid_karlsenhashv2_layout, {80});
  checkLayouts(valid_nexapow_layout, {40, 44, 48});
  assert(fishhash_nonce_offset(40) == 32 && fishhash_nonce_offset(180) == 172);
  assert(fishhash_nonce_offset(39) == SIZE_MAX);
  for (auto size : {40, 180}) assert(!valid_fishhash_layout(size, 0));
  assert(!valid_fishhash_layout(140, 172));
  for (auto size : {40, 180, 140}) assert(nonce_big_endian("fishhash", size) == (size == 180));
  for (auto algo : {"beamhash3", "xelishashv3", "nexapow"}) assert(nonce_big_endian(algo, 0));
  assert(!nonce_big_endian("control", 180));
}

void test_nonce_bytes() {
  constexpr uint64_t value = 0x0102030405060708ULL;
  std::array<uint8_t, 20> storage{};
  for (bool big : {true, false}) {
    storage.fill(0xa5);
    store_nonce(storage.data() + 1, value, big);
    assert(storage[0] == 0xa5 && storage[9] == 0xa5);
    for (unsigned i = 0; i < 8; ++i) assert(storage[1 + i] == (big ? 1 + i : 8 - i));
    assert(load_nonce<uint64_t>(storage.data() + 1, big) == value);
    constexpr uint32_t value32 = 0x11223344U;
    store_nonce(storage.data() + 3, value32, big);
    assert(load_nonce<uint32_t>(storage.data() + 3, big) == value32);
  }

  constexpr uint64_t beam_first = 0xa1b2010000000000ULL;
  for (uint8_t step : {0, 1}) {
    store_nonce(storage.data() + 1, beam_first + step, nonce_big_endian("beamhash3", 44));
    const std::array<uint8_t, 8> expected = {0xa1, 0xb2, 0x01, 0, 0, 0, 0, step};
    for (size_t i = 0; i < expected.size(); ++i) assert(storage[i + 1] == expected[i]);
  }

  std::array<uint8_t, 180> fish_header{};
  const size_t fish_offset = fishhash_nonce_offset(fish_header.size());
  store_nonce(fish_header.data() + fish_offset, value, nonce_big_endian("fishhash", fish_header.size()));
  assert(fish_offset == 172);
  assert(load_nonce<uint64_t>(fish_header.data() + fish_offset, true) == value);

  for (const size_t nexa_size : {size_t{40}, size_t{44}, size_t{48}}) {
    std::array<uint8_t, 48> nexa_header{};
    const size_t nexa_offset = nexa_size - sizeof(value);
    assert(valid_nexapow_layout(nexa_size, nexa_offset));
    store_nonce(nexa_header.data() + nexa_offset, value, nonce_big_endian("nexapow", nexa_size));
    assert(load_nonce<uint64_t>(nexa_header.data() + nexa_offset, true) == value);
  }
}

void test_nonce_overflow() {
  assert(!nonce_overflowed(1, 2, 0));
  assert(nonce_overflowed(UINT32_MAX, 0, 0));
  assert(!nonce_overflowed(0xab000001, 0xab000002, 0xff000000));
  for (auto next : {0xac000000, 0xab000000}) assert(nonce_overflowed(0xabffffff, next, 0xff000000));

  uint32_t value32 = 0;
  assert(nonce_with_offset<uint32_t>(0xfffffffe, 1, 1, 0, value32) && value32 == UINT32_MAX);
  assert(!nonce_with_offset<uint32_t>(0xfffffffe, 2, 1, 0, value32));
  assert(nonce_with_offset<uint32_t>(0xabfffffd, 2, 1, 0xff000000, value32));
  assert(!nonce_with_offset<uint32_t>(0xabfffffd, 3, 1, 0xff000000, value32));

  uint64_t value64 = 0;
  assert(nonce_with_offset<uint64_t>(UINT64_MAX, 0, 9, 0, value64));
  assert(!nonce_with_offset<uint64_t>(UINT64_MAX, 1, 1, 0, value64));
  assert(!nonce_with_offset<uint64_t>(0, UINT64_MAX, 2, 0, value64));

  uint32_t last = 0, next = 0;
  assert(next_nonce_batch<uint32_t>(0xfffffff8, 4, 1, 4, 0, last, next));
  assert(last == 0xfffffffb && next == 0xfffffffc);
  assert(!next_nonce_batch<uint32_t>(0xfffffffc, 4, 1, 4, 0, last, next) && last == UINT32_MAX);

  // Large 64-bit lane and batch strides must not wrap in 32-bit arithmetic.
  assert(nonce_with_offset<uint64_t>(0x10, 3, 0x80000000ULL, 0, value64) && value64 == 0x180000010ULL);
  uint64_t last64 = 0, next64 = 0;
  assert(next_nonce_batch<uint64_t>(0x10, 4, 0x40000001ULL, 4 * 0x40000001ULL, 0, last64, next64));
  assert(last64 == 0xc0000013ULL && next64 == 0x100000014ULL);
}

void test_pearl_seed_partition() {
  uint32_t start = 0;
  assert(pearl_seed_start(0, 0, 256, 256, start) && start == 0);
  constexpr uint64_t step = 65536;
  uint32_t seed = start;
  for (unsigned i = 0; i != 4; ++i) {
    assert(seed % 256 == 0);
    assert(pearl_seed_next(seed, step, seed));
  }
  assert(seed == 4 * 65536);

  std::set<uint32_t> seen;
  for (uint32_t thread_id = 0; thread_id != 256; ++thread_id) {
    uint32_t thread_start = 0;
    assert(pearl_seed_start(0, thread_id, 256, 256, thread_start));
    for (unsigned iteration = 0; iteration != 8; ++iteration) {
      assert(seen.insert(thread_start).second);
      if (iteration + 1 != 8) assert(pearl_seed_next(thread_start, step, thread_start));
    }
  }
  assert(seen.size() == 256 * 8);

  assert(!pearl_seed_start(0, 0, 1, 0, start));
  assert(!pearl_seed_start(UINT32_MAX, 1, 2, 1, start));
  assert(pearl_seed_start(UINT32_MAX, 0, 1, 1, start));
  assert(!pearl_seed_next(start, step, start));
  assert(pearl_seed_start(0, 0, 1, UINT32_MAX, start));
  assert(pearl_seed_next(start, UINT32_MAX, start) && start == UINT32_MAX);
  assert(!pearl_seed_next(start, UINT32_MAX, start));
}

void test_padded_ranges() {
  constexpr uint32_t maximum = UINT32_MAX;
  assert(!padded_u32_range_fits(1, 0));
  assert(padded_u32_range_fits(maximum, 1));
  for (unsigned alignment : {128, 256}) {
    const auto last = maximum - alignment + 1;
    assert(padded_u32_range_fits(last, alignment) && !padded_u32_range_fits(last + 1, alignment));
  }
}

void test_cn_input_lengths() {
  for (auto bytes : {0, 1, 135, 136, 200}) assert(valid_cn_gpu_input(bytes) == (bytes == 1 || bytes == 135));
  for (auto bytes : {43, 44, 45}) assert(valid_beamhash3_input(bytes) == (bytes == 44));
}

void test_pearlhash_shapes() {
  constexpr uint64_t max_dimension = uint64_t{1} << 24, tooLarge = max_dimension + 32, huge = uint64_t{1} << 63;
  constexpr uint64_t max_m = INT32_MAX / 2048 / 32 * 32, max_n = INT32_MAX / 128 / 32 * 32;
  struct Shape {
    uint64_t m, n, k, rank;
  };
  const Shape accepted[] = {{128, 128, 2048, 128},       {160, 160, 2048, 128},     {131072, 524288, 8192, 128},
                            {128, 128, 16384, 1024},     {128, 128, 65536, 1024},   {131072, 524288, 8320, 128},
                            {131072, 131072, 4096, 256}, {32768, 32768, 2048, 128}, {16384, 16384, 2048, 128},
                            {max_m, 128, 2048, 128},     {128, max_n, 2048, 128},   {128, 128, 4160, 256}};
  using Pair = std::pair<uint64_t, uint64_t>;
  const Pair badRanks[] = {{960, 128}, {1024, 128}, {1025, 128}, {65600, 1024}, {32768, 2048}, {3072, 192},
                           {16, 16},   {48, 16},    {32, 16},    {1024, 32},    {huge, huge}};
  const auto check = [](Shape shape, bool expected) {
    const auto [m, n, k, rank] = shape;
    if (valid_pearlhash_shape(m, n, k, rank) == expected) return;
    std::fprintf(stderr, "PearlHash shape %" PRIu64 " x %" PRIu64 ", k=%" PRIu64 ", rank=%" PRIu64 " unexpectedly %s\n",
                 m, n, k, rank, expected ? "rejected" : "accepted");
    std::abort();
  };
  for (auto shape : accepted) check(shape, true);
  for (uint64_t side : {uint64_t{96}, uint64_t{161}, tooLarge}) {
    check({side, 128, 2048, 128}, false);
    check({128, side, 2048, 128}, false);
  }
  check({max_dimension, max_dimension, 2048, 128}, false);
  check({max_m + 32, 128, 2048, 128}, false);
  check({128, max_n + 32, 2048, 128}, false);
  check({131072, 4194304, 2048, 128}, false);
  for (auto [k, rank] : badRanks) check({128, 128, k, rank}, false);
}

void test_c29_completed_graphs() {
  assert(c29_completed_graphs(0) == 1);  // new graph
  assert(c29_completed_graphs(1) == 0);  // recovery
  assert(c29_completed_graphs(-1) == 0); // drained

  uint64_t total = 0;
  for (const int result : {0, 1, 1, 0, -1}) total += c29_completed_graphs(result);
  assert(total == 2);
}

// A fake single-blob dispatch that finds two target hits in one batch must get both reported,
// each once, in its slot order; impossible counts must not expose any slot.
void test_gpu_hits() {
  constexpr unsigned capacity = 15;
  uint64_t nonces[capacity]{};
  uint8_t hashes[capacity * 32]{};
  const auto dispatch = [&](uint64_t start) {
    nonces[0] = start + 3;
    hashes[0] = 3;
    nonces[1] = start + 7;
    hashes[32] = 7;
    return 2;
  };
  std::vector<std::pair<uint64_t, uint8_t>> reported;
  const auto report = [&](unsigned slot) { reported.emplace_back(nonces[slot], hashes[slot * 32]); };
  assert(for_each_gpu_hit(dispatch(100), capacity, report));
  assert((reported == std::vector<std::pair<uint64_t, uint8_t>>{{103, 3}, {107, 7}}));

  reported.clear();
  assert(for_each_gpu_hit(0, capacity, report));
  assert(!for_each_gpu_hit(-1, capacity, report));
  assert(!for_each_gpu_hit(capacity + 1, capacity, report));
  assert(reported.empty());
}

uint64_t word_target(std::string_view algo, std::string_view hex) {
  ShareTarget target;
  assert(parse_share_target(algo, hex, target));
  assert(!target.full);
  return target.word;
}

void test_share_targets() {
  // Up to 8 digits: little-endian uint32 compact target expanded to a 64-bit threshold.
  assert(word_target("rx/0", "b88d0600") == 0x68db8bac710cbULL);
  assert(word_target("cn/gpu", "ffffff00") == 0xffffffffffffffULL);
  // 9..16 digits: little-endian uint64, right-padded.
  assert(word_target("rx/0", "0011223344") == 0x4433221100ULL);
  assert(word_target("rx/0", "0011223344556677") == 0x7766554433221100ULL);
  // Longer targets and KawPoW: the most-significant big-endian word.
  assert(word_target("c29", "00000000ffff00000000000000000000") == 0xffff0000ULL);
  assert(word_target("kawpow", "ff") == 0xff00000000000000ULL);

  ShareTarget target;
  assert(parse_share_target("etchash", "01", target) && target.full && target.word == 1);
  assert(target.bytes[31] == 1 && target.bytes[0] == 0);
  // Kaspa-family and Verthash kernels compare little-endian words: byte 0 becomes the MSB.
  assert(parse_share_target("walahash", "0100", target) && target.bytes[1] == 1);
  assert(parse_share_target("verthash", "01" + std::string(62, '0'), target));
  assert(target.bytes[31] == 1 && target.bytes[0] == 0);

  for (const std::string_view bad : {"", "0", "abc", "zz", "00", "00000000"})
    assert(!parse_share_target("rx/0", bad, target));
  assert(!parse_share_target("etchash", "0000", target));
  assert(!parse_share_target("etchash", std::string(66, '1'), target));
  assert(!parse_share_target("kawpow", "0000000000000000ff", target));

  uint8_t bytes[32];
  assert(parse_big_target(std::string(64, 'f'), bytes) && bytes[0] == 0xff && bytes[31] == 0xff);
  assert(!parse_big_target("0g", bytes));
  uint8_t decoded[2]{};
  assert(!decode_hex("ff0f1", decoded) && decoded[0] == 0 && decoded[1] == 0);
  assert(decode_hex("aB0f", decoded) && decoded[0] == 0xab && decoded[1] == 0x0f);
  assert(strip_hex_prefix("0Xff") == "ff" && strip_hex_prefix("ff") == "ff");
  uint8_t prefix[3]{};
  assert(write_compact_size16(252, prefix) == 1 && prefix[0] == 252);
  assert(write_compact_size16(253, prefix) == 3 && prefix[0] == 253 && prefix[1] == 253 && prefix[2] == 0);
  assert(write_compact_size16(400, prefix) == 3 && prefix[0] == 253 && prefix[1] == 0x90 && prefix[2] == 1);
}

// The MSR reply and error texts, as Core builds them, against strings captured from the fmt "{:#x}" form they
// replace: lower-case, a 0x prefix, no padding, 0 as "0x0".
void test_hex_text() {
  assert(hex_text(0) == "0x0" && hex_text(0xf) == "0xf" && hex_text(0x2040cc10) == "0x2040cc10");
  assert(hex_text(UINT64_MAX) == "0xffffffffffffffff" && hex_text(~0x20ULL) == "0xffffffffffffffdf");
  assert(hex_text(0x8680000401570000ULL) == "0x8680000401570000");
  const uint32_t reg = 0xC0011020;
  assert("msr:" + hex_text(reg) == "msr:0xc0011020" && "msr:" + hex_text(0x1a4u) == "msr:0x1a4");
  assert("msr:" + hex_text(UINT32_MAX) == "msr:0xffffffff");
  assert(hex_text(0) + "," + hex_text(~0ULL) == "0x0,0xffffffffffffffff");
  assert(hex_text(0x40) + "," + hex_text(~0x20ULL) == "0x40,0xffffffffffffffdf");
  assert("Can't read MSR register " + hex_text(0xc001102bu) == "Can't read MSR register 0xc001102b");
  assert("Can't write MSR register " + hex_text(0x1a4u) == "Can't write MSR register 0x1a4");
  for (const uint64_t value : std::array<uint64_t, 6>{0, 1, 0x1a4, 0xc0011020, ~0x20ULL, UINT64_MAX}) {
    uint64_t parsed = 1;
    assert(parse_unsigned(hex_text(value), parsed, 16, true) && parsed == value);
  }
}

// A new block keeps the hashrate window unless its height starts a new table size or DAG epoch on a route whose live
// jobs carry no seed (Autolykos2 N, Epic ProgPoW, Conflux Octopus); other routes return one epoch for every height.
void test_height_epochs() {
  assert(autolykos2_n(0) == 0x04000000U && autolykos2_n(614399) == 0x04000000U);
  assert(autolykos2_n(614400) == 0x04000000U / 100U * 105U);
  assert(autolykos2_n(1945600) == 0x0EEF0377U && autolykos2_n(4198400) == 0x7FC9FF98U);
  assert(height_epoch("autolykos2", 1945600) == height_epoch("autolykos2", 1996799));
  assert(height_epoch("autolykos2", 1996799) != height_epoch("autolykos2", 1996800));
  assert(height_epoch("progpow", 3839999) == height_epoch("progpow", 3810000));
  assert(height_epoch("progpow", 3839999) != height_epoch("progpow", 3840000));
  assert(height_epoch("octopus", 524287) != height_epoch("octopus", 524288));
  for (const char* const algo : {"kawpow", "progpowz", "etchash", "pearlhash", "c29", "cn/gpu"})
    assert(height_epoch(algo, 0) == height_epoch(algo, 0xFFFFFFFFU));
}

} // namespace

int main() {
  for (auto check :
       {test_hex_text, test_parse_unsigned, test_split_once, test_layouts, test_nonce_bytes, test_nonce_overflow,
        test_pearl_seed_partition, test_padded_ranges, test_cn_input_lengths, test_pearlhash_shapes,
        test_c29_completed_graphs, test_gpu_hits, test_share_targets, test_height_epochs})
    check();
}
