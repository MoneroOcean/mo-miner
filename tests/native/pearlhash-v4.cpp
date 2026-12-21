// Copyright GNU GPLv3 (c) 2026 MoneroOcean Host-only regression for the PearlHash certificate V4 (FP8) host layer.
// The pinned values come from the v1.6.2 reference: its own unit-test vectors, and a reference replay (verify and
// ticket) of the PlainProofV4 this host layer builds for the job below. `--dump DIR` writes that proof for the replay.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sys/stat.h>

#include "../../sycl/blake3-device.inc"
#include "../../sycl/pearlhash/blake3.inc"
#include "../../sycl/pearlhash/v4.h"
#include "../../sycl/pearlhash/v4-host.inc"

using namespace pearlhash_v4;

static int failures = 0;
#define CHECK(cond)                                                                                                    \
  do {                                                                                                                 \
    if (!(cond)) {                                                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                             \
      failures++;                                                                                                      \
    }                                                                                                                  \
  } while (0)

static std::string hex(const uint8_t* data, const size_t len) {
  static const char* digits = "0123456789abcdef";
  std::string out;
  for (size_t i = 0; i < len; i++) out += digits[data[i] >> 4], out += digits[data[i] & 15];
  return out;
}
static std::string hex(const Hash& h) { return hex(h.data(), h.size()); }

static std::vector<uint8_t> unhex(const char* text) {
  std::vector<uint8_t> out;
  for (size_t i = 0; text[i] && text[i + 1]; i += 2)
    out.push_back(uint8_t(std::stoul(std::string(text + i, 2), nullptr, 16)));
  return out;
}

static void dtype_vectors() {
  // compute.rs bf16_fma_matches_reference_vectors.
  const uint16_t fma[][4] = {{0x3f80, 0x4000, 0x3f80, 0x4040}, {0x4049, 0x3fcc, 0xbf80, 0x4080},
                             {0x3f00, 0x3f00, 0x3f00, 0x3f40}, {0x4228, 0x3d23, 0x40b0, 0x40e5},
                             {0xbf80, 0x4000, 0x4080, 0x4000}, {0x4315, 0x3f80, 0x3b95, 0x4315}};
  for (const auto& v : fma) {
    uint16_t got = 0;
    CHECK(bf16_fma(v[0], v[1], v[2], got) && got == v[3]);
  }
  // Every finite E4M3 code survives decode -> encode; NaN codes are never produced.
  for (int code = 0; code < 256; code++) {
    if ((code & 0x7f) == 0x7f) continue;
    uint8_t back = 0;
    CHECK(f32_to_fp8(fp8_to_f32(uint8_t(code)), back) && back == code);
  }
  uint8_t c = 0;
  CHECK(f32_to_fp8(1000.0f, c) && c == 0x7e);          // saturates at 448
  CHECK(f32_to_fp8(-470.0f, c) && c == 0xfe);          // above the 448/480 midpoint, still saturated
  CHECK(f32_to_fp8(1.0625f, c) && c == 0x38);          // tie to even (1.0)
  CHECK(f32_to_fp8(1.1875f, c) && c == 0x3a);          // tie to even (1.25)
  CHECK(f32_to_fp8(-0.0f, c) && c == 0x80);            // signed zero code
  CHECK(f32_to_fp8(0x1.8p-10f, c) && c == 0x01);       // 0.75 subnormal ulp rounds up
  CHECK(!f32_to_fp8(u2f(0x7f800000u), c));
  uint16_t b = 0;
  CHECK(f32_to_bf16(1.00390625f, b) && b == 0x3f80);   // tie to even
  CHECK(!f32_to_bf16(u2f(0x7f7fffffu), b));             // rounds to the infinity code
}

static void b200_vectors() {
  // utils.rs B200_FP8_VECTORS[0]: m = n = 2, k = 32, no carry.
  const uint8_t a[64] = {
    0xBA, 0xED, 0x6C, 0x19, 0xC7, 0x81, 0x8D, 0x95, 0xD8, 0x14, 0x89, 0x28, 0x00, 0xD0, 0x00, 0x6E,
    0xB8, 0x47, 0x9C, 0x29, 0x70, 0x02, 0x83, 0x82, 0x05, 0x84, 0x85, 0x03, 0xAE, 0x00, 0xA6, 0x12,
    0x6D, 0x00, 0x15, 0x6D, 0x8D, 0x11, 0x06, 0xB8, 0x2F, 0xC3, 0x80, 0x85, 0x50, 0x27, 0x9B, 0xB5,
    0x47, 0xB6, 0x85, 0x9B, 0xCC, 0x6B, 0xFD, 0x9E, 0xA1, 0x30, 0xC5, 0xCE, 0x83, 0x00, 0x65, 0xDB};
  const uint8_t bt[64] = {
    0x07, 0x80, 0x88, 0x16, 0xD3, 0x07, 0xEA, 0x95, 0xED, 0x80, 0x80, 0x41, 0x00, 0x00, 0xD9, 0x80,
    0xCD, 0x00, 0x80, 0x03, 0xEC, 0x77, 0xF7, 0x32, 0x7E, 0x7B, 0x83, 0x8B, 0xD3, 0xEB, 0x87, 0xFD,
    0x63, 0xAB, 0xFC, 0x81, 0x50, 0xC2, 0x87, 0x88, 0xBD, 0x26, 0x20, 0x00, 0x2E, 0x86, 0x00, 0x41,
    0xD4, 0xE8, 0x80, 0x68, 0xB6, 0xB5, 0x39, 0xDD, 0x87, 0x86, 0x00, 0x2B, 0x29, 0xDA, 0x00, 0x00};
  const uint32_t expected[4] = {0xC6255A89, 0xC7105D2B, 0x47FF57AD, 0x457BC025};
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) CHECK(f2u(b200_dot(a + 32 * i, bt + 32 * j, 32)) == expected[i * 2 + j]);
  // utils.rs b200_fp8_window_keeps_small_products: 1 + 2^-18 survives the 25 fractional bits.
  uint8_t x[32] = {0x38, 0x01}, y[32] = {0x38, 0x01};
  CHECK(b200_dot(x, y, 32) == 1.0f + 0x1p-18f);
  // A cancelling sum is +0, never -0.
  uint8_t p[32] = {0x38, 0xb8}, q[32] = {0x38, 0x38};
  CHECK(f2u(b200_dot(p, q, 32)) == 0);
}

static void transcript_vectors() {
  // transcript.rs ROLES (default and keyed under bytes 0..31) and proof_utils.rs operand_digest_fp10.
  Hash parent;
  for (int i = 0; i < 32; i++) parent[i] = uint8_t(i);
  CHECK(hex(subkey("pearl/v4/FP8/key-A", nullptr)) ==
        "8bd812084a635e5161f84d2fb34f5c50d4e979becc07437fd4d4f6f4896cbc9d");
  CHECK(hex(subkey("pearl/v4/FP8/key-A", &parent)) ==
        "e97059b9fd3a5c744225db08e9dc3e63d795a51ddce01e2ea82f5e9c06925165");
  CHECK(hex(subkey("pearl/v4/FP8/jackpot", &parent)) ==
        "1abccbdca824c1fa9707f6456144fcd48a2567a143ac8dc85c7b6ff11f3dc28f");
  CHECK(hex(subkey("pearl/v4/FP8/noise-line", nullptr)) ==
        "7aadc28ccbbef879bd58974d4b38c9d538c33b21ee6460b3185e933df1179e90");
  uint8_t message[64];
  for (int i = 0; i < 32; i++) message[i] = uint8_t(i), message[32 + i] = uint8_t(i * 7);
  CHECK(hex(b3_hash(message, 64, parent.data())) ==
        "64eaeed16fa66e94a72bd3833ef80f083dac14894c2311ba93fe7d0a8139a748");
}

static void norm_vectors() {
  // prequant.rs exact_norms_matches_reference_vectors (two rows of k = 16, mixed BF16 scales).
  const int8_t values[32] = {5,  -3, 127, 0,  1,  -1, 64, -64, 2,  100, -100, 7,  -7, 33, -33, 12,
                             -1, 1,  -2,  2,  3,  -3, 4,  -4,  8,  -8,  16,   -16, 32, -32, 63, -63};
  const uint16_t scales[4] = {0x3ca0, 0x4020, 0x3f00, 0x3d00};
  const RowNorms r0 = exact_row_norms(values, scales, 16), r1 = exact_row_norms(values + 16, scales + 2, 16);
  CHECK(r0.l2 == 0x42bc && r0.linf == 0x437a && r1.l2 == 0x3fa0 && r1.linf == 0x4000);
  // exact_norms_l2_matches_the_zk_certificate: xorshift rows with scales in [2^-7, 2), and 2^60 entries.
  const uint64_t seeds[2][3] = {{877130, 1024, 0x4224}, {110113, 2048, 0x422c}};
  for (const auto& v : seeds) {
    uint64_t x = v[0] * 0x9E3779B97F4A7C15ull | 1;
    auto next = [&x] { return x ^= x << 13, x ^= x >> 7, x ^= x << 17, x; };
    std::vector<int8_t> ints(v[1]);
    std::vector<uint16_t> row_scales(v[1] / kBlock);
    for (auto& i : ints) i = int8_t(next());
    for (auto& sc : row_scales) sc = uint16_t(0x3c00 + next() % 0x400);
    CHECK(exact_row_norms(ints.data(), row_scales.data(), uint32_t(v[1])).l2 == v[2]);
  }
  const std::vector<int8_t> ones(1024, 1);
  const std::vector<uint16_t> huge(1024 / kBlock, uint16_t((127 + 60) << 7));
  CHECK(exact_row_norms(ones.data(), huge.data(), 1024).l2 == 0x5d80);
}

static void win_bound() {
  Hash jackpot{};
  uint8_t target[32] = {};
  target[0] = 1; // target 1, bound h*w*k = 16*16*1024 = 2^18
  jackpot[2] = 4;
  CHECK(jackpot_wins(jackpot, target, 16, 16, 1024)); // 2^18 == bound
  jackpot[0] = 1;
  CHECK(!jackpot_wins(jackpot, target, 16, 16, 1024));
  std::memset(target, 0xff, 32);
  jackpot.fill(0xff);
  CHECK(jackpot_wins(jackpot, target, 16, 16, 1024)); // saturated bound
}

// Regression jobs over the reference vectors' linked header-0 and its all-zero parent. The pinned digests are the
// reference replay (`ticket`) of the proof `--dump` writes; `verify` accepts each proof.
struct Case {
  uint32_t m, n, k, h, w, seed, tile_row, tile_col, pattern;
  const char *seed_a, *quant_a, *message, *jackpot;
};
static const Case kCases[] = {
    {32, 32, 1024, 16, 16, 7, 1, 0, kFullEntropy, "aeae710f678fea33ea3bc9b6c6da02902dd39497636afb3cceadbbe3fb7df13d",
     "a2dfbfb64758cb606810d4df75bac578aaf5805d228cd12fdcdb8652a4a586bc",
     "058b72b435466438ff54b34caf21eb69e50d65d59536768807141b7a8b38ae1a"
     "087bf3eea8d2e520ab142abaffabc25fdca494c348582cf0788c20134d68a582",
     "3f8650c8d8e81a61e8f11d254393d6518c7ffad52e63a2de98093eb1e7b56006"},
    {8, 128, 4096, 4, 64, 0x9e3779b9u, 1, 1, kFullEntropy, "764b48c34c7fb183315ffd83249c67a055a97bdf5e40b896e10fff29c70a6da9",
     "f6b7e51e9bb8656a6685d393fcdaa144e98f1d1f45ae09f00215986c41a89092",
     "20db9937f98bb804f87eb00ab134bdab0d0c3837607f57712712a4196db8c8e8"
     "bd99407119dafa84a883d369bb80f7406446f78d88e036d759d2f72a1e727196",
     "ccb8b6bf6a5c45d4f926fb0be0f60760c504f49b1877c4689c2e570ce4b03240"},
    // Anchored pattern at the mined depth.
    {32, 64, 6144, 16, 16, 0x51ed2701u, 1, 3, kAnchored, "a3bbe79455a7d2063af727719bcde8d1153ffddae8495e2bf52c62f0346897ea",
     "33a07530ebeb164741612059de793af122ac4aef50a4a7b608db7891b6dc1d08",
     "42a9153fa59bde490071e0c77ce41a13b8d58fff37c4332cca7c4fe44ea5c5c9"
     "8877c71764c06ebb5053cc39005b5e06b4bfbc9f4e9c74e4e0a9d744db3fd138",
     "e579437ab298b49aaf8926570184213bdc9226e1c3f84d3f20d4b5fa6f042f73"},
    // The mined pattern (windowed anchored) at the mined depth.
    {32, 64, 6144, 16, 16, 0x51ed2701u, 1, 3, kWindowed, "bbf1749602e2b026aadedadc24efc3c39f832731de90910fcc066d889eca9b37",
     "f2228b76a480a2c5335633401c8543eb4876e6528c2337721f6b581c4e23baf8",
     "a39c8cadc8400318e3181664d0aaf8098223098cb3a8af372d22e8050c7562d7"
     "f80b4ef3a48d89b4a51e7dd2ccb8a2254616ee3d31f82d8f140efd7f75e741a6",
     "a5e1c504c71144fea7b314f0f75aeffedb7f036db23cd00bcbbd159307a37ed0"},
};

static Job case_job(const Case& c) {
  const auto header = unhex("0000000059e5304c73ef68341a217c657ed8059849a5e30a3dd0cecfc6f7f7ac53becdb90000"
                            "00000000000000000000000000000000000000000000000000000000000000000000ffff0f1e");
  const std::vector<uint8_t> parent(kParentBytes, 0);
  if (header.size() != kHeaderBytes) std::abort();
  return make_job(header.data(), parent.data(), c.m, c.n, c.k, c.h, c.w, nullptr, c.pattern);
}

// Shapes outside the protocol envelope are refused before any hashing.
static void shape_bounds() {
  const std::vector<uint8_t> header(kHeaderBytes, 0), parent(kParentBytes, 0);
  const uint32_t bad[][5] = {{16, 16, 1000, 16, 16},   {16, 16, 2048 * 64, 16, 16}, {16, 16, 1024, 2, 128},
                             {16, 16, 1024, 65536, 65536}, {16, 16, 1024, 16, 15}, {24, 16, 1024, 16, 16}};
  for (const auto& v : bad) {
    bool refused = false;
    try {
      make_job(header.data(), parent.data(), v[0], v[1], v[2], v[3], v[4]);
    } catch (const std::string&) {
      refused = true;
    }
    CHECK(refused);
  }
}

// Anchored operands: 14 in the first 192 and last 480 columns, 4 between, 122 at column 0 (A) or 32 (B); one sign per
// row, and B rows alternate it on odd columns from 192 on; the row signs change A with every seed.
static void anchored_pattern() {
  const std::vector<uint8_t> header(kHeaderBytes, 3), parent(kParentBytes, 4);
  const Job job = make_job(header.data(), parent.data(), 32, 32, 1024, 16, 16, nullptr, kAnchored);
  bool negative_rows[2] = {};
  for (uint32_t side = 0; side < 2; side++) {
    const auto plane = values_plane(job, 7, side);
    for (uint32_t row = 0; row < 32; row++) {
      uint8_t chunk[1024];
      plane.chunk(row, chunk);
      const bool negative = row_hash(7, side, row) & 1u;
      negative_rows[side] |= negative;
      for (uint32_t j = 0; j < 1024; j++) {
        const int magnitude = j == 32 * side ? 122 : (j < 192 || j >= 1024 - 480) ? 14 : 4;
        const bool flip = negative ^ (side && j >= 192 && (j & 1u));
        CHECK(int8_t(chunk[j]) == (flip ? -magnitude : magnitude));
      }
    }
  }
  CHECK(negative_rows[0] && negative_rows[1]);
  CHECK(values_root(job, 7, 0) != values_root(job, 8, 0));
}

// Windowed anchored operands at k 6144: fixed base sign for columns 0..5887, then 32 groups of 8 columns signed by
// row_key bits; B keeps its odd-column alternation past column 192 and the anchor swap at columns 0/32.
static void windowed_pattern() {
  const std::vector<uint8_t> header(kHeaderBytes, 3), parent(kParentBytes, 4);
  const Job job = make_job(header.data(), parent.data(), 32, 32, kAnchoredMaxK, 16, 16, nullptr, kWindowed);
  bool tail_neg[2] = {};
  for (uint32_t side = 0; side < 2; side++) {
    const auto plane = values_plane(job, 7, side);
    for (uint32_t row = 0; row < 32; row++) {
      const uint32_t key = row_hash(7, side, row);
      for (uint32_t j = 0; j < kAnchoredMaxK; j += 1024) {
        uint8_t chunk[1024];
        plane.chunk(row * (kAnchoredMaxK / 1024) + j / 1024, chunk);
        for (uint32_t o = 0; o < 1024; o++) {
          const uint32_t col = j + o;
          const int magnitude = col == 32 * side ? 122 : (col < kAnchorHead || col >= kAnchoredMaxK - kAnchorTail) ? 14 : 4;
          const uint32_t base =
              col < kAnchoredMaxK - kWindowedSeedCols ? 0u : (key >> ((col - (kAnchoredMaxK - kWindowedSeedCols)) >> 3)) & 1u;
          if (col >= kAnchoredMaxK - kWindowedSeedCols && base) tail_neg[side] = true;
          const bool flip = (base ^ (side && col >= kAnchorHead && (col & 1u))) != 0;
          CHECK(int8_t(chunk[o]) == (flip ? -magnitude : magnitude));
        }
      }
    }
  }
  CHECK(tail_neg[0] && tail_neg[1]);
  CHECK(values_root(job, 7, 0) != values_root(job, 8, 0));
}

// Packed panels (v4.h) place every entry once, and B's permutation hands lane t of a 96-row span its 24 rows in
// order.
static void panel_layout() {
  for (const uint32_t panel_rows : {kPanelRowsA, kPanelRowsB}) {
    const uint32_t rows = 2 * panel_rows, k = 128;
    std::vector<uint8_t> seen(size_t(rows) * k, 0);
    for (uint32_t r = 0; r < rows; r++)
      for (uint32_t j = 0; j < k; j++) {
        const size_t at = panel_offset(r, j, k, panel_rows);
        CHECK(at < seen.size() && !seen[at]);
        if (at < seen.size()) seen[at] = 1;
      }
  }
  // Logical row 16t + 2j + p (j < 8) and 64 + 8t + 2(j - 8) + p (j >= 8) sit at physical row 8j + 2t + p of its span
  // (row stride kPanelSlice, unswizzled chunk).
  CHECK(panel_offset(16 * 1 + 2 * 3 + 1, 0, 64, kPanelRowsB) / kPanelSlice == 8 * 3 + 2 * 1 + 1);
  CHECK(panel_offset(96 + 64 + 8 * 3 + 2 * 3, 0, 64, kPanelRowsB) / kPanelSlice == 96 + 8 * 11 + 2 * 3);
}

int main(int argc, char** argv) {
  dtype_vectors();
  panel_layout();
  shape_bounds();
  anchored_pattern();
  windowed_pattern();
  b200_vectors();
  transcript_vectors();
  norm_vectors();
  win_bound();
  const bool dump = argc == 3 && !std::strcmp(argv[1], "--dump");
  int index = 0;
  for (const Case& c : kCases) {
    const Job job = case_job(c);
    const Seeds seeds = derive_seeds(job, values_root(job, c.seed, 0), values_root(job, c.seed, 1));
    std::array<uint8_t, 64> message;
    const Hash jackpot = tile_jackpot(job, seeds, c.seed, c.seed, c.tile_row, c.tile_col, &message);
    const auto a = quantized_rows(job, seeds, c.seed, 0, c.tile_row * job.h, job.h);
    const std::string quant_a = hex(b3_hash(a.data(), a.size(), nullptr));
    if (dump) {
      const std::string dir = std::string(argv[2]) + "/case-" + std::to_string(index);
      const auto proof = plain_proof(job, c.seed, c.seed, c.tile_row, c.tile_col);
      mkdir(dir.c_str(), 0755);
      FILE* f = std::fopen((dir + "/header.bin").c_str(), "wb");
      std::fwrite(job.header.data(), 1, job.header.size(), f);
      std::fclose(f);
      f = std::fopen((dir + "/proof.bin").c_str(), "wb");
      std::fwrite(proof.data(), 1, proof.size(), f);
      std::fclose(f);
      std::printf("case %d\nseed_a %s\nquant_a %s\nmessage %s\njackpot %s\n", index, hex(seeds.seed_a).c_str(),
                  quant_a.c_str(), hex(message.data(), 64).c_str(), hex(jackpot).c_str());
    } else {
      CHECK(hex(seeds.seed_a) == c.seed_a);
      CHECK(quant_a == c.quant_a);
      CHECK(hex(message.data(), 64) == c.message);
      CHECK(hex(jackpot) == c.jackpot);
    }
    index++;
  }
  if (failures) return 1;
  std::puts(dump ? "pearlhash-v4 dumped" : "pearlhash-v4 ok");
  return 0;
}
