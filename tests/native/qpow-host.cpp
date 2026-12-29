// QPoW host reference checks (tests/qpow-host.js): permutation and sponge against the qp-poseidon and Quantus
// reference-engine vectors, and the search path (structured low nonce half, per-thread round 1, single-word last
// round) against the plain consensus hash, also in field32.h's 32-bit words (the Xe2 kernel's source). `print` writes
// the device vectors used by tests/vectors. Built with MOM_QPOW_DEVICE_MODEL it checks the NVPTX lazy reduction's host
// model instead (poseidon2.h kLazy); with MOM_QPOW_AMD_MODEL the AMD field core, and with MOM_QPOW_AMD_DEVICE_MODEL too
// its lazy device form.
#include "../../sycl/qpow/field32.h"

#include <random>

#include "hex-fixture.h"
#include "test-check.h"

using namespace mom_qpow;

static test::Failures check{"FAIL ", stdout};

struct HashVector {
  const char *header, *nonce, *hash;
  uint64_t mid[12];
};
// Quantus reference engine v4.2.1, crates/pow-core/src/lib.rs NONCE_HASH_KVS (header, big-endian nonce, hash,
// midstate).
static const HashVector kHashVectors[] = {
    {"0000000000000000000000000000000000000000000000000000000000000000",
     "0000000000000000000000000000000000000000000000000000000000000000"
     "0000000000000000000000000000000000000000000000000000000000000000",
     "8e64e3d8e0f38f882e8501f9e525df0a95d2e91e9cfc32c9248d756fb07780e2"
     "f8fdca2c5a54441e6fcd8d774a5f6aae72f36d1c76bc19f691a0d4f6c607e8cc",
     {0x8646d336b5a0fccd, 0x818ca59548916345, 0x49475e8bc9c928bc, 0xc469163bcdc4900b, 0xe4421fafacd59087,
      0x633f49b998698d66, 0x4a9067e3883e76da, 0x193039e85ea14472, 0x203d2d3ee6a8eba8, 0xef5b9ce39bcff072,
      0xc16a3c8dd5680003, 0xd77c52ab5bf7cf1f}},
    {"0101010101010101010101010101010101010101010101010101010101010101",
     "0000000000000000000000000000000000000000000000000000000000000000"
     "0000000000000000000000000000000000000000000000000000000000000001",
     "e4ef79db80b642a093d7e38e6a6daac7ec1cca7293ddbe3710b4e6781be4add0"
     "b93f7e3440626df5bb23b757436787ba8d3fd0a2652e387f8af5bd8a5cc2ce2f",
     {0x788cf743676a5c85, 0xdce1d727e1189b53, 0x36e0e019f5a0bf3a, 0x806487dd9c3bf83f, 0xcb6d7300de1ab5fe,
      0x7dbe191fa64fc6b7, 0x95dedc7fe99861be, 0xb1a3885303f7467d, 0x891eb002a34a0f17, 0x4be4cf057a87208a,
      0xe9113e7dc541745f, 0xfaeda908097d00f1}},
    {"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "0000000000000000000000000000000000000000000000000000000000000000"
     "0000000000000000000000000000000000000000000000001234567890abcdef",
     "7f6c410ce62e7fc54811ad3b8b92664ac0f8b1d2cd6eb163129251146e7ee34d"
     "27794aaae1b31eaaeb98ab835bae6a2b9ac4ad6f08c95903e1423f0b865816ff",
     {0xf6fc848ab2dddc18, 0xfd88d1f0ccda99fe, 0x27cfa43b8ab9947a, 0x6a505b37f02183d3, 0x5f98f1d3524fb0c6,
      0xd6de4efd98793e2e, 0xf3f205bd1e4d4526, 0xc0c9046201e91dd6, 0xcd2d28eef32b18de, 0xa303ecbc8e98000c,
      0x3db245e7738f3aca, 0xbc55f7553023863e}},
    {"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
     "0000000000000000000000000000000000000000000000000000000000000000"
     "000000000000000000000000000000000000000000000000ffffffffffffffff",
     "822f70999ee517f610b51bbb79ba88bfbb19cb77b316df25d8aeb4c268267355"
     "5e9fc6a588ee96dcce4ff0d2b8d97f4aa89d0f46c97f9027b386d42b14be5100",
     {0xd1fe93daa1f07409, 0x0ea440f2b57a0ecf, 0x3b7a1f3cb2d48e39, 0x43a5a1255658d1b2, 0xebe00ad8f0fe28c0,
      0xb5618e7c6d6072d1, 0x158b7b19f80ec62c, 0x329a91c8de5575c2, 0xd1637d851a474212, 0x2d927735708f3b7d,
      0x6219c7cf8ef5af51, 0x802028c39ccd8f13}},
    {"0707070707070707070707070707070707070707070707070707070707070707",
     "00000000000000000000000000000000000000000deadbeefcafe00000000000"
     "0000000000000000000000000000000000000000000000001234567890abcdef",
     "eab81cdb33db293aef7e1f10f85cb08d17bc197c284d46a25d9dc57cdb7ba878"
     "adf3f5c354318121876795aab08c0941afda21d835383faa2f139c26be31a30a",
     {0x41885398f5b05a0d, 0xb7f17cee3f70d242, 0x307aecc5bca54c7e, 0xb74164c0d6de7e91, 0x0c0a9b27281c8181,
      0xd84ddf12fdddf0ee, 0x88f8cdf552c0a15e, 0x88da4cfbfbf92d22, 0x8c344261349149db, 0x0c0fd0d6a8444652,
      0x7a57b00736d58568, 0x9ad40597f4fe2abc}},
};

// qp-poseidon src/poseidon2.rs P3_ZERO_RESULT and P3_SEQ_RESULT (input 1..12).
static const uint64_t kZero[12] = {0xc9bc9432e1686884, 0x03ecbab0dcdd2189, 0x5e7ac885b3dc1215, 0x6ac07513801d191f,
                                   0xca5c593fb184dcfc, 0x414dec5f3e455287, 0x1a17df170127ae41, 0xe7e592bd0af9b0a5,
                                   0xc71a9b27edc66a4c, 0x2728671759ac43c2, 0xb9969c20f7f672f9, 0xc5140b586823b92f};
static const uint64_t kSeq[12] = {0x7e9574e2a3d6c48b, 0x9d7bc16d282d2f2b, 0x798826626d94a498, 0x0831011bb22304c7,
                                  0xbdccb5931fffd16c, 0xe98687714dacbefc, 0xc6a1ed29dd75e027, 0x1aec96681d15f765,
                                  0xc74b2c710b170a23, 0x5fb4aff45e9c24fb, 0x1fb3d228db0127eb, 0xe201a7e214b16e74};

// The search path's top word for a counter, as qpow.cpp's kernels compute it: poseidon2.h's or field32.h's.
template <bool F32 = false> static uint64_t counter_word(const uint64_t* const mid, const uint64_t counter) {
  Steps steps;
  const Segment g = segment_setup(mid, counter >> kSegmentBits, steps, F32 ? kNoRc : kExternalRc[1]);
  const uint32_t t = static_cast<uint32_t>(counter & kSegmentMask), t0 = t >> kStepBits,
                 t1 = t & ((1u << kStepBits) - 1);
  uint64_t o0, o4;
  if (F32) {
    field32::item_boxes<16>(g, t0, o0, o4);
    return bswap64(field32::first_word<16>(g, o0, o4, steps.p[t1]));
  }
  item_boxes(g, t0, o0, o4);
  return bswap64(first_word(g, o0, o4, steps, t1));
}

// The search path's top word for counter c equals the consensus hash of the nonce it stands for.
static void check_search(const uint8_t* header, const uint8_t* high, const uint64_t counter) {
  uint8_t nonce[64], digest[64];
  std::memcpy(nonce, high, 32);
  low_nonce(counter, nonce + 32);
  hash(header, nonce, digest);
  uint64_t mid[12];
  midstate(header, high, mid);
  check(counter_word(mid, counter) == topWord(digest) && counter_word<true>(mid, counter) == topWord(digest),
        "search path at counter " + std::to_string(counter));
}

// Search words at a zero header and nonce high half: two counters where the NVPTX lazy reduction slips and a neighbour
// of the first, in the same work-item, where it does not (found by comparing the model with the exact path over
// 1.024 x 10^8 counters: 33 slips).
struct LazyCase {
  uint64_t counter, exact, model;
};
static const LazyCase kLazyCases[] = {{328042, 0x42435e7775518ace, 0x8156a9cbe3d0adb6},
                                      {328043, 0x1567c8fb4850d2da, 0x1567c8fb4850d2da},
                                      {22984551, 0x3f284d8c36473323, 0xfd6ddf47c5f152a9}};

static const uint8_t kZeroBytes[32] = {};
template <bool F32 = false>
static uint64_t search_word(const uint64_t counter, const uint8_t* const header = kZeroBytes,
                            const uint8_t* const high = kZeroBytes) {
  uint64_t mid[12];
  midstate(header, high, mid);
  return counter_word<F32>(mid, counter);
}

// field32.h's words of x, and the canonical value of a word pair.
static field32::Felt f(const uint64_t x) { return field32::felt(x); }
static uint64_t canon(const field32::Felt a) { return mom_qpow::canon(field32::value(a)); }

int main(int argc, char** argv) {
#if defined(MOM_QPOW_DEVICE_MODEL)
  for (const LazyCase& c : kLazyCases)
    check(search_word(c.counter) == c.model, "device model word at counter " + std::to_string(c.counter));
  if (check.count) return 1;
  std::printf("PASS qpow device model\n");
  return 0;
#endif
  for (const LazyCase& c : kLazyCases)
    check(search_word(c.counter) == c.exact && search_word<true>(c.counter) == c.exact,
          "exact search word at counter " + std::to_string(c.counter));
  if (argc == 4 && std::string(argv[1]) == "print") { // print <header||high hex> <counter>
    uint8_t blob[64], nonce[64], digest[64];
    from_hex(argv[2], blob);
    std::memcpy(nonce, blob + 32, 32);
    low_nonce(std::stoull(argv[3], nullptr, 0), nonce + 32);
    hash(blob, nonce, digest);
    std::printf("%s %s\n", hex(nonce).c_str(), hex(digest).c_str());
    return 0;
  }

  uint64_t s[12] = {};
  permute(s);
  for (unsigned i = 0; i < 12; ++i) check(canon(s[i]) == kZero[i], "permutation of zero");
  for (unsigned i = 0; i < 12; ++i) s[i] = i + 1;
  external_layer(s);
  const uint64_t layer[12] = {144, 156, 168, 148, 172, 184, 196, 176, 200, 212, 224, 204};
  for (unsigned i = 0; i < 12; ++i) check(canon(s[i]) == layer[i], "external layer of 1..12");
  for (unsigned i = 0; i < 12; ++i) s[i] = i + 1;
  permute(s);
  for (unsigned i = 0; i < 12; ++i) check(canon(s[i]) == kSeq[i], "permutation of 1..12");
  const uint64_t sboxes[][2] = {{0, 0}, {1, 1}, {2, 128}, {5, 78125}, {0xFFFFFFFF, 0xFFFFFFFF}};
  for (const auto& c : sboxes) check(canon(sbox(c[0])) == c[1], "S-box of " + std::to_string(c[0]));
  // Non-canonical operands: p + x stands for x.
  TEST_CHECK(canon(mul(kP + 2, kP + 3)) == 6 && canon(add(~0ull, ~0ull)) == canon(2 * (~0ull - kP)) &&
             canon(sub(0, kP + 1)) == kP - 1 && canon(sub(1, ~0ull)) == canon(1 + kP - (~0ull - kP)));
  // The lazy helpers at the edges of their ranges, against exact 128-bit arithmetic.
  using Wide = unsigned __int128;
  const auto join64 = [](uint64_t hi, uint64_t lo) { return Wide{hi} << 64 | lo; };
  const auto modp = [](Wide x) { return static_cast<uint64_t>(x % kP); };
  const uint64_t edges[] = {0, 1, kEps, kP - 2, kP - 1, kP, kP + 1, ~0ull - 1, ~0ull, 1ull << 63};
  for (const uint64_t a : edges) {
    for (const uint64_t b : edges) {
#if !defined(MOM_QPOW_AMD_DEVICE_MODEL) // these words reach the AMD device slips (checked at "AMD reduce edges")
      const uint64_t ab = modp(Wide{a} * b), aa = modp(Wide{a} * a);
      for (const uint64_t c : edges)
        for (const uint32_t h : {0u, 1u, 11u}) {
          const uint64_t want = modp(Wide{ab} + modp(join64(h, c)));
          check(canon(mul_add(a, b, Acc{c, h})) == want, "mul_add edges");
        }
      check(canon(mul(a, b)) == ab, "mul edges");
      check(canon(square(a)) == aa, "square edges");
#endif
      uint64_t hi, lo;
      product_split(a, b, hi, lo);
      const Wide x = Wide{a} * b;
      check(hi == static_cast<uint64_t>(x >> 64) && lo == static_cast<uint64_t>(x), "four-product multiply edges");
      if (b < kP) {
        const uint64_t sum = modp(Wide{a} + b);
        check(canon(add_small(a, b)) == sum && canon(field32::add_small(f(a), b)) == sum, "add_small edges");
      }
    }
  }
  for (const uint32_t x : {0u, 1u, 2u, 0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu}) {
    check(eps_mul(x) == static_cast<uint64_t>(x) * kEps, "x * kEps edges");
  }
  // add_rc for sums up to the bridge's 783 * 2^64 and constants at the corners of its range.
  for (const uint64_t lo : edges)
    for (const uint32_t z : {0u, 1u, 27u, 783u})
      for (const uint64_t k : {uint64_t{0xFFFFFFFEu - z} << 32 | z, uint64_t{z}, uint64_t{0xFFFFFFFEu - z} << 32 | ~0u,
                               uint64_t{kBridgeRc[6]}, uint64_t{kBridgeRc[5]}})
        check(canon(add_rc(Acc{lo, z}, k)) == modp(join64(z, lo) + k), "add_rc edges");
  // field32.h's carries and borrows with every word of the operands and of the row sum at its edges; mul_add's b at
  // most the largest internal diagonal entry.
  const uint32_t words[] = {0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF};
  std::vector<uint64_t> values(std::begin(kDiag), std::end(kDiag));
  for (const uint32_t lo : words)
    for (const uint32_t hi : words) values.push_back(uint64_t{hi} << 32 | lo);
  // field32's reduce leaves one wrap in: a sum with words 1 and 2 zero and word 0 below word 3 is 2^32 - 1 too large.
  const auto lazy = [&](Wide x) {
    const auto word = [x](const unsigned i) { return static_cast<uint32_t>(x >> (32 * i)); };
    return modp(x + (word(1) == 0 && word(2) == 0 && word(0) < word(3) ? kEps : 0));
  };
  for (const uint64_t a : values) {
    check(canon(field32::square<16>(f(a))) == lazy(Wide{a} * a), "field32 square edges");
    for (const uint64_t b : values) {
      const Wide ab = Wide{a} * b;
      check(canon(field32::mul<16>(f(a), f(b))) == lazy(ab), "field32 mul edges");
      if (b > kDiag[9]) continue;
      for (const uint32_t x : words)
        for (const uint32_t y : words)
          for (const uint32_t z : {0u, 1u, 11u}) {
            const Wide row = join64(z, uint64_t{y} << 32 | x);
            const field32::Row r{x, y, z};
            check(canon(field32::mul_add<16>(f(a), f(b), r)) == lazy(ab + row), "field32 mul_add edges");
            if (std::find(std::begin(kDiag), std::end(kDiag), b) == std::end(kDiag)) continue;
            // The internal diagonal's forms of combine.
            const field32::Felt d = field32::small(b) ? field32::mul_add<16, true, true>(f(a), f(b), r)
                                                      : field32::mul_add<16, true>(f(a), f(b), r);
            check(canon(d) == lazy(ab + row), "field32 diagonal edges");
          }
    }
  }
#if defined(MOM_QPOW_XE2)
  // A zero input on each doubly negative row. The two limb sums are 0 and 6B-1.
  // L = B+4, so a 2B bias would overflow q.high + carry. Include the shifted keys' bias.
  {
    field32::Felt state[12] = {};
    field32::signed_dots(state, kDiag, field32::Row{0, 0xffffffffu, 5}, std::make_integer_sequence<unsigned, 12>{});
    for (const unsigned i : {0u, 8u, 9u}) check(canon(state[i]) == 0x1fffffffcull, "negative diagonal carry");
  }
#endif
  const auto sum = [&](const field32::Row r) {
    return join64(r.z, uint64_t{r.y} << 32 | r.x) + (Wide{r.carry} << 32);
  };
  for (const uint32_t ax : words)
    for (const uint32_t ay : words)
      for (const uint32_t bx : words)
        for (const uint32_t by : words) {
          const field32::Row a{ax, ay, 11}, b{bx, by, 1};
          check(sum(field32::add<16>(a, b)) == sum(a) + sum(b), "field32 add edges");
          // add_rc for rows up to 783 * 2^64, with constants in its range (low word at least z, high word at most
          // 2^32 - 2 - z) and the external and bridge constants.
          for (const uint32_t z : {0u, 1u, 27u, 783u})
            for (const uint64_t k : {uint64_t{bx} << 32 | by, kExternalRc[0][0], kExternalRc[7][11], kBridgeRc[5]})
              if (static_cast<uint32_t>(k) >= z && (k >> 32) <= 0xFFFFFFFEu - z)
                TEST_CHECK(canon(field32::add_rc<16>(field32::Row{ax, ay, z}, k)) == modp(sum({ax, ay, z}) + k));
        }
  for (const uint64_t a : edges)
    for (const uint32_t k : words)
      check(canon(field32::sub_small(f(a), k)) == modp(Wide{a} + kP - k), "sub_small edges");
  for (const uint64_t v : edges) {
    for (unsigned i = 0; i < 12; ++i) s[i] = i % 3 ? v : ~0ull - i;
    uint64_t lazy[12];
    field32::Felt words[12];
    field32::Row rows[12];
    std::memcpy(lazy, s, sizeof(lazy));
    for (unsigned i = 0; i < 12; ++i) words[i] = f(s[i]);
    external_layer(lazy);
    field32::external_layer<16>(words, rows);
    // Row r of E on x, exactly.
    const auto e_row = [](const uint64_t* const x, const unsigned r) {
      static const unsigned m4[4][4] = {{2, 3, 1, 1}, {1, 2, 3, 1}, {1, 1, 2, 3}, {3, 1, 1, 2}};
      Wide sum = 0;
      for (unsigned c = 0; c < 12; ++c) sum += Wide{m4[r % 4][c % 4]} * (r / 4 == c / 4 ? 2 : 1) * x[c];
      return sum;
    };
    uint64_t once[12];
    for (unsigned r = 0; r < 12; ++r) {
      const uint64_t x = modp(e_row(s, r));
      check(canon(lazy[r]) == x && canon(field32::fold(rows[r])) == x, "external layer at the word edges");
      once[r] = modp(e_row(s, r) + (r < 2)); // and the sponge pad
    }
    // The bridge: E (E s + pad) + kExternalRc[0], against bridge_layer and field32's rows with kBridgeRc.
    std::memcpy(lazy, s, sizeof(lazy));
    bridge_layer(lazy);
    field32::bridge_layer<16>(words, rows);
    for (unsigned r = 0; r < 12; ++r) {
      const uint64_t x = modp(e_row(once, r) + kExternalRc[0][r]);
      TEST_CHECK(canon(lazy[r]) == x && canon(field32::add_rc<16>(rows[r], kBridgeRc[r])) == x && rows[r].z < 784 &&
                 rows[r].carry < 784);
    }
  }

  for (const HashVector& v : kHashVectors) {
    uint8_t header[32], nonce[64], expected[64], digest[64];
    from_hex(v.header, header);
    from_hex(v.nonce, nonce);
    from_hex(v.hash, expected);
    hash(header, nonce, digest);
    check(std::memcmp(digest, expected, 64) == 0, std::string("hash of header ") + v.header);
    midstate(header, nonce, s);
    for (unsigned i = 0; i < 12; ++i) check(canon(s[i]) == v.mid[i], std::string("midstate of header ") + v.header);
  }

  // Counter edges: the first steps, the segment edge, the felt carry at segment 2^30, the last counter, random ones.
  std::mt19937_64 random(1);
  uint8_t header[32], high[32];
  for (unsigned trial = 0; trial < 8; ++trial) {
    for (auto& b : header) b = static_cast<uint8_t>(random());
    for (auto& b : high) b = static_cast<uint8_t>(random());
    for (unsigned step = 0; step < 64; ++step) check_search(header, high, 64 * uint64_t{trial} + step);
    for (const uint64_t c : {kSegmentMask, kSegmentMask + 1, (uint64_t{1} << 61) - 1, uint64_t{1} << 61, ~uint64_t{0},
                             ~uint64_t{0} - 63, random()})
      check_search(header, high, c);
  }
  // The review's pinned counters at a zero header and nonce high half (earlier lazy slips).
  for (const uint64_t c : {3976210u, 3976211u, 9886310u}) check_search(kZeroBytes, kZeroBytes, c);
  // The host verdict (qpow.cpp): at difficulty 4, counter 22984551 counts by its exact hash although its device word
  // slipped; the test mode refuses the slipped word.
  uint8_t blob[72] = {}, target[32], digest[64];
  std::memset(target, 0xff, 32);
  target[0] = 0x3f; // top 256 bits of (2^512 - 1) / 4
  const LazyCase& slip = kLazyCases[2];
  check(keep_candidate(blob, slip.counter, bswap64(slip.model), target, digest) && topWord(digest) == slip.exact,
        "a slipped device word whose exact hash meets the target");
  TEST_CHECK(!keep_candidate(blob, slip.counter, bswap64(slip.model), nullptr, digest) &&
             keep_candidate(blob, slip.counter, bswap64(slip.exact), nullptr, digest));
  // take_hits on device hit lists (PowHits<uint64_t>: the device word is the byte swap of the top word). Mining:
  // counter 50879840's slipped model word (0x25ad...) passes the difficulty-4 device filter but its exact hash
  // (0xc09b...) misses the target, so it is dropped; 22984551's slipped word was filtered out on the device.
  struct Hits {
    uint32_t count;
    uint64_t nonce[2], hash[2][4];
  };
  const auto take = [&](const Hits& hits, const uint64_t first, const uint8_t* const goal) {
    uint64_t pnonce[2];
    uint8_t output[64], mix[64];
    return take_hits(blob, hits, first, goal, pnonce, output, mix);
  };
  const uint64_t passes = 0x25ad9168a8e211b0;
  TEST_CHECK(passes <= 0x3fffffffffffffff && take(Hits{1, {50879840}, {{bswap64(passes)}}}, 50879840, target) == 0 &&
             take(Hits{2, {50879840, slip.counter}, {{bswap64(passes)}, {bswap64(slip.exact)}}}, 50879840, target) ==
                 1);
  // Test mode asks for one counter at an all-ones device threshold: a lazy slip returns 0, any other hit list (none,
  // another counter, more than one) is a device fault (-1), never taken for a slip.
  check(take(Hits{1, {slip.counter}, {{bswap64(slip.exact)}}}, slip.counter, nullptr) == 1 &&
            take(Hits{1, {slip.counter}, {{bswap64(slip.model)}}}, slip.counter, nullptr) == 0 &&
            take(Hits{0, {}, {}}, slip.counter, nullptr) == -1 &&
            take(Hits{1, {slip.counter + 1}, {{bswap64(slip.exact)}}}, slip.counter, nullptr) == -1 &&
            take(Hits{2, {slip.counter, slip.counter}, {{bswap64(slip.exact)}, {bswap64(slip.exact)}}}, slip.counter,
                 nullptr) == -1,
        "test-mode hit lists other than the one requested counter are faults");
  // The steps cache uploads on a state's first launch and never trusts a table whose upload failed: the device may
  // hold either one.
  {
    StepsCache cache;
    Steps a{}, b{};
    b.p[0][0] = 1;
    unsigned uploads = 0;
    const auto upload = [&](const Steps&) { ++uploads; };
    cache.use(a, upload);
    cache.use(a, upload);
    try {
      cache.use(b, [&](const Steps&) {
        ++uploads;
        throw 0;
      });
    } catch (int) {}
    cache.use(a, upload);
    check(uploads == 3, "steps cache: first upload, a repeat skipped, no trust after a failed upload");
  }
#if defined(MOM_QPOW_AMD_MODEL)
  // The first counter where the AMD device form slips in this midstate (8 slips in counters 5.12 x 10^7 .. 2.512 x 10^8
  // of it and the zero one, none below), and neighbours.
  {
    std::mt19937_64 seed(7);
    uint8_t h[64];
    for (auto& b : h) b = static_cast<uint8_t>(seed());
    TEST_CHECK(search_word(85281844, h, h + 32) == 0xc9883438df679a73 &&
               search_word(85281845, h, h + 32) == (amd::lazy() ? 0x990bc6af183e0f9c : 0x3bf820031f6bb17f) &&
               search_word(85281846, h, h + 32) == 0xd80700f6452b5fd5);
  }
  // The AMD core's carry chains at their carry and borrow edges and on random words, against 128-bit arithmetic.
  const uint32_t amd_words[] = {0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF};
  const auto pack = [](const uint32_t h, const uint32_t l) { return uint64_t{h} << 32 | l; };
  for (const uint32_t x3 : amd_words)
    for (const uint32_t x2 : amd_words)
      for (const uint32_t x1 : amd_words)
        for (const uint32_t x0 : amd_words) {
          const uint64_t hi = pack(x3, x2), lo = pack(x1, x0);
          // The device form slips exactly where field-amd.h reduce says.
          const uint64_t m = uint64_t{x1} + x2;
          const bool slip = amd::lazy() && (m == 0 ? x0 < x3 : m == 1ull << 32 && uint64_t{x1} - 1 + x0 < x3);
          check((canon(amd::reduce(hi, lo)) == modp(join64(hi, lo))) != slip, "AMD reduce edges");
          check(canon(amd::fold(lo, x3 & 63)) == modp(join64(x3 & 63, lo)), "AMD fold edges");
          const uint64_t sum = lo + hi;
          check(hi >= kP || amd::add_small(lo, hi) == sum + (sum < hi ? kEps : 0), "AMD add_small edges");
        }
  for (unsigned trial = 0; trial < 1000000; ++trial) {
    const uint64_t a = random(), b = random(), c = random(), d = trial & 1 ? random() : ~0ull - (random() & 0xFFFF);
    uint64_t hi, lo, shi, slo;
    amd::product(a, b, hi, lo, c);
    check(join64(hi, lo) == Wide{a} * b + c, "AMD multiply-add");
    amd::square(d, shi, slo);
    check(join64(shi, slo) == Wide{d} * d, "AMD square");
    check(canon(amd::reduce(hi, lo)) == modp(join64(hi, lo)), "AMD reduce");
    uint64_t acc = a;
    uint32_t top = static_cast<uint32_t>(c & 15);
    amd::acc_add(acc, top, b, 3);
    check(join64(top, acc) == join64(c & 15, a) + join64(3, b), "AMD accumulator add");
  }
  if (check.count) return 1;
#endif
  uint8_t felt_low[32];
  low_nonce(~uint64_t{0}, felt_low);
  check(hex(felt_low) == "3fffff470d01001ec6fbff55b802003ac1000038f3feff613904006a4ffdff45",
        "low nonce half of the last counter");
  // Felt 6 at its top: segment bits all ones and t0 = 0, t1 = 1 take it past 2^31 (0x80000010), where a signed sum
  // overflows (tests/qpow-host.js traps signed overflow).
  low_nonce(0x1fffffff80000001, felt_low);
  TEST_CHECK(hex(felt_low) == "fdffff3f04000040efffff3f0b00004003000040fcffff3f10000080f5ffff3f");
  check_search(kZeroBytes, kZeroBytes, 0x1fffffff80000001);

  if (check.count) return 1;
  std::printf("PASS qpow host reference\n");
}
