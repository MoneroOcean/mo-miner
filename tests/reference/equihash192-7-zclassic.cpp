// CPU-only Equihash(192,7) acceptance oracle for Zclassic block 3209920.
// Compile/run: c++ -std=c++17 -O2 -Wall -Wextra -pedantic tests/reference/equihash192-7-zclassic.cpp -o /tmp/equihash_192_7_zclassic && /tmp/equihash_192_7_zclassic

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

#include "equihash-reference.h"
#include "sha256-reference.h"

namespace {

using equihash_reference::from_hex;

constexpr equihash_reference::Scheme<192, 7> scheme{"ZcashPoW"};
constexpr unsigned HEADER_LENGTH = 140, COMPACT_SIZE_LENGTH = 3, SOLUTION_LENGTH = scheme.solution_length;
constexpr unsigned TEST_BUFFER_LENGTH = 5120, TEST_ROWS = TEST_BUFFER_LENGTH / scheme.segment;
constexpr unsigned MAX_SOLUTIONS = (TEST_BUFFER_LENGTH - 1) / SOLUTION_LENGTH;
static_assert(scheme.hash_length == 48 && scheme.segment == 24, "unexpected hash layout");
static_assert(SOLUTION_LENGTH == 400, "unexpected solution width");

using Solution = decltype(scheme)::Solution;
using Dump = std::array<std::uint8_t, TEST_BUFFER_LENGTH>;

int verify_solver_dump(const equihash_reference::Header& header, const Solution& known_solution, const Dump& dump) {
  const unsigned count = dump[0];
  if (count == 0 || count > MAX_SOLUTIONS) {
    std::cerr << "solutions=" << count << " (expected 1.." << MAX_SOLUTIONS << ")\n";
    return 10;
  }

  const auto failure = [count](unsigned verified, const char* reason, unsigned at, int code) {
    std::cerr << "solutions=" << count << " verified=" << verified << ' ' << reason << '=' << at << '\n';
    return code;
  };
  std::array<Solution, MAX_SOLUTIONS> proofs;
  for (unsigned i = 0; i < count; ++i) {
    auto& proof = proofs[i];
    std::copy_n(dump.begin() + 1 + i * SOLUTION_LENGTH, SOLUTION_LENGTH, proof.begin());
    if (!scheme.verify(header, proof)) return failure(i, "invalid_proof", i, 11);
    const auto end = proofs.begin() + i;
    if (std::find(proofs.begin(), end, proof) != end) return failure(i, "duplicate_proof", i, 12);
  }
  for (unsigned i = 1 + count * SOLUTION_LENGTH; i < dump.size(); ++i)
    if (dump[i] != 0) return failure(count, "nonzero_padding_byte", i, 13);

  const auto end = proofs.begin() + count;
  const bool known = std::find(proofs.begin(), end, known_solution) != end;
  std::cerr << "solutions=" << count << " verified=" << count << " known=" << (known ? 1 : 0) << '\n';
  return known ? 0 : 14;
}

} // namespace

int main(const int argc, char** argv) {
  constexpr auto header =
      from_hex<HEADER_LENGTH>("04000000ecf888bb9e8440dff1eca5ff69c277e85462f306ec785719a76e4dd20f0b0000c450f3fd"
                              "2a66b462f4133c48cc636655ac055de95072bd693514c9c7156dfa8de2004d086a6929b60cb4e4ef"
                              "bbfcf41d3fda50ad985fc421c990217a1daef400c58d776ad03c141e8001fde00f6dcbadb169c913"
                              "1b3a07c44e9b11ca00000000000000005b15db75");
  constexpr auto compact_size = from_hex<COMPACT_SIZE_LENGTH>("fd9001");
  constexpr auto solution =
      from_hex<SOLUTION_LENGTH>("000870397e46deb5da1b012d60132a670f44b56bcc3d62efab0f5fe274a4d7c74b5ac57ba1f80d89"
                                "873459c67a1dbd5c11b10af944f4a507b01d143e4c10fa3f99975a00fb4f2b9dc5c9db0c9ce7fd89"
                                "d8aeab27b9ab4b65974673cfd566c56e63c90e4911756fab9a579ed290934b91545505ecb0796eae"
                                "d74172eac24232aec77064e87335363a5e67a282a69cfd3e15abe16cabcb28bbb9b268e90a9785c8"
                                "0be303e2713b47b43188f7e3361c8045200feefe0368b5a1fdd5527a45c3365f2ccebaf29576a7e8"
                                "01eae51de4694c3a678da0f0b04ce00a654cfc20fe0eb132ae0d295a07afb7c51514124bdd8180dd"
                                "614363f5bca625f9dd2d02cdf0d40a0066ad121de47c736e894bf5de9b8bd29ff09a72284877514d"
                                "695635121f1a4b63c2859da3279a6ad375fba1e7022f9428b76950fea7140ab892e5c64adb33f90e"
                                "d025ec12a417c13551ab551408d72d1111a4b14ea4efa729bf64db883f38131bdb8aa6324f1fd4bf"
                                "e2f99781bc554e5d6635d4e15b4335301b0cc3272d1f18c13226aef428fe049fe36241d98fafc610");
  constexpr auto expected_hash = from_hex<32>("0000047969f6f267b909cc01a006fb05b91bea8c2ac51cc857f1cdf605b95978");
  // The first two 24-byte generation rows are the complete digest for hash index zero.
  constexpr auto expected_first_digest = from_hex<48>("d22c1ef2a4fcd68dbc24ef7b7ac6df11c264375afae2010eba986ec05717f17e"
                                                      "f9617c716cd961115eff3f21fd401b73");

  if (argc == 2 && std::string(argv[1]) == "--generation") {
    Dump dump{};
    for (unsigned row = 0; row < TEST_ROWS; ++row) {
      const auto digest = scheme.digest(header, row / scheme.per_hash);
      const unsigned offset = (row % scheme.per_hash) * scheme.segment;
      std::memcpy(dump.data() + row * scheme.segment, digest.data() + offset, scheme.segment);
    }
    std::cout << reference::to_hex(dump) << '\n';
    return 0;
  }

  if (argc == 2 && std::string(argv[1]) == "--verify-solutions") {
    std::string text;
    if (!(std::cin >> text)) {
      std::cerr << "missing solver dump\n";
      return 15;
    }
    Dump dump{};
    if (!reference::parse_hex(text, dump)) {
      std::cerr << "solver dump must be exactly " << TEST_BUFFER_LENGTH * 2 << " hexadecimal characters\n";
      return 16;
    }
    return verify_solver_dump(header, solution, dump);
  }
  if (argc != 1) {
    std::cerr << "usage: " << argv[0] << " [--generation|--verify-solutions]\n";
    return 17;
  }

  if (compact_size[0] != 0xfd || compact_size[1] != 0x90 || compact_size[2] != 0x01) { return 1; }
  if (scheme.digest(header, 0) != expected_first_digest) { return 5; }
  if (!scheme.verify(header, solution)) { return 2; }
  const auto block = reference::concatenate(header, compact_size, solution);
  if (reference::reversed(sha256_reference::sha256d(block)) != expected_hash) { return 3; }

  auto invalid = solution;
  invalid.fill(0);
  if (scheme.verify(header, invalid)) { return 4; }
  return 0;
}
