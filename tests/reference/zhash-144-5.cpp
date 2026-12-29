// Bitcoin Gold's authoritative validator_144_5_btg_salt regression:
// github.com/BTCGPU/BTCGPU/blob/master/src/test/equihash_tests.cpp
#include <array>
#include <cstddef>
#include <cstdint>

#include "../../sycl/equihash-pow.h"
#include "equihash-reference.h"

namespace {

using equihash_reference::from_hex;

constexpr equihash_reference::Scheme<144, 5> scheme{"BgoldPoW"};
constexpr unsigned SOLUTION_LENGTH = scheme.solution_length;
static_assert(scheme.hash_length == 54 && scheme.segment == 18, "unexpected hash segment width");
static_assert(SOLUTION_LENGTH == 100, "unexpected solution width");

} // namespace

int main() {
  constexpr auto header =
      from_hex<140>("0400000008e9694cc2120ec1b5733cc12687b609058eec4f7046a521ad1d1e3049b400003e7420ed6f40659de0305ef9b7"
                    "ec037f4380ed9848bc1c015691c90aa16ff393000000000000000000000000000000000000000000000000000000000000"
                    "0000c9310d5874e0001f000000000000000000000000000000010b000000000000000000000000666666");
  constexpr auto solution = from_hex<100>(
      "01629b3779fd498defb2b0a551f7e111a8a003711acfe129622eb80bc98df66b9d8178b9670bacdc972b250fcb6715f437eb0addf858f941"
      "9c03f93a1be742e6377d4dcc4b9196afd811592ee4589cecfa321e7a9d5675338e7834923fe12b49f743a8d4");

  if (!scheme.verify(header, solution)) { return 1; }

  auto negative = solution;
  negative[0] ^= 0x80;
  if (scheme.verify(header, negative)) { return 2; }

  const auto preimage = reference::concatenate(header, std::array<std::uint8_t, 1>{solution.size()}, solution);
  std::uint8_t first[32], digest[32], target[32];
  mom_equihash::pow::sha256(preimage.data(), preimage.size(), first);
  mom_equihash::pow::sha256(first, sizeof(first), digest);
  for (unsigned i = 0; i < 32; ++i) target[i] = digest[31 - i];
  if (!mom_equihash::pow::meets_target(header.data(), header.size(), solution.data(), solution.size(), target))
    return 3;
  for (int i = 31; i >= 0; --i) {
    if (target[i]-- != 0) break;
  }
  if (mom_equihash::pow::meets_target(header.data(), header.size(), solution.data(), solution.size(), target)) return 4;

  struct Canonical {
    std::array<std::uint8_t, SOLUTION_LENGTH> encoded;
  };
  const std::array<Canonical, 2> verified = {{{solution}, {negative}}};
  std::array<std::uint8_t, 2 * SOLUTION_LENGTH + 1> output{};
  if (mom_equihash::pow::write_solutions(verified, solution.size(), output.size(), true, header.data(), header.size(),
                                         nullptr, output.data()) != 1 ||
      output[0] != 1 || !std::equal(solution.begin(), solution.end(), output.begin() + 1) ||
      output[1 + solution.size()] != 0)
    return 5;
  const std::array prefiltered = {negative, solution};
  const auto bytes = [](const auto& proof) { return proof.data(); };
  if (mom_equihash::pow::pack_solutions(prefiltered, solution.size(), 1 + solution.size(), false, output.data(),
                                        bytes) != 1 ||
      output[0] != 1 || !std::equal(negative.begin(), negative.end(), output.begin() + 1) ||
      output[1 + solution.size()] != 0)
    return 6;
  if (mom_equihash::pow::pack_solutions(prefiltered, solution.size(), 1, false, output.data(), bytes) != 0 ||
      output[0] != 0)
    return 7;
  if (mom_equihash::pow::pack_solutions(
          prefiltered, solution.size(), output.size(), true, output.data(),
          [&](const auto& proof) { return proof == negative ? nullptr : proof.data(); }) != 1 ||
      output[0] != 1 || !std::equal(solution.begin(), solution.end(), output.begin() + 1))
    return 8;
  return 0;
}
