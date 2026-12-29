// Independent Conflux Octopus light-mode correctness oracle (C++17).
// Consensus source pin: Conflux-Chain/conflux-rust@3790f62a7bfc24ffecbfec55d9882aa73bd3c4d3c
// Relevant files: crates/primitives/src/block_header.rs and crates/cfxcore/pow/src/{shared,
// seed_compute,cache,compute,lib}.rs. Vector: mainnet epoch 0x5f5e100 (stage 190).

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "keccak-reference.h"
#include "../common/rest-reference-bytes.h"

using Bytes = std::vector<std::uint8_t>;
using Hash256 = std::array<std::uint8_t, 32>;
using Node = std::array<std::uint8_t, 64>;

[[noreturn]] static void fail(const char* message) { throw std::runtime_error(message); }
static void require(bool condition, const char* message) {
  if (!condition) fail(message);
}

using reference::keccak;
using reference::load_le32;
using reference::load_le64;
using reference::store_le;
using reference::to_hex;

static Bytes big_endian(std::uint64_t value) {
  Bytes bytes;
  for (; value; value >>= 8U) bytes.insert(bytes.begin(), static_cast<std::uint8_t>(value));
  return bytes;
}

// RLP strings and lists use the same short and long length encodings with different tags.
static Bytes rlp(const Bytes& body, bool list = false) {
  if (!list && body.size() == 1 && body.front() < 0x80) return Bytes{ body.front() };
  const auto base = list ? 0xc0 : 0x80;
  Bytes out;
  if (body.size() <= 55) {
    out.push_back(base + body.size());
  } else {
    out = big_endian(body.size());
    out.insert(out.begin(), base + 55 + out.size());
  }
  out.insert(out.end(), body.begin(), body.end());
  return out;
}

static Bytes rlp_uint(std::uint64_t value) { return rlp(big_endian(value)); }

static Bytes rlp_list(const std::vector<Bytes>& values) {
  Bytes body;
  for (const auto& value : values) body.insert(body.end(), value.begin(), value.end());
  return rlp(body, true);
}

constexpr std::uint64_t difficulty = 0x1d30a3352ccULL, nonce = 0x35847700061b0795ULL;

static Bytes encode_header(std::uint64_t timestamp, bool with_nonce) {
  const auto field = [](const auto& hex) {
    const auto bytes = reference::from_hex<(sizeof(hex) - 1) / 2>(hex);
    return rlp(Bytes(bytes.begin(), bytes.end()));
  };
  std::vector<Bytes> fields{
      field("3b0169382426207060f5aac490c49ae7c33cb770716e8e333b5eeb0bdc628fbc"), // parent
      rlp_uint(0x5f5e100), // height
      rlp_uint(timestamp),
      field("1468d2a77f4f7acc66387e427e58e49b5f347932"), // author
      field("c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"), // transactions
      field("1140ea389846f3a8d49e135276a824e1408b46be1416bb951ceb736d1389e368"), // state
      field("12af19d53c378426ebe08ad33e48caf3efdaaade0994770c161c0637e65a6566"), // receipts
      field("d397b3b043d87fcd6fad1291ff0bfd16401c274896d8c63a923727f077b8e0b5"), // bloom
      rlp_uint(0),
      rlp_uint(difficulty),
      rlp_uint(0),
      rlp_uint(0x1c9c380), // gas limit
      rlp_list({field("6868eefc305484a91fd2754349295416d3c12e051ceb4f0104adc2de000c7070"),
                field("a5f6754d2431dd0646331f27dd165fe5f0126a638b171f54bb397decf1416bef")}), // referees
  };
  if (with_nonce) fields.push_back(rlp_uint(nonce));
  // Option<H256>::Some is a list. The current custom field has no base price.
  fields.push_back(rlp_list({field("ab010f45b50280114f697fdf72b3c338cc25b7947dec7caaaac4a9435500825e")}));
  fields.push_back(rlp(Bytes{0x03}));
  return rlp_list(fields);
}

static bool is_prime(std::uint64_t n) {
  if (n < 2 || n % 2 == 0) return n == 2;
  for (std::uint64_t d = 3; d <= n / d; d += 2)
    if (n % d == 0) return false;
  return true;
}

static std::uint64_t prime_size(std::uint64_t capacity, std::uint64_t unit) {
  std::uint64_t count = capacity / unit - 1;
  while (!is_prime(count)) count -= 2;
  return count * unit;
}

static std::uint64_t cache_size(std::uint64_t stage) {
  return prime_size((1ULL << 24U) + (1ULL << 16U) * stage, 64);
}

static std::uint64_t dataset_size(std::uint64_t stage) {
  return prime_size((1ULL << 32U) + (1ULL << 24U) * stage, 256);
}

static std::uint32_t fnv32(std::uint32_t a, std::uint32_t b) { return (a * 0x01000193U) ^ b; }

static std::uint64_t fnv64(std::uint64_t a, std::uint64_t b) { return (a * 0x01000193ULL) ^ b; }

static std::vector<Node> make_cache(std::uint64_t stage) {
  Hash256 seed{};
  for (std::uint64_t i = 0; i < stage; ++i) seed = keccak<32>(seed);
  std::vector<Node> cache(static_cast<std::size_t>(cache_size(stage) / 64));
  cache[0] = keccak<64>(seed);
  for (std::size_t i = 1; i < cache.size(); ++i) cache[i] = keccak<64>(cache[i - 1]);
  for (unsigned round = 0; round < 3; ++round) {
    for (std::size_t i = 0; i < cache.size(); ++i) {
      const std::size_t index = load_le32(cache[i].data()) % cache.size();
      const Node previous = cache[(i + cache.size() - 1) % cache.size()];
      const Node indexed = cache[index];
      Node mixed{};
      for (std::size_t j = 0; j < mixed.size(); ++j) mixed[j] = previous[j] ^ indexed[j];
      cache[i] = keccak<64>(mixed);
    }
  }
  return cache;
}

static Node dataset_item(const std::vector<Node>& cache, std::uint32_t node_index) {
  Node item = cache[node_index % cache.size()];
  store_le(item.data(), load_le32(item.data()) ^ node_index);
  item = keccak<64>(item);
  for (std::uint32_t i = 0; i < 256; ++i) {
    const std::uint32_t parent =
        fnv32(node_index ^ i, load_le32(item.data() + 4 * (i % 16))) % static_cast<std::uint32_t>(cache.size());
    for (std::size_t word = 0; word < 16; ++word) {
      const std::uint32_t mixed = fnv32(load_le32(item.data() + 4 * word), load_le32(cache[parent].data() + 4 * word));
      store_le(item.data() + 4 * word, mixed);
    }
  }
  return keccak<64>(item);
}

static constexpr std::uint64_t kMod = 1032193;

static std::uint64_t pow_mod(std::uint64_t base, std::uint64_t exponent) {
  std::uint64_t result = 1;
  while (exponent != 0) {
    if ((exponent & 1U) != 0) result = (result * base) % kMod;
    base = (base * base) % kMod;
    exponent >>= 1U;
  }
  return result;
}

static std::uint64_t remap(std::uint64_t h) {
  std::uint64_t exponent = h % (kMod - 2) + 1;
  for (std::uint64_t divisor = std::gcd(exponent, kMod - 1); divisor != 1; divisor = std::gcd(exponent, kMod - 1))
    exponent /= divisor;
  return pow_mod(11, exponent);
}

static Hash256 octopus_hash(const Hash256& problem, std::uint64_t nonce, const std::vector<Node>& cache,
                            std::uint64_t full_size) {
  std::array<std::uint64_t, 4> v{};
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = load_le64(problem.data() + 8 * i);
  const std::uint64_t a = remap(v[0]);
  const std::uint64_t b = remap(v[1]);
  std::uint64_t c_input = v[2], c = remap(c_input);
  while ((b * b) % kMod == (4 * a * c) % kMod) c = remap(++c_input);
  const std::uint64_t w = remap(v[3]);

  std::array<std::uint32_t, 1024> coefficients{};
  for (std::uint64_t lane = 0; lane < 32; ++lane) {
    reference::SipHashState sip{v[0], v[1], v[2], v[3]};
    sip.absorb((nonce / 32) * 32 + lane, 2, 4);
    for (std::size_t row = 0; row < 32; ++row) {
      sip.round();
      coefficients[row * 32 + lane] = static_cast<std::uint32_t>(sip.value()) % static_cast<std::uint32_t>(kMod);
    }
  }

  const std::uint64_t w2 = (w * w) % kMod;
  std::uint64_t wpow = pow_mod(w, nonce % 32), w2pow = pow_mod(w2, nonce % 32);
  const std::uint64_t full_wpow = pow_mod(w, 32), full_w2pow = pow_mod(w2, 32);

  std::array<std::uint32_t, 32> polynomial{};
  std::uint64_t result = 0;
  for (std::size_t lane = 0; lane < 32; ++lane) {
    const std::uint64_t x = (a * w2pow + b * wpow + c) % kMod;
    std::uint64_t value = 0;
    for (std::size_t i = coefficients.size(); i != 0; --i) value = (value * x + coefficients[i - 1]) % kMod;
    polynomial[lane] = static_cast<std::uint32_t>(value);
    result = fnv64(result, value);
    wpow = (wpow * full_wpow) % kMod;
    w2pow = (w2pow * full_w2pow) % kMod;
  }

  std::array<std::uint8_t, 40> seed_input{};
  for (std::size_t i = 0; i < problem.size(); ++i) seed_input[i] = problem[i];
  store_le(seed_input.data() + problem.size(), result);
  const Node seed = keccak<64>(seed_input);
  std::array<std::uint32_t, 64> mix{};
  for (std::size_t i = 0; i < mix.size(); ++i) mix[i] = load_le32(seed.data() + 4 * (i % 16));
  const std::uint64_t pages = full_size / 256;
  for (std::uint32_t access = 0; access < 32; ++access) {
    const std::uint64_t page = fnv32(load_le32(seed.data()) ^ access ^ polynomial[access], mix[access]) % pages;
    for (std::uint32_t node = 0; node < 4; ++node) {
      const Node item = dataset_item(cache, static_cast<std::uint32_t>(page * 4 + node));
      for (std::size_t word = 0; word < 16; ++word)
        mix[node * 16 + word] = fnv32(mix[node * 16 + word], load_le32(item.data() + 4 * word));
    }
  }

  std::array<std::uint8_t, 32> compressed{};
  for (std::size_t i = 0; i < 8; ++i) {
    std::uint32_t left = mix[4 * i], right = mix[4 * (8 + i)];
    for (std::size_t j = 1; j < 4; ++j) {
      left = fnv32(left, mix[4 * i + j]);
      right = fnv32(right, mix[4 * (8 + i) + j]);
    }
    store_le(compressed.data() + 4 * i, fnv32(left, right));
  }
  const auto final_input = reference::concatenate(seed, compressed);
  return keccak<32>(final_input);
}

// Fixed-width unsigned subtraction wraps modulo 2^256. Retain bits 128..254 of
// the nonce when computing the lower end of the Conflux validity interval.
using U256 = boost::multiprecision::uint256_t;
using reference::from_big_endian;
using reference::to_big_endian_256;

static U256 lower_bound(const U256& nonce) {
  return nonce & (((U256(1) << 127) - 1) << 128);
}

static U256 boundary_from_scalar(std::uint64_t divisor) {
  require(divisor != 0, "zero target divisor");
  require(divisor <= std::numeric_limits<std::uint64_t>::max() / 2, "scalar divisor too large");
  if (divisor == 1) return std::numeric_limits<U256>::max();
  // The dividend itself needs a 257th bit.
  return U256((boost::multiprecision::uint512_t(1) << 256) / divisor);
}

static U256 target_value(const Hash256& hash, const U256& nonce) {
  return U256(from_big_endian(hash)) - lower_bound(nonce);
}

static bool valid_pow(const Hash256& hash, const U256& nonce, const U256& boundary) {
  return target_value(hash, nonce) < boundary;
}

static bool has_quality(const Hash256& hash, const U256& nonce, std::uint64_t quality) {
  const U256 denominator = target_value(hash, nonce) + 1;
  if (!denominator) return quality == 1;
  return boundary_from_scalar(quality + 1) < denominator && denominator <= boundary_from_scalar(quality);
}

int main() try {
  const Bytes empty;
  require(to_hex(keccak<32>(empty)) == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470",
          "Keccak-256 self-test failed");
  require(to_hex(keccak<64>(empty)) ==
              "0eab42de4c3ceb9235fc91acffe746b29c29a8c366b7c60e4e67c466f36a4304"
              "c00fa9caf9d87976ba469bcbe06713b435f091ef2769fb160cdab33d3670680e",
          "Keccak-512 self-test failed");

  std::uint64_t timestamp = 0x668ee92c;
  const Bytes problem_rlp = encode_header(timestamp, false);
  const Hash256 problem = keccak<32>(problem_rlp);
  require(problem_rlp.size() == 316, "unexpected problem-header RLP length");
  require(to_hex(problem) == "8c03f99c72afad07ad0fe89d28c83a6aad5118558d52a2800fcfaec46bd5d97f",
          "problem-header RLP/Keccak mismatch");
  const Bytes full_header = encode_header(timestamp, true);
  require(to_hex(keccak<32>(full_header)) == "029130a0617e10df8e1bcb032b9a9fe2937b117314535e05eb8c93d46b20b143",
          "accepted block-header RLP/Keccak mismatch");

  constexpr std::uint64_t stage = 190;
  require(cache_size(stage) == 29228608, "stage-190 cache size mismatch");
  require(dataset_size(stage) == 7482636032ULL, "stage-190 dataset size mismatch");
  const U256 boundary = boundary_from_scalar(difficulty);
  require(to_hex(to_big_endian_256(boundary)) == "00000000008c527378f8e567fbad0605ee3c235a3b61d3bf7ccf51a8ce43f25b",
          "difficulty boundary mismatch");
  const U256 synthetic_nonce("0xffffffffffffffff000000000000000300000000000000020000000000000001");
  require(lower_bound(synthetic_nonce) == U256("0x7fffffffffffffff000000000000000300000000000000000000000000000000"),
          "nonce lower-bound layout mismatch");

  const std::vector<Node> cache = make_cache(stage);
  const Hash256 accepted = octopus_hash(problem, nonce, cache, dataset_size(stage));
  // Derived here, then locked only after the target and recorded-quality checks below passed.
  require(to_hex(accepted) == "000000000013df09cedb71556c0744d461ab9acb3cce92a4b4ec924be585e704",
          "final pow_hash mismatch");
  require(valid_pow(accepted, nonce, boundary), "accepted nonce misses target");
  require(has_quality(accepted, nonce, 0xce2083c3a2fULL), "accepted nonce quality mismatch");

  const std::uint64_t bad_nonce = nonce + 1;
  const Hash256 nonce_tamper = octopus_hash(problem, bad_nonce, cache, dataset_size(stage));
  require(!valid_pow(nonce_tamper, bad_nonce, boundary), "tampered nonce passed target");
  ++timestamp;
  const Hash256 field_problem = keccak<32>(encode_header(timestamp, false));
  require(field_problem != problem, "tampered field preserved problem hash");
  const Hash256 field_tamper = octopus_hash(field_problem, nonce, cache, dataset_size(stage));
  require(!valid_pow(field_tamper, nonce, boundary), "tampered field passed target");

  std::cout << "octopus_conflux: pow_hash=0x" << to_hex(accepted) << " stage=190 cache_bytes=" << cache_size(stage)
            << " PASS\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "octopus_conflux: FAIL: " << error.what() << '\n';
  return 1;
}
