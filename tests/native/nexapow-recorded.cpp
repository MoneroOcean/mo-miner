// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "hex-fixture.h"
#define MOM_NEXAPOW_HOST_TEST
#include "../../sycl/nexapow/nexapow.cpp"

// Exercise recorded and width-specific host consensus vectors without a SYCL runtime.
int main() {
  uint8_t header[32], expected[32], output[32]{}, target[32];
  from_hex("0a4ac49b2d02e3c8d12c7093255ba7c49624f9c374d9f1c2f8e37c58705e74b0", header);
  from_hex("0000005f0b59e110863566e77d85e1b4fc713754e5c75f8fc3df44133866a669", expected);
  const uint8_t extra[8] = {0x10};
  const uint64_t nonce = 0x1182dc5800000000ULL;
  if (!mom_nexapow::np_hash_one(header, extra, 0xb787915d00000000ULL, output) ||
      !mom_nexapow::np_equal(output, expected, sizeof(output)))
    return 1;

  uint8_t input[48]{};
  std::memcpy(input, header, sizeof header);
  std::memcpy(input + 32, extra, sizeof extra);
  for (unsigned i = 0; i < 8; ++i) input[40 + i] = static_cast<uint8_t>(nonce >> (8u * (7u - i)));
  std::memset(target, 0xff, sizeof target);
  const auto run = [&](const auto& bytes, uint64_t initial, uint64_t wanted, const char* digest = nullptr) {
    uint8_t hash[32]{};
    if (nexapow(0, 0, bytes, sizeof bytes, hash, nullptr, &initial, target, nullptr, 1, true, false, "") != 1 ||
        initial != wanted)
      return false;
    if (!digest) return true;
    from_hex(digest, expected);
    return mom_nexapow::np_equal(hash, expected, sizeof hash);
  };
  if (!run(input, 0, nonce)) return 1;
  uint8_t short_input[40]{};
  if (!run(short_input, 0, 0, "b034dd02a3ba15d16b1f0325e44de3e374489182b2305ca13740772184c3bcd9")) return 1;

  uint8_t prefixed_input[44]{};
  const uint8_t prefix[4] = {0x10, 0x20, 0x30, 0x40};
  std::memcpy(prefixed_input, mom_nexapow::kRecordedHeader, sizeof(mom_nexapow::kRecordedHeader));
  std::memcpy(prefixed_input + 32, prefix, sizeof(prefix));
  uint64_t prefixed_nonce = 0x0102030405060708ULL;
  uint8_t prefixed_serialized[49]{};
  mom_nexapow::np_nonce_bytes(mom_nexapow::kRecordedHeader, prefix, prefixed_nonce, prefixed_serialized,
                              sizeof(prefix));
  bool serialized_ok = prefixed_serialized[32] == 0x0c;
  for (unsigned i = 0; i < 32; ++i)
    serialized_ok = serialized_ok && prefixed_serialized[i] == mom_nexapow::kRecordedHeader[31u - i];
  for (unsigned i = 0; i < sizeof(prefix); ++i)
    serialized_ok = serialized_ok && prefixed_serialized[33u + i] == prefix[i];
  for (unsigned i = 0; i < 8; ++i)
    serialized_ok =
        serialized_ok && prefixed_serialized[37u + i] == static_cast<uint8_t>(prefixed_nonce >> (8u * (7u - i)));
  if (!serialized_ok || !run(prefixed_input, prefixed_nonce, 0x0102030405060708ULL,
                             "a9bd7ffdfcc1819ea1e4068745b43ee233a2cfe04f42e336e3d93c24f3af9dee"))
    return 1;

  // A mining batch with two target hits reports both, each with its own hash.
  uint64_t batch_nonces[GPU_MAX_HITS] = {500};
  uint8_t batch_output[GPU_MAX_HITS * 32]{}, second_hash[32];
  if (nexapow(0, 0, short_input, sizeof(short_input), batch_output, nullptr, batch_nonces, target, nullptr, 2, false,
              false, "") != 2 ||
      batch_nonces[0] != 500 || batch_nonces[1] != 501 ||
      !mom_nexapow::np_hash_one(short_input, short_input + 32, 501, second_hash, 0) ||
      !mom_nexapow::np_equal(batch_output + 32, second_hash, sizeof(second_hash)))
    return 2;

  try {
    nexapow(0, 0, short_input, sizeof(short_input), batch_output, nullptr, batch_nonces, nullptr, nullptr, 1, false,
            false, "");
    return 5;
  } catch (const std::string& error) {
    if (error != "nexapow received null work pointers") return 6;
  }

  // Staged GPU candidates that fail host re-verification or leave the batch are dropped rather
  // than stopping the job; verified ones are kept.
  const uint64_t candidates[2] = {9999, 501};
  uint8_t impossible_target[32]{};
  uint64_t verified_nonces[GPU_MAX_HITS]{};
  uint8_t verified_output[GPU_MAX_HITS * 32]{};
  if (mom_nexapow::verify_candidates(short_input, 0, 500, 2, impossible_target, candidates, 2, verified_output,
                                     verified_nonces) != 0)
    return 3;
  if (mom_nexapow::verify_candidates(short_input, 0, 500, 2, target, candidates, 2, verified_output, verified_nonces) !=
          1 ||
      verified_nonces[0] != 501 || !mom_nexapow::np_equal(verified_output, second_hash, sizeof(second_hash)))
    return 4;
}
