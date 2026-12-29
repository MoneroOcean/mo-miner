// Recorded-vector verification and staged-backend policy for the host dispatcher.
static void test_recorded_vector(State& state, const uint8_t* input, uint8_t* output, uint64_t* nonce) {
  uint8_t serialized[49], mining_hash[32], final_hash[32];
  np_nonce_bytes(input, input + 32, kRecordedMinerNonce, serialized);
  nexapow_test_sha256d_49(state.queue, serialized, mining_hash);
  if (!np_equal(mining_hash, kRecordedMiningHash, sizeof(mining_hash)) ||
      !np_hash_one(input, input + 32, kRecordedMinerNonce, final_hash) ||
      !np_equal(final_hash, kRecordedHash, sizeof(final_hash)))
    throw std::string("NexaPoW recorded Echelon vector mismatch");
  *nonce = kRecordedMinerNonce;
  std::memcpy(output, final_hash, sizeof(final_hash));
}
