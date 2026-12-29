// 52-byte NoisyGEMM config block hashed with the 76-byte header into the per-job key: bytes 0..3 =
// k LE, 4..5 = rank LE, then the six-byte row and column opening-pattern descriptors at [8]/[14].
static void config_bytes_pattern(uint8_t cfg[52], int k, int rank, const std::array<uint8_t, 6>& rows,
                                 const std::array<uint8_t, 6>& cols) {
  memset(cfg, 0, 52);
  for (unsigned i = 0; i < 4; ++i) cfg[i] = static_cast<uint8_t>(uint32_t(k) >> (8 * i));
  for (unsigned i = 0; i < 2; ++i) cfg[i + 4] = static_cast<uint8_t>(uint32_t(rank) >> (8 * i));
  std::copy(rows.begin(), rows.end(), cfg + 8);
  std::copy(cols.begin(), cols.end(), cfg + 14);
}
// The row and column opening patterns bind the job key, so each geometry has its own commitments.
static void config_bytes(uint8_t cfg[52], int k, int rank, const ProofAxis& rows = kSquareAxis,
                         const ProofAxis& cols = kSquareAxis) {
  config_bytes_pattern(cfg, k, rank, rows.bytes(), cols.bytes());
}

// Per-job key = unkeyed BLAKE3 of the 76-byte header concatenated with the 52-byte config block.
static void derive_key(const uint8_t* header76, int k, int rank, uint8_t key32[32], const ProofAxis& rows = kSquareAxis,
                       const ProofAxis& cols = kSquareAxis) {
  uint8_t block[128];
  std::memcpy(block, header76, 76);
  config_bytes(block + 76, k, rank, rows, cols);
  pearlhash_b3::b3(block, sizeof(block), nullptr, key32);
}

// ---- PlainProof construction on the host (the pool submission for a winning tile) ---- On a winning tile the server
// builds the pool submission itself: it regenerates the A / Bt byte streams from the counter-RNG, builds the
// keyed-BLAKE3 Merkle trees, opens the selected rows (A) and columns (Bt), bincode-serializes and base64-encodes.
// Mirrors pearl-blake3 merkle.rs and is byte-identical to the pool's raw-root proof format. Certificate V3 changes only
// the noise-seed commitment chain, not these serialized roots. Runs once per found share. CHUNK=1024; leaves use
// non-root chunk_cv, while the root combines the retained top layer with ROOT set. Odd carries preserve the canonical
// left-power-of-two tree.
using CV = pearlhash_merkle::Hash32;
using pearlhash_merkle::Layers;

// Regenerate leaf `leaf` (1024 bytes, zero-padded) of A ('A') or Bt ('B') from the seed RNG.
static size_t gen_leaf(char which, uint32_t seed, size_t leaf, int m, int n, int k, uint8_t out[1024],
                       bool positive_inputs = false, bool seed_prefix_inputs = false) {
  const size_t total = checked_elements(which == 'A' ? m : n, k, "PlainProof matrix");
  const size_t num_leaves = checked_chunk_count(total, "PlainProof matrix");
  if (leaf >= num_leaves) throw std::string("Invalid PearlHash PlainProof leaf");
  const size_t offset = leaf * 1024;
  const size_t len = std::min(size_t{1024}, total - offset);
  const uint32_t tot = static_cast<uint32_t>(checked_elements(m, k, "M*K PlainProof"));
  // B cannot alias A's seed prefix before uint32 indexing wraps. Fill the
  // constant region directly; other modes and wrapped streams retain the scalar path.
  if (positive_inputs && seed_prefix_inputs && n > 0 && tot >= 32 &&
      (uint64_t(m) + uint64_t(n)) * uint64_t(k) <= (uint64_t{1} << 32)) {
    std::memset(out, 64, len);
    if (which == 'A' && offset < 32)
      for (size_t t = 0; t < std::min(len, size_t{32} - offset); ++t)
        out[t] = static_cast<uint8_t>(63u + ((seed >> (offset + t)) & 1u));
  } else {
    for (size_t t = 0; t < len; ++t) {
      const size_t byte = offset + t;
      const uint32_t index = which == 'A' ? static_cast<uint32_t>(byte)
                                          : tot + static_cast<uint32_t>((byte % k) * size_t(n) + byte / k);
      out[t] = static_cast<uint8_t>(gv(seed, index, positive_inputs, seed_prefix_inputs));
    }
  }
  std::memset(out + len, 0, 1024 - len);
  return len;
}

// Build non-root Merkle layers, carrying an unmatched node unchanged for proof openings.
// `leaves`, when present, contains the exact raw non-root CVs for this seed/key; parent layers
// and the root remain rebuilt here so cached and regenerated proof paths share serialization.
static Layers build_layers(char which, uint32_t seed, int numLeaves, int m, int n, int k, const uint8_t* key,
                           const std::vector<CV>* leaves = nullptr, bool positive_inputs = false,
                           bool seed_prefix_inputs = false) {
  if (leaves) {
    if (leaves->size() != static_cast<size_t>(numLeaves))
      throw std::string("Invalid PearlHash PlainProof cached leaf count");
    return pearlhash_merkle::build_parent_layers(*leaves, key);
  }
  std::vector<CV> generated(numLeaves);
  uint8_t chunk[1024];
  for (int i = 0; i < numLeaves; ++i) {
    const size_t len = gen_leaf(which, seed, i, m, n, k, chunk, positive_inputs, seed_prefix_inputs);
    pearlhash_b3::chunk_cv(chunk, static_cast<uint32_t>(len), i, key, generated[i].data());
  }
  return pearlhash_merkle::build_parent_layers(std::move(generated), key);
}

// Append a MatrixMerkleProof for the selected rows of matrix `which` (cols wide).
static void ser_matrix_proof(std::vector<uint8_t>& out, char which, uint32_t seed, int m, int n, int k,
                             const uint8_t* key, int cols, const std::vector<int>& rows,
                             const std::vector<CV>* cached_leaves = nullptr, bool positive_inputs = false,
                             const Layers* cached_layers = nullptr, bool seed_prefix_inputs = false,
                             unsigned skip = 0) {
  const size_t total_bytes = checked_elements(which == 'A' ? m : n, k, "PlainProof matrix");
  const size_t num_leaves_size = checked_chunk_count(total_bytes, "PlainProof matrix");
  const int numLeaves = static_cast<int>(num_leaves_size);
  Layers regenerated;
  if (!cached_layers)
    regenerated =
        build_layers(which, seed, numLeaves, m, n, k, key, cached_leaves, positive_inputs, seed_prefix_inputs);
  const auto& layers = cached_layers ? *cached_layers : regenerated;
  // Cache ownership binds key/seed separately. Validate its complete shape
  // here so an incomplete or stale-sized tree cannot cause a sibling overread.
  if (skip && (!cached_layers || skip >= 31 || (num_leaves_size >> skip) < 2 ||
               (num_leaves_size >> skip << skip) != num_leaves_size))
    throw std::string("Invalid PearlHash cached subtree depth");
  size_t expected = num_leaves_size >> skip, level_count = 0;
  do {
    if (level_count >= layers.size() || layers[level_count++].size() != expected)
      throw std::string("Invalid PearlHash PlainProof cached tree");
    if (expected <= 2) break;
    expected = expected / 2 + expected % 2;
  } while (true);
  if (level_count != layers.size()) throw std::string("Invalid PearlHash PlainProof cached tree depth");
  const CV root = pearlhash_merkle::root(layers, key);
  std::set<int> leafset;
  for (int row : rows) {
    const size_t first = size_t(row) * cols / 1024, last = ((size_t(row) + 1) * cols - 1) / 1024;
    if (last >= num_leaves_size || last > static_cast<size_t>(std::numeric_limits<int>::max()))
      throw std::string("Invalid PearlHash PlainProof row leaf range");
    for (size_t i = first; i <= last; i++) leafset.insert(static_cast<int>(i));
  }
  std::vector<int> leaves(leafset.begin(), leafset.end());
  // siblings: walk up, emit each node whose sibling is not itself in the active set
  std::set<int> cur;
  for (int leaf : leaves) cur.insert(leaf >> skip);
  // Skipping levels is safe only if every opened subtree is complete.
  if (cur.size() != (leaves.size() >> skip) || (cur.size() << skip) != leaves.size())
    throw std::string("Incomplete PearlHash opening subtree");
  std::vector<CV> sib;
  for (const auto& nodes : layers) {
    if (nodes.size() <= 1 || cur.empty()) break;
    std::set<int> parents;
    for (int i : cur) {
      const int sibling = i ^ 1;
      if (size_t(sibling) < nodes.size() && !cur.count(sibling)) sib.push_back(nodes[sibling]);
      parents.insert(i >> 1);
    }
    cur.swap(parents);
  }
  pearlhash_merkle::append_matrix_proof(
      out, leaves.size(), [&](const size_t i) { return leaves[i]; }, num_leaves_size, root.data(), sib, rows.size(),
      [&](const size_t i) { return rows[i]; },
      [&](const size_t li, uint8_t chunk[1024]) {
        gen_leaf(which, seed, li, m, n, k, chunk, positive_inputs, seed_prefix_inputs);
      });
}

// Encode the serialized PlainProof with standard base64 padding for pool submission.
static std::string base64(const std::vector<uint8_t>& d) {
  static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string o;
  const size_t groups = d.size() / 3 + (d.size() % 3 != 0);
  if (groups > o.max_size() / 4) throw std::string("PearlHash PlainProof base64 is too large");
  o.reserve(groups * 4);
  for (size_t i = 0; i < d.size(); i += 3) {
    uint32_t x = d[i] << 16 | (i + 1 < d.size() ? d[i + 1] << 8 : 0) | (i + 2 < d.size() ? d[i + 2] : 0);
    o += T[(x >> 18) & 63];
    o += T[(x >> 12) & 63];
    o += (i + 1 < d.size()) ? T[(x >> 6) & 63] : '=';
    o += (i + 2 < d.size()) ? T[x & 63] : '=';
  }
  return o;
}

// Full PlainProof (base64) for explicit selected rows/columns; every opening geometry
// delegates here so the Merkle serialization remains one implementation.
static std::string build_plain_proof_lists(uint32_t seed, int m, int n, int k, int rank, const uint8_t* key,
                                           const std::vector<int>& aRows, const std::vector<int>& btRows,
                                           uint32_t* adjustment_factor, const std::vector<CV>* cached_a = nullptr,
                                           const std::vector<CV>* cached_b = nullptr, bool positive_inputs = false,
                                           const uint32_t* b_seed = nullptr, const Layers* a_layers = nullptr,
                                           const Layers* b_layers = nullptr, bool seed_prefix_inputs = false,
                                           unsigned skip = 0) {
  auto valid_rows = [](const std::vector<int>& rows, int dimension) {
    return !rows.empty() && std::is_sorted(rows.begin(), rows.end()) &&
           std::adjacent_find(rows.begin(), rows.end()) == rows.end() && rows.front() >= 0 && rows.back() < dimension;
  };
  if (!valid_rows(aRows, m) || !valid_rows(btRows, n)) return {};
  if (!pearlhash_adjustment_factor(aRows.size(), btRows.size(), k, rank, adjustment_factor)) return {};
  std::vector<uint8_t> buf;
  for (int dimension : {m, n, k, rank}) pearlhash_merkle::append_le(buf, static_cast<uint64_t>(dimension));
  ser_matrix_proof(buf, 'A', seed, m, n, k, key, k, aRows, cached_a, positive_inputs, a_layers, seed_prefix_inputs, skip);
  ser_matrix_proof(buf, 'B', b_seed ? *b_seed : seed, m, n, k, key, k, btRows, cached_b, positive_inputs, b_layers,
                   seed_prefix_inputs, skip);
  buf.push_back(0x00); // moe: Option::None
  return base64(buf);
}

// Full PlainProof for one winning origin of the attempt's opening geometry.
static std::string build_plain_proof(uint32_t seed, int m, int n, int k, int rank, const uint8_t* key, int row, int col,
                                     uint32_t* adjustment_factor, const std::vector<CV>* cached_a = nullptr,
                                     const std::vector<CV>* cached_b = nullptr, const ProofAxis& rows = kSquareAxis,
                                     const ProofAxis& cols = kSquareAxis, bool positive_inputs = false,
                                     const uint32_t* b_seed = nullptr) {
  std::vector<int> aRows, btRows;
  if (!proof_lists(rows, cols, row, col, m, n, aRows, btRows)) return {};
  return build_plain_proof_lists(seed, m, n, k, rank, key, aRows, btRows, adjustment_factor, cached_a, cached_b,
                                 positive_inputs, b_seed);
}
