// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

// Host and proof helpers shared by the Equihash-family adapters (ZHash, ZelHash, Equihash 192,7 and
// BeamHash III): leaf canonicalisation and distinctness, the host SHA-256 used by share targets, and
// the count-prefixed solution buffer handed to the native worker.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <type_traits>
#include <vector>

#include "../native/consts.h"
#include "../native/job-boundary.h"
#include "sha256.h"

namespace mom_equihash::pow {

// BeamHash3 and ZelHash publish their Wagner arenas only after the layout-specific
// allocations and any first-touch checks succeed. Count arena bytes separately
// from small recovery buffers, as in the per-solver diagnostics.
template <typename State, typename Build, typename Report>
void build_wagner_arenas(State& state, bool log, Build build, Report report) {
  state.free_all_arenas();
  try {
    std::size_t bytes = 0;
    build([&](auto& dst, std::size_t count, const char* failure) {
      using T = std::remove_pointer_t<decltype(dst.get())>;
      dst = state.template alloc<T>(count, failure);
      bytes += count * sizeof(T);
    });
    state.arenas_built = true;
    if (log) {
      report(static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
      std::fflush(stderr);
    }
  } catch (...) {
    state.free_all_arenas();
    throw;
  }
}

// Destroy the owners in the specified order, including on partial construction.
template <typename... Owners> void reset_arenas(Owners&... owners) noexcept {
  (owners.reset(), ...);
}

// The Equihash-family entry contract: one header of the solver's size per call (intensity 1), an
// output buffer, and a share target whenever the call mines.
inline void require_entry(const char* const algorithm, const std::uint8_t* const input, const unsigned input_size,
                          const std::size_t header_length, const std::uint8_t* const out,
                          const std::uint8_t* const target, const unsigned intensity, const bool is_test,
                          const bool is_benchmark) {
  if (!input || !out || (!is_test && !is_benchmark && !target) || input_size != header_length || intensity != 1)
    throw std::string(algorithm) + " requires input, output, a mining target, a " + std::to_string(header_length) +
        "-byte header, and intensity 1";
}

// Return a generation test's raw rows. The core dumps the whole SMALL_BLOB_SOL_LEN area as hex, so
// clear it first: a shorter dump must not expose stale bytes of the uninitialized output buffer.
inline void emit_test_rows(std::uint8_t* const out, const void* const rows, const std::size_t bytes) {
  std::memset(out, 0, SMALL_BLOB_SOL_LEN);
  std::memcpy(out, rows, std::min<std::size_t>(bytes, SMALL_BLOB_SOL_LEN));
}

// Reorder recovered leaves into the canonical IndicesBefore form: at every tree level the sibling
// subtree with the smaller first leaf comes first. Leaves must be distinct; host and device safe.
template <unsigned K> inline void canonicalize_leaves(std::uint32_t* const leaves) {
  for (unsigned level = 0; level < K; ++level) {
    const unsigned half = 1u << level;
    for (unsigned begin = 0; begin < (1u << K); begin += 2 * half) {
      if (leaves[begin] < leaves[begin + half]) continue;
      for (unsigned i = 0; i < half; ++i) {
        const std::uint32_t swap = leaves[begin + i];
        leaves[begin + i] = leaves[begin + half + i];
        leaves[begin + half + i] = swap;
      }
    }
  }
}

// Equihash proofs require every leaf index to be unique; host and device safe.
inline bool leaves_distinct(const std::uint32_t* const leaves, const unsigned count) {
  for (unsigned i = 0; i < count; ++i)
    for (unsigned j = i + 1; j < count; ++j)
      if (leaves[i] == leaves[j]) return false;
  return true;
}

// Recovery order can vary. Deduplicate the encoded bytes before counting or filtering by target.
template <std::size_t Bytes, typename Candidate, typename Encode>
inline auto collect_proofs(const std::vector<Candidate>& candidates, Encode encode) {
  std::vector<std::array<std::uint8_t, Bytes>> proofs;
  for (const auto& candidate : candidates) {
    if (!leaves_distinct(candidate.leaves, std::size(candidate.leaves))) continue;
    encode(candidate.leaves, proofs.emplace_back().data());
  }
  std::sort(proofs.begin(), proofs.end());
  proofs.erase(std::unique(proofs.begin(), proofs.end()), proofs.end());
  return proofs;
}

// Sort encoded solution records and drop duplicates in place.
template <typename Solution> inline void deduplicate_solutions(std::vector<Solution>& solutions) {
  std::sort(solutions.begin(), solutions.end(),
            [](const Solution& left, const Solution& right) { return left.encoded < right.encoded; });
  solutions.erase(std::unique(solutions.begin(), solutions.end(),
                              [](const Solution& left, const Solution& right) { return left.encoded == right.encoded; }),
                  solutions.end());
}

// Hash a bounded host proof preimage; this is target verification, not the Equihash device kernel.
inline void sha256(const std::uint8_t* message, const std::size_t length, std::uint8_t output[32]) {
  mom_sha256::hash(message, length, output);
}

// Hash header plus CompactSize-prefixed proof, then compare the reversed SHA256d digest to target.
// Callers supply canonical proofs shorter than 65536 bytes and a 32-byte big-endian target.
inline bool meets_target(const std::uint8_t* header, const std::size_t header_length, const std::uint8_t* solution,
                         const std::size_t solution_length, const std::uint8_t* target) {
  if (solution_length > UINT16_MAX) return false;
  std::uint8_t prefix[3];
  const unsigned prefix_size =
      mom::job_boundary::write_compact_size16(static_cast<std::uint16_t>(solution_length), prefix);
  std::uint8_t first[32], hash[32];
  mom_sha256::Sha256 sha;
  sha.update(header, header_length);
  sha.update(prefix, prefix_size);
  sha.update(solution, solution_length);
  sha.finish(first);
  sha256(first, sizeof(first), hash);
  for (unsigned i = 0; i < 32; ++i)
    if (hash[31 - i] != target[i]) return hash[31 - i] < target[i];
  return true;
}

// All solvers use [count:u8][count * proof bytes]. A null byte pointer skips a proof.
template <typename Solutions, typename Encode>
inline unsigned pack_solutions(const Solutions& solutions, std::size_t proof_length, std::size_t buffer_length,
                               bool first_only, std::uint8_t* out, Encode encode) {
  if (!buffer_length) return 0;
  const std::size_t capacity =
      proof_length ? std::min<std::size_t>(first_only ? 1 : 255, (buffer_length - 1) / proof_length) : 0;
  unsigned count = 0;
  for (const auto& solution : solutions) {
    if (count == capacity) break;
    if (const auto* encoded = encode(solution)) {
      std::memcpy(out + 1 + count * proof_length, encoded, proof_length);
      ++count;
    }
  }
  out[0] = static_cast<std::uint8_t>(count);
  return count;
}

// Diagnostics use the bytes accepted by the worker, including the buffer capacity limit.
inline void log_solutions(const std::uint8_t* packed, std::size_t proof_length) {
  const auto* byte = packed + 1;
  for (unsigned proof = 0; proof < packed[0]; ++proof) {
    std::fputs("  ", stderr);
    for (std::size_t i = 0; i < proof_length; ++i) std::fprintf(stderr, "%02x", static_cast<unsigned>(*byte++));
    std::fputc('\n', stderr);
  }
  std::fflush(stderr);
}

// A non-null target keeps only qualifying canonical proofs. Tests request the first proof.
template <typename Solutions>
inline unsigned write_solutions(const Solutions& solutions, const std::size_t proof_length,
                                const std::size_t buffer_length, const bool first_only,
                                const std::uint8_t* const header, const std::size_t header_length,
                                const std::uint8_t* const target, std::uint8_t* const out) {
  return pack_solutions(solutions, proof_length, buffer_length, first_only, out,
                        [&](const auto& solution) -> const std::uint8_t* {
    const auto* proof = solution.encoded.data();
    return !target || meets_target(header, header_length, proof, proof_length, target) ? proof : nullptr;
  });
}

// Emit one header's proofs to the worker. A test sorts them, so its first proof is stable, and clears
// the whole dump area; only mining filters by the share target.
template <typename Solutions>
inline unsigned emit_solutions(Solutions& solutions, const std::size_t proof_length, const bool is_test,
                               const bool is_benchmark, const std::uint8_t* const header,
                               const std::size_t header_length, const std::uint8_t* const target,
                               std::uint8_t* const out) {
  if (is_test) {
    std::sort(solutions.begin(), solutions.end(),
              [](const auto& left, const auto& right) { return left.encoded < right.encoded; });
    std::memset(out, 0, SMALL_BLOB_SOL_LEN);
  }
  return write_solutions(solutions, proof_length, EQUIHASH_SOL_BUFFER_LEN, is_test, header, header_length,
                         is_test || is_benchmark ? nullptr : target, out);
}

} // namespace mom_equihash::pow
