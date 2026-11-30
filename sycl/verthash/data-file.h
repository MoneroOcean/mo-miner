// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
// Verthash data generation follows the GPLv2+ reference implementation from
// github.com/CryptoGraphics/VerthashMiner, rewritten to use bounded C++ storage and checked I/O.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "../sha256.h"

namespace mom_verthash::data_file {

using Node = std::array<std::uint8_t, 32>;

inline constexpr std::uint64_t expected_bytes = 1283457024;
inline constexpr unsigned expected_index = 17;
inline constexpr std::array<std::uint8_t, 32> expected_sha256 = {
    0xa5, 0x55, 0x31, 0xe8, 0x43, 0xcd, 0x56, 0xb0, 0x10, 0x11, 0x4a, 0xaf, 0x63, 0x25, 0xb0, 0xd5,
    0x29, 0xec, 0xf8, 0x8f, 0x8a, 0xd4, 0x76, 0x39, 0xb6, 0xed, 0xed, 0xaf, 0xd7, 0x21, 0xaa, 0x48};

// Verthash also builds as a standalone C++17 dataset generator. All offsets are in [1, 63].
inline std::uint64_t rotateKeccakLane(std::uint64_t value, unsigned shift) {
  return (value << shift) | (value >> (64 - shift));
}

#include "../keccak-f1600.inc"

// Hash the short graph-node messages; callers must fit within the 136-byte SHA3 rate.
inline Node sha3_256(const std::uint8_t* input, const std::size_t size) {
  if (size >= 136)
    throw std::runtime_error("Verthash generator SHA3 input is too large");
  std::array<std::uint8_t, 200> bytes{};
  std::memcpy(bytes.data(), input, size);
  bytes[size] = 0x06;
  bytes[135] |= 0x80;
  std::uint64_t state[25]{};
  for (unsigned word = 0; word < 25; ++word)
    for (unsigned byte = 0; byte < 8; ++byte)
      state[word] |= static_cast<std::uint64_t>(bytes[word * 8 + byte]) << (byte * 8);
  keccakF1600(state);
  Node result{};
  for (unsigned byte = 0; byte < result.size(); ++byte)
    result[byte] = static_cast<std::uint8_t>(state[byte / 8] >> ((byte % 8) * 8));
  return result;
}

// Hash in-memory dataset bytes for validation before device upload.
inline Node sha256(const std::uint8_t* input, const std::size_t size) {
  Node digest{};
  mom_sha256::hash(input, size, digest.data());
  return digest;
}

// Stream dataset validation without materializing the entire file in host memory.
inline Node sha256_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("Cannot read Verthash data file: " + path.string());
  mom_sha256::Sha256 hash;
  std::array<std::uint8_t, 1024 * 1024> buffer{};
  while (input) {
    input.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
    const std::streamsize count = input.gcount();
    if (count > 0)
      hash.update(buffer.data(), static_cast<std::size_t>(count));
  }
  if (!input.eof())
    throw std::runtime_error("Cannot verify Verthash data file: " + path.string());
  Node digest{};
  hash.finish(digest.data());
  return digest;
}

// Bound supported graph dimensions before calculating node count.
inline constexpr std::uint64_t graph_nodes(const unsigned index) {
  return index >= 1 && index <= expected_index
             ? (std::uint64_t{1} << index) * (index + 1) * index
             : 0;
}

static_assert(graph_nodes(expected_index) * Node{}.size() == expected_bytes);

// Encode the signed node identifier as a zero-padded zigzag varint consensus field.
inline Node varint(const std::int64_t value) {
  Node result{};
  std::uint64_t encoded = static_cast<std::uint64_t>(value) << 1;
  if (value < 0)
    encoded = ~encoded;
  unsigned index = 0;
  while (encoded >= 0x80) {
    result[index++] = static_cast<std::uint8_t>(encoded) | 0x80;
    encoded >>= 7;
  }
  result[index] = static_cast<std::uint8_t>(encoded);
  return result;
}

class Graph {
public:
  // Create the private graph file and reserve a high identifier bit for storage addressing.
  Graph(const std::filesystem::path& path, const unsigned index, const Node& public_key)
      : file_(path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc),
        index_(index), public_key_(public_key) {
    if (!file_)
      throw std::runtime_error("Cannot create Verthash data file: " + path.string());
    if (graph_nodes(index_) == 0)
      throw std::runtime_error("Unsupported Verthash data index");
    std::uint64_t power = 1;
    while (power <= graph_nodes(index_))
      power <<= 1;
    power_ = power;
  }

  // Generate nested graph stages iteratively in reference node order.
  void generate() {
    std::uint64_t count = power_;
    const std::uint64_t width = std::uint64_t{1} << index_;
    for (std::uint64_t i = 0; i < width; ++i) {
      write_node(count, make_node(count));
      ++count;
    }
    if (index_ == 1) {
      butterfly(1, count);
      file_.flush();
      if (!file_)
        throw std::runtime_error("Failed writing Verthash data file");
      return;
    }

    std::vector<unsigned> indices(5, index_);
    std::vector<unsigned> graphs = {4, 3, 2, 1, 0};
    while (!indices.empty() && !graphs.empty()) {
      const unsigned index = indices.back();
      const unsigned graph = graphs.back();
      indices.pop_back();
      graphs.pop_back();
      const std::uint64_t inner_width = std::uint64_t{1} << index;
      const std::uint64_t half = inner_width / 2;

      if (graph == 0) {
        const std::uint64_t sources = count - inner_width;
        for (std::uint64_t i = 0; i < half; ++i) {
          const Node left = read_node(sources + i);
          const Node right = read_node(sources + i + half);
          write_node(count, make_node(count, &left, &right));
          ++count;
        }
      } else if (graph < 4) {
        const std::uint64_t first = count;
        for (std::uint64_t i = 0; i < half; ++i) {
          const Node parent = read_node(first - half + i);
          write_node(count, make_node(first + i, &parent));
          ++count;
        }
      } else {
        const std::uint64_t sinks = count;
        const std::uint64_t sources = sinks + inner_width - graph_nodes(index);
        for (std::uint64_t i = 0; i < half; ++i) {
          const Node parent = read_node(sinks - half + i);
          const Node left = read_node(sources + i);
          const Node right = read_node(sources + i + half);
          write_node(sinks + i, make_node(sinks + i, &parent, &left));
          write_node(sinks + i + half, make_node(sinks + i + half, &parent, &right));
          count += 2;
        }
      }

      if (graph == 0 || graph == 3 || ((graph == 1 || graph == 2) && index == 2)) {
        butterfly(index - 1, count);
      } else if (graph == 1 || graph == 2) {
        indices.insert(indices.end(), 5, index - 1);
        graphs.insert(graphs.end(), {4, 3, 2, 1, 0});
      }
    }
    file_.flush();
    if (!file_)
      throw std::runtime_error("Failed writing Verthash data file");
  }

private:
  // Remove the reserved identifier bit to obtain the zero-based file node index.
  std::uint64_t stored_id(const std::uint64_t id) const {
    return id & ~power_;
  }

  // Seek/read one graph node; switching read/write direction requires clearing stream state.
  Node read_node(const std::uint64_t id) {
    Node result{};
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(stored_id(id) * result.size()));
    file_.read(reinterpret_cast<char*>(result.data()), result.size());
    if (!file_)
      throw std::runtime_error("Failed reading temporary Verthash graph");
    return result;
  }

  // Seek/write one graph node and surface short writes before generation proceeds.
  void write_node(const std::uint64_t id, const Node& value) {
    file_.clear();
    file_.seekp(static_cast<std::streamoff>(stored_id(id) * value.size()));
    file_.write(reinterpret_cast<const char*>(value.data()), value.size());
    if (!file_)
      throw std::runtime_error("Failed writing temporary Verthash graph");
  }

  // Hash the public key, padded identifier, and ordered parent nodes into one graph node.
  Node make_node(const std::uint64_t id, const Node* first = nullptr,
                 const Node* second = nullptr) const {
    std::array<std::uint8_t, 128> input{};
    std::size_t size = 0;
    auto append = [&](const Node& value) {
      std::memcpy(input.data() + size, value.data(), value.size());
      size += value.size();
    };
    append(public_key_);
    append(varint(static_cast<std::int64_t>(id)));
    if (first)
      append(*first);
    if (second)
      append(*second);
    return sha3_256(input.data(), size);
  }

  // Append butterfly levels in reference parent order, including the index-zero base case.
  void butterfly(unsigned index, std::uint64_t& count) {
    if (index == 0)
      index = 1;
    const std::uint64_t width = std::uint64_t{1} << index;
    const std::uint64_t begin = count - width;
    for (unsigned level = 1; level < 2 * index; ++level) {
      const unsigned shift = level > index ? level - index : index - level;
      for (std::uint64_t i = 0; i < width; ++i) {
        const std::uint64_t previous = ((i >> shift) & 1) == 0
                                           ? i + (std::uint64_t{1} << shift)
                                           : i - (std::uint64_t{1} << shift);
        const Node first = read_node(begin + (level - 1) * width + previous);
        const Node second = read_node(count - width);
        write_node(count, make_node(count, &first, &second));
        ++count;
      }
    }
  }

  std::fstream file_;
  unsigned index_;
  std::uint64_t power_ = 0;
  Node public_key_;
};

// Require a regular file with the official byte count before expensive digest validation.
inline bool has_expected_size(const std::filesystem::path& path) {
  std::error_code error;
  return std::filesystem::is_regular_file(path, error) && !error &&
         std::filesystem::file_size(path, error) == expected_bytes && !error;
}

// Verify both official dimensions and the canonical SHA256 digest.
inline bool has_expected_hash(const std::filesystem::path& path) {
  return has_expected_size(path) && sha256_file(path) == expected_sha256;
}

// Choose a currently absent sibling name; this probe is not an exclusive file reservation.
inline std::filesystem::path temporary_path(const std::filesystem::path& path) {
  static std::atomic<std::uint64_t> sequence{0};
  std::random_device random;
  for (unsigned attempt = 0; attempt < 32; ++attempt) {
    const std::uint64_t entropy =
        (static_cast<std::uint64_t>(random()) << 32) ^ random() ^
        static_cast<std::uint64_t>(std::chrono::high_resolution_clock::now()
                                       .time_since_epoch().count()) ^
        sequence.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path temporary = path;
    temporary += ".tmp." + std::to_string(entropy);
    std::error_code error;
    const bool exists = std::filesystem::exists(temporary, error);
    if (error)
      throw std::runtime_error("Cannot inspect Verthash temporary path: " + error.message());
    if (!exists)
      return temporary;
  }
  throw std::runtime_error("Cannot allocate a unique Verthash temporary path");
}

// Generate and verify a private sibling, retaining any pre-existing invalid target for diagnosis.
inline void generate(const std::filesystem::path& path, const unsigned index = expected_index) {
  if (graph_nodes(index) == 0)
    throw std::runtime_error("Unsupported Verthash data index");
  const std::filesystem::path parent = path.parent_path();
  if (!parent.empty()) {
    std::error_code error;
    std::filesystem::create_directories(parent, error);
    if (error)
      throw std::runtime_error("Cannot create Verthash data directory: " + error.message());
  }
  const auto complete = [&] {
    if (index == expected_index)
      return has_expected_hash(path);
    std::error_code error;
    return std::filesystem::is_regular_file(path, error) && !error &&
           std::filesystem::file_size(path, error) == graph_nodes(index) * Node{}.size() && !error;
  };
  if (complete())
    return;
  std::error_code target_error;
  const bool target_exists = std::filesystem::exists(path, target_error);
  if (target_error)
    throw std::runtime_error("Cannot access Verthash data file: " + target_error.message());
  if (target_exists && complete())
    return;
  if (target_exists)
    throw std::runtime_error("Invalid Verthash data file; remove it to regenerate: " +
                             path.string());

  // Concurrent first runs may duplicate work, but each writes a private verified temporary and
  // reuses a valid file installed by another process instead of sharing mutable generation state.
  const std::filesystem::path temporary = temporary_path(path);
  try {
    static constexpr std::array<std::uint8_t, 32> seed = {
        'V','e','r','t','h','a','s','h',' ','P','r','o','o','f','-','o','f','-','S','p','a','c','e',' ',
        'D','a','t','a','f','i','l','e'};
    const Node public_key = sha3_256(seed.data(), seed.size());
    {
      Graph graph(temporary, index, public_key);
      graph.generate();
    }
    const std::uint64_t bytes = graph_nodes(index) * Node{}.size();
    if (std::filesystem::file_size(temporary) != bytes ||
        (index == expected_index && sha256_file(temporary) != expected_sha256))
      throw std::runtime_error("Generated Verthash data failed verification");
    if (complete()) {
      std::error_code ignored;
      std::filesystem::remove(temporary, ignored);
      return;
    }
    std::error_code rename_error;
    std::filesystem::rename(temporary, path, rename_error);
    if (rename_error) {
      if (complete()) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        return;
      }
      throw std::runtime_error("Cannot install Verthash data file: " + rename_error.message());
    }
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw;
  }
}

// Honor the explicit dataset path override, otherwise use the working-directory default.
inline std::filesystem::path selection() {
  if (const char* configured = std::getenv("MOM_VERTHASH_DATA"); configured && *configured)
    return configured;
  return "verthash.dat";
}

} // namespace mom_verthash::data_file
