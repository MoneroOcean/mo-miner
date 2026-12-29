#include "test-check.h"

using test::require;

#define DEV          inline
#define PEARLHASH_ER 12
#include "pearlhash-hip-shape.h"
constexpr size_t tile_bytes = size_t(PEARLHASH_K) * 16;
using v2i = std::array<uint32_t, 2>;
struct __amdgpu_buffer_rsrc_t {
  const uint8_t* base;
  uint64_t bytes;
  short stride;
  uint32_t flags;
};

static int uniform_reads;
static int __builtin_amdgcn_readfirstlane(int tile) {
  ++uniform_reads;
  return tile;
}
static __amdgpu_buffer_rsrc_t __builtin_amdgcn_make_buffer_rsrc(void* base, short stride, uint64_t bytes,
                                                                uint32_t flags) {
  return {static_cast<const uint8_t*>(base), bytes, stride, flags};
}
static v2i __builtin_amdgcn_raw_buffer_load_b64(__amdgpu_buffer_rsrc_t resource, int offset, int scalar_offset,
                                                int cache_flags) {
  if (resource.stride != 0 || resource.flags != 0x31004000u || cache_flags != 0 || offset < 0 || scalar_offset < 0)
    throw std::runtime_error("invalid gfx12 resource or load bounds");
  if (uint64_t(offset) + uint64_t(scalar_offset) + 8 > resource.bytes)
    return {}; // gfx12's descriptor bounds mask an incomplete final wave group.
  v2i out;
  std::memcpy(out.data(), resource.base + offset + scalar_offset, sizeof(out));
  return out;
}

#include "input-resource.inc"
#include "../../sycl/pearlhash/layout-offsets.h"

static v2i load_a(__amdgpu_buffer_rsrc_t a_resource, int kk, int lane, int i) {
  const int a_tiles = static_cast<int>(a_resource.bytes / tile_bytes);
  v2i a[PEARLHASH_ER];
#include "load-a.inc"
  return a[i];
}
static v2i load_b(__amdgpu_buffer_rsrc_t b_resource, int kk, int lane, int j) {
  const int b_tiles = static_cast<int>(b_resource.bytes / tile_bytes);
  v2i b[PEARLHASH_EC];
#include "load-b.inc"
  return b[j];
}

static uint8_t canonical_byte(const uint64_t row, const uint64_t depth) {
  return static_cast<uint8_t>((row * 37u + depth * 101u + (depth >> 8) * 13u + (row >> 4) * 7u) & 255u);
}

static uint32_t canonical_word(const uint64_t row, const uint64_t depth) {
  uint32_t word = 0;
  for (int byte = 0; byte < 4; ++byte)
    word |= static_cast<uint32_t>(canonical_byte(row, depth + static_cast<uint64_t>(byte))) << (byte * 8);
  return word;
}

// Each lane loads two words 16 K positions apart.
static int lane_depth(int kk, int lane) { return kk + (lane >> 5) * 8 + ((lane >> 4) & 1) * 4; }

static void check_layout() {
  std::vector<bool> seen(tile_bytes);
  size_t covered = 0;
  for (size_t row = 0; row < 16; ++row)
    for (size_t depth = 0; depth < PEARLHASH_K; ++depth) {
      const size_t offset = amd_wmma_offset(row, depth, PEARLHASH_K);
      const size_t packed = amd_wmma_offset(row, depth, PEARLHASH_K, true);
      require(packed == depth / 16 * 256 + row * 16 + depth % 16,
              "K16 pack offset disagrees with the gfx11 vector load");
      require(offset < tile_bytes && !seen[offset], "WMMA pack offset is out of range or aliases a byte");
      seen[offset] = true;
      ++covered;
      if (depth % 4 == 0) require(offset % 4 == 0, "four-byte A producer word is not aligned");
    }
  require(covered == tile_bytes, "WMMA pack offset does not cover one complete tile");
  for (bool byte : seen) require(byte, "WMMA pack offset left an uncovered byte");

  // Even a bijective packer must agree with both phases of the wave64 b64 load, byte for byte.
  for (int kk = 0; kk < PEARLHASH_K; kk += 32)
    for (int lane = 0; lane < 64; ++lane)
      for (int byte = 0; byte < 8; ++byte) {
        const int depth = lane_depth(kk, lane) + (byte / 4) * 16 + byte % 4;
        const size_t offset = size_t(kk / 32) * 512 + lane * 8 + byte;
        require(amd_wmma_offset(lane & 15, depth, PEARLHASH_K) == offset,
                "WMMA helper disagrees with wave64 two-phase load mapping");
      }
}

static std::vector<int8_t> pack_input(size_t tiles) {
  std::vector<int8_t> input(tile_bytes * tiles);
  for (size_t row = 0; row < tiles * 16; ++row)
    for (size_t depth = 0; depth < PEARLHASH_K; depth += 4) {
      const uint32_t word = canonical_word(row, depth);
      const size_t offset = amd_wmma_offset(row % 16, depth, PEARLHASH_K);
      require(offset % 4 == 0 && offset <= tile_bytes - sizeof word, "packed A word is not contained in its tile");
      std::memcpy(input.data() + row / 16 * tile_bytes + offset, &word, sizeof word);
    }
  return input;
}

template <int Groups, auto load>
static void check_operand(const int8_t* input, const char* extent_error, const char* tail_error) {
  for (const int first : {3, 7}) {
    const int before = uniform_reads;
    const auto resource = pearlhash_input_resource<Groups>(input, first);
    require(uniform_reads == before + 2, "resource base and extent must both be explicitly wave-uniform");
    require(resource.base == reinterpret_cast<const uint8_t*>(input) + first * tile_bytes &&
                resource.bytes == Groups * tile_bytes,
            "resource changed its wide base or group extent");
    for (int group = 0; group < Groups; ++group)
      for (int kk = 0; kk < PEARLHASH_K; kk += 32)
        for (int lane = 0; lane < 64; ++lane) {
          const int row = (first + group) * 16 + (lane & 15), depth = lane_depth(kk, lane);
          const v2i expected{canonical_word(row, depth), canonical_word(row, depth + 16)};
          require(load(resource, kk, lane, group) == expected,
                  "raw input differs from the independently reconstructed row/depth load");
        }
  }
  for (int available = 1; available <= Groups; ++available) {
    const auto resource = pearlhash_input_resource<Groups>(input, 3, available);
    require(resource.bytes == uint64_t(available) * tile_bytes, extent_error);
    for (int group = available; group < Groups; ++group)
      for (const int kk : {0, PEARLHASH_K - 32})
        for (const int lane : {0, 17, 48, 63})
          require(load(resource, kk, lane, group) == load(resource, kk, lane, 0), tail_error);
  }
}

static void run() {
  check_layout();
  const auto input = pack_input(19);
  check_operand<12, load_a>(input.data(), "A resource extent includes masked tail rows",
                            "masked A tail did not reuse an in-bounds input");
  check_operand<4, load_b>(input.data(), "B resource extent includes masked tail rows",
                           "masked B tail did not reuse an in-bounds input");
  std::puts("PASS actual-source HIP resource flags, A12/B4 bases, extents, K32 wave64 pack offsets, and independent "
            "row/depth loads");
}

int main() { return run_checked_main(run, "FAIL "); }
