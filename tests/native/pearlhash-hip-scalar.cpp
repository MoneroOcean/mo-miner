// CPU model of the scalar-operand PearlHash HIP kernel (packed dot products on wave32 GPUs). The driver slices the
// production kernel text out of hip-kernel.inc; this program runs it with one host thread per work-item, real
// work-group barriers and atomics, on packed random operands, and compares the kernel's whole-search checksum, winner
// count and winners with the openings pearl_verify would recompute from the host's own axes. It also checks what the
// GPU cannot report: every value the kernel declares wave-uniform, and every address it loads as a scalar, must be
// the same in all 32 lanes of a wave.
#include "test-threads.h"

#define PEARLHASH_ER       13
#define PEARLHASH_EC       4
#define PEARLHASH_K_UNROLL 1
#ifndef PEARLHASH_K
#define PEARLHASH_K 512
#endif
#ifndef PEARLHASH_RANK
#define PEARLHASH_RANK 32
#endif

#include "pearlhash-lane-oracle.h"

// ---- device model ----
constexpr unsigned block_threads = PEARLHASH_ER * 32, wave_lanes = 32;
struct Index {
  unsigned x;
};
static thread_local Index threadIdx, blockIdx;
static constexpr Index blockDim{block_threads};
static std::mutex model_mutex;
static test::Barrier model_barrier(block_threads);
static bool uniform_fault = false;
// Per wave, the uniform values and scalar-load addresses its first lane produced, in program order.
static std::array<std::vector<uint64_t>, block_threads / wave_lanes> wave_uniform;
static thread_local size_t uniform_cursor;

// Record one wave-uniform value; any lane that disagrees with its wave's first arrival is a kernel fault.
static uint64_t uniform(uint64_t value) {
  const std::lock_guard<std::mutex> lock(model_mutex);
  auto& seen = wave_uniform[threadIdx.x / wave_lanes];
  if (uniform_cursor == seen.size()) seen.push_back(value);
  else if (uniform_cursor > seen.size() || seen[uniform_cursor] != value) uniform_fault = true;
  ++uniform_cursor;
  return value;
}
// All threads of the block arrive before any continues (every kernel path reaches each barrier with the whole block).
static void sync_threads() { model_barrier.arrive_and_wait(); }
struct b_words {
  int x, y;
};
struct b_run {
  int words[4];
};
// A scalar line: copying it out of memory is the s_load, so its address must be wave-uniform.
struct a_line {
  int words[16];
  a_line() = default;
  a_line(const a_line& other) { *this = other; }
  a_line& operator=(const a_line& other) {
    uniform(reinterpret_cast<uintptr_t>(&other));
    std::memcpy(words, other.words, sizeof words);
    return *this;
  }
  int operator[](int index) const { return words[index]; }
};
static int pearlhash_dot4(int a, int b, int c) {
  for (int byte = 0; byte < 4; ++byte)
    c = static_cast<int>(static_cast<uint32_t>(c) + static_cast<uint32_t>(static_cast<int8_t>(a >> (8 * byte)) *
                                                                          static_cast<int8_t>(b >> (8 * byte))));
  return c;
}
template <typename T> static T atomicAdd(T* address, T value) {
  return __atomic_fetch_add(address, value, __ATOMIC_SEQ_CST);
}
#define __device__      static
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(...)
#define __shared__                            static
#define __syncthreads()                       sync_threads()
#define __builtin_amdgcn_readfirstlane(value) static_cast<int>(uniform(static_cast<uint32_t>(value)))
#define __builtin_amdgcn_sched_barrier(mask)  static_cast<void>(0)
#include "kernel-prelude.inc"
#include "kernel-scalar.inc"
// ---- end of device model ----

#include "../../sycl/pearlhash/layout-offsets.h"

int main() {
  return run_checked_main([] {
    // Two complete row groups and a two-tile tail; three column groups (odd, so the row-major group walk). The slice
    // starts at a whole row group, as hip-jit.inc launches it.
    constexpr int m = 2 * group_rows + 32, n = 3 * group_cols, row_offset = 3 * group_rows, k = PEARLHASH_K;
    std::vector<int8_t> a(size_t(m) * k), bt(size_t(n) * k);
    uint32_t state = 0x9e3779b9u;
    const auto next = [&] {
      return static_cast<int8_t>(nextWord(state) >> 9 & 127); // the native route's operands are in [0, 127]
    };
    for (auto& value : a) value = next();
    for (auto& value : bt) value = next();
    // A is padded by one row group so a wrongly admitted tail group reads defined bytes.
    std::vector<int8_t> ap(a.size() + size_t(group_rows) * k), bp(bt.size());
    for (int row = 0; row < m; ++row)
      for (int depth = 0; depth < k; ++depth) ap[amd_wmma_offset(row, depth, k)] = a[size_t(row) * k + depth];
    for (int column = 0; column < n; ++column)
      for (int depth = 0; depth < k; ++depth) bp[amd_wmma_offset(column, depth, k)] = bt[size_t(column) * k + depth];
    uint8_t key[32], target[32];
    for (int i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(i * 29 + 5);
    std::memset(target, 0xff, sizeof target);
    // Tag each winner with a different seed to expose duplicate writes that a real attempt's identical seeds hide.
    PearlHashResult all_wins{};
    const uint32_t transcript[16]{};
    for (int slot = 0; slot <= kPearlHashWinners; ++slot)
      record_tile(slot, 0, transcript, key, target, &all_wins, slot + 1, 0);
    require(all_wins.found == kPearlHashWinners + 1, "all-win count stopped at the slot limit");
    require(all_wins.seed == 1, "only winner slot zero may write the shared attempt seed");

    target[31] = 0x1f; // keep about one opening in eight
    PearlHashResult result{};
    // One block per quarter pair of a row group (tail included) and pair of column groups (the last one lone).
    const unsigned blocks = unsigned((m + group_rows - 1) / group_rows) * unsigned((n / group_cols + 1) / 2) * 2;
    for (unsigned block = 0; block < blocks; ++block) {
      for (auto& seen : wave_uniform) seen.clear();
      test::run_threads(block_threads, [&](unsigned thread) {
        threadIdx.x = thread;
        blockIdx.x = block;
        uniform_cursor = 0;
        pearlhash_wmma_hash_fused(ap.data(), bp.data(), key, target, &result, 19, m, n, row_offset, 1);
      });
    }
    require(!uniform_fault, "a wave-uniform value or scalar load address differs between lanes");

    // Reference: cumulative C at every checkpoint, then each canonical opening folded as the verifier does.
    std::vector<uint32_t> cells(size_t(checkpoints) * m * n);
    for (int row = 0; row < m; ++row)
      for (int column = 0; column < n; ++column) {
        uint32_t sum = 0;
        for (int depth = 0; depth < k; ++depth) {
          sum += static_cast<uint32_t>(int(a[size_t(row) * k + depth]) * int(bt[size_t(column) * k + depth]));
          if ((depth + 1) % PEARLHASH_RANK == 0)
            cells[(size_t((depth + 1) / PEARLHASH_RANK - 1) * m + row) * n + column] = sum;
        }
      }
    uint32_t checksum = 0;
    int winners = 0, openings = 0;
    std::vector<std::array<uint32_t, 8>> jackpots;
    std::vector<std::array<uint32_t, 2>> origins;
    for (uint32_t row_tile = 0; row_tile < kAmdLaneRows.tiles(m); ++row_tile)
      for (uint32_t col_tile = 0; col_tile < kAmdLaneCols.tiles(n); ++col_tile) {
        const uint32_t row = kAmdLaneRows.origin(row_tile), column = kAmdLaneCols.origin(col_tile);
        const auto transcript = opening_transcript(cells, m, n, row, column);
        checksum += tile_mix(uint32_t(row_offset) + row, column, transcript.data());
        uint32_t jackpot[8];
        ++openings;
        if (!tile_wins(transcript.data(), key, target, jackpot)) continue;
        ++winners;
        origins.push_back({uint32_t(row_offset) + row, column});
        jackpots.emplace_back();
        std::memcpy(jackpots.back().data(), jackpot, sizeof jackpot);
      }
    TEST_REQUIRE(openings == 2 * 3 * 64 && winners > 16 && winners < openings);
    require(result.chk == checksum, "kernel checksum differs from the opened cells");
    require(result.found == winners, "kernel winner count differs from the opened cells");
    // Every winner is a share: dozens per attempt must all be kept, not only the first few.
    require(winners <= kPearlHashWinners, "kernel dropped winners past its result slots");
    require(result.seed == 19, "kernel did not record the winning seed");
    for (int slot = 0; slot < winners; ++slot) {
      const PearlHashWinner& winner = result.winners[slot];
      size_t index = 0;
      while (index < origins.size() && (origins[index][0] != winner.row || origins[index][1] != winner.col)) ++index;
      require(index < origins.size(), "kernel winner is not a winning canonical opening");
      for (int byte = 0; byte < 32; ++byte)
        require(winner.jackpot[byte] == uint8_t(jackpots[index][byte / 4] >> (8 * (byte % 4))),
                "kernel winner jackpot differs from the opened cells");
    }
    std::printf("CPU scalar-operand kernel oracle passed: K=%d rank=%d checkpoints=%d openings=%d winners=%d\n",
                PEARLHASH_K, PEARLHASH_RANK, checkpoints, openings, winners);
  });
}
