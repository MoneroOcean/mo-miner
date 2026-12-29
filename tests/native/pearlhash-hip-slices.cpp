// CPU-only launch/retirement model for the final ten-argument fused HIP ABI.
// The driver supplies the actual final launch, wait, wave grouping, and allocation snippets.
#include <chrono>
#include "test-check.h"
#include <optional>
#include <thread>
#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)

#define DEV
#include "pearlhash-hip-shape.h"
// Units launched per 13x4-tile group: 1 for gfx12 WMMA, 2 for the split kernels; PEARLHASH_SCALAR selects the
// scalar-operand dot4 launch shape instead (one 13-wave block per quarter pair and pair of column groups).
#ifndef PEARLHASH_UNITS
#define PEARLHASH_UNITS 1
#endif
#ifndef PEARLHASH_SCALAR
#define PEARLHASH_SCALAR 0
#endif
// The host passes its band height to the kernel; this oracle uses the shipped defaults (cache_rows_for below).
#ifndef PEARLHASH_CACHE_ROWS
#define PEARLHASH_CACHE_ROWS (131072 / PEARLHASH_K < 16 ? 16 : 131072 / PEARLHASH_K > 64 ? 64 : 131072 / PEARLHASH_K)
#endif
#include "../../sycl/pearlhash/layout-offsets.h"
#include "hip-wave-groups.inc"

using test::require;

struct Address {
  uintptr_t base;
  void* operator+(size_t offset) const { return reinterpret_cast<void*>(base + offset); }
};

struct Buffers {
  Address Ap{0x10000000};
  void* Bp = reinterpret_cast<void*>(0x20000000);
  void* cA = reinterpret_cast<void*>(0x40000000);
  void* target = reinterpret_cast<void*>(0x50000000);
  void* result = reinterpret_cast<void*>(0x60000000);
};

struct Launch {
  const Buffers& buffers;
  int m, n, chunk;
  bool debug;
  int failed_launch, failed_record; // Record 1 starts the search, record 2 completes it.
  int records = 0, pending = 0, accepted = 0, next_row = 0;
};
static Launch* active;
static int drains;

static int cache_rows_for(int k) {
  require(k > 0, "non-positive K reached cache sizing");
  return std::max(16, std::min(64, 131072 / k));
}

static int expected_chunk_rows(int m, int k, bool debug) {
  const int row_group = cache_rows_for(k) * PEARLHASH_ER * 16, group_rows = PEARLHASH_ER * 16;
  const int debug_rows = std::min(row_group, std::max(group_rows, (m / 2 / group_rows) * group_rows));
  return std::min(m, debug ? debug_rows : row_group);
}

using hipError_t = int;
constexpr int hipSuccess = 0, hipErrorNotReady = 2;
static int query_status = hipSuccess;
static int queries = 0, activation_status = hipSuccess;

static int hipEventQuery(int event) {
  require(event == 4, "queried foreign event");
  return ++queries == 1 ? hipErrorNotReady : query_status;
}
static int hipEventElapsedTime(float* elapsed, int, int) {
  *elapsed = 0.0f;
  return hipSuccess;
}
static int hipStreamSynchronize(int stream) {
  require(stream == 7, "drained foreign stream");
  ++drains;
  return 1;
}
static int hipEventRecord(int event, int stream) {
  require(active && stream == 7 && event == 3 + active->records, "completion event order changed");
  return ++active->records == active->failed_record ? 1 : hipSuccess;
}

static int hipModuleLaunchKernel(int function, unsigned blocks, unsigned y, unsigned z, unsigned threads, unsigned ty,
                                 unsigned tz, unsigned shared, int stream, void** args, void*) {
  require(active != nullptr, "launch had no owning buffer graph");
  auto& launch = *active;
  const auto& buffers = launch.buffers;
  constexpr unsigned block_threads = PEARLHASH_SCALAR ? PEARLHASH_ER * 32 : 256;
  TEST_REQUIRE(y == 1 && z == 1 && threads == block_threads && ty == 1 && tz == 1 && !shared && stream == 7);
  require(function == 11, "legacy matrix/hash entry point was launched");
  if (++launch.pending == launch.failed_launch) return 1;

  const int rows = *static_cast<int*>(args[6]), n = *static_cast<int*>(args[7]);
  const int row_offset = *static_cast<int*>(args[8]), debug = *static_cast<int*>(args[9]);
  TEST_REQUIRE(*static_cast<void**>(args[1]) == buffers.Bp && *static_cast<void**>(args[2]) == buffers.cA &&
               *static_cast<void**>(args[3]) == buffers.target && *static_cast<void**>(args[4]) == buffers.result);
  require(*static_cast<uint32_t*>(args[5]) == 19 && (debug == 0 || debug == 1),
          "fused ABI changed seed or debug representation");
  require(row_offset >= 0 && rows > 0 && int64_t(row_offset) + rows <= 100000000, "invalid fused row slice");
  TEST_REQUIRE(n == launch.n && debug == int(launch.debug) && row_offset == launch.next_row);
  TEST_REQUIRE(rows == std::min(launch.chunk, launch.m - launch.next_row));
  const uint64_t row_groups = uint64_t((rows + PEARLHASH_ER * 16 - 1) / (PEARLHASH_ER * 16));
  const uint64_t waves = row_groups * uint64_t((n + 63) / 64);
  // Scalar-operand dot4: one block per quarter pair of a row group and pair of column groups.
  const uint64_t expected =
      PEARLHASH_SCALAR ? row_groups * uint64_t((n + 127) / 128) * 2 : (waves * PEARLHASH_UNITS + 3) / 4;
  require(blocks == expected, "fused wave block coverage changed");
  // Lane openings are canonical only from whole row groups (kAmdLaneRows: origin % 208 < 16).
  require(row_offset % (PEARLHASH_ER * 16) == 0, "fused row offsets split a lane-proof group");
  const uintptr_t expected_a = buffers.Ap.base + size_t(row_offset) * PEARLHASH_K;
  require(reinterpret_cast<uintptr_t>(*static_cast<void**>(args[0])) == expected_a, "fused A slice offset changed");
  launch.next_row += rows;
  ++launch.accepted;
  return hipSuccess;
}

struct Search {
  unsigned wmma_threads = PEARLHASH_SCALAR ? PEARLHASH_ER * 32 : 256, units_per_block = PEARLHASH_SCALAR ? 1 : 4;
  unsigned units_per_group = PEARLHASH_SCALAR ? 2 : PEARLHASH_UNITS, group_columns = PEARLHASH_SCALAR ? 2 : 1;
  int tile_er = PEARLHASH_ER, tile_ec = 4;
  int native_stream = 7, kernel = 11, started = 3, done = 4;
  int compiled_k = 0, compiled_rank = 0, cache_rows = cache_rows_for(PEARLHASH_K);
  bool enabled = true, checked = true;
  int module = 9;
  unsigned stats_printed = 0;
  void activate() {
    if (activation_status != hipSuccess) throw std::runtime_error("hipSetDevice(PearlHash)");
  }
  void release() noexcept {}
  static void hip_check(int status, const char* operation) {
    if (status) throw std::runtime_error(operation);
  }
#include "hip-launch.inc"
#include "hip-wait.inc"
};

static int allocated_rows(int m, int n, bool hip_jit, bool cuda_jit) {
#include "transcript-allocation.inc"
  require(transcript_bytes == uint64_t(transcript_rows / 16) * (n / 16) * 64,
          "transcript allocation does not match fused word count");
  if (hip_jit || cuda_jit) require(transcript_bytes <= transcript_limit, "scratch cap exceeded");
  return transcript_rows;
}

static void check_wave_mapping(int m, int n) {
  const int groups_m = (m + PEARLHASH_ER * 16 - 1) / (PEARLHASH_ER * 16), groups_n = (n + 63) / 64;
  const uint64_t waves = uint64_t(groups_m) * uint64_t(groups_n);
  std::vector<bool> seen(static_cast<size_t>(waves));
  uint64_t proofs = 0;
  for (uint64_t wave = 0; wave < waves; ++wave) {
    int row = -1, column = -1;
    wave_groups(static_cast<uint32_t>(wave), m, n, &row, &column);
    require(row >= 0 && row < groups_m && column >= 0 && column < groups_n, "fused cache grouping left the row slice");
    const size_t tile = static_cast<size_t>(row) * static_cast<size_t>(groups_n) + static_cast<size_t>(column);
    require(!seen[tile], "fused cache grouping duplicated an output tile");
    seen[tile] = true;
    // Every lane of a complete group owns one 52x4 opening; tail groups own none.
    const bool complete = m - row * PEARLHASH_ER * 16 >= PEARLHASH_ER * 16 && n - column * 64 >= 64;
    proofs += complete ? 64 : 0;
  }
  TEST_REQUIRE(proofs == uint64_t(m / (PEARLHASH_ER * 16)) * uint64_t(n / 64) * 64);
  int first_row = -1, first_column = -1, last_row = -1, last_column = -1;
  wave_groups(0, m, n, &first_row, &first_column);
  wave_groups(static_cast<uint32_t>(waves - 1), m, n, &last_row, &last_column);
  TEST_REQUIRE(first_row == 0 && first_column == 0 && last_row == groups_m - 1 && last_column == groups_n - 1);
}

static void check_wave_boundary(int m, int n) {
  const int groups_m = (m + PEARLHASH_ER * 16 - 1) / (PEARLHASH_ER * 16), groups_n = (n + 63) / 64;
  const int cache_rows = cache_rows_for(PEARLHASH_K);
  const uint64_t waves = uint64_t(groups_m) * uint64_t(groups_n);
  auto expect = [&](uint64_t wave, int expected_row, int expected_column) {
    require(wave < waves, "fused cache boundary exceeded wave count");
    int row = -1, column = -1;
    wave_groups(static_cast<uint32_t>(wave), m, n, &row, &column);
    require(row == expected_row && column == expected_column, "fused cache transition coordinate changed");
  };
  if (groups_m % cache_rows == 0 && groups_n % 8 == 0) {
    expect(uint64_t(cache_rows) * 8 - 1, cache_rows - 1, 7);
    if (groups_n >= 16) expect(uint64_t(cache_rows) * 8, 0, 8);
    if (groups_m >= cache_rows * 2) expect(uint64_t(groups_n) * cache_rows, cache_rows, 0);
  } else if (groups_m > 1) {
    expect(static_cast<uint64_t>(groups_n), 1, 0);
  }
  expect(waves - 1, groups_m - 1, groups_n - 1);
}

static void check_wave_groups() {
  TEST_REQUIRE(cache_rows_for(1024) == 64 && cache_rows_for(2048) == 64 && cache_rows_for(3072) == 42 &&
               cache_rows_for(4096) == 32 && cache_rows_for(8192) == 16 && cache_rows_for(16384) == 16);
  const int chunk = cache_rows_for(PEARLHASH_K) * PEARLHASH_ER * 16;
  TEST_REQUIRE(chunk == expected_chunk_rows(chunk, PEARLHASH_K, false));
  const int shapes[][2] = {{256, 128},   {640, 512},       {2048, 2048},      {2048, 524288}, {8192, 131072},
                           {chunk, 512}, {chunk * 2, 512}, {chunk + 64, 512}, {524288, 1024}};
  for (const auto& [m, n] : shapes) check_wave_mapping(m, n);
  check_wave_boundary(chunk * 2, 1024);
  check_wave_boundary(chunk + 64, 1024);
  check_wave_boundary(524288, 524288);
}

static void check_wait() {
  unsetenv("MOM_PEARLHASH_STATS");
  const auto wait_failed = [](int activation, int query, const char* operation, const char* message) {
    activation_status = activation;
    query_status = query;
    queries = drains = 0;
    return test::throws<std::runtime_error>([] { Search{}.wait(0); }, [&](const auto& error) {
      require(std::string_view(error.what()) == operation, message);
      return true;
    });
  };
  for (const int status : {hipSuccess, 1}) {
    const bool caught = wait_failed(hipSuccess, status, "hipEventQuery(PearlHash)", "query error was replaced");
    require(caught == (status != hipSuccess) && queries == 2, "event polling changed");
    require(drains == (caught ? 1 : 0), "query fault did not retire native work exactly once");
  }
  const bool caught = wait_failed(1, hipSuccess, "hipSetDevice(PearlHash)", "activation error was replaced");
  require(caught && queries == 0 && drains == 1, "activation fault did not retire native work on its own stream");
  activation_status = hipSuccess;
}

static void check_allocation() {
  require(amd_wmma_offset(0, 0, 2048) == 0, "current matrix helper changed its origin layout");
  require(amd_wmma_offset(17, 35, 2048) == 33291, "current matrix helper changed its packed byte offset");
  require(allocated_rows(524288, 524288, true, false) == 0, "HIP fused path retained an unnecessary global transcript");
  TEST_REQUIRE(allocated_rows(131072, 524288, false, true) == 8192);
  require(allocated_rows(256, 128, true, false) == 0, "small fused path retained an unnecessary global transcript");
  TEST_REQUIRE(allocated_rows(131072, 131072, false, false) == 0);
  require(allocated_rows(128, 4194304, true, false) == 0, "inadmissible fused slice did not fall back");
}

static void check_launch(int m, int n, bool debug, int failed_launch, int failed_record) {
  Buffers buffers;
  Launch launch{buffers, m, n, expected_chunk_rows(m, PEARLHASH_K, debug), debug, failed_launch, failed_record};
  drains = 0;
  active = &launch;
  const bool caught =
      test::throws<std::runtime_error>([&] { Search{}.launch(buffers, 19, m, n, PEARLHASH_K, 128, debug); });
  active = nullptr;
  if (failed_record) {
    require(caught && launch.records == failed_record && drains == 1,
            "start/done event fault did not retire exactly once");
    if (failed_record == 1) require(!launch.pending && !launch.accepted, "start fault submitted fused work");
    else require(launch.pending == launch.accepted && launch.accepted, "done fault lost already-submitted fused work");
    return;
  }
  const int launches = (m + launch.chunk - 1) / launch.chunk;
  require(caught == (failed_launch != 0 && failed_launch <= launches),
          "fused launch failure was swallowed or invented");
  require(launch.records == (caught ? 1 : 2), "fused completion recorded after a launch fault");
  require(drains == (caught ? 1 : 0), "partial fused submissions escaped without retirement");
  if (!caught) require(launch.next_row == m && launch.pending == launches, "fused slices omitted rows or launches");
}

static void run() {
  check_wave_groups();
  check_wait();
  check_allocation();
  constexpr int shapes[][2] = {{2048, 2048}, {256, 128}, {1536, 64}, {640, 512}, {524288, 524288}, {448, 192}};
  for (const auto& [m, n] : shapes)
    for (bool debug : {false, true})
      for (int failure : {0, 1, 2, 3}) check_launch(m, n, debug, failure, 0);
  for (int failure : {1, 2}) check_launch(1024, 192, false, 0, failure);
  std::printf("CPU fused launch oracle passed: K=%d cache_rows=%d chunk_rows=%d, allocation, wait, "
              "ten-argument ABI, tails and faults\n",
              PEARLHASH_K, cache_rows_for(PEARLHASH_K), expected_chunk_rows(100000, PEARLHASH_K, false));
}

int main() { return run_checked_main(run); }
