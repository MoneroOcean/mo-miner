// Host checks of the Autolykos2 table helpers: the fast row digest the table build uses equals the reference digest,
// the no-table batch is split into short launches, and the table decision by device memory.
// Compiles the device routines for the host.

#include "autolykos2-host.h"

#include "fixture-random.h"
#include "test-check.h"
static test::Failures check{"FAIL "};

static void row_digests() {
  for (const uint32_t height : {0U, 1806198U, 1945600U, 0xFFFFFFFFU})
    for (const uint32_t row : {0U, 1U, 255U, 256U, 0x01000007U, autolykos2_n(height) - 1U, 0xFFFFFFFFU}) {
      uint8_t fast[32], reference[32];
      autolykos_prehash_digest_fast_dev(row, height, fast);
      autolykos_prehash_digest_dev(row, height, reference);
      check(std::memcmp(fast, reference, sizeof(fast)) == 0, "fast row digest equals the reference");
    }
}

// Every launch is whole untimed launches (four work-groups per compute unit) or the whole batch, and the launches cover
// it. Timed, a launch scales to RECOMPUTE_LAUNCH_US, growing at most 8x and never below the untimed launch.
static void recompute_launches() {
  struct Device {
    size_t batch;
    uint32_t compute_units, workgroup;
  };
  // RTX 5060 Ti on Linux and Windows, an 8 GB 34-SM card, Arc B580, RX 9060 XT, a one-nonce test batch.
  for (const Device d : {Device{4718592, 36, 256}, Device{18874368, 36, 256}, Device{4456448, 34, 128},
                         Device{14680064, 160, 64}, Device{6291456, 32, 128}, Device{256, 36, 256}}) {
    const size_t untimed = autolykos_recompute_launch_items(d.batch, d.compute_units, d.workgroup);
    check(untimed == std::min(d.batch, static_cast<size_t>(d.compute_units) * d.workgroup * 4U), "an untimed launch");
    // RTX 5060 Ti Linux: 36,864 items took 31.9 ms. Then the same launch timed 1 us, 1 s and 1,000 s.
    for (const uint64_t us : {uint64_t{31900}, uint64_t{1}, uint64_t{1000000}, uint64_t{1000000000}}) {
      const size_t items = autolykos_recompute_launch_items(d.batch, d.compute_units, d.workgroup, untimed, us);
      TEST_CHECK(items > 0 && items <= d.batch && (items == d.batch || items % untimed == 0));
      check(items <= untimed * 8U, "a launch grows at most 8x");
      check(items >= untimed, "a launch never shrinks below four work-groups per compute unit");
      const uint64_t planned = static_cast<uint64_t>(untimed) * RECOMPUTE_LAUNCH_US / us;
      TEST_CHECK(items == d.batch || items == untimed * 8U || items == untimed ||
                 (items <= planned && planned - items < untimed));
      size_t covered = 0;
      for (size_t first = 0; first < d.batch; first += items) covered += std::min(items, d.batch - first);
      check(covered == d.batch, "the launches cover the batch");
    }
  }
  check(autolykos_recompute_launch_items(256, 0, 64) == 256, "an unknown compute unit count still launches");
  check(autolykos_recompute_launch_items(4718592, 36, 256, 36864, 31900) == 221184, "a 5060 Ti launch is 0.2 s");
  TEST_CHECK(autolykos_recompute_launch_items(4718592, 36, 256, 36864, 18721521) == 36864);
}

// The n-th set bit of a sub-group lane mask, against a scan, for 32- and 64-lane masks.
static void nth_lanes() {
  uint64_t state = 0x9E3779B97F4A7C15ULL;
  for (unsigned trial = 0; trial < 4096; ++trial) {
    nextWord64(state);
    const uint64_t mask = trial & 1U ? state & 0xFFFFFFFFULL : trial % 7U == 0 ? ~uint64_t{0} : state;
    for (uint32_t lane = 0, n = 0; lane < 64; ++lane)
      if (mask >> lane & 1U) check(autolykos_nth_lane(mask, n++) == lane, "the n-th held lane");
  }
}

// The table plan on an 8 GB card that reports 7,785.25 MiB (RTX 2060 SUPER) and on a 16 GB card. Table sizes: height
// 1,806,198 6,605 MiB, 1,943,961 7,282 MiB, 1,945,600 7,646 MiB, 2,099,200 8,851 MiB, 2,150,400 9,294 MiB.
static void table_rows() {
  const uint64_t eight = 778525ULL * (1ULL << 20) / 100U, sixteen = 16311ULL << 20;
  for (const uint32_t height : {1806198U, 1943961U}) {
    TEST_CHECK(autolykos_table_rows(eight, autolykos2_n(height)) == autolykos2_n(height));
  }
  for (const uint32_t height : {1945600U, 2099200U}) {
    const uint32_t n = autolykos2_n(height), rows = autolykos_table_rows(eight, n);
    check(rows >= autolykos_table_min_rows(n) && rows < n, "8 GB: a truncated table at 7,646 and 8,851 MiB");
    check(static_cast<uint64_t>(rows) * TABLE_ENTRY_BYTES + TABLE_RESERVE_BYTES <= eight, "the rows and reserve fit");
    check((static_cast<uint64_t>(rows) + 1U) * TABLE_ENTRY_BYTES + TABLE_RESERVE_BYTES > eight, "as many rows as fit");
  }
  check(autolykos_table_rows(eight, autolykos2_n(2150400)) == 0, "8 GB: no table under 0.85 N at 9,294 MiB");
  check(autolykos_table_rows(sixteen, autolykos2_n(1945600)) == autolykos2_n(1945600), "16 GB: the whole table");
  const uint32_t n = autolykos2_n(1945600), least = autolykos_table_min_rows(n);
  const uint64_t floor_bytes = static_cast<uint64_t>(least) * TABLE_ENTRY_BYTES + TABLE_RESERVE_BYTES;
  check(autolykos_table_rows(floor_bytes, n) == least, "the smallest truncated table");
  check(autolykos_table_rows(floor_bytes - 1U, n) == 0, "one byte short of the smallest table");
  check(autolykos_table_rows(0, autolykos2_n(0)) == 0, "no memory: no table");
}

// The first trial: the plan where free memory is unknown (0), else the rows that fit beside the headroom in it, and no
// table below the truncation floor. RTX 5060 Ti with 7,699 MiB left free by another process, the CUDA context then took
// about 300 MiB: 10 failed trials before.
static void first_trials() {
  const uint32_t n = autolykos2_n(1945600), planned = n;
  const uint64_t headroom = 64ULL << 20, free_bytes = 7400ULL << 20;
  check(autolykos_first_trial_rows(planned, n, 0, headroom) == planned, "unknown free memory: the plan");
  TEST_CHECK(autolykos_first_trial_rows(planned, n, free_bytes, headroom) ==
             (free_bytes - headroom) / TABLE_ENTRY_BYTES);
  check(autolykos_first_trial_rows(planned, n, 16000ULL << 20, headroom) == planned, "never above the plan");
  check(autolykos_first_trial_rows(planned, n, headroom, headroom) == 0, "no room beside the headroom");
  // A 16 GB card with about 5 GB free because another process holds memory: 67 % of the rows would evaluate 2e-6 of
  // the nonces, far below the rate of recomputing rows.
  const uint64_t floor_bytes = static_cast<uint64_t>(autolykos_table_min_rows(n)) * TABLE_ENTRY_BYTES + headroom;
  TEST_CHECK(autolykos_first_trial_rows(planned, n, floor_bytes, headroom) == autolykos_table_min_rows(n));
  check(autolykos_first_trial_rows(planned, n, floor_bytes - 1U, headroom) == 0, "no table below the floor");
  check(autolykos_first_trial_rows(planned, n, 5120ULL << 20, headroom) == 0, "no table at 5 GB free");
}

// Re-planning with the split search's scratch already allocated (an N change, a retry): CUDA's free memory already
// excludes it, so the headroom counts only what is missing. 4 Mi nonces hold 128 MiB of index words and 4 MiB of row
// flags. With 6,600 MiB free and the 6,499 MiB floor of N(1,945,600) the table fits; counting the scratch twice
// (196 MiB of headroom) refused it.
static void retained_scratch() {
  const uint32_t intensity = 4U << 20, n = autolykos2_n(1945600), least = autolykos_table_min_rows(n);
  const uint64_t base = 64ULL << 20, scratch = uint64_t{intensity} * 33U;
  check(autolykos_table_headroom(intensity, false, 0, 0) == base, "fused search: no scratch");
  check(autolykos_table_headroom(intensity, true, 0, 0) == base + scratch, "split search: all of its scratch");
  check(autolykos_table_headroom(intensity, true, intensity, intensity) == base, "retained scratch is not counted");
  check(autolykos_table_headroom(intensity, true, intensity, 0) == base + intensity, "only the missing row flags");
  check(autolykos_table_headroom(intensity, true, intensity / 2U, 0) == base + scratch / 2U + intensity / 2U,
        "only the missing part of a smaller allocation");
  const uint64_t free_bytes = 6600ULL << 20;
  check(static_cast<uint64_t>(least) * TABLE_ENTRY_BYTES / (1ULL << 20) == 6499U, "the floor of N(1,945,600)");
  const uint64_t headroom = autolykos_table_headroom(intensity, true, intensity, intensity);
  const uint32_t first = autolykos_first_trial_rows(n, n, free_bytes, headroom);
  check(first >= least, "a fitting table beside retained scratch");
  check(autolykos_allocate_rows(
            first, n,
            [&](const uint32_t rows) { return uint64_t{rows} * TABLE_ENTRY_BYTES + headroom <= free_bytes; }) == first,
        "the first trial fits");
}

// Trials step down by N / 256 rows and end exactly once at the floor: 1 MiB above it the next step (30 MiB) would
// pass below the floor.
static void allocation_trials() {
  const uint32_t n = autolykos2_n(1945600), least = autolykos_table_min_rows(n), step = n / 256U;
  std::vector<uint32_t> tried;
  const auto fits_floor = [&](const uint32_t rows) {
    tried.push_back(rows);
    return rows <= least;
  };
  const uint32_t above = least + (1U << 20) / TABLE_ENTRY_BYTES;
  check(autolykos_allocate_rows(above, n, fits_floor) == least, "1 MiB above the floor: the floor");
  check(tried == std::vector<uint32_t>{above, least}, "two trials: the plan, then the floor");
  tried.clear();
  check(autolykos_allocate_rows(n, n,
                                [&](const uint32_t rows) {
    tried.push_back(rows);
    return false;
  }) == 0,
        "nothing fits: no table");
  check(!tried.empty() && tried.front() == n && tried.back() == least, "from the plan down to the floor");
  bool steps = true;
  for (size_t i = 1; i < tried.size(); ++i)
    steps = steps && tried[i] < tried[i - 1] && (tried[i] == least || tried[i - 1] - tried[i] == step);
  check(steps && std::count(tried.begin(), tried.end(), least) == 1, "steps of N / 256, the floor once");
  tried.clear();
  check(autolykos_allocate_rows(least - 1U, n, fits_floor) == 0 && tried.empty(), "a plan below the floor: no trial");
  check(autolykos_allocate_rows(least, n, fits_floor) == least && tried.size() == 1, "a plan at the floor: one trial");
}

// A table that did not fit is planned again on later heights, after 1, 2, 4 ... 64 blocks, and at once on a lower
// height (another chain): memory another process held may be free again, also at the last N, which never changes.
static void failed_plan_retries() {
  const uint32_t at = 1945600;
  check(!autolykos_table_retry_due(1, at, at), "not at the failed height");
  check(autolykos_table_retry_due(1, at, at + 1), "the next block after one failure");
  check(!autolykos_table_retry_due(3, at, at + 3) && autolykos_table_retry_due(3, at, at + 4), "4 blocks after 3");
  check(!autolykos_table_retry_due(40, at, at + 63) && autolykos_table_retry_due(40, at, at + 64), "at most 64");
  check(autolykos_table_retry_due(2, at, at - 1), "a lower height");
}

int main() {
  for (auto test : {row_digests, recompute_launches, nth_lanes, table_rows, first_trials, retained_scratch,
                    allocation_trials, failed_plan_retries})
    test();
  return check.count ? 1 : 0;
}
