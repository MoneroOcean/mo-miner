// ZHash's AdaptiveCpp CUDA partition plans (sycl/zhash/session.h): the plan per SM, the cached plan's local memory
// against what discovery admits, and Session's dispatch of the production rounds on host work-groups. On a tight layout
// every plan must match the flat schedule, and a range with more records than its selected slots must write none past
// them, count the overflow in its round's counter, and become a capacity overflow, which retries flat.
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "host-sycl.h"

#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#include "../../sycl/equihash-sycl.h"
#include "../../sycl/zhash/session-layout.h"

namespace mom_zhash {
// Production Solution, RunReport and CudaPartitionPlan from sycl/zhash/session.h.
#include "solution.inc"
#include "run_report.inc"
#include "plan.inc"

// Two buckets of the production local geometry (4096 bins, so the same 4- and 8-range partitions) with 1024 slots and
// two sub-groups per work-group, small enough to run every work-group on host threads: a range of four selects at most
// 768 records, a range of eight 640. Outputs wrap onto the same two buckets.
struct TightLayout {
  static constexpr unsigned bucket_bits = 12, bucket_count = 2, local_bits = 12, local_bins = 1u << local_bits;
  static constexpr unsigned bucket_slot_capacity = 1024, collision_work_group = 64, tile_slots = 0;
  static constexpr std::size_t slot_count = std::size_t{bucket_count} * bucket_slot_capacity;
  static constexpr std::size_t local_memory_bytes =
      local_bins * sizeof(std::uint32_t) + bucket_slot_capacity * sizeof(std::uint16_t);
  static constexpr unsigned bucket_for(const std::uint32_t field) { return (field >> local_bits) % bucket_count; }
  static constexpr unsigned local_bin(const std::uint32_t field) { return field & (local_bins - 1u); }
};

// Session's AdaptiveCpp CUDA plan members over host arenas, with TightLayout as both its initial and later layouts.
struct SessionFixture {
  template <typename T> struct Arena { // UsmPtr's interface
    explicit Arena(const std::size_t size) : items(size) {}
    T* get() { return items.data(); }
    operator T*() { return items.data(); }
    std::vector<T> items;
  };
  using Spec = ZHashSpec;
  using InitialLayout = TightLayout;
  using LaterLayout = TightLayout;
  template <unsigned Fields>
  using Record = mom_equihash::PackedBucketCollisionRecord<Spec, Fields, TightLayout::local_bits,
                                                           TightLayout::bucket_bits, TightLayout::bucket_slot_capacity>;
  using Round1Record = Record<5>;
  using Round2Record = Record<4>;
  using Round3Record = Record<3>;
  using Round4Record = mom_equihash::CollisionRoundRecord<Spec, 4>; // the CUDA layouts' last round
  struct Layout {
    static constexpr unsigned max_candidate_roots = 4096;
  };

  sycl::queue queue_;
  bool cuda_partition_ = false;
  CudaPartitionPlan cuda_partition_plan_ = CudaPartitionPlan::plain;
  ZHashSessionLifecycle lifecycle_{TightLayout::slot_count};
  std::string last_error_;
  std::array<std::array<std::uint32_t, TightLayout::bucket_count>, 5> counts_{};
  std::array<std::uint32_t*, 5> bucket_counts_{counts_[0].data(), counts_[1].data(), counts_[2].data(),
                                                counts_[3].data(), counts_[4].data()};
  std::uint32_t overflow_counts_[5]{}, zero_root_count_[1]{};
  Arena<mom_equihash::SplitRecordHead> round1_heads_{TightLayout::slot_count};
  Arena<std::uint32_t> round1_tails_{TightLayout::slot_count};
  Arena<Round2Record> round2_{TightLayout::slot_count};
  Arena<Round3Record> round3_{TightLayout::slot_count};
  Arena<Round4Record> round4_{TightLayout::slot_count};
  Arena<mom_equihash::EquihashRootRecord<Spec>> candidate_roots_{Layout::max_candidate_roots};

// Production cuda_partition_plan, cached_local_bytes, cached_partitions, submit_split_round, submit_later_round,
// submit_zero_root_round, admit and capacity_report.
#include "members.inc"
};
} // namespace mom_zhash

using mom_zhash::CudaPartitionPlan;
using mom_zhash::SessionFixture;
using mom_zhash::TightLayout;

constexpr CudaPartitionPlan plan(const int sm) { return SessionFixture::cuda_partition_plan(sm); }
static_assert(plan(61) == CudaPartitionPlan::non_coherent && plan(70) == CudaPartitionPlan::cached);
static_assert(plan(0) == CudaPartitionPlan::plain && plan(60) == CudaPartitionPlan::plain &&
              plan(62) == CudaPartitionPlan::plain && plan(72) == CudaPartitionPlan::plain &&
              plan(75) == CudaPartitionPlan::plain && plan(80) == CudaPartitionPlan::plain &&
              plan(120) == CudaPartitionPlan::plain);

// Only the fast session runs partitioned rounds: State::run retries on a Session<> that stays flat. Session::allocate()
// checks the flat layout's local memory, which the cached plan exceeds. The cached plan runs on SM 7.0 only, where
// every work-group may use 48 KiB (CUDA's limit without opt-in): its five ranges on the fast layout fill that, and
// its eight ranges (the safe layout's form) fit what discovery admits, the larger of the fast and safe flat layouts
// (zhash_intensity, equihash-admission.cpp).
using Fast = mom_zhash::FastZHashArenaLayout;
template <unsigned Partitions>
constexpr std::size_t cached_local_bytes = std::max(
    {mom_equihash::cached_collision_local_bytes<Fast::InitialLayout, Partitions, 4>,
     mom_equihash::cached_collision_local_bytes<Fast::LaterLayout, Partitions, Fast::Round2Record::word_count>,
     mom_equihash::cached_collision_local_bytes<Fast::LaterLayout, Partitions, Fast::Round3Record::word_count>});
constexpr std::size_t admitted_local_bytes =
    std::max(Fast::local_memory_bytes, mom_zhash::DefaultZHashArenaLayout::local_memory_bytes);
static_assert(Fast::local_memory_bytes == 33792 && cached_local_bytes<8> == 34052 && admitted_local_bytes == 34816);
static_assert(cached_local_bytes<8> <= admitted_local_bytes,
              "the eight-range ZHash plan exceeds admitted local memory");
static_assert(cached_local_bytes<5> == 48344 && cached_local_bytes<5> <= 48u * 1024u,
              "the five-range ZHash plan exceeds CUDA's 48 KiB per work-group");

constexpr unsigned four_range_slots = mom_equihash::partitioned_collision_selected_capacity<TightLayout, 4>;
constexpr unsigned eight_range_slots = mom_equihash::partitioned_collision_selected_capacity<TightLayout, 8>;
static_assert(four_range_slots == 768 && eight_range_slots == 640);
// The tight layout takes the cached plan's five ranges too: 820 bins per range (the last 816), 717 selected slots, so
// a stage's `fits` and four_range_slots + 1 records fall on the same sides of its capacity as of the eight ranges'.
static_assert(SessionFixture::cached_partitions() == 5 &&
              mom_equihash::PartitionedCollisionScratch<TightLayout, 5>::partition_bins == 820 &&
              mom_equihash::partitioned_collision_selected_capacity<TightLayout, 5> == 717);

namespace {
void require(const bool condition, const char* const message) {
  if (!condition) host::fail(message);
}

// The second split round, a later round and the zero-root round: Session::submit_solve passes them the round-1, -2 and
// -4 bucket counters, and the round-2, -3 and -4 overflow counters.
enum class Stage { split, later, zero_root };
constexpr unsigned input_round(const Stage stage) {
  return stage == Stage::split ? 1 : stage == Stage::later ? 2 : 4;
}
constexpr unsigned overflow_round(const Stage stage) { return stage == Stage::zero_root ? 4 : input_round(stage) + 1; }

// Fill a stage's input: bucket 0 holds `skewed` records whose bins all lie in the first 512 (one range for the four-,
// five- and eight-range plans); the other bucket is full with uniform bins.
void load(SessionFixture& session, const Stage stage, const unsigned skewed) {
  using Spec = SessionFixture::Spec;
  std::mt19937 random(7); // the same input for every schedule
  for (unsigned bucket = 0; bucket < TightLayout::bucket_count; ++bucket) {
    const unsigned count = bucket == 0 ? skewed : TightLayout::bucket_slot_capacity;
    const unsigned bins = bucket == 0 ? 512 : TightLayout::local_bins;
    session.bucket_counts_[input_round(stage)][bucket] = count;
    for (unsigned slot = 0; slot < count; ++slot) {
      const std::size_t at = mom_equihash::slot_position<TightLayout>(bucket, slot);
      if (stage == Stage::split) {
        auto& head = session.round1_heads_.items[at];
        auto& tail = session.round1_tails_.items[at];
        do {
          for (std::uint32_t& word : head.words) word = random();
          tail = random();
        } while (mom_equihash::split_record_bin<Spec, SessionFixture::Round1Record>(head, &tail, 0) >= bins);
      } else if (stage == Stage::later) {
        auto& record = session.round2_.items[at];
        do {
          for (std::uint32_t& word : record.words) word = random();
        } while (TightLayout::local_bin(mom_equihash::load_bucket_field(record, bucket, 0)) >= bins);
      } else {
        // Four distinct final fields, so many same-bin pairs are roots.
        const std::uint32_t fields[2]{static_cast<std::uint32_t>(random() % bins),
                                      static_cast<std::uint32_t>(random() % 4)};
        const std::uint32_t left = random(), right = random();
        mom_equihash::store_collision<Spec, 2>(session.round4_.items[at], fields, left, right);
      }
    }
  }
}

template <typename Record> void collect(std::vector<std::vector<std::uint32_t>>& out, const Record& record) {
  out.emplace_back(std::begin(record.words), std::end(record.words));
}

struct Outcome {
  std::array<std::uint32_t, 5> overflow{};
  std::vector<std::vector<std::uint32_t>> records; // every stored output record or root, sorted
  std::size_t local_bytes = 0;
  bool sub_group_scans = false, admitted = false;
  mom_zhash::RunReport report;
};

// One stage on SM `sm`, flat unless `partitioned`, as Session::run admits it.
Outcome solve(const int sm, const bool partitioned, const Stage stage, const unsigned skewed) {
  const auto session = std::make_unique<SessionFixture>();
  session->cuda_partition_ = partitioned;
  session->cuda_partition_plan_ = SessionFixture::cuda_partition_plan(sm);
  load(*session, stage, skewed);
  if (stage == Stage::split)
    session->submit_split_round<SessionFixture::Round1Record, SessionFixture::Round2Record, TightLayout, 4>(
        session->round1_heads_, session->round1_tails_, session->round2_.get());
  else if (stage == Stage::later)
    session->submit_later_round(session->round2_.get(), session->round3_.get());
  else
    session->submit_zero_root_round();

  Outcome outcome;
  outcome.local_bytes = host::launch_local_bytes;
  outcome.sub_group_scans = host::launch_scans != 0;
  std::copy_n(session->overflow_counts_, 5, outcome.overflow.begin());
  if (stage == Stage::zero_root) {
    for (unsigned root = 0; root < std::min(session->zero_root_count_[0], SessionFixture::Layout::max_candidate_roots);
         ++root)
      collect(outcome.records, session->candidate_roots_.items[root]);
  } else {
    const unsigned round = input_round(stage) + 1;
    for (unsigned bucket = 0; bucket < TightLayout::bucket_count; ++bucket)
      for (unsigned slot = 0; slot < std::min(session->counts_[round][bucket], TightLayout::bucket_slot_capacity);
           ++slot) {
        const std::size_t at = mom_equihash::slot_position<TightLayout>(bucket, slot);
        if (stage == Stage::split) collect(outcome.records, session->round2_.items[at]);
        else collect(outcome.records, session->round3_.items[at]);
      }
  }
  std::sort(outcome.records.begin(), outcome.records.end());
  outcome.report.overflow_counts = outcome.overflow;
  outcome.report.zero_root_count = session->zero_root_count_[0];
  session->lifecycle_.begin();
  outcome.admitted = session->admit(outcome.report);
  return outcome;
}

void check(const Stage stage) {
  struct Arm {
    int sm;
    CudaPartitionPlan plan;
  };
  // A range of every partitioned plan that runs in this stage holds `fits` records; four_range_slots + 1 overflows all.
  const unsigned fits = stage == Stage::zero_root ? four_range_slots : eight_range_slots;
  for (const unsigned skewed : {fits, four_range_slots + 1}) {
    // Session<> on SM 7.0, as State::run retries a capacity overflow: it never enables partitioned rounds.
    const Outcome flat = solve(70, false, stage, skewed);
    require(flat.admitted && flat.overflow == std::array<std::uint32_t, 5>{} && !flat.records.empty() &&
                flat.local_bytes == TightLayout::local_memory_bytes && !flat.sub_group_scans,
            "the flat retry did not run unbounded");
    for (const Arm arm : {Arm{75, CudaPartitionPlan::plain}, Arm{61, CudaPartitionPlan::non_coherent},
                          Arm{70, CudaPartitionPlan::cached}}) {
      const bool ranges = stage != Stage::zero_root || arm.plan != CudaPartitionPlan::plain;
      const bool cached = arm.plan == CudaPartitionPlan::cached && stage != Stage::zero_root;
      const Outcome outcome = solve(arm.sm, true, stage, skewed);
      constexpr std::size_t cached_bytes = SessionFixture::cached_local_bytes<SessionFixture::cached_partitions()>();
      require(outcome.local_bytes == (!ranges ? TightLayout::local_memory_bytes
                                      : cached ? cached_bytes
                                               : mom_equihash::cached_collision_local_bytes<TightLayout, 4, 0>),
              "a plan launched another kernel shape");
      require(outcome.sub_group_scans == (arm.plan == CudaPartitionPlan::cached),
              "only the cached plan reserves selected slots per sub-group");
      if (!ranges || skewed <= fits) {
        require(outcome.admitted && outcome.overflow == flat.overflow && outcome.records == flat.records,
                "a partitioned plan disagreed with the flat schedule");
        continue;
      }
      std::array<std::uint32_t, 5> one_range{};
      one_range[overflow_round(stage)] = 1;
      require(outcome.overflow == one_range, "a full range was not counted once in its round's overflow counter");
      require(!outcome.admitted && outcome.report.status == mom_zhash::SessionStatus::capacity_overflow &&
                  outcome.report.error == std::string("collision bucket arena overflow"),
              "a range overflow was not a capacity overflow");
    }
  }
}
} // namespace

int main() {
  alarm(300); // a lane that skips a barrier or collective would otherwise hang the suite
  check(Stage::split);
  check(Stage::later);
  check(Stage::zero_root);
  std::puts("ZHash CUDA partition plans: PASS");
}
