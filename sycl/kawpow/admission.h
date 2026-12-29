#pragma once

#include "epoch.h"
#include <cstdint>
#include <string_view>

namespace mom_kawpow {

// Discovery admission of a ProgPoW variant: the dataset bytes it allocates and the card-class memory floor.
// KawPoW's DAG is 5.9 GiB at epoch 624 (December 2026) and grows 8 MiB per five-day epoch, so it needs more than a
// 6 GB card reports. FiroPoW's DAG is fixed at 6,736 MiB (6.58 GiB) since its terminal epoch 650 (height 1,205,100),
// so it needs an 8 GB card. The ProgPoW 0.9.2 coins use 2.02 GiB at epoch 131 (December 2026) and grow 8 MiB per
// 30000 blocks, about 0.14 GiB a year. MeowPoW's DAG is 10,400 MiB at epoch 293 (the bench height 2198438, December
// 2026; the light cache fits the reserve) and grows about 2 GiB a year. The 5 GiB allowance for EvrProgPoW is a
// discovery estimate.
struct ProgpowAdmission {
  uint64_t dataset_bytes, memory_floor;
};

constexpr ProgpowAdmission progpow_admission(const std::string_view algo) {
  constexpr uint64_t MiB = uint64_t{1} << 20, GiB = uint64_t{1} << 30;
  if (algo == "kawpow") return {5888 * MiB, 6 * GiB};
  if (algo == "firopow") return {6736 * MiB, 8 * GiB};
  if (algo == "meowpow") return {10400 * MiB, 6 * GiB};
  if (algo == "progpowz" || algo == "progpow") return {2304 * MiB, 3 * GiB};
  return {5 * GiB, 6 * GiB};
}

// Every live Firo job is past the terminal height, where the DAG stops growing. Its item count is the largest prime
// at most this sum, so the admitted size must cover the sum itself.
constexpr uint64_t FIROPOW_TERMINAL_ITEMS_BOUND =
    uint64_t{FIRO_FULL_DATASET_INIT_ITEMS} + uint64_t{FIROPOW_TERMINAL_EPOCH} * FIRO_FULL_DATASET_GROWTH_ITEMS;
static_assert(FIROPOW_TERMINAL_ITEMS_BOUND * 128 <= progpow_admission("firopow").dataset_bytes);

} // namespace mom_kawpow
