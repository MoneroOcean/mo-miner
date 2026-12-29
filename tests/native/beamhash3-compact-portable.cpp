// Drive the extracted production beam_compact_enabled() across devices and overrides. The portable
// worker does not compile BeamHash3's compact kernels, so it must never select compact arenas.
#define MOM_TEST_CUSTOM_DEVICE
#include "fault-harness.h"

namespace sycl {
struct device {
  bool cuda, hip, level_zero;
};
} // namespace sycl

inline bool mom_is_cuda(const sycl::device& device) { return device.cuda; }
inline bool mom_is_hip(const sycl::device& device) { return device.hip; }
inline bool sycl_is_level_zero_gpu(const sycl::device& device) { return device.level_zero; }

#include "mom_env_flag.inc"

#define MOM_BEAMHASH3_COMPACT_ONLY
#include "../../sycl/beamhash3/workgroup-policy.h"

int main() {
  const sycl::device devices[] = {
      {false, false, false}, {true, false, false}, {false, true, false}, {false, false, true}};
  const char* const settings[] = {nullptr, "1", "on", "0"};
  unsigned enabled = 0;
  for (const char* setting : settings) {
    if (setting) setenv("MOM_BEAMHASH3_COMPACT", setting, 1);
    else unsetenv("MOM_BEAMHASH3_COMPACT");
    for (const auto& device : devices) enabled += beam_compact_enabled(device);
  }
  std::printf("beam compact enabled=%u\n", enabled);
}
