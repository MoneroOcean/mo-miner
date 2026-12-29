// Compile the maintained signature/host dispatch, replacing only GPU execution with observation.
#define MOM_TEST_CUSTOM_DEVICE
#define MOM_TEST_CUSTOM_QUEUE
#include "sycl-profile.h"
#include "fault-harness.h"

#include "proof-axis.h"

using namespace mom_pearlhash;

namespace sycl {
struct device {
  backend value;
  backend get_backend() const { return value; }
};
struct queue {
  device value;
  device get_device() const { return value; }
};
} // namespace sycl
inline bool mom_is_hip(sycl::device device) { return device.value == sycl::backend::hip; }
struct Buffers {
  ProofAxis proof_rows, proof_cols;
};
constexpr int pearlhash_portable_er = 4, pearlhash_portable_ec = 4;
static int actual_rows = 0, actual_cols = 0;
#include "signature.inc"
static void search_t(sycl::queue&, const Buffers&, uint32_t, int, int, int, int, bool) {
  actual_rows = Rows;
  actual_cols = Cols;
}
#include "dispatch.inc"

static void run() {
  constexpr auto cuda_backend = profile::adaptiveCuda ? sycl::backend::cuda : sycl::backend::ext_oneapi_cuda;
  sycl::queue hip{{sycl::backend::hip}}, cuda{{cuda_backend}}, other{{sycl::backend::other}};
  const Buffers square{kSquareAxis, kSquareAxis}, compact{kCompactRows, kCompactCols},
      lanes{kAmdLaneRows, kAmdLaneCols};
  for (const Buffers* geometry : {&square, &compact, &lanes}) {
    for (auto* queue : {&hip, &cuda, &other}) {
      search(*queue, *geometry, 0, 256, 256, 2048, 128, true);
#if defined(MOM_SYCL_HAS_HIP)
      const bool selected_hip = mom_is_hip(queue->get_device());
#else
      const bool selected_hip = false;
#endif
      // The compact CUDA tile and the AMD lane tile are selected by their exact opening patterns;
      // every other pattern keeps the 16x16 work-group tiling.
      const bool compact_tile = profile::hasCuda && geometry == &compact;
      const bool lane_tile = !compact_tile && selected_hip && geometry == &lanes;
      const int rows = compact_tile ? 24 : lane_tile ? 52 : 16, cols = compact_tile ? 8 : lane_tile ? 4 : 16;
      require(actual_rows == rows && actual_cols == cols, "Backend dispatch lost the proof geometry");
    }
  }
}

int main() { return run_checked_main(run); }
