// Exercise actual extracted producer/capability code under each compiler's preprocessor profile.
#include "test-check.h"
#include <numeric>
#include "../../sycl/pearlhash/layout-offsets.h"
static int8_t gv(uint32_t seed, uint32_t index, bool) { return static_cast<int8_t>((seed + index) % 64); }
template <bool PackedCuda>
static void produce(size_t index, int k, int rank, int8_t* ap, const int8_t* eal, const int32_t* earp1,
                    const int32_t* earp2, bool portable) {
  const std::array<size_t, 1> id{index};
  const uint32_t seed = 7;
  const bool positive_inputs = true;
#include "producer.inc"
}
namespace mom::nvidia {
inline int compute_capability(int) { return 120; }
inline bool has_int8_async_matrix(int) { return true; }
} // namespace mom::nvidia
struct State {
  struct Queue {
    int get_device() const { return 0; }
  } queue;
#include "tensor.inc"
};
static void check_route(const char* mode) {
  for (int x = -128; x <= 127; ++x) {
    const uint16_t bits = volta_half_bits(static_cast<int8_t>(x));
    test::require((bits >> 15) == (x < 0) && (bits & 0x7fff) == std::abs(x),
                  "Volta FP16 sign or subnormal significand mismatch");
  }
  const bool packed = !std::strcmp(mode, "packed"), portable = std::strcmp(mode, "tiled") != 0;
  constexpr int m = 64, k = 64, rank = 128;
  std::array<int8_t, m * k> actual{}, expected{};
  std::array<int8_t, m * rank> eal{};
  std::array<int32_t, k> first{}, second{};
  for (size_t i = 0; i < eal.size(); ++i) { eal[i] = static_cast<int8_t>(int(i % 7) - 3); }
  std::iota(first.begin(), first.end(), 0);
  std::iota(second.begin(), second.end(), 1);
  const auto producer = packed ? produce<true> : produce<false>;
  for (size_t i = 0; i < actual.size(); ++i) {
    producer(i, k, rank, actual.data(), eal.data(), first.data(), second.data(), portable);
    const size_t row = i / k, depth = i % k;
    size_t offset = i;
    if (packed) {
      offset = nvidia_vector128_offset<true>(row, depth, k);
    }
#if !defined(__NVPTX__) || (defined(MOM_SYCL_ADAPTIVECPP) && !defined(__CUDA_ARCH__))
    else if (!portable) {
      offset = ((row / 8) * (k / 32) + depth / 32) * 256 + (row % 8) * 32 + depth % 32;
    }
#endif
    expected[offset] = static_cast<int8_t>(gv(7, static_cast<uint32_t>(i), true) + eal[row * rank + first[depth]] -
                                           eal[row * rank + second[depth]]);
  }
  test::require(actual == expected, "A producer layout mismatch");
  test::require(State{}.cuda_tensor == bool(MOM_TEST_CUDA_TENSOR), "Uncompiled CUDA tensor route admitted");
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  return run_checked_test("Producer layout and compiler route passed", [&] { check_route(argv[1]); });
}
