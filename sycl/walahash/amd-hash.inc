namespace {

struct WalaHashAmdHash {
  mom::HipModule module;
  bool checked = false;

  // Compile the whole-hash kernel (hip-hash.inc) for gfx12 or gfx11 int8 WMMA in the owning SYCL context. Without it
  // these GPUs keep the prehash, the WMMA mix of amd-wmma.inc and the finalize; HIP GPUs without int8 WMMA keep the
  // fixed-hash fused SYCL kernel.
  bool ensure(sycl::queue& queue) {
    if (!mom_is_hip(queue.get_device())) return false;
    if (checked) return static_cast<bool>(module);
    hipDevice_t device = -1;
    mom::hip_queue_device(queue, device);
    module.set_device(device);
    checked = true;
    if (!module.activate()) return false;
    hipDeviceProp_t properties{};
    mom::HiprtcApi& rtc = mom::HiprtcApi::instance();
    if (hipGetDeviceProperties(&properties, device) != hipSuccess || !rtc.available()) return false;
    const bool gfx11 = mom::amd::has_gfx11_int8_wmma(properties.gcnArchName);
    if (!gfx11 && !mom::amd::has_gfx12_int8_wmma(properties.gcnArchName)) return false;
    // gfx12 compiles the text as it is; gfx11 selects its operand layout.
    const std::string source = std::string(gfx11 ? "#define WALAHASH_GFX11 1\n" : "") +
#include "hip-hash.inc"
        ;
    const auto code =
        mom::compileHipKernel(rtc, source.c_str(), "walahash-hip.hip", properties.gcnArchName, "WalaHash");
    return !code.empty() && module.load(code.data(), "walahash_hip");
  }

  // Hash the padded 32-nonce waves starting at `first`; padding nonces may report hits too (the host drops them).
  bool launch(const int8_t* a, const Blake3Cv& cv, const uint8_t* input, const uint8_t* target, PowHits<>* hits,
              const uint64_t first, const unsigned padded, const bool is_test, hipStream_t stream) {
    struct {
      uint32_t cv[8], tail[2];
    } job;
    std::memcpy(job.cv, cv.words, sizeof(job.cv));
    job.tail[0] = load32_le_dev(input + 64);
    job.tail[1] = load32_le_dev(input + 68);
    void* aa = const_cast<int8_t*>(a);
    void* tt = const_cast<uint8_t*>(target);
    void* cc = &hits->count;
    void* nn = hits->nonce;
    void* ww = hits->hash;
    unsigned long long f = first;
    unsigned p = padded, mx = GPU_MAX_HITS;
    int test = is_test;
    void* args[] = {&aa, &job, &tt, &cc, &nn, &ww, &f, &p, &mx, &test};
    constexpr unsigned threads = 256;
    const unsigned blocks = (padded + threads - 1) / threads;
    return module.launch(blocks, threads, stream, args);
  }
};

class WalaHashAmdDone;

// Launch the runtime-compiled WalaHash kernel on the caller's stream. SYCL does not track work submitted inside a
// custom operation, so the returned event is an empty SYCL kernel queued behind it on the same in-order stream: waiting
// for it retires the native kernel before the caller reads the hits.
static sycl::event walahash_amd_search(sycl::queue& queue, WalaHashAmdHash& hip, const int8_t* matrix,
                                       const Blake3Cv& cv, const uint8_t* header, const uint8_t* target,
                                       PowHits<>* hits, const uint64_t first, const unsigned padded,
                                       const bool is_test) {
  uint8_t input[72];
  std::memcpy(input, header, sizeof(input));
  queue.AdaptiveCpp_enqueue_custom_operation([=, &hip](sycl::interop_handle& handle) {
    if (!hip.launch(matrix, cv, input, target, hits, first, padded, is_test,
                    handle.get_native_queue<sycl::backend::hip>()))
      throw std::string("WalaHash HIP kernel launch failed");
  });
  return queue.single_task<WalaHashAmdDone>([] {});
}

} // namespace
