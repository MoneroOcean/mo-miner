namespace {

struct WalaHashAmdHash {
  hipModule_t module = nullptr;
  hipFunction_t kernel = nullptr;
  hipDevice_t device = -1;
  bool checked = false;

  // Compile the gfx12 whole-hash kernel (hip-hash.inc) in the owning SYCL context. gfx11 keeps the prehash, the
  // WMMA mix of amd-wmma.inc and the finalize; HIP GPUs without int8 WMMA keep the fixed-hash fused SYCL kernel.
  bool ensure(sycl::queue& queue) {
    if (!mom_is_hip(queue.get_device())) return false;
    if (checked) return kernel != nullptr;
    mom::hip_queue_device(queue, device);
    checked = true;
    if (hipSetDevice(device) != hipSuccess) return false;
    hipDeviceProp_t properties{};
    mom::HiprtcApi& rtc = mom::HiprtcApi::instance();
    if (hipGetDeviceProperties(&properties, device) != hipSuccess ||
        !mom::amd::has_gfx12_int8_wmma(properties.gcnArchName) || !rtc.available())
      return false;
    const std::string source(
#include "hip-hash.inc"
    );
    const auto code =
        mom::compileHipKernel(rtc, source.c_str(), "walahash-hip.hip", properties.gcnArchName, "WalaHash");
    return !code.empty() && hipModuleLoadData(&module, code.data()) == hipSuccess &&
           hipModuleGetFunction(&kernel, module, "walahash_hip") == hipSuccess;
  }

  // Hash the padded 32-nonce waves starting at `first`; padding nonces may report hits too (the host drops them).
  bool launch(const int8_t* a, const Blake3Cv& cv, const uint8_t* input, const uint8_t* target, PowHits<>* hits,
              const uint64_t first, const unsigned padded, const bool is_test, hipStream_t stream) {
    if (hipSetDevice(device) != hipSuccess) return false;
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
    return hipModuleLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr) == hipSuccess;
  }

  ~WalaHashAmdHash() {
    if (device >= 0) (void)hipSetDevice(device);
    if (module) (void)hipModuleUnload(module);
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
      throw std::string("WalaHash gfx12 kernel launch failed");
  });
  return queue.single_task<WalaHashAmdDone>([] {});
}

} // namespace
