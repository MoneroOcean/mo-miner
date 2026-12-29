#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
// The recurrence as a runtime-compiled HIP kernel (hip-recurrence-kernel.inc), built without LLVM's post-RA scheduler
// and cached on disk per source, options and HIP version, on the targets of mom::amd::prefers_cn_gpu_hip_recurrence.
// Other HIP targets keep the SYCL recurrence, and so do those when HIPRTC is missing or MOM_CN_GPU_HIP_RECURRENCE=0
// (diagnostic).
struct CnGpuHipRecurrence {
  mom::HipModule module;
  bool checked = false;

  bool ensure(sycl::queue& queue) {
    if (checked) return static_cast<bool>(module);
    checked = true;
    if (!mom_is_hip(queue.get_device()) || !mom_env_flag("MOM_CN_GPU_HIP_RECURRENCE").value_or(true)) return false;
    std::string architecture;
    if (!mom::hip_queue_architecture(queue, architecture, nullptr) ||
        !mom::amd::prefers_cn_gpu_hip_recurrence(architecture))
      return false;
    hipDevice_t device = -1;
    mom::hip_queue_device(queue, device);
    module.set_device(device);
    mom::HiprtcApi& rtc = mom::HiprtcApi::instance();
    if (!module.activate()) return false;
    const std::string source = "#define CN_MEMORY4 " + std::to_string(CN_MEMORY4) + "u\n#define CN_GPU_ITER " +
                               std::to_string(CN_GPU_ITER) + "u\n#define CN_GPU_MASK " + std::to_string(CN_GPU_MASK) +
                               "u\n" +
#include "hip-recurrence-kernel.inc"
        ;
    // Post-RA scheduling reorders the recurrence's dependent FP32 stream into more stall cycles: RX 9060 XT 3.40 KH/s
    // without it against 3.26 with it (the SYCL recurrence's rate). Contraction stays off for the reference rounding.
    const std::vector<std::string> options{"-ffp-contract=off", "-mllvm", "--disable-post-ra"};
    std::string key = source + '\0' + architecture + '\0' + std::to_string(HIP_VERSION);
    for (const auto& option : options) key += '\0' + option;
    char name[64];
    std::snprintf(name, sizeof(name), "cn-gpu-recurrence-%016llx.co",
                  static_cast<unsigned long long>(mom::jit_cache::hash(key)));
    const auto cache_path = mom::jit_cache::file(name);
    const auto load = [&](const char* image) { return module.load(image, "cn_gpu_recurrence"); };
    if (mom::jit_cache::load(cache_path, load)) return true;
    if (!rtc.available()) return false;
    const auto code = mom::compileHipKernel(rtc, source.c_str(), "cn-gpu-recurrence.hip", architecture.c_str(),
                                            "cn/gpu", true, options);
    if (code.empty() || !load(code.data())) return false;
    mom::jit_cache::write(cache_path, code);
    return true;
  }

  // One 32-lane workgroup per two hashes of the padded batch.
  bool launch(const uint32_t* spads4, int32_t* lpads4, const unsigned batch_eff, hipStream_t stream) const {
    void* s = const_cast<uint32_t*>(spads4);
    void* p = lpads4;
    void* args[] = {&s, &p};
    return module.launch(batch_eff / 2, 32, stream, args);
  }
};
#endif
