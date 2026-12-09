// Per-device monolithic/staged search resources; callers hold State::mutex.
class SearchKernel;
void nexapow_test_sha256d_49(sycl::queue&, const uint8_t[49], uint8_t[32]);
class State {
public:
  sycl::device device;
  sycl::queue queue;
  UsmPtr<uint8_t> header, extranonce, target;
  UsmPtr<GeneratorWindow> generator;
  UsmPtr<Result> result;
  NexaPowSyclSearch portable;
  bool staged_logged = false, staged_failure_logged = false;
  std::mutex mutex;

  // Create the in-order device owner; sycl_set_compile_options() supplies CUDA build options.
  explicit State(const std::string& dev) : device(get_dev(dev)), queue(device, sycl::property::queue::in_order{}) {
    if (!mom_has_usm_device(device)) throw std::string("nexapow requires SYCL device USM");
  }

  // Allocate the small monolithic-search work buffers lazily. `result` is allocated last, so a
  // partial allocation is retried on the next call.
  void init_portable() {
    if (result) return;
    const char* const failure = "Can't allocate nexapow buffers";
    header = mom_usm_alloc<uint8_t>(queue, 32, false, failure);
    extranonce = mom_usm_alloc<uint8_t>(queue, 8, false, failure);
    target = mom_usm_alloc<uint8_t>(queue, 32, false, failure);
    generator = mom_usm_alloc<GeneratorWindow>(queue, 32, false, failure);
    sycl_wait_and_throw(queue.memcpy(generator, kGeneratorWindow8, sizeof(kGeneratorWindow8)), device);
    result = mom_usm_alloc<Result>(queue, 1, false, failure);
  }

  // Drain accepted work before the staged search and the members release their allocations.
  ~State() {
    sycl_cleanup_noexcept("nexapow wait", [&] { queue.wait_and_throw(); });
    portable.release(queue);
  }
};
