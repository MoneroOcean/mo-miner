// Per-device monolithic/staged search resources; callers hold State::mutex.
class SearchKernel;
void nexapow_test_sha256d_49(sycl::queue&, const uint8_t[49], uint8_t[32]);
struct State : MomInOrderState {
  UsmPtr<uint8_t> header, extranonce, target;
  UsmPtr<GeneratorWindow> generator;
  UsmPtr<Result> result;
  NexaPowSyclSearch portable;
  bool staged_failure_logged = false;

  explicit State(const std::string& dev) : MomInOrderState(dev) {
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
    sycl_wait_and_throw(queue.memcpy(generator, np_generator_table(), sizeof(GeneratorTable)), device);
    result = mom_usm_alloc<Result>(queue, 1, false, failure);
  }

  // Drain accepted work before the staged search and the members release their allocations.
  ~State() {
    drainForCleanup("nexapow wait");
    portable.release(queue);
  }
};
