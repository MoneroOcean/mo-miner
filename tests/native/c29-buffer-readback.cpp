#include "transfer-queue.h"

void sycl::queue::secondary_fault() const { throw std::string("secondary cleanup error"); }

#include "mom_env_flag.inc" // the production on/off switch parser (sycl/lib-internal.h)
#include "cleanup.inc"
static void sycl_wait_and_throw(sycl::event event, sycl::device) { event.wait_and_throw(); }
#include "readback.inc"

int main() {
  for (bool submit_error : {false, true})
    for (bool cleanup_error : {false, true}) {
      sycl::queue queue;
      queue.fail_submit = submit_error;
      queue.secondary = cleanup_error;
      queue.primary = std::make_exception_ptr(std::runtime_error("accepted copy submission error"));
      const std::uint32_t input[2]{17, 23};
      std::uint32_t output[2]{};
      const auto caught = capture_exception([&] { c29_read_buffer(queue, input, output, 2); });
      if (queue.pending || queue.drains != unsigned(submit_error) ||
          (submit_error ? caught != queue.primary : bool(caught)) || output[0] != 17 || output[1] != 23)
        return test::failure("FAIL C29 accepted readback outlived its caller\n");
    }
  std::puts("PASS actual-source C29 accepted readback lifetime");
}
