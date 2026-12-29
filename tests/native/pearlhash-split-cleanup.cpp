#include "fault-harness.h"

struct Queue {
  bool pending = false, fault = false;
  unsigned waits = 0;
  void submit() {
    if (pending) throw std::logic_error("queue reused while pending");
    pending = true;
  }
  void wait_and_throw() {
    ++waits;
    pending = false;
    if (fault) throw std::runtime_error("queue cleanup failed");
  }
};
struct State {
  Queue queue, prep_queue;
};
using test::sycl_cleanup_noexcept;

static void dispatch(State& st, std::exception_ptr original, bool queue_fault, bool prep_fault) {
  auto& q = st.queue;
  q.fault = queue_fault;
  st.prep_queue.fault = prep_fault;
  q.submit();
  st.prep_queue.submit();
  try {
    std::rethrow_exception(original);
#include "catch.inc"
  }

  int main(int argc, char** argv) {
    if (argc != 3) return 2;
    return run_checked_test("PASS PearlHash split preparation cleanup", [&] {
      State st;
      const auto original = std::make_exception_ptr(std::runtime_error("original attempt failure"));
      const auto caught = capture_exception([&] { dispatch(st, original, argv[1][0] == '1', argv[2][0] == '1'); });
      require(caught == original, "cleanup replaced original exception");
      require(st.queue.waits == 1 && st.prep_queue.waits == 1, "both queue cleanups were not attempted");
      require(!st.prep_queue.pending, "preparation work survived cleanup");
      st.queue.fault = st.prep_queue.fault = false;
      require(!st.queue.pending && !st.prep_queue.pending, "pending work survived before retry");
      st.prep_queue.submit();
      st.prep_queue.wait_and_throw();
    }, "FAIL: ");
  }
