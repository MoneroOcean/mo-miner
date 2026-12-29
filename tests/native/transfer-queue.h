// A single accepted copy survives a failed submission, device query or event wait. Only an event wait or the
// production queue guard may finish it while the caller's storage is alive.
#pragma once

#define MOM_TEST_CUSTOM_EVENT
#define MOM_TEST_CUSTOM_QUEUE
#include "fault-harness.h"

namespace sycl {
#ifdef MOM_TEST_CUSTOM_DEVICE
struct device {
  bool is_gpu() const { return false; }
};
#endif

struct queue;
struct event {
  queue* owner;
  template <class T> info::event_command_status get_info() const { return info::event_command_status::complete; }
  void wait_and_throw() const;
};

struct queue {
  std::optional<PendingCopy> pending;
  unsigned copies = 0, drains = 0;
  bool fail_submit = false, secondary = false, owner_alive = true, premature = false;
  std::exception_ptr primary;
  unsigned waits = 0, queries = 0, fail_query = 0;
  bool fail_wait = false, triggered = false, trace = false;

  // Keep the compiler's actual argument order observable for the ASan negative controls.
  [[noreturn]] void fail(const char* boundary) {
    if (trace) {
      std::printf("%s order=%s copies=%u\n", boundary, pending ? "copy-first" : "query-first", copies);
      std::fflush(stdout);
    }
    triggered = true;
    std::rethrow_exception(primary);
  }

  event memcpy(void* destination, const void* source, std::size_t bytes) {
    if (pending) std::exit(91);
    ++copies;
    // Submission can fail after acceptance, before the caller receives its event.
    pending = PendingCopy{destination, source, bytes};
    if (fail_submit) std::rethrow_exception(primary);
    return {this};
  }

  device get_device() {
    if (++queries == fail_query) fail("QUERY");
    return {};
  }

  void retire() {
    if (!pending) return;
    // Report a tracked lifetime violation without accessing storage after its owner died.
    if (owner_alive) pending->complete();
    else premature = true;
    pending.reset();
  }

  void secondary_fault() const; // Each fixture models the cleanup error its own caller must suppress.
  void flush() {
    retire();
    if (secondary) secondary_fault();
  }
  void wait_and_throw() {
    ++drains;
    flush();
  }
};

inline void event::wait_and_throw() const {
  ++owner->waits;
  if (owner->fail_wait && !owner->triggered) owner->fail("WAIT");
  owner->retire();
}
} // namespace sycl
