// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

// The production C29State destructor (sycl/c29/state.inc) with the production cleanup helper: when the compute
// queue's wait throws, the publish queue, whose copies still write the host slots, must still be drained before the
// slots are freed.
#include "test-check.h"
#include <exception>
#include <optional>

#include "env_flag.inc"
#include "cleanup.inc"

static TestChecks require{"C29 teardown regression: "};

static int waits_compute, waits_publish;

struct FakeQueue {
  bool throws, publish;
  void wait_and_throw() {
    ++(publish ? waits_publish : waits_compute);
    if (throws) throw std::runtime_error("device lost");
  }
};

struct C29State {
  FakeQueue queue{false, false};
  std::optional<FakeQueue> publish_queue;
  std::vector<int> search_futures{1, 2};
#include "teardown.inc"
};

int main() {
  for (const bool compute_throws : {false, true})
    for (const bool has_publish : {false, true}) {
      waits_compute = waits_publish = 0;
      {
        C29State state;
        state.queue.throws = compute_throws;
        if (has_publish) state.publish_queue.emplace(FakeQueue{true, true});
      }
      require(waits_compute == 1, "compute queue drained once");
      require(waits_publish == (has_publish ? 1 : 0), "publish queue drained after a failed compute wait");
    }
  std::printf("C29 teardown: each queue is drained even when another queue's wait throws\n");
}
