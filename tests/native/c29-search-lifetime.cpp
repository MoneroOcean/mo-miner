#include <condition_variable>
#include <future>
#include <map>
#include <mutex>
#include <thread>
#include "fault-harness.h"

static std::mutex control_mutex;
static std::condition_variable control_cv;
static bool worker_started, allow_body_finish, after_guard, allow_tail_finish, cleanup_started, cleanup_finished;

// Publish each transition under the same mutex as its predicate. For the two releases the worker must still be joined.
static void signal(bool& flag, const char* premature = nullptr) {
  {
    std::lock_guard lock(control_mutex);
    if (premature) require(!cleanup_finished, premature);
    flag = true;
  }
  control_cv.notify_all();
}

static void wait_for(const bool& flag) {
  std::unique_lock lock(control_mutex);
  control_cv.wait(lock, [&] { return flag; });
}

#include "cycle.inc"
#include "result-state.inc"
#include "guard.inc"

// The production destructor drains the queue through the noexcept cleanup boundary first.
using test::sycl_cleanup_noexcept;

struct C29State {
  std::shared_ptr<C29ResultState> result_state = std::make_shared<C29ResultState>();
  std::vector<std::future<void>> search_futures;
  sycl::queue queue;
  std::optional<sycl::queue> publish_queue = sycl::queue{};

  ~C29State() {
    signal(cleanup_started);
#include "drain.inc"
  }
};

static void start_blocked_search(C29State& state) {
  const std::shared_ptr<C29ResultState> result_state = state.result_state;
  C29SearchCompletionGuard completion_guard(result_state, 17);
  auto search =
      std::async(std::launch::async, [result_state, completion_guard = std::move(completion_guard)]() mutable {
    {
#include "local-guard.inc"
      signal(worker_started);
      wait_for(allow_body_finish);
    }

    // Retiring the guard precedes this callable's return. State cleanup must still join the
    // future instead of treating an empty running-search map as an exited OS thread.
    signal(after_guard);
    wait_for(allow_tail_finish);
  });
  state.search_futures.push_back(std::move(search));
}

int main() {
  return run_checked_test("PASS actual-source C29 search lifetime", [] {
    auto state = std::make_unique<C29State>();
    const std::shared_ptr<C29ResultState> result_state = state->result_state;
    start_blocked_search(*state);
    wait_for(worker_started);
    {
      std::lock_guard lock(result_state->mutex);
      require(result_state->running_searches.at(17) == 1, "search was not registered");
    }

    std::thread cleanup([&state] {
      state.reset();
      signal(cleanup_finished);
    });
    wait_for(cleanup_started);
    signal(allow_body_finish, "cleanup passed the completion wait too early");
    wait_for(after_guard);
    {
      std::lock_guard lock(result_state->mutex);
      require(result_state->running_searches.empty(), "callable-local completion guard did not retire the search");
    }
    signal(allow_tail_finish, "cleanup treated the running count as thread exit");
    cleanup.join();

    {
      std::lock_guard lock(result_state->mutex);
      require(result_state->running_searches.empty(), "cleanup left a running search");
    }
  }, "FAIL ");
}
