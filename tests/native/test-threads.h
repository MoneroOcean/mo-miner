#pragma once

#include "test-common.h"
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>

namespace test {
// Oversubscribed host groups should sleep between phases. A lane can leave permanently
// after its last shuffle. Its arrival still counts toward the phase in progress.
class Barrier {
  std::mutex mutex;
  std::condition_variable ready;
  unsigned lanes, remaining, phase = 0;

  void arrive(bool drop) {
    std::unique_lock lock(mutex);
    if (drop) --lanes;
    if (--remaining == 0) {
      remaining = lanes;
      ++phase;
      ready.notify_all();
    } else if (!drop) ready.wait(lock, [this, current = phase] { return phase != current; });
  }

public:
  explicit Barrier(unsigned size) : lanes(size), remaining(size) {}
  void arrive_and_wait() { arrive(false); }
  void arrive_and_drop() { arrive(true); }
};

// Use real threads for synchronized groups. Each lane must be able to reach a barrier independently.
template <typename Fn> void run_threads(unsigned count, Fn&& run) {
  std::vector<std::thread> lanes;
  lanes.reserve(count);
  for (unsigned lane = 0; lane < count; ++lane) lanes.emplace_back(run, lane);
  for (auto& lane : lanes) lane.join();
}

// Start a distinct worker for each index. Join all workers and surface their exceptions on the caller.
template <typename Fn> void parallel(unsigned count, Fn&& work) {
  std::vector<std::future<void>> workers;
  workers.reserve(count);
  for (unsigned i = 0; i < count; ++i) workers.push_back(std::async(std::launch::async, work, i));
  for (auto& worker : workers) worker.get();
}
} // namespace test
