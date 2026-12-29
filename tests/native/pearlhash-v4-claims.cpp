// Host regression for the PearlHash V4 claim queue: the production claim_stale(), submit() and take_claims() members
// run on a stand-in of DeviceState's replay fields, so the backlog bound, the per-call seed and the purge of stale
// claims at a job change or a moved target are checked without a GPU.
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

#include "fault-pearlhash-claim.h"
#include "pearlhash-host.h"
#include "../../sycl/pearlhash/v4.h"
#include "../../sycl/pearlhash/v4-host.inc"

using namespace pearlhash_v4;

constexpr int kPearlhashWinners = 64;
constexpr size_t kMaxQueuedWinners = 256;
struct Context {
  uint64_t generation = 0;
};
struct Collected {
  std::shared_ptr<const Context> ctx;
  uint32_t seed = 0;
  std::vector<std::array<uint32_t, 2>> tiles;
  std::vector<Hash> jackpots;
};
struct ReadyClaim {
  uint64_t generation;
  uint32_t seed;
  PearlHashClaim claim;
};

struct Queue {
  std::shared_ptr<const Context> ctx = std::make_shared<Context>();
  std::mutex replay_mutex;
  std::condition_variable replay_wake;
  std::deque<Collected> queued;
  std::deque<ReadyClaim> ready;
  size_t queued_winners = 0;
  std::string failure;
  std::vector<std::thread> workers;
  uint64_t dropped_cap = 0, dropped_backlog = 0, dropped_stale = 0;
  void replay_loop() {}
#include "pearlhash_v4_claims.inc"
  ~Queue() {
    for (auto& worker : workers) worker.join();
  }
};

static ReadyClaim claim(const uint32_t seed, const uint64_t generation = 0, const uint8_t jackpot = 0) {
  ReadyClaim c{generation, seed, {}};
  std::memset(c.claim.jackpot, jackpot, 32); // 0 wins under any bound
  return c;
}

// One collected attempt of the queue's current job with `tiles` winners.
static Collected attempt(const Queue& q, const size_t tiles, std::shared_ptr<const Context> ctx = nullptr) {
  Collected c;
  c.ctx = ctx ? ctx : q.ctx;
  c.tiles.resize(tiles);
  c.jackpots.resize(tiles);
  return c;
}

static std::shared_ptr<const Context> generation(const uint64_t value) {
  return std::make_shared<Context>(Context{value});
}

int main() {
  uint8_t bound[32], harder[32]{};
  std::memset(bound, 0xff, sizeof bound);
  PearlHashClaim out[kPearlhashWinners];

  // Replayed claims count against the backlog: a full ready queue of live claims leaves no room for another attempt.
  {
    Queue q;
    q.ready.assign(kMaxQueuedWinners, claim(5));
    q.submit(attempt(q, 10), bound);
    assert(q.queued.empty() && q.dropped_backlog == 10 && q.ready.size() == kMaxQueuedWinners);
  }
  // A job change: 256 ready claims of generation 1 and one winner of generation 2. The stale claims give up their
  // room, the live winner is queued.
  {
    Queue q;
    q.ctx = generation(1);
    q.ready.assign(kMaxQueuedWinners, claim(5, 1));
    q.ctx = generation(2);
    q.submit(attempt(q, 1), bound);
    assert(q.queued.size() == 1 && q.queued_winners == 1 && q.ready.empty());
    assert(q.dropped_stale == kMaxQueuedWinners && q.dropped_backlog == 0);
  }
  // Attempts of a replaced job that wait for the replay are dropped too, and live ones keep their place.
  {
    Queue q;
    q.ctx = generation(1);
    q.queued.push_back(attempt(q, 200));
    q.queued_winners = 200;
    const auto live = generation(2);
    q.queued.push_back(attempt(q, 50, live));
    q.queued_winners += 50;
    q.ctx = live;
    q.submit(attempt(q, 100), bound);
    assert(q.queued.size() == 2 && q.queued_winners == 150 && q.dropped_stale == 200 && q.dropped_backlog == 0);
  }
  // A moved target: ready claims that the new bound no longer admits are dropped before the room is counted.
  {
    Queue q;
    q.ready.assign(kMaxQueuedWinners, claim(5, 0, 0xff));
    q.ready.push_back(claim(6));
    q.submit(attempt(q, 3), harder);
    assert(q.queued.size() == 1 && q.queued_winners == 3 && q.ready.size() == 1 && q.ready.front().seed == 6);
    assert(q.dropped_stale == kMaxQueuedWinners && q.dropped_backlog == 0);
  }
  // A moved target on the same job: queued winners that the new bound misses leave the replay queue and give up their
  // room to a live winner.
  {
    Queue q;
    Collected missed = attempt(q, kMaxQueuedWinners);
    for (Hash& jackpot : missed.jackpots) jackpot.fill(0xff);
    q.queued.push_back(std::move(missed));
    q.queued_winners = kMaxQueuedWinners;
    q.submit(attempt(q, 1), harder);
    assert(q.queued.size() == 1 && q.queued_winners == 1 && q.queued.front().tiles.size() == 1);
    assert(q.dropped_stale == kMaxQueuedWinners && q.dropped_backlog == 0);
  }
  // The incoming attempt's missed winners go before the room cut, so its live winner keeps the last slot.
  {
    Queue q;
    q.ready.assign(kMaxQueuedWinners - 1, claim(5));
    Collected pair = attempt(q, 2);
    pair.tiles[0] = {1, 1};
    pair.jackpots[0].fill(0xff);
    pair.tiles[1] = {2, 2};
    q.submit(std::move(pair), harder);
    assert(q.queued.size() == 1 && q.queued_winners == 1 && q.queued.front().tiles.front()[0] == 2);
    assert(q.dropped_stale == 1 && q.dropped_backlog == 0);
  }
  // One call reports one attempt's claims, so every result carries its own seed.
  {
    Queue q;
    for (const uint32_t seed : {5u, 5u, 9u}) q.ready.push_back(claim(seed));
    uint32_t seed = 0;
    assert(q.take_claims(bound, out, kPearlhashWinners, &seed) == 2 && seed == 5);
    assert(q.take_claims(bound, out, kPearlhashWinners, &seed) == 1 && seed == 9);
    assert(q.ready.empty() && !q.dropped_stale);
  }
  std::printf("PearlHash V4 claims: bounded backlog, stale claims purged before the room check, one seed per call\n");
}
