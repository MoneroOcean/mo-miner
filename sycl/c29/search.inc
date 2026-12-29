// Walk the stateful 64-nonce SipHash block; callers apply the final-word XOR to its edges.
inline __attribute__((always_inline)) void siphash_fill_block(DeviceSipHash state, uint64_t base, uint64_t* output) {
  for (uint32_t offset = 0; offset < EDGE_BLOCK_SIZE; ++offset) output[offset] = state.hash<2, 4>(base + offset);
}

// Queue one graph's seeding and trimming. When the returned graph's `done` event completes, its trimmed edges are in
// `host_output` (or C29Buffers without host slots); finish_c29_graph() then hands them to the host cycle search.
static C29PendingGraph submit_c29_graph(const uint64_t seed_k0, const uint64_t seed_k1, const uint64_t seed_k2,
                                        const uint64_t seed_k3, const unsigned job_ref, const uint64_t nonce,
                                        const unsigned c29_proof_size, sycl::queue& compute_queue,
                                        C29Buffers& c29_buffers, C29HostOutput& host_output, const unsigned slot,
                                        sycl::queue* const publish_queue,
                                        [[maybe_unused]] const sycl::event* const publish_done,
                                        const uint32_t trim_rounds,
                                        const std::shared_ptr<C29ResultState>& result_state) {
  const sycl::device device = compute_queue.get_device();
  C29Profile profile(job_ref, nonce, c29_proof_size, device, trim_rounds);

#include "seed.inc"
  profile.mark("seed submitted");
#include "trim.inc"
  return C29PendingGraph{graph_done,  slot,  {seed_k0, seed_k1, seed_k2, seed_k3}, job_ref, nonce, std::move(profile),
                         C29SearchCompletionGuard(result_state, job_ref)};
}

// Wait for a submitted graph's trimmed edges and move them to an owned async cycle search. Without host slots each
// buffer copy is queued only after the graph retired and waited before its destination leaves scope; that copy would
// queue behind any later graph, so the caller must not have submitted one yet.
static void finish_c29_graph(C29PendingGraph& graph, const C29HostOutput& host_output, sycl::queue& compute_queue,
                             C29Buffers& c29_buffers, const sycl::device& device, const unsigned c29_proof_size,
                             const std::shared_ptr<C29ResultState>& result_state,
                             std::vector<std::future<void>>& search_futures) {
  C29Profile& profile = graph.profile;
  profile.mark("before tail wait");
  sycl_wait_and_throw(graph.done, device);
  profile.mark("tail ready");
  uint32_t trimmed_edge_count = 0;
  if (host_output.count) trimmed_edge_count = *host_output.count.get();
  else c29_read_buffer(compute_queue, c29_buffers.buffer_trimmed_edge_count.get(), &trimmed_edge_count, 1);
  trimmed_edge_count = sycl::min(trimmed_edge_count, c29_max_trimmed_edges(device));
#if defined(_WIN32) && defined(MOM_SYCL_HAS_HIP)
  c29_check_gpu_memory_placement();
#endif
  profile.mark("trimmed count ready");
  profile.print_events();
  std::vector<sycl::uint2> trimmed_edges(trimmed_edge_count);
  if (host_output.edges) std::copy_n(host_output.edges.get(), trimmed_edge_count, trimmed_edges.data());
  else c29_read_buffer(compute_queue, c29_buffers.buffer_trimmed_edges_u2.get(), trimmed_edges.data(), trimmed_edge_count);
  profile.mark("read trimmed edges");
  profile.finish(trimmed_edges);
  const uint64_t seed_k0 = graph.seed[0], seed_k1 = graph.seed[1], seed_k2 = graph.seed[2], seed_k3 = graph.seed[3];
  const unsigned job_ref = graph.job_ref;
  const uint64_t nonce = graph.nonce;
  // Move the retired graph to its owned async cycle search, freeing the GPU for the next graph
  // without copying the potentially multi-megabyte host handoff.
  try {
    // c29() holds C29State::mutex here; active futures remain owned until a later ready reap.
    for (auto it = search_futures.begin(); it != search_futures.end();) {
      if (it->wait_for(std::chrono::seconds(0)) == std::future_status::ready) it = search_futures.erase(it);
      else ++it;
    }
    C29SearchCompletionGuard completion_guard = std::move(graph.completion_guard);
    auto search = std::async(std::launch::async, [=, trimmed_edges = std::move(trimmed_edges),
                                                  completion_guard = std::move(completion_guard)]() mutable {
      // Move out of the future's callable before entering the body: implementations may retain
      // the callable after invocation, but the running-search count must end with this body.
      C29SearchCompletionGuard active_completion_guard = std::move(completion_guard);
      try {
        // Leaf-peel first: the trimmer leaves trees too deep for its rounds, and the search needs only the 2-core.
        std::unique_ptr<mom_c29::PeelScratch> scratch;
        {
          std::lock_guard<std::mutex> lock(result_state->mutex);
          if (!result_state->peel_scratch.empty()) {
            scratch = std::move(result_state->peel_scratch.back());
            result_state->peel_scratch.pop_back();
          }
        }
        if (!scratch) scratch = std::make_unique<mom_c29::PeelScratch>();
        const std::vector<sycl::uint2> core = mom_c29::peel_to_core(trimmed_edges, *scratch);
        {
          std::lock_guard<std::mutex> lock(result_state->mutex);
          result_state->peel_scratch.push_back(std::move(scratch));
        }
        const auto solutions = mom_c29::find_cycles(core, c29_proof_size);

        if (!solutions.empty()) {
          std::lock_guard<std::mutex> lock(result_state->mutex);
          if (result_state->active_job_ref == job_ref) {
            for (const auto& solution : solutions) {
              C29QueuedSolution queued_solution;
              queued_solution.edges = solution;
              queued_solution.seed[0] = seed_k0;
              queued_solution.seed[1] = seed_k1;
              queued_solution.seed[2] = seed_k2;
              queued_solution.seed[3] = seed_k3;
              queued_solution.job_ref = job_ref;
              queued_solution.nonce = nonce;
              result_state->solutions.push_back(std::move(queued_solution));
            }
          }
        }
      } catch (const std::exception& e) { printf("Error in solution search worker: %s\n", e.what()); } catch (...) {
        printf("Error in solution search worker: unknown exception\n");
      }
    });
    search_futures.push_back(std::move(search));
    profile.mark("cycle search launched");
  } catch (const std::exception& e) { printf("Error starting solution search worker: %s\n", e.what()); } catch (...) {
    printf("Error starting solution search worker: unknown exception\n");
  }
}
