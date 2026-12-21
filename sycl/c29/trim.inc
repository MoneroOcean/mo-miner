// Helper functions for 2-bit edge counters used in trimming phases
auto increment_2bit_counter = [](const uint32_t bucket_id, sycl::local_accessor<uint32_t, 1> counters,
                                 const uint32_t bitset_words) -> void {
  const uint32_t word_index = bucket_id >> 5;
  const uint8_t bit_index = bucket_id & 0x1F;
  const uint32_t bit_mask = 1u << bit_index;
  const uint32_t old_value = local_atomic_ref(counters[word_index]).fetch_or(bit_mask) & bit_mask;
  if (old_value > 0) local_atomic_ref(counters[word_index + bitset_words]).fetch_or(bit_mask);
};

auto read_2bit_counter = [](const uint32_t bucket_id, const sycl::local_accessor<uint32_t, 1>& counters,
                            const uint32_t bitset_words) -> bool {
  const uint32_t word_index = bucket_id >> 5;
  const uint8_t bit_index = bucket_id & 0x1F;
  const uint32_t bit_mask = 1u << bit_index;
  return (counters[word_index + bitset_words] & bit_mask) > 0;
};

// FluffyRound1: First trimming round using 2-bit counters to remove low-degree edges
const uint32_t initial_trim_threads = intel_gpu ? 1024u : COMPUTE_THREADS;
#ifdef MOM_C29_CUDA_PAIRS
const auto round1_kernel = [&]<bool Tiled>(sycl::handler& handler) {
#else
const sycl::event round1_event = compute_queue.submit([&](sycl::handler& handler) {
#endif
  sycl::accessor acc_a1{buffer_a1_u2, handler, sycl::read_only}, acc_a2{buffer_a2_u2, handler, sycl::read_only};
  sycl::accessor acc_b{buffer_b_u2, handler, sycl::write_only, sycl::no_init};
  sycl::accessor acc_i2{buffer_i2, handler, sycl::read_write}, acc_i1{buffer_i1, handler, sycl::read_write};
  const uint32_t initial_counter_words = 1u << (EDGE_BITS - initial_bucket_bits - 4);
  // Survivors are paired by destination bucket exactly as in seeding (see seed.inc). Only this
  // round: both edges of a pair share their source and destination buckets, so from the next round
  // on adjacent lanes would contend for one slot and half the survivors would leave unpaired.
  // Once counted, only the upper half of the 2-bit counters (degree >= 2) is read: the parking tags
  // take over the lower half (trim_bucket_count <= initial_counter_words / 2 at 12 bits) and only
  // the data words extend the array, to 48 KiB. That is the most AdaptiveCpp's CUDA backend reports
  // (sharedMemPerBlock) on SM 6.x and 7.0.
  sycl::local_accessor<uint32_t, 1> edge_counters{
      sycl::range<1>(initial_counter_words + (round1_parking ? trim_bucket_count : 0u)), handler};
  handler.parallel_for(sycl::nd_range<1>(sycl::range<1>(initial_bucket_count * initial_trim_threads),
                                         sycl::range<1>(initial_trim_threads)),
                       [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const uint32_t local_id = item.get_local_id(0);
    const uint32_t work_group_id = item.get_group(0);
    const bool is_source_1 = work_group_id < initial_a1_buckets;
    auto* const source_buffer = is_source_1 ? &acc_a1 : &acc_a2;
    const uint32_t read_group = is_source_1 ? work_group_id : work_group_id - initial_a1_buckets;
#if defined(MOM_C29_INTEL) || defined(MOM_C29_CUDA_PAIRS)
    // A tiled seed arena is read through the bucket's slots (see seed.inc).
    const uint32_t source_buckets = is_source_1 ? initial_a1_buckets : initial_bucket_count - initial_a1_buckets;
    const auto source_slot = [=](const uint32_t index) {
#ifdef MOM_C29_CUDA_PAIRS
      return Tiled ? c29_pair_slot(read_group, index, source_buckets, initial_bucket_edges)
                   : initial_bucket_edges * read_group + index;
#else
      return seed_tile_shift ? c29_tile_slot(read_group, index, source_buckets, seed_tile_shift)
                             : initial_bucket_edges * read_group + index;
#endif
    };
#endif

    for (uint32_t counter_index = local_id; counter_index < initial_counter_words;
         counter_index += initial_trim_threads)
      edge_counters[counter_index] = 0;
    // Store two swapped edges of destination bucket `bucket_id` (the second may be the zero edge).
    const auto store_pair = [&](const uint32_t bucket_id, const uint32_t v0, const uint32_t u0, const uint32_t v1,
                                const uint32_t u1) {
      const uint32_t bucket_index = c29_global_atomic(acc_i1, bucket_id * bucket_count_stride).fetch_add(2);
#ifdef MOM_C29_CUDA_PAIRS
      if (bucket_index + 1 >= trim_bucket_edges) return;
      const uint32_t index = Tiled ? c29_pair_slot(bucket_id, bucket_index, trim_bucket_count, trim_bucket_edges)
                                   : bucket_id * trim_bucket_edges + bucket_index;
      *reinterpret_cast<sycl::uint4*>(&acc_b[index]) = sycl::uint4(v0, u0, v1, u1);
#else
      if (bucket_index + 1 < trim_bucket_edges)
        *reinterpret_cast<sycl::uint4*>(&acc_b[bucket_id * trim_bucket_edges + bucket_index]) =
            sycl::uint4(v0, u0, v1, u1);
#endif
    };

    item.barrier(sycl::access::fence_space::local_space);

    const uint32_t edges_in_bucket = sycl::min(acc_i2[work_group_id * bucket_count_stride], initial_bucket_edges);
    const uint32_t processing_loops = (edges_in_bucket + initial_trim_threads - 1) / initial_trim_threads;

    // First pass: count edge occurrences to identify degree-2+ edges
    for (uint32_t loop_index = 0; loop_index < processing_loops; loop_index++) {
      const uint32_t edge_local_index = loop_index * initial_trim_threads + local_id;
      if (edge_local_index < edges_in_bucket) {
#if defined(MOM_C29_INTEL) || defined(MOM_C29_CUDA_PAIRS)
        const sycl::uint2 current_edge = (*source_buffer)[source_slot(edge_local_index)];
#else
        const sycl::uint2 current_edge = (*source_buffer)[initial_bucket_edges * read_group + edge_local_index];
#endif
        if (current_edge.x() || current_edge.y())
          increment_2bit_counter((current_edge.x() & EDGE_MASK) >> initial_bucket_bits, edge_counters,
                                 initial_counter_words / 2);
      }
    }

    item.barrier(sycl::access::fence_space::local_space);

    // Parking slot of destination bucket b: tag edge_counters[b], data edge_counters[initial_counter_words + b].
    if (round1_parking) {
      for (uint32_t bucket_id = local_id; bucket_id < trim_bucket_count; bucket_id += initial_trim_threads)
        edge_counters[bucket_id] = 0;
      item.barrier(sycl::access::fence_space::local_space);
    }

    // Second pass: write edges that appear multiple times (degree >= 2)
    for (uint32_t loop_index = 0; loop_index < processing_loops; loop_index++) {
      const uint32_t edge_local_index = loop_index * initial_trim_threads + local_id;
      bool keep = false;
      sycl::uint2 current_edge{0, 0};
      if (edge_local_index < edges_in_bucket) {
#if defined(MOM_C29_INTEL) || defined(MOM_C29_CUDA_PAIRS)
        current_edge = (*source_buffer)[source_slot(edge_local_index)];
#else
        current_edge = (*source_buffer)[initial_bucket_edges * read_group + edge_local_index];
#endif
        keep = (current_edge.x() || current_edge.y()) &&
               read_2bit_counter((current_edge.x() & EDGE_MASK) >> initial_bucket_bits, edge_counters,
                                 initial_counter_words / 2);
      }
      const uint32_t bucket_id = current_edge.y() & trim_bucket_mask;
      if (round1_parking) {
        uint32_t tag = 0, parked_v = 0;
        if (keep) {
          auto slot = local_atomic_ref(edge_counters[bucket_id]);
          tag = slot.exchange(0xffffffffu, sycl::memory_order::acquire);
          if (tag == 0) { // empty: park this edge (tag = u + 1, data = v)
            edge_counters[initial_counter_words + bucket_id] = current_edge.y();
            slot.exchange(current_edge.x() + 1, sycl::memory_order::release);
          } else if (tag != 0xffffffffu) { // take the parked edge
            parked_v = edge_counters[initial_counter_words + bucket_id];
            slot.exchange(0, sycl::memory_order::release);
          }
        }
        // Every lane of the sub-group releases its slot before any of them appends to buffer B. A lane that finds
        // its slot held does not wait but pads its edge with the zero edge, so a slot still held during another
        // lane's append costs B space: with the release in a branch beside the append, a Tesla V100 (SM 7.0) ran
        // the appends first, left 8.3% more slots than edges and overflowed B. With the barrier it leaves 4.9%
        // (RTX 5060 Ti: 3.4%). Every lane runs the same loop count, so all of them reach it.
        sycl::group_barrier(item.get_sub_group());
        if (keep && tag != 0)
          store_pair(bucket_id, current_edge.y(), current_edge.x(), parked_v,
                     tag == 0xffffffffu ? 0u : tag - 1);
      } else if (keep) {
        const uint32_t bucket_index =
            sycl::min(c29_global_atomic(acc_i1, bucket_id * bucket_count_stride).fetch_add(1), trim_bucket_edges - 1);
        acc_b[bucket_id * trim_bucket_edges + bucket_index] =
            sycl::uint2(current_edge.y(), current_edge.x()); // Swap edge direction
      }
    }

    if (round1_parking) {
      item.barrier(sycl::access::fence_space::local_space);
      for (uint32_t bucket_id = local_id; bucket_id < trim_bucket_count; bucket_id += initial_trim_threads) {
        const uint32_t tag = edge_counters[bucket_id];
        if (tag != 0) store_pair(bucket_id, edge_counters[initial_counter_words + bucket_id], tag - 1, 0, 0);
      }
    }

    if (local_id == 0) acc_i2[work_group_id * bucket_count_stride] = 0;
  });
#ifdef MOM_C29_CUDA_PAIRS
};
const sycl::event round1_event = compute_queue.submit([&](sycl::handler& handler) {
  if (tiled_pairs) round1_kernel.operator()<true>(handler);
  else round1_kernel.operator()<false>(handler);
#endif
});

profile.add_event("round1", round1_event);
profile.mark("round1 submitted");
c29_profile_fill("round1", profile, compute_queue, buffer_i1, trim_bucket_count, bucket_count_stride, trim_bucket_edges);

// FluffyRoundNON: Subsequent trimming rounds. A nonzero fold_multiplier counts degrees in a table an eighth of the
// size, indexed by a multiplicative hash of the node. Clearing the table is the fixed cost of a round, and all but the
// first rounds are nearly empty. Nodes that share a slot keep each other's edges for that round, so folding only trims
// less, never wrongly; the multiplier must be odd and differ from round to round, or two colliding leaves would keep
// each other alive for ever and trimming would stall.
#ifdef MOM_C29_CUDA_PAIRS
auto trim_round = [&]<bool Tiled = false>(sycl::queue& queue, sycl::buffer<sycl::uint2, 1>& source_buffer,
#else
auto trim_round = [&](sycl::queue& queue, sycl::buffer<sycl::uint2, 1>& source_buffer,
#endif
                      sycl::buffer<sycl::uint2, 1>& dest_buffer, sycl::buffer<uint32_t, 1>& source_indexes,
                      sycl::buffer<uint32_t, 1>& dest_indexes, const uint32_t threads, const uint32_t fold_multiplier) {
  const uint32_t counter_words = fold_multiplier ? trim_counter_words >> 3 : trim_counter_words;
  const uint32_t fold_shift = 32u - (EDGE_BITS - trim_bucket_bits - 3u);
  return queue.submit([&](sycl::handler& handler) {
    sycl::accessor acc_source{source_buffer, handler, sycl::read_only};
    sycl::accessor acc_dest{dest_buffer, handler, sycl::write_only, sycl::no_init};
    sycl::accessor acc_source_indexes{source_indexes, handler, sycl::read_write};
    sycl::accessor acc_dest_indexes{dest_indexes, handler, sycl::read_write};
    sycl::local_accessor<uint32_t, 1> edge_counters{sycl::range<1>(counter_words), handler};
    handler.parallel_for(sycl::nd_range<1>(sycl::range<1>(trim_bucket_count * threads), sycl::range<1>(threads)),
                         [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t local_id = item.get_local_id(0);
      const uint32_t work_group_id = item.get_group(0);
#ifdef MOM_C29_CUDA_PAIRS
      // Only round 2 consumes the tiled B. It and all later rounds write the original pitch.
      const auto source_slot = [=](const uint32_t index) {
        return Tiled ? c29_pair_slot(work_group_id, index, trim_bucket_count, trim_bucket_edges)
                     : trim_bucket_edges * work_group_id + index;
      };
#endif
      // Counter slot of an edge's node within this bucket.
      const auto counter_slot = [=](const uint32_t node_id) {
        const uint32_t node = (node_id & EDGE_MASK) >> trim_bucket_bits;
        return fold_multiplier ? (node * fold_multiplier) >> fold_shift : node;
      };

      for (uint32_t counter_index = local_id; counter_index < counter_words; counter_index += threads)
        edge_counters[counter_index] = 0;

      item.barrier(sycl::access::fence_space::local_space);

      const uint32_t edges_in_bucket =
          sycl::min(acc_source_indexes[work_group_id * bucket_count_stride], trim_bucket_edges);
      const uint32_t processing_loops = (edges_in_bucket + threads - 1) / threads;

      // First pass: count edge occurrences
      for (uint32_t loop_index = 0; loop_index < processing_loops; loop_index++) {
        const uint32_t edge_local_index = loop_index * threads + local_id;
        if (edge_local_index < edges_in_bucket) {
#ifdef MOM_C29_CUDA_PAIRS
          const sycl::uint2 current_edge = acc_source[source_slot(edge_local_index)];
#else
          const sycl::uint2 current_edge = acc_source[trim_bucket_edges * work_group_id + edge_local_index];
#endif
          if (current_edge.x() || current_edge.y())
            increment_2bit_counter(counter_slot(current_edge.x()), edge_counters, counter_words / 2);
        }
      }

      item.barrier(sycl::access::fence_space::local_space);

      // Second pass: write filtered edges
      for (uint32_t loop_index = 0; loop_index < processing_loops; loop_index++) {
        const uint32_t edge_local_index = loop_index * threads + local_id;
        if (edge_local_index < edges_in_bucket) {
#ifdef MOM_C29_CUDA_PAIRS
          const sycl::uint2 current_edge = acc_source[source_slot(edge_local_index)];
#else
          const sycl::uint2 current_edge = acc_source[trim_bucket_edges * work_group_id + edge_local_index];
#endif
          if ((current_edge.x() || current_edge.y()) &&
              read_2bit_counter(counter_slot(current_edge.x()), edge_counters, counter_words / 2)) {
            const uint32_t bucket_id = current_edge.y() & trim_bucket_mask;
            const uint32_t bucket_index =
                sycl::min(c29_global_atomic(acc_dest_indexes, bucket_id * bucket_count_stride).fetch_add(1),
                          trim_bucket_edges - 1);
            acc_dest[bucket_id * trim_bucket_edges + bucket_index] = sycl::uint2(current_edge.y(), current_edge.x());
          }
        }
      }

      if (local_id == 0) acc_source_indexes[work_group_id * bucket_count_stride] = 0;
    });
  });
};

// FluffyRoundNO1: First subsequent trimming round
const sycl::event round_no1_event =
#ifdef MOM_C29_CUDA_PAIRS
    tiled_pairs ? trim_round.operator()<true>(compute_queue, buffer_b_u2, buffer_a1_u2, buffer_i1, buffer_i2,
                                              round_no1_threads, 0) :
#endif
    trim_round(compute_queue, buffer_b_u2, buffer_a1_u2, buffer_i1, buffer_i2, round_no1_threads, 0);

profile.add_event("round_no1", round_no1_event);
profile.mark("round_no1 submitted");

// Main trimming loop: iteratively reduce edge count by removing low-degree edges
profile.add_event("trim_a_to_b_initial",
                  trim_round(compute_queue, buffer_a1_u2, buffer_b_u2, buffer_i2, buffer_i1, trim_threads, 0));
profile.mark("initial trim submitted");

// MOM_C29_INTEL may also be defined in a combined CUDA build: gate this tuning on the device.
const bool intel_late_trim = device.is_gpu() && device.get_info<sycl::info::device::vendor_id>() == 0x8086;
// Battlemage, at its power cap, takes 64 lanes from the fifth pair on: idle lanes still cost energy there (Arc B580
// Linux 6.27 -> 6.30 g/s). Other Intel GPUs keep 128 (not measured).
const uint32_t intel_late_threads = mom_is_bmg_g21(device) ? 64u : 128u;
for (uint32_t round_index = 0; round_index < trim_rounds; round_index++) {
  // Later buckets are sparse: fewer lanes reduce idle work without changing bucket coverage. On an
  // RTX 5060 Ti a nearly empty round costs 0.13 ms with 1024 lanes per bucket and 0.05 ms with 256,
  // and about 150 of the 161 rounds are nearly empty. From the tenth pair on the rounds also count
  // degrees in folded tables, which lets AMD drop to 128 lanes as well. Intel uses 128 or fewer (above).
  const bool folded = round_index >= 9u;
  const uint32_t round_threads = round_index < 4u    ? trim_threads
                                 : intel_late_trim   ? intel_late_threads
                                 : cuda_gpu          ? 256u
                                 : folded && hip_gpu ? 128u
                                                     : trim_threads;
  // Odd, and different for every folded round.
  const uint32_t fold_multiplier = folded ? 0x9e3779b1u + 4u * round_index * 0x7feb352du : 0u;
  profile.add_event("trim_b_to_a", trim_round(compute_queue, buffer_b_u2, buffer_a1_u2, buffer_i1, buffer_i2,
                                              round_threads, fold_multiplier));
  profile.add_event("trim_a_to_b", trim_round(compute_queue, buffer_a1_u2, buffer_b_u2, buffer_i2, buffer_i1,
                                              round_threads, folded ? fold_multiplier + 0xfd6a6a5au : 0u));
}

profile.mark("trim loop submitted");

// FluffyTailO: Collect final edges into contiguous output buffer
zero_buffer("clear_trimmed_count", buffer_trimmed_edge_count);
const uint32_t tail_capacity = c29_max_trimmed_edges(device);

const sycl::event tail_event = compute_queue.submit([&](sycl::handler& handler) {
  sycl::accessor acc_b{buffer_b_u2, handler, sycl::read_only};
  sycl::accessor acc_edges{buffer_trimmed_edges_u2, handler, sycl::write_only, sycl::no_init};
  sycl::accessor acc_i1{buffer_i1, handler, sycl::read_write};
  sycl::accessor acc_trimmed_edge_count{buffer_trimmed_edge_count, handler, sycl::read_write};
  sycl::local_accessor<uint32_t, 1> output_index{sycl::range<1>(1), handler};
  handler.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(trim_bucket_count * COMPUTE_THREADS), sycl::range<1>(COMPUTE_THREADS)),
      [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const uint32_t local_id = item.get_local_id(0);
    const uint32_t work_group_id = item.get_group(0);
    const uint32_t edges_to_copy = sycl::min(acc_i1[work_group_id * bucket_count_stride], trim_bucket_edges);

    // Thread 0 reserves space in output buffer
    if (local_id == 0) output_index[0] = c29_global_atomic(acc_trimmed_edge_count, 0).fetch_add(edges_to_copy);

    item.barrier(sycl::access::fence_space::local_space);

    // Copy edges to contiguous output buffer
    for (uint32_t edge_index = local_id; edge_index < edges_to_copy; edge_index += COMPUTE_THREADS) {
      const uint32_t index = output_index[0] + edge_index;
      if (index < tail_capacity) acc_edges[index] = acc_b[work_group_id * trim_bucket_edges + edge_index];
    }

    if (local_id == 0) acc_i1[work_group_id * bucket_count_stride] = 0;
  });
});

profile.add_event("tail", tail_event);

// With host slots, publish the count and edges to this graph's slot. Nothing waits here: the host reads the slot after
// `graph_done` (finish_c29_graph), when the next graph is already queued behind this one. A kernel on the compute queue
// writes the slot: asynchronous copies to raw host pointers faulted Intel's dedicated copy engine during process
// teardown. Battlemage instead copies into its host-USM slots on a second queue, which a copy engine runs while the next
// graph seeds, and the state drains that queue before it frees them: the kernel would hold the compute queue for the
// PCIe transfer (1.8 ms of a 146 ms graph at 12 trim pairs). The copy takes the whole capacity, as only the device
// knows the count.
sycl::event graph_done = tail_event;
if (uint32_t* const host_count = host_output.count.get(); host_count && publish_queue) {
  sycl::uint2* const host_edges = host_output.edges.get();
  publish_queue->submit([&](sycl::handler& handler) {
    sycl::accessor acc_count{buffer_trimmed_edge_count, handler, sycl::read_only};
    handler.copy(acc_count, host_count);
  });
  graph_done = publish_queue->submit([&](sycl::handler& handler) {
    sycl::accessor acc_edges{buffer_trimmed_edges_u2, handler, sycl::read_only};
    handler.copy(acc_edges, host_edges);
  });
} else if (host_count) {
  sycl::uint2* const host_edges = host_output.edges.get();
  const uint32_t publish_capacity = c29_max_trimmed_edges(device);
  graph_done = compute_queue.submit([&](sycl::handler& handler) {
    sycl::accessor acc_count{buffer_trimmed_edge_count, handler, sycl::read_only};
    sycl::accessor acc_edges{buffer_trimmed_edges_u2, handler, sycl::read_only};
    handler.parallel_for(sycl::range<1>(publish_capacity), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t index = static_cast<uint32_t>(id[0]), count = sycl::min(acc_count[0], publish_capacity);
      if (index == 0) *host_count = count;
      if (index < count) host_edges[index] = acc_edges[index];
    });
  });
}
profile.mark("graph submitted");
