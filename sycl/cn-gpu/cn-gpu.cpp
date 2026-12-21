// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

// SYCL cn/gpu implementation based on the public CryptoNight-GPU specification. OpenCL mining code by wolf9466,
// fireice_uk and psychocrypt Windows HIP keeps input/output in device USM. Shared USM stalled before the first reported
// rate on the RX 9060 XT; cold device-I/O runs need additional warm-up windows but then reach full speed.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "../lib-internal.h"
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#include "../hiprtc-api.h"
#endif
#include "../../native/consts.h"
#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp)
#include "../nvidia-matrix.h" // ptx_target_sm
#endif
#include "launch.h"
#include "reductions.h"

#include "crypto.inc"

#include "recurrence.inc"

#include "hip-recurrence.inc"

#include "state.inc"

// Run one CryptoNight-GPU AES item across all 2 MiB walk and 16 diffusion rounds using caller-supplied
// neighbor exchange (subgroup shuffles on GPU, barriered SLM ring on CPU/portable).
template <typename Tables, typename ReadX2, typename ExchangeX1, typename WriteX2, typename Sync>
static inline void cn_gpu_aes_item(const sycl::nd_item<2>& nd, const CnGpuDevicePointers& ptrs, const Tables& aes,
                                   ReadX2&& read_x2, ExchangeX1&& exchange_x1, WriteX2&& write_x2, Sync&& sync) {
  const unsigned l1 = nd.get_local_id(1);
  aes.fill(nd);

  nd.barrier(sycl::access::fence_space::local_space);

  const auto spad = ptrs.spads4 + (nd.get_global_id(0) * (25 * 2));
  const sycl::uint4* const lpad = &ptrs.lpads16[nd.get_global_id(0) * CN_MEMORY16];
  sycl::uint4 x;
  mom_vec_load(x, l1 + 4, spad);
  alignas(32) AesKey key;
  mom_vec_load(key.u8[0], 1, spad);
  aes_expand_key(key.u);
  sync();

  const auto walk = [&](const auto& rounds) {
    for (unsigned i = 0, i1 = l1; i < CN_MEMORY16 / 8; ++i, i1 = (i1 + 16) % CN_MEMORY16) {
      x ^= lpad[i1];
      x ^= read_x2();
      rounds();
      const sycl::uint4 x1l = exchange_x1(x);
      x ^= lpad[i1 + 8];
      x ^= x1l;
      rounds();
      write_x2(x);
    }
  };
  if constexpr (Tables::cache_keys) {
    // Keep the expanded schedule in registers across the walk. Diffusion still uses the rolled loop.
    sycl::uint4 cached[10];
#pragma unroll
    for (unsigned j = 0; j < 10; ++j) cached[j] = key.u4[j];
    walk([&] {
#pragma unroll
      for (unsigned j = 0; j < 10; ++j) aes.round(&x, cached[j]);
    });
  } else {
    walk([&] {
      for (unsigned j = 0; j < 10; ++j) aes.round(&x, key.u4[j]);
    });
  }

  x ^= read_x2();

  for (unsigned i = 0; i < 16; ++i) {
    for (unsigned j = 0; j < 10; ++j) aes.round(&x, key.u4[j]);
    sync();
    x ^= exchange_x1(x);
  }
  mom_vec_store(x, l1 + 4, spad);
}

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// Ten warps of eight-lane teams cover the default 40 hashes per SM with one group per SM.
// Keep the original launch for partial groups or unknown device limits.
static unsigned cn_gpu_cached_rows(const sycl::device& device, const int sm, const unsigned batch) {
  if (sm < 70 || !mom_env_flag("MOM_CNGPU_CACHED_KEYS").value_or(mom::nvidia::cn_gpu_cached_aes_keys(sm))) return 0;
  try {
    const auto widths = device.get_info<sycl::info::device::sub_group_sizes>();
    if (widths.size() != 1 || widths.front() != 32) return 0;
    const unsigned rows = 10 * widths.front() / 8;
    const auto limits = device.get_info<sycl::info::device::max_work_item_sizes<2>>();
    if (batch % rows || rows > limits[0] || 8 > limits[1] ||
        !sycl_workgroup_fits(device, rows * 8, CN_AES_BANKED_WORDS * sizeof(uint32_t))) return 0;
    return rows;
  } catch (const sycl::exception&) { return 0; }
}
#endif

// Program build options for sycl_set_compile_options(): the FP determinism flags on JIT backends.
// The CUDA images are AOT and take determinism from -ffp-contract=off (binding.gyp); these OpenCL
// options would make the nvptx module fail there with UR_RESULT_ERROR_UNKNOWN.
const char* cn_gpu_compile_options(const sycl::device& device) {
  return mom_is_cuda(device) ? nullptr : cn_gpu_fp_compile_options(device);
}

// cn_gpu owns the full submit chain so the hot path is visible in one function.
// Validate and pad the batch, then sequence expansion, recurrence, and finalization.
void cn_gpu(const uint8_t* const inputs, const unsigned input_size, uint8_t* const output, const unsigned batch,
            const std::string& dev_str) {
  const unsigned batch_eff = cn_gpu_padded_batch(batch);
  if (!inputs || !output || !input_size || !batch_eff || input_size >= HASH_DATA_AREA)
    throw std::string("cn/gpu requires a padded input below 136 bytes and a valid batch");
  CnGpuState& state = persistentDeviceState<CnGpuState>(dev_str);
  std::lock_guard<std::mutex> state_lock(state.mutex);
  // The packed recurrence and AES stages need an even batch. Initialize the extra odd-batch
  // scratchpad below, but never copy an input or read an output for that padding hash.
  state.ensure_capacity(batch_eff, input_size);
  sycl::queue& q = state.queue;
  uint8_t* const d_inputs = state.inputs;
  uint8_t* const d_outputs = state.outputs;
  const size_t input_bytes = static_cast<size_t>(input_size) * batch;
  const size_t output_bytes = static_cast<size_t>(HASH_LEN) * batch;
  const bool use_native_width8 = mom_intel_eu_simd_width(state.device) == 8;
  MomSyclHostTransferGuard host_transfers(q, "cn/gpu host transfers");

  if constexpr (mom_sycl_portable_opencl) {
    state.buffered_inputs.write(q, inputs, input_bytes);
  } else {
    mom_usm_upload(q, d_inputs, inputs, input_bytes, state.shared_io);
  }

  // Initial Keccak pads each input into its 200-byte state.
  q.submit([&](sycl::handler& h) {
    CnGpuActiveViews cn_views(state, h);
    h.parallel_for(sycl::nd_range(sycl::range(mom_round_up_size(batch, WORKGROUP_SIZE)), sycl::range(WORKGROUP_SIZE)),
                   [=](sycl::nd_item<1> nd) {
      const auto [d_inputs, d_spads, d_lpads, d_outputs, d_spads4, d_lpads4, d_lpads16] = cn_views.pointers();
      const auto t = nd.get_global_id(0);
      if (t >= batch) {
        // Odd batches add one recurrence lane. Initialize that lane deterministically; rounded
        // work-items beyond it have no backing allocation.
        if (t < batch_eff) {
          for (unsigned i = 0; i < 25; ++i) { d_spads[25 * t + i] = 0; }
        }
        return;
      }

      uint8_t spad[200];
      std::memcpy(spad, &d_inputs[input_size * t], input_size);
      spad[input_size] = 1;
      std::memset(spad + input_size + 1, 0, 200 - input_size - 1);
      spad[HASH_DATA_AREA - 1] |= 0x80;
      keccak(reinterpret_cast<uint64_t*>(spad));
      std::memcpy(&d_spads[25 * t], spad, 200);
    });
  });

  // Expand Keccak state into each 2 MiB scratchpad (one thread per 512-byte stripe).
  const auto submit_expansion = [&]<bool IntelNative64>() {
    q.submit([&](sycl::handler& h) {
      CnGpuActiveViews cn_views(state, h);
      const unsigned stripes = CN_MEMORY8 / 64; // 512-byte stripes per scratchpad
      // Expand the odd-batch padding hash too: its recurrence needs initialized scratch memory.
      const size_t total_threads = static_cast<size_t>(batch_eff) * stripes;
      // CUDA runs one full warp per group except on SM 7.0 (nvidia-features.h): sixteen threads leave half of each
      // warp idle. RTX 5060 Ti at 150 W, KH/s for 8 / 16 / 32 threads: Linux 3.38 / 3.63 / 3.73 (64 ties 32), Windows
      // 3.38 / 3.62 / 3.72. Other devices keep sixteen.
      unsigned expand_wg = WORKGROUP_SIZE;
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      if (mom_is_cuda(state.device))
        expand_wg = mom::nvidia::cn_gpu_expand_lanes(mom::nvidia::compute_capability(state.device));
#endif
      const unsigned wg_size = std::min(expand_wg, stripes);
      h.parallel_for(sycl::nd_range(sycl::range(mom_round_up_size(total_threads, wg_size)), sycl::range(wg_size)),
                     [=](sycl::nd_item<1> nd) {
        const auto [d_inputs, d_spads, d_lpads, d_outputs, d_spads4, d_lpads4, d_lpads16] = cn_views.pointers();
        const auto t = nd.get_global_id(0);
        if (t >= total_threads) return;

        const unsigned stripe = t % stripes;
        const size_t hash_idx = t / stripes;
        const uint64_t* const spad = &d_spads[hash_idx * 25];
        uint64_t* const lpad = &d_lpads[hash_idx * CN_MEMORY8];
        generate512<IntelNative64>(stripe, spad, &lpad[stripe * 64]);
      });
    });
  };
  // Width-8 Intel spills the pair32 expansion. Keep the existing Xe2/CUDA/HIP choice elsewhere.
#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  if (use_native_width8) submit_expansion.template operator()<true>();
  else
#endif
    submit_expansion.template operator()<false>();

  // Keep the long floating-point recurrence in the common SYCL pipeline on every backend. The Intel OpenCL CPU runtime
  // accepts the requested 16-wide subgroup but does not provide the local-memory ordering this recurrence needs from
  // subgroup-only barriers. Keep the measured narrow barrier path on GPUs; the archive/generic-OpenCL CPU validation
  // path uses the original workgroup barrier. This is a uniform host-captured branch and does not alter GPU arithmetic.
  // A 16-wide requirement makes the width-8 Intel compiler spill this recurrence. Let it use its native width and
  // synchronize the whole workgroup; width-16 Intel and other proven paths keep the narrower subgroup barrier.
  const bool use_narrow_recurrence_barriers =
      !mom_sycl_adaptivecpp && !mom_sycl_portable_opencl && state.device.is_gpu() && !use_native_width8;
  const unsigned recurrence_workgroup = cn_gpu_recurrence_group_size(use_native_width8);
  const unsigned hashes_per_group = recurrence_workgroup / WORKGROUP_SIZE;
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  // gfx12 runs the same recurrence as a HIP kernel on the queue's in-order stream (hip-recurrence.inc).
  if (state.hip_recurrence.ensure(q)) {
    uint32_t* const spads4 = reinterpret_cast<uint32_t*>(state.spads.get());
    int32_t* const lpads4 = reinterpret_cast<int32_t*>(state.lpads.get());
    q.AdaptiveCpp_enqueue_custom_operation([=, &state](sycl::interop_handle& handle) {
      if (!state.hip_recurrence.launch(spads4, lpads4, batch_eff, handle.get_native_queue<sycl::backend::hip>()))
        throw std::string("cn/gpu gfx12 recurrence launch failed");
    });
  } else
#endif
    q.submit([&](sycl::handler& h) {
      CnGpuActiveViews cn_views(state, h);
      // The recurrence uses 16 threads/hash. Native-width-8 Intel uses one hash per workgroup;
      // wider devices pack two independent hashes so a 32-lane warp/wave is full. Every local-memory dependency stays
      // inside its 16-lane slice. The measured DPC++ paths use subgroup barriers instead of paying four workgroup
      // barriers in each of 49,152 rounds (+2.9% NVIDIA, +5.1% AMD and +3.2% Intel in counterbalanced tests). AdaptiveCpp
      // deliberately retains the workgroup barriers: its generic/SSCP lowering was neutral on Windows AMD and 0.6-0.9%
      // slower on NVIDIA, so keeping the proven fallback avoids a compiler-specific regression.
      const auto vi0 = sycl::local_accessor<sycl::int4, 1>(sycl::range(recurrence_workgroup), h);
      const auto vi1 = sycl::local_accessor<sycl::int4, 1>(sycl::range(recurrence_workgroup), h);
      const auto vf0 = sycl::local_accessor<sycl::float4, 1>(sycl::range(recurrence_workgroup), h);
      const auto recurrence_range = sycl::nd_range(sycl::range(static_cast<size_t>(batch_eff) * WORKGROUP_SIZE),
                                                   sycl::range(recurrence_workgroup));
      const auto recurrence_kernel = [=](sycl::nd_item<1> nd) {
        const auto [d_inputs, d_spads, d_lpads, d_outputs, d_spads4, d_lpads4, d_lpads16] = cn_views.pointers();
        const unsigned lid = nd.get_local_id();
        const unsigned sub = lid >> 4;     // independent hash within the workgroup
        const unsigned l = lid & 15U;      // 0..15 lane role within the hash
        const unsigned base16 = sub * 16U; // int4 slice base for this hash
        const unsigned base32 = sub * 64U; // int32/float slice base for this hash
        const unsigned ld = l / 4;
        const unsigned lm = l % 4;
        const size_t group_hash = nd.get_group().get_group_id() * hashes_per_group + sub;
        const uint32_t* const spad = &d_spads4[group_hash * (25 * 2)];
        int32_t* const lpad = &d_lpads4[cn_gpu_scratchpad_word_offset(group_hash)];
        uint32_t s = *spad >> 8;
        sycl::float4 sf(0.0f);
        sycl::int4* const vi = &vi0[base16];
        int32_t* const vi4 = reinterpret_cast<int32_t*>(&vi0[0]) + base32;
        sycl::int4* const vo = &vi1[base16];
        int32_t* const vo4 = reinterpret_cast<int32_t*>(&vi1[0]) + base32;
        sycl::float4* const vf = &vf0[base16];
        float* const vf4 = reinterpret_cast<float*>(&vf0[0]) + base32;
        for (unsigned i = 0; i < CN_GPU_ITER; ++i) {
          const int32_t xi = lpad_ptr(s, ld, lpad)[lm];
          vi4[l] = xi;

          cn_recurrence_barrier(nd, use_narrow_recurrence_barriers);

          single_compute_wrap(vi[cn_lane_select(l, 0)], vi[cn_lane_select(l, 1)], vi[cn_lane_select(l, 2)],
                              vi[cn_lane_select(l, 3)], lm, cn_lane_count(l), sf, vf + l, vo + l);

          cn_recurrence_barrier(nd, use_narrow_recurrence_barriers);

          // The seed reads finished at the preceding barrier. Reuse that buffer for reductions
          // instead of overwriting vo/vf values another subgroup may not have read yet. This keeps
          // the existing allocation and four barriers; subgroup width no longer supplies ordering.
          const int32_t xo = cn_gpu_reduce_int(vo4, l);
          lpad_ptr(s, ld, lpad)[lm] = xo ^ xi;
          vi4[l] = xo;
          vi4[16 + l] = std::bit_cast<int32_t>(cn_gpu_reduce_float(vf4, l));

          cn_recurrence_barrier(nd, use_narrow_recurrence_barriers);

          const float xf = sycl::fabs(cn_gpu_reduce_staged_float(vf4, vi4, l));
          vo4[l] = cn_gpu_reduce_staged_int(vo4, vi4, l) ^ static_cast<int32_t>(xf * 16777216.0f);
          vf4[l] = xf * 0.015625f;

          cn_recurrence_barrier(nd, use_narrow_recurrence_barriers);

          sf = vf[0];
          s = vo[0][0] ^ vo[0][1] ^ vo[0][2] ^ vo[0][3];
        }
      };
      if (use_native_width8) h.parallel_for(recurrence_range, [=](sycl::nd_item<1> nd) { recurrence_kernel(nd); });
      else h.parallel_for(recurrence_range, [=](sycl::nd_item<1> nd) MOM_REQD_SG_16 { recurrence_kernel(nd); });
    });

  // AES uses eight lanes per hash; width-8 Intel need not emulate a wider subgroup. Odd batches
  // already have one padding hash. Use two rows when that even count is not divisible by four,
  // so every backend receives a uniform nd_range without another allocation.
  const unsigned aes_wg = cn_gpu_aes_group_rows(batch_eff);
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
  const bool use_gpu_aes = !mom_sycl_portable_opencl && state.device.is_gpu();
  // GPU path replaces the AES local-memory ring with subgroup shuffles. local_tables(h) allocates the work-group's
  // tables and returns the per-item table view.
  const auto submit_gpu_aes = [&](const unsigned rows, const auto local_tables) {
    q.submit([&](sycl::handler& h) {
      CnGpuActiveViews cn_views(state, h);
      const auto tables = local_tables(h);
      const auto aes_range = sycl::nd_range(sycl::range(batch_eff, 8), sycl::range(rows, 8));
      const auto aes_kernel = [=](sycl::nd_item<2> nd) {
        const auto ptrs = cn_views.pointers();
        const unsigned l1 = nd.get_local_id(1);
        const auto sg = nd.get_sub_group();
        const unsigned row_lane_base = sg.get_local_linear_id() & ~7u;
        // Subgroup shuffle replaces the old local-memory neighbor exchange on GPU.
        auto next_row_value = [&](const sycl::uint4 value) {
          const sycl::uint4 shifted = mom_shift_group_left(sg, value, 1);
          const sycl::uint4 wrapped = mom_select_from_group(sg, value, row_lane_base);
          return l1 == 7 ? wrapped : shifted;
        };
        sycl::uint4 x2s(0);
        cn_gpu_aes_item(nd, ptrs, tables(nd), [&] { return next_row_value(x2s); }, next_row_value,
                        [&](const sycl::uint4 value) { x2s = value; }, [] {});
      };
      if (use_native_width8) h.parallel_for(aes_range, [=](sycl::nd_item<2> nd) { aes_kernel(nd); });
      else h.parallel_for(aes_range, [=](sycl::nd_item<2> nd) MOM_REQD_SG_16 { aes_kernel(nd); });
    });
  };
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const auto submit_banked = [&]<bool CacheKeys>(const unsigned rows) {
    submit_gpu_aes(rows, [](sycl::handler& h) {
      const AesTable table(sycl::range(CN_AES_BANKED_WORDS), h);
      return [=](const sycl::nd_item<2>& nd) {
        const uint32_t* const base = table.get_multi_ptr<sycl::access::decorated::no>().get();
        return AesBankedTable<CacheKeys>{table, base + (nd.get_local_linear_id() & 31U)};
      };
    });
  };
  const int sm = use_gpu_aes && mom_is_cuda(state.device) ? mom::nvidia::compute_capability(state.device) : 0;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (const unsigned rows = cn_gpu_cached_rows(state.device, sm, batch_eff)) {
    submit_banked.template operator()<true>(rows);
  } else
#endif
  if (batch_eff % cn_gpu_banked_rows == 0 && mom::nvidia::cn_gpu_banked_aes(sm)) {
    submit_banked.template operator()<false>(cn_gpu_banked_rows);
  } else
#endif
  if (use_gpu_aes) {
    submit_gpu_aes(aes_wg, [](sycl::handler& h) {
      const AesTable aes0(sycl::range(256), h), aes1(sycl::range(256), h), aes2(sycl::range(256), h),
          aes3(sycl::range(256), h);
      return [=](const sycl::nd_item<2>&) { return AesTables{aes0, aes1, aes2, aes3}; };
    });
  } else
#endif
  { // CPU/portable path keeps the barriered local-memory exchange for stable behavior.
    q.submit([&](sycl::handler& h) {
      CnGpuActiveViews cn_views(state, h);
      const AesTable aes0(sycl::range(256), h), aes1(sycl::range(256), h), aes2(sycl::range(256), h),
          aes3(sycl::range(256), h);
      const auto x1 = sycl::local_accessor<sycl::uint4, 2>(sycl::range(aes_wg, 8), h);
      const auto x2 = sycl::local_accessor<sycl::uint4, 2>(sycl::range(aes_wg, 8), h);
      h.parallel_for(sycl::nd_range(sycl::range(batch_eff, 8), sycl::range(aes_wg, 8)), [=](sycl::nd_item<2> nd) {
        const auto ptrs = cn_views.pointers();
        const unsigned l0 = nd.get_local_id(0), l1 = nd.get_local_id(1);
        sycl::uint4 &x1s = x1[l0][l1], &x1l = x1[l0][(l1 + 1) % 8], &x2s = x2[l0][l1], &x2l = x2[l0][(l1 + 1) % 8];
        x2s = sycl::uint4(0);
        const auto barrier = [&] { nd.barrier(sycl::access::fence_space::local_space); };
        cn_gpu_aes_item(nd, ptrs, AesTables{aes0, aes1, aes2, aes3}, [&] { return x2l; }, [&](const sycl::uint4 value) {
          x1s = value;
          barrier();
          return x1l;
        }, [&](const sycl::uint4 value) {
          x2s = value;
          barrier();
        }, barrier);
      });
    });
  }

  sycl::event final_event =
      q.submit([&](sycl::handler& h) { // Final Keccak stays on device; the host scratchpad argument is unused.
    CnGpuActiveViews cn_views(state, h);
    h.parallel_for(sycl::nd_range(sycl::range(mom_round_up_size(batch, WORKGROUP_SIZE)), sycl::range(WORKGROUP_SIZE)),
                   [=](sycl::nd_item<1> nd) {
      const auto [d_inputs, d_spads, d_lpads, d_outputs, d_spads4, d_lpads4, d_lpads16] = cn_views.pointers();
      const auto t = nd.get_global_id(0);
      if (t >= batch) return;

      uint64_t* const spad = &d_spads[25 * t];
      keccak(spad);

      uint64_t* const out = reinterpret_cast<uint64_t*>(d_outputs + HASH_LEN * t);
      out[0] = spad[0];
      out[1] = spad[1];
      out[2] = spad[2];
      out[3] = spad[3];
    });
  });

  // Finish kernels before a pageable readback can block inside the runtime copy submission.
#if defined(_WIN32) && defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  // AdaptiveCpp may defer submission; event status alone does not flush its DAG.
  // This public, nonblocking queue query submits pending work before low-CPU polling.
  (void)q.khr_empty();
#endif
  sycl_wait_and_throw(final_event, state.device);
  if constexpr (mom_sycl_portable_opencl) {
    state.buffered_outputs.read(output, output_bytes);
  } else if (state.shared_io) {
    std::memcpy(output, d_outputs, output_bytes);
  } else {
    const auto readback_event = q.memcpy(output, d_outputs, output_bytes);
#if defined(_WIN32) && defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    (void)q.khr_empty();
#endif
    sycl_wait_and_throw(readback_event, state.device);
  }
}
