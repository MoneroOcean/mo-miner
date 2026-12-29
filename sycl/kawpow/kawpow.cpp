// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

// SYCL KawPow implementation based on XMRig's KawPow reference and OpenCL runner structure.

#include "../lib-internal.h"

#if defined(__linux__) && !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(__NVPTX__) && \
    !defined(__AMDGCN__) && !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL) &&           \
    __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define MOM_KAWPOW_INTEL_LARGE_GRF 1
#endif

#include <ctime>
#include <iterator>

#include "../nvidia-features.h"
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp)
#include "../nvidia-matrix.h"
#endif
#include "../../native/consts.h"
#include "../../native/job-boundary.h"
#include "../etchash/ethash.h"

#include "epoch.h"

namespace mom_kawpow {

#include "program.inc"
#include "../keccak-f1600-pair.inc"
#include "../ethash-dag.inc"
#include "../ethash-epoch.inc"
#include "state.inc"

// The host restarts the hashrate window on a new Epic epoch by this length.
static_assert(PROGPOW_EPOCH_LENGTH == mom::job_boundary::PROGPOW_EPOCH_LENGTH);

// EIP-1057 sizes use a prime number of 128-byte dataset or 64-byte cache items.
static uint64_t chfastBytes(uint32_t epoch, int initial, int growth, unsigned itemBytes) {
  const int upper = initial + static_cast<int>(epoch) * growth;
  return upper < 2 ? 0 : ethash_find_largest_prime(static_cast<uint64_t>(upper)) * itemBytes;
}

// The portable correctness fixture still builds and searches a real ProgPoW cache/DAG, but keeps
// the allocation bounded on CPUs and integrated GPUs. It is intentionally opt-in and test-only.
constexpr uint64_t KAWPOW_PORTABLE_TEST_CACHE_BYTES = KAWPOW_CACHE_WORDS * sizeof(uint32_t);
constexpr uint64_t KAWPOW_PORTABLE_TEST_DAG_BYTES = 80u * 1024u;

// Release device state before the compiler runtime unloads without escaping exceptions.
void kawpow_cleanup_states() noexcept { clearPersistentDeviceStates<State>("kawpow"); }

} // namespace mom_kawpow

using namespace mom_kawpow;

// Per-work-item value-captured copy of the seal mode + 15 magic words (the device lambda cannot
// dereference the host `KawpowVariant::magic` constexpr pointer). FIRO ignores the magic words.
struct SealParams {
  SealMode seal;
  uint32_t magic[15];
};

// Share the runner while keeping variant seal, shape, and sizing in its state keys.
static int kawpow_core(const KawpowVariant& variant, const uint32_t block_height, const uint8_t* const input,
                       const unsigned input_size, uint8_t* const output, uint8_t* const mix_hash,
                       uint64_t* const pnonce, const uint64_t target, const unsigned intensity, const bool is_test,
                       const bool is_benchmark, const std::string& dev_str) {
  if (!input || !output || !mix_hash || !pnonce || input_size < 40 || !intensity)
    throw std::string("KawPow requires input, output, mix hash, nonce, a header of at least 40 "
                      "bytes, and nonzero intensity");

  // Only subgroup dispatch reports setup timings.
  static const bool loop_stats = !mom_sycl_portable_opencl && mom_env_flag("MOM_LOOP_STATS").value_or(false);
  [[maybe_unused]] const uint64_t t_enter = loop_stats ? mom_now_us() : 0;

  SealParams seal_params{variant.seal, {}};
  // Kernels capture the words by value. The variant points to a host-side table.
  std::copy_n(variant.magic, std::size(seal_params.magic), seal_params.magic);

  State& state = persistentDeviceState<State>(dev_str);
  std::lock_guard<std::mutex> state_lock(state.mutex);
  mom_ensure_pow_io(state, input_size, nullptr, "Can't allocate kawpow SYCL input buffers");

  const uint32_t height = block_height;
  const uint32_t epoch = variant.seal == SealMode::FIRO ? firopow_epoch(height) : height / variant.epoch_length;
  const uint64_t period = height / variant.period_length;
  // Variants with explicit chfast sizing use their own dataset growth; otherwise use the
  // classic Ethereum table. MeowPow also overrides the cache sizing below.
  if (epoch >= 2048) throw std::string("Bad kawpow epoch");
  // MeowPow epoch-110 "dag change" (Meowcoin core create_epoch_context): for epoch >= dagchange_epoch
  // the dataset AND cache SIZES use a scaled epoch (epoch*4), while the keccak SEED keeps the real
  // epoch. size_epoch == epoch for the other variants and for MeowPow below the fork.
  const bool compact_test = mom_compact_correctness_test(is_test, is_benchmark, state.device);
  const uint32_t size_epoch = (variant.dagchange_epoch && epoch >= variant.dagchange_epoch) ? epoch * 4 : epoch;
  if (size_epoch >= 2048) throw std::string("Bad kawpow epoch");
  const uint64_t dag_bytes =
      compact_test ? KAWPOW_PORTABLE_TEST_DAG_BYTES
                   : (variant.chfast_init_items
                          ? chfastBytes(size_epoch, variant.chfast_init_items, variant.chfast_growth_items, 128)
                          : ethash_calculate_datasize(epoch));
  // MeowPow scales the light cache with the DAG. Other variants use the classic cache size table.
  const uint64_t cache_bytes =
      compact_test
          ? KAWPOW_PORTABLE_TEST_CACHE_BYTES
          : (variant.chfast_cache_init_items
                 ? chfastBytes(size_epoch, variant.chfast_cache_init_items, variant.chfast_cache_growth_items, 64)
                 : ethash_calculate_cachesize(epoch));
  [[maybe_unused]] const uint64_t t_state = loop_stats ? mom_now_us() : 0;
  state.ensure_epoch(epoch, cache_bytes, dag_bytes, variant.dataset_parents, !is_benchmark);
  [[maybe_unused]] const uint64_t t_epoch = loop_stats ? mom_now_us() : 0;

  uint64_t start_nonce = 0;
  std::memcpy(&start_nonce, input + 32, sizeof(start_nonce));
  const uint32_t search_intensity = intensity;
  const unsigned local_size = variant.regs == MEOWPOW_REGS ? state.meowpow_workgroup : state.workgroup;
  if (!mom::job_boundary::padded_u32_range_fits(search_intensity, local_size))
    throw std::string("KawPow intensity is too large");
  const size_t global_size = mom_round_up_size(std::max(search_intensity, local_size), local_size);
  const uint32_t dag_elements = static_cast<uint32_t>(dag_bytes / 256);
  const FastModData dag_mod = make_fast_mod_data(dag_elements);
  // Regenerated on every call (microseconds): the program depends on the variant as well as the period.
  const KawpowBundleKey key = make_bundle_key(period, variant, dag_mod);
  MomSyclHostTransferGuard host_transfers(state.queue, "kawpow host transfers");

  mom_usm_upload(state.queue, state.input, input, input_size, state.shared_io);
  std::memset(state.result, 0, sizeof(KawpowResult));

  sycl::queue& q = state.queue;
  uint8_t* const d_input = state.input;
  const DagLoad* const d_dag_load = reinterpret_cast<const DagLoad*>(state.dag.get());
  KawpowResult* const d_result = state.result;

  // Capability/driver policy selects subgroup or local-memory exchange. MOM_KAWPOW_EXCHANGE=sg or
  // slm overrides it; subgroup exchange still requires a complete ProgPoW team.
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
  const char* const exchange_env = std::getenv("MOM_KAWPOW_EXCHANGE");
  const bool force_slm = exchange_env && std::strcmp(exchange_env, "slm") == 0;
  const bool force_sg = exchange_env && std::strcmp(exchange_env, "sg") == 0;
  [[maybe_unused]] const bool large_grf_sg =
      state.alchemist_progpow_large_grf && variant.seal == SealMode::PROGPOW && !force_slm;
  bool use_sg = state.default_subgroup_exchange || large_grf_sg;
  if (force_sg) use_sg = kawpow_subgroup_exchange_supported(state.device);
  else if (force_slm) use_sg = false;
#endif

  // All lanes must fill the cache and participate in the search, including the padded tail.
  // Only the result store is restricted to active nonces.
  using LocalDag = sycl::local_accessor<uint32_t, 1>;
  const auto search_nonce = [=]<bool FixedProgpowSeal = false>(sycl::nd_item<1> item, auto exchange, uint32_t lane_id,
                                                               const LocalDag& c_dag, const KawpowProgram& program,
                                                               FastModData modulus, auto... form) {
    for (uint32_t word = item.get_local_id(0) * KAWPOW_DAG_LOADS; word < KAWPOW_CACHE_WORDS;
         word += item.get_local_range(0) * KAWPOW_DAG_LOADS) {
      const DagLoad load = d_dag_load[word / KAWPOW_DAG_LOADS];
#pragma unroll
      for (unsigned i = 0; i < KAWPOW_DAG_LOADS; ++i) c_dag[word + i] = load.s[i];
    }
    item.barrier(sycl::access::fence_space::local_space);

    const uint32_t gid = item.get_global_id(0);
    const uint64_t nonce = start_nonce + gid;
    uint32_t state2[8], digest[8], final_state[25];
    if constexpr (FixedProgpowSeal) {
      kawpow_initial_dev(d_input, static_cast<uint32_t>(nonce), static_cast<uint32_t>(nonce >> 32), SealMode::PROGPOW,
                         nullptr, state2);
    } else {
      kawpow_initial_dev(d_input, static_cast<uint32_t>(nonce), static_cast<uint32_t>(nonce >> 32), seal_params.seal,
                         seal_params.magic, state2);
    }
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    if constexpr (sizeof...(form) == 1) {
      // The intensity is nonzero (checked on entry), so the guards' `never` is false; the kernel cannot prove it.
      const KawpowForm search_form{(form.unroll || ...), (form.stream_dag || ...), search_intensity == 0,
                                   (form.cold || ...), (form.guard || ...), (0U + ... + form.keep_pages)};
      kawpow_search_form(exchange, lane_id, state2, c_dag, d_dag_load, program, modulus, digest, search_form);
    } else
#endif
    {
      kawpow_search_dev(exchange, lane_id, state2, c_dag, d_dag_load, program, modulus, digest);
    }
    if constexpr (FixedProgpowSeal) {
      kawpow_final_dev(d_input, state2, digest, SealMode::PROGPOW, nullptr, final_state);
    } else {
      kawpow_final_dev(d_input, state2, digest, seal_params.seal, seal_params.magic, final_state);
    }
    if ((is_test && gid == 0) || (gid < search_intensity && target && kawpow_meets_target_words(final_state, target)))
      store_kawpow_result(d_result, nonce, final_state, digest);
  };

#if !defined(MOM_SYCL_PORTABLE_OPENCL)
  if (use_sg) {
    // Sub-group (warp-shuffle) exchange path. KawpowSgExchange is sub-group-size-agnostic (its
    // `& ~(LANES-1)` base runs two 16-lane ProgPoW groups inside a 32-wide warp), so the same kernel
    // runs at sub-group=16 on Intel and natively at warp=32 on CUDA (reqd_sub_group_size dropped here).
    const uint64_t t_io = loop_stats ? mom_now_us() : 0;
#if !defined(MOM_SYCL_ADAPTIVECPP)
    // Benchmarks stay in one period. Skip the unused prefetch and the wait for it at shutdown.
    state.ensure_period_bundle(period, variant, key, !is_benchmark);
#endif
    const uint64_t t_bundle = loop_stats ? mom_now_us() : 0;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    const unsigned form_bits = kawpow_form(state.device, variant.regs); // outside the submit: a bad knob throws
#endif
    sycl::event search_event = q.submit([&](sycl::handler& h) {
      const auto c_dag = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(KAWPOW_CACHE_WORDS), h);
#if defined(MOM_SYCL_ADAPTIVECPP)
      // Specialize the program and modulus once per period so the CUDA and HIP backends can fold the interpreter.
      const sycl::specialized<KawpowProgram> adaptive_program{key.program};
      const sycl::specialized<FastModData> adaptive_dag_mod{dag_mod};
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      const sycl::specialized<bool> adaptive_unroll{(form_bits & KAWPOW_FORM_UNROLL) != 0};
      const sycl::specialized<bool> adaptive_stream_dag{(form_bits & KAWPOW_FORM_STREAM) != 0};
      const sycl::specialized<bool> adaptive_cold{(form_bits & KAWPOW_FORM_COLD) != 0};
      const sycl::specialized<bool> adaptive_guard{(form_bits & KAWPOW_FORM_GUARD) != 0};
      const sycl::specialized<uint32_t> adaptive_keep_pages{
          (form_bits & KAWPOW_FORM_STREAM) != 0 ? state.l2_keep_pages : 0U};
#endif
      h.parallel_for<KawpowSgKernel>(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                                     [=](sycl::nd_item<1> item) MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const KawpowProgram program = adaptive_program;
        const FastModData dag_mod = adaptive_dag_mod;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
        // Preserve capture order for the measured search forms.
        const KawpowForm form{adaptive_unroll, adaptive_stream_dag, false, adaptive_cold, adaptive_guard,
                              adaptive_keep_pages};
#endif
#else
      h.use_kernel_bundle(*state.period_bundle);
#if defined(MOM_KAWPOW_INTEL_LARGE_GRF)
      if (large_grf_sg) {
        h.parallel_for<KawpowSgLargeGrfKernel>(
            sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> item, sycl::kernel_handler kh) MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const KawpowProgram program = kh.get_specialization_constant<kawpow_program_id>();
          const FastModData dag_mod = kh.get_specialization_constant<kawpow_dag_mod_id>();
          const auto sg = item.get_sub_group();
          const uint32_t lane = sg.get_local_id()[0];
          search_nonce.template operator()<true>(item, KawpowSgTeamExchange{sg}, lane & (KAWPOW_LANES - 1u), c_dag,
                                                 program, dag_mod);
        });
      } else
#endif
      {
        h.parallel_for<KawpowSgKernel>(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                                       [=](sycl::nd_item<1> item, sycl::kernel_handler kh)
                                           MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const KawpowProgram program = kh.get_specialization_constant<kawpow_program_id>();
          const FastModData dag_mod = kh.get_specialization_constant<kawpow_dag_mod_id>();
          const auto sg = item.get_sub_group();
          const uint32_t lane = sg.get_local_id()[0];
          const KawpowSgExchange exchange{sg, lane & ~(KAWPOW_LANES - 1u)};
          search_nonce(item, exchange, lane & (KAWPOW_LANES - 1u), c_dag, program, dag_mod);
        });
      }
    });
#endif
#if defined(MOM_SYCL_ADAPTIVECPP)
        const auto sg = item.get_sub_group();
        const uint32_t lane = sg.get_local_id()[0];
        const KawpowSgExchange exchange{sg, lane & ~(KAWPOW_LANES - 1u)};
        // Only the AdaptiveCpp CUDA worker passes a form; the others keep the stock search's exact device code.
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
        search_nonce(item, exchange, lane & (KAWPOW_LANES - 1u), c_dag, program, dag_mod, form);
#else
        search_nonce(item, exchange, lane & (KAWPOW_LANES - 1u), c_dag, program, dag_mod);
#endif
      });
    });
#endif
    const uint64_t t_submit = loop_stats ? mom_now_us() : 0;
    if (loop_stats) {
      const uint64_t pre_us = t_submit - t_enter;
      if (pre_us > 50000)
        fprintf(stderr,
                "KAWSTALL t=%llu pre=%.1fms (state=%.1f epoch=%.1f period+io=%.1f bundle=%.1f "
                "submit=%.1f)\n",
                static_cast<unsigned long long>(time(nullptr)), pre_us / 1e3, (t_state - t_enter) / 1e3,
                (t_epoch - t_state) / 1e3, (t_io - t_epoch) / 1e3, (t_bundle - t_io) / 1e3,
                (t_submit - t_bundle) / 1e3);
    }
    sycl_wait_and_throw(search_event, state.device);
    if (loop_stats) state.record_launch(period, variant, t_enter, t_submit, mom_now_us());
  } else
#endif
  {
    sycl_wait_and_throw(q.submit([&](sycl::handler& h) {
      const auto share = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(local_size), h);
      const auto offsets =
          sycl::local_accessor<uint32_t, 1>(sycl::range<1>(local_size / KAWPOW_LANES * KAWPOW_OFFSET_SLOTS), h);
      const auto c_dag = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(KAWPOW_CACHE_WORDS), h);
#if defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_SYCL_PORTABLE_OPENCL)
      const KawpowProgram adaptive_program = key.program;
      const FastModData adaptive_dag_mod = dag_mod;
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                     [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const KawpowProgram program = adaptive_program;
        const FastModData dag_mod = adaptive_dag_mod;
#else
      h.set_specialization_constant<kawpow_program_id>(key.program);
      h.set_specialization_constant<kawpow_dag_mod_id>(dag_mod);
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                     [=](sycl::nd_item<1> item, sycl::kernel_handler kh) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const KawpowProgram program = kh.get_specialization_constant<kawpow_program_id>();
        const FastModData dag_mod = kh.get_specialization_constant<kawpow_dag_mod_id>();
#endif
        const uint32_t lid = item.get_local_id(0);
        const uint32_t lane = lid & (KAWPOW_LANES - 1);
        const uint32_t group = lid / KAWPOW_LANES;
        const KawpowSlmExchange exchange{item, &share[group * KAWPOW_LANES], &offsets[group * KAWPOW_OFFSET_SLOTS],
                                         lane};
        search_nonce(item, exchange, lane, c_dag, program, dag_mod);
      });
    }),
                        state.device);
  }

  static_assert(MAX_KAWPOW_OUTPUTS <= GPU_MAX_HITS);
  const uint32_t result_count = std::min(state.result->count, MAX_KAWPOW_OUTPUTS);
  int hits = 0;
  for (uint32_t index = 0; index < result_count; ++index) {
    if (!is_test && !kawpow_meets_target_words(state.result->output[index], target)) continue;

    std::memcpy(output + hits * HASH_LEN, state.result->output[index], HASH_LEN);
    std::memcpy(mix_hash + hits * HASH_LEN, state.result->mix_hash[index], HASH_LEN);
    pnonce[hits++] = state.result->nonce[index];
    if (is_test) break; // a test checks only its first lane
  }
  return hits;
}

// The ABI carries no variant tag. Export a separate, type-checked forwarding
// function for each variant and keep the parameter order in one place.
#define MOM_PROGPOW_ENTRY(name, variant)                                                                              \
  int name(unsigned, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output, uint8_t* mix_hash,  \
           uint64_t* pnonce, uint64_t target, unsigned intensity, bool is_test, bool is_benchmark,                    \
           const std::string& dev_str) {                                                                              \
    return kawpow_core(variant, height, input, input_size, output, mix_hash, pnonce, target, intensity, is_test,       \
                       is_benchmark, dev_str);                                                                        \
  }

MOM_PROGPOW_ENTRY(kawpow, KAWPOW_VARIANT)
MOM_PROGPOW_ENTRY(firopow, FIROPOW_VARIANT)
MOM_PROGPOW_ENTRY(evrprogpow, EVRPROGPOW_VARIANT)
MOM_PROGPOW_ENTRY(meowpow, MEOWPOW_VARIANT)
MOM_PROGPOW_ENTRY(progpowz, PROGPOWZ_VARIANT)
MOM_PROGPOW_ENTRY(progpow, PROGPOW_VARIANT)

#undef MOM_PROGPOW_ENTRY
