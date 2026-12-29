#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=$(mktemp -d "${TMPDIR:-/tmp}/mom-host.XXXXXX")
trap 'rm -rf -- "$out"' EXIT
cxx=${CXX:-c++}
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -pedantic)

compiler_plan() {
  MOM_GPU_BACKEND=$1 MOM_LINUX_BUILD_COMPILER=$2 MOM_LINUX_BUILD_PLAN_ONLY=1 \
    bash "$root/scripts/multicompiler-entrypoint.sh"
}

assert_compiler_plan() {
  local actual
  actual="$(compiler_plan "$1" "$2")"
  test "$actual" = "$3"
}

assert_compiler_plan intel all $'workers=oneapi dpcpp-opencl\ndefault=oneapi'
assert_compiler_plan intel_igpu all $'workers=dpcpp-opencl\ndefault=dpcpp-opencl'
assert_compiler_plan INTEL_IGPU all $'workers=dpcpp-opencl\ndefault=dpcpp-opencl'
assert_compiler_plan intel_igpu dpcpp-opencl $'workers=dpcpp-opencl\ndefault=dpcpp-opencl'
assert_compiler_plan nvidia all $'workers=dpcpp dpcpp-opencl acpp-cuda\ndefault=dpcpp'
assert_compiler_plan amd all $'workers=dpcpp-opencl acpp-hip\ndefault=acpp-hip'
assert_compiler_plan opencl all $'workers=dpcpp-opencl\ndefault=dpcpp-opencl'
assert_compiler_plan all all \
  $'workers=oneapi dpcpp dpcpp-opencl acpp-cuda acpp-hip\ndefault=oneapi'
assert_compiler_plan nvidia acpp-cuda $'workers=acpp-cuda\ndefault=acpp-cuda'
assert_compiler_plan amd acpp-hip $'workers=acpp-hip\ndefault=acpp-hip'
if compiler_plan intel acpp-cuda >/dev/null 2>&1; then
  echo 'incompatible Linux compiler selector unexpectedly succeeded' >&2
  exit 1
fi
if compiler_plan intel_igpu oneapi >/dev/null 2>&1; then
  echo 'Intel integrated backend unexpectedly admitted the discrete worker' >&2
  exit 1
fi

build_run() {
  local name=$1
  shift
  "$cxx" "${flags[@]}" "$@" -o "$out/$name"
  "$out/$name"
}

# Print whole production declarations through the shared token-anchored extractor; a missing or
# ambiguous anchor fails the run. Indented anchors name nested members or statements exactly.
extract_cpp() {
  local name=$1 file=$2
  shift 2
  node "$root/tests/common/cpp-source.js" "$root/$file" "$@" > "$out/$name"
}

# Print the one #if..#endif group of a file that matches an awk regex. Production values selected
# by the preprocessor must be copied with their whole conditional; zero or several matches fail.
extract_conditional() {
  local pattern=$1 file=$2
  awk -v pattern="$pattern" '
    /^#if/ { group = ""; grouping = 1 }
    grouping { group = group $0 "\n" }
    /^#endif/ && grouping {
      grouping = 0
      if (group ~ pattern) { printf "%s", group; found++ }
    }
    END { if (found != 1) exit 1 }
  ' "$root/$file"
}

# Set profile_flags to the host-visible macros of one SYCL backend build profile.
profile_flags=()

set_profile_flags() {
  case "$1" in
    native) profile_flags=() ;;
    acpp) profile_flags=(-DMOM_SYCL_ADAPTIVECPP) ;;
    portable) profile_flags=(-DMOM_SYCL_PORTABLE_OPENCL) ;;
    cuda) profile_flags=(-DMOM_SYCL_HAS_CUDA) ;;
    hip) profile_flags=(-DMOM_SYCL_HAS_HIP) ;;
    acpp-cuda) profile_flags=(-DMOM_SYCL_ADAPTIVECPP -DMOM_SYCL_ADAPTIVECPP_CUDA) ;;
    *) echo "unknown SYCL profile: $1" >&2; return 1 ;;
  esac
}
sycl_profiles=(native acpp portable cuda hip acpp-cuda)

# Compile the production flush loops without importing SYCL or duplicating ownership. The compact seed's
# 16-byte quad flush (CUDA, HIP) and its word-wise flush are the two branches of one if/else.
extract_cpp beam_compact_vector_flush.inc sycl/beamhash3/compact-solver.inc \
  '      if (vector_flush && (sg_size & 3u) == 0) {'
extract_cpp beam_compact_word_flush.inc sycl/beamhash3/compact-solver.inc \
  '        for (unsigned r = subgroup; r < lsz; r += subgroups) {'
extract_cpp beam_generic_flush.inc sycl/beamhash3/generic-solver.inc \
  '        for (unsigned r = warp_id; r < lsz; r += wg_warps) {'
build_run beamhash3-scatter -UNDEBUG -I "$out" "$root/tests/native/beamhash3-scatter.cpp"
extract_cpp beam_workgroup_helpers.inc sycl/lib-internal.h 'inline bool mom_parse_env_ulong(' \
  'inline std::optional<bool> mom_env_flag(' 'inline bool sycl_local_memory_fits(' \
  'inline bool sycl_workgroup_fits(' 'inline unsigned sycl_default_workgroup('
build_run beamhash3-admission -UNDEBUG -I "$out" "$root/tests/native/beamhash3-admission.cpp"
set_profile_flags acpp-cuda
build_run beamhash3-admission-acpp-cuda -UNDEBUG "${profile_flags[@]}" -I "$out" \
  "$root/tests/native/beamhash3-admission.cpp"
extract_cpp sycl_env.inc sycl/lib-internal.h 'inline void mom_set_compile_options_env('
build_run sycl-env -UNDEBUG -pthread -I "$out" -I "$root/native" "$root/tests/native/sycl-env.cpp" \
  -Wl,--wrap=setenv

extract_cpp ethash_dag_words.inc sycl/ethash-dag.inc 'inline bool ethash_dag_words_addressable('
extract_cpp ethash_epoch_fits.inc sycl/lib-internal.h 'inline bool mom_ethash_epoch_fits('
build_run ethash-keccak -UNDEBUG -I "$root/xmrig" "$root/tests/native/ethash-keccak.cpp" \
  "$root/xmrig/base/crypto/keccak.cpp"
build_run ethash-dag-words -UNDEBUG -I "$out" "$root/tests/native/ethash-dag-words.cpp"
extract_cpp etchash_resolve_epochs.inc sycl/etchash/state.inc '  void resolve_epochs('
build_run etchash-epoch -UNDEBUG -I "$out" "$root/tests/native/etchash-epoch.cpp"
build_run job-refusal -UNDEBUG -std=c++20 "$root/tests/native/job-refusal.cpp"
# Etchash's AdaptiveCpp CUDA search kernels on host work-groups. The test defines the SYCL subset it uses, so its SYCL
# header stays empty; the kernels read DAG words through vector types.
etchash_search=etchash-search
mkdir -p "$out/$etchash_search/sycl"
printf '%s\n' '// Test-only: etchash-search.cpp defines the SYCL subset it uses.' > "$out/$etchash_search/sycl/sycl.hpp"
extract_conditional 'mom_sycl_portable_opencl = false' sycl/lib-internal.h > "$out/$etchash_search/opencl_policy.inc"
extract_cpp "$etchash_search/fast_mod_data.inc" sycl/lib-internal.h 'struct FastModData {'
printf ';\n' >> "$out/$etchash_search/fast_mod_data.inc"
extract_cpp "$etchash_search/fast_mod.inc" sycl/lib-internal.h 'inline uint32_t mom_clz32(' \
  'inline FastModData make_fast_mod_data(' 'inline size_t mom_round_up_size(' 'inline uint32_t fast_mod_dev(' \
  'inline uint32_t mom_select_from_group('
build_run "$etchash_search-acpp-cuda" -std=c++20 -pthread -fno-strict-aliasing -Wno-unknown-pragmas \
  -I "$out/$etchash_search" "$root/tests/native/etchash-search.cpp"

build_run cn-gpu-launch "$root/tests/native/cn-gpu-launch.cpp"
build_run cn-gpu-keccak -std=c++20 "$root/tests/native/cn-gpu-keccak.cpp"
build_run cn-gpu-keccak-cuda -std=c++20 -D__NVPTX__ "$root/tests/native/cn-gpu-keccak.cpp"
build_run cn-gpu-keccak-opencl -std=c++20 -DMOM_SYCL_PORTABLE_OPENCL \
  "$root/tests/native/cn-gpu-keccak.cpp"
build_run cn-gpu-reductions -std=c++20 "$root/tests/native/cn-gpu-reductions.cpp"
build_run jit-cache -pthread "$root/tests/native/jit-cache.cpp"
build_run device-state -pthread "$root/tests/native/device-state.cpp"
build_run pow-intensity "$root/tests/native/pow-intensity.cpp"
build_run c29-cycle "$root/tests/native/c29-cycle.cpp"
build_run c29-recovery-range "$root/tests/native/c29-recovery-range.cpp"
mkdir -p "$out/c29-teardown"
extract_cpp c29-teardown/env_flag.inc sycl/lib-internal.h 'inline std::optional<bool> mom_env_flag('
extract_cpp c29-teardown/cleanup.inc sycl/lib-internal.h \
  'inline void sycl_log_cleanup_exception(' 'inline void sycl_cleanup_noexcept('
extract_cpp c29-teardown/teardown.inc sycl/c29/state.inc '  ~C29State('
build_run c29-state-teardown -UNDEBUG -I "$out/c29-teardown" "$root/tests/native/c29-state-teardown.cpp"
build_run job-boundary -I "$root/native" "$root/tests/native/job-boundary.cpp"
build_run hashrate-sampling "$root/tests/native/hashrate-sampling.cpp"
build_run walahash-fixed-acpp -std=c++20 -Wno-unknown-pragmas -Wno-unused-function \
  "$root/tests/native/walahash-fixed.cpp"
build_run walahash-fixed-dpcpp -std=c++20 -Wno-unknown-pragmas -Wno-unused-function \
  -DTEST_WALAHASH_DPCPP "$root/tests/native/walahash-fixed.cpp"

build_run progpow-epoch "$root/tests/native/progpow-epoch.cpp"
# The ProgPoW period bundle cache and the AdaptiveCpp CUDA worker's search form: the production gate, bundle key and
# device search on mocked sub-groups.
form=kawpow-search-form
mkdir -p "$out/$form.inc"
extract_cpp "$form.inc/bundle_cache.inc" sycl/kawpow/state.inc '  void ensure_period_bundle('
extract_cpp "$form.inc/fast_mod.inc" sycl/lib-internal.h 'struct FastModData {'
printf ';\n' >> "$out/$form.inc/fast_mod.inc"
extract_cpp "$form.inc/fast_mod_helpers.inc" sycl/lib-internal.h 'inline uint32_t mom_clz32(' \
  'inline FastModData make_fast_mod_data(' 'inline uint32_t fast_mod_dev('
cat "$out/$form.inc/fast_mod_helpers.inc" >> "$out/$form.inc/fast_mod.inc"
extract_cpp "$form.inc/env_flag.inc" sycl/lib-internal.h 'inline std::optional<bool> mom_env_flag(' \
  'inline bool mom_parse_env_ulong(' 'inline bool mom_parse_env_u32('
extract_cpp "$form.inc/stream_dag.inc" sycl/nvidia-features.h 'constexpr bool kawpow_stream_dag(' \
  'constexpr bool kawpow_overlap_form(' 'constexpr bool kawpow_overlap_cold_words(' \
  'constexpr bool kawpow_guarded_dag(' 'constexpr bool meowpow_workgroup_256('
extract_cpp "$form.inc/overlap_gate.inc" sycl/kawpow/state.inc 'static std::optional<unsigned> kawpow_form_override(' \
  'static unsigned kawpow_form(' 'static uint32_t kawpow_l2_keep_pages(' 'static unsigned kawpow_default_workgroup('
set_profile_flags acpp-cuda
build_run "$form" -UNDEBUG -pthread -Wno-unknown-pragmas -Wno-unused-function "${profile_flags[@]}" -I "$out/$form.inc" \
  "$root/tests/native/$form.cpp"

build_run pearlhash-seed "$root/tests/reference/pearlhash-seed.cpp"
build_run pearlhash-jackpot "$root/tests/native/pearlhash-jackpot.cpp"
build_run pearlhash-plain-proof "$root/tests/native/pearlhash-plain-proof.cpp"
build_run pearlhash-v4 "$root/tests/native/pearlhash-v4.cpp"
extract_cpp pearlhash_v4_claims.inc sycl/pearlhash/v4-dispatch.inc '  bool claim_stale(' \
  '  static size_t drop_missed(' '  void submit(' '  int take_claims('
build_run pearlhash-v4-claims -UNDEBUG -pthread -I "$out" "$root/tests/native/pearlhash-v4-claims.cpp"

# Intel geometry, large-GRF and exchange policy under every backend profile. Its own include
# directory keeps the test-only SYCL property-header stub away from the other fixtures.
geometry=intel-geometry
mkdir -p "$out/$geometry/sycl/ext/intel/experimental"
printf '%s\n' '// Test-only property-header presence; no SYCL API implementation.' > \
  "$out/$geometry/sycl/ext/intel/experimental/grf_size_properties.hpp"
extract_cpp "$geometry/intel_geometry_helper.inc" sycl/lib-internal.h \
  'inline unsigned mom_intel_eu_simd_width('
# Keep the actual large-GRF build guard and complete wrapper; the fixture mocks only submission.
extract_conditional '#define MOM_ZELHASH_INTEL_LARGE_GRF' sycl/zelhash/zelhash.cpp \
  > "$out/$geometry/zelhash_generator_guard.inc"
extract_conditional 'static bool zelhash_tail_hash_gen_fill' sycl/zelhash/generation.inc \
  > "$out/$geometry/zelhash_tail_hash_gate.inc"
extract_cpp "$geometry/zelhash_generator_dispatch.inc" sycl/zelhash/generation.inc \
  'static sycl::event submit_gen_fill('
extract_cpp "$geometry/env_flag.inc" sycl/lib-internal.h 'inline std::optional<bool> mom_env_flag('
extract_cpp "$geometry/usm_owner.inc" sycl/lib-internal.h \
  'inline void sycl_log_cleanup_exception(' 'inline void sycl_cleanup_noexcept(' 'class UsmPtr {'
printf ';\n' >> "$out/$geometry/usm_owner.inc"
extract_cpp "$geometry/usm_alloc.inc" sycl/lib-internal.h \
  'UsmPtr<T> mom_usm_alloc(' 'inline void mom_clear_async_errors('
grep -m1 '^constexpr std::uint32_t kMaxHostEdges = ' "$root/sycl/c30/c30.cpp" > "$out/$geometry/c30_host_edges.inc"
extract_cpp "$geometry/c30_device_memory.inc" sycl/c30/c30.cpp 'struct DeviceMemory {'
printf ';\n' >> "$out/$geometry/c30_device_memory.inc"
extract_cpp "$geometry/kawpow_exchange_policy.inc" sycl/kawpow/state.inc \
  'static bool kawpow_default_subgroup_exchange('
for profile in "${sycl_profiles[@]}"; do
  set_profile_flags "$profile"
  printf '%s %s: ' "$geometry" "$profile"
  build_run "$geometry-$profile" "${profile_flags[@]}" -I "$out/$geometry" \
    "$root/tests/native/intel-geometry.cpp"
done

# Zelhash production geometry and scalar record arithmetic: layout.inc through its leaf decoder.
# The vector stores after it use clang-only types and are covered by full SYCL compilation instead.
zelhash=zelhash-layout
mkdir -p "$out/$zelhash"
node -e '
  const fs = require("node:fs"), {extractCppBlock} = require(process.argv[1]);
  const source = fs.readFileSync(process.argv[2], "utf8");
  const block = extractCppBlock(source, process.argv[3]);
  process.stdout.write(source.slice(0, source.indexOf(block) + block.length));
' "$root/tests/common/cpp-source.js" "$root/sycl/zelhash/layout.inc" \
  'inline uint32_t dense_l0_load_index(' > "$out/$zelhash/zelhash_layout_math.inc"
extract_cpp "$zelhash/zelhash_compact_store.inc" sycl/zelhash/layout.inc \
  'inline void dense_l0_store_compact('
extract_cpp "$zelhash/zelhash_recovery_leaf.inc" sycl/zelhash/recovery.inc \
  '        if (lid < PROOF && valid[0]) {'
extract_cpp "$zelhash/in_order_state.inc" sycl/lib-internal.h 'inline sycl::property_list mom_in_order_properties(' \
  'struct MomInOrderState {'
printf ';\n' >> "$out/$zelhash/in_order_state.inc"
extract_cpp "$zelhash/zelhash_state.inc" sycl/zelhash/state.inc 'unsigned zelhash_slot_capacity(' \
  'static unsigned zelhash_configured_slots(' 'class State : public MomInOrderState {'
printf ';\n' >> "$out/$zelhash/zelhash_state.inc"
extract_cpp "$zelhash/usm_ptr.inc" sycl/lib-internal.h 'class UsmPtr {'
printf ';\n' >> "$out/$zelhash/usm_ptr.inc"
extract_cpp "$zelhash/usm_alloc.inc" sycl/lib-internal.h 'UsmPtr<T> mom_usm_alloc(' \
  'inline uint64_t mom_now_ms(' 'class MomSyclRateWindow {'
printf ';\n' >> "$out/$zelhash/usm_alloc.inc"
cat "$out/$zelhash/usm_alloc.inc" >> "$out/$zelhash/usm_ptr.inc"
extract_cpp "$zelhash/ulong_parser.inc" sycl/lib-internal.h 'inline bool mom_parse_env_ulong('
extract_cpp "$zelhash/usm_policy.inc" sycl/lib-internal.h 'inline bool mom_io_usm_shared(' \
  'inline void mom_require_io_usm('
for profile in "${sycl_profiles[@]}"; do
  set_profile_flags "$profile"
  printf '%s %s: ' "$zelhash" "$profile"
  build_run "$zelhash-$profile" -std=c++20 "${profile_flags[@]}" -I "$out/$zelhash" \
    "$root/tests/native/zelhash-layout.cpp"
  printf '%s %s-state: ' "$zelhash" "$profile"
  build_run "$zelhash-$profile-state" -std=c++20 "${profile_flags[@]}" -I "$out/$zelhash" \
    "$root/tests/native/zelhash-state.cpp"
done

build_run zhash-core "$root/tests/native/zhash-core.cpp"
build_run zhash-core-hip -DMOM_SYCL_HAS_HIP "$root/tests/native/zhash-core.cpp"
build_run zhash-session "$root/tests/native/zhash-session.cpp"
build_run zhash-session-hip -DMOM_SYCL_HAS_HIP "$root/tests/native/zhash-session.cpp"
build_run zhash-session-acpp-cuda -DMOM_SYCL_ADAPTIVECPP -DMOM_SYCL_ADAPTIVECPP_CUDA \
  "$root/tests/native/zhash-session.cpp"
build_run zhash-core-intel -DMOM_SYCL_INTEL_LAYOUT -DMOM_ZHASH_INTEL_LATE_BUCKETS \
  "$root/tests/native/zhash-core.cpp"
build_run zhash-session-intel -D__INTEL_LLVM_COMPILER -DMOM_ZHASH_INTEL_LATE_BUCKETS \
  "$root/tests/native/zhash-session.cpp"
# ZHash's parent-bin records: bit budgets, pack/unpack and the recovery against slot records, on host work-groups with
# the test-defined SYCL subset (an empty SYCL header).
zhash_bins=zhash-parent-bins
mkdir -p "$out/$zhash_bins/sycl"
printf '%s\n' '// Test-only: host-sycl.h defines the SYCL subset.' > "$out/$zhash_bins/sycl/sycl.hpp"
build_run "$zhash_bins-hip" -std=c++20 -pthread -Wno-unknown-pragmas -DMOM_SYCL_HAS_HIP -I "$out/$zhash_bins" \
  "$root/tests/native/zhash-parent-bins.cpp"
build_run "$zhash_bins-intel" -std=c++20 -pthread -Wno-unknown-pragmas -DMOM_SYCL_INTEL_LAYOUT \
  -DMOM_ZHASH_INTEL_LATE_BUCKETS -I "$out/$zhash_bins" "$root/tests/native/zhash-parent-bins.cpp"
# ZHash's AdaptiveCpp CUDA partition plans: Session's plan, dispatch and admission members run the production rounds
# on host work-groups. The test defines the SYCL subset it uses, so its SYCL header stays empty.
zhash_plans=zhash-partition
mkdir -p "$out/$zhash_plans/sycl"
printf '%s\n' '// Test-only: zhash-partition.cpp defines the SYCL subset it uses.' > "$out/$zhash_plans/sycl/sycl.hpp"
extract_cpp "$zhash_plans/solution.inc" sycl/zhash/session.h 'struct Solution {'
extract_cpp "$zhash_plans/run_report.inc" sycl/zhash/session.h 'struct RunReport {'
extract_cpp "$zhash_plans/plan.inc" sycl/zhash/session.h '  enum class CudaPartitionPlan {'
for declaration in solution run_report plan; do printf ';\n' >> "$out/$zhash_plans/$declaration.inc"; done
extract_cpp "$zhash_plans/members.inc" sycl/zhash/session.h \
  '  static constexpr CudaPartitionPlan cuda_partition_plan(' '  static constexpr std::size_t cached_local_bytes(' \
  '  static constexpr unsigned cached_partitions(' '  sycl::event submit_split_round(' \
  '  sycl::event submit_later_round(' '  sycl::event submit_zero_root_round(' '  bool admit(RunReport& report) {' \
  '  bool admit_parents(RunReport& report) {' '  RunReport& capacity_report('
set_profile_flags acpp-cuda
build_run "$zhash_plans-acpp-cuda" -std=c++20 -pthread -Wno-unknown-pragmas "${profile_flags[@]}" \
  -I "$out/$zhash_plans" "$root/tests/native/zhash-partition.cpp"
# Equihash 192,7's CUDA bin ranges of the AdaptiveCpp CUDA build: Session's ranged rounds run on host work-groups
# against the flat rounds, with the same test-defined SYCL subset.
equihash_ranges=equihash192-7-ranges
mkdir -p "$out/$equihash_ranges/sycl"
cp "$out/$zhash_plans/sycl/sycl.hpp" "$out/$equihash_ranges/sycl/sycl.hpp"
extract_cpp "$equihash_ranges/staged_arena.inc" sycl/equihash192-7/layout.h 'struct StagedArenaLayout {'
extract_cpp "$equihash_ranges/launch_layout.inc" sycl/equihash192-7/layout.h 'struct LaunchLayout : Layout {'
for declaration in staged_arena launch_layout; do printf ';\n' >> "$out/$equihash_ranges/$declaration.inc"; done
extract_cpp "$equihash_ranges/members.inc" sycl/equihash192-7/session.h \
  '  static constexpr bool cuda_ranges_sm(' '  static constexpr bool cuda_wide_ranges_sm(' \
  '  static constexpr unsigned cuda_range_partitions(' '  static constexpr unsigned cuda_cached_partitions('
build_run "$equihash_ranges-acpp-cuda" -std=c++20 -pthread -Wno-unknown-pragmas "${profile_flags[@]}" \
  -I "$out/$equihash_ranges" "$root/tests/native/equihash192-7-ranges.cpp"
extract_cpp local_memory_fits.inc sycl/lib-internal.h 'inline bool sycl_local_memory_fits('
extract_cpp equihash192-7-layout.inc sycl/equihash192-7/layout.h 'struct BucketLayout {'
printf ';\n' >> "$out/equihash192-7-layout.inc"
extract_conditional 'constexpr unsigned ProductionSlotsPerBucket =' sycl/equihash192-7/layout.h \
  >> "$out/equihash192-7-layout.inc"
extract_cpp equihash192-7-admission.inc sycl/equihash192-7/equihash192-7.cpp \
  'unsigned equihash192_7_intensity('
extract_cpp zhash_admission.inc sycl/zhash/zhash.cpp 'unsigned zhash_intensity('
build_run equihash-admission -UNDEBUG -I "$out" "$root/tests/native/equihash-admission.cpp"
build_run equihash-admission-hip -UNDEBUG -DMOM_SYCL_HAS_HIP -I "$out" \
  "$root/tests/native/equihash-admission.cpp"
build_run equihash-admission-intel -UNDEBUG -D__INTEL_LLVM_COMPILER -DMOM_ZHASH_INTEL_LATE_BUCKETS \
  -I "$out" "$root/tests/native/equihash-admission.cpp"
build_run equihash-admission-intel-unbranded -UNDEBUG -DMOM_SYCL_INTEL_LAYOUT \
  -DMOM_ZHASH_INTEL_LATE_BUCKETS -I "$out" "$root/tests/native/equihash-admission.cpp"
build_run equihash192-7-core "$root/tests/native/equihash192-7-core.cpp"
build_run equihash192-7-core-intel -D__INTEL_LLVM_COMPILER \
  "$root/tests/native/equihash192-7-core.cpp"
build_run equihash192-7-core-intel-unbranded -DMOM_SYCL_INTEL_LAYOUT \
  "$root/tests/native/equihash192-7-core.cpp"
build_run equihash192-7-compact-hip -I "$root" -DMOM_SYCL_HAS_HIP \
  "$root/tests/native/equihash192_7_compact.cpp"
build_run equihash192-7-compact-intel -I "$root" -DMOM_SYCL_INTEL_LAYOUT \
  "$root/tests/native/equihash192_7_compact.cpp"
build_run zhash-session-intel-unbranded -DMOM_SYCL_INTEL_LAYOUT -DMOM_ZHASH_INTEL_LATE_BUCKETS \
  "$root/tests/native/zhash-session.cpp"
build_run equihash192-7-core-spir -D__SYCL_DEVICE_ONLY__ -D__SPIR__ \
  "$root/tests/native/equihash192-7-core.cpp"
build_run zhash-core-spir -D__SYCL_DEVICE_ONLY__ -D__SPIR__ \
  "$root/tests/native/zhash-core.cpp"
build_run c30-host -I "$root/xmrig" -I "$root/sycl/c30" \
  "$root/sycl/c30/host.cpp" \
  "$root/tests/native/c30-host.cpp" \
  "$root/xmrig/crypto/randomx/blake2/blake2b.c" \
  "$root/xmrig/base/crypto/keccak.cpp"
build_run c30-layout-hip -DMOM_C30_TEST_BUCKET_BITS=12 "$root/tests/native/c30-layout.cpp"
build_run c30-layout-default -DMOM_C30_TEST_BUCKET_BITS=13 "$root/tests/native/c30-layout.cpp"
# C30's seed and dense trim rounds on host work-groups: device.inc from its start through c30_trim, with host.cpp's
# edge() to spot-check the reference graph and the production mom_env_flag. The Intel worker build spaces the bucket
# counters for real and adds c30_seed_registers. The AdaptiveCpp CUDA worker build adds c30_seed_staggered on host
# warps.
c30_trim=c30-trim
mkdir -p "$out/$c30_trim"
node -e '
  const { readSyclSource, extractCppBlock } = require(process.argv[1]);
  const source = readSyclSource(process.argv[2]);
  const block = extractCppBlock(source, process.argv[3]);
  process.stdout.write(source.slice(0, source.indexOf(block) + block.length) + "} // namespace\n");
' "$root/tests/common/cpp-source.js" "$root/sycl/c30/device.inc" 'sycl::event c30_trim(' \
  > "$out/$c30_trim/c30_device.inc"
extract_cpp "$c30_trim/c30_sip_key.inc" sycl/c30/host.h 'struct SipKey {'
extract_cpp "$c30_trim/c30_endpoints.inc" sycl/c30/host.h 'struct Endpoints {'
for declaration in sip_key endpoints; do printf ';\n' >> "$out/$c30_trim/c30_$declaration.inc"; done
extract_cpp "$c30_trim/c30_host_edge.inc" sycl/c30/host.cpp 'std::uint64_t rotate_left(' 'Endpoints edge('
extract_cpp "$c30_trim/c30_env_flag.inc" sycl/lib-internal.h 'inline std::optional<bool> mom_env_flag('
build_run "$c30_trim-native" -std=c++20 -pthread -I "$out/$c30_trim" "$root/tests/native/c30-trim.cpp"
build_run "$c30_trim-intel" -std=c++20 -pthread -DMOM_C30_INTEL_LARGE_GRF -I "$out/$c30_trim" \
  "$root/tests/native/c30-trim.cpp"
build_run "$c30_trim-acpp-cuda" -std=c++20 -pthread -Wno-unknown-pragmas -DMOM_SYCL_ADAPTIVECPP \
  -DMOM_SYCL_ADAPTIVECPP_CUDA -I "$out/$c30_trim" "$root/tests/native/c30-trim.cpp"
build_run nvidia-features "$root/tests/native/nvidia-features.cpp"
build_run nvidia-dot "$root/tests/native/nvidia-dot.cpp"
build_run amd-features "$root/tests/native/amd-features.cpp"
build_run workgroup-limits "$root/tests/native/workgroup-limits.cpp"
build_run pearlhash-esimd-route "$root/tests/native/pearlhash-esimd-route.cpp"
build_run pearlhash-f16-matrix "$root/tests/native/pearlhash-f16-matrix.cpp"
build_run octopus-validation "$root/tests/native/octopus-validation.cpp"
build_run nexapow-recorded "$root/tests/native/nexapow-recorded.cpp"
build_run nexapow-fixed-base "$root/tests/native/nexapow-fixed-base.cpp"
build_run nexapow-glv "$root/tests/native/nexapow-glv.cpp"
build_run cpu-scheduling -std=c++20 "$root/tests/native/cpu-scheduling.cpp"
build_run verthash-data -std=c++20 -pthread "$root/tests/native/verthash-data.cpp"
build_run hamsi-table -std=c++20 "$root/tests/native/hamsi-table.cpp" \
  "$root/xmrig/crypto/ghostrider/sph_hamsi_table.cpp"

commit3=sycl-commit3-fixes
mkdir -p "$out/$commit3"
extract_cpp "$commit3/hip_module.inc" sycl/hiprtc-api.h 'inline bool hip_load_module(' 'class HipModule {'
printf ';\n' >> "$out/$commit3/hip_module.inc"
extract_cpp "$commit3/usm.inc" sycl/lib-internal.h \
  'inline void sycl_log_cleanup_exception(' 'inline void sycl_cleanup_noexcept(' 'class UsmPtr {'
printf ';\n' >> "$out/$commit3/usm.inc"
extract_cpp "$commit3/usm_helpers.inc" sycl/lib-internal.h \
  'UsmPtr<T> mom_usm_alloc(' 'inline void mom_clear_async_errors(' 'UsmPtr<T> mom_usm_try_alloc(' \
  'struct MomQueuedSlotPair {'
printf ';\n' >> "$out/$commit3/usm_helpers.inc"
node -e '
  const fs = require("node:fs"), source = fs.readFileSync(process.argv[1], "utf8");
  const start = source.indexOf("        size_t a_offset[ER], b_offset[EC];");
  const end = source.indexOf("        uint32_t acc[ER][EC];", start);
  if (start < 0 || end <= start) throw new Error("Failed to slice pearlhash offsets");
  process.stdout.write(source.slice(start, end));
' "$root/sycl/pearlhash/sycl-search.inc" > "$out/$commit3/pearlhash_offsets.inc"
build_run "$commit3-host" -UNDEBUG -I "$out/$commit3" -I "$root/sycl" "$root/tests/native/sycl-commit3-fixes.cpp"

# Consensus references complement the production helper/session regressions above.
build_run nexapow-reference "$root/tests/reference/nexapow-echelon.cpp"
build_run octopus-reference "$root/tests/reference/octopus-conflux.cpp"
build_run c30-reference -I "$root/xmrig" "$root/tests/reference/c30-cortex.cpp" \
  "$root/xmrig/crypto/randomx/blake2/blake2b.c" "$root/xmrig/base/crypto/keccak.cpp"

# Preserve each former standalone target's compiler policy, including the operation
# differential build and its separate standards-only implementation variant.
flags=(-std=c++17 -O2 -Wall -Wextra -Werror)
build_run zhash-reference "$root/tests/reference/zhash-144-5.cpp"
build_run equihash192-7-reference "$root/tests/reference/equihash192-7-zclassic.cpp"
flags=(-std=c++20 -O2)
build_run xelishashv3-operations "$root/tests/logic/xelishashv3-operations.cpp"
build_run xelishashv3-operations-portable -DMOM_SYCL_PORTABLE_OPENCL \
  "$root/tests/logic/xelishashv3-operations.cpp"

echo 'Host correctness tests passed'
