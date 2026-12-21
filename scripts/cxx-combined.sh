#!/usr/bin/env bash
# Dual-compiler wrapper for the Option C combined build (one mom.node for Intel + NVIDIA).
# node-gyp drives the whole build through a single $CXX/$LINK; this wrapper inspects each
# invocation and routes it to the right toolchain:
#
#   * final link (-shared / -o *.node)  -> nightly clang -fsycl  (only clang embeds the
#                                          spir64 + nvptx device images; also pulls in the
#                                          oneAPI compiler runtime so icx-built objects
#                                          resolve libsvml/libirc/libimf symbols)
#   * a sycl/*.cpp SYCL translation unit -> nightly clang        (binding.gyp already put
#                                          -fsycl on the command for the `sycl` target)
#   * everything else (CPU/host objects) -> oneAPI icpx          (keeps the icx-only
#                                          RandomX codegen advantage)
#
# CC stays icx directly (all .c sources are host code). Both compilers are intel/llvm-based
# and ABI-compatible, so cross-linking icx objects with a clang -fsycl link is sound.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/build-helpers.sh"

DPCPP="${MOM_DPCPP_ROOT:-/opt/dpcpp}"
CLANGXX="$DPCPP/bin/clang++"
ICPX="${MOM_ICPX:-icpx}"
# AOT targets baked into the SYCL device objects and the final link: Intel SPIR-V + NVIDIA PTX.
# Default to ONE low NVIDIA arch (sm_80): a multi-arch nvptx fatbin is mis-selected at runtime by the
# nightly clang (CUDA_ERROR_NO_BINARY), while a single sm_80 image's forward-compatible PTX is JIT'd
# by the driver to the real GPU at load -- one build runs natively on Ampere/Ada/Hopper. The build
# orchestrator owns this default; requiring its exported value prevents compile/link target drift.
: "${MOM_COMBINED_TARGETS:?MOM_COMBINED_TARGETS must be set by combined-build.sh}"
TARGETS="$MOM_COMBINED_TARGETS"
# Keep the embedded NVIDIA PTX at ISA 8.5 whatever the CUDA toolkit (scripts/native-gpu-build.js dpcppCudaPtxFlags).
cuda_ptx_args=()
case ",$TARGETS," in *,nvidia_gpu_*) cuda_ptx_args=(--cuda-feature=+ptx85) ;; esac
intel_aot_args=()
intel_aot_device="${MOM_INTEL_AOT_DEVICE:-}"
if [ -n "$intel_aot_device" ]; then
  case ",$TARGETS," in
    *,spir64_gen,*) ;;
    *)
      echo "MOM_INTEL_AOT_DEVICE requires spir64_gen in MOM_COMBINED_TARGETS" >&2
      exit 2
      ;;
  esac
  [ -x /usr/bin/ocloc ] || {
    echo "MOM_INTEL_AOT_DEVICE requires the pinned /usr/bin/ocloc" >&2
    exit 2
  }
  # oneAPI setvars exposes an older VTune-private ocloc first. Use the compute-runtime-matched
  # package explicitly for AOT so the compiler recognizes the same devices as the runtime.
  export PATH="/usr/bin:$PATH"
  intel_aot_args=(-Xsycl-target-backend=spir64_gen "-device $intel_aot_device")
fi
spirv_translator_args=()
if [ "${MOM_DPCPP_IMPL:-dpcpp-combined}" = dpcpp-opencl ]; then
  # Keep the fallback image within the portable OpenCL SPIR-V environment. The translator otherwise
  # preserves LLVM alias scopes as SPV_INTEL_memory_access_aliasing, which Rusticl and other
  # standards-only consumers are not required to accept. SPIR-V 1.3 also expresses subgroup
  # operations in the core language, avoiding the older translator's SPV_INTEL_subgroups fallback.
  # Each -Xspirv-translator forwards one argument, so repeat it for both options.
  spirv_translator_args=(-Xspirv-translator=spir64
    --spirv-max-version=1.3
    -Xspirv-translator=spir64
    --spirv-ext=-SPV_INTEL_memory_access_aliasing,-SPV_INTEL_subgroups,-SPV_KHR_expect_assume,-SPV_KHR_linkonce_odr)
fi

is_link=0 is_compile=0 src=""
for a in "$@"; do
  case "$a" in
    -shared)               is_link=1 ;;
    *.node)                is_link=1 ;;
    -c)                    is_compile=1 ;;
    *.cpp|*.cc|*.cxx|*.C)  src="$a" ;;
  esac
done

log() { [ -n "${MOM_COMBINED_LOG:-}" ] && echo "$1" >>"$MOM_COMBINED_LOG" || true; }

if [ "$is_link" = 1 ]; then
  log "LINK   -> clang -fsycl"
  # binding.gyp passes -Wl,--disable-new-dtags, so every -rpath becomes DT_RPATH (outranks
  # LD_LIBRARY_PATH, searched in link order). The nightly lib dir MUST come first: the binary
  # is linked against the nightly libsycl.so.9, whose SONAME collides with oneAPI's, and only
  # the nightly one carries the CUDA/Level-Zero UR adapters. The oneAPI compiler dir comes
  # after, only to resolve the libsvml/libimf/libintlc symbols the icx host objects reference.
  rpaths=("-Wl,-rpath,$DPCPP/lib")
  intel_libs=()
  if [ -n "${CMPLR_ROOT:-}" ] && [ -d "$CMPLR_ROOT/lib" ]; then
    rpaths+=("-L$CMPLR_ROOT/lib" "-Wl,-rpath,$CMPLR_ROOT/lib")
    # icx lowers memcpy/memset etc. to libirc helpers (_intel_fast_memcpy), and emits
    # libsvml/libimf/libintlc math calls. clang won't auto-pull these, so link them
    # explicitly AFTER the object group ("$@" ends with gyp's object group + ldflags) so
    # the referenced symbols are resolved. Prefer the STATIC Intel runtime (.a) for the libs
    # that ship one (imf/svml/irng/irc) so mom.node carries no libimf/libsvml/libirng/libirc.so
    # deps to bundle; libintlc ships only a .so, so it stays dynamic. libstdc++/libgcc stay
    # dynamic too -- they share C++ exceptions/RTTI across the boundary with the bundled
    # libsycl.so, where two static copies would break unwinding.
    intel_libs=(-Wl,-Bstatic -limf -lsvml -lirng -lirc -Wl,-Bdynamic -lintlc)
  fi
  # The device-code link emits one image per kernel and target and, by default, compiles them one after
  # another. That step, not the changed translation unit, dominates an incremental rebuild: 780 s for one
  # touched SYCL file with the default three targets, 344 s with sixteen jobs. MOM_SYCL_LINK_JOBS=1 keeps
  # the serial link.
  link_jobs=${MOM_SYCL_LINK_JOBS:-${JOBS:-1}}
  parallel_link=()
  if [[ $link_jobs =~ ^[1-9][0-9]*$ ]] && [ "$link_jobs" -gt 1 ]; then
    parallel_link=(-fsycl-max-parallel-link-jobs="$link_jobs")
  fi
  exec "$CLANGXX" -fsycl -fsycl-targets="$TARGETS" "${spirv_translator_args[@]}" \
    "${intel_aot_args[@]}" "${cuda_ptx_args[@]}" "${parallel_link[@]}" \
    "${rpaths[@]}" "$@" "${intel_libs[@]}"
fi

# node-gyp runs make from build/, so the SYCL sources arrive as ../sycl/foo.cpp (or an
# absolute path); match any path component "sycl/" so they route to clang, not just a
# leading "sycl/".
if [ "$is_compile" = 1 ] && [[ "$src" == sycl/*.cpp || "$src" == */sycl/*.cpp ]]; then
  # pearlhash/v4-search.cpp is the PearlHash V4 (FP8) search: a block-scaled MMA only sm_120a accepts. The old
  # offload model links every nvptx translation unit into one sm_80 image, so this file gets its own device link
  # (-fsycl-link) and only its host half plus that wrapped image reach the worker link, leaving every other image
  # byte for byte. It needs a CUDA 12.8+ root (MOM_SM120A_CUDA_ROOT); without one it builds as an unsupported stub.
  if [[ "$src" == *pearlhash/v4-search.cpp ]]; then
    if [ -z "${MOM_SM120A_CUDA_ROOT:-}" ]; then
      log "SYCL   -> clang   : $src (no sm_120a toolchain: V4 stub)"
      mom_compile_sycl_dependencies "$TARGETS" "$script_dir/linux-build-state.js" "$CLANGXX" -fsycl-targets="$TARGETS" \
        -DMOM_PEARLHASH_V4_NO_SEARCH "$@"
      exit $?
    fi
    [ -x "$MOM_SM120A_CUDA_ROOT/bin/ptxas" ] || { echo "MOM_SM120A_CUDA_ROOT has no bin/ptxas" >&2; exit 2; }
    out="" previous="" compile_args=()
    for a in "$@"; do
      if [ "$previous" = -o ]; then out=$a; compile_args+=("$out.bundle.o"); else compile_args+=("$a"); fi
      previous=$a
    done
    [ -n "$out" ] || { echo "v4-search.cpp compile has no -o output" >&2; exit 2; }
    sm120a=(-fsycl-targets=nvptx64-nvidia-cuda -Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=sm_120a
      "--cuda-path=$MOM_SM120A_CUDA_ROOT")
    log "SYCL   -> clang   : $src (sm_120a, own device link)"
    rm -f -- "$out.bundle.o" "$out.image.o" "$out.host.o"
    mom_compile_sycl_dependencies nvptx64-nvidia-cuda "$script_dir/linux-build-state.js" "$CLANGXX" "${sm120a[@]}" \
      "${compile_args[@]}"
    "$CLANGXX" -fsycl "${sm120a[@]}" -fsycl-link "$out.bundle.o" -o "$out.image.o"
    "$DPCPP/bin/clang-offload-bundler" -unbundle -type=o -targets=host-x86_64-unknown-linux-gnu \
      -input="$out.bundle.o" -output="$out.host.o"
    ld -r "$out.host.o" "$out.image.o" -o "$out"
    rm -f -- "$out.bundle.o" "$out.image.o" "$out.host.o"
    exit 0
  fi
  # pearlhash/esimd.cpp is the Intel ESIMD search, which can't share -fsycl-targets with nvptx, so build
  # it spir64-only; everything else gets the full spir64+nvptx target set.
  if [[ "$src" == *pearlhash/esimd.cpp ]]; then
    log "SYCL   -> clang   : $src (spir64-only ESIMD)"
    mom_compile_sycl_dependencies spir64 "$script_dir/linux-build-state.js" "$CLANGXX" -fsycl-targets=spir64 "$@"
    exit $?
  fi
  source_args=()
  if [ -n "$intel_aot_device" ] && [[ "$src" == *sycl/zhash/zhash.cpp ]]; then
    # Keep this AOT experiment on the accepted Intel B13 arena. The combined build normally uses
    # the portable B12 layout because its one translation unit also targets NVIDIA.
    source_args=(-DMOM_ZHASH_INTEL_LATE_BUCKETS)
  fi
  log "SYCL   -> clang   : $src"
  mom_compile_sycl_dependencies "$TARGETS" "$script_dir/linux-build-state.js" "$CLANGXX" -fsycl-targets="$TARGETS" "${intel_aot_args[@]}" "${cuda_ptx_args[@]}" "${source_args[@]}" "$@"
  exit $?
fi

[ "$is_compile" = 1 ] && log "HOST   -> icpx    : $src"
exec "$ICPX" "$@"
