{
  "variables": {
    # SYCL implementation selector. Default "dpcpp" (Intel oneAPI DPC++) keeps the
    # existing Intel Linux and Windows builds byte-for-byte unchanged. The NVIDIA
    # build runs `node-gyp configure -- -Dmom_sycl_impl=dpcpp-cuda` to compile
    # the same SYCL sources with the DPC++ CUDA backend.
    "mom_sycl_impl%": "dpcpp",
    # CUDA AOT target arch for mom_sycl_impl=dpcpp-cuda. A single low arch (sm_80, Ampere), NOT a
    # multi-arch list: the nightly clang mis-selects a multi-nvptx-target fatbin at runtime (every
    # algo CUDA_ERROR_NO_BINARY on an sm_89 device), whereas a single sm_80 image's forward-compatible
    # PTX is JIT'd by the driver to the actual GPU at load -- so one sm_80 build runs natively on
    # Ampere/Ada/Hopper (verified on an L4/sm_89 at full perf). sm_80 is also the floor for pearlhash's
    # int8 mma.m16n8k32. Override e.g. -Dmom_cuda_arch=nvidia_gpu_sm_90 to pin a single newer arch.
    # (Blackwell sm_120 needs a CUDA 12.8+ toolkit.)
    "mom_cuda_arch%": "nvidia_gpu_sm_80",
    # The Windows-only Core archive is opt-in so the Engineering addon graph remains unchanged.
    "mom_native_core%": 0,
    "mom_native_intel%": 0,
    # Native Core needs libuv declarations, not the Node addon header search path.
    "mom_native_uv_include%": "",
    "mom_core_sources": [
      "native/core.cpp",
      "native/xmrig-compat.cpp",
      "native/job.cpp",

      "xmrig/crypto/common/VirtualMemory.cpp",
      "xmrig/crypto/common/HugePagesInfo.cpp",
      "xmrig/base/crypto/keccak.cpp",
      "xmrig/base/crypto/sha3.cpp",
      "xmrig/backend/cpu/Cpu.cpp",
      "xmrig/3rdparty/libethash/ethash_internal.c",

      "xmrig/crypto/cn/CnCtx.cpp",
      "xmrig/crypto/cn/CnHash.cpp",
      "xmrig/crypto/cn/c_blake256.c",
      "xmrig/crypto/cn/c_groestl.c",
      "xmrig/crypto/cn/c_jh.c",
      "xmrig/crypto/cn/c_skein.c",

      "xmrig/crypto/randomx/aes_hash.cpp",
      "xmrig/crypto/randomx/bytecode_machine.cpp",
      "xmrig/crypto/randomx/dataset.cpp",
      "xmrig/crypto/randomx/soft_aes.cpp",
      "xmrig/crypto/randomx/virtual_memory.cpp",
      "xmrig/crypto/randomx/vm_interpreted.cpp",
      "xmrig/crypto/randomx/allocator.cpp",
      "xmrig/crypto/randomx/randomx.cpp",
      "xmrig/crypto/randomx/superscalar.cpp",
      "xmrig/crypto/randomx/vm_compiled.cpp",
      "xmrig/crypto/randomx/vm_interpreted_light.cpp",
      "xmrig/crypto/randomx/blake2_generator.cpp",
      "xmrig/crypto/randomx/instructions_portable.cpp",
      "xmrig/crypto/randomx/reciprocal.c",
      "xmrig/crypto/randomx/virtual_machine.cpp",
      "xmrig/crypto/randomx/vm_compiled_light.cpp",
      "xmrig/crypto/randomx/blake2/blake2b.c",
      "xmrig/crypto/randomx/panthera/KangarooTwelve.c",
      "xmrig/crypto/randomx/panthera/KeccakP-1600-reference.c",
      "xmrig/crypto/randomx/panthera/KeccakSpongeWidth1600.c",
      "xmrig/crypto/randomx/panthera/sha256.c",
      "xmrig/crypto/randomx/panthera/yespower-opt.c",

      "xmrig/crypto/ghostrider/sph_blake.c",
      "xmrig/crypto/ghostrider/sph_bmw.c",
      "xmrig/crypto/ghostrider/sph_cubehash.c",
      "xmrig/crypto/ghostrider/sph_echo.c",
      "xmrig/crypto/ghostrider/sph_fugue.c",
      "xmrig/crypto/ghostrider/sph_groestl.c",
      "xmrig/crypto/ghostrider/sph_hamsi.c",
      "xmrig/crypto/ghostrider/sph_hamsi_helper.c",
      "xmrig/crypto/ghostrider/sph_jh.c",
      "xmrig/crypto/ghostrider/sph_keccak.c",
      "xmrig/crypto/ghostrider/sph_luffa.c",
      "xmrig/crypto/ghostrider/sph_sha2.c",
      "xmrig/crypto/ghostrider/sph_shabal.c",
      "xmrig/crypto/ghostrider/sph_shavite.c",
      "xmrig/crypto/ghostrider/sph_simd.c",
      "xmrig/crypto/ghostrider/sph_skein.c",
      "xmrig/crypto/ghostrider/sph_whirlpool.c",
      "xmrig/crypto/ghostrider/ghostrider.cpp",

      "xmrig/3rdparty/argon2/lib/argon2.c",
      "xmrig/3rdparty/argon2/lib/core.c",
      "xmrig/3rdparty/argon2/lib/encoding.c",
      "xmrig/3rdparty/argon2/lib/genkat.c",
      "xmrig/3rdparty/argon2/lib/impl-select.c",
      "xmrig/3rdparty/argon2/lib/blake2/blake2.c",

      "xmrig/3rdparty/fmt/format.cc"
    ],
    "mom_core_windows_sources": [
      "xmrig/crypto/common/VirtualMemory_win.cpp",
      "xmrig/backend/cpu/platform/BasicCpuInfo.cpp",
      "xmrig/hw/msr/Msr.cpp",
      "xmrig/hw/msr/Msr_win.cpp",
      "xmrig/crypto/rx/RxFix_win.cpp",
      "xmrig/crypto/randomx/jit_compiler_x86.cpp",
      "xmrig/crypto/randomx/jit_compiler_x86_static.asm",
      "xmrig/crypto/cn/r/CryptonightR_gen.cpp",
      "xmrig/crypto/cn/asm/win64/cn_main_loop.asm",
      "xmrig/crypto/cn/asm/win64/CryptonightR_template.asm",
      "xmrig/3rdparty/argon2/arch/generic/lib/argon2-arch.c"
    ],
    "mom_argon2_include_dirs": [
      "xmrig",
      "xmrig/3rdparty/argon2/include",
      "xmrig/3rdparty/argon2/lib"
    ],
    "mom_core_include_dirs": [ ".", "<@(mom_argon2_include_dirs)" ],
    "mom_core_defines": [
      "NDEBUG",
      "HAVE_ROTR",
      "XMRIG_ALGO_CN_LITE",
      "XMRIG_ALGO_CN_HEAVY",
      "XMRIG_ALGO_CN_PICO",
      "XMRIG_ALGO_CN_FEMTO",
      "XMRIG_ALGO_ARGON2",
      "XMRIG_ALGO_GHOSTRIDER"
    ],
    "mom_core_windows_defines": [
      "NOMINMAX",
      "WIN32_LEAN_AND_MEAN",
      "_CRT_SECURE_NO_WARNINGS",
      "XMRIG_FEATURE_ASM"
    ],
    # Share the same Intel/MSVC compatibility path in Engineering and native builds.
    "mom_windows_intel_compat_options": [
      # Intel's MSVC mode omits __GNUC__; the legacy hash sources need their GNU-clang
      # branches (not the untested __x86_64__ + _MSC_VER branch with undefined Smask2).
      "-fgnuc-version=4.2.1",
      # Preserve Engineering's targeted legacy-C tolerances, not a blanket -Wno-error.
      "-Wno-error=incompatible-pointer-types",
      "-Wno-error=incompatible-function-pointer-types",
      "-Wno-error=int-conversion",
      "-Wno-error=implicit-int",
      "-Wno-error=implicit-function-declaration",
      # CryptoNight needs explicit AES under Clang; match the existing portable Linux
      # baseline, not the build host's wider ISA. MoM already requires AES-NI hardware.
      "-maes"
    ]
  },
  "targets": [
    {
      "target_name": "mom",
      "sources": [ "<@(mom_core_sources)" ],
      "include_dirs": [ "<@(mom_core_include_dirs)" ],
      "defines": [ "<@(mom_core_defines)" ],
      "cflags!": [ "-O3" ],
      "cflags_cc!": [ "-std=gnu++1y", "-std=gnu++17", "-fno-exceptions" ],
      # The SYCL static/shared lib is always required; per-arch argon2/blake2b
      # libs are appended below for x86_64.
      "dependencies": [ "sycl" ],
      "conditions": [
        [ "OS=='win'", {
          "sources": [ "<@(mom_core_windows_sources)" ],
          "defines": [ "<@(mom_core_windows_defines)" ],
          # Build mom.node with the non-SYCL "Intel C++ Compiler" toolset (icx, no -fsycl), NOT the DPC++
          # one: mom.node has no SYCL code, and the DPC++/SYCL MSBuild task both miscompiles the xmrig .c
          # sources as C++ and mangles node-gyp's HOST_BINARY string define. (icx vs MSVC is rx/0
          # perf-neutral on Windows -- RandomX is JIT-compiled -- but icx is used for parity with the
          # Linux build, which also compiles host objects with icx.)
          #
          # Static CRT: /MT, /MTd = MultiThreaded(0) / MultiThreadedDebug(1). icx statically links the MSVC
          # C++ runtime AND its own libmmd/svml, so mom.node depends on only KERNEL32 + ADVAPI32 +
          # (delay-loaded) sycl.dll -- nothing to version-mismatch or bundle. The earlier /MD build loaded a
          # bundled MSVCP140.dll that mismatched icx's STL ABI and null-dereferenced inside the C++ runtime
          # on rx/* (heavy STL use) -- a packaged-build crash on every CI runner. v0.6.6 used /MT for exactly
          # this reason. (The earlier "icx rejects /MT" note was wrong -- /MT builds and links fine here.)
          "configurations": {
            "Release": {
              "msbuild_toolset": "Intel C++ Compiler 2026",
              "msvs_settings": {
                "VCCLCompilerTool": {
                  "RuntimeLibrary": 0
                }
              }
            },
            "Debug": {
              "msbuild_toolset": "Intel C++ Compiler 2026",
              "msvs_settings": {
                "VCCLCompilerTool": {
                  "RuntimeLibrary": 1
                }
              }
            }
          },
          "msvs_settings": {
            "VCCLCompilerTool": {
              "ExceptionHandling": 1,
              "LanguageStandard": "stdcpp20",
              "AdditionalOptions": [
                "<@(mom_windows_intel_compat_options)",
                # Max-perf C++ codegen, mirroring the Linux build (scripts/cpu-optflags.sh:
                # -O3 -ffast-math -fmerge-all-constants), plus /Qipo (Intel whole-program IPO = LTO).
                # The FP-exact hot paths (RandomX JIT + cn_main_loop.asm, both under XMRIG_FEATURE_ASM)
                # are hand-written machine code, so -ffast-math cannot perturb hash correctness -- it only
                # speeds the C++ glue / argon2 / hash helpers (validated by the full cpu hash-vector suite).
                # /Qipo links through node-gyp's link.exe because the Intel C++ toolset routes the IPO link
                # via xilink (LLVM -flto would NOT -- link.exe can't consume bitcode). Measured perf-neutral
                # on this code (cn/0 -0.1%, ghostrider -0.3%, within run-to-run noise -- the hot loops are
                # JIT/ASM, which IPO can't touch); kept for maximal optimization. -funroll-loops is dropped
                # (icx-cl clang-cl mode ignores that GNU spelling; clang/icx unroll at -O3). NB the Linux
                # combined build cannot LTO (icx-bitcode + nightly-clang -fsycl object link has no plugin,
                # so scripts/combined-build.sh forces MOM_LTO=0); /Qipo is therefore a Windows-only extra.
                "-O3",
                "-ffast-math",
                "-fmerge-all-constants",
                "/Qipo",
                # icx-cl form of Linux's -axCORE-AVX2,CORE-AVX512,ROCKETLAKE: a portable SSE2 baseline plus
                # AVX2/AVX-512/Rocketlake code paths chosen at runtime (icx multipath dispatch).
                "/QaxCORE-AVX2,CORE-AVX512,ROCKETLAKE"
              ]
            },
            "VCLinkerTool": {
              "DelayLoadDLLs": [
                "sycl.dll"
              ],
              "AdditionalDependencies": [
                "delayimp.lib",
                "%(AdditionalDependencies)"
              ],
              "AdditionalOptions": [
                "/DELAYLOAD:sycl.dll"
              ]
            }
          }
        }, {
          "sources": [
            "xmrig/crypto/common/VirtualMemory_unix.cpp",
            "xmrig/crypto/cn/r/CryptonightR_gen.cpp"
          ],
          "conditions": [
            [ "target_arch=='x64'", {
              "sources": [
                "xmrig/backend/cpu/platform/BasicCpuInfo.cpp",
                "xmrig/hw/msr/Msr.cpp",
                "xmrig/hw/msr/Msr_linux.cpp",
                "xmrig/3rdparty/argon2/arch/x86_64/lib/argon2-arch.c",
                "xmrig/crypto/rx/RxFix_linux.cpp",
                "xmrig/crypto/cn/asm/cn_main_loop.S",
                "xmrig/crypto/cn/asm/CryptonightR_template.S",
                "xmrig/crypto/randomx/jit_compiler_x86_static.S",
                "xmrig/crypto/randomx/jit_compiler_x86.cpp"
              ]
            }, {
              "sources": [
                "xmrig/backend/cpu/platform/BasicCpuInfo_arm.cpp",
                "xmrig/3rdparty/argon2/arch/generic/lib/argon2-arch.c",
                "xmrig/crypto/randomx/jit_compiler_a64_static.S",
                "xmrig/crypto/randomx/jit_compiler_a64.cpp"
              ],
              "conditions": [
                [ "OS=='linux' and target_arch=='arm64'", {
                  "sources": [
                    "xmrig/backend/cpu/platform/BasicCpuInfo_arm_unix.cpp",
                    "xmrig/backend/cpu/platform/lscpu_arm.cpp",
                    "xmrig/base/tools/String.cpp"
                  ],
                  "defines": [
                    "XMRIG_ARM=8",
                    "XMRIG_OS_UNIX"
                  ]
                } ]
              ]
            } ]
          ],
          "cflags+": [
            "<!@(./scripts/cpu-cflags.sh)",
            "<!@(./scripts/cpu-feature.sh defines <(target_arch))",
            "<!@(./scripts/cpu-optflags.sh cflags)"
          ],
          "cflags_cc+": [ "-std=c++20" ],
          "ldflags+": [ "<!@(./scripts/cpu-optflags.sh ldflags)" ]
        } ],
        [ "OS!='win'", {
          # rpath order $$ORIGIN, lib, mom lets the .node find libsycl.so next to
          # itself, in build/Release/lib, or in build/Release/mom.
          "ldflags+": [
            "-fsycl",
            "-Wl,--disable-new-dtags",
            "-Wl,-rpath,'$$ORIGIN'",
            "-Wl,-rpath,'$$ORIGIN/lib'",
            "-Wl,-rpath,'$$ORIGIN/mom'"
          ],
          "conditions": [
            # Device post-link runs at the final addon link, not the static sycl archive.
            [ "mom_sycl_impl=='dpcpp' or mom_sycl_impl=='dpcpp-combined'", {
              "ldflags+": [ "-fsycl-device-code-split=per_kernel" ]
            } ],
            [ "mom_sycl_impl=='dpcpp-cuda'", {
              "ldflags+": [ "-fsycl-targets=<(mom_cuda_arch)" ]
            } ],
            [ "mom_sycl_impl=='dpcpp-opencl'", {
              "ldflags+": [
                "-fsycl-device-code-split=per_kernel",
                "-fno-sycl-rdc",
                "-fno-sycl-instrument-device-code"
              ]
            } ],
            [ "mom_sycl_impl=='adaptivecpp-hip'", {
              "libraries": [ "-lamdhip64" ]
            } ]
          ]
        } ],
        [ "OS!='win' and target_arch=='x64'", {
          "dependencies": [
            "argon2_x86_sse2",
            "argon2_x86_ssse3",
            "argon2_x86_xop",
            "argon2_x86_avx2",
            "argon2_x86_avx512f",
            "randomx_blake2b_sse41",
            "randomx_blake2b_avx2"
          ]
        } ]
      ]
    },
    {
      "target_name": "mom_native_core",
      # node-gyp's addon defaults are useful for mom.node, but a Core archive must not inherit
      # its Node ABI defines, headers, or Windows delay-load hook.
      "type": "none",
      "win_delay_load_hook": "false",
      "defines!": [
        "NODE_GYP_MODULE_NAME=>(_target_name)",
        "USING_UV_SHARED=1",
        "USING_V8_SHARED=1",
        "V8_DEPRECATION_WARNINGS=1",
        "BUILDING_NODE_EXTENSION",
        "_HAS_EXCEPTIONS=0"
      ],
      "include_dirs!": [
        "<(node_root_dir)/include/node",
        "<(node_root_dir)/src",
        "<(node_root_dir)/deps/openssl/config",
        "<(node_root_dir)/deps/openssl/openssl/include",
        "<(node_root_dir)/deps/uv/include",
        "<(node_root_dir)/deps/zlib",
        "<(node_root_dir)/<(node_engine_include_dir)"
      ],
      "libraries!": [ "-l\"<(node_lib_file)\"" ],
      "conditions": [
        [ "OS=='win' and mom_native_core==1", {
          "type": "static_library",
          "sources": [ "<@(mom_core_sources)", "<@(mom_core_windows_sources)" ],
          "include_dirs": [ "<@(mom_core_include_dirs)", "<(mom_native_uv_include)" ],
          "defines": [ "<@(mom_core_defines)", "<@(mom_core_windows_defines)", "MOM_NATIVE_RUNTIME" ],
          "conditions": [
            [ "mom_native_intel==1", {
              "msvs_settings": { "VCCLCompilerTool": {
                # Avoid Intel /MP's crashing diagnostic path; MSBuild owns parallelism.
                "AdditionalOptions": [ "<@(mom_windows_intel_compat_options)" ],
                "MultiProcessorCompilation": "false"
              } }
            } ]
          ],
          "cflags!": [ "-O3" ],
          "cflags_cc!": [ "-std=gnu++1y", "-std=gnu++17", "-fno-exceptions" ],
          "configurations": {
            "Release": {
              "msbuild_toolset": "v143",
              "msvs_settings": { "VCCLCompilerTool": { "RuntimeLibrary": 0, "WholeProgramOptimization": "false" } }
            },
            "Debug": {
              "msbuild_toolset": "v143",
              "msvs_settings": { "VCCLCompilerTool": { "RuntimeLibrary": 0, "WholeProgramOptimization": "false" } }
            }
          },
          "msvs_settings": {
            # Final native linking uses LLD. MSVC's /GL objects are opaque LTCG input,
            # not COFF code, and Node's no-exceptions policy must not reach this archive.
            "VCLibrarianTool": { "AdditionalOptions!": [ "/LTCG:INCREMENTAL" ] },
            "VCLinkerTool": { "AdditionalOptions!": [ "/LTCG:INCREMENTAL" ] },
            "VCCLCompilerTool": {
              "ExceptionHandling": 1,
              "LanguageStandard": "stdcpp20",
              # Node's raw C++ option otherwise reaches .c files too; the typed setting above
              # applies only to C++ and preserves C compilation with the Intel frontend.
              "AdditionalOptions!": [ "-std:c++20", "/std:c++20" ],
              "AdditionalOptions": [ "/O2", "/fp:strict" ]
            }
          }
        } ]
      ]
    },
    {
      "target_name": "hoohash_host",
      "type": "static_library",
      "sources": [ "sycl/hoohash/host-math.c" ],
      "cflags!": [ "-O3", "-ffast-math" ],
      "cflags+": [ "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-builtin" ],
      "conditions": [
        [ "OS=='win'", {
          "msvs_settings": {
            "VCCLCompilerTool": {
              "Optimization": 2,
              "AdditionalOptions": [ "/fp:strict" ]
            }
          }
        } ]
      ]
    },
    {
      "target_name": "sycl",
      "type": "static_library",
      "win_delay_load_hook": "false",
      "dependencies": [ "hoohash_host" ],
      "sources": [
        "sycl/lib.cpp",
        "sycl/etchash/etchash.cpp",
        "sycl/autolykos2/autolykos2.cpp",
        "sycl/pearlhash/pearlhash.cpp",
        "sycl/c29/c29.cpp",
        "sycl/c30/c30.cpp",
        "sycl/c30/host.cpp",
        "sycl/cn-gpu/cn-gpu.cpp",
        "sycl/kawpow/kawpow.cpp",
        "sycl/fishhash/fishhash.cpp",
        "sycl/hoohash/hoohash.cpp",
        "sycl/walahash/walahash.cpp",
        "sycl/xelishashv3/xelishashv3.cpp",
        "sycl/nexapow/nexapow.cpp",
        "sycl/nexapow/validation.cpp",
        "sycl/verthash/verthash.cpp",
        "sycl/zhash/zhash.cpp",
        "sycl/equihash192-7/equihash192-7.cpp",
        "sycl/octopus/octopus.cpp",
        "sycl/zelhash/zelhash.cpp",
        "sycl/beamhash3/beamhash3.cpp"
      ],
      "include_dirs": [
        "xmrig"
      ],
      "cflags!": [ "-O3" ],
      "cflags_cc!": [ "-fno-rtti", "-fno-exceptions", "-std=gnu++1y", "-std=gnu++17" ],
      "conditions": [
        [ "OS=='win'", {
          "type": "shared_library",
          # Release uses MD and disables debug info (preventing node-gyp's inherited OldStyle /Z7 -> -g from bloating
          # oneAPI icx-cl device SPIR-V in sycl.dll); Debug keeps MDd and default debug info.
          "configurations": {
            "Release": {
              "msbuild_toolset": "Intel(R) oneAPI DPC++ Compiler 2026",
              "msvs_settings": {
                "VCCLCompilerTool": {
                  "RuntimeLibrary": 2,
                  "DebugInformationFormat": 0
                },
                "VCLinkerTool": {
                  "GenerateDebugInformation": "false"
                }
              }
            },
            "Debug": {
              "msbuild_toolset": "Intel(R) oneAPI DPC++ Compiler 2026",
              "msvs_settings": { "VCCLCompilerTool": { "RuntimeLibrary": 3 } }
            }
          },
          "sources": [
            # The main addon already supplies libethash symbols for the static Unix link;
            # the shared Windows SYCL DLL needs its local shim.
            "sycl/etchash/ethash.cpp",
            "sycl/c29/blake2b.cpp",
            "xmrig/crypto/randomx/blake2/blake2b.c",
            "xmrig/base/crypto/keccak.cpp",
            "xmrig/base/crypto/sha3.cpp"
          ],
          "defines": [
            "MOM_SYCL_BUILD",
            "_CRT_SECURE_NO_WARNINGS"
          ],
          "msvs_settings": {
            "VCCLCompilerTool": {
              "ExceptionHandling": 1,
              "LanguageStandard": "stdcpp20",
              "AdditionalOptions": [
                "/O2",
                "/fsycl",
                "/clang:-fno-sycl-id-queries-fit-in-int",
                "/clang:-fsycl-device-code-split=per_kernel",
                "/DNDEBUG",
                "/DMOM_SYCL_INTEL_LAYOUT",
                "/DPEARLHASH_ESIMD",
                "/DWALAHASH_ESIMD",
                "/DOCTOPUS_ESIMD",
                "/DMOM_OCTOPUS_HAS_SYCL_NATIVE",
                "/DMOM_C29_INTEL",
                "/DMOM_BEAMHASH3_INTEL_PAIR32",
                "/DMOM_ZHASH_INTEL_LATE_BUCKETS",
                "/DMOM_NEXAPOW_PORTABLE_FIELD32",
                "/clang:-fno-strict-aliasing"
              ]
            },
            "VCLinkerTool": {
              "AdditionalLibraryDirectories": [
                "$(ICInstallDir)lib",
                "%(AdditionalLibraryDirectories)"
              ],
              "AdditionalOptions": [
                "/DLL"
              ]
            }
          }
        }, {
          "conditions": [
            [ "mom_sycl_impl=='dpcpp-cuda'", {
              # NVIDIA-only via the intel/llvm DPC++ CUDA backend (AOT to nvptx). MOM_SYCL_HAS_CUDA
              # compiles the CUDA-capable host paths (pearlhash mma.sync search_cuda, kawpow source JIT);
              # device-specific code is gated per compilation pass on the compiler's __NVPTX__.
              # -ffp-contract=off keeps the cn/gpu FP recurrence deterministic; -fsycl-embed-ir for the
              # kawpow runtime kernel-compiler. Multi-arch AOT, NVIDIA-wide (Ampere/Ada/Hopper). No ESIMD.
              "cflags_cc!": [ "-std=gnu++20" ],
              "cflags+": [
                "-std=c++20 -O3 -ffp-contract=off -fsycl -fsycl-embed-ir -fsycl-targets=<(mom_cuda_arch) -DNDEBUG -DMOM_SYCL_HAS_CUDA -DMOM_NEXAPOW_SYCL_NATIVE_FIELD -DMOM_OCTOPUS_HAS_SYCL_NATIVE"
              ]
            } ],
            [ "mom_sycl_impl=='dpcpp-combined'", {
              # Combined Intel+NVIDIA: one mom.node carrying both spir64 + nvptx device images. The
              # cxx-combined.sh wrapper compiles these TUs with the intel/llvm nightly clang and adds
              # -fsycl-targets=spir64,<cuda archs>; the flags here are the shared ones. MOM_SYCL_HAS_CUDA
              # compiles the CUDA host paths (pearlhash mma.sync, kawpow JIT); __NVPTX__ gates device code
              # per pass. Intel pearlhash keeps its full-speed ESIMD path, but ESIMD can't share a
              # -fsycl-targets with nvptx, so it is compiled spir64-only in the separate pearlhash/esimd.cpp
              # TU (the wrapper gives that file -fsycl-targets=spir64) and linked into the same binary;
              # MOM_PEARLHASH_HAS_ESIMD tells pearlhash.cpp to call that external search_esimd. The PearlHash V4
              # (FP8) search is likewise its own TU, pearlhash/v4-search.cpp, which the wrapper builds as a separate
              # sm_120a image; MOM_PEARLHASH_HAS_V4 tells pearlhash.cpp to dispatch certificate 4 jobs to it.
              "sources": [ "sycl/pearlhash/esimd.cpp", "sycl/pearlhash/v4-search.cpp" ],
              "cflags_cc!": [ "-std=gnu++20" ],
              "cflags+": [
                "-std=c++20 -O3 -ffp-contract=off -fsycl -fsycl-embed-ir -DNDEBUG -DMOM_SYCL_HAS_CUDA -DMOM_PEARLHASH_HAS_ESIMD -DMOM_PEARLHASH_HAS_V4 -DMOM_NEXAPOW_SYCL_NATIVE_FIELD -DMOM_OCTOPUS_HAS_SYCL_NATIVE"
              ]
            } ],
            [ "mom_sycl_impl=='dpcpp-opencl'", {
              # Standards-only SPIR-V profile for the generic OpenCL fallback. It deliberately
              # excludes CUDA/HIP, ESIMD, and vendor-specific device code. The build wrapper also
              # disables SPV_INTEL_memory_access_aliasing in the translator: non-Intel ICDs are not
              # required to understand that optional extension.
              "cflags_cc!": [ "-std=gnu++20" ],
              "cflags+": [
                "-std=c++20 -O3 -ffp-contract=off -fsycl -fno-sycl-rdc -fsycl-device-code-split=per_kernel -fno-sycl-instrument-device-code -DNDEBUG -DMOM_SYCL_PORTABLE_OPENCL -DMOM_NEXAPOW_PORTABLE_FIELD32"
              ]
            } ],
            [ "mom_sycl_impl=='adaptivecpp-hip'", {
              "cflags_cc!": [ "-std=gnu++20" ],
              "cflags+": [
                "-std=c++20 -O3 -ffp-contract=off -DNDEBUG -DMOM_SYCL_ADAPTIVECPP -DMOM_SYCL_HAS_HIP -D__HIP_PLATFORM_AMD__ -DMOM_OCTOPUS_HAS_SYCL_NATIVE"
              ],
              "libraries": [ "-lamdhip64" ]
            } ],
            [ "mom_sycl_impl=='adaptivecpp-cuda'", {
              "cflags_cc!": [ "-std=gnu++20" ],
              "cflags+": [
                "-std=c++20 -O3 -ffp-contract=off -DNDEBUG -DMOM_SYCL_ADAPTIVECPP -DMOM_SYCL_ADAPTIVECPP_CUDA -DMOM_OCTOPUS_HAS_SYCL_NATIVE"
              ]
            } ],
            [ "mom_sycl_impl=='dpcpp'", {
              # Pearl's B matrix can have INT_MAX+1 elements. Keep size_t IDs in
              # device code and its metadata; the alias also supports oneAPI 2026.
              "cflags+": [
                "-std=c++20 -O3 -fsycl -fno-sycl-id-queries-fit-in-int -fsycl-device-code-split=per_kernel -DNDEBUG -DMOM_SYCL_INTEL_LAYOUT -DPEARLHASH_ESIMD -DWALAHASH_ESIMD -DOCTOPUS_ESIMD -DMOM_OCTOPUS_HAS_SYCL_NATIVE -DMOM_NEXAPOW_PORTABLE_FIELD32 -DMOM_C29_INTEL -DMOM_BEAMHASH3_INTEL_PAIR32 -DMOM_ZHASH_INTEL_LATE_BUCKETS"
              ],
              "ldflags+": [ "-fsycl-device-code-split=per_kernel" ]
            } ]
          ]
        } ]
      ]
    },
    {
      "target_name": "argon2_x86_sse2",
      "type": "none",
      "conditions": [
        [ "OS!='win' and target_arch=='x64'", {
          "type": "static_library",
          "sources": [ "xmrig/3rdparty/argon2/arch/x86_64/lib/argon2-sse2.c" ],
          "include_dirs": [ "<@(mom_argon2_include_dirs)" ],
          "defines": [ "HAVE_ROTR", "HAVE_SSE2" ],
          "cflags+": [ "-O3", "-fno-lto", "-msse2" ]
        } ]
      ]
    },
    {
      "target_name": "argon2_x86_ssse3",
      "type": "none",
      "conditions": [
        [ "OS!='win' and target_arch=='x64'", {
          "type": "static_library",
          "sources": [ "xmrig/3rdparty/argon2/arch/x86_64/lib/argon2-ssse3.c" ],
          "include_dirs": [ "<@(mom_argon2_include_dirs)" ],
          "defines": [ "HAVE_ROTR", "HAVE_SSSE3" ],
          "cflags+": [ "-O3", "-fno-lto", "-mssse3" ]
        } ]
      ]
    },
    {
      "target_name": "argon2_x86_xop",
      "type": "none",
      "conditions": [
        [ "OS!='win' and target_arch=='x64'", {
          "type": "static_library",
          "sources": [ "xmrig/3rdparty/argon2/arch/x86_64/lib/argon2-xop.c" ],
          "include_dirs": [ "<@(mom_argon2_include_dirs)" ],
          "defines": [ "HAVE_ROTR", "HAVE_XOP" ],
          "cflags+": [ "-O3", "-fno-lto", "-mxop" ]
        } ]
      ]
    },
    {
      "target_name": "argon2_x86_avx2",
      "type": "none",
      "conditions": [
        [ "OS!='win' and target_arch=='x64'", {
          "type": "static_library",
          "sources": [ "xmrig/3rdparty/argon2/arch/x86_64/lib/argon2-avx2.c" ],
          "include_dirs": [ "<@(mom_argon2_include_dirs)" ],
          "defines": [ "HAVE_ROTR", "HAVE_AVX2" ],
          "cflags+": [ "-O3", "-fno-lto", "-mavx2" ]
        } ]
      ]
    },
    {
      "target_name": "argon2_x86_avx512f",
      "type": "none",
      "conditions": [
        [ "OS!='win' and target_arch=='x64'", {
          "type": "static_library",
          "sources": [ "xmrig/3rdparty/argon2/arch/x86_64/lib/argon2-avx512f.c" ],
          "include_dirs": [ "<@(mom_argon2_include_dirs)" ],
          "defines": [ "HAVE_ROTR", "HAVE_AVX512F" ],
          "cflags+": [ "-O3", "-fno-lto", "-mavx512f" ]
        } ]
      ]
    },
    {
      "target_name": "randomx_blake2b_sse41",
      "type": "none",
      "conditions": [
        [ "OS!='win' and target_arch=='x64'", {
          "type": "static_library",
          "sources": [ "xmrig/crypto/randomx/blake2/blake2b_sse41.c" ],
          "include_dirs": [ "xmrig" ],
          "cflags+": [ "-O3", "-fno-lto", "-msse4.1" ]
        } ]
      ]
    },
    {
      "target_name": "randomx_blake2b_avx2",
      "type": "none",
      "conditions": [
        [ "OS!='win' and target_arch=='x64'", {
          "type": "static_library",
          "sources": [ "xmrig/crypto/randomx/blake2/avx2/blake2b_avx2.c" ],
          "include_dirs": [ "xmrig" ],
          "cflags+": [ "-O3", "-fno-lto", "-mavx2" ]
        } ]
      ]
    }
  ]
}
