# Development and native builds

This guide covers developer workflows for the `mo-miner` repository: Engineering Mode, tests, and
the standalone release build. Terms: *Engineering Mode* runs the JavaScript controller from a
checkout, the *Engineering archive* is the legacy Node.js package, and the *standalone release* is
the user-facing native `mom` package described in [README.md](README.md). GPU routing details and
the optional GPU controls live in [GPU-CONFIG.md](GPU-CONFIG.md); the Windows development VM
workflow is in [scripts/windows-multicompiler.md](scripts/windows-multicompiler.md).

## Contents

- **Local development**
  - [Requirements and setup](#requirements-and-setup)
  - [Engineering Mode](#engineering-mode)
  - [Tests and runtime checks](#tests-and-runtime-checks)
- **Standalone release builds and CI**
  - [Native SDK inputs and builds](#native-sdk-inputs-and-builds)
  - [Build design notes](#build-design-notes)
  - [CI layout](#ci-layout)
  - [Useful entrypoints](#useful-entrypoints)
- **Performance measurements**
  - [Measurement protocol](#measurement-protocol)
  - [References](#references)
  - [Hardware limits](#hardware-limits)
  - [Pending references](#pending-references)
  - [Rows left below the reference](#rows-left-below-the-reference)

## Requirements and setup

Use the Node.js and npm versions declared by package.json (Node.js 24.15 or newer, npm 11.10 or
newer). Install the native development prerequisites for the components you intend to build.

Linux:

~~~sh
sudo ./scripts/install-dev.sh --component all --jobs 8
~~~

Windows, from an elevated PowerShell or Command Prompt:

~~~powershell
scripts\install-dev.bat -Component all -Jobs 8
~~~

Components can be selected individually (comma-separated or repeated). `scripts/install-dev.sh
--help` prints its options and component list: `base node oneapi cuda rocm dpcpp acpp-cuda
acpp-hip all`; `--validate-only` checks components without installing. The Windows installer has no
usage output; its components are `base node oneapi opencl-cpu cuda hip dpcpp acpp-cuda acpp-hip
perl all` (see the `param` block and `$valid` list in `scripts/install-dev.ps1`), and
`-ValidateOnly` checks without installing. Both accept a job count (`--jobs N` / `-Jobs N`, default
from `MOM_BUILD_JOBS` or the CPU count). Installing every vendor SDK is optional if you only edit
JavaScript or run source-only tests. GPU drivers are never installed. Keep vendor toolchains and
driver installations separate from project outputs.

The Windows `oneapi` component also installs the pinned CPU OpenCL runtime (`opencl-cpu` installs
only that runtime). On Linux the CPU runtime is installed separately by
`bash scripts/install-opencl-cpu.sh`. Windows static OpenSSL source builds additionally need native
Perl: the `perl` component installs a checksum-pinned Strawberry runtime (included in `all`)
without its C/C++ toolchain. It is a build prerequisite, not a miner dependency; ordinary
Engineering Mode does not need it.

Install the JavaScript dependencies, then run the source checks:

~~~sh
npm ci --ignore-scripts
npm run check
~~~

Skipping install scripts avoids an implicit node-gyp build; `npm run dev` builds native workers
explicitly. `npm run check` runs ESLint and strict JavaScript/JSDoc type checking; it does not
build or test native code.

## Engineering Mode

Engineering Mode runs the JavaScript controller under Node.js with the maintained native
workers/addons. JavaScript-only edits need no native rebuild; native C++/SYCL edits rebuild
affected inputs incrementally.

~~~sh
npm run dev -- algos
npm run dev -- mine config.json
~~~

On Linux, `npm run dev` uses the development Docker image by default (`scripts/dev-container.sh`),
which keeps the toolchain consistent and persists outputs through the repository's build
directories. To use SDKs installed on the host (Linux x86-64 only):

~~~sh
MOM_DEV_HOST=1 npm run dev -- algos
~~~

On Windows x64, the command first runs the native multicompiler builder, then runs MoM (or the
requested Node/npm command) using the Windows build tree:

~~~powershell
npm run dev -- npm test -- logic
npm run dev -- --exec where.exe node
~~~

`--exec` is for commands other than MoM, Node, or npm; do not use it to bypass the build.

### Selecting a GPU backend

`MOM_GPU_BACKEND` selects which workers `npm run dev` builds and runs: `intel`, `intel_igpu`,
`nvidia`, `amd`, `opencl`, or `all` (default `intel`). `all` is accepted only by the development
and build tooling; the standalone `mom` and Engineering archive launchers accept the first five.

~~~sh
MOM_GPU_BACKEND=nvidia npm run dev -- algos
~~~

Backend names select the compiler/factory configuration; they do not prove the hardware is
available. See [GPU-CONFIG.md](GPU-CONFIG.md) for the routing matrix and runtime requirements.
On Linux, `MOM_LINUX_BUILD_COMPILER` (`all`, `oneapi`, `dpcpp`, `dpcpp-opencl`, `acpp-cuda`,
`acpp-hip`) narrows the compiler family and must be compatible with the backend. Rebuilding only the
worker under test is the fastest way to iterate on one kernel: after one touched SYCL file the
AdaptiveCpp workers relink in about 20 s, while the combined DPC++ worker recompiles every device
image at link time. That link runs its per-image compiles in parallel (`MOM_BUILD_JOBS`;
`MOM_SYCL_LINK_JOBS=1` forces the serial link), and `MOM_COMBINED_TARGETS=nvidia_gpu_sm_80` drops the
Intel images from a CUDA-only experiment.

For PearlHash V4 the Linux and Windows native builders — as well as the Windows Engineering Mode
builder (`scripts/build-sycl-cuda-win.ps1`) when `CUDA_VERSION >= 12080` — compile and device-link
`sycl/pearlhash/v4-search.cpp` separately for `sm_120a` in the `dpcpp` profile. The ordinary
device image alone cannot serve V4 jobs. The Linux Engineering Mode wrapper builds a stub when
`MOM_SM120A_CUDA_ROOT` is unset. The search needs CUDA 12.8 or newer.

`MOM_REUSE_BUILT_WORKER=1` is a Docker-worker shortcut and is rejected by native development.

### Incremental outputs and caches

Linux outputs go to build/lin, Windows outputs to build/win, and reusable compiler objects to
build/cache. node-gyp temporarily creates a top-level build tree; the entrypoints park and restore
the persistent tree around it.

The shared native object cache is build-time state, not a runtime dependency. Keys include source
and included-header bytes, compiler/tool identity, build environment and flags. Changed inputs
rebuild affected objects; final links, audits and receipts are produced for every build. Controls:

- `MOM_NATIVE_NINJA=/absolute/path/to/ninja` selects a specific Ninja executable.
- `MOM_NATIVE_CACHE=0` disables shared object reuse (release/component builds).
- `MOM_FORCE_REBUILD=1` forces incremental outputs to rebuild.
- `MOM_BUILD_JOBS` bounds producer parallelism where supported.

Windows Core has a separate validated MSBuild cache at build/cache/native-windows-core/v1; the
application and GPU object batches use the shared object cache. Incomplete or stale incremental
state takes the conservative rebuild path. Do not delete or modify cache state during a build.

### Engineering archive

The Engineering archive runs the JavaScript controller and includes its Node runtime, backend
`.node` workers and isolated application runtime files. `npm run test:deploy` builds and tests it
(see [Building a standalone release](#building-a-standalone-release) for the build-only command).
Its launcher is `./mom` on Linux and `mom.cmd` on Windows, unlike the standalone `mom`/`mom.exe`.
Its bundled installers, `sudo ./install.sh` on Linux and `install.bat` on Windows, install its host
prerequisites: the GPU runtime packages on Linux and, on NVIDIA, the CUDA/C++ source-JIT tools used
by full-speed ProgPoW and PearlHash. The standalone executable needs none of them.

## Tests and runtime checks

`npm test` runs `npm run check` and then `tests/run-hash.js`; pass a suite after `--`. Start with
the source-only suites, which need no GPU:

~~~sh
npm test -- logic
npm test -- host    # Linux: source-built host configuration; needs Bash, a C++ compiler, Boost
npm test -- cpu     # CPU correctness
~~~

To run a suite under the selected Engineering build, go through the development entrypoint:

~~~sh
npm run dev -- npm test -- logic
~~~

The early hashing gate used by CI (CPU vectors, addon contracts and all portable SYCL CPU
algorithms) needs the CPU OpenCL runtime but no GPU; no standalone executable is built:

~~~sh
MOM_DEV_HOST=1 MOM_PORTABLE_BUILD=1 MOM_GPU_BACKEND=opencl MOM_LINUX_BUILD_COMPILER=dpcpp-opencl \
  MOM_OPENCL_DEVICE_TYPE=cpu ONEAPI_DEVICE_SELECTOR=opencl:cpu MOM_REQUIRE_PORTABLE_CPU_TESTS=1 \
  npm run dev -- node tests/run-hash.js engineering
~~~

Hardware suites are explicit selectors: `gpu`, `gpu-discrete`, `gpu-integrated`, `gpu-multi`,
`gpu-portable-cpu`, `gpu-fishhash-batch` and `gpu-pearlhash-fixed-b`. Run them only when the devices
and drivers are available and not in use; they are not substitutes for one another (portable CPU
coverage is not GPU coverage, and a skipped device is not a pass). `gpu-fishhash-batch` mines short
FishHash, KarlsenHashV2 and Autolykos2 batches with the production kernels and checks them against
the one-nonce test path, which the vectors alone never compare. `gpu-pearlhash-fixed-b` exercises one
GPU running a shared fixed-B PearlHash route, such as Arc B580 or Linux Pascal SM 6.1. It mines the
benchmark header with B kept and with B prepared again for every attempt. It compares the search
checksums and commitments, and uses a profile-sized target to compare the winners, jackpots and
proof digests of at least two retained-B attempts with one to four winners each. No suite connects
to a mining pool.
For bounded integrated-GPU checks set `MOM_INTEGRATED_PORTABLE_TEST=1` with `gpu-integrated`
(compact fixtures; some exercise generation or recovery substeps rather than full solvers), and
`MOM_REQUIRE_INTEGRATED_GPU_TESTS=1` to fail when no integrated GPU exists.

`npm run test:perf -- <algorithm>` measures performance on the available hardware; it is not a
correctness gate. `npm run test:deploy` builds and tests the Engineering archives, including GPU
correctness and README performance checks. Stop unrelated mining workloads before benchmarking.

The standalone release checker is separate from the test runner. It takes the `entrypoint.json`
build receipt of a build output and runs `audit`, `cpu`, `cli`, `gpu-portable-cpu` or `gpu` lanes:

~~~sh
node scripts/check-native-release.js /output/entrypoint.json cpu
node scripts/check-native-release.js /output/entrypoint.json cli
node scripts/check-native-release.js /output/entrypoint.json gpu --vendor intel --algo pearlhash
~~~

The GPU lane needs the named hardware, fails on missing devices, and does not build anything. A
custom GPU harness must unset `MOM_SKIP_SYCL_ALGO_PARAMS` or set it to `0`, `false` or `off`; the
checker removes it for its GPU lanes. Run native builds and checks
in a resource-limited environment with swap disabled where practical; command timeouts and job
counts are not memory limits.

The standalone release does not load the MSR kernel module: it uses an already-enabled interface
(`allow_writes=on` or `default`) or an openable MSR device, otherwise MSR tuning is skipped.
Engineering Mode keeps its existing fallback; `MOM_SKIP_MSR=1` disables MSR use in CI.

A GPU can stall at high utilization while power falls to idle. During live mining the watchdog checks
each thread every 20 seconds. After ten minutes without a first report or five minutes between reports
it logs `Compute worker N sent nothing for ... s`. Pauses reset the silence clocks. A thread waiting
out unsupported V4 jobs is exempt. Recovery restarts the compute workers together after 5, 30 and
120 seconds on successive failures. A fourth failure of the same thread within 15 minutes without a
hash exits with status 1 for a service restart. Repeated stalls as the card warms can indicate a
cooling problem. Check the cooling and power limit.

## Native SDK inputs and builds

Standalone release builds require an explicit SDK descriptor and a new output directory. The
descriptor selects the application source, compiler/toolchain, runtime libraries, GPU component
receipts or source builds, and optional distribution data. The producer validates these inputs and
records their hashes; it does not provision a complete SDK on its own.

### Pinned source preparation

Acquisition and compilation are separate stages. `fetch-native-sdk-sources.js` fetches pinned Git
cohorts or source archives only with `--allow-network`, into a new output directory:

~~~sh
node scripts/fetch-native-sdk-sources.js compiler /absolute/path/to/git /new/compiler-sources --allow-network
node scripts/fetch-native-sdk-sources.js build /new/build-sources --allow-network
~~~

Archive cohorts have offline verifiers (`verify-build`, `verify-io`, `verify-zstd`,
`verify-sysroot`, `verify-libdrm`, `verify-nvrtc-*`):

~~~sh
node scripts/fetch-native-sdk-sources.js verify-build /absolute/path/to/build-sources
~~~

For SDK Git exports, `prepare-native-sdk-sources.js` materializes the pinned roots and maintained
patches from a roots descriptor (targets `linux`, `windows`, `compiler`, `acpp`):

~~~sh
node scripts/prepare-native-sdk-sources.js compiler /absolute/source-roots.json /new/compiler-sources
~~~

Other components have their own producers and input descriptors. Keep upstream revisions, patch
set, tool hashes and generated receipts together. Do not edit vendor checkouts in place, copy a
prebuilt library into a receipt, or rewrite a receipt to make stale bytes look current. After
acquisition, verify receipts and build offline where toolchains permit; give compilers and SDK
builders a fresh host-enforced memory cap, read-only source/SDK mounts and a distinct writable
output/cache directory. An SDK receipt is evidence for its named component only.

### Building a standalone release

On Linux x64 the no-argument entrypoint prepares pinned source-built SDKs, reuses admitted
incremental outputs, then builds, packs, audits and packages the executable:

~~~sh
npm run build:release
~~~

It uses `~/cache/mom/native-sdk`, an exclusive build lock, and an enforced aggregate memory limit
with no swap. `MOM_BUILD_JOBS` (1..16, default 2) sets the local build parallelism and sizes that
limit at 4 GiB plus 3 GiB per job beyond two, refusing a limit above host memory; SDKs cached with
another job count are reused. The archive and its SHA256 sidecar are copied into the checkout only after the
audits pass; successful private outputs are removed, and a failed one occupies one `release-work`
slot to inspect before retrying. The build installs no system packages: pinned Node, Intel
2026.2, CUDA and OS development prerequisites (plus `dpkg-deb` and `meson`) must already be
present, and missing ones fail before SDK acquisition. It is a build command, not a runtime test
or publication approval.

On Windows x64 the same command uses native Windows support producers together with an installed
WSL2 distribution for Linux source preparation and the remaining stages. Select the distribution
when more than one is installed:

~~~powershell
$env:MOM_WSL_DISTRO = "<installed WSL2 distribution>"
npm run build:release
~~~

The Windows side needs Node.js 24.15.0, Intel oneAPI 2026.2, Visual Studio C++ Build Tools,
Python and the pinned native Perl. The WSL2 distribution needs systemd user scopes, the pinned
Linux Node.js 24.15.0, the Intel toolchain and build tools. Nothing is installed or reconfigured
for you, and Linux dependencies stay separate from Windows `node_modules`. The WSL ext4 cache is
`~/cache/mom/native-sdk`; Windows support and export caches live under
`%LOCALAPPDATA%\MoM\native-wsl-windows\<checkout-hash>\{support,exports,bridge}`. One lock spans
the WSL build graph; its memory limit and disabled swap cover the Linux process tree only, and
native Windows stages run sequentially with two build jobs. Failed application output occupies one
`windows-release-work` slot, and failed bridge state blocks retry until inspected.

For advanced builds, pass a reviewed descriptor and a new absolute output directory:

~~~sh
npm run build:release -- --native /absolute/sdk.json /new/absolute/output
~~~

The equivalent environment selection is `MOM_NATIVE_SDK` plus `MOM_NATIVE_OUTPUT`. UPX packing
needs both `MOM_NATIVE_UPX` and `MOM_NATIVE_UPX_SHA256`, or `--pack /absolute/upx <sha256>`;
partial settings fail closed. Without UPX the output holds the raw executable and an
`entrypoint.json` build receipt; with UPX it holds the packed executable and receipt, and the raw
executable plus its producer receipt move to the sibling `<output>.unpacked`. The receipt records
`buildOnly: true` and `publicationQualified: false`: compilation, linking and static audits do not
mean the executable was run or approved for distribution. The legacy Engineering archive is
built with `npm run build:release -- --engineering-archive [--package-only | --clean]` or
`npm run test:deploy`.

On Windows the descriptor may select Core and GPU source producers or admitted component
receipts. On Linux the SDK composer accepts explicit source roots or receipts for the Hermes,
AdaptiveCpp, ROCm/COMGR, OpenMP, zstd and CUDA runtime inputs. Component receipts do not imply a
ready application. Windows static links keep MSVC's `oldnames.lib` for POSIX-style CRT names
(`open`, `read`) whose aliases may be absent from public-symbol maps: verify a complete link
before dropping a library.

### glibc 2.31 baseline

The Linux executable targets glibc 2.31 (Ubuntu 20.04+, Debian 11+, RHEL 9+). Every Linux SDK
producer, the Core/GPU factories and the final link compile against a pinned sysroot instead of the
build host's headers and libraries: focal glibc 2.31, focal kernel headers, focal `libelf` and
`libnuma` static archives, and the GCC 14 `libstdc++`/`libgcc` built for focal by the
ubuntu-toolchain-r PPA. The packages are mirrored in the `sysroot-inputs-v1` GitHub pre-release
(with source packages and signed indexes) and pinned by SHA-256 in
`scripts/native-linux-sysroot.js`; `fetch-native-sdk-sources.js sysroot|verify-sysroot` acquires
and checks them, and `native-linux-sysroot.js prepare|audit` extracts and admits the deterministic
tree. ROCm's `libdrm`/`libdrm_amdgpu` are built from pinned upstream 2.4.125 (`build-native-libdrm.js`,
fetched from the same release) because distro archives carry the host's glibc symbol versions.

`MOM_LINUX_SYSROOT` selects a prepared sysroot. `nativeSdkEnvironment` then sets `ICXCFG`/`ICPXCFG`
(a config file with `--sysroot` and `--gcc-install-dir`), `CMAKE_TOOLCHAIN_FILE` (which keeps
CMake's header and library searches inside the sysroot) and the pkg-config search paths; ambient
values of those variables are rejected. LLVM and DPC++ `clang` receive the same flags explicitly.
`npm run build:release` prepares the sysroot in its workspace, and every `native-job.yml` job
prepares it at `/tmp/mom-native-linux-sysroot-ci` before its producer runs. Every SDK receipt
records the sysroot receipt's SHA-256, and object-cache and Actions cache keys include it, so SDKs
built against another glibc are rebuilt rather than reused.

The final link does not use `-z pack-relative-relocs` (DT_RELR adds a `GLIBC_ABI_DT_RELR` need that
glibc older than 2.36 refuses to load) and links `librt` for `shm_open` (before glibc 2.34). The
release audit rejects any `GLIBC_` version above 2.31 and any symbol-version need outside the
allowed glibc libraries (for example a dynamic `libstdc++`). The release test workflow's
`glibc-floor` lane runs `mom algos` without network in pinned ubuntu:20.04, debian:11 and
rockylinux:9 images (`scripts/check-native-glibc-floor.sh`). GPU drivers remain external: an old
distribution can use a GPU only where its vendor still ships a runtime for it.

### CUDA images and in-process JIT

The CUDA workers build against toolkit 12.9. The main DPC++ image keeps PTX 8.5 for driver
compatibility. The separate PearlHash V4 image targets `sm_120a` and requires PTX 8.7 or newer.
The NVRTC pins are independent of that toolkit version. They include the Linux 12.6 baseline
and 13.3 packages.

CUDA has two native SDK modes: static NVRTC libraries, or a generated CUDA image bundle. The image
producer, `scripts/build-native-cuda-images.js`, takes a pinned configuration and emits the
generated image include plus its receipt/sidecar, compiling the maintained kernel literals through
the selected NVRTC's public API without a GPU. When a descriptor selects image mode it names the
admitted `cudaImages` bundle and both CUDA factories must use it; the complete link rejects mixing
embedded images with static-NVRTC libraries. Algorithm JIT stays in process. Engineering Mode's
NVRTC-based worker is separate and unchanged.

The standalone release does not require Node/V8, `.node` addons, an extracted runtime directory or
a compiler installation to run; compiler SDKs are build-time inputs. Ordinary OS libraries and
system GPU drivers remain external. Do not copy application DLLs or shared libraries from the SDK
into the runtime directory.

### Packaging and notices

Release CI packages the checked-in `THIRD-PARTY-NOTICES.txt`. Before packaging, with the pinned
build Node:

~~~sh
node scripts/check-native-notices.js
~~~

This checks the reviewed notice bytes and semantic dependency pins in
`runtime/native-notice-review.json`. When dependencies change, review their actual license texts,
update the notice body if needed, then update the snapshot from `dependencyPins()` in the checker;
never refresh it just to silence a mismatch. It detects drift; it does not certify license
completeness.

To assemble complete license texts from admitted SDK sources, pass an ordered JSON array of
`{component, path, sha256}` inputs:

~~~sh
node scripts/prepare-native-notices.js /absolute/notice-inputs.json /new/notices
~~~

The assembler emits `THIRD-PARTY-NOTICES.txt` and `native-notices.json`, binding source hashes
without host paths or timestamps. Include each component's full license file (OpenMP adds
runtime-specific terms). For a self-contained handoff call
`assembleNativeNotices(inputs, output, {bundleInputs: true})`, which stages the verified bodies under
`inputs/`; restore such a bundle at its original canonical path before re-admission. To keep
provenance, set the descriptor's `notices` to `{path, sha256, receipt: {path, sha256}}`; builds and
packaging recheck the inputs and the receipts retain the binding as `noticeAssembly`. Body-only
notice inputs remain supported, and a late replacement with different text does not inherit the
old proof. Source-composed Linux link receipts expose `sdkInputs.noticeSources` for the OpenMP,
zstd and OpenSSL bodies; this is a partial input set, not a complete notice catalog.

Archive packaging is a separate build-only step. Normally the build receipt binds the reviewed
notices beside the executable by absolute path, SHA-256 and byte count:

~~~json
{
  "notices": {
    "path": "/output/THIRD-PARTY-NOTICES.txt",
    "sha256": "<64 lowercase hexadecimal characters>",
    "bytes": 12345
  }
}
~~~

Package the build output with an explicit CMake executable and version:

~~~sh
node scripts/package-native-release.js /output/entrypoint.json /absolute/cmake <version>
~~~

If notice review finishes after the build, package into a new external directory:

~~~sh
node scripts/package-native-release.js /output/entrypoint.json /absolute/cmake <version> \
  --output /new-distribution --notices /reviewed/THIRD-PARTY-NOTICES.txt
~~~

This does not rebuild or modify the build output or its receipts. The version-2 package receipt
binds the unchanged executable and both the original and selected notice identities (an absent
original is null); version-1 packages remain supported. The archive must contain exactly the
executable and the data-only notices file, and extracted bytes are verified. Packaging records
`publicationQualified: false`; it neither tests nor publishes the release.

### Reproducibility

A pinned recipe is not proof of bit-for-bit reproducibility. Run the focused real-tool checks with
the pinned tools; without these variables the compiler and archive smokes skip while recipe
assertions still run:

~~~sh
MOM_TEST_CMAKE=/absolute/cmake node --test tests/native-release-archive.js
MOM_TEST_SHERMES=/absolute/shermes node --test tests/native-bundle.js tests/native-path.js
MOM_TEST_WINDOWS_CC=/absolute/icx-cl MOM_TEST_WINDOWS_LINKER=/absolute/lld-link node --test tests/native-windows-controller.js
MOM_TEST_WINDOWS_GPU_COMPILER=/absolute/icpx node --test --test-name-pattern='Windows GPU deterministic COFF timestamps' tests/native-windows-gpu-build.js
~~~

On Linux the archive test covers TGZ and ZIP. On Windows select only its ZIP case:

~~~powershell
$env:MOM_TEST_CMAKE = 'C:\absolute\cmake.exe'
node --test --test-name-pattern='Windows ZIP repeat packaging ignores source mtimes and local timezone' tests/native-release-archive.js
~~~

The pinned UPX 5.2.1 recipe ignores ambient `UPX` options and keeps maximum LZMA effort with a fixed
128-MiB dictionary. That control is version-specific: upgrading UPX needs the real packing/restore
checks and a fresh memory measurement. The archive test varies input mtimes and local timezones;
the bundle/AOT test uses fresh output directories and compares bytes. Controller bundles use a
fixed target-side virtual root instead of the checkout path, and minification removes generated
path labels (function names are kept, syntax minification is off).

The end-to-end regression compares two fresh application builds from the same admitted SDK and
Core/GPU components. Normal logic tests run only its small admission fixtures:

~~~sh
MOM_TEST_NATIVE_REPRO=1 \
MOM_TEST_NATIVE_REPRO_CONFIG=/absolute/native-sdk.json \
MOM_TEST_NATIVE_REPRO_UPX=/absolute/pinned/upx \
MOM_TEST_NATIVE_REPRO_UPX_SHA256='<64-lowercase-hex>' \
MOM_TEST_NATIVE_REPRO_CMAKE=/absolute/pinned/cmake \
MOM_TEST_NATIVE_REPRO_ROOT=/absolute/new-pair-directory \
MOM_TEST_NATIVE_REPRO_KEEP=1 \
node --test --test-concurrency=1 tests/native-release-repro.js
~~~

The output root must not exist, its parent must exist, and it must be outside the checkout. Run
under an externally enforced memory cap and deadline (a Node test timeout cannot preempt these
synchronous build APIs). No miner, GPU, VM or pool is started. By default it disables application
object-cache hits, checks stable source/config/tool inputs, and compares raw, packed and archive
hashes, re-reading both outputs after the second build; only declared generated object outputs
are excluded from input equality, and Windows transitive dependency hashes are compared too.
Failures retain their output and a bounded summary; successful output is removed unless
`MOM_TEST_NATIVE_REPRO_KEEP=1`. This proves fixed-input application reproducibility, not a cold
SDK rebuild or reproducibility across relocated checkouts, users or file modes. For an
end-to-end SHA comparison pin the compiler, SDK, Node and other dependencies, keep canonical
source and SDK roots, build into two fresh output directories and compare executable and archive
bytes; receipts and logs record paths and timings, so their JSON bytes are not the target.

For descriptors that defer notices until packaging, also set `MOM_TEST_NATIVE_REPRO_NOTICES`,
`MOM_TEST_NATIVE_REPRO_NOTICES_SHA256`, `MOM_TEST_NATIVE_REPRO_NOTICE_REVIEW` and
`MOM_TEST_NATIVE_REPRO_NOTICE_REVIEW_SHA256` (absolute paths plus explicit hashes); each pass
packages into a fresh sibling directory. For Linux cold/warm cache qualification set
`MOM_TEST_NATIVE_REPRO_CACHE_MODE=warm` and provide a fresh, empty, dedicated cache overlay at
`build/cache` (never clear your development cache): the first pass must miss every application
object and the second must validate and reuse the same cohort.

## Build design notes

- Size reduction uses archive selection, dead-section elimination, stripping and memory-only
  compression, not whole-program LTO: Intel Core bitcode is materialized with its original compiler
  before linking with the GPU LLVM toolchain, whose reader cannot consume that newer IR safely.
  Packed executables decompress in memory at every launch, including replacement workers.
- Linux LLVM consumers use an installed-SDK handoff instead of restoring the compiler build tree:
  the producer fully admits source and build, then exports the installed prefix and unchanged
  receipts with a separately pinned `handoff.json`; consumers verify the installed inventory and
  receipt chain without historical build paths. Missing or mismatched pins fail closed.
- GPU factory transports carry a hash-pinned `handoff.json` binding the unchanged
  factory/configuration/isolation receipts and isolated objects to the original SDK input hashes.
  The producer rechecks the SDK files before and after packaging; final assembly rechecks the
  current source and exact linked object cohort.
- Windows controller support builds I/O/OpenSSL and Hermes in parallel with Intel 2026.2. Intel
  Windows cross-builds pass explicit `/Tc` and `/Tp` source operands (`icx-cl` otherwise reads Linux
  `/workspace/...` filenames as warning options), and the pinned Microsoft SDK selection includes
  static `delayimp.lib` for LLVM's delay-load edges. Transports keep selected static libraries,
  headers and unchanged producer receipts, not executables or build caches.
- Handoffs and receipts are build provenance, not runtime or publication qualification.

## CI layout

- `stability.yml` runs the source gates (`source-gates.yml`: lint, typecheck, logic/host tests on
  Linux, PowerShell syntax and logic on Windows) on pull requests and pushes to master. The complete
  native build runs on `workflow_dispatch` and on every `v*` tag through `release.yml`.
- `build-release-artifacts.yml` holds the whole native graph: source gates, Engineering hashing
  (`test-engineering.yml`: CPU vectors, addon contracts and portable SYCL CPU algorithms under Node.js
  on Linux and Windows), Linux and Windows SDK producers, components, applications, raw and packed
  runtime lanes (`test-native-release.yml`: `cpu-cli`, `portable-cpu` and, on Linux, `glibc-floor`;
  40-minute jobs with `MOM_TEST_NO_POOL_NETWORK=1`), packing (`pack-native-application.yml`, from the
  raw binary and compact build receipts, no SDK or application rebuild, 30 minutes) and packaging
  (`package-native-application.yml`). Packaging waits for every gate; `release.yml` publishes only the
  two archives whose SHA-256 the package jobs reported, and only its tag job has `contents: write`.
  Hosted CPU checks do not replace physical-GPU correctness or performance runs.
- Linux producer jobs use `native-job.yml`. It prepares the glibc sysroot, exports the `/tmp` work
  roots (`scripts/ci/job.js`), the caller's producer pins, `MOM_BUILD_JOBS=4` (public runners have 4
  vCPU/16 GB) and a job deadline `MOM_CI_DEADLINE_EPOCH` five minutes before `timeout-minutes`.
  Downloads land flat in `$RUNNER_TEMP/incoming`; artifacts are named after their files and kept for
  three days. An optional `cache` input restores and saves a named SDK work root with
  `actions/cache` (`scripts/ci/cache.js`; currently `linux-llvm`). The key hashes the recipe and every
  input admission compares, a hit is only a candidate that the producer re-admits, and a release
  never knows how the root was obtained.
- Stage logic lives in `scripts/run-native-ci.js` (stage dispatcher), `scripts/native-ci-*.js` (stage
  implementations, shared job and tar helpers) and `scripts/ci/` (job drivers, sealing, per-platform
  application, JIT, DPC++, host and LLVM steps and PowerShell helpers).
- Sequential chains run as one job of at most 330 minutes: Linux LLVM, Linux source-JIT
  (`scripts/ci/linux-jit.js`), Windows LLVM (`scripts/ci/windows-llvm.js`) and Windows source-JIT
  (`scripts/ci/windows-jit.js`). Chain drivers (`scripts/ci/chain.js`) keep each phase's pinned state
  handoff, fresh-root admission and 55-minute deadline but pass state locally instead of through
  artifacts. Other producers are 30- or 60-minute jobs whose internal deadline is that
  `MOM_CI_DEADLINE_EPOCH`, five minutes before the timeout.
- Heavy producers run under `scripts/run-bounded-native-ci.sh` (a swap-free 12-GiB scope sized for
  four build jobs on a 16 GB runner).
- Work roots and artifact names carry the fixed suffix `MOM_NATIVE_CI_SUFFIX=ci` instead of a run id,
  so "Re-run failed jobs" reuses earlier artifacts and uploads overwrite them. A job refuses to start
  when a work root from an earlier job is still on the runner.
- `tests/workflows.js` checks action pins, permissions, timeouts, artifact producers, job outputs and
  referenced scripts.

## Useful entrypoints

| Task                           | Entry point                                                                |
| ------------------------------ | -------------------------------------------------------------------------- |
| Run MoM in Engineering Mode    | npm run dev -- [MoM arguments]                                             |
| Lint and strict type check     | npm run check                                                              |
| Logic/CPU/GPU tests            | npm test -- logic, cpu, or an explicit gpu-* selector                      |
| Engineering archive build/test | npm run test:deploy                                                        |
| Build standalone Linux release | npm run build:release                                                      |
| Advanced standalone build      | npm run build:release -- --native <sdk.json> <new-output>                  |
| Package a standalone build     | node scripts/package-native-release.js <entrypoint.json> <cmake> <version> |
| Check a standalone build       | node scripts/check-native-release.js <entrypoint.json> <lane>              |
| GPU compiler/backend matrix    | [GPU-CONFIG.md](GPU-CONFIG.md)                                             |

Prefer the maintained entrypoints over ad hoc compiler commands. Preserve fresh receipts and raw
logs for each stage, and report build-only, runtime, packaging and publication evidence as
separate results.

## Performance measurements

### Measurement protocol

- **Local reference hosts:** [README.md](README.md) reports warm steady-state rates measured on Ubuntu 26.04 LTS and
  Windows 11 24H2 with one GPU per process. Power limits: RTX 5060 Ti `150 W`, RX 9060 XT `145 W`, Arc B580 `190 W`
  default, Arc A770 `190 W` observed cap. Intel Arc rates use Intel compute runtime `26.31` (B580) and `26.22` (A770);
  Ubuntu 26.04's packaged `26.05` runtime is slower on `c29` and `autolykos2`.
- **Warm steady state:** under a power cap, a cold card initially clocks higher and drifts downward as it warms. Runs
  discard a warm-up arm or opening windows until temperature and clock stabilize before averaging steady windows.
- **Arc A770 thermal arms:** A770 rows are Linux-only (except the community-reported Windows PearlHash cell). Because
  its host cannot hold `190 W` cool on the heaviest algorithms, A770 cells use bounded arms starting at `<= 55 C`,
  discarding one 10-s window, measuring the next three, and ending below `80 C`.
- **Representative-card tuning policy:** tuning targets one representative card per architecture (e.g., RX 7800 XT for
  RDNA3, RX 9060 XT for RDNA4, RTX 2060 SUPER for Turing). The RTX 2080 Ti appears in [MORE-GPUS.md](MORE-GPUS.md)
  only for `c30`, `meowpow`, and `octopus`, which do not fit 8 GB. Architecture splits use hardware properties (cache
  size, bus width, CU/SM count), never product names.

### References

#### Reference rules and qualifiers

The last column in [README.md](README.md) and [MORE-GPUS.md](MORE-GPUS.md) identifies the comparison basis (a slash
separates Linux and Windows peers):

- **Peer:** fastest comparable result on the same GPU model (benchmark or loopback pool; share-counted exceptions are
  noted below).
- **Hardware model:** used when no reliable peer is available. A `limit` label requires MoM's Linux rate to reach at
  least `90%` of the bound with a matching profile; otherwise the label stays `bound` (`memory bound`, `compute bound`,
  `tensor bound`). The B580 `zhash` row retains its prior model for continuity.
- **`pending`:** reference still needs measurement (currently A770 `hoohash`; RTX 4060 Ti `hoohash` has no peer and
  was closed by decision).
- **Cross-OS `(Linux)` suffix:** compares a Windows cell against the Linux peer or bound on the same card: RTX 5060 Ti
  `evrprogpow`, `firopow`, `meowpow`, `nexapow`, `hoohash`, `pearlhash`; RX 9060 XT `hoohash`, `pearlhash`, `c30`;
  Arc B580 `hoohash`, `octopus`, `c30`, `zhash`, `equihash192_7`, `beamhash3`, `xelishashv3`; Arc A770 `pearlhash`.
- **Cross-card peer runs (`MORE-GPUS.md`):** the peer ran on another card of the same model for GTX 1080 Ti `fishhash`
  and `karlsenhashv2` (3.75% lower peer memory clock), RTX 2060 SUPER `c29`, `verthash`, `etchash`, and `autolykos2`,
  RTX 3060 `c29` (`125 W` peer vs `135 W` MoM), `verthash` (`125 W` peer vs `165 W` MoM), and `etchash`, GTX 1080 Ti
  `autolykos2`, and RTX 4060 Ti `cn/gpu` and `xelishashv3`.

#### README GPUs (Arc B580, Arc A770, RTX 5060 Ti, RX 9060 XT)

- **Windows 11 recheck:** refreshed Windows cells across RTX 5060 Ti (`150 W`), Arc B580 (`190 W`), and RX 9060 XT
  (`145 W`) — `c30` on all three cards, `autolykos2` on RTX 5060 Ti, `beamhash3`, `equihash192_7`, `zhash`, `octopus`,
  and `nexapow` on Arc B580, and `beamhash3`, `equihash192_7`, and `zhash` on RX 9060 XT. Percentages scale against the
  same peer or hardware-bound denominator, except B580 `beamhash3`, which uses the `37.9 Sol/s` Linux bound in the table
  below (`28.30 Sol/s = 75%`).
- **Arc A770 peers:** `kawpow`, `nexapow`, `fishhash`, `autolykos2`, `cn/gpu`, `walahash`, `beamhash3`, `zelhash`,
  `zhash`, and `etchash` peer numbers are approximate (shorter/thermally limited runs or different pool workloads). The
  A770 Windows `pearlhash` rate (`89.00 TH/s`) is community-reported
  ([discussion #8](https://github.com/MoneroOcean/mo-miner/discussions/8)), not a controlled local run.
- **Arc A770 `karlsenhashv2`:** Linux Alchemist queues one `2^18` half-batch (`~16.5 ms`) ahead by default, keeping
  live latency bounded (`~33 ms`) while hiding Level Zero per-batch turnaround (`15.59 MH/s`, `103%` of `15.17 MH/s`).
- **RTX 5060 Ti `nexapow`:** reference is counted from verified loopback-pool shares (`87.8 MH/s` at `150 W`; the peer's
  benchmark display reads 8–15% higher).
- **RTX 5060 Ti `pearlhash` FP8 (V4):** every V4 job multiplies `4096 x 589,824 x 6,144` at rank `32`, reported in
  credited `TH/s` (`10^12 MAC/s`). Only NVIDIA SM 12.0 ships a bit-exact FP8 route; unsupported threads idle until the
  next V3 job. At `150 W`: Linux `90.85 TH/s` vs `90.76 TH/s` same-session peer (`100.1%`, verified on stub-pool and
  testnet shares); Windows `89.88 TH/s` (`99%` of the Linux peer).

#### AMD GPUs (Radeon Pro W6800, RX 7800 XT)

- **W6800 (`213 W`):** `autolykos2` peer mined a different table height; `nexapow` peer display diverges from counted
  shares (use verified share rate).
- **RX 7800 XT (WSL2, board defaults):** WSL2 exposes no power/clock sensors, and runs span multiple hosts.
  - `c29` scales with host CPU speed: `99%` of peer on Ryzen 7 7700X (the cell), `97.8%` on Core Ultra 5 245KF, `84%`
    on Core i7-11700F.
  - `verthash` (`961 KH/s` vs `957`/`969 KH/s`) and `nexapow` (`71.29 MH/s` peer) compare verified stub-pool shares.
  - `hoohash` (`18.73 MH/s`) compares conservatively against the peer's `2.19 MH/s` startup autotune rate (its mining
    loop reported no rate under WSL2).
  - `meowpow` uses the memory limit (`37.4 MH/s`) because peer readings swung `3–36 MH/s`; `autolykos2` matches the
    peer's height `600,000` (2 GB) benchmark table.

#### NVIDIA GPUs (GTX 1080 Ti, Tesla V100, RTX 2060 SUPER, RTX 2080 Ti, RTX 3060, RTX 4060 Ti)

- **Per-card power limits:**
  - **GTX 1080 Ti:** `250 W` across all rows.
  - **Tesla V100-SXM2:** `300 W` (`150 W` for `hoohash`, where stock `300 W` reached `35.11 MH/s`).
  - **RTX 2060 SUPER:** `175 W` (`125 W` for `hoohash`, `kawpow`, `evrprogpow`, `firopow`, and the `nexapow` baseline).
  - **RTX 2080 Ti:** `300 W` for `meowpow` and `octopus`; `250 W` for `c30`.
  - **RTX 3060:** `125 W` for `zhash`, `autolykos2`, `hoohash`, `walahash`, and `pearlhash`; `135 W` for `c29`, `c30`,
    `equihash192_7`, `octopus`, and `xelishashv3`; `165 W` for `nexapow`, `verthash`, and `fishhash`; `170 W` for
    `cn/gpu`, `karlsenhashv2`, `zelhash`, and `beamhash3`.
  - **RTX 4060 Ti:** `160 W` (`110 W` for `pearlhash`, `165 W` for `zhash`, `176 W` for `equihash192_7`).
- **Share-counted and special references:**
  - `nexapow` (five cards): references are counted from offline-verified loopback-pool shares (`17.59`, `45.72`,
    `44.57`, `53.15`, and `87.02 MH/s` on 1080 Ti, V100, 2060 SUPER, 3060, and 4060 Ti; peer displays can read high).
  - `octopus` (V100): reference counts proxy-accepted shares at epoch 309 (peer displayed `104.6 MH/s`).
  - `equihash192_7` (older NVIDIA): peer reports `Sol/s`, converted to `I/s` via its own `Sol/s`-per-`I/s` ratio.
  - `meowpow` (GTX 1080 Ti): peer mined the larger live DAG; RTX 2060 SUPER and RTX 4060 Ti (8 GB) are unavailable once
    the 4×-epoch DAG exceeds 8 GB (`10.09 GiB` at epoch 291).
  - `fishhash` / `karlsenhashv2` (RTX 2060 SUPER): uses the card's memory limit (`23.9 MH/s`) because the peer's host
    card throttled to `450–570 MHz` on memory-bound work.
  - `pearlhash` V3: compares rank-128 runs at each miner's tuned dimensions, counting identical consensus matrix work.
    V100 uses live runs with independent proof verification (`175/175` proofs accepted).

### Hardware limits

Divide a measured memory or compute rate by the operations or bytes per hash to obtain a throughput bound; for
multi-stage solvers, sum modelled pass times before converting to graphs or solutions per second. Rules:

- A `limit` label (`memory limit`, `compute limit`, `tensor limit`) requires MoM's Linux rate to reach `>= 90%` of the
  bound with a matching profile; otherwise the cell carries `bound`.
- Bounds count algorithm work timed on solver-free probes (`calib`, `memcal`, `trafcap`, `bindcap`) sustained at the
  table power caps. If MoM exceeds a model by more than the probe spread (`1.5%`), the model is retired as a limit.

#### Memory limits: DAG and table algorithms

Each hash reads a fixed number of random items from a table much larger than cache, so random-item probe throughput at
the benchmark table size bounds the rate (`miner/jobs.js` heights):

| Algorithm                   | Random reads per hash            | Item                   | Table at MoM's benchmark height            |
| --------------------------- | -------------------------------- | ---------------------- | ------------------------------------------ |
| `etchash`                   | 64                               | 128 B                  | 4.21 GiB (epoch 411)                       |
| `kawpow`                    | 64                               | 256 B                  | 5.59 GiB (epoch 587)                       |
| `firopow`                   | 64                               | 256 B                  | 5.10 GiB (epoch 461)                       |
| `evrprogpow`                | 64                               | 256 B                  | 4.17 GiB (epoch 150)                       |
| `meowpow`                   | 64                               | 256 B                  | 4.44 GiB (epoch 110, 4x epoch for sizing)  |
| `octopus`                   | 32                               | 256 B                  | 8.53 GiB (epoch 290)                       |
| `fishhash`, `karlsenhashv2` | 96 (32 rounds of 3)              | 128 B                  | 4.50 GiB                                   |
| `autolykos2`                | 33 rows (row i, then 32)         | 32 B                   | 6.45 GiB (height 1806198)                  |
| `verthash`                  | 4096, each dependent on the last | 32 B at 16-B alignment | 1.20 GiB (1.59 GiB with one item per line) |

Interpolated random-read memory limits (MH/s) on the probed cards (`fishhash`/`karlsenhashv2` reach `100–101%` where
three independent lookups per round slightly outrun dependent probe chains):

| GPU        | Probe         | `etchash` | ProgPoW family | `octopus` | `fishhash`, `karlsenhashv2` |
| ---------- | ------------- | --------- | -------------- | --------- | --------------------------- |
| 7800 XT    | memcal        | 67.6      | 37.4           | 74.8      | 45.1                        |
| 2080 Ti    | calib         | 50.3      | 35.6           | 71.1      | 33.5                        |
| 1080 Ti    | calib (260 W) | 32.5      | 25.1-25.3      | 49.8      | 21.6                        |
| 1080 Ti    | calib (250 W) | 32.2      | 22.5           | 44.9      | 21.3                        |
| V100       | calib         | 93.2      | 54.1           | 107.2     | 62.1                        |
| 2060 SUPER | calib         | 35.9      | 25.7           | -         | 23.9                        |
| 3060       | calib         | 40.3      | 20.5           | 41.0      | 26.9                        |
| 4060 Ti    | calib         | 33.5      | 16.7-16.8      | -         | 22.3                        |

Local and W6800 page-read bounds:

- **`octopus`:** page-walk models exclude matrix stages unless hidden by page latency.
  - Arc A770 (Linux): `0.716–0.720 G pages/s` over `8.53 GiB` -> `22.4–22.5 MH/s` bound (final kernel runs at `100.4%`;
    matrix stages take `11%`).
  - Arc B580 (Linux/Windows): `1.756–1.766 G pages/s` with compression off -> `55.2 MH/s` bound. Linux's persistent
    fused kernel reaches `47.43 MH/s` (`86%`, EU-limited alongside page latency); Windows uses the three-kernel route
    (`44.62 MH/s`, `81%`).
  - RX 7800 XT: `74.8 MH/s` page bound (`86%`); W6800 (`213 W`): `53.5 MH/s` page bound (`1.711 G pages/s`; MoM's
    split producer/walker reaches `42.40 MH/s`, `79%` of bound / `80%` of live peer).
- **`xelishashv3`, Arc B580:** `67,968` stage-3 steps with 5 dependent random 8-byte loads each (`1.77 G reads/s`
  probe) -> `5.21 KH/s` bound. MoM runs compression-off delayed walks in 18 launches of 512 chains (`3.13 KH/s`, `60%`).

#### Memory bounds: bucketed solvers

`c29`, `c30`, `zhash`, `equihash192_7`, and `beamhash3` generate records, append to buckets, and rewrite survivors pass
by pass. Each pass is bounded by its slowest resource — hash compute (SipHash / BLAKE2b), stream traffic, scattered
appends (plus stream reads where Intel shares the path), or sparse kernel launches — timed on `trafcap`/`bindcap`:

| GPU, Linux | Read, write, copy GB/s | SipHash-4-8, 2-4 G/s         | BLAKE2b tails G/s | Appends of 8 B, G records/s: best, bucket-major | Empty launch |
| ---------- | ---------------------- | ---------------------------- | ----------------- | ----------------------------------------------- | ------------ |
| B580       | 451, 360, 378          | 16.4, 26.6                   | 2.08-2.24         | 17.5 (probe 15.5), 14.0                         | 12-22 us     |
| A770       | 418, 463, 435          | 20.9, 45.5                   | 1.88-2.12         | 13.6, 4.4                                       | 22-30 us     |
| 5060 Ti    | 426, 423, 377          | 22.1 (20.2 at the cap), 39.0 | 3.0-3.1           | 17.0, 8.6                                       | 7-13 us      |
| 9060 XT    | 318, 303, 274          | 15.0, -                      | -                 | 13.5, 9.4                                       | -            |

| Cell, Linux          | MoM, ms on the card   | Bound                | Largest passes of the bound, ms                               | MoM / bound                |
| -------------------- | --------------------- | -------------------- | ------------------------------------------------------------- | -------------------------- |
| `c30` B580           | 2.81 g/s (356 ms)     | 3.87 g/s (259 ms)    | seed 66 (SipHash), dense rounds 188 (two reads plus appends)  | 73%                        |
| `c30` A770           | 2.47 g/s (405 ms)     | 3.24 g/s (309 ms)    | seed 79 (appends), dense rounds 225 (two reads plus appends)  | 76%                        |
| `c30` 5060 Ti        | 4.15 g/s (241 ms)     | 4.90 g/s (204 ms)    | seed 53 (SipHash), dense rounds 148 (stream traffic)          | 85%                        |
| `c30` 9060 XT        | 3.64 g/s (275 ms)     | 4.07 g/s (246 ms)    | seed 80 (appends), dense rounds 157 (stream traffic)          | 89%                        |
| `c29` A770           | 5.97 g/s (168 ms)     | 6.06 g/s (165 ms)    | seed 40 (tiled single appends), first two rounds 73           | 98%                        |
| `zhash` B580         | 88.14 Sol/s (22.1 ms) | 81.4 Sol/s (23.9 ms) | generation 5.0 (BLAKE2b), rounds 3.7-5.3 (reads plus appends) | 108% (prior model)         |
| `equihash192_7` B580 | 21.00 I/s (45.3 ms)   | 23.9 I/s (40.5 ms)   | generation 7.5 (BLAKE2b), rounds 4.3-6.8 (reads plus appends) | 88%                        |
| `equihash192_7` A770 | 19.51 I/s (50.0 ms)   | 21.1 I/s (46.2 ms)   | generation 8.9 (BLAKE2b), rounds 4.3-8.0 (reads plus appends) | 93% (scaled, not profiled) |
| `beamhash3` B580     | 29.64 Sol/s (66.3 ms) | 37.9 Sol/s (51.9 ms) | four rounds of 11.5 each (stream traffic)                     | 78%                        |

Key remaining gaps below `90%`:

- **`c30` B580 (`73%`) / A770 (`76%`) / 5060 Ti (`85%`) / 9060 XT (`89%`):** holding a 64-edge SipHash block per lane
  accounts for most of the seed gap (`112 vs 66 ms` on B580; `73 vs 53 ms` on 5060 Ti even with warp-staggered 31-slot
  local storage); sparse rounds (`320` launches) add `19–21 ms`. On A770, 8-byte seed records cut seed time from `120`
  to `84 ms` at the cost of `2.0 GiB` extra round-0 reads.
- **`c29` A770 (`98%`):** tiled 512-slot single 8-byte appends reach `41 vs 40 ms` in seed (`64 KiB` local memory
  cannot park 16,384 bucket pairs profitably).
- **`zhash` B580 (`108%`):** the `81.4 Sol/s` model predates parent-bin records and is kept for continuity only.
- **`equihash192_7` B580 (`88%`) / A770 (`93%`):** A770 stays `memory bound` because its pass time is scaled rather than
  freshly profiled after shrinking final record sizes.
- **`beamhash3` B580 (`78%`):** tiled paired-partition rounds 1–3 take `14.2–15.3 ms` vs `11.5 ms` (`75–81%` of stream
  bound; key scan, gather, and stores share the pass).

#### Compute bounds

- **`hoohash`, Arc B580 (Linux):** a hash requires `2` BLAKE3 compressions, `3,715` linear terms, `256` zero-nibble
  steps, and `125` nonlinear terms (`41` exp, `41` sin², `43` rsqrt, `31` FP64 divides). At probe peaks (`193.8 G`
  uniform linear terms/s, `78.9 G` 64-bit product pairs/s, `4.21 G` BLAKE3/s), integer work alone takes `21.73 ns` ->
  `46.0 MH/s` bound (assuming FP64 overlaps). MoM's phased filter reaches `11.13 MH/s` (`24%` Linux; `10.48 MH/s`, `23%`
  Windows); per-lane cursors turn table reads into gathers and stall lanes waiting for subgroup nonlinear evaluations.
- **`hoohash`, W6800 (`213 W`):** at probe peaks (`376 G` linear terms/s, `244 G` product pairs/s, `10.5 G` BLAKE3/s),
  `10.73 ns/hash` -> `93.2 MH/s` bound. MoM's preloaded unrolled runs reach `21.90 MH/s` (`23%`; same lane-schedule gap).

#### Tensor bounds

- **`pearlhash`, Arc A770 (Linux):** register-only `dpasw` peaks at `123 T MAC/s` (`2000 MHz`, under `190 W`). MoM's
  fused 256-byte A-band XMX loop reaches `95.80 TH/s` (`78%`; operand loads and power cap limit sustained clocks).

### Pending references

- **Arc A770 `hoohash`:** no peer runs HooHash on Intel GPUs; needs a compute bound at the driver's emulated FP64 rate,
  measured like the B580's.

### Rows left below the reference

A reason in the final column of [README.md](README.md) or [MORE-GPUS.md](MORE-GPUS.md) explains why tuning stopped:
`cost over benefit` closes a row where remaining routes cost more code or card-specific complexity than they can gain;
`bound` labels name the measured hardware bottleneck; `live batch` marks intentional shorter batches that increase valid
pool shares at a small benchmark cost.

#### README GPUs

- **RTX 5060 Ti `pearlhash` (`95%`, compiler bound):** peers get `4.3%` more tensor work per clock from hand-scheduled
  SASS; `ptxas` reschedules any source order (about 100 source variants and 21 `ptxas` options never beat production at
  `150 W`), and hand-assembled SASS is out of scope.
- **RTX 5060 Ti `octopus` (`97%`, live batch):** `589,824`-item batch (`~12 ms`) trades `2.4%` benchmark rate for
  `+9.4%` valid shares on a recorded live Conflux job stream (`49.0 vs 44.8 MH/s`).
- **RX 9060 XT `octopus` (`94%`, memory bound):** walk alone hits `98.6%` of the page-read calibration; live batch costs
  `1.0%` of bench (`35.52 vs 35.86 MH/s`).
- **RTX 5060 Ti `karlsenhashv2` (`96%` Linux / `98%` Windows, live batch):** `524,288`-item Linux (`~15 ms`) and
  `1,048,576`-item Windows (`~30 ms`) batches trade `~1.8–1.9%` bench for `+7–9%` valid shares on ~0.9 Hz block updates.
- **RTX 5060 Ti `xelishashv3` (`96%`, memory bound):** stage 3 runs at `99%` of the probe ceiling; stages 1 and 4 take
  the remaining `3%` and share the same DRAM bus.
- **RTX 5060 Ti `nexapow` (`98%`, IMAD bound):** curve kernels are `IMAD.WIDE`-issue bound (`81–85%` of peak); six
  measured levers lost `0.6–21%`.
- **RTX 5060 Ti `beamhash3` (`94%` Linux / `92%` Windows, cost over benefit):** rounds 1–3 move rows at `89–90%` of copy
  bandwidth while filling the register file (`118` regs/SM), preventing seed overlap; all tested seed/join levers lost.

#### MORE-GPUS.md GPUs

**Cuckoo (`c30`)**

- **RX 7800 XT `c30` (`96%`, atomic bound):** seed is append-bound (`13.1 G/s` on card); 8-byte wide edges
  (`prefers_c30_wide_edges`, `> 433 GB/s`) now default on and predict `> 2%` gain (unmeasured on this card).
- **V100 `c30` (`94%`, cost over benefit):** 13-bit two-word pairing needs `64–95 KiB` shared memory, exceeding
  AdaptiveCpp CUDA's `48 KiB` SM 7.0 limit; tested FIFO/round/batch levers all lost.

**Equihash (`beamhash3`, `zelhash`, `equihash192_7`, `zhash`)**

- **GTX 1080 Ti (`74%`), RTX 2060 SUPER (`83%`), V100 (`85%`), RTX 3060 (`86%`) `beamhash3` (cost over benefit):**
  rounds 1–4 are small-L2 gather/bandwidth limited; thin level 0, directory rounds, and whole-bucket finals landed, and
  closing the remaining gap requires architecture-specific partitioning/solver redesigns.
- **GTX 1080 Ti (`70%`), RTX 2060 SUPER (`87%`), RTX 3060 (`89%`) `zelhash` (cost over benefit):** packed level 2,
  two-pass SM 6.1 rounds, and tiled SM 8.6 round 1 landed; remaining levers model `<= 91–93%`, leaving only
  architecture-specific redesigns.
- **GTX 1080 Ti (`58%`), RTX 2060 SUPER (`57%`), RTX 3060 (`65%`), V100 (`86%`), RTX 4060 Ti (`87%`) `equihash192_7`
  (cost over benefit):** small-L2 bin scans dominate on Pascal/Turing/Ampere (`~1,000–1,500`-line new solver needed for
  `90%`); on V100 and 4060 Ti, remaining record-shrinking models fall short of `99%` bandwidth/time requirements.
- **GTX 1080 Ti (`57%`) and RX 7800 XT (`96%`) `zhash` (cost over benefit):** Pascal needs a `600–800`-line Pascal-only
  tiled two-pass join; on RX 7800 XT, 14-bit buckets regressed `19–55%` across untiled and tiled layouts.

**DAG and table solvers (`kawpow`, `evrprogpow`, `firopow`, `meowpow`, `etchash`, `fishhash`, `karlsenhashv2`, `verthash`, `octopus`)**

- **RX 7800 XT `kawpow`/`evrprogpow` (`98%`), GTX 1080 Ti `firopow` (`98%`), V100 `fishhash`/`meowpow` (`98%`),
  W6800 & RX 7800 XT `etchash` (`98%`), RTX 2060 SUPER `kawpow` (`98%`) (cost over benefit):** at or within ~1–2% of
  peer or random-read ceilings with no shared lever left (evict-first DAG loads on SM 7.5 gained `+0.53%` for `+11.8 W`).
- **V100 `kawpow` (`92%`, cost over benefit):** evict-first DAG loads landed (`+7.5%`); instruction trims save too little
  energy at the `300 W` cap to reach `99%` without Volta-only code.
- **RTX 2060 SUPER `etchash` (`97%`, memory bound):** MoM runs at `99.1%` of its card's `35.85 MH/s` random-read limit
  (peer ran on a faster card of the model).
- **RTX 3060 `karlsenhashv2` (`98%`, live batch):** intentional `524,288`-item Linux live batch.
- **GTX 1080 Ti `verthash` (`96%`, cost over benefit):** line layout already runs at `98.9%` of the card's bare 4-lane
  dependent-read calibration (`483.94 KH/s`).
- **W6800 (`80%`), GTX 1080 Ti (`74%`), RTX 3060 (`74%`), V100 (`66%`) `octopus` (cost over benefit):** producer/walker
  split (`+20%` on W6800), DP4A one-wave GEMM (1080 Ti), 32-bit carry (3060), and 16-lane wide walk (`+34.6%` on V100)
  landed; an 800-line NTT prototype on W6800 gained only `+3.9%`, and remaining gaps need per-architecture rewrites.

**Compute and hash solvers (`xelishashv3`, `hoohash`, `nexapow`)**

- **GTX 1080 Ti (`91%`), RTX 2060 SUPER (`88%`), RTX 3060 (`94%`), V100 (`95%`), RTX 4060 Ti (`97%`) `xelishashv3`
  (cost over benefit):** parallel scratch, merged walk (V100), and 128-byte stage-3 runs landed; optimistic remaining
  shared levers stay below `99%` (4060 Ti is already DRAM-bound on its 128-bit bus).
- **W6800 (`23%` of bound) and RTX 4060 Ti (no peer) `hoohash` (cost over benefit):** phased filter and preloaded
  unrolled runs landed; RTX 4060 Ti (`23.62 MH/s`) is well above Ada peer expectations, and further work closes no row.
- **W6800 (`89%`), RX 7800 XT (`96%`), GTX 1080 Ti (`96%`), RTX 2060 SUPER (`92%`), RTX 3060 (`95%`), RTX 4060 Ti
  (`93%`) `nexapow` (cost over benefit):** GLV/cache/`glv6-hot12` tables, deferred y, split nonce addition, and L2 cache
  hints (`+9.9%` on 4060 Ti) landed; remaining gaps hit `IMAD.WIDE`/VALU or 8 GB VRAM random-read ceilings (`~83.3 MH/s`
  optimistic roofline on 4060 Ti) with no bounded shared lever left.

**PearlHash (`pearlhash` V3)**

- **RX 7800 XT (`97%`), RTX 2060 SUPER (`94%`), V100 (`90%`), GTX 1080 Ti (`85%`), RTX 3060 (`84%` at `125 W`),
  RTX 4060 Ti (`84%` at `110 W`) (cost over benefit):** INT7 PearlHash V3 tuning was closed as the network transitions to
  FP8 V4, after landing A-tile prefetch (`+17%` on 7800 XT), GPU proof-tree retention (`+14–15%` on V100), fixed-B
  reuse/packed-B (`1080 Ti`), 16-byte A packets (`2060 SUPER`), and `16384x65536` B reuse (`4060 Ti`).
