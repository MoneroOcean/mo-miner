# Development and native builds

This guide covers developer workflows for the `mo-miner` repository: Engineering Mode, tests, and
the standalone release build. Terms: *Engineering Mode* runs the JavaScript controller from a
checkout, the *Engineering archive* is the legacy Node.js package, and the *standalone release* is
the user-facing native `mom` package described in [README.md](README.md). GPU routing details and
the optional GPU controls live in [GPU-CONFIG.md](GPU-CONFIG.md); the Windows development VM
workflow is in [scripts/windows-multicompiler.md](scripts/windows-multicompiler.md).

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
the one-nonce test path, which the vectors alone never compare. `gpu-pearlhash-fixed-b` is for a GPU
whose PearlHash route keeps B between the attempts of one header (Arc B580 class): it mines the
benchmark header with B kept and with B prepared again for every attempt and compares each attempt's
search checksum, commitments, winners, jackpots and proof digests. No suite connects to a mining pool.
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

## Performance measurements

The README table reports steady-state rates measured on Ubuntu 26.04 LTS and Windows 11 24H2 with
one GPU per process. Power limits: RTX 5060 Ti 150 W, RX 9060 XT 145 W, B580 not limited, A770 at
its observed 190 W cap. Linux rates come from release executables; Windows rates come from release
executables or source-built workers. Intel Arc rates use Intel's current compute runtime (26.31 with
the B580, 26.22 with the A770); Ubuntu 26.04's packaged 26.05 runtime is slower on `c29` and
`autolykos2`.

Cells and brackets use the warm steady state. A run on a cold card first shows a transient: under a
power cap, the clock falls while the card warms, and the rate falls with it. So a warm-up arm is discarded,
or a run's first windows until temperature and clock stop moving, and the windows after that are measured.
Example: NexaPoW on the RTX 5060 Ti under Windows. One arm's eight 10-s windows at 150 W ran from 63 C,
2602 MHz and 86.87 MH/s down to 75 C, 2527 MHz and 85.67 MH/s. Every later arm stayed at 75-77 C and
2501-2538 MHz, and the warm defaults read 85.45 and 85.47. The Windows cell is that steady 85.46, not the
86.53 that a run's opening windows gave.

A770 rows are Linux-only, except the Windows PearlHash cell below.

### References

Each percentage in the README and [MORE-GPUS.md](MORE-GPUS.md) tables compares MoM with the one
reference named in the row's last column:

- A peer miner: the fastest other miner measured on the same GPU model, from its own benchmark
  display (offline benchmark, or mining against a loopback stub pool at MoM's benchmark heights).
- A hardware limit, only where no peer runs on that GPU: `memory limit`, `compute limit` or
  `tensor limit` (below).
- `pending`: neither has been measured; [Pending references](#pending-references) names the
  measurement each one needs.

The tables leave qualifiers out; these references differ from a same-card, same-OS peer run:

- A770: the peers for `kawpow`, `nexapow` (WildRig), `fishhash`, `autolykos2`, `cn/gpu`, `walahash`
  (SRBMiner), `beamhash3`, `zelhash`, `zhash` (lolMiner) and `etchash` (Nanominer) ran on the same
  A770, but in short or thermally throttled runs or on a different pool workload, so these
  percentages are approximate.
- A `(Linux)` suffix compares a Windows cell with the Linux rate of the peer or limit on the same
  card: RTX 5060 Ti `evrprogpow`, `firopow`, `meowpow` (SRBMiner) and `nexapow` (lolMiner), RTX 5060
  Ti and RX 9060 XT `hoohash` (the hoo_gpu miners), B580 `octopus`, B580, RTX 5060 Ti and RX 9060 XT
  `c30`, B580 `zhash`, `equihash192_7`, `beamhash3` and `hoohash`, and A770 `pearlhash`. The A770
  Windows PearlHash rate is a community-reported result
  ([discussion #8](https://github.com/MoneroOcean/mo-miner/discussions/8)), not a controlled
  same-system measurement.
- Every rented RX 7800 XT, 7900 XT and 9070 XT node is another card of the model, so a MoM cell and
  its peer come from one node; the cells of one GPU span several nodes, all running the same
  release build of master e1ed3275. Two peers ran on another node of the model: RX 7900 XT
  `verthash` (TeamRedMiner; MoM's run gave no rate on its node) and RX 9070 XT `etchash` (BZMiner, on an
  older DAG; lolMiner rejected the node). The RX 7800 XT `meowpow` cell uses the memory limit
  because SRBMiner's readings on its node swung between 3 and 36 MH/s.
- RTX 5060 Ti `nexapow`: lolMiner's rate is credited from pool shares that an independent NexaPoW
  reference recomputed (87.8 MH/s at 150 W); its offline benchmark display reads 8-15% higher.
- The W6800 `autolykos2` peer mined a different table than MoM's benchmark height, and the W6800
  `nexapow` peer's display reads high or low against counted shares.
- RTX 2080 Ti `pearlhash`: the peer's rate is credited from independently verified shares at its own
  matrix shape, and MoM's row comes from build e1c42ef2 at its automatic shape, so the two may count
  different matrix work.
- GTX 1080 Ti, V100, RTX 2060 SUPER, RTX 3060 and RTX 4060 Ti rows: most of each card's MoM cells come from
  one coverage run on one rented card (1080 Ti, V100 and 2060 SUPER on master f585c7b3's AdaptiveCpp
  CUDA worker, the 3060 and 4060 Ti mostly on master 649cd45e's DPC++ worker). V100 PearlHash uses
  e4109013 and RTX 2060 SUPER PearlHash e1c42ef2. The 1080 Ti, V100 and 2060 SUPER ZelHash cells
  come from later A/B runs of an experiment worker with the tiled rounds of ba84c15c and the
  tail-hash generation below SM 8.0. The measured generation kernels are instruction-identical
  to the production versions. The GTX 1080 Ti and V100 ZHash cells use later same-card A/B runs
  of the SM 6.1 and SM 7.0 partitioned schedules. The GTX 1080 Ti cell reports the first candidate
  run (52.78 Sol/s). The repeat reached 52.33 Sol/s, and the closing control stalled and reached
  its deadline. The V100 gained 9.5% throughput at 1530 MHz as median board power rose from
  225–226 W to 268–270 W, reducing solutions per joule by about 8%.
- lolMiner ran in the same session as MoM on the 4060 Ti, on the V100's own board in another
  session, and on another card of the model for the 1080 Ti, 2060 SUPER and 3060. The BZMiner cells
  of these cards (Autolykos2, PearlHash, XelisHashV3, Etchash, and NexaPoW where named) come from
  earlier rentals of another card of the model, some in time-limited benchmarks; its Autolykos2 runs
  mined a different table than MoM's benchmark height. The next bullet lists the exceptions.
- GTX 1080 Ti `cn/gpu`, `verthash`, `xelishashv3`, `octopus` and `etchash`, and RTX 2060 SUPER
  `verthash` and `xelishashv3`: the peers mined live pools. On the 1080 Ti they ran on the card that
  MoM's coverage ran on, and they ran its Octopus epoch 309 heat-soaked at 90 C. On the 2060 SUPER
  they ran on another card of the model, whose random reads are about 28% slower than on MoM's card
  (MoM's Etchash ran at 25.8 MH/s there and 35.5 MH/s on its own card). The lolMiner `fishhash` and
  `karlsenhashv2` runs used that slower card too, so the 2060 SUPER memory-bound percentages are
  approximate. A miner that MORE-GPUS.md does not name ran XelisHashV3 3-4% faster than BZMiner on
  both cards and Octopus 6% faster than lolMiner on the 1080 Ti. Miners it does not name also ran
  the 1080 Ti and 2060 SUPER ProgPoW benchmarks, so those cells keep the memory limit. On the
  1080 Ti they reached KawPoW 23.6 MH/s, 7% above MoM. On the 2060 SUPER they ran below MoM, but on
  the slower card.
- PearlHash peers on these cards: the RTX 2060 SUPER BZMiner rate is credited from independently
  verified shares at MoM's matrix shape; the GTX 1080 Ti and RTX 4060 Ti BZMiner rates are its
  benchmark displays at its own shape.
- V100 `octopus`: lolMiner's rate is its built-in epoch-440 benchmark (an 11.1 GB DAG); MoM's cell
  ran its epoch-190 benchmark job.
- RTX 4060 Ti `firopow`: MoM's coverage job ran at height 1, whose table is about 1.5 GiB, so its
  memory limit is the probe's rate at that size (17.66 MH/s), not at the 5.10 GiB benchmark-height
  table.

Reference versions: PearlHash uses BZMiner 100.52 on B580 and RTX 5060 Ti and 100.83 on RX 9060 XT,
both miners at rank 128 with their own tuned matrix dimensions, and the rates count the same
consensus matrix work. The RX 9060 XT `cn/gpu` reference is BZMiner 100.84. B580 `nexapow` is WildRig
0.52.3's offline benchmark: 7.24-7.32 MH/s on Linux in four runs (Intel compute runtime 26.31 and
26.05, automatic and raised intensity), at 2807 MHz and 186 W, and 9.31 MH/s on Windows in two runs
(driver 32.0.101.8860). No `c30` peer runs on the RTX 5060 Ti
or RX 9060 XT: lolMiner 1.95, 1.96a, 1.97 and 1.98a reject the RX 9060 XT for C30CTX on Linux
(1.98a also on Windows); 1.98a rejects the RTX 5060 Ti, and lolMiner's notes add Cortex for RX 9000
cards only, not RTX 5000.

### Hardware limits

A limit is the GPU's measured rate for the algorithm's own memory-access or compute pattern times
an exact per-hash cost from the algorithm definition and MoM's kernels. It is used only where it was
measured on the same card and setup as the MoM cell (same node, OS and power limit) and MoM does not
exceed it by more than the probe's run-to-run spread (1.5%). A limit that MoM exceeds is a wrong
model and is not used; neither is a spec-sheet peak.

**Memory limit, DAG and table algorithms.** Each hash reads a fixed number of random items from a
table far larger than the caches, so the card's random-item rate over a table of that size caps it:

| Algorithm                   | Random reads per hash            | Item                   | Table at MoM's benchmark height                |
| --------------------------- | -------------------------------- | ---------------------- | ---------------------------------------------- |
| `etchash`                   | 64                               | 128 B                  | 4.21 GiB (epoch 411)                           |
| `kawpow`                    | 64                               | 256 B                  | 5.59 GiB (epoch 587)                           |
| `firopow`                   | 64                               | 256 B                  | 5.10 GiB (epoch 461)                           |
| `evrprogpow`                | 64                               | 256 B                  | 4.17 GiB (epoch 150)                           |
| `meowpow`                   | 64                               | 256 B                  | 4.44 GiB (epoch 110, after the 4x size change) |
| `octopus`                   | 32                               | 256 B                  | 8.53 GiB (epoch 290)                           |
| `fishhash`, `karlsenhashv2` | 96 (32 rounds of 3)              | 128 B                  | 4.50 GiB                                       |
| `autolykos2`                | 32 rows (MoM fetches 33)         | 32 B                   | 6.45 GiB (height 1806198)                      |
| `verthash`                  | 4096, each dependent on the last | 32 B at 16-B alignment | 1.20 GiB                                       |

The sources are the algorithm definitions as implemented in `sycl/kawpow/program.inc`,
`sycl/fishhash/device.inc`, `sycl/autolykos2/` and `sycl/verthash/verthash.cpp`; table sizes follow
MoM's benchmark heights in `miner/jobs.js`. The rate comes from a random-read probe on that card at
the table's size, the best of its dependent and independent modes, interpolated between the probed
sizes:

- Rented NVIDIA cards: `calib` (sequential reads, dependent random 128-byte and 256-byte reads over
  0.25 GiB up to the free memory, and IMAD, FFMA and DP4A peaks, 4 s each with clocks and power),
  run on the card, by its UUID, of the MoM rows.
- Rented RDNA3 and RDNA4 cards: `memcal` (sequential reads and random 32-, 64-, 128- and 256-byte
  items over 2.15-9.16 GB tables), run on each node before MoM's cells there.
- Local cards and the W6800: page-read and access-shape probes at the rows' power caps (below).

Memory limits from these probes, in MH/s, for the GPUs that have them. MoM's DAG cells on these
cards sit at 14% (V100 Octopus) to 101% of them; FishHash and KarlsenHashV2 reach 100-101% on
several NVIDIA cards, where three independent lookups per round slightly outrun the probe's
dependent chains.

| GPU        | Probe                               | `etchash` | ProgPoW family | `octopus` | `fishhash`, `karlsenhashv2` |
| ---------- | ----------------------------------- | --------- | -------------- | --------- | --------------------------- |
| 7800 XT    | memcal on the MoM nodes             | 67.6      | 37.4           | 74.8      | 45.1                        |
| 7900 XT    | memcal on the MoM nodes             | 84.4      | 48.0           | 95.9      | 56.2                        |
| 9070 XT    | memcal on the MoM node              | 39.6      | 39.3-39.5      | 78.4      | 26.4                        |
| 2080 Ti    | calib, order 2557136                | 50.3      | 35.6           | 71.1      | 33.5                        |
| 1080 Ti    | calib, order 2558256 (260 W)        | 32.5      | 25.1-25.3      | 49.8      | 21.6                        |
| 1080 Ti    | calib, order 2557394 (250 W)        | 32.2      | 22.5           | 44.9      | 21.3                        |
| V100       | calib, order 2557644                | 93.2      | 54.1           | 107.2     | 62.1                        |
| 2060 SUPER | calib, order 2557967                | 35.9      | 25.7           | -         | 23.9                        |
| 3060       | calib, order 2557557                | 40.3      | 20.5           | 41.0      | 26.9                        |
| 4060 Ti    | calib, order 2558889                | 33.5      | 16.7-16.8      | -         | 22.3                        |

The cells that use a memory limit, and the probes behind the local and W6800 ones:

- `kawpow`, `evrprogpow`, `firopow`, `meowpow`, RTX 2080 Ti: 35.6 MH/s from 2.28 G random 256-byte
  reads/s; MoM reaches 78% on the first three, whose ProgPoW math is twice MeowPoW's, and 99% on
  `meowpow`. RX 7800 XT `meowpow`: 37.4 MH/s on its node (100%).
- `octopus`, RX 7800 XT, 7900 XT and 9070 XT: 74.8, 95.9 and 78.4 MH/s on the nodes of MoM's cells
  (75%, 68% and 88%); the matrix stages before the page walk take the rest.
- `octopus`, W6800: the walk's own page loads over a separate 9.16 GB table read up to 1.711 G
  pages/s (438 GB/s; 1.70-1.71 G with 2 to 16 dependent chains per team), so the limit is
  53.5 MH/s and MoM's 35.05 MH/s is 66%. The card's power limit is fixed at 213 W: the page loads
  alone draw 172 W of it, and MoM's Octopus already runs at the limit, where the packed-dot matrix
  stages before the walk take the rest of the energy.
- `octopus`, A770, Linux: every hash reads 32 random 256-byte DAG pages. Whole-page block loads on a
  separate 8.53 GiB table read 0.716-0.720 G pages/s on three nights, with device-memory compression
  on or off, so the limit is 22.4-22.5 MH/s. MoM's final kernel runs at 100.4% of that page rate;
  the matrix stages before it take the other 11% of the time.
- `octopus`, B580, Linux: the same 32 pages per hash. With device-memory compression off, as MoM
  sets it on Linux for this algorithm, whole-page block loads over an 8.53 GiB table read
  1.756-1.766 G pages/s with one to eight chains per EU thread (1.338 with compression on), so the
  limit is 55.2 MH/s. MoM's final kernel reads 1.728 G pages/s, within 2.2% of that rate; make_a
  and the GEMM take the other 21% of the time. The Windows cell keeps this Linux limit: there the
  probe's own table reads only 1.337-1.346 G pages/s at the driver default, but MoM's final kernel
  reads the DAG at the same 1.728 G pages/s as on Linux, so that probe is no ceiling for it.
- `verthash`, W6800: a probe issuing Verthash's own access shape (32-byte items at 16-byte offsets
  of a 1.2 GiB buffer, teams of four lanes) reads 3.109-3.128 G items/s whether it keeps 1 to 16
  items or 1 to 4 dependent chains in flight per team, so the limit is 759-764 KH/s; MoM's
  756.21 KH/s is 99% of it.
- `xelishashv3`, B580, Linux and Windows: a hash is 67,968 steps of the stage-3 walk, each with
  five dependent random 8-byte loads, one sequential load and two stores in its 531 KiB scratchpad.
  MoM's walk with the per-step operation replaced by one addition, every load and store kept and
  compression off, takes 2972 ms per 9,216 hashes, so the limit is 3.10 KH/s. The shipped walk
  takes 3029 ms (98% of that rate), and stages 1 and 4 take the other 3.5% of the time. The random
  loads alone at the card's 1.77 G reads/s would allow 5.2 KH/s; the stores and the step-to-step
  address dependence hold the walk below that. On Windows, at the driver default, the same skeleton
  takes 2872-2873 ms per 8,960 hashes (3.12 KH/s) and the shipped walk 2877-2878 ms.

**Memory limit, bucketed solvers.** `c30` trimming and the Equihash solvers read no table: a solve
generates records, appends them to buckets, and rewrites the survivors bucket by bucket. Their limit
is a traffic floor scaled by the fraction of it that the best implementation reaches on a card:
`floor x best achieved fraction`.

The floor counts the bytes a standard solver must move per solve and times each pass at the card's
measured rates. A probe (`trafcap`, random incompressible data at the solver's arena sizes and
bucket counts) measures the stream read and write rates and the append rate: records per second
when each record takes its slot with one device-scope counter reservation. The best append shape
counts, over 4096, 8192 or 16384 buckets, counter spacing, bucket-major arenas with odd bucket
strides, arenas interleaved in tiles of 64 to 256 slots (MoM's Battlemage and CUDA ZHash layout),
records padded by up to 8 bytes, and records copied from local memory by a whole sub-group in one
burst (MoM's BeamHash III row store).

- A pass takes the slower of its DRAM time (input at the read rate, output at the write rate; zero when
  both fit the last-level cache) and its append time. Compute (SipHash, BLAKE2b, degree counting,
  collision search) and launch overheads count as zero.
- `c30` (Cuckaroo30, 2^30 edges of 8 bytes) and `c29` (2^29): the seed appends every edge, then round
  r reads the survivors of round r-1 and appends its own. Survivor fractions come from a simulated
  random graph of 2^28 edges: 0.632, 0.296, 0.040 after 8 rounds, 0.0009 after 64. A round reads its
  input twice (degree count, then filter) while a bucket outgrows the 64 KiB of local memory a work
  group can count in and the buckets in flight, one per compute unit, outgrow the last-level cache.
  Two edges bound for one bucket may leave as one 16-byte record (MoM's NVIDIA seed).
- Equihash: 2^25 records per level, of MoM's bit-packed sizes. `zhash`: 20, 20, 16, 12 and 8 bytes.
  `equihash192_7`: 28, 24, 24, 20, 16, 16 and 12 bytes. The last pass reads the last level. `zhash`
  counts 2.0 solutions per solve (MoM measures 2.02).
- `beamhash3`: generation scatters 60-byte level-0 rows, the next levels hold 60, 64, 64 and 12 bytes
  (the live work bits plus the 25-bit index prefixes the next mix needs, bit-packed), and each round
  logs 8 bytes per parent pair. MoM's own rows are wider (64, 72, 72 and 16 bytes, with 32-bit index
  words), and miniZ on the RTX 5060 Ti reached 102% of a floor built from them, so the floor packs
  the indices. It counts 2.0 solutions per solve (MoM measures 2.07).

The fraction comes from the same model on a card where a peer runs, as the best measured rate (MoM
or peer) over the floor:

- Trimming: `c29` on the same card. MoM is ahead of BZMiner on all three, so the fraction is MoM's:
  0.60 on the B580, 0.66 on the RTX 5060 Ti, 0.62 on the RX 9060 XT. On the A770, where no peer has
  run `c29` yet, MoM's 5.29 g/s (release build, in the probe's session) gives 0.52. Its seed waits on
  SipHash and the slot reservations more than on traffic, and its 80 late rounds cost launches but
  almost no traffic.
- A770 `c29` itself: no peer runs it (BZMiner 100.45 rejected the A770, and 100.93 sees it but finds
  no working c29 implementation for it). MoM's own fraction there would make the limit MoM's rate by
  construction, so the cell borrows the best `c29` fraction of the other three cards, the RTX 5060
  Ti's 0.657: 10.19 g/s x 0.657 = 6.70 g/s, and MoM's 5.12 g/s is 76%.
- Equihash family: the RTX 5060 Ti and RX 9060 XT, where miniZ and lolMiner run. `zhash`: miniZ
  108.1 Sol/s on the RTX 5060 Ti is 0.75 of its floor, lolMiner 84.2 Sol/s on the RX 9060 XT 0.88.
  `equihash192_7`: miniZ 30.8 I/s is 0.81, MoM's 21.23 I/s on the RX 9060 XT 0.94. The two cards
  disagree, and the B580 and A770 limits use the higher fractions, 0.88 and 0.94. `beamhash3`: miniZ
  41.8 Sol/s on the RTX 5060 Ti is 0.94 of its floor, MoM's 23.31 Sol/s on the RX 9060 XT 0.73
  (lolMiner's 19.6 there 0.61), and the B580 limit uses 0.94.

| GPU, Linux | Read, write   | `c30` floor, limit | `c29` floor     | `zhash` floor, limit  | `equihash192_7` floor, limit |
| ---------- | ------------- | ------------------ | --------------- | --------------------- | ---------------------------- |
| B580       | 452, 361 GB/s | 5.19, 3.13 g/s     | 11.4 g/s (0.60) | 115.5, 101.6 Sol/s    | 34.5, 32.5 I/s               |
| 5060 Ti    | 426, 423 GB/s | 6.33, 4.16 g/s     | 13.9 g/s (0.66) | 143.3 Sol/s (0.75)    | 38.3 I/s (0.81)              |
| 9060 XT    | 318, 303 GB/s | 4.72, 2.95 g/s     | 12.1 g/s (0.62) | 95.8 Sol/s (0.88)     | 22.5 I/s (0.94)              |
| A770       | 418, 463 GB/s | 4.91, 2.55 g/s     | 10.2 g/s (0.52) | -                     | 28.7, 27.0 I/s               |

B580 `c30` on Linux: seed 57 ms of appends, round 1 53 ms of DRAM, 193 ms per graph in all against
MoM's 595 ms. B580 `zhash` passes take 2.8-3.9 ms each (17.3 ms per solve) and `equihash192_7`
passes 3.1-5.6 ms (29.0 ms); the B580 appends at most 166-172 GB/s of 16- and 20-byte records in
64-slot tiles, and 114-117 GB/s untiled. B580 `beamhash3`: floor 41.3 Sol/s, limit 38.8 Sol/s; its
passes take 1.6-11.4 ms (48.4 ms per solve), most of them DRAM time, and 64-byte rows copied by a
sub-group append at 4.95 G rows/s (317 GB/s) in 64-slot tiles, above MoM's level-0 scatter of 60-byte
rows (about 3.05 G rows/s).

**Compute limit.** `hoohash`, B580, Linux: MoM's host math over 200,000 hashes counts 2 BLAKE3 calls,
3715 linear terms and 125 nonlinear terms per hash (41 exp, 41 squared-sine and 43 reciprocal square
root; 17 of the first 82 take the multiword 4/pi reduction). A probe runs MoM's filter term code with
these counts per lane, each lane taking the nonlinear branch at its own random steps with that
frequency, as real nonces do. It sustains 4.00 MH/s at 2820 MHz and 142 W, so MoM's 3.97 MH/s is 99%.
With every lane in step the same operations run at 20.0 MH/s, but no implementation schedules nonces
that way, so that rate is not the limit.

**Tensor limit.** `pearlhash`, V100 SXM2 at 300 W: the register-direct Volta search with its operand
loads removed (each warp converts and loads its fragments once and multiplies them for the whole
rank) runs 38.1 TH/s at 246 W, so the shipped search, which must load and convert every fragment,
cannot pass it.

**Tensor limit.** `pearlhash`, A770, Linux: a hash is one int8 multiply-accumulate of the consensus
matrix product. The search's own XMX loop (eight 128-byte A loads, two 256-byte B loads and 16
`dpasw` per K step) with operands held in a cached 1 MiB window runs 100.0-101.0 T MAC/s at
1700 MHz and the 190 W cap. Operands that stream from memory cost more energy, so the shipped loop
cannot pass it; register-only `dpasw` reaches 123 T MAC/s at 2000 MHz below the cap, but no search
runs without operand loads.

### Pending references

Each `pending` cell, with the measurement that would give it a reference. Peers come first; a
limit is only for GPUs no peer runs on.

- RX 7800 XT, 7900 XT, 9070 XT `hoohash`: hoo_gpu_amd needs the ROCm 6 HIP runtime, which the WSL2
  nodes lack. Needs a native Linux node of the model, or the HooHash compute probe above.
- W6800 `equihash192_7`, `zhash`, `walahash`, `hoohash`: lolMiner's Equihash 192,7 and 144,5
  benchmarks, SRBMiner against the WalaHash stub pool, and hoo_gpu_amd, on the W6800.
- RTX 2080 Ti `c30`, `equihash192_7`, `autolykos2`, `cn/gpu`, `hoohash`, `xelishashv3`, `verthash`,
  `walahash`: the peers that ran on other NVIDIA cards (lolMiner for `c30` and Equihash 192,7,
  BZMiner for Autolykos2 and XelisHashV3, XMR-Stak for cn/gpu, hoo_gpu, TeamRedMiner or SRBMiner for
  Verthash, SRBMiner against the stub pool for WalaHash), in one session on the card. For
  `autolykos2` and `verthash` a `calib` random 32-byte read (Autolykos2) and Verthash access-shape
  (as on the W6800) test would give a memory limit if no peer runs; `calib` measures only 128- and
  256-byte reads, which the RTX 3060's Autolykos2 rate already exceeds.
- GTX 1080 Ti, V100 and RTX 3060 `c30`: no tested peer runs c30 on NVIDIA (lolMiner's c30 is
  AMD-only); a limit needs the `trafcap` probe of the bucketed-solver memory limit above on the card.
- All five rented NVIDIA cards (GTX 1080 Ti, V100, RTX 2060 SUPER, 3060, 4060 Ti) `equihash192_7`,
  `cn/gpu`, `hoohash`, `verthash` and `walahash`: miniZ against the ZCL pool (lolMiner's Equihash
  192,7 benchmark failed there for want of the NVIDIA OpenCL ICD, which the next sessions install),
  XMR-Stak against MoneroOcean, hoo_gpu against the HTN pool, TBMiner against the VTC pool and
  SRBMiner against the WALA pool, in one session per card. For `verthash`, `calib` now also runs
  Verthash's access shape (`verthash_read`), which gives a memory limit if no peer runs. The
  1080 Ti `cn/gpu` and `verthash` and 2060 SUPER `verthash` cells now have SRBMiner rates. On
  these two cards XMR-Stak (2060 SUPER `cn/gpu`), miniZ (2060 SUPER `equihash192_7`) and hoo_gpu
  (`hoohash`) gave rates, but MORE-GPUS.md names none of them. miniZ stalled on the 1080 Ti after
  30 s, so that card needs a rerun.
- V100 `zelhash` and `nexapow`: lolMiner fails on the V100 (kernel build error, memory allocation
  error). Needs another listed peer that runs them on Volta.
- RTX 3060 `c29`: lolMiner's C29 benchmark on the 3060.
- RTX 3060 `pearlhash`: BZMiner's displayed 54.85 TH/s exceeds the card's int8 tensor peak at its
  clock, so it counts different work; the `calib` int8 tensor probe (`tensor_s8`, operands held in
  registers) on the next visit gives a tensor limit.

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
node scripts/package-native-release.js /output/entrypoint.json /absolute/cmake 0.9.4
~~~

If notice review finishes after the build, package into a new external directory:

~~~sh
node scripts/package-native-release.js /output/entrypoint.json /absolute/cmake 0.9.4 \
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
