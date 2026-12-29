<div align="center">

# MoM

MoM (command `mom`, repository `mo-miner`) is an open-source cryptocurrency miner for CPU and GPU
algorithms. It supports pool algorithm switching through `gulf.moneroocean.stream` and a simple
command-line configuration.

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg" alt="License: GPL-3.0-or-later"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey.svg" alt="Platform: Linux and Windows">
  <img src="https://img.shields.io/badge/focus-CPU%20%26%20GPU%20mining-2da44e.svg" alt="Focus: CPU and GPU mining">
  <a href="https://github.com/MoneroOcean"><img src="https://img.shields.io/badge/MoneroOcean-ecosystem-6f42c1.svg" alt="MoneroOcean ecosystem"></a>
</p>

</div>

To start, see [Install and launch](#install-and-launch) and then [Mining](#mining).

## Supported algorithms

- CPU: the algorithms reported by `mom algos`, using the bundled XMRig engine.
- GPU: the algorithms in the table below when supported by the selected device.

NVIDIA compatibility targets Maxwell (GeForce GTX 750 Ti) and newer, subject to the memory
requirements below.

GPU cells use `A770` and `B580` for Intel Arc A770 and B580, `5060 Ti` for NVIDIA RTX 5060 Ti, and
`9060 XT` for AMD RX 9060 XT. `/ MO` marks algorithms served by MoneroOcean.

Percentages compare MoM with the fastest comparable miner measured on the same GPU model or
with an estimate from the card's measured memory, compute or tensor throughput. A `limit` label
requires a profile showing at least 90% of the estimate. Otherwise the label is `bound`.
`pending` means no reference yet. Reasons such as `compiler bound` explain the remaining gap
([details](DEVELOPMENT.md#rows-left-below-the-reference)). A dash means unmeasured or unavailable.
Two peer names separated by `/` are in Linux, Windows order. An OS suffix identifies a shared
reference. An algorithm suffix names a reference measured on that algorithm's identical kernel.
The Windows RTX 5060 Ti and RX 9060 XT PearlHash V3 cells also use Linux peers.
The B580 ZHash percentages compare both rates with the earlier layout's memory model.

| Algo / coin / pool      | GPU     | Linux               | Windows             | Reference / evidence           |
| ----------------------- | ------- | ------------------- | ------------------- | ------------------------------ |
| `c29` / TARI / MO       | B580    | 6.92 g/s (261%)     | 6.76 g/s (265%)     | BZMiner                        |
|                         | A770    | 6.05 g/s (100%)     | -                   | memory limit                   |
|                         | 5060 Ti | 9.92 g/s (129%)     | 9.07 g/s (146%)     | BZMiner                        |
|                         | 9060 XT | 7.89 g/s (112%)     | 7.39 g/s (112%)     | BZMiner                        |
| `c30` / CTXC            | B580    | 3.27 g/s (85%)      | 2.75 g/s (71%)      | memory bound (Linux)           |
|                         | A770    | 2.84 g/s (88%)      | -                   | memory bound                   |
|                         | 5060 Ti | 4.56 g/s (189%)     | 4.01 g/s (166%)     | lolMiner (Linux)               |
|                         | 9060 XT | 4.29 g/s            | 3.72 g/s            | pending                        |
| `kawpow` / RVN / MO     | B580    | 27.21 MH/s (143%)   | 27.07 MH/s (142%)   | SRBMiner                       |
|                         | A770    | 13.92 MH/s (101%)   | -                   | WildRig                        |
|                         | 5060 Ti | 26.04 MH/s (100%)   | 26.00 MH/s (100%)   | Rigel                          |
|                         | 9060 XT | 19.45 MH/s (99%)    | 19.37 MH/s (114%)   | SRBMiner                       |
| `evrprogpow` / EVR      | B580    | 27.12 MH/s (142%)   | 27.00 MH/s (141%)   | SRBMiner                       |
|                         | A770    | 21.67 MH/s (122%)   | -                   | WildRig                        |
|                         | 5060 Ti | 26.08 MH/s (100%)   | 26.04 MH/s (100%)   | SRBMiner (Linux)               |
|                         | 9060 XT | 19.49 MH/s (99%)    | 19.40 MH/s (110%)   | SRBMiner                       |
| `firopow` / FIRO        | B580    | 27.06 MH/s (145%)   | 27.02 MH/s (144%)   | SRBMiner                       |
|                         | A770    | 15.06 MH/s (103%)   | -                   | WildRig                        |
|                         | 5060 Ti | 26.03 MH/s (100%)   | 26.04 MH/s (100%)   | SRBMiner (Linux)               |
|                         | 9060 XT | 19.46 MH/s (99%)    | 19.32 MH/s (112%)   | SRBMiner                       |
| `meowpow` / MEWC        | B580    | 27.45 MH/s (146%)   | 27.42 MH/s (146%)   | SRBMiner                       |
|                         | A770    | 17.79 MH/s (99%)    | -                   | WildRig                        |
|                         | 5060 Ti | 26.08 MH/s (100%)   | 26.04 MH/s (100%)   | SRBMiner (Linux)               |
|                         | 9060 XT | 19.56 MH/s (100%)   | 19.48 MH/s (111%)   | SRBMiner                       |
| `progpowz` / ZANO       | B580    | 26.94 MH/s (126%)   | -                   | SRBMiner                       |
|                         | A770    | 25.35 MH/s (103%)   | -                   | WildRig                        |
|                         | 5060 Ti | 26.27 MH/s (99%)    | -                   | SRBMiner                       |
|                         | 9060 XT | 19.63 MH/s (99%)    | -                   | SRBMiner                       |
| `progpow` / EPIC        | B580    | 26.54 MH/s (123%)   | -                   | SRBMiner                       |
|                         | A770    | 25.31 MH/s (103%)   | -                   | WildRig (progpowz)             |
|                         | 5060 Ti | 26.28 MH/s (99%)    | -                   | SRBMiner                       |
|                         | 9060 XT | 19.64 MH/s (99%)    | -                   | SRBMiner                       |
| `fishhash` / IRON       | B580    | 18.48 MH/s (143%)   | 18.48 MH/s (144%)   | SRBMiner                       |
|                         | A770    | 15.90 MH/s (100%)   | -                   | SRBMiner                       |
|                         | 5060 Ti | 34.73 MH/s (100%)   | 34.56 MH/s (100%)   | miniZ                          |
|                         | 9060 XT | 13.07 MH/s (100%)   | 13.07 MH/s (113%)   | lolMiner                       |
| `karlsenhashv2` / KLS   | B580    | 18.28 MH/s (146%)   | 17.62 MH/s (142%)   | SRBMiner                       |
|                         | A770    | 15.71 MH/s (104%)   | -                   | SRBMiner                       |
|                         | 5060 Ti | 34.76 MH/s (98%)    | 33.86 MH/s (98%)    | miniZ; live batch              |
|                         | 9060 XT | 13.07 MH/s (99%)    | 12.99 MH/s (112%)   | SRBMiner                       |
| `beamhash3` / BEAM      | B580    | 31.77 Sol/s (84%)   | 28.30 Sol/s (75%)   | memory bound (Linux)           |
|                         | A770    | 31.61 Sol/s (137%)  | -                   | lolMiner                       |
|                         | 5060 Ti | 39.15 Sol/s (94%)   | 38.32 Sol/s (92%)   | miniZ; cost over benefit       |
|                         | 9060 XT | 23.31 Sol/s (119%)  | 23.17 Sol/s (117%)  | lolMiner                       |
| `zelhash` / CS          | B580    | 47.12 Sol/s (153%)  | 45.59 Sol/s (148%)  | lolMiner                       |
|                         | A770    | 44.40 Sol/s (118%)  | -                   | lolMiner                       |
|                         | 5060 Ti | 80.58 Sol/s (104%)  | 78.65 Sol/s (104%)  | lolMiner                       |
|                         | 9060 XT | 51.64 Sol/s (111%)  | 52.43 Sol/s (114%)  | lolMiner                       |
| `equihash192_7` / ZCL   | B580    | 23.32 I/s (98%)     | 21.04 I/s (88%)     | memory bound (Linux)           |
|                         | A770    | 20.05 I/s (95%)     | -                   | memory bound                   |
|                         | 5060 Ti | 31.60 I/s (102%)    | 30.60 I/s (99%)     | miniZ                          |
|                         | 9060 XT | 23.39 I/s (116%)    | 23.34 I/s (117%)    | lolMiner                       |
| `zhash` / BTG           | B580    | 88.14 Sol/s (108%)  | 86.94 Sol/s (107%)  | prior model (Linux)            |
|                         | A770    | 71.84 Sol/s (108%)  | -                   | lolMiner                       |
|                         | 5060 Ti | 112.57 Sol/s (105%) | 106.31 Sol/s (98%)  | miniZ                          |
|                         | 9060 XT | 91.00 Sol/s (110%)  | 87.29 Sol/s (106%)  | lolMiner                       |
| `autolykos2` / ERG / MO | B580    | 53.63 MH/s (132%)   | 53.51 MH/s (141%)   | BZMiner                        |
|                         | A770    | 26.93 MH/s (99%)    | -                   | SRBMiner                       |
|                         | 5060 Ti | 118.46 MH/s (99%)   | 118.55 MH/s (99%)   | BZMiner                        |
|                         | 9060 XT | 37.87 MH/s (101%)   | 37.87 MH/s (99%)    | lolMiner / BZMiner             |
| `cn/gpu` / RYO / MO     | B580    | 2.94 KH/s (107%)    | 2.92 KH/s (107%)    | SRBMiner                       |
|                         | A770    | 2.41 KH/s (106%)    | -                   | SRBMiner                       |
|                         | 5060 Ti | 4.08 KH/s (107%)    | 4.06 KH/s (104%)    | XMR-Stak                       |
|                         | 9060 XT | 3.40 KH/s (117%)    | 3.43 KH/s (116%)    | BZMiner                        |
| `pearlhash` / PRL       | B580    | 92.49 TH/s (109%)   | 92.24 TH/s (108%)   | BZMiner                        |
|                         | A770    | 96.80 TH/s (79%)    | 89.00 TH/s (72%)    | tensor bound (Linux)           |
|                         | 5060 Ti | 94.93 TH/s (95%)    | 94.95 TH/s (95%)    | OneZeroMiner; compiler bound   |
|                         | 9060 XT | 72.98 TH/s (98%)    | 72.45 TH/s (98%)    | SRBMiner                       |
| `pearlhash` FP8 / PRL   | B580    | -                   | -                   | no bit-exact FP8 route         |
|                         | A770    | -                   | -                   | no bit-exact FP8 route         |
|                         | 5060 Ti | 90.85 TH/s (100%)   | 89.88 TH/s (99%)    | Cyberminer (Linux)             |
|                         | 9060 XT | -                   | -                   | no bit-exact FP8 route         |
| `hoohash` / HTN         | B580    | 45.31 MH/s (99%)    | 10.48 MH/s (23%)    | compute bound (Linux)          |
|                         | A770    | 23.39 MH/s          | -                   | pending                        |
|                         | 5060 Ti | 43.22 MH/s (2491%)  | 28.03 MH/s (1615%)  | hoo_gpu (Linux)                |
|                         | 9060 XT | 31.28 MH/s (2102%)  | 12.29 MH/s (826%)   | hoo_gpu_amd (Linux)            |
| `octopus` / CFX         | B580    | 46.35 MH/s (936%)   | 44.62 MH/s (901%)   | BZMiner (Linux); live batch    |
|                         | A770    | 20.89 MH/s (93%)    | -                   | memory bound                   |
|                         | 5060 Ti | 50.87 MH/s (98%)    | 49.35 MH/s (96%)    | lolMiner; live batch           |
|                         | 9060 XT | 35.96 MH/s (95%)    | 35.25 MH/s (109%)   | lolMiner; memory bound         |
| `xelishashv3` / XEL     | B580    | 3.13 KH/s (146%)    | 3.00 KH/s (140%)    | SRBMiner (Linux)               |
|                         | A770    | 5.31 KH/s (102%)    | -                   | SRBMiner                       |
|                         | 5060 Ti | 6.72 KH/s (96%)     | 6.68 KH/s (96%)     | Rigel; memory bound            |
|                         | 9060 XT | 2.62 KH/s (99%)     | 2.61 KH/s (110%)    | SRBMiner / BZMiner             |
| `verthash` / VTC        | B580    | 434.05 KH/s (138%)  | 409.92 KH/s (129%)  | SRBMiner                       |
|                         | A770    | 1.07 MH/s (109%)    | -                   | SRBMiner                       |
|                         | 5060 Ti | 952.87 KH/s (102%)  | 916.31 KH/s (98%)   | TBMiner                        |
|                         | 9060 XT | 309.56 KH/s (106%)  | 305.81 KH/s (105%)  | TBMiner                        |
| `walahash` / WALA       | B580    | 630.42 MH/s (174%)  | 575.96 MH/s (142%)  | SRBMiner                       |
|                         | A770    | 760.49 MH/s (118%)  | -                   | SRBMiner                       |
|                         | 5060 Ti | 1.07 GH/s (103%)    | 979.35 MH/s (96%)   | SRBMiner                       |
|                         | 9060 XT | 769.41 MH/s (99%)   | 744.02 MH/s (95%)   | SRBMiner                       |
| `etchash` / ETC / MO    | B580    | 27.43 MH/s (129%)   | 27.55 MH/s (130%)   | lolMiner; live batch           |
|                         | A770    | 29.67 MH/s (111%)   | -                   | Nanominer                      |
|                         | 5060 Ti | 51.99 MH/s (100%)   | 51.73 MH/s (100%)   | Rigel                          |
|                         | 9060 XT | 19.60 MH/s (100%)   | 19.46 MH/s (100%)   | SRBMiner                       |
| `nexapow` / NEXA        | B580    | 32.11 MH/s (439%)   | 31.78 MH/s (341%)   | WildRig                        |
|                         | A770    | 34.28 MH/s (118%)   | -                   | WildRig                        |
|                         | 5060 Ti | 86.71 MH/s (99%)    | 85.68 MH/s (98%)    | lolMiner (Linux); IMAD bound   |
|                         | 9060 XT | 39.42 MH/s (122%)   | 39.18 MH/s (125%)   | WildRig                        |
| `qpow` / QTC            | B580    | 138.76 MH/s (124%)  | -                   | SRBMiner                       |
|                         | A770    | 161.23 MH/s         | -                   | pending                        |
|                         | 5060 Ti | 380.19 MH/s (86%)   | -                   | SRBMiner                       |
|                         | 9060 XT | 167.90 MH/s (93%)   | -                   | SRBMiner                       |

These measurements use one GPU at a time. Power limits were 150 W on the RTX 5060 Ti, 145 W on the
RX 9060 XT and 190 W on both Arc cards. Rates vary with drivers, clocks, power limits and workload.
The Arc B580 Windows HooHash result predates the Q22 filter.
[DEVELOPMENT.md](DEVELOPMENT.md#performance-measurements) describes the runs.

Live mining can fall short of these benchmark rates when a batch outlasts a job. Conflux, for example,
moves to a new height about once a second and drops any share found for an earlier one. On NVIDIA and
AMD, MoM therefore keeps each `octopus` batch to about 10-30 ms, at the long end on Windows, where each
batch costs more, and on Intel Arc to 4,194,304 nonces (0.09 s on the B580, 0.2 s on the A770). On
NVIDIA and AMD that costs up to 2.4% of the benchmark rate and on the B580 5.4%; the rows above include
it, except the B580 Windows rate (44.62 MH/s), measured at the earlier batch. On a recorded live job stream it raised the rate of valid shares from 29.8 to 34.0 MH/s on the RX
9060 XT, from 44.8 to 49.0 MH/s on the RTX 5060 Ti, from 27.6 to 47.2 MH/s on a Tesla V100 and from 16.0 to
43.9 MH/s on the Arc B580. Saved configs keep the old Octopus batch: in config.json set `algo_params.octopus.dev` to the
bare device list (for example `"gpu1"`), or delete the `octopus` entry, and restart.

KarlsenHashV2, WalaHash and HooHash pools send a new block template about once a second or faster, and XELIS
pools every few seconds. When earlier templates remain valid, MoM submits hits for up to three previous
templates under their original job IDs. If the pool rejects one of these late shares, MoM stops submitting late
shares on that connection.

By default, KarlsenHashV2 GPU batches contain up to 4,194,304 items. HooHash defaults to 4,194,304 items per GPU batch,
or 2,097,152 on Linux with Intel Arc A-series GPUs. Configs saved by v0.9.9 keep the shorter batches.
To use the new defaults, set `algo_params.karlsenhashv2.dev` or `algo_params.hoohash.dev` in `config.json` to the
bare device list (for example `"gpu1"`), or delete the corresponding entry, then restart. Intel Arc WalaHash
batches stay halved to about 25 ms. Update saved WalaHash configs through `algo_params.walahash.dev`.

Etchash jobs carry no height, so a new one drops the hits of the batch in flight too. MoM keeps Etchash batches
to 4,194,304 nonces (0.15 s on the Arc B580, which used to run 1.2 s batches). On a recorded MoneroOcean job
stream, a new job every 19.3 s, the B580 then keeps 27.06 instead of 26.41 MH/s of valid shares. Saved configs
migrate through `algo_params.etchash.dev`.

On Linux, the A770 cooperative 16-lane KarlsenHashV2 kernel uses 262,144-item batches when host
USM is available. It queues the next batch while the current one runs.

[MORE-GPUS.md](MORE-GPUS.md) covers the Radeon Pro W6800, RX 7800 XT, GTX 1080 Ti, Tesla V100,
RTX 2060 SUPER, RTX 3060 and RTX 4060 Ti, plus the RTX 2080 Ti for C30, MeowPoW and Octopus.

## GPU memory requirements

These are practical card-memory classes for the default settings. A card of the named size
qualifies although its driver reports up to 448 MiB less. Leave some headroom for the OS and
display; DAG- and table-based networks can grow over time.

- **1 GiB minimum:** `hoohash`, `cn/gpu`, `xelishashv3`, `qpow`
- **2 GiB minimum:** `verthash`
- **2 GiB minimum; 8 GiB recommended:** `pearlhash` V3
- **About 3.63 GiB in device buffers plus runtime overhead:** PearlHash V4 requires an FP8-enabled
  NVIDIA SM 12.0 worker.
- **2 GiB minimum; 8 GiB recommended:** `walahash`
- **3 GiB minimum (a far slower fallback); 10 GiB or more for full speed:** `autolykos2` (its table is 7.47 GiB
  from height 1,945,600 and grows 5 % every 51,200 blocks, about 72 days). A card that holds 85 % of the table or more
  mines on the rows it holds and evaluates only the nonces whose 33 rows are among them. 98.5 % of the rows, what an
  8 GiB card holds at height 1,945,600, gave 98 % of the full rate on an RX 9060 XT, an Arc B580 and an RTX 5060 Ti;
  94 %, after the next 5 % step, gave 81 % to 82.5 %.
- **3 GiB minimum (their DAGs are about 2 GiB and grow slowly):** `progpowz`, `progpow`
- **4 GiB minimum:** `zhash`
- **5 GiB minimum:** `etchash`
- **5 GiB minimum (an explicit device from 1 GiB runs a far slower fallback):** `nexapow`
- **6 GiB minimum:** `evrprogpow`, `fishhash`, `karlsenhashv2`
- **6.25 GiB minimum (its DAG is 5.9 GiB and grows), so an 8 GB card:** `kawpow`
- **7.1 GiB minimum (its DAG is fixed at 6.58 GiB since height 1,205,100), so an 8 GB card:** `firopow`
- **8 GiB minimum:** `c29`, `zelhash`, `equihash192_7`, `beamhash3`
- **9.25 GiB minimum (its DAG is 8.9 GiB and grows about 0.75 GiB a year), so a 10 GB card:** `octopus`
- **10.7 GiB minimum (its DAG is 10.2 GiB and grows about 2 GiB a year):** `meowpow`
- **11 GiB minimum, 16 GiB recommended:** `c30`

`hoohash` needs double precision (FP64), which Intel Arc A770 and Intel UHD 750 lack. On Linux the
A770 runs it through the Intel driver's FP64 emulation, which MoM turns on for `hoohash` alone.
UHD 750 also cannot run `c29`, `zelhash`, `equihash192_7` or `zhash`: their solvers need 1,024 threads per GPU
group, and it has 512.

On Windows, GPU buffers also count against the commit limit (RAM plus page file). Near that limit
the rate collapses without an error (`c29` on Radeon warns about it); enlarge the page file or free
memory.

# Install and launch

Download the archive for your system from
[Releases](https://github.com/MoneroOcean/mo-miner/releases) and extract it. It holds one
executable, `mom` on Linux or `mom.exe` on Windows, and `THIRD-PARTY-NOTICES.txt`. Apart from the
GPU display driver, nothing else needs to be installed.

The Linux executable runs on x86-64 Ubuntu 20.04, Debian 11, RHEL 9 and newer. The Windows
executable runs on 64-bit Windows 10 and 11. The first start of some GPU algorithms is slow while
their GPU code compiles.

## Linux

Install the current display driver for your GPU. Then, in the extracted directory, list the
detected devices and the algorithms they support:

```sh
./mom algos
```

On NVIDIA in Docker, pass `--gpus all` and install the NVIDIA Container Toolkit on the host. For
Intel Arc, [Intel recommends](https://www.intel.com/content/www/us/en/support/articles/000090831/graphics.html)
enabling **Above 4G Decoding** and **Resizable BAR** in UEFI.

## Windows

Install the current display driver for each GPU. Then, in the extracted directory, run this from
PowerShell or Command Prompt:

```powershell
.\mom.exe algos
```

# GPU selection

MoM picks the GPU runtime itself when all GPUs come from one vendor, except that an Intel
integrated GPU alone is not picked (set `intel_igpu`). When the GPUs come from different vendors,
including an integrated GPU from another vendor than the graphics card, set `MOM_GPU_BACKEND`:

```
MOM_GPU_BACKEND=intel ./mom algos                 # Linux
set "MOM_GPU_BACKEND=intel" && .\mom.exe algos    # Windows Command Prompt
$env:MOM_GPU_BACKEND = "intel"; .\mom.exe algos   # Windows PowerShell
```

Valid values are `intel` (Intel discrete GPUs), `intel_igpu` (Intel integrated GPUs), `nvidia`,
`amd`, and `opencl` (other OpenCL GPUs). One MoM process uses one of them; run one process per
vendor to mine on all of them at once.

`algos` lists the GPUs as `gpu1`, `gpu2` and so on; `--job.dev` picks the ones to mine on (see
[Mining](#mining)). [GPU-CONFIG.md](GPU-CONFIG.md#gpu-selection-details) covers device numbering
and `MOM_GPU_INDEX`.

# Mining

To mine on MoneroOcean with `gpu1`, replace `YOUR_XMR_WALLET_ADDRESS` with your own Monero
address. On a system with GPUs from different vendors, also set `MOM_GPU_BACKEND` as shown in
[GPU selection](#gpu-selection).

> **Already using a saved config?** Check the pool selected by `pool_ids.primary`. Set its
> `url` to `gulf.moneroocean.stream` for personal mining and its `login` to your own XMR address.
> `mom.moneroocean.stream` is the [donation proxy](#donation). It credits shares to the
> donation wallet even if you supply your own address. Leave the donation entry unchanged.

```
./mom mine \
  gulf.moneroocean.stream:20001tls \
  YOUR_XMR_WALLET_ADDRESS \
  --job.dev gpu1 --save_config config.json
```

On its first run, MoM benchmarks the MoneroOcean algorithms it supports, plus `rx/2` and
`pearlhash`, then starts mining. `--bench_algo_params 2` benchmarks every locally supported
algorithm instead. `--job.dev` limits mining, benchmarks and donation to the listed devices, as
reported by `mom algos`: `cpu`, `gpu1`, or several such as `gpu1,gpu2`. No per-algorithm
configuration is needed.

The saved config keeps the selected devices and the benchmark results, so the next start skips the
benchmarks. Environment variables such as `MOM_GPU_BACKEND` are not saved; set them again.

```
./mom mine ./config.json
```

Run `./mom --help` for every option (`--job.*`, `--pool_time.*`, `--add.pool`, `--new.algo_param.<name>`,
`--log_level`). MoM moves to the next pool when a request goes unanswered for 60 seconds or the
pool sends nothing for 20 minutes.

## Donation

By default MoM donates by mining 60 seconds every 100 minutes through `mom.moneroocean.stream`. It
reuses the current algorithm when possible, including a fixed `pearlhash`, otherwise a benchmarked
MoneroOcean algorithm on the same devices; with neither, it skips the donation. Set
`pool_ids.donate` to `null` in the config to disable it. A config that sets `pools` without
`pool_ids.donate` keeps the donation pool after your pools. MoM always points the
`pool_ids.donate` slot at this endpoint, so donation work never goes to one of your own pools.

## TLS

A `tls` endpoint encrypts the connection but accepts self-signed certificates, so it does not
authenticate the pool. To authenticate the primary pool, add `--tls-fingerprint SHA256` with its
certificate fingerprint (64 hex digits, colons optional) obtained through a trusted channel; a
wrong pin blocks login. Saved and backup pools use the `tls_fingerprint` field; `tls_verify: true`
additionally requires normal CA and hostname verification.

## Mining on other pools

Use this template for other pools, choosing the algorithm with `--job.algo`. Options follow the
two positional arguments.

```
./mom mine <endpoint> <address.worker> --job.algo <algo> --bench_algo_params 0
```

`--job.algo` also accepts these aliases: `cuckaroo`, `cuckaroo29` and `c29xtm` for `c29`;
`cuckaroo30` and `c30ctx` for `c30`; `kawpow1` and `kawpow4` for `kawpow`; `progpow_zano` for
`progpowz`; `progpow_epic` for `progpow` (Epic Cash); `xel/2`, `xel/3` and `xel/v3` for
`xelishashv3`. For Pearl pools using `mining.subscribe` that send final jackpot targets, set
`pearlhash_target_format` to `"jackpot"` in the pool configuration (default `"base"`).

| Coin | Algo          | Endpoint                           | Address                                                                                               | Owner / purpose                                                |
| ---- | ------------- | ---------------------------------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| RVN  | kawpow        | stratum.ravenminer.com:13838tls    | `RSJZNSvzt3PJdGVKahSczRrhinc24KA6wU`                                                                  | hans-schmidt, Ravencoin/Evrmore maintainer                     |
| FIRO | firopow       | firo.cedric-crispin.com:4064       | `a4vQ7zr5CEBDEdNQBFVvHcM1BRVYKEnuEv`                                                                  | Firo Core Team funding proposal                                |
| EVR  | evrprogpow    | eu.evrpool.org:1111                | `EaBGnWtDiAseYZiyvNT1u3WTjAeYtAR7MV`                                                                  | hans-schmidt, Evrmore maintainer                               |
| MEWC | meowpow       | stratum-eu.rplant.xyz:17120tls     | `MPyNGZSSZ4rbjkVJRLn3v64pMcktpEYJnU`                                                                  | MeowCoin project donation                                      |
| ZANO | progpowz      | eu.zano.k1pool.com:8866tls         | `aZxat4HAWriVQ3enkGcVsrZRdMseAJswG3CSEwTqZS246VsFQ53w26eZstYsu1jWE74Atz9ajLxFnBsVTafncWNH5SMv4zHFaTS` | Zano (`@dev`, https://docs.zano.org/docs/learn/emission)       |
| EPIC | progpow       | eu.epic.iniaku.my.id:3334tls       | `esYd2vznULSZPn8yQG1SpViF1xEdSs4Fa4n91tkhdSxZCNVdkBt4@epicbox.epiccash.com`                           | Epic pool software development (donation)                      |
| PRL  | pearlhash     | pearl.herominers.com:1200tls       | `prl1pfu7yr6u6mfkku3mh2deyuwegcnpaunjz4vlsvaj2shg2qjkaux2q76uyud`                                     | Pearl-Miner development (PrimeAI Foundation)                   |
| IRON | fishhash      | de.ironfish.herominers.com:1145tls | `0a88574634e8eba1bc90e6b4e6c381b65de2660d72e1dfe0c5ed6c2aba3826d6`                                    | Nanopool test address; fallback                                |
| KLS  | karlsenhashv2 | pool.tr.woolypooly.com:3132        | `karlsen:qzrq7v5jhsc5znvtfdg6vxg7dz5x8dqe4wrh90jkdnwehp6vr8uj7csdss2l7`                               | Karlsen Dev Fund                                               |
| HTN  | hoohash       | zenithpool.net:42494               | `hoosat:qp4ad2eh72xc8dtjjyz4llxzq9utn6k26uyl644xxw70wskdfl85zsqj9k4vz`                                | Hoosat development                                             |
| CFX  | octopus       | cfx-eu.kryptex.network:7027        | `cfx:aatnhz2z908skxhxa0shn15tg64c2ejbeajs3s48dh`                                                      | Public test recipient; ownership unverified                    |
| NEXA | nexapow       | nexa.kryptex.network:7026          | `nexa:nqtsq5g5utr3g40hpkul9gf07j707epzqaeana3tl3p68dmw`                                               | Nexa community funding                                         |
| QTC  | qpow          | de.quantus.herominers.com:1155tls  | `qzoqy3pcLsBcPpGFqj9BTv3UyvRB9o8ScnKqcQfSbQTR6odnu`                                                   | Quantus Android node development (donation)                    |
| CTXC | c30           | pool.tr.woolypooly.com:40000tls    | `0x90dd8bf208c9c29f8033935ee82742ad5424c679`                                                          | Cortex Labs/Foundation holdings                                |
| ZCL  | equihash192_7 | equihash192.eu.mine.zpool.ca:2192  | `t1f1xRt73TWgVWJQEFAW6DLwKtwmQvFahrN`                                                                 | hellcatz, LuckPool development and maintenance                 |
| WALA | walahash      | mine.xdag1usa.com:3094             | `waglayla:qqnz8s8xcrvjykdq326umlaz0xnp49wf3gxnun5rcp2xjzfux9p6sg2acf7jd`                              | WagLayla Dev/Ops Fund                                          |
| XEL  | xelishashv3   | de.xelis.herominers.com:1225       | `xel:vs3mfyywt0fjys0rgslue7mm4wr23xdgejsjk0ld7f2kxng4d4nqqnkdufz`                                     | Xelis development (daemon developer fee)                       |
| CS   | zelhash       | nl.rabbitminer.cc:1103             | `t1Lz6NHYByyDVWhRFn32hwd42nUtDdBpLc1`                                                                 | Cloud Service Dev Fund (source-defined; controller unverified) |
| BTG  | zhash         | btg.2miners.com:14040tls           | `GQb77ZuMCyJGZFyxpzqNfm7GB1rQreP4n6`                                                                  | Miningcore development                                         |
| BEAM | beamhash3     | beam.2miners.com:5252tls           | `e17cc06481d9ae88e1e0181efee407fa8c36a861b9df723845eddc8fb1ba552048`                                  | Beam Light Wallet development (@vsnation)                      |
| VTC  | verthash      | vertcoin.cedric-crispin.com:3334   | `VertionJAZJ7ZMauEdXaagRb4XP7cw6FXV`                                                                  | Electrum-VTC development                                       |

These are public example recipients; verified ownership or purpose is shown where known. Use your
own wallet address to receive payouts. Pool minimum payouts still apply.
For CFX on Kryptex, append `.worker` to the address when passing it to `mom mine`.
For EPIC, keep the `@` EpicBox domain before `.worker`: the pool cannot pay a bare `es...` key.
For QTC on HeroMiners, `.worker=1000000000` fixes the share difficulty (the pool starts at 10 G).

On first use, `verthash` creates and verifies the 1.20-GiB `verthash.dat` file in the current
directory, which usually takes a few minutes. Run it from a trusted writable directory and keep the
file for later runs; `MOM_VERTHASH_DATA` sets another path.

## Benchmarks

You can benchmark an algorithm directly. The `*[...]` suffix sets tuning values; see
[GPU tuning](GPU-CONFIG.md#gpu-tuning).

```
./mom bench cn/gpu --job.dev "gpu1*[intensity=1280]"
./mom bench etchash --job.dev "gpu1*[intensity=256]"
./mom bench autolykos2 --job.dev "gpu1*[intensity=1]"
./mom bench pearlhash --job.dev "gpu1*[m=131072]"
```

## CPU performance setup

RandomX (CPU) runs fastest with MSR tuning and huge pages. Run MoM as root or configure the required
permissions and [huge pages](https://xmrig.com/docs/miner/hugepages). On Linux, load the MSR
interface with `sudo modprobe msr allow_writes=on` when needed; MoM uses it but does not load kernel
modules itself.

# More documentation

- [MORE-GPUS.md](MORE-GPUS.md): performance on more GPUs.
- [GPU-CONFIG.md](GPU-CONFIG.md): GPU numbering, per-algorithm backends, tuning values and
  environment variables.
- [DEVELOPMENT.md](DEVELOPMENT.md): building from source, Engineering Mode and how the rates above
  are measured.
- `./mom --help`: every command-line option.

# License

MoM is licensed under [GPL-3.0-or-later](LICENSE).

The C29 solver is based on [Grin GPU Miner](https://github.com/swap-dev/SwapReferenceMiner).
Verthash data generation and GPU search follow the GPLv2+ reference
[VerthashMiner](https://github.com/CryptoGraphics/VerthashMiner). XelisHashV3 follows the
MIT-licensed XELIS and TNN implementations.
