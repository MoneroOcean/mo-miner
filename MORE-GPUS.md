# More GPUs

Each row compares MoM with the fastest comparable peer on the same GPU model or with a hardware
estimate. A `limit` label requires a profile showing at least 90% of the estimate. A `memory bound`,
`compute bound` or `tensor bound` leaves room for improvement or lacks that profile. A dash means
the workload was unavailable on the card. A reason such as `cost over benefit` records why tuning
stopped. The RTX 4060 Ti HooHash row has no measured peer and therefore no percentage.
See [measurements](DEVELOPMENT.md#performance-measurements) and
[remaining gaps](DEVELOPMENT.md#rows-left-below-the-reference) for details.

| Algo / coin / pool      | GPU        | MoM                 | Reference / evidence              |
| ----------------------- | ---------- | ------------------- | --------------------------------- |
| `c29` / TARI / MO       | W6800      | 8.28 g/s (104%)     | lolMiner                          |
|                         | 7800 XT    | 9.87 g/s (102%)     | lolMiner                          |
|                         | 1080 Ti    | 5.29 g/s (100%)     | lolMiner                          |
|                         | V100       | 9.06 g/s (105%)     | lolMiner                          |
|                         | 2060 SUPER | 5.01 g/s (116%)     | lolMiner                          |
|                         | 3060       | 5.29 g/s (137%)     | lolMiner                          |
|                         | 4060 Ti    | 6.63 g/s (123%)     | lolMiner                          |
| `c30` / CTXC            | W6800      | 3.33 g/s (100%)     | lolMiner                          |
|                         | 7800 XT    | 4.03 g/s (99%)      | lolMiner; atomic bound            |
|                         | 1080 Ti    | 2.44 g/s (107%)     | lolMiner                          |
|                         | V100       | 3.67 g/s (96%)      | lolMiner; cost over benefit       |
|                         | 2060 SUPER | -                   | Needs 11 GB                       |
|                         | 2080 Ti    | 3.47 g/s (115%)     | lolMiner                          |
|                         | 3060       | 2.31 g/s (137%)     | lolMiner                          |
|                         | 4060 Ti    | -                   | Needs 11 GB                       |
| `kawpow` / RVN / MO     | W6800      | 26.85 MH/s (101%)   | WildRig                           |
|                         | 7800 XT    | 36.34 MH/s (98%)    | SRBMiner; cost over benefit       |
|                         | 1080 Ti    | 22.16 MH/s (99%)    | Kobold                            |
|                         | V100       | 48.73 MH/s (92%)    | Kobold; cost over benefit         |
|                         | 2060 SUPER | 17.16 MH/s (98%)    | Kobold; cost over benefit         |
|                         | 3060       | 19.77 MH/s (96%)    | SRBMiner                          |
|                         | 4060 Ti    | 16.72 MH/s (99%)    | SRBMiner                          |
| `evrprogpow` / EVR      | W6800      | 27.02 MH/s (101%)   | WildRig                           |
|                         | 7800 XT    | 36.50 MH/s (98%)    | SRBMiner; cost over benefit       |
|                         | 1080 Ti    | 22.16 MH/s (99%)    | SRBMiner                          |
|                         | V100       | 49.36 MH/s (95%)    | SRBMiner                          |
|                         | 2060 SUPER | 17.19 MH/s (104%)   | SRBMiner                          |
|                         | 3060       | 19.78 MH/s (96%)    | SRBMiner                          |
|                         | 4060 Ti    | 16.73 MH/s (99%)    | SRBMiner                          |
| `firopow` / FIRO        | W6800      | 26.88 MH/s (100%)   | WildRig                           |
|                         | 7800 XT    | 36.26 MH/s (112%)   | SRBMiner                          |
|                         | 1080 Ti    | 22.08 MH/s (98%)    | SRBMiner; cost over benefit       |
|                         | V100       | 49.38 MH/s (95%)    | SRBMiner                          |
|                         | 2060 SUPER | 18.12 MH/s (106%)   | SRBMiner                          |
|                         | 3060       | 19.78 MH/s (96%)    | SRBMiner                          |
|                         | 4060 Ti    | 16.73 MH/s (99%)    | SRBMiner                          |
| `meowpow` / MEWC        | W6800      | 27.16 MH/s (100%)   | WildRig                           |
|                         | 7800 XT    | 37.19 MH/s (100%)   | memory limit                      |
|                         | 1080 Ti    | 24.04 MH/s (99%)    | SRBMiner                          |
|                         | V100       | 52.68 MH/s (98%)    | SRBMiner; cost over benefit       |
|                         | 2060 SUPER | -                   | DAG over 8 GB                     |
|                         | 2080 Ti    | 35.32 MH/s (99%)    | memory limit                      |
|                         | 3060       | 20.59 MH/s (99%)    | SRBMiner                          |
|                         | 4060 Ti    | -                   | DAG over 8 GB                     |
| `fishhash` / IRON       | W6800      | 33.45 MH/s (100%)   | lolMiner                          |
|                         | 7800 XT    | 38.39 MH/s (106%)   | lolMiner                          |
|                         | 1080 Ti    | 22.43 MH/s (104%)   | lolMiner                          |
|                         | V100       | 61.62 MH/s (98%)    | lolMiner; cost over benefit       |
|                         | 2060 SUPER | 24.11 MH/s (98%)    | lolMiner                          |
|                         | 3060       | 27.62 MH/s (100%)   | lolMiner                          |
|                         | 4060 Ti    | 22.37 MH/s (100%)   | lolMiner                          |
| `karlsenhashv2` / KLS   | W6800      | 33.45 MH/s (100%)   | lolMiner                          |
|                         | 7800 XT    | 36.29 MH/s (102%)   | lolMiner                          |
|                         | 1080 Ti    | 22.54 MH/s (104%)   | lolMiner                          |
|                         | V100       | 61.92 MH/s (99%)    | lolMiner                          |
|                         | 2060 SUPER | 24.21 MH/s (98%)    | lolMiner                          |
|                         | 3060       | 27.51 MH/s (100%)   | lolMiner                          |
|                         | 4060 Ti    | 22.39 MH/s (100%)   | lolMiner                          |
| `beamhash3` / BEAM      | W6800      | 31.46 Sol/s (99%)   | lolMiner                          |
|                         | 7800 XT    | 32.12 Sol/s (106%)  | lolMiner                          |
|                         | 1080 Ti    | 20.04 Sol/s (74%)   | miniZ; cost over benefit          |
|                         | V100       | 41.64 Sol/s (85%)   | lolMiner; cost over benefit       |
|                         | 2060 SUPER | 19.31 Sol/s (83%)   | miniZ; cost over benefit          |
|                         | 3060       | 22.04 Sol/s (86%)   | lolMiner; cost over benefit       |
|                         | 4060 Ti    | 27.76 Sol/s (113%)  | lolMiner                          |
| `zelhash` / CS          | W6800      | 55.99 Sol/s (100%)  | lolMiner                          |
|                         | 7800 XT    | 72.09 Sol/s (113%)  | lolMiner                          |
|                         | 1080 Ti    | 40.02 Sol/s (70%)   | miniZ; cost over benefit          |
|                         | V100       | 59.67 Sol/s (106%)  | miniZ                             |
|                         | 2060 SUPER | 44.62 Sol/s (87%)   | miniZ; cost over benefit          |
|                         | 3060       | 41.89 Sol/s (89%)   | lolMiner; cost over benefit       |
|                         | 4060 Ti    | 61.22 Sol/s (109%)  | lolMiner                          |
| `equihash192_7` / ZCL   | W6800      | 27.28 I/s (100%)    | lolMiner                          |
|                         | 7800 XT    | 35.66 I/s (103%)    | lolMiner                          |
|                         | 1080 Ti    | 17.87 I/s (66%)     | miniZ; cost over benefit          |
|                         | V100       | 26.48 I/s (94%)     | miniZ; cost over benefit          |
|                         | 2060 SUPER | 12.95 I/s (57%)     | miniZ; cost over benefit          |
|                         | 3060       | 14.30 I/s (73%)     | miniZ; cost over benefit          |
|                         | 4060 Ti    | 22.92 I/s (87%)     | miniZ; cost over benefit          |
| `zhash` / BTG           | W6800      | 86.27 Sol/s (101%)  | lolMiner                          |
|                         | 7800 XT    | 109.37 Sol/s (96%)  | lolMiner; cost over benefit       |
|                         | 1080 Ti    | 64.47 Sol/s (71%)   | miniZ; cost over benefit          |
|                         | V100       | 100.92 Sol/s (118%) | lolMiner                          |
|                         | 2060 SUPER | 49.91 Sol/s (117%)  | lolMiner                          |
|                         | 3060       | 47.81 Sol/s (69%)   | miniZ                             |
|                         | 4060 Ti    | 59.99 Sol/s (73%)   | miniZ                             |
| `autolykos2` / ERG / MO | W6800      | 92.34 MH/s (106%)   | BZMiner                           |
|                         | 7800 XT    | 132.55 MH/s (100%)  | BZMiner                           |
|                         | 1080 Ti    | 63.67 MH/s (107%)   | BZMiner                           |
|                         | V100       | 180.92 MH/s (158%)  | lolMiner                          |
|                         | 2060 SUPER | 73.00 MH/s (114%)   | BZMiner                           |
|                         | 3060       | 103.70 MH/s (99%)   | Rigel                             |
|                         | 4060 Ti    | 77.38 MH/s (107%)   | Rigel                             |
| `cn/gpu` / RYO / MO     | W6800      | 3.38 KH/s (101%)    | BZMiner                           |
|                         | 7800 XT    | 4.05 KH/s (103%)    | BZMiner                           |
|                         | 1080 Ti    | 2.21 KH/s (103%)    | SRBMiner                          |
|                         | V100       | 4.41 KH/s (102%)    | XMR-Stak                          |
|                         | 2060 SUPER | 1.72 KH/s (107%)    | XMR-Stak                          |
|                         | 3060       | 2.1475 KH/s (99%)   | SRBMiner                          |
|                         | 4060 Ti    | 3.66 KH/s (102%)    | SRBMiner                          |
| `pearlhash` / PRL       | W6800      | 26.56 TH/s (125%)   | BZMiner                           |
|                         | 7800 XT    | 32.64 TH/s (97%)    | BZMiner; cost over benefit        |
|                         | 1080 Ti    | 17.47 TH/s (85%)    | OneZeroMiner; cost over benefit   |
|                         | V100       | 48.33 TH/s (90%)    | Kobold; cost over benefit         |
|                         | 2060 SUPER | 51.385 TH/s (94%)   | SRBMiner; cost over benefit       |
|                         | 3060       | 43.78 TH/s (84%)    | BZMiner; cost over benefit        |
|                         | 4060 Ti    | 74.13 TH/s (84%)    | SRBMiner; cost over benefit       |
| `pearlhash` FP8 / PRL   | W6800      | -                   | no bit-exact FP8 route            |
|                         | 7800 XT    | -                   | no bit-exact FP8 route            |
|                         | 1080 Ti    | -                   | no bit-exact FP8 route            |
|                         | V100       | -                   | no bit-exact FP8 route            |
|                         | 2060 SUPER | -                   | no bit-exact FP8 route            |
|                         | 3060       | -                   | no bit-exact FP8 route            |
|                         | 4060 Ti    | -                   | no bit-exact FP8 route            |
| `hoohash` / HTN         | W6800      | 21.90 MH/s (23%)    | compute bound; cost over benefit  |
|                         | 7800 XT    | 23.68 MH/s (1081%)  | hoo_gpu                           |
|                         | 1080 Ti    | 5.19 MH/s (140%)    | hoo_gpu                           |
|                         | V100       | 29.48 MH/s (129%)   | hoo_gpu                           |
|                         | 2060 SUPER | 12.99 MH/s (197%)   | hoo_gpu                           |
|                         | 3060       | 18.79 MH/s (190%)   | hoo_gpu                           |
|                         | 4060 Ti    | 31.28 MH/s          | cost over benefit                 |
| `octopus` / CFX         | W6800      | 42.40 MH/s (80%)    | lolMiner; cost over benefit       |
|                         | 7800 XT    | 64.99 MH/s (100%)   | lolMiner                          |
|                         | 1080 Ti    | 22.51 MH/s (74%)    | Rigel; cost over benefit          |
|                         | V100       | 67.26 MH/s (66%)    | Rigel; cost over benefit          |
|                         | 2060 SUPER | -                   | DAG over 8 GB                     |
|                         | 2080 Ti    | 40.53 MH/s (57%)    | Rigel                             |
|                         | 3060       | 31.05 MH/s (75%)    | Rigel; cost over benefit          |
|                         | 4060 Ti    | -                   | DAG over 8 GB                     |
| `xelishashv3` / XEL     | W6800      | 5.35 KH/s (101%)    | BZMiner                           |
|                         | 7800 XT    | 5.66 KH/s (101%)    | BZMiner                           |
|                         | 1080 Ti    | 3.74 KH/s (91%)     | Rigel; cost over benefit          |
|                         | V100       | 8.99 KH/s (95%)     | BZMiner; cost over benefit        |
|                         | 2060 SUPER | 4.28 KH/s (88%)     | Rigel; cost over benefit          |
|                         | 3060       | 6.22 KH/s (94%)     | Rigel; cost over benefit          |
|                         | 4060 Ti    | 4.53 KH/s (97%)     | Rigel; cost over benefit          |
| `verthash` / VTC        | W6800      | 820.91 KH/s (100%)  | TeamRedMiner                      |
|                         | 7800 XT    | 977.80 KH/s (100%)  | TeamRedMiner                      |
|                         | 1080 Ti    | 478.73 KH/s (96%)   | SRBMiner; cost over benefit       |
|                         | V100       | 1.43 MH/s (100%)    | SRBMiner                          |
|                         | 2060 SUPER | 580.54 KH/s (100%)  | SRBMiner                          |
|                         | 3060       | 817.42 KH/s (103%)  | SRBMiner                          |
|                         | 4060 Ti    | 579.06 KH/s (106%)  | SRBMiner                          |
| `walahash` / WALA       | W6800      | 1.14 GH/s (103%)    | SRBMiner                          |
|                         | 7800 XT    | 1.02 GH/s (105%)    | SRBMiner                          |
|                         | 1080 Ti    | 750.48 MH/s (100%)  | SRBMiner                          |
|                         | V100       | 1.16 GH/s (106%)    | SRBMiner                          |
|                         | 2060 SUPER | 576.68 MH/s (101%)  | SRBMiner                          |
|                         | 3060       | 515.84 MH/s (100%)  | SRBMiner                          |
|                         | 4060 Ti    | 1.03 GH/s (103%)    | SRBMiner                          |
| `etchash` / ETC / MO    | W6800      | 50.20 MH/s (98%)    | lolMiner; cost over benefit       |
|                         | 7800 XT    | 62.74 MH/s (98%)    | lolMiner; cost over benefit       |
|                         | 1080 Ti    | 32.25 MH/s (103%)   | BZMiner                           |
|                         | V100       | 92.88 MH/s (99%)    | lolMiner                          |
|                         | 2060 SUPER | 36.04 MH/s (98%)    | BZMiner; memory bound             |
|                         | 3060       | 41.08 MH/s (99%)    | BZMiner                           |
|                         | 4060 Ti    | 33.55 MH/s (100%)   | lolMiner                          |
| `nexapow` / NEXA        | W6800      | 60.93 MH/s (89%)    | lolMiner; cost over benefit       |
|                         | 7800 XT    | 68.50 MH/s (96%)    | lolMiner; cost over benefit       |
|                         | 1080 Ti    | 16.93 MH/s (96%)    | lolMiner; cost over benefit       |
|                         | V100       | 91.13 MH/s (199%)   | BZMiner                           |
|                         | 2060 SUPER | 41.39 MH/s (93%)    | lolMiner; cost over benefit       |
|                         | 3060       | 50.36 MH/s (95%)    | lolMiner; cost over benefit       |
|                         | 4060 Ti    | 81.32 MH/s (93%)    | lolMiner; cost over benefit       |
| `qpow` / QTC            | 7800 XT    | 230.30 MH/s (87%)   | SRBMiner                          |
|                         | 1080 Ti    | 56.54 MH/s (39%)    | SRBMiner                          |
|                         | V100       | 361.34 MH/s (72%)   | SRBMiner                          |
|                         | 2060 SUPER | 161.70 MH/s (71%)   | SRBMiner                          |
|                         | 3060       | 191.60 MH/s (80%)   | SRBMiner                          |
|                         | 4060 Ti    | 328.34 MH/s (78%)   | SRBMiner                          |

Most rates use warm `mom bench` samples and the peer's own benchmark. The
[measurement notes](DEVELOPMENT.md#performance-measurements) identify live jobs, counted shares,
scaled results, older builds and comparisons across cards or power limits.

## PearlHash V3 on the same GPU

These Linux runs compare MoM builds at a fixed power limit. The peer comparisons above used lower caps.
Both native builds used K=8192 and the SYCL-native search used K=16384.
Each rate averages nine warmed samples in each of two opposite run orders at rank 128.

| GPU | Power limit | Native `98acb822` | Native `3f839076` | SYCL-native | Change vs `3f839076` |
| --- | --- | --- | --- | --- | --- |
| RTX 3060 (12 GB) | 170 W | 47.755 TH/s | 43.197 TH/s | 47.169 TH/s | +9.20% |
| RTX 4060 Ti (8 GB) | 160 W | 85.743 TH/s | 79.709 TH/s | 82.204 TH/s | +3.13% |

## Equihash 192,7 on the same GPU

On Linux, the RTX 3060 gained 3.41% and 3.58% in opposite run orders.
The peer comparison above used 135 W. This test compares two MoM builds at 170 W.

| GPU | Power limit | Baseline | 640 threads in rounds 1 and 2 | Change |
| --- | --- | --- | --- | --- |
| RTX 3060 (12 GB) | 170 W | 14.576 I/s | 15.085 I/s | +3.50% |

## Test environments

| GPU        | Card                                        | OS                         | Power limit | Driver and runtime   |
| ---------- | ------------------------------------------- | -------------------------- | ----------- | -------------------- |
| W6800      | Radeon Pro W6800, RDNA2 gfx1030, 32 GB      | Ubuntu 26.04               | 213 W       | amdgpu, ROCm 10.1    |
| 7800 XT    | Radeon RX 7800 XT, RDNA3 gfx1101, 16 GB     | Windows, WSL2 Ubuntu 24.04 | default     | AMD driver, ROCm 7.2 |
| 1080 Ti    | GeForce GTX 1080 Ti, Pascal SM 6.1, 11 GB   | Linux                      | 250 W       | NVIDIA 580.x         |
| V100       | Tesla V100-SXM2, Volta SM 7.0, 16 GB        | Linux                      | 150–300 W   | NVIDIA 580.x         |
| 2060 SUPER | GeForce RTX 2060 SUPER, Turing SM 7.5, 8 GB | Linux                      | 125–175 W   | NVIDIA 580.x / 620.x |
| 2080 Ti    | GeForce RTX 2080 Ti, Turing SM 7.5, 11 GB   | Linux                      | 250–300 W   | NVIDIA 580.x / 595.x |
| 3060       | GeForce RTX 3060, Ampere SM 8.6, 12 GB      | Linux                      | 125–170 W   | NVIDIA 550.x–620.x   |
| 4060 Ti    | GeForce RTX 4060 Ti, Ada SM 8.9, 8 GB       | Linux                      | 100–176 W   | NVIDIA 580.x–620.x   |

Each process used one GPU. AMD ran AdaptiveCpp HIP; NVIDIA ran AdaptiveCpp CUDA on Pascal, Volta
and Turing, and DPC++ or AdaptiveCpp CUDA on Ampere and Ada. Per-algorithm power limits and run
details are in [DEVELOPMENT.md](DEVELOPMENT.md#performance-measurements).
