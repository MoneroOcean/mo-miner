# More GPUs

MoM against the best other miner on GPUs beyond the [README table](README.md#supported-algorithms), one row per
algorithm and card. The percentage compares MoM with the reference in the last column: the fastest other miner measured
on the same GPU model, or, where none runs, the card's measured hardware limit for the algorithm (`memory limit` or
`tensor limit`). `pending` means neither has been measured yet; `-` means not measured, or not possible for the reason
in the last column.
[DEVELOPMENT.md](DEVELOPMENT.md#performance-measurements) records how each reference was measured.

| Algo / coin / pool      | GPU        | MoM                 | Reference / evidence              |
| ----------------------- | ---------- | ------------------- | --------------------------------- |
| `c29` / TARI / MO       | W6800      | 8.28 g/s (104%)     | lolMiner                          |
|                         | 7800 XT    | 8.22 g/s (87%)      | lolMiner                          |
|                         | 7900 XT    | 13.11 g/s (101%)    | lolMiner                          |
|                         | 9070 XT    | 15.32 g/s (114%)    | lolMiner                          |
|                         | 1080 Ti    | 3.99 g/s (75%)      | lolMiner                          |
|                         | V100       | 7.92 g/s (92%)      | lolMiner                          |
|                         | 2060 SUPER | 5.01 g/s (116%)     | lolMiner                          |
|                         | 2080 Ti    | 9.07 g/s (116%)     | lolMiner                          |
|                         | 3060       | 5.29 g/s            | pending                           |
|                         | 4060 Ti    | 6.63 g/s (123%)     | lolMiner                          |
| `c30` / CTXC            | W6800      | 1.50 g/s (45%)      | lolMiner                          |
|                         | 7800 XT    | 2.49 g/s (60%)      | lolMiner                          |
|                         | 7900 XT    | 4.32 g/s (80%)      | lolMiner                          |
|                         | 9070 XT    | 2.39 g/s (43%)      | lolMiner                          |
|                         | 1080 Ti    | 0.40 g/s            | pending                           |
|                         | V100       | 2.70 g/s            | pending                           |
|                         | 2060 SUPER | -                   | Needs 12 GB                       |
|                         | 2080 Ti    | 1.50 g/s            | pending                           |
|                         | 3060       | 0.76 g/s            | pending                           |
|                         | 4060 Ti    | -                   | Needs 12 GB                       |
| `kawpow` / RVN / MO     | W6800      | 26.85 MH/s (101%)   | WildRig                           |
|                         | 7800 XT    | 35.84 MH/s (99%)    | SRBMiner                          |
|                         | 7900 XT    | 34.32 MH/s (97%)    | SRBMiner                          |
|                         | 9070 XT    | 38.64 MH/s (99%)    | SRBMiner                          |
|                         | 1080 Ti    | 21.91 MH/s (87%)    | memory limit                      |
|                         | V100       | 39.27 MH/s (73%)    | memory limit                      |
|                         | 2060 SUPER | 19.54 MH/s (76%)    | memory limit                      |
|                         | 2080 Ti    | 27.68 MH/s (78%)    | memory limit                      |
|                         | 3060       | 19.74 MH/s (96%)    | memory limit                      |
|                         | 4060 Ti    | 16.71 MH/s (100%)   | memory limit                      |
| `evrprogpow` / EVR      | W6800      | 27.02 MH/s (101%)   | WildRig                           |
|                         | 7800 XT    | 31.56 MH/s (100%)   | SRBMiner                          |
|                         | 7900 XT    | 39.87 MH/s (98%)    | SRBMiner                          |
|                         | 9070 XT    | 38.74 MH/s (99%)    | SRBMiner                          |
|                         | 1080 Ti    | 22.48 MH/s (89%)    | memory limit                      |
|                         | V100       | 39.13 MH/s (72%)    | memory limit                      |
|                         | 2060 SUPER | 19.55 MH/s (76%)    | memory limit                      |
|                         | 2080 Ti    | 27.61 MH/s (78%)    | memory limit                      |
|                         | 3060       | 19.75 MH/s (96%)    | memory limit                      |
|                         | 4060 Ti    | 16.72 MH/s (99%)    | memory limit                      |
| `firopow` / FIRO        | W6800      | 26.88 MH/s (100%)   | WildRig                           |
|                         | 7800 XT    | 36.26 MH/s (112%)   | SRBMiner                          |
|                         | 7900 XT    | 39.88 MH/s (98%)    | SRBMiner                          |
|                         | 9070 XT    | 38.99 MH/s (100%)   | SRBMiner                          |
|                         | 1080 Ti    | 22.25 MH/s (88%)    | memory limit                      |
|                         | V100       | 39.12 MH/s (72%)    | memory limit                      |
|                         | 2060 SUPER | 19.46 MH/s (76%)    | memory limit                      |
|                         | 2080 Ti    | 27.73 MH/s (78%)    | memory limit                      |
|                         | 3060       | 19.76 MH/s (96%)    | memory limit                      |
|                         | 4060 Ti    | 16.79 MH/s (95%)    | memory limit                      |
| `meowpow` / MEWC        | W6800      | 27.16 MH/s (100%)   | WildRig                           |
|                         | 7800 XT    | 37.19 MH/s (100%)   | memory limit                      |
|                         | 7900 XT    | 44.45 MH/s (99%)    | SRBMiner                          |
|                         | 9070 XT    | 38.97 MH/s (105%)   | SRBMiner                          |
|                         | 1080 Ti    | 23.33 MH/s (92%)    | memory limit                      |
|                         | V100       | 51.70 MH/s (96%)    | memory limit                      |
|                         | 2060 SUPER | 24.53 MH/s (95%)    | memory limit                      |
|                         | 2080 Ti    | 35.32 MH/s (99%)    | memory limit                      |
|                         | 3060       | 19.72 MH/s (96%)    | memory limit                      |
|                         | 4060 Ti    | 16.72 MH/s (100%)   | memory limit                      |
| `fishhash` / IRON       | W6800      | 33.45 MH/s (100%)   | lolMiner                          |
|                         | 7800 XT    | 38.39 MH/s (106%)   | lolMiner                          |
|                         | 7900 XT    | 57.07 MH/s (99%)    | lolMiner                          |
|                         | 9070 XT    | 24.40 MH/s (100%)   | lolMiner                          |
|                         | 1080 Ti    | 22.43 MH/s (104%)   | lolMiner                          |
|                         | V100       | 60.85 MH/s (97%)    | lolMiner                          |
|                         | 2060 SUPER | 24.11 MH/s (146%)   | lolMiner                          |
|                         | 2080 Ti    | 33.74 MH/s (100%)   | lolMiner                          |
|                         | 3060       | 26.95 MH/s (97%)    | lolMiner                          |
|                         | 4060 Ti    | 22.37 MH/s (100%)   | lolMiner                          |
| `karlsenhashv2` / KLS   | W6800      | 33.45 MH/s (100%)   | lolMiner                          |
|                         | 7800 XT    | 36.29 MH/s (102%)   | lolMiner                          |
|                         | 7900 XT    | 57.05 MH/s (99%)    | lolMiner                          |
|                         | 9070 XT    | 24.58 MH/s (103%)   | lolMiner                          |
|                         | 1080 Ti    | 22.54 MH/s (104%)   | lolMiner                          |
|                         | V100       | 61.80 MH/s (99%)    | lolMiner                          |
|                         | 2060 SUPER | 24.21 MH/s (143%)   | lolMiner                          |
|                         | 2080 Ti    | 33.76 MH/s (100%)   | lolMiner                          |
|                         | 3060       | 27.58 MH/s (100%)   | lolMiner                          |
|                         | 4060 Ti    | 22.40 MH/s (100%)   | lolMiner                          |
| `beamhash3` / BEAM      | W6800      | 28.49 Sol/s (90%)   | lolMiner                          |
|                         | 7800 XT    | 32.12 Sol/s (106%)  | lolMiner                          |
|                         | 7900 XT    | 49.47 Sol/s (121%)  | lolMiner                          |
|                         | 9070 XT    | 52.08 Sol/s (128%)  | lolMiner                          |
|                         | 1080 Ti    | 13.51 Sol/s (69%)   | lolMiner                          |
|                         | V100       | 25.19 Sol/s (53%)   | lolMiner                          |
|                         | 2060 SUPER | 16.59 Sol/s (80%)   | lolMiner                          |
|                         | 2080 Ti    | 23.12 Sol/s (75%)   | lolMiner                          |
|                         | 3060       | 16.15 Sol/s (63%)   | lolMiner                          |
|                         | 4060 Ti    | 22.28 Sol/s (90%)   | lolMiner                          |
| `zelhash` / CS          | W6800      | 55.99 Sol/s (100%)  | lolMiner                          |
|                         | 7800 XT    | 72.09 Sol/s (113%)  | lolMiner                          |
|                         | 7900 XT    | 106.51 Sol/s (114%) | lolMiner                          |
|                         | 9070 XT    | 107.91 Sol/s (108%) | lolMiner                          |
|                         | 1080 Ti    | 27.12 Sol/s (59%)   | lolMiner                          |
|                         | V100       | 43.26 Sol/s         | pending                           |
|                         | 2060 SUPER | 34.17 Sol/s (67%)   | lolMiner                          |
|                         | 2080 Ti    | 28.61 Sol/s (33%)   | lolMiner                          |
|                         | 3060       | 37.73 Sol/s (88%)   | lolMiner                          |
|                         | 4060 Ti    | 54.18 Sol/s (91%)   | lolMiner                          |
| `equihash192_7` / ZCL   | W6800      | 21.79 I/s           | pending                           |
|                         | 7800 XT    | 27.01 I/s (85%)     | lolMiner                          |
|                         | 7900 XT    | 40.83 I/s (82%)     | lolMiner                          |
|                         | 9070 XT    | 39.76 I/s (83%)     | lolMiner                          |
|                         | 1080 Ti    | 9.23 I/s            | pending                           |
|                         | V100       | 18.68 I/s           | pending                           |
|                         | 2060 SUPER | 13.42 I/s           | pending                           |
|                         | 2080 Ti    | 22.37 I/s           | pending                           |
|                         | 3060       | 11.87 I/s           | pending                           |
|                         | 4060 Ti    | 20.11 I/s           | pending                           |
| `zhash` / BTG           | W6800      | 74.49 Sol/s         | pending                           |
|                         | 7800 XT    | 95.20 Sol/s (86%)   | lolMiner                          |
|                         | 7900 XT    | 141.20 Sol/s (88%)  | lolMiner                          |
|                         | 9070 XT    | 157.94 Sol/s (90%)  | lolMiner                          |
|                         | 1080 Ti    | 46.11 Sol/s (61%)   | lolMiner                          |
|                         | V100       | 71.18 Sol/s (84%)   | lolMiner                          |
|                         | 2060 SUPER | 44.60 Sol/s (105%)  | lolMiner                          |
|                         | 2080 Ti    | 77.02 Sol/s (88%)   | lolMiner                          |
|                         | 3060       | 37.89 Sol/s (97%)   | lolMiner                          |
|                         | 4060 Ti    | 60.62 Sol/s (96%)   | lolMiner                          |
| `autolykos2` / ERG / MO | W6800      | 92.34 MH/s (106%)   | BZMiner                           |
|                         | 7800 XT    | 101.87 MH/s (77%)   | BZMiner                           |
|                         | 7900 XT    | 153.66 MH/s (91%)   | BZMiner                           |
|                         | 9070 XT    | 69.07 MH/s (100%)   | BZMiner                           |
|                         | 1080 Ti    | 63.67 MH/s (107%)   | BZMiner                           |
|                         | V100       | 180.92 MH/s (158%)  | lolMiner                          |
|                         | 2060 SUPER | 73.00 MH/s (114%)   | BZMiner                           |
|                         | 2080 Ti    | 100.05 MH/s         | pending                           |
|                         | 3060       | 104.14 MH/s (98%)   | BZMiner                           |
|                         | 4060 Ti    | 72.21 MH/s (93%)    | BZMiner                           |
| `cn/gpu` / RYO / MO     | W6800      | 3.38 KH/s (101%)    | BZMiner                           |
|                         | 7800 XT    | 4.05 KH/s (103%)    | BZMiner                           |
|                         | 7900 XT    | 6.70 KH/s (111%)    | BZMiner                           |
|                         | 9070 XT    | 5.69 KH/s (110%)    | BZMiner                           |
|                         | 1080 Ti    | 2.12 KH/s           | pending                           |
|                         | V100       | 3.94 KH/s           | pending                           |
|                         | 2060 SUPER | 1.72 KH/s           | pending                           |
|                         | 2080 Ti    | 3.31 KH/s           | pending                           |
|                         | 3060       | 1.83 KH/s           | pending                           |
|                         | 4060 Ti    | 3.18 KH/s           | pending                           |
| `pearlhash` / PRL       | W6800      | 26.56 TH/s (125%)   | BZMiner                           |
|                         | 7800 XT    | 27.46 TH/s (88%)    | BZMiner                           |
|                         | 7900 XT    | 39.85 TH/s (105%)   | BZMiner                           |
|                         | 9070 XT    | 136.03 TH/s (99%)   | BZMiner                           |
|                         | 1080 Ti    | 12.50 TH/s (136%)   | BZMiner                           |
|                         | V100       | 30.34 TH/s (80%)    | tensor limit                      |
|                         | 2060 SUPER | 42.09 TH/s (92%)    | BZMiner                           |
|                         | 2080 Ti    | 87.18 TH/s (87%)    | BZMiner                           |
|                         | 3060       | 40.59 TH/s          | pending                           |
|                         | 4060 Ti    | 80.50 TH/s (127%)   | BZMiner                           |
| `hoohash` / HTN         | W6800      | 2.80 MH/s           | pending                           |
|                         | 7800 XT    | 2.43 MH/s           | pending                           |
|                         | 7900 XT    | 4.10 MH/s           | pending                           |
|                         | 9070 XT    | 3.28 MH/s           | pending                           |
|                         | 1080 Ti    | 2.95 MH/s           | pending                           |
|                         | V100       | 8.59 MH/s           | pending                           |
|                         | 2060 SUPER | 3.16 MH/s           | pending                           |
|                         | 2080 Ti    | 6.11 MH/s           | pending                           |
|                         | 3060       | 2.20 MH/s           | pending                           |
|                         | 4060 Ti    | 3.76 MH/s           | pending                           |
| `octopus` / CFX         | W6800      | 35.05 MH/s          | pending                           |
|                         | 7800 XT    | 55.91 MH/s (75%)    | memory limit                      |
|                         | 7900 XT    | 65.16 MH/s (68%)    | memory limit                      |
|                         | 9070 XT    | 68.73 MH/s (88%)    | memory limit                      |
|                         | 1080 Ti    | 12.86 MH/s          | pending                           |
|                         | V100       | 27.02 MH/s (33%)    | lolMiner                          |
|                         | 2060 SUPER | -                   | DAG over 8 GB                     |
|                         | 2080 Ti    | 43.32 MH/s (126%)   | lolMiner                          |
|                         | 3060       | 23.93 MH/s (58%)    | memory limit                      |
|                         | 4060 Ti    | -                   | DAG over 8 GB                     |
| `xelishashv3` / XEL     | W6800      | 5.35 KH/s (101%)    | BZMiner                           |
|                         | 7800 XT    | 5.66 KH/s (101%)    | BZMiner                           |
|                         | 7900 XT    | 9.22 KH/s (107%)    | BZMiner                           |
|                         | 9070 XT    | 4.68 KH/s (104%)    | BZMiner                           |
|                         | 1080 Ti    | 3.64 KH/s (93%)     | BZMiner                           |
|                         | V100       | 8.68 KH/s (93%)     | BZMiner                           |
|                         | 2060 SUPER | 4.07 KH/s (89%)     | BZMiner                           |
|                         | 2080 Ti    | 5.52 KH/s           | pending                           |
|                         | 3060       | 5.62 KH/s (82%)     | BZMiner                           |
|                         | 4060 Ti    | 4.25 KH/s (89%)     | BZMiner                           |
| `verthash` / VTC        | W6800      | 756.21 KH/s (99%)   | memory limit                      |
|                         | 7800 XT    | 853.57 KH/s (95%)   | TeamRedMiner                      |
|                         | 7900 XT    | 1.20 MH/s (92%)     | TeamRedMiner                      |
|                         | 9070 XT    | 578.47 KH/s (98%)   | SRBMiner                          |
|                         | 1080 Ti    | 418.45 KH/s         | pending                           |
|                         | V100       | 1.03 MH/s           | pending                           |
|                         | 2060 SUPER | 486.78 KH/s         | pending                           |
|                         | 2080 Ti    | 608.63 KH/s         | pending                           |
|                         | 3060       | 773.50 KH/s         | pending                           |
|                         | 4060 Ti    | 543.27 KH/s         | pending                           |
| `walahash` / WALA       | W6800      | 609.59 MH/s         | pending                           |
|                         | 7800 XT    | 917.56 MH/s (90%)   | SRBMiner                          |
|                         | 7900 XT    | 1.36 GH/s (95%)     | SRBMiner                          |
|                         | 9070 XT    | 1.40 GH/s (98%)     | SRBMiner                          |
|                         | 1080 Ti    | 369.62 MH/s         | pending                           |
|                         | V100       | 1.04 GH/s           | pending                           |
|                         | 2060 SUPER | 584.31 MH/s         | pending                           |
|                         | 2080 Ti    | 1.11 GH/s           | pending                           |
|                         | 3060       | 561.78 MH/s         | pending                           |
|                         | 4060 Ti    | 964.54 MH/s         | pending                           |
| `etchash` / ETC / MO    | W6800      | 50.20 MH/s (99%)    | lolMiner                          |
|                         | 7800 XT    | 53.00 MH/s (98%)    | lolMiner                          |
|                         | 7900 XT    | 84.23 MH/s (97%)    | lolMiner                          |
|                         | 9070 XT    | 38.23 MH/s (97%)    | BZMiner                           |
|                         | 1080 Ti    | 27.25 MH/s (83%)    | BZMiner                           |
|                         | V100       | 87.64 MH/s (93%)    | lolMiner                          |
|                         | 2060 SUPER | 35.54 MH/s (97%)    | BZMiner                           |
|                         | 2080 Ti    | 48.71 MH/s (96%)    | lolMiner                          |
|                         | 3060       | 41.08 MH/s (99%)    | BZMiner                           |
|                         | 4060 Ti    | 33.55 MH/s (100%)   | lolMiner                          |
| `nexapow` / NEXA        | W6800      | 45.06 MH/s (65%)    | lolMiner                          |
|                         | 7800 XT    | 46.65 MH/s (72%)    | lolMiner                          |
|                         | 7900 XT    | 64.93 MH/s (72%)    | lolMiner                          |
|                         | 9070 XT    | 60.59 MH/s (72%)    | lolMiner                          |
|                         | 1080 Ti    | 16.39 MH/s (89%)    | lolMiner                          |
|                         | V100       | 87.79 MH/s          | pending                           |
|                         | 2060 SUPER | 43.10 MH/s (79%)    | lolMiner                          |
|                         | 2080 Ti    | 50.61 MH/s (43%)    | lolMiner                          |
|                         | 3060       | 47.07 MH/s (78%)    | lolMiner                          |
|                         | 4060 Ti    | 43.12 MH/s (42%)    | lolMiner                          |

MoM rates are `mom bench` medians of 10-s samples after warm-up with automatic settings; peer rates are each miner's
own benchmark on the same card model and OS; DEVELOPMENT.md lists the exceptions.

Test environments, one GPU per process:

| GPU        | Card                                        | OS                         | Driver and runtime                    | MoM worker              | Power limit  | MoM build                                             |
| ---------- | ------------------------------------------- | -------------------------- | ------------------------------------- | ----------------------- | ------------ | ----------------------------------------------------- |
| W6800      | Radeon Pro W6800, RDNA2 gfx1030, 32 GB      | Ubuntu 26.04               | amdgpu, ROCm 10.1                     | AdaptiveCpp HIP         | 213 W fixed  | master d1c2f06c                                       |
| 7800 XT    | Radeon RX 7800 XT, RDNA3 gfx1101, 16 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default | master e1ed3275                                       |
| 7900 XT    | Radeon RX 7900 XT, RDNA3 gfx1100, 20 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default | master e1ed3275                                       |
| 9070 XT    | Radeon RX 9070 XT, RDNA4 gfx1201, 16 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default | master e1ed3275                                       |
| 1080 Ti    | GeForce GTX 1080 Ti, Pascal SM 6.1, 11 GB   | Linux                      | NVIDIA 580.126                        | AdaptiveCpp CUDA        | card default | master f585c7b3; ZelHash ba84c15c                     |
| V100       | Tesla V100-SXM2, Volta SM 7.0, 16 GB        | Linux                      | NVIDIA 580.196                        | AdaptiveCpp CUDA        | 300 W        | master f585c7b3; ZelHash ba84c15c, PearlHash e4109013 |
| 2060 SUPER | GeForce RTX 2060 SUPER, Turing SM 7.5, 8 GB | Linux                      | NVIDIA 620.85                         | AdaptiveCpp CUDA        | card default | master f585c7b3; ZelHash ba84c15c                     |
| 2080 Ti    | GeForce RTX 2080 Ti, Turing SM 7.5, 11 GB   | Linux                      | NVIDIA 580.126.18                     | AdaptiveCpp CUDA        | 300 W        | master 2f487c3d; PearlHash e1c42ef2                   |
| 3060       | GeForce RTX 3060, Ampere SM 8.6, 12 GB      | Linux                      | NVIDIA 550.144                        | AdaptiveCpp CUDA, DPC++ | card default | master 649cd45e                                       |
| 4060 Ti    | GeForce RTX 4060 Ti, Ada SM 8.9, 8 GB       | Linux                      | NVIDIA 580.196                        | AdaptiveCpp CUDA, DPC++ | card default | master 649cd45e, f585c7b3                             |
