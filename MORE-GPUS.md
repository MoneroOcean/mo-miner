# More GPUs

MoM against the best other miner on GPUs beyond the [README table](README.md#supported-algorithms), one row per
algorithm and card. The percentage compares MoM with the reference in the last column; a bracketed number marks an
approximate reference. A `memory limit` reference is no miner but the card's measured hardware ceiling for the
algorithm ([method](DEVELOPMENT.md#performance-measurements)). `-` means not measured, or not possible for the reason
in the last column.

| Algo / coin / pool      | GPU        | MoM                 | Reference / evidence              |
| ----------------------- | ---------- | ------------------- | --------------------------------- |
| `c29` / TARI / MO       | W6800      | 8.28 g/s (104%)     | lolMiner                          |
|                         | 7800 XT    | 9.10 g/s (109%)     | lolMiner, Hashrate.no [1]         |
|                         | 7900 XT    | 13.97 g/s (115%)    | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 14.64 g/s (103%)    | lolMiner, Hashrate.no [1]         |
|                         | 1080 Ti    | 3.79 g/s            | No peer measured                  |
|                         | V100       | 7.10 g/s            | No peer measured                  |
|                         | 2060 SUPER | -                   | -                                 |
|                         | 3060       | 4.23 g/s            | No peer measured                  |
|                         | 4060 Ti    | -                   | -                                 |
| `c30` / CTXC            | W6800      | 1.50 g/s (45%)      | lolMiner                          |
|                         | 7800 XT    | 2.30 g/s            | No peer measured                  |
|                         | 7900 XT    | 4.18 g/s            | No peer measured                  |
|                         | 9070 XT    | 2.30 g/s            | No peer measured                  |
|                         | 1080 Ti    | -                   | Needs 12 GB                       |
|                         | V100       | 2.41 g/s            | No peer measured                  |
|                         | 2060 SUPER | -                   | Needs 12 GB                       |
|                         | 3060       | 0.73 g/s            | No peer measured                  |
|                         | 4060 Ti    | -                   | Needs 12 GB                       |
| `kawpow` / RVN / MO     | W6800      | 26.85 MH/s (101%)   | WildRig                           |
|                         | 7800 XT    | 32.38 MH/s (87%)    | TeamRedMiner [4]                  |
|                         | 7900 XT    | 42.23 MH/s (100%)   | SRBMiner [2]                      |
|                         | 9070 XT    | 38.80 MH/s (99%)    | SRBMiner                          |
|                         | 1080 Ti    | 19.87 MH/s          | WildRig crashed on this card      |
|                         | V100       | 35.69 MH/s          | WildRig crashed on this card      |
|                         | 2060 SUPER | 17.44 MH/s          | WildRig crashed on this card      |
|                         | 3060       | 19.53 MH/s          | WildRig crashed on this card      |
|                         | 4060 Ti    | 15.91 MH/s          | WildRig crashed on this card      |
| `evrprogpow` / EVR      | W6800      | 27.02 MH/s (101%)   | WildRig                           |
|                         | 7800 XT    | 32.64 MH/s (90%)    | WildRig, Hashrate.no [1]          |
|                         | 7900 XT    | 42.58 MH/s (92%)    | WildRig, Hashrate.no [1]          |
|                         | 9070 XT    | 38.95 MH/s (97%)    | memory limit                      |
|                         | 1080 Ti    | 19.88 MH/s          | WildRig crashed on this card      |
|                         | V100       | 35.01 MH/s          | WildRig crashed on this card      |
|                         | 2060 SUPER | 17.34 MH/s          | WildRig crashed on this card      |
|                         | 3060       | 16.51 MH/s          | WildRig crashed on this card      |
|                         | 4060 Ti    | 15.94 MH/s          | WildRig crashed on this card      |
| `firopow` / FIRO        | W6800      | 26.88 MH/s (100%)   | WildRig                           |
|                         | 7800 XT    | 32.46 MH/s          | No peer measured                  |
|                         | 7900 XT    | 42.46 MH/s (94%)    | minerstat [1]                     |
|                         | 9070 XT    | 38.86 MH/s (98%)    | memory limit                      |
|                         | 1080 Ti    | 19.45 MH/s          | WildRig crashed on this card      |
|                         | V100       | 34.82 MH/s          | WildRig crashed on this card      |
|                         | 2060 SUPER | 17.34 MH/s          | WildRig crashed on this card      |
|                         | 3060       | 19.54 MH/s          | WildRig crashed on this card      |
|                         | 4060 Ti    | 16.14 MH/s          | WildRig crashed on this card      |
| `meowpow` / MEWC        | W6800      | 27.16 MH/s (100%)   | WildRig                           |
|                         | 7800 XT    | 32.33 MH/s (87%)    | WildRig, Hashrate.no [1]          |
|                         | 7900 XT    | 47.15 MH/s (99%)    | WildRig, Hashrate.no [1]          |
|                         | 9070 XT    | 39.16 MH/s (96%)    | WildRig, Hashrate.no [1]          |
|                         | 1080 Ti    | 22.23 MH/s          | WildRig crashed on this card      |
|                         | V100       | 46.93 MH/s          | WildRig crashed on this card      |
|                         | 2060 SUPER | 23.12 MH/s          | WildRig crashed on this card      |
|                         | 3060       | 20.36 MH/s          | WildRig crashed on this card      |
|                         | 4060 Ti    | 16.76 MH/s          | WildRig crashed on this card      |
| `fishhash` / IRON       | W6800      | 33.45 MH/s (100%)   | lolMiner                          |
|                         | 7800 XT    | 38.94 MH/s (89%)    | lolMiner, Hashrate.no [1]         |
|                         | 7900 XT    | 54.43 MH/s (99%)    | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 26.16 MH/s (97%)    | lolMiner, Hashrate.no [1]         |
|                         | 1080 Ti    | 21.51 MH/s          | No peer measured                  |
|                         | V100       | 60.77 MH/s          | No peer measured                  |
|                         | 2060 SUPER | 24.10 MH/s          | No peer measured                  |
|                         | 3060       | 26.16 MH/s          | No peer measured                  |
|                         | 4060 Ti    | 22.38 MH/s          | No peer measured                  |
| `karlsenhashv2` / KLS   | W6800      | 33.45 MH/s (100%)   | lolMiner                          |
|                         | 7800 XT    | 39.32 MH/s (89%)    | lolMiner, Hashrate.no [1]         |
|                         | 7900 XT    | 54.06 MH/s (98%)    | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 26.16 MH/s (97%)    | lolMiner, Hashrate.no [1]         |
|                         | 1080 Ti    | 21.62 MH/s          | No peer measured                  |
|                         | V100       | 62.02 MH/s          | No peer measured                  |
|                         | 2060 SUPER | 24.21 MH/s          | No peer measured                  |
|                         | 3060       | 27.00 MH/s          | No peer measured                  |
|                         | 4060 Ti    | 22.39 MH/s          | No peer measured                  |
| `beamhash3` / BEAM      | W6800      | 28.49 Sol/s (90%)   | lolMiner                          |
|                         | 7800 XT    | 32.78 Sol/s (109%)  | lolMiner, Hashrate.no [1]         |
|                         | 7900 XT    | 43.37 Sol/s (109%)  | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 47.68 Sol/s         | No peer measured                  |
|                         | 1080 Ti    | 12.87 Sol/s         | lolMiner fails on this card       |
|                         | V100       | 24.96 Sol/s (54%)   | lolMiner                          |
|                         | 2060 SUPER | 16.52 Sol/s (81%)   | lolMiner [2,5]                    |
|                         | 3060       | 16.37 Sol/s (70%)   | lolMiner                          |
|                         | 4060 Ti    | 20.68 Sol/s (83%)   | lolMiner [2,5]                    |
| `zelhash` / CS          | W6800      | 55.99 Sol/s (100%)  | lolMiner                          |
|                         | 7800 XT    | 74.60 Sol/s         | No peer measured                  |
|                         | 7900 XT    | 106.63 Sol/s (133%) | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 112.84 Sol/s        | No peer measured                  |
|                         | 1080 Ti    | 11.52 Sol/s         | lolMiner fails on this card       |
|                         | V100       | 35.76 Sol/s         | lolMiner fails on this card       |
|                         | 2060 SUPER | 18.72 Sol/s (42%)   | lolMiner [2,5]                    |
|                         | 3060       | 35.26 Sol/s (88%)   | lolMiner [2,5]                    |
|                         | 4060 Ti    | 48.91 Sol/s (87%)   | lolMiner [2,5]                    |
| `equihash192_7` / ZCL   | W6800      | 21.79 I/s           | No peer measured                  |
|                         | 7800 XT    | 25.34 I/s           | No peer measured                  |
|                         | 7900 XT    | 36.28 I/s           | No peer measured                  |
|                         | 9070 XT    | 37.53 I/s           | No peer measured                  |
|                         | 1080 Ti    | 8.83 I/s            | No peer measured                  |
|                         | V100       | 19.76 I/s           | No peer measured                  |
|                         | 2060 SUPER | -                   | -                                 |
|                         | 3060       | 10.59 I/s           | No peer measured                  |
|                         | 4060 Ti    | -                   | -                                 |
| `zhash` / BTG           | W6800      | 74.49 Sol/s (101%)  | minerstat RX 6800 [1]             |
|                         | 7800 XT    | 92.79 Sol/s         | No peer measured                  |
|                         | 7900 XT    | 132.22 Sol/s (105%) | minerstat [1]                     |
|                         | 9070 XT    | 147.58 Sol/s        | No peer measured                  |
|                         | 1080 Ti    | 43.46 Sol/s         | No peer measured                  |
|                         | V100       | 61.73 Sol/s         | No peer measured                  |
|                         | 2060 SUPER | 39.47 Sol/s         | No peer measured                  |
|                         | 3060       | 33.47 Sol/s         | No peer measured                  |
|                         | 4060 Ti    | 53.55 Sol/s         | No peer measured                  |
| `autolykos2` / ERG / MO | W6800      | 92.34 MH/s (106%)   | BZMiner [3]                       |
|                         | 7800 XT    | 109.20 MH/s (87%)   | BZMiner [3]                       |
|                         | 7900 XT    | 148.70 MH/s (109%)  | BZMiner [2]                       |
|                         | 9070 XT    | 77.11 MH/s (97%)    | BZMiner                           |
|                         | 1080 Ti    | 61.02 MH/s (103%)   | BZMiner [2,3,7]                   |
|                         | V100       | 180.92 MH/s         | WildRig gives no rate [5]         |
|                         | 2060 SUPER | 75.55 MH/s (118%)   | BZMiner [2,3,5,7]                 |
|                         | 3060       | 104.19 MH/s (98%)   | BZMiner [2,3,7]                   |
|                         | 4060 Ti    | 77.57 MH/s (100%)   | BZMiner [3,7]                     |
| `cn/gpu` / RYO / MO     | W6800      | 3.38 KH/s (101%)    | BZMiner                           |
|                         | 7800 XT    | 4.28 KH/s           | No peer measured                  |
|                         | 7900 XT    | 5.59 KH/s           | No peer measured                  |
|                         | 9070 XT    | 5.83 KH/s           | No peer measured                  |
|                         | 1080 Ti    | 1.88 KH/s           | No peer measured                  |
|                         | V100       | 3.15 KH/s           | No peer measured                  |
|                         | 2060 SUPER | 1.58 KH/s           | No peer measured                  |
|                         | 3060       | 1.65 KH/s           | No peer measured                  |
|                         | 4060 Ti    | 2.48 KH/s           | No peer measured                  |
| `pearlhash` / PRL       | W6800      | 26.56 TH/s (125%)   | BZMiner                           |
|                         | 7800 XT    | 0.88 TH/s (3%)      | BZMiner; pre-gfx11 build          |
|                         | 7900 XT    | 39.74 TH/s (87%)    | BZMiner [5]                       |
|                         | 9070 XT    | 147.92 TH/s (101%)  | BZMiner                           |
|                         | 1080 Ti    | 11.09 TH/s (121%)   | BZMiner [2,5,7,8]                 |
|                         | V100       | 23.02 TH/s          | No peer measured [5,8]            |
|                         | 2060 SUPER | 13.40 TH/s (30%)    | BZMiner [2,5,7,8]                 |
|                         | 3060       | 40.59 TH/s (74%)    | BZMiner [2,5,7,8]                 |
|                         | 4060 Ti    | 66.60 TH/s (105%)   | BZMiner [2,5,7,8]                 |
| `hoohash` / HTN         | W6800      | 2.80 MH/s           | No peer measured                  |
|                         | 7800 XT    | 2.41 MH/s           | No peer measured                  |
|                         | 7900 XT    | 4.03 MH/s           | No peer measured                  |
|                         | 9070 XT    | 3.42 MH/s           | No peer measured                  |
|                         | 1080 Ti    | 2.82 MH/s           | No peer measured                  |
|                         | V100       | 7.73 MH/s           | No peer measured                  |
|                         | 2060 SUPER | 2.94 MH/s           | No peer measured                  |
|                         | 3060       | 2.55 MH/s           | No peer measured                  |
|                         | 4060 Ti    | 4.51 MH/s           | No peer measured                  |
| `octopus` / CFX         | W6800      | 35.05 MH/s (62%)    | lolMiner, Hashrate.no RX 6800 [1] |
|                         | 7800 XT    | 12.94 MH/s (18%)    | Hashrate.no; pre-gfx11 build [1]  |
|                         | 7900 XT    | 63.26 MH/s (68%)    | lolMiner, Hashrate.no [1,5]       |
|                         | 9070 XT    | 74.06 MH/s (91%)    | lolMiner, Hashrate.no [1]         |
|                         | 1080 Ti    | 9.79 MH/s           | WildRig fails on this card        |
|                         | V100       | 15.31 MH/s          | WildRig fails on this card [5]    |
|                         | 2060 SUPER | -                   | DAG over 8 GB                     |
|                         | 3060       | 24.46 MH/s          | WildRig fails on this card [5]    |
|                         | 4060 Ti    | -                   | DAG over 8 GB                     |
| `xelishashv3` / XEL     | W6800      | 5.35 KH/s (101%)    | BZMiner                           |
|                         | 7800 XT    | 5.80 KH/s (103%)    | BZMiner                           |
|                         | 7900 XT    | 8.85 KH/s (104%)    | BZMiner                           |
|                         | 9070 XT    | 5.00 KH/s (99%)     | BZMiner                           |
|                         | 1080 Ti    | 3.33 KH/s (85%)     | BZMiner [7]                       |
|                         | V100       | 8.03 KH/s (86%)     | BZMiner [7]                       |
|                         | 2060 SUPER | 3.61 KH/s (79%)     | BZMiner [2,5,7]                   |
|                         | 3060       | 4.81 KH/s (70%)     | BZMiner [7]                       |
|                         | 4060 Ti    | 4.17 KH/s (87%)     | BZMiner [2,7]                     |
| `verthash` / VTC        | W6800      | 756.21 KH/s (82%)   | Hashrate.no RX 6800 [1]           |
|                         | 7800 XT    | 866.39 KH/s         | No peer measured                  |
|                         | 7900 XT    | 1.20 MH/s (96%)     | Hashrate.no [1]                   |
|                         | 9070 XT    | 597.61 KH/s         | No peer measured                  |
|                         | 1080 Ti    | 399.57 KH/s         | No peer measured                  |
|                         | V100       | 1.02 MH/s           | No peer measured                  |
|                         | 2060 SUPER | 472.09 KH/s         | No peer measured                  |
|                         | 3060       | 585.72 KH/s         | No peer measured                  |
|                         | 4060 Ti    | 566.99 KH/s         | No peer measured                  |
| `walahash` / WALA       | W6800      | 609.59 MH/s         | No peer measured                  |
|                         | 7800 XT    | 461.99 MH/s         | No peer; pre-gfx11 build          |
|                         | 7900 XT    | 1.35 GH/s           | No peer measured                  |
|                         | 9070 XT    | 1.27 GH/s           | No peer measured                  |
|                         | 1080 Ti    | 328.37 MH/s         | No peer measured                  |
|                         | V100       | 859.69 MH/s         | No peer measured                  |
|                         | 2060 SUPER | 501.66 MH/s         | No peer measured                  |
|                         | 3060       | 417.57 MH/s         | No peer measured                  |
|                         | 4060 Ti    | 692.26 MH/s         | No peer measured                  |
| `etchash` / ETC / MO    | W6800      | 50.20 MH/s (99%)    | lolMiner                          |
|                         | 7800 XT    | 57.81 MH/s (90%)    | TeamRedMiner [3,4]                |
|                         | 7900 XT    | 80.73 MH/s (103%)   | TeamRedMiner [2,4]                |
|                         | 9070 XT    | 39.26 MH/s (100%)   | BZMiner [3]                       |
|                         | 1080 Ti    | 25.20 MH/s (77%)    | BZMiner [2,7]                     |
|                         | V100       | 90.62 MH/s          | No peer measured                  |
|                         | 2060 SUPER | 35.13 MH/s (96%)    | BZMiner [2,7]                     |
|                         | 3060       | 40.11 MH/s (97%)    | BZMiner [2,7]                     |
|                         | 4060 Ti    | 33.51 MH/s (101%)   | BZMiner [2,5,7]                   |
| `nexapow` / NEXA        | W6800      | 45.06 MH/s (65%)    | lolMiner [4]                      |
|                         | 7800 XT    | 38.15 MH/s (59%)    | lolMiner [4]                      |
|                         | 7900 XT    | 65.28 MH/s (78%)    | lolMiner [5,6]                    |
|                         | 9070 XT    | 58.13 MH/s (63%)    | lolMiner                          |
|                         | 1080 Ti    | 11.96 MH/s          | No tested peer runs on this card  |
|                         | V100       | 44.30 MH/s          | lolMiner fails on this card       |
|                         | 2060 SUPER | 24.63 MH/s (66%)    | BZMiner [2,5,7]                   |
|                         | 3060       | 36.78 MH/s (70%)    | BZMiner [2,5,7]                   |
|                         | 4060 Ti    | 43.09 MH/s (82%)    | BZMiner [2,5,7]                   |

[1] Published result for the same card model (Hashrate.no verified, minerstat); the W6800 uses the RX 6800's.
[2] Peer measured on another card of the same model.
[3] Peer mined a different DAG or table than MoM.
[4] Peer's own benchmark display, which reads high or low against counted shares.
[5] Measured on a later MoM build than the card's other rows.
[6] Both rates counted from verified pool shares.
[7] Peer ran until a time limit stopped its benchmark.
[8] MoM's Pearl matrix shape was set by hand, or the peer does not report its shape, so the rates may count
different work.

MoM rates are `mom bench` medians of 10-s samples after warm-up with automatic settings; peer rates are each miner's
own benchmark on the same card and OS unless marked.

Test environments, one GPU per process:

| GPU        | Card                                        | OS                         | Driver and runtime                    | MoM worker              | Power limit             | MoM build                                         |
| ---------- | ------------------------------------------- | -------------------------- | ------------------------------------- | ----------------------- | ----------------------- | ------------------------------------------------- |
| W6800      | Radeon Pro W6800, RDNA2 gfx1030, 32 GB      | Ubuntu 26.04               | amdgpu, ROCm 10.1                     | AdaptiveCpp HIP         | 213 W fixed             | master d1c2f06c                                   |
| 7800 XT    | Radeon RX 7800 XT, RDNA3 gfx1101, 16 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default            | before RDNA3 kernels                              |
| 7900 XT    | Radeon RX 7900 XT, RDNA3 gfx1100, 20 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default            | master 805ac8f6                                   |
| 9070 XT    | Radeon RX 9070 XT, RDNA4 gfx1201, 16 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default            | master c018c139                                   |
| 1080 Ti    | GeForce GTX 1080 Ti, Pascal SM 6.1, 11 GB   | Linux                      | NVIDIA 580.178.04                     | AdaptiveCpp CUDA        | card default            | oldnvidia a139f87c or earlier; [5] 421d7265       |
| V100       | Tesla V100-SXM2, Volta SM 7.0, 16 GB        | Linux                      | NVIDIA 550.142                        | AdaptiveCpp CUDA        | 300 W                   | master fafe1fe7; [5] up to b4190c52               |
| 2060 SUPER | GeForce RTX 2060 SUPER, Turing SM 7.5, 8 GB | Linux                      | NVIDIA 580.178, 595                   | AdaptiveCpp CUDA        | card default            | oldnvidia a139f87c or earlier; [5] up to ef08427f |
| 3060       | GeForce RTX 3060, Ampere SM 8.6, 12 GB      | Linux                      | NVIDIA 580.178, 595                   | AdaptiveCpp CUDA        | card default; [5] 120 W | oldnvidia a139f87c or earlier; [5] 8737f90b       |
| 4060 Ti    | GeForce RTX 4060 Ti, Ada SM 8.9, 8 GB       | Linux                      | NVIDIA 580.173 to 610.43              | AdaptiveCpp CUDA, DPC++ | card default; [5] 100 W | oldnvidia a139f87c or earlier; [5] up to 21df2fa7 |
