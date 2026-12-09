# More GPUs

MoM against the best other miner on GPUs beyond the [README table](README.md#supported-algorithms), one row per
algorithm and card. The percentage compares MoM with the reference in the last column; a bracketed number marks an
approximate reference. A `memory limit` reference is no miner but the card's measured hardware ceiling for the
algorithm ([method](DEVELOPMENT.md#performance-measurements)). `-` means not measured, or not possible for the reason
in the last column.

| Algo / coin / pool      | GPU        | MoM                 | Reference / evidence              |
| ----------------------- | ---------- | ------------------- | --------------------------------- |
| `c29` / TARI / MO       | W6800      | 8.28 g/s (104%)     | lolMiner                          |
|                         | 7800 XT    | 8.32 g/s (100%)     | lolMiner, Hashrate.no [1]         |
|                         | 7900 XT    | 14.94 g/s (123%)    | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 14.28 g/s (100%)    | lolMiner, Hashrate.no [1]         |
|                         | 1080 Ti    | 3.79 g/s            | No peer measured                  |
|                         | V100       | 7.10 g/s            | No peer measured                  |
|                         | 2060 SUPER | -                   | -                                 |
|                         | 2080 Ti    | 9.07 g/s (116%)     | lolMiner                          |
|                         | 3060       | 4.23 g/s            | No peer measured                  |
|                         | 4060 Ti    | -                   | -                                 |
| `c30` / CTXC            | W6800      | 1.50 g/s (45%)      | lolMiner                          |
|                         | 7800 XT    | 2.49 g/s (60%)      | lolMiner                          |
|                         | 7900 XT    | 4.32 g/s (80%)      | lolMiner                          |
|                         | 9070 XT    | 2.39 g/s (43%)      | lolMiner                          |
|                         | 1080 Ti    | -                   | Needs 12 GB                       |
|                         | V100       | 2.41 g/s            | No peer measured                  |
|                         | 2060 SUPER | -                   | Needs 12 GB                       |
|                         | 2080 Ti    | 1.50 g/s            | No peer measured                  |
|                         | 3060       | 0.73 g/s            | No peer measured                  |
|                         | 4060 Ti    | -                   | Needs 12 GB                       |
| `kawpow` / RVN / MO     | W6800      | 26.85 MH/s (101%)   | WildRig                           |
|                         | 7800 XT    | 36.69 MH/s (99%)    | TeamRedMiner [2,4]                |
|                         | 7900 XT    | 46.86 MH/s (111%)   | SRBMiner [2]                      |
|                         | 9070 XT    | 37.79 MH/s (96%)    | SRBMiner [2]                      |
|                         | 1080 Ti    | 19.87 MH/s          | WildRig crashed on this card      |
|                         | V100       | 35.69 MH/s          | WildRig crashed on this card      |
|                         | 2060 SUPER | 17.44 MH/s          | WildRig crashed on this card      |
|                         | 2080 Ti    | 27.68 MH/s          | No peer measured                  |
|                         | 3060       | 19.53 MH/s          | WildRig crashed on this card      |
|                         | 4060 Ti    | 15.91 MH/s          | WildRig crashed on this card      |
| `evrprogpow` / EVR      | W6800      | 27.02 MH/s (101%)   | WildRig                           |
|                         | 7800 XT    | 36.84 MH/s (102%)   | WildRig, Hashrate.no [1]          |
|                         | 7900 XT    | 43.02 MH/s (93%)    | WildRig, Hashrate.no [1]          |
|                         | 9070 XT    | 38.74 MH/s (99%)    | SRBMiner                          |
|                         | 1080 Ti    | 19.88 MH/s          | WildRig crashed on this card      |
|                         | V100       | 35.01 MH/s          | WildRig crashed on this card      |
|                         | 2060 SUPER | 17.34 MH/s          | WildRig crashed on this card      |
|                         | 2080 Ti    | 27.61 MH/s          | No peer measured                  |
|                         | 3060       | 16.51 MH/s          | WildRig crashed on this card      |
|                         | 4060 Ti    | 15.94 MH/s          | WildRig crashed on this card      |
| `firopow` / FIRO        | W6800      | 26.88 MH/s (100%)   | WildRig                           |
|                         | 7800 XT    | 36.26 MH/s (112%)   | SRBMiner                          |
|                         | 7900 XT    | 47.21 MH/s (105%)   | minerstat [1]                     |
|                         | 9070 XT    | 38.99 MH/s (100%)   | SRBMiner                          |
|                         | 1080 Ti    | 19.45 MH/s          | WildRig crashed on this card      |
|                         | V100       | 34.82 MH/s          | WildRig crashed on this card      |
|                         | 2060 SUPER | 17.34 MH/s          | WildRig crashed on this card      |
|                         | 2080 Ti    | 27.73 MH/s          | No peer measured                  |
|                         | 3060       | 19.54 MH/s          | WildRig crashed on this card      |
|                         | 4060 Ti    | 16.14 MH/s          | WildRig crashed on this card      |
| `meowpow` / MEWC        | W6800      | 27.16 MH/s (100%)   | WildRig                           |
|                         | 7800 XT    | 37.19 MH/s (100%)   | WildRig, Hashrate.no [1]          |
|                         | 7900 XT    | 47.78 MH/s (100%)   | WildRig, Hashrate.no [1]          |
|                         | 9070 XT    | 38.07 MH/s (93%)    | WildRig, Hashrate.no [1]          |
|                         | 1080 Ti    | 22.23 MH/s          | WildRig crashed on this card      |
|                         | V100       | 46.93 MH/s          | WildRig crashed on this card      |
|                         | 2060 SUPER | 23.12 MH/s          | WildRig crashed on this card      |
|                         | 2080 Ti    | 35.32 MH/s          | No peer measured                  |
|                         | 3060       | 20.36 MH/s          | WildRig crashed on this card      |
|                         | 4060 Ti    | 16.76 MH/s          | WildRig crashed on this card      |
| `fishhash` / IRON       | W6800      | 33.45 MH/s (100%)   | lolMiner                          |
|                         | 7800 XT    | 41.09 MH/s (94%)    | lolMiner, Hashrate.no [1]         |
|                         | 7900 XT    | 54.94 MH/s (100%)   | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 26.25 MH/s (97%)    | lolMiner, Hashrate.no [1]         |
|                         | 1080 Ti    | 21.51 MH/s          | No peer measured                  |
|                         | V100       | 60.77 MH/s          | No peer measured                  |
|                         | 2060 SUPER | 24.10 MH/s          | No peer measured                  |
|                         | 2080 Ti    | 33.74 MH/s (100%)   | lolMiner                          |
|                         | 3060       | 26.16 MH/s          | No peer measured                  |
|                         | 4060 Ti    | 22.38 MH/s          | No peer measured                  |
| `karlsenhashv2` / KLS   | W6800      | 33.45 MH/s (100%)   | lolMiner                          |
|                         | 7800 XT    | 41.10 MH/s (93%)    | lolMiner, Hashrate.no [1]         |
|                         | 7900 XT    | 54.58 MH/s (99%)    | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 25.47 MH/s (94%)    | lolMiner, Hashrate.no [1]         |
|                         | 1080 Ti    | 21.62 MH/s          | No peer measured                  |
|                         | V100       | 62.02 MH/s          | No peer measured                  |
|                         | 2060 SUPER | 24.21 MH/s          | No peer measured                  |
|                         | 2080 Ti    | 33.76 MH/s (100%)   | lolMiner                          |
|                         | 3060       | 27.00 MH/s          | No peer measured                  |
|                         | 4060 Ti    | 22.39 MH/s          | No peer measured                  |
| `beamhash3` / BEAM      | W6800      | 28.49 Sol/s (90%)   | lolMiner                          |
|                         | 7800 XT    | 30.14 Sol/s (100%)  | lolMiner, Hashrate.no [1]         |
|                         | 7900 XT    | 46.01 Sol/s (116%)  | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 52.08 Sol/s (128%)  | lolMiner                          |
|                         | 1080 Ti    | 12.87 Sol/s         | lolMiner fails on this card       |
|                         | V100       | 24.96 Sol/s (54%)   | lolMiner                          |
|                         | 2060 SUPER | 16.52 Sol/s (81%)   | lolMiner [2,5]                    |
|                         | 2080 Ti    | 23.12 Sol/s (75%)   | lolMiner                          |
|                         | 3060       | 16.37 Sol/s (70%)   | lolMiner                          |
|                         | 4060 Ti    | 20.68 Sol/s (83%)   | lolMiner [2,5]                    |
| `zelhash` / CS          | W6800      | 55.99 Sol/s (100%)  | lolMiner                          |
|                         | 7800 XT    | 72.09 Sol/s (113%)  | lolMiner                          |
|                         | 7900 XT    | 116.18 Sol/s (145%) | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 107.91 Sol/s (108%) | lolMiner                          |
|                         | 1080 Ti    | 11.52 Sol/s         | lolMiner fails on this card       |
|                         | V100       | 35.76 Sol/s         | lolMiner fails on this card       |
|                         | 2060 SUPER | 18.72 Sol/s (42%)   | lolMiner [2,5]                    |
|                         | 2080 Ti    | 28.61 Sol/s (33%)   | lolMiner                          |
|                         | 3060       | 35.26 Sol/s (88%)   | lolMiner [2,5]                    |
|                         | 4060 Ti    | 48.91 Sol/s (87%)   | lolMiner [2,5]                    |
| `equihash192_7` / ZCL   | W6800      | 21.79 I/s           | No peer measured                  |
|                         | 7800 XT    | 27.01 I/s (85%)     | lolMiner                          |
|                         | 7900 XT    | 40.83 I/s (82%)     | lolMiner                          |
|                         | 9070 XT    | 39.76 I/s (83%)     | lolMiner                          |
|                         | 1080 Ti    | 8.83 I/s            | No peer measured                  |
|                         | V100       | 19.76 I/s           | No peer measured                  |
|                         | 2060 SUPER | -                   | -                                 |
|                         | 2080 Ti    | 22.37 I/s           | No peer measured                  |
|                         | 3060       | 10.59 I/s           | No peer measured                  |
|                         | 4060 Ti    | -                   | -                                 |
| `zhash` / BTG           | W6800      | 74.49 Sol/s (101%)  | minerstat RX 6800 [1]             |
|                         | 7800 XT    | 95.20 Sol/s (86%)   | lolMiner                          |
|                         | 7900 XT    | 155.80 Sol/s (124%) | minerstat [1]                     |
|                         | 9070 XT    | 157.94 Sol/s (90%)  | lolMiner                          |
|                         | 1080 Ti    | 43.46 Sol/s         | No peer measured                  |
|                         | V100       | 61.73 Sol/s         | No peer measured                  |
|                         | 2060 SUPER | 39.47 Sol/s         | No peer measured                  |
|                         | 2080 Ti    | 77.02 Sol/s (88%)   | lolMiner                          |
|                         | 3060       | 33.47 Sol/s         | No peer measured                  |
|                         | 4060 Ti    | 53.55 Sol/s         | No peer measured                  |
| `autolykos2` / ERG / MO | W6800      | 92.34 MH/s (106%)   | BZMiner [3]                       |
|                         | 7800 XT    | 112.40 MH/s (90%)   | BZMiner [2,3]                     |
|                         | 7900 XT    | 151.01 MH/s (111%)  | BZMiner [2]                       |
|                         | 9070 XT    | 71.75 MH/s (90%)    | BZMiner [2]                       |
|                         | 1080 Ti    | 61.02 MH/s (103%)   | BZMiner [2,3,6]                   |
|                         | V100       | 180.92 MH/s         | WildRig gives no rate [5]         |
|                         | 2060 SUPER | 75.55 MH/s (118%)   | BZMiner [2,3,5,6]                 |
|                         | 2080 Ti    | 100.05 MH/s         | No peer measured                  |
|                         | 3060       | 104.19 MH/s (98%)   | BZMiner [2,3,6]                   |
|                         | 4060 Ti    | 77.57 MH/s (100%)   | BZMiner [3,6]                     |
| `cn/gpu` / RYO / MO     | W6800      | 3.38 KH/s (101%)    | BZMiner                           |
|                         | 7800 XT    | 4.05 KH/s (103%)    | BZMiner                           |
|                         | 7900 XT    | 6.70 KH/s (111%)    | BZMiner                           |
|                         | 9070 XT    | 5.69 KH/s (110%)    | BZMiner                           |
|                         | 1080 Ti    | 1.88 KH/s           | No peer measured                  |
|                         | V100       | 3.15 KH/s           | No peer measured                  |
|                         | 2060 SUPER | 1.58 KH/s           | No peer measured                  |
|                         | 2080 Ti    | 3.31 KH/s           | No peer measured                  |
|                         | 3060       | 1.65 KH/s           | No peer measured                  |
|                         | 4060 Ti    | 2.48 KH/s           | No peer measured                  |
| `pearlhash` / PRL       | W6800      | 26.56 TH/s (125%)   | BZMiner                           |
|                         | 7800 XT    | 27.46 TH/s (88%)    | BZMiner                           |
|                         | 7900 XT    | 40.17 TH/s (88%)    | BZMiner [2]                       |
|                         | 9070 XT    | 126.76 TH/s (87%)   | BZMiner [2]                       |
|                         | 1080 Ti    | 11.09 TH/s (121%)   | BZMiner [2,5,6,7]                 |
|                         | V100       | 23.02 TH/s          | No peer measured [5,7]            |
|                         | 2060 SUPER | 13.40 TH/s (30%)    | BZMiner [2,5,6,7]                 |
|                         | 2080 Ti    | 41.13 TH/s (41%)    | BZMiner [7]                       |
|                         | 3060       | 40.59 TH/s (74%)    | BZMiner [2,5,6,7]                 |
|                         | 4060 Ti    | 66.60 TH/s (105%)   | BZMiner [2,5,6,7]                 |
| `hoohash` / HTN         | W6800      | 2.80 MH/s           | No peer measured                  |
|                         | 7800 XT    | 2.43 MH/s           | No tested peer runs under WSL     |
|                         | 7900 XT    | 4.10 MH/s           | No tested peer runs under WSL     |
|                         | 9070 XT    | 3.28 MH/s           | No tested peer runs under WSL     |
|                         | 1080 Ti    | 2.82 MH/s           | No peer measured                  |
|                         | V100       | 7.73 MH/s           | No peer measured                  |
|                         | 2060 SUPER | 2.94 MH/s           | No peer measured                  |
|                         | 2080 Ti    | 6.11 MH/s           | No peer measured                  |
|                         | 3060       | 2.55 MH/s           | No peer measured                  |
|                         | 4060 Ti    | 4.51 MH/s           | No peer measured                  |
| `octopus` / CFX         | W6800      | 35.05 MH/s (62%)    | lolMiner, Hashrate.no RX 6800 [1] |
|                         | 7800 XT    | 55.91 MH/s (77%)    | Hashrate.no [1]                   |
|                         | 7900 XT    | 65.16 MH/s (70%)    | lolMiner, Hashrate.no [1]         |
|                         | 9070 XT    | 68.73 MH/s (84%)    | lolMiner, Hashrate.no [1]         |
|                         | 1080 Ti    | 9.79 MH/s           | WildRig fails on this card        |
|                         | V100       | 15.31 MH/s          | WildRig fails on this card [5]    |
|                         | 2060 SUPER | -                   | DAG over 8 GB                     |
|                         | 2080 Ti    | 43.32 MH/s (126%)   | lolMiner                          |
|                         | 3060       | 24.46 MH/s          | WildRig fails on this card [5]    |
|                         | 4060 Ti    | -                   | DAG over 8 GB                     |
| `xelishashv3` / XEL     | W6800      | 5.35 KH/s (101%)    | BZMiner                           |
|                         | 7800 XT    | 5.50 KH/s (98%)     | BZMiner [2]                       |
|                         | 7900 XT    | 8.96 KH/s (105%)    | BZMiner [2]                       |
|                         | 9070 XT    | 5.02 KH/s (99%)     | BZMiner [2]                       |
|                         | 1080 Ti    | 3.33 KH/s (85%)     | BZMiner [6]                       |
|                         | V100       | 8.03 KH/s (86%)     | BZMiner [6]                       |
|                         | 2060 SUPER | 3.61 KH/s (79%)     | BZMiner [2,5,6]                   |
|                         | 2080 Ti    | 5.52 KH/s           | No peer measured                  |
|                         | 3060       | 4.81 KH/s (70%)     | BZMiner [6]                       |
|                         | 4060 Ti    | 4.17 KH/s (87%)     | BZMiner [2,6]                     |
| `verthash` / VTC        | W6800      | 756.21 KH/s (82%)   | Hashrate.no RX 6800 [1]           |
|                         | 7800 XT    | 853.57 KH/s (95%)   | TeamRedMiner                      |
|                         | 7900 XT    | 1.20 MH/s (96%)     | Hashrate.no [1]                   |
|                         | 9070 XT    | 578.47 KH/s (98%)   | SRBMiner                          |
|                         | 1080 Ti    | 399.57 KH/s         | No peer measured                  |
|                         | V100       | 1.02 MH/s           | No peer measured                  |
|                         | 2060 SUPER | 472.09 KH/s         | No peer measured                  |
|                         | 2080 Ti    | 608.63 KH/s         | No peer measured                  |
|                         | 3060       | 585.72 KH/s         | No peer measured                  |
|                         | 4060 Ti    | 566.99 KH/s         | No peer measured                  |
| `walahash` / WALA       | W6800      | 609.59 MH/s         | No peer measured                  |
|                         | 7800 XT    | 917.56 MH/s (90%)   | SRBMiner                          |
|                         | 7900 XT    | 1.36 GH/s (95%)     | SRBMiner                          |
|                         | 9070 XT    | 1.40 GH/s (98%)     | SRBMiner                          |
|                         | 1080 Ti    | 328.37 MH/s         | No peer measured                  |
|                         | V100       | 859.69 MH/s         | No peer measured                  |
|                         | 2060 SUPER | 501.66 MH/s         | No peer measured                  |
|                         | 2080 Ti    | 1.11 GH/s           | No peer measured                  |
|                         | 3060       | 417.57 MH/s         | No peer measured                  |
|                         | 4060 Ti    | 692.26 MH/s         | No peer measured                  |
| `etchash` / ETC / MO    | W6800      | 50.20 MH/s (99%)    | lolMiner                          |
|                         | 7800 XT    | 61.32 MH/s (95%)    | TeamRedMiner [2,3,4]              |
|                         | 7900 XT    | 81.27 MH/s (104%)   | TeamRedMiner [2,4]                |
|                         | 9070 XT    | 38.23 MH/s (97%)    | BZMiner [2,3]                     |
|                         | 1080 Ti    | 25.20 MH/s (77%)    | BZMiner [2,6]                     |
|                         | V100       | 90.62 MH/s          | No peer measured                  |
|                         | 2060 SUPER | 35.13 MH/s (96%)    | BZMiner [2,6]                     |
|                         | 2080 Ti    | 48.71 MH/s (96%)    | lolMiner                          |
|                         | 3060       | 40.11 MH/s (97%)    | BZMiner [2,6]                     |
|                         | 4060 Ti    | 33.51 MH/s (101%)   | BZMiner [2,5,6]                   |
| `nexapow` / NEXA        | W6800      | 45.06 MH/s (65%)    | lolMiner [4]                      |
|                         | 7800 XT    | 51.00 MH/s (79%)    | lolMiner [2,4]                    |
|                         | 7900 XT    | 71.03 MH/s (84%)    | lolMiner [2]                      |
|                         | 9070 XT    | 60.19 MH/s (64%)    | lolMiner [2]                      |
|                         | 1080 Ti    | 11.96 MH/s          | No tested peer runs on this card  |
|                         | V100       | 44.30 MH/s          | lolMiner fails on this card       |
|                         | 2060 SUPER | 24.63 MH/s (66%)    | BZMiner [2,5,6]                   |
|                         | 2080 Ti    | 50.61 MH/s (43%)    | lolMiner                          |
|                         | 3060       | 36.78 MH/s (70%)    | BZMiner [2,5,6]                   |
|                         | 4060 Ti    | 43.09 MH/s (82%)    | BZMiner [2,5,6]                   |

[1] Published result for the same card model (Hashrate.no verified, minerstat); the W6800 uses the RX 6800's.
[2] Peer measured on another card of the same model.
[3] Peer mined a different DAG or table than MoM.
[4] Peer's own benchmark display, which reads high or low against counted shares.
[5] Measured on a later MoM build than the card's other rows.
[6] Peer ran until a time limit stopped its benchmark.
[7] MoM's Pearl matrix shape was set by hand, or the peer does not report its shape, so the rates may count
different work.

MoM rates are `mom bench` medians of 10-s samples after warm-up with automatic settings; peer rates are each miner's
own benchmark on the same card and OS unless marked.

Test environments, one GPU per process:

| GPU        | Card                                        | OS                         | Driver and runtime                    | MoM worker              | Power limit             | MoM build                                         |
| ---------- | ------------------------------------------- | -------------------------- | ------------------------------------- | ----------------------- | ----------------------- | ------------------------------------------------- |
| W6800      | Radeon Pro W6800, RDNA2 gfx1030, 32 GB      | Ubuntu 26.04               | amdgpu, ROCm 10.1                     | AdaptiveCpp HIP         | 213 W fixed             | master d1c2f06c                                   |
| 7800 XT    | Radeon RX 7800 XT, RDNA3 gfx1101, 16 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default            | master e1ed3275                                   |
| 7900 XT    | Radeon RX 7900 XT, RDNA3 gfx1100, 20 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default            | master e1ed3275                                   |
| 9070 XT    | Radeon RX 9070 XT, RDNA4 gfx1201, 16 GB     | Windows, WSL2 Ubuntu 24.04 | AMD driver, ROCm 7.2, librocdxg 1.2.2 | AdaptiveCpp HIP         | card default            | master e1ed3275                                   |
| 1080 Ti    | GeForce GTX 1080 Ti, Pascal SM 6.1, 11 GB   | Linux                      | NVIDIA 580.178.04                     | AdaptiveCpp CUDA        | card default            | oldnvidia a139f87c or earlier; [5] 421d7265       |
| V100       | Tesla V100-SXM2, Volta SM 7.0, 16 GB        | Linux                      | NVIDIA 550.142                        | AdaptiveCpp CUDA        | 300 W                   | master fafe1fe7; [5] up to b4190c52               |
| 2060 SUPER | GeForce RTX 2060 SUPER, Turing SM 7.5, 8 GB | Linux                      | NVIDIA 580.178, 595                   | AdaptiveCpp CUDA        | card default            | oldnvidia a139f87c or earlier; [5] up to ef08427f |
| 2080 Ti    | GeForce RTX 2080 Ti, Turing SM 7.5, 11 GB   | Linux                      | NVIDIA 580.126.18                     | AdaptiveCpp CUDA        | 300 W                   | master 2f487c3d                                   |
| 3060       | GeForce RTX 3060, Ampere SM 8.6, 12 GB      | Linux                      | NVIDIA 580.178, 595                   | AdaptiveCpp CUDA        | card default; [5] 120 W | oldnvidia a139f87c or earlier; [5] 8737f90b       |
| 4060 Ti    | GeForce RTX 4060 Ti, Ada SM 8.9, 8 GB       | Linux                      | NVIDIA 580.173 to 610.43              | AdaptiveCpp CUDA, DPC++ | card default; [5] 100 W | oldnvidia a139f87c or earlier; [5] up to 21df2fa7 |
