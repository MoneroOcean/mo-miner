# GPU configuration

Optional GPU controls for users who want more than the defaults, followed by the backend routing
tables that MoM reads at startup. [README.md](README.md) covers installation, GPU selection and
mining.

## GPU selection details

`MOM_GPU_BACKEND` selects the GPU runtime of one MoM process (see
[GPU selection](README.md#gpu-selection)). `intel` never falls back to Intel integrated GPUs; use
`intel_igpu` for them. Generic `opencl` needs a driver that accepts SPIR-V programs; set
`MOM_OPENCL_DEVICE_TYPE=cpu` with `opencl` for the portable CPU path, which lists `cpuN` devices.
`all` selects every backend in the [development and build tools](DEVELOPMENT.md) only.

To select one GPU, add the zero-based `MOM_GPU_INDEX` (0-1023):

```
MOM_GPU_BACKEND=intel MOM_GPU_INDEX=0 ./mom algos
set "MOM_GPU_BACKEND=intel" && set "MOM_GPU_INDEX=0" && .\mom.exe algos
```

First run `algos` without the index to see each numbered GPU and its full hardware name.
For Intel and OpenCL, displayed `gpuN` uses index `N-1`. Intel device numbers stay unchanged when
switching between `intel` and `intel_igpu`, so the list can have gaps. NVIDIA and AMD indices use
their vendor runtime's logical ordering, which need not match displayed `gpuN` names or
`nvidia-smi` rows.
CUDA/HIP renumber an isolated device to `gpu1`; use the selected run's reported name in explicit
`--job.dev` settings. With an inherited CUDA/HIP visibility mask, use a single-device mask and
`MOM_GPU_INDEX=0`, or omit the index and select a reported `--job.dev`. Indexed inherited lists
are rejected rather than widening visibility.

## Per-algorithm GPU backend

Each `algo_params.<algo>.backend` value selects an implementation; `auto` uses the
[Defaults](#defaults) and [Overrides](#overrides) tables below:

| Value         | Meaning                                                          |
| ------------- | ---------------------------------------------------------------- |
| `auto`        | Use the configured choice for the selected GPU (default).        |
| `sycl`        | Use the portable GPU path.                                       |
| `sycl-opencl` | Use the OpenCL driver path.                                      |
| `sycl-l0`     | Use the Intel Level Zero path.                                   |
| `sycl-native` | Use the vendor-tuned GPU path.                                   |
| `native`      | Use the vendor-native path when available; otherwise use `sycl`. |

Status output shows the resolved backend, for example `auto[sycl-native]`. It shows `auto` when
the worker makes the final choice and prints explicit selections directly.

## GPU tuning

Defaults normally need no manual tuning. The short `gpuN*VALUE` form sets an algorithm's primary
control; its expanded form is
`gpuN*[name=value;name=value]`. For example, `gpu1*4194304` and
`gpu1*[intensity=4194304]` are equivalent for KawPow, while
`gpu1*[workgroup=128]` overrides only its workgroup and leaves intensity at its configured or
automatic value. A bare `gpuN` adds no inline tuning overrides; brackets are accepted only in the
starred `*[...]` form.

| Algorithms                                   | `*VALUE` means   | Other fields / limits                                          |
| -------------------------------------------- | ---------------- | -------------------------------------------------------------- |
| `cn/gpu`, `octopus`, `walahash`              | `intensity`      | —                                                              |
| `c30`                                        | `intensity`      | fixed at `1`                                                   |
| `xelishashv3`, `nexapow`, `qpow`, `verthash` | `intensity`      | —                                                              |
| `c29`                                        | `seed_workgroup` | `seed_blocks`                                                  |
| `kawpow`, `firopow`, `evrprogpow`, `meowpow` | `intensity`      | `workgroup`, `dag_workgroup`, `dag_chunk`                      |
| `progpowz`, `progpow`                        | `intensity`      | `workgroup`, `dag_workgroup`, `dag_chunk`                      |
| `etchash`                                    | `intensity`      | `dag_workgroup`, `dag_chunk`                                   |
| `autolykos2`                                 | `intensity`      | `workgroup`, `prehash_workgroup`, `table_chunk`, `search_mode` |
| `fishhash`, `karlsenhashv2`                  | `intensity`      | `workgroup`, `search_mode`                                     |
| `hoohash`                                    | `intensity`      | `workgroup`                                                    |
| `pearlhash`                                  | `m`              | `n`, `k`, `rank`, `cache_block`, `tile`                        |
| `equihash192_7`, `zhash`                     | `intensity`      | fixed at `1`                                                   |
| `zelhash`                                    | `slots`          | —                                                              |
| `beamhash3`                                  | `workgroup`      | `compact_workgroup`, `scatter_workgroup`, `layout`             |

Fields may be supplied inline or in the optional `algo_params.<algo>.tuning` object; inline values
take precedence. `search_mode` accepts
`auto`, `scalar`, or `cooperative`; `layout` accepts `auto`, `compact`, or `full`. Pearl's `tile`
accepts `auto`, `1x1`, `2x2`, `2x4`, `4x2`, `4x4`, or `8x2`; the setting applies to the portable
kernel on AMD GPUs without a native route, such as Navi 10.
On AMD, PearlHash V3, Octopus and WalaHash can use gfx12 or gfx11 WMMA. Other routes include
packed int8 dot products and portable kernels. WalaHash uses packed 4-bit products on supported
targets, including the fused gfx1030 path. Other secondary fields affect only implementations
that expose the corresponding launch control.

PearlHash certificate V4 (FP8) ignores the V3 tuning fields. Its fixed 4096×589824×6144 shape
at rank 32 uses about 3.63 GiB of device buffers plus runtime overhead. V4 requires NVIDIA SM 12.0
and a DPC++ worker built with the separate `sm_120a` search. Unsupported threads wait for V3.

For an optional empirical pass, add `--gpu_tune 1` to the first `mine` command together with
`--save_config config.json`. It can take hours, especially for algorithms with large datasets.

The object form is useful for a saved configuration, while the inline form can override one worker:

```
{
  "algo_params": {"kawpow": {"dev": "gpu1", "backend": "auto", "tuning": {"workgroup": 256}}}
}
```

Repeated entries run independent workers on one GPU:

```
gpu1*[intensity=2097152],gpu1*[intensity=4194304]
gpu1*[workgroup=256]^2
```

## Environment variables

User-settable variables read by the shipped miner:

| Variable                     | Effect                                                         |
| ---------------------------- | -------------------------------------------------------------- |
| `MOM_GPU_BACKEND`            | GPU runtime: `intel`, `intel_igpu`, `nvidia`, `amd`, `opencl`. |
| `MOM_GPU_INDEX`              | Zero-based GPU within the selected backend (0-1023).           |
| `MOM_OPENCL_DEVICE_TYPE`     | `gpu` or `cpu`; `cpu` selects the portable OpenCL CPU path.    |
| `MOM_VERTHASH_DATA`          | Path of `verthash.dat` instead of the current directory.       |
| `MOM_JIT_CACHE_DIR`          | Directory for the compiled GPU-kernel cache.                   |
| `MOM_SKIP_MSR`               | `1` disables CPU MSR tuning (Linux).                           |
| `MOM_DEBUG_STARTUP`          | Any value prints worker startup trace lines to stderr.         |
| `MOM_COMMAND`                | Command name shown in `--help` output.                         |
| `MOM_PEARLHASH_LOGIN`        | Forces the pearlpool.cloud login dialect for CLI mining.       |

Other `MOM_*` variables are internal build, CI or test settings; do not set them for mining.

The tables below supply defaults to `compiler-policy.js`. NVIDIA devices below SM 8.0 or with
unknown capability use `acpp-cuda`. They use portable SYCL for `cn/gpu` and `nexapow`, for
`walahash` and `pearlhash` below SM 6.1, and for `octopus` below SM 7.0 except SM 6.1.
The remaining legacy PearlHash and Octopus routes use `sycl-native`. On Linux, when all detected
NVIDIA GPUs are SM 8.0 or newer and any is SM 8.6 or 8.9, each PearlHash worker resolves `auto`
on its device. The measured 12 GB RTX 3060 and 8 GB RTX 4060 Ti V3 profiles use `sycl-native` at
K=16384. The other profiles retain native selection and fallback. Changing the paired geometry
can restore the default K=8192. An explicit K, including one saved in a device entry, takes
precedence over discovery and remains subject to the normal shape limits.

SM 8.6 also selects
`acpp-cuda` for `equihash192_7` on both platforms. The entire ProgPoW family uses `acpp-cuda`
on every NVIDIA GPU. AdaptiveCpp workers for these algorithms skip persistent cache writes by
default because each period generates a different program.

## Compiler artifacts

| Key          | Linux worker addon    | Windows worker addon  |
| ------------ | --------------------- | --------------------- |
| oneapi       | oneapi/mom.node       | oneapi/mom.node       |
| dpcpp        | dpcpp/mom.node        | dpcpp/mom.node        |
| dpcpp-opencl | dpcpp-opencl/mom.node | dpcpp-opencl/mom.node |
| acpp-cuda    | acpp-cuda/mom.node    | acpp-cuda/mom.node    |
| acpp-hip     | acpp-hip/mom.node     | acpp-hip/mom.node     |

## Defaults

| OS      | GPU        | Compiler     | Backend     | PearlHash MxNxK/rank   |
| ------- | ---------- | ------------ | ----------- | ---------------------- |
| Linux   | Intel      | oneapi       | sycl        | 131072x131072x2048/128 |
| Windows | Intel      | oneapi       | sycl        | 131072x131072x2048/128 |
| Linux   | Intel_iGPU | dpcpp-opencl | sycl        | —                      |
| Windows | Intel_iGPU | dpcpp-opencl | sycl        | —                      |
| Linux   | NVIDIA     | dpcpp        | sycl        | 131072x524288x8192/128 |
| Windows | NVIDIA     | dpcpp        | sycl        | 131072x524288x8192/128 |
| Linux   | AMD        | acpp-hip     | sycl        | 131072x131072x2048/128 |
| Windows | AMD        | acpp-hip     | sycl        | 131072x131072x2048/128 |
| Linux   | OpenCL     | dpcpp-opencl | sycl-opencl | —                      |
| Windows | OpenCL     | dpcpp-opencl | sycl-opencl | —                      |

## Overrides

| Algorithm     | OS      | GPU    | Compiler  | Backend     |
| ------------- | ------- | ------ | --------- | ----------- |
| cn/gpu        | Linux   | Intel  | —         | sycl-opencl |
| kawpow        | Linux   | Intel  | —         | sycl-native |
| firopow       | Linux   | Intel  | —         | sycl-native |
| evrprogpow    | Linux   | Intel  | —         | sycl-native |
| meowpow       | Linux   | Intel  | —         | sycl-native |
| progpowz      | Linux   | Intel  | —         | sycl-native |
| progpow       | Linux   | Intel  | —         | sycl-native |
| octopus       | Linux   | Intel  | —         | sycl-native |
| walahash      | Linux   | Intel  | —         | sycl-native |
| xelishashv3   | Linux   | Intel  | —         | sycl-native |
| zelhash       | Linux   | Intel  | —         | sycl-native |
| pearlhash     | Linux   | Intel  | —         | sycl-native |
| beamhash3     | Linux   | Intel  | —         | sycl-native |
| cn/gpu        | Windows | Intel  | —         | sycl-opencl |
| kawpow        | Windows | Intel  | —         | sycl-native |
| firopow       | Windows | Intel  | —         | sycl-native |
| evrprogpow    | Windows | Intel  | —         | sycl-native |
| meowpow       | Windows | Intel  | —         | sycl-native |
| progpowz      | Windows | Intel  | —         | sycl-native |
| progpow       | Windows | Intel  | —         | sycl-native |
| octopus       | Windows | Intel  | —         | sycl-native |
| walahash      | Windows | Intel  | —         | sycl-native |
| xelishashv3   | Windows | Intel  | —         | sycl-native |
| zelhash       | Windows | Intel  | —         | sycl-native |
| pearlhash     | Windows | Intel  | —         | sycl-native |
| beamhash3     | Windows | Intel  | —         | sycl-native |
| cn/gpu        | Linux   | NVIDIA | —         | sycl-native |
| kawpow        | Linux   | NVIDIA | acpp-cuda | sycl-native |
| firopow       | Linux   | NVIDIA | acpp-cuda | sycl-native |
| evrprogpow    | Linux   | NVIDIA | acpp-cuda | sycl-native |
| meowpow       | Linux   | NVIDIA | acpp-cuda | sycl-native |
| progpowz      | Linux   | NVIDIA | acpp-cuda | sycl-native |
| progpow       | Linux   | NVIDIA | acpp-cuda | sycl-native |
| nexapow       | Linux   | NVIDIA | —         | sycl-native |
| c30           | Linux   | NVIDIA | acpp-cuda | —           |
| etchash       | Linux   | NVIDIA | —         | sycl-native |
| octopus       | Linux   | NVIDIA | —         | sycl-native |
| autolykos2    | Linux   | NVIDIA | acpp-cuda | sycl-native |
| fishhash      | Linux   | NVIDIA | acpp-cuda | sycl-native |
| karlsenhashv2 | Linux   | NVIDIA | acpp-cuda | sycl-native |
| walahash      | Linux   | NVIDIA | —         | sycl-native |
| xelishashv3   | Linux   | NVIDIA | —         | sycl-native |
| zelhash       | Linux   | NVIDIA | —         | sycl-native |
| zhash         | Linux   | NVIDIA | acpp-cuda | —           |
| pearlhash     | Linux   | NVIDIA | —         | native      |
| beamhash3     | Linux   | NVIDIA | —         | sycl-native |
| verthash      | Linux   | NVIDIA | —         | sycl-native |
| cn/gpu        | Windows | NVIDIA | —         | sycl-native |
| kawpow        | Windows | NVIDIA | acpp-cuda | sycl-native |
| firopow       | Windows | NVIDIA | acpp-cuda | sycl-native |
| evrprogpow    | Windows | NVIDIA | acpp-cuda | sycl-native |
| meowpow       | Windows | NVIDIA | acpp-cuda | sycl-native |
| progpowz      | Windows | NVIDIA | acpp-cuda | sycl-native |
| progpow       | Windows | NVIDIA | acpp-cuda | sycl-native |
| nexapow       | Windows | NVIDIA | —         | sycl-native |
| c30           | Windows | NVIDIA | acpp-cuda | —           |
| etchash       | Windows | NVIDIA | —         | sycl-native |
| octopus       | Windows | NVIDIA | —         | sycl-native |
| autolykos2    | Windows | NVIDIA | acpp-cuda | sycl-native |
| fishhash      | Windows | NVIDIA | acpp-cuda | sycl-native |
| karlsenhashv2 | Windows | NVIDIA | —         | sycl-native |
| walahash      | Windows | NVIDIA | —         | sycl-native |
| xelishashv3   | Windows | NVIDIA | —         | sycl-native |
| zelhash       | Windows | NVIDIA | —         | sycl-native |
| zhash         | Windows | NVIDIA | acpp-cuda | —           |
| pearlhash     | Windows | NVIDIA | —         | native      |
| beamhash3     | Windows | NVIDIA | —         | sycl-native |
| verthash      | Windows | NVIDIA | —         | sycl-native |
| kawpow        | Linux   | AMD    | —         | sycl-native |
| firopow       | Linux   | AMD    | —         | sycl-native |
| evrprogpow    | Linux   | AMD    | —         | sycl-native |
| meowpow       | Linux   | AMD    | —         | sycl-native |
| progpowz      | Linux   | AMD    | —         | sycl-native |
| progpow       | Linux   | AMD    | —         | sycl-native |
| octopus       | Linux   | AMD    | —         | sycl-native |
| autolykos2    | Linux   | AMD    | —         | sycl-native |
| walahash      | Linux   | AMD    | —         | sycl-native |
| zelhash       | Linux   | AMD    | —         | sycl-native |
| pearlhash     | Linux   | AMD    | —         | native      |
| beamhash3     | Linux   | AMD    | —         | sycl-native |
| kawpow        | Windows | AMD    | —         | sycl-native |
| firopow       | Windows | AMD    | —         | sycl-native |
| evrprogpow    | Windows | AMD    | —         | sycl-native |
| meowpow       | Windows | AMD    | —         | sycl-native |
| progpowz      | Windows | AMD    | —         | sycl-native |
| progpow       | Windows | AMD    | —         | sycl-native |
| octopus       | Windows | AMD    | —         | sycl-native |
| autolykos2    | Windows | AMD    | —         | sycl-native |
| walahash      | Windows | AMD    | —         | sycl-native |
| zelhash       | Windows | AMD    | —         | sycl-native |
| pearlhash     | Windows | AMD    | —         | native      |
| beamhash3     | Windows | AMD    | —         | sycl-native |

Legend: `—` means inherit the default in the matching Defaults row.
Pearl profiles are fallbacks; native discovery supplies device-specific tuning.

Intel selects discrete GPUs (`MOM_GPU_BACKEND=intel`); Intel_iGPU selects integrated GPUs
(`MOM_GPU_BACKEND=intel_igpu`). Table names are case-insensitive forms of the `MOM_GPU_BACKEND`
values described under [GPU selection details](#gpu-selection-details).
