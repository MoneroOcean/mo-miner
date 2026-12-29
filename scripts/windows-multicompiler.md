# Windows multi-compiler development image

This page covers the Windows VM workflow for Engineering Mode workers, not the standalone release;
see [DEVELOPMENT.md](../DEVELOPMENT.md) for `npm run build:release`. The Windows development environment is `win-mom-dev-base.qcow2`, a child of the
host's GPU-driver base. Recreate it from the repository root with:

```bash
~/win/run.sh --rebuild-dev scripts/install-dev.bat -- -Component all -Jobs 8
```

The host helper creates a temporary child of the GPU-driver layer, runs the
explicitly supplied repository installer, validates the overlay, then atomically
replaces the development base. It remains a QCOW2 child so the Windows, OS, and
GPU-driver storage is shared.
The host VM helper owns only Windows installation, policy, drivers, passthrough,
and layer lifecycle. Miner/compiler provisioning stays in this repository.

The safe ordinary default is `GPU_GROUP=intel`. Set
`GPU_GROUP=intel|arc|nvidia|amd` for a single cold-present vendor; `arc` is an alias for `intel`.
For provisioning,
builds, cleanup, and other work that does not execute GPU code, use
`GPU_GROUP=none` and the VM's virtio display. `GPU_GROUP=discrete` passes the NVIDIA and AMD
cards through together for mixed-vendor tests. `GPU_GROUP=all`
remains an explicit diagnostic mode rather than the default.

The host helper owns the awkward hardware details: dGPUs live on a private desktop seat, passthrough
uses `managed=no`, and the all-GPU boot temporarily presents the NVIDIA card with an 8 GiB BAR1 so
Arc BAR2 plus the other 64-bit BARs fit OVMF's resource layout. VRAM remains 16 GiB and BAR1 returns
to 16 GiB before the Linux NVIDIA driver is rebound. A health gate checks each selected GPU before
it uploads or executes source.

| Compiler family       | Installed path                               | Runtime use                                                  |
| --------------------- | -------------------------------------------- | ------------------------------------------------------------ |
| Intel oneAPI 2026     | `C:\Program Files (x86)\Intel\oneAPI`        | Intel Level Zero default                                     |
| Open-source DPC++     | `C:\Tools\dpcpp`                             | NVIDIA CUDA default; Intel Level Zero comparison/fallback    |
| AdaptiveCpp CUDA      | `C:\Tools\acpp-cuda`                         | NVIDIA algorithm overrides                                   |
| AdaptiveCpp HIP       | `C:\Tools\acpp-amd`                          | AMD default                                                  |

`C:\Tools\mom-toolchains.txt` records the installed paths. The AdaptiveCpp HIP tree is a pinned build
with `rt-backend-hip.dll` and generic AMDGPU libkernel bitcode.

Build every miner worker in one command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File `
  scripts/build-windows-multicompiler.ps1
```

The default `-Backend all` builds every worker once. Options narrow an isolated source run:

| Option      | Values                                                  | Effect                                               |
| ----------- | ------------------------------------------------------- | ---------------------------------------------------- |
| `-Backend`  | `all`, `intel`, `intel_igpu`, `nvidia`, `amd`, `opencl` | Select the vendor group to build                     |
| `-Compiler` | `all`, `oneapi`, `dpcpp`, `portable`, `adaptivecpp`     | Select one compiler family (see below)               |
| `-Scope`    | `all`, `cpu`, `portable`                                | Build only the CPU addon or only the portable worker |

`-Compiler` must be available for the backend: `intel` accepts `oneapi`, `dpcpp` and `portable`;
`nvidia` accepts `dpcpp`, `portable` and `adaptivecpp`; `amd` accepts `portable` and `adaptivecpp`;
`intel_igpu` and `opencl` accept only `portable`. `-Scope cpu|portable` cannot be combined with a
targeted `-Backend` or `-Compiler`. Intel emits oneAPI and open-source DPC++ SPIR-V workers; NVIDIA
emits the combined SPIR-V/NVPTX DPC++ worker plus AdaptiveCpp CUDA; AMD emits AdaptiveCpp HIP;
`intel_igpu` and `opencl` (for example `-Backend opencl`) use the standards-only portable DPC++ OpenCL worker. The local helper
derives the narrow choice from a single-vendor `GPU_GROUP`, sets `MOM_NATIVE_DIR` to the isolated
worker tree, and skips its automatic prebuild when the requested PowerShell command already manages
the build or tests.

The output is deliberately isolated:

```text
build\win\compilers\
  oneapi\       mom.node, sycl.dll, oneAPI runtime closure
  dpcpp\        mom.node, sycl.dll, DPC++ Level Zero/CUDA runtime
  dpcpp-opencl\ mom.node, sycl.dll, standards-only DPC++ OpenCL runtime
  acpp-cuda\    mom.node, sycl.dll, CUDA + required OMP host plugins, bitcode, relocatable opt/llc
  acpp-hip\     mom.node, sycl.dll, HIP + required OMP host plugins, device bitcode, ROCm opt/llc
```

The routing in [GPU-CONFIG.md](../GPU-CONFIG.md) selects each worker before it is spawned, so
incompatible `sycl9.dll`/AdaptiveCpp runtimes never enter the same process.
Set `MOM_GPU_BACKEND=intel|intel_igpu|nvidia|amd|opencl` on a mixed-vendor host.
`intel` selects discrete Intel GPUs; `intel_igpu` uses the portable worker for integrated GPUs.

For a fresh machine, `scripts\install-dev.bat -Component all` installs the common build tools, Node,
oneAPI, the CPU OpenCL runtime, CUDA/HIP compiler SDKs, open DPC++, both AdaptiveCpp trees and the
native Perl build prerequisite without touching GPU display drivers. The installer has no usage
output: its components are `base`, `node`, `oneapi`, `opencl-cpu`, `cuda`, `hip`, `dpcpp`,
`acpp-cuda`, `acpp-hip` and `perl` (comma-separated or repeated; see the `param` block and
`$valid` list in `scripts/install-dev.ps1`). `-Component dpcpp`, `acpp-cuda`, or `acpp-hip`
provides the same narrow staging used by CI.
CI caches the source-built AdaptiveCpp trees; DPC++ is restored from its SHA256-pinned release asset.
