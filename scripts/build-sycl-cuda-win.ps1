# Build the unified sycl.dll (Intel spir64 + NVIDIA nvptx) with the from-source
# intel/llvm clang restored by restore-toolchain-win.ps1, then drop it into build\Release so packaging
# ships it instead of the Intel-only (MSBuild/icx) sycl.dll. The native multicompiler builder
# separately links PearlHash V4 for sm_120a. This Engineering Mode DLL omits that image.
# The ProgPoW JIT locates its module in sycl/kawpow/jit.inc.
param(
  [string]$RepoRoot     = '',
  [string]$ToolchainDir = $env:MOM_DPCPP_DIR,
  [string]$CudaPath     = $env:CUDA_PATH,
  [string]$CudaArch     = "nvidia_gpu_sm_80",   # single low arch; driver JITs PTX forward to the real GPU
  [string]$OutDir       = "build\Release",
  [int]$Jobs            = 0,
  [switch]$PortableOpencl,
  [switch]$RequireCuda
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
if (-not $RepoRoot) {
  # Windows PowerShell 5.1 does not populate $PSScriptRoot while evaluating parameter defaults.
  $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
} else {
  $RepoRoot = (Resolve-Path $RepoRoot).Path
}
Set-Location $RepoRoot
. (Join-Path $RepoRoot 'scripts\windows-incremental-build.ps1')
Initialize-MomBuildEnvironment $RepoRoot
. (Join-Path $RepoRoot 'scripts\import-vcvars.ps1')
. (Join-Path $RepoRoot 'scripts\windows-sycl-sources.ps1')
. (Join-Path $RepoRoot 'scripts\windows-install-helpers.ps1')

$buildJobs = Resolve-MomBuildJobs $Jobs

if (-not $ToolchainDir) { throw "ToolchainDir not set (run restore-toolchain-win.ps1 first, or pass -ToolchainDir)." }
$clang  = Join-Path $ToolchainDir "bin\clang++.exe"
$clangc = Join-Path $ToolchainDir "bin\clang.exe"
$lld    = Join-Path $ToolchainDir "bin\lld-link.exe"
foreach ($compilerTool in @($clang, $clangc, $lld)) {
  if (-not (Test-Path -LiteralPath $compilerTool -PathType Leaf)) {
    throw "Required compiler tool not found at $compilerTool."
  }
}
$withCuda = $false
if ($CudaPath) {
  if (-not (Test-Path -LiteralPath $CudaPath -PathType Container)) {
    throw "CudaPath does not resolve to an existing directory: $CudaPath"
  }
  $CudaPath = (Resolve-Path -LiteralPath $CudaPath).Path
  Assert-MomCudaCompilerSdk $CudaPath
  $withCuda = $true
}
if ($RequireCuda -and -not $withCuda) {
  throw 'CUDA is required, but no usable CudaPath was provided.'
}

# The clang driver links sycl.dll with lld-link + the MSVC CRT/Windows SDK.
Import-MomVcVars64
# oneAPI setvars can leave Clang include overrides behind even after vcvars resets INCLUDE/LIB.
# The selected DPC++ headers must match its import library, not a coinstalled oneAPI runtime.
Remove-Item Env:CPATH, Env:CPLUS_INCLUDE_PATH, Env:C_INCLUDE_PATH -ErrorAction SilentlyContinue
if ($withCuda) {
  $env:CUDA_PATH = (Resolve-Path $CudaPath).Path
  $env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
}
if ($PortableOpencl -and $withCuda) {
  throw 'PortableOpencl is a standards-only SPIR-V build and cannot include a CUDA target.'
}
Write-Host "MOM_BUILD_JOBS = $buildJobs"

$variant = if ($PortableOpencl) { 'portable' } elseif ($withCuda) { 'cuda' } else { 'spir64' }
$obj = Join-Path $RepoRoot "build\.incremental\sycl-dpcpp-$variant"
$dll = Initialize-MomSyclOutput $obj $OutDir
$out = $dll.Out
$publishedOutput = $dll.Published
$buildContext = Initialize-MomIncrementalBuild $obj @($clang, $clangc, $lld, $PSCommandPath,
  (Join-Path $RepoRoot 'scripts\windows-incremental-build.ps1'),
  (Join-Path $RepoRoot 'scripts\windows-install-helpers.ps1')) @($ToolchainDir, $CudaPath, $env:VCToolsInstallDir, $env:WindowsSdkDir)

$inc = "-I" + (Join-Path $RepoRoot "xmrig")
$syclIncludes = @(('-I' + (Join-Path $ToolchainDir 'include\sycl')), ('-I' + (Join-Path $ToolchainDir 'include')))
# SYCL device TU flags (match the Linux dpcpp-combined build) and the host-helper flags.
$F = @("-std=c++20","-O3","-ffp-contract=off","-DNDEBUG","-D_CRT_SECURE_NO_WARNINGS","-DMOM_SYCL_BUILD",
       "-DNOMINMAX","-DWIN32_LEAN_AND_MEAN","-fno-strict-aliasing",$inc) + $syclIncludes
$portableSpirvArgs = @()
if ($PortableOpencl) {
  # Device IR is translated and embedded during this standards-only link.
  $F += @("-DMOM_SYCL_PORTABLE_OPENCL", "-DMOM_NEXAPOW_PORTABLE_FIELD32", "-fno-sycl-rdc", "-fsycl-device-code-split=per_kernel",
          "-fno-sycl-instrument-device-code")
  # SPIR-V 1.3 has core subgroup operations. The pinned CI translator otherwise falls back to
  # SPV_INTEL_subgroups when that extension is enabled, or rejects standard SYCL collectives when
  # it is disabled. Forward each translator option separately: -X consumes exactly one argument.
  $portableSpirvArgs = @(
    "-Xspirv-translator=spir64",
    "--spirv-max-version=1.3",
    "-Xspirv-translator=spir64",
    "--spirv-ext=-SPV_INTEL_memory_access_aliasing,-SPV_INTEL_subgroups,-SPV_KHR_expect_assume,-SPV_KHR_linkonce_odr"
  )
} else {
  $F += "-DMOM_PEARLHASH_HAS_ESIMD"
}
$H = @("-std=c++20","-O3","-DNDEBUG","-D_CRT_SECURE_NO_WARNINGS","-DMOM_SYCL_BUILD","-DNOMINMAX","-DWIN32_LEAN_AND_MEAN",$inc)
$targetList = @("spir64")
$cudaPtxArgs = @()
$withV4 = $false
if ($withCuda) {
  $targetList += $CudaArch
  # Keep the embedded PTX ISA in step with the Linux and release builds: read dpcppCudaPtxFlags from
  # native-gpu-build.js. The pin applies only to the main CUDA compiles and DLL link.
  $global:LASTEXITCODE = $null
  $cudaPtxArgs = @(& node -e 'for (const flag of require(process.argv[1]).dpcppCudaPtxFlags) console.log(flag)' `
    (Join-Path $RepoRoot 'scripts\native-gpu-build.js'))
  if ($global:LASTEXITCODE -ne 0 -or $cudaPtxArgs.Count -eq 0) { throw "Reading the DPC++ CUDA PTX flags failed ($global:LASTEXITCODE)." }
  $F += @("-DMOM_SYCL_HAS_CUDA",
          "-DMOM_OCTOPUS_HAS_SYCL_NATIVE",
          "-DMOM_NEXAPOW_SYCL_NATIVE_FIELD", "-I$env:CUDA_PATH\include")

  # Assert-MomCudaCompilerSdk checks file presence. Older SDKs can still build the normal CUDA worker.
  $cudaHeader = Join-Path $CudaPath 'include\cuda.h'
  $cudaVersion = @(Select-String -LiteralPath $cudaHeader -CaseSensitive -Pattern '^\s*#\s*define\s+CUDA_VERSION\s+([0-9]+)\s*$')
  if ($cudaVersion.Count -ne 1) { throw "Cannot determine CUDA_VERSION from $cudaHeader." }
  $withV4 = [int]$cudaVersion[0].Matches[0].Groups[1].Value -ge 12080
  if (-not $withV4) { Write-Warning 'PearlHash V4 disabled: sm_120a requires CUDA 12.8 or newer.' }
}
$targets = $targetList -join ','

function New-ClangTask {
  param([string]$Exe, [string[]]$ClangArgs, [string]$What)
  $sourceIndex = [Array]::IndexOf($ClangArgs, '-c') + 1
  $objectIndex = [Array]::IndexOf($ClangArgs, '-o') + 1
  New-MomCompileTask $Exe $ClangArgs $ClangArgs[$sourceIndex] $ClangArgs[$objectIndex] $What $buildContext
}

function Complete-ClangJob {
  param([System.Management.Automation.Job]$Job)
  $receiveErrors = @()
  $output = Receive-Job -Job $Job -ErrorAction SilentlyContinue -ErrorVariable receiveErrors
  if ($output) { $output | ForEach-Object { Write-Host $_ } }
  if ($receiveErrors) { $receiveErrors | ForEach-Object { Write-Host $_.ToString() } }
  $ok = $Job.State -eq 'Completed'
  $name = $Job.Name
  $task = $Job | Select-Object -ExpandProperty MomTask
  Remove-Job -Job $Job -Force
  if (-not $ok) { throw "clang failed compiling $name." }
  Complete-MomCompileTask $task
}

function Invoke-ClangTasks {
  param([object[]]$Tasks, [int]$Throttle)
  foreach ($task in @($Tasks | Where-Object { $_.Skip })) { Write-Host "  [cached] $($task.What)" }
  $Tasks = @($Tasks | Where-Object { -not $_.Skip })
  if ($Throttle -le 1) {
    foreach ($task in $Tasks) {
      Write-Host "  [$($task.What)]"
      & $task.Exe @($task.Args)
      if ($LASTEXITCODE -ne 0) { throw "clang failed compiling $($task.What) ($LASTEXITCODE)." }
      Complete-MomCompileTask $task
    }
    return
  }

  $running = @()
  try {
    foreach ($task in $Tasks) {
      while ($running.Count -ge $Throttle) {
        $done = Wait-Job -Job $running -Any
        $doneId = $done.Id
        Complete-ClangJob $done
        $running = @($running | Where-Object { $_.Id -ne $doneId })
      }

      Write-Host "  [start] $($task.What)"
      $taskJson = @{
        Exe = $task.Exe
        Args = @($task.Args)
        What = $task.What
        WorkDir = $RepoRoot
      } | ConvertTo-Json -Compress -Depth 4
      $job = Start-Job -Name $task.What -ScriptBlock {
        param([string]$TaskJson)
        $task = $TaskJson | ConvertFrom-Json
        $clangArgs = @($task.Args | ForEach-Object { [string]$_ })
        Set-Location ([string]$task.WorkDir)
        & ([string]$task.Exe) @clangArgs 2>&1 | ForEach-Object { $_ }
        if ($LASTEXITCODE -ne 0) { throw "clang failed compiling $($task.What) ($LASTEXITCODE)." }
      } -ArgumentList $taskJson
      $job | Add-Member -NotePropertyName MomTask -NotePropertyValue $task
      $running += $job
    }

    while ($running.Count -gt 0) {
      $done = Wait-Job -Job $running -Any
      $doneId = $done.Id
      Complete-ClangJob $done
      $running = @($running | Where-Object { $_.Id -ne $doneId })
    }
  } catch {
    foreach ($job in $running) {
      Stop-Job -Job $job -ErrorAction SilentlyContinue
      Remove-Job -Job $job -Force -ErrorAction SilentlyContinue
    }
    throw
  }
}

# Main SYCL TUs -> spir64 + nvptx. The shared source list names linked objects consistently
# across the DPC++ and AdaptiveCpp builders.
$main = Get-MomWindowsSyclSources
$objs = @()
$compileTasks = @()
foreach ($entry in $main.GetEnumerator()) {
  $s = $entry.Key
  $o = Join-Path $obj "$s.obj"
  $sourceArgs = @()
  if ($withV4 -and $s -eq 'pearlhash') { $sourceArgs += '-DMOM_PEARLHASH_HAS_V4' }
  $compileTasks += New-ClangTask $clang (@("-fsycl","-fsycl-targets=$targets") + $cudaPtxArgs +
    $F + $sourceArgs + @("-c",$entry.Value,"-o",$o)) "$targets $s"
  $objs += $o
}
# Like cxx-combined.sh, isolate the block-scaled MMA from the sm_80 device link and its PTX 8.5 pin.
if ($withV4) {
  $v4Args = @('-fsycl', '-fsycl-targets=nvptx64-nvidia-cuda', '-Xsycl-target-backend=nvptx64-nvidia-cuda',
              '--cuda-gpu-arch=sm_120a', "--cuda-path=$CudaPath")
  $v4Bundle = Join-Path $obj 'pearlhash_v4.bundle.obj'
  $compileTasks += New-ClangTask $clang ($v4Args + $F +
    @('-c','sycl\pearlhash\v4-search.cpp','-o',$v4Bundle)) 'sm_120a pearlhash_v4'
}
# PearlHash ESIMD TU -> spir64 only (ESIMD can't share -fsycl-targets with nvptx; dispatched at runtime).
if (-not $PortableOpencl) {
  $pe = Join-Path $obj "pearlhash_esimd.obj"
  $compileTasks += New-ClangTask $clang (@("-fsycl","-fsycl-targets=spir64") + $F +
    @("-c","sycl\pearlhash\esimd.cpp","-o",$pe)) "spir64 pearlhash_esimd"
  $objs += $pe
}
# Host helpers the sycl target also needs (no -fsycl).
$sha3 = Join-Path $obj "sha3.obj"; $compileTasks += New-ClangTask $clang ($H + @("-c","xmrig\base\crypto\sha3.cpp","-o",$sha3)) "sha3"
$keccak = Join-Path $obj "keccak.obj"; $compileTasks += New-ClangTask $clang ($H + @("-c","xmrig\base\crypto\keccak.cpp","-o",$keccak)) "keccak"
$objs += $sha3, $keccak
$b2b = Join-Path $obj "blake2brx.obj"
$compileTasks += New-ClangTask $clangc @("-O3","-DNDEBUG",$inc,"-c","xmrig\crypto\randomx\blake2\blake2b.c","-o",$b2b) "blake2b.c"
$objs += $b2b
$hoo = Join-Path $obj "hoohash_host.obj"
$compileTasks += New-ClangTask $clangc @("-O2","-fno-fast-math","-ffp-contract=off","-fno-builtin",
  "-DNDEBUG","-D_CRT_SECURE_NO_WARNINGS","-c","sycl\hoohash\host-math.c","-o",$hoo) "hoohash host math"
$objs += $hoo
if (@($compileTasks | Where-Object { -not $_.Skip }).Count -gt 0) {
  Remove-Item -LiteralPath $publishedOutput -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath $out, (Join-Path $obj 'link.json') -Force -ErrorAction SilentlyContinue
}
Invoke-ClangTasks $compileTasks $buildJobs

if ($withV4) {
  # Only the original host code and the separately wrapped image enter the DLL link.
  $v4Image = Join-Path $obj 'pearlhash_v4.image.obj'
  $v4Host = Join-Path $obj 'pearlhash_v4.host.obj'
  $bundler = Join-Path $ToolchainDir 'bin\clang-offload-bundler.exe'
  $v4LinkArgs = $v4Args + @('-O3','-ffp-contract=off','-fsycl-link',$v4Bundle,'-o',$v4Image)
  Invoke-MomIncrementalLink $clang $v4LinkArgs @($v4Bundle) $v4Image "$v4Image.json" $buildContext
  Invoke-MomIncrementalLink $bundler @('-unbundle','-type=o','-targets=host-x86_64-pc-windows-msvc',
    "-input=$v4Bundle","-output=$v4Host") @($v4Bundle) $v4Host "$v4Host.json" $buildContext
  $objs += $v4Host, $v4Image
}

# Link the unified sycl.dll.
Write-Host "  [link] $out"
$linkArgs = @("-fsycl", "-fsycl-targets=$targets") + $cudaPtxArgs + $portableSpirvArgs
if ($PortableOpencl) {
  $linkArgs += @("-fno-sycl-rdc", "-fsycl-device-code-split=per_kernel",
                 "-fno-sycl-instrument-device-code")
}
Invoke-MomIncrementalLink $clang ($linkArgs + @('-shared') + $objs + @('-o', $out)) $objs $out (Join-Path $obj 'link.json') $buildContext
Remove-MomObsoleteCompileOutputs $obj ($objs + $compileTasks.Object)
if (-not (Test-Path $out)) { throw "sycl.dll was not produced at $out." }
if ($dll.PublishSeparate) { Copy-Item -LiteralPath $out -Destination $publishedOutput -Force }
$profile = if ($PortableOpencl) { 'portable OpenCL/Level Zero' } else { $targets }
if ($withV4) { $profile += ' + PearlHash V4 sm_120a' }
Write-Host ("Built unified sycl.dll ({0:N1} MB, $profile)" -f ((Get-Item $out).Length/1MB))
