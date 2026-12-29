"use strict";

const { test, assert, fs, path, spawnSync, repo, assertFields, assertMatches, assertRows, mkdir, tempDir,
  testThrows, trySymlink, writeFile, writeFiles: writeTree } = require("./common/host-test");
const { windows, scriptPath, readScript, makeDriver, copyBuildScripts, assertBefore, assertFiles, assertNoStaging,
  windowsTest, psCommand } = require("./common/logic-win-scripts");
const { psQuote, runPowerShell, runPowerShellOk, extractBlock } = require("./common/local-native-windows");

test.describe("Windows script safety", { concurrency: false }, () => {

  const pwsh = windows ? "pwsh.exe" : "pwsh";
  const hasPwsh = spawnSync(pwsh, [ "-NoProfile", "-NonInteractive", "-Command", "exit 0" ], {
    encoding: "utf8", windowsHide: true, timeout: 30000,
  }).status === 0;
  const DPCPP_ASSET = "dpcpp-cuda-win-v7.1.1.tar.gz";
  const DPCPP_RELEASE = "https://github.com/MoneroOcean/mo-miner/releases/download/toolchain-win-dpcpp-cuda";
  const DPCPP_SHA256 = "8e5e9de06ed46c5e28aac4c574811a68f0a85dbb1cb65508187b0b8cf2e573cb";
  const PRIOR_DPCPP_SHA256 = "7a61b81cc15484656c80d3927dfc890d14d98689d64f05e3b88f5b45a1e4bb34";
  const MATCHED_DPCPP_SHA256 = "81b116580a84ac29221c459ffa354045fae69d95338a8c1db70b76d16be7e472";
  const NVML_FILES = [ "include/nvml.h", "lib/x64/nvml.lib" ];
  const CUDA_WITHOUT_NVML = [
    "bin/nvcc.exe", "bin/ptxas.exe", "nvvm/libdevice/libdevice.10.bc",
    "include/cuda.h", "include/cuda_runtime.h", "include/nvrtc.h",
    "lib/x64/cuda.lib", "lib/x64/cudart_static.lib", "lib/x64/nvrtc.lib",
  ];
  const DPCPP_BIN_FILES = [
    "clang++.exe", "clang.exe", "lld-link.exe", "sycl-post-link.exe", "llvm-spirv.exe",
    "llvm-link.exe", "clang-linker-wrapper.exe", "clang-offload-wrapper.exe", "sycl9.dll",
    "sycl-jit.dll", "ur_win_proxy_loader.dll", "ur_loader.dll", "ur_adapter_cuda.dll",
    "ur_adapter_opencl.dll", "ur_adapter_level_zero_v2.dll",
  ];

  const useFixture = t => tempDir(t, "mom-windows-script-safety-");
  const writeFiles = (root, entries, defaultContent = "fixture") => writeTree(root, entries, defaultContent);
  const readSource = name => readScript(name).replace(/\r\n/g, "\n");
  const extractMsbuildBlock = () => extractBlock(scriptPath("build-windows.ps1"),
    "$msbuildCapturePreference = ", "\nNew-Item -ItemType Directory -Force build\\Release",
    "MSBuild publication boundary is missing");
  const msbuildTest = (name, run) => windowsTest("Windows MSBuild " + name, root => run(extractMsbuildBlock(), root));
  const build = readSource("build-windows-multicompiler.ps1");

  function assertPsFails(driver, args, pattern, sentinelPath) {
    const result = runPowerShell(driver, args);
    const output = result.stdout + result.stderr;
    assert.notEqual(result.status, 0, output);
    assertMatches(output, Array.isArray(pattern) ? pattern : [ pattern ]);
    if (sentinelPath) { assertSentinel(sentinelPath); }
    return output;
  }

  function directorySentinel(name, contents) {
    return (dir, ...entries) => writeFiles(dir, [ ...entries, [ name, contents ]])[name];
  }

  const writeSentinel = directorySentinel("do-not-delete.txt", "sentinel");

  function assertSentinel(file, label = file) {
    assert.equal(fs.readFileSync(file, "utf8"), "sentinel", label);
  }

  // Exercise both a direct link and a linked parent, keeping each target's sentinel independent.
  function assertJunctionRejections(t, fixture, { linkName, childName, check, diagOnly = false }) {
    for (const [ kind, name, targetName, child ] of [
      [ "junction", linkName, "target", "" ],
      [ "parent junction", "parent-junction", "parent-target", childName ],
    ]) {
      const link = path.join(fixture, name), target = path.join(fixture, targetName);
      const sentinel = writeSentinel(target);
      if (!trySymlink(link, target, "junction")) {
        if (!diagOnly) { return t.skip(`${kind} creation is unavailable`); }
        t.diagnostic(`${kind} creation is unavailable`);
        continue;
      }
      check(path.join(link, child), kind);
      assertSentinel(sentinel, `${kind} target changed`);
    }
  }

  const missingNvml = [ /include\\nvml\.h/, /lib\\x64\\nvml\.lib/ ];
  const makeIncompleteCuda = root => writeFiles(root, CUDA_WITHOUT_NVML);
  const cudaInstaller = () => extractBlock(scriptPath("install-dev.ps1"), "function Install-Cuda {",
    "\nfunction Test-Dpcpp", "Install-Cuda boundary is missing");
  const writeDpcpp = (root, omit) => writeFiles(path.join(root, "bin"), DPCPP_BIN_FILES.filter(file => file !== omit));

  function requireCuda(fixture, cuda, error) {
    const toolchain = path.join(fixture, "toolchain");
    writeFiles(toolchain, [ "bin/clang++.exe", "bin/clang.exe", "bin/lld-link.exe" ]);
    assertPsFails(scriptPath("build-sycl-cuda-win.ps1"),
      [ "-ToolchainDir", toolchain, "-CudaPath", cuda, "-RequireCuda" ], error);
  }

  test("the CI retry wrapper validates limits before launching its command", { skip: !hasPwsh }, () => {
    const retry = scriptPath("ci", "retry.ps1");
    for (const [ minutes, attempts ] of [[ "1", "1" ], [ "0", "1" ], [ "1", "0" ], [ "1", "-2" ]]) {
      const valid = minutes === "1" && attempts === "1";
      const result = spawnSync(pwsh, [ "-NoProfile", "-File", retry, "-Minutes", String(minutes), "-Attempts",
        String(attempts), "--", process.execPath, "-e", "console.log(12345)" ], { encoding: "utf8", timeout: 30000 });
      assert.equal(result.status, valid ? 0 : 1, result.stderr);
      assert.equal(result.stdout.trim(), valid ? "12345" : "");
      if (!valid) { assert.match(result.stderr, /must be positive/); }
    }
  });

  windowsTest("Windows worker builds share strict job-count resolution", fixture => {
    const driver = makeDriver(fixture, String.raw`
param([string]$Helpers)
$ErrorActionPreference = 'Stop'
. $Helpers
Remove-Item Env:MOM_BUILD_JOBS -ErrorAction SilentlyContinue
if ((Resolve-MomBuildJobs) -ne [Environment]::ProcessorCount -or (Resolve-MomBuildJobs -Default 8) -ne 8) { throw 'Default worker count changed' }
$env:MOM_BUILD_JOBS = '3'
if ((Resolve-MomBuildJobs) -ne 3 -or (Resolve-MomBuildJobs 2) -ne 2) { throw 'Worker override changed' }
foreach ($value in @('0', '-2', ' 2', 'two', '99999999999')) {
  $env:MOM_BUILD_JOBS = $value
  try { Resolve-MomBuildJobs; throw 'Accepted invalid worker count' }
  catch { if ($_.Exception.Message -notlike 'MOM_BUILD_JOBS must be a positive integer in decimal notation*') { throw } }
}
`);
    runPowerShellOk(driver, [ scriptPath("windows-install-helpers.ps1") ]);
  });

  test("oneAPI installer pins Windows PowerShell and its built-in module path", () => {
    const source = readSource("install-oneapi.bat");
    const setupEnd = source.indexOf('\nif "%PACKAGE%"');
    assert(setupEnd > 0, "oneAPI installer setup boundary is missing");
    const setup = source.slice(0, setupEnd);
    assert.match(setup, /set "WINDOWS_POWERSHELL=%SystemRoot%\\System32\\WindowsPowerShell\\v1\.0\\powershell\.exe"/i);
    assert.match(setup, /set "PSModulePath=%SystemRoot%\\System32\\WindowsPowerShell\\v1\.0\\Modules"/i);
    assert.match(source, /pushd "%SystemRoot%\\System32\\WindowsPowerShell\\v1\.0"\nif errorlevel 1/);
    assert.equal((source.match(/in \('\.\\powershell\.exe -NoProfile/g) || []).length, 2);
    assert.equal((source.match(/%WINDOWS_POWERSHELL%" -NoProfile/g) || []).length, 2);
    assert.match(source, /if not defined RUN_ID \([\s\S]*?popd\n {2}exit \/b 1\n\)/);
    const resolver = extractBlock(scriptPath("install-oneapi.bat"), 'for /f "delims=" %%U',
      'set "URL=%RESOLVED_URL%"', "oneAPI resolver boundary is missing");
    assert.match(resolver, /\npopd\nif not defined RESOLVED_URL goto cleanup\n$/);
    assert.match(source, /set "URL=%RESOLVED_URL%"\n\ncurl\.exe/);
    assert.equal((source.match(/Get-AuthenticodeSignature/g) || []).length, 2);
    assert.equal((source.match(/\$s\.Status -ne 'Valid'/g) || []).length, 2);
  });

  windowsTest("oneAPI setup child loads Authenticode under a poisoned parent module path", fixture => {
    const installer = readSource("install-oneapi.bat");
    const guidEnd = installer.indexOf("\nif not defined RUN_ID");
    assert(guidEnd > 0, "oneAPI installer GUID boundary is missing");
    const resolverInvocation = installer.split("\n").find(line =>
      line.includes("%%U") && line.includes("resolve-oneapi-url.ps1"));
    assert(resolverInvocation, "oneAPI resolver invocation is missing");
    writeFiles(fixture, [
      [ "resolve-probe.ps1", [
        "param([string]$Url, [string]$Package)",
        "if ($Url -ne 'fixture URL with spaces & channel=one (test)' -or $Package -ne 'fixture package') { exit 9 }",
        "Write-Output 'FIXTURE_RESOLVE_OK'",
      ].join("\n") ],
      [ "authenticode-probe.bat", [
        installer.slice(0, guidEnd),
        "if not defined RUN_ID (", "  popd", "  exit /b 1", ")",
        "echo ONEAPI_RUN_ID=%RUN_ID%",
        'set "URL=fixture URL with spaces & channel=one (test)"',
        'set "PACKAGE=fixture package"',
        'set "RESOLVED_URL="',
        resolverInvocation.replace("resolve-oneapi-url.ps1", "resolve-probe.ps1"),
        "popd",
        'if not "%RESOLVED_URL%"=="FIXTURE_RESOLVE_OK" exit /b 2',
        "echo ONEAPI_RESOLVER_OK",
        '"%WINDOWS_POWERSHELL%" -NoProfile -Command "$s=Get-AuthenticodeSignature -LiteralPath (Join-Path $PSHOME \'powershell.exe\'); if($s.Status -ne \'Valid\'){Write-Error (\'Authenticode verification failed: \'+$s.Status); exit 1}; Write-Output \'WINDOWS_PS_SIGNATURE_VALID\'"',
        "exit /b %ERRORLEVEL%",
      ].join("\n") ],
    ]);
    const probe = path.join(fixture, "authenticode-probe.bat");

    const systemRoot = process.env["SystemRoot"] || process.env["WINDIR"] || "C:\\Windows";
    const shell = hasPwsh ? pwsh : path.join(systemRoot, "System32/WindowsPowerShell/v1.0/powershell.exe");
    const poisonedModulePath = hasPwsh ? path.join(psCommand("$PSHOME", {}, pwsh).trim(), "Modules")
      : mkdir(path.join(fixture, "empty-module-path"));
    assert(fs.existsSync(poisonedModulePath), "PowerShell module directory is missing");
    const command = "& $env:MOM_TEST_ONEAPI_DRIVER 'fixture URL with spaces & channel=one (test)' " +
      "'fixture components' 'fixture package'; exit $LASTEXITCODE";
    const env = { ...process.env, PSModulePath: poisonedModulePath, MOM_TEST_ONEAPI_DRIVER: probe };
    assertMatches(psCommand(command, { env }, shell), [
      /ONEAPI_RUN_ID=[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}/i, /ONEAPI_RESOLVER_OK/, /WINDOWS_PS_SIGNATURE_VALID/,
    ]);
  });

  const nativeExit = code => code === null ? "" :
    `& (Join-Path $PSHOME 'powershell.exe') -NoProfile -NonInteractive -Command 'exit ${code}'`;

  // Keep local LASTEXITCODE shadows in the same function as the production block under test.
  function runNested(fixture, body, setup = []) {
    const driver = makeDriver(fixture, [
      "$ErrorActionPreference = 'Stop'", ...setup,
      "function Invoke-Nested {", ...body, "}", "Invoke-Nested", "exit 0",
    ].join("\n"));
    return JSON.parse(runPowerShellOk(driver).trim());
  }

  for (const code of [ 0, 17 ]) {
    windowsTest(`Windows native exit status updates global scope despite a local null shadow: ${code}`, fixture => {
      const receipt = runNested(fixture, [
        "$LASTEXITCODE = $null",
        nativeExit(code),
        "[pscustomobject]@{ localShadowIsNull = ($null -eq $LASTEXITCODE); nativeExitCode = $global:LASTEXITCODE } | " +
          "ConvertTo-Json -Compress",
      ], [ "$global:LASTEXITCODE = 99" ]);
      assertFields(receipt, { localShadowIsNull: true, nativeExitCode: code });
    });
  }

  for (const shadow of [ "0", "$null" ]) {
    for (const code of [ 0, 17, null ]) {
      msbuildTest(`native status ignores local shadow ${shadow} with exit ${code}`, (block, fixture) => {
        const run = body => runNested(fixture, [
          `$LASTEXITCODE = ${shadow}`,
          "$global:LASTEXITCODE = 0; $msbuild = 'Invoke-FixtureMSBuild'; $buildJobs = 1",
          "$rejected = $false",
          "try {", body, "} catch { $rejected = $true }",
          "[pscustomobject]@{ rejected = $rejected } | ConvertTo-Json -Compress",
        ], [
          `function Invoke-FixtureMSBuild { ${nativeExit(code)} }`,
          "function Write-Host { $global:LASTEXITCODE = 0 }",
        ]).rejected;
        assert.equal(run(block), code !== 0);
        const before = block.replace("$msbuildExitCode = $global:LASTEXITCODE", "$msbuildExitCode = $LASTEXITCODE");
        assert.notEqual(before, block);
        if (shadow === "$null" && code === 0) { assert.equal(run(before), true); }
        if (shadow === "0" && code !== 0) { assert.equal(run(before), false); }
      });
    }
  }

  // Run the real publication block and its negative control against the same fake MSBuild command.
  function msbuildPublicationRunner(fixture, command, beforeBuild = []) {
    const setup = [
      "$ErrorActionPreference = 'Stop'",
      "$msbuild = 'Invoke-FixtureMSBuild'",
      "$buildJobs = 1",
      "function Invoke-FixtureMSBuild {", ...command, "}", ...beforeBuild,
    ];
    return (body, accepted) => {
      const driver = makeDriver(fixture, [ ...setup, body, "Write-Output 'FIXTURE_ARTIFACT_BOUNDARY'\n" ].join("\n"));
      const result = runPowerShell(driver);
      assert.equal(result.status === 0, accepted, result.stdout + result.stderr);
      assert.equal(result.stdout.includes("FIXTURE_ARTIFACT_BOUNDARY"), accepted);
      return result;
    };
  }

  const ignoredOption = (flag, code = "LNK4044") => `LINK : warning ${code}: unrecognized option '${flag}'; ignored`;
  const splitFlag = "/clang:-fsycl-device-code-split=per_kernel";
  const ignoredFailure = /MSBuild ignored a compiler\/linker option/;
  for (const [ name, output, code, accepted ] of [
    [ "benign linker warning", "LINK : warning LNK4099: PDB was not found", 0, true ],
    [ "ordinary compiler warning", "source.cpp(1): warning C4100: unreferenced parameter", 0, true ],
    [ "SYCL command text", `icx-cl.exe /fsycl ${splitFlag} /link /DLL`, 0, true ],
    [ "ignored SYCL flag", ignoredOption("/fsycl"), 0, false ],
    [ "ignored split policy", ignoredOption(splitFlag), 0, false ],
    [ "case-insensitive ignored option", ignoredOption("/required", "lnk4044"), 0, false ],
    [ "native failure despite later status overwrite", "MSBuild failed", 7, false ],
    [ "missing native status despite stale success", "No native status", null, false ],
  ]) {
    msbuildTest(`publication guard: ${name}`, (block, fixture) => {
      const run = msbuildPublicationRunner(fixture, [
        psQuote(output), ...(code === null ? [] : [ `$global:LASTEXITCODE = ${code}` ]),
      ], [
        // Prove the native status is captured before any subsequent output handling.
        "function Write-Host { $global:LASTEXITCODE = 0 }",
        "$global:LASTEXITCODE = 0",
      ]);
      const result = run(block, accepted);
      if (!accepted && code === 0) {
        assert.match(result.stdout + result.stderr, ignoredFailure);
        // Negative control executes the original unguarded success path.
        const guardStart = block.indexOf("# An ignored linker option");
        assert(guardStart >= 0, "ignored-option guard is missing");
        run(block.slice(0, guardStart), true);
      }
    });
  }

  msbuildTest("SYCL hook forwards the exact driver property before publication", (block, fixture) => {
    const argument = "/p:DPCPPLINKOptions=" + splitFlag;
    const run = msbuildPublicationRunner(fixture, [
      `  $expected = ${psQuote(argument)}`,
      "  if (@($args | Where-Object { [string]$_ -ceq $expected }).Count -ne 1) {",
      "    $global:LASTEXITCODE = 9; Write-Output 'FIXTURE_MISSING_DRIVER_PROPERTY'; return",
      "  }",
      "  $global:LASTEXITCODE = 0; Write-Output 'FIXTURE_DRIVER_PROPERTY_FORWARDED'",
    ]);
    assert(run(block, true).stdout.includes("FIXTURE_DRIVER_PROPERTY_FORWARDED"));
    // The same runtime fixture rejects the previous producer, which did not forward this property.
    const before = block.replace(`"${argument}"`, "");
    assert.notEqual(before, block);
    assert(run(before, false).stdout.includes("FIXTURE_MISSING_DRIVER_PROPERTY"));
  });

  for (const [ name, stderr, code, accepted, failure ] of [
    [ "stderr with success", "FIXTURE_NATIVE_STDERR", 0, true ],
    [ "stderr with exit 17", "FIXTURE_NATIVE_STDERR", 17, false, /MSBuild failed with exit code 17/ ],
    [ "ignored option on stderr", ignoredOption("/required"), 0, false, ignoredFailure ],
    [ "missing executable with stale success", "", null, false ],
  ]) {
    msbuildTest(`native stderr capture: ${name}`, (block, fixture) => {
      const invocation = block.match(/\$msbuildOutput = & \$msbuild [\s\S]*? 2>&1/);
      assert(invocation, "native MSBuild capture invocation is missing");
      const nativeScript = writeFile(path.join(fixture, "native-stderr.cjs"),
        `process.exitCode = ${code ?? 0}; process.stderr.write(${JSON.stringify(stderr + "\n")});\n`);
      const executable = code === null ? path.join(fixture, "missing.exe") : process.execPath;
      const nativeCall = `$msbuildOutput = & $msbuild ${psQuote(nativeScript)} 2>&1`;
      const run = (body, published) => {
        const driver = makeDriver(fixture, [
          "$ErrorActionPreference = 'Stop'",
          "$global:LASTEXITCODE = 0",
          `$msbuild = ${psQuote(executable)}`,
          "$published = $false; $failure = ''; $errorId = ''; $msbuildExitCode = $null",
          "try {", body, "  $published = $true",
          "} catch { $failure = $_.Exception.Message; $errorId = $_.FullyQualifiedErrorId }",
          "Write-Output ('FIXTURE_RESULT ' + ([PSCustomObject]@{published=$published; status=$msbuildExitCode; " +
            "preference=[string]$ErrorActionPreference; failure=$failure; errorId=$errorId} | " +
            "ConvertTo-Json -Compress))",
        ].join("\n"));
        const result = runPowerShell(driver), output = result.stdout + result.stderr;
        assert.equal(result.status, 0, output);
        const line = result.stdout.split(/\r?\n/).find(value => value.startsWith("FIXTURE_RESULT "));
        assert(line, output);
        const observed = JSON.parse(line.slice("FIXTURE_RESULT ".length));
        assertFields(observed, { published, preference: "Stop" }, output);
        return { observed, output };
      };
      const { observed, output } = run(block.replace(invocation[0], () => nativeCall), accepted);
      assert.equal(observed.status, code);
      if (code !== null) { assert(output.includes(stderr)); }
      if (failure) { assert.match(observed.failure, failure); }
      if (code === null) { assert(observed.failure.length > 0); }
      if (accepted) {
        // Execute the original Stop capture with the same real native process. It rejects stderr+0.
        const tail = block.slice(block.indexOf("$msbuildOutput | ForEach-Object"));
        const before = run(nativeCall + "\n$msbuildExitCode = $LASTEXITCODE\n" + tail, false);
        assert.match(before.observed.errorId, /NativeCommandError/);
      }
    });
  }

  windowsTest("Windows executable discovery selects one candidate and preserves explicit paths", fixture => {
    const result = runPowerShell(
      path.join(repo, "tests", "fixtures", "windows-executable-discovery.ps1"), [
        "-SourceRoot", repo,
        "-OutputRoot", path.join(fixture, "mom-executable-discovery"),
      ]);
    const output = result.stdout + result.stderr;
    assert.equal(result.status, 0, output);
    assert.equal(result.stdout.split(/\r?\n/).filter(line => line.startsWith("PASS ")).length, 14);
    assert.match(result.stdout,
      /^EXECUTABLE_DISCOVERY_FIXTURE_PASSED cases=14 native=false installer=false network=false\r?$/m);
    assert.doesNotMatch(output, /EXPECTED_FAIL/);
  });

  const makeCatchDriver = (params, setup, invoke, baseExit, onCatch) => `
param(${params})
$ErrorActionPreference = 'Stop'
${setup}
try {
  ${invoke}
  exit ${baseExit + 1}
} catch {
  ${onCatch}
  [Console]::Error.WriteLine(($_ | Out-String)); exit ${baseExit + 2}
}
`;

  const acppBaseBoundaryDriverSource = makeCatchDriver(
    "[string]$ScriptPath, [string]$InstallDir, [string]$Workspace",
    "function git.exe { throw 'BUILD_STOP' }",
    "& $ScriptPath -InstallDir $InstallDir -Workspace $Workspace", 70,
    "if (-not $_.Exception.Message.Contains('BUILD_STOP')) { [Console]::Error.WriteLine(($_ | Out-String)); exit 72 }\n" +
    "  $marker = Join-Path $InstallDir '.mom-acpp-toolchain'\n" +
    "  if ((Test-Path -LiteralPath $marker -PathType Leaf) -and ((Get-Content -LiteralPath $marker -Raw) -eq 'mom AdaptiveCpp toolchain')) { exit 0 }\n" +
    "  exit 73");

  const acppBootstrapRetryDriverSource = makeCatchDriver(
    "[string]$ScriptPath, [string]$InstallDir, [string]$Workspace",
    "function curl.exe { throw 'BOOTSTRAP_DOWNLOAD' }\nfunction git.exe { throw 'GIT_CALLED' }",
    "& $ScriptPath -InstallDir $InstallDir -Workspace $Workspace", 80,
    "if ($_.Exception.Message.Contains('BOOTSTRAP_DOWNLOAD')) { exit 0 }");

  const installDevOpenClCpuTailDriverSource = String.raw`
param([string]$ScriptPath, [string]$ToolsRoot)
$ErrorActionPreference = 'Stop'
$source = [IO.File]::ReadAllText($ScriptPath)
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseInput($source, [ref]$tokens, [ref]$errors)
if ($errors.Count -ne 0) { throw 'INSTALLER_AST_PARSE_FAILED' }

function Get-TopLevelCommandName($statement) {
  if ($statement -isnot [System.Management.Automation.Language.PipelineAst]) { return $null }
  $elements = @($statement.PipelineElements)
  if ($elements.Count -ne 1 -or $elements[0] -isnot [System.Management.Automation.Language.CommandAst]) { return $null }
  return $elements[0].GetCommandName()
}

$statements = @($ast.EndBlock.Statements)
$boundary = -1
for ($index = 0; $index + 1 -lt $statements.Count; $index++) {
  if ((Get-TopLevelCommandName $statements[$index]) -eq 'Require-Administrator' -and
      (Get-TopLevelCommandName $statements[$index + 1]) -eq 'Initialize-Workspace') {
    if ($boundary -ge 0) { throw 'INSTALLER_TAIL_BOUNDARY_AMBIGUOUS' }
    $boundary = $statements[$index].Extent.StartOffset
  }
}
if ($boundary -lt 0) { throw 'INSTALLER_TAIL_BOUNDARY_MISSING' }

$safeTail = $source.Substring($boundary).Replace('C:\Tools', $ToolsRoot.Replace("'", "''"))
if ($safeTail.Contains('C:\Tools')) { throw 'REAL_TOOLS_PATH_REMAINED' }

$script:RuntimeInstalled = $false; $script:InstallCalls = 0
function Require-Administrator { }
function Initialize-Workspace { }
function Install-Base { throw 'UNREQUESTED_BUILD_TOOLS' }
function Install-OpenClCpu { $script:RuntimeInstalled = $true; $script:InstallCalls++ }
function Test-Component([string]$Name) {
  if ($Name -ne 'opencl-cpu') { throw 'UNREQUESTED_COMPONENT' }
  return [bool]$script:RuntimeInstalled
}

$components = @('opencl-cpu')
$KeepWorkspace = $true
Invoke-Expression $safeTail
$manifest = Join-Path $ToolsRoot 'mom-toolchains.txt'
if (-not $script:RuntimeInstalled) { throw 'OPENCL_CPU_RUNTIME_NOT_INSTALLED' }
if ($script:InstallCalls -ne 1) { throw 'OPENCL_CPU_DISPATCH_COUNT_INVALID' }
if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { throw 'TOOLS_MANIFEST_NOT_CREATED' }
`;

  // The runtime probe and the source checks must use exactly the same staged-copy block.
  function extractAcppHipPublishBlock() {
    const installer = extractBlock(scriptPath("install-dev.ps1"), "function Install-AcppHip {",
      "\n}\n\nfunction Test-AcppLlvmTargets", "AdaptiveCpp HIP installer boundary is missing");
    const start = installer.indexOf("# Copy the completed overlay");
    assert(start > 0, "AdaptiveCpp HIP publish boundary is missing");
    return installer.slice(start);
  }

  const acppHipPublishDriver = block => String.raw`
param(
  [string]$Helper,
  [string]$Workspace,
  [string]$PublishPath,
  [ValidateSet('publish', 'copy-failure', 'validation-failure', 'move-evidence', 'unsafe-move')]
  [string]$Mode = 'publish',
  [switch]$ReadOnlySource,
  [switch]$ExpectFailure
)
$ErrorActionPreference = 'Stop'
. $Helper
$publishBlock = ${psQuote(block)}
if ($publishBlock -notmatch '\$stagedToolchain\s*=') { throw 'ACPP_HIP_STAGE_VARIABLE_MISSING' }

$AcppHipDir = $PublishPath; $AcppCudaDir = $PublishPath
$stagedToolchain = Join-Path $Workspace 'acpp-toolchain'
if ($ReadOnlySource) {
  $entries = @(Get-ChildItem -LiteralPath $stagedToolchain -Force -Recurse)
  foreach ($entry in ($entries + (Get-Item -LiteralPath $stagedToolchain -Force))) {
    $entry.Attributes = $entry.Attributes -bor [IO.FileAttributes]::ReadOnly
  }
}

function Test-Acpp([string]$Path, [string]$Backend) {
  if ($Mode -eq 'validation-failure') { return $false }
  if ($Backend -ne 'hip') { throw 'UNEXPECTED_BACKEND' }
  foreach ($relative in @(
    '.mom-acpp-toolchain', 'bin\cuda-base.dll', 'bin\hipSYCL\rt-backend-hip.dll',
    'lib\hipSYCL\bitcode\libkernel-sscp-amdgpu-amdhsa-full.bc'
  )) {
    if (-not (Test-Path -LiteralPath (Join-Path $Path $relative) -PathType Leaf)) { return $false }
  }
  if (-not (Test-MomMarker (Join-Path $Path '.mom-acpp-toolchain') 'mom AdaptiveCpp toolchain')) { return $false }
  if (Test-Path -LiteralPath (Join-Path $Path 'acpp-toolchain')) { return $false }
  $script:ValidatedPath = $Path
  return $true
}

if ($Mode -eq 'copy-failure') {
  function Copy-Item {
    [CmdletBinding()]
    param([string[]]$LiteralPath, [string]$Destination, [switch]$Recurse, [switch]$Force)
    throw 'COPY_STOP'
  }
}
if ($Mode -eq 'move-evidence' -or $Mode -eq 'unsafe-move') {
  $label = if ($Mode -eq 'move-evidence') { 'ORIGINAL_MOVE' } else {
    Remove-Item -LiteralPath $PublishPath -Recurse -Force -ErrorAction SilentlyContinue
    'UNSAFE_MOVE'
  }
  try {
    Move-Item -LiteralPath $stagedToolchain -Destination $PublishPath -ErrorAction Stop
    Write-Output ($label + '=success')
  } catch {
    Write-Output ($label + '=failure:' + $_.Exception.Message)
  }
  exit 0
}

$failure = $null
try { Invoke-Expression $publishBlock } catch { $failure = $_.Exception.Message }
if ($ExpectFailure) {
  if (-not $failure) { throw 'EXPECTED_PUBLISH_FAILURE_DID_NOT_FAIL' }
  Write-Output ('EXPECTED_REJECTION ' + $failure)
  exit 0
}
if ($failure) { [Console]::Error.WriteLine($failure); exit 1 }
Write-Output 'PUBLISH_OK'
`;

  const acppMarker = [ ".mom-acpp-toolchain", "mom AdaptiveCpp toolchain" ];
  const acppHipPublishPayload = {
    [acppMarker[0]]: acppMarker[1],
    "bin/cuda-base.dll": "cuda base",
    "bin/hipSYCL/rt-backend-hip.dll": "hip backend",
    "lib/hipSYCL/bitcode/libkernel-sscp-amdgpu-amdhsa-full.bc": "amdgpu bitcode",
  };

  // Every publication attempt gets a fresh staged CUDA base plus the newly built HIP overlay.
  function hipFixture(t) {
    const root = useFixture(t), workspace = path.join(root, "mom-dev-publish");
    const staged = path.join(workspace, "acpp-toolchain"), destination = path.join(root, "acpp-amd");
    writeFiles(workspace, [[ ".mom-dev-workspace", "mom development workspace" ]]);
    writeFiles(staged, acppHipPublishPayload);
    return { root, workspace, staged, destination };
  }

  // The diagnostic move controls can consume the source. Staged copies must always leave it intact.
  function publishHip(fixture, { mode = "publish", name = mode, readOnlySource, rejection } = {}) {
    const { root, workspace, staged, destination } = fixture;
    const driver = makeDriver(root, acppHipPublishDriver(extractAcppHipPublishBlock()));
    const result = runPowerShell(driver, [
      "-Helper", scriptPath("windows-install-helpers.ps1"),
      "-Workspace", workspace, "-PublishPath", destination, "-Mode", mode,
      ...(readOnlySource ? [ "-ReadOnlySource" ] : []), ...(rejection ? [ "-ExpectFailure" ] : []),
    ]);
    const output = result.stdout;
    assert.equal(result.status, 0, `${name}: ${output}\n${result.stderr}`);
    if (rejection) {
      assert.match(output, /EXPECTED_REJECTION/, `${name}: missing EXPECTED_REJECTION in ${output}`);
      assert.match(output, rejection, `${name}: expected ${rejection} in ${output}`);
    } else if (mode === "publish") {
      assert.match(output, /PUBLISH_OK/);
      assertFiles(destination, acppHipPublishPayload, name);
      assert.equal(fs.existsSync(path.join(destination, "acpp-toolchain")), false, `${name}: nested staged root`);
    } else {
      return output;
    }
    assert.equal(fs.existsSync(staged), true, `${name}: source staging must remain for outer workspace cleanup`);
  }

  windowsTest("Windows toolchain readiness checks the artifacts consumed by each build", fixture => {
    const cuda = path.join(fixture, "cuda");
    const hip = path.join(fixture, "hip");
    const dpcpp = path.join(fixture, "dpcpp");
    makeIncompleteCuda(cuda);
    writeFiles(hip, [
      "lib/amdhip64.lib", "include/hip/hip_runtime_api.h", "include/hip/hiprtc.h",
      "bin/clang++.exe", "bin/llvm-link.exe", "bin/opt.exe", "bin/llc.exe",
      "bin/lld-link.exe", "amdgcn/bitcode/ockl.bc",
    ]);
    writeDpcpp(dpcpp, "ur_win_proxy_loader.dll");
    const driver = makeDriver(fixture, `
param([string]$Helper, [string]$Cuda, [string]$Hip, [string]$Dpcpp)
$ErrorActionPreference = 'Stop'
. $Helper
[Console]::Write(('cuda={0};hip={1};dpcpp={2}' -f
  (Test-MomCudaCompilerSdk $Cuda), (Test-MomHipSdk $Hip), (Test-MomDpcppToolchain $Dpcpp)))
`);
    const status = () => runPowerShellOk(driver, [
      "-Helper", scriptPath("windows-install-helpers.ps1"), "-Cuda", cuda, "-Hip", hip, "-Dpcpp", dpcpp,
    ]).trim();
    assert.equal(status(), "cuda=False;hip=True;dpcpp=False",
      "a CUDA SDK without the stable UR adapter's NVML prerequisite must not qualify");
    for (const [ action, expected ] of [
      [ () => writeFiles(cuda, [ "include/nvml.h" ]), "cuda=False;hip=True;dpcpp=False" ],
      [ () => writeFiles(cuda, [ "lib/x64/nvml.lib" ]), "cuda=True;hip=True;dpcpp=False" ],
      [ () => fs.rmSync(path.join(cuda, "include/nvml.h")), "cuda=False;hip=True;dpcpp=False" ],
      [ () => { writeFiles(cuda, [ "include/nvml.h" ]); fs.rmSync(path.join(cuda, "lib/x64/nvml.lib")); },
        "cuda=False;hip=True;dpcpp=False" ],
      [ () => { writeFiles(cuda, [ "lib/x64/nvml.lib" ]); writeFiles(dpcpp, [ "bin/ur_win_proxy_loader.dll" ]); },
        "cuda=True;hip=True;dpcpp=True" ],
      [ () => fs.rmSync(path.join(dpcpp, "bin/ur_loader.dll")), "cuda=True;hip=True;dpcpp=False" ],
    ]) {
      action();
      assert.equal(status(), expected);
    }
    const archive = "previous-toolchain.tar.gz";
    const preserved = { [archive]: "preserve existing asset", [archive + ".sha256"]: "preserve existing digest" };
    writeFiles(fixture, preserved);
    for (const name of [ "include", "lib" ]) { fs.mkdirSync(path.join(dpcpp, name)); }
    assertPsFails(scriptPath("package-toolchain-win.ps1"),
      [ "-BuildDir", dpcpp, "-OutFile", path.join(fixture, archive) ], /matching real UR loader/);
    assertFiles(fixture, preserved);
    writeFiles(dpcpp, [ "bin/ur_loader.dll" ]);
    fs.rmSync(path.join(cuda, "lib/x64/cudart_static.lib"));
    fs.rmSync(path.join(hip, "include/hip/hiprtc.h"));
    assert.equal(status(), "cuda=False;hip=False;dpcpp=True");
  });

  test("Windows portable source runtime ownership is explicit", () => {
    const portable = build.match(/Save-Compiler dpcpp-opencl[^\r\n]*\r?\n([\s\S]*?)\r?\n {2}\}/)?.[1];
    assert.ok(portable, "portable source-build branch is missing");
    assert.match(portable, /^ {4}Save-DpcppRuntime -Name dpcpp-opencl$/m);
    assert.doesNotMatch(portable, /^ {4}Save-DpcppRuntime\s*$/m,
      "portable rebuild must not refresh the preserved CUDA worker");
  });

  function extractWindowsPortableRuntimeFixture(build) {
    build = build.replace(/\r\n/g, "\n");
    const start = build.indexOf("function Save-DpcppRuntime(");
    const end = build.indexOf("\n}\n\ntry {", start);
    const portable = build.match(/Save-Compiler dpcpp-opencl[^\r\n]*\r?\n([\s\S]*?)\r?\n {2}\}/)?.[1];
    const call = portable?.match(/^ {4}(Save-DpcppRuntime[^\r\n]*)$/m)?.[1];
    assert.ok(start >= 0 && end > start && call, "source runtime staging contract is missing");
    return { runtime: build.slice(start, end + 2), call };
  }

  test("Windows portable runtime fixture extracts LF and CRLF source identically", () => {
    const lf = extractWindowsPortableRuntimeFixture(build);
    assert.deepEqual(extractWindowsPortableRuntimeFixture(build.replace(/\n/g, "\r\n")), lf);
    assert.match(lf.runtime, /function Save-DpcppRuntime\(/);
    assert.equal(lf.call, "Save-DpcppRuntime -Name dpcpp-opencl");
  });

  testThrows("Windows portable runtime fixture still rejects a missing source boundary",
    () => extractWindowsPortableRuntimeFixture(
      build.replace("function Save-DpcppRuntime(", "function Save-DpcppRuntimeMissing(")),
    /source runtime staging contract is missing/);

  test("Windows portable source runtime staging preserves the CUDA sibling", { skip: !windows }, t => {
    const runtime = extractWindowsPortableRuntimeFixture(build);
    const cohort = [ "sycl9.dll", "sycl-jit.dll", "ur_win_proxy_loader.dll", "ur_loader.dll",
      "ur_adapter_opencl.dll", "ur_adapter_level_zero_v2.dll" ];
    for (const sibling of [ false, true ]) {
      const fixture = useFixture(t);
      const payload = (family, files) => Object.fromEntries(files.map(file => [ file, `MZ${family}:${file}` ]));
      const current = payload("portable-current", cohort);
      const workerOnly = [ "mom.node", "sycl.dll" ];
      const stale = payload("portable-stale", workerOnly);
      const preserved = payload("cuda-preserved", [ ...cohort, ...workerOnly, "ur_adapter_cuda.dll" ]);
      const portable = path.join(fixture, "workers/dpcpp-opencl"), cuda = path.join(fixture, "workers/dpcpp");
      writeFiles(path.join(fixture, "toolchain/bin"), current);
      writeFiles(portable, { ...payload("portable-stale", cohort), ...stale });
      if (sibling) { writeFiles(cuda, preserved); }
      const driver = makeDriver(fixture, String.raw`
param([string]$Root, [string]$Helper)
$ErrorActionPreference = 'Stop'
. $Helper
$out = Join-Path $Root 'workers'; $DpcppDir = Join-Path $Root 'toolchain'; $nativeDir = $out
Remove-Item Env:MOM_DPCPP_DIR, Env:MOM_ACPP_DIR, Env:HIP_PATH, Env:ROCM_PATH, Env:ONEAPI_ROOT, Env:CUDA_PATH -ErrorAction SilentlyContinue
# Bound discovery to the synthetic cohort; do not inspect the host or load native code.
function Get-MominerCudaBinDir { return @() }
function Get-MominerHipBinDir { return @() }
function Copy-MominerDllClosure {
  param([string]$PackageDir, [string[]]$EntryPaths)
  if ($PackageDir -ne (Join-Path $out 'dpcpp-opencl')) { throw 'closure targeted the CUDA sibling' }
}
` + runtime.runtime + "\n" + runtime.call + "\n");
      runPowerShellOk(driver, [ "-Root", fixture, "-Helper", scriptPath("windows-dll-deps.ps1") ]);
      assertFiles(portable, { ...current, ...stale });
      if (sibling) {
        assertFiles(cuda, preserved);
      } else {
        assert.equal(fs.existsSync(cuda), false, "a targeted portable build must not need or create a CUDA sibling");
      }
    }
  });

  windowsTest("Windows AdaptiveCpp builders reject broad destinations and unowned workspaces", fixture => {
    const systemDrive = process.env["SystemDrive"];
    assert.ok(systemDrive);
    const baseBuilder = scriptPath("build-windows-adaptivecpp-base.ps1");
    const amdBuilder = scriptPath("build-windows-adaptivecpp-amd.ps1");
    const unownedWorkspace = path.join(fixture, "mom-dev-unowned");
    const sentinel = writeSentinel(unownedWorkspace);

    assertPsFails(baseBuilder, [ "-InstallDir", `${systemDrive}\\`, "-Workspace", unownedWorkspace ],
      /dedicated acpp-/);
    assertRows([
      [ baseBuilder, [ "-InstallDir", path.join(fixture, "acpp-test"), "-Workspace", unownedWorkspace ]],
      [ amdBuilder, [ "-Workspace", unownedWorkspace, "-BaseToolchain", path.join(fixture, "acpp-base") ]],
    ], ([ builder, args ]) => assertPsFails(builder, args, /initialized by scripts\\install-dev\.bat/, sentinel));

    const ownedWorkspace = path.join(fixture, "mom-dev-owned");
    const unownedToolchain = path.join(fixture, "acpp-unowned");
    writeFiles(ownedWorkspace, [[ ".mom-dev-workspace", "mom development workspace" ]]);
    const toolchainSentinel = writeSentinel(unownedToolchain);
    assertPsFails(baseBuilder, [ "-InstallDir", unownedToolchain, "-Workspace", ownedWorkspace ],
      /ownership marker/, toolchainSentinel);

    fs.writeFileSync(path.join(unownedToolchain, ".mom-acpp-toolchain"), "wrong owner");
    assertPsFails(amdBuilder, [ "-Workspace", ownedWorkspace, "-BaseToolchain", unownedToolchain ],
      /owned acpp-\* toolchain/, toolchainSentinel);

    const nestedBase = path.join(ownedWorkspace, "acpp-toolchain");
    const nestedSentinel = writeSentinel(nestedBase, acppMarker);
    assertPsFails(amdBuilder, [ "-Workspace", ownedWorkspace, "-BaseToolchain", nestedBase ],
      /must be separate directories/, nestedSentinel);

    const nestedHip = path.join(ownedWorkspace, "acpp-hip");
    fs.writeFileSync(path.join(unownedToolchain, ".mom-acpp-toolchain"), "mom AdaptiveCpp toolchain");
    writeFiles(nestedHip, [ acppMarker ]);
    assertPsFails(scriptPath("install-dev.ps1"), [
      "-ValidateOnly", "-Component", "acpp-hip", "-Workspace", ownedWorkspace,
      "-AcppCudaDir", unownedToolchain, "-AcppHipDir", nestedHip,
    ], /must be separate from -Workspace/);
  });

  test("Windows HIP publish block is source-bounded and staged-copy based", () => {
    const block = extractAcppHipPublishBlock();
    assertMatches(block, [
      /# Copy the completed overlay/, /\$stagedToolchain\s*=\s*Join-Path\s+\$Workspace/,
      /Assert-NoReparseAncestor\s+\$AcppHipDir/, /Test-MomMarker/,
      /Remove-Item[\s\S]*-ErrorAction Stop/, /Copy-Item\s+-LiteralPath\s+\$stagedToolchain[\s\S]*-Force/,
      /Test-Acpp\s+\$AcppHipDir\s+hip/,
    ]);
    assert.doesNotMatch(block, /\bMove-Item\b/, "HIP publication must not depend on a directory rename");
  });

  test("Windows HIP staged publish preserves payloads across absent, owned, readonly and same-destination cases", {
    skip: !windows,
  }, t => {
    const owned = extra => dir => writeFiles(dir, [[ "bin/.keep", "" ], acppMarker, extra ]);
    for (const [ name, prepare, readOnlySource ] of [
      [ "absent destination" ],
      [ "owned empty destination", dir => fs.mkdirSync(dir) ],
      [ "owned replacement", owned([ "old-sentinel", "remove me" ]) ],
      [ "readonly staged source", undefined, true ],
      [ "same CUDA and HIP destination", owned([ "cuda-before-build", "base" ]) ],
    ]) {
      const fixture = hipFixture(t);
      prepare?.(fixture.destination);
      publishHip(fixture, { name, readOnlySource });
      if (name === "owned replacement") {
        assert.equal(fs.existsSync(path.join(fixture.destination, "old-sentinel")), false);
      }
    }
  });

  test("Windows HIP staged publish rejects unsafe destinations and preserves the staged source", {
    skip: !windows,
  }, t => {
    const writePreserved = directorySentinel("sentinel", "preserve");
    for (const [ name, rejection, setup ] of [
      [ "unowned nonempty destination", /ownership marker/, writePreserved ],
      [ "wrong ownership marker", /ownership marker/,
        dir => writePreserved(dir, [ ".mom-acpp-toolchain", "wrong owner" ]) ],
      [ "file destination", /real directory/, file => writeFile(file, "preserve") ],
    ]) {
      const fixture = hipFixture(t), sentinel = setup(fixture.destination);
      const before = fs.readFileSync(sentinel, "utf8");
      publishHip(fixture, { name, rejection });
      assert.equal(fs.readFileSync(sentinel, "utf8"), before, `${name}: destination sentinel changed`);
    }

    // The former publish sequence erased the unowned sentinel before Move-Item was attempted.
    const control = hipFixture(t);
    const unowned = writeFile(path.join(control.destination, "sentinel"), "unowned");
    assert.match(publishHip(control, { mode: "unsafe-move" }), /UNSAFE_MOVE=(success|failure)/);
    assert.equal(fs.existsSync(unowned), false, "the former unconditional Remove-Item deleted the unowned sentinel");

    for (const [ name, targetName ] of [[ "destination", "reparse-target" ], [ "ancestor", "ancestor-target" ]]) {
      const fixture = hipFixture(t), target = path.join(fixture.root, targetName);
      const sentinel = writePreserved(target);
      const link = name === "ancestor" ? path.join(fixture.root, "ancestor-junction") : fixture.destination;
      if (name === "ancestor") { fixture.destination = path.join(link, "acpp-amd"); }
      if (trySymlink(link, target, "junction")) {
        publishHip(fixture, { name, rejection: /reparse point/ });
        assert.equal(fs.readFileSync(sentinel, "utf8"), "preserve", `${name} junction target changed`);
      } else {
        t.diagnostic(`${name} junction creation unavailable`);
      }
    }

    for (const [ mode, error ] of [[ "copy-failure", /COPY_STOP/ ], [ "validation-failure", /failed validation/ ]]) {
      publishHip(hipFixture(t), { mode, rejection: error });
    }
  });

  test("Windows HIP original directory-move outcome is diagnostic only", { skip: !windows }, t => {
    const output = publishHip(hipFixture(t), { mode: "move-evidence", readOnlySource: true });
    const evidence = output.split(/\r?\n/).find(line => line.startsWith("ORIGINAL_MOVE="));
    assert.ok(evidence, output);
    t.diagnostic(evidence.includes("failure")
      ? `original Move-Item readonly fixture failed: ${evidence}`
      : "original Move-Item readonly fixture did not reproduce a failure");
  });

  windowsTest("Windows standalone opencl-cpu dispatch creates its tools directory before the manifest write", root => {
    const toolsRoot = path.join(root, "tools-created-by-installer-tail");
    const manifest = path.join(toolsRoot, "mom-toolchains.txt");
    assert.equal(fs.existsSync(toolsRoot), false);
    const driver = makeDriver(root, installDevOpenClCpuTailDriverSource);
    const args = [ "-ScriptPath", scriptPath("install-dev.ps1"), "-ToolsRoot", toolsRoot ];
    for (let pass = 0; pass < 2; ++pass) {
      runPowerShellOk(driver, args);
      assert.equal(fs.statSync(toolsRoot).isDirectory(), true);
      assert.equal(fs.statSync(manifest).isFile(), true);
    }
  });

  // Exercise the base builder with an owned workspace and a driver that stops at git or curl.
  function runAcppBase(fixture, name, source, { bootstrap, emptyInstall }) {
    const workspace = path.join(fixture, `mom-dev-${name}`), install = path.join(fixture, `acpp-${name}`);
    writeFiles(workspace, [[ ".mom-dev-workspace", "mom development workspace" ], ...bootstrap ]);
    if (emptyInstall) { fs.mkdirSync(install); }
    runPowerShellOk(makeDriver(fixture, source), [
      "-ScriptPath", scriptPath("build-windows-adaptivecpp-base.ps1"), "-InstallDir", install, "-Workspace", workspace,
    ]);
    return install;
  }

  windowsTest("Windows AdaptiveCpp base owns an empty destination before compiling", fixture => {
    const install = runAcppBase(fixture, "interrupted", acppBaseBoundaryDriverSource, {
      emptyInstall: true,
      bootstrap: [
        "llvm-bootstrap/bin/clang-cl.exe", "llvm-bootstrap/bin/lld-link.exe",
        [ "llvm-bootstrap/.mom-llvm-bootstrap", "f19ae5bc4823ac69ec01dc2ded503ec80a04ad2208dda1595d1f0413c148ef90" ],
      ],
    });
    assert.equal(fs.readFileSync(path.join(install, ".mom-acpp-toolchain"), "utf8"), "mom AdaptiveCpp toolchain");
  });

  windowsTest("Windows AdaptiveCpp base retries an incomplete LLVM bootstrap", fixture => {
    runAcppBase(fixture, "partial-bootstrap", acppBootstrapRetryDriverSource, {
      bootstrap: [[ "llvm-bootstrap/bin/clang-cl.exe", "partial" ]],
    });
  });

  test("Windows CUDA preflight precedes staging and installer environment publication", () => {
    const dpcpp = "Test-MomDpcppToolchain $DpcppDir";
    assertBefore(build, "Assert-MomCudaCompilerSdk $CudaPath", dpcpp, '& "$PSScriptRoot\\build-windows.ps1"');
    assertBefore(build, dpcpp, "Move-Item $platformRoot $platformsHold");
    const body = cudaInstaller(), guard = "Assert-MomCudaCompilerSdk $CudaDir";
    assertBefore(body, "$process.ExitCode", guard);
    assertBefore(body, guard, "  Install-CudaNvrtc", "Export-DevelopmentEnvironment");
  });

  windowsTest("Windows release preflight rejects missing CUDA NVML or DPCPP loader before staging", fixture => {
    const scripts = copyBuildScripts(fixture, [
      "build-windows-multicompiler.ps1", "windows-dll-deps.ps1", "windows-install-helpers.ps1",
    ]);
    writeFile(path.join(scripts, "build-windows.ps1"), "throw 'COMPILE_REACHED'\n");
    const preserved = { "build/sentinel": "preserve" };
    writeFiles(fixture, preserved);
    const cuda = path.join(fixture, "cuda");
    makeIncompleteCuda(cuda);
    const script = path.join(scripts, "build-windows-multicompiler.ps1");
    const assertCleanRejection = (args, patterns) => {
      assert.doesNotMatch(assertPsFails(script, args, patterns), /COMPILE_REACHED/);
      assertFiles(fixture, preserved);
      assertNoStaging(fixture);
    };
    assertCleanRejection([ "-CudaPath", cuda ], missingNvml);
    // A complete CUDA SDK must not hide an older DPC++ cohort missing its real UR loader.
    writeFiles(cuda, NVML_FILES);
    const dpcpp = path.join(fixture, "dpcpp");
    writeDpcpp(dpcpp, "ur_loader.dll");
    assertCleanRejection([ "-CudaPath", cuda, "-DpcppDir", dpcpp ],
      [ /DPC\+\+ release toolchain is incomplete/, /-Component dpcpp/ ]);
    for (const relative of NVML_FILES) {
      fs.rmSync(path.join(cuda, ...relative.split("/")));
    }
    requireCuda(fixture, cuda, missingNvml);
    // Execute the actual entry-point prefix for CUDA-independent selections without compiling.
    const source = fs.readFileSync(script, "utf8").replace(/\r\n/g, "\n");
    const boundary = source.indexOf("\nif (Test-Path $platformRoot) {");
    assert(boundary > 0);
    const prefix = path.join(scripts, "preflight-fixture.ps1");
    fs.writeFileSync(prefix, source.slice(0, boundary) + "\nWrite-Output 'PREFLIGHT_OK'\n");
    for (const args of [[ "-Backend", "intel" ], [ "-Backend", "nvidia", "-Compiler", "portable" ]]) {
      const output = runPowerShellOk(prefix, [ ...args, "-CudaPath", cuda, "-DpcppDir", dpcpp ]);
      assert.match(output, /PREFLIGHT_OK/);
    }
  });

  windowsTest("Windows CUDA installer rejects successful setup with missing SDK components", fixture => {
    const cuda = path.join(fixture, "cuda");
    makeIncompleteCuda(cuda);
    const body = cudaInstaller();
    const driver = makeDriver(fixture, String.raw`
param([string]$Helper, [string]$CudaDir, [string]$Workspace)
$ErrorActionPreference = 'Stop'
. $Helper
$cudaUrl = 'fixture'
function Require-Administrator {}
function Download {}
function Assert-Authenticode {}
function Start-Process { [PSCustomObject]@{ExitCode=0} }
function Install-CudaNvrtc { throw 'NVRTC_REACHED' }
function Export-DevelopmentEnvironment { throw 'EXPORT_REACHED' }
` + body + "\nInstall-Cuda\n");
    const failure = assertPsFails(driver, [
      "-Helper", scriptPath("windows-install-helpers.ps1"), "-CudaDir", cuda, "-Workspace", fixture,
    ], missingNvml);
    assert.doesNotMatch(failure, /NVRTC_REACHED|EXPORT_REACHED/);
  });

  windowsTest("Windows DPCPP CUDA build fails closed when CUDA is required but missing", fixture => {
    requireCuda(fixture, path.join(fixture, "missing-cuda"), /CudaPath does not resolve/);
  });

  windowsTest("Windows DPCPP CUDA build rejects a nonpositive MOM_BUILD_JOBS", fixture => {
    const driver = makeDriver(fixture, makeCatchDriver(
      "[string]$ScriptPath", "$env:MOM_BUILD_JOBS = '0'",
      "& $ScriptPath -ToolchainDir (Join-Path $PSScriptRoot 'missing-toolchain') -CudaPath ''", 90,
      "if ($_.Exception.Message.Contains('MOM_BUILD_JOBS must be a positive integer')) { exit 0 }"));
    runPowerShellOk(driver, [ "-ScriptPath", scriptPath("build-sycl-cuda-win.ps1") ]);
  });

  windowsTest("Windows AdaptiveCpp builder rejects a reparse destination before replacement", (fixture, t) => {
    const workspace = path.join(fixture, "mom-dev-builder");
    writeFiles(workspace, [[ ".mom-dev-workspace", "mom development workspace" ]]);
    assertJunctionRejections(t, fixture, {
      linkName: "acpp-junction", childName: "acpp-nested",
      check: destination => assertPsFails(scriptPath("build-windows-adaptivecpp-base.ps1"),
        [ "-InstallDir", destination, "-Workspace", workspace ], /must not use a reparse point/),
    });
  });

  // Only the expected exception is success. Reaching either download mock is a separate failure.
  function rejectionCheck(fixture, script, baseExit, setup, invoke, params = "") {
    const source = makeCatchDriver("[string]$ScriptPath, [string]$Destination, [string]$ExpectedText" + params,
      setup, invoke, baseExit, `
  if ($_.Exception.Message.Contains('NETWORK_CALLED')) { exit ${baseExit + 2} }
  if ($_.Exception.Message.Contains($ExpectedText)) { exit 0 }
  [Console]::Error.WriteLine(($_ | Out-String)); exit ${baseExit + 3}`);
    const driver = makeDriver(fixture, source);
    return (label, destination, expected, extra = []) => {
      const result = runPowerShell(driver, [
        "-ScriptPath", scriptPath(script), "-Destination", destination, "-ExpectedText", expected, ...extra,
      ]);
      assert.equal(result.status, 0, `${label}: expected guarded rejection\n${result.stdout}\n${result.stderr}`);
    };
  }

  const cutlassRejections = fixture => rejectionCheck(fixture, "install-cutlass.ps1", 40,
    ". $ScriptPath\nfunction Invoke-WebRequest { param([switch]$UseBasicParsing, [string]$Uri, [string]$OutFile) " +
      "throw 'NETWORK_CALLED' }", "Install-MomCutlass -Destination $Destination");

  const toolchainRejections = fixture => rejectionCheck(fixture, "restore-toolchain-win.ps1", 50,
    "function curl.exe { throw 'NETWORK_CALLED' }",
    "& $ScriptPath -Dest $Destination -Asset $Asset -ExpectedSha256 $ExpectedSha256",
    ", [string]$Asset = 'dpcpp-cuda-win.tar.gz', [string]$ExpectedSha256 = ('0' * 64)");

  // A marker pointing at an external file must neither authorize the install nor change the target.
  function rejectMarker(t, directory, marker, target, content, check) {
    writeFile(target, content);
    if (!trySymlink(path.join(directory, marker), target, "file")) {
      return t.skip("file symlink creation is unavailable");
    }
    check();
    assert.equal(fs.readFileSync(target, "utf8"), content);
  }

  const toolchainDefaultsDriverSource = `
param([string]$Restore, [string]$Install, [string]$Package)
$ErrorActionPreference = 'Stop'
function Get-StringDefault([string]$Path, [string]$Name) {
  $tokens = $null; $errors = $null
  $ast = [System.Management.Automation.Language.Parser]::ParseFile($Path, [ref]$tokens, [ref]$errors)
  if ($errors.Count) { throw "SCRIPT_PARSE_FAILED: $Path" }
  $parameter = @($ast.ParamBlock.Parameters | Where-Object { $_.Name.VariablePath.UserPath -eq $Name })
  if ($parameter.Count -ne 1) { throw "PARAMETER_NOT_UNIQUE: $Name" }
  return $parameter[0].DefaultValue.SafeGetValue()
}
[ordered]@{
  asset = Get-StringDefault $Restore 'Asset'
  restoreSha256 = Get-StringDefault $Restore 'ExpectedSha256'
  installSha256 = Get-StringDefault $Install 'DpcppSha256'
  outFile = Get-StringDefault $Package 'OutFile'
} | ConvertTo-Json -Compress
`;

  const toolchainRestoreDriverSource = `
param([string]$ScriptPath, [string]$Destination, [string]$Archive, [switch]$ChangeMarker, [switch]$WrongDigest)
$ErrorActionPreference = 'Stop'
function curl.exe {
  $outputIndex = [Array]::IndexOf([string[]]$args, '-o')
  if ($outputIndex -lt 0 -or $outputIndex + 1 -ge $args.Count) { throw 'OUTPUT_ARGUMENT_MISSING' }
  if ($args[-1] -ne '${DPCPP_RELEASE}/${DPCPP_ASSET}') {
    throw 'UNEXPECTED_ASSET_URL'
  }
  Copy-Item -LiteralPath $Archive -Destination $args[$outputIndex + 1]
  if ($ChangeMarker) {
    Set-Content -LiteralPath (Join-Path $Destination '.mom-toolchain-sha256') -Value ('f' * 64) -NoNewline
  }
  $global:LASTEXITCODE = 0
}
# Only the download/hash boundary is mocked; real staging validation and replacement run unchanged.
function Get-FileHash {
  param([string]$Path, [string]$Algorithm)
  if ([IO.Path]::GetFileName($Path) -ne '${DPCPP_ASSET}' -or $Algorithm -ne 'SHA256') {
    throw 'UNEXPECTED_HASH_REQUEST'
  }
  [pscustomobject]@{ Hash = $(if ($WrongDigest) { 'f' * 64 } else { '${DPCPP_SHA256}' }) }
}
& $ScriptPath -Dest $Destination
`;

  windowsTest("Windows header staging cleans private work on hash, extraction and destination failures", fixture => {
    const driver = makeDriver(fixture, String.raw`
param([string]$ScriptPath, [string]$Root, [string]$Mode)
$ErrorActionPreference = 'Stop'
. $ScriptPath
$env:TEMP = $Root
$dest = Join-Path $Root 'destination'
function Invoke-WebRequest { param([switch]$UseBasicParsing, $Uri, $OutFile) Set-Content -LiteralPath $OutFile -Value 'fixture' }
function Get-FileHash { param($Path, $Algorithm) @{ Hash = $(if ($Mode -eq 'hash') { 'bad' } else { $MomCcclSha256 }) } }
function Expand-Archive {
  param($Path, $DestinationPath)
  if ($Mode -eq 'extract') { throw 'fixture extraction failed' }
  $headers = Join-Path $DestinationPath "cuda_cccl-windows-x86_64-$MomCcclVersion-archive\include\cuda\std"
  [IO.Directory]::CreateDirectory($headers) | Out-Null
  Set-Content -LiteralPath (Join-Path $headers 'cstdint') -Value 'header'
  New-Item -ItemType Junction -Path $dest -Target (Join-Path $Root 'external') | Out-Null
}
$expected = @{ hash = 'CCCL archive SHA256 mismatch'; extract = 'fixture extraction failed'; swap = 'reparse point' }
try { Install-MomCccl $dest; exit 41 } catch { if (-not $_.Exception.Message.Contains($expected[$Mode])) { throw } }
`);
    const external = mkdir(path.join(fixture, "external"));
    for (const mode of [ "hash", "extract", "swap" ]) {
      runPowerShellOk(driver, [ "-ScriptPath", scriptPath("install-cutlass.ps1"), "-Root", fixture, "-Mode", mode ]);
      assert.deepEqual(fs.readdirSync(external), []);
      assert.deepEqual(fs.readdirSync(fixture).filter(name => name.startsWith("mom-cccl-")), []);
    }
  });

  function rejectionTests(prefix, create) {
    return (name, run) => windowsTest(prefix + name, (root, t) => run(root, create(root), t));
  }
  const cutlassTest = rejectionTests("Windows CUTLASS installer rejects ", cutlassRejections);
  const toolchainTest = rejectionTests("Windows toolchain restore rejects ", toolchainRejections);

  cutlassTest("file destinations before download", (fixture, assertRejected) => {
    const file = writeFile(path.join(fixture, "cutlass-file"), "sentinel");
    assertRejected("CUTLASS file", file, "not a directory");
    assertSentinel(file);
  });

  cutlassTest("a reparse destination before download when junctions are available", (fixture, assertRejected, t) => {
    assertJunctionRejections(t, fixture, {
      linkName: "cutlass-junction", childName: "cutlass",
      check: (destination, kind) => assertRejected(`CUTLASS ${kind}`, destination, "reparse point"),
    });
  });

  cutlassTest("a .mom-version file symlink before download when file symlinks are available", (fixture, reject, t) => {
    const destination = mkdir(path.join(fixture, "cutlass"));
    rejectMarker(t, destination, ".mom-version", path.join(fixture, "external-sentinel"), "sentinel", () => {
      reject("CUTLASS version marker symlink", destination, "reparse point");
    });
  });

  toolchainTest("unowned or file destinations before download", (fixture, assertRejected) => {
    for (const [ name, expected, setup ] of [
      [ "toolchain directory", "unowned nonempty", writeSentinel ],
      [ "toolchain wrong marker", "unowned nonempty", dir => writeSentinel(dir, [ ".mom-toolchain-sha256", "wrong" ]) ],
      [ "toolchain file", "not a directory", file => writeFile(file, "sentinel") ],
    ]) {
      const target = path.join(fixture, name.replace(/ /g, "-"));
      const sentinel = setup(target);
      assertRejected(name, target, expected);
      assertSentinel(sentinel, `${name}: sentinel changed`);
    }
  });

  toolchainTest("a reparse destination or filesystem root before download", (fixture, assertRejected, t) => {
    assertJunctionRejections(t, fixture, {
      linkName: "toolchain-junction", childName: "toolchain", diagOnly: true,
      check: (destination, kind) => assertRejected(`toolchain ${kind}`, destination, "reparse point"),
    });
    const systemDrive = process.env["SystemDrive"];
    assert.ok(systemDrive);
    assertRejected("toolchain root", `${systemDrive}\\`, "filesystem root");
  });

  toolchainTest("unsafe asset names and digests before download", (fixture, assertRejected) => {
    const destination = path.join(fixture, "toolchain");
    assertRejected("toolchain asset path", destination, "leaf filename", [ "-Asset", "..\\outside.tar.gz" ]);
    assertRejected("toolchain digest", destination, "64 hexadecimal", [ "-ExpectedSha256", "not-a-digest" ]);
  });

  windowsTest("Windows DPCPP defaults select the stable-source SDK asset", fixture => {
    const output = runPowerShellOk(makeDriver(fixture, toolchainDefaultsDriverSource), [
      "-Restore", scriptPath("restore-toolchain-win.ps1"),
      "-Install", scriptPath("install-dev.ps1"),
      "-Package", scriptPath("package-toolchain-win.ps1"),
    ]);
    assert.deepEqual(JSON.parse(output), {
      asset: DPCPP_ASSET,
      restoreSha256: DPCPP_SHA256,
      installSha256: DPCPP_SHA256,
      outFile: "C:\\mom\\" + DPCPP_ASSET,
    });
  });

  windowsTest("Windows toolchain restore migrates only the known owned predecessors", fixture => {
    const script = scriptPath("restore-toolchain-win.ps1");
    const payload = path.join(fixture, "payload");
    const archive = path.join(fixture, "fixture-toolchain.tar.gz");
    writeDpcpp(payload);
    const pack = makeDriver(fixture, String.raw`
param([string]$Payload, [string]$Archive)
$ErrorActionPreference = 'Stop'
& "$env:SystemRoot\system32\tar.exe" -C $Payload -czf $Archive bin
if ($LASTEXITCODE -ne 0) { throw "FIXTURE_TAR_FAILED: $LASTEXITCODE" }
`);
    runPowerShellOk(pack, [ "-Payload", payload, "-Archive", archive ]);
    const restore = makeDriver(fs.mkdtempSync(path.join(fixture, "restore-driver-")), toolchainRestoreDriverSource);
    const reject = toolchainRejections(fs.mkdtempSync(path.join(fixture, "reject-driver-")));
    const preserved = { "old-sentinel": "preserve until verified" };
    for (const [ name, marker, { expected, flag, error } = {} ] of [
      [ "current", DPCPP_SHA256 ],
      [ "predecessor", PRIOR_DPCPP_SHA256 ],
      [ "matched-predecessor", MATCHED_DPCPP_SHA256 ],
      [ "unrelated", "f".repeat(64), { expected: DPCPP_SHA256 }],
      [ "malformed", PRIOR_DPCPP_SHA256 + "\n", { expected: DPCPP_SHA256 }],
      [ "uppercase", PRIOR_DPCPP_SHA256.toUpperCase(), { expected: DPCPP_SHA256 }],
      [ "custom-target", PRIOR_DPCPP_SHA256, { expected: "0".repeat(64) }],
      [ "custom-matched-target", MATCHED_DPCPP_SHA256, { expected: "0".repeat(64) }],
      [ "changed-owner", PRIOR_DPCPP_SHA256, { flag: "-ChangeMarker", error: /unowned nonempty/ }],
      [ "wrong-download", PRIOR_DPCPP_SHA256, { flag: "-WrongDigest", error: /SHA256 mismatch/ }],
    ]) {
      const directory = path.join(fixture, name);
      writeFiles(directory, { ".mom-toolchain-sha256": marker, ...preserved });
      const args = [ "-ScriptPath", script, "-Destination", directory, "-Archive", archive ];
      if (expected) {
        reject(name, directory, "unowned nonempty", [ "-Asset", DPCPP_ASSET, "-ExpectedSha256", expected ]);
      } else if (flag) {
        assertPsFails(restore, [ ...args, flag ], error);
      } else {
        runPowerShellOk(restore, args);
        assertFiles(directory, { ".mom-toolchain-sha256": DPCPP_SHA256, "bin/ur_loader.dll": "fixture" }, name);
        assert.equal(fs.existsSync(path.join(directory, "old-sentinel")), false, name);
        continue;
      }
      assertFiles(directory, preserved, name);
    }
  });

  toolchainTest("a reparse ownership marker", (fixture, reject, t) => {
    const directory = path.join(fixture, "toolchain");
    const preserved = { "old-sentinel": "preserve" };
    writeFiles(directory, preserved);
    const external = path.join(fixture, "external-marker");
    rejectMarker(t, directory, ".mom-toolchain-sha256", external, PRIOR_DPCPP_SHA256, () => {
      reject("toolchain marker symlink", directory, "unowned nonempty",
        [ "-Asset", DPCPP_ASSET, "-ExpectedSha256", DPCPP_SHA256 ]);
      assertFiles(directory, preserved);
    });
  });
});
