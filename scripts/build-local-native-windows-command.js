"use strict";

const { record, boundedBytes } = require("./native-windows-application");

// One locked WSL coordinator owns the release graph; Linux work follows MOM_BUILD_JOBS under its derived memory cap,
// while native Windows interop stages remain outside the Linux cgroup and retain their jobs=2 policy.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"),
  { randomUUID } = require("node:crypto"),
  { prepareWindowsWslRelease, wslText, validWindowsPath, windowsSupportResult, controllerReferences } = require("./build-local-native-command"),
  { isPlainDirectory, isPlainFile, existingEntry, checkCommand, requireBuildFields, hasBuildDirectoryEntries, isUuid, isSha256,
    fileHash, readBuildJson, sha256Text, checkBuild, runCliMain } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const repo = path.resolve(__dirname, ".."), nodeVersion = "v24.15.0",
  relayEnvironment = "ONEAPI_ROOT/w:MOM_NATIVE_PERL_ROOT/w",
  wslFields = /** @type {const} */ ([ "checkout", "checkoutWindows", "powershellWindows", "supportWorkspace",
    "exportWorkspace", "bridgeRunWindows" ]);
/** @typedef {(command:string,args:string[],options:import("node:child_process").SpawnSyncOptions)=>{status:number|null,error?:Error,signal?:NodeJS.Signals|null,stdout?:Buffer|string}} LocalSpawn */

/** Keep both native and WSL Node gates aligned with the maintained installer pin. */
function verifyNodeVersionPin() {
  const windowsInstaller = fs.readFileSync(path.join(repo, "scripts/install-dev.ps1"), "utf8"),
    windowsPins = [ ...windowsInstaller.matchAll(/^\$nodeVersion\s*=\s*'([^']+)'\s*$/gm) ].map(match => match[1]),
    linuxInstaller = fs.readFileSync(path.join(repo, "scripts/install-dev.sh"), "utf8"),
    linuxPin = /^NODE_VERSION=\$\{MOM_NODE_VERSION-([^}]+)\}$/m.exec(linuxInstaller)?.[1];
  ensure(windowsPins.length === 1 && windowsPins[0] === nodeVersion.slice(1) && linuxPin === nodeVersion.slice(1),
    "Local Windows/WSL Node pin must match the maintained scripts/install-dev.ps1 and install-dev.sh versions");
}

/** Stable, separate native cache roots derived from the literal Windows LocalApplicationData folder. @param {string} appData @param {string} checkout */
function localWindowsReleaseRoots(appData, checkout) {
  ensure(validWindowsPath(appData) && validWindowsPath(checkout), "Windows release paths must be canonical absolute paths");
  const checkoutKey = sha256Text(path.win32.normalize(checkout).toLowerCase()),
    root = path.win32.join(appData, "MoM", "native-wsl-windows", checkoutKey);
  return { root, support: path.win32.join(root, "support"), exports: path.win32.join(root, "exports"), bridge: path.win32.join(root, "bridge") };
}

/** Require separate support/export leaves and a per-run bridge child under one checkout-keyed parent.
 * @param {{supportWorkspace:string,exportWorkspace:string,bridgeRunWindows:string}} input */
function validateWindowsNativeRoots(input) {
  const supportParent = path.win32.dirname(input["supportWorkspace"]), exportParent = path.win32.dirname(input["exportWorkspace"]),
    bridgeParent = path.win32.dirname(path.win32.dirname(input["bridgeRunWindows"])), nativeRoot = supportParent,
    same = (/** @type {string} */ left, /** @type {string} */ right) => left.toLowerCase() === right.toLowerCase();
  ensure(path.win32.basename(input["supportWorkspace"]).toLowerCase() === "support" &&
    path.win32.basename(input["exportWorkspace"]).toLowerCase() === "exports" && same(supportParent, exportParent) &&
    path.win32.basename(path.win32.dirname(input["bridgeRunWindows"])).toLowerCase() === "bridge" && same(nativeRoot, bridgeParent) &&
    /^[a-f0-9]{64}$/i.test(path.win32.basename(nativeRoot)) &&
    path.win32.basename(path.win32.dirname(nativeRoot)).toLowerCase() === "native-wsl-windows" &&
    path.win32.basename(path.win32.dirname(path.win32.dirname(nativeRoot))).toLowerCase() === "mom" &&
    /^run-[a-f0-9]{8}-[a-f0-9]{4}-[1-8][a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i.test(path.win32.basename(input["bridgeRunWindows"])),
  "Windows support, export and bridge directories must be separate checkout-keyed LocalApplicationData siblings");
}

/** Create only these named native cache directories; never replace a link or unknown file. @param {ReturnType<typeof localWindowsReleaseRoots>} roots */
/** @param {ReturnType<typeof localWindowsReleaseRoots>} roots @param {{fs?:Pick<typeof fs,"lstatSync"|"mkdirSync"|"realpathSync">}} [dependencies] */
function ensureNativeWindowsReleaseRoots(roots, dependencies = {}) {
  const io = dependencies.fs || fs, appData = path.win32.dirname(path.win32.dirname(path.win32.dirname(roots.root)));
  const directories = [ path.win32.join(appData, "MoM"), path.win32.join(appData, "MoM", "native-wsl-windows"), roots.root,
    roots.bridge ];
  for (const directory of directories) {
    const current = io.lstatSync(directory, { throwIfNoEntry: false });
    if (!current) { io.mkdirSync(directory, { mode: 0o700 }); }
    const selected = io.lstatSync(directory);
    ensure(isPlainDirectory(selected) && io.realpathSync(directory).toLowerCase() === directory.toLowerCase(),
      "Native Windows release cache directory is redirected or not a directory: " + directory);
  }
  return roots;
}

/** @param {ReturnType<LocalSpawn>} result @param {string} label */
function checkNativeCommand(result, label) {
  checkCommand(result, () => label + " failed (" + (result.status ?? "no exit code") + (result.signal ? ", " + result.signal : "") + ")");
}

/** Fixed preflight body, also exposed for real PowerShell parser checks without running SDK tools. */
function windowsPreflightSource() {
  const source = [ "$ErrorActionPreference = 'Stop'", "$utf8 = [System.Text.UTF8Encoding]::new($false)",
    "[Console]::OutputEncoding = $utf8", ". $env:MOM_NATIVE_WINDOWS_TOOLS_SCRIPT", "[void](Get-MomNativeBuildNode)",
    "$io = Get-MomNativeWindowsBuildTools -Role io",
    "$compilerBin = Split-Path -Parent $io.cc; $compilerVersion = Split-Path -Parent $compilerBin",
    "$compilerRoot = Split-Path -Parent $compilerVersion; $oneApiRoot = Split-Path -Parent $compilerRoot",
    "$perlBin = Split-Path -Parent $io.openssl.perl; $perlHome = Split-Path -Parent $perlBin",
    "$nativePerlRoot = Split-Path -Parent $perlHome",
    "$oneApiRoot = [IO.Path]::GetFullPath($oneApiRoot); $nativePerlRoot = [IO.Path]::GetFullPath($nativePerlRoot)",
    "$payload = [ordered]@{ appData = [Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)",
    "  oneApiRoot = $oneApiRoot; nativePerlRoot = $nativePerlRoot",
    "  tools = [ordered]@{ core = Get-MomNativeWindowsBuildTools -Role core;",
    "    io = [ordered]@{ cmake = $io.cmake; cc = $io.cc; ninja = $io.ninja }; openssl = $io.openssl;",
    "    hermes = Get-MomNativeWindowsBuildTools -Role hermes }", "}",
    "ConvertTo-Json -InputObject $payload -Depth 8 -Compress" ];
  return source.join("\n");
}

/** Probe native SDK roles before building. The script path travels through the environment, never interpolation.
 * @param {NodeJS.ProcessEnv} environment @param {LocalSpawn} [spawn] */
function windowsToolPreflight(environment, spawn = spawnSync) {
  const systemRoot = environment["SystemRoot"] || "C:\\Windows", executable = path.win32.join(systemRoot, "System32/WindowsPowerShell/v1.0/powershell.exe"),
    canonicalExecutable = fs.realpathSync(executable), toolsScript = path.join(repo, "scripts/native-windows-tools.ps1");
  ensure(validWindowsPath(executable) && canonicalExecutable.toLowerCase() === executable.toLowerCase(),
    "Windows release requires the canonical system PowerShell executable");
  const encoded = Buffer.from(windowsPreflightSource(), "utf16le").toString("base64"),
    result = spawn(canonicalExecutable, [ "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded ],
      { env: { ...environment, MOM_NATIVE_WINDOWS_TOOLS_SCRIPT: toolsScript }, windowsHide: true, shell: false, timeout: 120000, maxBuffer: 2 << 20 });
  checkNativeCommand(result, "Native Windows tool preflight");
  const output = wslText(result.stdout).trim();
  let payload;
  try { payload = JSON.parse(output); } catch (error) { throw new Error("Native Windows tool preflight returned invalid JSON", { cause: error }); }
  requireBuildFields(payload, [ "appData", "nativePerlRoot", "oneApiRoot", "tools" ], "Native Windows tool preflight");
  ensure(validWindowsPath(payload.appData) && validWindowsPath(payload.oneApiRoot) && validWindowsPath(payload.nativePerlRoot),
    "PowerShell did not return canonical LocalApplicationData and selected native tool roots");
  const appData = fs.realpathSync(payload.appData);
  if (appData.toLowerCase() !== payload.appData.toLowerCase()) { throw new Error("LocalApplicationData resolves through a path alias"); }
  const tools = require("./build-local-native-windows-support").validateWindowsSupportTools(payload.tools, "win32");
  const compilerRelative = path.win32.relative(payload.oneApiRoot, tools.io.cc).split("\\"),
    perlExpected = path.win32.join(payload.nativePerlRoot, "perl", "bin", "perl.exe");
  ensure(compilerRelative.length === 4 && compilerRelative[0]?.toLowerCase() === "compiler" && /^2026\.2(?:\.|$)/i.test(compilerRelative[1] || "") &&
    compilerRelative[2]?.toLowerCase() === "bin" && compilerRelative[3]?.toLowerCase() === "icx-cl.exe" &&
    path.win32.normalize(perlExpected).toLowerCase() === tools.openssl.perl.toLowerCase(),
  "Native Windows relay roots do not contain the exact preflighted Intel compiler and Perl executables");
  return { appData, tools, oneApiRoot: payload.oneApiRoot, nativePerlRoot: payload.nativePerlRoot, powershell: canonicalExecutable };
}

/** Open only a fresh UUID child of the owned bridge directory. @param {string} bridge @param {string} id */
function createBridgeRun(bridge, id) {
  if (!isUuid(id)) { throw new Error("Windows bridge run needs a UUID"); }
  if (!hasBuildDirectoryEntries(bridge, [])) { throw new Error("Inspect the preserved Windows bridge run before retrying: " + bridge); }
  const root = path.win32.join(bridge, "run-" + id);
  if (existingEntry(root)) { throw new Error("Windows bridge run already exists; preserve it: " + root); }
  fs.mkdirSync(root, { mode: 0o700 });
  const stat = fs.lstatSync(root);
  if (!isPlainDirectory(stat)) { throw new Error("Windows bridge run is not a new directory"); }
  return { root, dev: stat.dev, ino: stat.ino };
}

/** Remove just our successful transient bridge directory; retain support/export caches and failures.
 * @param {{root:string,dev:number,ino:number}} run */
function removeSuccessfulBridgeRun(run) {
  const current = existingEntry(run.root);
  if (!current || !isPlainDirectory(current) || current.dev !== run.dev || current.ino !== run.ino) { return false; }
  const names = [ "hermes-sources.tar", "support-input.json", "support-output.json" ];
  if (!hasBuildDirectoryEntries(run.root, names)) { return false; }
  for (const name of names) {
    const file = path.win32.join(run.root, name), stat = fs.lstatSync(file);
    if (!isPlainFile(stat) || stat.nlink !== 1) { return false; }
  }
  for (const name of names) { fs.unlinkSync(path.win32.join(run.root, name)); }
  fs.rmdirSync(run.root);
  return true;
}

/** Windows frontdoor called by build-local-native-command. @param {NodeJS.ProcessEnv} [environment]
 * @param {LocalSpawn} [spawn]
 * @param {{platform?:NodeJS.Platform,arch?:string,nodeVersion?:string,checkout?:string,prepareWsl?:typeof prepareWindowsWslRelease,
 * preflightWindows?:typeof windowsToolPreflight,ensureRoots?:typeof ensureNativeWindowsReleaseRoots,
 * createRun?:(bridge:string,id:string)=>ReturnType<typeof createBridgeRun>,removeRun?:typeof removeSuccessfulBridgeRun,
 * createId?:typeof randomUUID,releaseVersion?:(environment:NodeJS.ProcessEnv)=>string}} [dependencies] */
function launchLocalNativeWindowsRelease(environment = process.env, spawn = spawnSync, dependencies = {}) {
  const platform = dependencies.platform || process.platform, arch = dependencies.arch || process.arch;
  if (platform !== "win32" || arch !== "x64") { throw new Error("The local Windows release frontdoor requires Windows x64"); }
  const version = dependencies.nodeVersion || process.version;
  ensure(version === nodeVersion, "The local Windows release frontdoor requires Node.js " + nodeVersion);
  verifyNodeVersionPin();
  const checkout = dependencies.checkout || repo, releaseVersion = dependencies.releaseVersion || require("./build-release").releaseVersion;
  releaseVersion(environment);
  const jobs = require("./build-local-native-sdk").localBuildJobs(environment);
  const overrides = [];
  for (const name of [ "MOM_RELEASE_VERSION", "MOM_FORCE_REBUILD", "MOM_NATIVE_CACHE" ]) {
    const value = environment[name];
    if (value !== undefined) {
      if (value.length > 128 || /[\r\n\0]/.test(value)) { throw new Error("Invalid portable Windows-to-WSL setting: " + name); }
      overrides.push(name + "=" + value);
    }
  }
  const wsl = (dependencies.prepareWsl || prepareWindowsWslRelease)(checkout, environment, { platform, arch, spawn: /** @type {typeof spawnSync} */ (spawn) }),
    preflight = (dependencies.preflightWindows || windowsToolPreflight)(environment, spawn),
    validRelay = validWindowsPath(preflight.oneApiRoot) && validWindowsPath(preflight.nativePerlRoot);
  if (!validRelay) { throw new Error("Windows preflight did not admit native oneAPI and Perl roots for WSL interop"); }
  const roots = (dependencies.ensureRoots || ensureNativeWindowsReleaseRoots)(localWindowsReleaseRoots(preflight.appData, checkout)),
    id = (dependencies.createId || randomUUID)(), run = (dependencies.createRun || createBridgeRun)(roots.bridge, id),
    envArgs = [ "MOM_AOT_BUILD_ONLY=1", "MOM_BUILD_JOBS=" + jobs, "OMP_NUM_THREADS=" + jobs, "WSLENV=" + relayEnvironment,
      "ONEAPI_ROOT=" + preflight.oneApiRoot, "MOM_NATIVE_PERL_ROOT=" + preflight.nativePerlRoot, ...overrides ];
  const script = path.posix.join(wsl.checkout, "scripts/build-local-native-windows-command.js"),
    args = [ ...wsl.prefix, "/usr/bin/env", ...envArgs, "node", script, "--wsl-launch", wsl.checkout,
      checkout, preflight.powershell, roots.support, roots.exports, run.root ],
    result = spawn(wsl.executable, args, { env: { ...environment, WSLENV: relayEnvironment }, cwd: checkout, windowsHide: true, shell: false, stdio: "inherit" });
  if (result.error) { throw result.error; }
  checkNativeCommand(result, "WSL local Windows release");
  if (!(dependencies.removeRun || removeSuccessfulBridgeRun)(run)) {
    console.error("[native-windows] Preserved completed bridge run with unexpected contents: " + run.root);
  }
  return 0;
}

/** Run wslpath with argv only and require its path to round-trip to the native input. @param {string} option @param {string} input */
function mapWslPath(option, input, spawn = spawnSync) {
  const result = spawn("/usr/bin/wslpath", [ option, input ], { encoding: "utf8", timeout: 30000, maxBuffer: 1 << 20, shell: false });
  checkCommand(result, "WSL path mapping failed for " + option);
  const mapped = String(result.stdout || "").trim();
  if (/\r|\n|\0/.test(mapped)) { throw new Error("WSL path mapping returned multiple or invalid paths"); }
  return mapped;
}

/** @param {string} windowsPath @param {typeof spawnSync} spawn */
function windowsPathToWsl(windowsPath, spawn = spawnSync) {
  if (!validWindowsPath(windowsPath)) { throw new Error("Expected a canonical Windows path to map into WSL"); }
  const mapped = mapWslPath("-u", windowsPath, spawn), back = mapWslPath("-w", mapped, spawn);
  if (!path.posix.isAbsolute(mapped) || path.posix.normalize(mapped) !== mapped || !validWindowsPath(back) ||
      back.toLowerCase() !== windowsPath.toLowerCase()) { throw new Error("Windows path does not round-trip through WSL: " + windowsPath); }
  return mapped;
}

/** @param {string} posixPath @param {typeof spawnSync} spawn */
function wslPathToWindows(posixPath, spawn = spawnSync) {
  ensure(typeof posixPath === "string" && path.posix.isAbsolute(posixPath) && path.posix.normalize(posixPath) === posixPath && !/[\r\n\0]/.test(posixPath),
    "Expected a canonical WSL path to map to Windows");
  const mapped = mapWslPath("-w", posixPath, spawn), back = mapWslPath("-u", mapped, spawn);
  if (!validWindowsPath(mapped) || back !== posixPath) { throw new Error("WSL path does not round-trip to Windows: " + posixPath); }
  return mapped;
}

/** Read a bridge file after requiring a bounded, canonical regular-file snapshot. @param {string} file @param {number} maximum */
function readBoundedJson(file, maximum) {
  const bytes = boundedBytes(file, maximum, "Windows bridge JSON");
  try { return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)); } catch (error) {
    throw new Error("Windows bridge JSON is not valid UTF-8: " + file, { cause: error });
  }
}

/** Preserve original receipts in a WSL-created tar and invoke the existing Windows support bridge.
 * @param {any} input @param {any} [dependencies] */
function runWindowsSupportBridge(input, dependencies = {}) {
  const writeFile = dependencies.writeFile || fs.writeFileSync, run = dependencies.spawn || spawnSync,
    inputPosix = input.inputPosix, outputPosix = input.outputPosix, environment = { ...input.environment, WSLENV: relayEnvironment };
  ensure(validWindowsPath(environment["ONEAPI_ROOT"]) && validWindowsPath(environment["MOM_NATIVE_PERL_ROOT"]),
    "Windows support bridge requires the selected native oneAPI and Perl roots");
  for (const file of [ inputPosix, outputPosix ]) {
    ensure(typeof file === "string" && path.posix.isAbsolute(file) && path.posix.normalize(file) === file && !/[\r\n\0]/.test(file),
      "Windows support bridge state paths must be canonical WSL paths");
  }
  if (existingEntry(outputPosix)) { throw new Error("Windows support bridge output already exists; preserve it"); }
  writeFile(inputPosix, JSON.stringify(input.value) + "\n", { flag: "wx", mode: 0o600 });
  const processPath = input.powershellPosix, scriptWin = input.scriptWindows;
  ensure(typeof processPath === "string" && path.posix.isAbsolute(processPath) && typeof scriptWin === "string" && validWindowsPath(scriptWin),
    "Windows support bridge executable or script path is invalid");
  const map = dependencies.windowsPathToWsl || windowsPathToWsl;
  ensure(map(input.inputWindows, run) === inputPosix && map(input.outputWindows, run) === outputPosix,
    "Windows support bridge file paths do not round-trip through WSL");
  const result = run(processPath, [ "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", scriptWin,
    "-InputFile", input.inputWindows, "-OutputFile", input.outputWindows ], { env: environment, shell: false, stdio: "inherit" });
  checkNativeCommand(result, "Windows native support/Core bridge");
  return readBoundedJson(outputPosix, 16 << 20);
}

/** Validate only the original Windows bridge result, then map its file roots without rewriting receipts.
 * @param {unknown} value @param {any} input @param {any} [dependencies] */
function admitWindowsBridgeResult(value, input, dependencies = {}) {
  const { controllerSupport: native, coreArchive: archive, coreReceipt: { path: receipt, sha256 }} = windowsSupportResult(value,
      { supportWorkspace: input.supportWorkspace, exportWorkspace: input.exportWorkspace }),
    controllerSupport = controllerReferences(native.localBuildId, native.io, native.hermes),
    map = dependencies.windowsPathToWsl || windowsPathToWsl, spawn = dependencies.spawn || spawnSync,
    coreArchive = map(archive, spawn), coreReceipt = map(receipt, spawn);
  for (const row of [ controllerSupport.io, controllerSupport.hermes ]) { row.root = map(row.root, spawn); }
  const receiptStat = existingEntry(coreReceipt);
  ensure(receiptStat && isPlainFile(receiptStat) && fs.realpathSync(coreReceipt) === coreReceipt &&
    fileHash(coreReceipt) === sha256 && path.posix.dirname(coreArchive) === path.posix.dirname(coreReceipt) &&
    [ controllerSupport.io, controllerSupport.hermes ].every(({ root }) => {
      const stat = existingEntry(root);
      return stat && isPlainDirectory(stat) && fs.realpathSync(root) === root;
    }),
  "Mapped Windows support handoffs or original Core receipt failed WSL-side admission");
  return { controllerSupport, coreArchive, coreReceipt: { path: coreReceipt, sha256 }};
}

/** Require the default native workspace to live on Linux ext4, never DrvFs. @param {string} workspace @param {Pick<typeof fs,"statfsSync">} [fileSystem] */
function verifyExt4WorkspaceParent(workspace, fileSystem = fs) {
  ensure(path.isAbsolute(workspace) && path.resolve(workspace) === workspace && workspace !== "/mnt" && !workspace.startsWith("/mnt/"),
    "WSL native build workspace must use the Linux filesystem, not a Windows mount");
  const type = fileSystem.statfsSync(path.dirname(workspace)).type;
  if (type !== 0xef53) { throw new Error("WSL native build workspace parent must be ext4"); }
}

/** @param {typeof import("./build-local-native-sdk")} local @param {NodeJS.ProcessEnv} overrides */
function wslBuildEnvironment(local, overrides) {
  const env = { ...process.env, ...overrides }, jobs = local.localBuildJobs(env);
  return { jobs, environment: /** @type {NodeJS.ProcessEnv} */ ({ ...env, MOM_AOT_BUILD_ONLY: "1",
    MOM_BUILD_JOBS: String(jobs), OMP_NUM_THREADS: String(jobs), MOM_LOCAL_NATIVE_SCOPE: "1" }) };
}

/** Build, package and transactionally publish the WSL Windows candidate while the outer scope and flock remain held.
 * @param {Record<typeof wslFields[number],string>} input
 * @param {any} [dependencies] */
async function runLocalWindowsWslRelease(input, dependencies = {}) {
  const verifyScope = dependencies.verifyScope || require("./build-local-native-sdk").verifyCurrentMemoryScope;
  verifyScope();
  ensure((dependencies.platform || process.platform) === "linux" && (dependencies.arch || process.arch) === "x64",
    "The local Windows release worker requires Linux x64 under WSL2");
  if ((dependencies.observedNodeVersion || process.version) !== nodeVersion) { throw new Error("WSL requires pinned build Node.js " + nodeVersion); }
  verifyNodeVersionPin();
  const workerEnvironment = { ...process.env, ...(dependencies.environment || {}) };
  if (workerEnvironment["MOM_NATIVE_BUILD_LOCK"] !== "1") { throw new Error("The WSL Windows release worker requires the held Engineering build lock"); }
  ensure(validWindowsPath(workerEnvironment["ONEAPI_ROOT"]) && validWindowsPath(workerEnvironment["MOM_NATIVE_PERL_ROOT"]),
    "The WSL Windows release worker requires the selected native oneAPI and Perl roots");
  const args = requireBuildFields(input, wslFields, "WSL Windows release worker input");
  ensure(args["checkout"] === fs.realpathSync(repo) && wslFields.slice(1).every(key => validWindowsPath(args[key])),
    "WSL Windows release worker paths are not canonical native roots for this checkout");
  validateWindowsNativeRoots({ supportWorkspace: args["supportWorkspace"], exportWorkspace: args["exportWorkspace"],
    bridgeRunWindows: args["bridgeRunWindows"] });
  const spawn = dependencies.spawn || spawnSync, toWsl = dependencies.windowsPathToWsl || windowsPathToWsl,
    toWindows = dependencies.wslPathToWindows || wslPathToWindows, mappedCheckout = toWindows(repo, spawn);
  ensure(mappedCheckout.toLowerCase() === args["checkoutWindows"].toLowerCase(),
    "WSL checkout does not map back to the Windows-preflighted checkout");
  const local = dependencies.local || require("./build-local-native-sdk"),
    { jobs, environment } = wslBuildEnvironment(local, dependencies.environment),
    validateReleaseVersion = dependencies.releaseVersion || require("./build-release").releaseVersion;
  Object.assign(environment, { MOM_NATIVE_BUILD_LOCK: "1", WSLENV: relayEnvironment });
  validateReleaseVersion(environment);
  const linuxApi = dependencies.linuxApi || require("./build-local-native-linux-sdk"),
    tools = (dependencies.localTools || local.localTools)(environment),
    preflight = dependencies.preflight || linuxApi.preflightLocalLinuxSdk,
    initialPreflight = preflight({ environment, tools }),
    workspace = (dependencies.defaultWorkspace || local.defaultWorkspace)();
  (dependencies.verifyExt4 || verifyExt4WorkspaceParent)(workspace);
  local.admitWorkspace(workspace, repo);
  const stage = path.join(workspace, "windows-release-work"), logger = dependencies.console || console;
  // A failed application occupies one slot. Refuse retry before dependency or archive work.
  ensure(!existingEntry(stage), "Inspect preserved local Windows release stage before retrying: " + stage);
  const node = (dependencies.prepareNode || require("./build-local-native-command").prepareLocalWslNode)(workspace, { verifyScope, environment });
  if (!record(node) || typeof node["version"] !== "string" || !/^\d+\.\d+\.\d+$/.test(node["version"]) ||
      typeof node["binary"] !== "string" || !path.isAbsolute(node["binary"]) ||
      !isSha256(node["sha256"])) { throw new Error("WSL Node dependency admission did not return its pinned Linux esbuild binary"); }
  environment["ESBUILD_BINARY_PATH"] = node["binary"];
  process.env["ESBUILD_BINARY_PATH"] = node["binary"];
  // Re-run lightweight host admission with the exact bundler environment used by every producer.
  const ready = preflight({ environment, tools });
  ensure(!initialPreflight.tools || JSON.stringify(initialPreflight.tools) === JSON.stringify(ready.tools),
    "Linux tool selection changed during WSL node bootstrap");
  const prerequisites = (dependencies.buildPrerequisites || linuxApi.buildLocalNativePrerequisites)({ workspace }, { environment, tools });
  ensure(prerequisites && prerequisites.workspace === workspace && prerequisites.source?.workspace === workspace && prerequisites.source?.jobs === jobs &&
    (!prerequisites.tools || JSON.stringify(prerequisites.tools) === JSON.stringify(tools)) &&
    prerequisites.paths?.hermesSource === local.supportPaths(workspace).hermesSource,
  "Local Linux prerequisite graph returned another workspace, tool cohort or Hermes source root");

  const fsApi = dependencies.fs || fs, sourceRoot = prerequisites.paths.hermesSource,
    hash = dependencies.fileHash || fileHash,
    ci = dependencies.nativeCi || { ...require("./native-ci-job"), ...require("./build-local-native-windows-support-command") },
    hermesSourceName = path.basename(sourceRoot), fetchFile = path.join(sourceRoot, "fetch.json"), rootsFile = path.join(sourceRoot, "roots.json"),
    roots = (dependencies.readJson || readBuildJson)(rootsFile),
    originalRoot = roots?.hermes, archiveWindows = path.win32.join(args["bridgeRunWindows"], "hermes-sources.tar"),
    archivePosix = toWsl(archiveWindows, spawn),
    fetchSha256 = hash(fetchFile), rootsSha256 = hash(rootsFile);
  ensure(ci.windowsHermesSourceName(hermesSourceName) && ci.canonicalHermesOriginalRoot(originalRoot) &&
    fsApi.lstatSync(path.join(sourceRoot, "roots/hermes/config"), { throwIfNoEntry: false })?.isFile(),
  "Local Hermes source cohort lacks its original canonical roots receipt");
  (dependencies.packState || ci.packState)(archivePosix, workspace, [ hermesSourceName ], 5 * 60 * 1000);
  const memberNames = (dependencies.listState || ci.listState)(archivePosix, [ hermesSourceName ]);
  ensure(memberNames.includes(hermesSourceName + "/fetch.json") && memberNames.includes(hermesSourceName + "/roots.json") &&
    memberNames.includes(hermesSourceName + "/roots/hermes/config") &&
    hash(fetchFile) === fetchSha256 && hash(rootsFile) === rootsSha256,
  "Hermes transfer did not preserve the admitted original source receipts");
  const archiveSha256 = hash(archivePosix),
    bridgeRunPosix = path.posix.dirname(archivePosix), inputPosix = path.posix.join(bridgeRunPosix, "support-input.json"),
    outputPosix = path.posix.join(bridgeRunPosix, "support-output.json"), inputWindows = path.win32.join(args["bridgeRunWindows"], "support-input.json"),
    outputWindows = path.win32.join(args["bridgeRunWindows"], "support-output.json"),
    powershellPosix = toWsl(args["powershellWindows"], spawn),
    scriptPosix = path.join(repo, "scripts/build-local-native-windows-support.ps1"),
    scriptWindows = toWindows(scriptPosix, spawn);
  ensure(toWindows(archivePosix, spawn).toLowerCase() === archiveWindows.toLowerCase() &&
    fsApi.statSync(bridgeRunPosix).isDirectory() && fsApi.realpathSync(bridgeRunPosix) === bridgeRunPosix,
  "Native bridge directory is not the exact WSL-mapped LocalApplicationData run root");
  const bridgeValue = { workspace: args["supportWorkspace"], exportWorkspace: args["exportWorkspace"],
      hermesArchive: { path: archiveWindows, sha256: archiveSha256, rootName: hermesSourceName, originalRoot }},
    bridgeRaw = (dependencies.runWindowsBridge || runWindowsSupportBridge)({ inputPosix, outputPosix, inputWindows, outputWindows,
      value: bridgeValue, powershellPosix, scriptWindows, environment }, { spawn }),
    bridge = admitWindowsBridgeResult(bridgeRaw, { supportWorkspace: args["supportWorkspace"], exportWorkspace: args["exportWorkspace"] },
      { windowsPathToWsl: toWsl, spawn }),
    stageStat = existingEntry(stage);
  if (stageStat) { throw new Error("Inspect preserved local Windows release stage before retrying: " + stage); }
  fs.mkdirSync(stage, { mode: 0o700 });
  const ownedStage = fs.lstatSync(stage), sdkOutput = path.join(stage, "windows-sdk"), distributionRoot = path.join(stage, "release-work"),
    candidate = path.join(distributionRoot, "candidate");
  let published = false;
  try {
    const buildWindowsSdk = dependencies.buildWindowsSdk || require("./build-local-native-windows-sdk").buildLocalNativeWindowsSdk,
      sdk = await buildWindowsSdk({ workspace, tools, linuxSdk: prerequisites.source, controllerSupport: bridge.controllerSupport,
        coreArchive: bridge.coreArchive, output: sdkOutput }, { verifyScope, environment });
    if (!sdk || sdk.workspace !== workspace || sdk.configFile !== path.join(sdkOutput, "native-windows-sdk.json") || sdk.tools &&
        JSON.stringify(sdk.tools) !== JSON.stringify(tools)) { throw new Error("Local Windows SDK producer returned an unexpected release descriptor"); }
    fs.mkdirSync(distributionRoot, { mode: 0o700 });
    const distribution = dependencies.buildDistribution || require("./build-local-native-command").buildLocalNativeDistribution,
      result = distribution(sdk, candidate, environment, { verifyScope }), publish = dependencies.publish || require("./build-local-native-command").publishLocalDistribution,
      output = publish(result, repo);
    published = true;
    logger.log("[native-windows] Built " + output.archive + "\n[native-windows] SHA256 " + output.sha256 + "; build audited, not runtime/publication qualified.");
    return output;
  } finally {
    if (published) {
      const current = existingEntry(stage);
      if (current && isPlainDirectory(current) && current.dev === ownedStage.dev && current.ino === ownedStage.ino) {
        fs.rmSync(stage, { recursive: true });
      } else { logger.error("[native-windows] Preserved changed release stage: " + stage); }
    } else { logger.error("[native-windows] Preserved failed release stage: " + stage); }
  }
}

/** Preflight before entering the locked scope. The WSL worker keeps the lock during Windows interop.
 * @param {Record<typeof wslFields[number],string>} input */
function launchWslBootstrap(input) {
  ensure(process.platform === "linux" && process.arch === "x64", "The WSL bootstrap requires Linux x64");
  const local = require("./build-local-native-sdk"), environment = process.env,
    version = require("./build-release").releaseVersion(environment);
  if (process.version !== nodeVersion) { throw new Error("WSL requires pinned build Node.js " + nodeVersion); }
  verifyNodeVersionPin();
  const values = requireBuildFields(input, wslFields, "WSL Windows bootstrap input");
  if (values["checkout"] !== fs.realpathSync(repo)) { throw new Error("WSL checkout does not match the Windows-preflighted mapped repository"); }
  const jobs = String(local.localBuildJobs(environment)),
    env = { ...environment, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: jobs, OMP_NUM_THREADS: jobs, MOM_RELEASE_VERSION: version },
    tools = local.localTools(env);
  require("./build-local-native-linux-sdk").preflightLocalLinuxSdk({ environment: env, tools });
  // Only the scoped worker and its children may skip creating per-stage scopes.
  const worker = wslBuildEnvironment(local, env).environment,
    args = local.lockedReleaseArgs(tools.systemdRun, local.localMemoryMax(worker), __filename, "--wsl-build",
      wslFields.map(key => values[key])),
    result = spawnSync("/usr/bin/bash", args, { cwd: repo, env: worker, stdio: "inherit", shell: false });
  if (result.error) { throw result.error; }
  return result.status ?? 1;
}

/** Windows uses --wsl-launch and the scoped worker uses --wsl-build. @param {string[]} argv */
function main(argv) {
  const [ mode, ...args ] = argv;
  ensure((mode === "--wsl-launch" || mode === "--wsl-build") && args.length === wslFields.length,
    "Internal WSL release mode; use the existing native release entrypoint");
  const input = /** @type {Record<typeof wslFields[number],string>} */ (
    Object.fromEntries(wslFields.map((name, index) => [ name, args[index] ])));
  if (mode === "--wsl-launch") {
    const status = launchWslBootstrap(input);
    if (status !== 0) { process.exitCode = status; }
    return;
  }
  void runLocalWindowsWslRelease(input).catch(error => {
    console.error("[native-windows] " + (error instanceof Error ? error.message : String(error)));
    process.exitCode = 1;
  });
}

runCliMain(require.main === module, main);

module.exports = { localWindowsReleaseRoots, ensureNativeWindowsReleaseRoots, launchLocalNativeWindowsRelease,
  windowsPreflightSource,
  windowsPathToWsl, wslPathToWindows, readBoundedJson, runWindowsSupportBridge, admitWindowsBridgeResult,
  runLocalWindowsWslRelease, main, nodeVersion };
