"use strict";

// Explicit Linux source/LLVM bootstrap slice. This is not a release build or package step.
const fs = require("node:fs"), path = require("node:path"), os = require("node:os"),
  { spawnSync } = require("node:child_process");
const { isDeepStrictEqual } = require("node:util");
const { prepareSdkSources, verifyPreparedSdkSources, verifyPreparedRoots, sdkComponents } =
  require("./prepare-native-sdk-sources");
const { isPlainFile, isPlainDirectory, existingEntry, checkCommand, admitMarkedWorkspace, regularFile,
  recordedParallelJobs, writeJsonExclusive, canonicalBuildDirectory, hasExactBuildFields, buildPathsOverlap, fileHash,
  readBuildJson, readCanonicalBuildJson, safeAbsolutePath, boundedArray, checkBuild, ensureCanonicalDirectory, isRecord,
  runChecked, runCliMain, resolvedPath, nativeBuildJobs: localBuildJobs } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { archiveName } = require("./native-llvm-sdk");
const { linuxLlvmPhases, linuxLlvmRecipe, verifyLinuxLlvmAdmission } = require("./build-native-llvm-sdk");
const { zstdPin } = require("./build-native-zstd");
const { verifyBuildArchives, verifyIoArchives, verifySysrootPackages } = require("./fetch-native-sdk-sources");
const { prepareLinuxSysroot, applyLinuxSysrootEnvironment, linuxSysrootToolchain } = require("./native-linux-sysroot");
const ciSources = require("./native-ci-linux-sources"),
  { auditIoOpenSsl } = require("./native-ci-linux-release"),
  dpcppInputs = require("./native-dpcpp-cuda-inputs");

const repo = fs.realpathSync(path.resolve(__dirname, "..")), markerName = ".mom-native-sdk-workspace.json",
  gib = 1024 ** 3, oneapiCompilerRoot = "/opt/intel/oneapi/compiler";

const fetcher = path.join(repo, "scripts/fetch-native-sdk-sources.js");

/** Producers that run CI's own support/ROCm recipes, whose admissions accept only CI's 2 or 4 jobs. @param {number} jobs */
function ciRecipeJobs(jobs) { return jobs >= 4 ? 4 : 2; }

/** Aggregate no-swap scope cap in bytes: the proven 4 GiB for two jobs plus 3 GiB for each further job. Release
 * LLVM/DPC++ compiles peak near 1.5 GiB, while their static tool and SYCL links take 2-3 GiB and are not pooled
 * separately, so every added Ninja slot may hold a link. A cap above physical memory could not protect the host.
 * @param {NodeJS.ProcessEnv} [environment] @param {number} [totalMemory] */
function localMemoryMax(environment = process.env, totalMemory = os.totalmem()) {
  const jobs = localBuildJobs(environment), bytes = (4 + 3 * Math.max(0, jobs - 2)) * gib;
  ensure(bytes <= totalMemory,
    `MOM_BUILD_JOBS=${jobs} needs a ${bytes / gib} GiB memory scope, but this host has ${(totalMemory / gib).toFixed(1)} GiB`);
  return bytes;
}

function defaultWorkspace() {
  let parent;
  try { parent = fs.realpathSync(os.homedir()); } catch { throw new Error("Cannot resolve the home directory for the default native SDK workspace"); }
  for (const name of [ "cache", "mom" ]) {
    parent = path.join(parent, name);
    ensureCanonicalDirectory(parent, "Default native SDK workspace parent", { create: true });
  }
  return path.join(parent, "native-sdk");
}

/** Resolve PATH tools to immutable absolute executable paths. @param {string} name @param {string} searchPath */
function findExecutable(name, searchPath) {
  for (const directory of searchPath.split(path.delimiter)) {
    if (!directory || !path.isAbsolute(directory)) { continue; }
    const candidate = path.join(directory, name);
    try {
      const real = fs.realpathSync(candidate), stat = fs.statSync(real);
      fs.accessSync(real, fs.constants.X_OK);
      if (stat.isFile()) { return real; }
    } catch { /* try the next PATH entry */ }
  }
  throw new Error("Missing executable prerequisite: " + name);
}

/** @param {string} file */
function executableVersion(file) {
  const result = runChecked(file, [ "--version" ], { timeout: 30000, maxBuffer: 1 << 20 },
    "Cannot identify required compiler: " + file);
  return (result.stdout || "") + (result.stderr || "");
}

function trustedSystemdRun() {
  const file = "/usr/bin/systemd-run", stat = existingEntry(file);
  ensure(stat && isPlainFile(stat) && fs.realpathSync(file) === file && stat.uid === 0 && (stat.mode & 0o022) === 0,
    "A root-owned, non-writable /usr/bin/systemd-run is required to enforce native SDK limits");
  fs.accessSync(file, fs.constants.X_OK);
  return file;
}

/** @param {NodeJS.ProcessEnv} environment @param {typeof executableVersion} versionOf */
function localTools(environment, versionOf = executableVersion) {
  let compilerDirectory;
  try { compilerDirectory = fs.realpathSync(path.join(oneapiCompilerRoot, "latest", "bin")); } catch { throw new Error("Intel oneAPI DPC++ compiler 2026.2 is missing; run scripts/install-dev.sh --component base,oneapi --jobs 2 --keep-workspace explicitly."); }
  const expectedDirectory = path.join(oneapiCompilerRoot, "2026.2", "bin");
  ensure(compilerDirectory === expectedDirectory,
    "Intel oneAPI compiler/latest must resolve to 2026.2; run scripts/install-dev.sh --component base,oneapi --jobs 2 --keep-workspace explicitly.");
  /** @param {string} name */
  const compiler = name => {
    const file = path.join(compilerDirectory, name);
    try { if (!fs.statSync(file).isFile()) { throw new Error("not a file"); } fs.accessSync(file, fs.constants.X_OK); } catch { throw new Error("Intel oneAPI DPC++ compiler 2026.2 is incomplete; run scripts/install-dev.sh --component base,oneapi --jobs 2 --keep-workspace explicitly."); }
    ensure(/Intel\(R\) oneAPI DPC\+\+\/C\+\+ Compiler 2026\.2(?:\.|\b)/.test(versionOf(file)),
      "Expected Intel oneAPI DPC++ compiler 2026.2 at " + file + "; run scripts/install-dev.sh --component base,oneapi --jobs 2 --keep-workspace explicitly.");
    // Keep icpx as the selected invocation alias even if it resolves to icx.
    return file;
  };
  return { git: findExecutable("git", environment["PATH"] || ""), cmake: findExecutable("cmake", environment["PATH"] || ""),
    ninja: findExecutable("ninja", environment["PATH"] || ""), systemdRun: trustedSystemdRun(),
    cc: compiler("icx"), cxx: compiler("icpx") };
}

/** Create or admit only the marked workspace for this checkout; never clear unknown contents.
 * @param {string} workspace @param {string} checkout */
function admitWorkspace(workspace, checkout) {
  ensure(resolvedPath(workspace) && !buildPathsOverlap(workspace, checkout),
    "Native SDK workspace must be a canonical absolute directory outside the checkout");
  admitMarkedWorkspace(workspace, markerName, { version: 1, checkout }, "Native SDK workspace");
  ensureCanonicalDirectory(path.join(workspace, "sources"), "Native SDK workspace sources path", { create: true });
  return workspace;
}

/** Recheck every compiler source root around both the in-process and scoped inventory audits.
 * @param {string} file @param {string} output @param {(file:string,target:"compiler")=>unknown} verify */
function verifyCompilerSources(file, output, verify) {
  verifyPreparedSourceRoots(file, output, "compiler");
  verify(file, "compiler");
  verifyPreparedSourceRoots(file, output, "compiler");
}

/** Resolve the tools once for all support components. */
function localSupportTools() {
  return { ...ciSources.ioBuildTools(), hermes: ciSources.hermesBuildTools(),
    zstd: ciSources.linuxZstdTools(), openmp: ciSources.openmpBuildTools() };
}

/** @param {ReturnType<typeof supportPaths>} paths */
function supportInputs(paths) {
  return { hermes: { source: paths.hermesSource, sdkRoot: paths.hermesSdk },
    io: { source: paths.buildInputs, ioSource: paths.ioSource, ioSdk: paths.ioSdk,
      opensslSdk: paths.opensslSdk, opensslTools: paths.opensslTools },
    zstd: { source: paths.zstdSource, archive: path.join(paths.zstdSource, "zstd-" + zstdPin.version + ".tar.gz"),
      sdkRoot: paths.zstdSdk, toolsFile: paths.zstdTools },
    openmp: { source: paths.buildInputs, archive: path.join(paths.buildInputs, archiveName),
      sdkRoot: paths.openmpSdk, toolsFile: paths.openmpTools }};
}

/** Resolve a fixed, script-owned layout without accepting path names from a receipt.
 * @template {string} K @param {string} root @param {Record<K,string>} layout */
function localPaths(root, layout) {
  return /** @type {Record<K,string>} */ (Object.fromEntries(
    Object.entries(layout).map(([ key, name ]) => [ key, path.join(root, name) ])));
}

/** @param {string} workspace */
function supportPaths(workspace) {
  return { workspace, ...localPaths(workspace, {
    compilerFetch: "compiler-fetch", compilerSources: "compiler-sources", linuxSources: "linux-sources",
    buildInputs: "llvm-inputs", llvmSdk: "llvm21", dpcppCudaRoot: "dpcpp-cuda-inputs",
    hermesSource: "hermes-fetch", hermesSdk: "hermes-sdk", ioSource: "io-fetch", ioSdk: "io-sdk",
    opensslSdk: "openssl-sdk", opensslTools: "openssl-tools.json", zstdSource: "zstd-fetch",
    zstdSdk: "zstd-sdk", zstdTools: "zstd-tools.json", openmpSdk: "openmp-sdk", openmpTools: "openmp-tools.json",
    sysrootFetch: "sysroot-fetch", sysroot: "linux-sysroot",
  }) };
}

/** Fetch the pinned glibc sysroot packages once (networked, from the mirror release), prepare or
 * re-admit the sysroot inside the workspace, and return the environment that selects it for every
 * Linux producer. The sysroot tree is deterministic, so an existing one is admitted, never rebuilt.
 * @param {string} workspace @param {NodeJS.ProcessEnv} environment @param {typeof runCommand} [run] */
function ensureLocalLinuxSysroot(workspace, environment, run = runCommand) {
  const paths = supportPaths(workspace);
  if (!canonicalBuildDirectory(paths.sysrootFetch, "Linux sysroot package cohort", true)) {
    run(process.execPath, [ fetcher, "sysroot", paths.sysrootFetch, "--allow-network" ],
      { label: "pinned glibc sysroot package fetch", env: { ...environment, MOM_AOT_BUILD_ONLY: "1" }, cwd: repo });
  }
  verifySysrootPackages(paths.sysrootFetch);
  if (!canonicalBuildDirectory(paths.sysroot, "Linux sysroot", true)) { prepareLinuxSysroot(paths.sysrootFetch, paths.sysroot); }
  return applyLinuxSysrootEnvironment({ ...environment, MOM_LINUX_SYSROOT: paths.sysroot });
}

/** @param {ReturnType<typeof supportPaths>} paths */
function localSourceFiles(paths) {
  return ciSources.linuxSourceFiles(paths.compilerFetch, paths.linuxSources, paths.compilerSources);
}

/** Workspace paths shaped for the shared DPC++/CUDA producer and auditor.
 * @param {ReturnType<typeof supportPaths>} paths @returns {import("./native-dpcpp-cuda-inputs").DpcppCudaInputState} */
function localDpcppCudaState(paths) {
  return { workspaceRoot: paths.workspace, ...dpcppInputs.dpcppCudaOutputs(paths.dpcppCudaRoot,
    path.join(paths.workspace, ".dpcpp-cuda-cmake-probe"), "cuda-nvcc-probe.txt"),
  linux: localSourceFiles(paths) };
}

/** @typedef {Pick<ReturnType<typeof supportPaths>, "workspace" | "compilerFetch" | "compilerSources" | "buildInputs" | "llvmSdk">} SdkSourceContext */

/** Keep the public source result narrow when deriving it from the full workspace.
 * @param {SdkSourceContext} paths */
function compilerSource({ workspace, compilerFetch, compilerSources, buildInputs, llvmSdk }) {
  return { workspace, compilerFetch, compilerSources, buildInputs, llvmSdk };
}

/** Linux and WSL both consume a source-LLVM result with additional provenance fields.
 * @param {Partial<Record<keyof SdkSourceContext, unknown>>} source @param {SdkSourceContext} paths */
function matchesSourcePaths(source, paths) {
  return source.compilerFetch === paths.compilerFetch && source.compilerSources === paths.compilerSources &&
    source.buildInputs === paths.buildInputs && source.llvmSdk === paths.llvmSdk;
}

/** @param {ReturnType<typeof supportPaths>} paths */
function compilerInputs(paths) {
  const { dpcppRoot, cudaRoot, manifest } = localDpcppCudaState(paths);
  return { workspace: paths.workspace, dpcppRoot, cudaRoot, manifest };
}

/** Reconstruct the shared compiler paths without acquiring or repairing any inputs.
 * @param {string} workspace */
function localCompilerContextFromWorkspace(workspace) {
  const paths = supportPaths(workspace);
  return { source: compilerSource(paths), inputs: compilerInputs(paths) };
}

/** Installed vendor SDKs are prerequisites, never silently provisioned by the local bootstrap.
 * @param {{dpcpp:string,cuda:string}} [roots] */
function localDpcppCudaRoots(roots = { dpcpp: "/opt/dpcpp", cuda: "/usr/local/cuda-12.9" }) {
  if (!roots || !path.isAbsolute(roots.dpcpp) || !path.isAbsolute(roots.cuda)) { throw new Error("DPC++/CUDA roots must be absolute installed paths"); }
  for (const [ name, root ] of Object.entries(roots)) {
    const stat = existingEntry(root);
    ensure(stat && isPlainDirectory(stat) && fs.realpathSync(root) === root,
      `Pinned ${name === "dpcpp" ? "DPC++" : "CUDA 12.9"} inputs are missing; install them explicitly with scripts/install-dev.sh --component dpcpp,cuda --jobs 4 --keep-workspace.`);
  }
  return roots;
}

/** @param {string} workspace @param {string} [checkout] */
function verifyWorkspaceMarker(workspace, checkout = repo) {
  admitMarkedWorkspace(workspace, markerName, { version: 1, checkout }, "Native SDK workspace", { create: false });
}

/** Reuse the compiler-fetch superset roots to prepare Linux runtime sources without changing
 * the already-admitted compiler source tree. All Git/tar subprocesses inherit the caller's scope.
 * @param {string} workspace @param {{environment?: NodeJS.ProcessEnv,
 *   assertFetch?: (...args: any[]) => unknown, verifyCompiler?: (file: string, output: string, verify: typeof verifyPreparedSdkSources) => unknown,
 *   prepare?: (target: string, input: Record<string, string>, output: string, environment: NodeJS.ProcessEnv) => unknown,
 *   verifyLinux?: (...args: any[]) => unknown}} [dependencies] */
function prepareOrAdmitLinuxSources(workspace, dependencies = {}) {
  verifyWorkspaceMarker(workspace);
  const paths = supportPaths(workspace), state = localSourceFiles(paths),
    env = { ...(dependencies.environment || process.env), MOM_AOT_BUILD_ONLY: "1" }, git = fs.realpathSync("/usr/bin/git"),
    assertFetch = dependencies.assertFetch || ciSources.assertSdkFetchProvenance,
    verifyCompiler = dependencies.verifyCompiler || verifyCompilerSources,
    prepare = dependencies.prepare || prepareSdkSources,
    verifyLinux = dependencies.verifyLinux || ciSources.verifyLinuxSources;
  fs.accessSync(git, fs.constants.X_OK);
  canonicalBuildDirectory(paths.compilerFetch, "Pinned compiler source roots", true);
  regularFile(state.fetchReceipt, "Pinned compiler source fetch receipt"); regularFile(state.rootsFile, "Pinned compiler source roots receipt");
  const receipt = readBuildJson(state.fetchReceipt), roots = readBuildJson(state.rootsFile);
  assertFetch(receipt, roots, "compiler", state.source);
  const [ linuxPlan ] = ciSources.linuxSourcePreparationPlan(state, roots);
  ensure(linuxPlan && linuxPlan.target === "linux" && linuxPlan.output === paths.linuxSources,
    "Pinned Linux source preparation plan does not bind the stable workspace output");
  verifyCompiler(state.compilerPreparedReceipt, state.compilerPrepared, verifyPreparedSdkSources);
  if (!canonicalBuildDirectory(paths.linuxSources, "Prepared Linux sources", true)) {
    prepare("linux", /** @type {Record<string, string>} */ (linuxPlan.roots), linuxPlan.output, env);
  }
  verifyPreparedSourceRoots(state.preparedReceipt, paths.linuxSources, "linux");
  verifyLinux({ env }, state, git);
  verifyCompiler(state.compilerPreparedReceipt, state.compilerPrepared, verifyPreparedSdkSources);
  verifyPreparedSourceRoots(state.preparedReceipt, paths.linuxSources, "linux");
  return paths.linuxSources;
}

/** Prepare the Windows-patched view from the same admitted compiler-fetch superset.
 * Keep it separate from Linux: their reviewed patch lists differ. Original fetch and
 * compiler receipts are never rewritten, and an occupied invalid output is preserved.
 * @param {string} workspace
 * @param {{environment?:NodeJS.ProcessEnv,admitLinux?:typeof prepareOrAdmitLinuxSources,
 * prepare?:typeof prepareSdkSources,verify?:typeof verifyPreparedSdkSources}} [dependencies] */
function prepareOrAdmitWindowsSources(workspace, dependencies = {}) {
  const admit = dependencies.admitLinux || prepareOrAdmitLinuxSources;
  admit(workspace, { environment: dependencies.environment || process.env });
  const { rootsFile, fetchReceipt, compilerPreparedReceipt } = localSourceFiles(supportPaths(workspace)),
    output = path.join(workspace, "windows-sources"), receipt = path.join(output, "sources.json"),
    unchanged = [ rootsFile, fetchReceipt, compilerPreparedReceipt ].map(file => [ file, fileHash(file) ]),
    roots = readBuildJson(rootsFile), selected = Object.fromEntries(Object.keys(sdkComponents("windows")).map(name => [ name, roots[name] ])),
    env = { ...(dependencies.environment || process.env), MOM_AOT_BUILD_ONLY: "1" },
    verify = dependencies.verify || verifyPreparedSdkSources;
  if (!canonicalBuildDirectory(output, "Prepared Windows sources", true)) {
    (dependencies.prepare || prepareSdkSources)("windows", selected, output, env);
  }
  verifyPreparedSourceRoots(receipt, output, "windows");
  verify(receipt, "windows");
  const receiptSha256 = fileHash(receipt);
  // Recheck the source cohort after preparation as well as before invoking Git/tar.
  admit(workspace, { environment: env });
  for (const [ file, sha256 ] of unchanged) {
    if (!file || fileHash(file) !== sha256) { throw new Error("Original compiler source receipt changed during Windows preparation"); }
  }
  verifyPreparedSourceRoots(receipt, output, "windows");
  verify(receipt, "windows");
  if (fileHash(receipt) !== receiptSha256) { throw new Error("Windows source receipt changed during admission"); }
  return { workspace, root: output, receipt, receiptSha256 };
}

/** Bind every prepared component to its expected real directory before and after source admission.
 * @param {string} file @param {string} output @param {"linux" | "windows" | "compiler"} target */
function verifyPreparedSourceRoots(file, output, target) {
  regularFile(file, "Prepared " + target + " source receipt");
  const receipt = /** @type {{version?: number, target?: string, status?: string, prepared?: Record<string, {root?: string}>}} */ (readBuildJson(file)),
    names = Object.keys(sdkComponents(target)).sort(), prepared = receipt?.prepared;
  ensure(receipt?.version === 2 && receipt.target === target && receipt.status === "PASS" && prepared &&
    hasExactBuildFields(prepared, names),
  "Prepared " + target + " source receipt has an unexpected component cohort");
  for (const name of names) {
    const expected = path.join(output, name), stat = existingEntry(expected);
    ensure(prepared[name]?.root === expected && stat && isPlainDirectory(stat) && fs.realpathSync(expected) === expected,
      "Prepared " + target + " source root is not its expected real directory: " + name);
  }
}

/** Prepare/admit source receipts around the shared DPC++/CUDA input producer or its stable cache.
 * @param {string} workspace
 * @param {{environment?:NodeJS.ProcessEnv, installedRoots?:{dpcpp:string,cuda:string},
 *   prepareSources?:(workspace:string)=>unknown, verifyLinux?:(paths:{env:NodeJS.ProcessEnv},state:import("./native-ci-linux-sources").LinuxPreparedSources,git:string)=>unknown,
 *   stageInputs?:(state:import("./native-dpcpp-cuda-inputs").DpcppCudaInputState,roots:{dpcpp:string,cuda:string},
 *     origin:import("./native-dpcpp-cuda-inputs").PreparedDpcppCudaSourceOrigin,env:NodeJS.ProcessEnv)=>unknown,
 *   auditInputs?:(state:import("./native-dpcpp-cuda-inputs").DpcppCudaInputState,record:any)=>unknown}} [dependencies] */
function stageLocalCompilerInputs(workspace, dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local DPC++/CUDA input staging currently requires Linux x64"); }
  canonicalBuildDirectory(workspace, "Native SDK workspace", true);
  const root = admitWorkspace(workspace, repo), paths = supportPaths(root), state = localDpcppCudaState(paths),
    env = { ...(dependencies.environment || process.env), MOM_AOT_BUILD_ONLY: "1" }, git = fs.realpathSync("/usr/bin/git"),
    prepareSources = dependencies.prepareSources || prepareOrAdmitLinuxSources,
    verifyLinux = dependencies.verifyLinux || ciSources.verifyLinuxSources,
    stageInputs = dependencies.stageInputs || dpcppInputs.stageDpcppCudaInputs,
    auditInputs = dependencies.auditInputs || dpcppInputs.auditDpcppCudaInputs;
  fs.accessSync(git, fs.constants.X_OK);
  prepareSources(root);
  const admitSources = () => verifyLinux({ env }, state.linux, git), audit = () => auditInputs(state, readBuildJson(state.manifest));
  admitSources();
  const reused = canonicalBuildDirectory(state.root, "Local DPC++/CUDA inputs", true);
  if (reused) {
    regularFile(state.manifest, "Local DPC++/CUDA input manifest");
    audit();
  } else {
    stageInputs(state, localDpcppCudaRoots(dependencies.installedRoots), dpcppInputs.preparedDpcppCudaSourceOrigin(state.linux, root), env);
  }
  admitSources(); audit();
  return { workspace: root, dpcppRoot: state.dpcppRoot, cudaRoot: state.cudaRoot, manifest: state.manifest, reused };
}

/** Write a stable build descriptor once; never rewrite a cache input or repair a missing receipt.
 * A recorded job count is parallelism provenance, so it may differ from this run's; the producer's audit bounds it.
 * @param {string} file @param {{version: number, jobs?: number}} value @param {boolean} outputExists */
function admitToolDescriptor(file, value, outputExists) {
  if (existingEntry(file)) {
    regularFile(file, "Native SDK tool descriptor");
    const recorded = readBuildJson(file), expected = value.jobs === undefined ? value : { ...value, jobs: recorded?.jobs };
    ensure(isDeepStrictEqual(recorded, expected), "Native SDK tool descriptor changed: " + file);
    return;
  }
  if (outputExists) { throw new Error("Native SDK output exists without its original tool descriptor; preserve it and investigate: " + file); }
  writeJsonExclusive(file, value, 0o600);
}

/** @typedef {{run?: typeof runCommand, tools?: ReturnType<typeof localTools>, resolveTools?: typeof localTools,
 * versionOf?: typeof executableVersion, environment?: NodeJS.ProcessEnv}} StageDependencies */

/** Validate the admitted source-LLVM context against its marked workspace once for every local follow-up stage.
 * @param {unknown} value @param {string} missingMessage @param {string} mismatchMessage */
function admitSourceContext(value, missingMessage, mismatchMessage) {
  const source = /** @type {Partial<Record<keyof SdkSourceContext, unknown>>|null|undefined} */ (value);
  if (!source || typeof source.workspace !== "string") { throw new Error(missingMessage); }
  canonicalBuildDirectory(source.workspace, "Admitted native SDK workspace");
  const workspace = admitWorkspace(source.workspace, repo), paths = supportPaths(workspace);
  ensure(matchesSourcePaths(source, paths), mismatchMessage);
  return { workspace, paths, source: compilerSource(paths) };
}

/** Static DPC++ and AdaptiveCpp share one marked source and compiler-input cohort.
 * @param {unknown} source @param {unknown} inputs @param {string} stage @param {string} mismatch */
function admitCompilerContext(source, inputs, stage, mismatch) {
  const missing = "Local " + stage + " stage results must share one admitted workspace";
  if (!isRecord(source) || !isRecord(inputs) || !resolvedPath(source["workspace"]) ||
      source["workspace"] !== inputs["workspace"]) { throw new Error(missing); }
  canonicalBuildDirectory(path.join(source["workspace"], "sources"), "Native SDK workspace source directory");
  const admitted = admitSourceContext(source, missing, mismatch),
    expected = compilerInputs(admitted.paths);
  if (inputs["dpcppRoot"] !== expected.dpcppRoot || inputs["cudaRoot"] !== expected.cudaRoot ||
      inputs["manifest"] !== expected.manifest) { throw new Error(mismatch); }
  return { source: admitted.source, inputs: expected, support: admitted.paths };
}

/** @typedef {{verifyLlvm?:typeof verifyLinuxLlvmAdmission,
 * auditCuda?:typeof dpcppInputs.auditDpcppCudaInputs}} CompilerInputAuditors */

/** Shared read-only admission for the two static Linux runtimes, inside the verified memory scope.
 * @param {ReturnType<typeof supportPaths>} paths @param {CompilerInputAuditors} [dependencies] */
function auditLocalCompilerInputs(paths, dependencies = {}) {
  const state = localDpcppCudaState(paths);
  verifyPreparedRoots(state.linux.compilerPreparedReceipt, paths.compilerSources, "compiler");
  verifyPreparedRoots(state.linux.preparedReceipt, paths.linuxSources, "linux");
  (dependencies.verifyLlvm || verifyLinuxLlvmAdmission)(paths.llvmSdk);
  // A locally computed hash cannot serve as an external CI pin exempting installer and helper checks.
  const manifest = readCanonicalBuildJson(state.manifest, 8 << 20, "Local DPC++/CUDA manifest");
  return (dependencies.auditCuda || dpcppInputs.auditDpcppCudaInputs)(state, manifest.value);
}

/** Run a memory-probed child stage under the bounded local scope.
 * @param {ReturnType<typeof scopedInvoker>} invoke @param {string} script @param {string} label @param {string[]} args */
function invokeMemoryProbed(invoke, script, label, args) {
  invoke("systemd memory-limit preflight", process.execPath, [ script, "--memory-probe" ]);
  invoke(label, process.execPath, [ script, ...args ]);
}

/** Dispatch the shared `--memory-probe`, `--workspace`, and internal canonical-path CLI arms for local stages.
 * @param {string[]} argv @param {{flag: string, argCount: number, usage: string, pathError: string,
 *   verifyScope?: () => unknown, onWorkspace: (workspace: string) => unknown, onInternal: (args: string[]) => unknown}} options */
function runLocalStageCli(argv, options) {
  const [ command, ...args ] = argv;
  if (command === "--memory-probe" && args.length === 0) { (options.verifyScope || verifyCurrentMemoryScope)(); return; }
  if (command === "--workspace" && args.length === 1 && args[0]) { return options.onWorkspace(args[0]); }
  if (command !== options.flag || args.length !== options.argCount || args.some(value => !value)) { throw new Error(options.usage); }
  if (!args.every(canonicalAbsolute)) { throw new Error(options.pathError); }
  return options.onInternal(args);
}

/** @param {unknown} value @returns {value is string} */
function canonicalAbsolute(value) { return safeAbsolutePath(value) && path.resolve(value) === value; }

/** Keep the child argv, parser, validated tool keys and usage text in one order.
 * @template {"cmake"|"git"|"ninja"|"cc"|"cxx"} K
 * @param {string} script @param {string} label @param {string} slice @param {readonly K[]} names */
function compilerStage(script, label, slice, names) {
  const file = path.basename(script), command = "node scripts/" + file,
    flag = path.basename(file, ".js").replace(/^build-local-native-/, "--local-"),
    argumentsText = names.map(tool => "/" + (tool === "cc" ? "icx" : tool === "cxx" ? "icpx" : tool)).join(" ");
  /** @param {Record<K,string>} tools */
  const select = tools => /** @type {Record<K,string>} */ (Object.fromEntries(names.map(key => [ key, tools[key] ])));
  /** @param {ReturnType<typeof scopedInvoker>} invoke @param {string} workspace @param {Record<K,string>} tools */
  function launch(invoke, workspace, tools) {
    invokeMemoryProbed(invoke, script, slice, [ flag, workspace, ...names.map(key => tools[key]) ]);
  }
  /** @param {string[]} argv @param {()=>unknown} verifyScope @param {(workspace:string)=>unknown} onWorkspace
   * @param {(workspace:string, tools:Record<K,string>)=>unknown} run */
  function cli(argv, verifyScope, onWorkspace, run) {
    return runLocalStageCli(argv, { flag, argCount: 1 + names.length, verifyScope, onWorkspace,
      usage: "Usage: " + command + " --workspace /workspace\n       " + command + " " + flag + " /workspace " + argumentsText,
      pathError: "Local " + label + " internal paths must be canonical and absolute",
      onInternal: ([ workspace = "", ...files ]) =>
        run(workspace, /** @type {Record<K,string>} */ (Object.fromEntries(names.map((key, index) => [ key, files[index] ])))),
    });
  }
  return { names, select, launch, cli };
}

/** Bind each stage to the same admitted workspace before resolving or executing its tools.
 * @param {SdkSourceContext} context @param {StageDependencies} dependencies */
function localSdkStage(context, dependencies) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local native SDK stages require Linux x64"); }
  const { workspace: root, paths } = admitSourceContext(context,
    "Local native SDK stage needs an admitted source-LLVM context",
    "Native SDK context must use this workspace's admitted compiler sources, LLVM inputs and SDK paths");
  return { root, paths, ...localStageRunner(dependencies) };
}

/** Resolve tools once, before any local producer or cgroup probe is launched.
 * @param {StageDependencies} dependencies */
function localStageRunner(dependencies) {
  const env = { ...(dependencies.environment || process.env), MOM_AOT_BUILD_ONLY: "1" },
    runnerTools = dependencies.tools || (dependencies.resolveTools || localTools)(env, dependencies.versionOf || executableVersion);
  return { env, runnerTools, invoke: scopedInvoker(runnerTools, env, dependencies.run || runCommand) };
}

/** Re-admit the shared LLVM SDK and its original source archives before use.
 * @param {ReturnType<typeof supportPaths>} paths @param {ReturnType<typeof scopedInvoker>} invoke */
function verifyStageInputs(paths, invoke) {
  invoke("systemd memory-limit preflight", process.execPath, [ __filename, "--memory-probe" ]);
  canonicalBuildDirectory(paths.buildInputs, "LLVM/OpenSSL source archive cohort");
  regularFile(path.join(paths.buildInputs, archiveName), "Pinned LLVM 21.1.8 source archive");
  invoke("offline LLVM/OpenSSL source archive verification", process.execPath,
    [ fetcher, "verify-build", paths.buildInputs ]);
  invoke("LLVM 21 source SDK re-admission", process.execPath, [ __filename, "--audit-support", "llvm-sdk", paths.workspace ]);
}

/** Only a missing cohort permits network access. Always verify the archives offline before use.
 * @param {ReturnType<typeof scopedInvoker>} invoke @param {"build"|"io"|"zstd"} target
 * @param {string} label @param {string} source */
function ensureSourceArchives(invoke, target, label, source) {
  if (!canonicalBuildDirectory(source, label + " source archive cohort", true)) {
    invoke("pinned " + label + " source archive fetch", process.execPath, [ fetcher, target, source, "--allow-network" ]);
  }
  invoke("offline " + label + " source archive verification", process.execPath, [ fetcher, "verify-" + target, source ]);
}

/** Build or reuse the static support SDKs required by the eventual release graph.
 * The context must come from an already completed source-LLVM slice; this does not yet compose a release.
 * @param {SdkSourceContext} context
 * @param {StageDependencies & {supportTools?: ReturnType<typeof localSupportTools>,
 *   auditSupport?: (kind: string, paths: ReturnType<typeof supportPaths>) => unknown}} [dependencies] */
function buildLocalNativeSupportSdk(context, dependencies = {}) {
  const { root, paths, env, invoke } = localSdkStage(context, dependencies), inputs = supportInputs(paths),
    support = dependencies.supportTools || localSupportTools(), jobs = localBuildJobs(env),
    supportJobs = ciRecipeJobs(jobs);
  /** @param {string} kind */
  function audit(kind) {
    if (dependencies.auditSupport) { dependencies.auditSupport(kind, paths); return; }
    invoke(kind + " support SDK re-admission", process.execPath, [ __filename, "--audit-support", kind, root ]);
  }
  /** @param {string} label @param {string} output @param {string} kind
   * @param {{script:string,args:string[]}} command @param {string} [descriptor]
   * @param {{version:number,jobs:number}} [config] */
  function produce(label, output, kind, command, descriptor, config) {
    const reused = canonicalBuildDirectory(output, "Static " + label + " SDK", true);
    if (descriptor && config) { admitToolDescriptor(descriptor, config, reused); }
    if (!reused) {
      invoke("static " + label + " SDK producer", process.execPath,
        [ path.join(repo, command.script), ...command.args ]);
    }
    audit(kind);
    return reused;
  }

  ensure(path.basename(support.hermes.cxx) === "icpx" && path.basename(support.openmp.cxx) === "icpx",
    "Native support SDK tools must preserve Intel's icpx invocation alias");

  verifyStageInputs(paths, invoke);
  invoke("pinned Linux source preparation and re-admission", process.execPath, [ __filename, "--prepare-linux-sources", root ]);

  if (!canonicalBuildDirectory(paths.hermesSource, "Hermes source fetch", true)) {
    invoke("pinned Hermes source fetch", process.execPath,
      [ fetcher, "hermes", support.hermes.git, paths.hermesSource, "--allow-network" ]);
  }
  audit("hermes-source");
  const hermes = produce("Hermes", paths.hermesSdk, "hermes-sdk",
    ciSources.hermesBuildCommand(inputs.hermes, support.hermes, String(jobs), linuxSysrootToolchain(env)));

  ensureSourceArchives(invoke, "io", "I/O", paths.ioSource);
  const pair = ciSources.ioOpenSslRecipe(inputs.io, support, supportJobs),
    io = produce("I/O", paths.ioSdk, "io-sdk", pair.io),
    openssl = produce("OpenSSL", paths.opensslSdk, "openssl-sdk", pair.openssl, paths.opensslTools, pair.config);
  audit("io-openssl");

  ensureSourceArchives(invoke, "zstd", "zstd", paths.zstdSource);
  const zstdPlan = ciSources.zstdRecipe(inputs.zstd, support.zstd),
    zstd = produce("zstd", paths.zstdSdk, "zstd-sdk", zstdPlan.command, paths.zstdTools, zstdPlan.config),
    omp = ciSources.openmpRecipe(inputs.openmp, support.openmp, supportJobs),
    openmp = produce("OpenMP", paths.openmpSdk, "openmp-sdk", omp.command, paths.openmpTools, omp.config);
  return { workspace: root, linuxSources: paths.linuxSources, hermesSdk: paths.hermesSdk, ioSdk: paths.ioSdk, opensslSdk: paths.opensslSdk,
    zstdSdk: paths.zstdSdk, openmpSdk: paths.openmpSdk, reused: { hermes, io, openssl, zstd, openmp }};
}

/** Stage the local DPC++/CUDA compiler inputs after the source/LLVM slice is admitted.
 * Installed vendor roots are prerequisites; this command never invokes install-dev.sh.
 * @param {SdkSourceContext} context
 * @param {StageDependencies & {installedRoots?:{dpcpp:string,cuda:string}}} [dependencies] */
function buildLocalCompilerInputs(context, dependencies = {}) {
  const { root, paths, invoke } = localSdkStage(context, dependencies),
    hadInputs = canonicalBuildDirectory(paths.dpcppCudaRoot, "Local DPC++/CUDA inputs", true);
  if (!hadInputs) { localDpcppCudaRoots(dependencies.installedRoots); }
  verifyStageInputs(paths, invoke);
  invoke("local DPC++/CUDA input staging and source re-admission", process.execPath,
    [ __filename, "--stage-local-compiler-inputs", root ]);
  return { ...compilerInputs(paths), reused: hadInputs };
}

/** Execute existing producer verifiers from the bounded support-audit subprocess. @param {string} kind @param {string} workspace */
function auditSupportInProcess(kind, workspace) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Native support SDK admission currently requires Linux x64"); }
  verifyWorkspaceMarker(workspace);
  const paths = supportPaths(workspace), tools = localSupportTools(), env = { ...process.env, MOM_AOT_BUILD_ONLY: "1" },
    { hermes, io, zstd, openmp } = supportInputs(paths), jobs = ciRecipeJobs(localBuildJobs(env));
  switch (kind) {
    case "compiler-sources": verifyCompilerSources(localSourceFiles(paths).compilerPreparedReceipt, paths.compilerSources, verifyPreparedSdkSources); break;
    case "llvm-sdk": verifyLinuxLlvmAdmission(paths.llvmSdk); break;
    case "hermes-source":
    case "hermes-sdk":
      ciSources.verifyHermesSource({ env }, hermes, tools.hermes.git);
      if (kind === "hermes-sdk") {
        ciSources.auditHermesSdk(hermes, tools.hermes,
          String(recordedParallelJobs(readBuildJson(path.join(paths.hermesSdk, "before.json")).compile)),
          linuxSysrootToolchain(env));
      }
      break;
    case "io-sdk": verifyIoArchives(paths.ioSource); ciSources.ioOpenSslRecipe(io, tools, jobs).auditIo(); break;
    case "openssl-sdk": ciSources.ioOpenSslRecipe(io, tools, jobs).auditOpenSsl(); break;
    case "io-openssl": auditIoOpenSsl({ ...io, env: { ...env, MOM_BUILD_JOBS: String(jobs) }}); break;
    case "zstd-sdk": ciSources.zstdRecipe(zstd, tools.zstd).audit(); break;
    case "openmp-sdk": verifyBuildArchives(paths.buildInputs); ciSources.openmpRecipe(openmp, tools.openmp,
      jobs).audit(); break;
    default: throw new Error("Unknown local support SDK audit: " + kind);
  }
}

/** Parse the single stable-workspace option shared by the explicit follow-up commands.
 * @param {string[]} args @param {string} command @param {string} [help] */
function workspaceOption(args, command, help = "") {
  let workspace;
  for (let index = 0; index < args.length; index += 2) {
    const option = args[index];
    if (help && (option === "--help" || option === "-h")) { console.log(help); return null; }
    if (option !== "--workspace" || !args[index + 1]) {
      throw new Error("Unknown or incomplete " + command + " option: " + option);
    }
    workspace = args[index + 1];
  }
  return workspace;
}

/** @param {string} file @param {string} output */
function readConfigureState(file, output) {
  if (!existingEntry(file)) {
    throw new Error("LLVM configure did not leave a public configured receipt; its partial output is preserved: " + path.dirname(file));
  }
  const receipt = /** @type {{version?: number, role?: string, stage?: string,
    plan?: {output?: string, prefix?: string, phases?: {name?: string, targets?: unknown, artifacts?: unknown}[]}}} */
    (readCanonicalBuildJson(file, 1 << 20, "LLVM configure receipt").value);
  const phases = receipt?.plan?.phases;
  if (receipt?.version !== 1 || receipt.role !== "linux-llvm21-source-sdk" || receipt.stage !== "configured" ||
      receipt.plan?.output !== output || receipt.plan?.prefix !== path.join(output, "sdk") ||
      !Array.isArray(phases) || phases.length !== linuxLlvmPhases.length || phases.some((row, index) => {
    const { targets, artifacts } = row || {};
    return !row || row.name !== linuxLlvmPhases[index] || !boundedArray(targets, 1, 4096) ||
        targets.some(target => typeof target !== "string" || !/^[A-Za-z0-9_.+-]{1,160}$/.test(target)) ||
        new Set(targets).size !== targets.length || !Array.isArray(artifacts) || artifacts.length !== targets.length ||
        artifacts.some(artifact => typeof artifact !== "string" || !path.isAbsolute(artifact));
  })) {
    throw new Error("LLVM producer did not emit a valid generated build-phase list");
  }
  return { phases: linuxLlvmPhases, prefix: path.join(output, "sdk") };
}

/** Resolve the current process into its mounted cgroup-v2 scope. @param {string} cgroup @param {string} mounts */
function cgroupMemoryPaths(cgroup, mounts) {
  const membership = cgroup.split(/\r?\n/).find(line => line.startsWith("0::"))?.slice(3),
    mount = mounts.split(/\r?\n/).map(line => {
      const parts = line.split(" - ");
      if (parts.length !== 2 || !parts[1]?.startsWith("cgroup2 ")) { return null; }
      const before = parts[0]?.split(" ");
      return before?.[3] && before[4] ? { root: before[3], point: before[4] } : null;
    }).find(Boolean);
  ensure(membership && membership.startsWith("/") && mount && mount.root?.startsWith("/") && mount.point?.startsWith("/"),
    "Cannot resolve a unified cgroup-v2 memory scope");
  /** @param {string} value */
  const decode = value => value.replace(/\\(040|011|012|134)/g, (/** @type {string} */ _match, /** @type {string} */ octal) => String.fromCharCode(parseInt(octal, 8))),
    root = decode(mount.root), point = decode(mount.point), member = membership;
  ensure(![ root, point, member ].some(value => path.posix.normalize(value) !== value), "Current cgroup-v2 paths are not canonical");
  ensure(member === root || (root === "/" ? member.startsWith("/") : member.startsWith(root + "/")),
    "Current cgroup is outside the mounted cgroup-v2 subtree");
  const relative = root === "/" ? member.slice(1) : path.posix.relative(root, member), scope = path.posix.resolve(point, relative),
    escaped = path.posix.relative(point, scope);
  ensure(!path.posix.isAbsolute(escaped) && escaped !== ".." && !escaped.startsWith(".." + path.posix.sep),
    "Current cgroup path escaped its mounted cgroup-v2 tree");
  return { memory: path.posix.join(scope, "memory.max"), swap: path.posix.join(scope, "memory.swap.max") };
}

/** @param {string} memory @param {string} swap @param {number} maximum the selected scope cap in bytes */
function verifyMemoryLimits(memory, swap, maximum) {
  if (!/^\d+$/.test(memory) || BigInt(memory) < 1n || BigInt(memory) > BigInt(maximum) || swap !== "0") {
    // Name the values read: the abort is intermittent, and the stage boundary alone does not say which limit moved.
    throw new Error(`The active systemd scope did not enforce memory.max <= ${maximum / gib} GiB and memory.swap.max = 0` +
      ` (read ${JSON.stringify(memory.slice(0, 32))} and ${JSON.stringify(swap.slice(0, 32))})`);
  }
}

/** Read the process's own scope limits so the transient systemd settings are proven, not assumed. */
function verifyCurrentMemoryScope() {
  const cgroup = fs.readFileSync("/proc/self/cgroup", "utf8"), mounts = fs.readFileSync("/proc/self/mountinfo", "utf8"),
    files = cgroupMemoryPaths(cgroup, mounts), memory = fs.readFileSync(files.memory, "utf8").trim(),
    swap = fs.readFileSync(files.swap, "utf8").trim();
  verifyMemoryLimits(memory, swap, localMemoryMax());
  console.log("[native-sdk] cgroup-v2 memory.max=" + memory + " memory.swap.max=" + swap);
}

/** @param {string} command @param {string[]} args @param {{label: string, env: NodeJS.ProcessEnv, cwd: string}} options */
function runCommand(command, args, options) {
  const result = spawnSync(command, args, { cwd: options.cwd, env: options.env, stdio: "inherit" });
  checkCommand(result, () => `${options.label} failed (${result.status ?? "no exit code"}${result.signal ? ", " + result.signal : ""})`);
  return result;
}

/** @param {number} memoryMax */
function memoryScopeArgs(memoryMax) {
  return [ "--user", "--scope", "--quiet", "--property=MemoryMax=" + memoryMax, "--property=MemorySwapMax=0", "--" ];
}

/** Hold the Engineering lock across the release scope. Only the fixed script goes to bash -c.
 * @param {string} systemdRun @param {number} memoryMax @param {string} worker
 * @param {"--build"|"--wsl-build"} mode @param {string[]} args */
function lockedReleaseArgs(systemdRun, memoryMax, worker, mode, args) {
  const lock = [
    // eslint-disable-next-line no-template-curly-in-string -- Established Bash build-lock markers.
    'if [ "${MOM_R_SH:-0}" != 1 ] && [ "${MOM_NATIVE_BUILD_LOCK:-0}" != 1 ]; then',
    "  lock_dir=$(git rev-parse --path-format=absolute --git-path mom-locks)",
    '  mkdir -p -m 700 "$lock_dir"',
    // eslint-disable-next-line no-template-curly-in-string -- Bash UID in the established Engineering lock name.
    '  exec 9>"$lock_dir/mom-r-sh-${UID}.build.lock"',
    "  flock 9",
    // The WSL worker requires the marker even when a dev parent already holds the lock.
    mode === "--wsl-build" ? "fi\nexport MOM_NATIVE_BUILD_LOCK=1" : "  export MOM_NATIVE_BUILD_LOCK=1\nfi",
    'exec "$@"',
  ].join("\n");
  return [ "-eu", "-c", lock, "--", systemdRun, ...memoryScopeArgs(memoryMax), process.execPath, worker, mode, ...args ];
}

/** Keep acquisition, producers, and re-admission inside the same effective cgroup limit.
 * @param {{systemdRun: string}} tools @param {NodeJS.ProcessEnv} env @param {typeof runCommand} run
 * @param {typeof verifyCurrentMemoryScope} [verifyScope] */
function scopedInvoker(tools, env, run, verifyScope = verifyCurrentMemoryScope) {
  return (/** @type {string} */ label, /** @type {string} */ command, /** @type {string[]} */ args) => {
    // User-manager scopes can be siblings: keep the full command's children inside its
    // already enforced aggregate cap instead of giving each another independent one.
    if (env["MOM_LOCAL_NATIVE_SCOPE"] === "1") {
      verifyScope();
      return run(command, args, { label, env, cwd: repo });
    }
    const launch = [ ...memoryScopeArgs(localMemoryMax(env)), command, ...args ];
    return run(tools.systemdRun, launch, { label, env, cwd: repo });
  };
}

/** Run the pinned source and LLVM producers for the first Linux bootstrap slice only.
 * @param {{workspace?: string}} [options]
 * @param {StageDependencies} [dependencies] */
function buildLocalNativeSdk(options = {}, dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local LLVM source bootstrap currently requires Linux x64"); }
  const env = { ...(dependencies.environment || process.env), MOM_AOT_BUILD_ONLY: "1" }, jobs = localBuildJobs(env),
    workspace = options.workspace || defaultWorkspace(), root = admitWorkspace(workspace, repo),
    tools = dependencies.tools || (dependencies.resolveTools || localTools)(env, dependencies.versionOf || executableVersion),
    invoke = scopedInvoker(tools, env, dependencies.run || runCommand);

  // A scope runs synchronously; its child must prove the effective cgroup-v2 limits before acquisition.
  invoke("systemd memory-limit preflight", process.execPath, [ __filename, "--memory-probe" ]);
  const paths = supportPaths(root), { compilerFetch, compilerSources, buildInputs, llvmSdk: llvmOutput } = paths,
    state = localSourceFiles(paths),
    sourcesReused = canonicalBuildDirectory(compilerSources, "Prepared compiler sources", true);
  if (!sourcesReused) {
    if (!canonicalBuildDirectory(compilerFetch, "Compiler source fetch", true)) {
      invoke("pinned compiler source fetch", process.execPath, [ fetcher, ...ciSources.linuxSourceFetchArgs(state, tools.git) ]);
    }
    regularFile(state.rootsFile, "Fetched compiler source roots");
    invoke("offline compiler source preparation", process.execPath,
      [ path.join(repo, "scripts/prepare-native-sdk-sources.js"), "compiler", state.rootsFile, compilerSources ]);
  }
  regularFile(state.compilerPreparedReceipt, "Prepared compiler source receipt");
  verifyCompilerSources(state.compilerPreparedReceipt, compilerSources, () =>
    invoke("compiler source re-admission", process.execPath, [ __filename, "--audit-support", "compiler-sources", root ]));

  const existing = canonicalBuildDirectory(llvmOutput, "LLVM output", true);
  const recipe = linuxLlvmRecipe(buildInputs, llvmOutput, tools, String(jobs)), result = recipe.result;
  /** @param {typeof recipe.configure} step */
  const execute = step => invoke(step.label, process.execPath, [ path.join(repo, step.script), ...step.args ]);
  const llvmReused = existing && Boolean(existingEntry(result));
  if (!existing) {
    ensureSourceArchives(invoke, "build", "LLVM", buildInputs);
    regularFile(recipe.archive, "Pinned LLVM 21.1.8 source archive");
    execute(recipe.configure);
  }
  if (llvmReused) {
    regularFile(result, "Completed LLVM admission receipt");
  } else {
    const configured = readConfigureState(path.join(llvmOutput, "configured.json"), llvmOutput),
      buildComplete = path.join(llvmOutput, "build-complete.json"), installReceipt = path.join(llvmOutput, "install.json");
    const phasesToBuild = [];
    // Public phase commands re-admit the configure receipt and every preceding immutable phase.
    for (const phase of recipe.build) {
      const phaseFile = phase.receipt, exists = existingEntry(phaseFile);
      if (exists && phasesToBuild.length) { throw new Error("LLVM interrupted build phases are not a contiguous prefix; partial output preserved: " + llvmOutput); }
      if (exists) { regularFile(phaseFile, "LLVM phase receipt"); } else { phasesToBuild.push(phase); }
    }
    ensure(!phasesToBuild.length || !existingEntry(buildComplete),
      "LLVM build-complete receipt exists with a missing phase; partial output preserved: " + llvmOutput);
    for (const phase of phasesToBuild) { execute(phase); }
    ensure(existingEntry(buildComplete),
      "LLVM final phase receipt is incomplete; partial output preserved: " + llvmOutput);
    regularFile(buildComplete, "LLVM build-complete receipt");
    if (existingEntry(installReceipt)) { regularFile(installReceipt, "LLVM install receipt"); } else {
      ensure(!existingEntry(configured.prefix),
        "LLVM install prefix exists without its receipt; partial output preserved: " + llvmOutput);
      execute(recipe.install);
    }
    execute(recipe.audit);
  }
  invoke("LLVM 21 source SDK re-admission", process.execPath, [ __filename, "--audit-support", "llvm-sdk", root ]);
  return { ...compilerSource(paths), sourcesReused, llvmReused, llvmResumed: existing && !llvmReused,
    jobs, memoryMax: localMemoryMax(env) };
}

/** @param {string[]} argv @param {()=>unknown} [verifyScope] */
function main(argv, verifyScope = verifyCurrentMemoryScope) {
  const [ command, ...args ] = argv;
  if (command === "--memory-probe" && args.length === 0) { verifyScope(); return; }
  if (command === "--prepare-linux-sources" || command === "--stage-local-compiler-inputs") {
    const prepare = command === "--prepare-linux-sources";
    if (args.length !== 1 || !args[0]) {
      throw new Error("Invalid internal " + (prepare ? "Linux source preparation" : "compiler-input staging") + " request");
    }
    verifyScope();
    (prepare ? prepareOrAdmitLinuxSources : stageLocalCompilerInputs)(args[0]); return;
  }
  if (command === "--audit-support") {
    if (args.length !== 2 || !args[0] || !args[1]) { throw new Error("Invalid internal native support SDK audit request"); }
    verifyScope();
    auditSupportInProcess(args[0], args[1]); return;
  }
  if (command === "--help" || command === "-h") {
    console.log("Usage: node scripts/build-local-native-sdk.js source-llvm [--workspace /absolute/path]\n" +
      "       node scripts/build-local-native-sdk.js support [--workspace /absolute/path]\n" +
      "       node scripts/build-local-native-sdk.js compiler-inputs [--workspace /absolute/path]\n" +
      "Builds the explicit Linux source/LLVM slice, then the separate support slice (Hermes, I/O/OpenSSL, zstd, OpenMP).\n" +
      "compiler-inputs stages the installed DPC++/CUDA 12.9 roots after source-LLVM and source preparation.\n" +
      "No command builds all release SDKs or packages a release; follow-up slices require an admitted source-LLVM workspace.\n" +
      "MOM_BUILD_JOBS (1..16, default 2) selects build parallelism and sizes the memory scope.");
    return;
  }
  if (command === "support" || command === "compiler-inputs") {
    const paths = supportPaths(workspaceOption(args, command) || defaultWorkspace()),
      result = command === "support" ? buildLocalNativeSupportSdk(paths) : buildLocalCompilerInputs(paths),
      label = command === "support" ? "Linux static support SDKs" : "Local DPC++/CUDA inputs";
    console.log(`[native-sdk] ${label} admitted at ${result.workspace}; remaining release SDKs and packaging were not run.`);
    return;
  }
  if (command !== "source-llvm") { throw new Error("Select the source-LLVM bootstrap slice; `npm run build:release` runs the full local release"); }
  const workspace = workspaceOption(args, command), result = buildLocalNativeSdk(workspace ? { workspace } : {});
  console.log(`[native-sdk] Linux compiler sources and LLVM 21 SDK admitted at ${result.workspace}; remaining release SDKs and packaging were not run.`);
}

runCliMain(require.main === module, main);

module.exports = { canonicalAbsolute, compilerStage, admitSourceContext, invokeMemoryProbed, runLocalStageCli, localStageRunner, ensureLocalLinuxSysroot, buildLocalNativeSdk, buildLocalNativeSupportSdk,
  buildLocalCompilerInputs, matchesSourcePaths, localCompilerContextFromWorkspace, admitCompilerContext, auditLocalCompilerInputs,
  stageLocalCompilerInputs, prepareOrAdmitLinuxSources, prepareOrAdmitWindowsSources,
  workspaceOption, main, localTools, localSupportTools, localDpcppCudaRoots, localDpcppCudaState, lockedReleaseArgs, scopedInvoker, runCommand,
  admitWorkspace, localPaths, readConfigureState, cgroupMemoryPaths,
  verifyMemoryLimits, verifyCurrentMemoryScope, trustedSystemdRun, defaultWorkspace, supportPaths,
  localBuildJobs, ciRecipeJobs, localMemoryMax, recordedParallelJobs };
