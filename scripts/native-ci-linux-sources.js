"use strict";

// Native CI Linux work roots, pinned source fetches and their re-admission, and DPC++/CUDA inputs.
const fs = require("node:fs"), path = require("node:path"), childProcess = require("node:child_process"),
  { spawnSync } = childProcess, { isDeepStrictEqual } = require("node:util");
const { appendWorkflowOutputs, canonicalExecutable, ciSuffix, ioOpenSslChildTimeout, jsonHash, runNode,
  extractState, packListedState, packState, temp } = require("./native-ci-job");
const { roots: jobRoots } = require("./ci/job");
const { isPlainDirectory, isPlainFile, commandSucceeded, existingEntry, checkCommand, hasExactBuildFields, isRecord,
  fileHash, scriptIdentity, readBuildJson, checkBuild, isSha256, runChecked, writeJsonExclusive,
  canonicalFile, toolFingerprints } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { verifyIoArchives, gitSourceComponents, gitFetchComponent, fetchScope, sourceRecipe, origins, verifyZstdArchive } = require("./fetch-native-sdk-sources");
const { libdrmPin, nativeLibdrmInputs } = require("./build-native-libdrm");
const { ioPins, nativeIoInputs } = require("./build-native-io");
const { nativeOpenSslInputs, opensslPin } = require("./build-native-openssl");
const { linuxLlvmTools } = require("./build-native-llvm-sdk");
const { hermesPins, hermesSdkPlan } = require("./build-native-hermes");
const { zstdPin, nativeZstdInputs } = require("./build-native-zstd");
const { nativeHermesInputs } = require("./native-release-sdk-inputs");
const { nativeOpenmpInputs } = require("./build-native-openmp-sdk");
const { sdkSourceEnvironment } = require("./build-environment");
const { syclRevision } = require("./native-sycl-inputs");
const { sdkComponents, prepareSdkSources, verifyPreparedSdkSources } = require("./prepare-native-sdk-sources");
const { dpcppCudaOutputs, stageDpcppCudaInputs } = require("./native-dpcpp-cuda-inputs");
const { archiveName: llvmArchiveName } = require("./native-llvm-sdk");
const { applyLinuxSysrootEnvironment, prepareLinuxSysroot } = require("./native-linux-sysroot");
const repo = path.resolve(__dirname, ".."), fetcher = "scripts/fetch-native-sdk-sources.js";

const { url, sha256, bytes, directory } = require("./pins").selectPin("archives", "cppHeaderParser"),
  rocmParserSource = Object.freeze({ url, sha256, bytes, directory });

/** @type {Readonly<Record<string,string>>} */
const rocmPinnedHostPackages = Object.freeze({
  "python3-ply": "3.11-6", xxd: "2:9.1.0016-1ubuntu7.22", "libegl-dev": "1.7.0-1build1", "libopengl-dev": "1.7.0-1build1",
});

/** Bind one run-scoped /tmp work root to its expected workflow environment variable.
 * @param {string} prefix @param {string} suffix @param {string} envKey @param {NodeJS.ProcessEnv} environment
 * @param {string} message @param {string} [runnerTemp] */
function ciRunRoot(prefix, suffix, envKey, environment, message, runnerTemp) {
  const name = prefix + suffix, root = path.join(temp, name);
  checkBuild(environment[envKey] === root && (runnerTemp === undefined ||
    (path.isAbsolute(runnerTemp) && fs.realpathSync(runnerTemp) === runnerTemp)), message);
  return { name, root };
}

/** Use the same root names as job setup, checking only the roles required at this boundary.
 * @param {keyof typeof jobRoots} key @param {string} suffix @param {NodeJS.ProcessEnv} environment
 * @param {string} message @param {string} [runnerTemp] */
function jobRoot(key, suffix, environment, message, runnerTemp) {
  return ciRunRoot("mom-native-" + jobRoots[key] + "-", suffix, "MOM_NATIVE_" + key + "_DIR",
    environment, message, runnerTemp);
}

/** Admit the common Linux run plan before selecting the pinned compiler environment. */
function ciPaths() {
  const runnerTemp = process.env["RUNNER_TEMP"] || "";
  checkBuild(path.isAbsolute(runnerTemp) && process.platform === "linux" && process.arch === "x64",
    "Native Linux SDK CI needs RUNNER_TEMP and a Linux x64 runner");
  const suffix = ciSuffix(), jobs = process.env["MOM_BUILD_JOBS"],
    message = "Native CI paths, bounded jobs, or build-only mode differ from the run plan";
  checkBuild(process.env["MOM_AOT_BUILD_ONLY"] === "1" && [ "2", "4" ].includes(jobs || ""), message);
  const role = (/** @type {keyof typeof jobRoots} */ key) => jobRoot(key, suffix, process.env, message),
    { name: sourceName, root: source } = role("SOURCE"), { name: sdkName, root: sdkRoot } = role("LINUX_SDK"),
    { name: ioSourceName, root: ioSource } = role("IO_SOURCE"), { name: ioSdkName, root: ioSdkRoot } = role("IO_SDK"),
    { name: linuxSourceName, root: linuxSource } = role("LINUX_SOURCES"),
    { name: zstdSourceName, root: zstdSource } = role("ZSTD_SOURCE"),
    { name: zstdSdkName, root: zstdSdkRoot } = role("ZSTD_SDK"),
    rocmComgrSdkRoot = role("ROCM_COMGR_SDK").root, rocmResourcesRoot = role("ROCM_RESOURCES").root,
    rocmHipHeadersRoot = role("ROCM_HIP_HEADERS").root, rocmHostSdkRoot = role("ROCM_HOST_SDK").root,
    { name: linuxSdkDescriptorName, root: linuxSdkDescriptorRoot } = role("LINUX_SDK_DESCRIPTOR");
  return { suffix, source, sourceName, ioSource, ioSourceName, linuxSource, linuxSourceName, zstdSource, zstdSourceName, zstdSdkRoot, zstdSdkName,
    sdkRoot, sdkName, output: path.join(sdkRoot, "linux-llvm21-sdk"), ioSdkRoot, ioSdkName,
    ioSdk: path.join(ioSdkRoot, "io-sdk"), opensslSdk: path.join(ioSdkRoot, "openssl-sdk"),
    opensslTools: path.join(ioSdkRoot, "openssl-tools.json"),
    rocmComgrSdkRoot, rocmResourcesRoot, rocmHipHeadersRoot, rocmHostSdkRoot, linuxSdkDescriptorRoot, linuxSdkDescriptorName,
    runnerTemp: fs.realpathSync(runnerTemp),
    // native-job.yml prepares the pinned glibc sysroot first and exports MOM_LINUX_SYSROOT.
    env: applyLinuxSysrootEnvironment({ ...process.env, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: jobs, OMP_NUM_THREADS: jobs }) };
}

/** Fetch the pinned sysroot packages from the mirror release, prepare the glibc sysroot at this job's
 * fixed work root and select it (MOM_LINUX_SYSROOT) for the job's later steps. The tree is deterministic,
 * so every job's sysroot has the same receipt and the same paths for cross-job SDK admission.
 * @param {ReturnType<typeof ciPaths>} paths */
function prepareLinuxSysrootCi(paths) {
  const message = "Native CI sysroot needs this run's work root and a GitHub environment file",
    packages = path.join(paths.runnerTemp, "mom-linux-sysroot-packages"), envFile = process.env["GITHUB_ENV"] || "",
    { root } = jobRoot("LINUX_SYSROOT", paths.suffix, process.env, message);
  checkBuild(path.isAbsolute(envFile) && existingEntry(envFile)?.isFile(), message);
  runNode(fetcher, [ "sysroot", packages, "--allow-network" ], paths.env, 10 * 60 * 1000);
  runNode(fetcher, [ "verify-sysroot", packages ], paths.env, 2 * 60 * 1000);
  const sysroot = prepareLinuxSysroot(packages, root);
  fs.appendFileSync(envFile, "MOM_LINUX_SYSROOT=" + sysroot.output + "\n", "utf8");
  console.log("[native-ci] Selected the glibc " + sysroot.baseline + " sysroot " + sysroot.root);
}

/** @param {{suffix:string}} paths @param {string} target */
function sourceArchiveName(paths, target) { return "native-" + target + "-state-" + paths.suffix + "-sources.tar"; }

/** The producer and its consumer use the same filename, even for LLVM's shared source cohort.
 * @param {{runnerTemp:string,suffix:string}} paths @param {string} target */
function sourceArchives(paths, target) {
  const sourceTar = path.join(paths.runnerTemp, sourceArchiveName(paths, target));
  return { sourceTar, incomingTar: path.join(paths.runnerTemp, "incoming", path.basename(sourceTar)) };
}

/** Isolated source and SDK roots for the same-run static zstd prerequisite branch.
 * @param {Pick<ReturnType<typeof ciPaths>, "suffix" | "runnerTemp" | "zstdSource" | "zstdSourceName" | "zstdSdkRoot" | "zstdSdkName">} paths */
function zstdStatePaths(paths) {
  return { source: paths.zstdSource, sourceName: paths.zstdSourceName, sdkRoot: paths.zstdSdkRoot, sdkName: paths.zstdSdkName,
    archive: path.join(paths.zstdSource, "zstd-" + zstdPin.version + ".tar.gz"), ...sourceArchives(paths, "zstd"),
    sdkTar: path.join(paths.runnerTemp, "native-linux-zstd-sdk-" + paths.suffix + ".tar"),
    toolsFile: path.join(temp, paths.zstdSdkName + "-tools.json") };
}

/** The OpenMP SDK reuses the exact same-run LLVM/OpenSSL source tar and original archive paths.
 * @param {Pick<ReturnType<typeof ciPaths>, "suffix" | "source" | "sourceName" | "runnerTemp">} paths
 * @param {NodeJS.ProcessEnv} [environment] */
function openmpStatePaths(paths, environment = process.env) {
  const message = "Native OpenMP SDK root must exactly match this workflow run",
    { name: sdkName, root: sdkRoot } = jobRoot("OPENMP_SDK", paths.suffix, environment, message, paths.runnerTemp),
    toolsFile = path.join(paths.runnerTemp, "native-openmp-tools-" + paths.suffix + ".json");
  checkBuild(path.isAbsolute(paths.source), message);
  return { source: paths.source, sourceName: paths.sourceName, archive: path.join(paths.source, llvmArchiveName),
    sdkRoot, sdkName, ...sourceArchives(paths, "llvm21"),
    sdkTar: path.join(paths.runnerTemp, "native-linux-openmp-sdk-" + paths.suffix + ".tar"), toolsFile };
}

/** Hermes uses a separate same-run source and SDK root, independent of the LLVM/I/O graph.
 * @param {Pick<ReturnType<typeof ciPaths>, "suffix" | "runnerTemp">} paths @param {NodeJS.ProcessEnv} [environment] */
function hermesStatePaths(paths, environment = process.env) {
  const message = "Native Hermes CI roots must exactly match this workflow run",
    { name: sourceName, root: source } = jobRoot("HERMES_SOURCE", paths.suffix, environment, message),
    { name: sdkName, root: sdkRoot } = jobRoot("HERMES_SDK", paths.suffix, environment, message);
  return { source, sourceName, sdkRoot, sdkName,
    ...sourceArchives(paths, "hermes"),
    sdkTar: path.join(paths.runnerTemp, "native-linux-hermes-sdk-" + paths.suffix + ".tar") };
}

/** Every bare source cohort carries the two original acquisition records. @param {string} source */
function gitCohort(source) {
  return { source, rootsFile: path.join(source, "roots.json"), fetchReceipt: path.join(source, "fetch.json") };
}

/** ACPP source inputs are an independent source-only cohort, with the prepared checkout and
 * original bare Git root kept together so all receipt paths survive same-run tar handoffs.
 * @param {Pick<ReturnType<typeof ciPaths>, "suffix" | "runnerTemp">} paths @param {NodeJS.ProcessEnv} [environment] */
function acppStatePaths(paths, environment = process.env) {
  const { name: sourceName, root: source } = jobRoot("ACPP_SOURCE", paths.suffix, environment,
      "Native ACPP CI source root must exactly match this workflow run"),
    prepared = path.join(source, "prepared");
  return { ...gitCohort(source), sourceName, prepared, preparedCheckout: path.join(prepared, "acpp"),
    preparedReceipt: path.join(prepared, "sources.json"), ...sourceArchives(paths, "acpp") };
}

/** @param {string} source @param {string} linuxPrepared @param {string} compilerPrepared */
function linuxSourceFiles(source, linuxPrepared, compilerPrepared) {
  return { ...gitCohort(source), sourceName: path.basename(source), linuxPrepared, compilerPrepared,
    preparedReceipt: path.join(linuxPrepared, "sources.json"),
    compilerPreparedReceipt: path.join(compilerPrepared, "sources.json") };
}

/** Pinned Linux SDK source and patch state, kept together at its original /tmp paths.
 * @param {Pick<ReturnType<typeof ciPaths>, "suffix" | "runnerTemp">} paths @param {NodeJS.ProcessEnv} [environment] */
function linuxSourceStatePaths(paths, environment = process.env) {
  const { root: source } = jobRoot("LINUX_SOURCES", paths.suffix, environment,
      "Native Linux SDK source root must exactly match this workflow run"),
    prepared = path.join(source, "prepared"), linuxPrepared = path.join(prepared, "linux"), compilerPrepared = path.join(prepared, "compiler");
  return { ...linuxSourceFiles(source, linuxPrepared, compilerPrepared), prepared, ...sourceArchives(paths, "linux-sdk") };
}

/** Same-run DPC++23/CUDA 12.9 input handoff. The source tar is independently re-admitted;
 * only the pinned compiler SDK and the small CUDA configure/header/device-resource closure are retained.
 * @param {Pick<ReturnType<typeof ciPaths>, "suffix" | "runnerTemp">} paths @param {NodeJS.ProcessEnv} [environment] */
function dpcppCudaInputsStatePaths(paths, environment = process.env) {
  const linux = linuxSourceStatePaths(paths, environment),
    { root } = jobRoot("DPCPP_CUDA_INPUTS", paths.suffix, environment,
      "Native DPC++/CUDA input root must exactly match this workflow run", paths.runnerTemp),
    sdkTar = path.join(paths.runnerTemp, "native-linux-dpcpp-cuda-inputs-" + paths.suffix + ".tar"),
    probe = path.join(paths.runnerTemp, ".dpcpp-cuda-cmake-probe-" + paths.suffix);
  return { linux, sdkTar, ...dpcppCudaOutputs(root, probe, "cuda-nvcc-cmake-probe.txt"),
    incomingSourceTar: linux.incomingTar };
}

/** @param {string} source */
function rocmSourceFiles(source) {
  const pythonSourceRoot = path.join(source, "python-source");
  return { ...gitCohort(source), pythonSourceRoot,
    pythonArchive: path.join(pythonSourceRoot, rocmParserSource.directory + ".tar.gz"),
    pythonSourceReceipt: path.join(pythonSourceRoot, "receipt.json") };
}

/** Pinned ROCm source roots remain bare Git repositories because their existing producers
 * consume the exact commits with `git archive`; no second prepared-source format is needed.
 * @param {Pick<ReturnType<typeof ciPaths>, "suffix" | "runnerTemp">} paths @param {NodeJS.ProcessEnv} [environment] */
function rocmSourceStatePaths(paths, environment = process.env) {
  const { name: sourceName, root: source } = jobRoot("ROCM_SOURCE", paths.suffix, environment,
    "Native ROCm source root must exactly match this workflow run");
  return { ...rocmSourceFiles(source), sourceName, ...sourceArchives(paths, "rocm") };
}

/** Fetch one pinned pure-Python build tool alongside the ROCm source roots; it is installed offline later.
 * @param {Pick<ReturnType<typeof rocmSourceStatePaths>, "pythonSourceRoot" | "pythonArchive" | "pythonSourceReceipt">} state
 * @param {NodeJS.ProcessEnv} env */
function fetchRocmParserSource(state, env) {
  checkBuild(!fs.existsSync(state.pythonSourceRoot), "ROCm parser source handoff refuses an existing output");
  fs.mkdirSync(state.pythonSourceRoot, { mode: 0o700 });
  const partial = path.join(state.pythonSourceRoot, ".CppHeaderParser-2.7.4.download"), curl = canonicalExecutable("/usr/bin/curl"),
    result = spawnSync(curl, [ "--fail", "--show-error", "--location", "--proto", "=https", "--proto-redir", "=https",
      "--max-redirs", "5", "--retry", "5", "--connect-timeout", "15", "--max-time", "90",
      "--max-filesize", String(rocmParserSource.bytes), "--output", partial, rocmParserSource.url ], { env, stdio: "inherit", timeout: 2 * 60 * 1000 });
  checkCommand(result, "Pinned ROCm parser source fetch failed");
  const stat = fs.lstatSync(partial);
  checkBuild(stat.isFile() && stat.size === rocmParserSource.bytes && fileHash(partial) === rocmParserSource.sha256,
    "Pinned ROCm parser source archive failed its size/SHA-256 check");
  fs.renameSync(partial, state.pythonArchive);
  writeJsonExclusive(state.pythonSourceReceipt, { version: 1, target: "rocm-parser-source", url: rocmParserSource.url,
    archive: { path: state.pythonArchive, bytes: rocmParserSource.bytes, sha256: rocmParserSource.sha256 },
    helperSha256: fileHash(__filename), producerSha256: scriptIdentity(path.join(repo, "scripts/build-native-rocm-host-runtime.js")) }, 0o600);
}

/** The helper digest records acquisition history, not the current reader's identity.
 * Reuse is bound to the current archive pin and consuming producer; unrelated CI
 * helper edits must not force a refetch of identical source bytes.
 * @param {any} receipt @param {string} pythonArchive @param {string} producerSha256 */
function assertRocmParserReceipt(receipt, pythonArchive, producerSha256) {
  checkBuild(hasExactBuildFields(receipt, [ "version", "target", "url", "archive", "helperSha256", "producerSha256" ]) && receipt.version === 1 &&
    receipt.target === "rocm-parser-source" && receipt.url === rocmParserSource.url &&
    hasExactBuildFields(receipt.archive, [ "path", "bytes", "sha256" ]) && receipt.archive.path === pythonArchive &&
    receipt.archive.bytes === rocmParserSource.bytes && receipt.archive.sha256 === rocmParserSource.sha256 &&
    typeof receipt.helperSha256 === "string" && /^[a-f0-9]{64}$/.test(receipt.helperSha256) &&
    receipt.producerSha256 === producerSha256,
  "ROCm parser source receipt does not bind acquisition metadata, current producer, and pinned archive");
}

/** Re-admit the exact same-run parser sdist without changing the public ROCm Git fetch receipt.
 * @param {Pick<ReturnType<typeof rocmSourceStatePaths>, "pythonArchive" | "pythonSourceReceipt">} state */
function verifyRocmParserSource(state) {
  const receipt = readBuildJson(state.pythonSourceReceipt), producer = path.join(repo, "scripts/build-native-rocm-host-runtime.js");
  assertRocmParserReceipt(receipt, state.pythonArchive, scriptIdentity(producer));
  const stat = fs.lstatSync(state.pythonArchive);
  if (!stat.isFile() || fs.realpathSync(state.pythonArchive) !== state.pythonArchive || stat.size !== rocmParserSource.bytes ||
      fileHash(state.pythonArchive) !== rocmParserSource.sha256) { throw new Error("ROCm parser source archive changed after acquisition"); }
  return receipt;
}

/** Resolve single-repository revisions from the consuming producers' own pins.
 * @param {"hermes"|"acpp"|"linux"|"compiler"|"rocm"} target @returns {Record<string,{revision:string}>} */
function sourcePins(target) {
  if (target === "hermes") { return { hermes: hermesPins }; }
  if (target === "acpp") { return { acpp: { revision: syclRevision }}; }
  return gitSourceComponents(target);
}

/** Single-repository producers bind the current Git and fetcher identities. Historical SDK cohorts
 * retain the original runner's identities, checked against local tools only at acquisition.
 * @param {any} receipt @param {any} roots @param {"hermes" | "acpp" | "linux" | "compiler" | "rocm"} target
 * @param {string} source @param {string} [expectedFetcherSha256] @param {{path:string,sha256:string}} [producerGit] */
function assertSdkFetchProvenance(receipt, roots, target, source, expectedFetcherSha256, producerGit) {
  const selected = sourcePins(target), names = /** @type {(keyof typeof origins)[]} */ (Object.keys(selected).sort()),
    recipe = sourceRecipe(target), git = receipt?.git, fetcherSha256 = receipt?.fetcherSha256,
    single = target === "hermes" || target === "acpp",
    error = single ? "Native " + target + " fetch receipt does not bind this run's original pinned source and producer inputs" :
      "Native " + target + " source fetch receipt does not bind this run's complete pinned source cohort";
  // The producer's schema is shared, but every revision, root and recipe is independently derived here.
  checkBuild((!single || producerGit && expectedFetcherSha256 !== undefined) &&
    hasExactBuildFields(git, [ "path", "sha256" ]) && typeof git.path === "string" &&
    path.posix.isAbsolute(git.path) && path.posix.normalize(git.path) === git.path && !/[\r\n\0]/.test(git.path) &&
    isSha256(git.sha256) && (!producerGit || git.path === producerGit.path && git.sha256 === producerGit.sha256) &&
    isSha256(fetcherSha256) && (expectedFetcherSha256 === undefined || fetcherSha256 === expectedFetcherSha256) &&
    hasExactBuildFields(roots, names) && hasExactBuildFields(receipt.components, names) &&
    isDeepStrictEqual(receipt, { ...fetchScope(target), git, fetcherSha256, components: receipt.components,
      recipe: { sha256: jsonHash(JSON.stringify(recipe)), files: recipe.graph }}),
  error);
  for (const name of names) {
    const root = path.join(source, "roots", name), component = selected[name];
    if (!component || !origins[name] || roots[name] !== root ||
        !isDeepStrictEqual(receipt.components[name], gitFetchComponent(origins[name], component.revision, root))) {
      throw new Error(single ? error : "Native " + target + " source fetch receipt changed its pinned component: " + name);
    }
  }
}

/** Validate acquisition identity without rewriting the immutable fetch receipt.
 * @param {any} receipt @param {any} roots @param {"hermes" | "acpp"} target @param {string} source
 * @param {string} git @param {string} gitSha256 @param {string} fetcherSha256 */
function assertGitFetchProvenance(receipt, roots, target, source, git, gitSha256, fetcherSha256) {
  checkBuild(target === "hermes" || target === "acpp",
    "Native " + target + " fetch receipt does not bind this run's original pinned source and producer inputs");
  assertSdkFetchProvenance(receipt, roots, target, source, fetcherSha256, { path: git, sha256: gitSha256 });
}

/** Bind an original preparation receipt to the one target and run-scoped output root.
 * Full file/pin/recipe admission remains in verifyPreparedSdkSources().
 * @param {any} receipt @param {"linux" | "compiler"} target @param {string} output */
function assertPreparedSdkPaths(receipt, target, output) {
  const selected = sdkComponents(target), names = /** @type {(keyof typeof selected)[]} */ (Object.keys(selected).sort());
  checkBuild(receipt?.version === 2 && receipt.target === target && receipt.status === "PASS" && receipt.compiled === false &&
    receipt.buildOnly === true && receipt.publicationQualified === false && hasExactBuildFields(receipt.prepared, names),
  `Prepared ${target} source receipt does not bind the pinned source cohort`);
  for (const name of names) {
    const row = receipt.prepared[name], component = selected[name];
    checkBuild(row && row.root === path.join(output, name) && row.revision === component?.revision,
      `Prepared ${target} source receipt changed its run-scoped component: ` + name);
  }
}

/** Share exact root integrity checks between single- and multi-repository source cohorts.
 * @param {string} root @param {string} origin @param {string} revision @param {string} git
 * @param {NodeJS.ProcessEnv} env @param {string} label */
function verifyBareSdkSourceRoot(root, origin, revision, git, env, label) {
  const rootStat = fs.lstatSync(root), shallowStat = fs.lstatSync(path.join(root, "shallow")), config = fs.readFileSync(path.join(root, "config"), "utf8"),
    packs = path.join(root, "objects/pack"), packStat = fs.lstatSync(packs);
  checkBuild(isPlainDirectory(rootStat) && fs.realpathSync(root) === root &&
    isPlainFile(shallowStat) && isPlainDirectory(packStat) &&
    /\[core\][\s\S]*?\bbare\s*=\s*true/i.test(config) &&
    config.match(/\[remote "origin"\]([\s\S]*?)(?=\n\[|$)/)?.[1]?.match(/^\s*url\s*=\s*(.*?)\s*$/m)?.[1] === origin &&
    !/partialclone|promisor/i.test(config) && !fs.readdirSync(packs).some(name => name.endsWith(".promisor")),
  `Native ${label} bare source root is incomplete or differs from its pinned fetch receipt`);
  /** @param {string[]} args */
  const gitText = args => runChecked(git, args, { env, timeout: 60_000, maxBuffer: 8 << 20 },
    `Native ${label} pinned Git root verification failed`).stdout || "";
  if (gitText([ "-C", root, "rev-parse", "--is-bare-repository" ]).trim() !== "true" ||
      gitText([ "-C", root, "rev-parse", "--verify", revision + "^{commit}" ]).trim() !== revision ||
      gitText([ "-C", root, "rev-parse", "--verify", "refs/heads/mom-native-source^{commit}" ]).trim() !== revision) {
    throw new Error(`Native ${label} Git root is not the fetched pinned shallow revision`);
  }
}

/** Verify the run-scoped fetched bare Git root before passing it to the original producer.
 * @param {{env:NodeJS.ProcessEnv}} paths @param {{source:string}} state @param {string} git */
function verifyHermesSource(paths, state, git) { return verifyBareSourceCohort(gitCohort(state.source), "hermes", git, paths.env); }

/** Check the one ACPP checkout path that the source-only handoff promises to preserve.
 * Full HEAD/diff/file/patch admission remains in verifyPreparedSdkSources().
 * @param {any} receipt @param {Pick<ReturnType<typeof acppStatePaths>, "preparedCheckout">} state */
function assertAcppPreparedSource(receipt, state) {
  checkBuild(receipt?.target === "acpp" && receipt?.prepared?.acpp?.root === state.preparedCheckout &&
    receipt.prepared.acpp.revision === syclRevision,
  "Prepared ACPP checkout does not bind this run's pinned source path and revision");
}

/** Verify fetch and original offline-preparation receipts before retaining source-only state.
 * @param {Pick<ReturnType<typeof ciPaths>, "env">} paths
 * @param {Pick<ReturnType<typeof acppStatePaths>, "source" | "preparedReceipt" | "preparedCheckout">} state @param {string} git */
function verifyAcppSource(paths, state, git) {
  const fetchReceipt = verifyBareSourceCohort(gitCohort(state.source), "acpp", git, paths.env),
    preparedReceipt = verifyPreparedSdkSources(state.preparedReceipt, "acpp");
  assertAcppPreparedSource(preparedReceipt, state);
  return { fetchReceipt, preparedReceipt };
}

/** @typedef {Pick<ReturnType<typeof linuxSourceStatePaths>, "source" | "fetchReceipt" | "rootsFile" |
 * "preparedReceipt" | "compilerPreparedReceipt" | "linuxPrepared" | "compilerPrepared">} LinuxPreparedSources */

/** Verify the immutable fetch records and every pinned bare Git root offline.
 * @param {ReturnType<typeof gitCohort>} state @param {"compiler"|"rocm"|"hermes"|"acpp"} target
 * @param {string} git @param {NodeJS.ProcessEnv} env */
function verifyBareSourceCohort(state, target, git, env) {
  const receipt = readBuildJson(state.fetchReceipt), roots = readBuildJson(state.rootsFile),
    label = target === "rocm" ? "ROCm" : target, single = target === "hermes" || target === "acpp";
  if (single) {
    assertGitFetchProvenance(receipt, roots, target, state.source, git, fileHash(git), scriptIdentity(path.join(repo, fetcher)));
  } else {
    assertSdkFetchProvenance(receipt, roots, target, state.source);
  }
  const gitEnv = { ...sdkSourceEnvironment(env), GIT_ALLOW_PROTOCOL: "file", ...(single ? {} : { GIT_NO_LAZY_FETCH: "1" }) };
  for (const [ name, component ] of Object.entries(sourcePins(target))) {
    const origin = origins[/** @type {keyof typeof origins} */ (name)];
    if (!component || !origin) { throw new Error(`Native ${label} source selection omitted a pinned component: ` + name); }
    verifyBareSdkSourceRoot(path.join(state.source, "roots", name), origin, component.revision, git, gitEnv, single ? label : label + " " + name);
  }
  return receipt;
}

/** Re-admit the original multi-repository fetch and prepared source receipts without network access.
 * Only producer inputs belong here; callers need no fabricated CI archive/run fields.
 * @param {Pick<ReturnType<typeof ciPaths>, "env">} paths @param {LinuxPreparedSources} state @param {string} git */
function verifyLinuxSources(paths, state, git) {
  const receipt = verifyBareSourceCohort(state, "compiler", git, paths.env),
    preparedReceipt = verifyPreparedSdkSources(state.preparedReceipt, "linux"),
    compilerPreparedReceipt = verifyPreparedSdkSources(state.compilerPreparedReceipt, "compiler");
  assertPreparedSdkPaths(preparedReceipt, "linux", state.linuxPrepared);
  assertPreparedSdkPaths(compilerPreparedReceipt, "compiler", state.compilerPrepared);
  return { fetchReceipt: receipt, preparedReceipt, compilerPreparedReceipt };
}

/** Exact source roots and preparation outputs for the shared Linux/compiler source handoff.
 * @param {ReturnType<typeof linuxSourceFiles>} state @param {Record<string, string>} roots */
function linuxSourcePreparationPlan(state, roots) {
  const compilerComponents = sdkComponents("compiler"), compilerNames = Object.keys(compilerComponents).sort(),
    linuxComponents = sdkComponents("linux"), linuxNames = Object.keys(linuxComponents).sort();
  checkBuild(hasExactBuildFields(roots, compilerNames) && !compilerNames.some(name => roots[name] !== path.join(state.source, "roots", name)),
    "Native Linux source handoff needs the exact ten compiler-target bare roots");
  const linuxRoots = Object.fromEntries(linuxNames.map(name => [ name, roots[name] ]));
  return [
    { target: "linux", roots: linuxRoots, output: state.linuxPrepared },
    { target: "compiler", roots: Object.fromEntries(compilerNames.map(name => [ name, roots[name] ])), output: state.compilerPrepared },
  ];
}

/** The fetcher runs once for the superset cohort; preparation then produces two independent
 * target receipts from the same original bare roots without rewriting either receipt.
 * @param {{source:string}} state @param {string} git */
function linuxSourceFetchArgs(state, git) { return [ "compiler", git, state.source, "--allow-network" ]; }

/** Verify current producer identities at acquisition. Restored cohorts keep their original provenance.
 * @param {ReturnType<typeof gitCohort>} state @param {"compiler"|"rocm"} target @param {NodeJS.ProcessEnv} env */
function fetchGitCohort(state, target, env) {
  const git = canonicalExecutable("/usr/bin/git"), args = target === "compiler" ? linuxSourceFetchArgs : rocmSourceFetchArgs;
  runNode(fetcher, args(state, git), env, 15 * 60 * 1000);
  const receipt = readBuildJson(state.fetchReceipt), roots = readBuildJson(state.rootsFile);
  assertSdkFetchProvenance(receipt, roots, target, state.source, scriptIdentity(path.join(repo, fetcher)), { path: git, sha256: fileHash(git) });
  return { git, roots };
}

/** Fetch the exact pinned shared source cohort and prepare both existing consumer views offline.
 * @param {ReturnType<typeof ciPaths>} paths */
function fetchLinuxSources(paths) {
  const state = linuxSourceStatePaths(paths), { git, roots } = fetchGitCohort(state, "compiler", paths.env),
    plan = linuxSourcePreparationPlan(state, roots);
  fs.mkdirSync(state.prepared);
  for (const preparation of plan) { prepareSdkSources(preparation.target, preparation.roots, preparation.output, paths.env); }
  verifyLinuxSources(paths, state, git);
  packListedState(state.sourceTar, temp, [ state.sourceName ]);
  const outputs = { bundle_sha256: fileHash(state.sourceTar) };
  appendWorkflowOutputs(paths.env, outputs);
  return outputs;
}

/** @param {Pick<ReturnType<typeof rocmSourceStatePaths>, "source">} state @param {string} git */
function rocmSourceFetchArgs(state, git) { return [ "rocm", git, state.source, "--allow-network" ]; }

/** Re-admit the immutable same-run ROCm acquisition receipt and each pinned bare Git root.
 * @param {Pick<ReturnType<typeof ciPaths>, "env">} paths
 * @param {Pick<ReturnType<typeof rocmSourceStatePaths>, "source" | "rootsFile" | "fetchReceipt" | "pythonArchive" | "pythonSourceReceipt">} state
 * @param {string} git */
function verifyRocmSources(paths, state, git) {
  const receipt = verifyBareSourceCohort(state, "rocm", git, paths.env);
  verifyRocmParserSource(state);
  return receipt;
}

/** Fetch the four pinned ROCm Git roots once, re-admit them offline, and retain only this source cohort. @param {ReturnType<typeof ciPaths>} paths */
function fetchRocmSources(paths) {
  const state = rocmSourceStatePaths(paths), { git } = fetchGitCohort(state, "rocm", paths.env);
  fetchRocmParserSource(state, paths.env);
  verifyRocmSources(paths, state, git);
  packListedState(state.sourceTar, temp, [ state.sourceName ]);
}

/** Run `scripts/install-dev.sh` under sudo with a bounded remaining deadline.
 * @param {ReturnType<typeof ciPaths>} paths @param {string} workspace @param {string} component
 * @param {number} stepCapMs @param {number} deadline @param {string} budgetError @param {string} failError */
function runDevInstaller(paths, workspace, component, stepCapMs, deadline, budgetError, failError) {
  for (const extra of [[], [ "--validate-only" ]]) {
    const timeout = Math.min(stepCapMs, deadline - Date.now());
    if (timeout <= 0) { throw new Error(budgetError); }
    const result = spawnSync("sudo", [ "env", "MOM_BUILD_JOBS=4", "MOM_DEV_WORKSPACE=" + workspace,
      path.join(repo, "scripts/install-dev.sh"), "--component", component, "--jobs", "4", ...extra ],
    { cwd: repo, env: paths.env, stdio: "inherit", timeout });
    checkCommand(result, failError);
  }
}

/** Use the repository's signed oneAPI package route; its oneapi component also installs the existing
 * base set containing CMake, Ninja, Python, binutils and xz. It does not install umbrella products.
 * @param {ReturnType<typeof ciPaths>} paths */
function provisionOneApi(paths, workspace = "/var/tmp/mom-dev-native-llvm21-" + path.basename(paths.source).replace(/^mom-native-prerequisites-/, ""),
  budgetMs = 90 * 60 * 1000) {
  const installer = path.join(repo, "scripts/install-dev.sh");
  if (!Number.isInteger(budgetMs) || budgetMs < 1 || budgetMs > 90 * 60 * 1000) { throw new Error("Invalid bounded oneAPI provisioning budget"); }
  const deadline = Date.now() + budgetMs, validateTimeout = Math.min(2 * 60 * 1000, deadline - Date.now());
  if (validateTimeout <= 0) { throw new Error("Intel 2026.2 provisioning budget expired"); }
  const existing = spawnSync(installer, [ "--component", "oneapi", "--jobs", "4", "--validate-only" ],
    { cwd: repo, env: paths.env, stdio: "inherit", timeout: validateTimeout });
  if (!commandSucceeded(existing)) {
    runDevInstaller(paths, workspace, "oneapi", 45 * 60 * 1000, deadline,
      "Intel 2026.2 provisioning budget expired", "Intel 2026.2 signed APT provisioning or validation failed");
  }
  for (const file of [ "/usr/bin/cmake", "/usr/bin/ninja", "/usr/bin/python3", "/usr/bin/ld" ]) {
    try {
      if (!fs.statSync(file).isFile()) { throw new Error(); }
      fs.accessSync(file, fs.constants.X_OK);
    } catch {
      throw new Error("Missing Linux LLVM build prerequisite: " + file);
    }
  }
  linuxNativeSdkLldPath("/opt/intel/oneapi/compiler/2026.2/bin/icpx");
}

/** Provision only the existing pinned DPC++ and minimal CUDA developer components.
 * @param {ReturnType<typeof ciPaths>} paths @param {string} workspace @param {number} [budgetMs] */
function provisionDpcppCudaInputs(paths, workspace, budgetMs = 40 * 60 * 1000) {
  checkBuild(Number.isInteger(budgetMs) && budgetMs >= 1 && budgetMs <= 45 * 60 * 1000 &&
    ![ "/opt/dpcpp", "/usr/local/cuda-12.9", "/usr/local/cuda" ].some(file => existingEntry(file)),
  "DPC++/CUDA provisioning needs fresh install roots and a bounded budget");
  runDevInstaller(paths, workspace, "dpcpp,cuda", 40 * 60 * 1000, Date.now() + budgetMs,
    "DPC++/CUDA input provisioning budget expired", "Pinned DPC++/CUDA provisioning or validation failed");
}

/** Reject an unpinned or redirected source tar before any extraction or provisioning.
 * @param {string} file @param {string} expectedSha256 */
function dpcppSourceArchivePin(file, expectedSha256) {
  try {
    checkBuild(isSha256(expectedSha256), "pin");
    canonicalFile(file, "DPC++/CUDA source tar", { singleLink: true, minBytes: 1, maxBytes: 16 * 1024 ** 3 });
    checkBuild(fileHash(file) === expectedSha256, "hash");
  } catch (cause) { throw new Error("DPC++/CUDA input stage requires the externally pinned same-run source tar", { cause }); }
  return expectedSha256;
}

/** Both restored DPC++/CUDA inputs are externally sealed by the producer job's outputs.
 * @param {NodeJS.ProcessEnv} environment @returns {{bundleSha256:string,manifestSha256:string}} */
function dpcppCudaInputPins(environment) {
  const bundleSha256 = environment["MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256"] || "",
    manifestSha256 = environment["MOM_NATIVE_LINUX_DPCPP_CUDA_MANIFEST_SHA256"] || "";
  checkBuild(isSha256(bundleSha256) && isSha256(manifestSha256),
    "DPC++/CUDA bundle and manifest must both have external SHA-256 pins");
  return { bundleSha256, manifestSha256 };
}

/** Restore and verify Linux sources, provision the pinned compiler and minimal CUDA inputs, then retain a raw same-run tar.
 * @param {ReturnType<typeof ciPaths>} paths */
function buildDpcppCudaInputs(paths) {
  const state = dpcppCudaInputsStatePaths(paths, paths.env), git = canonicalExecutable("/usr/bin/git");
  checkBuild(!existingEntry(state.root) && !existingEntry(state.sdkTar),
    "DPC++/CUDA input stage refuses an existing output");
  const sourceTarSha256 = dpcppSourceArchivePin(state.incomingSourceTar, paths.env["MOM_NATIVE_LINUX_SOURCE_BUNDLE_SHA256"] || "");
  extractState(state.incomingSourceTar, temp, [ state.linux.sourceName ]);
  verifyLinuxSources(paths, state.linux, git);
  fs.unlinkSync(state.incomingSourceTar);
  const workspace = "/var/tmp/mom-dev-native-dpcpp-cuda-" + paths.suffix;
  if (existingEntry(workspace)) { throw new Error("DPC++/CUDA installer workspace already exists"); }
  provisionDpcppCudaInputs(paths, workspace);
  stageDpcppCudaInputs(state, { dpcpp: "/opt/dpcpp", cuda: "/usr/local/cuda-12.9" },
    { kind: "source-tar", sha256: sourceTarSha256 }, paths.env);
  packListedState(state.sdkTar, temp, [ state.name ]);
  const outputs = { bundle_sha256: fileHash(state.sdkTar), manifest_sha256: fileHash(state.manifest) };
  appendWorkflowOutputs(paths.env, outputs);
  return outputs;
}

/** Use acquisition's shared offline verifier after every transport; the public producer also
 * checks original archive digests before compilation.
 * @param {{ioSource:string}} paths */
function verifyIoSource(paths) { return verifyIoArchives(paths.ioSource); }

/** The LLVM/OpenSSL and libuv/zlib source state tar. @param {{suffix: string}} paths */
function sourcesTarName(paths) { return sourceArchiveName(paths, "llvm21"); }

/** Restore the pinned source state, verify it, then remove the consumed transfer file to leave room
 * for the producer's own state tar.
 * @param {ReturnType<typeof ciPaths>} paths @param {string} [deadlineEpoch] */
function restoreSources(paths, deadlineEpoch) {
  const { incomingTar: file } = sourceArchives(paths, "llvm21"), roots = [ paths.sourceName, paths.ioSourceName ];
  extractState(file, temp, roots, roots, deadlineEpoch ? ioOpenSslChildTimeout(deadlineEpoch, 30 * 60 * 1000, Date.now(), 5 * 60 * 1000) : undefined);
  runNode(fetcher, [ "verify-build", paths.source ], paths.env,
    deadlineEpoch ? ioOpenSslChildTimeout(deadlineEpoch, 2 * 60 * 1000, Date.now(), 5 * 60 * 1000) : 2 * 60 * 1000);
  verifyIoSource(paths);
  fs.unlinkSync(file);
}

/** Fetch, verify, and retain only the pinned bare Hermes source root for its consumer job.
 * @param {ReturnType<typeof ciPaths>} paths */
function fetchHermesSource(paths) {
  const state = hermesStatePaths(paths), git = canonicalExecutable("/usr/bin/git");
  runNode(fetcher, [ "hermes", git, state.source, "--allow-network" ], paths.env, 15 * 60 * 1000);
  verifyHermesSource(paths, state, git);
  packState(state.sourceTar, temp, [ state.sourceName ]);
}

/** Fetch the pinned ACPP bare Git root, prepare its original working checkout offline, and
 * retain both plus their receipts without compiling or provisioning an SDK.
 * @param {ReturnType<typeof ciPaths>} paths */
function fetchAcppSource(paths) {
  const state = acppStatePaths(paths), git = canonicalExecutable("/usr/bin/git");
  // The fetcher is the only networked step; the existing preparer allows only local Git transport.
  runNode(fetcher, [ "acpp", git, state.source, "--allow-network" ], paths.env, 15 * 60 * 1000);
  verifyBareSourceCohort(state, "acpp", git, paths.env);
  prepareSdkSources("acpp", readBuildJson(state.rootsFile), state.prepared, paths.env);
  verifyAcppSource(paths, state, git);
  packListedState(state.sourceTar, temp, [ state.sourceName ]);
}

/** Fetch only the original pinned source archive and preserve its immutable receipt at the same /tmp path. @param {ReturnType<typeof ciPaths>} paths */
function fetchZstdSource(paths) {
  const state = zstdStatePaths(paths);
  runNode(fetcher, [ "zstd", state.source, "--allow-network" ], paths.env,
    15 * 60 * 1000);
  verifyZstdArchive(state.source);
  packState(state.sourceTar, temp, [ state.sourceName ]);
}

/** CI tools and the shared support producers require canonical executable identities.
 * The LLVM CLI itself keeps the invocation aliases in its plan. */
function linuxHostCompilers() {
  return { cc: canonicalExecutable(linuxLlvmTools.cc), cxx: canonicalExecutable(linuxLlvmTools.cxx) };
}

function linuxCmakeTools() {
  return { cmake: canonicalExecutable(linuxLlvmTools.cmake), ninja: canonicalExecutable(linuxLlvmTools.ninja),
    ...linuxHostCompilers() };
}

function hermesBuildTools() { return { ...linuxCmakeTools(), git: canonicalExecutable("/usr/bin/git") }; }

/** Return the exact public producer command for the fetched bare Git root, not its cohort parent.
 * @param {{source:string,sdkRoot:string}} state @param {ReturnType<typeof hermesBuildTools>} tools @param {string} jobs
 * @param {string} [toolchain] the glibc sysroot's CMake toolchain file */
function hermesBuildCommand(state, tools, jobs, toolchain) {
  const source = path.join(state.source, "roots/hermes");
  hermesSdkPlan(source, state.sdkRoot, tools, Number(jobs), "linux", toolchain);
  return { script: "scripts/build-native-hermes.js", args: [ source, state.sdkRoot, tools.git, tools.cmake, tools.cc,
    tools.cxx, tools.ninja, jobs ]};
}

/** Accept only the producer's canonical absolute patch location; tool paths and every hash stay exact.
 * @param {unknown} fingerprints @param {ReturnType<typeof hermesBuildTools>} tools @param {string[]} patches */
function assertHermesSdkFingerprints(fingerprints, tools, patches) {
  const toolNames = [ "cc", "cmake", "cxx", "git", "ninja" ], knownPatches = [ "runtime/hermes-host-rejections.patch" ];
  const canonicalAbsolute = (/** @type {unknown} */ value) => typeof value === "string" && value.length <= 4096 &&
    path.isAbsolute(value) && path.resolve(value) === value &&
    !Array.from(value).some(char => char.charCodeAt(0) < 32 || char.charCodeAt(0) >= 127 && char.charCodeAt(0) <= 159);
  ensure(isRecord(fingerprints) && hasExactBuildFields(tools, toolNames) &&
    isDeepStrictEqual(patches, knownPatches) && Object.values(tools).every(canonicalAbsolute),
  "Hermes SDK fingerprint plan is not the known bounded tool/patch set");
  const recordedPaths = Object.keys(fingerprints),
    toolPaths = Object.values(tools), aliases = /** @type {Record<string, string>} */ ({}),
    allowed = new Set(toolPaths);
  ensure(new Set(toolPaths).size === toolPaths.length && !recordedPaths.some(file => !canonicalAbsolute(file)),
    "Hermes SDK fingerprints contain duplicate or noncanonical paths");
  for (const relative of patches) {
    const suffix = "/" + relative, matches = recordedPaths.filter(file => file.endsWith(suffix));
    ensure(matches.length === 1, "Hermes SDK must record exactly one canonical path for each source patch");
    const sourcePath = matches[0] || "";
    if (allowed.has(sourcePath)) { throw new Error("Hermes SDK patch identity collides with a tool fingerprint"); }
    allowed.add(sourcePath);
    aliases[relative] = sourcePath;
  }
  ensure(recordedPaths.length === allowed.size && !recordedPaths.some(file => !allowed.has(file)),
    "Hermes SDK fingerprints contain unknown or missing tool/patch entries");
  for (const file of toolPaths) {
    if (fingerprints[file] !== fileHash(file)) { throw new Error("Hermes SDK tool fingerprint changed: " + file); }
  }
  for (const [ relative, sourcePath ] of Object.entries(aliases)) {
    ensure(fingerprints[sourcePath] === fileHash(path.join(repo, relative)), "Hermes SDK patch fingerprint changed: " + relative);
  }
}

/** Use the shared strict SDK admission; add only run-specific tool and command-plan identity.
 * @param {{source:string,sdkRoot:string}} state @param {ReturnType<typeof hermesBuildTools>} tools @param {string} jobs
 * @param {string} [toolchain] the glibc sysroot's CMake toolchain file */
function auditHermesSdk(state, tools, jobs, toolchain) {
  const command = hermesBuildCommand(state, tools, jobs, toolchain), receiptPath = path.join(state.sdkRoot,
      "result.json"),
    receipt = readBuildJson(receiptPath), before = readBuildJson(path.join(state.sdkRoot, "before.json")),
    plan = hermesSdkPlan(command.args[0] || "", state.sdkRoot, tools, Number(jobs), "linux", toolchain);
  nativeHermesInputs(receiptPath);
  assertHermesSdkFingerprints(receipt.fingerprints, tools, plan.patches);
  ensure(isDeepStrictEqual(before.configure, plan.configure) && isDeepStrictEqual(before.compile, plan.compile),
    "Native Hermes SDK does not record this run's explicit Intel tools and producer command plan");
  return receipt;
}

/** Keep descriptor keys in producer order. The serialized config is hashed. */
function linuxOpenSslTools() {
  return { ar: canonicalExecutable("/usr/bin/ar"), cc: canonicalExecutable(linuxLlvmTools.cc),
    make: canonicalExecutable("/usr/bin/make"), perl: canonicalExecutable("/usr/bin/perl"),
    ranlib: canonicalExecutable("/usr/bin/ranlib"), tar: canonicalExecutable("/usr/bin/tar") };
}

function linuxZstdTools() {
  return { ar: canonicalExecutable("/usr/bin/ar"), cc: canonicalExecutable(linuxLlvmTools.cc),
    make: canonicalExecutable("/usr/bin/make"), mkdir: canonicalExecutable("/usr/bin/mkdir"),
    tar: canonicalExecutable("/usr/bin/tar") };
}

/** @typedef {{source:string, archive:string, sdkRoot:string, toolsFile:string}} ArchiveState */

/** @param {ArchiveState} state @param {ReturnType<typeof linuxZstdTools>} tools */
function zstdRecipe(state, tools) {
  return { command: { script: "scripts/build-native-zstd.js", args: [ state.archive, state.sdkRoot, state.toolsFile ]},
    config: { version: 1, jobs: 4, tools }, audit: () => auditZstdSdk(state, tools, state.toolsFile) };
}

/** Reuse producer admission, then join its original-input path to this run's verified acquisition.
 * @param {Omit<ArchiveState, "toolsFile">} state @param {ReturnType<typeof linuxZstdTools>} tools
 * @param {string} toolsFile
 * @param {{verifyArchive?: typeof verifyZstdArchive, sdkInputs?: typeof nativeZstdInputs}} [readers] */
function auditZstdSdk(state, tools, toolsFile, readers = {}) {
  const fetched = (readers.verifyArchive || verifyZstdArchive)(state.source), archive = fetched.archives?.["zstd"],
    sdk = (readers.sdkInputs || nativeZstdInputs)(state.sdkRoot), record = readBuildJson(sdk.receipt),
    expectedTools = toolFingerprints(tools);
  ensure(archive && archive.path === state.archive && archive.sha256 === zstdPin.sha256 &&
    record.archive?.path === archive.path && record.archive.sha256 === archive.sha256 &&
    sdk.archive === path.join(state.sdkRoot, "lib/libzstd.a") && record.config?.sha256 === fileHash(toolsFile) &&
    record.plan?.jobs === 4 && isDeepStrictEqual(record.tools, expectedTools) &&
    sdk.files?.[state.archive] === archive.sha256 && sdk.files?.[sdk.receipt] === sdk.receiptSha256 &&
    /^[0-9a-f]{64}$/.test(sdk.files?.[sdk.archive] || ""),
  "Native zstd SDK does not bind this run's pinned archive, descriptor, tools and SDK root");
  return sdk;
}

function openmpBuildTools() {
  const { cc, cmake, cxx, ninja } = linuxCmakeTools();
  return { cc, cmake, cxx, ninja, readelf: canonicalExecutable("/usr/bin/readelf"),
    tar: canonicalExecutable("/usr/bin/tar") };
}

/** @param {ArchiveState} state @param {ReturnType<typeof openmpBuildTools>} tools @param {number} jobs */
function openmpRecipe(state, tools, jobs) {
  const args = [ state.archive, state.sdkRoot, state.toolsFile ];
  return { command: { script: "scripts/build-native-openmp-sdk.js", args },
    config: { version: 1, jobs, tools }, audit: () => auditOpenmpSdk(state, tools) };
}

/** Reuse full producer admission, then bind the artifact to this exact same-run source handoff.
 * @param {Omit<ArchiveState,"toolsFile">} state @param {Record<string,string>} tools */
function auditOpenmpSdk(state, tools) {
  const sdk = nativeOpenmpInputs(state.sdkRoot), record = readBuildJson(sdk.receipt),
    expectedTools = toolFingerprints(tools);
  ensure(record.archive.path === state.archive && record.fetchReceipt.path === path.join(state.source, "fetch.json") &&
    [ 2, 4 ].includes(record.plan.jobs) && isDeepStrictEqual(record.tools, expectedTools) &&
    sdk.archive === path.join(state.sdkRoot, "sdk/libomp.a") && sdk.files[state.archive] === record.archive.sha256 &&
    sdk.files[sdk.receipt] === sdk.receiptSha256 && sdk.files[sdk.archive] === record.sdk.sha256,
  "Static OpenMP SDK does not bind this run's pinned archive, tools and ACPP handoff path");
  return sdk;
}

/** @typedef {{ioSource:string, ioSdk:string, source:string, opensslSdk:string, opensslTools:string}} IoPaths */

function ioBuildTools() {
  return { cmake: canonicalExecutable("/usr/bin/cmake"), ninja: canonicalExecutable("/usr/bin/ninja"),
    openssl: linuxOpenSslTools() };
}

/** Separate readers permit local resume between the producers. Always recheck both after OpenSSL.
 * @param {IoPaths} paths @param {ReturnType<typeof ioBuildTools>} tools @param {number} jobs */
function ioOpenSslRecipe(paths, tools, jobs) {
  const libuv = path.join(paths.ioSource, ioPins.libuv.directory + ".tar.gz"),
    zlib = path.join(paths.ioSource, ioPins.zlib.directory + ".tar.gz"),
    archive = path.join(paths.source, "openssl-" + opensslPin.version + ".tar.gz"),
    config = { version: 1, jobs, tools: tools.openssl };
  function auditIo() {
    const io = nativeIoInputs(paths.ioSdk, "linux"), receipt = readBuildJson(io.receipt),
      inputs = { [libuv]: ioPins.libuv.sha256, [zlib]: ioPins.zlib.sha256 },
      fingerprints = Object.fromEntries([ tools.cmake, tools.openssl.cc, tools.ninja ].map(file =>
        [ file, fileHash(file) ]));
    ensure(receipt.target === "linux" && receipt.buildOnly === true && receipt.publicationQualified === false &&
      isDeepStrictEqual(receipt.inputs, inputs) && isDeepStrictEqual(receipt.fingerprints, fingerprints) &&
      !Object.entries(inputs).some(([ file, hash ]) => fileHash(file) !== hash) &&
      io.libraries.length === 2 && !io.libraries.some(file => !fs.statSync(file).isFile()),
    "Native I/O SDK does not bind this run's pinned source archives and exact tool paths");
    return io;
  }
  function auditOpenSsl() {
    const sdk = nativeOpenSslInputs(paths.opensslSdk, "linux"), receipt = readBuildJson(sdk.receipt),
      descriptor = readBuildJson(paths.opensslTools);
    ensure([ 2, 4 ].includes(descriptor?.jobs) && isDeepStrictEqual(descriptor, { ...config, jobs: descriptor.jobs }) &&
      sdk.receipt === path.join(paths.opensslSdk, "result.json") && receipt.archive?.path === archive &&
      receipt.archive.sha256 === opensslPin.sha256 && receipt.config?.sha256 === fileHash(paths.opensslTools) &&
      isDeepStrictEqual(receipt.tools, toolFingerprints(tools.openssl)) && fileHash(archive) === opensslPin.sha256 &&
      sdk.libraries.length === 2 && !sdk.libraries.some(file => !fs.statSync(file).isFile()),
    "Static OpenSSL SDK does not bind this run's pinned archive, descriptor and tools");
    return sdk;
  }
  return { config, auditIo, auditOpenSsl,
    io: { script: "scripts/build-native-io.js", args: [ libuv, zlib, paths.ioSdk, tools.cmake, tools.openssl.cc,
      tools.ninja, String(jobs) ]},
    openssl: { script: "scripts/build-native-openssl.js", args: [ archive, paths.opensslSdk, paths.opensslTools ]}};
}

/** Fetch (networked, from the pinned mirror release) and build the static libdrm SDK, or admit an existing one.
 * @param {{libdrmSource: string, libdrmSdk: string}} state @param {NodeJS.ProcessEnv} env */
function buildLibdrmSdk(state, env) {
  if (!fs.existsSync(state.libdrmSource)) {
    runNode("scripts/fetch-native-sdk-sources.js", [ "libdrm", state.libdrmSource, "--allow-network" ], env,
      10 * 60 * 1000);
  }
  runNode("scripts/fetch-native-sdk-sources.js", [ "verify-libdrm", state.libdrmSource ], env, 2 * 60 * 1000);
  if (!fs.existsSync(state.libdrmSdk)) {
    runNode("scripts/build-native-libdrm.js", [ path.join(state.libdrmSource, libdrmPin.fileName), state.libdrmSdk,
      canonicalExecutable(linuxLlvmTools.cc), canonicalExecutable("/usr/bin/meson"),
      canonicalExecutable("/usr/bin/ninja"), canonicalExecutable("/usr/bin/tar") ], env, 20 * 60 * 1000);
  }
  return nativeLibdrmInputs(state.libdrmSdk);
}


/** @typedef {{llvmSdk: string, images: {handoffRoot: string}, acppSdk: {sdkRoot: string}, acpp: {preparedCheckout: string},
 * dpcpp: {dpcppRoot: string, cudaRoot: string}, dpcppStatic: {staticComponent: string}, hermes: {sdkRoot: string},
 * rocm: {sdkRoot: string, runtimeOutput: string}, openmp: {sdkRoot: string}, zstd: {sdkRoot: string}, opensslSdk: string, ioSdk: string}} LinuxNativeSdkConfigState */

/** Query the pinned Intel driver's own LLD and preserve its ld.lld invocation alias.
 * @param {string} cxx
 * @param {(compiler: string, args: string[]) => {error?: Error, signal?: string | null, status: number | null, stdout: string, stderr?: string}} [query] */
function linuxNativeSdkLldPath(cxx, query = (compiler, args) => childProcess.spawnSync(compiler, args,
  { encoding: "utf8", timeout: 10000, maxBuffer: 16 * 1024 })) {
  if (!path.isAbsolute(cxx) || path.resolve(cxx) !== cxx || path.basename(cxx) !== "icpx" ||
      path.basename(path.dirname(cxx)) !== "bin") { throw new Error("Pinned Intel CXX path is not a canonical bin/icpx executable"); }
  const compilerRoot = path.dirname(path.dirname(cxx)), result = query(cxx, [ "-print-prog-name=ld.lld" ]), output = result.stdout;
  if (result.error || result.signal || result.status !== 0 || result.stderr || typeof output !== "string") {
    throw new Error(`Pinned Intel compiler LLD query failed (exit ${result.status}, signal ${result.signal || "none"})` +
      (result.stderr ? ": " + result.stderr.slice(-2048) : ""), { cause: result.error });
  }
  if (!/^[^\r\n]+\n?$/.test(output)) { throw new Error("Pinned Intel compiler LLD query did not return a single absolute path"); }
  const linker = output.endsWith("\n") ? output.slice(0, -1) : output;
  if (!path.isAbsolute(linker) || path.resolve(linker) !== linker || path.basename(linker) !== "ld.lld" ||
      Array.from(linker).some(char => char.charCodeAt(0) < 32 || (char.charCodeAt(0) >= 127 && char.charCodeAt(0) <= 159))) {
    throw new Error("Pinned Intel compiler LLD query did not return a single absolute ld.lld path");
  }
  /** @param {string} root @param {string} file */
  const inside = (root, file) => {
    const relative = path.relative(root, file);
    return Boolean(relative) && relative !== ".." && !relative.startsWith(".." + path.sep) && !path.isAbsolute(relative);
  };
  try {
    const realRoot = fs.realpathSync(compilerRoot), realLinker = fs.realpathSync(linker), stat = fs.statSync(realLinker);
    if (!inside(compilerRoot, linker) || !inside(realRoot, realLinker) || !stat.isFile()) {
      throw new Error("target is outside the compiler SDK or not a regular file");
    }
    fs.accessSync(linker, fs.constants.X_OK);
  } catch (error) {
    throw new Error("Pinned Intel compiler ld.lld is not executable within the pinned compiler SDK", { cause: error });
  }
  return linker;
}

/** The release frontdoor's exact source-composed Linux shape; no Core/factory receipts are fabricated.
 * @param {LinuxNativeSdkConfigState} state @param {{cc: string, cxx: string}} tools @param {string} [linker] */
function linuxNativeSdkDescriptorConfig(state, tools, linker = linuxNativeSdkLldPath(tools.cxx)) {
  if (!path.isAbsolute(linker) || path.basename(linker) !== "ld.lld") { throw new Error("Native application linker must be the selected absolute ld.lld"); }
  const image = path.join(state.images.handoffRoot, "cuda-images.inc"), acppBuild = path.join(state.acppSdk.sdkRoot, "build"),
    acppEnv = { CXX: tools.cxx, LLVM_CONFIG: path.join(state.llvmSdk, "bin/llvm-config"),
      MOM_AOT_OPENMP_LIBRARY: path.join(state.openmp.sdkRoot, "sdk/libomp.a"),
      MOM_AOT_ROCM_STATIC_ROOT: path.join(state.rocm.runtimeOutput, "sdk"),
      MOM_AOT_COMGR_RECEIPT: path.join(state.rocm.sdkRoot, "result.json"), MOM_AOT_LLD_ROOT: state.llvmSdk };
  return { version: 1,
    cpu: { env: { CC: tools.cc, CXX: tools.cxx }},
    gpu: {
      oneapi: { args: [ state.dpcpp.dpcppRoot ], env: { MOM_AOT_ONEAPI_CXX: tools.cxx }},
      dpcpp: { args: [ state.dpcpp.dpcppRoot, state.dpcpp.cudaRoot ], env: { MOM_AOT_CUDA_IMAGES: image }},
      "dpcpp-opencl": { args: [ state.dpcpp.dpcppRoot ]},
      "acpp-cuda": { args: [ state.acpp.preparedCheckout, acppBuild ], env: { ...acppEnv, MOM_AOT_CUDA_IMAGES: image }},
      "acpp-hip": { args: [ state.acpp.preparedCheckout, acppBuild ], env: acppEnv },
    },
    sdkSources: { acpp: path.join(state.acppSdk.sdkRoot, "result.json"), hermes: path.join(state.hermes.sdkRoot, "result.json"),
      rocm: path.join(state.rocm.runtimeOutput, "result.json"), cudaImages: image, openmpSdk: state.openmp.sdkRoot, zstd: state.zstd.sdkRoot },
    controller: { source: path.join(state.hermes.sdkRoot, "source"), build: path.join(state.hermes.sdkRoot, "build"), openssl: state.opensslSdk,
      io: state.ioSdk, cc: tools.cc, nvml: path.join(state.dpcpp.cudaRoot, "include/nvml.h") },
    sdk: { defaultCompiler: "oneapi", cxx: tools.cxx, flags: [], libraries: [],
      // Host archives contain Intel LTO bitcode; link with the pinned Intel driver's own LLD.
      links: [ "--ld-path=" + linker, "-Wl,--threads=2", "-Wl,--thinlto-jobs=2",
        "-Wl,-T," + path.join(repo, "runtime/static-constructors.ld"), path.join(state.dpcpp.dpcppRoot, "lib/libsycl-devicelib-host.a") ],
      sdkObjects: [], dpcppComponent: state.dpcppStatic.staticComponent },
  };
}


const api = {
  linuxNativeSdkLldPath, linuxNativeSdkDescriptorConfig, linuxCmakeTools, linuxHostCompilers, buildLibdrmSdk,
  assertHermesSdkFingerprints, auditHermesSdk, auditOpenmpSdk, auditZstdSdk, hermesBuildCommand, hermesBuildTools,
  ioBuildTools, ioOpenSslRecipe, linuxZstdTools, openmpRecipe, openmpBuildTools, zstdRecipe, ciRunRoot, jobRoot, linuxSourceFiles, rocmSourceFiles, sourcesTarName, acppStatePaths, assertGitFetchProvenance,
  assertAcppPreparedSource,
  assertPreparedSdkPaths, assertRocmParserReceipt, assertSdkFetchProvenance, buildDpcppCudaInputs,
  ciPaths, dpcppCudaInputPins, dpcppCudaInputsStatePaths, dpcppSourceArchivePin, fetchAcppSource,
  fetchHermesSource, fetchLinuxSources, fetchRocmParserSource, fetchRocmSources, fetchZstdSource,
  hermesStatePaths, linuxSourceFetchArgs, prepareLinuxSysrootCi, linuxSourcePreparationPlan, linuxSourceStatePaths, openmpStatePaths, provisionOneApi,
  restoreSources, rocmParserSource, rocmPinnedHostPackages, rocmSourceFetchArgs, rocmSourceStatePaths, verifyAcppSource,
  verifyHermesSource, verifyIoSource, verifyLinuxSources, verifyRocmParserSource, verifyRocmSources, zstdStatePaths };
Object.assign(exports, api);
module.exports = api;
