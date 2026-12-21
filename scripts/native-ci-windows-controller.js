"use strict";

const { publishHashes } = require("./native-ci-windows-job");

// Native CI Windows controller-support SDKs (I/O/OpenSSL and Hermes) built on Windows runners.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"),
  { isDeepStrictEqual } = require("node:util"), { ciBuildJobs, ciSuffix } = require("./native-ci-job"),
  { hasExactBuildFields, fileHash, readBuildJsonSnapshot, sourceInputs } = require("./build-source-inputs"),
  { ioPins, ioRecipeFiles, nativeIoInputs } = require("./build-native-io"),
  { nativeOpenSslInputs, opensslPin, opensslBuildRecipe } = require("./build-native-openssl"),
  { verifyIoArchives, fetchIoArchives, fetchWindowsOpenSslArchives } = require("./fetch-native-sdk-sources"),
  { hermesSdkPlan } = require("./build-native-hermes");
const { ioFingerprints, hermesEvidence, matchesHermes, verifyHermesArtifacts, canonicalHermesOriginalRoot,
  copyWindowsControllerIntelRuntime, copyWindowsControllerPath,
  extractWindowsHermesSource, readWindowsHermesSource, verifyWindowsHermesSourceHandoff, windowsControllerReadJson,
  windowsControllerIntelRuntimeEntries, windowsControllerPackageInventory, windowsControllerRegularFile,
  windowsHermesSourceName, copyIo, copyHermes, supportHandoff, toolKeys } = require("./native-windows-recipes-support");
const repo = path.resolve(__dirname, "..");

/** Fresh native Windows controller-support outputs; the Hermes source tar is same-run Linux input.
 * @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @param {"io" | "hermes"} [kind] */
function windowsControllerStatePaths(environment = process.env, platform = process.platform, kind = "io") {
  const runnerTemp = environment["RUNNER_TEMP"] || "";
  if (platform !== "win32" || ![ "io", "hermes" ].includes(kind) || !path.isAbsolute(runnerTemp)) {
    throw new Error("Windows controller-support CI needs a Windows runner and RUNNER_TEMP");
  }
  const canonicalTemp = fs.realpathSync(runnerTemp), suffix = ciSuffix(environment),
    workName = "mom-native-windows-controller-" + kind + "-" + suffix, workRoot = path.join(canonicalTemp, workName),
    outputName = "native-windows-controller-" + kind + "-" + suffix,
    outputRoot = path.join(canonicalTemp, outputName), archive = path.join(canonicalTemp, outputName + ".tar"),
    expectedEnvironment = "MOM_NATIVE_WINDOWS_CONTROLLER_" + kind.toUpperCase() + "_DIR";
  const samePath = (/** @type {string} */ left, /** @type {string} */ right) => path.resolve(left).toLowerCase() === path.resolve(right).toLowerCase();
  if (!samePath(canonicalTemp, path.resolve(runnerTemp)) || !fs.lstatSync(canonicalTemp).isDirectory() ||
      !samePath(environment[expectedEnvironment] || "", workRoot) || path.dirname(workRoot) !== canonicalTemp ||
      path.dirname(outputRoot) !== canonicalTemp) {
    throw new Error("Windows controller-support paths must exactly match this CI job");
  }
  const incomingRoot = path.join(canonicalTemp, "incoming"), outputFile = environment["GITHUB_OUTPUT"] || "",
    summaryFile = environment["GITHUB_STEP_SUMMARY"] || "";
  return { kind, suffix, jobs: ciBuildJobs(environment), runnerTemp: canonicalTemp, workName, workRoot, outputName, outputRoot, archive, incomingRoot,
    ioSource: path.join(workRoot, "io-source"), opensslSource: path.join(workRoot, "openssl-source"),
    ioSdk: path.join(workRoot, "io-sdk"), opensslSdk: path.join(workRoot, "openssl-sdk"), opensslToolsFile: path.join(workRoot, "openssl-tools.json"),
    hermesSourceTar: path.join(incomingRoot, "native-hermes-state-" + suffix + "-sources.tar"),
    hermesExtractRoot: path.join(workRoot, "source-input"), hermesSourceName: "mom-native-hermes-prerequisites-" + suffix,
    hermesSource: path.join(workRoot, "source-input", "mom-native-hermes-prerequisites-" + suffix, "roots/hermes"),
    hermesSdk: path.join(workRoot, "hermes-sdk"), deadlineEpoch: environment["MOM_NATIVE_WINDOWS_CONTROLLER_DEADLINE_EPOCH"] || "",
    outputFile, summaryFile };
}

/** @param {string} epoch @param {"fetch" | "extract" | "build" | "package"} phase @param {number} [nowMs] */
function windowsControllerDeadlineBudget(epoch, phase, nowMs = Date.now()) {
  if (!/^\d{10}$/.test(epoch) || !Number.isSafeInteger(nowMs) || nowMs < 0 ||
      ![ "fetch", "extract", "build", "package" ].includes(phase)) {
    throw new Error("Windows controller-support stage needs a valid bounded job-start deadline");
  }
  const remainingMs = Number(epoch) * 1000 - nowMs;
  if (!Number.isSafeInteger(remainingMs) || remainingMs <= 0 || remainingMs > 60 * 60 * 1000) {
    throw new Error("Windows controller-support job deadline is expired or exceeds the 60-minute job bound");
  }
  const reserveMs = phase === "package" ? 30 * 1000 : 2 * 60 * 1000,
    maximumMs = { fetch: 10, extract: 5, build: 45, package: 5 }[phase] * 60 * 1000;
  if (remainingMs <= reserveMs + 30 * 1000) { throw new Error("Insufficient aggregate job time remains for Windows controller-support " + phase); }
  return { timeoutMs: Math.min(maximumMs, remainingMs - reserveMs), remainingMs };
}

/** @typedef {{ar:string,cc:string,link:string,make:string,perl:string,rc:string,tar:string}} WindowsControllerOpenSslTools */
/** @typedef {{cc:string,cmake:string,ninja:string,openssl:WindowsControllerOpenSslTools}} WindowsControllerIoTools */
/** @typedef {{cc:string,cmake:string,cxx:string,git:string,ninja:string}} WindowsControllerHermesTools */

/** Parse a role-specific explicit tool table before any source acquisition or producer runs.
 * @param {NodeJS.ProcessEnv} environment @param {"io" | "hermes"} kind */
function windowsControllerTools(environment, kind) {
  const text = environment["MOM_NATIVE_WINDOWS_CONTROLLER_TOOLS"] || "";
  if (!text || text.length > 16384) { throw new Error("Windows controller-support tools must be an explicit bounded JSON table"); }
  let parsed;
  try { parsed = JSON.parse(text); } catch { throw new Error("Windows controller-support tool table is invalid JSON"); }
  const keys = kind === "io" ? [ ...toolKeys.io, "openssl" ] : toolKeys.hermes;
  if (!hasExactBuildFields(parsed, keys)) {
    throw new Error("Windows controller-support tool table has an unexpected role or key set");
  }
  if (kind === "io" && (!parsed.openssl || typeof parsed.openssl !== "object" || Array.isArray(parsed.openssl) ||
      !hasExactBuildFields(parsed.openssl, toolKeys.openssl))) {
    throw new Error("Windows controller I/O/OpenSSL tools must include the exact OpenSSL Windows tool set");
  }
  const files = kind === "io" ? [ parsed.cc, parsed.cmake, parsed.ninja, ...Object.values(parsed.openssl) ] : Object.values(parsed);
  for (const file of files) {
    if (typeof file !== "string" || file.length > 4096 || !path.isAbsolute(file) || /[\r\n\0]/.test(file)) {
      throw new Error("Windows controller-support tool path must be an explicit absolute path");
    }
    windowsControllerRegularFile(file, "Windows controller-support tool",
      "Windows controller-support tool is missing, redirected or non-regular: " + file);
  }
  return /** @type {WindowsControllerIoTools | WindowsControllerHermesTools} */ (parsed);
}

/** Exact public producer argv; paths stay under the fresh same-run output root.
 * @param {ReturnType<typeof windowsControllerStatePaths>} state @param {WindowsControllerIoTools} tools */
function windowsControllerIoBuildCommands(state, tools) {
  if (state.kind !== "io" || !tools?.openssl) { throw new Error("Windows I/O/OpenSSL command needs its exact role and tools"); }
  const archive = path.join(state.opensslSource, "openssl-" + opensslPin.version + ".tar.gz");
  return [{ script: "scripts/build-native-io.js", args: [ path.join(state.ioSource, "libuv-v1.51.0.tar.gz"),
    path.join(state.ioSource, "zlib-1.3.1.tar.gz"), state.ioSdk, tools.cmake, tools.cc, tools.ninja, state.jobs ]},
  { script: "scripts/build-native-openssl.js", args: [ archive, state.opensslSdk, state.opensslToolsFile ]}];
}

/** The producer command plus the plan the producer derives from those same arguments; the receipt
 * check compares against `plan`, so the job count and paths cannot diverge from the build.
 * @param {ReturnType<typeof windowsControllerStatePaths>} state @param {WindowsControllerHermesTools} tools */
function windowsControllerHermesBuildCommand(state, tools) {
  if (state.kind !== "hermes" || !state.hermesSource || !tools) { throw new Error("Windows Hermes command needs its exact role and tools"); }
  return { script: "scripts/build-native-hermes.js", args: [ state.hermesSource, state.hermesSdk,
    tools.git, tools.cmake, tools.cc, tools.cxx, tools.ninja, state.jobs ],
  plan: hermesSdkPlan(state.hermesSource, state.hermesSdk, tools, Number(state.jobs), "win32") };
}

/** Pack only a selected build-only closure and its unchanged producer receipts.
 * @param {Pick<ReturnType<typeof windowsControllerStatePaths>,"archive"|"runnerTemp"|"outputName"|"outputRoot">} state
 * @param {string} tarTool @param {Record<string,unknown>} handoff */
function packWindowsControllerHandoff(state, tarTool, handoff, timeoutMs = 5 * 60 * 1000) {
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1000 || timeoutMs > 5 * 60 * 1000) { throw new Error("Windows controller handoff timeout is invalid"); }
  if (fs.existsSync(state.archive)) { throw new Error("Windows controller handoff tar already exists"); }
  const before = windowsControllerPackageInventory(state.outputRoot, state.outputName), record = { ...handoff, files: before.files };
  fs.writeFileSync(path.join(state.outputRoot, "handoff.json"), JSON.stringify(record, null, 2) + "\n", { flag: "wx", mode: 0o600 });
  const complete = windowsControllerPackageInventory(state.outputRoot, state.outputName), toolHash = fileHash(tarTool), create = spawnSync(tarTool,
    [ "-cf", state.archive, "-C", state.runnerTemp, state.outputName ], { encoding: "utf8", windowsHide: true,
      timeout: timeoutMs, maxBuffer: 4 << 20 });
  if (create.error || create.signal || create.status !== 0) { throw new Error("Windows controller handoff tar creation failed", { cause: create.error }); }
  const listing = spawnSync(tarTool, [ "-tf", state.archive ], { encoding: "utf8", windowsHide: true, timeout: Math.min(timeoutMs, 2 * 60 * 1000), maxBuffer: 16 << 20 }),
    archiveStat = fs.lstatSync(state.archive, { throwIfNoEntry: false });
  if (listing.error || listing.signal || listing.status !== 0 || typeof listing.stdout !== "string" || fileHash(tarTool) !== toolHash ||
      !archiveStat?.isFile() || archiveStat.isSymbolicLink() || archiveStat.size > (576 << 20)) {
    throw new Error("Windows controller handoff tar listing or tool verification failed", { cause: listing.error });
  }
  const actual = listing.stdout.split(/\r?\n/).filter(Boolean).map(name => name.replaceAll("\\", "/").replace(/\/$/, "")).sort();
  if (!isDeepStrictEqual(actual, complete.members) || complete.bytes > (512 << 20)) {
    throw new Error("Windows controller handoff tar has unexpected selected members or size");
  }
  for (const file of complete.files) {
    if (fileHash(path.join(state.outputRoot, ...file.path.split("/"))) !== file.sha256) { throw new Error("Windows controller handoff changed while packing"); }
  }
  return { bundleSha256: fileHash(state.archive), bundleBytes: fs.statSync(state.archive).size,
    handoffSha256: fileHash(path.join(state.outputRoot, "handoff.json")), files: before.files.length, selectedBytes: before.bytes };
}

/** @param {string} file @param {string[]} args @param {NodeJS.ProcessEnv} environment @param {number} timeoutMs */
function runWindowsControllerProducer(file, args, environment, timeoutMs) {
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1000 || timeoutMs > 55 * 60 * 1000) { throw new Error("Windows controller producer timeout is invalid"); }
  const result = spawnSync(process.execPath, [ path.join(repo, file), ...args ], { cwd: repo, env: environment, stdio: "inherit",
    windowsHide: true, timeout: timeoutMs });
  if (result.error || result.signal || result.status !== 0) { throw new Error("Windows controller public producer failed: " + file, { cause: result.error }); }
}

/** @param {ReturnType<typeof windowsControllerStatePaths>} state */
function windowsControllerPreflight(state) {
  const outputStat = fs.lstatSync(state.outputFile, { throwIfNoEntry: false }), summaryStat = fs.lstatSync(state.summaryFile, { throwIfNoEntry: false });
  if (!outputStat?.isFile() || outputStat.isSymbolicLink() || !summaryStat?.isFile() || summaryStat.isSymbolicLink() ||
      [ state.workRoot, state.outputRoot, state.archive ].some(file => fs.existsSync(file))) {
    throw new Error("Windows controller-support stage needs new run-scoped outputs and regular workflow files");
  }
  windowsControllerDeadlineBudget(state.deadlineEpoch, "fetch");
  fs.mkdirSync(state.workRoot, { mode: 0o700 });
}

/** Fetch and build original native Windows libuv/zlib and OpenSSL inputs; hand off only selected files. */
async function buildWindowsControllerIoCi() {
  const state = windowsControllerStatePaths(process.env, process.platform, "io"),
    tools = /** @type {WindowsControllerIoTools} */ (windowsControllerTools(process.env, "io")),
    environment = /** @type {NodeJS.ProcessEnv} */ ({ ...process.env, MOM_AOT_BUILD_ONLY: "1", OMP_NUM_THREADS: state.jobs });
  windowsControllerPreflight(state);
  const toolHashes = Object.fromEntries([ tools.cc, tools.cmake, tools.ninja, ...Object.values(tools.openssl) ].map(file => [ file, fileHash(file) ])),
    ioBudget = windowsControllerDeadlineBudget(state.deadlineEpoch, "fetch");
  const ioFetch = await fetchIoArchives(state.ioSource, environment, true, { timeoutMs: Math.min(ioBudget.timeoutMs, 10 * 60 * 1000) }),
    ioFetched = verifyIoArchives(state.ioSource), ioFetchFile = path.join(state.ioSource, "fetch.json"), ioFetchSha = fileHash(ioFetchFile),
    opensslBudget = windowsControllerDeadlineBudget(state.deadlineEpoch, "fetch"),
    opensslFetch = await fetchWindowsOpenSslArchives(state.opensslSource, environment, true,
      { timeoutMs: Math.min(opensslBudget.timeoutMs, 10 * 60 * 1000) }),
    opensslFetchFile = path.join(state.opensslSource, "fetch.json"), opensslArchive = path.join(state.opensslSource, "openssl-" + opensslPin.version + ".tar.gz"),
    opensslFetchSha = fileHash(opensslFetchFile);
  if (ioFetch.status !== "PASS" || ioFetch.target !== "io" || ioFetched.status !== "PASS" || ioFetched.target !== "io" ||
      ioFetched.publicationQualified !== false ||
      fileHash(opensslArchive) !== opensslPin.sha256 || opensslFetch.status !== "PASS" || opensslFetch.target !== "windows-openssl" ||
      opensslFetch.archives?.["openssl"]?.sha256 !== opensslPin.sha256 || opensslFetch.archives?.["openssl"]?.path !== opensslArchive) {
    throw new Error("Windows controller source acquisition did not retain its exact pinned inputs");
  }
  const opensslConfig = { version: 1, jobs: Number(state.jobs), tools: tools.openssl };
  fs.writeFileSync(state.opensslToolsFile, JSON.stringify(opensslConfig, null, 2) + "\n", { flag: "wx", mode: 0o600 });
  const expectedIoInputs = {
      [path.join(state.ioSource, "libuv-v1.51.0.tar.gz")]: ioPins.libuv.sha256,
      [path.join(state.ioSource, "zlib-1.3.1.tar.gz")]: ioPins.zlib.sha256 },
    sourceHashes = { ...expectedIoInputs, [opensslArchive]: opensslPin.sha256,
      [ioFetchFile]: ioFetchSha, [opensslFetchFile]: opensslFetchSha, [state.opensslToolsFile]: fileHash(state.opensslToolsFile) },
    ioRecipe = sourceInputs(repo, [], ioRecipeFiles), opensslRecipe = opensslBuildRecipe();
  const commands = windowsControllerIoBuildCommands(state, tools), ioCommand = commands[0], opensslCommand = commands[1];
  if (!ioCommand || !opensslCommand) { throw new Error("Windows controller I/O/OpenSSL producer command set is incomplete"); }
  const ioBuildBudget = windowsControllerDeadlineBudget(state.deadlineEpoch, "build");
  runWindowsControllerProducer(ioCommand.script, ioCommand.args, environment, Math.min(ioBuildBudget.timeoutMs, 35 * 60 * 1000));
  const ioAdmitted = nativeIoInputs(state.ioSdk, "win32"), { receiptSha256: ioReceiptSha } = ioAdmitted,
    opensslBuildBudget = windowsControllerDeadlineBudget(state.deadlineEpoch, "build");
  runWindowsControllerProducer(opensslCommand.script, opensslCommand.args, environment, Math.min(opensslBuildBudget.timeoutMs, 45 * 60 * 1000));
  const opensslAdmitted = nativeOpenSslInputs(state.opensslSdk, "win32"), { receiptSha256: opensslReceiptSha } = opensslAdmitted;
  const { value: ioReceipt } = readBuildJsonSnapshot(ioAdmitted.receipt, undefined,
      { sha256: ioReceiptSha, message: "Windows controller I/O receipt changed after admission" }),
    { value: opensslReceipt } = readBuildJsonSnapshot(opensslAdmitted.receipt, undefined,
      { sha256: opensslReceiptSha, message: "Windows controller OpenSSL receipt changed after admission" });
  const inputsChanged = () => [ sourceHashes, toolHashes ].some(pins =>
    Object.entries(pins).some(([ file, sha ]) => fileHash(file) !== sha));
  const { ioTools, sslTools } = ioFingerprints(tools, tools.openssl);
  if (!isDeepStrictEqual(ioReceipt.recipe, ioRecipe) || !isDeepStrictEqual(ioReceipt.inputs, expectedIoInputs) ||
      !isDeepStrictEqual(ioReceipt.fingerprints, ioTools) ||
      ioReceipt.target !== "win32" || ioReceipt.buildOnly !== true ||
      !isDeepStrictEqual(opensslReceipt.recipe, opensslRecipe) || opensslReceipt.target !== "VC-WIN64A" ||
      opensslReceipt.platform !== "win32" || opensslReceipt.config?.sha256 !== fileHash(state.opensslToolsFile) ||
      opensslReceipt.archive?.path !== opensslArchive || opensslReceipt.archive?.sha256 !== opensslPin.sha256 ||
      !isDeepStrictEqual(opensslReceipt.tools, sslTools) || inputsChanged()) {
    throw new Error("Windows controller I/O/OpenSSL source, recipe, tool or producer receipt changed");
  }
  const ledger = { files: [], bytes: 0 };
  fs.mkdirSync(state.outputRoot, { mode: 0o700 });
  copyIo(state.outputRoot, { ...ioAdmitted, root: state.ioSdk }, { ...opensslAdmitted, root: state.opensslSdk },
    ioFetchFile, opensslFetchFile, ledger);
  copyWindowsControllerPath(state.opensslToolsFile, path.join(state.outputRoot, "openssl-sdk/producer-tools.json"),
    "openssl-sdk/producer-tools.json", ledger);
  if (fileHash(path.join(state.outputRoot, "io-sdk/result.json")) !== ioReceiptSha ||
      fileHash(path.join(state.outputRoot, "openssl-sdk/result.json")) !== opensslReceiptSha ||
      fileHash(path.join(state.outputRoot, "openssl-sdk/producer-tools.json")) !== opensslReceipt.config.sha256) {
    throw new Error("Windows controller-support producer receipt or tool descriptor changed during handoff");
  }
  if (inputsChanged()) {
    throw new Error("Windows controller-support inputs changed while packaging the handoff");
  }
  const packageBudget = windowsControllerDeadlineBudget(state.deadlineEpoch, "package"),
    handoff = supportHandoff("io", ioReceiptSha, opensslReceiptSha, ioFetchSha, opensslFetchSha),
    packaged = packWindowsControllerHandoff(state, tools.openssl.tar, handoff, packageBudget.timeoutMs);
  publishHashes(environment, { bundle_sha256: packaged.bundleSha256, bundle_bytes: String(packaged.bundleBytes),
    io_receipt_sha256: ioReceiptSha, openssl_receipt_sha256: opensslReceiptSha, handoff_sha256: packaged.handoffSha256,
    io_bundle_sha256: packaged.bundleSha256, io_handoff_sha256: packaged.handoffSha256 });
  fs.appendFileSync(state.summaryFile, `### Native Windows controller I/O/OpenSSL support inputs\n- Built the pinned same-run Windows static producers and retained ${packaged.files} selected files (${packaged.selectedBytes} bytes).\n- This selected handoff is build-only; no complete-SDK, application, runtime or publication qualification is claimed.\n`, "utf8");
  return packaged;
}

/** Verify and build same-run Hermes source on Windows, retaining only headers/config/static libraries. */
function buildWindowsControllerHermesCi() {
  const state = windowsControllerStatePaths(process.env, process.platform, "hermes"),
    tools = /** @type {WindowsControllerHermesTools} */ (windowsControllerTools(process.env, "hermes")),
    environment = /** @type {NodeJS.ProcessEnv} */ ({ ...process.env, MOM_AOT_BUILD_ONLY: "1", OMP_NUM_THREADS: state.jobs });
  windowsControllerPreflight(state);
  const tarTool = path.join(environment["SystemRoot"] || environment["WINDIR"] || "", "System32", "tar.exe");
  windowsControllerRegularFile(tarTool, "Windows inbox tar tool");
  const tarSha = fileHash(tarTool), source = extractWindowsHermesSource(state, tarTool,
      windowsControllerDeadlineBudget(state.deadlineEpoch, "extract").timeoutMs), command = windowsControllerHermesBuildCommand(state, tools),
    plan = command.plan;
  if (fs.existsSync(state.hermesSdk)) { throw new Error("Windows Hermes SDK output must be new"); }
  const { producerRecipe, fingerprints } = hermesEvidence(plan, tools),
    buildBudget = windowsControllerDeadlineBudget(state.deadlineEpoch, "build");
  runWindowsControllerProducer(command.script, command.args, environment, Math.min(buildBudget.timeoutMs, 45 * 60 * 1000));
  const resultFile = path.join(state.hermesSdk, "result.json"), beforeFile = path.join(state.hermesSdk, "before.json"),
    result = windowsControllerReadJson(resultFile, 16 << 20, "Windows Hermes producer receipt"), before = windowsControllerReadJson(beforeFile, 16 << 20, "Windows Hermes producer plan");
  if (!matchesHermes(plan, result, before, producerRecipe, fingerprints)) {
    throw new Error("Windows Hermes producer receipt differs from the exact pinned source/tool/build-only plan");
  }
  verifyHermesArtifacts(plan.artifacts, result.artifacts, "Windows Hermes producer artifact changed: ");
  if (fileHash(tarTool) !== tarSha || fileHash(source.fetchFile) !== source.fetchSha256 || fileHash(source.rootsFile) !== source.rootsSha256 ||
      fileHash(state.hermesSourceTar) !== source.tarSha256) { throw new Error("Same-run Hermes source input or Windows tar tool changed during production"); }
  const ledger = { files: [], bytes: 0 };
  fs.mkdirSync(state.outputRoot, { mode: 0o700 });
  const intelRuntime = copyWindowsControllerIntelRuntime(tools.cc, state.outputRoot, ledger);
  if (intelRuntime.record.compiler.sha256 !== fingerprints[tools.cc]) {
    throw new Error("Intel runtime export compiler differs from the same-run Hermes tool fingerprint");
  }
  const beforeHash = fileHash(beforeFile), receiptSha = fileHash(resultFile);
  copyHermes(state.outputRoot, state.hermesSdk, source.fetchFile, source.rootsFile, ledger);
  verifyWindowsHermesSourceHandoff(ledger.files, result.sources);
  const packageBudget = windowsControllerDeadlineBudget(state.deadlineEpoch, "package"),
    handoff = supportHandoff("hermes", receiptSha, beforeHash, source.fetchSha256, source.rootsSha256,
      intelRuntime.record), packaged = packWindowsControllerHandoff(state, tarTool, handoff, packageBudget.timeoutMs);
  if (fileHash(tarTool) !== tarSha || fileHash(source.fetchFile) !== source.fetchSha256 || fileHash(source.rootsFile) !== source.rootsSha256 ||
      fileHash(state.hermesSourceTar) !== source.tarSha256 || Object.entries(fingerprints).some(([ file, sha ]) => fileHash(file) !== sha) ||
      intelRuntime.sourceFiles.some(row => fileHash(row.path) !== row.sha256) ||
      [ ...intelRuntime.record.libraries, ...intelRuntime.record.licenses ].some(row => {
        const file = path.join(state.outputRoot, ...row.path.split("/")), stat = fs.lstatSync(file, { throwIfNoEntry: false });
        return !stat?.isFile() || stat.isSymbolicLink() || stat.size !== row.bytes || fileHash(file) !== row.sha256;
      })) { throw new Error("Windows Hermes source, tool or patch changed while packaging the handoff"); }
  publishHashes(environment, { bundle_sha256: packaged.bundleSha256, bundle_bytes: String(packaged.bundleBytes),
    hermes_receipt_sha256: receiptSha, source_receipt_sha256: source.fetchSha256, handoff_sha256: packaged.handoffSha256,
    hermes_bundle_sha256: packaged.bundleSha256, hermes_handoff_sha256: packaged.handoffSha256 });
  fs.appendFileSync(state.summaryFile, `### Native Windows controller Hermes support inputs\n- Built the pinned same-run Windows Hermes producer and retained ${packaged.files} selected files (${packaged.selectedBytes} bytes).\n- The Linux Hermes AOT tool remains a separate input; this handoff does not include or qualify a Windows executable for Linux.\n`, "utf8");
  return packaged;
}

module.exports = { buildWindowsControllerHermesCi, buildWindowsControllerIoCi, canonicalHermesOriginalRoot,
  copyWindowsControllerIntelRuntime, copyWindowsControllerPath, extractWindowsHermesSource, packWindowsControllerHandoff,
  readWindowsHermesSource, verifyWindowsHermesSourceHandoff, windowsControllerDeadlineBudget, windowsControllerHermesBuildCommand,
  windowsControllerIntelRuntimeEntries, windowsControllerIoBuildCommands, windowsControllerPackageInventory,
  windowsControllerReadJson, windowsControllerRegularFile, windowsControllerStatePaths, windowsControllerTools,
  windowsHermesSourceName };
