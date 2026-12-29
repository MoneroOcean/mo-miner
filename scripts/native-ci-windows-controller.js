"use strict";

// Shared Windows CI deadline budgets, Core/Controller/GPU stage runners & handoffs, and application config composition.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"),
  { isDeepStrictEqual } = require("node:util");
const { appendWorkflowOutputs, ciBuildJobs, ciSuffix, dpcppCudaManifest, runNode, listState, memberTree, packState,
    temp } = require("./native-ci-job"),
  { isObject } = require("../helper/validate"),
  { isStaticArchive } = require("./native-audit"),
  { sdkComponents } = require("./prepare-native-sdk-sources"),
  { fetchIoArchives, fetchWindowsOpenSslArchives, verifyIoArchives } = require("./fetch-native-sdk-sources"),
  { ioPins, ioRecipeFiles, nativeIoInputs, validateIoArchive } = require("./build-native-io"),
  { nativeOpenSslInputs, opensslPin, opensslBuildRecipe } = require("./build-native-openssl"),
  { hermesSdkPlan } = require("./build-native-hermes"),
  { boundedBytes, matchesGpuReceipt, windowsGpuPayload, matchesGpuIsolation, maxBytes, maxHandoffBytes } =
    require("./native-windows-application"),
  { auditWindowsNativeCoreOutput, ioFingerprints, hermesEvidence, matchesHermes, verifyHermesArtifacts,
    canonicalHermesOriginalRoot, copyWindowsControllerIntelRuntime, copyWindowsControllerPath,
    extractWindowsHermesSource, readWindowsHermesSource, verifyWindowsHermesSourceHandoff,
    windowsControllerReadJson, windowsControllerIntelRuntimeEntries, windowsControllerPackageInventory,
    windowsControllerRegularFile, windowsHermesSourceName, copyIo, copyHermes, supportHandoff, toolKeys } =
    require("./build-local-native-windows-support-command"),
  { gpuProfilesSorted: windowsGpuHandoffProfiles, buildScopes, hasBuildScope, isPlainFile, isPlainDirectory, existingEntry, checkCommand, checkBuild,
    hasExactBuildFields, absolutePath, containsBuildPath, boundedInteger, copyVerifiedFile, fileHash,
    hashesMatch, buildFileInputs, nativeSourceInputs, sourceInputs, verifySourceInputs, readBuildJson,
    readBuildJsonSnapshot, readCanonicalBuildJson, runChecked, writeJsonExclusive, isRecord, isSha256,
    sha256Text } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const repo = path.resolve(__dirname, "..");
const minute = 60000, jobLimit = { ms: 60 * minute, name: "60-minute job" },
  runLimit = { ms: 8 * 60 * minute, name: "8-hour run" };

/** Validate an absolute workflow deadline before applying phase-specific reserves.
 * @param {string} epoch @param {number} now @param {string} invalid @param {string} expired
 * @param {typeof jobLimit} [limit] */
function timeLeft(epoch, now, invalid, expired, limit = jobLimit) {
  if (!/^\d{10}$/.test(epoch) || !Number.isSafeInteger(now) || now < 0) { throw new Error(invalid); }
  const remainingMs = Number(epoch) * 1000 - now;
  if (!Number.isSafeInteger(remainingMs) || remainingMs <= 0 || remainingMs > limit.ms) {
    throw new Error(expired + " deadline is expired or exceeds the " + limit.name + " bound");
  }
  return remainingMs;
}

/** @typedef {{cap:number,reserve:number,min:number,reason:string}} Phase */
/** All limits are minutes except the incoming epoch (seconds) and the returned budgets (milliseconds).
 * @param {string} label @param {Record<string,Phase>} stages
 * @param {string} [invalid] @param {string} [expired] */
function jobBudget(label, stages, invalid = label + " stage needs a valid", expired = label + " job") {
  const message = invalid + " bounded job-start deadline";
  /** @param {string} epoch @param {string} phase @param {number} [now] */
  return (epoch, phase, now = Date.now()) => {
    const step = stages[phase];
    if (!step || !Object.hasOwn(stages, phase)) { throw new Error(message); }
    const remainingMs = timeLeft(epoch, now, message, expired);
    if (remainingMs < step.min * minute) { throw new Error(step.reason); }
    return { timeoutMs: Math.min(step.cap * minute, remainingMs - step.reserve * minute), remainingMs };
  };
}

const aggregate = "Insufficient aggregate job time remains ", insufficient = "Insufficient job time remains for ",
  preparation = aggregate + "for Windows Core archive preparation", core = jobBudget("Windows Core", {
    fetch: { cap: 20, reserve: 16, min: 17, reason: aggregate + "before fetching Windows Core inputs" },
    listing: { cap: 2, reserve: 14, min: 15, reason: preparation },
    extract: { cap: 2, reserve: 12, min: 13, reason: preparation },
    build: { cap: 40, reserve: 7, min: 13, reason: aggregate + "before the Windows Core producer build" },
    package: { cap: 7, reserve: 0, min: 7, reason: aggregate + "for the Windows Core handoff" },
  }), windowsGpuDeadlineBudget = jobBudget("Windows GPU profile", {
    build: { cap: 45, reserve: 7, min: 13, reason: aggregate + "before the Windows GPU producer" },
    package: { cap: 7, reserve: 0, min: 1, reason: aggregate + "for the Windows GPU handoff" },
  }, undefined, "Windows GPU profile"), windowsHostSdkDeadlineBudget = jobBudget("Windows host-SDK", {
    fetch: { cap: 20, reserve: 16, min: 17, reason: insufficient + "Windows host-SDK acquisition" },
    compose: { cap: 45, reserve: 4, min: 16, reason: insufficient + "offline Windows host-SDK composition" },
    package: { cap: 4, reserve: 0, min: 1, reason: insufficient + "the Windows host-SDK receipt handoff" },
  }, "Windows host-SDK CI needs a");

/** Core splits its final seven minutes between tar creation and listing.
 * @param {string} epoch @param {string} phase @param {number} [now] */
function windowsNativeCoreDeadlineBudget(epoch, phase, now) {
  const budget = core(epoch, phase, now), pack = phase === "package";
  return { ...budget, createTimeoutMs: pack ? 5 * minute : 0, listingTimeoutMs: pack ? 2 * minute : 0 };
}

const controllerCaps = { fetch: 10, extract: 5, build: 45, package: 5 };

/** Leave strictly more than 30 seconds for the child after reserving the next stage.
 * @param {string} epoch @param {keyof typeof controllerCaps} phase @param {number} [now] */
function windowsControllerDeadlineBudget(epoch, phase, now = Date.now()) {
  const invalid = "Windows controller-support stage needs a valid bounded job-start deadline";
  if (typeof phase !== "string" || !Object.hasOwn(controllerCaps, phase)) { throw new Error(invalid); }
  const remainingMs = timeLeft(epoch, now, invalid, "Windows controller-support job"),
    reserve = phase === "package" ? 30000 : 2 * minute;
  if (remainingMs <= reserve + 30000) { throw new Error(aggregate + "for Windows controller-support " + phase); }
  return { timeoutMs: Math.min(controllerCaps[phase] * minute, remainingMs - reserve), remainingMs };
}

/** LLVM jobs share a deadline set before configure. @param {string} epoch @param {number} [now] */
function windowsNativeLlvmCiRunDeadlineBudget(epoch, now = Date.now()) {
  return { remainingMs: timeLeft(epoch, now, "Windows LLVM CI needs a valid run-start deadline",
    "Windows LLVM CI run", runLimit) };
}

/** Require five minutes for the phase plus a minute for reporting. Reporting alone needs ten seconds.
 * @param {string} epoch @param {"configure"|"build"|"audit"|"outputs"} phase
 * @param {number} [nowMs] @param {string} [runEpoch] */
function windowsNativeLlvmCiDeadlineBudget(epoch, phase, nowMs = Date.now(), runEpoch = "") {
  const invalid = "Windows LLVM CI needs a valid shared job-start deadline";
  if (![ "configure", "build", "audit", "outputs" ].includes(phase)) { throw new Error(invalid); }
  const remainingMs = timeLeft(epoch, nowMs, invalid, "Windows LLVM CI");
  if (runEpoch) {
    const run = windowsNativeLlvmCiRunDeadlineBudget(runEpoch, nowMs);
    checkBuild(Number(epoch) <= Number(runEpoch), "Windows LLVM job deadline exceeds the original run deadline");
    if (remainingMs > run.remainingMs) { throw new Error("Windows LLVM job deadline exceeds the remaining run limit"); }
  }
  const outputs = phase === "outputs";
  if (remainingMs < (outputs ? 10000 : 6 * minute)) {
    throw new Error("Insufficient shared job time remains " + (outputs ? "to report Windows LLVM phase outputs" :
      "for the Windows LLVM phase and final status reporting"));
  }
  return { timeoutMs: outputs ? 0 : Math.min(45 * minute, remainingMs - minute), remainingMs };
}

/** Only hashes and counts cross the producer's workflow output channel.
 * @param {NodeJS.ProcessEnv} env @param {Record<string,string|number>} values */
function publishHashes(env, values) {
  const entries = Object.entries(values).map(([ key, value ]) => [ key, String(value) ]);
  checkBuild(!Object.values(values).some(value => !isSha256(value) && !/^\d+$/.test(String(value))),
    "Invalid Windows producer digest or count");
  appendWorkflowOutputs(env, Object.fromEntries(entries));
}

/** Only the environment keys declared by the job can supply external transfer pins. @template {string} K
 * @param {NodeJS.ProcessEnv} env @param {Record<K,string>} names @param {string} [prefix] @param {string} [error] */
function externalPins(env, names, prefix = "", error = "") {
  const pins = /** @type {Record<K,string>} */ ({});
  for (const key of /** @type {K[]} */ (Object.keys(names))) {
    const name = names[key], value = env[prefix ? prefix + name + "_SHA256" : name];
    if (!isSha256(value)) { throw new Error(error || "Missing or malformed " + key + " pin"); }
    pins[key] = value;
  }
  return pins;
}

/** Bind SDK metadata to the just-finished producer, not a new self-attested hash.
 * @param {string} root
 * @param {{sdk_receipt_sha256:string,descriptor_sha256:string,files_provenance_sha256:string}} producer */
function windowsGpuHostSdkPins(root, producer) {
  const resultFile = path.join(root, "result.json"), { value: result } = readBuildJsonSnapshot(resultFile, undefined,
    { sha256: producer.sdk_receipt_sha256, message: "Windows GPU SDK receipt changed after its producer" });
  checkBuild(result.descriptor?.sha256 === producer.descriptor_sha256 && isSha256(result.overlay?.sha256) &&
    result.provenance?.sha256 === producer.files_provenance_sha256,
  "Windows GPU SDK metadata differs from its producer pins");
  return { resultSha256: producer.sdk_receipt_sha256, descriptorSha256: producer.descriptor_sha256,
    filesSha256: producer.files_provenance_sha256, overlaySha256: result.overlay.sha256 };
}

/** Project only Windows source roots from the admitted compiler cohort, before either producer starts.
 * @param {{rootsFile:string,source:string,prepared:string}} source @param {string} file */
function windowsSourceRoots(source, file) {
  const roots = readBuildJson(source.rootsFile), names = Object.keys(sdkComponents("windows")),
    output = path.join(source.prepared, "windows");
  checkBuild(hasExactBuildFields(roots, Object.keys(sdkComponents("compiler"))) && !fs.existsSync(output) &&
    !names.some(name => roots[name] !== path.join(source.source, "roots", name)),
  "Pinned Windows source roots are incomplete or the preparation output is not fresh");
  writeJsonExclusive(file, Object.fromEntries(names.map(name => [ name, roots[name] ])), 0o444);
  return output;
}

/** Both LLVM and host jobs must emit byte-identical, exclusive descriptor inputs.
 * @param {string} runnerTemp @param {string} suffix
 * @param {ReturnType<typeof import("./native-windows-application").llvmDescriptorInput>} input */
function stageDescriptorInput(runnerTemp, suffix, input) {
  const file = path.join(runnerTemp, "windows-llvm21-descriptor-input-" + suffix + ".json"),
    bytes = Buffer.from(JSON.stringify(input) + "\n");
  checkBuild(!fs.existsSync(file) && bytes.length <= (8 << 20),
    "Windows LLVM descriptor recomposition input is not fresh and bounded");
  fs.writeFileSync(file, bytes, { flag: "wx", mode: 0o600 });
  return { input, file, bytes };
}

/** Pack a Windows runner directory with `tarTool`, verify tool stability, archive size, and exact member listing.
 * @param {string} tarTool @param {string} archive @param {string} baseDir @param {string} rootName
 * @param {readonly string[]} expectedMembers
 * @param {{createTimeoutMs: number, listingTimeoutMs?: number, maxListingBuffer?: number,
 *   maxArchiveBytes?: number, label: string, mismatchMessage?: string}} options */
function packVerifiedWindowsTar(tarTool, archive, baseDir, rootName, expectedMembers, {
  createTimeoutMs, listingTimeoutMs = Math.min(createTimeoutMs, 2 * minute), maxListingBuffer = 16 << 20,
  maxArchiveBytes, label, mismatchMessage = label + " tar has unexpected selected members or size",
}) {
  const tarSha256 = fileHash(tarTool);
  runChecked(tarTool, [ "-cf", archive, "-C", baseDir, rootName ],
    { windowsHide: true, timeout: createTimeoutMs, maxBuffer: 4 << 20 }, label + " tar creation failed");
  const listing = runChecked(tarTool, [ "-tf", archive ],
      { windowsHide: true, timeout: listingTimeoutMs, maxBuffer: maxListingBuffer },
      label + " tar listing or tool verification failed"),
    archiveStat = existingEntry(archive);
  checkBuild(typeof listing.stdout === "string" && fileHash(tarTool) === tarSha256 &&
    archiveStat && isPlainFile(archiveStat) && (maxArchiveBytes === undefined || archiveStat.size <= maxArchiveBytes),
  label + " tar listing or tool verification failed");
  const members = listing.stdout.trim().split(/\r?\n/).filter(Boolean)
    .map(name => name.replaceAll("\\", "/").replace(/\/$/, "")).sort();
  checkBuild(isDeepStrictEqual(members, [ ...expectedMembers ].sort()), mismatchMessage);
  return { bundleSha256: fileHash(archive), bundleBytes: fs.statSync(archive).size, tarSha256, members };
}


/** @typedef {{suffix: string, runnerTemp: string, name: string, workRoot: string, source: string, unpacked: string,
 * output: string, descriptor: string, include: string, bundle: string, archive: string}} WindowsNativeCorePaths */
/** Keep Windows Core on its native runner: its MSBuild/COFF tools and Node-gyp inputs are not
 * interchangeable with the Linux SDK stage. Every path is derived from this CI job.
 * @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @returns {WindowsNativeCorePaths} */
function windowsNativeCoreStatePaths(environment = process.env, platform = process.platform) {
  const runnerTemp = environment["RUNNER_TEMP"] || "";
  if (platform !== "win32" || !path.isAbsolute(runnerTemp)) { throw new Error("Windows native Core CI needs a Windows runner and RUNNER_TEMP"); }
  const suffix = ciSuffix(environment), name = "native-windows-core-" + suffix,
    workRoot = path.join(path.resolve(runnerTemp), "mom-native-windows-core-" + suffix);
  return { suffix, runnerTemp: path.resolve(runnerTemp), name, workRoot, source: path.join(workRoot, "io-source"),
    unpacked: path.join(workRoot, "libuv-unpacked"), output: path.join(workRoot, "producer-output"), descriptor: path.join(workRoot, "windows-core.json"),
    include: path.join(workRoot, "libuv-unpacked", ioPins.libuv.directory, "include"), bundle: path.join(path.resolve(runnerTemp), name),
    archive: path.join(path.resolve(runnerTemp), name + ".tar") };
}

/** The workflow resolves VS, Python, Node-gyp and Intel tools before entering this function.
 * The public producer validates each selected file and verifies the Intel version/target.
 * @param {WindowsNativeCorePaths} state @param {NodeJS.ProcessEnv} [environment] */
function windowsNativeCoreDescriptor(state, environment = process.env) {
  const { validateWindowsCoreDescriptor, validatePortableEnvironment } = require("./build-native-windows-core");
  validatePortableEnvironment(environment);
  return validateWindowsCoreDescriptor({ version: 1, nodeGyp: environment["MOM_NATIVE_WINDOWS_CORE_NODE_GYP"],
    msbuild: environment["MOM_NATIVE_WINDOWS_CORE_MSBUILD"], dumpbin: environment["MOM_NATIVE_WINDOWS_CORE_DUMPBIN"],
    python: environment["MOM_NATIVE_WINDOWS_CORE_PYTHON"], compiler: environment["MOM_NATIVE_WINDOWS_CORE_COMPILER"], libuvInclude: state.include });
}

/** @typedef {{core_sha256: string, receipt_sha256: string, handoff_sha256: string, bundle_sha256: string, bundle_bytes: number, tar_tool_sha256: string}} WindowsNativeCoreReport */
/** Package only the Core archive, unchanged producer receipt, and a small transport index.
 * The Windows SDK/toolchain and downloaded source archive are intentionally not uploaded.
 * @param {WindowsNativeCorePaths} state @param {string} sourceReceiptSha256 @param {string} libuvArchiveSha256
 * @param {{createTimeoutMs?: number, listingTimeoutMs?: number}} [timeouts] @returns {WindowsNativeCoreReport} */
function packWindowsNativeCoreHandoff(state, sourceReceiptSha256, libuvArchiveSha256, timeouts = {}) {
  const createTimeoutMs = timeouts.createTimeoutMs ?? 5 * 60 * 1000, listingTimeoutMs = timeouts.listingTimeoutMs ?? 2 * 60 * 1000;
  checkBuild(Number.isSafeInteger(createTimeoutMs) && createTimeoutMs >= 1 && createTimeoutMs <= 5 * 60 * 1000 &&
    Number.isSafeInteger(listingTimeoutMs) && listingTimeoutMs >= 1 && listingTimeoutMs <= 2 * 60 * 1000,
  "Windows Core handoff tar timeouts are invalid");
  const audited = auditWindowsNativeCoreOutput(state);
  checkBuild(libuvArchiveSha256 === ioPins.libuv.sha256 && isSha256(sourceReceiptSha256 || ""),
    "Windows Core handoff source provenance differs from the pinned libuv input");
  checkBuild(!fs.existsSync(state.bundle) && !fs.existsSync(state.archive), "Windows Core handoff output already exists");
  fs.mkdirSync(state.bundle, { mode: 0o700 });
  const coreFile = path.join(state.bundle, "cpu-core.lib"), receiptFile = path.join(state.bundle, "inputs.json");
  copyVerifiedFile(audited.archive, coreFile, audited.archiveSha256, "Windows Core handoff");
  copyVerifiedFile(audited.receiptFile, receiptFile, audited.receiptSha256, "Windows Core handoff");
  const handoff = { format: "mom-native-windows-core-handoff-v1", target: "win32", architecture: "x64",
    archive: { file: "cpu-core.lib", bytes: audited.bytes, sha256: audited.archiveSha256 },
    producer: { script: "scripts/build-native-windows-core.js", receipt: "inputs.json", receiptSha256: audited.receiptSha256 },
    libuv: { version: "1.51.0", archiveSha256: libuvArchiveSha256, fetchReceiptSha256: sourceReceiptSha256 },
    ...buildScopes.buildOnly };
  writeJsonExclusive(path.join(state.bundle, "handoff.json"), handoff, 0o600);
  checkBuild(isDeepStrictEqual(fs.readdirSync(state.bundle).sort(), [ "cpu-core.lib", "handoff.json", "inputs.json" ]),
    "Windows Core handoff has unexpected members");
  const handoffFile = path.join(state.bundle, "handoff.json"), handoffSha256 = fileHash(handoffFile),
    admitted = windowsNativeCoreHandoffInputs(state.bundle, { handoffSha256 });
  checkBuild(admitted.archiveSha256 === audited.archiveSha256 && admitted.receiptSha256 === audited.receiptSha256,
    "Windows Core handoff reader rejected the original producer payload");
  const systemRoot = process.env["SystemRoot"] || process.env["WINDIR"] || "", tarTool = path.join(systemRoot, "System32", "tar.exe"),
    tarStat = fs.lstatSync(tarTool);
  checkBuild(path.isAbsolute(tarTool) && isPlainFile(tarStat) && !fs.existsSync(state.archive),
    "Windows Core handoff requires the Windows inbox tar tool and a new archive path");
  const expected = [ state.name, state.name + "/cpu-core.lib", state.name + "/handoff.json", state.name + "/inputs.json" ],
    packed = packVerifiedWindowsTar(tarTool, state.archive, state.runnerTemp, state.name, expected, {
      createTimeoutMs, listingTimeoutMs, maxListingBuffer: 4 << 20, label: "Windows Core handoff",
      mismatchMessage: "Windows Core handoff tar has unexpected members or changed source receipt",
    });
  checkBuild(fileHash(handoffFile) === admitted.handoffSha256,
    "Windows Core handoff tar has unexpected members or changed source receipt");
  const report = { core_sha256: audited.archiveSha256, receipt_sha256: audited.receiptSha256,
    handoff_sha256: admitted.handoffSha256, bundle_sha256: packed.bundleSha256, bundle_bytes: packed.bundleBytes, tar_tool_sha256: packed.tarSha256 };
  console.log(JSON.stringify(report));
  return report;
}

/** Fetch only the pinned libuv/zlib source cohort, then build and retain the public Windows Core. */
function buildWindowsNativeCoreCi() {
  const state = windowsNativeCoreStatePaths();
  /** @type {NodeJS.ProcessEnv} */
  const environment = { ...process.env, MOM_AOT_BUILD_ONLY: "1" },
    deadlineEpoch = environment["MOM_NATIVE_WINDOWS_CORE_DEADLINE_EPOCH"] || "",
    githubOutput = environment["GITHUB_OUTPUT"] || "";
  checkBuild(path.isAbsolute(githubOutput) && fs.lstatSync(githubOutput).isFile() && !fs.lstatSync(githubOutput).isSymbolicLink(),
    "Windows Core CI needs the workflow's regular GITHUB_OUTPUT file");
  for (const output of [ state.workRoot, state.bundle, state.archive ]) {
    if (fs.existsSync(output)) { throw new Error("Windows native Core stage refuses an existing CI work-root output: " + path.basename(output)); }
  }
  const tempStat = fs.lstatSync(state.runnerTemp);
  checkBuild(isPlainDirectory(tempStat) && path.resolve(fs.realpathSync(state.runnerTemp)).toLowerCase() === state.runnerTemp.toLowerCase(),
    "Windows Core RUNNER_TEMP must be canonical and not redirected");
  const fetchBudget = windowsNativeCoreDeadlineBudget(deadlineEpoch, "fetch");
  fs.mkdirSync(state.workRoot, { mode: 0o700 });
  runNode("scripts/fetch-native-sdk-sources.js", [ "io", state.source, "--allow-network" ], environment, fetchBudget.timeoutMs);
  verifyIoArchives(state.source);
  const fetchReceipt = path.join(state.source, "fetch.json"), sourceReceiptSha256 = fileHash(fetchReceipt),
    libuvArchive = path.join(state.source, ioPins.libuv.directory + ".tar.gz"), libuvArchiveSha256 = fileHash(libuvArchive),
    systemRoot = environment["SystemRoot"] || environment["WINDIR"] || "", tarTool = path.join(systemRoot, "System32", "tar.exe");
  checkBuild(libuvArchiveSha256 === ioPins.libuv.sha256 && path.isAbsolute(tarTool) && fs.lstatSync(tarTool).isFile(),
    "Windows Core needs the exact libuv pin and Windows inbox tar.exe");
  const listingBudget = windowsNativeCoreDeadlineBudget(deadlineEpoch, "listing"),
    listing = runChecked(tarTool, [ "-tzf", libuvArchive ],
      { windowsHide: true, timeout: listingBudget.timeoutMs, maxBuffer: 4 << 20 }, "Pinned libuv archive listing failed");
  validateIoArchive(listing.stdout, ioPins.libuv.directory);
  fs.mkdirSync(state.unpacked, { mode: 0o700 });
  const extractBudget = windowsNativeCoreDeadlineBudget(deadlineEpoch, "extract");
  runChecked(tarTool, [ "-xzf", libuvArchive, "-C", state.unpacked, ioPins.libuv.directory + "/include" ],
    { windowsHide: true, timeout: extractBudget.timeoutMs, maxBuffer: 4 << 20 }, "Pinned libuv header extraction failed");
  const config = windowsNativeCoreDescriptor(state, environment);
  checkBuild(!fs.existsSync(state.output) && !fs.existsSync(state.descriptor), "Windows Core producer output is not new");
  writeJsonExclusive(state.descriptor, config, 0o600);
  // Fail on tool/layout mistakes before the expensive public producer starts.
  require("./build-native-windows-core").windowsCorePlan(config, state.output, repo);
  const buildBudget = windowsNativeCoreDeadlineBudget(deadlineEpoch, "build");
  runNode("scripts/build-native-windows-core.js", [ state.descriptor, state.output ], environment,
    buildBudget.timeoutMs);
  verifyIoArchives(state.source);
  const packageBudget = windowsNativeCoreDeadlineBudget(deadlineEpoch, "package"),
    result = packWindowsNativeCoreHandoff(state, sourceReceiptSha256, libuvArchiveSha256, packageBudget);
  checkBuild(fileHash(fetchReceipt) === sourceReceiptSha256 && fileHash(libuvArchive) === libuvArchiveSha256,
    "Windows Core source acquisition changed after production");
  fs.appendFileSync(githubOutput, `core_sha256=${result.core_sha256}\nreceipt_sha256=${result.receipt_sha256}\nhandoff_sha256=${result.handoff_sha256}\nbundle_sha256=${result.bundle_sha256}\n`, "utf8");
  return result;
}


const maxArchiveBytes = 256 * 1024 * 1024, maxReceiptBytes = 8 * 1024 * 1024,
  coreFiles = [ "cpu-core.lib", "handoff.json", "inputs.json" ];

/** @param {unknown} value @returns {value is string} */
function producerAbsolutePath(value) {
  return typeof value === "string" && value.length > 0 && value.length <= 4096 &&
    (path.win32.isAbsolute(value) || path.posix.isAbsolute(value)) && !/[\0\r\n]/.test(value);
}

/** @param {string} file @param {{dev:number,ino:number,size:number}} identity @param {string} sha256 @param {string} label */
function verifyUnchangedFile(file, identity, sha256, label) {
  const stat = fs.lstatSync(file);
  checkBuild(isPlainFile(stat) && stat.nlink === 1 && stat.dev === identity.dev && stat.ino === identity.ino &&
    stat.size === identity.size && fs.realpathSync(file) === file && fileHash(file) === sha256,
  "Windows Core handoff " + label + " changed during admission");
}

/**
 * Validate a restored `native-windows-core-<suffix>` directory against the
 * externally pinned, unchanged handoff.json. Header hashes remain producer provenance:
 * their original Windows SDK files are intentionally not part of this small transport.
 * @param {string} root @param {{handoffSha256:string}} expected
 */
function windowsNativeCoreHandoffInputs(root, expected) {
  checkBuild(typeof root === "string" && path.isAbsolute(root) && path.resolve(root) === root && expected &&
    Object.keys(expected).join(",") === "handoffSha256" && isSha256(expected.handoffSha256),
  "Windows Core handoff needs a canonical root and external handoff SHA-256");
  const rootStat = fs.lstatSync(root);
  checkBuild(isPlainDirectory(rootStat) && fs.realpathSync(root) === root &&
    isDeepStrictEqual(fs.readdirSync(root).sort(), coreFiles),
  "Windows Core handoff root is redirected or has unexpected members");
  const handoffFile = path.join(root, "handoff.json"), receiptFile = path.join(root, "inputs.json"), archive = path.join(root, "cpu-core.lib"),
    handoffRecord = readCanonicalBuildJson(handoffFile, 1 << 20, "Windows Core handoff receipt"),
    receiptRecord = readCanonicalBuildJson(receiptFile, maxReceiptBytes, "Windows Core handoff producer receipt"),
    handoff = handoffRecord.value, receipt = receiptRecord.value;
  checkBuild(handoffRecord.sha256 === expected.handoffSha256 &&
    hasExactBuildFields(handoff, [ "format", "target", "architecture", "archive", "producer", "libuv", "buildOnly", "executed", "publicationQualified" ]) &&
    handoff.format === "mom-native-windows-core-handoff-v1" && handoff.target === "win32" &&
    handoff.architecture === "x64" && hasBuildScope(handoff, buildScopes.buildOnly) &&
    hasExactBuildFields(handoff.archive, [ "file", "bytes", "sha256" ]) && handoff.archive.file === "cpu-core.lib" &&
    boundedInteger(handoff.archive.bytes, 8, maxArchiveBytes) &&
    isSha256(handoff.archive.sha256) &&
    hasExactBuildFields(handoff.producer, [ "script", "receipt", "receiptSha256" ]) && handoff.producer.script === "scripts/build-native-windows-core.js" &&
    handoff.producer.receipt === "inputs.json" && handoff.producer.receiptSha256 === receiptRecord.sha256 &&
    hasExactBuildFields(handoff.libuv, [ "version", "archiveSha256", "fetchReceiptSha256" ]) && handoff.libuv.version === "1.51.0" &&
    handoff.libuv.archiveSha256 === ioPins.libuv.sha256 && isSha256(handoff.libuv.fetchReceiptSha256),
  "Windows Core handoff differs from its pinned build-only producer contract");
  const archiveStat = fs.lstatSync(archive);
  checkBuild(isPlainFile(archiveStat) && archiveStat.nlink === 1 && archiveStat.size === handoff.archive.bytes &&
    fs.realpathSync(archive) === archive && isStaticArchive(archive) && fileHash(archive) === handoff.archive.sha256,
  "Windows Core handoff archive differs from its producer pin");
  const fact = receipt.archive;
  checkBuild(receipt.version === 1 && receipt.target === "win32" && receipt.gpu === true && receipt.portable === true &&
    hasBuildScope(receipt, buildScopes.buildOnly) && receipt.compiler &&
    typeof receipt.compiler.version === "string" && /^2026\.2(?:\.|$)/.test(receipt.compiler.version) &&
    receipt.compiler.target === "x86_64-pc-windows-msvc" &&
    producerAbsolutePath(fact?.path) && path.win32.basename(fact.path).toLowerCase() === "cpu-core.lib" &&
    receipt.objectSha256 === handoff.archive.sha256 && typeof fact.sha256 === "string" && fact.sha256 === handoff.archive.sha256 &&
    fact.bytes === handoff.archive.bytes && fact.stubs === false &&
    boundedInteger(fact.coffTableCount, 1, Number.MAX_SAFE_INTEGER) && fact.coffTableCount === fact.machineCount &&
    fact.machineCount === fact.x64MachineCount && Array.isArray(receipt.objects) && receipt.objects.length === 1 && receipt.objects[0] === fact.path,
  "Windows Core producer receipt fails the portable x64 consumer contract");
  const headerHashes = receipt.headerHashes;
  checkBuild(isRecord(headerHashes) && Object.keys(headerHashes).length &&
    Object.keys(headerHashes).length <= 4096 && !Object.entries(headerHashes).some(([ file, hash ]) => !producerAbsolutePath(file) ||
      !/\.(?:h|hpp|inc)$/i.test(file) || !isSha256(hash)),
  "Windows Core producer receipt has malformed libuv header provenance");
  const headerPaths = Object.keys(headerHashes), uv = headerPaths.filter(file => /[\\/]uv\.h$/i.test(file)), win = headerPaths.filter(file => /[\\/]uv[\\/]win\.h$/i.test(file));
  checkBuild(uv.length === 1 && win.length === 1 && path.win32.dirname(uv[0] || "").toLowerCase() ===
    path.win32.dirname(path.win32.dirname(win[0] || "")).toLowerCase(),
  "Windows Core producer receipt omits its exact libuv uv.h / uv/win.h pair");
  verifySourceInputs(receipt.sourceState, nativeSourceInputs(repo, "cpu"), "Windows Core handoff");
  const archiveIdentity = { dev: archiveStat.dev, ino: archiveStat.ino, size: archiveStat.size };
  verifyUnchangedFile(handoffFile, handoffRecord.identity, handoffRecord.sha256, "handoff receipt");
  verifyUnchangedFile(receiptFile, receiptRecord.identity, receiptRecord.sha256, "producer receipt");
  verifyUnchangedFile(archive, archiveIdentity, handoff.archive.sha256, "archive");
  const files = { [handoffFile]: handoffRecord.sha256, [receiptFile]: receiptRecord.sha256, [archive]: handoff.archive.sha256 };
  const finalRootStat = fs.lstatSync(root);
  checkBuild(isPlainDirectory(finalRootStat) && finalRootStat.dev === rootStat.dev && finalRootStat.ino === rootStat.ino &&
    isDeepStrictEqual(fs.readdirSync(root).sort(), coreFiles) && fs.realpathSync(root) === root,
  "Windows Core handoff membership changed during admission");
  return { kind: "core", handoff: handoffFile, handoffSha256: handoffRecord.sha256,
    receiptFile, receiptSha256: receiptRecord.sha256, archive, archiveSha256: handoff.archive.sha256, bytes: handoff.archive.bytes, files };
}


/** Run-scoped producer paths for one independent Windows GPU factory job.
 * @param {string} profile @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @param {string} [architecture] */
function windowsGpuHandoffStatePaths(profile, environment = process.env, platform = process.platform, architecture = process.arch) {
  const runnerTemp = environment["RUNNER_TEMP"] || "";
  checkBuild(platform === "linux" && architecture === "x64" && windowsGpuHandoffProfiles.includes(profile) && path.isAbsolute(runnerTemp),
    "Windows GPU handoff needs a Linux x64 runner, RUNNER_TEMP and one maintained profile");
  const canonicalTemp = fs.realpathSync(runnerTemp), suffix = ciSuffix(environment),
    name = "mom-native-windows-gpu-" + profile + "-" + suffix, root = path.join(temp, name), output = path.join(root, "output"),
    isolatedRoot = path.join(output, "isolated"), receipt = path.join(output, "result.json"), isolation = path.join(isolatedRoot, "result.json"),
    configFile = path.join(root, "config.json"), archive = path.join(canonicalTemp, "native-windows-gpu-" + profile + "-" + suffix + ".tar");
  checkBuild(canonicalTemp === path.resolve(runnerTemp) && path.dirname(root) === temp && path.resolve(root) === root &&
    environment["MOM_NATIVE_WINDOWS_GPU_DIR"] === root && path.dirname(archive) === canonicalTemp &&
    path.resolve(archive) === archive && root !== archive && !root.startsWith(archive + path.sep),
  "Windows GPU producer and archive paths differ from the CI work-root plan");
  return { profile, suffix, name, root, output, isolatedRoot, receipt, isolation, configFile, archive, runnerTemp: canonicalTemp };
}

/** Validate one factory and select only its unchanged receipts and isolated objects. The
 * downstream full-application reader still re-admits all five graphs and the complete SDK.
 * @param {string} profile @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform]
 * @param {string} [architecture] @param {string} [sourceRoot] */
function windowsGpuProfileHandoffPlan(profile, environment = process.env, platform = process.platform,
  architecture = process.arch, sourceRoot = repo) {
  const state = windowsGpuHandoffStatePaths(profile, environment, platform, architecture), canonicalSource = path.resolve(sourceRoot);
  if (!path.isAbsolute(sourceRoot) || fs.realpathSync(canonicalSource) !== canonicalSource) { throw new Error("Windows GPU handoff source root must be canonical"); }
  const payload = windowsGpuPayload(state.root, profile), { graph, config, isolated } = payload;
  require("./build-native-windows-gpu").validateWindowsGpuConfig(config);
  verifySourceInputs(graph.sourceState, nativeSourceInputs(canonicalSource, "gpu"), "Windows GPU handoff");
  // Compiler inputs stay producer provenance in the compact handoff, so seal it only
  // while the original SDK cohort still matches; packaging rechecks this plan afterward.
  for (const [ file, sha256 ] of Object.entries(graph.sdkInputs)) {
    // Tool aliases are permitted by the original compiler receipts; bind their resolved
    // bytes rather than imposing a new no-symlink rule on otherwise valid SDK inputs.
    checkBuild(fs.statSync(file).isFile() && fileHash(file) === sha256,
      "Windows GPU SDK input changed before handoff: " + file);
  }
  if (!matchesGpuIsolation(graph, isolated)) { throw new Error("Windows GPU isolation output differs from the unchanged factory receipt"); }
  const { coffSectionPayloads } = require("./native-compiler-isolation");
  for (const row of graph.objects) { coffSectionPayloads(row.path); }
  const files = payload.files.map(row => ({ ...row, member: path.relative(temp, row.path).split(path.sep).join("/") }));
  return { ...payload, state, files, members: files.map(row => row.member) };
}

/** Pack one independently built factory without its unrelated compiler-isolation diagnostics.
 * @param {string} profile @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform]
 * @param {string} [architecture] @param {string} [sourceRoot] */
function packWindowsGpuHandoff(profile, environment = process.env, platform = process.platform,
  architecture = process.arch, sourceRoot = repo, timeoutMs = 30 * 60 * 1000) {
  checkBuild(Number.isSafeInteger(timeoutMs) && timeoutMs >= 1000 && timeoutMs <= 30 * 60 * 1000,
    "Windows GPU profile handoff timeout is outside the bounded range");
  const deadline = Date.now() + timeoutMs;
  /** @param {string} phase @param {number} [capMs] @param {number} [minimumMs] */
  const remaining = (phase, capMs = timeoutMs, minimumMs = 1) => {
    const milliseconds = deadline - Date.now();
    checkBuild(Number.isSafeInteger(milliseconds) && milliseconds >= minimumMs,
      "Windows GPU profile handoff deadline expired before " + phase);
    return Math.min(milliseconds, capMs);
  };
  const plan = windowsGpuProfileHandoffPlan(profile, environment, platform, architecture, sourceRoot), state = plan.state,
    { graph, files: before } = plan, handoffFile = path.join(state.root, "handoff.json"),
    handoff = { format: "mom-windows-gpu-handoff-v1", profile, files: plan.inventory,
      sdkInputs: Object.fromEntries(Object.keys(graph.sdkInputs).sort().map(file => [ file, graph.sdkInputs[file] ])),
      ...buildScopes.buildOnly },
    handoffBytes = Buffer.from(JSON.stringify(handoff, null, 2) + "\n");
  if (handoffBytes.length > maxHandoffBytes) { throw new Error("Windows GPU handoff attestation exceeds its byte bound"); }
  // This seals producer-local SDK provenance; the consumer still verifies original graph,
  // source, isolation, config and object bytes using externally supplied handoff hashes.
  fs.writeFileSync(handoffFile, handoffBytes, { flag: "wx", mode: 0o444 });
  const handoffSha256 = fileHash(handoffFile), handoffMember = state.name + "/handoff.json",
    packed = packState(state.archive, temp, [ ...plan.members, handoffMember ], remaining("archive creation")), actual = new Set();
  const listing = listState(state.archive, [ state.name ], remaining("archive listing", 5 * 60 * 1000, 1000));
  checkBuild(Number.isSafeInteger(packed.bytes) && packed.bytes >= 1 && packed.bytes <= maxBytes + maxHandoffBytes,
    "Windows GPU profile archive exceeds its bounded transfer size");
  for (const raw of listing) {
    const name = raw.endsWith("/") ? raw.slice(0, -1) : raw;
    if (!name || actual.has(name)) { throw new Error("Windows GPU handoff tar contains a duplicate member"); }
    actual.add(name);
  }
  const allowed = memberTree([ ...plan.members, handoffMember ]);
  checkBuild(actual.has(handoffMember) && !before.some(row => !actual.has(row.member)) && ![ ...actual ].some(name => !allowed.has(name)),
    "Windows GPU handoff tar contains extra, missing or substituted members");
  remaining("final input admission");
  const afterPlan = windowsGpuProfileHandoffPlan(profile, environment, platform, architecture, sourceRoot);
  checkBuild(isDeepStrictEqual(before, afterPlan.files) && afterPlan.state.archive === state.archive && fileHash(handoffFile) === handoffSha256,
    "Windows GPU source payload changed while packaging its handoff");
  remaining("final input admission");
  return { version: 1, format: "mom-windows-gpu-profile-handoff-v1", profile,
    root: state.name, archive: state.archive, bundleSha256: fileHash(state.archive), bundleBytes: packed.bytes,
    handoffSha256, files: before.length + 1, selectedBytes: plan.selectedBytes + handoffBytes.length,
    ...buildScopes.buildOnly };
}

/** Validate every external input and output path before creating the run-scoped producer root.
 * The expected digest is the caller's same-run handoff pin, not publisher authentication.
 * @param {string} profile @param {string} configSource @param {string} expectedConfigSha256
 * @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @param {string} [architecture] @param {number} [nowMs] */
function windowsGpuProfileCiPreflight(profile, configSource, expectedConfigSha256, environment = process.env,
  platform = process.platform, architecture = process.arch, nowMs = Date.now()) {
  const state = windowsGpuHandoffStatePaths(profile, environment, platform, architecture),
    deadlineEpoch = environment["MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH"] || "";
  if (environment["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Windows GPU profile CI requires MOM_AOT_BUILD_ONLY=1"); }
  const { buildJobs } = require("./native-object-cache");
  // Like every CI producer, use the workflow's validated parallelism (2 or 4 inside the 12 GiB scope).
  if (buildJobs(/** @type {Record<string, string>} */ (environment), platform) !== Number(ciBuildJobs(environment))) {
    throw new Error("Windows GPU profile CI must use the workflow's MOM_BUILD_JOBS");
  }
  const buildBudget = windowsGpuDeadlineBudget(deadlineEpoch, "build", nowMs);
  windowsGpuDeadlineBudget(deadlineEpoch, "package", nowMs);
  if (!isSha256(expectedConfigSha256)) { throw new Error("Windows GPU profile CI requires the explicit same-run configuration SHA-256"); }
  checkBuild(absolutePath(configSource) && !containsBuildPath(state.root, configSource),
    "Windows GPU configuration must be a bounded external regular file");
  const configBytes = boundedBytes(configSource, 4 << 20, "Same-run Windows GPU configuration"), configSha256 = sha256Text(configBytes);
  if (configSha256 !== expectedConfigSha256) { throw new Error("Windows GPU configuration differs from its same-run SHA-256 pin"); }
  let configValue;
  try {
    configValue = JSON.parse(configBytes.toString("utf8"));
  } catch (error) { throw new Error("Same-run Windows GPU configuration is not valid JSON", { cause: error }); }
  const config = require("./build-native-windows-gpu").validateWindowsGpuConfig(configValue);
  if (config.profile !== profile) { throw new Error("Windows GPU configuration profile differs from the explicit producer profile"); }
  const workflowFiles = /** @type {Array<[string, string]>} */ ([[ environment["GITHUB_OUTPUT"] || "",
    "GitHub output" ], [ environment["GITHUB_STEP_SUMMARY"] || "", "GitHub step summary" ]]);
  if (workflowFiles.some(([ name ]) => !name)) { throw new Error("Windows GPU profile CI requires GitHub output and summary files"); }
  for (const [ name, label ] of workflowFiles) { windowsControllerRegularFile(name, label); }
  checkBuild(path.resolve(environment["GITHUB_OUTPUT"] || "") !== path.resolve(environment["GITHUB_STEP_SUMMARY"] || "") &&
    ![ state.root, state.output, state.archive ].some(file => fs.existsSync(file)),
  "Windows GPU profile CI requires distinct workflow reports and fresh producer/output paths");
  return { state, configSource, expectedConfigSha256, configSha256, configBytes, config, deadlineEpoch, buildTimeoutMs: buildBudget.timeoutMs };
}

/** Stage exactly one caller-pinned profile config through the existing public producer and handoff.
 * @param {string} profile @param {string} configSource @param {string} expectedConfigSha256 @param {NodeJS.ProcessEnv} [environment] */
function buildWindowsGpuProfileCi(profile, configSource, expectedConfigSha256, environment = process.env) {
  const input = windowsGpuProfileCiPreflight(profile, configSource, expectedConfigSha256, environment), state = input.state;
  fs.mkdirSync(state.root, { mode: 0o700 });
  fs.writeFileSync(state.configFile, input.configBytes, { flag: "wx", mode: 0o444 });
  const staged = readCanonicalBuildJson(state.configFile, 4 << 20, "Staged Windows GPU configuration");
  if (staged.sha256 !== input.configSha256) { throw new Error("Staged Windows GPU configuration differs from its same-run pin"); }
  require("./build-native-windows-gpu").validateWindowsGpuConfig(staged.value);
  if (fileHash(input.configSource) !== input.expectedConfigSha256) { throw new Error("Same-run Windows GPU configuration changed before producer start"); }
  const buildEnvironment = { ...environment, MOM_AOT_BUILD_ONLY: "1" };
  runNode("scripts/build-native-windows-gpu.js", [ state.configFile, state.output ], buildEnvironment, input.buildTimeoutMs);
  const { value: producer, sha256: resultSha256 } = readCanonicalBuildJson(state.receipt, 16 << 20, "Windows GPU producer receipt");
  checkBuild(matchesGpuReceipt(producer, profile, state.configFile, input.configSha256) &&
    fileHash(input.configSource) === input.expectedConfigSha256 && fileHash(state.configFile) === input.configSha256,
  "Windows GPU producer receipt does not preserve the selected profile and pinned config");
  const packBudget = windowsGpuDeadlineBudget(input.deadlineEpoch, "package"),
    packed = packWindowsGpuHandoff(profile, environment, process.platform, process.arch, repo, packBudget.timeoutMs),
    values = { windows_gpu_profile: profile, windows_gpu_bundle_sha256: packed.bundleSha256,
      windows_gpu_result_sha256: resultSha256, windows_gpu_config_sha256: input.configSha256,
      windows_gpu_handoff_sha256: packed.handoffSha256,
      windows_gpu_bundle_bytes: String(packed.bundleBytes), windows_gpu_files: String(packed.files),
      windows_gpu_build_only: "true", windows_gpu_executed: "false", windows_gpu_publication_qualified: "false" };
  if (!hasBuildScope(packed, buildScopes.buildOnly) || fileHash(state.receipt) !== resultSha256 ||
      fileHash(state.archive) !== packed.bundleSha256) { throw new Error("Windows GPU profile handoff changed or carries an unsafe scope"); }
  appendWorkflowOutputs(environment, values);
  const summary = environment["GITHUB_STEP_SUMMARY"] || "", summaryBody = `### Windows GPU profile ${profile}\n` +
    `- Retained the original public producer receipt and ${packed.files} unchanged files (${packed.selectedBytes} bytes).\n` +
    `- Bundle SHA-256: ${packed.bundleSha256}; producer result SHA-256: ${resultSha256}.\n` +
    "- Build-only: true; executed: false; publication-qualified: false. This is not GPU/runtime qualification.\n";
  windowsControllerRegularFile(summary, "GitHub step summary");
  fs.appendFileSync(summary, summaryBody, "utf8");
  console.log(`[native-ci] Built and retained the same-run ${profile} Windows GPU factory; build-only, not executed or publication-qualified (${packed.files} files).`);
  return { ...packed, resultSha256, configSha256: input.configSha256 };
}


/** Fresh native Windows controller-support outputs; the Hermes source tar is same-run Linux input.
 * @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform] @param {"io" | "hermes"} [kind] */
function windowsControllerStatePaths(environment = process.env, platform = process.platform, kind = "io") {
  const runnerTemp = environment["RUNNER_TEMP"] || "";
  checkBuild(platform === "win32" && [ "io", "hermes" ].includes(kind) && path.isAbsolute(runnerTemp),
    "Windows controller-support CI needs a Windows runner and RUNNER_TEMP");
  const canonicalTemp = fs.realpathSync(runnerTemp), suffix = ciSuffix(environment),
    workName = "mom-native-windows-controller-" + kind + "-" + suffix, workRoot = path.join(canonicalTemp, workName),
    outputName = "native-windows-controller-" + kind + "-" + suffix,
    outputRoot = path.join(canonicalTemp, outputName), archive = path.join(canonicalTemp, outputName + ".tar"),
    expectedEnvironment = "MOM_NATIVE_WINDOWS_CONTROLLER_" + kind.toUpperCase() + "_DIR";
  const samePath = (/** @type {string} */ left, /** @type {string} */ right) => path.resolve(left).toLowerCase() === path.resolve(right).toLowerCase();
  checkBuild(samePath(canonicalTemp, path.resolve(runnerTemp)) && fs.lstatSync(canonicalTemp).isDirectory() &&
    samePath(environment[expectedEnvironment] || "", workRoot) && path.dirname(workRoot) === canonicalTemp &&
    path.dirname(outputRoot) === canonicalTemp,
  "Windows controller-support paths must exactly match this CI job");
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

/** @typedef {{ar:string,cc:string,link:string,make:string,perl:string,rc:string,tar:string}} WindowsControllerOpenSslTools */
/** @typedef {{cc:string,cmake:string,ninja:string,openssl:WindowsControllerOpenSslTools}} WindowsControllerIoTools */
/** @typedef {{cc:string,cmake:string,cxx:string,git:string,ninja:string}} WindowsControllerHermesTools */

/** Parse a role-specific explicit tool table before any source acquisition or producer runs.
 * @template {"io"|"hermes"} K @param {NodeJS.ProcessEnv} environment @param {K} kind */
function windowsControllerTools(environment, kind) {
  const text = environment["MOM_NATIVE_WINDOWS_CONTROLLER_TOOLS"] || "";
  if (!text || text.length > 16384) { throw new Error("Windows controller-support tools must be an explicit bounded JSON table"); }
  let parsed;
  try { parsed = JSON.parse(text); } catch { throw new Error("Windows controller-support tool table is invalid JSON"); }
  const keys = kind === "io" ? [ ...toolKeys.io, "openssl" ] : toolKeys.hermes;
  checkBuild(hasExactBuildFields(parsed, keys), "Windows controller-support tool table has an unexpected role or key set");
  checkBuild(kind !== "io" || hasExactBuildFields(parsed.openssl, toolKeys.openssl),
    "Windows controller I/O/OpenSSL tools must include the exact OpenSSL Windows tool set");
  const files = kind === "io" ? [ parsed.cc, parsed.cmake, parsed.ninja, ...Object.values(parsed.openssl) ] : Object.values(parsed);
  for (const file of files) {
    checkBuild(typeof file === "string" && file.length <= 4096 && path.isAbsolute(file) && !/[\r\n\0]/.test(file),
      "Windows controller-support tool path must be an explicit absolute path");
    windowsControllerRegularFile(file, "Windows controller-support tool",
      "Windows controller-support tool is missing, redirected or non-regular: " + file);
  }
  return /** @type {K extends "io" ? WindowsControllerIoTools : WindowsControllerHermesTools} */ (parsed);
}

/** Build and re-admit the same pinned archive names.
 * @param {ReturnType<typeof windowsControllerStatePaths>} state */
function controllerArchives(state) {
  return { libuv: path.join(state.ioSource, ioPins.libuv.directory + ".tar.gz"),
    zlib: path.join(state.ioSource, ioPins.zlib.directory + ".tar.gz"),
    openssl: path.join(state.opensslSource, "openssl-" + opensslPin.version + ".tar.gz") };
}

/** Exact public producer argv; paths stay under the fresh same-run output root.
 * @param {ReturnType<typeof windowsControllerStatePaths>} state @param {WindowsControllerIoTools} tools */
function windowsControllerIoBuildCommands(state, tools) {
  if (state.kind !== "io" || !tools?.openssl) { throw new Error("Windows I/O/OpenSSL command needs its exact role and tools"); }
  const { libuv, zlib, openssl } = controllerArchives(state);
  return [
    { script: "scripts/build-native-io.js", args: [ libuv, zlib, state.ioSdk, tools.cmake, tools.cc, tools.ninja, state.jobs ]},
    { script: "scripts/build-native-openssl.js", args: [ openssl, state.opensslSdk, state.opensslToolsFile ]},
  ];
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
  writeJsonExclusive(path.join(state.outputRoot, "handoff.json"), record, 0o600);
  const complete = windowsControllerPackageInventory(state.outputRoot, state.outputName);
  const { bundleSha256, bundleBytes } = packVerifiedWindowsTar(tarTool, state.archive, state.runnerTemp,
    state.outputName, complete.members, { createTimeoutMs: timeoutMs, maxArchiveBytes: 576 << 20,
      label: "Windows controller handoff" });
  if (complete.bytes > (512 << 20)) { throw new Error("Windows controller handoff tar has unexpected selected members or size"); }
  for (const file of complete.files) {
    if (fileHash(path.join(state.outputRoot, ...file.path.split("/"))) !== file.sha256) { throw new Error("Windows controller handoff changed while packing"); }
  }
  return { bundleSha256, bundleBytes, handoffSha256: fileHash(path.join(state.outputRoot, "handoff.json")),
    files: before.files.length, selectedBytes: before.bytes };
}

/** Bind each producer to the admitted role, environment and original workflow deadline.
 * @template {"io"|"hermes"} K @param {K} kind */
function windowsControllerPreflight(kind) {
  const state = windowsControllerStatePaths(process.env, process.platform, kind),
    tools = windowsControllerTools(process.env, kind),
    env = /** @type {NodeJS.ProcessEnv} */ ({ ...process.env, MOM_AOT_BUILD_ONLY: "1", OMP_NUM_THREADS: state.jobs });
  const outputStat = existingEntry(state.outputFile), summaryStat = existingEntry(state.summaryFile);
  checkBuild(outputStat && isPlainFile(outputStat) && summaryStat && isPlainFile(summaryStat) &&
    ![ state.workRoot, state.outputRoot, state.archive ].some(file => fs.existsSync(file)),
  "Windows controller-support stage needs new run-scoped outputs and regular workflow files");
  const timeout = (/** @type {Parameters<typeof windowsControllerDeadlineBudget>[1]} */ phase) =>
    windowsControllerDeadlineBudget(state.deadlineEpoch, phase).timeoutMs;
  timeout("fetch");
  fs.mkdirSync(state.workRoot, { mode: 0o700 });

  /** @param {{script:string,args:string[]}} command @param {number} [capMinutes] */
  function run({ script, args }, capMinutes = 45) {
    const timeoutMs = Math.min(timeout("build"), capMinutes * 60000);
    checkBuild(Number.isSafeInteger(timeoutMs) && timeoutMs >= 1000 && timeoutMs <= 55 * 60000,
      "Windows controller producer timeout is invalid");
    const result = spawnSync(process.execPath, [ path.join(repo, script), ...args ],
      { cwd: repo, env, stdio: "inherit", windowsHide: true, timeout: timeoutMs });
    checkCommand(result, "Windows controller public producer failed: " + script);
  }
  return { state, tools, environment: env, timeout, run };
}

/** Fetch and build original native Windows libuv/zlib and OpenSSL inputs; hand off only selected files. */
async function buildWindowsControllerIoCi() {
  const { state, tools, environment, timeout, run } = windowsControllerPreflight("io"),
    toolHashes = buildFileInputs([ tools.cc, tools.cmake, tools.ninja, ...Object.values(tools.openssl) ]),
    ioFetch = await fetchIoArchives(state.ioSource, environment, true, { timeoutMs: timeout("fetch") }),
    ioFetched = verifyIoArchives(state.ioSource), ioFetchFile = path.join(state.ioSource, "fetch.json"), ioFetchSha = fileHash(ioFetchFile),
    opensslFetch = await fetchWindowsOpenSslArchives(state.opensslSource, environment, true,
      { timeoutMs: timeout("fetch") }),
    opensslFetchFile = path.join(state.opensslSource, "fetch.json"), opensslFetchSha = fileHash(opensslFetchFile),
    { libuv, zlib, openssl: opensslArchive } = controllerArchives(state);
  checkBuild(ioFetch.status === "PASS" && ioFetch.target === "io" && ioFetched.status === "PASS" && ioFetched.target === "io" &&
    ioFetched.publicationQualified === false &&
    fileHash(opensslArchive) === opensslPin.sha256 && opensslFetch.status === "PASS" && opensslFetch.target === "windows-openssl" &&
    opensslFetch.archives?.["openssl"]?.sha256 === opensslPin.sha256 && opensslFetch.archives?.["openssl"]?.path === opensslArchive,
  "Windows controller source acquisition did not retain its exact pinned inputs");
  writeJsonExclusive(state.opensslToolsFile, { version: 1, jobs: Number(state.jobs), tools: tools.openssl }, 0o600);
  const expectedIoInputs = { [libuv]: ioPins.libuv.sha256, [zlib]: ioPins.zlib.sha256 },
    sourceHashes = { ...expectedIoInputs, [opensslArchive]: opensslPin.sha256,
      [ioFetchFile]: ioFetchSha, [opensslFetchFile]: opensslFetchSha, [state.opensslToolsFile]: fileHash(state.opensslToolsFile) },
    ioRecipe = sourceInputs(repo, [], ioRecipeFiles), opensslRecipe = opensslBuildRecipe();
  const [ ioCommand, opensslCommand ] = windowsControllerIoBuildCommands(state, tools);
  if (!ioCommand || !opensslCommand) { throw new Error("Windows controller I/O/OpenSSL producer command set is incomplete"); }
  run(ioCommand, 35);
  const ioAdmitted = nativeIoInputs(state.ioSdk, "win32"), { receiptSha256: ioReceiptSha } = ioAdmitted;
  run(opensslCommand);
  const opensslAdmitted = nativeOpenSslInputs(state.opensslSdk, "win32"), { receiptSha256: opensslReceiptSha } = opensslAdmitted;
  const { value: ioReceipt } = readBuildJsonSnapshot(ioAdmitted.receipt, undefined,
      { sha256: ioReceiptSha, message: "Windows controller I/O receipt changed after admission" }),
    { value: opensslReceipt } = readBuildJsonSnapshot(opensslAdmitted.receipt, undefined,
      { sha256: opensslReceiptSha, message: "Windows controller OpenSSL receipt changed after admission" });
  const inputsChanged = () => !hashesMatch(sourceHashes) || !hashesMatch(toolHashes);
  const { ioTools, sslTools } = ioFingerprints(tools, tools.openssl);
  checkBuild(isDeepStrictEqual(ioReceipt.recipe, ioRecipe) && isDeepStrictEqual(ioReceipt.inputs, expectedIoInputs) &&
    isDeepStrictEqual(ioReceipt.fingerprints, ioTools) &&
    ioReceipt.target === "win32" && ioReceipt.buildOnly === true &&
    isDeepStrictEqual(opensslReceipt.recipe, opensslRecipe) && opensslReceipt.target === "VC-WIN64A" &&
    opensslReceipt.platform === "win32" && opensslReceipt.config?.sha256 === fileHash(state.opensslToolsFile) &&
    opensslReceipt.archive?.path === opensslArchive && opensslReceipt.archive?.sha256 === opensslPin.sha256 &&
    isDeepStrictEqual(opensslReceipt.tools, sslTools) && !inputsChanged(),
  "Windows controller I/O/OpenSSL source, recipe, tool or producer receipt changed");
  const ledger = { files: [], bytes: 0 };
  fs.mkdirSync(state.outputRoot, { mode: 0o700 });
  copyIo(state.outputRoot, { ...ioAdmitted, root: state.ioSdk }, { ...opensslAdmitted, root: state.opensslSdk },
    ioFetchFile, opensslFetchFile, ledger);
  copyWindowsControllerPath(state.opensslToolsFile, path.join(state.outputRoot, "openssl-sdk/producer-tools.json"),
    "openssl-sdk/producer-tools.json", ledger);
  checkBuild(fileHash(path.join(state.outputRoot, "io-sdk/result.json")) === ioReceiptSha &&
    fileHash(path.join(state.outputRoot, "openssl-sdk/result.json")) === opensslReceiptSha &&
    fileHash(path.join(state.outputRoot, "openssl-sdk/producer-tools.json")) === opensslReceipt.config.sha256,
  "Windows controller-support producer receipt or tool descriptor changed during handoff");
  checkBuild(!inputsChanged(), "Windows controller-support inputs changed while packaging the handoff");
  const packageTimeout = timeout("package"),
    handoff = supportHandoff("io", ioReceiptSha, opensslReceiptSha, ioFetchSha, opensslFetchSha),
    packaged = packWindowsControllerHandoff(state, tools.openssl.tar, handoff, packageTimeout);
  publishHashes(environment, { bundle_sha256: packaged.bundleSha256, bundle_bytes: String(packaged.bundleBytes),
    io_receipt_sha256: ioReceiptSha, openssl_receipt_sha256: opensslReceiptSha, handoff_sha256: packaged.handoffSha256,
    io_bundle_sha256: packaged.bundleSha256, io_handoff_sha256: packaged.handoffSha256 });
  fs.appendFileSync(state.summaryFile, `### Native Windows controller I/O/OpenSSL support inputs\n- Built the pinned same-run Windows static producers and retained ${packaged.files} selected files (${packaged.selectedBytes} bytes).\n- This selected handoff is build-only; no complete-SDK, application, runtime or publication qualification is claimed.\n`, "utf8");
  return packaged;
}

/** Verify and build same-run Hermes source on Windows, retaining only headers/config/static libraries. */
function buildWindowsControllerHermesCi() {
  const { state, tools, environment, timeout, run } = windowsControllerPreflight("hermes"),
    tarTool = path.join(environment["SystemRoot"] || environment["WINDIR"] || "", "System32", "tar.exe");
  windowsControllerRegularFile(tarTool, "Windows inbox tar tool");
  const tarSha = fileHash(tarTool), source = extractWindowsHermesSource(state, tarTool, timeout("extract")),
    command = windowsControllerHermesBuildCommand(state, tools), { plan } = command;
  if (fs.existsSync(state.hermesSdk)) { throw new Error("Windows Hermes SDK output must be new"); }
  const { producerRecipe, fingerprints } = hermesEvidence(plan, tools);
  run(command);
  const resultFile = path.join(state.hermesSdk, "result.json"), beforeFile = path.join(state.hermesSdk, "before.json"),
    result = windowsControllerReadJson(resultFile, 16 << 20, "Windows Hermes producer receipt"), before = windowsControllerReadJson(beforeFile, 16 << 20, "Windows Hermes producer plan");
  checkBuild(matchesHermes(plan, result, before, producerRecipe, fingerprints),
    "Windows Hermes producer receipt differs from the exact pinned source/tool/build-only plan");
  verifyHermesArtifacts(plan.artifacts, result.artifacts, "Windows Hermes producer artifact changed: ");
  const sourceChanged = () => fileHash(tarTool) !== tarSha || fileHash(source.fetchFile) !== source.fetchSha256 ||
    fileHash(source.rootsFile) !== source.rootsSha256 || fileHash(state.hermesSourceTar) !== source.tarSha256;
  checkBuild(!sourceChanged(), "Same-run Hermes source input or Windows tar tool changed during production");
  const ledger = { files: [], bytes: 0 };
  fs.mkdirSync(state.outputRoot, { mode: 0o700 });
  const intelRuntime = copyWindowsControllerIntelRuntime(tools.cc, state.outputRoot, ledger);
  checkBuild(intelRuntime.record.compiler.sha256 === fingerprints[tools.cc],
    "Intel runtime export compiler differs from the same-run Hermes tool fingerprint");
  const beforeHash = fileHash(beforeFile), receiptSha = fileHash(resultFile);
  copyHermes(state.outputRoot, state.hermesSdk, source.fetchFile, source.rootsFile, ledger);
  verifyWindowsHermesSourceHandoff(ledger.files, result.sources);
  const packageTimeout = timeout("package"),
    handoff = supportHandoff("hermes", receiptSha, beforeHash, source.fetchSha256, source.rootsSha256,
      intelRuntime.record), packaged = packWindowsControllerHandoff(state, tarTool, handoff, packageTimeout);
  if (sourceChanged() || !hashesMatch(fingerprints) ||
      intelRuntime.sourceFiles.some(row => fileHash(row.path) !== row.sha256) ||
      [ ...intelRuntime.record.libraries, ...intelRuntime.record.licenses ].some(row => {
        const file = path.join(state.outputRoot, ...row.path.split("/")), stat = existingEntry(file);
        return !stat || !isPlainFile(stat) || stat.size !== row.bytes || fileHash(file) !== row.sha256;
      })) { throw new Error("Windows Hermes source, tool or patch changed while packaging the handoff"); }
  publishHashes(environment, { bundle_sha256: packaged.bundleSha256, bundle_bytes: String(packaged.bundleBytes),
    hermes_receipt_sha256: receiptSha, source_receipt_sha256: source.fetchSha256, handoff_sha256: packaged.handoffSha256,
    hermes_bundle_sha256: packaged.bundleSha256, hermes_handoff_sha256: packaged.handoffSha256 });
  fs.appendFileSync(state.summaryFile, `### Native Windows controller Hermes support inputs\n- Built the pinned same-run Windows Hermes producer and retained ${packaged.files} selected files (${packaged.selectedBytes} bytes).\n- The Linux Hermes AOT tool remains a separate input; this handoff does not include or qualify a Windows executable for Linux.\n`, "utf8");
  return packaged;
}

const hex64Hash = /^[a-f0-9]{64}$/;

/** @param {unknown} value @param {"io" | "hermes"} kind */
function admittedHandoff(value, kind) {
  ensure(isObject(value) && value["kind"] === kind && typeof value["handoff"] === "string" &&
    path.isAbsolute(value["handoff"]) && path.resolve(value["handoff"]) === value["handoff"] &&
    typeof value["handoffSha256"] === "string" && hex64Hash.test(value["handoffSha256"]) && isObject(value["files"]),
  "Windows application config requires the same-run admitted " + kind + " handoff");
}

/** CI composition additionally requires the admitted controller handoffs; it never substitutes
 * for producer admission. Local builds call the shared descriptor composer directly.
 * @param {unknown} input */
function composeWindowsApplicationConfig(input) {
  if (!isObject(input)) { throw new Error("Invalid Windows application config composition input"); }
  admittedHandoff(input["io"], "io");
  admittedHandoff(input["hermes"], "hermes");
  return composeWindowsApplicationDescriptor(input);
}

/** Pure composition of already-admitted local or CI reader results; this does not admit files.
 * The Windows Hermes reader omits shermaot, so bind it separately to the admitted Linux
 * Hermes compiler rather than treating the executable as a Windows support-library member.
 * @param {unknown} input */
function composeWindowsApplicationDescriptor(input) {
  if (!isObject(input)) { throw new Error("Invalid Windows application config composition input"); }
  const row = input;
  ensure(isObject(row["tools"]) && isObject(row["io"]) && isObject(row["hermes"]) && isObject(row["hermesAot"]) &&
    isObject(row["llvmDescriptor"]) && Array.isArray(row["allowedImports"]),
  "Windows application config input is incomplete");
  const expectedInputKeys = [ "allowedImports", "hermes", "hermesAot", "io", "llvmDescriptor", "tools" ],
    hasApplication = Object.hasOwn(row, "application");
  if (!isDeepStrictEqual(Object.keys(row).sort(), [ ...expectedInputKeys, ...(hasApplication ? [ "application" ] : []) ].sort()) ||
      hasApplication && !isObject(row["application"])) { throw new Error("Windows application config input has an unexpected shape"); }
  const { validateWindowsLlvmSdkConfig, validateWindowsControllerConfig } = require("./build-native-windows-controller"),
    llvm = validateWindowsLlvmSdkConfig(row["llvmDescriptor"]), io = /** @type {{libraries?: unknown}} */ (row["io"]),
    hermes = /** @type {{hermes?: unknown,intelRuntime?: unknown}} */ (row["hermes"]),
    hermesAot = /** @type {{artifacts?: unknown,files?: unknown}} */ (row["hermesAot"]);
  ensure(isObject(io.libraries) && isObject(hermes.hermes) && isObject(hermes.intelRuntime), "Windows support readers returned incomplete inputs");
  const runtime = /** @type {{libRoot?: unknown,libraries?: unknown}} */ (hermes.intelRuntime),
    runtimeLibraries = runtime.libraries;
  ensure(typeof runtime.libRoot === "string" && path.isAbsolute(runtime.libRoot) && isObject(runtimeLibraries) && Object.keys(runtimeLibraries).length &&
    !Object.values(runtimeLibraries).some(file => typeof file !== "string" || !llvm.windowsSdk.msvcLibraries.includes(file)) &&
    llvm.windowsSdk.libraryRoots.includes(runtime.libRoot),
  "Windows LLVM descriptor does not retain the admitted Hermes Intel runtime inputs");
  const tools = row["tools"], shermaot = tools["shermaot"], llvmReadobj = tools["llvmReadobj"];
  const hasObjdump = Object.hasOwn(tools, "llvmObjdump");
  ensure(isDeepStrictEqual(Object.keys(tools).sort(), [ "llvmReadobj", "shermaot", ...(hasObjdump ? [ "llvmObjdump" ] : []) ].sort()) &&
    typeof shermaot === "string" && typeof llvmReadobj === "string" && (!hasObjdump || typeof tools["llvmObjdump"] === "string"),
  "Windows application config needs explicit shermaot and llvm-readobj paths");
  ensure(isObject(hermesAot["artifacts"]) && isObject(hermesAot["files"]) && hermesAot["artifacts"]["compiler"] === shermaot &&
    typeof hermesAot["files"][shermaot] === "string" && hex64Hash.test(hermesAot["files"][shermaot]),
  "Selected shermaot is not bound to the admitted Linux Hermes compiler receipt");
  const config = {
    version: 1,
    tools: { ...llvm.tools, shermaot, llvmReadobj, ...(hasObjdump ? { llvmObjdump: tools["llvmObjdump"] } : {}) },
    hermes: { ...hermes.hermes, shermaot },
    windowsSdk: { ...llvm.windowsSdk, allowedImports: [ ...row["allowedImports"] ]},
    libraries: { ...io.libraries },
    ...(Object.hasOwn(row, "application") ? { application: row["application"] } : {}),
  };
  return validateWindowsControllerConfig(config);
}

module.exports = {
  stageDescriptorInput, externalPins, packVerifiedWindowsTar, windowsHostSdkDeadlineBudget,
  windowsNativeCoreDeadlineBudget, windowsControllerDeadlineBudget, windowsNativeLlvmCiRunDeadlineBudget,
  windowsNativeLlvmCiDeadlineBudget, windowsSourceRoots, windowsGpuDeadlineBudget, publishHashes,
  windowsGpuHostSdkPins, windowsGpuDpcppManifest: dpcppCudaManifest, dpcppCudaManifest,
  auditWindowsNativeCoreOutput, buildWindowsNativeCoreCi, packWindowsNativeCoreHandoff,
  windowsNativeCoreDescriptor, windowsNativeCoreHandoffInputs, windowsNativeCoreStatePaths,
  buildWindowsGpuProfileCi, packWindowsGpuHandoff, windowsGpuHandoffStatePaths,
  windowsGpuProfileCiPreflight, windowsGpuProfileHandoffPlan,
  buildWindowsControllerHermesCi, buildWindowsControllerIoCi, canonicalHermesOriginalRoot,
  copyWindowsControllerIntelRuntime, copyWindowsControllerPath, extractWindowsHermesSource,
  packWindowsControllerHandoff, readWindowsHermesSource, verifyWindowsHermesSourceHandoff,
  windowsControllerHermesBuildCommand, windowsControllerIntelRuntimeEntries, windowsControllerIoBuildCommands,
  windowsControllerPackageInventory, windowsControllerReadJson, windowsControllerRegularFile,
  windowsControllerStatePaths, windowsControllerTools, windowsHermesSourceName,
  composeWindowsApplicationConfig, composeWindowsApplicationDescriptor,
};
