"use strict";

// One Windows LLVM cross-build. Preserve every original phase proof and deadline
// record, but transport only the audited state to the downstream host job.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util"),
  { createHash } = require("node:crypto");
const ciJob = require("./native-ci-job"),
  ciTar = require("./native-ci-tar"),
  ciWindowsLlvm = require("./native-ci-windows-llvm"),
  { fileHash, stableBuildHash, hasControlChar, isSha256, isUuid, readBuildJsonSnapshot, verifyBuildDirectoryEntries } = require("./build-source-inputs");
const stateTransport = require("./native-windows-llvm-state");
const { ciSuffix } = require("./native-ci-job");
const { checkSpace, inventory, pinInputs, privateWorkspace, sealArtifacts } = require("./ci/chain");
const { windowsGpuHostSdkPins } = require("./run-native-windows-gpu-ci");
const { jitBuildOutputs } = require("./native-jit-stages");
const { boundedStepMs } = require("./ci/job");
const { archiveName, archiveSha256 } = require("./native-llvm-sdk");
const { linuxLlvmToolHandoffInputs } = require("./native-linux-llvm-tools");
const { windowsControllerHandoffInputs } = require("./native-windows-controller-handoff");
const { buildPhases } = require("./build-native-windows-llvm-sdk");

const stages = Object.freeze([ "configure", "llvm-amdgpu", "llvm-mid", "clang", "lld", "audit" ]);
const maxHermesArchiveBytes = 2 * 1024 ** 3, maxToolsArchiveBytes = 1 * 1024 ** 3,
  sdkComposeWindowMs = 25 * 60 * 1000;

/** @param {string} stage @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform]
 * @param {string} [architecture] @param {number} [nowMs] */
function windowsLlvmCiJobPlan(stage, environment = process.env, platform = process.platform, architecture = process.arch, nowMs = Date.now()) {
  if (!stages.includes(stage) || !Number.isSafeInteger(nowMs) || nowMs < 0) { throw new Error("Windows LLVM CI stage is not in the maintained phase order"); }
  const baseJob = environment["GITHUB_JOB"] || "", jobId = baseJob + "_" + stage;
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(baseJob) || !/^[A-Za-z0-9_-]{1,64}$/.test(jobId)) {
    throw new Error("Windows LLVM CI needs a bounded stage-specific workflow job identity");
  }
  const suffix = ciSuffix(environment),
    builderPhases = stage === "llvm-mid" ? [ "llvm-nvptx", "llvm-x86", "llvm-core" ] :
      buildPhases.some(row => row.name === stage) ? [ stage ] : [],
    runDeadlineEpoch = environment["MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH"] ||
      (stage === "configure" ? String(Math.floor(nowMs / 1000) + 8 * 60 * 60) : ""),
    jobDeadlineEpoch = environment["MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH"] || "";
  if (!/^[0-9]{10}$/.test(runDeadlineEpoch) || !/^[0-9]{10}$/.test(jobDeadlineEpoch)) {
    throw new Error("Windows LLVM CI requires the original run deadline and a job-start deadline");
  }
  const stageEnvironment = /** @type {NodeJS.ProcessEnv} */ ({ ...environment,
    MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: runDeadlineEpoch, GITHUB_JOB: jobId });
  const state = ciWindowsLlvm.windowsNativeLlvmCiStatePaths(stageEnvironment, platform, architecture),
    descriptorState = ciWindowsLlvm.windowsNativeLlvmDescriptorCiStatePaths(stageEnvironment, platform, architecture),
    runnerTemp = state.runnerTemp, incomingToolsArchive = path.join(runnerTemp, "incoming", `native-linux-llvm-tools-${suffix}.tar`),
    incomingHermesArchive = path.join(runnerTemp, "incoming", `native-windows-controller-hermes-${suffix}.tar`),
    archive = path.join(runnerTemp, `native-windows-llvm-state-${suffix}-audited.tar`),
    manifest = path.join(runnerTemp, `native-windows-llvm-state-${suffix}-audited.json`),
    toolsBundleSha256 = environment["MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256"] || "",
    toolsHandoffSha256 = environment["MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256"] || "",
    hermesBundleSha256 = environment["MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256"] || "",
    hermesHandoffSha256 = environment["MOM_NATIVE_WINDOWS_LLVM_HERMES_HANDOFF_SHA256"] || "";
  if (environment["MOM_NATIVE_WINDOWS_LLVM_STATE_PREVIOUS_STAGE"] || environment["MOM_NATIVE_WINDOWS_LLVM_STATE_BUNDLE_SHA256"] ||
      environment["MOM_NATIVE_WINDOWS_LLVM_STATE_MANIFEST_SHA256"]) { throw new Error("Windows LLVM CI refuses stale predecessor state"); }
  const hashPins = [ toolsBundleSha256, toolsHandoffSha256, hermesBundleSha256, hermesHandoffSha256 ];
  if (hashPins.some(value => !isSha256(value))) { throw new Error("Windows LLVM CI is missing an external artifact SHA-256 pin"); }
  const budget = ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(jobDeadlineEpoch, stage === "configure" ? "configure" : stage === "audit" ? "audit" : "build",
    nowMs, runDeadlineEpoch);
  return { stage, builderPhases, suffix, jobId, runnerTemp, stateRoot: state.root, stateOutput: state.output, descriptorState,
    incomingToolsArchive, incomingHermesArchive, archive, manifest,
    toolsBundleSha256, toolsHandoffSha256, hermesBundleSha256, hermesHandoffSha256,
    runDeadlineEpoch, jobDeadlineEpoch, budget, environment: stageEnvironment };
}

/** Validate all same-run inputs and fresh outputs without extracting or changing state.
 * @param {string} stage @param {NodeJS.ProcessEnv} [environment] @param {NodeJS.Platform} [platform]
 * @param {string} [architecture] @param {number} [nowMs] */
function windowsLlvmCiJobPreflight(stage, environment = process.env, platform = process.platform, architecture = process.arch, nowMs = Date.now()) {
  const plan = windowsLlvmCiJobPlan(stage, environment, platform, architecture, nowMs), { environment: env } = plan;
  if (env["MOM_AOT_BUILD_ONLY"] !== "1" || env["MOM_BUILD_JOBS"] !== ciJob.ciBuildJobs(env) ||
      env["MOM_NATIVE_WINDOWS_LLVM_DIR"] !== plan.stateRoot ||
      env["MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR"] !== plan.descriptorState.root) {
    throw new Error("Windows LLVM CI requires the fixed build-only CI work-root paths and a valid job count");
  }
  const outputFiles = [ env["GITHUB_OUTPUT"] || "", env["GITHUB_STEP_SUMMARY"] || "" ],
    reportFiles = [ ...outputFiles, ...(plan.stage === "configure" ? [ env["GITHUB_ENV"] || "" ] : []) ];
  if (reportFiles.some(file => !path.isAbsolute(file) || fs.realpathSync(file) !== file) || new Set(reportFiles).size !== reportFiles.length) {
    throw new Error("Windows LLVM CI requires distinct canonical workflow output files");
  }
  // Compare inode identities too. A bind mount can expose a single-link file at two canonical paths.
  const identity = (/** @type {fs.BigIntStats} */ stat) => stat.dev + ":" + stat.ino,
    reportIds = new Set(reportFiles.map(file => identity(fs.lstatSync(file, { bigint: true }))));
  if (reportIds.size !== reportFiles.length) { throw new Error("Windows LLVM workflow output files alias one another"); }
  for (const file of [ plan.archive, plan.manifest, plan.incomingToolsArchive, plan.incomingHermesArchive ]) {
    const stat = fs.lstatSync(file, { bigint: true, throwIfNoEntry: false });
    if (reportFiles.includes(file) || stat && reportIds.has(identity(stat))) {
      throw new Error("Windows LLVM workflow reports or outputs must not alias pinned artifacts");
    }
  }
  const reportStats = reportFiles.map(file => stableRegular(file, 64 << 20, "Windows LLVM workflow output", "", true));
  const runnerTemp = stableDirectory(plan.runnerTemp, "Windows LLVM runner temp");
  if (runnerTemp !== plan.runnerTemp || path.dirname(plan.stateRoot) !== "/tmp" || fs.realpathSync("/tmp") !== "/tmp") {
    throw new Error("Windows LLVM runner and state roots are not canonical");
  }
  if (fs.lstatSync(plan.stateRoot, { throwIfNoEntry: false })) {
    throw new Error("Windows LLVM stage requires a fresh local state root");
  }
  if ([ plan.archive, plan.manifest, plan.descriptorState.root ].some(file => fs.lstatSync(file, { throwIfNoEntry: false }))) {
    throw new Error("Windows LLVM stage output paths must be new");
  }
  const toolsArchive = stableRegular(plan.incomingToolsArchive, maxToolsArchiveBytes, "Thin Linux LLVM tool archive", plan.toolsBundleSha256),
    hermesArchive = stableRegular(plan.incomingHermesArchive, maxHermesArchiveBytes, "Windows Hermes source archive", plan.hermesBundleSha256);
  if (reportFiles.some((file, index) => file !== env["GITHUB_ENV"] && reportStats[index]?.bytes !== 0)) {
    throw new Error("Windows LLVM workflow output files must start empty");
  }
  ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(plan.jobDeadlineEpoch, stage === "configure" ? "configure" : stage === "audit" ? "audit" : "build",
    nowMs, plan.runDeadlineEpoch);
  return { ...plan, toolsArchive, hermesArchive };
}

/** @param {string} file @param {string} expectedSha256 @param {string} label @param {number} maximum */
function stableRegular(file, maximum, label, expectedSha256 = "", allowEmpty = false) {
  const before = fs.lstatSync(file, { bigint: true });
  if (!path.isAbsolute(file) || hasControlChar(file) || !before.isFile() || before.isSymbolicLink() || before.nlink !== 1n ||
      before.size < (allowEmpty ? 0n : 1n) || before.size > BigInt(maximum) || fs.realpathSync(file) !== file) {
    throw new Error(label + " must be a canonical singly-linked file within its bound");
  }
  const sha256 = stableBuildHash(file, before, label + " changed or differs from its external SHA-256 pin", { checkMode: false, expected: expectedSha256 });
  return { bytes: Number(before.size), sha256 };
}

/** @param {string} directory @param {string} label */
function stableDirectory(directory, label) {
  const stat = fs.lstatSync(directory);
  if (!path.isAbsolute(directory) || !stat.isDirectory() || stat.isSymbolicLink() || path.resolve(fs.realpathSync(directory)) !== path.resolve(directory)) {
    throw new Error(label + " must be a canonical real directory");
  }
  return directory;
}

/** Derive the inner Windows host-SDK deadline without extending this job or run deadline.
 * @param {{jobDeadlineEpoch:string,runDeadlineEpoch:string}} plan @param {number} [reserveMs] @param {number} [nowMs] */
function hostSdkDeadline(plan, reserveMs = 6 * 60 * 1000, nowMs = Date.now()) {
  const now = nowMs, jobEnd = Number(plan.jobDeadlineEpoch) * 1000, runEnd = Number(plan.runDeadlineEpoch) * 1000,
    deadlineMs = Math.min(now + sdkComposeWindowMs, jobEnd - reserveMs, runEnd - reserveMs), epoch = Math.floor(deadlineMs / 1000);
  if (!Number.isSafeInteger(epoch) || epoch * 1000 - now < 17 * 60 * 1000) {
    throw new Error("Insufficient remaining stage budget to safely compose the Windows host SDK and keep phase reserve");
  }
  return String(epoch);
}

/** @param {string} file @param {string} expected @param {string} label */
function copyPinned(file, expected, label) {
  const before = stableRegular(file, 8 << 20, label, expected), bytes = fs.readFileSync(file);
  if (bytes.length !== before.bytes || fileHash(file) !== expected) { throw new Error(label + " changed while being copied"); }
  return bytes;
}

/** Bind the configure consumer to the exact producer outputs before any compilation.
 * @param {Record<string,string>} generated @param {string} descriptorPath @param {string} provenancePath */
function windowsLlvmDescriptorProducerPins(generated, descriptorPath, provenancePath) {
  const descriptorSha = generated["windows_llvm_descriptor_sha256"], provenanceSha = generated["windows_llvm_descriptor_provenance_sha256"];
  if (generated["windows_llvm_descriptor_path"] !== descriptorPath || generated["windows_llvm_descriptor_provenance_path"] !== provenancePath ||
      !isSha256(descriptorSha) || !isSha256(provenanceSha)) {
    throw new Error("Windows LLVM descriptor producer returned inconsistent paths or pins");
  }
  copyPinned(descriptorPath, descriptorSha, "Produced Windows LLVM descriptor");
  copyPinned(provenancePath, provenanceSha, "Produced Windows LLVM descriptor provenance");
  return { descriptorSha, provenanceSha };
}

/** Keep the same UTF-8 descriptor input as windows-host.js, including property order.
 * @param {NodeJS.ProcessEnv} env @param {ReturnType<typeof linuxLlvmToolHandoffInputs>} tools
 * @param {string} hermesHandoffSha256 @param {string} deadline */
function composeWindowsInputs(env, tools, hermesHandoffSha256, deadline) {
  const state = ciWindowsLlvm.windowsNativeLlvmDescriptorCiStatePaths(env),
    { runnerTemp, suffix, windowsSdkRoot, hermesRoot } = state,
    sdk = ciWindowsLlvm.buildWindowsHostSdkSourcesCi({ ...env,
      ...ciWindowsLlvm.windowsHostSdkEnvironment(runnerTemp, suffix, deadline) }, false),
    windowsSdkPins = windowsGpuHostSdkPins(windowsSdkRoot, sdk),
    inputFile = path.join(runnerTemp, "windows-llvm21-descriptor-input-" + suffix + ".json"),
    input = { windowsSdkRoot, windowsSdkPins, hermesRoot, hermesExpectation: { kind: "hermes", handoffSha256: hermesHandoffSha256 },
      tools: { clangCl: { path: "/opt/intel/oneapi/compiler/2026.2/bin/icx-cl", sha256: fileHash("/opt/intel/oneapi/compiler/2026.2/bin/icx-cl") },
        lldLink: { path: tools.lldLink, sha256: fileHash(tools.lldLink), linkTarget: "lld" },
        llvmNm: { path: tools.llvmNm, sha256: fileHash(tools.llvmNm) },
        clangResourceInclude: "/opt/intel/oneapi/compiler/2026.2/lib/clang/23/include" }},
    inputBytes = Buffer.from(JSON.stringify(input) + "\n");
  if (inputBytes.length > (8 << 20)) { throw new Error("Windows LLVM descriptor input exceeds bounds"); }
  fs.writeFileSync(inputFile, inputBytes, { flag: "wx", mode: 0o600 });
  const inputSha256 = createHash("sha256").update(inputBytes).digest("hex"),
    generated = ciWindowsLlvm.buildWindowsNativeLlvmDescriptorCi([ inputFile, inputSha256 ], env,
      process.platform, process.arch, Date.now(), ciWindowsLlvm.composeWindowsLlvmSdkDescriptor, false),
    pins = windowsLlvmDescriptorProducerPins(generated, state.descriptorOutput, state.provenanceOutput);
  return { ...pins, inputFile, inputSha256, windowsSdkPins, inputs: [ inputFile, windowsSdkRoot, state.root,
    fs.realpathSync(input.tools.clangCl.path), input.tools.clangResourceInclude, "/usr/bin/cmake", "/usr/bin/ninja" ]};
}

/** @param {ReturnType<typeof windowsLlvmCiJobPreflight>} plan */
function prepareWindowsLlvm(plan) {
  const { suffix, environment: env, jobDeadlineEpoch: epoch } = plan;
  const remaining = (/** @type {number} */ capMs) => boundedStepMs(Number(epoch) * 1000, capMs, 60000,
    "Windows LLVM shared job/run budget expired before configure");
  const toolsRoot = path.join(plan.runnerTemp, `linux-llvm-tools-extracted-${suffix}`), toolsName = `native-linux-llvm-tools-${suffix}`,
    hermesName = `native-windows-controller-hermes-${suffix}`;
  if ([ toolsRoot, path.join(plan.runnerTemp, hermesName) ].some(file => fs.lstatSync(file, { throwIfNoEntry: false }))) {
    throw new Error("Windows LLVM handoff extraction root already exists");
  }
  fs.mkdirSync(toolsRoot, { mode: 0o700 });
  const toolsMembers = ciTar.listState(plan.incomingToolsArchive, [ toolsName ], remaining(5 * 60 * 1000)),
    toolsExpanded = ciTar.tarExpandedBytes(plan.incomingToolsArchive, toolsMembers.length, remaining(5 * 60 * 1000));
  if (toolsExpanded > 512 * 1024 ** 2 || ciTar.availableDiskBytes(plan.runnerTemp) < toolsExpanded + 4 * 1024 ** 3) {
    throw new Error("Thin Linux LLVM tool handoff exceeds its expanded-size or runner-temp disk bound");
  }
  ciTar.extractState(plan.incomingToolsArchive, toolsRoot, [ toolsName ], [ toolsName ], remaining(8 * 60 * 1000));
  const tools = linuxLlvmToolHandoffInputs(path.join(toolsRoot, toolsName), { handoffSha256: plan.toolsHandoffSha256 });
  const hermesMembers = ciTar.listState(plan.incomingHermesArchive, [ hermesName ], remaining(5 * 60 * 1000)),
    hermesExpanded = ciTar.tarExpandedBytes(plan.incomingHermesArchive, hermesMembers.length, remaining(5 * 60 * 1000));
  if (hermesExpanded > 4 * 1024 ** 3 || ciTar.availableDiskBytes(plan.runnerTemp) < hermesExpanded + 4 * 1024 ** 3) {
    throw new Error("Windows Hermes source handoff exceeds its expanded-size or runner-temp disk bound");
  }
  ciTar.extractState(plan.incomingHermesArchive, plan.runnerTemp, [ hermesName ], [ hermesName ],
    remaining(8 * 60 * 1000));
  const hermesRoot = path.join(plan.runnerTemp, hermesName), hermes = windowsControllerHandoffInputs(hermesRoot,
    { kind: "hermes", handoffSha256: plan.hermesHandoffSha256 });
  if (hermes.kind !== "hermes" || !hermes.intelRuntime || tools.sourceArchive !== path.join(path.dirname(tools.toolRoot), archiveName) ||
      fileHash(tools.sourceArchive) !== archiveSha256) {
    throw new Error("Windows LLVM handoff lacks its admitted Hermes runtime or exact locked LLVM source archive");
  }
  const original = [ plan.incomingToolsArchive, plan.incomingHermesArchive, toolsRoot, hermesRoot ],
    check = pinInputs(original, epoch);
  ciTar.admitPinnedArchive(plan.incomingToolsArchive, plan.toolsBundleSha256);
  ciTar.admitPinnedArchive(plan.incomingHermesArchive, plan.hermesBundleSha256);
  const composed = composeWindowsInputs(env, tools, plan.hermesHandoffSha256, hostSdkDeadline(plan));
  check(epoch);
  const checkComposed = pinInputs(composed.inputs, epoch),
    verify = (/** @type {string} */ deadline) => { check(deadline); checkComposed(deadline); },
    configure = [ "configure", plan.descriptorState.descriptorOutput, composed.descriptorSha, tools.sourceArchive, archiveSha256,
      "/usr/bin/cmake", fileHash("/usr/bin/cmake"), "/usr/bin/ninja", fileHash("/usr/bin/ninja") ];
  return { composed, verify, configure };
}

/** @param {string} source @param {string} target @param {string} sha256 */
function copyToState(source, target, sha256) {
  const bytes = copyPinned(source, sha256, "Windows LLVM retained descriptor evidence");
  fs.writeFileSync(target, bytes, { flag: "wx", mode: 0o444 });
  if (fileHash(source) !== sha256 || fileHash(target) !== sha256) { throw new Error("Windows LLVM descriptor evidence changed while retained"); }
}

/** @param {string} file @param {string} [expected] */
function checkpointJson(file, expected = "") {
  const maximum = expected ? 16 << 20 : 64 << 20, { sha256 } = stableRegular(file, maximum, "Windows LLVM checkpoint", expected);
  return readBuildJsonSnapshot(file, maximum, { sha256, message: "Windows LLVM checkpoint changed during admission" }).value;
}

/** A checkpoint can advance by exactly one aggregate. Its proofs and all earlier logs
 * stay immutable, even inside llvm-mid, whose three commands share one deadline.
 * @param {string} output @param {readonly string[]} completed */
function verifyWindowsLlvmPrefix(output, completed) {
  const receipt = checkpointJson(path.join(output, "result.json")),
    state = completed.length ? checkpointJson(path.join(output, "build-state.json")) : receipt;
  if (!isUuid(receipt.runId) || state.runId !== receipt.runId ||
      !isDeepStrictEqual(completed, buildPhases.slice(0, completed.length).map(row => row.name)) ||
      completed.length && (state.version !== 1 || state.role !== "windows-llvm21-build-checkpoint" ||
        state.stage !== (completed.length === buildPhases.length ? "built" : "building") ||
        state.nextPhase !== completed.length || !isDeepStrictEqual(state.completedPhases, completed) ||
        !Array.isArray(state.phaseProofs) || state.phaseProofs.length !== completed.length ||
        completed.some((name, index) => {
          const proof = state.phaseProofs[index], file = path.join(output, "phase-" + name + "-" + receipt.runId + ".json"),
            log = path.join(output, "build-" + name + "-" + receipt.runId + ".log");
          if (proof?.name !== name || proof.target !== buildPhases[index]?.target || proof.path !== file ||
              proof.log?.path !== log || !isSha256(proof.sha256) || !isSha256(proof.log.sha256)) { return true; }
          stableRegular(log, 16 * 1024 ** 3, "Windows LLVM build log", proof.log.sha256, true);
          return checkpointJson(file, proof.sha256).pass !== true;
        })) ||
      !isDeepStrictEqual(state.outputs, jitBuildOutputs(path.join(output, "build")))) {
    throw new Error("Windows LLVM checkpoint is stale, changed or out of order");
  }
  return receipt.runId;
}

/** @param {import("./ci/chain").ChainContext} context @param {() => NodeJS.ProcessEnv} phaseEnvironment */
function runWindowsLlvmCiJob(context, phaseEnvironment) {
  const first = windowsLlvmCiJobPreflight("configure", phaseEnvironment()), { stateRoot, stateOutput } = first,
    { composed, verify, configure } = prepareWindowsLlvm(first),
    rootFiles = [ "ci-run-deadline.json", "descriptor.json", "descriptor-input.json", "descriptor-provenance.json" ],
    files = [ "result.json", "producer-snapshot.js", "source", archiveName, "extract.log", "configure.log",
      "windows-sdk-vfs.json", "intel-link-rules.cmake", "toolchain.cmake", "llvm-host-source-options.cmake", "plan.json" ];
  /** @type {string[]} */
  const completed = [];
  let previous = "";
  /** @type {(() => void) | undefined} */
  let verifyRoot;
  for (const stage of stages) {
    const plan = stage === "configure" ? first : windowsLlvmCiJobPlan(stage, phaseEnvironment()),
      { jobDeadlineEpoch: epoch, environment: env } = plan, end = Number(epoch) * 1000,
      commands = stage === "configure" ? [ configure ] : stage === "audit" ? [[ "audit" ]] : plan.builderPhases.map(name => [ "build", name ]);
    for (const args of commands) {
      const build = args[0] === "build", phase = build ? args[1] || "" : stage;
      checkSpace(plan.runnerTemp);
      verify(epoch);
      verifyRoot?.();
      if (previous && inventory(stateRoot, end).digest !== previous) { throw new Error("Windows LLVM predecessor changed before reuse"); }
      const fixed = previous ? pinInputs([ ...rootFiles.map(name => path.join(stateRoot, name)),
        ...files.map(name => path.join(stateOutput, name)),
        ...(stage === "audit" ? [ path.join(stateOutput, "build-state.json"), path.join(stateOutput, "build") ] : []) ], epoch) : null;
      console.log("[native-ci] Starting Windows LLVM " + phase);
      const result = ciWindowsLlvm.buildWindowsNativeLlvmCi(args, env, false);
      verifyRoot ??= privateWorkspace(stateRoot);
      verifyRoot();
      verify(epoch);
      fixed?.(epoch);
      if (result["windows_llvm_phase"] !== (build ? "build-" + phase : stage)) { throw new Error("Windows LLVM phase result is out of order"); }
      if (stage === "configure") {
        copyToState(composed.inputFile, path.join(stateRoot, "descriptor-input.json"), composed.inputSha256);
        copyToState(plan.descriptorState.provenanceOutput, path.join(stateRoot, "descriptor-provenance.json"), composed.provenanceSha);
      }
      const deadlineFile = "ci-job-deadline-" + plan.jobId + ".json";
      if (!rootFiles.includes(deadlineFile)) { rootFiles.push(deadlineFile); }
      verifyBuildDirectoryEntries(stateRoot, [ "output", ...rootFiles ], "Windows LLVM state");
      if (build) { completed.push(phase); }
      const state = inventory(stateRoot, end), id = verifyWindowsLlvmPrefix(stateOutput, completed);
      if (build) {
        files.push("phase-" + phase + "-" + id + ".json", "build-" + phase + "-" + id + ".log");
        if (phase === "lld") { files.push("result-current.json"); }
      }
      if (stage === "audit") { files.push("admitted.json", "admitted-objects.json"); }
      verifyBuildDirectoryEntries(stateOutput, [ "build", ...files, ...(completed.length ? [ "build-state.json" ] : []) ], "Windows LLVM output");
      previous = state.digest;
      checkSpace(plan.runnerTemp, state.archiveUpperBound);
      ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(epoch, "outputs", Date.now(), first.runDeadlineEpoch);
      if (stage === "audit") {
        return sealWindowsLlvmArtifacts(context, plan, result["windows_llvm_admission_sha256"] || "");
      }
    }
  }
  throw new Error("Windows LLVM chain ended before audit");
}

/** @param {import("./ci/chain").ChainContext} context @param {ReturnType<typeof windowsLlvmCiJobPlan>} plan @param {string} admission */
function sealWindowsLlvmArtifacts(context, plan, admission) {
  return sealArtifacts(context, plan.jobDeadlineEpoch, { bundle: plan.archive, manifest: plan.manifest },
    files => sealWindowsLlvm({ ...plan, archive: files.bundle, manifest: files.manifest }, admission),
    { members: { admission: path.basename(plan.stateRoot) + "/output/admitted.json" }});
}

/** @param {ReturnType<typeof windowsLlvmCiJobPlan>} plan @param {string} admission */
function sealWindowsLlvm(plan, admission) {
  const file = path.join(plan.stateOutput, "admitted.json");
  if (plan.stage !== "audit" || !isSha256(admission)) { throw new Error("Missing Windows LLVM audit pin"); }
  stableRegular(file, 64 << 20, "Windows LLVM admission", admission);
  const { manifest, manifestSha256 } = stateTransport.packWindowsNativeLlvmState(plan.archive, plan.environment),
    bytes = Buffer.from(JSON.stringify(manifest) + "\n");
  if (bytes.length > (1 << 20) || manifestSha256 !== createHash("sha256").update(bytes).digest("hex")) {
    throw new Error("Windows LLVM state manifest does not match its canonical external hash");
  }
  fs.writeFileSync(plan.manifest, bytes, { flag: "wx", mode: 0o444 });
  stableRegular(plan.archive, 16 * 1024 ** 3, "Windows LLVM archive", manifest.archive.sha256);
  stableRegular(plan.manifest, 1 << 20, "Windows LLVM manifest", manifestSha256);
  stableRegular(file, 64 << 20, "Windows LLVM admission", admission);
  ciWindowsLlvm.windowsNativeLlvmCiDeadlineBudget(plan.jobDeadlineEpoch, "outputs", Date.now(), plan.runDeadlineEpoch);
  return { bundle_sha256: manifest.archive.sha256, manifest_sha256: manifestSha256, admission_sha256: admission };
}

module.exports = { stages, windowsLlvmCiJobPlan, windowsLlvmCiJobPreflight, windowsLlvmDescriptorProducerPins,
  hostSdkDeadline, composeWindowsInputs, verifyWindowsLlvmPrefix, runWindowsLlvmCiJob, sealWindowsLlvmArtifacts, sealWindowsLlvm };
