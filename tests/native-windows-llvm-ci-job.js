"use strict";

const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), os = require("node:os"),
  path = require("node:path"), { createHash } = require("node:crypto");
const { windowsLlvmCiJobPlan, windowsLlvmCiJobPreflight, windowsLlvmDescriptorProducerPins, verifyWindowsLlvmPrefix, sealWindowsLlvm, hostSdkDeadline } = require("../scripts/run-native-windows-llvm-ci");

let fixtureSequence = 0;

/** @param {string | Buffer} bytes */
function sha256(bytes) { return createHash("sha256").update(bytes).digest("hex"); }

/** @param {import('node:test').TestContext} t @param {number} [nowMs] */
function fixture(t, nowMs = Date.now()) {
  const runnerTemp = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "mom-windows-llvm-job-")),
    runId = String(nowMs) + String(++fixtureSequence).padStart(4, "0"), attempt = "1", suffix = "ci-" + runId + "-" + attempt,
    runDeadlineEpoch = String(Math.ceil((nowMs + 7 * 60 * 60 * 1000) / 1000)),
    jobDeadlineEpoch = String(Math.ceil((nowMs + 55 * 60 * 1000) / 1000)),
    outputFile = path.join(runnerTemp, "github-output"), summaryFile = path.join(runnerTemp, "github-summary"),
    environmentFile = path.join(runnerTemp, "github-env"),
    environment = /** @type {NodeJS.ProcessEnv} */ ({ RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: `ci-${runId}-${attempt}`,
      GITHUB_JOB: "windows_llvm", MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2",
      MOM_NATIVE_WINDOWS_LLVM_DIR: path.join("/tmp", "mom-native-windows-llvm21-" + suffix),
      MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(runnerTemp, "mom-native-windows-llvm21-descriptor-" + suffix),
      MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: runDeadlineEpoch, MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: jobDeadlineEpoch,
      MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256: "0".repeat(64), MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256: "0".repeat(64),
      MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256: "0".repeat(64), MOM_NATIVE_WINDOWS_LLVM_HERMES_HANDOFF_SHA256: "0".repeat(64),
      GITHUB_OUTPUT: outputFile, GITHUB_STEP_SUMMARY: summaryFile, GITHUB_ENV: environmentFile });
  fs.writeFileSync(outputFile, "", { flag: "wx" }); fs.writeFileSync(summaryFile, "", { flag: "wx" });
  fs.writeFileSync(environmentFile, "", { flag: "wx" });
  const configure = windowsLlvmCiJobPlan("configure", environment, "linux", "x64", nowMs),
    toolsBytes = Buffer.from("small tools archive fixture\n"), hermesBytes = Buffer.from("small Hermes archive fixture\n");
  fs.mkdirSync(path.dirname(configure.incomingToolsArchive), { recursive: true });
  fs.mkdirSync(path.dirname(configure.incomingHermesArchive), { recursive: true });
  fs.writeFileSync(configure.incomingToolsArchive, toolsBytes, { flag: "wx" });
  fs.writeFileSync(configure.incomingHermesArchive, hermesBytes, { flag: "wx" });
  environment["MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256"] = sha256(toolsBytes);
  environment["MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256"] = "1".repeat(64);
  environment["MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256"] = sha256(hermesBytes);
  environment["MOM_NATIVE_WINDOWS_LLVM_HERMES_HANDOFF_SHA256"] = "2".repeat(64);
  t.after(() => {
    fs.rmSync(runnerTemp, { recursive: true, force: true });
    fs.rmSync(configure.stateRoot, { recursive: true, force: true });
  });
  return { runnerTemp, runId, attempt, suffix, runDeadlineEpoch, jobDeadlineEpoch, outputFile, summaryFile, environmentFile,
    environment, configure };
}

test.describe("Windows LLVM CI phase job plan", { skip: process.platform !== "linux" }, () => {
  test("maps only the maintained configure, builder, and audit order to distinct job identities", t => {
    const f = fixture(t), names = [ "configure", "llvm-amdgpu", "llvm-mid", "clang", "lld", "audit" ], plans = names.map(stage =>
      windowsLlvmCiJobPlan(stage, f.environment, "linux", "x64"));
    assert.deepEqual(require("../scripts/ci/windows-llvm").phases, names);
    assert.deepEqual(plans.map(row => row.stage), names);
    assert.deepEqual(plans.map(row => row.builderPhases), [[], [ "llvm-amdgpu" ], [ "llvm-nvptx", "llvm-x86", "llvm-core" ], [ "clang" ], [ "lld" ], []]);
    assert.equal(new Set(plans.map(row => row.stateRoot)).size, 1);
    assert.ok(plans.every(row => row.archive === path.join(f.runnerTemp, "native-windows-llvm-state-" + f.suffix + "-audited.tar") &&
      row.manifest === path.join(f.runnerTemp, "native-windows-llvm-state-" + f.suffix + "-audited.json")));
    assert.equal(new Set(plans.map(row => row.jobId)).size, names.length, "each phase uses a distinct immutable deadline-record identity");
    assert.deepEqual(plans.map(row => row.jobId), names.map(name => "windows_llvm_" + name));
    for (const retired of [ "llvm-nvptx", "llvm-x86", "llvm-core", "llvm-unknown" ]) {
      assert.throws(() => windowsLlvmCiJobPlan(retired, f.environment, "linux", "x64"), /maintained phase order/);
    }
    assert.throws(() => windowsLlvmCiJobPlan("configure", f.environment, "win32", "x64"), /Linux x64/);
  });

  test("preflights a fresh configure cohort and keeps outputs separate from immutable inputs", t => {
    const f = fixture(t), plan = windowsLlvmCiJobPreflight("configure", f.environment, "linux", "x64");
    assert.deepEqual(plan.builderPhases, []);
    assert.equal(fs.existsSync(plan.stateRoot), false);
    assert.equal(fs.existsSync(plan.archive), false);
    assert.equal(plan.toolsArchive.sha256, f.environment["MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256"]);
    assert.equal(plan.hermesArchive.sha256, f.environment["MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256"]);
    assert.equal(fs.readFileSync(f.outputFile, "utf8"), "");
    assert.equal(fs.readFileSync(f.summaryFile, "utf8"), "");

    const aliased = { ...f.environment, GITHUB_OUTPUT: plan.incomingToolsArchive };
    assert.throws(() => windowsLlvmCiJobPreflight("configure", aliased, "linux", "x64"), /alias|overlap|distinct|input/i,
      "workflow output may not overwrite a pinned input archive");
    const envAlias = { ...f.environment, GITHUB_ENV: plan.incomingToolsArchive };
    assert.throws(() => windowsLlvmCiJobPreflight("configure", envAlias, "linux", "x64"), /alias|overlap|distinct|input/i,
      "the configure run-deadline record may not overwrite a pinned input archive");
    const envOutputAlias = { ...f.environment, GITHUB_ENV: f.outputFile };
    assert.throws(() => windowsLlvmCiJobPreflight("configure", envOutputAlias, "linux", "x64"), /distinct canonical/i,
      "GitHub environment and output channels must remain separate files");
    const missingEnv = { ...f.environment }; delete missingEnv["GITHUB_ENV"];
    delete missingEnv["MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH"];
    assert.throws(() => windowsLlvmCiJobPreflight("configure", missingEnv, "linux", "x64"), /GITHUB_ENV|workflow output files/i,
      "configure must have a protected GitHub environment file to persist the minted run deadline");
    assert.equal(fs.readFileSync(plan.incomingToolsArchive, "utf8"), "small tools archive fixture\n");
  });

  test("rejects report aliases by device and inode even at different canonical paths", t => {
    const f = fixture(t), plan = f.configure;
    for (const file of [ plan.incomingToolsArchive, plan.incomingHermesArchive, plan.archive, plan.manifest ]) {
      if (!fs.existsSync(file)) { fs.writeFileSync(file, "artifact"); }
      const alias = file + "-report";
      fs.linkSync(file, alias);
      assert.throws(() => windowsLlvmCiJobPreflight("configure", { ...f.environment, GITHUB_ENV: alias }, "linux", "x64"),
        /must not alias pinned artifacts/);
      fs.unlinkSync(alias);
    }
    assert.throws(() => windowsLlvmCiJobPreflight("configure", { ...f.environment, GITHUB_ENV: f.runnerTemp + "/./github-env" },
      "linux", "x64"), /distinct canonical/);
  });

  test("rejects missing or wrong external bundle pins and another work root before mutation", t => {
    const f = fixture(t), before = fs.readFileSync(f.outputFile, "utf8");
    const missingPin = { ...f.environment }; delete missingPin["MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256"];
    assert.throws(() => windowsLlvmCiJobPlan("configure", missingPin, "linux", "x64"), /external artifact SHA-256 pin/);
    const wrongPin = { ...f.environment, MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256: "f".repeat(64) };
    assert.throws(() => windowsLlvmCiJobPreflight("configure", wrongPin, "linux", "x64"), /external SHA-256 pin/);
    const wrongRun = { ...f.environment, MOM_NATIVE_CI_SUFFIX: "other" };
    assert.throws(() => windowsLlvmCiJobPreflight("configure", wrongRun, "linux", "x64"), /CI work-root plan/);
    const wrongDescriptorRoot = { ...f.environment,
      MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(f.runnerTemp, "redirected-descriptor") };
    assert.throws(() => windowsLlvmCiJobPlan("configure", wrongDescriptorRoot, "linux", "x64"), /exact same-run path/);
    assert.equal(fs.existsSync(f.configure.stateRoot), false, "invalid input pins and run identity do not create the state root");
    assert.equal(fs.readFileSync(f.outputFile, "utf8"), before);
  });

  test("refuses stale incoming state and a changed or out-of-order in-place checkpoint", t => {
    const f = fixture(t), { stateOutput } = f.configure;
    for (const key of [ "PREVIOUS_STAGE", "BUNDLE_SHA256", "MANIFEST_SHA256" ]) {
      assert.throws(() => windowsLlvmCiJobPlan("configure", { ...f.environment,
        ["MOM_NATIVE_WINDOWS_LLVM_STATE_" + key]: "a".repeat(64) }), /stale predecessor/);
    }
    const runId = require("node:crypto").randomUUID(), build = path.join(stateOutput, "build"),
      object = path.join(build, "output.obj"), name = "llvm-amdgpu", proof = path.join(stateOutput, "phase-" + name + "-" + runId + ".json");
    fs.mkdirSync(build, { recursive: true });
    fs.writeFileSync(object, "object", { mode: 0o600 });
    const passed = JSON.stringify({ pass: true }), outputs = { "output.obj": "mode:600:sha256:" + sha256("object") },
      log = path.join(stateOutput, "build-" + name + "-" + runId + ".log"),
      checkpoint = { version: 1, runId, outputs, role: "windows-llvm21-build-checkpoint", nextPhase: 1,
        completedPhases: [ name ], phaseProofs: [{ name, target: "lib/Target/AMDGPU/all", path: proof,
          sha256: sha256(passed), log: { path: log, sha256: sha256("log") }}], stage: "building" };
    fs.writeFileSync(proof, passed); fs.writeFileSync(log, "log");
    fs.writeFileSync(path.join(stateOutput, "result.json"), JSON.stringify({ runId, outputs }));
    assert.equal(verifyWindowsLlvmPrefix(stateOutput, []), runId);
    const state = path.join(stateOutput, "build-state.json");
    assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ name ]), /ENOENT/);
    for (const change of [{ runId: require("node:crypto").randomUUID() }, { stage: "failed" }, { nextPhase: 2 },
      { completedPhases: [ "clang" ]}, { phaseProofs: [{ name, path: proof + "-old" }]}]) {
      fs.writeFileSync(state, JSON.stringify({ ...checkpoint, ...change }));
      assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ name ]), /stale, changed or out of order/);
    }
    fs.writeFileSync(state, JSON.stringify(checkpoint));
    assert.equal(verifyWindowsLlvmPrefix(stateOutput, [ name ]), runId);
    assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ "clang" ]), /out of order/);
    for (const file of [ proof, log, state, path.join(stateOutput, "result.json") ]) {
      fs.linkSync(file, file + "-alias");
      assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ name ]), /canonical singly-linked/);
      fs.unlinkSync(file + "-alias");
    }
    for (const [ file, bytes ] of [[ proof, passed ], [ log, "log" ]]) {
      assert.ok(file && bytes);
      fs.writeFileSync(file, "swapped");
      assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ name ]), /changed or differs/);
      fs.writeFileSync(file, bytes);
    }
    const second = "llvm-nvptx", secondProof = proof.replace(name, second), secondLog = log.replace(name, second),
      completedPhases = [ name, second ], failed = JSON.stringify({ pass: false });
    fs.writeFileSync(secondProof, passed); fs.writeFileSync(secondLog, "log");
    checkpoint.phaseProofs.push({ name: second, target: "lib/Target/NVPTX/all", path: secondProof, sha256: sha256(passed),
      log: { path: secondLog, sha256: sha256("log") }});
    Object.assign(checkpoint, { completedPhases, nextPhase: 2 });
    fs.writeFileSync(state, JSON.stringify(checkpoint));
    assert.equal(verifyWindowsLlvmPrefix(stateOutput, completedPhases), runId);
    const first = checkpoint.phaseProofs[0];
    assert.ok(first);
    fs.writeFileSync(proof, failed);
    first.sha256 = sha256(failed);
    fs.writeFileSync(state, JSON.stringify(checkpoint));
    assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, completedPhases), /out of order/);
    fs.writeFileSync(object, "forged");
    fs.writeFileSync(proof, passed); first.sha256 = sha256(passed);
    fs.writeFileSync(state, JSON.stringify(checkpoint));
    assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, completedPhases), /changed/);
  });

  test("gives llvm-mid the shared bounded deadline without minting a new run window", t => {
    const f = fixture(t), nowMs = Date.now(), groupDeadline = String(Math.ceil((nowMs + 55 * 60 * 1000) / 1000));
    f.environment["MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH"] = groupDeadline;
    const plan = windowsLlvmCiJobPlan("llvm-mid", f.environment, "linux", "x64", nowMs);
    assert.equal(plan.jobDeadlineEpoch, groupDeadline);
    assert.equal(plan.runDeadlineEpoch, f.runDeadlineEpoch, "the immutable original eight-hour run deadline is carried through");
    assert.ok(plan.budget.remainingMs <= 55 * 60 * 1000 + 1000, "rounding the epoch upward adds less than one second");
    assert.ok(plan.budget.timeoutMs >= 5 * 60 * 1000, "the group preflight retains the builder's minimum phase budget");

    const shortDeadline = { ...f.environment,
      MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: String(Math.ceil((nowMs + 5 * 60 * 1000) / 1000)) };
    assert.throws(() => windowsLlvmCiJobPlan("llvm-mid", shortDeadline, "linux", "x64", nowMs), /Insufficient shared job time/);

  });

  test("cold configure retains SDK reserves without extending the job or original run", t => {
    // Run 43827203471 spent 6m18s provisioning and transferring same-run inputs.
    const started = Date.now(), f = fixture(t, started), setupFinished = started + (6 * 60 + 18) * 1000;
    const planFor = (/** @type {number} */ minutes) => windowsLlvmCiJobPlan("configure", { ...f.environment,
      MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: String(Math.floor((started + minutes * 60 * 1000) / 1000)) }, "linux", "x64", setupFinished);
    assert.throws(() => hostSdkDeadline(planFor(28), 6 * 60 * 1000, setupFinished), /Insufficient remaining stage budget/);
    const current = planFor(55), deadline = Number(hostSdkDeadline(current, 6 * 60 * 1000, setupFinished)) * 1000;
    assert.ok(deadline - setupFinished >= 17 * 60 * 1000);
    assert.ok(deadline - setupFinished <= 25 * 60 * 1000, "the SDK's own composition window stays capped");
    assert.ok(deadline <= Number(current.jobDeadlineEpoch) * 1000 - 6 * 60 * 1000);
    assert.ok(deadline <= Number(current.runDeadlineEpoch) * 1000 - 6 * 60 * 1000);
    const limitedRun = { ...current, runDeadlineEpoch: String(Math.floor((setupFinished + 22 * 60 * 1000) / 1000)) };
    assert.throws(() => hostSdkDeadline(limitedRun, 6 * 60 * 1000, setupFinished), /Insufficient remaining stage budget/,
      "a larger job allowance cannot extend the immutable run deadline or consume the phase reserve");
  });

  test("seals only audited bytes and publishes no pins on a bad manifest", t => {
    const f = fixture(t), audit = windowsLlvmCiJobPlan("audit", f.environment),
      transport = require("../scripts/native-windows-llvm-state"), admission = sha256("evidence");
    fs.mkdirSync(audit.stateOutput, { recursive: true });
    fs.writeFileSync(path.join(audit.stateOutput, "admitted.json"), "evidence");
    assert.throws(() => sealWindowsLlvm(f.configure, admission), /audit pin/);
    assert.throws(() => sealWindowsLlvm(audit, "b".repeat(64)), /external SHA-256/);
    t.mock.method(transport, "packWindowsNativeLlvmState", () => ({ manifest: {}, manifestSha256: "a".repeat(64) }));
    assert.throws(() => sealWindowsLlvm(audit, admission), /canonical external hash/);
    assert.equal(fs.existsSync(audit.manifest), false);
    assert.equal(fs.readFileSync(f.outputFile, "utf8"), "");
  });

  test("rejects expired, extended, or missing original run deadlines and oversized phase identities", t => {
    const f = fixture(t), expired = { ...f.environment, MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: "1000000000" };
    assert.throws(() => windowsLlvmCiJobPlan("configure", expired, "linux", "x64"), /expired|60-minute|Insufficient/);
    const extendedRun = { ...f.environment,
      MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: String(Math.ceil((Date.now() + 9 * 60 * 60 * 1000) / 1000)) };
    assert.throws(() => windowsLlvmCiJobPlan("configure", extendedRun, "linux", "x64"), /8-hour run bound/);
    const noRunForResume = { ...f.environment }; delete noRunForResume["MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH"];
    assert.throws(() => windowsLlvmCiJobPlan("llvm-amdgpu", noRunForResume, "linux", "x64"), /original run deadline/);
    const configureMints = { ...f.environment }; delete configureMints["MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH"];
    const minted = windowsLlvmCiJobPlan("configure", configureMints, "linux", "x64");
    assert.ok(Number(minted.runDeadlineEpoch) * 1000 >= Date.now() + 7 * 60 * 60 * 1000);
    assert.ok(Number(minted.runDeadlineEpoch) * 1000 <= Date.now() + 8 * 60 * 60 * 1000);
    const longJob = { ...f.environment, GITHUB_JOB: "j".repeat(64) };
    assert.throws(() => windowsLlvmCiJobPlan("llvm-amdgpu", longJob, "linux", "x64"), /workflow job identity/);
    assert.equal(fs.existsSync(f.configure.stateRoot), false);
  });

  test("rejects existing or redirected destination paths before any state mutation", t => {
    const f = fixture(t), plan = windowsLlvmCiJobPlan("configure", f.environment, "linux", "x64");
    fs.mkdirSync(plan.stateRoot, { mode: 0o700 }); fs.writeFileSync(path.join(plan.stateRoot, "keep"), "untouched\n");
    assert.throws(() => windowsLlvmCiJobPreflight("configure", f.environment, "linux", "x64"), /fresh local state root/);
    assert.equal(fs.readFileSync(path.join(plan.stateRoot, "keep"), "utf8"), "untouched\n");
    fs.rmSync(plan.stateRoot, { recursive: true });

    const outputLink = path.join(f.runnerTemp, "output-link"); fs.symlinkSync(f.outputFile, outputLink);
    assert.throws(() => windowsLlvmCiJobPreflight("configure", { ...f.environment, GITHUB_OUTPUT: outputLink }, "linux", "x64"), /canonical|regular|redirected/i);
    assert.equal(fs.existsSync(plan.stateRoot), false);
  });
});

test.describe("Windows LLVM descriptor producer output pins", { skip: process.platform !== "linux" }, () => {
  test("configure consumes the producer descriptor before the builder retains it in state", t => {
    const f = fixture(t), plan = f.configure;
    assert.notEqual(plan.descriptorState.descriptorOutput, path.join(plan.stateRoot, "descriptor.json"));
    fs.mkdirSync(plan.descriptorState.root);
    fs.writeFileSync(plan.descriptorState.descriptorOutput, "{}\n");
    fs.writeFileSync(plan.descriptorState.provenanceOutput, "{}\n");
    const generated = { windows_llvm_descriptor_path: plan.descriptorState.descriptorOutput,
      windows_llvm_descriptor_provenance_path: plan.descriptorState.provenanceOutput,
      windows_llvm_descriptor_sha256: sha256("{}\n"), windows_llvm_descriptor_provenance_sha256: sha256("{}\n") };
    assert.doesNotThrow(() => windowsLlvmDescriptorProducerPins(generated,
      plan.descriptorState.descriptorOutput, plan.descriptorState.provenanceOutput));
    assert.throws(() => windowsLlvmDescriptorProducerPins(generated,
      path.join(plan.stateRoot, "descriptor.json"), plan.descriptorState.provenanceOutput), /inconsistent paths or pins/);
    assert.equal(fs.existsSync(plan.stateRoot), false, "the consumer must not require a not-yet-configured state descriptor");
  });

  /** @param {import('node:test').TestContext} t */
  const descriptorFixture = t => {
    const root = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "mom-windows-llvm-descriptor-pins-")),
      descriptorPath = path.join(root, "descriptor.json"), provenancePath = path.join(root, "provenance.json");
    fs.writeFileSync(descriptorPath, "{\"version\":1}\n", { flag: "wx", mode: 0o444 });
    fs.writeFileSync(provenancePath, "{\"status\":\"PASS\"}\n", { flag: "wx", mode: 0o444 });
    const generated = /** @type {Record<string,string>} */ ({ windows_llvm_descriptor_path: descriptorPath,
      windows_llvm_descriptor_sha256: sha256(fs.readFileSync(descriptorPath)),
      windows_llvm_descriptor_provenance_path: provenancePath,
      windows_llvm_descriptor_provenance_sha256: sha256(fs.readFileSync(provenancePath)) });
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    return { root, descriptorPath, provenancePath, generated };
  };

  test("accepts exact producer paths and hashes without modifying either output", t => {
    const f = descriptorFixture(t), before = [ fs.readFileSync(f.descriptorPath, "utf8"), fs.readFileSync(f.provenancePath, "utf8") ];
    assert.deepEqual(windowsLlvmDescriptorProducerPins(f.generated, f.descriptorPath, f.provenancePath), {
      descriptorSha: f.generated["windows_llvm_descriptor_sha256"],
      provenanceSha: f.generated["windows_llvm_descriptor_provenance_sha256"],
    });
    assert.deepEqual([ fs.readFileSync(f.descriptorPath, "utf8"), fs.readFileSync(f.provenancePath, "utf8") ], before);
  });

  test("rejects descriptor or provenance bytes changed after producer pinning", t => {
    const descriptor = descriptorFixture(t), staleDescriptorPin = descriptor.generated["windows_llvm_descriptor_sha256"];
    fs.chmodSync(descriptor.descriptorPath, 0o644);
    fs.writeFileSync(descriptor.descriptorPath, "{\"version\":2}\n");
    const replacementHash = sha256(fs.readFileSync(descriptor.descriptorPath));
    assert.notEqual(replacementHash, staleDescriptorPin);
    assert.equal(sha256(fs.readFileSync(descriptor.descriptorPath)), replacementHash,
      "a caller that re-hashed the changed file would incorrectly accept the replacement as its new pin");
    assert.throws(() => windowsLlvmDescriptorProducerPins(descriptor.generated, descriptor.descriptorPath, descriptor.provenancePath), /external SHA-256 pin/);

    const provenance = descriptorFixture(t), staleProvenancePin = provenance.generated["windows_llvm_descriptor_provenance_sha256"];
    fs.chmodSync(provenance.provenancePath, 0o644);
    fs.writeFileSync(provenance.provenancePath, "{\"status\":\"PASS\",\"changed\":true}\n");
    assert.notEqual(sha256(fs.readFileSync(provenance.provenancePath)), staleProvenancePin);
    assert.throws(() => windowsLlvmDescriptorProducerPins(provenance.generated, provenance.descriptorPath, provenance.provenancePath), /external SHA-256 pin/);
  });

  test("rejects missing pins and substituted output paths", t => {
    const f = descriptorFixture(t), missing = { ...f.generated }; delete missing["windows_llvm_descriptor_sha256"];
    assert.throws(() => windowsLlvmDescriptorProducerPins(missing, f.descriptorPath, f.provenancePath), /inconsistent paths or pins/);
    assert.throws(() => windowsLlvmDescriptorProducerPins(f.generated, path.join(f.root, "other.json"), f.provenancePath), /inconsistent paths or pins/);
    assert.throws(() => windowsLlvmDescriptorProducerPins(f.generated, f.descriptorPath, path.join(f.root, "other-provenance.json")), /inconsistent paths or pins/);
  });
});
